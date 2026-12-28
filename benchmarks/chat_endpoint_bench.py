"""Before-vs-After HTTP /api/chat critical-path latency benchmark.

Measures real FastAPI + Uvicorn HTTP response times comparing:
  - Legacy path: per-request cold FAISS.load_local + synchronous classify_intent()
  - Optimized path: mtime-cached FAISS index + BackgroundTasks offloaded classify_intent()

Auth and MongoDB persistence are stubbed in-memory so measurements isolate
RAG serving + intent-classification critical-path latency.

Usage:
    python -m benchmarks.chat_endpoint_bench
"""

import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import uvicorn
from fastapi import FastAPI, Depends
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.api.routes.chat as chat_route
import app.db.mongo as mongo_db
import app.services.lead_scoring as lead_scoring
from app.core.security import get_current_user
from app.main import app as prod_app
from app.services.intent import classify_intent
from app.services.memory import memory_manager
from app.services.rag_service import clear_rag_caches, query_rag_pipeline
from benchmarks.metrics import summarize_latencies


class _NoopCollection:
    def update_one(self, *args, **kwargs):
        return None


def _patch_in_memory_stubs() -> None:
    """Replace MongoDB I/O with instant no-ops so HTTP measurements isolate RAG + intent."""
    mongo_db.save_conversation_turn = lambda session_id, message, answer: "000000000000000000000001"
    chat_route.save_conversation_turn = mongo_db.save_conversation_turn
    mongo_db.get_conversations_collection = lambda: _NoopCollection()
    mongo_db.get_leads_collection = lambda: _NoopCollection()
    lead_scoring.get_leads_collection = mongo_db.get_leads_collection


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LegacyChatReq(BaseModel):
    session_id: str
    message: str


def _build_legacy_app() -> FastAPI:
    """Reproduce pre-optimization /api/chat (cold FAISS load + blocking intent classification)."""
    legacy = FastAPI()

    @legacy.post("/api/chat_legacy")
    def chat_legacy(req: _LegacyChatReq):
        clear_rag_caches()
        res = query_rag_pipeline(query=req.message, session_id=req.session_id)
        intent_res = classify_intent(req.message)
        return {
            "answer": res["answer"],
            "sources": res["sources"],
            "intent": intent_res.get("intent", "Support"),
        }

    return legacy


def _start_server(asgi_app: FastAPI, port: int) -> uvicorn.Server:
    config = uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    return server


def _bench_endpoint(
    client: httpx.Client,
    url: str,
    queries: List[Dict[str, Any]],
    pace_ms: int,
    label: str,
) -> List[float]:
    # Warmup
    client.post(url, json={"session_id": f"{label}_warmup", "message": queries[0]["query"]}, timeout=120.0)
    memory_manager.clear_session(f"{label}_warmup")

    latencies: List[float] = []
    for idx, q in enumerate(queries, start=1):
        sid = f"{label}_{idx}"
        t0 = time.perf_counter()
        resp = client.post(url, json={"session_id": sid, "message": q["query"]}, timeout=120.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        latencies.append(elapsed_ms)
        memory_manager.clear_session(sid)
        print(f"  [{label}] {idx:02d}/{len(queries)} {q['id']} -> {elapsed_ms:.1f} ms", flush=True)
        if pace_ms > 0 and idx < len(queries):
            time.sleep(pace_ms / 1000.0)
    return latencies


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /api/chat Before vs After critical-path latency.")
    parser.add_argument("--num-queries", type=int, default=10)
    parser.add_argument("--pace-ms", type=int, default=2500)
    parser.add_argument("--cooldown-s", type=int, default=30)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "chat_endpoint_results.json",
    )
    args = parser.parse_args()

    _patch_in_memory_stubs()
    prod_app.dependency_overrides[get_current_user] = lambda: "bench_user"

    queries = json.loads((PROJECT_ROOT / "benchmarks" / "test_queries.json").read_text(encoding="utf-8"))[: args.num_queries]

    prod_port = _find_free_port()
    legacy_port = _find_free_port()

    prod_server = _start_server(prod_app, prod_port)
    legacy_server = _start_server(_build_legacy_app(), legacy_port)

    try:
        with httpx.Client() as client:
            print("Running Legacy /api/chat (cold FAISS + sync classify_intent)...", flush=True)
            legacy_lats = _bench_endpoint(
                client,
                f"http://127.0.0.1:{legacy_port}/api/chat_legacy",
                queries,
                pace_ms=args.pace_ms,
                label="legacy",
            )

            print(f"Cooling down {args.cooldown_s}s so RPM quota resets cleanly...", flush=True)
            time.sleep(args.cooldown_s)
            print("Running Optimized /api/chat (cached FAISS + BackgroundTasks intent)...", flush=True)
            # Warm cache once before warmup request; warmup request itself populates cache
            clear_rag_caches()
            opt_lats = _bench_endpoint(
                client,
                f"http://127.0.0.1:{prod_port}/api/chat",
                queries,
                pace_ms=args.pace_ms,
                label="optimized",
            )
    finally:
        prod_server.should_exit = True
        legacy_server.should_exit = True

    legacy_stats = summarize_latencies(legacy_lats)
    opt_stats = summarize_latencies(opt_lats)
    p50_reduction_pct = round((1.0 - (opt_stats["p50_ms"] / legacy_stats["p50_ms"])) * 100.0, 1) if legacy_stats["p50_ms"] else 0.0
    p95_reduction_pct = round((1.0 - (opt_stats["p95_ms"] / legacy_stats["p95_ms"])) * 100.0, 1) if legacy_stats["p95_ms"] else 0.0

    results = {
        "num_queries": len(queries),
        "pace_ms": args.pace_ms,
        "legacy_before": legacy_stats,
        "optimized_after": opt_stats,
        "p50_latency_reduction_pct": p50_reduction_pct,
        "p95_latency_reduction_pct": p95_reduction_pct,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n## HTTP /api/chat Critical-Path Comparison")
    print("| Variant | p50 (ms) | p95 (ms) | Mean (ms) |")
    print("|---|---:|---:|---:|")
    print(f"| Before (Cold FAISS + Sync Intent LLM) | {legacy_stats['p50_ms']:.2f} | {legacy_stats['p95_ms']:.2f} | {legacy_stats['mean_ms']:.2f} |")
    print(f"| After (Cached FAISS + BackgroundTasks Intent) | {opt_stats['p50_ms']:.2f} | {opt_stats['p95_ms']:.2f} | {opt_stats['mean_ms']:.2f} |")
    print(f"\nReduction: p50 {p50_reduction_pct:.1f}%, p95 {p95_reduction_pct:.1f}%")


if __name__ == "__main__":
    main()
