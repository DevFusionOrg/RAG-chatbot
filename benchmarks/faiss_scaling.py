"""FAISS vector-index scaling benchmark (IndexFlatL2 vs IVFFlat vs HNSWFlat).

Evaluates single-query p50/p95 search latency (ms) vs Recall@k against exact
IndexFlatL2 ground truth at N=10,000 and N=50,000 vectors (dim=3072).

Usage:
    python -m benchmarks.faiss_scaling
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.metrics import summarize_latencies


def generate_clustered_embeddings(
    num_vectors: int,
    num_queries: int,
    dim: int = 3072,
    num_clusters: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unit-normalized overlapping topic clusters matching semantic chunk geometry."""
    rng = np.random.default_rng(seed)
    centroids = rng.standard_normal((num_clusters, dim), dtype=np.float32)
    faiss.normalize_L2(centroids)

    noise_scale = np.float32(1.4 / np.sqrt(dim))
    cluster_ids = rng.integers(0, num_clusters, size=num_vectors)
    xb = centroids[cluster_ids] + rng.standard_normal((num_vectors, dim), dtype=np.float32) * noise_scale
    faiss.normalize_L2(xb)

    q_clusters = rng.integers(0, num_clusters, size=num_queries)
    xq = centroids[q_clusters] + rng.standard_normal((num_queries, dim), dtype=np.float32) * (noise_scale * np.float32(1.1))
    faiss.normalize_L2(xq)
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq)


def _measure_single_query_latencies(
    index: faiss.Index,
    xq: np.ndarray,
    k: int,
) -> tuple[List[float], np.ndarray]:
    """Measure per-query search latency (batch=1) and collect top-k neighbor IDs."""
    # Warmup
    index.search(xq[:1], k)

    latencies_ms: List[float] = []
    retrieved = np.empty((len(xq), k), dtype=np.int64)
    for i in range(len(xq)):
        q = xq[i : i + 1]
        t0 = time.perf_counter()
        _, ids = index.search(q, k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved[i] = ids[0]
    return latencies_ms, retrieved


def _recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute mean Recall@k against exact brute-force nearest neighbor IDs."""
    k = ground_truth.shape[1]
    hits = 0
    for pred_row, gt_row in zip(retrieved, ground_truth):
        hits += len(set(pred_row.tolist()) & set(gt_row.tolist()))
    return round(hits / (len(ground_truth) * k), 4)


def run_scaling_suite(
    sizes: Sequence[int] = (10_000, 50_000),
    num_queries: int = 200,
    dim: int = 3072,
    k: int = 5,
) -> List[Dict[str, Any]]:
    """Run Flat vs IVFFlat vs HNSWFlat latency/recall benchmarks for each corpus size."""
    rows: List[Dict[str, Any]] = []

    for n in sizes:
        print(f"Benchmarking FAISS indices at N={n:,}, dim={dim}, k={k}...", flush=True)
        xb, xq = generate_clustered_embeddings(num_vectors=n, num_queries=num_queries, dim=dim)

        # 1. Exact brute-force baseline (IndexFlatL2)
        t0 = time.perf_counter()
        flat_idx = faiss.IndexFlatL2(dim)
        flat_idx.add(xb)
        flat_build_ms = (time.perf_counter() - t0) * 1000.0
        flat_lats, gt_ids = _measure_single_query_latencies(flat_idx, xq, k=k)
        rows.append({
            "num_vectors": n,
            "dim": dim,
            "k": k,
            "index_type": "IndexFlatL2 (Exact)",
            "param": "-",
            "build_ms": round(flat_build_ms, 1),
            "recall_at_k": 1.0,
            "latency": summarize_latencies(flat_lats),
        })

        # 2. IVFFlat (nlist = int(sqrt(N)))
        nlist = max(16, int(np.sqrt(n)))
        quantizer = faiss.IndexFlatL2(dim)
        ivf_idx = faiss.IndexIVFFlat(quantizer, dim, nlist)
        t0 = time.perf_counter()
        ivf_idx.train(xb)
        ivf_idx.add(xb)
        ivf_build_ms = (time.perf_counter() - t0) * 1000.0

        for nprobe in (1, 4, 16):
            ivf_idx.nprobe = nprobe
            lats, pred_ids = _measure_single_query_latencies(ivf_idx, xq, k=k)
            rows.append({
                "num_vectors": n,
                "dim": dim,
                "k": k,
                "index_type": f"IndexIVFFlat (nlist={nlist})",
                "param": f"nprobe={nprobe}",
                "build_ms": round(ivf_build_ms, 1),
                "recall_at_k": _recall_at_k(pred_ids, gt_ids),
                "latency": summarize_latencies(lats),
            })

        # 3. HNSWFlat (M=32, efConstruction=64)
        hnsw_idx = faiss.IndexHNSWFlat(dim, 32)
        hnsw_idx.hnsw.efConstruction = 64
        t0 = time.perf_counter()
        hnsw_idx.add(xb)
        hnsw_build_ms = (time.perf_counter() - t0) * 1000.0

        for ef_search in (16, 64, 128):
            hnsw_idx.hnsw.efSearch = ef_search
            lats, pred_ids = _measure_single_query_latencies(hnsw_idx, xq, k=k)
            rows.append({
                "num_vectors": n,
                "dim": dim,
                "k": k,
                "index_type": "IndexHNSWFlat (M=32)",
                "param": f"efSearch={ef_search}",
                "build_ms": round(hnsw_build_ms, 1),
                "recall_at_k": _recall_at_k(pred_ids, gt_ids),
                "latency": summarize_latencies(lats),
            })

    return rows


def format_scaling_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    """Format scaling rows as a concise Markdown table."""
    lines = [
        "| Vectors (N) | Index Type | Parameter | Recall@5 | p50 (ms) | p95 (ms) | Build (ms) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lat = r["latency"]
        lines.append(
            f"| {r['num_vectors']:,} | {r['index_type']} | {r['param']} | "
            f"{r['recall_at_k'] * 100:.1f}% | {lat['p50_ms']:.3f} | {lat['p95_ms']:.3f} | {r['build_ms']:.0f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FAISS index scaling (Flat vs IVFFlat vs HNSWFlat).")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "faiss_scaling_results.json",
    )
    args = parser.parse_args()

    rows = run_scaling_suite()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n" + format_scaling_markdown(rows))
    print(f"\nSaved FAISS scaling results to: {args.output_json}")


if __name__ == "__main__":
    main()
