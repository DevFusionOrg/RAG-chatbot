"""End-to-end stage latency (with TTFT), retrieval ablation, and answer-quality benchmark.

Usage:
    python -m benchmarks.run_eval
    python -m benchmarks.run_eval --skip-llm
"""

import argparse
import concurrent.futures
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.vectorstores import FAISS

from app.core.config import settings
from app.services.ingest_service import load_and_split_file
from app.services.rag_service import (
    _extract_text_content,
    get_embeddings,
    get_llm,
    query_rag_pipeline,
    retrieve_with_timings,
)
from benchmarks.metrics import (
    aggregate_retrieval_metrics,
    evaluate_answer_quality,
    evaluate_retrieval_query,
    evaluate_unanswerable_refusal,
    summarize_latencies,
)

T = TypeVar("T")


def _extract_retry_delay_seconds(err_msg: str, default: float = 25.0) -> float:
    """Parse Gemini retryDelay from a 429 RESOURCE_EXHAUSTED message."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_msg, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    match = re.search(r"retryDelay['\"]?:\s*['\"](\d+(?:\.\d+)?)s['\"]", err_msg)
    if match:
        return float(match.group(1)) + 2.0
    return default


def call_with_rate_limit_retry(
    fn: Callable[[], T],
    max_retries: int = 6,
    call_timeout_s: float = 40.0,
) -> T:
    """Invoke an API-backed function with a hard timeout and clean retry outside timing."""
    for attempt in range(max_retries + 1):
        try:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(fn)
            try:
                return future.result(timeout=call_timeout_s)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
        except Exception as exc:
            msg = str(exc)
            is_transient = (
                "429" in msg
                or "RESOURCE_EXHAUSTED" in msg
                or "503" in msg
                or "UNAVAILABLE" in msg
                or isinstance(exc, concurrent.futures.TimeoutError)
                or "timed out" in msg.lower()
            )
            if not is_transient or attempt >= max_retries:
                raise
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            wait_s = _extract_retry_delay_seconds(msg) if is_rate_limit else 5.0
            reason = "429 quota limit" if is_rate_limit else "transient/timeout error"
            print(
                f"  [retry] Hit {reason}; sleeping {wait_s:.1f}s before clean retry "
                f"({attempt + 1}/{max_retries})...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry state")


def _get_judge_llm() -> Any:
    """Build a deterministic (temperature=0) judge LLM matching the active provider."""
    if settings.GEMINI_API_KEY:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.0,
            timeout=30.0,
            max_retries=1,
        )
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=settings.OPENAI_API_KEY,
            temperature=0.0,
        )
    raise ValueError("No LLM API key configured for judge.")


def build_faiss_index_from_dir(
    corpus_dir: Path,
    embeddings: Any,
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[FAISS, Dict[str, Any]]:
    """Chunk all supported corpus files and build an in-memory FAISS index."""
    files = sorted(
        p for p in corpus_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".pdf", ".docx"}
    )
    if not files:
        raise FileNotFoundError(f"No supported corpus files found in '{corpus_dir}'.")

    all_chunks: List[Any] = []
    for file_path in files:
        all_chunks.extend(
            load_and_split_file(
                str(file_path),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    def _build() -> Tuple[FAISS, float]:
        t0 = time.perf_counter()
        index = FAISS.from_documents(all_chunks, embeddings)
        return index, (time.perf_counter() - t0) * 1000.0

    db, build_ms = call_with_rate_limit_retry(_build)

    stats = {
        "num_files": len(files),
        "num_chunks": len(all_chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "avg_chunk_chars": round(
            sum(len(c.page_content) for c in all_chunks) / len(all_chunks), 1
        ),
        "index_build_ms": round(build_ms, 2),
    }
    return db, stats


def measure_cold_index_load_ms(db: FAISS, embeddings: Any) -> float:
    """Measure cold disk load latency for FAISS.load_local on the built index."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db.save_local(tmpdir)
        t0 = time.perf_counter()
        FAISS.load_local(tmpdir, embeddings, allow_dangerous_deserialization=True)
        return round((time.perf_counter() - t0) * 1000.0, 2)


def _timed_embed_query(embeddings: Any, query: str) -> Tuple[List[float], float]:
    """Embed a single query cleanly (retrying outside timing if rate-limited)."""
    def _call() -> Tuple[List[float], float]:
        t0 = time.perf_counter()
        vec = embeddings.embed_query(query)
        return vec, (time.perf_counter() - t0) * 1000.0

    return call_with_rate_limit_retry(_call)


def judge_rag_answer(
    judge_llm: Any,
    query: str,
    sources: Sequence[Dict[str, Any]],
    answer: str,
) -> Dict[str, Any]:
    """Grade faithfulness and completeness (1-5) of a generated RAG answer."""
    context = "\n\n".join(f"[{Path(str(s.get('source', ''))).name}]\n{s.get('content', '')}" for s in sources)
    prompt_text = (
        "You are a strict RAG evaluation judge. Score the Answer against the Context and Question.\n"
        "Return ONLY valid JSON: {\"faithfulness\": <1-5>, \"completeness\": <1-5>, \"reason\": \"<brief>\"}\n"
        "- faithfulness: 5 = every factual claim is supported by Context with no hallucinations; 1 = contradicts/invents.\n"
        "- completeness: 5 = directly and accurately answers all parts of Question using Context; 1 = misses/refuses despite Context.\n\n"
        f"Question: {query}\n\nContext:\n{context}\n\nAnswer:\n{answer}\n\nJSON:"
    )

    def _invoke() -> Dict[str, Any]:
        resp = judge_llm.invoke(prompt_text)
        raw = _extract_text_content(getattr(resp, "content", resp)).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        faith = max(1, min(5, int(data.get("faithfulness", 1))))
        comp = max(1, min(5, int(data.get("completeness", 1))))
        return {
            "faithfulness": faith,
            "completeness": comp,
            "judge_pass": 1.0 if (faith >= 4 and comp >= 4) else 0.0,
            "reason": str(data.get("reason", ""))[:180],
        }

    try:
        return call_with_rate_limit_retry(_invoke)
    except Exception as exc:
        return {
            "faithfulness": 0,
            "completeness": 0,
            "judge_pass": 0.0,
            "reason": f"judge_error: {exc}",
        }


def run_latency_benchmark(
    queries: Sequence[Dict[str, Any]],
    db: FAISS,
    embeddings: Any,
    llm: Any,
    top_k: int = 4,
    skip_llm: bool = False,
    pace_ms: int = 1500,
) -> Tuple[Dict[str, Any], List[List[float]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run all queries against the production pipeline with streaming TTFT and pacing."""
    warmup_query = queries[0]["query"]
    print("Running warmup query (excluded from latency statistics)...", flush=True)
    warmup_vec, _ = _timed_embed_query(embeddings, warmup_query)
    if not skip_llm:
        call_with_rate_limit_retry(
            lambda: query_rag_pipeline(
                query=warmup_query,
                db=db,
                embeddings=embeddings,
                llm=llm,
                k=top_k,
                query_vector=warmup_vec,
                measure_ttft=True,
            )
        )
        if pace_ms > 0:
            time.sleep(pace_ms / 1000.0)

    query_vectors: List[List[float]] = []
    per_query_records: List[Dict[str, Any]] = []
    baseline_outputs: List[Dict[str, Any]] = []

    embed_latencies: List[float] = []
    faiss_latencies: List[float] = []
    retrieval_latencies: List[float] = []
    ttft_latencies: List[float] = []
    llm_latencies: List[float] = []
    total_latencies: List[float] = []

    total_n = len(queries)
    for idx, item in enumerate(queries, start=1):
        q_text = item["query"]
        q_vec, embed_ms = _timed_embed_query(embeddings, q_text)
        query_vectors.append(q_vec)

        if skip_llm:
            sources, ret_timings = retrieve_with_timings(
                query=q_text,
                db=db,
                embeddings=embeddings,
                k=top_k,
                query_vector=q_vec,
            )
            timings = {
                "embed_ms": round(embed_ms, 3),
                "faiss_search_ms": ret_timings["faiss_search_ms"],
                "retrieval_ms": round(embed_ms + ret_timings["faiss_search_ms"], 3),
                "ttft_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": round(embed_ms + ret_timings["faiss_search_ms"], 3),
            }
            answer = ""
        else:
            res = call_with_rate_limit_retry(
                lambda q=q_text, v=q_vec: query_rag_pipeline(
                    query=q,
                    db=db,
                    embeddings=embeddings,
                    llm=llm,
                    k=top_k,
                    query_vector=v,
                    measure_ttft=True,
                )
            )
            raw_timings = res["timings_ms"]
            faiss_ms = raw_timings["faiss_search_ms"]
            ttft_ms = raw_timings.get("ttft_ms", raw_timings["llm_ms"])
            llm_ms = raw_timings["llm_ms"]
            retrieval_ms = round(embed_ms + faiss_ms, 3)
            timings = {
                "embed_ms": round(embed_ms, 3),
                "faiss_search_ms": faiss_ms,
                "retrieval_ms": retrieval_ms,
                "ttft_ms": ttft_ms,
                "llm_ms": llm_ms,
                "total_ms": round(embed_ms + raw_timings["total_ms"], 3),
            }
            sources = res["sources"]
            answer = res["answer"]

        embed_latencies.append(timings["embed_ms"])
        faiss_latencies.append(timings["faiss_search_ms"])
        retrieval_latencies.append(timings["retrieval_ms"])
        if not skip_llm:
            ttft_latencies.append(timings["ttft_ms"])
            llm_latencies.append(timings["llm_ms"])
        total_latencies.append(timings["total_ms"])

        print(
            f"  [{idx:02d}/{total_n}] {item['id']} | embed={timings['embed_ms']:.1f}ms "
            f"faiss={timings['faiss_search_ms']:.2f}ms ttft={timings['ttft_ms']:.1f}ms "
            f"llm={timings['llm_ms']:.1f}ms total={timings['total_ms']:.1f}ms",
            flush=True,
        )

        per_query_records.append({
            "id": item["id"],
            "category": item["category"],
            "query": q_text,
            "timings_ms": timings,
            "top1_l2_score": sources[0]["score"] if sources else None,
            "answer_chars": len(answer),
            "num_sources": len(sources),
        })
        baseline_outputs.append({
            "id": item["id"],
            "answer": answer,
            "sources": sources,
        })

        if not skip_llm and pace_ms > 0 and idx < total_n:
            time.sleep(pace_ms / 1000.0)

    in_corpus_scores = [r["top1_l2_score"] for r in per_query_records if r["category"] != "unanswerable" and r["top1_l2_score"] is not None]
    out_corpus_scores = [r["top1_l2_score"] for r in per_query_records if r["category"] == "unanswerable" and r["top1_l2_score"] is not None]

    summary = {
        "num_queries": len(queries),
        "top_k": top_k,
        "pace_ms": pace_ms,
        "skip_llm": skip_llm,
        "top1_l2_distance": {
            "in_corpus": summarize_latencies(in_corpus_scores),
            "out_of_corpus": summarize_latencies(out_corpus_scores),
        },
        "stages": {
            "query_embedding": summarize_latencies(embed_latencies),
            "faiss_search": summarize_latencies(faiss_latencies),
            "retrieval_total": summarize_latencies(retrieval_latencies),
            "llm_ttft": summarize_latencies(ttft_latencies) if not skip_llm else None,
            "llm_generation": summarize_latencies(llm_latencies) if not skip_llm else None,
            "end_to_end": summarize_latencies(total_latencies),
        },
    }
    return summary, query_vectors, per_query_records, baseline_outputs


def run_retrieval_ablation(
    queries: Sequence[Dict[str, Any]],
    query_vectors: Sequence[List[float]],
    indices_by_chunk_size: Dict[int, FAISS],
    embeddings: Any,
    top_k_values: Sequence[int] = (3, 4, 5),
) -> List[Dict[str, Any]]:
    """Evaluate retrieval quality and FAISS search speed across chunk_size x top_k on answerable queries."""
    answerable_pairs = [(q, v) for q, v in zip(queries, query_vectors) if q["category"] != "unanswerable"]
    max_k = max(top_k_values)
    ablation_rows: List[Dict[str, Any]] = []

    for chunk_size, db in sorted(indices_by_chunk_size.items()):
        cached_results: List[Tuple[List[Dict[str, Any]], float]] = []
        for item, q_vec in answerable_pairs:
            sources, timings = retrieve_with_timings(
                query=item["query"],
                db=db,
                embeddings=embeddings,
                k=max_k,
                query_vector=q_vec,
            )
            cached_results.append((sources, timings["faiss_search_ms"]))

        for k in top_k_values:
            per_query = []
            single_doc_results = []
            multi_doc_results = []
            faiss_ms_list = []

            for (item, _), (full_sources, faiss_ms) in zip(answerable_pairs, cached_results):
                top_sources = full_sources[:k]
                metrics = evaluate_retrieval_query(
                    retrieved_sources=top_sources,
                    expected_sources=item["expected_sources"],
                    required_facts=item["required_facts"],
                )
                per_query.append(metrics)
                faiss_ms_list.append(faiss_ms)
                if item["category"] == "multi_doc":
                    multi_doc_results.append(metrics)
                else:
                    single_doc_results.append(metrics)

            overall = aggregate_retrieval_metrics(per_query)
            ablation_rows.append({
                "chunk_size": chunk_size,
                "top_k": k,
                **overall,
                "single_doc_fact_hit_rate": aggregate_retrieval_metrics(single_doc_results)["fact_hit_rate"],
                "multi_doc_fact_hit_rate": aggregate_retrieval_metrics(multi_doc_results)["fact_hit_rate"],
                "multi_doc_recall": aggregate_retrieval_metrics(multi_doc_results)["doc_recall"],
                "faiss_search_latency": summarize_latencies(faiss_ms_list),
            })

    return ablation_rows


def judge_rag_answers_batch(
    judge_llm: Any,
    query: str,
    category: str,
    candidates: Sequence[Tuple[str, Sequence[Dict[str, Any]], str]],
) -> Dict[str, Dict[str, Any]]:
    """Score multiple config answers for one query in a single strict judge call."""
    blocks: List[str] = []
    for label, sources, answer in candidates:
        ctx = "\n".join(
            f"[{Path(str(s.get('source', ''))).name}] {s.get('content', '')}"
            for s in sources
        )
        blocks.append(f"=== Candidate {label} ===\nContext:\n{ctx}\n\nAnswer:\n{answer}")

    if category == "unanswerable":
        rubric = (
            "Note: This question is OUT-OF-CORPUS (unanswerable from the documents).\n"
            "- faithfulness (1-5): 5 = explicitly refuses/states the documents do not contain the answer without inventing facts; 1 = hallucinates policy details.\n"
            "- completeness (1-5): 5 = clearly declines to guess; 1 = fabricates an answer.\n\n"
        )
    else:
        rubric = (
            "- faithfulness (1-5): 5 = every claim and number is strictly supported by that candidate's Context; 1 = contradicts/invents.\n"
            "- completeness (1-5): 5 = states EVERY specific number, deadline, and condition asked in Question; 4 = minor phrasing omission; <=3 = misses any asked fact or sub-question.\n\n"
        )

    prompt_text = (
        "You are a strict RAG evaluation judge. For EACH candidate below, score its Answer against its own Context and the Question.\n"
        "Return ONLY valid JSON keyed by candidate label, e.g.:\n"
        '{"300_3": {"faithfulness": 5, "completeness": 5}, "500_4": {"faithfulness": 5, "completeness": 5}, "300_5": {"faithfulness": 5, "completeness": 5}}\n'
        + rubric
        + f"Question: {query}\n\n" + "\n\n".join(blocks) + "\n\nJSON:"
    )

    def _invoke() -> Dict[str, Dict[str, Any]]:
        resp = judge_llm.invoke(prompt_text)
        raw = _extract_text_content(getattr(resp, "content", resp)).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        parsed: Dict[str, Dict[str, Any]] = {}
        for label, _, _ in candidates:
            entry = data.get(label, {})
            faith = max(1, min(5, int(entry.get("faithfulness", 1))))
            comp = max(1, min(5, int(entry.get("completeness", 1))))
            parsed[label] = {
                "faithfulness": faith,
                "completeness": comp,
                "judge_pass": 1.0 if (faith >= 4 and comp >= 4) else 0.0,
            }
        return parsed

    try:
        return call_with_rate_limit_retry(_invoke)
    except Exception:
        return {
            label: {"faithfulness": 0, "completeness": 0, "judge_pass": 0.0}
            for label, _, _ in candidates
        }


def run_answer_quality_ablation(
    queries: Sequence[Dict[str, Any]],
    query_vectors: Sequence[List[float]],
    indices_by_chunk_size: Dict[int, FAISS],
    embeddings: Any,
    llm: Any,
    judge_llm: Optional[Any],
    baseline_outputs: Sequence[Dict[str, Any]],
    configs: Sequence[Tuple[int, int]] = ((300, 3), (500, 4), (300, 5)),
    pace_ms: int = 3200,
) -> List[Dict[str, Any]]:
    """Evaluate downstream answer fact accuracy, citation recall, and judge scores."""
    n = len(queries)
    per_config_outputs: Dict[Tuple[int, int], List[Tuple[str, List[Dict[str, Any]]]]] = {}

    for chunk_size, k in configs:
        print(f"Generating answers for chunk_size={chunk_size}, top_k={k}...", flush=True)
        db = indices_by_chunk_size[chunk_size]
        reuse_baseline = (chunk_size == 500 and k == 4 and len(baseline_outputs) == n)
        outputs: List[Tuple[str, List[Dict[str, Any]]]] = []

        for idx, (item, q_vec) in enumerate(zip(queries, query_vectors)):
            if reuse_baseline:
                outputs.append((baseline_outputs[idx]["answer"], baseline_outputs[idx]["sources"]))
            else:
                res = call_with_rate_limit_retry(
                    lambda q=item["query"], v=q_vec, d=db, topk=k: query_rag_pipeline(
                        query=q,
                        db=d,
                        embeddings=embeddings,
                        llm=llm,
                        k=topk,
                        query_vector=v,
                    )
                )
                outputs.append((res["answer"], res["sources"]))
                if pace_ms > 0:
                    time.sleep(pace_ms / 1000.0)
                if (idx + 1) % 10 == 0 or idx + 1 == n:
                    print(f"  [{idx + 1:02d}/{n}] generated for {chunk_size}/k={k}", flush=True)
        per_config_outputs[(chunk_size, k)] = outputs

    judge_by_config: Dict[Tuple[int, int], List[Dict[str, Any]]] = {cfg: [] for cfg in configs}
    if judge_llm is not None:
        print(f"Running batched strict LLM-as-a-Judge grading across all {n} queries...", flush=True)
        for idx, item in enumerate(queries):
            candidates = [
                (f"{cs}_{k}", per_config_outputs[(cs, k)][idx][1], per_config_outputs[(cs, k)][idx][0])
                for cs, k in configs
            ]
            j_res = judge_rag_answers_batch(judge_llm, item["query"], item["category"], candidates)
            for cs, k in configs:
                judge_by_config[(cs, k)].append(j_res[f"{cs}_{k}"])
            if pace_ms > 0 and idx + 1 < n:
                time.sleep(pace_ms / 1000.0)
            if (idx + 1) % 10 == 0 or idx + 1 == n:
                print(f"  [{idx + 1:02d}/{n}] judged", flush=True)

    rows: List[Dict[str, Any]] = []
    answerable_indices = [i for i, q in enumerate(queries) if q["category"] != "unanswerable"]
    unanswerable_indices = [i for i, q in enumerate(queries) if q["category"] == "unanswerable"]
    n_ans = len(answerable_indices) or 1
    n_unans = len(unanswerable_indices) or 1

    for chunk_size, k in configs:
        fact_hits: List[float] = []
        fact_recalls: List[float] = []
        citation_recalls: List[float] = []
        for idx in answerable_indices:
            item = queries[idx]
            answer, sources = per_config_outputs[(chunk_size, k)][idx]
            ans_metrics = evaluate_answer_quality(
                answer=answer,
                retrieved_sources=sources,
                expected_sources=item["expected_sources"],
                required_facts=item["required_facts"],
            )
            fact_hits.append(ans_metrics["answer_fact_hit"])
            fact_recalls.append(ans_metrics["answer_fact_recall"])
            citation_recalls.append(ans_metrics["citation_recall"])

        refusals = [
            evaluate_unanswerable_refusal(per_config_outputs[(chunk_size, k)][idx][0])
            for idx in unanswerable_indices
        ]

        row: Dict[str, Any] = {
            "chunk_size": chunk_size,
            "top_k": k,
            "num_answerable": len(answerable_indices),
            "num_unanswerable": len(unanswerable_indices),
            "answer_fact_hit_rate": round(sum(fact_hits) / n_ans, 4),
            "answer_fact_recall": round(sum(fact_recalls) / n_ans, 4),
            "citation_recall": round(sum(citation_recalls) / n_ans, 4),
            "unanswerable_refusal_rate": round(sum(refusals) / n_unans, 4) if unanswerable_indices else None,
        }
        if judge_llm is not None:
            j_all = judge_by_config[(chunk_size, k)]
            j_ans = [j_all[i] for i in answerable_indices]
            j_unans = [j_all[i] for i in unanswerable_indices]
            valid_ans = [j for j in j_ans if j["faithfulness"] > 0]
            denom = len(valid_ans) or 1
            row["judge_valid_answerable"] = len(valid_ans)
            row["judge_errors_answerable"] = len(j_ans) - len(valid_ans)
            row["avg_faithfulness"] = round(sum(j["faithfulness"] for j in valid_ans) / denom, 2)
            row["avg_completeness"] = round(sum(j["completeness"] for j in valid_ans) / denom, 2)
            row["judge_pass_rate"] = round(sum(j["judge_pass"] for j in valid_ans) / denom, 4)
            if j_unans:
                valid_unans = [j for j in j_unans if j["faithfulness"] > 0]
                u_denom = len(valid_unans) or 1
                row["judge_refusal_pass_rate"] = round(sum(j["judge_pass"] for j in valid_unans) / u_denom, 4)
        rows.append(row)

    return rows


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Render a concise Markdown summary of stage latency, retrieval, and answer quality."""
    lines: List[str] = []
    meta = report["metadata"]
    lines.append("## Stage Latency Breakdown (Paced + Streaming TTFT)")
    lines.append(
        f"Measured over **{meta['num_queries']}** queries "
        f"(`chunk_size={meta['baseline_chunk_size']}`, `overlap={meta['chunk_overlap']}`, `top_k={meta['baseline_top_k']}`, "
        f"`pace_ms={report['latency_benchmark']['pace_ms']}`, warm in-memory FAISS; cold `FAISS.load_local` = {meta['cold_index_load_ms']} ms)."
    )
    lines.append("")
    lines.append("| Pipeline Stage | p50 (ms) | p95 (ms) | Mean (ms) | Share of E2E (p50) |")
    lines.append("|---|---:|---:|---:|---:|")

    stages = report["latency_benchmark"]["stages"]
    e2e_p50 = stages["end_to_end"]["p50_ms"] or 1.0
    stage_labels = [
        ("Query Embedding (`gemini-embedding-001`)", stages["query_embedding"]),
        ("FAISS Vector Search (Local CPU)", stages["faiss_search"]),
        ("**Retrieval Subtotal (Embed + FAISS)**", stages["retrieval_total"]),
        ("LLM Time-to-First-Token (`TTFT`)", stages.get("llm_ttft")),
        ("LLM Generation Total (`gemini-3.1-flash-lite`)", stages["llm_generation"]),
        ("**End-to-End RAG Pipeline**", stages["end_to_end"]),
    ]
    for label, stats in stage_labels:
        if stats is None:
            continue
        share = (stats["p50_ms"] / e2e_p50) * 100.0
        lines.append(
            f"| {label} | {stats['p50_ms']:.2f} | {stats['p95_ms']:.2f} | {stats['mean_ms']:.2f} | {share:.1f}% |"
        )

    lines.append("")
    lines.append("## Retrieval Ablation (`chunk_size` x `top_k`)")
    lines.append("")
    lines.append(
        "| Chunk Size | Top-k | Doc Hit@k | Doc Recall@k | MRR@k | Fact Hit@k | Multi-Doc Fact Hit@k | Avg Context (chars) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["retrieval_ablation"]:
        lines.append(
            f"| {row['chunk_size']} | {row['top_k']} | "
            f"{row['doc_hit_rate'] * 100:.1f}% | {row['doc_recall'] * 100:.1f}% | "
            f"{row['doc_mrr']:.3f} | {row['fact_hit_rate'] * 100:.1f}% | "
            f"{row['multi_doc_fact_hit_rate'] * 100:.1f}% | {row['avg_context_chars']:.0f} |"
        )

    if report.get("answer_quality_ablation"):
        lines.append("")
        lines.append("## End-to-End Answer Quality Ablation")
        lines.append("")
        lines.append(
            "| Chunk Size | Top-k | Answer Fact Hit | Answer Fact Recall | Citation Recall | Faithfulness (1-5) | Completeness (1-5) | Judge Pass | Refusal Acc |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report["answer_quality_ablation"]:
            judge_cell = f"{row['judge_pass_rate'] * 100:.1f}%" if "judge_pass_rate" in row else "-"
            refusal_cell = f"{row['unanswerable_refusal_rate'] * 100:.1f}%" if row.get("unanswerable_refusal_rate") is not None else "-"
            lines.append(
                f"| {row['chunk_size']} | {row['top_k']} | "
                f"{row['answer_fact_hit_rate'] * 100:.1f}% | {row['answer_fact_recall'] * 100:.1f}% | "
                f"{row['citation_recall'] * 100:.1f}% | {row.get('avg_faithfulness', '-')} | "
                f"{row.get('avg_completeness', '-')} | {judge_cell} | {refusal_cell} |"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG-chatbot latency, retrieval, and answer-quality benchmarks.")
    parser.add_argument("--queries", type=Path, default=PROJECT_ROOT / "benchmarks" / "test_queries.json")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "scratch")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "benchmarks" / "results.json")
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--baseline-top-k", type=int, default=4)
    parser.add_argument("--pace-ms", type=int, default=1500, help="Delay between LLM calls to avoid burst throttling.")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--skip-answer-ablation", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    with args.queries.open("r", encoding="utf-8") as f:
        queries = json.load(f)

    embeddings = get_embeddings()
    llm = None if args.skip_llm else get_llm()
    judge_llm = None if (args.skip_llm or args.skip_answer_ablation or args.skip_judge) else _get_judge_llm()

    chunk_sizes = [300, 500]
    indices: Dict[int, FAISS] = {}
    index_stats: Dict[str, Any] = {}
    for cs in chunk_sizes:
        print(f"Building FAISS index for chunk_size={cs}, overlap={args.chunk_overlap}...", flush=True)
        db, stats = build_faiss_index_from_dir(
            corpus_dir=args.corpus_dir,
            embeddings=embeddings,
            chunk_size=cs,
            chunk_overlap=args.chunk_overlap,
        )
        indices[cs] = db
        index_stats[str(cs)] = stats
        print(
            f"  Built {stats['num_chunks']} chunks (avg {stats['avg_chunk_chars']} chars) "
            f"in {stats['index_build_ms']:.1f} ms.",
            flush=True,
        )

    cold_load_ms = measure_cold_index_load_ms(indices[500], embeddings)

    latency_summary, query_vectors, per_query_latencies, baseline_outputs = run_latency_benchmark(
        queries=queries,
        db=indices[500],
        embeddings=embeddings,
        llm=llm,
        top_k=args.baseline_top_k,
        skip_llm=args.skip_llm,
        pace_ms=args.pace_ms,
    )

    ablation_rows = run_retrieval_ablation(
        queries=queries,
        query_vectors=query_vectors,
        indices_by_chunk_size=indices,
        embeddings=embeddings,
        top_k_values=(3, 4, 5),
    )

    answer_quality_rows: List[Dict[str, Any]] = []
    if not args.skip_llm and not args.skip_answer_ablation:
        answer_quality_rows = run_answer_quality_ablation(
            queries=queries,
            query_vectors=query_vectors,
            indices_by_chunk_size=indices,
            embeddings=embeddings,
            llm=llm,
            judge_llm=judge_llm,
            baseline_outputs=baseline_outputs,
            configs=((300, 3), (500, 4), (300, 5)),
            pace_ms=args.pace_ms,
        )

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "num_queries": len(queries),
            "num_single_doc": sum(1 for q in queries if q["category"] == "single_doc"),
            "num_multi_doc": sum(1 for q in queries if q["category"] == "multi_doc"),
            "num_unanswerable": sum(1 for q in queries if q["category"] == "unanswerable"),
            "embedding_model": getattr(embeddings, "model", "unknown"),
            "llm_model": getattr(llm, "model", getattr(llm, "model_name", "skipped")) if llm else "skipped",
            "baseline_chunk_size": 500,
            "chunk_overlap": args.chunk_overlap,
            "baseline_top_k": args.baseline_top_k,
            "cold_index_load_ms": cold_load_ms,
            "index_stats": index_stats,
        },
        "latency_benchmark": latency_summary,
        "retrieval_ablation": ablation_rows,
        "answer_quality_ablation": answer_quality_rows,
        "per_query_latencies": per_query_latencies,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + format_markdown_summary(report))
    print(f"\nSaved full results to: {args.output_json}")


if __name__ == "__main__":
    main()
