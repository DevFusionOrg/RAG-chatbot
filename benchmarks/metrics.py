import math
from pathlib import Path
from typing import Any, Dict, List, Sequence


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty sequence."""
    if not values:
        return 0.0
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"Percentile must be between 0 and 100, got {pct}.")

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_latencies(values: Sequence[float]) -> Dict[str, float]:
    """Return summary statistics (mean, p50, p95, min, max) in milliseconds."""
    if not values:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }

    floats = [float(v) for v in values]
    return {
        "count": len(floats),
        "mean_ms": round(sum(floats) / len(floats), 2),
        "p50_ms": round(percentile(floats, 50.0), 2),
        "p95_ms": round(percentile(floats, 95.0), 2),
        "min_ms": round(min(floats), 2),
        "max_ms": round(max(floats), 2),
    }


def evaluate_retrieval_query(
    retrieved_sources: Sequence[Dict[str, Any]],
    expected_sources: Sequence[str],
    required_facts: Sequence[Sequence[str]],
) -> Dict[str, Any]:
    """Compute document-level and fact-level retrieval metrics for a single query."""
    expected_set = {Path(src).name for src in expected_sources}
    retrieved_names = [Path(str(item.get("source", ""))).name for item in retrieved_sources]
    retrieved_set = set(retrieved_names)

    doc_hit = 1.0 if (expected_set & retrieved_set) else 0.0
    doc_recall = (len(expected_set & retrieved_set) / len(expected_set)) if expected_set else 0.0

    doc_mrr = 0.0
    for rank, name in enumerate(retrieved_names, start=1):
        if name in expected_set:
            doc_mrr = 1.0 / rank
            break

    combined_text = "\n".join(str(item.get("content", "")) for item in retrieved_sources).lower()
    matched_facts = 0
    for variants in required_facts:
        if any(variant.lower() in combined_text for variant in variants):
            matched_facts += 1

    total_facts = len(required_facts)
    fact_recall = (matched_facts / total_facts) if total_facts else 1.0
    fact_hit = 1.0 if matched_facts == total_facts else 0.0

    context_chars = sum(len(str(item.get("content", ""))) for item in retrieved_sources)

    return {
        "doc_hit": doc_hit,
        "doc_recall": doc_recall,
        "doc_mrr": doc_mrr,
        "fact_hit": fact_hit,
        "fact_recall": fact_recall,
        "context_chars": context_chars,
        "retrieved_sources": retrieved_names,
    }


def aggregate_retrieval_metrics(per_query_results: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate retrieval metrics across a suite of evaluation queries."""
    n = len(per_query_results)
    if n == 0:
        return {
            "num_queries": 0,
            "doc_hit_rate": 0.0,
            "doc_recall": 0.0,
            "doc_mrr": 0.0,
            "fact_hit_rate": 0.0,
            "fact_recall": 0.0,
            "avg_context_chars": 0.0,
        }

    return {
        "num_queries": n,
        "doc_hit_rate": round(sum(r["doc_hit"] for r in per_query_results) / n, 4),
        "doc_recall": round(sum(r["doc_recall"] for r in per_query_results) / n, 4),
        "doc_mrr": round(sum(r["doc_mrr"] for r in per_query_results) / n, 4),
        "fact_hit_rate": round(sum(r["fact_hit"] for r in per_query_results) / n, 4),
        "fact_recall": round(sum(r["fact_recall"] for r in per_query_results) / n, 4),
        "avg_context_chars": round(sum(r["context_chars"] for r in per_query_results) / n, 1),
    }


def evaluate_answer_quality(
    answer: str,
    retrieved_sources: Sequence[Dict[str, Any]],
    expected_sources: Sequence[str],
    required_facts: Sequence[Sequence[str]],
) -> Dict[str, Any]:
    """Check whether the generated LLM answer covers required facts and cites expected sources."""
    answer_lower = answer.lower()
    matched_facts = 0
    for variants in required_facts:
        if any(variant.lower() in answer_lower for variant in variants):
            matched_facts += 1

    total_facts = len(required_facts)
    answer_fact_recall = (matched_facts / total_facts) if total_facts else 1.0
    answer_fact_hit = 1.0 if matched_facts == total_facts else 0.0

    expected_set = {Path(src).name for src in expected_sources}
    cited_set = {Path(str(item.get("source", ""))).name for item in retrieved_sources}
    citation_recall = (len(expected_set & cited_set) / len(expected_set)) if expected_set else 1.0

    return {
        "answer_fact_hit": answer_fact_hit,
        "answer_fact_recall": answer_fact_recall,
        "citation_recall": citation_recall,
        "answer_chars": len(answer),
    }


_REFUSAL_PHRASES = (
    "i don't know",
    "i do not know",
    "cannot be determined",
    "not mentioned",
    "not provided",
    "not specified",
    "no information",
    "does not contain",
    "do not contain",
    "not covered in the provided",
    "not included in the provided",
)


def evaluate_unanswerable_refusal(answer: str) -> float:
    """Return 1.0 if an unanswerable query receives an explicit abstention/refusal."""
    lower = answer.lower()
    return 1.0 if any(phrase in lower for phrase in _REFUSAL_PHRASES) else 0.0
