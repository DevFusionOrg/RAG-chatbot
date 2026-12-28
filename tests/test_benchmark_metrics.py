import unittest
from pathlib import Path

from app.services.ingest_service import load_and_split_file
from app.services.rag_service import _extract_text_content, clear_rag_caches
from benchmarks.faiss_scaling import generate_clustered_embeddings
from benchmarks.metrics import (
    aggregate_retrieval_metrics,
    evaluate_answer_quality,
    evaluate_retrieval_query,
    evaluate_unanswerable_refusal,
    percentile,
    summarize_latencies,
)


class TestBenchmarkMetrics(unittest.TestCase):
    def test_percentile_and_summary(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(percentile(vals, 50.0), 30.0)
        self.assertAlmostEqual(percentile(vals, 0.0), 10.0)
        self.assertAlmostEqual(percentile(vals, 100.0), 50.0)

        summary = summarize_latencies(vals)
        self.assertEqual(summary["count"], 5)
        self.assertAlmostEqual(summary["mean_ms"], 30.0)
        self.assertAlmostEqual(summary["p50_ms"], 30.0)
        self.assertAlmostEqual(summary["p95_ms"], 48.0)

    def test_evaluate_retrieval_query_single_and_multi_doc(self):
        retrieved = [
            {"source": "scratch\\sample_remote_work.txt", "content": "All access must go through corporate VPN."},
            {"source": "scratch\\sample_wellness.txt", "content": "Monthly allowance is $75."},
            {"source": "scratch\\sample_office_stipend.txt", "content": "Home office setup stipend up to $500."},
        ]
        res = evaluate_retrieval_query(
            retrieved_sources=retrieved,
            expected_sources=["sample_remote_work.txt", "sample_office_stipend.txt"],
            required_facts=[["corporate vpn"], ["$500"]],
        )
        self.assertEqual(res["doc_hit"], 1.0)
        self.assertEqual(res["doc_recall"], 1.0)
        self.assertEqual(res["doc_mrr"], 1.0)
        self.assertEqual(res["fact_hit"], 1.0)
        self.assertEqual(res["fact_recall"], 1.0)

        partial = evaluate_retrieval_query(
            retrieved_sources=retrieved[:1],
            expected_sources=["sample_remote_work.txt", "sample_office_stipend.txt"],
            required_facts=[["corporate vpn"], ["$500"]],
        )
        self.assertEqual(partial["doc_hit"], 1.0)
        self.assertEqual(partial["doc_recall"], 0.5)
        self.assertEqual(partial["fact_hit"], 0.0)
        self.assertEqual(partial["fact_recall"], 0.5)

        agg = aggregate_retrieval_metrics([res, partial])
        self.assertEqual(agg["num_queries"], 2)
        self.assertEqual(agg["doc_recall"], 0.75)
        self.assertEqual(agg["fact_hit_rate"], 0.5)

    def test_load_and_split_file_respects_chunk_size(self):
        sample = Path("scratch/sample_pto_vacation.txt")
        chunks_300 = load_and_split_file(str(sample), chunk_size=300, chunk_overlap=50)
        chunks_500 = load_and_split_file(str(sample), chunk_size=500, chunk_overlap=50)
        self.assertGreater(len(chunks_300), len(chunks_500))
        self.assertTrue(all(len(c.page_content) <= 300 for c in chunks_300))

    def test_evaluate_answer_quality_and_helpers(self):
        sources = [{"source": "scratch\\sample_office_stipend.txt", "content": "$500 stipend via Expensify"}]
        res = evaluate_answer_quality(
            answer="You can claim up to $500 via Expensify.",
            retrieved_sources=sources,
            expected_sources=["sample_office_stipend.txt"],
            required_facts=[["$500"], ["expensify"]],
        )
        self.assertEqual(res["answer_fact_hit"], 1.0)
        self.assertEqual(res["answer_fact_recall"], 1.0)
        self.assertEqual(res["citation_recall"], 1.0)

        self.assertEqual(_extract_text_content([{"type": "text", "text": "hello "}, "world"]), "hello world")
        self.assertEqual(evaluate_unanswerable_refusal("I don't know based on the provided documents."), 1.0)
        self.assertEqual(evaluate_unanswerable_refusal("Acme Corp provides 12 weeks of parental leave."), 0.0)
        clear_rag_caches()

    def test_generate_clustered_embeddings_shape(self):
        xb, xq = generate_clustered_embeddings(num_vectors=50, num_queries=5, dim=64, num_clusters=5)
        self.assertEqual(xb.shape, (50, 64))
        self.assertEqual(xq.shape, (5, 64))


if __name__ == "__main__":
    unittest.main()
