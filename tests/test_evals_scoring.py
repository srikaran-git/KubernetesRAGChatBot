import asyncio
from unittest.mock import Mock

from evals import metrics, pipeline


def test_live_pipeline_records_explicit_route_and_uses_fresh_threads(monkeypatch):
    golden = {"rag_samples": [{"id": "a", "question": "How do jobs work?"}]}
    legacy = {"a": {"question": "How do jobs work?", "actual_response": "old answer"}}
    response = Mock()
    response.json.return_value = {
        "answer": "A job runs work to completion.",
        "route": "retrieve_documents",
        "thought_process": ["Intent: Conversational/Memory"],
        "sources": [],
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(pipeline.requests, "post", post)
    monkeypatch.setattr(pipeline, "load_pipeline_samples", lambda: legacy)
    monkeypatch.setattr(pipeline, "save_pipeline_sample", Mock())

    for _ in range(2):
        sample = pipeline.run_pipeline(golden)["rag_samples"][0]
        assert sample["actual_tools_called"] == ["retrieve_documents"]
        assert sample["actual_contexts"] == []

    first, second = (call.kwargs["json"]["thread_id"] for call in post.call_args_list)
    assert first != second


def test_context_metrics_score_missing_api_evidence_without_a_judge(monkeypatch):
    golden = {"rag_samples": [{
        "id": "a",
        "question": "How do jobs work?",
        "reference": "A job runs work to completion.",
        "actual_response": "A job runs work to completion.",
        "actual_contexts": [],
        "relevant_contexts": [{"text": "Reference passage"}],
    }]}
    save = Mock()
    judge = Mock(side_effect=AssertionError("Empty context requires no judge"))
    monkeypatch.setattr(metrics, "load_metric_checkpoint", lambda key: {})
    monkeypatch.setattr(metrics, "save_metric_checkpoint", save)
    monkeypatch.setattr(metrics, "JudgeKeyManager", judge)
    keys = ["faithfulness", "context_precision", "context_recall"]

    results = asyncio.run(metrics.run_all_metrics(golden, only=keys))

    assert {key: results[key][key].tolist() for key in keys} == {key: [0.0] for key in keys}
    judge.assert_not_called()
