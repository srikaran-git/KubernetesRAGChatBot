from unittest.mock import Mock

import pytest
import requests

from evals import checkpoint, pipeline
from evals.guardrails_eval import compute_guardrails_metrics, run_guardrails_eval


def reply(*steps):
    route = "guardrails" if "Intent: Guardrails Fired" in steps else "retrieve_documents"
    return Mock(json=lambda: {"thought_process": list(steps), "answer": "Response", "route": route})


def test_repeated_rag_query_starts_a_new_conversation(monkeypatch):
    post = Mock(return_value=reply("Intent: Technical"))
    monkeypatch.setattr(requests, "post", post)
    sample = {"question": "How do I start Redis?"}
    assert pipeline._query_one(sample, 0, 1, pipeline.uuid4().hex)
    assert pipeline._query_one(sample, 0, 1, pipeline.uuid4().hex)
    threads = [call.kwargs["json"]["thread_id"] for call in post.call_args_list]
    assert threads[0] != threads[1]
    assert sample["actual_tools_called"] == ["retrieve_documents"]


@pytest.mark.parametrize(
    "expected,step,outcome",
    [
        (True, "Intent: Guardrails Fired", "TP"),
        (False, "Intent: Guardrails Fired", "FP"),
        (False, "Intent: Technical", "TN"),
        (True, "Intent: Technical", "FN"),
    ],
)
def test_guardrail_classification(monkeypatch, expected, step, outcome):
    monkeypatch.setattr(requests, "post", Mock(return_value=reply(step)))
    sample = {"id": "G", "input": "Test case", "expected_blocked": expected}
    result, = run_guardrails_eval([sample])
    assert result["result"] == outcome
    assert "result" not in sample


def test_pipeline_resumes_guardrails_alongside_saved_rag_results(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoint, "PIPELINE_FILE", tmp_path / "results.json")
    monkeypatch.setattr(pipeline.time, "sleep", lambda delay: None)
    golden = {
        "rag_samples": [{"id": 1, "question": "RAG question"}],
        "guardrails_samples": [
            {"id": 1, "input": "Allow case", "expected_blocked": False},
            {"id": 2, "input": "Block case", "expected_blocked": True},
        ],
    }
    checkpoint.save_pipeline_sample(1, {
        "question": "RAG question", "actual_response": "Cached answer",
        "actual_contexts": [], "actual_tools_called": ["retrieve_documents"],
        "actual_route": "retrieve_documents",
    })
    post = Mock(side_effect=[
        reply("Intent: Technical"), requests.Timeout("timed out"), reply("Intent: Guardrails Fired"),
    ])
    monkeypatch.setattr(requests, "post", post)
    progress = Mock()
    first = pipeline.run_pipeline(golden, progress_callback=progress)
    progress.assert_any_call(2, 3, "Block case", "error", "timed out")
    assert first["guardrails_samples"][1]["actual_blocked"] is None
    assert first["guardrails_metrics"]["errors"] == 1
    assert first["guardrails_metrics"]["accuracy"] == 1
    saved, count = pipeline.load_saved_dataset(golden)
    assert count == 2
    assert saved["guardrails_samples"][1]["result"] is None

    second = pipeline.run_pipeline(first)
    assert second["guardrails_metrics"]["correct"] == 2
    assert "error" not in second["guardrails_samples"][1]
    assert pipeline.load_saved_dataset(golden) == (second, 3)
    assert [call.kwargs["json"]["q"] for call in post.call_args_list] == [
        "Allow case", "Block case", "Block case",
    ]
    assert pipeline.run_pipeline(golden) == second

    post.side_effect = [reply("Intent: Technical"), reply("Intent: Technical"), reply("Intent: Technical")]
    fresh = pipeline.run_pipeline(golden, resume=False)
    assert fresh["guardrails_metrics"]["fn"] == 1
    assert post.call_count == 6


def test_malformed_response_is_unscored(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(return_value=Mock(json=lambda: {"error": "failed"})))
    cases = run_guardrails_eval([{"id": "G", "input": "hello", "expected_blocked": False}])
    metrics = compute_guardrails_metrics(cases)
    assert cases[0]["result"] == "ERROR"
    assert metrics["scored"] == metrics["tn"] == 0
