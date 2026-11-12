import json
from pathlib import Path

from evals.pipeline import load_golden_dataset


EVALS_DIR = Path(__file__).resolve().parents[1] / "evals"


def test_loaded_golden_dataset_has_complete_resolved_ground_truth():
    dataset = load_golden_dataset()
    samples = dataset["rag_samples"]

    assert len(samples) == 15
    assert len({sample["id"] for sample in samples}) == len(samples)
    assert all(sample["question"] and sample["reference"] for sample in samples)
    assert all(sample["expected_tools"] for sample in samples)
    assert all(
        context.get("gold_chunks")
        for sample in samples
        for context in sample["relevant_contexts"]
    )


def test_source_dataset_remains_available_for_reresolving_gold_chunks():
    source = json.loads((EVALS_DIR / "golden_dataset.json").read_text(encoding="utf-8"))
    resolved = json.loads(
        (EVALS_DIR / "golden_dataset.resolved.json").read_text(encoding="utf-8")
    )

    assert [sample["id"] for sample in source["rag_samples"]] == [
        sample["id"] for sample in resolved["rag_samples"]
    ]
    assert all(
        isinstance(context, dict) and context["must_contain"]
        for sample in source["rag_samples"]
        for context in sample["relevant_contexts"]
    )
