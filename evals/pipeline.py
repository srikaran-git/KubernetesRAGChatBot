# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Live Pipeline
# ─────────────────────────────────────────────────────────────────────────────
# Calls the running FastAPI /query endpoint for each golden sample.
# Captures actual_response, actual_contexts and actual_tools_called.
#
# Checkpointing: every successful response is saved to disk immediately
# (evals/results/pipeline_results.json). Re-running resumes: samples that already
# have a response are skipped, only missing / failed ones are called again.
#
# Labeled guardrail cases use the same endpoint and checkpoint file.
# The request asks the backend to cap LLM output at 2048 tokens.
# ─────────────────────────────────────────────────────────────────────────────
 
import time
import copy
import json
import os
from uuid import uuid4
import requests
import logfire
 
from evals.checkpoint import (
    load_pipeline_samples,
    save_pipeline_sample,
    clear_pipeline_samples,
)
from evals.guardrails_eval import (
    API_URL,
    GUARDRAIL_STEP,
    compute_guardrails_metrics,
    evaluate_guardrail_case,
    guardrail_outcome,
)
 
 
# Maximum number of tokens the backend LLM should generate.
MAX_OUTPUT_TOKENS = 2048
 
# Preserve the complete response by default.  Truncating it changes answer
# correctness/relevancy scores and can turn a complete answer into a fragment.
# Set EVAL_RESPONSE_TRUNCATE to a positive limit only for a deliberate
# cost-constrained run.
RESPONSE_TRUNCATE = int(os.getenv("EVAL_RESPONSE_TRUNCATE", "0"))
 
# Delay between live requests to reduce pressure on the production API key.
DELAY_BETWEEN_CALLS = 10
 
REQUEST_TIMEOUT = 120
 
_SAVED_FIELDS = ("actual_response", "actual_contexts", "actual_tools_called")
 
 
def detect_tool(thought_process: list) -> str:
    """
    Maps the thought_process list from the /query response to a tool name.
 
    """
    if any(step.casefold() == GUARDRAIL_STEP for step in thought_process):
        return "guardrails"
    joined = " ".join(thought_process).lower()
 
    if (
        "intent: technical" in joined
        or "search term:" in joined
        or "context retrieved" in joined
    ):
        return "retrieve_documents"
 
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
 
    return "unknown"
 
 
def _sid(sample: dict, i: int) -> str:
    return str(sample.get("id", i))


def _restore_guardrail(sample: dict, cached: dict) -> bool:
    sample.pop("error", None)
    blocked = cached.get("actual_blocked")
    if cached.get("input") != sample["input"] or not isinstance(blocked, bool):
        sample.update(actual_blocked=None, result=None)
        return False
    sample.update(
        actual_blocked=blocked,
        result=guardrail_outcome(sample["expected_blocked"], blocked),
    )
    return True
 
 
def _query_one(sample: dict, i: int, n: int) -> bool:
    """Calls /query for one sample. Fills the sample in place. True on success."""
    question = sample["question"]
 
    with logfire.span(
        f"📤 Live Query {i + 1}/{n}",
        question=question[:80],
        domain=sample.get("domain", ""),
    ):
        try:
            payload = {
                "q": question,
                # A fresh evaluation must not inherit this question's previous answer.
                "thread_id": f"eval_run_{i}_{uuid4().hex}",
                "max_tokens": MAX_OUTPUT_TOKENS,
            }
 
            resp = requests.post(API_URL, json=payload, timeout=REQUEST_TIMEOUT)
 
            # A 429 from the backend is a real rate-limit failure.
            # Do not silently convert it into a successful evaluation.
            if resp.status_code == 429:
                raise RuntimeError(
                    "FastAPI/LLM rate limit (HTTP 429). "
                    "Configure fallback keys in the FastAPI LLM client."
                )
 
            resp.raise_for_status()
            data = resp.json()
 
            raw_answer = data.get("answer") or ""
            thought_process = data.get("thought_process") or []
            sources = data.get("sources") or []
 
            sample["actual_response"] = (
                raw_answer[:RESPONSE_TRUNCATE] if RESPONSE_TRUNCATE else raw_answer
            )
            sample["actual_contexts"] = sources[:5]
            sample["actual_tools_called"] = [detect_tool(thought_process)]
 
            logfire.info(
                "✅ Response captured",
                tool=sample["actual_tools_called"][0],
                response_chars=len(raw_answer),
                context_chunks=len(sources),
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            return bool(sample["actual_response"])
 
        except requests.exceptions.ConnectionError:
            logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
        except Exception as e:
            logfire.error(f"❌ Query failed: {e}")
 
        sample["actual_response"] = ""
        sample["actual_contexts"] = sample.get("relevant_contexts", [])
        sample["actual_tools_called"] = ["unknown"]
        return False
 
 
def run_pipeline(golden_dataset: dict, progress_callback=None, resume: bool = True) -> dict:
    """
    Collect RAG responses and evaluate the dataset's labeled guardrail cases.
 
    resume=True  → reuse responses saved by an earlier (possibly interrupted)
                   run; only missing / failed samples hit the API.
    resume=False → discard saved responses and start fresh.
 
    Returns a deep copy with RAG responses, per-case guardrail decisions,
    and aggregate guardrail metrics when the dataset includes labeled cases.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    guardrails = dataset.get("guardrails_samples", [])
    n = len(samples) + len(guardrails)
 
    if not resume:
        clear_pipeline_samples()
 
    saved = load_pipeline_samples() if resume else {}
 
    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]
 
            if progress_callback:
                progress_callback(i, n, question, "calling")
 
            cached = saved.get(_sid(sample, i))
            from_cache = bool(
                cached
                and cached.get("question") == question
                and cached.get("actual_response")
            )
 
            if from_cache:
                for field in _SAVED_FIELDS:
                    sample[field] = cached[field]
                logfire.info("⏭️ Reused saved response", question=question[:80])
            else:
                ok = _query_one(sample, i, n)
                if ok:
                    save_pipeline_sample(
                        _sid(sample, i),
                        {"question": question, **{f: sample[f] for f in _SAVED_FIELDS}},
                    )   # ← checkpoint
 
            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])
 
            # Only throttle after real API calls.
            if not from_cache and i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

        for i, case in enumerate(guardrails, start=len(samples)):
            key = f"guardrail:{case['id']}"
            if progress_callback:
                progress_callback(i, n, case["input"], "calling")
            from_cache = _restore_guardrail(case, saved.get(key, {}))
            if not from_cache:
                case.update(evaluate_guardrail_case(case, API_URL, REQUEST_TIMEOUT))
                if case["actual_blocked"] is not None:
                    save_pipeline_sample(
                        key, {"input": case["input"], "actual_blocked": case["actual_blocked"]}
                    )
            if progress_callback:
                if case["actual_blocked"] is None:
                    progress_callback(i, n, case["input"], "error", case["error"])
                else:
                    progress_callback(i, n, case["input"], "done", case["result"])
            if not from_cache and i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    if guardrails:
        dataset["guardrails_metrics"] = compute_guardrails_metrics(guardrails)
 
    return dataset
 
 
def load_saved_dataset(golden_dataset: dict) -> tuple[dict, int]:
    """
    Rebuilds an enriched dataset from saved responses without calling the API.
    Returns (dataset, number_of_samples_that_have_a_saved_response).
    """
    dataset = copy.deepcopy(golden_dataset)
    saved = load_pipeline_samples()
    ok = 0
 
    for i, sample in enumerate(dataset["rag_samples"]):
        cached = saved.get(_sid(sample, i))
        if cached and cached.get("question") == sample["question"] and cached.get("actual_response"):
            for field in _SAVED_FIELDS:
                sample[field] = cached[field]
            ok += 1

    guardrails = dataset.get("guardrails_samples", [])
    for case in guardrails:
        if _restore_guardrail(case, saved.get(f"guardrail:{case['id']}", {})):
            ok += 1
    if guardrails:
        dataset["guardrails_metrics"] = compute_guardrails_metrics(guardrails)
 
    return dataset, ok
 
 
def count_saved(golden_dataset: dict) -> int:
    return load_saved_dataset(golden_dataset)[1]
 
 
def save_results(dataset: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
 
 
def load_golden_dataset() -> dict:
    evals_dir = os.path.dirname(__file__)
    # Prefer the resolved dataset when present: it contains the same golden
    # questions plus Qdrant point IDs used by stage-level retrieval evaluation.
    # Run resolve_golden.py again after re-ingesting documents because point IDs
    # can change when chunking or source content changes.
    resolved_path = os.path.join(evals_dir, "golden_dataset.resolved.json")
    golden_path = (
        resolved_path
        if os.path.exists(resolved_path)
        else os.path.join(evals_dir, "golden_dataset.json")
    )

    with open(golden_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    samples = dataset.get("rag_samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Golden dataset has no rag_samples: {golden_path}")

    required_fields = ("id", "question", "reference", "expected_tools")
    invalid = [
        sample.get("id", "<unknown>")
        for sample in samples
        if not isinstance(sample, dict)
        or any(not sample.get(field) for field in required_fields)
    ]
    if invalid:
        raise ValueError(
            "Golden dataset has incomplete samples: "
            + ", ".join(map(str, invalid))
        )

    return dataset
