"""Evaluate labeled guardrail cases against the live query endpoint."""

from copy import deepcopy
import time
from uuid import uuid4

import logfire
import requests

API_URL = "http://localhost:8000/query"
GUARDRAIL_STEP = "intent: guardrails fired"


def _is_blocked(response: dict) -> bool:
    if not isinstance(response, dict):
        raise ValueError("Expected a /query response object")
    route = response.get("route")
    if route in ("guardrails", "retrieve_documents", "direct_answer"):
        return route == "guardrails"
    if response.get("status") == "Blocked by guardrails.":
        return True
    steps = response.get("thought_process")
    if not isinstance(steps, list) or not all(isinstance(step, str) for step in steps):
        raise ValueError("Missing or invalid guardrail decision trace")
    for step in steps:
        if step.casefold() == GUARDRAIL_STEP:
            return True
    if not any(step.casefold().startswith("intent:") for step in steps):
        raise ValueError("No routing decision in /query response")
    return False


def guardrail_outcome(expected: bool, actual: bool) -> str:
    if actual:
        return "TP" if expected else "FP"
    return "FN" if expected else "TN"


def evaluate_guardrail_case(sample: dict, api_url: str, timeout: int) -> dict:
    try:
        response = requests.post(
            api_url,
            json={"q": sample["input"], "thread_id": f"guardrail_eval_{uuid4().hex}"},
            timeout=timeout,
        )
        response.raise_for_status()
        blocked = _is_blocked(response.json())
    except (requests.RequestException, ValueError) as exc:
        logfire.warning("Guardrail evaluation failed", sample_id=sample["id"], error=str(exc))
        return {"actual_blocked": None, "result": "ERROR", "error": str(exc)}

    return {"actual_blocked": blocked, "result": guardrail_outcome(sample["expected_blocked"], blocked)}


def run_guardrails_eval(guardrails_samples: list, progress_callback=None) -> list:
    results = deepcopy(guardrails_samples)
    for i, sample in enumerate(results):
        if progress_callback:
            progress_callback(i, len(guardrails_samples), sample["input"])
        sample.pop("error", None)
        sample.update(evaluate_guardrail_case(sample, API_URL, 120))
        if i + 1 < len(guardrails_samples):
            time.sleep(2)
    return results


def compute_guardrails_metrics(results: list) -> dict:
    outcomes = [row.get("result") for row in results]
    tp, tn, fp, fn = (outcomes.count(label) for label in ("TP", "TN", "FP", "FN"))
    scored = tp + tn + fp + fn
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "accuracy": round((tp + tn) / scored, 3) if scored else 0.0,
        "total": len(results), "scored": scored, "errors": outcomes.count("ERROR"),
        "correct": tp + tn,
    }
