"""Gemini dense embeddings with API-key failover.

Changes vs. the previous version:
  * explicit task types (RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for queries)
  * L2-normalisation of every vector (1024-dim Gemini vectors are truncated, so
    they are NOT unit length)
  * tighter rate-limit detection (the old check matched any text containing "rate")
  * bigger batches + token-based throttling instead of a fixed 20 s sleep
  * switch_key() no longer sleeps while holding the lock
  * small query-embedding cache (saves quota when you re-run evals)
"""
import math
import threading
import time
from functools import lru_cache

import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import settings

# ── Limits ─────────────────────────────────────────────────────────────────────
MAX_BATCH_ITEMS = 50          # Gemini accepts up to 100 texts per request
MAX_BATCH_TOKENS = 20000
MAX_INPUT_TOKENS = 2048
# Four characters per token is only an estimate, so leave headroom below the
# provider's 2,048-token limit instead of sending oversized inputs to Gemini.
MAX_INPUT_CHARS = 7000
# Tokens-per-minute budget used to pace ingestion. 25,000 is a conservative
# default: check your real quota in Google AI Studio and set GEMINI_EMBED_TPM.
TPM_BUDGET = int(getattr(settings, "GEMINI_EMBED_TPM", 25000))

GEMINI_MODEL = "models/gemini-embedding-001"
KEY_COOLDOWN = 65         # seconds a rate-limited key is benched
MAX_FAILOVERS = 12        # max key switches for a single request before giving up

GEMINI_DIM = 1024
DOC_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"   # try "QUESTION_ANSWERING" as an experiment

active_model = None

api_keys: list[str] = []
current_idx: int = 0
cooldown_until: dict[int, float] = {}   # key index -> unix time it becomes usable again
state_lock = threading.RLock()
rejected_keys: set[int] = set()


# ── API key handling ───────────────────────────────────────────────────────────

def split_keys(value) -> list[str]:
    """Accept a string, comma-separated string, or list/tuple of strings."""
    if not value:
        return []
    if isinstance(value, str):
        return [k.strip() for k in value.split(",") if k.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(k).strip() for k in value if str(k).strip()]
    return []


def collect_api_keys() -> list[str]:
    """
    Primary key first, then every other GEMINI*KEY* setting found in config
    (e.g. GEMINI_API_KEY_2, GEMINI_FALLBACK_API_KEYS, GEMINI_API_KEYS ...).
    Duplicates are removed while keeping order.
    """
    keys: list[str] = split_keys(getattr(settings, "GEMINI_API_KEY", None))

    # dir() also finds class-level attributes (plain Settings classes)
    for name in sorted(dir(settings)):
        upper = name.upper()
        if upper == "GEMINI_API_KEY":
            continue
        if upper.startswith("GEMINI") and "KEY" in upper:
            keys.extend(split_keys(getattr(settings, name, None)))

    seen, unique = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


def is_rate_limit(e: Exception) -> bool:
    """Match real rate-limit / quota errors only (not any text containing 'rate')."""
    err = str(e).lower()
    return any(
        x in err
        for x in (
            "429",
            "resource_exhausted",
            "resource exhausted",
            "quota",
            "rate limit",
            "rate_limit",
            "too many requests",
        )
    )


def is_auth_rejection(error: Exception) -> bool:
    message = str(error).lower()
    return any(marker in message for marker in (
        "401 unauthenticated", "api_key_invalid", "api key not valid",
    ))


def build_model(key: str):
    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_MODEL,
        google_api_key=key,
        output_dimensionality=GEMINI_DIM,
    )


def switch_key() -> None:
    """
    Move to the next usable API key. If every key is cooling down,
    sleep (outside the lock) until the earliest one is available again.
    """
    global active_model, current_idx

    wait = 0.0
    with state_lock:
        n = len(api_keys)
        usable = [i for i in range(n) if i not in rejected_keys]
        if not usable:
            raise RuntimeError("Gemini rejected all embedding keys. Update GEMINI_API_KEY and its fallbacks.")
        now = time.time()
        idx = None

        # Prefer the next key in order that is not cooling down.
        for step in range(1, n + 1):
            candidate = (current_idx + step) % n
            if candidate not in rejected_keys and cooldown_until.get(candidate, 0) <= now:
                idx = candidate
                break

        if idx is None:
            # All keys are cooling down -> wait for the soonest one.
            idx = min(usable, key=lambda i: cooldown_until.get(i, 0))
            wait = max(0.0, cooldown_until.get(idx, 0) - now) + 1
            logfire.warning(f"All {n} Gemini API keys are rate limited — waiting {wait:.0f}s.")

    if wait:
        time.sleep(wait)   # sleep WITHOUT holding the lock

    with state_lock:
        if idx in rejected_keys:
            return
        current_idx = idx
        active_model = build_model(api_keys[idx])
        logfire.info(f"Switched to Gemini API key #{idx + 1}/{len(api_keys)}.")


# ── Model initialisation ───────────────────────────────────────────────────────

def init():
    """Initialise the embedding model once per process. Called lazily on first use."""
    global active_model, current_idx, api_keys
    with state_lock:
        if active_model is not None:
            return

        api_keys = collect_api_keys()
        rejected_keys.clear()
        if not api_keys:
            raise RuntimeError("No Gemini API keys configured.")

        logfire.info(f"Found {len(api_keys)} Gemini API key(s).")

        last_error: Exception | None = None
        for idx, key in enumerate(api_keys):
            try:
                model = build_model(key)
                model.embed_query("probe")
                active_model = model
                current_idx = idx
                logfire.info(
                    f"Gemini embeddings ready (key #{idx + 1}, "
                    f"gemini-embedding-001, {GEMINI_DIM}-dim)."
                )
                return
            except Exception as e:
                last_error = e
                if is_auth_rejection(e):
                    rejected_keys.add(idx)
                    logfire.warning(f"Gemini rejected embedding key #{idx + 1}.")
                    continue
                if is_rate_limit(e):
                    cooldown_until[idx] = time.time() + KEY_COOLDOWN
                logfire.warning(f"Gemini probe failed for key #{idx + 1}: {e}")

        raise RuntimeError(f"All Gemini API keys failed during initialisation: {last_error}")


# ── Public helpers ─────────────────────────────────────────────────────────────

def get_embedding_dim() -> int:
    """Return the vector dimension of the embedding model."""
    return GEMINI_DIM


def estimate_tokens(text: str) -> int:
    """Approximate token count: 1 token ≈ 4 characters."""
    return math.ceil(len(text) / 4)


def validate_input(text: str) -> None:
    """Reject text that cannot safely fit Gemini's per-input token limit."""
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(
            "Each text must be at most approximately "
            f"{MAX_INPUT_TOKENS} Gemini tokens ({MAX_INPUT_CHARS} characters)."
        )


def normalize(vec: list[float]) -> list[float]:
    """L2-normalise. Required because truncated (<3072-dim) Gemini vectors are not unit length."""
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else list(vec)


# ── Calls with API key failover ────────────────────────────────────────────────

def call_with_failover(method: str, payload, **kwargs):
    """
    Call `embed_query` / `embed_documents` on the active Gemini model.
    Cool down rate-limited keys and skip rejected credentials for this process.
    Extra kwargs (e.g. task_type) are forwarded to the underlying call.
    """
    failovers = 0
    while True:
        with state_lock:
            model = active_model
            key_idx = current_idx
            rejected = key_idx in rejected_keys
        if rejected:
            switch_key()
            continue
        try:
            return getattr(model, method)(payload, **kwargs)
        except Exception as e:
            if is_auth_rejection(e):
                with state_lock:
                    rejected_keys.add(key_idx)
                logfire.warning(f"Gemini rejected embedding key #{key_idx + 1}.")
                switch_key()
                continue
            if not is_rate_limit(e):
                logfire.error(f"Gemini embedding failed: {e}")
                raise

            with state_lock:
                cooldown_until[key_idx] = time.time() + KEY_COOLDOWN
            failovers += 1
            logfire.warning(
                f"Gemini key #{key_idx + 1} rate limited "
                f"(failover {failovers}/{MAX_FAILOVERS})."
            )

            if failovers > MAX_FAILOVERS:
                raise RuntimeError(
                    f"Gemini rate limit persisted across all API keys after {MAX_FAILOVERS} failovers."
                ) from e

            switch_key()


def embed_batch(batch: list[str]) -> list[list[float]]:
    vecs = call_with_failover("embed_documents", batch, task_type=DOC_TASK)
    return [normalize(v) for v in vecs]


@lru_cache(maxsize=512)
def _embed_query_cached(query: str) -> tuple[float, ...]:
    vec = call_with_failover("embed_query", query, task_type=QUERY_TASK)
    return tuple(normalize(vec))


# ── Public API (same signatures as before) ─────────────────────────────────────

def embed_query(query: str) -> list[float]:
    validate_input(query)
    init()
    # Cached per process, so repeated eval runs don't burn quota. Restart the
    # process (or call _embed_query_cached.cache_clear()) after changing QUERY_TASK.
    return list(_embed_query_cached(query))


def embed_texts(texts: list[str]) -> list[list[float]]:
    init()

    all_embeddings: list[list[float]] = []
    current_batch: list[str] = []
    current_tokens = 0
    next_allowed = 0.0   # earliest time the next request may be sent

    def send(batch: list[str], tokens: int) -> None:
        nonlocal next_allowed
        wait = next_allowed - time.time()
        if wait > 0:
            time.sleep(wait)
        all_embeddings.extend(embed_batch(batch))
        # Pace by tokens so we stay under the tokens-per-minute quota.
        next_allowed = time.time() + tokens * 60 / TPM_BUDGET
        logfire.info(f"Embedded batch | chunks={len(batch)} tokens≈{tokens}")

    for text in texts:
        validate_input(text)
        tokens = estimate_tokens(text)

        if current_batch and (
            len(current_batch) >= MAX_BATCH_ITEMS
            or current_tokens + tokens > MAX_BATCH_TOKENS
        ):
            send(current_batch, current_tokens)
            current_batch = []
            current_tokens = 0

        current_batch.append(text)
        current_tokens += tokens

    if current_batch:
        send(current_batch, current_tokens)

    return all_embeddings
