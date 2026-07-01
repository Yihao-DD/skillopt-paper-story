"""sage/finalizer.py — Trace-Faithful Finalizer (TFF): reusable output-transduction layer.

Generalizes the proven ``repro/official/officeqa_recover.py`` (officeqa-model K1
0.4186 -> 0.5523, +13.4, monotone-safe) into a benchmark- and model-agnostic,
importable component.

Mechanism = "Answer Regeneration" (arXiv 2510.14773): when the agent's parsed final
answer is missing/empty, re-emit the final answer FROM THE EXISTING TRACE — copy it,
do NOT re-solve, do NOT add computation; emit the NONE sentinel if the trace has no
usable answer. The literature shows this beats the best per-model rule extractor across
5 reasoning models and is the one robustly model-general output-layer gain. It is
monotone-safe because it only touches items whose parsed answer was already empty (i.e.
already scored 0), so it can never turn a correct answer wrong.

Pure cores (unit-tested, zero-API, in ``sage/tests/test_finalizer.py``):
    needs_finalization(raw_answer)        -> bool        # v1 trigger: empty / whitespace
    strip_leadin(text)                    -> str         # drop "the answer is" / "answer:"
    parse_finalized(text)                 -> str | None  # None on empty / NONE sentinel
    apply_monotone(raw_answer, finalized) -> str         # NEVER overwrites a non-empty raw
    build_finalizer_user(question, trace) -> str         # the extract-only user message

Orchestration (needs a chat callable; not unit-tested against a live model):
    finalize_one(question, raw_answer, trace, chat_fn, ...) -> FinalizeResult
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FINALIZER_SYS = (
    "You extract the final answer a reasoning trace already arrived at. You do NOT "
    "solve the problem yourself and do NOT add any new computation."
)
NONE_SENTINEL = "NONE"
_MAX_TRACE_CHARS = 6000

# Lead-in stripper — copied verbatim from sage/kapo_arms.py so the finalizer is
# self-contained (no dependency on the retired KAPO arms) AND byte-faithful to the
# proven officeqa_recover parse path (keeps the re-validation a clean regression).
_LEADIN = re.compile(
    r"^\s*(?:the answer to\b.*?\bis|the correct answer is|the answer is|answer\s*:|answer is|"
    r"it is|this is|that is)\s+",
    re.IGNORECASE,
)


def strip_leadin(s: str) -> str:
    """Drop a leading 'the answer is' / 'answer:' style preamble."""
    out = str(s or "").strip()
    for _ in range(3):
        new = _LEADIN.sub("", out, count=1).strip()
        if not new or new == out:
            break
        out = new
    return out


def needs_finalization(raw_answer: str | None) -> bool:
    """v1 trigger: the parsed final answer is empty / whitespace-only (already scored 0).
    Conservative on purpose — only already-failing items are eligible, which is exactly
    what makes the layer monotone-safe."""
    return not str(raw_answer or "").strip()


def parse_finalized(text: str | None) -> str | None:
    """Clean the finalizer's raw output. Returns None when there is no usable answer
    (empty, or the explicit NONE sentinel) so the caller keeps the original."""
    ext = strip_leadin(str(text or "").strip())
    if not ext or ext.upper().startswith(NONE_SENTINEL):
        return None
    return ext


def apply_monotone(raw_answer: str | None, finalized: str | None) -> str:
    """Monotone-safe application. Returns ``finalized`` ONLY when the raw answer needed
    finalization (was empty) AND a usable answer was extracted; otherwise returns the
    raw answer unchanged. By construction this can NEVER overwrite a non-empty answer
    (no 1->0 regression) — the entire safety guarantee of the layer."""
    if needs_finalization(raw_answer) and finalized is not None:
        return finalized
    return str(raw_answer or "")


def build_finalizer_user(question: str, trace: str, max_trace_chars: int = _MAX_TRACE_CHARS) -> str:
    """The extract-only user message: re-emit the answer the trace concluded, do not
    re-solve. Byte-identical to the proven officeqa_recover.extract_user."""
    return (
        "The text below is a model's reasoning trace for a question. It worked toward an answer "
        "but may not have stated it in a clean final form. Output ONLY the final answer the trace "
        "concluded (a number, short phrase, or entity) — copy it from the trace, do NOT recompute. "
        "If there is no usable final answer in the trace, output exactly NONE.\n\n"
        f"## Question\n{question}\n\n## Reasoning trace\n{str(trace or '')[:max_trace_chars]}"
    )


@dataclass
class FinalizeResult:
    """Outcome of one finalization attempt."""

    triggered: bool          # did the raw answer need finalization (was it empty)?
    extracted: str | None    # the cleaned finalized answer (None = no usable answer found)
    final_answer: str        # the monotone-safe result the scorer should use
    raw: str                 # the original raw answer
    error: str = ""          # non-empty iff the chat call raised


def finalize_one(
    question: str,
    raw_answer: str | None,
    trace: str,
    chat_fn,
    *,
    system: str = FINALIZER_SYS,
    max_trace_chars: int = _MAX_TRACE_CHARS,
    max_completion_tokens: int = 200,
    retries: int = 4,
    stage: str = "rollout",
) -> FinalizeResult:
    """Run the Trace-Faithful Finalizer on one item.

    ``chat_fn`` is any callable with the ``skillopt.model.chat_target`` signature
    (system=, user=, max_completion_tokens=, retries=, stage=) -> (text, usage);
    injecting it keeps this model-agnostic (any openai-compatible model) and unit-testable. The
    model is called ONLY when the raw answer is empty, so the layer is cheap (one extra
    call per already-failing item) and safe (a non-empty answer is returned untouched).
    """
    raw = str(raw_answer or "")
    if not needs_finalization(raw):
        return FinalizeResult(triggered=False, extracted=None, final_answer=raw, raw=raw)
    try:
        out, _ = chat_fn(
            system=system,
            user=build_finalizer_user(question, trace, max_trace_chars),
            max_completion_tokens=max_completion_tokens,
            retries=retries,
            stage=stage,
        )
    except Exception as e:  # noqa: BLE001
        return FinalizeResult(triggered=True, extracted=None, final_answer=raw, raw=raw, error=str(e)[:200])
    extracted = parse_finalized(out)
    return FinalizeResult(
        triggered=True, extracted=extracted, final_answer=apply_monotone(raw, extracted), raw=raw,
    )
