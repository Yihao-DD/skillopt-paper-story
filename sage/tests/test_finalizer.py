"""Pure-core tests for the Trace-Faithful Finalizer (sage/finalizer.py) — zero API.

The finalizer's ONLY safety claim is monotone-safety: it may fill an EMPTY answer
but must NEVER overwrite a non-empty one (no 1->0). These tests pin that contract
plus the trigger, the NONE sentinel, lead-in stripping, prompt construction, and the
orchestration's skip-when-non-empty / error-tolerance behaviour with a fake chat
callable (no network).
"""
from __future__ import annotations

from sage.finalizer import (
    apply_monotone,
    build_finalizer_user,
    finalize_one,
    needs_finalization,
    parse_finalized,
    strip_leadin,
)


def test_needs_finalization_triggers_only_on_empty():
    assert needs_finalization("") is True
    assert needs_finalization("   ") is True
    assert needs_finalization(None) is True
    assert needs_finalization("Paris") is False
    assert needs_finalization("  42 ") is False


def test_strip_leadin_drops_preamble():
    assert strip_leadin("The answer is Paris") == "Paris"
    assert strip_leadin("Answer: 42") == "42"
    assert strip_leadin("Paris") == "Paris"


def test_parse_finalized_none_sentinel():
    assert parse_finalized("NONE") is None
    assert parse_finalized("none") is None
    assert parse_finalized("   ") is None
    assert parse_finalized(None) is None


def test_parse_finalized_extracts_answer():
    assert parse_finalized("The answer is Paris") == "Paris"
    assert parse_finalized("42") == "42"


def test_apply_monotone_fills_empty():
    assert apply_monotone("", "Paris") == "Paris"
    assert apply_monotone("   ", "Paris") == "Paris"


def test_apply_monotone_never_overwrites_nonempty():
    # THE safety guarantee: a non-empty (possibly-correct) answer is never replaced.
    assert apply_monotone("London", "Paris") == "London"
    assert apply_monotone("42", "anything") == "42"


def test_apply_monotone_keeps_empty_when_no_extract():
    assert apply_monotone("", None) == ""


def test_build_finalizer_user_truncates_and_includes_question():
    trace = "x" * 9000
    msg = build_finalizer_user("What is the capital?", trace, max_trace_chars=6000)
    assert "What is the capital?" in msg
    assert "do NOT recompute" in msg
    assert ("x" * 6000) in msg          # trace kept up to the cap
    assert ("x" * 6001) not in msg      # and truncated at it


def test_finalize_one_skips_nonempty_without_calling_model():
    def boom(**kwargs):  # must never be called for a non-empty raw answer
        raise AssertionError("model called on a non-empty answer")

    res = finalize_one("Q", "London", "trace", chat_fn=boom)
    assert res.triggered is False
    assert res.final_answer == "London"


def test_finalize_one_recovers_empty():
    def fake(**kwargs):
        return ("The answer is Paris", {})

    res = finalize_one("Q", "", "the trace concludes Paris", chat_fn=fake)
    assert res.triggered is True
    assert res.extracted == "Paris"
    assert res.final_answer == "Paris"


def test_finalize_one_none_sentinel_keeps_empty():
    def fake(**kwargs):
        return ("NONE", {})

    res = finalize_one("Q", "", "ambiguous trace", chat_fn=fake)
    assert res.extracted is None
    assert res.final_answer == ""


def test_finalize_one_tolerates_model_error():
    def boom(**kwargs):
        raise RuntimeError("timeout")

    res = finalize_one("Q", "", "trace", chat_fn=boom)
    assert res.triggered is True
    assert res.final_answer == ""        # falls back to the (empty) raw, no crash
    assert "timeout" in res.error
