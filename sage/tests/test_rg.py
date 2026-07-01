"""Tests for RG-SkillOpt pure orchestration helpers (width policy + evidence
triage routing + reflection consensus). Zero-API; the LLM steps (triage classify,
3x reflect) wire into the trainer separately and call these helpers.
"""
from sage.rg import (
    consensus_edits,
    decide_proposal_width,
    edit_support_counts,
    govern_selection,
    triage_keep,
    triage_route,
)


def _clear(n=40):
    return {"A": [1 if i < int(0.9 * n) else 0 for i in range(n)],
            "B": [1 if i < int(0.3 * n) else 0 for i in range(n)]}


def _tied(n=40):
    return {"A": [1 if i % 2 == 0 else 0 for i in range(n)],
            "B": [1 if i % 2 == 1 else 0 for i in range(n)]}


# ── comp 4: width policy (upfront proposal width + governed selection) ───────

def test_decide_proposal_width_blocks_small_dsel():
    assert decide_proposal_width(18) == 1   # n_sel < 30 -> K1, never propose width (LiveMath)
    assert decide_proposal_width(29) == 1
    assert decide_proposal_width(30) == 2   # n_sel >= 30 -> propose K2 (govern selection after)
    assert decide_proposal_width(40) == 2   # SSB


def test_govern_selection_uses_reliability_governor():
    assert govern_selection(_clear(40), seed=1) is True    # reliable -> take best-of-2
    assert govern_selection(_tied(40), seed=1) is False    # unreliable -> fall back to candidate-0
    assert govern_selection(_clear(18), seed=1) is False   # n_sel < 30 -> false


# ── comp 2: evidence triage routing (7-category taxonomy) ────────────────────

def test_triage_route_buckets_all_seven_categories():
    labels = {
        "a": "skill_gap", "b": "format_error", "c": "validation_gap",   # keep (main evidence)
        "d": "execution_lapse",                                          # downweight
        "e": "tool_timeout", "f": "ambiguous_task", "g": "data_issue",   # exclude
        "h": "skill_gap",
    }
    routed = triage_route(labels)
    assert routed["keep"] == {"a", "b", "c", "h"}
    assert routed["downweight"] == {"d"}
    assert routed["exclude"] == {"e", "f", "g"}


def test_triage_keep_is_skill_addressable_categories():
    labels = {"a": "skill_gap", "b": "format_error", "c": "validation_gap",
              "d": "execution_lapse", "e": "tool_timeout"}
    assert triage_keep(labels) == {"a", "b", "c"}


def test_triage_unknown_label_is_excluded():
    # never write an un-classifiable failure into the skill body
    routed = triage_route({"a": "skill_gap", "z": "something_new"})
    assert routed["keep"] == {"a"}
    assert routed["exclude"] == {"z"}


# ── comp 3: reflection consensus (>=2/3) ─────────────────────────────────────

def test_consensus_keeps_majority_supported_edits():
    r1 = [{"anchor": "X", "text": "x1"}, {"anchor": "Y", "text": "y"}]
    r2 = [{"anchor": "X", "text": "x2"}, {"anchor": "Z", "text": "z"}]
    r3 = [{"anchor": "X", "text": "x3"}, {"anchor": "Y", "text": "y2"}]
    # X in 3 sets, Y in 2, Z in 1 -> keep X,Y (>=2), drop Z
    kept = consensus_edits([r1, r2, r3], min_support=2, key=lambda e: e["anchor"])
    assert sorted(e["anchor"] for e in kept) == ["X", "Y"]


def test_consensus_one_representative_per_signature():
    r1 = [{"anchor": "X", "text": "x1"}]
    r2 = [{"anchor": "X", "text": "x2"}]
    r3 = [{"anchor": "X", "text": "x3"}]
    kept = consensus_edits([r1, r2, r3], min_support=2, key=lambda e: e["anchor"])
    assert len(kept) == 1 and kept[0]["anchor"] == "X"


def test_consensus_duplicate_in_one_set_counts_once():
    # the same signature repeated within ONE reflection must not inflate support
    r1 = [{"anchor": "X"}, {"anchor": "X"}]
    r2 = [{"anchor": "Y"}]
    r3 = [{"anchor": "Z"}]
    kept = consensus_edits([r1, r2, r3], min_support=2, key=lambda e: e["anchor"])
    assert kept == []  # X only in 1 set (despite 2 copies) -> below min_support


def test_edit_support_counts_records_fraction_supported():
    # the trainer logs each edit's 1/3, 2/3, 3/3 support level
    r1 = [{"anchor": "X"}, {"anchor": "Y"}]
    r2 = [{"anchor": "X"}, {"anchor": "Z"}]
    r3 = [{"anchor": "X"}, {"anchor": "Y"}]
    counts = {e["anchor"]: c for e, c in edit_support_counts([r1, r2, r3], key=lambda e: e["anchor"])}
    assert counts == {"X": 3, "Y": 2, "Z": 1}  # 3/3, 2/3, 1/3
