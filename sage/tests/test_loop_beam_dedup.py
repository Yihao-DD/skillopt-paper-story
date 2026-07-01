"""Beam (single-cell) candidate screen — explicit ``beam_screen = behavior | hash | none``.

The screen decides which candidates reach the expensive eval in a best-of-K beam
(``run_search(k>1, n_cells=1)``):

  - ``behavior`` (DEFAULT): drop behavior-descriptor collisions before scoring. This is the
    +5.9 "deduped beam" — and the pure-K4 run showed it acts as a load-bearing DIVERSITY
    REGULARIZER against overfitting the noisy 40-item D_sel.
  - ``hash``: drop only identical skills (keep behavior-redundant distinct skills). This is
    the "pure beam" — kept as a NEGATIVE DIAGNOSTIC (it overfit D_sel, test 0.388 < greedy).
  - ``none``: no screen at all (score every proposal; identical skills still cache-hit).

The QD archive (``grid_cells > 1``) ALWAYS behavior-screens regardless of ``beam_screen``.
Zero API: fakes mirror ``test_loop_width_control.py``.
"""
from __future__ import annotations

import pytest

from sage.loop import CandidateProducer, run_search


def _collision_producer() -> CandidateProducer:
    """Every proposal is a FRESH DISTINCT skill sharing an IDENTICAL probe behavior (constant
    code => same b). behavior-screen collapses them to one; hash/none keep all (distinct skills)."""
    n = {"i": 0}

    def propose(skill, *, step, target_cell=None, ledger=None, meta=""):
        return {"edits": [{"text": "+"}]}

    def apply(skill, patch):
        i = n["i"]; n["i"] += 1
        return f"C|{i}"

    def score(skill):
        return 0.5 + 0.001 * int(skill.rsplit("|", 1)[-1])

    def probe(skill):
        return [{"code": "ws.cell(1, 1)\nx = 1\nx = 1"}]     # CONSTANT behavior for every skill

    return CandidateProducer(propose=propose, apply=apply, score=score, probe=probe)


def _identical_skill_producer() -> CandidateProducer:
    """Proposals IDENTICAL within a step (same skill text), distinct across steps."""
    def propose(skill, *, step, target_cell=None, ledger=None, meta=""):
        return {"edits": [{"text": f"s{step}"}]}

    def apply(skill, patch):
        return "DUP|" + patch["edits"][0]["text"]

    def score(skill):
        return 0.45

    def probe(skill):
        return [{"code": "ws.cell(1, 1)\nx = 1"}]

    return CandidateProducer(propose=propose, apply=apply, score=score, probe=probe)


def _beam(producer, *, beam_screen="behavior", baseline="C|seed", eval_budget=4):
    return run_search(k=4, n_cells=1, baseline_skill=baseline, baseline_score=0.4,
                      eval_budget=eval_budget, candidates_per_step=4, baseline_cell=0,
                      producer=producer, beam_screen=beam_screen)


def _step1(res):
    return [h for h in res.history if h.step == 1]


# ── behavior screen = DEFAULT = the +5.9 deduped beam (diversity regularizer) ──────────────

def test_beam_default_screen_is_behavior_and_collapses_collisions() -> None:
    res = _beam(_collision_producer())                  # no beam_screen => default
    assert res.dedup_mode == "behavior"
    assert len(_step1(res)) == 1                         # behavior-descriptor collisions collapse
    assert res.n_behavior_dedup_dropped > 0


# ── hash screen = pure beam (negative diagnostic) ─────────────────────────────────────────

def test_beam_hash_screen_scores_all_distinct_skills() -> None:
    res = _beam(_collision_producer(), beam_screen="hash")
    s1 = _step1(res)
    assert res.dedup_mode == "hash"
    assert len(s1) == 4 and len({h.candidate.skill for h in s1}) == 4
    assert res.n_behavior_dedup_dropped == 0            # no behavioral screen in hash mode


def test_beam_hash_screen_collapses_identical_skill() -> None:
    res = _beam(_identical_skill_producer(), beam_screen="hash", baseline="B")
    assert len(_step1(res)) == 1
    assert res.n_hash_dedup_dropped > 0


# ── none screen = score every proposal ────────────────────────────────────────────────────

def test_beam_none_screen_scores_all_proposals() -> None:
    res = _beam(_collision_producer(), beam_screen="none")
    assert res.dedup_mode == "none"
    assert len(_step1(res)) == 4
    assert res.n_behavior_dedup_dropped == 0 and res.n_hash_dedup_dropped == 0


# ── QD archive always behavior-screens regardless of beam_screen ──────────────────────────

def test_qd_archive_always_behavior_screens() -> None:
    res = run_search(k=4, n_cells=16, baseline_skill="C|seed", baseline_score=0.4,
                     eval_budget=4, candidates_per_step=4, baseline_cell=0,
                     producer=_collision_producer(), beam_screen="hash")   # ignored for grid>1
    assert res.dedup_mode == "behavior"
    assert len(_step1(res)) == 1
    assert res.n_behavior_dedup_dropped > 0


def test_k1_dedup_mode_is_none() -> None:
    res = run_search(k=1, baseline_skill="C|seed", baseline_score=0.4, eval_budget=4,
                     producer=_collision_producer())
    assert res.dedup_mode == "none"


def test_n_dedup_dropped_is_sum_property() -> None:
    res = _beam(_collision_producer())                  # behavior mode
    assert res.n_dedup_dropped == res.n_hash_dedup_dropped + res.n_behavior_dedup_dropped


def test_invalid_beam_screen_rejected() -> None:
    with pytest.raises(ValueError):
        _beam(_collision_producer(), beam_screen="bogus")
