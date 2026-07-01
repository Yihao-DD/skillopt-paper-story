"""Zero-API tests for the Phase-1 paired-difference selection gate.

Covers (1) the pure paired statistics in ``sage.evidence`` (win/loss/tie counts,
the exact one-sided sign-test p-value, plain vs significance predicates, and the
accept / accept_new_best / reject mapping), and (2) a STRICT-regression guard on
``skillopt.evaluation.gate`` proving the refactor (``gate_result_for_action`` +
the rewired ``evaluate_gate`` tail) is behavior-identical to the original scalar
gate — i.e. ``gate_select='strict'`` is a faithful no-op.

Distinct from ``test_paired_stats.py``, which tests the post-hoc *analysis* tool
(``tools.analyze_returned_stats``, two-sided McNemar for comparing finished
runs). This module tests the in-loop *accept gate* (one-sided "is candidate
better than the incumbent").
"""
from __future__ import annotations

import pytest

from sage.evidence import (
    build_paired_ledger,
    paired_gate_action,
    exact_sign_test_p_value,
)
from skillopt.evaluation.gate import (
    evaluate_gate,
    gate_result_for_action,
)


# ── helpers ──────────────────────────────────────────────────────────────
def _items(*grades: float) -> dict[str, float]:
    """Build a {id: hard} map with ids '0','1',... from positional grades."""
    return {str(i): float(g) for i, g in enumerate(grades)}


# ── exact_sign_test_p_value: exact binomial upper tail ─────────────────────
def test_sign_test_all_ties_returns_one():
    assert exact_sign_test_p_value(0, 0) == 1.0


def test_sign_test_known_values():
    # P(X >= 5 | Bin(5, .5)) = 1/32
    assert exact_sign_test_p_value(5, 0) == pytest.approx(1 / 32)
    # P(X >= 3 | Bin(3, .5)) = 1/8
    assert exact_sign_test_p_value(3, 0) == pytest.approx(1 / 8)
    # P(X >= 4 | Bin(5, .5)) = (C(5,4)+C(5,5))/32 = 6/32
    assert exact_sign_test_p_value(4, 1) == pytest.approx(6 / 32)
    # symmetric: P(X >= 1 | Bin(2, .5)) = 3/4
    assert exact_sign_test_p_value(1, 1) == pytest.approx(3 / 4)


def test_sign_test_monotone_in_wins():
    # more wins (same discordant total) -> smaller (more significant) p
    assert exact_sign_test_p_value(8, 2) < exact_sign_test_p_value(6, 4)


# ── build_paired_ledger: counts, diff, id intersection ────────────────────────
def test_compare_paired_counts_wins_losses_ties():
    cand = _items(1, 1, 0, 1, 0)
    ref = _items(0, 1, 1, 0, 0)
    # item0 win, item1 tie, item2 loss, item3 win, item4 tie
    c = build_paired_ledger(cand, ref)
    assert (c.wins, c.losses, c.ties, c.n) == (2, 1, 2, 5)
    assert c.diff == 1
    assert c.better is True


def test_compare_paired_only_intersection_of_ids():
    cand = {"a": 1.0, "b": 1.0, "x": 1.0}   # 'x' absent from ref
    ref = {"a": 0.0, "b": 0.0, "y": 0.0}    # 'y' absent from cand
    c = build_paired_ledger(cand, ref)
    assert c.n == 2          # only a, b are paired
    assert c.wins == 2 and c.losses == 0


def test_compare_paired_equal_wins_losses_not_better():
    cand = _items(1, 0, 1, 0)
    ref = _items(0, 1, 0, 1)
    c = build_paired_ledger(cand, ref)   # 2 wins, 2 losses
    assert c.diff == 0
    assert c.better is False
    assert c.significant is False


def test_compare_paired_handles_continuous_grades():
    # soft/continuous hard: win/loss decided by sign of the per-item difference
    cand = {"a": 0.9, "b": 0.2, "c": 0.5}
    ref = {"a": 0.4, "b": 0.6, "c": 0.5}
    c = build_paired_ledger(cand, ref)
    assert (c.wins, c.losses, c.ties) == (1, 1, 1)


# ── paired_gate_action: plain mode (wins > losses) ───────────────────────
def test_paired_plain_accept_new_best_when_beats_current_and_best():
    cand = _items(1, 1, 1, 0)
    cur = _items(0, 0, 0, 0)
    best = _items(0, 0, 0, 0)
    action, diag = paired_gate_action(cand, cur, best, require_significant=False)
    assert action == "accept_new_best"
    assert diag["vs_current"]["diff"] == 3
    assert diag["vs_best"] is not None


def test_paired_plain_accept_not_best_when_beats_current_only():
    cand = _items(1, 1, 0, 0)   # beats current
    cur = _items(0, 0, 0, 0)
    best = _items(1, 1, 1, 1)   # but loses to a stronger best
    action, _ = paired_gate_action(cand, cur, best, require_significant=False)
    assert action == "accept"


def test_paired_plain_reject_when_not_better_than_current():
    cand = _items(1, 0, 0, 0)
    cur = _items(0, 1, 1, 0)   # cand loses 1-2
    best = cur
    action, diag = paired_gate_action(cand, cur, best, require_significant=False)
    assert action == "reject"
    assert diag["vs_best"] is None   # short-circuits before comparing to best


# ── paired_gate_action: significance mode (paired_sig) ───────────────────
def test_paired_sig_rejects_insignificant_even_if_better():
    # 2 wins, 0 losses -> better, but p = 1/4 = 0.25 > 0.05 -> reject under sig
    cand = _items(1, 1, 0, 0)
    cur = _items(0, 0, 0, 0)
    best = cur
    plain, _ = paired_gate_action(cand, cur, best, require_significant=False)
    sig, diag = paired_gate_action(cand, cur, best, require_significant=True, alpha=0.05)
    assert plain == "accept_new_best"
    assert sig == "reject"
    # significance ablation is logged regardless of the active predicate
    assert diag["would_accept_plain"] is True
    assert diag["would_accept_significant"] is False


def test_paired_sig_accepts_when_significant():
    # 5 wins, 0 losses -> p = 1/32 ≈ 0.031 < 0.05 -> accept under sig
    cand = _items(1, 1, 1, 1, 1)
    cur = _items(0, 0, 0, 0, 0)
    best = cur
    sig, diag = paired_gate_action(cand, cur, best, require_significant=True, alpha=0.05)
    assert sig == "accept_new_best"
    assert diag["would_accept_significant"] is True


# ── STRICT regression: evaluate_gate refactor is behavior-identical ──────
def _strict_reference(cand_score, current_score, best_score):
    """The ORIGINAL scalar gate logic, inlined, as the regression oracle."""
    if cand_score > current_score:
        return "accept_new_best" if cand_score > best_score else "accept"
    return "reject"


@pytest.mark.parametrize(
    "cand, current, best",
    [
        (0.70, 0.50, 0.50),   # beats both -> accept_new_best
        (0.55, 0.50, 0.60),   # beats current only -> accept
        (0.50, 0.50, 0.60),   # ties current -> reject
        (0.40, 0.50, 0.60),   # below current -> reject
        (0.60, 0.60, 0.60),   # ties both -> reject
    ],
)
def test_evaluate_gate_strict_matches_original_logic(cand, current, best):
    res = evaluate_gate(
        candidate_skill="CAND",
        cand_hard=cand,
        current_skill="CUR",
        current_score=current,
        best_skill="BEST",
        best_score=best,
        best_step=3,
        global_step=7,
        metric="hard",
    )
    assert res.action == _strict_reference(cand, current, best)


def test_evaluate_gate_accept_new_best_updates_state():
    res = evaluate_gate(
        candidate_skill="CAND",
        cand_hard=0.70,
        current_skill="CUR",
        current_score=0.50,
        best_skill="BEST",
        best_score=0.50,
        best_step=3,
        global_step=7,
        metric="hard",
    )
    assert res.action == "accept_new_best"
    assert res.current_skill == "CAND" and res.best_skill == "CAND"
    assert res.current_score == 0.70 and res.best_score == 0.70
    assert res.best_step == 7


def test_evaluate_gate_reject_preserves_state():
    res = evaluate_gate(
        candidate_skill="CAND",
        cand_hard=0.40,
        current_skill="CUR",
        current_score=0.50,
        best_skill="BEST",
        best_score=0.60,
        best_step=3,
        global_step=7,
        metric="hard",
    )
    assert res.action == "reject"
    assert res.current_skill == "CUR" and res.best_skill == "BEST"
    assert res.current_score == 0.50 and res.best_score == 0.60
    assert res.best_step == 3


# ── gate_result_for_action: the shared mapping used by the paired path ───
def test_gate_result_for_action_matches_each_action():
    """The paired path builds GateResult via gate_result_for_action; it must
    produce the SAME state the scalar evaluate_gate would for each action."""
    kw = dict(
        candidate_skill="CAND", cand_score=0.70,
        current_skill="CUR", current_score=0.50,
        best_skill="BEST", best_score=0.60, best_step=3, global_step=7,
    )
    anb = gate_result_for_action("accept_new_best", **kw)
    assert (anb.current_skill, anb.best_skill, anb.best_step) == ("CAND", "CAND", 7)
    assert anb.current_score == 0.70 and anb.best_score == 0.70

    acc = gate_result_for_action("accept", **kw)
    assert (acc.current_skill, acc.best_skill, acc.best_step) == ("CAND", "BEST", 3)
    assert acc.current_score == 0.70 and acc.best_score == 0.60

    rej = gate_result_for_action("reject", **kw)
    assert (rej.current_skill, rej.best_skill) == ("CUR", "BEST")
    assert rej.current_score == 0.50 and rej.best_score == 0.60


def test_gate_result_for_action_rejects_unknown():
    with pytest.raises(ValueError):
        gate_result_for_action(
            "bogus", candidate_skill="C", cand_score=0.5,
            current_skill="X", current_score=0.1, best_skill="B",
            best_score=0.2, best_step=0, global_step=1,
        )
