"""Zero-API tests for sage.gate (SAGE: localized credit assignment).

L3 SAGE gate core: per-item regression/fix counts on the free D_sel signal,
the prior work regression rate (regression rate), and the regression-aware accept predicate
(``c - lam*b > 0`` AND ``regression rate <= tau``) whose lam=1, tau=1 default produces the same
action as the vanilla net gate (on hard 0/1 grades). See ``handoff/DRIFT-GUARD-DESIGN.md`` §3.2.
"""
import pytest

from sage.gate import (
    PairedCounts,
    regression_rate,
    sage_accept,
    sage_gate_action,
    fix_rate,
    pool_paired_counts,
    paired_counts,
)
from sage.evidence import build_paired_ledger


def _items(*vals):
    """Per-item hard 0/1 grades keyed by index: (1,0,1) -> {'0':1.,'1':0.,'2':1.}."""
    return {str(i): float(v) for i, v in enumerate(vals)}


# ── regression / fix counting (b = regressions, c = fixes) ───────────────────

def test_counts_basic():
    # cand=[1,0,0,1,1] vs inc=[1,1,1,0,0]: i1/i2 regress, i3/i4 fix.
    counts = paired_counts(_items(1, 0, 0, 1, 1), _items(1, 1, 1, 0, 0))
    assert isinstance(counts, PairedCounts)
    assert (counts.b, counts.c) == (2, 2)
    assert counts.n_incumbent_correct == 3
    assert counts.n == 5


def test_counts_only_paired_intersection():
    cand = {"a": 1.0, "b": 0.0, "x": 1.0}   # x absent from incumbent
    inc = {"a": 1.0, "b": 1.0, "y": 0.0}    # y absent from candidate
    counts = paired_counts(cand, inc)
    assert counts.n == 2                      # only a, b are paired
    assert (counts.b, counts.c) == (1, 0)     # b: inc1→cand0; a: tie


# ── regression rate (prior work regression rate over previously-correct items) ───────────────

def test_acr_is_regressions_over_incumbent_correct():
    counts = paired_counts(_items(1, 0, 0, 1, 1), _items(1, 1, 1, 0, 0))
    assert regression_rate(counts) == pytest.approx(2 / 3)   # b=2 over 3 incumbent-correct


def test_acr_zero_when_incumbent_has_no_correct():
    counts = paired_counts(_items(1, 1), _items(0, 0))
    assert counts.n_incumbent_correct == 0
    assert regression_rate(counts) == 0.0                    # nothing correct to break -> no regression


# ── regression-aware predicate: lam=1, tau=1 default == vanilla net gate ───────────

def test_default_predicate_accepts_net_positive():
    counts = paired_counts(_items(0, 1, 1), _items(0, 0, 0))   # c=2, b=0
    assert sage_accept(counts) is True


def test_default_predicate_rejects_tie():
    counts = paired_counts(_items(1, 0), _items(0, 1))         # c=1, b=1
    assert sage_accept(counts) is False                         # vanilla: c>b strict


def test_default_predicate_rejects_net_negative():
    counts = paired_counts(_items(1, 0, 0), _items(0, 1, 1))   # c=1, b=2
    assert sage_accept(counts) is False


# ── lambda: a regression costs lam fixes ─────────────────────────────────────

def test_lambda_penalizes_regressions():
    counts = paired_counts(_items(1, 1, 1, 0, 0), _items(0, 0, 0, 1, 1))  # c=3, b=2
    assert sage_accept(counts) is True                  # vanilla: 3>2 accept
    assert sage_accept(counts, lam=2.0) is False        # 3 - 2*2 = -1 < 0 reject


# ── tau: hard cap on catastrophic regression even when net-positive ───────────────

def test_tau_caps_catastrophic_regression():
    # c=5 fixes, b=4 regressions, 5 incumbent-correct -> regression rate=0.8; net +1.
    cand = _items(0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
    inc = _items(1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
    counts = paired_counts(cand, inc)
    assert (counts.b, counts.c, counts.n_incumbent_correct) == (4, 5, 5)
    assert sage_accept(counts) is True                  # default tau=1 no-op, net +1
    assert sage_accept(counts, tau=0.5) is False        # regression rate 0.8 > 0.5 -> reject


# ── optional significance gate (reuses pairgate sign test) ───────────────────

def test_significance_gate_abstains_under_weak_evidence():
    counts = paired_counts(_items(1, 1), _items(0, 0))         # c=2, b=0, p=0.25
    assert sage_accept(counts) is True                          # plain accepts
    assert sage_accept(counts, require_significant=True) is False


def test_significance_gate_accepts_strong_evidence():
    counts = paired_counts(_items(1, 1, 1, 1, 1, 1), _items(0, 0, 0, 0, 0, 0))  # c=6,b=0,p=1/64
    assert sage_accept(counts, require_significant=True) is True


# ── faithfulness guard: default predicate == vanilla paired direction ────────

def test_default_predicate_matches_vanilla_paired_better():
    # sage_accept(lam=1, tau=1) must equal the vanilla net gate, which on
    # hard 0/1 is pairgate.build_paired_ledger(...).better (wins > losses).
    cases = [
        (_items(0, 1, 1), _items(0, 0, 0)),       # net positive
        (_items(1, 0), _items(0, 1)),             # tie
        (_items(1, 0, 0), _items(0, 1, 1)),       # net negative
        (_items(1, 1, 1, 0, 0), _items(0, 0, 0, 1, 1)),
        (_items(1, 0, 1, 0, 1, 0), _items(0, 1, 0, 1, 0, 1)),
        (_items(1, 1, 1, 1), _items(1, 1, 1, 1)),  # all tie
    ]
    for cand, inc in cases:
        counts = paired_counts(cand, inc)
        assert sage_accept(counts) is build_paired_ledger(cand, inc).better


# ── pooled metrics (the primary diagnostic across accept events / seeds) ─────

def test_pool_sums_counts():
    pooled = pool_paired_counts([
        PairedCounts(n=5, b=2, c=1, n_incumbent_correct=3),
        PairedCounts(n=4, b=1, c=2, n_incumbent_correct=2),
    ])
    assert (pooled.n, pooled.b, pooled.c, pooled.n_incumbent_correct) == (9, 3, 3, 5)


def test_pooled_acr_is_total_regressions_over_total_incumbent_correct():
    pooled = pool_paired_counts([
        PairedCounts(n=5, b=2, c=1, n_incumbent_correct=3),
        PairedCounts(n=4, b=1, c=2, n_incumbent_correct=2),
    ])
    assert regression_rate(pooled) == pytest.approx(3 / 5)


def test_pool_empty_is_zero():
    pooled = pool_paired_counts([])
    assert (pooled.n, pooled.b, pooled.c, pooled.n_incumbent_correct) == (0, 0, 0, 0)
    assert regression_rate(pooled) == 0.0


def test_fix_rate_is_fixes_over_incumbent_wrong():
    # n=5, incumbent_correct=3 -> incumbent_wrong=2; c=1 fix -> 1/2.
    assert fix_rate(PairedCounts(n=5, b=2, c=1, n_incumbent_correct=3)) == pytest.approx(0.5)


def test_fix_rate_zero_when_incumbent_all_correct():
    assert fix_rate(PairedCounts(n=4, b=0, c=0, n_incumbent_correct=4)) == 0.0


# ── sage_gate_action: the (action, diag) wrapper the trainer calls ──────────
# Mirrors sage.evidence.paired_gate_action: accept into the trajectory if the
# candidate regression-aware-beats the *current* skill; mark new best if it also
# regression-aware-beats the *best* skill. action in {accept_new_best, accept, reject}.

def test_gate_action_accept_new_best_when_beats_both():
    action, _ = sage_gate_action(_items(1, 1, 1), _items(0, 0, 0), _items(0, 0, 0))
    assert action == "accept_new_best"


def test_gate_action_accept_when_beats_current_not_best():
    action, _ = sage_gate_action(_items(1, 1, 0), _items(0, 0, 0), _items(1, 1, 1))
    assert action == "accept"


def test_gate_action_reject_when_fails_current():
    action, _ = sage_gate_action(_items(0, 0, 0), _items(1, 1, 1), _items(1, 1, 1))
    assert action == "reject"


def test_gate_action_lambda_rejects_regressiony_candidate_vanilla_would_accept():
    # vs current: c=3, b=2 -> vanilla accepts, lam=2 rejects.
    cand, cur, best = _items(1, 1, 1, 0, 0), _items(0, 0, 0, 1, 1), _items(0, 0, 0, 0, 0)
    a_vanilla, _ = sage_gate_action(cand, cur, best)                 # lam=1 default
    a_regression, diag = sage_gate_action(cand, cur, best, lam=2.0)
    assert a_vanilla in {"accept", "accept_new_best"}
    assert a_regression == "reject"
    assert diag["would_accept_plain"] is True                         # vanilla net would accept
    assert diag["vs_current"]["b"] == 2 and diag["vs_current"]["c"] == 3


def test_gate_action_diag_exposes_acr_and_lam_tau():
    _, diag = sage_gate_action(_items(1, 1, 0), _items(0, 0, 0), _items(0, 0, 0), lam=1.5, tau=0.8)
    assert diag["lam"] == 1.5 and diag["tau"] == 0.8
    assert "regression_rate" in diag["vs_current"]


def test_gate_action_default_matches_strict_scalar_actions():
    # lam=1, tau=1 must reproduce the vanilla scalar gate's three-outcome action.
    a_best, _ = sage_gate_action(_items(1, 1, 1), _items(0, 0, 0), _items(0, 0, 0))
    assert a_best == "accept_new_best"                      # beats current AND best
    a_acc, _ = sage_gate_action(_items(1, 0), _items(0, 0), _items(1, 0))
    assert a_acc == "accept"                                # beats current, ties best
    a_rej, _ = sage_gate_action(_items(0, 0, 0), _items(1, 1, 1), _items(0, 0, 0))
    assert a_rej == "reject"                                # loses to current


def test_gate_action_diag_attributes_rejection_to_tau_vs_lambda():
    # c=5, b=4, 5 incumbent-correct -> regression rate=0.8, net +1. tau=0.5 rejects via the cap,
    # not the net check -> the diag must let us tell which one fired.
    cand = _items(0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
    inc = _items(1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
    action, diag = sage_gate_action(cand, inc, inc, tau=0.5)
    assert action == "reject"
    assert diag["would_accept_plain"] is True              # vanilla net would accept
    assert diag["would_accept_net"] is True                # lam check alone passes -> tau caused it
    assert diag["vs_current"]["fix_rate"] == pytest.approx(5 / 5)  # 5 fixes over 5 incumbent-wrong


def test_gate_action_require_significant_abstains_through_gate():
    # c=2, b=0 -> p=0.25; require_significant must reject at the gate level too.
    action, _ = sage_gate_action(_items(1, 1), _items(0, 0), _items(0, 0), require_significant=True)
    assert action == "reject"


def test_counts_empty_intersection_is_zero_and_rejects():
    counts = paired_counts({"a": 1.0}, {"b": 1.0})   # no shared ids
    assert (counts.n, counts.b, counts.c, counts.n_incumbent_correct) == (0, 0, 0, 0)
    assert sage_accept(counts) is False               # net 0 - 0 = 0, not > 0
    assert fix_rate(counts) == 0.0
