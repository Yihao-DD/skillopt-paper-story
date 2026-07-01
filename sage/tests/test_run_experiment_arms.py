"""--arms selector: choose which attribution arms a run launches (cost control).

A beam-only sweep point should NOT pay for the greedy (k1) and QD (k4) arms it doesn't
need. ``select_arm_specs`` maps a comma list of friendly names (k1 / beam / qd) to the
``(k, tag, use_ledger, n_cells)`` spec tuples ``run()`` already consumes, so each paid
point runs exactly the arms requested. Pure (no IO / no model): zero API.
"""
from __future__ import annotations

import pytest

from scripts.run_experiment import resolve_plan, select_arm_specs, verdict_lines


def _tags(specs):
    return [s[1] for s in specs]


def test_default_arms_are_k1_beam_qd() -> None:
    specs = select_arm_specs("k1,beam,qd", k=4, rcv=False)
    assert _tags(specs) == ["k1", "k1wide", "k4"]


def test_beam_only_runs_single_arm() -> None:
    specs = select_arm_specs("beam", k=4, rcv=False)
    assert _tags(specs) == ["k1wide"]
    assert specs[0] == (4, "k1wide", False, 1)        # width K=4, single-cell (pure beam)


def test_k1_and_beam_skip_qd() -> None:
    assert _tags(select_arm_specs("k1,beam", k=8, rcv=False)) == ["k1", "k1wide"]


def test_rcv_appended_only_when_qd_selected() -> None:
    assert _tags(select_arm_specs("qd", k=4, rcv=True)) == ["k4", "k4rcv"]
    assert _tags(select_arm_specs("beam", k=4, rcv=True)) == ["k1wide"]   # no qd => no rcv arm


def test_unknown_arm_rejected() -> None:
    with pytest.raises(ValueError):
        select_arm_specs("k1,bogus", k=4, rcv=False)


def test_empty_arms_rejected() -> None:
    with pytest.raises(ValueError):
        select_arm_specs("", k=4, rcv=False)


def test_duplicate_arms_deduped_preserving_order() -> None:
    assert _tags(select_arm_specs("beam,k1,beam", k=4, rcv=False)) == ["k1wide", "k1"]


def test_resolve_plan_defaults_arms_to_all_three() -> None:
    assert resolve_plan(full=True).arms == "k1,beam,qd"


def test_resolve_plan_passes_and_validates_arms() -> None:
    assert resolve_plan(full=True, arms="k1,beam").arms == "k1,beam"
    with pytest.raises(ValueError):
        resolve_plan(full=True, arms="nope")


# ── verdict_lines: subset-tolerant human-readable printout (regression: beam-only crashed) ─

def test_verdict_lines_tolerates_missing_arms() -> None:
    summary = {
        "baseline_hard": 0.5, "arms_run": ["k1wide"],
        "k1wide": {"best": 1.0, "n_occupied": 1, "n_proposed": 76, "expensive_evals": 5,
                   "dedup_mode": "skill_hash", "n_behavior_dedup_dropped": 0},
        "verdict": {"k1wide_no_behavior_throttle": True},
    }
    text = "\n".join(verdict_lines(summary))      # must NOT raise on the absent k1/qd arms
    assert "K1wide" in text and "skill_hash" in text
    assert "K=1" not in text                       # greedy arm absent => not printed


def test_verdict_lines_includes_all_present_arms() -> None:
    summary = {
        "baseline_hard": 0.4, "arms_run": ["k1", "k1wide", "k4"],
        "k1": {"best": 0.5, "n_occupied": 1, "n_proposed": 0, "expensive_evals": 24},
        "k1wide": {"best": 0.6, "n_occupied": 1, "n_proposed": 30, "expensive_evals": 24,
                   "dedup_mode": "skill_hash", "n_behavior_dedup_dropped": 0},
        "k4": {"best": 0.55, "n_occupied": 5, "n_proposed": 30, "expensive_evals": 24},
        "verdict": {"q_beam_payoff_over_greedy": True, "q4_archive_payoff_over_width": False},
    }
    text = "\n".join(verdict_lines(summary))
    assert "K=1" in text and "K1wide" in text and "k4" in text
    assert "greedy" in text                        # the beam-vs-greedy verdict line is present
