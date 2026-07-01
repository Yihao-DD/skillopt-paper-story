"""Faithfulness guards for the dual-evidence beam proposal (Arm B), zero-API.

Mirrors test_train_ees_integration's source-inspection style. The behavioural
slice logic is tested in test_curriculum.py::select_failure_evidence; here we pin
the trainer-wiring contracts we cannot exercise without a paid run:
- ``dual_evidence`` is an ISOLATED elif branch — seed / structured / adaptive /
  train_ees and the K=1 path stay byte-unchanged;
- candidate 0 is the official full-evidence proposal; candidate >=1 reflects on a
  failure-focused slice via ``select_failure_evidence`` (the TRAIN rollout only);
- ``_propose_one``'s ``evidence_k`` defaults to the shared ``beam_rollout_results``
  (every other mode is unchanged);
- the D_sel gate is untouched inside the branch;
- per-candidate logging (candidate0_sel / candidate1_sel / selected /
  accepted type / hard_pool_ids) is emitted to ``dual_evidence_events.jsonl``.
"""
import inspect

import skillopt.engine.trainer as trainer_mod


def _src():
    return inspect.getsource(trainer_mod)


def test_dual_evidence_is_a_valid_beam_proposal():
    assert '"seed", "structured", "adaptive", "train_ees", "dual_evidence"' in _src()


def test_dual_evidence_dispatch_is_isolated_elif():
    src = _src()
    assert 'elif beam_proposal == "dual_evidence" and beam_width > 1:' in src
    # the default parallel dispatch (K=1 / seed / structured) survives untouched
    assert "_run_rollouts_parallel(list(range(beam_width)), _propose_one)" in src


def test_candidate1_uses_failure_slice_candidate0_uses_full_evidence():
    src = _src()
    assert "select_failure_evidence" in src
    assert "evidence_k=_fail_ev" in src  # candidate >=1 gets the failure slice


def test_propose_one_evidence_defaults_to_shared_rollout():
    # off-path (no evidence_k) reflects on the shared beam_rollout_results.
    assert "evidence_k if evidence_k is not None else beam_rollout_results" in _src()


def test_dual_evidence_logs_per_candidate_types_and_sel_scores():
    src = _src()
    assert "dual_evidence_events.jsonl" in src
    for field in (
        "candidate0_sel",
        "candidate1_sel",
        "candidate1_n_hard_actual",
        "candidate1_fallback_reason",
        "selected_candidate_type",
        "accepted_candidate_type",
        "hard_pool_ids",
    ):
        assert field in src


def test_dual_evidence_reverts_to_normal_when_too_few_failures():
    # too few hard failures -> candidate 1 uses the normal full-evidence proposal
    src = _src()
    assert "if _fail_ev is None" in src
    assert "de_fallback_reason" in src


def test_dual_evidence_n_random_zero_is_honored_not_coerced():
    # `0 or 20 == 20` would silently turn Arm B's pure-failure n_random=0 into 20,
    # re-diluting candidate 1 with passing tasks — the degeneracy Arm B avoids.
    src = _src()
    assert 'dual_evidence_n_random", 20) or 20' not in src
    assert 'dual_evidence_n_random", 20))' in src


def test_dual_evidence_branch_does_not_touch_the_gate():
    """The dispatch branch must not introduce gate-acceptance edits (D_sel stays strict)."""
    src = _src()
    i = src.index('elif beam_proposal == "dual_evidence" and beam_width > 1:')
    j = src.index("_run_rollouts_parallel(list(range(beam_width)), _propose_one)", i)
    branch = src[i:j]
    assert "gate" not in branch.lower()
