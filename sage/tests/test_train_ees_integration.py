"""Faithfulness guards for the Train-EES trainer path (zero-API, source-inspection).

The paid run's credibility hinges on contracts we cannot exercise without spending:
- the edit-level micro-eval touches ONLY the TRAIN split (D_train_micro) — never D_sel
  (valid_seen) or D_test (test);
- D_sel stays the final candidate gate (unchanged);
- D_test is untouched during training;
- K=1 and existing beam modes are byte-unchanged (train_ees is an isolated elif branch);
- ees_events.jsonl logs the required fields; micro-evals are counted as extra budget.

We pin these by inspecting the trainer source — the same style as
test_beam_proposal_parallel's dispatch guard. Behavior is validated separately by the
real smoke run before the paid launch.
"""
import inspect

import skillopt.engine.trainer as trainer_mod


def _src():
    return inspect.getsource(trainer_mod)


def _train_ees_body():
    """The _propose_train_ees function body (up to the dispatch comment that follows it)."""
    src = _src()
    i = src.index("def _propose_train_ees(k):")
    j = src.index("# K candidates concurrently; results come back in k order", i)
    return src[i:j]


def test_train_ees_dispatch_is_isolated_elif():
    src = _src()
    assert 'elif beam_proposal == "train_ees" and beam_width > 1:' in src
    assert "_propose_train_ees(_k)" in src
    # the default parallel dispatch (K=1 / seed / structured) survives untouched
    assert "_run_rollouts_parallel(list(range(beam_width)), _propose_one)" in src
    # "train_ees" is a valid beam_proposal
    assert '"seed", "structured", "adaptive", "train_ees"' in src


def test_micro_eval_is_train_only_never_dsel_or_dtest():
    body = _train_ees_body()
    # D_train_micro is carved from the TRAIN split...
    assert 'split="train"' in body
    # ...and the micro-eval rolls out the parent + each edit group on micro_items
    assert "micro_items, current_skill" in body   # parent baseline rollout
    assert "micro_items, g_skill" in body         # per-group rollout
    # ...and NEVER references the selection or test splits inside the micro-eval path
    assert "valid_seen" not in body
    assert 'split="test"' not in body and "split='test'" not in body


def test_dsel_remains_the_final_gate_outside_micro_eval():
    src = _src()
    # the survivor selection eval (the gate signal) still uses valid_seen — but that is
    # OUTSIDE _propose_train_ees (asserted train-only above), i.e. D_sel is gate-only.
    assert 'split="valid_seen"' in src


def test_train_ees_fallback_path_exists():
    body = _train_ees_body()
    assert "_finalize_normal(" in body
    for reason in ("empty_pool", "no_micro_items", "no_group_passed"):
        assert reason in body, f"missing fallback reason: {reason}"
    # fallback reuses the normal ranked proposal (rank_and_select), never a degenerate no-op
    assert "rank_and_select(" in body


def test_ees_events_logged_with_required_fields():
    src = _src()
    assert "ees_events.jsonl" in src
    for field in (
        "parent_hash", "candidate0_hash", "candidate1_hash", "selected_candidate",
        "edit_group_ids", "fix_count", "regression_count", "net_gain", "micro_score",
        "D_sel_score_candidate0", "D_sel_score_candidate1", "accepted",
        "accepted_candidate_type", "final_best_hash_after_step",
    ):
        assert f'"{field}"' in src, f"missing ees_events field: {field}"


def test_micro_evals_counted_as_extra_budget():
    src = _src()
    assert 'target_train_rollouts += int(_c.get("ees", {}).get("n_micro_evals"' in src
