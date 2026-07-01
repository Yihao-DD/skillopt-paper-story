"""Contract tests for the ALFWorld one-click launcher: setup plan + train command."""
from __future__ import annotations

from scripts.sage_launch_alfworld import _train_cmd, setup_plan


def test_setup_plan_installs_downloads_and_builds():
    plan = setup_plan("/env/bin/python", "/data/alf")
    joined = [" ".join(cmd) for _, cmd in plan]

    # installs the alfworld + textworld stack into the given interpreter
    assert any("pip install" in j and "alfworld" in j for j in joined)
    # downloads the game data via the alfworld-download console script
    assert any("alfworld-download" in j for j in joined)
    # builds the selection splits from the downloaded data
    assert any("build_alfworld_splits.py" in j and "--alfworld-data /data/alf" in j for j in joined)


def test_train_cmd_sage_gate_vs_strict():
    sage = " ".join(_train_cmd("/p", 1, "qwen-plus", "alf_sage_s1", "sage", 2.0, 1.0))
    assert "evaluation.gate_select=sage" in sage
    assert "evaluation.sage_loss_weight=2.0" in sage
    assert "--split_dir data/alfworld_sel_v18" in sage

    strict = " ".join(_train_cmd("/p", 1, "qwen-plus", "alf_strict_s1", None, 0, 0))
    assert "gate_select" not in strict  # strict = the default gate, no cfg override
    assert "--config configs/alfworld/default.yaml" in strict
