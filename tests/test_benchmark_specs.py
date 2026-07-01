import json
import sys
from pathlib import Path

import pytest

from benchmarks.common import run_benchmark
from benchmarks.common.schema import load_spec


REPO_ROOT = Path(__file__).resolve().parents[1]

# Each benchmark spec now drives the REAL result-producing pipeline
# (repro/official/run_ssb_official.py) instead of the old print-only scaffold.
# ALFWorld is not an --env of that driver (separate TextWorld env), so its spec
# invokes the real SkillOpt trainer directly.
_DRIFT = ["--gate", "sage", "--sage-loss-weight", "2", "--sage-regression-tau", "1"]


def _driver_cmd(env: str, tag: str) -> list[str]:
    return [
        "<python>",
        "repro/official/run_ssb_official.py",
        "--mode",
        "full",
        "--env",
        env,
        *_DRIFT,
        "--tag",
        tag,
    ]


BENCHMARKS = {
    "spreadsheetbench": {
        "task_file": "data/raw/spreadsheetbench/tasks.jsonl",
        "output_dir": "outputs/spreadsheetbench",
        "command": _driver_cmd("spreadsheetbench", "spreadsheetbench_sage"),
    },
    "livemath": {
        "task_file": "data/raw/livemath/tasks.jsonl",
        "output_dir": "outputs/livemath",
        "command": _driver_cmd("livemathematicianbench", "livemath_sage"),
    },
    "searchqa": {
        "task_file": "data/raw/searchqa/tasks.jsonl",
        "output_dir": "outputs/searchqa",
        "command": _driver_cmd("searchqa", "searchqa_sage"),
    },
    "officeqa": {
        "task_file": "data/raw/officeqa/tasks.jsonl",
        "output_dir": "outputs/officeqa",
        "command": _driver_cmd("officeqa", "officeqa_sage"),
    },
    "alfworld": {
        "task_file": "data/raw/alfworld/tasks.jsonl",
        "output_dir": "outputs/alfworld",
        "command": [
            "<python>",
            "SkillOpt/scripts/train.py",
            "--config",
            "configs/alfworld/default.yaml",
            "--num_epochs",
            "4",
            "--split_dir",
            "data/alfworld_sel_v18",
            "--cfg-options",
            "evaluation.gate_select=sage",
            "evaluation.sage_loss_weight=2",
            "evaluation.sage_regression_tau=1",
        ],
    },
}


def _spec_path(benchmark: str) -> Path:
    return REPO_ROOT / "benchmarks" / benchmark / "spec.json"


@pytest.mark.parametrize(("benchmark", "expected"), BENCHMARKS.items())
def test_benchmark_spec_matches_launcher_contract(benchmark, expected):
    spec = load_spec(_spec_path(benchmark))

    assert spec.name == benchmark
    assert spec.task_file == expected["task_file"]
    assert spec.output_dir == expected["output_dir"]
    assert spec.command == expected["command"]
    assert spec.env == {}
    assert spec.description


def test_benchmark_specs_dry_run_write_manifests_in_temp_outputs(tmp_path, capsys):
    for benchmark in BENCHMARKS:
        spec = load_spec(_spec_path(benchmark))
        temp_output = tmp_path / benchmark
        temp_spec_path = tmp_path / f"{benchmark}.json"
        temp_spec_path.write_text(
            json.dumps(
                {
                    "name": spec.name,
                    "task_file": spec.task_file,
                    "output_dir": str(temp_output),
                    "command": spec.command,
                    "env": spec.env,
                    "description": spec.description,
                }
            ),
            encoding="utf-8",
        )

        exit_code = run_benchmark.main([str(temp_spec_path), "--dry-run"])

        expected_command = [sys.executable, *spec.command[1:]]
        assert exit_code == 0
        assert json.loads(capsys.readouterr().out) == expected_command
        manifest = temp_output / "launch_manifest.json"
        assert json.loads(manifest.read_text(encoding="utf-8")) == {
            "benchmark": spec.name,
            "command": expected_command,
            "env": spec.env,
            "dry_run": True,
        }
