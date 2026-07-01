"""Zero-API guards for the two speed-optimization flags (--gen-n / --task-timeout).

Both are BEHAVIOR-PRESERVING by default: the defaults here pin current behavior
exactly (gen_n is None => gen set not extra-capped; task_timeout=600 => the fork's
existing codegen exec timeout). Opt-in only, for speed:
  - --gen-n N      caps the D_tr generation/rollout set independently of --n
                   (propose rolls out the parent on ALL gen_items, but reflection
                   only uses an 8-item minibatch -> ~10x waste);
  - --task-timeout S  lowers the codegen per-task exec timeout (default 600) to
                   kill hung generated programs instead of waiting out the full 600s.

The make_producer plumbing test fakes the fork's SpreadsheetBenchAdapter (the import
happens INSIDE make_producer, so we monkeypatch the module attribute) and records the
exec_timeout kwarg — no model, no network, no task IO.
"""
import pytest

from scripts.run_experiment import build_parser, resolve_plan


# --- Change 1 + 2: resolve_plan plumbs both flags; defaults preserve behavior -------

def test_resolve_plan_speed_flags_pass_through():
    # Arrange / Act
    plan = resolve_plan(full=True, gen_n=16, task_timeout=120)
    # Assert
    assert plan.gen_n == 16
    assert plan.task_timeout == 120


def test_resolve_plan_speed_flags_defaults_preserve_behavior():
    # The default-preserving contract: no extra gen cap, fork's 600s codegen timeout.
    plan = resolve_plan(full=True)
    assert plan.gen_n is None      # None => generation set NOT extra-capped (current behavior)
    assert plan.task_timeout == 600  # 600 => unchanged fork codegen exec timeout


# --- Change 1 + 2: build_parser exposes both flags; defaults preserve behavior ------

def test_parser_accepts_speed_flags():
    args = build_parser().parse_args(["--full", "--gen-n", "16", "--task-timeout", "120"])
    assert args.gen_n == 16
    assert args.task_timeout == 120


def test_parser_speed_flag_defaults_preserve_behavior():
    args = build_parser().parse_args(["--full"])
    assert args.gen_n is None
    assert args.task_timeout == 600


# --- Change 2: make_producer forwards exec_timeout to the fork adapter --------------

class _RecordingAdapter:
    """Duck-typed stand-in for the fork's SpreadsheetBenchAdapter that only records
    its construction kwargs — no data_root IO, no model, no rollout."""

    captured: dict = {}

    def __init__(self, **kwargs):
        type(self).captured = dict(kwargs)


def _patch_fork_adapter(monkeypatch):
    # make_producer does `from skillopt.envs.spreadsheetbench.adapter import
    # SpreadsheetBenchAdapter` INSIDE the function, so patch the module attribute.
    monkeypatch.setattr(
        "skillopt.envs.spreadsheetbench.adapter.SpreadsheetBenchAdapter",
        _RecordingAdapter,
    )


def test_make_producer_forwards_exec_timeout(monkeypatch):
    from sage.adapter_skillopt import make_producer

    _patch_fork_adapter(monkeypatch)
    make_producer(items=[{"id": "x"}], data_root="/tmp", out_root="/tmp", exec_timeout=120)
    assert _RecordingAdapter.captured["exec_timeout"] == 120


def test_make_producer_exec_timeout_defaults_to_600(monkeypatch):
    from sage.adapter_skillopt import make_producer

    _patch_fork_adapter(monkeypatch)
    make_producer(items=[{"id": "x"}], data_root="/tmp", out_root="/tmp")
    # Default preserves current behavior: the fork's 600s codegen exec timeout.
    assert _RecordingAdapter.captured["exec_timeout"] == 600
