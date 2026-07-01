#!/usr/bin/env python3
"""One-click SAGE launcher — ALFWorld.

ALFWorld is not a ``run_ssb_official.py --env`` benchmark: it needs a SEPARATE
Python environment (alfworld + textworld) and runs through the SkillOpt trainer
directly. This launcher mirrors ``scripts/sage_launch.py`` for ALFWorld only and
emits the SAME two table groups in the SAME format (one table per seed, clean
2-decimal FLOORed numbers, no annotations):

  Group A (final score):     | benchmark | greedy | 组件1 | 组件2 inference-aware |
  Group B (regression rate): | benchmark | 朴素(vanilla)Acr | drift ship 后 Acr | 组件/配置 |

Per seed it runs a strict baseline pass + a SAGE-gate pass, a post-hoc selection
on the strict trajectory (mean = 组件1, lower_bound = 组件2 inference-aware) for
the final-score row, and the within-run regression rate for the Acr row.

Prerequisites (see handoff/ALFWORLD-RUN-HANDOFF.md for setup):
  * a Python interpreter with alfworld + textworld + SkillOpt deps  (--python)
  * ALFWORLD_DATA pointing at the downloaded game data              (--alfworld-data)
  * the splits data/alfworld_sel_v18 (gate/test) + data/alfworld_sel_v60 (selection)

Quick start (nothing is spent with --dry-run):

    python scripts/sage_launch_alfworld.py --provider qwen --model qwen-plus \
        --api-key $KEY --python /path/to/alfenv/bin/python \
        --alfworld-data /path/to/alfworld_data --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Reuse the exact table contract + number formatting from the main launcher.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sage_launch import (  # noqa: E402
    PROVIDER_BASE_URL,
    _parse_select_report,
    _write_env_file,
    mask,
    render_acr_tables,
    render_final_tables,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
SKILLOPT_OUT = SKILLOPT_DIR / "outputs"
LABEL = "ALFWorld"
CONFIG = "configs/alfworld/default.yaml"
RULE_C1 = "mean"
RULE_C2 = "lower_bound"
_NUM = re.compile(r"(-?\d+\.\d+)")


def _base_env(base_url: str, api_key: str, alfworld_data: str | None, seed: int) -> dict:
    env = os.environ.copy()
    env["AZURE_OPENAI_ENDPOINT"] = base_url
    env["AZURE_OPENAI_API_KEY"] = api_key            # via env, never argv
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # frozen target (reproducible eval) + diverse optimizer — same contract as the driver.
    env.setdefault("TARGET_TEMPERATURE", "0")
    env.setdefault("TARGET_SEED", "42")
    env.setdefault("OPTIMIZER_TEMPERATURE", "0.8")
    env["OPTIMIZER_SEED"] = str(seed)
    if alfworld_data:
        env["ALFWORLD_DATA"] = alfworld_data
    return env


def _train_cmd(python: str, seed: int, model: str, tag: str,
               gate: str | None, lam: float, tau: float) -> list[str]:
    cmd = [python, "scripts/train.py", "--config", CONFIG,
           "--num_epochs", "4", "--split_dir", "data/alfworld_sel_v18",
           "--use_slow_update", "true", "--use_meta_skill", "true", "--workers", "4",
           "--optimizer_backend", "openai_chat", "--target_backend", "openai_chat",
           "--optimizer_model", model, "--target_model", model,
           "--seed", str(seed), "--out_root", f"outputs/{tag}"]
    if gate == "sage":
        cmd += ["--cfg-options", "evaluation.gate_select=sage",
                f"evaluation.sage_loss_weight={lam}", f"evaluation.sage_regression_tau={tau}"]
    return cmd


def _run(cmd: list[str], env: dict, cwd: Path, dry: bool) -> int:
    print("    $ (cd %s) %s" % (cwd.name, " ".join(cmd)))
    if dry:
        return 0
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


def _read_test_hard(tag: str) -> float | None:
    f = SKILLOPT_OUT / tag / "summary.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    for k in ("test_hard", "final_test_hard", "test"):
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    return None


def _select_scores(python: str, strict_tag: str, model: str, env: dict, dry: bool) -> dict:
    """Post-hoc selection over the strict trajectory: 组件1 (mean) / 组件2 (lower_bound)."""
    # sage_eval_versions.py derives its config from --env (no --config option); passing --config
    # would make argparse exit 2 and silently blank 组件1/组件2. --key valid: reads AZURE_OPENAI_* env / .env.
    eval_cmd = [python, "tools/sage_eval_versions.py", "--tag", strict_tag,
                "--env", "alfworld", "--key", "env",
                "--target-model", model,
                "--val-split-dir", "data/alfworld_sel_v60", "--val-split", "valid_seen",
                "--test-split-dir", "data/alfworld_sel_v18", "--test-split", "valid_unseen"]
    print("    [post-hoc] re-score trajectory on val60 + test:")
    rc = _run(eval_cmd, env, REPO_ROOT, dry)
    if rc:
        print(f"    [post-hoc] WARN: re-score exited {rc}; 组件1/组件2 may be blank")
    report_cmd = [python, "tools/sage_select_report.py", "--tags", strict_tag,
                  "--rules", f"{RULE_C1},{RULE_C2}"]
    rep_env = env.copy()
    rep_env["SKILLOPT_OUT"] = str(SKILLOPT_OUT)
    out = {"greedy": _read_test_hard(strict_tag), "c1": None, "c2": None}
    print("    [post-hoc] select + report:")
    if dry:
        print("    $ " + " ".join(report_cmd))
        return out
    proc = subprocess.run(report_cmd, cwd=REPO_ROOT, env=rep_env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    return _parse_select_report(proc.stdout, out["greedy"])


def _acr_scores(python: str, sage_tag: str, env: dict, dry: bool) -> dict:
    cmd = [python, "tools/sage_regression_rate.py", "--tags", sage_tag]
    rep_env = env.copy()
    rep_env["SKILLOPT_OUT"] = str(SKILLOPT_OUT)
    out = {"vanilla": None, "shipped": None}
    print("    [regression] read Acr:")
    if dry:
        print("    $ " + " ".join(cmd))
        return out
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=rep_env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    for line in proc.stdout.splitlines():
        low, nums = line.lower(), _NUM.findall(line)
        if not nums:
            continue
        if "vanilla" in low and out["vanilla"] is None:
            out["vanilla"] = float(nums[-1])
        elif "ship" in low and out["shipped"] is None:
            out["shipped"] = float(nums[-1])
    return out


# ── one-click setup (install alfworld+textworld, download data, build splits) ─
def _alfworld_download_cmd(python: str) -> list[str]:
    # alfworld-download is a console script installed alongside the env's python.
    return [str(Path(python).with_name("alfworld-download"))]


def setup_plan(python: str, alfworld_data: str | None) -> list[tuple[str, list[str]]]:
    """(description, argv) steps to make ALFWorld runnable from scratch.

    Installs the alfworld + textworld stack into --python, downloads the game data
    to ALFWORLD_DATA, then builds the alfworld_sel_v18/v60 selection splits. The
    download writes to ALFWORLD_DATA (set from --alfworld-data in the run env).
    """
    pip = [python, "-m", "pip", "install"]
    ad = alfworld_data or os.environ.get("ALFWORLD_DATA") or "$ALFWORLD_DATA"
    return [
        ("pip: build toolchain (cmake/ninja/cython for fast-downward)",
         pip + ["--upgrade", "pip", "wheel", "setuptools", "cmake", "ninja", "cython"]),
        ("pip: alfworld + textworld stack",
         pip + ["alfworld", "gymnasium", "omegaconf", "pyyaml", "numpy"]),
        ("download ALFWorld game data", _alfworld_download_cmd(python)),
        ("build selection splits (alfworld_sel_v18 / _sel_v60)",
         [python, str(REPO_ROOT / "tools" / "build_alfworld_splits.py"),
          "--alfworld-data", ad, "--out-base", str(SKILLOPT_DIR / "data")]),
    ]


def _run_setup(plan: list[tuple[str, list[str]]], env: dict, dry: bool) -> int:
    for desc, cmd in plan:
        print(f"  [setup] {desc}:")
        print("    $ " + " ".join(cmd))
        if dry:
            continue
        # alfworld-download prompts to confirm the download size; feed 'y'.
        stdin = "y\ny\ny\n" if cmd[0].endswith("alfworld-download") else None
        rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, input=stdin, text=True).returncode
        if rc != 0:
            print(f"  [setup] FAILED: {desc} (rc={rc}) — fix and re-run --setup")
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="One-click SAGE launcher for ALFWorld.")
    p.add_argument("--provider", required=True, choices=sorted(PROVIDER_BASE_URL))
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", required=True, help="e.g. qwen-plus / gpt-4o / glm-4-plus")
    p.add_argument("--base-url", default=None)
    p.add_argument("--python", default=sys.executable,
                   help="interpreter of the alfworld+textworld env (required for live runs)")
    p.add_argument("--alfworld-data", default=None, help="sets ALFWORLD_DATA")
    p.add_argument("--seeds", type=int, nargs="+", default=[3],
                   help="seeds to run (default: 3 only; pass e.g. --seeds 1 2 3 4 5 for more)")
    p.add_argument("--sage-loss-weight", type=float, default=2.0)
    p.add_argument("--sage-regression-tau", type=float, default=1.0)
    p.add_argument("--setup", action="store_true",
                   help="install alfworld+textworld into --python, download data, build splits, then run")
    p.add_argument("--setup-only", action="store_true",
                   help="only do the setup (install + download + splits), then exit")
    p.add_argument("--out", default="outputs/sage_report_alfworld")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    base_url = args.base_url or PROVIDER_BASE_URL[args.provider]
    config = f"gate=sage, lambda={args.sage_loss_weight:g}, tau={args.sage_regression_tau:g}"

    print("=" * 72)
    print(f"[sage-launch-alfworld] provider={args.provider} model={args.model}")
    print(f"[sage-launch-alfworld] endpoint={base_url}  key={mask(args.api_key)}")
    print(f"[sage-launch-alfworld] python={args.python}  seeds={args.seeds}")
    print(f"[sage-launch-alfworld] {'DRY-RUN (no spend)' if args.dry_run else 'LIVE'}")
    if not args.dry_run and args.python == sys.executable:
        print("[sage-launch-alfworld] WARNING: --python is this interpreter; ALFWorld needs its "
              "own alfworld+textworld env or the runs will fail.")
    print("=" * 72)

    if not args.dry_run:
        _write_env_file(base_url, args.api_key)   # post-hoc sage_eval_versions reads REPO_ROOT/.env
        print(f"[sage-launch-alfworld] wrote {REPO_ROOT / '.env'} (key={mask(args.api_key)})")
    else:
        print(f"[sage-launch-alfworld] DRY-RUN: would write .env (key={mask(args.api_key)})")

    if args.setup or args.setup_only:
        if not args.dry_run and not args.alfworld_data:
            print("[sage-launch-alfworld] ERROR: --setup needs --alfworld-data (where to download the game data).")
            return 2
        setup_env = _base_env(base_url, args.api_key, args.alfworld_data, args.seeds[0])
        print("[sage-launch-alfworld] SETUP (install alfworld+textworld + download + build splits)")
        rc = _run_setup(setup_plan(args.python, args.alfworld_data), setup_env, args.dry_run)
        if rc != 0:
            return rc
        if args.setup_only:
            print("[sage-launch-alfworld] setup complete (--setup-only); exiting before any spend.")
            return 0

    final: dict = {s: {} for s in args.seeds}
    acr: dict = {s: {} for s in args.seeds}
    for s in args.seeds:
        print(f"\n[{LABEL}] seed {s}")
        env = _base_env(base_url, args.api_key, args.alfworld_data, s)
        strict_tag, sage_tag = f"alf_strict_s{s}", f"alf_sage_s{s}"
        print("  1) strict baseline run:")
        _run(_train_cmd(args.python, s, args.model, strict_tag, None, 0, 0), env, SKILLOPT_DIR, args.dry_run)
        print("  2) SAGE-gate run:")
        _run(_train_cmd(args.python, s, args.model, sage_tag, "sage",
                        args.sage_loss_weight, args.sage_regression_tau), env, SKILLOPT_DIR, args.dry_run)
        print("  3) final-score (post-hoc selection on the strict trajectory):")
        final[s][LABEL] = _select_scores(args.python, strict_tag, args.model, env, args.dry_run)
        print("  4) regression rate (SAGE-gate run):")
        acr[s][LABEL] = _acr_scores(args.python, sage_tag, env, args.dry_run)

    report = ("# SAGE results (ALFWorld) - final score (per seed)\n\n"
              + render_final_tables(final, args.seeds)
              + "\n# SAGE results (ALFWorld) - regression rate (per seed)\n\n"
              + render_acr_tables(acr, args.seeds, config))
    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sage_tables.md").write_text(report, encoding="utf-8")
    print("\n" + "=" * 72)
    print(report)
    print("=" * 72)
    print(f"[sage-launch-alfworld] tables written to {out_dir / 'sage_tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
