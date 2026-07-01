#!/usr/bin/env python3
"""One-click SAGE launcher.

Run the SAGE pipeline on ONE chosen LLM across the benchmarks and emit the result
tables. By default it runs seed 3 only (pass --seeds 1 2 3 4 5 for the full sweep).
Intended for evaluating different large models (Qwen / GPT / Zhipu, all via their
OpenAI-compatible endpoints) on this project.

Per (benchmark, seed) it runs two training passes through the vendored SkillOpt
harness (repro/official/run_ssb_official.py):

  * a strict (baseline) run  -> its shipped test score = ``greedy``; its whole
    trajectory feeds a post-hoc ship-time selection (sage/select.py) producing
    ``组件1`` (mean rule) and ``组件2 inference-aware`` (lower-bound rule);
  * a SAGE-gate run (--gate sage) -> its within-run regression accounting gives
    ``朴素(vanilla)Acr`` vs ``drift ship 后 Acr``.

Two table groups are printed / written (one table per seed):

  Group A (final score):     | benchmark | greedy | 组件1 | 组件2 inference-aware |
  Group B (regression rate): | benchmark | 朴素(vanilla)Acr | drift ship 后 Acr | 组件/配置 |

Numbers are clean (2 decimals, FLOOR — not rounded: 42.688 -> 42.68) with no
"(4/5, ns)" / "(never-lose 5/5)" annotations.

Quick start (nothing is spent with --dry-run):

    python scripts/sage_launch.py --provider qwen  --model qwen-plus   --api-key $KEY --dry-run
    python scripts/sage_launch.py --provider openai --model gpt-4o     --api-key $KEY
    python scripts/sage_launch.py --provider zhipu --model glm-4-plus --api-key $KEY

Full runs need the benchmark data materialized (see docs/reviewer_guide.md) and
real API credit. ALFWorld uses a separate Python env (alfworld + textworld); pass
its interpreter with --alfworld-python to include it, otherwise it is skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER = REPO_ROOT / "repro" / "official" / "run_ssb_official.py"
SKILLOPT_OUT = REPO_ROOT / "SkillOpt" / "outputs"

# provider -> default OpenAI-compatible base URL (override with --base-url).
PROVIDER_BASE_URL = {
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openai": "https://api.openai.com/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
}

# (report label, run_ssb_official --env). ALFWorld is not a driver --env: it runs
# through the separate SkillOpt trainer + alfworld env, handled specially.
BENCHMARKS = [
    ("SpreadsheetBench", "spreadsheetbench"),
    ("LiveMath", "livemathematicianbench"),
    ("SearchQA", "searchqa"),
    ("OfficeQA", "officeqa"),
    ("ALFWorld", "alfworld"),
]

# selection rules -> report column. 组件1 = plain best-mean; 组件2 = lower-bound.
RULE_C1 = "mean"
RULE_C2 = "lower_bound"

# one-click data prep: env_name -> materialize tool (ALFWorld is NOT here — it needs a
# separate alfworld+textworld env; use scripts/sage_launch_alfworld.py --setup for it).
MATERIALIZE = {
    "spreadsheetbench": "materialize_spreadsheetbench.py",
    "livemathematicianbench": "materialize_livemathematicianbench.py",
    "searchqa": "materialize_searchqa.py",
    "officeqa": "materialize_officeqa.py",
}
# uniform selection-split geometry (test+train fixed, val nested 18 ⊂ 60), matching the
# post-hoc dirs data/<env>_sel_v18 / _sel_v60 that _select_scores consumes.
SEL_TEST_SIZE, SEL_TRAIN_SIZE, SEL_VAL_SIZES = "82", "35", ["18", "60"]


# ── clean-number formatting (2 decimals, FLOOR not round) ─────────────────────
def floor2(value: float) -> float:
    """Truncate to two decimals (floor), e.g. 42.688 -> 42.68, 0.286 -> 0.28."""
    return math.floor(float(value) * 100.0) / 100.0


def pct2(acc: float | None) -> str:
    """Accuracy fraction (0..1) -> percent, 2-dec floor. None -> '-'."""
    if acc is None:
        return "-"
    return f"{floor2(float(acc) * 100.0):.2f}"


def rate2(x: float | None) -> str:
    """Regression-rate fraction (0..1) -> 2-dec floor. None -> '-'."""
    if x is None:
        return "-"
    return f"{floor2(x):.2f}"


def mask(secret: str) -> str:
    if not secret:
        return ""
    return (secret[:3] + "***") if len(secret) > 6 else "***"


# ── table rendering (the report contract; unit-tested) ────────────────────────
def render_final_tables(final: dict, seeds: list[int]) -> str:
    """final[seed][label] = {'greedy':acc,'c1':acc,'c2':acc}; one table per seed."""
    lines: list[str] = []
    for s in seeds:
        lines.append(f"### Seed {s}")
        lines.append("| benchmark | greedy | 组件1 | 组件2 inference-aware |")
        lines.append("| --- | --- | --- | --- |")
        for label, _ in BENCHMARKS:
            row = final.get(s, {}).get(label)
            if row is None:
                continue
            lines.append(
                f"| {label} | {pct2(row.get('greedy'))} | "
                f"{pct2(row.get('c1'))} | {pct2(row.get('c2'))} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_acr_tables(acr: dict, seeds: list[int], config: str) -> str:
    """acr[seed][label] = {'vanilla':r,'shipped':r}; one table per seed."""
    lines: list[str] = []
    for s in seeds:
        lines.append(f"### Seed {s}")
        lines.append("| benchmark | 朴素(vanilla)Acr | drift ship 后 Acr | 组件/配置 |")
        lines.append("| --- | --- | --- | --- |")
        for label, _ in BENCHMARKS:
            row = acr.get(s, {}).get(label)
            if row is None:
                continue
            lines.append(
                f"| {label} | {rate2(row.get('vanilla'))} | "
                f"{rate2(row.get('shipped'))} | {config} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ── one-click data setup (materialize from HF + build selection splits) ───────
def _materialize_cmd(env_name: str) -> list[str]:
    return [sys.executable, str(REPO_ROOT / "tools" / MATERIALIZE[env_name])]


def _splits_cmd(env_name: str) -> list[str]:
    return [sys.executable, str(REPO_ROOT / "tools" / "make_experiment_splits.py"),
            "--env", env_name, "--test-size", SEL_TEST_SIZE, "--train-size", SEL_TRAIN_SIZE,
            "--val-sizes", *SEL_VAL_SIZES, "--seed", "7", "--out-prefix", f"{env_name}_sel"]


def setup_plan(benchmarks: list[str]) -> list[tuple[str, list[str]]]:
    """(description, argv) steps to prepare data for the non-ALFWorld benchmarks.

    For each benchmark: materialize the split from HuggingFace (OfficeQA is gated —
    needs HF_TOKEN in the environment) then carve the nested sel_v18/v60 selection
    splits the post-hoc step reads. ALFWorld is skipped (own env / launcher).
    """
    plan: list[tuple[str, list[str]]] = []
    for env_name in benchmarks:
        if env_name not in MATERIALIZE:
            continue  # alfworld -> sage_launch_alfworld.py --setup
        plan.append((f"materialize {env_name}", _materialize_cmd(env_name)))
        plan.append((f"selection splits {env_name}", _splits_cmd(env_name)))
    return plan


def _run_setup(plan: list[tuple[str, list[str]]], env: dict, dry: bool) -> int:
    for desc, cmd in plan:
        print(f"  [setup] {desc}:")
        print("    $ " + " ".join(cmd))
        if dry:
            continue
        rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
        if rc != 0:
            print(f"  [setup] FAILED: {desc} (rc={rc}) — fix and re-run --setup")
            return rc
    return 0


# ── orchestration ─────────────────────────────────────────────────────────────
def _write_env_file(base_url: str, api_key: str, hf_token: str = "") -> None:
    """Write REPO_ROOT/.env from the launcher inputs.

    The vendored driver (repro/official/run_ssb_official.py) and tools/sage_eval_versions.py
    authenticate by reading REPO_ROOT/.env — the same mechanism the local runs sourced. Writing it
    here lets the pipeline authenticate from a single --api-key without a hand-made .env. .env is
    gitignored, so the key never enters version control.
    """
    lines = [f"AZURE_OPENAI_ENDPOINT={base_url}", f"AZURE_OPENAI_API_KEY={api_key}"]
    if hf_token:
        lines.append(f"HF_TOKEN={hf_token}")
    (REPO_ROOT / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _child_env(base_url: str, api_key: str) -> dict:
    env = os.environ.copy()
    env["AZURE_OPENAI_ENDPOINT"] = base_url
    env["AZURE_OPENAI_API_KEY"] = api_key
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _driver_cmd(env_name: str, seed: int, model: str, tag: str,
                gate: str | None, lam: float, tau: float) -> list[str]:
    cmd = [sys.executable, str(DRIVER), "--mode", "full", "--env", env_name,
           "--seed", str(seed), "--key", "env", "--model", model, "--tag", tag]
    if env_name in ("spreadsheetbench", "searchqa", "officeqa"):
        cmd += ["--cfg-options", "train.train_size=0"]  # configs hardcode a size
    if gate == "sage":
        cmd += ["--gate", "sage", "--sage-loss-weight", str(lam),
                "--sage-regression-tau", str(tau)]
    return cmd


def _run(cmd: list[str], env: dict, dry: bool) -> int:
    print("    $ " + " ".join(cmd))
    if dry:
        return 0
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode


def _read_test_hard(tag: str) -> float | None:
    """greedy = the shipped best_skill test accuracy from the run summary."""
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


_NUM = re.compile(r"(-?\d+\.\d+)")


def _parse_select_report(stdout: str, greedy: float | None) -> dict:
    """Extract greedy / 组件1(mean) / 组件2(lower_bound) TEST accuracy from sage_select_report stdout.

    The pooled per-rule summary lines are `  <rule>  acc=<f> d_pool=.. d_seedmean=.. ... sign_p=..`;
    take the acc= value on the line that STARTS with the rule label. greedy comes from summary.json
    when available, else from the `=== POOLED ... greedy acc=` header. We must NOT use nums[-1] or bare
    substring matching: those lines end in sign_p / seed counts, "lower_bound" pooled lines also contain
    the substring "mean" (in d_seedmean), and the per-seed `[ship] ...` line carries all three labels at once.
    """
    out = {"greedy": greedy, "c1": None, "c2": None}
    for raw in stdout.splitlines():
        s = raw.strip()
        m = re.match(r"(mean|lower_bound)\s+acc=(-?\d+\.\d+)", s)
        if m:
            label, val = m.group(1), float(m.group(2))
            if label == RULE_C1 and out["c1"] is None:
                out["c1"] = val
            elif label == RULE_C2 and out["c2"] is None:
                out["c2"] = val
            continue
        if out["greedy"] is None:
            gm = re.search(r"greedy acc=(-?\d+\.\d+)", s)
            if gm:
                out["greedy"] = float(gm.group(1))
    return out


def _select_scores(strict_tag: str, env_name: str, model: str,
                   child_env: dict, dry: bool) -> dict:
    """Post-hoc selection over the strict run's trajectory: 组件1 (mean) / 组件2 (lower_bound).

    Runs sage_eval_versions (re-score trajectory on val+test) then reads the
    per-rule shipped TEST via sage_select_report. Parsing targets those tools'
    stdout; if a value is absent it is left None and the table shows '-'.
    """
    eval_cmd = [sys.executable, str(REPO_ROOT / "tools" / "sage_eval_versions.py"),
                "--tag", strict_tag, "--env", env_name, "--key", "env",
                "--target-model", model,
                "--val-split-dir", f"data/{env_name}_sel_v60", "--val-split", "valid_seen",
                "--test-split-dir", f"data/{env_name}_sel_v18", "--test-split", "valid_unseen"]
    print("    [post-hoc] re-score trajectory on val60 + test:")
    _run(eval_cmd, child_env, dry)
    report_cmd = [sys.executable, str(REPO_ROOT / "tools" / "sage_select_report.py"),
                  "--tags", strict_tag, "--rules", f"{RULE_C1},{RULE_C2}"]
    rep_env = child_env.copy()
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


def _acr_scores(sage_tag: str, child_env: dict, dry: bool) -> dict:
    """vanilla vs shipped regression rate from the SAGE-gate run."""
    cmd = [sys.executable, str(REPO_ROOT / "tools" / "sage_regression_rate.py"),
           "--tags", sage_tag]
    env = child_env.copy()
    env["SKILLOPT_OUT"] = str(SKILLOPT_OUT)
    out = {"vanilla": None, "shipped": None}
    print("    [regression] read Acr:")
    if dry:
        print("    $ " + " ".join(cmd))
        return out
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    for line in proc.stdout.splitlines():
        low = line.lower()
        nums = _NUM.findall(line)
        if not nums:
            continue
        if "vanilla" in low and out["vanilla"] is None:
            out["vanilla"] = float(nums[-1])
        elif "ship" in low and out["shipped"] is None:
            out["shipped"] = float(nums[-1])
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="One-click SAGE launcher (multi-model).")
    p.add_argument("--provider", required=True, choices=sorted(PROVIDER_BASE_URL))
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", required=True, help="e.g. qwen-plus / gpt-4o / glm-4-plus")
    p.add_argument("--base-url", default=None, help="override the provider default")
    p.add_argument("--seeds", type=int, nargs="+", default=[3],
                   help="seeds to run (default: 3 only; pass e.g. --seeds 1 2 3 4 5 for more)")
    p.add_argument("--benchmarks", nargs="+", default=[e for _, e in BENCHMARKS],
                   help="driver --env names (default: all five)")
    p.add_argument("--sage-loss-weight", type=float, default=2.0)
    p.add_argument("--sage-regression-tau", type=float, default=1.0)
    p.add_argument("--alfworld-python", default=None,
                   help="interpreter of the separate alfworld env; omit to skip ALFWorld")
    p.add_argument("--setup", action="store_true",
                   help="materialize benchmark data + build selection splits, then run")
    p.add_argument("--setup-only", action="store_true",
                   help="only do the data setup (materialize + splits), then exit")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""),
                   help="HuggingFace token for gated data (OfficeQA); or env HF_TOKEN")
    p.add_argument("--out", default="outputs/sage_report", help="dir for the result tables")
    p.add_argument("--dry-run", action="store_true", help="print the plan; spend nothing")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    base_url = args.base_url or PROVIDER_BASE_URL[args.provider]
    child_env = _child_env(base_url, args.api_key)
    label_of = {e: lbl for lbl, e in BENCHMARKS}
    config = f"gate=sage, lambda={args.sage_loss_weight:g}, tau={args.sage_regression_tau:g}"

    print("=" * 72)
    print(f"[sage-launch] provider={args.provider} model={args.model}")
    print(f"[sage-launch] endpoint={base_url}  key={mask(args.api_key)}")
    print(f"[sage-launch] seeds={args.seeds}  benchmarks={args.benchmarks}")
    print(f"[sage-launch] {'DRY-RUN (no spend)' if args.dry_run else 'LIVE'}")
    print("=" * 72)

    if not args.dry_run:
        _write_env_file(base_url, args.api_key, args.hf_token)
        print(f"[sage-launch] wrote {REPO_ROOT / '.env'} (key={mask(args.api_key)})")
    else:
        print(f"[sage-launch] DRY-RUN: would write .env (key={mask(args.api_key)})")

    if args.setup or args.setup_only:
        setup_env = child_env.copy()
        if args.hf_token:
            setup_env["HF_TOKEN"] = args.hf_token          # gated OfficeQA data; via env, never argv
        print(f"[sage-launch] SETUP (materialize + splits)  HF_TOKEN={mask(args.hf_token)}")
        rc = _run_setup(setup_plan(args.benchmarks), setup_env, args.dry_run)
        if rc != 0:
            return rc
        if args.setup_only:
            print("[sage-launch] setup complete (--setup-only); exiting before any spend.")
            return 0

    final: dict = {s: {} for s in args.seeds}
    acr: dict = {s: {} for s in args.seeds}

    for env_name in args.benchmarks:
        label = label_of.get(env_name, env_name)
        if env_name == "alfworld" and not args.alfworld_python:
            print(f"[{label}] SKIP (needs --alfworld-python: separate alfworld+textworld env)")
            continue
        for s in args.seeds:
            print(f"\n[{label}] seed {s}")
            strict_tag = f"{env_name}_strict_s{s}"
            sage_tag = f"{env_name}_sage_s{s}"
            if env_name == "alfworld":
                print("    (ALFWorld runs via the separate SkillOpt trainer + alfworld env;")
                print("     use SkillOpt/scripts/train.py --config configs/alfworld/default.yaml)")
                continue
            print("  1) strict baseline run:")
            _run(_driver_cmd(env_name, s, args.model, strict_tag, None, 0, 0), child_env, args.dry_run)
            print("  2) SAGE-gate run:")
            _run(_driver_cmd(env_name, s, args.model, sage_tag, "sage",
                             args.sage_loss_weight, args.sage_regression_tau), child_env, args.dry_run)
            print("  3) final-score (post-hoc selection on the strict trajectory):")
            final[s][label] = _select_scores(strict_tag, env_name, args.model, child_env, args.dry_run)
            print("  4) regression rate (SAGE-gate run):")
            acr[s][label] = _acr_scores(sage_tag, child_env, args.dry_run)

    table_a = render_final_tables(final, args.seeds)
    table_b = render_acr_tables(acr, args.seeds, config)
    report = ("# SAGE results - final score (per seed)\n\n" + table_a +
              "\n# SAGE results - regression rate (per seed)\n\n" + table_b)

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sage_tables.md").write_text(report, encoding="utf-8")
    print("\n" + "=" * 72)
    print(report)
    print("=" * 72)
    print(f"[sage-launch] tables written to {out_dir / 'sage_tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
