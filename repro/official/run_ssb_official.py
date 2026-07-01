#!/usr/bin/env python3
"""Driver for the OFFICIAL SkillOpt harness on SpreadsheetBench with the base model.

Why this exists
---------------
`SkillOpt/scripts/train.py` is the official entry point, but it does NOT load
`.env` (the upstream README says `source .env` first). On Windows there is no
`source`, so this driver injects the repo-root `.env` into the child process
environment, applies the the base model model/backend overrides, and invokes the
official trainer unchanged. The vendored `SkillOpt/` tree is gitignored, so this
driver + the sibling README are the only tracked, reproducible record of the run.

Usage
-----
    python repro/official/run_ssb_official.py --mode full --seed 1 --dry   # print cmd, spend nothing
    python repro/official/run_ssb_official.py --mode smoke                 # ~3 min pipeline check
    python repro/official/run_ssb_official.py --mode full --seed 1         # faithful official K=1

Modes
-----
smoke : mirror SkillOpt/outputs/ssb_smoke (4 train / 1 epoch / no slow+meta /
        mini-split / max_turns 3) — proves auth + data + executor + driver.
full  : faithful single-track SkillOpt (K=1) on the official SpreadsheetBench
        config — train 80 / gate(val) 40 / test 280, 4 epochs, slow+meta ON.
        Only the model differs from the paper (the base model vs the paper model).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE .env file (split on first '='; strip quotes/comments)."""
    if not path.is_file():
        sys.exit(f"[driver] .env not found at {path} — cannot authenticate.")
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            out[key] = val
    return out


def mask(val: str) -> str:
    if not val:
        return "(empty)"
    if len(val) <= 8:
        return "***"
    return f"{val[:4]}***{val[-2:]}"


def build_train_args(mode: str, seed: int, out_root: str, epochs: int | None = None,
                     env: str = "spreadsheetbench", target_backend: str = "openai_chat",
                     target_model: str = "base-chat", split_dir: str | None = None,
                     optimizer_backend: str = "openai_chat", optimizer_model: str = "base-chat") -> list[str]:
    common = [
        "--config", f"configs/{env}/default.yaml",
        "--optimizer_backend", optimizer_backend,
        "--target_backend", target_backend,
        "--optimizer_model", optimizer_model,
        "--target_model", target_model,
        "--reasoning_effort", "",
        "--out_root", out_root,
    ]
    if mode == "smoke":
        return common + [
            "--num_epochs", "1",
            "--train_size", "4",
            "--batch_size", "4",
            "--use_slow_update", "false",
            "--use_meta_skill", "false",
            "--max_turns", "3",
            "--workers", "4",
            "--split_dir", split_dir or f"data/{env}_split_smoke",
        ]
    # full: faithful — train_size/batch_size/max_turns/exec_timeout/workers come from
    # configs/<env>/default.yaml (SSB 80/40/30/600/24; livemath 0->35/40/1/-/64).
    args = common + [
        "--num_epochs", str(epochs if epochs else 4),
        "--seed", str(seed),
        "--use_slow_update", "true",
        "--use_meta_skill", "true",
        "--split_dir", split_dir or f"data/{env}_split",
    ]
    if env == "spreadsheetbench":
        # SSB references task xlsx under a separate data_root; livemath has none.
        args += ["--data_root", "data/spreadsheetbench_verified_400"]
    return args


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--env", choices=["spreadsheetbench", "livemathematicianbench", "searchqa", "docvqa", "officeqa"], default="spreadsheetbench",
                    help="Benchmark env: selects configs/<env>/default.yaml + data/<env>_split (+ SSB data_root).")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--key", choices=["env", "dion", "yh", "yw", "tt", "xx", "xnyu", "x2"], default="env",
                    help="Which model key to use. 'env' = AZURE_OPENAI_API_KEY as-is in .env.")
    ap.add_argument("--provider", choices=["openai", "qwen"], default="openai",
                    help="Target-model provider. 'qwen' = DashScope OpenAI-compatible vision "
                         "(qwen_chat backend, e.g. docvqa); optimizer stays the base model. Key from .env QWEN_KEY.")
    ap.add_argument("--qwen-model", type=str, default="qwen3-vl-plus",
                    help="Target model name when --provider qwen (default qwen3-vl-plus).")
    ap.add_argument("--optimizer-provider", choices=["openai", "qwen"], default="openai",
                    help="Optimizer-model provider. With --provider qwen too, 'qwen' = SELF-OPTIMIZATION "
                         "(Qwen reflects on its OWN traces). Default openai (cross-model optimizer).")
    ap.add_argument("--qwen-key-var", default="QWEN_KEY",
                    help="Which .env var holds the Qwen/DashScope key (e.g. QWEN_KEY_2 = a 2nd key for "
                         "parallel runs without TPM contention).")
    ap.add_argument("--model", default=None,
                    help="Override the openai_chat model name (default base-chat); used by the multi-model launcher for qwen/gpt/zhipu openai-compatible endpoints.")
    ap.add_argument("--tag", type=str, default="",
                    help="Override output dir name (default: ssb_official_{smoke|k1_s<seed>}).")
    ap.add_argument("--split-dir", type=str, default=None,
                    help="Override the train/val/test split dir (for custom-split / selection experiments).")
    ap.add_argument("--beam-width", type=int, default=None,
                    help="Phase 2 Beam-K: optimizer.beam_width via --cfg-options (default unset = official K=1).")
    ap.add_argument("--beam-screen", choices=["none", "hash", "behavior", "probe_topk"], default=None,
                    help="Phase 2 Beam-K: optimizer.beam_screen via --cfg-options.")
    ap.add_argument("--beam-proposal", choices=["seed", "structured", "adaptive", "train_ees", "dual_evidence", "rg"], default=None,
                    help="Beam-K proposal mode: 'structured' = role-specialized proposals (k4-structured arm); "
                         "'adaptive' = dual-proposal, candidate 1 complementary/contrastive to candidate 0; "
                         "'train_ees' = candidate 1 built by edit-level micro-eval on D_train_micro (extra-budget); "
                         "'dual_evidence' = Arm B: candidate 0 sees full evidence, candidate 1 a failure-focused slice; "
                         "'rg' = RG-SkillOpt: candidate 1 = LLM evidence triage + N-way reflection consensus, with a "
                         "per-step D_sel reliability governor deciding best-of-K vs fall back to candidate 0.")
    ap.add_argument("--beam-screen-keep", type=int, default=None,
                    help="probe_topk: keep top-N survivors by cheap train-probe score (k8-to-top4 arm uses 4).")
    ap.add_argument("--beam-probe-n", type=int, default=None,
                    help="Train-probe items for the behavior/probe_topk screen (default config=8).")
    # Phase-1 SELECTION-FIX: paired-difference acceptance gate (changes ONLY the
    # accept predicate; faithful). Default unset = strict scalar gate.
    ap.add_argument("--gate", choices=["strict", "paired", "paired_sig", "sage"], default=None,
                    help="Selection-gate accept predicate: 'paired' = accept iff per-item "
                         "paired diff>0 on the fixed D_sel; 'paired_sig' = also require a "
                         "one-sided sign-test p<alpha; 'sage' = SAGE gate regression-aware gate "
                         "(accept iff fixes - sage_loss_weight*regressions > 0 AND regression rate <= sage_regression_tau). "
                         "Default unset = strict (official).")
    ap.add_argument("--sage-alpha", type=float, default=None,
                    help="paired_sig significance level (default config=0.05).")
    ap.add_argument("--sage-loss-weight", type=float, default=None,
                    help="gate=regression: a regression costs this many fixes (>=1; default 1.0 = "
                         "vanilla net gate).")
    ap.add_argument("--sage-regression-tau", type=float, default=None,
                    help="gate=regression: hard cap on per-step regression rate regression rate in (0,1] "
                         "(default 1.0 = no cap).")
    # Train-grounded edit-level EES (extra-budget; beam_proposal=train_ees) knobs.
    ap.add_argument("--ees-micro-size", type=int, default=None,
                    help="train_ees: D_train_micro size (default config=16). Slice of TRAIN, never D_sel/D_test.")
    ap.add_argument("--ees-lambda", type=float, default=None,
                    help="train_ees: regression penalty in score=fix-lambda*reg (default config=1.0).")
    ap.add_argument("--ees-max-group-size", type=int, default=None,
                    help="train_ees: max edits per group, 1=single 2=+pairs (default config=2).")
    ap.add_argument("--ees-max-groups", type=int, default=None,
                    help="train_ees: cap on edit groups micro-evaled per step (default config=24).")
    ap.add_argument("--workers", type=int, default=None,
                    help="Override rollout concurrency (the base model allows high concurrency; default config=24 under-uses it).")
    ap.add_argument("--epochs", type=int, default=None,
                    help="Override num_epochs (full mode default 4). K1-extra sequential control uses 16 (→32 steps, matches k4none's 32 sel-evals).")
    # Arm A "Conservative Polish": curriculum batch = N hard-failures + N random
    # per step. Default unset = official random batch (faithful).
    ap.add_argument("--curriculum", choices=["off", "hard_random"], default=None,
                    help="Train-batch curriculum mode (Arm A). 'hard_random' = each step's "
                         "batch is curriculum-n-hard hard-failure tasks + curriculum-n-random random.")
    ap.add_argument("--curriculum-hard-pool", type=str, default=None,
                    help="Path to a JSON file of hard-failure task ids (list, or {\"hard_pool_ids\":[...]}).")
    ap.add_argument("--curriculum-n-hard", type=int, default=None,
                    help="Hard-failure tasks per curriculum batch (default config=20).")
    ap.add_argument("--curriculum-n-random", type=int, default=None,
                    help="Random tasks per curriculum batch (default config=20).")
    # Arm B "Dual-Evidence K2": candidate 1's failure-focused evidence slice sizes.
    ap.add_argument("--dual-evidence-n-hard", type=int, default=None,
                    help="dual_evidence: failed-task results in candidate 1's evidence slice (default config=20).")
    ap.add_argument("--dual-evidence-n-random", type=int, default=None,
                    help="dual_evidence: random results in candidate 1's evidence slice (default config=20).")
    # RG-SkillOpt (beam_proposal=rg) knobs.
    ap.add_argument("--rg-n-reflect", type=int, default=None,
                    help="rg: number of independent reflections for comp-3 consensus (default config=3).")
    ap.add_argument("--rg-min-support", type=int, default=None,
                    help="rg: min reflections that must propose an edit to keep it (default config=2).")
    # Conservative-Polish warm start (Arm A / RG / dual_evidence canaries): start from an
    # existing best skill instead of the env's initial.md (maps to env.skill_init → cfg.skill_init).
    ap.add_argument("--init-skill", type=str, default=None,
                    help="Path (relative to SkillOpt/, e.g. outputs/r1_k4none_s1c/best_skill.md) to a "
                         "best_skill.md to initialize from instead of the env initial.md.")
    ap.add_argument("--cfg-options", nargs="*", default=None, metavar="K=V",
                    help="Extra structured config overrides appended after the built ones, e.g. "
                         "optimizer.learning_rate=2 optimizer.min_learning_rate=1 optimizer.lr_scheduler=constant.")
    ap.add_argument("--dry", action="store_true", help="Print the resolved command and exit; spend nothing.")
    args = ap.parse_args()

    if not SKILLOPT_DIR.is_dir():
        sys.exit(f"[driver] SkillOpt/ not found at {SKILLOPT_DIR}")

    env_vars = load_env_file(ENV_FILE)

    # Choose the active key.
    if args.key != "env":
        kname = f"MODEL_KEY_{args.key.upper()}"
        if kname not in env_vars:
            sys.exit(f"[driver] {kname} not in .env (have: {[k for k in env_vars if k.startswith('MODEL_KEY_')]})")
        env_vars["AZURE_OPENAI_API_KEY"] = env_vars[kname]

    tag = args.tag or ("ssb_official_smoke" if args.mode == "smoke" else f"ssb_official_k1_s{args.seed}")
    out_root = f"outputs/{tag}"
    if args.provider == "qwen":
        tgt_backend, tgt_model = "qwen_chat", args.qwen_model
    else:
        tgt_backend, tgt_model = "openai_chat", (args.model or "base-chat")
    if args.optimizer_provider == "qwen":
        opt_backend, opt_model = "qwen_chat", args.qwen_model
    else:
        opt_backend, opt_model = "openai_chat", (args.model or "base-chat")
    split_dir = args.split_dir or ("data/docvqa/splits" if args.env == "docvqa" else None)
    train_args = build_train_args(args.mode, args.seed, out_root, args.epochs, env=args.env,
                                  target_backend=tgt_backend, target_model=tgt_model, split_dir=split_dir,
                                  optimizer_backend=opt_backend, optimizer_model=opt_model)
    cfg_opts = []
    if args.beam_width is not None:
        cfg_opts.append(f"optimizer.beam_width={args.beam_width}")
    if args.beam_screen is not None:
        cfg_opts.append(f"optimizer.beam_screen={args.beam_screen}")
    if args.beam_proposal is not None:
        cfg_opts.append(f"optimizer.beam_proposal={args.beam_proposal}")
    if args.beam_screen_keep is not None:
        cfg_opts.append(f"optimizer.beam_screen_keep={args.beam_screen_keep}")
    if args.beam_probe_n is not None:
        cfg_opts.append(f"optimizer.beam_probe_n={args.beam_probe_n}")
    if args.gate is not None:
        cfg_opts.append(f"evaluation.gate_select={args.gate}")
    if args.sage_alpha is not None:
        cfg_opts.append(f"evaluation.sage_alpha={args.sage_alpha}")
    if args.sage_loss_weight is not None:
        cfg_opts.append(f"evaluation.sage_loss_weight={args.sage_loss_weight}")
    if args.sage_regression_tau is not None:
        cfg_opts.append(f"evaluation.sage_regression_tau={args.sage_regression_tau}")
    if args.ees_micro_size is not None:
        cfg_opts.append(f"optimizer.ees_micro_size={args.ees_micro_size}")
    if args.ees_lambda is not None:
        cfg_opts.append(f"optimizer.ees_lambda={args.ees_lambda}")
    if args.ees_max_group_size is not None:
        cfg_opts.append(f"optimizer.ees_max_group_size={args.ees_max_group_size}")
    if args.ees_max_groups is not None:
        cfg_opts.append(f"optimizer.ees_max_groups={args.ees_max_groups}")
    if args.curriculum is not None:
        cfg_opts.append(f"train.curriculum_mode={args.curriculum}")
    if args.curriculum_hard_pool is not None:
        cfg_opts.append(f"train.curriculum_hard_pool={args.curriculum_hard_pool}")
    if args.curriculum_n_hard is not None:
        cfg_opts.append(f"train.curriculum_n_hard={args.curriculum_n_hard}")
    if args.curriculum_n_random is not None:
        cfg_opts.append(f"train.curriculum_n_random={args.curriculum_n_random}")
    if args.dual_evidence_n_hard is not None:
        cfg_opts.append(f"optimizer.dual_evidence_n_hard={args.dual_evidence_n_hard}")
    if args.dual_evidence_n_random is not None:
        cfg_opts.append(f"optimizer.dual_evidence_n_random={args.dual_evidence_n_random}")
    if args.rg_n_reflect is not None:
        cfg_opts.append(f"optimizer.rg_n_reflect={args.rg_n_reflect}")
    if args.rg_min_support is not None:
        cfg_opts.append(f"optimizer.rg_min_support={args.rg_min_support}")
    if args.init_skill is not None:
        cfg_opts.append(f"env.skill_init={args.init_skill}")
    if args.cfg_options:
        cfg_opts.extend(args.cfg_options)
    if cfg_opts:
        train_args += ["--cfg-options", *cfg_opts]
    if args.workers is not None:
        train_args += ["--workers", str(args.workers)]   # last --workers wins in train.py

    # Child env: inherit current + overlay .env (.env is authoritative for creds).
    child_env = os.environ.copy()
    child_env.update(env_vars)
    child_env["PYTHONIOENCODING"] = "utf-8"  # train.py prints unicode (✓) to the pipe
    # Beam-K (beam_width>1) reuses sage.descriptor / sage.budget for the behavior screen; train.py
    # runs with cwd=SkillOpt/, so put the repo root on PYTHONPATH to make `import sage` resolve.
    child_env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + child_env.get("PYTHONPATH", "")
    # Match the qd harness decoding contract (scripts/run_experiment.py:329-339) so the
    # official-vs-qd comparison isolates SEARCH SCHEDULE, not temperature: frozen target
    # (temp=0 + seed → reproducible eval) + diverse optimizer (temp=0.8 → varied
    # proposals; required for best-of-K to yield distinct candidates). The vendored
    # azure_openai.py reads these (role-aware decoding, "QD red line P2", :429-439).
    child_env.setdefault("TARGET_TEMPERATURE", "0")
    child_env.setdefault("TARGET_SEED", "42")
    child_env.setdefault("OPTIMIZER_TEMPERATURE", "0.8")
    child_env["OPTIMIZER_SEED"] = str(args.seed)
    # --provider qwen: target = DashScope Qwen-VL (vision) for docvqa; optimizer stays
    # the base model (openai_chat). qwen_backend reads TARGET_QWEN_CHAT_* from env at import.
    if args.provider == "qwen":
        qkey = env_vars.get(args.qwen_key_var) or os.environ.get(args.qwen_key_var, "")
        if not qkey:
            sys.exit(f"[driver] --provider qwen needs {args.qwen_key_var} in .env (DashScope key).")
        child_env["TARGET_BACKEND"] = "qwen_chat"
        child_env["TARGET_QWEN_CHAT_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        child_env["TARGET_QWEN_CHAT_API_KEY"] = qkey
        child_env["TARGET_QWEN_CHAT_TEMPERATURE"] = "0"
    # --optimizer-provider qwen: SELF-OPTIMIZATION — the optimizer (reflection/proposal)
    # also runs on Qwen, reading OPTIMIZER_QWEN_CHAT_* (qwen_backend is role-aware).
    if args.optimizer_provider == "qwen":
        qkey_opt = env_vars.get(args.qwen_key_var) or os.environ.get(args.qwen_key_var, "")
        if not qkey_opt:
            sys.exit(f"[driver] --optimizer-provider qwen needs {args.qwen_key_var} in .env (DashScope key).")
        child_env["OPTIMIZER_QWEN_CHAT_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        child_env["OPTIMIZER_QWEN_CHAT_API_KEY"] = qkey_opt
        child_env["OPTIMIZER_QWEN_CHAT_TEMPERATURE"] = "0.8"

    cmd = [sys.executable, "scripts/train.py", *train_args]

    print("=" * 72)
    print(f"[driver] mode={args.mode}  seed={args.seed}  key={args.key}  tag={tag}")
    print(f"[driver] cwd={SKILLOPT_DIR}")
    print(f"[driver] AZURE_OPENAI_ENDPOINT = {mask(child_env.get('AZURE_OPENAI_ENDPOINT',''))}")
    print(f"[driver] AZURE_OPENAI_API_KEY  = {mask(child_env.get('AZURE_OPENAI_API_KEY',''))}")
    if args.provider == "qwen":
        print(f"[driver] models = optimizer base-chat (openai_chat) | target {args.qwen_model} (qwen_chat/DashScope)")
    else:
        print(f"[driver] models = base-chat (optimizer+target), backend = openai_chat")
    print(f"[driver] out_root = SkillOpt/{out_root}")
    print("[driver] command:")
    print("  python " + " ".join(repr(a) if a == "" else a for a in cmd[1:]))
    print("=" * 72)

    if args.dry:
        print("[driver] --dry: not executing.")
        return 0

    out_dir = SKILLOPT_DIR / out_root
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "driver.log"

    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd, cwd=str(SKILLOPT_DIR), env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
        rc = proc.wait()

    print(f"\n[driver] train.py exited rc={rc}. Log: SkillOpt/{out_root}/driver.log")
    print(f"[driver] Summary: SkillOpt/{out_root}/summary.json (baseline_test_hard, test_hard)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
