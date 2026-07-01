#!/usr/bin/env python3
"""SAGE selection — post-hoc explore-then-select (post-hoc best-variant selection).

Greedy SkillOpt selects step-by-step on a tiny noisy val (D_sel), irreversibly, and
ships the running incumbent (best_skill). C DECOUPLES exploration from selection: keep
the WHOLE explored trajectory (skills/skill_v*.md, including the steps the greedy gate
threw away), then pick the single best skill by a HIGH-POWER held-out val (bigger than
the gate's D_sel, disjoint from test) — best-variant selection — and report its TEST.
Anti-oracle: selection touches only the val, NEVER the test.

For one run it evals every trajectory skill on a VAL split and a TEST split via
scripts/eval_only.py (base-model or qwen target) and reports three TEST numbers:
  greedy_shipped : best_skill.md on TEST  (what SkillOpt ships via the greedy gate)
  oracle         : mean-over-trajectory TEST (the ceiling; selecting on test = oracle)
  C_val_selected : mean-over-trajectory VAL -> its TEST (realizable; held-out-only)
C_val_selected > greedy_shipped  =>  post-hoc high-power selection beats the greedy gate.

Complements tools/analyze_selection_generalization.py (which does an OFFLINE split-half
winner's-curse / Copeland-robust analysis over cached per-item rollouts): this tool is the
ONLINE producer that re-evals the trajectory on a held-out val/test the run never scored.

Usage (repo root):
  python tools/posthoc_select.py --tag lm_selA_v18_s1 \
    --env livemathematicianbench --key x2 \
    --val-split-dir data/lm_sel_v60 --val-split valid_seen \
    --test-split-dir data/lm_sel_v18 --test-split valid_unseen
Cross-model: add --target-backend qwen_chat --target-model qwen3-vl-plus --qwen-key-var QWEN_KEY

val18-vs-val60 ablation (eval-power axis): run TWICE with a DISTINCT --val-suffix per
selection set so the caches never collide (a silent collision would fake a null result):
  ... --val-split-dir data/lm_sel_v60 --val-suffix val60   # high-power selection
  ... --val-split-dir data/lm_sel_v18 --val-suffix val18   # the gate's tiny D_sel
Then post-hoc_ship.py --val-suffix {val60,val18} reads each side. Default suffix 'val'
keeps pre-existing caches valid (reuse them as the val60 side via --val-suffix val).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"
_HARD = re.compile(r"hard=([0-9.]+)")


def load_env(path: Path) -> dict:
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def val_out_tag(tag: str, name: str, val_suffix: str = "val") -> str:
    """Cache out-tag for a trajectory skill's VAL eval.

    ``val_suffix`` encodes WHICH val split produced the score (e.g. ``val18`` /
    ``val60``) so the val18 and val60 evals of the same skill never share a cache
    dir. Default ``val`` preserves pre-existing ``posthoc_<tag>_<skill>_val`` caches.
    """
    return f"posthoc_{tag}_{name}_{val_suffix}"


def split_meta_mismatch(existing: dict | None, want_split: str, want_split_dir: str) -> bool:
    """True iff a cache's recorded ``(split, split_dir)`` differs from the request.

    Guards the val18/val60 cache-collision footgun: a cached hard score is only
    valid for the exact split it was computed on. Missing/empty meta (a pre-guard
    cache) makes no claim and returns ``False`` (back-compat).
    """
    if not existing:
        return False
    return (str(existing.get("split", "")) != str(want_split)
            or str(existing.get("split_dir", "")) != str(want_split_dir))


def eval_skill(skill_rel, split, split_dir, env_name, cenv, tgt_backend, tgt_model,
               key, endpoint, is_qwen, out_tag) -> float | None:
    # Zero-cost reuse: if this exact eval already ran, read its stored hard score.
    # Makes posthoc idempotent/resumable and the C+inc recompute FREE (no re-eval).
    out_dir = SKILLOPT_DIR / "outputs" / out_tag
    summ = out_dir / "eval_summary.json"
    meta = out_dir / "_posthoc_split.json"
    if summ.is_file():
        # Footgun backstop: a cached hard score is ONLY valid for the (split,
        # split_dir) it was computed on. The out_tag suffix keeps val18/val60 dirs
        # distinct, but this sidecar is the hard guard — reusing a val60 cache for a
        # val18 request would otherwise SILENTLY return the val60 score (a fake null).
        if meta.is_file():
            try:
                m_meta = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                m_meta = {}
            if split_meta_mismatch(m_meta, split, split_dir):
                raise RuntimeError(
                    f"[C] cache '{out_tag}' was computed on split="
                    f"{m_meta.get('split')!r}@{m_meta.get('split_dir')!r} but you "
                    f"requested {split!r}@{split_dir!r} — refusing stale cross-split "
                    f"reuse. Pass a distinct --val-suffix (e.g. val18/val60)."
                )
        try:
            return float(json.loads(summ.read_text(encoding="utf-8"))["hard"])
        except Exception:  # corrupt/partial -> fall through to a fresh eval
            pass
    cmd = [
        sys.executable, "scripts/eval_only.py",
        "--config", f"configs/{env_name}/default.yaml",
        "--skill", str(skill_rel),
        "--split", split,
        "--split_dir", split_dir,
        "--out_root", f"outputs/{out_tag}",
        "--target_backend", tgt_backend, "--target_model", tgt_model,
        "--optimizer_backend", "openai_chat", "--optimizer_model", "base-chat",
        "--azure_openai_api_key", key,
        "--azure_openai_endpoint", endpoint,
        "--azure_openai_auth_mode", "openai_compatible",
        "--optimizer_azure_openai_auth_mode", "openai_compatible",
        "--reasoning_effort", "",
    ]
    if not is_qwen:
        cmd += ["--target_azure_openai_auth_mode", "openai_compatible"]
    r = subprocess.run(cmd, cwd=str(SKILLOPT_DIR), env=cenv, capture_output=True, text=True)
    m = _HARD.findall(r.stdout)
    if not m:
        print(f"[C]   ! eval FAIL ({out_tag}) rc={r.returncode} {r.stderr[-160:]}", flush=True)
        return None
    # Record which split this cache dir was computed on so a later cross-split reuse
    # (the val18/val60 footgun) raises instead of silently returning a stale score.
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"split": split, "split_dir": split_dir}),
                        encoding="utf-8")
    except Exception:
        pass
    return float(m[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="greedy run whose trajectory we select over")
    ap.add_argument("--env", default="livemathematicianbench")
    ap.add_argument("--key", default="x2")
    ap.add_argument("--val-split-dir", required=True, help="held-out val split dir (high-power, disjoint from test)")
    ap.add_argument("--val-split", default="valid_seen")
    ap.add_argument("--val-suffix", default="val",
                    help="cache-tag suffix encoding WHICH val split (e.g. val18/val60). "
                         "Default 'val' for back-compat. Use a DISTINCT value per val "
                         "split so the val18/val60 evals never share a cache dir.")
    ap.add_argument("--test-split-dir", required=True)
    ap.add_argument("--test-split", default="valid_unseen")
    ap.add_argument("--target-backend", default="openai_chat")
    ap.add_argument("--target-model", default="base-chat")
    ap.add_argument("--qwen-key-var", default="QWEN_KEY")
    args = ap.parse_args()

    env = load_env(ENV_FILE)
    key = env.get(f"MODEL_KEY_{args.key.upper()}") or env.get("AZURE_OPENAI_API_KEY", "")
    endpoint = env.get("AZURE_OPENAI_ENDPOINT", "https://api.openai.com/v1")
    cenv = dict(os.environ)
    cenv["AZURE_OPENAI_API_KEY"] = key
    cenv["AZURE_OPENAI_ENDPOINT"] = endpoint
    cenv["TARGET_TEMPERATURE"] = "0"
    is_qwen = args.target_backend == "qwen_chat"
    if is_qwen:
        qkey = env.get(args.qwen_key_var, "")
        if not qkey:
            sys.exit(f"[C] qwen_chat target needs {args.qwen_key_var} in .env (DashScope key)")
        cenv["TARGET_BACKEND"] = "qwen_chat"
        cenv["TARGET_QWEN_CHAT_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        cenv["TARGET_QWEN_CHAT_API_KEY"] = qkey
        cenv["TARGET_QWEN_CHAT_TEMPERATURE"] = "0"

    run = SKILLOPT_DIR / "outputs" / args.tag
    traj = sorted((run / "skills").glob("skill_v*.md"))  # full explored trajectory (incl. seed v0000)
    best = run / "best_skill.md"
    if not traj:
        sys.exit(f"[C] no skill_v*.md under {run}/skills")
    to_eval = traj + ([best] if best.is_file() else [])

    print(f"[C] tag={args.tag} env={args.env} target={args.target_model} key={args.key}", flush=True)
    print(f"[C] val={args.val_split}@{args.val_split_dir}  test={args.test_split}@{args.test_split_dir}", flush=True)
    val: dict[str, float | None] = {}
    test: dict[str, float | None] = {}
    for sk in to_eval:
        name = sk.stem
        rel = sk.relative_to(SKILLOPT_DIR)
        v = eval_skill(rel, args.val_split, args.val_split_dir, args.env, cenv,
                       args.target_backend, args.target_model, key, endpoint, is_qwen,
                       val_out_tag(args.tag, name, args.val_suffix))
        t = eval_skill(rel, args.test_split, args.test_split_dir, args.env, cenv,
                       args.target_backend, args.target_model, key, endpoint, is_qwen,
                       f"posthoc_{args.tag}_{name}_test")
        val[name], test[name] = v, t
        print(f"[C]   {name:14s} val={'NA' if v is None else f'{v:.4f}'}  test={'NA' if t is None else f'{t:.4f}'}", flush=True)

    # C selects over the optimizer's EDITS (skill_v0001..vN); greedy ships best_skill.
    # Exclude the hand-written seed skill_v0000 — shipping it would not show the gate "lost"
    # an optimizer-found skill (kept consistent with diag_eval_candidates.py's candidate set).
    cand = {s.stem: (val[s.stem], test[s.stem]) for s in traj
            if s.stem != "skill_v0000"
            and val.get(s.stem) is not None and test.get(s.stem) is not None}
    shipped = test.get("best_skill")
    print("=== SAGE selection result ===", flush=True)
    if shipped is not None:
        print(f"[C] greedy_shipped(best_skill)  test={shipped:.4f}")
    if not cand:
        print("[C] no scored trajectory skills — cannot select")
        return 0
    oracle_skill = max(cand, key=lambda k: cand[k][1])  # mean TEST (oracle ceiling)
    c_skill = max(cand, key=lambda k: cand[k][0])        # mean VAL  (held-out-only realizable)
    print(f"[C] oracle (mean-test)        {oracle_skill}: test={cand[oracle_skill][1]:.4f}")
    print(f"[C] C (mean-val -> its test)  {c_skill}: val={cand[c_skill][0]:.4f} test={cand[c_skill][1]:.4f}")
    if shipped is not None:
        d_c = cand[c_skill][1] - shipped
        d_o = cand[oracle_skill][1] - shipped
        print(f"[C] VERDICT  dTest(C - greedy)={d_c:+.4f}   (oracle headroom={d_o:+.4f})")
        print("[C] " + ("C BEATS greedy on held-out test -> post-hoc high-power selection works (held-out-only)"
                        if d_c > 0 else
                        "C does NOT beat greedy this seed -> decouple gain not realized here"))
        print(f"[C] PICKED c_skill={c_skill}  shipped_skill=best_skill  (for paired McNemar)")

        # Deployable SAFE variant: C+incumbent. mean-val over edits ∪ {best_skill}
        # (still val-only / held-out-only), ties broken toward the incumbent. Edits-only
        # C above PROVES the diagnosis (gate lost a better skill); but it throws away a
        # genuinely test-good incumbent when val60 mis-ranks the edits (SSB s1/s3:
        # -4.9/-17.1). Keeping the incumbent as a candidate makes C never worse than
        # greedy except via a real val/test discordance among edits that out-val it.
        cand_inc = dict(cand)
        if val.get("best_skill") is not None and test.get("best_skill") is not None:
            cand_inc["best_skill"] = (val["best_skill"], test["best_skill"])
        c_inc = max(cand_inc, key=lambda k: (cand_inc[k][0], k == "best_skill"))
        d_c_inc = cand_inc[c_inc][1] - shipped
        print(f"[C] C+inc (mean-val incl incumbent) {c_inc}: "
              f"val={cand_inc[c_inc][0]:.4f} test={cand_inc[c_inc][1]:.4f}")
        print(f"[C] VERDICT+inc dTest(C+inc - greedy)={d_c_inc:+.4f}  (safe selector, keeps incumbent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
