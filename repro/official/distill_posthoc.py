#!/usr/bin/env python3
"""Post-hoc single-skill DISTILLATION of the K2/K4 beam runs (gain-sprint #2).

Goal: try to beat the K2/K4 width plateau (test 0.567) by SYNTHESIZING one
stronger single skill from what the width search already found — using ONLY
train/val artifacts (each run's best_skill.md + its D_sel/val score), never test.

Pipeline (all on the server; reuses the SAME grader + frozen-target decoding as
run_ssb_official, so numbers sit on the existing 0.607/0.564 scale):
  1. Load source best skills (default K2=accel_k2none_s1, K4=r1_k4none_s1c).
  2. Re-eval each source on D_sel (val, 40) -> our-measurement source vals (also a
     sanity check vs the runs' summaries).
  3. Distill N (4-8) variants via the OPTIMIZER LLM, each a different synthesis
     framing (union / concise / graft-A / graft-B / procedural / prioritize / ...).
     No test data is EVER shown to the distiller.
  4. Gate every variant on D_sel (val). Pick the best.
  5. ONLY IF best_variant_val >= max(source_val) + --val-margin ("clearly
     improves") -> eval that ONE variant on test (280) -> per-item results.jsonl
     under outputs/<tag>/test_eval/ (McNemar-able vs r1_k4none_s1c). Else STOP,
     spend nothing on test (the project's zero-waste rule).

Run (server, key tt = small consumption):
  python repro/official/distill_posthoc.py --key tt --tag accel_distill_s1 --workers 16
  python repro/official/distill_posthoc.py --dry        # plan + counts, no API spend
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"
OUTPUTS = SKILLOPT_DIR / "outputs"
SPLIT_DIR = SKILLOPT_DIR / "data" / "spreadsheetbench_split"
DATA_ROOT = SKILLOPT_DIR / "data" / "spreadsheetbench_verified_400"

# Make both `qd` (REPO_ROOT) and `skillopt` (SKILLOPT_DIR) importable regardless of cwd.
for _p in (str(REPO_ROOT), str(SKILLOPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DISTILL_SYSTEM = (
    "You are an expert at engineering natural-language 'skill' documents that "
    "condition a code-writing model to solve SpreadsheetBench tasks (openpyxl edits). "
    "You will be given two skill documents that each scored well on a held-out "
    "validation set. Synthesize ONE improved skill document. Keep every concrete, "
    "actionable rule that plausibly drove correctness; remove duplication, "
    "contradictions, and filler. Do NOT invent unsupported new rules. Output ONLY "
    "the final skill document in Markdown — no preamble, no commentary, no code fences."
)

# Each framing = a DIFFERENT post-hoc synthesis strategy (NOT a search-time proposal
# role; this is offline distillation of finished skills). Diversity also comes from
# the optimizer temperature. Trimmed to --n-variants.
FRAMINGS = [
    ("union",
     "Produce the UNION of all concrete, non-redundant guidance from both skills. "
     "Keep every distinct rule; merge overlaps; resolve contradictions in favor of "
     "the more specific rule."),
    ("concise",
     "Produce the most CONCISE single skill that still preserves every concrete rule "
     "likely to drive correctness. Cut verbosity, non-rule examples, and repetition."),
    ("graft_a",
     "Use Skill A (the higher-val skill) as the BASE. Graft in ONLY the distinct, "
     "complementary rules from Skill B that A lacks. Do not weaken or drop A's rules."),
    ("graft_b",
     "Use Skill B as the BASE. Graft in ONLY the distinct, complementary rules from "
     "Skill A that B lacks. Do not weaken or drop B's rules."),
    ("procedural",
     "Reorganize the combined guidance into a clean, DETERMINISTIC step-by-step "
     "procedure (numbered algorithm + explicit decision rules), consolidating both."),
    ("prioritize",
     "Aggressively DEDUPLICATE and PRIORITIZE: keep the rules most likely to "
     "GENERALIZE across tasks; drop niche / over-fit instructions. Lead with the "
     "highest-leverage rules."),
    ("intersect_plus",
     "Start from the rules BOTH skills agree on (most robust), then append the "
     "strongest unique rules from each — core/shared guidance first."),
    ("rewrite",
     "Rewrite from scratch into a single coherent expert skill capturing the combined "
     "know-how of both, optimizing for clarity and reliability."),
]


def load_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        sys.exit(f"[distill] .env not found at {path}")
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*)\n```$", t, re.DOTALL)
    return m.group(1).strip() if m else t


def _read_source(tag: str) -> dict:
    d = OUTPUTS / tag
    skill_p = d / "best_skill.md"
    if not skill_p.is_file():
        sys.exit(f"[distill] source best_skill.md not found: {skill_p}")
    summ = {}
    sp = d / "summary.json"
    if sp.is_file():
        try:
            summ = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            summ = {}
    return {
        "tag": tag,
        "skill": skill_p.read_text(encoding="utf-8"),
        "summary_val": summ.get("best_selection_hard"),
        "summary_test": summ.get("test_hard"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", choices=["env", "dion", "yh", "yw", "tt", "xx", "xnyu", "x2"], default="yh")
    ap.add_argument("--sources", default="accel_k2none_s1,r1_k4none_s1c",
                    help="Comma list of source run tags (best_skill.md). First two are A,B for graft framings.")
    ap.add_argument("--tag", default="accel_distill_s1", help="Output dir name under SkillOpt/outputs/.")
    ap.add_argument("--n-variants", type=int, default=6, help="How many distillation framings to run (4-8).")
    ap.add_argument("--val-margin", type=float, default=0.05,
                    help="Test the best variant ONLY if its val >= max(source val) + this margin.")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exec-timeout", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=16384, help="max_completion_tokens for the distiller.")
    ap.add_argument("--dry", action="store_true", help="Plan + counts only; no API spend.")
    args = ap.parse_args()

    env_vars = load_env_file(ENV_FILE)
    if args.key != "env":
        kname = f"MODEL_KEY_{args.key.upper()}"
        if kname not in env_vars:
            sys.exit(f"[distill] {kname} not in .env")
        env_vars["AZURE_OPENAI_API_KEY"] = env_vars[kname]
    for k, v in env_vars.items():
        os.environ.setdefault(k, v)
    os.environ["AZURE_OPENAI_API_KEY"] = env_vars.get("AZURE_OPENAI_API_KEY", os.environ.get("AZURE_OPENAI_API_KEY", ""))
    # Frozen target (reproducible eval == the official runs) + diverse optimizer (varied variants).
    os.environ.setdefault("TARGET_TEMPERATURE", "0")
    os.environ.setdefault("TARGET_SEED", "42")
    os.environ.setdefault("OPTIMIZER_TEMPERATURE", "0.9")

    out_dir = OUTPUTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "variants").mkdir(exist_ok=True)

    from skillopt.envs.spreadsheetbench.rollout import load_items

    val_items = load_items(str(SPLIT_DIR / "val" / "items.json"))
    test_items = load_items(str(SPLIT_DIR / "test" / "items.json"))
    src_tags = [t.strip() for t in args.sources.split(",") if t.strip()]
    sources = [_read_source(t) for t in src_tags]
    framings = FRAMINGS[: max(1, min(len(FRAMINGS), args.n_variants))]

    print("=" * 72)
    print(f"[distill] key={args.key}  tag={args.tag}  out={out_dir}")
    print(f"[distill] val={len(val_items)}  test={len(test_items)}  margin={args.val_margin}")
    for s in sources:
        print(f"[distill] source {s['tag']}: skill={len(s['skill'])} chars  "
              f"summary_val={s['summary_val']}  summary_test={s['summary_test']}")
    print(f"[distill] framings ({len(framings)}): {[f[0] for f in framings]}")
    print("=" * 72)

    if args.dry:
        print("[distill] --dry: not executing (no API spend).")
        return 0

    from sage.adapter_skillopt import SkillOptProducer, configure_model
    from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter
    from skillopt.model.azure_openai import chat_optimizer
    from skillopt.utils import compute_score

    print("[distill] model:", configure_model())

    adapter = SpreadsheetBenchAdapter(
        data_root=str(DATA_ROOT), mode="single", workers=args.workers,
        max_completion_tokens=4096, edit_budget=4, exec_timeout=args.exec_timeout,
    )
    val_prod = SkillOptProducer(adapter=adapter, gen_items=val_items, sel_items=val_items,
                                out_root=str(out_dir / "valeval"))

    def val_hard(skill: str) -> float:
        return float(compute_score(val_prod._rollout(skill, val_items))[0])

    # ── Step 2: re-eval sources on val (our measurement) ──────────────────────
    print("\n[distill] === re-eval sources on D_sel(val) ===")
    for s in sources:
        s["val"] = val_hard(s["skill"])
        print(f"  {s['tag']}: val_hard={s['val']:.4f}  (summary said {s['summary_val']})")
    base_val = max(s["val"] for s in sources)
    print(f"[distill] source baseline val (max) = {base_val:.4f}")

    # ── Step 3+4: distill N variants, gate each on val ────────────────────────
    a, b = sources[0], sources[1] if len(sources) > 1 else sources[0]
    user_skills = (
        f"## Skill A (run {a['tag']}, val={a.get('val')})\n\n{a['skill']}\n\n"
        f"## Skill B (run {b['tag']}, val={b.get('val')})\n\n{b['skill']}\n"
    )
    print("\n[distill] === distill + gate variants ===")
    variants = []
    for i, (name, framing) in enumerate(framings):
        user = f"{framing}\n\n{user_skills}"
        try:
            text, _usage = chat_optimizer(DISTILL_SYSTEM, user, max_completion_tokens=args.max_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"  [var {i} {name}] distill FAILED: {e}")
            continue
        skill = _strip_fences(text)
        if len(skill) < 500:
            print(f"  [var {i} {name}] too short ({len(skill)} chars) — skipped")
            continue
        (out_dir / "variants" / f"var{i}_{name}.md").write_text(skill, encoding="utf-8")
        v = val_hard(skill)
        variants.append({"i": i, "name": name, "chars": len(skill), "val": v})
        print(f"  [var {i} {name}] chars={len(skill)}  val_hard={v:.4f}")

    if not variants:
        print("[distill] no usable variants produced — abort.")
        (out_dir / "distill_summary.json").write_text(
            json.dumps({"sources": sources, "variants": [], "tested": False}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        return 1

    best = max(variants, key=lambda v: v["val"])
    improves = best["val"] >= base_val + args.val_margin
    print(f"\n[distill] best variant = var{best['i']}_{best['name']} val={best['val']:.4f}  "
          f"(baseline {base_val:.4f}, {best['val']-base_val:+.4f}; need +{args.val_margin}) "
          f"-> {'TEST' if improves else 'NO TEST (gate not cleared)'}")

    summary = {
        "tag": args.tag, "key": args.key, "val_margin": args.val_margin,
        "sources": [{k: s.get(k) for k in ("tag", "val", "summary_val", "summary_test")} for s in sources],
        "base_val": base_val, "variants": variants, "best": best, "tested": improves,
    }

    # ── Step 5: test the winner ONLY if it clearly beat the source val ────────
    if improves:
        best_skill = (out_dir / "variants" / f"var{best['i']}_{best['name']}.md").read_text(encoding="utf-8")
        test_prod = SkillOptProducer(adapter=adapter, gen_items=test_items, sel_items=test_items,
                                     out_root=str(out_dir / "testeval"))
        print(f"[distill] === TEST best variant on {len(test_items)} items ===")
        test_res = test_prod._rollout(best_skill, test_items)
        thard, tsoft = compute_score(test_res)
        te_dir = out_dir / "test_eval"
        te_dir.mkdir(exist_ok=True)
        with open(te_dir / "results.jsonl", "w", encoding="utf-8") as f:
            for r in test_res:
                f.write(json.dumps({"id": str(r.get("id")), "hard": float(r.get("hard", 0) or 0)}) + "\n")
        summary["test_hard"] = float(thard)
        summary["test_soft"] = float(tsoft)
        print(f"[distill] TEST RESULT: test_hard={thard:.4f}  (k4none bar 0.607; K2/K4 plateau 0.567)")
        print(f"[distill] per-item -> {te_dir/'results.jsonl'}  "
              f"(McNemar: mcnemar_compare.py distill={args.tag} k4none=r1_k4none_s1c --pairs=distill:k4none)")

    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[distill] summary -> {out_dir/'distill_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
