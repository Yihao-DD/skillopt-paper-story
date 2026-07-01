"""One-command launcher for the SAGE full run (公司一键入口).

This is the REAL `scripts/run_experiment.py` that `handoff/RUNBOOK.md` advertises.
It runs the SAME validated core as ``tools/run_qd_validation.py``
(``configure_model`` -> ``make_producer`` -> ``run_search``), but parameterized
as a CLI with presets, a written summary, and the frozen-target red line baked in.

公司只做两件事：
  1. 换 API —— 只改根目录 ``.env``（``AZURE_OPENAI_ENDPOINT`` / ``AZURE_OPENAI_API_KEY``
     / ``TARGET_MODEL`` / ``OPTIMIZER_MODEL``）。openai-compatible，换谁都一样。
  2. 启动 ——
       python scripts/run_experiment.py --full        # 全量（test 全集，K=1 贪心 vs K=4 QD，等预算）
       python scripts/run_experiment.py --preflight    # 小试冒烟（2 题，~$0.02）
       python scripts/run_experiment.py --full --dry-run   # 只预览计划 + 检查 fork/数据/key，不花钱

Writes ``runs/<mode>/summary.json`` (plan + baseline + per-arm result + verdict +
tokens, key redacted) so the run is self-describing for hand-off.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Make `import sage` (repo root) and `import skillopt` (the fork) resolve on a clean
# unzip WITHOUT relying on a per-machine editable install — same logic as conftest.py.
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
for _cand in ("vendor/SkillOpt", "SkillOpt"):
    _pkg_parent = os.path.join(ROOT, _cand)
    if os.path.exists(os.path.join(_pkg_parent, "skillopt", "__init__.py")):
        if _pkg_parent not in sys.path:
            sys.path.insert(0, _pkg_parent)
        FORK_DIR = _pkg_parent
        break
else:
    FORK_DIR = os.path.join(ROOT, "SkillOpt")  # reported as missing in --dry-run

# The fixed starting skill both arms improve from (identical to the validation run).
INITIAL = (
    "You are an expert at spreadsheet manipulation. Read the input workbook with "
    "openpyxl from INPUT_PATH, perform exactly the requested edits, and save to "
    "OUTPUT_PATH. Return a single ```python``` code block."
)

# n=None means "all items in the split". Overridable on the CLI.
PRESETS = {
    "preflight": {"n": 2, "eval_budget": 6, "k": 4},
    "full": {"n": None, "eval_budget": 24, "k": 4},
}


@dataclass
class Plan:
    mode: str          # "full" | "preflight"
    n: int | None      # None => all items in the test split
    eval_budget: int   # expensive evals PER ARM (equal-budget red line)
    k: int             # K for the QD arm (K=1 arm is always run as the greedy baseline)
    workers: int
    max_tokens: int
    tag: str | None = None   # optional run label -> runs/<mode>-<tag>/ (multi-API compare)
    rcv: bool = False        # third arm: K=k + rejection-ledger conditioning (ADR-0007)
    gate_split: str = "test"  # D_sel gate 集: test=旧合并(gate==report) / val=原文 selection / train / trainval
    gen_split: str = "same"   # D_tr 生成集: same=与 gate 同集(合并/旧行为) / train=原文协议(配 gate=val 即 Eq2/3)
    num_epochs: int = 1       # 原文 §3.6 epoch 数: 1=无 slow update(旧行为) / 4=原文默认(每 epoch 末 slow update)
    seed: int = 42            # optimizer seed (记录+设 OPTIMIZER_SEED env；fork 侧支持待第4个 fork commit)
    gen_n: int | None = None  # 独立 cap 生成集 D_tr 的题数(默认不额外 cap)；只在 gen 是单独 split 时生效
    task_timeout: int = 600   # 单题代码执行超时秒(默认 600=fork 行为不变)；调低如 120 砍卡死长尾
    arms: str = "k1,beam,qd"  # 启动哪些归因臂(省钱)：k1/beam/qd 逗号组合(默认全三臂=旧行为)


def resolve_plan(
    *,
    full: bool,
    n: int | None = None,
    eval_budget: int | None = None,
    k: int | None = None,
    workers: int = 8,
    max_tokens: int = 4096,
    tag: str | None = None,
    rcv: bool = False,
    gate_split: str = "test",
    gen_split: str = "same",
    num_epochs: int = 1,
    seed: int = 42,
    gen_n: int | None = None,
    task_timeout: int = 600,
    arms: str = "k1,beam,qd",
) -> Plan:
    """Pure plan resolution (no IO, no model) — preset defaults, CLI overrides win."""
    if tag is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError(f"--tag 只能含字母/数字/.-_（要拿来做目录名）: {tag!r}")
    if gate_split not in ("test", "val", "train", "trainval"):
        raise ValueError(f"--gate-split 只能是 test/val/train/trainval: {gate_split!r}")
    if gen_split not in ("same", "val", "train", "trainval"):
        raise ValueError(f"--gen-split 只能是 same/val/train/trainval: {gen_split!r}")
    _arm_names = [a.strip() for a in arms.split(",") if a.strip()]
    if not _arm_names or any(a not in ("k1", "beam", "qd") for a in _arm_names):
        raise ValueError(f"--arms 只能是 k1/beam/qd 的逗号组合: {arms!r}")
    mode = "full" if full else "preflight"
    base = PRESETS[mode]
    return Plan(
        mode=mode,
        n=n if n is not None else base["n"],
        eval_budget=eval_budget if eval_budget is not None else base["eval_budget"],
        k=k if k is not None else base["k"],
        workers=workers,
        max_tokens=max_tokens,
        tag=tag,
        rcv=rcv,
        gate_split=gate_split,
        gen_split=gen_split,
        num_epochs=num_epochs,
        seed=seed,
        gen_n=gen_n,
        task_timeout=task_timeout,
        arms=arms,
    )


def _sibling_split(items_json: str, split: str) -> str:
    """Path of a sibling split's items.json (…/spreadsheetbench_split/<split>/items.json)."""
    return os.path.join(os.path.dirname(os.path.dirname(items_json)), split, "items.json")


def _gate_paths(items_json: str, gate_split: str) -> list[str]:
    """Split json paths whose items concatenate into the gate set.

    test=报告集自身（旧口径）；val/train=单 split；trainval=train+val 合并（120）.
    train 即 SkillOpt 原文的选择集（gate=train → K=1 臂 == 原文 SkillOpt 协议）."""
    if gate_split == "test":
        return [items_json]
    if gate_split == "trainval":
        return [_sibling_split(items_json, "train"), _sibling_split(items_json, "val")]
    return [_sibling_split(items_json, gate_split)]


def persist_archive(archive, outdir: str) -> list[str]:
    """Write the arm's best skill + every occupied elite's skill text to disk.

    Until now only hashes/outcomes were persisted — the skill TEXTS died with the
    process, blocking post-hoc analysis (e.g. archive distillation M2)."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    best = os.path.join(outdir, "best_skill.md")
    with open(best, "w", encoding="utf-8") as fh:
        fh.write(archive.best_skill)
    paths.append(best)
    for cell in archive.occupied_cells():
        p = os.path.join(outdir, f"elite_cell{cell}.md")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(archive.elite(cell).skill)
        paths.append(p)
    return paths


def _write_events(events: list, outdir: str, *, seed: int, tag: str) -> str:
    """Persist the arm's lineage/causal events to ``<outdir>/events.jsonl`` (one JSON
    object per line), stamping each with ``seed`` and ``tag`` so the run-id is recorded
    alongside the event. Reads by ``tools/stepping_stone_report.py``."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "events.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for ev in events:
            row = {**ev, "seed": seed, "tag": tag}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_dotenv(root: str) -> None:
    """Load ``.env`` into os.environ (setdefault) — the ONE file the company edits."""
    envp = os.path.join(root, ".env")
    if not os.path.exists(envp):
        return
    with open(envp, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")  # tolerate KEY="..." / KEY='...'
                os.environ.setdefault(k.strip(), v)


def _data_paths() -> tuple[str, str]:
    items_json = os.path.join(FORK_DIR, "data", "spreadsheetbench_split", "test", "items.json")
    data_root = os.path.join(FORK_DIR, "data", "spreadsheetbench_verified_400")
    return items_json, data_root


def _out_dir(plan: Plan) -> str:
    """Run output dir; --tag separates multi-API runs (runs/full-base vs runs/full-gpt)."""
    sub = plan.mode if not plan.tag else f"{plan.mode}-{plan.tag}"
    return os.path.join(ROOT, "runs", sub)


def preflight_checks(plan: Plan) -> bool:
    """Print PASS/FAIL for everything a real run needs; return True iff all green."""
    items_json, data_root = _data_paths()
    checks = [
        ("fork engine present", os.path.exists(os.path.join(FORK_DIR, "skillopt", "__init__.py")), FORK_DIR),
        ("test items.json present", os.path.exists(items_json), items_json),
        ("verified_400 data present", os.path.isdir(data_root) and bool(os.listdir(data_root)), data_root),
        ("API key set (.env)", bool(os.environ.get("AZURE_OPENAI_API_KEY")), "AZURE_OPENAI_API_KEY"),
    ]
    all_ok = True
    for label, ok, detail in checks:
        shown = "set" if (ok and label.startswith("API key")) else detail
        print(f"  [{'OK ' if ok else 'FAIL'}] {label}: {shown}")
        all_ok = all_ok and ok
    n_resolved = plan.n
    if plan.n is None:
        total = 0
        for gp in _gate_paths(items_json, plan.gate_split):
            if os.path.exists(gp):
                with open(gp, encoding="utf-8") as fh:
                    total += len(json.load(fh))
        n_resolved = total or None
    print(f"  resolved N (tasks per arm, gate={plan.gate_split}) = "
          f"{n_resolved if n_resolved is not None else '<needs items.json>'}")
    print(f"  expensive evals per arm    = {plan.eval_budget}   (K=1 greedy vs K={plan.k} QD, equal budget)")
    print(f"  output dir = runs/{os.path.basename(_out_dir(plan))}/")
    if plan.mode == "full":
        print(f"  coverage = ALL {n_resolved} test tasks（全量，非子集）；搜索深度 = {plan.eval_budget} evals/臂")
        if plan.eval_budget <= 12:
            print(f"  注意：深度 {plan.eval_budget} 较浅（≤12，与小验证同档）；"
                  "要更深搜索用 --eval-budget 提高（成本/时间随之线性增长）。")
    return all_ok


def _arm_summary(res) -> dict:
    return {
        "best": res.best_score,
        "n_occupied": res.n_occupied,
        "cross_cell": res.cross_cell_pickups,
        "expensive_evals": res.expensive_evals,
        "n_proposed": res.n_proposed,
        "dedup_mode": res.dedup_mode,                       # skill_hash (beam) | behavior (qd) | none (k1)
        "n_hash_dedup_dropped": res.n_hash_dedup_dropped,
        "n_behavior_dedup_dropped": res.n_behavior_dedup_dropped,   # pure beam => 0 (no width throttle)
        "history": [(h.step, h.action, round(h.candidate.score, 3), h.cell) for h in res.history],
    }


# Friendly arm names -> the (k, tag, use_ledger, n_cells) spec ``run_arm`` consumes.
#   k1   = greedy single-cell SkillOpt          beam = best-of-K WIDTH, single cell (pure beam)
#   qd   = full QD (width + 16-cell archive)     (rcv variant appends only when qd is selected)
def select_arm_specs(arms: str, k: int, rcv: bool) -> list[tuple]:
    """Map a comma list of arm names to spec tuples, preserving order and dropping dups.

    Lets a beam-only sweep point skip the greedy/QD arms it doesn't need (≈3× cheaper).
    Raises ValueError on an empty or unknown selection (fail fast before any paid work)."""
    table = {
        "k1": (1, "k1", False, None),
        "beam": (k, "k1wide", False, 1),
        "qd": (k, f"k{k}", False, None),
    }
    names = [a.strip() for a in arms.split(",") if a.strip()]
    if not names:
        raise ValueError("--arms 不能为空；可选 k1/beam/qd 的逗号组合")
    bad = [a for a in names if a not in table]
    if bad:
        raise ValueError(f"--arms 未知臂 {bad}；可选 k1/beam/qd")
    seen: set = set()
    ordered = [a for a in names if not (a in seen or seen.add(a))]
    specs = [table[a] for a in ordered]
    if rcv and "qd" in ordered:
        specs.append((k, f"k{k}rcv", True, None))
    return specs


def verdict_lines(summary: dict) -> list[str]:
    """Human-readable verdict lines from a (possibly arm-subset) summary dict. Pure — no IO.

    Subset-tolerant BY CONSTRUCTION: prints only the arms present in the summary and the
    verdict keys actually computed (a ``--arms beam`` run prints just the beam arm). The old
    inline block hard-referenced r1/rkw/rk and crashed on a single-arm run."""
    lines = ["", "=== VERDICT ===", f"  baseline hard = {summary.get('baseline_hard')}"]

    def _arm_line(tag: str, label: str):
        a = summary.get(tag)
        if a is None:
            return None
        extra = f"  dedup={a['dedup_mode']}" if a.get("dedup_mode") else ""
        if a.get("n_behavior_dedup_dropped") is not None:
            extra += f"  behavior_dropped={a['n_behavior_dedup_dropped']}"
        return (f"  {label:<7s} best = {a.get('best')}  n_occupied={a.get('n_occupied')}  "
                f"n_proposed={a.get('n_proposed')}  evals={a.get('expensive_evals')}{extra}")

    printed: set = set()
    for tag, label in (("k1", "K=1"), ("k1wide", "K1wide")):
        ln = _arm_line(tag, label)
        if ln is not None:
            lines.append(ln); printed.add(tag)
    for tag in summary.get("arms_run", []):           # remaining arms (qd k{K}, rcv, ...)
        if tag not in printed:
            ln = _arm_line(tag, tag)
            if ln is not None:
                lines.append(ln); printed.add(tag)

    v = summary.get("verdict", {})
    for key, label in (
        ("q_beam_payoff_over_greedy", "[Beam] width payoff over greedy (K1wide > K1)"),
        ("q_beam_test_holdout_over_greedy", "[Beam·test] K1wide > K1 on 280-holdout"),
        ("q2_qd_payoff_at_equal_budget", "[Q2] QD payoff (K>1 > K1, equal budget)"),
        ("q4_archive_payoff_over_width", "[Q4] archive over width (K>1 > K1wide)"),
        ("q2_test_holdout", "[Q2·test] K>1 > K1 on holdout"),
        ("q4_test_holdout_archive_over_width", "[Q4·test] archive over width on holdout"),
        ("q3_rcv_payoff_over_plain_qd", "[Q3] RCV > plain QD"),
    ):
        if key in v:
            lines.append(f"  {label}: {v[key]}")
    if "test_eval" in summary:
        lines.append(f"  test_eval = {summary['test_eval']}")
    plan_k = summary.get("plan", {}).get("k")
    if plan_k is not None and summary.get(f"k{plan_k}", {}).get("n_occupied", 2) <= 1:
        lines.append("  ⚠️ QD 臂只占 1 格 → descriptor 在此模型上塌缩，QD 退化成贪心；先跑 --probe-descriptor 复查。")
    return lines


def run(plan: Plan) -> dict:
    """Execute the real (paid) run. Both arms share one frozen baseline + equal budget."""
    # Frozen-target red line (P2): reproducible target, diverse optimizer.
    os.environ.setdefault("TARGET_TEMPERATURE", "0")
    os.environ.setdefault("TARGET_SEED", "42")
    os.environ.setdefault("OPTIMIZER_TEMPERATURE", "0.8")

    from skillopt.envs.spreadsheetbench.rollout import load_items

    from sage.adapter_skillopt import configure_model, make_producer
    from sage.descriptor import descriptor
    from sage.loop import run_search

    os.environ["OPTIMIZER_SEED"] = str(plan.seed)  # 记录意图；fork 侧读取待第4个 fork commit
    cfg = configure_model()  # raises if AZURE_OPENAI_API_KEY missing
    items_json, data_root = _data_paths()
    items = load_items(items_json)            # D_test（终评集，只报告）

    def load_split(split: str) -> list:
        if split == "test":
            return items
        acc: list = []
        for gp in _gate_paths(items_json, split):
            acc.extend(load_items(gp))
        return acc

    # 原文 Eq2/3 三集：gen=D_tr 生成候选，sel=D_sel gate，test=D_test 报告。
    # gen_split="same" => gen 集就是 gate 集（同对象 => adapter 合并模式 => 旧单集行为）。
    sel_items = load_split(plan.gate_split)
    gen_items = sel_items if plan.gen_split == "same" else load_split(plan.gen_split)
    if plan.n is not None:
        sel_items = sel_items[: plan.n]
        gen_items = sel_items if plan.gen_split == "same" else gen_items[: plan.n]
    # --gen-n: cap the generation/D_tr set independently of --n. Only when gen is a
    # SEPARATE split — never touch gen_items in merged mode (gen_items is sel_items),
    # where capping would silently shrink the gate set too.
    if plan.gen_n is not None and plan.gen_split != "same":
        gen_items = gen_items[: plan.gen_n]
    out = _out_dir(plan)
    separated = gen_items is not sel_items
    print(f"frozen: {cfg} temp=0 seed=42  optimizer_seed={plan.seed}")
    print(f"mode={plan.mode}  gen_split={plan.gen_split}({len(gen_items)}) "
          f"gate_split={plan.gate_split}({len(sel_items)})  N_test={len(items)}  "
          f"{'三集分离(忠于原文)' if separated else '合并模式(gen==gate)'}  "
          f"eval_budget={plan.eval_budget}  K=1 vs K={plan.k}")

    def producer(tag, *, rcv: bool = False):
        return make_producer(gen_items=gen_items, sel_items=sel_items, data_root=data_root,
                             out_root=os.path.join(out, tag),
                             workers=plan.workers, max_completion_tokens=plan.max_tokens, rcv=rcv,
                             exec_timeout=plan.task_timeout)

    base_prod = producer("baseline")
    base_score = base_prod.score(INITIAL)
    base_d = descriptor(base_prod.probe(INITIAL))
    base_cell, base_b = base_d.cell, base_d.b   # base_b: re-bin the baseline under the calibrated grid
    print(f"baseline: hard={base_score}  cell={base_cell}  b={tuple(round(x, 3) for x in base_b)}")

    def run_arm(k: int, tag: str, *, use_ledger: bool = False, n_cells: int | None = None):
        # RCV co-routing: use_ledger drives BOTH the loop (expose res.ledger + pre_check)
        # AND the adapter (rcv=True => flips+AIM). Faithful arms pass use_ledger=False, so
        # rcv=False => plain epoch buffer (原文模式). The two are intentionally tied here.
        # Lineage events (stepping-stone analysis): always-on, in-memory, cheap pure
        # instrumentation; persisted per-arm to events.jsonl (one JSON object per line).
        #
        # Width control (k1wide arm): n_cells=1 forces a single-cell archive even when
        # k>1, so the arm has best-of-K WIDTH but no behavioral diversity (everything
        # lands in cell 0; per-cell strict gate == global strict gate). It must NOT use
        # adaptive binning (a 1-cell grid has nothing to spread) and pins baseline_cell=0
        # like K=1. Faithful k4 keeps n_cells=None (16-cell archive + adaptive bins).
        single_cell = n_cells == 1
        events: list = []
        res = run_search(k=k, baseline_skill=INITIAL, baseline_score=base_score,
                         eval_budget=plan.eval_budget, producer=producer(tag, rcv=use_ledger),
                         baseline_cell=(0 if (k == 1 or single_cell) else base_cell), max_lr=4, min_lr=2,
                         use_ledger=use_ledger, num_epochs=plan.num_epochs,
                         adaptive_bins=(k > 1 and not single_cell), baseline_b=base_b,   # task #11: 自适应 binning for K>1 (not the 1-cell width arm)
                         events=events, n_cells=n_cells)
        _write_events(events, os.path.join(out, tag), seed=plan.seed, tag=tag)
        print(f"[{tag}] best={res.best_score} n_occupied={res.n_occupied} "
              f"cross_cell={res.cross_cell_pickups} evals={res.expensive_evals}"
              + (f" ledger={len(res.ledger)}" if res.ledger is not None else ""))
        return res

    # Arms are independent (separate counters / producers / out-dirs, read-only baseline)
    # → run them CONCURRENTLY to overlap each arm's serial step→epoch chain (~2× wall-clock;
    # more workers can't shorten that serial chain). Total model concurrency ~doubles —
    # watch logs for rate-limit errors (errored rollouts would score FAIL and corrupt the run).
    # Attribution arms (equal budget), selected by --arms (default all three): k1 (greedy /
    # single-cell SkillOpt), beam=k1wide (best-of-K WIDTH, single cell — isolates width from
    # the behavioral archive), qd=k{K} (full QD: width + 16-cell archive). A beam-only run
    # skips the arms it doesn't need (≈3× cheaper per sweep point; per-arm tokens isolated).
    from concurrent.futures import ThreadPoolExecutor
    _specs = select_arm_specs(plan.arms, plan.k, plan.rcv)
    with ThreadPoolExecutor(max_workers=len(_specs)) as _ex:
        _futs = [(tag, _ex.submit(run_arm, kk, tag, use_ledger=ul, n_cells=nc))
                 for kk, tag, ul, nc in _specs]
        _res = {tag: f.result() for tag, f in _futs}
    r1, rkw, rk = _res.get("k1"), _res.get("k1wide"), _res.get(f"k{plan.k}")
    rrcv = _res.get(f"k{plan.k}rcv")

    try:
        from skillopt.model import get_token_summary
        tokens = get_token_summary()
    except Exception as exc:  # noqa: BLE001
        tokens = {"error": str(exc)}

    summary = {
        "created": datetime.now(timezone.utc).isoformat(),
        "plan": asdict(plan),
        "gen_split": plan.gen_split,
        "gen_tasks": [it["id"] for it in gen_items],      # D_tr 生成集
        "gate_tasks": [it["id"] for it in sel_items],     # D_sel gate 集
        "test_tasks": [it["id"] for it in items],        # 终评集（gate_split=test 时两者同集）
        "backend": cfg,  # endpoint + models, NO key
        "frozen": {"target_temperature": 0, "target_seed": 42, "optimizer_temperature": 0.8},
        "baseline_hard": base_score,
        "baseline_cell": base_cell,
        "arms_run": list(_res.keys()),
        "verdict": {},
        "tokens": tokens,
    }
    # Per-arm summaries for whichever arms ran (subset-tolerant under --arms).
    for _tag, _res_arm in _res.items():
        summary[_tag] = _arm_summary(_res_arm)
    v = summary["verdict"]
    if rk is not None:
        v["q1_qd_explores"] = bool(rk.n_occupied > 1)
    if rk is not None and r1 is not None:
        v["q2_qd_payoff_at_equal_budget"] = bool(rk.best_score > r1.best_score)
    if rk is not None and rkw is not None:
        v["q4_archive_payoff_over_width"] = bool(rk.best_score > rkw.best_score)   # archive OVER width
    if rkw is not None and r1 is not None:
        v["q_beam_payoff_over_greedy"] = bool(rkw.best_score > r1.best_score)      # pure-beam mainline
    if rkw is not None:
        v["k1wide_is_single_cell"] = bool(rkw.n_occupied == 1)
        v["k1wide_dedup_mode"] = rkw.dedup_mode                                    # expect "skill_hash"
        v["k1wide_no_behavior_throttle"] = bool(rkw.n_behavior_dedup_dropped == 0)
    if rrcv is not None:
        summary[f"k{plan.k}_rcv"] = {
            **_arm_summary(rrcv),
            "ledger_entries": len(rrcv.ledger) if rrcv.ledger is not None else 0,
            "ledger_note": "ledger_entries 含缓存命中的判决；expensive_evals 只计缓存未命中",
            "precheck_skips": rrcv.precheck_skips,
        }
        if rk is not None:
            v["q3_rcv_payoff_over_plain_qd"] = bool(rrcv.best_score > rk.best_score)
        if r1 is not None:
            v["q3_rcv_payoff_over_greedy"] = bool(rrcv.best_score > r1.best_score)

    # Skill texts to disk (post-hoc analysis / archive distillation M2 need them).
    arm_results = list(_res.items())
    for arm_tag, res_arm in arm_results:
        persist_archive(res_arm.archive, os.path.join(out, arm_tag))

    if plan.gate_split != "test":
        # 三分割终评：gate 没见过的 test 全集上各跑一次 best（每臂一次昂贵 rollout）。
        test_items = items[: plan.n] if plan.n is not None else items  # preflight 冒烟不许偷跑全量终评
        tp = make_producer(items=test_items, data_root=data_root, out_root=os.path.join(out, "test_eval"),
                           workers=plan.workers, max_completion_tokens=plan.max_tokens,
                           exec_timeout=plan.task_timeout)
        te = {"baseline": tp.score(INITIAL)}
        for arm_tag, res_arm in arm_results:
            te[arm_tag] = tp.score(res_arm.archive.best_skill)
        summary["test_eval"] = te
        summary["test_eval_n"] = len(test_items)
        _kt = f"k{plan.k}"
        if _kt in te and "k1" in te:
            v["q2_test_holdout"] = bool(te[_kt] > te["k1"])
        if _kt in te and "k1wide" in te:
            v["q4_test_holdout_archive_over_width"] = bool(te[_kt] > te["k1wide"])   # archive over width
        if "k1wide" in te and "k1" in te:
            v["q_beam_test_holdout_over_greedy"] = bool(te["k1wide"] > te["k1"])      # pure-beam mainline (holdout)
        if rrcv is not None and f"k{plan.k}rcv" in te:
            if _kt in te:
                v["q3_test_holdout_over_plain_qd"] = bool(te[f"k{plan.k}rcv"] > te[_kt])
            if "k1" in te:
                v["q3_test_holdout_over_greedy"] = bool(te[f"k{plan.k}rcv"] > te["k1"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    for _ln in verdict_lines(summary):
        print(_ln)
    print(f"  summary -> {os.path.join(out, 'summary.json')}")
    return summary


def probe_descriptor(n: int) -> dict:
    """Cheap pre-full check: does the descriptor resolve THIS model's code outputs?

    Runs the baseline skill once over n items and bins each item's generated code.
    If the per-item cells collapse to <3 distinct cells, the descriptor has no
    resolution on this model (the Qwen3 morning-run failure mode) and the QD arm
    will degenerate to greedy — STOP before spending a full run. Writes runs/probe/probe.json.
    """
    os.environ.setdefault("TARGET_TEMPERATURE", "0")
    os.environ.setdefault("TARGET_SEED", "42")
    from skillopt.envs.spreadsheetbench.rollout import load_items

    from sage.adapter_skillopt import configure_model, make_producer
    from sage.descriptor import descriptor

    cfg = configure_model()
    items_json, data_root = _data_paths()
    items = load_items(items_json)[:n]
    out = os.path.join(ROOT, "runs", "probe")
    print("== SAGE · probe-descriptor ==")
    print(f"backend: {cfg}")
    prod = make_producer(items=items, data_root=data_root, out_root=out, max_completion_tokens=4096)
    trajs = prod.probe(INITIAL)
    per_item = [descriptor([t]).cell for t in trajs]
    agg = descriptor(trajs).cell
    distinct = sorted(set(per_item))
    ok = len(distinct) >= 3
    print(f"probe: baseline skill over {len(items)} items")
    print(f"  per-item cells = {per_item}")
    print(f"  distinct cells = {len(distinct)}/16 -> {distinct}   (aggregate skill cell = {agg})")
    if ok:
        print("  PROBE OK: descriptor 在此模型上有分辨率（≥3 格），可以继续 --full。")
    else:
        print("  ⚠️ PROBE FAIL: descriptor 在此模型上塌缩（<3 格）== 今早 Qwen3 那次。")
        print("     先别烧全量；把这个 probe 结果发回我方，给该模型重标定 descriptor 再跑。")
    summary = {"backend": cfg, "n_items": len(items), "per_item_cells": per_item,
               "distinct_cells": distinct, "aggregate_cell": agg, "probe_ok": ok}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "probe.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"  probe -> {os.path.join(out, 'probe.json')}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAGE launcher (full / preflight).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true", help="全量：test 全集，K=1 贪心 vs K=4 QD，等预算")
    g.add_argument("--preflight", action="store_true", help="小试冒烟（默认 2 题）")
    p.add_argument("--n", type=int, default=None, help="覆盖任务数（默认 full=全集 / preflight=2）")
    p.add_argument("--eval-budget", type=int, default=None, help="每臂昂贵评估预算（默认 full=24 / preflight=6）")
    p.add_argument("--k", type=int, default=None, help="QD 臂的 K（默认 4；K=1 臂始终作为贪心对照）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--tag", default=None, help="本次运行标签 → 写到 runs/<mode>-<tag>/（多 API 对比时分目录，不互相覆盖）")
    p.add_argument("--rcv", action="store_true",
                   help="加跑第三臂：K=k + 拒绝账本条件化变异（ADR-0007；等预算，三臂消融 贪心/QD/QD+RCV）")
    p.add_argument("--gate-split", choices=("test", "val", "train", "trainval"), default="test",
                   help="D_sel gate 集：val=原文 selection(40)/train(80)/trainval(120)；test=旧合并自评。终评恒在 test")
    p.add_argument("--gen-split", choices=("same", "val", "train", "trainval"), default="same",
                   help="D_tr 生成集：原文协议用 --gen-split train --gate-split val（Eq2/3 三集分离）；same=与 gate 同集(旧合并)")
    p.add_argument("--arms", default="k1,beam,qd",
                   help="启动哪些归因臂(省钱)：k1/beam/qd 逗号组合(默认全三臂)；如 --arms beam 只跑纯 beam、--arms k1,beam 跳过 QD")
    p.add_argument("--seed", type=int, default=42, help="optimizer seed（记录进 summary + 设 OPTIMIZER_SEED）")
    p.add_argument("--key", choices=("yh", "yw", "dion"), default="dion",
                   help="选 .env 的 MODEL_KEY_<NAME>；单任务默认 dion（第三把），并行跑给各进程分配不同 key")
    p.add_argument("--num-epochs", type=int, default=1,
                   help="原文 §3.6 epoch 数：1=无 slow update(旧)；4=原文默认(每 epoch 末跨 epoch slow update,完全忠于原文)")
    p.add_argument("--gen-n", type=int, default=None, help="独立 cap 生成集 D_tr 的题数(默认不额外 cap);减少 propose rollout 浪费")
    p.add_argument("--task-timeout", type=int, default=600, help="单题代码执行超时秒(默认 600);调低如 120 砍掉卡死长尾")
    p.add_argument("--probe-descriptor", action="store_true",
                   help="探针：跑 ~8 题 baseline 算 descriptor 占格，验该模型散不散（几毛钱，全量前先跑）")
    p.add_argument("--probe-n", type=int, default=8, help="--probe-descriptor 的题数（默认 8）")
    p.add_argument("--dry-run", action="store_true", help="只解析计划 + 检查 fork/数据/key，不调模型、不花钱")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv(ROOT)
    _kv = os.environ.get(f"MODEL_KEY_{args.key.upper()}")
    if _kv:  # 单任务默认 dion（第三把）；并行跑各进程传不同 --key 用满三把
        os.environ["AZURE_OPENAI_API_KEY"] = _kv
        print(f"== API key: {args.key} ==")
    if args.probe_descriptor:
        if not os.environ.get("AZURE_OPENAI_API_KEY"):
            print("ERROR: AZURE_OPENAI_API_KEY 未设置（probe 要真调一次模型）。先填 .env。", file=sys.stderr)
            return 2
        return 0 if probe_descriptor(args.probe_n)["probe_ok"] else 3
    if not args.full and not args.preflight:
        parser.error("必须指定 --full（全量 280 题）/ --preflight（2 题冒烟）/ --probe-descriptor（descriptor 探针）。")
    plan = resolve_plan(full=args.full, n=args.n, eval_budget=args.eval_budget,
                        k=args.k, workers=args.workers, max_tokens=args.max_tokens, tag=args.tag,
                        rcv=args.rcv, gate_split=args.gate_split, gen_split=args.gen_split,
                        num_epochs=args.num_epochs, seed=args.seed,
                        gen_n=args.gen_n, task_timeout=args.task_timeout, arms=args.arms)
    print(f"== SAGE · mode={plan.mode} ==")
    if args.dry_run:
        ok = preflight_checks(plan)
        print("DRY-RUN:", "READY — drop the API key into .env and drop --dry-run to launch."
              if ok else "NOT READY — fix the FAIL lines above.")
        return 0 if ok else 2
    if not os.environ.get("AZURE_OPENAI_API_KEY"):
        print("ERROR: AZURE_OPENAI_API_KEY 未设置。把 .env.example 复制成 .env 并填好 endpoint/key，再跑。",
              file=sys.stderr)
        return 2
    run(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
