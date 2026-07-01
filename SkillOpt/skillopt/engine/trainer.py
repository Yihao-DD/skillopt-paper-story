"""ReflACT Trainer — the main training loop.

Orchestrates the 6-stage ReflACT pipeline:
  1. Rollout   — execute episodes with current skill
  2. Reflect   — analyze trajectories, generate patches
  3. Aggregate — hierarchical merge of patches
  4. Select    — rank and select top edits
  5. Update    — apply edits to skill document
  6. Evaluate  — validate candidate skill, accept/reject

The trainer is environment-agnostic; all environment-specific logic is
delegated to an :class:`~skillopt.envs.base.EnvAdapter` instance.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.evaluation.gate import (
    evaluate_gate,
    gate_result_for_action,
    select_gate_score,
)
from skillopt.gradient.aggregate import merge_patches
from skillopt.optimizer.meta_skill import run_meta_skill
from skillopt.optimizer.clip import rank_and_select
from skillopt.optimizer.lr_autonomous import decide_autonomous_learning_rate
from skillopt.optimizer.rewrite import rewrite_skill_from_suggestions
from skillopt.optimizer.scheduler import build_scheduler
from skillopt.optimizer.skill import apply_patch_with_report
from skillopt.optimizer.slow_update import (
    build_comparison_pairs,
    extract_slow_update_field,
    inject_empty_slow_update_field,
    replace_slow_update_field,
    run_slow_update,
    save_comparison_pairs,
)
from skillopt.optimizer.update_modes import (
    get_payload_items,
    is_full_rewrite_minibatch_mode,
    normalize_update_mode,
    payload_key,
    payload_label,
    short_item_summary,
)
from skillopt.model import (
    configure_azure_openai,
    configure_claude_code_exec,
    configure_codex_exec,
    configure_minimax_chat,
    configure_qwen_chat,
    get_token_summary,
    reset_token_tracker,
    set_reasoning_effort,
    set_target_backend,
    set_target_deployment,
    set_optimizer_backend,
    set_optimizer_deployment,
)
from skillopt.utils import compute_score, skill_hash


def _per_item_hard(results: list) -> dict[str, float]:
    """Per-item hard grades keyed by item id, for the paired selection gate.

    Mirrors :func:`skillopt.utils.compute_score`'s dict/object accessor. Items
    without an id are skipped (the paired gate intersects ids, so a missing id
    just drops that pair). Returns ``{}`` when no item carries an id — the caller
    then falls back to the strict scalar gate for that step.
    """
    out: dict[str, float] = {}
    for r in results:
        if hasattr(r, "id"):
            rid = r.id
        elif hasattr(r, "get"):
            rid = r.get("id")
        else:
            rid = None
        if rid is None:
            continue
        hard = r.hard if hasattr(r, "hard") else r.get("hard", 0)
        out[str(rid)] = float(hard)
    return out


def _beam_contrastive_suffix(prior_cands: list) -> str:
    """Adaptive dual-proposal (beam_proposal='adaptive') analyst-prompt suffix:
    render the PRIOR candidates' selected edits so THIS candidate proposes a
    complementary / contrasting revision (targets what they leave uncovered). No
    fixed roles — the lens is defined purely relative to the other proposal(s).
    Returns '' when there is nothing to contrast against (caller then falls back
    to the default analyst prompts). Pure + zero-API → unit-tested directly."""
    import json as _json
    blocks = []
    for c in prior_cands or []:
        if not c:
            continue
        items = c.get("ranked_items") or []
        rendered = []
        for e in items:
            try:
                s = _json.dumps(e, ensure_ascii=False)
            except Exception:  # noqa: BLE001 — never let rendering crash a proposal
                s = str(e)
            rendered.append("- " + (s[:500] + ("…" if len(s) > 500 else "")))
        body = "\n".join(rendered) if rendered else "(no concrete edits)"
        blocks.append(f"Proposal #{c.get('k', '?')} proposed these edits:\n{body}")
    if not blocks:
        return ""
    return (
        "\n\n## Proposal Role: COMPLEMENTARY / CONTRASTIVE\n"
        "Another reviser, analyzing the SAME rollout evidence, already proposed the "
        "edits listed below. For THIS candidate, propose a DIFFERENT and COMPLEMENTARY "
        "revision: target the failure modes, sections, or behaviors that the other "
        "proposal does NOT address, and avoid duplicating its changes. Prefer covering "
        "what the other proposal leaves uncovered over re-doing what it already fixed.\n\n"
        + "\n\n".join(blocks)
    )


# ── Beam-K structured proposal roles ───────────────────────────────────────────
# For beam_proposal="structured", candidate k uses BEAM_ROLES[k % len] — a role
# suffix appended to the env's base analyst (error+success) system prompts so each
# of the K proposals analyzes the SAME shared rollout evidence through a distinct
# revision lens. Diversity is by ROLE, not just by sampling seed. Behavior-
# preserving for beam_proposal="seed" (default) and beam_width==1 (roles unused).
BEAM_ROLES = [
    {
        "name": "conservative-anti-regression",
        "suffix": (
            "\n\n## Proposal Role: CONSERVATIVE ANTI-REGRESSION\n"
            "For THIS candidate, act as the conservative reviser. Propose only "
            "minimal, low-risk edits that are very unlikely to regress any "
            "currently-passing behavior. Prefer narrowly-scoped guards, "
            "clarifications, and clear-cut bug fixes over broad changes. Avoid "
            "speculative generalizations and large rewrites. When uncertain, "
            "propose fewer and smaller edits."
        ),
    },
    {
        "name": "frequent-failure-pattern",
        "suffix": (
            "\n\n## Proposal Role: FREQUENT FAILURE PATTERN\n"
            "For THIS candidate, act as the failure-pattern reviser. Identify the "
            "single most FREQUENT, repeated failure mode across the trajectories "
            "and target it directly with well-supported edits. Prioritize fixing "
            "the most common recurring error over scattered one-off fixes. Name "
            "the recurring pattern explicitly in your reasoning."
        ),
    },
    {
        "name": "aggressive-procedural-rewrite",
        "suffix": (
            "\n\n## Proposal Role: AGGRESSIVE PROCEDURAL REWRITE\n"
            "For THIS candidate, act as the aggressive reviser. Do not limit "
            "yourself to small patches: restructure the skill's procedure into "
            "clearer, more deterministic, step-by-step instructions. Add explicit "
            "algorithms and decision rules, fix ambiguous or out-of-order "
            "guidance, and make bold structural changes when they would improve "
            "reliability — even if the edits are large."
        ),
    },
    {
        "name": "success-preserving-generalization",
        "suffix": (
            "\n\n## Proposal Role: SUCCESS-PRESERVING GENERALIZATION\n"
            "For THIS candidate, act as the generalization reviser. Extract what "
            "made the SUCCESSFUL trajectories work and generalize it into "
            "reusable, broadly-applicable guidance, while explicitly PRESERVING "
            "the steps that already succeed. Favor edits that lift a general "
            "principle without overfitting to a single task or example."
        ),
    },
]


# ── Beam-K parallel rollout helper ─────────────────────────────────────────────

def _run_rollouts_parallel(items: list, fn, max_workers: int | None = None) -> list:
    """Run ``fn(item)`` for every item concurrently; return results in INPUT order.

    Used by the guarded Beam-K block to evaluate the per-step candidates'
    selection / probe rollouts in parallel instead of one after another. Each
    ``fn`` call is an ``adapter.rollout`` that (a) only reads the shared,
    read-only item list, (b) writes to its OWN per-candidate ``out_dir``, and
    (c) spawns its own ``max_api_workers`` pool internally. That per-item work
    is already run concurrently by the baseline batch runner, so this merely
    raises concurrency from ``workers`` to ``len(items) * workers`` — no new
    thread-safety surface. Results are placed by index, so ordering is
    deterministic regardless of completion order, and exceptions propagate
    (no silent swallow), exactly matching the serial loop.
    """
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        # Single candidate: run inline, no pool — identical to the serial path.
        return [fn(items[0])]
    results: list = [None] * n
    pool = n if max_workers is None else max(1, min(n, int(max_workers)))
    with ThreadPoolExecutor(max_workers=pool) as ex:
        fut_to_idx = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in as_completed(fut_to_idx):
            results[fut_to_idx[fut]] = fut.result()
    return results


# ── Patch normalization ───────────────────────────────────────────────────────

def _normalise_patches(
    raw_patches: list[dict | None],
    update_mode: str = "patch",
) -> tuple[list[dict], list[dict]]:
    """Extract inner 'patch' sub-dict, split into failure/success lists.

    Each element is expected to conform to :class:`~skillopt.types.RawPatch`.
    """
    mode = normalize_update_mode(update_mode)
    failure: list[dict] = []
    success: list[dict] = []
    for p in raw_patches:
        if not isinstance(p, dict):
            continue
        inner = p.get("patch", p)
        if not isinstance(inner, dict):
            continue
        items = get_payload_items(inner, mode)
        if not items:
            continue
        support = max(int(p.get("batch_size", 0) or 0), 1)
        for item in items:
            if isinstance(item, dict):
                item.setdefault("source_type", p.get("source_type", "failure"))
                item.setdefault("support_count", support)
        if p.get("source_type", "failure") == "success":
            success.append(inner)
        else:
            failure.append(inner)
    return failure, success


def _normalise_longitudinal_pair_policy(policy: str | None) -> str:
    raw = str(policy or "mixed").strip().lower()
    aliases = {
        "mixed": "mixed",
        "default": "mixed",
        "random": "mixed",
        "all": "mixed",
        "changed": "changed",
        "change": "changed",
        "delta": "changed",
        "10_01": "changed",
        "01_10": "changed",
        "unchanged": "unchanged",
        "stable": "unchanged",
        "same": "unchanged",
        "00_11": "unchanged",
    }
    if raw not in aliases:
        raise ValueError(
            "optimizer.longitudinal_pair_policy must be one of "
            "mixed, changed, unchanged"
        )
    return aliases[raw]


def _normalise_lr_control_mode(mode: str | None) -> str:
    raw = str(mode or "fixed").strip().lower()
    aliases = {
        "fixed": "fixed",
        "manual": "fixed",
        "scheduler": "fixed",
        "scheduled": "fixed",
        "autonomous": "autonomous",
        "auto": "autonomous",
        "optimizer": "autonomous",
        "none": "none",
        "off": "none",
        "no_lr": "none",
    }
    if raw not in aliases:
        raise ValueError("optimizer.lr_control_mode must be one of fixed, autonomous, none")
    return aliases[raw]


def _filter_longitudinal_pairs(pairs: list[dict], policy: str) -> list[dict]:
    if policy == "mixed":
        return pairs
    if policy == "changed":
        keep = {"improved", "regressed"}
    elif policy == "unchanged":
        keep = {"persistent_fail", "stable_success"}
    else:
        raise ValueError(f"Unknown longitudinal pair policy: {policy}")
    return [p for p in pairs if p.get("category") in keep]


def _pair_category_counts(pairs: list[dict]) -> dict[str, int]:
    counts = {
        "improved": 0,
        "regressed": 0,
        "persistent_fail": 0,
        "stable_success": 0,
    }
    for pair in pairs:
        cat = str(pair.get("category", ""))
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def _safe_pair_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return safe[:80] or "item"


def _build_longitudinal_pairs(
    *,
    adapter: EnvAdapter,
    dataloader,
    prev_skill: str,
    curr_skill: str,
    initial_items: list[dict],
    initial_prev_results: list[dict],
    initial_curr_results: list[dict],
    prev_rollout_dir: str,
    curr_rollout_dir: str,
    policy: str,
    target_n: int,
    seed: int,
    out_root: str,
) -> tuple[list[dict], list[dict]]:
    """Build longitudinal pairs, optionally filtering by change category.

    ``mixed`` preserves the legacy behavior exactly. ``changed`` keeps only
    10/01 pairs and attempts to top up to ``target_n`` by scanning the train
    split once. ``unchanged`` keeps only 00/11 pairs and does not top up.
    """
    all_pairs = build_comparison_pairs(
        initial_prev_results,
        initial_curr_results,
        initial_items,
        prev_rollout_dir=prev_rollout_dir,
        curr_rollout_dir=curr_rollout_dir,
    )
    selected_pairs = _filter_longitudinal_pairs(all_pairs, policy)
    if policy != "changed" or len(selected_pairs) >= target_n or dataloader is None:
        return selected_pairs, all_pairs

    train_items = list(getattr(dataloader, "train_items", []) or [])
    if not train_items:
        return selected_pairs, all_pairs

    seen_ids = {str(p.get("id", "")) for p in all_pairs}
    rng = random.Random(seed)
    candidates = list(train_items)
    rng.shuffle(candidates)
    candidates = [item for item in candidates if str(item.get("id", "")) not in seen_ids]

    for idx, item in enumerate(candidates):
        if len(selected_pairs) >= target_n:
            break
        item_id = _safe_pair_id(str(item.get("id", f"item_{idx}")))
        batch = BatchSpec(
            phase="train",
            split="train",
            seed=seed + idx + 1,
            batch_size=1,
            payload=[item],
        )
        env = adapter.build_env_from_batch(batch, out_root=out_root)
        prev_dir = os.path.join(prev_rollout_dir, "topup", item_id)
        curr_dir = os.path.join(curr_rollout_dir, "topup", item_id)
        prev_results = adapter.rollout(env, prev_skill, prev_dir)
        curr_results = adapter.rollout(env, curr_skill, curr_dir)
        pair = build_comparison_pairs(
            prev_results,
            curr_results,
            [item],
            prev_rollout_dir=prev_dir,
            curr_rollout_dir=curr_dir,
        )
        all_pairs.extend(pair)
        selected_pairs.extend(_filter_longitudinal_pairs(pair, policy))

    return selected_pairs[:target_n], all_pairs


# ── History / persistence helpers ─────────────────────────────────────────────

_SECRET_KEYS = {
    "azure_api_key",
    "api_key",
    "openai_api_key",
}


def _redact_value(val: str) -> str:
    if len(val) <= 8:
        return "*" * len(val)
    return f"{val[:4]}...{val[-4:]}"


def _redact_cfg(cfg: dict) -> dict:
    redacted = dict(cfg)
    for key in list(redacted):
        if key.lower() in _SECRET_KEYS and redacted.get(key):
            redacted[key] = _redact_value(str(redacted[key]))
    return redacted

def _load_history(out_root: str) -> list[dict]:
    path = os.path.join(out_root, "history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def _save_history(out_root: str, history: list[dict]) -> None:
    path = os.path.join(out_root, "history.json")
    with open(path, "w") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _save_skill(out_root: str, step: int, content: str) -> None:
    skills_dir = os.path.join(out_root, "skills")
    os.makedirs(skills_dir, exist_ok=True)
    with open(os.path.join(skills_dir, f"skill_v{step:04d}.md"), "w") as f:
        f.write(content)


def _load_skill(out_root: str, step: int) -> str:
    path = os.path.join(out_root, "skills", f"skill_v{step:04d}.md")
    with open(path) as f:
        return f.read()


def _load_meta_skill_content(out_root: str, epoch: int) -> str:
    if epoch <= 0:
        return ""
    path = os.path.join(
        out_root, "meta_skill", f"epoch_{epoch:02d}", "meta_skill_result.json",
    )
    if not os.path.exists(path):
        return ""
    try:
        with open(path) as f:
            result = json.load(f)
        return str(result.get("meta_skill_content", "")).strip()
    except Exception:
        return ""


def _load_runtime_state(out_root: str) -> dict | None:
    path = os.path.join(out_root, "runtime_state.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            state = json.load(f)
        return state if isinstance(state, dict) else None
    except Exception:
        return None


def _save_runtime_state(out_root: str, state: dict) -> None:
    path = os.path.join(out_root, "runtime_state.json")
    with open(path, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _resolve_train_size(cfg: dict, dataloader) -> int:
    configured = int(cfg.get("train_size", 0) or 0)
    inferred: int | None = None

    if dataloader is not None:
        getter = getattr(dataloader, "get_train_size", None)
        if callable(getter):
            try:
                value = getter()
            except Exception:
                value = None
            if value is not None:
                inferred = int(value)
        elif hasattr(dataloader, "train_items"):
            try:
                inferred = len(getattr(dataloader, "train_items"))
            except Exception:
                inferred = None

    if inferred is not None and inferred <= 0:
        inferred = None

    if configured > 0 and inferred is not None and configured != inferred:
        raise ValueError(
            f"Configured train_size={configured} does not match loaded train split "
            f"size={inferred}. Fix the config or the dataset split."
        )

    train_size = configured if configured > 0 else inferred
    if train_size is None or train_size <= 0:
        raise ValueError(
            "Unable to determine train_size automatically. "
            "Provide train.train_size in the config for this environment."
        )
    return int(train_size)


def _compute_task_type_buckets(results: list[dict], task_types: list[str]) -> dict[str, dict]:
    """Compute per-task-type success rates."""
    buckets: dict[str, dict] = {}
    for task in task_types + ["overall"]:
        buckets[task] = {"total": 0, "hard": 0, "soft": 0.0}
    for r in results:
        tt = r.get("task_type", "other")
        for key in [tt, "overall"]:
            if key not in buckets:
                buckets[key] = {"total": 0, "hard": 0, "soft": 0.0}
            buckets[key]["total"] += 1
            buckets[key]["hard"] += float(r.get("hard", 0))
            buckets[key]["soft"] += float(r.get("soft", 0.0))
    return buckets


def _format_rejection_buffer(buffer: list[dict]) -> str:
    """**DEPRECATED** — kept for backward compat; use _format_step_buffer."""
    return _format_step_buffer(buffer)


def _extract_failure_patterns(
    rollout_results: list[dict],
    step_dir: str,
) -> list[dict]:
    """Extract compact failure patterns from rollout results.

    Uses analyst ``failure_summary`` from minibatch patches when available,
    otherwise falls back to ``fail_reason`` prefix grouping.
    """
    failures = [r for r in rollout_results if not r.get("hard") or float(r.get("hard", 0)) < 1e-9]
    if not failures:
        return []

    # Group by fail_reason prefix
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in failures:
        reason = r.get("fail_reason", "unknown")
        prefix = reason.split(":")[0].strip() if ":" in reason else reason
        groups[prefix].append(r)

    # Try richer descriptions from analyst patches
    analyst_descs: list[str] = []
    patch_globs = [
        os.path.join(step_dir, "patches", "minibatch_fail_*.json"),
        os.path.join(step_dir, "batch_*", "patches", "minibatch_fail_*.json"),
    ]
    seen_patch_files: set[str] = set()
    for pattern in patch_globs:
        for fname in sorted(glob.glob(pattern)):
            if fname in seen_patch_files:
                continue
            seen_patch_files.add(fname)
            try:
                with open(fname) as f:
                    patch = json.load(f)
                for fs in patch.get("failure_summary", []):
                    ft = fs.get("failure_type", "")
                    sd = fs.get("description", "")
                    analyst_descs.append(f"{ft}: {sd}" if sd else ft)
            except Exception:
                pass

    patterns = []
    desc_iter = iter(analyst_descs)
    for prefix, items in groups.items():
        desc = next(desc_iter, None) or prefix
        patterns.append({
            "pattern": desc,
            "count": len(items),
            "task_ids": [str(r.get("id", "?")) for r in items],
        })
    return patterns


def _format_step_buffer(buffer: list[dict]) -> str:
    """Format the unified step buffer into a single context block.

    Each entry captures what happened at a previous step: failure patterns
    observed during rollout, and — when the step was rejected — the specific
    edits that were tried and the resulting score drop.

    Returns empty string when *buffer* is empty.
    """
    if not buffer:
        return ""

    parts = [
        "Below is a summary of previous steps in this epoch. "
        "Use it to avoid repeating ineffective edits and to prioritise "
        "failure patterns that remain unsolved.\n"
    ]

    for entry in buffer:
        step = entry["step"]
        action = entry["action"]
        n_fail = entry.get("n_fail", 0)
        n_total = entry.get("n_total", "?")

        parts.append(f"### Step {step} — {action.upper()} ({n_fail}/{n_total} failed)")

        # Failure patterns
        for p in entry.get("failure_patterns", []):
            ids = ", ".join(p["task_ids"][:3])
            parts.append(f'  - "{p["pattern"]}" (×{p["count"]}, tasks: {ids})')

        # Rejected edits (only present on reject)
        rejected = entry.get("rejected_edits", [])
        if rejected:
            score_before = entry.get("score_before", "?")
            score_after = entry.get("score_after", "?")
            parts.append(
                f"  Rejected edits (score {score_before} → {score_after}):"
            )
            for i, e in enumerate(rejected, 1):
                if e.get("op") is not None:
                    op = e.get("op", "?")
                    content = e.get("content", "")
                    target = e.get("target", "")
                    if target:
                        parts.append(f'    {i}. [{op}] target="{target[:80]}" → "{content}"')
                    else:
                        parts.append(f'    {i}. [{op}] "{content}"')
                else:
                    kind = e.get("type", "?")
                    title = e.get("title", "")
                    instruction = e.get("instruction", "")
                    parts.append(f'    {i}. [{kind}] "{title}" → "{instruction}"')

    return "\n".join(parts)


# ── Trainer ──────────────────────────────────────────────────────────────────

class ReflACTTrainer:
    """Main ReflACT training loop.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary. See ``configs/alfworld_default.yaml``
        for the full list of keys.
    adapter : EnvAdapter
        Environment adapter instance.
    """

    def __init__(self, cfg: dict, adapter: EnvAdapter) -> None:
        self.cfg = cfg
        self.adapter = adapter

    def train(self) -> dict:
        """Execute the full ReflACT training loop. Returns summary dict."""
        cfg = self.cfg
        adapter = self.adapter
        out_root = cfg["out_root"]
        os.makedirs(out_root, exist_ok=True)

        # ── Adapter setup (one-time init) ────────────────────────────
        adapter.setup(cfg)
        dataloader = adapter.get_dataloader()

        def _build_train_env(batch: BatchSpec):
            env_manager = adapter.build_env_from_batch(batch, out_root=out_root)
            return env_manager, batch.batch_size, batch.seed

        def _build_eval_env(split: str, env_num: int, seed: int):
            if dataloader is None:
                env_manager = adapter.build_eval_env(
                    env_num=env_num,
                    split=split,
                    seed=seed,
                    out_root=out_root,
                )
                actual_n = len(env_manager) if hasattr(env_manager, "__len__") else env_num
                return env_manager, actual_n

            batch = dataloader.build_eval_batch(
                env_num=env_num,
                split=split,
                seed=seed,
                out_root=out_root,
            )
            env_manager = adapter.build_env_from_batch(batch, out_root=out_root)
            return env_manager, batch.batch_size

        # ── Configure models ─────────────────────────────────────────────
        backend = cfg.get("model_backend", "azure_openai")
        configure_azure_openai(
            endpoint=(
                cfg.get("azure_openai_endpoint")
                or cfg.get("azure_endpoint")
                or None
            ),
            api_version=(
                cfg.get("azure_openai_api_version")
                or cfg.get("azure_api_version")
                or None
            ),
            api_key=(
                cfg.get("azure_openai_api_key")
                or cfg.get("azure_api_key")
                or None
            ),
            auth_mode=cfg.get("azure_openai_auth_mode") or None,
            ad_scope=cfg.get("azure_openai_ad_scope") or None,
            managed_identity_client_id=cfg.get("azure_openai_managed_identity_client_id") or None,
            optimizer_endpoint=cfg.get("optimizer_azure_openai_endpoint") or None,
            optimizer_api_version=cfg.get("optimizer_azure_openai_api_version") or None,
            optimizer_api_key=cfg.get("optimizer_azure_openai_api_key") or None,
            optimizer_auth_mode=cfg.get("optimizer_azure_openai_auth_mode") or None,
            optimizer_ad_scope=cfg.get("optimizer_azure_openai_ad_scope") or None,
            optimizer_managed_identity_client_id=(
                cfg.get("optimizer_azure_openai_managed_identity_client_id") or None
            ),
            target_endpoint=cfg.get("target_azure_openai_endpoint") or None,
            target_api_version=cfg.get("target_azure_openai_api_version") or None,
            target_api_key=cfg.get("target_azure_openai_api_key") or None,
            target_auth_mode=cfg.get("target_azure_openai_auth_mode") or None,
            target_ad_scope=cfg.get("target_azure_openai_ad_scope") or None,
            target_managed_identity_client_id=(
                cfg.get("target_azure_openai_managed_identity_client_id") or None
            ),
        )
        optimizer_backend = cfg.get("optimizer_backend")
        target_backend = cfg.get("target_backend")
        if not optimizer_backend or not target_backend:
            if backend in {"claude", "claude_chat"}:
                optimizer_backend = optimizer_backend or "claude_chat"
                target_backend = target_backend or "claude_chat"
            elif backend in {"codex", "codex_exec"}:
                optimizer_backend = optimizer_backend or "openai_chat"
                target_backend = target_backend or "codex_exec"
            elif backend == "claude_code_exec":
                optimizer_backend = optimizer_backend or "openai_chat"
                target_backend = target_backend or "claude_code_exec"
            elif backend in {"qwen", "qwen_chat"}:
                optimizer_backend = optimizer_backend or "openai_chat"
                target_backend = target_backend or "qwen_chat"
            else:
                optimizer_backend = optimizer_backend or "openai_chat"
                target_backend = target_backend or "openai_chat"
            cfg["optimizer_backend"] = optimizer_backend
            cfg["target_backend"] = target_backend
        set_optimizer_backend(optimizer_backend)
        set_target_backend(target_backend)
        set_optimizer_deployment(cfg["optimizer_model"])
        set_target_deployment(cfg["target_model"])
        configure_codex_exec(
            path=cfg.get("codex_exec_path", "codex"),
            sandbox=cfg.get("codex_exec_sandbox", "workspace-write"),
            profile=cfg.get("codex_exec_profile", ""),
            full_auto=cfg.get("codex_exec_full_auto", False),
            reasoning_effort=cfg.get("codex_exec_reasoning_effort", "none"),
            use_sdk=cfg.get("codex_exec_use_sdk", None),
            network_access=cfg.get("codex_exec_network_access", False),
            web_search=cfg.get("codex_exec_web_search", False),
            approval_policy=cfg.get("codex_exec_approval_policy", "never"),
        )
        configure_claude_code_exec(
            path=cfg.get("claude_code_exec_path", "claude"),
            profile=cfg.get("claude_code_exec_profile", ""),
            use_sdk=cfg.get("claude_code_exec_use_sdk", None),
            effort=cfg.get("claude_code_exec_effort", cfg.get("reasoning_effort", "medium")),
            max_thinking_tokens=cfg.get("claude_code_exec_max_thinking_tokens", 16384),
        )
        configure_qwen_chat(
            base_url=cfg.get("qwen_chat_base_url") or None,
            api_key=cfg.get("qwen_chat_api_key") or None,
            temperature=cfg.get("qwen_chat_temperature"),
            timeout_seconds=cfg.get("qwen_chat_timeout_seconds"),
            max_tokens=cfg.get("qwen_chat_max_tokens"),
            enable_thinking=cfg.get("qwen_chat_enable_thinking"),
            optimizer_base_url=cfg.get("optimizer_qwen_chat_base_url") or None,
            optimizer_api_key=cfg.get("optimizer_qwen_chat_api_key") or None,
            optimizer_temperature=cfg.get("optimizer_qwen_chat_temperature"),
            optimizer_timeout_seconds=cfg.get("optimizer_qwen_chat_timeout_seconds"),
            optimizer_max_tokens=cfg.get("optimizer_qwen_chat_max_tokens"),
            optimizer_enable_thinking=cfg.get("optimizer_qwen_chat_enable_thinking"),
            target_base_url=cfg.get("target_qwen_chat_base_url") or None,
            target_api_key=cfg.get("target_qwen_chat_api_key") or None,
            target_temperature=cfg.get("target_qwen_chat_temperature"),
            target_timeout_seconds=cfg.get("target_qwen_chat_timeout_seconds"),
            target_max_tokens=cfg.get("target_qwen_chat_max_tokens"),
            target_enable_thinking=cfg.get("target_qwen_chat_enable_thinking"),
        )
        configure_minimax_chat(
            base_url=cfg.get("minimax_base_url") or None,
            api_key=cfg.get("minimax_api_key") or None,
            temperature=cfg.get("minimax_temperature"),
            max_tokens=cfg.get("minimax_max_tokens"),
            enable_thinking=cfg.get("minimax_enable_thinking"),
        )
        minimax_model_cfg = cfg.get("minimax_model")
        if minimax_model_cfg and cfg.get("target_backend") == "minimax_chat":
            set_target_deployment(str(minimax_model_cfg))
        os.environ["REFLACT_CODEX_TRACE_TO_OPTIMIZER"] = (
            "1"
            if target_backend == "codex_exec" and cfg.get("codex_trace_to_optimizer", False)
            else "0"
        )
        reasoning = cfg.get("reasoning_effort", "") or None
        set_reasoning_effort(reasoning)
        print(
            f"  [model config] backend={backend}  "
            f"optimizer={cfg['optimizer_model']} ({optimizer_backend})  "
            f"target={cfg['target_model']} ({target_backend})  "
            f"reasoning={reasoning or 'off'}"
        )

        # ── Initialize Ray ───────────────────────────────────────────────
        if adapter.requires_ray():
            try:
                import ray
            except ImportError as e:
                raise ImportError(
                    "This environment requires ray, but ray is not installed."
                ) from e

            if not ray.is_initialized():
                ray.init(num_gpus=0)

        # ── Load initial skill ───────────────────────────────────────────
        skill_init_path = os.path.abspath(cfg["skill_init"])
        if os.path.exists(skill_init_path):
            with open(skill_init_path) as f:
                skill_init = f.read()
            print(f"  [initial skill] {skill_init_path} ({len(skill_init)} chars)")
        else:
            skill_init = ""
            print("  [initial skill] no initial skill file — starting from blank")

        # ── Training parameters ──────────────────────────────────────────
        batch_size = cfg["batch_size"]
        num_epochs = cfg["num_epochs"]
        accumulation = cfg["accumulation"]
        seed = cfg["seed"]
        merge_bs = cfg["merge_batch_size"]
        max_analyst_rounds = int(cfg.get("max_analyst_rounds", 3) or 3)
        update_mode = normalize_update_mode(cfg.get("skill_update_mode", "patch"))
        lr_control_mode = _normalise_lr_control_mode(cfg.get("lr_control_mode", "fixed"))
        if is_full_rewrite_minibatch_mode(update_mode):
            lr_control_mode = "none"
        longitudinal_pair_policy = _normalise_longitudinal_pair_policy(
            cfg.get("longitudinal_pair_policy", "mixed")
        )
        rewrite_reasoning_effort = cfg.get("rewrite_reasoning_effort", "high")
        if rewrite_reasoning_effort == "":
            rewrite_reasoning_effort = None
        rewrite_max_completion_tokens = int(cfg.get("rewrite_max_completion_tokens", 64000))
        # ── Guarded Beam-K (Phase 2) ─────────────────────────────────────
        # Best-of-K proposal width inside the official schedule. Defaults are
        # behavior-preserving: beam_width=1 ⇒ identical to official SkillOpt.
        # See repro/official/BEAM-K-plan.md. The K-loop is gated on
        # `beam_width == 1` below so the K=1 path is provably the original code.
        beam_width = int(cfg.get("beam_width", 1) or 1)
        beam_screen = str(cfg.get("beam_screen", "none") or "none").strip().lower()
        beam_seed_offset = int(cfg.get("beam_seed_offset", 1000) or 1000)
        beam_probe_n = int(cfg.get("beam_probe_n", 8) or 8)
        beam_proposal = str(cfg.get("beam_proposal", "seed") or "seed").strip().lower()
        beam_screen_keep = int(cfg.get("beam_screen_keep", 0) or 0)
        if beam_width < 1:
            raise ValueError(f"optimizer.beam_width must be >= 1, got {beam_width}")
        if beam_screen not in {"none", "hash", "behavior", "probe_topk"}:
            raise ValueError(
                "optimizer.beam_screen must be 'none' | 'hash' | 'behavior' | "
                f"'probe_topk', got {beam_screen!r}"
            )
        if beam_proposal not in {"seed", "structured", "adaptive", "train_ees", "dual_evidence", "rg"}:
            raise ValueError(
                "optimizer.beam_proposal must be 'seed' | 'structured' | 'adaptive' | "
                f"'train_ees' | 'dual_evidence' | 'rg', got {beam_proposal!r}"
            )
        # Dual-evidence (Arm B "Dual-Evidence K2") knobs — used only when
        # beam_proposal=='dual_evidence'. candidate 0 reflects on the full (random)
        # rollout evidence; candidate >=1 on a failure-focused slice of n_hard
        # failed-task results + n_random random, carved from the TRAIN rollout only.
        # NOTE: no ``or 20`` — an explicit 0 (Arm B's pure-failure n_random) MUST be
        # honored, not silently coerced to the default (``0 or 20 == 20``).
        dual_evidence_n_hard = int(cfg.get("dual_evidence_n_hard", 20))
        dual_evidence_n_random = int(cfg.get("dual_evidence_n_random", 20))
        # RG-SkillOpt (beam_proposal=='rg') knobs — comp 2/3/4. candidate 0 is the
        # plain proposal; candidate >=1 = LLM evidence triage (comp 2) + N-way
        # reflection consensus (comp 3); a per-step D_sel reliability governor
        # (comp 4, at winner selection) decides best-of-K vs fall back to cand 0.
        rg_n_reflect = int(cfg.get("rg_n_reflect", 3) or 3)
        rg_min_support = int(cfg.get("rg_min_support", 2) or 2)
        # Train-grounded edit-level EES (extra-budget) knobs — used only when
        # beam_proposal=='train_ees'. D_train_micro is a slice of the TRAIN split (never
        # D_sel/D_test); the micro-evals are NEW rollouts (EXTRA budget, never equal).
        ees_micro_size = int(cfg.get("ees_micro_size", 16) or 16)
        ees_lambda = float(cfg.get("ees_lambda", 1.0) or 1.0)
        ees_max_group_size = int(cfg.get("ees_max_group_size", 2) or 2)
        ees_max_groups = int(cfg.get("ees_max_groups", 24) or 24)
        # Cap concurrent edit-group micro-evals so (group_conc * micro_size) stays under a
        # key's clean ceiling (~64); auto-targets ~48 concurrent, overridable via config.
        ees_group_concurrency = int(cfg.get("ees_group_concurrency", 0) or 0) or max(
            1, 48 // max(1, ees_micro_size)
        )
        ees_micro_seed = 100000 + int(cfg.get("seed", 0) or 0)
        if beam_screen == "probe_topk" and beam_screen_keep < 1:
            raise ValueError(
                "optimizer.beam_screen='probe_topk' requires beam_screen_keep>=1, "
                f"got {beam_screen_keep}"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if accumulation <= 0:
            raise ValueError(f"accumulation must be positive, got {accumulation}")
        if beam_width > 1:
            # The beam block reuses the shared rollout once per step and runs the
            # patch pipeline (merge→rank→apply) K times; it currently requires
            # accumulation==1 and the default `patch` update mode (the SSB case).
            if accumulation != 1:
                raise ValueError(
                    f"optimizer.beam_width>1 requires train.accumulation==1, "
                    f"got accumulation={accumulation}"
                )
            if update_mode != "patch":
                raise ValueError(
                    "optimizer.beam_width>1 currently supports only "
                    f"optimizer.skill_update_mode='patch', got {update_mode!r}"
                )

        train_size = _resolve_train_size(cfg, dataloader)
        steps_per_epoch = math.ceil(train_size / (batch_size * accumulation))
        batches_per_epoch = steps_per_epoch * accumulation
        total_steps = num_epochs * steps_per_epoch

        # Persist resolved derived fields so config.json / summary.json match
        # the actual runtime recipe.
        cfg["train_size"] = train_size
        cfg["steps_per_epoch"] = steps_per_epoch
        cfg["batches_per_epoch"] = batches_per_epoch
        cfg["samples_per_epoch"] = train_size
        cfg["skill_update_mode"] = update_mode
        cfg["lr_control_mode"] = lr_control_mode

        # Save config after deriving runtime values.
        with open(os.path.join(out_root, "config.json"), "w") as f:
            json.dump(_redact_cfg(cfg), f, indent=2, ensure_ascii=False)

        train_pool_size = train_size

        scheduler = build_scheduler(
            mode=cfg.get("lr_scheduler", "constant"),
            max_lr=cfg["edit_budget"],
            min_lr=cfg.get("min_edit_budget", 2),
            total_steps=total_steps,
        )

        # Fixed training pool: base seeds (each seed = one deterministic batch)
        if dataloader is not None:
            base_seeds = dataloader.make_base_seeds(
                steps_per_epoch=steps_per_epoch,
                accumulation=accumulation,
                seed=seed,
            )
        else:
            base_seeds = [seed + i + 1 for i in range(batches_per_epoch)]

        print(f"\n  [config] epochs={num_epochs} steps/epoch={steps_per_epoch} "
              f"(auto) accum={accumulation} batch_size={batch_size}")
        print(f"  [config] train_size={train_size}")
        print(f"  [config] batches/epoch={batches_per_epoch} "
              f"total_steps={total_steps} "
              f"games/epoch={train_pool_size}")
        print(f"  [config] lr_scheduler={cfg.get('lr_scheduler', 'constant')} "
              f"edit_budget={cfg['edit_budget']} "
              f"min_edit_budget={cfg.get('min_edit_budget', 2)}")
        print(f"  [config] skill_update_mode={update_mode} "
              f"lr_control_mode={lr_control_mode} "
              f"rewrite_reasoning_effort={rewrite_reasoning_effort or 'off'} "
              f"rewrite_max_completion_tokens={rewrite_max_completion_tokens} "
              f"max_analyst_rounds={max_analyst_rounds}")
        print(f"  [config] longitudinal_pair_policy={longitudinal_pair_policy}")
        print(f"  [config] base_seeds={base_seeds}")

        # ── Resume check ─────────────────────────────────────────────────
        history = _load_history(out_root)
        runtime_state = _load_runtime_state(out_root)
        if runtime_state:
            last_step = int(runtime_state.get("last_completed_step", 0) or 0)
            current_skill_path = runtime_state.get("current_skill_path") or os.path.join(
                out_root, "skills", f"skill_v{last_step:04d}.md",
            )
            with open(current_skill_path) as f:
                current_skill = f.read()
            best_skill_path = runtime_state.get("best_skill_path") or os.path.join(
                out_root, "best_skill.md",
            )
            if os.path.exists(best_skill_path):
                with open(best_skill_path) as f:
                    best_skill = f.read()
            else:
                best_skill = current_skill
            current_score = float(runtime_state.get("current_score", -1.0) or -1.0)
            best_score = float(runtime_state.get("best_score", current_score) or current_score)
            best_step = runtime_state.get("best_step", last_step)
            current_origin = str(
                runtime_state.get("current_origin")
                or (f"step_{last_step:04d}" if last_step > 0 else "initial_skill")
            )
            best_origin = str(runtime_state.get("best_origin") or current_origin)
            resume_from = last_step + 1
            scheduler.load_state_dict({"current_step": last_step})
            print(
                f"  [resume] from step {resume_from}  "
                f"current={current_score:.4f} best={best_score:.4f} "
                f"(origin={current_origin})"
            )
        elif history:
            last_step = history[-1]["step"]
            current_skill = _load_skill(out_root, last_step)
            best_rec = max(history, key=lambda h: h.get("best_score", 0.0))
            best_score = best_rec["best_score"]
            best_step = best_rec["best_step"]
            best_skill_path = os.path.join(out_root, "best_skill.md")
            if os.path.exists(best_skill_path):
                with open(best_skill_path) as f:
                    best_skill = f.read()
            else:
                best_skill = _load_skill(out_root, best_step)
            current_score = history[-1].get("current_score", best_score)
            current_origin = f"step_{last_step:04d}"
            best_origin = f"step_{int(best_step):04d}" if isinstance(best_step, int) else str(best_step)
            resume_from = last_step + 1
            scheduler.load_state_dict({"current_step": last_step})
            print(
                f"  [resume] from step {resume_from}  "
                f"current={current_score:.4f} best={best_score:.4f}"
            )
        else:
            current_skill = skill_init
            best_skill = skill_init
            best_score = -1.0
            current_score = -1.0
            best_step = 0
            current_origin = "initial_skill"
            best_origin = "initial_skill"
            resume_from = 1

        _save_skill(out_root, 0, skill_init)

        def _persist_runtime_state(last_completed_step: int) -> None:
            _save_runtime_state(
                out_root,
                {
                    "last_completed_step": last_completed_step,
                    "current_skill_path": os.path.join(
                        out_root, "skills", f"skill_v{last_completed_step:04d}.md",
                    ),
                    "current_score": current_score,
                    "current_origin": current_origin,
                    "best_skill_path": os.path.join(out_root, "best_skill.md"),
                    "best_score": best_score,
                    "best_step": best_step,
                    "best_origin": best_origin,
                },
            )

        # ── Selection cache ──────────────────────────────────────────────
        sel_cache: dict[str, tuple[float, float]] = {}
        # Per-item D_sel hard grades keyed by skill hash, for the paired gate
        # (Phase-1 SELECTION-FIX). Populated only for skills evaluated in THIS
        # process (not rebuilt from history on resume); the gate falls back to
        # strict for any step whose per-item maps are unavailable.
        sel_per_item: dict[str, dict[str, float]] = {}
        for rec in history:
            sh = rec.get("candidate_hash", "")
            if sh and rec.get("selection_hard") is not None:
                sel_cache[sh] = (rec["selection_hard"], rec["selection_soft"])

        # ── Baseline evaluation on selection set ─────────────────────────
        if cfg.get("use_gate") is False:
            raise ValueError(
                "Gate validation is mandatory in this branch. Remove "
                "`evaluation.use_gate=false` from the config."
            )
        gate_metric = str(cfg.get("gate_metric", "hard")).strip().lower()
        if gate_metric not in {"hard", "soft", "mixed"}:
            raise ValueError(
                f"evaluation.gate_metric must be 'hard' | 'soft' | 'mixed', "
                f"got {gate_metric!r}"
            )
        gate_mixed_weight = float(cfg.get("gate_mixed_weight", 0.5))
        if not 0.0 <= gate_mixed_weight <= 1.0:
            raise ValueError(
                f"evaluation.gate_mixed_weight must be in [0, 1], "
                f"got {gate_mixed_weight}"
            )
        # Phase-1 SELECTION-FIX: accept-predicate mode. 'strict' (default) =
        # official scalar gate (cand mean > incumbent mean). 'paired' = per-item
        # paired diff>0 on the fixed D_sel; 'paired_sig' = also require sign-test
        # p < sage_alpha. 'sage' = SAGE gate regression-aware gate (sage.gate):
        # accept iff fixes - sage_loss_weight*regressions > 0 AND regression rate <= sage_regression_tau on the
        # SAME per-item D_sel. sage_loss_weight=1, sage_regression_tau=1 gives the same accept action
        # as 'strict' on hard 0/1 grades. Only the accept predicate changes (faithful).
        gate_select = str(cfg.get("gate_select", "strict")).strip().lower()
        if gate_select not in {"strict", "paired", "paired_sig", "sage"}:
            raise ValueError(
                f"evaluation.gate_select must be 'strict' | 'paired' | "
                f"'paired_sig' | 'sage', got {gate_select!r}"
            )
        sage_alpha = float(cfg.get("sage_alpha", 0.05))
        if not 0.0 < sage_alpha < 1.0:
            raise ValueError(
                f"evaluation.sage_alpha must be in (0, 1), got {sage_alpha}"
            )
        # Lever-2 L3 SAGE gate knobs (only validated/used when gate_select='sage',
        # so a template config carrying dg_* with a non-regression gate is not rejected).
        sage_loss_weight = float(cfg.get("sage_loss_weight", 1.0))
        sage_regression_tau = float(cfg.get("sage_regression_tau", 1.0))
        if gate_select == "sage":
            if sage_loss_weight < 1.0:
                raise ValueError(f"evaluation.sage_loss_weight must be >= 1.0, got {sage_loss_weight}")
            if not 0.0 < sage_regression_tau <= 1.0:
                raise ValueError(f"evaluation.sage_regression_tau must be in (0, 1], got {sage_regression_tau}")
        print(
            f"  [gate] metric={gate_metric}"
            + (
                f" mixed_weight={gate_mixed_weight}"
                if gate_metric == "mixed"
                else ""
            )
        )
        print(
            f"  [gate] select={gate_select}"
            + (f" alpha={sage_alpha}" if gate_select == "paired_sig" else "")
            + (f" lambda={sage_loss_weight} tau={sage_regression_tau}" if gate_select == "sage" else "")
        )
        slow_gate_with_selection = bool(
            cfg.get("slow_update_gate_with_selection", False)
        )
        print(
            "  [slow update] acceptance="
            + ("gated (selection-set validation)"
               if slow_gate_with_selection
               else "force-accept (unconditional)")
        )
        if current_score < 0:
            print(f"\n{'='*60}")
            print("  BASELINE — evaluate initial skill on Selection set (valid_seen)")
            print(f"{'='*60}")
            sel_env, sel_n = _build_eval_env(
                split="valid_seen",
                env_num=cfg["sel_env_num"],
                seed=seed,
            )
            print(f"  Selection items: {sel_n}")
            baseline_dir = os.path.join(out_root, "selection_eval_baseline")
            baseline_results = adapter.rollout(sel_env, skill_init, baseline_dir)
            baseline_hard, baseline_soft = compute_score(baseline_results)
            current_score = select_gate_score(
                baseline_hard, baseline_soft, gate_metric, gate_mixed_weight,
            )
            best_score = current_score
            sh = skill_hash(skill_init)
            sel_cache[sh] = (baseline_hard, baseline_soft)
            sel_per_item[sh] = _per_item_hard(baseline_results)
            current_origin = "initial_skill"
            best_origin = "initial_skill"
            _persist_runtime_state(0)
            print(
                f"  [baseline result] selection hard={baseline_hard:.4f} "
                f"soft={baseline_soft:.4f} "
                f"gate[{gate_metric}]={current_score:.4f}"
            )

        # ── Training loop ────────────────────────────────────────────────
        t_loop_start = time.time()

        # Beam-K target-call accounting (running across steps; folded into the
        # final summary). For beam_width==1 these track the official single-track
        # rollouts/evals exactly. ``target_test_evals`` is incremented at final
        # eval below.
        target_train_rollouts = 0   # ① shared train rollouts (one per step)
        target_probe_rollouts = 0   # behavior-screen train-probe rollouts
        target_sel_evals = 0        # selection-set evals actually paid (cache misses)
        target_test_evals = 0       # final test-set evals (valid_unseen)

        if resume_from > total_steps:
            print(f"\n  [skip] all {total_steps} steps complete — jumping to evaluation")

        global_step = 0
        for epoch in range(1, num_epochs + 1):
            if dataloader is not None:
                epoch_batches = dataloader.plan_train_epoch(
                    epoch=epoch,
                    steps_per_epoch=steps_per_epoch,
                    accumulation=accumulation,
                    batch_size=batch_size,
                    seed=seed,
                    out_root=out_root,
                )
                shuffled_seeds = [batch.seed for batch in epoch_batches]
            else:
                epoch_batches = []
                epoch_rng = random.Random(seed + epoch * 1000)
                shuffled_seeds = base_seeds.copy()
                epoch_rng.shuffle(shuffled_seeds)

            # Step buffer: accumulates per-step context (failure patterns +
            # rejected edits) within this epoch so optimizers see full history.
            step_buffer: list[dict] = []
            active_meta_skill = (
                _load_meta_skill_content(out_root, epoch - 1)
                if cfg.get("use_meta_skill", False)
                else ""
            )

            print(
                f"\n  [EPOCH {epoch}/{num_epochs}] "
                f"shuffled_seeds={shuffled_seeds}"
            )
            if active_meta_skill:
                print(
                    f"  [meta skill] loaded from epoch {epoch - 1} "
                    f"({len(active_meta_skill)} chars)"
                )

            for step_in_epoch in range(steps_per_epoch):
                global_step += 1
                if global_step < resume_from:
                    continue

                step_t0 = time.time()
                step_dir = os.path.join(out_root, "steps", f"step_{global_step:04d}")
                os.makedirs(step_dir, exist_ok=True)

                tokens_before = get_token_summary()

                print(
                    f"\n  [STEP {global_step}/{total_steps}] "
                    f"epoch={epoch} step_in_epoch={step_in_epoch} "
                    f"{'='*30}"
                )

                step_rec: dict = {
                    "step": global_step,
                    "epoch": epoch,
                    "step_in_epoch": step_in_epoch,
                    "timing": {},
                    "tokens": {},
                }

                # ── Accumulation: Rollout + Reflect ──────────────────────
                all_failure_patches: list[dict] = []
                all_success_patches: list[dict] = []
                all_raw_patches: list[dict | None] = []
                all_rollout_results: list[dict] = []
                accum_rollout_stats: list[dict] = []
                total_rollout_time = 0.0
                total_reflect_time = 0.0

                for a in range(accumulation):
                    batch_idx = step_in_epoch * accumulation + a
                    if dataloader is not None:
                        batch_spec = epoch_batches[batch_idx]
                        train_env, train_n, batch_seed = _build_train_env(batch_spec)
                    else:
                        batch_seed = shuffled_seeds[batch_idx]
                        train_env = adapter.build_train_env(
                            batch_size=batch_size,
                            seed=batch_seed,
                            out_root=out_root,
                        )
                        train_n = len(train_env) if hasattr(train_env, "__len__") else batch_size

                    # Directory routing
                    if accumulation > 1:
                        batch_dir = os.path.join(step_dir, f"batch_{a}")
                    else:
                        batch_dir = step_dir

                    rollout_dir = os.path.join(batch_dir, "rollout")
                    patches_dir = os.path.join(batch_dir, "patches")

                    # ① ROLLOUT ────────────────────────────────────────────
                    t_phase = time.time()
                    print(f"    [1/6 ROLLOUT] train items={train_n} (from pool, batch_seed={batch_seed})")
                    rollout_results = adapter.rollout(
                        train_env, current_skill, rollout_dir,
                        use_eval_feedback=True,
                    )
                    r_hard, r_soft = compute_score(rollout_results)
                    total_rollout_time += time.time() - t_phase
                    all_rollout_results.extend(rollout_results)
                    print(f"    [1/6 done] hard={r_hard:.4f} soft={r_soft:.4f}")

                    # Build step context from buffer (shared by reflect / beam)
                    step_buffer_context = _format_step_buffer(step_buffer)
                    pred_dir = os.path.join(rollout_dir, "predictions")

                    if beam_width == 1:
                        # ② REFLECT ────────────────────────────────────────
                        # (K=1: original inline reflect — unchanged.)
                        t_phase = time.time()
                        raw_patches = adapter.reflect(
                            rollout_results, current_skill, batch_dir,
                            prediction_dir=pred_dir, patches_dir=patches_dir,
                            random_seed=batch_seed,
                            step_buffer_context=step_buffer_context,
                            meta_skill_context=active_meta_skill,
                        )
                        failure_patches, success_patches = _normalise_patches(
                            raw_patches,
                            update_mode=update_mode,
                        )
                        all_failure_patches.extend(failure_patches)
                        all_success_patches.extend(success_patches)
                        all_raw_patches.extend(raw_patches)
                        total_reflect_time += time.time() - t_phase

                        print(
                            f"    [2/6 done] failure_patches={len(failure_patches)} "
                            f"success_patches={len(success_patches)}"
                        )

                        # Track per-batch stats
                        accum_rollout_stats.append({
                            "batch_idx": a,
                            "batch_seed": batch_seed,
                            "n_envs": len(rollout_results),
                            "hard": r_hard,
                            "soft": r_soft,
                            "n_failure_patches": len(failure_patches),
                            "n_success_patches": len(success_patches),
                        })
                    else:
                        # Beam (K>1): defer reflect to the per-candidate loop on
                        # the SHARED rollout evidence. accumulation==1 is enforced
                        # above, so this body runs exactly once → capture context.
                        beam_rollout_results = rollout_results
                        beam_batch_dir = batch_dir
                        beam_pred_dir = pred_dir
                        beam_patches_dir = patches_dir
                        beam_batch_seed = batch_seed
                        beam_train_env = train_env
                        beam_step_buffer_context = step_buffer_context
                        accum_rollout_stats.append({
                            "batch_idx": a,
                            "batch_seed": batch_seed,
                            "n_envs": len(rollout_results),
                            "hard": r_hard,
                            "soft": r_soft,
                            "n_failure_patches": 0,
                            "n_success_patches": 0,
                        })

                # ── End of accumulation loop ─────────────────────────────

                # Aggregate rollout stats across batches
                total_n = sum(b["n_envs"] for b in accum_rollout_stats)
                agg_hard = sum(b["hard"] * b["n_envs"] for b in accum_rollout_stats) / max(total_n, 1)
                agg_soft = sum(b["soft"] * b["n_envs"] for b in accum_rollout_stats) / max(total_n, 1)

                step_rec["rollout_hard"] = round(agg_hard, 6)
                step_rec["rollout_soft"] = round(agg_soft, 6)
                step_rec["rollout_n"] = total_n
                step_rec["accumulation_batches"] = accum_rollout_stats
                step_rec["timing"]["rollout_s"] = round(total_rollout_time, 1)
                step_rec["timing"]["reflect_s"] = round(total_reflect_time, 1)

                n_total_patches = len(all_failure_patches) + len(all_success_patches)
                step_rec["n_patches"] = n_total_patches
                step_rec["n_failure_patches"] = len(all_failure_patches)
                step_rec["n_success_patches"] = len(all_success_patches)

                if accumulation > 1:
                    print(
                        f"    [accum done] total: failure={len(all_failure_patches)} "
                        f"success={len(all_success_patches)} "
                        f"from {accumulation} batches"
                    )

                # Beam-K accounting: one shared train rollout was paid this step.
                target_train_rollouts += 1

                if beam_width == 1:
                    # ── No patches? Skip ─────────────────────────────────────
                    if not all_failure_patches and not all_success_patches:
                        step_rec["action"] = "skip_no_patches"
                        step_rec["current_score"] = current_score
                        step_rec["best_score"] = best_score
                        step_rec["best_step"] = best_step
                        step_rec["skill_len"] = len(current_skill)
                        step_rec["wall_time_s"] = round(time.time() - step_t0, 1)
                        history.append(step_rec)
                        _save_history(out_root, history)
                        _save_skill(out_root, global_step, current_skill)
                        _persist_runtime_state(global_step)
                        with open(os.path.join(step_dir, "step_record.json"), "w") as f:
                            json.dump(step_rec, f, indent=2, ensure_ascii=False)
                        print("    [skip] no usable patches — skill unchanged")
                        continue

                    # ③ AGGREGATE ──────────────────────────────────────────────
                    t_phase = time.time()
                    merged_patch = merge_patches(
                        current_skill, all_failure_patches, all_success_patches,
                        batch_size=merge_bs, verbose=True,
                        workers=cfg["analyst_workers"],
                        update_mode=update_mode,
                        meta_skill_context=active_meta_skill,
                    )
                    with open(os.path.join(step_dir, "merged_patch.json"), "w") as f:
                        json.dump(merged_patch, f, ensure_ascii=False, indent=2)

                    merged_items = get_payload_items(merged_patch, update_mode)
                    n_edits_merged = len(merged_items)
                    step_rec["n_edits_merged"] = n_edits_merged
                    step_rec["timing"]["aggregate_s"] = round(time.time() - t_phase, 1)
                    print(f"    [3/6 done] merged {n_edits_merged} {payload_label(update_mode)}")

                    # ④ SELECT ─────────────────────────────────────────────────
                    t_phase = time.time()
                    lr_decision = None
                    if is_full_rewrite_minibatch_mode(update_mode):
                        edit_budget = None
                        ranked_patch = merged_patch
                        ranked_items = merged_items
                        n_edits_ranked = len(ranked_items)
                        step_rec["n_edits_ranked"] = n_edits_ranked
                        step_rec["edit_budget"] = None
                        step_rec["lr_control_mode"] = "none"
                        with open(os.path.join(step_dir, "ranked_edits.json"), "w") as f:
                            json.dump(ranked_patch, f, ensure_ascii=False, indent=2)
                    else:
                        if lr_control_mode == "autonomous":
                            lr_decision = decide_autonomous_learning_rate(
                                skill_content=current_skill,
                                merged_patch=merged_patch,
                                update_mode=update_mode,
                                rollout_hard=agg_hard,
                                rollout_soft=agg_soft,
                                rollout_n=total_n,
                                step_buffer_context=step_buffer_context,
                                meta_skill_context=active_meta_skill,
                            )
                            edit_budget = int(lr_decision["learning_rate"])
                            with open(os.path.join(step_dir, "lr_decision.json"), "w") as f:
                                json.dump(lr_decision, f, ensure_ascii=False, indent=2)
                            with open(os.path.join(out_root, "lr_history.jsonl"), "a") as f:
                                f.write(json.dumps({
                                    "step": global_step,
                                    "epoch": epoch,
                                    **lr_decision,
                                }, ensure_ascii=False) + "\n")
                        else:
                            edit_budget = scheduler.step()
                        ranked_patch = rank_and_select(
                            current_skill, merged_patch,
                            max_edits=edit_budget,
                            update_mode=update_mode,
                            meta_skill_context=active_meta_skill,
                        )
                        with open(os.path.join(step_dir, "ranked_edits.json"), "w") as f:
                            json.dump(ranked_patch, f, ensure_ascii=False, indent=2)

                        ranked_items = get_payload_items(ranked_patch, update_mode)
                        n_edits_ranked = len(ranked_items)
                        step_rec["n_edits_ranked"] = n_edits_ranked
                        step_rec["edit_budget"] = edit_budget
                        step_rec["lr_control_mode"] = lr_control_mode
                        if lr_decision is not None:
                            step_rec["lr_decision"] = lr_decision
                    step_rec["timing"]["select_s"] = round(time.time() - t_phase, 1)

                    support_counts = [
                        item.get("support_count", 0) for item in ranked_items if isinstance(item, dict)
                    ]
                    step_rec["support_counts"] = support_counts
                    if is_full_rewrite_minibatch_mode(update_mode):
                        print(
                            f"    [4/6 SELECT] skipped LR/select; "
                            f"using {n_edits_ranked} merged {payload_label(update_mode)}"
                        )
                    else:
                        print(
                            f"    [4/6 SELECT] "
                            f"{n_edits_merged} -> {n_edits_ranked} {payload_label(update_mode)} "
                            f"(budget={edit_budget}, lr_control={lr_control_mode})"
                        )

                    # ⑤ UPDATE ─────────────────────────────────────────────────
                    t_phase = time.time()
                    rewrite_result = None
                    if update_mode == "rewrite_from_suggestions":
                        rewrite_result = rewrite_skill_from_suggestions(
                            current_skill,
                            ranked_patch,
                            step_buffer_context=step_buffer_context,
                            env=cfg.get("env"),
                            reasoning_effort=rewrite_reasoning_effort,
                            max_completion_tokens=rewrite_max_completion_tokens,
                        )
                        if rewrite_result and rewrite_result.get("new_skill"):
                            candidate_skill = rewrite_result["new_skill"]
                            apply_report = []
                            with open(os.path.join(step_dir, "rewrite_result.json"), "w") as f:
                                json.dump(rewrite_result, f, ensure_ascii=False, indent=2)
                        else:
                            candidate_skill = current_skill
                            apply_report = []
                    elif is_full_rewrite_minibatch_mode(update_mode):
                        skill_candidates = get_payload_items(ranked_patch, update_mode)
                        selected_candidate = next(
                            (
                                item for item in skill_candidates
                                if isinstance(item, dict) and str(item.get("new_skill", "")).strip()
                            ),
                            None,
                        )
                        if selected_candidate:
                            candidate_skill = str(selected_candidate["new_skill"]).rstrip() + "\n"
                            apply_report = []
                            rewrite_result = {
                                "reasoning": ranked_patch.get("reasoning", ""),
                                "change_summary": selected_candidate.get("change_summary", []),
                                "title": selected_candidate.get("title", ""),
                                "source_type": selected_candidate.get("source_type", ""),
                            }
                            with open(os.path.join(step_dir, "full_rewrite_result.json"), "w") as f:
                                json.dump(
                                    {
                                        "selected_candidate": selected_candidate,
                                        "merged_patch": ranked_patch,
                                    },
                                    f,
                                    ensure_ascii=False,
                                    indent=2,
                                )
                        else:
                            candidate_skill = current_skill
                            apply_report = []
                    else:
                        candidate_skill, apply_report = apply_patch_with_report(current_skill, ranked_patch)
                    with open(os.path.join(step_dir, "candidate_skill.md"), "w") as f:
                        f.write(candidate_skill)
                    if apply_report:
                        with open(os.path.join(step_dir, "edit_apply_report.json"), "w") as f:
                            json.dump(apply_report, f, indent=2, ensure_ascii=False)

                    cand_hash = skill_hash(candidate_skill)
                    step_rec["candidate_hash"] = cand_hash
                    step_rec["candidate_skill_len"] = len(candidate_skill)
                    if rewrite_result:
                        step_rec["rewrite_change_summary"] = rewrite_result.get("change_summary", [])
                    if apply_report:
                        step_rec["edit_apply_summary"] = {
                            "total": len(apply_report),
                            "applied": sum(
                                1 for row in apply_report if str(row.get("status", "")).startswith("applied")
                            ),
                            "skipped": sum(
                                1 for row in apply_report if str(row.get("status", "")).startswith("skipped")
                            ),
                            "errors": sum(
                                1 for row in apply_report if row.get("status") == "error"
                            ),
                        }
                    step_rec["timing"]["update_s"] = round(time.time() - t_phase, 1)
                    if (
                        update_mode == "rewrite_from_suggestions"
                        and rewrite_result is None
                    ) or (
                        is_full_rewrite_minibatch_mode(update_mode)
                        and rewrite_result is None
                    ):
                        step_rec["action"] = "skip_no_rewrite"
                        step_rec["current_score"] = current_score
                        step_rec["best_score"] = best_score
                        step_rec["best_step"] = best_step
                        step_rec["skill_len"] = len(current_skill)
                        step_rec["wall_time_s"] = round(time.time() - step_t0, 1)
                        history.append(step_rec)
                        _save_history(out_root, history)
                        _save_skill(out_root, global_step, current_skill)
                        _persist_runtime_state(global_step)
                        with open(os.path.join(step_dir, "step_record.json"), "w") as f:
                            json.dump(step_rec, f, indent=2, ensure_ascii=False)
                        print("    [skip] no usable rewrite generated — skill unchanged")
                        continue
                    print(
                        f"    [5/6 UPDATE] "
                        f"skill_len {len(current_skill)} -> {len(candidate_skill)}"
                    )

                    # ⑥ EVALUATE ───────────────────────────────────────────────
                    t_phase = time.time()
                    if cand_hash in sel_cache:
                        cand_hard, cand_soft = sel_cache[cand_hash]
                        print(
                            f"    [6/6 EVALUATE] "
                            f"cache hit {cand_hash}: hard={cand_hard:.4f}"
                        )
                    else:
                        sel_env, sel_n = _build_eval_env(
                            split="valid_seen",
                            env_num=cfg["sel_env_num"],
                            seed=seed,
                        )
                        print(f"    [6/6 EVALUATE] selection items={sel_n}")
                        sel_eval_dir = os.path.join(step_dir, "selection_eval")
                        sel_results = adapter.rollout(sel_env, candidate_skill, sel_eval_dir)
                        cand_hard, cand_soft = compute_score(sel_results)
                        sel_cache[cand_hash] = (cand_hard, cand_soft)
                        sel_per_item[cand_hash] = _per_item_hard(sel_results)

                    step_rec["selection_hard"] = cand_hard
                    step_rec["selection_soft"] = cand_soft
                else:
                    # ════════════════════════════════════════════════════════
                    # Guarded Beam-K block (beam_width > 1). One SHARED rollout
                    # (phase ①, already done above) feeds K independent
                    # reflect→merge→rank→apply passes with spaced seeds; the K
                    # candidates are screened, the survivors get the sel-eval, and
                    # the best-of-K passes the EXISTING strict gate below exactly
                    # as a single candidate would. accumulation==1 and
                    # update_mode=='patch' are enforced at config time.
                    # See repro/official/BEAM-K-plan.md.
                    # ════════════════════════════════════════════════════════
                    from sage.budget import BehaviorCandidate, deduplicate_by_behavior
                    from sage.descriptor import descriptor as _beam_descriptor
                    from sage import train_ees as te

                    t_phase = time.time()
                    edit_budget = scheduler.step()  # hoisted: one LR step / step
                    step_rec["edit_budget"] = edit_budget
                    step_rec["lr_control_mode"] = lr_control_mode

                    print(
                        f"    [2-5/6 BEAM] width={beam_width} screen={beam_screen} "
                        f"proposal={beam_proposal} "
                        f"(budget={edit_budget}, seed_offset={beam_seed_offset})"
                    )

                    # ── Structured proposal roles (optional) ─────────────────
                    # seed-mode (default) → beam_role_prompts=None; diversity is by
                    # seed_k only. structured → candidate k gets BEAM_ROLES[k]'s role
                    # suffix appended to the env's base analyst (error+success)
                    # prompts, so the K proposals analyze the SAME shared rollout
                    # through distinct revision lenses.
                    beam_role_prompts = None
                    if beam_proposal == "structured":
                        from skillopt.prompts import load_prompt
                        _role_err = adapter.get_error_minibatch_prompt() or load_prompt("analyst_error")
                        _role_succ = adapter.get_success_minibatch_prompt() or load_prompt("analyst_success")
                        beam_role_prompts = [
                            {
                                "name": BEAM_ROLES[k % len(BEAM_ROLES)]["name"],
                                "error_system": _role_err + BEAM_ROLES[k % len(BEAM_ROLES)]["suffix"],
                                "success_system": _role_succ + BEAM_ROLES[k % len(BEAM_ROLES)]["suffix"],
                            }
                            for k in range(beam_width)
                        ]
                        print(
                            f"    [beam structured] roles="
                            f"{[r['name'] for r in beam_role_prompts]}"
                        )

                    # ── Per-candidate proposal loop (shared evidence) ────────
                    # Behavior-preserving parallelization (acceleration branch).
                    # Each candidate's reflect→merge→rank→apply is independent:
                    # seed_k is a pure function of k, it reads ONLY the shared
                    # read-only rollout evidence (beam_rollout_results /
                    # beam_pred_dir / current_skill) and writes ONLY to its own
                    # beam_k{k}/ dir. So the K candidates run concurrently via
                    # _run_rollouts_parallel, which returns results in k order →
                    # beam_cands is byte-identical to the serial order → identical
                    # screen / winner / final skill (proven by
                    # sage/tests/test_beam_proposal_parallel.py). The token tracker
                    # is thread-safe; each worker returns its OWN merge wall-time
                    # so the main thread sums it (no cross-thread += race).
                    def _propose_one(k, extra_suffix=None, evidence_k=None):
                        seed_k = beam_batch_seed + k * beam_seed_offset
                        cand_dir = os.path.join(step_dir, f"beam_k{k}")
                        os.makedirs(cand_dir, exist_ok=True)

                        # ② REFLECT (seed_k) on the shared rollout ───────────
                        # structured mode injects the per-candidate role system
                        # prompts; adaptive mode injects a complementary/contrastive
                        # suffix derived from the prior candidates' edits; seed mode
                        # leaves them absent (default analysts).
                        _role_kwargs = {}
                        if beam_role_prompts is not None:
                            _role_kwargs["error_system"] = beam_role_prompts[k]["error_system"]
                            _role_kwargs["success_system"] = beam_role_prompts[k]["success_system"]
                        elif extra_suffix:
                            from skillopt.prompts import load_prompt
                            _base_err = adapter.get_error_minibatch_prompt() or load_prompt("analyst_error")
                            _base_succ = adapter.get_success_minibatch_prompt() or load_prompt("analyst_success")
                            _role_kwargs["error_system"] = _base_err + extra_suffix
                            _role_kwargs["success_system"] = _base_succ + extra_suffix
                        raw_patches_k = adapter.reflect(
                            evidence_k if evidence_k is not None else beam_rollout_results,
                            current_skill, cand_dir,
                            prediction_dir=beam_pred_dir,
                            patches_dir=os.path.join(cand_dir, "patches"),
                            random_seed=seed_k,
                            step_buffer_context=beam_step_buffer_context,
                            meta_skill_context=active_meta_skill,
                            **_role_kwargs,
                        )
                        fp_k, sp_k = _normalise_patches(raw_patches_k, update_mode=update_mode)
                        if not fp_k and not sp_k:
                            # A k with no patches is dropped (not a whole-step skip).
                            print(f"      [beam k={k}] no patches — dropped")
                            return None

                        # ③ AGGREGATE ────────────────────────────────────────
                        t_merge = time.time()
                        merged_k = merge_patches(
                            current_skill, fp_k, sp_k,
                            batch_size=merge_bs, verbose=False,
                            workers=cfg["analyst_workers"],
                            update_mode=update_mode,
                            meta_skill_context=active_meta_skill,
                        )
                        merge_dt = time.time() - t_merge
                        with open(os.path.join(cand_dir, "merged_patch.json"), "w") as f:
                            json.dump(merged_k, f, ensure_ascii=False, indent=2)
                        n_merged_k = len(get_payload_items(merged_k, update_mode))

                        # ④ SELECT (hoisted edit_budget) ─────────────────────
                        ranked_k = rank_and_select(
                            current_skill, merged_k,
                            max_edits=edit_budget,
                            update_mode=update_mode,
                            meta_skill_context=active_meta_skill,
                        )
                        with open(os.path.join(cand_dir, "ranked_edits.json"), "w") as f:
                            json.dump(ranked_k, f, ensure_ascii=False, indent=2)
                        ranked_items_k = get_payload_items(ranked_k, update_mode)

                        # ⑤ UPDATE (apply) ───────────────────────────────────
                        cand_skill_k, apply_report_k = apply_patch_with_report(
                            current_skill, ranked_k,
                        )
                        with open(os.path.join(cand_dir, "candidate_skill.md"), "w") as f:
                            f.write(cand_skill_k)
                        if apply_report_k:
                            with open(os.path.join(cand_dir, "edit_apply_report.json"), "w") as f:
                                json.dump(apply_report_k, f, indent=2, ensure_ascii=False)
                        cand_hash_k = skill_hash(cand_skill_k)
                        if beam_role_prompts:
                            _role_name = beam_role_prompts[k]["name"]
                        elif extra_suffix:
                            _role_name = "adaptive-contrast"
                        elif beam_proposal == "adaptive":
                            _role_name = "adaptive-base"
                        else:
                            _role_name = "seed"
                        print(
                            f"      [beam k={k}] role={_role_name} seed={seed_k} "
                            f"merged={n_merged_k} ranked={len(ranked_items_k)} "
                            f"hash={cand_hash_k} len={len(cand_skill_k)}"
                        )
                        return {
                            "k": k,
                            "role": _role_name,
                            "skill": cand_skill_k,
                            "hash": cand_hash_k,
                            "ranked_patch": ranked_k,
                            "ranked_items": ranked_items_k,
                            "apply_report": apply_report_k,
                            "n_merged": n_merged_k,
                            "merge_dt": merge_dt,
                        }

                    def _propose_train_ees(k):
                        """Candidate k = train-grounded edit-level EES (extra-budget).
                        Reflect+merge on the SHARED rollout → edit pool; carve
                        D_train_micro from the FULL train split disjoint from this step's
                        reflect batch; micro-eval each edit group on D_train_micro (parallel
                        across the key pool); keep the group with best (fix - lambda*reg);
                        synthesize candidate = parent + group. Falls back to the normal
                        ranked proposal if the pool is empty or no group is net-positive.
                        D_sel and D_test are NEVER touched here (extra-budget train-only)."""
                        seed_k = beam_batch_seed + k * beam_seed_offset
                        cand_dir = os.path.join(step_dir, f"beam_k{k}")
                        os.makedirs(cand_dir, exist_ok=True)
                        ees_dir = os.path.join(cand_dir, "ees")
                        os.makedirs(ees_dir, exist_ok=True)
                        parent_hash = skill_hash(current_skill)

                        # ②③ reflect + merge on the shared rollout → edit POOL (no rank).
                        raw_patches_k = adapter.reflect(
                            beam_rollout_results, current_skill, cand_dir,
                            prediction_dir=beam_pred_dir,
                            patches_dir=os.path.join(cand_dir, "patches"),
                            random_seed=seed_k,
                            step_buffer_context=beam_step_buffer_context,
                            meta_skill_context=active_meta_skill,
                        )
                        fp_k, sp_k = _normalise_patches(raw_patches_k, update_mode=update_mode)
                        if not fp_k and not sp_k:
                            print(f"      [beam k={k} train_ees] no patches — dropped")
                            return None
                        t_merge = time.time()
                        merged_k = merge_patches(
                            current_skill, fp_k, sp_k, batch_size=merge_bs, verbose=False,
                            workers=cfg["analyst_workers"], update_mode=update_mode,
                            meta_skill_context=active_meta_skill,
                        )
                        merge_dt = time.time() - t_merge
                        with open(os.path.join(cand_dir, "merged_patch.json"), "w") as f:
                            json.dump(merged_k, f, ensure_ascii=False, indent=2)
                        pool_edits = get_payload_items(merged_k, update_mode)
                        n_merged_k = len(pool_edits)

                        def _finalize_normal(reason, micro_meta=None):
                            ranked_k = rank_and_select(
                                current_skill, merged_k, max_edits=edit_budget,
                                update_mode=update_mode, meta_skill_context=active_meta_skill,
                            )
                            ranked_items_k = get_payload_items(ranked_k, update_mode)
                            cs, ar = apply_patch_with_report(current_skill, ranked_k)
                            with open(os.path.join(cand_dir, "ranked_edits.json"), "w") as f:
                                json.dump(ranked_k, f, ensure_ascii=False, indent=2)
                            with open(os.path.join(cand_dir, "candidate_skill.md"), "w") as f:
                                f.write(cs)
                            h = skill_hash(cs)
                            print(f"      [beam k={k} train_ees FALLBACK:{reason}] "
                                  f"ranked={len(ranked_items_k)} hash={h}")
                            ees = {"parent_hash": parent_hash, "n_pool_edits": n_merged_k,
                                   "fallback": reason, "n_micro_evals": 0}
                            if micro_meta:
                                ees.update(micro_meta)
                            return {"k": k, "role": f"train_ees_fallback:{reason}", "skill": cs,
                                    "hash": h, "ranked_patch": ranked_k,
                                    "ranked_items": ranked_items_k, "apply_report": ar,
                                    "n_merged": n_merged_k, "merge_dt": merge_dt, "ees": ees}

                        if not pool_edits:
                            return _finalize_normal("empty_pool")

                        # ④ carve D_train_micro from the FULL train split (not the 40-batch),
                        #    disjoint from this step's reflect batch; never D_sel/D_test.
                        full_train_env, _ftn = _build_eval_env(split="train", env_num=0, seed=seed)
                        batch_ids = {te.item_id(x) for x in beam_train_env}
                        micro_items = te.carve_train_micro(
                            list(full_train_env), batch_ids, ees_micro_size,
                            seed=ees_micro_seed + global_step,
                        )
                        if not micro_items:
                            return _finalize_normal("no_micro_items")
                        micro_ids = [te.item_id(x) for x in micro_items]

                        # parent baseline on D_train_micro
                        parent_results = adapter.rollout(
                            micro_items, current_skill, os.path.join(ees_dir, "parent"),
                        )
                        parent_hard = te.per_item_hard(parent_results)

                        # enumerate edit groups + micro-eval each candidate skill (PARALLEL)
                        metas = te.edit_meta(pool_edits)
                        groups = te.enumerate_edit_groups(
                            n_merged_k, max_group_size=ees_max_group_size,
                            max_groups=max(ees_max_groups, n_merged_k),
                        )

                        def _micro_one(gi):
                            idxs = groups[gi]
                            sub_patch = {"edits": [pool_edits[i] for i in idxs]}
                            g_skill, _gr = apply_patch_with_report(current_skill, sub_patch)
                            g_results = adapter.rollout(
                                micro_items, g_skill, os.path.join(ees_dir, f"g{gi}"),
                            )
                            fix, reg = te.fix_regression_counts(
                                parent_hard, te.per_item_hard(g_results),
                            )
                            gm = te.group_meta(idxs, metas)
                            return {"idxs": idxs, "sub_patch": sub_patch, "skill": g_skill,
                                    "fix": fix, "reg": reg,
                                    "score": te.group_score(fix, reg, ees_lambda), **gm}

                        scored = _run_rollouts_parallel(
                            list(range(len(groups))), _micro_one,
                            max_workers=ees_group_concurrency,
                        )
                        micro_meta = {
                            "n_groups": len(groups), "micro_size": len(micro_items),
                            "micro_ids": micro_ids, "lambda": ees_lambda,
                            "n_micro_evals": (len(groups) + 1) * len(micro_items),
                        }
                        best = te.select_edit_group(scored)
                        if best is None:
                            return _finalize_normal("no_group_passed", micro_meta)

                        # ⑤ synthesize candidate 1 = parent + selected evidence-passing group
                        cs, ar = apply_patch_with_report(current_skill, best["sub_patch"])
                        with open(os.path.join(cand_dir, "ranked_edits.json"), "w") as f:
                            json.dump(best["sub_patch"], f, ensure_ascii=False, indent=2)
                        with open(os.path.join(cand_dir, "candidate_skill.md"), "w") as f:
                            f.write(cs)
                        h = skill_hash(cs)
                        net = best["fix"] - best["reg"]
                        print(f"      [beam k={k} train_ees] group={best['idxs']} "
                              f"fix={best['fix']} reg={best['reg']} "
                              f"score={best['score']:.2f} hash={h}")
                        ees = {"parent_hash": parent_hash, "n_pool_edits": n_merged_k,
                               "selected_group_idxs": best["idxs"], "fix": best["fix"],
                               "reg": best["reg"], "net": net, "score": best["score"],
                               "fallback": None, **micro_meta}
                        return {"k": k, "role": "train_ees", "skill": cs, "hash": h,
                                "ranked_patch": best["sub_patch"],
                                "ranked_items": best["sub_patch"]["edits"], "apply_report": ar,
                                "n_merged": n_merged_k, "merge_dt": merge_dt, "ees": ees}

                    def _propose_rg(k):
                        """Candidate k = RG-SkillOpt proposal (comp 2 triage + comp 3
                        consensus). LLM-triage the FAILED rollouts into the 7-category
                        taxonomy, keep only the skill-addressable failures as evidence,
                        reflect on them rg_n_reflect times with independent seeds, and
                        keep only the edits supported by >= rg_min_support reflections
                        (consensus). Falls back to the normal proposal (role tagged) on
                        too-few-failures / empty-triage / no-consensus — so it can only
                        match or narrow the plain proposal, never crash the step. D_sel
                        and D_test are NEVER touched here."""
                        from sage.rg import (
                            TRIAGE_DOWNWEIGHT, TRIAGE_EXCLUDE, TRIAGE_KEEP,
                            consensus_edits, edit_support_counts, triage_route,
                        )

                        seed_k = beam_batch_seed + k * beam_seed_offset
                        cand_dir = os.path.join(step_dir, f"beam_k{k}")
                        os.makedirs(cand_dir, exist_ok=True)
                        rg_dir = os.path.join(cand_dir, "rg")
                        os.makedirs(rg_dir, exist_ok=True)
                        failures = [r for r in beam_rollout_results if not r.get("hard")]
                        rg_meta = {"n_failures": len(failures), "fallback": None}

                        def _rg_fallback(reason):
                            c = _propose_one(k)
                            if c is not None:
                                c["role"] = f"rg_fallback:{reason}"
                                c["rg"] = {**rg_meta, "fallback": reason}
                            return c

                        if len(failures) < 3:
                            return _rg_fallback("few_failures")

                        # ── comp 2: full LLM evidence triage over FAILED rollouts ──
                        cats = set(TRIAGE_KEEP) | set(TRIAGE_DOWNWEIGHT) | set(TRIAGE_EXCLUDE)
                        rows = [{
                            "id": str(r.get("id")),
                            "soft": round(float(r.get("soft", 0.0) or 0.0), 3),
                            "n_pass": r.get("n_pass"), "n_cases": r.get("n_cases"),
                            "n_turns": r.get("n_turns"),
                            "error": str(r.get("error", "") or "")[:300],
                        } for r in failures]
                        _sys = (
                            "You triage FAILED attempts so an optimizer can decide which "
                            "failures are worth learning a reusable skill from. Classify "
                            "EACH task into exactly one category:\n"
                            "- skill_gap: approach/logic wrong; a better procedure fixes it (LEARNABLE).\n"
                            "- format_error: answer/output format or final-answer extraction wrong (LEARNABLE).\n"
                            "- validation_gap: missed edge cases / partial pass; needs a checking habit (LEARNABLE).\n"
                            "- execution_lapse: a careless one-off slip, not a systematic gap.\n"
                            "- tool_timeout: timed out / ran out of turns / environment limit.\n"
                            "- ambiguous_task: the task itself is under-specified or unfair.\n"
                            "- data_issue: missing/corrupt input, no-solution, output-not-found.\n"
                            'Return ONLY JSON: {"labels": {"<id>": "<category>", ...}}.'
                        )
                        _usr = "## Failed tasks\n" + json.dumps(rows, ensure_ascii=False, indent=2)
                        labels: dict = {}
                        try:
                            from skillopt.model import chat_optimizer
                            from skillopt.utils import extract_json
                            _resp, _ = chat_optimizer(
                                system=_sys, user=_usr, max_completion_tokens=2048,
                                retries=3, stage="rg_triage",
                            )
                            _parsed = extract_json(_resp) or {}
                            _raw = _parsed.get("labels", _parsed) if isinstance(_parsed, dict) else {}
                            if isinstance(_raw, dict):
                                for _tid, _lab in _raw.items():
                                    _lab = str(_lab).strip().lower()
                                    labels[str(_tid)] = _lab if _lab in cats else "skill_gap"
                        except Exception as _e:  # noqa: BLE001
                            print(f"      [beam k={k}] rg triage failed ({_e}); keep-all")
                        for r in failures:  # unlabeled → skill_gap (keep; never silently drop)
                            labels.setdefault(str(r.get("id")), "skill_gap")
                        with open(os.path.join(rg_dir, "triage.json"), "w") as f:
                            json.dump(labels, f, ensure_ascii=False, indent=2)

                        routed = triage_route(labels)
                        rg_meta["triage_counts"] = {
                            b: len(routed[b]) for b in ("keep", "downweight", "exclude")
                        }
                        keep_ids, down_ids = routed["keep"], routed["downweight"]
                        evidence = [r for r in failures if str(r.get("id")) in keep_ids]
                        evidence += [r for r in failures if str(r.get("id")) in down_ids]
                        if not evidence:
                            return _rg_fallback("triage_empty")

                        # ── comp 3: rg_n_reflect-way reflection consensus ──────────
                        def _rg_sig(e):
                            op = str(e.get("op", "")).strip().lower()
                            tgt = str(e.get("target", "")).strip().lower()
                            return (op, tgt if tgt else str(e.get("content", "")).strip().lower()[:160])

                        reflect_edit_sets = []
                        for _r in range(rg_n_reflect):
                            _rdir = os.path.join(rg_dir, f"reflect{_r}")
                            os.makedirs(_rdir, exist_ok=True)
                            _raw_p = adapter.reflect(
                                evidence, current_skill, _rdir,
                                prediction_dir=beam_pred_dir,
                                patches_dir=os.path.join(_rdir, "patches"),
                                random_seed=seed_k + _r * 7919,
                                step_buffer_context=beam_step_buffer_context,
                                meta_skill_context=active_meta_skill,
                            )
                            _fp, _sp = _normalise_patches(_raw_p, update_mode=update_mode)
                            _edits = [e for p in _fp for e in get_payload_items(p, update_mode)]
                            reflect_edit_sets.append(_edits)

                        support = edit_support_counts(reflect_edit_sets, key=_rg_sig)
                        consensus = consensus_edits(
                            reflect_edit_sets, min_support=rg_min_support, key=_rg_sig,
                        )
                        _hist = {str(i): 0 for i in range(1, rg_n_reflect + 1)}
                        for _e, _c in support:
                            if 1 <= _c <= rg_n_reflect:
                                _hist[str(_c)] += 1
                        rg_meta["support_histogram"] = _hist
                        rg_meta["n_consensus"] = len(consensus)
                        with open(os.path.join(rg_dir, "consensus.json"), "w") as f:
                            json.dump({
                                "triage_counts": rg_meta["triage_counts"],
                                "support_histogram": _hist,
                                "n_consensus": len(consensus),
                                "support": [{"sig": list(_rg_sig(e)), "count": c} for e, c in support],
                            }, f, ensure_ascii=False, indent=2)
                        if not consensus:
                            return _rg_fallback("no_consensus")

                        # ── synthesize candidate = parent + consensus edits ────────
                        cons_patch = {payload_key(update_mode): consensus, "reasoning": "rg-consensus"}
                        ranked_k = rank_and_select(
                            current_skill, cons_patch, max_edits=edit_budget,
                            update_mode=update_mode, meta_skill_context=active_meta_skill,
                        )
                        with open(os.path.join(cand_dir, "ranked_edits.json"), "w") as f:
                            json.dump(ranked_k, f, ensure_ascii=False, indent=2)
                        ranked_items_k = get_payload_items(ranked_k, update_mode)
                        cand_skill_k, apply_report_k = apply_patch_with_report(current_skill, ranked_k)
                        with open(os.path.join(cand_dir, "candidate_skill.md"), "w") as f:
                            f.write(cand_skill_k)
                        if apply_report_k:
                            with open(os.path.join(cand_dir, "edit_apply_report.json"), "w") as f:
                                json.dump(apply_report_k, f, indent=2, ensure_ascii=False)
                        cand_hash_k = skill_hash(cand_skill_k)
                        print(
                            f"      [beam k={k}] role=rg_c1 seed={seed_k} "
                            f"failures={len(failures)} keep={len(keep_ids)} "
                            f"consensus={len(consensus)} ranked={len(ranked_items_k)} "
                            f"hash={cand_hash_k} len={len(cand_skill_k)}"
                        )
                        return {
                            "k": k, "role": "rg_c1", "skill": cand_skill_k, "hash": cand_hash_k,
                            "ranked_patch": ranked_k, "ranked_items": ranked_items_k,
                            "apply_report": apply_report_k, "n_merged": len(consensus),
                            "merge_dt": 0.0, "rg": rg_meta,
                        }

                    # K candidates concurrently; results come back in k order, so
                    # beam_cands (after dropping no-patch Nones) matches the serial
                    # order exactly → deterministic screen + winner + final skill.
                    # INVARIANT: the phase-① shared rollout above is a synchronous,
                    # blocking call that FULLY writes beam_pred_dir before this
                    # dispatch, so the K workers only READ a now-static predictions
                    # dir (read-read, no concurrent writer) → reflect's
                    # half-written-JSON retry stays dormant and the reflect input is
                    # byte-identical to serial. Do NOT move reflect to overlap a live
                    # rollout writer without turning that silent skip into a hard
                    # fail (else a dropped trajectory would silently change results).
                    if beam_proposal == "adaptive" and beam_width > 1:
                        # Adaptive dual-proposal: SEQUENTIAL — candidate 0 is the
                        # normal proposal; each later candidate is given the prior
                        # candidates' selected edits and asked for a complementary /
                        # contrasting revision (k=1 depends on k=0, so it cannot be
                        # parallelized like seed/structured).
                        _proposed = []
                        _prior_cands = []
                        for _k in range(beam_width):
                            _suffix = _beam_contrastive_suffix(_prior_cands) if _k > 0 else None
                            _c = _propose_one(_k, extra_suffix=_suffix)
                            _proposed.append(_c)
                            if _c is not None:
                                _prior_cands.append(_c)
                    elif beam_proposal == "train_ees" and beam_width > 1:
                        # candidate 0 = normal seed proposal; candidates >=1 = train-EES.
                        # candidate 0 first; each EES candidate's edit-group micro-eval is
                        # itself parallel across the key pool.
                        _proposed = [_propose_one(0)]
                        for _k in range(1, beam_width):
                            _proposed.append(_propose_train_ees(_k))
                    elif beam_proposal == "dual_evidence" and beam_width > 1:
                        # candidate 0 = official full-evidence proposal; candidate >=1 =
                        # SAME normal prompt on a PURE failure-focused evidence slice
                        # (n_hard hardest failures, no random padding) carved from the
                        # shared TRAIN rollout. Too few failures -> that candidate reverts
                        # to the normal full-evidence proposal (logged via fallback_reason).
                        # No role/suffix, no EES; D_sel acceptance unchanged.
                        from sage.curriculum import select_failure_evidence

                        _fail_ev, _de_info = select_failure_evidence(
                            beam_rollout_results,
                            n_hard=dual_evidence_n_hard,
                            n_random=dual_evidence_n_random,
                            seed=beam_batch_seed,
                        )
                        _c0 = _propose_one(0)
                        if _c0 is not None:
                            _c0["role"] = "dual_evidence_c0"
                        _proposed = [_c0]
                        for _k in range(1, beam_width):
                            _ck = (
                                _propose_one(_k)
                                if _fail_ev is None
                                else _propose_one(_k, evidence_k=_fail_ev)
                            )
                            if _ck is not None:
                                _ck["role"] = "dual_evidence_c1"
                                _ck["de_n_hard_actual"] = _de_info["n_hard_actual"]
                                _ck["de_fallback_reason"] = _de_info["fallback_reason"]
                            _proposed.append(_ck)
                    elif beam_proposal == "rg" and beam_width > 1:
                        # RG-SkillOpt: candidate 0 = plain proposal; candidate >=1 =
                        # comp 2 triage + comp 3 reflection consensus. The per-step
                        # comp 4 governor (at winner selection) decides best-of-K vs
                        # fall back to candidate 0.
                        _c0 = _propose_one(0)
                        if _c0 is not None:
                            _c0["role"] = "rg_c0"
                        _proposed = [_c0]
                        for _k in range(1, beam_width):
                            _proposed.append(_propose_rg(_k))
                    else:
                        _proposed = _run_rollouts_parallel(list(range(beam_width)), _propose_one)
                    beam_cands = [c for c in _proposed if c is not None]
                    total_merge_time = sum(c["merge_dt"] for c in beam_cands)
                    # extra-budget accounting: EES micro-eval rollouts are NEW train rollouts.
                    for _c in beam_cands:
                        target_train_rollouts += int(_c.get("ees", {}).get("n_micro_evals", 0) or 0)

                    proposal_wall_s = time.time() - t_phase
                    # NOTE: under parallelism reflect_s/aggregate_s are no longer a
                    # clean wall-clock split (per-candidate merge wall-times overlap).
                    # aggregate_s = SUM of per-candidate merge compute (not wall);
                    # proposal_wall_s = true wall-time of the whole parallel phase.
                    step_rec["timing"]["reflect_s"] = round(max(proposal_wall_s - total_merge_time, 0.0), 1)
                    step_rec["timing"]["aggregate_s"] = round(total_merge_time, 1)
                    step_rec["timing"]["select_s"] = 0.0
                    step_rec["timing"]["update_s"] = 0.0
                    step_rec["timing"]["proposal_wall_s"] = round(proposal_wall_s, 1)
                    step_rec["n_proposed"] = len(beam_cands)

                    # ── No candidate produced any patch/rewrite? Skip step ───
                    if not beam_cands:
                        step_rec["action"] = "skip_no_patches"
                        step_rec["current_score"] = current_score
                        step_rec["best_score"] = best_score
                        step_rec["best_step"] = best_step
                        step_rec["skill_len"] = len(current_skill)
                        step_rec["wall_time_s"] = round(time.time() - step_t0, 1)
                        history.append(step_rec)
                        _save_history(out_root, history)
                        _save_skill(out_root, global_step, current_skill)
                        _persist_runtime_state(global_step)
                        with open(os.path.join(step_dir, "step_record.json"), "w") as f:
                            json.dump(step_rec, f, indent=2, ensure_ascii=False)
                        print("    [skip] beam produced no usable candidates — skill unchanged")
                        continue

                    # ── SCREEN → survivors ───────────────────────────────────
                    # none: keep all (distinct by list position); hash: dedup by
                    # skill_hash; behavior: train-probe descriptor dedup;
                    # probe_topk: train-probe SCORE → keep top beam_screen_keep.
                    t_screen = time.time()
                    beam_n_probe_rollouts = 0
                    if beam_screen == "none":
                        survivors = list(beam_cands)
                    elif beam_screen == "hash":
                        survivors = []
                        seen_h: set[str] = set()
                        for c in beam_cands:
                            if c["hash"] in seen_h:
                                continue
                            seen_h.add(c["hash"])
                            survivors.append(c)
                    elif beam_screen == "probe_topk":
                        # Cheap train-probe SCORE screen (e.g. 8 → top-4): probe each
                        # candidate on beam_probe_n TRAIN items (never test), score by
                        # hard accuracy, keep the top beam_screen_keep (ties → lowest
                        # k); only survivors get the full sel-eval. n_proposed counts
                        # all K; n_screened = dropped; n_scored/effective_width = kept.
                        keep = min(beam_screen_keep, len(beam_cands))
                        probe_items = list(beam_train_env)[:beam_probe_n]

                        def _probe_score_one(c):
                            probe_dir = os.path.join(
                                step_dir, f"beam_k{c['k']}", "probe",
                            )
                            return compute_score(
                                adapter.rollout(probe_items, c["skill"], probe_dir)
                            )

                        probe_scored = _run_rollouts_parallel(beam_cands, _probe_score_one)
                        for c, (p_hard, p_soft) in zip(beam_cands, probe_scored):
                            target_probe_rollouts += len(probe_items)
                            c["probe_hard"] = p_hard
                            c["probe_soft"] = p_soft
                        beam_n_probe_rollouts = len(beam_cands) * len(probe_items)
                        # Top-keep by probe hard (ties → lowest k); survivors stay in
                        # proposal (k) order for deterministic downstream selection.
                        kept_ks = {
                            c["k"] for c in sorted(
                                beam_cands, key=lambda c: (-c["probe_hard"], c["k"]),
                            )[:keep]
                        }
                        survivors = [c for c in beam_cands if c["k"] in kept_ks]
                        for c in beam_cands:
                            print(
                                f"      [beam probe k={c['k']}] "
                                f"probe_hard={c['probe_hard']:.4f}"
                                f"{'  [KEPT]' if c['k'] in kept_ks else '  [screened]'}"
                            )
                    else:  # behavior
                        # Train-probe each candidate on beam_probe_n train items →
                        # trajectory descriptor → behavior-dedup (drop collisions).
                        # deduplicate_by_behavior keeps one representative per
                        # behavior cell/radius; we then map the kept skill_hashes
                        # back to candidates, walking beam_cands in proposal order
                        # so hash-identical candidates resolve to the lowest k.
                        probe_items = list(beam_train_env)[:beam_probe_n]
                        # Parallelize the K probe rollouts (each is API-bound and
                        # writes to its own beam_k{k}/probe dir). Descriptor
                        # assembly below stays serial in proposal order so the
                        # behavior-dedup result is deterministic.
                        def _probe_one(c):
                            probe_dir = os.path.join(step_dir, f"beam_k{c['k']}", "probe")
                            return adapter.rollout(probe_items, c["skill"], probe_dir)

                        probe_results_list = _run_rollouts_parallel(beam_cands, _probe_one)
                        bcs: list = []
                        for c, probe_results in zip(beam_cands, probe_results_list):
                            target_probe_rollouts += len(probe_results)
                            probe_pred_dir = os.path.join(
                                step_dir, f"beam_k{c['k']}", "probe", "predictions",
                            )
                            trajs = []
                            for r in probe_results:
                                code_path = os.path.join(
                                    probe_pred_dir, str(r.get("id", "")), "code.py",
                                )
                                code = ""
                                if os.path.exists(code_path):
                                    with open(code_path, encoding="utf-8") as cf:
                                        code = cf.read()
                                trajs.append({"code": code, "n_turns": r.get("n_turns", 1)})
                            d = _beam_descriptor(trajs) if trajs else None
                            b = d.b if d is not None else (0.0, 0.0)
                            cell = d.cell if d is not None else 0
                            bcs.append(BehaviorCandidate(skill=c["skill"], b=b, cell=cell))
                        kept_hashes = {
                            bc.skill_hash for bc in deduplicate_by_behavior(bcs, 0.0)
                        }
                        survivors = []
                        used_hashes: set[str] = set()
                        for c in beam_cands:
                            if c["hash"] in kept_hashes and c["hash"] not in used_hashes:
                                survivors.append(c)
                                used_hashes.add(c["hash"])
                        beam_n_probe_rollouts = len(beam_cands) * len(probe_items)

                    step_rec["n_screened"] = len(beam_cands) - len(survivors)
                    step_rec["timing"]["screen_s"] = round(time.time() - t_screen, 1)
                    print(
                        f"    [beam screen={beam_screen}] "
                        f"{len(beam_cands)} → {len(survivors)} survivors "
                        f"(dropped {step_rec['n_screened']})"
                    )

                    # ── SEL-EVAL survivors (reuse sel_cache by hash) ─────────
                    # Parallelize the survivor selection rollouts. Cache-misses are
                    # deduplicated by skill_hash (first-seen = lowest k, matching
                    # the serial loop's cache-fill order), evaluated concurrently,
                    # then the cache is filled single-threaded — no cache race, and
                    # target_sel_evals counts one per unique miss exactly as before.
                    t_phase = time.time()
                    miss_cands: list[dict] = []
                    seen_miss: set[str] = set()
                    for c in survivors:
                        h = c["hash"]
                        if h in sel_cache or h in seen_miss:
                            continue
                        seen_miss.add(h)
                        miss_cands.append(c)

                    sel_n = None
                    if miss_cands:
                        sel_env, sel_n = _build_eval_env(
                            split="valid_seen",
                            env_num=cfg["sel_env_num"],
                            seed=seed,
                        )

                        def _sel_one(c):
                            sel_eval_dir = os.path.join(
                                step_dir, f"beam_k{c['k']}", "selection_eval",
                            )
                            # Return RAW per-item results so the paired gate can
                            # cache per-item grades; the scalar score is derived
                            # below (identical to the prior compute_score path).
                            return adapter.rollout(sel_env, c["skill"], sel_eval_dir)

                        miss_results = _run_rollouts_parallel(miss_cands, _sel_one)
                        for c, results in zip(miss_cands, miss_results):
                            c_hard, c_soft = compute_score(results)
                            sel_cache[c["hash"]] = (c_hard, c_soft)
                            sel_per_item[c["hash"]] = _per_item_hard(results)
                            target_sel_evals += 1
                        print(
                            f"      [beam sel] evaluated {len(miss_cands)} unique "
                            f"candidate(s) in parallel (items={sel_n})"
                        )

                    scored: list[dict] = []
                    for c in survivors:
                        c_hard, c_soft = sel_cache[c["hash"]]
                        c["sel_hard"] = c_hard
                        c["sel_soft"] = c_soft
                        c["gate_score"] = select_gate_score(
                            c_hard, c_soft, gate_metric, gate_mixed_weight,
                        )
                        scored.append(c)
                        print(
                            f"      [beam sel k={c['k']}] hash={c['hash']} "
                            f"hard={c_hard:.4f}"
                        )

                    step_rec["n_scored"] = len(scored)
                    step_rec["effective_width"] = len(scored)
                    step_rec["timing"]["evaluate_s"] = round(time.time() - t_phase, 1)

                    # ── BEST survivor: mean gate-score, ties → lowest k ────
                    best_cand = min(
                        scored, key=lambda c: (-c["gate_score"], c["k"]),
                    )
                    # ── RG comp 4: per-step D_sel reliability governor ───────
                    # In rg mode, only trust best-of-K over candidate 0 when the
                    # D_sel reliably ranks the candidates THIS step; otherwise fall
                    # back to candidate 0 (the plain proposal). Selection-only — the
                    # strict acceptance gate below is unchanged.
                    if beam_proposal == "rg" and len(scored) >= 2:
                        from sage.rg import govern_selection
                        _rg_vecs = {str(c["k"]): (sel_per_item.get(c["hash"]) or {}) for c in scored}
                        if all(_rg_vecs.values()):
                            _rg_common = sorted(set.intersection(*[set(v) for v in _rg_vecs.values()]))
                        else:
                            _rg_common = []
                        if len(_rg_common) >= 2:
                            _rg_cand_results = {
                                kk: [vv[i] for i in _rg_common] for kk, vv in _rg_vecs.items()
                            }
                            _rg_allow = govern_selection(_rg_cand_results, seed=global_step)
                        else:
                            _rg_allow = False
                        _rg_gov = {
                            "allow_width": bool(_rg_allow),
                            "n_common": len(_rg_common),
                            "mean_k": best_cand["k"],
                        }
                        if not _rg_allow:
                            _rg_c0 = next((c for c in scored if c["k"] == 0), None)
                            if _rg_c0 is not None:
                                best_cand = _rg_c0
                            _rg_gov["fallback"] = "candidate0"
                        _rg_gov["selected_k"] = best_cand["k"]
                        _rg_c1 = next((c for c in scored if c["k"] == 1), None)
                        if _rg_c1 is not None and isinstance(_rg_c1.get("rg"), dict):
                            _rg_gov["candidate1"] = _rg_c1["rg"]
                            _rg_gov["candidate1_role"] = _rg_c1.get("role")
                        step_rec["rg_governor"] = _rg_gov
                    step_rec["winner_rank"] = best_cand["k"]
                    step_rec["beam"] = {
                        "n_proposed": step_rec["n_proposed"],
                        # behavior + probe_topk screens probe EVERY proposed candidate.
                        "n_probe_rollouts": beam_n_probe_rollouts,
                        "n_screened": step_rec["n_screened"],
                        "n_scored": step_rec["n_scored"],
                        "effective_width": step_rec["effective_width"],
                        "winner_rank": best_cand["k"],
                        "screen": beam_screen,
                        "width": beam_width,
                        "candidates": [
                            {
                                "k": c["k"],
                                "role": c.get("role", "seed"),
                                "hash": c["hash"],
                                "probe_hard": c.get("probe_hard"),
                                "sel_hard": c.get("sel_hard"),
                                "sel_soft": c.get("sel_soft"),
                                "gate_score": c.get("gate_score"),
                                "scored": "gate_score" in c,
                            }
                            for c in beam_cands
                        ],
                    }

                    # ── Bind the winner into the shared single-candidate vars ─
                    # so the EXISTING gate + downstream consume it as today.
                    candidate_skill = best_cand["skill"]
                    cand_hash = best_cand["hash"]
                    cand_hard = best_cand["sel_hard"]
                    cand_soft = best_cand["sel_soft"]
                    ranked_patch = best_cand["ranked_patch"]
                    ranked_items = best_cand["ranked_items"]
                    apply_report = best_cand["apply_report"]
                    n_edits_merged = best_cand["n_merged"]
                    n_edits_ranked = len(ranked_items)

                    step_rec["candidate_hash"] = cand_hash
                    step_rec["candidate_skill_len"] = len(candidate_skill)
                    step_rec["n_edits_merged"] = n_edits_merged
                    step_rec["n_edits_ranked"] = n_edits_ranked
                    step_rec["support_counts"] = [
                        item.get("support_count", 0)
                        for item in ranked_items if isinstance(item, dict)
                    ]
                    if apply_report:
                        step_rec["edit_apply_summary"] = {
                            "total": len(apply_report),
                            "applied": sum(
                                1 for row in apply_report
                                if str(row.get("status", "")).startswith("applied")
                            ),
                            "skipped": sum(
                                1 for row in apply_report
                                if str(row.get("status", "")).startswith("skipped")
                            ),
                            "errors": sum(
                                1 for row in apply_report if row.get("status") == "error"
                            ),
                        }
                    # Winner's candidate_skill.md at the step root (mirrors K=1 I/O).
                    with open(os.path.join(step_dir, "candidate_skill.md"), "w") as f:
                        f.write(candidate_skill)
                    step_rec["selection_hard"] = cand_hard
                    step_rec["selection_soft"] = cand_soft
                    print(
                        f"    [6/6 BEAM] winner k={best_cand['k']} "
                        f"hash={cand_hash} gate_score={best_cand['gate_score']:.4f} "
                        f"(effective_width={step_rec['effective_width']})"
                    )

                cand_gate_score = select_gate_score(
                    cand_hard, cand_soft, gate_metric, gate_mixed_weight,
                )
                # Scalar strict gate — ALWAYS computed: it is the active gate for
                # gate_select='strict' and the rawmean shadow for the paired modes
                # (instrumentation: what the strict gate WOULD have done this step).
                rawmean_gate = evaluate_gate(
                    candidate_skill=candidate_skill,
                    cand_hard=cand_hard,
                    current_skill=current_skill,
                    current_score=current_score,
                    best_skill=best_skill,
                    best_score=best_score,
                    best_step=best_step,
                    global_step=global_step,
                    cand_soft=cand_soft,
                    metric=gate_metric,
                    mixed_weight=gate_mixed_weight,
                )
                gate = rawmean_gate
                gate_diag: dict = {
                    "mode": gate_select,
                    "rawmean_action": rawmean_gate.action,
                }
                if gate_select in {"paired", "paired_sig"}:
                    cand_items = sel_per_item.get(cand_hash)
                    cur_items = sel_per_item.get(skill_hash(current_skill))
                    best_items = sel_per_item.get(skill_hash(best_skill))
                    if cand_items and cur_items and best_items:
                        from sage.evidence import paired_gate_action
                        paired_action, paired_diag = paired_gate_action(
                            cand_items, cur_items, best_items,
                            require_significant=(gate_select == "paired_sig"),
                            alpha=sage_alpha,
                        )
                        gate = gate_result_for_action(
                            paired_action,
                            candidate_skill=candidate_skill,
                            cand_score=cand_gate_score,
                            current_skill=current_skill,
                            current_score=current_score,
                            best_skill=best_skill,
                            best_score=best_score,
                            best_step=best_step,
                            global_step=global_step,
                        )
                        gate_diag.update(paired_diag)
                    else:
                        # Per-item grades unavailable (e.g. resume from history):
                        # keep the strict decision this step, record the fallback.
                        gate_diag["fallback"] = "missing_per_item_strict"
                elif gate_select == "sage":
                    # Lever-2 L3 regression-aware gate — mirrors the paired branch but
                    # uses sage.gate (asymmetric lam + regression rate cap). Same per-item
                    # D_sel cache; never touches D_test.
                    cand_items = sel_per_item.get(cand_hash)
                    cur_items = sel_per_item.get(skill_hash(current_skill))
                    best_items = sel_per_item.get(skill_hash(best_skill))
                    if cand_items and cur_items and best_items:
                        from sage.gate import sage_gate_action
                        regression_action, regression_diag = sage_gate_action(
                            cand_items, cur_items, best_items,
                            lam=sage_loss_weight, tau=sage_regression_tau, alpha=sage_alpha,
                        )
                        gate = gate_result_for_action(
                            regression_action,
                            candidate_skill=candidate_skill,
                            cand_score=cand_gate_score,
                            current_skill=current_skill,
                            current_score=current_score,
                            best_skill=best_skill,
                            best_score=best_score,
                            best_step=best_step,
                            global_step=global_step,
                        )
                        gate_diag.update(regression_diag)
                    else:
                        print(
                            "    [gate regression] per-item D_sel unavailable "
                            "-> strict fallback this step"
                        )
                        gate_diag["fallback"] = "missing_per_item_strict"
                gate_diag["pairgate_action"] = gate.action
                gate_diag["flip"] = (
                    ("accept" in rawmean_gate.action) != ("accept" in gate.action)
                )
                step_rec["gate_metric"] = gate_metric
                step_rec["gate_select"] = gate_diag
                step_rec["candidate_gate_score"] = cand_gate_score
                step_rec["action"] = gate.action
                prev_current = current_score
                prev_best = best_score
                current_skill = gate.current_skill
                current_score = gate.current_score
                best_skill = gate.best_skill
                best_score = gate.best_score
                best_step = gate.best_step
                if gate.action in {"accept", "accept_new_best"}:
                    current_origin = f"step_{global_step:04d}"
                if gate.action == "accept_new_best":
                    best_origin = current_origin

                if gate_metric == "hard":
                    score_label = f"hard={cand_hard:.4f}"
                elif gate_metric == "soft":
                    score_label = f"soft={cand_soft:.4f}"
                else:
                    score_label = (
                        f"mixed[w={gate_mixed_weight}]={cand_gate_score:.4f} "
                        f"(hard={cand_hard:.4f} soft={cand_soft:.4f})"
                    )
                if gate.action == "accept_new_best":
                    print(
                        f"    [6/6 EVALUATE] ACCEPT (new best) "
                        f"{score_label} > prev best {prev_best:.4f}"
                    )
                elif gate.action == "accept":
                    print(
                        f"    [6/6 EVALUATE] ACCEPT "
                        f"{score_label} > current={prev_current:.4f}"
                    )
                else:
                    print(
                        f"    [6/6 EVALUATE] REJECT "
                        f"{score_label} <= current={current_score:.4f}"
                    )

                step_rec["timing"]["evaluate_s"] = round(time.time() - t_phase, 1)

                # ── Step buffer: unified failure patterns + rejected edits ─
                action = step_rec.get("action", "unknown")
                n_total = len(all_rollout_results) or 1
                n_fail = sum(1 for r in all_rollout_results if not r.get("hard") or float(r.get("hard", 0)) < 1e-9)
                failure_patterns = _extract_failure_patterns(
                    all_rollout_results, step_dir,
                )

                buf_entry: dict = {
                    "step": global_step,
                    "action": action,
                    "n_total": n_total,
                    "n_fail": n_fail,
                    "failure_patterns": failure_patterns,
                }

                # Attach rejected edits when the step was rejected
                if "reject" in action and ranked_patch:
                    rejected_edits = [
                        short_item_summary(item, update_mode)
                        for item in ranked_items
                        if isinstance(item, dict)
                    ]
                    buf_entry["score_before"] = current_score
                    buf_entry["score_after"] = cand_gate_score
                    buf_entry["rejected_edits"] = rejected_edits

                step_buffer.append(buf_entry)

                # Persist step digest for step buffer context
                digest_path = os.path.join(step_dir, "trajectory_digest.json")
                with open(digest_path, "w") as f:
                    json.dump(buf_entry, f, indent=2, ensure_ascii=False)

                # ── Token snapshot ───────────────────────────────────────
                tokens_after = get_token_summary()
                step_tokens: dict = {}
                for stage in tokens_after:
                    if stage == "_total":
                        continue
                    after = tokens_after[stage]
                    before = tokens_before.get(stage, {})
                    step_tokens[stage] = {
                        "calls": after.get("calls", 0) - before.get("calls", 0),
                        "prompt_tokens": after.get("prompt_tokens", 0)
                        - before.get("prompt_tokens", 0),
                        "completion_tokens": after.get("completion_tokens", 0)
                        - before.get("completion_tokens", 0),
                    }
                step_rec["tokens"] = step_tokens

                # ── Save state ───────────────────────────────────────────
                step_rec["current_score"] = current_score
                step_rec["best_score"] = best_score
                step_rec["best_step"] = best_step
                step_rec["current_origin"] = current_origin
                step_rec["best_origin"] = best_origin
                step_rec["skill_len"] = len(current_skill)
                step_rec["wall_time_s"] = round(time.time() - step_t0, 1)

                _save_skill(out_root, global_step, current_skill)
                with open(os.path.join(out_root, "best_skill.md"), "w") as f:
                    f.write(best_skill)
                history.append(step_rec)
                _save_history(out_root, history)
                _persist_runtime_state(global_step)
                with open(os.path.join(step_dir, "step_record.json"), "w") as f:
                    json.dump(step_rec, f, indent=2, ensure_ascii=False)

                # ── EES event log (train_ees mode only) ──────────────────
                if beam_proposal == "train_ees":
                    _ev_ees = next(
                        (c for c in beam_cands if str(c.get("role", "")).startswith("train_ees")),
                        None,
                    )
                    if _ev_ees is not None:
                        _ev_c0 = next((c for c in beam_cands if c is not _ev_ees), None)
                        _ed = _ev_ees.get("ees", {})
                        _accepted = gate.action in {"accept", "accept_new_best"}
                        _ev = {
                            "step": global_step, "epoch": epoch,
                            "parent_hash": _ed.get("parent_hash"),
                            "candidate0_hash": _ev_c0.get("hash") if _ev_c0 else None,
                            "candidate1_hash": _ev_ees.get("hash"),
                            "selected_candidate": (
                                "ees" if str(best_cand.get("role", "")).startswith("train_ees")
                                else "normal"
                            ),
                            "edit_group_ids": _ed.get("selected_group_idxs"),
                            "fix_count": _ed.get("fix"),
                            "regression_count": _ed.get("reg"),
                            "net_gain": _ed.get("net"),
                            "micro_score": _ed.get("score"),
                            "fallback": _ed.get("fallback"),
                            "n_micro_evals": _ed.get("n_micro_evals"),
                            "micro_ids": _ed.get("micro_ids"),
                            "D_sel_score_candidate0": _ev_c0.get("sel_hard") if _ev_c0 else None,
                            "D_sel_score_candidate1": _ev_ees.get("sel_hard"),
                            "accepted": _accepted,
                            "accepted_candidate_type": (
                                str(best_cand.get("role")) if _accepted else None
                            ),
                            "final_best_hash_after_step": skill_hash(best_skill),
                        }
                        with open(os.path.join(out_root, "ees_events.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps(_ev, ensure_ascii=False) + "\n")

                # ── Dual-evidence event log (dual_evidence mode only) ────────
                if beam_proposal == "dual_evidence":
                    _de_c0 = next(
                        (c for c in beam_cands if str(c.get("role", "")) == "dual_evidence_c0"),
                        None,
                    )
                    _de_c1 = next(
                        (c for c in beam_cands if str(c.get("role", "")) == "dual_evidence_c1"),
                        None,
                    )
                    _accepted = gate.action in {"accept", "accept_new_best"}
                    _failed_ids = [
                        str(r.get("id")) for r in beam_rollout_results if not r.get("hard")
                    ]
                    _de = {
                        "step": global_step,
                        "epoch": epoch,
                        "candidate0_hash": _de_c0.get("hash") if _de_c0 else None,
                        "candidate1_hash": _de_c1.get("hash") if _de_c1 else None,
                        "candidate0_sel": _de_c0.get("sel_hard") if _de_c0 else None,
                        "candidate1_sel": _de_c1.get("sel_hard") if _de_c1 else None,
                        "candidate1_n_hard_actual": _de_c1.get("de_n_hard_actual") if _de_c1 else None,
                        "candidate1_fallback_reason": _de_c1.get("de_fallback_reason") if _de_c1 else None,
                        "selected_candidate_type": (
                            str(best_cand.get("role")) if best_cand else None
                        ),
                        "accepted": _accepted,
                        "accepted_candidate_type": (
                            str(best_cand.get("role")) if _accepted else None
                        ),
                        "n_hard": dual_evidence_n_hard,
                        "n_random": dual_evidence_n_random,
                        "n_failed_in_rollout": len(_failed_ids),
                        "hard_pool_ids": _failed_ids,
                        "final_best_hash_after_step": skill_hash(best_skill),
                    }
                    with open(os.path.join(out_root, "dual_evidence_events.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(_de, ensure_ascii=False) + "\n")

                timing = step_rec["timing"]
                print(
                    f"\n  [STEP {global_step} done] "
                    f"epoch={epoch} action={step_rec['action']} "
                    f"current={current_score:.4f} best={best_score:.4f} "
                    f"dt={step_rec['wall_time_s']}s\n"
                    f"    timing: rollout={timing.get('rollout_s',0)}s "
                    f"reflect={timing.get('reflect_s',0)}s "
                    f"aggregate={timing.get('aggregate_s',0)}s "
                    f"select={timing.get('select_s',0)}s "
                    f"evaluate={timing.get('evaluate_s',0)}s"
                )

            epoch_last_step_skill = current_skill
            epoch_comparison_pairs: list[dict] | None = None

            # ── SLOW UPDATE (end of epoch) ──────────────────────────────
            use_slow = cfg.get("use_slow_update", False)
            if use_slow:
                slow_dir = os.path.join(out_root, "slow_update", f"epoch_{epoch:02d}")
                slow_done_path = os.path.join(slow_dir, "slow_result.json")

                if os.path.exists(slow_done_path):
                    # Resume support
                    print(
                        f"\n  [SLOW UPDATE epoch {epoch}] "
                        f"resumed — already done"
                    )
                    with open(slow_done_path) as f:
                        slow_saved = json.load(f)
                    comparison_path = os.path.join(slow_dir, "comparison_pairs.json")
                    if os.path.exists(comparison_path):
                        try:
                            with open(comparison_path) as f:
                                epoch_comparison_pairs = json.load(f)
                        except Exception:
                            epoch_comparison_pairs = None
                    if (
                        slow_saved.get("slow_update_content")
                        and epoch >= 2
                    ):
                        action = slow_saved.get("action")
                        if slow_gate_with_selection:
                            # Gated mode (follow SkillReflection): re-apply the
                            # guidance to current_skill only when it was accepted.
                            if action in {"accept", "accept_new_best"}:
                                current_skill = replace_slow_update_field(
                                    current_skill,
                                    slow_saved["slow_update_content"],
                                )
                        elif action in {
                            "accept", "accept_new_best", "force_accept",
                        }:
                            # Force-accept mode: re-apply to both current & best.
                            current_skill = replace_slow_update_field(
                                current_skill, slow_saved["slow_update_content"],
                            )
                            best_skill = replace_slow_update_field(
                                best_skill, slow_saved["slow_update_content"],
                            )
                elif epoch == 1:
                    # Epoch 1: inject empty placeholder
                    os.makedirs(slow_dir, exist_ok=True)
                    current_skill = inject_empty_slow_update_field(current_skill)
                    current_origin = f"slow_update_placeholder_epoch_{epoch:02d}"
                    _save_skill(out_root, global_step, current_skill)
                    with open(os.path.join(out_root, "best_skill.md"), "w") as f:
                        f.write(best_skill if best_score > current_score else current_skill)
                    with open(slow_done_path, "w") as f:
                        json.dump({"action": "inject_placeholder", "epoch": epoch}, f, indent=2)
                    _persist_runtime_state(global_step)
                    print(
                        f"\n  [SLOW UPDATE epoch {epoch}] "
                        f"injected empty placeholder"
                    )
                else:
                    # Epoch 2+: longitudinal comparison
                    os.makedirs(slow_dir, exist_ok=True)
                    print(
                        f"\n  {'='*60}\n"
                        f"  SLOW UPDATE — Epoch {epoch} "
                        f"(comparing epoch {epoch-1} vs {epoch})\n"
                        f"  {'='*60}"
                    )

                    # 1. Get skill from last step of previous epoch
                    prev_epoch_records = [
                        h for h in history if h.get("epoch") == epoch - 1
                    ]
                    prev_epoch_last_step = prev_epoch_records[-1]["step"]
                    prev_skill = _load_skill(out_root, prev_epoch_last_step)

                    # 2. Sample items from train set
                    slow_n = cfg.get("slow_update_samples", 20)
                    slow_seed = seed + epoch * 2000
                    if dataloader is not None:
                        slow_batch = dataloader.build_train_batch(
                            batch_size=slow_n,
                            seed=slow_seed,
                            out_root=out_root,
                        )
                        slow_env = adapter.build_env_from_batch(
                            slow_batch, out_root=out_root,
                        )
                    else:
                        slow_env = adapter.build_train_env(
                            batch_size=slow_n,
                            seed=slow_seed,
                            out_root=out_root,
                        )
                    slow_items = list(slow_env) if hasattr(slow_env, "__iter__") else slow_env
                    print(f"    [slow update] sampled {len(slow_items)} train items (seed={slow_seed})")

                    # 3. Rollout with both skills
                    t_slow = time.time()
                    prev_rollout_dir = os.path.join(slow_dir, "rollout_prev")
                    curr_rollout_dir = os.path.join(slow_dir, "rollout_curr")
                    # Behavior-preserving parallelization (acceleration branch):
                    # the prev/curr slow-update rollouts are independent (different
                    # skills, separate out dirs, shared read-only slow_env) → run
                    # them concurrently. Returned in input order [prev, curr].
                    results_prev, results_curr = _run_rollouts_parallel(
                        [(prev_skill, prev_rollout_dir), (current_skill, curr_rollout_dir)],
                        lambda p: adapter.rollout(slow_env, p[0], p[1]),
                    )

                    prev_hard, _ = compute_score(results_prev)
                    curr_hard, _ = compute_score(results_curr)
                    print(
                        f"    [slow update] prev epoch hard={prev_hard:.4f}  "
                        f"curr epoch hard={curr_hard:.4f}"
                    )

                    # 4. Build and save structured comparison pairs
                    comparison_pairs, all_comparison_pairs = _build_longitudinal_pairs(
                        adapter=adapter,
                        dataloader=dataloader,
                        prev_skill=prev_skill,
                        curr_skill=current_skill,
                        initial_items=slow_items,
                        initial_prev_results=results_prev,
                        initial_curr_results=results_curr,
                        prev_rollout_dir=prev_rollout_dir,
                        curr_rollout_dir=curr_rollout_dir,
                        policy=longitudinal_pair_policy,
                        target_n=slow_n,
                        seed=slow_seed,
                        out_root=out_root,
                    )
                    epoch_comparison_pairs = comparison_pairs
                    if all_comparison_pairs is not comparison_pairs:
                        save_comparison_pairs(
                            all_comparison_pairs,
                            os.path.join(slow_dir, "comparison_pairs_all.json"),
                        )
                    save_comparison_pairs(
                        comparison_pairs,
                        os.path.join(slow_dir, "comparison_pairs.json"),
                    )
                    n_regressed = sum(1 for p in comparison_pairs if p["category"] == "regressed")
                    n_improved = sum(1 for p in comparison_pairs if p["category"] == "improved")
                    n_persist = sum(1 for p in comparison_pairs if p["category"] == "persistent_fail")
                    n_stable = sum(1 for p in comparison_pairs if p["category"] == "stable_success")
                    print(
                        f"    [slow update] comparison: "
                        f"regressed={n_regressed} improved={n_improved} "
                        f"persistent_fail={n_persist} stable_success={n_stable} "
                        f"policy={longitudinal_pair_policy} "
                        f"kept={len(comparison_pairs)}/{len(all_comparison_pairs)}"
                    )

                    # 5. Extract previous slow update guidance for reflection
                    existing_guidance = extract_slow_update_field(current_skill)

                    # 6. Optimizer analysis (with reflection on previous guidance)
                    slow_result = run_slow_update(
                        current_skill,
                        results_prev,
                        results_curr,
                        slow_items,
                        prev_skill=prev_skill,
                        prev_slow_update_content=existing_guidance,
                        prev_rollout_dir=prev_rollout_dir,
                        curr_rollout_dir=curr_rollout_dir,
                        comparison_pairs=comparison_pairs,
                    )
                    slow_time = round(time.time() - t_slow, 1)

                    if slow_result and slow_result.get("slow_update_content"):
                        slow_candidate = replace_slow_update_field(
                            current_skill, slow_result["slow_update_content"],
                        )
                        slow_candidate_hash = skill_hash(slow_candidate)
                        with open(os.path.join(slow_dir, "candidate_skill.md"), "w") as f:
                            f.write(slow_candidate)
                        slow_result["time_s"] = slow_time
                        slow_result["prev_hard"] = prev_hard
                        slow_result["curr_hard"] = curr_hard
                        slow_result["candidate_hash"] = slow_candidate_hash
                        slow_result["update_origin"] = "slow_update_momentum"
                        slow_result["update_target"] = (
                            "Address longitudinal regressions and persistent failures "
                            "observed across adjacent epochs."
                        )

                        # Slow update acceptance — two modes selected via
                        # `optimizer.slow_update_gate_with_selection`.
                        if slow_gate_with_selection:
                            # ── Gated mode (follow SkillReflection) ──────────
                            # Evaluate the slow-update candidate on the
                            # selection set and accept/reject via the same
                            # validation gate used for step-level updates.
                            if slow_candidate_hash in sel_cache:
                                slow_sel_hard, slow_sel_soft = sel_cache[
                                    slow_candidate_hash
                                ]
                                print(
                                    f"    [slow gate] cache hit: "
                                    f"hard={slow_sel_hard:.4f}"
                                )
                            else:
                                sel_env, sel_n = _build_eval_env(
                                    split="valid_seen",
                                    env_num=cfg["sel_env_num"],
                                    seed=seed,
                                )
                                print(f"    [slow gate] selection items={sel_n}")
                                slow_eval_dir = os.path.join(
                                    slow_dir, "selection_eval",
                                )
                                slow_eval_results = adapter.rollout(
                                    sel_env, slow_candidate, slow_eval_dir,
                                )
                                slow_sel_hard, slow_sel_soft = compute_score(
                                    slow_eval_results
                                )
                                sel_cache[slow_candidate_hash] = (
                                    slow_sel_hard, slow_sel_soft,
                                )
                                # Lever-2 L3: keep sel_per_item in sync with
                                # sel_cache so the regression/paired gate fires
                                # instead of falling back after a slow update.
                                # Results already in hand; never touches D_test.
                                sel_per_item[slow_candidate_hash] = _per_item_hard(
                                    slow_eval_results
                                )

                            slow_gate = evaluate_gate(
                                candidate_skill=slow_candidate,
                                cand_hard=slow_sel_hard,
                                current_skill=current_skill,
                                current_score=current_score,
                                best_skill=best_skill,
                                best_score=best_score,
                                best_step=best_step,
                                global_step=global_step,
                                cand_soft=slow_sel_soft,
                                metric=gate_metric,
                                mixed_weight=gate_mixed_weight,
                            )
                            slow_result["selection_hard"] = slow_sel_hard
                            slow_result["selection_soft"] = slow_sel_soft
                            slow_result["action"] = slow_gate.action
                            prev_current = current_score
                            prev_best = best_score
                            current_skill = slow_gate.current_skill
                            current_score = slow_gate.current_score
                            best_skill = slow_gate.best_skill
                            best_score = slow_gate.best_score
                            best_step = slow_gate.best_step
                            if slow_gate.action in {"accept", "accept_new_best"}:
                                current_origin = (
                                    f"slow_update_epoch_{epoch:02d}"
                                )
                            if slow_gate.action == "accept_new_best":
                                best_origin = current_origin
                                print(
                                    f"    [slow gate] ACCEPT (new best) "
                                    f"hard={slow_sel_hard:.4f} > "
                                    f"prev best {prev_best:.4f}"
                                )
                            elif slow_gate.action == "accept":
                                print(
                                    f"    [slow gate] ACCEPT "
                                    f"hard={slow_sel_hard:.4f} > "
                                    f"current={prev_current:.4f}"
                                )
                            else:
                                print(
                                    f"    [slow gate] REJECT "
                                    f"hard={slow_sel_hard:.4f} <= "
                                    f"current={current_score:.4f}"
                                )
                            print(
                                f"    [slow update] guidance written "
                                f"({len(slow_result['slow_update_content'])} "
                                f"chars), {slow_time}s"
                            )
                        else:
                            # ── Force-accept mode (default) ──────────────────
                            # The epoch-level longitudinal guidance is injected
                            # into both current_skill and best_skill
                            # unconditionally — it must not be gated by
                            # step-level selection scores.
                            slow_content = slow_result["slow_update_content"]
                            _slow_prev_cur_h = skill_hash(current_skill)
                            _slow_prev_best_h = skill_hash(best_skill)
                            current_skill = replace_slow_update_field(
                                current_skill, slow_content,
                            )
                            best_skill = replace_slow_update_field(
                                best_skill, slow_content,
                            )
                            # Update caches so downstream steps use the
                            # slow-update-injected skill for hashing.
                            slow_candidate_hash = skill_hash(current_skill)
                            sel_cache[slow_candidate_hash] = (current_score, 0.0)
                            # Lever-2 L3: keep sel_per_item in sync so the
                            # regression/paired gate does not fall back after a slow
                            # update. Force-accept assumes the injected guidance
                            # does not change selection behavior (it carries the
                            # scalar score forward); carry the per-item D_sel
                            # grades forward under the same assumption.
                            _slow_new_best_h = skill_hash(best_skill)
                            if _slow_prev_cur_h in sel_per_item:
                                sel_per_item[slow_candidate_hash] = sel_per_item[
                                    _slow_prev_cur_h
                                ]
                            if (
                                _slow_prev_best_h in sel_per_item
                                and _slow_new_best_h not in sel_per_item
                            ):
                                sel_per_item[_slow_new_best_h] = sel_per_item[
                                    _slow_prev_best_h
                                ]

                            slow_result["action"] = "force_accept"
                            current_origin = f"slow_update_epoch_{epoch:02d}"

                            print(
                                f"    [slow update] force-injected into "
                                f"current & best "
                                f"({len(slow_content)} chars), "
                                f"{slow_time}s"
                            )
                    else:
                        slow_result = slow_result or {}
                        slow_result["action"] = "no_content"
                        slow_result["time_s"] = slow_time
                        print(
                            f"    [slow update] no guidance produced, "
                            f"{slow_time}s"
                        )

                    # 5. Save
                    with open(slow_done_path, "w") as f:
                        json.dump(slow_result, f, indent=2, ensure_ascii=False)
                    _save_skill(out_root, global_step, current_skill)
                    with open(os.path.join(out_root, "best_skill.md"), "w") as f:
                        f.write(best_skill)
                    _persist_runtime_state(global_step)

                    print(
                        f"\n  [SLOW UPDATE epoch {epoch} done] "
                        f"current={current_score:.4f} best={best_score:.4f}"
                    )

            # ── META SKILL (end of epoch, optimizer-side memory) ─────────
            use_meta_skill = cfg.get("use_meta_skill", False)
            if use_meta_skill:
                meta_skill_dir = os.path.join(out_root, "meta_skill", f"epoch_{epoch:02d}")
                meta_skill_done_path = os.path.join(meta_skill_dir, "meta_skill_result.json")
                os.makedirs(meta_skill_dir, exist_ok=True)

                if os.path.exists(meta_skill_done_path):
                    print(f"\n  [META SKILL epoch {epoch}] resumed — already done")
                elif epoch == 1:
                    with open(meta_skill_done_path, "w") as f:
                        json.dump(
                            {"action": "skip_first_epoch", "epoch": epoch},
                            f, indent=2, ensure_ascii=False,
                        )
                    print(f"\n  [META SKILL epoch {epoch}] skipped — first epoch")
                else:
                    print(
                        f"\n  {'='*60}\n"
                        f"  META SKILL — Epoch {epoch} "
                        f"(optimizer memory from epoch {epoch-1} vs {epoch})\n"
                        f"  {'='*60}"
                    )

                    prev_epoch_records = [h for h in history if h.get("epoch") == epoch - 1]
                    prev_epoch_last_step = prev_epoch_records[-1]["step"]
                    prev_skill = _load_skill(out_root, prev_epoch_last_step)
                    prev_meta_skill = _load_meta_skill_content(out_root, epoch - 1)

                    if epoch_comparison_pairs is None:
                        meta_n = cfg.get("slow_update_samples", 20)
                        meta_seed = seed + epoch * 2000
                        if dataloader is not None:
                            meta_batch = dataloader.build_train_batch(
                                batch_size=meta_n,
                                seed=meta_seed,
                                out_root=out_root,
                            )
                            meta_env = adapter.build_env_from_batch(
                                meta_batch, out_root=out_root,
                            )
                        else:
                            meta_env = adapter.build_train_env(
                                batch_size=meta_n,
                                seed=meta_seed,
                                out_root=out_root,
                            )
                        meta_items = list(meta_env) if hasattr(meta_env, "__iter__") else meta_env
                        prev_rollout_dir = os.path.join(meta_skill_dir, "rollout_prev")
                        curr_rollout_dir = os.path.join(meta_skill_dir, "rollout_curr")
                        results_prev = adapter.rollout(meta_env, prev_skill, prev_rollout_dir)
                        results_curr = adapter.rollout(meta_env, epoch_last_step_skill, curr_rollout_dir)
                        epoch_comparison_pairs, all_meta_comparison_pairs = _build_longitudinal_pairs(
                            adapter=adapter,
                            dataloader=dataloader,
                            prev_skill=prev_skill,
                            curr_skill=epoch_last_step_skill,
                            initial_items=meta_items,
                            initial_prev_results=results_prev,
                            initial_curr_results=results_curr,
                            prev_rollout_dir=prev_rollout_dir,
                            curr_rollout_dir=curr_rollout_dir,
                            policy=longitudinal_pair_policy,
                            target_n=meta_n,
                            seed=meta_seed,
                            out_root=out_root,
                        )
                        if all_meta_comparison_pairs is not epoch_comparison_pairs:
                            save_comparison_pairs(
                                all_meta_comparison_pairs,
                                os.path.join(meta_skill_dir, "comparison_pairs_all.json"),
                            )
                        save_comparison_pairs(
                            epoch_comparison_pairs,
                            os.path.join(meta_skill_dir, "comparison_pairs.json"),
                        )
                        meta_counts = _pair_category_counts(epoch_comparison_pairs)
                        print(
                            f"    [meta skill] comparison: "
                            f"regressed={meta_counts.get('regressed', 0)} "
                            f"improved={meta_counts.get('improved', 0)} "
                            f"persistent_fail={meta_counts.get('persistent_fail', 0)} "
                            f"stable_success={meta_counts.get('stable_success', 0)} "
                            f"policy={longitudinal_pair_policy} "
                            f"kept={len(epoch_comparison_pairs)}/{len(all_meta_comparison_pairs)}"
                        )

                    t_meta_skill = time.time()
                    meta_skill_result = run_meta_skill(
                        prev_skill=prev_skill,
                        curr_skill=epoch_last_step_skill,
                        comparison_pairs=epoch_comparison_pairs or [],
                        prev_meta_skill_content=prev_meta_skill,
                    )
                    meta_skill_time = round(time.time() - t_meta_skill, 1)

                    if meta_skill_result and meta_skill_result.get("meta_skill_content"):
                        meta_skill_result["time_s"] = meta_skill_time
                        meta_skill_result["action"] = "write_meta_skill"
                        print(
                            f"    [meta skill] memory written "
                            f"({len(meta_skill_result['meta_skill_content'])} chars), "
                            f"{meta_skill_time}s"
                        )
                    else:
                        meta_skill_result = meta_skill_result or {}
                        meta_skill_result["time_s"] = meta_skill_time
                        meta_skill_result["action"] = "no_content"
                        print(f"    [meta skill] no memory produced, {meta_skill_time}s")

                    with open(meta_skill_done_path, "w") as f:
                        json.dump(meta_skill_result, f, indent=2, ensure_ascii=False)

        # ── Save best skill ──────────────────────────────────────────────
        with open(os.path.join(out_root, "best_skill.md"), "w") as f:
            f.write(best_skill)
        _persist_runtime_state(global_step)
        print(
            f"\n  [done] best skill from step {best_step}, "
            f"score={best_score:.4f}"
        )

        # ── Final test evaluation (valid_unseen) ─────────────────────────
        baseline_test_hard = None
        baseline_test_soft = None
        test_hard = None
        test_soft = None

        if cfg["eval_test"]:
            task_types = adapter.get_task_types()

            # Baseline: S_0 on test set (valid_unseen)
            print(f"\n{'='*60}")
            print("  BASELINE TEST — evaluate initial skill on Test set (valid_unseen)")
            print(f"{'='*60}")
            test_env, test_n = _build_eval_env(
                split="valid_unseen",
                env_num=cfg["test_env_num"],
                seed=seed,
            )
            print(f"  Test items: {test_n}")
            baseline_test_dir = os.path.join(out_root, "test_eval_baseline")
            test_dir = os.path.join(out_root, "test_eval")
            # Behavior-preserving parallelization (acceleration branch, 2nd patch):
            # the two final 280-test rollouts (baseline skill_init vs best_skill)
            # are independent — different skills, separate out dirs, shared
            # read-only test env (valid_unseen is built identically for both) →
            # run them concurrently. Returned in input order [baseline, best].
            print("  [final test] running baseline + best 280-test rollouts in parallel")
            baseline_test_results, test_results = _run_rollouts_parallel(
                [(skill_init, baseline_test_dir), (best_skill, test_dir)],
                lambda p: adapter.rollout(test_env, p[0], p[1]),
            )
            target_test_evals += 2
            baseline_test_hard, baseline_test_soft = compute_score(baseline_test_results)
            baseline_buckets = _compute_task_type_buckets(baseline_test_results, task_types)
            print("\n  === Baseline Test Results (S_0) ===")
            for task_type in task_types + ["overall"]:
                b = baseline_buckets.get(task_type, {"total": 0, "hard": 0})
                t = max(b["total"], 1)
                print(
                    f"    {task_type:<40s}: "
                    f"hard={b['hard']}/{b['total']}={b['hard']/t:.4f}"
                )
            with open(os.path.join(baseline_test_dir, "summary.json"), "w") as f:
                json.dump(
                    {
                        k: {
                            "total": b["total"],
                            "hard_acc": b["hard"] / max(b["total"], 1),
                        }
                        for k, b in baseline_buckets.items()
                    },
                    f, indent=2, ensure_ascii=False,
                )

            # Best skill on test set
            print(f"\n{'='*60}")
            print("  BEST SKILL TEST — evaluate best skill on Test set (valid_unseen)")
            print(f"{'='*60}")
            # (best-skill 280-test rollout already ran in parallel with the
            # baseline rollout above; test_dir / test_results are bound there.)
            test_hard, test_soft = compute_score(test_results)
            best_buckets = _compute_task_type_buckets(test_results, task_types)
            print("\n  === Best Skill Test Results ===")
            for task_type in task_types + ["overall"]:
                b = best_buckets.get(task_type, {"total": 0, "hard": 0})
                t = max(b["total"], 1)
                print(
                    f"    {task_type:<40s}: "
                    f"hard={b['hard']}/{b['total']}={b['hard']/t:.4f}"
                )
            with open(os.path.join(test_dir, "summary.json"), "w") as f:
                json.dump(
                    {
                        k: {
                            "total": b["total"],
                            "hard_acc": b["hard"] / max(b["total"], 1),
                        }
                        for k, b in best_buckets.items()
                    },
                    f, indent=2, ensure_ascii=False,
                )

            # Comparison
            delta_hard = (test_hard or 0) - (baseline_test_hard or 0)
            print(f"\n  === Improvement (best vs baseline) ===")
            print(
                f"    hard: {baseline_test_hard:.4f} -> {test_hard:.4f}  "
                f"(delta={delta_hard:+.4f})"
            )

        # ── Global summary ───────────────────────────────────────────────
        total_wall = time.time() - t_loop_start
        n_accept = sum(1 for h in history if "accept" in h.get("action", ""))
        n_reject = sum(1 for h in history if h.get("action") == "reject")
        n_skip = sum(1 for h in history if h.get("action") == "skip_no_patches")

        token_summary = get_token_summary()

        # Epoch-level statistics
        epoch_stats = []
        for e in range(1, num_epochs + 1):
            epoch_records = [h for h in history if h.get("epoch") == e]
            if epoch_records:
                epoch_stats.append({
                    "epoch": e,
                    "steps": [h["step"] for h in epoch_records],
                    "accepts": sum(1 for h in epoch_records if "accept" in h.get("action", "")),
                    "rejects": sum(1 for h in epoch_records if h.get("action") == "reject"),
                    "skips": sum(1 for h in epoch_records if h.get("action") == "skip_no_patches"),
                    "best_score_at_epoch_end": epoch_records[-1].get("best_score", 0.0),
                    "current_score_at_epoch_end": epoch_records[-1].get("current_score", 0.0),
                })

        # Guarded Beam-K summary (Phase 2). For beam_width==1 this reports the
        # official single-track config and the target-call accounting; the beam
        # per-step metrics aggregate only over steps that actually ran the beam.
        beam_steps = [h for h in history if "beam" in h]
        beam_summary = {
            "beam_width": beam_width,
            "beam_screen": beam_screen,
            "beam_proposal": beam_proposal,
            "beam_screen_keep": beam_screen_keep,
            "beam_seed_offset": beam_seed_offset,
            "beam_probe_n": beam_probe_n,
            "target_train_rollouts": target_train_rollouts,
            "target_probe_rollouts": target_probe_rollouts,
            "target_sel_evals": target_sel_evals,
            "target_test_evals": target_test_evals,
            "n_proposed_total": sum(int(h.get("n_proposed", 0)) for h in beam_steps),
            "n_screened_total": sum(int(h.get("n_screened", 0)) for h in beam_steps),
            "n_scored_total": sum(int(h.get("n_scored", 0)) for h in beam_steps),
            "effective_width_mean": (
                round(
                    sum(int(h.get("effective_width", 0)) for h in beam_steps)
                    / len(beam_steps),
                    3,
                )
                if beam_steps
                else None
            ),
            "winner_rank_counts": {
                str(r): sum(1 for h in beam_steps if h.get("winner_rank") == r)
                for r in sorted({int(h.get("winner_rank", 0)) for h in beam_steps})
            },
        }

        summary = {
            "version": "skillopt-0.1.0",
            "config": _redact_cfg(cfg),
            "beam": beam_summary,
            "baseline_selection_hard": sel_cache.get(
                skill_hash(skill_init), (None, None),
            )[0],
            "best_selection_hard": best_score,
            "best_step": best_step,
            "current_origin": current_origin,
            "best_origin": best_origin,
            "total_steps": len(history),
            "total_accepts": n_accept,
            "total_rejects": n_reject,
            "total_skips": n_skip,
            "epoch_stats": epoch_stats,
            "baseline_test_hard": baseline_test_hard,
            "baseline_test_soft": baseline_test_soft,
            "test_hard": test_hard,
            "test_soft": test_soft,
            "test_delta_hard": (
                (test_hard or 0) - (baseline_test_hard or 0)
                if test_hard is not None
                else None
            ),
            "total_wall_time_s": round(total_wall, 1),
            "token_summary": token_summary,
        }
        with open(os.path.join(out_root, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*60}")
        print("  Final Summary")
        print(f"{'='*60}")
        print(
            f"  steps={len(history)} accept={n_accept} "
            f"reject={n_reject} skip={n_skip}"
        )
        print(f"  best_score={best_score:.4f} (step {best_step})  wall={total_wall:.0f}s")
        if epoch_stats:
            for es in epoch_stats:
                print(
                    f"    epoch {es['epoch']}: accept={es['accepts']} reject={es['rejects']} "
                    f"best={es['best_score_at_epoch_end']:.4f}"
                )
        if test_hard is not None:
            print(f"  test_hard={test_hard:.4f} test_soft={test_soft:.4f}")
        if token_summary.get("_total"):
            t = token_summary["_total"]
            print(
                f"  total tokens: {t['total_tokens']:,} "
                f"(prompt={t['prompt_tokens']:,} "
                f"completion={t['completion_tokens']:,} "
                f"calls={t['calls']})"
            )

        return summary
