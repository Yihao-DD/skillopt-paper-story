"""Contract tests for the one-click SAGE launcher's table rendering + number format."""
from __future__ import annotations

from scripts.sage_launch import (
    PROVIDER_BASE_URL,
    _parse_select_report,
    floor2,
    pct2,
    rate2,
    render_acr_tables,
    render_final_tables,
    setup_plan,
)


# Realistic sage_select_report.py stdout: one combined per-seed [ship] line (carries greedy+mean+
# lower_bound and trailing d-deltas), the POOLED header (greedy acc=), and one pooled line per rule
# (which end in sign_p and also contain the substring "mean" inside d_seedmean).
_REPORT_STDOUT = "\n".join([
    "[ship] searchqa_strict_s3: greedy_full=0.4512 | mean->skill_v3 test=0.4878 (d=+0.0366) | lower_bound->skill_v3 test=0.4756 (d=+0.0244)",
    "=== POOLED (82 items across 1 seeds) ===  greedy acc=0.4512",
    "  [note] pooled-item McNemar is ANTICONSERVATIVE (test items reused across seeds).",
    "  mean         acc=0.4878 d_pool=+0.0366 d_seedmean=+0.0366  discord 3:5 net=2 pooledMcN p=0.7266[ns]  seed 1/1>g sign_p=0.5000[ns] noLose 1/1 abstain 0/1",
    "  lower_bound  acc=0.4756 d_pool=+0.0244 d_seedmean=+0.0244  discord 2:4 net=2 pooledMcN p=0.6875[ns]  seed 1/1>g sign_p=0.5000[ns] noLose 1/1 abstain 0/1",
])


def test_floor_not_round():
    # 42.688 rounds to 42.69 but must FLOOR to 42.68
    assert floor2(42.688) == 42.68
    assert pct2(0.42688) == "42.68"
    assert pct2(0.5) == "50.00"
    assert pct2(0.81719) == "81.71"
    assert rate2(0.286) == "0.28"      # not 0.29
    assert rate2(0.4) == "0.40"
    assert pct2(None) == "-"
    assert rate2(None) == "-"


def test_providers_present():
    assert set(PROVIDER_BASE_URL) == {"qwen", "openai", "zhipu"}
    assert PROVIDER_BASE_URL["qwen"].startswith("https://dashscope")
    assert PROVIDER_BASE_URL["openai"].startswith("https://api.openai.com")
    assert PROVIDER_BASE_URL["zhipu"].startswith("https://open.bigmodel.cn")


def test_final_table_header_and_clean_numbers():
    final = {
        1: {
            "SpreadsheetBench": {"greedy": 0.5244, "c1": 0.50988, "c2": 0.5073},
            "LiveMath": {"greedy": 0.42688, "c1": 0.4659, "c2": 0.4512},
        }
    }
    out = render_final_tables(final, [1])
    assert "### Seed 1" in out
    assert "| benchmark | greedy | 组件1 | 组件2 inference-aware |" in out
    assert "| SpreadsheetBench | 52.44 | 50.98 | 50.73 |" in out
    assert "| LiveMath | 42.68 | 46.59 | 45.12 |" in out
    for junk in ["(4/5", "ns)", "never-lose", "5/5", "SIG", "p="]:
        assert junk not in out


def test_acr_table_header_and_config():
    acr = {2: {"LiveMath": {"vanilla": 0.40, "shipped": 0.0}}}
    out = render_acr_tables(acr, [2], "gate=sage, lambda=2, tau=1")
    assert "### Seed 2" in out
    assert "| benchmark | 朴素(vanilla)Acr | drift ship 后 Acr | 组件/配置 |" in out
    assert "| LiveMath | 0.40 | 0.00 | gate=sage, lambda=2, tau=1 |" in out


def test_one_table_per_seed():
    final = {s: {"OfficeQA": {"greedy": 0.3, "c1": 0.4, "c2": 0.35}} for s in (1, 2, 3, 4, 5)}
    out = render_final_tables(final, [1, 2, 3, 4, 5])
    assert out.count("| benchmark | greedy | 组件1 | 组件2 inference-aware |") == 5
    for s in (1, 2, 3, 4, 5):
        assert f"### Seed {s}" in out


def test_parse_select_report_reads_acc_not_pvalue_or_delta():
    # greedy pre-filled from summary.json (the normal live path)
    out = _parse_select_report(_REPORT_STDOUT, 0.4512)
    assert out["greedy"] == 0.4512
    assert out["c1"] == 0.4878   # pooled mean acc — NOT sign_p 0.5000 nor the per-seed delta 0.0244
    assert out["c2"] == 0.4756   # pooled lower_bound acc — NOT the "mean" inside d_seedmean, nor sign_p
    # rendered cells are the real accuracies, not garbage like 50.00 / 100.00 / '-'
    assert pct2(out["c1"]) == "48.78"
    assert pct2(out["c2"]) == "47.56"


def test_parse_select_report_greedy_fallback_from_pooled_header():
    # when summary.json lacks the test field, greedy comes from the POOLED header, still correct
    out = _parse_select_report(_REPORT_STDOUT, None)
    assert out["greedy"] == 0.4512
    assert out["c1"] == 0.4878 and out["c2"] == 0.4756


def test_setup_plan_materialize_then_splits():
    plan = setup_plan(["spreadsheetbench", "officeqa", "alfworld"])
    joined = [" ".join(cmd) for _, cmd in plan]
    descs = [d for d, _ in plan]

    # ALFWorld is NOT prepped here (separate env / launcher)
    assert not any("alfworld" in d.lower() for d in descs)
    # each non-alfworld benchmark -> a materialize step + a splits step
    assert any(j.endswith("materialize_spreadsheetbench.py") for j in joined)
    assert any(j.endswith("materialize_officeqa.py") for j in joined)

    # splits carve nested sel_v18/v60 with the exact geometry _select_scores reads
    ssb = next(j for j in joined if "make_experiment_splits.py" in j and "spreadsheetbench" in j)
    assert "--out-prefix spreadsheetbench_sel" in ssb
    assert "--val-sizes 18 60" in ssb
    assert "--test-size 82" in ssb and "--train-size 35" in ssb
