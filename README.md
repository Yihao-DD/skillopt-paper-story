# SAGE Reproduction Package

This anonymous repository contains the process code for SAGE, a statistical acceptance gate for skill self-evolution. SAGE accepts a candidate skill only from per-item paired validation evidence, exact sign-test denoising, and regression accounting; with safeguards disabled it recovers the strict SkillOpt baseline gate. The repository includes the SAGE implementation, a vendored SkillOpt integration, five benchmark launchers, and zero-API tests.

This repository intentionally excludes measured results, run outputs, credentials, private machine details, and paper source files.

## Reviewer Entry Points

- `AAAI_REPRODUCIBILITY.md` maps AAAI checklist items to repository files.
- `docs/reviewer_guide.md` gives the 15-minute smoke test and full-run protocol.
- `docs/reproduction.md` describes the SAGE method protocol.
- `docs/repository_review.md` records the repository review and residual boundaries.
- `index.html` is a static GitHub Pages homepage for the public project page.
- **[One-Click Reproduction](#one-click-reproduction)** (at the end of this file) is the single entry point to run everything on a model of your choice.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
python tools/anonymize_scan.py
```

## Benchmark Launchers

```bash
python scripts/run_benchmark.py spreadsheetbench --dry-run
python scripts/run_benchmark.py livemath --dry-run
python scripts/run_benchmark.py searchqa --dry-run
python scripts/run_benchmark.py officeqa --dry-run
python scripts/run_benchmark.py alfworld --dry-run
python scripts/run_all.py --dry-run
```

## AAAI Blind-Review ZIP

Do not cite a mutable GitHub or web URL in the blind-review PDF. Create the static code appendix ZIP from tracked files:

```bash
python scripts/make_aaai_supplement.py
```

The archive is written to `dist/sage-aaai-code.zip` and excludes caches, outputs, local data, and nonessential public web pages.

## Vendored SkillOpt

```bash
cd SkillOpt
python -m pip install -e .
python -c "import skillopt.engine.trainer"
python scripts/train.py --config configs/searchqa/default.yaml --cfg-options evaluation.gate_select=sage
```

Live model runs require local credentials derived from `configs/model.example.yaml`. Measured results and run bundles are intentionally not committed.

## One-Click Reproduction

Two launchers run everything end-to-end on any OpenAI-compatible model (Qwen / GPT / Zhipu). Add `--dry-run` to print every command and spend nothing.

### API benchmarks (SpreadsheetBench / LiveMath / SearchQA / OfficeQA)

```bash
# 0) install once
python -m pip install -r requirements.txt && python -m pip install -e .

# 1) prepare data once (--hf-token is needed only because OfficeQA is gated on HuggingFace)
python scripts/sage_launch.py --provider qwen --model qwen-plus --api-key $LLM_KEY \
    --hf-token $HF_TOKEN --setup-only

# 2) run (seed 3 by default across the 4 benchmarks; pass --seeds 1 2 3 4 5 for the full sweep)
python scripts/sage_launch.py --provider qwen --model qwen-plus --api-key $LLM_KEY

# preview only, no spend
python scripts/sage_launch.py --provider qwen --model qwen-plus --api-key $LLM_KEY --dry-run
```

### ALFWorld (separate alfworld + textworld env)

```bash
# 1) one-time setup: install alfworld+textworld into a py3.10 interpreter, download data, build splits
python scripts/sage_launch_alfworld.py --provider qwen --model qwen-plus --api-key $LLM_KEY \
    --python /path/to/alfenv/bin/python --alfworld-data /path/to/alfworld_data --setup-only

# 2) run (seed 3 by default; pass --seeds 1 2 3 4 5 for the full sweep)
python scripts/sage_launch_alfworld.py --provider qwen --model qwen-plus --api-key $LLM_KEY \
    --python /path/to/alfenv/bin/python --alfworld-data /path/to/alfworld_data
```

### Flags

- `--provider {qwen,openai,zhipu}` picks the endpoint (`--base-url` overrides); `--model` is the model id; `--api-key` is the model key.
- `--hf-token` (or env `HF_TOKEN`) is required **only for OfficeQA** (gated dataset); the other benchmarks and ALFWorld do not need it. For a mirror: `export HF_ENDPOINT=https://hf-mirror.com`.
- `--setup` prepares data then runs; `--setup-only` prepares data then exits; omit both when data is already prepared.
- `--seeds 1 2 3` and `--benchmarks searchqa officeqa` narrow the run; `--out` sets the output directory (defaults under `outputs/`).
- API keys and tokens are passed to child processes via environment variables (never on the command line) and masked in logs.

