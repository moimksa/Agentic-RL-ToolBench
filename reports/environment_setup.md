# Environment Setup

Status: completed locally on 2026-05-28.

## env A: tau2-bench

Location:

```bash
tau2-bench/.venv
```

Verified:

```bash
cd tau2-bench
uv sync
uv run tau2 check-data
uv run tau2 run --help
```

Result:

- Python 3.12.7 selected by uv
- tau2 data directory found
- registered domains include `telecom` and `telecom-workflow`

## env B: SFT / DPO

Location:

```bash
.venv-trl
```

Installed:

```bash
uv venv --python 3.12 .venv-trl
uv pip install --python .venv-trl/bin/python trl peft accelerate datasets pyyaml
```

Verified:

```bash
.venv-trl/bin/python training/train_sft.py --config configs/sft.yaml --dry-run
```

## env C: ART / GRPO

Location:

```bash
.venv-art
```

Installed:

```bash
uv venv --python 3.12 .venv-art
uv pip install --python .venv-art/bin/python openpipe-art pyyaml
```

Verified:

```bash
.venv-art/bin/python training/train_grpo_art.py --mode shaped --dry-run
```

## Official tau2 Telecom Smoke Test

Status: completed on 2026-05-28 with DashScope OpenAI-compatible endpoint.

Run command:

```bash
cd tau2-bench
uv run tau2 run --domain telecom --agent llm_agent --agent-llm openai/qwen3.6-flash \
  --agent-llm-args '{"temperature":0.0,"api_base":"https://dashscope.aliyuncs.com/compatible-mode/v1"}' \
  --user user_simulator --user-llm openai/qwen3.6-flash \
  --user-llm-args '{"temperature":0.0,"api_base":"https://dashscope.aliyuncs.com/compatible-mode/v1"}' \
  --num-trials 1 --num-tasks 5 --save-to telecom_smoke_5_dashscope \
  --max-concurrency 1 --log-level INFO --timeout 300
```

Result:

- Total simulations: 5
- Average reward: 1.0000
- Pass^1: 1.000
- DB match: 5/5
- Write action checks: 10/10
- Result file: `tau2-bench/data/simulations/telecom_smoke_5_dashscope/results.json`

Note: LiteLLM printed model-cost mapping warnings for `qwen3.6-flash`, so cost
is recorded as `$0.0000`. The warnings did not block generation or evaluation.

## Human Action Still Required

Before any paid or long-running baseline/SFT/GRPO run, confirm the model,
budget, and runtime window. Do not commit `.env`.
