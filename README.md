# Agentic-RL-ToolBench

Toy telecom technical-support environment for building a
Prompt Baseline -> SFT -> GRPO post-training loop.

## Current Local Scope

Implemented:

- `envs/telecom_support/` toy domain
- 11 agent-side tools and 5 user-side dual-control actions
- 150 generated tasks: 100 train, 50 test
- deterministic scripted baseline
- evaluator for pass@1, tool accuracy, invalid call rate, policy violation rate,
  average turns, and hallucination rate
- SFT data export
- SFT/GRPO training entrypoint scaffolds
- shallow-cloned `tau2-bench/` reference repo
- three isolated environments created locally; see
  `reports/environment_setup.md`
- task design and distribution documented in `reports/task_design.md`

Not done yet:

- official tau2-bench dependency sync
- real prompt baseline with API key
- real SFT training
- ART RULER GRPO training

## Local Smoke Test

```bash
python3 scripts/generate_telecom_support_tasks.py
python3 runners/run_baseline.py --split test
python3 runners/evaluate_agent.py --split test
python3 runners/collect_trajectories.py --split train
python3 training/train_grpo_art.py --mode shaped --dry-run
```

## Dependency Environments

Keep these separate:

```bash
# env A: tau2-bench environment + evaluation
cd tau2-bench
uv sync

# env B: SFT / DPO
python -m venv .venv-trl
source .venv-trl/bin/activate
pip install trl peft accelerate datasets pyyaml

# env C: GRPO
python -m venv .venv-art
source .venv-art/bin/activate
pip install openpipe-art pyyaml
```

Anything involving API keys, W&B login, paid GPU rental, or multi-hour training
must be confirmed by the project owner first.
Official tau2 telecom smoke test completed:

- `tau2-bench/data/simulations/telecom_smoke_5_dashscope/results.json`
- 5 tasks, Pass^1 1.000, average reward 1.0000
