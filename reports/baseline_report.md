# Baseline Report

Status: local scripted baseline and official tau2 smoke test completed.

The current local scripted runner validates the environment, trajectory format,
and metric code without requiring a GPU. It is an expert demonstration generator
for SFT data, not the final prompt baseline.

Run:

```bash
python3 runners/run_baseline.py --split test
```

Expected outputs:

- `logs/trajectories/baseline_scripted.jsonl`
- `logs/metrics/baseline_scripted_metrics.json`

Next real baseline work:

1. Replace the scripted local baseline with a prompt baseline that uses the same tool
   definitions.
2. Run a larger official tau2 telecom baseline after confirming API budget.
3. Record failures in `reports/error_analysis.md`.

## Official tau2 Smoke Test

Command output summary:

- Domain: `telecom`
- Model endpoint: DashScope OpenAI-compatible API
- Agent/User model string: `openai/qwen3.6-flash`
- Tasks: 5
- Average reward: 1.0000
- Pass^1: 1.000
- DB match: 5/5
- Write action checks: 10/10
- Result file: `tau2-bench/data/simulations/telecom_smoke_5_dashscope/results.json`

LiteLLM emitted cost-map warnings because `qwen3.6-flash` is not in its price
table. Evaluation still completed successfully; recorded cost is not meaningful.
