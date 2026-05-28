# SFT Report

Status: pipeline scaffolded, training not started.

Current local data source:

- `data/sft_trajectories.jsonl`
- 100 train trajectories generated from scripted expert tool-use policies

Dry-run command:

```bash
python3 runners/collect_trajectories.py --split train
source .venv-trl/bin/activate
python3 training/train_sft.py --config configs/sft.yaml --dry-run
```

Real training requires env B with TRL/PEFT/Accelerate/Datasets and a GPU plan
approved by the project owner.

For AutoDL, copy the repo, recreate env B, then start with the 1.5B config in
`configs/sft.yaml` before switching to the 3B model.
