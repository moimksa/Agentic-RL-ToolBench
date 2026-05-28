# GRPO Report

Status: ART integration not launched.

The shaped reward formula is implemented in `training/train_grpo_art.py` and can
be checked against local trajectories:

```bash
python3 training/train_grpo_art.py --mode shaped --dry-run
```

RULER vs shaped reward is the core experiment, but real ART GRPO training should
only start after the owner confirms a long-running training window.
