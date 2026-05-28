#!/usr/bin/env python3
"""SFT entrypoint for telecom_support trajectories.

Run inside the TRL environment:

    source .venv-trl/bin/activate
    python3 training/train_sft.py --config configs/sft.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _require(package: str) -> None:
    if importlib.util.find_spec(package) is None:
        raise SystemExit(
            f"Missing dependency: {package}. Activate env B and install TRL stack first:\n"
            "python -m venv .venv-trl && source .venv-trl/bin/activate\n"
            "pip install trl peft accelerate datasets pyyaml"
        )


def _load_yaml(path: Path) -> dict:
    _require("yaml")
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_messages_dataset(path: Path):
    _require("datasets")
    from datasets import Dataset

    return Dataset.from_list(_load_jsonl_rows(path))


def _load_jsonl_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sft.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = _load_yaml(args.config)
    dataset_path = ROOT / config["dataset_path"]
    if not dataset_path.exists():
        raise SystemExit(f"Missing dataset: {dataset_path}. Run python runners/collect_trajectories.py first.")
    if args.dry_run:
        rows = _load_jsonl_rows(dataset_path)
        bad_rows = [row.get("task_id", "<missing>") for row in rows if not isinstance(row.get("messages"), list)]
        if bad_rows:
            raise SystemExit(f"Invalid SFT rows without messages list: {bad_rows[:5]}")
        print(f"loaded records: {len(rows)} from {dataset_path}")
        print("dry run complete; trainer not started")
        return

    dataset = _load_messages_dataset(dataset_path)
    print(f"loaded records: {len(dataset)} from {dataset_path}")

    _require("trl")
    _require("peft")
    _require("transformers")
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import SFTTrainer

    model_name = config["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, device_map="auto")
    lora_config = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    training_args = TrainingArguments(
        output_dir=str(ROOT / config["output_dir"]),
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        report_to=["wandb"],
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        peft_config=lora_config,
        max_seq_length=config["max_seq_length"],
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()
