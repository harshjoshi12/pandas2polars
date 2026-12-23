#!/usr/bin/env python3
"""
LoRA Fine-tuning Script (Standard PEFT/TRL, with optional Unsloth acceleration)

Trains Qwen2.5-Coder-1.5B-Instruct on pandas→polars code translation.
Uses Unsloth if installed and load_in_4bit=true; otherwise falls back cleanly
to native PyTorch bf16/fp16 + PEFT LoRA (recommended on Windows / RTX 50-series).
"""

import argparse
import inspect
import sys
import yaml
from pathlib import Path
from loguru import logger


# ──────────────────────────────────────────────────────────────
# Config Loading
# ──────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_cfg_short(name: str) -> str:
    """Short model name for run naming."""
    return name.split("/")[-1].lower().replace(".", "-")


def flatten_config(config: dict, prefix: str = "") -> dict:
    """Flatten nested config for logging."""
    flat = {}
    for k, v in config.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten_config(v, f"{key}."))
        elif isinstance(v, list):
            flat[key] = str(v)
        else:
            flat[key] = v
    return flat


def _is_bf16_supported() -> bool:
    import torch
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


# ──────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────

def load_raw_datasets(train_path: str, val_path: str, max_samples=None):
    """Load raw JSONL datasets containing the formatted 'text' column."""
    from datasets import Dataset

    train_dataset = Dataset.from_json(train_path)
    val_dataset = Dataset.from_json(val_path)

    if max_samples:
        train_dataset = train_dataset.select(range(min(max_samples, len(train_dataset))))

    # Keep only the formatted text column (SFTTrainer handles tokenization)
    keep_cols = {"text"}
    train_drop = [c for c in train_dataset.column_names if c not in keep_cols]
    val_drop = [c for c in val_dataset.column_names if c not in keep_cols]
    if train_drop:
        train_dataset = train_dataset.remove_columns(train_drop)
    if val_drop:
        val_dataset = val_dataset.remove_columns(val_drop)

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    return train_dataset, val_dataset


# ──────────────────────────────────────────────────────────────
# Model Setup (Unsloth optional, native PEFT default)
# ──────────────────────────────────────────────────────────────

def setup_model_and_tokenizer(config: dict):
    """Initialize model and tokenizer with optional Unsloth or standard PEFT."""
    import torch

    model_cfg = config["model"]
    lora_cfg = config["lora"]

    use_unsloth = False
    if model_cfg.get("load_in_4bit", False):
        try:
            from unsloth import FastLanguageModel  # noqa: F401
            use_unsloth = True
        except ImportError:
            logger.warning("Unsloth not installed; falling back to native Transformers + PEFT.")

    if use_unsloth:
        from unsloth import FastLanguageModel

        logger.info(f"Loading model with Unsloth (4-bit): {model_cfg['name']}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_cfg["name"],
            max_seq_length=model_cfg["max_seq_length"],
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=model_cfg.get("trust_remote_code", True),
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_cfg["r"],
            target_modules=lora_cfg["target_modules"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            bias=lora_cfg["bias"],
            use_gradient_checkpointing=lora_cfg.get("use_gradient_checkpointing", "unsloth"),
            random_state=lora_cfg.get("random_state", 42),
            max_seq_length=model_cfg["max_seq_length"],
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model

        bf16 = _is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

        logger.info(f"Loading model with Transformers + PEFT ({dtype}): {model_cfg['name']}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_cfg["name"],
            trust_remote_code=model_cfg.get("trust_remote_code", True),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model_kwargs = {
            "trust_remote_code": model_cfg.get("trust_remote_code", True),
            "torch_dtype": dtype,
        }
        if torch.cuda.is_available():
            model_kwargs["device_map"] = {"": 0}

        model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], **model_kwargs)
        model.config.use_cache = False

        if lora_cfg.get("use_gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        peft_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            bias=lora_cfg["bias"],
            target_modules=lora_cfg["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    return model, tokenizer


# ──────────────────────────────────────────────────────────────
# Training Setup (compatible across TRL versions)
# ──────────────────────────────────────────────────────────────

def setup_trainer(model, tokenizer, train_dataset, val_dataset, config: dict):
    """Configure SFTTrainer cleanly across TRL 0.9 - 0.20+."""
    import torch
    from trl import SFTTrainer, SFTConfig

    train_cfg = config["training"]
    report_to = train_cfg.get("report_to", ["none"])
    if report_to == ["none"] or not report_to:
        report_to = "none"

    bf16 = _is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16

    sft_config_params = inspect.signature(SFTConfig.__init__).parameters
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters

    cfg_kwargs = dict(
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        optim=train_cfg["optim"],
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        eval_steps=train_cfg["eval_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=train_cfg["greater_is_better"],
        output_dir=train_cfg["output_dir"],
        report_to=report_to,
        run_name=f"pandas2polars-{model_cfg_short(config['model']['name'])}",
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        dataloader_pin_memory=train_cfg.get("dataloader_pin_memory", True),
        remove_unused_columns=train_cfg.get("remove_unused_columns", False),
        seed=train_cfg["seed"],
        data_seed=train_cfg["data_seed"],
        bf16=bf16,
        fp16=fp16,
        logging_first_step=True,
    )

    if "eval_strategy" not in sft_config_params and "evaluation_strategy" in sft_config_params:
        cfg_kwargs["evaluation_strategy"] = cfg_kwargs.pop("eval_strategy")

    if "dataset_text_field" in sft_config_params:
        cfg_kwargs["dataset_text_field"] = "text"
    if "max_length" in sft_config_params:
        cfg_kwargs["max_length"] = config["model"]["max_seq_length"]
    elif "max_seq_length" in sft_config_params:
        cfg_kwargs["max_seq_length"] = config["model"]["max_seq_length"]
    if "packing" in sft_config_params:
        cfg_kwargs["packing"] = config["data"].get("packing", False)
    if "logging_dir" in sft_config_params:
        cfg_kwargs["logging_dir"] = f"{train_cfg['output_dir']}/logs"
    # Handle newer TRL where warmup_steps replaces warmup_ratio
    if "warmup_ratio" not in sft_config_params:
        cfg_kwargs.pop("warmup_ratio", None)
        if "warmup_steps" in sft_config_params:
            eff_batch = train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
            total_steps = max(1, (len(train_dataset) // max(1, eff_batch)) * int(train_cfg["num_train_epochs"]))
            cfg_kwargs["warmup_steps"] = max(1, int(total_steps * float(train_cfg["warmup_ratio"])))

    training_args = SFTConfig(**cfg_kwargs)

    trainer_kwargs = dict(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" not in sft_config_params and "dataset_text_field" in trainer_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" not in sft_config_params and "max_seq_length" in trainer_params:
        trainer_kwargs["max_seq_length"] = config["model"]["max_seq_length"]
    if "packing" not in sft_config_params and "packing" in trainer_params:
        trainer_kwargs["packing"] = config["data"].get("packing", False)

    return SFTTrainer(**trainer_kwargs)


# ──────────────────────────────────────────────────────────────
# Optional Experiment Tracking
# ──────────────────────────────────────────────────────────────

def init_tracking(config: dict) -> tuple:
    """Initialize W&B and MLflow tracking only when requested in report_to."""
    report_to = config["training"].get("report_to", ["none"])
    if isinstance(report_to, str):
        report_to = [report_to]

    mlflow_mod = None
    wandb_mod = None

    if "mlflow" in report_to:
        try:
            import mlflow
            mlflow_cfg = config.get("mlflow", {})
            mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "file:./mlruns"))
            mlflow.set_experiment(mlflow_cfg.get("experiment_name", "pandas2polars-finetune"))
            mlflow.start_run()
            mlflow.log_params(flatten_config(config))
            mlflow_mod = mlflow
        except Exception as e:
            logger.warning(f"MLflow init skipped: {e}")

    if "wandb" in report_to:
        try:
            import wandb
            wandb_cfg = config.get("wandb", {})
            if wandb_cfg.get("project"):
                wandb.init(
                    project=wandb_cfg["project"],
                    entity=wandb_cfg.get("entity"),
                    tags=wandb_cfg.get("tags", []),
                    notes=wandb_cfg.get("notes", ""),
                    config=flatten_config(config),
                )
                wandb_mod = wandb
        except Exception as e:
            logger.warning(f"W&B init skipped: {e}")

    return mlflow_mod, wandb_mod


def setup_callbacks():
    """Setup lightweight logging callback."""
    from transformers import TrainerCallback, TrainerState, TrainerControl

    class EvalLogCallback(TrainerCallback):
        def on_evaluate(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            if state.is_world_process_zero:
                metrics = kwargs.get("metrics", {})
                logger.info(f"Eval @ step {state.global_step}: {metrics}")

    return [EvalLogCallback()]


# ──────────────────────────────────────────────────────────────
# Main Training Function
# ──────────────────────────────────────────────────────────────

def train(config_path: str):
    """Main training pipeline."""
    config = load_config(config_path)
    mlflow_mod, wandb_mod = init_tracking(config)

    # Setup model & tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)

    # Load data
    train_dataset, val_dataset = load_raw_datasets(
        config["data"]["train_path"],
        config["data"]["val_path"],
        max_samples=config["data"].get("max_samples"),
    )

    # Setup trainer
    trainer = setup_trainer(model, tokenizer, train_dataset, val_dataset, config)

    for cb in setup_callbacks():
        trainer.add_callback(cb)

    # Train
    logger.info("Starting training...")
    train_result = trainer.train()
    logger.info(f"Train metrics: {train_result.metrics}")

    # Save LoRA adapter & tokenizer directly to output_dir (matches eval/evaluate.py & deploy/quantize.py)
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving LoRA adapter and tokenizer to {output_dir}")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Final eval
    logger.info("Running final evaluation...")
    metrics = trainer.evaluate()
    logger.info(f"Final eval metrics: {metrics}")

    if mlflow_mod is not None:
        try:
            mlflow_mod.log_metrics({f"final_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow_mod.end_run()
        except Exception:
            pass

    if wandb_mod is not None:
        try:
            wandb_mod.log({f"final_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))})
            wandb_mod.finish()
        except Exception:
            pass

    logger.success("Training complete!")


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for pandas→polars translation")
    parser.add_argument("--config", default="train/config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    train(args.config)


if __name__ == "__main__":
    main()
