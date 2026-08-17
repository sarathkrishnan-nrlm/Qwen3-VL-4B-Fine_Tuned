#!/usr/bin/env python3
"""QLoRA fine-tunes Qwen/Qwen3-VL-4B-Instruct on the resized solar panel
EL defect dataset (see prepare_data.py) for a single ml.g4dn.2xlarge
SageMaker notebook instance (1x NVIDIA T4, 16GB).

Run prepare_data.py first -- this script reads its output
(data/manifests/{train,test}.jsonl + data/images_resized/) rather than
the original full-resolution images.

Usage (from a SageMaker notebook terminal, or via the notebook itself):
    python3 train_qwen_lora.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import load_config, resolve_path
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, type=Path, help="Path to config.yaml (default: configs/config.yaml)")
    parser.add_argument("--output-dir", default=None, help="Overrides training.output_dir")
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    qlora_cfg, train_cfg, model_cfg = config["qlora"], config["training"], config["model"]

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, Trainer, TrainingArguments

    from qwen_dataset import QwenDefectDataset, collate_single, find_lora_target_modules

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU visible. This script requires the T4 on ml.g4dn.2xlarge -- "
            "check you're running inside the SageMaker notebook's GPU kernel, not a CPU-only one."
        )
    logger.info("GPU: %s", torch.cuda.get_device_name(0))

    train_manifest = resolve_path("data/manifests/train.jsonl")
    test_manifest = resolve_path("data/manifests/test.jsonl")
    images_root = resolve_path("data/images_resized")
    if not train_manifest.exists():
        raise SystemExit(f"{train_manifest} not found -- run prepare_data.py first.")

    logger.info("Loading processor and 4-bit quantized base model: %s", model_cfg["base_model"])
    processor = AutoProcessor.from_pretrained(model_cfg["base_model"])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qlora_cfg["load_in_4bit"],
        bnb_4bit_quant_type=qlora_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, qlora_cfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=qlora_cfg["bnb_4bit_use_double_quant"],
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",  # NOT flash_attention_2 -- T4 (Turing) predates FA2 support
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train_cfg["gradient_checkpointing"])

    target_modules = find_lora_target_modules(model, qlora_cfg["target_module_patterns"])
    logger.info("LoRA target modules: %s", target_modules)
    lora_config = LoraConfig(
        r=qlora_cfg["r"],
        lora_alpha=qlora_cfg["lora_alpha"],
        lora_dropout=qlora_cfg["lora_dropout"],
        target_modules=target_modules,
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = QwenDefectDataset(train_manifest, images_root, processor)
    eval_dataset = QwenDefectDataset(test_manifest, images_root, processor)
    logger.info("train: %d example(s), eval: %d example(s)", len(train_dataset), len(eval_dataset))

    output_dir = args.output_dir or resolve_path(train_cfg["output_dir"])
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        save_total_limit=train_cfg["save_total_limit"],
        eval_strategy="epoch",
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        fp16=True,   # matches bnb_4bit_compute_dtype=float16 -- T4 has no native bf16 tensor cores
        bf16=False,
        report_to=[],
        seed=train_cfg["seed"],
        remove_unused_columns=False,  # our dataset already returns exactly the model's expected kwargs
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_single,
    )

    trainer.train()

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    logger.info("Saved LoRA adapter to %s", adapter_dir)
    logger.info(
        "To run inference: load %s with Qwen3VLForConditionalGeneration.from_pretrained(base_model) "
        "then PeftModel.from_pretrained(model, '%s')", model_cfg["base_model"], adapter_dir,
    )


if __name__ == "__main__":
    main()
