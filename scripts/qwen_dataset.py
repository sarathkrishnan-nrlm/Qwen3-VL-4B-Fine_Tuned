"""Dataset, prompt, and LoRA-target-discovery helpers for fine-tuning
Qwen3-VL-4B-Instruct on the resized manifests produced by prepare_data.py.

Not runnable standalone -- imported by train_qwen_lora.py and the
notebook.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

# Same system prompt and JSON output schema used throughout the rest of
# this project (bedrock_finetuning/configs/prompts.py) -- copied rather
# than cross-imported, since sagemaker_finetuning/ is a standalone folder
# (see README.md). Keep these two in sync by hand if either changes.
SYSTEM_PROMPT = """You are an expert in solar panel electroluminescence image inspection.

Detect every visible defect.

Possible defects:

- Dead_Cell
- Micro_Crack
- Grid_Defect
- Scratch
- V_Crack
- X_Crack

Return ONLY valid JSON.

Output schema:

{
  "defects":[
      {
          "type":"",
          "bbox":[x1,y1,x2,y2],
          "confidence":0.0
      }
  ]
}

Bounding boxes must use original image pixel coordinates.

Do not explain your answer."""

USER_TEXT = "Detect every visible defect in this electroluminescence image."


def build_training_completion(defects: list[dict]) -> str:
    """Ground-truth assistant text: JSON with type+bbox, no confidence
    (training targets are certain; confidence is only an inference-time
    instruction to the model -- same convention as bedrock_finetuning)."""
    return json.dumps({
        "defects": [{"type": d["type"], "bbox": [int(v) for v in d["bbox"]]} for d in defects]
    })


def find_lora_target_modules(model: torch.nn.Module, candidate_suffixes: list[str]) -> list[str]:
    """Introspects the loaded model for Linear-layer name suffixes matching
    candidate_suffixes, rather than trusting the hardcoded list blindly --
    Qwen3-VL's exact internal module naming wasn't independently verified
    beyond its public usage examples, so this is a safety net: it confirms
    what's actually there, and falls back to whatever Linear layers exist
    if none of the candidates match (with a loud warning) rather than
    silently producing a LoRA adapter with zero trainable layers.
    """
    found: set[str] = set()
    all_linear_suffixes: set[str] = set()
    for name, module in model.named_modules():
        if "Linear" not in type(module).__name__:
            continue
        suffix = name.rsplit(".", 1)[-1]
        all_linear_suffixes.add(suffix)
        if suffix in candidate_suffixes:
            found.add(suffix)

    if not found:
        print(
            f"WARNING: none of the candidate target_module_patterns {candidate_suffixes} "
            f"were found in the model. Falling back to all discovered Linear-layer names: "
            f"{sorted(all_linear_suffixes)}. Verify this is reasonable (e.g. doesn't "
            f"accidentally include vision-encoder layers) before trusting the training run."
        )
        return sorted(all_linear_suffixes)

    missing = set(candidate_suffixes) - found
    if missing:
        print(f"Note: candidate patterns not found in model (skipped): {sorted(missing)}")
    return sorted(found)


class QwenDefectDataset(Dataset):
    """Reads a manifest JSONL (from prepare_data.py) and produces
    tokenized, image-processed, label-masked training examples for
    supervised fine-tuning.

    Loss is computed only on the assistant's completion tokens, not the
    system/user/image tokens -- standard SFT masking, same principle
    used by every other fine-tuning path in this project (Bedrock/Nova
    SFT works the same way internally). The split point between "prompt"
    and "completion" tokens is found by tokenizing the prompt-only
    portion separately and checking it's an exact prefix of the full
    tokenized conversation -- this assumption (that the chat template
    concatenates deterministically) is asserted at __getitem__ time, not
    just assumed silently, since it wasn't independently verified against
    a live Qwen3-VL processor while writing this (no GPU available here
    to actually run it) -- if the assumption is ever wrong, this will
    raise immediately with a clear error instead of silently training on
    mislabeled data.
    """

    def __init__(self, manifest_path: Path, images_root: Path, processor: Any) -> None:
        self.records = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
        self.images_root = images_root
        self.processor = processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        image_path = self.images_root.parent / record["image"]
        image = Image.open(image_path).convert("RGB")

        completion_text = build_training_completion(record["defects"])

        messages_prompt = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": USER_TEXT}]},
        ]
        messages_full = messages_prompt + [
            {"role": "assistant", "content": [{"type": "text", "text": completion_text}]},
        ]

        inputs_prompt = self.processor.apply_chat_template(
            messages_prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        inputs_full = self.processor.apply_chat_template(
            messages_full, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
        )

        prompt_len = inputs_prompt["input_ids"].shape[1]
        full_ids = inputs_full["input_ids"][0]

        prefix_matches = torch.equal(inputs_full["input_ids"][0, :prompt_len], inputs_prompt["input_ids"][0])
        if not prefix_matches:
            raise RuntimeError(
                f"Assumption violated for record {idx} ({record['image']}): tokenizing the full "
                "conversation does not start with the same tokens as tokenizing the prompt alone. "
                "Label masking (which relies on this) would be wrong -- fix the split logic in "
                "qwen_dataset.py before training on this data."
            )

        labels = full_ids.clone()
        labels[:prompt_len] = -100

        item = {k: v[0] for k, v in inputs_full.items() if isinstance(v, torch.Tensor)}
        item["labels"] = labels
        return item


def collate_single(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Trivial collate for per_device_train_batch_size=1 -- just adds the
    batch dimension back. Deliberately not a general padding collator:
    batch size is fixed at 1 (see config.yaml's comment on why), so there
    is never more than one example's tensors to combine, and Qwen-VL's
    per-image pixel_values/image_grid_thw shapes vary by image, so a real
    multi-example collator would need padding logic this project doesn't
    need at this batch size.
    """
    assert len(batch) == 1, "collate_single only supports batch_size=1 (see config.yaml training section)"
    return {k: v.unsqueeze(0) for k, v in batch[0].items()}
