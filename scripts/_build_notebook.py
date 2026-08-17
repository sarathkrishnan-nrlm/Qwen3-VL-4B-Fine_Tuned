#!/usr/bin/env python3
"""One-off generator for notebooks/qwen3_vl_finetune.ipynb -- not part of
the pipeline itself, just how this file was authored. Safe to delete
after the notebook exists; re-run to regenerate it if you want to edit
cell content here instead of directly in Jupyter.
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = []

cells.append(md("""\
# Qwen3-VL-4B-Instruct QLoRA fine-tuning -- solar panel EL defect detection

Fine-tunes `Qwen/Qwen3-VL-4B-Instruct` via QLoRA on this project's solar panel
electroluminescence defect dataset (6 classes: Dead_Cell, Micro_Crack, Grid_Defect,
Scratch, V_Crack, X_Crack). Designed for a single **ml.g4dn.2xlarge** SageMaker
notebook instance (1x NVIDIA T4, 16GB GPU memory, 8 vCPU / 32GB system RAM).

**Before running this notebook:**
1. Launch this notebook on an **ml.g4dn.2xlarge** instance (Kernel: `conda_pytorch_p310` or similar CUDA-enabled kernel).
2. Upload the whole `sagemaker_finetuning/` folder (this notebook plus `scripts/`, `configs/`, `utils/`) to the notebook instance.
3. Also upload `bedrock_finetuning/data/` (specifically `data/jsonl/{train,test}.jsonl` and `data/raw/{train,test}/images/`) alongside it, at `../bedrock_finetuning/data/` relative to this folder -- `configs/config.yaml` expects that exact relative path. If you place things differently, edit the paths in `configs/config.yaml` accordingly.

**Known, deliberate tradeoff (see `configs/config.yaml` for the full explanation):**
source images run up to 9028x4620px and are resized down to 1280px max dimension to
fit this GPU. That shrinks V_Crack/Micro_Crack defects (already only a few pixels wide
at full resolution) by the same ~5-7x factor. If those two classes come out with poor
recall after training, the fix is tiling at native resolution (like the RT-DETR pipeline
in `single_defect_bedrock/` already validated), not further hyperparameter tuning.
"""))

cells.append(md("## 1. Environment setup"))

cells.append(code("""\
# Qwen3-VL support requires transformers built from source (not yet in a
# released PyPI version as of when this was written) -- see
# https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
!pip install -q -U "git+https://github.com/huggingface/transformers"
!pip install -q peft bitsandbytes accelerate pillow tqdm pyyaml

# If this is the first install of a from-source transformers in this
# kernel, restart the kernel now (Kernel -> Restart) before continuing,
# then skip re-running this cell.
"""))

cells.append(code("""\
import torch

assert torch.cuda.is_available(), (
    "No CUDA GPU visible. Check the notebook instance is ml.g4dn.2xlarge "
    "and the kernel is CUDA-enabled, not CPU-only."
)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"""))

cells.append(md("""\
## 2. (Optional) Pull training data from S3

**Skip this cell if you already uploaded `source_data/` directly** (through
Jupyter's file browser, or it was already present when you uploaded the
whole `sagemaker_finetuning/` folder). This is only needed if you used S3
as a relay instead -- often more reliable than a browser upload for ~227MB
across 191 image files.

That relies on having already run, from **your own local machine** (not
this notebook), something like:
```bash
aws s3 sync source_data/ s3://mlops-labeling-data-bucket/qwen3-vl-4b-defect-lora/source_data/
```
before running the cell below, which pulls it back down onto this instance.

**Requires**: the notebook instance's own IAM execution role needs
`s3:GetObject`/`s3:ListBucket` on `configs/config.yaml`'s `s3.bucket`/`s3.prefix`
(the same bucket used for the adapter backup step later, different permissions --
that one only needed `s3:PutObject`). Not verified as already granted.
"""))

cells.append(code("""\
import yaml

config = yaml.safe_load(open("configs/config.yaml"))
s3_bucket = config["s3"]["bucket"]
s3_prefix = config["s3"]["prefix"]

!aws s3 sync s3://{s3_bucket}/{s3_prefix}/source_data/ ./source_data/ --region {config["aws"]["region"]}
"""))

cells.append(md("""\
## 3. Data preparation

Resizes every source image to a max dimension of 1280px (configurable in
`configs/config.yaml` -> `data.max_dimension`) and rescales every ground-truth
bounding box by the same factor. Reuses `bedrock_finetuning`'s already-labeled,
already-deduplicated dataset -- see `scripts/prepare_data.py` for exactly what
it does and why.
"""))

cells.append(code("""\
%cd scripts
!python3 prepare_data.py
%cd ..
"""))

cells.append(md("""\
## 4. Train

QLoRA fine-tuning: 4-bit (NF4) quantized base model + LoRA adapters on the language-model
backbone's attention/MLP projection layers. Batch size 1 with gradient accumulation
(see `configs/config.yaml` -> `training` for why). This will take a while on a single T4 --
watch the loss in the printed logs.
"""))

cells.append(code("""\
%cd scripts
!python3 train_qwen_lora.py
%cd ..
"""))

cells.append(md("""\
## 5. Quick inference test

Loads the fine-tuned adapter and runs it on one held-out test image, printing the
model's raw output next to the ground truth. This is a sanity check, not a full
evaluation -- for real precision/recall/mAP numbers, extend this into a proper
eval loop over the whole test manifest (same shape as `bedrock_finetuning/scripts/evaluate.py`,
adapted for local inference instead of a Converse API call).

Note: both the model's output and the ground truth here are in **resized-image
coordinates** (whatever the model actually saw), not original-image coordinates.
To map back to the original image, divide each bbox value by the manifest record's
`scale` field.
"""))

cells.append(code("""\
import json
from pathlib import Path

import yaml
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from peft import PeftModel

import sys
sys.path.insert(0, "scripts")
from qwen_dataset import SYSTEM_PROMPT, USER_TEXT

config = yaml.safe_load(open("configs/config.yaml"))
base_model_id = config["model"]["base_model"]
adapter_dir = Path(config["training"]["output_dir"]) / "final_adapter"

processor = AutoProcessor.from_pretrained(str(adapter_dir))
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
base_model = Qwen3VLForConditionalGeneration.from_pretrained(
    base_model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="sdpa",
)
model = PeftModel.from_pretrained(base_model, str(adapter_dir))
model.eval()
print("Loaded fine-tuned model from", adapter_dir)
"""))

cells.append(code("""\
# Pick one test example and compare model output to ground truth
test_manifest = [json.loads(l) for l in open("data/manifests/test.jsonl")]
example = test_manifest[0]
image = Image.open(Path("data") / example["image"]).convert("RGB")

messages = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": USER_TEXT}]},
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
).to(model.device)

with torch.no_grad():
    generated = model.generate(**inputs, max_new_tokens=512)
generated_trimmed = generated[0][inputs["input_ids"].shape[1]:]
output_text = processor.decode(generated_trimmed, skip_special_tokens=True)

print("Image:", example["image"], f"(resized {example['width']}x{example['height']}, scale={example['scale']:.4f})")
print("\\nModel output (raw):")
print(output_text)
print("\\nGround truth (resized-image coordinates):")
print(json.dumps({"defects": example["defects"]}, indent=2))
"""))

cells.append(md("""\
## 6. Back up the trained adapter to S3

The adapter only exists on this notebook instance's local disk right now --
it survives a *stop/start* of this same instance, but not if the instance
is ever deleted, and it isn't accessible from anywhere else (a different
machine, a later Bedrock import, sharing with a teammate). This copies it
to S3 so it's durable and usable outside this one instance. Nothing earlier
in this notebook touches S3 at all -- this is the only cell that does,
and it's optional.

**Requires**: the notebook instance's own IAM execution role (whichever
role you attached when launching this notebook instance) needs
`s3:PutObject` on `s3://<configs/config.yaml s3.bucket>/<s3.prefix>/*`.
This wasn't verified as already granted -- if this cell fails with
`AccessDenied`, that's what to check/request.
"""))

cells.append(code("""\
import boto3

s3 = boto3.client("s3", region_name=config["aws"]["region"])
s3_bucket = config["s3"]["bucket"]
s3_prefix = config["s3"]["prefix"]

uploaded = 0
for file_path in sorted(adapter_dir.rglob("*")):
    if file_path.is_file():
        key = f"{s3_prefix}/final_adapter/{file_path.relative_to(adapter_dir)}"
        s3.upload_file(str(file_path), s3_bucket, key)
        uploaded += 1

print(f"Uploaded {uploaded} file(s) to s3://{s3_bucket}/{s3_prefix}/final_adapter/")
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "conda_pytorch_p310", "language": "python", "name": "conda_pytorch_p310"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_DIR.mkdir(parents=True, exist_ok=True)
out_path = NB_DIR / "qwen3_vl_finetune.ipynb"
out_path.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out_path}")
