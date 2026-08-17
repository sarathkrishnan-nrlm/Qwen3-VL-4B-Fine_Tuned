# sagemaker_finetuning

Fine-tunes **Qwen/Qwen3-VL-4B-Instruct** (Hugging Face, open weights) via
**QLoRA** on a single SageMaker **notebook** instance
(`ml.g4dn.2xlarge`, 1x NVIDIA T4, 16GB).

## Why this replaced the Nova 2 Lite approach

This folder previously fine-tuned Amazon Nova 2 Lite via SageMaker
HyperPod recipes (see git history / `bedrock_finetuning/README.md` for
that comparison). That path was dropped after hitting a real, blocking
combination of problems specific to Nova 2 Lite: a mandatory
`ml.p5.48xlarge` (8x H100) instance with no cheaper GPU tier available
for this model at all (confirmed even Nova 2 Lite *inference* is
P5-only, unlike Nova Micro/1.0 Lite), an account GPU quota defaulting to
0 requiring a Service Quotas request with up to 24h approval time, and a
real cost floor around $63+/hr regardless of dataset size. Qwen3-VL-4B
sidesteps all of that: it's a 4B model that fits QLoRA fine-tuning on a
single, ordinary, no-quota-request `g4dn.2xlarge` T4 instance.

## Architecture

```
source_data/jsonl/{train,test}.jsonl        (copied from bedrock_finetuning --
source_data/raw/{train,test}/images/         same 6 defect classes, same
                                              canonical labels, same source
                                              images -- see "Self-contained"
                                              below for why it's a copy)
              |
   scripts/prepare_data.py
   (resize to max 1280px, rescale every bbox by the same factor --
    see "Known tradeoff" below)
              |
              v
   data/manifests/{train,test}.jsonl + data/images_resized/
              |
              v
   scripts/train_qwen_lora.py
   (QLoRA: 4-bit base model + LoRA adapters, single T4)
              |
              v
   runs/qwen3-vl-4b-defect-lora/final_adapter/
   (a PEFT adapter -- load with Qwen3VLForConditionalGeneration +
    PeftModel.from_pretrained, no Bedrock import step needed at all)
```

`notebooks/qwen3_vl_finetune.ipynb` runs the whole thing end-to-end,
cell by cell, in a SageMaker notebook instance -- that's the main
deliverable meant to be copy-pasted in.

## Self-contained: no separate bedrock_finetuning/ upload needed

`source_data/` is a **copy** of `bedrock_finetuning/data/jsonl/{train,test}.jsonl`
and `bedrock_finetuning/data/raw/{train,test}/images/` (191 images, ~227MB),
made so this whole `sagemaker_finetuning/` folder can be uploaded to a
notebook instance on its own -- nothing needs to be fetched from
`bedrock_finetuning/` separately at setup time.

This is a snapshot, not a live link: if `bedrock_finetuning`'s dataset
changes later (more labeled images, corrected boxes, etc.), re-copy
`source_data/` by hand to pick up the update -- there's no mechanism
here that keeps the two in sync automatically. If you'd rather have that
live link back instead of a self-contained copy, point
`configs/config.yaml`'s `data.train_jsonl`/etc. back at
`../bedrock_finetuning/data/...`.

## Known, deliberate tradeoff: image resizing

Real source images run up to **9028x4620px**. A single T4 (16GB)
fine-tuning a 4B VLM cannot take that directly -- Qwen3-VL's
dynamic-resolution vision encoder would generate far too many vision
tokens per image and OOM regardless of QLoRA. `prepare_data.py` resizes
every image down to **1280px max dimension** (configurable via
`configs/config.yaml` -> `data.max_dimension`) and rescales every
ground-truth box by the same factor.

This is a real cost, not a minor detail: verified directly against the
actual data that a `Micro_Crack` box shrinks from **37x48px to
5x7px** at this resize factor. V_Crack and Micro_Crack were already
established (in the Bedrock/Nova work) to be barely detectable even at
full resolution. If this model's recall on those two classes comes out
poor, the fix is **tiling at native resolution** -- crop into
overlapping regions before feeding the model, the same strategy the
RT-DETR pipeline in `single_defect_bedrock/` already proved works for
exactly this problem -- not further shrinking the resize target or
tuning other hyperparameters.

## 1. Prerequisites

- A SageMaker **notebook instance** on `ml.g4dn.2xlarge`, CUDA-enabled
  kernel (e.g. `conda_pytorch_p310`).
- No GPU quota request needed -- unlike `ml.p5.48xlarge`, `g4dn` family
  instances aren't subject to the same default-0 quota that blocked the
  Nova path.
- Upload this whole `sagemaker_finetuning/` folder to the notebook
  instance -- that's it, nothing else needs to come along separately.
  `source_data/` (the labeled dataset) is already included; you don't
  need `bedrock_finetuning/` present on the notebook instance at all.

## 2. Run it

Open `notebooks/qwen3_vl_finetune.ipynb` in the SageMaker notebook
instance and run cells top to bottom:

1. **Environment setup** -- installs `transformers` from source (Qwen3-VL
   isn't in a released PyPI version as of writing), plus `peft`,
   `bitsandbytes`, `accelerate`.
2. **(Optional) Pull training data from S3** -- skip this if you already
   uploaded `source_data/` directly (browser upload, or it came with the
   folder). Only needed if you used S3 as a relay instead -- often more
   reliable than a browser upload for ~227MB across 191 files. Requires
   having already run `aws s3 sync source_data/ s3://.../source_data/`
   from your own local machine first, and the notebook instance's IAM
   execution role having `s3:GetObject`/`s3:ListBucket` on that bucket/prefix.
3. **Data prep** -- runs `scripts/prepare_data.py`.
4. **Train** -- runs `scripts/train_qwen_lora.py`. QLoRA: 4-bit (NF4)
   quantized base model, LoRA adapters on the language-model backbone's
   attention/MLP projections only (not the vision encoder), batch size 1
   with gradient accumulation (both for T4 memory headroom and because
   Qwen-VL's per-image `pixel_values`/`image_grid_thw` shapes vary by
   image, which batch size 1 sidesteps needing to pad/collate).
5. **Quick inference test** -- loads the resulting adapter and runs it on
   one held-out test image as a sanity check.
6. **Back up the trained adapter to S3** (optional) -- the adapter only
   exists on this notebook instance's local disk otherwise: it survives a
   stop/start of the same instance, but not a delete, and isn't
   accessible from anywhere else. Requires the notebook instance's own
   IAM execution role to have `s3:PutObject` on `configs/config.yaml`'s
   `s3.bucket`/`s3.prefix` -- not verified as already granted, since it
   depends on whichever role you attached when launching the instance.

Each step can also be run standalone from a notebook terminal:
```bash
cd scripts
python3 prepare_data.py
python3 train_qwen_lora.py
```

## 3. What's not built yet

- **Full evaluation loop**: the notebook's inference cell checks one
  image as a sanity check, not the metrics-over-the-whole-test-set that
  `bedrock_finetuning/scripts/evaluate.py` computes (Precision/Recall/F1/
  mAP). Extending it into a real eval loop is the natural next step --
  same shape of logic, just calling `model.generate()` locally per test
  image instead of a Bedrock Converse API call.
- **Mapping predictions back to original-image coordinates**: model
  output is in resized-image coordinate space. Each manifest record
  carries its own `scale` field precisely so this is recoverable
  (`original_coord = resized_coord / scale`) -- not yet wired into a
  script, since no evaluation loop exists yet to need it.
- **LoRA target module names**: `scripts/qwen_dataset.py`'s
  `find_lora_target_modules()` introspects the actual loaded model for
  matching Linear-layer names rather than trusting the hardcoded list
  (`q_proj`, `k_proj`, etc.) blindly, since Qwen3-VL's exact internal
  naming wasn't independently verified beyond its public usage examples
  -- it'll print a warning and fall back to all discovered Linear layers
  if none of the candidates match, rather than silently training zero
  LoRA parameters.
- **Chat-template prompt/completion split assumption**: the label-masking
  logic in `qwen_dataset.py` assumes tokenizing the full conversation
  produces the same prefix as tokenizing the prompt alone -- a standard
  assumption for ChatML-style templates, but it's asserted at runtime
  (raises immediately if violated) rather than something that could be
  verified here without a live GPU to actually run the tokenizer against.

None of this was tested against a live T4/Qwen3-VL run while building it
(no GPU available in this environment) -- `prepare_data.py` was fully
verified against the real 191-image dataset (exact resize dimensions and
bbox rescaling checked against hand-computed expected values), and the
LoRA-target-discovery and label-building logic were unit-tested against
real `torch.nn.Module`/JSON inputs, but the actual training loop's first
real run will be the first time it's exercised against the real model
and real GPU.

## Files

- `source_data/` -- copy of `bedrock_finetuning`'s labeled dataset (191
  images, ~227MB), so this folder is self-contained. See "Self-contained"
  above.
- `configs/config.yaml` -- all paths, resize target, QLoRA hyperparameters, training config.
- `scripts/prepare_data.py` -- resize + bbox rescale.
- `scripts/qwen_dataset.py` -- system prompt (copied from
  `bedrock_finetuning/configs/prompts.py` for continuity, not
  cross-imported -- this folder stays standalone), PyTorch `Dataset` with
  SFT label masking, LoRA target-module discovery.
- `scripts/train_qwen_lora.py` -- the QLoRA training script.
- `scripts/_build_notebook.py` -- one-off generator for the notebook
  (edit cell content here and re-run if you'd rather not hand-edit the
  `.ipynb` JSON directly in Jupyter).
- `notebooks/qwen3_vl_finetune.ipynb` -- the main deliverable.
