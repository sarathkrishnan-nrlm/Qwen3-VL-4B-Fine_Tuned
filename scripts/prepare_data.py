#!/usr/bin/env python3
"""Prepares solar panel EL defect data for Qwen3-VL-4B-Instruct LoRA
fine-tuning: resizes each source image down to a fixed max dimension
(default 1280px on the long side) and rescales every ground-truth
bounding box by the same factor.

Source of truth is bedrock_finetuning's already-prepared, already-
deduplicated, correctly-labeled dataset (data/jsonl/{train,test}.jsonl +
data/raw/{split}/images/) -- same 6 defect classes, same canonical
label names, same source images. This script only adds the resize step
that's new for this pipeline: the original images (up to 9028x4620) are
too large to fine-tune a 4B VLM on a single 16GB T4 without it, but
resizing necessarily shrinks small defects (V_Crack, Micro_Crack) along
with everything else -- this is a known, accepted tradeoff (see
README.md), not something this script tries to work around.

Output per split, under data/:
  data/images_resized/{split}/<filename>.jpg   -- resized images
  data/manifests/{split}.jsonl                  -- one record per image:
    {"image": "images_resized/train/<filename>.jpg",
     "orig_width": ..., "orig_height": ...,
     "width": ..., "height": ...,             # resized dimensions
     "scale": ...,                             # resize factor applied
     "defects": [{"type": ..., "bbox": [x1,y1,x2,y2]}]}  # in RESIZED coords
Keeping orig_width/orig_height/scale in the manifest means predictions
made on a resized image can always be mapped back to original-image
coordinates later (divide by scale) -- same "always be able to recover
original coordinates" principle used throughout this project's other
pipelines (tiling, strategy pattern).

Usage:
    python3 prepare_data.py
    python3 prepare_data.py --max-dimension 1024
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import load_config, resolve_path
from utils.logger import get_logger

logger = get_logger(__name__)


def resize_image_and_boxes(
    image_path: Path, defects: list[dict], max_dimension: int
) -> tuple[Image.Image, list[dict], dict]:
    """Resize one image (preserving aspect ratio, downscale-only) and
    rescale its defects' boxes by the same factor.

    Returns (resized_image, rescaled_defects, meta) where meta has
    orig_width/orig_height/width/height/scale.
    """
    with Image.open(image_path) as im:
        image = im.convert("RGB")
        orig_w, orig_h = image.size

    scale = min(1.0, max_dimension / max(orig_w, orig_h))
    new_w, new_h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
    resized = image.resize((new_w, new_h), Image.LANCZOS)

    rescaled_defects = []
    for d in defects:
        x1, y1, x2, y2 = d["bbox"]
        bbox = [
            max(0, min(new_w, round(x1 * scale))),
            max(0, min(new_h, round(y1 * scale))),
            max(0, min(new_w, round(x2 * scale))),
            max(0, min(new_h, round(y2 * scale))),
        ]
        rescaled_defects.append({"type": d["type"], "bbox": bbox})

    meta = {"orig_width": orig_w, "orig_height": orig_h, "width": new_w, "height": new_h, "scale": scale}
    return resized, rescaled_defects, meta


def process_split(
    split_jsonl: Path, raw_images_dir: Path, output_images_dir: Path, output_manifest: Path, max_dimension: int
) -> None:
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in split_jsonl.read_text().splitlines() if line.strip()]
    logger.info("%s: %d source record(s)", split_jsonl.name, len(records))

    manifest_lines = []
    total_boxes = 0
    for record in tqdm(records, desc=f"Resizing {split_jsonl.stem}"):
        uri = record["messages"][0]["content"][0]["image"]["source"]["s3Location"]["uri"]
        filename = Path(urlparse(uri).path).name
        image_path = raw_images_dir / filename
        if not image_path.exists():
            raise FileNotFoundError(f"{split_jsonl.name} references {filename} but it's not in {raw_images_dir}")

        defects = json.loads(record["messages"][1]["content"][0]["text"])["defects"]
        resized, rescaled_defects, meta = resize_image_and_boxes(image_path, defects, max_dimension)

        out_path = output_images_dir / filename
        resized.save(out_path, format="JPEG", quality=95)

        manifest_lines.append({
            "image": str(out_path.relative_to(output_manifest.parent.parent)),
            **meta,
            "defects": rescaled_defects,
        })
        total_boxes += len(rescaled_defects)

    with output_manifest.open("w", encoding="utf-8") as f:
        for line in manifest_lines:
            f.write(json.dumps(line) + "\n")

    logger.info("%s: wrote %d record(s), %d total box(es), resized images -> %s",
                output_manifest.name, len(manifest_lines), total_boxes, output_images_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-dimension", type=int, default=None, help="Overrides data.max_dimension in config.yaml")
    parser.add_argument("--config", default=None, type=Path, help="Path to config.yaml (default: configs/config.yaml)")
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    max_dimension = args.max_dimension or config["data"]["max_dimension"]
    logger.info("Resizing to max dimension: %dpx (long side, aspect ratio preserved, downscale-only)", max_dimension)

    for split in ("train", "test"):
        split_jsonl = resolve_path(config["data"][f"{split}_jsonl"])
        raw_images_dir = resolve_path(config["data"][f"{split}_images_dir"])
        output_images_dir = resolve_path(f"data/images_resized/{split}")
        output_manifest = resolve_path(f"data/manifests/{split}.jsonl")
        process_split(split_jsonl, raw_images_dir, output_images_dir, output_manifest, max_dimension)


if __name__ == "__main__":
    main()
