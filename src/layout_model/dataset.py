"""
Prepare the DocLayNet dataset for YOLO training.

DocLayNet (https://github.com/DS4SD/DocLayNet) is an 80k-page human-annotated
document-layout dataset with 11 classes. It ships in COCO format. YOLO needs
one .txt per image with normalized `cls cx cy w h` rows and a data.yaml.

Two ways to get a YOLO-ready copy:

  1. Download an already-converted YOLO version (fastest), e.g. the community
     mirror `hantian/yolo-doclaynet` on the Hugging Face Hub, which contains
     images/ , labels/ and a data.yaml. Then point train.py at that data.yaml.

  2. Convert the official COCO release yourself with `coco_to_yolo()` below.

This module gives you the converter plus a canonical class order that MUST match
config.CFG.layout_classes and the order used at inference time.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

# Canonical DocLayNet class order (index == YOLO class id)
CLASSES = [
    "Caption", "Footnote", "Formula", "List-item", "Page-footer",
    "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
]


def write_data_yaml(root: str, out_yaml: str = "data.yaml") -> str:
    """Write a YOLO data.yaml describing train/val/test splits under `root`."""
    root = os.path.abspath(root)
    content = {
        "path": root,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: c for i, c in enumerate(CLASSES)},
    }
    import yaml
    path = os.path.join(root, out_yaml)
    with open(path, "w") as f:
        yaml.safe_dump(content, f, sort_keys=False)
    print(f"[dataset] wrote {path}")
    return path


def coco_to_yolo(coco_json: str, images_dir: str, out_labels_dir: str) -> None:
    """Convert one COCO annotation file to YOLO txt labels.

    DocLayNet category ids are 1-based and follow the CLASSES order above.
    """
    os.makedirs(out_labels_dir, exist_ok=True)
    with open(coco_json) as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    # map coco category_id -> yolo class index (0-based)
    cat_id_to_idx = {}
    for cat in coco["categories"]:
        name = cat["name"]
        if name in CLASSES:
            cat_id_to_idx[cat["id"]] = CLASSES.index(name)

    per_image: dict[int, list[str]] = {}
    for ann in coco["annotations"]:
        img = images[ann["image_id"]]
        w, h = img["width"], img["height"]
        x, y, bw, bh = ann["bbox"]  # COCO: top-left x,y + width,height
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        nw, nh = bw / w, bh / h
        idx = cat_id_to_idx.get(ann["category_id"])
        if idx is None:
            continue
        per_image.setdefault(ann["image_id"], []).append(
            f"{idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        )

    for img_id, rows in per_image.items():
        stem = Path(images[img_id]["file_name"]).stem
        with open(os.path.join(out_labels_dir, f"{stem}.txt"), "w") as f:
            f.write("\n".join(rows))
    print(f"[dataset] converted {len(per_image)} images -> {out_labels_dir}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="DocLayNet COCO->YOLO converter")
    p.add_argument("--coco", required=True, help="path to COCO json (e.g. train.json)")
    p.add_argument("--images", required=True, help="images dir for this split")
    p.add_argument("--out", required=True, help="output labels dir")
    args = p.parse_args()
    coco_to_yolo(args.coco, args.images, args.out)
