"""
Train / fine-tune the document-layout detection model on DocLayNet.

We use Ultralytics YOLO11 detection as the backbone. It is a strong, fast,
easily-trainable object detector and it treats every layout region
(Title, Section-header, Text, Table, List-item, Figure, ...) as a detectable
object — which is exactly what "identify the PDF's sections and layout" means.

Usage
-----
    python -m src.layout_model.train \
        --data /path/to/doclaynet/data.yaml \
        --model yolo11m.pt \
        --epochs 50 --imgsz 1024 --batch 8

The best checkpoint is copied to LAYOUT_WEIGHTS (default models/doclaynet_yolo.pt),
which the rest of the pipeline loads for inference.
"""
from __future__ import annotations
import argparse
import os
import shutil

from config import CFG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to DocLayNet data.yaml")
    ap.add_argument("--model", default="yolo11m.pt",
                    help="base weights: yolo11n/s/m/l/x.pt (downloaded automatically)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024,
                    help="documents need high resolution; 1024+ recommended")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' for GPU, 'cpu' for CPU")
    ap.add_argument("--project", default="runs/layout")
    ap.add_argument("--name", default="doclaynet")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=15,
        # documents are dense: reduce aggressive augmentation that hurts text
        mosaic=0.3,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,      # never mirror a document — text becomes meaningless
        flipud=0.0,
    )

    best = os.path.join(args.project, args.name, "weights", "best.pt")
    if os.path.exists(best):
        os.makedirs(os.path.dirname(CFG.layout_weights), exist_ok=True)
        shutil.copy(best, CFG.layout_weights)
        print(f"[train] best weights copied to {CFG.layout_weights}")
    else:
        print(f"[train] WARNING: could not find {best}")
    return results


if __name__ == "__main__":
    main()
