"""
Inference wrapper around the trained YOLO layout model.

`LayoutModel.detect(image)` returns a list of `Region` objects (class name,
confidence, pixel bounding box) for a single rendered page image.

If the trained weights at CFG.layout_weights are missing, we fall back to a
community DocLayNet-pretrained YOLO checkpoint pulled from the Hugging Face Hub
so the pipeline is usable before you run your own training.
"""
from __future__ import annotations
from dataclasses import dataclass
import os

from config import CFG

# A community DocLayNet-trained YOLO checkpoint used only as a fallback.
_FALLBACK_HF_REPO = "hantian/yolo-doclaynet"
_FALLBACK_HF_FILE = "yolov11m-doclaynet.pt"


@dataclass
class Region:
    label: str          # e.g. "Section-header", "Text", "Table"
    confidence: float
    bbox: tuple         # (x1, y1, x2, y2) in image pixel coordinates

    @property
    def is_heading(self) -> bool:
        return self.label in ("Title", "Section-header")

    @property
    def is_textual(self) -> bool:
        return self.label in (
            "Text", "List-item", "Title", "Section-header",
            "Caption", "Footnote", "Formula",
        )


class LayoutModel:
    def __init__(self, weights: str | None = None, conf: float | None = None):
        self.conf = conf if conf is not None else CFG.layout_conf
        weights = weights or CFG.layout_weights

        if not os.path.exists(weights):
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise FileNotFoundError(
                    f"Layout weights not found at '{weights}' and offline mode is on. "
                    f"Run `python scripts/download_models.py` once while online to fetch them."
                )
            print(f"[layout] {weights} not found; downloading fallback "
                  f"'{_FALLBACK_HF_REPO}' from Hugging Face Hub ...")
            weights = self._download_fallback()

        from ultralytics import YOLO
        self.model = YOLO(weights)
        # names dict from the checkpoint; keep as ground truth for labels
        self.names = self.model.names

    @staticmethod
    def _download_fallback() -> str:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=_FALLBACK_HF_REPO, filename=_FALLBACK_HF_FILE)

    def detect(self, image) -> list[Region]:
        """Run detection on a PIL.Image or numpy array; return Regions."""
        results = self.model.predict(image, conf=self.conf, verbose=False)
        regions: list[Region] = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = self.names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                regions.append(Region(label, float(box.conf[0]), (x1, y1, x2, y2)))
        return regions
