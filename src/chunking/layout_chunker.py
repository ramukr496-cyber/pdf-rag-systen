"""
Layout-aware chunking.

Instead of blindly splitting a PDF every N characters, we use the layout model's
understanding of the page:

  1. Render each page to an image (PyMuPDF).
  2. Detect layout regions with the trained model (Title, Section-header, Text,
     List-item, Table, Caption, ...).
  3. Order regions in natural reading order (column-aware).
  4. Extract the actual text inside each region box from the PDF text layer.
  5. Group regions into *sections*: a Title/Section-header opens a new section,
     and following textual regions belong to it until the next heading.
  6. Emit chunks per section, splitting overly long sections with overlap while
     keeping the section title on every sub-chunk (great for retrieval).

Each Chunk carries rich metadata (source section title, page, region types,
bbox, order) so the vector DB stores structure, not just text.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import os

import fitz  # PyMuPDF

from config import CFG
from ..layout_model import LayoutModel, Region


@dataclass
class Chunk:
    text: str
    section_title: str
    page: int
    doc_name: str
    region_types: list[str] = field(default_factory=list)
    order: int = 0
    bbox: tuple | None = None

    def to_properties(self) -> dict:
        return {
            "text": self.text,
            "section_title": self.section_title,
            "page": self.page,
            "doc_name": self.doc_name,
            "region_types": self.region_types,
            "order": self.order,
        }


def _reading_order(regions: list[Region], page_width: float) -> list[Region]:
    """Column-aware top-to-bottom, left-to-right ordering.

    A page is treated as two-column ONLY when several regions are genuinely
    confined to the left half AND several to the right half. Full-width regions
    (which cross the page midline — e.g. paragraphs, headers spanning the page)
    keep the page single-column, so we simply sort those top-to-bottom. This
    avoids scrambling normal single-column documents whose wide text blocks would
    otherwise look like a "right column" by their center point.
    """
    if not regions:
        return []
    mid = page_width / 2.0
    left_only = [r for r in regions if r.bbox[2] <= mid]   # fully in left half
    right_only = [r for r in regions if r.bbox[0] >= mid]  # fully in right half

    if len(left_only) >= 2 and len(right_only) >= 2:
        left_only.sort(key=lambda r: r.bbox[1])
        right_only.sort(key=lambda r: r.bbox[1])
        return left_only + right_only

    return sorted(regions, key=lambda r: r.bbox[1])


class LayoutChunker:
    def __init__(self, model: LayoutModel | None = None):
        self.model = model or LayoutModel()
        self.dpi = CFG.render_dpi
        self.scale = self.dpi / 72.0  # PDF points -> rendered pixels
        self.max_chars = CFG.max_chunk_chars
        self.overlap = CFG.chunk_overlap_chars

    # ---- text extraction ----
    def _text_in_box(self, page: "fitz.Page", bbox_px: tuple) -> str:
        # convert pixel bbox back to PDF point coordinates
        x1, y1, x2, y2 = (v / self.scale for v in bbox_px)
        rect = fitz.Rect(x1, y1, x2, y2)
        text = page.get_text("text", clip=rect)
        return " ".join(text.split()).strip()

    def _table_in_box(self, page: "fitz.Page", bbox_px: tuple) -> str:
        """Extract a table region as pipe-delimited rows when possible."""
        x1, y1, x2, y2 = (v / self.scale for v in bbox_px)
        rect = fitz.Rect(x1, y1, x2, y2)
        try:
            found = page.find_tables(clip=rect)
            rows = []
            for tbl in found.tables:
                for row in tbl.extract():
                    cells = [(c or "").strip() for c in row]
                    if any(cells):
                        rows.append(" | ".join(cells))
            if rows:
                return "\n".join(rows)
        except Exception:
            pass
        return self._text_in_box(page, bbox_px)

    # ---- splitting ----
    def _split_long(self, title: str, body: str) -> list[str]:
        if len(body) <= self.max_chars:
            return [body]
        pieces, start = [], 0
        step = self.max_chars - self.overlap
        while start < len(body):
            pieces.append(body[start:start + self.max_chars])
            start += step
        return pieces

    # ---- main entry ----
    def chunk_pdf(self, pdf_path: str) -> list[Chunk]:
        doc_name = os.path.basename(pdf_path)
        doc = fitz.open(pdf_path)
        chunks: list[Chunk] = []
        order = 0

        # running section state carries across pages
        cur_title = "Introduction"
        cur_parts: list[str] = []
        cur_types: list[str] = []
        cur_page = 1
        cur_bbox = None

        def flush():
            nonlocal order, cur_parts, cur_types, cur_bbox
            body = "\n".join(p for p in cur_parts if p).strip()
            if not body:
                cur_parts, cur_types = [], []
                return
            for piece in self._split_long(cur_title, body):
                text = f"{cur_title}\n\n{piece}" if cur_title else piece
                chunks.append(Chunk(
                    text=text, section_title=cur_title, page=cur_page,
                    doc_name=doc_name, region_types=list(dict.fromkeys(cur_types)),
                    order=order, bbox=cur_bbox,
                ))
                order += 1
            cur_parts, cur_types = [], []

        for pno in range(len(doc)):
            page = doc[pno]
            pix = page.get_pixmap(dpi=self.dpi)
            from PIL import Image
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

            regions = self.model.detect(img)
            regions = [r for r in regions
                       if r.label not in ("Page-header", "Page-footer", "Picture")]
            regions = _reading_order(regions, pix.width)

            for r in regions:
                if r.label == "Table":
                    content = self._table_in_box(page, r.bbox)
                elif r.is_textual:
                    content = self._text_in_box(page, r.bbox)
                else:
                    content = ""
                if not content:
                    continue

                if r.is_heading:
                    flush()  # close previous section
                    cur_title = content[:200]
                    cur_page = pno + 1
                    cur_bbox = r.bbox
                    cur_types = [r.label]
                else:
                    cur_parts.append(content)
                    cur_types.append(r.label)

        flush()
        doc.close()
        return chunks


def chunk_many(pdf_paths: Iterable[str], model: LayoutModel | None = None) -> list[Chunk]:
    chunker = LayoutChunker(model=model)
    all_chunks = []
    for p in pdf_paths:
        all_chunks.extend(chunker.chunk_pdf(p))
    return all_chunks
