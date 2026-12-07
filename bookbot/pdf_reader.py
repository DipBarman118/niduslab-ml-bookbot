"""PDF ingestion module for Machine_Learning_Essentials.pdf.

Extracts narrative text, intact Markdown tables (via pdfplumber), numbered
formulas, worked examples, and merges searchable figure descriptions from
data/figures_catalog.json. Always uses 1-based PDF page numbers (1-48).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import fitz  # PyMuPDF
import pdfplumber

ElementType = Literal["text", "table", "figure", "formula", "worked_example"]

SECTION_RE = re.compile(r"^((?:\d+\.\d+|A\.\d+))\s+([A-Z0-9k][^\n]{1,80})$")
CHAPTER_RE = re.compile(r"^(?:Chapter\s+\d+|Appendix\s+A)[:\s]+(.+)$", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"Table\s+((?:\d+\.\d+\.\d+|A\.\d+\.\d+))\.?\s*([^\n]*)")
FORMULA_NUM_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*$")
WORKED_EXAMPLE_RE = re.compile(r"Worked\s+Example[:\s]+([^\n]+)", re.IGNORECASE)


@dataclass
class DocumentElement:
    """A single structured unit extracted from the PDF."""

    content: str
    section: str
    page: int  # 1-based PDF page number (1..48)
    type: ElementType
    label: str = ""


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    return text.replace("|", "\\|")


def _normalize_confusion_matrix(rows: list[list[str]]) -> list[list[str]]:
    """Fix rotated 'Actual' header artifacts in Table 5.3.1."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [_clean_cell(c) for c in row]
        if len(cells) >= 4 and cells[0] in {"", "A", "c", "t", "u", "a", "l", "Actual"}:
            cells = cells[1:]
        if any(cells):
            cleaned_rows.append(cells)

    if cleaned_rows and len(cleaned_rows[0]) == 3:
        if cleaned_rows[0][0] in {"", "Predicted", "Actual"}:
            cleaned_rows[0][0] = "Actual \\ Predicted"
    return cleaned_rows


def _rows_to_markdown(rows: list[list[str]], table_label: str) -> str:
    """Convert extracted table rows into a clean, intact Markdown table."""
    if table_label == "Table 5.3.1":
        rows = _normalize_confusion_matrix(rows)
    else:
        rows = [[_clean_cell(c) for c in row] for row in rows if any(_clean_cell(c) for c in row)]

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]

    merged: list[list[str]] = [padded[0]]
    for row in padded[1:]:
        non_empty = [i for i, val in enumerate(row) if val]
        if row[0] == "" and len(non_empty) == 1 and len(merged) > 1:
            idx = non_empty[0]
            merged[-1][idx] = f"{merged[-1][idx]} {row[idx]}".strip()
        else:
            merged.append(row)

    header = "| " + " | ".join(merged[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in merged[1:]]
    return "\n".join([header, separator, *body])


def _extract_tables_from_page(
    plumber_page: pdfplumber.page.Page,
    fitz_page: fitz.Page,
    page_text: str,
    page_num: int,
    current_section: str,
) -> tuple[list[DocumentElement], list[tuple[float, float, float, float]]]:
    """Extract all tables on a single page using booktabs-friendly settings."""
    captions = list(TABLE_CAPTION_RE.finditer(page_text))
    if not captions:
        return [], []

    table_settings = {
        "vertical_strategy": "text",
        "horizontal_strategy": "lines",
        "intersection_tolerance": 5,
        "snap_tolerance": 4,
        "join_tolerance": 4,
    }
    fallback_settings = {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "snap_tolerance": 4,
    }

    # Locate each "Table X.Y.Z" caption vertically so pdfplumber never merges elements above it
    caption_tops: list[float] = []
    for cap in captions:
        rects = fitz_page.search_for(f"Table {cap.group(1)}")
        caption_tops.append(rects[0].y0 if rects else 0.0)

    elements: list[DocumentElement] = []
    bboxes: list[tuple[float, float, float, float]] = []

    for idx, caption_match in enumerate(captions):
        table_num = caption_match.group(1)
        caption_tail = caption_match.group(2).strip()
        label = f"Table {table_num}"
        caption_line = f"{label}. {caption_tail}".strip()

        top_y = caption_tops[idx]
        bottom_y = (
            caption_tops[idx + 1]
            if idx + 1 < len(caption_tops) and caption_tops[idx + 1] > top_y
            else plumber_page.height
        )
        region = plumber_page.crop((0, max(0.0, top_y - 2), plumber_page.width, bottom_y))

        found_tables = region.find_tables(table_settings=table_settings)
        if not found_tables:
            found_tables = region.find_tables(table_settings=fallback_settings)

        markdown_body = ""
        if found_tables:
            tbl = found_tables[0]
            raw_rows = tbl.extract() or []
            markdown_body = _rows_to_markdown(raw_rows, label)
            bboxes.append(tbl.bbox)

        if markdown_body:
            content = f"{caption_line}\n\n{markdown_body}"
            elements.append(
                DocumentElement(
                    content=content,
                    section=current_section,
                    page=page_num,
                    type="table",
                    label=label,
                )
            )

    return elements, bboxes


def _bbox_overlaps(
    block_bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
) -> bool:
    bx0, by0, bx1, by1 = block_bbox
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if bx1 > tx0 - 2 and bx0 < tx1 + 2 and by1 > ty0 - 2 and by0 < ty1 + 2:
            return True
    return False


def _detect_section(line: str, current_section: str) -> str:
    stripped = line.strip()
    if not stripped:
        return current_section
    sec_match = SECTION_RE.match(stripped)
    if sec_match:
        return f"{sec_match.group(1)} {sec_match.group(2).strip()}"
    chap_match = CHAPTER_RE.match(stripped)
    if chap_match:
        return stripped
    return current_section


def _is_header_or_footer(block_text: str, y0: float, page_height: float) -> bool:
    stripped = block_text.strip()
    if not stripped:
        return True
    if y0 < page_height * 0.07 and len(stripped) < 80:
        return True
    if y0 > page_height * 0.91 and re.fullmatch(r"(?:\d+|[ivxlcdm]+)", stripped.lower()):
        return True
    return False


def load_figures_catalog(catalog_path: str | Path) -> list[DocumentElement]:
    """Load committed searchable descriptions for all 18 figures."""
    path = Path(catalog_path)
    if not path.exists():
        raise FileNotFoundError(f"Figures catalog not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        entries = json.load(fh)

    figures: list[DocumentElement] = []
    for item in entries:
        content = (
            f"{item['label']}. {item['caption']}\n"
            f"Visual details: {item['description']}"
        )
        figures.append(
            DocumentElement(
                content=content,
                section=item["section"],
                page=int(item["page"]),
                type="figure",
                label=item["label"],
            )
        )
    return figures


def read_book_pdf(
    pdf_path: str | Path,
    figures_catalog_path: str | Path = "data/figures_catalog.json",
) -> list[DocumentElement]:
    """Parse Machine_Learning_Essentials.pdf into structured DocumentElements."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF file not found at '{path}'. Place Machine_Learning_Essentials.pdf in data/."
        )

    try:
        fitz_doc = fitz.open(path)
    except Exception as exc:
        raise RuntimeError(f"Unable to open PDF '{path}': {exc}") from exc

    elements: list[DocumentElement] = []
    current_section = "Front Matter"

    try:
        with pdfplumber.open(path) as plumber_doc:
            for page_idx in range(len(fitz_doc)):
                pdf_page_num = page_idx + 1  # Exact 1-based PDF page (1..48)
                fitz_page = fitz_doc[page_idx]
                plumber_page = plumber_doc.pages[page_idx]
                page_height = fitz_page.rect.height

                raw_page_text = fitz_page.get_text("text") or ""

                # Skip Table of Contents pages (PDF pp. 3-4) to avoid noisy retrieval hits
                if pdf_page_num in {3, 4}:
                    continue

                for line in raw_page_text.splitlines():
                    candidate = _detect_section(line, current_section)
                    if candidate != current_section:
                        current_section = candidate
                        break

                table_elements, table_bboxes = _extract_tables_from_page(
                    plumber_page=plumber_page,
                    fitz_page=fitz_page,
                    page_text=raw_page_text,
                    page_num=pdf_page_num,
                    current_section=current_section,
                )
                elements.extend(table_elements)

                blocks = fitz_page.get_text("blocks")
                blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

                page_narrative_parts: list[str] = []

                for block in blocks:
                    x0, y0, x1, y1, text, *_ = block
                    if _is_header_or_footer(text, y0, page_height):
                        continue
                    if _bbox_overlaps((x0, y0, x1, y1), table_bboxes):
                        continue

                    cleaned = re.sub(r"[ \t]+", " ", text).strip()
                    if not cleaned:
                        continue

                    first_line = cleaned.splitlines()[0].strip()
                    new_section = _detect_section(first_line, current_section)
                    if new_section != current_section:
                        if page_narrative_parts:
                            elements.append(
                                DocumentElement(
                                    content="\n\n".join(page_narrative_parts),
                                    section=current_section,
                                    page=pdf_page_num,
                                    type="text",
                                )
                            )
                            page_narrative_parts = []
                        current_section = new_section

                    if WORKED_EXAMPLE_RE.search(cleaned):
                        if page_narrative_parts:
                            elements.append(
                                DocumentElement(
                                    content="\n\n".join(page_narrative_parts),
                                    section=current_section,
                                    page=pdf_page_num,
                                    type="text",
                                )
                            )
                            page_narrative_parts = []
                        elements.append(
                            DocumentElement(
                                content=cleaned,
                                section=current_section,
                                page=pdf_page_num,
                                type="worked_example",
                            )
                        )
                        continue

                    if FORMULA_NUM_RE.search(cleaned):
                        elements.append(
                            DocumentElement(
                                content=cleaned,
                                section=current_section,
                                page=pdf_page_num,
                                type="formula",
                            )
                        )
                        continue

                    page_narrative_parts.append(cleaned)

                if page_narrative_parts:
                    elements.append(
                        DocumentElement(
                            content="\n\n".join(page_narrative_parts),
                            section=current_section,
                            page=pdf_page_num,
                            type="text",
                        )
                    )
    finally:
        fitz_doc.close()

    figure_elements = load_figures_catalog(figures_catalog_path)
    elements.extend(figure_elements)
    elements.sort(key=lambda el: el.page)
    return elements