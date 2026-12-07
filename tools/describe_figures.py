"""Render vector-drawn figure pages to PNGs and describe them with Gemini Vision.

Usage:
    python tools/describe_figures.py --render-only
    python tools/describe_figures.py --describe --output data/figures_catalog.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import fitz  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types

# All 18 figures in Machine_Learning_Essentials.pdf with exact PDF page numbers (1-48)
FIGURE_INDEX = [
    ("Figure 1.5.1", "1.5 The Machine Learning Workflow", 8),
    ("Figure 2.2.1", "2.2 Probability and Uncertainty", 12),
    ("Figure 2.3.1", "2.3 Optimisation", 13),
    ("Figure 3.2.1", "3.2 Fitting by Least Squares", 16),
    ("Figure 3.3.1", "3.3 Flexibility, Underfitting and Overfitting", 17),
    ("Figure 3.4.1", "3.4 The Bias–Variance Trade-off", 18),
    ("Figure 4.1.1", "4.1 Logistic Regression", 21),
    ("Figure 5.2.1", "5.2 Cross-Validation", 25),
    ("Figure 5.3.1", "5.3 Measuring Classification Performance", 27),
    ("Figure 5.5.1", "5.5 Diagnosing Problems", 27),
    ("Figure 6.1.1", "6.1 k-Nearest Neighbours", 29),
    ("Figure 7.1.1", "7.1 Decision Trees", 33),
    ("Figure 7.1.2", "7.1 Decision Trees", 34),
    ("Figure 7.3.1", "7.3 Support Vector Machines", 36),
    ("Figure 8.1.1", "8.1 From Neurons to Networks", 39),
    ("Figure 8.2.1", "8.2 Activation Functions", 39),
    ("Figure 9.1.1", "9.1 Clustering", 43),
    ("Figure 9.3.1", "9.3 Dimensionality Reduction", 45),
]

VISION_PROMPT_TEMPLATE = """Inspect {label} on this rendered textbook page from "Machine Learning Essentials".
Return valid JSON with two keys:
- "caption": the exact printed caption of {label} (without the "Figure X.Y.Z." prefix)
- "description": a detailed, searchable description of every visual element inside {label}:
  all axis labels, numeric values, equations, legends, AUC scores, threshold values,
  tree branches/leaf decisions, node counts, and annotations. Do not omit numbers shown only inside the figure.
"""


def render_figure_pages(pdf_path: Path, out_dir: Path, dpi: int = 200) -> dict[int, Path]:
    """Render each unique PDF page that contains a figure into a high-res PNG."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at '{pdf_path}'.")

    out_dir.mkdir(parents=True, exist_ok=True)
    unique_pages = sorted({page for _, _, page in FIGURE_INDEX})
    rendered: dict[int, Path] = {}

    doc = fitz.open(pdf_path)
    try:
        for pdf_page in unique_pages:
            page = doc[pdf_page - 1]
            pix = page.get_pixmap(dpi=dpi)
            png_path = out_dir / f"pdf_page_{pdf_page:02d}.png"
            pix.save(png_path)
            rendered[pdf_page] = png_path
    finally:
        doc.close()

    return rendered


def describe_all_figures(
    rendered_pages: dict[int, Path],
    model_name: str,
    api_key: str,
) -> list[dict]:
    """Send each rendered figure page to Gemini Vision and collect structured JSON descriptions."""
    client = genai.Client(api_key=api_key)
    catalog: list[dict] = []

    for label, section, pdf_page in FIGURE_INDEX:
        img_bytes = rendered_pages[pdf_page].read_bytes()
        prompt = VISION_PROMPT_TEMPLATE.format(label=label)
        response = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        parsed = json.loads(response.text)
        catalog.append(
            {
                "label": label,
                "section": section,
                "page": pdf_page,
                "caption": parsed["caption"].strip(),
                "description": parsed["description"].strip(),
            }
        )
        print(f"Described {label} (PDF p. {pdf_page})")

    return catalog


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Render and describe textbook figures.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path(os.getenv("BOOK_PDF_PATH", "data/Machine_Learning_Essentials.pdf")),
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=Path("data/figure_renders"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.getenv("FIGURES_CATALOG_PATH", "data/figures_catalog.json")),
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Only render figure pages to PNG without calling Gemini Vision.",
    )
    args = parser.parse_args()

    rendered = render_figure_pages(args.pdf, args.render_dir)
    print(f"Rendered {len(rendered)} figure pages to '{args.render_dir}'.")

    if args.render_only:
        return

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is required when describing figures with Gemini Vision.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    catalog = describe_all_figures(rendered, model_name=model_name, api_key=api_key)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(catalog, fh, ensure_ascii=False, indent=2)
    print(f"Saved {len(catalog)} figure descriptions to '{args.output}'.")


if __name__ == "__main__":
    main()
