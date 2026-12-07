"""One-command ingestion script for Machine_Learning_Essentials.pdf.

Parses the PDF, verifies all 15 tables and 18 figures are present, splits
content into section-aware chunks, and builds the persistent ChromaDB + BM25 index.

Usage:
    python tools/ingest_book.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running directly as `python tools/ingest_book.py` from repo root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bookbot.pdf_reader import read_book_pdf  # noqa: E402
from bookbot.retriever import HybridRetriever  # noqa: E402
from bookbot.splitter import build_chunks  # noqa: E402

EXPECTED_TABLES = {
    "Table 1.2.1",
    "Table 1.3.1",
    "Table 2.3.1",
    "Table 3.5.1",
    "Table 4.4.1",
    "Table 5.3.1",
    "Table 5.3.2",
    "Table 5.5.1",
    "Table 6.1.1",
    "Table 6.2.1",
    "Table 7.2.1",
    "Table 7.3.1",
    "Table 8.2.1",
    "Table 9.3.1",
    "Table A.1.1",
}

EXPECTED_FIGURES = {
    "Figure 1.5.1",
    "Figure 2.2.1",
    "Figure 2.3.1",
    "Figure 3.2.1",
    "Figure 3.3.1",
    "Figure 3.4.1",
    "Figure 4.1.1",
    "Figure 5.2.1",
    "Figure 5.3.1",
    "Figure 5.5.1",
    "Figure 6.1.1",
    "Figure 7.1.1",
    "Figure 7.1.2",
    "Figure 7.3.1",
    "Figure 8.1.1",
    "Figure 8.2.1",
    "Figure 9.1.1",
    "Figure 9.3.1",
}


def main() -> None:
    load_dotenv()

    pdf_path = Path(os.getenv("BOOK_PDF_PATH", "data/Machine_Learning_Essentials.pdf"))
    catalog_path = Path(os.getenv("FIGURES_CATALOG_PATH", "data/figures_catalog.json"))
    index_dir = Path(os.getenv("INDEX_DIR", "storage/index"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    print(f"Reading PDF: {pdf_path}")
    elements = read_book_pdf(pdf_path=pdf_path, figures_catalog_path=catalog_path)
    chunks = build_chunks(elements)

    found_tables = {c.label for c in chunks if c.type == "table"}
    found_figures = {c.label for c in chunks if c.type == "figure"}
    formula_count = sum(1 for c in chunks if c.type == "formula")
    text_count = sum(1 for c in chunks if c.type == "text")

    missing_tables = sorted(EXPECTED_TABLES - found_tables)
    missing_figures = sorted(EXPECTED_FIGURES - found_figures)

    print(
        f"Extracted {len(chunks)} total chunks: "
        f"{text_count} text, {len(found_tables)} tables, "
        f"{len(found_figures)} figures, {formula_count} formulas."
    )

    if missing_tables:
        print(f"WARNING — Missing tables ({len(missing_tables)}): {', '.join(missing_tables)}")
    else:
        print("Verified: All 15 tables extracted intact.")

    if missing_figures:
        print(f"WARNING — Missing figures ({len(missing_figures)}): {', '.join(missing_figures)}")
    else:
        print("Verified: All 18 figures loaded from figures_catalog.json.")

    print(f"Building ChromaDB + BM25 index in '{index_dir}' using '{embedding_model}'...")
    retriever = HybridRetriever(index_dir=index_dir, embedding_model_name=embedding_model)
    retriever.build_index(chunks)
    print(f"Done! Indexed {retriever.chunk_count} chunks.")


if __name__ == "__main__":
    main()
