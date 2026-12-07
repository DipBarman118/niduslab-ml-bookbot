"""Section-aware chunker that preserves tables, figures, formulas, and worked examples intact."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal

from bookbot.pdf_reader import DocumentElement

ChunkType = Literal["text", "table", "figure", "formula"]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """An atomic retrieval unit stored in ChromaDB and BM25."""

    chunk_id: str
    content: str
    section: str
    page: int  # 1-based PDF page number (1..48)
    type: ChunkType
    label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _word_count(text: str) -> int:
    return len(text.split())


def _split_narrative(
    text: str,
    target_words: int = 400,
    max_words: int = 450,
    overlap_words: int = 40,
) -> list[str]:
    """Split narrative text into ~350-450 word chunks with ~40-word overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    if _word_count(text) <= max_words:
        return ["\n\n".join(paragraphs)]

    # Flatten into sentences while keeping paragraph breaks where possible
    units: list[str] = []
    for para in paragraphs:
        if _word_count(para) <= target_words:
            units.append(para)
        else:
            units.extend(SENTENCE_SPLIT_RE.split(para))

    chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        u_words = _word_count(unit)
        if current_units and current_words + u_words > max_words:
            chunks.append("\n\n".join(current_units))

            # Build overlap tail of ~overlap_words from the end of current_units
            overlap_buf: list[str] = []
            overlap_count = 0
            for prev in reversed(current_units):
                overlap_buf.insert(0, prev)
                overlap_count += _word_count(prev)
                if overlap_count >= overlap_words:
                    break

            current_units = overlap_buf + [unit]
            current_words = sum(_word_count(u) for u in current_units)
        else:
            current_units.append(unit)
            current_words += u_words

    if current_units:
        chunks.append("\n\n".join(current_units))

    return chunks


def _format_header(section: str, page: int, chunk_type: str, label: str) -> str:
    tag = label if label else chunk_type.capitalize()
    return f"[{tag} | Section: {section} | PDF Page {page}]"


def build_chunks(
    elements: list[DocumentElement],
    target_words: int = 400,
    max_words: int = 450,
    overlap_words: int = 40,
) -> list[Chunk]:
    """Convert DocumentElements into retrieval-ready Chunks.

    Tables, figures, formulas, and worked examples are never split.
    """
    chunks: list[Chunk] = []
    counter = 1

    # Merge consecutive narrative text elements within the same section and page
    i = 0
    while i < len(elements):
        el = elements[i]

        if el.type in {"table", "figure", "formula", "worked_example"}:
            api_type: ChunkType = "text" if el.type == "worked_example" else el.type
            header = _format_header(el.section, el.page, api_type, el.label)
            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{counter:04d}",
                    content=f"{header}\n{el.content}",
                    section=el.section,
                    page=el.page,
                    type=api_type,
                    label=el.label,
                )
            )
            counter += 1
            i += 1
            continue

        # Accumulate adjacent text elements in the same section on the same page
        combined_texts = [el.content]
        j = i + 1
        while (
            j < len(elements)
            and elements[j].type == "text"
            and elements[j].section == el.section
            and elements[j].page == el.page
        ):
            combined_texts.append(elements[j].content)
            j += 1

        full_text = "\n\n".join(combined_texts)
        pieces = _split_narrative(
            full_text,
            target_words=target_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        header = _format_header(el.section, el.page, "text", "")
        for piece in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{counter:04d}",
                    content=f"{header}\n{piece}",
                    section=el.section,
                    page=el.page,
                    type="text",
                    label="",
                )
            )
            counter += 1

        i = j

    return chunks
