# Architecture Overview

BookBot is split into two focused pipelines: an offline **ingestion pipeline** that turns the 48-page PDF into a persistent hybrid index, and an online **query pipeline** served by FastAPI.

## System Diagram

```text
=========================== 1. INGESTION PIPELINE ===========================

  data/Machine_Learning_Essentials.pdf       data/figures_catalog.json
                   |                                     |
                   v                                     |
        [ bookbot/pdf_reader.py ]                        |
        - PyMuPDF: text blocks, sections,                |
          formulas, worked examples                      |
        - pdfplumber: 15 intact Markdown                 |
          tables (booktabs + rotated fix)                |
                   |                                     |
                   +------------------+------------------+
                                      |
                                      v
                        [ bookbot/splitter.py ]
                        - Narrative: ~350-450 words,
                          40-word overlap
                        - Atomic: tables, figures,
                          formulas, worked examples
                        - Metadata: section, page (1-48),
                          type, label
                                      |
                                      v
                        [ bookbot/retriever.py ]
                        - ChromaDB (BAAI/bge-small-en-v1.5)
                        - BM25Okapi (bm25_chunks.json)
                                      |
                                      v
                            storage/index/


============================= 2. QUERY PIPELINE =============================

  Client  --->  POST /ask {"question": "..."}  --->  [ bookbot/api.py ]
                                                      (Pydantic validation)
                                                             |
                                                             v
                                                   [ bookbot/qa_engine.py ]
                                                     1. classify_intent()
                                                        (calculation |
                                                         visual_or_table |
                                                         general_lookup)
                                                             |
                                                             v
                                                   [ bookbot/retriever.py ]
                                                     2. Hybrid Search:
                                                        ChromaDB + BM25 + RRF
                                                        + Table/Figure boost
                                                             |
                                      +----------------------+----------------------+
                                      | (if calculation)                            | (other intents)
                                      v                                             |
                       [ Gemini Math Planner ]                                      |
                         extracts formula &                                         |
                         numeric expressions                                        |
                                      |                                             |
                                      v                                             |
                       [ bookbot/math_solver.py ]                                   |
                         safe AST evaluation                                        |
                         (never raw eval())                                         |
                                      |                                             |
                                      +----------------------+----------------------+
                                                             |
                                                             v
                                                   [ Gemini 2.5 Flash ]
                                                     3. Strictly grounded JSON
                                                        answer + cited_chunk_ids
                                                        (refusal / premise fix)
                                                             |
                                                             v
                                                   [ verify_citations() ]
                                                     4. Filter against actual
                                                        retrieved chunks; force
                                                        sources=[] on refusal
                                                             |
                                                             v
  Client  <---  JSON {"answer": "...", "sources": [...]}  <--+
```

## Pipeline Walkthrough

### 1. Ingestion (`tools/ingest_book.py`)
1. **Extraction (`bookbot/pdf_reader.py`):** Iterates through PDF pages `1–48` (skipping TOC pages `3–4`). `pdfplumber` detects each table and converts it to intact Markdown, while PyMuPDF extracts non-table narrative blocks, numbered formulas, and worked examples. Bounding-box overlap filtering prevents table text from leaking into narrative chunks. All 18 vector-drawn figure descriptions are loaded from `data/figures_catalog.json` (generated via `tools/describe_figures.py`).
2. **Section-Aware Chunking (`bookbot/splitter.py`):** Narrative blocks are split into ~350–450 word chunks with 40-word overlap along paragraph/sentence boundaries. Tables, figures, formulas, and worked examples stay completely intact as single chunks. Every chunk is prefixed with its `[Label | Section | PDF Page]` header and tagged with exact metadata.
3. **Indexing (`bookbot/retriever.py`):** Chunks are embedded locally with `BAAI/bge-small-en-v1.5` and stored in a persistent ChromaDB collection (`storage/index/chroma/`). The same chunks are tokenized into a JSON-backed BM25 index (`storage/index/bm25_chunks.json`).

### 2. Query Handling (`bookbot/api.py` + `bookbot/qa_engine.py`)
1. **Validation:** FastAPI validates the request body with Pydantic, rejecting empty or whitespace-only questions with HTTP 422/400.
2. **Intent Routing & Hybrid Search:** `classify_intent()` tags the question as `calculation`, `visual_or_table`, or `general_lookup`. `HybridRetriever.search()` combines ChromaDB cosine similarity and BM25 lexical scores using Reciprocal Rank Fusion (`k = 60`), boosting exact `Table X.Y.Z` / `Figure X.Y.Z` matches.
3. **Python Math Execution (when needed):** For calculation queries, Gemini extracts the textbook formula and concrete numeric expressions from the retrieved chunks. `bookbot/math_solver.py` evaluates every step safely using Python's `ast` module and injects the verified results into the final prompt.
4. **Grounded Generation & Citation Verification:** Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`) returns structured JSON with `in_book`, `answer`, and `cited_chunk_ids`. `verify_citations()` maps only valid retrieved IDs to `{section, page, type, label}` objects, deduplicates them, and guarantees `sources: []` whenever the book does not contain the answer.
