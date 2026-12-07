# BookBot — Machine Learning Essentials QA API

A grounded PDF question-answering API built for the **NidusLab AI Software Engineer Intern** home task. It answers questions strictly from the 48-page reference textbook *Machine Learning Essentials* (`data/Machine_Learning_Essentials.pdf`), handles all 15 tables and 18 vector-drawn figures, performs calculations in Python rather than LLM mental math, and refuses questions outside the book.

## Quick Start

### 1. Clone and create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

### 3. Add the reference PDF
Place the textbook PDF at:
```text
data/Machine_Learning_Essentials.pdf
```
*(The committed `data/figures_catalog.json` already contains searchable descriptions for all 18 figures, so you do not need to re-run a vision model to evaluate the app.)*

### 4. Ingest the PDF and build the hybrid index
```bash
python tools/ingest_book.py
```
This extracts text, tables, formulas, and worked examples directly from `data/Machine_Learning_Essentials.pdf`, merges `data/figures_catalog.json`, verifies that all 15 tables and 18 figures were captured, and writes the persistent ChromaDB + BM25 index to `storage/index/`.

### 5. Start the FastAPI server
```bash
uvicorn bookbot.api:app --reload
```
Check readiness at `GET http://127.0.0.1:8000/health`, then query `POST /ask`:
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

### 6. Run the 24-question benchmark
With the server running (or pass `--local` to run in-process):
```bash
python eval/run_benchmark.py
```

---

## Key Design Choices

- **Real PDF parsing (`pymupdf` + `pdfplumber`):** I used PyMuPDF (`fitz`) for fast block-level reading order and section tracking, paired with `pdfplumber` for tables. The textbook uses borderless LaTeX `booktabs` tables (horizontal rules without vertical grid lines), so `pdfplumber` is configured with `vertical_strategy="text"` and `horizontal_strategy="lines"`. Table bounding boxes are excluded from narrative text extraction so tables are never duplicated as flattened lines. A small normalization step cleans up the rotated `"Actual"` header in Table 5.3.1.
- **Exact PDF page numbers (1–48):** Printed book page numbers (`1–44`) start on PDF page 5 (an offset of `+4`). Every chunk stores and returns the 1-based PDF page number (`1..48`), matching the API contract.
- **Searchable vector figures (`data/figures_catalog.json` + `tools/describe_figures.py`):** All 18 figures in the book are vector graphics rather than embedded images, and several facts (such as the fitted line `y_hat = 1.91x + 3.43` in Figure 3.2.1, ROC AUCs `0.86` and `0.95` in Figure 5.3.1, and the loan decision tree in Figure 7.1.1) appear only inside the drawings. `tools/describe_figures.py` renders those pages to 200-DPI PNGs with PyMuPDF and describes them using Gemini Vision. The verified descriptions are committed in `data/figures_catalog.json` so evaluators can run the API without a vision step.
- **Section-aware chunking (~350–450 words, ~40-word overlap):** Narrative text is split at paragraph/sentence boundaries into ~350–450 word chunks with a ~40-word overlap. I chose this window because definitions and short explanations in this textbook are roughly 100–250 words long: ~400 words keeps a definition together with its surrounding context without diluting embedding precision, and a 40-word overlap preserves continuity across adjacent paragraphs. Tables, figures, numbered formulas, and worked examples are never split—each stays an atomic chunk tagged with `section`, `page`, `type`, and `label`.
- **Hybrid retrieval (`ChromaDB` + `BAAI/bge-small-en-v1.5` + `BM25`):** Dense embeddings handle paraphrased conceptual questions well, while BM25 catches exact technical terms (`AdamW`, `Laplace`, `Table A.1.1`, `0.45`). Results are fused with Reciprocal Rank Fusion (RRF), plus a lightweight boost when a query explicitly names a table or figure label.
- **Safe Python arithmetic (`bookbot/math_solver.py`):** Calculation questions are routed to a two-step flow: Gemini extracts the book's formula and numeric expressions from the retrieved chunks, `math_solver.py` executes every expression via a strict Python `ast` evaluator (never `eval()`), and the verified numbers are passed into the final response so the model shows accurate step-by-step working.
- **Strict grounding & citation verification (`bookbot/qa_engine.py`):** Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`, JSON output) is instructed to answer strictly from retrieved chunks, correct false premises directly, and return `in_book: false` when the book does not cover a topic. A post-LLM verifier checks every cited `chunk_id` against the actual retrieved chunks and forces `sources: []` on refusals.

## Current Limitations

- **Table extraction relies on PDF layout stability:** `pdfplumber`'s `vertical_strategy="text"` works well for this book's LaTeX `booktabs` tables, but heavily merged or multi-page tables in other PDFs could still misalign without custom rules.
- **Intent routing is heuristic:** `classify_intent()` uses regex cues to decide when to invoke the Python math planner. An unusually phrased word problem without standard calculation keywords could bypass the math planner and rely on the LLM alone.
- **Two LLM calls for calculation queries:** Running a formula-extraction call followed by a grounded answer call adds roughly 1–2 seconds of latency on calculation questions compared with standard lookups.
- **Static figure catalog:** If a different PDF is swapped in, `tools/describe_figures.py` must be re-run with a vision model to regenerate `data/figures_catalog.json`.
- **Single-turn API:** `POST /ask` is stateless and does not maintain multi-turn chat history across requests.
