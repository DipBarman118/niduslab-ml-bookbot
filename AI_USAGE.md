# AI Usage Note

I used AI tools as a coding and debugging partner while building this project, and I reviewed, tested, and understood every line of code before finalizing it.

## 1. Which AI tools I used and what I used them for
- **Gemini (chat):** Used for brainstorming the modular package layout (`bookbot/`), drafting initial boilerplate for the FastAPI endpoints and Pydantic schemas, refining the `pdfplumber` table-extraction settings for LaTeX `booktabs` tables, and double-checking my ground-truth arithmetic on the 24 test questions.
- **Gemini Vision (`gemini-2.5-flash` via `tools/describe_figures.py`):** Used to inspect rendered PNGs of the 18 vector-drawn figures and produce structured text descriptions, which I then manually checked against the PDF before committing `data/figures_catalog.json`.

## 2. What AI mostly wrote vs. what I wrote or changed myself
- **Mostly drafted by AI (then reviewed and trimmed by me):** The initial skeleton of `bookbot/api.py`, the AST node traversal boilerplate in `bookbot/math_solver.py`, and the CLI argument parsing in `tools/describe_figures.py` and `eval/run_benchmark.py`.
- **Written or significantly modified by me:**
  - The PDF-to-Markdown table cleanup in `bookbot/pdf_reader.py`, especially excluding table bounding boxes from narrative text and normalizing the rotated `"Actual"` header in `Table 5.3.1`.
  - The Reciprocal Rank Fusion + explicit `Table/Figure` label boosting logic in `bookbot/retriever.py`.
  - The `in_book` boolean flag and post-LLM `verify_citations()` check in `bookbot/qa_engine.py` so hallucinated chunk IDs or out-of-book refusals can never leak invalid citations.
  - All 24 test questions in `eval/questions.json`, the verification of every figure description in `data/figures_catalog.json`, and all four documentation files (`README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md`, and this note).

## 3. One AI suggestion I rejected and why
When I first asked for an architecture, the AI suggested building the chatbot with **LangChain (`RetrievalQA` + `FAISS` + `all-MiniLM-L6-v2`)** and using Python's `eval()` inside a LangChain calculator tool. I rejected both ideas:
1. LangChain hides prompt construction, chunk metadata, and citation handling behind extra abstraction layers, which makes debugging table/figure retrieval harder and is unnecessary for a clean 48-page single-book API. Writing the pipeline directly with `pymupdf`, `pdfplumber`, `chromadb`, `rank-bm25`, and `google-genai` kept the code small, readable, and easy to explain.
2. Using raw `eval()` on LLM-generated strings is a security risk even in a local demo, so I replaced it with a strict AST-based evaluator (`bookbot/math_solver.py`) that only permits numeric literals, arithmetic operators, and whitelisted `math` functions.

## 4. One mistake AI made and how I caught it
While helping draft the figure metadata and initial test expectations, the AI mapped several figures to their **printed book page numbers** instead of their **PDF page numbers**—for example, placing `Figure 7.1.1` on page `29` instead of PDF page `33`, and placing `Figure 3.4.1` on PDF page `17` (where Section 3.4 begins) instead of PDF page `18` (where the figure actually sits). I caught both errors by opening the PDF page by page, checking the exact 1-based PDF page index in PyMuPDF, and cross-checking every figure and table label in `tools/ingest_book.py`.
