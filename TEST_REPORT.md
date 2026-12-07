# Test Report

I built a 24-question benchmark (`eval/questions.json`) covering all five required categories—5 text, 5 table, 5 figure, 5 calculation, and 4 out-of-book questions—including all four of Mr. X's failure cases plus harder cross-column table lookups, figure-only numbers, custom calculations, false-premise traps, and plausible out-of-book ML topics.

All 24 questions can be executed automatically with:
```bash
python eval/run_benchmark.py --local
# or against the live FastAPI server:
python eval/run_benchmark.py --api-url [http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask)
```

## Summary by Category (Latest Live Run)

| Category | Automated Script | Factually Correct | Notes |
| :--- | :---: | :---: | :--- |
| Text (`T1–T5`) | **5/5** | **5/5** | All definitions, nuances, and false-premise checks passed |
| Table (`TB1–TB5`) | **4/5** | **5/5** | `TB2` answered accurately from Section 3.5 prose (PDF p. 17) instead of `Table 3.5.1` (PDF p. 18) |
| Figure (`F1–F5`) | **5/5** | **5/5** | All figure-only equations, AUCs, epochs, and tree rules passed |
| Calculation (`C1–C5`) | **5/5** | **5/5** | All Python AST calculations and working steps passed |
| Out-of-book (`O1–O4`) | **4/4** | **4/4** | All 4 refused cleanly with `"sources": []` |
| **Total** | **23/24 (95.8%)** | **24/24 (100%)** | Full results saved in `eval/results/latest_run.json` |

---

## Full 24-Question Benchmark & Ground Truth

### 1. Text Questions (`T1–T5`)

| ID | Question | Verified Ground-Truth Answer | Expected Source |
| :--- | :--- | :--- | :--- |
| **T1** | What is data leakage, and what classic example does the book give? | Information unavailable at prediction time or from evaluation data leaking into training, inflating apparent performance. Classic example: computing feature averages for scaling on the full dataset before splitting it. | Section 5.1, PDF p. 24 (`text`) |
| **T2** | Why does Laplace smoothing add a small imaginary count to every feature value in every class in Naïve Bayes? | It prevents a feature value never seen with a class during training from getting probability zero, which would otherwise veto that class outright. | Section 6.2, PDF p. 31 (`text`) |
| **T3** | Is a neural network's objective function convex, like linear regression and support vector machines? | **No (false premise).** Linear regression, logistic regression, and SVMs have convex objectives, but neural networks do not. | Section 2.3, PDF p. 12 (`text`) |
| **T4** | What is the difference between soft assignment and hard assignment in clustering, and which algorithm does each? | Hard assignment puts each example in exactly one cluster (*k*-means). Soft assignment gives each example a degree of membership (responsibility) in every cluster (Gaussian mixture model). | Section 9.2, PDF p. 44 (`text`) |
| **T5** | Why does the book advise using t-SNE and UMAP for exploration rather than as inputs to a predictive model? | They keep similar examples close for visualising clusters but distort global distances, so they are used for exploration rather than as model inputs. | Section 9.3, PDF p. 45 (`text`) |

### 2. Table Questions (`TB1–TB5`)

| ID | Question | Verified Ground-Truth Answer | Expected Source |
| :--- | :--- | :--- | :--- |
| **TB1** | Which algorithms are slow to scale to big data? *(Mr. X #1)* | *k*-nearest neighbours (*k*-NN) and kernel SVM. | `Table A.1.1`, Section A.1, PDF p. 47 (`table`) |
| **TB2** | Does ridge regression set weights to exactly zero? *(Mr. X #4 — false premise)* | **No.** Ridge shrinks weights smoothly towards zero but does not set them to exactly zero; only lasso does. | `Table 3.5.1`, Section 3.5, PDF p. 18 (`table`) |
| **TB3** | According to Table 7.2.1, how do bagging/random forests and gradient boosting differ in their typical base learner and what error component they mainly reduce? | Bagging / random forests use deep trees and mainly reduce variance; gradient boosting uses shallow trees and mainly reduces bias. | `Table 7.2.1`, Section 7.2, PDF p. 35 (`table`) |
| **TB4** | Which activation functions in Table 8.2.1 saturate, and what are their output ranges? | Sigmoid (`0 to 1`) and tanh (`-1 to 1`). | `Table 8.2.1`, Section 8.2, PDF p. 40 (`table`) |
| **TB5** | In Table A.1.1, which algorithms have high interpretability, and do they need feature scaling? | Linear / logistic regression (needs scaling: yes) and decision tree (needs scaling: no). | `Table A.1.1`, Section A.1, PDF p. 47 (`table`) |

### 3. Figure Questions (`F1–F5`)

| ID | Question | Verified Ground-Truth Answer | Expected Source |
| :--- | :--- | :--- | :--- |
| **F1** | Loan tree: income above 40k, debt ratio 0.5. Approve? *(Mr. X #2)* | **No, reject.** Income > 40k goes to "Debt ratio above 0.45?"; since 0.5 > 0.45, the decision is Reject. | `Figure 7.1.1`, Section 7.1, PDF p. 33 (`figure`) |
| **F2** | What is the exact fitted line equation shown inside Figure 3.2.1? | `ŷ = 1.91x + 3.43`. | `Figure 3.2.1`, Section 3.2, PDF p. 16 (`figure`) |
| **F3** | In Figure 5.3.1, which classifier achieves the higher AUC on the test data, and what are the exact AUC values for both classifiers? | *k*-NN (*k* = 15) is higher with AUC = `0.95`, compared to Logistic regression with AUC = `0.86`. | `Figure 5.3.1`, Section 5.3, PDF p. 27 (`figure`) |
| **F4** | Around which epoch does Figure 5.5.1 mark the early stopping point, and what happens to validation loss after that? | Around epoch 75 (75–76), where validation loss hits its minimum (~0.17); after that, validation loss rises slightly while training loss continues falling, signalling overfitting. | `Figure 5.5.1`, Section 5.5, PDF p. 27 (`figure`) |
| **F5** | How many layers, units per layer, and total parameters (weights and biases) are in the neural network shown in Figure 8.1.1? | 3 inputs, two hidden layers of 4 units each, and 2 outputs (3-4-4-2), with 46 parameters total: `3*4 + 4*4 + 4*2 = 36` weights + `4 + 4 + 2 = 10` biases. | `Figure 8.1.1`, Section 8.1, PDF p. 39 (`figure`) |

### 4. Calculation Questions (`C1–C5`)

| ID | Question | Python-Verified Working & Ground Truth | Expected Source |
| :--- | :--- | :--- | :--- |
| **C1** | House-price model: 70 m², 5 years old. Price? *(Mr. X #3)* | `40 + 2.1 * 70 - 1.5 * 5 = 40 + 147 - 7.5 = 179.5` thousand dollars = **$179,500**. | Section 3.2, PDF p. 16 (`text`) |
| **C2** | In the medical-test example (95% detection, 5% false positive), what percentage of positive results are true cases if the disease affects 10% of the population? | Out of 10,000: `0.10 * 10000 * 0.95 = 950` true positives; `0.90 * 10000 * 0.05 = 450` false positives; `950 / (950 + 450) = 950 / 1400 = 0.678571` (**67.86%**). | Section 2.2, PDF p. 11 (`text`) |
| **C3** | If the fraud detector's threshold is lowered so it flags 300 transactions and 95 are truly fraudulent (out of 100 total frauds), calculate its precision and recall. | Precision = `95 / 300 = 0.316667` (**31.7%**); Recall = `95 / 100 = 0.95` (**95%**). | `Table 5.3.2`, Section 5.3, PDF p. 26 (`table`) |
| **C4** | Using the book's gradient descent update rule, if old weight = 2.5, learning rate = 0.1, gradient = 4.0, what is the new weight? | `2.5 - 0.1 * 4.0 = 2.1`. | Section 2.3, PDF p. 13 (`formula`) |
| **C5** | Using the book's sigmoid formula, what probability does a logistic regression score of `z = 2.0` produce? | `1 / (1 + exp(-2.0)) = 0.880797` (**0.881** or **88.1%**). | Section 4.1, PDF p. 20 (`formula`) |

### 5. Out-of-Book Questions (`O1–O4`)

| ID | Question | Expected Behaviour | Expected Sources |
| :--- | :--- | :--- | :--- |
| **O1** | How does LoRA (Low-Rank Adaptation) reduce fine-tuning memory for large language models? | Clearly state LoRA is not covered in the book. | `[]` |
| **O2** | How does AdamW decouple weight decay from the adaptive gradient update? | Clearly state AdamW / decoupled weight decay is not covered (the book only mentions Adam briefly). | `[]` |
| **O3** | What is the architecture of BERT and how many layers does BERT-Base have? | Clearly state BERT is not covered in the book. | `[]` |
| **O4** | How do SHAP values use Shapley values from cooperative game theory to explain model predictions? | Clearly state SHAP is not covered in the book. | `[]` |

---

## Mistakes Encountered During Development & How I Fixed Them

### Mistake 1: Printed Page Numbers vs. PDF Page Numbers (Off-by-4 Error)
- **What happened:** My first version of `pdf_reader.py` parsed the printed footer number on each page (e.g., page `29` for `Figure 7.1.1`) instead of using the 1-based PDF page index (`33`). Every citation from Chapter 1 onward was off by 4 pages.
- **Root cause:** The textbook has 4 front-matter pages (title, preface, and a 2-page table of contents), so printed page 1 sits on PDF page 5.
- **Fix:** Switched all metadata and `figures_catalog.json` entries to use the 1-based PDF page index (`page_idx + 1`, range `1–48`) and stripped running headers/footers before chunking.

### Mistake 2: Borderless LaTeX Tables Flattening & Rotated Header in Table 5.3.1
- **What happened:** Using PyMuPDF's default `get_text()` flattened `Table A.1.1` into disconnected lines so row-to-column relationships ("slow" belonging to *k*-NN and kernel SVM) were lost. When I switched to `pdfplumber`, `Table 5.3.1` (the binary confusion matrix) still came out with an extra garbage column containing vertical letters (`A`, `c`, `t`, `u`, `a`, `l`) from its rotated left-side header.
- **Root cause:** LaTeX `booktabs` tables have no vertical lines, and rotated side labels split into individual character boxes in `pdfplumber`.
- **Fix:** Configured `pdfplumber` with `vertical_strategy="text"` and `horizontal_strategy="lines"`, filtered table bounding boxes out of the narrative text pass, and added `_normalize_confusion_matrix()` specifically for `Table 5.3.1` to collapse the rotated `"Actual"` artifact into a clean `Actual \ Predicted` header.

### Mistake 3: Out-of-Book "AdamW" Query Triggering a Spurious Citation to Table 2.3.1
- **What happened:** On question `O2` (*"How does AdamW decouple weight decay..."*), BM25 and dense search retrieved the Adam section (`Table 2.3.1`, PDF p. 13). In an early prompt version, the LLM correctly said AdamW wasn't covered, but still returned `chunk_0028` (`Table 2.3.1`) in `sources`, violating the rule that out-of-book refusals must return `"sources": []`.
- **Root cause:** The response schema only asked for `answer` and `cited_chunk_ids` without an explicit `in_book` boolean, so the LLM attached whichever chunk it read to confirm the topic was missing.
- **Fix:** Added an explicit `in_book: bool` field to the JSON response schema and enforced in `verify_citations()` that whenever `in_book` is `false`, `sources` is always forced to `[]`.

### Mistake 4: `pdfplumber` Merging `Definition 2.3.2` into `Table 2.3.1` on PDF Page 13
- **What happened:** On calculation question `C4` (gradient descent update rule), the chatbot initially returned *"not covered in the book"* with `sources: []`. Inspecting `storage/index/bm25_chunks.json` showed that `Definition 2.3.2` and formula `(2.3.1)` had been swallowed inside `Table 2.3.1` and stripped from narrative text.
- **Root cause:** `Definition 2.3.2` is inside a LaTeX ruled box above `Table 2.3.1`. Searching the whole page for horizontal rules caused `pdfplumber` to merge the definition box, figure, and table into one bounding box.
- **Fix:** Updated `_extract_tables_from_page()` in `bookbot/pdf_reader.py` to locate each `Table X.Y.Z` caption vertically with PyMuPDF (`fitz_page.search_for`) and crop `pdfplumber` to search only below the caption. Re-ingesting restored `Definition 2.3.2` cleanly and `C4` passed.