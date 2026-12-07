"""Automated benchmark runner for the 24 test questions in eval/questions.json.

Usage:
    # Against a running FastAPI server (default http://127.0.0.1:8000/ask):
    python eval/run_benchmark.py

    # Or directly in-process without starting Uvicorn:
    python eval/run_benchmark.py --local
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _check_result(item: dict, response_data: dict) -> tuple[bool, list[str]]:
    """Evaluate answer keyword coverage, refusal accuracy, and source grounding."""
    answer = response_data.get("answer", "").lower()
    sources = response_data.get("sources", [])
    notes: list[str] = []

    if item["category"] == "out_of_book":
        refused = any(kw.lower() in answer for kw in item["expected_keywords"])
        empty_sources = len(sources) == 0
        if not refused:
            notes.append("missing clear refusal phrasing")
        if not empty_sources:
            notes.append(f"expected empty sources, got {len(sources)}")
        return refused and empty_sources, notes

    # In-book question checks
    matched_kw = [kw for kw in item["expected_keywords"] if kw.lower() in answer]
    kw_ratio = len(matched_kw) / max(len(item["expected_keywords"]), 1)
    if kw_ratio < 0.5:
        missing = [kw for kw in item["expected_keywords"] if kw.lower() not in answer]
        notes.append(f"missing keywords: {missing}")

    if not sources:
        notes.append("no sources returned")

    expected_page = item.get("expected_page")
    if expected_page is not None and not any(s.get("page") == expected_page for s in sources):
        got_pages = [s.get("page") for s in sources]
        notes.append(f"expected page {expected_page}, got {got_pages}")

    expected_label = item.get("expected_label")
    if expected_label and not any(s.get("label") == expected_label for s in sources):
        got_labels = [s.get("label") for s in sources]
        notes.append(f"expected label '{expected_label}', got {got_labels}")

    passed = kw_ratio >= 0.5 and bool(sources) and (
        expected_label == "" or any(s.get("label") == expected_label for s in sources)
    )
    return passed, notes


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run BookBot 24-question benchmark.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/ask")
    parser.add_argument("--local", action="store_true", help="Run BookQAEngine in-process.")
    parser.add_argument("--save", type=Path, default=Path("eval/results/latest_run.json"))
    args = parser.parse_args()

    with args.questions.open("r", encoding="utf-8") as fh:
        questions = json.load(fh)

    engine = None
    if args.local:
        from bookbot.qa_engine import BookQAEngine
        from bookbot.retriever import HybridRetriever

        retriever = HybridRetriever(
            index_dir=os.getenv("INDEX_DIR", "storage/index"),
            embedding_model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        )
        retriever.load()
        engine = BookQAEngine(retriever=retriever)

    results = []
    by_category: dict[str, list[bool]] = defaultdict(list)

    for item in questions:
        t0 = time.perf_counter()
        if args.local and engine is not None:
            resp_obj = engine.ask(item["question"]).to_dict()
        else:
            resp = httpx.post(args.api_url, json={"question": item["question"]}, timeout=60.0)
            resp.raise_for_status()
            resp_obj = resp.json()
        elapsed = round(time.perf_counter() - t0, 2)

        passed, notes = _check_result(item, resp_obj)
        by_category[item["category"]].append(passed)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {item['id']} ({item['category']}, {elapsed}s): {item['question']}")
        if notes:
            print(f"       Notes: {'; '.join(notes)}")

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "passed": passed,
                "notes": notes,
                "latency_s": elapsed,
                "response": resp_obj,
            }
        )

    total_passed = sum(1 for r in results if r["passed"])
    print("\n--- Benchmark Summary ---")
    for cat, flags in by_category.items():
        print(f"  {cat:12s}: {sum(flags)}/{len(flags)}")
    print(f"  {'TOTAL':12s}: {total_passed}/{len(results)}")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    with args.save.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"\nSaved detailed results to '{args.save}'.")


if __name__ == "__main__":
    main()
