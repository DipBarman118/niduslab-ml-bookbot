"""Grounded Q&A engine with intent routing, Python math execution, and citation verification."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types

from bookbot.math_solver import MathEvaluationError, run_calculation_steps
from bookbot.retriever import HybridRetriever, RetrievedChunk

IntentType = Literal["calculation", "visual_or_table", "general_lookup"]

CALC_PATTERNS = re.compile(
    r"\b("
    r"calculate|compute|predict|price|how many parameters|parameter count|"
    r"precision|recall|f1|accuracy|specificity|residual|sigmoid|softmax|"
    r"gradient descent|new weight|updated weight|bayes|posterior|true cases|"
    r"what fraction|how much|m²|m2|years old"
    r")\b",
    re.IGNORECASE,
)

VISUAL_TABLE_PATTERNS = re.compile(
    r"\b("
    r"table\s+(?:\d+\.\d+\.\d+|a\.\d+\.\d+)|figure\s+\d+\.\d+\.\d+|"
    r"tree|roc|auc|curve|diagram|plot|flowchart|scree|early stop|"
    r"compare|versus|vs\.?|scaling|big data|which algorithms"
    r")\b",
    re.IGNORECASE,
)

MATH_PLAN_SYSTEM_PROMPT = """You are a precise formula-extraction assistant for the textbook "Machine Learning Essentials".
Given a user question and retrieved excerpts from the textbook, extract the exact book formula/model and produce arithmetic expressions to be evaluated in Python.

Rules:
1. Use ONLY formulas, coefficients, and definitions explicitly present in the retrieved excerpts.
2. If the retrieved excerpts do NOT contain enough information from the textbook to answer the calculation, set "answerable": false.
3. Every expression in "steps" MUST be pure numeric Python arithmetic using only numbers, +, -, *, /, **, sqrt(), exp(), log(), abs(), round(). Do NOT use variable names in expressions—substitute the concrete numbers directly.
4. Return valid JSON matching this exact schema:
{
  "answerable": true,
  "formula_note": "short description of the book formula or model used",
  "steps": [
    {"label": "Step description", "expression": "40 + 2.1 * 70 - 1.5 * 5"}
  ],
  "cited_chunk_ids": ["chunk_0042"]
}
"""

GROUNDED_QA_SYSTEM_PROMPT = """You are a concise, accurate teaching assistant for the textbook "Machine Learning Essentials" (NidusLab Learning Series, 48 pages).

Strict Grounding Rules:
1. Answer ONLY using facts explicitly present in the retrieved excerpts below. NEVER use outside general knowledge.
2. If the textbook excerpts do not contain the answer, clearly state that this topic is not covered in Machine Learning Essentials, and return "in_book": false with "cited_chunk_ids": [].
3. If the user's question contains a false premise (for example, assuming ridge regression sets weights to zero), directly and clearly correct the misconception using what the book actually states.
4. If verified Python calculation results are provided, you MUST use those exact computed numbers and show the clear step-by-step working. Never do mental arithmetic that contradicts the Python results.
5. Keep your tone natural, direct, and clear. Never open with robotic phrases like "Based on the provided context" or "According to the excerpts".
6. In "cited_chunk_ids", include ONLY the exact chunk_id strings from the retrieved excerpts that directly support your answer.

Return valid JSON matching this exact schema:
{
  "in_book": true,
  "answer": "clear, direct answer here",
  "cited_chunk_ids": ["chunk_0001"]
}
"""


class QAEngineError(RuntimeError):
    """Raised when the LLM backend fails or is misconfigured."""


@dataclass
class SourceCitation:
    section: str
    page: int
    type: str
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "page": self.page,
            "type": self.type,
            "label": self.label,
        }


@dataclass
class QAResponse:
    answer: str
    sources: list[SourceCitation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
        }


def classify_intent(question: str) -> IntentType:
    """Route questions into calculation, visual/table lookup, or general lookup."""
    has_numbers = bool(re.search(r"\d", question))
    if CALC_PATTERNS.search(question) and (has_numbers or "formula" not in question.lower()):
        if re.match(r"^\s*what\s+is\s+", question.strip(), re.IGNORECASE) and not has_numbers:
            return "general_lookup"
        if has_numbers or any(
            kw in question.lower()
            for kw in ("calculate", "compute", "predict", "how many parameters")
        ):
            return "calculation"

    if VISUAL_TABLE_PATTERNS.search(question):
        return "visual_or_table"

    return "general_lookup"


def verify_citations(
    cited_chunk_ids: list[str],
    retrieved: list[RetrievedChunk],
    in_book: bool,
) -> list[SourceCitation]:
    """Post-LLM citation verifier: only allow sources from actually retrieved chunks."""
    if not in_book:
        return []

    retrieved_map = {c.chunk_id: c for c in retrieved}
    seen: set[tuple[str, int, str, str]] = set()
    verified: list[SourceCitation] = []

    for cid in cited_chunk_ids:
        chunk = retrieved_map.get(cid)
        if chunk is None:
            continue
        key = (chunk.section, chunk.page, chunk.type, chunk.label)
        if key in seen:
            continue
        seen.add(key)
        verified.append(
            SourceCitation(
                section=chunk.section,
                page=chunk.page,
                type=chunk.type,
                label=chunk.label,
            )
        )

    if not verified and retrieved:
        top = retrieved[0]
        verified.append(
            SourceCitation(
                section=top.section,
                page=top.page,
                type=top.type,
                label=top.label,
            )
        )

    return verified


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for c in chunks:
        meta = f"chunk_id={c.chunk_id} | section={c.section} | page={c.page} | type={c.type}"
        if c.label:
            meta += f" | label={c.label}"
        blocks.append(f"<{meta}>\n{c.content}\n</chunk>")
    return "\n\n".join(blocks)


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class BookQAEngine:
    """End-to-end grounded Q&A pipeline backed by HybridRetriever, Python math, and Gemini."""

    def __init__(
        self,
        retriever: HybridRetriever,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise QAEngineError(
                "GEMINI_API_KEY is missing. Set it in your .env file before calling /ask."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_gemini_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        client = self._get_client()
        last_exc: Exception | None = None

        for attempt, delay in enumerate((0, 2, 5, 10), start=1):
            if delay:
                time.sleep(delay)
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                if (
                    "429" in err_str
                    or "RESOURCE_EXHAUSTED" in err_str
                    or "503" in err_str
                ) and attempt < 4:
                    continue
                raise QAEngineError(f"Gemini API request failed: {exc}") from exc
        else:
            raise QAEngineError(f"Gemini API request failed after retries: {last_exc}")

        text = (response.text or "").strip()
        if not text:
            raise QAEngineError("Gemini API returned an empty response.")

        try:
            return _parse_json_response(text)
        except json.JSONDecodeError as exc:
            raise QAEngineError(f"Gemini API returned invalid JSON: {exc}") from exc

    def _run_python_math_plan(
        self,
        question: str,
        context_block: str,
    ) -> tuple[list[dict[str, Any]], str]:
        """Ask Gemini for the book formula & numeric expressions, then run them in Python."""
        plan_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved textbook excerpts:\n{context_block}"
        )
        plan = self._call_gemini_json(MATH_PLAN_SYSTEM_PROMPT, plan_prompt)
        if not plan.get("answerable", False):
            return [], ""

        raw_steps = plan.get("steps", [])
        if not isinstance(raw_steps, list) or not raw_steps:
            return [], ""

        try:
            evaluated = run_calculation_steps(raw_steps)
        except MathEvaluationError:
            return [], ""

        return evaluated, str(plan.get("formula_note", "")).strip()

    def ask(self, question: str) -> QAResponse:
        """Answer a user question strictly grounded in Machine Learning Essentials."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        intent = classify_intent(cleaned_question)
        top_k = 7 if intent in {"calculation", "visual_or_table"} else 6
        retrieved = self.retriever.search(cleaned_question, top_k=top_k)

        if not retrieved:
            return QAResponse(
                answer="I don't know — that information is not covered in Machine Learning Essentials.",
                sources=[],
            )

        context_block = _format_context(retrieved)
        math_section = ""

        if intent == "calculation":
            evaluated_steps, formula_note = self._run_python_math_plan(
                cleaned_question, context_block
            )
            if evaluated_steps:
                lines = [f"Formula/Model: {formula_note}"] if formula_note else []
                for step in evaluated_steps:
                    lines.append(
                        f"- {step['label']}: {step['expression']} = {step['value']}"
                    )
                math_section = (
                    "\n\nVerified Python Calculation Results (use these exact values):\n"
                    + "\n".join(lines)
                )

        user_prompt = (
            f"Question: {cleaned_question}\n\n"
            f"Retrieved textbook excerpts:\n{context_block}"
            f"{math_section}"
        )

        result = self._call_gemini_json(GROUNDED_QA_SYSTEM_PROMPT, user_prompt)
        in_book = bool(result.get("in_book", False))
        answer = str(result.get("answer", "")).strip()
        cited_ids = result.get("cited_chunk_ids", [])
        if not isinstance(cited_ids, list):
            cited_ids = []

        if not answer:
            in_book = False
            answer = "I don't know — this is not covered in Machine Learning Essentials."

        verified_sources = verify_citations(
            cited_chunk_ids=[str(cid) for cid in cited_ids],
            retrieved=retrieved,
            in_book=in_book,
        )
        return QAResponse(answer=answer, sources=verified_sources)