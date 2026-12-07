"""Hybrid retriever combining ChromaDB (BAAI/bge-small-en-v1.5) and BM25.

Uses Reciprocal Rank Fusion (RRF) with lightweight boosting when a query
references a specific Table/Figure label or asks a visual/tabular question.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from bookbot.splitter import Chunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LABEL_REF_RE = re.compile(r"\b(Table|Figure)\s+((?:\d+\.\d+\.\d+|A\.\d+\.\d+))\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
VISUAL_HINTS = {
    "table",
    "figure",
    "diagram",
    "plot",
    "curve",
    "roc",
    "auc",
    "tree",
    "flowchart",
    "compare",
    "versus",
    "vs",
    "scaling",
    "big data",
    "epoch",
    "scree",
}


@dataclass
class RetrievedChunk:
    """A chunk returned by hybrid search along with its fused score."""

    chunk_id: str
    content: str
    section: str
    page: int
    type: str
    label: str
    score: float


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Persistent ChromaDB + BM25 hybrid index over textbook chunks."""

    COLLECTION_NAME = "ml_essentials_chunks"

    def __init__(
        self,
        index_dir: str | Path = "storage/index",
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.chroma_dir = self.index_dir / "chroma"
        self.bm25_path = self.index_dir / "bm25_chunks.json"
        self.embedding_model_name = embedding_model_name

        self._embedder: SentenceTransformer | None = None
        self._client: chromadb.PersistentClient | None = None
        self._collection: chromadb.Collection | None = None
        self._chunks: list[dict] = []
        self._chunk_by_id: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def build_index(self, chunks: list[Chunk]) -> None:
        """Rebuild the persistent ChromaDB vector index and BM25 corpus."""
        if not chunks:
            raise ValueError("Cannot build index from an empty chunk list.")

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.chroma_dir))

        # Recreate collection cleanly so re-ingestion never creates duplicates
        existing = [c.name for c in client.list_collections()]
        if self.COLLECTION_NAME in existing:
            client.delete_collection(self.COLLECTION_NAME)

        collection = client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        texts = [c.content for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "section": c.section,
                    "page": c.page,
                    "type": c.type,
                    "label": c.label,
                }
                for c in chunks
            ],
        )

        serialized = [c.to_dict() for c in chunks]
        with self.bm25_path.open("w", encoding="utf-8") as fh:
            json.dump(serialized, fh, ensure_ascii=False, indent=2)

        self._client = client
        self._collection = collection
        self._load_bm25_from_records(serialized)

    def load(self) -> None:
        """Load an existing ChromaDB + BM25 index from disk."""
        if not self.chroma_dir.exists() or not self.bm25_path.exists():
            raise FileNotFoundError(
                f"Index not found in '{self.index_dir}'. "
                "Run 'python tools/ingest_book.py' first."
            )

        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_collection(self.COLLECTION_NAME)

        with self.bm25_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        self._load_bm25_from_records(records)

    def _load_bm25_from_records(self, records: list[dict]) -> None:
        self._chunks = records
        self._chunk_by_id = {rec["chunk_id"]: rec for rec in records}
        tokenized = [_tokenize(rec["content"]) for rec in records]
        self._bm25 = BM25Okapi(tokenized)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def search(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        """Run hybrid dense + BM25 retrieval fused via Reciprocal Rank Fusion."""
        if self._collection is None or self._bm25 is None:
            self.load()

        assert self._collection is not None and self._bm25 is not None
        pool_size = min(max(top_k * 3, 15), len(self._chunks))

        # 1. Dense search via ChromaDB (BGE query prefix improves recall)
        query_vec = self.embedder.encode(
            [BGE_QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        dense_res = self._collection.query(
            query_embeddings=query_vec,
            n_results=pool_size,
        )
        dense_ids = dense_res.get("ids", [[]])[0]

        # 2. Sparse lexical search via BM25
        query_tokens = _tokenize(query)
        bm25_scores = self._bm25.get_scores(query_tokens)
        bm25_ranked = sorted(
            range(len(bm25_scores)),
            key=lambda idx: bm25_scores[idx],
            reverse=True,
        )[:pool_size]
        bm25_ids = [
            self._chunks[idx]["chunk_id"]
            for idx in bm25_ranked
            if bm25_scores[idx] > 0
        ]

        # 3. Reciprocal Rank Fusion (k = 60)
        rrf_k = 60.0
        scores: dict[str, float] = {}
        for rank, cid in enumerate(dense_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        # 4. Lightweight boosting for explicit Table/Figure mentions or visual cues
        explicit_labels = {
            f"{m.group(1).capitalize()} {m.group(2).upper()}"
            for m in LABEL_REF_RE.finditer(query)
        }
        q_lower = query.lower()
        has_visual_hint = any(hint in q_lower for hint in VISUAL_HINTS)

        for cid, rec in self._chunk_by_id.items():
            label_norm = rec["label"].upper()
            if explicit_labels and any(lbl.upper() == label_norm for lbl in explicit_labels):
                scores[cid] = scores.get(cid, 0.0) + 0.50
            elif has_visual_hint and cid in scores and rec["type"] in {"table", "figure"}:
                scores[cid] += 0.008

        ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

        results: list[RetrievedChunk] = []
        for cid in ranked_ids:
            rec = self._chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    content=rec["content"],
                    section=rec["section"],
                    page=int(rec["page"]),
                    type=rec["type"],
                    label=rec["label"],
                    score=round(scores[cid], 5),
                )
            )
        return results
