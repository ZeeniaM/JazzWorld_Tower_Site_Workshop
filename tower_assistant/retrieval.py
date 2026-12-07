"""Basic and advanced retrieval over the reference chunks.

basic_search    : dense (embedding) cosine similarity only.
advanced_search : query transformation -> metadata filtering -> hybrid (dense + BM25, fused with
                  Reciprocal Rank Fusion) -> cross-encoder reranking.

The index lives in memory (27 sections / ~50 chunks), so no vector database or Docker is needed.
That keeps the deployed app simple; embeddings are cached on disk to save API quota.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from . import config
from .knowledge import Chunk, find_codes, find_models, load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = set(
    "a an the is are was were be been of to in on at for and or what does do i my this that it with "
    "can should how which there here has have had any me you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case tokens that keep identifiers intact: 'A-17', 'NS-200' stay single tokens."""
    text = normalise_identifiers(text)
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def normalise_identifiers(text: str) -> str:
    """Query transformation step 1: 'A17'/'a 17' -> 'A-17', 'ns200' -> 'NS-200'."""
    # Upper-case letter (optional space/dash) or lower-case letter glued to the digits ('a17', 'a-17').
    # A lower-case letter followed by a space ('a 45 degree') is ordinary English and is left alone.
    text = re.sub(r"\b(?:([AHP]) ?-? ?|([ahp])-?)(\d{2})\b",
                  lambda m: f"{(m.group(1) or m.group(2)).upper()}-{m.group(3)}", text)
    text = re.sub(r"\b(ns|gl)\s?-?\s?(\d{3})\b", lambda m: f"{m.group(1).upper()}-{m.group(2)}", text, flags=re.I)
    return text


# ---------------------------------------------------------------------------------------------
# Embeddings (with an on-disk cache so re-runs cost no quota)
# ---------------------------------------------------------------------------------------------
class CachedEmbedder:
    def __init__(self, embed_documents: Callable, embed_query: Callable, name: str):
        self._docs, self._query, self.name = embed_documents, embed_query, name
        self.path = config.CACHE_DIR / f"embeddings_{re.sub(r'[^a-zA-Z0-9]+', '_', name)}.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _key(self, kind: str, text: str) -> str:
        return hashlib.sha256(f"{kind}:{text}".encode()).hexdigest()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if self._key("doc", t) not in self.cache]
        if missing:
            for text, vec in zip(missing, self._docs(missing)):
                self.cache[self._key("doc", text)] = list(map(float, vec))
            self._save()
        return np.array([self.cache[self._key("doc", t)] for t in texts], dtype=float)

    def embed_query(self, text: str) -> np.ndarray:
        key = self._key("query", text)
        if key not in self.cache:
            self.cache[key] = list(map(float, self._query(text)))
            self._save()
        return np.array(self.cache[key], dtype=float)


def make_embedder(backend: str | None = None) -> CachedEmbedder:
    backend = backend or config.EMBEDDING_BACKEND
    if backend == "fastembed":
        from fastembed import TextEmbedding

        model = TextEmbedding(config.LOCAL_EMBEDDING_MODEL)
        return CachedEmbedder(
            lambda texts: list(model.passage_embed(texts)),
            lambda text: next(iter(model.query_embed(text))),
            f"fastembed_{config.LOCAL_EMBEDDING_MODEL}",
        )
    emb = config.get_gemini_embeddings()
    return CachedEmbedder(
        lambda texts: emb.embed_documents(texts, task_type="RETRIEVAL_DOCUMENT"),
        lambda text: emb.embed_query(text, task_type="RETRIEVAL_QUERY"),
        f"gemini_{config.EMBEDDING_MODEL}",
    )


# ---------------------------------------------------------------------------------------------
# Reranker (open-source cross-encoder; falls back to fusion order if it cannot be loaded)
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_reranker():
    if config.RERANK_MODEL.lower() in {"", "none", "off"}:
        return None
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=config.RERANK_MODEL)
    except Exception as exc:  # no internet / model download blocked
        warnings.warn(f"Cross-encoder reranker unavailable ({exc}); using RRF order instead.")
        return None


# ---------------------------------------------------------------------------------------------
# Query transformation
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _site_models() -> dict[str, str]:
    df = pd.read_csv(config.SITE_REGISTER)
    return dict(zip(df.site_id.str.upper(), df.equipment_model))


@dataclass
class TransformedQuery:
    original: str
    rewritten: str
    models: list[str]
    codes: list[str]
    model_source: str  # "query", "argument", "site_register" or "none"


def transform_query(query: str, equipment_model: str | None = None, site_id: str | None = None) -> TransformedQuery:
    """Normalise identifiers, detect model/code, and expand the query with them.

    The equipment model comes from (in order): the query text, an explicit argument (e.g. the model
    read from a photo), or the site register for the given site ID. Exact identifiers are appended
    so both BM25 and the embedding see them.
    """
    text = normalise_identifiers(query)
    models, source = find_models(text), "query"
    if not models and equipment_model:
        models, source = find_models(equipment_model), "argument"
    if not models and site_id and site_id.upper() in _site_models():
        models, source = [_site_models()[site_id.upper()]], "site_register"
    if not models:
        source = "none"
    codes = find_codes(text)
    extras = [m for m in models if m not in text] + [f"warning code {c}" for c in codes]
    rewritten = text + (" | " + " ".join(f"equipment model {m}" if m in models else m for m in extras) if extras else "")
    return TransformedQuery(query, rewritten, models, codes, source)


def passes_filter(chunk: Chunk, tq: TransformedQuery) -> bool:
    """Metadata filter: drop sections that are explicitly about a *different* model or code.

    Generic sections (no model/code in the title, e.g. SOP-05) always pass. This prevents the classic
    confusion of NS-200 A-17 (temperature) with NS-220 A-17 (humidity), or A-17 with A-71.
    """
    if tq.models and chunk.title_models and not set(chunk.title_models) & set(tq.models):
        return False
    if tq.codes and chunk.title_codes and not set(chunk.title_codes) & set(tq.codes):
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------------------------
class KnowledgeIndex:
    def __init__(self, chunks: list[Chunk], embedder: CachedEmbedder):
        self.chunks = chunks
        self.embedder = embedder
        vectors = embedder.embed_documents([c.text for c in chunks])
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    # -- helpers --------------------------------------------------------------------------------
    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.embed_query(query)
        return self.vectors @ (q / np.linalg.norm(q))

    def _hit(self, i: int, **scores) -> dict:
        c = self.chunks[i]
        return {"chunk_id": c.chunk_id, "section_id": c.section_id, "section_title": c.section_title,
                "source_file": c.source_file, "revision": c.revision, "text": c.text,
                **{k: round(float(v), 4) for k, v in scores.items()}}

    # -- basic ----------------------------------------------------------------------------------
    def basic_search(self, query: str, k: int | None = None) -> list[dict]:
        """Plain semantic search: embed the raw query, rank every chunk by cosine similarity."""
        scores = self._dense_scores(query)
        order = np.argsort(-scores)[: k or len(self.chunks)]
        return [self._hit(i, dense_score=scores[i]) for i in order]

    # -- advanced -------------------------------------------------------------------------------
    def advanced_search(self, query: str, k: int | None = None, equipment_model: str | None = None,
                        site_id: str | None = None, candidates: int = 15, rrf_k: int = 60,
                        rerank: bool = True) -> list[dict]:
        tq = transform_query(query, equipment_model, site_id)
        allowed = [i for i, c in enumerate(self.chunks) if passes_filter(c, tq)]

        dense = self._dense_scores(tq.rewritten)
        sparse = self.bm25.get_scores(tokenize(tq.rewritten))
        dense_rank = {i: r for r, i in enumerate(sorted(allowed, key=lambda i: -dense[i]), 1)}
        sparse_rank = {i: r for r, i in enumerate(sorted(allowed, key=lambda i: -sparse[i]), 1)}
        rrf = {i: 1 / (rrf_k + dense_rank[i]) + 1 / (rrf_k + sparse_rank[i]) for i in allowed}
        pool = sorted(allowed, key=lambda i: -rrf[i])[:candidates]

        reranker = get_reranker() if rerank else None
        if reranker is not None and pool:
            rerank_scores = list(reranker.rerank(tq.rewritten, [self.chunks[i].text for i in pool]))
            ranked = sorted(zip(pool, rerank_scores), key=lambda x: -x[1])
            hits = [self._hit(i, rerank_score=s, rrf_score=rrf[i], dense_score=dense[i], bm25_score=sparse[i])
                    for i, s in ranked]
        else:
            hits = [self._hit(i, rrf_score=rrf[i], dense_score=dense[i], bm25_score=sparse[i]) for i in pool]
        for h in hits:
            h["query_used"] = tq.rewritten
        return hits[: k or len(hits)]


@lru_cache(maxsize=1)
def get_index() -> KnowledgeIndex:
    return KnowledgeIndex(load_chunks(), make_embedder())
