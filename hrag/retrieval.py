from dataclasses import dataclass
import re
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from hrag.chunking import PolicyChunk
from hrag.config import EMBEDDING_MODELS, RERANKER_MODEL

STOPWORDS = {
    "i", "a", "an", "are", "am", "is", "my", "me", "of", "do", "can", "the",
    "on", "where", "when", "who", "does", "after", "to", "up", "what", "how",
    "many", "much", "in", "if", "for", "from", "and", "with", "by", "per",
    "be", "should", "at", "before", "within", "through", "may", "must", "or",
}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: PolicyChunk
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float | None = None


class _TfidfSvdEmbedder:
    """Lightweight offline dense baseline using TF-IDF + TruncatedSVD."""

    def __init__(self, texts: list[str], n_components: int = 64) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        tfidf = self.vectorizer.fit_transform(texts)
        max_comp = max(2, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=max_comp, random_state=42)
        self.svd.fit(tfidf)

    def encode(self, texts: str | list[str], normalize_embeddings: bool = True) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else texts
        mat = self.svd.transform(self.vectorizer.transform(items)).astype("float32")
        if normalize_embeddings:
            mat = normalize(mat, norm="l2").astype("float32")
        return mat[0] if single else mat


_MODEL_CACHE: dict[str, Any] = {}


def get_embedder(model_key: str, corpus_texts: list[str] | None = None) -> Any:
    if model_key == "tfidf_svd":
        if corpus_texts is None:
            raise ValueError("corpus_texts required for tfidf_svd embedder")
        return _TfidfSvdEmbedder(corpus_texts)

    model_name = EMBEDDING_MODELS.get(model_key, model_key)
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[model_name] = SentenceTransformer(
            model_name, device="cpu", local_files_only=True
        )
    return _MODEL_CACHE[model_name]


def get_reranker() -> Any:
    if RERANKER_MODEL not in _MODEL_CACHE:
        from sentence_transformers import CrossEncoder

        _MODEL_CACHE[RERANKER_MODEL] = CrossEncoder(
            RERANKER_MODEL, device="cpu", local_files_only=True
        )
    return _MODEL_CACHE[RERANKER_MODEL]


class HybridRetriever:
    """Supports BM25 sparse search, FAISS dense vector search, and alpha-blended Hybrid search."""

    def __init__(
        self,
        chunks: list[PolicyChunk],
        embedding_model: str = "minilm",
        enable_dense: bool = True,
    ) -> None:
        self.chunks = chunks
        self.embedding_model = embedding_model
        self.enable_dense = enable_dense

        corpus_tokens = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(corpus_tokens) if chunks else None

        self.embedder = None
        self.faiss_index = None
        if enable_dense and chunks:
            texts = [c.text for c in chunks]
            self.embedder = get_embedder(embedding_model, texts)
            vectors = self.embedder.encode(texts, normalize_embeddings=True)
            vectors = np.asarray(vectors, dtype="float32")
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            dim = vectors.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)
            self.faiss_index.add(vectors)

    def retrieve(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        alpha: float = 0.65,
        use_reranker: bool = False,
        rerank_candidates: int = 20,
    ) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []

        n = len(self.chunks)
        q_tokens = tokenize(query)

        # Sparse BM25 scores
        if q_tokens and self.bm25 is not None:
            raw_bm25 = np.asarray(self.bm25.get_scores(q_tokens), dtype="float32")
            raw_bm25 = np.maximum(raw_bm25, 0.0)
        else:
            raw_bm25 = np.zeros(n, dtype="float32")

        max_bm25 = float(raw_bm25.max()) if n else 0.0
        norm_bm25 = raw_bm25 / max_bm25 if max_bm25 > 0 else raw_bm25

        # Dense FAISS scores
        dense_scores = np.zeros(n, dtype="float32")
        if method in ("dense", "hybrid") and self.faiss_index is not None and self.embedder is not None:
            q_vec = self.embedder.encode(query, normalize_embeddings=True)
            q_vec = np.asarray(q_vec, dtype="float32").reshape(1, -1)
            sims, idxs = self.faiss_index.search(q_vec, n)
            for idx, sim in zip(idxs[0], sims[0]):
                if idx >= 0:
                    dense_scores[idx] = max(0.0, float(sim))

        if method == "bm25":
            combined = norm_bm25
        elif method == "dense":
            combined = dense_scores
        elif method == "hybrid":
            combined = alpha * dense_scores + (1.0 - alpha) * norm_bm25
        else:
            raise ValueError(f"Unsupported retrieval method: {method}")

        candidate_k = min(n, rerank_candidates if use_reranker else top_k)
        order = np.argsort(-combined)[:candidate_k]

        results = [
            RetrievedChunk(
                chunk=self.chunks[int(idx)],
                score=float(combined[int(idx)]),
                dense_score=float(dense_scores[int(idx)]),
                sparse_score=float(norm_bm25[int(idx)]),
            )
            for idx in order
            if combined[int(idx)] > 0.0
        ]

        if use_reranker and results:
            reranker = get_reranker()
            pairs = [(query, r.chunk.text) for r in results]
            rr_scores = reranker.predict(pairs)
            for r, rr in zip(results, rr_scores):
                # Sigmoid normalize logit into [0, 1] for consistent thresholding
                prob = float(1.0 / (1.0 + np.exp(-float(rr))))
                r.rerank_score = prob
                r.score = prob
            results.sort(key=lambda r: r.score, reverse=True)

        return results[:top_k]
