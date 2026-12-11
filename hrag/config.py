from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
RESULTS_DIR = ROOT_DIR / "results"
DB_PATH = DATA_DIR / "hrms.db"

SNAPSHOT_DATE = "2026-12-31"

CHUNKING_CONFIGS = {
    "C1": {"chunk_size": 256, "overlap": 50, "label": "C1 (256 / 50)"},
    "C2": {"chunk_size": 512, "overlap": 50, "label": "C2 (512 / 50)"},
    "C3": {"chunk_size": 768, "overlap": 100, "label": "C3 (768 / 100)"},
    "C4": {"chunk_size": 1024, "overlap": 100, "label": "C4 (1024 / 100)"},
}

EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "tfidf_svd": "local/tfidf-svd-128",
}

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RAGConfig:
    """Configuration for a single RAG pipeline run."""

    chunk_size: int = 256
    chunk_overlap: int = 50
    embedding_model: str = "minilm"
    retrieval_method: str = "hybrid"  # "bm25", "dense", "hybrid"
    hybrid_alpha: float = 0.65
    top_k: int = 5
    use_reranker: bool = False
    rerank_candidates: int = 20
    prompt_strategy: str = "strict_grounded"  # "strict_grounded", "standard_qa", "no_rag"
    active_only: bool = True
    abstention_threshold: float = 0.22
