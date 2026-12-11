from dataclasses import dataclass
import re

from hrag.llm_client import ModelProfile, call_llm_api
from hrag.retrieval import HybridRetriever, RetrievedChunk

# Domain synonym map bridging colloquial employee phrasing to formal HR handbook terms
HR_SYNONYM_MAP: list[tuple[str, str]] = [
    (r"\b(roll\s*over|rollover|bank\s+vacation|bank\s+leave)\b", "carry forward annual leave"),
    (r"\bwfh\b", "work from home remote work"),
    (r"\bwork\s+remotely\b", "work from home remote work"),
    (r"\bquit\b", "resignation notice period"),
    (r"\b(swipe|clock\s*in|clock\s*out|forgot\s+to\s+punch)\b", "missed punch attendance time entry"),
    (r"\b(present|gift|gifts)\b", "supplier vendor gifts conflict of interest"),
    (r"\b(medical\s+cover|family\s+insurance|add\s+family)\b", "dependants health insurance benefits portal"),
    (r"\b(classes|course|courses|upskilling)\b", "learning development training budget"),
    (r"\b(bill|bills|receipt|receipts)\b", "itemised receipts expense reimbursement"),
    (r"\b(move\s+up|promoted)\b", "promotion eligibility grade nomination"),
    (r"\b(missing\s+computer|stolen\s+laptop|lost\s+laptop)\b", "lost stolen company laptop asset number IT support"),
]


@dataclass
class OptimizedQueryResult:
    original_query: str
    rewritten_query: str
    sub_queries: list[str]
    mode_used: str
    notes: str


def expand_hr_synonyms(query: str) -> OptimizedQueryResult:
    """Expand colloquial employee phrasing into formal HR handbook terminology."""
    expansions: list[str] = []
    q_lower = query.lower()
    for pattern, replacement in HR_SYNONYM_MAP:
        if re.search(pattern, q_lower):
            expansions.append(replacement)

    if expansions:
        rewritten = f"{query} ({'; '.join(dict.fromkeys(expansions))})"
        sub_queries = [query, f"{query} {' '.join(dict.fromkeys(expansions))}"]
        notes = f"Expanded {len(expansions)} HR synonym phrase(s)."
    else:
        rewritten = query
        sub_queries = [query]
        notes = "No synonym expansion needed; query already uses standard terms."

    return OptimizedQueryResult(
        original_query=query,
        rewritten_query=rewritten,
        sub_queries=sub_queries,
        mode_used="synonym_expansion",
        notes=notes,
    )


def optimize_query(
    query: str,
    mode: str = "synonym_expansion",
    profile: ModelProfile | None = None,
) -> OptimizedQueryResult:
    """
    Optimize a user query for RAG retrieval.
    Modes: 'off', 'synonym_expansion', 'llm_multi_query'.
    """
    if mode == "off" or not query.strip():
        return OptimizedQueryResult(
            original_query=query,
            rewritten_query=query,
            sub_queries=[query],
            mode_used="off",
            notes="Query optimization disabled.",
        )

    if mode == "llm_multi_query" and profile is not None and profile.provider != "local":
        prompt = (
            "You are an HR search query optimizer. Rewrite the employee question below into:\n"
            "1. A concise, formal HR policy search query.\n"
            "2. Two alternative keyword-rich search queries covering synonyms or related policy sections.\n"
            "Output ONLY 3 lines, one query per line, with no numbering or extra text.\n\n"
            f"Employee question: {query}"
        )
        ok, text = call_llm_api(prompt, profile, timeout=12)
        if ok and text.strip():
            lines = [ln.strip("-•0123456789. \t") for ln in text.splitlines() if ln.strip()]
            unique_queries = [query]
            for ln in lines[:3]:
                if ln and ln.lower() not in {u.lower() for u in unique_queries}:
                    unique_queries.append(ln)
            return OptimizedQueryResult(
                original_query=query,
                rewritten_query=lines[0] if lines else query,
                sub_queries=unique_queries,
                mode_used="llm_multi_query",
                notes=f"Generated {len(unique_queries) - 1} LLM-rewritten sub-queries via {profile.model_name}.",
            )

    # Default / fallback: fast offline HR synonym expansion
    return expand_hr_synonyms(query)


def retrieve_with_rrf(
    retriever: HybridRetriever,
    queries: list[str],
    method: str = "hybrid",
    top_k: int = 5,
    alpha: float = 0.65,
    use_reranker: bool = False,
    rerank_candidates: int = 20,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Execute retrieval across multiple optimized queries and fuse rankings
    via Reciprocal Rank Fusion (RRF) while preserving top dense/sparse signals.
    """
    if len(queries) <= 1:
        return retriever.retrieve(
            query=queries[0] if queries else "",
            method=method,
            top_k=top_k,
            alpha=alpha,
            use_reranker=use_reranker,
            rerank_candidates=rerank_candidates,
        )

    fused_scores: dict[str, float] = {}
    best_chunk_obj: dict[str, RetrievedChunk] = {}

    per_query_k = max(top_k * 2, 10)
    for q in queries:
        hits = retriever.retrieve(
            query=q,
            method=method,
            top_k=per_query_k,
            alpha=alpha,
            use_reranker=False,
        )
        for rank, rc in enumerate(hits, start=1):
            cid = rc.chunk.chunk_id
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in best_chunk_obj or rc.score > best_chunk_obj[cid].score:
                best_chunk_obj[cid] = rc

    if not best_chunk_obj:
        return []

    max_rrf = max(fused_scores.values()) or 1.0
    merged: list[RetrievedChunk] = []
    for cid, rc in best_chunk_obj.items():
        # Preserve original similarity scale blended with RRF consensus
        rrf_norm = fused_scores[cid] / max_rrf
        blended = 0.65 * rc.score + 0.35 * rrf_norm
        merged.append(
            RetrievedChunk(
                chunk=rc.chunk,
                score=float(blended),
                dense_score=rc.dense_score,
                sparse_score=rc.sparse_score,
            )
        )
    merged.sort(key=lambda r: r.score, reverse=True)

    if use_reranker:
        # Rerank fused candidates against the primary query
        from hrag.retrieval import get_reranker
        import numpy as np

        candidates = merged[:rerank_candidates]
        reranker = get_reranker()
        rerank_query = queries[1] if len(queries) > 1 else queries[0]
        pairs = [(rerank_query, r.chunk.text) for r in candidates]
        rr_scores = reranker.predict(pairs)
        for r, rr in zip(candidates, rr_scores):
            prob = float(1.0 / (1.0 + np.exp(-float(rr))))
            r.rerank_score = prob
            r.score = prob
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]

    return merged[:top_k]
