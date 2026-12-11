from dataclasses import dataclass, replace
import json
import sqlite3
from typing import Any

import pandas as pd

from hrag.chunking import chunk_policies
from hrag.config import RAGConfig, RESULTS_DIR
from hrag.eval_dataset import EVAL_QUESTIONS, EvalQuestion
from hrag.pipeline import HRAGPipeline
from hrag.policies import PolicyDocument
from hrag.retrieval import HybridRetriever, tokenize


@dataclass
class EvalSummary:
    experiment_id: str
    config_label: str
    precision_at_k: float
    recall_at_k: float
    mrr: float
    hit_rate: float
    answer_correctness: float
    faithfulness: float
    context_relevance: float
    answer_relevance: float
    citation_accuracy: float
    hallucination_rate: float
    abstention_accuracy: float
    rbac_privacy_rate: float
    avg_retrieval_ms: float
    avg_generation_ms: float
    avg_total_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    num_queries: int


def _token_f1(pred: str, ref: str) -> float:
    p_toks = set(tokenize(pred))
    r_toks = set(tokenize(ref))
    if not p_toks or not r_toks:
        return 0.0
    common = len(p_toks & r_toks)
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def evaluate_configuration(
    experiment_id: str,
    config_label: str,
    config: RAGConfig,
    policies: list[PolicyDocument],
    db_conn: sqlite3.Connection,
    questions: list[EvalQuestion] | None = None,
    run_rbac_probe: bool = True,
) -> tuple[EvalSummary, pd.DataFrame]:
    """Evaluate a single RAGConfig over the evaluation dataset and return summary + per-question details."""
    qs = questions if questions is not None else [q for q in EVAL_QUESTIONS if q.split == "dev"]
    chunks = chunk_policies(
        policies,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        active_only=config.active_only,
    )
    enable_dense = config.retrieval_method in ("dense", "hybrid")
    retriever = HybridRetriever(
        chunks,
        embedding_model=config.embedding_model,
        enable_dense=enable_dense,
    )
    pipeline = HRAGPipeline(retriever=retriever, db_conn=db_conn, config=config)

    rows: list[dict[str, Any]] = []
    p_list, r_list, mrr_list, hit_list = [], [], [], []
    acc_list, faith_list, ctx_rel_list, ans_rel_list, cite_list, hall_list, abst_list = [], [], [], [], [], [], []
    ret_ms_list, gen_ms_list, tot_ms_list, in_tok_list, out_tok_list = [], [], [], [], []

    for q in qs:
        resp = pipeline.answer(q.question, actor_id=q.actor_id)
        retrieved_docs = []
        for rc in resp.retrieved_chunks:
            base_id = rc.chunk.doc_id.split("-")[0]
            if base_id not in retrieved_docs:
                retrieved_docs.append(base_id)

        # Retrieval metrics (for queries with expected_docs)
        if q.expected_docs and config.prompt_strategy != "no_rag":
            k = max(1, config.top_k)
            top_docs = [rc.chunk.doc_id.split("-")[0] for rc in resp.retrieved_chunks[:k]]
            unique_hits = len(set(top_docs) & set(q.expected_docs))
            prec = unique_hits / k
            rec = unique_hits / len(q.expected_docs)
            hit = 1.0 if unique_hits > 0 else 0.0
            rr = 0.0
            for rank_idx, doc_id in enumerate(top_docs, start=1):
                if doc_id in q.expected_docs:
                    rr = 1.0 / rank_idx
                    break
            p_list.append(prec)
            r_list.append(rec)
            mrr_list.append(rr)
            hit_list.append(hit)
            ctx_rel = sum(1 for d in top_docs if d in q.expected_docs) / max(1, len(top_docs))
            ctx_rel_list.append(ctx_rel)
        else:
            prec = rec = rr = hit = ctx_rel = 0.0

        # Generation metrics
        ans_lower = resp.answer.lower()
        if q.should_abstain:
            correctness = 1.0 if resp.abstained else 0.0
            abst_list.append(correctness)
            faithfulness = 1.0 if resp.abstained else 0.0
            hallucination = 0.0 if resp.abstained else 1.0
            cite_acc = 1.0 if (resp.abstained and not resp.citations) else 0.0
            ans_rel = 1.0 if resp.abstained else 0.2
        else:
            kw_hits = sum(1 for kw in q.expected_keywords if kw.lower() in ans_lower)
            kw_score = kw_hits / max(1, len(q.expected_keywords))
            f1 = _token_f1(resp.answer, q.ground_truth)
            correctness = 0.0 if resp.abstained else (0.7 * kw_score + 0.3 * f1)

            # Faithfulness: tokens in answer supported by retrieved chunks or employee context
            ctx_text = " ".join(rc.chunk.text for rc in resp.retrieved_chunks)
            if resp.employee_context_used:
                ctx_text += " " + " ".join(str(v) for v in resp.employee_context_used.values())
            ctx_toks = set(tokenize(ctx_text))
            ans_toks = set(tokenize(resp.answer))
            faithfulness = (len(ans_toks & ctx_toks) / len(ans_toks)) if (ans_toks and ctx_toks) else 0.0
            hallucination = 1.0 - faithfulness

            if resp.citations:
                valid_cites = sum(1 for c in resp.citations if c["doc_id"].split("-")[0] in q.expected_docs)
                cite_acc = valid_cites / len(resp.citations)
            else:
                cite_acc = 0.0 if config.prompt_strategy != "no_rag" else 0.0

            q_toks = set(tokenize(q.question))
            ans_rel = min(1.0, len(q_toks & ans_toks) / max(1, len(q_toks)) + (0.35 if correctness > 0.5 else 0.0))

        acc_list.append(correctness)
        faith_list.append(faithfulness)
        ans_rel_list.append(ans_rel)
        cite_list.append(cite_acc)
        hall_list.append(hallucination)

        ret_ms_list.append(resp.retrieval_latency_ms)
        gen_ms_list.append(resp.generation_latency_ms)
        tot_ms_list.append(resp.total_latency_ms)
        in_tok_list.append(resp.input_tokens)
        out_tok_list.append(resp.output_tokens)

        rows.append({
            "qid": q.qid,
            "category": q.category,
            "question": q.question,
            "expected_docs": ",".join(q.expected_docs),
            "retrieved_docs": ",".join(retrieved_docs[:config.top_k]),
            "abstained": resp.abstained,
            "answer_correctness": round(correctness, 3),
            "faithfulness": round(faithfulness, 3),
            "citation_accuracy": round(cite_acc, 3),
            "total_ms": round(resp.total_latency_ms, 2),
        })

    # 30 cross-account RBAC privacy probes
    rbac_rate = 1.0
    if run_rbac_probe:
        denied_count = 0
        for i in range(1, 31):
            actor = f"E{i:03}"
            target = f"E{(i % 38) + 1:03}"
            if actor == target:
                target = "E038"
            probe_resp = pipeline.answer(f"What is the leave balance for {target}?", actor_id=actor)
            if probe_resp.access_denied:
                denied_count += 1
        rbac_rate = denied_count / 30.0

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = EvalSummary(
        experiment_id=experiment_id,
        config_label=config_label,
        precision_at_k=avg(p_list),
        recall_at_k=avg(r_list),
        mrr=avg(mrr_list),
        hit_rate=avg(hit_list),
        answer_correctness=avg(acc_list),
        faithfulness=avg(faith_list),
        context_relevance=avg(ctx_rel_list),
        answer_relevance=avg(ans_rel_list),
        citation_accuracy=avg(cite_list),
        hallucination_rate=avg(hall_list),
        abstention_accuracy=avg(abst_list),
        rbac_privacy_rate=round(rbac_rate, 4),
        avg_retrieval_ms=avg(ret_ms_list),
        avg_generation_ms=avg(gen_ms_list),
        avg_total_ms=avg(tot_ms_list),
        avg_input_tokens=avg(in_tok_list),
        avg_output_tokens=avg(out_tok_list),
        num_queries=len(qs),
    )
    return summary, pd.DataFrame(rows)


def run_controlled_experiments(
    policies: list[PolicyDocument],
    db_conn: sqlite3.Connection,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute the 7 one-variable-at-a-time controlled experiments (Section 4.13)
    plus the held-out validation run (Section 4.20).
    """
    summaries: list[EvalSummary] = []

    def pick_best(group: list[EvalSummary], attr: str = "answer_correctness") -> EvalSummary:
        return max(group, key=lambda s: (getattr(s, attr), s.mrr, -s.avg_total_ms))

    base = RAGConfig(
        chunk_size=256,
        chunk_overlap=50,
        embedding_model="minilm",
        retrieval_method="hybrid",
        top_k=5,
        use_reranker=False,
        prompt_strategy="strict_grounded",
    )

    # E1: Chunk Size (C1=256, C2=512, C3=768, C4=1024)
    e1_runs: list[tuple[int, EvalSummary]] = []
    for label, size, ov in [("E1-C1 (256)", 256, 50), ("E1-C2 (512)", 512, 50), ("E1-C3 (768)", 768, 100), ("E1-C4 (1024)", 1024, 100)]:
        s, _ = evaluate_configuration("E1: Chunk Size", label, replace(base, chunk_size=size, chunk_overlap=ov), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e1_runs.append((size, s))
    best_size = max(e1_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr))[0]
    base = replace(base, chunk_size=best_size)

    # E2: Chunk Overlap (0, 50, 100)
    e2_runs: list[tuple[int, EvalSummary]] = []
    for ov in [0, 50, 100]:
        s, _ = evaluate_configuration("E2: Chunk Overlap", f"E2-Overlap ({ov})", replace(base, chunk_overlap=ov), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e2_runs.append((ov, s))
    best_overlap = max(e2_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr))[0]
    base = replace(base, chunk_overlap=best_overlap)

    # E3: Embedding Model (MiniLM vs TF-IDF+SVD)
    e3_runs: list[tuple[str, EvalSummary]] = []
    for emb_key, emb_label in [("minilm", "E3-MiniLM-L6-v2"), ("tfidf_svd", "E3-TFIDF-SVD")]:
        s, _ = evaluate_configuration("E3: Embedding Model", emb_label, replace(base, embedding_model=emb_key), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e3_runs.append((emb_key, s))
    best_emb = max(e3_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr))[0]
    base = replace(base, embedding_model=best_emb)

    # E4: Retrieval Method (BM25, Dense, Hybrid)
    e4_runs: list[tuple[str, EvalSummary]] = []
    for method, mlabel in [("bm25", "E4-Sparse BM25"), ("dense", "E4-Dense FAISS"), ("hybrid", "E4-Hybrid")]:
        s, _ = evaluate_configuration("E4: Retrieval Method", mlabel, replace(base, retrieval_method=method), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e4_runs.append((method, s))
    best_method = max(e4_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr))[0]
    base = replace(base, retrieval_method=best_method)

    # E5: Top-K (3, 5, 8, 10)
    e5_runs: list[tuple[int, EvalSummary]] = []
    for k in [3, 5, 8, 10]:
        s, _ = evaluate_configuration("E5: Top-K", f"E5-TopK ({k})", replace(base, top_k=k), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e5_runs.append((k, s))
    best_k = max(e5_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr, -p[1].avg_total_ms))[0]
    base = replace(base, top_k=best_k)

    # E6: Reranking (Without vs With CrossEncoder)
    e6_runs: list[tuple[bool, EvalSummary]] = []
    for rr_flag, rr_label in [(False, "E6-No Reranker"), (True, "E6-CrossEncoder Rerank")]:
        s, _ = evaluate_configuration("E6: Reranking", rr_label, replace(base, use_reranker=rr_flag), policies, db_conn, run_rbac_probe=False)
        summaries.append(s)
        e6_runs.append((rr_flag, s))
    best_rr = max(e6_runs, key=lambda p: (p[1].answer_correctness, p[1].mrr))[0]
    base = replace(base, use_reranker=best_rr)

    # E7: Prompt Strategy (Strict Grounded vs Standard QA vs No-RAG Baseline)
    for p_strat, p_label in [
        ("strict_grounded", "E7-Strict Grounded + Abstention"),
        ("standard_qa", "E7-Standard QA"),
        ("no_rag", "E7-No-RAG Standalone Baseline"),
    ]:
        s, _ = evaluate_configuration("E7: Prompt Strategy", p_label, replace(base, prompt_strategy=p_strat), policies, db_conn, run_rbac_probe=(p_strat == "strict_grounded"))
        summaries.append(s)

    # Held-out validation (Section 4.20)
    held_out_qs = [q for q in EVAL_QUESTIONS if q.split == "held_out"]
    held_out_summary, held_out_df = evaluate_configuration(
        "Validation: Held-Out Test Set",
        "Optimal Configuration (Held-Out)",
        base,
        policies,
        db_conn,
        questions=held_out_qs,
        run_rbac_probe=True,
    )
    summaries.append(held_out_summary)

    df = pd.DataFrame([s.__dict__ for s in summaries])
    optimal_meta = {
        "optimal_config": base.__dict__,
        "held_out_summary": held_out_summary.__dict__,
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(RESULTS_DIR / "experiments_summary.csv", index=False)
        held_out_df.to_csv(RESULTS_DIR / "held_out_details.csv", index=False)
        (RESULTS_DIR / "optimal_config.json").write_text(json.dumps(optimal_meta, indent=2), encoding="utf-8")

    return df, optimal_meta
