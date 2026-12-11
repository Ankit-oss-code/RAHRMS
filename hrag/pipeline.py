from dataclasses import dataclass, field
import re
import sqlite3
import time
from typing import Any

from hrag.config import RAGConfig
from hrag.database import get_authorized_employee_context
from hrag.llm_client import ModelProfile, call_llm_api
from hrag.query_optimizer import OptimizedQueryResult, optimize_query, retrieve_with_rrf
from hrag.retrieval import HybridRetriever, RetrievedChunk, tokenize

PERSONAL_KEYWORDS = {
    "my", "mine", "i", "me", "remaining", "balance", "probation", "confirmed",
    "confirmation", "eligible", "eligibility", "appraisal", "rating", "training budget",
    "wfh", "missed punch", "attendance", "notice period", "carry forward", "roll over",
    "rollover", "carry",
}

EMPLOYEE_ONLY_HINTS = {
    "leave balance", "remaining leave", "how much leave do i have",
    "my appraisal", "my rating", "my department", "my grade", "my joining date",
    "my confirmation", "my training budget",
}

ABSTENTION_TEXT = (
    "I cannot establish an answer to this question from the currently approved HR policies "
    "or your authorized employee record. Please refer this query to HR for guidance."
)


@dataclass
class AssistantResponse:
    answer: str
    query_type: str  # "policy_only", "employee_data", "hybrid"
    abstained: bool
    access_denied: bool
    citations: list[dict[str, str]]
    retrieved_chunks: list[RetrievedChunk]
    employee_context_used: dict[str, Any] | None
    prompt_used: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    steps: list[dict[str, str]] = field(default_factory=list)
    optimized_query: OptimizedQueryResult | None = None
    model_used: str = "Local Grounded Synthesizer"


def classify_query(query: str) -> tuple[str, str | None]:
    """
    Classify query into ('policy_only' | 'employee_data' | 'hybrid') and
    extract an explicit target employee ID if mentioned (e.g. 'E012').
    """
    q_lower = query.lower()
    id_match = re.search(r"\b(E\d{3})\b", query, re.IGNORECASE)
    target_id = id_match.group(1).upper() if id_match else None

    has_personal = bool(target_id) or any(
        re.search(rf"\b{re.escape(kw)}\b", q_lower) for kw in PERSONAL_KEYWORDS
    )
    if not has_personal:
        return "policy_only", None

    if any(hint in q_lower for hint in EMPLOYEE_ONLY_HINTS) and "policy" not in q_lower:
        return "employee_data", target_id

    return "hybrid", target_id


def build_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    employee_ctx: dict[str, Any] | None,
    strategy: str = "strict_grounded",
) -> str:
    context_blocks = []
    for i, rc in enumerate(chunks, start=1):
        c = rc.chunk
        context_blocks.append(
            f"[Source {i}: {c.doc_id} | {c.section} | {c.version} | Effective {c.effective_date}]\n{c.text}"
        )
    policy_section = "\n\n".join(context_blocks) if context_blocks else "No policy passages retrieved."

    emp_section = "None required."
    if employee_ctx is not None:
        emp_section = (
            f"Employee ID: {employee_ctx['id']} | Name: {employee_ctx['name']} | "
            f"Department: {employee_ctx['department']} | Grade: {employee_ctx['grade']} | "
            f"Joining Date: {employee_ctx['joining_date']} | Confirmed On: {employee_ctx['confirmed_on']} | "
            f"Confirmed Status: {'Confirmed' if employee_ctx['is_confirmed'] else 'On Probation'} | "
            f"Annual Leave Balance: {employee_ctx['leave_balance']} | "
            f"WFH Days This Week: {employee_ctx['wfh_days_this_week']} | "
            f"Training Used (INR): {employee_ctx['annual_training_used_inr']}"
        )

    if strategy == "no_rag":
        return (
            "System Instruction: Answer the employee's HR question using general HR knowledge. "
            "Do not fabricate organization-specific numbers if unknown.\n"
            f"Question: {query}"
        )
    if strategy == "standard_qa":
        return (
            "System Instruction: Answer the HR question clearly using the policy context and employee data below.\n"
            f"Policy Context:\n{policy_section}\n\n"
            f"Employee Context:\n{emp_section}\n\n"
            f"Question: {query}"
        )

    return (
        "System Instruction: Answer the employee's HR question ONLY using the supplied organisational policy "
        "and authorised employee information. Cite supporting policy IDs and sections. "
        "If insufficient evidence exists, explicitly state that the information cannot be established and refer to HR.\n\n"
        f"Policy Context:\n{policy_section}\n\n"
        f"Employee Context:\n{emp_section}\n\n"
        f"Question: {query}"
    )


def _personalized_facts(query: str, emp: dict[str, Any]) -> list[str]:
    """Compute verified employee-specific facts grounded in the authorized DB record."""
    q = query.lower()
    facts: list[str] = []

    if any(k in q for k in ("carry", "roll over", "rollover", "unused", "leave balance", "remaining")):
        if not emp["is_confirmed"]:
            facts.append(
                f"Your record ({emp['id']}) shows confirmation date {emp['confirmed_on']}, so you are still on probation "
                f"at {emp['snapshot_date']} and can carry forward **0 days**."
            )
        elif emp["leave_balance"] is None:
            facts.append(
                f"Your record ({emp['id']}) has a missing leave balance. Please contact HR to reconcile your leave account."
            )
        else:
            cf = emp["carry_forward_eligible_days"]
            facts.append(
                f"Your record ({emp['id']}) shows **{emp['leave_balance']} unused annual leave days** and confirmed status "
                f"(since {emp['confirmed_on']}). Applying the 4-day policy cap, you may carry forward **{cf} days**."
            )

    if any(k in q for k in ("notice", "resign", "quit")):
        status = "confirmed" if emp["is_confirmed"] else "on probation"
        facts.append(
            f"Because {emp['id']} is currently **{status}** (confirmation date: {emp['confirmed_on']}), "
            f"your applicable notice period is **{emp['notice_period_days']} calendar days**."
        )

    if any(k in q for k in ("wfh", "work from home", "remote")):
        remaining_wfh = max(0, 2 - emp["wfh_days_this_week"])
        if not emp["is_confirmed"]:
            facts.append(
                f"Your record ({emp['id']}) is still on probation (until {emp['confirmed_on']}); WFH eligibility requires confirmation."
            )
        else:
            facts.append(
                f"You ({emp['id']}) have used **{emp['wfh_days_this_week']} WFH day(s)** this week, leaving **{remaining_wfh} day(s)** "
                "available under the 2-day weekly limit (subject to manager approval)."
            )

    if any(k in q for k in ("promotion", "promote", "grade", "eligible")):
        appr = emp.get("appraisal") or {}
        rating = appr.get("rating") or "Pending"
        facts.append(
            f"Your record ({emp['id']}) shows grade **{emp['grade']}**, joining date **{emp['joining_date']}**, "
            f"and latest appraisal rating **{rating}**."
        )

    if any(k in q for k in ("training", "learning", "course", "budget")):
        facts.append(
            f"You ({emp['id']}) have used **INR {emp['annual_training_used_inr']}** of your INR 8,000 annual budget, "
            f"leaving **INR {emp['remaining_training_budget_inr']}** remaining."
        )

    if any(k in q for k in ("appraisal", "self-assessment", "review")):
        appr = emp.get("appraisal") or {}
        sub = "submitted" if appr.get("self_assessment_submitted") else "not yet submitted"
        mgr = "completed" if appr.get("manager_review_completed") else "pending"
        facts.append(
            f"Your 2026 appraisal ({emp['id']}): self-assessment is **{sub}**, manager review is **{mgr}**."
        )

    if any(k in q for k in ("attendance", "punch", "clock")):
        logs = emp.get("recent_attendance") or []
        if logs:
            latest = logs[0]
            facts.append(
                f"Latest attendance log ({latest['work_date']}): status **{latest['status']}**."
            )

    if not facts:
        facts.append(
            f"Authorized context for {emp['id']} ({emp['name']}, {emp['department']}, Grade {emp['grade']}): "
            f"Confirmed={emp['is_confirmed']}, Leave balance={emp['leave_balance']}."
        )
    return facts


def _select_grounded_sentences(query: str, chunks: list[RetrievedChunk], max_sentences: int = 3) -> list[tuple[str, RetrievedChunk]]:
    q_tokens = set(tokenize(query))
    scored: list[tuple[float, str, RetrievedChunk]] = []
    for rc in chunks:
        clean_text = re.sub(r"^\[[^\]]+\]\s*", "", rc.chunk.text)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
        for sent in sentences:
            s_tokens = set(tokenize(sent))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            combined = 0.6 * rc.score + 0.4 * overlap
            scored.append((combined, sent, rc))
    scored.sort(key=lambda x: x[0], reverse=True)

    chosen: list[tuple[str, RetrievedChunk]] = []
    seen: set[str] = set()
    for _, sent, rc in scored:
        if sent not in seen:
            seen.add(sent)
            chosen.append((sent, rc))
        if len(chosen) >= max_sentences:
            break
    return chosen


def _call_optional_openai(prompt: str) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        import requests

        resp = requests.post(
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
            timeout=20,
        )
        if resp.ok:
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None


class HRAGPipeline:
    """End-to-end HRAG pipeline combining RBAC, Query Optimization, Retrieval, Reranking, and Grounded Generation."""

    def __init__(self, retriever: HybridRetriever, db_conn: sqlite3.Connection, config: RAGConfig) -> None:
        self.retriever = retriever
        self.db_conn = db_conn
        self.config = config

    def answer(
        self,
        query: str,
        actor_id: str,
        use_external_llm: bool = False,
        model_profile: ModelProfile | None = None,
        query_optimization: str = "off",
    ) -> AssistantResponse:
        t0 = time.perf_counter()
        steps: list[dict[str, str]] = []
        active_model_name = model_profile.name if model_profile else "Local Grounded Synthesizer"

        query_type, target_id = classify_query(query)
        steps.append({
            "label": "Query classification & RBAC check",
            "detail": f"Classified as **{query_type}** for actor `{actor_id}`"
            + (f" (requested target `{target_id}`)" if target_id else ""),
        })

        # RBAC check before retrieval/generation if employee data is needed
        emp_ctx: dict[str, Any] | None = None
        if query_type in ("employee_data", "hybrid"):
            ok, res = get_authorized_employee_context(self.db_conn, actor_id, target_id)
            if not ok:
                elapsed = (time.perf_counter() - t0) * 1000
                steps.append({"label": "RBAC enforcement", "detail": str(res)})
                return AssistantResponse(
                    answer=str(res),
                    query_type=query_type,
                    abstained=False,
                    access_denied=True,
                    citations=[],
                    retrieved_chunks=[],
                    employee_context_used=None,
                    prompt_used="",
                    retrieval_latency_ms=0.0,
                    generation_latency_ms=elapsed,
                    total_latency_ms=elapsed,
                    input_tokens=len(query.split()),
                    output_tokens=len(str(res).split()),
                    steps=steps,
                    model_used=active_model_name,
                )
            assert isinstance(res, dict)
            emp_ctx = res

        # Standalone No-RAG baseline mode
        if self.config.prompt_strategy == "no_rag":
            prompt = build_prompt(query, [], emp_ctx, strategy="no_rag")
            t_gen0 = time.perf_counter()
            ext = None
            if model_profile and model_profile.provider != "local":
                ok_api, api_out = call_llm_api(prompt, model_profile)
                ext = api_out if ok_api else None
            if ext:
                answer_text = ext
            else:
                answer_text = (
                    "General HR guidance (No-RAG baseline): Policies vary by organisation. "
                    "Typically, annual leave carry-forward, notice periods, and expense limits are defined in "
                    "your company handbook; without policy retrieval I cannot verify exact company clauses."
                )
            gen_ms = (time.perf_counter() - t_gen0) * 1000
            total_ms = (time.perf_counter() - t0) * 1000
            steps.append({"label": "No-RAG baseline generation", "detail": "Generated without policy retrieval."})
            return AssistantResponse(
                answer=answer_text,
                query_type=query_type,
                abstained=False,
                access_denied=False,
                citations=[],
                retrieved_chunks=[],
                employee_context_used=emp_ctx,
                prompt_used=prompt,
                retrieval_latency_ms=0.0,
                generation_latency_ms=gen_ms,
                total_latency_ms=total_ms,
                input_tokens=len(prompt.split()),
                output_tokens=len(answer_text.split()),
                steps=steps,
                model_used=active_model_name,
            )

        # Query optimization phase
        opt_res = optimize_query(query, mode=query_optimization, profile=model_profile)
        if opt_res.mode_used != "off":
            steps.append({
                "label": f"Query optimization ({opt_res.mode_used})",
                "detail": f"{opt_res.notes} Queries: {', '.join(f'`{q}`' for q in opt_res.sub_queries)}",
            })

        # Retrieval phase (single-query or multi-query RRF)
        t_ret0 = time.perf_counter()
        retrieved = retrieve_with_rrf(
            retriever=self.retriever,
            queries=opt_res.sub_queries,
            method=self.config.retrieval_method,
            top_k=self.config.top_k,
            alpha=self.config.hybrid_alpha,
            use_reranker=self.config.use_reranker,
            rerank_candidates=self.config.rerank_candidates,
        )
        ret_ms = (time.perf_counter() - t_ret0) * 1000

        steps.append({
            "label": f"Retrieved {len(retrieved)} passages ({self.config.retrieval_method}"
            + (" + rerank" if self.config.use_reranker else "") + ")",
            "detail": ", ".join(f"`{r.chunk.doc_id}/{r.chunk.section}` ({r.score:.2f})" for r in retrieved[:3])
            or "No matching passages",
        })

        prompt = build_prompt(query, retrieved, emp_ctx, strategy=self.config.prompt_strategy)

        # Abstention check for insufficient evidence
        t_gen0 = time.perf_counter()
        top_score = retrieved[0].score if retrieved else 0.0
        top_dense = retrieved[0].dense_score if retrieved else 0.0
        domain_generic = {
            "company", "organisation", "organization", "employee", "employees",
            "staff", "policy", "policies", "offer", "provide", "allow", "allowed",
            "rule", "rules", "work", "leave", "pay", "benefit", "benefits",
        }
        q_tokens = set(tokenize(opt_res.rewritten_query))
        q_specific = q_tokens - domain_generic or q_tokens
        best_specific_overlap = 0.0
        for r in retrieved[:3]:
            c_tokens = set(tokenize(r.chunk.text))
            if q_specific:
                best_specific_overlap = max(
                    best_specific_overlap, len(q_specific & c_tokens) / len(q_specific)
                )

        if self.config.use_reranker:
            low_semantic = top_score < 0.35
        elif self.config.retrieval_method in ("dense", "hybrid"):
            low_semantic = top_dense < 0.36
        else:
            low_semantic = best_specific_overlap < 0.45

        insufficient = (
            query_type != "employee_data"
            and (
                not retrieved
                or (low_semantic and best_specific_overlap < 0.45)
                or (top_score < self.config.abstention_threshold and best_specific_overlap < 0.35)
            )
        )

        if insufficient and self.config.prompt_strategy == "strict_grounded":
            gen_ms = (time.perf_counter() - t_gen0) * 1000
            total_ms = (time.perf_counter() - t0) * 1000
            steps.append({"label": "Abstention triggered", "detail": f"Top score {top_score:.2f} below threshold; referring to HR."})
            return AssistantResponse(
                answer=ABSTENTION_TEXT,
                query_type=query_type,
                abstained=True,
                access_denied=False,
                citations=[],
                retrieved_chunks=retrieved,
                employee_context_used=emp_ctx,
                prompt_used=prompt,
                retrieval_latency_ms=ret_ms,
                generation_latency_ms=gen_ms,
                total_latency_ms=total_ms,
                input_tokens=len(prompt.split()),
                output_tokens=len(ABSTENTION_TEXT.split()),
                steps=steps,
                optimized_query=opt_res,
                model_used=active_model_name,
            )

        ext_answer: str | None = None
        if model_profile and model_profile.provider != "local":
            ok_api, api_out = call_llm_api(prompt, model_profile)
            if ok_api:
                ext_answer = api_out
            else:
                steps.append({
                    "label": "API model fallback",
                    "detail": f"{model_profile.name} returned `{api_out[:120]}`; fell back to Local Grounded Synthesizer.",
                })
                active_model_name = "Local Grounded Synthesizer (Fallback)"

        citations: list[dict[str, str]] = []
        seen_cites: set[str] = set()

        if ext_answer:
            answer_text = ext_answer
            for r in retrieved[:3]:
                cid = f"{r.chunk.doc_id}:{r.chunk.section}"
                if cid not in seen_cites:
                    seen_cites.add(cid)
                    citations.append({
                        "doc_id": r.chunk.doc_id,
                        "policy_name": r.chunk.policy_name,
                        "section": r.chunk.section,
                        "version": r.chunk.version,
                        "effective_date": r.chunk.effective_date,
                    })
        else:
            parts: list[str] = []
            if emp_ctx is not None:
                parts.extend(_personalized_facts(query, emp_ctx))

            if query_type != "employee_data" and retrieved:
                selected = _select_grounded_sentences(query, retrieved, max_sentences=3)
                for sent, rc in selected:
                    cite_tag = f"[{rc.chunk.doc_id} / {rc.chunk.section} / {rc.chunk.version}]"
                    parts.append(f"{sent} {cite_tag}")
                    cid = f"{rc.chunk.doc_id}:{rc.chunk.section}"
                    if cid not in seen_cites:
                        seen_cites.add(cid)
                        citations.append({
                            "doc_id": rc.chunk.doc_id,
                            "policy_name": rc.chunk.policy_name,
                            "section": rc.chunk.section,
                            "version": rc.chunk.version,
                            "effective_date": rc.chunk.effective_date,
                        })

            answer_text = "\n\n".join(parts) if parts else ABSTENTION_TEXT

        gen_ms = (time.perf_counter() - t_gen0) * 1000
        total_ms = (time.perf_counter() - t0) * 1000
        steps.append({
            "label": f"Grounded answer generated ({active_model_name})",
            "detail": f"Attached {len(citations)} citation(s) in {total_ms:.1f} ms.",
        })

        return AssistantResponse(
            answer=answer_text,
            query_type=query_type,
            abstained=False,
            access_denied=False,
            citations=citations,
            retrieved_chunks=retrieved,
            employee_context_used=emp_ctx,
            prompt_used=prompt,
            retrieval_latency_ms=ret_ms,
            generation_latency_ms=gen_ms,
            total_latency_ms=total_ms,
            input_tokens=len(prompt.split()),
            output_tokens=len(answer_text.split()),
            steps=steps,
            optimized_query=opt_res,
            model_used=active_model_name,
        )
