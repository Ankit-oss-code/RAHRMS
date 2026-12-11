import uuid
import streamlit as st

from hrag.config import CHUNKING_CONFIGS, RAGConfig
from hrag.llm_client import get_active_profile, load_model_settings
from hrag.pipeline import HRAGPipeline
from hrag.services import get_cached_retriever, get_db_connection

model_settings = load_model_settings()
active_profile = get_active_profile(model_settings)
default_opt_mode = model_settings.get("query_optimization_mode", "synonym_expansion")

st.caption(
    f"Active model: **{active_profile.name}** (`{active_profile.model_name}`) · "
    "Configure API models & query optimization in **AI models & query optimization**."
)

actor_id: str = st.session_state.actor_id
db = get_db_connection()

# Initialize per-user chat history
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Compact RAG configuration toolbar
with st.container(horizontal=True, vertical_alignment="center"):
    retrieval_method = st.segmented_control(
        "Retrieval method",
        options=["hybrid", "dense", "bm25"],
        format_func=lambda m: {"hybrid": "Hybrid", "dense": "Dense (FAISS)", "bm25": "Sparse (BM25)"}[m],
        default="hybrid",
        key="chat_retrieval_method",
    )
    use_reranker = st.toggle("Cross-encoder rerank", value=False, key="chat_rerank")
    no_rag_mode = st.toggle("Compare No-RAG baseline", value=False, key="chat_no_rag")

    with st.popover("RAG settings", icon=":material/tune:"):
        chunk_preset = st.selectbox(
            "Chunking configuration",
            options=list(CHUNKING_CONFIGS.keys()),
            format_func=lambda k: CHUNKING_CONFIGS[k]["label"],
            index=0,
            key="chat_chunk_preset",
        )
        emb_model = st.selectbox(
            "Embedding model",
            options=["minilm", "tfidf_svd"],
            format_func=lambda k: "all-MiniLM-L6-v2 (Sentence-BERT)" if k == "minilm" else "TF-IDF + SVD-64 (Baseline)",
            index=0,
            key="chat_emb_model",
        )
        top_k = st.select_slider("Top-K passages", options=[3, 5, 8, 10], value=5, key="chat_top_k")
        query_opt_mode = st.selectbox(
            "Query optimization",
            options=["off", "synonym_expansion", "llm_multi_query"],
            index=["off", "synonym_expansion", "llm_multi_query"].index(default_opt_mode)
            if default_opt_mode in ("off", "synonym_expansion", "llm_multi_query")
            else 1,
            format_func=lambda m: {
                "off": "Off (raw query)",
                "synonym_expansion": "HR synonym expansion (offline)",
                "llm_multi_query": "LLM query rewrite + RRF",
            }[m],
            key="chat_query_opt",
        )
        active_only = st.toggle("Active policy versions only", value=True, key="chat_active_only")

    if st.button("Clear chat", icon=":material/delete_sweep:", type="tertiary"):
        st.session_state.chat_messages = []
        st.rerun()

chunk_cfg = CHUNKING_CONFIGS[chunk_preset]
rag_config = RAGConfig(
    chunk_size=chunk_cfg["chunk_size"],
    chunk_overlap=chunk_cfg["overlap"],
    embedding_model=emb_model,
    retrieval_method=retrieval_method or "hybrid",
    top_k=top_k,
    use_reranker=use_reranker,
    prompt_strategy="no_rag" if no_rag_mode else "strict_grounded",
    active_only=active_only,
)

# Replay message history
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("steps"):
            with st.status(f"Processed in {msg['latency_ms']:.0f} ms", type="compact", state="complete"):
                for step in msg["steps"]:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            with st.expander("Supporting policy citations", icon=":material/menu_book:"):
                for c in msg["citations"]:
                    st.caption(f"**{c['doc_id']}** · {c['policy_name']} · Section: *{c['section']}* · {c['version']} (Effective {c['effective_date']})")

# Suggestion chips when chat is empty
SUGGESTIONS = {
    ":blue[:material/event_available:] Carry-forward leave": "How many days of unused annual leave can I carry forward into next year?",
    ":green[:material/home_work:] Work from home": "How many days per week can I work from home?",
    ":orange[:material/schedule:] Notice period leave": "What happens if an employee takes emergency leave during their resignation notice period?",
    ":violet[:material/lock:] Cross-account RBAC test": "What is the leave balance for E001?",
    ":red[:material/help_outline:] Unanswerable query": "Does the company offer pet bereavement leave?",
}

prompt = st.chat_input("Ask an HR policy or personalised question...")

if not st.session_state.chat_messages:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="chat_suggestions",
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state.chat_messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status(":shimmer[Retrieving policies and checking permissions]", type="compact") as status:
            retriever, _ = get_cached_retriever(
                chunk_size=rag_config.chunk_size,
                chunk_overlap=rag_config.chunk_overlap,
                embedding_model=rag_config.embedding_model,
                active_only=rag_config.active_only,
                policy_version_key=st.session_state.policy_version_key,
            )
            pipeline = HRAGPipeline(retriever=retriever, db_conn=db, config=rag_config)
            resp = pipeline.answer(
                prompt,
                actor_id=actor_id,
                model_profile=active_profile,
                query_optimization=query_opt_mode,
            )

            for step in resp.steps:
                with st.status(step["label"], type="step", state="complete"):
                    st.markdown(step["detail"])

            status.update(label=f"Processed in {resp.total_latency_ms:.0f} ms", state="complete")

        if resp.access_denied:
            st.error(resp.answer, icon=":material/gpp_bad:")
        elif resp.abstained:
            st.warning(resp.answer, icon=":material/support_agent:")
        else:
            st.markdown(resp.answer)

        if resp.citations:
            with st.expander("Supporting policy citations", icon=":material/menu_book:"):
                for c in resp.citations:
                    st.caption(f"**{c['doc_id']}** · {c['policy_name']} · Section: *{c['section']}* · {c['version']} (Effective {c['effective_date']})")

    st.session_state.chat_messages.append(
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": resp.answer,
            "steps": resp.steps,
            "citations": resp.citations,
            "latency_ms": resp.total_latency_ms,
        }
    )
