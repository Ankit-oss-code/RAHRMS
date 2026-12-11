import sqlite3
import streamlit as st

from hrag.chunking import PolicyChunk, chunk_policies
from hrag.database import init_database
from hrag.policies import PolicyDocument, load_policies
from hrag.retrieval import HybridRetriever


@st.cache_resource
def get_db_connection() -> sqlite3.Connection:
    return init_database()


@st.cache_data(ttl="10m")
def get_cached_policies() -> list[PolicyDocument]:
    return load_policies()


@st.cache_resource(max_entries=8)
def get_cached_retriever(
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    active_only: bool,
    policy_version_key: int,
) -> tuple[HybridRetriever, list[PolicyChunk]]:
    del policy_version_key  # cache-busting key when policies are updated
    policies = load_policies()
    chunks = chunk_policies(
        policies,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        active_only=active_only,
    )
    retriever = HybridRetriever(
        chunks,
        embedding_model=embedding_model,
        enable_dense=True,
    )
    return retriever, chunks
