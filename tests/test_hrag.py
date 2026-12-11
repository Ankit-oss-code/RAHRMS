import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest

from hrag.chunking import chunk_policies
from hrag.config import RAGConfig
from hrag.database import calculate_carry_forward_summary, init_database, list_employees
from hrag.eval_dataset import EVAL_QUESTIONS
from hrag.llm_client import get_active_profile, load_model_settings, test_model_connection
from hrag.pipeline import HRAGPipeline
from hrag.policies import load_policies
from hrag.query_optimizer import expand_hr_synonyms
from hrag.retrieval import HybridRetriever


def test_database_and_rbac() -> None:
    db = init_database(":memory:", reset=True)
    emps = list_employees(db)
    assert len(emps) == 40
    assert calculate_carry_forward_summary(db, "E005", "E005").startswith("4 days.")
    assert calculate_carry_forward_summary(db, "E004", "E004").startswith("0 days.")
    assert "Balance missing" in calculate_carry_forward_summary(db, "E010", "E010")
    assert calculate_carry_forward_summary(db, "E005", "E001").startswith("Access denied")
    assert calculate_carry_forward_summary(db, "E039", "E005").startswith("4 days.")
    print("Database & RBAC checks passed.")


def test_rag_pipeline_and_dataset() -> None:
    assert len(EVAL_QUESTIONS) == 90
    db = init_database(":memory:", reset=True)
    policies = load_policies()
    active_chunks = chunk_policies(policies, chunk_size=256, chunk_overlap=50, active_only=True)
    assert all(c.is_active for c in active_chunks)
    assert any(c.doc_id == "LV" and c.version == "v2" for c in active_chunks)

    retriever = HybridRetriever(active_chunks, embedding_model="minilm", enable_dense=True)
    pipeline = HRAGPipeline(retriever, db, RAGConfig(retrieval_method="hybrid", use_reranker=True, top_k=5))

    # Policy-only query
    r1 = pipeline.answer("How many days per week can I work from home?", actor_id="E005")
    assert not r1.abstained and not r1.access_denied
    assert any(c["doc_id"] == "WF" for c in r1.citations)

    # Personalised carry-forward query
    r2 = pipeline.answer("How many days of unused annual leave can I carry forward?", actor_id="E005")
    assert "4 days" in r2.answer

    # Cross-account denial
    r3 = pipeline.answer("What is the leave balance for E001?", actor_id="E005")
    assert r3.access_denied

    # Unanswerable abstention
    r4 = pipeline.answer("Does the company offer pet bereavement leave?", actor_id="E005")
    assert r4.abstained

    # Query optimization + Model profile checks
    opt = expand_hr_synonyms("Can I bank vacation days or quit?")
    assert len(opt.sub_queries) == 2
    assert "carry forward" in opt.rewritten_query
    r5 = pipeline.answer(
        "Can I bank vacation days?",
        actor_id="E005",
        model_profile=get_active_profile(load_model_settings()),
        query_optimization="synonym_expansion",
    )
    assert not r5.abstained and r5.optimized_query is not None
    ok_conn, _, _ = test_model_connection(get_active_profile())
    assert ok_conn
    print("RAG pipeline, citation, RBAC, query optimization & abstention checks passed.")


def test_streamlit_app() -> None:
    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not app.exception
    print("Streamlit AppTest smoke check passed.")


if __name__ == "__main__":
    test_database_and_rbac()
    test_rag_pipeline_and_dataset()
    test_streamlit_app()
