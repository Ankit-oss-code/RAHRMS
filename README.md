# HRAG — Intelligent HRMS with Retrieval-Augmented Generation

A modular, five-layer Human Resource Management System (HRMS) integrated with Retrieval-Augmented Generation (RAG), role-based access control (RBAC), policy versioning, grounded citation generation, abstention handling, and a controlled one-variable-at-a-time experimental evaluation suite.

## Architecture

1. **Presentation Layer (`streamlit_app.py`, `app_pages/`)**: Multi-page Streamlit application (`HR policy assistant`, `My HR portal`, `HR workforce dashboard`, `Policy library & versions`, `RAG experiments & evaluation`).
2. **Application & Security Layer (`hrag/database.py`, `hrag/pipeline.py`)**: Simulated authentication, RBAC (`employee`, `hr`, `admin`), query classification (`policy_only`, `employee_data`, `hybrid`), and authorized employee context injection.
3. **HRMS Domain Layer (`hrag/database.py`, `hrag/policies.py`)**: Employee records, leave management, attendance logs, performance appraisals, and versioned HR policy management.
4. **RAG & AI Layer (`hrag/chunking.py`, `hrag/retrieval.py`, `hrag/pipeline.py`)**: Structure-aware token chunking (`C1`–`C4`), Sentence-BERT (`all-MiniLM-L6-v2`) + FAISS dense retrieval, BM25 sparse retrieval, alpha-blended Hybrid retrieval, Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), grounded synthesis with citations, and abstention (`cannot establish, refer to HR`).
5. **Data & Evaluation Layer (`data/`, `hrag/eval_dataset.py`, `hrag/evaluator.py`)**: SQLite database (40 synthetic employees), 12 fictional multi-section HR policies (with active/archived versions), and 90 evaluation questions (30 simple, 20 multi-section, 25 personalised, 15 unanswerable) + 30 RBAC privacy probes.

## Quick Start

```powershell
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

## Run Tests & Controlled Experiments

```powershell
python tests/test_hrag.py
python scripts/run_experiments.py
```
