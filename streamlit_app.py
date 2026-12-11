import streamlit as st

from hrag.config import SNAPSHOT_DATE
from hrag.database import get_employee, list_employees
from hrag.services import get_db_connection

st.set_page_config(page_title="HRAG intelligent HRMS", page_icon=":material/hub:", layout="wide")

db = get_db_connection()
employees = list_employees(db)
emp_labels = {e["id"]: f"{e['id']} — {e['name']} ({e['role'].upper()})" for e in employees}

if "actor_id" not in st.session_state:
    st.session_state.actor_id = "E005"
if "policy_version_key" not in st.session_state:
    st.session_state.policy_version_key = 1

with st.sidebar:
    st.markdown("### :material/shield_person: Identity & RBAC")
    selected_id = st.selectbox(
        "Signed-in user",
        options=[e["id"] for e in employees],
        format_func=lambda eid: emp_labels[eid],
        key="actor_id",
        help="Switch between Employee (E001–E038), HR (E039), and Admin (E040) to test role-based access control.",
    )
    actor = get_employee(db, selected_id)
    assert actor is not None
    role = actor["role"]
    role_badge = {
        "employee": ":blue-badge[:material/person: Employee]",
        "hr": ":green-badge[:material/groups: HR Personnel]",
        "admin": ":violet-badge[:material/admin_panel_settings: Administrator]",
    }[role]
    st.markdown(f"**Role:** {role_badge}")
    st.caption(f"{actor['department']} · {actor['job_title']} · Grade {actor['grade']}")
    st.caption(f"Snapshot date: {SNAPSHOT_DATE} · Synthetic data only")

# Build role-aware navigation
pages: dict[str, list[st.Page]] = {
    "Self-service": [
        st.Page(
            "app_pages/chatbot.py",
            title="HR policy assistant",
            icon=":material/chat:",
            help="Ask policy, personalised leave/notice/WFH, or multi-section HR questions with grounded citations.",
            default=True,
        ),
        st.Page(
            "app_pages/employee_portal.py",
            title="My HR portal",
            icon=":material/badge:",
            help="View employee profile, annual leave carry-forward eligibility, attendance logs, and appraisal status.",
        ),
    ],
    "Governance & research": [
        st.Page(
            "app_pages/policy_management.py",
            title="Policy library & versions",
            icon=":material/policy:",
            help="Browse active and archived HR policies. Administrators can publish new policy versions and re-index.",
        ),
        st.Page(
            "app_pages/experiments.py",
            title="RAG experiments & evaluation",
            icon=":material/science:",
            help="Run controlled one-variable-at-a-time RAG experiments (E1–E7) and inspect retrieval, faithfulness, and latency metrics.",
        ),
        st.Page(
            "app_pages/settings.py",
            title="AI models & query optimization",
            icon=":material/settings:",
            help="Add AI models via API (OpenAI, Gemini, Anthropic, Groq, Ollama, custom) and configure RAG query optimization.",
        ),
    ],
}

if role in ("hr", "admin"):
    pages["Self-service"].append(
        st.Page(
            "app_pages/hr_dashboard.py",
            title="HR workforce dashboard",
            icon=":material/dashboard:",
            help="Organization-wide employee directory, leave balances, attendance, and appraisal analytics (HR & Admin only).",
        )
    )

page = st.navigation(pages, position="sidebar")
st.title(page.title, icon=page.icon, anchor=False)
page.run()
