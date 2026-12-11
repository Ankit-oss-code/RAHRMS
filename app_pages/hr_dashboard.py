import pandas as pd
import streamlit as st

from hrag.config import SNAPSHOT_DATE
from hrag.database import get_employee, list_employees
from hrag.services import get_db_connection

db = get_db_connection()
actor = get_employee(db, st.session_state.actor_id)
if not actor or actor["role"] not in ("hr", "admin"):
    st.error("Access denied: HR Dashboard requires HR Personnel or Administrator role.", icon=":material/lock:")
    st.stop()

st.caption("Organization-wide workforce overview, leave balances, and appraisal completion (HR & Admin access only).")

employees = list_employees(db)
df = pd.DataFrame(employees)
df["status"] = df["confirmed_on"].apply(lambda d: "Confirmed" if d and d <= SNAPSHOT_DATE else "On Probation")

appraisals_df = pd.read_sql_query("SELECT * FROM appraisals", db)
merged = df.merge(appraisals_df, left_on="id", right_on="employee_id", how="left")

# KPI row
with st.container(horizontal=True):
    st.metric("Total employees", len(df), border=True)
    st.metric("Confirmed staff", int((df["status"] == "Confirmed").sum()), border=True)
    st.metric("On probation", int((df["status"] == "On Probation").sum()), border=True)
    st.metric("Missing leave records", int(df["leave_balance"].isna().sum()), border=True)
    st.metric(
        "Appraisals completed",
        f"{int(merged['manager_review_completed'].sum())} / {len(merged)}",
        border=True,
    )

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Headcount by department")
        dept_counts = df.groupby("department", as_index=False)["id"].count().rename(columns={"id": "count"})
        st.echarts_chart(
            {
                "dataset": {"source": dept_counts},
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [{"type": "bar", "name": "Employees"}],
            },
            height=280,
            alt="Headcount distribution across departments",
        )

with col2:
    with st.container(border=True):
        st.subheader("Appraisal ratings distribution")
        rating_counts = (
            merged["rating"]
            .fillna("Pending")
            .value_counts()
            .reset_index()
            .rename(columns={"rating": "Rating", "count": "Employees"})
        )
        st.echarts_chart(
            {
                "dataset": {"source": rating_counts},
                "tooltip": {"trigger": "item"},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["45%", "70%"],
                        "label": {"show": True, "formatter": "{b}: {c}"},
                    }
                ],
            },
            height=280,
            alt="Appraisal rating breakdown across workforce",
        )

with st.container(border=True):
    st.subheader("Employee directory")
    dept_filter = st.multiselect(
        "Filter by department",
        options=sorted(df["department"].unique().tolist()),
        default=[],
    )
    view_df = merged if not dept_filter else merged[merged["department"].isin(dept_filter)]
    display_cols = [
        "id", "name", "department", "role", "grade", "status",
        "confirmed_on", "leave_balance", "wfh_days_this_week", "rating",
    ]
    st.dataframe(
        view_df[display_cols],
        hide_index=True,
        alt="Searchable organization employee directory",
    )
