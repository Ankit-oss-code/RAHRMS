import pandas as pd
import streamlit as st

from hrag.database import (
    calculate_carry_forward_summary,
    get_authorized_employee_context,
    list_employees,
)
from hrag.services import get_db_connection

db = get_db_connection()
actor_id: str = st.session_state.actor_id
employees = list_employees(db)
actor_row = next(e for e in employees if e["id"] == actor_id)

target_id = actor_id
if actor_row["role"] in ("hr", "admin"):
    target_id = st.selectbox(
        "Inspect employee record (HR/Admin privilege)",
        options=[e["id"] for e in employees],
        index=[e["id"] for e in employees].index(actor_id),
        format_func=lambda eid: f"{eid} — {next(x['name'] for x in employees if x['id'] == eid)}",
    )
else:
    st.caption(f"Showing private HR records for signed-in employee `{actor_id}`. Cross-employee access is restricted.")

ok, ctx = get_authorized_employee_context(db, actor_id, target_id)
if not ok or not isinstance(ctx, dict):
    st.error(str(ctx), icon=":material/lock:")
    st.stop()

# KPI row
with st.container(horizontal=True):
    st.metric("Employee ID", ctx["id"], border=True)
    st.metric(
        "Annual leave balance",
        f"{ctx['leave_balance']} days" if ctx["leave_balance"] is not None else "Missing",
        border=True,
    )
    cf = ctx["carry_forward_eligible_days"]
    st.metric(
        "Carry-forward eligible",
        f"{cf} days" if cf is not None else "Unknown",
        border=True,
    )
    st.metric("Notice period", f"{ctx['notice_period_days']} days", border=True)
    st.metric("Training budget left", f"INR {ctx['remaining_training_budget_inr']:,}", border=True)

tab_profile, tab_leave, tab_attendance, tab_appraisal = st.tabs(
    ["Profile", "Leave & carry-forward", "Attendance", "Performance appraisal"]
)

with tab_profile:
    with st.container(border=True):
        st.subheader("Employment details")
        profile_df = pd.DataFrame(
            [
                {"Attribute": "Full name", "Value": ctx["name"]},
                {"Attribute": "Department", "Value": ctx["department"]},
                {"Attribute": "Job title", "Value": ctx["job_title"]},
                {"Attribute": "Grade", "Value": ctx["grade"]},
                {"Attribute": "Joining date", "Value": ctx["joining_date"]},
                {"Attribute": "Confirmation date", "Value": ctx["confirmed_on"]},
                {"Attribute": "Status", "Value": "Confirmed" if ctx["is_confirmed"] else "On Probation"},
            ]
        )
        st.table(profile_df, alt="Employee profile attributes")

with tab_leave:
    st.info(calculate_carry_forward_summary(db, actor_id, target_id), title="Carry-forward eligibility")
    if ctx["recent_leaves"]:
        st.subheader("Recent leave requests")
        st.dataframe(
            pd.DataFrame(ctx["recent_leaves"]),
            hide_index=True,
            alt="Recent leave requests for the selected employee",
        )

with tab_attendance:
    st.metric("WFH days used this week", f"{ctx['wfh_days_this_week']} / 2", border=True)
    if ctx["recent_attendance"]:
        st.subheader("Recent attendance logs")
        st.dataframe(
            pd.DataFrame(ctx["recent_attendance"]),
            hide_index=True,
            alt="Recent attendance and missed punch records",
        )

with tab_appraisal:
    appr = ctx.get("appraisal")
    if appr:
        with st.container(border=True):
            st.subheader(f"Appraisal cycle {appr['cycle_year']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Self-assessment", "Submitted" if appr["self_assessment_submitted"] else "Pending")
            c2.metric("Manager review", "Completed" if appr["manager_review_completed"] else "Pending")
            c3.metric("Rating", appr["rating"] or "Pending")
            st.caption(f"Promotion nominated: {'Yes' if appr['promotion_nominated'] else 'No'}")
    else:
        st.info("No appraisal record found for this cycle.")
