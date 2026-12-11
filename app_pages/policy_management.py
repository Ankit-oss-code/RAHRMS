import datetime
import streamlit as st

from hrag.database import get_employee
from hrag.policies import (
    extract_text_from_uploaded_file,
    load_policies,
    publish_policy_version,
)
from hrag.services import get_cached_policies, get_db_connection

st.caption("Browse approved organisational HR policies with version metadata. Administrators can publish new policy versions and re-index.")

db = get_db_connection()
actor = get_employee(db, st.session_state.actor_id)
is_admin = bool(actor and actor["role"] == "admin")

policies = load_policies()

show_archived = st.toggle("Show archived / superseded policy versions", value=True)
filtered = policies if show_archived else [p for p in policies if p.is_active]

for idx, p in enumerate(filtered):
    status_badge = ":green-badge[Active]" if p.is_active else ":gray-badge[Archived]"
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{p.doc_id} — {p.policy_name}** {status_badge}")
            st.caption(f"Category: {p.category} · Version: {p.version} · Effective: {p.effective_date}")
        for sec in p.sections:
            st.markdown(f"**{sec['section']}**")
            st.write(sec["text"])

st.divider()
st.subheader("Administrative policy publishing", icon=":material/admin_panel_settings:")
if not is_admin:
    st.info("Switch to Administrator (`E040`) in the sidebar to publish new policy versions or upload documents.")
else:
    with st.form("publish_policy_form", border=True):
        c1, c2, c3 = st.columns(3)
        doc_id = c1.text_input("Policy code (e.g. LV or NEW1)", value="LV")
        policy_name = c2.text_input("Policy name", value="Annual Leave & Time-Off Policy")
        category = c3.text_input("Category", value="Leave")

        c4, c5 = st.columns(2)
        version = c4.text_input("New version tag", value="v3")
        effective_date = c5.date_input("Effective date", value=datetime.date(2026, 12, 15)).isoformat()

        section_title = st.text_input("Section heading", value="Carry-Forward")
        section_text = st.text_area(
            "Clause text (or upload a file below)",
            height=120,
            placeholder="Enter the approved policy clause text...",
        )
        uploaded = st.file_uploader("Optional policy document (.txt, .md, .pdf)", type=["txt", "md", "pdf"])
        submitted = st.form_submit_button("Publish & re-index policy", type="primary", icon=":material/publish:")

    if submitted:
        final_text = section_text.strip()
        if uploaded is not None:
            try:
                final_text = extract_text_from_uploaded_file(uploaded.name, uploaded.getvalue())
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()

        if not doc_id.strip() or not final_text:
            st.warning("Provide both a policy code and policy text (or upload a document).")
        else:
            publish_policy_version(
                doc_id=doc_id.strip().upper(),
                policy_name=policy_name.strip(),
                category=category.strip(),
                version=version.strip(),
                effective_date=effective_date,
                sections=[{"section": section_title.strip() or "General", "text": final_text}],
            )
            get_cached_policies.clear()
            st.session_state.policy_version_key += 1
            st.success(f"Published `{doc_id.strip().upper()}` ({version}) and marked vector/BM25 index for rebuild.")
            st.rerun()
