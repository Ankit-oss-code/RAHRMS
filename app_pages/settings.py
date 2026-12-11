from dataclasses import asdict
import uuid
import streamlit as st

from hrag.llm_client import (
    PROVIDER_PRESETS,
    ModelProfile,
    get_active_profile,
    load_model_settings,
    save_model_settings,
    test_model_connection,
)

st.caption("Configure external or local AI model APIs (OpenAI, Gemini, Anthropic, Groq, OpenRouter, Ollama, or custom endpoints) and RAG query optimization.")

settings = load_model_settings()
profiles = [ModelProfile(**p) for p in settings["profiles"]]
active_profile = get_active_profile(settings)

# Active model & query optimization summary
with st.container(border=True):
    st.subheader("Active generation & query optimization", icon=":material/tune:")
    c1, c2 = st.columns(2)
    with c1:
        profile_map = {p.id: p for p in profiles}
        selected_id = st.selectbox(
            "Active AI model",
            options=list(profile_map.keys()),
            index=list(profile_map.keys()).index(active_profile.id) if active_profile.id in profile_map else 0,
            format_func=lambda pid: f"{profile_map[pid].name} ({profile_map[pid].model_name})",
        )
    with c2:
        opt_options = {
            "off": "Off (raw user query)",
            "synonym_expansion": "HR synonym expansion (fast, offline)",
            "llm_multi_query": "LLM query rewrite + multi-query RRF (uses active API model)",
        }
        current_opt = settings.get("query_optimization_mode", "synonym_expansion")
        selected_opt = st.selectbox(
            "Default RAG query optimization",
            options=list(opt_options.keys()),
            index=list(opt_options.keys()).index(current_opt) if current_opt in opt_options else 1,
            format_func=lambda k: opt_options[k],
        )

    if st.button("Save active defaults", type="primary", icon=":material/save:"):
        settings["active_model_id"] = selected_id
        settings["query_optimization_mode"] = selected_opt
        save_model_settings(settings)
        st.success("Saved active AI model and query optimization defaults.")
        st.rerun()

st.divider()

# Configured model profiles list
st.subheader("Saved AI model profiles", icon=":material/model_training:")
for p in profiles:
    is_active = p.id == active_profile.id
    badge = ":green-badge[Active]" if is_active else ":gray-badge[Saved]"
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{p.name}** {badge}")
            st.caption(f"Provider: `{p.provider}` · Model: `{p.model_name}` · Temp: `{p.temperature}` · Max tokens: `{p.max_tokens}`")
        if p.base_url:
            st.caption(f"Endpoint: `{p.base_url}` · API key: `{'Configured' if p.api_key else 'Not set (uses env if available)'}`")

        with st.container(horizontal=True):
            if st.button("Test connection", key=f"test_{p.id}", icon=":material/network_check:"):
                with st.spinner(f"Testing {p.name}..."):
                    ok, msg, ms = test_model_connection(p)
                if ok:
                    st.success(f"Connected ({ms:.0f} ms): {msg}")
                else:
                    st.error(f"Connection failed: {msg}")

            if not is_active and st.button("Set active", key=f"activate_{p.id}", icon=":material/check_circle:"):
                settings["active_model_id"] = p.id
                save_model_settings(settings)
                st.rerun()

            if p.id != "local-default" and st.button("Delete", key=f"del_{p.id}", icon=":material/delete:", type="tertiary"):
                settings["profiles"] = [raw for raw in settings["profiles"] if raw["id"] != p.id]
                if settings["active_model_id"] == p.id:
                    settings["active_model_id"] = "local-default"
                save_model_settings(settings)
                st.rerun()

st.divider()

# Add a new AI model via API
st.subheader("Add an AI model via API", icon=":material/add_circle:")
preset_name = st.selectbox("Provider preset", options=list(PROVIDER_PRESETS.keys()), index=1)
preset = PROVIDER_PRESETS[preset_name]

with st.form("add_model_form", border=True):
    c1, c2 = st.columns(2)
    display_name = c1.text_input("Profile display name", value=f"{preset_name} — {preset['default_model']}")
    model_name = c2.text_input("Model ID", value=preset["default_model"])

    c3, c4 = st.columns(2)
    base_url = c3.text_input("API base URL", value=preset["base_url"], disabled=(preset["provider"] == "local"))
    api_key = c4.text_input("API key", type="password", placeholder="sk-... or leave blank for local/env")

    c5, c6 = st.columns(2)
    temperature = c5.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    max_tokens = c6.number_input("Max output tokens", min_value=128, max_value=4096, value=700, step=64)

    set_as_active = st.checkbox("Set as active model immediately", value=True)
    submitted = st.form_submit_button("Add AI model profile", type="primary", icon=":material/add:")

if submitted:
    if not display_name.strip() or not model_name.strip():
        st.warning("Please enter both a profile display name and model ID.")
    else:
        new_id = f"model-{uuid.uuid4().hex[:8]}"
        new_profile = ModelProfile(
            id=new_id,
            name=display_name.strip(),
            provider=preset["provider"],
            base_url=base_url.strip(),
            model_name=model_name.strip(),
            api_key=api_key.strip(),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )
        settings["profiles"].append(asdict(new_profile))
        if set_as_active:
            settings["active_model_id"] = new_id
        save_model_settings(settings)
        st.success(f"Added model profile **{new_profile.name}**.")
        st.rerun()
