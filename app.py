import os
import requests
import streamlit as st

# -------- Config --------
DEFAULT_ORCH_URL = os.getenv("ORCH_URL", "http://127.0.0.1:8002")

st.set_page_config(page_title="Task Enricher Demo", layout="wide")

st.sidebar.title("Settings")
orch_url = st.sidebar.text_input("Orchestrator URL", DEFAULT_ORCH_URL, help="FastAPI orchestrator base URL (port 8002)")
k = st.sidebar.slider("Top-K similar", 1, 10, 5)
suggestions = st.sidebar.slider("Next actions", 1, 6, 5)

st.title("🧠 Redmine Task Enricher (Demo)")

# Prefill sample inputs for demo speed
col1, col2 = st.columns(2)
with col1:
    subject = st.text_input("Subject", value="Checkout Email for Adwords")
with col2:
    description = st.text_area("Description", height=120, value="Need to add template and ensure routing for Adwords Sales.")

btn_cols = st.columns([1,1,1,5])
get_similar = btn_cols[0].button("🔎 Find Similar")
do_enrich   = btn_cols[1].button("✨ Enrich")
do_export   = btn_cols[2].button("💾 Enrich & Export")

# Session storage
if "similar" not in st.session_state:
    st.session_state.similar = []
if "markdown" not in st.session_state:
    st.session_state.markdown = ""

def call_post(path: str, payload: dict, timeout=60):
    url = f"{orch_url.rstrip('/')}/{path.lstrip('/')}"
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        if r.status_code >= 400:
            st.error(f"{path} failed [{r.status_code}]: {r.text[:500]}")
            return None
        return r.json()
    except requests.RequestException as e:
        st.error(f"Request error calling {url}: {e}")
        return None

# ----- Actions -----
payload = {
    "subject": subject.strip(),
    "description": description.strip(),
    "k": k,
    # Optional: project/status fields can be wired via sidebar if you need
}

if get_similar:
    with st.spinner("Searching similar tasks..."):
        data = call_post("/similar", payload)
    if data:
        st.session_state.similar = data.get("results", [])
        st.toast("Similar tasks loaded.", icon="✅")

if do_enrich:
    with st.spinner("Calling LLM to enrich..."):
        data = call_post("/enrich", {**payload, "suggestions": suggestions})
    if data:
        st.session_state.markdown = data.get("markdown", "")
        if not st.session_state.markdown:
            st.warning("No markdown returned. Check model/quota.")
        else:
            st.toast("Enrichment complete.", icon="✨")

if do_export:
    with st.spinner("Enriching and exporting..."):
        data = call_post("/enrich_and_export", {**payload, "suggestions": suggestions})
    if data and data.get("saved"):
        path = data.get("file")
        st.session_state.markdown = data.get("markdown", st.session_state.markdown)
        st.success(f"Saved: {path}")

# ----- Layout -----
left, right = st.columns([1,1])

with left:
    st.subheader("Top Similar Tasks")
    results = st.session_state.similar or []
    if not results:
        st.caption("Run **Find Similar** to see matches.")
    else:
        for r in results:
            with st.expander(f"[{r.get('id')}] {r.get('subject') or ''}"):
                meta_cols = st.columns(3)
                meta_cols[0].write(f"**Status:** {r.get('status')}")
                meta_cols[1].write(f"**Priority:** {r.get('priority')}")
                meta_cols[2].write(f"**Assignee:** {r.get('assignee')}")
                st.caption(f"**Project:** {r.get('project')}")
                if r.get("tags"):
                    st.caption(f"**Tags:** {r.get('tags')}")
                st.write((r.get("preview") or "").strip())

with right:
    st.subheader("Enriched Output (Markdown)")
    md = st.session_state.markdown
    if not md:
        st.caption("Click **Enrich** to generate.")
    else:
        st.markdown(md)

        # Offer download
        st.download_button(
            "⬇️ Download Markdown",
            data=md.encode("utf-8"),
            file_name="enriched_task.md",
            mime="text/markdown",
            use_container_width=True
        )

st.divider()
st.caption("Tip: if /enrich fails with 501 or 429, set GEMINI_API_KEY in .env and prefer gemini-1.5-flash for demos.")
