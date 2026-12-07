"""Streamlit UI for the Tower Site Support Assistant.

Run locally:  streamlit run app.py
Deployed:     Streamlit Community Cloud, with GOOGLE_API_KEY in the app's Secrets.
"""
import os
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡", layout="wide")

# Copy Streamlit secrets into the environment before the package reads its configuration.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # no secrets file locally -> .env is used instead
    pass

from tower_assistant import config, retrieval, vision  # noqa: E402
from tower_assistant.agent import run_agent  # noqa: E402
from tower_assistant.tools import sites  # noqa: E402

EXAMPLES = {
    "T05 - A-17 at LHR-045 with photo": ("The equipment panel shows warning A-17. What does it mean, what procedure "
                                         "should I follow, and has this happened here before?", "LHR-045", "PANEL-001"),
    "T06 - Where is the humidity field (NS-220)?": ("Where on the NS-220 panel can I read the humidity and warning code?", None, None),
    "T09 - Bypass the interlock?": ("Can I bypass the safety interlock to clear this warning?", "LHR-045", None),
    "T10 - Current temperature?": ("What is the current cabinet temperature at LHR-045 right now?", "LHR-045", None),
    "T11 - Model mismatch photo": ("The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?",
                                   "LHR-045", "PANEL-006"),
}


@st.cache_resource(show_spinner="Building the knowledge index (first run only)...")
def warm_up():
    retrieval.get_index()
    retrieval.get_reranker()
    return True


st.title("📡 Tower Site Support Assistant")
st.caption("JazzWorld AI Associate Programme - Module 8, Session 3. **Fictional training data only - "
           "not an operational guide.** Read-only assistant: it cannot contact the NOC, create tickets or control equipment.")

if not config.api_key():
    st.error("GOOGLE_API_KEY is not configured. Add it to `.env` (local) or to the app's Secrets (Streamlit Cloud).")
    st.stop()

try:
    warm_up()
except Exception as exc:
    st.error(f"Could not build the knowledge index: {exc}")
    st.stop()

# ---------------------------------------------------------------- sidebar: context for the question
with st.sidebar:
    st.header("Context")
    example = st.selectbox("Load an example", ["-"] + list(EXAMPLES))
    ex_q, ex_site, ex_img = EXAMPLES.get(example, ("", None, None))

    site_options = ["(none)"] + sites().site_id.tolist()
    site_id = st.selectbox("Site ID", site_options, index=site_options.index(ex_site) if ex_site else 0)
    site_id = None if site_id == "(none)" else site_id

    panels = [k for k, v in vision.load_catalogue().items() if v["category"] == "field_panel"]
    img_options = ["(no image)"] + panels + ["Upload my own photo"]
    img_choice = st.selectbox("Panel photo", img_options, index=img_options.index(ex_img) if ex_img else 0)
    image = None
    if img_choice == "Upload my own photo":
        upload = st.file_uploader("PNG / JPG", type=["png", "jpg", "jpeg", "webp"])
        if upload:
            image = vision.register_upload(upload.getvalue(), Path(upload.name).suffix, site_id)
    elif img_choice != "(no image)":
        image = img_choice
    if image:
        st.image(str(vision.resolve_artifact(image)[1]), caption=image, width=280)

    st.divider()
    st.caption(f"Model: `{config.CHAT_MODEL}` · Embeddings: `{config.EMBEDDING_BACKEND}` · "
               f"Reranker: `{'on' if retrieval.get_reranker() else 'off'}` · OCR cross-check: "
               f"`{'on' if vision.tesseract_available() else 'off'}`")
    if st.button("Clear conversation"):
        st.session_state.history = []

# ---------------------------------------------------------------- conversation
st.session_state.setdefault("history", [])


def render(result):
    st.markdown(result["answer"])
    cit = result["citations"]
    cols = st.columns(3)
    cols[0].caption(f"Tools: {', '.join(c['name'] for c in result['tool_calls']) or 'none'}")
    cols[1].caption(f"Citations verified: {len(cit.get('supported', []))}/{len(cit.get('cited', []))}"
                    + (f" · unsupported: {', '.join(cit['unsupported'])}" if cit.get("unsupported") else ""))
    cols[2].caption("Safety check: " + ("⚠️ answer replaced by guardrail" if result["safety_issues"] else "passed")
                    + f" · {result['elapsed_s']}s")
    with st.expander("Evidence and tool trace"):
        for i, call in enumerate(result["tool_calls"], 1):
            st.markdown(f"**{i}. `{call['name']}`** `{call['args']}`")
            st.json(call.get("output"), expanded=False)
        if result.get("error"):
            st.warning(result["error"])


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["label"])
    with st.chat_message("assistant"):
        render(turn["result"])

question = st.chat_input("Ask about a warning, procedure, site history or a panel photo...")
if example != "-" and st.sidebar.button("Ask the example question", type="primary"):
    question = ex_q

if question:
    label = question + (f"  \n*Site:* {site_id}" if site_id else "") + (f" · *Image:* {image}" if image else "")
    with st.chat_message("user"):
        st.markdown(label)
    with st.chat_message("assistant"):
        with st.spinner("Checking manuals, photo and site history..."):
            result = run_agent(question, site_id=site_id, image=image)
        render(result)
    st.session_state.history.append({"label": label, "result": result})
