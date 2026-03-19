import streamlit as st
import requests, os

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Document Intelligence", layout="wide",
                   page_icon="🔍")

st.markdown("""
<style>
  .stApp { background: #0d1117; color: #e6edf3; }
  .main-title { font-size:2.2rem; font-weight:700; color:#58a6ff; margin-bottom:0.2rem; }
  .sub-title   { color:#8b949e; font-size:1rem; margin-bottom:2rem; }
</style>""", unsafe_allow_html=True)

st.markdown('<div class="main-title">RAG Document Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload documents · Ask questions · Get cited answers</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Upload Documents")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            with st.spinner(f"Ingesting {f.name}..."):
                resp = requests.post(f"{API}/upload/pdf",
                                     files={"file": (f.name, f.read(), "application/pdf")})
                if resp.status_code == 200:
                    d = resp.json()
                    st.success(f"{d['message']} ({d['chunks_created']} chunks)")
                else:
                    st.error(f"Failed: {resp.text}")

    st.subheader("Or paste text")
    text_in = st.text_area("Paste any text content here", height=150)
    src_in  = st.text_input("Source label", value="manual_input")
    if st.button("Ingest Text"):
        if text_in.strip():
            r = requests.post(f"{API}/upload/text",
                              data={"text": text_in, "source": src_in})
            st.success(r.json().get("message", "Done"))

with col2:
    st.subheader("Ask a Question")
    question = st.text_input("Your question", placeholder="What are the key findings in the document?")
    k_val = st.slider("Number of context chunks", 2, 10, 4)

    if st.button("Get Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching and generating answer..."):
                resp = requests.post(f"{API}/query",
                                     json={"question": question, "k": k_val})
                if resp.status_code == 200:
                    result = resp.json()
                    st.markdown("### Answer")
                    st.markdown(f"> {result['answer']}")
                    if result.get("sources"):
                        st.markdown("**Sources:**")
                        for src in result["sources"]:
                            st.markdown(f"- `{src}`")
                else:
                    st.error(f"Error: {resp.text}")

    st.markdown("---")
    health = requests.get(f"{API}/health")
    if health.status_code == 200:
        h = health.json()
        st.caption(f"API Status: OK | Docs Loaded: {h['docs_loaded']}")
