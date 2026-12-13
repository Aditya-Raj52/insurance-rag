import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Insurance Policy Q&A", layout="wide")

st.title("Insurance Policy Q&A Assistant")
st.caption("Powered by FastEmbed & Groq")

with st.sidebar:
    st.header("Document Upload")
    uploaded_file = st.file_uploader("Upload Policy PDF", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Ingest Document", use_container_width=True):
            with st.spinner("Embedding & indexing document..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                try:
                    res = requests.post(f"{API_URL}/ingest", files=files)
                    if res.status_code == 200:
                        data = res.json()
                        st.success(f"Ingested {data['chunks_ingested']} chunks from `{data['filename']}`!")
                    else:
                        st.error(f"Failed: {res.text}")
                except Exception as e:
                    st.error(f"Cannot reach backend: {e}")

    st.divider()
    top_k = st.slider("Retrieval Top-K Chunks", min_value=1, max_value=8, value=5)

question = st.text_input("Ask a question about your policy:", placeholder="e.g., What is the waiting period for pre-existing diseases?")

if st.button("Search Policy", type="primary") and question:
    with st.spinner("Analyzing policy clauses..."):
        try:
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": question, "top_k": top_k}
            )
            if response.status_code == 200:
                result = response.json()
                answer = result["answer"]
                sources = result["sources"]

                st.markdown("### Answer")
                st.write(answer)

                if sources:
                    st.markdown("---")
                    st.subheader("Retrieved Citations & Evidence")
                    for i, src in enumerate(sources):
                        with st.expander(f"Clause {i+1}: {src['source']} (Page {src['page']}) — Similarity: {src['similarity']:.3f}"):
                            st.write(src["text"])
            else:
                st.error(f"Server error: {response.text}")
        except Exception as e:
            st.error(f"Connection failed: {e}")