import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup

from rag_utils import build_vectorstore, answer_question

# ---------- Helper ----------
def load_url_as_document(url: str):
    r = requests.get(url, timeout=10)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())

    return Document(
        page_content=text,
        metadata={"source": url}
    )

# ---------- Streamlit ----------
st.set_page_config(page_title="RAG App", layout="wide")
st.title("📄 Retrieval-Augmented Generation App")

if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = None

# ---------- Upload PDFs ----------
uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------- URLs ----------
st.subheader("🌐 Add Website URLs")
url_input = st.text_area(
    "Enter URLs (one per line)",
    placeholder="https://example.com/article"
)

documents = []

# PDFs
if uploaded_files:
    for file in uploaded_files:
        reader = PdfReader(file)
        text = ""

        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()

        documents.append(
            Document(
                page_content=text,
                metadata={"source": file.name}
            )
        )

# URLs
if url_input:
    urls = [u.strip() for u in url_input.split("\n") if u.strip()]
    for url in urls:
        try:
            documents.append(load_url_as_document(url))
        except Exception as e:
            st.warning(f"Failed to load {url}: {e}")

# ---------- Build Vector Store ----------
if documents and st.button("Process Documents"):
    with st.spinner("Building vector database..."):
        index, chunks = build_vectorstore(documents)
        st.session_state.index = index
        st.session_state.chunks = chunks
    st.success("Knowledge base ready!")

st.divider()

# ---------- Ask Question ----------
question = st.text_input("Ask a question")

if question:
    if st.session_state.index is None:
        st.error("Please process documents first.")
    else:
        with st.spinner("Generating answer..."):
            answer, citations = answer_question(
                question,
                st.session_state.index,
                st.session_state.chunks
            )

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources")
        for c in citations:
            st.markdown(f"**Source:** {c['source']}")
            st.caption(c["snippet"])
