# rag_utils.py

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -------- Models (loaded once) --------
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=300
)

# -------- Text Splitter --------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80
)

# -------- Build Vector Store --------
def build_vectorstore(documents):
    chunks = text_splitter.split_documents(documents)

    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_model.encode(texts).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index, chunks


# -------- Retrieve --------
def retrieve(query, index, chunks, k=2):
    query_vec = embedding_model.encode([query]).astype("float32")
    _, indices = index.search(query_vec, k)
    return [chunks[i] for i in indices[0]]


# -------- Answer --------
def answer_question(question, index, chunks):
    docs = retrieve(question, index, chunks)

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
You are a financial analyst.

Answer the question using ONLY the context below.
If the answer is not present, say "Not found in documents".

Context:
{context}

Question:
{question}
"""

    answer = llm(prompt)[0]["generated_text"]

    citations = [
        {
            "source": d.metadata.get("source", "unknown"),
            "snippet": d.page_content[:300] + "..."
        }
        for d in docs
    ]

    return answer, citations
