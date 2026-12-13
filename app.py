
import streamlit as st
import pymupdf
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.caption("Ask questions and get answers grounded in your PDF documents.")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    return text.strip()

def extract_pdf_text(uploaded_file):
    pages = []
    doc = pymupdf.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    for page_number, page in enumerate(doc):
        text = clean_text(page.get_text("text"))
        if text:
            pages.append({
                "page": page_number + 1,
                "text": text,
                "document": uploaded_file.name
            })

    doc.close()
    return pages

def create_chunks(pages, chunk_size=250, overlap=50):
    chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            if len(chunk_text.strip()) > 50:
                chunks.append({
                    "page": page["page"],
                    "document": page["document"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks

def build_context(results):
    context = ""

    for result in results:
        context += (
            f"\nDocument: {result['document']}"
            f"\nPage: {result['page']}"
            f"\nText: {result['text']}\n"
        )

    return context

def search_documents(query, chunks, embeddings, model, top_k=5):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "document": chunks[idx]["document"],
            "page": chunks[idx]["page"],
            "score": round(float(scores[idx]), 4),
            "text": chunks[idx]["text"]
        })

    return results

def ask_gemini(query, context):
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    prompt = f"""
You are DocuMind AI, a PDF question-answering assistant.

Answer using ONLY the supplied document context.

Rules:
1. Do not invent information.
2. If the answer is unavailable, say:
   "The uploaded documents do not provide enough information."
3. Explain technical concepts in simple language.
4. Preserve important formulas and terminology.
5. Cite document names and page numbers.

DOCUMENT CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        store=False
    )

    return interaction.output_text

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button("Process Documents", type="primary"):
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Extracting and processing PDFs..."):
            all_pages = []

            for pdf in uploaded_files:
                all_pages.extend(extract_pdf_text(pdf))

            if not all_pages:
                st.error(
                    "No readable text found. Scanned PDF OCR "
                    "support will be added later."
                )
                st.stop()

            chunks = create_chunks(all_pages)

            model = load_embedding_model()

            chunk_texts = [
                chunk["text"] for chunk in chunks
            ]

            embeddings = model.encode(
                chunk_texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True
            )

            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings

        st.sidebar.success(
            f"Processed {len(uploaded_files)} PDF(s)."
        )

        st.sidebar.write(f"Pages extracted: {len(all_pages)}")
        st.sidebar.write(f"Chunks created: {len(chunks)}")

if st.session_state.chunks:
    st.success(
        f"DocuMind is ready with "
        f"{len(st.session_state.chunks)} text chunks."
    )

    st.divider()
    st.subheader("💬 Ask your documents")

    question = st.text_input(
        "Enter your question",
        placeholder="What is Pascal's law?"
    )

    if st.button("Ask DocuMind"):
        if question.strip():
            with st.spinner("Searching documents and generating answer..."):
                model = load_embedding_model()

                results = search_documents(
                    question,
                    st.session_state.chunks,
                    st.session_state.embeddings,
                    model,
                    top_k=5
                )

                context = build_context(results)
                answer = ask_gemini(question, context)

            st.markdown("### Answer")
            st.write(answer)

            st.markdown("### Retrieved sources")

            for result in results:
                with st.expander(
                    f"{result['document']} | "
                    f"Page {result['page']} | "
                    f"Score {result['score']}"
                ):
                    st.write(result["text"])
        else:
            st.warning("Please enter a question.")

else:
    st.info(
        "Upload one or more PDFs using the sidebar, "
        "then click Process Documents."
    )
