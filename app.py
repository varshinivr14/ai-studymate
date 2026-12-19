import fitz                      # PyMuPDF
import streamlit as st

st.title("AI StudyMate")

uploaded = st.file_uploader("Upload a study PDF", type="pdf")

if uploaded is not None:
    pdf_bytes = uploaded.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    pages = []
    for i, page in enumerate(doc):
        pages.append({
            "file": uploaded.name,
            "page": i + 1,
            "text": page.get_text(),
        })

    st.success(f"Read {len(pages)} pages from {uploaded.name}")
    for p in pages:
        with st.expander(f"Page {p['page']}"):
            st.write(p["text"])