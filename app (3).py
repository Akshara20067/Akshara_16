import streamlit as st # type: ignore
from backend import read_document, simplify_text, extract_entities, extract_clauses, classify_document

st.set_page_config(page_title="ClauseWise Legal Analyzer", layout="wide")

st.title("⚖ ClauseWise: Legal Document Analyzer")
st.markdown("AI-powered tool to simplify, extract, and analyze legal documents using HuggingFace & IBM Watson")

uploaded_file = st.file_uploader("📂 Upload Legal Document", type=["pdf", "docx", "txt"])

if uploaded_file:
    text = read_document(uploaded_file)
    st.subheader("📄 Original Document")
    st.text_area("Full Text", text, height=200)

    # Clause Extraction
    st.subheader("📑 Extracted Clauses")
    clauses = extract_clauses(text)
    st.write(clauses[:10])  # show first 10 for preview

    # Simplification
    st.subheader("📝 Clause Simplification")
    if st.button("Simplify First Clause"):
        if clauses:
            simplified = simplify_text(clauses[0])
            st.success(simplified)

    # NER
    st.subheader("🔍 Named Entity Recognition (NER)")
    entities = extract_entities(text[:1000])  # limit to first 1000 chars
    for ent in entities:
        st.write(f"- *{ent['entity_group']}* → {ent['word']}")

    # Classification
    st.subheader("📂 Document Classification")
    classification = classify_document(text[:1000])
    st.json(classification)