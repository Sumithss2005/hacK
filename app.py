import streamlit as st
from transformers import pipeline
from dotenv import load_dotenv
import os
import docx
import PyPDF2

from backend import (
    load_granite_pipeline, extract_entities, extract_clauses, simplify_clause, classify_document
)

# Load HuggingFace API key
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Load models

@st.cache_resource
def load_pipelines():
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", token=hf_token)
    ner = pipeline("ner", grouped_entities=True, model="dslim/bert-base-NER", token=hf_token)
    
    # Use lighter model
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", token=hf_token)
    
    return summarizer, ner, classifier

summarizer, ner, classifier = load_pipelines()
granite = load_granite_pipeline()

st.set_page_config(page_title="ClauseWise", layout="wide")
st.title("📜 ClauseWise – Legal Document Analyzer")

uploaded_file = st.file_uploader("Upload Legal Document (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])

def extract_text(file):
    if file.type == "application/pdf":
        reader = PyPDF2.PdfReader(file)
        return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = docx.Document(file)
        return "\n".join([para.text for para in doc.paragraphs])
    elif file.type == "text/plain":
        return file.read().decode("utf-8")
    else:
        return ""

if uploaded_file:
    text = extract_text(uploaded_file)
    st.subheader("📄 Extracted Document Text")
    st.text_area("Text Preview", text, height=300)

    st.markdown("---")
    st.subheader("📘 1. Clause Simplification")
    if st.button("Simplify Clauses"):
        simplified = simplify_clause(text[:1024])
        st.success("✅ Simplified Text:")
        st.write(simplified)

    st.markdown("---")
    st.subheader("🕵️‍♂️ 2. Named Entity Recognition")
    if st.button("Extract Entities"):
        entities = extract_entities(text[:512])
        for ent in entities:
            st.write(f"**{ent['entity_group']}** → {ent['word']}")

    st.markdown("---")
    st.subheader("📌 3. Clause Extraction")
    if st.button("Extract Clauses"):
        clauses = extract_clauses(text)
        for i, clause in enumerate(clauses[:15], start=1):
            st.markdown(f"**Clause {i}:** {clause}")

    st.markdown("---")
    st.subheader("📂 4. Document Type Classification")
    if st.button("Classify Document"):
        label = classify_document(text[:512])
        st.success(f"**Predicted Type**: {label} ✅")

    st.markdown("---")
    st.subheader("🤖 5. Ask Anything (Granite AI)")
    user_prompt = st.text_input("Ask a question about this document:")
    if st.button("Generate Answer"):
        input_text = f"{user_prompt}\n\nDocument:\n{text[:1024]}"
        result = granite(input_text, max_new_tokens=200)[0]["generated_text"]
        st.success("🧠 Granite Model Response:")
        st.write(result)
else:
    st.info("📤 Upload a document to get started.")
