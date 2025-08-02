import os
from transformers import pipeline
import pdfplumber
import docx
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

def load_granite_pipeline():
    return pipeline(
        "text-generation",
        model="ibm-granite/granite-8b-instruct",
        token=hf_token
    )

summarizer = pipeline("summarization", model="facebook/bart-large-cnn", token=hf_token)
ner = pipeline("ner", model="dslim/bert-base-NER", token=hf_token)
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", token=hf_token)

def simplify_clause(text):
    return summarizer(text, max_length=60, min_length=20, do_sample=False)[0]['summary_text']

def extract_entities(text):
    return ner(text)

def extract_clauses(text):
    import re
    clauses = re.split(r'\n\d+\.\s|\nClause\s\d+:', text)
    return [clause.strip() for clause in clauses if clause.strip()]

def classify_document(text):
    labels = ["NDA", "Lease", "Employment Contract", "Service Agreement"]
    result = classifier(text, candidate_labels=labels)
    return result['labels'][0]
