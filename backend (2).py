import pdfplumber # type: ignore
import docx # type: ignore
from transformers import pipeline # pyright: ignore[reportMissingImports]

# --- Load HuggingFace Pipelines ---
simplifier = pipeline("summarization", model="facebook/bart-large-cnn")
ner = pipeline("ner", grouped_entities=True, model="dslim/bert-base-NER")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# --- Document Reader ---
def read_document(file):
    text = ""
    if file.name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() + "\n"
    elif file.name.endswith(".docx"):
        doc = docx.Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        text = file.read().decode("utf-8")
    return text.strip()

# --- Clause Simplification ---
def simplify_text(text, max_len=100):
    return simplifier(text, max_length=max_len, min_length=30, do_sample=False)[0]['summary_text']

# --- Named Entity Recognition ---
def extract_entities(text):
    return ner(text)

# --- Clause Extraction (split by sentences/lines) ---
def extract_clauses(text):
    return [clause.strip() for clause in text.split(".") if clause.strip()]

# --- Document Classification ---
def classify_document(text):
    labels = ["NDA", "Lease Agreement", "Employment Contract", "Service Agreement", "Legal Notice"]
    result = classifier(text, candidate_labels=labels)
    return result