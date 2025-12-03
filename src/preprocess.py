import re
import spacy
import nltk
from nltk.corpus import stopwords

# Make sure NLTK stopwords are downloaded
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

# Load spaCy model once
nlp = spacy.load("en_core_web_sm")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    cleaned = " ".join(word for word in text.split() if word not in STOPWORDS)
    return cleaned


def extract_entities(text: str):
    if not isinstance(text, str) or text.strip() == "":
        return []

    doc = nlp(text)

    entities = []
    for ent in doc.ents:
        if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "EVENT"]:
            entities.append(ent.text)

    return entities


def preprocess_for_clustering(text):
    cleaned = clean_text(text)
    ents = extract_entities(text)

    if len(ents) == 0:
        ents = cleaned.split()

    return cleaned, ents
