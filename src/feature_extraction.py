import os
import numpy as np
import pandas as pd

from gensim.models.fasttext import FastText
from nltk.sentiment import SentimentIntensityAnalyzer
from src.preprocess import clean_text  # already importing preprocess_for_clustering, add this too
import nltk

from sklearn.metrics.pairwise import cosine_similarity
import joblib

from src.preprocess import clean_text, preprocess_for_clustering

# Make sure VADER is available
nltk.download("vader_lexicon", quiet=True)
_sia = SentimentIntensityAnalyzer()

# Try to import text2emotion for emotion features
try:
    import text2emotion as te
    _HAS_TEXT2EMOTION = True
except ImportError:
    _HAS_TEXT2EMOTION = False
    print(
        "[INFO] text2emotion not installed. "
        "Run `pip install text2emotion` to enable emotion features."
    )


# ---------- FastText helpers ----------

def train_fasttext_model(texts, model_path="models/fasttext.model"):
    """
    Train a simple FastText model on given texts.
    Each text is tokenized by simple split of cleaned text.
    """

    tokenized = [clean_text(t).split() for t in texts]
    model = FastText(
        sentences=tokenized,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        sg=1,
        epochs=10,
    )
    os.makedirs("models", exist_ok=True)
    model.save(model_path)
    print(f"✔ FastText model saved to {model_path}")
    return model


def load_fasttext_model(model_path="models/fasttext.model"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"FastText model not found at {model_path}. "
            "Train it first using train_fasttext_model()."
        )
    return FastText.load(model_path)


def sentence_vector(text, model):
    tokens = clean_text(text).split()
    if not tokens:
        return np.zeros(model.vector_size, dtype=np.float32)

    vectors = []
    for tok in tokens:
        if tok in model.wv:
            vectors.append(model.wv[tok])
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)


# ---------- Sentiment & emotion helpers ----------

def sentiment_score(text: str) -> float:
    """
    Returns compound VADER sentiment score in [-1, 1].
    """
    scores = _sia.polarity_scores(text)
    return scores["compound"]


def emotion_vector(text: str):
    """
    Returns a vector of 5 emotions from text2emotion:
    [Happy, Angry, Surprise, Sad, Fear]
    If text2emotion or emoji is incompatible, returns zeros.
    """
    if not _HAS_TEXT2EMOTION:
        return np.zeros(5, dtype=np.float32)

    try:
        emo = te.get_emotion(text)
    except Exception:
        # Any error from emoji/text2emotion -> just return zeros
        return np.zeros(5, dtype=np.float32)

    keys = ["Happy", "Angry", "Surprise", "Sad", "Fear"]
    return np.array([emo.get(k, 0.0) for k in keys], dtype=np.float32)



# ---------- Cross-checking feature extraction ----------

def load_reliable_clusters(path="data/processed/reliable_clusters.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Reliable clusters file not found at {path}. "
            "Make sure you ran train_clustering_model()."
        )
    return pd.read_csv(path)


def load_cluster_models():
    """
    Load TF-IDF vectorizer and KMeans model for cluster selection.
    """
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    kmeans = joblib.load("models/kmeans_model.pkl")
    return vectorizer, kmeans


def get_cluster_for_text(text, vectorizer, kmeans):
    """
    Given a new text, find its cluster.
    To keep it fast, we use cleaned text tokens instead of full spaCy NER.
    """
    cleaned = clean_text(text)
    entity_str = cleaned  # using keywords instead of spaCy entities
    X = vectorizer.transform([entity_str])
    cluster_id = kmeans.predict(X)[0]
    return cluster_id



def extract_crosscheck_features(
    text: str,
    fasttext_model,
    reliable_df: pd.DataFrame,
    vectorizer,
    kmeans,
    top_n: int = 10,
):
    """
    Compute cross-checking features for a single text:
      - Semantic similarity stats with reliable headlines in same cluster
      - Sentiment difference with cluster headlines
      - Emotion difference with cluster headlines
    Returns a 1D numpy feature vector.
    """

    # 1) find cluster of this text
    cluster_id = get_cluster_for_text(text, vectorizer, kmeans)
    cluster_df = reliable_df[reliable_df["cluster"] == cluster_id]

    # if cluster is empty for some reason, fallback to all reliable
    if cluster_df.empty:
        cluster_df = reliable_df

    # limit top_n for speed
    cluster_df = cluster_df.head(top_n)

    # 2) semantic similarity
    target_vec = sentence_vector(text, fasttext_model).reshape(1, -1)

    reliable_vecs = []
    for t in cluster_df["title"].tolist():
        v = sentence_vector(t, fasttext_model)
        reliable_vecs.append(v)

    reliable_vecs = np.vstack(reliable_vecs)
    sims = cosine_similarity(target_vec, reliable_vecs)[0]

    sim_mean = float(np.mean(sims))
    sim_max = float(np.max(sims))
    sim_min = float(np.min(sims))

    # 3) sentiment
    target_sent = sentiment_score(text)
    cluster_sents = [sentiment_score(t) for t in cluster_df["title"].tolist()]
    sent_mean = float(np.mean(cluster_sents))
    sent_diff = target_sent - sent_mean

    # 4) emotions
    target_emo = emotion_vector(text)
    cluster_emos = []
    for t in cluster_df["title"].tolist():
        cluster_emos.append(emotion_vector(t))
    if cluster_emos:
        cluster_emos_mean = np.mean(cluster_emos, axis=0)
    else:
        cluster_emos_mean = np.zeros_like(target_emo)

    emo_diff = target_emo - cluster_emos_mean  # 5 values

    # Final feature vector:
    # [sim_mean, sim_max, sim_min, target_sent, sent_mean, sent_diff, emo_diff(5)]
    features = np.concatenate(
        [
            np.array([sim_mean, sim_max, sim_min, target_sent, sent_mean, sent_diff]),
            emo_diff,
        ]
    )

    return features
