import joblib
import numpy as np

from gensim.models.fasttext import FastText  # ok even if not used directly

from src.preprocess import clean_text  # may be used inside feature_extraction
from src.feature_extraction import (
    extract_crosscheck_features,
    load_reliable_clusters,
    load_cluster_models,
    load_fasttext_model,
)

# ------------------- Load all models -------------------

VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
KMEANS_PATH = "models/kmeans_model.pkl"
FASTTEXT_PATH = "models/fasttext.model"
RF_PATH = "models/rf_crosscheck.pkl"

# clustering models (TF-IDF + KMeans)
vectorizer, kmeans = load_cluster_models()

# FastText model
fasttext_model = load_fasttext_model(FASTTEXT_PATH)

# RandomForest classifier
rf_model = joblib.load(RF_PATH)

# Reliable cluster dataframe
reliable_df = load_reliable_clusters()


# ------------------- Build feature vector -------------------

def build_feature_vector(text: str):
    """
    Build the same cross-checking feature vector that was used in training.
    """
    feats = extract_crosscheck_features(
        text=text,
        fasttext_model=fasttext_model,
        reliable_df=reliable_df,
        vectorizer=vectorizer,
        kmeans=kmeans,
        top_n=10,
    )

    feats = np.array(feats).reshape(1, -1)
    return feats


# ------------------- Prediction function -------------------

def predict_fake_or_real(text: str):
    """
    Predict whether a headline is FAKE, REAL or UNCERTAIN.
    Returns a dict with prediction and confidence.
    """
    feats = build_feature_vector(text)

    proba = rf_model.predict_proba(feats)[0]
    label_bin = rf_model.predict(feats)[0]   # 1 = FAKE, 0 = REAL
    confidence = float(np.max(proba))

    if confidence < 0.6:
        label = "UNCERTAIN"
    else:
        label = "FAKE" if label_bin == 1 else "REAL"

    return {
        "prediction": label,
        "confidence": round(confidence, 4),
    }


# ------------------- Simple CLI -------------------

if __name__ == "__main__":
    while True:
        text = input("\nEnter headline: ")
        if not text.strip():
            break
        result = predict_fake_or_real(text)
        print(result)
