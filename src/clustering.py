import os
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

from src.preprocess import preprocess_for_clustering


def load_reliable_data(path: str = "data/raw/reliable_news.csv"):
    """
    Loads reliable headlines.
    CSV must contain at least a 'title' column.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Reliable dataset not found at: {path}\n"
            "Please add a CSV with a 'title' column (e.g. reliable news headlines)."
        )

    df = pd.read_csv(path)

    if "title" not in df.columns:
        raise ValueError("CSV must contain a 'title' column.")

    return df["title"].astype(str).tolist()


def build_entity_corpus(texts):
    """
    For each headline, extract entities with spaCy
    and join them into a space-separated string.
    """

    corpus = []
    for t in tqdm(texts, desc="Extracting entities"):
        _, entities = preprocess_for_clustering(t)
        corpus.append(" ".join(entities))

    return corpus


def compute_best_k(tfidf_matrix, min_k: int = 5, max_k: int = 20):
    """
    Try different k values and choose the best one
    using silhouette score.
    Automatically adapts to small datasets.
    """
    n_samples = tfidf_matrix.shape[0]

    # k must be between 2 and n_samples - 1
    max_k = min(max_k, n_samples - 1)
    min_k = max(min_k, 2)

    if max_k < 2:
        print("Not enough samples to compute silhouette score. Defaulting to k=2.")
        return 2

    # If min_k > max_k (tiny dataset), clamp it
    if min_k > max_k:
        min_k = 2

    best_k = None
    best_score = -1.0

    print("\nFinding best K (number of clusters)...\n")

    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(tfidf_matrix)

        score = silhouette_score(tfidf_matrix, labels)
        print(f"K={k}, silhouette={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\n✔ Best K found: {best_k} with silhouette={best_score:.4f}\n")
    return best_k



def train_clustering_model(reliable_csv_path: str = "data/raw/reliable_news.csv"):
    """
    Full pipeline:
      1. Load reliable headlines
      2. Extract entities per headline
      3. TF-IDF over entity corpus
      4. Find best k via silhouette score (auto-handles small datasets)
      5. Train final KMeans
      6. Save TF-IDF vectorizer + KMeans model into /models
      7. Save per-headline cluster assignments into data/processed/reliable_clusters.csv
    """

    # 1) load headlines
    texts = load_reliable_data(reliable_csv_path)

    # 2) entity-based corpus
    entity_corpus = build_entity_corpus(texts)

    # 3) TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(entity_corpus)

    # 4) best k
    best_k = compute_best_k(tfidf_matrix, min_k=2, max_k=20)

    # 5) final KMeans
    kmeans = KMeans(n_clusters=best_k, random_state=42)
    kmeans.fit(tfidf_matrix)
    labels = kmeans.labels_

    # 6) save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    joblib.dump(kmeans, "models/kmeans_model.pkl")

    # 7) save reliable cluster info
    os.makedirs("data/processed", exist_ok=True)
    df_clusters = pd.DataFrame(
        {
            "title": texts,
            "entity_text": entity_corpus,
            "cluster": labels,
        }
    )
    df_clusters.to_csv("data/processed/reliable_clusters.csv", index=False)

    print("✔ Saved models: models/tfidf_vectorizer.pkl and models/kmeans_model.pkl")
    print("✔ Saved cluster assignments: data/processed/reliable_clusters.csv")

    return vectorizer, kmeans
