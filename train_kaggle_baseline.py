import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

from src.preprocess import clean_text

# Paths (adjust if your files are elsewhere)
FAKE_PATH = "Fake.csv"
TRUE_PATH = "True.csv"
GDELT_REAL_PATH = "real_news_labeled.csv"

VECTORIZER_PATH = "models/tfidf_kaggle.pkl"   # same names as before
CLASSIFIER_PATH = "models/logreg_kaggle.pkl"  # so app keeps working


def _get_text_column(df):
    """Return the best text column from a dataframe."""
    for col in ["text", "title", "headline"]:
        if col in df.columns:
            return df[col]
    raise ValueError(f"No suitable text column found in columns: {df.columns}")


def load_and_merge_data():
    # Kaggle fake / true
    df_fake = pd.read_csv(FAKE_PATH)
    df_true_old = pd.read_csv(TRUE_PATH)

    # GDELT real (created earlier from gdelt_latest_headlines.csv)
    df_true_new = pd.read_csv(GDELT_REAL_PATH)

    fake_texts = _get_text_column(df_fake)
    true_old_texts = _get_text_column(df_true_old)
    true_new_texts = _get_text_column(df_true_new)

    df_fake_clean = pd.DataFrame({"text": fake_texts, "label": 0})
    df_true_old_clean = pd.DataFrame({"text": true_old_texts, "label": 1})
    df_true_new_clean = pd.DataFrame({"text": true_new_texts, "label": 1})

    df = pd.concat(
        [df_fake_clean, df_true_old_clean, df_true_new_clean],
        ignore_index=True,
    )

    # Drop empty + clean
    df.dropna(subset=["text"], inplace=True)
    df["text"] = df["text"].astype(str).apply(clean_text)

    # Optional: shuffle
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def train_modern_baseline():
    df = load_and_merge_data()
    print(f"Total samples after merging Kaggle + GDELT: {len(df)}")
    print(df["label"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    # TF-IDF over 1–2 grams is usually good here
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced",
    )

    clf.fit(X_train_tfidf, y_train)

    y_pred = clf.predict(X_test_tfidf)
    print("\n=== Evaluation on held-out set (mixed Kaggle+GDELT) ===")
    print(classification_report(y_test, y_pred, digits=4))

    # Save models
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(clf, CLASSIFIER_PATH)
    print(f"\nSaved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved classifier -> {CLASSIFIER_PATH}")


if __name__ == "__main__":
    train_modern_baseline()
