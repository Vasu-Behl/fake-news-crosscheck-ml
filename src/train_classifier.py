# src/train_classifier.py

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib


def load_kaggle_fake_true(fake_path: str, true_path: str) -> pd.DataFrame:
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Kaggle Fake/True usually has "title" and "text"
    def build_text(df):
        title = df.get("title", "")
        text = df.get("text", "")
        title = title.fillna("")
        text = text.fillna("")
        return (title + " " + text).str.strip()

    fake_df["clean_text"] = build_text(fake_df)
    fake_df["label"] = "FAKE"

    true_df["clean_text"] = build_text(true_df)
    true_df["label"] = "REAL"

    df = pd.concat([fake_df[["clean_text", "label"]],
                    true_df[["clean_text", "label"]]],
                   ignore_index=True)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def train_and_save_model():
    base_dir = Path(__file__).resolve().parents[1]  # project root
    fake_path = base_dir / "Fake.csv"
    true_path = base_dir / "True.csv"
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)

    print(f"[INFO] Loading data from:\n  {fake_path}\n  {true_path}")
    df = load_kaggle_fake_true(str(fake_path), str(true_path))

    X = df["clean_text"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"[INFO] Training set size: {len(X_train)}")
    print(f"[INFO] Test set size: {len(X_test)}")

    # TF-IDF + Logistic Regression (balanced)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_df=0.9,
            ngram_range=(1, 2)
        )),
        ("clf", LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            n_jobs=-1
        )),
    ])

    print("[INFO] Training model...")
    pipeline.fit(X_train, y_train)

    print("[INFO] Evaluating model...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[RESULT] Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    model_path = models_dir / "fake_news_tfidf_logreg.joblib"
    joblib.dump(pipeline, model_path)
    print(f"[INFO] Model saved to: {model_path}")


if __name__ == "__main__":
    train_and_save_model()
