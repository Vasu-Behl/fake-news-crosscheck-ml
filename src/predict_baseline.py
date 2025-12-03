# src/predict_baseline.py
"""
Baseline batch prediction script.

Usage (from project root):

    python -m src.predict_baseline data.csv

By default it will:
- look for a text column in this order:
    "clean_text", "text", "content", "headline", "title"
- load models/fake_news_tfidf_logreg.joblib
- write predictions to data_predicted.csv (same folder as input)
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import joblib

MODEL_NAME = "TF-IDF + Logistic Regression (balanced)"
THRESHOLD_CERTAIN = 0.60  # same as api.py


def load_model():
    base_dir = Path(__file__).resolve().parents[1]
    model_path = base_dir / "models" / "fake_news_tfidf_logreg.joblib"
    if not model_path.exists():
        raise RuntimeError(
            f"Model file not found at {model_path}. "
            f"Run `python -m src.train_classifier` first."
        )
    model = joblib.load(model_path)
    classes = list(model.classes_)  # e.g. ["FAKE", "REAL"]
    return model, classes


def find_text_column(df: pd.DataFrame) -> str:
    # most common possibilities
    candidates = ["clean_text", "text", "content", "headline", "title"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not find any text column in {df.columns.tolist()}.\n"
        f"Expected one of: {candidates}"
    )


def classify_batch(model, classes, texts):
    proba = model.predict_proba(texts)
    proba = np.asarray(proba, dtype=float)

    max_idx = np.argmax(proba, axis=1)
    raw_labels = [classes[i] for i in max_idx]
    max_conf = proba[np.arange(len(max_idx)), max_idx]

    # map to final label with UNCERTAIN band
    final_labels = []
    for lbl, conf in zip(raw_labels, max_conf):
        if conf < THRESHOLD_CERTAIN:
            final_labels.append("UNCERTAIN")
        else:
            final_labels.append(lbl)

    # per-class probabilities
    def get_prob_for(label: str) -> np.ndarray:
        if label in classes:
            idx = classes.index(label)
            return proba[:, idx]
        return np.zeros(len(texts))

    fake_p = get_prob_for("FAKE")
    real_p = get_prob_for("REAL")

    return final_labels, raw_labels, max_conf, fake_p, real_p


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict_baseline <input_csv>")
        sys.exit(1)

    input_path = Path(sys.argv[1]).resolve()
    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    print(f"[INFO] Loading model...")
    model, classes = load_model()

    print(f"[INFO] Reading data from: {input_path}")
    df = pd.read_csv(input_path)

    text_col = find_text_column(df)
    print(f"[INFO] Using column '{text_col}' as input text")

    texts = df[text_col].astype(str).fillna("").tolist()

    print(f"[INFO] Running predictions on {len(texts)} rows...")
    final_labels, raw_labels, max_conf, fake_p, real_p = classify_batch(
        model, classes, texts
    )

    out_df = df.copy()
    out_df["prediction"] = final_labels
    out_df["raw_label"] = raw_labels
    out_df["confidence"] = (max_conf * 100).round(2)
    out_df["fake_probability"] = (fake_p * 100).round(2)
    out_df["real_probability"] = (real_p * 100).round(2)
    out_df["model"] = MODEL_NAME

    output_path = input_path.with_name(input_path.stem + "_predicted.csv")
    out_df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[INFO] Saved predictions to: {output_path}")
    print("[DONE]")


if __name__ == "__main__":
    main()
