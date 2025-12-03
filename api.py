# api.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import joblib
import numpy as np

# <-- this is your FastText + NewsAPI helper module
from src.realtime_news import search_realtime_news


# ---------- Config ----------

MODEL_NAME = "TF-IDF + Logistic Regression (balanced)"
THRESHOLD_CERTAIN = 0.60  # below this => UNCERTAIN


# ---------- Load model ----------

base_dir = Path(__file__).resolve().parent
model_path = base_dir / "models" / "fake_news_tfidf_logreg.joblib"

if not model_path.exists():
    raise RuntimeError(
        f"Model file not found at {model_path}. Run training first."
    )

model = joblib.load(model_path)
classes = list(model.classes_)  # ["FAKE", "REAL"]


# ---------- FastAPI setup ----------

app = FastAPI(title="Fake News Detector API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # OK for dev, tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Pydantic models ----------

class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    prediction: str
    confidence: float          # 0–1
    fake_probability: float    # 0–1
    real_probability: float    # 0–1
    raw_label: str
    model: str


class RealtimeRequest(BaseModel):
    text: str
    top_k: int = 5


@app.get("/")
def root():
    return {"status": "ok", "model": MODEL_NAME}


# ---------- Prediction endpoints ----------

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = (req.text or "").strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    

    # For very short inputs the TF-IDF model is basically guessing
    if len(text.split()) < 6:
        return PredictResponse(
            prediction="UNCERTAIN",
            confidence=0.0,
            fake_probability=0.0,
            real_probability=0.0,
            raw_label="UNCERTAIN",
            model=MODEL_NAME,
        )

    # Predict with model
    proba = model.predict_proba([text])[0]
    proba = np.asarray(proba, dtype=float)
    max_idx = int(np.argmax(proba))
    raw_label = classes[max_idx]
    max_conf = float(proba[max_idx])

    # Apply threshold
    final_label = raw_label if max_conf >= THRESHOLD_CERTAIN else "UNCERTAIN"

    fake_p = float(proba[classes.index("FAKE")]) if "FAKE" in classes else 0.0
    real_p = float(proba[classes.index("REAL")]) if "REAL" in classes else 0.0

    return PredictResponse(
        prediction=final_label,
        confidence=round(max_conf, 4),      # 0–1
        fake_probability=round(fake_p, 4),
        real_probability=round(real_p, 4),
        raw_label=raw_label,
        model=MODEL_NAME,
    )


@app.post("/predict_baseline", response_model=PredictResponse)
def predict_baseline(req: PredictRequest):
    # Your React UI calls this; reuse /predict logic
    return predict(req)


# ---------- Realtime News (NewsAPI + FastText) ----------

@app.post("/realtime_news")
def realtime_news_endpoint(req: RealtimeRequest):
    """
    Uses src.realtime_news.search_realtime_news to:
    - call NewsAPI with a smart query
    - embed titles with FastText
    - compute cosine similarity with the input headline
    Returns:
      { "max_similarity": float, "articles": [ {title, source, url, published_at, similarity}, ... ] }
    """
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    

    try:
        articles, max_sim = search_realtime_news(text, page_size=req.top_k)
    except Exception as e:
        # If something goes wrong (bad key, no FastText, etc.), surface nice error
        raise HTTPException(
            status_code=500,
            detail=f"Realtime news error: {str(e)}",
        )

    return {
        "max_similarity": float(max_sim),
        "articles": articles,
    }
