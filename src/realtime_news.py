import os
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_extraction import load_fasttext_model, sentence_vector

# Put your own NewsAPI key here
NEWSAPI_KEY = "7ac1017292f74b83b140df6c21ea3737"

# Load FastText model once
_fasttext_model = load_fasttext_model("models/fasttext.model")


import re

def _build_query_from_headline(headline: str) -> str:
    """
    Build a compact search query from the headline:
    - keep capitalized words (names, countries, orgs)
    - keep numbers (years, amounts)
    - fallback to top non-stopwords if needed
    """
    # Basic tokenization
    tokens = re.findall(r"\w+", headline)

    # 1) proper nouns & numbers (e.g., Trump, NASA, 2024)
    keywords = [
        t for t in tokens
        if (t[0].isupper() and len(t) > 2) or t.isdigit()
    ]

    # 2) fallback: if nothing useful, just use first 6 words
    if not keywords:
        keywords = tokens[:6]

    # Join with spaces so NewsAPI can match broadly
    return " ".join(keywords)


def fetch_news_from_newsapi(query: str, page_size: int = 5):
    """
    Calls NewsAPI /v2/everything with a smarter query.
    Returns a list of dicts: {title, source, url, published_at}.
    """
    api_key = NEWSAPI_KEY or os.getenv("NEWSAPI_KEY")
    if not api_key:
        raise ValueError(
            "NewsAPI key missing. Edit realtime_news.py and set NEWSAPI_KEY, "
            "or set the NEWSAPI_KEY environment variable."
        )

    # Build compact query from the full headline
    search_q = _build_query_from_headline(query)

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": search_q,          # smarter query, not full sentence
        "language": "en",
        "pageSize": page_size,
        "sortBy": "relevancy",
        "apiKey": api_key,
    }

    resp = requests.get(url, params=params, timeout=10)
    data = resp.json()

    if data.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error: {data.get('message', 'unknown error')}")

    articles = data.get("articles", [])
    cleaned = []
    for art in articles:
        title = art.get("title") or ""
        source = (art.get("source") or {}).get("name", "")
        article_url = art.get("url") or ""
        published_at = art.get("publishedAt") or ""
        cleaned.append(
            {
                "title": title,
                "source": source,
                "url": article_url,
                "published_at": published_at,
            }
        )
    return cleaned



def score_realtime_matches(headline: str, articles):
    """
    Compute FastText semantic similarity between the input headline
    and each article title. Returns (scored_articles, max_similarity).
    """
    if not articles:
        return [], 0.0

    h_vec = sentence_vector(headline, _fasttext_model).reshape(1, -1)

    results = []
    sims = []

    for art in articles:
        t = art.get("title") or ""
        v = sentence_vector(t, _fasttext_model).reshape(1, -1)
        sim = float(cosine_similarity(h_vec, v)[0, 0])
        sims.append(sim)

        r = art.copy()
        r["similarity"] = sim
        results.append(r)

    max_sim = max(sims) if sims else 0.0

    # sort by similarity desc
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results, max_sim


def search_realtime_news(headline: str, page_size: int = 5):
    """
    High-level helper: fetch news from NewsAPI and score them.
    Returns (scored_articles, max_similarity).
    """
    articles = fetch_news_from_newsapi(headline, page_size=page_size)
    return score_realtime_matches(headline, articles)
