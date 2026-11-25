"""
Standardized Review Schema & Lightweight Language Detection (English / Hindi / Hinglish).
"""

import re

REVIEW_SCHEMA_FIELDS = (
    "review_text",
    "rating",
    "author",
    "date",
    "verified",
    "source",
    "product_id",
    "product_url",
    "language",
)

# Unambiguous Romanized Hindi (Hinglish) markers to avoid false positives on English text
_HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "nhi", "bahut", "bhot", "bohot",
    "accha", "achha", "acha", "bekar", "bekaar", "bakwas",
    "kharab", "kharaab", "paisa", "paise", "vasool", "wasool",
    "sahi", "mast", "dhokha", "nakli", "asli", "bhai", "yaar",
    "bilkul", "kuch", "bhi", "toh", "liye", "wala", "wali",
    "gaya", "gayi", "aaya", "aayi", "lelo", "ekdum", "ekdam",
    "faltu", "zabardast", "jabardast", "behtar", "shandar",
    "ganda", "gandi", "chalta", "chalti", "hota", "hoti", "milega",
    "karo", "mat", "sabse", "zyada", "jyada", "thoda", "lekin",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def detect_language(text):
    """
    Lightweight language detection for English ('en'), Hindi ('hi'), and Hinglish ('hinglish').
    Returns:
        str: 'hi' if Devanagari script is present,
             'hinglish' if >= 2 unambiguous Romanized Hindi tokens appear,
             'en' otherwise.
    """
    if not isinstance(text, str) or not text.strip():
        return "en"

    if _DEVANAGARI_RE.search(text):
        return "hi"

    tokens = re.findall(r"\b[a-z]+\b", text.lower())
    hinglish_hits = sum(1 for tok in tokens if tok in _HINGLISH_MARKERS)
    if hinglish_hits >= 2:
        return "hinglish"

    return "en"


def normalize_review(raw, default_source="Live Scraped", product_id=None, product_url=None):
    """
    Normalizes any extracted or uploaded review dict into the standard 9-field VeriTrust schema.
    Never invents verified=True; leaves missing metadata as None.
    """
    if not isinstance(raw, dict):
        raw = {"review_text": str(raw or "")}

    review_text = (raw.get("review_text") or "").strip()
    rating = raw.get("rating")
    if rating is not None:
        try:
            rating = float(rating)
        except (TypeError, ValueError):
            rating = None

    verified_raw = raw.get("verified")
    if isinstance(verified_raw, bool):
        verified = verified_raw
    else:
        verified = None

    language = raw.get("language") or detect_language(review_text)

    return {
        "review_text": review_text,
        "rating": rating,
        "author": raw.get("author") or "Customer",
        "date": raw.get("date"),
        "verified": verified,
        "source": raw.get("source") or default_source,
        "product_id": raw.get("product_id") if raw.get("product_id") is not None else product_id,
        "product_url": raw.get("product_url") if raw.get("product_url") is not None else product_url,
        "language": language,
    }
