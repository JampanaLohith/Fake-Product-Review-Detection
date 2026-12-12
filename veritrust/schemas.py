"""
Standardized Review Schema, Exact Date Parser & Lightweight Language Detection
(English / Hindi / Hinglish).
"""

from datetime import datetime
import hashlib
import re
from urllib.parse import parse_qs, urlparse

REVIEW_SCHEMA_FIELDS = (
    "review_text",
    "rating",
    "author",
    "date",
    "date_raw",
    "date_parsed",
    "verified",
    "helpful_votes",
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
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03FF"  # Greek
    r"\u0400-\u04FF"   # Cyrillic
    r"\u0590-\u05FF"   # Hebrew
    r"\u0600-\u06FF"   # Arabic
    r"\u0900-\u097F"   # Devanagari (Hindi, Marathi, etc.)
    r"\u0980-\u09FF"   # Bengali
    r"\u0A00-\u0A7F"   # Gurmukhi (Punjabi)
    r"\u0A80-\u0AFF"   # Gujarati
    r"\u0B00-\u0B7F"   # Oriya
    r"\u0B80-\u0BFF"   # Tamil
    r"\u0C00-\u0C7F"   # Telugu
    r"\u0C80-\u0CFF"   # Kannada
    r"\u0D00-\u0D7F"   # Malayalam
    r"\u0E00-\u0E7F"   # Thai
    r"\u3040-\u30FF"   # Japanese Hiragana/Katakana
    r"\u4E00-\u9FFF"   # CJK Unified Ideographs
    r"\uAC00-\uD7AF]"  # Korean Hangul
)

_EXACT_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d %b, %Y",
    "%d %B, %Y",
)


def parse_exact_date(raw_val):
    """
    Parses a date string into (date_raw, date_parsed).
    Only exact day-month-year dates produce an ISO 'YYYY-MM-DD' date_parsed.
    Relative ('2 days ago') or month-only ('Oct, 2024') dates return (raw_str, None).
    """
    if raw_val is None:
        return None, None
    raw_str = str(raw_val).strip()
    if not raw_str:
        return None, None

    # Strip common Amazon/Flipkart prefixes like "Reviewed in India on "
    cleaned = re.sub(r"^reviewed\s+in\s+[^o]+\bon\s+", "", raw_str, flags=re.IGNORECASE).strip()

    # Reject obvious relative expressions immediately
    if re.search(r"\b(ago|today|yesterday|just\s+now|hour|minute|second|week|month|year)\b", cleaned, re.IGNORECASE):
        return raw_str, None

    # Handle ISO timestamp prefix (YYYY-MM-DDTHH:MM:SS...)
    iso_match = re.match(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?$", cleaned)
    if iso_match:
        try:
            dt = datetime.strptime(iso_match.group(1), "%Y-%m-%d")
            return raw_str, dt.strftime("%Y-%m-%d")
        except ValueError:
            return raw_str, None

    for fmt in _EXACT_DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return raw_str, dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return raw_str, None


def detect_language(text):
    """
    Lightweight English filter.
    Returns 'en' for English text, or a non-English code ('hi', 'hinglish', 'non_en')
    when non-Latin scripts (Devanagari, Telugu, Tamil, Bengali, Arabic, etc.) or
    unambiguous Romanized Hindi (Hinglish) patterns are detected.
    """
    if not isinstance(text, str) or not text.strip():
        return "en"

    if _DEVANAGARI_RE.search(text):
        return "hi"

    if _NON_LATIN_SCRIPT_RE.search(text):
        return "non_en"

    tokens = re.findall(r"\b[a-z]+\b", text.lower())
    hinglish_hits = sum(1 for tok in tokens if tok in _HINGLISH_MARKERS)
    if hinglish_hits >= 2:
        return "hinglish"

    return "en"


def normalize_review(raw, default_source="Live Scraped", product_id=None, product_url=None):
    """
    Normalizes any extracted or uploaded review dict into the standard VeriTrust schema.
    Never invents verified=True or missing fields; leaves missing metadata as None.
    """
    if not isinstance(raw, dict):
        raw = {"review_text": str(raw or "")}

    review_text = (raw.get("review_text") or "").strip()
    rating = raw.get("rating")
    if rating is not None:
        try:
            rating = float(rating)
            if not (1.0 <= rating <= 5.0):
                rating = None
        except (TypeError, ValueError):
            rating = None

    verified_raw = raw.get("verified")
    if isinstance(verified_raw, bool):
        verified = verified_raw
    else:
        verified = None

    helpful_raw = raw.get("helpful_votes")
    helpful_votes = None
    if helpful_raw is not None and not isinstance(helpful_raw, bool):
        try:
            hv = int(helpful_raw)
            if hv >= 0:
                helpful_votes = hv
        except (TypeError, ValueError):
            helpful_votes = None

    date_raw = raw.get("date_raw") if raw.get("date_raw") is not None else raw.get("date")
    if raw.get("date_parsed") is not None:
        date_parsed = raw.get("date_parsed")
    else:
        date_raw, date_parsed = parse_exact_date(date_raw)

    language = raw.get("language") or detect_language(review_text)

    return {
        "review_text": review_text,
        "rating": rating,
        "author": raw.get("author") or None,
        "date": date_raw,
        "date_raw": date_raw,
        "date_parsed": date_parsed,
        "verified": verified,
        "helpful_votes": helpful_votes,
        "source": raw.get("source") or default_source,
        "product_id": raw.get("product_id") if raw.get("product_id") is not None else product_id,
        "product_url": raw.get("product_url") if raw.get("product_url") is not None else product_url,
        "language": language,
    }


_GENERIC_PRODUCT_NAMES = {
    "", "uploaded product reviews", "pasted product reviews",
    "browser extracted product", "product review batch",
    "unverified target", "e-commerce product",
}


def compute_product_key(product_url=None, product_id=None, platform_name=None, product_name=None):
    """
    Derives a stable product_key from canonical URL/product ID, or from
    normalized platform + explicit product name (for CSV/paste uploads).
    Never falls back to analysis_id; returns 'ungrouped' when no stable key exists.
    """
    plat = re.sub(r"\s+", "_", (platform_name or "unknown").strip().lower()) or "unknown"

    if product_id and str(product_id).strip():
        return f"{plat}:{str(product_id).strip().lower()}"

    url_str = (product_url or "").strip()
    if url_str.lower().startswith(("http://", "https://")):
        # Amazon ASIN
        m_asin = re.search(r"/(?:dp|gp/product|product-reviews|gp/aw/d)/([A-Z0-9]{10})", url_str, re.IGNORECASE)
        if m_asin:
            return f"amazon:{m_asin.group(1).lower()}"
        # Flipkart item id
        m_fk = re.search(r"/(?:p|product-reviews)/(itm[a-zA-Z0-9]+)", url_str, re.IGNORECASE)
        if m_fk:
            return f"flipkart:{m_fk.group(1).lower()}"
        # Generic normalized host + path (excluding query noise except pid)
        try:
            parsed = urlparse(url_str)
            host = (parsed.hostname or "").lower()
            if host.startswith("www."):
                host = host[4:]
            path = (parsed.path or "").strip("/").lower()
            qs = parse_qs(parsed.query)
            pid = qs.get("pid", [""])[0].strip().lower()
            if host and (path or pid):
                suffix = f"{path}?pid={pid}" if pid else path
                return f"{plat}:{host}/{suffix}"
        except Exception:
            pass

    name_clean = re.sub(r"\s+", " ", (product_name or "").strip().lower())
    if name_clean and name_clean not in _GENERIC_PRODUCT_NAMES:
        slug = re.sub(r"[^a-z0-9]+", "_", name_clean).strip("_")
        if slug:
            return f"{plat}:{slug}"

    return "ungrouped"


def compute_review_uid(product_key, review_text):
    """Computes a stable SHA-256 review_uid from product_key + normalized review text."""
    pk = (product_key or "ungrouped").strip().lower()
    norm_text = re.sub(r"\s+", " ", (review_text or "").strip().lower())
    return hashlib.sha256(f"{pk}|{norm_text}".encode("utf-8")).hexdigest()
