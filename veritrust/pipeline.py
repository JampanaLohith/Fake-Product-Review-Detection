"""
Shared Batch Review Analysis Pipeline, CSV Parser & Bulk-Paste Parser (Phase 3).
Used uniformly by URL extraction, CSV upload, bulk paste, and future browser extension.
"""

from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import re
import scipy.sparse

from veritrust.schemas import (
    compute_product_key,
    compute_review_uid,
    detect_language,
    normalize_review,
)

MAX_CSV_BYTES = 2 * 1024 * 1024       # 2 MB
MAX_PASTE_BYTES = 500 * 1024          # 500 KB
MAX_REVIEWS_LIMIT = 500
MIN_REVIEWS_FOR_VERDICT = 10

ACCEPTED_TEXT_COLUMNS = ["review_text", "review", "text", "comment", "content", "body"]
ACCEPTED_RATING_COLUMNS = ["rating", "stars", "score"]
ACCEPTED_DATE_COLUMNS = ["date", "review_date"]
ACCEPTED_VERIFIED_COLUMNS = ["verified", "verified_purchase"]
ACCEPTED_AUTHOR_COLUMNS = ["author", "reviewer", "name"]


def sanitize_csv_cell(value):
    """
    Neutralizes CSV formula-injection prefixes (=, +, -, @) ONLY when exporting data to CSV.
    Never modifies stored review text in the database or before ML inference.
    """
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in ("=", "+", "-", "@"):
        return "'" + s
    return s


def hash_author(author_name):
    """Hashes non-empty author names with SHA-256 before persistence; returns None if empty."""
    if not author_name or not isinstance(author_name, str):
        return None
    cleaned = author_name.strip()
    if not cleaned:
        return None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def parse_rating(raw_val):
    """
    Parses ratings like '4', '4.0', '4/5', '4 stars' into a float in [1.0, 5.0].
    Returns None for invalid or out-of-range values.
    """
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:/\s*5(?:\.0)?|stars?|out\s+of\s+5)?\s*$", s, re.IGNORECASE)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if 1.0 <= val <= 5.0:
        return round(val, 2)
    return None


def _parse_verified(raw_val):
    """Parses boolean-like verified purchase indicators without inventing True."""
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return raw_val
    s = str(raw_val).strip().lower()
    if s in ("true", "1", "yes", "y", "verified", "verified purchase"):
        return True
    if s in ("false", "0", "no", "n", "unverified"):
        return False
    return None


def _normalize_col_name(col):
    """Normalizes CSV header name: lowercase, strip whitespace, collapse spaces/underscores."""
    return re.sub(r"\s+", "", (col or "").strip().lower())


def _is_likely_binary(raw_bytes):
    """Validates file contents are text-like rather than binary executables/archives/images."""
    if not raw_bytes:
        return False
    if b"\x00" in raw_bytes[:8192]:
        return True
    # Common binary magic headers (PDF, PNG, ZIP/XLSX, JPEG, GZIP)
    binary_sigs = (b"%PDF-", b"\x89PNG", b"PK\x03\x04", b"\xff\xd8\xff", b"\x1f\x8b\x08")
    if raw_bytes.startswith(binary_sigs):
        return True
    return False


def _decode_csv_bytes(raw_bytes):
    """Decodes CSV bytes using utf-8, utf-8-sig, then latin-1 fallback."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return None, None


def _detect_delimiter(text_sample):
    """Detects comma, semicolon, or tab delimiter from the header/first lines."""
    first_line = text_sample.splitlines()[0] if text_sample.splitlines() else text_sample
    counts = {
        ",": first_line.count(","),
        ";": first_line.count(";"),
        "\t": first_line.count("\t"),
    }
    best_delim = max(counts, key=counts.get)
    return best_delim if counts[best_delim] > 0 else ","


def parse_csv_reviews(raw_bytes, filename="upload.csv", platform_name="Uploaded CSV", product_url=""):
    """
    Validates and parses a CSV byte payload into ReviewRecord-compatible dicts.

    Returns:
        tuple: (records: list[dict], meta: dict, error_msg: str | None)
    """
    if not filename or not filename.lower().endswith(".csv"):
        return [], {}, "Only .csv files are accepted."

    if raw_bytes is None or len(raw_bytes) == 0:
        return [], {}, "The uploaded CSV file is empty."

    if len(raw_bytes) > MAX_CSV_BYTES:
        return [], {}, "CSV file exceeds the maximum allowed size of 2 MB."

    if _is_likely_binary(raw_bytes):
        return [], {}, "Invalid file contents: binary or non-CSV data detected."

    text, _ = _decode_csv_bytes(raw_bytes)
    if text is None or not text.strip():
        return [], {}, "Unable to decode CSV file or file contains no text."

    delimiter = _detect_delimiter(text)
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        return [], {}, "CSV file has no header row."

    # Map normalized header -> original header
    norm_to_orig = {}
    found_columns = []
    for col in reader.fieldnames:
        if col is not None:
            found_columns.append(col.strip())
            norm_to_orig[_normalize_col_name(col)] = col

    def _find_col(candidates):
        for cand in candidates:
            key = _normalize_col_name(cand)
            if key in norm_to_orig:
                return norm_to_orig[key]
        return None

    text_col = _find_col(ACCEPTED_TEXT_COLUMNS)
    if not text_col:
        found_str = ", ".join(found_columns) if found_columns else "(none)"
        accepted_str = ", ".join(ACCEPTED_TEXT_COLUMNS)
        return [], {}, (
            f"No review text column found. Columns found: [{found_str}]. "
            f"Accepted text column names: [{accepted_str}]."
        )

    rating_col = _find_col(ACCEPTED_RATING_COLUMNS)
    date_col = _find_col(ACCEPTED_DATE_COLUMNS)
    verified_col = _find_col(ACCEPTED_VERIFIED_COLUMNS)
    author_col = _find_col(ACCEPTED_AUTHOR_COLUMNS)

    records = []
    total_rows = 0
    for row in reader:
        total_rows += 1
        raw_text = row.get(text_col)
        review_text = raw_text.strip() if isinstance(raw_text, str) else ""
        rating = parse_rating(row.get(rating_col)) if rating_col else None
        date_val = (row.get(date_col) or "").strip() or None if date_col else None
        verified_val = _parse_verified(row.get(verified_col)) if verified_col else None
        author_hash = hash_author(row.get(author_col)) if author_col else None

        records.append({
            "review_text": review_text,
            "rating": rating,
            "author": author_hash,
            "date": date_val,
            "verified": verified_val,
            "source": "CSV upload",
            "product_id": None,
            "product_url": product_url or None,
        })

    if total_rows == 0:
        return [], {}, "The uploaded CSV file contains a header row but zero review rows."

    truncated_from = total_rows if total_rows > MAX_REVIEWS_LIMIT else None
    meta = {
        "total_input_rows": total_rows,
        "truncated_from": truncated_from,
        "platform_name": platform_name or "CSV Upload",
    }
    return records, meta, None


def parse_pasted_reviews(raw_text, separator="blank_line", product_url=""):
    """
    Parses bulk-pasted reviews using one of:
      - 'blank_line' (default, falling back to one per line if no blank lines exist)
      - 'one_per_line'
      - 'triple_dash' ('---' on its own line)

    Returns:
        tuple: (records: list[dict], meta: dict, error_msg: str | None)
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return [], {}, "Please paste at least one review to analyze."

    encoded_size = len(raw_text.encode("utf-8", errors="ignore"))
    if encoded_size > MAX_PASTE_BYTES:
        return [], {}, "Pasted text exceeds the maximum allowed size of 500 KB."

    normalized_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    if separator == "one_per_line":
        chunks = [line.strip() for line in normalized_text.split("\n")]
    elif separator == "triple_dash":
        chunks = [part.strip() for part in re.split(r"(?m)^\s*---\s*$", normalized_text)]
    else:
        # Default: blank_line, falling back to one_per_line if there are no blank lines
        if re.search(r"\n\s*\n", normalized_text):
            chunks = [part.strip() for part in re.split(r"\n\s*\n+", normalized_text)]
        else:
            chunks = [line.strip() for line in normalized_text.split("\n")]

    # Keep non-whitespace chunks (note: completely empty separator artifacts dropped,
    # while whitespace-only or <3-word entries are tracked by analyze_reviews validation)
    entries = [c for c in chunks if c != ""]
    if not entries:
        return [], {}, "No review entries found in pasted text."

    total_entries = len(entries)
    records = [
        {
            "review_text": entry,
            "rating": None,
            "author": None,
            "date": None,
            "verified": None,
            "source": "Pasted reviews",
            "product_id": None,
            "product_url": product_url or None,
        }
        for entry in entries
    ]

    truncated_from = total_entries if total_entries > MAX_REVIEWS_LIMIT else None
    meta = {
        "total_input_rows": total_entries,
        "truncated_from": truncated_from,
    }
    return records, meta, None


def analyze_reviews(
    records,
    product_meta,
    source,
    ml_artifacts,
    db_conn_factory,
    min_reviews_for_verdict=MIN_REVIEWS_FOR_VERDICT,
    max_reviews=MAX_REVIEWS_LIMIT,
):
    """
    Shared end-to-end review analysis pipeline for URL extraction, CSV upload,
    bulk paste, and future browser extension (/api/analyze_batch).
    """
    from model import preprocess_text, extract_dense_features, classify_probability

    raw_records = list(records or [])
    uploaded_count = product_meta.get("total_input_rows") or len(raw_records)
    truncated = len(raw_records) > max_reviews or bool(product_meta.get("truncated_from"))
    truncated_from = product_meta.get("truncated_from") or (len(raw_records) if len(raw_records) > max_reviews else None)

    if len(raw_records) > max_reviews:
        raw_records = raw_records[:max_reviews]

    # 1. Validation & deduplication (do NOT modify original review_text)
    empty_count = 0
    short_count = 0
    duplicate_count = 0
    seen_texts = set()
    valid_records = []

    for rec in raw_records:
        normalized = normalize_review(
            rec,
            default_source=source,
            product_id=product_meta.get("product_id"),
            product_url=product_meta.get("product_url"),
        )
        text = normalized["review_text"]
        if not text:
            empty_count += 1
            continue

        word_count = len(re.findall(r"\S+", text))
        if word_count < 3:
            short_count += 1
            continue

        norm_key = re.sub(r"\s+", " ", text.strip().lower())
        if norm_key in seen_texts:
            duplicate_count += 1
            continue

        seen_texts.add(norm_key)
        valid_records.append(normalized)

    analyzed_count = len(valid_records)
    removed_count = empty_count + short_count + duplicate_count
    removed_reasons = {
        "empty": empty_count,
        "too_short_under_3_words": short_count,
        "duplicate": duplicate_count,
    }

    # 2. Zero-review guard: NEVER call model or store DB record if 0 valid reviews
    if analyzed_count == 0:
        return {
            "ok": False,
            "analysis_id": None,
            "uploaded_count": uploaded_count,
            "analyzed_count": 0,
            "removed_count": removed_count,
            "removed_reasons": removed_reasons,
            "duplicate_count": duplicate_count,
            "truncated": truncated,
            "truncated_from": truncated_from,
            "reliable_verdict": False,
            "insufficient_data_notice": None,
            "missing_signals": [],
            "language_breakdown": {"en": 0, "hi": 0, "hinglish": 0, "non_en": 0},
            "counts": {"genuine": 0, "suspicious": 0, "uncertain": 0, "not_analyzed_non_english": 0},
            "trust_score": None,
            "error": (
                f"No valid reviews remained after validation "
                f"({uploaded_count} uploaded, 0 analyzed, {removed_count} removed: "
                f"{empty_count} empty, {short_count} under 3 words, {duplicate_count} duplicates)."
            ),
        }

    # 3. Run existing ML model on each valid review
    rf_model = ml_artifacts["model"]
    vectorizer = ml_artifacts["vectorizer"]
    scaler = ml_artifacts["scaler"]

    fake_count = 0
    genuine_count = 0
    uncertain_count = 0
    non_english_count = 0
    lang_counts = {"en": 0, "hi": 0, "hinglish": 0, "non_en": 0}
    predictions_batch = []

    for r_item in valid_records:
        r_text = r_item["review_text"]
        r_lang = r_item.get("language") or detect_language(r_text)
        if r_lang in lang_counts:
            lang_counts[r_lang] += 1
        elif r_lang != "en":
            lang_counts["non_en"] += 1
        else:
            lang_counts["en"] += 1

        if r_lang != "en":
            # English-only analysis: never score non-English reviews
            non_english_count += 1
            prediction_label = "Not analyzed (non-English)"
            confidence_pct = 0.0
        else:
            cleaned_text = preprocess_text(r_text)
            dense_features = extract_dense_features(r_text)
            dense_scaled = scaler.transform(dense_features.reshape(1, -1))
            tfidf_feat = vectorizer.transform([cleaned_text])
            X_combined = scipy.sparse.hstack([tfidf_feat, dense_scaled])

            prob = rf_model.predict_proba(X_combined)[0]
            prob_fake = float(prob[1])

            prediction_label, confidence_pct, _ = classify_probability(
                prob_fake, lower_thresh=0.40, upper_thresh=0.60, language="en"
            )

            if prediction_label == "Fake":
                fake_count += 1
            elif prediction_label == "Genuine":
                genuine_count += 1
            else:
                uncertain_count += 1

        predictions_batch.append({
            "review_text": r_text,
            "prediction_label": prediction_label,
            "confidence": confidence_pct,
            "rating": r_item.get("rating"),
            "author": r_item.get("author"),
            "date": r_item.get("date_raw") or r_item.get("date"),
            "date_raw": r_item.get("date_raw") or r_item.get("date"),
            "date_parsed": r_item.get("date_parsed"),
            "verified": 1 if r_item.get("verified") is True else (0 if r_item.get("verified") is False else None),
            "helpful_votes": r_item.get("helpful_votes"),
            "source": r_item.get("source") or source,
            "language": r_lang,
        })

    # 4. Judgeable English-only reliability & trust score
    judgeable_count = lang_counts["en"]
    reliable_verdict = judgeable_count >= min_reviews_for_verdict
    trust_score = round((genuine_count / judgeable_count) * 100, 2) if judgeable_count > 0 else 0.0

    insufficient_data_notice = None
    if not reliable_verdict:
        insufficient_data_notice = (
            f"Not enough data for a reliable product-level result "
            f"({judgeable_count} English judgeable review(s); at least {min_reviews_for_verdict} required)."
        )

    # Identify missing optional signals across all analyzed reviews
    # Relative or month-only dates (date_parsed is None) count as date signal unavailable
    missing_signals = []
    if all(p["rating"] is None for p in predictions_batch):
        missing_signals.append("rating")
    if all(p["date_parsed"] is None for p in predictions_batch):
        missing_signals.append("date")
    if all(p["verified"] is None for p in predictions_batch):
        missing_signals.append("verified")

    product_name = (product_meta.get("product_name") or "Product Review Batch").strip()
    product_url = (product_meta.get("product_url") or "").strip()
    platform_name = (product_meta.get("platform_name") or "User Provided").strip()
    category = (product_meta.get("category") or "").strip() or None
    extraction_status = product_meta.get("extraction_status") or source
    product_image = product_meta.get("product_image")
    total_reviews_on_site = product_meta.get("total_reviews_on_site")
    partial_note = product_meta.get("partial_note")
    is_fixture = 1 if product_meta.get("is_fixture") else 0

    product_key = product_meta.get("product_key") or compute_product_key(
        product_url=product_url,
        product_id=product_meta.get("product_id"),
        platform_name=platform_name,
        product_name=product_name,
    )
    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    validation_meta = {
        "uploaded_count": uploaded_count,
        "analyzed_count": analyzed_count,
        "removed_count": removed_count,
        "removed_reasons": removed_reasons,
        "duplicate_count": duplicate_count,
        "truncated": truncated,
        "truncated_from": truncated_from,
        "reliable_verdict": reliable_verdict,
        "judgeable_count": judgeable_count,
        "language_breakdown": lang_counts,
        "missing_signals": missing_signals,
        "low_confidence_count": 0,
        "non_english_count": non_english_count,
        "total_reviews_on_site": total_reviews_on_site,
        "partial_note": partial_note,
        "product_key": product_key,
    }

    # 5. Persist in SQLite
    conn = db_conn_factory()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO product_analyses (
                product_name, product_url, platform_name, total_reviews,
                fake_count, genuine_count, uncertain_count, trust_score,
                extraction_status, duplicate_count, validation_meta,
                product_image, total_reviews_on_site, product_key, category, is_fixture
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                product_name,
                product_url,
                platform_name,
                analyzed_count,
                fake_count,
                genuine_count,
                uncertain_count,
                trust_score,
                extraction_status,
                duplicate_count,
                json.dumps(validation_meta),
                product_image,
                total_reviews_on_site,
                product_key,
                category,
                is_fixture,
            ),
        )
        analysis_id = cursor.lastrowid

        for pred in predictions_batch:
            r_uid = compute_review_uid(product_key, pred["review_text"])
            cursor.execute(
                """
                INSERT INTO product_reviews (
                    analysis_id, review_text, prediction_label, confidence,
                    rating, author, date, date_raw, date_parsed, verified,
                    helpful_votes, source, language, product_key, review_uid,
                    collected_at, is_fixture
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    pred["review_text"],
                    pred["prediction_label"],
                    pred["confidence"],
                    pred["rating"],
                    pred["author"],
                    pred["date"],
                    pred["date_raw"],
                    pred["date_parsed"],
                    pred["verified"],
                    pred["helpful_votes"],
                    pred["source"],
                    pred["language"],
                    product_key,
                    r_uid,
                    collected_at,
                    is_fixture,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "analysis_id": analysis_id,
        "uploaded_count": uploaded_count,
        "analyzed_count": analyzed_count,
        "removed_count": removed_count,
        "removed_reasons": removed_reasons,
        "duplicate_count": duplicate_count,
        "truncated": truncated,
        "truncated_from": truncated_from,
        "reliable_verdict": reliable_verdict,
        "insufficient_data_notice": insufficient_data_notice,
        "missing_signals": missing_signals,
        "language_breakdown": lang_counts,
        "counts": {
            "genuine": genuine_count,
            "suspicious": fake_count,
            "uncertain": uncertain_count,
            "not_analyzed_non_english": non_english_count,
        },
        "trust_score": trust_score if reliable_verdict else None,
        "error": None,
    }
