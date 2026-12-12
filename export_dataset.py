"""
Export stored SQLite reviews to data/raw/reviews_<YYYY-MM-DD>.csv (Phase 8A).
- Excludes fixture rows (is_fixture = 1) by default.
- Excludes model predictions / trust scores unless --include-predictions is passed.
- Collapses exact duplicates within a product while keeping duplicate_count.
- Neutralizes CSV formula-injection prefixes (=,+,-,@) ONLY on CSV export.
- Stores only SHA-256 author_hash (never raw author names).
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import os
import re
import sqlite3

from veritrust.pipeline import sanitize_csv_cell
from veritrust.schemas import compute_product_key, compute_review_uid

BASE_COLUMNS = [
    "review_uid",
    "product_key",
    "product_name",
    "platform",
    "source",
    "category",
    "rating",
    "review_text",
    "date_raw",
    "date_parsed",
    "verified",
    "helpful_votes",
    "author_hash",
    "language",
    "collected_at",
    "duplicate_count",
]


def _ensure_author_hash(raw_author):
    if not raw_author:
        return ""
    s = str(raw_author).strip()
    if not s:
        return ""
    # Already a 64-char hex SHA-256 digest
    if re.fullmatch(r"[0-9a-fA-F]{64}", s):
        return s.lower()
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def export_reviews(db_path=None, out_path=None, include_fixtures=False, include_predictions=False):
    db_file = db_path or os.environ.get("VERITRUST_DB_PATH", "database.db")
    if out_path is None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out_path = os.path.join("data", "raw", f"reviews_{today}.csv")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    try:
        cols_rev = {r[1] for r in conn.execute("PRAGMA table_info(product_reviews)").fetchall()}
        cols_ana = {r[1] for r in conn.execute("PRAGMA table_info(product_analyses)").fetchall()}

        sel_fixture = "COALESCE(r.is_fixture, 0)" if "is_fixture" in cols_rev else "0"
        sel_cat = "a.category" if "category" in cols_ana else "NULL"
        sel_pk = "COALESCE(r.product_key, a.product_key)" if ("product_key" in cols_rev and "product_key" in cols_ana) else "NULL"
        sel_uid = "r.review_uid" if "review_uid" in cols_rev else "NULL"
        sel_collected = "COALESCE(r.collected_at, a.created_at)" if "collected_at" in cols_rev else "a.created_at"
        sel_date_raw = "COALESCE(r.date_raw, r.date)" if "date_raw" in cols_rev else "r.date"
        sel_date_parsed = "r.date_parsed" if "date_parsed" in cols_rev else "NULL"
        sel_helpful = "r.helpful_votes" if "helpful_votes" in cols_rev else "NULL"
        sel_lang = "COALESCE(r.language, 'en')" if "language" in cols_rev else "'en'"

        pred_cols = ", r.prediction_label, r.confidence, a.trust_score" if include_predictions else ""
        where_clause = "" if include_fixtures else f"WHERE {sel_fixture} = 0"

        query = f"""
            SELECT
                {sel_uid} AS review_uid,
                {sel_pk} AS product_key,
                a.product_name,
                a.product_url,
                a.platform_name,
                r.source,
                {sel_cat} AS category,
                r.rating,
                r.review_text,
                {sel_date_raw} AS date_raw,
                {sel_date_parsed} AS date_parsed,
                r.verified,
                {sel_helpful} AS helpful_votes,
                r.author,
                {sel_lang} AS language,
                {sel_collected} AS collected_at
                {pred_cols}
            FROM product_reviews r
            LEFT JOIN product_analyses a ON r.analysis_id = a.id
            {where_clause}
            ORDER BY r.id ASC
        """
        rows = conn.execute(query).fetchall()
    finally:
        conn.close()

    # Collapse exact duplicates within a product while tracking duplicate_count
    deduped = {}
    dup_counts = defaultdict(int)
    for row in rows:
        pk = row["product_key"] or compute_product_key(
            product_url=row["product_url"],
            platform_name=row["platform_name"],
            product_name=row["product_name"],
        )
        text = (row["review_text"] or "").strip()
        ruid = row["review_uid"] or compute_review_uid(pk, text)
        norm_key = (pk, re.sub(r"\s+", " ", text.lower()))
        dup_counts[norm_key] += 1
        if norm_key not in deduped:
            rec = {
                "review_uid": ruid,
                "product_key": pk,
                "product_name": row["product_name"] or "",
                "platform": row["platform_name"] or "",
                "source": row["source"] or "",
                "category": row["category"] or "",
                "rating": "" if row["rating"] is None else row["rating"],
                "review_text": text,
                "date_raw": row["date_raw"] or "",
                "date_parsed": row["date_parsed"] or "",
                "verified": "" if row["verified"] is None else bool(row["verified"]),
                "helpful_votes": "" if row["helpful_votes"] is None else row["helpful_votes"],
                "author_hash": _ensure_author_hash(row["author"]),
                "language": row["language"] or "en",
                "collected_at": row["collected_at"] or "",
                "duplicate_count": 0,
            }
            if include_predictions:
                rec["prediction_label"] = row["prediction_label"] or ""
                rec["confidence"] = "" if row["confidence"] is None else row["confidence"]
                rec["trust_score"] = "" if row["trust_score"] is None else row["trust_score"]
            deduped[norm_key] = rec

    out_rows = []
    for norm_key, rec in deduped.items():
        rec["duplicate_count"] = dup_counts[norm_key] - 1
        out_rows.append(rec)

    columns = list(BASE_COLUMNS)
    if include_predictions:
        columns.extend(["prediction_label", "confidence", "trust_score"])

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for rec in out_rows:
            safe_rec = {k: sanitize_csv_cell(rec.get(k, "")) for k in columns}
            writer.writerow(safe_rec)

    # Summary statistics
    by_platform = Counter(r["platform"] or "unknown" for r in out_rows)
    by_source = Counter(r["source"] or "unknown" for r in out_rows)
    by_lang = Counter(r["language"] or "en" for r in out_rows)
    by_product = Counter(r["product_key"] for r in out_rows)

    summary = {
        "out_path": out_path,
        "total_reviews": len(out_rows),
        "raw_rows_read": len(rows),
        "num_products": len(by_product),
        "by_platform": dict(by_platform),
        "by_source": dict(by_source),
        "by_language": dict(by_lang),
        "reviews_per_product": dict(by_product),
    }

    print(f"Exported {len(out_rows)} unique reviews (from {len(rows)} rows) to {out_path}")
    print(f"Products: {len(by_product)}")
    print(f"By platform: {dict(by_platform)}")
    print(f"By source:   {dict(by_source)}")
    print(f"By language: {dict(by_lang)}")
    print(f"Reviews per product: {dict(by_product)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Export VeriTrust AI reviews to data/raw/ CSV.")
    parser.add_argument("--db", default=None, help="Path to SQLite database (defaults to VERITRUST_DB_PATH or database.db).")
    parser.add_argument("--out", default=None, help="Output CSV path.")
    parser.add_argument("--include-fixtures", action="store_true", help="Include rows marked is_fixture=1.")
    parser.add_argument("--include-predictions", action="store_true", help="Include model predictions (for analysis only; never for labeling).")
    args = parser.parse_args()
    export_reviews(
        db_path=args.db,
        out_path=args.out,
        include_fixtures=args.include_fixtures,
        include_predictions=args.include_predictions,
    )


if __name__ == "__main__":
    main()
