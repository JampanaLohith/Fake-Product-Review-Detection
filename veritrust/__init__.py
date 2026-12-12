"""
VeriTrust AI — Minimal Modular Core Package (Phase 2 & Phase 3).
Provides standardized review schemas, language detection, adapter registry,
and the shared review analysis / CSV / bulk-paste pipeline.
"""

from veritrust.schemas import (
    REVIEW_SCHEMA_FIELDS,
    detect_language,
    normalize_review,
    compute_product_key,
    compute_review_uid,
)
from veritrust.registry import PlatformAdapterRegistry
from veritrust.pipeline import (
    analyze_reviews,
    parse_csv_reviews,
    parse_pasted_reviews,
    sanitize_csv_cell,
    hash_author,
    parse_rating,
)

__all__ = [
    "REVIEW_SCHEMA_FIELDS",
    "detect_language",
    "normalize_review",
    "compute_product_key",
    "compute_review_uid",
    "PlatformAdapterRegistry",
    "analyze_reviews",
    "parse_csv_reviews",
    "parse_pasted_reviews",
    "sanitize_csv_cell",
    "hash_author",
    "parse_rating",
]
