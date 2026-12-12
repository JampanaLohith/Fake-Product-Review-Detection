"""Platform extraction adapters for VeriTrust AI."""

from veritrust.adapters.flipkart import (
    build_flipkart_reviews_url,
    extract_initial_state_json,
    parse_flipkart_state,
    scrape_flipkart_reviews,
    is_valid_flipkart_image_url,
)

__all__ = [
    "build_flipkart_reviews_url",
    "extract_initial_state_json",
    "parse_flipkart_state",
    "scrape_flipkart_reviews",
    "is_valid_flipkart_image_url",
]
