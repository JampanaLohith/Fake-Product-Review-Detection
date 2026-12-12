"""
Flipkart Live Review Extractor (Phase 4).
Builds /product-reviews/ URLs, safely decodes window.__INITIAL_STATE__ JSON,
walks defensively with depth & node-count caps, and paginates politely.
"""

import json
import logging
import re
import time
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from veritrust.pipeline import hash_author, parse_rating
from veritrust.schemas import normalize_review, parse_exact_date

logger = logging.getLogger("VeriTrust.Extractor.Flipkart")

HARD_MAX_PAGES = 5
DEFAULT_MAX_PAGES = 3
MAX_STATE_CHARS = 5 * 1024 * 1024  # 5 MB slice guard
MAX_JSON_DEPTH = 16
MAX_JSON_NODES = 200_000

_EXCLUDED_OBJECT_KEYS = {
    "question", "answer", "answers", "questionid", "answercount", "qna",
    "specification", "specifications", "spec", "specs", "attributes", "highlights", "keyspecs",
    "sellername", "seller", "sellerinfo", "warranty", "warrantysummary",
}

_FLIPKART_IMAGE_DOMAINS = (
    "flixcart.com",
    "fkcdn.com",
)


def is_valid_flipkart_image_url(url):
    """
    Accepts product_image ONLY if it uses https:// and belongs to Flipkart image domains.
    Normalizes Flipkart template placeholders ({@width}, {@height}, {@quality}) if present.
    """
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned.lower().startswith("https://"):
        return None
    cleaned = (
        cleaned.replace("{@width}", "416")
        .replace("{@height}", "416")
        .replace("{@quality}", "70")
    )
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    if any(host == dom or host.endswith("." + dom) for dom in _FLIPKART_IMAGE_DOMAINS):
        return cleaned
    return None


def build_flipkart_reviews_url(product_url, page=1):
    """
    Constructs the Flipkart /product-reviews/ URL from a product URL,
    preserving pid query param and setting page={page}.
    """
    parsed = urlparse(product_url.strip())
    path = parsed.path or "/"
    if "/p/" in path and "/product-reviews/" not in path:
        path = re.sub(r"/p/([^/?]+)", r"/product-reviews/\1", path, count=1)

    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs["page"] = [str(max(1, int(page)))]
    if "marketplace" not in qs:
        qs["marketplace"] = ["FLIPKART"]
    new_query = urlencode(qs, doseq=True)
    return urlunparse((parsed.scheme, parsed.netloc, path, parsed.params, new_query, ""))


def extract_initial_state_json(html_text):
    """
    Safely extracts and parses window.__INITIAL_STATE__ using json.JSONDecoder().raw_decode
    (never eval/exec). Enforces a 5 MB slice ceiling and handles malformed JSON gracefully.
    Returns:
        tuple: (state_dict | None, error_reason | None)
    """
    if not isinstance(html_text, str) or not html_text:
        return None, "Empty HTML payload."

    m = re.search(r"window\.__INITIAL_STATE__\s*=\s*", html_text)
    if not m:
        return None, "window.__INITIAL_STATE__ not found in Flipkart HTML."

    start_idx = html_text.find("{", m.end())
    if start_idx == -1:
        return None, "window.__INITIAL_STATE__ JSON object start not found."

    if len(html_text) - start_idx > MAX_STATE_CHARS:
        slice_text = html_text[start_idx : start_idx + MAX_STATE_CHARS]
    else:
        slice_text = html_text[start_idx:]

    decoder = json.JSONDecoder()
    try:
        data, _ = decoder.raw_decode(slice_text)
        if not isinstance(data, dict):
            return None, "window.__INITIAL_STATE__ did not decode to a JSON object."
        return data, None
    except json.JSONDecodeError as e:
        logger.warning("Failed to decode Flipkart __INITIAL_STATE__ JSON: %s", e)
        return None, f"Malformed __INITIAL_STATE__ JSON: {e.msg}"
    except Exception as e:
        logger.warning("Unexpected error decoding Flipkart __INITIAL_STATE__: %s", e)
        return None, f"Failed to parse __INITIAL_STATE__ JSON: {e}"


def _join_title_and_body(title, body):
    """Joins review title and body with '. ' or space (never an em dash)."""
    t = (title or "").strip()
    b = (body or "").strip()
    if t and b and t.lower() != b.lower():
        if t.lower() in b.lower():
            return b
        if t[-1] in ".!?":
            return f"{t} {b}"
        return f"{t}. {b}"
    return b or t


def _extract_helpful_votes(obj):
    """Extracts integer helpful vote count if present, else None."""
    for key in ("helpfulCount", "helpfulVotes", "upvote", "upvotes"):
        val = obj.get(key)
        if isinstance(val, dict):
            val = val.get("count") or val.get("value")
        if val is not None and not isinstance(val, bool):
            try:
                num = int(val)
                if num >= 0:
                    return num
            except (TypeError, ValueError):
                continue
    return None


def _is_certified_buyer(obj):
    """Returns True ONLY if explicit Certified Buyer indicator exists; otherwise None."""
    if obj.get("certifiedBuyer") is True:
        return True
    prop_map = obj.get("reviewPropertyMap")
    if isinstance(prop_map, dict) and prop_map.get("CERTIFIED_BUYER"):
        return True
    for key in ("subTitle", "badge", "badges", "userType"):
        val = obj.get(key)
        if isinstance(val, str) and "certified buyer" in val.lower():
            return True
        if isinstance(val, list) and any(isinstance(x, str) and "certified buyer" in x.lower() for x in val):
            return True
    return None


def _is_excluded_object(keys_lower):
    """Excludes Q&A, specification, and seller-description objects."""
    return bool(keys_lower & _EXCLUDED_OBJECT_KEYS)


def parse_flipkart_state(state_data, product_id=None, product_url=None):
    """
    Defensively walks Flipkart __INITIAL_STATE__ with depth (16) and node-count (200,000) caps.
    Extracts review records, first matched JSON path, product_name, product_image, and
    verified total_reviews_on_site (only when explicitly confirmed as reviewCount, not ratingCount).
    """
    reviews = []
    first_json_path = None
    product_image = None
    product_name = None
    total_reviews_on_site = None
    nodes_visited = 0
    seen_texts = set()

    def _walk(obj, path="$", depth=0):
        nonlocal first_json_path, product_image, product_name, total_reviews_on_site, nodes_visited
        if depth > MAX_JSON_DEPTH or nodes_visited >= MAX_JSON_NODES:
            return
        nodes_visited += 1

        if isinstance(obj, dict):
            keys_lower = {str(k).lower(): k for k in obj.keys()}

            # 1. Confirm total_reviews_on_site ONLY if explicitly reviewCount (distinguished from ratingCount)
            if total_reviews_on_site is None:
                rc_key = keys_lower.get("totalreviewcount") or keys_lower.get("reviewcount")
                if rc_key is not None and isinstance(obj.get(rc_key), int) and not isinstance(obj.get(rc_key), bool):
                    # Confirm this is a review count (either explicitly totalReviewCount or paired with ratingCount)
                    if rc_key.lower() == "totalreviewcount" or "ratingcount" in keys_lower:
                        if obj[rc_key] >= 0:
                            total_reviews_on_site = obj[rc_key]

            # 2. Extract product_image from Flipkart image URLs (https + Flipkart domain only)
            if product_image is None:
                for img_k in ("imageurl", "url", "src"):
                    orig_k = keys_lower.get(img_k)
                    if orig_k and isinstance(obj.get(orig_k), str):
                        candidate = is_valid_flipkart_image_url(obj[orig_k])
                        if candidate:
                            product_image = candidate
                            break

            # 3. Extract product title if present in product/header metadata
            if product_name is None and not _is_excluded_object(set(keys_lower.keys())):
                for title_k in ("producttitle", "supertitle"):
                    orig_tk = keys_lower.get(title_k)
                    if orig_tk and isinstance(obj.get(orig_tk), str) and len(obj[orig_tk].strip()) > 3:
                        product_name = obj[orig_tk].strip()
                        break

            # 4. Detect review-like object: requires review text AND (rating OR author), excluding Q&A/spec/seller
            if not _is_excluded_object(set(keys_lower.keys())):
                text_val = None
                for tk in ("reviewtext", "text", "body", "comment"):
                    orig_k = keys_lower.get(tk)
                    if orig_k and isinstance(obj.get(orig_k), str) and obj[orig_k].strip():
                        text_val = obj[orig_k].strip()
                        break

                rating_raw = obj.get(keys_lower["rating"]) if "rating" in keys_lower else (
                    obj.get(keys_lower["stars"]) if "stars" in keys_lower else None
                )
                author_raw = None
                for ak in ("author", "reviewer", "username", "authorname"):
                    if ak in keys_lower and isinstance(obj.get(keys_lower[ak]), str) and obj[keys_lower[ak]].strip():
                        author_raw = obj[keys_lower[ak]].strip()
                        break

                if text_val and (rating_raw is not None or author_raw is not None):
                    title_val = None
                    for ttk in ("title", "reviewtitle", "heading"):
                        if ttk in keys_lower and isinstance(obj.get(keys_lower[ttk]), str):
                            title_val = obj[keys_lower[ttk]].strip()
                            break

                    full_text = _join_title_and_body(title_val, text_val)
                    norm_key = re.sub(r"\s+", " ", full_text.lower())
                    if len(full_text) >= 10 and norm_key not in seen_texts:
                        seen_texts.add(norm_key)
                        if first_json_path is None:
                            first_json_path = path

                        date_raw_val = None
                        for dk in ("created", "date", "reviewdate", "timestamp"):
                            if dk in keys_lower and obj.get(keys_lower[dk]) is not None:
                                date_raw_val = obj[keys_lower[dk]]
                                break
                        date_raw, date_parsed = parse_exact_date(date_raw_val)

                        reviews.append(normalize_review({
                            "review_text": full_text,
                            "rating": parse_rating(rating_raw),
                            "author": hash_author(author_raw),
                            "date": date_raw,
                            "date_raw": date_raw,
                            "date_parsed": date_parsed,
                            "verified": _is_certified_buyer(obj),
                            "helpful_votes": _extract_helpful_votes(obj),
                            "source": "Live Scraped - Flipkart",
                            "product_id": product_id,
                            "product_url": product_url,
                        }))
                        return

            for k, v in obj.items():
                if nodes_visited >= MAX_JSON_NODES:
                    break
                _walk(v, f"{path}.{k}", depth + 1)

        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                if nodes_visited >= MAX_JSON_NODES:
                    break
                _walk(item, f"{path}[{i}]", depth + 1)

    _walk(state_data)
    return {
        "reviews": reviews,
        "json_path": first_json_path,
        "product_name": product_name,
        "product_image": product_image,
        "total_reviews_on_site": total_reviews_on_site,
        "nodes_visited": nodes_visited,
    }


def _extract_flipkart_product_id(url):
    m = re.search(r"/(?:p|product-reviews)/(itm[a-zA-Z0-9]+)", url or "")
    return m.group(1) if m else None


def _is_flipkart_bot_block(resp):
    if resp.status_code in (403, 429, 503):
        return True, f"Access blocked by Flipkart anti-bot protections (HTTP {resp.status_code})."
    lower = (resp.text or "")[:15000].lower()
    if "access denied" in lower or "captcha" in lower or "are you a human" in lower:
        return True, "Flipkart anti-bot challenge or CAPTCHA encountered."
    return False, None


def _scrape_flipkart_static_dom(html_text, url, product_id):
    """Fallback static DOM parser for legacy/simple HTML fixtures."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_text, "html.parser")
    review_blocks = soup.select("div.col.EPCmJX, div._27M-vq, div.t-ZTKy")
    reviews = []
    for block in review_blocks[:30]:
        text_tag = block.find("p") or block.find("div", {"class": lambda c: c and "t-ZTKy" in (c or "")})
        if not text_tag or not text_tag.get_text(strip=True):
            continue
        review_text = text_tag.get_text(separator=" ", strip=True)
        if len(review_text) < 15:
            continue
        rating_tag = block.find("div", {"class": lambda c: c and "XQDdHH" in (c or "")})
        rating = parse_rating(rating_tag.get_text(strip=True)) if rating_tag else None
        ver_tag = block.find(string=re.compile(r"certified buyer|verified purchase", re.IGNORECASE))
        verified = True if ver_tag else None
        reviews.append(normalize_review({
            "review_text": review_text,
            "rating": rating,
            "author": None,
            "date": None,
            "verified": verified,
            "source": "Live Scraped - Flipkart",
            "product_id": product_id,
            "product_url": url,
        }))
    return reviews


def scrape_flipkart_reviews(url, fetch_fn, max_pages=DEFAULT_MAX_PAGES, page_delay=1.2):
    """
    Scrapes real customer reviews from Flipkart across up to max_pages (hard cap 5).
    Returns:
        tuple: (reviews: list[dict], error_reason: str | None, meta: dict)
    """
    capped_pages = min(max(1, int(max_pages)), HARD_MAX_PAGES)
    product_id = _extract_flipkart_product_id(url)

    all_reviews = []
    seen_norm = set()
    meta = {
        "product_name": None,
        "product_image": None,
        "total_reviews_on_site": None,
        "pages_fetched": 0,
        "json_path": None,
        "partial_note": None,
    }
    last_error = None

    for page_num in range(1, capped_pages + 1):
        if page_num > 1 and page_delay > 0:
            time.sleep(page_delay)

        page_url = build_flipkart_reviews_url(url, page=page_num)
        resp, err = fetch_fn(page_url, timeout=12)

        if not resp:
            last_error = err or "Unable to connect to Flipkart server."
            logger.warning("Flipkart page %d fetch failed for %s: %s", page_num, page_url, last_error)
            if all_reviews:
                meta["partial_note"] = f"Stopped after page {page_num - 1} due to fetch failure on page {page_num}."
                break
            return [], last_error, meta

        blocked, block_msg = _is_flipkart_bot_block(resp)
        if blocked:
            logger.warning("Flipkart page %d blocked (HTTP %d) on %s", page_num, resp.status_code, page_url)
            if all_reviews:
                meta["partial_note"] = f"Stopped after page {page_num - 1} due to anti-bot block on page {page_num}."
                break
            return [], block_msg, meta

        if resp.status_code != 200:
            last_error = f"Flipkart returned HTTP error status {resp.status_code}."
            logger.warning("Flipkart page %d HTTP %d on %s", page_num, resp.status_code, page_url)
            if all_reviews:
                meta["partial_note"] = f"Stopped after page {page_num - 1} (page {page_num} returned HTTP {resp.status_code})."
                break
            return [], last_error, meta

        meta["pages_fetched"] += 1
        state_data, state_err = extract_initial_state_json(resp.text)

        page_reviews = []
        json_path = None
        if state_data is not None:
            parsed = parse_flipkart_state(state_data, product_id=product_id, product_url=url)
            page_reviews = parsed["reviews"]
            json_path = parsed["json_path"]
            if meta["json_path"] is None and json_path:
                meta["json_path"] = json_path
            if meta["product_name"] is None and parsed["product_name"]:
                meta["product_name"] = parsed["product_name"]
            if meta["product_image"] is None and parsed["product_image"]:
                meta["product_image"] = parsed["product_image"]
            if meta["total_reviews_on_site"] is None and parsed["total_reviews_on_site"] is not None:
                meta["total_reviews_on_site"] = parsed["total_reviews_on_site"]
        else:
            # Fallback to static DOM selectors if __INITIAL_STATE__ is absent
            page_reviews = _scrape_flipkart_static_dom(resp.text, url, product_id)

        logger.info(
            "Flipkart page %d: HTTP %d, reviews_found=%d, json_path=%s",
            page_num, resp.status_code, len(page_reviews), json_path or "static_dom/none"
        )

        if not page_reviews:
            if page_num == 1:
                if state_err and "not found" in state_err:
                    return [], "Page loaded successfully, but zero review elements were found in Flipkart HTML. Reviews may require dynamic JavaScript rendering.", meta
                if state_err:
                    return [], f"Page loaded, but Flipkart review state could not be parsed ({state_err}). Reviews require dynamic JavaScript rendering.", meta
                return [], "Page loaded successfully, but zero review elements were found in Flipkart state. Content requires dynamic JavaScript rendering.", meta
            break  # No more reviews on later page

        # Deduplicate across pages and stop early if repeated page yields 0 new reviews
        new_added = 0
        for rev in page_reviews:
            norm = re.sub(r"\s+", " ", (rev.get("review_text") or "").strip().lower())
            if norm and norm not in seen_norm:
                seen_norm.add(norm)
                all_reviews.append(rev)
                new_added += 1

        if new_added == 0:
            logger.info("Flipkart page %d yielded 0 new reviews (repeated page); stopping pagination.", page_num)
            break

    if not all_reviews:
        return [], last_error or "Page loaded successfully, but zero review elements were found in Flipkart HTML.", meta

    return all_reviews, None, meta
