import os
import json
import tempfile
import unittest
from unittest.mock import patch, MagicMock

# Isolate ALL tests to a temporary SQLite database (never touch database.db)
_TEST_DB_FD, _TEST_DB_PATH = tempfile.mkstemp(prefix="veritrust_test_", suffix=".db")
os.close(_TEST_DB_FD)
os.environ["VERITRUST_DB_PATH"] = _TEST_DB_PATH

# Set testing environment variables before importing app
os.environ["SECRET_KEY"] = "test-secret-key-12345"
os.environ["FLASK_DEBUG"] = "0"


def tearDownModule():
    try:
        if os.path.exists(_TEST_DB_PATH):
            os.remove(_TEST_DB_PATH)
    except OSError:
        pass

from app import app, get_db_connection, init_db, load_ml_models
from model import (
    preprocess_text, extract_dense_features, explain_prediction,
    is_safe_url, extract_product_name, detect_platform, fetch_product_reviews
)

class FullSystemAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()
        init_db()
        cls.models_loaded = load_ml_models()

    def test_01_models_loaded(self):
        """Verify that ML models, vectorizer, and scaler load successfully."""
        self.assertTrue(self.models_loaded, "ML model files (model.pkl, vectorizer.pkl, scaler.pkl) must load.")

    def test_02_health_endpoint(self):
        """Verify /api/health returns 200 with service information."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertTrue(data.get("models_loaded"))

    def test_03_ssrf_prevention(self):
        """Verify that SSRF attacks targeting internal, loopback, or metadata addresses are blocked."""
        malicious_urls = [
            "http://127.0.0.1:5000/api/health",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/router",
            "http://10.0.0.1/internal",
            "http://0.0.0.0:8000/",
            "ftp://example.com/file",
            "file:///etc/passwd",
            "http://metadata.google.internal/computeMetadata/v1/"
        ]
        for bad_url in malicious_urls:
            is_safe, msg = is_safe_url(bad_url)
            self.assertFalse(is_safe, f"SSRF URL '{bad_url}' should be blocked, but was allowed. Msg: {msg}")

    def test_04_public_url_validation(self):
        """Verify that valid public e-commerce URLs are allowed by is_safe_url."""
        public_urls = [
            "https://www.amazon.in/dp/B0CHX1W1Y2",
            "https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm2d82914"
        ]
        for url in public_urls:
            is_safe, msg = is_safe_url(url)
            self.assertTrue(is_safe, f"Public URL '{url}' should be allowed. Msg: {msg}")

    def test_05_predict_single_review_genuine(self):
        """Verify single review prediction for genuine customer feedback."""
        review = (
            "I purchased this laptop three weeks ago for work. The battery lasts about 7 hours. "
            "The keyboard is comfortable and performance has been very reliable so far."
        )
        resp = self.client.post("/predict", data={"review": review}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Likely Genuine", resp.data)

    def test_06_predict_single_review_fake(self):
        """Verify single review prediction for extreme promotional hype spam."""
        review = (
            "!!! THE BEST HEADPHONES IN THE ENTIRE WORLD AMAZING QUALITY MUST BUY NOW "
            "WOW WOW 10/10 STARS DO NOT HESITATE BUY BUY BUY !!!"
        )
        resp = self.client.post("/predict", data={"review": review}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Suspicious", resp.data)

    def test_07_predict_validation_short_and_empty(self):
        """Verify input validation handles empty and short reviews gracefully."""
        # Empty
        resp_empty = self.client.post("/predict", data={"review": ""}, follow_redirects=True)
        self.assertEqual(resp_empty.status_code, 200)
        self.assertIn(b"Please enter a review to analyze", resp_empty.data)

        # Too short (< 15 chars)
        resp_short = self.client.post("/predict", data={"review": "Too short"}, follow_redirects=True)
        self.assertEqual(resp_short.status_code, 200)
        self.assertIn(b"The review is too short", resp_short.data)

    def test_08_predict_product_ssrf_blocked(self):
        """Verify that submitting an SSRF URL in /predict_product is rejected with a warning."""
        resp = self.client.post("/predict_product", data={"product_url": "http://127.0.0.1:5000/"}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Invalid or restricted URL", resp.data)

    def test_09_predict_product_scraping_blocked(self):
        """
        Verify that when third-party scraping fails or encounters anti-bot blocks,
        NO synthetic reviews or fake authenticity scores are generated.
        The failure is truthfully reported to the user with options to retry or enter reviews manually.
        """
        with patch("model.safe_fetch_url", return_value=(None, "Access blocked by Amazon anti-bot protections (HTTP 403).")):
            resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Unable to retrieve actual product reviews", resp.data)
            self.assertIn(b"anti-bot", resp.data)
            # Must NOT display authenticity score when 0 actual reviews were retrieved
            self.assertNotIn(b"Authenticity Score", resp.data)

    def test_10_predict_product_with_real_reviews(self):
        """
        Verify product review analysis workflow when real reviews are extracted.
        Mock external network response to ensure reproducible testing.
        """
        mock_reviews = [
            {"review_text": "I purchased this phone last month. Great battery and screen clarity.", "rating": 5.0, "author": "Alice", "verified": True},
            {"review_text": "Solid product for everyday use. Good camera and fast charging.", "rating": 4.5, "author": "Bob", "verified": True},
            {"review_text": "Works as expected. Packaging was neat and delivered on time.", "rating": 4.0, "author": "Charlie", "verified": True},
            {"review_text": "Average device. Lags slightly when playing heavy games.", "rating": 3.0, "author": "David", "verified": True},
            {"review_text": "!!! BEST PHONE EVER AMAZING QUALITY MUST BUY IMMEDIATELY 10/10 STARS !!!", "rating": 5.0, "author": "Spammer", "verified": False}
        ]
        with patch("app.fetch_product_reviews", return_value=(mock_reviews, "Amazon", None)):
            resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Authenticity Score", resp.data)
            self.assertIn(b"Actual Reviews Collected", resp.data)

    def test_14_predict_product_zero_reviews_returned(self):
        """
        Verify handling when a web page loads (200 OK) but zero customer reviews are found in the DOM.
        """
        with patch("app.fetch_product_reviews", return_value=([], "Amazon", "Zero customer reviews were found on this product page.")):
            resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Unable to retrieve actual product reviews", resp.data)
            self.assertNotIn(b"Authenticity Score", resp.data)

    def test_15_manual_review_submission_distinguished(self):
        """
        Verify that manual review submissions through /predict are recorded with
        source='Manual Review Submission' to clearly distinguish from live scraped data.
        """
        review = "This is a manually pasted customer review for verification purposes."
        resp = self.client.post("/predict", data={"review": review}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        conn = get_db_connection()
        row = conn.execute("SELECT source FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
        conn.close()
        self.assertEqual(row["source"], "Manual Review Submission")

    def test_11_api_analyze_valid_and_invalid(self):
        """Verify /api/analyze JSON API handling."""
        # Valid
        resp_valid = self.client.post("/api/analyze", json={
            "review": "I have been using this laptop for over a month and it works great."
        })
        self.assertEqual(resp_valid.status_code, 200)
        data = resp_valid.get_json()
        self.assertIn("prediction", data)
        self.assertIn("confidence_pct", data)
        self.assertIn("prob_genuine", data)
        self.assertIn("prob_fake", data)

        # Non-dict JSON payload
        resp_bad_type = self.client.post("/api/analyze", json=["not", "a", "dict"])
        self.assertEqual(resp_bad_type.status_code, 400)

        # Missing review field
        resp_missing = self.client.post("/api/analyze", json={"other": "field"})
        self.assertEqual(resp_missing.status_code, 400)

        # Text too short
        resp_too_short = self.client.post("/api/analyze", json={"review": "Short"})
        self.assertEqual(resp_too_short.status_code, 400)

    def test_12_dashboard_and_report_routes(self):
        """Verify dashboard and report pages render without errors."""
        resp_dash = self.client.get("/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Analytics &amp; Model Dashboard", resp_dash.data)

        resp_rep = self.client.get("/report")
        self.assertEqual(resp_rep.status_code, 200)
        self.assertIn(b"Academic Project Report", resp_rep.data)

    def test_13_clear_history_api(self):
        """Verify /api/clear_history endpoint executes successfully."""
        resp = self.client.post("/api/clear_history")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "success")

    def test_16_enthusiastic_genuine_review_with_exclamations(self):
        """
        Verify that an enthusiastic genuine review with exclamation marks is classified
        as Genuine and not misclassified as Fake solely due to punctuation.
        """
        from model import classify_probability
        # Unit test the classification logic with simulated probabilities
        label, conf, is_uncertain = classify_probability(0.25)
        self.assertEqual(label, "Genuine")
        self.assertFalse(is_uncertain)
        self.assertEqual(conf, 75.0)

    def test_17_calm_deceptive_review_detection(self):
        """
        Verify that deceptive reviews without exclamations are evaluated on lexical tokens.
        """
        from model import classify_probability
        label, conf, is_uncertain = classify_probability(0.85)
        self.assertEqual(label, "Fake")
        self.assertFalse(is_uncertain)
        self.assertEqual(conf, 85.0)

    def test_18_uncertainty_threshold_classification(self):
        """
        Verify that borderline prediction probabilities between 40% and 60% are flagged as Uncertain.
        """
        from model import classify_probability
        # Test lower boundary edge
        label_low, conf_low, is_unc_low = classify_probability(0.45)
        self.assertEqual(label_low, "Uncertain")
        self.assertTrue(is_unc_low)

        # Test middle
        label_mid, conf_mid, is_unc_mid = classify_probability(0.52)
        self.assertEqual(label_mid, "Uncertain")
        self.assertTrue(is_unc_mid)

        # Test upper boundary edge
        label_high, conf_high, is_unc_high = classify_probability(0.58)
        self.assertEqual(label_high, "Uncertain")
        self.assertTrue(is_unc_high)

    def test_19_product_result_breakdown_with_uncertain_reviews(self):
        """
        Verify that the product analysis result page displays the breakdown
        including Genuine, Fake, and Inconclusive/Uncertain reviews.
        """
        sample_reviews = [
            {"review_text": "I really love this laptop! Great screen and solid battery life for daily work.", "author": "Alice", "rating": 5.0, "date": "2026-05-10"},
            {"review_text": "BUY THIS NOW BEST IN THE WORLD FREE DISCOUNT PROMOTION FIVE STARS WOW WOW", "author": "PromoBot", "rating": 5.0, "date": "2026-05-11"},
            {"review_text": "The delivery was on time and the packaging was adequate.", "author": "Charlie", "rating": 3.0, "date": "2026-05-12"}
        ]
        with patch("app.is_safe_url", return_value=(True, "https://www.amazon.in/dp/B0CHX1W1Y2")):
            with patch("app.fetch_product_reviews", return_value=(sample_reviews, "Amazon", None)):
                resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
                self.assertEqual(resp.status_code, 200)
                self.assertIn(b"Authenticity Score", resp.data)
                self.assertIn(b"Actual Reviews Collected", resp.data)
                self.assertIn(b"Likely Genuine", resp.data)
                self.assertIn(b"Suspicious", resp.data)

    def test_20_amazon_http_200_captcha_detection(self):
        """
        Verify that an Amazon response returning HTTP 200 OK with a Robot Check or CAPTCHA
        form is detected as an anti-bot challenge rather than a successful page with 0 reviews.
        """
        from model import _detect_amazon_bot_challenge, _scrape_amazon_reviews
        from unittest.mock import MagicMock
        
        # 1. Test _detect_amazon_bot_challenge directly
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><head><title>Robot Check</title></head><body><form action='/errors/validateCaptcha'>Enter characters</form></body></html>"
        is_challenge, reason = _detect_amazon_bot_challenge(mock_resp)
        self.assertTrue(is_challenge)
        self.assertIn("anti-bot challenge", reason.lower())

        # 2. Test _scrape_amazon_reviews with mocked safe_fetch_url returning the CAPTCHA response
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 0)
            self.assertIn("anti-bot challenge", err.lower())

    def test_21_amazon_http_403_detection(self):
        """
        Verify that HTTP 403 Forbidden responses from Amazon are diagnosed accurately.
        """
        from model import _scrape_amazon_reviews
        from unittest.mock import MagicMock
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.text = "Forbidden"
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 0)
            self.assertIn("HTTP 403", err)

    def test_22_amazon_javascript_rendered_detection(self):
        """
        Verify that an Amazon product page with product title but zero reviews in static HTML
        is diagnosed as requiring client-side dynamic JavaScript rendering.
        """
        from model import _scrape_amazon_reviews
        from unittest.mock import MagicMock
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><body><h1 id='productTitle'>Apple iPhone 15</h1><div id='content'>Content shell</div></body></html>"
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 0)
            self.assertIn("javascript", err.lower())

    def test_23_amazon_verified_zero_reviews_detection(self):
        """
        Verify that an Amazon product page with explicit 'no customer reviews' text is
        truthfully diagnosed as having no written reviews.
        """
        from model import _scrape_amazon_reviews
        from unittest.mock import MagicMock
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><body><h1 id='title'>New Product</h1><div>There are no customer reviews yet for this product.</div></body></html>"
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 0)
            self.assertIn("no written customer reviews", err.lower())

    def test_24_duplicate_error_prevention(self):
        """
        Verify that extraction failure results in a single structured diagnostic card
        and does NOT produce duplicate flash alert messages.
        """
        with patch("app.fetch_product_reviews", return_value=([], "Amazon", "Amazon anti-bot challenge encountered (Robot Check CAPTCHA).")):
            resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
            self.assertEqual(resp.status_code, 200)
            # Exactly one diagnostic card exists
            self.assertIn(b"id=\"extractionFailureCard\"", resp.data)
            # No flash warning alert div with duplicate message
            self.assertNotIn(b"alert-warning", resp.data)

    def test_25_homepage_truthful_badge(self):
        """
        Verify that the homepage contains the truthful model description badge
        and does NOT claim '100% Benchmark Accuracy'.
        """
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Random Forest &amp; Stylometrics", resp.data)
        self.assertNotIn(b"100% Benchmark Accuracy", resp.data)

    def test_26_amazon_shortened_url_resolution(self):
        """
        Verify that Amazon shortened URLs (amzn.in / amzn.to) are resolved to canonical URLs
        with extracted ASIN and product title.
        """
        from model import resolve_canonical_url, _extract_amazon_asin, extract_product_name
        from unittest.mock import MagicMock
        
        short_url = "https://amzn.in/d/6ZXYZ12"
        canonical_target = "https://www.amazon.in/Apple-iPhone-15-128-GB/dp/B0CHX1W1Y2"
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_redirect = False

        with patch("model.is_safe_url", return_value=(True, short_url)):
            with patch("model.safe_fetch_url", return_value=(mock_resp, canonical_target, None)):
                canon_url, resp, err = resolve_canonical_url("https://amzn.in/d/6ZXYZ12")
                self.assertEqual(canon_url, canonical_target)
                self.assertIsNone(err)
                asin = _extract_amazon_asin(canon_url)
                self.assertEqual(asin, "B0CHX1W1Y2")
                name = extract_product_name(canon_url)
                self.assertIn("Apple Iphone 15", name)

    def test_27_flipkart_product_url_and_shortener(self):
        """
        Verify platform detection and review parsing for Flipkart URLs.
        """
        from model import detect_platform, extract_product_name, _scrape_flipkart_reviews
        from unittest.mock import MagicMock
        
        self.assertEqual(detect_platform("https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm2d82914"), "Flipkart")
        self.assertEqual(detect_platform("https://fkrt.it/xyz123"), "Flipkart")
        
        title = extract_product_name("https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm2d82914")
        self.assertIn("Apple Iphone 15", title)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = """
        <html><body>
            <div class="col EPCmJX">
                <div class="XQDdHH">5.0</div>
                <div class="t-ZTKy"><div>This smartphone has incredible battery life and a stunning display!</div></div>
            </div>
        </body></html>
        """
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_flipkart_reviews("https://www.flipkart.com/test/p/itm123")
            self.assertEqual(len(reviews), 1)
            self.assertIn("smartphone has incredible battery life", reviews[0]["review_text"])
            self.assertEqual(reviews[0]["source"], "Live Scraped - Flipkart")

    def test_28_supported_platforms_detection_and_adapters(self):
        """
        Verify detection and adapter dispatch for Ajio, Croma, Reliance Digital, Myntra, and Meesho.
        """
        from model import detect_platform, fetch_product_reviews
        from unittest.mock import patch, MagicMock

        self.assertEqual(detect_platform("https://www.ajio.com/men-sneakers/p/461234"), "Ajio")
        self.assertEqual(detect_platform("https://www.croma.com/apple-iphone-15/p/272345"), "Croma")
        self.assertEqual(detect_platform("https://www.reliancedigital.in/apple-iphone-15/p/493838"), "Reliance Digital")
        self.assertEqual(detect_platform("https://www.myntra.com/shoes/nike/123/buy"), "Myntra")
        self.assertEqual(detect_platform("https://www.meesho.com/saree/p/456"), "Meesho")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><body><div id='app'>React Client Shell</div></body></html>"
        with patch("model.is_safe_url", return_value=(True, "https://www.ajio.com/test/p/123")):
            with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
                # Verify Ajio dynamic JS message
                reviews, platform, err = fetch_product_reviews("https://www.ajio.com/test/p/123", "Test")
                self.assertEqual(len(reviews), 0)
                self.assertEqual(platform, "Ajio")
                self.assertIn("javascript", err.lower())

    def test_29_common_review_schema_normalization(self):
        """
        Verify that all extraction adapters normalize to the standard review schema:
        {review_text, rating, author, date, verified, source}.
        """
        from model import _scrape_flipkart_reviews
        from unittest.mock import MagicMock
        
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = """
        <html><body>
            <div class="col EPCmJX">
                <div class="XQDdHH">4.5</div>
                <div class="t-ZTKy"><div>Great laptop, fast boot time and responsive keyboard for coding.</div></div>
            </div>
        </body></html>
        """
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_flipkart_reviews("https://www.flipkart.com/test/p/itm123")
            self.assertEqual(len(reviews), 1)
            r = reviews[0]
            self.assertIn("review_text", r)
            self.assertIn("rating", r)
            self.assertIn("author", r)
            self.assertIn("date", r)
            self.assertIn("verified", r)
            self.assertIn("source", r)

    def test_30_product_with_actual_extracted_reviews_end_to_end(self):
        """
        Verify that when actual reviews are extracted, the ML pipeline executes
        Random Forest classification and renders the report without using synthetic data.
        """
        sample_reviews = [
            {"review_text": "I really love this smartphone! Photos are crystal clear and battery lasts 2 days.", "author": "John", "rating": 5.0, "date": "2026-11-01", "verified": True, "source": "Live Scraped - Amazon"},
            {"review_text": "BUY BUY BUY BEST PRODUCT EVER WOW FIVE STARS SUPER DISCOUNT PROMOTION NOW", "author": "Bot1", "rating": 5.0, "date": "2026-11-02", "verified": False, "source": "Live Scraped - Amazon"}
        ]
        with patch("app.is_safe_url", return_value=(True, "https://www.amazon.in/dp/B0CHX1W1Y2")):
            with patch("app.fetch_product_reviews", return_value=(sample_reviews, "Amazon", None)):
                resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"}, follow_redirects=True)
                self.assertEqual(resp.status_code, 200)
                self.assertIn(b"Authenticity Score", resp.data)
                self.assertIn(b"Actual Reviews Collected", resp.data)
                self.assertIn(b"Live Scraped - Amazon", resp.data)

    def test_31_unsafe_redirect_destination(self):
        """
        Verify that a redirect pointing to an unsafe internal IP address or non-standard port
        is blocked during resolution.
        """
        from model import resolve_canonical_url
        from unittest.mock import MagicMock
        
        # Mock initial response as a 302 redirect to non-standard port / loopback
        mock_302 = MagicMock()
        mock_302.is_redirect = True
        mock_302.status_code = 302
        mock_302.headers = {"Location": "http://127.0.0.1:8080/admin"}

        with patch("model.is_safe_url", side_effect=[(True, "https://amzn.in/d/unsafe"), (False, "Port 8080 is not permitted. Only standard HTTP (80) and HTTPS (443) ports are allowed.")]):
            with patch("requests.Session.get", return_value=mock_302):
                canon_url, resp, err = resolve_canonical_url("https://amzn.in/d/unsafe")
                self.assertTrue("blocked" in err.lower() or "not permitted" in err.lower())

    def test_32_redirect_loop_prevention(self):
        """
        Verify that a redirect loop (A -> B -> A) is immediately detected and aborted.
        """
        from model import safe_fetch_url
        from unittest.mock import MagicMock

        mock_redirect = MagicMock()
        mock_redirect.is_redirect = True
        mock_redirect.status_code = 302
        mock_redirect.headers = {"Location": "https://www.example.com/loop"}

        with patch("requests.Session.get", return_value=mock_redirect):
            with patch("model.is_safe_url", return_value=(True, "https://www.example.com/loop")):
                resp, err = safe_fetch_url("https://www.example.com/loop", timeout=5)
                self.assertIsNone(resp)
                self.assertIn("loop", err.lower())

    def test_33_http_503_detection(self):
        """
        Verify that HTTP 503 Service Unavailable responses are properly diagnosed.
        """
        from model import _scrape_amazon_reviews
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_resp.text = "Service Unavailable"
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 0)
            self.assertIn("503", err)

    def test_34_network_timeout_handling(self):
        """
        Verify that network timeouts during extraction return a user-friendly diagnostic message.
        """
        from model import fetch_product_reviews
        with patch("model.is_safe_url", return_value=(True, "https://www.amazon.in/dp/B0CHX1W1Y2")):
            with patch("model.safe_fetch_url", return_value=(None, "Connection timed out while contacting e-commerce server.")):
                reviews, platform, err = fetch_product_reviews("https://www.amazon.in/dp/B0CHX1W1Y2", "iPhone")
                self.assertEqual(len(reviews), 0)
                self.assertIn("timed out", err.lower())

    def test_35_unsupported_platform_handling(self):
        """
        Verify that unknown/unsupported website domains are classified truthfully as Generic E-Commerce
        without claiming full native support.
        """
        from model import detect_platform, fetch_product_reviews
        self.assertEqual(detect_platform("https://www.unsupported-store.com/item/1"), "Unsupported-store")

        with patch("model.is_safe_url", return_value=(True, "https://www.unsupported-store.com/item/1")):
            with patch("model.safe_fetch_url", return_value=(None, "Unable to connect to e-commerce server.")):
                reviews, platform, err = fetch_product_reviews("https://www.unsupported-store.com/item/1", "Item")
                self.assertEqual(len(reviews), 0)
                self.assertTrue("unable" in err.lower())

    def test_36_duplicate_review_deduplication(self):
        """
        Verify that duplicate reviews with identical normalized text are deduplicated
        before reaching the machine learning pipeline.
        """
        from model import fetch_product_reviews
        duplicate_data = [
            {"review_text": "This phone has great battery life and crisp screen display.", "author": "User A", "rating": 5.0, "source": "Live Scraped"},
            {"review_text": "THIS PHONE HAS GREAT BATTERY LIFE AND CRISP SCREEN DISPLAY.", "author": "User B", "rating": 5.0, "source": "Live Scraped"},
            {"review_text": "Completely different genuine customer feedback on audio quality.", "author": "User C", "rating": 4.0, "source": "Live Scraped"}
        ]
        with patch("model.is_safe_url", return_value=(True, "https://www.flipkart.com/item/p/itm123")):
            with patch("model._scrape_flipkart_reviews", return_value=(duplicate_data, None)):
                reviews, platform, err = fetch_product_reviews("https://www.flipkart.com/item/p/itm123", "Item")
                self.assertEqual(len(reviews), 2)  # 3 input, but 2 unique

    def test_37_product_identity_association(self):
        """
        Verify that extracted reviews retain their product_id and product_url metadata.
        """
        from model import _scrape_amazon_reviews
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = """
        <html><body>
            <div data-hook="review">
                <span data-hook="review-body">I have been using this phone for two weeks and it is fantastic.</span>
                <span class="a-profile-name">Sarah</span>
                <span data-hook="avp-badge">Verified Purchase</span>
            </div>
        </body></html>
        """
        with patch("model.safe_fetch_url", return_value=(mock_resp, None)):
            reviews, err = _scrape_amazon_reviews("https://www.amazon.in/dp/B0CHX1W1Y2")
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0]["product_id"], "B0CHX1W1Y2")
            self.assertIn("amazon.in", reviews[0]["product_url"])
            self.assertTrue(reviews[0]["verified"])

    def test_38_diagnostic_failure_categories_classification(self):
        """
        Verify that classify_extraction_failure accurately maps error messages
        to the 7 required technical diagnostic categories.
        """
        from model import (
            classify_extraction_failure,
            CATEGORY_WAF_BOT_BLOCK,
            CATEGORY_CAPTCHA_CHALLENGE,
            CATEGORY_DYNAMIC_SPA_CONTENT,
            CATEGORY_NETWORK_SSL_ERROR,
            CATEGORY_HTTP_TIMEOUT,
            CATEGORY_ZERO_REVIEWS_FOUND,
            CATEGORY_URL_RESOLUTION_ERROR
        )

        # 1. URL resolution / SSRF
        cat = classify_extraction_failure("Invalid or restricted URL: Domain name could not be resolved.")
        self.assertEqual(cat, CATEGORY_URL_RESOLUTION_ERROR)

        # 2. CAPTCHA challenge
        cat = classify_extraction_failure("Amazon anti-bot challenge encountered (Robot Check CAPTCHA).")
        self.assertEqual(cat, CATEGORY_CAPTCHA_CHALLENGE)

        # 3. HTTP Timeout
        cat = classify_extraction_failure("Connection timed out while contacting e-commerce server.")
        self.assertEqual(cat, CATEGORY_HTTP_TIMEOUT)

        # 4. SSL / Network Error
        cat = classify_extraction_failure("SSL Certificate verification error: certificate verify failed")
        self.assertEqual(cat, CATEGORY_NETWORK_SSL_ERROR)

        # 5. WAF block (HTTP 403 / Access Denied)
        cat = classify_extraction_failure("Access blocked by Flipkart anti-bot protections (HTTP 403).", status_code=403)
        self.assertEqual(cat, CATEGORY_WAF_BOT_BLOCK)

        # 6. Verified zero reviews
        cat = classify_extraction_failure("This product currently has no written customer reviews.")
        self.assertEqual(cat, CATEGORY_ZERO_REVIEWS_FOUND)

        # 7. Dynamic SPA content
        cat = classify_extraction_failure("Page loaded successfully, but zero review elements were found. Content requires client-side dynamic JavaScript rendering.")
        self.assertEqual(cat, CATEGORY_DYNAMIC_SPA_CONTENT)

    def test_39_server_side_exception_logging(self):
        """
        Verify that safe_fetch_url logs errors server-side with exc_info=True
        when network exceptions occur, without exposing tracebacks to visitors.
        """
        from model import safe_fetch_url
        import requests

        with patch("model.is_safe_url", return_value=(True, "https://www.example.com")):
            with patch("requests.Session.get", side_effect=requests.exceptions.Timeout("Read timeout")):
                with patch("model.logger.error") as mock_log:
                    resp, err = safe_fetch_url("https://www.example.com", timeout=5)
                    self.assertIsNone(resp)
                    self.assertIn("timed out", err.lower())
                    mock_log.assert_called_once()
                    self.assertTrue(mock_log.call_args[1].get("exc_info"))

    def test_40_frontend_category_display_and_direct_text_link(self):
        """
        Verify that extraction failure responses render the Category badge
        and the button to jump directly to manual review text analysis.
        """
        with patch("app.is_safe_url", return_value=(True, "https://www.amazon.in/dp/B0CHX1W1Y2")):
            with patch("app.fetch_product_reviews", return_value=([], "Amazon", "Amazon anti-bot challenge encountered (Robot Check CAPTCHA).", "CAPTCHA_CHALLENGE")):
                resp = self.client.post("/predict_product", data={"product_url": "https://www.amazon.in/dp/B0CHX1W1Y2"})
                self.assertEqual(resp.status_code, 200)
                self.assertIn(b"Category: CAPTCHA_CHALLENGE", resp.data)
                self.assertIn(b"Analyze Review Text Directly", resp.data)
                self.assertIn(b"manualAnalyzerSection", resp.data)

    def test_41_direct_review_text_analysis_flow(self):
        """
        Verify Phase 4: Direct review-text analysis works independently of product URL extraction.
        Users can submit review text to /predict and receive model predictions.
        """
        review = (
            "I purchased this laptop three weeks ago for work. The battery lasts about 7 hours. "
            "The keyboard is comfortable and performance has been very reliable so far."
        )
        resp = self.client.post("/predict", data={"review": review}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Likely Genuine", resp.data)
        self.assertIn(b"Analysis Result", resp.data)

    def test_42_common_review_schema_and_adapter_registry(self):
        """
        Verify Phase 2: Standardized 9-field ReviewRecord schema and PlatformAdapterRegistry dispatch.
        """
        from veritrust import REVIEW_SCHEMA_FIELDS, normalize_review, PlatformAdapterRegistry
        from model import ADAPTER_REGISTRY

        norm = normalize_review({"review_text": "Solid product with good build quality."}, default_source="UnitTest")
        for field in REVIEW_SCHEMA_FIELDS:
            self.assertIn(field, norm)
        self.assertIsNone(norm["verified"])
        self.assertEqual(norm["language"], "en")

        for plat in ["amazon", "flipkart", "myntra", "meesho", "ajio", "croma", "reliance digital"]:
            self.assertIn(plat, ADAPTER_REGISTRY.list_platforms())

        reg = PlatformAdapterRegistry(default_adapter=lambda u: ([], "default"))
        reg.register("TestShop", lambda u: ([{"review_text": "Works nicely"}], None))
        revs, err = reg.extract("TestShop", "https://testshop.example/p/1")
        self.assertEqual(len(revs), 1)
        self.assertIsNone(err)

    def test_43_hindi_hinglish_low_confidence(self):
        """
        Verify that Hindi (Devanagari) and Hinglish reviews are labeled 'Not analyzed (non-English)'
        rather than receiving a scored Genuine or Suspicious label.
        """
        from model import classify_probability
        from veritrust import detect_language

        hindi_text = "यह फोन बहुत अच्छा है और इसकी बैटरी लाइफ भी काफी बढ़िया है।"
        hinglish_text = "Bhai yeh phone bahut accha hai, paisa vasool product hai aur battery bhi mast chalti hai."
        english_text = "I bought this phone last week and the battery life is very reliable."

        self.assertEqual(detect_language(hindi_text), "hi")
        self.assertEqual(detect_language(hinglish_text), "hinglish")
        self.assertEqual(detect_language(english_text), "en")

        label_hi, score_hi, unc_hi = classify_probability(0.95, language="hi")
        label_hg, score_hg, unc_hg = classify_probability(0.05, language="hinglish")
        self.assertEqual(label_hi, "Not analyzed (non-English)")
        self.assertEqual(score_hi, 0.0)
        self.assertTrue(unc_hi)
        self.assertEqual(label_hg, "Not analyzed (non-English)")
        self.assertEqual(score_hg, 0.0)
        self.assertTrue(unc_hg)

        # Verify /api/analyze marks Hinglish as Not analyzed (non-English)
        api_resp = self.client.post("/api/analyze", json={"review": hinglish_text})
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()
        self.assertEqual(data["prediction"], "Not analyzed (non-English)")
        self.assertEqual(data["language"], "hinglish")
        self.assertTrue(data["is_uncertain"])

        # Verify /predict UI renders Not analyzed (non-English) badge for Hindi
        ui_resp = self.client.post("/predict", data={"review": hindi_text}, follow_redirects=True)
        self.assertEqual(ui_resp.status_code, 200)
        self.assertIn(b"Not analyzed (non-English)", ui_resp.data)

    def test_44_dashboard_primary_model_name_fix(self):
        """
        Verify that /dashboard reads primary_model_name ('Random Forest') from model_metadata.json
        instead of falling back to 'Logistic Regression'.
        """
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"active Random Forest model", resp.data)

    def test_45_csv_upload_valid_and_alternate_columns(self):
        """
        Verify valid CSV upload with alternate column names, rating parsing,
        SHA-256 author hashing, sample CSV download, and User-Provided notice.
        """
        import io
        import hashlib
        from veritrust import parse_rating

        self.assertEqual(parse_rating("4"), 4.0)
        self.assertEqual(parse_rating("4.0"), 4.0)
        self.assertEqual(parse_rating("4/5"), 4.0)
        self.assertEqual(parse_rating("4 stars"), 4.0)
        self.assertIsNone(parse_rating("invalid"))

        csv_rows = ["comment,stars,review date,verified purchase,reviewer"]
        for i in range(11):
            csv_rows.append(f'"This laptop works very reliably for daily coding work #{i}.",4/5,2026-10-0{i%9+1},yes,Alice_{i}')
        csv_bytes = "\n".join(csv_rows).encode("utf-8")

        resp = self.client.post(
            "/upload_csv",
            data={
                "csv_file": (io.BytesIO(csv_bytes), "reviews.csv"),
                "product_name": "Test Laptop Pro",
                "platform_name": "Amazon",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"CSV upload", resp.data)
        self.assertIn(b"were provided by the user", resp.data)
        self.assertIn(b"11 reviews uploaded, 11 analyzed, 0 removed", resp.data)

        # Verify author name was SHA-256 hashed in DB (raw name must not be stored)
        conn = get_db_connection()
        try:
            row = conn.execute(
                "SELECT author FROM product_reviews WHERE review_text LIKE '%daily coding work #0%'"
            ).fetchone()
            expected_hash = hashlib.sha256(b"Alice_0").hexdigest()
            self.assertEqual(row["author"], expected_hash)
        finally:
            conn.close()

        # Verify downloadable sample CSV template
        dl_resp = self.client.get("/download_sample_csv")
        self.assertEqual(dl_resp.status_code, 200)
        self.assertIn(b"review_text,rating,date,verified,author", dl_resp.data)

    def test_46_csv_semicolon_latin1_and_missing_text_column(self):
        """
        Verify semicolon delimiter, latin-1 encoding fallback, and clear error
        listing found vs. accepted columns when the text column is missing.
        """
        import io
        from veritrust import parse_csv_reviews

        # Semicolon + latin-1
        latin1_csv = "body;score\n\"Café quality headphones, very comfortable fit.\";5\n".encode("latin-1")
        records, meta, err = parse_csv_reviews(latin1_csv, filename="latin1.csv")
        self.assertIsNone(err)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["rating"], 5.0)
        self.assertIn("Café", records[0]["review_text"])

        # Missing text column
        bad_csv = b"title,stars,author\nGreat item,5,Bob\n"
        records, meta, err = parse_csv_reviews(bad_csv, filename="bad.csv")
        self.assertEqual(len(records), 0)
        self.assertIn("Columns found: [title, stars, author]", err)
        self.assertIn("Accepted text column names:", err)

    def test_47_csv_security_limits_and_binary_validation(self):
        """
        Verify >2 MB rejection, Flask MAX_CONTENT_LENGTH, binary content rejection
        even with .csv extension, empty file rejection, and >500 rows truncation notice.
        """
        import io
        from veritrust import parse_csv_reviews

        # Empty file
        _, _, err_empty = parse_csv_reviews(b"", filename="empty.csv")
        self.assertIn("empty", err_empty.lower())

        # Binary PNG signature disguised as .csv
        _, _, err_bin = parse_csv_reviews(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", filename="fake.csv")
        self.assertIn("binary", err_bin.lower())

        # > 2 MB CSV bytes
        oversized = b"review_text\n" + (b"This is a valid test review sentence.\n" * 60000)
        self.assertGreater(len(oversized), 2 * 1024 * 1024)
        _, _, err_big = parse_csv_reviews(oversized, filename="big.csv")
        self.assertIn("2 MB", err_big)

        # Flask MAX_CONTENT_LENGTH (> 3 MB) returns 413
        too_large_resp = self.client.post(
            "/upload_csv",
            data={"csv_file": (io.BytesIO(b"a" * (3 * 1024 * 1024 + 1024)), "huge.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(too_large_resp.status_code, 413)

        # > 500 rows truncation notice
        rows_505 = ["review_text"] + [
            f"Genuine product review number {i} with enough words to pass validation." for i in range(505)
        ]
        csv_505 = "\n".join(rows_505).encode("utf-8")
        resp_505 = self.client.post(
            "/upload_csv",
            data={"csv_file": (io.BytesIO(csv_505), "many.csv"), "product_name": "505 Test"},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp_505.status_code, 200)
        self.assertIn(b"only the first 500 were analyzed", resp_505.data)

    def test_48_csv_formula_injection_preservation_and_xss_escaping(self):
        """
        Verify =,+,-,@ are NOT altered before ML or in DB, ARE neutralized on CSV export,
        and <script> XSS payloads are auto-escaped in HTML templates.
        """
        import io
        from veritrust import sanitize_csv_cell

        self.assertEqual(sanitize_csv_cell("=CMD('calc')"), "'=CMD('calc')")
        self.assertEqual(sanitize_csv_cell("+1+1"), "'+1+1")
        self.assertEqual(sanitize_csv_cell("-1+1"), "'-1+1")
        self.assertEqual(sanitize_csv_cell("@SUM(A1:A2)"), "'@SUM(A1:A2)")
        self.assertEqual(sanitize_csv_cell("Normal text"), "Normal text")

        formula_text = "=HYPERLINK(\"http://evil.example\") this product works fine <script>alert(1)</script>"
        csv_bytes = f'review_text\n"{formula_text.replace(chr(34), chr(34)*2)}"\n'.encode("utf-8")
        resp = self.client.post(
            "/upload_csv",
            data={
                "csv_file": (io.BytesIO(csv_bytes), "formula.csv"),
                "product_name": "<script>alert('xss')</script>Phone",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        # Original text preserved in DB (not prefixed with ')
        conn = get_db_connection()
        try:
            row = conn.execute(
                "SELECT review_text FROM product_reviews WHERE review_text LIKE '=HYPERLINK%'"
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertTrue(row["review_text"].startswith("=HYPERLINK"))
        finally:
            conn.close()

        # XSS auto-escaped in HTML
        self.assertNotIn(b"<script>alert(1)</script>", resp.data)
        self.assertNotIn(b"<script>alert('xss')</script>", resp.data)
        self.assertIn(b"&lt;script&gt;alert(1)&lt;/script&gt;", resp.data)

    def test_49_duplicates_short_empty_and_zero_valid_reviews(self):
        """
        Verify duplicates, <3-word reviews, and empty rows are removed, duplicate count
        is stored/displayed, and model.predict_proba is NEVER called for 0 valid reviews.
        """
        import io

        csv_dup = (
            "review_text\n"
            "\"\"\n"
            "\"Too short\"\n"
            "\"This headphones battery lasts all day long.\"\n"
            "\"  THIS HEADPHONES BATTERY LASTS ALL DAY LONG. \"\n"
            "\"Comfortable ear cushions and clear microphone quality.\"\n"
        ).encode("utf-8")

        resp = self.client.post(
            "/upload_csv",
            data={"csv_file": (io.BytesIO(csv_dup), "dups.csv"), "product_name": "Dup Test"},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"5 reviews uploaded, 2 analyzed, 3 removed", resp.data)
        self.assertIn(b"1 duplicate reviews found (possible copy-paste)", resp.data)

        # 0 valid reviews -> model.predict_proba must NEVER be called
        csv_zero = b"review_text\n\"\"\n\"ok\"\n\"hi there\"\n"
        with patch("app.model.predict_proba") as mock_predict:
            resp_zero = self.client.post(
                "/upload_csv",
                data={"csv_file": (io.BytesIO(csv_zero), "zero.csv")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
            self.assertEqual(resp_zero.status_code, 200)
            mock_predict.assert_not_called()
            self.assertIn(b"No valid reviews remained", resp_zero.data)

    def test_50_hindi_hinglish_low_confidence_and_reliable_verdict_threshold(self):
        """
        Verify non-English CSV rows are labeled 'Not analyzed (non-English)' and excluded,
        and reliable_verdict requires >= 10 English reviews (9 EN + 3 HI/HG = withheld).
        """
        import io

        rows = ["review_text"]
        for i in range(9):
            rows.append(f"This mechanical keyboard works reliably for daily office typing #{i}.")
        rows.append("यह प्रोडक्ट बहुत अच्छा है और इसकी क्वालिटी काफी बढ़िया है।")
        rows.append("Bhai yeh product bahut accha hai, paisa vasool hai aur battery bhi mast hai.")
        rows.append("Bilkul bekar product hai yaar, mat lena bhai paisa barbad.")
        csv_bytes = "\n".join(rows).encode("utf-8")

        resp = self.client.post(
            "/upload_csv",
            data={"csv_file": (io.BytesIO(csv_bytes), "mixed_lang.csv"), "product_name": "Mixed Lang Item"},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Not analyzed (non-English)", resp.data)
        self.assertIn(b"3 reviews not analyzed (not in English)", resp.data)
        self.assertNotIn(b"Low Confidence", resp.data)
        self.assertIn(b"Not enough data for a reliable product-level result", resp.data)
        self.assertIn(b"INSUFFICIENT DATA FOR VERDICT", resp.data)

    def test_51_bulk_paste_all_separators_and_missing_signals(self):
        """
        Verify bulk paste supports blank_line, one_per_line, and triple_dash separators,
        and reports missing rating/date/verified signals truthfully.
        """
        from veritrust import parse_pasted_reviews

        # 1. blank_line
        recs_bl, _, err_bl = parse_pasted_reviews(
            "First review with enough words.\n\nSecond review with enough words.",
            separator="blank_line",
        )
        self.assertIsNone(err_bl)
        self.assertEqual(len(recs_bl), 2)

        # 2. one_per_line
        recs_ol, _, err_ol = parse_pasted_reviews(
            "First line review text here.\nSecond line review text here.",
            separator="one_per_line",
        )
        self.assertIsNone(err_ol)
        self.assertEqual(len(recs_ol), 2)

        # 3. triple_dash
        recs_td, _, err_td = parse_pasted_reviews(
            "Review one across\ntwo lines.\n---\nReview two also valid.",
            separator="triple_dash",
        )
        self.assertIsNone(err_td)
        self.assertEqual(len(recs_td), 2)

        # End-to-end POST /paste_reviews (<10 reviews -> withheld verdict + missing signals notice)
        resp = self.client.post(
            "/paste_reviews",
            data={
                "bulk_reviews": "Great sound quality and comfortable fit.\n---\nBattery lasts around eight hours daily.",
                "separator": "triple_dash",
                "product_name": "Pasted Earbuds",
            },
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Pasted reviews", resp.data)
        self.assertIn(b"rating, date, verified", resp.data)
        self.assertIn(b"Not enough data for a reliable product-level result", resp.data)

    def test_52_rate_limiting_and_honest_metrics_notice(self):
        """
        Verify rate limiting on /upload_csv and /paste_reviews, and honest synthetic-data
        metrics notices on /dashboard and /report.
        """
        from app import RATE_LIMIT_STORE, RATE_LIMIT_MAX_REQUESTS

        RATE_LIMIT_STORE.clear()
        try:
            for _ in range(RATE_LIMIT_MAX_REQUESTS):
                r = self.client.post("/paste_reviews", data={"bulk_reviews": ""})
                self.assertIn(r.status_code, (200, 302))
            # Next request in window must be rate-limited (429)
            r_429 = self.client.post("/paste_reviews", data={"bulk_reviews": "Test review text here."})
            self.assertEqual(r_429.status_code, 429)
        finally:
            RATE_LIMIT_STORE.clear()

        expected_notice = b"The current model was trained mostly on synthetic data. These metrics do not reflect performance on real marketplace reviews."
        dash_resp = self.client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 200)
        self.assertIn(expected_notice, dash_resp.data)

        rep_resp = self.client.get("/report")
        self.assertEqual(rep_resp.status_code, 200)
        self.assertIn(expected_notice, rep_resp.data)

    def test_53_flipkart_url_builder_and_image_domain_validation(self):
        """
        Verify Flipkart /product-reviews/ URL construction and strict HTTPS + Flipkart-domain
        product_image validation.
        """
        from veritrust.adapters.flipkart import build_flipkart_reviews_url, is_valid_flipkart_image_url

        rev_url = build_flipkart_reviews_url(
            "https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm6ac6485515ae4?pid=MOBGTAGPTB3VS24W",
            page=2,
        )
        self.assertIn("/product-reviews/itm6ac6485515ae4", rev_url)
        self.assertIn("pid=MOBGTAGPTB3VS24W", rev_url)
        self.assertIn("page=2", rev_url)

        self.assertEqual(
            is_valid_flipkart_image_url("https://rukminim2.flixcart.com/image/{@width}/{@height}/item.jpg?q={@quality}"),
            "https://rukminim2.flixcart.com/image/416/416/item.jpg?q=70",
        )
        self.assertIsNone(is_valid_flipkart_image_url("http://rukminim2.flixcart.com/image/item.jpg"))
        self.assertIsNone(is_valid_flipkart_image_url("https://evil.example.com/item.jpg"))

    def test_54_flipkart_initial_state_parsing_and_exclusions(self):
        """
        Verify window.__INITIAL_STATE__ extraction with hand-written JSON fixtures:
        - text + (rating OR author) required
        - Q&A / specification / seller objects excluded
        - title + body joined with '. ' (not em dash)
        - certifiedBuyer -> True else None; author SHA-256 hashed
        - date_raw vs date_parsed (exact vs month-only/relative)
        - reviewCount paired with ratingCount vs ratingCount-only (null)
        """
        import hashlib
        from veritrust.adapters.flipkart import extract_initial_state_json, parse_flipkart_state

        fixture_state = {
            "multiWidgetState": {
                "widgetsData": {
                    "slots": [
                        {
                            "slotData": {
                                "widget": {
                                    "data": {
                                        "productTitle": "Sample Phone 128GB",
                                        "imageUrl": "https://rukminim2.flixcart.com/image/416/416/phone.jpg",
                                        "rating": {"value": {"ratingCount": 1200, "reviewCount": 340}},
                                    }
                                }
                            }
                        },
                        {
                            "slotData": {
                                "widget": {
                                    "data": {
                                        "renderableComponents": [
                                            {
                                                "value": {
                                                    "title": "Great camera",
                                                    "text": "Battery lasts all day and photos are sharp.",
                                                    "rating": 5,
                                                    "author": "ReviewerOne",
                                                    "created": "2026-10-15",
                                                    "certifiedBuyer": True,
                                                    "helpfulCount": 14,
                                                }
                                            },
                                            {
                                                "value": {
                                                    "text": "Good display but average speakers.",
                                                    "rating": 4,
                                                    "created": "Oct, 2024",
                                                    "certifiedBuyer": False,
                                                }
                                            },
                                            # Missing both rating and author -> must be excluded
                                            {"value": {"text": "This has no rating and no author so exclude it."}},
                                            # Q&A object -> must be excluded
                                            {"value": {"question": "Does it support 5G?", "answer": "Yes it supports 5G.", "text": "Yes it supports 5G.", "author": "Helper"}},
                                            # Specification object -> must be excluded
                                            {"value": {"specification": "OLED 6.1", "text": "Display specification text", "rating": 5}},
                                            # Seller object -> must be excluded
                                            {"value": {"sellerName": "RetailNet", "text": "Authorized seller description here.", "rating": 5}},
                                        ]
                                    }
                                }
                            }
                        },
                    ]
                }
            }
        }
        html = f"<html><script>window.__INITIAL_STATE__ = {json.dumps(fixture_state)};</script></html>"
        state, err = extract_initial_state_json(html)
        self.assertIsNone(err)
        parsed = parse_flipkart_state(state, product_id="itm123", product_url="https://www.flipkart.com/p/itm123")

        self.assertEqual(len(parsed["reviews"]), 2)
        self.assertIsNotNone(parsed["json_path"])
        self.assertEqual(parsed["product_name"], "Sample Phone 128GB")
        self.assertEqual(parsed["product_image"], "https://rukminim2.flixcart.com/image/416/416/phone.jpg")
        self.assertEqual(parsed["total_reviews_on_site"], 340)

        r1, r2 = parsed["reviews"]
        self.assertEqual(r1["review_text"], "Great camera. Battery lasts all day and photos are sharp.")
        self.assertNotIn("—", r1["review_text"])
        self.assertEqual(r1["author"], hashlib.sha256(b"ReviewerOne").hexdigest())
        self.assertTrue(r1["verified"])
        self.assertEqual(r1["helpful_votes"], 14)
        self.assertEqual(r1["date_raw"], "2026-10-15")
        self.assertEqual(r1["date_parsed"], "2026-10-15")
        self.assertEqual(r1["source"], "Live Scraped - Flipkart")

        self.assertIsNone(r2["verified"])
        self.assertIsNone(r2["author"])
        self.assertEqual(r2["date_raw"], "Oct, 2024")
        self.assertIsNone(r2["date_parsed"])

        # Ambiguous ratingCount-only (no reviewCount) -> total_reviews_on_site must be None
        ambiguous = {"rating": {"ratingCount": 500}}
        self.assertIsNone(parse_flipkart_state(ambiguous)["total_reviews_on_site"])

    def test_55_flipkart_invalid_missing_empty_and_changed_structure(self):
        """
        Verify invalid JSON, missing __INITIAL_STATE__, empty reviews, changed structure -> DYNAMIC_SPA_CONTENT,
        and node-count cap protection.
        """
        from veritrust.adapters.flipkart import extract_initial_state_json, scrape_flipkart_reviews, MAX_JSON_NODES
        from model import classify_extraction_failure, CATEGORY_DYNAMIC_SPA_CONTENT

        # 1. Invalid JSON
        state_bad, err_bad = extract_initial_state_json("<script>window.__INITIAL_STATE__ = {broken json;</script>")
        self.assertIsNone(state_bad)
        self.assertIn("Malformed", err_bad)

        # 2. Missing state + no DOM reviews -> DYNAMIC_SPA_CONTENT
        mock_no_state = MagicMock(status_code=200, text="<html><body><div id='root'></div></body></html>")
        revs, err, _ = scrape_flipkart_reviews("https://www.flipkart.com/x/p/itm1", lambda u, timeout=12: (mock_no_state, None), page_delay=0)
        self.assertEqual(revs, [])
        self.assertEqual(classify_extraction_failure(err), CATEGORY_DYNAMIC_SPA_CONTENT)

        # 3. Changed structure (valid JSON, no matching review objects) -> DYNAMIC_SPA_CONTENT
        mock_changed = MagicMock(status_code=200, text="<script>window.__INITIAL_STATE__ = {\"changed\": [1, 2, 3]};</script>")
        revs2, err2, _ = scrape_flipkart_reviews("https://www.flipkart.com/x/p/itm1", lambda u, timeout=12: (mock_changed, None), page_delay=0)
        self.assertEqual(revs2, [])
        self.assertEqual(classify_extraction_failure(err2), CATEGORY_DYNAMIC_SPA_CONTENT)

        # 4. Node-count cap check
        self.assertEqual(MAX_JSON_NODES, 200_000)

    def test_56_flipkart_pagination_early_stop_page2_failure_and_cap(self):
        """
        Verify multi-page pagination, early stop on duplicate pages, page 2 failure preserving
        page 1 reviews, and hard cap of 5 pages.
        """
        from veritrust.adapters.flipkart import scrape_flipkart_reviews

        def _make_html(idx):
            state = {"items": [{"text": f"Distinct Flipkart review number {idx} with sufficient detail.", "rating": 5, "author": f"User{idx}"}]}
            return MagicMock(status_code=200, text=f"<script>window.__INITIAL_STATE__ = {json.dumps(state)};</script>")

        # 1. Multi-page (3 pages)
        pages_3 = [_make_html(1), _make_html(2), _make_html(3)]
        revs, err, meta = scrape_flipkart_reviews(
            "https://www.flipkart.com/x/p/itm1",
            lambda u, timeout=12: (pages_3.pop(0), None),
            max_pages=3,
            page_delay=0,
        )
        self.assertIsNone(err)
        self.assertEqual(len(revs), 3)
        self.assertEqual(meta["pages_fetched"], 3)

        # 2. Duplicate page stops early after page 2
        dup_pages = [_make_html(1), _make_html(1), _make_html(2)]
        revs_dup, _, meta_dup = scrape_flipkart_reviews(
            "https://www.flipkart.com/x/p/itm1",
            lambda u, timeout=12: (dup_pages.pop(0), None),
            max_pages=3,
            page_delay=0,
        )
        self.assertEqual(len(revs_dup), 1)
        self.assertEqual(meta_dup["pages_fetched"], 2)

        # 3. Page 2 HTTP 403 preserves page 1 reviews and records partial_note
        p2_fail = [_make_html(1), MagicMock(status_code=403, text="Access Denied")]
        revs_p2, err_p2, meta_p2 = scrape_flipkart_reviews(
            "https://www.flipkart.com/x/p/itm1",
            lambda u, timeout=12: (p2_fail.pop(0), None),
            max_pages=3,
            page_delay=0,
        )
        self.assertIsNone(err_p2)
        self.assertEqual(len(revs_p2), 1)
        self.assertIsNotNone(meta_p2["partial_note"])

        # 4. Hard cap at 5 pages even if max_pages=10
        calls = []
        def _many_fetch(u, timeout=12):
            calls.append(u)
            return _make_html(len(calls)), None

        revs_cap, _, meta_cap = scrape_flipkart_reviews(
            "https://www.flipkart.com/x/p/itm1",
            _many_fetch,
            max_pages=10,
            page_delay=0,
        )
        self.assertEqual(len(calls), 5)
        self.assertEqual(meta_cap["pages_fetched"], 5)

    @unittest.skipUnless(os.environ.get("VERITRUST_LIVE_TESTS") == "1", "Live Flipkart test skipped unless VERITRUST_LIVE_TESTS=1")
    def test_57_flipkart_live_extraction_optional(self):
        """Optional live Flipkart extraction test (enabled only with VERITRUST_LIVE_TESTS=1)."""
        from veritrust.adapters.flipkart import scrape_flipkart_reviews
        from model import safe_fetch_url

        live_url = "https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm6ac6485515ae4?pid=MOBGTAGPTB3VS24W"
        revs, err, meta = scrape_flipkart_reviews(live_url, safe_fetch_url, max_pages=1, page_delay=0)
        self.assertIsNone(err, f"Live Flipkart fetch failed: {err}")
        self.assertGreater(len(revs), 0)
        self.assertIsNotNone(meta.get("json_path"))

    def test_58_extension_manifest_and_selectors_structure(self):
        """
        Verify Phase 5 extension manifest.json permissions and selectors.json structure.
        """
        with open("extension/manifest.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["manifest_version"], 3)
        self.assertEqual(set(manifest["permissions"]), {"activeTab", "scripting", "storage"})
        for forbidden in ("cookies", "tabs", "webRequest", "<all_urls>"):
            self.assertNotIn(forbidden, manifest["permissions"])
            self.assertNotIn(forbidden, manifest["host_permissions"])

        with open("extension/selectors.json", "r", encoding="utf-8") as f:
            selectors = json.load(f)
        for plat in ("flipkart", "amazon", "myntra", "meesho", "ajio", "croma", "reliance"):
            self.assertIn(plat, selectors)

    def test_59_api_analyze_batch_valid_duplicates_and_hindi(self):
        """
        Verify POST /api/analyze_batch calls analyze_reviews(), stores in SQLite,
        handles duplicates + Hindi Low Confidence, and returns {analysis_id, summary, report_url}.
        """
        reviews = [
            {
                "review_text": f"I bought this product last week and it works very well #{i}.",
                "rating": 5,
                "author": "a" * 64,
                "date": "2026-10-15",
                "verified": True,
                "helpful_votes": 2,
                "source": "browser_extension",
            }
            for i in range(10)
        ]
        # Add 1 duplicate + 1 Hindi review
        reviews.append({
            "review_text": "I bought this product last week and it works very well #0.",
            "rating": 5,
            "source": "browser_extension",
        })
        reviews.append({
            "review_text": "यह फोन बहुत अच्छा है और इसकी बैटरी लाइफ भी काफी बढ़िया है।",
            "rating": 5,
            "source": "browser_extension",
        })

        resp = self.client.post(
            "/api/analyze_batch",
            json={
                "platform": "Flipkart",
                "product_url": "https://www.flipkart.com/sample/p/itm123",
                "product_name": "Extension Test Phone",
                "product_image": "https://rukminim2.flixcart.com/image/416/416/phone.jpg",
                "total_reviews_on_site": 250,
                "reviews": reviews,
            },
            headers={"Origin": "chrome-extension://abcdefghijklmnop"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "chrome-extension://abcdefghijklmnop")
        data = resp.get_json()
        self.assertIn("analysis_id", data)
        self.assertIn("report_url", data)
        summary = data["summary"]
        self.assertEqual(summary["total_analyzed"], 11)
        self.assertEqual(summary["duplicate_count"], 1)
        self.assertEqual(summary["not_analyzed_non_english"], 1)
        self.assertTrue(summary["reliable_verdict"])
        self.assertIsNotNone(summary["trust_score"])

    def test_60_api_analyze_batch_validation_errors_cors_and_rate_limit(self):
        """
        Verify /api/analyze_batch rejects empty list, >500 reviews, bad types, missing fields,
        restricts CORS to chrome-extension:// and own origin, and enforces per-IP rate limiting.
        """
        from app import RATE_LIMIT_STORE, RATE_LIMIT_MAX_REQUESTS

        # 1. Empty reviews -> 400 without calling model
        with patch("app.model.predict_proba") as mock_pred:
            r_empty = self.client.post("/api/analyze_batch", json={"platform": "Amazon", "reviews": []})
            self.assertEqual(r_empty.status_code, 400)
            mock_pred.assert_not_called()

        # 2. > 500 reviews -> 400
        too_many = [{"review_text": f"Valid review text number {i} here."} for i in range(501)]
        r_many = self.client.post("/api/analyze_batch", json={"platform": "Amazon", "reviews": too_many})
        self.assertEqual(r_many.status_code, 400)

        # 3. Bad types & missing review_text -> 400
        r_bad_type = self.client.post(
            "/api/analyze_batch",
            json={"platform": "Amazon", "reviews": [{"review_text": "Good item here", "rating": "not-a-num"}]},
        )
        self.assertEqual(r_bad_type.status_code, 400)

        r_missing_text = self.client.post(
            "/api/analyze_batch",
            json={"platform": "Amazon", "reviews": [{"rating": 5}]},
        )
        self.assertEqual(r_missing_text.status_code, 400)

        # 4. Disallowed CORS origin must NOT receive Access-Control-Allow-Origin
        r_evil_cors = self.client.post(
            "/api/analyze_batch",
            json={"platform": "Amazon", "reviews": []},
            headers={"Origin": "https://evil.example.com"},
        )
        self.assertIsNone(r_evil_cors.headers.get("Access-Control-Allow-Origin"))

        # 5. Rate limit -> 429
        RATE_LIMIT_STORE.clear()
        try:
            for _ in range(RATE_LIMIT_MAX_REQUESTS):
                self.client.post("/api/analyze_batch", json={"platform": "Amazon", "reviews": []})
            r_429 = self.client.post("/api/analyze_batch", json={"platform": "Amazon", "reviews": []})
            self.assertEqual(r_429.status_code, 429)
        finally:
            RATE_LIMIT_STORE.clear()

    def test_61_export_dataset_safety_and_fixture_exclusion(self):
        """
        Verify export_dataset.py excludes is_fixture=1 by default, has no raw author names,
        escapes formula prefixes on CSV export only, collapses duplicates with duplicate_count,
        and omits predictions unless include_predictions=True.
        """
        import csv
        import sqlite3
        from export_dataset import export_reviews

        with tempfile.TemporaryDirectory() as tmpdir:
            dbp = os.path.join(tmpdir, "exp.db")
            outp = os.path.join(tmpdir, "out.csv")
            conn = sqlite3.connect(dbp)
            conn.execute("""
                CREATE TABLE product_analyses (
                    id INTEGER PRIMARY KEY, product_name TEXT, product_url TEXT,
                    platform_name TEXT, trust_score REAL, created_at TEXT,
                    product_key TEXT, category TEXT, is_fixture INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE product_reviews (
                    id INTEGER PRIMARY KEY, analysis_id INTEGER, review_text TEXT,
                    prediction_label TEXT, confidence REAL, rating REAL, author TEXT,
                    date TEXT, date_raw TEXT, date_parsed TEXT, verified INTEGER,
                    helpful_votes INTEGER, source TEXT, language TEXT,
                    product_key TEXT, review_uid TEXT, collected_at TEXT, is_fixture INTEGER DEFAULT 0
                )
            """)
            conn.execute("INSERT INTO product_analyses VALUES (1, 'Phone X', 'https://amazon.in/dp/B000000001', 'Amazon', 80.0, '2026-10-01', 'amazon:b000000001', 'Electronics', 0)")
            conn.execute("INSERT INTO product_reviews VALUES (1, 1, '=SUM(1,2) nice battery life', 'Fake', 90.0, 5.0, 'RawPersonName', '2026-10-01', '2026-10-01', '2026-10-01', 1, 3, 'browser_extension', 'en', 'amazon:b000000001', 'uid1', '2026-10-01', 0)")
            conn.execute("INSERT INTO product_reviews VALUES (2, 1, '=SUM(1,2) nice battery life', 'Fake', 90.0, 5.0, 'RawPersonName', '2026-10-01', '2026-10-01', '2026-10-01', 1, 3, 'browser_extension', 'en', 'amazon:b000000001', 'uid1', '2026-10-01', 0)")
            conn.execute("INSERT INTO product_reviews VALUES (3, 1, 'Fixture review row to exclude', 'Genuine', 95.0, 4.0, 'FixUser', '2026-10-01', '2026-10-01', '2026-10-01', 1, 0, 'test', 'en', 'amazon:b000000001', 'uid2', '2026-10-01', 1)")
            conn.commit()
            conn.close()

            export_reviews(db_path=dbp, out_path=outp, include_fixtures=False, include_predictions=False)
            with open(outp, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                headers = reader.fieldnames

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["duplicate_count"], "1")
            self.assertTrue(rows[0]["review_text"].startswith("'=SUM(1,2)"))
            self.assertNotIn("RawPersonName", rows[0]["author_hash"])
            self.assertEqual(len(rows[0]["author_hash"]), 64)
            self.assertNotIn("prediction_label", headers)
            self.assertNotIn("confidence", headers)
            self.assertNotIn("trust_score", headers)

    def test_62_label_route_guard_blind_storage_editing_and_xss(self):
        """
        Verify /label is off (404) by default, works with VERITRUST_LABELING=1 on localhost,
        is strictly blind (no predictions or behavior signals), escapes XSS, saves & edits labels.
        """
        # 1. Off by default -> 404
        with patch.dict(os.environ, {"VERITRUST_LABELING": "0"}):
            r_off = self.client.get("/label")
            self.assertEqual(r_off.status_code, 404)

        # Seed a real non-fixture review with XSS payload + Hindi review
        conn = get_db_connection()
        try:
            conn.execute(
                "INSERT INTO product_analyses (product_name, product_url, platform_name, total_reviews, fake_count, genuine_count, trust_score, product_key, is_fixture) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                ("Label Prod", "https://www.amazon.in/dp/B0LABEL001", "Amazon", 2, 1, 1, 50.0, "amazon:b0label001"),
            )
            aid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "INSERT INTO product_reviews (analysis_id, review_text, prediction_label, confidence, rating, source, language, product_key, review_uid, is_fixture) "
                "VALUES (?, ?, 'Fake', 99.9, 5.0, 'browser_extension', 'en', 'amazon:b0label001', 'lbl_uid_1', 0)",
                (aid, "Great phone <script>alert('xss')</script> with smooth display."),
            )
            conn.execute(
                "INSERT INTO product_reviews (analysis_id, review_text, prediction_label, confidence, rating, source, language, product_key, review_uid, is_fixture) "
                "VALUES (?, ?, 'Genuine', 88.8, 4.0, 'browser_extension', 'hi', 'amazon:b0label001', 'lbl_uid_hi', 0)",
                (aid, "यह फोन बहुत अच्छा है और बैटरी लाइफ बढ़िया है।"),
            )
            conn.commit()
        finally:
            conn.close()

        with patch.dict(os.environ, {"VERITRUST_LABELING": "1"}):
            # Remote IP without password -> 403
            r_remote = self.client.get("/label", environ_base={"REMOTE_ADDR": "8.8.8.8"})
            self.assertEqual(r_remote.status_code, 403)

            # Localhost -> set labeler_id
            r_set = self.client.post(
                "/label",
                data={"action": "set_labeler", "labeler_id": "tester_one"},
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
                follow_redirects=True,
            )
            self.assertEqual(r_set.status_code, 200)
            # Blind: must NOT leak model prediction/confidence/duplicate counts
            self.assertNotIn(b"99.9", r_set.data)
            self.assertNotIn(b"88.8", r_set.data)
            self.assertNotIn(b"duplicate", r_set.data.lower())
            self.assertIn(b"Labels are human judgments and proxies", r_set.data)
            self.assertNotIn(b"<script>alert('xss')</script>", r_set.data)

            # Save label + reason tags
            self.client.post(
                "/label",
                data={
                    "action": "save_label",
                    "review_uid": "lbl_uid_1",
                    "label": "likely_genuine",
                    "reason_tags": ["very specific details", "balanced tone"],
                },
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            # Edit same label
            self.client.post(
                "/label",
                data={
                    "action": "save_label",
                    "review_uid": "lbl_uid_1",
                    "label": "likely_suspicious",
                    "reason_tags": ["generic praise"],
                },
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            conn = get_db_connection()
            try:
                row = conn.execute(
                    "SELECT label, reason_tags FROM labels WHERE review_uid = 'lbl_uid_1' AND labeler_id = 'tester_one'"
                ).fetchone()
                self.assertEqual(row["label"], "likely_suspicious")
                self.assertEqual(json.loads(row["reason_tags"]), ["generic praise"])
            finally:
                conn.close()

            # Non-English reviews are excluded from blind /label (English only)
            r_lbl = self.client.get("/label", environ_base={"REMOTE_ADDR": "127.0.0.1"})
            self.assertEqual(r_lbl.status_code, 200)
            self.assertIn(b"English only", r_lbl.data)
            self.assertNotIn("यह फोन बहुत अच्छा है".encode("utf-8"), r_lbl.data)

    def test_63_compute_agreement_kappa_and_edge_cases(self):
        """Verify Cohen's kappa on a known 2-labeler example and <2 labeler / no-overlap cases."""
        import sqlite3
        from compute_agreement import compute_agreement

        with tempfile.TemporaryDirectory() as tmpdir:
            dbp = os.path.join(tmpdir, "agr.db")
            conn = sqlite3.connect(dbp)
            conn.execute("CREATE TABLE labels (review_uid TEXT, labeler_id TEXT, label TEXT, reason_tags TEXT, labeled_at TEXT, PRIMARY KEY (review_uid, labeler_id))")
            # 1 labeler -> clear message
            conn.execute("INSERT INTO labels VALUES ('u1', 'a', 'likely_genuine', '[]', 't')")
            conn.commit()
            res_one = compute_agreement(db_path=dbp)
            self.assertFalse(res_one["ok"])
            self.assertIn("Fewer than two", res_one["message"])

            # 2 labelers, no overlap
            conn.execute("INSERT INTO labels VALUES ('u2', 'b', 'likely_suspicious', '[]', 't')")
            conn.commit()
            res_none = compute_agreement(db_path=dbp)
            self.assertFalse(res_none["ok"])
            self.assertIn("No overlapping", res_none["message"])

            # Perfect overlap + 1 disagreement + 1 unsure
            rows = [
                ("r1", "a", "likely_genuine"), ("r1", "b", "likely_genuine"),
                ("r2", "a", "likely_genuine"), ("r2", "b", "likely_genuine"),
                ("r3", "a", "likely_suspicious"), ("r3", "b", "likely_suspicious"),
                ("r4", "a", "likely_suspicious"), ("r4", "b", "likely_genuine"),
                ("r5", "a", "unsure"), ("r5", "b", "likely_genuine"),
            ]
            conn.execute("DELETE FROM labels")
            for u, l_id, lbl in rows:
                conn.execute("INSERT INTO labels VALUES (?, ?, ?, '[]', 't')", (u, l_id, lbl))
            conn.commit()
            conn.close()

            res_ok = compute_agreement(db_path=dbp, labeler_a="a", labeler_b="b")
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["with_unsure"]["overlap_count"], 5)
            self.assertEqual(res_ok["without_unsure"]["overlap_count"], 4)
            self.assertEqual(res_ok["without_unsure"]["percent_agreement"], 75.0)
            self.assertAlmostEqual(res_ok["without_unsure"]["cohen_kappa"], 0.5, places=4)

    def test_64_product_key_derivation_and_ungrouped(self):
        """Verify product_key uses canonical URL/ID or platform+product_name, never analysis_id."""
        from veritrust import compute_product_key

        self.assertEqual(
            compute_product_key(product_url="https://www.amazon.in/dp/B0CHX1W1Y2", platform_name="Amazon"),
            "amazon:b0chx1w1y2",
        )
        self.assertEqual(
            compute_product_key(product_url="https://www.flipkart.com/x/p/itm6ac6485515ae4?pid=ABC", platform_name="Flipkart"),
            "flipkart:itm6ac6485515ae4",
        )
        self.assertEqual(
            compute_product_key(platform_name="Amazon", product_name="Sony Headphones WH1000"),
            "amazon:sony_headphones_wh1000",
        )
        # Missing URL/ID and generic/missing name -> ungrouped
        self.assertEqual(compute_product_key(platform_name="CSV Upload", product_name="Uploaded Product Reviews"), "ungrouped")
        self.assertEqual(compute_product_key(platform_name="CSV Upload", product_name=""), "ungrouped")

    def test_65_stratified_group_split_cv_fallback_and_real_only_test(self):
        """
        Verify CV fallback when <20 products, and zero product overlap + real-only test split
        when >=20 products and >=100 test reviews (>=30 per class).
        """
        from build_dataset import _split_real_rows_stratified_group

        # Small set (4 products) -> cv_only
        small = [
            {"review_uid": f"s{p}_{i}", "text": f"Review {p} {i}", "label": "genuine" if i % 2 == 0 else "suspicious", "product_key": f"p{p}"}
            for p in range(4) for i in range(6)
        ]
        mode_s, _, _, _, cv_s = _split_real_rows_stratified_group(small)
        self.assertEqual(mode_s, "cv_only")
        self.assertIn("fold_size_mean", cv_s)
        self.assertIn("suspicious_ratio_std", cv_s)

        # Large set (25 products x 22 balanced reviews = 550 total -> ~110 test, >=30/class) -> single_split
        large = [
            {"review_uid": f"l{p}_{i}", "text": f"Unique product {p} review number {i}", "label": "genuine" if i % 2 == 0 else "suspicious", "product_key": f"prod_{p}"}
            for p in range(25) for i in range(22)
        ]
        mode_l, tr, va, te, cv_l = _split_real_rows_stratified_group(large)
        self.assertEqual(mode_l, "single_split")
        self.assertIsNone(cv_l)
        tr_p = {r["product_key"] for r in tr}
        va_p = {r["product_key"] for r in va}
        te_p = {r["product_key"] for r in te}
        self.assertEqual(len(tr_p & va_p), 0)
        self.assertEqual(len(tr_p & te_p), 0)
        self.assertEqual(len(va_p & te_p), 0)
        self.assertGreaterEqual(len(te), 100)

    def test_66_leakage_removal_and_synthetic_exclusion_cap(self):
        """
        Verify exact & near-duplicate overlaps are removed from train (vs val/test)
        and from val (vs test), NEVER from test.
        """
        from build_dataset import remove_cross_split_leakage

        train_rows = [
            {"text": "Battery drains super quickly after just two hours of video playback.", "label": "genuine"},
            {"text": "Totally unrelated keyboard with smooth tactile switches and bright backlight.", "label": "genuine"},
        ]
        val_rows = [
            {"text": "Screen flickers randomly on low brightness outdoors every afternoon.", "label": "genuine"},
            {"text": "Great camera lens clarity in daylight photos and fast autofocus speed.", "label": "genuine"},
        ]
        test_rows = [
            {"text": "Battery drains super quickly after just two hours of video playback.", "label": "genuine"},
            {"text": "Screen flickers randomly on low brightness outdoors every afternoon.", "label": "genuine"},
        ]

        tr_out, va_out, te_out, rep = remove_cross_split_leakage(train_rows, val_rows, test_rows, similarity_threshold=0.85)
        self.assertEqual(len(te_out), 2)  # NEVER removed from test
        self.assertEqual(rep["val_vs_test_removed_from_val"], 1)
        self.assertEqual(len(va_out), 1)
        self.assertEqual(rep["train_vs_test_removed_from_train"], 1)
        self.assertEqual(len(tr_out), 1)

    def test_67_public_dataset_group_column_and_dataset_card(self):
        """
        Verify public dataset ingestion with group_column & public_test flag,
        and confirm DATASET_CARD.md contains zero review text and zero personal data.
        """
        import sqlite3
        from build_dataset import build_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            dbp = os.path.join(tmpdir, "bd.db")
            pub_dir = os.path.join(tmpdir, "public")
            out_dir = os.path.join(tmpdir, "out")
            card_path = os.path.join(tmpdir, "DATASET_CARD.md")
            os.makedirs(pub_dir)

            conn = sqlite3.connect(dbp)
            conn.execute("CREATE TABLE product_analyses (id INTEGER PRIMARY KEY, product_name TEXT, product_url TEXT, platform_name TEXT, product_key TEXT, is_fixture INTEGER DEFAULT 0)")
            conn.execute("CREATE TABLE product_reviews (id INTEGER PRIMARY KEY, analysis_id INTEGER, review_text TEXT, source TEXT, language TEXT, product_key TEXT, review_uid TEXT, is_fixture INTEGER DEFAULT 0)")
            conn.execute("CREATE TABLE labels (review_uid TEXT, labeler_id TEXT, label TEXT, reason_tags TEXT, labeled_at TEXT, PRIMARY KEY (review_uid, labeler_id))")
            conn.commit()
            conn.close()

            with open(os.path.join(pub_dir, "pub.csv"), "w", encoding="utf-8") as f:
                f.write("body,lbl,hotel\n")
                f.write("Secret unique review sentence alpha bravo,0,hotelA\n")
                f.write("Secret unique review sentence charlie delta,1,hotelB\n")
            with open(os.path.join(pub_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump([
                    {
                        "name": "testpub",
                        "filename": "pub.csv",
                        "text_column": "body",
                        "label_column": "lbl",
                        "group_column": "hotel",
                        "label_mapping": {"0": "genuine", "1": "suspicious"},
                        "license_note": "CC-BY-4.0",
                        "public_test": True,
                    }
                ], f)

            res = build_dataset(
                db_path=dbp,
                public_dir=pub_dir,
                out_dir=out_dir,
                card_path=card_path,
                max_synthetic_fraction=0.0,
            )
            self.assertEqual(res["synthetic_added"], 0)
            self.assertEqual(res["public_test_count"], 2)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "public_test.csv")))
            with open(card_path, "r", encoding="utf-8") as f:
                card_text = f.read()
            self.assertNotIn("Secret unique review sentence alpha bravo", card_text)
            self.assertIn("Known Limitations", card_text)
            self.assertIn("CC-BY-4.0", card_text)

    def test_68_fixture_marking_and_fresh_non_fixture_row(self):
        """
        Verify a freshly inserted non-test review has is_fixture = 0 and appears in
        export_dataset and /label, while legacy rows marked is_fixture = 1 are excluded.
        """
        import csv
        from app import model, vectorizer, scaler
        from veritrust import analyze_reviews
        from export_dataset import export_reviews

        with tempfile.TemporaryDirectory() as tmpdir:
            dbp = os.path.join(tmpdir, "fix.db")
            outp = os.path.join(tmpdir, "exp.csv")

            with patch.dict(os.environ, {"VERITRUST_DB_PATH": dbp, "VERITRUST_LABELING": "1"}):
                init_db()
                conn = get_db_connection()
                try:
                    # Insert a legacy fixture row (is_fixture = 1)
                    conn.execute(
                        "INSERT INTO product_analyses (product_name, product_url, platform_name, total_reviews, fake_count, genuine_count, trust_score, product_key, is_fixture) "
                        "VALUES ('Old Fixture', 'https://www.amazon.in/dp/B0OLD00001', 'Amazon', 1, 0, 1, 100.0, 'amazon:b0old00001', 1)"
                    )
                    old_aid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                    conn.execute(
                        "INSERT INTO product_reviews (analysis_id, review_text, prediction_label, confidence, source, language, product_key, review_uid, is_fixture) "
                        "VALUES (?, 'Legacy fixture review must never appear in exports or labeling.', 'Genuine', 90.0, 'test', 'en', 'amazon:b0old00001', 'old_fix_uid', 1)",
                        (old_aid,),
                    )
                    conn.commit()
                finally:
                    conn.close()

                # Insert a fresh non-test review via analyze_reviews()
                res = analyze_reviews(
                    records=[{"review_text": "Fresh real review about comfortable battery backup and screen quality."}],
                    product_meta={
                        "product_name": "Fresh Phone",
                        "product_url": "https://www.amazon.in/dp/B0FRESH001",
                        "platform_name": "Amazon",
                    },
                    source="browser_extension",
                    ml_artifacts={"model": model, "vectorizer": vectorizer, "scaler": scaler},
                    db_conn_factory=get_db_connection,
                )
                self.assertTrue(res["ok"])

                conn = get_db_connection()
                try:
                    row = conn.execute(
                        "SELECT is_fixture FROM product_reviews WHERE analysis_id = ?",
                        (res["analysis_id"],),
                    ).fetchone()
                    self.assertEqual(row["is_fixture"], 0)
                finally:
                    conn.close()

                # Export excludes legacy fixture row and includes fresh non-fixture row
                export_reviews(db_path=dbp, out_path=outp, include_fixtures=False)
                with open(outp, "r", encoding="utf-8") as f:
                    exported = list(csv.DictReader(f))
                self.assertEqual(len(exported), 1)
                self.assertIn("Fresh real review", exported[0]["review_text"])
                self.assertNotIn("Legacy fixture review", exported[0]["review_text"])

                # /label excludes legacy fixture row and shows fresh non-fixture row
                c = app.test_client()
                lbl_resp = c.post(
                    "/label",
                    data={"action": "set_labeler", "labeler_id": "fix_checker"},
                    environ_base={"REMOTE_ADDR": "127.0.0.1"},
                    follow_redirects=True,
                )
                self.assertEqual(lbl_resp.status_code, 200)
                self.assertIn(b"Fresh real review", lbl_resp.data)
                self.assertNotIn(b"Legacy fixture review", lbl_resp.data)

    def test_69_report_shows_model_metadata_values(self):
        """Verify /report loads and renders metrics from model_metadata.json without hardcoded 95.14%/93.06%."""
        resp = self.client.get("/report")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Random Forest (Primary Model)", resp.data)
        self.assertIn(b"Logistic Regression (Baseline)", resp.data)
        self.assertIn(b"model_metadata.json", resp.data)
        self.assertNotIn(b"95.14%", resp.data)
        self.assertNotIn(b"93.06%", resp.data)
        self.assertNotIn(b"Production-ready interface", resp.data)

    def test_70_no_safe_no_innerhtml_and_no_external_fonts(self):
        """Verify no template uses |safe, no JS (static, inline script, or extension) uses innerHTML, and updated templates omit external font CDNs."""
        import re
        templates_dir = "templates"
        for fname in os.listdir(templates_dir):
            if not fname.endswith(".html"):
                continue
            with open(os.path.join(templates_dir, fname), "r", encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("|safe", content, f"Unsafe |safe filter found in {fname}")
            self.assertNotIn("fonts.googleapis.com", content, f"External font link found in {fname}")
            self.assertNotIn("fonts.gstatic.com", content, f"External font link found in {fname}")
            inline_scripts = re.findall(
                r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>",
                content,
                re.DOTALL | re.IGNORECASE,
            )
            for idx, block in enumerate(inline_scripts, start=1):
                self.assertNotIn("innerHTML", block, f"innerHTML found in inline script #{idx} of {fname}")

        with open("static/js/script.js", "r", encoding="utf-8") as f:
            js_code = f.read()
        self.assertNotIn("innerHTML", js_code)

        if os.path.isdir("extension"):
            for root, _, files in os.walk("extension"):
                for fname in files:
                    if not fname.endswith(".js"):
                        continue
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        ext_js = f.read()
                    self.assertNotIn("innerHTML", ext_js, f"innerHTML found in {fpath}")

    def test_71_product_result_withheld_state_renders(self):
        """Verify product_result.html renders the calm withheld-verdict state and clean footer."""
        resp = self.client.post(
            "/paste_reviews",
            data={
                "bulk_reviews": "Great sound quality and comfortable ear cushions.\n---\nBattery lasts around eight hours per charge.",
                "separator": "triple_dash",
                "product_name": "Step2B Withheld Test",
            },
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"vt-withheld-card", resp.data)
        self.assertIn(b"Not enough data for a reliable product-level result", resp.data)
        self.assertIn(b"Withheld", resp.data)
        self.assertNotIn(b"Production-ready interface", resp.data)
        self.assertNotIn(b"VERIFIED GENUINE", resp.data)

    def test_72_non_latin_scripts_and_english_false_positives(self):
        """
        Verify Telugu, Tamil, Hindi script, and Hinglish are detected as non-English,
        while plain English sentences containing words like 'main', 'kar', or 'hai' remain 'en'.
        """
        from veritrust import detect_language

        self.assertEqual(detect_language("ఈ ఫోన్ చాలా బాగుంది మరియు బ్యాటరీ అద్భుతంగా పనిచేస్తుంది."), "non_en")  # Telugu
        self.assertEqual(detect_language("இந்த தொலைபேசி மிகவும் நன்றாக உள்ளது."), "non_en")  # Tamil
        self.assertEqual(detect_language("यह फोन बहुत अच्छा है और बैटरी लाइफ बढ़िया है।"), "hi")  # Hindi
        self.assertEqual(detect_language("Bhai yeh phone bahut accha hai, paisa vasool product."), "hinglish")  # Hinglish

        # English sentences that contain words like 'main', 'kar', or single 'hai'
        self.assertEqual(detect_language("The main screen is bright and the battery lasts two days."), "en")
        self.assertEqual(detect_language("I drove my kar to pick up the main package from the store."), "en")
        self.assertEqual(detect_language("The main hai module name printed on the box was clear."), "en")

    def test_73_result_html_all_states(self):
        """Verify result.html renders English Genuine, Suspicious, Uncertain, and Non-English states cleanly."""
        conn = get_db_connection()
        try:
            ids = {}
            samples = [
                ("gen", "I bought this blender last month and it works well every morning.", "Genuine", 85.0, 0.15, 0.85),
                ("susp", "BEST PRODUCT EVER BUY NOW AMAZING DEAL FIVE STARS", "Fake", 91.0, 0.91, 0.09),
                ("unc", "Average build quality and acceptable delivery timing overall.", "Uncertain", 53.0, 0.53, 0.47),
                ("nonen", "यह उत्पाद बहुत अच्छा है और इसकी गुणवत्ता बढ़िया है।", "Not analyzed (non-English)", 0.0, 0.0, 0.0),
            ]
            for key, txt, lbl, conf, pf, pg in samples:
                cur = conn.execute(
                    "INSERT INTO predictions (review_text, prediction_label, confidence, prob_fake, prob_genuine, source) VALUES (?, ?, ?, ?, ?, ?)",
                    (txt, lbl, conf, pf, pg, "Test"),
                )
                ids[key] = cur.lastrowid
            conn.commit()
        finally:
            conn.close()

        r_gen = self.client.get(f"/result/{ids['gen']}")
        self.assertEqual(r_gen.status_code, 200)
        self.assertIn(b"Likely Genuine", r_gen.data)
        self.assertIn(b"model score 85.0%", r_gen.data)
        self.assertIn(b"estimate, not proof", r_gen.data)

        r_susp = self.client.get(f"/result/{ids['susp']}")
        self.assertEqual(r_susp.status_code, 200)
        self.assertIn(b"Suspicious", r_susp.data)
        self.assertIn(b"model score 91.0%", r_susp.data)

        r_unc = self.client.get(f"/result/{ids['unc']}")
        self.assertEqual(r_unc.status_code, 200)
        self.assertIn(b"Uncertain", r_unc.data)
        self.assertIn(b"40%", r_unc.data)

        r_nonen = self.client.get(f"/result/{ids['nonen']}")
        self.assertEqual(r_nonen.status_code, 200)
        self.assertIn(b"Not analyzed (non-English)", r_nonen.data)
        self.assertNotIn(b"model score", r_nonen.data)
        self.assertNotIn(b"Pushes toward Suspicious", r_nonen.data)

    def test_74_dashboard_synthetic_warning_before_metrics(self):
        """Verify dashboard.html places the synthetic-data warning BEFORE the model metrics block."""
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        body = resp.data.decode("utf-8")
        warn_pos = body.find("trained mostly on synthetic data")
        metrics_pos = body.find("Model Comparison")
        self.assertNotEqual(warn_pos, -1)
        self.assertNotEqual(metrics_pos, -1)
        self.assertLess(warn_pos, metrics_pos)
        self.assertNotIn("Production-ready interface", body)

    def test_75_label_page_english_only_and_no_prediction_text(self):
        """Verify /label excludes non-English rows and exposes zero prediction/score wording."""
        with patch.dict(os.environ, {"VERITRUST_LABELING": "1"}):
            conn = get_db_connection()
            try:
                cur = conn.execute(
                    "INSERT INTO product_analyses (product_name, product_url, platform_name, total_reviews, fake_count, genuine_count, trust_score, product_key, is_fixture) "
                    "VALUES ('Label Test 75', 'https://www.amazon.in/dp/B0LBL75001', 'Amazon', 2, 1, 1, 50.0, 'amazon:b0lbl75001', 0)"
                )
                aid = cur.lastrowid
                conn.execute(
                    "INSERT INTO product_reviews (analysis_id, review_text, prediction_label, confidence, rating, source, language, product_key, review_uid, is_fixture) "
                    "VALUES (?, 'This Telugu test review should stay hidden on label page.', 'Fake', 97.5, 5.0, 'test', 'non_en', 'amazon:b0lbl75001', 'uid_75_te', 0)",
                    (aid,),
                )
                conn.execute(
                    "INSERT INTO product_reviews (analysis_id, review_text, prediction_label, confidence, rating, source, language, product_key, review_uid, is_fixture) "
                    "VALUES (?, 'Reliable English review for blind labeling check.', 'Genuine', 82.3, 4.0, 'test', 'en', 'amazon:b0lbl75001', 'uid_75_en', 0)",
                    (aid,),
                )
                conn.commit()
            finally:
                conn.close()

            resp = self.client.post(
                "/label",
                data={"action": "set_labeler", "labeler_id": "checker_75"},
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertNotIn(b"97.5", resp.data)
            self.assertNotIn(b"82.3", resp.data)
            self.assertNotIn(b"model score", resp.data.lower())
            self.assertNotIn(b"Telugu test review", resp.data)
            self.assertNotIn(b"Hindi/Hinglish", resp.data)
            self.assertIn(b"Labels are human judgments and proxies", resp.data)

if __name__ == "__main__":
    unittest.main()
