import os
import time
import json
import sqlite3
import logging
from collections import defaultdict, deque
import random
import joblib
import numpy as np
import scipy.sparse
from flask import Flask, render_template, request, redirect, url_for, jsonify, flash, Response, session
from werkzeug.exceptions import RequestEntityTooLarge

# Setup structured logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("VeriTrust")

# Import our helper functions
from model import (
    preprocess_text, extract_dense_features, explain_prediction, classify_probability,
    extract_product_name, fetch_product_reviews, detect_platform, is_safe_url, resolve_canonical_url,
    classify_extraction_failure, CATEGORY_URL_RESOLUTION_ERROR, detect_language, get_last_extraction_meta
)
from veritrust import (
    analyze_reviews, parse_csv_reviews, parse_pasted_reviews, sanitize_csv_cell,
    compute_product_key, compute_review_uid
)

app = Flask(__name__)
# Secret key configured via environment variable with development fallback
app.secret_key = os.environ.get("SECRET_KEY", "fake_review_secret_key_for_flash")
# Enforce Flask request body ceiling (3 MB total multipart overhead; CSV parser strictly enforces 2 MB file size)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024

# Simple sliding-window in-memory rate limiter for batch upload/paste routes
RATE_LIMIT_STORE = defaultdict(deque)
RATE_LIMIT_MAX_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60


def _check_rate_limit(route_key):
    """Returns True if allowed, False if caller exceeded rate limit."""
    if app.config.get("DISABLE_RATE_LIMIT"):
        return True
    ip = request.remote_addr or "unknown"
    key = f"{route_key}:{ip}"
    now = time.time()
    q = RATE_LIMIT_STORE[key]
    while q and now - q[0] > RATE_LIMIT_WINDOW_SECONDS:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQUESTS:
        return False
    q.append(now)
    return True


@app.errorhandler(RequestEntityTooLarge)
def handle_request_entity_too_large(e):
    flash("Uploaded payload exceeds the maximum allowed size limit.", "danger")
    return redirect(url_for("index")), 413

# Database path (configurable via VERITRUST_DB_PATH so tests use an isolated temp database)
DB_PATH = os.environ.get("VERITRUST_DB_PATH", "database.db")

def get_db_connection():
    db_path = os.environ.get("VERITRUST_DB_PATH", DB_PATH)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if it doesn't exist."""
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_text TEXT NOT NULL,
            prediction_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            prob_fake REAL NOT NULL,
            prob_genuine REAL NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS product_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_name TEXT NOT NULL,
            product_url TEXT NOT NULL,
            platform_name TEXT DEFAULT 'E-Commerce',
            total_reviews INTEGER NOT NULL,
            fake_count INTEGER NOT NULL,
            genuine_count INTEGER NOT NULL,
            trust_score REAL NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS product_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER NOT NULL,
            review_text TEXT NOT NULL,
            prediction_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            rating REAL,
            author TEXT,
            date TEXT,
            verified INTEGER DEFAULT 0,
            source TEXT,
            FOREIGN KEY (analysis_id) REFERENCES product_analyses(id) ON DELETE CASCADE
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS labels (
            review_uid TEXT NOT NULL,
            labeler_id TEXT NOT NULL,
            label TEXT NOT NULL,
            reason_tags TEXT,
            labeled_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (review_uid, labeler_id)
        )
    ''')
    # Schema migration: add columns that may be missing in older databases
    _migrate_db(conn)
    conn.commit()
    conn.close()

def _migrate_db(conn):
    """Adds any missing columns to existing tables without data loss."""
    migrations = [
        ("product_analyses", "platform_name",         "TEXT DEFAULT 'E-Commerce'"),
        ("product_analyses", "extraction_status",     "TEXT DEFAULT 'Live Scraped (Verified)'"),
        ("product_analyses", "uncertain_count",       "INTEGER DEFAULT 0"),
        ("product_analyses", "duplicate_count",       "INTEGER DEFAULT 0"),
        ("product_analyses", "validation_meta",       "TEXT"),
        ("product_analyses", "product_image",         "TEXT"),
        ("product_analyses", "total_reviews_on_site", "INTEGER"),
        ("product_analyses", "product_key",           "TEXT"),
        ("product_analyses", "category",              "TEXT"),
        ("product_analyses", "is_fixture",            "INTEGER DEFAULT 0"),
        ("predictions",      "source",                "TEXT DEFAULT 'Manual Review Submission'"),
        ("product_reviews",  "rating",                "REAL"),
        ("product_reviews",  "author",                "TEXT"),
        ("product_reviews",  "date",                  "TEXT"),
        ("product_reviews",  "date_raw",              "TEXT"),
        ("product_reviews",  "date_parsed",           "TEXT"),
        ("product_reviews",  "verified",              "INTEGER DEFAULT 0"),
        ("product_reviews",  "helpful_votes",         "INTEGER"),
        ("product_reviews",  "source",                "TEXT"),
        ("product_reviews",  "language",              "TEXT DEFAULT 'en'"),
        ("product_reviews",  "product_key",           "TEXT"),
        ("product_reviews",  "review_uid",            "TEXT"),
        ("product_reviews",  "collected_at",          "DATETIME"),
        ("product_reviews",  "is_fixture",            "INTEGER DEFAULT 0"),
    ]
    for table, column, col_def in migrations:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
        except Exception:
            pass  # Column already exists — safe to ignore

    # Safe backfill for legacy rows (only fills NULL values)
    try:
        analyses = conn.execute(
            "SELECT id, product_name, product_url, platform_name, created_at, product_key FROM product_analyses"
        ).fetchall()
        analysis_map = {}
        for a in analyses:
            pk = a["product_key"]
            if not pk:
                pk = compute_product_key(
                    product_url=a["product_url"],
                    platform_name=a["platform_name"],
                    product_name=a["product_name"],
                )
                conn.execute("UPDATE product_analyses SET product_key = ? WHERE id = ?", (pk, a["id"]))
            analysis_map[a["id"]] = (pk, a["created_at"])

        missing_revs = conn.execute(
            "SELECT id, analysis_id, review_text, product_key, review_uid, collected_at "
            "FROM product_reviews WHERE review_uid IS NULL OR product_key IS NULL OR collected_at IS NULL"
        ).fetchall()
        for r in missing_revs:
            pk_parent, created_parent = analysis_map.get(r["analysis_id"], ("ungrouped", None))
            pk = r["product_key"] or pk_parent
            ruid = r["review_uid"] or compute_review_uid(pk, r["review_text"])
            cat = r["collected_at"] or created_parent
            conn.execute(
                "UPDATE product_reviews SET product_key = ?, review_uid = ?, collected_at = ? WHERE id = ?",
                (pk, ruid, cat, r["id"]),
            )
    except Exception as e:
        logger.warning("Legacy row backfill warning: %s", e)


# Initialize SQLite database
init_db()

# Global variables for models
model = None
lr_model = None
vectorizer = None
scaler = None
model_metadata = {}

def load_ml_models():
    """Loads pickles and metadata, returns True if successful, False otherwise."""
    global model, lr_model, vectorizer, scaler, model_metadata
    try:
        if (os.path.exists("model.pkl") and 
            os.path.exists("vectorizer.pkl") and 
            os.path.exists("scaler.pkl")):
            
            model = joblib.load("model.pkl")
            vectorizer = joblib.load("vectorizer.pkl")
            scaler = joblib.load("scaler.pkl")
            
            if os.path.exists("lr_model.pkl"):
                lr_model = joblib.load("lr_model.pkl")
            else:
                lr_model = model
            
            if os.path.exists("model_metadata.json"):
                with open("model_metadata.json", "r") as f:
                    model_metadata = json.load(f)
            else:
                model_metadata = {
                    "primary_model_name": "Random Forest",
                    "baseline_model_name": "Logistic Regression"
                }
            return True
        return False
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

# Initial loading attempt
models_loaded = load_ml_models()

@app.context_processor
def inject_models_status():
    """Injects model status dynamically into templates."""
    return dict(models_loaded=models_loaded)

@app.route('/')
def index():
    # Make sure models are loaded
    global models_loaded
    if not models_loaded:
        models_loaded = load_ml_models()
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, vectorizer, scaler, models_loaded
    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            flash("Model files are not found or failed to load. Please run 'python train_model.py' first.", "danger")
            return redirect(url_for('index'))

    review_text = request.form.get('review', '').strip()
    
    # Validation
    if not review_text:
        flash("Please enter a review to analyze.", "warning")
        return redirect(url_for('index'))
    
    if len(review_text) < 15:
        flash("The review is too short for a reliable prediction. Please write at least 15 characters.", "warning")
        return redirect(url_for('index'))

    try:
        # English-only analysis: do not score non-English reviews
        review_lang = detect_language(review_text)
        if review_lang != "en":
            prediction_label = "Not analyzed (non-English)"
            confidence_pct = 0.0
            prob_genuine = 0.0
            prob_fake = 0.0
        else:
            # Preprocess text
            cleaned_text = preprocess_text(review_text)

            # Extract features
            dense_features = extract_dense_features(review_text)
            dense_scaled = scaler.transform(dense_features.reshape(1, -1))

            # TF-IDF Vectorization
            tfidf_feat = vectorizer.transform([cleaned_text])

            # Combine features
            X_combined = scipy.sparse.hstack([tfidf_feat, dense_scaled])

            # Predict probability
            prob = model.predict_proba(X_combined)[0] # [P(0=Genuine), P(1=Fake)]
            prob_genuine = float(prob[0])
            prob_fake = float(prob[1])

            # Classify with 40%-60% uncertainty range
            prediction_label, confidence_pct, is_uncertain = classify_probability(
                prob_fake, lower_thresh=0.40, upper_thresh=0.60, language="en"
            )
        
        # Log to Database
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions (review_text, prediction_label, confidence, prob_fake, prob_genuine, source)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (review_text, prediction_label, confidence_pct, float(prob_fake), float(prob_genuine), 'Manual Review Submission'))
            conn.commit()
            prediction_id = cursor.lastrowid
        finally:
            conn.close()
        
        return redirect(url_for('result', prediction_id=prediction_id))
        
    except Exception as e:
        logger.error(f"Error during single review prediction: {e}", exc_info=True)
        flash("An error occurred during prediction analysis. Please try again.", "danger")
        return redirect(url_for('index'))

@app.route('/result/<int:prediction_id>')
def result(prediction_id):
    global model, vectorizer, scaler, models_loaded
    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            flash("ML Models are not loaded.", "danger")
            return redirect(url_for('index'))
            
    conn = get_db_connection()
    try:
        row = conn.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,)).fetchone()
    finally:
        conn.close()
    
    if not row:
        flash("Prediction report not found.", "danger")
        return redirect(url_for('index'))
        
    # Generate Explanation using Logistic Regression linear weights (English only)
    review_text = row['review_text']
    is_non_english = row['prediction_label'] in ('Not analyzed (non-English)', 'Low Confidence')
    explanation = None if is_non_english else explain_prediction(review_text, lr_model or model, vectorizer, scaler)

    return render_template('result.html', prediction=row, explanation=explanation, is_non_english=is_non_english)

@app.route('/predict_product', methods=['POST'])
def predict_product():
    global model, vectorizer, scaler, models_loaded
    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            flash("Model files are not found or failed to load. Please run 'python train_model.py' first.", "danger")
            return redirect(url_for('index'))

    product_url = request.form.get('product_url', '').strip()
    
    # Validation
    if not product_url:
        flash("Please enter a product URL to analyze.", "warning")
        return redirect(url_for('index'))
    
    # SSRF Pre-validation
    is_safe, err_msg = is_safe_url(product_url)
    if not is_safe:
        err_text = f"Invalid or restricted URL: {err_msg}"
        logger.warning("SSRF / URL pre-validation rejected for '%s': %s", product_url, err_msg)
        extraction_failure = {
            "title": "Unable to retrieve actual product reviews",
            "reason": err_text,
            "category": CATEGORY_URL_RESOLUTION_ERROR,
            "platform": "Unknown",
            "url": product_url,
            "product_name": "Unverified Target"
        }
        return render_template('index.html', extraction_failure=extraction_failure), 200

    try:
        # Resolve canonical URL to handle shortened links (amzn.in, amzn.to, fkrt.it, dl.flipkart.com)
        canonical_url, _, _ = resolve_canonical_url(product_url)
        target_url = canonical_url if canonical_url else product_url

        product_name = extract_product_name(target_url)
        reviews_res = fetch_product_reviews(target_url, product_name, return_category=True)
        if isinstance(reviews_res, tuple) and len(reviews_res) == 4:
            reviews, platform_name, error_msg, category = reviews_res
        else:
            reviews, platform_name, error_msg = reviews_res
            category = classify_extraction_failure(error_msg)
        
        # When 0 real reviews could be extracted, inform user truthfully.
        # DO NOT run ML model on empty data. DO NOT generate synthetic reviews or authenticity score.
        if not reviews or len(reviews) == 0:
            err_title = "Unable to retrieve actual product reviews"
            err_detail = error_msg or f"Access to {platform_name} was restricted by third-party anti-bot protections or no customer reviews exist."
            category = category or classify_extraction_failure(err_detail)
            logger.warning(
                "Review extraction returned 0 reviews for %s (%s). Category: %s. Detail: %s",
                target_url, platform_name, category, err_detail
            )
            extraction_failure = {
                "title": err_title,
                "reason": err_detail,
                "category": category,
                "platform": platform_name,
                "url": target_url if target_url != product_url else product_url,
                "product_name": product_name
            }
            return render_template('index.html', extraction_failure=extraction_failure), 200
            
        ext_meta = get_last_extraction_meta() or {}
        resolved_product_name = ext_meta.get("product_name") or product_name
        pipeline_res = analyze_reviews(
            records=reviews,
            product_meta={
                "product_name": resolved_product_name,
                "product_url": product_url,
                "platform_name": platform_name,
                "extraction_status": "Live Scraped (Verified)",
                "product_image": ext_meta.get("product_image"),
                "total_reviews_on_site": ext_meta.get("total_reviews_on_site"),
                "partial_note": ext_meta.get("partial_note"),
            },
            source=f"Live Scraped - {platform_name}",
            ml_artifacts={"model": model, "vectorizer": vectorizer, "scaler": scaler},
            db_conn_factory=get_db_connection,
        )
        if not pipeline_res["ok"]:
            extraction_failure = {
                "title": "Unable to retrieve actual product reviews",
                "reason": pipeline_res["error"],
                "category": "ZERO_REVIEWS_FOUND",
                "platform": platform_name,
                "url": target_url if target_url != product_url else product_url,
                "product_name": product_name,
            }
            return render_template("index.html", extraction_failure=extraction_failure), 200

        return redirect(url_for("product_result", analysis_id=pipeline_res["analysis_id"]))
        
    except Exception as e:
        logger.error(f"Error during product review analysis: {e}", exc_info=True)
        flash("An error occurred while analyzing the product reviews. Please verify the URL and try again.", "danger")
        return redirect(url_for('index'))


@app.route('/download_sample_csv')
def download_sample_csv():
    """Provides a downloadable sample CSV template with formula-injection-safe cells."""
    import csv
    import io
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["review_text", "rating", "date", "verified", "author"])
    sample_rows = [
        ["I purchased this laptop three weeks ago for work. Battery lasts about 7 hours.", "5", "2026-10-15", "True", "Priya Sharma"],
        ["AMAZING PRODUCT BEST EVER MUST BUY NOW 10/10 STARS WOW!!!", "5/5", "2026-10-16", "False", "Guest123"],
        ["Average build quality for the price, delivery took four days.", "3 stars", "2026-10-17", "True", "Rahul Verma"],
    ]
    for row in sample_rows:
        writer.writerow([sanitize_csv_cell(cell) for cell in row])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=veritrust_sample_reviews.csv"},
    )


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    """Handles CSV file upload fallback for batch review analysis."""
    global model, vectorizer, scaler, models_loaded
    if not _check_rate_limit("upload_csv"):
        flash("Rate limit exceeded for CSV uploads. Please wait a minute and try again.", "warning")
        return redirect(url_for("index")), 429

    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            flash("Model files are not found or failed to load. Please run 'python train_model.py' first.", "danger")
            return redirect(url_for("index"))

    uploaded_file = request.files.get("csv_file")
    if not uploaded_file or not uploaded_file.filename:
        flash("Please select a .csv file to upload.", "warning")
        return redirect(url_for("index"))

    raw_bytes = uploaded_file.read()
    product_name = (request.form.get("product_name") or "").strip() or "Uploaded Product Reviews"
    platform_name = (request.form.get("platform_name") or "").strip() or "CSV Upload"
    product_url = (request.form.get("product_url") or "").strip()

    records, meta, parse_err = parse_csv_reviews(
        raw_bytes,
        filename=uploaded_file.filename,
        platform_name=platform_name,
        product_url=product_url,
    )
    if parse_err:
        flash(parse_err, "warning")
        return redirect(url_for("index"))

    try:
        pipeline_res = analyze_reviews(
            records=records,
            product_meta={
                "product_name": product_name,
                "product_url": product_url or "User-provided CSV upload",
                "platform_name": platform_name,
                "category": (request.form.get("category") or "").strip() or None,
                "extraction_status": "CSV upload (User Provided)",
                "total_input_rows": meta.get("total_input_rows"),
                "truncated_from": meta.get("truncated_from"),
            },
            source="CSV upload",
            ml_artifacts={"model": model, "vectorizer": vectorizer, "scaler": scaler},
            db_conn_factory=get_db_connection,
        )
        if not pipeline_res["ok"]:
            flash(pipeline_res["error"], "warning")
            return redirect(url_for("index"))

        return redirect(url_for("product_result", analysis_id=pipeline_res["analysis_id"]))
    except Exception as e:
        logger.error("Error during CSV batch analysis: %s", e, exc_info=True)
        flash("An error occurred while analyzing the CSV file. Please verify its format and try again.", "danger")
        return redirect(url_for("index"))


@app.route('/paste_reviews', methods=['POST'])
def paste_reviews():
    """Handles bulk-pasted reviews fallback for batch review analysis."""
    global model, vectorizer, scaler, models_loaded
    if not _check_rate_limit("paste_reviews"):
        flash("Rate limit exceeded for bulk paste analysis. Please wait a minute and try again.", "warning")
        return redirect(url_for("index")), 429

    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            flash("Model files are not found or failed to load. Please run 'python train_model.py' first.", "danger")
            return redirect(url_for("index"))

    raw_text = request.form.get("bulk_reviews", "")
    separator = request.form.get("separator", "blank_line")
    product_name = (request.form.get("product_name") or "").strip() or "Pasted Product Reviews"
    platform_name = (request.form.get("platform_name") or "").strip() or "Pasted Reviews"
    product_url = (request.form.get("product_url") or "").strip()

    records, meta, parse_err = parse_pasted_reviews(raw_text, separator=separator, product_url=product_url)
    if parse_err:
        flash(parse_err, "warning")
        return redirect(url_for("index"))

    try:
        pipeline_res = analyze_reviews(
            records=records,
            product_meta={
                "product_name": product_name,
                "product_url": product_url or "User-provided pasted reviews",
                "platform_name": platform_name,
                "category": (request.form.get("category") or "").strip() or None,
                "extraction_status": "Pasted reviews (User Provided)",
                "total_input_rows": meta.get("total_input_rows"),
                "truncated_from": meta.get("truncated_from"),
            },
            source="Pasted reviews",
            ml_artifacts={"model": model, "vectorizer": vectorizer, "scaler": scaler},
            db_conn_factory=get_db_connection,
        )
        if not pipeline_res["ok"]:
            flash(pipeline_res["error"], "warning")
            return redirect(url_for("index"))

        return redirect(url_for("product_result", analysis_id=pipeline_res["analysis_id"]))
    except Exception as e:
        logger.error("Error during bulk paste analysis: %s", e, exc_info=True)
        flash("An error occurred while analyzing the pasted reviews. Please try again.", "danger")
        return redirect(url_for("index"))


@app.route('/product_result/<int:analysis_id>')
def product_result(analysis_id):
    conn = get_db_connection()
    try:
        analysis = conn.execute('SELECT * FROM product_analyses WHERE id = ?', (analysis_id,)).fetchone()
        if not analysis:
            flash("Product analysis report not found.", "danger")
            return redirect(url_for('index'))
            
        reviews = conn.execute('SELECT * FROM product_reviews WHERE analysis_id = ?', (analysis_id,)).fetchall()
    finally:
        conn.close()
    
    fake_reviews = [r for r in reviews if r['prediction_label'] == 'Fake']
    genuine_reviews = [r for r in reviews if r['prediction_label'] == 'Genuine']
    uncertain_reviews = [r for r in reviews if r['prediction_label'] == 'Uncertain']
    non_english_reviews = [r for r in reviews if r['prediction_label'] in ('Not analyzed (non-English)', 'Low Confidence')]
    english_reviews = [r for r in reviews if r['prediction_label'] not in ('Not analyzed (non-English)', 'Low Confidence')]

    # Parse validation_meta JSON if present, or synthesize safe defaults for legacy rows
    validation_meta = {}
    raw_meta = analysis['validation_meta'] if 'validation_meta' in analysis.keys() else None
    if raw_meta:
        try:
            validation_meta = json.loads(raw_meta)
        except Exception:
            validation_meta = {}

    total = analysis['total_reviews']
    non_english_count = len(non_english_reviews)
    judgeable_count = len(english_reviews)
    reliable_verdict = validation_meta.get("reliable_verdict", judgeable_count >= 10)
    duplicate_count = analysis['duplicate_count'] if 'duplicate_count' in analysis.keys() and analysis['duplicate_count'] is not None else validation_meta.get("duplicate_count", 0)
    missing_signals = validation_meta.get("missing_signals", [])

    fake_pct = round((len(fake_reviews) / judgeable_count) * 100, 2) if judgeable_count > 0 else 0.0
    uncertain_pct = round((len(uncertain_reviews) / judgeable_count) * 100, 2) if judgeable_count > 0 else 0.0

    extraction_status = analysis['extraction_status'] or 'Live Scraped (Verified)'
    is_user_provided = any(tag in extraction_status.lower() for tag in ("csv", "pasted"))
    product_image = analysis['product_image'] if 'product_image' in analysis.keys() else None
    total_reviews_on_site = analysis['total_reviews_on_site'] if 'total_reviews_on_site' in analysis.keys() and analysis['total_reviews_on_site'] is not None else validation_meta.get("total_reviews_on_site")
    partial_note = validation_meta.get("partial_note")

    return render_template(
        'product_result.html',
        analysis=analysis,
        reviews=reviews,
        english_reviews=english_reviews,
        non_english_reviews=non_english_reviews,
        non_english_count=non_english_count,
        fake_reviews=fake_reviews,
        genuine_reviews=genuine_reviews,
        uncertain_reviews=uncertain_reviews,
        fake_pct=fake_pct,
        uncertain_pct=uncertain_pct,
        validation_meta=validation_meta,
        duplicate_count=duplicate_count,
        missing_signals=missing_signals,
        reliable_verdict=reliable_verdict,
        judgeable_count=judgeable_count,
        is_user_provided=is_user_provided,
        product_image=product_image,
        total_reviews_on_site=total_reviews_on_site,
        partial_note=partial_note,
    )

@app.route('/dashboard')
def dashboard():
    global model_metadata
    # Ensure models/metadata are loaded
    if not model_metadata:
        load_ml_models()
        
    conn = get_db_connection()
    try:
        # 1. Total counts from predictions (single reviews)
        stats = conn.execute('''
            SELECT 
                COUNT(*) as total_reviews,
                SUM(CASE WHEN prediction_label = 'Fake' THEN 1 ELSE 0 END) as fake_count,
                SUM(CASE WHEN prediction_label = 'Genuine' THEN 1 ELSE 0 END) as genuine_count
            FROM predictions
        ''').fetchone()
        
        single_total = (stats['total_reviews'] if stats else 0) or 0
        single_fake = (stats['fake_count'] if stats else 0) or 0
        single_genuine = (stats['genuine_count'] if stats else 0) or 0
        
        # 2. Total counts from product_analyses
        prod_stats = conn.execute('''
            SELECT 
                COUNT(*) as total_products,
                SUM(total_reviews) as total_prod_reviews,
                SUM(fake_count) as total_prod_fake,
                SUM(genuine_count) as total_prod_genuine,
                AVG(trust_score) as avg_trust
            FROM product_analyses
        ''').fetchone()
        
        total_products = (prod_stats['total_products'] if prod_stats else 0) or 0
        prod_reviews = (prod_stats['total_prod_reviews'] if prod_stats else 0) or 0
        prod_fake = (prod_stats['total_prod_fake'] if prod_stats else 0) or 0
        prod_genuine = (prod_stats['total_prod_genuine'] if prod_stats else 0) or 0
        avg_trust_score = round(prod_stats['avg_trust'], 2) if (prod_stats and prod_stats['avg_trust'] is not None) else 0.0
        
        # Combined Totals
        total_reviews = single_total + prod_reviews
        fake_count = single_fake + prod_fake
        genuine_count = single_genuine + prod_genuine
        
        # 3. Get last 10 predictions (single)
        history_rows = conn.execute('''
            SELECT id, review_text, prediction_label, confidence, created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT 10
        ''').fetchall()
        
        # 4. Get last 5 product analyses
        product_history = conn.execute('''
            SELECT id, product_name, product_url, total_reviews, fake_count, genuine_count, trust_score, created_at
            FROM product_analyses
            ORDER BY created_at DESC
            LIMIT 5
        ''').fetchall()
        
        # 5. Last prediction info (for single review)
        last_pred = conn.execute('''
            SELECT review_text, prediction_label, confidence, created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT 1
        ''').fetchone()
    finally:
        conn.close()
    
    # Setup accuracy/model name (read primary_model_name from model_metadata.json)
    model_name = model_metadata.get('primary_model_name', model_metadata.get('best_model_name', 'Random Forest'))
    
    # Extract training metrics
    lr_metrics = model_metadata.get('logistic_regression', {})
    rf_metrics = model_metadata.get('random_forest', {})
    
    accuracy = lr_metrics.get('accuracy', 0.95) if model_name == "Logistic Regression" else rf_metrics.get('accuracy', 0.93)
    accuracy_pct = round(accuracy * 100, 2)
    
    return render_template(
        'dashboard.html',
        total_reviews=total_reviews,
        fake_count=fake_count,
        genuine_count=genuine_count,
        total_products=total_products,
        avg_trust_score=avg_trust_score,
        accuracy=accuracy_pct,
        model_name=model_name,
        history=history_rows,
        product_history=product_history,
        last_prediction=last_pred,
        lr_metrics=lr_metrics,
        rf_metrics=rf_metrics,
        dataset_stats=model_metadata.get('dataset_stats', {})
    )

@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    conn = get_db_connection()
    try:
        conn.execute('DELETE FROM predictions')
        conn.execute('DELETE FROM product_analyses')
        conn.execute('DELETE FROM product_reviews')
        conn.commit()
        return jsonify({"status": "success", "message": "All history logs cleared successfully."})
    except Exception as e:
        logger.error(f"Error clearing history logs: {e}", exc_info=True)
        return jsonify({"status": "error", "message": "Failed to clear history logs."}), 500
    finally:
        conn.close()

@app.route('/report')
def report():
    global model_metadata
    if not model_metadata:
        load_ml_models()
    return render_template('report.html', model_metadata=model_metadata or {})

@app.route('/api/health')
def health():
    """Health-check endpoint for Render and monitoring tools."""
    return jsonify({
        "status": "ok",
        "service": "VeriTrust AI - Fake Review Detection",
        "models_loaded": models_loaded,
        "version": "2.0"
    })

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """
    JSON API endpoint: accepts { "review": "..." } and returns prediction.
    Useful for integration testing and external consumers.
    """
    global model, vectorizer, scaler, models_loaded
    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            return jsonify({"error": "ML models not loaded. Run train_model.py first."}), 503

    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict) or 'review' not in data:
        return jsonify({"error": "Provide JSON body: {\"review\": \"<text>\"}"}), 400

    review_text = str(data['review']).strip()
    if len(review_text) < 15:
        return jsonify({"error": "Review text is too short (minimum 15 characters)."}), 400

    try:
        review_lang = detect_language(review_text)
        if review_lang != "en":
            return jsonify({
                "prediction": "Not analyzed (non-English)",
                "score": None,
                "confidence": None,
                "language": review_lang,
                "is_uncertain": True,
                "analyzed": False,
            }), 200

        cleaned_text = preprocess_text(review_text)
        dense_features = extract_dense_features(review_text)
        dense_scaled = scaler.transform(dense_features.reshape(1, -1))
        tfidf_feat = vectorizer.transform([cleaned_text])
        X_combined = scipy.sparse.hstack([tfidf_feat, dense_scaled])
        prob = model.predict_proba(X_combined)[0]
        prob_genuine = float(prob[0])
        prob_fake = float(prob[1])
        prediction_label, confidence_pct, is_uncertain = classify_probability(
            prob_fake, lower_thresh=0.40, upper_thresh=0.60, language="en"
        )
        return jsonify({
            "prediction": prediction_label,
            "confidence_pct": confidence_pct,
            "is_uncertain": is_uncertain,
            "language": review_lang,
            "prob_fake": round(prob_fake, 4),
            "prob_genuine": round(prob_genuine, 4),
            "disclaimer": "Predictions in the 40%-60% probability range or non-English (Hindi/Hinglish) text reflect inconclusive / low-confidence evidence."
        })
    except Exception as e:
        logger.error(f"Error in api_analyze: {e}", exc_info=True)
        return jsonify({"error": "An internal error occurred during review analysis."}), 500


def _apply_extension_cors(response):
    """Applies CORS headers ONLY for chrome-extension:// origins or our own host origin."""
    from urllib.parse import urlparse
    origin = request.headers.get("Origin", "").strip()
    if not origin:
        return response
    allowed = False
    if origin.startswith("chrome-extension://"):
        allowed = True
    else:
        try:
            orig_host = urlparse(origin).netloc.lower()
            own_host = urlparse(request.host_url).netloc.lower()
            if orig_host and own_host and orig_host == own_host:
                allowed = True
        except Exception:
            allowed = False
    if allowed:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route('/api/analyze_batch', methods=['POST', 'OPTIONS'])
def api_analyze_batch():
    """
    Batch JSON API for the VeriTrust AI Browser Extension (and external batch clients).
    Validates schema, enforces limits, delegates to shared analyze_reviews(), and returns
    {analysis_id, summary, report_url}.
    """
    if request.method == "OPTIONS":
        return _apply_extension_cors(Response(status=204))

    global model, vectorizer, scaler, models_loaded
    if not _check_rate_limit("api_analyze_batch"):
        return _apply_extension_cors(jsonify({"error": "Rate limit exceeded. Please wait a minute and try again."})), 429

    if not models_loaded:
        models_loaded = load_ml_models()
        if not models_loaded:
            return _apply_extension_cors(jsonify({"error": "ML models not loaded. Run train_model.py first."})), 503

    data = request.get_json(force=False, silent=True)
    if not isinstance(data, dict):
        return _apply_extension_cors(jsonify({"error": "Invalid JSON body; expected a JSON object."})), 400

    if "reviews" not in data or not isinstance(data["reviews"], list):
        return _apply_extension_cors(jsonify({"error": "Missing or invalid 'reviews' array."})), 400

    raw_reviews = data["reviews"]
    if len(raw_reviews) == 0:
        return _apply_extension_cors(jsonify({"error": "No reviews provided in 'reviews' array."})), 400

    if len(raw_reviews) > 500:
        return _apply_extension_cors(jsonify({"error": "Maximum 500 reviews allowed per batch."})), 400

    platform_name = data.get("platform") or "Browser Extension"
    if not isinstance(platform_name, str):
        return _apply_extension_cors(jsonify({"error": "'platform' must be a string."})), 400

    product_url = data.get("product_url") or ""
    if not isinstance(product_url, str):
        return _apply_extension_cors(jsonify({"error": "'product_url' must be a string."})), 400

    product_name = data.get("product_name") or "Browser Extracted Product"
    if not isinstance(product_name, str):
        return _apply_extension_cors(jsonify({"error": "'product_name' must be a string."})), 400

    product_image = data.get("product_image")
    if product_image is not None:
        if not isinstance(product_image, str) or not product_image.strip().lower().startswith("https://"):
            product_image = None

    total_on_site = data.get("total_reviews_on_site")
    if total_on_site is not None:
        if isinstance(total_on_site, bool) or not isinstance(total_on_site, int) or total_on_site < 0:
            return _apply_extension_cors(jsonify({"error": "'total_reviews_on_site' must be a non-negative integer or null."})), 400

    MAX_REVIEW_TEXT_LEN = 10000
    validated_records = []
    for idx, item in enumerate(raw_reviews):
        if not isinstance(item, dict):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} must be a JSON object."})), 400
        if "review_text" not in item or not isinstance(item["review_text"], str):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} is missing required string 'review_text'."})), 400
        text = item["review_text"].strip()
        if len(text) > MAX_REVIEW_TEXT_LEN:
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} exceeds maximum length ({MAX_REVIEW_TEXT_LEN} chars)."})), 400

        rating = item.get("rating")
        if rating is not None and (isinstance(rating, bool) or not isinstance(rating, (int, float))):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} has invalid 'rating' type."})), 400

        verified = item.get("verified")
        if verified is not None and not isinstance(verified, bool):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} has invalid 'verified' type."})), 400

        helpful_votes = item.get("helpful_votes")
        if helpful_votes is not None and (isinstance(helpful_votes, bool) or not isinstance(helpful_votes, int)):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} has invalid 'helpful_votes' type."})), 400

        author = item.get("author")
        if author is not None and not isinstance(author, str):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} has invalid 'author' type."})), 400

        date_val = item.get("date")
        if date_val is not None and not isinstance(date_val, str):
            return _apply_extension_cors(jsonify({"error": f"Review at index {idx} has invalid 'date' type."})), 400

        validated_records.append({
            "review_text": text,
            "rating": rating,
            "author": author,
            "date": date_val,
            "verified": verified,
            "helpful_votes": helpful_votes,
            "source": "browser_extension",
            "product_url": product_url or None,
        })

    try:
        pipeline_res = analyze_reviews(
            records=validated_records,
            product_meta={
                "product_name": product_name.strip() or "Browser Extracted Product",
                "product_url": product_url.strip(),
                "platform_name": platform_name.strip() or "Browser Extension",
                "extraction_status": "Browser Extension",
                "product_image": product_image,
                "total_reviews_on_site": total_on_site,
            },
            source="browser_extension",
            ml_artifacts={"model": model, "vectorizer": vectorizer, "scaler": scaler},
            db_conn_factory=get_db_connection,
        )
        if not pipeline_res["ok"]:
            return _apply_extension_cors(jsonify({"error": pipeline_res["error"]})), 400

        counts = pipeline_res["counts"]
        non_english = counts.get("not_analyzed_non_english", 0)
        uncertain_only = counts.get("uncertain", 0)
        summary = {
            "total_uploaded": pipeline_res["uploaded_count"],
            "total_analyzed": pipeline_res["analyzed_count"],
            "duplicate_count": pipeline_res["duplicate_count"],
            "likely_genuine": counts.get("genuine", 0),
            "suspicious": counts.get("suspicious", 0),
            "uncertain": uncertain_only,
            "not_analyzed_non_english": non_english,
            "trust_score": pipeline_res["trust_score"],
            "reliable_verdict": pipeline_res["reliable_verdict"],
            "labels": {
                "genuine": "Likely Genuine",
                "suspicious": "Suspicious",
                "uncertain": "Uncertain",
                "not_analyzed_non_english": "Not analyzed (non-English)",
            },
        }
        report_url = url_for("product_result", analysis_id=pipeline_res["analysis_id"])
        return _apply_extension_cors(jsonify({
            "analysis_id": pipeline_res["analysis_id"],
            "summary": summary,
            "report_url": report_url,
        })), 200
    except Exception as e:
        logger.error("Error in api_analyze_batch: %s", e, exc_info=True)
        return _apply_extension_cors(jsonify({"error": "An internal error occurred during batch review analysis."})), 500


LABEL_REASON_TAGS = [
    "generic praise",
    "unrelated to product",
    "copied or templated text",
    "promotional language",
    "very specific details",
    "balanced tone",
    "other",
]
VALID_HUMAN_LABELS = {"likely_genuine", "likely_suspicious", "unsure"}


def _is_labeling_authorized():
    """Localhost allowed when VERITRUST_LABELING=1; remote requires VERITRUST_LABEL_PASSWORD."""
    ip = request.remote_addr or ""
    if ip in ("127.0.0.1", "::1"):
        return True
    expected_pw = os.environ.get("VERITRUST_LABEL_PASSWORD", "")
    if expected_pw and session.get("label_auth") is True:
        return True
    return False


def _product_spread_order(rows, seed_str):
    """Shuffles rows within each product_key, then interleaves round-robin across products."""
    rng = random.Random(seed_str)
    by_product = defaultdict(list)
    for r in rows:
        by_product[r["product_key"] or "ungrouped"].append(r)
    for items in by_product.values():
        rng.shuffle(items)
    keys = list(by_product.keys())
    rng.shuffle(keys)
    ordered = []
    while True:
        added = False
        for k in keys:
            if by_product[k]:
                ordered.append(by_product[k].pop(0))
                added = True
        if not added:
            break
    return ordered


@app.route('/label', methods=['GET', 'POST'])
def blind_label():
    """
    Strictly blind human-labeling page (local use only).
    Disabled (404) unless env VERITRUST_LABELING=1.
    Never exposes model predictions, trust scores, or behavior signals (duplicates/bursts).
    """
    if os.environ.get("VERITRUST_LABELING") != "1":
        return jsonify({"error": "Not found."}), 404

    if not _is_labeling_authorized():
        expected_pw = os.environ.get("VERITRUST_LABEL_PASSWORD", "")
        if not expected_pw:
            return jsonify({"error": "Forbidden: localhost only unless VERITRUST_LABEL_PASSWORD is set."}), 403
        if request.method == "POST" and request.form.get("action") == "login":
            if request.form.get("password", "") == expected_pw:
                session["label_auth"] = True
                return redirect(url_for("blind_label"))
            return render_template("label.html", needs_login=True, login_error="Invalid password.", reason_tags=LABEL_REASON_TAGS), 403
        return render_template("label.html", needs_login=True, login_error=None, reason_tags=LABEL_REASON_TAGS)

    labeler_id = (request.values.get("labeler_id") or session.get("labeler_id") or "").strip()
    if request.method == "POST" and request.form.get("action") == "set_labeler":
        if labeler_id:
            session["labeler_id"] = labeler_id
        return redirect(url_for("blind_label"))

    if not labeler_id:
        return render_template("label.html", needs_labeler=True, reason_tags=LABEL_REASON_TAGS)

    session["labeler_id"] = labeler_id

    conn = get_db_connection()
    try:
        if request.method == "POST" and request.form.get("action") == "undo_last":
            hist = session.get("label_history", [])
            if hist:
                last_uid = hist.pop()
                session["label_history"] = hist
                conn.execute(
                    "DELETE FROM labels WHERE review_uid = ? AND labeler_id = ?",
                    (last_uid, labeler_id),
                )
                conn.commit()
                flash("Last label undone.", "info")
                return redirect(url_for("blind_label", review_uid=last_uid))
            return redirect(url_for("blind_label"))

        if request.method == "POST" and request.form.get("action") == "save_label":
            review_uid = (request.form.get("review_uid") or "").strip()
            choice = (request.form.get("label") or "").strip().lower()
            selected_tags = [t for t in request.form.getlist("reason_tags") if t in LABEL_REASON_TAGS]
            if review_uid and choice in VALID_HUMAN_LABELS:
                conn.execute(
                    """
                    INSERT INTO labels (review_uid, labeler_id, label, reason_tags, labeled_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(review_uid, labeler_id)
                    DO UPDATE SET label = excluded.label,
                                  reason_tags = excluded.reason_tags,
                                  labeled_at = CURRENT_TIMESTAMP
                    """,
                    (review_uid, labeler_id, choice, json.dumps(selected_tags)),
                )
                conn.commit()
                # Track label history for Back & Undo buttons in session
                hist = session.get("label_history", [])
                if not hist or hist[-1] != review_uid:
                    hist.append(review_uid)
                    session["label_history"] = hist[-100:]
                nice_label = {
                    "likely_genuine": "Likely Genuine",
                    "likely_suspicious": "Likely Suspicious",
                    "unsure": "Unsure",
                }.get(choice, choice)
                flash(f"Saved: {nice_label}", "success")
            return redirect(url_for("blind_label"))

        # STRICTLY BLIND QUERY: English reviews only; never select prediction_label, confidence, trust_score, or duplicate_count
        query = """
            SELECT
                r.review_uid,
                r.review_text,
                r.rating,
                r.date_raw,
                r.date,
                r.verified,
                COALESCE(r.language, 'en') AS language,
                COALESCE(r.product_key, a.product_key, 'ungrouped') AS product_key,
                a.product_name
            FROM product_reviews r
            LEFT JOIN product_analyses a ON r.analysis_id = a.id
            WHERE COALESCE(r.is_fixture, 0) = 0
              AND r.review_uid IS NOT NULL
              AND COALESCE(r.language, 'en') = 'en'
        """
        all_rows = conn.execute(query).fetchall()

        # Deduplicate by review_uid (keep first occurrence)
        uniq_rows = []
        seen_uids = set()
        for r in all_rows:
            if r["review_uid"] not in seen_uids:
                seen_uids.add(r["review_uid"])
                uniq_rows.append(r)

        existing_labels = {
            row["review_uid"]: {
                "label": row["label"],
                "reason_tags": json.loads(row["reason_tags"] or "[]"),
            }
            for row in conn.execute(
                "SELECT review_uid, label, reason_tags FROM labels WHERE labeler_id = ?",
                (labeler_id,),
            ).fetchall()
        }
    finally:
        conn.close()

    total_count = len(uniq_rows)
    labeled_count = sum(1 for r in uniq_rows if r["review_uid"] in existing_labels)
    progress_pct = round((labeled_count / total_count) * 100, 1) if total_count > 0 else 0.0
    can_undo = bool(session.get("label_history"))

    ordered = _product_spread_order(uniq_rows, seed_str=f"{labeler_id}:en")

    requested_uid = (request.args.get("review_uid") or "").strip()
    go_back = request.args.get("back") == "1"
    skip_uid = (request.args.get("skip") or "").strip()

    target_row = None
    if go_back:
        hist = session.get("label_history", [])
        if hist:
            prev_uid = hist[-1]
            target_row = next((r for r in ordered if r["review_uid"] == prev_uid), None)
    elif requested_uid:
        target_row = next((r for r in ordered if r["review_uid"] == requested_uid), None)
    else:
        unlabeled = [r for r in ordered if r["review_uid"] not in existing_labels]
        if skip_uid and len(unlabeled) > 1:
            idx = next((i for i, r in enumerate(unlabeled) if r["review_uid"] == skip_uid), -1)
            target_row = unlabeled[(idx + 1) % len(unlabeled)]
        elif unlabeled:
            target_row = unlabeled[0]

    current_label = existing_labels.get(target_row["review_uid"]) if target_row else None
    review_view = None
    if target_row:
        review_view = {
            "review_uid": target_row["review_uid"],
            "review_text": target_row["review_text"],
            "product_name": target_row["product_name"] or "Unknown Product",
            "rating": target_row["rating"],
            "date": target_row["date_raw"] or target_row["date"],
            "verified": target_row["verified"],
        }

    return render_template(
        "label.html",
        needs_login=False,
        needs_labeler=False,
        labeler_id=labeler_id,
        review=review_view,
        current_label=current_label,
        labeled_count=labeled_count,
        total_count=total_count,
        progress_pct=progress_pct,
        can_undo=can_undo,
        reason_tags=LABEL_REASON_TAGS,
    )


if __name__ == '__main__':
    # Initialize DB and print network access URLs
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        print("\n" + "="*70)
        print(f" * Localhost URL:   http://127.0.0.1:5000")
        print(f" * LAN Network URL:  http://{local_ip}:5000")
        print(" (Use the LAN Network URL to open this app on other devices on the same Wi-Fi)")
        print("="*70 + "\n")
    except Exception:
        pass
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() in ("true", "1")
    app.run(debug=debug_mode, use_reloader=False, host='0.0.0.0', port=5000)

