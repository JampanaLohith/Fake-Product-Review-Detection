"""
Build versioned, leak-free VeriTrust AI dataset (Phase 8A).
- Merges human labels from SQLite (excludes unsure, disputed, fixture, and ungrouped rows).
- Optionally ingests local public CSVs from data/public/config.json (no auto-download).
- Excludes synthetic data by default (hard max 0.10 of train only when enabled).
- Uses StratifiedGroupKFold by product_key (single split requires >=20 products and >=100 test reviews with >=30/class; otherwise CV report).
- Removes train-vs-val & train-vs-test overlaps from train, and val-vs-test overlaps from val (never removes from test).
- Auto-generates DATASET_CARD.md with NO review text and NO personal data.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import sqlite3

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from compute_agreement import compute_agreement
from veritrust.pipeline import sanitize_csv_cell
from veritrust.schemas import detect_language

OUTPUT_COLUMNS = ["review_uid", "text", "label", "language", "source", "platform", "product_key"]
HARD_MAX_SYNTHETIC_FRACTION = 0.10
LABEL_TO_CANON = {
    "likely_genuine": "genuine",
    "genuine": "genuine",
    "0": "genuine",
    "likely_suspicious": "suspicious",
    "suspicious": "suspicious",
    "fake": "suspicious",
    "1": "suspicious",
}


def _norm_text(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256_file(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_split_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: sanitize_csv_cell(r.get(k, "")) for k in OUTPUT_COLUMNS})


def load_merged_real_reviews(db_path):
    """Loads human-labeled non-fixture real reviews from SQLite, merging multiple labelers."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    stats = {"ungrouped_excluded": 0, "unsure_excluded": 0, "disputed_excluded": 0, "labelers": []}
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='labels'").fetchone()
        if not tbl:
            return [], stats

        stats["labelers"] = [
            r[0] for r in conn.execute("SELECT DISTINCT labeler_id FROM labels ORDER BY labeler_id").fetchall()
        ]
        label_rows = conn.execute("SELECT review_uid, labeler_id, label FROM labels").fetchall()
        labels_by_uid = defaultdict(list)
        for lr in label_rows:
            labels_by_uid[lr["review_uid"]].append(lr["label"])

        cols_rev = {r[1] for r in conn.execute("PRAGMA table_info(product_reviews)").fetchall()}
        sel_fixture = "COALESCE(r.is_fixture, 0)" if "is_fixture" in cols_rev else "0"
        sel_pk = "COALESCE(r.product_key, a.product_key, 'ungrouped')" if "product_key" in cols_rev else "'ungrouped'"
        sel_lang = "COALESCE(r.language, 'en')" if "language" in cols_rev else "'en'"

        revs = conn.execute(
            f"""
            SELECT r.review_uid, r.review_text, {sel_lang} AS language,
                   r.source, a.platform_name, {sel_pk} AS product_key
            FROM product_reviews r
            LEFT JOIN product_analyses a ON r.analysis_id = a.id
            WHERE {sel_fixture} = 0 AND r.review_uid IS NOT NULL
            """
        ).fetchall()
    finally:
        conn.close()

    # Unique by review_uid
    rev_map = {}
    for r in revs:
        if r["review_uid"] not in rev_map:
            rev_map[r["review_uid"]] = r

    merged = []
    for ruid, lbls in labels_by_uid.items():
        if ruid not in rev_map:
            continue
        r = rev_map[ruid]
        if (r["product_key"] or "ungrouped") == "ungrouped":
            stats["ungrouped_excluded"] += 1
            continue

        uniq = set(lbls)
        if len(uniq) > 1:
            stats["disputed_excluded"] += 1
            continue
        raw_lbl = next(iter(uniq))
        if raw_lbl == "unsure":
            stats["unsure_excluded"] += 1
            continue
        canon_lbl = LABEL_TO_CANON.get(raw_lbl.lower())
        if not canon_lbl:
            stats["unsure_excluded"] += 1
            continue

        merged.append({
            "review_uid": ruid,
            "text": (r["review_text"] or "").strip(),
            "label": canon_lbl,
            "language": r["language"] or detect_language(r["review_text"]),
            "source": r["source"] or "marketplace",
            "platform": r["platform_name"] or "unknown",
            "product_key": r["product_key"],
        })
    return merged, stats


def load_public_datasets(public_dir="data/public"):
    """
    Reads local public CSV datasets defined in data/public/config.json.
    Never downloads anything automatically.
    Returns (train_val_rows, public_test_rows, license_notes).
    """
    cfg_path = os.path.join(public_dir, "config.json")
    if not os.path.exists(cfg_path):
        return [], [], []

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_list = json.load(f)
    if isinstance(cfg_list, dict):
        cfg_list = cfg_list.get("datasets", [])

    train_val_rows = []
    public_test_rows = []
    notes = []

    for entry in cfg_list:
        name = entry.get("name", "public")
        filename = entry.get("filename", "")
        text_col = entry.get("text_column", "review_text")
        label_col = entry.get("label_column", "label")
        mapping = {str(k).strip().lower(): str(v).strip().lower() for k, v in (entry.get("label_mapping") or {}).items()}
        group_col = entry.get("group_column")
        is_public_test = bool(entry.get("public_test", False))
        notes.append(f"{name}: {entry.get('license_note', 'unspecified')}")

        csv_path = os.path.join(public_dir, filename)
        if not os.path.exists(csv_path):
            continue

        with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                txt = (row.get(text_col) or "").strip()
                raw_lbl = str(row.get(label_col) or "").strip().lower()
                mapped = mapping.get(raw_lbl, raw_lbl)
                canon = LABEL_TO_CANON.get(mapped)
                if not txt or not canon:
                    continue
                grp_val = (row.get(group_col) or "").strip() if group_col else ""
                pk = f"public:{name}:{grp_val}" if grp_val else f"public:{name}:{idx}"
                ruid = hashlib.sha256(f"{pk}|{_norm_text(txt)}".encode("utf-8")).hexdigest()
                rec = {
                    "review_uid": ruid,
                    "text": txt,
                    "label": canon,
                    "language": detect_language(txt),
                    "source": f"public:{name}",
                    "platform": name,
                    "product_key": pk,
                }
                if is_public_test:
                    public_test_rows.append(rec)
                else:
                    train_val_rows.append(rec)

    return train_val_rows, public_test_rows, notes


def load_synthetic_rows(path="dataset_synthetic_baseline.csv"):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            txt = (row.get("review") or row.get("review_text") or "").strip()
            canon = LABEL_TO_CANON.get(str(row.get("label") or "").strip().lower())
            if not txt or not canon:
                continue
            pk = f"synthetic:baseline_{idx}"
            ruid = hashlib.sha256(f"{pk}|{_norm_text(txt)}".encode("utf-8")).hexdigest()
            rows.append({
                "review_uid": ruid,
                "text": txt,
                "label": canon,
                "language": detect_language(txt),
                "source": "synthetic",
                "platform": "synthetic",
                "product_key": pk,
            })
    return rows


def remove_cross_split_leakage(train_rows, val_rows, test_rows, similarity_threshold=0.85):
    """
    Detects exact & near-duplicate (TF-IDF cosine >= threshold) text overlaps across splits:
    - Removes train-vs-val and train-vs-test overlaps FROM TRAIN.
    - Removes val-vs-test overlaps FROM VAL.
    - NEVER removes rows from TEST.
    """
    report = {
        "threshold": similarity_threshold,
        "train_vs_test_removed_from_train": 0,
        "train_vs_val_removed_from_train": 0,
        "val_vs_test_removed_from_val": 0,
    }

    def _find_overlapping_indices(src_rows, ref_rows):
        if not src_rows or not ref_rows:
            return set()
        src_norms = [_norm_text(r["text"]) for r in src_rows]
        ref_norms = [_norm_text(r["text"]) for r in ref_rows]
        ref_norm_set = set(ref_norms)
        drop_idx = {i for i, nt in enumerate(src_norms) if nt in ref_norm_set}

        remaining = [i for i in range(len(src_rows)) if i not in drop_idx]
        if remaining:
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
                all_texts = [src_norms[i] for i in remaining] + ref_norms
                mat = vec.fit_transform(all_texts)
                src_mat = mat[: len(remaining)]
                ref_mat = mat[len(remaining) :]
                sims = cosine_similarity(src_mat, ref_mat)
                max_sims = sims.max(axis=1)
                for pos, s in enumerate(max_sims):
                    if s >= similarity_threshold:
                        drop_idx.add(remaining[pos])
            except Exception:
                pass
        return drop_idx

    # 1. val vs test -> drop from val
    vt_drop = _find_overlapping_indices(val_rows, test_rows)
    if vt_drop:
        val_rows = [r for i, r in enumerate(val_rows) if i not in vt_drop]
        report["val_vs_test_removed_from_val"] = len(vt_drop)

    # 2. train vs test -> drop from train
    tt_drop = _find_overlapping_indices(train_rows, test_rows)
    if tt_drop:
        train_rows = [r for i, r in enumerate(train_rows) if i not in tt_drop]
        report["train_vs_test_removed_from_train"] = len(tt_drop)

    # 3. train vs val -> drop from train
    tv_drop = _find_overlapping_indices(train_rows, val_rows)
    if tv_drop:
        train_rows = [r for i, r in enumerate(train_rows) if i not in tv_drop]
        report["train_vs_val_removed_from_train"] = len(tv_drop)

    return train_rows, val_rows, test_rows, report


def _split_real_rows_stratified_group(real_rows):
    """
    Uses StratifiedGroupKFold by product_key:
    - If >= 20 products and resulting test split has >= 100 reviews with >= 30 per class:
      returns mode='single_split', (train, val, test), cv_summary=None.
    - Otherwise returns mode='cv_only', ([], [], []), cv_summary with mean and spread.
    """
    if not real_rows:
        return "insufficient", [], [], [], {"reason": "No labeled real reviews available."}

    products = sorted({r["product_key"] for r in real_rows})
    labels = [r["label"] for r in real_rows]
    groups = [r["product_key"] for r in real_rows]
    class_counts = Counter(labels)

    if len(products) < 2 or len(class_counts) < 2:
        return "insufficient", [], [], [], {
            "reason": f"Need at least 2 products and 2 classes (found {len(products)} products, classes={dict(class_counts)})."
        }

    # Try 5-fold StratifiedGroupKFold (1 fold test ~20%, 1 fold val ~20%, 3 folds train ~60%)
    n_splits = min(5, len(products))
    if n_splits >= 3 and len(products) >= 20:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(sgkf.split(real_rows, labels, groups))
        test_idx = folds[0][1]
        val_idx = folds[1][1]
        train_idx = [i for f in folds[2:] for i in f[1]]

        test_set = [real_rows[i] for i in test_idx]
        test_cc = Counter(r["label"] for r in test_set)
        if len(test_set) >= 100 and test_cc.get("genuine", 0) >= 30 and test_cc.get("suspicious", 0) >= 30:
            val_set = [real_rows[i] for i in val_idx]
            train_set = [real_rows[i] for i in train_idx]
            return "single_split", train_set, val_set, test_set, None

    # Fallback: StratifiedGroupKFold CV summary (mean and spread)
    k = min(5, len(products))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
    fold_sizes = []
    fold_susp_ratios = []
    for _, val_idx in sgkf.split(real_rows, labels, groups):
        fold_rows = [real_rows[i] for i in val_idx]
        fold_sizes.append(len(fold_rows))
        susp = sum(1 for r in fold_rows if r["label"] == "suspicious")
        fold_susp_ratios.append(susp / len(fold_rows) if fold_rows else 0.0)

    cv_summary = {
        "n_splits": k,
        "num_products": len(products),
        "num_reviews": len(real_rows),
        "class_counts": dict(class_counts),
        "fold_size_mean": round(float(np.mean(fold_sizes)), 2),
        "fold_size_std": round(float(np.std(fold_sizes)), 2),
        "suspicious_ratio_mean": round(float(np.mean(fold_susp_ratios)), 4),
        "suspicious_ratio_std": round(float(np.std(fold_susp_ratios)), 4),
        "reason": "Below single-split minimum (>=20 labeled products AND >=100 test reviews with >=30 per class).",
    }
    return "cv_only", [], [], [], cv_summary


def _split_public_rows(public_rows):
    """Splits public rows into train/val using StratifiedGroupKFold on product_key (respects group_column)."""
    if not public_rows:
        return [], []
    groups = [r["product_key"] for r in public_rows]
    labels = [r["label"] for r in public_rows]
    uniq_groups = len(set(groups))
    if uniq_groups < 2 or len(set(labels)) < 2:
        return public_rows, []
    n_splits = min(5, uniq_groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_idx, val_idx = next(sgkf.split(public_rows, labels, groups))
    return [public_rows[i] for i in train_idx], [public_rows[i] for i in val_idx]


def generate_dataset_card(card_path, version, mode, train_rows, val_rows, test_rows, public_test_rows,
                          leakage_report, agreement_res, label_stats, cv_summary, license_notes, file_checksums):
    """Generates versioned DATASET_CARD.md containing NO review text and NO personal data."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    all_rows = train_rows + val_rows + test_rows + public_test_rows
    by_source = Counter(r["source"] for r in all_rows)
    by_platform = Counter(r["platform"] for r in all_rows)
    by_lang = Counter(r["language"] for r in all_rows)
    by_label = Counter(r["label"] for r in all_rows)
    num_products = len({r["product_key"] for r in all_rows})

    kappa_str = "N/A (fewer than 2 labelers or no overlap)"
    if agreement_res and agreement_res.get("ok"):
        w = agreement_res["with_unsure"]
        wo = agreement_res["without_unsure"]
        kappa_str = (
            f"with unsure: kappa={w['cohen_kappa']} (agree={w['percent_agreement']}%, n={w['overlap_count']}); "
            f"without unsure: kappa={wo['cohen_kappa']} (agree={wo['percent_agreement']}%, n={wo['overlap_count']})"
        )

    lines = [
        f"# VeriTrust AI — Dataset Card ({version})",
        "",
        f"- **Version:** `{version}`",
        f"- **Generated:** `{today}`",
        f"- **Split Mode:** `{mode}`",
        f"- **Total Output Rows:** {len(all_rows)} (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, public_test={len(public_test_rows)})",
        f"- **Distinct Products (`product_key`):** {num_products}",
        "",
        "## Class & Slice Counts",
        f"- **By label:** {dict(by_label)}",
        f"- **By source:** {dict(by_source)}",
        f"- **By platform:** {dict(by_platform)}",
        f"- **By language:** {dict(by_lang)}",
        "",
        "## Labeling Rules & Agreement",
        "- See `LABELING_GUIDE.md` for full labeling rules (`likely_genuine`, `likely_suspicious`, `unsure`).",
        f"- **Labelers:** {label_stats.get('labelers', [])}",
        f"- **Inter-labeler agreement:** {kappa_str}",
        f"- **Excluded:** unsure={label_stats.get('unsure_excluded', 0)}, disputed={label_stats.get('disputed_excluded', 0)}, ungrouped={label_stats.get('ungrouped_excluded', 0)}",
        "",
        "## Split Method & Leakage Check",
        "- Product-grouped stratified split via `StratifiedGroupKFold` on `product_key`.",
        "- Single split requires >= 20 labeled products AND >= 100 test reviews with >= 30 per class; otherwise CV summary is reported.",
    ]
    if cv_summary:
        lines.append(f"- **CV Summary:** `{json.dumps(cv_summary)}`")
    lines.extend([
        f"- **Leakage Check (threshold={leakage_report.get('threshold')}):**",
        f"  - `val` vs `test` removed from `val`: {leakage_report.get('val_vs_test_removed_from_val', 0)}",
        f"  - `train` vs `test` removed from `train`: {leakage_report.get('train_vs_test_removed_from_train', 0)}",
        f"  - `train` vs `val` removed from `train`: {leakage_report.get('train_vs_val_removed_from_train', 0)}",
        "  - Rows are **never** removed from `test`.",
        "",
        "## Public Dataset Licenses",
        *(f"- {n}" for n in (license_notes or ["None included."])),
        "",
        "## File Checksums (SHA-256)",
        *(f"- `{fname}`: `{csum}`" for fname, csum in file_checksums.items()),
        "",
        "## Known Limitations",
        "- **Proxy labels:** Human judgments cannot verify ground-truth fakeness; labels contain noise.",
        "- **Sampling bias:** Automated/extension collection tends to capture top/recent reviews rather than a uniform sample.",
        "- **Language skew:** Dataset is predominantly English; Hindi and Hinglish coverage may be sparse.",
        "- **Small sample risk:** Real marketplace test sets below 200+ reviews have wide confidence intervals.",
        "- **No personal data:** Author identifiers are SHA-256 hashed; this card contains zero review text.",
        "",
    ])

    with open(card_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def build_dataset(
    db_path=None,
    public_dir="data/public",
    out_dir="data/dataset_v1",
    card_path="DATASET_CARD.md",
    version="dataset_v1",
    synthetic_path="dataset_synthetic_baseline.csv",
    max_synthetic_fraction=0.0,
    similarity_threshold=0.85,
):
    db_file = db_path or os.environ.get("VERITRUST_DB_PATH", "database.db")
    max_syn = min(max(0.0, float(max_synthetic_fraction)), HARD_MAX_SYNTHETIC_FRACTION)

    real_rows, label_stats = load_merged_real_reviews(db_file)
    public_tv_rows, public_test_rows, license_notes = load_public_datasets(public_dir)
    mode, real_train, real_val, real_test, cv_summary = _split_real_rows_stratified_group(real_rows)

    pub_train, pub_val = _split_public_rows(public_tv_rows)
    train_rows = real_train + pub_train
    val_rows = real_val + pub_val
    test_rows = real_test  # STRICTLY human-labeled real reviews only

    # Synthetic data: excluded by default, hard max 0.10 of train ONLY
    synthetic_added = 0
    if max_syn > 0.0 and len(train_rows) > 0:
        syn_pool = load_synthetic_rows(synthetic_path)
        max_allowed = int(np.floor((max_syn / (1.0 - max_syn)) * len(train_rows)))
        # Never exceed 10% of resulting train set
        if max_allowed > 0 and syn_pool:
            chosen = syn_pool[:max_allowed]
            train_rows.extend(chosen)
            synthetic_added = len(chosen)

    train_rows, val_rows, test_rows, leakage_report = remove_cross_split_leakage(
        train_rows, val_rows, test_rows, similarity_threshold=similarity_threshold
    )

    os.makedirs(out_dir, exist_ok=True)
    checksums = {}
    if mode == "single_split" or train_rows or val_rows or test_rows:
        for fname, rows in [("train.csv", train_rows), ("val.csv", val_rows), ("test.csv", test_rows)]:
            p = os.path.join(out_dir, fname)
            _write_split_csv(p, rows)
            checksums[p] = _sha256_file(p)
    if public_test_rows:
        p = os.path.join(out_dir, "public_test.csv")
        _write_split_csv(p, public_test_rows)
        checksums[p] = _sha256_file(p)

    agreement_res = compute_agreement(db_path=db_file)
    generate_dataset_card(
        card_path=card_path,
        version=version,
        mode=mode,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        public_test_rows=public_test_rows,
        leakage_report=leakage_report,
        agreement_res=agreement_res,
        label_stats=label_stats,
        cv_summary=cv_summary,
        license_notes=license_notes,
        file_checksums=checksums,
    )

    result = {
        "mode": mode,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "public_test_count": len(public_test_rows),
        "synthetic_added": synthetic_added,
        "leakage_report": leakage_report,
        "cv_summary": cv_summary,
        "label_stats": label_stats,
        "card_path": card_path,
    }
    print(f"Build complete (mode={mode}): train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, public_test={len(public_test_rows)}, synthetic_added={synthetic_added}")
    if cv_summary:
        print("CV summary:", json.dumps(cv_summary))
    print("Leakage report:", json.dumps(leakage_report))
    return result


def main():
    parser = argparse.ArgumentParser(description="Build versioned VeriTrust AI dataset.")
    parser.add_argument("--db", default=None)
    parser.add_argument("--public-dir", default="data/public")
    parser.add_argument("--out-dir", default="data/dataset_v1")
    parser.add_argument("--card", default="DATASET_CARD.md")
    parser.add_argument("--version", default="dataset_v1")
    parser.add_argument("--max-synthetic-fraction", type=float, default=0.0)
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    args = parser.parse_args()
    build_dataset(
        db_path=args.db,
        public_dir=args.public_dir,
        out_dir=args.out_dir,
        card_path=args.card,
        version=args.version,
        max_synthetic_fraction=args.max_synthetic_fraction,
        similarity_threshold=args.similarity_threshold,
    )


if __name__ == "__main__":
    main()
