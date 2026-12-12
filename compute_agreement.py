"""
Inter-Labeler Agreement Calculator (Phase 8A).
Computes percent agreement, Cohen's kappa, and confusion matrix between two labelers
both WITH and WITHOUT 'unsure' labels.
"""

import argparse
import os
import sqlite3
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def _metrics_for_pairs(pairs, class_order):
    if not pairs:
        return {
            "overlap_count": 0,
            "percent_agreement": None,
            "cohen_kappa": None,
            "labels": class_order,
            "confusion_matrix": [],
        }
    y1 = [p[0] for p in pairs]
    y2 = [p[1] for p in pairs]
    agree = sum(1 for a, b in pairs if a == b)
    pct = round((agree / len(pairs)) * 100, 2)
    # Handle degenerate single-class edge case cleanly
    if len(set(y1) | set(y2)) <= 1:
        kappa = 1.0 if agree == len(pairs) else 0.0
    else:
        kappa = round(float(cohen_kappa_score(y1, y2, labels=class_order)), 4)
    cm = confusion_matrix(y1, y2, labels=class_order).tolist()
    return {
        "overlap_count": len(pairs),
        "percent_agreement": pct,
        "cohen_kappa": kappa,
        "labels": class_order,
        "confusion_matrix": cm,
    }


def compute_agreement(db_path=None, labeler_a=None, labeler_b=None):
    db_file = db_path or os.environ.get("VERITRUST_DB_PATH", "database.db")
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='labels'").fetchone()
        if not tbl:
            return {"ok": False, "message": "No 'labels' table found in database."}

        labelers = [
            r[0] for r in conn.execute("SELECT DISTINCT labeler_id FROM labels ORDER BY labeler_id").fetchall()
        ]
        if len(labelers) < 2:
            return {
                "ok": False,
                "labelers_found": labelers,
                "message": f"Fewer than two labelers found ({len(labelers)} found: {labelers}). Need at least 2 labelers to compute agreement.",
            }

        la = labeler_a or labelers[0]
        lb = labeler_b or labelers[1]
        if la not in labelers or lb not in labelers or la == lb:
            return {
                "ok": False,
                "labelers_found": labelers,
                "message": f"Invalid labeler pair ({la!r}, {lb!r}). Available labelers: {labelers}.",
            }

        map_a = {
            r["review_uid"]: r["label"]
            for r in conn.execute("SELECT review_uid, label FROM labels WHERE labeler_id = ?", (la,)).fetchall()
        }
        map_b = {
            r["review_uid"]: r["label"]
            for r in conn.execute("SELECT review_uid, label FROM labels WHERE labeler_id = ?", (lb,)).fetchall()
        }
    finally:
        conn.close()

    overlap_uids = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not overlap_uids:
        return {
            "ok": False,
            "labeler_a": la,
            "labeler_b": lb,
            "message": f"No overlapping reviews labeled by both '{la}' and '{lb}'.",
        }

    pairs_all = [(map_a[u], map_b[u]) for u in overlap_uids]
    pairs_no_unsure = [(a, b) for a, b in pairs_all if a != "unsure" and b != "unsure"]

    return {
        "ok": True,
        "labeler_a": la,
        "labeler_b": lb,
        "with_unsure": _metrics_for_pairs(pairs_all, ["likely_genuine", "likely_suspicious", "unsure"]),
        "without_unsure": _metrics_for_pairs(pairs_no_unsure, ["likely_genuine", "likely_suspicious"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute inter-labeler agreement (Cohen's kappa).")
    parser.add_argument("--db", default=None, help="Path to SQLite database.")
    parser.add_argument("--labeler-a", default=None)
    parser.add_argument("--labeler-b", default=None)
    args = parser.parse_args()

    res = compute_agreement(db_path=args.db, labeler_a=args.labeler_a, labeler_b=args.labeler_b)
    if not res["ok"]:
        print(res["message"])
        return

    print(f"Agreement between '{res['labeler_a']}' and '{res['labeler_b']}':")
    for key, title in [("with_unsure", "WITH 'unsure'"), ("without_unsure", "WITHOUT 'unsure'")]:
        m = res[key]
        print(f"\n--- {title} (n={m['overlap_count']}) ---")
        print(f"Percent agreement: {m['percent_agreement']}%")
        print(f"Cohen's kappa:     {m['cohen_kappa']}")
        print(f"Labels order:      {m['labels']}")
        print(f"Confusion matrix:  {m['confusion_matrix']}")


if __name__ == "__main__":
    main()
