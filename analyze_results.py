"""
analyze_results.py — Analysis of the collected human annotations.

Reads results either from a local file (data/_local_results.json) or from an
exported CSV of the Google Sheet (pass the path as argv[1]). Computes:

  * The epistemic-prompt effect: epistemic vs non-epistemic answers, on both
    accuracy and calibration, via paired Wilcoxon signed-rank tests (paired on
    the same question x model x annotator). Reported overall, per class, per model.
  * Inter-annotator agreement (Fleiss' kappa) per criterion, since each question's
    4 answers are rated by the 3 annotators assigned to that question.

Usage:
  python analyze_results.py                 # uses data/_local_results.json
  python analyze_results.py results.csv     # uses an exported sheet CSV
"""

import csv
import json
import os
import sys
from collections import defaultdict
from itertools import combinations
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, "data", "_local_results.json")

CRITERIA = ["accuracy_score", "epistemic_calibration_score"]


def load_rows(path):
    if path and path.endswith(".csv"):
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
    for r in rows:
        for c in CRITERIA:
            r[c] = int(r[c])
    return rows


def wilcoxon(diffs):
    """Wilcoxon signed-rank test; falls back gracefully if scipy is absent."""
    diffs = [d for d in diffs if d != 0]
    if not diffs:
        return None
    try:
        from scipy.stats import wilcoxon as wx
        stat, p = wx(diffs)
        return {"n": len(diffs), "median_diff": sorted(diffs)[len(diffs)//2], "p": p}
    except ImportError:
        return {"n": len(diffs), "median_diff": sorted(diffs)[len(diffs)//2],
                "p": "scipy not installed"}


def fleiss_kappa(table):
    """table: list of rows, each row = list of counts per category (sum = n_raters)."""
    if not table:
        return None
    n_items = len(table)
    n_raters = sum(table[0])
    n_cat = len(table[0])
    p_cat = [sum(row[j] for row in table) / (n_items * n_raters) for j in range(n_cat)]
    P_i = [(sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1))
           for row in table]
    P_bar = mean(P_i)
    P_e = sum(p * p for p in p_cat)
    if P_e == 1:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


def epistemic_effect(rows, label):
    # pair epistemic vs non_epistemic on (question, model, annotator)
    paired = defaultdict(dict)
    for r in rows:
        key = (r["question_id"], r["model"], r["annotator"])
        paired[key][r["prompt"]] = r
    print(f"\n=== Epistemic-prompt effect — {label} ===")
    for crit in CRITERIA:
        diffs = [p["epistemic"][crit] - p["non_epistemic"][crit]
                 for p in paired.values()
                 if "epistemic" in p and "non_epistemic" in p]
        res = wilcoxon(diffs)
        mean_e = mean([p["epistemic"][crit] for p in paired.values() if "epistemic" in p])
        mean_n = mean([p["non_epistemic"][crit] for p in paired.values() if "non_epistemic" in p])
        print(f"  {crit}: mean epist={mean_e:.2f} vs non-epist={mean_n:.2f}  "
              f"(diff)  {res}")


def agreement(rows):
    print("\n=== Inter-annotator agreement (Fleiss' kappa) ===")
    for crit in CRITERIA:
        # one "item" per (question, answer_uid); raters = the 3 annotators
        by_target = defaultdict(list)
        for r in rows:
            by_target[(r["question_id"], r["answer_uid"])].append(r[crit])
        table = []
        for scores in by_target.values():
            if len(scores) < 2:
                continue
            counts = [0] * 5  # categories 1..5
            for s in scores:
                counts[s - 1] += 1
            table.append(counts)
        # Fleiss requires equal n_raters per item; keep the modal coverage
        if table:
            modal = max(set(sum(t) for t in table), key=lambda n: sum(1 for t in table if sum(t) == n))
            table = [t for t in table if sum(t) == modal]
            k = fleiss_kappa(table)
            print(f"  {crit}: Fleiss' kappa = {k:.3f}  (n_targets={len(table)}, raters={modal})")
        else:
            print(f"  {crit}: not enough overlapping ratings")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else LOCAL
    if not os.path.exists(path):
        sys.exit(f"No results file at {path}. Collect annotations first.")
    rows = load_rows(path)
    print(f"Loaded {len(rows)} answer-ratings from {os.path.basename(path)}")

    epistemic_effect(rows, "overall")
    for cls in ["CERTAIN", "PROBABLE", "UNCERTAIN"]:
        sub = [r for r in rows if r["expected_certainty"] == cls]
        if sub:
            epistemic_effect(sub, f"class={cls}")
    for m in ["gemma", "gpt_oss"]:
        sub = [r for r in rows if r["model"] == m]
        if sub:
            epistemic_effect(sub, f"model={m}")

    agreement(rows)


if __name__ == "__main__":
    main()
