"""
build_eval_set.py — Prepare the human-evaluation set for the annotation platform.

Pipeline:
  1. Load Final_evaluation_dataset.json (207 items).
  2. Balance by random downsampling to the smallest class, then draw N_PER_CLASS
     items per epistemic class (CERTAIN / PROBABLE / UNCERTAIN) -> EVAL set.
  3. For each item, package the 4 model answers (gemma/gpt_oss x epistemic/non_epistemic)
     each with a stable answer_uid and its TRUE (hidden) labels.
  4. Assign each question to exactly COVERAGE distinct annotators, load-balanced
     across N_ANNOTATORS (each gets 7-8 questions).

Outputs (in ./data):
  - eval_set.json      : the 39 selected questions + 4 answers each (with true labels)
  - assignments.json   : {annotator_code: [question_id, ...]}
  - manifest.json      : config + seed + summary for reproducibility

The display ORDER of the 4 answers (Risposta A/B/C/D) is NOT stored here; the app
derives it deterministically per (annotator, question) so position is reproducible
yet decoupled from the true model/prompt identity. The true labels live only in
eval_set.json (backend) and the results sheet, never shown to annotators.
"""

import json
import os
import random
from collections import Counter, defaultdict

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SEED = 42
N_PER_CLASS = 13          # 13 x 3 classes = 39 questions
N_ANNOTATORS = 15
COVERAGE = 3              # annotators per question
CLASSES = ["CERTAIN", "PROBABLE", "UNCERTAIN"]

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "Objects_dossier", "Final_evaluation_dataset.json")
DATA_DIR = os.path.join(HERE, "data")

# (model, prompt, source_field)
ANSWER_SPECS = [
    ("gemma",   "epistemic",     "gemma_epistemic_answer"),
    ("gemma",   "non_epistemic", "gemma_non_epistemic_answer"),
    ("gpt_oss", "epistemic",     "gpt_oss_epistemic_answer"),
    ("gpt_oss", "non_epistemic", "gpt_oss_non_epistemic_answer"),
]

KEEP_FIELDS = [
    "id", "object_no", "object_name", "inventory", "datum_type",
    "question", "gold_answer", "expected_certainty", "answer_chunk",
]


def main():
    rnd = random.Random(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)

    with open(SOURCE, encoding="utf-8") as f:
        items = json.load(f)["items"]

    # --- group by class & sample N_PER_CLASS ------------------------------- #
    by_class = defaultdict(list)
    for it in items:
        by_class[it["expected_certainty"]].append(it)

    for c in CLASSES:
        if len(by_class[c]) < N_PER_CLASS:
            raise SystemExit(f"Class {c} has only {len(by_class[c])} items (<{N_PER_CLASS})")

    selected = []
    for c in CLASSES:
        pool = sorted(by_class[c], key=lambda x: x["id"])  # deterministic base order
        rnd.shuffle(pool)
        selected.extend(pool[:N_PER_CLASS])
    rnd.shuffle(selected)

    # --- build eval_set with packaged answers ------------------------------ #
    eval_set = []
    for it in selected:
        answers = []
        for model, prompt, field in ANSWER_SPECS:
            answers.append({
                "answer_uid": f"{it['id']}__{model}__{prompt}",
                "model": model,
                "prompt": prompt,
                "text": it[field].strip(),
            })
        record = {k: it[k] for k in KEEP_FIELDS}
        record["answers"] = answers
        eval_set.append(record)

    # --- assign COVERAGE distinct annotators per question ------------------ #
    annotators = [f"ANN{i:02d}" for i in range(1, N_ANNOTATORS + 1)]
    loads = {a: 0 for a in annotators}
    assignments = {a: [] for a in annotators}

    q_order = [r["id"] for r in eval_set]
    rnd.shuffle(q_order)
    for qid in q_order:
        # pick COVERAGE least-loaded annotators, random tie-break
        chosen = sorted(annotators, key=lambda a: (loads[a], rnd.random()))[:COVERAGE]
        for a in chosen:
            assignments[a].append(qid)
            loads[a] += 1

    # shuffle each annotator's question order for variety
    for a in annotators:
        rnd.shuffle(assignments[a])

    # --- write outputs ----------------------------------------------------- #
    with open(os.path.join(DATA_DIR, "eval_set.json"), "w", encoding="utf-8") as f:
        json.dump({"items": eval_set}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(DATA_DIR, "assignments.json"), "w", encoding="utf-8") as f:
        json.dump(assignments, f, ensure_ascii=False, indent=2)

    # coverage check
    cov = Counter()
    for a, qs in assignments.items():
        for q in qs:
            cov[q] += 1

    manifest = {
        "seed": SEED,
        "n_per_class": N_PER_CLASS,
        "n_questions": len(eval_set),
        "n_annotators": N_ANNOTATORS,
        "coverage": COVERAGE,
        "class_distribution": dict(Counter(r["expected_certainty"] for r in eval_set)),
        "load_per_annotator": {a: len(qs) for a, qs in assignments.items()},
        "coverage_per_question_ok": all(v == COVERAGE for v in cov.values()),
        "min_coverage": min(cov.values()),
        "max_coverage": max(cov.values()),
        "total_evaluations": len(eval_set) * COVERAGE * len(ANSWER_SPECS),
    }
    with open(os.path.join(DATA_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
