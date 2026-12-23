"""
build_eval_set_v5.py — Human-evaluation set for the ACL 2027 v5 experiment (23 Dec 2026).

Design (decided with the user, 22-23 Dec 2026):
  * 90 questions, all from the 100-question subset already scored by the 3 large LLM judges
    (acl_generation/run_judges_v5.py::subset_100), so humans can be compared with all 7 judges.
    The subset has 33 CERTAIN / 33 PROBABLE / 34 UNCERTAIN: we keep every PROBABLE, 33 UNCERTAIN
    and 24 CERTAIN (CERTAIN answers sit near the ceiling for every method: fewer of them are needed).
  * Each question is shown with ONE generator model and its 5 answers (one per condition), blind and
    in a per-(annotator, question) random order. 15 questions per model: 4 CERTAIN + 11 PROBABLE/UNCERTAIN.
  * 5 annotators, 2 per question: each of the 10 annotator pairs gets 9 questions -> 36 questions
    (180 answers) per annotator, every pair overlaps (Krippendorff's alpha).
  * The source text shown is the oracle passage the models read, without tags, plus the gold answer
    (user, 23 Dec 2026: same information as the LLM judges); the model and the condition are never shown.

Output: ./data_v5/{eval_set,assignments,manifest}.json
Run:    ANNOTATION_DATA_DIR=data_v5 streamlit run app.py
"""

import collections
import itertools
import json
import os
import random
import secrets
import string
import sys

SEED = 20261223
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(HERE, "data_v5")
GEN_DIR = os.path.join(ROOT, "acl_generation", "outputs")

MODELS = ["gemma12", "gemma31", "qwen4", "qwen38next", "nemolight", "nemosuper"]
CONDITIONS = ["non_epistemic", "belem", "baradziej", "nnamdi", "epistemic_opus"]
KEEP = {"CERTAIN": 24, "PROBABLE": 33, "UNCERTAIN": 33}
N_ANNOTATORS = 5
MINUTES_PER_QUESTION = 4.5


def load_items():
    """Question, museum, language, expected level and the untagged passage, as the models saw them."""
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "acl_generation"))
    import export_prompts as ep  # same sources as the generation prompts
    items = {}
    for it, museum, passage in ep.load_items(allow_missing_tags=False):
        items[it["id"]] = {"id": it["id"], "museum": museum, "question": it["question"],
                           "gold_answer": it["gold_answer"], "expected_certainty": it["expected_certainty"],
                           "datum_type": it.get("datum_type"), "answer_chunk": passage["text"]}
    lang = {}
    with open(os.path.join(ROOT, "acl_generation", "prompts_v5.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            lang[r["item_id"]] = r["language"]
    for k in items:
        items[k]["language"] = lang[k]
    return items


def subset_100():
    path = os.path.join(ROOT, "Test_results", "Oracle_v5", "sonnet", "gemma12.jsonl")
    with open(path, encoding="utf-8") as f:
        return sorted({json.loads(line)["item_id"] for line in f})


def load_answers():
    out = {}
    for m in MODELS:
        with open(os.path.join(GEN_DIR, f"{m}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[r["uid"] + "|" + m] = r  # last row per uid wins, as in the judges
    return out


def pick_questions(items, sub, rnd):
    by = collections.defaultdict(list)
    for q in sub:
        by[items[q]["expected_certainty"]].append(q)
    chosen = []
    for lvl, n in KEEP.items():
        pool = sorted(by[lvl])
        rnd.shuffle(pool)
        chosen += pool[:n]
    return chosen


def assign_models(chosen, items, rnd):
    """15 questions per model, balanced by level (4 CERTAIN each) and, as far as possible, by museum."""
    model_of = {}
    o = rnd.randrange(len(MODELS))
    # PROBABLE and UNCERTAIN have 33 each (= 5 x 6 + 3): the 3 models that get a 6th PROBABLE are the
    # ones that do not get a 6th UNCERTAIN (offset + 3), so every model has 15 questions.
    offsets = {"CERTAIN": rnd.randrange(len(MODELS)), "PROBABLE": o, "UNCERTAIN": o + 3}
    for lvl in KEEP:
        qs = [q for q in chosen if items[q]["expected_certainty"] == lvl]
        qs.sort(key=lambda q: (items[q]["museum"], rnd.random()))  # spread museums across models
        for i, q in enumerate(qs):
            model_of[q] = MODELS[(i + offsets[lvl]) % len(MODELS)]
    cnt = collections.Counter(model_of.values())
    assert set(cnt.values()) == {15}, cnt
    return model_of


def assign_pairs(chosen, items, model_of, rnd, tries=20000):
    """Each of the 10 annotator pairs gets 9 questions; per pair at most 2 per model and 4 per level;
    per annotator 5-7 questions per model."""
    annot = list(range(N_ANNOTATORS))
    pairs = list(itertools.combinations(annot, 2))
    for _ in range(tries):
        qs = list(chosen)
        rnd.shuffle(qs)
        slots = {p: [] for p in pairs}
        ok = True
        for q in qs:
            m, lvl = model_of[q], items[q]["expected_certainty"]
            cands = [p for p in pairs if len(slots[p]) < 9
                     and sum(model_of[x] == m for x in slots[p]) < 2
                     and sum(items[x]["expected_certainty"] == lvl for x in slots[p]) < 4]
            if not cands:
                ok = False
                break
            p = min(cands, key=lambda p: (len(slots[p]), rnd.random()))
            slots[p].append(q)
        if not ok:
            continue
        per_ann = {a: collections.Counter() for a in annot}
        for p, xs in slots.items():
            for a in p:
                per_ann[a].update(model_of[x] for x in xs)
        if all(5 <= per_ann[a][m] <= 7 for a in annot for m in MODELS):
            return slots
    raise SystemExit("no balanced assignment found: raise tries or relax the constraints")


def new_code(used):
    alphabet = "".join(c for c in string.ascii_uppercase + string.digits if c not in "O0I1")
    while True:
        code = "V5-" + "".join(secrets.choice(alphabet) for _ in range(4))
        if code not in used:
            return code


def main():
    rnd = random.Random(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)
    items, answers = load_items(), load_answers()
    sub = subset_100()
    chosen = pick_questions(items, sub, rnd)
    model_of = assign_models(chosen, items, rnd)

    eval_set = []
    for q in chosen:
        m = model_of[q]
        rec = dict(items[q], model=m, answers=[])
        for c in CONDITIONS:
            a = answers[f"{q}|{c}|{m}"]
            text = (a.get("answer") or "").strip()
            if a.get("finish_reason") != "stop" or not text:
                raise SystemExit(f"{q} {m}/{c}: missing or truncated answer")
            rec["answers"].append({"answer_uid": f"{q}__{m}__{c}__v5", "model": m, "prompt": c, "text": text})
        eval_set.append(rec)

    slots = assign_pairs(chosen, items, model_of, rnd)
    # keep existing codes on a rebuild (they may already have been sent to annotators)
    old = os.path.join(DATA_DIR, "assignments.json")
    codes = list(json.load(open(old, encoding="utf-8"))) if os.path.exists(old) else []
    while len(codes) < N_ANNOTATORS:
        codes.append(new_code(set(codes)))
    assignments = {c: [] for c in codes}
    for (a, b), xs in slots.items():
        assignments[codes[a]] += xs
        assignments[codes[b]] += xs
    for c in codes:
        rnd.shuffle(assignments[c])

    with open(os.path.join(DATA_DIR, "eval_set.json"), "w", encoding="utf-8") as f:
        json.dump({"items": eval_set}, f, ensure_ascii=False, indent=2)
    with open(old, "w", encoding="utf-8") as f:
        json.dump(assignments, f, ensure_ascii=False, indent=2)

    cov = collections.Counter(q for qs in assignments.values() for q in qs)
    per_model = collections.Counter(model_of[q] for q in chosen)
    per_model_level = collections.Counter((model_of[q], items[q]["expected_certainty"]) for q in chosen)
    per_model_museum = collections.Counter((model_of[q], items[q]["museum"]) for q in chosen)
    n_q = len(assignments[codes[0]])
    manifest = {
        "seed": SEED, "source": "ACL 2027 v5 experiment (acl_generation/outputs), 100-question subset",
        "n_questions": len(eval_set), "n_answers_per_question": len(CONDITIONS), "n_annotators": N_ANNOTATORS,
        "show_gold": True,  # user, 23 Dec 2026: annotators see the gold answer, as the LLM judges do
        "coverage": 2, "coverage_per_question_ok": all(v == 2 for v in cov.values()) and len(cov) == len(eval_set),
        "questions_per_annotator": {c: len(qs) for c, qs in assignments.items()},
        "estimated_minutes_per_annotator": round(n_q * MINUTES_PER_QUESTION),
        "class_distribution": dict(collections.Counter(r["expected_certainty"] for r in eval_set)),
        "museum_distribution": dict(collections.Counter(r["museum"] for r in eval_set)),
        "questions_per_model": dict(per_model),
        "questions_per_model_level": {f"{m}|{l}": n for (m, l), n in sorted(per_model_level.items())},
        "questions_per_model_museum": {f"{m}|{k}": n for (m, k), n in sorted(per_model_museum.items())},
        "pairs": {f"{codes[a]}+{codes[b]}": len(xs) for (a, b), xs in slots.items()},
        "total_ratings": len(eval_set) * len(CONDITIONS) * 2,
    }
    with open(os.path.join(DATA_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
