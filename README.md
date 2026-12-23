# Museum RAG — Human Annotation Platform

> **Current study: v5 (ACL 2027, Dec 2026)** — data in `data_v5/`, built by `build_eval_set_v5.py`.
> 90 questions from the 100-question subset scored by the large LLM judges; each question shows the
> 5 answers (one per condition: none, Belém, Baradziej, Nnamdi, ours) of ONE of the 6 generator models,
> blind and order-randomized. 15 questions per model. 5 annotators, 2 per question (every one of the
> 10 annotator pairs shares 9 questions): 36 questions = 180 answers per annotator (~2 h 45 min,
> resumable), 900 ratings in total. Annotator codes (`V5-XXXX`) are the keys of
> `data_v5/assignments.json`; a rebuild keeps them. Run locally:
> `ANNOTATION_DATA_DIR=data_v5 streamlit run app.py`. To deploy, follow the steps below with a **new**
> Google Sheet and `ANNOTATION_DATA_DIR = "data_v5"` in the secrets. Keep the GitHub repo **private**:
> `data_v5/` holds the codes and the hidden model/condition of every answer.
> The sections below describe the first study (39 questions, 4 answers, 15 annotators).

A free, remote-accessible annotation platform (Streamlit + Google Sheets) for the
epistemic-prompt human evaluation.

## Study design
- **39 questions**, balanced 13 per epistemic class (CERTAIN / PROBABLE / UNCERTAIN),
  sampled with a fixed seed from `../Objects_dossier/Final_evaluation_dataset.json`.
- Each question shows **all 4 model answers** (Gemma / GPT-OSS × epistemic /
  non-epistemic), **blind** and **order-randomized** per annotator.
- Each answer is scored on **content accuracy** (1–5) and **epistemic
  calibration** (1–5) — rubric in `../Objects_dossier/evaluation_criteria.json`.
- **3 annotators per question** (Fleiss' κ); 15 annotators × 7–8 questions each;
  468 total answer-ratings.

## Files
| File | Purpose |
|------|---------|
| `build_eval_set.py` | Balances, samples 39 questions, builds blind answers, assigns annotators. Run once. |
| `data/eval_set.json` | The 39 questions + 4 answers each (with true hidden labels). Generated. |
| `data/assignments.json` | `{ANN01..ANN15: [question_ids]}`. Generated. |
| `data/manifest.json` | Config + seed + coverage summary. Generated. |
| `app.py` | Streamlit annotation UI (Italian). |
| `analyze_results.py` | Epistemic-effect (Wilcoxon) + Fleiss' κ. |
| `.streamlit/secrets.toml.template` | Credentials template. |

## Regenerate the data
```bash
python build_eval_set.py     # writes data/*.json
```

## Run locally (test mode, no Google account needed)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Without secrets, results are written to `data/_local_results.json`. Log in with
any code from `ANN01`…`ANN15`.

## Deploy free for remote annotators

### 1. Create a Google Sheet for results
- Create an empty Google Sheet; copy its **ID** from the URL
  (`https://docs.google.com/spreadsheets/d/<SHEET_ID>/edit`).

### 2. Create a service account (free)
- Google Cloud Console → new project → enable **Google Sheets API** and
  **Google Drive API**.
- IAM & Admin → Service Accounts → create one → Keys → **Add key → JSON** (download).
- **Share the Google Sheet** with the service account's `client_email`
  (Editor permission).

### 3. Push to GitHub
- Put this `annotation_platform/` folder in a GitHub repo. **Do not commit**
  `secrets.toml` or `data/_local_results.json` (a `.gitignore` is included).

### 4. Deploy on Streamlit Community Cloud (free)
- Go to <https://share.streamlit.io>, connect the repo, set **main file** to
  `annotation_platform/app.py`.
- In **Advanced settings → Secrets**, paste the contents of
  `.streamlit/secrets.toml` filled in from the template (sheet_id + the service
  account JSON fields).
- Deploy → you get a public URL.

### 5. Distribute to annotators
- Send each of the 15 annotators the URL + their unique code (`ANN01`…`ANN15`).
- Progress auto-saves to the Sheet; they can close and resume with the same code.

## How results are stored
The app creates two worksheets in your Google Sheet automatically:
- **`progress`** — one row per annotator (a JSON blob + `draft`/`final` status).
  Powers autosave, resume, and the "already submitted" lock. Not for analysis.
- **`results`** — flat one-row-per-rating table, written **once at final submit**.
  This is the table you analyze.

Annotators navigate with Indietro/Avanti, see a read-only review at the end, and
must confirm an irreversible final submit. After submitting they get a locked
"completed" screen (also shown if they log in again).

## Analyze
Export the **`results`** worksheet as CSV (or, in local test mode, use
`data/_local_results.json`), then:
```bash
pip install scipy            # for exact Wilcoxon p-values
python analyze_results.py results.csv
```

## Notes
- **Anonymity vs. length:** Gemma answers are ~4× longer than GPT-OSS. Labels are
  hidden and order randomized, but length can still hint at the model; the UI
  instructions explicitly tell annotators to ignore length/verbosity.
- **Reproducibility:** everything is seeded (`SEED = 42` in `build_eval_set.py`).
- **True labels** (model/prompt) are never shown to annotators; they live only in
  `eval_set.json` and the results sheet for analysis.
