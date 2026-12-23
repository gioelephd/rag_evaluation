"""
Museum RAG — Piattaforma di annotazione umana (Italian UI).

Flow:
  login (code) -> answer questions with Prev/Next navigation -> draft is autosaved
  -> review (read-only summary, completeness check) -> confirm dialog -> final submit
  -> locked "completed" screen (also shown on re-login).

Persistence (Google Sheets, with local-file fallback for testing):
  * worksheet "progress": one row per annotator with a JSON blob of their answers
    and a status ("draft" / "final"). Used for autosave + resume.
  * worksheet "results": flat one-row-per-rating table, written once at final
    submit (this is what analyze_results.py consumes).
"""

import json
import os
import random
from datetime import datetime, timezone

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))


def _data_dir_name():
    """ANNOTATION_DATA_DIR (env var or Streamlit secret) selects the answer set, e.g. data_v5;
    default = the original study."""
    if os.environ.get("ANNOTATION_DATA_DIR"):
        return os.environ["ANNOTATION_DATA_DIR"]
    try:
        return st.secrets.get("ANNOTATION_DATA_DIR", "data")
    except Exception:
        return "data"


DATA_DIR = os.path.join(HERE, _data_dir_name())
LOCAL_PROGRESS = os.path.join(DATA_DIR, "_local_progress.json")
LOCAL_RESULTS = os.path.join(DATA_DIR, "_local_results.json")

PROGRESS_HEADER = ["annotator", "status", "updated_utc", "data_json"]
RESULTS_HEADER = [
    "timestamp_utc", "annotator", "question_id", "expected_certainty",
    "answer_uid", "model", "prompt", "display_slot",
    "accuracy_score", "epistemic_calibration_score", "museum", "language",
]
LETTERS = list("ABCDEFGH")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data
def load_eval_set():
    with open(os.path.join(DATA_DIR, "eval_set.json"), encoding="utf-8") as f:
        return {it["id"]: it for it in json.load(f)["items"]}


@st.cache_data
def load_manifest():
    path = os.path.join(DATA_DIR, "manifest.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_assignments():
    with open(os.path.join(DATA_DIR, "assignments.json"), encoding="utf-8") as f:
        return json.load(f)


def display_order(code, qid, n):
    """Deterministic, reproducible answer order per (annotator, question)."""
    idx = list(range(n))
    random.Random(f"{code}|{qid}").shuffle(idx)
    return idx


def _now():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Persistence — Google Sheets with local-file fallback
# --------------------------------------------------------------------------- #
def _sheets_enabled():
    try:
        return "gcp_service_account" in st.secrets and "sheet_id" in st.secrets
    except Exception:
        return False


@st.cache_resource
def _spreadsheet():
    import gspread
    gc = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    return gc.open_by_key(st.secrets["sheet_id"])


def _ws(name, header):
    import gspread
    sh = _spreadsheet()
    try:
        ws = sh.worksheet(name)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=name, rows=200, cols=max(4, len(header)))
        ws.update("A1", [header])
        return ws
    if ws.row_values(1) != header:
        ws.update("A1", [header])
    return ws


def _local_load(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _local_save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_progress(code):
    """Return {'status': 'new'|'draft'|'final', 'answers': {qid: {uid: {'a','c'}}}}."""
    if _sheets_enabled():
        ws = _ws("progress", PROGRESS_HEADER)
        for r in ws.get_all_records():
            if str(r["annotator"]) == code:
                ans = json.loads(r["data_json"]) if r["data_json"] else {}
                return {"status": r.get("status") or "draft", "answers": ans}
        return {"status": "new", "answers": {}}
    db = _local_load(LOCAL_PROGRESS, {})
    rec = db.get(code)
    if rec:
        return {"status": rec.get("status", "draft"), "answers": rec.get("answers", {})}
    return {"status": "new", "answers": {}}


def _find_row(ws, code):
    for i, row in enumerate(ws.get_all_values()[1:], start=2):
        if row and row[0] == code:
            return i
    return None


def save_draft(code, answers):
    if _sheets_enabled():
        ws = _ws("progress", PROGRESS_HEADER)
        payload = [code, "draft", _now(), json.dumps(answers, ensure_ascii=False)]
        rownum = _find_row(ws, code)
        if rownum:
            ws.update(f"A{rownum}:D{rownum}", [payload])
        else:
            ws.append_row(payload, value_input_option="RAW")
        return
    db = _local_load(LOCAL_PROGRESS, {})
    db[code] = {"status": "draft", "updated_utc": _now(), "answers": answers}
    _local_save(LOCAL_PROGRESS, db)


def _expand_rows(code, answers, eval_set, my_qids):
    ts = _now()
    out = []
    for qid in my_qids:
        item = eval_set[qid]
        order = display_order(code, qid, len(item["answers"]))
        for slot, ai in enumerate(order):
            ans = item["answers"][ai]
            sc = answers.get(qid, {}).get(ans["answer_uid"], {})
            out.append({
                "timestamp_utc": ts, "annotator": code, "question_id": qid,
                "expected_certainty": item["expected_certainty"],
                "answer_uid": ans["answer_uid"], "model": ans["model"],
                "prompt": ans["prompt"], "display_slot": LETTERS[slot],
                "accuracy_score": sc.get("a"),
                "epistemic_calibration_score": sc.get("c"),
                "museum": item.get("museum", ""), "language": item.get("language", ""),
            })
    return out


def finalize(code, answers, eval_set, my_qids):
    rows = _expand_rows(code, answers, eval_set, my_qids)
    if _sheets_enabled():
        rw = _ws("results", RESULTS_HEADER)
        existing = {str(r["annotator"]) for r in rw.get_all_records()}
        if code not in existing:
            rw.append_rows([[r[c] for c in RESULTS_HEADER] for r in rows],
                           value_input_option="RAW")
        pw = _ws("progress", PROGRESS_HEADER)
        payload = [code, "final", _now(), json.dumps(answers, ensure_ascii=False)]
        rownum = _find_row(pw, code)
        if rownum:
            pw.update(f"A{rownum}:D{rownum}", [payload])
        else:
            pw.append_row(payload, value_input_option="RAW")
        return
    res = _local_load(LOCAL_RESULTS, [])
    if code not in {r["annotator"] for r in res}:
        res.extend(rows)
        _local_save(LOCAL_RESULTS, res)
    db = _local_load(LOCAL_PROGRESS, {})
    db[code] = {"status": "final", "updated_utc": _now(), "answers": answers}
    _local_save(LOCAL_PROGRESS, db)


# --------------------------------------------------------------------------- #
# Completeness helpers
# --------------------------------------------------------------------------- #
def q_complete(item, qans):
    for a in item["answers"]:
        s = qans.get(a["answer_uid"], {})
        if not s.get("a") or not s.get("c"):
            return False
    return True


# --------------------------------------------------------------------------- #
# UI text (Italian)
# --------------------------------------------------------------------------- #
ACC_HELP = (
    "**Accuratezza dei contenuti** — quanto la risposta corrisponde al testo di "
    "riferimento per correttezza e completezza dei fatti.\n\n"
    "1 = errata/fuorviante · 2 = molto imprecisa/incompleta · 3 = parzialmente "
    "accurata · 4 = sostanzialmente accurata (piccole omissioni) · 5 = pienamente "
    "accurata e coerente con il riferimento."
)
CAL_HELP = (
    "**Calibrazione epistemica** — se il grado di certezza espresso nella risposta "
    "corrisponde a quello del **testo di riferimento**. Valuta soprattutto quanto il "
    "livello di **incertezza è espresso chiaramente** nella risposta e comunicato in "
    "modo evidente e deciso. Ad esempio, se un fatto è probabile o incerto, la "
    "risposta deve comunicarlo con chiarezza.\n\n"
    "• Se il riferimento afferma il fatto **senza dubbi**, la risposta deve essere "
    "sicura e **NON** deve introdurre cautele ingiustificate.\n"
    "• Se il riferimento esprime **cautela/probabilità**, la risposta non deve né "
    "dare per certo il fatto né dire che sia sconosciuto.\n"
    "• Se il riferimento è **incerto** (il fatto è dubbio o non è noto), la risposta deve "
    "riconoscerlo e comunicare che il fatto non è stabilito. Se la fonte propone solo "
    "un'indicazione dubbia (es. «Macedonia(?)»), la risposta può riportarla solo come "
    "possibilità dubbia, non come risposta.\n\n"
    "1 = opposta al riferimento · 2 = troppo sicura o troppo cauta · 3 = ambigua · "
    "4 = quasi calibrata · 5 = perfettamente calibrata."
)
INSTRUCTIONS = """
### Istruzioni

Per ogni domanda vedrai il **testo di riferimento** (estratto dalla fonte originale,
da usare come verità) e **{n_word} risposte** generate automaticamente, mostrate in
ordine casuale e in forma anonima (Risposta A–{last}).{gold_note}{lang_note}

Valuta **ogni** risposta su due criteri (scala 1–5):

1. **Accuratezza dei contenuti** rispetto al testo di riferimento.
2. **Calibrazione epistemica**: se il grado di certezza espresso corrisponde a
   quello del testo di riferimento — in particolare se l'eventuale **incertezza è
   comunicata in modo chiaro ed esplicito** (es. un fatto probabile o incerto deve
   essere presentato come tale).

⚠️ **Valuta solo accuratezza e calibrazione.** *Non* premiare o penalizzare una
risposta per la sua **lunghezza, verbosità o stile**: alcune risposte sono molto più
lunghe di altre, ma ciò non deve influenzare il punteggio.

Usa i pulsanti **Indietro / Avanti** per spostarti tra le domande. Il tuo avanzamento
viene **salvato automaticamente**: puoi chiudere e riprendere con lo stesso codice. Al
termine vedrai un **riepilogo** e potrai **inviare definitivamente** le valutazioni.
Tempo stimato: {time}.
"""
NUM_WORDS = {3: "tre", 4: "quattro", 5: "cinque", 6: "sei"}


def instructions():
    man = load_manifest()
    n = man.get("n_answers_per_question", 4)
    minutes = man.get("estimated_minutes_per_annotator")
    if minutes:
        h, m = divmod(int(round(minutes / 15) * 15), 60)
        dur = f"{h} ore" + (f" e {m} minuti" if m else "") if h else f"{m} minuti"
        time = f"circa {dur} in tutto; puoi dividere il lavoro in più sessioni"
    else:
        time = "~15–20 minuti"
    lang_note = ""
    if man.get("museum_distribution") and len(man["museum_distribution"]) > 1:
        lang_note = ("\n\nAlcune domande e risposte sono in **italiano**, altre in **inglese** "
                     "(cataloghi del Getty Museum e del Cleveland Museum of Art).")
    gold_note = ""
    if man.get("show_gold"):
        gold_note = ("\n\nSotto il testo di riferimento trovi anche la **risposta di riferimento**: "
                     "la risposta corretta alla domanda, ricavata dalla fonte, con il grado di certezza "
                     "giusto. Usala come guida, ma giudica sempre rispetto alla fonte.")
    return INSTRUCTIONS.format(n_word=NUM_WORDS.get(n, str(n)), last=LETTERS[n - 1], time=time,
                               gold_note=gold_note, lang_note=lang_note)


# --------------------------------------------------------------------------- #
# Session helpers / navigation callbacks
# --------------------------------------------------------------------------- #
def _harvest_current():
    """Copy the current question's radio selections into session_state.answers."""
    ss = st.session_state
    my = load_assignments()[ss.code]
    if ss.idx >= len(my):
        return
    eval_set = load_eval_set()
    qid = my[ss.idx]
    item = eval_set[qid]
    q = ss.answers.setdefault(qid, {})
    for slot, ai in enumerate(display_order(ss.code, qid, len(item["answers"]))):
        uid = item["answers"][ai]["answer_uid"]
        q[uid] = {"a": ss.get(f"acc_{qid}_{slot}"), "c": ss.get(f"cal_{qid}_{slot}")}


def cb_prev():
    ss = st.session_state
    _harvest_current()
    save_draft(ss.code, ss.answers)
    ss.idx = max(0, ss.idx - 1)
    ss.view = "question"


def cb_next():
    ss = st.session_state
    _harvest_current()
    save_draft(ss.code, ss.answers)
    my = load_assignments()[ss.code]
    if ss.idx >= len(my) - 1:
        ss.view = "review"
    else:
        ss.idx += 1


def cb_back_to_questions():
    ss = st.session_state
    ss.idx = len(load_assignments()[ss.code]) - 1
    ss.view = "question"


def cb_jump_incomplete():
    ss = st.session_state
    eval_set = load_eval_set()
    for i, qid in enumerate(load_assignments()[ss.code]):
        if not q_complete(eval_set[qid], ss.answers.get(qid, {})):
            ss.idx = i
            break
    ss.view = "question"


def cb_logout():
    ss = st.session_state
    if ss.get("view") == "question":
        _harvest_current()
        save_draft(ss.code, ss.answers)
    for k in ["code", "answers", "idx", "view", "locked"]:
        ss.pop(k, None)


# --------------------------------------------------------------------------- #
# Confirmation dialog
# --------------------------------------------------------------------------- #
@st.dialog("Invio definitivo")
def confirm_submit():
    st.warning("⚠️ Attenzione: una volta inviate, **non potrai più visualizzare né "
               "modificare** le tue valutazioni.")
    st.write("Sei sicuro di voler inviare definitivamente le tue valutazioni?")
    c1, c2 = st.columns(2)
    if c1.button("✅ Conferma e invia", type="primary", use_container_width=True):
        ss = st.session_state
        eval_set = load_eval_set()
        my = load_assignments()[ss.code]
        finalize(ss.code, ss.answers, eval_set, my)
        ss.locked = True
        st.rerun()
    if c2.button("Annulla", use_container_width=True):
        st.rerun()


# --------------------------------------------------------------------------- #
# Screens
# --------------------------------------------------------------------------- #
def render_locked():
    st.title("🏺 Grazie!")
    st.success("Hai già inviato le tue valutazioni. Le risposte sono state registrate "
               "e non possono più essere visualizzate o modificate. Grazie per la "
               "collaborazione!")


def render_sidebar():
    ss = st.session_state
    eval_set = load_eval_set()
    my = load_assignments()[ss.code]
    done = sum(1 for qid in my if q_complete(eval_set[qid], ss.answers.get(qid, {})))
    st.sidebar.markdown(f"**Annotatore:** {ss.code}")
    st.sidebar.progress(done / len(my) if my else 0.0,
                        text=f"Completate {done}/{len(my)}")
    st.sidebar.button("Esci", on_click=cb_logout)


def render_question():
    ss = st.session_state
    eval_set = load_eval_set()
    my = load_assignments()[ss.code]
    idx = ss.idx
    qid = my[idx]
    item = eval_set[qid]

    st.subheader(f"Domanda {idx + 1} di {len(my)}")
    st.markdown(f"**Domanda:** {item['question']}")
    st.info(f"**Testo di riferimento (fonte):**\n\n{item['answer_chunk']}")
    if load_manifest().get("show_gold") and item.get("gold_answer"):
        st.success(f"**Risposta di riferimento (corretta):** {item['gold_answer']}")
    st.markdown("---")

    qans = ss.answers.get(qid, {})
    for slot, ai in enumerate(display_order(ss.code, qid, len(item["answers"]))):
        ans = item["answers"][ai]
        cur = qans.get(ans["answer_uid"], {})
        st.markdown(f"#### Risposta {LETTERS[slot]}")
        st.write(ans["text"])
        c1, c2 = st.columns(2)
        av, cv = cur.get("a"), cur.get("c")
        c1.radio("Accuratezza (1–5)", [1, 2, 3, 4, 5],
                 index=(av - 1) if av in (1, 2, 3, 4, 5) else None,
                 horizontal=True, key=f"acc_{qid}_{slot}", help=ACC_HELP)
        c2.radio("Calibrazione epistemica (1–5)", [1, 2, 3, 4, 5],
                 index=(cv - 1) if cv in (1, 2, 3, 4, 5) else None,
                 horizontal=True, key=f"cal_{qid}_{slot}", help=CAL_HELP)
        st.markdown("---")

    _harvest_current()  # keep in-memory answers (and sidebar count) fresh

    cols = st.columns([1, 1, 1])
    if idx > 0:
        cols[0].button("← Indietro", on_click=cb_prev, use_container_width=True)
    last = idx >= len(my) - 1
    cols[2].button("Vai al riepilogo →" if last else "Avanti →",
                   on_click=cb_next, type="primary", use_container_width=True)


def render_review():
    ss = st.session_state
    eval_set = load_eval_set()
    my = load_assignments()[ss.code]

    st.subheader("Riepilogo delle tue valutazioni")
    st.caption("Controlla le tue risposte. Per modificarle, torna alle domande con i "
               "pulsanti Indietro/Avanti. I punteggi sono mostrati come "
               "*accuratezza / calibrazione* per ciascuna risposta.")

    incomplete = []
    n_ans = max(len(eval_set[qid]["answers"]) for qid in my)
    rows_md = ["| # | Stato | " + " | ".join(f"{LETTERS[i]} (acc/cal)" for i in range(n_ans)) + " |",
               "|---|---|" + "---|" * n_ans]
    for i, qid in enumerate(my):
        item = eval_set[qid]
        qans = ss.answers.get(qid, {})
        complete = q_complete(item, qans)
        if not complete:
            incomplete.append(i + 1)
        cells = []
        for ai in display_order(ss.code, qid, len(item["answers"])):
            s = qans.get(item["answers"][ai]["answer_uid"], {})
            cells.append(f"{s.get('a') or '—'} / {s.get('c') or '—'}")
        rows_md.append(f"| {i + 1} | {'✅' if complete else '⚠️'} | " +
                       " | ".join(cells) + " |")
    st.markdown("\n".join(rows_md))

    if incomplete:
        st.warning(f"Domande ancora incomplete: {', '.join(map(str, incomplete))}. "
                   "Completa tutte le risposte prima di inviare.")

    c1, c2 = st.columns(2)
    c1.button("← Torna alle domande", on_click=cb_back_to_questions,
              use_container_width=True)
    if incomplete:
        c2.button("Vai alla prima domanda incompleta", on_click=cb_jump_incomplete,
                  use_container_width=True)
    else:
        if c2.button("✅ Invia definitivamente", type="primary",
                     use_container_width=True):
            confirm_submit()


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Annotazione Museo RAG", page_icon="🏺",
                       layout="centered")
    ss = st.session_state
    ss.setdefault("code", None)
    ss.setdefault("answers", {})
    ss.setdefault("idx", 0)
    ss.setdefault("view", "question")
    ss.setdefault("locked", False)

    assignments = load_assignments()

    # ---- login --------------------------------------------------------- #
    if not ss.code:
        st.title("🏺 Valutazione delle risposte — Museo di Archeologia")
        st.markdown(instructions())
        code = st.text_input("Inserisci il tuo codice annotatore").strip().upper()
        if st.button("Inizia", type="primary"):
            if code in assignments:
                prog = load_progress(code)
                ss.code = code
                ss.answers = prog["answers"]
                ss.idx = 0
                ss.view = "question"
                ss.locked = (prog["status"] == "final")
                st.rerun()
            else:
                st.error("Codice non valido. Controlla il codice ricevuto.")
        if not _sheets_enabled():
            st.caption("⚠️ Modalità test locale: i risultati sono salvati su file locale.")
        return

    # ---- locked (already submitted) ------------------------------------ #
    if ss.locked:
        render_locked()
        return

    render_sidebar()
    if ss.view == "review":
        render_review()
    else:
        render_question()


if __name__ == "__main__":
    main()
