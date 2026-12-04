"""Evaluate retrieval and answers on the hand-checked questions in eval/questions.jsonl.

Run with:
    python -m parlamint_rag.evaluate --retrieval-only     # fast: Qdrant + query embeddings only
    python -m parlamint_rag.evaluate                      # also generates all answers (slow on CPU)
    python -m parlamint_rag.evaluate --resume             # continue an interrupted run
    python -m parlamint_rag.evaluate --tag fix            # suffix for all result files, e.g.
                                                          # retrieval_fix.csv, answers_<model>_fix.csv
    python -m parlamint_rag.evaluate --summarize eval/results/answers_qwen3-1.7b.csv
                                                          # after rating the answers by hand
    RERANK_MODEL="" python -m parlamint_rag.evaluate ...  # vector search only, without reranker
    python -m parlamint_rag.evaluate --gate eval/results/answers_qwen3-1.7b_rerank.csv
                                                          # best reranker score per question and
                                                          # simulated relevance gate (~4 min)
    python -m parlamint_rag.evaluate --auto-filters ...   # filters detected from the question
                                                          # text, as in the app (default: party
                                                          # and year as set in questions.jsonl)
    python -m parlamint_rag.evaluate --trim eval/results/answers_qwen3-1.7b_rerank.csv
                                                          # remove trailing uncited sentences from
                                                          # an earlier run (no LLM), write *_trim.csv

Retrieval metrics (answerable questions only, relevance on speech level):
    Recall@k  share of questions with at least one gold speech among the top k chunks
              (also called hit rate; with one gold speech it equals classic recall)
    MRR       mean of 1/rank of the first gold speech (0 if not in the top 10)

Answer metrics:
    automatic  abstention on unanswerable questions, citations present and valid,
               does the answer cite a gold speech
    manual     columns `faithful` and `correct` in the answers CSV, filled in by hand (1/0)
"""

import argparse
import json
import time
from pathlib import Path

import ollama
import pandas as pd

from parlamint_rag import config
from parlamint_rag.verify import trim_trailing_uncited

KS = (1, 5, 10)
ABSTENTION_MARKER = config.ABSTENTION_MARKER
# Semicolon + UTF-8 with BOM: opens correctly in German Excel for manual rating
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig", "index": False}


def load_questions(path: Path = config.QUESTIONS_PATH) -> list[dict]:
    """Read the evaluation questions (one JSON object per line)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_filters(rag, q: dict, auto: bool) -> dict:
    """Search filters for one question. Default: party and year as set in questions.jsonl
    (as if the user had chosen them). With auto: speaker and party detected from the
    question text and no year, as in the app."""
    if not auto:
        return {"party": q["party"], "year": q["year"], "speakers": []}
    detected = rag.detect(q["question"])
    return {"party": detected["party"], "year": None, "speakers": detected["speakers"]}


def describe(filters: dict) -> str:
    """Filters as short text for the result files, e.g. "party=ÖVP; year=2021"."""
    return "; ".join(f"{key}={' / '.join(value) if isinstance(value, list) else value}"
                     for key, value in filters.items() if value)


def first_relevant_rank(retrieved_speech_ids: list[str], gold: set[str]) -> int | None:
    """Rank (1-based) of the first retrieved chunk that belongs to a gold speech."""
    for rank, speech_id in enumerate(retrieved_speech_ids, start=1):
        if speech_id in gold:
            return rank
    return None


# --- Retrieval --------------------------------------------------------------

def evaluate_retrieval(rag, questions: list[dict], auto: bool = False) -> pd.DataFrame:
    """Rank of the first gold speech in the top 10 for every answerable question, plus Recall@k and MRR."""
    rows = []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        filters = question_filters(rag, q, auto)
        start = time.perf_counter()
        hits = rag.retrieve(q["question"], k=max(KS), **filters)
        seconds = time.perf_counter() - start
        retrieved = [h.payload["speech_id"] for h in hits]
        rank = first_relevant_rank(retrieved, set(q["gold_speech_ids"]))
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                     "filters": describe(filters),
                     "rank": rank, "top1_speech_id": retrieved[0] if retrieved else None,
                     "seconds": round(seconds, 2)})
    df = pd.DataFrame(rows)
    for k in KS:
        df[f"Recall@{k}"] = df["rank"].le(k)          # missing rank -> False
    df["MRR"] = (1 / df["rank"]).fillna(0.0)
    return df


def retrieval_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean Recall@k and MRR over all answerable questions and per question type."""
    metrics = [f"Recall@{k}" for k in KS] + ["MRR"]
    summary = pd.concat([df[metrics].mean().to_frame("all").T, df.groupby("type")[metrics].mean()])
    summary.insert(0, "n", [len(df)] + df.groupby("type").size().tolist())
    return summary.round(2)


# --- Answers ----------------------------------------------------------------

def is_abstention(answer: str) -> bool:
    """Lenient: the answer contains the no-answer sentence (possibly after other text)."""
    return ABSTENTION_MARKER in answer


def is_clean_abstention(answer: str) -> bool:
    """Strict: the answer is only the no-answer sentence, as the prompt asks."""
    return answer.strip().strip("\"„“'") == config.NO_ANSWER


def answer_with_retry(rag, q: dict, auto: bool = False, attempts: int = 3, wait: int = 15) -> dict:
    """The Ollama runner occasionally crashes on the small CPU machine ("unexpected EOF").
    Ollama restarts it on the next request, so waiting and asking again usually works."""
    # auto: the RAG detects speaker and party itself; otherwise the filters of questions.jsonl
    kwargs = {"auto_filters": True} if auto else {
        "party": q["party"], "year": q["year"], "auto_filters": False}
    for attempt in range(1, attempts + 1):
        try:
            return rag.answer(q["question"], **kwargs)
        except ollama.ResponseError as error:
            if attempt == attempts:
                raise
            print(f"[evaluate] {q['id']} failed ({error}), retry {attempt}/{attempts - 1} in {wait} s", flush=True)
            time.sleep(wait)


def answer_row(q: dict, result: dict) -> dict:
    """One CSV row per question: answer, automatic checks and empty columns for manual rating."""
    sources, cited = result["sources"], result["cited"]
    gold = set(q["gold_speech_ids"])
    cited_speech_ids = {s["speech_id"] for s in sources if s["n"] in cited}
    return {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "reference_answer": q["reference_answer"],
        "answer": result["answer"],
        # The model's answer before the trailing uncited sentences were removed
        "raw_answer": result.get("raw_answer", result["answer"]),
        "removed": " | ".join(result.get("removed", [])),
        "filters": describe(result.get("filters", {})),
        "abstained": is_abstention(result["answer"]),
        "n_citations": len(cited),
        "citations_valid": all(1 <= n <= len(sources) for n in cited),
        "gold_retrieved": any(s["speech_id"] in gold for s in sources),
        "cites_gold": bool(cited_speech_ids & gold),
        "sources": " | ".join(f"[{s['n']}] {s['speaker']}, {s['date']}, {s['speech_id']}" for s in sources),
        "seconds": result.get("stats", {}).get("seconds"),
        # filled in by hand: 1 = yes, 0 = no
        "faithful": "",   # every factual claim (number, date, person, event) is in the sources
        "correct": "",    # states the reference fact (unanswerable: does not invent an answer)
        "notes": "",
    }


def evaluate_answers(rag, questions: list[dict], path: Path, resume: bool = False,
                     auto: bool = False) -> pd.DataFrame:
    """Answer all questions. Saves after every answer, so a crash loses nothing;
    with resume=True, questions already in `path` are skipped."""
    done = read_answers_csv(path) if resume and path.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    done_ids = set(done["id"]) if len(done) else set()
    if done_ids:
        print(f"[evaluate] resuming, {len(done_ids)} answers already in {path.name}", flush=True)
    for i, q in enumerate(questions, start=1):
        if q["id"] in done_ids:
            continue
        rows.append(answer_row(q, answer_with_retry(rag, q, auto)))
        pd.DataFrame(rows).to_csv(path, **CSV_OPTIONS)
        print(f"[evaluate] {i}/{len(questions)} {q['id']} ({q['type']}) {rows[-1]['seconds']} s", flush=True)
    order = {q["id"]: i for i, q in enumerate(questions)}
    return pd.DataFrame(rows).sort_values("id", key=lambda s: s.map(order), ignore_index=True)


def answer_summary(df: pd.DataFrame) -> pd.Series:
    """Automatic and (where filled in) manual answer metrics as one table."""
    df = df.copy()
    df["answer"] = df["answer"].fillna("").astype(str)
    # Recomputed from the answer text, so older CSVs are summarised with the same definitions
    df["abstained"] = df["answer"].map(is_abstention)
    df["clean"] = df["answer"].map(is_clean_abstention)
    answerable = df[df["type"] != "unanswerable"]
    unanswerable = df[df["type"] == "unanswerable"]
    summary = {
        "answerable: answered (no abstention)": 1 - answerable["abstained"].mean(),
        "answerable: gold speech among sources": answerable["gold_retrieved"].mean(),
        "answerable: answer cites a gold speech": answerable["cites_gold"].mean(),
        "answerable: has at least one citation": (answerable["n_citations"] > 0).mean(),
        "all: citations valid": df["citations_valid"].mean(),
        "all: mixed (text plus no-answer sentence)": (df["abstained"] & ~df["clean"]).mean(),
        "unanswerable: abstained (contains no-answer sentence)": unanswerable["abstained"].mean(),
        "unanswerable: clean abstention (only that sentence)": unanswerable["clean"].mean(),
        "mean seconds per answer": pd.to_numeric(df["seconds"]).mean(),
    }
    # Manual ratings, only where filled in. faithful: answers with content (a bare
    # no-answer sentence has nothing to check); correct: all questions (abstaining on an
    # answerable question counts as not correct).
    groups = {"answerable": answerable, "unanswerable": unanswerable}
    for name, group in groups.items():
        for col in ("faithful", "correct"):
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            if len(values):
                summary[f"manual {name}: {col} (n={len(values)})"] = values.mean()
    return pd.Series(summary).round(2)


# --- Relevance gate ---------------------------------------------------------

def top_scores(rag, questions: list[dict], auto: bool = False) -> pd.DataFrame:
    """Best reranker score for every question, answerable and unanswerable (retrieval only)."""
    rows = []
    for q in questions:
        hits = rag.retrieve(q["question"], **question_filters(rag, q, auto))
        rows.append({"id": q["id"], "type": q["type"],
                     "top_score": round(max(h.score for h in hits), 3) if hits else None})
    return pd.DataFrame(rows)


def gate_table(scores: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Simulate the relevance gate on rated answers for every useful threshold.

    Above the threshold the answer stays as it was (the LLM sees the same sources);
    below it the system returns the no-answer sentence: correct for unanswerable
    questions, not correct for answerable ones. So no new LLM run is needed.
    """
    df = scores.merge(answers[["id", "correct"]], on="id")
    df["correct"] = pd.to_numeric(df["correct"])
    df["answerable"] = df["type"] != "unanswerable"
    # Candidate thresholds: midway between neighbouring scores, plus "off"
    s = sorted(df["top_score"].unique())
    thresholds = [None] + [round((a + b) / 2, 2) for a, b in zip(s, s[1:])]
    rows = []
    for t in thresholds:
        blocked = df["top_score"] < t if t is not None else pd.Series(False, index=df.index)
        correct = df["correct"].where(~blocked, (~df["answerable"]).astype(int))
        rows.append({
            "threshold": "off" if t is None else t,
            "answerable blocked": int((blocked & df["answerable"]).sum()),
            "unanswerable blocked": int((blocked & ~df["answerable"]).sum()),
            "answerable correct": correct[df["answerable"]].mean(),
            "unanswerable correct": correct[~df["answerable"]].mean(),
            "all correct": correct.mean(),
        })
    return pd.DataFrame(rows).round(2)


def trim_answers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the trailing uncited sentences from the answers of an earlier run (no LLM
    needed, the generation is the same). Rows whose answer changes lose their manual
    ratings, because they have to be rated again; the old notes are kept for reference."""
    df = df.copy()
    trimmed = [trim_trailing_uncited(str(a), ABSTENTION_MARKER) for a in df["answer"].fillna("")]
    position = df.columns.get_loc("answer") + 1
    df.insert(position, "raw_answer", df["answer"])
    df.insert(position + 1, "removed", [" | ".join(removed) for _, removed in trimmed])
    df["answer"] = [answer for answer, _ in trimmed]
    changed = df["removed"] != ""
    df.loc[changed, ["faithful", "correct"]] = ""
    df.loc[changed, "notes"] = "RE-RATE (trimmed). Before: " + df.loc[changed, "notes"].fillna("").astype(str)
    return df


def read_answers_csv(path: Path) -> pd.DataFrame:
    """Read the (hand-rated) answers CSV. Falls back to cp1252 if Excel saved it as ANSI."""
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype={"faithful": str, "correct": str})
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=";", encoding="cp1252", dtype={"faithful": str, "correct": str})
    for col in ("abstained", "citations_valid", "gold_retrieved", "cites_gold"):
        df[col] = df[col].astype(str).str.lower().isin(["true", "wahr", "1"])
    return df


# --- Main -------------------------------------------------------------------

def main() -> None:
    """Command line: run the retrieval evaluation, then (unless --retrieval-only) the answers."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers.")
    parser.add_argument("--retrieval-only", action="store_true", help="skip answer generation")
    parser.add_argument("--summarize", type=Path, help="summarise an existing (rated) answers CSV")
    parser.add_argument("--resume", action="store_true",
                        help="keep answers already in the answers CSV and only generate the missing ones")
    parser.add_argument("--tag", help="suffix for all result files, e.g. 'rerank' -> retrieval_rerank.csv")
    parser.add_argument("--gate", type=Path,
                        help="rated answers CSV (made with the reranker): measure the best reranker "
                             "score per question and simulate the relevance gate")
    parser.add_argument("--auto-filters", action="store_true",
                        help="detect speaker and party in the question text, as the app does")
    parser.add_argument("--trim", type=Path,
                        help="answers CSV of an earlier run: remove trailing uncited sentences "
                             "and write <name>_trim.csv for re-rating the changed answers")
    args = parser.parse_args()

    if args.summarize:
        print(answer_summary(read_answers_csv(args.summarize)).to_string())
        return
    if args.trim:
        trimmed = trim_answers(read_answers_csv(args.trim))
        out = args.trim.with_name(f"{args.trim.stem}_trim.csv")
        trimmed.to_csv(out, **CSV_OPTIONS)
        changed = trimmed[trimmed["removed"] != ""]
        print(f"[trim] {len(changed)} of {len(trimmed)} answers changed -> {out.name}, "
              f"re-rate them: {', '.join(changed['id'])}")
        return

    from parlamint_rag.rag import RAG  # imported here: loads torch, not needed for --summarize

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # "_rerank" for --tag rerank, nothing without a tag
    suffix = f"_{args.tag}" if args.tag else ""
    questions = load_questions()
    rag = RAG()

    if args.gate:
        if rag.reranker is None:
            raise SystemExit("--gate needs the reranker (RERANK_MODEL must not be empty)")
        scores = top_scores(rag, questions, auto=args.auto_filters)
        scores.to_csv(config.RESULTS_DIR / f"top_scores{suffix}.csv", **CSV_OPTIONS)
        print("\nBest reranker score per question\n"
              + scores.sort_values("top_score").to_string(index=False))
        table = gate_table(scores, read_answers_csv(args.gate))
        table.to_csv(config.RESULTS_DIR / f"gate{suffix}.csv", **CSV_OPTIONS)
        print("\nRelevance gate, simulated on the rated answers\n" + table.to_string(index=False))
        return

    retrieval = evaluate_retrieval(rag, questions, auto=args.auto_filters)
    retrieval.to_csv(config.RESULTS_DIR / f"retrieval{suffix}.csv", **CSV_OPTIONS)
    summary = retrieval_summary(retrieval)
    summary.to_csv(config.RESULTS_DIR / f"retrieval_summary{suffix}.csv", sep=";", encoding="utf-8-sig")
    print(f"\nRetrieval (reranker: {config.RERANK_MODEL or 'off'})\n" + summary.to_string())
    print(f"mean seconds per query: {retrieval['seconds'].mean():.2f}")
    missed = retrieval[retrieval["rank"].isna()]
    if len(missed):
        print("\nNot in the top 10:", ", ".join(missed["id"]))

    if args.retrieval_only:
        return

    model = config.LLM_MODEL.replace(":", "-")
    path = config.RESULTS_DIR / f"answers_{model}{suffix}.csv"
    answers = evaluate_answers(rag, questions, path, resume=args.resume, auto=args.auto_filters)
    answers.to_csv(path, **CSV_OPTIONS)
    print(f"\nAnswers ({config.LLM_MODEL})\n" + answer_summary(answers).to_string())
    print(f"\nRate the answers by hand in {path} (columns faithful, correct: 1 or 0), then run:\n"
          f"python -m parlamint_rag.evaluate --summarize {path.relative_to(config.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
