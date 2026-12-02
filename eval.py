"""Score a collection against its test questions: hit@1, hit@3, MRR and off-topic leaks.

The questions file is the collection's "questions" entry in the config (or --questions). Each question lists the
file names that count as a correct source; off-topic questions should come back "not in these documents".
Read-only on the index. Writes logs/eval_<collection>.json.

Usage:
  .venv/bin/python -I eval.py --collection sample
  .venv/bin/python -I eval.py --collection sample --json     (last line is the summary as JSON, for refresh.py)
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
import rag_search as R


def load_questions(collection, path=None):
    ccfg = R.collection_config(collection)
    qp = path or ccfg.get("questions")
    if not qp:
        raise SystemExit(f"collection {collection!r} has no questions file (set 'questions' in the config)")
    data = json.loads(R.resolve_path(qp).read_text(encoding="utf-8"))
    return data.get("questions", []), data.get("off_topic", [])


def is_expected(file_name, expected):
    for e in expected:
        if e.startswith("re:"):
            if re.search(e[3:], file_name):
                return True
        elif file_name == e or Path(file_name).name == e:
            return True
    return False


def rank_of(files, expected):
    return next((i + 1 for i, f in enumerate(files) if is_expected(f, expected)), None)


def passage_rank(results, expected, expected_text):
    """Find a source passage containing a case-insensitive, whitespace-normalized marker."""
    marker = " ".join(expected_text.casefold().split())
    if not marker:
        raise ValueError("expected_text must not be empty")
    return next((i + 1 for i, result in enumerate(results)
                 if is_expected(result["file"], expected)
                 and marker in " ".join(result.get("text", "").casefold().split())), None)


def evaluate(collection, questions, off_topic, top_k=5):
    rows, h1, h3, rr, passage_total, passage_hit1, passage_hit3 = [], 0, 0, 0.0, 0, 0, 0
    for i, item in enumerate(questions, 1):
        res = R.search_docs(item["q"], collection=collection, top_k=top_k, **item.get("flags", {}))
        files = [x["file"] for x in res["results"]]
        k = rank_of(files, item["expected"])
        pk = None
        if "expected_text" in item:
            pk = passage_rank(res["results"], item["expected"], item["expected_text"])
            passage_total += 1
            passage_hit1 += pk == 1
            passage_hit3 += bool(pk and pk <= 3)
        h1 += k == 1; h3 += bool(k and k <= 3); rr += 1 / k if k else 0
        rows.append({"n": i, "q": item["q"], "expected": item["expected"], "flags": item.get("flags", {}),
                     "route": res["route"], "match": res.get("match"), "rank": k, "passage_rank": pk,
                     "results": [{c: x.get(c) for c in ("file", "date", "page", "score", "match", "status", "audience")}
                                 for x in res["results"]]})
    leaks, off_rows = [], []
    for q in off_topic:
        res = R.search_docs(q, collection=collection, top_k=top_k)
        top = [x["file"] for x in res["results"]][:2]
        off_rows.append({"q": q, "route": res["route"], "best_score": res.get("best_score"), "top": top})
        # Every route other than explicit abstention fails this check, including live files.
        if res["route"] != "not_found":
            leaks.append({"q": q, "route": res["route"], "match": res.get("match"), "top": top})
    n = len(questions)
    summary = {"collection": collection, "questions": n, "hit1": h1, "hit3": h3, "mrr": round(rr / n, 3) if n else None,
               "passage_questions": passage_total, "passage_hit1": passage_hit1, "passage_hit3": passage_hit3,
               "off_topic": len(off_topic), "off_topic_leaked": len(leaks), "leaks": leaks}
    return summary, rows, off_rows


def main():
    ap = argparse.ArgumentParser(description="Score a collection against its test questions.")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--config", default=None, help="default config.json, else config.example.json")
    ap.add_argument("--questions", default=None, help="override the collection's questions file")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print the summary as one JSON line at the end")
    a = ap.parse_args()
    R.load_config(a.config)
    questions, off_topic = load_questions(a.collection, a.questions)
    summary, rows, off_rows = evaluate(a.collection, questions, off_topic, a.top_k)
    for r in rows:
        first = r["results"][0] if r["results"] else None
        verdict = "OK  " if r["rank"] == 1 else ("top3" if r["rank"] and r["rank"] <= 3 else "MISS")
        got = (f"{first['file']} (p{first['page']}, {first['score']}, {first['match']})" if first
               else R.search_settings()["not_found_message"])
        print(f"{verdict} Q{r['n']:<2} rank={r['rank']}  first: {got}  | {r['q']}")
        if questions[r["n"] - 1].get("expected_text"):
            print(f"      supporting passage rank={r['passage_rank']}")
    for o in off_rows:
        res = "not in these documents" if o["route"] == "not_found" else f"LEAKED -> {o['top']}"
        print(f"off-topic: {res}  | {o['q']}")
    print(f"hit@1 {summary['hit1']}/{summary['questions']}  hit@3 {summary['hit3']}/{summary['questions']}  "
          f"MRR {summary['mrr']}  off-topic leaked {summary['off_topic_leaked']}/{summary['off_topic']}")
    if summary["passage_questions"]:
        print(f"supporting passage hit@1 {summary['passage_hit1']}/{summary['passage_questions']}  "
              f"hit@3 {summary['passage_hit3']}/{summary['passage_questions']}")
    d = R.logs_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"eval_{a.collection}.json").write_text(json.dumps({"summary": summary, "rows": rows, "off_topic": off_rows},
                                                            indent=2))
    if a.json:
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
