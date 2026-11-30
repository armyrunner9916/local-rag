"""Help choose the relevance floor ("not in these documents" cutoff) for a collection.

Runs the collection's test questions and off-topic questions with the floor turned off (default filters: internal
and superseded hidden), then shows, for a grid of floor / lex_floor values, how many answerable questions would
still get an answer and how many off-topic questions would leak through. Read-only on the index.
Writes logs/floor_calibration_<collection>.json.

Usage: .venv/bin/python -I calibrate_floor.py --collection sample
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
import rag_search as R
from eval import load_questions

FLOORS = (0.40, 0.44, 0.48, 0.52, 0.55, 0.58, 0.60, 0.65)
LEX_FLOORS = (0.30, 0.36, 0.40, 0.45)


def features(collection, q, flags=None):
    """(cosine, has-rare-question-word) for each passage returned with the floor disabled."""
    r = R.search_docs(q, collection=collection, floor=-1.0, top_k=10, **(flags or {}))
    rare = R.rare_terms(collection, q)
    return [(x["score"], any(re.search(r"\b" + re.escape(w) + r"\b", x["text"].lower()) for w in rare))
            for x in r["results"] if x.get("score") is not None]


def main():
    ap = argparse.ArgumentParser(description="Show how the relevance floor trades answers against leaks.")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--questions", default=None)
    a = ap.parse_args()
    R.load_config(a.config)
    questions, off_topic = load_questions(a.collection, a.questions)
    P = [(item["q"], features(a.collection, item["q"], item.get("flags"))) for item in questions]
    N = [(q, features(a.collection, q)) for q in off_topic]
    best = lambda fs: max((s for s, _ in fs), default=0.0)
    grid = []
    for F in FLOORS:
        for L in (x for x in LEX_FLOORS if x <= F):
            ok = lambda fs: any(s >= F or (s >= L and lex) for s, lex in fs)
            grid.append({"floor": F, "lex_floor": L, "kept": sum(ok(fs) for _, fs in P),
                         "leaked": sum(ok(fs) for _, fs in N)})
    pmin = min((best(fs) for _, fs in P), default=0.0)
    nmax = max((best(fs) for _, fs in N), default=0.0)
    full = [g for g in grid if g["kept"] == len(P)]
    mid = round((pmin + nmax) / 2, 3)          # halfway between the weakest answer and the strongest leak
    pick = min(full, key=lambda g: (g["leaked"], abs(g["floor"] - mid), -g["lex_floor"])) if full else None
    out = {"collection": a.collection, "in_scope_min_best": round(pmin, 3), "off_topic_max_best": round(nmax, 3),
           "gap": round(pmin - nmax, 3), "midpoint": mid, "suggested": pick, "grid": grid,
           "in_scope": [(q, round(best(fs), 3)) for q, fs in P], "off_topic": [(q, round(best(fs), 3)) for q, fs in N]}
    d = R.logs_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"floor_calibration_{a.collection}.json").write_text(json.dumps(out, indent=1))
    print(f"lowest best score among answerable questions: {out['in_scope_min_best']}; "
          f"highest among off-topic: {out['off_topic_max_best']} (gap {out['gap']}, midpoint {mid})")
    for g in grid:
        print(f"  floor={g['floor']:.2f} lex_floor={g['lex_floor']:.2f}: answerable kept {g['kept']}/{len(P)}, "
              f"off-topic leaked {g['leaked']}/{len(N)}")
    print("suggested (keeps every answerable question, fewest leaks, floor nearest the midpoint):", pick or "none keeps them all")
    for q, b in sorted(out["in_scope"], key=lambda x: x[1])[:3]:
        print(f"  low answerable  {b:.3f}  {q}")
    for q, b in sorted(out["off_topic"], key=lambda x: -x[1])[:3]:
        print(f"  high off-topic  {b:.3f}  {q}")


if __name__ == "__main__":
    main()
