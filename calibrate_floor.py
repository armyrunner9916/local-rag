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
from eval import is_expected, load_questions

FLOORS = (0.40, 0.44, 0.48, 0.52, 0.55, 0.58, 0.60, 0.65)
LEX_FLOORS = (0.30, 0.36, 0.40, 0.45)


def features(collection, q, flags=None, expected=None, expected_text=None, use_singleton=False, normalize=False):
    """Candidate features and whether each one satisfies the expected-source/marker check."""
    r = R.search_docs(q, collection=collection, floor=-1.0, top_k=10, **(flags or {}))
    if r["route"] == "live_files":
        raise ValueError("calibration does not simulate live files; disable the live route for these questions")
    rare = R.rare_terms(collection, q)
    marker = " ".join(expected_text.casefold().split()) if expected_text is not None else None
    if marker == "":
        raise ValueError("expected_text must not be empty")
    return [{"score": x["score"],
             "lex": bool(R.matched_rare_terms(x["text"], rare, normalize)),
             "evidence": len(R.evidence_terms(q, x["text"], normalize)),
             "distinctive": use_singleton and R.distinctive_singleton(collection, q, x["text"]),
             "expected": expected is not None and is_expected(x["file"], expected)
                         and (marker is None or marker in " ".join(x["text"].casefold().split()))}
            for x in r["results"] if x.get("score") is not None]


def main():
    ap = argparse.ArgumentParser(description="Show how the relevance floor trades answers against leaks.")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--questions", default=None)
    a = ap.parse_args()
    R.load_config(a.config)
    questions, off_topic = load_questions(a.collection, a.questions)
    s = R.search_settings()
    ccfg = R.collection_config(a.collection)
    use_singleton = bool(ccfg.get("weak_distinctive_singleton", s.get("weak_distinctive_singleton", False)))
    normalize = R.lexical_normalization(a.collection)
    P = [(item["q"], features(a.collection, item["q"], item.get("flags"), item["expected"], item.get("expected_text"), use_singleton, normalize)) for item in questions]
    N = [(q, features(a.collection, q, use_singleton=use_singleton, normalize=normalize)) for q in off_topic]
    best = lambda fs: max((x["score"] for x in fs), default=0.0)
    best_expected = lambda fs: max((x["score"] for x in fs if x["expected"]), default=0.0)
    min_evidence = int(ccfg.get("weak_min_evidence", s.get("weak_min_evidence", 0)))
    all_evidence = int(ccfg.get("all_min_evidence", s.get("all_min_evidence", 0)))
    grid = []
    for F in FLOORS:
        for L in (x for x in LEX_FLOORS if x <= F):
            ok = lambda x: R.passes_floor(x["score"], x["lex"], F, L, evidence_count=x["evidence"],
                                          weak_min_evidence=min_evidence, strong=float(s["strong"]),
                                          distinctive=x["distinctive"], all_min_evidence=all_evidence)
            grid.append({"floor": F, "lex_floor": L, "kept": sum(any(ok(x) and x["expected"] for x in fs) for _, fs in P),
                         "leaked": sum(any(ok(x) for x in fs) for _, fs in N)})
    pmin = min((best_expected(fs) for _, fs in P), default=0.0)
    nmax = max((best(fs) for _, fs in N), default=0.0)
    full = [g for g in grid if g["kept"] == len(P)]
    mid = round((pmin + nmax) / 2, 3)          # halfway between the weakest answer and the strongest leak
    pick = min(full, key=lambda g: (g["leaked"], abs(g["floor"] - mid), -g["lex_floor"])) if full else None
    out = {"collection": a.collection, "in_scope_min_best": round(pmin, 3), "off_topic_max_best": round(nmax, 3),
           "gap": round(pmin - nmax, 3), "midpoint": mid, "suggested": pick, "grid": grid,
           "in_scope": [(q, round(best_expected(fs), 3)) for q, fs in P], "off_topic": [(q, round(best(fs), 3)) for q, fs in N]}
    d = R.logs_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"floor_calibration_{a.collection}.json").write_text(json.dumps(out, indent=1))
    print(f"weak_min_evidence={min_evidence}, weak_distinctive_singleton={use_singleton}; candidates use rounded scores, and source/marker matches are not answer verification")
    print(f"lowest best expected-passage score: {out['in_scope_min_best']}; "
          f"highest among off-topic: {out['off_topic_max_best']} (gap {out['gap']}, midpoint {mid})")
    for g in grid:
        print(f"  floor={g['floor']:.2f} lex_floor={g['lex_floor']:.2f}: expected passages kept {g['kept']}/{len(P)}, "
              f"off-topic leaked {g['leaked']}/{len(N)}")
    print("suggested (keeps an expected passage for every question, fewest leaks):", pick or "none keeps them all")
    for q, b in sorted(out["in_scope"], key=lambda x: x[1])[:3]:
        print(f"  low answerable  {b:.3f}  {q}")
    for q, b in sorted(out["off_topic"], key=lambda x: -x[1])[:3]:
        print(f"  high off-topic  {b:.3f}  {q}")


if __name__ == "__main__":
    main()
