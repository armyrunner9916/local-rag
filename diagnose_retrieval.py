"""Show hybrid candidates and filtering decisions for a question in an existing local index.

Diagnostics can expose source names and question text; run only in a trusted environment.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rag_search as R


def diagnose(collection, query, marker=None, top_k=5):
    cfg = R.load_config()
    cc = R.collection_config(collection, cfg)
    s = R.search_settings(cfg)
    qvec = R.embed_query(query)
    where = R._where(False, False)
    hits = R._hybrid(collection, qvec, query, where, max(top_k * 3, int(s["candidates_min"])))
    day = R.query_date(query)
    if day:
        dated = R._hybrid(collection, qvec, query, R._where(False, False, [f"date = '{day}'"]), max(top_k, 5))
        ids = {h["id"] for h in dated}
        hits = dated + [h for h in hits if h["id"] not in ids]
    rare = R.rare_terms(collection, query)
    normalize = R.lexical_normalization(collection)
    high = float(cc.get("floor", s["floor"]))
    low = float(cc.get("lex_floor", s["lex_floor"]))
    minimum = int(cc.get("weak_min_evidence", s.get("weak_min_evidence", 0)))
    all_min = int(cc.get("all_min_evidence", s.get("all_min_evidence", 0)))
    singleton = bool(cc.get("weak_distinctive_singleton", s.get("weak_distinctive_singleton", False)))
    strong = float(s["strong"])
    out = []
    for rank, h in enumerate(hits, 1):
        score = R.cosine(qvec, h["vector"])
        lex = R.matched_rare_terms(h["text"], rare, normalize)
        evidence = R.evidence_terms(query, h["text"], normalize)
        distinctive = bool(singleton and minimum and score >= high and score < strong and
                           R.distinctive_singleton(collection, query, h["text"]))
        passed = R.passes_floor(score, bool(lex), high, low, evidence_count=len(evidence),
                                weak_min_evidence=minimum, strong=strong, distinctive=distinctive,
                                all_min_evidence=all_min)
        row = {"candidate_rank": rank, "file": h["file_name"], "page": h["page"], "chunk": h["chunk_index"],
               "score": round(score, 4), "rare_terms_matched": lex, "evidence_terms": evidence,
               "distinctive_singleton": distinctive, "passes_filters": passed}
        if marker:
            row["contains_marker"] = " ".join(marker.casefold().split()) in " ".join(h["text"].casefold().split())
        out.append(row)
    return {"query": query, "collection": collection, "floor": high, "lex_floor": low, "strong": strong,
            "weak_min_evidence": minimum, "all_min_evidence": all_min, "candidates": out,
            "note": "Candidates reflect hybrid retrieval before filtering; a passing candidate may fall outside the final top-k. Marker absence is not proof of no supporting text elsewhere."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--marker")
    a = ap.parse_args()
    R.load_config(a.config)
    print(json.dumps(diagnose(a.collection, a.query, a.marker), indent=2))


if __name__ == "__main__":
    main()
