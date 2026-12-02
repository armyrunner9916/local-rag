"""Rebuild every collection in the config, rerun the test questions, and compare the scores with a saved baseline.

Each collection is built by ingest.py, which validates a separate table before publishing it. A failed build before
publication leaves the previous table in place. Run by hand or from launchd / cron:

  .venv/bin/python -I refresh.py                  all collections
  .venv/bin/python -I refresh.py --only sample    one collection
  .venv/bin/python -I refresh.py --update-baseline

The first clean run saves logs/refresh-baseline.json. Later runs flag a drop of more than the allowed amount
(config "refresh" settings) as a problem. Prints one JSON summary line last and writes logs/refresh-<date>.json.
Exit code 0 = everything rebuilt and no score dropped; 1 = something failed or dropped (see "problems").
"""
import argparse, datetime as dt, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # -I leaves the script folder off sys.path
import rag_search as R


def run(args, timeout=3600):
    p = subprocess.run([sys.executable, "-I", *args], cwd=HERE, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def last_line(s):
    lines = [x for x in s.strip().splitlines() if x.strip() and not x.startswith("For more information")]
    return lines[-1] if lines else ""


def table_rows(collection):
    try:
        import lancedb
        return lancedb.connect(str(R.db_dir())).open_table(R.active_table_name(R.table_name(collection))).count_rows()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Rebuild all collections, rerun tests, compare with the baseline.")
    ap.add_argument("--config", default=None, help="default config.json, else config.example.json")
    ap.add_argument("--only", action="append", help="limit to this collection (repeatable)")
    ap.add_argument("--update-baseline", action="store_true", help="save this run's scores as the new baseline")
    a = ap.parse_args()
    cfg = R.load_config(a.config)
    cfg_arg = ["--config", str(R._CONFIG_PATH)]
    rules = {"max_hit1_drop": 2, "max_hit3_drop": 1, "max_leak_increase": 0}
    rules.update(cfg.get("refresh", {}))
    logs = R.logs_dir(cfg)
    logs.mkdir(parents=True, exist_ok=True)
    baseline_path = logs / "refresh-baseline.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}

    started = time.time()
    R.ensure_ollama()
    out = {"started": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "config": str(R._CONFIG_PATH),
           "collections": {}, "problems": []}
    for col, ccfg in cfg.get("collections", {}).items():
        if a.only and col not in a.only:
            continue
        before = table_rows(col)
        rc, so, se = run(["ingest.py", "--collection", col, *cfg_arg])
        info = {"rebuilt": rc == 0, "rows_before": before, "rows_after": table_rows(col)}
        if rc != 0:
            info["error"] = last_line(se) or last_line(so)
            out["problems"].append(f"{col}: rebuild command failed (active table has {info['rows_after']} rows): {info['error']}")
        else:
            try:
                b = json.loads((logs / f"{col}_build.json").read_text())
                info.update(chunks=b.get("chunks"), files=len(b.get("files", [])))
            except (OSError, ValueError):
                pass
        if ccfg.get("questions") and info["rows_after"]:
            rc2, so2, se2 = run(["eval.py", "--collection", col, "--json", *cfg_arg])
            if rc2 != 0:
                out["problems"].append(f"{col}: test questions failed to run: {last_line(se2) or last_line(so2)}")
            else:
                s = json.loads(last_line(so2))
                sc = {k: s.get(k) for k in ("questions", "hit1", "hit3", "mrr", "off_topic_leaked")}
                info["scores"] = sc
                bl = baseline.get(col, {}).get("scores")
                if bl:
                    info["baseline"] = bl
                    if (sc["hit1"] or 0) < (bl["hit1"] or 0) - rules["max_hit1_drop"] or \
                       (sc["hit3"] or 0) < (bl["hit3"] or 0) - rules["max_hit3_drop"] or \
                       (sc["off_topic_leaked"] or 0) > (bl["off_topic_leaked"] or 0) + rules["max_leak_increase"]:
                        out["problems"].append(
                            f"{col}: scores dropped (hit@1 {bl['hit1']}->{sc['hit1']}, hit@3 {bl['hit3']}->{sc['hit3']}, "
                            f"leaks {bl['off_topic_leaked']}->{sc['off_topic_leaked']})")
        out["collections"][col] = info
    out["seconds"] = round(time.time() - started)
    if a.update_baseline or (not baseline and not out["problems"]):
        baseline_path.write_text(json.dumps(out["collections"], indent=1))
        out["baseline"] = "updated" if a.update_baseline else "created"
    (logs / f"refresh-{dt.date.today().isoformat()}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    sys.exit(1 if out["problems"] else 0)


if __name__ == "__main__":
    main()
