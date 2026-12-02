"""Compare two local Qwen embedding sizes and retrieval policies with separate sample indexes.

The script only uses synthetic documents. It leaves isolated indexes and logs in a temporary directory.
"""
import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = {
    "baseline": (0, False, 0),
    "weak-single-topic": (2, True, 0),
    "all-candidate-evidence": (2, False, 2),
}
DATASETS = (("original", "sample", "examples/business-benchmark.json"),
            ("additional", "sample", "examples/business-holdout.json"),
            ("new-corpus", "independent", "examples/independent-questions.json"))


def run(*args, capture=False):
    start = time.perf_counter()
    result = subprocess.run([sys.executable, "-I", *args], cwd=HERE, check=True, text=True, capture_output=capture)
    return result, round(time.perf_counter() - start, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs=2, default=["qwen3-embedding:0.6b", "qwen3-embedding:4b"])
    a = ap.parse_args()
    if a.models[0] == a.models[1]:
        ap.error("select two different models")
    root = Path(tempfile.mkdtemp(prefix="local-rag-models-"))
    base = json.loads((HERE / "config.example.json").read_text(encoding="utf-8"))
    base["collections"]["independent"] = {
        "description": "Fictional bicycle workshop documents",
        "table": "independent",
        "sources": [{"type": "folder", "path": "examples/independent-docs", "recursive": False, "extensions": [".md"]}],
        "sensitive_mode": "drop_sentence",
        "questions": "examples/independent-questions.json"
    }
    print(f"Isolated indexes and logs: {root}", flush=True)
    print(f"Machine: {platform.system()} {platform.release()} {platform.machine()}; Python: {platform.python_version()}", flush=True)
    print("Timing is wall-clock time, includes process startup and model loading; repeated evaluations may be warm.", flush=True)
    for index, model in enumerate(a.models, 1):
        current = json.loads(json.dumps(base))
        current["db_dir"] = str(root / f"model-{index}" / "db")
        current["logs_dir"] = str(root / f"model-{index}" / "build-logs")
        current["ollama"]["embed_model"] = model
        current["search"].update(weak_min_evidence=0, weak_distinctive_singleton=False, all_min_evidence=0)
        config = root / f"model-{index}.json"
        config.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"\nMODEL {index}: {model}", flush=True)
        for collection in ("sample", "independent"):
            print(f"Building {collection}...", flush=True)
            _, seconds = run("ingest.py", "--config", str(config), "--collection", collection)
            print(f"BUILD {collection}: {seconds}s wall time", flush=True)
        for name, (weak, singleton, all_min) in POLICIES.items():
            current["search"].update(weak_min_evidence=weak, weak_distinctive_singleton=singleton,
                                     all_min_evidence=all_min)
            current["logs_dir"] = str(root / f"model-{index}" / name)
            config.write_text(json.dumps(current, indent=2), encoding="utf-8")
            print(f"\nPOLICY {name}", flush=True)
            for dataset, collection, questions in DATASETS:
                print(f"Evaluating {dataset}...", flush=True)
                result, seconds = run("eval.py", "--config", str(config), "--collection", collection,
                                      "--questions", questions, "--json", capture=True)
                summary = json.loads(result.stdout.strip().splitlines()[-1])
                detail = root / f"model-{index}" / name / dataset
                detail.mkdir(parents=True, exist_ok=True)
                (detail / "output.txt").write_text(result.stdout, encoding="utf-8")
                # eval.py's latest JSON is copied per dataset before the next run overwrites it.
                source = root / f"model-{index}" / name / f"eval_{collection}.json"
                (detail / "eval.json").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
                print(f"RESULT {dataset} {json.dumps(summary)} time={seconds}s (includes startup)", flush=True)
            result, _ = run("diagnose_retrieval.py", "--config", str(config), "--collection", "sample",
                            "--query", "What happens to mowing when it rains?", "--marker",
                            "rescheduled to the next open weekday", capture=True)
            diagnostic = json.loads(result.stdout)
            (root / f"model-{index}" / name / "rain-diagnostic.json").write_text(result.stdout, encoding="utf-8")
            relevant = [h for h in diagnostic["candidates"] if h.get("contains_marker")]
            print(f"RAIN candidate(s) with supporting marker: {json.dumps(relevant) if relevant else 'none in retrieved candidates'}", flush=True)
    print(f"\nAll details saved in {root}. These small synthetic sets are not a claim of general answer accuracy.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(f"Command failed (exit {exc.returncode}); check output, Ollama and model availability.")
