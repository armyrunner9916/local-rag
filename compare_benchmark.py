"""Compare the baseline and experimental weak-evidence rule on an isolated sample index.

Run: .venv/bin/python -I compare_benchmark.py
Uses the existing local Ollama service and model. Does not change config.json or the normal index.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args, capture=False):
    cmd = [sys.executable, "-I", *args]
    return subprocess.run(cmd, cwd=HERE, check=True, text=True, capture_output=capture)


def main():
    temp = Path(tempfile.mkdtemp(prefix="local-rag-compare-"))
    cfg = json.loads((HERE / "config.example.json").read_text(encoding="utf-8"))
    cfg["db_dir"] = str(temp / "db")
    cfg["logs_dir"] = str(temp / "build-logs")
    cfg["collections"]["sample"].pop("weak_min_evidence", None)
    configs = {}
    for name, minimum in (("baseline", 0), ("experimental", 2)):
        current = json.loads(json.dumps(cfg))
        current["search"]["weak_min_evidence"] = minimum
        current["logs_dir"] = str(temp / (name + "-logs"))
        path = temp / (name + ".json")
        path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        configs[name] = path
    print(f"Isolated benchmark files: {temp}", flush=True)
    run("ingest.py", "--config", str(configs["baseline"]), "--collection", "sample")
    for name, config in configs.items():
        result = run("eval.py", "--config", str(config), "--collection", "sample", "--questions",
                     "examples/business-benchmark.json", "--json", capture=True)
        summary = json.loads(result.stdout.strip().splitlines()[-1])
        print(f"\n{name.upper()} (weak_min_evidence={0 if name == 'baseline' else 2})")
        print(result.stdout.strip())
        print(f"Detailed results: {temp / (name + '-logs') / 'eval_sample.json'}")
        if result.stderr:
            print(result.stderr, file=sys.stderr)
    print("\nCompare supporting passage hit@1/hit@3 and off-topic leaks; inspect the detailed results.")
    print("This benchmark uses fictional data and is too small to prove general retrieval quality.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(f"benchmark command failed (exit {exc.returncode}); check Ollama and the output above")
