# Business-document acceptance benchmark

This small benchmark exercises the fictional landscaping documents in `examples/sample-docs`. It includes everyday questions, current and old pricing, internal-only information, unrelated questions, and plausible business questions that the sample documents do not answer. It is a starting point for finding failures, not a certification of accuracy, privacy, or performance. No results are claimed without a run.

To compare the original retrieval rule, the experimental two-word rule, and its experimental single-topic fallback on the **same** isolated index, start Ollama and run:

```bash
.venv/bin/python -I compare_benchmark.py
```

The script reports three rules on both the original question set and a separate additional set, saving their logs in separate folders. It does not change your normal config or index. It builds a new sample index once, so it needs the embedding model. Compare both the supporting-passage hits and off-topic leaks. All runs use the same model, chunks, and documents; they measure the evidence rules rather than different chunk sizes. The additional questions use the same small corpus and are not an independent external benchmark. Avoid tuning to their results: a true holdout needs to stay unseen during development.

## Compare local embedding models

To compare Qwen 0.6B and 4B on separate indexes, first install both Ollama models and then run:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3-embedding:4b
.venv/bin/python -I compare_models.py
```

The script indexes the landscaping sample and a new fictional bicycle-workshop collection separately for each model. It then runs the same three question sets under three rules: baseline, weak-match evidence with the single-topic fallback, and an experimental lexical check applied to all candidates including strong matches. All-candidate evidence is a heuristic, not an answer-verification model; it may discard correct paraphrases or fail to reject unrelated content. It is disabled in normal search by default. The bicycle set uses different documents and was created without model scores, but it is public, small and not blinded; it is not a substitute for an independent evaluation set.

The output reports supporting-passage ranks, unwanted results for unanswered questions, process wall times and rain-day candidate diagnostics. Timings include Python startup and may include a model load; cache warming and run order can affect them, so they are not controlled latency benchmarks. Inspect the candidate marker, score and `passes_filters` to see whether the rain-day passage was retrieved and what happened to it. Outputs and indexes are saved to an isolated temporary directory printed at the start; they do not change your normal config or index. The full run may take several minutes and the 4B model requires a separate download. Check the logs, verify supporting text by hand, and repeat on genuinely independent material before selecting defaults.

Both models use the same thresholds and Qwen prompt template for an initial comparison, not separate model-specific calibration. Similarity values can differ between embedding models, so an apparent improvement or regression may reflect the thresholds as well as retrieval quality. Do not copy thresholds from one model to another without evaluating them.

## Compare word variants and a local support checker

Start a local Ollama service, then run:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5:1.5b
.venv/bin/python -I compare_support.py
```

The script builds isolated indexes for the fictional sample, bicycle-workshop, and fresh pet-boarding documents. It compares the existing exact word matching with an experimental English-only `simple_s` rule and then asks a separate local model whether each of the first three candidate passages from the word-variant run supports the full question. It prints retrieval metrics, a rain-day result, checker metrics, timing and errors. Detailed checker verdicts are written into the printed temporary directory. Only included fictional passages are sent to the local Ollama service; the checker refuses non-local URLs. This is a research benchmark, not an MCP feature or a production answer verifier.

To rerun just the fresh pet-boarding set after an interrupted run, use `.venv/bin/python -I compare_support.py --dataset fresh-corpus`. This makes a new temporary index and does not resume individual model calls. The checker uses a direct loopback HTTP connection and does not require a TLS certificate store; the separate ingestion and embedding code has its own dependencies and error handling.

To compare two checker models on the same retrieved passages, install both and pass the option twice:

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:7b
.venv/bin/python -I compare_support.py --checker-model qwen2.5:1.5b --checker-model qwen2.5:7b
```

The script collects candidates once before running either checker. It reports the number of candidate checks, total checker wall time, answerable passages retained, unanswerable questions with accepted passages and errors. A checker error is an unknown result, not a correct rejection; timing includes model load and is affected by run order and caching. The 7B model requires a separate download and can take longer. Results may differ between runs and need manual review.

The checker option may be repeated for other installed Ollama models, including namespaced models such as `LiquidAI/lfm2.5-1.2b-instruct:latest`. The benchmark requests a 4096-token checker context, a 256-token output limit and temperature zero for each model. It requests non-thinking mode for Qwen 3.5 to leave the structured verdict within the response budget. Models use the same prompt, candidate passages and JSON schema, although model-specific behavior can affect outcomes. After each model's first evaluated set, the script records Ollama's loaded-model size and GPU allocation, if available; this is a point-in-time snapshot, not peak process or total system memory and excludes other models that may remain loaded. Ollama model support and performance vary by platform. A 20-second progress message appears during a slow checker request; the 180-second request timeout is unchanged.

Builds print each phase and an elapsed-time heartbeat while it is running. The build log includes `phase_seconds`: the Ollama check, passage embedding, and table creation, keyword indexing, validation and publication. `write and publish index` is an aggregate containing the individual table/index phases, so do not add it to those subphases. `embed_seconds` is a legacy field that includes all these phases, not embedding alone. Progress identifies where time is spent; it cannot by itself explain why a stage is slow.

The simple rule only removes a trailing `s` from some longer English words. It can conflate unrelated words and does not handle most inflections, synonyms, or languages. It is disabled by default. The checker can be wrong even when it quotes real text. It validates that a positive verdict includes an exact passage quotation, but that alone does not establish that the quotation answers the question. Invalid responses, missing quotations and request failures are reported as errors, not successful abstentions. The reported checker score only considers up to three candidates, and a supporting-text marker is not full answer evaluation.

The fresh corpus was written before this checker was run; it is public, small, synthetic, and not a blinded independent test. Use additional independently authored material and review passages manually before adopting a rule. The script and detailed verdicts may contain questions, document names, and quoted text; protect or delete them as appropriate. Never include sensitive documents in a test that you plan to share without reviewing data handling first.

## Run on an isolated index

Install the dependencies and start Ollama with `qwen3-embedding:0.6b`, as described in the README. From the repository root, the following creates a temporary config, database, and log folder; it does not replace your normal index. Keep the terminal open so `BENCH_DIR` is available for the commands below.

```bash
BENCH_DIR="$(mktemp -d)"
export BENCH_DIR
.venv/bin/python -I -c 'import json, os, pathlib; p = pathlib.Path(os.environ["BENCH_DIR"]); c = json.loads(pathlib.Path("config.example.json").read_text()); c["db_dir"] = str(p / "db"); c["logs_dir"] = str(p / "logs"); (p / "config.json").write_text(json.dumps(c, indent=2))'

.venv/bin/python -I ingest.py --config "$BENCH_DIR/config.json" --collection sample --list
.venv/bin/python -I ingest.py --config "$BENCH_DIR/config.json" --collection sample
.venv/bin/python -I eval.py --config "$BENCH_DIR/config.json" --collection sample --questions examples/business-benchmark.json --json
```

The final command prints each case and a summary, and writes detailed results to `$BENCH_DIR/logs/eval_sample.json`. Check the `--list` output: the CSV must be refused, and the old and internal examples should have the appropriate labels. Relative paths in the example configuration resolve from the repository, even though the temporary config is elsewhere. This benchmark assumes the stock example config and no enabled live-file route.

## Review and record results

Record the commit, date, machine/OS, Python and Ollama versions, embedding model and settings, question file version, number of indexed documents and passages, build time, and the summary counts and MRR. Save the detailed results alongside the record. For comparisons, use the same corpus, config, model, and questions; if any change, record that and rebuild the isolated index. Measure query latency separately if it matters. Avoid publishing real questions, file paths, logs, or documents without reviewing them for sensitive information.

- **Hit@1 and hit@3** count questions for which a listed expected file appears at rank 1 or in the first three results; MRR summarizes the rank of the first expected file. These are file-level measures: a matching file may contain the wrong passage or an obsolete answer.
- **Supporting passage hit@1 and hit@3** require a specified text marker to occur in a result from an expected file. Markers make the test more precise than file-level scores, but do not establish full answer correctness. They are sensitive to extraction and wording.
- **Off-topic leaks** count questions expected to return no passages that instead return results. The plausible-but-unanswered questions are deliberately difficult: a relevant-looking passage does not necessarily answer the question. Inspect each case and document false positives and false negatives rather than tuning to this tiny set alone.
- The two old-price questions explicitly request `include_superseded`; the two margin questions explicitly request `include_internal`. Review the per-question result labels in the JSON log. For ordinary questions, verify that no returned result has `status: superseded` or `audience: internal`. For the flagged cases, confirm whether the intended file was found; an opt-in permits a result but does not guarantee one.
- The date-specific snow-removal question is a near miss: a meeting on that date exists, but it does not decide snow removal. It should not be treated as answered merely because a passage shares the date.

After a run, delete the temporary directory only when you no longer need its results: `rm -r "$BENCH_DIR"`. The database and logs contain copies or derivatives of indexed material.

## Human review and future evaluation

For each returned passage, a reviewer should record whether it actually supports the answer, whether the answer is current for the question, whether the cited page/date is correct, and whether any excluded or sensitive content appeared. Record unsupported and incomplete answers separately from correct abstentions. A stronger automated benchmark would annotate exact answer spans and acceptable source versions, measure passage-level precision and recall, exercise filtered results and live files explicitly, and use a held-out set for threshold selection. The included evaluator does not grade generated answers, guarantee that all private data was removed, or prove a fact is absent when retrieval returns nothing.
