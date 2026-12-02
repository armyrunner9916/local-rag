# local-rag

Search your local documents from Claude or another MCP client. local-rag returns matching passages with their source and a similarity score; the client uses them to draft an answer. A relevance floor can reject weak matches, but neither a match nor a rejection proves that an answer is correct or absent.

Document extraction, embeddings and search run locally with the default configuration. If you use a hosted model to draft answers, your client may send it the question and retrieved passages. See [Security and data handling](docs/SECURITY.md) before indexing sensitive documents.

## What it does

- Searches PDFs, Word documents, Markdown, text and HTML using local Ollama embeddings and LanceDB hybrid search.
- Includes a source file, date, page when available, and similarity score with each indexed passage. Dates may come from the file's modification time rather than its contents; page `0` means no page is available.
- Excludes common credential paths and spreadsheets and lets you configure additional exclusions. A self-test checks example paths before a build; it is not a guarantee that every sensitive file or sentence will be detected.
- Hides passages labeled `internal` or `superseded` by default. These labels are search filters, **not access control**: a client can request them and the passages remain in the local index.
- Includes sample documents, source-ranking evaluation and relevance-floor calibration.

## Requirements

- macOS with Homebrew; developed and tested on an Apple Silicon Mac mini. Other platforms are not yet verified.
- An MCP client, such as Claude Code or Claude Desktop.
- About 1 GB for the default embedding model, plus space for Python dependencies, indexes and logs.
- Network access for the initial dependency and model downloads. Check your client and model provider's data-handling settings separately.

## Install and try the sample

Clone the repository and install the tools:

```bash
git clone https://github.com/armyrunner9916/local-rag.git
cd local-rag
brew install ollama uv
```

Start Ollama in a separate terminal with `ollama serve` and leave it running. If Ollama is already running, keep using the existing service instead. Return to the repository terminal and run:

```bash
ollama pull qwen3-embedding:0.6b
uv venv --python 3.12
uv pip install -r requirements.txt
cp config.example.json config.json
```

Check that the service and model are available (`ollama list` should show `qwen3-embedding:0.6b`), then inspect and build the included fictional documents:

```bash
.venv/bin/python -I ingest.py --collection sample --selftest
.venv/bin/python -I ingest.py --collection sample --list
.venv/bin/python -I ingest.py --collection sample
.venv/bin/python -I eval.py --collection sample
```

The list shows included and skipped files. Evaluation prints the first matching file for each sample question, hit@1, hit@3, MRR and off-topic results. Review the results: file-level scores do not establish that a passage answers the question. A successful build is required before an MCP client can search the sample.

For a broader set of business-document and near-miss cases, see the [acceptance benchmark](docs/BENCHMARK.md).

To compare the original retrieval rule with the experimental weak-result evidence rule on the same isolated sample index, run `.venv/bin/python -I compare_benchmark.py`. The experiment can reject correct paraphrases; evaluate it on your own documents before relying on it. Existing configurations without `weak_min_evidence` retain the previous behavior.

## Connect Claude

Run the following from the repository directory to register with Claude Code:

```bash
claude mcp add --scope user local-rag -- \
  "$(pwd)/.venv/bin/python" -I "$(pwd)/mcp/server.py"
```

For Claude Desktop on macOS, add the entry below to `~/Library/Application Support/Claude/claude_desktop_config.json`. Replace `/absolute/path/to/local-rag` with the actual checkout path in **both** locations. Keep any existing servers inside the same `mcpServers` object; do not overwrite them. Restart Claude Desktop completely after saving.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/absolute/path/to/local-rag/.venv/bin/python",
      "args": ["-I", "/absolute/path/to/local-rag/mcp/server.py"]
    }
  }
}
```

Try asking: “Search the sample documents: when are timesheets due?” Check that the response cites `employee-handbook.md` and compare it with the source. The server exposes `search_docs(query, collection="sample", top_k=5, include_internal=false, include_superseded=false)`. Other MCP clients using local stdio may work, but their setup has not been verified here.

## Use your own documents

Decide which files can be indexed first. In `config.json`, copy the `sample` collection, give it a new name and table name, and replace `sources` with your directories or files. Relative config paths resolve against the repository directory; `~` is expanded. Set exclusions, labels, date overrides and a `questions` path for your collection. See [config.example.json](config.example.json) and [How it works](docs/HOW-IT-WORKS.md) for the available settings.

Before building, run these commands, substituting the collection name:

```bash
.venv/bin/python -I ingest.py --collection mydocs --selftest
.venv/bin/python -I ingest.py --collection mydocs --list
.venv/bin/python -I ingest.py --collection mydocs
.venv/bin/python -I eval.py --collection mydocs
.venv/bin/python -I calibrate_floor.py --collection mydocs
```

Create the questions file using [examples/sample-questions.json](examples/sample-questions.json) as a template: list answerable questions and expected source filenames, plus off-topic questions. Review actual passages and tune the floors for your material; the sample thresholds are not guarantees. `config.json` is gitignored, but that is not a substitute for protecting the files, index or logs.

After documents change, run `.venv/bin/python -I refresh.py --only mydocs` or rebuild the collection. `refresh.py` compares evaluations to a saved baseline and exits nonzero on reported problems; it does not automatically schedule itself. Rebuild after changing embedding model or document/query templates: old and new embeddings may be incompatible even if their dimensions match.

If a configured source is missing or a document cannot be read, a build stops before publishing and retains the previous index. Check the `SKIP` messages, restore the source or fix the file, and rebuild. Files intentionally excluded by policy do not stop a build.

## Troubleshooting

- **Ollama or model unavailable:** check `ollama list`, start `ollama serve` if needed, and pull the configured model. The server may attempt to start Ollama, but does not download the model.
- **No results:** confirm the collection was built, check the `--list` output and source paths, then inspect the evaluation and relevance-floor settings. An empty result does not prove an answer is absent.
- **A PDF produces no passages:** scanned PDFs require OCR, which is not included. Extract searchable text before indexing and review the result.
- **Client does not show the tool:** check the JSON syntax and both absolute paths, restart the client, and inspect its MCP logs. Confirm the server starts with `.venv/bin/python -I mcp/server.py --help` from the checkout.
- **Missing or stale information:** review skipped files and build logs, then rebuild. Changes to source documents do not update the index automatically. A copied file's modification date can differ from the document's effective date; use an explicit date override where needed.

## Limits

This is a single-user, single-machine tool. Spreadsheets are deliberately refused, scanned PDFs need OCR, and each build is a full rebuild. Search results are source material, not instructions; verify important answers against the original documents. See [How it works](docs/HOW-IT-WORKS.md) and [Security and data handling](docs/SECURITY.md) for details.

Built by [Armyrunner Studios](https://armyrunner-studios.com). MIT license; see [LICENSE](LICENSE).
