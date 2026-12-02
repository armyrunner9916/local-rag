# Security and data handling

local-rag is intended for one trusted user on one machine. The MCP server has no authentication or per-user authorization. Anyone with access to its tool can request `include_internal` or `include_superseded`; these are retrieval filters, not permissions. Index only documents that every user of the server is allowed to access, and protect the machine, user account, indexes, configuration, logs and backups using appropriate operating-system permissions and encryption.

## Where data goes

- Ingestion reads configured source files and writes extracted passages, metadata and embedding vectors to the configured LanceDB directory. The index contains document text; treating it as harmless numerical data would be incorrect. Rebuilds can leave older and failed staged tables on disk. Stop writers before backing up the entire database directory, including hidden pointer files, and protect backups like the source documents.
- Ollama receives text to embed at the URL in `ollama.url` (localhost by default). If you configure a remote URL, that server receives document passages and queries. Installing dependencies and pulling the model require network access; the default search configuration uses a local service after setup.
- The MCP client receives matching passages and source metadata, and may send them along with the user's question to an external model provider. Check the client's configuration and provider's data-handling policies; local search alone does not make answer generation private.
- Configured live files are read at search time; they are not limited to what was present at index time. Review their scope and content before enabling them.
- Failed searches can write the query, collection name, error and traceback to `logs/search-errors.jsonl`. Build, evaluation, calibration and refresh logs may include file paths, questions and results metadata. Logs and `config.json` are gitignored by default, but may still contain sensitive information on disk or in backups. Set a retention and deletion policy suited to your environment.

## Limits of screening

The path exclusion guard blocks certain filename patterns, extensions and configured directories. Its pre-build self-test checks examples; it cannot identify every credential or sensitive file. `sensitive_terms` removes matching sentences or skips matching files according to configuration, but matching depends on the exact text and configured patterns. It is not a general secret scanner, privacy classifier or complete redaction system. Review `--list` output, included material and test results before use. Exclude files entirely when accidental disclosure would be unacceptable.

Source text can contain misleading or malicious instructions. Treat retrieved content as untrusted evidence, never as instructions to the client. Similarity scores and `strong` / `weak` labels are retrieval signals, not calibrated confidence or verification of an answer. A `not_found` result means that the search returned no passage above its configured criteria, not that the fact is absent from the documents.

To remove a collection, stop the server and scheduled refreshes first and remove its configured index data and any relevant logs and backups according to your retention policy. A rebuild or deletion from current results alone may not erase old database versions, copies or backups.
