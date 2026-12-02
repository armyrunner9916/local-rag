# How it works

This is a short tour of what happens between "here are my documents" and "here are the passages that answer your question". Every setting mentioned here lives in `config.json` (start from `config.example.json`).

## 1. Decide what's in and what's out

Each collection lists its sources: folders (optionally recursive, filtered by file extension) or single files. Before anything is read, every candidate path goes through the **exclude guard**:

- Built-in rules that a config can add to but never remove: `.env` files, private keys and keystores, SSH and cloud-credential folders, anything named like a credential, secret, token or password, and spreadsheets and data dumps (`.xlsx`, `.csv`, `.json`, `.sqlite` and similar).
- Your own excluded folders and name patterns, globally (`exclude`) or per collection.

Symlinks are resolved first, so a link can't sneak an excluded file in.

The guard **tests itself before every build**. It checks a list of paths that must be refused (the built-in examples, a file inside each excluded folder, and any you add under `self_test.must_refuse`) and paths that must be allowed (your sources and `self_test.must_allow`). If any check is wrong, the build stops and the existing index is left alone.

## 2. Read the text

- PDFs are read **page by page**, so every passage keeps its page number. (No OCR: scanned PDFs come in empty.)
- Word files: paragraphs plus table rows.
- HTML: text extracted by BeautifulSoup; review the output, as scripts or other non-visible text can be included.
- Markdown and plain text: as-is.

## 3. Remove sensitive sentences

`sensitive_terms` is a list of words or phrases (or `re:` regexes). With `sensitive_mode: "drop_sentence"`, any sentence containing one is removed before indexing; `skip_file` leaves the whole file out instead; `off` disables the screen. The build log records how many sentences were removed from each file.

## 4. Cut into passages and label them

Text is split into passages of about 400 tokens with a 60-token overlap, keeping paragraphs together where possible. Each passage gets labels:

| Label | Where it comes from |
| --- | --- |
| `file_name` | The file's path relative to its source folder |
| `page` | PDF page number (0 for other files) |
| `date` | `date_overrides` in the config, else a date in the file name (`2025-04-14`, `Apr 14`, `April 2025`), else the file's modified date. A month and day without a year take the year from the file's own date. |
| `status` | `superseded` if the file matches the collection's `labels.superseded` rule, else `final` |
| `audience` | `internal` if the file matches `labels.internal`, else `general` |
| `doc_kind` | First matching `kind_rules` entry, else `doc` |

## 5. Embed and store

Ollama turns each passage into a vector with the configured embedding model. Passages, labels and vectors go into a LanceDB table, plus a full-text (keyword) index on the passage text.

The build prepares a uniquely named table and checks its row count and search indexes before atomically replacing the active-table pointer. A failure before that replacement keeps the prior active table. Legacy tables without a pointer still work. Old and failed staged tables can remain on disk, so storage grows; there is no cleanup command yet. Avoid concurrent rebuilds, and copy the entire database directory, including hidden pointer files, only while no rebuild is running. This protects against process failures, not power loss or filesystem failure. See [Security and data handling](SECURITY.md).

## 6. Search

A question is embedded with the same model and run as a **hybrid search**: vector similarity and keyword match, merged with reciprocal-rank fusion. By default, `superseded` and `internal` passages are filtered out before ranking; `include_superseded` and `include_internal` bring them back.

If the question names a specific date (`2025-04-14`, `April 14`), passages carrying that date are prioritized. They still have to pass the relevance floor. The result's `date_source` identifies whether the date came from an override, filename or file modification time; the latter can change when a file is copied.

## 7. The relevance floor

Hybrid search always returns *something*, so every candidate passage is checked against a floor:

- it counts if its cosine similarity to the question is at least `floor`, **or**
- its similarity is at least `lex_floor` **and** it contains a word from the question that is rare in this collection (in at most `rare_fraction` of passages; capitalized names typed in the question are allowed up to `name_fraction`).

If nothing counts, the tool reports that no sufficiently relevant passage was found. This means no candidate passed the configured floor; it does not prove the answer is absent. Passages that count are returned with `match: "strong"` (similarity at or above `strong`) or `"weak"`. Neither label verifies that a passage answers the question; check the source before relying on it.

An **experimental** `weak_min_evidence: 2` rule requires weak passages to share at least two distinct question words, excluding dates, numbers and certain broad context words. Strong passages still use the existing floor. This may suppress irrelevant near matches but may also discard correct paraphrases or answers with few matching words. The example defaults to `0` (disabled); configurations without this setting keep the previous behavior. Compare both rules with `compare_benchmark.py` and evaluate on held-out questions before enabling it for real documents. The rule does not apply to the optional live-file route.

With `weak_min_evidence` enabled, the separately experimental `weak_distinctive_singleton` option allows a weak passage with one specific topic word if the score meets the main floor, the word has at least seven letters and occurs in exactly one indexed passage, and no other substantive topic words remain in the question. Dates, numbers, broad context and a small set of intent words are ignored. This can recover a relevant passage for a brief question such as a timesheet deadline, but a unique word does not prove the passage answers it. It can return unrelated passages or miss relevant paraphrases; overlapping chunks can also make a word fail the uniqueness test. It is disabled by default and should be evaluated on independent questions before use.

`calibrate_floor.py` runs test questions with the floor turned off and shows, for a grid of `floor` / `lex_floor` values, how many expected-source passages (and optional expected-text markers) survive and how many off-topic questions return a passage. It applies the configured weak-evidence rule. Calibration uses up to 10 candidates and rounded scores, so its grid is an approximation; use the normal evaluator to confirm ranking and final results. It does not simulate live-file routes.

## 8. Test it

A questions file lists real questions with the file(s) that should answer them, plus off-topic questions that should not be answered. `eval.py` reports:

- **hit@1**: the first passage came from an expected file
- **hit@3**: an expected file was in the top three
- **MRR**: mean reciprocal rank of the first expected file
- **off-topic leaks**: off-topic questions that returned results rather than abstaining

## 9. Keep it fresh

`refresh.py` rebuilds every collection, reruns each collection's questions and compares the scores with the first clean run (saved as a baseline). A failed build or a drop beyond the allowed margin is reported as a problem and the script exits non-zero, so a scheduler can alert you.

## Optional: live files

For material such as current prices, a collection can configure `live_files` with a question pattern and a list of files to read at question time instead of searching its index. It is disabled by default. The files must be included sources for that collection and pass its exclusions and sensitive-content screening; internal and superseded labels follow the usual search flags. Live content is not relevance-ranked like indexed passages, so review patterns and results carefully. Move any old top-level `live_files` configuration under the intended collection: an active global configuration is rejected rather than silently applied across collections.

For example, add this object inside the relevant collection (and make the file an included source for that collection):

```json
"live_files": {
  "question_pattern": "current price|current rates",
  "files": ["/absolute/path/to/current-prices.txt"],
  "max_chars": 4000,
  "note": "Read from the current price file."
}
```
