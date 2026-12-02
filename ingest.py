"""Build one collection of the local document index from the settings in the config file.

Reads source files only (never changes them). Writes only the LanceDB folder and the logs folder named in the config.
Steps: exclude-guard self-test (the build stops if it fails) -> pick allowed files -> read text (PDFs page by page)
-> drop sensitive sentences -> ~400-token passages with 60-token overlap -> labels (file, date, page, status,
audience) -> embed with Ollama -> validate a new table -> publish it with an atomic pointer update.

Usage:
  .venv/bin/python -I ingest.py --collection sample            build it
  .venv/bin/python -I ingest.py --collection sample --list     show what would be indexed, build nothing
  .venv/bin/python -I ingest.py --collection sample --selftest run only the exclude-guard self-test
  --config PATH   default config.json, or config.example.json if config.json doesn't exist
"""
import argparse, datetime as dt, hashlib, json, os, re, sys, tempfile, threading, time, uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
import rag_search as R

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm"}

# ---- Exclude guard -----------------------------------------------------------
# Always on, whatever the config says. The config can add more folders and patterns, never remove these.
BUILTIN_DENY_PATTERNS = [
    r"(^|/)\.env(\.|$)",                                   # .env, .env.local, ...
    r"\.(pem|key|p12|pfx|p8|keystore|jks|kdbx|asc|gpg)$",  # keys and keystores
    r"(^|/)id_(rsa|dsa|ed25519|ecdsa)(\.pub)?$",           # SSH keys
    r"(^|/)\.(ssh|aws|gnupg|kube|docker)/",                # credential folders
    r"credential", r"secret", r"token", r"password", r"passwd", r"service[-_]?account",
    r"\.(xlsx|xlsm|xls|ods|numbers|csv|tsv|gsheet|json|jsonl|sqlite|db)$",   # spreadsheets and data dumps
]


def _norm(p):
    return Path(os.path.realpath(R.resolve_path(p)))


class Guard:
    def __init__(self, cfg, ccfg):
        ex = cfg.get("exclude", {})
        self.dirs = [_norm(d) for d in ex.get("dirs", []) + ccfg.get("exclude_dirs", [])]
        self.patterns = BUILTIN_DENY_PATTERNS + ex.get("name_patterns", []) + ccfg.get("exclude_name_patterns", [])
        self.self_test = {"must_refuse": ex.get("self_test", {}).get("must_refuse", []) +
                                         ccfg.get("self_test", {}).get("must_refuse", []),
                          "must_allow": ccfg.get("self_test", {}).get("must_allow", [])}

    def refuse_reason(self, path):
        """Why a path is refused, or None if it's allowed. Symlinks are resolved first."""
        rp = _norm(path)
        for d in self.dirs:
            if rp == d or d in rp.parents:
                return f"excluded folder {d.name}"
        s = str(rp)
        for pat in self.patterns:
            if re.search(pat, s, re.I):
                return f"excluded name pattern {pat}"
        return None


def selftest(guard, sources):
    """Paths that must be refused (generic secrets, keys, spreadsheets, each excluded folder, plus any listed in
    the config) and paths that must be allowed (explicit source files and folders). Any mistake fails the test."""
    probe = Path("/nonexistent-selftest")
    must_refuse = [probe / "project" / ".env", probe / "project" / ".env.production", probe / "server.key",
                   probe / "cert.pem", probe / "home" / ".ssh" / "id_ed25519", probe / "id_rsa",
                   probe / "aws-credentials.txt", probe / "client_secret.txt", probe / "api-token.md",
                   probe / "passwords.docx", probe / "budget.xlsx", probe / "customers.csv", probe / "export.json",
                   probe / "Finances.numbers"]
    must_refuse += [d / "anything.md" for d in guard.dirs]
    must_refuse += [R.resolve_path(p) for p in guard.self_test["must_refuse"]]
    must_allow = [R.resolve_path(p) for p in guard.self_test["must_allow"]]
    for s in sources:
        p = R.resolve_path(s["path"])
        must_allow.append(p / "probe.md" if s.get("type", "folder") == "folder" else p)
    bad = [f"not refused: {p}" for p in must_refuse if not guard.refuse_reason(p)]
    bad += [f"refused but should be allowed: {p} ({guard.refuse_reason(p)})" for p in must_allow if guard.refuse_reason(p)]
    print(f"exclude guard self-test: {'PASS' if not bad else 'FAIL'} "
          f"({len(must_refuse)} must-refuse and {len(must_allow)} must-allow paths checked, {len(bad)} wrong)")
    for b in bad:
        print("  problem:", b)
    return not bad


# ---- Extraction --------------------------------------------------------------
def extract(path):
    """List of (page or None, text). PDFs come back one entry per page. Files are opened read-only."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            return [(i + 1, pg.get_text()) for i, pg in enumerate(doc)]
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return [(None, "\n".join(parts))]
    if ext in (".md", ".markdown", ".txt"):
        return [(None, path.read_text(encoding="utf-8-sig", errors="replace"))]   # -sig drops a BOM
    if ext in (".html", ".htm"):
        from bs4 import BeautifulSoup
        html = path.read_text(encoding="utf-8", errors="replace")
        return [(None, BeautifulSoup(html, "html.parser").get_text("\n"))]
    raise ValueError(f"unsupported type {ext}")


# ---- Sensitive sentences -----------------------------------------------------
def sensitive_regex(terms):
    """One case-insensitive regex from the config list. Plain words match whole words; 're:' entries are regexes."""
    parts = []
    for t in terms:
        if t.startswith("re:"):
            parts.append(t[3:])
        elif t.strip():
            parts.append(r"\b" + re.escape(t.strip()) + r"\b")
    return re.compile("|".join(parts), re.I) if parts else None


def drop_sensitive(text, rx):
    """Remove every sentence that matches. Returns (text, number of sentences removed)."""
    if not rx:
        return text, 0
    out, n = [], 0
    for para in text.split("\n"):
        sents = re.split(r"(?<=[.!?])\s+", para)
        keep = [s for s in sents if not rx.search(s)]
        n += len(sents) - len(keep)
        out.append(" ".join(keep) if len(keep) != len(sents) else para)
    return "\n".join(out), n


# ---- Chunking (~400 tokens, ~60-token overlap, paragraph aware) -------------
class Chunker:
    def __init__(self, c):
        # Use the bundled encoding file (vendor/tiktoken) so nothing is downloaded on first run.
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parent / "vendor" / "tiktoken"))
        import tiktoken
        self.enc = tiktoken.get_encoding(c.get("encoding", "cl100k_base"))
        self.target, self.overlap = int(c.get("target_tokens", 400)), int(c.get("overlap_tokens", 60))
        self.min_chars = int(c.get("min_chars", 40))

    def count(self, s):
        return len(self.enc.encode(s))

    def __call__(self, text):
        enc, T, O = self.enc, self.target, self.overlap
        paras = [p.strip() for p in re.split(r"\n\s*\n", re.sub(r"[ \t]+\n", "\n", text)) if p.strip()]
        pieces = []
        for p in paras:                                   # split oversized paragraphs
            toks = enc.encode(p)
            if len(toks) <= T:
                pieces.append(p)
            else:
                for i in range(0, len(toks), T - O):
                    pieces.append(enc.decode(toks[i:i + T]))
        chunks, cur, cur_n = [], [], 0
        for p in pieces:
            n = len(enc.encode(p))
            if cur and cur_n + n > T:
                chunks.append("\n\n".join(cur))
                tail = enc.encode(chunks[-1])[-O:]        # carry the overlap forward
                cur, cur_n = [enc.decode(tail)], len(tail)
            cur.append(p); cur_n += n
        if cur:
            chunks.append("\n\n".join(cur))
        return [c for c in chunks if len(c.strip()) > self.min_chars]


# ---- Metadata ----------------------------------------------------------------
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def doc_date(path, overrides):
    """(ISO date, where it came from). A month and day in the file name take their year from the file's own date."""
    if path.name in overrides:
        return overrides[path.name], "override"
    mdate = dt.date.fromtimestamp(path.stat().st_mtime)
    n = path.stem.lower()
    m = re.search(r"(\d{4})-(\d\d)-(\d\d)", n)
    if m:
        return f"{m[1]}-{m[2]}-{m[3]}", "file name"
    m = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ -]?(\d{4})(?!\d)", n)
    if m:
        return dt.date(int(m[2]), MONTHS[m[1]], 1).isoformat(), "file name (month)"
    m = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ -]?(\d{1,2})(?!\d)", n)
    if m and 1 <= int(m[2]) <= 31:
        try:
            return dt.date(mdate.year, MONTHS[m[1]], int(m[2])).isoformat(), "file name (year from file date)"
        except ValueError:
            pass
    return mdate.isoformat(), "file modified"


def _matches(path, rule, rel):
    if path.name in rule.get("files", []) or rel in rule.get("files", []):
        return True
    return any(re.search(p, path.name, re.I) for p in rule.get("name_patterns", []))


def labels(path, rel, ccfg):
    lab = ccfg.get("labels", {})
    status = "superseded" if _matches(path, lab.get("superseded", {}), rel) else "final"
    audience = "internal" if _matches(path, lab.get("internal", {}), rel) else "general"
    kind = next((r["kind"] for r in ccfg.get("kind_rules", []) if re.search(r["pattern"], path.name, re.I)), "doc")
    return status, audience, kind


# ---- Collect -----------------------------------------------------------------
def collect(ccfg, guard):
    included, skipped, seen = [], [], set()
    for s in ccfg.get("sources", []):
        root = R.resolve_path(s["path"])
        exts = {e.lower() for e in s.get("extensions", sorted(SUPPORTED))}
        if s.get("type", "folder") == "file":
            cands = [(root, root.parent)]
        elif not root.is_dir():
            skipped.append((str(root), "source folder not found")); continue
        else:
            it = root.rglob("*") if s.get("recursive", False) else root.iterdir()
            cands = [(p, root) for p in sorted(it) if p.is_file() and not p.name.startswith(".")]
        for p, base in cands:
            if p in seen:
                continue
            seen.add(p)
            why = guard.refuse_reason(p)
            if not why and p.suffix.lower() not in exts:
                why = f"file type {p.suffix or '(none)'} not in this source's extensions"
            if not why and p.suffix.lower() not in SUPPORTED:
                why = f"unsupported file type {p.suffix}"
            if not why and not p.exists():
                why = "not found"
            if why:
                skipped.append((_display(p), why)); continue
            rel = str(p.relative_to(base)) if base in p.parents else p.name
            included.append((p, rel))
    return included, skipped


def _display(p):
    try:
        return str(Path(p).relative_to(R.REPO))
    except ValueError:
        return str(p)


def build_rows(name, ccfg, files, chunker, skipped, cfg):
    rx = sensitive_regex(cfg.get("sensitive_terms", []) + ccfg.get("sensitive_terms", []))
    mode = ccfg.get("sensitive_mode", "drop_sentence")         # drop_sentence | skip_file | off
    overrides = ccfg.get("date_overrides", {})
    rows, removed = [], {}
    for p, rel in files:
        try:
            pages = extract(p)
        except Exception as e:
            skipped.append((_display(p), f"unreadable: {type(e).__name__}: {e}")); continue
        if mode == "skip_file" and rx and rx.search("\n".join(t for _, t in pages)):
            skipped.append((_display(p), "sensitive-term screen")); continue
        date, date_src = doc_date(p, overrides)
        status, audience, kind = labels(p, rel, ccfg)
        for page, text in pages:
            if mode == "drop_sentence":
                text, n = drop_sensitive(text, rx)
                if n:
                    removed[rel] = removed.get(rel, 0) + n
            for ci, c in enumerate(chunker(text)):
                rows.append({
                    "id": hashlib.sha1(f"{name}|{rel}|{page}|{ci}".encode()).hexdigest()[:16],
                    "collection": name, "source_path": _display(p), "file_name": rel,
                    "doc_type": p.suffix.lower().lstrip("."), "doc_kind": kind,
                    "date": date, "date_source": date_src, "status": status, "audience": audience,
                    "page": page or 0, "chunk_index": ci, "tokens": chunker.count(c), "text": c,
                })
    return rows, removed


# ---- Build (publish a validated table only on success) -----------------------
@contextmanager
def build_phase(name, timings, heartbeat_seconds=15):
    """Report progress during a potentially slow build phase without interrupting it."""
    start = time.monotonic()
    stop = threading.Event()
    print(f"  {name}: started", flush=True)

    def heartbeat():
        while not stop.wait(heartbeat_seconds):
            print(f"  {name}: still running ({time.monotonic() - start:.0f}s)", flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    except BaseException:
        print(f"  {name}: failed after {time.monotonic() - start:.2f}s", flush=True)
        raise
    finally:
        stop.set()
        thread.join()
        timings[name] = round(time.monotonic() - start, 2)
    print(f"  {name}: complete in {timings[name]:.2f}s", flush=True)


def write_table(table, rows, vecs, timings=None):
    def stage(label):
        return build_phase(label, timings) if timings is not None else nullcontext()
    with stage("load LanceDB"):
        import lancedb
        from lancedb.index import FTS
    with stage("connect to database"):
        db = lancedb.connect(str(R.db_dir()))
    # Never mutate a table that a search might be using. A unique table is built,
    # indexed, and checked before a single atomic pointer replacement publishes it.
    staged = f"{table}__build_{uuid.uuid4().hex}"
    with stage("create staged table"):
        t = db.create_table(staged, data=[dict(r, vector=v) for r, v in zip(rows, vecs)])
    with stage("create keyword index"):
        t.create_index("text", config=FTS(), replace=True)
    with stage("validate staged index"):
        if t.count_rows() != len(rows):
            raise RuntimeError(f"staged table has {t.count_rows()} rows, expected {len(rows)}")
        t.search(query_type="hybrid").vector(vecs[0]).text("test").limit(1).to_list()
    pointer = R.table_pointer_path(table)
    # Temp file and pointer share a directory/filesystem, so os.replace is atomic.
    # Retain old and failed staged tables: readers may still hold them, and removing
    # one after an ambiguous publish failure could delete the newly active table.
    tmp_path = None
    try:
        with stage("publish index"):
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=pointer.parent,
                                             prefix=".local-rag-pointer-", delete=False) as f:
                tmp_path = f.name
                json.dump({"logical": table, "active": staged}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, pointer)
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="Build one collection of the local document index.")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--config", default=None, help="default config.json, else config.example.json")
    ap.add_argument("--list", action="store_true", help="show what would be indexed; build nothing")
    ap.add_argument("--selftest", action="store_true", help="run only the exclude-guard self-test")
    a = ap.parse_args()
    cfg = R.load_config(a.config)
    ccfg = R.collection_config(a.collection, cfg)
    guard = Guard(cfg, ccfg)
    if not selftest(guard, ccfg.get("sources", [])):
        sys.exit("exclude guard self-test failed; nothing built, previous table kept")
    if a.selftest:
        return
    files, skipped = collect(ccfg, guard)
    chunker = Chunker(cfg.get("chunking", {}))
    rows, removed = build_rows(a.collection, ccfg, files, chunker, skipped, cfg)
    print(f"{len(files)} files, {len(rows)} passages, {sum(r['tokens'] for r in rows)} tokens; "
          f"{len(skipped)} skipped; sensitive sentences removed: {sum(removed.values())}")
    for s in skipped:
        print("  SKIP", s[0], "->", s[1])
    if a.list:
        for p, rel in files:
            st, au, kind = labels(p, rel, ccfg)
            print(f"  IN   {rel}  (status={st}, audience={au}, kind={kind}, date={doc_date(p, ccfg.get('date_overrides', {}))[0]})")
        return
    if any(reason in ("source folder not found", "not found") or reason.startswith("unreadable:")
           for _, reason in skipped):
        sys.exit("source missing or unreadable; nothing built, previous table kept; see SKIP messages above")
    if not rows:
        sys.exit("no passages to index; nothing built, previous table kept")
    table = R.table_name(a.collection, cfg)
    t0 = time.monotonic()
    timings = {}
    try:
        with build_phase("check Ollama", timings):
            R.ensure_ollama()
        with build_phase("embed passages", timings):
            vecs = embed_rows(rows)
        with build_phase("write and publish index", timings):
            n = write_table(table, rows, vecs, timings)
    except Exception as e:
        msg = " ".join(str(e).split("\n")[0].split())[:300]
        sys.exit(f"build failed ({type(e).__name__}: {msg}); previous table kept")
    stats = {"built_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "collection": a.collection,
             "table": table, "model": cfg.get("ollama", {}).get("embed_model"), "files": [r for _, r in files],
             "skipped": skipped, "chunks": n, "tokens": sum(r["tokens"] for r in rows),
             # embed_seconds is retained for existing consumers; historically it included all build phases.
             "sensitive_sentences_removed": removed, "embed_seconds": round(time.monotonic() - t0, 1),
             "phase_seconds": timings,
             "status_counts": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
             "audience_counts": {s: sum(1 for r in rows if r["audience"] == s) for s in sorted({r["audience"] for r in rows})}}
    d = R.logs_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.collection}_build.json").write_text(json.dumps(stats, indent=2))
    print(f"table {table}: {n} passages in {stats['embed_seconds']}s "
          f"(status {stats['status_counts']}, audience {stats['audience_counts']})")


def embed_rows(rows):
    vecs = R.embed([r["text"] for r in rows], kind="doc")
    if len(vecs) != len(rows):
        raise RuntimeError(f"got {len(vecs)} vectors for {len(rows)} passages")
    return vecs


if __name__ == "__main__":
    main()
