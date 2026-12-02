"""Read-only hybrid search over a local LanceDB document index.

Shared by the MCP server (mcp/server.py), eval.py, calibrate_floor.py, refresh.py and ingest.py (which uses the
config loader and the Ollama helpers). Search reads only the LanceDB folder and, if you configure them, the
optional "live files". It writes one thing: a line in <logs_dir>/search-errors.jsonl when a search fails.
If Ollama isn't running, it starts `ollama serve` in the background.
"""
import datetime as dt, hashlib, http.client, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path
from urllib.parse import urlsplit

import httpx

REPO = Path(__file__).resolve().parent

# ---- Config ----------------------------------------------------------------
_CONFIG = None
_CONFIG_PATH = None


def resolve_path(p):
    """Relative paths in the config are relative to this repo folder; ~ is expanded."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else REPO / p


def find_config(path=None):
    """The config file to use: the one given, else config.json, else config.example.json (so the sample works)."""
    if path:
        p = resolve_path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        return p
    env = os.environ.get("LOCAL_RAG_CONFIG")
    if env:
        return find_config(env)
    p = REPO / "config.json"
    if p.exists():
        return p
    print("config.json not found; using config.example.json", file=sys.stderr)
    return REPO / "config.example.json"


def load_config(path=None, reload=False):
    global _CONFIG, _CONFIG_PATH
    if _CONFIG is None or reload or path:
        _CONFIG_PATH = find_config(path)
        _CONFIG = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    return _CONFIG


def collection_config(name, cfg=None):
    cfg = cfg or load_config()
    cols = cfg.get("collections", {})
    if name not in cols:
        raise ValueError(f"unknown collection {name!r}; available: {sorted(cols)}")
    return cols[name]


def table_name(name, cfg=None):
    return collection_config(name, cfg).get("table", name)


def active_table_name(table, cfg=None):
    """Resolve a logical table to the last completely published build.

    Legacy indexes have no pointer and continue to use the original table name.
    A malformed pointer is an error: silently using a stale table is unsafe.
    """
    path = table_pointer_path(table, cfg)
    try:
        pointer = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return table
    physical = pointer.get("active")
    if pointer.get("logical") != table or not isinstance(physical, str) or not physical.startswith(table + "__build_"):
        raise ValueError(f"invalid active table pointer: {path}")
    return physical


def table_pointer_path(table, cfg=None):
    key = hashlib.sha256(table.encode("utf-8")).hexdigest()
    return db_dir(cfg) / (".local-rag-active-" + key + ".json")


def db_dir(cfg=None):
    return resolve_path((cfg or load_config()).get("db_dir", "lancedb"))


def logs_dir(cfg=None):
    return resolve_path((cfg or load_config()).get("logs_dir", "logs"))


def search_settings(cfg=None):
    s = {"strong": 0.60, "floor": 0.52, "lex_floor": 0.40, "rare_fraction": 0.05, "name_fraction": 0.25,
         "rare_min_chunks": 3, "candidates_min": 15, "max_top_k": 20,
         "not_found_message": "No sufficiently relevant passage found in these documents."}
    s.update((cfg or load_config()).get("search", {}))
    return s


def log_error(where, exc, query="", collection="", seconds=None, **extra):
    """Append one JSON line about a failed search. Never raises: logging must not break a search."""
    try:
        row = {"time": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "where": where,
               "query": str(query)[:500], "collection": str(collection), "error": type(exc).__name__,
               "message": str(exc)[:500], "pid": os.getpid(), **extra}
        if seconds is not None:
            row["seconds"] = round(seconds, 2)
        if isinstance(exc, BaseException) and exc.__traceback__ is not None:
            row["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-3000:]
        d = logs_dir()
        d.mkdir(parents=True, exist_ok=True)
        with (d / "search-errors.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ---- Ollama ----------------------------------------------------------------
def _ollama(cfg=None):
    o = {"url": "http://127.0.0.1:11434", "bin": "ollama", "models_dir": "", "embed_model": "qwen3-embedding:0.6b",
         "doc_template": "{}", "query_template": "{}", "batch_size": 16, "start_wait_seconds": 20}
    o.update((cfg or load_config()).get("ollama", {}))
    return o


def ollama_up(timeout=1.5):
    url = _ollama()['url']
    parsed = urlsplit(url)
    if (parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1', 'localhost', '::1')
            and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment):
        # Direct loopback HTTP does not need a TLS certificate store or proxy discovery.
        connection = None
        try:
            connection = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
            connection.request('GET', parsed.path.rstrip('/') + '/api/version')
            response = connection.getresponse()
            response.read()
            return response.status == 200
        except (OSError, http.client.HTTPException, ValueError):
            return False
        finally:
            if connection:
                connection.close()
    try:
        return httpx.get(f"{url}/api/version", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_ollama():
    """Start `ollama serve` in the background if nothing answers on the configured URL. Never pulls a model."""
    if ollama_up():
        return "running"
    o = _ollama()
    # GUI apps (like Claude Desktop) often start servers with a short PATH, so try the usual install spots too.
    cands = [o["bin"], "/opt/homebrew/bin/ollama", "/usr/local/bin/ollama", "/Applications/Ollama.app/Contents/Resources/ollama"]
    exe = next((shutil.which(c) or (c if Path(c).is_file() else None) for c in cands
                if shutil.which(c) or Path(c).is_file()), None)
    if not exe:
        raise RuntimeError(f"Ollama is not running and {o['bin']!r} was not found; start it with `ollama serve`")
    env = dict(os.environ)
    if o.get("models_dir"):
        env["OLLAMA_MODELS"] = str(resolve_path(o["models_dir"]))
    host = re.sub(r"^https?://", "", o["url"]).rstrip("/")
    env.setdefault("OLLAMA_HOST", host)
    subprocess.Popen([exe, "serve"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)   # detached
    t0 = time.time()
    while time.time() - t0 < float(o["start_wait_seconds"]):
        if ollama_up():
            return "started"
        time.sleep(0.5)
    raise RuntimeError("Ollama did not start within %ss" % o["start_wait_seconds"])


def embed(texts, kind="doc"):
    """Embed a list of texts with the configured Ollama model. kind is 'doc' or 'query'."""
    o = _ollama()
    tmpl = o["query_template"] if kind == "query" else o["doc_template"]
    out, n = [], int(o["batch_size"])
    for i in range(0, len(texts), n):
        batch = [tmpl.format(t) for t in texts[i:i + n]]
        r = httpx.post(f"{o['url']}/api/embed", json={"model": o["embed_model"], "input": batch, "truncate": True},
                       timeout=300)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    return out


def embed_query(q):
    ensure_ollama()
    return embed([q], kind="query")[0]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---- Rare-word evidence for the relevance floor ----------------------------
_STOP = set(("the a an and or of to in on for with what whats how did do does my i me is are was were be at by from "
             "about this that it its your you who when where which why should can could would into than then there their "
             "they them our we us any all some yesterday today tomorrow week last next right now get got have has had "
             "make made use used tell said say").split())

# Broad context words and dates alone are poor evidence that a weak match answers a question.
# This is a deliberately conservative, optional heuristic, not a semantic answer verifier.
_EVIDENCE_GENERIC = set("price prices employee employees team time weekly company companies business current".split())
# These indicate a question's requested answer, rather than a topic. Kept deliberately small.
_SINGLETON_INTENT = {"deadline", "due"}


def _tokens(s, normalize=False):
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", s.lower()) if w not in _STOP and len(w) >= 3]
    if not normalize:
        return words
    # Narrow English s-ending experiment; deliberately does not claim full stemming or handle irregular forms.
    return [w[:-1] if len(w) >= 5 and w.isalpha() and w.endswith('s')
            and not w.endswith(('ss', 'us', 'is')) else w for w in words]


def lexical_normalization(collection):
    cfg = load_config()
    setting = collection_config(collection, cfg).get('lexical_normalization', search_settings(cfg).get('lexical_normalization', 'off'))
    if setting not in ('off', 'simple_s'):
        raise ValueError(f'unknown lexical_normalization: {setting!r}')
    return setting == 'simple_s'


def evidence_terms(query, text, normalize=False):
    """Distinct specific query terms present in a passage; dates and generic words do not count."""
    query_words = {w for w in _tokens(query, normalize) if w not in _EVIDENCE_GENERIC and not any(c.isdigit() for c in w)}
    return sorted(query_words & set(_tokens(text, normalize)))


def distinctive_singleton(collection, query, text):
    """Conservative single-topic fallback; a unique word is evidence, not proof of an answer."""
    normalize = lexical_normalization(collection)
    terms = {w for w in _tokens(query, normalize) if w not in _EVIDENCE_GENERIC and w not in _SINGLETON_INTENT
             and not any(c.isdigit() for c in w)}
    if len(terms) != 1:
        return False
    term = next(iter(terms))
    if len(term) < 7 or not term.isalpha() or term not in set(_tokens(text, normalize)):
        return False
    # Populate the document-frequency cache, then require presence in exactly one indexed passage.
    rare_terms(collection, query)
    counts, _ = _df[_df_key(collection, normalize)]
    return counts[term] == 1


def passes_floor(score, has_rare_word, floor, lex_floor, *, evidence_count=0, weak_min_evidence=0, strong=0.60,
                 distinctive=False, all_min_evidence=0):
    """Apply the similarity floor and optional evidence requirement to weak results."""
    accepted = score >= floor or (score >= lex_floor and has_rare_word)
    if not accepted:
        return False
    if score >= strong:
        return evidence_count >= all_min_evidence
    return evidence_count >= max(weak_min_evidence, all_min_evidence) or (distinctive and score >= floor and all_min_evidence == 0)


_df = {}


def _df_key(collection, normalize):
    key = (collection, active_table_name(table_name(collection)))
    return key + ('simple_s',) if normalize else key


def matched_rare_terms(text, rare, normalize=False):
    if normalize:
        return sorted(set(rare) & set(_tokens(text, True)))
    return [w for w in rare if re.search(r'\b' + re.escape(w) + r'\b', text.lower())]


def rare_terms(collection, q):
    """Question words that are rare in the collection (document frequency, cached). Capitalized names typed in
    the question count too, as long as they appear in at most `name_fraction` of the chunks."""
    s = search_settings()
    normalize = lexical_normalization(collection)
    cache_key = _df_key(collection, normalize)
    if cache_key not in _df:
        import collections as C
        texts = _table(collection).to_arrow().column("text").to_pylist()   # read-only
        cnt = C.Counter()
        for t in texts:
            cnt.update(set(_tokens(t, normalize)))
        _df[cache_key] = (cnt, len(texts))
    cnt, n = _df[cache_key]
    lo = int(s["rare_min_chunks"])
    rare = {w for w in set(_tokens(q, normalize)) if 0 < cnt[w] <= max(lo, int(float(s["rare_fraction"]) * n))}
    names = {w.lower() for w in re.findall(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-zA-Z\-]{2,}", q.strip())}
    names = {x for name in names for x in _tokens(name, normalize)}
    rare |= {w for w in names if w not in _STOP and 0 < cnt[w] <= max(lo, int(float(s["name_fraction"]) * n))}
    return sorted(rare)


# ---- Dates named in a question ---------------------------------------------
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def query_date(q):
    """ISO date named in a question, or None. Month and day without a year means the current year."""
    m = re.search(r"\b(\d{4})-(\d\d)-(\d\d)\b", q)
    if m:
        return f"{m[1]}-{m[2]}-{m[3]}"
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? (\d{1,2})(?:st|nd|rd|th)?\b(?:,? (\d{4}))?",
                  q, re.I)
    if m and 1 <= int(m[2]) <= 31:
        try:
            return dt.date(int(m[3] or dt.date.today().year), _MONTHS.index(m[1].lower()[:3]) + 1, int(m[2])).isoformat()
        except ValueError:
            return None
    return None


# ---- Optional live-file route ----------------------------------------------
def _live_route(query, collection, include_internal=False, include_superseded=False):
    """Read a collection's explicitly configured live files under the normal ingestion policy.

    Live files must also be included collection sources. This route never falls back to the index when
    its pattern matches: a blocked, empty, or unreadable source must not yield a potentially stale answer.
    """
    import ingest

    cfg = load_config()
    ccfg = collection_config(collection, cfg)
    legacy = cfg.get("live_files") or {}
    if legacy.get("question_pattern") and legacy.get("files"):
        raise ValueError("global live_files is no longer supported; move it into the intended collection")
    lf = ccfg.get("live_files") or {}
    pat, files = lf.get("question_pattern") or "", lf.get("files") or []
    if not pat or not files or not re.search(pat, query, re.I):
        return None

    guard = ingest.Guard(cfg, ccfg)
    mode = ccfg.get("sensitive_mode", "drop_sentence")
    if mode not in ("drop_sentence", "skip_file", "off"):
        raise ValueError(f"invalid sensitive_mode: {mode!r}")
    rx = ingest.sensitive_regex(cfg.get("sensitive_terms", []) + ccfg.get("sensitive_terms", []))
    limit = int(lf.get("max_chars", 4000))
    if limit <= 0:
        raise ValueError("live_files max_chars must be positive")
    out = []
    for f in files:
        p = resolve_path(f)
        resolved = p.resolve()
        rel = None
        # A live file must be a supported, included source for this collection and cannot escape a
        # configured folder through a symlink. Evaluate exclusions against both the requested and real path.
        for source in ccfg.get("sources", []):
            root = resolve_path(source["path"])
            exts = {e.lower() for e in source.get("extensions", sorted(ingest.SUPPORTED))}
            if p.suffix.lower() not in exts or p.suffix.lower() not in ingest.SUPPORTED:
                continue
            if source.get("type", "folder") == "file":
                if p.absolute() == root.absolute() and resolved == root.resolve():
                    rel = p.name
                    break
            else:
                try:
                    relative = p.absolute().relative_to(root.absolute())
                    resolved.relative_to(root.resolve())
                except ValueError:
                    continue
                if len(relative.parts) == 1 or source.get("recursive", False):
                    if not p.name.startswith("."):
                        rel = str(relative)
                        break
        why = guard.refuse_reason(p)
        if rel is None or why:
            raise ValueError(f"live file is not an allowed source for collection {collection!r}: {p}")
        status, audience, kind = ingest.labels(p, rel, ccfg)
        if (status == "superseded" and not include_superseded) or (audience == "internal" and not include_internal):
            continue
        try:
            pages = ingest.extract(p)
            if mode == "skip_file" and rx and rx.search("\n".join(text for _, text in pages)):
                continue
            date, date_source = ingest.doc_date(p, ccfg.get("date_overrides", {}))
            for page, text in pages:
                if mode == "drop_sentence":
                    text, _ = ingest.drop_sensitive(text, rx)
                text = text[:limit].strip()
                if text:
                    out.append({"file": rel, "source_path": ingest._display(p), "date": date,
                                "date_source": date_source, "page": page or 0, "score": None, "match": None,
                                "status": status, "audience": audience, "doc_kind": kind, "text": text})
        except (OSError, ValueError) as e:
            log_error("live_files", e, query=str(p), collection=collection)
            raise RuntimeError(f"could not read live file {p.name}; no live results returned") from e
    if not out:
        return {"route": "not_found", "note": "No eligible content found in the configured live files.", "results": []}
    return {"route": "live_files", "note": lf.get("note") or "Retrieved from the live files, not the document index.",
            "results": out}


# ---- Search ----------------------------------------------------------------
_db = None


def _table(collection):
    global _db
    import lancedb
    if _db is None:
        _db = lancedb.connect(str(db_dir()))
    return _db.open_table(active_table_name(table_name(collection)))


def _where(include_internal, include_superseded, extra=()):
    w = []
    if not include_internal:
        w.append("audience != 'internal'")
    if not include_superseded:
        w.append("status != 'superseded'")
    return " AND ".join(list(w) + list(extra))


def _hybrid(collection, qvec, query, where, limit):
    from lancedb.rerankers import RRFReranker
    q = _table(collection).search(query_type="hybrid").vector(qvec).text(query)
    if where:
        q = q.where(where, prefilter=True)
    return q.rerank(RRFReranker()).limit(limit).to_list()


def search_docs(query, collection=None, top_k=5, include_internal=False, include_superseded=False, floor=None):
    """The public entry point. Any failure is written to the error log, then raised."""
    t0 = time.time()
    try:
        return _search(query, collection=collection, top_k=top_k, include_internal=include_internal,
                       include_superseded=include_superseded, floor=floor)
    except Exception as e:
        log_error("search_docs", e, query, collection, time.time() - t0, top_k=str(top_k)[:20],
                  include_internal=bool(include_internal), include_superseded=bool(include_superseded))
        raise


def _search(query, collection=None, top_k=5, include_internal=False, include_superseded=False, floor=None):
    cfg = load_config()
    s = search_settings(cfg)
    collection = collection or cfg.get("default_collection") or next(iter(cfg.get("collections", {})), None)
    query = (query or "").strip()
    if not query:
        raise ValueError("query is empty")
    ccfg = collection_config(collection, cfg)
    top_k = max(1, min(int(top_k), int(s["max_top_k"])))
    base = {"query": query, "collection": collection, "include_internal": bool(include_internal),
            "include_superseded": bool(include_superseded)}

    live = _live_route(query, collection, include_internal, include_superseded)
    if live:
        return {**base, **live, "results": live["results"][:top_k]}

    qvec = embed_query(query)
    where = _where(include_internal, include_superseded)
    hits = _hybrid(collection, qvec, query, where, max(top_k * 3, int(s["candidates_min"])))
    # A question that names a date ("March 4", "2025-03-04") pins that day's documents first.
    day = query_date(query)
    if day:
        pinned = _hybrid(collection, qvec, query, _where(include_internal, include_superseded, [f"date = '{day}'"]),
                         max(top_k, 5))
        ids = {h["id"] for h in pinned}
        hits = pinned + [h for h in hits if h["id"] not in ids]

    # Relevance floor: a passage counts if cosine >= floor, or cosine >= lex_floor and it contains a word from the
    # question that is rare in this collection. If nothing counts, the answer is "not in these documents".
    if floor is None:
        hi, lo = float(ccfg.get("floor", s["floor"])), float(ccfg.get("lex_floor", s["lex_floor"]))
    else:
        hi = lo = float(floor)
    rare = rare_terms(collection, query)
    normalize = lexical_normalization(collection)

    def counts(score, h):
        lex = bool(matched_rare_terms(h["text"], rare, normalize))
        # floor override is for diagnostics/calibration; it must return all candidates.
        min_evidence = int(ccfg.get("weak_min_evidence", s.get("weak_min_evidence", 0))) if floor is None else 0
        all_evidence = int(ccfg.get("all_min_evidence", s.get("all_min_evidence", 0))) if floor is None else 0
        singleton = bool(ccfg.get("weak_distinctive_singleton", s.get("weak_distinctive_singleton", False)))
        distinct = (singleton and min_evidence > 0 and score >= hi and score < float(s["strong"])
                    and distinctive_singleton(collection, query, h["text"]))
        return passes_floor(score, lex, hi, lo, evidence_count=len(evidence_terms(query, h["text"], normalize)),
                            weak_min_evidence=min_evidence, strong=float(s["strong"]), distinctive=distinct,
                            all_min_evidence=all_evidence)

    scored = [(cosine(qvec, h["vector"]), h) for h in hits]
    kept = [(sc, h) for sc, h in scored if counts(sc, h)]
    if not kept:
        best = max((sc for sc, _ in scored), default=0.0)
        return {**base, "route": "not_found", "note": s["not_found_message"], "best_score": round(best, 3),
                "results": []}
    strong = float(s["strong"])
    best = max(sc for sc, _ in kept)
    results = [{"file": h["file_name"], "source_path": h["source_path"], "date": h["date"],
                "date_source": h.get("date_source"), "page": int(h["page"]),
                "score": round(sc, 3), "match": "strong" if sc >= strong else "weak", "status": h["status"],
                "audience": h["audience"], "doc_kind": h["doc_kind"], "text": h["text"]}
               for sc, h in kept[:top_k]]
    return {**base, "route": "documents", "match": "strong" if best >= strong else "weak", "results": results}
