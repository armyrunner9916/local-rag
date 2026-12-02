"""Evaluate optional word variants and a local answer-support checker on fictional documents.

This is a benchmark, not a production answer verifier. It creates separate temporary indexes.
"""
import argparse
import http.client
import json
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as E
import rag_search as R
import support_checker as S

HERE = Path(__file__).resolve().parent
DATASETS = (('original', 'sample', 'examples/business-benchmark.json'),
            ('additional', 'sample', 'examples/business-holdout.json'),
            ('new-corpus', 'independent', 'examples/independent-questions.json'),
            ('fresh-corpus', 'fresh', 'examples/fresh-questions.json'))


def canonical_model_name(name):
    """Match Ollama's case-insensitive names and implicit :latest without discarding namespaces."""
    name = name.strip().lower()
    if not name:
        raise ValueError('model name cannot be empty')
    return name if ':' in name.rsplit('/', 1)[-1] else name + ':latest'


def memory_snapshot(model, payload):
    """Extract a point-in-time Ollama model snapshot; not peak or total system memory."""
    target = canonical_model_name(model)
    for item in payload.get('models', []):
        name = item.get('name') or item.get('model')
        if name and canonical_model_name(name) == target:
            return {'name': name, 'size_bytes': item.get('size'), 'size_vram_bytes': item.get('size_vram'),
                    'context_length': item.get('context_length')}
    return None


@contextmanager
def waiting_message(label, interval=20):
    stop = threading.Event()
    start = time.monotonic()
    def report():
        while not stop.wait(interval):
            print(f'  {label}: still waiting ({time.monotonic() - start:.0f}s)', flush=True)
    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def build_config(root):
    cfg = json.loads((HERE / 'config.example.json').read_text(encoding='utf-8'))
    cfg['db_dir'] = str(root / 'db')
    cfg['logs_dir'] = str(root / 'logs')
    cfg['ollama']['url'] = 'http://127.0.0.1:11434'
    cfg['ollama']['embed_model'] = 'qwen3-embedding:0.6b'
    cfg['search'].update(weak_min_evidence=0, weak_distinctive_singleton=False, all_min_evidence=0)
    cfg['collections']['independent'] = {
        'table': 'independent', 'sources': [{'type': 'folder', 'path': 'examples/independent-docs',
                                            'recursive': False, 'extensions': ['.md']}],
        'sensitive_mode': 'drop_sentence', 'questions': 'examples/independent-questions.json'}
    cfg['collections']['fresh'] = {
        'table': 'fresh', 'sources': [{'type': 'folder', 'path': 'examples/fresh-docs',
                                      'recursive': False, 'extensions': ['.md']}],
        'sensitive_mode': 'drop_sentence', 'questions': 'examples/fresh-questions.json'}
    return cfg


def collect(config, dataset, collection, path):
    R.load_config(str(config), reload=True)
    questions, off_topic = E.load_questions(collection, path)
    rows = []
    for item in questions:
        response = R.search_docs(item['q'], collection=collection, top_k=3, **item.get('flags', {}))
        rows.append({'question': item['q'], 'kind': 'answerable', 'expected': item['expected'],
                     'expected_text': item.get('expected_text'), 'response': response})
    for q in off_topic:
        response = R.search_docs(q, collection=collection, top_k=3)
        rows.append({'question': q, 'kind': 'unanswerable', 'response': response})
    return rows


def retrieval_summary(rows):
    positive = [x for x in rows if x['kind'] == 'answerable']
    negative = [x for x in rows if x['kind'] == 'unanswerable']
    def rank(row):
        return E.passage_rank(row['response']['results'], row['expected'], row['expected_text'])
    ranks = [rank(x) for x in positive]
    return {'answerable': len(positive), 'supporting_hit1': sum(r == 1 for r in ranks),
            'supporting_hit3': sum(r is not None and r <= 3 for r in ranks),
            'unanswerable': len(negative), 'unanswerable_with_passages': sum(bool(x['response']['results']) for x in negative),
            'missed': [row['question'] for row, r in zip(positive, ranks) if r is None],
            'returned_for_unanswerable': [x['question'] for x in negative if x['response']['results']]}


def checker_summary(rows, model, dataset):
    positive = negative = hit1 = hit3 = leaks = 0
    errors = []
    missed = []
    leaked = []
    details = []
    calls = 0
    start = time.perf_counter()
    for n, row in enumerate(rows, 1):
        candidates = row['response']['results'][:3]
        accepted, failed = [], []
        print(f'  Checking {dataset} question {n}/{len(rows)} ({len(candidates)} passages)...', flush=True)
        for result in candidates:
            calls += 1
            try:
                with waiting_message(f'{model}, {dataset} question {n}'):
                    verdict = S.check(row['question'], result['text'], model=model)
                if verdict['supported']:
                    accepted.append(result)
                failed.append({'file': result['file'], 'supported': verdict['supported'], 'evidence': verdict['evidence']})
            except (httpx.HTTPError, http.client.HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
                failed.append({'file': result['file'], 'error': str(exc)[:300]})
                errors.append({'question': row['question'], 'file': result['file'], 'error': str(exc)[:300]})
        details.append({'question': row['question'], 'kind': row['kind'], 'candidate_checks': failed})
        if row['kind'] == 'answerable':
            positive += 1
            rank = E.passage_rank(accepted, row['expected'], row['expected_text'])
            hit1 += rank == 1
            hit3 += rank is not None and rank <= 3
            if rank is None:
                missed.append(row['question'])
        else:
            negative += 1
            leaks += bool(accepted)
            if accepted:
                leaked.append(row['question'])
    uncertain = len({x['question'] for x in errors})
    return {'answerable': positive, 'supporting_hit1': hit1, 'supporting_hit3': hit3,
            'unanswerable': negative, 'unanswerable_with_accepted_passages': leaks,
            'questions_with_checker_errors': uncertain, 'checker_errors': errors,
            'missed_questions': missed, 'accepted_for_unanswerable': leaked,
            'seconds': round(time.perf_counter() - start, 2), 'candidate_checks': calls, 'details': details}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checker-model', action='append', help='local model to evaluate; repeat to compare multiple models (default: qwen2.5:1.5b)')
    ap.add_argument('--dataset', choices=[name for name, _, _ in DATASETS],
                    help='run only this question set (default: all sets)')
    a = ap.parse_args()
    models = a.checker_model or ['qwen2.5:1.5b']
    if len({canonical_model_name(model) for model in models}) != len(models):
        ap.error('each checker model must be distinct')
    datasets = [entry for entry in DATASETS if a.dataset is None or entry[0] == a.dataset]
    try:
        available = S.local_json('http://127.0.0.1:11434', '/api/tags', timeout=5)
        names = {canonical_model_name(x['name']) for x in available.get('models', []) if x.get('name')}
    except (http.client.HTTPException, OSError, ValueError) as exc:
        raise SystemExit(f'Cannot reach local Ollama: {exc}')
    for name in ('qwen3-embedding:0.6b', *models):
        if canonical_model_name(name) not in names:
            raise SystemExit(f'Model {name!r} is not installed; pull it with ollama pull {name}')
    root = Path(tempfile.mkdtemp(prefix='local-rag-support-'))
    print(f'Isolated indexes and logs: {root}', flush=True)
    cfg = build_config(root)
    config = root / 'config.json'
    config.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    for collection in dict.fromkeys(collection for _, collection, _ in datasets):
        print(f'Building {collection} index...', flush=True)
        subprocess.run([sys.executable, '-I', 'ingest.py', '--config', str(config), '--collection', collection],
                       cwd=HERE, check=True)
    all_rows = {}
    for mode in ('off', 'simple_s'):
        cfg['search']['lexical_normalization'] = mode
        config.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        for dataset, collection, path in datasets:
            start = time.perf_counter()
            rows = collect(config, dataset, collection, path)
            all_rows[(mode, dataset)] = rows
            print(f'RETRIEVAL {mode} {dataset}: {json.dumps(retrieval_summary(rows))} seconds={time.perf_counter()-start:.2f}', flush=True)
            if dataset == 'additional':
                rain = next(row for row in rows if row['question'] == 'What happens to mowing when it rains?')
                files = [{'file': x['file'], 'score': x['score']} for x in rain['response']['results']]
                print(f'RAIN {mode}: {json.dumps(files)}', flush=True)
    for index, model in enumerate(models, 1):
        print(f'\nCHECKER MODEL: {model}', flush=True)
        memory_reported = False
        for dataset, _, _ in datasets:
            rows = all_rows[('simple_s', dataset)]
            result = checker_summary(rows, model, dataset)
            result['model'] = model
            (root / f'{dataset}-checker-{index}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            printable = {k: v for k, v in result.items() if k != 'details'}
            print(f'SUPPORT_CHECKER {dataset}: {json.dumps(printable)}', flush=True)
            if not memory_reported and result['candidate_checks']:
                try:
                    snapshot = memory_snapshot(model, S.local_json('http://127.0.0.1:11434', '/api/ps', timeout=5))
                    print(f'MODEL_MEMORY_SNAPSHOT {model}: {json.dumps(snapshot)} (Ollama snapshot, not peak system memory)', flush=True)
                except (http.client.HTTPException, OSError, ValueError, TypeError, KeyError) as exc:
                    print(f'MODEL_MEMORY_SNAPSHOT {model}: unavailable ({exc})', flush=True)
                memory_reported = True
    print(f'Detailed checker verdicts: {root}', flush=True)
    print('Checker errors are unknown results, not abstentions. Candidate support judgments are not verified answers.', flush=True)
    print('The comparison uses small fictional sets and an experimental single-s word rule.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f'Index build failed (exit {exc.returncode}); see output above.')
