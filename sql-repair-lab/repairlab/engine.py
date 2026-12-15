"""Stage 1: collect without labels, then score in a separate pass."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import hashlib
from collections import Counter
import os
from pathlib import Path
import platform
import sqlite3
import tempfile
import time

from . import data, llm, sqlite_eval


def write(path, value, lines=False):
    """Replace a single file atomically, even when interrupted mid-question."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, suffix='.tmp',
                                     encoding='utf-8', delete=False) as f:
        tmp = Path(f.name)
        try:
            if lines:
                for item in value:
                    f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
            else:
                json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def traces(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_for(qid, seed, arm, t):
    # Common initial draw across arms, independent draws thereafter.
    return int(llm.digest([qid, seed, arm if t else 'initial', t])[:8], 16) % (2**31)


def _sql(row, sql, cfg):
    return sqlite_eval.execute(row['db_path'], sql, timeout_s=cfg['sql_timeout'],
                               max_rows=cfg['max_rows'])


@lru_cache(maxsize=128)
def _schema(path, size, mtime):
    return data.schema(path)


def _snapshot(row):
    stat = Path(row["db_path"]).stat()
    return (row["db_path"], stat.st_size, stat.st_mtime_ns)


def _draft(row, schema, seed, arm, t, previous, cfg, client):
    messages = llm.prompt(row['question'], row['evidence'], schema,
                          previous if arm == 'repair' else None)
    request_seed = seed_for(row['qid'], seed, arm, t)
    draft = client.generate(messages, cfg, request_seed)
    sql = draft["sql"]
    start = time.monotonic()
    result = _sql(row, sql, cfg)
    if not sql:
        result.update(status="invalid", error="No single SQL candidate extracted.")
    elapsed = time.monotonic() - start
    draft.update(t=t, request_seed=request_seed, workers=cfg["workers"],
                 api_timeout=client.timeout, max_retries=client.retries, prompt_hash=llm.digest(messages),
                 llm_s=draft['latency_s'], sqlite_s=round(elapsed, 6),
                 latency_s=round(draft['latency_s'] + elapsed, 6), **result)
    draft['score'] = llm.heuristic(row['question'], draft)
    return draft


def collect_question(row, cfg, arms, cache, client):
    """Finish every trajectory. Never feed the label or oracle query to a generator."""
    snapshot = _snapshot(row)
    schema = _schema(*snapshot)
    identity = llm.digest([row['qid'], row['db_id'], row['question'], row['evidence'],
                           snapshot, schema, cfg['protocol']])
    directory = cache / identity[:2] / identity
    for seed in cfg['seeds']:
        # One file per seed. Each completed candidate is persisted before the next call.
        path = directory / f'{seed}.json'
        log = read(path) if path.exists() else dict(qid=row['qid'], seed=seed, arms={})
        for arm in arms:
            steps = log['arms'].setdefault(arm, [])
            while len(steps) <= cfg['repairs']:
                t = len(steps)
                if t == 0 and 'initial' in log:
                    step = log['initial']
                else:
                    step = _draft(row, schema, seed, arm, t, steps[-1] if steps else None, cfg, client)
                    if t == 0:
                        log['initial'] = step
                steps.append(step)
                write(path, log)
    return directory


def _score(row, path, cfg, arms):
    # The reference is executed once per question, only after generation completes.
    ref = _sql(row, row['gold'], cfg)
    for seed in cfg['seeds']:
        log = read(path / f'{seed}.json')
        for arm in arms:
            steps = []
            for draft in log['arms'][arm][:cfg['repairs']+1]:
                match = sqlite_eval.compare(draft, ref)
                step = {k: v for k, v in draft.items() if not k.startswith('_') and k != 'preview'}
                step['ok'] = None if match is None else int(match)
                steps.append(step)
            yield dict(qid=row['qid'], db_id=row['db_id'], seed=seed, arm=arm,
                       difficulty=row['difficulty'], gold_status=ref['status'], steps=steps)


def signature(cfg):
    keys = ('model', 'base_url', 'temperature', 'max_tokens', 'extra_body',
            'max_rows', 'sql_timeout', 'model_revision')
    sources = [Path(__file__), Path(llm.__file__), Path(sqlite_eval.__file__), Path(data.__file__)]
    return llm.digest([{k: cfg[k] for k in keys},
                       [p.read_text(encoding='utf-8') for p in sources],
                       sqlite3.sqlite_version, platform.python_version()])


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(dest):
    progress = read(dest/'progress.json')
    if progress.get('phase') != 'complete':
        raise RuntimeError(f'Incomplete {dest}, resume collection first.')
    sha = file_sha(dest/'scored.jsonl')
    if progress.get("scored_sha256") != sha:
        raise ValueError(f'Scored file checksum mismatch in {dest}. Restore it or use a fresh run.')
    return sha


def quality(rows):
    steps = [step for r in rows for step in r["steps"]]
    return dict(trajectories=len(rows), candidates=len(steps),
                status_counts=dict(Counter(s["status"] for s in steps)),
                finish_counts=dict(Counter(str(s["finish_reason"]) for s in steps)),
                reference_status=dict(Counter(r["gold_status"] for r in rows)),
                retried_calls=sum(s["attempts"] > 1 for s in steps),
                input_tokens=sum(s["input_tokens"] for s in steps),
                output_tokens=sum(s["output_tokens"] for s in steps))


def collect(rows, split, cfg, arms, cache, dest, client):
    """Keep raw checkpoints separate from scored files. Race-free for one runner per root."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dict(split=split, arms=arms, seeds=cfg['seeds'], repairs=cfg['repairs'],
                    protocol=cfg['protocol'], question_ids=[r['qid'] for r in rows],
                    data_hash=llm.digest([[r, _snapshot(r)] for r in rows]),
                    db_ids=sorted({r["db_id"] for r in rows}),
                    python=platform.python_version(), sqlite=sqlite3.sqlite_version)
    meta = dest/'manifest.json'
    if meta.exists() and read(meta) != manifest:
        raise ValueError(f"Manifest mismatch for {split}. Use a fresh --run-dir.")
    for other in (['dev', 'spider'] if split == 'train' else ['train']):
        prior = dest.parent/other/'manifest.json'
        if prior.is_file() and set(manifest['db_ids']) & set(read(prior)['db_ids']):
            raise ValueError(f'Database overlap between {split} and {other}')
    status = dest/'progress.json'
    if status.exists() and read(status)['phase'] == 'complete':
        if not meta.is_file():
            raise ValueError('Missing manifest for completed collection.')
        verify(dest)
        print(f"{split}: reusing verified scored trajectories", flush=True)
        return
    write(meta, manifest)
    write(status, dict(phase='generating', completed=0, total=len(rows)))

    def run_one(row):
        try:
            return collect_question(row, cfg, arms, cache, client)
        except Exception as exc:
            raise RuntimeError(f"Generation failed for {row['qid']}: {exc}") from exc

    paths = []
    # Bound work submitted in advance: a stopped endpoint should not queue the whole split.
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for i in range(0, len(rows), cfg['workers']):
            paths.extend(pool.map(run_one, rows[i:i+cfg['workers']]))
            done = len(paths)
            write(status, dict(phase='generating', completed=done, total=len(rows)))
            print(f"{split}: {done}/{len(rows)} questions (cached or collected)", flush=True)

        def labels():
            for i in range(0, len(rows), cfg['workers']):
                block = list(zip(rows[i:i+cfg['workers']], paths[i:i+cfg['workers']]))
                for group in pool.map(lambda pair: list(_score(*pair, cfg, arms)), block):
                    yield from group
                write(status, dict(phase='scoring', completed=i+len(block), total=len(rows)))

        write(dest/'scored.jsonl', labels(), lines=True)
    write(status, dict(phase='complete', completed=len(rows), total=len(rows),
                       scored_sha256=file_sha(dest/'scored.jsonl')))
    print(f"{split}: saved {dest/'scored.jsonl'}", flush=True)
