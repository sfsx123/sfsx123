"""Python 3.10+, local SQLite and an existing OpenAI-compatible chat service."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys

from . import analysis, budget, data, engine, llm, policy

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'dev', 'spider')
ACTIONS = ('check', 'collect', 'analyze', 'fit', 'evaluate', 'pipeline', 'status')


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=ACTIONS)
    p.add_argument('--config', type=Path, default=ROOT/'configs/pilot.json')
    p.add_argument('--data-root', type=Path, default=os.getenv('BIRD_ROOT'))
    p.add_argument('--base-url', default=os.getenv('REPAIR_BASE_URL', 'http://127.0.0.1:8013/v1'))
    p.add_argument('--model', default=os.getenv('REPAIR_MODEL'))
    p.add_argument('--model-revision', default=os.getenv('REPAIR_REVISION'))
    p.add_argument('--run-dir', type=Path, help='Separate directory per frozen experiment.')
    p.add_argument('--cache-dir', type=Path, help='Shared checkpoints (defaults to RUN_PARENT/_cache).')
    p.add_argument('--workers', type=int, default=int(os.getenv('REPAIR_WORKERS', '2')))
    p.add_argument('--api-timeout', type=int, default=180)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--cost-per-1k', type=float)
    p.add_argument('--probe', action='store_true', help='check only: GET /models. No inference.')
    p.add_argument('--split', choices=SPLITS, help='check, collect or analyze a single configured split')
    a = p.parse_args(argv)
    if a.workers < 1 or a.api_timeout <= 0 or a.retries < 0:
        p.error('Invalid worker, timeout or retry count.')
    if a.split and a.action not in ('check', 'collect', 'analyze'):
        p.error('--split applies to check/collect/analyze only')
    if a.probe and a.action != 'check':
        p.error('--probe applies to check only')
    if not a.data_root and a.action in ('check', 'collect', 'pipeline'):
        p.error('Supply --data-root or set BIRD_ROOT to the unpacked dataset directory.')
    return a


def settings(a):
    cfg = engine.read(a.config)
    known = set(engine.read(ROOT/'configs/pilot.json'))
    if set(cfg) != known:
        raise ValueError(f"Invalid config keys: {sorted(known ^ set(cfg))}")
    for key in ('model', 'model_revision', 'cost_per_1k'):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    if not cfg['model'] or not cfg['model_revision']:
        raise ValueError('Set model and model_revision.')
    if type(cfg['resample']) is not bool or not isinstance(cfg['extra_body'], dict):
        raise ValueError("resample must be boolean and extra_body must be an object")
    if set(cfg['extra_body']) - {'chat_template_kwargs', 'top_p', 'top_k', 'min_p'}:
        raise ValueError("Unsupported extra_body keys")
    for k in ('repairs', 'max_rows', 'max_tokens'):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    for k in SPLITS:
        if cfg[k] is not None and (type(cfg[k]) is not int or cfg[k] < 0):
            raise ValueError(f'{k} must be null (skip), 0 (all) or a positive count')
    if cfg['train'] is None or (a.split and cfg[a.split] is None):
        raise ValueError("train and the requested split must be enabled.")
    seeds = cfg['seeds']
    if (not isinstance(seeds, list) or not seeds or any(type(x) is not int for x in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Specify unique integer seeds")
    if not (0 < cfg['sql_timeout'] < math.inf and 0 <= cfg['temperature'] <= 2 and
            0 <= cfg['cost_per_1k'] < math.inf):
        raise ValueError("Invalid sql_timeout, temperature or cost_per_1k.")
    if len(seeds) > 1 and not cfg['temperature']:
        raise ValueError('Use one seed when temperature is zero.')
    cfg.update(base_url=llm.endpoint(a.base_url), workers=a.workers)
    cfg['protocol'] = engine.signature(cfg)
    return cfg


@contextmanager
def lock(root):
    """OS releases lock on exit, including hard crashes."""
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.runner.lock').open('a+b') as f:
        try:
            if os.name == 'nt':
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another process is using {root}.') from exc
        yield


def arms_for(split, cfg):
    return ['repair', 'resample'] if cfg['resample'] and split != 'train' else ['repair']


def check_inputs(a, cfg, splits):
    datasets, dbs = {}, {}
    for split in splits:
        rows = data.load(a.data_root, split)
        selected = data.sample(rows, cfg[split], cfg['sampling_seed'])
        dbs[split] = {row['db_id'] for row in rows}
        datasets[split] = selected
        calls = len(selected) * len(cfg['seeds']) * (1+cfg['repairs']*len(arms_for(split, cfg)))
        print(f"{split}: {len(rows)} questions, {len(dbs[split])} databases; "
              f"{len(selected)} selected; {calls} generation calls before reuse/retries")
    for s in splits:
        if s != 'train' and dbs.get('train', set()) & dbs[s]:
            raise ValueError(f"Database overlap: train and {s}")
    print(f"Model: {cfg['model']}, revision: {cfg['model_revision']}, "
          f"protocol: {cfg['protocol'][:12]}", flush=True)
    return datasets


def groups(dest, split, cfg):
    sub = dest/split
    engine.verify(sub)
    manifest = engine.read(sub/'manifest.json')
    if manifest['protocol'] != cfg['protocol']:
        raise ValueError('Collection protocol mismatch.')
    rows = engine.traces(sub/'scored.jsonl')
    if len(arms_for(split, cfg)) == 2:
        def paired(arm):
            return {(r['qid'], r['seed']): (r['db_id'], r['gold_status'], r['steps'][0])
                    for r in rows if r['arm'] == arm and r['steps']}
        if paired('repair') != paired('resample'):
            raise ValueError('The two arms must share questions, seeds, labels and initial drafts.')
    for arm in arms_for(split, cfg):
        group = [r for r in rows if r['arm'] == arm]
        expected = {(q, s) for q in manifest['question_ids'] for s in cfg['seeds']}
        if (len(group) != len(expected) or {(r['qid'], r['seed']) for r in group} != expected
                or any(len(r['steps']) != cfg['repairs']+1 for r in group)):
            raise ValueError(f"Missing, duplicated or truncated {split}/{arm} trajectories.")
        yield arm, group


def provenance(dest, cfg):
    return dict(train_sha256=engine.verify(dest/'train'),
                protocol=cfg['protocol'], policy_sha256=engine.file_sha(policy.__file__),
                model_sha256=engine.file_sha(dest/'train/repair/policy_model.json'))


def frozen_model(dest, cfg):
    folder = dest/'train/repair'
    if engine.read(folder/'fit_manifest.json') != provenance(dest, cfg):
        raise ValueError('Model provenance mismatch. Re-fit on the frozen train split first.')
    return engine.read(folder/'policy_model.json')


def main(argv=None):
    a = parse(argv)
    dest = (a.run_dir or ROOT/'runs'/a.config.stem).expanduser().resolve()
    cache = (a.cache_dir or dest.parent/'_cache').expanduser().resolve()
    if a.action == 'status':
        for s in SPLITS:
            path = dest/s/'progress.json'
            if path.is_file():
                print(s, engine.read(path))
        print('Last run state:', engine.read(dest/'state.json') if (dest/'state.json').exists()
              else 'No state found. Check --run-dir.')
        return
    cfg = settings(a)
    splits = [a.split] if a.split else [s for s in SPLITS if cfg[s] is not None]
    if a.action in ('check', 'collect', 'pipeline'):
        datasets = check_inputs(a, cfg, splits)
        client = llm.Client(cfg['base_url'], a.api_timeout, a.retries)
        if a.action == 'check':
            if a.probe:
                models = client.models()
                if cfg['model'] not in models:
                    raise ValueError(f'Unknown served model name. Available: {models}')
                print("Model listed by /models. Generation was not tested.")
            return
    if a.action == 'evaluate' and splits == ['train']:
        raise ValueError("No holdout configured. Use quick or study for stage 3 evaluation.")
    if dest == cache:
        raise ValueError("Keep checkpoint cache separate from run directory.")
    with lock(cache), lock(dest):
        config_path = dest/'config.json'
        frozen = {k:v for k,v in cfg.items() if k != 'workers'}
        if config_path.exists() and engine.read(config_path) != frozen:
            raise ValueError("Frozen config or code changed. Use the original settings or a fresh --run-dir.")
        if not config_path.exists() and a.action not in ('collect', 'pipeline'):
            raise ValueError("No saved collection in this run directory.")
        engine.write(config_path, frozen)
        state = dest/'state.json'
        phase = 'starting'
        try:
            for split in splits:
                if a.action == 'fit' and split != 'train' or a.action == 'evaluate' and split == 'train':
                    continue
                if a.action in ('collect', 'pipeline'):
                    phase = 'collect:'+split
                    engine.write(state, dict(action=a.action, phase=phase))
                    engine.collect(datasets[split], split, cfg, arms_for(split, cfg),
                                   cache, dest/split, client)
                    if a.action == 'collect':
                        continue
                summaries = {}
                for arm, rows in groups(dest, split, cfg):
                    folder = dest/split/arm
                    if a.action in ('analyze', 'pipeline'):
                        phase = f'analyze:{split}:{arm}'
                        engine.write(state, dict(action=a.action, phase=phase))
                        engine.write(folder/'quality.json', engine.quality(rows))
                        info = analysis.analyze(rows, folder)
                        print(phase, 'valid questions:', info['n_valid_questions'], flush=True)
                    if split == 'train' and a.action in ('fit', 'pipeline'):
                        phase = 'fit:train'
                        engine.write(state, dict(action=a.action, phase=phase))
                        policy.fit(rows, folder, cost_per_1k=cfg['cost_per_1k'])
                        engine.write(folder/'fit_manifest.json', provenance(dest, cfg))
                    if split != 'train' and a.action in ('evaluate', 'pipeline'):
                        phase = f'evaluate:{split}:{arm}'
                        engine.write(state, dict(action=a.action, phase=phase))
                        model = frozen_model(dest, cfg) if arm == 'repair' else None
                        summaries[arm] = policy.evaluate(rows, model, folder, cost_per_1k=cfg['cost_per_1k'])
                if len(summaries) == 2:
                    budget.compare(summaries, dest/split)
                    policy.compare_fixed(summaries, dest/split)
            engine.write(state, dict(action=a.action, phase='complete', splits=splits))
            print(f"{a.action} finished. Results: {dest}", flush=True)
        except BaseException as exc:
            engine.write(state, dict(action=a.action, phase='failed', at=phase, kind=type(exc).__name__))
            raise


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        sys.exit(str(error))
