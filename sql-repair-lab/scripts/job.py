#!/usr/bin/env python3
"""Linux detached runner. Only explicit 'start' and 'run' commands use the model."""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repairlab import engine  # noqa: E402

PROFILES = ('smoke', 'pilot', 'quick', 'study')
REPORTS = frozenset({
    'rounds.csv', 'curves.svg', 'report.md', 'transitions.csv', 'markov_cv.csv',
    'policy_metrics.csv', 'policy_by_db.csv', 'policy_contrasts.csv', 'policy_report.md',
    'matched_budget.csv', 'paired_arms.csv', 'quality.json',
})


def package(dest):
    """Allowlist aggregate reports. No SQL, questions, per-trace decisions or server settings."""
    state = engine.read(dest/'state.json')
    if state.get('phase') != 'complete' or state.get('action') != 'pipeline':
        raise ValueError('Only package a completed pipeline.')
    output = dest/'reports.zip'
    with ZipFile(output.with_suffix('.zip.tmp'), 'w', ZIP_DEFLATED) as z:
        for split in state['splits']:
            for path in sorted((dest/split).rglob('*')):
                if path.is_file() and path.name in REPORTS and not path.is_symlink():
                    z.write(path, path.relative_to(dest))
        if not z.namelist():
            raise ValueError('No aggregate reports found.')
    os.replace(output.with_suffix('.zip.tmp'), output)
    print(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['start', 'status', 'run', 'pack', 'check'])
    p.add_argument('profile', choices=PROFILES)
    a = p.parse_args()
    name = a.profile
    run_root = Path(os.getenv('REPAIR_RUNS', ROOT/'runs')).expanduser().resolve()
    dest = run_root/name
    cmd = [sys.executable, '-u', '-m', 'repairlab']
    opts = ['--config', str(ROOT/'configs'/f'{name}.json'), '--run-dir', str(dest)]
    log = dest/'job.log'
    if a.action == 'status':
        subprocess.run(cmd+['status']+opts, cwd=ROOT, check=True)
        if log.exists():
            print('Log:', log)
            with log.open('rb') as f:
                f.seek(max(0, log.stat().st_size-2400))
                print('\n'.join(f.read().decode('utf-8', 'replace').splitlines()[-6:]))
        return
    if a.action == 'pack':
        package(dest)
        return
    if a.action in ('check', 'start'):
        subprocess.run(cmd+['check']+opts, cwd=ROOT, check=True)
        if a.action == 'check':
            return
    if a.action == 'start':
        if os.name != 'posix':
            raise SystemExit('Detached launch requires a POSIX server. For foreground use run.')
        dest.mkdir(parents=True, exist_ok=True)
        with log.open('ab') as out:
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                     'run', name], cwd=ROOT, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        print(f'Started launcher PID {proc.pid}. Check progress with '
              f'{sys.executable} scripts/job.py status {name}')
        print(f'Log: {log}')
        return
    print(datetime.now(timezone.utc).isoformat(), 'pipeline', name, flush=True)
    subprocess.run(cmd+['pipeline']+opts, cwd=ROOT, check=True)
    package(dest)


if __name__ == '__main__':
    if os.name == 'posix':
        os.umask(0o077)
    main()
