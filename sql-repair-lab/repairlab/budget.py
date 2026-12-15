"""Compare fixed-depth repair and independent sampling at equal expected token cost."""
import csv
from pathlib import Path


def _at(points, target):
    for p in points:
        if p['tokens'] == target:
            return p['ex'], p['policy'], p['policy'], 0.
    for a, b in zip(points, points[1:]):
        if a['tokens'] < target < b['tokens']:
            w = (target-a['tokens'])/(b['tokens']-a['tokens'])
            return (1-w)*a['ex'] + w*b['ex'], a['policy'], b['policy'], w
    raise ValueError('Budget out of range.')


def compare(summaries, dest: Path):
    by_arm = {arm: {m['policy']: m for m in stats['metrics']}
              for arm, stats in summaries.items()}
    out = []
    for selector in ('latest', 'vote', 'score'):
        curves = {}
        for arm in ('repair', 'resample'):
            series = by_arm[arm]
            curves[arm] = [series['fixed_0/latest']] + [
                series[f'fixed_{t}/{selector}']
                for t in range(1, summaries[arm]['coverage']['horizon']+1)]
        top = min(pts[-1]['tokens'] for pts in curves.values())
        bottom = max(pts[0]['tokens'] for pts in curves.values())
        budgets = sorted({p['tokens'] for pts in curves.values() for p in pts
                          if bottom <= p['tokens'] <= top})
        for target in budgets:
            row = dict(selector=selector, expected_tokens=target)
            for arm, pts in curves.items():
                ex, low, high, w = _at(pts, target)
                row.update({arm+'_ex':ex, arm+'_low':low, arm+'_high':high, arm+'_weight_high':w})
            row['delta_ex'] = row['repair_ex']-row['resample_ex']
            out.append(row)
    if not out:
        raise ValueError("No shared cost range. Check common initial drafts.")
    with (dest/'matched_budget.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return out
