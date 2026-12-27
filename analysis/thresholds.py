"""Validation-selected decision threshold versus the fixed threshold 0.5 (no GPU needed).

The threshold is the value that maximises balanced accuracy on the shared validation set (clean plus four medium degradations).
It is then applied to the 14 test conditions. Needs results_extra/runs/<folder>__<run>/val_probs.npz from notebook 13.
Usage: python analysis/thresholds.py <path to results_extra/runs>
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import load_runs, chosen_runs, load_labels, CONDS, ROOT

def best_threshold(p, y):
    grid = np.linspace(0.02, 0.98, 97)
    ba = [0.5 * ((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) for t in grid]
    return float(grid[int(np.argmax(ba))])

def bal_acc(p, y, t):
    return 0.5 * ((p[y == 1] >= t).mean() + (p[y == 0] < t).mean())

def main(extra):
    df = chosen_runs(load_runs()); y = load_labels(); rows = []
    for _, r in df.iterrows():
        fp = os.path.join(extra, f"{r.folder}__{r.run}", 'val_probs.npz')
        if not os.path.exists(fp):
            continue  # runs outside the 48 final configurations (e.g. from-scratch runs)
        vp = np.load(fp)
        t = best_threshold(vp['p'], vp['y'])
        tp = np.load(os.path.join(r.dir, 'test_probs.npz'))
        for c in CONDS:
            p = tp[c]
            rows.append(dict(model=r.model, mode=r['mode'], seed=r.seed, cond=c, thr=t,
                             ba_fixed=bal_acc(p, y, 0.5), ba_val=bal_acc(p, y, t)))
    d = pd.DataFrame(rows)
    out = os.path.join(ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, 'threshold_by_run_condition.csv'), index=False)
    g = d.groupby(['model', 'mode', 'cond']).agg(thr=('thr', 'mean'), ba_fixed=('ba_fixed', 'mean'), ba_val=('ba_val', 'mean')).reset_index()
    g.to_csv(os.path.join(out, 'threshold_by_condition.csv'), index=False)
    m = g.groupby(['model', 'mode']).agg(thr=('thr', 'mean'), ba_fixed=('ba_fixed', 'mean'), ba_val=('ba_val', 'mean')).reset_index()
    m.to_csv(os.path.join(out, 'threshold_mean14.csv'), index=False)
    print(m.round(4).to_string())

if __name__ == '__main__':
    main(sys.argv[1])
