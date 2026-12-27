"""Rebuild the result tables of the report from the per-run files.

Outputs (results/tables/):
  run_manifest.csv      one row per run: model, mode, learning rate, seed, best epoch, validation AUROC, training minutes
  auroc_by_condition.csv  mean and standard deviation over the three seeds for each model, training mode and test condition
  auroc_mean14.csv      mean AUROC over the 14 conditions per seed, with the mean and standard deviation over seeds
Usage:  python analysis/make_tables.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *

df = load_runs(); ch = chosen_runs(df)
out = os.path.join(ROOT, 'results', 'tables'); os.makedirs(out, exist_ok=True)
df.drop(columns=['dir', 'test']).sort_values(['model', 'mode', 'lr', 'seed']).round(5).to_csv(os.path.join(out, 'run_manifest.csv'), index=False)
rows = []
for _, r in ch.iterrows():
    for c in CONDS:
        rows.append(dict(model=r.model, mode=r['mode'], seed=r.seed, cond=c, **r.test[c]))
long = pd.DataFrame(rows)
g = long.groupby(['model', 'mode', 'cond']).auroc.agg(['mean', 'std']).round(4).reset_index()
g['cond'] = pd.Categorical(g.cond, CONDS, ordered=True); g.sort_values(['model', 'mode', 'cond']).to_csv(os.path.join(out, 'auroc_by_condition.csv'), index=False)
m14 = long.groupby(['model', 'mode', 'seed']).auroc.mean().reset_index()
s = m14.groupby(['model', 'mode']).auroc.agg(['mean', 'std', 'count']).round(4).reset_index()
s.to_csv(os.path.join(out, 'auroc_mean14.csv'), index=False)
print(s.to_string(index=False))
