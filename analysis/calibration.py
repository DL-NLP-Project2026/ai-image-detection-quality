"""Calibration and error-rate metrics from the saved test probabilities (threshold 0.5).

Per run and test condition: Brier score, expected calibration error (15 equal-width bins), average precision (AUPRC),
false-positive rate (real called generated) and false-negative rate (generated called real). The table averages the three seeds.
Usage:  python analysis/calibration.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.metrics import average_precision_score, brier_score_loss

def ece(p, yy, k=15):
    b = np.minimum((p * k).astype(int), k - 1); e = 0.0
    for i in range(k):
        m = b == i
        if m.any(): e += m.mean() * abs(p[m].mean() - yy[m].mean())
    return e

y = load_labels(); ch = main_runs(load_runs()); rows = []
for _, r in ch.iterrows():
    P = load_probs(r.dir)
    for c in CONDS:
        p = P[c].astype(np.float64); pred = p >= 0.5
        rows.append(dict(model=r.model, mode=r['mode'], seed=r.seed, cond=c, brier=brier_score_loss(y, p), ece=ece(p, y), auprc=average_precision_score(y, p),
                         fpr=float(pred[y == 0].mean()), fnr=float((~pred[y == 1]).mean())))
d = pd.DataFrame(rows); out = os.path.join(ROOT, 'results', 'tables')
d.groupby(['model', 'mode', 'cond']).mean(numeric_only=True).drop(columns='seed').round(4).reset_index().to_csv(os.path.join(out, 'calibration_by_condition.csv'), index=False)
m = d.groupby(['model', 'mode', 'seed']).mean(numeric_only=True).reset_index().groupby(['model', 'mode']).mean(numeric_only=True).drop(columns='seed').round(4)
m.to_csv(os.path.join(out, 'calibration_mean14.csv')); print(m.to_string())
