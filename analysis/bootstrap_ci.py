"""Bootstrap confidence intervals over the test images (paired between models) from the saved test probabilities.

For every bootstrap replicate the same resampled test images are used for all models, conditions and seeds, so differences between models
are paired. The statistic for one model and mode is the mean AUROC over its three seeds. The interval therefore describes the uncertainty
that comes from the finite test set. It does not include the variation between training runs; that is shown by the seed-level columns
(the differences of the three seeds and whether all three have the same sign).
Usage:  python analysis/bootstrap_ci.py [--reps 1000]
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=1000); ap.add_argument('--seed', type=int, default=12345)
a = ap.parse_args()
y = load_labels(); N = len(y); pos = y == 1
W = np.random.default_rng(a.seed).multinomial(N, np.full(N, 1.0 / N), size=a.reps).astype(np.float32)
ch = main_runs(load_runs())


def auc_boot(p):
    o = np.argsort(p, kind='stable'); ps = p[o]; starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]]); yo = pos[o]; Wo = W[:, o]
    wp = np.add.reduceat(Wo * yo, starts, axis=1); wn = np.add.reduceat(Wo * (~yo), starts, axis=1)      # ties count 0.5
    return (wp * (np.cumsum(wn, axis=1) - wn + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))


S, V = {}, {}
for (m, md), g in ch.groupby(['model', 'mode']):
    arr, val = [], []
    for _, r in g.sort_values('seed').iterrows():
        P = load_probs(r.dir); arr.append(np.stack([auc_boot(P[c].astype(np.float64)) for c in CONDS])); val.append([r.test[c]['auroc'] for c in CONDS])
    S[(m, md)] = np.stack(arr); V[(m, md)] = np.array(val)          # (seeds, conditions, reps) and (seeds, conditions)
    print('done', m, md, flush=True)
KEY = ['mean14', 'clean', 'jpeg_q30', 'blur_s1.0', 'noise_s0.05', 'res_8']
def boot(m, md, c): return S[(m, md)].mean(0).mean(0) if c == 'mean14' else S[(m, md)].mean(0)[CONDS.index(c)]
def point(m, md, c): v = V[(m, md)]; return v.mean() if c == 'mean14' else v[:, CONDS.index(c)].mean()
ci = lambda x: np.percentile(x, [2.5, 97.5])
out = os.path.join(ROOT, 'results', 'tables')
rows = [dict(model=m, mode=md, cond=c, auroc=point(m, md, c), lo=ci(boot(m, md, c))[0], hi=ci(boot(m, md, c))[1]) for (m, md) in sorted(S) for c in KEY]
pd.DataFrame(rows).round(4).to_csv(os.path.join(out, 'ci_models.csv'), index=False)
PAIRS = [('deit_small', 'resnet18'), ('deit_small', 'efficientnet_b0'), ('efficientnet_b0', 'resnet18'), ('swin_tiny', 'convnext_tiny'), ('deit_small', 'convnext_tiny'),
         ('deit_small', 'swin_tiny'), ('resnet18', 'resnet18_112'), ('deit_small', 'deit_small_112'), ('efficientnet_b0', 'cnn')]
rows = []
for a_, b_ in PAIRS:
    for md in ('clean', 'mixed'):
        for c in KEY:
            lo, hi = ci(boot(a_, md, c) - boot(b_, md, c)); va, vb = V[(a_, md)], V[(b_, md)]
            sd = (va - vb).mean(1) if c == 'mean14' else (va - vb)[:, CONDS.index(c)]
            rows.append(dict(a=a_, b=b_, mode=md, cond=c, diff=point(a_, md, c) - point(b_, md, c), lo=lo, hi=hi,
                             ci_excludes_zero=lo > 0 or hi < 0, seed_diffs=' / '.join(f'{x:+.4f}' for x in sd), seeds_agree=bool((sd > 0).all() or (sd < 0).all())))
for m in sorted({k[0] for k in S}):
    for c in KEY:
        lo, hi = ci(boot(m, 'mixed', c) - boot(m, 'clean', c)); sd = (V[(m, 'mixed')] - V[(m, 'clean')]).mean(1) if c == 'mean14' else (V[(m, 'mixed')] - V[(m, 'clean')])[:, CONDS.index(c)]
        rows.append(dict(a=m, b=m, mode='mixed minus clean', cond=c, diff=point(m, 'mixed', c) - point(m, 'clean', c), lo=lo, hi=hi, ci_excludes_zero=lo > 0 or hi < 0,
                         seed_diffs=' / '.join(f'{x:+.4f}' for x in sd), seeds_agree=bool((sd > 0).all() or (sd < 0).all())))
pd.DataFrame(rows).round(4).to_csv(os.path.join(out, 'ci_differences.csv'), index=False)
print('written ci_models.csv and ci_differences.csv')
