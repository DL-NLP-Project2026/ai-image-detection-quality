# ---- Validation curves for the report figure (run after the Results cell; no GPU needed) ----------------
import json, numpy as np
curves = {}
for (m, md), g in f.groupby(['model', 'mode']):
    if m not in ['cnn', 'resnet18', 'deit_small', 'convnext_tiny', 'swin_tiny']:
        continue
    cs = []
    for (lr, s) in g[['lr', 'seed']].drop_duplicates().itertuples(index=False):
        for base in [RES_DIR, OLD_DIR]:
            p = base / 'runs' / U.run_name(m, md, lr, int(s)) / 'result.json'
            if p.exists():
                cs.append(json.load(open(p))['val_curve']); break
    if cs:
        a = np.array(cs); curves[f"{m}/{md}"] = dict(mean=[round(float(x), 4) for x in a.mean(0)],
                                                     std=[round(float(x), 4) for x in a.std(0, ddof=1)] if len(a) > 1 else None, n=len(a))
print(json.dumps(curves))
