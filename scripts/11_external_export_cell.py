# Run this cell AFTER the results cell of Notebook 8 (it needs the variables `ext`, `whole`, `gens`, `ext2`, `U`).
# It prints one compact JSON text. Copy it and send it back. It works on CPU (it only reads tables).
import json, numpy as np
CON = ['clean', 'jpeg_q50', 'blur_s1.0', 'noise_s0.03', 'res_16']
def ms(df, cond, metric, groups):
    d = df[(df.cond == cond) & (df.group.isin(groups))].groupby(['model', 'mode', 'group'])[metric].agg(['mean', 'std']).reset_index()
    return {f"{r.model}/{r['mode']}/{r.group}": [round(float(r['mean']), 4), None if np.isnan(r['std']) else round(float(r['std']), 4)] for _, r in d.iterrows()}
out = dict(
    auroc_ms={c: ms(whole, c, 'auroc', ['ALL']) for c in CON},
    acc_ms={c: ms(whole, c, 'acc', ['ALL']) for c in CON},
    f1_ms={c: ms(whole, c, 'f1', ['ALL']) for c in CON},
    recall_real_ms={c: ms(whole, c, 'recall_real', ['ALL']) for c in CON},
    recall_fake_ms={c: ms(whole, c, 'recall_fake', ['ALL']) for c in CON},
    gen_clean_auroc_ms=ms(ext2, 'clean', 'auroc', gens),
    gen_clean_f1_ms=ms(ext2, 'clean', 'f1', gens),
    gen_clean_recall_fake_ms=ms(ext2, 'clean', 'recall_fake', gens),
)
diffs = {}
for md_ in ['mixed', 'clean']:
    for a_, b_ in [('deit_small', 'resnet18'), ('swin_tiny', 'convnext_tiny'), ('resnet18', 'resnet18_112'), ('deit_small', 'deit_small_112')]:
        d_ = U.paired_diff(whole, a_, b_, md_)
        if d_ is not None: diffs[f"{a_}-{b_}/{md_}"] = json.loads(d_.to_json())
out['paired_diff'] = diffs
print(json.dumps(out, separators=(',', ':')))
