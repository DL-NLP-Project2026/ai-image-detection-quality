# ---- Extra numbers for the report tables (run AFTER the Results cell; no GPU needed) ----------------
import numpy as np, pandas as pd
ff = f.copy()
rr, rf = ff['recall_real'], ff['recall_fake']
ff['prec_fake'] = rf / (rf + 1 - rr)                       # balanced test set: equal number of real and fake images
ff['prec_real'] = rr / (rr + 1 - rf)
ff['f1_real']   = 2 * ff.prec_real * rr / (ff.prec_real + rr)
ff['macro_f1']  = (ff['f1'] + ff['f1_real']) / 2
order = [(m, md) for m in U.MODELS for md in ['clean', 'mixed'] if ((ff.model == m) & (ff['mode'] == md)).any()]

print("TABLE 8 - clean test set, threshold 0.5 (mean over seeds)")
c = ff[ff.cond == 'clean'].groupby(['model', 'mode'])[['auroc', 'macro_f1', 'prec_fake', 'recall_fake', 'recall_real']].mean().round(3)
display(c.loc[order])

print("\nTABLE 7 - validation AUROC at the best epoch (chosen LR), mean ± std over seeds; best epoch; clean test AUROC; mean test AUROC over 14 conditions")
ml = meta.merge(ff[['model', 'mode', 'lr', 'seed']].drop_duplicates(), on=['model', 'mode', 'lr', 'seed'])
v = ml.groupby(['model', 'mode']).agg(val_mean=('best_val_auroc', 'mean'), val_std=('best_val_auroc', 'std'),
                                      best_epoch=('best_epoch', 'mean'), minutes=('minutes', 'mean'), n_seeds=('seed', 'nunique')).round(4)
m14 = ff.groupby(['model', 'mode', 'seed'])['auroc'].mean().groupby(['model', 'mode']).agg(['mean', 'std']).round(4)
m14.columns = ['mean14', 'mean14_std']
display(v.join(m14).loc[order])

print("\nRECALL at threshold 0.5 under JPEG q30 and blur 1.0 (mean over seeds) - for the error table")
r = ff[ff.cond.isin(['jpeg_q30', 'blur_s1.0', 'res_8'])].groupby(['model', 'mode', 'cond'])[['recall_real', 'recall_fake']].mean().round(3)
display(r.unstack('cond').loc[order])

print("\nPARAMETER COUNTS (one-output head), millions")
try:
    for m in ['cnn', 'resnet18', 'deit_small', 'convnext_tiny', 'swin_tiny', 'efficientnet_b0']:
        print(f"  {m:16s}", round(sum(p.numel() for p in build_model(m).parameters()) / 1e6, 2))
except Exception as e:
    print("  could not count:", e)

print("\nPER-SEED clean and mean-14 AUROC (to check the spread)")
ps = ff.groupby(['model', 'mode', 'seed'])['auroc'].agg(mean14='mean').round(4).join(ff[ff.cond == 'clean'].set_index(['model', 'mode', 'seed'])['auroc'].round(4).rename('clean'))
display(ps)

out = RES_DIR / 'export_for_report.csv'
c.join(v).join(m14).to_csv(out); print("\nsaved:", out)
