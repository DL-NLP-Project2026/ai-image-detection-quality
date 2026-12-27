"""Shared loading code for the analysis scripts (no GPU needed).

Expected layout (created by the notebooks, copied here without the large model.pt weight files):
    results/run_files/<results_folder>/runs/<run_name>/result.json        metrics, configuration, validation curve
    results/run_files/<results_folder>/runs/<run_name>/test_probs.npz     predicted probability of "AI-generated" for each of the 14 test conditions
    results/labels/test_labels.npy                                       labels of the 19,168 test images (0 = real, 1 = AI-generated)
"""
import json, glob, os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RUNS_DIR = os.path.join(ROOT, 'results', 'run_files')
LABELS = os.path.join(ROOT, 'results', 'labels', 'test_labels.npy')
CONDS = ['clean', 'jpeg_q90', 'jpeg_q70', 'jpeg_q50', 'jpeg_q30', 'blur_s0.5', 'blur_s1.0', 'blur_s1.5',
         'noise_s0.01', 'noise_s0.03', 'noise_s0.05', 'res_24', 'res_16', 'res_8']
# results_final holds the earliest runs (basic CNN and the 112x112 ResNet-18 and DeiT-small); their model names are renamed here
RENAME = {'results_224': {}, 'results_final': {'resnet18': 'resnet18_112', 'deit_small': 'deit_small_112'}}


def load_labels():
    return np.load(LABELS).astype(np.int8)


def load_runs(runs_dir=RUNS_DIR):
    """One row per finished (non-smoke) run."""
    rows = []
    for folder, ren in RENAME.items():
        for f in sorted(glob.glob(os.path.join(runs_dir, folder, 'runs', '*', 'result.json'))):
            r = json.load(open(f)); c = r['cfg']
            if c.get('smoke'):
                continue
            rows.append(dict(model=ren.get(c['model'], c['model']), mode=c['mode'], lr=c['lr'], seed=c['seed'], img_size=c['img_size'],
                             best_val_auroc=r['best_val_auroc'], best_epoch=r['best_epoch'], minutes=r['train_seconds'] / 60,
                             folder=folder, run=os.path.basename(os.path.dirname(f)), dir=os.path.dirname(f), test=r['test']))
    return pd.DataFrame(rows)


def chosen_runs(df):
    """Keep the runs with the learning rate that has the best shared-validation AUROC on seed 0 (same rule for every configuration)."""
    keep = []
    for (m, md), g in df.groupby(['model', 'mode']):
        lr = g[g.seed == 0].sort_values('best_val_auroc', ascending=False).iloc[0].lr
        keep.append(g[np.isclose(g.lr, lr)])
    return pd.concat(keep).sort_values(['model', 'mode', 'seed']).reset_index(drop=True)


def main_runs(df):
    """Chosen runs without the from-scratch variants (which have one seed)."""
    ch = chosen_runs(df)
    return ch[~ch.model.str.contains('scratch')].reset_index(drop=True)


def load_probs(run_dir):
    return np.load(os.path.join(run_dir, 'test_probs.npz'))
