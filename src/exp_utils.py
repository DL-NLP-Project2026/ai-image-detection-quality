"""Helper functions for the experiment notebooks (no torch here, so they can be tested without a GPU)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import degradations as D

MODELS = ["cnn", "resnet18_112", "resnet18", "resnet18_scratch", "deit_small_112", "deit_small", "deit_small_scratch", "convnext_tiny", "swin_tiny", "efficientnet_b0"]
PLOT_MODELS = ["cnn", "resnet18", "deit_small", "convnext_tiny", "swin_tiny"]
MODES = ["mixed", "clean"]                          # mixed-quality training is prioritised
MODEL_LABEL = {"cnn": "Basic CNN", "resnet18": "ResNet-18 (224)", "resnet18_112": "ResNet-18 (112)", "resnet18_scratch": "ResNet-18 scratch (224)",
               "deit_small": "DeiT-small (224)", "deit_small_112": "DeiT-small (112)", "deit_small_scratch": "DeiT-small scratch (224)",
               "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny", "efficientnet_b0": "EfficientNet-B0"}
LR_GRID = [1e-3, 3e-4, 1e-4]
CONDITIONS = D.ALL_CONDITIONS


def run_name(model, mode, lr, seed):
    return f"{model}_{mode}_lr{lr:g}_s{seed}"


def planned_runs(models, modes, lrs, seeds):
    """Order: model/mode priority first (ResNet-18 + DeiT-small mixed come first)."""
    return [(m, md, lr, s) for m in models for md in modes for lr in lrs for s in seeds]


# ---------------------------------------------------------------- training stream
def degrade_sample(img, mode, seed, epoch, i):
    """One training image for (seed, epoch, image index). The random numbers depend only on
    (seed, epoch, i) -> every model sees exactly the same degraded images for the same seed."""
    rng = np.random.default_rng([int(seed), int(epoch), int(i)])
    if mode == "mixed":
        img = D.random_degrade(img, rng, p=0.5)
    if rng.random() < 0.5:                      # horizontal flip (same augmentation for all configs)
        img = img[:, ::-1]
    return np.ascontiguousarray(img, dtype=np.uint8)


# ---------------------------------------------------------------- data loading
def load_val(work_dir, n_per_cond=None):
    v = np.load(Path(work_dir) / "degraded_dedup" / "val_combined.npz")
    X, y, c = v["X"], v["y"], v["cond"]
    if n_per_cond:
        keep = np.concatenate([np.where(c == k)[0][:n_per_cond] for k in np.unique(c)])
        X, y, c = X[keep], y[keep], c[keep]
    return X, y, c, list(v["cond_names"])


def load_test(work_dir, n=None):
    out = {}
    for name in CONDITIONS:
        t = np.load(Path(work_dir) / "degraded_dedup" / f"test_{name}.npz")
        X, y = t["X"], t["y"]
        if n:                                    # smoke test only: balanced small subset
            idx = np.concatenate([np.where(y == 0)[0][: n // 2], np.where(y == 1)[0][: n // 2]])
            X, y = X[idx], y[idx]
        out[name] = (X, y)
    return out


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    from sklearn.metrics import roc_auc_score, f1_score
    y = np.asarray(y); p = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.5)
    pred = (p >= 0.5).astype(int)                # fixed threshold 0.5 (never tuned per condition)
    return dict(auroc=float(roc_auc_score(y, p)), acc=float((pred == y).mean()),
                f1=float(f1_score(y, pred, zero_division=0)),
                recall_real=float((pred[y == 0] == 0).mean()), recall_fake=float((pred[y == 1] == 1).mean()))


# ---------------------------------------------------------------- results
def load_results(results_dir):
    rows, meta = [], []
    for f in sorted(Path(results_dir).glob("runs/*/result.json")):
        r = json.load(open(f)); c = r["cfg"]
        meta.append(dict(model=c["model"], mode=c["mode"], lr=c["lr"], seed=c["seed"],
                         best_epoch=r["best_epoch"], best_val_auroc=r["best_val_auroc"], minutes=r["train_seconds"] / 60))
        for cond, m in r["test"].items():
            rows.append(dict(model=c["model"], mode=c["mode"], lr=c["lr"], seed=c["seed"], cond=cond, **m))
    return pd.DataFrame(rows), pd.DataFrame(meta)


def best_lr(meta, model, mode, grid_seed=0):
    """Learning rate chosen on the shared validation set (seed 0 only); same rule for every configuration."""
    s = meta[(meta["model"] == model) & (meta["mode"] == mode) & (meta.seed == grid_seed)]
    return None if len(s) == 0 else float(s.sort_values("best_val_auroc", ascending=False).iloc[0].lr)


def final_rows(df, meta):
    """Keep only the runs that use the chosen learning rate of each (model, mode)."""
    keep = []
    for (m, md), _ in meta.groupby(["model", "mode"]):
        lr = best_lr(meta, m, md)
        if lr is not None:
            keep.append(df[(df["model"] == m) & (df["mode"] == md) & (np.isclose(df.lr, lr))])
    return pd.concat(keep) if keep else df.iloc[0:0]


def mean_std_table(f, metric="auroc"):
    g = f.groupby(["model", "mode", "cond"])[metric].agg(["mean", "std", "count"]).reset_index()
    g["txt"] = g.apply(lambda r: f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["count"] > 1 else ""), axis=1)
    t = g.pivot(index=["model", "mode"], columns="cond", values="txt")
    t = t[[c for c in CONDITIONS if c in t.columns]]
    order = [(m, md) for m in MODELS for md in ["clean", "mixed"] if (m, md) in t.index]
    return t.loc[order]


def paired_diff(f, a="deit_small", b="resnet18", mode="mixed", metric="auroc"):
    """a minus b, paired by seed. Positive = a better."""
    x = f[(f["mode"] == mode) & (f.model.isin([a, b]))].pivot_table(index=["seed", "cond"], columns="model", values=metric)
    if a not in x or b not in x:
        return None
    x = x.dropna(); d = (x[a] - x[b]).reset_index(name="diff")
    g = d.groupby("cond")["diff"].agg(["mean", "std", "count"]).reindex([c for c in CONDITIONS if c in d.cond.unique()])
    return g.round(4)


# ---------------------------------------------------------------- figure
COL = {"cnn": "#5B9A74", "resnet18": "#4A78A8", "deit_small": "#C77B52", "convnext_tiny": "#8873B0", "swin_tiny": "#C9A24B"}   # soft, distinct colours
def plot_curves(f, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid = "#1f2328", "#e5e7eb"
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    titles = {"jpeg": "JPEG quality", "blur": "Gaussian blur σ", "noise": "Gaussian noise σ", "res": "Resolution (px)"}
    agg = f.groupby(["model", "mode", "cond"])["auroc"].agg(["mean", "std"]).reset_index()
    for ax, kind in zip(axes, D.LEVELS):
        conds = ["clean"] + [D.name_of(kind, l) for l in D.LEVELS[kind]]
        labels = ["clean"] + [str(l) for l in D.LEVELS[kind]]
        for m in PLOT_MODELS:
            for md, ls, mk in [("clean", "--", "o"), ("mixed", "-", "s")]:
                s = agg[(agg.model == m) & (agg["mode"] == md)].set_index("cond")
                if not set(conds) <= set(s.index):
                    continue
                y = s.loc[conds, "mean"].values; e = np.nan_to_num(s.loc[conds, "std"].values)
                ax.errorbar(range(len(conds)), y, yerr=e, color=COL[m], ls=ls, marker=mk, ms=6, lw=2, capsize=2,
                            label=f"{MODEL_LABEL[m]} – {md}-trained", mfc="white" if md == "clean" else COL[m])
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(labels, color=ink)
        ax.set_title(titles[kind], color=ink, fontsize=11); ax.grid(axis="y", color=grid); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Test AUROC", color=ink); axes[0].set_ylim(0.4, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)
