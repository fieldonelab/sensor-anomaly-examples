"""평가 전부: python scripts/run_eval.py → results/eval.json, figures/01~03 (data/hydraulic_features.csv 필요)"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sensanom import data, evaluate as ev
from sensanom.detectors import MahalanobisDetector, PCAMonitor, RobustZ

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
NAVY, AMBER, GREY, RED, BLUE = "#13314D", "#E8A317", "#868C95", "#B5402F", "#4C7A9B"
SEEDS = range(20)


class IForest:
    def __init__(self):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, random_state=0)

    def fit(self, X):
        self.m.fit(X); return self

    def score(self, X):
        return -self.m.score_samples(X)


DETS = {"RobustZ": RobustZ, "Mahalanobis": MahalanobisDetector, "PCA T²/SPE": PCAMonitor, "IsolationForest": IForest}

if __name__ == "__main__":
    labels, X = data.load_csv(ROOT / "data" / "hydraulic_features.csv")
    res = {c: ev.run_component(X, labels, c, DETS, seeds=SEEDS) for c in ev.COMPONENTS}
    summary = {c: {d: {"auroc_mean": float(np.mean(v["auroc"])), "auroc_std": float(np.std(v["auroc"])), "fpr_mean": float(np.mean(v["fpr"])),
                       "tpr_by_level": {l: float(np.mean(t)) for l, t in v["tpr_by_level"].items()}} for d, v in r.items()} for c, r in res.items()}
    (ROOT / "results" / "eval.json").write_text(json.dumps({"seeds": len(list(SEEDS)), "quantile": 0.99, "summary": summary}, indent=1))

    fig, ax = plt.subplots(figsize=(8.5, 3.9)); w = 0.2
    for k, (d, col) in enumerate(zip(DETS, (GREY, BLUE, NAVY, AMBER))):
        m = [summary[c][d]["auroc_mean"] for c in ev.COMPONENTS]; s = [summary[c][d]["auroc_std"] for c in ev.COMPONENTS]
        ax.bar(np.arange(4) + (k - 1.5) * w, m, w, yerr=s, color=col, label=d, capsize=2)
    ax.axhline(0.5, color=RED, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels(ev.COMPONENTS)
    ax.set(ylabel="AUROC (mean ± sd over 20 splits)", ylim=(0.4, 1.0), title="Unsupervised detection of each degraded component (dotted: chance)")
    ax.legend(ncol=4, fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(FIG / "01_auroc_by_component.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for a, c in zip(ax, ev.COMPONENTS):
        t = summary[c]["PCA T²/SPE"]["tpr_by_level"]
        lv = list(t); a.bar([str(l) for l in lv], [t[l] for l in lv], color=NAVY)
        a.axhline(summary[c]["PCA T²/SPE"]["fpr_mean"], color=RED, ls="--", lw=1)
        a.set(title=c, xlabel="component condition")
    ax[0].set_ylabel("detection rate"); ax[0].set_ylim(0, 1.05)
    fig.suptitle("PCA T²/SPE at the train-normal 99th-percentile threshold (dashed: false-alarm rate on unseen normal conditions)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "02_detection_by_severity.png"); plt.close(fig)

    nm = ev.normal_mask(labels, "cooler"); tr, te = ev.group_split(labels, nm, 0)
    det = PCAMonitor().fit(X[tr]); s = det.score(X)
    fig, ax = plt.subplots(figsize=(7.5, 3.6)); bins = np.geomspace(max(s.min(), 1e-2), s.max(), 40)
    ax.hist(s[tr], bins, color=NAVY, alpha=.7, label="train (normal)")
    ax.hist(s[te], bins, color=BLUE, alpha=.7, label="held-out normal (unseen conditions)")
    ax.hist(s[~nm], bins, color=AMBER, alpha=.7, label="cooler degraded")
    ax.axvline(np.quantile(s[tr], .99), color=RED, ls="--"); ax.set_xscale("log")
    ax.set(xlabel="PCA T²/SPE score (log)", ylabel="cycles", title="Cooler: score distributions"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "03_cooler_score_hist.png"); plt.close(fig)
    for c in ev.COMPONENTS:
        print(c, {d: round(v["auroc_mean"], 3) for d, v in summary[c].items()})
