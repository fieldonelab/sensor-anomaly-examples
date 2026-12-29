"""평가: 부품별 이상 탐지. 정상 = 그 부품이 정상 값, 나머지 부품 상태는 마음대로(방해 요인).

시험대 자료는 같은 조건의 사이클이 연달아 있으므로(근접 중복), 무작위 분할은 낙관적이다.
→ 조건 조합(냉각기·밸브·펌프·어큐뮬레이터)을 한 묶음으로 보고, 묶음째로 학습/시험에 나눈다.
"""
from __future__ import annotations
import numpy as np
from .data import LABELS, NORMAL

COMPONENTS = ["cooler", "valve", "pump", "accumulator"]


def auroc(normal_scores, anomaly_scores) -> float:
    """P(이상 점수 > 정상 점수) + 0.5 P(같음) — 만–휘트니 U 로 계산."""
    a = np.asarray(anomaly_scores, float); n = np.asarray(normal_scores, float)
    allv = np.concatenate([n, a])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # 동점은 평균 순위
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    u = ranks[len(n):].sum() - len(a) * (len(a) + 1) / 2
    return float(u / (len(a) * len(n)))


def group_split(labels: np.ndarray, normal_mask: np.ndarray, seed: int, frac: float = 0.5):
    """정상 사이클을 조건 조합 묶음째로 나눈다. (train_idx, test_normal_idx)."""
    rng = np.random.default_rng(seed)
    idx = np.nonzero(normal_mask)[0]
    keys = [tuple(labels[i, :4]) for i in idx]
    uniq = sorted(set(keys))
    rng.shuffle(uniq)
    cut = max(1, int(round(len(uniq) * frac)))
    train_keys = set(uniq[:cut])
    tr = np.array([i for i, k in zip(idx, keys) if k in train_keys])
    te = np.array([i for i, k in zip(idx, keys) if k not in train_keys])
    return tr, te


def normal_mask(labels: np.ndarray, component: str) -> np.ndarray:
    return labels[:, LABELS.index(component)] == NORMAL[component]


def run_component(X, labels, component, make_detectors: dict, seeds=range(10), quantile=0.99):
    """반환: {검출기: {'auroc': [seed별], 'fpr': [...], 'tpr_by_level': {수준: [...]}}}"""
    nm = normal_mask(labels, component)
    anom = np.nonzero(~nm)[0]
    col = LABELS.index(component)
    levels = sorted(set(labels[anom, col]), reverse=True) if component != "pump" else sorted(set(labels[anom, col]))
    out = {name: {"auroc": [], "fpr": [], "tpr_by_level": {int(l): [] for l in levels}} for name in make_detectors}
    for seed in seeds:
        tr, te = group_split(labels, nm, seed)
        for name, make in make_detectors.items():
            det = make().fit(X[tr])
            thr = np.quantile(det.score(X[tr]), quantile)
            s_te, s_an = det.score(X[te]), det.score(X[anom])
            out[name]["auroc"].append(auroc(s_te, s_an))
            out[name]["fpr"].append(float((s_te > thr).mean()))
            for l in levels:
                sel = labels[anom, col] == l
                out[name]["tpr_by_level"][int(l)].append(float((s_an[sel] > thr).mean()))
    return out
