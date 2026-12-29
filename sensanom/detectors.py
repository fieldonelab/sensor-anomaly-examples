"""정상 자료만으로 맞추는(비지도) 이상 점수. 모두 NumPy. 점수가 클수록 이상.

- MahalanobisDetector: 표준화 → 정칙화한 공분산의 마할라노비스 거리².
- PCAMonitor: 주성분 부분공간의 Hotelling T² 와 잔차 SPE(Q). 다변량 통계적 공정 관리의 표준 지표.
- RobustZ: 특징별 중앙값·MAD 로 표준화한 |z| 의 최댓값(가장 단순한 기준선).
"""
from __future__ import annotations
import numpy as np


class _Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 1e-12 * (1 + np.abs(self.mu)), sd, 1.0)    # 상수 열은 그대로 둠
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class MahalanobisDetector:
    def __init__(self, ridge: float = 1e-2):
        self.ridge = ridge

    def fit(self, X):
        self.std = _Standardizer().fit(X)
        Z = self.std(X)
        C = np.cov(Z, rowvar=False)
        C = (1 - self.ridge) * C + self.ridge * np.eye(C.shape[0])          # 수축(shrinkage)
        self.P = np.linalg.inv(C)
        return self

    def score(self, X):
        Z = self.std(X)
        return np.einsum("ij,jk,ik->i", Z, self.P, Z)


class PCAMonitor:
    def __init__(self, var: float = 0.95):
        self.var = var

    def fit(self, X):
        self.std = _Standardizer().fit(X)
        Z = self.std(X)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = s**2 / (len(Z) - 1)
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.var) + 1)
        self.k, self.V, self.lam = k, Vt[:k].T, lam[:k]
        self.t2_lim = float(np.quantile(self._t2(Z), 0.99))
        self.spe_lim = float(np.quantile(self._spe(Z), 0.99))
        return self

    def _t2(self, Z):
        T = Z @ self.V
        return (T**2 / self.lam).sum(axis=1)

    def _spe(self, Z):
        R = Z - (Z @ self.V) @ self.V.T
        return (R**2).sum(axis=1)

    def scores(self, X):
        Z = self.std(X)
        return self._t2(Z), self._spe(Z)

    def score(self, X):
        """T² 와 SPE 를 각자의 정상 99 % 한계로 나눠 큰 쪽을 쓴다."""
        t2, spe = self.scores(X)
        return np.maximum(t2 / self.t2_lim, spe / self.spe_lim)


class RobustZ:
    def fit(self, X):
        self.med = np.median(X, axis=0)
        mad = np.median(np.abs(X - self.med), axis=0) * 1.4826
        self.mad = np.where(mad > 1e-12 * (1 + np.abs(self.med)), mad, 1.0)
        return self

    def score(self, X):
        return np.abs((X - self.med) / self.mad).max(axis=1)
