"""
Unsupervised fault detectors for the TEP (no fault labels used in training).

PCA  : static principal component analysis, Hotelling T^2 and Q (SPE)
DPCA : dynamic PCA (Ku et al., 1995; Russell et al., 2000) - each sample is
       augmented with its l previous samples so that serial correlation is
       captured by the model.
MW   : optional moving-window average of the monitoring statistics, a simple
       way to raise sensitivity to small, persistent faults.

Alarm limits are set empirically on an *independent* normal validation run
(quantile of the statistic), which avoids the normality / independence
assumptions behind the F and chi-square limits that are violated by TEP data.
Theoretical limits are also computed for reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


def lag_matrix(X: np.ndarray, lags: int) -> np.ndarray:
    """Rows [x(k), x(k-1), ..., x(k-l)]; first `lags` rows are dropped."""
    if lags == 0:
        return X
    n = X.shape[0]
    return np.hstack([X[lags - j: n - j] for j in range(lags + 1)])


def parallel_analysis(Z: np.ndarray, n_iter: int = 20, seed: int = 0) -> int:
    """Number of PCs whose eigenvalue exceeds that of same-size random data
    (Horn's parallel analysis, used by Russell et al. 2000)."""
    rng = np.random.default_rng(seed)
    n, m = Z.shape
    ev = np.sort(np.linalg.eigvalsh(np.cov(Z, rowvar=False)))[::-1]
    rand = np.zeros(m)
    for _ in range(n_iter):
        R = rng.standard_normal((n, m))
        rand += np.sort(np.linalg.eigvalsh(np.cov(R, rowvar=False)))[::-1]
    rand /= n_iter
    above = ev > rand
    return int(np.argmin(above)) if not above.all() else m


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """Causal moving average (uses only current and past samples)."""
    if w <= 1:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x, dtype=float)
    for k in range(len(x)):
        a = max(0, k - w + 1)
        out[k] = (c[k + 1] - c[a]) / (k + 1 - a)
    return out


@dataclass
class ThresholdDetector:
    """Baseline from the course Colab notebook: mean +/- n_sigma limits on a
    few monitored variables (default: XMEAS(7) reactor pressure)."""
    monitored: tuple = (6,)
    n_sigma: float = 3.0
    name: str = "3-sigma XMEAS(7)"
    lags: int = 0
    window: int = 1
    n_pc: int = 0
    lim_: dict = field(default_factory=dict)
    lim_theory_: dict = field(default_factory=dict)

    def fit(self, X_list):
        X = np.vstack(X_list)[:, list(self.monitored)]
        self.mu_, self.sd_ = X.mean(0), X.std(0, ddof=1)
        self.lim_ = {"z": self.n_sigma}
        return self

    def calibrate(self, X_val, target_far=0.01):
        return self          # limits fixed at n_sigma, as in the notebook

    def statistics(self, X):
        z = np.abs((X[:, list(self.monitored)] - self.mu_) / self.sd_).max(1)
        return {"z": z}

    def alarms(self, X):
        s = self.statistics(X)
        a = s["z"] > self.lim_["z"]
        return {"T2": a, "Q": a, "any": a}, s


@dataclass
class PCADetector:
    lags: int = 0                 # 0 -> static PCA, >0 -> DPCA
    n_pc: int | None = None       # None -> parallel analysis
    window: int = 1               # moving-average window on statistics
    alpha: float = 0.99           # nominal confidence for each statistic
    name: str = "PCA"

    keep_: np.ndarray = field(default=None, repr=False)
    mu_: np.ndarray = field(default=None, repr=False)
    sd_: np.ndarray = field(default=None, repr=False)
    P_: np.ndarray = field(default=None, repr=False)
    lam_: np.ndarray = field(default=None, repr=False)
    lim_: dict = field(default_factory=dict)
    lim_theory_: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, X_list: list[np.ndarray]) -> "PCADetector":
        """X_list: list of normal-operation runs (rows = samples)."""
        Xall = np.vstack(X_list)
        sd = Xall.std(axis=0, ddof=1)
        self.keep_ = sd > 1e-8 * np.maximum(1.0, np.abs(Xall.mean(axis=0)))
        Z = np.vstack([lag_matrix(X[:, self.keep_], self.lags) for X in X_list])
        self.mu_ = Z.mean(axis=0)
        self.sd_ = Z.std(axis=0, ddof=1)
        Zs = (Z - self.mu_) / self.sd_
        lam, V = np.linalg.eigh(np.cov(Zs, rowvar=False))
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        a = self.n_pc if self.n_pc else parallel_analysis(Zs)
        self.n_pc = a
        self.P_, self.lam_ = V[:, :a], lam[:a]
        self._all_lam = np.clip(lam, 0, None)

        # theoretical limits (for reference only)
        n, m = Zs.shape
        t2 = a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(self.alpha, a, n - a)
        th = [np.sum(self._all_lam[a:] ** i) for i in (1, 2, 3)]
        h0 = 1 - 2 * th[0] * th[2] / (3 * th[1] ** 2)
        ca = stats.norm.ppf(self.alpha)
        q = th[0] * (ca * np.sqrt(2 * th[1] * h0 ** 2) / th[0] + 1
                     + th[1] * h0 * (h0 - 1) / th[0] ** 2) ** (1 / h0)
        self.lim_theory_ = {"T2": float(t2), "Q": float(q)}
        return self

    # ------------------------------------------------------------ statistics
    def statistics(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """T2 and Q for every sample of X (first `lags` samples padded with
        the first valid value so that output length == len(X))."""
        Z = lag_matrix(X[:, self.keep_], self.lags)
        Zs = (Z - self.mu_) / self.sd_
        T = Zs @ self.P_
        t2 = np.sum(T ** 2 / self.lam_, axis=1)
        E = Zs - T @ self.P_.T
        q = np.sum(E ** 2, axis=1)
        out = {}
        for k, v in (("T2", t2), ("Q", q)):
            v = moving_average(v, self.window)
            out[k] = np.concatenate([np.full(self.lags, v[0]), v])
        return out

    # ------------------------------------------------------------ thresholds
    def calibrate(self, X_val: np.ndarray, target_far: float = 0.01) -> "PCADetector":
        """Empirical limits on independent normal data. Each statistic gets
        the same quantile, chosen so that the combined (T2 OR Q) per-sample
        alarm rate on the validation run equals `target_far`."""
        s = self.statistics(X_val)
        lo, hi = 1 - target_far, 1.0
        for _ in range(40):                      # bisection on the quantile
            qn = 0.5 * (lo + hi)
            lim = {k: np.quantile(v, qn) for k, v in s.items()}
            far = np.mean((s["T2"] > lim["T2"]) | (s["Q"] > lim["Q"]))
            lo, hi = (qn, hi) if far > target_far else (lo, qn)
        self.lim_ = {k: float(np.quantile(v, hi)) for k, v in s.items()}
        return self

    def alarms(self, X: np.ndarray) -> dict[str, np.ndarray]:
        s = self.statistics(X)
        a = {k: s[k] > self.lim_[k] for k in ("T2", "Q")}
        a["any"] = a["T2"] | a["Q"]
        return a, s
