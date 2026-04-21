"""Shared helpers: paths, UTF-8 stdout fix, small metrics used across scripts."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def setup_stdout() -> None:
    """Force UTF-8 stdout on Windows so we can print Unicode safely."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
REPORT = ROOT / "report"

for _p in (DATA, OUT, FIG, TAB, REPORT):
    _p.mkdir(parents=True, exist_ok=True)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov: max gap between cumulative distributions of scores for 1s vs 0s."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = np.sort(y_score[y_true == 1])
    neg = np.sort(y_score[y_true == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thresholds = np.unique(np.concatenate([pos, neg]))
    cdf_pos = np.searchsorted(pos, thresholds, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg, thresholds, side="right") / len(neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def hosmer_lemeshow(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Hosmer-Lemeshow goodness-of-fit test for calibration."""
    from scipy import stats

    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p")
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    grp = df.groupby("bin").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    # Pearson chi-square on observed vs expected successes/failures
    obs_s, exp_s, n = grp["obs"].values, grp["exp"].values, grp["n"].values
    exp_f = n - exp_s
    obs_f = n - obs_s
    chi2 = np.sum((obs_s - exp_s) ** 2 / np.maximum(exp_s, 1e-9)) + np.sum(
        (obs_f - exp_f) ** 2 / np.maximum(exp_f, 1e-9)
    )
    dof = max(n_bins - 2, 1)
    pval = 1 - stats.chi2.cdf(chi2, df=dof)
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(pval), "bins": grp}


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index for two score distributions."""
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return float("nan")
    e, _ = np.histogram(expected, bins=edges)
    a, _ = np.histogram(actual, bins=edges)
    e_p = np.maximum(e / e.sum(), 1e-6)
    a_p = np.maximum(a / a.sum(), 1e-6)
    return float(np.sum((a_p - e_p) * np.log(a_p / e_p)))


def fmt_pct(x: float, digits: int = 2) -> str:
    return f"{100*x:.{digits}f}%"
