"""
06 — Single-factor Vasicek Monte Carlo portfolio stress test.

Model
-----
Each obligor has a standardised latent asset return
    A_i = sqrt(rho) * M + sqrt(1-rho) * eps_i,   M, eps_i ~ N(0,1) iid.
Obligor i defaults when A_i < Phi^-1(PD_i).

Conditional PD given macro state M=m:
    PD_i(m) = Phi( (Phi^-1(PD_i) - sqrt(rho)*m) / sqrt(1-rho) ).

Monte Carlo
-----------
For each of N paths, draw M, then draw Bernoulli defaults for every obligor at PD_i(M).
Portfolio loss = sum_i default_i * LGD_i * EAD_i.

Outputs
-------
  outputs/figures/vasicek_loss_distribution.png
  outputs/figures/vasicek_stress_curve.png
  outputs/tables/vasicek_results.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, FIG, TAB, setup_stdout

setup_stdout()

RHO = 0.12                 # Basel-corporate-range asset correlation
N_PATHS = 50_000
STRESS_Q = [0.50, 0.25, 0.10, 0.05, 0.01]       # 1-in-2, 1-in-4, 1-in-10, 1-in-20, 1-in-100
STRESS_LABEL = {0.50: "Median", 0.25: "1-in-4",
                0.10: "1-in-10", 0.05: "1-in-20", 0.01: "1-in-100"}
SEED = 20260421


def conditional_pd(pd_unc: np.ndarray, m: float | np.ndarray, rho: float = RHO) -> np.ndarray:
    """Vasicek conditional PD given macro realisation m."""
    k = norm.ppf(np.clip(pd_unc, 1e-8, 1 - 1e-8))
    if np.isscalar(m):
        num = k - np.sqrt(rho) * m
    else:
        num = k[None, :] - np.sqrt(rho) * np.asarray(m)[:, None]
    return norm.cdf(num / np.sqrt(1 - rho))


def simulate(pd_unc: np.ndarray, lgd: np.ndarray, ead: np.ndarray,
             n_paths: int = N_PATHS, rho: float = RHO, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    M = rng.standard_normal(n_paths)

    n = len(pd_unc)
    loss = np.zeros(n_paths)
    loss_given_default_vec = lgd * ead

    # Stream in chunks to cap memory: n_paths * n = 50k * 10k = 500M cells.
    chunk = max(1, int(5_000_000 / n))
    k = norm.ppf(np.clip(pd_unc, 1e-8, 1 - 1e-8))
    sqrt_rho = np.sqrt(rho)
    sqrt_1mrho = np.sqrt(1 - rho)

    t0 = time.time()
    for start in range(0, n_paths, chunk):
        stop = min(start + chunk, n_paths)
        m_block = M[start:stop]
        # conditional default thresholds: shape (block, n)
        cond_pd = norm.cdf((k[None, :] - sqrt_rho * m_block[:, None]) / sqrt_1mrho)
        u = rng.random(cond_pd.shape)
        def_mat = (u < cond_pd)
        loss[start:stop] = (def_mat * loss_given_default_vec[None, :]).sum(axis=1)
    dt = time.time() - t0

    return {"M": M, "loss": loss, "time_sec": dt}


def main():
    df = pd.read_parquet(DATA / "portfolio_with_all_params.parquet")
    pd_unc = df["pd"].values.astype(float)
    lgd = df["lgd"].values.astype(float)
    ead = df["ead"].values.astype(float)
    total_ead = ead.sum()

    # ---- closed-form EL sanity check --------------------------------------
    base_el = float((pd_unc * lgd * ead).sum())
    print(f"Closed-form portfolio EL: ${base_el/1000:,.3f} Bn  ({base_el/total_ead*1e4:.2f} bps)")

    # ---- stress curve via closed-form conditional PD ----------------------
    m_grid = np.linspace(-3.5, 2.5, 61)
    stress_el = np.array([
        (conditional_pd(pd_unc, m) * lgd * ead).sum() for m in m_grid
    ])
    stress_curve = pd.DataFrame({"M": m_grid, "stressed_EL_$M": stress_el})
    # Named stress points: M = Phi^-1(q), i.e. the q-th percentile of M
    stress_points = []
    for q in STRESS_Q:
        m_q = norm.ppf(q)
        el_q = float((conditional_pd(pd_unc, m_q) * lgd * ead).sum())
        stress_points.append({
            "scenario": STRESS_LABEL[q], "quantile": q, "M": m_q,
            "stressed_EL_$M": el_q, "stressed_EL_bps": el_q / total_ead * 1e4,
            "multiple_of_base": el_q / base_el,
        })
    stress_df = pd.DataFrame(stress_points)
    print("\nStressed EL (closed-form, Vasicek conditional PD):")
    print(stress_df.round(3).to_string(index=False))

    # ---- Monte Carlo loss distribution ------------------------------------
    print(f"\nRunning Monte Carlo: {N_PATHS:,} paths x {len(df):,} obligors ...")
    sim = simulate(pd_unc, lgd, ead)
    loss = sim["loss"]
    print(f"MC wall time: {sim['time_sec']:.1f}s")

    mc_mean = float(loss.mean())
    mc_std = float(loss.std())
    q99 = float(np.quantile(loss, 0.99))
    q999 = float(np.quantile(loss, 0.999))
    es99 = float(loss[loss >= q99].mean())
    es999 = float(loss[loss >= q999].mean())
    ul_999 = q999 - mc_mean    # Basel-style "unexpected loss" at 99.9%

    print(f"\nMC mean loss : ${mc_mean/1000:,.3f} Bn   (vs closed-form EL ${base_el/1000:,.3f} Bn)")
    print(f"99.0% VaR   : ${q99/1000:,.3f} Bn   ES99: ${es99/1000:,.3f} Bn")
    print(f"99.9% VaR   : ${q999/1000:,.3f} Bn   ES99.9: ${es999/1000:,.3f} Bn")
    print(f"UL (99.9%)  : ${ul_999/1000:,.3f} Bn   ({ul_999/total_ead*1e4:.1f} bps of EAD)")

    # ---- figures ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(loss / 1000, bins=80, color="steelblue", alpha=0.75, edgecolor="white")
    for q, lab, color in [(q99, "99% VaR", "orange"), (q999, "99.9% VaR", "firebrick")]:
        ax.axvline(q / 1000, color=color, lw=2, label=f"{lab}: ${q/1000:,.2f} Bn")
    ax.axvline(mc_mean / 1000, color="green", lw=2, ls="--",
               label=f"Mean (EL): ${mc_mean/1000:,.2f} Bn")
    ax.set_xlabel("Portfolio loss ($Bn, 1-year)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Vasicek portfolio loss distribution ({N_PATHS:,} paths, ρ={RHO})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "vasicek_loss_distribution.png", dpi=130)
    plt.close()

    # Stress curve with named scenarios
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(m_grid, stress_el / 1000, lw=2, color="steelblue")
    ax.axhline(base_el / 1000, ls="--", color="grey", label=f"Base EL: ${base_el/1000:,.2f} Bn")
    for _, row in stress_df.iterrows():
        ax.axvline(row["M"], color="firebrick", alpha=0.4, lw=1)
        ax.text(row["M"], row["stressed_EL_$M"] / 1000 * 1.02,
                f"{row['scenario']}\n{row['stressed_EL_$M']/1000:.1f}B",
                fontsize=8, ha="center")
    ax.set_xlabel("Macro factor M (std normal; lower = worse)")
    ax.set_ylabel("Stressed portfolio EL ($Bn)")
    ax.set_title("Vasicek stress curve — conditional EL vs macro factor")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG / "vasicek_stress_curve.png", dpi=130)
    plt.close()

    # ---- persist ----------------------------------------------------------
    results = pd.DataFrame([
        {"metric": "rho", "value": RHO},
        {"metric": "n_paths", "value": N_PATHS},
        {"metric": "closed_form_EL_$M", "value": base_el},
        {"metric": "MC_mean_loss_$M", "value": mc_mean},
        {"metric": "MC_std_loss_$M", "value": mc_std},
        {"metric": "VaR_99_$M", "value": q99},
        {"metric": "ES_99_$M", "value": es99},
        {"metric": "VaR_999_$M", "value": q999},
        {"metric": "ES_999_$M", "value": es999},
        {"metric": "UL_999_$M", "value": ul_999},
        {"metric": "total_EAD_$M", "value": float(total_ead)},
        {"metric": "VaR999_bps_of_EAD", "value": q999 / total_ead * 1e4},
    ])
    results.to_csv(TAB / "vasicek_results.csv", index=False)
    stress_df.to_csv(TAB / "vasicek_stress_scenarios.csv", index=False)
    stress_curve.to_csv(TAB / "vasicek_stress_curve.csv", index=False)

    print("\nWrote vasicek_results.csv, vasicek_stress_scenarios.csv, vasicek_stress_curve.csv")


if __name__ == "__main__":
    main()
