"""
04 — EAD model: bucketed CCF by loan_type × utilisation, estimated on the defaulted
subsample. EAD_i = drawn_i + CCF_i * (limit_i - drawn_i).

Term Loans: no undrawn conversion, so EAD ≈ drawn (we still fit a CCF bucket, typically ~0).

Produces:
  outputs/figures/ead_ccf_grid.png
  outputs/tables/ccf_table.csv
  outputs/tables/ead_metrics.csv
  data/portfolio_with_all_params.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, FIG, TAB, setup_stdout

setup_stdout()

UTIL_BUCKETS = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)]
UTIL_LABELS = ["0-25%", "25-50%", "50-75%", "75-100%"]


def assign_util_bucket(u: np.ndarray) -> np.ndarray:
    out = np.empty(len(u), dtype=object)
    for (lo, hi), lab in zip(UTIL_BUCKETS, UTIL_LABELS):
        mask = (u >= lo) & (u < hi)
        out[mask] = lab
    return out


def main():
    df = pd.read_parquet(DATA / "portfolio_with_pd_lgd.parquet")
    df["util_bucket"] = assign_util_bucket(df["utilization"].values)

    defaulted = df[df["default_flag"] == 1].copy()
    # Observed CCF from defaulted facilities
    undrawn = np.maximum(defaulted["facility_limit"] - defaulted["drawn_amount"], 0.0)
    # guard against zero undrawn (fully drawn revolvers and term loans at 95% utilisation)
    with np.errstate(divide="ignore", invalid="ignore"):
        ccf_obs = np.where(undrawn > 1e-6,
                           (defaulted["ead_observed"] - defaulted["drawn_amount"]) / undrawn,
                           0.0)
    defaulted["ccf_obs"] = np.clip(ccf_obs, 0.0, 1.0)

    # ---- fit bucketed CCF (mean on defaulted) ------------------------------
    ccf_table = defaulted.groupby(["loan_type", "util_bucket"], observed=True).agg(
        ccf_mean=("ccf_obs", "mean"), n=("ccf_obs", "size")
    ).reset_index()
    # Fallback to loan-type mean for sparse cells (<5 obs)
    loan_type_mean = defaulted.groupby("loan_type")["ccf_obs"].mean().to_dict()
    ccf_table["ccf_mean"] = np.where(ccf_table["n"] < 5,
                                     ccf_table["loan_type"].map(loan_type_mean),
                                     ccf_table["ccf_mean"])
    print("Fitted CCF table (defaulted subsample):")
    print(ccf_table.to_string(index=False))

    # ---- apply to full portfolio ------------------------------------------
    lookup = ccf_table.set_index(["loan_type", "util_bucket"])["ccf_mean"].to_dict()
    # default to loan-type average when cell is missing (should not happen, safety net)
    def _lookup_ccf(row):
        key = (row["loan_type"], row["util_bucket"])
        if key in lookup:
            return lookup[key]
        return loan_type_mean.get(row["loan_type"], 0.0)

    df["ccf"] = df.apply(_lookup_ccf, axis=1)
    df["ead"] = df["drawn_amount"] + df["ccf"] * np.maximum(
        df["facility_limit"] - df["drawn_amount"], 0.0
    )

    # ---- backtest on defaulted subsample ----------------------------------
    def_pred = df.loc[df["default_flag"] == 1, "ead"].values
    def_obs = defaulted["ead_observed"].values
    mae = float(np.mean(np.abs(def_pred - def_obs)))
    rmse = float(np.sqrt(np.mean((def_pred - def_obs) ** 2)))
    pct_err = float(np.mean(np.abs(def_pred - def_obs) / np.maximum(def_obs, 1e-6))) * 100
    print(f"\nEAD backtest on {len(def_obs):,} defaulted facilities:")
    print(f"  MAE: ${mae:.3f}M   RMSE: ${rmse:.3f}M   MAPE: {pct_err:.2f}%")

    # ---- figure: CCF grid --------------------------------------------------
    pivot = ccf_table.pivot(index="loan_type", columns="util_bucket", values="ccf_mean").reindex(
        index=["Term Loan", "Revolver", "Committed Line"], columns=UTIL_LABELS
    )
    plt.figure(figsize=(7, 3.5))
    im = plt.imshow(pivot.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    plt.xticks(range(len(UTIL_LABELS)), UTIL_LABELS)
    plt.yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                plt.text(j, i, f"{v:.2f}", ha="center", va="center",
                         color="black" if v < 0.6 else "white", fontsize=10)
    plt.xlabel("Utilisation bucket")
    plt.ylabel("Loan type")
    plt.title("Fitted CCF by loan type × utilisation")
    plt.colorbar(im, label="CCF")
    plt.tight_layout()
    plt.savefig(FIG / "ead_ccf_grid.png", dpi=130)
    plt.close()

    # ---- persist -----------------------------------------------------------
    ccf_table.to_csv(TAB / "ccf_table.csv", index=False)
    pd.DataFrame([
        {"metric": "n_defaulted",  "value": int(len(def_obs))},
        {"metric": "EAD_MAE_$M",   "value": mae},
        {"metric": "EAD_RMSE_$M",  "value": rmse},
        {"metric": "EAD_MAPE_%",   "value": pct_err},
        {"metric": "mean_ccf_revolver",
         "value": float(df.loc[df["loan_type"] == "Revolver", "ccf"].mean())},
        {"metric": "mean_ccf_committed",
         "value": float(df.loc[df["loan_type"] == "Committed Line", "ccf"].mean())},
    ]).to_csv(TAB / "ead_metrics.csv", index=False)

    df.to_parquet(DATA / "portfolio_with_all_params.parquet", index=False)
    print(f"\nWrote portfolio_with_all_params.parquet  "
          f"(mean EAD: ${df['ead'].mean():.3f}M, total EAD: ${df['ead'].sum()/1000:.2f} Bn)")


if __name__ == "__main__":
    main()
