"""
05 — Expected Loss aggregation.

EL_i = PD_i * LGD_i * EAD_i, summed to portfolio and broken down by sector / region /
collateral / PD rating bucket. Writes tables and charts used in the slide deck.

Produces:
  outputs/figures/el_by_sector.png
  outputs/figures/el_by_rating.png
  outputs/tables/el_summary.csv
  outputs/tables/el_by_sector.csv
  outputs/tables/el_by_rating.csv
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

# 10-grade masterscale anchored on typical wholesale PD ranges.
RATING_EDGES = [0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.015, 0.03, 0.06, 0.12, 1.01]
RATING_LABELS = [f"R{i:02d}" for i in range(1, 11)]


def main():
    df = pd.read_parquet(DATA / "portfolio_with_all_params.parquet")
    df["el"] = df["pd"] * df["lgd"] * df["ead"]
    df["rating"] = pd.cut(df["pd"], bins=RATING_EDGES, labels=RATING_LABELS, include_lowest=True)

    total_ead = df["ead"].sum()
    total_el = df["el"].sum()
    el_bps = total_el / total_ead * 10_000

    print(f"Portfolio EAD : ${total_ead/1000:,.2f} Bn")
    print(f"Portfolio EL  : ${total_el/1000:,.2f} Bn  ({el_bps:.1f} bps of EAD)")

    # By sector
    by_sec = df.groupby("sector").agg(ead=("ead", "sum"), el=("el", "sum")).reset_index()
    by_sec["el_bps"] = by_sec["el"] / by_sec["ead"] * 10_000
    by_sec = by_sec.sort_values("el_bps", ascending=False)
    by_sec.to_csv(TAB / "el_by_sector.csv", index=False)
    print("\nEL by sector (bps of EAD):")
    print(by_sec[["sector", "ead", "el", "el_bps"]].round(2).to_string(index=False))

    # By rating
    by_rat = df.groupby("rating", observed=True).agg(
        n=("obligor_id", "size"), ead=("ead", "sum"), el=("el", "sum"), mean_pd=("pd", "mean")
    ).reset_index()
    by_rat["el_bps"] = by_rat["el"] / by_rat["ead"] * 10_000
    by_rat.to_csv(TAB / "el_by_rating.csv", index=False)
    print("\nEL by PD rating:")
    print(by_rat.round(4).to_string(index=False))

    # ---- figures ----------------------------------------------------------
    plt.figure(figsize=(7, 4))
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(by_sec)))
    plt.bar(by_sec["sector"], by_sec["el_bps"], color=colors)
    plt.ylabel("Expected Loss (bps of EAD)")
    plt.xticks(rotation=30, ha="right")
    plt.title("Expected Loss by sector")
    plt.tight_layout()
    plt.savefig(FIG / "el_by_sector.png", dpi=130)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(by_rat["rating"].astype(str), by_rat["el_bps"],
            color=plt.cm.viridis(np.linspace(0.1, 0.9, len(by_rat))))
    plt.ylabel("EL (bps of EAD)")
    plt.xlabel("PD rating (R01 = best)")
    plt.title("Expected Loss by PD rating bucket")
    plt.tight_layout()
    plt.savefig(FIG / "el_by_rating.png", dpi=130)
    plt.close()

    # ---- summary ----------------------------------------------------------
    summary = pd.DataFrame([
        {"metric": "n_obligors",       "value": int(len(df))},
        {"metric": "portfolio_EAD_$M", "value": float(total_ead)},
        {"metric": "portfolio_EL_$M",  "value": float(total_el)},
        {"metric": "EL_bps",           "value": float(el_bps)},
        {"metric": "weighted_PD",      "value": float((df["pd"] * df["ead"]).sum() / total_ead)},
        {"metric": "weighted_LGD",     "value": float((df["lgd"] * df["ead"]).sum() / total_ead)},
    ])
    summary.to_csv(TAB / "el_summary.csv", index=False)

    df.to_parquet(DATA / "portfolio_with_all_params.parquet", index=False)  # now includes EL + rating
    print("\nWrote el_summary.csv, el_by_sector.csv, el_by_rating.csv")


if __name__ == "__main__":
    main()
