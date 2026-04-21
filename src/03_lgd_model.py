"""
03 — LGD model: fractional logit on the defaulted subsample (main model) with a
segmented-mean challenger (collateral × seniority).

Produces:
  outputs/figures/lgd_predicted_vs_observed.png
  outputs/tables/lgd_segment_means.csv
  outputs/tables/lgd_metrics.csv
  data/portfolio_with_pd_lgd.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, FIG, TAB, setup_stdout

setup_stdout()

CAT_FEATURES = ["collateral_type", "seniority", "sector"]


def build_design(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["utilization"] = df["utilization"].astype(float)
    out["log_facility_limit"] = np.log(np.clip(df["facility_limit"], 0.5, None))
    for c in CAT_FEATURES:
        out[c] = df[c].astype("category")
    return out


def fit_fractional_logit(X: pd.DataFrame, y: np.ndarray):
    """Fractional logit via GLM Binomial with logit link — handles continuous y in [0,1]."""
    # Slightly shrink 0/1 to avoid perfect fit issues
    y_safe = np.clip(y, 1e-4, 1 - 1e-4)
    X_ = pd.get_dummies(X, columns=CAT_FEATURES, drop_first=True).astype(float)
    X_ = sm.add_constant(X_, has_constant="add")
    model = sm.GLM(y_safe, X_, family=sm.families.Binomial()).fit()
    return model, X_


def segment_challenger(df: pd.DataFrame, target_col: str = "lgd") -> pd.DataFrame:
    """Collateral × seniority segmented mean; fall back to collateral mean for sparse cells."""
    seg = df.groupby(["collateral_type", "seniority"])[target_col].agg(["mean", "size"]).reset_index()
    seg.columns = ["collateral_type", "seniority", "lgd_seg", "n"]
    return seg


def main():
    df = pd.read_parquet(DATA / "portfolio_with_pd.parquet")
    defaulted = df[df["default_flag"] == 1].copy()
    defaulted["lgd"] = (1.0 - defaulted["recovery_rate"]).astype(float)

    print(f"Defaulted obligors: {len(defaulted):,}")
    print(f"Mean observed LGD: {defaulted['lgd'].mean():.3f}")

    X_raw = build_design(defaulted)
    y = defaulted["lgd"].values

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X_raw, y, np.arange(len(defaulted)), test_size=0.30,
        random_state=20260421,
    )

    model, X_tr_full = fit_fractional_logit(X_tr, y_tr)
    print("\nFractional logit coefficients:")
    print(model.summary().tables[1])

    # Build aligned design for test and full sets
    def _design(X_raw_block):
        X_ = pd.get_dummies(X_raw_block, columns=CAT_FEATURES, drop_first=True).astype(float)
        X_ = sm.add_constant(X_, has_constant="add")
        # align columns to training design
        for col in X_tr_full.columns:
            if col not in X_.columns:
                X_[col] = 0.0
        return X_[X_tr_full.columns]

    p_te = model.predict(_design(X_te))
    p_defaulted = model.predict(_design(X_raw))

    mae = float(np.mean(np.abs(y_te - p_te)))
    rmse = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
    bias = float(np.mean(p_te - y_te))
    print(f"\nLGD test   MAE={mae:.4f}  RMSE={rmse:.4f}  bias={bias:+.4f}")

    # Segmented challenger (fit on train, eval on test)
    seg_tr = defaulted.iloc[idx_tr].copy()
    seg_tr["lgd"] = y_tr
    seg_table = segment_challenger(seg_tr)
    coll_fallback = seg_tr.groupby("collateral_type")["lgd"].mean().to_dict()
    overall = float(seg_tr["lgd"].mean())

    def seg_predict(block: pd.DataFrame) -> np.ndarray:
        merged = block.merge(seg_table[["collateral_type", "seniority", "lgd_seg"]],
                             on=["collateral_type", "seniority"], how="left")
        fill = block["collateral_type"].map(coll_fallback).fillna(overall)
        return merged["lgd_seg"].fillna(fill).values

    p_te_seg = seg_predict(defaulted.iloc[idx_te])
    mae_seg = float(np.mean(np.abs(y_te - p_te_seg)))
    rmse_seg = float(np.sqrt(np.mean((y_te - p_te_seg) ** 2)))
    print(f"LGD (seg challenger) MAE={mae_seg:.4f}  RMSE={rmse_seg:.4f}")

    # ---- figures ----------------------------------------------------------
    cal = pd.DataFrame({"y": y_te, "p": p_te, "collateral_type": defaulted.iloc[idx_te]["collateral_type"].values})
    grp = cal.groupby("collateral_type").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index()
    plt.figure(figsize=(6, 5))
    plt.scatter(grp["pred"], grp["obs"], s=np.sqrt(grp["n"]) * 15, alpha=0.75)
    for _, r in grp.iterrows():
        plt.annotate(r["collateral_type"], (r["pred"], r["obs"]), fontsize=8, xytext=(3, 3),
                     textcoords="offset points")
    lim = max(grp["pred"].max(), grp["obs"].max()) * 1.15
    plt.plot([0, lim], [0, lim], "k--", alpha=0.5)
    plt.xlabel("Mean predicted LGD")
    plt.ylabel("Mean observed LGD")
    plt.title("LGD calibration by collateral (test set)")
    plt.tight_layout()
    plt.savefig(FIG / "lgd_predicted_vs_observed.png", dpi=130)
    plt.close()

    # Persist segmented-mean table for interpretability
    seg_table.to_csv(TAB / "lgd_segment_means.csv", index=False)

    pd.DataFrame([
        {"metric": "n_defaulted",       "value": int(len(defaulted))},
        {"metric": "mean_observed_LGD", "value": float(defaulted["lgd"].mean())},
        {"metric": "fraclogit_MAE",     "value": mae},
        {"metric": "fraclogit_RMSE",    "value": rmse},
        {"metric": "fraclogit_bias",    "value": bias},
        {"metric": "segmented_MAE",     "value": mae_seg},
        {"metric": "segmented_RMSE",    "value": rmse_seg},
    ]).to_csv(TAB / "lgd_metrics.csv", index=False)

    # ---- score ALL obligors (including non-defaulted) with the LGD model ---
    X_full = _design(build_design(df))
    lgd_full = model.predict(X_full)
    df_out = df.copy()
    df_out["lgd"] = lgd_full.values
    df_out.to_parquet(DATA / "portfolio_with_pd_lgd.parquet", index=False)
    print(f"\nWrote portfolio_with_pd_lgd.parquet (mean predicted LGD: {df_out['lgd'].mean():.3f})")


if __name__ == "__main__":
    main()
