"""
02 — PD model: logistic regression on financial ratios and categorical risk factors.

Produces:
  outputs/figures/pd_roc.png
  outputs/figures/pd_calibration.png
  outputs/tables/pd_coefficients.csv
  outputs/tables/pd_decile_table.csv
  outputs/tables/pd_metrics.csv
  data/portfolio_with_pd.parquet   (input to LGD/EAD/EL steps)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, FIG, TAB, hosmer_lemeshow, ks_statistic, setup_stdout

setup_stdout()

NUMERIC_FEATURES = ["log_leverage", "ebitda_margin", "log_coverage", "log_revenue"]
CAT_FEATURES = ["sector", "region", "firm_size"]


def build_design(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw columns into modelling features."""
    out = pd.DataFrame(index=df.index)
    out["log_leverage"] = np.log(np.clip(df["leverage"], 0.1, None))
    out["ebitda_margin"] = df["ebitda_margin"].astype(float)
    out["log_coverage"] = np.log(np.clip(df["interest_coverage"], 0.1, None))
    out["log_revenue"] = np.log(np.clip(df["revenue_mm"], 1.0, None))
    for c in CAT_FEATURES:
        out[c] = df[c].astype("category")
    return out


def main():
    df = pd.read_csv(DATA / "synthetic_portfolio.csv")
    y = df["default_flag"].astype(int).values
    X_raw = build_design(df)

    # One-hot encode categoricals; drop_first for identifiability
    X = pd.get_dummies(X_raw, columns=CAT_FEATURES, drop_first=True).astype(float)
    X = sm.add_constant(X, has_constant="add")

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(df)), test_size=0.30, random_state=20260421, stratify=y,
    )

    model = sm.Logit(y_tr, X_tr).fit(disp=False, maxiter=100)
    print(model.summary())

    p_tr = model.predict(X_tr)
    p_te = model.predict(X_te)
    p_full = model.predict(X)

    auc_tr = roc_auc_score(y_tr, p_tr)
    auc_te = roc_auc_score(y_te, p_te)
    ks_tr = ks_statistic(y_tr, p_tr)
    ks_te = ks_statistic(y_te, p_te)
    hl_te = hosmer_lemeshow(y_te, p_te, n_bins=10)

    print(f"\nAUC train: {auc_tr:.4f}   AUC test: {auc_te:.4f}")
    print(f"KS  train: {ks_tr:.4f}   KS  test: {ks_te:.4f}")
    print(f"HL test:    chi2={hl_te['chi2']:.2f}  dof={hl_te['dof']}  p={hl_te['p_value']:.3f}")

    # ---- ROC plot ----------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_te, p_te)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"PD logit (AUC={auc_te:.3f})", lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("PD model — ROC (test set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "pd_roc.png", dpi=130)
    plt.close()

    # ---- calibration plot (decile) ----------------------------------------
    cal = pd.DataFrame({"y": y_te, "p": p_te})
    cal["decile"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False)
    agg = cal.groupby("decile").agg(mean_pred=("p", "mean"),
                                    obs_rate=("y", "mean"),
                                    n=("y", "size")).reset_index()
    plt.figure(figsize=(6, 5))
    plt.plot(agg["mean_pred"], agg["obs_rate"], "o-", label="PD deciles")
    lim = max(agg["mean_pred"].max(), agg["obs_rate"].max()) * 1.1
    plt.plot([0, lim], [0, lim], "k--", alpha=0.5, label="45°")
    plt.xlabel("Mean predicted PD (decile)")
    plt.ylabel("Observed default rate")
    plt.title("PD calibration — test deciles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "pd_calibration.png", dpi=130)
    plt.close()

    # ---- persist outputs ---------------------------------------------------
    coef = pd.DataFrame({
        "variable": model.params.index,
        "coef": model.params.values,
        "std_err": model.bse.values,
        "z": model.tvalues.values,
        "p_value": model.pvalues.values,
    })
    coef.to_csv(TAB / "pd_coefficients.csv", index=False)

    agg.to_csv(TAB / "pd_decile_table.csv", index=False)

    metrics = pd.DataFrame([
        {"metric": "AUC_train", "value": auc_tr},
        {"metric": "AUC_test",  "value": auc_te},
        {"metric": "KS_train",  "value": ks_tr},
        {"metric": "KS_test",   "value": ks_te},
        {"metric": "HL_chi2",   "value": hl_te["chi2"]},
        {"metric": "HL_pvalue", "value": hl_te["p_value"]},
        {"metric": "n_train",   "value": int(len(y_tr))},
        {"metric": "n_test",    "value": int(len(y_te))},
    ])
    metrics.to_csv(TAB / "pd_metrics.csv", index=False)

    # Attach predicted PDs to full portfolio (unconditional / base-case PD).
    df_out = df.copy()
    df_out["pd"] = p_full.values
    df_out["pd_is_test"] = False
    df_out.loc[idx_te, "pd_is_test"] = True
    df_out.to_parquet(DATA / "portfolio_with_pd.parquet", index=False)
    print(f"\nWrote portfolio_with_pd.parquet with predicted PDs "
          f"(mean PD: {df_out['pd'].mean():.4f})")


if __name__ == "__main__":
    main()
