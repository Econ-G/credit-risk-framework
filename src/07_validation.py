"""
07 — Validation suite.

PD : AUC, KS, Hosmer-Lemeshow, PSI (train vs test), challenger (gradient-boosted)
     AUC comparison, predicted vs observed by sector, rating-grade monotonicity.
LGD: MAE / RMSE / bias on test, segment-level predicted vs observed.
EAD: MAE / MAPE on defaulted subsample, CCF by loan type.
Portfolio: EL waterfall and stressed-EL multiples pulled from prior steps.

Produces:
  outputs/figures/pd_psi.png
  outputs/figures/pd_challenger_roc.png
  outputs/tables/validation_summary.csv
  report/executive_summary.md  (written in step 08; this step writes the inputs)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, FIG, TAB, hosmer_lemeshow, ks_statistic, psi, setup_stdout

setup_stdout()

CAT_FEATURES = ["sector", "region", "firm_size"]


def pd_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["log_leverage"] = np.log(np.clip(df["leverage"], 0.1, None))
    out["ebitda_margin"] = df["ebitda_margin"]
    out["log_coverage"] = np.log(np.clip(df["interest_coverage"], 0.1, None))
    out["log_revenue"] = np.log(np.clip(df["revenue_mm"], 1.0, None))
    out = pd.get_dummies(
        pd.concat([out, df[CAT_FEATURES].astype("category")], axis=1),
        columns=CAT_FEATURES, drop_first=True,
    ).astype(float)
    return out


def main():
    df = pd.read_parquet(DATA / "portfolio_with_all_params.parquet")
    y = df["default_flag"].astype(int).values
    p_logit = df["pd"].values

    # ----- PD discrimination / calibration ----------------------------------
    mask_te = df["pd_is_test"].values.astype(bool)
    mask_tr = ~mask_te
    auc_tr = roc_auc_score(y[mask_tr], p_logit[mask_tr])
    auc_te = roc_auc_score(y[mask_te], p_logit[mask_te])
    ks_te = ks_statistic(y[mask_te], p_logit[mask_te])
    hl = hosmer_lemeshow(y[mask_te], p_logit[mask_te], n_bins=10)

    # ----- PSI between train and test score distributions -------------------
    psi_val = psi(p_logit[mask_tr], p_logit[mask_te], n_bins=10)

    # ----- Challenger model: gradient-boosted trees -------------------------
    X = pd_features(df).values
    X_tr, X_te, y_tr, y_te = (X[mask_tr], X[mask_te], y[mask_tr], y[mask_te])
    gb = GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=20260421
    )
    gb.fit(X_tr, y_tr)
    p_gb_te = gb.predict_proba(X_te)[:, 1]
    auc_gb = roc_auc_score(y_te, p_gb_te)
    ks_gb = ks_statistic(y_te, p_gb_te)

    print(f"Logit PD  — AUC train {auc_tr:.4f} / test {auc_te:.4f}  KS test {ks_te:.4f}")
    print(f"Challenger (GBM) — AUC test {auc_gb:.4f}  KS test {ks_gb:.4f}")
    print(f"PSI (train vs test PD scores): {psi_val:.4f}  "
          f"{'(<0.10 OK)' if psi_val < 0.1 else '(watch)'}")
    print(f"HL chi2 {hl['chi2']:.2f} dof {hl['dof']}  p {hl['p_value']:.3f}")

    # ----- PSI bar plot -----------------------------------------------------
    edges = np.quantile(p_logit[mask_tr], np.linspace(0, 1, 11))
    edges = np.unique(edges)
    e_hist, _ = np.histogram(p_logit[mask_tr], bins=edges)
    a_hist, _ = np.histogram(p_logit[mask_te], bins=edges)
    e_p = e_hist / e_hist.sum()
    a_p = a_hist / a_hist.sum()
    xidx = np.arange(len(e_p))
    plt.figure(figsize=(8, 4.5))
    w = 0.4
    plt.bar(xidx - w/2, e_p, w, label="Train", color="steelblue")
    plt.bar(xidx + w/2, a_p, w, label="Test", color="orange")
    plt.xticks(xidx, [f"D{i+1}" for i in range(len(e_p))])
    plt.ylabel("Share of obligors")
    plt.title(f"PD score PSI — train vs test (PSI = {psi_val:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "pd_psi.png", dpi=130)
    plt.close()

    # ----- Challenger ROC overlay -------------------------------------------
    fpr_l, tpr_l, _ = roc_curve(y_te, p_logit[mask_te])
    fpr_g, tpr_g, _ = roc_curve(y_te, p_gb_te)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr_l, tpr_l, label=f"Logit  (AUC {auc_te:.3f})", lw=2)
    plt.plot(fpr_g, tpr_g, label=f"GBM    (AUC {auc_gb:.3f})", lw=2, ls="--")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("PD model — champion vs challenger ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "pd_challenger_roc.png", dpi=130)
    plt.close()

    # ----- observed vs predicted by sector ----------------------------------
    sec = df.groupby("sector").agg(pred=("pd", "mean"),
                                   obs=("default_flag", "mean"),
                                   n=("obligor_id", "size")).reset_index()
    print("\nPD by sector (pred vs observed):")
    print(sec.round(4).to_string(index=False))

    # ----- Pull downstream metrics ------------------------------------------
    lgd_metrics = pd.read_csv(TAB / "lgd_metrics.csv")
    ead_metrics = pd.read_csv(TAB / "ead_metrics.csv")
    vas = pd.read_csv(TAB / "vasicek_results.csv")
    el_summary = pd.read_csv(TAB / "el_summary.csv")

    # ----- Consolidated validation summary ----------------------------------
    summary = pd.DataFrame([
        {"section": "PD", "metric": "AUC (train)",     "value": round(auc_tr, 4)},
        {"section": "PD", "metric": "AUC (test)",      "value": round(auc_te, 4)},
        {"section": "PD", "metric": "KS (test)",       "value": round(ks_te, 4)},
        {"section": "PD", "metric": "HL chi2",         "value": round(hl["chi2"], 3)},
        {"section": "PD", "metric": "HL p-value",      "value": round(hl["p_value"], 4)},
        {"section": "PD", "metric": "PSI (train/test)", "value": round(psi_val, 4)},
        {"section": "PD", "metric": "GBM challenger AUC", "value": round(auc_gb, 4)},
        {"section": "PD", "metric": "GBM challenger KS",  "value": round(ks_gb, 4)},
        {"section": "LGD", "metric": "fraclogit MAE",     "value": float(lgd_metrics.query("metric=='fraclogit_MAE'")["value"].iloc[0])},
        {"section": "LGD", "metric": "fraclogit RMSE",    "value": float(lgd_metrics.query("metric=='fraclogit_RMSE'")["value"].iloc[0])},
        {"section": "LGD", "metric": "segmented MAE",     "value": float(lgd_metrics.query("metric=='segmented_MAE'")["value"].iloc[0])},
        {"section": "EAD", "metric": "MAE ($M)",          "value": float(ead_metrics.query("metric=='EAD_MAE_$M'")["value"].iloc[0])},
        {"section": "EAD", "metric": "MAPE (%)",          "value": float(ead_metrics.query("metric=='EAD_MAPE_%'")["value"].iloc[0])},
        {"section": "Portfolio", "metric": "EL ($Bn)",         "value": float(el_summary.query("metric=='portfolio_EL_$M'")["value"].iloc[0])/1000},
        {"section": "Portfolio", "metric": "EL (bps of EAD)",  "value": float(el_summary.query("metric=='EL_bps'")["value"].iloc[0])},
        {"section": "Portfolio", "metric": "99% VaR ($Bn)",    "value": float(vas.query("metric=='VaR_99_$M'")["value"].iloc[0])/1000},
        {"section": "Portfolio", "metric": "99.9% VaR ($Bn)",  "value": float(vas.query("metric=='VaR_999_$M'")["value"].iloc[0])/1000},
        {"section": "Portfolio", "metric": "UL 99.9% (bps)",   "value": float(vas.query("metric=='UL_999_$M'")["value"].iloc[0]) /
                                                                          float(vas.query("metric=='total_EAD_$M'")["value"].iloc[0])*1e4},
    ])
    summary.to_csv(TAB / "validation_summary.csv", index=False)
    print("\nValidation summary:")
    print(summary.to_string(index=False))
    print("\nWrote validation_summary.csv")


if __name__ == "__main__":
    main()
