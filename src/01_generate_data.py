"""
01 — Generate a synthetic non-retail credit portfolio.

Design notes
------------
* ~10,000 obligors, 1-year horizon.
* Latent asset-return model for defaults (single-factor):
      A_i = sqrt(rho) * M + sqrt(1-rho) * eps_i
  where M is the systematic macro factor and rho is the asset correlation.
  The default threshold per obligor is driven by a credit-quality score built from
  financial ratios, size, sector and region. This creates BOTH:
    - realistic rank-ordering for a logistic PD model, AND
    - correlated defaults for the Vasicek stress test.
* Default rate calibrated to ~4% to mimic a through-the-cycle commercial book.
* LGD drawn from a Beta distribution whose mean depends on collateral × seniority.
* EAD for revolvers/committed lines uses a CCF drawdown between report date and
  default, with CCF depending on utilisation and loan type. Term loans: EAD ~= drawn.
* Writes:
    data/synthetic_portfolio.csv
    data/data_dictionary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import DATA, setup_stdout

setup_stdout()

RNG = np.random.default_rng(20260421)
N = 10_000
RHO = 0.12                   # Basel-corporate-range asset correlation
TARGET_DR = 0.040            # ~4% portfolio default rate
HORIZON_YEARS = 1

SECTORS = [
    "Industrials", "Energy", "Real Estate", "Retail",
    "TMT", "Healthcare", "Utilities", "Materials",
]
# Relative sector risk: multiplicative shift on the credit score (higher -> riskier)
SECTOR_RISK = {
    "Industrials": 0.00, "Energy": 0.35, "Real Estate": 0.25, "Retail": 0.45,
    "TMT": 0.10, "Healthcare": -0.20, "Utilities": -0.35, "Materials": 0.15,
}
REGIONS = ["North America", "EMEA", "APAC"]
REGION_RISK = {"North America": 0.0, "EMEA": 0.10, "APAC": 0.05}

SIZES = ["Small", "Mid", "Large"]
SIZE_REV = {"Small": (20, 150), "Mid": (150, 1000), "Large": (1000, 15_000)}  # $M revenue
SIZE_RISK = {"Small": 0.30, "Mid": 0.00, "Large": -0.25}

COLLATERAL = ["Unsecured", "Receivables", "Real Estate", "Equipment", "Cash"]
# Mean LGD by collateral (before seniority adjustment). These are the industry-style anchors.
COLL_LGD_MEAN = {
    "Unsecured": 0.60, "Receivables": 0.45, "Real Estate": 0.25,
    "Equipment": 0.40, "Cash": 0.05,
}

SENIORITY = ["Senior Secured", "Senior Unsecured", "Subordinated"]
SEN_LGD_ADJ = {"Senior Secured": -0.10, "Senior Unsecured": 0.00, "Subordinated": 0.15}

LOAN_TYPES = ["Term Loan", "Revolver", "Committed Line"]
# Target mean CCF (drawdown of undrawn commitment between report date and default)
LOAN_CCF_MEAN = {"Term Loan": 0.00, "Revolver": 0.55, "Committed Line": 0.40}


def _sample_categorical(rng, labels, probs, n):
    return rng.choice(labels, size=n, p=probs)


def generate() -> pd.DataFrame:
    rng = RNG

    # ---- firm characteristics ----------------------------------------------
    sector = _sample_categorical(rng, SECTORS,
                                 [0.18, 0.09, 0.11, 0.10, 0.12, 0.12, 0.10, 0.18], N)
    region = _sample_categorical(rng, REGIONS, [0.55, 0.30, 0.15], N)
    size = _sample_categorical(rng, SIZES, [0.50, 0.35, 0.15], N)

    # revenue lognormal inside the size bucket
    rev_lo = np.array([SIZE_REV[s][0] for s in size])
    rev_hi = np.array([SIZE_REV[s][1] for s in size])
    u = rng.uniform(size=N)
    revenue = np.exp(np.log(rev_lo) + u * (np.log(rev_hi) - np.log(rev_lo)))

    # leverage (Debt/EBITDA) ~ size-dependent; large firms less levered on average
    lev_mean = np.where(size == "Small", 3.6, np.where(size == "Mid", 3.2, 2.6))
    leverage = np.clip(rng.normal(lev_mean, 1.4), 0.2, 12.0)

    # EBITDA margin ~ sector-dependent
    margin_mean = np.array([
        {"Industrials": 0.12, "Energy": 0.18, "Real Estate": 0.35, "Retail": 0.08,
         "TMT": 0.22, "Healthcare": 0.17, "Utilities": 0.25, "Materials": 0.14}[s]
        for s in sector
    ])
    ebitda_margin = np.clip(rng.normal(margin_mean, 0.06), -0.05, 0.55)

    # interest coverage ~ inversely related to leverage with noise
    coverage_noise = rng.normal(0, 1.0, N)
    interest_coverage = np.clip(8.0 / np.maximum(leverage, 0.5) + coverage_noise, 0.2, 25.0)

    # ---- facility characteristics ------------------------------------------
    collateral = _sample_categorical(rng, COLLATERAL,
                                     [0.35, 0.15, 0.20, 0.20, 0.10], N)
    seniority = _sample_categorical(rng, SENIORITY, [0.55, 0.35, 0.10], N)
    loan_type = _sample_categorical(rng, LOAN_TYPES, [0.55, 0.30, 0.15], N)

    # facility limit scales with revenue (banks size facilities to cash flow)
    limit_mult = rng.uniform(0.15, 0.55, N)
    facility_limit = np.round(revenue * limit_mult, 2)

    # utilisation depends on loan type
    util_mean = np.where(loan_type == "Term Loan", 0.95,
                         np.where(loan_type == "Revolver", 0.35, 0.20))
    util_sd = np.where(loan_type == "Term Loan", 0.05, 0.18)
    utilization = np.clip(rng.normal(util_mean, util_sd), 0.01, 1.0)
    drawn_amount = np.round(facility_limit * utilization, 2)

    origination_year = rng.integers(2018, 2026, size=N)

    # ---- latent credit score ----------------------------------------------
    # Higher score => higher credit quality => lower PD.
    # We build a standardised score from financial ratios and risk shifts.
    z_lev = (np.log(leverage) - np.log(3.0)) / 0.45
    z_margin = (ebitda_margin - 0.15) / 0.08
    z_cov = (np.log(interest_coverage) - np.log(4.0)) / 0.6
    z_size = (np.log(revenue) - np.log(300.0)) / 1.2

    sector_shift = np.array([SECTOR_RISK[s] for s in sector])
    region_shift = np.array([REGION_RISK[r] for r in region])
    size_shift = np.array([SIZE_RISK[s] for s in size])

    # credit_score: higher = better.  Signs: leverage bad, margin good, coverage good, size good.
    credit_score = (
        -0.85 * z_lev
        + 0.55 * z_margin
        + 0.45 * z_cov
        + 0.30 * z_size
        - sector_shift
        - region_shift
        - size_shift
        + rng.normal(0, 0.25, N)           # idiosyncratic quality noise
    )

    # ---- single-factor default model --------------------------------------
    # Asset return: A = sqrt(rho)*M + sqrt(1-rho)*eps
    M = rng.standard_normal()              # one systematic macro realisation for the dataset
    eps = rng.standard_normal(N)
    A = np.sqrt(RHO) * M + np.sqrt(1 - RHO) * eps

    # Default threshold: lower credit score => higher threshold => easier to default.
    # Calibrate so that unconditional default rate ~ TARGET_DR.
    # Use a linear map from credit_score to latent PD, then invert to threshold.
    base_logit = -3.15   # gives base rate near target; tuned below
    latent_pd = 1.0 / (1.0 + np.exp(-(base_logit - 0.95 * credit_score)))
    threshold = norm.ppf(latent_pd)
    default_flag = (A < threshold).astype(int)

    # Sanity-adjust: if empirical rate deviates wildly, nudge base_logit.
    realised = default_flag.mean()
    if abs(realised - TARGET_DR) > 0.01:
        shift = np.log(TARGET_DR / max(1 - TARGET_DR, 1e-6)) - np.log(
            realised / max(1 - realised, 1e-6)
        )
        latent_pd = 1.0 / (1.0 + np.exp(-(base_logit + shift - 0.95 * credit_score)))
        threshold = norm.ppf(latent_pd)
        default_flag = (A < threshold).astype(int)

    # ---- recovery rate for defaulted obligors ------------------------------
    coll_mean = np.array([COLL_LGD_MEAN[c] for c in collateral])
    sen_adj = np.array([SEN_LGD_ADJ[s] for s in seniority])
    # sector cyclicality modestly bumps LGD
    sector_lgd_adj = np.array([
        {"Industrials": 0.00, "Energy": 0.05, "Real Estate": -0.03, "Retail": 0.05,
         "TMT": 0.02, "Healthcare": -0.02, "Utilities": -0.05, "Materials": 0.02}[s]
        for s in sector
    ])
    lgd_target_mean = np.clip(coll_mean + sen_adj + sector_lgd_adj, 0.02, 0.95)

    # Beta(alpha,beta) with target mean mu and dispersion kappa: alpha=mu*kappa, beta=(1-mu)*kappa
    kappa = 6.0
    alpha = lgd_target_mean * kappa
    beta = (1 - lgd_target_mean) * kappa
    lgd_draw = rng.beta(alpha, beta)
    recovery_rate = np.where(default_flag == 1, 1.0 - lgd_draw, np.nan)

    # ---- EAD: drawdown of undrawn between report date and default ----------
    undrawn = np.maximum(facility_limit - drawn_amount, 0.0)
    # realised CCF drawn from Beta with type-dependent mean + small utilisation dependence
    ccf_mean_anchor = np.array([LOAN_CCF_MEAN[t] for t in loan_type])
    # obligors near high utilisation have already drawn most of their line: CCF lower
    ccf_mean = np.clip(ccf_mean_anchor * (1.0 - 0.5 * utilization), 0.0, 0.9)
    ccf_kappa = 5.0
    # When mean is ~0 (term loans) we just set CCF=0 deterministically
    ccf_real = np.zeros(N)
    mask = ccf_mean > 1e-4
    a = ccf_mean[mask] * ccf_kappa
    b = (1 - ccf_mean[mask]) * ccf_kappa
    ccf_real[mask] = rng.beta(a, b)
    ead_observed = np.where(
        default_flag == 1,
        drawn_amount + ccf_real * undrawn,
        np.nan,
    )

    # ---- assemble -----------------------------------------------------------
    df = pd.DataFrame({
        "obligor_id": [f"OB{100000 + i}" for i in range(N)],
        "sector": sector,
        "region": region,
        "firm_size": size,
        "revenue_mm": np.round(revenue, 2),
        "leverage": np.round(leverage, 3),
        "ebitda_margin": np.round(ebitda_margin, 4),
        "interest_coverage": np.round(interest_coverage, 3),
        "collateral_type": collateral,
        "seniority": seniority,
        "loan_type": loan_type,
        "facility_limit": facility_limit,
        "drawn_amount": drawn_amount,
        "utilization": np.round(utilization, 4),
        "origination_year": origination_year,
        "macro_factor": np.round(M, 4),                 # same value for all rows (one scenario)
        "default_flag": default_flag,
        "recovery_rate": np.round(recovery_rate, 4),
        "ead_observed": np.round(ead_observed, 2),
    })
    return df


DATA_DICT = """# Data dictionary — synthetic_portfolio.csv

| Column | Type | Description |
|---|---|---|
| obligor_id | str | Unique obligor identifier (one facility per obligor). |
| sector | str | Sector (Industrials, Energy, Real Estate, Retail, TMT, Healthcare, Utilities, Materials). |
| region | str | North America / EMEA / APAC. |
| firm_size | str | Small / Mid / Large by revenue band. |
| revenue_mm | float | Annual revenue in $M. |
| leverage | float | Total debt / EBITDA. |
| ebitda_margin | float | EBITDA / Revenue. |
| interest_coverage | float | EBITDA / interest expense. |
| collateral_type | str | Unsecured / Receivables / Real Estate / Equipment / Cash. |
| seniority | str | Senior Secured / Senior Unsecured / Subordinated. |
| loan_type | str | Term Loan / Revolver / Committed Line. |
| facility_limit | float | Committed facility limit ($M). |
| drawn_amount | float | Current drawn balance ($M). |
| utilization | float | drawn_amount / facility_limit. |
| origination_year | int | Year the facility was originated. |
| macro_factor | float | Single systematic macro-factor realisation for this scenario, M ~ N(0,1). |
| default_flag | 0/1 | Default observed over the 1-year horizon. |
| recovery_rate | float | Recovery rate for defaulted facilities (NaN otherwise). LGD = 1 − recovery. |
| ead_observed | float | Realised EAD at default for defaulted facilities ($M); NaN otherwise. |

Generation: single-factor latent asset model with rho = 0.12, target default rate ~ 4%.
Credit quality score built from log-leverage, EBITDA margin, log-interest-coverage,
log-revenue, plus sector/region/size shifts. LGD drawn from a Beta whose mean depends on
collateral × seniority × sector. EAD uses CCF × undrawn (Basel-standard form) with CCF
means tied to loan type and utilisation.
"""


def main():
    df = generate()
    out_csv = DATA / "synthetic_portfolio.csv"
    df.to_csv(out_csv, index=False)
    (DATA / "data_dictionary.md").write_text(DATA_DICT, encoding="utf-8")

    n_def = int(df["default_flag"].sum())
    print(f"Wrote {out_csv.name}: {len(df):,} obligors, {n_def:,} defaults "
          f"({n_def/len(df):.2%} rate)")
    print(f"Total committed exposure : ${df['facility_limit'].sum()/1000:,.2f} Bn")
    print(f"Total drawn exposure     : ${df['drawn_amount'].sum()/1000:,.2f} Bn")
    print(f"Macro factor realisation : {df['macro_factor'].iloc[0]:+.3f}")
    print("\nDefault rate by sector:")
    by_sec = df.groupby("sector")["default_flag"].agg(["mean", "sum", "count"]).round(4)
    by_sec.columns = ["dr", "n_def", "n_obligors"]
    print(by_sec.sort_values("dr", ascending=False).to_string())


if __name__ == "__main__":
    main()
