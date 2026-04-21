# Non-Retail Credit Risk Modeling under Basel
### A Compact Python Framework for PD, LGD, EAD, and Portfolio Stress Testing

End-to-end commercial (non-retail) credit risk framework on a 10,000-obligor synthetic portfolio.
Implements the four Basel building blocks — **PD**, **LGD**, **EAD**, **Expected Loss** — plus a
**single-factor Vasicek Monte Carlo** portfolio stress test. Aligned with the workflow of an AIRB
model-development team: parameter estimation → aggregation → stress → validation → documentation.

---

## Headline results

| | |
|---|---|
| Portfolio | 10,000 synthetic commercial obligors, $3.33 Tn committed, $2.66 Tn EAD |
| PD model | Logistic regression — **AUC 0.819**, KS 0.510, PSI 0.004 |
| Challenger | Gradient-boosted trees (AUC **0.794**) — logit wins, supports champion selection |
| LGD model | Fractional logit — MAE 0.118 vs segmented-mean challenger 0.125 |
| EAD model | Bucketed CCF by loan type × utilisation — MAE $5.3M, MAPE 11.3% |
| Portfolio EL | **$11.84 Bn (44.5 bps of EAD)** |
| Monte Carlo mean loss | $11.87 Bn (matches closed-form EL to 0.3%) |
| 99.9% VaR (Basel-style) | **$69.05 Bn** |
| Unexpected Loss @ 99.9% | $57.18 Bn (215 bps of EAD) |
| Stress multiples | 1-in-20 = 2.48× base EL · 1-in-100 = 3.77× base EL |

Full tables, coefficients, and figures are in `outputs/`. Narrative walkthrough is in
[`report/executive_summary.md`](report/executive_summary.md).

---

## Methodology at a glance

### PD — Logistic regression
$$\text{logit}(PD_i) = \beta_0 + \beta_1\log(\text{lev}) + \beta_2\text{margin} + \beta_3\log(\text{cov}) + \beta_4\log(\text{rev}) + \beta\cdot\text{sector/region/size}$$
Trained on 70% split; all coefficients sign-consistent with credit theory
(leverage +, margin −, coverage −, size −).

### LGD — Fractional logit on collateral × seniority × sector
GLM with Binomial family and logit link, fit on the defaulted subsample. Produces bounded
`LGD ∈ [0,1]` predictions and retains a simple segmented-mean challenger for interpretability.

### EAD — CCF on undrawn exposure
`EAD_i = Drawn_i + CCF_i × (Limit_i − Drawn_i)`, with `CCF` bucketed by `loan_type × utilisation`
on the defaulted subsample. Revolvers land at ~45%, committed lines at ~35%, term loans at 0%.

### Expected Loss
`EL = PD × LGD × EAD`, aggregated to obligor, PD rating bucket, sector, and portfolio.

### Vasicek portfolio stress
Single-factor latent-variable model with Basel-corporate-range correlation **ρ = 0.12**:

$$A_i = \sqrt{\rho}\,M + \sqrt{1-\rho}\,\varepsilon_i, \quad \text{default when } A_i < \Phi^{-1}(PD_i)$$

Conditional PD given a stressed macro state:

$$PD_i(m) = \Phi\!\left(\frac{\Phi^{-1}(PD_i) - \sqrt{\rho}\,m}{\sqrt{1-\rho}}\right)$$

Two complementary computations:
1. **Closed-form** stressed EL at named macro quantiles (1-in-4 … 1-in-100) using the conditional-PD formula.
2. **50,000-path Monte Carlo** for the full loss distribution (EL, 99% and 99.9% VaR, Expected Shortfall, Unexpected Loss).

### Merton bridge
The logistic PD covariates (leverage, margin, coverage) are empirical proxies for the Merton
drivers: low `V/D` → high leverage; weak asset returns → low margin; limited cash flow → low
coverage. Default in Merton occurs when `V_T < D`, which maps directly onto the latent-asset
threshold `A_i < Φ⁻¹(PD_i)` used in the Vasicek simulation.

---

## Repository layout

```
credit-risk-framework/
├── README.md
├── requirements.txt
├── data/
│   ├── synthetic_portfolio.csv           # generated portfolio (10k obligors)
│   └── data_dictionary.md
├── src/
│   ├── utils.py
│   ├── 01_generate_data.py               # latent-factor DGP, ρ=0.12
│   ├── 02_pd_model.py                    # logistic regression (statsmodels)
│   ├── 03_lgd_model.py                   # fractional logit + segmented challenger
│   ├── 04_ead_model.py                   # bucketed CCF (loan_type × utilisation)
│   ├── 05_expected_loss.py               # EL = PD × LGD × EAD, portfolio aggregation
│   ├── 06_vasicek_stress.py              # 50k-path Monte Carlo + closed-form stress curve
│   └── 07_validation.py                  # AUC / KS / HL / PSI + GBM challenger
├── outputs/
│   ├── figures/                          # ROC, calibration, CCF grid, loss dist, stress curve
│   └── tables/                           # coefficients, metrics, EL breakdowns
└── report/
    └── executive_summary.md
```

---

## How to run

```bash
pip install -r requirements.txt

python src/01_generate_data.py
python src/02_pd_model.py
python src/03_lgd_model.py
python src/04_ead_model.py
python src/05_expected_loss.py
python src/06_vasicek_stress.py
python src/07_validation.py
```

Each step writes its outputs under `outputs/` and persists an intermediate dataset under `data/`
so the next step picks it up. Total run time ~30 seconds on a laptop (the Vasicek MC dominates).

---

## Key figures

| File | What it shows |
|---|---|
| `outputs/figures/pd_roc.png` | PD model ROC on the held-out test set |
| `outputs/figures/pd_calibration.png` | Observed vs predicted default rate by decile |
| `outputs/figures/pd_challenger_roc.png` | Champion logit vs GBM challenger |
| `outputs/figures/pd_psi.png` | Score stability between train and test |
| `outputs/figures/lgd_predicted_vs_observed.png` | LGD calibration by collateral |
| `outputs/figures/ead_ccf_grid.png` | Fitted CCF by loan type × utilisation |
| `outputs/figures/el_by_sector.png` | Expected loss concentration by sector |
| `outputs/figures/el_by_rating.png` | EL by PD-rating bucket (monotonic by design) |
| `outputs/figures/vasicek_loss_distribution.png` | 50k-path portfolio loss distribution with VaRs |
| `outputs/figures/vasicek_stress_curve.png` | Conditional EL as a function of the macro factor |

---

## Design notes

* **Synthetic data, realistic structure.** The generator uses a single-factor latent asset model
  (`ρ = 0.12`) so defaults are correlated and the Vasicek stress test is internally consistent.
  Credit-quality score is built from financial ratios with plausible sector/region/size shifts.
* **Target default rate ~4%**; realised 5.1% here because the drawn macro factor was −0.71 (a
  mildly adverse year). This is part of the point: the stress test quantifies what a worse macro
  draw would cost.
* **Champion / challenger.** Kept a gradient-boosted challenger to test the logit. The logit
  wins on AUC and is interpretable, so it is the defensible choice for a regulated model.
* **Interpretability over complexity.** Every model here could be reproduced in 300 lines of
  vendor code. Simplicity is a feature, not a limitation — it is what model-validation teams
  and regulators actually want.

## Limitations and natural extensions

* Single systematic factor, single horizon. Multi-factor or multi-period extensions would
  refine sector-specific stress and support IFRS 9 lifetime-EL staging.
* LGD backed by simulated recoveries; real banking data would add downturn-LGD estimation.
* PDs here are through-the-cycle; a PIT overlay is the natural next step for IFRS 9.
* Capital calculation stops at UL / VaR; plugging the Basel IRB supervisory formula is an easy
  follow-on and would let the simulation be cross-checked against the regulatory closed form.
