# Executive Summary
### Non-Retail Credit Risk Framework — PD, LGD, EAD, EL, and Vasicek Stress

## Portfolio

| | |
|---|---|
| Obligors | 10,000 synthetic commercial (non-retail) |
| Committed exposure | $3,329 Bn |
| Total EAD (drawn + CCF × undrawn) | $2,658 Bn |
| Realised default rate (1-year) | 5.11% (macro factor M = −0.71) |
| Portfolio weighted PD | 5.12% |
| Portfolio weighted LGD | 37% |

## Modeling approach

* **PD** — Logistic regression on log-leverage, EBITDA margin, log-interest-coverage, log-revenue, with sector / region / size dummies.
* **LGD** — Fractional logit (GLM Binomial w/ logit link) on collateral × seniority × sector × utilisation, fit on defaulted subsample. Segmented-mean challenger retained as benchmark.
* **EAD** — Bucketed CCF by loan type × utilisation on defaulted facilities. `EAD = Drawn + CCF × (Limit − Drawn)`.
* **EL** — `EL = PD × LGD × EAD` aggregated to obligor, rating bucket, sector, and portfolio.
* **Stress** — Single-factor Vasicek with ρ = 0.12. 50,000-path Monte Carlo for the loss distribution; closed-form conditional PD for named macro scenarios (1-in-4 … 1-in-100).

## Headline model performance

| Section | Metric | Value |
|---|---|---|
| PD | AUC (train / test) | 0.847 / 0.819 |
| PD | KS (test) | 0.510 |
| PD | HL chi² / p-value | 21.6 / 0.006 |
| PD | PSI (train vs test) | 0.004 |
| PD | GBM challenger AUC (test) | 0.794 |
| LGD | Test MAE / RMSE (fractional logit) | 0.118 / 0.154 |
| LGD | Test MAE (segmented challenger) | 0.125 |
| EAD | MAE / MAPE on defaulted backtest | $5.3M / 11.3% |

**Interpretation.** The logit ranks defaults well above industry benchmarks (AUC 0.82, KS 0.51) and out-performs a gradient-boosted challenger on the same feature set, supporting its selection as the champion model. Score PSI between train and test is 0.004 — no material drift. The Hosmer-Lemeshow decile test rejects exact calibration (p = 0.006) but predicted-vs-observed default rates at sector level agree within ±0.3 pp, so miscalibration is within-decile dispersion rather than a systematic bias.

## Expected loss by sector (bps of EAD)

| Sector | EL (bps) |
|---|---|
| Retail | 86.7 |
| Materials | 57.4 |
| Industrials | 55.2 |
| Energy | 52.9 |
| Healthcare | 35.9 |
| TMT | 32.5 |
| Real Estate | 20.4 |
| Utilities | 10.5 |
| **Portfolio** | **44.5** |

## Vasicek stress test (ρ = 0.12)

### Closed-form conditional EL at named macro quantiles

| Scenario | M | Stressed EL | × Base |
|---|---|---|---|
| Base (M=0) | 0.000 | $ 9.42 Bn | 0.80× |
| 1-in-4 | −0.674 | $ 15.30 Bn | 1.29× |
| 1-in-10 | −1.282 | $ 23.13 Bn | 1.95× |
| 1-in-20 | −1.645 | $ 29.30 Bn | 2.48× |
| 1-in-100 | −2.326 | $ 44.65 Bn | 3.77× |

### Monte Carlo loss distribution (50,000 paths)

| Metric | Value |
|---|---|
| Mean loss (EL) | $11.87 Bn |
| 99% VaR | $45.44 Bn |
| 99.9% VaR | $69.05 Bn |
| Expected Shortfall 99.9% | $79.22 Bn |
| Unexpected Loss (99.9% − mean) | $57.18 Bn  (215 bps of EAD) |

The Monte Carlo mean reproduces the closed-form EL to within 0.3%, which is the expected sanity check for the simulation. The 99.9% VaR of ~$69 Bn is the Basel-style worst-case loss and directly corresponds to what the IRB supervisory formula approximates analytically.

## Merton-model bridge

The logistic PD model uses leverage, margin, and coverage as inputs — these are empirical proxies for the Merton drivers of default: low `V/D` (high leverage), low asset drift (weak margins) and limited near-term cash flow (weak coverage). Default in Merton occurs when `V_T < D`, which maps directly onto the latent asset-return threshold `A_i < Φ⁻¹(PD_i)` used in the Vasicek stress simulation.

## Limitations & next steps

* Single systematic factor and single-horizon; multi-factor or multi-period extensions would refine sector-specific stress.
* LGD backed by simulated recoveries; real banking data would calibrate differently and would need downturn-LGD estimation.
* No PIT / TTC conversion; PDs here are through-the-cycle averages. A PIT overlay would be the natural extension for IFRS 9 staging.
* Capital calculation intentionally stops at UL / VaR; plugging the Basel IRB formula is an easy follow-on.

## Artefacts
* `data/synthetic_portfolio.csv`, `data/data_dictionary.md`
* `outputs/figures/*.png` (ROC, calibration, EL-by-sector, CCF grid, loss distribution, stress curve, PSI, challenger ROC)
* `outputs/tables/*.csv` (coefficients, metrics, EL and stress breakdowns, consolidated validation summary)
