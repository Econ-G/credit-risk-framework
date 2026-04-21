# Data dictionary — synthetic_portfolio.csv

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
