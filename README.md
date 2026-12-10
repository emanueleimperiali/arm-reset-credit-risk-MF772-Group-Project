# Rate Resets and Credit Risk in Adjustable-Rate Mortgages

**MF772 Credit Risk · Fall 2026 · Group Project**
Caterina Federici · Shai Fichtelberg · Emanuele Imperiali · Emmy Plage

A 5/1 ARM moves interest-rate risk from the bank to the borrower. If the payment rises too much at the reset, the borrower may stop paying, and the risk comes back to the bank as **credit risk**. This project measures how large that risk is. It compares the losses of a 5/1 ARM with those of a 30-year fixed-rate mortgage (FRM) made to the same borrowers.

📄 **Final report:** [`report/MF772_ARM_Report_EN.pdf`](report/MF772_ARM_Report_EN.pdf)

---

## What the project does

1. **Default model.** A monthly discrete-time logit hazard is estimated on ~55,000 Freddie Mac ARMs (3.0 million loan-months, 5,120 defaults). Covariates are payment shock (increases and decreases separately), mark-to-market LTV with a kink at 100%, change in state unemployment, origination DTI, FICO and loan age. An AR(1) systematic factor makes defaults correlated, and LGD is linear in mark-to-market LTV.
2. **Portfolio.** 1,000 real borrowers who took out a 5/1 ARM in 2024 (HMDA, 8 states). Each one gets two contracts that are identical except for the rate: a 5/1 ARM (SOFR + 2.75%, caps 2/2/5) and a 30-year FRM.
3. **Scenarios.** 9 macro scenarios over 120 months: stylised rate shocks and recessions, plus the Fed's 2026 DFAST Baseline and Severely Adverse scenarios and a hybrid with rising rates.
4. **Simulation.** 2,000 Monte Carlo paths per contract and scenario, with common random numbers, so ARM − FRM differences are paired. Outputs are PD, expected loss, VaR/ES at 95% and 99%, and a difference-in-differences decomposition.

### Main results (10-year horizon, $734 mn portfolio)

| Scenario | EL ARM | EL FRM | ARM / FRM | ES 99% ARM | ES 99% FRM |
|---|---|---|---|---|---|
| Baseline (rates flat) | 0.33% | 0.31% | 1.07 | $5.5 mn | $5.2 mn |
| Severe reset (+400 bp) | 0.88% | 0.31% | 2.85 | $12.2 mn | $5.2 mn |
| Joint downturn (recession + rising rates) | 1.84% | 0.66% | 2.76 | $23.3 mn | $9.5 mn |
| Fed Severely Adverse (rates fall) | 0.43% | 0.66% | 0.64 | $6.6 mn | $9.6 mn |

- In the historical data, a 10% payment increase raises the odds of default by 46%.
- Rising rates and recession reinforce each other: their interaction accounts for 65% of the ARM's extra loss in the joint downturn.
- A 1/1/5 cap cuts the ARM's expected loss in the severe reset by 26% compared with 2/2/5.
- The ARM/FRM ratio is stable across calibrations and LGD assumptions, but depends strongly on the payment-shock coefficient (range 1.6–5.5).

<p align="center"><img src="outputs/figures/scenario_loss_rate.png" width="720" alt="Expected loss by scenario, ARM vs FRM"></p>

---

## Repository layout

```
.
├── report/
│   └── MF772_ARM_Report_EN.pdf      final report (15 pages)
├── notebooks/
│   └── ARM_credit_risk_report.ipynb Colab notebook that produces every table and figure in the report (with outputs)
├── scripts/
│   └── ARM_credit_risk_report.py    the same notebook as a Python script (identical code, cell by cell)
├── armrisk/                         Python package with the model
│   ├── config.py                    contract terms (caps, margin, lookback) and every stated assumption
│   ├── engine.py                    coupon resets with first/periodic/lifetime caps and floor; amortization
│   ├── data_public.py               FRED, CFPB HMDA and Fed DFAST loaders, with a frozen cache
│   ├── freddie.py                   Freddie Mac loan-level reader (Standard + Non-Standard), with layout checks
│   ├── estimation.py                loan-month panel, default definition, logit hazard, LGD, systematic factor
│   ├── portfolio.py                 HMDA borrower portfolio and hazard covariates
│   ├── scenarios.py                 proposal scenarios + Fed baseline / severely adverse / rates-up hybrid
│   ├── credit.py                    hazard and LGD models, Monte Carlo, VaR/ES, Gauss–Hermite benchmark
│   ├── analysis.py                  scenario grid, paired differences, diff-in-diff, caps, segments
│   ├── plots.py                     report figures
│   └── pipeline.py                  end-to-end steps (run_all writes outputs/tables and outputs/figures)
├── tests/                           pytest suite (21 tests), fake Freddie Mac data generator, offline smoke test
├── data/
│   ├── cache/                       public data exactly as used in the report (frozen)
│   │   ├── fred/                    SOFR, Treasury yields, mortgage rate, state HPI and unemployment (109 series)
│   │   ├── fed/                     2026 DFAST Baseline and Severely Adverse domestic scenarios
│   │   ├── hmda/                    HMDA 2024 originations for CA, NY, NJ, MA, WA, TX, FL, IL (parquet)
│   │   └── SOURCES.jsonl            log of every download: file, URL, UTC timestamp
│   └── freddie/                     NOT included: see data/freddie/README.md
├── outputs/
│   ├── tables/                      model outputs (CSV/JSON)
│   │   └── report/                  the tables used in the report (Tables 1–11)
│   └── figures/                     report figures (PNG)
├── requirements.txt
└── pytest.ini
```

### Where to find each part of the report

Section numbers in the first column are those of the report; the notebook uses its own numbering (Section 0–11). Output files are in `outputs/tables/report/` unless a folder is given.

| Report | Notebook | Code | Output |
|---|---|---|---|
| §2 Data, Tables 1–2 | Sections 1–2a | `data_public.py`, `freddie.py` | `freddie_vintages.csv`, `hmda_sample_counts.csv` |
| §3.1 and §4.1 Default model and LGD, Tables 5–6 | Section 2 | `estimation.py`, `credit.py` | `table_X_odds_ratios.csv` (Table 5), `hazard_coefficients_raw.csv` (Table 6), `lgd_stats.csv` |
| §3.2 Portfolio and contracts, Table 3 | Section 4a | `portfolio.py`, `engine.py` | `table_1_portfolio.csv` (Table 3) |
| §3.3 Scenarios, Table 4 | Section 5 | `scenarios.py` | `table_Y_scenarios.csv` (Table 4), `outputs/figures/scenario_paths.png` |
| §3.4 Calibration (δ₁, δ₂) | Sections 3–4 | `pipeline.py` | `outputs/tables/model_summary.json` |
| §4.2 ARM vs FRM by scenario, Table 7 | Section 6 | `analysis.py` | `results_main.csv`, `results_tail_risk_musd.csv`, `results_paired_difference.csv` |
| §4.3 Decomposition, Tables 8–9 | Section 7 | `analysis.py` | `attribution.csv`, `diff_in_diff.csv`, `outputs/figures/heatmap_arm_severe.png` |
| §4.4 Cap structure, Table 10 | Section 9b | `config.py`, `analysis.py` | `cap_designs.csv`, `outputs/figures/caps.png` |
| §4.5 Robustness and validation, Table 11 | Sections 0, 8, 9a, 9c | `credit.py`, `tests/` | `sensitivity_severe_reset.csv` (Table 11), `market_priced_frm.csv`, `validation_gauss_hermite.csv` |
| §3.2 and §5 Assumptions | Section 10 | `config.py` | `table_Z_assumptions.csv` |

The file names with X, Y and Z are working names kept from the draft, so that the files match the saved notebook outputs.

---

## How to run it

### Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 1. Tests (no data needed)

```bash
python -m pytest -q
```

The tests cover the cash-flow engine (amortization identities, caps, floor, lookback), the analytic default/EL checks, and recovery of known coefficients on fake Freddie Mac files.

### 2. Full analysis

The public data is already in `data/cache/`, so it is not downloaded again. The Freddie Mac files must be added by hand (see [`data/freddie/README.md`](data/freddie/README.md)).

**In Google Colab (as in the project):** copy the repository to `MyDrive/MF772_ARM/`, put the Freddie Mac zips in `data/freddie/`, open `notebooks/ARM_credit_risk_report.ipynb` and run all cells.

**Locally:** the first code cell mounts Google Drive. Skip it, start Jupyter from the repository root, and run the remaining cells. The script version runs the same way:

```bash
ipython scripts/ARM_credit_risk_report.py   # after removing the Colab lines in the first cell
```

The official run uses `N_SIMS = 2000` and `SEED = 772`. Use `N_SIMS = 500` while experimenting. Results go to `outputs/` (or to another folder set by `OUT_DIR`).

To refresh the public data, delete the files in `data/cache/`. FRED downloads need a free API key in the `FRED_API_KEY` environment variable (or a Colab secret with that name).

---

## Data sources

| Source | Use | Included |
|---|---|---|
| [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), Non-Standard | estimation of the default model and LGD | No (license terms) |
| [CFPB HMDA](https://ffiec.cfpb.gov/data-browser/) 2024 | borrowers of the simulated portfolio | Yes (`data/cache/hmda`) |
| [FRED](https://fred.stlouisfed.org/) | SOFR, Treasury yields, mortgage rate, FHFA state HPI, state unemployment | Yes (`data/cache/fred`) |
| [Federal Reserve 2026 DFAST scenarios](https://www.federalreserve.gov/supervisionreg/dfa-stress-tests.htm) | Baseline and Severely Adverse paths | Yes (`data/cache/fed`) |

## Main assumptions

- ARM margin 2.75%, caps 2/2/5 (also 1/1/5, 5/2/5 and 5/6 with 2/1/5), floor equal to the margin, 2-month lookback, rounding to 1/8 point. HMDA does not report these terms.
- Index: 30-day average SOFR. In the Fed scenarios it follows the 3-month Treasury yield.
- Taxes and insurance: 1.5% of home value per year (used only for descriptive DTI).
- No prepayment within the 10-year horizon, so exposure to the reset is an upper bound.
- The default model is estimated mostly on 2004–2007 vintages, whose resets were mostly downward. Applying it to 2024 borrowers under upward resets is an extrapolation (see §5 of the report).

Full list: `outputs/tables/report/table_Z_assumptions.csv` and `armrisk/config.py`.
