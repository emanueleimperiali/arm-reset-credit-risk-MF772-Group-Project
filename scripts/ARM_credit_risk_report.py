#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ARM_credit_risk_report.py

Exact export of notebooks/ARM_credit_risk_report.ipynb (same code cells, same order).
Markdown cells are kept as comments; "# %%" marks the start of each notebook cell, so the
file can also be run cell by cell in VS Code, Spyder or PyCharm.

Shell lines from the notebook (e.g. "!pip install ...") are written as
get_ipython().system(...), as `jupyter nbconvert --to script` does. Run the file with
IPython (`ipython scripts/ARM_credit_risk_report.py`) or in Colab, like the notebook.
"""

# %% [markdown]
# # Rate Resets and Credit Risk in Adjustable-Rate Mortgages — MF772 Group Project
# **Report notebook.** It produces every number, table and figure in the final report (`report/MF772_ARM_Report_EN.pdf`). Report tables are saved to `OUT_DIR/tables/report/`, figures to `OUT_DIR/figures/`.
#
# | Report item | Where in this notebook | Saved as |
# |---|---|---|
# | §2 Data, Table 2 — HMDA sample counts before/after cleaning | Section 1 | `hmda_sample_counts.csv` |
# | §2 Data, Table 1 — Freddie Mac sample, vintages, defaults | Section 2 | `freddie_vintages.csv` |
# | §3.1 and §4.1, Table 5 — hazard odds ratios | Section 2 | `table_X_odds_ratios.csv` |
# | Table 6 — hazard coefficients; §3.1 LGD | Section 2 | `hazard_coefficients_raw.csv`, `lgd_stats.csv` |
# | §3.4 Calibration of the default level (δ₁, δ₂) | Sections 3 and 4 | — |
# | §3.2, Table 3 — portfolio characteristics | Section 4 | `table_1_portfolio.csv` |
# | §3.3, Table 4 — scenario design | Section 5 | `table_Y_scenarios.csv` |
# | §4.2, Table 7 — results by scenario (PD, EL, VaR/ES, paired ARM − FRM) | Section 6 | `results_main.csv`, `results_tail_risk_musd.csv`, `results_paired_difference.csv` |
# | §4.3, Tables 8–9 — isolated shocks, difference-in-differences | Section 7 | `attribution.csv`, `diff_in_diff.csv` |
# | §3.5 and §4.5 — validation against the exact solution | Sections 0 and 8 | `validation_gauss_hermite.csv` |
# | §4.5, Table 11 — sensitivity | Section 9a | `sensitivity_severe_reset.csv` |
# | §4.4, Table 10 — cap structures | Section 9b | `cap_designs.csv` |
# | §4.5 — FRM at the market rate | Section 9c | `market_priced_frm.csv` |
# | §3.2 and §5 — modelling assumptions | Section 10 | `table_Z_assumptions.csv` |
#
# File names with X, Y, Z are the working names of Tables 5, 4 and the assumptions list.
#
# **Before running:** project folder at `MyDrive/MF772_ARM/` (or change `PROJECT` in the first cell), Freddie Mac zips in `data/freddie/`. The public data is already cached in `data/cache/`; a FRED key (Colab Secrets, `FRED_API_KEY`) is needed only to download it again.
# **Output folder:** the official run writes to `outputs`. Set a different `OUT_DIR` below for test runs.

# %%
from google.colab import drive
drive.mount('/content/drive')
PROJECT = '/content/drive/MyDrive/MF772_ARM'
import os, sys
os.chdir(PROJECT); sys.path.insert(0, PROJECT)
get_ipython().system('pip -q install statsmodels pyarrow')

try:                                   # auto-reload is optional
    get_ipython().run_line_magic('load_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '2')
except Exception:
    print("autoreload unavailable: after editing a .py file, use Runtime > Restart session")

# %%
# ---- settings -----------------------------------------------------------------
OUT_DIR   = 'outputs'      # official run; use another folder for test runs
N_LOANS   = 1000
N_SIMS    = 2000
SEED      = 772
CALIB_VINTAGE, CALIB_MIN_DEFAULTS = 2013, 10   # 2013 has 17 defaults; package default is 20
RUN_PD_ROBUSTNESS = False   # optional extra check (Section 9d): anchor at 0.5%/yr

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from armrisk import pipeline, plots as P, analysis as A, scenarios as S, data_public as D
from armrisk.config import ARM_5_1, ARM_5_6, FIXED_30, CostAssumptions, SimSettings
from armrisk.credit import simulate, analytic_expected_loss

OUT = Path(OUT_DIR); REP = OUT / 'tables' / 'report'
REP.mkdir(parents=True, exist_ok=True)
ARM, FRM = ARM_5_1.name, FIXED_30.name
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

def save(df, name):
    # Save a report table as CSV and return it for display.
    df.to_csv(REP / f'{name}.csv')
    return df

def pct(x, d=2):  return f'{x:.{d}%}'
def musd(x, d=2): return f'${x/1e6:,.{d}f}M'

# %% [markdown]
# ## 0. Validation tests (report §3.5)
# Unit tests of the contract engine (cash-flow identities, caps, floors, lookback), analytic default/EL checks, and estimator recovery on fake data with a known model.

# %%
get_ipython().system('python -m pytest -q')

# %% [markdown]
# ## 1. Data (report §2)
# FRED market snapshot and state panels, HMDA 2024 for eight states, Fed 2026 DFAST scenarios. Everything is cached in `data/cache/` and logged in `data/cache/SOURCES.jsonl`. HMDA takes 10–20 minutes the first time.

# %%
public = pipeline.step_public(cache_dir='data/cache', hmda_year=2024)
snap = public['snapshot']
pd.Series({k: v for k, v in snap.items()}).to_frame('value')

# %% [markdown]
# ### 1a. HMDA sample counts before and after cleaning (report §2, Table 2)
# The filters below are the same ones `data_public.clean_hmda` applies, counted one step at a time. Each row is the number of loans left **after** that filter.

# %%
HMDA_YEAR, HMDA_STATES = 2024, pipeline.HMDA_STATES

def hmda_cleaning_counts(year, states, cache_dir='data/cache'):
    total = None
    for st in states:
        df = D.hmda_raw(year, st, cache_dir)            # reads the cached raw file
        num = lambda c: pd.to_numeric(df[c], errors='coerce')
        nonamort = (num('negative_amortization').eq(1) | num('interest_only_payment').eq(1)
                    | num('balloon_payment').eq(1))
        valid = (num('loan_amount').gt(0) & num('income').gt(0) & num('property_value').gt(0)
                 & (num('interest_rate') / 100).between(0.005, 0.15)
                 & (num('combined_loan_to_value_ratio') / 100).between(0.05, 1.05)
                 & df['debt_to_income_ratio'].map(D.dti_to_decimal).notna())
        steps = [
            ('Originated loans (all)',            pd.Series(True, index=df.index)),
            ('Conventional',                      num('loan_type').eq(1)),
            ('First lien',                        num('lien_status').eq(1)),
            ('Home purchase',                     num('loan_purpose').eq(1)),
            ('Single unit',                       df['total_units'].astype(str).str.strip().eq('1')),
            ('Owner-occupied',                    num('occupancy_type').eq(1)),
            ('360-month term',                    num('loan_term').eq(360)),
            ('No interest-only / balloon / neg-am', ~nonamort),
            ('Plausible rate, LTV, DTI, amounts', valid),
        ]
        mask = pd.Series(True, index=df.index); counts = {}
        for name, cond in steps:
            mask &= cond.fillna(False).values
            counts[name] = int(mask.sum())
        intro = num('intro_rate_period')[mask]
        counts['  of which FRM30 (no intro period)'] = int(intro.isna().sum())
        counts['  of which ARM5 (intro 58–62 months)'] = int(intro.between(58, 62).sum())
        counts['  of which other (excluded)'] = counts['Plausible rate, LTV, DTI, amounts'] \
            - counts['  of which FRM30 (no intro period)'] - counts['  of which ARM5 (intro 58–62 months)']
        s = pd.Series(counts, name=st)
        total = s.to_frame() if total is None else total.join(s)
    total['All 8 states'] = total.sum(axis=1)
    return total

hmda_counts = save(hmda_cleaning_counts(HMDA_YEAR, HMDA_STATES), 'hmda_sample_counts')
check = len(public['hmda'])
print(f"Cleaned HMDA in memory: {check:,} loans; table says "
      f"{hmda_counts.loc['Plausible rate, LTV, DTI, amounts', 'All 8 states']:,}"
      + ("  OK" if check == hmda_counts.loc['Plausible rate, LTV, DTI, amounts', 'All 8 states'] else "  MISMATCH: check filters"))
hmda_counts

# %%
# Medians by product in the cleaned HMDA sample (ARM borrowers vs FRM borrowers)
hm = public['hmda']
save(hm.groupby('product')[['loan_amount', 'property_value', 'income', 'dti', 'cltv', 'rate']]
       .median().round(4), 'hmda_medians_by_product')

# %% [markdown]
# ## 2. Default hazard and loss severity on Freddie Mac ARMs (report §2, §3.1, §4.1)
# Sample ends Feb 2020 (COVID forbearance excluded). Payment increases and decreases get separate slopes (`pay_up`, `pay_down`), and LTV has a kink at 100% (`neg_eq`).

# %%
est = pipeline.step_estimate('data/freddie', public['hpi'], public['unemp'], max_loans=60_000)
hz_raw = est['hazard']
print(f"AUC {hz_raw.notes['auc']:.3f} | sigma {hz_raw.sigma:.3f} | rho {hz_raw.rho:.2f} | "
      f"obs {hz_raw.notes['n_obs']:,} | defaults {hz_raw.notes['n_defaults']:,}")

# %% [markdown]
# ### 2a. Vintages covered, loans and defaults (report §2, Table 1)

# %%
panel = est['panel']
vin = panel.assign(vintage=panel['first_pay'].map(lambda p: p.year))
g = vin.groupby('vintage').agg(loans=('loan_id', 'nunique'), loan_months=('default', 'size'),
                               defaults=('default', 'sum'))
g['monthly_default_rate'] = g['defaults'] / g['loan_months']
g['annualised_default_rate'] = 1 - (1 - g['monthly_default_rate']) ** 12
g.loc['Total'] = [panel['loan_id'].nunique(), len(panel), panel['default'].sum(),
                  panel['default'].mean(), 1 - (1 - panel['default'].mean()) ** 12]
vintage_table = save(g, 'freddie_vintages')
vintage_table.style.format({'loans': '{:,.0f}', 'loan_months': '{:,.0f}', 'defaults': '{:,.0f}',
                            'monthly_default_rate': '{:.3%}', 'annualised_default_rate': '{:.2%}'})

# %% [markdown]
# ### 2b. Hazard odds ratios in report units (report Table 5; coefficients in Table 6)
# Raw coefficients are per unit of each covariate. The table rescales them to the units used in the text (e.g. +10% payment). "LTV above 100%" combines `mtmltv` and `neg_eq`, with its CI from the coefficient covariance matrix. Loan age enters as a quadratic and is reported in the raw table only.

# %%
logit_res = est['logit']
b, V = logit_res.params, logit_res.cov_params()
specs = [
    ('DTI at origination',          '+10 pp',     {'dti0': 0.10}),
    ('Payment increase',            '+10%',       {'pay_up': 0.10}),
    ('Payment decrease',            '−10%',       {'pay_down': -0.10}),
    ('LTV, below 100%',             '+10 pp',     {'mtmltv': 0.10}),
    ('LTV, above 100%',             '+10 pp',     {'mtmltv': 0.10, 'neg_eq': 0.10}),
    ('State unemployment change',   '+1 pp',      {'d_unemp': 1.0}),
    ('FICO',                        '+50 points', {'fico_c': 1.0}),
]
rows = []
for name, unit, w in specs:
    if not all(k in b for k in w):
        continue
    wv = pd.Series(w)
    eff = float((wv * b[wv.index]).sum())
    se = float(np.sqrt(wv @ V.loc[wv.index, wv.index] @ wv))
    rows.append({'Variable': name, 'Change': unit, 'Odds ratio': np.exp(eff),
                 'CI low': np.exp(eff - 1.96 * se), 'CI high': np.exp(eff + 1.96 * se),
                 'z': eff / se})
table_x = save(pd.DataFrame(rows).set_index('Variable'), 'table_X_odds_ratios')
display(table_x.round(3))
print('Raw coefficients (per unit):')
save(est['odds'], 'hazard_coefficients_raw').round(3)

# %%
# Realised vs predicted defaults by month (the systematic factor is estimated from these gaps)
P.calibration_plot(est['hazard'].notes['by_period']);

# %%
# LGD (report §3.1) and resets observed in the estimation sample
lgd_stats = pd.Series(est['lgd_stats'])
print('LGD = clip(a + b * MTM-LTV, 0, 1):'); display(lgd_stats.round(4).to_frame('value'))
print('Resets observed:', est['reset_summary'])
save(lgd_stats.to_frame('value'), 'lgd_stats');

# %% [markdown]
# ## 3. Calibration of the default level, first shift δ₁ (report §3.4)
# The mean predicted monthly default probability on the 2013 vintage is set equal to its realised rate. Slopes are unchanged.

# %%
est = pipeline.calibrate(est, vintage=CALIB_VINTAGE, min_defaults=CALIB_MIN_DEFAULTS)
calib1 = est.get('calibration')
pd.Series(calib1).to_frame('δ₁ (vintage calibration)') if calib1 else print('Calibration skipped')

# %% [markdown]
# ## 4. Portfolio, δ₂ anchoring and all experiments
# `run_all` builds the matched portfolio (report §3.2), computes the second shift δ₂ analytically (§3.4), and runs every experiment in §3.3, §3.5 and §4: the scenario grid, isolated shocks and DiD, market-priced FRM, cap designs and sensitivities. Use `N_SIMS=500` while iterating; the official run uses 2,000.

# %%
res = pipeline.run_all('data/freddie', out_dir=OUT_DIR, public=public, est=est,
                       n_loans=N_LOANS, n_sims=N_SIMS, seed=SEED)
pf, hz = res['pf'], res['hazard_used']
EXPOSURE = float(pf.balance.sum())
calib2 = res['calibration']
print(f'Portfolio exposure: {musd(EXPOSURE)}')
pd.DataFrame({'δ₁ (2013 vintage)': pd.Series(calib1), 'δ₂ (baseline FRM anchor)': pd.Series(calib2)})

# %% [markdown]
# ### 4a. Portfolio characteristics, N = 1,000 (report Table 3)
# FICO is not in HMDA. It is drawn from the Freddie Mac ARM distribution (report §2).

# %%
f = pf.frame()
f['fico'] = f['fico_c'] * 50 + 740
labels = {'balance': 'Loan amount ($)', 'value': 'Property value ($)', 'income': 'Annual income ($)',
          'dti0': 'DTI at origination', 'ltv0': 'LTV at origination', 'rate_arm': 'ARM note rate',
          'fico': 'FICO (assigned)'}
t1 = f[list(labels)].agg(['mean', 'median']).T.rename(index=labels)
t1.columns = ['Mean', 'Median']
table_1 = save(t1, 'table_1_portfolio')
fmt = lambda r, v: (f'{v:,.0f}' if '$' in r or 'FICO' in r else f'{v:.1%}' if 'DTI' in r or 'LTV' in r else f'{v:.2%}')
pd.DataFrame({c: [fmt(r, v) for r, v in table_1[c].items()] for c in table_1}, index=table_1.index)

# %%
print(f"FRM–ARM spread in HMDA (market pricing, report §3.2 and §4.5): {pf.frm_spread:.2%}")
print(f"Non-housing debt floored at zero for {(pf.other_debt == 0).mean():.1%} of borrowers "
      "(DTI·Y/12 below the housing payment)")

# %% [markdown]
# ## 5. Scenario design (report §3.3, Table 4)
# Built from the actual paths used in the simulation. The index change is the value the first reset sees (month 59, through the 2-month lookback). House prices, unemployment and income show the worst point of each path.

# %%
index0 = snap['sofr30']
scen = pipeline.step_scenarios(index0, public.get('fed'))
iso = S.isolated_shocks(index0)
all_paths = {**scen, **{k: v for k, v in iso.items() if k != 'baseline'}}

def describe(p):
    dev = (p.index - index0) * 1e4
    return {'Index at first reset (bp)': dev[59], 'Index peak (bp)': dev.max(), 'Index trough (bp)': dev.min(),
            'House prices, worst': p.hpi_ratio.min() - 1, 'Unemployment, peak (pp)': p.d_unemp.max(),
            'Income, worst': p.income_mult.min() - 1, 'Share with job loss': p.job_loss_frac}

table_y = save(pd.DataFrame({k: describe(v) for k, v in all_paths.items()}).T, 'table_Y_scenarios')
table_y.style.format({'Index at first reset (bp)': '{:+.0f}', 'Index peak (bp)': '{:+.0f}',
                      'Index trough (bp)': '{:+.0f}', 'House prices, worst': '{:+.0%}',
                      'Unemployment, peak (pp)': '{:+.1f}', 'Income, worst': '{:+.0%}',
                      'Share with job loss': '{:.0%}'})

# %%
# Scenario paths around the reset (report §3.3)
show = [k for k in ['baseline', 'severe_reset', 'joint_downturn', 'recovery',
                    'fed_severely_adverse', 'fed_SA_rates_up'] if k in scen]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
for k in show:
    p = scen[k]
    ax[0].plot(p.index * 100, label=k); ax[1].plot(p.hpi_ratio); ax[2].plot(p.d_unemp); ax[3].plot(p.income_mult)
for a, t in zip(ax, ['Index (%)', 'Home value / origination', 'Unemployment change (pp)', 'Income multiplier']):
    a.set_title(t); a.axvline(61, color='grey', ls=':', lw=1); a.set_xlabel('Month')
ax[0].legend(fontsize=7)
plt.tight_layout(); fig.savefig(OUT / 'figures' / 'scenario_paths.png', dpi=150)

# %% [markdown]
# ## 6. Main results (report §4.2, Table 7)
# Matched contracts, main specification (both contracts start at the ARM note rate). Losses are undiscounted over 10 years.

# %%
tab = res['tab']
order = list(scen)
arm = tab[tab.contract == ARM].set_index('scenario').reindex(order)
frm = tab[tab.contract == FRM].set_index('scenario').reindex(order)
main = pd.DataFrame({
    'ARM PD': arm.cum_default_rate, 'FRM PD': frm.cum_default_rate,
    'ARM loss rate': arm.loss_rate, 'FRM loss rate': frm.loss_rate,
    'ARM / FRM loss': arm.mean_loss / frm.mean_loss,
    'First-reset payment shock': arm.first_reset_shock_mean,
})
main_results = save(main, 'results_main')
main_results.style.format({c: '{:.2%}' for c in main.columns if c != 'ARM / FRM loss'} | {'ARM / FRM loss': '{:.2f}×'})

# %%
# Tail risk: VaR and ES at 95% and 99%, $ millions
tail = pd.concat({'ARM': arm[['mean_loss', 'VaR95', 'ES95', 'VaR99', 'ES99']],
                  'FRM': frm[['mean_loss', 'VaR95', 'ES95', 'VaR99', 'ES99']]}, axis=1) / 1e6
save(tail, 'results_tail_risk_musd').round(2)

# %%
# Paired ARM − FRM loss difference (common random numbers): mean and Monte Carlo SE
pdiff = A.arm_vs_frm(res['runs'], ARM).reindex(order)
pdiff['diff_as_%_of_exposure'] = pdiff['diff_mean'] / EXPOSURE
save(pdiff, 'results_paired_difference')
pdiff.style.format({'diff_mean': '${:,.0f}', 'diff_se': '${:,.0f}', 'ci_lo': '${:,.0f}',
                    'ci_hi': '${:,.0f}', 'diff_as_%_of_exposure': '{:.3%}'})

# %%
# Affordability diagnostics (report §4.2): not used by the default model
cols = ['share_ever_dti>45', 'share_ever_dti>50', 'share_ever_neg_equity',
        'first_reset_shock_mean', 'first_reset_shock_p90', 'max_payment_vs_initial_mean']
diag = pd.concat({'ARM': arm[[c for c in cols if c in arm]], 'FRM': frm[[c for c in cols if c in frm]]}, axis=1)
save(diag, 'results_affordability').style.format('{:.1%}', na_rep='–')

# %% [markdown]
# ## 7. Isolated shocks and difference-in-differences (report §3.5, §4.3, Tables 8–9)
# The joint downturn's three ingredients are switched on one at a time and then together. The ARM−FRM gap of each scenario is compared with the baseline gap. **Interaction** = combined gap minus the sum of the single-shock gaps: a positive value means the channels reinforce each other.

# %%
ti = res['tab_iso']
iso_order = ['baseline', 'rate_only', 'income_only', 'house_price_only', 'combined']
ia = ti[ti.contract == ARM].set_index('scenario').reindex(iso_order)
ifr = ti[ti.contract == FRM].set_index('scenario').reindex(iso_order)
att = pd.DataFrame({'ARM EL': ia.mean_loss, 'FRM EL': ifr.mean_loss, 'ARM − FRM': ia.mean_loss - ifr.mean_loss})
att['Gap vs baseline'] = att['ARM − FRM'] - att.loc['baseline', 'ARM − FRM']
att.loc['Interaction (combined − sum of singles)', 'Gap vs baseline'] = (
    att.loc['combined', 'Gap vs baseline']
    - att.loc[['rate_only', 'income_only', 'house_price_only'], 'Gap vs baseline'].sum())
save(att, 'attribution').style.format('${:,.0f}', na_rep='')

# %%
# DiD = (ARM − FRM)_stress − (ARM − FRM)_baseline, computed simulation by simulation
did_rows = {'combined (isolated-shock grid)': res['did']}
for s in order:
    if s != 'baseline':
        did_rows[s] = A.diff_in_diff(res['runs'], ARM, stress=s)
did = pd.DataFrame(did_rows).T
did['DiD as % of exposure'] = did['did'] / EXPOSURE
save(did, 'diff_in_diff').style.format({'did': '${:,.0f}', 'se': '${:,.0f}', 'ci_lo': '${:,.0f}',
                                        'ci_hi': '${:,.0f}', 'DiD as % of exposure': '{:.3%}'})

# %% [markdown]
# ## 8. Validation against the analytical benchmark (report §3.5 and §4.5)
# With a constant factor (ρ = 1), expected losses can be computed exactly from survival probabilities by Gauss–Hermite quadrature. The Monte Carlo estimate must match within its standard error. With σ = 0 the formula is exact.

# %%
def gh_check(contract, scenario, sigma, n_sims=N_SIMS):
    r = res['runs'][(contract, scenario)]
    sim = simulate(r.eta, r.loss_if_default, r.active, sigma, 1.0, n_sims, SEED, exposure=EXPOSURE)
    exact = analytic_expected_loss(r.eta, r.loss_if_default, r.active, sigma)
    mc, se = sim.losses.mean(), sim.losses.std(ddof=1) / np.sqrt(n_sims)
    return {'contract': contract, 'scenario': scenario, 'sigma': sigma, 'MC mean': mc, 'MC se': se,
            'Analytical': exact, 'z = (MC − exact)/se': (mc - exact) / se}

val = pd.DataFrame([gh_check(c, s, sg) for c, s in [(ARM, 'severe_reset'), (FRM, 'baseline')]
                    for sg in [0.0, hz.sigma]])
save(val, 'validation_gauss_hermite')
display(val.style.format({'sigma': '{:.2f}', 'MC mean': '${:,.0f}', 'MC se': '${:,.0f}',
                          'Analytical': '${:,.0f}', 'z = (MC − exact)/se': '{:+.2f}'}))
print('Pass if |z| < 2 in every row.')

# %%
# δ₂ check: target 10-year FRM default rate vs the simulated one (AR(1) factor, rho = hz.rho).
# δ₂ is solved with the constant-factor formula, so a small gap here is expected.
if calib2:
    print(f"Target 10-yr FRM default rate:     {calib2['target_cum_pd']:.3%}")
    print(f"Simulated, baseline FRM (AR(1)):   {frm.loc['baseline', 'cum_default_rate']:.3%}")

# %% [markdown]
# ## 9. Robustness (report §4.4–4.5)
# ### 9a. One-at-a-time sensitivity, severe-reset scenario (report Table 11)
# Intercept ±0.5, factor volatility 0 and doubled, payment-shock coefficient ×0.5 and ×1.5, loss severity ±10 pp. Note: `run_all` runs these with min(N_SIMS, 1,000) simulations.

# %%
sens_path = OUT / 'tables' / 'sensitivity.csv'
if sens_path.exists():
    sens = pd.read_csv(sens_path)
    w = sens.pivot_table(index=['param', 'value'], columns='contract', values='mean_loss')
    out = pd.DataFrame({'ARM loss rate': w[ARM] / EXPOSURE, 'FRM loss rate': w[FRM] / EXPOSURE,
                        'ARM − FRM ($)': w[ARM] - w[FRM], 'ARM / FRM': w[ARM] / w[FRM]})
    save(out, 'sensitivity_severe_reset')
    display(out.style.format({'ARM loss rate': '{:.2%}', 'FRM loss rate': '{:.2%}',
                              'ARM − FRM ($)': '${:,.0f}', 'ARM / FRM': '{:.2f}×'}))
else:
    print('No sensitivity table: run_all was called with quick=True.')

# %% [markdown]
# ### 9b. Alternative cap designs: moderate reset, severe reset, recovery (report §4.4, Table 10)

# %%
tc = res['tab_caps']
caps = tc.set_index(['scenario', 'contract'])[['loss_rate', 'cum_default_rate', 'VaR99', 'ES99',
                                                'first_reset_shock_mean', 'max_payment_vs_initial_mean']]
save(caps, 'cap_designs').style.format({'loss_rate': '{:.2%}', 'cum_default_rate': '{:.2%}',
                                        'VaR99': '${:,.0f}', 'ES99': '${:,.0f}',
                                        'first_reset_shock_mean': '{:.1%}',
                                        'max_payment_vs_initial_mean': '{:.1%}'})

# %% [markdown]
# ### 9c. Market pricing of the FRM (report §4.5)
# FRM priced at the ARM rate plus the HMDA FRM–ARM spread, instead of the same rate.

# %%
mk = pd.read_csv(OUT / 'tables' / 'market_coupon_grid.csv')
ma, mf = mk[mk.contract == ARM].set_index('scenario'), mk[mk.contract == FRM].set_index('scenario')
market = pd.DataFrame({'ARM loss rate': ma.loss_rate, 'FRM loss rate (market)': mf.loss_rate,
                       'ARM / FRM (market)': ma.mean_loss / mf.mean_loss,
                       'ARM / FRM (same rate)': (arm.mean_loss / frm.mean_loss).reindex(ma.index)})
save(market, 'market_priced_frm').style.format({'ARM loss rate': '{:.2%}', 'FRM loss rate (market)': '{:.2%}',
                                                'ARM / FRM (market)': '{:.2f}×', 'ARM / FRM (same rate)': '{:.2f}×'})

# %% [markdown]
# ### 9d. Optional: default level anchored at 0.5%/yr
# Not reported in the final report. It checks that the ARM/FRM ratios do not depend on the thin 2013 anchor (17 defaults). Set `RUN_PD_ROBUSTNESS = True` at the top to run it (separate output folder, sensitivities skipped).

# %%
if RUN_PD_ROBUSTNESS:
    res05 = pipeline.run_all('data/freddie', out_dir=OUT_DIR + '_pd05', public=public, est=est,
                             n_loans=N_LOANS, n_sims=N_SIMS, seed=SEED, quick=True, target_annual_pd=0.005)
    t5 = res05['tab']
    a5 = t5[t5.contract == ARM].set_index('scenario').reindex(order)
    f5 = t5[t5.contract == FRM].set_index('scenario').reindex(order)
    comp = pd.DataFrame({'ARM/FRM, 2013 anchor': arm.mean_loss / frm.mean_loss,
                         'ARM/FRM, 0.5%/yr anchor': a5.mean_loss / f5.mean_loss,
                         'FRM PD, 0.5%/yr anchor': f5.cum_default_rate})
    display(save(comp, 'robustness_pd_anchor_05').round(3))
else:
    print('Skipped (RUN_PD_ROBUSTNESS = False)')

# %% [markdown]
# ## 10. Modelling assumptions (report §3.2 and §5)
# Read from `armrisk/config.py`, so the table always matches what was run.

# %%
c, ci = ARM_5_1, CostAssumptions()
table_z = pd.Series({
    'ARM index and margin': f'30-day avg SOFR + {c.margin:.2%}',
    'Caps (first/periodic/lifetime)': f'{c.first_cap:.0%}/{c.periodic_cap:.0%}/{c.lifetime_cap:.0%}'
                                      + (' (both directions)' if c.symmetric_caps else ''),
    'Floor': 'margin' if c.floor is None else f'{c.floor:.2%}',
    'Lookback / rounding': f'{c.lookback_months} months / nearest {c.rounding:.3%}',
    'Fixed period / reset frequency': f'{c.fixed_months} months / every {c.reset_every} months',
    'Taxes and insurance': f'{ci.tax_ins_rate:.1%} of home value per year',
    'Non-housing debt': 'Backed out from HMDA DTI, floored at zero, constant',
    'Credit score': 'Drawn from the Freddie Mac ARM FICO distribution',
    'Prepayment': 'Not modelled: exit only by default or maturity',
    'Macroeconomic paths': 'Common to all borrowers, deterministic within a scenario',
    'Fed scenarios': 'SOFR moves with the 3-month T-bill; income −2% per pp of unemployment',
    'Default level': f'Anchored to the realised default rate of the {CALIB_VINTAGE} vintage',
    'Losses': 'Undiscounted; exposure = balance at default',
    'Simulations / seed': f'{N_SIMS:,} / {SEED} (common random numbers)',
}, name='Assumption')
save(table_z.to_frame(), 'table_Z_assumptions')

# %% [markdown]
# ## 11. Figures
# Also saved as PNG in `OUT_DIR/figures/`.

# %%
for name, fig in res['figs'].items():
    if fig is not None:
        print(name); display(fig)

# %%
print('Report tables written:')
for p in sorted(REP.glob('*.csv')):
    print('  ', p)

