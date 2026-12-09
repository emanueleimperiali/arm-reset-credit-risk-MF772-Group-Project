"""Experiments: scenario grid, ARM vs FRM, cap designs, segments, sensitivities."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import CAP_DESIGNS, FIXED_30, ContractTerms, CostAssumptions, SimSettings
from .credit import HazardModel, LGDModel, SimResult, lag_array, paired_difference, simulate
from .engine import CashFlows, reset_months
from .portfolio import Portfolio, covariates, run_cashflows
from .scenarios import MacroPath

LAGGED = {"pay_ratio", "pay_up", "pay_down", "mtmltv", "neg_eq", "d_unemp", "dti_t", "dti_dev", "job_loss", "rate_chg"}


@dataclass
class Run:
    contract: str
    scenario: str
    cf: CashFlows
    X: dict
    sim: SimResult
    eta: np.ndarray
    loss_if_default: np.ndarray
    active: np.ndarray


def run_one(pf: Portfolio, terms: ContractTerms, macro: MacroPath, hazard: HazardModel,
            lgd: LGDModel, st: SimSettings, c0: np.ndarray) -> Run:
    cf = run_cashflows(pf, terms, macro, c0)
    X = covariates(pf, cf, macro, seed=st.seed)
    Xl = {k: (lag_array(v, st.hazard_lag_months) if k in LAGGED else v) for k, v in X.items()}
    eta = hazard.linear_predictor(Xl)
    loss = cf.bal_open * lgd(cf.bal_open, X["value_t"])
    active = cf.bal_open > 0
    sim = simulate(eta, loss, active, hazard.sigma, hazard.rho, st.n_sims, st.seed,
                   exposure=float(pf.balance.sum()))
    return Run(terms.name, macro.name, cf, X, sim, eta, loss, active)


def descriptives(run: Run, costs: CostAssumptions = CostAssumptions(), terms: ContractTerms | None = None) -> dict:
    """Affordability/collateral measures that do NOT depend on the default model."""
    X, cf = run.X, run.cf
    out = {"contract": run.contract, "scenario": run.scenario}
    act = run.active
    for th in costs.dti_thresholds:
        above = (X["dti_t"] > th) & act
        out[f"share_ever_dti>{int(th*100)}"] = above.any(axis=1).mean()
        out[f"avg_months_dti>{int(th*100)}"] = above.sum(axis=1).mean()
    out["share_ever_neg_equity"] = ((X["mtmltv"] > 1) & act).any(axis=1).mean()
    out["max_avg_dti"] = np.nanmean(np.where(act, X["dti_t"], np.nan), axis=0).max()
    if terms is not None and terms.is_arm:
        r = reset_months(terms, cf.horizon)
        if len(r):
            shock = cf.reset_shock(int(r[0]))
            out["first_reset_shock_mean"] = shock.mean()
            out["first_reset_shock_p90"] = np.quantile(shock, 0.9)
        out["max_payment_vs_initial_mean"] = (cf.payment.max(axis=1) / cf.payment[:, 0] - 1).mean()
    out["balance_at_horizon"] = cf.bal_close[:, -1].sum()
    return out


def scenario_grid(pf: Portfolio, contracts: list[ContractTerms], scenarios: dict[str, MacroPath],
                  hazard: HazardModel, lgd: LGDModel, st: SimSettings,
                  coupon_mode: str = "same", verbose: bool = True):
    """Run all contract x scenario combinations. Returns (summary table, dict of runs)."""
    c_arm, c_frm = pf.initial_coupons(coupon_mode)
    runs, rows = {}, []
    for sname, macro in scenarios.items():
        for terms in contracts:
            c0 = c_arm if terms.is_arm else c_frm
            r = run_one(pf, terms, macro, hazard, lgd, st, c0)
            runs[(terms.name, sname)] = r
            row = {**descriptives(r, terms=terms), **r.sim.summary(st.alphas)}
            rows.append(row)
            if verbose:
                print(f"  {sname:<22} {terms.name:<16} EL={row['mean_loss']:>12,.0f}  "
                      f"PD={row['cum_default_rate']:.2%}  VaR99={row['VaR99']:>12,.0f}")
    return pd.DataFrame(rows), runs


def arm_vs_frm(runs: dict, arm: str, frm: str = FIXED_30.name) -> pd.DataFrame:
    """Paired (common-random-number) loss differences ARM - FRM per scenario."""
    rows = []
    for s in sorted({k[1] for k in runs}):
        if (arm, s) in runs and (frm, s) in runs:
            rows.append({"scenario": s, **paired_difference(runs[(arm, s)].sim, runs[(frm, s)].sim)})
    return pd.DataFrame(rows).set_index("scenario")


def diff_in_diff(runs: dict, arm: str, frm: str = FIXED_30.name, stress: str = "joint_downturn",
                 base: str = "baseline") -> dict:
    """(ARM stress - ARM base) - (FRM stress - FRM base), paired by simulation."""
    d = ((runs[(arm, stress)].sim.losses - runs[(arm, base)].sim.losses)
         - (runs[(frm, stress)].sim.losses - runs[(frm, base)].sim.losses))
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"did": d.mean(), "se": se, "ci_lo": d.mean() - 1.96 * se, "ci_hi": d.mean() + 1.96 * se}


def cap_contracts(base: ContractTerms) -> list[ContractTerms]:
    return [base.with_caps(*caps) for caps in CAP_DESIGNS.values()]


def segment_table(run: Run, pf: Portfolio,
                  dti_bins=(0, 0.30, 0.36, 0.43, 0.50, 1.0),
                  ltv_bins=(0, 0.60, 0.80, 0.90, 0.95, 1.10)) -> pd.DataFrame:
    """Expected loss rate (% of initial balance) by origination DTI x LTV bucket."""
    df = pd.DataFrame({"dti": pd.cut(pf.dti0, dti_bins), "ltv": pd.cut(pf.ltv0, ltv_bins),
                       "el": run.sim.loan_el, "bal": pf.balance})
    g = df.groupby(["dti", "ltv"], observed=False).agg(el=("el", "sum"), bal=("bal", "sum"), n=("el", "size"))
    g["loss_rate"] = g["el"] / g["bal"]
    return g


def sensitivity(pf: Portfolio, terms_list: list[ContractTerms], macro: MacroPath,
                base_hazard: HazardModel, base_lgd: LGDModel, st: SimSettings,
                param: str, values: list, coupon_mode: str = "same") -> pd.DataFrame:
    """One-at-a-time sensitivity of mean loss and VaR99 to a parameter.

    param: 'intercept_shift' (logit units), 'sigma', 'coef:<name>' (multiplier),
           'lgd_haircut', 'lgd_shift'.
    """
    rows = []
    c_arm, c_frm = pf.initial_coupons(coupon_mode)
    for v in values:
        hz, lg = base_hazard, base_lgd
        if param == "intercept_shift":
            hz = replace(hz, intercept=hz.intercept + v)
        elif param == "sigma":
            hz = replace(hz, sigma=v)
        elif param.startswith("coef:"):
            k = param.split(":", 1)[1]
            if k not in hz.coefs:
                print(f"  sensitivity: '{k}' is not in the hazard model ({list(hz.coefs)}); skipped")
                return pd.DataFrame()
            hz = replace(hz, coefs={**hz.coefs, k: hz.coefs[k] * v})
        elif param == "lgd_haircut":
            lg = LGDModel.haircut_model(v)
        elif param == "lgd_shift":
            lg = replace(lg, a=lg.a + v)
        for terms in terms_list:
            r = run_one(pf, terms, macro, hz, lg, st, c_arm if terms.is_arm else c_frm)
            rows.append({"param": param, "value": v, "contract": terms.name,
                         **r.sim.summary(st.alphas)})
    return pd.DataFrame(rows)
