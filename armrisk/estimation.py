"""Estimate the default hazard, LGD, and systematic factor from Freddie Mac loan histories.

Default definition (first occurrence): 90+ days delinquent, REO acquisition, or a
credit-related zero balance (02 third-party sale, 03 short sale/charge-off,
09 REO disposition). Voluntary payoff (01) and other exits censor the loan.

Covariates (built identically in the simulation, see portfolio.covariates):
    dti0      original back-end DTI (decimal)
    pay_ratio current scheduled P&I / original P&I - 1   (the reset payment shock)
    mtmltv    mark-to-market LTV = UPB / (orig value * state HPI_t / HPI_orig)
    neg_eq    max(mtmltv - 1, 0)
    d_unemp   state unemployment rate change since origination (percentage points)
    fico_c    (FICO - 740) / 50
    age_yrs, age_yrs2   loan age in years and its square
Covariates enter with a lag (default 3 months): D90 in month t reflects missed
payments that began around t-3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .credit import HazardModel, LGDModel, logit
from .engine import annuity_payment

HAZARD_VARS = ["dti0", "pay_ratio", "mtmltv", "neg_eq", "d_unemp", "fico_c", "age_yrs", "age_yrs2"]
# Asymmetric version (default in the pipeline): payment increases and decreases get separate
# coefficients. In the Freddie ARM data most resets after 2008 were DOWNWARD, while the stress
# scenarios push payments UP, so a single slope would be learned mostly from payment cuts.
HAZARD_VARS_ASYM = ["dti0", "pay_up", "pay_down", "mtmltv", "neg_eq", "d_unemp", "fico_c",
                    "age_yrs", "age_yrs2"]
CREDIT_ZB = {"02", "03", "09"}


def _scheduled_balance(upb0, rate_pct, term, age):
    j = rate_pct / 1200.0
    pay = annuity_payment(upb0, j, term)
    g = (1 + j) ** age
    with np.errstate(invalid="ignore"):
        bal = np.where(np.abs(j) > 1e-12, upb0 * g - pay * (g - 1) / np.where(j == 0, 1, j),
                       upb0 - pay * age)
    return np.maximum(bal, 0)


def _lookup(panel: pd.DataFrame, states: pd.Series, periods: pd.Series) -> np.ndarray:
    """Vectorised lookup of state x month values from a wide monthly panel."""
    p = panel.stack()
    p.index = p.index.set_names(["period", "state"])
    key = pd.MultiIndex.from_arrays([periods.values, states.values], names=["period", "state"])
    return p.reindex(key).to_numpy(dtype=float)


def build_panel(orig: pd.DataFrame, perf: pd.DataFrame, hpi: pd.DataFrame,
                unemp: pd.DataFrame, lag: int = 3) -> pd.DataFrame:
    """Loan-month panel with default indicator and lagged covariates."""
    o = orig[["loan_id", "fico", "dti", "orig_upb", "ltv", "orig_rate", "orig_term",
              "state", "first_pay", "is_arm"]].copy()
    o["orig_month"] = o["first_pay"] - 1
    o["value0"] = o["orig_upb"] / (o["ltv"] / 100.0)
    o["pay0"] = annuity_payment(o.orig_upb.values, o.orig_rate.values / 1200, o.orig_term.values)

    d = perf.merge(o, on="loan_id", how="inner").sort_values(["loan_id", "period"])
    d = d.drop_duplicates(["loan_id", "period"], keep="last").reset_index(drop=True)

    # default event: first D90+ / REO / credit zero balance
    ev = (d["dlq"].ge(3) | d["zb_code"].isin(CREDIT_ZB))
    d["default"] = ev.astype(int)
    first_ev = d["default"].groupby(d["loan_id"]).cumsum()
    prior = first_ev - d["default"]
    d = d[prior.eq(0)].copy()                       # keep rows up to and incl. first event
    d = d[~(d["zb_code"].ne("") & d["default"].eq(0))]  # drop non-credit exit records

    # balances: Freddie masks/zeros early-month UPB in some files -> scheduled balance
    sched = _scheduled_balance(d.orig_upb.values, d.orig_rate.values, d.orig_term.values,
                               d.loan_age.fillna(0).values)
    upb = d["cur_upb"].where(d["cur_upb"].gt(0), sched)
    rem = d["rem_months"].where(d["rem_months"].gt(0), d.orig_term - d.loan_age)
    rate = d["cur_rate"].where(d["cur_rate"].gt(0), d["orig_rate"])

    pay_t = annuity_payment(upb.values, rate.values / 1200, rem.values)
    d["pay_ratio"] = pay_t / d["pay0"].values - 1.0
    d["rate_chg"] = (rate - d["orig_rate"]) / 100.0

    hpi_t = _lookup(hpi, d["state"], d["period"])
    hpi_0 = _lookup(hpi, d["state"], d["orig_month"])
    d["value_t"] = d["value0"] * hpi_t / hpi_0
    d["mtmltv"] = upb.values / d["value_t"]
    d["neg_eq"] = np.maximum(d["mtmltv"] - 1.0, 0.0)
    d["d_unemp"] = _lookup(unemp, d["state"], d["period"]) - _lookup(unemp, d["state"], d["orig_month"])
    d["dti0"] = d["dti"] / 100.0
    d["fico_c"] = (d["fico"] - 740.0) / 50.0
    d["age_yrs"] = d["loan_age"] / 12.0
    d["age_yrs2"] = d["age_yrs"] ** 2
    d["upb"] = upb.values

    d["pay_up"] = np.maximum(d["pay_ratio"], 0.0)
    d["pay_down"] = np.minimum(d["pay_ratio"], 0.0)
    lagged = ["pay_ratio", "pay_up", "pay_down", "rate_chg", "mtmltv", "neg_eq", "d_unemp"]
    if lag > 0:
        g = d.groupby("loan_id", sort=False)
        for c in lagged:
            d[c] = g[c].shift(lag)
    d = d.dropna(subset=sorted(set(HAZARD_VARS) | set(HAZARD_VARS_ASYM)))
    return d.reset_index(drop=True)


def fit_hazard(panel: pd.DataFrame, variables=HAZARD_VARS, max_rows: int = 4_000_000,
               seed: int = 772):
    """Pooled discrete-time logit. Returns (HazardModel, statsmodels result, panel with 'p_hat')."""
    import statsmodels.api as sm

    df = panel
    if len(df) > max_rows:   # subsample loans, not rows
        ids = df["loan_id"].drop_duplicates().sample(frac=max_rows / len(df), random_state=seed)
        df = df[df["loan_id"].isin(ids)]
    const_cols = [v for v in variables if df[v].std() < 1e-12]
    if const_cols:
        print(f"   warning: dropping constant covariates {const_cols} (no variation in sample)")
        variables = [v for v in variables if v not in const_cols]
    X = sm.add_constant(df[variables].astype(float))
    res = sm.Logit(df["default"].astype(float), X).fit(disp=False, maxiter=200)
    df = df.assign(p_hat=res.predict(X))
    sigma, rho, by_period = estimate_systematic(df)
    model = HazardModel(float(res.params["const"]),
                        {v: float(res.params[v]) for v in variables},
                        sigma=sigma, rho=rho, source="Freddie Mac logit",
                        notes={"n_obs": int(res.nobs), "n_defaults": int(df["default"].sum()),
                               "pseudo_r2": float(res.prsquared), "auc": auc(df["default"], df["p_hat"]),
                               "by_period": by_period})
    return model, res, df


def calibrate_intercept(model: HazardModel, fitted: pd.DataFrame, mask) -> tuple[HazardModel, dict]:
    """Shift the intercept so that, on the rows selected by ``mask`` (e.g. a benchmark
    vintage), the mean predicted monthly default probability equals the realised rate.

    Slopes (DTI, payment shock, negative equity, ...) are unchanged; only the LEVEL moves.
    Used because the estimation sample is dominated by 2004-06 loans that went straight
    into the 2008 crisis, so part of the crisis sits in the intercept.
    """
    from scipy.optimize import brentq
    sub = fitted[np.asarray(mask)]
    target = float(sub["default"].mean())
    eta = logit(sub["p_hat"].values)
    f = lambda s: float(np.mean(1 / (1 + np.exp(-(eta + s))))) - target
    shift = brentq(f, -10, 10)
    new = HazardModel(model.intercept + shift, dict(model.coefs), model.sigma, model.rho,
                      model.source + " (calibrated)", dict(model.notes))
    info = {"rows": int(len(sub)), "defaults": int(sub["default"].sum()),
            "realised_monthly_rate": target, "predicted_before": float(sub["p_hat"].mean()),
            "intercept_shift": float(shift),
            "annualised_realised": float(1 - (1 - target) ** 12)}
    new.notes["calibration"] = info
    return new, info


def estimate_systematic(df: pd.DataFrame, min_defaults: int = 5):
    """Systematic factor from period-level deviations: logit(realised) - logit(predicted).

    sigma^2 = var(deviation) - mean sampling variance  (binomial noise removed)
    rho     = lag-1 autocorrelation of the deviation series
    """
    g = df.groupby("period").agg(n=("default", "size"), d=("default", "sum"), p=("p_hat", "mean"))
    g = g[g["d"] >= min_defaults].sort_index()
    if len(g) < 12:
        return 0.3, 0.9, g      # not enough history: fall back to assumption
    obs = g["d"] / g["n"]
    g["dev"] = logit(obs.values) - logit(g["p"].values)
    samp_var = 1.0 / (g["n"] * obs * (1 - obs))
    sigma2 = max(np.var(g["dev"], ddof=1) - samp_var.mean(), 0.0)
    rho = float(pd.Series(g["dev"].values).autocorr(lag=1))
    return float(np.sqrt(sigma2)), float(np.clip(rho, 0.0, 0.99)), g


def auc(y, p) -> float:
    y = np.asarray(y)
    r = pd.Series(np.asarray(p)).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def odds_ratio_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "se": res.bse, "p_value": res.pvalues,
                      "odds_ratio": np.exp(res.params),
                      "or_lo": np.exp(ci[0]), "or_hi": np.exp(ci[1])})
    return t


# ----------------------------------------------------------------------------- LGD
def loss_records(perf: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per loan with a credit zero-balance and reported actual loss."""
    z = perf[perf["zb_code"].isin(CREDIT_ZB) & perf["actual_loss"].notna()]
    z = z.sort_values("period").drop_duplicates("loan_id", keep="last")
    last_upb = (perf[perf["cur_upb"] > 0].sort_values("period")
                .drop_duplicates("loan_id", keep="last").set_index("loan_id")["cur_upb"])
    z = z.set_index("loan_id")
    if "zb_removal_upb" in z:
        ead = z["zb_removal_upb"].where(z["zb_removal_upb"] > 0)
    else:
        ead = pd.Series(np.nan, index=z.index)
    ead = ead.fillna(last_upb.reindex(z.index))
    loss = z["actual_loss"]
    if loss.median() < 0:          # Freddie reports losses as negative numbers
        loss = -loss
    out = pd.DataFrame({"ead": ead, "loss": loss, "zb_code": z["zb_code"]})
    out["severity"] = out["loss"] / out["ead"]
    at_def = panel[panel["default"].eq(1)].set_index("loan_id")
    out["mtmltv_def"] = (at_def["upb"] / at_def["value_t"]).reindex(out.index)
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out[(out["ead"] > 0) & out["severity"].between(-0.5, 2.0)]


def fit_lgd(records: pd.DataFrame) -> tuple[LGDModel, dict]:
    """OLS severity ~ MTM-LTV at default, clipped to [0, 1]."""
    x = records["mtmltv_def"].clip(0, 2).values
    y = records["severity"].values
    A = np.column_stack([np.ones_like(x), x])
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (a + b * x)
    stats = {"n": len(y), "mean_severity": float(y.mean()), "median_severity": float(np.median(y)),
             "a": float(a), "b": float(b), "resid_sd": float(resid.std()),
             "r2": float(1 - resid.var() / y.var()) if y.var() > 0 else np.nan}
    return LGDModel(a=float(a), b=float(b), source="Freddie Mac actual losses"), stats
