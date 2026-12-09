"""Borrower portfolio built from HMDA, and the covariate arrays used by the hazard.

Each sampled HMDA 5-year-ARM borrower is given two matched contracts (ARM and 30y
FRM) with the same balance, home value, income, other debts and macro path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ContractTerms, CostAssumptions
from .engine import CashFlows, annuity_payment, run_contract
from .scenarios import MacroPath


@dataclass
class Portfolio:
    balance: np.ndarray
    value: np.ndarray
    income: np.ndarray        # annual gross
    dti0: np.ndarray          # HMDA back-end DTI at origination
    rate_arm: np.ndarray      # observed HMDA ARM note rate
    fico_c: np.ndarray        # (FICO-740)/50, drawn from Freddie ARM distribution
    state: np.ndarray
    other_debt: np.ndarray    # monthly non-housing debt payments (derived)
    tax_ins_rate: float
    frm_spread: float         # FRM rate - ARM rate from the same HMDA data

    @property
    def n(self) -> int:
        return len(self.balance)

    @property
    def ltv0(self) -> np.ndarray:
        return self.balance / self.value

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"balance": self.balance, "value": self.value, "income": self.income,
                             "dti0": self.dti0, "ltv0": self.ltv0, "rate_arm": self.rate_arm,
                             "fico_c": self.fico_c, "state": self.state})

    def initial_coupons(self, mode: str = "same") -> tuple[np.ndarray, np.ndarray]:
        """(ARM c0, FRM c0). 'same': identical coupons (isolates reset mechanics).
        'market': FRM = ARM + HMDA-observed spread (adds the initial-rate discount)."""
        if mode == "same":
            return self.rate_arm, self.rate_arm
        return self.rate_arm, self.rate_arm + self.frm_spread


def frm_arm_spread(hmda_df: pd.DataFrame) -> float:
    """Median FRM30 rate minus median 5-year ARM rate, matched by state and year."""
    g = hmda_df[hmda_df["product"].isin(["FRM30", "ARM5"])].groupby(["year", "state", "product"])["rate"].median()
    w = g.unstack("product").dropna()
    return float((w["FRM30"] - w["ARM5"]).median()) if len(w) else 0.0


def build_portfolio(hmda_df: pd.DataFrame, n: int = 1000, seed: int = 772,
                    fico_values: np.ndarray | None = None,
                    costs: CostAssumptions = CostAssumptions(),
                    weights: pd.Series | None = None) -> Portfolio:
    """Sample n real 5-year-ARM borrowers from cleaned HMDA data."""
    arms = hmda_df[hmda_df["product"].eq("ARM5")].reset_index(drop=True)
    if len(arms) < n:
        raise ValueError(f"Only {len(arms)} HMDA 5-year ARMs available; add states/years.")
    s = arms.sample(n, random_state=seed, weights=weights).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if fico_values is not None and len(fico_values):
        fico = rng.choice(np.asarray(fico_values, float), size=n, replace=True)
        fico_c = (fico - 740.0) / 50.0
    else:
        fico_c = np.zeros(n)
    bal, val, inc, dti = (s["loan_amount"].values.astype(float), s["property_value"].values.astype(float),
                          s["income"].values.astype(float), s["dti"].values.astype(float))
    p0 = annuity_payment(bal, s["rate"].values / 12, 360)
    housing0 = p0 + costs.tax_ins_rate * val / 12
    other = np.maximum(dti * inc / 12 - housing0, 0.0)
    return Portfolio(bal, val, inc, dti, s["rate"].values.astype(float), fico_c,
                     s["state"].values, other, costs.tax_ins_rate, frm_arm_spread(hmda_df))


def synthetic_grid(n: int = 1000, seed: int = 772, rate: float = 0.06) -> Portfolio:
    """Proposal's original 3x3 LTV/DTI grid. Kept ONLY for tests and as a comparison."""
    rng = np.random.default_rng(seed)
    ltv = rng.choice([0.60, 0.80, 0.95], n)
    dti = rng.choice([0.25, 0.35, 0.45], n)
    bal = rng.uniform(200_000, 600_000, n)
    val = bal / ltv
    p0 = annuity_payment(bal, rate / 12, 360)
    housing = p0 + 0.015 * val / 12
    # income such that housing alone is 80% of total debt service
    income = housing / (0.8 * dti) * 12
    other = dti * income / 12 - housing
    return Portfolio(bal, val, income, dti, np.full(n, rate), np.zeros(n),
                     np.array(["XX"] * n), other, 0.015, 0.005)


def covariates(pf: Portfolio, cf: CashFlows, macro: MacroPath, age0: float = 0.0,
               seed: int = 772) -> dict:
    """All hazard covariates as (N, T) arrays for payment months 1..T."""
    N, T = cf.payment.shape
    t = np.arange(1, T + 1)
    value_t = pf.value[:, None] * macro.hpi_ratio[None, 1:T + 1]
    mtmltv = cf.bal_open / value_t
    pay_ratio = cf.payment / cf.payment[:, :1] - 1.0

    inc_m = pf.income[:, None] / 12 * macro.income_mult[None, 1:T + 1]
    job = np.zeros((N, T))
    if macro.job_loss_frac > 0:
        hit = np.random.default_rng([seed, 99]).random(N) < macro.job_loss_frac  # fixed set
        win = (t >= macro.job_loss_start) & (t < macro.job_loss_start + macro.job_loss_months)
        job[np.ix_(hit, win)] = 1.0
        inc_m = inc_m * (1 - macro.job_loss_size * job)
    tax_ins = pf.tax_ins_rate * value_t / 12
    dti_t = (cf.payment + tax_ins + pf.other_debt[:, None]) / inc_m
    age = (age0 + t) / 12.0
    ones = np.ones((N, T))
    return {
        "dti0": pf.dti0[:, None] * ones,
        "dti_t": dti_t,
        "dti_dev": dti_t - 0.35,
        "pay_ratio": pay_ratio,
        "pay_up": np.maximum(pay_ratio, 0.0),
        "pay_down": np.minimum(pay_ratio, 0.0),
        "mtmltv": mtmltv,
        "neg_eq": np.maximum(mtmltv - 1.0, 0.0),
        "d_unemp": macro.d_unemp[None, 1:T + 1] * ones,
        "fico_c": pf.fico_c[:, None] * ones,
        "age_yrs": age[None, :] * ones,
        "age_yrs2": (age ** 2)[None, :] * ones,
        "job_loss": job,
        "value_t": value_t,
    }


def run_cashflows(pf: Portfolio, terms: ContractTerms, macro: MacroPath, c0: np.ndarray) -> CashFlows:
    return run_contract(terms, pf.balance, c0, macro.index, macro.horizon)
