"""Default hazard, loss given default, and portfolio Monte Carlo.

Hazard: monthly probability that an active loan becomes seriously delinquent (90+
days, the default definition used in estimation), as a logistic function of
covariates:

    pD(i,t) = logistic( a + sum_k b_k x_k(i, t-lag) + Z_s(t) )

Z_s(t) is a systematic (common) factor shared by all loans in simulation s. It is
what makes portfolio losses fat-tailed: without it, 1,000 independent defaults
average out and VaR collapses onto the mean. Z follows a stationary AR(1) with
standard deviation sigma and monthly persistence rho, both estimated from the
Freddie Mac data (period-level deviations of realised vs predicted defaults).

Losses: Loss = EAD * LGD, EAD = opening balance in the default month, LGD a
function of mark-to-market LTV (estimated from Freddie Mac actual-loss records,
or the proposal's haircut formula as a fallback).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SimSettings


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def monthly_from_annual(q):
    return 1.0 - (1.0 - q) ** (1.0 / 12.0)


# ----------------------------------------------------------------------------- hazard
@dataclass
class HazardModel:
    intercept: float
    coefs: dict                         # covariate name -> coefficient
    sigma: float = 0.0                  # systematic factor sd (logit units)
    rho: float = 0.9                    # monthly AR(1) persistence of the factor
    source: str = "assumed"
    notes: dict = field(default_factory=dict)

    @property
    def variables(self):
        return list(self.coefs)

    def linear_predictor(self, X: dict) -> np.ndarray:
        """X maps covariate name -> array (all same shape)."""
        missing = [k for k in self.coefs if k not in X]
        if missing:
            raise KeyError(f"Covariates missing for hazard: {missing}")
        eta = self.intercept
        for k, b in self.coefs.items():
            eta = eta + b * X[k]
        return np.asarray(eta, dtype=float)

    def with_overlay(self, **extra) -> "HazardModel":
        """Add assumed terms (e.g. job_loss) on top of an estimated model."""
        c = dict(self.coefs)
        c.update(extra)
        return HazardModel(self.intercept, c, self.sigma, self.rho,
                           self.source + "+overlay", dict(self.notes, overlay=extra))

    @classmethod
    def assumed(cls, q_annual: float = 0.01, or_dti_10pp: float = 1.5,
                or_negeq_10pp: float = 1.5, or_job_loss: float = 3.0,
                sigma: float = 0.3, rho: float = 0.9) -> "HazardModel":
        """Proposal Section 4 model: odds multipliers per 10 pp of DTI / negative equity.

        Intercept calibrated so the unstressed annual default probability is q at
        reference covariates (DTI = 35%, no negative equity, employed).
        """
        p0 = monthly_from_annual(q_annual)
        return cls(float(logit(p0)),
                   {"dti_dev": np.log(or_dti_10pp) / 0.10,
                    "neg_eq": np.log(or_negeq_10pp) / 0.10,
                    "job_loss": np.log(or_job_loss)},
                   sigma=sigma, rho=rho, source="assumed",
                   notes={"q_annual": q_annual})


# ----------------------------------------------------------------------------- LGD
@dataclass
class LGDModel:
    """LGD = clip(a + b * MTM-LTV, lo, hi). Fallback: proposal haircut formula."""

    a: float = 0.0
    b: float = 0.0
    lo: float = 0.0
    hi: float = 1.0
    haircut: float | None = None        # if set, use haircut formula instead
    source: str = "assumed"

    def __call__(self, ead, home_value):
        ead = np.asarray(ead, float)
        hv = np.asarray(home_value, float)
        if self.haircut is not None:
            rec = np.minimum(ead, np.maximum((1 - self.haircut) * hv, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(ead > 0, (ead - rec) / ead, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ltv = np.where(hv > 0, ead / hv, 9.99)
        return np.clip(self.a + self.b * ltv, self.lo, self.hi)

    @classmethod
    def haircut_model(cls, h: float = 0.2) -> "LGDModel":
        return cls(haircut=h, source=f"haircut {h:.0%}")


# ----------------------------------------------------------------------------- simulation
def lag_array(x: np.ndarray, lag: int) -> np.ndarray:
    """Shift (N, T) array right by ``lag`` months, padding with the first column."""
    if lag <= 0:
        return x
    return np.concatenate([np.repeat(x[:, :1], lag, axis=1), x[:, :-lag]], axis=1)


def systematic_paths(n_sims: int, horizon: int, sigma: float, rho: float, seed: int) -> np.ndarray:
    """Stationary AR(1) factor, shape (S, T). Same seed -> same paths (common random numbers)."""
    rng = np.random.default_rng([seed, 1])
    eps = rng.standard_normal((n_sims, horizon))
    z = np.empty_like(eps)
    z[:, 0] = eps[:, 0]
    k = np.sqrt(max(1 - rho ** 2, 0.0))
    for t in range(1, horizon):
        z[:, t] = rho * z[:, t - 1] + k * eps[:, t]
    return sigma * z


@dataclass
class SimResult:
    losses: np.ndarray            # (S,) undiscounted portfolio loss per simulation
    n_defaults: np.ndarray        # (S,)
    loan_el: np.ndarray           # (N,) mean loss per loan across simulations
    loan_pd: np.ndarray           # (N,) default frequency per loan
    default_month_hist: np.ndarray  # (T,) number of defaults by month, summed over sims
    exposure: float               # initial portfolio balance

    def summary(self, alphas=(0.95, 0.99)) -> dict:
        L = self.losses
        S = len(L)
        out = {"mean_loss": L.mean(), "mc_se": L.std(ddof=1) / np.sqrt(S),
               "loss_rate": L.mean() / self.exposure,
               "cum_default_rate": self.n_defaults.mean() / len(self.loan_pd)}
        for a in alphas:
            v = np.quantile(L, a)
            out[f"VaR{int(a*100)}"] = v
            out[f"ES{int(a*100)}"] = L[L >= v].mean()
        return out


def simulate(eta: np.ndarray, loss_if_default: np.ndarray, active: np.ndarray,
             sigma: float, rho: float, n_sims: int, seed: int,
             exposure: float, batch: int = 500) -> SimResult:
    """Monte Carlo of first default per loan.

    eta : (N, T) deterministic part of the logit hazard (already lagged).
    loss_if_default : (N, T) loss if loan defaults in month t.
    active : (N, T) bool, loan still outstanding (balance > 0) at start of month.

    Uniform draws are generated from (seed, sim-batch, month) so two portfolios run with
    the same seed share identical random numbers (common random numbers): their
    paired loss difference has much lower variance than two independent runs.
    """
    N, T = eta.shape
    Z = systematic_paths(n_sims, T, sigma, rho, seed)
    losses = np.zeros(n_sims)
    ndef = np.zeros(n_sims)
    loan_loss = np.zeros(N)
    loan_def = np.zeros(N)
    month_hist = np.zeros(T)
    for b0 in range(0, n_sims, batch):
        b1 = min(b0 + batch, n_sims)
        alive = np.ones((b1 - b0, N), dtype=bool)
        for t in range(T):
            rng = np.random.default_rng([seed, 2, b0, t])
            u = rng.random((b1 - b0, N))
            p = logistic(eta[None, :, t] + Z[b0:b1, t, None])
            d = alive & active[None, :, t] & (u < p)
            if d.any():
                lt = loss_if_default[:, t]
                losses[b0:b1] += d @ lt
                ndef[b0:b1] += d.sum(axis=1)
                loan_loss += d.T @ np.ones(b1 - b0) * lt
                loan_def += d.sum(axis=0)
                month_hist[t] += d.sum()
                alive &= ~d
    return SimResult(losses, ndef, loan_loss / n_sims, loan_def / n_sims, month_hist, exposure)


def analytic_expected_loss(eta, loss_if_default, active, sigma: float, n_nodes: int = 40):
    """E[loss] when the systematic factor is a single constant N(0, sigma^2) shock
    (rho = 1), by Gauss-Hermite quadrature. With sigma = 0 it is exact:
        EL = sum_{i,t} S(i,t-1) pD(i,t) Loss(i,t).
    Used to validate the Monte Carlo."""
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    if sigma == 0:
        x, w = np.array([0.0]), np.array([1.0])
    total = 0.0
    for xi, wi in zip(x, w):
        p = logistic(eta + sigma * xi) * active
        surv = np.cumprod(1 - p, axis=1)
        surv_prev = np.concatenate([np.ones((p.shape[0], 1)), surv[:, :-1]], axis=1)
        total += wi * (surv_prev * p * loss_if_default).sum()
    return total


def paired_difference(a: SimResult, b: SimResult) -> dict:
    """Mean and 95% CI of loss difference a - b, paired by simulation (CRN)."""
    d = a.losses - b.losses
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"diff_mean": d.mean(), "diff_se": se,
            "ci_lo": d.mean() - 1.96 * se, "ci_hi": d.mean() + 1.96 * se}


def bootstrap_tail_ci(losses: np.ndarray, alpha: float = 0.99, n_boot: int = 1000,
                      seed: int = 0) -> dict:
    """Bootstrap CI for VaR/ES, resampling independent simulation runs (not loans)."""
    rng = np.random.default_rng(seed)
    S = len(losses)
    v, e = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        s = losses[rng.integers(0, S, S)]
        v[k] = np.quantile(s, alpha)
        e[k] = s[s >= v[k]].mean()
    return {"VaR_ci": tuple(np.quantile(v, [0.025, 0.975])),
            "ES_ci": tuple(np.quantile(e, [0.025, 0.975]))}
