"""Contract terms and model settings.

Every number here is either (a) taken from data at run time, or (b) an explicit,
labelled ASSUMPTION that the report must state. Keep it that way.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ContractTerms:
    """A fully amortizing mortgage contract.

    Rates are decimals (0.065 = 6.5%). Caps are in rate units (0.02 = 2 pp).
    A fixed-rate mortgage is simply ``is_arm=False``.
    """

    name: str = "5/1 ARM 2/2/5"
    is_arm: bool = True
    term_months: int = 360
    fixed_months: int = 60          # initial fixed period
    reset_every: int = 12           # 12 -> 5/1, 6 -> 5/6
    margin: float = 0.0275          # ASSUMPTION: HMDA has no margin field
    first_cap: float = 0.02         # max change at first reset
    periodic_cap: float = 0.02      # max change at later resets
    lifetime_cap: float = 0.05      # max increase over initial coupon
    floor: float | None = None      # None -> floor = margin (common convention)
    lookback_months: int = 2        # SOFR ARMs: ~45-day lookback -> 2 months
    rounding: float = 0.00125       # round to nearest 1/8 pp; 0 to disable
    symmetric_caps: bool = True     # caps also limit downward moves

    def with_caps(self, first: float, periodic: float, lifetime: float) -> "ContractTerms":
        label = f"{int(round(first*100))}/{int(round(periodic*100))}/{int(round(lifetime*100))}"
        base = self.name.split(" ")[0] if self.is_arm else self.name
        return replace(self, first_cap=first, periodic_cap=periodic,
                       lifetime_cap=lifetime, name=f"{base} {label}")


FIXED_30 = ContractTerms(name="30y FRM", is_arm=False)
ARM_5_1 = ContractTerms()                                    # 2/2/5 baseline
ARM_5_6 = ContractTerms(name="5/6 ARM 2/1/5", reset_every=6,  # GSE SOFR-ARM style
                        first_cap=0.02, periodic_cap=0.01, lifetime_cap=0.05)

CAP_DESIGNS = {
    "1/1/5": (0.01, 0.01, 0.05),
    "2/2/5": (0.02, 0.02, 0.05),
    "5/2/5": (0.05, 0.02, 0.05),
}


@dataclass
class CostAssumptions:
    """Non-mortgage costs used for DTI tracking (descriptive measures)."""

    tax_ins_rate: float = 0.015   # ASSUMPTION: annual taxes+insurance as % of home value
    dti_thresholds: tuple = (0.40, 0.45, 0.50)


@dataclass
class SimSettings:
    horizon_months: int = 120
    n_sims: int = 2000
    seed: int = 772
    systematic_sigma: float = 0.30   # overwritten by the Freddie estimate when available
    hazard_lag_months: int = 3       # D90 at t reflects conditions ~3 months earlier
    alphas: tuple = (0.95, 0.99)
    extra: dict = field(default_factory=dict)
