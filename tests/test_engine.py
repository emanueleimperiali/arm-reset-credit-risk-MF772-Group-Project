"""Cash-flow and contract tests (proposal Section 6, 'Implementation validation')."""
import numpy as np
import pytest

from armrisk.config import ARM_5_1, ARM_5_6, FIXED_30, ContractTerms
from armrisk.engine import amortize, annuity_payment, coupon_path, reset_months, run_contract

T = 360


def flat_index(level, horizon=T):
    return np.full(horizon + 1, level)


def test_annuity_matches_textbook():
    # $300k, 6%, 30y -> $1,798.65
    assert annuity_payment(300_000, 0.06 / 12, 360) == pytest.approx(1798.65, abs=0.01)


def test_zero_rate_payment():
    assert annuity_payment(120_000, 0.0, 360) == pytest.approx(120_000 / 360)
    cf = amortize([120_000], np.zeros((1, 360)), 360)
    assert cf.bal_close[0, -1] == pytest.approx(0.0, abs=1e-6)


def test_cash_flow_identities_fixed():
    cf = run_contract(FIXED_30, [300_000, 450_000], [0.06, 0.07], flat_index(0.04), T)
    np.testing.assert_allclose(cf.principal + cf.interest, cf.payment)
    assert (cf.bal_close >= -1e-9).all()
    np.testing.assert_allclose(cf.bal_close[:, -1], 0.0, atol=1e-6)
    # level payment for an FRM
    np.testing.assert_allclose(cf.payment, np.repeat(cf.payment[:, [0]], 360, axis=1), rtol=1e-9)
    np.testing.assert_allclose(cf.bal_open[:, 1:], cf.bal_close[:, :-1])


def test_arm_equals_fixed_when_index_flat_and_coupon_fully_indexed():
    # index + margin == c0 -> no rate change ever -> identical schedules
    c0 = 0.04 + ARM_5_1.margin
    arm = run_contract(ARM_5_1, [300_000], [c0], flat_index(0.04), T)
    frm = run_contract(FIXED_30, [300_000], [c0], flat_index(0.04), T)
    np.testing.assert_allclose(arm.payment, frm.payment)
    np.testing.assert_allclose(arm.bal_close, frm.bal_close, atol=1e-6)


def test_fixed_period_and_reset_frequency():
    assert reset_months(ARM_5_1, 120).tolist() == [61, 73, 85, 97, 109]
    assert reset_months(ARM_5_6, 80).tolist() == [61, 67, 73, 79]
    cp = coupon_path(ARM_5_1, [0.06], flat_index(0.08), T)[0]
    assert (cp[:60] == 0.06).all()
    # coupon constant between resets
    assert (cp[60:72] == cp[60]).all() and (cp[72:84] == cp[72]).all()


def test_first_periodic_and_lifetime_caps_bind():
    terms = ARM_5_1.with_caps(0.02, 0.02, 0.05)
    cp = coupon_path(terms, [0.05], flat_index(0.15), T)[0]   # target 17.75%
    assert cp[60] == pytest.approx(0.07)    # first cap
    assert cp[72] == pytest.approx(0.09)    # periodic cap
    assert cp[84] == pytest.approx(0.10)    # lifetime cap (5% + 5%)
    assert cp[-1] == pytest.approx(0.10)


def test_5_2_5_first_cap():
    terms = ARM_5_1.with_caps(0.05, 0.02, 0.05)
    cp = coupon_path(terms, [0.05], flat_index(0.15), T)[0]
    assert cp[60] == pytest.approx(0.10)


def test_floor_and_downward_caps():
    cp = coupon_path(ARM_5_1, [0.07], flat_index(0.0), T)[0]   # target = margin 2.75%
    assert cp[60] == pytest.approx(0.05)          # down cap 2pp
    assert cp[72] == pytest.approx(0.0300)        # down cap again
    assert cp[84] == pytest.approx(ARM_5_1.margin)  # floor = margin
    asym = ContractTerms(symmetric_caps=False)
    assert coupon_path(asym, [0.07], flat_index(0.0), T)[0][60] == pytest.approx(asym.margin)


def test_lookback_uses_lagged_index():
    idx = flat_index(0.03)
    idx[59:] = 0.05            # index jumps in month 59
    terms = ContractTerms(lookback_months=2, first_cap=0.05, rounding=0)
    # reset month 61 observes month 59 -> sees the jump
    assert coupon_path(terms, [0.05], idx, T)[0][60] == pytest.approx(0.05 + terms.margin)
    terms3 = ContractTerms(lookback_months=3, first_cap=0.05, rounding=0)
    assert coupon_path(terms3, [0.05], idx, T)[0][60] == pytest.approx(0.03 + terms.margin)


def test_payment_recast_at_reset_matches_independent_calc():
    cf = run_contract(ARM_5_1, [400_000], [0.055], flat_index(0.05), T)
    bal = cf.bal_open[0, 60]
    expected = annuity_payment(bal, cf.coupon[0, 60] / 12, 300)
    assert cf.payment[0, 60] == pytest.approx(expected)
    assert cf.bal_close[0, -1] == pytest.approx(0.0, abs=1e-6)
    assert cf.reset_shock(61)[0] > 0
