"""Credit-model checks (proposal Section 6, 'Credit checks' and 'Statistical precision')."""
import numpy as np
import pytest

from armrisk.analysis import run_one, scenario_grid
from armrisk.config import ARM_5_1, FIXED_30, SimSettings
from armrisk.credit import (HazardModel, LGDModel, analytic_expected_loss, logistic,
                            monthly_from_annual, simulate, systematic_paths)
from armrisk.portfolio import synthetic_grid
from armrisk.scenarios import proposal_scenarios


def test_intercept_calibration():
    hz = HazardModel.assumed(q_annual=0.01)
    p = logistic(hz.intercept)
    assert 1 - (1 - p) ** 12 == pytest.approx(0.01, rel=1e-9)


def test_flat_hazard_cumulative_default():
    N, T, p0 = 4000, 60, monthly_from_annual(0.02)
    eta = np.full((N, T), np.log(p0 / (1 - p0)))
    res = simulate(eta, np.ones((N, T)), np.ones((N, T), bool), 0.0, 0.0, 200, 1, exposure=N)
    expected = 1 - (1 - p0) ** T
    pd_sim = res.n_defaults.mean() / N
    se = np.sqrt(expected * (1 - expected) / (N * 200))
    assert abs(pd_sim - expected) < 4 * se
    assert (res.loan_pd <= 1).all()          # absorbing: each loan defaults at most once


def test_mc_matches_analytic_el():
    pf = synthetic_grid(300)
    st = SimSettings(n_sims=400, seed=3)
    hz = HazardModel.assumed(q_annual=0.02, sigma=0.0)
    lgd = LGDModel.haircut_model(0.2)
    macro = proposal_scenarios(0.04, 120)["joint_downturn"]
    r = run_one(pf, ARM_5_1, macro, hz, lgd, st, pf.rate_arm)
    el = analytic_expected_loss(r.eta, r.loss_if_default, r.active, 0.0)
    assert abs(r.sim.losses.mean() - el) < 4 * r.sim.summary()["mc_se"]


def test_systematic_factor_stationary_and_fattens_tail():
    z = systematic_paths(20000, 60, 0.4, 0.9, 0)
    assert z[:, -1].std() == pytest.approx(0.4, rel=0.05)
    pf = synthetic_grid(500)
    lgd = LGDModel.haircut_model(0.2)
    macro = proposal_scenarios(0.04, 120)["baseline"]
    st = SimSettings(n_sims=400)
    s0 = run_one(pf, ARM_5_1, macro, HazardModel.assumed(sigma=0.0), lgd, st, pf.rate_arm).sim.summary()
    s1 = run_one(pf, ARM_5_1, macro, HazardModel.assumed(sigma=0.6), lgd, st, pf.rate_arm).sim.summary()
    assert (s1["VaR99"] - s1["mean_loss"]) > 1.4 * (s0["VaR99"] - s0["mean_loss"])


def test_lgd_bounds():
    lgd = LGDModel(a=-0.2, b=0.6)
    v = lgd(np.array([100, 100, 100.]), np.array([1000, 100, 10.]))
    assert ((v >= 0) & (v <= 1)).all()
    h = LGDModel.haircut_model(0.3)(np.array([100.]), np.array([500.]))
    assert h[0] == pytest.approx(0.0)


def test_arm_equals_frm_without_rate_change_and_crn():
    """Flat index at fully-indexed level -> identical ARM/FRM losses in every simulation."""
    pf = synthetic_grid(200)
    idx0 = pf.rate_arm[0] - ARM_5_1.margin
    scen = {"baseline": proposal_scenarios(idx0, 120)["baseline"]}
    tab, runs = scenario_grid(pf, [ARM_5_1, FIXED_30], scen, HazardModel.assumed(), LGDModel.haircut_model(0.2),
                              SimSettings(n_sims=100), verbose=False)
    np.testing.assert_allclose(runs[(ARM_5_1.name, "baseline")].sim.losses,
                               runs[(FIXED_30.name, "baseline")].sim.losses)


def test_rate_shock_raises_arm_losses_only():
    pf = synthetic_grid(500)
    sc = proposal_scenarios(0.0325, 120)
    scen = {k: sc[k] for k in ["baseline", "severe_reset"]}
    tab, runs = scenario_grid(pf, [ARM_5_1, FIXED_30], scen, HazardModel.assumed(), LGDModel.haircut_model(0.2),
                              SimSettings(n_sims=300), verbose=False)
    t = tab.set_index(["contract", "scenario"])["mean_loss"]
    assert t[(ARM_5_1.name, "severe_reset")] > t[(ARM_5_1.name, "baseline")]
    assert t[(FIXED_30.name, "severe_reset")] == pytest.approx(t[(FIXED_30.name, "baseline")])
