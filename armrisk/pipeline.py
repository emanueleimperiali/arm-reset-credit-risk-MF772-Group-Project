"""End-to-end pipeline. The notebook calls these steps one by one; ``run_all`` does it all.

    1. public data   (FRED rates/HPI/unemployment, HMDA borrowers, Fed scenarios)
    2. estimation    (Freddie Mac ARM hazard + LGD + systematic factor)
    3. portfolio     (1,000 real HMDA 5-year-ARM borrowers, matched FRM copies)
    4. experiments   (scenario grid, cap designs, attribution, sensitivities)
    5. outputs       (CSV tables + PNG figures in out_dir)
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import data_public as D
from . import estimation as E
from . import freddie as F
from . import plots as P
from . import scenarios as S
from .config import ARM_5_1, ARM_5_6, FIXED_30, SimSettings
from .credit import HazardModel, LGDModel
from .portfolio import build_portfolio

HMDA_STATES = ["CA", "NY", "NJ", "MA", "WA", "TX", "FL", "IL"]


def step_public(cache_dir="data/cache", hmda_year=2024, hmda_states=HMDA_STATES,
                states_panel=D.STATES, fed_year=2026) -> dict:
    print("1) Public data")
    print("   FRED market snapshot ...", flush=True)
    snap = D.market_snapshot(cache_dir)
    print("   market snapshot:", {k: v for k, v in snap.items() if not k.endswith("_date")})
    print("   FRED state house prices + unemployment (102 series) ...", flush=True)
    hpi = D.state_panel("hpi", states_panel, cache_dir)
    unemp = D.state_panel("unemp", states_panel, cache_dir)
    hm = D.hmda(hmda_year, hmda_states, cache_dir)
    print(f"   HMDA {hmda_year}: {len(hm):,} loans; products:\n{hm['product'].value_counts().to_string()}")
    try:
        fed = {"baseline": D.fed_scenario("Baseline", fed_year, cache_dir),
               "severely_adverse": D.fed_scenario("Severely_Adverse", fed_year, cache_dir)}
    except Exception as e:      # noqa: BLE001
        print(f"\n   WARNING: Fed scenarios not loaded; continuing without them.\n{e}\n")
        fed = None
    return {"snapshot": snap, "hpi": hpi, "unemp": unemp, "hmda": hm, "fed": fed}


def step_estimate(freddie_dir, hpi, unemp, max_loans=60_000, lag=3, seed=772,
                  variables=E.HAZARD_VARS_ASYM, end_period: str | None = "2020-02") -> dict:
    """end_period: last month used in estimation. Default Feb 2020, because COVID forbearance
    (from March 2020) made borrowers appear 90+ days late without being real defaults."""
    print("2) Freddie Mac estimation")
    orig, perf = F.load(freddie_dir, arm_only=True, max_loans=max_loans, seed=seed)
    panel = E.build_panel(orig, perf, hpi, unemp, lag=lag)
    if end_period:
        n0 = len(panel)
        panel = panel[panel["period"] <= pd.Period(end_period, "M")]
        print(f"   estimation sample ends {end_period} (COVID forbearance excluded): "
              f"dropped {n0 - len(panel):,} loan-months")
    print(f"   panel: {len(panel):,} loan-months, {panel['default'].sum():,} defaults, "
          f"{panel['loan_id'].nunique():,} loans")
    hazard, res, fitted = E.fit_hazard(panel, variables=variables)
    print(f"   hazard: AUC={hazard.notes['auc']:.3f}, sigma={hazard.sigma:.3f}, rho={hazard.rho:.2f}")
    recs = E.loss_records(perf, panel)
    if len(recs) >= 30:
        lgd, lgd_stats = E.fit_lgd(recs)
    else:
        print(f"   only {len(recs)} loss records: falling back to 30% haircut LGD")
        lgd, lgd_stats = LGDModel.haircut_model(0.30), {"n": len(recs)}
    print(f"   LGD: {lgd_stats}")
    vintages = orig["first_pay"].dt.year.value_counts().sort_index() if hasattr(orig["first_pay"], "dt") \
        else orig["first_pay"].map(lambda p: p.year).value_counts().sort_index()
    reset_summary = _reset_summary(perf)
    print(f"   resets observed: {reset_summary}")
    return {"hazard": hazard, "reset_summary": reset_summary, "logit": res, "panel": fitted, "lgd": lgd, "lgd_stats": lgd_stats,
            "loss_records": recs, "fico_values": orig["fico"].dropna().values,
            "odds": E.odds_ratio_table(res), "vintages": vintages,
            "descr": panel[E.HAZARD_VARS + ["default"]].describe().T}


def calibrate(est: dict, vintage: int = 2013, min_defaults: int = 20) -> dict:
    """Anchor the hazard's level to the realised default rate of one origination vintage
    (default 2013: post-crisis underwriting, benign economy). Returns est with
    est['hazard'] calibrated and the original kept in est['hazard_raw']."""
    fitted = est["panel"]
    yr = fitted["first_pay"].map(lambda p: p.year)
    mask = (yr == vintage).values
    n_def = int(fitted.loc[mask, "default"].sum())
    if mask.sum() == 0 or n_def < min_defaults:
        print(f"   calibration skipped: vintage {vintage} has {mask.sum():,} loan-months and "
              f"{n_def} defaults (need {min_defaults}+). Add that year's Freddie file.")
        return est
    raw = est.get("hazard_raw", est["hazard"])
    hz, info = E.calibrate_intercept(raw, fitted, mask)
    print(f"   calibrated to {vintage} vintage: realised {info['annualised_realised']:.2%}/yr, "
          f"intercept shift {info['intercept_shift']:+.2f} "
          f"({info['defaults']} defaults in {info['rows']:,} loan-months)")
    return {**est, "hazard": hz, "hazard_raw": raw, "calibration": info}


def _reset_summary(perf) -> dict:
    """How often and how far ARM rates actually changed in the estimation sample."""
    p = perf.sort_values(["loan_id", "period"])
    d = p.groupby("loan_id")["cur_rate"].diff()
    first = p.assign(d=d)[d.fillna(0).ne(0)].drop_duplicates("loan_id")
    return {"loans_with_reset": int(len(first)), "loans": int(p["loan_id"].nunique()),
            "share_up": float((first["d"] > 0).mean()) if len(first) else float("nan"),
            "median_change_pp": float(first["d"].median()) if len(first) else float("nan")}


def step_scenarios(index0: float, fed: dict | None, T=120, shock_month=58) -> dict:
    sc = S.proposal_scenarios(index0, T, shock_month)
    if fed is not None:
        start = shock_month - 6
        sc["fed_baseline"] = S.from_fed(fed["baseline"], index0, T, start, name="fed_baseline")
        sc["fed_severely_adverse"] = S.from_fed(fed["severely_adverse"], index0, T, start,
                                                name="fed_severely_adverse")
        sc["fed_SA_rates_up"] = S.from_fed(fed["severely_adverse"], index0, T, start,
                                           name="fed_SA_rates_up", rate_override=0.03)
    return sc


def calibrate_baseline(pf, macro, hz: HazardModel, target_annual_pd: float, lag: int = 3,
                       contract=FIXED_30) -> tuple[HazardModel, dict]:
    """Shift the hazard intercept so the BASELINE scenario's expected default rate for the
    simulated portfolio (fixed-rate contract, systematic factor included) equals
    ``target_annual_pd`` per year. Slopes are unchanged, so every stress result is measured
    from a realistic starting level. Uses the exact expected-default formula (no Monte Carlo).
    """
    from scipy.optimize import brentq
    from .credit import analytic_expected_loss, lag_array
    from .portfolio import covariates, run_cashflows
    c_arm, c_frm = pf.initial_coupons("same")
    cf = run_cashflows(pf, contract, macro, c_frm if not contract.is_arm else c_arm)
    X = covariates(pf, cf, macro)
    Xl = {k: (lag_array(v, lag) if k in A.LAGGED else v) for k, v in X.items()}
    eta = hz.linear_predictor(Xl)
    active = cf.bal_open > 0
    N, T = eta.shape
    target_cum = 1 - (1 - target_annual_pd) ** (T / 12)
    cum = lambda sh: analytic_expected_loss(eta + sh, active.astype(float), active, hz.sigma) / N
    before = cum(0.0)
    shift = brentq(lambda sh: cum(sh) - target_cum, -15, 10)
    new = replace(hz, intercept=hz.intercept + shift, source=hz.source + " (baseline-calibrated)")
    info = {"target_annual_pd": target_annual_pd, "target_cum_pd": target_cum,
            "cum_pd_before": before, "intercept_shift": shift}
    print(f"   baseline calibration: {T // 12}-yr default rate {before:.2%} -> {target_cum:.2%} "
          f"(target {target_annual_pd:.2%}/yr), intercept shift {shift:+.2f}")
    return new, info


def run_all(freddie_dir, out_dir="outputs", cache_dir="data/cache", public: dict | None = None,
            est: dict | None = None, n_loans=1000, n_sims=2000, seed=772, quick=False,
            target_annual_pd: float | str | None = "vintage") -> dict:
    """target_annual_pd: baseline default-rate anchor. 'vintage' = the realised rate of the
    calibration vintage (pipeline.calibrate), a number = that rate per year, None = no anchor."""
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    public = public or step_public(cache_dir)
    est = est or step_estimate(freddie_dir, public["hpi"], public["unemp"], seed=seed)
    st = SimSettings(n_sims=n_sims, seed=seed)
    hz, lgd = est["hazard"], est["lgd"]

    print("3) Portfolio")
    pf = build_portfolio(public["hmda"], n_loans, seed, fico_values=est["fico_values"])
    print(f"   {pf.n} HMDA 5-year-ARM borrowers; FRM-ARM spread in HMDA = {pf.frm_spread:.2%}")
    pf.frame().describe().T.to_csv(out / "tables/portfolio_summary.csv")

    index0 = public["snapshot"]["sofr30"]
    scen = step_scenarios(index0, public.get("fed"))
    iso = S.isolated_shocks(index0)

    if target_annual_pd == "vintage":
        target_annual_pd = est.get("calibration", {}).get("annualised_realised")
        if target_annual_pd is None:
            print("   no vintage calibration found (run pipeline.calibrate first); baseline not anchored")
    calib_info = None
    if target_annual_pd:
        hz, calib_info = calibrate_baseline(pf, scen["baseline"], hz, float(target_annual_pd),
                                            lag=st.hazard_lag_months)

    print("4) Experiments")
    base_contracts = [ARM_5_1, FIXED_30]
    tab, runs = A.scenario_grid(pf, base_contracts, scen, hz, lgd, st)
    tab.to_csv(out / "tables/scenario_grid.csv", index=False)
    A.arm_vs_frm(runs, ARM_5_1.name).to_csv(out / "tables/arm_minus_frm.csv")

    tab_iso, runs_iso = A.scenario_grid(pf, base_contracts, iso, hz, lgd, st, verbose=False)
    tab_iso.to_csv(out / "tables/attribution.csv", index=False)
    did = A.diff_in_diff(runs_iso, ARM_5_1.name, stress="combined")
    json.dump(did, open(out / "tables/diff_in_diff.json", "w"), indent=2, default=float)

    tab_mkt, _ = A.scenario_grid(pf, base_contracts, {k: scen[k] for k in ["baseline", "severe_reset"]},
                                 hz, lgd, st, coupon_mode="market", verbose=False)
    tab_mkt.to_csv(out / "tables/market_coupon_grid.csv", index=False)

    caps = A.cap_contracts(ARM_5_1) + [ARM_5_6]
    cap_sc = {k: scen[k] for k in ["moderate_reset", "severe_reset", "recovery"]}
    tab_caps, runs_caps = A.scenario_grid(pf, caps, cap_sc, hz, lgd, st, verbose=False)
    tab_caps.to_csv(out / "tables/cap_designs.csv", index=False)

    sens = []
    if not quick:
        sev = scen["severe_reset"]
        pay_coef = next((k for k in ("pay_up", "pay_ratio") if k in hz.coefs), None)
        plan = [("intercept_shift", [-0.5, 0, 0.5]), ("sigma", [0, hz.sigma, 2 * hz.sigma]),
                ("lgd_shift", [-0.1, 0, 0.1])]
        if pay_coef:
            plan.insert(2, (f"coef:{pay_coef}", [0.5, 1, 1.5]))
        for param, vals in plan:
            t = A.sensitivity(pf, base_contracts, sev, hz, lgd, replace(st, n_sims=min(n_sims, 1000)),
                              param, vals)
            if len(t):
                sens.append(t)
        if sens:
            pd.concat(sens).to_csv(out / "tables/sensitivity.csv", index=False)

    print("5) Figures")
    names = [ARM_5_1.name, FIXED_30.name]
    figs = {
        "payment_paths": P.payment_paths(runs, "severe_reset", names, loan=int(np.argmax(pf.dti0))),
        "dti_paths": P.dti_distribution(runs, "severe_reset", names),
        "scenario_loss_rate": P.scenario_bars(tab, "loss_rate", names, "Expected loss, % of initial balance"),
        "scenario_pd": P.scenario_bars(tab, "cum_default_rate", names, "Cumulative 10-year default rate"),
        "loss_dist": P.loss_distribution(runs, "joint_downturn", names),
        "heatmap_arm_severe": P.heatmap(A.segment_table(runs[(ARM_5_1.name, "severe_reset")], pf),
                                        "ARM, severe reset: EL rate by DTI × LTV"),
        "caps": P.cap_comparison(runs_caps, "severe_reset", [c.name for c in caps[:3]]),
        "calibration": P.calibration_plot(est["hazard"].notes["by_period"]) if "by_period" in est["hazard"].notes else None,
    }
    for s in sens:
        figs[f"sens_{s['param'].iloc[0].replace(':', '_')}"] = P.sensitivity_plot(s)
    for k, f in figs.items():
        if f is not None:
            f.savefig(out / "figures" / f"{k}.png")
    est["odds"].to_csv(out / "tables/hazard_odds_ratios.csv")
    json.dump({"hazard": {"intercept": hz.intercept, "coefs": hz.coefs, "sigma": hz.sigma, "rho": hz.rho,
                          "auc": hz.notes.get("auc"), "n_obs": hz.notes.get("n_obs")},
               "lgd": est["lgd_stats"], "snapshot": public["snapshot"],
               "baseline_calibration": calib_info, "vintage_calibration": est.get("calibration"),
               "settings": asdict(st)}, open(out / "tables/model_summary.json", "w"), indent=2, default=str)
    print(f"Done. Tables and figures in {out.resolve()}")
    return {"pf": pf, "hazard_used": hz, "calibration": calib_info, "tab": tab, "runs": runs, "tab_caps": tab_caps, "runs_caps": runs_caps,
            "tab_iso": tab_iso, "did": did, "figs": figs, "est": est, "public": public}
