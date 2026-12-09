"""Write fake Freddie Mac files in the real pipe-delimited layout, with defaults generated
from a KNOWN hazard. Used to test the parser and to check the estimator recovers the truth.
Not data. Never used in results."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from armrisk.engine import annuity_payment
from armrisk.freddie import ORIG_FIELDS, PERF_FIELDS

TRUE = {"const": -8.0, "dti0": 3.0, "pay_ratio": 2.0, "mtmltv": 1.0, "neg_eq": 2.5,
        "d_unemp": 0.25, "fico_c": -0.6, "age_yrs": 0.2, "age_yrs2": -0.02}


def macro_panels(states=("CA", "TX"), start="2002-01", end="2014-12", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, end, freq="M")
    t = np.arange(len(idx))
    hpi, un = {}, {}
    for k, s in enumerate(states):
        boom_bust = 100 * np.exp(0.004 * t) * np.exp(-0.012 * np.clip(t - 60, 0, 40))
        hpi[s] = boom_bust * (1 + 0.1 * k) + rng.normal(0, 0.3, len(t))
        un[s] = 5 + 4 * np.clip((t - 70) / 24, 0, 1) - 2 * np.clip((t - 110) / 30, 0, 1) + k
    return pd.DataFrame(hpi, index=idx), pd.DataFrame(un, index=idx)


def make(folder: Path, n_loans=3000, n_perf_cols=26, seed=1):
    """Generate files. ``n_perf_cols`` < 35 mimics the older Non-Standard layout."""
    from armrisk.estimation import build_panel, HAZARD_VARS
    from armrisk.freddie import read_orig, read_perf
    rng = np.random.default_rng(seed)
    hpi, un = macro_panels()
    states = rng.choice(["CA", "TX"], n_loans)
    fp = pd.Period("2004-02", "M") + rng.integers(0, 12, n_loans)
    rate = rng.uniform(4.0, 6.5, n_loans).round(3)
    upb = (rng.uniform(100, 500, n_loans) * 1000).round(-3)
    ltv = rng.choice([70, 80, 90, 95], n_loans)
    o = pd.DataFrame({f: "" for f in ORIG_FIELDS}, index=range(n_loans))
    o["fico"] = rng.integers(620, 820, n_loans).astype(str)
    o["first_pay_date"] = [p.strftime("%Y%m") for p in fp]
    o["cltv"], o["ltv"] = ltv.astype(str), ltv.astype(str)
    o["dti"] = rng.integers(15, 50, n_loans).astype(str)
    o["orig_upb"], o["orig_rate"] = upb.astype(int).astype(str), rate.astype(str)
    o["amort_type"], o["state"], o["orig_term"] = "ARM", states, "360"
    o["loan_id"] = [f"A04Q{1 + (p.month - 1) // 3}{k:07d}" for k, p in enumerate(fp)]
    o["io_flag"] = "N"
    o = o[ORIG_FIELDS[:27]]   # older layout: fewer origination columns

    rows = []
    for k in range(n_loans):
        months = 96
        per = fp[k] + np.arange(months)
        r = np.full(months, rate[k])
        reset_rate = np.clip(rate[k] + rng.normal(1.0, 1.5), 2.0, rate[k] + 5)
        r[60:] = round(reset_rate, 3)        # 5/1 style reset
        bal = upb[k]
        for m in range(months):
            j = r[m] / 1200
            p = annuity_payment(bal, j, 360 - m)
            bal = bal - (p - j * bal)
            rows.append((o.loan_id[k], per[m].strftime("%Y%m"), round(bal, 2), "0", m + 1,
                         360 - m - 1, r[m]))
    perf = pd.DataFrame(rows, columns=["loan_id", "period", "cur_upb", "dlq_status", "loan_age",
                                       "rem_months", "cur_rate"])

    def write(o_df, p_df, tag):
        P = pd.DataFrame({f: "" for f in PERF_FIELDS[:n_perf_cols]}, index=p_df.index)
        for c in p_df.columns:
            P[c] = p_df[c].astype(object).where(p_df[c].notna(), "").astype(str)
        d = folder / tag
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(d / "historical_data_excl_2004Q1.zip", "w") as z:
            z.writestr("historical_data_excl_2004Q1.txt", o_df.to_csv(sep="|", header=False, index=False))
            z.writestr("historical_data_excl_time_2004Q1.txt", P.to_csv(sep="|", header=False, index=False))
        return d

    # pass 1: covariates without defaults; draw defaults from the true hazard
    d0 = write(o, perf, "_tmp")
    zp = str(d0 / "historical_data_excl_2004Q1.zip")
    orig_df = read_orig(zp + "::historical_data_excl_2004Q1.txt")
    perf_df = read_perf(zp + "::historical_data_excl_time_2004Q1.txt")
    panel = build_panel(orig_df, perf_df, hpi, un, lag=3)
    eta = TRUE["const"] + sum(TRUE[v] * panel[v].values for v in HAZARD_VARS)
    panel["u"] = rng.random(len(panel))
    panel["hit"] = panel["u"] < 1 / (1 + np.exp(-eta))
    first = panel[panel.hit].groupby("loan_id")["period"].min()

    # pass 2: write files with D90 at the default month, history truncated after it,
    # plus a loss record (zero balance 09) 12 months later
    perf["period_p"] = pd.PeriodIndex(pd.to_datetime(perf["period"], format="%Y%m"), freq="M")
    dm = perf["loan_id"].map(first)
    keep = dm.isna() | (perf["period_p"] <= dm)
    perf2 = perf[keep].copy()
    is_def = perf2["period_p"].eq(perf2["loan_id"].map(first))
    perf2.loc[is_def, "dlq_status"] = "3"
    extra = perf2[is_def].copy()
    extra["period"] = (extra["period_p"] + 12).dt.strftime("%Y%m") if hasattr(extra["period_p"], "dt") \
        else [(p + 12).strftime("%Y%m") for p in extra["period_p"]]
    extra["dlq_status"], extra["zb_code"] = "RA", "09"
    extra["actual_loss"] = (-extra["cur_upb"].astype(float) * rng.uniform(0.2, 0.5, len(extra))).round(2)
    perf2 = pd.concat([perf2, extra], ignore_index=True).drop(columns="period_p")
    out = write(o, perf2, "files")
    return out, hpi, un, len(first)
