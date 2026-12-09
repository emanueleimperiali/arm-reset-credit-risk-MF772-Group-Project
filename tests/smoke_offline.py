"""Offline end-to-end smoke test with FAKE inputs (no internet). Checks the plumbing only.
Run:  python tests/smoke_offline.py      Outputs go to outputs_smoke/ (not results!)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent)]
from fake_freddie import macro_panels, make  # noqa: E402
from armrisk import pipeline  # noqa: E402


def fake_hmda(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    val = rng.lognormal(np.log(700_000), 0.4, n)
    cltv = rng.choice([0.6, 0.7, 0.8, 0.9, 0.95], n)
    return pd.DataFrame({
        "year": 2024, "state": rng.choice(["CA", "TX"], n), "loan_amount": (val * cltv).round(-4),
        "property_value": val.round(-4), "income": rng.lognormal(np.log(220_000), 0.4, n),
        "cltv": cltv, "rate": rng.normal(0.062, 0.004, n), "term": 360,
        "intro": np.where(rng.random(n) < 0.5, 60, np.nan),
        "dti": rng.choice([0.25, 0.33, 0.40, 0.45, 0.49], n),
        "product": None}).assign(product=lambda d: np.where(d.intro.eq(60), "ARM5", "FRM30")) \
        .assign(rate=lambda d: d.rate + np.where(d["product"].eq("FRM30"), 0.004, 0))


def fake_fed():
    q = pd.period_range("2026Q1", periods=13, freq="Q")
    k = np.arange(13)
    return pd.DataFrame({"unemp": 4.3 + 5.7 * np.minimum(k / 6, 1) - 2 * np.clip((k - 6) / 6, 0, 1),
                         "t3m": np.maximum(3.7 - 3.6 * np.minimum(k / 3, 1), 0.1),
                         "t5y": 3.8 - k * 0.1, "mortgage": 6.2, "hpi": 100 * (1 - 0.29 * np.minimum(k / 8, 1))},
                        index=q)


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    folder, hpi, un, _ = make(tmp, n_loans=3000)
    public = {"snapshot": {"sofr30": 0.0365}, "hpi": hpi, "unemp": un, "hmda": fake_hmda(),
              "fed": {"baseline": fake_fed().assign(unemp=4.3, t3m=3.6, hpi=100.0),
                      "severely_adverse": fake_fed()}}
    est = pipeline.step_estimate(folder, hpi, un)
    res = pipeline.run_all(folder, out_dir="outputs_smoke", public=public, est=est,
                           n_loans=1000, n_sims=300, quick=False)
    print(res["tab"][["scenario", "contract", "loss_rate", "cum_default_rate", "VaR99", "ES99"]].round(4))
    print(res["did"])
