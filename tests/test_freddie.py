"""Parser + estimation recovery test on fake files with a known data-generating hazard."""
import numpy as np
import pytest

from armrisk import freddie
from armrisk.estimation import build_panel, fit_hazard, fit_lgd, loss_records

from fake_freddie import TRUE, make


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    return make(tmp_path_factory.mktemp("fm"), n_loans=4000)


def test_find_and_parse(fake):
    folder, *_ = fake
    files = freddie.find_files(folder)
    assert len(files["orig"]) == 1 and len(files["perf"]) == 1
    orig, perf = freddie.load(folder, max_loans=None)
    assert orig["is_arm"].all() and len(orig) == 4000
    assert perf["period"].dtype.kind == "O" or str(perf["period"].dtype).startswith("period")
    assert set(perf["zb_code"].unique()) <= {"", "09"}


def test_layout_check_rejects_shifted_file(tmp_path):
    p = tmp_path / "orig_2004Q1.txt"
    p.write_text("|".join(["x"] * 31) + "\n")
    with pytest.raises(ValueError, match="layout check failed"):
        freddie.read_orig(str(p))


def test_hazard_recovers_true_coefficients(fake):
    folder, hpi, un, n_def = fake
    orig, perf = freddie.load(folder, max_loans=None)
    panel = build_panel(orig, perf, hpi, un, lag=3)
    assert panel["default"].sum() == n_def
    model, res, _ = fit_hazard(panel)
    for k, true in TRUE.items():
        z = (res.params[k] - true) / res.bse[k]
        assert abs(z) < 3.5, (k, res.params[k], true, res.bse[k])
    assert model.notes["auc"] > 0.6


def test_lgd_from_actual_losses(fake):
    folder, hpi, un, n_def = fake
    orig, perf = freddie.load(folder, max_loans=None)
    panel = build_panel(orig, perf, hpi, un, lag=3)
    rec = loss_records(perf, panel)
    assert len(rec) == n_def
    assert rec["severity"].between(0.2, 0.5).all()
    lgd, stats = fit_lgd(rec)
    assert 0.2 < stats["mean_severity"] < 0.5
