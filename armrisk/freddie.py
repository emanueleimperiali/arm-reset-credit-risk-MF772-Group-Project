"""Reader for Freddie Mac Single-Family Loan-Level Dataset files (Standard + Non-Standard).

Files are pipe-delimited without headers. Field order follows the Freddie Mac General
User Guide. The Non-Standard Dataset (which contains the ARMs) uses an older release
layout, so the reader CHECKS the layout on the actual files instead of trusting
positions blindly. If a check fails it stops with a message that says what it saw.

File names (inside the zips you download from Clarity):
    Standard:      orig_YYYYQn.txt / perf_YYYYQn.txt  (sample_orig_YYYY.txt, sample_perf_YYYY.txt)
    Non-Standard:  historical_data_excl_YYYYQn.txt / historical_data_excl_time_YYYYQn.txt
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ORIG_FIELDS = [
    "fico", "first_pay_date", "first_time_buyer", "maturity_date", "msa", "mi_pct", "units",
    "occupancy", "cltv", "dti", "orig_upb", "ltv", "orig_rate", "channel", "ppm_flag",
    "amort_type", "state", "property_type", "zip3", "loan_id", "purpose", "orig_term",
    "n_borrowers", "seller", "servicer_or_superconf", "pre_harp_id", "program",
    "harp_flag", "valuation_method", "io_flag", "vantage4",
]

# Non-Standard Dataset (Release 30 layout): servicer name sits at position 25, which shifts
# the remaining fields one place right (IO indicator at 31). Verified on historical_data_excl_2005Q1.
ORIG_FIELDS_R30 = ORIG_FIELDS[:24] + [
    "servicer", "super_conforming", "pre_harp_id", "program", "harp_flag",
    "valuation_method", "io_flag",
]

PERF_FIELDS = [
    "loan_id", "period", "cur_upb", "dlq_status", "loan_age", "rem_months", "defect_date",
    "mod_flag", "zb_code", "zb_date", "cur_rate", "cur_deferred_upb", "ddlpi", "mi_recov",
    "net_sales", "non_mi_recov", "expenses", "legal_costs", "maint_costs", "taxes_ins",
    "misc_expenses", "actual_loss", "mod_cost", "step_mod", "deferral_flag", "eltv",
    "zb_removal_upb", "dlq_accrued_int", "disaster_dlq", "assistance", "cur_mod_cost",
    "cur_int_upb", "mi_cancel", "servicer_name", "cramdown_costs",
]

PERF_KEEP = ["loan_id", "period", "cur_upb", "dlq_status", "loan_age", "rem_months",
             "zb_code", "zb_date", "cur_rate", "net_sales", "expenses", "actual_loss",
             "zb_removal_upb", "mod_flag"]

LOAN_ID_RE = re.compile(r"^[FA]\d{2}Q[1-4]\d+$")


# ----------------------------------------------------------------------------- file discovery
def find_files(folder: str | Path) -> dict:
    """Locate origination/performance files (txt or inside zips) in a folder tree.

    Returns {"orig": [...], "perf": [...]} where each item is a path string, or
    'zip::member' for a file inside a zip.
    """
    folder = Path(folder)
    _unpack_nested(folder)
    orig, perf = [], []

    def classify(name: str):
        base = Path(name).name.lower()
        if not base.endswith(".txt"):
            return None
        if "excl_time" in base or base.startswith("perf_") or "sample_perf" in base \
                or base.startswith("historical_data_time"):
            return "perf"
        if base.startswith(("orig_", "sample_orig")) or re.match(r"historical_data_(excl_)?\d{4}q\d\.txt", base):
            return "orig"
        return None

    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for m in z.namelist():
                    kind = classify(m)
                    if kind:
                        (orig if kind == "orig" else perf).append(f"{p}::{m}")
        elif p.is_file():
            kind = classify(p.name)
            if kind:
                (orig if kind == "orig" else perf).append(str(p))
    return {"orig": orig, "perf": perf}


def _unpack_nested(folder: Path) -> None:
    """Yearly downloads (historical_data_excl_YYYY.zip) contain quarterly zips. Extract those
    inner zips once into <folder>/_unpacked/ so they can be read directly. Safe to rerun."""
    out = folder / "_unpacked"
    for p in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            inner = [m for m in z.namelist() if m.lower().endswith(".zip")]
            for m in inner:
                target = out / Path(m).name
                if target.exists() and target.stat().st_size == z.getinfo(m).file_size:
                    continue
                out.mkdir(parents=True, exist_ok=True)
                print(f"  unpacking {Path(m).name} from {p.name} (one-time)")
                with z.open(m) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 24):
                        dst.write(chunk)


def _open(spec: str):
    if "::" in spec:
        zpath, member = spec.split("::", 1)
        return zipfile.ZipFile(zpath).open(member)
    return open(spec, "rb")


def _n_columns(spec: str) -> int:
    with _open(spec) as f:
        first = f.readline().decode("latin-1").rstrip("\r\n")
    return first.count("|") + 1


# ----------------------------------------------------------------------------- origination
def read_orig(spec: str) -> pd.DataFrame:
    ncol = _n_columns(spec)
    with _open(spec) as f:
        df = pd.read_csv(f, sep="|", header=None, dtype=str, encoding="latin-1",
                         keep_default_na=False)
    # Layout detection: in the Release 30 (Non-Standard) layout column 25 holds the servicer
    # NAME (long text); in the current Standard layout it is a one-letter flag.
    col25_text = df[24].str.len().gt(2).mean() > 0.5 if ncol >= 25 else False
    fields = ORIG_FIELDS_R30 if col25_text else ORIG_FIELDS
    df.columns = fields[:ncol] + [f"extra_{k}" for k in range(max(0, ncol - len(fields)))]
    df.attrs["layout"] = "R30 (Non-Standard)" if col25_text else "Standard"
    _check_orig(df, spec)
    num = ["fico", "mi_pct", "units", "cltv", "dti", "orig_upb", "ltv", "orig_rate",
           "orig_term", "n_borrowers"]
    for c in num:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    for c, na in [("fico", 9999), ("cltv", 999), ("ltv", 999), ("dti", 999), ("mi_pct", 999)]:
        df.loc[df[c] == na, c] = np.nan
    df["first_pay"] = pd.PeriodIndex(pd.to_datetime(df["first_pay_date"], format="%Y%m",
                                                    errors="coerce"), freq="M")
    df["amort_type"] = df["amort_type"].str.strip().str.upper()
    df["is_arm"] = df["amort_type"].eq("ARM") | df["loan_id"].str.startswith("A")
    if "io_flag" in df:
        df["io_flag"] = df["io_flag"].str.strip().str.upper()
        bad = ~df["io_flag"].isin(["Y", "N", ""])
        if bad.mean() > 0.01:
            raise ValueError(f"Interest-only flag looks wrong in {spec} (values: "
                             f"{df['io_flag'].value_counts().head(5).to_dict()}); layout mismatch.")
    df["source_file"] = Path(spec.split("::")[-1]).name
    return df


def _check_orig(df: pd.DataFrame, spec: str) -> None:
    ok_id = df["loan_id"].str.match(LOAN_ID_RE).mean()
    ok_rate = pd.to_numeric(df["orig_rate"], errors="coerce").between(0.5, 20).mean()
    if ok_id < 0.99 or ok_rate < 0.95:
        hits = [c for c in df.columns if df[c].astype(str).str.match(LOAN_ID_RE).mean() > 0.9]
        raise ValueError(
            f"Origination layout check failed for {spec}: loan_id valid={ok_id:.1%}, "
            f"rate valid={ok_rate:.1%}. Loan IDs found in column(s) {hits}. "
            "Send the file (or its first rows) so the field list can be adjusted.")


# ----------------------------------------------------------------------------- performance
def read_perf(spec: str, loan_ids: set | None = None, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream a performance file, keeping only ``loan_ids`` (if given) and needed columns."""
    ncol = _n_columns(spec)
    names = PERF_FIELDS[:ncol] + [f"extra_{k}" for k in range(max(0, ncol - len(PERF_FIELDS)))]
    keep = [c for c in PERF_KEEP if c in names]
    parts = []
    with _open(spec) as f:
        for ch in pd.read_csv(f, sep="|", header=None, names=names, usecols=keep, dtype=str,
                              encoding="latin-1", keep_default_na=False, chunksize=chunksize):
            if loan_ids is not None:
                ch = ch[ch["loan_id"].isin(loan_ids)]
            if len(ch):
                parts.append(ch)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=keep)
    if len(df):
        _check_perf(df, spec)
    for c in ["cur_upb", "loan_age", "rem_months", "cur_rate", "net_sales", "expenses",
              "actual_loss", "zb_removal_upb"]:
        if c in df:
            df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    df["period"] = pd.PeriodIndex(pd.to_datetime(df["period"], format="%Y%m"), freq="M")
    df["zb_code"] = df["zb_code"].fillna("").str.strip().replace({"nan": "", "NaN": "", "None": ""})
    s = df["dlq_status"].fillna("").str.strip()
    df["dlq"] = pd.to_numeric(s, errors="coerce")
    df.loc[s.eq("RA"), "dlq"] = 99
    return df


def _check_perf(df: pd.DataFrame, spec: str) -> None:
    ok_id = df["loan_id"].str.match(LOAN_ID_RE).mean()
    ok_per = df["period"].str.match(r"^(19|20)\d{2}(0[1-9]|1[0-2])$").mean()
    ok_rate = pd.to_numeric(df["cur_rate"], errors="coerce").between(0, 20).mean()
    if min(ok_id, ok_per) < 0.99 or ok_rate < 0.9:
        raise ValueError(
            f"Performance layout check failed for {spec}: loan_id {ok_id:.1%}, period "
            f"{ok_per:.1%}, current rate {ok_rate:.1%}. Send the first rows of the file.")


# ----------------------------------------------------------------------------- convenience
def load(folder: str | Path, arm_only: bool = True, exclude_io: bool = True,
         max_loans: int | None = 60_000, seed: int = 772) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load origination + performance data for a random sample of loans.

    Sampling is done on loans (not rows), so each sampled loan keeps its full history.
    """
    files = find_files(folder)
    if not files["orig"] or not files["perf"]:
        raise FileNotFoundError(f"No Freddie Mac orig/perf files under {folder}: {files}")
    print(f"Found {len(files['orig'])} origination and {len(files['perf'])} performance files")
    orig = pd.concat([read_orig(s) for s in files["orig"]], ignore_index=True)
    n_all = len(orig)
    if arm_only:
        orig = orig[orig["is_arm"]]
    if exclude_io and "io_flag" in orig:
        orig = orig[~orig["io_flag"].eq("Y")]
    orig = orig[orig["orig_term"].eq(360)]
    print(f"  {n_all:,} loans in files -> {len(orig):,} after filters "
          f"(arm_only={arm_only}, exclude_io={exclude_io}, 30-year)")
    if max_loans and len(orig) > max_loans:
        orig = orig.sample(max_loans, random_state=seed)
    ids = set(orig["loan_id"])
    perf = pd.concat([read_perf(s, ids) for s in files["perf"]], ignore_index=True)
    print(f"  kept {len(orig):,} loans, {len(perf):,} loan-months")
    return orig.reset_index(drop=True), perf
