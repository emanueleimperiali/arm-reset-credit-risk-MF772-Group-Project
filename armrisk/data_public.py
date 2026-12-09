"""Public data loaders: FRED, CFPB HMDA, Federal Reserve stress-test scenarios.

Everything is cached under ``cache_dir`` so the analysis is reproducible: once a
file is downloaded it is frozen (proposal: "freeze downloaded data"). Delete the
cache file to refresh. Run in Colab or anywhere with internet access.

Rates from FRED are in PERCENT; the helpers here convert to decimals where noted.
"""
from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path("data/cache")

STATES = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
          "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
          "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
          "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"]


# ----------------------------------------------------------------------------- utils
def _get(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    import requests
    last = None
    for k in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/130.0 Safari/537.36 (MF772 student project)"})
            r.raise_for_status()
            if r.content[:15].lower().startswith((b"<!doctype", b"<html")) and not url.endswith(".htm"):
                raise RuntimeError("got an HTML page instead of data (wrong address?)")
            return r.content
        except Exception as e:          # noqa: BLE001
            last = e
            if k < retries - 1:
                time.sleep(2 * (k + 1))
    shown = re.sub(r"api_key=[^&]+", "api_key=***", url)
    reason = re.sub(r"api_key=[^&\s']+", "api_key=***", str(last))
    raise RuntimeError(f"Download failed: {shown}\n  reason: {reason}")


def _log_source(cache_dir: Path, name: str, url: str) -> None:
    """Append to a provenance log: what was downloaded, from where, when."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    log = cache_dir / "SOURCES.jsonl"
    with log.open("a") as f:
        f.write(json.dumps({"file": name, "url": url,
                            "downloaded_utc": datetime.now(timezone.utc).isoformat()}) + "\n")


# ----------------------------------------------------------------------------- FRED
def _fred_api_key() -> str | None:
    import os
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        try:                                    # Colab "Secrets" panel (key icon on the left)
            from google.colab import userdata   # type: ignore
            key = (userdata.get("FRED_API_KEY") or "").strip()
        except Exception:                       # noqa: BLE001
            key = ""
    return key or None


def fred_json_to_csv(raw: bytes, series_id: str) -> bytes:
    """Convert a FRED API JSON response to the same CSV layout as the fredgraph download."""
    obs = json.loads(raw)["observations"]
    df = pd.DataFrame({"observation_date": [o["date"] for o in obs],
                       series_id: [o["value"] for o in obs]})
    return df.to_csv(index=False).encode()


def fred(series_id: str, cache_dir: Path = CACHE_DIR) -> pd.Series:
    """Download a FRED series. Returns float Series indexed by date.

    Uses the official FRED API when a key is available (environment variable or Colab
    secret FRED_API_KEY; free at https://fredaccount.stlouisfed.org/apikeys). Without a
    key it tries the public fredgraph.csv address, which FRED often throttles from Colab.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / "fred" / f"{series_id}.csv"
    if not path.exists():
        key = _fred_api_key()
        if key:
            url = ("https://api.stlouisfed.org/fred/series/observations"
                   f"?series_id={series_id}&file_type=json&api_key=")
            raw = fred_json_to_csv(_get(url + key, timeout=60, retries=3), series_id)
        else:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            try:
                raw = _get(url, timeout=25, retries=1)
            except RuntimeError as e:
                raise RuntimeError(
                    f"{e}\n\nFRED is blocking/throttling this computer. Use a free FRED API key:\n"
                    "  1. Get one at https://fredaccount.stlouisfed.org/apikeys (free, instant)\n"
                    "  2. In Colab click the key icon (Secrets) on the left, add a secret named\n"
                    "     FRED_API_KEY with your key, and turn on 'Notebook access'\n"
                    "  3. Rerun this cell.") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        _log_source(cache_dir, str(path), url)      # key is never logged
    df = pd.read_csv(path)
    date_col = df.columns[0]                      # 'observation_date' (or legacy 'DATE')
    s = pd.to_numeric(df[series_id], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s.name = series_id
    return s.dropna()


def to_monthly(s: pd.Series, how: str = "mean") -> pd.Series:
    """Daily/weekly -> monthly (mean or last); quarterly -> monthly (linear interpolation)."""
    s = s.copy()
    s.index = pd.PeriodIndex(s.index, freq="M")
    s = s.groupby(level=0).mean() if how == "mean" else s.groupby(level=0).last()
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    return s.reindex(full).interpolate(limit_area="inside")


def state_panel(kind: str, states=STATES, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Monthly state panel. kind='hpi' -> FHFA all-transactions HPI ({ST}STHPI, quarterly,
    interpolated to monthly); kind='unemp' -> unemployment rate in percent ({ST}UR)."""
    suffix = {"hpi": "STHPI", "unemp": "UR"}[kind]
    cols = {}
    for st in states:
        try:
            cols[st] = to_monthly(fred(f"{st}{suffix}", cache_dir))
        except Exception as e:      # noqa: BLE001
            print(f"  warning: {st}{suffix} unavailable ({e.__class__.__name__})")
    return pd.DataFrame(cols)


def market_snapshot(cache_dir: Path = CACHE_DIR) -> dict:
    """Latest observations used to anchor scenarios (decimals for rates)."""
    def last(sid):
        s = fred(sid, cache_dir)
        return float(s.iloc[-1]), s.index[-1].date().isoformat()

    out = {}
    for key, sid, scale in [("sofr30", "SOFR30DAYAVG", 0.01), ("sofr", "SOFR", 0.01),
                            ("cmt1y", "DGS1", 0.01), ("t3m", "DTB3", 0.01),
                            ("frm30", "MORTGAGE30US", 0.01), ("unemp", "UNRATE", 1.0),
                            ("hpi_us", "USSTHPI", 1.0)]:
        v, d = last(sid)
        out[key] = v * scale
        out[key + "_date"] = d
    return out


# ----------------------------------------------------------------------------- HMDA
HMDA_COLS = ["activity_year", "state_code", "loan_type", "loan_purpose", "lien_status",
             "occupancy_type", "action_taken", "loan_amount", "combined_loan_to_value_ratio",
             "interest_rate", "loan_term", "intro_rate_period", "negative_amortization",
             "interest_only_payment", "balloon_payment", "property_value", "income",
             "debt_to_income_ratio", "total_units", "derived_dwelling_category"]

DTI_MAP = {"<20%": 0.15, "20%-<30%": 0.25, "30%-<36%": 0.33, "50%-60%": 0.55, ">60%": 0.65}


def dti_to_decimal(x) -> float:
    """HMDA reports DTI in bins below 36 and above 49, exact integers 36..49."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x in DTI_MAP:
        return DTI_MAP[x]
    try:
        return float(x) / 100.0
    except ValueError:
        return np.nan


HMDA_REQUIRED = {"loan_amount", "interest_rate", "intro_rate_period", "debt_to_income_ratio",
                 "combined_loan_to_value_ratio", "income", "property_value", "loan_term"}


# The Data Browser CSV uses a few different column names from the published LAR schema.
HMDA_ALIASES = {"loan_to_value_ratio": "combined_loan_to_value_ratio"}


def _read_hmda_csv(src) -> pd.DataFrame:
    wanted = set(HMDA_COLS) | set(HMDA_ALIASES)
    chunks = [ch for ch in pd.read_csv(src, usecols=lambda c: c in wanted, dtype=str,
                                       chunksize=200_000, low_memory=False)]
    df = pd.concat(chunks, ignore_index=True)
    return df.rename(columns={k: v for k, v in HMDA_ALIASES.items() if v not in df.columns})


def hmda_raw(year: int, state: str, cache_dir: Path = CACHE_DIR,
             loan_purposes: str = "1") -> pd.DataFrame:
    """Originated loans for one state-year, needed columns only. Cached as parquet.

    Manual fallback: download the CSV yourself from the HMDA Data Browser
    (https://ffiec.cfpb.gov/data-browser/), save it as data/cache/hmda_manual/hmda_{year}_{state}.csv,
    and it is used instead of the automatic download.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / "hmda" / f"hmda_{year}_{state}_p{loan_purposes}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        if HMDA_REQUIRED <= set(df.columns):
            return df
        print(f"  cached {path.name} is incomplete -> re-downloading")
        path.unlink()
    manual = cache_dir / "hmda_manual" / f"hmda_{year}_{state}.csv"
    if manual.exists():
        df, url = _read_hmda_csv(manual), f"manual file {manual}"
    else:
        # Only ONE filter in the request (originated loans); conventional / first lien /
        # 1 unit / purchase are applied locally in clean_hmda().
        url = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?"
               f"states={state}&years={year}&actions_taken=1")
        raw = _get(url, timeout=900)
        header = set(raw[:5000].split(b"\n", 1)[0].decode("latin-1", "replace").strip().split(","))
        header |= {HMDA_ALIASES[c] for c in header if c in HMDA_ALIASES}
        missing = sorted(c for c in HMDA_REQUIRED if c not in header)
        if missing:
            raise RuntimeError(
                f"HMDA response for {state} {year} lacks columns {missing}.\n"
                f"  Response starts with: {raw[:600].decode('latin-1', 'replace')!r}\n"
                f"  Fallback: download it in your browser from https://ffiec.cfpb.gov/data-browser/ "
                f"(year {year}, state {state}, Action Taken = Loan Originated) and save as {manual}")
        df = _read_hmda_csv(io.BytesIO(raw))
    missing = HMDA_REQUIRED - set(df.columns)
    if missing:
        raise RuntimeError(f"HMDA data for {state} {year} lacks columns {sorted(missing)} ({url})")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    _log_source(cache_dir, str(path), url)
    return df


def clean_hmda(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric conversion + product classification (FRM30 vs 5-year ARM)."""
    out = pd.DataFrame({
        "year": pd.to_numeric(df["activity_year"], errors="coerce"),
        "state": df["state_code"],
        "loan_amount": pd.to_numeric(df["loan_amount"], errors="coerce"),
        "property_value": pd.to_numeric(df["property_value"], errors="coerce"),
        "income": pd.to_numeric(df["income"], errors="coerce") * 1000.0,   # HMDA: $ thousands
        "cltv": pd.to_numeric(df["combined_loan_to_value_ratio"], errors="coerce") / 100.0,
        "rate": pd.to_numeric(df["interest_rate"], errors="coerce") / 100.0,
        "term": pd.to_numeric(df["loan_term"], errors="coerce"),
        "intro": pd.to_numeric(df["intro_rate_period"], errors="coerce"),
        "dti": df["debt_to_income_ratio"].map(dti_to_decimal),
        "occupancy": pd.to_numeric(df["occupancy_type"], errors="coerce"),
        "nonamort": (pd.to_numeric(df["negative_amortization"], errors="coerce").eq(1)
                     | pd.to_numeric(df["interest_only_payment"], errors="coerce").eq(1)
                     | pd.to_numeric(df["balloon_payment"], errors="coerce").eq(1)),
    })
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    local = (num("loan_type").eq(1) & num("lien_status").eq(1) & num("loan_purpose").eq(1)
             & df["total_units"].astype(str).str.strip().eq("1"))
    ok = (local.values & out.term.eq(360) & out.occupancy.eq(1) & ~out.nonamort
          & out.loan_amount.gt(0) & out.income.gt(0) & out.property_value.gt(0)
          & out.rate.between(0.005, 0.15) & out.cltv.between(0.05, 1.05) & out.dti.notna())
    out = out[ok].copy()
    out["product"] = np.select(
        [out.intro.isna(), out.intro.between(58, 62)], ["FRM30", "ARM5"], default="OTHER")
    return out.reset_index(drop=True)


def hmda(year: int, states, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    frames = []
    for st in states:
        print(f"  HMDA {year} {st} ...", flush=True)
        frames.append(clean_hmda(hmda_raw(year, st, cache_dir)))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- Fed scenarios
FED_PAGE = "https://www.federalreserve.gov/supervisionreg/dfa-stress-tests-{year}.htm"
FED_CANDIDATES = [   # the Fed has used several naming patterns over the years
    "https://www.federalreserve.gov/supervisionreg/files/{year}-Final-Supervisory-{dash}-Domestic.csv",
    "https://www.federalreserve.gov/supervisionreg/files/{year}_Final_Supervisory_{name}_Domestic.csv",
    "https://www.federalreserve.gov/supervisionreg/files/{year}-final-supervisory-{lower}-domestic.csv",
    "https://www.federalreserve.gov/supervisionreg/files/{year}-Table_{table}_Supervisory_{name}_Domestic.csv",
    "https://www.federalreserve.gov/supervisionreg/files/{year}-Supervisory-{dash}-Domestic.csv",
]


def fed_scenario(name: str = "Severely_Adverse", year: int = 2026,
                 cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Fed DFAST domestic scenario (quarterly). name in {'Baseline', 'Severely_Adverse'}.

    Tries the known URL patterns. If none works, download the CSV by hand from the Fed page
    (link printed in the error) and save it as data/cache/fed/{year}_{name}_Domestic.csv.
    Returns columns: unemp (pct), t3m (pct), t5y (pct), mortgage (pct), hpi (level).
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / "fed" / f"{year}_{name}_Domestic.csv"
    if not path.exists():
        fmt = dict(year=year, name=name, dash=name.replace("_", "-"), lower=name.replace("_", "-").lower(),
                   table="4A" if "Adverse" in name else "3A")
        errors = []
        for pat in FED_CANDIDATES:
            url = pat.format(**fmt)
            try:
                raw = _get(url, retries=1)
                parse_fed_scenario(pd.read_csv(io.BytesIO(raw)))      # must parse to count
            except Exception as e:     # noqa: BLE001
                errors.append(f"{url}: {str(e).splitlines()[-1]}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            _log_source(cache_dir, str(path), url)
            break
        else:
            raise FileNotFoundError(
                f"Could not download the Fed '{name}' scenario automatically.\n"
                f"  1. Open {FED_PAGE.format(year=year)}\n"
                f"  2. Under 'Scenario Data', click '{year} Supervisory {name.replace('_', ' ')} Domestic (CSV): Final'\n"
                f"  3. Save it to Drive as  MF772_ARM/{path}\n  Tried:\n    " + "\n    ".join(errors))
    return parse_fed_scenario(pd.read_csv(path))


def parse_fed_scenario(df: pd.DataFrame) -> pd.DataFrame:
    def find(*keys, exclude=()):
        for c in df.columns:
            lc = c.lower()
            if all(k in lc for k in keys) and not any(e in lc for e in exclude):
                return c
        raise KeyError(f"No column matching {keys}; columns are {list(df.columns)}")

    date_col = find("date")
    q = df[date_col].astype(str).str.extract(r"(\d{4})\D*Q?(\d)")
    idx = pd.PeriodIndex([pd.Period(f"{y}Q{n}", freq="Q") for y, n in q.values], freq="Q")
    out = pd.DataFrame({
        "unemp": pd.to_numeric(df[find("unemployment")], errors="coerce").values,
        "t3m": pd.to_numeric(df[find("3-month")], errors="coerce").values,
        "t5y": pd.to_numeric(df[find("5-year")], errors="coerce").values,
        "mortgage": pd.to_numeric(df[find("mortgage")], errors="coerce").values,
        "hpi": pd.to_numeric(df[find("house price")], errors="coerce").values,
    }, index=idx)
    return out.sort_index()
