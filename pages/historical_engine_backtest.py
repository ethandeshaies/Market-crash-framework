import io
import warnings
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    nearest_workday,
    USMartinLutherKingJr,
    USPresidentsDay,
    GoodFriday,
    USMemorialDay,
    USLaborDay,
    USThanksgivingDay,
)
from pandas.tseries.offsets import CustomBusinessDay

warnings.filterwarnings("ignore")


# ==============================================================================
# NYSE CALENDAR, FRICTION, PRESETS & CALIFORNIA TAX PROFILES
# ==============================================================================
class _NYSECal(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_NYSE_BDAY = CustomBusinessDay(calendar=_NYSECal())

_SLIP_V25 = {
    "QQQ": 3.0,
    "QLD": 6.0,
    "GLD": 3.0,
    "ZROZ": 10.0,
    "DBMF": 6.0,
    "S4_CW": 6.0,
    "SGOV": 1.0,
}

_DIV_YIELD_MAP = {
    "QQQ": (0.015, "QUAL"),
    "QLD": (0.005, "ORD"),
    "GLD": (0.000, "NONE"),
    "ZROZ": (0.040, "UST"),
    "BOND10": (0.045, "UST"),
    "DBMF": (0.035, "ORD"),
    "S4_CW": (0.015, "ORD"),
    "SGOV": (0.000, "UST"),
}

_CA_TAX_BRACKETS = {
    "CA Mid-High ($55k–$100k W2 + Gains | 24% Fed / 9.3% CA)": {
        "fed_st": 0.240, "fed_lt": 0.150, "fed_coll": 0.240, "niit": 0.000, "ca_ord": 0.093,
    },
    "CA Lower-Mid ($55k–$75k W2 | 22% Fed / 9.3% CA)": {
        "fed_st": 0.220, "fed_lt": 0.150, "fed_coll": 0.220, "niit": 0.000, "ca_ord": 0.093,
    },
    "CA Top Bracket (>$1M MAGI | 37%+3.8% Fed / 13.3% CA)": {
        "fed_st": 0.370, "fed_lt": 0.200, "fed_coll": 0.280, "niit": 0.038, "ca_ord": 0.133,
    },
}

_C4_PRESETS = {
    "FULL-65 (Default): 55/15/15/15 | 65% QLD / 75% QQQ / 35% G / 30% Z / 50% C4": (
        (0.55, 0.15, 0.15, 0.15), (0.75, 0.35, 0.30, 0.50), 0.65,
    ),
    "FULL-75 (Max Bull): 55/15/15/15 | 75% QLD / 75% QQQ / 35% G / 30% Z / 50% C4": (
        (0.55, 0.15, 0.15, 0.15), (0.75, 0.35, 0.30, 0.50), 0.75,
    ),
    "FULL-60 (All-Weather): 55/15/15/15 | 60% QLD / 75% QQQ / 35% G / 30% Z / 50% C4": (
        (0.55, 0.15, 0.15, 0.15), (0.75, 0.35, 0.30, 0.50), 0.60,
    ),
}

_DBMF_PRESETS = {
    "DBMF Default (All-Weather Plateau): 50/15/25/10 | 65/45/35/30 Caps": (
        (0.50, 0.15, 0.25, 0.10), (0.65, 0.45, 0.35, 0.30), 0.65,
    ),
    "DBMF Aggressive (Secular Bull): 55/15/20/10 | 70/45/35/30 Caps": (
        (0.55, 0.15, 0.20, 0.10), (0.70, 0.45, 0.35, 0.30), 0.70,
    ),
    "DBMF Conservative: 50/15/25/10 | 60/45/35/30 Caps": (
        (0.50, 0.15, 0.25, 0.10), (0.60, 0.45, 0.35, 0.30), 0.60,
    ),
}


# ==============================================================================
# SIGNAL & RECYCLING HELPERS
# ==============================================================================
def _recycle_row(raw_w: np.ndarray, recycle_pct: float, caps: np.ndarray) -> np.ndarray:
    """Clamp to caps first (so 40% Stretch Trim frees capital), then recycle pro-rata."""
    wt = np.minimum(raw_w.copy(), caps)
    if recycle_pct <= 0.0 or wt.sum() <= 1e-9:
        return wt
    idle = max(0.0, 1.0 - wt.sum()) * recycle_pct
    for _ in range(4):
        room = np.where(wt > 1e-9, np.maximum(0.0, caps - wt), 0.0)
        if idle <= 1e-9 or room.sum() <= 1e-9:
            break
        active_w = np.where(room > 1e-9, wt, 0.0)
        add = np.minimum(room, idle * (active_w / active_w.sum()))
        wt += add
        idle = max(0.0, idle - add.sum())
    return wt


def _sma_buf_gate(px_s: pd.Series, win: int = 200, exit_buf: float = 0.98) -> np.ndarray:
    v, s = px_s.values, px_s.rolling(win).mean().values
    out, on = np.zeros(len(v), dtype=bool), False
    for i in range(win, len(v)):
        if np.isnan(v[i]) or np.isnan(s[i]):
            on = False
        elif on and v[i] < s[i] * exit_buf:
            on = False
        elif not on and v[i] > s[i]:
            on = True
        out[i] = on
    return out


def _stretch_latch(ratio_arr: np.ndarray, hi: float = 1.20, lo: float = 1.16) -> np.ndarray:
    out, on = np.zeros(len(ratio_arr), dtype=bool), False
    for i in range(len(ratio_arr)):
        v = ratio_arr[i]
        if np.isnan(v):
            on = False
        elif (not on) and (v >= hi):
            on = True
        elif on and (v <= lo):
            on = False
        out[i] = on
    return out


def _donchian_long(px_s: pd.Series, hi_win: int = 55, lo_win: int = 20, tf=None) -> np.ndarray:
    v = px_s.values
    hi = px_s.rolling(hi_win).max().shift(1).values
    lo = px_s.rolling(lo_win).min().shift(1).values
    out, on = np.zeros(len(v), dtype=bool), False
    for i in range(max(hi_win, 50), len(v)):
        if np.isnan(v[i]) or np.isnan(lo[i]):
            on = False
        elif on and v[i] < lo[i]:
            on = False
        elif not on and (True if tf is None else bool(tf[i])) and (not np.isnan(hi[i])) and (v[i] > hi[i]):
            on = True
        out[i] = on
    return out


def _waterfill_cap(arr: np.ndarray, caps: np.ndarray) -> np.ndarray:
    out = arr.copy()
    for _ in range(6):
        over = np.maximum(out - caps[None, :], 0.0)
        if over.max() < 1e-8:
            break
        out = np.minimum(out, caps[None, :])
        excess = over.sum(axis=1, keepdims=True)
        room = (out > 1e-6) & (out < caps[None, :] - 1e-8)
        elig = np.where(room, out, 0.0)
        esum = elig.sum(axis=1, keepdims=True)
        out += np.where(esum > 1e-6, (elig / np.maximum(esum, 1e-6)) * excess, 0.0)
    return out


def _weekly_vt(r_s: pd.Series, target_vol: float = 6.0, floor: float = 0.25) -> np.ndarray:
    rv20 = (r_s.rolling(20).std() * np.sqrt(252) * 100.0).fillna(target_vol).values
    wk = r_s.index.isocalendar().week.to_numpy()
    out, cur = np.ones(len(r_s), dtype=float), 1.0
    for i in range(25, len(r_s)):
        if wk[i] != wk[i - 1]:
            cur = float(np.clip(target_vol / max(rv20[i], 2.0), floor, 1.0))
        out[i] = cur
    return out


def _apply_deadband(raw_w: np.ndarray, band: float = 0.10) -> np.ndarray:
    out, cur = np.zeros(len(raw_w), dtype=float), 0.0
    for i in range(len(raw_w)):
        tgt = 0.0 if np.isnan(raw_w[i]) else float(raw_w[i])
        if (tgt <= 1e-6) or (cur <= 1e-6 and tgt > 1e-6) or (abs(tgt - cur) >= band):
            cur = tgt
        out[i] = cur
    return out


def _load_dja_daily() -> pd.Series:
    """Fetch MeasuringWorth Daily Dow Jones Average (1885–1926) from GitHub mirrors."""
    urls = [
        "https://raw.githubusercontent.com/AllenDowney/ThinkStats/v3/data/DJA.csv",
        "https://raw.githubusercontent.com/AllenDowney/ThinkStats/main/data/DJA.csv",
        "https://raw.githubusercontent.com/fja05680/dow-sp500-100-years/master/DJA.csv",
        "https://raw.githubusercontent.com/fja05680/dow-sp500-100-years/master/DJA-orig.csv",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                text = resp.read().decode("utf-8-sig", errors="ignore")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            hdr_idx = next(
                (i for i, ln in enumerate(lines[:30]) if "date" in ln.lower() and ("," in ln or "\t" in ln)),
                None,
            )
            if hdr_idx is None:
                continue
            df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])))
            df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
            dt_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
            cand = [c for c in df.columns if c != dt_col and not c.lower().startswith("unnamed") and "vol" not in c.lower()]
            px_col = next(
                (c for c in cand if any(k in c.lower() for k in ("adj close", "close", "djia", "dja", "value"))),
                cand[-1],
            )
            try:
                dt = pd.to_datetime(df[dt_col], format="mixed", errors="coerce")
            except TypeError:
                dt = pd.to_datetime(df[dt_col], errors="coerce")
            px = pd.to_numeric(df[px_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
            s = pd.Series(px.values, index=dt).dropna()
            s = s[s > 0]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) > 5000:
                return s
        except Exception:
            continue
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


# ==============================================================================
# CACHED 140-YEAR HISTORICAL DATA BUILDER (STRICT ZERO-LOOKAHEAD)
# ==============================================================================
@st.cache_data(ttl=86400, show_spinner="Loading 1885–Present historical data (MeasuringWorth + Ken French + Shiller + Yahoo)...")
def load_century_data() -> dict:
    # 1. Ken French Daily Factors (1926–Present: Mkt_RF, SMB, HML, RF)
    kf_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    req = urllib.request.Request(kf_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            raw_lines = zf.read(csv_name).decode("latin1").splitlines()

    kf_rows = []
    for line in raw_lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and len(parts[0]) == 8 and parts[0].isdigit():
            kf_rows.append((parts[0], float(parts[1]) / 100.0, float(parts[2]) / 100.0, float(parts[4]) / 100.0))

    kf_df = pd.DataFrame(kf_rows, columns=["Date", "Mkt_RF", "SMB", "RF"])
    kf_df["Date"] = pd.to_datetime(kf_df["Date"], format="%Y%m%d")
    kf_df = kf_df.set_index("Date").sort_index()
    kf_df["R_MKT"] = kf_df["Mkt_RF"] + kf_df["RF"]

    # 2. MeasuringWorth Daily DJA (1885–1926-06-30)
    dja_px = _load_dja_daily()
    has_dja = not dja_px.empty and dja_px.index[0] < pd.Timestamp("1890-01-01")
    dja_pre = dja_px.loc[:"1926-06-30"] if has_dja else pd.Series(dtype=float, index=pd.DatetimeIndex([]))

    # 3. Shiller Monthly 10Y Yield & Monthly Gold (Stamped strictly at Month-End — NO lookahead interpolation!)
    shiller = pd.read_csv("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv")
    shiller["Date"] = pd.to_datetime(shiller["Date"]) + pd.offsets.MonthEnd(0)
    shiller_10y = shiller.groupby("Date")["Long Interest Rate"].last().dropna().sort_index()

    gh_gold = pd.read_csv("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv")
    gh_gold["Date"] = pd.to_datetime(gh_gold["Date"]) + pd.offsets.MonthEnd(0)
    gh_gold_s = gh_gold.groupby("Date")["Price"].last().dropna().sort_index()

    # 4. Yahoo Finance (1962–Present)
    tickers = sorted(set([
        "^GSPC", "^IXIC", "^NDX", "^RUT", "SPY", "IWM", "QQQ", "QLD",
        "GLD", "GC=F", "VUSTX", "TLT", "ZROZ", "AQMIX", "DBMF", "^IRX", "^TNX",
        "HYG", "VWEHX", "IEF", "VFITX", "BNO", "USO", "CL=F", "XLE",
        "PDBC", "DBC", "XME", "XLB", "COPX", "FCX", "HG=F", "GDX", "^XAU",
        "USDU", "UUP", "DX-Y.NYB", "^FVX", "IBIT", "BITU", "BTC-USD", "^VIX",
    ]))
    yf_dl = yf.download(tickers, start="1962-01-01", auto_adjust=True, progress=False, threads=True)
    yf_raw = yf_dl["Close"].copy() if isinstance(yf_dl.columns, pd.MultiIndex) else yf_dl[["Close"]].copy()
    yf_raw.index = pd.to_datetime(yf_raw.index).tz_localize(None).normalize()

    # Unified trading-day index (1885–Present if DJA loaded, else 1926–Present)
    days = dja_pre.index.union(kf_df.index).union(yf_raw["^GSPC"].dropna().index).sort_values()
    yf_c = yf_raw.reindex(days)
    ann_vec = np.where(days < pd.Timestamp("1952-06-01"), 296.0, 252.0)

    # Risk-Free Rate (Synthetic 4.5% pre-1926 -> Ken French RF -> ^IRX)
    rf_dja = pd.Series(0.045 / 296.0, index=dja_pre.index)
    rf_yf = ((1.0 + yf_c["^IRX"].ffill().clip(lower=0.0) / 100.0) ** (1.0 / 252.0)) - 1.0
    rf_s = kf_df["RF"].clip(lower=0.0).reindex(days).combine_first(rf_dja.reindex(days)).combine_first(rf_yf).fillna(0.0)

    # Equity Series: Broad US Market (DJA -> Ken French -> SPY) & Hybrid Nasdaq (QQQ -> ^NDX -> ^IXIC -> Broad)
    r_dja_tr = (dja_pre.pct_change().fillna(0.0) + (0.048 / 296.0)) if has_dja else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    r_broad = (
        kf_df["R_MKT"].reindex(days)
        .combine_first(r_dja_tr.reindex(days))
        .combine_first(yf_c["SPY"].pct_change(fill_method=None))
        .combine_first(yf_c["^GSPC"].pct_change(fill_method=None))
        .fillna(0.0)
    )
    r_hybrid = (
        yf_c["QQQ"].pct_change(fill_method=None)
        .combine_first(yf_c["^NDX"].pct_change(fill_method=None))
        .combine_first(yf_c["^IXIC"].pct_change(fill_method=None))
        .combine_first(r_broad)
        .fillna(0.0)
    )
    r_qld_hyb = yf_c["QLD"].pct_change(fill_method=None).combine_first(
        2.0 * r_hybrid - rf_s - (0.0095 / ann_vec)
    ).clip(-0.95, 0.95).fillna(0.0)
    r_qld_brd = (2.0 * r_broad - rf_s - (0.0095 / ann_vec)).clip(-0.95, 0.95).fillna(0.0)

    # Gold Series (Strictly Causal Month-End ffill pre-2000 -> GC=F -> GLD)
    xau_m_d = gh_gold_s.reindex(days, method="ffill").bfill()
    r_xau_m = xau_m_d.pct_change(fill_method=None).fillna(0.0) - (0.0040 / ann_vec)
    r_gld = (
        yf_c["GLD"].pct_change(fill_method=None)
        .combine_first(yf_c["GC=F"].pct_change(fill_method=None))
        .combine_first(r_xau_m)
        .fillna(0.0)
    )

    # Bond Series (Strictly Causal Shiller Month-End ffill pre-1962 -> ^TNX -> VUSTX -> TLT -> ZROZ)
    y10_sh = shiller_10y.reindex(days, method="ffill")
    y10 = yf_c["^TNX"].combine_first(y10_sh).ffill().bfill().clip(0.3, 20.0) / 100.0
    dy10 = y10.diff().fillna(0.0).clip(-0.02, 0.02)
    y_prev = y10.shift(1).fillna(y10)
    r_10y = ((y_prev / ann_vec) - 7.5 * dy10 + 0.5 * 65.0 * (dy10 ** 2)).clip(-0.12, 0.12)
    r_z_dgs = ((y_prev / ann_vec) - 25.0 * dy10 + 0.5 * 625.0 * (dy10 ** 2) - (0.0015 / ann_vec)).clip(-0.25, 0.25)
    r_z_syn = (
        (rf_s + 1.55 * (yf_c["TLT"].pct_change(fill_method=None) - rf_s))
        .combine_first(rf_s + 1.75 * (yf_c["VUSTX"].pct_change(fill_method=None) - rf_s))
        .combine_first(r_z_dgs)
    )
    r_zroz = yf_c["ZROZ"].pct_change(fill_method=None).combine_first(r_z_syn).fillna(0.0)

    # Breadth Gate (IWM/SPY 2000+ <- ^RUT/^GSPC 1987+ <- Ken French SMB 63d 1926+; NaN pre-1926)
    smb_s = kf_df["SMB"].reindex(days)
    smb_px = (1.0 + smb_s.fillna(0.0)).cumprod() * 100.0
    smb_63 = smb_px.pct_change(63, fill_method=None).where(smb_s.notna(), np.nan)
    breadth_63d = (
        (yf_c["IWM"] / yf_c["SPY"]).pct_change(63, fill_method=None)
        .combine_first((yf_c["^RUT"] / yf_c["^GSPC"]).pct_change(63, fill_method=None))
        .combine_first(smb_63)
    )

    # Sleeve 4a: DBMF / Synthetic 3-Asset 12M TSMOM (Zero pre-1971 Gold)
    gold_active = (days >= pd.Timestamp("1971-08-15")).astype(float)
    tsmom_assets = pd.DataFrame({"EQ": r_broad, "BOND": r_10y, "GOLD": r_gld}, index=days)
    trend_sig = np.sign((1.0 + tsmom_assets).cumprod().pct_change(252)).shift(1).fillna(0.0)
    trend_sig["GOLD"] = trend_sig["GOLD"] * gold_active
    vol_ts = np.maximum(tsmom_assets.rolling(63).std() * np.sqrt(ann_vec)[:, None], 0.03)
    w_ts = (0.07 / vol_ts).clip(0.0, 2.0).shift(1).fillna(0.0)
    r_mf_syn = (trend_sig * w_ts * tsmom_assets.sub(rf_s, axis=0)).sum(axis=1) + rf_s - (0.0085 / ann_vec)
    r_dbmf = (
        yf_c["DBMF"].pct_change(fill_method=None)
        .combine_first(yf_c["AQMIX"].pct_change(fill_method=None) if "AQMIX" in yf_c.columns else pd.Series(np.nan, index=days))
        .combine_first(r_mf_syn)
        .fillna(rf_s)
    )

    # Sleeve 4b: Modern C4-Roth Counterweight (1999+ Real/Proxy ETFs, bridged cleanly to TSMOM pre-1999)
    # Also compute [T2-Credit] inputs (USDU/DXY + Credit Stress) from 1971+
    c4_days = days[days >= pd.Timestamp("1998-01-01")]
    yf_m = yf_c.loc[c4_days]
    rf_m = rf_s.loc[c4_days]

    def stitch_m(chain):
        r = pd.Series(np.nan, index=c4_days)
        for t in chain:
            if t in yf_m.columns and not yf_m[t].dropna().empty:
                r = r.combine_first(yf_m[t].pct_change(fill_method=None))
        return r.fillna(0.0)

    def despike_s(s_in: pd.Series, max_dev: float = 0.10) -> pd.Series:
        s = s_in.ffill()
        return s.where((s / s.rolling(5, min_periods=1).median() - 1.0).abs() <= max_dev, np.nan).ffill().bfill()

    # Full-history DXY/USDU trend & Credit Stress for [T2-Credit] (1971+)
    dxy_full = despike_s(yf_c["DX-Y.NYB"], 0.06) if "DX-Y.NYB" in yf_c.columns else pd.Series(np.nan, index=days)
    r_dxy_tr = dxy_full.pct_change(fill_method=None).clip(-0.06, 0.06) + rf_s - (0.0075 / ann_vec)
    r_usdu_full = (
        yf_c["USDU"].pct_change(fill_method=None)
        .combine_first(yf_c["UUP"].pct_change(fill_method=None))
        .combine_first(r_dxy_tr)
        .fillna(0.0)
    )
    usdu_px_f = (1.0 + r_usdu_full).cumprod() * 100.0
    fvx_full = despike_s(yf_c["^FVX"], 0.25).combine_first(y10 * 100.0)
    usdu_on_full = (
        (days >= pd.Timestamp("1971-08-15"))
        & (fvx_full > fvx_full.rolling(75).mean()).fillna(False).values
        & (usdu_px_f.rolling(50).mean() > usdu_px_f.rolling(200).mean()).fillna(False).values
        & (usdu_px_f > usdu_px_f.rolling(50).mean()).fillna(False).values
    )

    # Credit stress (HYG/IEF 2007+ <- VWEHX/VFITX 1992+ <- VWEHX/10Y 1980+ <- SMB 63d<-3% 1971–80)
    r_hyg_f = yf_c["HYG"].pct_change(fill_method=None).combine_first(yf_c["VWEHX"].pct_change(fill_method=None))
    r_ief_f = yf_c["IEF"].pct_change(fill_method=None).combine_first(yf_c["VFITX"].pct_change(fill_method=None)).combine_first(r_10y)
    has_hy = r_hyg_f.notna()
    hy_px = (1.0 + r_hyg_f.fillna(0.0)).cumprod() * 100.0
    ie_px = (1.0 + r_ief_f.fillna(0.0)).cumprod() * 100.0
    hy_rat = (hy_px / ie_px.replace(0, np.nan)).where(has_hy, np.nan)
    cred_hy = hy_rat < hy_rat.rolling(20).mean()
    cred_smb = (smb_63 < -0.03).fillna(False)
    cred_weak_full = cred_hy.where(hy_rat.notna(), cred_smb).fillna(False).values

    # Build C4-Roth sleeve on 1998–Present
    r_oil = yf_m["BNO"].pct_change(fill_method=None).combine_first(yf_m["USO"].pct_change(fill_method=None)).combine_first(
        yf_m["CL=F"].pct_change(fill_method=None).clip(-0.30, 0.30) + rf_m - 0.0075 / 252.0
    ).combine_first(yf_m["XLE"].pct_change(fill_method=None)).fillna(0.0)
    r_hg = yf_m["HG=F"].pct_change(fill_method=None).clip(-0.15, 0.15).combine_first(yf_m["FCX"].pct_change(fill_method=None)).fillna(0.0)
    r_pdbc = yf_m["PDBC"].pct_change(fill_method=None).combine_first(yf_m["DBC"].pct_change(fill_method=None)).combine_first(
        (r_oil + r_gld.loc[c4_days] + r_hg) / 3.0
    ).fillna(0.0)
    r_xme, r_copx, r_gdx = stitch_m(["XME", "XLB"]), stitch_m(["COPX", "FCX"]), stitch_m(["GDX", "^XAU"])
    r_usdu_m = r_usdu_full.loc[c4_days]
    btc_c = yf_m["BTC-USD"] if "BTC-USD" in yf_m.columns else pd.Series(np.nan, index=c4_days)
    fb = btc_c.first_valid_index()
    r_btc1 = (yf_m["IBIT"].pct_change(fill_method=None) if "IBIT" in yf_m.columns else pd.Series(np.nan, index=c4_days)).combine_first(
        btc_c.pct_change(fill_method=None)
    )
    if fb is not None:
        r_btc1.loc[fb] = 0.0
        r_btc1.loc[r_btc1.index < fb] = np.nan
    r_btc2 = (yf_m["BITU"].pct_change(fill_method=None) if "BITU" in yf_m.columns else pd.Series(np.nan, index=c4_days)).combine_first(
        (2.0 * r_btc1 - rf_m - 0.0173 / 252.0).clip(lower=-0.95)
    )

    px_m = {k: (1.0 + r).cumprod() * 100.0 for k, r in [
        ("XME", r_xme), ("HG", r_hg), ("GDX", r_gdx), ("BNO", r_oil), ("USDU", r_usdu_m), ("BTC", r_btc1.fillna(0.0)),
    ]}
    hy_m = hy_rat.loc[c4_days].ffill()
    cr_dd63 = hy_m / hy_m.rolling(63).max() - 1.0
    cr_h5, cr_h10 = (hy_m > hy_m.rolling(5).mean()).fillna(False), (hy_m > hy_m.rolling(10).mean()).fillna(False)

    def latch_m(bg, tr, inv):
        out, lat = bg.copy(), False
        for i in range(200, len(bg)):
            if bg[i]:
                lat, out[i] = False, True
            else:
                if not lat and tr[i]:
                    lat = True
                elif lat and inv[i]:
                    lat = False
                out[i] = lat
        return out

    sig_xme = latch_m(
        _sma_buf_gate(px_m["XME"], 200, 0.98),
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px_m["XME"] > px_m["XME"].rolling(20).mean())).fillna(False).values,
        ((px_m["XME"] < px_m["XME"].rolling(20).mean()).values & (~cr_h5.values)),
    ).astype(float)
    hg_bno = px_m["HG"] / px_m["BNO"].replace(0, np.nan)
    sig_copx = latch_m(
        _sma_buf_gate(px_m["HG"], 200, 0.98),
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px_m["HG"] > px_m["HG"].rolling(20).mean())).fillna(False).values,
        ((px_m["HG"] < px_m["HG"].rolling(20).mean()).values & (~cr_h5.values)),
    ).astype(float) * np.where((hg_bno > hg_bno.rolling(100).mean()).fillna(True).values, 1.0, 0.5)

    bno_st3 = (
        (px_m["BNO"].pct_change(63, fill_method=None) > 0).fillna(False).values.astype(int)
        + _sma_buf_gate(px_m["BNO"], 200, 0.98).astype(int)
        + (px_m["BNO"].pct_change(252, fill_method=None) > 0).fillna(False).values.astype(int)
    ) >= 2
    vix_m = yf_m["^VIX"].ffill()
    vix_r32 = ((vix_m.rolling(10).max() >= 32.0) & (vix_m < vix_m.rolling(5).mean())).fillna(False).values
    sig_gdx, g_on, g_d, b_st = np.zeros(len(c4_days)), False, 0, 0
    for i in range(200, len(c4_days)):
        b_st = b_st + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_r32[i]:
            g_on, g_d = True, 0
        elif g_on:
            g_d += 1
            if b_st >= 5 or g_d >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0

    sig_bno = _donchian_long(px_m["BNO"], 55, 20, (px_m["BNO"] > px_m["BNO"].rolling(200).mean()).fillna(False).values).astype(float)
    rv20_b = (r_btc1.rolling(20).std() * np.sqrt(252) * 100.0).fillna(60.0).values
    btc_mspd = (
        _donchian_long(px_m["BTC"], 10, 5, (px_m["BTC"] > px_m["BTC"].rolling(50).mean()).fillna(False).values).astype(float)
        + _donchian_long(px_m["BTC"], 20, 10, (px_m["BTC"] > px_m["BTC"].rolling(100).mean()).fillna(False).values).astype(float)
        + _donchian_long(px_m["BTC"], 40, 20, (px_m["BTC"] > px_m["BTC"].rolling(100).mean()).fillna(False).values).astype(float)
    ) / 3.0
    btc_calm, c_on = np.zeros(len(c4_days), dtype=bool), False
    for i in range(25, len(c4_days)):
        if not c_on and rv20_b[i] <= 45.0:
            c_on = True
        elif c_on and rv20_b[i] > 55.0:
            c_on = False
        btc_calm[i] = c_on
    btc_live = c4_days >= pd.Timestamp("2015-07-15")
    sig_btc = np.where(btc_live, np.where((btc_mspd >= 0.99) & btc_calm, 2.0, btc_mspd), 0.0)
    sig_usdu = _apply_deadband(
        np.where(pd.Series(usdu_on_full, index=days).loc[c4_days].values, 1.0, 0.0) * _weekly_vt(r_usdu_m, 6.0, 0.25),
        band=0.10,
    )

    def eval_m(sig, r1, r2=None, s1=5.0, s2=8.0):
        w = pd.Series(sig, index=c4_days).shift(1).fillna(0.0).clip(0.0, 2.0)
        r2v = r2.fillna(0.0) if r2 is not None else (2.0 * r1 - rf_m)
        a2, a1 = np.maximum(w - 1.0, 0.0), np.where(w > 1.0, 2.0 - w, w)
        ac = (1.0 - a2 - a1).clip(lower=0.0)
        cost = (pd.Series(a1, index=c4_days).diff().abs().fillna(0.0) * s1 + pd.Series(a2, index=c4_days).diff().abs().fillna(0.0) * s2) / 10000.0
        return (a2 * r2v) + (a1 * r1.fillna(0.0)) + (ac * rf_m) - cost, w

    rs, wh, us = {}, {}, {}
    for k, sig, rr, sb in [("PDBC", sig_xme, r_pdbc, 5.0), ("XME", sig_xme, r_xme, 6.0), ("COPX", sig_copx, r_copx, 6.0),
                           ("BNO", sig_bno, r_oil, 6.0), ("GDX", sig_gdx, r_gdx, 4.0), ("USDU", sig_usdu, r_usdu_m, 4.0)]:
        rs[k], wh[k] = eval_m(sig, rr, s1=sb)
        us[k] = rr
    rs["REFL"] = 0.50 * rs["PDBC"] + 0.25 * rs["XME"] + 0.25 * rs["COPX"]
    wh["REFL"] = 0.50 * wh["PDBC"] + 0.25 * wh["XME"] + 0.25 * wh["COPX"]
    us["REFL"] = 0.50 * us["PDBC"] + 0.25 * us["XME"] + 0.25 * us["COPX"]
    rs["BTC"], wh["BTC"] = eval_m(sig_btc, r_btc1, r_btc2, s1=4.0, s2=8.0)
    us["BTC"] = r_btc1.where(btc_live, np.nan)

    slv = ["BNO", "REFL", "USDU", "GDX", "BTC"]
    R_df = pd.DataFrame({k: rs[k] for k in slv}).fillna(0.0)
    W_df = pd.DataFrame({k: wh[k] for k in slv}).fillna(0.0)
    U_df = pd.DataFrame({k: us[k] for k in slv})
    inv_v = 1.0 / U_df.rolling(63).std().shift(1).clip(lower=0.003)
    wb = _waterfill_cap(inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0).values, np.array([1.0, 1.0, 0.25, 1.0, 0.20]))
    act = (W_df.abs() > 0.01).astype(float).values
    rw = wb * act
    wp = _waterfill_cap(
        np.where(act.sum(axis=1, keepdims=True) > 0, rw * np.minimum(1.5, 1.0 / np.maximum(rw.sum(axis=1, keepdims=True), 1e-6)), 0.0),
        np.array([1.0, 1.0, 0.35, 1.0, 0.20]),
    )
    r_c4_mod = pd.Series((wp * R_df.values).sum(axis=1), index=c4_days) + (1.0 - pd.Series(wp.sum(axis=1), index=c4_days)).clip(lower=0.0) * rf_m

    # Stitch C4-Roth (1999-01-01+) onto multi-asset TSMOM pre-1999
    r_c4_full = r_c4_mod.loc["1999-01-01":].reindex(days).combine_first(r_mf_syn).fillna(rf_s)

    return {
        "days": days,
        "has_dja": has_dja,
        "ann_vec": ann_vec,
        "rf_s": rf_s,
        "r_broad": r_broad,
        "r_hybrid": r_hybrid,
        "r_qld_hyb": r_qld_hyb,
        "r_qld_brd": r_qld_brd,
        "r_gld": r_gld,
        "r_zroz": r_zroz,
        "r_10y": r_10y,
        "r_dbmf": r_dbmf,
        "r_c4": r_c4_full,
        "breadth_63d": breadth_63d,
        "usdu_on": usdu_on_full,
        "cred_weak": cred_weak_full,
    }


# ==============================================================================
# PROD v2.5 CENTURY ENGINE (STRICT EOD -> t-1 + CALIFORNIA AFTER-TAX SIMULATORS)
# ==============================================================================
def run_century_v25_engine(
    data: dict,
    base_w=(0.55, 0.15, 0.15, 0.15),
    caps=(0.75, 0.35, 0.30, 0.50),
    qld_cap: float = 0.65,
    use_dbmf: bool = False,
    use_stretch_trim: bool = True,
    broad_mkt_only: bool = False,
    start_dt: str = "1929-01-01",
) -> pd.DataFrame:
    days = data["days"]
    n_b, w_warm = len(days), 252
    ann_vec = data["ann_vec"]
    rf_s = data["rf_s"]

    r_eq = data["r_broad"] if broad_mkt_only else data["r_hybrid"]
    r_eq2x = data["r_qld_brd"] if broad_mkt_only else data["r_qld_hyb"]
    r_gld = data["r_gld"]
    r_zroz = data["r_zroz"]
    r_s4 = data["r_dbmf"] if use_dbmf else data["r_c4"]

    q_px = (1.0 + r_eq).cumprod() * 100.0
    g_px = (1.0 + r_gld).cumprod() * 100.0
    z_px = (1.0 + r_zroz).cumprod() * 100.0

    # Month-end trading day schedule (NYSE calendar)
    cal = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(2), freq=_NYSE_BDAY)
    rem_cal = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).cumcount(ascending=False) + 1
    rem_today = rem_cal.reindex(days, method="bfill").fillna(99).values
    rem_next = rem_cal.reindex(days + _NYSE_BDAY, method="bfill").fillna(99).values

    # Sleeve 2: GLD Monthly 2-of-3 + 15%/RV + [T3] 1.5x Mid-Month Brake (0% Pre-Aug 1971)
    # Use max(RV20, RV30) pre-2000 so monthly ffilled gold steps never produce 0% RV20
    g_c, g_s210 = g_px.values, g_px.rolling(210).mean().values
    g_r126, g_r252 = g_px.pct_change(126, fill_method=None).values, g_px.pct_change(252, fill_method=None).values
    g_rv20 = r_gld.rolling(20).std().values * np.sqrt(ann_vec) * 100.0
    g_rv30 = r_gld.rolling(30).std().values * np.sqrt(ann_vec) * 100.0
    g_rv = np.where(days < pd.Timestamp("2000-09-01"), np.fmax(g_rv20, g_rv30), g_rv20)

    e_g_eod = np.zeros(n_b)
    cur_g, lg_rv = 0.0, 15.0
    for i in range(w_warm - 1, n_b):
        if days[i] < pd.Timestamp("1971-08-15"):
            cur_g = 0.0
        elif rem_today[i] == 1:
            votes = float(g_r126[i] > 0) + float(g_c[i] > g_s210[i]) + float(g_r252[i] > 0)
            rvp = g_rv[i] if (g_rv[i] > 1.0 and not np.isnan(g_rv[i])) else 15.0
            lg_rv = rvp
            cur_g = (1.0 if votes >= 2.0 else 0.0) * float(np.clip(15.0 / rvp, 0.25, 1.00))
        elif cur_g > 0.0 and (not np.isnan(g_rv[i])) and (g_rv[i] >= 1.5 * lg_rv):
            cur_g = min(cur_g, float(np.clip(15.0 / g_rv[i], 0.25, 1.00)))
        e_g_eod[i] = cur_g

    # Sleeve 3: ZROZ Monthly 210D x 15%/RV + [T3] 1.5x Brake + Last 5d Flow
    z_c, z_s210 = z_px.values, z_px.rolling(210).mean().values
    z_rv20 = r_zroz.rolling(20).std().values * np.sqrt(ann_vec) * 100.0
    z_rv30 = r_zroz.rolling(30).std().values * np.sqrt(ann_vec) * 100.0
    z_rv = np.where(days < pd.Timestamp("1962-02-01"), np.fmax(z_rv20, z_rv30), z_rv20)

    z_anc_eod = np.zeros(n_b)
    cur_z, lz_rv = 0.0, 15.0
    for i in range(w_warm - 1, n_b):
        if rem_today[i] == 1 and not np.isnan(z_s210[i]):
            rvp = z_rv[i] if (z_rv[i] > 1.0 and not np.isnan(z_rv[i])) else 15.0
            lz_rv = rvp
            cur_z = float(z_c[i] > z_s210[i]) * float(np.clip(15.0 / rvp, 0.25, 1.00))
        elif cur_z > 0.0 and (not np.isnan(z_rv[i])) and (z_rv[i] >= 1.5 * lz_rv):
            cur_z = min(cur_z, float(np.clip(15.0 / z_rv[i], 0.25, 1.00)))
        z_anc_eod[i] = cur_z

    e_z_eod = np.where(rem_next <= 5, 1.0, z_anc_eod)

    # Sleeve 1: Prod v2.5 Equity CleanStack (200D+2% Buf + v2.2 SMB/Breadth + max(RV10,RV20)<=25% + [T2-Credit] + Stretch)
    q_c = q_px.values
    q_sma50 = q_px.rolling(50).mean().values
    q_sma200 = q_px.rolling(200).mean().values
    q_bull_eod = _sma_buf_gate(q_px, 200, 0.98)

    v22_cash = np.where(np.isnan(q_sma50), False, q_c < q_sma50) & (data["breadth_63d"] < -0.05).fillna(False).values
    rv20_q = np.nan_to_num(r_eq.rolling(20).std().values * np.sqrt(ann_vec), nan=0.15)
    rv10_q = np.nan_to_num(r_eq.rolling(10).std().values * np.sqrt(ann_vec), nan=0.15)
    q_hvol_eod = (rv20_q > 0.25) | (rv10_q > 0.25)

    q_st_base = np.where(q_bull_eod, np.where(v22_cash, 0, np.where(q_hvol_eod, 1, 2)), 0)
    t2_active_eod = (z_anc_eod <= 0.01) & data["usdu_on"] & data["cred_weak"]
    q_st_eod = np.where((q_st_base == 2) & t2_active_eod, 1, q_st_base)

    q_ratio_200 = np.where(np.isnan(q_sma200) | (q_sma200 <= 0), np.nan, q_c / q_sma200)
    stretch_fired_eod = (q_st_eod == 2) & (_stretch_latch(q_ratio_200, 1.20, 1.16) if use_stretch_trim else np.zeros(n_b, dtype=bool))

    # Build EOD Weights & Shift Strictly by 1 Day (t-1 Held)
    bw, cap_arr = np.array(base_w, dtype=float), np.array(caps, dtype=float)
    e_q_eod = (q_st_eod != 0).astype(float)
    W_eod = np.zeros((n_b, 4))
    for i in range(w_warm - 1, n_b):
        rc = cap_arr.copy()
        if q_st_eod[i] == 2:
            rc[0] = 0.40 if stretch_fired_eod[i] else qld_cap
        W_eod[i] = _recycle_row(np.array([bw[0] * e_q_eod[i], bw[1] * e_g_eod[i], bw[2] * e_z_eod[i], bw[3] * 1.0]), 1.00, rc)

    W_held = np.roll(W_eod, 1, axis=0); W_held[:w_warm] = 0.0
    q_st_held = np.roll(q_st_eod, 1); q_st_held[:w_warm] = 0
    r_q_act = np.where(q_st_held == 2, r_eq2x.values, np.where(q_st_held == 1, r_eq.values, 0.0))
    q_int_sw = ((np.diff(q_st_held, prepend=q_st_held[0]) != 0) & (q_st_held != 0)).astype(float)

    s4_slip = _SLIP_V25["DBMF"] if use_dbmf else _SLIP_V25["S4_CW"]
    q_bps = np.where(q_st_held == 2, _SLIP_V25["QLD"], np.where(q_st_held == 1, _SLIP_V25["QQQ"], _SLIP_V25["SGOV"]))
    q_bps_prev = np.roll(q_bps, 1); q_bps_prev[0] = q_bps[0]
    dW = np.abs(np.diff(W_held, axis=0, prepend=W_held[0:1]))
    cash_w = np.maximum(0.0, 1.0 - W_held.sum(axis=1))
    dCash = np.abs(np.diff(cash_w, prepend=cash_w[0]))
    cost = (
        dW[:, 0] * q_bps + q_int_sw * W_held[:, 0] * (q_bps + q_bps_prev)
        + dW[:, 1] * _SLIP_V25["GLD"]
        + dW[:, 2] * _SLIP_V25["ZROZ"]
        + dW[:, 3] * s4_slip
        + dCash * _SLIP_V25["SGOV"]
    ) / 10000.0

    port_ret = (W_held[:, 0] * r_q_act) + (W_held[:, 1] * r_gld.values) + (W_held[:, 2] * r_zroz.values) + (W_held[:, 3] * r_s4.values) + (cash_w * rf_s.values) - cost

    hist = pd.DataFrame({
        "Port_Ret": port_ret,
        "Eq_Ret": r_eq.values,
        "Eq2x_Ret": r_eq2x.values,
        "Broad_Ret": data["r_broad"].values,
        "Bond10_Ret": data["r_10y"].values,
        "GLD_Ret": r_gld.values,
        "ZROZ_Ret": r_zroz.values,
        "S4_Ret": r_s4.values,
        "BM6040_Ret": 0.60 * data["r_broad"].values + 0.40 * data["r_10y"].values,
        "RF_D": rf_s.values,
        "Q_State": q_st_held,
        "Q_State_EOD": q_st_eod,
        "W_Q": W_held[:, 0], "W_G": W_held[:, 1], "W_Z": W_held[:, 2], "W_S4": W_held[:, 3], "W_Cash": cash_w,
        "W_Q_EOD": W_eod[:, 0], "W_G_EOD": W_eod[:, 1], "W_Z_EOD": W_eod[:, 2], "W_S4_EOD": W_eod[:, 3],
    }, index=days).iloc[w_warm:]

    return hist.loc[start_dt:]


def _calc_annual_ca_tax(st_pnl, lt_pnl, coll_lt, qual_div, ord_inc, ust_int, sec1256_pnl, tax_p, fed_cf, ca_cf, fed_1256_hist):
    fed_st, fed_lt, fed_coll, niit, ca_ord = tax_p["fed_st"], tax_p["fed_lt"], tax_p["fed_coll"], tax_p["niit"], tax_p["ca_ord"]

    # Federal Section 1256 (60/40 + 3-yr carryback)
    fed_1256_tax, s1256_rem = 0.0, 0.0
    b1256 = 0.60 * (fed_lt + niit) + 0.40 * (fed_st + niit)
    if sec1256_pnl >= 0:
        u = min(fed_cf, sec1256_pnl); fed_cf -= u
        net1256 = sec1256_pnl - u
        fed_1256_tax = net1256 * b1256
        fed_1256_hist.append(net1256)
    else:
        loss, refund = -sec1256_pnl, 0.0
        for k in range(max(0, len(fed_1256_hist) - 3), len(fed_1256_hist)):
            if loss <= 1e-6:
                break
            if fed_1256_hist[k] > 0:
                u = min(fed_1256_hist[k], loss)
                fed_1256_hist[k] -= u; loss -= u; refund += u * b1256
        fed_1256_tax, s1256_rem = -refund, loss
        fed_1256_hist.append(0.0)

    # Federal ST/LT/Collectibles
    net_st = st_pnl - 0.40 * s1256_rem
    net_lt = lt_pnl + coll_lt - 0.60 * s1256_rem
    if net_st > 0 and fed_cf > 0:
        u = min(net_st, fed_cf); net_st -= u; fed_cf -= u
    if net_lt > 0 and fed_cf > 0:
        u = min(net_lt, fed_cf); net_lt -= u; fed_cf -= u
    if net_st < 0 and net_lt > 0:
        u = min(-net_st, net_lt); net_st += u; net_lt -= u
    elif net_lt < 0 and net_st > 0:
        u = min(-net_lt, net_st); net_lt += u; net_st -= u

    fed_cap = 0.0
    if net_st + net_lt < 0:
        tot_l = -(net_st + net_lt)
        ded = min(3000.0, tot_l)
        fed_cf += (tot_l - ded)
        fed_cap = -ded * fed_st
    else:
        if net_st > 0:
            fed_cap += net_st * (fed_st + niit)
        if net_lt > 0:
            cp = min(max(coll_lt, 0.0), net_lt)
            fed_cap += cp * (fed_coll + niit) + (net_lt - cp) * (fed_lt + niit)

    fed_inc = qual_div * (fed_lt + niit) + (ord_inc + ust_int) * (fed_st + niit)

    # California FTB (All cap gains ordinary, no 1256 carryback, UST = 0% CA tax)
    ca_net = st_pnl + lt_pnl + coll_lt + sec1256_pnl
    if ca_net > 0:
        u = min(ca_net, ca_cf); ca_net -= u; ca_cf -= u
        ca_cap = ca_net * ca_ord
    else:
        l_ca = -ca_net
        d_ca = min(3000.0, l_ca)
        ca_cf += (l_ca - d_ca)
        ca_cap = -d_ca * ca_ord
    ca_inc = (qual_div + ord_inc) * ca_ord
    return fed_1256_tax + fed_cap + fed_inc + ca_cap + ca_inc, fed_cf, ca_cf, fed_1256_hist


def _sim_ca_futures_century(hist: pd.DataFrame, tax_p: dict, init_nav: float = 100000.0) -> tuple[pd.Series, float]:
    dates = hist.index
    n = len(dates)
    rf_v = hist["RF_D"].values
    r_q, r_g, r_z, r_s4 = hist["Eq_Ret"].values, hist["GLD_Ret"].values, hist["ZROZ_Ret"].values, hist["S4_Ret"].values
    q_st = hist["Q_State"].values
    W = hist[["W_Q", "W_G", "W_Z", "W_S4"]].values

    ex_q = np.where(q_st == 2, 2.0 * (r_q - rf_v), np.where(q_st == 1, r_q - rf_v, 0.0))
    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1])).sum(axis=1)
    q_sw = ((np.diff(q_st, prepend=q_st[0]) != 0) & (q_st != 0)).astype(float)
    ann_v = np.where(dates < pd.Timestamp("1952-06-01"), 296.0, 252.0)
    fut_cost = (dW * 3.0 + q_sw * W[:, 0] * 4.0) / 10000.0 + (0.0025 / ann_v)
    r_ex = W[:, 0] * ex_q + W[:, 1] * (r_g - rf_v) + W[:, 2] * (r_z - rf_v) + W[:, 3] * (r_s4 - rf_v) - fut_cost

    nav = np.zeros(n)
    cash = init_nav
    s1256 = ust = 0.0
    fed_cf = ca_cf = 0.0
    hist_1256 = []
    for i in range(n):
        tb = cash * rf_v[i]
        fp = cash * r_ex[i]
        cash = max(1.0, cash + tb + fp)
        ust += tb; s1256 += fp
        if (i == n - 1) or (dates[i + 1].year != dates[i].year):
            tax_due, fed_cf, ca_cf, hist_1256 = _calc_annual_ca_tax(0.0, 0.0, 0.0, 0.0, 0.0, ust, s1256, tax_p, fed_cf, ca_cf, hist_1256)
            s1256 = ust = 0.0
            cash = max(1.0, cash - tax_due)
        nav[i] = cash
    nav_s = pd.Series(nav, index=dates)
    return nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0), float(nav_s.iloc[-1])


def _sim_ca_etf_century(hist: pd.DataFrame, tax_p: dict, mode: str, s4_key: str = "S4_CW", init_nav: float = 100000.0) -> tuple[pd.Series, float]:
    """True t-1 daily HIFO tax-lot simulator for Portfolio ETFs, Equity B&H, or 60/40 Benchmark."""
    dates = hist.index
    n = len(dates)
    rf_v = hist["RF_D"].values
    ann_v = np.where(dates < pd.Timestamp("1952-06-01"), 296.0, 252.0)

    if mode == "EQ_BH":
        tkrs = ["QQQ"]
        px_mat = {"QQQ": (1.0 + hist["Eq_Ret"]).cumprod().values * 100.0}
        w_eod = {"QQQ": np.ones(n)}
        rebal_every = False
    elif mode == "BM6040":
        tkrs = ["QQQ", "BOND10"]
        px_mat = {
            "QQQ": (1.0 + hist["Broad_Ret"]).cumprod().values * 100.0,
            "BOND10": (1.0 + hist["Bond10_Ret"]).cumprod().values * 100.0,
        }
        w_eod = {"QQQ": np.full(n, 0.60), "BOND10": np.full(n, 0.40)}
        rebal_every = True
    else:
        tkrs = ["QLD", "QQQ", "GLD", "ZROZ", s4_key]
        px_mat = {
            "QLD": (1.0 + hist["Eq2x_Ret"]).cumprod().values * 100.0,
            "QQQ": (1.0 + hist["Eq_Ret"]).cumprod().values * 100.0,
            "GLD": (1.0 + hist["GLD_Ret"]).cumprod().values * 100.0,
            "ZROZ": (1.0 + hist["ZROZ_Ret"]).cumprod().values * 100.0,
            s4_key: (1.0 + hist["S4_Ret"]).cumprod().values * 100.0,
        }
        qe = hist["Q_State_EOD"].values
        wqe = hist["W_Q_EOD"].values
        w_eod = {
            "QLD": np.where(qe == 2, wqe, 0.0),
            "QQQ": np.where(qe == 1, wqe, 0.0),
            "GLD": hist["W_G_EOD"].values,
            "ZROZ": hist["W_Z_EOD"].values,
            s4_key: hist["W_S4_EOD"].values,
        }
        rebal_every = True

    lots = {t: [] for t in tkrs}
    cash = init_nav
    # Day 0 initial funding
    for t in tkrs:
        iw = float(w_eod[t][0]) if mode != "PORT" else float(
            hist["W_Q"].iloc[0] if (t == "QLD" and hist["Q_State"].iloc[0] == 2) else (
                hist["W_Q"].iloc[0] if (t == "QQQ" and hist["Q_State"].iloc[0] == 1) else (
                    hist["W_G"].iloc[0] if t == "GLD" else (hist["W_Z"].iloc[0] if t == "ZROZ" else hist["W_S4"].iloc[0])
                )
            )
        )
        if iw > 1e-6:
            p0 = px_mat[t][0]
            dlr = init_nav * iw
            lots[t].append([0, dlr / p0, p0])
            cash -= dlr

    st_pnl = lt_pnl = coll_lt = qual_div = ord_inc = ust_int = 0.0
    fed_cf = ca_cf = 0.0
    hist_1256 = []
    nav = np.zeros(n)

    for i in range(n):
        dt = dates[i]
        c_int = cash * rf_v[i]
        cash += c_int; ust_int += c_int
        for t in tkrs:
            lt = lots[t]
            if not lt:
                continue
            sh_tot = sum(x[1] for x in lt)
            dy, dtype = _DIV_YIELD_MAP.get(t, (0.0, "NONE"))
            if dy > 0 and sh_tot > 0:
                d_amt = (sh_tot * px_mat[t][i]) * (dy / ann_v[i])
                if dtype == "QUAL":
                    qual_div += d_amt
                elif dtype == "UST":
                    ust_int += d_amt
                elif dtype == "ORD":
                    ord_inc += d_amt
                add_cb = d_amt / sh_tot
                for x in lt:
                    x[2] += add_cb

        cur_nav = cash + sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs)

        # Rebalance EOD i -> held on day i+1 (for BM6040 rebalance annually at year-end; for PORT use 5% drift band)
        do_rebal_day = rebal_every and (i < n - 1) and (mode == "PORT" or dates[i + 1].year != dt.year)
        if do_rebal_day:
            band = 0.05 if mode == "PORT" else 0.01
            sells, buys = [], []
            for t in tkrs:
                tw = float(w_eod[t][i])
                csh = sum(x[1] for x in lots[t])
                cval = csh * px_mat[t][i]
                cw = cval / cur_nav if cur_nav > 0 else 0.0
                dw = tw - cw
                if (tw <= 1e-6 and csh > 1e-8) or (csh <= 1e-8 and tw > 1e-6) or (abs(dw) >= band):
                    if dw < -1e-5:
                        sells.append((t, min(cval, -dw * cur_nav)))
                    elif dw > 1e-5:
                        buys.append((t, dw * cur_nav))

            for t, s_dlr in sells:
                p = px_mat[t][i]
                sh_s = s_dlr / p
                slip = s_dlr * _SLIP_V25.get(t, 4.0) / 10000.0
                lots[t].sort(key=lambda x: -x[2])
                rem, kept = sh_s, []
                for acq_i, l_sh, l_cb in lots[t]:
                    if rem <= 1e-10:
                        kept.append([acq_i, l_sh, l_cb]); continue
                    tk = min(l_sh, rem); rem -= tk
                    if l_sh - tk > 1e-10:
                        kept.append([acq_i, l_sh - tk, l_cb])
                    pnl = tk * (p - l_cb)
                    if (dt - dates[acq_i]).days > 365:
                        if t == "GLD":
                            coll_lt += pnl
                        else:
                            lt_pnl += pnl
                    else:
                        st_pnl += pnl
                lots[t] = kept
                cash += (s_dlr - slip)

            for t, b_dlr in buys:
                beff = min(b_dlr, max(0.0, cash))
                if beff <= 1e-4:
                    continue
                p = px_mat[t][i]
                slip = beff * _SLIP_V25.get(t, 4.0) / 10000.0
                lots[t].append([i, (beff - slip) / p, p])
                cash -= beff

        # Year-end tax settlement
        if (i == n - 1) or (dates[i + 1].year != dt.year):
            tax_due, fed_cf, ca_cf, hist_1256 = _calc_annual_ca_tax(
                st_pnl, lt_pnl, coll_lt, qual_div, ord_inc, ust_int, 0.0,
                tax_p, fed_cf, ca_cf, hist_1256,
            )
            st_pnl = lt_pnl = coll_lt = qual_div = ord_inc = ust_int = 0.0
            if tax_due > 0:
                if cash >= tax_due:
                    cash -= tax_due
                else:
                    sf = tax_due - cash; cash = 0.0
                    th = sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs)
                    if th > 0:
                        tf = min(0.99, sf / th)
                        for t in tkrs:
                            pn = px_mat[t][i]
                            for x in lots[t]:
                                ss = x[1] * tf; x[1] -= ss
                                pt = ss * (pn - x[2])
                                if (dt - dates[x[0]]).days > 365:
                                    if t == "GLD":
                                        coll_lt += pt
                                    else:
                                        lt_pnl += pt
                                else:
                                    st_pnl += pt
            else:
                cash -= tax_due

        nav[i] = max(1.0, cash + sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs))

    # Terminal 100% liquidation NAV
    l_st, l_lt, l_col = st_pnl, lt_pnl, coll_lt
    for t in tkrs:
        pe = px_mat[t][-1]
        for acq_i, l_sh, l_cb in lots[t]:
            pnl = l_sh * (pe - l_cb)
            if (dates[-1] - dates[acq_i]).days > 365:
                if t == "GLD":
                    l_col += pnl
                else:
                    l_lt += pnl
            else:
                l_st += pnl
    l_tax, _, _, _ = _calc_annual_ca_tax(l_st, l_lt, l_col, 0.0, 0.0, 0.0, 0.0, tax_p, fed_cf, ca_cf, hist_1256)
    end_liq = max(1.0, nav[-1] - max(0.0, l_tax))
    nav_s = pd.Series(nav, index=dates)
    return nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0), float(end_liq)


# ==============================================================================
# METRICS & DRAWDOWN HELPERS (CALENDAR-YEAR & SATURDAY-TRADING ACCURATE)
# ==============================================================================
def _era_metrics(df_rets: pd.DataFrame, rf_series: pd.Series, liq_map: dict = None) -> pd.DataFrame:
    rows = []
    for col in df_rets.columns:
        r = df_rets[col].dropna()
        if len(r) < 30:
            continue
        rf = rf_series.reindex(r.index).fillna(0.0)
        eq = (1.0 + r).cumprod()
        yrs = max((r.index[-1] - r.index[0]).days / 365.25, 0.1)
        eff_ann = float(np.clip(len(r) / yrs, 240.0, 305.0))
        cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -100.0
        vol = r.std(ddof=1) * np.sqrt(eff_ann) * 100.0
        ex = r - rf
        sh = (ex.mean() / ex.std(ddof=1)) * np.sqrt(eff_ann) if ex.std(ddof=1) > 0 else 0.0
        dd_s = eq / eq.cummax() - 1.0
        dd = dd_s.min() * 100.0
        ulc = float(np.sqrt(((dd_s * 100.0) ** 2).mean()))
        row = {
            "Strategy": col,
            "CAGR %": round(cagr, 2),
            "Vol %": round(vol, 1),
            "Sharpe": round(sh, 2),
            "MaxDD %": round(dd, 1),
            "Ulcer": round(ulc, 2),
            "Calmar": round(cagr / abs(dd), 2) if dd < 0 else np.inf,
        }
        if liq_map is not None and col in liq_map:
            liq_cagr = ((liq_map[col] / 100000.0) ** (1.0 / yrs) - 1.0) * 100.0
            row["Liq CAGR %"] = round(liq_cagr, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _top_drawdowns(ret_s: pd.Series, top_n: int = 5) -> pd.DataFrame:
    r = ret_s.dropna()
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    eps, in_dd, pk_dt, ep_s = [], False, r.index[0], None
    for dt, val in dd.items():
        if val < -1e-6 and not in_dd:
            in_dd, ep_s = True, pk_dt
        elif val >= -1e-6 and in_dd:
            sub = dd.loc[ep_s:dt]
            tr = sub.idxmin()
            eps.append({
                "Peak": ep_s.strftime("%Y-%m-%d"), "Trough": tr.strftime("%Y-%m-%d"),
                "Recovered": dt.strftime("%Y-%m-%d"), "Depth %": round(sub.min() * 100.0, 1),
                "UW (Mo)": round((dt - ep_s).days / 30.4, 1),
                "Wst Day %": round(r.loc[ep_s:tr].min() * 100.0, 1),
            })
            in_dd = False
        if not in_dd:
            pk_dt = dt
    if in_dd:
        sub = dd.loc[ep_s:]
        tr = sub.idxmin()
        eps.append({
            "Peak": ep_s.strftime("%Y-%m-%d"), "Trough": tr.strftime("%Y-%m-%d"),
            "Recovered": "OPEN", "Depth %": round(sub.min() * 100.0, 1),
            "UW (Mo)": round((r.index[-1] - ep_s).days / 30.4, 1),
            "Wst Day %": round(r.loc[ep_s:tr].min() * 100.0, 1),
        })
    return pd.DataFrame(eps).sort_values("Depth %").head(top_n).reset_index(drop=True)


# ==============================================================================
# MAIN STREAMLIT RENDERER
# ==============================================================================
def render_century_backtest():
    st.subheader("1886 / 1929–Present Historical Core Stress Test — Prod v2.5")

    st.warning(
        "**Synthetic Historical Backtest Disclaimer:** Pre-ETF performance (1886–2019) is a strictly causal (`t-1`), "
        "zero-lookahead synthetic reconstruction of the **Prod v2.5 core trend, breadth, vol-targeting & macro-gate engine**. "
        "Modern options-tape overlays (`State -1 QID`, `Bot_VIX_T1`, `Z_IBS`) are excluded prior to live ETF/VIX availability."
    )

    # --- GLOBAL CONTROLS (MATCHING MAIN PROD v2.5 TAB) ---
    c1, c2, c3 = st.columns([1.2, 1.3, 1.1])
    tax_mode = c1.radio(
        "Account Tax Mode (Active Across Charts & Tables)",
        ["Tax-Advantaged (Roth / 0% Tax)", "Taxable (California)"],
        horizontal=True,
        key="cent_tax_mode",
    )
    is_taxable_ca = tax_mode.startswith("Taxable")

    use_dbmf = c2.toggle(
        "Use Simplified DBMF Sleeve (Off = C4-Roth Proxy)",
        value=False,
        key="cent_use_dbmf",
        help="OFF: Runs C4-Roth counterweight (1999+ bridged to TSMOM pre-1999) at 55/15/15/15 sizing. "
             "ON: Uses DBMF/TSMOM at DBMF-optimized 50/15/25/10 sizing.",
    )
    use_stretch = c3.toggle(
        "Stretch Trim (Px/200D ≥1.20/≤1.16 → QLD 40%)",
        value=True,
        key="cent_stretch",
    )

    tax_p = None
    ca_vehicle = "Sec 1256 Micro Futures + Direct T-Bills (Optimal)"
    if is_taxable_ca:
        tx1, tx2 = st.columns([1.3, 1.4])
        ca_vehicle = tx1.selectbox(
            "California Taxable Execution Vehicle",
            ["Sec 1256 Micro Futures + Direct T-Bills (Optimal)", "Taxable ETFs (HIFO — Comparison)"],
            index=0,
            key="cent_ca_veh",
        )
        ca_b_lbl = tx2.selectbox("California Tax Bracket (2026/2027)", list(_CA_TAX_BRACKETS.keys()), index=0, key="cent_ca_brk")
        tax_p = _CA_TAX_BRACKETS[ca_b_lbl]

    s1, s2, s3 = st.columns([1.6, 1.0, 1.1])
    active_presets = _DBMF_PRESETS if use_dbmf else _C4_PRESETS
    choice = s1.selectbox(
        "Core Allocation Preset (Auto-Matched to Sleeve 4)",
        list(active_presets.keys()),
        index=0,
        key=f"cent_preset_{'dbmf' if use_dbmf else 'c4'}",
    )
    span_choice = s2.radio(
        "Historical Start",
        ["1929–Present (Exact Ken French)", "1886–Present (140Y Incl. DJA)"],
        index=0,
        horizontal=False,
        key="cent_span",
    )
    eq_basis = s3.radio(
        "Equity Index Basis",
        ["Prod v2.5 Hybrid (QQQ ← ^NDX ← Mkt)", "Broad US Market Only (Apples-to-Apples)"],
        index=0,
        horizontal=False,
        key="cent_eq_basis",
    )

    base_w, caps, qld_cap = active_presets[choice]
    start_dt = "1886-03-01" if span_choice.startswith("1886") else "1929-01-01"
    broad_only = eq_basis.startswith("Broad")

    with st.expander("Methodology, Prod v2.5 Upgrades & Zero-Lookahead Audit Notes", expanded=False):
        st.markdown("""
- **Prod v2.5 Core Upgrades Included:**
  - **`v2.3` Asymmetric `2.0%` 200D Exit Buffer** & **`v2.5` `max(RV10, RV20) ≤ 25%`** (annualized at `296` days/yr pre-June 1952 to account for Saturday NYSE sessions).
  - **`v2.2` Breadth Gate Back to 1926:** Stitches `IWM/SPY` (`2000+`) $\\leftarrow$ `^RUT/^GSPC` (`1987+`) $\\leftarrow$ **Ken French Daily `SMB` 63d** (`1926–1987`, inactive pre-1926).
  - **`[T2-Credit]` Rate-Shock Gate (`1971+`):** De-levers `2x → 1x` when `ZROZ` Monthly Anchor is OFF, `USDU`/`DXY` dual trend + 5Y/10Y yield trend is ON, and Credit (`HYG/IEF` $\\leftarrow$ `VWEHX/7Y` $\\leftarrow$ `SMB<-3%`) is weak.
  - **`Stretch Trim` (`Row 10`):** When `Px/200D ≥ 1.20` (re-arm `≤ 1.16`), caps `2x` sleeve at `40%` and recycles `+25%` into active non-equity sleeves.
  - **`[T3]` Mid-Month `1.5×` Down-Only Vol Brake:** Applied to both `GLD` and `ZROZ` alongside monthly `15%/RV` vol-targeting.
- **Zero-Lookahead Data Alignment:** Monthly Shiller 10Y yields (`1871–1962`) and pre-2000 monthly gold are stamped strictly at **Month-End and forward-filled** (no linear `interpolate("time")` lookahead), with a `30d` rolling vol floor during monthly-step eras.
- **Regime Constraints:** Gold is forced to `0%` prior to August 15, 1971 (Executive Order 6102 / Bretton Woods gold peg); `1886–1926` uses MeasuringWorth Daily Dow Jones (`DJA.csv`, est. `4.8%` div / `4.5%` Rf).
- **Sleeve 4 Bridge:** `C4-Roth` mode runs live/proxy `C4-Roth` (`BNO`, `PDBC`/`XME`/`COPX`, `GDX`, `USDU`, `BTC`) from `1999+` bridged cleanly to 3-asset 12M TSMOM pre-1999; `DBMF` mode runs `DBMF ← AQMIX ← TSMOM` with DBMF-optimized `50/15/25/10` weights.
- **California After-Tax Mode:** Applies exact annual Federal + California FTB tax settlements directly against compounding NAV for both the portfolio (`Sec 1256` 60/40 + 0% CA tax on T-bills, or HIFO ETFs) and `Equity B&H` / `60/40` benchmarks.
        """)

    if not st.checkbox("Load Historical Century Backtest (Downloads Ken French + Shiller + MeasuringWorth + Yahoo)", value=False, key="cent_load"):
        return

    data = load_century_data()
    if start_dt == "1886-03-01" and not data["has_dja"]:
        st.warning("MeasuringWorth DJA mirror unavailable; starting from 1929-01-01 (Ken French Daily).")
        start_dt = "1929-01-01"

    hist = run_century_v25_engine(
        data,
        base_w=base_w,
        caps=caps,
        qld_cap=qld_cap,
        use_dbmf=use_dbmf,
        use_stretch_trim=use_stretch,
        broad_mkt_only=broad_only,
        start_dt=start_dt,
    )

    w_str = "/".join(str(int(w * 100)) for w in base_w)
    s4_tag = "DBMF" if use_dbmf else "C4-Roth"
    tax_tag = (
        f"CA {'Sec 1256 Futures' if ca_vehicle.startswith('Sec 1256') else 'Taxable ETFs'}"
        if is_taxable_ca else "Roth 0%"
    )
    port_lbl = f"Prod v2.5 Core ({w_str} {s4_tag} | {tax_tag})"
    eq_lbl = "Broad US Mkt B&H" if broad_only else "Equity B&H (Hybrid)"
    bm_lbl = "60/40 Benchmark"

    liq_map = None
    if is_taxable_ca:
        s4_key = "DBMF" if use_dbmf else "S4_CW"
        if ca_vehicle.startswith("Sec 1256"):
            r_port_eff, liq_p = _sim_ca_futures_century(hist, tax_p)
        else:
            r_port_eff, liq_p = _sim_ca_etf_century(hist, tax_p, mode="PORT", s4_key=s4_key)
        r_eq_eff, liq_eq = _sim_ca_etf_century(hist, tax_p, mode="EQ_BH")
        r_bm_eff, liq_bm = _sim_ca_etf_century(hist, tax_p, mode="BM6040")
        liq_map = {port_lbl: liq_p, eq_lbl: liq_eq, bm_lbl: liq_bm}
        st.info(
            f"**California After-Tax Compounding Active ({ca_vehicle}):** All curves, drawdowns, and era tables reflect "
            f"net-of-tax NAV returns (Full-Span Post-Liquidation CAGR included on the headline table below)."
        )
    else:
        r_port_eff, r_eq_eff, r_bm_eff = hist["Port_Ret"], hist["Eq_Ret"], hist["BM6040_Ret"]

    df_ret = pd.DataFrame({
        port_lbl: r_port_eff,
        eq_lbl: r_eq_eff,
        bm_lbl: r_bm_eff,
    }, index=hist.index)
    rf_s = hist["RF_D"]

    # 1. Log-Scale Equity Curve
    eq = (1.0 + df_ret).cumprod()
    fig = go.Figure()
    for col, color in [(port_lbl, "#00d4aa"), (eq_lbl, "#ff6b6b"), (bm_lbl, "#8b949e")]:
        fig.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, line=dict(color=color, width=2.2 if col == port_lbl else 1.3)))
    fig.update_layout(
        title=f"Growth of $1 ({start_dt[:4]}–Present, Log Scale — {tax_tag})",
        yaxis_type="log",
        yaxis_title="Cumulative Value ($)",
        template="plotly_dark",
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # 2. Underwater Drawdown Comparison & Top 5 Drawdowns
    dd_port = (eq[port_lbl] / eq[port_lbl].cummax() - 1.0) * 100.0
    dd_eq = (eq[eq_lbl] / eq[eq_lbl].cummax() - 1.0) * 100.0
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd_eq.index, y=dd_eq, name=f"{eq_lbl} DD%", fill="tozeroy", line=dict(color="rgba(255,107,107,0.45)", width=1)))
    fig_dd.add_trace(go.Scatter(x=dd_port.index, y=dd_port, name=f"{port_lbl} DD%", fill="tozeroy", line=dict(color="#00d4aa", width=1.6)))
    fig_dd.update_layout(
        title="Underwater Drawdown Comparison (%)",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
        height=280,
        margin=dict(l=20, r=20, t=35, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    with st.expander(f"Top 5 Historical Drawdowns — {port_lbl}", expanded=False):
        st.dataframe(_top_drawdowns(r_port_eff, 5), use_container_width=True, hide_index=True)

    # 3. Era-by-Era Tables
    eras = [(f"Full Span ({start_dt[:4]}–Present)", start_dt, None, True)]
    if start_dt == "1886-03-01":
        eras.append(("Pre-Fed, Panics & WWI (1886–1928)", "1886-03-01", "1928-12-31", False))
    eras.extend([
        ("Depression, WWII & Gold Peg (1929–1971)", "1929-01-01", "1971-08-14", False),
        ("Stagflation, Volcker & 90s Boom (1971–1999)", "1971-08-15", "1999-12-31", False),
        ("Dot-Com & GFC Lost Decade (2000–2012)", "2000-01-01", "2012-12-31", False),
        ("Modern ETF & AI Cycle (2012–Present)", "2012-01-01", None, False),
    ])

    for title, s_dt, e_dt, is_full in eras:
        st.markdown(f"**{title}**")
        st.dataframe(
            _era_metrics(df_ret.loc[s_dt:e_dt], rf_s.loc[s_dt:e_dt], liq_map=liq_map if is_full else None),
            use_container_width=True,
            hide_index=True,
        )


# Preserve direct execution for Streamlit multi-page / st.Page compatibility
render_century_backtest()
