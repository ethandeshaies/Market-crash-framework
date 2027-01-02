import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import altair as alt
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
# NYSE MARKET HOLIDAY CALENDAR, FRICTION & CALIFORNIA TAX PROFILES
# ==============================================================================
class NYSEHolidayCalendar(AbstractHolidayCalendar):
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


NYSE_BDAY = CustomBusinessDay(calendar=NYSEHolidayCalendar())

# Realistic per-asset one-way friction (bps: live spread + EOD close timing drift)
SLIP_MAP_V25 = {
    "QQQ": 3.0,
    "QLD": 6.0,
    "QID": 8.0,
    "GLD": 3.0,
    "ZROZ": 10.0,
    "DBMF": 6.0,
    "S4_CW": 6.0,
    "SGOV": 1.0,
}

# Approximate annual distribution yields embedded inside auto_adjust=True ETF total returns
DIV_YIELD_MAP = {
    "QQQ": (0.006, "QUAL"),
    "QLD": (0.003, "ORD"),
    "QID": (0.030, "ORD"),
    "GLD": (0.000, "NONE"),
    "ZROZ": (0.038, "UST"),
    "DBMF": (0.035, "ORD"),
    "S4_CW": (0.015, "ORD"),
    "SGOV": (0.000, "UST"),  # Uses live ^IRX RF_D
}

# 2026 / 2027 Federal + California FTB Tax Profiles
CA_TAX_BRACKETS = {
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

# CME Micro Futures Specifications (Approximate Overnight Initial Margins)
FUTURES_SPECS = {
    "/MNQ": {"name": "Micro Nasdaq-100",    "mult": 2.0,    "margin": 4740.0, "src": ("NQ=F", "^NDX"), "fallback": 28000.0},
    "/MGC": {"name": "Micro Gold",          "mult": 10.0,   "margin": 2470.0, "src": ("GC=F",),        "fallback": 3580.0},
    "/MWN": {"name": "Micro Ultra T-Bond",  "mult": 100.0,  "margin": 640.0,  "src": ("UB=F", "ZB=F"), "fallback": 107.25},
    "/MCL": {"name": "Micro WTI Crude",     "mult": 100.0,  "margin": 650.0,  "src": ("CL=F",),        "fallback": 80.0},
    "/MHG": {"name": "Micro Copper",        "mult": 2500.0, "margin": 1265.0, "src": ("HG=F",),        "fallback": 5.50},
    "/MBT": {"name": "Micro Bitcoin (0.1)", "mult": 0.10,   "margin": 2000.0, "src": ("BTC-USD",),     "fallback": 49300.0},
}

C4_WEIGHT_PRESETS = {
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

DBMF_WEIGHT_PRESETS = {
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


def build_rem_trading_days(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.Series:
    """Map each NYSE trading day to remaining trading days in its month (incl. itself)."""
    cal = pd.date_range(start_dt, end_dt + pd.offsets.MonthEnd(2), freq=NYSE_BDAY)
    s = pd.Series(cal, index=cal)
    return s.groupby([cal.year, cal.month]).cumcount(ascending=False) + 1


def chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


# ==============================================================================
# SIGNAL PRIMITIVES
# ==============================================================================
def calc_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))


def sma_buf_gate(px_s: pd.Series, win: int = 200, exit_buf: float = 0.98) -> np.ndarray:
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


def stretch_latch(ratio_arr: np.ndarray, hi: float = 1.20, lo: float = 1.16) -> np.ndarray:
    """Hysteresis latch: arms when Px/SMA200 >= hi, clears when <= lo."""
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


def donchian_long(px_s: pd.Series, hi_win: int = 55, lo_win: int = 20, trend_filter=None) -> np.ndarray:
    v = px_s.values
    hi = px_s.rolling(hi_win).max().shift(1).values
    lo = px_s.rolling(lo_win).min().shift(1).values
    out, on = np.zeros(len(v), dtype=bool), False
    for i in range(max(hi_win, 50), len(v)):
        if np.isnan(v[i]) or np.isnan(lo[i]):
            on = False
        elif on:
            if v[i] < lo[i]:
                on = False
        else:
            tf = True if trend_filter is None else bool(trend_filter[i])
            if tf and (not np.isnan(hi[i])) and (v[i] > hi[i]):
                on = True
        out[i] = on
    return out


def apply_deadband(raw_w: np.ndarray, band: float = 0.10) -> np.ndarray:
    out, cur = np.zeros(len(raw_w), dtype=float), 0.0
    for i in range(len(raw_w)):
        tgt = 0.0 if np.isnan(raw_w[i]) else float(raw_w[i])
        if (tgt <= 1e-6) or (cur <= 1e-6 and tgt > 1e-6) or (abs(tgt - cur) >= band):
            cur = tgt
        out[i] = cur
    return out


def weekly_vt(r_s: pd.Series, target_vol: float = 6.0, floor: float = 0.25) -> np.ndarray:
    rv20 = (r_s.rolling(20).std() * np.sqrt(252) * 100.0).fillna(target_vol).values
    wk = r_s.index.isocalendar().week.to_numpy()
    out, cur = np.ones(len(r_s), dtype=float), 1.0
    for i in range(25, len(r_s)):
        if wk[i] != wk[i - 1]:
            cur = float(np.clip(target_vol / max(rv20[i], 2.0), floor, 1.0))
        out[i] = cur
    return out


def waterfill_cap(arr: np.ndarray, caps: np.ndarray) -> np.ndarray:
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


def recycle_weights_row(raw_w: np.ndarray, recycle_pct: float, caps: np.ndarray) -> np.ndarray:
    """Clamp to caps first (so 40% Stretch Trim / 50% QID frees capital), then recycle pro-rata."""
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


# ==============================================================================
# DATA LOADER (SINGLE CACHED DOWNLOAD: REAL ETFs + 27Y EXTENDED + C4-ROTH + FUTURES)
# ==============================================================================
@st.cache_data(ttl=900, show_spinner="Fetching live ETF, C4-Roth, Futures & 1998–Present proxy data...")
def load_all_market_data():
    tickers = sorted(set([
        "^GSPC", "^NDX", "^RUT", "QQQ", "QLD", "QID", "SPY", "IWM",
        "GC=F", "GLD", "VUSTX", "TLT", "ZROZ", "AQMIX", "DBMF", "SGOV",
        "^VIX", "^VIX3M", "^IRX", "HYG", "VWEHX", "IEF", "VFITX",
        "XME", "XLB", "DBC", "PDBC", "COPX", "FCX", "HG=F",
        "BNO", "USO", "CL=F", "XLE", "GDX", "^XAU",
        "IBIT", "BITU", "BTC-USD", "UUP", "USDU", "DX-Y.NYB", "^FVX",
        "NQ=F", "UB=F", "ZB=F",
    ]))
    raw = yf.download(tickers, start="1998-01-01", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    def extract_field(name: str) -> pd.DataFrame:
        if isinstance(raw.columns, pd.MultiIndex):
            out = raw[name].copy() if name in raw.columns.get_level_values(0) else raw.xs(name, axis=1, level=-1).copy()
        else:
            out = raw[[name]].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        return out.sort_index()

    close = extract_field("Close")
    high = extract_field("High")
    low = extract_field("Low")

    # Live latest prices for ETFs & Micro Futures sizing
    live_px = {}
    for tkr in close.columns:
        s = close[tkr].dropna()
        if not s.empty:
            live_px[tkr] = float(s.iloc[-1])
    live_px.setdefault("SGOV", 100.50)

    # 1. REAL-ETF DATAFRAME (2009-11-04 -> Present)
    real_req = ["^GSPC", "QQQ", "QLD", "SPY", "IWM", "GLD", "ZROZ", "^VIX", "^VIX3M"]
    real_days = close[real_req].dropna().index
    c_r, h_r, l_r = close.loc[real_days], high.loc[real_days], low.loc[real_days]
    rf_real_d = (1.0 + c_r["^IRX"].ffill().bfill().fillna(0.0).clip(lower=0.0).values / 100.0) ** (1.0 / 252.0) - 1.0
    rf_real_s = pd.Series(rf_real_d, index=real_days)

    r_qqq_r = c_r["QQQ"].pct_change(fill_method=None).fillna(0.0)
    r_qld_r = c_r["QLD"].pct_change(fill_method=None).fillna(0.0)
    r_qid_r = c_r["QID"].pct_change(fill_method=None).combine_first(
        (-2.0 * r_qqq_r + rf_real_s - 0.0140 / 252.0).clip(lower=-0.95)
    ).fillna(0.0)
    r_mf_real = (
        c_r["DBMF"].pct_change(fill_method=None)
        .combine_first(c_r["AQMIX"].pct_change(fill_method=None) if "AQMIX" in c_r.columns else pd.Series(np.nan, index=real_days))
        .fillna(rf_real_s)
    )

    df_real = pd.DataFrame({
        "Q_Close": c_r["QQQ"],
        "SPY": c_r["SPY"],
        "Breadth_63d": (c_r["IWM"] / c_r["SPY"]).pct_change(63, fill_method=None),
        "G_Close": c_r["GLD"],
        "Z_Close": c_r["ZROZ"],
        "VIX": c_r["^VIX"],
        "VIX_High": h_r["^VIX"],
        "VIX_Rat": c_r["^VIX"] / c_r["^VIX3M"],
        "R_QQQ": r_qqq_r,
        "R_QLD": r_qld_r,
        "R_QID": r_qid_r,
        "R_SPY": c_r["SPY"].pct_change(fill_method=None).fillna(0.0),
        "R_GLD": c_r["GLD"].pct_change(fill_method=None).fillna(0.0),
        "R_ZROZ": c_r["ZROZ"].pct_change(fill_method=None).fillna(0.0),
        "R_DBMF": r_mf_real,
        "Q_IBS": (c_r["QQQ"] - l_r["QQQ"]) / (h_r["QQQ"] - l_r["QQQ"]).replace(0, np.nan),
        "Z_IBS": (c_r["ZROZ"] - l_r["ZROZ"]) / (h_r["ZROZ"] - l_r["ZROZ"]).replace(0, np.nan),
        "RF_D": rf_real_d,
    }, index=real_days)

    # 2. EXTENDED PROXY DATAFRAME (1998-01-02 -> Present; eval starts 2000-01-01)
    ext_days = close[["^GSPC", "^NDX", "SPY", "^VIX"]].dropna().index
    c_e, h_e, l_e = close.loc[ext_days], high.loc[ext_days], low.loc[ext_days]
    rf_ext_d = (1.0 + c_e["^IRX"].ffill().bfill().fillna(0.0).clip(lower=0.0).values / 100.0) ** (1.0 / 252.0) - 1.0
    rf_ext_s = pd.Series(rf_ext_d, index=ext_days)

    r_qqq_e = c_e["QQQ"].pct_change(fill_method=None).combine_first(c_e["^NDX"].pct_change(fill_method=None)).fillna(0.0)
    r_qld_e = c_e["QLD"].pct_change(fill_method=None).combine_first(2.0 * r_qqq_e - rf_ext_s - (0.0095 / 252.0)).fillna(0.0)
    r_qid_e = c_e["QID"].pct_change(fill_method=None).combine_first(
        (-2.0 * r_qqq_e + rf_ext_s - (0.0140 / 252.0)).clip(lower=-0.95)
    ).fillna(0.0)
    r_gld_e = c_e["GLD"].pct_change(fill_method=None).combine_first(c_e["GC=F"].pct_change(fill_method=None)).fillna(0.0)
    r_z_syn = (rf_ext_s + 1.55 * (c_e["TLT"].pct_change(fill_method=None) - rf_ext_s)).combine_first(
        rf_ext_s + 1.75 * (c_e["VUSTX"].pct_change(fill_method=None) - rf_ext_s)
    )
    r_zroz_e = c_e["ZROZ"].pct_change(fill_method=None).combine_first(r_z_syn).fillna(0.0)
    r_mf_ext = (
        c_e["DBMF"].pct_change(fill_method=None)
        .combine_first(c_e["AQMIX"].pct_change(fill_method=None) if "AQMIX" in c_e.columns else pd.Series(np.nan, index=ext_days))
        .fillna(rf_ext_s)
    )

    df_ext = pd.DataFrame({
        "Q_Close": (1.0 + r_qqq_e).cumprod() * 100.0,
        "SPY": c_e["SPY"],
        "Breadth_63d": (c_e["IWM"] / c_e["SPY"]).pct_change(63, fill_method=None).combine_first(
            (c_e["^RUT"] / c_e["^GSPC"]).pct_change(63, fill_method=None)
        ),
        "G_Close": (1.0 + r_gld_e).cumprod() * 100.0,
        "Z_Close": (1.0 + r_zroz_e).cumprod() * 100.0,
        "VIX": c_e["^VIX"],
        "VIX_High": h_e["^VIX"],
        "VIX_Rat": (c_e["^VIX"] / c_e["^VIX3M"]).combine_first(c_e["^VIX"] / c_e["^VIX"].rolling(63).mean()),
        "R_QQQ": r_qqq_e,
        "R_QLD": r_qld_e,
        "R_QID": r_qid_e,
        "R_SPY": c_e["SPY"].pct_change(fill_method=None).fillna(0.0),
        "R_GLD": r_gld_e,
        "R_ZROZ": r_zroz_e,
        "R_DBMF": r_mf_ext,
        "Q_IBS": ((c_e["QQQ"] - l_e["QQQ"]) / (h_e["QQQ"] - l_e["QQQ"]).replace(0, np.nan)).combine_first(
            (c_e["^NDX"] - l_e["^NDX"]) / (h_e["^NDX"] - l_e["^NDX"]).replace(0, np.nan)
        ),
        "Z_IBS": ((c_e["ZROZ"] - l_e["ZROZ"]) / (h_e["ZROZ"] - l_e["ZROZ"]).replace(0, np.nan)).combine_first(
            (c_e["TLT"] - l_e["TLT"]) / (h_e["TLT"] - l_e["TLT"]).replace(0, np.nan)
        ),
        "RF_D": rf_ext_d,
    }, index=ext_days)

    # 3. BUILD C4-ROTH COUNTERWEIGHT & MACRO GATES ([T2-Credit] HYG/IEF + USDU)
    def despike_e(tkr: str, max_dev: float = 0.12) -> pd.Series:
        s = close[tkr].reindex(ext_days).ffill()
        return s.where((s / s.rolling(5, min_periods=1).median() - 1.0).abs() <= max_dev, np.nan).ffill().bfill()

    def stitch_e(chain: list[str]) -> pd.Series:
        r = pd.Series(np.nan, index=ext_days)
        for t in chain:
            if t in close.columns and not close[t].dropna().empty:
                r = r.combine_first(close[t].reindex(ext_days).pct_change(fill_method=None))
        return r.fillna(0.0)

    def stitch_e_ibs(chain: list[str]) -> np.ndarray:
        out = pd.Series(np.nan, index=ext_days)
        for t in chain:
            if t in close.columns and t in high.columns and t in low.columns:
                c, h, l = close[t].reindex(ext_days), high[t].reindex(ext_days), low[t].reindex(ext_days)
                out = out.combine_first((c - l) / (h - l).replace(0, np.nan))
        return out.fillna(0.5).values

    def build_latch(base_g: np.ndarray, trig: np.ndarray, inval: np.ndarray) -> np.ndarray:
        out, lat = base_g.copy(), False
        for i in range(200, len(base_g)):
            if base_g[i]:
                lat, out[i] = False, True
            else:
                if not lat and trig[i]:
                    lat = True
                elif lat and inval[i]:
                    lat = False
                out[i] = lat
        return out

    def vol_ob_cutter(px_s: pd.Series, ibs_chain: list[str], rv_thresh: float) -> np.ndarray:
        rv20 = (px_s.pct_change(fill_method=None).fillna(0.0).rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
        ibs, r2, r14 = stitch_e_ibs(ibs_chain), calc_rsi(px_s, 2).values, calc_rsi(px_s, 14).values
        v, s3 = px_s.values, px_s.rolling(3).mean().values
        out, f = np.zeros(len(px_s), dtype=bool), False
        for i in range(20, len(px_s)):
            if not f and (((r2[i] >= 90) and (ibs[i] >= 0.85)) or (r14[i] >= 80)) and (rv20[i] >= rv_thresh):
                f = True
            elif f and (v[i] < s3[i]):
                f = False
            out[i] = f
        return out

    def bull_rsi2_dip(px_s: pd.Series, tf: np.ndarray, rv20_arr: np.ndarray, max_rv: float = 60.0) -> np.ndarray:
        v, r2, s5 = px_s.values, calc_rsi(px_s, 2).values, px_s.rolling(5).mean().values
        out, on, hold = np.zeros(len(v), dtype=bool), False, 0
        for i in range(50, len(v)):
            if np.isnan(v[i]) or np.isnan(r2[i]) or np.isnan(s5[i]):
                on, hold = False, 0
            elif on:
                hold += 1
                if (v[i] > s5[i]) or (r2[i] >= 75.0) or (hold >= 7) or (not bool(tf[i])):
                    on, hold = False, 0
            elif bool(tf[i]) and (rv20_arr[i] < max_rv) and (r2[i] <= 15.0):
                on, hold = True, 0
            out[i] = on
        return out

    def eval_cw(sig: np.ndarray, r_1x: pd.Series, r_2x: pd.Series = None, s1: float = 5.0, s2: float = 8.0):
        eod_w = pd.Series(sig, index=ext_days).astype(float).fillna(0.0).clip(0.0, 2.0)
        w = eod_w.shift(1).fillna(0.0)
        r1 = r_1x.fillna(0.0)
        r2 = r_2x.fillna(0.0) if r_2x is not None else (2.0 * r1 - rf_ext_s)
        a2, a1 = np.maximum(w - 1.0, 0.0), np.where(w > 1.0, 2.0 - w, w)
        ac = (1.0 - a2 - a1).clip(lower=0.0)
        cost = (
            pd.Series(a1, index=ext_days).diff().abs().fillna(0.0) * s1
            + pd.Series(a2, index=ext_days).diff().abs().fillna(0.0) * s2
        ) / 10000.0
        return (a2 * r2) + (a1 * r1) + (ac * rf_ext_s) - cost, w, eod_w

    r_oil = close["BNO"].reindex(ext_days).pct_change(fill_method=None).combine_first(
        close["USO"].reindex(ext_days).pct_change(fill_method=None)
    ).combine_first(
        close["CL=F"].reindex(ext_days).pct_change(fill_method=None).clip(-0.30, 0.30) + rf_ext_s - 0.0075 / 252.0
    ).combine_first(close["XLE"].reindex(ext_days).pct_change(fill_method=None)).fillna(0.0)
    r_hg = close["HG=F"].reindex(ext_days).pct_change(fill_method=None).clip(-0.15, 0.15).combine_first(
        close["FCX"].reindex(ext_days).pct_change(fill_method=None)
    ).fillna(0.0)
    r_dbc = close["DBC"].reindex(ext_days).pct_change(fill_method=None).combine_first((r_oil + r_gld_e + r_hg) / 3.0).fillna(0.0)
    r_pdbc = close["PDBC"].reindex(ext_days).pct_change(fill_method=None).combine_first(r_dbc).fillna(0.0)
    r_xme, r_copx, r_gdx = stitch_e(["XME", "XLB"]), stitch_e(["COPX", "FCX"]), stitch_e(["GDX", "^XAU"])
    r_hyg, r_ief = stitch_e(["HYG", "VWEHX"]), stitch_e(["IEF", "VFITX"])
    r_dxy_tr = despike_e("DX-Y.NYB", 0.06).pct_change(fill_method=None).clip(-0.06, 0.06) + rf_ext_s - 0.0075 / 252.0
    r_usdu = close["USDU"].reindex(ext_days).pct_change(fill_method=None).combine_first(
        close["UUP"].reindex(ext_days).pct_change(fill_method=None)
    ).combine_first(r_dxy_tr).fillna(0.0)

    btc_c = close["BTC-USD"].reindex(ext_days) if "BTC-USD" in close.columns else pd.Series(np.nan, index=ext_days)
    first_btc = btc_c.first_valid_index()
    r_btc_1x = (
        close["IBIT"].reindex(ext_days).pct_change(fill_method=None) if "IBIT" in close.columns else pd.Series(np.nan, index=ext_days)
    ).combine_first(btc_c.pct_change(fill_method=None))
    if first_btc is not None:
        r_btc_1x.loc[first_btc] = 0.0
        r_btc_1x.loc[r_btc_1x.index < first_btc] = np.nan
    r_btc_2x = (
        close["BITU"].reindex(ext_days).pct_change(fill_method=None) if "BITU" in close.columns else pd.Series(np.nan, index=ext_days)
    ).combine_first((2.0 * r_btc_1x - rf_ext_s - 0.0173 / 252.0).clip(lower=-0.95))

    px_e = {k: (1.0 + r).cumprod() * 100.0 for k, r in [
        ("HYG", r_hyg), ("IEF", r_ief), ("XME", r_xme), ("HG", r_hg),
        ("GDX", r_gdx), ("BNO", r_oil), ("USDU", r_usdu), ("BTC", r_btc_1x.fillna(0.0)),
    ]}
    px_e["FVX"] = despike_e("^FVX", 0.25)

    hyg_ief = px_e["HYG"] / px_e["IEF"].replace(0, np.nan)
    cred_weak_eod = (hyg_ief < hyg_ief.rolling(20).mean()).fillna(False)
    hyg_ief_vs20_pct = float((hyg_ief.iloc[-1] / hyg_ief.rolling(20).mean().iloc[-1] - 1.0) * 100.0)
    cr_dd63 = hyg_ief / hyg_ief.rolling(63).max() - 1.0
    cr_h5 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False)
    cr_h10 = (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False)

    sig_xme = np.where(
        vol_ob_cutter(px_e["XME"], ["XME", "XLB"], 38.0), 0.0,
        build_latch(
            sma_buf_gate(px_e["XME"], 200, 0.98),
            ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px_e["XME"] > px_e["XME"].rolling(20).mean())).fillna(False).values,
            ((px_e["XME"] < px_e["XME"].rolling(20).mean()).values & (~cr_h5.values)),
        ).astype(float),
    )
    hg_bno = px_e["HG"] / px_e["BNO"].replace(0, np.nan)
    sig_copx = build_latch(
        sma_buf_gate(px_e["HG"], 200, 0.98),
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px_e["HG"] > px_e["HG"].rolling(20).mean())).fillna(False).values,
        ((px_e["HG"] < px_e["HG"].rolling(20).mean()).values & (~cr_h5.values)),
    ).astype(float) * np.where((hg_bno > hg_bno.rolling(100).mean()).fillna(True).values, 1.0, 0.5)

    bno_st3 = (
        (px_e["BNO"].pct_change(63, fill_method=None) > 0).fillna(False).values.astype(int)
        + sma_buf_gate(px_e["BNO"], 200, 0.98).astype(int)
        + (px_e["BNO"].pct_change(252, fill_method=None) > 0).fillna(False).values.astype(int)
    ) >= 2
    vix_r32 = ((df_ext["VIX"].rolling(10).max() >= 32.0) & (df_ext["VIX"] < df_ext["VIX"].rolling(5).mean())).fillna(False).values
    sig_gdx, g_on, g_days, b_st = np.zeros(len(ext_days)), False, 0, 0
    for i in range(200, len(ext_days)):
        b_st = b_st + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_r32[i]:
            g_on, g_days = True, 0
        elif g_on:
            g_days += 1
            if b_st >= 5 or g_days >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0

    sig_bno = donchian_long(px_e["BNO"], 55, 20, (px_e["BNO"] > px_e["BNO"].rolling(200).mean()).fillna(False).values).astype(float)

    rv20_btc = (r_btc_1x.rolling(20).std() * np.sqrt(252) * 100.0).fillna(60.0).values
    btc_abv50 = (px_e["BTC"] > px_e["BTC"].rolling(50).mean()).fillna(False).values
    btc_abv100 = (px_e["BTC"] > px_e["BTC"].rolling(100).mean()).fillna(False).values
    btc_mspd = (
        donchian_long(px_e["BTC"], 10, 5, btc_abv50).astype(float)
        + donchian_long(px_e["BTC"], 20, 10, btc_abv100).astype(float)
        + donchian_long(px_e["BTC"], 40, 20, btc_abv100).astype(float)
    ) / 3.0
    btc_rsi = bull_rsi2_dip(px_e["BTC"], btc_abv100, rv20_btc, max_rv=60.0).astype(float)
    btc_calm, c_on = np.zeros(len(ext_days), dtype=bool), False
    for i in range(25, len(ext_days)):
        if not c_on and rv20_btc[i] <= 45.0:
            c_on = True
        elif c_on and rv20_btc[i] > 55.0:
            c_on = False
        btc_calm[i] = c_on
    btc_live = ext_days >= pd.Timestamp("2015-07-15")
    sig_btc_2x = np.where(btc_live, np.maximum(np.where((btc_mspd >= 0.99) & btc_calm, 2.0, btc_mspd), btc_rsi), 0.0)

    fvx_up = (px_e["FVX"] > px_e["FVX"].rolling(75).mean()).fillna(False).values
    us_dual = ((px_e["USDU"].rolling(50).mean() > px_e["USDU"].rolling(200).mean()) & (px_e["USDU"] > px_e["USDU"].rolling(50).mean())).fillna(False).values
    sig_usdu = apply_deadband(np.where(fvx_up & us_dual, 1.0, 0.0) * weekly_vt(r_usdu, 6.0, 0.25), band=0.10)
    usdu_on_eod = pd.Series(sig_usdu > 0.01, index=ext_days)

    r_s, w_h, w_e, u_s = {}, {}, {}, {}
    for k, sig, rr, sb in [
        ("PDBC", sig_xme, r_pdbc, 5.0), ("XME", sig_xme, r_xme, 6.0),
        ("COPX", sig_copx, r_copx, 6.0), ("BNO", sig_bno, r_oil, 6.0),
        ("GDX", sig_gdx, r_gdx, 4.0), ("USDU", sig_usdu, r_usdu, 4.0),
    ]:
        r_s[k], w_h[k], w_e[k] = eval_cw(sig, rr, s1=sb)
        u_s[k] = rr

    r_s["REFL"] = 0.50 * r_s["PDBC"] + 0.25 * r_s["XME"] + 0.25 * r_s["COPX"]
    w_h["REFL"] = 0.50 * w_h["PDBC"] + 0.25 * w_h["XME"] + 0.25 * w_h["COPX"]
    w_e["REFL"] = 0.50 * w_e["PDBC"] + 0.25 * w_e["XME"] + 0.25 * w_e["COPX"]
    u_s["REFL"] = 0.50 * u_s["PDBC"] + 0.25 * u_s["XME"] + 0.25 * u_s["COPX"]
    r_s["BTC"], w_h["BTC"], w_e["BTC"] = eval_cw(sig_btc_2x, r_btc_1x, r_btc_2x, s1=4.0, s2=8.0)
    u_s["BTC"] = r_btc_1x.where(btc_live, np.nan)

    slv = ["BNO", "REFL", "USDU", "GDX", "BTC"]
    R_df = pd.DataFrame({k: r_s[k] for k in slv}).fillna(0.0)
    Wh_df = pd.DataFrame({k: w_h[k] for k in slv}).fillna(0.0)
    We_df = pd.DataFrame({k: w_e[k] for k in slv}).fillna(0.0)
    U_df = pd.DataFrame({k: u_s[k] for k in slv})

    inv_v_h = 1.0 / U_df.rolling(63).std().shift(1).clip(lower=0.003)
    wb_h = waterfill_cap(inv_v_h.div(inv_v_h.sum(axis=1), axis=0).fillna(0.0).values, np.array([1.0, 1.0, 0.25, 1.0, 0.20]))
    act_h = (Wh_df.abs() > 0.01).astype(float).values
    rw_h = wb_h * act_h
    wp_h = waterfill_cap(
        np.where(act_h.sum(axis=1, keepdims=True) > 0, rw_h * np.minimum(1.5, 1.0 / np.maximum(rw_h.sum(axis=1, keepdims=True), 1e-6)), 0.0),
        np.array([1.0, 1.0, 0.35, 1.0, 0.20]),
    )
    r_c4_roth = pd.Series((wp_h * R_df.values).sum(axis=1), index=ext_days) + (1.0 - pd.Series(wp_h.sum(axis=1), index=ext_days)).clip(lower=0.0) * rf_ext_s

    inv_v_e = 1.0 / U_df.rolling(63).std().clip(lower=0.003)
    wb_e = waterfill_cap(inv_v_e.div(inv_v_e.sum(axis=1), axis=0).fillna(0.0).values, np.array([1.0, 1.0, 0.25, 1.0, 0.20]))
    act_e = (We_df.abs() > 0.01).astype(float).values
    rw_e = wb_e * act_e
    wp_e = waterfill_cap(
        np.where(act_e.sum(axis=1, keepdims=True) > 0, rw_e * np.minimum(1.5, 1.0 / np.maximum(rw_e.sum(axis=1, keepdims=True), 1e-6)), 0.0),
        np.array([1.0, 1.0, 0.35, 1.0, 0.20]),
    )

    last_wp = dict(zip(slv, wp_e[-1]))
    etf_w = {
        "BNO": last_wp["BNO"] * float(w_e["BNO"].iloc[-1]),
        "PDBC": last_wp["REFL"] * 0.50 * float(w_e["PDBC"].iloc[-1]),
        "XME": last_wp["REFL"] * 0.25 * float(w_e["XME"].iloc[-1]),
        "COPX": last_wp["REFL"] * 0.25 * float(w_e["COPX"].iloc[-1]),
        "USDU": last_wp["USDU"] * float(w_e["USDU"].iloc[-1]),
        "GDX": last_wp["GDX"] * float(w_e["GDX"].iloc[-1]),
    }
    btc_sig_now = float(w_e["BTC"].iloc[-1])
    if btc_sig_now > 1.0:
        etf_w["BITU"] = last_wp["BTC"] * (btc_sig_now - 1.0)
        etf_w["IBIT"] = last_wp["BTC"] * (2.0 - btc_sig_now)
    else:
        etf_w["BITU"] = 0.0
        etf_w["IBIT"] = last_wp["BTC"] * btc_sig_now
    etf_w["SGOV_S4"] = max(0.0, 1.0 - sum(etf_w.values()))

    c4_pack = {
        "ret": r_c4_roth,
        "live_sleeve_alloc": last_wp,
        "live_sub_signals": {k: float(w_e[k].iloc[-1]) for k in ["BNO", "PDBC", "XME", "COPX", "USDU", "GDX", "BTC"]},
        "live_etf_weights": etf_w,
        "btc_notional_mult": btc_sig_now,
        "btc_rv20": float(rv20_btc[-1]),
        "btc_calm": bool(btc_calm[-1]),
    }

    df_real["R_C4"] = r_c4_roth.reindex(real_days).fillna(0.0)
    df_ext["R_C4"] = r_c4_roth.reindex(ext_days).fillna(0.0)

    return {
        "df_real": df_real,
        "df_ext": df_ext,
        "live_px": live_px,
        "c4_pack": c4_pack,
        "usdu_on_eod": usdu_on_eod,
        "cred_weak_eod": cred_weak_eod,
        "hyg_ief_vs20_pct": hyg_ief_vs20_pct,
    }


# ==============================================================================
# CALIFORNIA AFTER-TAX ENGINE (EXACT TRUE t-1: SEC 1256 FUTURES OR HIFO ETFs)
# ==============================================================================
def calc_annual_ca_tax(
    st_pnl: float, lt_pnl: float, coll_lt: float,
    qual_div: float, ord_inc: float, ust_int: float, sec1256_pnl: float,
    tax_p: dict, fed_cf: float, ca_cf: float, fed_1256_hist: list,
):
    fed_st, fed_lt, fed_coll, niit, ca_ord = (
        tax_p["fed_st"], tax_p["fed_lt"], tax_p["fed_coll"], tax_p["niit"], tax_p["ca_ord"]
    )

    # A. Federal Section 1256 (60/40 + 3-year Federal loss carryback under IRC 1212(c))
    fed_1256_tax = 0.0
    s1256_rem_loss = 0.0
    blended_1256 = 0.60 * (fed_lt + niit) + 0.40 * (fed_st + niit)
    if sec1256_pnl >= 0:
        used_cf = min(fed_cf, sec1256_pnl)
        fed_cf -= used_cf
        net_1256 = sec1256_pnl - used_cf
        fed_1256_tax = net_1256 * blended_1256
        fed_1256_hist.append(net_1256)
    else:
        loss = -sec1256_pnl
        refund = 0.0
        for k in range(max(0, len(fed_1256_hist) - 3), len(fed_1256_hist)):
            if loss <= 1e-6:
                break
            avail = fed_1256_hist[k]
            if avail > 0:
                use = min(avail, loss)
                fed_1256_hist[k] -= use
                loss -= use
                refund += use * blended_1256
        fed_1256_tax = -refund
        s1256_rem_loss = loss
        fed_1256_hist.append(0.0)

    # B. Federal Non-1256 Capital Gains (ST / LT / 28% Collectibles)
    net_st = st_pnl - 0.40 * s1256_rem_loss
    net_lt = lt_pnl + coll_lt - 0.60 * s1256_rem_loss
    if net_st > 0 and fed_cf > 0:
        u = min(net_st, fed_cf); net_st -= u; fed_cf -= u
    if net_lt > 0 and fed_cf > 0:
        u = min(net_lt, fed_cf); net_lt -= u; fed_cf -= u
    if net_st < 0 and net_lt > 0:
        u = min(-net_st, net_lt); net_st += u; net_lt -= u
    elif net_lt < 0 and net_st > 0:
        u = min(-net_lt, net_st); net_lt += u; net_st -= u

    fed_cap_tax = 0.0
    if net_st + net_lt < 0:
        tot_loss = -(net_st + net_lt)
        ord_ded = min(3000.0, tot_loss)
        fed_cf += (tot_loss - ord_ded)
        fed_cap_tax = -ord_ded * fed_st
    else:
        if net_st > 0:
            fed_cap_tax += net_st * (fed_st + niit)
        if net_lt > 0:
            c_part = min(max(coll_lt, 0.0), net_lt)
            e_part = net_lt - c_part
            fed_cap_tax += c_part * (fed_coll + niit) + e_part * (fed_lt + niit)

    fed_inc_tax = qual_div * (fed_lt + niit) + (ord_inc + ust_int) * (fed_st + niit)
    tot_fed = fed_1256_tax + fed_cap_tax + fed_inc_tax

    # C. California FTB (All cap gains taxed as CA ordinary; NO 1256 carryback; UST = 0%)
    ca_cap_net = st_pnl + lt_pnl + coll_lt + sec1256_pnl
    if ca_cap_net > 0:
        u = min(ca_cap_net, ca_cf); ca_cap_net -= u; ca_cf -= u
        ca_cap_tax = ca_cap_net * ca_ord
    else:
        loss_ca = -ca_cap_net
        ded_ca = min(3000.0, loss_ca)
        ca_cf += (loss_ca - ded_ca)
        ca_cap_tax = -ded_ca * ca_ord
    ca_inc_tax = (qual_div + ord_inc) * ca_ord
    return tot_fed + ca_inc_tax + ca_cap_tax, fed_cf, ca_cf, fed_1256_hist


def simulate_ca_futures_1256(hist: pd.DataFrame, tax_p: dict, init_nav: float = 100000.0) -> dict:
    """True t-1 California Section 1256 Micro Futures + Direct T-Bill collateral backtest."""
    dates = hist.index
    n = len(dates)
    rf_v = hist["RF_D"].values
    r_q, r_g, r_z, r_s4 = hist["QQQ_Ret"].values, hist["R_GLD"].values, hist["R_ZROZ"].values, hist["R_S4"].values
    q_st = hist["Q_State"].values
    W = hist[["W_Q", "W_G", "W_Z", "W_S4"]].values

    # Pure excess returns (removes 0.95%/1.40% QLD/QID ETF ER; deducts 25 bps/yr roll/comm + switching)
    ex_q = np.where(
        q_st == 2, 2.0 * (r_q - rf_v),
        np.where((q_st == 1) | (q_st == 3), (r_q - rf_v),
                 np.where(q_st == -1, -2.0 * (r_q - rf_v), 0.0)),
    )
    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1])).sum(axis=1)
    q_sw = ((np.diff(q_st, prepend=q_st[0]) != 0) & (q_st != 0)).astype(float)
    fut_cost = (dW * 3.0 + q_sw * W[:, 0] * 4.0) / 10000.0 + (0.0025 / 252.0)
    r_ex = W[:, 0] * ex_q + W[:, 1] * (r_g - rf_v) + W[:, 2] * (r_z - rf_v) + W[:, 3] * (r_s4 - rf_v) - fut_cost

    nav_arr = np.zeros(n)
    cash = init_nav
    sec1256_yr = ust_yr = 0.0
    fed_cf = ca_cf = 0.0
    fed_1256_hist = []
    tot_tax = 0.0

    for i in range(n):
        tb_int = cash * rf_v[i]
        f_pnl = cash * r_ex[i]
        cash = max(1.0, cash + tb_int + f_pnl)
        ust_yr += tb_int
        sec1256_yr += f_pnl

        is_ye = (i == n - 1) or (dates[i + 1].year != dates[i].year)
        if is_ye:
            tax_due, fed_cf, ca_cf, fed_1256_hist = calc_annual_ca_tax(
                0.0, 0.0, 0.0, 0.0, 0.0, ust_yr, sec1256_yr,
                tax_p, fed_cf, ca_cf, fed_1256_hist,
            )
            sec1256_yr = ust_yr = 0.0
            tot_tax += tax_due
            cash = max(1.0, cash - tax_due)
        nav_arr[i] = cash

    nav_s = pd.Series(nav_arr, index=dates)
    ret_s = nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0)
    return {"nav": nav_s, "ret": ret_s, "end_liq": float(nav_s.iloc[-1]), "taxes_paid": tot_tax}


def simulate_ca_etf_hifo(
    hist: pd.DataFrame,
    tax_p: dict,
    s4_key: str,
    drift_band: float = 0.05,
    qqq_bh_only: bool = False,
    init_nav: float = 100000.0,
) -> dict:
    """
    True t-1 daily HIFO tax-lot simulator for California taxable ETFs:
      - Holdings earn day i return (px[i]/px[i-1] - 1) and accrue day i dividends/interest.
      - Year-end taxes settle out of NAV on the final day of each calendar year.
      - Rebalance executes at close of day i to W_eod[i] -> held through day i+1 (exact t-1).
    """
    dates = hist.index
    n = len(dates)
    rf_v = hist["RF_D"].values

    if qqq_bh_only:
        tkrs = ["QQQ"]
        px_mat = {"QQQ": (1.0 + hist["QQQ_Ret"]).cumprod().values * 100.0}
        w_eod_mat = {"QQQ": np.ones(n)}
    else:
        tkrs = ["QLD", "QQQ", "QID", "GLD", "ZROZ", s4_key]
        px_mat = {
            "QLD": (1.0 + hist["R_QLD"]).cumprod().values * 100.0,
            "QQQ": (1.0 + hist["QQQ_Ret"]).cumprod().values * 100.0,
            "QID": (1.0 + hist["R_QID"]).cumprod().values * 100.0,
            "GLD": (1.0 + hist["R_GLD"]).cumprod().values * 100.0,
            "ZROZ": (1.0 + hist["R_ZROZ"]).cumprod().values * 100.0,
            s4_key: (1.0 + hist["R_S4"]).cumprod().values * 100.0,
        }
        q_eod = hist["Q_State_EOD"].values
        wq_e = hist["W_Q_EOD"].values
        w_eod_mat = {
            "QLD": np.where(q_eod == 2, wq_e, 0.0),
            "QQQ": np.where((q_eod == 1) | (q_eod == 3), wq_e, 0.0),
            "QID": np.where(q_eod == -1, wq_e, 0.0),
            "GLD": hist["W_G_EOD"].values,
            "ZROZ": hist["W_Z_EOD"].values,
            s4_key: hist["W_S4_EOD"].values,
        }

    lots = {t: [] for t in tkrs}
    last_loss_day = {t: -9999 for t in tkrs}
    deferred_wash = {t: 0.0 for t in tkrs}
    cash = init_nav
    st_pnl = lt_pnl = coll_lt = qual_div = ord_inc = ust_int = 0.0
    fed_cf = ca_cf = 0.0
    fed_1256_hist = []
    nav_arr = np.zeros(n)
    tot_tax = 0.0

    # Day 0 funding at pre-open/initial prices (apply day 0 held weights cleanly by funding at i=0 open proxy)
    for t in tkrs:
        init_w = float(hist["W_Q"].iloc[0] if (not qqq_bh_only and t == "QLD" and hist["Q_State"].iloc[0] == 2) else 0.0)
        if qqq_bh_only:
            init_w = 1.0
        elif t == "QQQ" and hist["Q_State"].iloc[0] in (1, 3):
            init_w = float(hist["W_Q"].iloc[0])
        elif t == "QID" and hist["Q_State"].iloc[0] == -1:
            init_w = float(hist["W_Q"].iloc[0])
        elif t == "GLD":
            init_w = float(hist["W_G"].iloc[0])
        elif t == "ZROZ":
            init_w = float(hist["W_Z"].iloc[0])
        elif t == s4_key:
            init_w = float(hist["W_S4"].iloc[0])
        if init_w > 1e-6:
            p0 = px_mat[t][0] / max(1.0 + (hist["QQQ_Ret"].iloc[0] if qqq_bh_only else 0.0), 0.1)
            dlr = init_nav * init_w
            lots[t].append([0, dlr / p0, p0])
            cash -= dlr

    for i in range(n):
        dt = dates[i]
        # 1. Accrue interest/dividends on day i holdings (added to cost basis to avoid double-tax)
        c_int = cash * rf_v[i]
        cash += c_int
        ust_int += c_int
        for t in tkrs:
            lt = lots[t]
            if not lt:
                continue
            sh_tot = sum(x[1] for x in lt)
            val_t = sh_tot * px_mat[t][i]
            dy, dtype = DIV_YIELD_MAP.get(t, (0.0, "NONE"))
            if dy > 0 and sh_tot > 0:
                d_amt = val_t * (dy / 252.0)
                if dtype == "QUAL":
                    qual_div += d_amt
                elif dtype == "UST":
                    ust_int += d_amt
                elif dtype == "ORD":
                    ord_inc += d_amt
                add_cb = d_amt / sh_tot
                for x in lt:
                    x[2] += add_cb

        nav = cash + sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs)

        # 2. Rebalance at EOD i to W_eod[i] -> held through day i+1 (exact t-1)
        if not qqq_bh_only and i < n - 1:
            sells, buys = [], []
            for t in tkrs:
                tgt_w = float(w_eod_mat[t][i])
                cur_sh = sum(x[1] for x in lots[t])
                cur_val = cur_sh * px_mat[t][i]
                cur_w = cur_val / nav if nav > 0 else 0.0
                diff_w = tgt_w - cur_w
                do_trade = (
                    (tgt_w <= 1e-6 and cur_sh > 1e-8)
                    or (cur_sh <= 1e-8 and tgt_w > 1e-6)
                    or (abs(diff_w) >= drift_band)
                )
                if do_trade and abs(diff_w) > 1e-5:
                    if diff_w < 0:
                        sells.append((t, min(cur_val, -diff_w * nav)))
                    else:
                        buys.append((t, diff_w * nav))

            for t, sell_dlr in sells:
                p = px_mat[t][i]
                sh_sell = sell_dlr / p
                slip_c = sell_dlr * SLIP_MAP_V25.get(t, 5.0) / 10000.0
                lots[t].sort(key=lambda x: -x[2])  # HIFO
                rem_sh = sh_sell
                kept = []
                for acq_i, l_sh, l_cb in lots[t]:
                    if rem_sh <= 1e-10:
                        kept.append([acq_i, l_sh, l_cb])
                        continue
                    take = min(l_sh, rem_sh)
                    rem_sh -= take
                    if l_sh - take > 1e-10:
                        kept.append([acq_i, l_sh - take, l_cb])
                    pnl = take * (p - l_cb)
                    held_d = (dt - dates[acq_i]).days
                    if pnl < 0:
                        last_loss_day[t] = i
                        if any((dt - dates[a]).days <= 30 for a, _, _ in kept):
                            deferred_wash[t] += (-pnl)
                            pnl = 0.0
                    if held_d > 365:
                        if t == "GLD":
                            coll_lt += pnl
                        else:
                            lt_pnl += pnl
                    else:
                        st_pnl += pnl
                lots[t] = kept
                cash += (sell_dlr - slip_c)

            for t, buy_dlr in buys:
                buy_eff = min(buy_dlr, max(0.0, cash))
                if buy_eff <= 1e-4:
                    continue
                p = px_mat[t][i]
                slip_c = buy_eff * SLIP_MAP_V25.get(t, 5.0) / 10000.0
                sh_b = (buy_eff - slip_c) / p
                extra_cb = 0.0
                if deferred_wash[t] > 0 and (i - last_loss_day[t]) <= 22:
                    extra_cb = deferred_wash[t] / sh_b
                    deferred_wash[t] = 0.0
                lots[t].append([i, sh_b, p + extra_cb])
                cash -= buy_eff

        # 3. Year-End Tax Settlement
        is_ye = (i == n - 1) or (dates[i + 1].year != dt.year)
        if is_ye:
            tax_due, fed_cf, ca_cf, fed_1256_hist = calc_annual_ca_tax(
                st_pnl, lt_pnl, coll_lt, qual_div, ord_inc, ust_int, 0.0,
                tax_p, fed_cf, ca_cf, fed_1256_hist,
            )
            st_pnl = lt_pnl = coll_lt = qual_div = ord_inc = ust_int = 0.0
            tot_tax += tax_due
            if tax_due > 0:
                if cash >= tax_due:
                    cash -= tax_due
                else:
                    shortfall = tax_due - cash
                    cash = 0.0
                    tot_h = sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs)
                    if tot_h > 0:
                        trim_f = min(0.99, shortfall / tot_h)
                        for t in tkrs:
                            p_now = px_mat[t][i]
                            for x in lots[t]:
                                s_sh = x[1] * trim_f
                                x[1] -= s_sh
                                pnl_t = s_sh * (p_now - x[2])
                                if (dt - dates[x[0]]).days > 365:
                                    if t == "GLD":
                                        coll_lt += pnl_t
                                    else:
                                        lt_pnl += pnl_t
                                else:
                                    st_pnl += pnl_t
            else:
                cash -= tax_due

        nav_arr[i] = max(1.0, cash + sum(sum(x[1] for x in lots[t]) * px_mat[t][i] for t in tkrs))

    # 4. Final 100% Liquidation Tax (Apples-to-Apples terminal cash)
    liq_st, liq_lt, liq_coll = st_pnl, lt_pnl, coll_lt
    last_dt = dates[-1]
    for t in tkrs:
        p_end = px_mat[t][-1]
        for acq_i, l_sh, l_cb in lots[t]:
            pnl = l_sh * (p_end - l_cb)
            if (last_dt - dates[acq_i]).days > 365:
                if t == "GLD":
                    liq_coll += pnl
                else:
                    liq_lt += pnl
            else:
                liq_st += pnl
    liq_tax, _, _, _ = calc_annual_ca_tax(liq_st, liq_lt, liq_coll, 0.0, 0.0, 0.0, 0.0, tax_p, fed_cf, ca_cf, fed_1256_hist)
    end_liq = max(1.0, nav_arr[-1] - max(0.0, liq_tax))

    nav_s = pd.Series(nav_arr, index=dates)
    ret_s = nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0)
    return {"nav": nav_s, "ret": ret_s, "end_liq": float(end_liq), "taxes_paid": tot_tax + max(0.0, liq_tax)}


# ==============================================================================
# CORE 4-SLEEVE ENGINE — PROD v2.5 (FULL-65 PURE CAUSAL + OPTIONAL DBMF / STRETCH)
# ==============================================================================
def run_portfolio_engine(
    df: pd.DataFrame,
    market_data: dict,
    base_w=(0.55, 0.15, 0.15, 0.15),
    caps=(0.75, 0.35, 0.30, 0.50),
    qld_cap: float = 0.65,
    recycle_pct: float = 1.00,
    use_dbmf: bool = False,
    use_stretch_trim: bool = True,
    eval_start_date=None,
):
    dates = df.index
    n_b = len(df)
    w_warm = 252

    r_qqq = df["R_QQQ"].values
    r_qld = df["R_QLD"].values
    r_qid = df["R_QID"].values
    r_spy = df["R_SPY"].values
    r_gld = df["R_GLD"].values
    r_zroz = df["R_ZROZ"].values
    r_s4 = df["R_DBMF"].values if use_dbmf else df["R_C4"].values
    rf_d = df["RF_D"].values

    rem_cal = build_rem_trading_days(dates[0], dates[-1])
    rem_today_arr = rem_cal.reindex(dates, method="bfill").fillna(99).values
    next_bdays = dates + NYSE_BDAY
    rem_next_arr = rem_cal.reindex(next_bdays, method="bfill").fillna(99).values
    next_session_dt = dates[-1] + NYSE_BDAY

    # --------------------------------------------------------------------------
    # SLEEVE 2: GOLD — Monthly Binary 2-of-3 + 15%/RV20 + [T3] 1.5x Vol Brake
    # --------------------------------------------------------------------------
    g_c = df["G_Close"].values
    g_s210 = df["G_Close"].rolling(210).mean().values
    g_r126 = df["G_Close"].pct_change(126, fill_method=None).values
    g_r252 = df["G_Close"].pct_change(252, fill_method=None).values
    g_rv20 = (pd.Series(r_gld, index=dates).rolling(20).std() * np.sqrt(252) * 100.0).values

    e_g_eod = np.zeros(n_b)
    cur_g, lg_rv, locked_g_vm = 0.0, 15.0, 1.0
    g_t3_eod = np.zeros(n_b, dtype=bool)
    for i in range(w_warm - 1, n_b):
        if rem_today_arr[i] == 1:
            votes = float(g_r126[i] > 0) + float(g_c[i] > g_s210[i]) + float(g_r252[i] > 0)
            rvp = g_rv20[i] if (g_rv20[i] > 0 and not np.isnan(g_rv20[i])) else 15.0
            lg_rv = rvp
            locked_g_vm = float(np.clip(15.0 / rvp, 0.25, 1.00))
            cur_g = (1.0 if votes >= 2.0 else 0.0) * locked_g_vm
        elif cur_g > 0.0 and (not np.isnan(g_rv20[i])) and (g_rv20[i] >= 1.5 * lg_rv):
            new_g = min(cur_g, float(np.clip(15.0 / g_rv20[i], 0.25, 1.00)))
            if new_g < cur_g - 1e-6:
                g_t3_eod[i] = True
            cur_g = new_g
        e_g_eod[i] = cur_g

    e_g = np.roll(e_g_eod, 1)
    e_g[:w_warm] = 0.0

    # --------------------------------------------------------------------------
    # SLEEVE 3: ZROZ v2.5 — Monthly 210D x 15%/RV20 + [T3] + Last-5d + Z_IBS
    # --------------------------------------------------------------------------
    z_c = df["Z_Close"].values
    z_s210 = df["Z_Close"].rolling(210).mean().values
    z_s3 = df["Z_Close"].rolling(3).mean().values
    z_ibs = df["Z_IBS"].values
    z_rsi2 = calc_rsi(df["Z_Close"], 2).values
    z_rv20 = (pd.Series(r_zroz, index=dates).rolling(20).std() * np.sqrt(252) * 100.0).values

    z_anc_eod = np.zeros(n_b)
    cur_z, lz_rv, locked_z_vm = 0.0, 15.0, 1.0
    z_t3_eod = np.zeros(n_b, dtype=bool)
    for i in range(w_warm - 1, n_b):
        if rem_today_arr[i] == 1 and not np.isnan(z_s210[i]):
            rvp = z_rv20[i] if (z_rv20[i] > 0 and not np.isnan(z_rv20[i])) else 15.0
            lz_rv = rvp
            locked_z_vm = float(np.clip(15.0 / rvp, 0.25, 1.00))
            cur_z = float(z_c[i] > z_s210[i]) * locked_z_vm
        elif cur_z > 0.0 and (not np.isnan(z_rv20[i])) and (z_rv20[i] >= 1.5 * lz_rv):
            new_z = min(cur_z, float(np.clip(15.0 / z_rv20[i], 0.25, 1.00)))
            if new_z < cur_z - 1e-6:
                z_t3_eod[i] = True
            cur_z = new_z
        z_anc_eod[i] = cur_z

    z_step_eod = np.zeros(n_b, dtype=bool)
    z_dip_eod = np.zeros(n_b, dtype=bool)
    step_out, dip_buy = False, False
    for i in range(w_warm - 1, n_b):
        if not np.isnan(z_ibs[i]) and not np.isnan(z_rv20[i]):
            vol_ok = z_rv20[i] >= 18.0
            if not step_out and vol_ok and z_ibs[i] >= 0.85 and z_rsi2[i] >= 90:
                step_out = True
            elif step_out and z_c[i] < z_s3[i]:
                step_out = False
            if not dip_buy and vol_ok and z_ibs[i] <= 0.15 and z_rsi2[i] <= 10:
                dip_buy = True
            elif dip_buy and z_ibs[i] > 0.75:
                dip_buy = False
        z_step_eod[i] = step_out
        z_dip_eod[i] = dip_buy

    is_last5_eod = rem_next_arr <= 5
    e_z_eod = np.where(z_step_eod, 0.0, np.where(z_dip_eod, 1.0, np.where(is_last5_eod, 1.0, z_anc_eod)))

    z_anc_held = np.roll(z_anc_eod, 1); z_anc_held[:w_warm] = 0.0
    z_step_held = np.roll(z_step_eod, 1); z_step_held[:w_warm] = False
    z_dip_held = np.roll(z_dip_eod, 1); z_dip_held[:w_warm] = False
    is_last5_held = np.roll(is_last5_eod, 1); is_last5_held[:w_warm] = False
    e_z = np.roll(e_z_eod, 1); e_z[:w_warm] = 0.0

    # --------------------------------------------------------------------------
    # SLEEVE 1: QQQ CLEANSTACK v2.5 (100% CAUSAL + RV10 + [T2-Credit] + 50% QID + STRETCH)
    # --------------------------------------------------------------------------
    q_ibs = df["Q_IBS"]
    q_rsi2 = calc_rsi(df["Q_Close"], 2)
    q_sma3 = df["Q_Close"].rolling(3).mean().values
    q_sma50 = df["Q_Close"].rolling(50).mean().values
    q_sma200 = df["Q_Close"].rolling(200).mean()
    q_sma200_arr = q_sma200.values
    q_vol20 = pd.Series(r_qqq, index=dates).rolling(20).std() * np.sqrt(252)
    q_vol10 = pd.Series(r_qqq, index=dates).rolling(10).std() * np.sqrt(252)
    q_spy5 = (df["Q_Close"] / df["SPY"]).pct_change(5, fill_method=None)

    is_opex = pd.Series((dates.weekday == 4) & (dates.day >= 15) & (dates.day <= 21), index=dates)
    post_opex = pd.Series(False, index=dates)
    for k in range(1, 6):
        post_opex = post_opex | is_opex.shift(k, fill_value=False)

    sig_q_short = (
        ((q_spy5 > 0.020) & (q_rsi2 >= 90) & (q_ibs >= 0.70))
        | (post_opex & (q_rsi2 >= 90) & (q_ibs >= 0.80))
    ).fillna(False).values

    # Bot_VIX_T1 (1x QQQ 21d Climax Reversal)
    spy_rv20 = pd.Series(r_spy, index=dates).rolling(20).std() * np.sqrt(252) * 100.0
    vix_rat = df["VIX_Rat"]
    vrp = df["VIX"] - spy_rv20
    vix_wick = (df["VIX"] / df["VIX_High"].replace(0, np.nan) - 1.0) * 100.0
    vix_dn = df["VIX"] < df["VIX"].shift(1)
    arm_vix_5d = ((vix_rat >= 1.05) & (vrp >= 10.0)).fillna(False).rolling(5).max().fillna(0).astype(bool)
    rollover = (vix_dn | (vix_wick <= -5.0)).fillna(False)
    alt_climax = ((vix_rat >= 1.10) & (vrp >= 8.0) & (vix_wick <= -8.0)).fillna(False)
    sig_bot_vix = ((arm_vix_5d & rollover) | alt_climax).values

    q_c = df["Q_Close"].values
    q_bull_eod = sma_buf_gate(df["Q_Close"], 200, 0.98)
    breadth_63d = df["Breadth_63d"]
    v22_cash = np.where(np.isnan(q_sma50), False, q_c < q_sma50) & (breadth_63d < -0.05).fillna(False).values
    q_hvol_eod = ((q_vol20 > 0.25) | (q_vol10 > 0.25)).fillna(False).values

    q_short_eod = np.zeros(n_b, dtype=bool)
    q_sh_hd = np.zeros(n_b, dtype=int)
    in_short, hold_days = False, 0
    for i in range(200, n_b):
        if not in_short:
            if sig_q_short[i]:
                in_short, hold_days = True, 0
        else:
            hold_days += 1
            if q_c[i] < q_sma3[i] or hold_days >= 10:
                in_short, hold_days = False, 0
        q_short_eod[i] = in_short
        q_sh_hd[i] = hold_days

    q_bot_eod = np.zeros(n_b, dtype=bool)
    q_bot_rem = np.zeros(n_b, dtype=int)
    rem_b = 0
    for i in range(200, n_b):
        if rem_b > 0:
            rem_b -= 1
            if q_bull_eod[i]:
                rem_b = 0
        if rem_b == 0 and (~q_bull_eod[i]) and sig_bot_vix[i]:
            rem_b = 21
        q_bot_eod[i] = rem_b > 0
        q_bot_rem[i] = rem_b

    # Base State: 2=2x QLD, 1=1x QQQ, 3=1x QQQ (Bot_VIX_T1), 0=SGOV Cash, -1=50% 2x QID
    q_state_base = np.where(
        q_short_eod, -1,
        np.where(q_bull_eod, np.where(v22_cash, 0, np.where(q_hvol_eod, 1, 2)), np.where(q_bot_eod, 3, 0)),
    )

    # [T2-Credit] Rate-Shock Gate (Strictly EOD causal)
    usdu_on = market_data["usdu_on_eod"].reindex(dates).ffill().fillna(False).values
    cred_wk = market_data["cred_weak_eod"].reindex(dates).ffill().fillna(False).values
    t2_active_eod = (z_anc_eod <= 0.01) & usdu_on & cred_wk
    t2_fired_eod = (q_state_base == 2) & t2_active_eod
    q_state_eod = np.where(t2_fired_eod, 1, q_state_base)

    # Stretch Trim Upgrade (Row 10): Px/200D > 1.20 (re-arm <= 1.16) -> Cap QLD at 40%
    q_ratio_200 = np.where(np.isnan(q_sma200_arr) | (q_sma200_arr <= 0), np.nan, q_c / q_sma200_arr)
    stretch_lat_eod = stretch_latch(q_ratio_200, 1.20, 1.16) if use_stretch_trim else np.zeros(n_b, dtype=bool)
    stretch_fired_eod = (q_state_eod == 2) & stretch_lat_eod

    # Strictly t-1 Held States
    q_state_held = np.roll(q_state_eod, 1); q_state_held[:w_warm] = 0
    t2_fired_held = np.roll(t2_fired_eod, 1); t2_fired_held[:w_warm] = False
    stretch_fired_held = np.roll(stretch_fired_eod, 1); stretch_fired_held[:w_warm] = False

    r_q_act = np.where(
        q_state_held == 2, r_qld,
        np.where((q_state_held == 1) | (q_state_held == 3), r_qqq,
                 np.where(q_state_held == -1, r_qid, 0.0)),
    )
    e_q_eod = (q_state_eod != 0).astype(float)
    e_q_held = (q_state_held != 0).astype(float)
    q_int_sw = ((np.diff(q_state_held, prepend=q_state_held[0]) != 0) & (q_state_held != 0)).astype(float)

    # --------------------------------------------------------------------------
    # PORTFOLIO WEIGHTS (BOTH EOD TARGETS & t-1 HELD WEIGHTS)
    # --------------------------------------------------------------------------
    bw = np.array(base_w, dtype=float)
    cap_arr = np.array(caps, dtype=float)

    W_eod = np.zeros((n_b, 4))
    for i in range(w_warm - 1, n_b):
        rc = cap_arr.copy()
        if q_state_eod[i] == -1:
            rc[0] = 0.50
        elif q_state_eod[i] == 2:
            rc[0] = 0.40 if stretch_fired_eod[i] else qld_cap
        W_eod[i] = recycle_weights_row(np.array([bw[0] * e_q_eod[i], bw[1] * e_g_eod[i], bw[2] * e_z_eod[i], bw[3] * 1.0]), recycle_pct, rc)

    W_held = np.roll(W_eod, 1, axis=0)
    W_held[:w_warm] = 0.0

    dW = np.abs(np.diff(W_held, axis=0, prepend=W_held[0:1]))
    cash_w = np.maximum(0.0, 1.0 - W_held.sum(axis=1))
    dCash = np.abs(np.diff(cash_w, prepend=cash_w[0]))

    s4_slip = SLIP_MAP_V25["DBMF"] if use_dbmf else SLIP_MAP_V25["S4_CW"]
    q_bps = np.where(
        q_state_held == 2, SLIP_MAP_V25["QLD"],
        np.where((q_state_held == 1) | (q_state_held == 3), SLIP_MAP_V25["QQQ"],
                 np.where(q_state_held == -1, SLIP_MAP_V25["QID"], SLIP_MAP_V25["SGOV"])),
    )
    q_bps_prev = np.roll(q_bps, 1); q_bps_prev[0] = q_bps[0]
    cost = (
        dW[:, 0] * q_bps
        + q_int_sw * W_held[:, 0] * (q_bps + q_bps_prev)
        + dW[:, 1] * SLIP_MAP_V25["GLD"]
        + dW[:, 2] * SLIP_MAP_V25["ZROZ"]
        + dW[:, 3] * s4_slip
        + dCash * SLIP_MAP_V25["SGOV"]
    ) / 10000.0

    port_ret = (W_held[:, 0] * r_q_act) + (W_held[:, 1] * r_gld) + (W_held[:, 2] * r_zroz) + (W_held[:, 3] * r_s4) + (cash_w * rf_d) - cost

    # Live Next-Session Exploded Weights (Close today -> Tomorrow's execution)
    live_W = W_eod[-1]
    live_cash = max(0.0, 1.0 - float(live_W.sum()))
    live_q_state = int(q_state_eod[-1])

    exploded_w = {}
    def add_wt(tkr: str, val: float):
        if val > 1e-6:
            exploded_w[tkr] = exploded_w.get(tkr, 0.0) + float(val)

    q_live_tkr = {2: "QLD", 1: "QQQ", 3: "QQQ", -1: "QID", 0: "SGOV"}[live_q_state]
    add_wt(q_live_tkr, live_W[0])
    add_wt("GLD", live_W[1])
    add_wt("ZROZ", live_W[2])
    if use_dbmf:
        add_wt("DBMF", live_W[3])
    else:
        for k, sub_w in market_data["c4_pack"]["live_etf_weights"].items():
            add_wt("SGOV" if k == "SGOV_S4" else k, live_W[3] * sub_w)
    add_wt("SGOV", live_cash)

    s_ret_q = (e_q_held * r_q_act) + ((1.0 - e_q_held) * rf_d) - (q_int_sw * 10.0 / 10000.0)
    s_ret_g = (e_g * r_gld) + ((1.0 - e_g) * rf_d) - (np.abs(np.diff(e_g, prepend=e_g[0])) * SLIP_MAP_V25["GLD"] / 10000.0)
    s_ret_z = (e_z * r_zroz) + ((1.0 - e_z) * rf_d) - (np.abs(np.diff(e_z, prepend=e_z[0])) * SLIP_MAP_V25["ZROZ"] / 10000.0)

    g_votes_today = int(g_r126[-1] > 0) + int(g_c[-1] > g_s210[-1]) + int(g_r252[-1] > 0)
    g_vm_today = float(np.clip(15.0 / g_rv20[-1], 0.25, 1.00)) if (g_rv20[-1] > 0 and not np.isnan(g_rv20[-1])) else 1.0
    z_vm_today = float(np.clip(15.0 / z_rv20[-1], 0.25, 1.00)) if (z_rv20[-1] > 0 and not np.isnan(z_rv20[-1])) else 1.0

    diagnostics = {
        "as_of": dates[-1].strftime("%Y-%m-%d"),
        "next_session": next_session_dt.strftime("%Y-%m-%d"),
        "rem_today": int(rem_today_arr[-1]),
        "rem_next": int(rem_next_arr[-1]),
        "sleeve_weights": {"Q": live_W[0], "G": live_W[1], "Z": live_W[2], "S4": live_W[3], "Cash": live_cash},
        "exploded_weights": dict(sorted(exploded_w.items(), key=lambda kv: -kv[1])),
        "live_q_state": live_q_state,
        "q_live_tkr": q_live_tkr,
        "q_px": float(q_c[-1]),
        "q_sma50": float(q_sma50[-1]),
        "q_sma200": float(q_sma200.iloc[-1]),
        "q_exit_lvl": float(q_sma200.iloc[-1] * 0.98),
        "q_ratio_200": float(q_ratio_200[-1]) if not np.isnan(q_ratio_200[-1]) else 1.0,
        "q_bull": bool(q_bull_eod[-1]),
        "breadth_63d": float(breadth_63d.iloc[-1] * 100.0) if not np.isnan(breadth_63d.iloc[-1]) else 0.0,
        "v22_cash": bool(v22_cash[-1]),
        "q_vol10": float(q_vol10.iloc[-1] * 100.0),
        "q_vol20": float(q_vol20.iloc[-1] * 100.0),
        "t2_active": bool(t2_active_eod[-1]),
        "t2_fired": bool(t2_fired_eod[-1]),
        "usdu_on": bool(usdu_on[-1]),
        "cred_weak": bool(cred_wk[-1]),
        "hyg_ief_vs20": market_data["hyg_ief_vs20_pct"],
        "stretch_latched": bool(stretch_lat_eod[-1]),
        "stretch_fired": bool(stretch_fired_eod[-1]),
        "q_rsi2": float(q_rsi2.iloc[-1]),
        "q_ibs": float(q_ibs.iloc[-1]),
        "q_spy5": float(q_spy5.iloc[-1] * 100.0),
        "q_post_opex": bool(post_opex.iloc[-1]),
        "q_short_active": bool(q_short_eod[-1]),
        "q_sh_hd": int(q_sh_hd[-1]),
        "vix_rat": float(vix_rat.iloc[-1]),
        "vrp": float(vrp.iloc[-1]),
        "vix_wick": float(vix_wick.iloc[-1]),
        "vix_arm5d": bool(arm_vix_5d.iloc[-1]),
        "vix_roll": bool(rollover.iloc[-1]),
        "vix_alt": bool(alt_climax.iloc[-1]),
        "q_bot_active": bool(q_bot_eod[-1]),
        "q_bot_rem": int(q_bot_rem[-1]),
        "g_px": float(g_c[-1]),
        "g_sma210": float(g_s210[-1]),
        "g_r6m": float(g_r126[-1] * 100.0),
        "g_r12m": float(g_r252[-1] * 100.0),
        "g_votes": g_votes_today,
        "g_rv20": float(g_rv20[-1]),
        "g_vm_locked": float(locked_g_vm),
        "g_vm_today": g_vm_today,
        "g_exp_live": float(e_g_eod[-1]),
        "g_t3_fired": bool(g_t3_eod[-1]),
        "z_px": float(z_c[-1]),
        "z_sma210": float(z_s210[-1]),
        "z_sma3": float(z_s3[-1]),
        "z_rv20": float(z_rv20[-1]),
        "z_vm_locked": float(locked_z_vm),
        "z_vm_today": z_vm_today,
        "z_t3_fired": bool(z_t3_eod[-1]),
        "z_ibs_armed": bool(z_rv20[-1] >= 18.0),
        "z_anc": float(z_anc_eod[-1]),
        "z_last5": bool(is_last5_eod[-1]),
        "z_step_out": bool(z_step_eod[-1]),
        "z_dip_buy": bool(z_dip_eod[-1]),
        "z_ibs": float(z_ibs[-1]) if not np.isnan(z_ibs[-1]) else 0.0,
        "z_rsi2": float(z_rsi2[-1]),
    }

    hist = pd.DataFrame({
        "Port_Ret": port_ret,
        "QQQ_Ret": r_qqq,
        "R_QLD": r_qld,
        "R_QID": r_qid,
        "R_GLD": r_gld,
        "R_ZROZ": r_zroz,
        "R_S4": r_s4,
        "RF_D": rf_d,
        "Sleeve_Q": s_ret_q,
        "Sleeve_G": s_ret_g,
        "Sleeve_Z": s_ret_z,
        "Sleeve_S4": r_s4,
        "Q_Close": df["Q_Close"].values,
        "Q_SMA200": q_sma200.values,
        "Q_State": q_state_held,
        "Q_State_EOD": q_state_eod,
        "T2_Fired": t2_fired_held,
        "Stretch_Fired": stretch_fired_held,
        "G_Close": df["G_Close"].values,
        "G_SMA210": g_s210,
        "E_G": e_g,
        "Z_Close": df["Z_Close"].values,
        "Z_SMA210": z_s210,
        "E_Z": e_z,
        "Z_Anc": z_anc_held,
        "Z_Last5": is_last5_held,
        "Z_Step": z_step_held,
        "Z_Dip": z_dip_held,
        "W_Q": W_held[:, 0], "W_G": W_held[:, 1], "W_Z": W_held[:, 2], "W_S4": W_held[:, 3], "W_Cash": cash_w,
        "W_Q_EOD": W_eod[:, 0], "W_G_EOD": W_eod[:, 1], "W_Z_EOD": W_eod[:, 2], "W_S4_EOD": W_eod[:, 3],
    }, index=dates).iloc[w_warm:]

    if eval_start_date is not None:
        hist = hist.loc[eval_start_date:]

    return hist, diagnostics


def calc_metrics(ret_s: pd.Series, rf_s: pd.Series, nav_s: pd.Series = None, end_liq: float = None, init_nav: float = 100000.0):
    eq = (nav_s / init_nav) if nav_s is not None else (1.0 + ret_s).cumprod()
    yrs = max(len(eq) / 252.0, 0.1)
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -100.0
    liq_cagr = (((end_liq / init_nav) ** (1.0 / yrs) - 1.0) * 100.0) if (end_liq is not None and end_liq > 0) else cagr
    vol = ret_s.std(ddof=1) * np.sqrt(252) * 100.0
    ex = ret_s - rf_s.reindex(ret_s.index).fillna(0.0)
    sharpe = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0.0
    dd_s = eq / eq.cummax() - 1.0
    dd = dd_s.min() * 100.0
    ulcer = float(np.sqrt(((dd_s * 100.0) ** 2).mean()))
    calmar = liq_cagr / abs(dd) if dd < 0 else np.inf
    return {"CAGR%": cagr, "Liq_CAGR%": liq_cagr, "Vol%": vol, "Sharpe": sharpe, "MaxDD%": dd, "Ulcer": ulcer, "Calmar": calmar}


def top_drawdowns_df(ret_s: pd.Series, top_n: int = 5) -> pd.DataFrame:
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
                "Recovered": dt.strftime("%Y-%m-%d"), "Depth%": round(sub.min() * 100.0, 1),
                "UW (Mo)": round((dt - ep_s).days / 30.4, 1),
                "Wst Day%": round(r.loc[ep_s:tr].min() * 100.0, 1),
            })
            in_dd = False
        if not in_dd:
            pk_dt = dt
    if in_dd:
        sub = dd.loc[ep_s:]
        tr = sub.idxmin()
        eps.append({
            "Peak": ep_s.strftime("%Y-%m-%d"), "Trough": tr.strftime("%Y-%m-%d"),
            "Recovered": "OPEN", "Depth%": round(sub.min() * 100.0, 1),
            "UW (Mo)": round((r.index[-1] - ep_s).days / 30.4, 1),
            "Wst Day%": round(r.loc[ep_s:tr].min() * 100.0, 1),
        })
    return pd.DataFrame(eps).sort_values("Depth%").head(top_n).reset_index(drop=True)


# ==============================================================================
# INTERACTIVE ALTAIR SLEEVE CHART WITH ENTRANCE & EXIT MARKERS
# ==============================================================================
def build_sleeve_signal_chart(
    price_df: pd.DataFrame,
    events_df: pd.DataFrame,
    sma_label: str,
    color_map: dict,
    shape_map: dict,
    use_log: bool = True,
):
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    base = alt.Chart(price_df).encode(x=alt.X("Date:T", title=None))

    price_line = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        y=alt.Y("Price:Q", scale=y_scale, title="Price"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Price:Q", format=",.2f")],
    )
    layers = [price_line]
    if "SMA" in price_df.columns and price_df["SMA"].notna().any():
        layers.append(
            base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2, opacity=0.8).encode(
                y=alt.Y("SMA:Q", scale=y_scale),
                tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SMA:Q", title=sma_label, format=",.2f")],
            )
        )

    if not events_df.empty:
        domain = list(color_map.keys())
        markers = (
            alt.Chart(events_df)
            .mark_point(filled=True, size=95, opacity=0.95, stroke="#0F172A", strokeWidth=0.6)
            .encode(
                x="Date:T",
                y=alt.Y("Price:Q", scale=y_scale),
                color=alt.Color("Signal:N", scale=alt.Scale(domain=domain, range=[color_map[k] for k in domain]), legend=alt.Legend(orient="top", title=None)),
                shape=alt.Shape("Signal:N", scale=alt.Scale(domain=domain, range=[shape_map[k] for k in domain]), legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Signal:N"), alt.Tooltip("Price:Q", format=",.2f")],
            )
        )
        layers.append(markers)

    return alt.layer(*layers).properties(height=350).interactive()


# ==============================================================================
# HELPER: BUILD CALIFORNIA MICRO FUTURES ORDER TICKET
# ==============================================================================
def build_futures_ticket_rows(diag: dict, live_px: dict, c4_pack: dict, use_dbmf: bool, acct_size: float, cur_lots: dict):
    sw = diag["sleeve_weights"]
    q_st = diag["live_q_state"]
    q_notional_mult = {2: 2.0, 1: 1.0, 3: 1.0, -1: -2.0, 0: 0.0}[q_st]

    def fut_px(sym: str) -> float:
        spec = FUTURES_SPECS[sym]
        for s in spec["src"]:
            if s in live_px and live_px[s] > 0:
                return live_px[s]
        return spec["fallback"]

    # Map sleeves to CME Micro Futures target dollar notionals
    fut_targets = [
        ("/MNQ", "S1: Equities (QQQ CleanStack)", acct_size * sw["Q"] * q_notional_mult),
        ("/MGC", "S2: Gold (Monthly 2-of-3 + T3)", acct_size * sw["G"]),
        ("/MWN", "S3: Bonds (1.4x Dur-Matched ZROZ)", acct_size * sw["Z"] * 1.40),
    ]
    overflow_etfs = {}
    if use_dbmf:
        overflow_etfs["DBMF"] = sw["S4"]
    else:
        sub_alloc = c4_pack["live_sleeve_alloc"]
        sub_sig = c4_pack["live_sub_signals"]
        fut_targets.extend([
            ("/MCL", "S4: Crude Oil (BNO 55/20)", acct_size * sw["S4"] * sub_alloc["BNO"] * sub_sig["BNO"]),
            ("/MHG", "S4: Copper (REFL 25% COPX)", acct_size * sw["S4"] * sub_alloc["REFL"] * 0.25 * sub_sig["COPX"]),
            ("/MBT", "S4: Bitcoin (Calm 2x Multi-Spd)", acct_size * sw["S4"] * sub_alloc["BTC"] * c4_pack["btc_notional_mult"]),
        ])
        for k, w_sub in [
            ("PDBC", sub_alloc["REFL"] * 0.50 * sub_sig["PDBC"]),
            ("XME",  sub_alloc["REFL"] * 0.25 * sub_sig["XME"]),
            ("GDX",  sub_alloc["GDX"] * sub_sig["GDX"]),
            ("USDU", sub_alloc["USDU"] * sub_sig["USDU"]),
        ]:
            if sw["S4"] * w_sub > 1e-4:
                overflow_etfs[k] = sw["S4"] * w_sub

    rows, total_margin, total_notional = [], 0.0, 0.0
    for sym, sleeve_lbl, tgt_notional in fut_targets:
        spec = FUTURES_SPECS[sym]
        px = fut_px(sym)
        unit_notional = px * spec["mult"]
        tgt_lots = int(np.round(tgt_notional / unit_notional)) if unit_notional > 0 else 0
        actual_notional = tgt_lots * unit_notional
        margin_req = abs(tgt_lots) * spec["margin"]
        total_margin += margin_req
        total_notional += abs(actual_notional)

        cur_l = int(cur_lots.get(sym, 0))
        delta_l = tgt_lots - cur_l
        if delta_l > 0:
            action = f"🟢 BUY +{delta_l} lot(s)"
        elif delta_l < 0:
            action = f"🔴 SELL {delta_l} lot(s)"
        else:
            action = "⚪ HOLD"

        rows.append({
            "Contract": sym,
            "Sleeve": sleeve_lbl,
            "Ref Price": f"${px:,.2f}",
            "1-Lot Notional": f"${unit_notional:,.0f}",
            "Target $ Notional": f"${tgt_notional:,.0f}",
            "Target Lots": tgt_lots,
            "Actual % NAV": f"{(actual_notional / acct_size * 100.0):+.1f}%",
            "Est. Margin": f"${margin_req:,.0f}",
            "Action (EOD)": action,
        })

    return pd.DataFrame(rows), overflow_etfs, total_margin, total_notional


# ==============================================================================
# MAIN STREAMLIT TAB RENDERER
# ==============================================================================
def render_portfolio_engine_tab():
    # --- TOP-LEVEL GLOBAL ENGINE & TAX CONTROLS ---
    tc1, tc2, tc3 = st.columns([1.2, 1.3, 1.1])
    tax_mode = tc1.radio(
        "Account Tax Mode (Active Everywhere)",
        ["Tax-Advantaged (Roth / 0% Tax)", "Taxable (California)"],
        horizontal=True,
    )
    is_taxable_ca = tax_mode.startswith("Taxable")

    use_dbmf = tc2.toggle(
        "Use Simplified DBMF Sleeve (Off = C4-Roth Counterweight)",
        value=False,
        help="OFF (Default): Runs full Prod v2.5 C4-Roth counterweight at 55/15/15/15 sizing. "
             "ON: Swaps to single-ticker DBMF and automatically loads DBMF-optimized 50/15/25/10 sizing.",
    )
    use_stretch = tc3.toggle(
        "Stretch Trim (Px/200D >1.20/≤1.16 → QLD 40%)",
        value=True,
        help="Lowers 2x QLD cap from 65% to 40% during parabolic blow-offs, recycling +25% cash into Sleeves 2–4 with zero swap churn.",
    )

    # Select Tax Vehicle & Bracket when Taxable (California) is active
    tax_p = None
    ca_vehicle = "Sec 1256 Micro Futures + Direct T-Bills (Optimal)"
    if is_taxable_ca:
        tx1, tx2 = st.columns([1.3, 1.4])
        ca_vehicle = tx1.selectbox(
            "California Taxable Execution Vehicle",
            ["Sec 1256 Micro Futures + Direct T-Bills (Optimal)", "Taxable ETFs (HIFO + Wash Sales — Comparison)"],
            index=0,
        )
        ca_bracket_lbl = tx2.selectbox("California Tax Bracket (2026/2027)", list(CA_TAX_BRACKETS.keys()), index=0)
        tax_p = CA_TAX_BRACKETS[ca_bracket_lbl]

    is_futures_mode = is_taxable_ca and ca_vehicle.startswith("Sec 1256")
    active_presets = DBMF_WEIGHT_PRESETS if use_dbmf else C4_WEIGHT_PRESETS

    # Load market universe once
    mdata = load_all_market_data()
    df_real, df_ext, live_px = mdata["df_real"], mdata["df_ext"], mdata["live_px"]

    with st.expander("Strategy Parameters, Account Sizing & Current Holdings", expanded=False):
        p1, p2, p3, p4 = st.columns([1.0, 1.9, 0.9, 0.9])
        default_acct = 300000 if is_futures_mode else 100000
        acct_size = p1.number_input("Account Size ($)", min_value=1000, value=default_acct, step=10000)
        profile_choice = p2.selectbox(
            "Allocation & Cap Profile (Auto-Matched to Sleeve 4)",
            list(active_presets.keys()),
            index=0,
            key=f"profile_{'dbmf' if use_dbmf else 'c4'}",
        )
        drift_band = p3.slider("No-Trade Drift Band (%)", 0.0, 10.0, 5.0, 0.5)
        rec_pct = p4.select_slider("Idle Cash Recycle %", options=[0, 25, 50, 75, 100], value=100) / 100.0

        cur_shares, cur_lots = {}, {}
        if is_futures_mode:
            st.markdown("**Optional: Current Micro Futures Contracts (for exact EOD lot deltas; use negative for short)**")
            f_cols = st.columns(6)
            for idx, sym in enumerate(["/MNQ", "/MGC", "/MWN", "/MCL", "/MHG", "/MBT"]):
                cur_lots[sym] = f_cols[idx].number_input(f"{sym}", value=0, step=1)
        else:
            st.markdown("**Optional: Current ETF Share Counts (for exact EOD Buy/Sell deltas & Drift Band)**")
            etf_list = ["QLD", "QQQ", "QID", "GLD", "ZROZ", "DBMF", "SGOV"] if use_dbmf else [
                "QLD", "QQQ", "QID", "GLD", "ZROZ", "BNO", "PDBC", "XME", "COPX", "GDX", "USDU", "IBIT", "BITU", "SGOV"
            ]
            rows_needed = (len(etf_list) + 6) // 7
            for r_i in range(rows_needed):
                chunk = etf_list[r_i * 7 : (r_i + 1) * 7]
                cols = st.columns(len(chunk))
                for c_i, tkr in enumerate(chunk):
                    cur_shares[tkr] = cols[c_i].number_input(f"{tkr} Sh", min_value=0.0, value=0.0, step=1.0, format="%.2f")

    base_w, caps, qld_cap = active_presets[profile_choice]
    w_str = "/".join(str(int(w * 100)) for w in base_w)
    s4_label = "DBMF Simplified" if use_dbmf else "C4-Roth Counterweight"
    tax_badge = (
        f"Taxable CA — {'Sec 1256 Futures (60/40)' if is_futures_mode else 'ETFs (HIFO STCG)'}"
        if is_taxable_ca else "Tax-Advantaged (Roth 0%)"
    )

    st.header(f"Multi-Asset Systematic Engine — Prod v2.5 ({w_str} | {s4_label})")
    st.caption(
        f"**{tax_badge}** • QQQ CleanStack (`v2.2` Breadth + `v2.3` 2% Buf + `RV10/RV20≤25%` + `[T2-Credit]` + `50% QID`"
        f"{' + Stretch Trim >1.20/≤1.16→40%' if use_stretch else ''}) | GLD & ZROZ + `[T3]` 1.5x Vol Brake | "
        f"{s4_label} — {int(rec_pct*100)}% Capped Recycle"
    )

    # Read-only v4.2 CapEx Cycle score pulled from session_state (populated by dedicated CapEx tab)
    v42_score = st.session_state.get("v42_score", st.session_state.get("capex_v42_score", None))
    v42_armed_flag = st.session_state.get("v42_armed_live", None)

    hist_real, diag = run_portfolio_engine(
        df_real, mdata,
        base_w=base_w, caps=caps, qld_cap=qld_cap, recycle_pct=rec_pct,
        use_dbmf=use_dbmf, use_stretch_trim=use_stretch,
    )

    sub_live, sub_bt, sub_sleeves, sub_log, sub_arch = st.tabs([
        "Live EOD Order Ticket",
        "Backtest & Performance",
        "Sleeve Charts & Signal Glossary",
        "Recent Signal Log",
        "Research Archive & Graveyard",
    ])

    # ==========================================================================
    # SUB-TAB 1: LIVE EOD ORDER TICKET (ROTH ETFs OR CALIFORNIA MICRO FUTURES)
    # ==========================================================================
    with sub_live:
        st.subheader(f"Target Allocation for Next NYSE Session ({diag['next_session']}) — Based on Close {diag['as_of']}")

        sw = diag["sleeve_weights"]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        q_lbl = {
            2: "2x QLD (Stretch 40%)" if diag["stretch_fired"] else f"2x QLD (Cap {int(qld_cap*100)}%)",
            1: "1x QQQ ([T2-Credit])" if diag["t2_fired"] else "1x QQQ (RV10/20 > 25%)",
            3: f"1x QQQ (Bot_VIX_T1: {diag['q_bot_rem']}d)",
            0: "0x Cash (v2.2 Breadth)" if (diag["q_bull"] and diag["v22_cash"]) else "0x Cash (Bear)",
            -1: f"-2x QID 50% ({diag['q_sh_hd']}/10d)",
        }[diag["live_q_state"]]
        m1.metric("S1: QQQ CleanStack", f"{sw['Q']*100:.1f}%", q_lbl)
        m2.metric("S2: GLD Monthly", f"{sw['G']*100:.1f}%", f"Exp {diag['g_exp_live']*100:.0f}% ({diag['g_votes']}/3)")
        z_lbl = (
            "OB Step-Out" if diag["z_step_out"] else
            ("OS Dip-Buy" if diag["z_dip_buy"] else
             ("Last-5d Flow" if diag["z_last5"] else (f"Anc {diag['z_anc']*100:.0f}%" if diag["z_anc"] > 0 else "Anc Cash")))
        )
        m3.metric("S3: ZROZ v2.5", f"{sw['Z']*100:.1f}%", z_lbl)
        m4.metric(f"S4: {'DBMF' if use_dbmf else 'C4-Roth'}", f"{sw['S4']*100:.1f}%", "Simplified" if use_dbmf else "5-Asset Counterweight")
        m5.metric("Idle Cash", f"{sw['Cash']*100:.1f}%", f"${acct_size * sw['Cash']:,.0f}")

        # Compact read-only v4.2 CapEx Cycle score metric (advisory only)
        if v42_score is not None:
            v42_disp = f"{v42_score}"
            v42_sub = ("ARMED (Advisory)" if v42_armed_flag else "Unarmed (Advisory)") if v42_armed_flag is not None else "Advisory Only"
        elif v42_armed_flag is not None:
            v42_disp = "ARMED" if v42_armed_flag else "CLEAR"
            v42_sub = "From CapEx Tab (Advisory)"
        else:
            v42_disp = "Open CapEx Tab"
            v42_sub = "Engine runs 100% causal"
        m6.metric("v4.2 CapEx Score", v42_disp, v42_sub)

        # --- ORDER TICKET: CALIFORNIA SEC 1256 MICRO FUTURES vs. ETF SHARES ---
        if is_futures_mode:
            st.markdown(f"#### California Taxable Section 1256 Micro Futures Ticket (`${acct_size:,.0f}` Account)")
            fut_df, overflow_etfs, tot_margin, tot_notional = build_futures_ticket_rows(
                diag, live_px, mdata["c4_pack"], use_dbmf, acct_size, cur_lots
            )
            st.dataframe(fut_df, use_container_width=True, hide_index=True)

            # Collateral & Margin Utilization Strip
            tbill_dlr = acct_size * 0.80
            var_cash_dlr = acct_size * 0.20
            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("Est. Overnight Margin", f"${tot_margin:,.0f}", f"{tot_margin / acct_size * 100:.1f}% of NAV")
            fc2.metric("Gross Futures Notional", f"${tot_notional:,.0f}", f"{tot_notional / acct_size:.2f}x Gross")
            fc3.metric("Direct T-Bill Ladder (80%)", f"${tbill_dlr:,.0f}", "0% CA State Tax")
            fc4.metric("Cash Variation Buffer (20%)", f"${var_cash_dlr:,.0f}", "Absorbs MTM / Est. Tax")

            if overflow_etfs:
                st.markdown("**Non-Futures Overflow Sleeves (Hold in Roth IRA or as Taxable ETFs)**")
                ov_rows = []
                for tkr, wt in overflow_etfs.items():
                    px = live_px.get(tkr, np.nan)
                    dlr = acct_size * wt
                    ov_rows.append({
                        "Ticker": tkr,
                        "Last Close": f"${px:,.2f}" if pd.notna(px) else "—",
                        "Target Wt%": f"{wt*100:.2f}%",
                        "Target Dollars": f"${dlr:,.0f}",
                        "Est. Shares": round(dlr / px, 2) if (pd.notna(px) and px > 0) else 0,
                        "Tax Note": "Prefer Roth IRA" if tkr in ("PDBC", "XME", "GDX", "DBMF") else "Low-Turnover FX ETF",
                    })
                st.dataframe(pd.DataFrame(ov_rows), use_container_width=True, hide_index=True)

            st.caption(
                "Tip: Keep `/MWN` limit orders pegged to `/UB` (or use 1 `/UB` at full weight once NAV ≥ $500k). "
                "California taxes Section 1256 gains at ordinary state rates (no state carryback), while Federal taxes 60/40 with a 3-year carryback and Direct T-Bills are 100% CA-exempt."
            )
        else:
            if is_taxable_ca:
                st.warning(
                    "**California Taxable ETF Mode Selected:** Running Prod v2.5 verbatim in taxable ETFs realizes most gains at "
                    f"short-term ordinary rates (`{(tax_p['fed_st']+tax_p['niit']+tax_p['ca_ord'])*100:.1f}%` combined). "
                    "Switch the vehicle dropdown above to **Sec 1256 Micro Futures + Direct T-Bills** for the tax-optimal California structure."
                )

            tw = diag["exploded_weights"]
            ticket_tkrs = list(dict.fromkeys(
                list(tw.keys()) + (["QLD", "QQQ", "QID", "GLD", "ZROZ", "DBMF", "SGOV"] if use_dbmf else ["QLD", "QQQ", "QID", "GLD", "ZROZ", "SGOV"])
            ))
            cur_total_val = sum(cur_shares.get(t, 0.0) * live_px.get(t, 0.0) for t in ticket_tkrs)
            has_holdings = cur_total_val > 0
            ref_eq = cur_total_val if has_holdings else acct_size

            ticket_rows = []
            for tkr in ticket_tkrs:
                px = live_px.get(tkr, np.nan)
                tgt_w = tw.get(tkr, 0.0) * 100.0
                c_sh = cur_shares.get(tkr, 0.0)
                if tgt_w <= 0.01 and c_sh <= 0.0 and tkr not in ("QLD", "QQQ", "GLD", "ZROZ", "SGOV"):
                    continue
                cur_val = c_sh * px if pd.notna(px) else 0.0
                cur_w = (cur_val / ref_eq * 100.0) if has_holdings else 0.0
                diff_w = tgt_w - cur_w
                tgt_val = (tgt_w / 100.0) * ref_eq
                tgt_sh = (tgt_val / px) if (pd.notna(px) and px > 0) else 0.0
                delta_sh = tgt_sh - c_sh

                state_flip = (cur_w == 0.0 and tgt_w > 0.0) or (cur_w > 0.0 and tgt_w == 0.0)
                if not has_holdings:
                    action = f"TARGET {tgt_sh:.1f} sh" if tgt_w > 0 else "—"
                elif state_flip or abs(diff_w) >= drift_band:
                    action = f"🟢 BUY {delta_sh:+.1f} sh" if delta_sh > 0 else f"🔴 SELL {delta_sh:+.1f} sh"
                else:
                    action = f"⚪ HOLD (Drift {diff_w:+.1f}% < {drift_band:.1f}%)"

                ticket_rows.append({
                    "Ticker": tkr,
                    "Last Close": f"${px:,.2f}" if pd.notna(px) else "—",
                    "Current Wt%": f"{cur_w:.1f}%" if has_holdings else "—",
                    "Target Wt%": f"{tgt_w:.2f}%",
                    "Drift%": f"{diff_w:+.1f}%" if has_holdings else "—",
                    "Target Dollars": f"${tgt_val:,.0f}",
                    "Est. Shares": round(tgt_sh, 2) if tgt_w > 0 else 0,
                    "Action (EOD)": action,
                })
            st.dataframe(pd.DataFrame(ticket_rows), use_container_width=True, hide_index=True)

        # --- READINESS & ARMING STATUS ---
        st.markdown("#### Live Readiness & Arming Status (`Prod v2.5`)")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**1. QQQ CleanStack (`v2.5` Pure Causal)**")
            st.markdown(
                f"- {chk(diag['q_bull'])} **Bull Regime (`v2.3` 2% Buf):** `${diag['q_px']:.2f}` (Enter `>${diag['q_sma200']:.2f}` | Exit `<${diag['q_exit_lvl']:.2f}`)\n"
                f"- {chk(max(diag['q_vol10'], diag['q_vol20']) <= 25.0)} **Fast/Std Vol Gate (`≤ 25%`):** `RV10 {diag['q_vol10']:.1f}%` | `RV20 {diag['q_vol20']:.1f}%`\n"
                f"- {chk(diag['stretch_fired'])} **Stretch Trim (`>1.20 / ≤1.16 → QLD 40%`):** `Px/200D = {diag['q_ratio_200']:.3f}x` ({'ON' if use_stretch else 'Disabled'})\n"
                f"- {chk(diag['t2_active'])} **`[T2-Credit]` Gate (`→ 1x QQQ`):** `ZROZ Anc {diag['z_anc']*100:.0f}%` | `USDU {'ON' if diag['usdu_on'] else 'OFF'}` | `HYG/IEF {diag['hyg_ief_vs20']:+.2f}%`\n"
                f"- {chk(diag['v22_cash'])} **`v2.2` Breadth Cash:** `QQQ < 50D` (`${diag['q_sma50']:.2f}`) & `IWM/SPY 63d` (`{diag['breadth_63d']:+.1f}%`)\n"
                f"- {chk(diag['q_short_active'])} **`State -1` `50% QID` Short** (Hold: `{diag['q_sh_hd']}/10d`): `RSI2 {diag['q_rsi2']:.1f}` | `IBS {diag['q_ibs']:.2f}` | `Q/S 5d {diag['q_spy5']:+.2f}%` | Post-OpEx {chk(diag['q_post_opex'])}\n"
                f"- {chk(diag['q_bot_active'])} **`Bot_VIX_T1` (`1x QQQ`, `{diag['q_bot_rem']}d` rem):** `Ratio {diag['vix_rat']:.2f}` | `VRP {diag['vrp']:+.1f}` | `Wick {diag['vix_wick']:.1f}%`"
            )
        with d2:
            st.markdown("**2. GLD & ZROZ (`v2.5` + `[T3]` Vol Brake)**")
            st.markdown(
                f"- {chk(diag['rem_today'] == 1)} **Month-End Rebalance Day** (`{diag['rem_today']}` NYSE day(s) left)\n"
                f"- {chk(diag['g_votes'] >= 2)} **GLD 2-of-3 Votes (`{diag['g_votes']}/3`):** `6M {diag['g_r6m']:+.1f}%` | `>210D` {chk(diag['g_px'] > diag['g_sma210'])} | `12M {diag['g_r12m']:+.1f}%`\n"
                f"  - Locked Mult: **`{diag['g_vm_locked']:.2f}x`** | Spot `RV20 {diag['g_rv20']:.1f}%` | `[T3]` Fired: {chk(diag['g_t3_fired'])}\n"
                f"- {chk(diag['z_anc'] > 0)} **ZROZ `210D` Anchor:** `${diag['z_px']:.2f}` vs `${diag['z_sma210']:.2f}` × **`{diag['z_vm_locked']:.2f}x`** (`[T3]`: {chk(diag['z_t3_fired'])})\n"
                f"- {chk(diag['z_last5'])} **ZROZ Last-5d Flow** (Next rem: `{diag['rem_next']}d`) | `IBS` Vol Gate (`≥18%`): {chk(diag['z_ibs_armed'])} (`{diag['z_rv20']:.1f}%`)\n"
                f"- {chk(diag['z_step_out'])} **OB Step-Out** (`IBS {diag['z_ibs']:.2f}`, `RSI2 {diag['z_rsi2']:.1f}`) | {chk(diag['z_dip_buy'])} **OS Dip-Buy**"
            )
        with d3:
            if use_dbmf:
                st.markdown("**3. Sleeve 4: Simplified `DBMF` Ballast**")
                st.markdown(
                    f"- ✅ **Always-On Managed Futures:** Base `{int(base_w[3]*100)}%` → Recycled **`{sw['S4']*100:.1f}%`** (Cap `{int(caps[3]*100)}%`)\n"
                    f"- Using **DBMF-optimized portfolio weights (`{w_str}`)** rather than `C4-Roth`'s `55/15/15/15` split.\n"
                    f"- Toggle `Use Simplified DBMF Sleeve` OFF above to activate the full 5-asset `C4-Roth` counterweight."
                )
            else:
                c4p = mdata["c4_pack"]
                st.markdown("**3. Sleeve 4: `C4-Roth` Counterweight (No-K1)**")
                st.markdown(
                    f"- {chk(c4p['live_sub_signals']['BNO'] > 0)} **`BNO` Crude (`55H/20L >200D`):** Sig `{c4p['live_sub_signals']['BNO']*100:.0f}%` (S4 Wt `{c4p['live_sleeve_alloc']['BNO']*100:.1f}%`)\n"
                    f"- {chk(c4p['live_sub_signals']['PDBC'] > 0 or c4p['live_sub_signals']['COPX'] > 0)} **`REFL` (`50% PDBC / 25% XME / 25% COPX`):** S4 Wt `{c4p['live_sleeve_alloc']['REFL']*100:.1f}%` (`XME {c4p['live_sub_signals']['XME']*100:.0f}%`, `COPX {c4p['live_sub_signals']['COPX']*100:.0f}%`)\n"
                    f"- {chk(c4p['live_sub_signals']['USDU'] > 0)} **`USDU` (`Dual + ^FVX>75D × VT6`):** Sig `{c4p['live_sub_signals']['USDU']*100:.0f}%` (S4 Wt `{c4p['live_sleeve_alloc']['USDU']*100:.1f}%`)\n"
                    f"- {chk(c4p['live_sub_signals']['GDX'] > 0)} **`GDX` Sniper (`VIX≥32 & !BNO ST3`):** Sig `{c4p['live_sub_signals']['GDX']*100:.0f}%` (S4 Wt `{c4p['live_sleeve_alloc']['GDX']*100:.1f}%`)\n"
                    f"- {chk(c4p['live_sub_signals']['BTC'] > 0)} **`BTC` (`Multi-Spd + 20% Calm 2x BITU`):** Sig `{c4p['live_sub_signals']['BTC']*100:.0f}%` (S4 Wt `{c4p['live_sleeve_alloc']['BTC']*100:.1f}%` | `RV20 {c4p['btc_rv20']:.1f}%` | Calm {chk(c4p['btc_calm'])})"
                )

    # ==========================================================================
    # SUB-TAB 2: BACKTEST & PERFORMANCE (ROTH OR CALIFORNIA AFTER-TAX EVERYWHERE)
    # ==========================================================================
    with sub_bt:
        era = st.radio(
            "Backtest Era",
            ["Real ETFs (2010–Present)", "Extended Proxy (2000–Present — Incl. Dot-Com & GFC)"],
            horizontal=True,
        )

        if era.startswith("Real"):
            hist = hist_real
            era_lbl = "2010+"
        else:
            hist, _ = run_portfolio_engine(
                df_ext, mdata,
                base_w=base_w, caps=caps, qld_cap=qld_cap, recycle_pct=rec_pct,
                use_dbmf=use_dbmf, use_stretch_trim=use_stretch,
                eval_start_date="2000-01-01",
            )
            era_lbl = "2000+"
            st.caption(
                "Stitches ^NDX/QQQ (synth 2x/-2x pre-2006), ^RUT/^GSPC -> IWM/SPY, GC=F/GLD, "
                "1.75x VUSTX -> 1.55x TLT -> ZROZ, HYG/VWEHX credit, and C4-Roth/DBMF proxies."
            )

        # Apply California After-Tax Engine when Taxable (California) is toggled ON
        s4_tax_key = "DBMF" if use_dbmf else "S4_CW"
        if is_taxable_ca:
            if is_futures_mode:
                sim_port = simulate_ca_futures_1256(hist, tax_p, init_nav=100000.0)
            else:
                sim_port = simulate_ca_etf_hifo(hist, tax_p, s4_tax_key, drift_band=drift_band / 100.0, init_nav=100000.0)
            sim_qqq = simulate_ca_etf_hifo(hist, tax_p, s4_tax_key, qqq_bh_only=True, init_nav=100000.0)

            active_ret = sim_port["ret"]
            active_nav = sim_port["nav"]
            qqq_ret_eff = sim_qqq["ret"]
            qqq_nav_eff = sim_qqq["nav"]
            full_m = calc_metrics(active_ret, hist["RF_D"], nav_s=active_nav, end_liq=sim_port["end_liq"])
            qqq_m = calc_metrics(qqq_ret_eff, hist["RF_D"], nav_s=qqq_nav_eff, end_liq=sim_qqq["end_liq"])
            pre_m = calc_metrics(hist["Port_Ret"], hist["RF_D"])

            mod_idx = hist.index >= "2020-01-01"
            mod_m = calc_metrics(active_ret.loc[mod_idx], hist["RF_D"].loc[mod_idx])

            st.info(
                f"**California After-Tax Backtest Active ({ca_vehicle}):** Deducts annual Federal + California FTB tax bills directly "
                f"from portfolio NAV (`Pre-Tax {pre_m['CAGR%']:.2f}%` → `After-Tax Liq {full_m['Liq_CAGR%']:.2f}%` | "
                f"Est. Tax Drag `{(pre_m['CAGR%'] - full_m['Liq_CAGR%']):.2f}%/yr` | Taxes Paid on $100k Start: `${sim_port['taxes_paid']:,.0f}`)."
            )
        else:
            active_ret = hist["Port_Ret"]
            active_nav = (1.0 + active_ret).cumprod() * 100000.0
            qqq_ret_eff = hist["QQQ_Ret"]
            qqq_nav_eff = (1.0 + qqq_ret_eff).cumprod() * 100000.0
            full_m = calc_metrics(active_ret, hist["RF_D"])
            qqq_m = calc_metrics(qqq_ret_eff, hist["RF_D"])
            mod_m = calc_metrics(active_ret.loc["2020-01-01":], hist["RF_D"].loc["2020-01-01":])

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric(
            f"{'After-Tax Liq' if is_taxable_ca else 'Full'} CAGR ({era_lbl})",
            f"{full_m['Liq_CAGR%']:.2f}%",
            f"vs QQQ {qqq_m['Liq_CAGR%']:.2f}%" + (f" | Hold {full_m['CAGR%']:.2f}%" if is_taxable_ca else ""),
        )
        k2.metric("Sharpe / Calmar", f"{full_m['Sharpe']:.2f}", f"Calmar {full_m['Calmar']:.2f} | Mod Sh {mod_m['Sharpe']:.2f}")
        k3.metric("Max Drawdown", f"{full_m['MaxDD%']:.1f}%", f"vs QQQ {qqq_m['MaxDD%']:.1f}% | Ulcer {full_m['Ulcer']:.2f}")
        k4.metric("2020+ CAGR", f"{mod_m['CAGR%']:.2f}%", f"Vol {full_m['Vol%']:.1f}% | DD {mod_m['MaxDD%']:.1f}%")
        k5.metric("Terminal $100k", f"${(sim_port['end_liq'] if is_taxable_ca else active_nav.iloc[-1]):,.0f}", f"Avg Cash {hist['W_Cash'].mean()*100:.1f}%")
        k6.metric("v2.5 Gates Fired", f"T2: {int(hist['T2_Fired'].sum())}d", f"Stretch: {int(hist['Stretch_Fired'].sum())}d")

        eq_df = pd.DataFrame({
            f"Prod v2.5 ({'After-Tax CA' if is_taxable_ca else 'Roth'})": active_nav,
            f"QQQ B&H ({'After-Tax CA' if is_taxable_ca else 'Roth'})": qqq_nav_eff,
        })
        st.markdown(f"#### Growth of $100,000 ({era} — {tax_badge})")
        st.line_chart(eq_df)

        dd_df = pd.DataFrame({
            "Portfolio DD %": (active_nav / active_nav.cummax() - 1.0) * 100.0,
            "QQQ B&H DD %": (qqq_nav_eff / qqq_nav_eff.cummax() - 1.0) * 100.0,
        })
        st.markdown("#### Underwater Drawdown Comparison (%)")
        st.area_chart(dd_df)

        bc1, bc2 = st.columns([1.15, 1.0])
        with bc1:
            st.markdown(f"#### Calendar-Year Returns ({'After-Tax CA' if is_taxable_ca else 'Roth 0%'})")
            yr_df = pd.DataFrame({"Port": active_ret, "QQQ": qqq_ret_eff, "T2": hist["T2_Fired"], "Str": hist["Stretch_Fired"]})
            yr_tbl = yr_df.groupby(yr_df.index.year).apply(
                lambda g: pd.Series({
                    "Prod v2.5%": round(((1.0 + g["Port"]).prod() - 1.0) * 100.0, 1),
                    "QQQ%": round(((1.0 + g["QQQ"]).prod() - 1.0) * 100.0, 1),
                    "MaxDD%": round((((1.0 + g["Port"]).cumprod() / (1.0 + g["Port"]).cumprod().cummax()) - 1.0).min() * 100.0, 1),
                    "T2 d": int(g["T2"].sum()),
                    "Str d": int(g["Str"].sum()),
                })
            )
            st.dataframe(yr_tbl.sort_index(ascending=False), use_container_width=True)
        with bc2:
            st.markdown("#### Top 5 Drawdowns & Sleeve Correlations")
            st.dataframe(top_drawdowns_df(active_ret, 5), use_container_width=True, hide_index=True)
            corr = hist[["Sleeve_Q", "Sleeve_G", "Sleeve_Z", "Sleeve_S4"]].corr().round(2)
            corr.columns = ["QQQ CleanStack", "GLD Monthly", "ZROZ v2.5", "DBMF" if use_dbmf else "C4-Roth"]
            corr.index = corr.columns
            st.dataframe(corr, use_container_width=True)

    # ==========================================================================
    # SUB-TAB 3: SLEEVE CHARTS (ENTRANCES & EXITS) + PROD v2.5 SIGNAL GLOSSARY
    # ==========================================================================
    with sub_sleeves:
        sc1, sc2 = st.columns([3, 1])
        zoom = sc1.radio(
            "Chart Window (scroll/drag on any chart to zoom further)",
            ["Last 2 Years", "2020–Present", "Real ETFs (2010–Present)", "Extended Proxy (2000–Present)"],
            index=1,
            horizontal=True,
        )
        use_log = sc2.checkbox("Log Price Scale", value=True)

        if zoom == "Extended Proxy (2000–Present)":
            h_vis, _ = run_portfolio_engine(
                df_ext, mdata,
                base_w=base_w, caps=caps, qld_cap=qld_cap, recycle_pct=rec_pct,
                use_dbmf=use_dbmf, use_stretch_trim=use_stretch, eval_start_date="2000-01-01",
            )
        elif zoom == "Real ETFs (2010–Present)":
            h_vis = hist_real
        elif zoom == "2020–Present":
            h_vis = hist_real.loc["2020-01-01":]
        else:
            h_vis = hist_real.iloc[-504:]

        # --- CHART 1: QQQ CLEANSTACK v2.5 ---
        qm = calc_metrics(h_vis["Sleeve_Q"], h_vis["RF_D"])
        st.markdown(f"### 1. Equities — QQQ CleanStack v2.5 (`{qm['CAGR%']:.1f}%` CAGR | `{qm['Sharpe']:.2f}` Sharpe | `{qm['MaxDD%']:.1f}%` MaxDD)")

        def q_ev_label(row) -> str:
            st_c = int(row["Q_State"])
            if st_c == 2:
                return "Stretch Trim (QLD 40%)" if row["Stretch_Fired"] else "Enter 2x QLD"
            if st_c == 1:
                return "1x QQQ ([T2-Credit])" if row["T2_Fired"] else "1x QQQ (RV10/20 > 25%)"
            if st_c == 3:
                return "Bot_VIX_T1 (1x QQQ 21d)"
            if st_c == -1:
                return "Enter -2x QID (50% Cap)"
            return "Exit to Cash (SGOV)"

        q_sig_s = h_vis.apply(q_ev_label, axis=1)
        q_chg_mask = q_sig_s != q_sig_s.shift(1)
        q_chg = h_vis[q_chg_mask].iloc[1:]
        q_ev = pd.DataFrame({
            "Date": q_chg.index,
            "Price": q_chg["Q_Close"].values,
            "Signal": q_sig_s.loc[q_chg.index].values,
        })
        q_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Q_Close"].values, "SMA": h_vis["Q_SMA200"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                q_px_df, q_ev, sma_label="200D SMA",
                color_map={
                    "Enter 2x QLD": "#22C55E",
                    "Stretch Trim (QLD 40%)": "#14B8A6",
                    "1x QQQ (RV10/20 > 25%)": "#38BDF8",
                    "1x QQQ ([T2-Credit])": "#6366F1",
                    "Bot_VIX_T1 (1x QQQ 21d)": "#A855F7",
                    "Exit to Cash (SGOV)": "#F59E0B",
                    "Enter -2x QID (50% Cap)": "#EF4444",
                },
                shape_map={
                    "Enter 2x QLD": "triangle-up",
                    "Stretch Trim (QLD 40%)": "square",
                    "1x QQQ (RV10/20 > 25%)": "triangle-up",
                    "1x QQQ ([T2-Credit])": "diamond",
                    "Bot_VIX_T1 (1x QQQ 21d)": "diamond",
                    "Exit to Cash (SGOV)": "circle",
                    "Enter -2x QID (50% Cap)": "triangle-down",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 2: GLD MONTHLY + [T3] ---
        gm = calc_metrics(h_vis["Sleeve_G"], h_vis["RF_D"])
        st.markdown(f"### 2. Gold — GLD Monthly 2-of-3 + `[T3]` Brake (`{gm['CAGR%']:.1f}%` CAGR | `{gm['Sharpe']:.2f}` Sharpe | `{gm['MaxDD%']:.1f}%` MaxDD)")
        g_prev_e = h_vis["E_G"].shift(1)
        g_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe = g_prev_e.loc[dt]
            if row["E_G"] > 1e-6 and pe <= 1e-6:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Enter Gold Trend (2-of-3)"})
            elif row["E_G"] <= 1e-6 and pe > 1e-6:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Exit to Cash (SGOV)"})
            elif abs(row["E_G"] - pe) > 0.05:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Vol_Mult Scale Up" if row["E_G"] > pe else "Vol_Mult / [T3] Trim"})
        g_ev = pd.DataFrame(g_events) if g_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        st.altair_chart(
            build_sleeve_signal_chart(
                pd.DataFrame({"Date": h_vis.index, "Price": h_vis["G_Close"].values, "SMA": h_vis["G_SMA210"].values}),
                g_ev, sma_label="210D SMA",
                color_map={"Enter Gold Trend (2-of-3)": "#22C55E", "Vol_Mult Scale Up": "#38BDF8", "Vol_Mult / [T3] Trim": "#F59E0B", "Exit to Cash (SGOV)": "#EF4444"},
                shape_map={"Enter Gold Trend (2-of-3)": "triangle-up", "Vol_Mult Scale Up": "diamond", "Vol_Mult / [T3] Trim": "triangle-down", "Exit to Cash (SGOV)": "circle"},
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 3: ZROZ v2.5 + [T3] ---
        zm = calc_metrics(h_vis["Sleeve_Z"], h_vis["RF_D"])
        st.markdown(f"### 3. Bonds — ZROZ v2.5 Stack + `[T3]` Brake (`{zm['CAGR%']:.1f}%` CAGR | `{zm['Sharpe']:.2f}` Sharpe | `{zm['MaxDD%']:.1f}%` MaxDD)")
        z_prev_e = h_vis["E_Z"].shift(1)
        z_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe = z_prev_e.loc[dt]
            if row["E_Z"] > pe + 0.05:
                lbl = "OS Dip-Buy (IBS/RSI2)" if row["Z_Dip"] else ("Last 5d Flow Entry" if (row["Z_Last5"] and row["Z_Anc"] == 0) else "Enter 10M Trend")
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": lbl})
            elif row["E_Z"] < pe - 0.05:
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": "OB Step-Out (IBS/RSI2)" if row["Z_Step"] else "Exit / [T3] Trim"})
        z_ev = pd.DataFrame(z_events) if z_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        st.altair_chart(
            build_sleeve_signal_chart(
                pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Z_Close"].values, "SMA": h_vis["Z_SMA210"].values}),
                z_ev, sma_label="210D SMA",
                color_map={"Enter 10M Trend": "#22C55E", "Last 5d Flow Entry": "#38BDF8", "OS Dip-Buy (IBS/RSI2)": "#A855F7", "OB Step-Out (IBS/RSI2)": "#F59E0B", "Exit / [T3] Trim": "#EF4444"},
                shape_map={"Enter 10M Trend": "triangle-up", "Last 5d Flow Entry": "diamond", "OS Dip-Buy (IBS/RSI2)": "triangle-up", "OB Step-Out (IBS/RSI2)": "triangle-down", "Exit / [T3] Trim": "circle"},
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 4: SLEEVE 4 (C4-ROTH OR DBMF) ---
        s4m = calc_metrics(h_vis["Sleeve_S4"], h_vis["RF_D"])
        st.markdown(f"### 4. Counterweight — {s4_label} (`{s4m['CAGR%']:.1f}%` CAGR | `{s4m['Sharpe']:.2f}` Sharpe | `{s4m['MaxDD%']:.1f}%` MaxDD)")
        s4_idx_px = (1.0 + h_vis["Sleeve_S4"]).cumprod() * 100.0
        st.altair_chart(
            build_sleeve_signal_chart(
                pd.DataFrame({"Date": h_vis.index, "Price": s4_idx_px.values, "SMA": s4_idx_px.rolling(200).mean().values}),
                pd.DataFrame(columns=["Date", "Price", "Signal"]),
                sma_label="200D SMA", color_map={}, shape_map={}, use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- SIGNAL GLOSSARY ---
        st.divider()
        st.markdown("## Signal & Execution Glossary (`Prod v2.5` + California Tax Architecture)")
        st.markdown("""
#### Sleeve 1: Equities — QQQ CleanStack `v2.5` (`55%` Base / `65%` `2x QLD` Cap / `75%` `1x QQQ` Cap; `50%` Base under `DBMF` Mode)
- **`v2.3` Asymmetric `2.0%` 200D Buffer:** Enters Bull Regime above `200D SMA`; exits below `0.98 × 200D SMA`.
- **`v2.5` Fast/Std Volatility Gate (`max(RV10, RV20) ≤ 25%`):** Steps `2x QLD` down to `1x QQQ` if either 10-day or 20-day realized volatility exceeds `25%`.
- **`v2.5` Stretch Trim (`Row 10`):** When `QQQ / 200D SMA ≥ 1.20` (latch clears at `≤ 1.16`), keeps `QLD` active without ticker-swap churn but lowers the `QLD` cap from `65% → 40%` (`80%` notional), recycling `+25%` into Sleeves 2–4.
- **`v2.5` `[T2-Credit]` Rate-Shock Gate:** Drops `2x QLD → 1x QQQ` when `ZROZ` Monthly Anchor is OFF **AND** `USDU` is ON **AND** `HYG/IEF < 20D SMA`.
- **`v2.2` Small-Cap Breadth Gate:** Exits to `0x` Cash if `QQQ < 50D SMA` **AND** `IWM/SPY 63d < -5.0%`.
- **`State -1` Exhaustion Short (`50%` `2x QID` = `-100%` Notional):** Fires on `(QQQ/SPY 5d > 2% & RSI(2) ≥ 90 & IBS ≥ 0.70)` or `(Post-OpEx 1–5d & RSI(2) ≥ 90 & IBS ≥ 0.80)`; exits `< 3D SMA` or `10d` max.
- **`Bot_VIX_T1` Climax Bounce:** Deploys `1x QQQ` for `21d` during Bear Regime on VIX term-structure inversion (`VIX/VIX3M ≥ 1.05 & VRP ≥ 10`) rollover.

#### Sleeves 2 & 3: `GLD` & `ZROZ` + `[T3]` Mid-Month `1.5×` Vol Brake
- **`GLD`:** Monthly 2-of-3 trend (`126d`, `210D`, `252d`) × `clip(15%/RV20, 0.25, 1.00)`.
- **`ZROZ`:** Monthly `210D` Anchor × `clip(15%/RV20, 0.25, 1.00)` + Last-5-NYSE-Days `100%` + Vol-Gated `IBS/RSI(2)` (`RV20 ≥ 18%`).
- **`[T3]` Vol Brake:** If mid-month `RV20` spikes `≥ 1.5×` the month-start locked `RV20`, ratchets sleeve exposure down immediately (down-only, never scales up mid-month).

#### Sleeve 4: `C4-Roth` Counterweight (Default) vs. Simplified `DBMF`
- **`C4-Roth` (`55/15/15/15` @ `75/35/30/50` Caps):** Inverse-63d-vol weighted blend of `BNO` (`55H/20L >200D`), `REFL` (`50% PDBC` No-K1 + `25% XME` + `25% COPX`), `GDX` Sniper (`VIX ≥ 32` & `!BNO ST3`), `USDU` (`Dual + ^FVX>75D × Wkly VT6`), and `BTC` Multi-Speed with `20%` Calm `2x BITU`.
- **Simplified `DBMF` Toggle (`50/15/25/10` @ `65/45/35/30` Caps):** Automatically restores DBMF-optimized portfolio weights and caps for single-ticker simplicity.

#### California Taxable Execution (`Option A`: Direct T-Bills + Section 1256 Micro Futures)
- **Why Futures Beat ETFs in California:** Swapping `QQQ`/`QLD`/`QID`/`GLD`/`ZROZ`/`BNO`/`COPX`/`BTC` to CME Micro Futures (`/MNQ`, `/MGC`, `/MWN`, `/MCL`, `/MHG`, `/MBT`) unlocks **60/40 Federal tax rates** (`17.8%–18.6%` Fed vs. `22%–24%` STCG in a `$55k–$100k` W2 bracket), **3-year Federal loss carryback**, **zero wash sales**, **0% California state tax on the 80% Direct T-Bill collateral**, and eliminates `0.95%–1.73%` leveraged ETF expense drag.
""")

    # ==========================================================================
    # SUB-TAB 4: RECENT SIGNAL LOG
    # ==========================================================================
    with sub_log:
        st.markdown(f"#### Last 25 Trading Days — Realized Weights & Daily Returns ({tax_badge})")
        if is_taxable_ca:
            sim_log = simulate_ca_futures_1256(hist_real, tax_p) if is_futures_mode else simulate_ca_etf_hifo(hist_real, tax_p, "DBMF" if use_dbmf else "S4_CW", drift_band=drift_band / 100.0)
            log_ret = sim_log["ret"]
        else:
            log_ret = hist_real["Port_Ret"]

        recent = hist_real[["Q_State", "T2_Fired", "Stretch_Fired", "W_Q", "W_G", "W_Z", "W_S4", "W_Cash"]].tail(25).copy()
        recent["Ret"] = log_ret.tail(25)
        recent = recent.iloc[::-1]
        recent["Q_State"] = recent["Q_State"].map({2: "QLD (2x)", 1: "QQQ (1x)", 3: "QQQ (BotVIX)", 0: "Cash (0x)", -1: "QID (-2x 50%)"})
        recent["T2_Fired"] = recent["T2_Fired"].map(lambda x: "YES" if x else "—")
        recent["Stretch_Fired"] = recent["Stretch_Fired"].map(lambda x: "40% Cap" if x else "—")
        for col in ["W_Q", "W_G", "W_Z", "W_S4", "W_Cash"]:
            recent[col] = (recent[col] * 100.0).map("{:.1f}%".format)
        recent["Ret"] = (recent["Ret"] * 100.0).map("{:+.2f}%".format)
        recent.columns = ["Equity State", "[T2]", "Stretch", "W_Q", "W_G", "W_Z", "W_DBMF" if use_dbmf else "W_C4", "W_Cash", "Daily Ret"]
        recent.index = recent.index.strftime("%Y-%m-%d")
        st.dataframe(recent, use_container_width=True)

    # ==========================================================================
    # SUB-TAB 5: RESEARCH ARCHIVE, 140-YEAR AUDIT & GRAVEYARD
    # ==========================================================================
    with sub_arch:
        st.markdown("### 1. 140-Year Continuous Blind Audit & Finalized `Prod v2.5` Proofs")
        audit_df = pd.DataFrame([
            {"Validation Study": "140Y Apples-to-Apples Eq-Only (1886–2026)", "Headline Proof": "11.53% vs 9.73% B&H | 0.59 vs 0.42 Sh | -43.0% vs -84.1% DD", "Takeaway": "200D+2% & max(RV10,RV20)<=25% beat B&H across 140Y; held 1929–32 (-84%) to -17.8% DD."},
            {"Validation Study": "1886–1954 Overfit Rule Matrix (15 Variants)", "Headline Proof": "COMBO-HARD halved 140Y CAGR (11.53% -> 5.43%) & Sharpe (0.59 -> 0.27)", "Takeaway": "Filter stacking kills robustness; orthogonal multi-asset sleeves beat layered single-asset gates."},
            {"Validation Study": "Stretch Trim Audit (Row 10: >1.20/<=1.16 -> QLD 40%)", "Headline Proof": "7W-1L across 27Y (+0.48% Real / +0.43% 27Y CAGR; +0.04 Sh; 0 extra swaps)", "Takeaway": "Beat or tied every decade + blind 1986–99 ^NDX (+0.66% CAGR) while recycling +25% into S2–S4."},
            {"Validation Study": "California After-Tax Audit ($55k–$100k W2 / $300k)", "Headline Proof": "Sec 1256 Futures beat Verbatim Taxable ETFs by +4.5% to +8.3%/yr Liq CAGR", "Takeaway": "60/40 Federal + 0% CA tax on 80% Direct T-Bills + zero leveraged ETF ER saves ~$5.5k–$7k/yr."},
            {"Validation Study": "Why v4.2 Stays Advisory-Only Outside ETF Engine", "Headline Proof": "Realistic +63d bottom lag turned v4.2 into -1.3% to -2.7%/yr drag w/ 0 DD cut", "Takeaway": "Keep v4.2 in its dedicated CapEx Cycle tab for discretionary puts, CSPs & macro context."},
        ])
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

        st.markdown("""
### 2. Graveyard (Tested & Discarded — Do Not Re-Introduce)
- **`[T1]` Bond Inflation Brake (`BNO` & `USDU` disabling `ZROZ` dips):** Hurt standalone `ZROZ` (`7.49% -> 6.82%`, MaxDD `-27.5% -> -29.7%`).
- **`[T4]` / `[T5]` / `[T6]` `Bot_VIX_T1` Cross-Asset Triggers (`BTC`, `GDX`, `USDU`):** Blew up `BTC` MaxDD (`-43.6% -> -64.7%`) and degraded `GDX` & `USDU` Sharpe.
- **Persistent `< 200D` Bear Shorts (`[R4b]`):** Lost CAGR, Sharpe, and worsened MaxDD in *both* `1886–1954` and `1955–2026` due to bear-market face-rippers.
- **Raw `[T2_BASE]` Without Credit Confirmation:** Bled `-18.3%` in 2024 during healthy growth-driven rate hikes; replaced by `[T2-Credit]` (`HYG/IEF < 20D`).
- **`QQQ < 50D` De-Lever, `IWM/QQQ` Rotation, Raw Stretch Trim Without Hysteresis, & `SLV/DXY` Gold Gates:** All failed multi-decade robustness or churn checks.
""")


if __name__ == "__main__":
    st.set_page_config(page_title="Multi-Asset Tactical Engine — Prod v2.5 (FULL-65)", page_icon="📈", layout="wide")
    render_portfolio_engine_tab()
