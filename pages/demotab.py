import io
import math
import urllib.request
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay

warnings.filterwarnings("ignore")
alt.data_transformers.disable_max_rows()


# ==============================================================================
# 1. CALENDAR, SKEWED BLACK-SCHOLES & CALIFORNIA TAX PROFILES (ZERO SCIPY)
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

CA_TAX_BRACKETS = {
    "CA Mid-High ($55k–$100k W2 + Gains | 24% Fed / 9.3% CA)": {
        "fed_st": 0.240, "fed_lt": 0.150, "niit": 0.000, "ca_ord": 0.093,
    },
    "CA Lower-Mid ($55k–$75k W2 | 22% Fed / 9.3% CA)": {
        "fed_st": 0.220, "fed_lt": 0.150, "niit": 0.000, "ca_ord": 0.093,
    },
    "CA Top Bracket (>$1M MAGI | 37%+3.8% Fed / 13.3% CA)": {
        "fed_st": 0.370, "fed_lt": 0.200, "niit": 0.038, "ca_ord": 0.133,
    },
}

CRASH_WINDOWS = [
    ("Dot-Com 00–02", "2000-03-10", "2002-10-09"),
    ("GFC 07–09",     "2007-10-09", "2009-03-09"),
    ("COVID 2020",    "2020-02-19", "2020-04-30"),
    ("Rates 2022",    "2022-01-03", "2022-10-12"),
]


def chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if S <= 0.0 or K <= 0.0 or T <= 1e-6 or sigma <= 1e-6:
        return max(S - K, 0.0)
    vt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vt
    return float(S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d1 - vt))


def bs_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if S <= 0.0 or K <= 0.0 or T <= 1e-6 or sigma <= 1e-6:
        return max(K - S, 0.0)
    vt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vt
    return float(K * math.exp(-r * T) * _norm_cdf(-(d1 - vt)) - S * _norm_cdf(-d1))


def skew_iv(base_iv: float, S: float, K: float, is_put: bool = True, is_bond: bool = False) -> float:
    """Empirical equity downside skew (+12 vol pts per 10% OTM) & mild upside call crush."""
    if is_bond:
        return max(0.08, base_iv)
    otm_down = max(0.0, 1.0 - K / max(S, 1e-6))
    otm_up = max(0.0, K / max(S, 1e-6) - 1.0)
    if is_put:
        return min(1.50, max(0.12, base_iv + min(0.25, 1.20 * otm_down)))
    return min(1.50, max(0.12, base_iv - min(0.04, 0.25 * otm_up)))


def calc_rsi(s: pd.Series, period: int = 2) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + g / l.replace(0, np.nan)))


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


def stretch_latch(arr: np.ndarray, hi: float = 1.20, lo: float = 1.16) -> np.ndarray:
    out, on = np.zeros(len(arr), dtype=bool), False
    for i in range(len(arr)):
        v = arr[i]
        if np.isnan(v):
            on = False
        elif (not on) and v >= hi:
            on = True
        elif on and v <= lo:
            on = False
        out[i] = on
    return out


def donchian_long(px_s: pd.Series, hi_win: int = 55, lo_win: int = 20, tf=None) -> np.ndarray:
    v = px_s.values
    hi, lo = px_s.rolling(hi_win).max().shift(1).values, px_s.rolling(lo_win).min().shift(1).values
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


def recycle_weights_row(raw_w: np.ndarray, caps: np.ndarray) -> np.ndarray:
    wt = np.minimum(raw_w.copy(), caps)
    if wt.sum() <= 1e-9:
        return wt
    idle = max(0.0, 1.0 - wt.sum())
    for _ in range(4):
        room = np.where(wt > 1e-9, np.maximum(0.0, caps - wt), 0.0)
        if idle <= 1e-9 or room.sum() <= 1e-9:
            break
        aw = np.where(room > 1e-9, wt, 0.0)
        add = np.minimum(room, idle * (aw / aw.sum()))
        wt += add
        idle = max(0.0, idle - add.sum())
    return wt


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


def _fetch_fred(sid: str, timeout: int = 4) -> pd.Series:
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], dtype="datetime64[ns]"))
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            df = pd.read_csv(io.BytesIO(resp.read()), index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        if s.empty:
            return empty
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize().astype("datetime64[ns]")
        return s.sort_index()
    except Exception:
        return empty


# ==============================================================================
# 2. CACHED 1999–PRESENT MARKET & MACRO LOADER (WITH YAHOO-NATIVE FRED FALLBACK)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner="Loading 1999–Present Prod v2.5 + Crash Alpha Universe...")
def load_crash_alpha_data() -> dict:
    tkrs = sorted(set([
        "SPY", "QQQ", "QLD", "QID", "PSQ", "RSP", "IWM", "^RUT", "^GSPC", "^NDX",
        "XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB",
        "GLD", "GC=F", "GDX", "^XAU", "ZROZ", "TLT", "VUSTX", "IEF", "VFITX",
        "HYG", "VWEHX", "BIZD", "XME", "PDBC", "DBC", "COPX", "FCX", "HG=F",
        "BNO", "USO", "CL=F", "IBIT", "BITU", "BTC-USD", "USDU", "UUP", "DX-Y.NYB",
        "^FVX", "^TNX", "^VIX", "^VIX3M", "^IRX", "^N225", "^KS11", "^TWII", "^AEX",
        "NQ=F", "ZN=F", "SGOV",
    ]))
    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    def _fld(name: str) -> pd.DataFrame:
        out = raw[name].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[name]].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        return out.sort_index()

    c_all, o_all, h_all, l_all = _fld("Close"), _fld("Open"), _fld("High"), _fld("Low")
    days = c_all[["SPY", "QQQ", "^GSPC", "^VIX"]].dropna().index
    align = lambda s: s.reindex(days).ffill()

    live_px = {}
    for t in c_all.columns:
        s = c_all[t].dropna()
        if not s.empty:
            live_px[t] = float(s.iloc[-1])

    rf_ann = align(c_all["^IRX"]).bfill().fillna(2.0).clip(lower=0.0) / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0

    def stitch_r(chain):
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        return r.fillna(0.0)

    def despike(tkr, max_dev=0.12):
        s = c_all[tkr].reindex(days).ffill()
        return s.where((s / s.rolling(5, min_periods=1).median() - 1.0).abs() <= max_dev, np.nan).ffill().bfill()

    r_spy = stitch_r(["SPY"])
    r_qqq = stitch_r(["QQQ", "^NDX"])
    r_iwm = stitch_r(["IWM", "^RUT"])
    r_gld = stitch_r(["GLD", "GC=F", "^XAU"])
    r_tlt = c_all["TLT"].reindex(days).pct_change(fill_method=None).combine_first(
        rf_d + 1.15 * (c_all["VUSTX"].reindex(days).pct_change(fill_method=None) - rf_d)
    ).fillna(0.0)
    r_zroz = c_all["ZROZ"].reindex(days).pct_change(fill_method=None).combine_first(
        (rf_d + 1.55 * (c_all["TLT"].reindex(days).pct_change(fill_method=None) - rf_d)).combine_first(
            rf_d + 1.75 * (c_all["VUSTX"].reindex(days).pct_change(fill_method=None) - rf_d)
        )
    ).fillna(0.0)
    r_ief = stitch_r(["IEF", "VFITX"])
    r_hyg = stitch_r(["HYG", "VWEHX"])
    r_bizd = stitch_r(["BIZD", "HYG", "VWEHX"])
    r_xme, r_copx, r_gdx = stitch_r(["XME", "XLB"]), stitch_r(["COPX", "FCX"]), stitch_r(["GDX", "^XAU"])
    r_hg = c_all["HG=F"].reindex(days).pct_change(fill_method=None).clip(-0.15, 0.15).combine_first(
        c_all["FCX"].reindex(days).pct_change(fill_method=None)
    ).fillna(0.0)
    r_oil = c_all["BNO"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["USO"].reindex(days).pct_change(fill_method=None)
    ).combine_first(
        c_all["CL=F"].reindex(days).pct_change(fill_method=None).clip(-0.30, 0.30) + rf_d - 0.0075 / 252.0
    ).combine_first(stitch_r(["XLE"])).fillna(0.0)
    r_pdbc = c_all["PDBC"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["DBC"].reindex(days).pct_change(fill_method=None)
    ).combine_first((r_oil + r_gld + r_hg) / 3.0).fillna(0.0)
    r_usdu = c_all["USDU"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["UUP"].reindex(days).pct_change(fill_method=None)
    ).combine_first(
        despike("DX-Y.NYB", 0.06).pct_change(fill_method=None).clip(-0.06, 0.06) + rf_d - 0.0075 / 252.0
    ).fillna(0.0)

    btc_c = c_all["BTC-USD"].reindex(days) if "BTC-USD" in c_all.columns else pd.Series(np.nan, index=days)
    fb = btc_c.first_valid_index()
    r_btc1 = (c_all["IBIT"].reindex(days).pct_change(fill_method=None) if "IBIT" in c_all.columns else pd.Series(np.nan, index=days)).combine_first(
        btc_c.pct_change(fill_method=None)
    )
    if fb is not None:
        r_btc1.loc[fb] = 0.0
        r_btc1.loc[r_btc1.index < fb] = np.nan
    r_btc2 = (c_all["BITU"].reindex(days).pct_change(fill_method=None) if "BITU" in c_all.columns else pd.Series(np.nan, index=days)).combine_first(
        (2.0 * r_btc1 - rf_d - 0.0173 / 252.0).clip(lower=-0.95)
    )

    sec9 = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
    r_rsp = c_all["RSP"].reindex(days).pct_change(fill_method=None).combine_first(
        pd.concat([c_all[s].reindex(days).pct_change(fill_method=None) for s in sec9 if s in c_all.columns], axis=1).mean(axis=1)
    ).fillna(0.0)

    px = {k: (1.0 + v.fillna(0.0)).cumprod() * 100.0 for k, v in [
        ("SPY", r_spy), ("QQQ", r_qqq), ("RSP", r_rsp), ("IWM", r_iwm),
        ("GLD", r_gld), ("GDX", r_gdx), ("ZROZ", r_zroz), ("TLT", r_tlt),
        ("IEF", r_ief), ("HYG", r_hyg), ("BIZD", r_bizd), ("XME", r_xme),
        ("PDBC", r_pdbc), ("COPX", r_copx), ("HG", r_hg), ("BNO", r_oil),
        ("USDU", r_usdu), ("BTC", r_btc1.fillna(0.0)),
    ]}
    # Scale SPY/QQQ/IWM/TLT to end at live prices for clean chart axes
    for k in ("SPY", "QQQ", "IWM", "TLT"):
        if k in live_px and px[k].iloc[-1] > 0:
            px[k] = px[k] * (live_px[k] / px[k].iloc[-1])

    px["VIX"] = align(c_all["^VIX"]).bfill()
    px["VIX_H"] = align(h_all["^VIX"]).fillna(px["VIX"])
    px["VIX3M"] = align(c_all["^VIX3M"]).combine_first(px["VIX"].rolling(63, min_periods=20).mean().clip(lower=14.0) * 1.05).bfill()
    px["FVX"] = despike("^FVX", 0.25)
    px["TNX"] = despike("^TNX", 0.25)

    # FRED Macro Fetch + Automatic Yahoo-Native Fallback (No Silent Breakage!)
    walcl, wtregen, rrp = _fetch_fred("WALCL"), _fetch_fred("WTREGEN"), _fetch_fred("RRPONTSYD")
    hy_oas, bb_oas, tips10 = _fetch_fred("BAMLH0A0HYM2") * 100.0, _fetch_fred("BAMLH0A1HYBB") * 100.0, _fetch_fred("DFII10")
    fred_ok = all(len(s) > 100 for s in [walcl, hy_oas, bb_oas, tips10])

    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)
    if fred_ok:
        liq_4w = (
            (walcl / 1000.0).reindex(days, method="ffill")
            - (wtregen / 1000.0).reindex(days, method="ffill")
            - rrp.reindex(days, method="ffill").fillna(0.0)
        ).diff(20).shift(1)
        anti_qe = (liq_4w.isna() | (liq_4w < 75.0)).values
        hy_pct = (hy_oas.rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
        bb_pct = (bb_oas.rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
        bb_bps = bb_oas.reindex(days, method="ffill").shift(1)
        t10_s = tips10.reindex(days, method="ffill").shift(1)
        p4_real = ((t10_s >= 2.0) | ((t10_s - t10_s.rolling(504, min_periods=60).min()) >= 1.25)).fillna(False).astype(float) * 6.0
        p4_bb = ((bb_pct >= 75.0) | (bb_bps >= 200.0)).fillna(False).astype(float) * 3.0
        p4_liq = (hy_pct >= 75.0).fillna(False).astype(float) * 3.0
    else:
        liq_4w = pd.Series(np.nan, index=days)
        anti_qe = (~((px["VIX"].shift(1) >= 38.0) & (px["TLT"].pct_change(15).shift(1) >= 0.08))).fillna(True).values
        cr_stress_pct = ((1.0 / hyg_ief).rolling(756, min_periods=60).rank(pct=True) * 100.0).shift(1)
        tnx_2y_chg = (px["TNX"] - px["TNX"].rolling(504, min_periods=60).min()).shift(1)
        p4_real = ((px["TNX"].shift(1) >= 4.25) | (tnx_2y_chg >= 1.50)).fillna(False).astype(float) * 6.0
        p4_bb = (cr_stress_pct >= 75.0).fillna(False).astype(float) * 3.0
        p4_liq = (cr_stress_pct >= 80.0).fillna(False).astype(float) * 3.0

    rsp_spy = px["RSP"] / px["SPY"]
    p2_breadth = (((rsp_spy <= rsp_spy.rolling(63).max() * 0.97) & (rsp_spy < rsp_spy.rolling(50).mean())) | (rsp_spy < rsp_spy.rolling(200).mean())).fillna(False).astype(float) * 8.0
    can_brk = pd.Series(0.0, index=days)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in c_all.columns and not c_all[tk].dropna().empty:
            cs = align(c_all[tk])
            can_brk += ((cs < cs.rolling(200).mean()) | ((cs / cs.rolling(252, min_periods=20).max() - 1.0) <= -0.08)).fillna(False).astype(float)
    p4_bizd = (px["BIZD"] < px["BIZD"].rolling(50).mean()).fillna(False).astype(float) * 4.0
    v42_pct = pd.Series((((p2_breadth + (can_brk * 3.0).clip(upper=12.0) + p4_real + p4_bizd + p4_bb + p4_liq) / 36.0) * 100.0).fillna(0.0).values, index=days)

    return {
        "days": days, "px": px, "live_px": live_px,
        "c_all": c_all, "o_all": o_all, "h_all": h_all, "l_all": l_all,
        "rf_ann": rf_ann, "rf_d": rf_d,
        "rets": {
            "SPY": r_spy, "QQQ": r_qqq, "IWM": r_iwm, "GLD": r_gld, "ZROZ": r_zroz, "TLT": r_tlt,
            "HYG": r_hyg, "XME": r_xme, "COPX": r_copx, "GDX": r_gdx, "BNO": r_oil,
            "PDBC": r_pdbc, "USDU": r_usdu, "BTC1": r_btc1, "BTC2": r_btc2,
        },
        "fred_ok": fred_ok, "liq_4w": liq_4w, "anti_qe": anti_qe, "v42_pct": v42_pct,
    }


# ==============================================================================
# 3. CALIFORNIA SEC 1256 TAX ENGINE + TRUE DAILY-MTM SKEWED OPTIONS SIMULATOR
# ==============================================================================
def apply_tax_sec1256(ex_ret_s: pd.Series, rf_s: pd.Series, tax_p: dict = None, init_nav: float = 100000.0) -> pd.Series:
    """Apply CA Section 1256 (60/40 Fed w/ 3-yr carryback, CA ordinary, 0% CA on T-bills) or 0% Roth."""
    dates = ex_ret_s.index
    ex_v, rf_v = ex_ret_s.values, rf_s.reindex(dates).fillna(0.0).values
    if tax_p is None:
        return pd.Series(ex_v + rf_v, index=dates)

    b1256_fed = 0.60 * (tax_p["fed_lt"] + tax_p["niit"]) + 0.40 * (tax_p["fed_st"] + tax_p["niit"])
    fed_st, niit, ca_ord = tax_p["fed_st"], tax_p["niit"], tax_p["ca_ord"]

    nav = np.zeros(len(dates))
    cash, s1256_yr, ust_yr, fed_cf, ca_cf, hist_1256 = init_nav, 0.0, 0.0, 0.0, 0.0, []
    for i in range(len(dates)):
        tb = cash * rf_v[i]
        fp = cash * ex_v[i]
        cash = max(1.0, cash + tb + fp)
        ust_yr += tb
        s1256_yr += fp
        if (i == len(dates) - 1) or (dates[i + 1].year != dates[i].year):
            if s1256_yr >= 0:
                u = min(fed_cf, s1256_yr); fed_cf -= u
                net_f = s1256_yr - u
                fed_tax = net_f * b1256_fed + ust_yr * (fed_st + niit)
                hist_1256.append(net_f)
            else:
                loss, ref = -s1256_yr, 0.0
                for k in range(max(0, len(hist_1256) - 3), len(hist_1256)):
                    if loss <= 1e-6:
                        break
                    if hist_1256[k] > 0:
                        u = min(hist_1256[k], loss); hist_1256[k] -= u; loss -= u; ref += u * b1256_fed
                ded = min(3000.0, loss); fed_cf += (loss - ded)
                fed_tax = -ref - ded * fed_st + ust_yr * (fed_st + niit)
                hist_1256.append(0.0)
            if s1256_yr >= 0:
                u = min(ca_cf, s1256_yr); ca_cf -= u
                ca_tax = (s1256_yr - u) * ca_ord
            else:
                lca = -s1256_yr; dca = min(3000.0, lca); ca_cf += (lca - dca)
                ca_tax = -dca * ca_ord
            cash = max(1.0, cash - (fed_tax + ca_tax))
            s1256_yr = ust_yr = 0.0
        nav[i] = cash
    nav_s = pd.Series(nav, index=dates)
    return nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0)


def apply_tax_spy_bh(r_spy: pd.Series, tax_p: dict = None, init_nav: float = 100000.0) -> pd.Series:
    """After-tax SPY Buy & Hold (1.5% qual div taxed annually, terminal LTCG on liquidation)."""
    if tax_p is None:
        return r_spy.copy()
    dates = r_spy.index
    r_v = r_spy.values
    q_rate = (tax_p["fed_lt"] + tax_p["niit"]) + tax_p["ca_ord"]
    nav = np.zeros(len(dates))
    val, basis, div_yr = init_nav, init_nav, 0.0
    for i in range(len(dates)):
        val *= (1.0 + r_v[i])
        d_amt = val * (0.015 / 252.0)
        div_yr += d_amt
        basis += d_amt
        if (i == len(dates) - 1) or (dates[i + 1].year != dates[i].year):
            val = max(1.0, val - div_yr * q_rate)
            div_yr = 0.0
        nav[i] = val
    nav_s = pd.Series(nav, index=dates)
    return nav_s.pct_change().fillna(nav_s.iloc[0] / init_nav - 1.0)


def sim_mtm_debit_option(
    days: pd.DatetimeIndex, px_s: pd.Series, vix_s: pd.Series, rf_ann: pd.Series,
    anti_qe: np.ndarray, trig_mask: np.ndarray, risk_wt: float,
    opt_type: str = "PUT_SPREAD", k1_pct: float = 0.95, k2_pct: float = 0.75,
    dte: int = 126, max_hold: int = 105, cooldown: int = 42,
    vix_cap: float = 28.0, profit_tgt: float = 2.5, spread_pct: float = 0.05,
    is_bond: bool = False, min_iv: float = 0.14,
) -> tuple[pd.Series, pd.Series, list]:
    """True Daily Mark-to-Market P&L with Empirical Skew & No End-of-Sample Blind Spot."""
    n = len(days)
    rv20 = (px_s.pct_change().rolling(20).std() * np.sqrt(252)).fillna(0.20).values
    S_arr, r_arr, vix_arr = px_s.values, rf_ann.values, vix_s.values
    pnl = np.zeros(n)
    entry_mask = np.zeros(n, dtype=bool)
    active = []
    trade_log = []
    last_open = -999

    def price_mid(j, K1, K2, rem_T):
        Sj, rj = S_arr[j], r_arr[j]
        base = max(min_iv, rv20[j] * 1.05)
        if opt_type == "PUT_SPREAD":
            return max(0.0, bs_put(Sj, K1, rem_T, rj, skew_iv(base, Sj, K1, True, is_bond))
                       - bs_put(Sj, K2, rem_T, rj, skew_iv(base, Sj, K2, True, is_bond)))
        return max(0.0, bs_call(Sj, K1, rem_T, rj, skew_iv(base, Sj, K1, False, is_bond)))

    for i in range(252, n):
        still_open = []
        for tr in active:
            e_i, K1, K2, debit, prev_val, d_held = tr
            d_held += 1
            rem_T = max((dte - d_held) / 252.0, 1e-5)
            mid = price_mid(i, K1, K2, rem_T)
            bid = mid * (1.0 - spread_pct)
            reason = None
            if vix_arr[i] >= 42.0:
                reason = "VIX>=42"
            elif bid >= profit_tgt * debit:
                reason = f"{profit_tgt:.1f}x Target"
            elif (not is_bond) and (not anti_qe[i]):
                reason = "Anti-QE OFF"
            elif d_held >= max_hold:
                reason = "30-DTE Time"
            elif i == n - 1:
                reason = "OPEN (MTM)"

            cur_val = bid if (reason is not None and reason != "OPEN (MTM)") else mid
            pnl[i] += risk_wt * ((cur_val - prev_val) / debit)
            if reason is not None:
                trade_log.append({
                    "Entry": days[e_i].strftime("%Y-%m-%d"),
                    "Exit": days[i].strftime("%Y-%m-%d") if reason != "OPEN (MTM)" else "OPEN",
                    "Days": d_held,
                    "Return%": round((cur_val - debit) / debit * 100.0, 1),
                    "Port Impact%": round(risk_wt * ((cur_val - debit) / debit) * 100.0, 2),
                    "Exit Reason": reason,
                })
            if reason is None:
                still_open.append([e_i, K1, K2, debit, cur_val, d_held])
        active = still_open

        if i < n - 1 and trig_mask[i - 1] and (vix_arr[i - 1] <= vix_cap) and (i - last_open) >= cooldown:
            S0 = S_arr[i]
            K1, K2 = S0 * k1_pct, S0 * k2_pct
            mid0 = price_mid(i, K1, K2, dte / 252.0)
            debit = max(S0 * 0.005, mid0 * (1.0 + spread_pct))
            pnl[i] += risk_wt * ((mid0 - debit) / debit)
            active.append([i, K1, K2, debit, mid0, 0])
            entry_mask[i] = True
            last_open = i

    return pd.Series(pnl, index=days), pd.Series(entry_mask, index=days), trade_log


# ==============================================================================
# 4. CORE ENGINE BUILDER: PROD v2.5 HURDLE + COMBO C CRASH ALPHA OVERLAY
# ==============================================================================
def run_crash_alpha_suite(
    data: dict,
    enable_act1: bool = True,
    enable_state2_short: bool = True,
    include_top100d: bool = False,
    act1_risk_pct: float = 1.5,
    state2_hold: int = 21,
    state2_cap: float = 0.25,
    tax_p: dict = None,
) -> dict:
    days, px, rets = data["days"], data["px"], data["rets"]
    c_all, o_all, h_all, l_all = data["c_all"], data["o_all"], data["h_all"], data["l_all"]
    rf_d, rf_ann = data["rf_d"], data["rf_ann"]
    anti_qe, v42_pct = data["anti_qe"], data["v42_pct"]
    v42_armed = (v42_pct.values >= 50.0)
    n = len(days)
    align = lambda s: s.reindex(days).ffill()

    cal = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(2), freq=NYSE_BDAY)
    rem_cal = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).cumcount(ascending=False) + 1
    rem_today = rem_cal.reindex(days, method="bfill").fillna(99).values
    rem_next = rem_cal.reindex(days + NYSE_BDAY, method="bfill").fillna(99).values

    # --- Build C4-Roth Counterweight ---
    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)
    cr_dd63 = hyg_ief / hyg_ief.rolling(63).max() - 1.0
    cr_h5, cr_h10 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False), (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False)
    cred_weak_20 = (hyg_ief < hyg_ief.rolling(20).mean()).fillna(False).values
    cred_confirm_10 = (hyg_ief < hyg_ief.rolling(10).mean()).fillna(False).values

    def build_latch(bg, tr, inv):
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

    sig_xme = build_latch(
        sma_buf_gate(px["XME"], 200, 0.98),
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px["XME"] > px["XME"].rolling(20).mean())).fillna(False).values,
        ((px["XME"] < px["XME"].rolling(20).mean()).values & (~cr_h5.values)),
    ).astype(float)
    hg_bno = px["HG"] / px["BNO"].replace(0, np.nan)
    sig_copx = build_latch(
        sma_buf_gate(px["HG"], 200, 0.98),
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_h10 & (px["HG"] > px["HG"].rolling(20).mean())).fillna(False).values,
        ((px["HG"] < px["HG"].rolling(20).mean()).values & (~cr_h5.values)),
    ).astype(float) * np.where((hg_bno > hg_bno.rolling(100).mean()).fillna(True).values, 1.0, 0.5)

    bno_st3 = (
        (px["BNO"].pct_change(63) > 0).fillna(False).values.astype(int)
        + sma_buf_gate(px["BNO"], 200, 0.98).astype(int)
        + (px["BNO"].pct_change(252) > 0).fillna(False).values.astype(int)
    ) >= 2
    vix_r32 = ((px["VIX"].rolling(10).max() >= 32.0) & (px["VIX"] < px["VIX"].rolling(5).mean())).fillna(False).values
    sig_gdx, g_on, g_d, b_st = np.zeros(n), False, 0, 0
    for i in range(200, n):
        b_st = b_st + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_r32[i]:
            g_on, g_d = True, 0
        elif g_on:
            g_d += 1
            if b_st >= 5 or g_d >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0

    sig_bno = donchian_long(px["BNO"], 55, 20, (px["BNO"] > px["BNO"].rolling(200).mean()).fillna(False).values).astype(float)
    rv20_b = (rets["BTC1"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(60.0).values
    btc_mspd = (
        donchian_long(px["BTC"], 10, 5, (px["BTC"] > px["BTC"].rolling(50).mean()).fillna(False).values).astype(float)
        + donchian_long(px["BTC"], 20, 10, (px["BTC"] > px["BTC"].rolling(100).mean()).fillna(False).values).astype(float)
        + donchian_long(px["BTC"], 40, 20, (px["BTC"] > px["BTC"].rolling(100).mean()).fillna(False).values).astype(float)
    ) / 3.0
    btc_calm, c_on = np.zeros(n, dtype=bool), False
    for i in range(25, n):
        if not c_on and rv20_b[i] <= 45.0:
            c_on = True
        elif c_on and rv20_b[i] > 55.0:
            c_on = False
        btc_calm[i] = c_on
    btc_live = days >= pd.Timestamp("2015-07-15")
    sig_btc = np.where(btc_live, np.where((btc_mspd >= 0.99) & btc_calm, 2.0, btc_mspd), 0.0)

    fvx_up = (px["FVX"] > px["FVX"].rolling(75).mean()).fillna(False).values
    us_dual = ((px["USDU"].rolling(50).mean() > px["USDU"].rolling(200).mean()) & (px["USDU"] > px["USDU"].rolling(50).mean())).fillna(False).values
    sig_usdu = apply_deadband(np.where(fvx_up & us_dual, 1.0, 0.0) * weekly_vt(rets["USDU"], 6.0, 0.25), band=0.10)
    usdu_on = (sig_usdu > 0.01)

    def eval_sub(sig, r1, r2=None, s1=5.0, s2=8.0):
        w = pd.Series(sig, index=days).shift(1).fillna(0.0).clip(0.0, 2.0)
        r2v = r2.fillna(0.0) if r2 is not None else (2.0 * r1 - rf_d)
        a2, a1 = np.maximum(w - 1.0, 0.0), np.where(w > 1.0, 2.0 - w, w)
        ac = (1.0 - a2 - a1).clip(lower=0.0)
        cost = (pd.Series(a1, index=days).diff().abs().fillna(0.0) * s1 + pd.Series(a2, index=days).diff().abs().fillna(0.0) * s2) / 10000.0
        return (a2 * r2v) + (a1 * r1.fillna(0.0)) + (ac * rf_d) - cost, w

    rs_c4, wh_c4, us_c4 = {}, {}, {}
    for k, sig, rr, sb in [("PDBC", sig_xme, rets["PDBC"], 5.0), ("XME", sig_xme, rets["XME"], 6.0),
                           ("COPX", sig_copx, rets["COPX"], 6.0), ("BNO", sig_bno, rets["BNO"], 6.0),
                           ("GDX", sig_gdx, rets["GDX"], 4.0), ("USDU", sig_usdu, rets["USDU"], 4.0)]:
        rs_c4[k], wh_c4[k] = eval_sub(sig, rr, s1=sb)
        us_c4[k] = rr
    rs_c4["REFL"] = 0.50 * rs_c4["PDBC"] + 0.25 * rs_c4["XME"] + 0.25 * rs_c4["COPX"]
    wh_c4["REFL"] = 0.50 * wh_c4["PDBC"] + 0.25 * wh_c4["XME"] + 0.25 * wh_c4["COPX"]
    us_c4["REFL"] = 0.50 * us_c4["PDBC"] + 0.25 * us_c4["XME"] + 0.25 * us_c4["COPX"]
    rs_c4["BTC"], wh_c4["BTC"] = eval_sub(sig_btc, rets["BTC1"], rets["BTC2"], s1=4.0, s2=8.0)
    us_c4["BTC"] = rets["BTC1"].where(btc_live, np.nan)

    slv4 = ["BNO", "REFL", "USDU", "GDX", "BTC"]
    R_c4, W_c4, U_c4 = pd.DataFrame({k: rs_c4[k] for k in slv4}).fillna(0.0), pd.DataFrame({k: wh_c4[k] for k in slv4}).fillna(0.0), pd.DataFrame({k: us_c4[k] for k in slv4})
    inv_v4 = 1.0 / U_c4.rolling(63).std().shift(1).clip(lower=0.003)
    wb4 = waterfill_cap(inv_v4.div(inv_v4.sum(axis=1), axis=0).fillna(0.0).values, np.array([1.0, 1.0, 0.25, 1.0, 0.20]))
    act4 = (W_c4.abs() > 0.01).astype(float).values
    rw4 = wb4 * act4
    wp4 = waterfill_cap(
        np.where(act4.sum(axis=1, keepdims=True) > 0, rw4 * np.minimum(1.5, 1.0 / np.maximum(rw4.sum(axis=1, keepdims=True), 1e-6)), 0.0),
        np.array([1.0, 1.0, 0.35, 1.0, 0.20]),
    )
    r_c4_roth = pd.Series((wp4 * R_c4.values).sum(axis=1), index=days) + (1.0 - pd.Series(wp4.sum(axis=1), index=days)).clip(lower=0.0) * rf_d

    # --- Sleeves 2 & 3 (GLD & ZROZ + [T3]) ---
    g_c, g_s210, g_r126, g_r252 = px["GLD"].values, px["GLD"].rolling(210).mean().values, px["GLD"].pct_change(126).values, px["GLD"].pct_change(252).values
    g_rv20 = (rets["GLD"].rolling(20).std() * np.sqrt(252) * 100.0).values
    e_g_eod, cur_g, lg_rv = np.zeros(n), 0.0, 15.0
    for i in range(251, n):
        if rem_today[i] == 1:
            vts = float(g_r126[i] > 0) + float(g_c[i] > g_s210[i]) + float(g_r252[i] > 0)
            rvp = g_rv20[i] if (g_rv20[i] > 0 and not np.isnan(g_rv20[i])) else 15.0
            lg_rv = rvp
            cur_g = (1.0 if vts >= 2.0 else 0.0) * float(np.clip(15.0 / rvp, 0.25, 1.00))
        elif cur_g > 0.0 and (not np.isnan(g_rv20[i])) and (g_rv20[i] >= 1.5 * lg_rv):
            cur_g = min(cur_g, float(np.clip(15.0 / g_rv20[i], 0.25, 1.00)))
        e_g_eod[i] = cur_g

    z_c, z_s210, z_s3 = px["ZROZ"].values, px["ZROZ"].rolling(210).mean().values, px["ZROZ"].rolling(3).mean().values
    z_ibs = ((c_all["ZROZ"].reindex(days) - l_all["ZROZ"].reindex(days)) / (h_all["ZROZ"].reindex(days) - l_all["ZROZ"].reindex(days)).replace(0, np.nan)).combine_first(
        (c_all["TLT"].reindex(days) - l_all["TLT"].reindex(days)) / (h_all["TLT"].reindex(days) - l_all["TLT"].reindex(days)).replace(0, np.nan)
    ).values
    z_rsi2, z_rv20 = calc_rsi(px["ZROZ"], 2).values, (rets["ZROZ"].rolling(20).std() * np.sqrt(252) * 100.0).values
    z_anc_eod, cur_z, lz_rv = np.zeros(n), 0.0, 15.0
    for i in range(251, n):
        if rem_today[i] == 1 and not np.isnan(z_s210[i]):
            rvp = z_rv20[i] if (z_rv20[i] > 0 and not np.isnan(z_rv20[i])) else 15.0
            lz_rv = rvp
            cur_z = float(z_c[i] > z_s210[i]) * float(np.clip(15.0 / rvp, 0.25, 1.00))
        elif cur_z > 0.0 and (not np.isnan(z_rv20[i])) and (z_rv20[i] >= 1.5 * lz_rv):
            cur_z = min(cur_z, float(np.clip(15.0 / z_rv20[i], 0.25, 1.00)))
        z_anc_eod[i] = cur_z

    z_st, z_dp, so, db = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), False, False
    for i in range(251, n):
        if not np.isnan(z_ibs[i]) and not np.isnan(z_rv20[i]):
            vok = z_rv20[i] >= 18.0
            if not so and vok and z_ibs[i] >= 0.85 and z_rsi2[i] >= 90:
                so = True
            elif so and z_c[i] < z_s3[i]:
                so = False
            if not db and vok and z_ibs[i] <= 0.15 and z_rsi2[i] <= 10:
                db = True
            elif db and z_ibs[i] > 0.75:
                db = False
        z_st[i], z_dp[i] = so, db
    e_z_eod = np.where(z_st, 0.0, np.where(z_dp, 1.0, np.where(rem_next <= 5, 1.0, z_anc_eod)))

    # --- Sleeve 1: Prod v2.5 + Causal State -2 Top_200D (Optional Top_100D) ---
    spx_c = align(c_all["^GSPC"])
    spx_h = align(h_all["^GSPC"]).fillna(spx_c)
    spx_o = align(o_all["^GSPC"]).fillna(spx_c)
    spx_50, spx_100, spx_200, spx_5 = spx_c.rolling(50).mean(), spx_c.rolling(100).mean(), spx_c.rolling(200).mean(), spx_c.rolling(5).mean()
    bear_spx = (spx_c < spx_200).fillna(False).values
    red_spx = ((spx_c < spx_o) | (spx_c < spx_c.shift(1))).fillna(False).values
    vix_up = (px["VIX"] > px["VIX"].shift(1)).fillna(False).values
    vix_dn = (px["VIX"] < px["VIX"].shift(1)).fillna(False).values

    sig_top_200d = bear_spx & (spx_200 < spx_200.shift(1)).fillna(False).values & (spx_h >= spx_200 * 0.985).fillna(False).values & red_spx
    sig_top_100d = bear_spx & (spx_100 < spx_100.shift(5)).fillna(False).values & (spx_h >= spx_100 * 0.985).fillna(False).values & red_spx & (spx_c < spx_100).fillna(False).values
    sig_top_50vix = bear_spx & (spx_h >= spx_50 * 0.995).fillna(False).values & red_spx & (spx_c < spx_50).fillna(False).values & vix_up
    kiss50 = pd.Series((spx_h >= spx_50 * 0.98) & (spx_50 < spx_50.shift(10)), index=days).rolling(3).max().fillna(0).astype(bool).values
    sig_top_50rej = bear_spx & kiss50 & (spx_c < spx_5).fillna(False).values

    q_c = px["QQQ"].values
    q_sma3, q_sma50, q_sma200 = px["QQQ"].rolling(3).mean().values, px["QQQ"].rolling(50).mean().values, px["QQQ"].rolling(200).mean().values
    q_rsi2 = calc_rsi(px["QQQ"], 2)
    q_ibs = ((c_all["QQQ"].reindex(days) - l_all["QQQ"].reindex(days)) / (h_all["QQQ"].reindex(days) - l_all["QQQ"].reindex(days)).replace(0, np.nan)).fillna(0.5)
    q_v20, q_v10 = (rets["QQQ"].rolling(20).std() * np.sqrt(252)).values, (rets["QQQ"].rolling(10).std() * np.sqrt(252)).values
    q_spy5 = (px["QQQ"] / px["SPY"]).pct_change(5).fillna(0.0).values
    is_opex = pd.Series((days.weekday == 4) & (days.day >= 15) & (days.day <= 21), index=days)
    post_opex = pd.Series(False, index=days)
    for k in range(1, 6):
        post_opex |= is_opex.shift(k, fill_value=False)

    sig_q_sh = (((q_spy5 > 0.020) & (q_rsi2.values >= 90) & (q_ibs.values >= 0.70)) | (post_opex.values & (q_rsi2.values >= 90) & (q_ibs.values >= 0.80)))
    spy_rv20 = (rets["SPY"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(15.0)
    vrp = px["VIX"] - spy_rv20
    vix_rat = px["VIX"] / px["VIX3M"].replace(0, np.nan)
    vix_wk = (px["VIX"] / px["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    arm_5d = ((vix_rat >= 1.05) & (vrp >= 10.0)).fillna(False).rolling(5).max().fillna(0).astype(bool)
    sig_bot_vix = ((arm_5d & (vix_dn | (vix_wk <= -5.0).fillna(False))) | ((vix_rat >= 1.10) & (vrp >= 8.0) & (vix_wk <= -8.0)).fillna(False)).values

    q_bull = sma_buf_gate(px["QQQ"], 200, 0.98)
    br63 = (px["IWM"] / px["SPY"]).pct_change(63).fillna(0.0).values
    v22_cash = np.where(np.isnan(q_sma50), False, q_c < q_sma50) & (br63 < -0.05)
    q_hvol = np.nan_to_num(q_v20 > 0.25, nan=False) | np.nan_to_num(q_v10 > 0.25, nan=False)
    t2_act = (z_anc_eod <= 0.01) & usdu_on & cred_weak_20
    str_lat = stretch_latch(np.where(np.isnan(q_sma200) | (q_sma200 <= 0), np.nan, q_c / q_sma200), 1.20, 1.16)

    q_st1_eod, in_sh, hd = np.zeros(n, dtype=bool), False, 0
    for i in range(200, n):
        if not in_sh and sig_q_sh[i]:
            in_sh, hd = True, 0
        elif in_sh:
            hd += 1
            if q_c[i] < q_sma3[i] or hd >= 10:
                in_sh, hd = False, 0
        q_st1_eod[i] = in_sh

    q_bot_eod, rem_b = np.zeros(n, dtype=bool), 0
    for i in range(200, n):
        if rem_b > 0:
            rem_b -= 1
            if q_bull[i]:
                rem_b = 0
        if rem_b == 0 and (~q_bull[i]) and sig_bot_vix[i]:
            rem_b = 21
        q_bot_eod[i] = rem_b > 0

    def _build_v25_excess(bear_trig_arr=None):
        bear_eod, bear_rem = np.zeros(n, dtype=bool), np.zeros(n, dtype=int)
        if bear_trig_arr is not None:
            rs = 0
            for i in range(200, n):
                if q_bull[i] or sig_bot_vix[i]:
                    rs = 0
                elif bear_trig_arr[i]:
                    rs = state2_hold
                elif rs > 0:
                    rs -= 1
                bear_eod[i] = rs > 0
                bear_rem[i] = rs

        q_base = np.where(q_st1_eod, -1, np.where(q_bull, np.where(v22_cash, 0, np.where(q_hvol, 1, 2)), np.where(bear_eod, -2, np.where(q_bot_eod, 3, 0))))
        q_eod = np.where((q_base == 2) & t2_act, 1, q_base)
        str_f = (q_eod == 2) & str_lat

        W_eod = np.zeros((n, 4))
        for i in range(251, n):
            rc = np.array([0.75, 0.35, 0.30, 0.50])
            eq_f = 1.0 if q_eod[i] != 0 else 0.0
            if q_eod[i] == -1:
                rc[0] = 0.50
            elif q_eod[i] == -2:
                rc[0] = state2_cap
            elif q_eod[i] == 2:
                rc[0] = 0.40 if str_f[i] else 0.65
            W_eod[i] = recycle_weights_row(np.array([0.55 * eq_f, 0.15 * e_g_eod[i], 0.15 * e_z_eod[i], 0.15]), rc)

        W_h = np.roll(W_eod, 1, axis=0); W_h[:252] = 0.0
        q_h = np.roll(q_eod, 1); q_h[:252] = 0
        ex_q = np.where(
            q_h == 2, 2.0 * (rets["QQQ"].values - rf_d.values),
            np.where((q_h == 1) | (q_h == 3), rets["QQQ"].values - rf_d.values,
                     np.where(q_h == -1, -2.0 * (rets["QQQ"].values - rf_d.values),
                              np.where(q_h == -2, -1.0 * (rets["QQQ"].values - rf_d.values), 0.0))),
        )
        dW = np.abs(np.diff(W_h, axis=0, prepend=W_h[0:1])).sum(axis=1)
        q_sw = ((np.diff(q_h, prepend=q_h[0]) != 0) & (q_h != 0)).astype(float)
        fut_cost = (dW * 3.0 + q_sw * W_h[:, 0] * 4.0) / 10000.0 + (0.0025 / 252.0)
        ex_s = pd.Series(
            W_h[:, 0] * ex_q + W_h[:, 1] * (rets["GLD"].values - rf_d.values)
            + W_h[:, 2] * (rets["ZROZ"].values - rf_d.values) + W_h[:, 3] * (r_c4_roth.values - rf_d.values) - fut_cost,
            index=days,
        )
        return ex_s, pd.Series(bear_eod, index=days), int(bear_rem[-1]), float(W_eod[-1, 0])

    # Build Base Hurdle + State -2 Short Variant
    st2_trig = ((sig_top_200d | sig_top_100d) if include_top100d else sig_top_200d) & cred_confirm_10 & anti_qe
    ex_v25_hurdle, _, _, _ = _build_v25_excess(None)
    ex_v25_st2, st2_active_s, st2_rem_live, st2_live_wt = _build_v25_excess(st2_trig)

    # Build Lean Act I Section 1256 Convexity (XND 95/75 PutSpd + MRUT 95/75 PutSpd + /ZN 105% Call)
    rw = act1_risk_pct / 100.0
    act1_trig = v42_armed & anti_qe & (~q_bull | v22_cash) & ((q_rsi2.values >= 75.0) | sig_top_50vix | sig_top_200d | sig_top_50rej)

    pnl_xnd, ent_xnd, log_xnd = sim_mtm_debit_option(days, px["QQQ"], px["VIX"], rf_ann, anti_qe, act1_trig, rw, "PUT_SPREAD", 0.95, 0.75, 126, 105, 42, 28.0, 2.5, 0.05, False, 0.16)
    pnl_rut, ent_rut, log_rut = sim_mtm_debit_option(days, px["IWM"], px["VIX"], rf_ann, anti_qe, act1_trig, rw, "PUT_SPREAD", 0.95, 0.75, 126, 105, 42, 28.0, 2.5, 0.05, False, 0.18)
    pnl_zn,  ent_zn,  log_zn  = sim_mtm_debit_option(days, px["TLT"], px["VIX"], rf_ann, anti_qe, act1_trig, rw, "CALL",       1.05, 1.00, 126, 105, 42, 28.0, 3.0, 0.05, True,  0.09)
    ovl_act1 = pnl_xnd + pnl_rut + pnl_zn

    # Assemble Active Strategy Excess Return
    ex_active = (ex_v25_st2 if enable_state2_short else ex_v25_hurdle) + (ovl_act1 if enable_act1 else 0.0)

    eval_s = "2000-03-10"
    rf_ev = rf_d.loc[eval_s:]
    series_map = {
        "0. HURDLE: Prod v2.5 (Baseline)":             apply_tax_sec1256(ex_v25_hurdle.loc[eval_s:], rf_ev, tax_p),
        "1. ACTIVE: Crash Alpha Combo":                apply_tax_sec1256(ex_active.loc[eval_s:], rf_ev, tax_p),
        "2. Module A Only: Prod v2.5 + Lean Act I":    apply_tax_sec1256((ex_v25_hurdle + ovl_act1).loc[eval_s:], rf_ev, tax_p),
        "3. Module B Only: Prod v2.5 + State -2 Short":apply_tax_sec1256(ex_v25_st2.loc[eval_s:], rf_ev, tax_p),
        "4. SPY Buy & Hold":                           apply_tax_spy_bh(rets["SPY"].loc[eval_s:], tax_p),
    }

    # Live diagnostics & trade logs
    live = {
        "as_of": days[-1].strftime("%Y-%m-%d"),
        "next_session": (days[-1] + NYSE_BDAY).strftime("%Y-%m-%d"),
        "fred_ok": data["fred_ok"],
        "liq_4w": float(data["liq_4w"].iloc[-1]) if not pd.isna(data["liq_4w"].iloc[-1]) else np.nan,
        "anti_qe": bool(anti_qe[-1]),
        "v42_pct": float(v42_pct.iloc[-1]),
        "v42_armed": bool(v42_armed[-1]),
        "vix": float(px["VIX"].iloc[-1]),
        "vix_ok_entry": bool(px["VIX"].iloc[-1] <= 28.0),
        "vix_hard_exit": bool(px["VIX"].iloc[-1] >= 42.0),
        "q_bull": bool(q_bull[-1]),
        "v22_cash": bool(v22_cash[-1]),
        "q_rsi2": float(q_rsi2.iloc[-1]),
        "cred_confirm_10": bool(cred_confirm_10[-1]),
        "hyg_ief_vs10": float((hyg_ief.iloc[-1] / hyg_ief.rolling(10).mean().iloc[-1] - 1.0) * 100.0),
        "top_200d_now": bool(sig_top_200d[-1]),
        "top_100d_now": bool(sig_top_100d[-1]),
        "bot_vix_now": bool(sig_bot_vix[-1]),
        "act1_fire_now": bool(act1_trig[-1] and px["VIX"].iloc[-1] <= 28.0),
        "st2_fire_now": bool(st2_trig[-1]),
        "st2_active_now": bool(st2_active_s.iloc[-1]),
        "st2_rem_days": st2_rem_live,
        "st2_live_wt": st2_live_wt,
    }

    # Combine recent option trades for audit table
    all_opt_logs = []
    for leg_nm, lg in [("XND 95/75 Put Spread", log_xnd), ("MRUT 95/75 Put Spread", log_rut), ("/ZN (TLT) 105% Call", log_zn)]:
        for row in lg:
            r_copy = dict(row)
            r_copy["Leg"] = leg_nm
            all_opt_logs.append(r_copy)
    opt_log_df = pd.DataFrame(all_opt_logs).sort_values("Entry", ascending=False) if all_opt_logs else pd.DataFrame()

    return {
        "series": series_map,
        "rf_ev": rf_ev,
        "live": live,
        "opt_log": opt_log_df,
        "chart_df": pd.DataFrame({
            "QQQ": px["QQQ"],
            "QQQ_200D": px["QQQ"].rolling(200).mean(),
            "V42_Pct": v42_pct,
            "Act1_Entry": ent_xnd,
            "St2_Fire": pd.Series(st2_trig, index=days),
            "St2_Active": st2_active_s,
        }, index=days),
    }


def _calc_scorecard(ret_s: pd.Series, hurdle_s: pd.Series, rf_s: pd.Series) -> dict:
    def _m(rs):
        eq = (1.0 + rs).cumprod()
        yrs = max(len(rs) / 252.0, 0.1)
        cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
        vol = rs.std(ddof=1) * np.sqrt(252) * 100.0
        ex = rs - rf_s.reindex(rs.index).fillna(0.0)
        sh = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0.0
        dd = (eq / eq.cummax() - 1.0).min() * 100.0
        return cagr, vol, sh, dd

    c_full, v_full, sh_full, dd_full = _m(ret_s)
    c_base, _, _, _ = _m(hurdle_s)
    c_08, _, _, _ = _m(ret_s.loc["2008-01-01":]) if ret_s.index[-1] >= pd.Timestamp("2008-01-01") else (c_full, 0, 0, 0)
    b_08, _, _, _ = _m(hurdle_s.loc["2008-01-01":]) if hurdle_s.index[-1] >= pd.Timestamp("2008-01-01") else (c_base, 0, 0, 0)

    mask_nc = pd.Series(True, index=ret_s.index)
    for _, s_dt, e_dt in CRASH_WINDOWS:
        mask_nc &= ~((ret_s.index >= s_dt) & (ret_s.index <= e_dt))
    nc_s = ret_s[mask_nc]
    nc_cagr = (((1.0 + nc_s).prod() ** (252.0 / max(len(nc_s), 1))) - 1.0) * 100.0

    row = {
        "CAGR%": round(c_full, 2),
        "Δ vs v2.5": f"{c_full - c_base:+.2f}%",
        "Sharpe": round(sh_full, 2),
        "MaxDD%": round(dd_full, 1),
        "Calmar": round(c_full / abs(dd_full), 2) if dd_full < 0 else np.inf,
        "08+ Δ/yr": f"{c_08 - b_08:+.2f}%",
        "NonCrash%": round(nc_cagr, 2),
    }
    for wlbl, sdt, edt in CRASH_WINDOWS:
        sub = ret_s.loc[sdt:edt]
        bsub = hurdle_s.loc[sdt:edt]
        if len(sub) > 5:
            wr = ((1.0 + sub).prod() - 1.0) * 100.0
            br = ((1.0 + bsub).prod() - 1.0) * 100.0
            row[wlbl] = f"{wr:+.1f}% ({wr - br:+.1f}%)" if ret_s is not hurdle_s else f"{wr:+.1f}%"
    return row


def _build_line_chart(df_wide: pd.DataFrame, y_title: str, use_log: bool = False, height: int = 370):
    dcol = df_wide.index.name or "index"
    df_long = df_wide.reset_index().melt(id_vars=dcol, var_name="Series", value_name="Value")
    if use_log:
        df_long = df_long[df_long["Value"] > 0]
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    return (
        alt.Chart(df_long)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X(f"{dcol}:T", title=None),
            y=alt.Y("Value:Q", scale=y_scale, title=y_title),
            color=alt.Color("Series:N", legend=alt.Legend(orient="top", title=None, columns=3)),
            tooltip=[
                alt.Tooltip(f"{dcol}:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Value:Q", format=",.2f"),
            ],
        )
        .properties(height=height)
        .interactive()
    )


# ==============================================================================
# 5. MAIN STREAMLIT TAB RENDERER
# ==============================================================================
def render_fullstack_tab():
    # --- TOP-LEVEL TAX & MODULE CONTROLS ---
    tc1, tc2, tc3 = st.columns([1.25, 1.35, 1.15])
    tax_mode = tc1.radio(
        "Account Tax Mode (Active Everywhere)",
        ["Taxable (California — Sec 1256)", "Tax-Advantaged (Roth / 0% Tax)"],
        index=0,
        horizontal=True,
        key="ca_crash_tax_mode",
    )
    is_taxable_ca = tax_mode.startswith("Taxable")

    enable_act1 = tc2.toggle(
        "Module A: Lean Act I Convexity (XND/MRUT 95/75 + /ZN Call)",
        value=True,
        key="ca_mod_act1",
    )
    enable_st2 = tc3.toggle(
        "Module B: State -2 Bear Short (Top_200D + HYG<10D)",
        value=True,
        key="ca_mod_st2",
    )

    tax_p = None
    if is_taxable_ca:
        tx1, tx2 = st.columns([1.5, 1.0])
        ca_brk_lbl = tx1.selectbox("California Tax Bracket (2026/2027)", list(CA_TAX_BRACKETS.keys()), index=0, key="ca_crash_brk")
        tax_p = CA_TAX_BRACKETS[ca_brk_lbl]
        acct_size = tx2.number_input("Account Size ($)", min_value=10000, value=300000, step=10000, key="ca_crash_acct")
    else:
        acct_size = st.number_input("Account Size ($)", min_value=10000, value=100000, step=10000, key="ca_crash_acct_roth")

    with st.expander("Crash Overlay Tuning (Default = Validated COMBO C)", expanded=False):
        s1, s2, s3, s4 = st.columns(4)
        act1_risk_pct = s1.slider("Act I Risk Budget / Leg (%)", 0.5, 2.5, 1.5, 0.25, key="ca_act1_r")
        state2_hold = s2.select_slider("State -2 Short Max Hold (Days)", options=[10, 21, 30, 42], value=21, key="ca_st2_h")
        state2_cap = s3.select_slider("State -2 Short Cap (% NAV)", options=[0.25, 0.50], value=0.25, key="ca_st2_c")
        include_top100d = s4.toggle("Add Top_100D (Extra 2022 Alpha / +0.6% Carry)", value=False, key="ca_top100")

    data = load_crash_alpha_data()
    suite = run_crash_alpha_suite(
        data,
        enable_act1=enable_act1,
        enable_state2_short=enable_st2,
        include_top100d=include_top100d,
        act1_risk_pct=act1_risk_pct,
        state2_hold=state2_hold,
        state2_cap=state2_cap,
        tax_p=tax_p,
    )
    ls = suite["live"]
    live_px = data["live_px"]

    # Sync live v4.2 score & armed flag into session_state for the main Prod v2.5 tab!
    st.session_state["v42_score"] = f"{ls['v42_pct']:.1f}%"
    st.session_state["v42_armed_live"] = ls["v42_armed"]

    combo_name = (
        "COMBO A (Act I + Top_200D|100D)" if (enable_act1 and enable_st2 and include_top100d)
        else ("COMBO C (Act I + Top_200D)" if (enable_act1 and enable_st2)
              else ("Module A Only (Lean Act I)" if enable_act1
                    else ("Module B Only (State -2 Short)" if enable_st2 else "Prod v2.5 Hurdle Only")))
    )
    st.header(f"Portable Crash Alpha Engine — {combo_name}")
    st.caption(
        f"Benchmark Hurdle: **Prod v2.5 {'Taxable (CA Sec 1256)' if is_taxable_ca else 'Roth (0%)'}** • "
        f"True Daily MTM + Empirical Put Skew • Runs off existing 80% Direct T-Bill Collateral (`${acct_size:,.0f}` Account)"
    )

    if not ls["fred_ok"]:
        st.caption("FRED timed out; Yahoo-native credit/rate/liquidity fallback is active.")

    # --- LIVE KILL-SWITCH & ARMING BANNER ---
    k1, k2, k3, k4, k5 = st.columns(5)
    liq_txt = f"{ls['liq_4w']:+.1f}B" if not np.isnan(ls["liq_4w"]) else "Yahoo Proxy"
    k1.metric("v4.2 Structural Gate", "ARMED (≥50%)" if ls["v42_armed"] else "STANDBY", f"Score: {ls['v42_pct']:.1f}%")
    k2.metric("Anti-QE (<+$75B)", "PASS" if ls["anti_qe"] else "BLOCKED (QE)", f"4W Liq: {liq_txt}")
    k3.metric("VIX Skew Gate (≤28)", f"{ls['vix']:.2f}", "ENTRY OK" if ls["vix_ok_entry"] else ("EXIT ALL ≥42" if ls["vix_hard_exit"] else "VIX > 28 WAIT"))
    k4.metric("Credit Confirm (HYG<10D)", "CONFIRMED" if ls["cred_confirm_10"] else "CLEAR", f"HYG/IEF vs 10D: {ls['hyg_ief_vs10']:+.2f}%")
    k5.metric("Prod v2.5 Equity State", "BULL (>200D)" if (ls["q_bull"] and not ls["v22_cash"]) else "DEFENSIVE", f"QQQ RSI(2): {ls['q_rsi2']:.1f}")

    tab_desk, tab_bt, tab_vis, tab_ref = st.tabs([
        "1. Live Crash Alpha Desk (Sec 1256)",
        "2. Hurdle Backtest vs. Prod v2.5",
        "3. Signal & v4.2 Audit Charts",
        "4. Architecture, Skew & Graveyard",
    ])

    # ==========================================================================
    # TAB 1: LIVE CRASH ALPHA EXECUTION DESK (SECTION 1256 + STATE -2 SHORT)
    # ==========================================================================
    with tab_desk:
        st.subheader(f"Next-Session Execution Ticket ({ls['next_session']}) — Based on Close {ls['as_of']}")

        # Reference prices for live Section 1256 strikes
        ndx_px = live_px.get("^NDX", live_px.get("QQQ", 500.0) * 41.0)
        xnd_px = ndx_px / 100.0
        rut_px = live_px.get("^RUT", live_px.get("IWM", 220.0) * 10.0)
        mrut_px = rut_px / 10.0
        zn_px = live_px.get("ZN=F", live_px.get("TLT", 90.0))
        tlt_px = live_px.get("TLT", 90.0)
        mnq_px = live_px.get("NQ=F", ndx_px)
        psq_px = live_px.get("PSQ", 30.0)

        leg_budget = acct_size * (act1_risk_pct / 100.0)
        if enable_act1 and ls["act1_fire_now"]:
            st.error(
                f"**[FIRE] MODULE A — ACT I SECTION 1256 CONVEXITY ACTIVE:** Deploy **`${leg_budget:,.0f}`** (`{act1_risk_pct:.2f}%`) "
                f"per leg (`${leg_budget * 3:,.0f}` total = `{act1_risk_pct * 3:.2f}%` defined max risk) into 180-DTE spreads below."
            )
        elif enable_act1:
            st.info(
                f"**Module A (Act I Convexity): STANDBY** | "
                f"v4.2 ≥50% {chk(ls['v42_armed'])} | Anti-QE {chk(ls['anti_qe'])} | "
                f"QQQ Defensive {chk((not ls['q_bull']) or ls['v22_cash'])} | "
                f"Bounce/Reject {chk(ls['q_rsi2'] >= 75.0 or ls['top_200d_now'])} | VIX ≤28 {chk(ls['vix_ok_entry'])}"
            )

        if enable_st2 and (ls["st2_active_now"] or ls["st2_fire_now"]):
            st.warning(
                f"**[ACTIVE] MODULE B — STATE -2 BEAR SHORT (`Top_200D{'|100D' if include_top100d else ''}` + `HYG<10D`):** "
                f"Hold **`-{state2_cap*100:.0f}%` NAV** (`${acct_size * state2_cap:,.0f}` short notional) for `{ls['st2_rem_days']}/{state2_hold}` trading days remaining. "
                f"Cover immediately if `Bot_VIX_T1` fires ({chk(ls['bot_vix_now'])}) or `QQQ > 200D` ({chk(ls['q_bull'])})."
            )
        elif enable_st2:
            st.info(
                f"**Module B (State -2 Bear Short): FLAT** | "
                f"Top_200D {chk(ls['top_200d_now'])}"
                f"{' | Top_100D ' + chk(ls['top_100d_now']) if include_top100d else ''} | "
                f"HYG < 10D {chk(ls['cred_confirm_10'])} | Anti-QE {chk(ls['anti_qe'])}"
            )

        # Concrete Section 1256 Order Table
        mnq_lots = int(np.round(-(acct_size * state2_cap) / max(mnq_px * 2.0, 1.0)))
        psq_sh = (acct_size * state2_cap) / max(psq_px, 1.0)
        desk_rows = []
        if enable_act1:
            desk_rows.extend([
                {
                    "Module": "Act I — Tech Crash",
                    "Vehicle (Sec 1256)": "XND (Micro NDX) 180-DTE",
                    "Structure": "Buy 95% / Sell 75% Put Spread",
                    "Ref Strikes": f"Buy {xnd_px*0.95:.1f}P / Sell {xnd_px*0.75:.1f}P",
                    "Max Risk $": f"${leg_budget:,.0f} ({act1_risk_pct:.2f}%)",
                    "Status": "🔥 FIRE" if ls["act1_fire_now"] else "STANDBY",
                    "Hard Exit Rules": "2.5x Debit | VIX ≥ 42 | Anti-QE OFF | 30 DTE",
                },
                {
                    "Module": "Act I — Credit / Small-Cap",
                    "Vehicle (Sec 1256)": "MRUT (Micro RUT) 180-DTE",
                    "Structure": "Buy 95% / Sell 75% Put Spread",
                    "Ref Strikes": f"Buy {mrut_px*0.95:.1f}P / Sell {mrut_px*0.75:.1f}P",
                    "Max Risk $": f"${leg_budget:,.0f} ({act1_risk_pct:.2f}%)",
                    "Status": "🔥 FIRE" if ls["act1_fire_now"] else "STANDBY",
                    "Hard Exit Rules": "2.5x Debit | VIX ≥ 42 | Anti-QE OFF | 30 DTE",
                },
                {
                    "Module": "Act I — Flight-to-Safety",
                    "Vehicle (Sec 1256)": "/ZN Future Call (or TLT Call)",
                    "Structure": "Buy 105% Outright 180-DTE Call",
                    "Ref Strikes": f"/ZN ~{zn_px*1.05:.2f}C (TLT ~${tlt_px*1.05:.1f}C)",
                    "Max Risk $": f"${leg_budget:,.0f} ({act1_risk_pct:.2f}%)",
                    "Status": "🔥 FIRE" if ls["act1_fire_now"] else "STANDBY",
                    "Hard Exit Rules": "3.0x Debit | VIX ≥ 42 | 30 DTE",
                },
            ])
        if enable_st2:
            desk_rows.append({
                "Module": "State -2 — Bear Breakdown",
                "Vehicle (Sec 1256)": "/MNQ Short" if is_taxable_ca else "PSQ (-1x ETF)",
                "Structure": f"-{state2_cap*100:.0f}% NAV ({state2_hold}d Max Hold)",
                "Ref Strikes": f"{mnq_lots} /MNQ lots @ {mnq_px:,.0f}" if is_taxable_ca else f"{psq_sh:.1f} sh PSQ @ ${psq_px:.2f}",
                "Max Risk $": f"${acct_size * state2_cap:,.0f} notional",
                "Status": f"🔴 ACTIVE ({ls['st2_rem_days']}d rem)" if ls["st2_active_now"] else ("🔥 FIRE" if ls["st2_fire_now"] else "FLAT"),
                "Hard Exit Rules": f"Bot_VIX_T1 | QQQ > 200D | {state2_hold}d Max",
            })

        if desk_rows:
            st.dataframe(pd.DataFrame(desk_rows), use_container_width=True, hide_index=True)

        # California Section 1256 Tax-Escrow & Collateral Strip
        st.divider()
        e1, e2 = st.columns([1.3, 1.0])
        with e1:
            st.markdown("#### California Section 1256 Tax-Escrow Calculator (Monetized Crash Gains)")
            closed_gain = st.number_input("Realized Crash Overlay Gain ($)", min_value=0, value=0, step=2500, key="ca_escrow_gain")
            eff_rate = (0.60 * (tax_p["fed_lt"] + tax_p["niit"]) + 0.40 * (tax_p["fed_st"] + tax_p["niit"]) + tax_p["ca_ord"]) if is_taxable_ca else 0.0
            escrow_dlr = closed_gain * eff_rate
            c_es1, c_es2, c_es3 = st.columns(3)
            c_es1.metric("Blended Sec 1256 Rate", f"{eff_rate*100:.1f}%", "60/40 Fed + CA" if is_taxable_ca else "Roth 0%")
            c_es2.metric("Reserve in T-Bills (Tax)", f"${escrow_dlr:,.0f}")
            c_es3.metric("Recycle Into Prod v2.5", f"${closed_gain - escrow_dlr:,.0f}", "No Act III Relay Risk")
        with e2:
            st.markdown("#### Recent Act I Option Trade Log (Daily MTM)")
            if not suite["opt_log"].empty:
                st.dataframe(suite["opt_log"].head(12), use_container_width=True, hide_index=True)
            else:
                st.caption("No Act I option trades triggered in window.")

    # ==========================================================================
    # TAB 2: HURDLE BACKTEST — JUDGED DIRECTLY AGAINST PROD v2.5 TAXABLE
    # ==========================================================================
    with tab_bt:
        bc1, bc2 = st.columns([3, 1])
        era_bt = bc1.radio(
            "Evaluation Window",
            ["2000-03-10 (Full 26Y: Dot-Com + GFC + COVID + 2022)", "2008-01-01 (Post-Dot-Com 19Y)", "2010-11-01 (Real ETF Era 16Y)", "2020-01-01 (Modern)"],
            index=0,
            horizontal=True,
            key="ca_bt_era",
        )
        use_log_bt = bc2.checkbox("Log Equity Scale", value=True, key="ca_bt_log")
        sdt = era_bt.split(" ")[0]

        hurdle_s = suite["series"]["0. HURDLE: Prod v2.5 (Baseline)"].loc[sdt:]
        active_s = suite["series"]["1. ACTIVE: Crash Alpha Combo"].loc[sdt:]
        rf_sub = suite["rf_ev"].loc[sdt:]

        # Headline Excess KPIs
        m_act = _calc_scorecard(active_s, hurdle_s, rf_sub)
        m_hur = _calc_scorecard(hurdle_s, hurdle_s, rf_sub)
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Active CAGR", f"{m_act['CAGR%']:.2f}%", f"{m_act['Δ vs v2.5']} vs Prod v2.5")
        h2.metric("Active Sharpe", f"{m_act['Sharpe']:.2f}", f"Hurdle: {m_hur['Sharpe']:.2f}")
        h3.metric("Active MaxDD", f"{m_act['MaxDD%']:.1f}%", f"Hurdle: {m_hur['MaxDD%']:.1f}%")
        h4.metric("08–Present Alpha", m_act["08+ Δ/yr"], "Post-Dot-Com Check")
        h5.metric("Non-Crash Carry", f"{m_act['NonCrash%']:.2f}%", f"{m_act['NonCrash%'] - m_hur['NonCrash%']:+.2f}% vs v2.5")

        st.markdown("#### Master Scorecard & Crash-Window Excess Alpha (`Return (Excess vs. Prod v2.5)`)")
        sc_rows = {k: _calc_scorecard(v.loc[sdt:], hurdle_s, rf_sub) for k, v in suite["series"].items()}
        st.dataframe(pd.DataFrame(sc_rows).T, use_container_width=True)

        # Cumulative Relative Alpha Curve (Strategy / Prod v2.5 Hurdle - 1)
        eq_hurdle = (1.0 + hurdle_s).cumprod()
        rel_df = pd.DataFrame({
            "Active Combo vs. Prod v2.5 (%)": ((1.0 + active_s).cumprod() / eq_hurdle - 1.0) * 100.0,
            "Module A (Act I) vs. Prod v2.5 (%)": ((1.0 + suite["series"]["2. Module A Only: Prod v2.5 + Lean Act I"].loc[sdt:]).cumprod() / eq_hurdle - 1.0) * 100.0,
            "Module B (State -2) vs. Prod v2.5 (%)": ((1.0 + suite["series"]["3. Module B Only: Prod v2.5 + State -2 Short"].loc[sdt:]).cumprod() / eq_hurdle - 1.0) * 100.0,
        })
        rel_df.index.name = "Date"
        st.markdown("#### Cumulative Excess Alpha Over `Prod v2.5` Hurdle (%) — Rising Line = Beating the Bar")
        st.altair_chart(_build_line_chart(rel_df, "Cumulative Outperformance (%)", use_log=False, height=320), use_container_width=True)

        # Growth of $100,000 & Underwater Drawdown
        eq_wide = pd.DataFrame({k: (1.0 + v.loc[sdt:]).cumprod() * 100000.0 for k, v in suite["series"].items()})
        eq_wide.index.name = "Date"
        st.markdown(f"#### Growth of $100,000 ({sdt} to {ls['as_of']})")
        st.altair_chart(_build_line_chart(eq_wide, "Portfolio Value ($)", use_log=use_log_bt, height=380), use_container_width=True)

        dd_wide = pd.DataFrame({k: (eq_wide[k] / eq_wide[k].cummax() - 1.0) * 100.0 for k in eq_wide.columns})
        dd_wide.index.name = "Date"
        st.markdown("#### Underwater Drawdown Comparison (%)")
        st.altair_chart(_build_line_chart(dd_wide, "Drawdown (%)", use_log=False, height=280), use_container_width=True)

    # ==========================================================================
    # TAB 3: SIGNAL & v4.2 STRUCTURAL AUDIT CHARTS
    # ==========================================================================
    with tab_vis:
        vc1, vc2 = st.columns([3, 1])
        z_win = vc1.radio("Chart Window", ["Last 3 Years", "2020–Present", "2007–Present", "2000–Present"], index=1, horizontal=True, key="ca_vis_z")
        z_log = vc2.checkbox("Log Price Scale", value=True, key="ca_vis_log")

        cdf = suite["chart_df"]
        if z_win == "Last 3 Years":
            cdf = cdf.iloc[-756:]
        elif z_win == "2020–Present":
            cdf = cdf.loc["2020-01-01":]
        elif z_win == "2007–Present":
            cdf = cdf.loc["2007-01-01":]
        else:
            cdf = cdf.loc["2000-03-10":]

        st.markdown("#### QQQ Price, 200D SMA & Historical Crash Alpha Triggers (`Act I` Put Spreads & `State -2` Bear Shorts)")
        px_df = pd.DataFrame({"Date": cdf.index, "QQQ": cdf["QQQ"].values, "SMA200": cdf["QQQ_200D"].values})
        ev_rows = []
        for dt in cdf.index[cdf["Act1_Entry"]]:
            ev_rows.append({"Date": dt, "Price": float(cdf.loc[dt, "QQQ"]), "Signal": "Act I Put Spreads + /ZN Call"})
        st2_starts = cdf["St2_Fire"] & (~cdf["St2_Fire"].shift(1).fillna(False))
        for dt in cdf.index[st2_starts]:
            ev_rows.append({"Date": dt, "Price": float(cdf.loc[dt, "QQQ"]), "Signal": "State -2 Short (Top_200D + HYG<10D)"})
        ev_df = pd.DataFrame(ev_rows) if ev_rows else pd.DataFrame(columns=["Date", "Price", "Signal"])

        y_sc = alt.Scale(type="log", zero=False) if z_log else alt.Scale(zero=False)
        base = alt.Chart(px_df).encode(x=alt.X("Date:T", title=None))
        p_ln = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(y=alt.Y("QQQ:Q", scale=y_sc, title="QQQ ($)"))
        s_ln = base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2).encode(y=alt.Y("SMA200:Q", scale=y_sc))
        layers = [p_ln, s_ln]
        if not ev_df.empty:
            layers.append(
                alt.Chart(ev_df).mark_point(filled=True, size=105, stroke="#0F172A", strokeWidth=0.7).encode(
                    x="Date:T", y=alt.Y("Price:Q", scale=y_sc),
                    color=alt.Color("Signal:N", scale=alt.Scale(
                        domain=["Act I Put Spreads + /ZN Call", "State -2 Short (Top_200D + HYG<10D)"],
                        range=["#EF4444", "#F59E0B"],
                    ), legend=alt.Legend(orient="top", title=None)),
                    shape=alt.Shape("Signal:N", scale=alt.Scale(
                        domain=["Act I Put Spreads + /ZN Call", "State -2 Short (Top_200D + HYG<10D)"],
                        range=["triangle-down", "diamond"],
                    ), legend=alt.Legend(orient="top", title=None)),
                    tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), "Signal:N", alt.Tooltip("Price:Q", format=",.2f")],
                )
            )
        st.altair_chart(alt.layer(*layers).properties(height=360).interactive(), use_container_width=True)

        st.markdown("#### `v4.2` Market Structural Score (%) — Arms Act I Convexity at ≥ 50%")
        v_df = pd.DataFrame({"Date": cdf.index, "v4.2 Score %": cdf["V42_Pct"].values})
        v_ln = alt.Chart(v_df).mark_area(line={"color": "#38BDF8"}, color="rgba(56,189,248,0.22)").encode(
            x=alt.X("Date:T", title=None), y=alt.Y("v4.2 Score %:Q", scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("v4.2 Score %:Q", format=".1f")],
        )
        v_thr = alt.Chart(pd.DataFrame({"y": [50.0]})).mark_rule(color="#EF4444", strokeDash=[5, 5]).encode(y="y:Q")
        st.altair_chart((v_ln + v_thr).properties(height=230).interactive(), use_container_width=True)

    # ==========================================================================
    # TAB 4: ARCHITECTURE, SKEW AUDIT & RETIRED LEGACY GRAVEYARD
    # ==========================================================================
    with tab_ref:
        st.markdown("""
### Validated Portable Crash Alpha Architecture (`COMBO C`)
- **Hurdle-First Design:** Every rule is judged directly against **`Prod v2.5` Taxable (California Sec 1256)** (`21.89%` 26Y / `25.04%` 08+ after-tax CAGR). Rather than running a redundant 15-ETF portfolio that bleeds California STCG taxes and trails bull markets, `COMBO C` layers two low-carry, Section-1256 modules directly onto the **80% Direct T-Bill collateral** already backing `Prod v2.5`.
- **Module A (`Lean Act I` — `1.5%` risk × 3 legs = `4.5%` defined max risk):**
  - Triggers when `v4.2 Structural Score ≥ 50%` **AND** `Anti-QE (< +$75B 4W)` **AND** `Prod v2.5` is Defensive (`QQQ < 200D` or `v2.2` Breadth Cash) **AND** a counter-trend bounce/rejection (`QQQ RSI(2) ≥ 75`, `Top_200D`, `Top_50VIX`, or `Top_50D_Reject`) occurs while `VIX ≤ 28`.
  - Deploys **`XND` 95/75 Put Spreads**, **`MRUT` 95/75 Put Spreads** (liquid Section 1256 credit/small-cap proxy replacing illiquid `BIZD`/`HYG`/`IGV` ETF puts), and **`/ZN` (or `TLT`) 105% Calls** (`180 DTE`, `42d` cooldown).
  - Hard exits at **`2.5×` debit (`3.0×` bonds)**, **`VIX ≥ 42`**, **`Anti-QE OFF`**, or **`30 DTE`**. Monetized profits are escrowed for CA Sec 1256 tax (`~27.9%` in a `$55k–$100k` W2 bracket) and recycled straight back into `Prod v2.5`.
- **Module B (`State -2` Causal Bear Short — `25%` NAV `/MNQ` or `PSQ`, `21d` max hold):**
  - Fires strictly below the `200D` SMA on **`Top_200D` + `Credit Confirm (HYG < 10D)` + `Anti-QE`** (Profit Factor `3.50`, `60%` win rate), covering immediately if `Bot_VIX_T1` fires or `QQQ` reclaims its `200D` SMA.
  - Alone cut `Prod v2.5` 26Y MaxDD by `-340 bps` (`-25.6% → -22.2%`); combined with Module A (`COMBO C`), lifted 26Y CAGR by **`+2.95%/yr`** (`24.83%`, `1.05` Sharpe, `-24.7%` MaxDD) and 2008–Present CAGR by **`+0.76%/yr`** (`25.80%`) with only **`-0.42%/yr`** non-crash carry drag.

### Retired After Honest Daily-MTM, Empirical Skew & California Tax Audit (Graveyard)
- **Legacy `M1-ON` (`8.85%`), `M2-OFF` (`3.36%`), `M5-ON` (`-1.90%`, `-62.8%` DD) & `75/25 Hybrid` (`6.18%`):** Collapsed once flat-IV pricing, lump-sum exit accounting, `R_df` cash-vol distortion, `BTC=GDX` pre-2015 stitching, and California STCG taxes were fixed.
- **Naked `80%–85%` OTM Single-ETF Puts (`IGV`, `BIZD`, `HYG`, `XLK`, `XLI`):** Empirical downside skew (`+12` vol pts per `10%` OTM) + wide spreads + non-1256 STCG taxes destroyed convexity; replaced by `95/75` Section 1256 put spreads that monetize lower-strike skew.
- **`Act III` LEAPS Relay Calls:** Spiked portfolio MaxDD from `-24.7%` to `-34.5%` and flipped GFC from `+4.7%` to `-7.2%` by buying calls into second-leg bear drops.
- **`Act II` Credit Spreads (`-0.01%/yr`) & `Top_50VIX` Bear Shorts (`PF 0.84–1.10`):** Zero net alpha after skew and spread friction.
""")


# Backward-compatible aliases so existing app.py imports work untouched
_render_fullstack_crash_view = render_fullstack_tab
render_portfolio_engine_tab = render_fullstack_tab


if __name__ == "__main__":
    st.set_page_config(page_title="Portable Crash Alpha Suite — COMBO C vs. Prod v2.5", page_icon="🛡️", layout="wide")
    render_fullstack_tab()
