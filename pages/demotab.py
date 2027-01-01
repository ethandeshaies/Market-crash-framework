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
# 1. CALENDAR, MATH & SAFE FETCH HELPERS (ZERO SCIPY / PLOTLY DEPENDENCIES)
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


def chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if S <= 0.0 or K <= 0.0 or T <= 1e-6 or sigma <= 1e-6:
        return max(S - K, 0.0)
    vol_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_t
    return float(S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d1 - vol_t))


def bs_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if S <= 0.0 or K <= 0.0 or T <= 1e-6 or sigma <= 1e-6:
        return max(K - S, 0.0)
    vol_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_t
    return float(K * math.exp(-r * T) * _norm_cdf(-(d1 - vol_t)) - S * _norm_cdf(-d1))


def _extract_ohlc_series(df: pd.DataFrame, col_name: str, tkr: str) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        if col_name in df.columns.get_level_values(0):
            sub = df[col_name]
            if isinstance(sub, pd.DataFrame):
                return sub[tkr] if tkr in sub.columns else sub.iloc[:, 0]
            return sub
    elif col_name in df.columns:
        return df[col_name]
    return pd.Series(dtype=float)


def _fetch_fred_series(sid: str, timeout: int = 10) -> pd.Series:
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
# 2. 1999–PRESENT FULL-STACK & FRED DATA LOADER (STITCHED TO LIVE ETF PRICES)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner="Loading 1999–Present Full-Stack Universe & FRED Macro Data...")
def load_fullstack_market_data():
    tkrs = [
        "SPY", "QQQ", "RSP", "IWM", "IJR", "^RUT",
        "SMH", "SOXX", "^SOX", "XLK", "XLI", "XLF", "XLE", "XLB", "XLV", "XLP", "XLU", "XLY",
        "IGV", "GLD", "GLDM", "GC=F", "GDX", "^XAU", "SLV", "SI=F",
        "ZROZ", "TLT", "VUSTX", "IEF", "VFITX", "ANGL", "HYG", "VWEHX", "BIZD",
        "XME", "DBC", "PDBC", "COPX", "FCX", "HG=F", "BNO", "USO", "CL=F",
        "BTC-USD", "SGOV", "^VIX", "^VIX3M", "^IRX", "^N225", "^KS11", "^TWII", "^AEX",
    ]
    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False)
    c_all = raw["Close"].copy() if "Close" in raw else pd.DataFrame()
    h_all = raw["High"].copy() if "High" in raw else pd.DataFrame()
    l_all = raw["Low"].copy() if "Low" in raw else pd.DataFrame()

    for t in tkrs:
        if t not in c_all.columns or c_all[t].dropna().empty:
            try:
                r1 = yf.download(t, start="1999-03-15", auto_adjust=True, progress=False)
                if not r1.empty:
                    c_all[t] = _extract_ohlc_series(r1, "Close", t)
                    h_all[t] = _extract_ohlc_series(r1, "High", t)
                    l_all[t] = _extract_ohlc_series(r1, "Low", t)
            except Exception:
                pass

    for tbl in (c_all, h_all, l_all):
        tbl.index = pd.to_datetime(tbl.index).tz_localize(None).normalize().astype("datetime64[ns]")

    days = c_all["SPY"].dropna().index
    align = lambda s: s.reindex(days).ffill()

    live_px = {}
    for t in tkrs:
        if t in c_all.columns and not c_all[t].dropna().empty:
            live_px[t] = float(c_all[t].dropna().iloc[-1])
        else:
            live_px[t] = np.nan

    def stitch_px(chain, anchor_tkr=None):
        """Stitches returns back to 1999 and scales series to end at actual live ETF price."""
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        ser = (1.0 + r.fillna(0.0)).cumprod() * 100.0
        tgt_tkr = anchor_tkr or chain[0]
        p_live = live_px.get(tgt_tkr, np.nan)
        if p_live and not np.isnan(p_live) and ser.iloc[-1] > 0:
            ser = ser * (p_live / ser.iloc[-1])
        return ser

    # Equal-weight 9-sector SPDR proxy for pre-2003 RSP
    sec9 = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
    r_sec9 = pd.concat(
        [c_all[s].reindex(days).pct_change(fill_method=None) for s in sec9 if s in c_all.columns],
        axis=1,
    ).mean(axis=1)
    r_rsp = c_all["RSP"].reindex(days).pct_change(fill_method=None).combine_first(r_sec9).fillna(0.0)
    rsp_s = (1.0 + r_rsp).cumprod() * 100.0
    if not np.isnan(live_px.get("RSP", np.nan)) and rsp_s.iloc[-1] > 0:
        rsp_s = rsp_s * (live_px["RSP"] / rsp_s.iloc[-1])

    oil_s = stitch_px(["BNO", "USO", "CL=F", "XLE"], anchor_tkr="BNO")
    gld_s = stitch_px(["GLD", "GC=F", "^XAU"], anchor_tkr="GLD")
    hg_s = stitch_px(["HG=F", "FCX"], anchor_tkr="HG=F")

    r_comm = (oil_s.pct_change().fillna(0.0) + gld_s.pct_change().fillna(0.0) + hg_s.pct_change().fillna(0.0)) / 3.0
    r_dbc = c_all["DBC"].reindex(days).pct_change(fill_method=None).combine_first(r_comm).fillna(0.0)
    dbc_s = (1.0 + r_dbc).cumprod() * 100.0
    if not np.isnan(live_px.get("DBC", np.nan)) and dbc_s.iloc[-1] > 0:
        dbc_s = dbc_s * (live_px["DBC"] / dbc_s.iloc[-1])

    vix_s = align(c_all["^VIX"]).bfill()
    vix3m_syn = vix_s.rolling(63, min_periods=20).mean().clip(lower=14.0) * 1.05
    vix3m_s = align(c_all["^VIX3M"]).combine_first(vix3m_syn).bfill()

    px = {
        "SPY":   align(c_all["SPY"]),
        "QQQ":   align(c_all["QQQ"]),
        "RSP":   rsp_s,
        "IWM":   stitch_px(["IWM", "^RUT"], anchor_tkr="IWM"),
        "IJR":   stitch_px(["IJR", "IWM", "^RUT"], anchor_tkr="IJR"),
        "SMH":   stitch_px(["SMH", "^SOX"], anchor_tkr="SMH"),
        "XLK":   align(c_all["XLK"]),
        "XLI":   align(c_all["XLI"]),
        "XLF":   align(c_all["XLF"]),
        "XLE":   align(c_all["XLE"]),
        "IGV":   stitch_px(["IGV", "XLK"], anchor_tkr="IGV"),
        "GLD":   gld_s,
        "GDX":   stitch_px(["GDX", "^XAU"], anchor_tkr="GDX"),
        "SLV":   stitch_px(["SLV", "SI=F", "^XAU"], anchor_tkr="SLV"),
        "ZROZ":  stitch_px(["ZROZ", "TLT", "VUSTX"], anchor_tkr="ZROZ"),
        "TLT":   stitch_px(["TLT", "VUSTX"], anchor_tkr="TLT"),
        "IEF":   stitch_px(["IEF", "VFITX"], anchor_tkr="IEF"),
        "HYG":   stitch_px(["HYG", "VWEHX"], anchor_tkr="HYG"),
        "ANGL":  stitch_px(["ANGL", "HYG", "VWEHX"], anchor_tkr="ANGL"),
        "BIZD":  stitch_px(["BIZD", "HYG", "VWEHX"], anchor_tkr="BIZD"),
        "BIZD_OPT": stitch_px(["BIZD", "XLF"], anchor_tkr="BIZD"),
        "XME":   stitch_px(["XME", "XLB"], anchor_tkr="XME"),
        "DBC":   dbc_s,
        "COPX":  stitch_px(["COPX", "FCX"], anchor_tkr="COPX"),
        "HG":    hg_s,
        "OIL":   oil_s,
        "BNO":   oil_s,
        "BTC":   stitch_px(["BTC-USD", "GDX", "^XAU"], anchor_tkr="BTC-USD"),
        "VIX":   vix_s,
        "VIX3M": vix3m_s,
        "IRX":   align(c_all["^IRX"]).bfill().fillna(2.0),
    }

    walcl = _fetch_fred_series("WALCL")
    wtregen = _fetch_fred_series("WTREGEN")
    rrp = _fetch_fred_series("RRPONTSYD")
    hy_oas = _fetch_fred_series("BAMLH0A0HYM2") * 100.0
    bb_oas = _fetch_fred_series("BAMLH0A1HYBB") * 100.0
    dgs10 = _fetch_fred_series("DGS10")
    tips10 = _fetch_fred_series("DFII10").combine_first(dgs10 - 2.5) if not dgs10.empty else _fetch_fred_series("DFII10")

    fred = {
        "WALCL": walcl,
        "WTREGEN": wtregen,
        "RRPONTSYD": rrp,
        "HY_OAS": hy_oas,
        "BB_OAS": bb_oas,
        "TIPS10": tips10,
        "OK": all(not s.empty for s in [walcl, hy_oas, bb_oas, tips10]),
    }
    return days, px, live_px, c_all, h_all, l_all, fred


# ==============================================================================
# 3. SIGNAL PRIMITIVES & METRICS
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
        if np.isnan(s[i]):
            on = False
        elif on and v[i] < s[i] * exit_buf:
            on = False
        elif not on and v[i] > s[i]:
            on = True
        out[i] = on
    return out


def build_latch(base_gate: np.ndarray, trig_arr: np.ndarray, inval_arr: np.ndarray):
    out, is_latch, latched = base_gate.copy(), np.zeros(len(base_gate), dtype=bool), False
    for i in range(200, len(base_gate)):
        if base_gate[i]:
            latched = False
            out[i] = True
            is_latch[i] = False
        else:
            if not latched and trig_arr[i]:
                latched = True
            elif latched and inval_arr[i]:
                latched = False
            out[i] = latched
            is_latch[i] = latched
    return out, is_latch


def vol_ob_cutter(px_s: pd.Series, c_all: pd.DataFrame, h_all: pd.DataFrame,
                  l_all: pd.DataFrame, days: pd.DatetimeIndex, tkr_hl: str, rv_thresh: float):
    r = px_s.pct_change(fill_method=None).fillna(0.0)
    rv20 = (r.rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
    if tkr_hl in c_all.columns and tkr_hl in h_all.columns and tkr_hl in l_all.columns:
        ibs = ((c_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days)) /
               (h_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days)).replace(0, np.nan)).fillna(0.5).values
    else:
        ibs = np.full(len(days), 0.5)
    r2, r14 = calc_rsi(px_s, 2).values, calc_rsi(px_s, 14).values
    v, s3 = px_s.values, px_s.rolling(3).mean().values
    out, f = np.zeros(len(days), dtype=bool), False
    for i in range(20, len(days)):
        trig = ((r2[i] >= 90) and (ibs[i] >= 0.85)) or (r14[i] >= 80)
        if not f and trig and (rv20[i] >= rv_thresh):
            f = True
        elif f and (v[i] < s3[i]):
            f = False
        out[i] = f
    return out, rv20, r2, r14, ibs


def calc_metrics(ret_s: pd.Series, rf_s: pd.Series) -> dict:
    ret_c = ret_s.dropna().clip(lower=-0.95)
    if len(ret_c) < 2:
        return {"CAGR%": 0.0, "Vol%": 0.0, "Sharpe": 0.0, "MaxDD%": 0.0, "Calmar": 0.0}
    rf_c = rf_s.reindex(ret_c.index).ffill().fillna(0.0)
    eq = (1.0 + ret_c).cumprod()
    yrs = len(eq) / 252.0
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -100.0
    vol = ret_c.std(ddof=1) * np.sqrt(252) * 100.0
    ex = ret_c - rf_c
    sharpe = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    calmar = cagr / abs(dd) if dd < 0 else np.inf
    return {"CAGR%": cagr, "Vol%": vol, "Sharpe": sharpe, "MaxDD%": dd, "Calmar": calmar}


# ==============================================================================
# 4. UNIFIED FULL-STACK & CRASH ENGINE + ALL-15 SLEEVE AUDIT BUILDER
# ==============================================================================
def run_fullstack_crash_engines(
    days, px, c_all, h_all, l_all, fred,
    recycle_cap=1.5, m5_trend_metals=True,
    patch_bizd_denom=True, decouple_dbc=False,
):
    n = len(days)
    align = lambda s: s.reindex(days).ffill()
    rf_ann = px["IRX"] / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0
    ret = {k: v.pct_change(fill_method=None).fillna(0.0) for k, v in px.items()}

        def _align_fred(s: pd.Series, fill_val=np.nan) -> pd.Series:
        if s is None or len(s) == 0:
            return pd.Series(fill_val, index=days, dtype=float)
        s = s.copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize().astype(days.dtype)
        out = s.reindex(days, method="ffill")
        return out.fillna(fill_val) if not pd.isna(fill_val) else out

    # Global FRED Switches (Strict T-2 effective lag)
    walcl = _align_fred(fred["WALCL"] / 1000.0).shift(1)
    tga = _align_fred(fred["WTREGEN"] / 1000.0).shift(1)
    rrp = _align_fred(fred["RRPONTSYD"], fill_val=0.0).shift(1)
    liq_4w = (walcl - tga - rrp).diff(20)
    anti_qe = (liq_4w.isna() | (liq_4w < 75.0)).values

    hy_pct = _align_fred(fred["HY_OAS"].rolling(756, min_periods=60).rank(pct=True) * 100.0).shift(1)
    bb_pct = _align_fred(fred["BB_OAS"].rolling(756, min_periods=60).rank(pct=True) * 100.0).shift(1)
    bb_bps = _align_fred(fred["BB_OAS"]).shift(1)
    tips10 = _align_fred(fred["TIPS10"]).shift(1)

    # v4.2 Market Structural Score
    rsp_spy = px["RSP"] / px["SPY"]
    rsp_div = ((rsp_spy <= rsp_spy.rolling(63).max() * 0.97) & (rsp_spy < rsp_spy.rolling(50).mean())) | (rsp_spy < rsp_spy.rolling(200).mean())
    p2_breadth = rsp_div.fillna(False).astype(float) * 8.0

    canaries_brk = pd.Series(0.0, index=days)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in c_all.columns and not c_all[tk].dropna().empty:
            cs = align(c_all[tk])
            cs_dd = (cs / cs.rolling(252, min_periods=20).max() - 1.0) * 100.0
            canaries_brk += ((cs < cs.rolling(200).mean()) | (cs_dd <= -8.0)).fillna(False).astype(float)
    p2_score = p2_breadth + (canaries_brk * 3.0).clip(upper=12.0)

    tips_2y_low = tips10.rolling(504, min_periods=60).min()
    p4_real = ((tips10 >= 2.0) | ((tips10 - tips_2y_low) >= 1.25)).fillna(False).astype(float) * 6.0
    p4_bizd = (px["BIZD_OPT"] < px["BIZD_OPT"].rolling(50).mean()).fillna(False).astype(float) * 4.0
    p4_bb = ((bb_pct >= 75.0) | (bb_bps >= 200.0)).fillna(False).astype(float) * 3.0
    p4_liq = (hy_pct >= 75.0).fillna(False).astype(float) * 3.0

    mkt_struct_pct = (((p2_score + p4_real + p4_bizd + p4_bb + p4_liq) / 36.0) * 100.0).fillna(0.0).values
    dial_mult = np.clip(1.0 - 0.75 * np.maximum(0.0, mkt_struct_pct - 50.0) / 50.0, 0.25, 1.0)
    v42_gate_50 = (mkt_struct_pct >= 50.0)

    # v2.2 SPX Timing Primitives & Plumbing Veto
    spy_c, spy_h = px["SPY"].values, align(h_all["SPY"]).fillna(px["SPY"]).values
    spy_50 = px["SPY"].rolling(50).mean().values
    spy_100 = px["SPY"].rolling(100).mean().values
    spy_200 = px["SPY"].rolling(200).mean().values
    spy_5 = px["SPY"].rolling(5).mean().values
    spy_r14 = calc_rsi(px["SPY"], 14).values
    red_day = (px["SPY"] < px["SPY"].shift(1)).fillna(False).values
    vix_up = (px["VIX"] > px["VIX"].shift(1)).fillna(False).values
    vix_dn = (px["VIX"] < px["VIX"].shift(1)).fillna(False).values
    bear_spy = (spy_c < spy_200)

    t_200 = bear_spy & (spy_h >= spy_200 * 0.985) & red_day
    t_100 = bear_spy & (spy_100 < pd.Series(spy_100).shift(5).values) & (spy_h >= spy_100 * 0.985) & red_day & (spy_c < spy_100)
    t_50v = bear_spy & (spy_h >= spy_50 * 0.99) & red_day & (spy_c < spy_50) & vix_up
    t_r50 = bear_spy & (pd.Series(spy_r14).shift(1).between(48, 56).values) & (spy_r14 < pd.Series(spy_r14).shift(1).values) & red_day
    kiss50 = pd.Series((spy_h >= spy_50 * 0.98) & (spy_50 < pd.Series(spy_50).shift(10).values)).rolling(3).max().fillna(0).astype(bool).values
    t_50r = bear_spy & kiss50 & (spy_c < spy_5)

    v22_top_raw = (t_200 | t_100 | t_50v | t_r50 | t_50r)
    v22_top_gate = v22_top_raw & anti_qe & v42_gate_50

    spy_rv20 = (ret["SPY"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(15.0).values
    vrp = px["VIX"].values - spy_rv20
    vix_rat = (px["VIX"] / px["VIX3M"].replace(0, np.nan)).fillna(1.0).values
    arm_t1 = pd.Series((vix_rat >= 1.05) & (vrp >= 10.0), index=days)
    bot_vix_t1 = (arm_t1.rolling(5).max().fillna(0).astype(bool).values) & vix_dn
    plumb_veto = ((ret["TLT"] <= -0.01) & (ret["HYG"] <= -0.01)).values
    bot_airpkt = bot_vix_t1 & ((px["SPY"] / px["SPY"].rolling(252, min_periods=20).max() - 1.0).values <= -0.10) & (~plumb_veto)

    def asset_reject_gate(px_s):
        s200 = px_s.rolling(200).mean().values
        s50 = px_s.rolling(50).mean().values
        s5 = px_s.rolling(5).mean().values
        r14 = calc_rsi(px_s, 14).values
        c = px_s.values
        red = (px_s < px_s.shift(1)).fillna(False).values
        bear = (c < s200)
        k50 = pd.Series((c >= s50 * 0.97) & (s50 < pd.Series(s50).shift(10).values)).rolling(5).max().fillna(0).astype(bool).values
        r_wall = (pd.Series(r14).shift(1).between(46, 56).values) & (r14 < pd.Series(r14).shift(1).values) & red
        return ((bear & ((k50 & (c < s5)) | r_wall)) | v22_top_raw) & anti_qe & v42_gate_50

    # ==========================================================================
    # BUILD ALL 15 INDIVIDUAL SLEEVES WITH FULL STATE-TRANSITION AUDIT TRACKING
    # ==========================================================================
    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)
    cr_dd63 = (hyg_ief / hyg_ief.rolling(63).max() - 1.0)
    cr_heal5 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False)
    cr_heal10 = (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False)
    cred_shock = (hyg_ief.pct_change(5) <= -0.025).fillna(False).values

    # 1) QQQ (200D + 2% Buf x v4.2 2_DIAL)
    q_200 = sma_buf_gate(px["QQQ"], 200, 0.98)
    sig_qqq = q_200.astype(float) * dial_mult
    st_qqq = np.where(~q_200, "OFF", np.where(dial_mult < 0.99, "DIAL", "ON"))

    # 2) GLD (200D + 2% Buf)
    g_200 = sma_buf_gate(px["GLD"], 200, 0.98)
    sig_gld = g_200.astype(float)
    st_gld = np.where(g_200, "ON", "OFF")

    # 3) ZROZ (210D SMA)
    z_210 = (px["ZROZ"] > px["ZROZ"].rolling(210).mean()).fillna(False).values
    sig_zroz = z_210.astype(float)
    st_zroz = np.where(z_210, "ON", "OFF")

    # 4) ANGL (200D + FIX1 + FastExit + OB12)
    a_200 = sma_buf_gate(px["ANGL"], 200, 0.98)
    a_f1, a_is_latch = build_latch(
        a_200,
        ((cr_dd63.rolling(20).min() <= -0.08) & cr_heal5 & (px["ANGL"] > px["ANGL"].rolling(10).mean())).fillna(False).values,
        ((px["ANGL"] < px["ANGL"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    a_fast = cred_shock | ((px["VIX"].values >= 25.0) & (px["ANGL"] < px["ANGL"].rolling(20).mean()).values)
    a_ob, a_rv20, a_r2, a_r14, a_ibs = vol_ob_cutter(px["ANGL"], c_all, h_all, l_all, days, "HYG", 12.0)
    sig_angl = np.where(a_fast | a_ob, 0.0, a_f1.astype(float))
    st_angl = np.where(a_fast & a_f1, "FAST", np.where(a_ob & a_f1, "OB", np.where(a_is_latch, "LATCH", np.where(a_f1, "ON", "OFF"))))

    # 5) BIZD (HYG/IEF > 50D + Optional Patched Self-200D + FIX2 + FastExit + OB22)
    b_ratio_ok = (hyg_ief > hyg_ief.rolling(50).mean()).fillna(False).values
    b_self_200 = sma_buf_gate(px["BIZD"], 200, 0.98)
    b_base = (b_ratio_ok & b_self_200) if patch_bizd_denom else b_ratio_ok
    b_f2, b_is_latch = build_latch(
        b_base,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["BIZD"] > px["BIZD"].rolling(20).mean())).fillna(False).values,
        ((px["BIZD"] < px["BIZD"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    b_fast = cred_shock | ((px["VIX"].values >= 25.0) & (px["BIZD"] < px["BIZD"].rolling(20).mean()).values)
    b_ob, b_rv20, b_r2, b_r14, b_ibs = vol_ob_cutter(px["BIZD"], c_all, h_all, l_all, days, "HYG", 22.0)
    sig_bizd = np.where(b_fast | b_ob, 0.0, b_f2.astype(float))
    st_bizd = np.where(b_fast & b_f2, "FAST", np.where(b_ob & b_f2, "OB", np.where(b_is_latch, "LATCH", np.where(b_f2, "ON", "OFF"))))

    # 6) IJR (IWM 200D + FIX2 + OB28)
    i_200 = sma_buf_gate(px["IWM"], 200, 0.98)
    i_f2, i_is_latch = build_latch(
        i_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["IWM"] > px["IWM"].rolling(20).mean())).fillna(False).values,
        ((px["IWM"] < px["IWM"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    i_ob, i_rv20, i_r2, i_r14, i_ibs = vol_ob_cutter(px["IWM"], c_all, h_all, l_all, days, "IWM", 28.0)
    sig_ijr = np.where(i_ob, 0.0, i_f2.astype(float))
    st_ijr = np.where(i_ob & i_f2, "OB", np.where(i_is_latch, "LATCH", np.where(i_f2, "ON", "OFF")))

    # 7) XME (200D + FIX2 + OB38)
    x_200 = sma_buf_gate(px["XME"], 200, 0.98)
    x_f2, x_is_latch = build_latch(
        x_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["XME"] > px["XME"].rolling(20).mean())).fillna(False).values,
        ((px["XME"] < px["XME"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    x_ob, x_rv20, x_r2, x_r14, x_ibs = vol_ob_cutter(px["XME"], c_all, h_all, l_all, days, "XME", 38.0)
    sig_xme = np.where(x_ob, 0.0, x_f2.astype(float))
    st_xme = np.where(x_ob & x_f2, "OB", np.where(x_is_latch, "LATCH", np.where(x_f2, "ON", "OFF")))

    # 8) DBC (REFL 50% — XME-gated by default, or decoupled self-200D+Buf)
    if decouple_dbc:
        dbc_200 = sma_buf_gate(px["DBC"], 200, 0.98)
        sig_dbc = dbc_200.astype(float)
        st_dbc = np.where(dbc_200, "ON", "OFF")
    else:
        sig_dbc = sig_xme.copy()
        st_dbc = st_xme.copy()

    # 9) COPX (HG=F 200D + FIX2 x Cu/Oil 100D 50% Cap)
    hg_200 = sma_buf_gate(px["HG"], 200, 0.98)
    hg_f2, hg_is_latch = build_latch(
        hg_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["HG"] > px["HG"].rolling(20).mean())).fillna(False).values,
        ((px["HG"] < px["HG"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    cu_oil = px["HG"] / px["OIL"].replace(0, np.nan)
    cu_oil_ok = (cu_oil > cu_oil.rolling(100).mean()).fillna(True).values
    sig_copx = hg_f2.astype(float) * np.where(cu_oil_ok, 1.0, 0.5)
    st_copx = np.where(~hg_f2, "OFF", np.where(~cu_oil_ok, "HALF", np.where(hg_is_latch, "LATCH", "ON")))

    # 10) BNO ST3 (Oil 2-of-3 Filter + Standalone Oil Trend Audit)
    bno_v1 = (px["OIL"].pct_change(63) > 0).fillna(False).values
    bno_v2 = sma_buf_gate(px["OIL"], 200, 0.98)
    bno_v3 = (px["OIL"].pct_change(252) > 0).fillna(False).values
    bno_votes = bno_v1.astype(int) + bno_v2.astype(int) + bno_v3.astype(int)
    bno_st3 = (bno_votes >= 2)
    sig_bno = bno_st3.astype(float)
    st_bno = np.where(bno_st3, "ON", "OFF")

    # 11) GDX Crisis Sniper (BNO ST3 == OFF + VIX >= 32 Rollover)
    vix_roll = ((px["VIX"].rolling(10).max() >= 32.0) & (px["VIX"] < px["VIX"].rolling(5).mean())).fillna(False).values
    sig_gdx, g_on, g_days, bno_st = np.zeros(n, dtype=float), False, 0, 0
    for i in range(200, n):
        bno_st = bno_st + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_roll[i]:
            g_on, g_days = True, 0
        elif g_on:
            g_days += 1
            if bno_st >= 5 or g_days >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0
    st_gdx = np.where(sig_gdx > 0, "SNIPER", "OFF")

    # 12) SMH Long (LT1: 200D + 2% Buf, strictly no FIX2)
    smh_200 = sma_buf_gate(px["SMH"], 200, 0.98)
    sig_smh = smh_200.astype(float)
    st_smh = np.where(smh_200, "ON", "OFF")

    # 13–15) M5-ON Hard-Asset Sleeves (XLE, SLV, BTC)
    s_xle = sma_buf_gate(px["XLE"], 200, 0.98)
    s_slv = sma_buf_gate(px["SLV"], 200, 0.98)
    s_btc = sma_buf_gate(px["BTC"], 200, 0.98)
    s_gdx_tr = sma_buf_gate(px["GDX"], 200, 0.98)
    s_copx_tr = sma_buf_gate(px["COPX"], 200, 0.98)

    def sleeve_ret(sig_arr, px_s, slip_bps=5.0):
        w = pd.Series(sig_arr, index=days).astype(float).shift(1).fillna(0.0).clip(0.0, 1.0)
        r = px_s.pct_change(fill_method=None).fillna(0.0)
        return (w * r) + ((1.0 - w) * rf_d) - (w.diff().abs().fillna(0.0) * slip_bps / 10000.0), w

    r_s, w_s, raw_sig = {}, {}, {}
    for name, sig, p_s in [
        ("QQQ", sig_qqq, px["QQQ"]), ("GLD", sig_gld, px["GLD"]), ("ZROZ", sig_zroz, px["ZROZ"]),
        ("ANGL", sig_angl, px["ANGL"]), ("BIZD", sig_bizd, px["BIZD"]), ("IJR", sig_ijr, px["IJR"]),
        ("GDX", sig_gdx, px["GDX"]), ("SMH", sig_smh, px["SMH"]),
        ("DBC", sig_dbc, px["DBC"]), ("XME", sig_xme, px["XME"]), ("COPX", sig_copx, px["COPX"]),
        ("BNO", sig_bno, px["BNO"]), ("XLE", s_xle.astype(float), px["XLE"]),
        ("SLV", s_slv.astype(float), px["SLV"]), ("BTC", s_btc.astype(float), px["BTC"]),
    ]:
        r_s[name], w_s[name] = sleeve_ret(sig, p_s)
        raw_sig[name] = float(sig[-1])

    r_s["REFL"] = 0.50 * r_s["DBC"] + 0.25 * r_s["XME"] + 0.25 * r_s["COPX"]
    w_s["REFL"] = 0.50 * w_s["DBC"] + 0.25 * w_s["XME"] + 0.25 * w_s["COPX"]
    raw_sig["REFL"] = float(0.50 * sig_dbc[-1] + 0.25 * sig_xme[-1] + 0.25 * sig_copx[-1])

    # ==========================================================================
    # OPTIONS SIMULATORS
    # ==========================================================================
    def sim_long_put(px_s, trig_mask, risk_wt, strike_pct=0.90, adaptive=True, min_iv=0.14):
        rv20 = (px_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(22.0).values
        ovl, last_p = pd.Series(0.0, index=days), -100
        for i in range(252, n - 130):
            v_now = float(px["VIX"].iloc[i])
            if trig_mask[i] and (v_now <= 28.0) and (i - last_p) >= 42:
                last_p = i
                e_i = i + 1
                S0, r0 = float(px_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(min_iv, float(rv20[e_i]) / 100.0 * 1.05)
                use_out = (not adaptive) or (v_now <= 22.0)
                if use_out:
                    K1, tgt = S0 * strike_pct, 3.0
                    debit = max(S0 * 0.005, bs_put(S0, K1, 126 / 252, r0, sig0) * 1.04)
                else:
                    K1, K2, tgt = S0 * 0.95, S0 * 0.75, 2.5
                    debit = max(S0 * 0.005, (bs_put(S0, K1, 126 / 252, r0, sig0) - bs_put(S0, K2, 126 / 252, r0, sig0)) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(min_iv, float(rv20[j]) / 100.0 * 1.05)
                    Sj, rj = float(px_s.iloc[j]), float(rf_ann.iloc[j])
                    mtm = max(0.0, bs_put(Sj, K1, rem_T, rj, sig_j) * 0.96) if use_out else \
                          max(0.0, (bs_put(Sj, K1, rem_T, rj, sig_j) - bs_put(Sj, K2, rem_T, rj, sig_j)) * 0.96)
                    if px["VIX"].iloc[j] >= 42.0 or mtm >= tgt * debit or (not anti_qe[j]) or d == 105:
                        ovl.iloc[j] += risk_wt * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break
        return ovl

    def sim_long_call(px_s, trig_mask, risk_wt, strike_pct=1.05, min_iv=0.08):
        rv20 = (px_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(12.0).values
        ovl, last_c = pd.Series(0.0, index=days), -100
        for i in range(252, n - 130):
            if trig_mask[i] and (px["VIX"].iloc[i] <= 28.0) and (i - last_c) >= 42:
                last_c = i
                e_i = i + 1
                S0, r0 = float(px_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(min_iv, float(rv20[e_i]) / 100.0 * 1.05)
                K1 = S0 * strike_pct
                debit = max(S0 * 0.005, bs_call(S0, K1, 126 / 252, r0, sig0) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(min_iv, float(rv20[j]) / 100.0 * 1.05)
                    mtm = max(0.0, bs_call(float(px_s.iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) * 0.96)
                    if px["VIX"].iloc[j] >= 42.0 or mtm >= 3.0 * debit or d == 105:
                        ovl.iloc[j] += risk_wt * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break
        return ovl

    def sim_smh_calls(risk_bear=0.04, risk_bull=0.02):
        smh_rv20 = (ret["SMH"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(25.0).values
        smh_rsi2 = calc_rsi(px["SMH"], 2).values
        cov_vix, cool = np.zeros(n, dtype=bool), 0
        for i in range(n):
            if vix_roll[i]:
                cool = 20
            if cool > 0:
                cov_vix[i] = True
                cool -= 1
        reset_gate = (((px["SPY"] > px["SPY"].rolling(50).mean()).rolling(5).sum() == 5) &
                      (px["BIZD_OPT"] > px["BIZD_OPT"].rolling(50).mean())).fillna(False).values
        vrp_ok = (px["VIX"].values > spy_rv20)
        contango_ok = (px["VIX"].values < px["VIX3M"].values)
        c2_trig = (sig_smh == 0.0) & (smh_rsi2 >= 80.0) & (~cov_vix) & vrp_ok & contango_ok & (~reset_gate) & anti_qe
        ovl, fire_mask, last_c = pd.Series(0.0, index=days), np.zeros(n, dtype=bool), -100
        for i in range(252, n - 25):
            if c2_trig[i] and (i - last_c) > 21:
                last_c = i
                fire_mask[i + 1] = True
                e_i = i + 1
                rb = risk_bear if bear_spy[i] else risk_bull
                S0, r0 = float(px["SMH"].iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.25, float(smh_rv20[e_i]) / 100.0 * 0.95)
                K1, K2 = S0 * 1.05, S0 * 1.15
                credit = max(1e-4, (bs_call(S0, K1, 21 / 252, r0, sig0) - bs_call(S0, K2, 21 / 252, r0, sig0)) * 0.96)
                max_r = (K2 - K1) - credit
                if max_r <= 0:
                    continue
                for d in range(1, 17):
                    j = min(e_i + d, n - 1)
                    rem_T = max((21 - d) / 252.0, 1e-5)
                    sig_j = max(0.25, float(smh_rv20[j]) / 100.0 * 0.95)
                    mtm = (bs_call(float(px["SMH"].iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) -
                           bs_call(float(px["SMH"].iloc[j]), K2, rem_T, float(rf_ann.iloc[j]), sig_j)) * 1.04
                    if mtm <= 0.50 * credit or d == 16:
                        ovl.iloc[j] += rb * np.clip((credit - mtm) / max_r, -1.0, 1.0)
                        break
        diag = {
            "rsi2": float(smh_rsi2[-1]), "vrp_ok": bool(vrp_ok[-1]), "contango_ok": bool(contango_ok[-1]),
            "vix_cool": bool(cov_vix[-1]), "reset_block": bool(reset_gate[-1]), "fire_now": bool(c2_trig[-1]),
        }
        return ovl, diag, pd.Series(fire_mask, index=days)

    def sim_act2_csp(risk_wt=0.03):
        ovl, last_csp = pd.Series(0.0, index=days), -100
        for i in range(252, n - 25):
            if bot_vix_t1[i] and (not plumb_veto[i]) and (i - last_csp) > 21:
                last_csp = i
                e_i = i + 1
                S0, r0 = float(px["SPY"].iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.18, float(px["VIX"].iloc[e_i]) / 100.0 * 0.95)
                K1, K2 = S0 * 0.95, S0 * 0.85
                cred = max(1e-4, (bs_put(S0, K1, 21 / 252, r0, sig0) - bs_put(S0, K2, 21 / 252, r0, sig0)) * 0.96)
                max_r = (K1 - K2) - cred
                if max_r <= 0:
                    continue
                for d in range(1, 17):
                    j = min(e_i + d, n - 1)
                    rem_T = max((21 - d) / 252.0, 1e-5)
                    sig_j = max(0.18, float(px["VIX"].iloc[j]) / 100.0 * 0.95)
                    mtm = (bs_put(float(px["SPY"].iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) -
                           bs_put(float(px["SPY"].iloc[j]), K2, rem_T, float(rf_ann.iloc[j]), sig_j)) * 1.04
                    if mtm <= 0.50 * cred or d == 16:
                        ovl.iloc[j] += risk_wt * np.clip((cred - mtm) / max_r, -1.0, 1.0)
                        break
        return ovl

    def sim_high_ibs(tkr, alloc_wt=0.10):
        c = px[tkr]
        h = align(h_all[tkr]).fillna(c) if tkr in h_all.columns else c
        l = align(l_all[tkr]).fillna(c) if tkr in l_all.columns else c
        s200, s5, r2 = c.rolling(200).mean().values, c.rolling(5).mean().values, calc_rsi(c, 2).values
        ibs = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5).values
        rv20 = (c.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
        vol_m = np.clip(15.0 / np.maximum(rv20, 5.0), 0.25, 1.0)
        pos, in_tr, d_out, cool = np.zeros(n), False, 0, 0
        for i in range(200, n):
            if cool > 0:
                cool -= 1
            if not in_tr:
                if cool == 0 and anti_qe[i] and (c.iloc[i] < s200[i]) and (r2[i] >= 90.0) and (ibs[i] >= 0.80):
                    in_tr, d_out, pos[i] = True, 0, -alloc_wt * vol_m[i]
            else:
                d_out += 1
                if (c.iloc[i] < s5[i]) or (r2[i] <= 20.0) or (d_out >= 10) or (not anti_qe[i]):
                    in_tr, cool, pos[i] = False, 10, 0.0
                else:
                    pos[i] = pos[i - 1]
        w_sh = pd.Series(pos, index=days).shift(1).fillna(0.0)
        r_ovl = w_sh * (c.pct_change(fill_method=None).fillna(0.0) - rf_d) - (w_sh.diff().abs().fillna(0.0) * 10.0 / 10000.0)
        return r_ovl, {
            "active": bool(pos[-1] < 0),
            "target_notional_pct": abs(float(pos[-1])) * 100.0,
            "below_200": bool(c.iloc[-1] < s200[-1]),
            "rsi2": float(r2[-1]),
            "ibs": float(ibs[-1]),
        }

    ovl_smh_4, smh_diag, smh_call_fires = sim_smh_calls(0.04, 0.02)
    ovl_smh_6, _, _ = sim_smh_calls(0.06, 0.03)
    ovl_csp_3 = sim_act2_csp(0.03)
    ovl_csp_6 = sim_act2_csp(0.06)
    r_ibs_tlt, ibs_tlt = sim_high_ibs("TLT")
    r_ibs_iwm, ibs_iwm = sim_high_ibs("IWM")
    r_ibs_qqq, ibs_qqq = sim_high_ibs("QQQ")
    ovl_ibs = r_ibs_tlt + r_ibs_iwm + r_ibs_qqq

    # ==========================================================================
    # PORTFOLIO ENGINES: M1-ON, M1-PATCH, M2-OFF (PATCHED), M5-ON
    # ==========================================================================
    sleeves = ["QQQ", "GLD", "ZROZ", "ANGL", "BIZD", "IJR", "REFL", "GDX", "SMH"]
    R_df = pd.DataFrame({k: r_s[k] for k in sleeves})
    W_df = pd.DataFrame({k: w_s[k] for k in sleeves})
    vols = R_df.rolling(63).std().shift(1).clip(lower=0.003).bfill()
    w_inv = (1.0 / vols).div((1.0 / vols).sum(axis=1), axis=0)
    act = (W_df > 0.01).astype(float)

    w_m1 = pd.DataFrame(0.0, index=days, columns=sleeves)
    for i in range(n):
        bw, av = w_inv.iloc[i].values, act.iloc[i].values
        if av.sum() > 0:
            rw = bw * av
            w_m1.iloc[i] = rw * min(recycle_cap, 1.0 / max(rw.sum(), 1e-6))

    bw_now = w_inv.iloc[-1].values
    av_now = np.array([1.0 if raw_sig[k] > 0.01 else 0.0 for k in sleeves])
    if av_now.sum() > 0:
        rw_now = bw_now * av_now
        m1_live_raw = dict(zip(sleeves, rw_now * min(recycle_cap, 1.0 / max(rw_now.sum(), 1e-6))))
    else:
        m1_live_raw = {k: 0.0 for k in sleeves}
    m1_live_raw["QQQ"] = m1_live_raw["QQQ"] * (float(dial_mult[-1]) if raw_sig["QQQ"] > 0 else 0.0)

    r_m1_base = (w_m1 * R_df).sum(axis=1) + (1.0 - w_m1.sum(axis=1)).clip(lower=0.0) * rf_d + ovl_smh_4 + ovl_ibs + ovl_csp_3
    r_m1_on = r_m1_base + sim_long_put(px["XLK"], v22_top_gate, 0.015) + sim_long_put(px["XLI"], v22_top_gate, 0.015) + sim_long_call(px["TLT"], v22_top_gate, 0.015)

    # Patched M2-OFF Early-Breakdown Trigger (hy_b50 includes BIZD < 50D so rate shocks cannot blind it)
    qqq_b50 = (px["QQQ"] < px["QQQ"].rolling(50).mean()).fillna(False).values
    smh_b200 = (sig_smh == 0.0)
    hy_b50 = (
        (hyg_ief < hyg_ief.rolling(50).mean()).fillna(False).values
        | (px["BIZD"] < px["BIZD"].rolling(50).mean()).fillna(False).values
    )
    early_brk_raw = qqq_b50 & (smh_b200 | hy_b50) & (px["SPY"] < px["SPY"].rolling(20).mean()).fillna(False).values
    early_brk_gated = early_brk_raw & anti_qe & v42_gate_50

    r_m1_patch = (
        r_m1_base
        + sim_long_put(px["XLK"], v22_top_gate, 0.0075) + sim_long_put(px["XLK"], early_brk_gated, 0.0075)
        + sim_long_put(px["XLI"], v22_top_gate, 0.0075) + sim_long_put(px["XLI"], early_brk_gated, 0.0075)
        + sim_long_call(px["TLT"], v22_top_gate, 0.0075) + sim_long_call(px["TLT"], early_brk_gated, 0.0075)
    )

    act_st, cl_t = np.full(n, 3, dtype=int), 0
    for i in range(200, n):
        if px["VIX"].iloc[i] >= 40.0:
            cl_t = 42
        if cl_t > 0:
            act_st[i] = 2
            cl_t -= 1
        elif qqq_b50[i] and (smh_b200[i] or hy_b50[i]):
            act_st[i] = 1
        else:
            act_st[i] = 3
    act_t1 = pd.Series(act_st, index=days).shift(1).fillna(3).astype(int)

    r_m2_etf = pd.Series(0.0, index=days)
    m1_m, m2_m, m3_m = (act_t1 == 1), (act_t1 == 2), (act_t1 == 3)
    r_m2_etf[m1_m] = 0.65 * rf_d[m1_m] + 0.20 * r_s["GLD"][m1_m] + 0.10 * r_s["REFL"][m1_m] + 0.05 * r_s["ANGL"][m1_m]
    r_m2_etf[m2_m] = 0.45 * rf_d[m2_m] + 0.20 * r_s["GLD"][m2_m] + 0.20 * r_s["GDX"][m2_m] + 0.15 * r_s["ANGL"][m2_m]
    r_m2_etf[m3_m] = 0.10 * rf_d[m3_m] + 0.15 * r_s["GLD"][m3_m] + 0.25 * r_s["ANGL"][m3_m] + 0.25 * r_s["IJR"][m3_m] + 0.25 * r_s["REFL"][m3_m]

    r_m2_off = (
        r_m2_etf + ovl_smh_4
        + sim_long_put(px["XLK"], early_brk_raw, 0.015, adaptive=False)
        + sim_long_put(px["XLI"], early_brk_raw, 0.015, adaptive=False)
        + sim_long_call(px["TLT"], early_brk_raw, 0.010)
    )

    live_act = int(act_st[-1])
    if live_act == 1:
        m2_live_raw = {"GLD": 0.20 * (raw_sig["GLD"] > 0), "REFL": 0.10 * (raw_sig["REFL"] > 0), "ANGL": 0.05 * (raw_sig["ANGL"] > 0)}
    elif live_act == 2:
        m2_live_raw = {"GLD": 0.20 * (raw_sig["GLD"] > 0), "GDX": 0.20 * (raw_sig["GDX"] > 0), "ANGL": 0.15 * (raw_sig["ANGL"] > 0)}
    else:
        m2_live_raw = {"ANGL": 0.25 * (raw_sig["ANGL"] > 0), "IJR": 0.25 * (raw_sig["IJR"] > 0), "REFL": 0.25 * (raw_sig["REFL"] > 0), "GLD": 0.15 * (raw_sig["GLD"] > 0)}

    # M5-ON
    if m5_trend_metals:
        r_gdx_m5, _ = sleeve_ret(s_gdx_tr.astype(float), px["GDX"])
        r_copx_m5, _ = sleeve_ret(s_copx_tr.astype(float), px["COPX"])
        m5_hard_r = 0.10 * r_gdx_m5 + 0.05 * r_s["SLV"] + 0.05 * r_s["BTC"] + 0.025 * r_copx_m5 + 0.025 * r_s["XLE"]
        m5_live_raw = {
            "GDX": 0.10 * s_gdx_tr[-1], "SLV": 0.05 * s_slv[-1], "BTC": 0.05 * s_btc[-1],
            "COPX": 0.025 * s_copx_tr[-1], "XLE": 0.025 * s_xle[-1],
            "QQQ": 0.05 * raw_sig["QQQ"], "ANGL": 0.05 * (raw_sig["ANGL"] > 0), "REFL": 0.05 * (raw_sig["REFL"] > 0),
        }
    else:
        m5_hard_r = 0.10 * ret["GDX"] + 0.05 * ret["SLV"] + 0.05 * ret["BTC"] + 0.025 * ret["COPX"] + 0.025 * ret["XLE"]
        m5_live_raw = {
            "GDX": 0.10, "SLV": 0.05, "BTC": 0.05, "COPX": 0.025, "XLE": 0.025,
            "QQQ": 0.05 * raw_sig["QQQ"], "ANGL": 0.05 * (raw_sig["ANGL"] > 0), "REFL": 0.05 * (raw_sig["REFL"] > 0),
        }

    g_igv = asset_reject_gate(px["IGV"])
    g_bizd = asset_reject_gate(px["BIZD_OPT"])
    g_hyg = asset_reject_gate(px["HYG"])
    g_xlk = asset_reject_gate(px["XLK"])
    g_xli = asset_reject_gate(px["XLI"])

    act1_m5 = (
        sim_long_put(px["XLK"], v22_top_gate, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["XLI"], v22_top_gate, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["IGV"], g_igv, 0.022, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["BIZD_OPT"], g_bizd, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["HYG"], g_hyg, 0.018, strike_pct=0.90, adaptive=False, min_iv=0.12)
        + sim_long_put(px["SPY"], v22_top_gate, 0.015, strike_pct=0.80, adaptive=False)
        + sim_long_call(px["TLT"], v22_top_gate, 0.030, strike_pct=1.08)
    )

    ovl_relay, last_r, bank = pd.Series(0.0, index=days), -100, 0.0
    for i in range(252, n - 130):
        bank = max(0.0, bank * 0.992 + max(0.0, float(act1_m5.iloc[i])))
        if bot_airpkt[i] and bank >= 0.02 and (i - last_r) >= 63:
            last_r = i
            relay_risk = min(0.15, 0.50 * bank)
            bank = 0.0
            e_i = i + 1
            for tkr in ["GDX", "COPX", "IJR"]:
                p_s = px[tkr]
                rv20 = (p_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(25.0).values
                S0, r0 = float(p_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.20, float(rv20[e_i]) / 100.0 * 1.05)
                K1 = S0 * 1.05
                debit = max(S0 * 0.005, bs_call(S0, K1, 126 / 252, r0, sig0) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(0.20, float(rv20[j]) / 100.0 * 1.05)
                    mtm = max(0.0, bs_call(float(p_s.iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) * 0.96)
                    if mtm >= 3.0 * debit or d == 105:
                        ovl_relay.iloc[j] += (relay_risk / 3.0) * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break

    r_m5_on = 0.60 * rf_d + m5_hard_r + 0.05 * r_s["QQQ"] + 0.05 * r_s["ANGL"] + 0.05 * r_s["REFL"] + ovl_smh_6 + ovl_csp_6 + ovl_ibs + act1_m5 + ovl_relay
    r_6040 = 0.60 * ret["SPY"] + 0.40 * ret["IEF"]

    # ==========================================================================
    # BUILD ALL-15 INDIVIDUAL SLEEVE AUDIT DICTIONARY (FOR TAB 4)
    # ==========================================================================
    def _mk_audit(num, key, title, group, rule_short, price_s, sma_win, ret_s, bh_s, exp_s, state_arr, diag_md, extra_events=None):
        st_held = pd.Series(state_arr, index=days).shift(1).fillna("OFF")
        return {
            "num": num,
            "key": key,
            "title": title,
            "group": group,
            "rule": rule_short,
            "price": price_s,
            "sma": price_s.rolling(sma_win).mean(),
            "sma_label": f"{sma_win}D SMA",
            "ret": ret_s,
            "bh_ret": bh_s,
            "exp": exp_s,
            "state_held": st_held,
            "live_state": str(state_arr[-1]),
            "live_exp": float(exp_s.iloc[-1]),
            "live_sig": float(raw_sig.get(key, 0.0)),
            "diag_md": diag_md,
            "extra_events": extra_events,
        }

    def _sma_line(p_s, win=200, buf=0.98):
        c_v = float(p_s.iloc[-1])
        s_v = float(p_s.rolling(win).mean().iloc[-1])
        return c_v, s_v, s_v * buf

    q_c, q_s200, q_ex = _sma_line(px["QQQ"])
    g_c, g_s200, g_ex = _sma_line(px["GLD"])
    z_c, z_s210, _ = _sma_line(px["ZROZ"], 210, 1.0)
    a_c, a_s200, a_ex = _sma_line(px["ANGL"])
    b_c, b_s200, b_ex = _sma_line(px["BIZD"])
    i_c, i_s200, i_ex = _sma_line(px["IWM"])
    d_c, d_s200, d_ex = _sma_line(px["DBC"])
    x_c, x_s200, x_ex = _sma_line(px["XME"])
    cp_c, cp_s200, cp_ex = _sma_line(px["COPX"])
    hg_c, hg_s200, hg_ex = _sma_line(px["HG"])
    gd_c, gd_s200, gd_ex = _sma_line(px["GDX"])
    sm_c, sm_s200, sm_ex = _sma_line(px["SMH"])
    bn_c, bn_s200, bn_ex = _sma_line(px["BNO"])
    xl_c, xl_s200, xl_ex = _sma_line(px["XLE"])
    sl_c, sl_s200, sl_ex = _sma_line(px["SLV"])
    bt_c, bt_s200, bt_ex = _sma_line(px["BTC"])

    sleeve_audits = [
        _mk_audit(
            1, "QQQ", "1. Equities — QQQ (200D + 2% Buf × v4.2 2_DIAL)", "Core Equities & Credit",
            "200D+2% Buf × v4.2 2_DIAL", px["QQQ"], 200, r_s["QQQ"], ret["QQQ"], w_s["QQQ"], st_qqq,
            f"{chk(q_200[-1])} **200D+2% Buf:** `${q_c:.2f}` (Re-Enter `>${q_s200:.2f}` | Exit `<${q_ex:.2f}`)  |  "
            f"{chk(not v42_gate_50[-1])} **v4.2 2_DIAL:** `{dial_mult[-1]*100:.0f}%` size (Score `{mkt_struct_pct[-1]:.1f}%`)",
        ),
        _mk_audit(
            2, "GLD", "2. Gold — GLD / GLDM (200D + 2% Buf)", "Metals & Energy",
            "200D+2% Buf", px["GLD"], 200, r_s["GLD"], ret["GLD"], w_s["GLD"], st_gld,
            f"{chk(g_200[-1])} **200D+2% Buf:** `${g_c:.2f}` (Re-Enter `>${g_s200:.2f}` | Exit `<${g_ex:.2f}`)",
        ),
        _mk_audit(
            3, "ZROZ", "3. Long Treasuries — ZROZ (210D SMA)", "Core Equities & Credit",
            "210D SMA", px["ZROZ"], 210, r_s["ZROZ"], ret["ZROZ"], w_s["ZROZ"], st_zroz,
            f"{chk(z_210[-1])} **210D SMA:** `${z_c:.2f}` vs `${z_s210:.2f}`",
        ),
        _mk_audit(
            4, "ANGL", "4. Fallen Angels — ANGL (200D + FIX1 + FastExit + OB12)", "Core Equities & Credit",
            "200D+FIX1+Fast+OB12", px["ANGL"], 200, r_s["ANGL"], ret["ANGL"], w_s["ANGL"], st_angl,
            f"{chk(a_200[-1])} **200D+Buf:** `${a_c:.2f}` (`>${a_s200:.2f}` / `<${a_ex:.2f}`)  |  "
            f"{chk(a_is_latch[-1])} **FIX1 Latch**  |  {chk(not a_fast[-1])} **FastExit Clear**  |  "
            f"{chk(not a_ob[-1])} **OB12 Clear** (`RV20 {a_rv20[-1]:.1f}%`, `RSI2 {a_r2[-1]:.0f}`)",
        ),
        _mk_audit(
            5, "BIZD", "5. Public BDCs — BIZD (HYG/IEF 50D + Self-200D + FIX2 + OB22)", "Core Equities & Credit",
            "HYG/IEF+Self200D+FIX2+OB22" if patch_bizd_denom else "HYG/IEF+FIX2+OB22",
            px["BIZD"], 200, r_s["BIZD"], ret["BIZD"], w_s["BIZD"], st_bizd,
            f"{chk(b_ratio_ok[-1])} **HYG/IEF > 50D**  |  {chk(b_self_200[-1])} **BIZD Self-200D:** `${b_c:.2f}` (`>${b_s200:.2f}` / `<${b_ex:.2f}`)  |  "
            f"{chk(b_is_latch[-1])} **FIX2 Latch**  |  {chk(not b_fast[-1])} **FastExit Clear**  |  {chk(not b_ob[-1])} **OB22 Clear** (`RV20 {b_rv20[-1]:.1f}%`)",
        ),
        _mk_audit(
            6, "IJR", "6. Small Caps — IJR (IWM 200D + FIX2 + OB28)", "Core Equities & Credit",
            "IWM 200D+FIX2+OB28", px["IJR"], 200, r_s["IJR"], ret["IJR"], w_s["IJR"], st_ijr,
            f"{chk(i_200[-1])} **IWM 200D+Buf:** `${i_c:.2f}` (`>${i_s200:.2f}` / `<${i_ex:.2f}`)  |  "
            f"{chk(i_is_latch[-1])} **FIX2 Latch**  |  {chk(not i_ob[-1])} **OB28 Clear** (`RV20 {i_rv20[-1]:.1f}%`, `RSI2 {i_r2[-1]:.0f}`)",
        ),
        _mk_audit(
            7, "DBC", f"7. Broad Commodities — DBC / PDBC ({'Self 200D+2% Buf' if decouple_dbc else 'REFL 50% via XME Gate'})", "Metals & Energy",
            "Self 200D+Buf" if decouple_dbc else "REFL 50% (XME Gate)", px["DBC"], 200, r_s["DBC"], ret["DBC"], w_s["DBC"], st_dbc,
            f"{chk(sig_dbc[-1] > 0)} **Signal ON**  |  **DBC Own 200D:** `${d_c:.2f}` vs `${d_s200:.2f}` (Exit `<${d_ex:.2f}`)  |  "
            f"Mode: `{'Decoupled Self-Trend' if decouple_dbc else 'Locked Row 5 (XME-Gated)'}`",
        ),
        _mk_audit(
            8, "XME", "8. Metals & Mining — XME (REFL 25%: 200D + FIX2 + OB38)", "Metals & Energy",
            "200D+FIX2+OB38", px["XME"], 200, r_s["XME"], ret["XME"], w_s["XME"], st_xme,
            f"{chk(x_200[-1])} **XME 200D+Buf:** `${x_c:.2f}` (`>${x_s200:.2f}` / `<${x_ex:.2f}`)  |  "
            f"{chk(x_is_latch[-1])} **FIX2 Latch**  |  {chk(not x_ob[-1])} **OB38 Clear** (`RV20 {x_rv20[-1]:.1f}%`, `RSI2 {x_r2[-1]:.0f}`)",
        ),
        _mk_audit(
            9, "COPX", "9. Copper Miners — COPX (REFL 25%: HG=F 200D + FIX2 × Cu/Oil 100D)", "Metals & Energy",
            "HG 200D+FIX2 × Cu/Oil", px["COPX"], 200, r_s["COPX"], ret["COPX"], w_s["COPX"], st_copx,
            f"{chk(hg_200[-1])} **HG=F Copper 200D+Buf:** `${hg_c:.2f}` vs `${hg_s200:.2f}`  |  "
            f"**COPX Spot:** `${cp_c:.2f}` (Own 200D `${cp_s200:.2f}`)  |  "
            f"{chk(cu_oil_ok[-1])} **Cu/Oil > 100D Margin Gate:** `{'100% Size' if cu_oil_ok[-1] else '50% Cap'}`",
        ),
        _mk_audit(
            10, "GDX", "10. Gold Miners Crisis Sniper — GDX (BNO ST3 OFF + VIX ≥ 32 Rollover)", "Metals & Energy",
            "BNO OFF + VIX>=32 Roll", px["GDX"], 200, r_s["GDX"], ret["GDX"], w_s["GDX"], st_gdx,
            f"{chk(not bno_st3[-1])} **BNO ST3 OFF (Margin Tailwind):** `{'BLOCKED (Oil ON)' if bno_st3[-1] else 'ARMED'}`  |  "
            f"{chk(vix_roll[-1])} **VIX ≥ 32 Rollover** (Spot VIX `{px['VIX'].iloc[-1]:.2f}`)  |  "
            f"**GDX Spot:** `${gd_c:.2f}` (Own 200D `${gd_s200:.2f}`)",
        ),
        _mk_audit(
            11, "SMH", "11. Semiconductors — SMH / SOXX (LT1 200D + Bear Call Spread Fires)", "Core Equities & Credit",
            "LT1 200D + Call Spreads", px["SMH"], 200, r_s["SMH"] + ovl_smh_4, ret["SMH"], w_s["SMH"], st_smh,
            f"{chk(smh_200[-1])} **LT1 200D+Buf:** `${sm_c:.2f}` (`>${sm_s200:.2f}` / `<${sm_ex:.2f}`)  |  "
            f"{chk(smh_diag['fire_now'])} **Bear Call Spread Fire:** `RSI2 {smh_diag['rsi2']:.1f}` | `VRP {chk(smh_diag['vrp_ok'])}` | `Contango {chk(smh_diag['contango_ok'])}`",
            extra_events=("Sell SMH Call Spread", smh_call_fires),
        ),
        _mk_audit(
            12, "BNO", "12. Brent Crude Oil Filter — BNO (ST3 2-of-3 Signal Gate)", "Metals & Energy",
            "ST3 2-of-3 (63d/200D/252d)", px["BNO"], 200, r_s["BNO"], ret["BNO"], w_s["BNO"], st_bno,
            f"{chk(bno_st3[-1])} **ST3 Active (`{int(bno_votes[-1])}/3` votes):** "
            f"{chk(bno_v1[-1])} `63d>0` | {chk(bno_v2[-1])} `200D+Buf` (`${bn_c:.2f}` vs `${bn_s200:.2f}`) | {chk(bno_v3[-1])} `252d>0`  |  "
            f"*(Signal Gate: blocks GDX Sniper when ON; K-1 ETF if held directly)*",
        ),
        _mk_audit(
            13, "XLE", "13. Energy Equities — XLE (M5-ON K-1-Free Energy: 200D + 2% Buf)", "M5-ON Hard Assets",
            "200D+2% Buf (1099-DIV)", px["XLE"], 200, r_s["XLE"], ret["XLE"], w_s["XLE"], np.where(s_xle, "ON", "OFF"),
            f"{chk(s_xle[-1])} **200D+2% Buf:** `${xl_c:.2f}` (Re-Enter `>${xl_s200:.2f}` | Exit `<${xl_ex:.2f}`)",
        ),
        _mk_audit(
            14, "SLV", "14. Silver — SLV (M5-ON Path C Metals: 200D + 2% Buf)", "M5-ON Hard Assets",
            "200D+2% Buf", px["SLV"], 200, r_s["SLV"], ret["SLV"], w_s["SLV"], np.where(s_slv, "ON", "OFF"),
            f"{chk(s_slv[-1])} **200D+2% Buf:** `${sl_c:.2f}` (Re-Enter `>${sl_s200:.2f}` | Exit `<${sl_ex:.2f}`)",
        ),
        _mk_audit(
            15, "BTC", "15. Bitcoin — BTC-USD (M5-ON Path C Liquidity: 200D + 2% Buf)", "M5-ON Hard Assets",
            "200D+2% Buf", px["BTC"], 200, r_s["BTC"], ret["BTC"], w_s["BTC"], np.where(s_btc, "ON", "OFF"),
            f"{chk(s_btc[-1])} **200D+2% Buf:** `${bt_c:,.0f}` (Re-Enter `>${bt_s200:,.0f}` | Exit `<${bt_ex:,.0f}`)",
        ),
    ]

    def expand_weights(raw_dict):
        out = {}
        for k, v in raw_dict.items():
            if v <= 1e-4:
                continue
            if k == "REFL":
                d_m, x_m, c_m = float(sig_dbc[-1]), float(sig_xme[-1]), float(sig_copx[-1])
                denom = max(0.50 * d_m + 0.25 * x_m + 0.25 * c_m, 1e-6)
                if d_m > 0:
                    out["DBC"] = out.get("DBC", 0.0) + v * (0.50 * d_m / denom)
                if x_m > 0:
                    out["XME"] = out.get("XME", 0.0) + v * (0.25 * x_m / denom)
                if c_m > 0:
                    out["COPX"] = out.get("COPX", 0.0) + v * (0.25 * c_m / denom)
            else:
                out[k] = out.get(k, 0.0) + v
        return out

    live_state = {
        "as_of": days[-1].strftime("%Y-%m-%d"),
        "next_session": (days[-1] + NYSE_BDAY).strftime("%Y-%m-%d"),
        "vix": float(px["VIX"].iloc[-1]),
        "vix3m": float(px["VIX3M"].iloc[-1]),
        "spy_rv20": float(spy_rv20[-1]),
        "vrp": float(vrp[-1]),
        "vix_ratio": float(vix_rat[-1]),
        "liq_4w": float(liq_4w.iloc[-1]) if not pd.isna(liq_4w.iloc[-1]) else np.nan,
        "anti_qe": bool(anti_qe[-1]),
        "v42_pct": float(mkt_struct_pct[-1]),
        "v42_armed": bool(v42_gate_50[-1]),
        "qqq_dial": float(dial_mult[-1]),
        "plumb_veto": bool(plumb_veto[-1]),
        "bear_spy": bool(bear_spy[-1]),
        "v22_top_fire": bool(v22_top_gate[-1]),
        "early_brk_raw": bool(early_brk_raw[-1]),
        "early_brk_gated": bool(early_brk_gated[-1]),
        "bot_vix_t1": bool(bot_vix_t1[-1]),
        "bot_airpkt": bool(bot_airpkt[-1]),
        "m2_act": live_act,
        "bno_st3_on": bool(bno_st3[-1]),
        "bno_votes": int(bno_votes[-1]),
        "cu_oil_ok": bool(cu_oil_ok[-1]),
        "smh_diag": smh_diag,
        "ibs": {"TLT": ibs_tlt, "IWM": ibs_iwm, "QQQ": ibs_qqq},
        "fault_lines": {
            "IGV":  {"fire": bool(g_igv[-1]),  "blw200": bool(px["IGV"].iloc[-1] < px["IGV"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["IGV"], 14).iloc[-1])},
            "BIZD": {"fire": bool(g_bizd[-1]), "blw200": bool(px["BIZD"].iloc[-1] < px["BIZD"].rolling(200).mean().iloc[-1]), "rsi14": float(calc_rsi(px["BIZD"], 14).iloc[-1])},
            "HYG":  {"fire": bool(g_hyg[-1]),  "blw200": bool(px["HYG"].iloc[-1] < px["HYG"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["HYG"], 14).iloc[-1])},
            "XLK":  {"fire": bool(g_xlk[-1]),  "blw200": bool(px["XLK"].iloc[-1] < px["XLK"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["XLK"], 14).iloc[-1])},
            "XLI":  {"fire": bool(g_xli[-1]),  "blw200": bool(px["XLI"].iloc[-1] < px["XLI"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["XLI"], 14).iloc[-1])},
        },
        "weights_expanded": {
            "M1-ON": expand_weights(m1_live_raw),
            "M1-PATCH": expand_weights(m1_live_raw),
            "M2-OFF": expand_weights(m2_live_raw),
            "M5-ON": expand_weights(m5_live_raw),
        },
        "raw_sig": raw_sig,
    }

    rets = {
        "M1-ON (Row 5 + v2.2)": r_m1_on,
        "M1-PATCH (50/50 Early-Break)": r_m1_patch,
        "M2-OFF (3-Act Early-Break)": r_m2_off,
        "M5-ON (High-Octane Relay)": r_m5_on,
        "60/40 SPY/IEF": r_6040,
        "SPY Buy & Hold": ret["SPY"],
    }
    return rets, rf_d, live_state, sleeve_audits


# ==============================================================================
# 5. 3-ACCOUNT TAX-SMART ORDER-TICKET ROUTER
# ==============================================================================
def build_3account_tickets(target_wt_map, live_px, acct1_cap, acct2_roth, acct3_opt,
                           tax_smart=True, roth_priority="BIZD",
                           cur_shares_a1=None, drift_band=5.0):
    total_cap = acct1_cap + acct2_roth + acct3_opt
    cur_shares_a1 = cur_shares_a1 or {}
    ticker_swap = {
        "GLD": "GLDM" if tax_smart else "GLD",
        "DBC": "PDBC" if tax_smart else "DBC",
        "SMH": "SOXX" if tax_smart else "SMH",
        "BTC": "BTC-USD",
    }

    roth_order = [roth_priority, "GDX", "BIZD", "ANGL"]
    seen = set()
    roth_order = [x for x in roth_order if not (x in seen or seen.add(x))]

    roth_alloc, taxable_alloc = {}, {}
    roth_rem = acct2_roth

    for key in roth_order:
        if key in target_wt_map and roth_rem > 250.0:
            desired = target_wt_map[key] * total_cap
            if key == "BIZD" and tax_smart:
                take = min(desired, roth_rem)
                if take > 0:
                    roth_alloc[key] = take
                    roth_rem -= take
            else:
                if desired <= roth_rem:
                    roth_alloc[key] = desired
                    roth_rem -= desired

    acct1_used = 0.0
    for key, wt in target_wt_map.items():
        if key in roth_alloc:
            continue
        if key == "BIZD" and tax_smart:
            continue
        dollars = wt * total_cap
        if dollars > 100.0:
            taxable_alloc[key] = dollars
            acct1_used += dollars

    has_a1_holdings = sum(cur_shares_a1.values()) > 0
    rows = []

    def add_row(account, sleeve_key, exec_tkr, dollars, note, check_drift=False):
        p = live_px.get(exec_tkr, live_px.get(sleeve_key, np.nan))
        tgt_sh = (dollars / p) if (p and not np.isnan(p) and p > 0) else 0.0
        tgt_w = (dollars / max(total_cap, 1.0)) * 100.0
        action = f"TARGET {tgt_sh:.1f} sh" if dollars > 0 else "—"
        if check_drift and has_a1_holdings and p and not np.isnan(p) and p > 0:
            cur_sh = cur_shares_a1.get(exec_tkr, 0.0)
            cur_w = (cur_sh * p / max(total_cap, 1.0)) * 100.0
            diff_w = tgt_w - cur_w
            delta_sh = tgt_sh - cur_sh
            state_flip = (cur_sh == 0.0 and tgt_sh > 0.0) or (cur_sh > 0.0 and tgt_sh == 0.0)
            if state_flip or abs(diff_w) >= drift_band:
                action = f"🟢 BUY {delta_sh:+.1f} sh" if delta_sh > 0 else f"🔴 SELL {delta_sh:+.1f} sh"
            else:
                action = f"⚪ HOLD (Drift {diff_w:+.1f}% < {drift_band:.1f}%)"

        rows.append({
            "Account": account,
            "Sleeve": sleeve_key,
            "Exec Ticker": exec_tkr,
            "Target $": f"${dollars:,.0f}",
            "Household %": f"{tgt_w:.1f}%",
            "Live Price": f"${p:,.2f}" if (p and not np.isnan(p)) else "—",
            "Est. Shares": round(tgt_sh, 1) if tgt_sh > 0 else 0,
            "Action (EOD)": action,
            "Tax / Firewall Note": note,
        })

    for k, d in sorted(taxable_alloc.items(), key=lambda x: -x[1]):
        tkr = ticker_swap.get(k, k)
        note = "HIFO | ±5% drift band"
        if k == "SMH" and tax_smart:
            note = "SOXX firewall (SMH spreads in Acct 3)"
        elif k == "DBC" and tax_smart:
            note = "PDBC avoids K-1 partnership tax"
        elif k == "GLD" and tax_smart:
            note = "GLDM 0.10% ER"
        add_row("Acct 1 (Main Taxable)", k, tkr, d, note, check_drift=True)

    acct1_cash = max(0.0, acct1_cap - acct1_used)
    add_row("Acct 1 (Main Taxable)", "CASH", "SGOV", acct1_cash, "~95% CA state-tax-exempt", check_drift=True)

    for k, d in roth_alloc.items():
        add_row("Acct 2 (Roth IRA)", k, k, d, "ZERO OVERLAP w/ Taxable (No Wash Sale)")
    if roth_rem > 10.0:
        add_row("Acct 2 (Roth IRA)", "CASH", "SGOV", roth_rem, "Idle Roth T-Bill yield")

    add_row("Acct 3 (Options Desk)", "COLLATERAL", "T-Bills / SGOV", acct3_opt, "Backs Sec. 1256 & Options Desk")
    return pd.DataFrame(rows), acct1_used, acct1_cap


# ==============================================================================
# 6. ALTAIR INTERACTIVE SIGNAL CHART BUILDERS (MATCHES PROD v2.4 STYLE)
# ==============================================================================
SIGNAL_STYLES = {
    "Enter Trend (ON)":      ("#22C55E", "triangle-up"),
    "Enter FIX Latch":       ("#A855F7", "diamond"),
    "Enter Crisis Sniper":   ("#A855F7", "diamond"),
    "v4.2 2_DIAL Scale":     ("#38BDF8", "triangle-down"),
    "Cu/Oil 50% Cap":        ("#38BDF8", "triangle-down"),
    "OB Vol-Cutter Exit":    ("#F59E0B", "triangle-down"),
    "FastExit (Shock/VIX)":  ("#FB7185", "square"),
    "Sell SMH Call Spread":  ("#FB7185", "triangle-down"),
    "Exit to Cash (SGOV)":   ("#EF4444", "circle"),
}

STATE_TO_SIGNAL = {
    "ON": "Enter Trend (ON)",
    "LATCH": "Enter FIX Latch",
    "SNIPER": "Enter Crisis Sniper",
    "DIAL": "v4.2 2_DIAL Scale",
    "HALF": "Cu/Oil 50% Cap",
    "OB": "OB Vol-Cutter Exit",
    "FAST": "FastExit (Shock/VIX)",
    "OFF": "Exit to Cash (SGOV)",
}


def build_sleeve_signal_chart(price_s: pd.Series, sma_s: pd.Series, state_s: pd.Series,
                              sma_label: str, use_log: bool = True, extra_events=None):
    df_p = pd.DataFrame({"Date": price_s.index, "Price": price_s.values, "SMA": sma_s.values})
    if use_log:
        df_p = df_p[df_p["Price"] > 0].copy()
        df_p.loc[df_p["SMA"] <= 0, "SMA"] = np.nan

    prev_st = state_s.shift(1)
    chg_mask = (state_s != prev_st)
    chg_mask.iloc[0] = False
    ev_rows = []
    for dt in state_s.index[chg_mask]:
        p_val = float(price_s.loc[dt])
        if use_log and p_val <= 0:
            continue
        ev_rows.append({
            "Date": dt,
            "Price": p_val,
            "Signal": STATE_TO_SIGNAL.get(str(state_s.loc[dt]), "Exit to Cash (SGOV)"),
        })

    if extra_events is not None:
        lbl_ex, mask_ex = extra_events
        mask_sub = mask_ex.reindex(price_s.index).fillna(False)
        for dt in price_s.index[mask_sub]:
            p_val = float(price_s.loc[dt])
            if use_log and p_val <= 0:
                continue
            ev_rows.append({"Date": dt, "Price": p_val, "Signal": lbl_ex})

    events_df = pd.DataFrame(ev_rows) if ev_rows else pd.DataFrame(columns=["Date", "Price", "Signal"])
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    base = alt.Chart(df_p).encode(x=alt.X("Date:T", title=None))

    price_line = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        y=alt.Y("Price:Q", scale=y_scale, title="Price ($)"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Price:Q", format=",.2f")],
    )
    sma_line = base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2, opacity=0.8).encode(
        y=alt.Y("SMA:Q", scale=y_scale),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SMA:Q", title=sma_label, format=",.2f")],
    )

    if events_df.empty:
        return (price_line + sma_line).properties(height=320).interactive()

    present = [k for k in SIGNAL_STYLES.keys() if k in set(events_df["Signal"])]
    colors = [SIGNAL_STYLES[k][0] for k in present]
    shapes = [SIGNAL_STYLES[k][1] for k in present]

    markers = (
        alt.Chart(events_df)
        .mark_point(filled=True, size=90, opacity=0.95, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x="Date:T",
            y=alt.Y("Price:Q", scale=y_scale),
            color=alt.Color("Signal:N", scale=alt.Scale(domain=present, range=colors), legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("Signal:N", scale=alt.Scale(domain=present, range=shapes), legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Signal:N"),
                alt.Tooltip("Price:Q", format=",.2f"),
            ],
        )
    )
    return (price_line + sma_line + markers).properties(height=340).interactive()


def build_multi_curve_chart(df_wide: pd.DataFrame, y_title: str, use_log: bool = False, height: int = 380):
    date_col = df_wide.index.name or "index"
    df_long = df_wide.reset_index().melt(id_vars=date_col, var_name="Portfolio", value_name="Value")
    if use_log:
        df_long = df_long[df_long["Value"] > 0]
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    return (
        alt.Chart(df_long)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X(f"{date_col}:T", title=None),
            y=alt.Y("Value:Q", scale=y_scale, title=y_title),
            color=alt.Color("Portfolio:N", legend=alt.Legend(orient="top", title=None, columns=3)),
            tooltip=[
                alt.Tooltip(f"{date_col}:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("Portfolio:N"),
                alt.Tooltip("Value:Q", format=",.2f"),
            ],
        )
        .properties(height=height)
        .interactive()
    )


# ==============================================================================
# 7. MAIN STANDALONE TAB RENDERER
# ==============================================================================
def render_fullstack_tab():
    with st.expander("Full-Stack & Crash Engine Mode, 3-Account Balances & Patch Controls", expanded=False):
        p1, p2, p3 = st.columns([1.6, 1.0, 1.0])
        mode = p1.selectbox(
            "Active Systematic Mode",
            [
                "Hybrid Blend (Custom M1 / M2 / M5)",
                "M1-ON (Row 5 + v2.2)",
                "M1-PATCH (50/50 Early-Break)",
                "M2-OFF (3-Act Early-Break)",
                "M5-ON (High-Octane Relay)",
            ],
            index=0,
            key="fs_mode",
        )
        recycle_cap = p2.slider("Row 5 Idle-Cash Recycle Cap", 1.0, 2.0, 1.5, 0.25, key="fs_rec_cap")
        drift_band = p3.slider("Acct 1 No-Trade Drift Band (%)", 0.0, 10.0, 5.0, 0.5, key="fs_drift")

        if mode.startswith("Hybrid"):
            b1, b2, b3 = st.columns(3)
            w_h_m1 = b1.slider("M1-ON (Row 5) %", 0, 100, 75, 5, key="fs_hm1")
            w_h_m2 = b2.slider("M2-OFF (3-Act) %", 0, 100, 0, 5, key="fs_hm2")
            w_h_m5 = b3.slider("M5-ON (Relay) %", 0, 100, 25, 5, key="fs_hm5")
            h_sum = max(w_h_m1 + w_h_m2 + w_h_m5, 1)
            hw_m1, hw_m2, hw_m5 = w_h_m1 / h_sum, w_h_m2 / h_sum, w_h_m5 / h_sum
            st.caption(f"Normalized Hybrid Blend: **{hw_m1*100:.0f}% M1-ON** / **{hw_m2*100:.0f}% M2-OFF** / **{hw_m5*100:.0f}% M5-ON**")
        else:
            hw_m1 = 1.0 if mode.startswith("M1") else 0.0
            hw_m2 = 1.0 if mode.startswith("M2") else 0.0
            hw_m5 = 1.0 if mode.startswith("M5") else 0.0

        st.markdown("**3-Account Household Balances ($)**")
        a1, a2, a3 = st.columns(3)
        acct1_cap = a1.number_input("Acct 1: Main Taxable (ETF-Only)", min_value=0, value=275000, step=5000, key="fs_a1")
        acct2_roth = a2.number_input("Acct 2: Roth IRA (Shelter)", min_value=0, value=15000, step=1000, key="fs_a2")
        acct3_opt = a3.number_input("Acct 3: Options & Collateral", min_value=0, value=85000, step=5000, key="fs_a3")
        total_cap = acct1_cap + acct2_roth + acct3_opt

        st.markdown("**Tax, Signal & Denominator-Trap Controls**")
        t1, t2, t3 = st.columns(3)
        tax_smart = t1.toggle("Tax-Smart Routing (GLDM/PDBC/SOXX + 1256)", value=True, key="fs_tax")
        has_futures = t2.toggle("Acct 3 Has Futures (/ZN, /MNQ, /M2K)", value=False, key="fs_fut")
        collat_type = t3.radio("Acct 3 Collateral", ["Direct T-Bills (~97% BP)", "SGOV (~70% BP)"], index=0, horizontal=True, key="fs_collat")

        f1, f2, f3 = st.columns(3)
        patch_bizd = f1.toggle("Patch BIZD Denominator Trap (Require Self-200D)", value=True, key="fs_bizd_patch")
        decouple_dbc = f2.toggle("Decouple DBC/PDBC from XME (Use Own 200D)", value=False, key="fs_dbc_dec")
        m5_trend_metals = f3.toggle("M5 Trend-Gate Hard Assets (XLE/SLV/BTC/GDX)", value=True, key="fs_m5_tr")

        st.markdown("**Optional: Account 1 Current Shares (for Buy/Sell deltas & ±5% Drift Band)**")
        a1_tickers = [
            "QQQ", "GLDM" if tax_smart else "GLD", "ZROZ", "ANGL", "IJR",
            "PDBC" if tax_smart else "DBC", "XME", "COPX", "SOXX" if tax_smart else "SMH",
            "XLE", "SLV", "SGOV",
        ]
        sh_cols = st.columns(6)
        cur_shares_a1 = {}
        for idx, tk in enumerate(a1_tickers):
            cur_shares_a1[tk] = sh_cols[idx % 6].number_input(f"{tk} Sh", min_value=0.0, value=0.0, step=1.0, format="%.1f", key=f"fs_sh_{tk}")

    st.header("Full-Stack Row 5 & Crash Engines — All-15 Sleeve Suite")
    st.caption(
        f"Household: ${total_cap:,.0f} (Acct 1: ${acct1_cap:,.0f} | Roth: ${acct2_roth:,.0f} [{acct2_roth/max(total_cap,1)*100:.1f}%] | "
        f"Acct 3 Options: ${acct3_opt:,.0f} [{acct3_opt/max(total_cap,1)*100:.1f}%])"
    )

    days, px, live_px, c_all, h_all, l_all, fred = load_fullstack_market_data()
    rets, rf_d, ls, sleeve_audits = run_fullstack_crash_engines(
        days, px, c_all, h_all, l_all, fred,
        recycle_cap=recycle_cap,
        m5_trend_metals=m5_trend_metals,
        patch_bizd_denom=patch_bizd,
        decouple_dbc=decouple_dbc,
    )

    if not fred["OK"]:
        st.warning("One or more FRED series timed out; Anti-QE / v4.2 credit signals defaulted safely.")

    if mode.startswith("Hybrid"):
        active_r = hw_m1 * rets["M1-ON (Row 5 + v2.2)"] + hw_m2 * rets["M2-OFF (3-Act Early-Break)"] + hw_m5 * rets["M5-ON (High-Octane Relay)"]
        active_lbl = f"Hybrid ({hw_m1*100:.0f}% M1 / {hw_m2*100:.0f}% M2 / {hw_m5*100:.0f}% M5)"
        w_blend = {}
        for k_mod, w_mod in [("M1-ON", hw_m1), ("M2-OFF", hw_m2), ("M5-ON", hw_m5)]:
            if w_mod > 0:
                for tkr, wt in ls["weights_expanded"][k_mod].items():
                    w_blend[tkr] = w_blend.get(tkr, 0.0) + wt * w_mod
        active_wts = w_blend
    else:
        active_r = rets[mode]
        active_lbl = mode
        key_map = "M1-ON" if mode.startswith("M1-ON") else ("M1-PATCH" if mode.startswith("M1-PATCH") else ("M2-OFF" if mode.startswith("M2") else "M5-ON"))
        active_wts = ls["weights_expanded"][key_map]

    # Global Kill-Switch Banner
    k1, k2, k3, k4, k5 = st.columns(5)
    liq_txt = f"{ls['liq_4w']:+.1f}B" if not np.isnan(ls["liq_4w"]) else "N/A"
    k1.metric("Anti-QE (<+$75B)", "PASS" if ls["anti_qe"] else "BLOCKED (QE)", f"4W Net Liq: {liq_txt}")
    k2.metric("v4.2 Structural Gate", "ARMED" if ls["v42_armed"] else "STANDBY", f"{ls['v42_pct']:.1f}% | QQQ Dial: {ls['qqq_dial']*100:.0f}%")
    k3.metric("Spot VIX / Regime", f"{ls['vix']:.2f}", f"Rat: {ls['vix_ratio']:.2f} | VRP: {ls['vrp']:+.1f}")
    k4.metric("Plumbing Veto", "VETO ACTIVE" if ls["plumb_veto"] else "CLEAR", "TLT & HYG <= -1%")
    k5.metric("3-Act State (M2-OFF)", f"ACT {ls['m2_act']}", "Early-Break" if ls["m2_act"] == 1 else ("Climax" if ls["m2_act"] == 2 else "Recovery"))

    tab_tkt, tab_opt, tab_m5, tab_aud, tab_bt, tab_ref = st.tabs([
        "1. 3-Account Order Tickets",
        "2. Acct 3 Options Desk",
        "3. M5 Fault-Line & Relay",
        "4. All-15 Sleeve Audits & Charts",
        "5. All-Model Backtest (2000+)",
        "6. Tax & Firewall Rules",
    ])

    # ==========================================================================
    # TAB 1: 3-ACCOUNT ORDER TICKETS + ALL 15 SLEEVE & FILTER STATES
    # ==========================================================================
    with tab_tkt:
        st.subheader(f"3-Account Target Allocation for {ls['next_session']} (Close: {ls['as_of']}) — {active_lbl}")
        roth_pref = "GDX" if mode.startswith("M2") else "BIZD"
        df_tickets, a1_used, a1_cap_val = build_3account_tickets(
            active_wts, live_px, acct1_cap, acct2_roth, acct3_opt,
            tax_smart=tax_smart, roth_priority=roth_pref,
            cur_shares_a1=cur_shares_a1, drift_band=drift_band,
        )
        if a1_used > a1_cap_val:
            st.error(f"Account 1 ETF demand (${a1_used:,.0f}) exceeds balance (${a1_cap_val:,.0f}) by ${a1_used - a1_cap_val:,.0f}.")
        st.dataframe(df_tickets, use_container_width=True, hide_index=True)

        st.markdown("#### Row 5 Core Sleeves (9)")
        c_row5 = st.columns(9)
        for idx, slv in enumerate(["QQQ", "GLD", "ZROZ", "ANGL", "BIZD", "IJR", "REFL", "GDX", "SMH"]):
            v = ls["raw_sig"][slv]
            c_row5[idx].metric(slv, f"{v*100:.0f}% ON" if v > 0 else "OFF")

        st.markdown("#### Unpacked REFL, Energy Filters & M5-ON Hard Assets (7)")
        c_sub = st.columns(7)
        for idx, slv in enumerate(["DBC", "XME", "COPX", "BNO", "XLE", "SLV", "BTC"]):
            v = ls["raw_sig"][slv]
            sub_lbl = "ON (Blocks GDX)" if (slv == "BNO" and v > 0) else ("OFF (GDX Armed)" if slv == "BNO" else (f"{v*100:.0f}% ON" if v > 0 else "OFF"))
            c_sub[idx].metric(slv, sub_lbl)

        g1, g2 = st.columns(2)
        g1.metric("BNO ST3 Oil Filter (GDX Gate)", "ON — Blocks GDX Sniper" if ls["bno_st3_on"] else "OFF — GDX Armed", f"{ls['bno_votes']} / 3 trend votes")
        g2.metric("Cu/Oil > 100D (COPX Margin)", "PASS (100% Size)" if ls["cu_oil_ok"] else "SQUEEZE (50% Cap)", "HG=F / BNO ratio")

    # ==========================================================================
    # TAB 2: ACCOUNT 3 OPTIONS DESK & COLLATERAL
    # ==========================================================================
    with tab_opt:
        st.subheader("Account 3 Live Options Signals & Collateral Adequacy")
        bp_mult = 0.97 if "T-Bills" in collat_type else 0.70
        acct3_bp = acct3_opt * bp_mult
        req_opt = (hw_m1 * 0.15 + hw_m2 * 0.12 + hw_m5 * 0.31) * total_cap / bp_mult

        o1, o2, o3 = st.columns(3)
        o1.metric("Account 3 Balance", f"${acct3_opt:,.0f}")
        o2.metric("Effective Buying Power", f"${acct3_bp:,.0f}", f"{bp_mult*100:.0f}% collateral factor")
        o3.metric("Recommended Min Acct 3", f"${req_opt:,.0f}", "ADEQUATE" if acct3_opt >= req_opt else f"SHORT ${req_opt - acct3_opt:,.0f}")

        st.divider()
        idx_tech = "XND (Sec. 1256)" if tax_smart else "XLK"
        idx_sp = "XSP / SPX (Sec. 1256)" if tax_smart else "SPY"
        bond_veh = "/ZN Futures Call (Sec. 1256)" if (tax_smart and has_futures) else "TLT 180-DTE Call"

        smh_d = ls["smh_diag"]
        smh_risk = (0.04 if ls["bear_spy"] else 0.02) * (hw_m1 + hw_m2) + (0.06 if ls["bear_spy"] else 0.03) * hw_m5
        smh_px = live_px.get("SMH", 0.0)
        if smh_d["fire_now"] and smh_risk > 0:
            st.success(f"**[ACTIVE] SMH 30-DTE Bear Call Spread:** Sell {smh_px*1.05:.1f} / Buy {smh_px*1.15:.1f} Calls | Max Risk: **${total_cap*smh_risk:,.0f}** ({smh_risk*100:.1f}%). Exit at 50% profit or 7 DTE.")
        else:
            st.info(f"**SMH Bear Call Spread: STANDBY** | RSI(2)={smh_d['rsi2']:.1f} (>=80) | VRP={chk(smh_d['vrp_ok'])} | Contango={chk(smh_d['contango_ok'])} | ResetBlock={smh_d['reset_block']}")

        put_style = "Outright 90% Put (3.0x Hard Exit)" if ls["vix"] <= 22.0 else ("95/75 Put Spread (2.5x Hard Exit)" if ls["vix"] <= 28.0 else "VIX > 28 (NO NEW LONG VOL)")
        act1_fire = ls["v22_top_fire"] or (mode.startswith("M1-PATCH") and ls["early_brk_gated"]) or (mode.startswith("M2") and ls["early_brk_raw"])
        put_budget = total_cap * (0.015 * (hw_m1 + hw_m2) + 0.018 * hw_m5)
        if act1_fire and ls["vix"] <= 28.0:
            st.error(f"**[ACTIVE] Act I Crash Convexity ({put_style}):** Deploy **${put_budget:,.0f}** each into **{idx_tech}** Puts, **XLI/{idx_sp}** Puts, and **{bond_veh}** (105% strike). Hard Exit: VIX >= 42, target hit, Anti-QE OFF, or 30 DTE.")
        else:
            st.info(f"**Act I Puts & Bond Calls: STANDBY** | Structure: {put_style} | v2.2 Top={chk(ls['v22_top_fire'])} | Early-Break(Gated)={chk(ls['early_brk_gated'])}")

        csp_risk = total_cap * (0.03 * hw_m1 + 0.06 * hw_m5)
        spy_px = live_px.get("SPY", 0.0)
        if ls["bot_vix_t1"] and (not ls["plumb_veto"]) and csp_risk > 0:
            st.success(f"**[ACTIVE] Act II {idx_sp} 30-DTE Put Credit Spread:** Sell ~{spy_px*0.95:.1f} / Buy ~{spy_px*0.85:.1f} (SPY-equiv) | Max Risk: **${csp_risk:,.0f}**. Exit at 50% profit or 7 DTE.")
        else:
            st.info(f"**Act II {idx_sp} Put Credit Spread: STANDBY** | Bot_VIX_T1={chk(ls['bot_vix_t1'])} | Plumbing Veto={'BLOCKED' if ls['plumb_veto'] else 'CLEAR'}")

        st.markdown("**Cross-Asset `Top_HighIBS` Mean-Reversion Scanner**")
        ibs_rows = []
        fut_map = {"TLT": "/ZN", "IWM": "/M2K", "QQQ": "/MNQ"}
        for tk, info in ls["ibs"].items():
            veh = fut_map[tk] if (tax_smart and has_futures) else f"{tk} Short / Put"
            ibs_rows.append({
                "Asset": tk,
                "Tax-Smart Vehicle": veh,
                "Signal": "ACTIVE SHORT" if info["active"] else "FLAT",
                "Below 200D": chk(info["below_200"]),
                "RSI(2) [>=90]": round(info["rsi2"], 1),
                "IBS [>=0.80]": round(info["ibs"], 2),
                "Target Notional ($)": f"${total_cap * (info['target_notional_pct'] / 100.0) * (hw_m1 + hw_m5):,.0f}",
            })
        st.dataframe(pd.DataFrame(ibs_rows), use_container_width=True, hide_index=True)

        with st.expander("Taxable Act I Gain -> 35% Tax-Escrow & Act III Relay Calculator"):
            realized_gain = st.number_input("Closed Taxable Act I Option Profit ($)", min_value=0, value=0, step=1000, key="fs_escrow_in")
            escrow = realized_gain * 0.35
            net_after_tax = realized_gain - escrow
            e1, e2, e3 = st.columns(3)
            e1.metric("Lock in T-Bill Tax Escrow (35%)", f"${escrow:,.0f}")
            e2.metric("Net After-Tax Profit", f"${net_after_tax:,.0f}")
            e3.metric("Max Safe Act III Relay (50% Net)", f"${net_after_tax * 0.50:,.0f}")

    # ==========================================================================
    # TAB 3: M5 FAULT-LINE SCANNER & RELAY RADAR
    # ==========================================================================
    with tab_m5:
        st.subheader("M5-ON Fault-Line Dispersion Scanner (IGV, BIZD, HYG, XLK, XLI)")
        fl_rows = []
        fl_wts = {"IGV": 0.022, "BIZD": 0.018, "HYG": 0.018, "XLK": 0.018, "XLI": 0.018}
        for tk, info in ls["fault_lines"].items():
            px_now = live_px.get(tk, np.nan)
            strike_pct = 0.90 if tk == "HYG" else 0.85
            budget = total_cap * fl_wts[tk] * (hw_m5 if hw_m5 > 0 else 0.25)
            fl_rows.append({
                "Fault-Line Ticker": tk,
                "Status": "🔥 FIRE 180-DTE PUT" if (info["fire"] and ls["vix"] <= 28.0) else "WATCH",
                "Below 200D": chk(info["blw200"]),
                "RSI(14)": round(info["rsi14"], 1),
                "Live Price": f"${px_now:,.2f}" if not np.isnan(px_now) else "—",
                "Target Strike": f"${px_now * strike_pct:,.1f} ({int(strike_pct*100)}%)" if not np.isnan(px_now) else "—",
                "Scaled Budget ($)": f"${budget:,.0f}",
            })
        st.dataframe(pd.DataFrame(fl_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Act I -> Act III LEAPS Relay Trigger (`Bot_AirPkt` + Plumbing Veto)")
        if ls["bot_airpkt"]:
            st.success("**RELAY ARMED (`Bot_AirPkt` ACTIVE & PLUMBING VETO CLEAR):** Monetize Act I puts, lock 35% into Tax Escrow, and roll 50% of net profits into 180-DTE 105% LEAPS calls.")
        else:
            st.info(f"**RELAY STANDBY:** Waiting for SPY >= -10% off 52W high + Bot_VIX_T1 rollover + Plumbing Veto clear (VIX/VIX3M: {ls['vix_ratio']:.2f}, VRP: {ls['vrp']:+.1f}).")

    # ==========================================================================
    # TAB 4: ALL-15 SLEEVE AUDITS & INTERACTIVE SIGNAL CHARTS (PROD v2.4 STYLE)
    # ==========================================================================
    with tab_aud:
        sc1, sc2 = st.columns([3, 1])
        zoom = sc1.radio(
            "Chart Window (scroll/drag on any chart to zoom further)",
            ["Last 2 Years", "2020–Present", "Real Era (2010–Present)", "Extended Proxy (2000–Present)"],
            index=1,
            horizontal=True,
            key="fs_aud_zoom",
        )
        use_log = sc2.checkbox("Log Price Scale", value=True, key="fs_aud_log")

        if zoom == "Last 2 Years":
            w_start = days[-min(504, len(days))]
        elif zoom == "2020–Present":
            w_start = pd.Timestamp("2020-01-01")
        elif zoom == "Real Era (2010–Present)":
            w_start = pd.Timestamp("2010-01-01")
        else:
            w_start = pd.Timestamp("2000-03-10")

        grp_filter = st.radio(
            "Filter Sleeves Displayed",
            ["All 15 Sleeves", "Core Equities & Credit (5)", "Metals & Energy (7)", "M5-ON Hard Assets (3)"],
            index=0,
            horizontal=True,
            key="fs_aud_grp",
        )

        # Master 15-Sleeve Audit Summary Table
        st.markdown(f"#### Master Audit Scorecard — All 15 Full-Stack Sleeves ({zoom})")
        sum_rows = []
        for sa in sleeve_audits:
            r_win = sa["ret"].loc[w_start:]
            bh_win = sa["bh_ret"].loc[w_start:]
            rf_win = rf_d.loc[w_start:]
            exp_win = sa["exp"].loc[w_start:]
            m_sys = calc_metrics(r_win, rf_win)
            m_bh = calc_metrics(bh_win, rf_win)
            yrs_w = max(len(r_win) / 252.0, 0.1)
            flips = int((sa["state_held"].loc[w_start:] != sa["state_held"].loc[w_start:].shift(1)).sum())
            sum_rows.append({
                "#": sa["num"],
                "Sleeve": sa["key"],
                "Live State": f"{sa['live_sig']*100:.0f}% ({sa['live_state']})" if sa["live_sig"] > 0 else f"OFF ({sa['live_state']})",
                "Sys CAGR%": round(m_sys["CAGR%"], 2),
                "B&H CAGR%": round(m_bh["CAGR%"], 2),
                "Sharpe": round(m_sys["Sharpe"], 2),
                "MaxDD%": round(m_sys["MaxDD%"], 2),
                "B&H MaxDD%": round(m_bh["MaxDD%"], 2),
                "Calmar": round(m_sys["Calmar"], 2),
                "In-Mkt%": round(exp_win.mean() * 100.0, 1),
                "Flips/Yr": round(flips / yrs_w, 1),
                "Rule Stack": sa["rule"],
            })
        st.dataframe(pd.DataFrame(sum_rows), use_container_width=True, hide_index=True)

        st.divider()
        # Individual Charts & Live Checklists for Every Sleeve
        for sa in sleeve_audits:
            if grp_filter != "All 15 Sleeves" and not grp_filter.startswith(sa["group"]):
                continue
            r_win = sa["ret"].loc[w_start:]
            rf_win = rf_d.loc[w_start:]
            m_sys = calc_metrics(r_win, rf_win)
            st.markdown(
                f"### {sa['title']} (`{m_sys['CAGR%']:.1f}%` CAGR | `{m_sys['Sharpe']:.2f}` Sharpe | `{m_sys['MaxDD%']:.1f}%` MaxDD)"
            )
            st.caption(sa["diag_md"])
            st.altair_chart(
                build_sleeve_signal_chart(
                    sa["price"].loc[w_start:],
                    sa["sma"].loc[w_start:],
                    sa["state_held"].loc[w_start:],
                    sma_label=sa["sma_label"],
                    use_log=use_log,
                    extra_events=sa["extra_events"],
                ),
                use_container_width=True,
            )

    # ==========================================================================
    # TAB 5: FULL ALL-MODEL BACKTEST AUDIT (2000–PRESENT)
    # ==========================================================================
    with tab_bt:
        bc1, bc2 = st.columns([3, 1])
        era_bt = bc1.radio(
            "Evaluation Window",
            ["2000-03-10 (Full 26Y: Dot-Com + GFC)", "2008-01-01 (GFC + Modern)", "2010-12-01 (Real ETF Era)", "2020-01-01 (Modern)"],
            index=0,
            horizontal=True,
            key="fs_bt_era",
        )
        use_log_bt = bc2.checkbox("Log Equity Scale", value=True, key="fs_log_bt")
        sdt_str = era_bt.split(" ")[0]

        comp_dict = dict(rets)
        if mode.startswith("Hybrid"):
            comp_dict[active_lbl] = active_r

        df_audit = pd.DataFrame({k: calc_metrics(v.loc[sdt_str:], rf_d.loc[sdt_str:]) for k, v in comp_dict.items()}).T
        st.dataframe(df_audit.round(2), use_container_width=True)

        eq_wide = pd.DataFrame({k: (1.0 + v.loc[sdt_str:].clip(lower=-0.95)).cumprod() * 10000.0 for k, v in comp_dict.items()})
        eq_wide.index.name = "Date"
        st.markdown(f"#### Growth of $10,000 ({sdt_str} to {ls['as_of']})")
        st.altair_chart(build_multi_curve_chart(eq_wide, "Portfolio Value ($)", use_log=use_log_bt, height=400), use_container_width=True)

        dd_wide = pd.DataFrame({k: (eq_wide[k] / eq_wide[k].cummax() - 1.0) * 100.0 for k in eq_wide.columns})
        dd_wide.index.name = "Date"
        st.markdown("#### Underwater Drawdown (%)")
        st.altair_chart(build_multi_curve_chart(dd_wide, "Drawdown (%)", use_log=False, height=300), use_container_width=True)

    # ==========================================================================
    # TAB 6: 3-ACCOUNT RULES & TAX PLAYBOOK
    # ==========================================================================
    with tab_ref:
        st.markdown("""
### 3-Account Architecture & Zero-Overlap Firewall
- **Account 1 (Main Taxable — Keep ETF-Only):** Holds trend sleeves (`QQQ`, `GLDM`, `ZROZ`, `ANGL`, `IJR`, `PDBC`, `XME`, `COPX`, `SOXX`, `XLE`, `SLV`) + excess `SGOV`. Enable **HIFO** tax lots, enforce a **`±5%` drift band**, and use non-identical wash-sale swap pairs (`IJR <-> VB`, `QQQ <-> VUG`, `ZROZ <-> EDV`, `ANGL <-> USHY`) if re-entering within 30 days.
- **Account 2 (`$15K` Roth IRA — 4%):** Shelters highest-tax-drag ETF (`BIZD` in `M1-ON`; `GDX` in `M2-OFF`). **Never** buy a ticker in the Roth within 30 days of selling that same ticker at a loss in Account 1 or Account 3.
- **Account 3 (Dedicated Options & Collateral):** Hold **Direct 0–3M T-Bills** (`~1%–3%` margin, auto 1099-INT CA-exempt) or **`SGOV`** (`~25%–30%` Reg-T margin, manually claim `~95.14%` CA Schedule CA exemption). Route index/rate trades to **Section 1256 (`60/40` federal rates, zero wash sales)**: `XSP`/`SPX`, `XND`, and `/ZN`/`/MNQ`/`/M2K`.
- **Denominator-Trap Protections Active:** `BIZD` requires its own `200D + 2% Buf` alongside `HYG/IEF > 50D`, and `M2-OFF` Act I triggers if either `HYG/IEF < 50D` or `BIZD < 50D`.
""")


# Backward-compatible aliases so any existing app.py import works untouched
_render_fullstack_crash_view = render_fullstack_tab
render_portfolio_engine_tab = render_fullstack_tab


if __name__ == "__main__":
    st.set_page_config(page_title="Full-Stack Row 5 & All-15 Sleeve Audit Suite", page_icon="📈", layout="wide")
    render_fullstack_tab()
