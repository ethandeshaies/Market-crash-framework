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
# 1. NYSE CALENDAR & EXACT PROD v2.5 / C4-ROTH / FULL-STACK SIGNAL PRIMITIVES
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


def _chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


def _calc_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0)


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


def _donchian_long(px_s: pd.Series, hi_win: int = 55, lo_win: int = 20, trend_filter=None) -> np.ndarray:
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


def _bull_rsi2_dip(px_s: pd.Series, tf: np.ndarray, rv20_arr: np.ndarray, max_rv: float = 60.0) -> np.ndarray:
    v, r2, s5 = px_s.values, _calc_rsi(px_s, 2).values, px_s.rolling(5).mean().values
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


def _build_latch(base_gate: np.ndarray, trig_arr: np.ndarray, inval_arr: np.ndarray):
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


def _stitch_ibs(c_all: pd.DataFrame, h_all: pd.DataFrame, l_all: pd.DataFrame,
                days: pd.DatetimeIndex, chain: list[str]) -> np.ndarray:
    out = pd.Series(np.nan, index=days)
    for t in chain:
        if t in c_all.columns and t in h_all.columns and t in l_all.columns:
            c, h, l = c_all[t].reindex(days), h_all[t].reindex(days), l_all[t].reindex(days)
            out = out.combine_first((c - l) / (h - l).replace(0, np.nan))
    return out.fillna(0.5).values


def _vol_ob_cutter(px_s: pd.Series, ibs_arr: np.ndarray, rv_thresh: float):
    r = px_s.pct_change(fill_method=None).fillna(0.0)
    rv20 = (r.rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
    r2, r14 = _calc_rsi(px_s, 2).values, _calc_rsi(px_s, 14).values
    v, s3 = px_s.values, px_s.rolling(3).mean().values
    out, f = np.zeros(len(px_s), dtype=bool), False
    for i in range(20, len(px_s)):
        trig = ((r2[i] >= 90.0) and (ibs_arr[i] >= 0.85)) or (r14[i] >= 80.0)
        if not f and trig and (rv20[i] >= rv_thresh):
            f = True
        elif f and (v[i] < s3[i]):
            f = False
        out[i] = f
    return out, rv20, r2, r14, ibs_arr


def _vol_os_cover(px_s: pd.Series, ibs_arr: np.ndarray, rv_thresh: float = 35.0):
    """SMH S7/S9 Oversold Exhaustion Cover: RV20 >= 35% & ([RSI2 <= 10 & IBS <= 0.15] OR RSI14 <= 25)."""
    r = px_s.pct_change(fill_method=None).fillna(0.0)
    rv20 = (r.rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
    r2, r14 = _calc_rsi(px_s, 2).values, _calc_rsi(px_s, 14).values
    v, s3 = px_s.values, px_s.rolling(3).mean().values
    out, f = np.zeros(len(px_s), dtype=bool), False
    for i in range(20, len(px_s)):
        trig = ((r2[i] <= 10.0) and (ibs_arr[i] <= 0.15)) or (r14[i] <= 25.0)
        if not f and trig and (rv20[i] >= rv_thresh):
            f = True
        elif f and (v[i] > s3[i]):
            f = False
        out[i] = f
    return out, rv20, r2, r14, ibs_arr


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


def _days_in_state(state_arr: np.ndarray) -> int:
    if len(state_arr) == 0:
        return 0
    cur = state_arr[-1]
    cnt = 0
    for i in range(len(state_arr) - 1, -1, -1):
        if state_arr[i] == cur:
            cnt += 1
        else:
            break
    return cnt


def _calc_metrics(ret_s: pd.Series, rf_s: pd.Series) -> dict:
    r = ret_s.dropna().clip(lower=-0.95)
    if len(r) < 20:
        return {"CAGR%": 0.0, "Vol%": 0.0, "Sharpe": 0.0, "MaxDD%": 0.0, "Calmar": 0.0}
    rf = rf_s.reindex(r.index).ffill().fillna(0.0)
    eq = (1.0 + r).cumprod()
    yrs = max(len(r) / 252.0, 0.1)
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -100.0
    vol = r.std(ddof=1) * np.sqrt(252) * 100.0
    ex = r - rf
    sh = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    cal = cagr / abs(dd) if dd < 0 else np.inf
    return {"CAGR%": cagr, "Vol%": vol, "Sharpe": sh, "MaxDD%": dd, "Calmar": cal}


# ==============================================================================
# 2. CACHED DATA & ALL-17 EXACT PROD v2.5 / C4-ROTH / FULL-STACK SIGNAL ENGINE
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner="Loading Full-Stack Asset Universe (1999–Present)...")
def load_and_eval_all_assets() -> dict:
    tanker_tkrs = ["FRO", "DHT", "TNK", "STNG", "ASC", "INSW"]
    refiner_tkrs = ["VLO", "MPC"]
    tkrs = sorted(set([
        "SPY", "QQQ", "QLD", "QID", "IWM", "IJR", "^RUT", "^NDX", "^GSPC",
        "SMH", "^SOX", "XLB", "XLE",
        "GLD", "GC=F", "GDX", "^XAU", "SLV", "SI=F",
        "ZROZ", "TLT", "VUSTX", "IEF", "VFITX", "ANGL", "HYG", "VWEHX", "BIZD",
        "XME", "DBC", "PDBC", "COPX", "FCX", "HG=F", "BNO", "USO", "CL=F",
        "USDU", "UUP", "DX-Y.NYB", "^FVX",
        "IBIT", "BITU", "BTC-USD", "^VIX", "^VIX3M", "^IRX",
    ] + tanker_tkrs + refiner_tkrs))

    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    def _fld(name: str) -> pd.DataFrame:
        out = raw[name].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[name]].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        return out.sort_index()

    c_all, h_all, l_all = _fld("Close"), _fld("High"), _fld("Low")
    days = c_all[["SPY", "QQQ", "^VIX"]].dropna().index
    n = len(days)
    align = lambda s: s.reindex(days).ffill()

    live_px = {t: float(c_all[t].dropna().iloc[-1]) for t in c_all.columns if not c_all[t].dropna().empty}
    rf_ann = align(c_all["^IRX"]).bfill().fillna(2.0).clip(lower=0.0) / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0

    # NYSE month-end calendar for exact GLD, ZROZ & TNKR schedules
    cal = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(2), freq=_NYSE_BDAY)
    rem_cal = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).cumcount(ascending=False) + 1
    rem_today = rem_cal.reindex(days, method="bfill").fillna(99).values
    rem_next = rem_cal.reindex(days + _NYSE_BDAY, method="bfill").fillna(99).values

    def stitch_r(chain: list[str]) -> pd.Series:
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        return r.fillna(0.0)

    def to_px(r_s: pd.Series, anchor_tkr: str) -> pd.Series:
        s = (1.0 + r_s.fillna(0.0)).cumprod() * 100.0
        p_end = live_px.get(anchor_tkr, np.nan)
        if pd.notna(p_end) and p_end > 0 and s.iloc[-1] > 0:
            s = s * (p_end / s.iloc[-1])
        return s

    def despike(tkr: str, max_dev: float = 0.12) -> pd.Series:
        s = c_all[tkr].reindex(days).ffill()
        return s.where((s / s.rolling(5, min_periods=1).median() - 1.0).abs() <= max_dev, np.nan).ffill().bfill()

    # Core return & price series (100% aligned to Prod v2.5 / C4-Roth / Full-Stack)
    r_spy = stitch_r(["SPY"])
    r_qqq = stitch_r(["QQQ", "^NDX"])
    r_qld = c_all["QLD"].reindex(days).pct_change(fill_method=None).combine_first(
        2.0 * r_qqq - rf_d - 0.0095 / 252.0
    ).clip(-0.95, 0.95).fillna(0.0)
    r_qid = c_all["QID"].reindex(days).pct_change(fill_method=None).combine_first(
        -2.0 * r_qqq + rf_d - 0.0140 / 252.0
    ).clip(-0.95, 0.95).fillna(0.0)
    r_gld = stitch_r(["GLD", "GC=F", "^XAU"])
    r_zroz = c_all["ZROZ"].reindex(days).pct_change(fill_method=None).combine_first(
        (rf_d + 1.55 * (c_all["TLT"].reindex(days).pct_change(fill_method=None) - rf_d)).combine_first(
            rf_d + 1.75 * (c_all["VUSTX"].reindex(days).pct_change(fill_method=None) - rf_d)
        )
    ).fillna(0.0)
    r_ief = stitch_r(["IEF", "VFITX"])
    r_hyg = stitch_r(["HYG", "VWEHX"])
    r_angl = stitch_r(["ANGL", "HYG", "VWEHX"])
    r_bizd = stitch_r(["BIZD", "HYG", "VWEHX"])
    r_iwm = stitch_r(["IWM", "^RUT"])
    r_ijr = stitch_r(["IJR", "IWM", "^RUT"])
    r_smh = stitch_r(["SMH", "^SOX"])
    r_xme, r_copx, r_gdx = stitch_r(["XME", "XLB"]), stitch_r(["COPX", "FCX"]), stitch_r(["GDX", "^XAU"])
    r_slv, r_xle = stitch_r(["SLV", "SI=F", "^XAU"]), stitch_r(["XLE"])
    r_hg = c_all["HG=F"].reindex(days).pct_change(fill_method=None).clip(-0.15, 0.15).combine_first(
        c_all["FCX"].reindex(days).pct_change(fill_method=None)
    ).fillna(0.0)
    r_bno = c_all["BNO"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["USO"].reindex(days).pct_change(fill_method=None)
    ).combine_first(
        c_all["CL=F"].reindex(days).pct_change(fill_method=None).clip(-0.30, 0.30) + rf_d - 0.0075 / 252.0
    ).combine_first(r_xle).fillna(0.0)
    r_pdbc = c_all["PDBC"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["DBC"].reindex(days).pct_change(fill_method=None)
    ).combine_first((r_bno + r_gld + r_hg) / 3.0).fillna(0.0)
    r_usdu = c_all["USDU"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["UUP"].reindex(days).pct_change(fill_method=None)
    ).combine_first(
        despike("DX-Y.NYB", 0.06).pct_change(fill_method=None).clip(-0.06, 0.06) + rf_d - 0.0075 / 252.0
    ).fillna(0.0)

    # Engine #17: Equal-Weight Blended Tankers (auto_adjust=True Total Return) & Refiners Proxy
    tk_valid_start = pd.Timestamp("2014-01-02")
    r_tk = pd.concat(
        [c_all[t].reindex(days).pct_change(fill_method=None) for t in tanker_tkrs if t in c_all.columns],
        axis=1,
    ).mean(axis=1).fillna(0.0)
    px_tk = (1.0 + r_tk).cumprod() * 100.0
    if tk_valid_start in px_tk.index:
        base_v = float(px_tk.loc[tk_valid_start])
        if base_v > 0:
            px_tk = px_tk * (100.0 / base_v)

    r_ref = pd.concat(
        [c_all[t].reindex(days).pct_change(fill_method=None) for t in refiner_tkrs if t in c_all.columns],
        axis=1,
    ).mean(axis=1).fillna(0.0)
    px_ref = (1.0 + r_ref).cumprod() * 100.0

    # BTC: live BTC-USD / IBIT & BITU (strictly 2015-07-15+ for signal validity)
    btc_raw = c_all["BTC-USD"].reindex(days).ffill() if "BTC-USD" in c_all.columns else pd.Series(np.nan, index=days)
    fb = btc_raw.first_valid_index()
    r_btc1 = (c_all["IBIT"].reindex(days).pct_change(fill_method=None) if "IBIT" in c_all.columns else pd.Series(np.nan, index=days)).combine_first(
        btc_raw.pct_change(fill_method=None)
    )
    if fb is not None:
        r_btc1.loc[fb] = 0.0
        r_btc1.loc[r_btc1.index < fb] = np.nan
    r_btc2 = (c_all["BITU"].reindex(days).pct_change(fill_method=None) if "BITU" in c_all.columns else pd.Series(np.nan, index=days)).combine_first(
        (2.0 * r_btc1 - rf_d - 0.0173 / 252.0).clip(lower=-0.95)
    )
    btc_valid_start = pd.Timestamp("2015-07-15")

    px = {
        "SPY":  align(c_all["SPY"]),
        "QQQ":  align(c_all["QQQ"]),
        "IWM":  to_px(r_iwm, "IWM"),
        "IJR":  to_px(r_ijr, "IJR"),
        "SMH":  to_px(r_smh, "SMH"),
        "GLD":  to_px(r_gld, "GLD"),
        "GDX":  to_px(r_gdx, "GDX"),
        "SLV":  to_px(r_slv, "SLV"),
        "ZROZ": to_px(r_zroz, "ZROZ"),
        "IEF":  to_px(r_ief, "IEF"),
        "HYG":  to_px(r_hyg, "HYG"),
        "ANGL": to_px(r_angl, "ANGL"),
        "BIZD": to_px(r_bizd, "BIZD"),
        "XME":  to_px(r_xme, "XME"),
        "PDBC": to_px(r_pdbc, "PDBC"),
        "COPX": to_px(r_copx, "COPX"),
        "HG":   to_px(r_hg, "HG=F"),
        "BNO":  to_px(r_bno, "BNO"),
        "XLE":  align(c_all["XLE"]),
        "TNKR": px_tk,
        "BTC":  btc_raw,
        "USDU": to_px(r_usdu, "USDU"),
        "VIX":  align(c_all["^VIX"]).bfill(),
        "VIX_H": align(h_all["^VIX"]).fillna(align(c_all["^VIX"])).bfill(),
        "VIX3M": align(c_all["^VIX3M"]).combine_first(align(c_all["^VIX"]).rolling(63, min_periods=20).mean().clip(lower=14.0) * 1.05).bfill(),
        "FVX":  despike("^FVX", 0.25),
    }

    # Shared Macro / Credit Primitives
    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)
    cr_dd63 = hyg_ief / hyg_ief.rolling(63).max() - 1.0
    cr_dd20_min = cr_dd63.rolling(20).min().fillna(0.0).values
    cr_h5 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False).values
    cr_h10 = (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False).values
    cred_weak_20 = (hyg_ief < hyg_ief.rolling(20).mean()).fillna(False).values
    hyg_ief_vs20_pct = float((hyg_ief.iloc[-1] / hyg_ief.rolling(20).mean().iloc[-1] - 1.0) * 100.0)
    cr_shock_5d = hyg_ief.pct_change(5).fillna(0.0).values
    cred_shock = (cr_shock_5d <= -0.025)
    vix_arr = px["VIX"].values
    spy_rv20 = (r_spy.rolling(20).std() * np.sqrt(252) * 100.0).fillna(15.0)
    vix_max10 = px["VIX"].rolling(10).max().fillna(0.0).values
    vix_lt_s5 = (px["VIX"] < px["VIX"].rolling(5).mean()).fillna(False).values
    vix_roll_32 = (vix_max10 >= 32.0) & vix_lt_s5

    # ==========================================================================
    # COMPUTE EXACT PROD v2.5 / C4-ROTH / FULL-STACK SIGNALS (DEPENDENCY ORDER)
    # ==========================================================================

    # --- 16. USDU (Dual MA + ^FVX > 75D x Weekly VT6 w/ 10% Deadband) ---
    fvx_s75 = px["FVX"].rolling(75).mean().values
    fvx_up = (px["FVX"].values > fvx_s75)
    us_s50, us_s200 = px["USDU"].rolling(50).mean().values, px["USDU"].rolling(200).mean().values
    us_dual = (us_s50 > us_s200) & (px["USDU"].values > us_s50)
    us_vt6 = _weekly_vt(r_usdu, 6.0, 0.25)
    sig_usdu = _apply_deadband(np.where(fvx_up & us_dual, 1.0, 0.0) * us_vt6, band=0.10)
    usdu_on = (sig_usdu > 0.01)
    st_usdu = np.where(~usdu_on, "OFF", np.where(sig_usdu < 0.99, "SCALED", "ON"))

    # --- 2. GLD (Prod v2.5 Monthly 2-of-3 x 15%/RV20 + [T3] 1.5x Mid-Month Brake) ---
    g_c, g_s210 = px["GLD"].values, px["GLD"].rolling(210).mean().values
    g_r126, g_r252 = px["GLD"].pct_change(126, fill_method=None).values, px["GLD"].pct_change(252, fill_method=None).values
    g_rv20 = (r_gld.rolling(20).std() * np.sqrt(252) * 100.0).values
    sig_gld, g_t3_eod = np.zeros(n), np.zeros(n, dtype=bool)
    cur_g, lg_rv, locked_g_vm = 0.0, 15.0, 1.0
    for i in range(251, n):
        if rem_today[i] == 1:
            vts = int(g_r126[i] > 0) + int(g_c[i] > g_s210[i]) + int(g_r252[i] > 0)
            rvp = g_rv20[i] if (g_rv20[i] > 0 and not np.isnan(g_rv20[i])) else 15.0
            lg_rv = rvp
            locked_g_vm = float(np.clip(15.0 / rvp, 0.25, 1.00))
            cur_g = (1.0 if vts >= 2 else 0.0) * locked_g_vm
        elif cur_g > 0.0 and (not np.isnan(g_rv20[i])) and (g_rv20[i] >= 1.5 * lg_rv):
            new_g = min(cur_g, float(np.clip(15.0 / g_rv20[i], 0.25, 1.00)))
            if new_g < cur_g - 1e-6:
                g_t3_eod[i] = True
            cur_g = new_g
        sig_gld[i] = cur_g
    st_gld = np.where(sig_gld <= 0.01, "OFF", np.where(g_t3_eod, "T3_TRIM", np.where(sig_gld < 0.99, "SCALED", "ON")))
    g_votes_now = int(g_r126[-1] > 0) + int(g_c[-1] > g_s210[-1]) + int(g_r252[-1] > 0)
    g_vm_preview = float(np.clip(15.0 / g_rv20[-1], 0.25, 1.00)) if (g_rv20[-1] > 0 and not np.isnan(g_rv20[-1])) else 1.0

    # --- 3. ZROZ (Prod v2.5 Monthly 210D x 15%/RV20 + [T3] + Last-5d + Vol-Gated IBS) ---
    z_c, z_s210, z_s3 = px["ZROZ"].values, px["ZROZ"].rolling(210).mean().values, px["ZROZ"].rolling(3).mean().values
    z_ibs = _stitch_ibs(c_all, h_all, l_all, days, ["ZROZ", "TLT"])
    z_rsi2 = _calc_rsi(px["ZROZ"], 2).values
    z_rv20 = (r_zroz.rolling(20).std() * np.sqrt(252) * 100.0).values
    z_anc_eod, z_t3_eod = np.zeros(n), np.zeros(n, dtype=bool)
    cur_z, lz_rv, locked_z_vm = 0.0, 15.0, 1.0
    for i in range(251, n):
        if rem_today[i] == 1 and not np.isnan(z_s210[i]):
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

    z_step_eod, z_dip_eod, so, db = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), False, False
    for i in range(251, n):
        if not np.isnan(z_rv20[i]):
            vok = z_rv20[i] >= 18.0
            if not so and vok and z_ibs[i] >= 0.85 and z_rsi2[i] >= 90.0:
                so = True
            elif so and z_c[i] < z_s3[i]:
                so = False
            if not db and vok and z_ibs[i] <= 0.15 and z_rsi2[i] <= 10.0:
                db = True
            elif db and z_ibs[i] > 0.75:
                db = False
        z_step_eod[i], z_dip_eod[i] = so, db

    z_last5_eod = rem_next <= 5
    sig_zroz = np.where(z_step_eod, 0.0, np.where(z_dip_eod, 1.0, np.where(z_last5_eod, 1.0, z_anc_eod)))
    st_zroz = np.where(
        z_step_eod, "OB_OUT",
        np.where(z_dip_eod, "DIP_BUY",
                 np.where(z_last5_eod, "LAST5",
                          np.where(z_anc_eod <= 0.01, "OFF",
                                   np.where(z_t3_eod, "T3_TRIM",
                                            np.where(z_anc_eod < 0.99, "SCALED", "ON"))))),
    )

    # --- 1. QQQ (Exact Prod v2.5 CleanStack) ---
    q_c = px["QQQ"].values
    q_sma3, q_sma50, q_sma200 = px["QQQ"].rolling(3).mean().values, px["QQQ"].rolling(50).mean().values, px["QQQ"].rolling(200).mean().values
    q_rsi2 = _calc_rsi(px["QQQ"], 2).values
    q_ibs = _stitch_ibs(c_all, h_all, l_all, days, ["QQQ", "^NDX"])
    q_v20 = (r_qqq.rolling(20).std() * np.sqrt(252)).fillna(0.18).values
    q_v10 = (r_qqq.rolling(10).std() * np.sqrt(252)).fillna(0.18).values
    q_spy5 = (px["QQQ"] / px["SPY"]).pct_change(5, fill_method=None).fillna(0.0).values
    is_opex = pd.Series((days.weekday == 4) & (days.day >= 15) & (days.day <= 21), index=days)
    post_opex = pd.Series(False, index=days)
    for k in range(1, 6):
        post_opex |= is_opex.shift(k, fill_value=False)

    sig_q_sh = (((q_spy5 > 0.020) & (q_rsi2 >= 90.0) & (q_ibs >= 0.70)) | (post_opex.values & (q_rsi2 >= 90.0) & (q_ibs >= 0.80)))
    vrp = px["VIX"] - spy_rv20
    vix_rat = px["VIX"] / px["VIX3M"].replace(0, np.nan)
    vix_wk = (px["VIX"] / px["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    vix_dn = (px["VIX"] < px["VIX"].shift(1)).fillna(False)
    arm_5d = ((vix_rat >= 1.05) & (vrp >= 10.0)).fillna(False).rolling(5).max().fillna(0).astype(bool)
    sig_bot_vix = ((arm_5d & (vix_dn | (vix_wk <= -5.0).fillna(False))) | ((vix_rat >= 1.10) & (vrp >= 8.0) & (vix_wk <= -8.0)).fillna(False)).values

    q_bull = _sma_buf_gate(px["QQQ"], 200, 0.98)
    br63 = (px["IWM"] / px["SPY"]).pct_change(63, fill_method=None).fillna(0.0).values
    v22_cash = np.where(np.isnan(q_sma50), False, q_c < q_sma50) & (br63 < -0.05)
    q_hvol = (q_v20 > 0.25) | (q_v10 > 0.25)

    q_short_eod, q_sh_hd, in_sh, hd = np.zeros(n, dtype=bool), np.zeros(n, dtype=int), False, 0
    for i in range(200, n):
        if not in_sh and sig_q_sh[i]:
            in_sh, hd = True, 0
        elif in_sh:
            hd += 1
            if q_c[i] < q_sma3[i] or hd >= 10:
                in_sh, hd = False, 0
        q_short_eod[i], q_sh_hd[i] = in_sh, hd

    q_bot_eod, q_bot_rem, rem_b = np.zeros(n, dtype=bool), np.zeros(n, dtype=int), 0
    for i in range(200, n):
        if rem_b > 0:
            rem_b -= 1
            if q_bull[i]:
                rem_b = 0
        if rem_b == 0 and (~q_bull[i]) and sig_bot_vix[i]:
            rem_b = 21
        q_bot_eod[i], q_bot_rem[i] = rem_b > 0, rem_b

    q_base = np.where(q_short_eod, -1, np.where(q_bull, np.where(v22_cash, 0, np.where(q_hvol, 1, 2)), np.where(q_bot_eod, 3, 0)))
    t2_active = (z_anc_eod <= 0.01) & usdu_on & cred_weak_20
    t2_fired = (q_base == 2) & t2_active
    q_state_eod = np.where(t2_fired, 1, q_base)

    q_ratio_200 = np.where(np.isnan(q_sma200) | (q_sma200 <= 0), np.nan, q_c / q_sma200)
    str_lat = _stretch_latch(q_ratio_200, 1.20, 1.16)
    str_fired = (q_state_eod == 2) & str_lat

    st_qqq = np.where(
        q_state_eod == -1, "SHORT_QID",
        np.where(q_state_eod == 2, np.where(str_fired, "2X_STRETCH", "2X_QLD"),
                 np.where(q_state_eod == 1, np.where(t2_fired, "1X_T2", "1X_VOL"),
                          np.where(q_state_eod == 3, "BOT_VIX",
                                   np.where(q_bull & v22_cash, "V22_CASH", "OFF")))),
    )
    sig_qqq = np.where(
        q_state_eod == -1, -1.0,
        np.where(q_state_eod == 2, np.where(str_fired, 1.23, 2.0),
                 np.where((q_state_eod == 1) | (q_state_eod == 3), 1.0, 0.0)),
    )
    q_st_h = np.roll(q_state_eod, 1); q_st_h[:252] = 0
    q_str_h = np.roll(str_fired, 1); q_str_h[:252] = False
    q_sw = ((np.diff(q_st_h, prepend=q_st_h[0]) != 0) & (q_st_h != 0)).astype(float)
    r_qqq_sys = pd.Series(
        np.where(
            q_st_h == 2,
            np.where(q_str_h, (40.0 / 65.0) * r_qld.values + (25.0 / 65.0) * rf_d.values, r_qld.values),
            np.where((q_st_h == 1) | (q_st_h == 3), r_qqq.values,
                     np.where(q_st_h == -1, 0.50 * r_qid.values + 0.50 * rf_d.values, rf_d.values)),
        ) - (q_sw * 10.0 / 10000.0),
        index=days,
    )

    # --- 4. ANGL (200D+2% + FIX1 + FastExit + OB12) ---
    a_200 = _sma_buf_gate(px["ANGL"], 200, 0.98)
    a_f1, a_lat = _build_latch(
        a_200,
        (cr_dd20_min <= -0.08) & cr_h5 & (px["ANGL"] > px["ANGL"].rolling(10).mean()).fillna(False).values,
        (px["ANGL"] < px["ANGL"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    a_fast = cred_shock | ((vix_arr >= 25.0) & (px["ANGL"] < px["ANGL"].rolling(20).mean()).fillna(False).values)
    a_ob, a_rv20, a_r2, a_r14, a_ibs = _vol_ob_cutter(px["ANGL"], _stitch_ibs(c_all, h_all, l_all, days, ["HYG"]), 12.0)
    sig_angl = np.where(a_fast | a_ob, 0.0, a_f1.astype(float))
    st_angl = np.where(a_fast & a_f1, "FAST", np.where(a_ob & a_f1, "OB", np.where(a_lat, "LATCH", np.where(a_f1, "ON", "OFF"))))

    # --- 5. BIZD (HYG/IEF>50D + Self 200D+2% + FIX2 + FastExit + OB22) ---
    b_rat_ok = (hyg_ief > hyg_ief.rolling(50).mean()).fillna(False).values
    b_200 = _sma_buf_gate(px["BIZD"], 200, 0.98)
    b_f2, b_lat = _build_latch(
        b_rat_ok & b_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["BIZD"] > px["BIZD"].rolling(20).mean()).fillna(False).values,
        (px["BIZD"] < px["BIZD"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    b_fast = cred_shock | ((vix_arr >= 25.0) & (px["BIZD"] < px["BIZD"].rolling(20).mean()).fillna(False).values)
    b_ob, b_rv20, b_r2, b_r14, b_ibs = _vol_ob_cutter(px["BIZD"], _stitch_ibs(c_all, h_all, l_all, days, ["HYG"]), 22.0)
    sig_bizd = np.where(b_fast | b_ob, 0.0, b_f2.astype(float))
    st_bizd = np.where(b_fast & b_f2, "FAST", np.where(b_ob & b_f2, "OB", np.where(b_lat, "LATCH", np.where(b_f2, "ON", "OFF"))))

    # --- 6. IJR (IWM 200D+2% + FIX2 + OB28) ---
    i_200 = _sma_buf_gate(px["IWM"], 200, 0.98)
    i_f2, i_lat = _build_latch(
        i_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["IWM"] > px["IWM"].rolling(20).mean()).fillna(False).values,
        (px["IWM"] < px["IWM"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    i_ob, i_rv20, i_r2, i_r14, i_ibs = _vol_ob_cutter(px["IWM"], _stitch_ibs(c_all, h_all, l_all, days, ["IWM", "^RUT"]), 28.0)
    sig_ijr = np.where(i_ob, 0.0, i_f2.astype(float))
    st_ijr = np.where(i_ob & i_f2, "OB", np.where(i_lat, "LATCH", np.where(i_f2, "ON", "OFF")))

    # --- 7. PDBC (Locked XME ISO2 Gate) & 8. XME (200D+2% + FIX2 + OB38) ---
    x_200 = _sma_buf_gate(px["XME"], 200, 0.98)
    x_f2, x_lat = _build_latch(
        x_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["XME"] > px["XME"].rolling(20).mean()).fillna(False).values,
        (px["XME"] < px["XME"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    x_ob, x_rv20, x_r2, x_r14, x_ibs = _vol_ob_cutter(px["XME"], _stitch_ibs(c_all, h_all, l_all, days, ["XME", "XLB"]), 38.0)
    sig_xme = np.where(x_ob, 0.0, x_f2.astype(float))
    st_xme = np.where(x_ob & x_f2, "OB", np.where(x_lat, "LATCH", np.where(x_f2, "ON", "OFF")))
    pdbc_own_200 = _sma_buf_gate(px["PDBC"], 200, 0.98)

    # --- 9. COPX (HG=F 200D+2% + FIX2 x Cu/Oil > 100D) ---
    hg_200 = _sma_buf_gate(px["HG"], 200, 0.98)
    hg_f2, hg_lat = _build_latch(
        hg_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["HG"] > px["HG"].rolling(20).mean()).fillna(False).values,
        (px["HG"] < px["HG"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    cu_oil = px["HG"] / px["BNO"].replace(0, np.nan)
    cu_oil_ok = (cu_oil > cu_oil.rolling(100).mean()).fillna(True).values
    sig_copx = hg_f2.astype(float) * np.where(cu_oil_ok, 1.0, 0.5)
    st_copx = np.where(~hg_f2, "OFF", np.where(~cu_oil_ok, "HALF", np.where(hg_lat, "LATCH", "ON")))

    # --- 10. GDX Crisis Sniper (BNO ST3 OFF + VIX >= 32 Rollover) ---
    bno_v1 = (px["BNO"].pct_change(63) > 0).fillna(False).values
    bno_v2 = _sma_buf_gate(px["BNO"], 200, 0.98)
    bno_v3 = (px["BNO"].pct_change(252) > 0).fillna(False).values
    bno_votes = bno_v1.astype(int) + bno_v2.astype(int) + bno_v3.astype(int)
    bno_st3 = (bno_votes >= 2)
    sig_gdx, g_on, g_days, b_strk = np.zeros(n, dtype=float), False, 0, 0
    for i in range(200, n):
        b_strk = b_strk + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_roll_32[i]:
            g_on, g_days = True, 0
        elif g_on:
            g_days += 1
            if b_strk >= 5 or g_days >= 378:
                g_on, g_days = False, 0
        sig_gdx[i] = 1.0 if g_on else 0.0
    st_gdx = np.where(sig_gdx > 0, "SNIPER", "OFF")

    # --- 11. SMH (FULL 3-LAYER STACK: LT1 Long + S7/S9 Direct Shorts + C2/C5 Bear Call Spreads) ---
    smh_lt1 = _sma_buf_gate(px["SMH"], 200, 0.98)
    spy_bear_200 = (px["SPY"] < px["SPY"].rolling(200).mean()).fillna(False).values
    smh_ibs_arr = _stitch_ibs(c_all, h_all, l_all, days, ["SMH", "^SOX"])
    smh_os_cov, smh_rv20, smh_r2, smh_r14, _ = _vol_os_cover(px["SMH"], smh_ibs_arr, rv_thresh=35.0)

    # Resetting 20-day panic cooldown (~28d effective — empirically validated)
    smh_vix_cool, cool_rem = np.zeros(n, dtype=bool), np.zeros(n, dtype=int)
    c_cnt = 0
    for i in range(n):
        if vix_roll_32[i]:
            c_cnt = 20
        if c_cnt > 0:
            smh_vix_cool[i] = True
            cool_rem[i] = c_cnt
            c_cnt -= 1

    smh_s7_on = (~smh_lt1) & (~smh_os_cov) & (~smh_vix_cool)
    smh_s9_on = smh_s7_on & spy_bear_200

    smh_vrp_ok = (vix_arr > spy_rv20.values)
    smh_contango_ok = (vix_arr < px["VIX3M"].values)
    smh_reset_blk = (
        ((px["SPY"] > px["SPY"].rolling(50).mean()).rolling(5).sum() == 5)
        & (px["BIZD"] > px["BIZD"].rolling(50).mean())
    ).fillna(False).values
    smh_c2_raw = (~smh_lt1) & (smh_r2 >= 80.0) & (~smh_vix_cool) & smh_vrp_ok & smh_contango_ok & (~smh_reset_blk)
    smh_c5_raw = smh_c2_raw & spy_bear_200

    smh_c2_events = np.zeros(n, dtype=bool)
    last_c2 = -999
    for i in range(252, n):
        if smh_c2_raw[i] and (i - last_c2) > 21:
            smh_c2_events[i] = True
            last_c2 = i
    smh_c2_ev_s = pd.Series(smh_c2_events, index=days).shift(1, fill_value=False).astype(bool)

    sig_smh = np.where(smh_lt1, 1.0, np.where(smh_s9_on, -1.0, np.where(smh_s7_on, -0.5, 0.0)))
    st_smh = np.where(
        smh_lt1, "LONG_LT1",
        np.where(smh_s9_on, "SHORT_S9",
                 np.where(smh_s7_on, "SHORT_S7",
                          np.where(smh_vix_cool, "VIX_COOL",
                                   np.where(smh_os_cov, "OS_COVER", "OFF")))),
    )
    w_smh_h = pd.Series(sig_smh, index=days).shift(1).fillna(0.0)
    sh_drag = w_smh_h.clip(upper=0.0).abs() * (0.0095 / 252.0)
    smh_slip = w_smh_h.diff().abs().fillna(0.0) * (6.0 / 10000.0)
    r_smh_sys = pd.Series(
        np.where(
            w_smh_h >= 0.0,
            w_smh_h * r_smh.values + (1.0 - w_smh_h) * rf_d.values,
            rf_d.values + w_smh_h * (r_smh.values - rf_d.values),
        ) - sh_drag.values - smh_slip.values,
        index=days,
    )

    # --- 12. BNO (C4-Roth Exact: 55H/20L Donchian Breakout Gated by > 200D SMA) ---
    bno_abv200 = (px["BNO"] > px["BNO"].rolling(200).mean()).fillna(False).values
    sig_bno = _donchian_long(px["BNO"], 55, 20, bno_abv200).astype(float)
    st_bno = np.where(sig_bno > 0, "ON", "OFF")
    bno_hi55 = float(px["BNO"].rolling(55).max().shift(1).iloc[-1])
    bno_lo20 = float(px["BNO"].rolling(20).min().shift(1).iloc[-1])

    # --- 13. XLE (UPGRADED: 200D+2% Buf + OB(35%) Parabolic Cutter, Strictly No FIX2) ---
    xle_200 = _sma_buf_gate(px["XLE"], 200, 0.98)
    xle_ob35, xle_rv20, xle_r2, xle_r14, xle_ibs = _vol_ob_cutter(px["XLE"], _stitch_ibs(c_all, h_all, l_all, days, ["XLE"]), 35.0)
    sig_xle = np.where(xle_ob35, 0.0, xle_200.astype(float))
    st_xle = np.where(xle_ob35 & xle_200, "OB", np.where(xle_200, "ON", "OFF"))

    # --- 14. SLV (RESTORED FULL STACK: 55H/20L Donchian (>200D) + OB(40%) Parabolic Cutter) ---
    slv_abv200 = (px["SLV"] > px["SLV"].rolling(200).mean()).fillna(False).values
    slv_don = _donchian_long(px["SLV"], 55, 20, slv_abv200)
    slv_ob40, slv_rv20, slv_r2, slv_r14, slv_ibs = _vol_ob_cutter(px["SLV"], _stitch_ibs(c_all, h_all, l_all, days, ["SLV", "SI=F"]), 40.0)
    sig_slv = np.where(slv_ob40, 0.0, slv_don.astype(float))
    st_slv = np.where(slv_ob40 & slv_don, "OB", np.where(slv_don, "ON", "OFF"))
    slv_hi55 = float(px["SLV"].rolling(55).max().shift(1).iloc[-1])
    slv_lo20 = float(px["SLV"].rolling(20).min().shift(1).iloc[-1])

    # --- 15. BTC (C4-Roth Exact: Multi-Speed Donchian + RSI(2) Dip + 2x BITU Calm Latch) ---
    btc_px_f = px["BTC"].fillna(0.0)
    rv20_btc = (r_btc1.rolling(20).std() * np.sqrt(252) * 100.0).fillna(60.0).values
    btc_abv50 = (btc_px_f > btc_px_f.rolling(50).mean()).fillna(False).values
    btc_abv100 = (btc_px_f > btc_px_f.rolling(100).mean()).fillna(False).values
    btc_d10 = _donchian_long(btc_px_f, 10, 5, btc_abv50)
    btc_d20 = _donchian_long(btc_px_f, 20, 10, btc_abv100)
    btc_d40 = _donchian_long(btc_px_f, 40, 20, btc_abv100)
    btc_mspd = (btc_d10.astype(float) + btc_d20.astype(float) + btc_d40.astype(float)) / 3.0
    btc_rsi_dip = _bull_rsi2_dip(btc_px_f, btc_abv100, rv20_btc, max_rv=60.0)
    btc_calm, c_on = np.zeros(n, dtype=bool), False
    for i in range(25, n):
        if not c_on and rv20_btc[i] <= 45.0:
            c_on = True
        elif c_on and rv20_btc[i] > 55.0:
            c_on = False
        btc_calm[i] = c_on
    btc_live = days >= btc_valid_start
    sig_btc = np.where(btc_live, np.maximum(np.where((btc_mspd >= 0.99) & btc_calm, 2.0, btc_mspd), btc_rsi_dip.astype(float)), 0.0)
    st_btc = np.where(
        sig_btc >= 1.99, "2X_CALM",
        np.where((sig_btc >= 0.99) & btc_rsi_dip & (btc_mspd < 0.99), "DIP_BUY",
                 np.where(sig_btc >= 0.99, "ON",
                          np.where(sig_btc > 0.01, "PARTIAL", "OFF"))),
    )
    w_btc_h = pd.Series(sig_btc, index=days).shift(1).fillna(0.0).clip(0.0, 2.0)
    a2_b, a1_b = np.maximum(w_btc_h - 1.0, 0.0), np.where(w_btc_h > 1.0, 2.0 - w_btc_h, w_btc_h)
    ac_b = (1.0 - a2_b - a1_b).clip(lower=0.0)
    c_btc = (pd.Series(a1_b, index=days).diff().abs().fillna(0.0) * 4.0 + pd.Series(a2_b, index=days).diff().abs().fillna(0.0) * 8.0) / 10000.0
    r_btc_sys = (a2_b * r_btc2.fillna(0.0)) + (a1_b * r_btc1.fillna(0.0)) + (ac_b * rf_d) - c_btc

    # --- 17. TNKR (IDEA 7 WINNER: Monthly 2-of-3 OR Refiners > 200D + 1.45/1.30 Stretch Trim) ---
    tk_c = px["TNKR"].values
    tk_s200 = px["TNKR"].rolling(200).mean().values
    tk_s210 = px["TNKR"].rolling(210).mean().values
    tk_r126 = px["TNKR"].pct_change(126, fill_method=None).values
    tk_r252 = px["TNKR"].pct_change(252, fill_method=None).values
    ref_s200 = px_ref.rolling(200).mean().values
    ref_on = (px_ref.values > ref_s200)

    tk_m_sig, cur_tk = np.zeros(n), 0.0
    for i in range(252, n):
        if rem_today[i] == 1:
            vts = int(tk_r126[i] > 0) + int(tk_c[i] > tk_s210[i]) + int(tk_r252[i] > 0)
            cur_tk = 1.0 if ((vts >= 2) or bool(ref_on[i])) else 0.0
        tk_m_sig[i] = cur_tk

    tk_rat200 = np.where(np.isnan(tk_s200) | (tk_s200 <= 0), np.nan, tk_c / tk_s200)
    tk_str_lat = _stretch_latch(tk_rat200, 1.45, 1.30)
    sig_tk = np.where(tk_str_lat, np.minimum(tk_m_sig, 0.50), tk_m_sig)
    st_tk = np.where(sig_tk <= 0.01, "OFF", np.where(tk_str_lat & (tk_m_sig > 0.01), "STRETCH_50", "ON"))
    tk_votes_now = int(tk_r126[-1] > 0) + int(tk_c[-1] > tk_s210[-1]) + int(tk_r252[-1] > 0)

    # ==========================================================================
    # PACKAGE ALL 17 ASSETS WITH EXACT % VS SMA, % TO FLIP & DAYS IN STATE
    # ==========================================================================
    def _p_lvl(s: pd.Series, win: int = 200, buf: float = 0.98):
        s_clean = s.dropna()
        c_v = float(s_clean.iloc[-1])
        sm_v = float(s_clean.rolling(win).mean().iloc[-1])
        return c_v, sm_v, sm_v * buf

    def _flip_pct(cur_px: float, tgt_px: float, prefix: str = "") -> str:
        if pd.isna(cur_px) or pd.isna(tgt_px) or cur_px <= 0:
            return "—"
        pct = (tgt_px / cur_px - 1.0) * 100.0
        return f"{prefix}{pct:+.1f}%"

    def _mk_asset(
        num, ticker, name, group, rule_tag, price_s, sma_win, sig_arr, state_arr,
        factors, flip_str, sys_ret_override=None, bh_ret_override=None,
        slip_bps=5.0, valid_from=None, extra_events=None,
    ):
        w_h = pd.Series(sig_arr, index=days).astype(float).shift(1).fillna(0.0)
        bh_r = bh_ret_override if bh_ret_override is not None else price_s.pct_change(fill_method=None).fillna(0.0)
        if sys_ret_override is not None:
            sys_r = sys_ret_override
        else:
            w_c = w_h.clip(0.0, 1.0)
            sys_r = (w_c * bh_r) + ((1.0 - w_c) * rf_d) - (w_c.diff().abs().fillna(0.0) * slip_bps / 10000.0)

        st_h = pd.Series(state_arr, index=days).shift(1).fillna("OFF")
        live_sig = float(sig_arr[-1])
        live_st = str(state_arr[-1])
        if live_sig <= -0.99:
            badge, rank = "🟣 SHORT (-1x)", 1
        elif live_sig < -0.01:
            badge, rank = "🟣 SHORT (-0.5x)", 1
        elif live_sig >= 1.50:
            badge, rank = "🟢 ON (2x)", 0
        elif live_sig >= 0.99:
            badge, rank = "🟢 ON", 0
        elif live_sig > 0.01:
            badge, rank = "🟡 PARTIAL", 2
        else:
            badge, rank = "🔴 OFF", 3

        sma_s = price_s.rolling(sma_win).mean()
        lp = float(price_s.dropna().iloc[-1])
        lsma = float(sma_s.dropna().iloc[-1]) if not sma_s.dropna().empty else np.nan
        vs_sma = ((lp / lsma - 1.0) * 100.0) if (pd.notna(lsma) and lsma > 0) else np.nan

        return {
            "num": num,
            "ticker": ticker,
            "name": name,
            "group": group,
            "rule_tag": rule_tag,
            "status_badge": badge,
            "sort_rank": rank,
            "live_sig": live_sig,
            "live_state": live_st,
            "days_in_state": _days_in_state(state_arr),
            "live_px": lp,
            "live_sma": lsma,
            "vs_sma_pct": vs_sma,
            "flip_str": flip_str,
            "sma_label": f"{sma_win}D SMA",
            "factors": factors,
            "price": price_s,
            "sma": sma_s,
            "sys_ret": sys_r,
            "bh_ret": bh_r,
            "exp": w_h.abs().clip(upper=2.0),
            "state_held": st_h,
            "valid_from": valid_from or pd.Timestamp("2000-03-10"),
            "extra_events": extra_events,
        }

    q_c0, q_s200, q_ex = _p_lvl(px["QQQ"])
    g_c0, g_s210_v, _ = _p_lvl(px["GLD"], 210, 1.0)
    z_c0, z_s210_v, _ = _p_lvl(px["ZROZ"], 210, 1.0)
    a_c0, a_s200, a_ex = _p_lvl(px["ANGL"])
    b_c0, b_s200, b_ex = _p_lvl(px["BIZD"])
    iw_c0, iw_s200, iw_ex = _p_lvl(px["IWM"])
    x_c0, x_s200, x_ex = _p_lvl(px["XME"])
    pb_c0, pb_s200, pb_ex = _p_lvl(px["PDBC"])
    hg_c0, hg_s200, hg_ex = _p_lvl(px["HG"])
    sm_c0, sm_s200, sm_ex = _p_lvl(px["SMH"])
    bn_c0, bn_s200, _ = _p_lvl(px["BNO"])
    xl_c0, xl_s200, xl_ex = _p_lvl(px["XLE"])
    sl_c0, sl_s200, _ = _p_lvl(px["SLV"])
    tk_c0, tk_s210_v, _ = _p_lvl(px["TNKR"], 210, 1.0)
    bt_clean = px["BTC"].dropna()
    bt_c0, bt_s100, _ = _p_lvl(bt_clean, 100, 1.0)
    bt_s50 = float(bt_clean.rolling(50).mean().iloc[-1])
    bt_hi10 = float(bt_clean.rolling(10).max().shift(1).iloc[-1])
    bt_hi20 = float(bt_clean.rolling(20).max().shift(1).iloc[-1])
    bt_hi40 = float(bt_clean.rolling(40).max().shift(1).iloc[-1])
    bt_lo5 = float(bt_clean.rolling(5).min().shift(1).iloc[-1])
    bt_lo10 = float(bt_clean.rolling(10).min().shift(1).iloc[-1])
    bt_lo20 = float(bt_clean.rolling(20).min().shift(1).iloc[-1])
    us_c0 = float(px["USDU"].iloc[-1])

    hy_r_now = float(hyg_ief.iloc[-1])
    hy_s50_now = float(hyg_ief.rolling(50).mean().iloc[-1])
    cu_oil_now = float(cu_oil.iloc[-1])
    cu_oil_s100 = float(cu_oil.rolling(100).mean().iloc[-1])
    ref_vs200_pct = float((px_ref.iloc[-1] / ref_s200[-1] - 1.0) * 100.0) if ref_s200[-1] > 0 else 0.0

    # Clean Flip Strings
    q_flip = _flip_pct(q_c0, q_ex if q_bull[-1] else q_s200, "200D ")
    g_flip = f"M-End({int(rem_today[-1])}d) | {_flip_pct(g_c0, g_s210_v, '210D ')}"
    z_flip = (
        f"L5 Active ({int(rem_next[-1])}d)"
        if z_last5_eod[-1]
        else f"{_flip_pct(z_c0, z_s210_v, '210D ')} | L5 in {max(1, int(rem_next[-1]) - 5)}d"
    )
    if sig_bno[-1] > 0:
        bno_flip = _flip_pct(bn_c0, bno_lo20, "20L ")
    else:
        bno_flip = _flip_pct(bn_c0, bno_hi55, "55H ") if bno_hi55 >= bn_s200 else _flip_pct(bn_c0, bn_s200, "200D ")
    if sig_slv[-1] > 0:
        slv_flip = _flip_pct(sl_c0, slv_lo20, "20L ")
    else:
        slv_flip = _flip_pct(sl_c0, slv_hi55, "55H ") if slv_hi55 >= sl_s200 else _flip_pct(sl_c0, sl_s200, "200D ")
    if sig_btc[-1] > 0.01:
        active_lo = bt_lo5 if btc_d10[-1] else (bt_lo10 if btc_d20[-1] else bt_lo20)
        btc_flip = _flip_pct(bt_c0, active_lo, "Stop ")
    else:
        btc_flip = _flip_pct(bt_c0, bt_s50, "50D ") if bt_s50 >= bt_hi10 else _flip_pct(bt_c0, bt_hi10, "10H ")
    gdx_flip = f"{378 - g_days}d left" if sig_gdx[-1] > 0 else ("VIX≥32" if not bno_st3[-1] else "BNO OFF")
    usdu_flip = _flip_pct(us_c0, us_s50[-1], "50D ")
    tk_flip = f"M-End({int(rem_today[-1])}d) | {_flip_pct(tk_c0, tk_s210_v, '210D ')}"

    smh_c_lbl = "C5 FIRE (Dual Bear)" if smh_c5_raw[-1] else ("C2 FIRE (Sector Bear)" if smh_c2_raw[-1] else "Standby")

    assets = [
        _mk_asset(
            1, "QQQ", "Nasdaq-100 (Prod v2.5 CleanStack)", "Equities & Credit",
            "200D+2% + v2.2 + RV10/20 + [T2] + Stretch + QID + BotVIX",
            px["QQQ"], 200, sig_qqq, st_qqq, [
                (q_bull[-1], f"200D+2% Buf: `${q_c0:.2f}` (Enter `>${q_s200:.2f}` | Exit `<${q_ex:.2f}`)"),
                (max(q_v10[-1], q_v20[-1]) <= 0.25, f"Calm Vol (`≤25%` for 2x QLD): `RV10 {q_v10[-1]*100:.1f}%` | `RV20 {q_v20[-1]*100:.1f}%`"),
                (not v22_cash[-1], f"v2.2 Breadth Clear (`QQQ < 50D` `${q_sma50[-1]:.2f}` & `IWM/SPY 63d {br63[-1]*100:+.1f}%` < -5%)"),
                (not t2_active[-1], f"[T2-Credit] Clear (`ZROZ Anc {z_anc_eod[-1]*100:.0f}%` | `USDU {'ON' if usdu_on[-1] else 'OFF'}` | `HYG/IEF {hyg_ief_vs20_pct:+.2f}%`)"),
                (not str_fired[-1], f"Stretch Trim (`>1.20/≤1.16 → 40% Cap`): `Px/200D = {q_ratio_200[-1]:.3f}x`"),
                (q_short_eod[-1], f"State -1 `50% QID` Short (`{int(q_sh_hd[-1])}/10d`): `RSI2 {q_rsi2[-1]:.0f}` | `IBS {q_ibs[-1]:.2f}` | `Q/S 5d {q_spy5[-1]*100:+.1f}%` | Post-OpEx {_chk(post_opex.iloc[-1])}"),
                (q_bot_eod[-1], f"Bot_VIX_T1 Climax Bounce (`{int(q_bot_rem[-1])}d` rem): `VIX/3M {float(vix_rat.iloc[-1]):.2f}` | `VRP {float(vrp.iloc[-1]):+.1f}`"),
            ],
            flip_str=q_flip, sys_ret_override=r_qqq_sys, bh_ret_override=r_qqq,
        ),
        _mk_asset(
            2, "GLD", "Gold Bullion (Prod v2.5 Monthly)", "Metals & Energy",
            "Monthly 2-of-3 × 15%/RV20 + [T3] 1.5× Brake",
            px["GLD"], 210, sig_gld, st_gld, [
                (rem_today[-1] == 1, f"Month-End Eval Day (`{int(rem_today[-1])}` NYSE trading day(s) left)"),
                (g_votes_now >= 2, f"Binary 2-of-3 Votes (`{g_votes_now}/3`): `6M {g_r126[-1]*100:+.1f}%` | `>210D` {_chk(g_c0 > g_s210_v)} | `12M {g_r252[-1]*100:+.1f}%`"),
                (sig_gld[-1] > 0.01, f"Locked Vol_Mult: `{locked_g_vm:.2f}x` (Active Exp `{sig_gld[-1]*100:.0f}%` | Spot `RV20 {g_rv20[-1]:.1f}%` → Preview `{g_vm_preview:.2f}x`)"),
                (not g_t3_eod[-1], f"[T3] Mid-Month 1.5× Vol Brake Clear (`Spot {g_rv20[-1]:.1f}%` vs `1.5× Locked {1.5*lg_rv:.1f}%`)"),
            ],
            flip_str=g_flip, bh_ret_override=r_gld, slip_bps=3.0,
        ),
        _mk_asset(
            3, "ZROZ", "Long Zero-Coupon Treasuries (Prod v2.5)", "Equities & Credit",
            "Monthly 210D × 15%/RV20 + [T3] + Last-5d + Z_IBS",
            px["ZROZ"], 210, sig_zroz, st_zroz, [
                (z_anc_eod[-1] > 0.01, f"Monthly 210D Anchor: `${z_c0:.2f}` vs `${z_s210_v:.2f}` × `{locked_z_vm:.2f}x` (Active `{z_anc_eod[-1]*100:.0f}%` | `[T3]` {_chk(z_t3_eod[-1])})"),
                (z_last5_eod[-1], f"Last-5 NYSE Days Flow (`Next rem: {int(rem_next[-1])}d`)"),
                (z_rv20[-1] >= 18.0, f"Z_IBS Vol Gate Armed (`RV20 {z_rv20[-1]:.1f}%` ≥ 18.0%)"),
                (not z_step_eod[-1], f"OB Step-Out Clear (`IBS {z_ibs[-1]:.2f}` ≥ 0.85 & `RSI2 {z_rsi2[-1]:.0f}` ≥ 90 | Exit `<3D` `${z_s3[-1]:.2f}`)"),
                (z_dip_eod[-1], f"OS Dip-Buy Active (`IBS {z_ibs[-1]:.2f}` ≤ 0.15 & `RSI2 {z_rsi2[-1]:.0f}` ≤ 10 | Exit `IBS > 0.75`)"),
            ],
            flip_str=z_flip, bh_ret_override=r_zroz, slip_bps=10.0,
        ),
        _mk_asset(
            4, "ANGL", "Fallen Angel High-Yield Bonds", "Equities & Credit",
            "200D+2% + FIX1 + FastExit + OB12",
            px["ANGL"], 200, sig_angl, st_angl, [
                (a_200[-1], f"200D+2% Buf: `${a_c0:.2f}` (Enter `>${a_s200:.2f}` | Exit `<${a_ex:.2f}`)"),
                (a_lat[-1], f"FIX1 Latch (`HYG/IEF 63d DD {cr_dd20_min[-1]*100:.1f}%` ≤ -8% + 5D Heal {_chk(cr_h5[-1])})"),
                (not a_fast[-1], f"FastExit Clear (`5d Credit {cr_shock_5d[-1]*100:+.1f}%` & `VIX {vix_arr[-1]:.1f}`)"),
                (not a_ob[-1], f"OB12 Vol-Cutter Clear (`RV20 {a_rv20[-1]:.1f}%` vs `12%` | `RSI2 {a_r2[-1]:.0f}` | `RSI14 {a_r14[-1]:.0f}` | `IBS {a_ibs[-1]:.2f}`)"),
            ],
            flip_str=_flip_pct(a_c0, a_ex if a_200[-1] else a_s200), bh_ret_override=r_angl,
        ),
        _mk_asset(
            5, "BIZD", "Public BDCs (Private Credit)", "Equities & Credit",
            "HYG/IEF>50D + Self 200D+2% + FIX2 + Fast + OB22",
            px["BIZD"], 200, sig_bizd, st_bizd, [
                (b_rat_ok[-1], f"HYG/IEF > 50D SMA (`{hy_r_now:.3f}` vs `{hy_s50_now:.3f}`)"),
                (b_200[-1], f"Self 200D+2% Buf: `${b_c0:.2f}` (Enter `>${b_s200:.2f}` | Exit `<${b_ex:.2f}`)"),
                (b_lat[-1], f"FIX2 Latch (`HYG/IEF 63d DD {cr_dd20_min[-1]*100:.1f}%` ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
                (not b_fast[-1], f"FastExit Clear (`5d Credit {cr_shock_5d[-1]*100:+.1f}%` & `VIX {vix_arr[-1]:.1f}`)"),
                (not b_ob[-1], f"OB22 Vol-Cutter Clear (`RV20 {b_rv20[-1]:.1f}%` vs `22%` | `RSI2 {b_r2[-1]:.0f}` | `RSI14 {b_r14[-1]:.0f}`)"),
            ],
            flip_str=_flip_pct(b_c0, b_ex if b_200[-1] else b_s200), bh_ret_override=r_bizd,
        ),
        _mk_asset(
            6, "IJR", "U.S. Small Caps (IWM-Gated)", "Equities & Credit",
            "IWM 200D+2% + FIX2 + OB28",
            px["IJR"], 200, sig_ijr, st_ijr, [
                (i_200[-1], f"IWM 200D+2% Buf: `${iw_c0:.2f}` (Enter `>${iw_s200:.2f}` | Exit `<${iw_ex:.2f}`)"),
                (i_lat[-1], f"FIX2 Latch (`HYG/IEF 63d DD {cr_dd20_min[-1]*100:.1f}%` ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
                (not i_ob[-1], f"OB28 Vol-Cutter Clear (`RV20 {i_rv20[-1]:.1f}%` vs `28%` | `RSI2 {i_r2[-1]:.0f}` | `RSI14 {i_r14[-1]:.0f}`)"),
            ],
            flip_str=_flip_pct(iw_c0, iw_ex if i_200[-1] else iw_s200, "IWM "), bh_ret_override=r_ijr,
        ),
        _mk_asset(
            7, "PDBC", "Broad Commodities (REFL 50% — Locked XME ISO2)", "Metals & Energy",
            "Locked XME ISO2 Gate (200D+2% + FIX2 + OB38)",
            px["PDBC"], 200, sig_xme, st_xme, [
                (sig_xme[-1] > 0, f"Primary Gate — XME ISO2 ON (`{st_xme[-1]}` | XME `${x_c0:.2f}` vs `${x_s200:.2f}`)"),
                (pdbc_own_200[-1], f"Reference Only — PDBC Own 200D: `${pb_c0:.2f}` vs `${pb_s200:.2f}` (Exit `<${pb_ex:.2f}`)"),
            ],
            flip_str=_flip_pct(x_c0, x_ex if x_200[-1] else x_s200, "XME "), bh_ret_override=r_pdbc,
        ),
        _mk_asset(
            8, "XME", "Metals & Mining (REFL 25%)", "Metals & Energy",
            "200D+2% + FIX2 + OB38",
            px["XME"], 200, sig_xme, st_xme, [
                (x_200[-1], f"200D+2% Buf: `${x_c0:.2f}` (Enter `>${x_s200:.2f}` | Exit `<${x_ex:.2f}`)"),
                (x_lat[-1], f"FIX2 Latch (`HYG/IEF 63d DD {cr_dd20_min[-1]*100:.1f}%` ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
                (not x_ob[-1], f"OB38 Vol-Cutter Clear (`RV20 {x_rv20[-1]:.1f}%` vs `38%` | `RSI2 {x_r2[-1]:.0f}` | `RSI14 {x_r14[-1]:.0f}`)"),
            ],
            flip_str=_flip_pct(x_c0, x_ex if x_200[-1] else x_s200), bh_ret_override=r_xme, slip_bps=6.0,
        ),
        _mk_asset(
            9, "COPX", "Copper Miners (REFL 25%, HG=F Gated)", "Metals & Energy",
            "HG=F 200D+2% + FIX2 × Cu/Oil > 100D",
            px["COPX"], 200, sig_copx, st_copx, [
                (hg_200[-1], f"HG=F Copper 200D+2% Buf: `${hg_c0:.2f}` (Enter `>${hg_s200:.2f}` | Exit `<${hg_ex:.2f}`)"),
                (hg_lat[-1], f"FIX2 Latch on HG=F (`HYG/IEF 63d DD {cr_dd20_min[-1]*100:.1f}%` ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
                (cu_oil_ok[-1], f"Cu/Oil > 100D Margin Gate (`{cu_oil_now:.4f}` vs `{cu_oil_s100:.4f}` — Fail = 50% size)"),
            ],
            flip_str=_flip_pct(hg_c0, hg_ex if hg_200[-1] else hg_s200, "HG "), bh_ret_override=r_copx, slip_bps=6.0,
        ),
        _mk_asset(
            10, "GDX", "Gold Miners Crisis Sniper (C4-Roth)", "Metals & Energy",
            "BNO ST3 OFF + VIX ≥ 32 Rollover",
            px["GDX"], 200, sig_gdx, st_gdx, [
                (not bno_st3[-1], f"BNO ST3 Oil Filter OFF (`{int(bno_votes[-1])}/3` votes: 63d {_chk(bno_v1[-1])} | 200D {_chk(bno_v2[-1])} | 252d {_chk(bno_v3[-1])})"),
                (vix_max10[-1] >= 32.0, f"VIX 10d Peak ≥ 32 (`{vix_max10[-1]:.1f}` | Spot `{vix_arr[-1]:.1f}`)"),
                (vix_lt_s5[-1], f"VIX Rollover Below 5D SMA (`{vix_arr[-1]:.1f}` < `{float(px['VIX'].rolling(5).mean().iloc[-1]):.1f}`)"),
                (sig_gdx[-1] > 0, f"Sniper Position Active (`{g_days}/378d` | BNO Streak `{b_strk}/5d`)"),
            ],
            flip_str=gdx_flip, bh_ret_override=r_gdx, slip_bps=4.0,
        ),
        _mk_asset(
            11, "SMH", "Semiconductors (LT1 Long + S7/S9 Short + C2/C5 Calls)", "Equities & Credit",
            "LT1 200D+2% | S7/S9 Direct Short | C2/C5 30D 105/115 Call Spreads",
            px["SMH"], 200, sig_smh, st_smh, [
                (smh_lt1[-1], f"LT1 Long (`200D+2%`, No FIX2): `${sm_c0:.2f}` (Enter `>${sm_s200:.2f}` | Exit `<${sm_ex:.2f}`)"),
                (smh_s7_on[-1], f"S7 Direct Short (`-50%` Sector Bear: `LT1 OFF` + Covers Clear)"),
                (smh_s9_on[-1], f"S9 Direct Short (`-100%` Dual Bear: `S7` + `SPY < 200D` {_chk(spy_bear_200[-1])})"),
                (not smh_os_cov[-1], f"OS Squeeze Cover Clear (`RV20 {smh_rv20[-1]:.1f}%` ≥ 35% & `[RSI2 {smh_r2[-1]:.0f}≤10 & IBS {smh_ibs_arr[-1]:.2f}≤0.15]` or `RSI14 {smh_r14[-1]:.0f}≤25`)"),
                (not smh_vix_cool[-1], f"VIX ≥ 32 20d Resetting Cooldown Clear (`{int(cool_rem[-1])}d` rem)"),
                (smh_c2_raw[-1], f"C2/C5 Bear Call Spread (`{smh_c_lbl}` — Sell `${sm_c0*1.05:.1f}C` / Buy `${sm_c0*1.15:.1f}C`, 30 DTE): `RSI2 {smh_r2[-1]:.0f}≥80` | `VRP` {_chk(smh_vrp_ok[-1])} | `Contango` {_chk(smh_contango_ok[-1])} | `Reset Clr` {_chk(not smh_reset_blk[-1])}"),
            ],
            flip_str=_flip_pct(sm_c0, sm_ex if smh_lt1[-1] else sm_s200),
            sys_ret_override=r_smh_sys, bh_ret_override=r_smh,
            extra_events=("Sell SMH Call Spread (C2/C5)", smh_c2_ev_s),
        ),
        _mk_asset(
            12, "BNO", "Brent Crude Oil (C4-Roth Donchian)", "Metals & Energy",
            "55H / 20L Donchian Breakout (> 200D SMA)",
            px["BNO"], 200, sig_bno, st_bno, [
                (bno_abv200[-1], f"Trend Gate — BNO > 200D SMA: `${bn_c0:.2f}` vs `${bn_s200:.2f}`"),
                (sig_bno[-1] > 0, f"Donchian Channel: `55D High ${bno_hi55:.2f}` (Entry) | `20D Low ${bno_lo20:.2f}` (Exit)"),
                (bno_st3[-1], f"Reference — ST3 2-of-3 Filter (`{int(bno_votes[-1])}/3` votes — Blocks GDX when ON)"),
            ],
            flip_str=bno_flip, bh_ret_override=r_bno, slip_bps=6.0,
        ),
        _mk_asset(
            13, "XLE", "Energy Equities (Upgraded OB35)", "Hard Assets & FX",
            "200D+2% Buf + OB(35%) Parabolic Cutter (No FIX2)",
            px["XLE"], 200, sig_xle, st_xle, [
                (xle_200[-1], f"200D+2% Buf: `${xl_c0:.2f}` (Enter `>${xl_s200:.2f}` | Exit `<${xl_ex:.2f}`)"),
                (not xle_ob35[-1], f"OB35 Vol-Cutter Clear (`RV20 {xle_rv20[-1]:.1f}%` vs `35%` | `RSI2 {xle_r2[-1]:.0f}` | `RSI14 {xle_r14[-1]:.0f}` | `IBS {xle_ibs[-1]:.2f}` | Reset `<3D`)"),
            ],
            flip_str=_flip_pct(xl_c0, xl_ex if xle_200[-1] else xl_s200), bh_ret_override=r_xle,
        ),
        _mk_asset(
            14, "SLV", "Silver (Full-Stack Donchian + OB40)", "Hard Assets & FX",
            "55H / 20L Donchian (> 200D SMA) + OB(40%) Parabolic Cutter",
            px["SLV"], 200, sig_slv, st_slv, [
                (slv_abv200[-1], f"Trend Gate — SLV > 200D SMA: `${sl_c0:.2f}` vs `${sl_s200:.2f}`"),
                (slv_don[-1], f"Donchian Channel: `55D High ${slv_hi55:.2f}` (Entry) | `20D Low ${slv_lo20:.2f}` (Exit)"),
                (not slv_ob40[-1], f"OB40 Blow-Off Cutter Clear (`RV20 {slv_rv20[-1]:.1f}%` vs `40%` | `RSI2 {slv_r2[-1]:.0f}` | `RSI14 {slv_r14[-1]:.0f}` | `IBS {slv_ibs[-1]:.2f}` | Reset `<3D`)"),
            ],
            flip_str=slv_flip, bh_ret_override=r_slv,
        ),
        _mk_asset(
            15, "BTC", "Bitcoin (C4-Roth Multi-Speed + 2x BITU)", "Hard Assets & FX",
            "10/20/40 Donchian + RSI(2) Dip + 2x Calm Latch",
            px["BTC"], 100, sig_btc, st_btc, [
                (btc_d10[-1], f"Fast 10H/5L (>50D `${bt_s50:,.0f}`): `10H ${bt_hi10:,.0f}` | `5L ${bt_lo5:,.0f}`"),
                (btc_d20[-1], f"Med 20H/10L (>100D `${bt_s100:,.0f}`): `20H ${bt_hi20:,.0f}` | `10L ${bt_lo10:,.0f}`"),
                (btc_d40[-1], f"Slow 40H/20L (>100D `${bt_s100:,.0f}`): `40H ${bt_hi40:,.0f}` | `20L ${bt_lo20:,.0f}` (Multi-Spd `{btc_mspd[-1]*100:.0f}%`)"),
                (btc_calm[-1], f"Calm 2x BITU Latch (`≤45%` arm / `>55%` disarm): Spot `RV20 {rv20_btc[-1]:.1f}%`"),
                (btc_rsi_dip[-1], f"Bull RSI(2) ≤ 15 Dip Override (`>100D` & `RV20 < 60%`)"),
            ],
            flip_str=btc_flip, sys_ret_override=r_btc_sys, bh_ret_override=r_btc1.fillna(0.0), valid_from=btc_valid_start,
        ),
        _mk_asset(
            16, "USDU", "U.S. Dollar Bullish (C4-Roth)", "Hard Assets & FX",
            "Dual MA (50>200 & Px>50) + ^FVX>75D × VT6",
            px["USDU"], 200, sig_usdu, st_usdu, [
                (us_s50[-1] > us_s200[-1], f"50D SMA > 200D SMA (`${us_s50[-1]:.2f}` vs `${us_s200[-1]:.2f}`)"),
                (us_c0 > us_s50[-1], f"Price > 50D SMA (`${us_c0:.2f}` vs `${us_s50[-1]:.2f}`)"),
                (fvx_up[-1], f"5Y Yield (`^FVX`) > 75D SMA (`{float(px['FVX'].iloc[-1]):.2f}%` vs `{fvx_s75[-1]:.2f}%`)"),
                (usdu_on[-1], f"Weekly VT6 Exposure (10% Deadband): `{sig_usdu[-1]*100:.0f}%` (Raw VT6 `{us_vt6[-1]*100:.0f}%`)"),
            ],
            flip_str=usdu_flip, bh_ret_override=r_usdu, slip_bps=4.0,
        ),
        _mk_asset(
            17, "TNKR", "Blended Tankers (FRO/DHT/TNK/STNG/ASC/INSW)", "Metals & Energy",
            "Monthly 2-of-3 OR Refiners (VLO+MPC) > 200D + 1.45/1.30 Stretch Trim (50% Cap)",
            px["TNKR"], 210, sig_tk, st_tk, [
                (rem_today[-1] == 1, f"Month-End Eval Day (`{int(rem_today[-1])}` NYSE trading day(s) left | Roth Satellite Only)"),
                (tk_votes_now >= 2, f"Tanker 2-of-3 Votes (`{tk_votes_now}/3`): `6M {tk_r126[-1]*100:+.1f}%` | `>210D` {_chk(tk_c0 > tk_s210_v)} | `12M {tk_r252[-1]*100:+.1f}%`"),
                (bool(ref_on[-1]), f"Physical Throughput Gate — Refiners (VLO+MPC) > 200D (`{ref_vs200_pct:+.1f}%` vs 200D)"),
                (not tk_str_lat[-1], f"Stretch Trim Clear (`≥1.45 / ≤1.30 → 50% Cap`): `Px/200D = {tk_rat200[-1]:.3f}x`"),
            ],
            flip_str=tk_flip, bh_ret_override=r_tk, slip_bps=8.0, valid_from=tk_valid_start,
        ),
    ]

    return {
        "as_of": days[-1].strftime("%Y-%m-%d"),
        "next_session": (days[-1] + _NYSE_BDAY).strftime("%Y-%m-%d"),
        "days": days,
        "rf_d": rf_d,
        "assets": assets,
    }


# ==============================================================================
# 3. ALTAIR STANDALONE SIGNAL CHART BUILDER
# ==============================================================================
_SIG_STYLES = {
    "2X_QLD":     ("Enter 2x QLD",                "#22C55E", "triangle-up"),
    "2X_STRETCH": ("Stretch Trim (40% Cap)",      "#14B8A6", "square"),
    "STRETCH_50": ("Stretch Trim (50% Cap)",      "#14B8A6", "square"),
    "2X_CALM":    ("Enter 2x Calm BITU",          "#22C55E", "triangle-up"),
    "LONG_LT1":   ("Enter LT1 Long",              "#22C55E", "triangle-up"),
    "ON":         ("Enter Trend (ON)",            "#22C55E", "triangle-up"),
    "1X_VOL":     ("1x QQQ (RV10/20 > 25%)",      "#38BDF8", "triangle-up"),
    "1X_T2":      ("1x QQQ ([T2-Credit])",        "#6366F1", "diamond"),
    "BOT_VIX":    ("Bot_VIX_T1 (1x 21d)",         "#A855F7", "diamond"),
    "LAST5":      ("Last-5d Flow (100%)",         "#38BDF8", "diamond"),
    "DIP_BUY":    ("OS Dip-Buy (100%)",           "#A855F7", "triangle-up"),
    "LATCH":      ("Enter FIX Latch",             "#A855F7", "diamond"),
    "SNIPER":     ("Enter Crisis Sniper",         "#A855F7", "diamond"),
    "HALF":       ("Cu/Oil 50% Cap",              "#38BDF8", "triangle-down"),
    "PARTIAL":    ("Partial Multi-Speed",         "#38BDF8", "diamond"),
    "SCALED":     ("Vol-Targeted Size",           "#38BDF8", "diamond"),
    "T3_TRIM":    ("[T3] 1.5× Vol Brake",         "#F59E0B", "triangle-down"),
    "OB":         ("OB Vol-Cutter Exit",          "#F59E0B", "triangle-down"),
    "OB_OUT":     ("OB Step-Out (0%)",            "#F59E0B", "triangle-down"),
    "OS_COVER":   ("OS Squeeze Cover (0%)",       "#F59E0B", "circle"),
    "VIX_COOL":   ("VIX≥32 Cooldown (0%)",        "#F59E0B", "square"),
    "FAST":       ("FastExit (Shock/VIX)",        "#FB7185", "square"),
    "V22_CASH":   ("v2.2 Breadth Cash",           "#F59E0B", "circle"),
    "SHORT_QID":  ("State -1 (50% QID)",          "#EF4444", "triangle-down"),
    "SHORT_S7":   ("S7 Short (-50%)",             "#FB7185", "triangle-down"),
    "SHORT_S9":   ("S9 Dual-Bear Short (-100%)",  "#EF4444", "triangle-down"),
    "OFF":        ("Exit to Cash",                "#94A3B8", "circle"),
}

_EXTRA_STYLES = {
    "Sell SMH Call Spread (C2/C5)": ("#F472B6", "diamond"),
}


def _build_asset_chart(asset: dict, w_start: pd.Timestamp, use_log: bool = True):
    eff_start = max(w_start, asset["valid_from"])
    p_s = asset["price"].loc[eff_start:].dropna()
    s_s = asset["sma"].reindex(p_s.index)
    st_s = asset["state_held"].reindex(p_s.index).fillna("OFF")

    df_p = pd.DataFrame({"Date": p_s.index, "Price": p_s.values, "SMA": s_s.values})
    if use_log:
        df_p = df_p[df_p["Price"] > 0].copy()
        df_p.loc[df_p["SMA"] <= 0, "SMA"] = np.nan

    chg = (st_s != st_s.shift(1))
    if len(chg) > 0:
        chg.iloc[0] = False
    ev_rows = []
    for dt in st_s.index[chg.to_numpy(dtype=bool)]:
        pv = float(p_s.loc[dt])
        if use_log and pv <= 0:
            continue
        lbl, _, _ = _SIG_STYLES.get(str(st_s.loc[dt]), _SIG_STYLES["OFF"])
        ev_rows.append({"Date": dt, "Price": pv, "Signal": lbl})

    if asset.get("extra_events") is not None:
        lbl_ex, mask_ex = asset["extra_events"]
        sub_m = mask_ex.reindex(p_s.index, fill_value=False).astype("boolean").fillna(False).to_numpy(dtype=bool)
        for dt in p_s.index[sub_m]:
            pv = float(p_s.loc[dt])
            if use_log and pv <= 0:
                continue
            ev_rows.append({"Date": dt, "Price": pv, "Signal": lbl_ex})

    y_sc = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    base = alt.Chart(df_p).encode(x=alt.X("Date:T", title=None))
    p_ln = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        y=alt.Y("Price:Q", scale=y_sc, title="Price / Index"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Price:Q", format=",.2f")],
    )
    s_ln = base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2, opacity=0.8).encode(
        y=alt.Y("SMA:Q", scale=y_sc),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SMA:Q", title=asset["sma_label"], format=",.2f")],
    )
    if not ev_rows:
        return (p_ln + s_ln).properties(height=300).interactive()

    ev_df = pd.DataFrame(ev_rows)
    lbl_meta = {v[0]: (v[1], v[2]) for v in _SIG_STYLES.values()}
    lbl_meta.update(_EXTRA_STYLES)
    present = [k for k in lbl_meta if k in set(ev_df["Signal"])]
    pts = (
        alt.Chart(ev_df)
        .mark_point(filled=True, size=90, opacity=0.95, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x="Date:T",
            y=alt.Y("Price:Q", scale=y_sc),
            color=alt.Color("Signal:N", scale=alt.Scale(domain=present, range=[lbl_meta[k][0] for k in present]), legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("Signal:N", scale=alt.Scale(domain=present, range=[lbl_meta[k][1] for k in present]), legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), "Signal:N", alt.Tooltip("Price:Q", format=",.2f")],
        )
    )
    return (p_ln + s_ln + pts).properties(height=340).interactive()


# ==============================================================================
# 4. MAIN STREAMLIT TAB RENDERER (PURE SIGNAL MONITOR — ZERO PORTFOLIO BLOAT)
# ==============================================================================
def render_asset_signals_tab():
    pack = load_and_eval_all_assets()
    assets = pack["assets"]
    days, rf_d = pack["days"], pack["rf_d"]

    st.header("Full-Stack Standalone Asset Signals — Locked Prod v2.5 Rules (All 17 Engines)")
    st.caption(
        f"As of Close **{pack['as_of']}** (Next Session: **{pack['next_session']}**) • "
        "100% aligned with Prod v2.5, C4-Roth & validated Full-Stack asset engines — standalone monitor only."
    )

    n_on = sum(1 for a in assets if a["live_sig"] >= 0.99)
    n_part = sum(1 for a in assets if 0.01 < a["live_sig"] < 0.99)
    n_sh = sum(1 for a in assets if a["live_sig"] < -0.01)
    n_off = sum(1 for a in assets if abs(a["live_sig"]) <= 0.01)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Full ON (1x / 2x)", f"{n_on} / {len(assets)}")
    m2.metric("Partial / Scaled", f"{n_part} / {len(assets)}")
    m3.metric("Short Active", f"{n_sh} / {len(assets)}")
    m4.metric("OFF (Cash)", f"{n_off} / {len(assets)}")

    tab_live, tab_audit = st.tabs(["Live Status & Factor Checklists", "Audit: Performance & Charts"])

    # ==========================================================================
    # TAB 1: CLEAN ON/OFF BOARD + EXACT FACTOR CHECKLISTS
    # ==========================================================================
    with tab_live:
        sort_by = st.radio(
            "Sort Board By",
            ["Active First (ON → Short → Partial → OFF)", "% vs SMA (Descending)", "Default Order (#1–17)"],
            index=0,
            horizontal=True,
            key="as_sort",
        )
        if sort_by.startswith("Active"):
            ordered = sorted(assets, key=lambda a: (a["sort_rank"], -(a["vs_sma_pct"] if pd.notna(a["vs_sma_pct"]) else -999.0)))
        elif sort_by.startswith("%"):
            ordered = sorted(assets, key=lambda a: -(a["vs_sma_pct"] if pd.notna(a["vs_sma_pct"]) else -999.0))
        else:
            ordered = list(assets)

        board_rows = []
        for a in ordered:
            if a["ticker"] == "BTC":
                px_fmt = f"${a['live_px']:,.0f}"
                sma_fmt = f"${a['live_sma']:,.0f}" if pd.notna(a["live_sma"]) else "—"
            elif a["ticker"] == "TNKR":
                px_fmt = f"{a['live_px']:,.1f} idx"
                sma_fmt = f"{a['live_sma']:,.1f}" if pd.notna(a["live_sma"]) else "—"
            else:
                px_fmt = f"${a['live_px']:,.2f}"
                sma_fmt = f"${a['live_sma']:,.2f}" if pd.notna(a["live_sma"]) else "—"

            board_rows.append({
                "#": a["num"],
                "Asset": a["ticker"],
                "Name": a["name"],
                "Status": a["status_badge"],
                "Signal %": f"{a['live_sig']*100:+.0f}%" if a["live_sig"] < 0 else f"{a['live_sig']*100:.0f}%",
                "State": a["live_state"],
                "Days": f"{a['days_in_state']}d",
                "Last Price": px_fmt,
                "Primary SMA": f"{sma_fmt} ({a['sma_label']})",
                "% vs SMA": f"{a['vs_sma_pct']:+.1f}%" if pd.notna(a["vs_sma_pct"]) else "—",
                "% to Flip": a["flip_str"],
                "Rule Stack": a["rule_tag"],
            })
        st.dataframe(pd.DataFrame(board_rows), use_container_width=True, hide_index=True)

        st.divider()
        f1, f2 = st.columns([1.4, 1.6])
        status_flt = f1.radio("Filter Checklists", ["All 17", "Active Only (ON/Short/Partial)", "OFF Only"], horizontal=True, key="as_st_flt")
        group_flt = f2.radio("Group", ["All Groups", "Equities & Credit", "Metals & Energy", "Hard Assets & FX"], horizontal=True, key="as_grp_flt")

        filtered = [
            a for a in ordered
            if (status_flt == "All 17" or (status_flt.startswith("Active") and abs(a["live_sig"]) > 0.01) or (status_flt == "OFF Only" and abs(a["live_sig"]) <= 0.01))
            and (group_flt == "All Groups" or a["group"] == group_flt)
        ]

        cols = st.columns(2)
        for idx, a in enumerate(filtered):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(
                        f"**{a['num']}. {a['ticker']} — {a['name']}** &nbsp;|&nbsp; {a['status_badge']} "
                        f"(`{a['live_sig']*100:+.0f}%` • `{a['live_state']}` • `{a['days_in_state']}d` • Flip: `{a['flip_str']}`)"
                        if a["live_sig"] < 0
                        else f"**{a['num']}. {a['ticker']} — {a['name']}** &nbsp;|&nbsp; {a['status_badge']} "
                             f"(`{a['live_sig']*100:.0f}%` • `{a['live_state']}` • `{a['days_in_state']}d` • Flip: `{a['flip_str']}`)"
                    )
                    st.caption(a["rule_tag"])
                    st.markdown("\n".join(f"- {_chk(ok)} {txt}" for ok, txt in a["factors"]))

    # ==========================================================================
    # TAB 2: STANDALONE AUDIT — PERFORMANCE SCORECARD & INTERACTIVE CHARTS
    # ==========================================================================
    with tab_audit:
        ac1, ac2 = st.columns([3.0, 1.0])
        zoom = ac1.radio(
            "Audit Window",
            ["Last 2 Years", "2020–Present", "2010–Present", "2000–Present"],
            index=1,
            horizontal=True,
            key="as_aud_zoom",
        )
        use_log = ac2.checkbox("Log Price Scale", value=True, key="as_aud_log")

        if zoom == "Last 2 Years":
            w_start = days[-min(504, len(days))]
        elif zoom == "2020–Present":
            w_start = pd.Timestamp("2020-01-01")
        elif zoom == "2010–Present":
            w_start = pd.Timestamp("2010-01-01")
        else:
            w_start = pd.Timestamp("2000-03-10")

        st.markdown(f"#### Standalone Performance Scorecard ({zoom} — Exact Strategy Signal When Active, T-Bills When OFF)")
        audit_rows = []
        for a in assets:
            eff_s = max(w_start, a["valid_from"])
            r_sys = a["sys_ret"].loc[eff_s:]
            r_bh = a["bh_ret"].loc[eff_s:]
            rf_w = rf_d.loc[eff_s:]
            m_s = _calc_metrics(r_sys, rf_w)
            m_b = _calc_metrics(r_bh, rf_w)
            yrs = max(len(r_sys) / 252.0, 0.1)
            st_w = a["state_held"].loc[eff_s:]
            flips = int((st_w != st_w.shift(1)).sum())
            audit_rows.append({
                "#": a["num"],
                "Asset": a["ticker"],
                "Status": a["status_badge"],
                "Sys CAGR%": round(m_s["CAGR%"], 2),
                "B&H CAGR%": round(m_b["CAGR%"], 2),
                "Sys Sharpe": round(m_s["Sharpe"], 2),
                "Sys MaxDD%": round(m_s["MaxDD%"], 1),
                "B&H MaxDD%": round(m_b["MaxDD%"], 1),
                "Calmar": round(m_s["Calmar"], 2),
                "Avg |Exp|%": round(a["exp"].loc[eff_s:].mean() * 100.0, 1),
                "Flips/Yr": round(flips / yrs, 1),
            })
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        st.divider()
        chart_mode = st.selectbox(
            "Select Assets to Chart",
            ["All 17 Assets", "Equities & Credit", "Metals & Energy", "Hard Assets & FX"] + [f"{a['num']}. {a['ticker']} — {a['name']}" for a in assets],
            index=0,
            key="as_chart_sel",
        )

        for a in assets:
            lbl_single = f"{a['num']}. {a['ticker']} — {a['name']}"
            if chart_mode not in ("All 17 Assets", a["group"], lbl_single):
                continue
            eff_s = max(w_start, a["valid_from"])
            m_s = _calc_metrics(a["sys_ret"].loc[eff_s:], rf_d.loc[eff_s:])
            m_b = _calc_metrics(a["bh_ret"].loc[eff_s:], rf_d.loc[eff_s:])
            st.markdown(
                f"#### {a['num']}. {a['ticker']} — {a['name']} &nbsp;|&nbsp; {a['status_badge']} "
                f"(`{m_s['CAGR%']:.1f}%` vs `{m_b['CAGR%']:.1f}%` B&H | `{m_s['Sharpe']:.2f}` Sh | `{m_s['MaxDD%']:.1f}%` vs `{m_b['MaxDD%']:.1f}%` DD)"
            )
            st.altair_chart(_build_asset_chart(a, w_start, use_log=use_log), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Full-Stack Asset Signal Monitor (Locked Prod v2.5)", page_icon="🧭", layout="wide")
    render_asset_signals_tab()
