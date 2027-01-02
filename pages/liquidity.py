"""
Dedicated Liquidity Sensor & Shared Gate Module (GLIQ v2.6) for Streamlit.

Drop-in UI usage inside app.py / fullstack.py:
    from liquidity import render_liquidity_tab
    with tab_liq:
        render_liquidity_tab()

Shared gate / series imports for macro.py, fullstack.py & Options Desk:
    from liquidity import get_liquidity_series, get_live_liquidity_gates

Standalone usage:
    streamlit run liquidity.py
"""

import io
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

CACHE_V = 2

# ==============================================================================
# 1. CAUSAL MATH & SAFE DATA PRIMITIVES
# ==============================================================================
def to_naive_index(idx) -> pd.DatetimeIndex:
    dt = pd.DatetimeIndex(pd.to_datetime(idx, errors="coerce"))
    if dt.tz is not None:
        dt = dt.tz_localize(None)
    return dt.normalize()


def align_ffill(s: pd.Series, target_idx: pd.DatetimeIndex, lag_bdays: int = 0) -> pd.Series:
    """Union-index forward-fill before shifting so weekly/holiday timestamps are never dropped."""
    if s is None or len(s) == 0:
        return pd.Series(np.nan, index=target_idx)
    s_clean = s.copy()
    s_clean.index = to_naive_index(s_clean.index)
    s_clean = s_clean[s_clean.index.notna()]
    s_clean = s_clean[~s_clean.index.duplicated(keep="last")].sort_index()
    union_idx = target_idx.union(s_clean.index).sort_values()
    out = s_clean.reindex(union_idx).ffill().reindex(target_idx)
    return out.shift(lag_bdays) if lag_bdays > 0 else out


def zscore_causal(s: pd.Series, win: int = 252, min_periods: int = 60, clip_val: float = 2.5, invert: bool = False) -> pd.Series:
    s_num = pd.to_numeric(s, errors="coerce")
    mu = s_num.rolling(win, min_periods=min_periods).mean()
    sd = s_num.rolling(win, min_periods=min_periods).std(ddof=1).replace(0, np.nan)
    z = ((s_num - mu) / sd).clip(-clip_val, clip_val)
    return -z if invert else z


def carry_to_risk(px: pd.Series) -> pd.Series:
    ret63 = px.pct_change(63, fill_method=None)
    vol63 = (px.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)).replace(0, np.nan)
    return zscore_causal(ret63 / vol63, 252)


def sma_buf_gate(close: pd.Series, win: int = 200, lower: float = 0.98, upper: float = 1.02) -> pd.Series:
    """Stateful hysteresis gate around SMA(win): enters > upper*SMA, exits < lower*SMA."""
    sma = close.rolling(win).mean().values
    c = close.values
    out = np.ones(len(c), dtype=bool)
    state = True
    for i in range(len(c)):
        if np.isnan(sma[i]) or np.isnan(c[i]):
            out[i] = state
            continue
        if state and c[i] < sma[i] * lower:
            state = False
        elif (not state) and c[i] > sma[i] * upper:
            state = True
        out[i] = state
    return pd.Series(out, index=close.index)


def is_calendar_turn(idx: pd.DatetimeIndex) -> pd.Series:
    """Flags +/- 2 business days around Quarter-Ends and US Corporate Tax Dates."""
    flags = np.array([
        ((d.month in (3, 6, 9, 12) and d.day >= 28)
         or (d.month in (1, 4, 7, 10) and d.day <= 3)
         or (d.month in (4, 6, 9, 12) and 13 <= d.day <= 17))
        for d in idx
    ], dtype=bool)
    return pd.Series(flags, index=idx)


def fetch_fred_csv(code: str) -> pd.Series:
    """Timeout-safe FRED CSV fetcher using requests + DatetimeIndex normalization."""
    try:
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s.index = to_naive_index(df.iloc[:, 0])
        s = s[s.index.notna()].dropna()
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype=float)


# ==============================================================================
# 2. CACHED DATA PIPELINE (STRICTLY CAUSAL PUBLICATION LAGS)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner="Loading market prices, OFR FSI, and FRED plumbing...")
def load_liquidity_data(cache_v: int = CACHE_V) -> dict:
    tkrs = [
        "SPY", "QQQ", "HYG", "VWEHX", "IEF", "VFITX", "TLT",
        "XLF", "GS", "MS", "IAI", "FXI",
        "DX-Y.NYB", "UUP", "USDU",
        "AUDJPY=X", "EURJPY=X", "AUDUSD=X", "CHF=X", "MXN=X", "FXA", "FXY",
        "^VIX", "^VIX3M",
    ]
    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False, threads=True)
    c_all = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
    v_all = (
        raw["Volume"].copy()
        if (isinstance(raw.columns, pd.MultiIndex) and "Volume" in raw.columns.get_level_values(0))
        else pd.DataFrame(index=c_all.index)
    )

    c_all.index = to_naive_index(c_all.index)
    c_all = c_all[~c_all.index.duplicated(keep="last")].sort_index()
    v_all.index = to_naive_index(v_all.index)
    v_all = v_all[~v_all.index.duplicated(keep="last")].sort_index()

    days = c_all[["SPY", "QQQ"]].dropna().index
    align = lambda col: c_all[col].reindex(days).ffill() if col in c_all.columns else pd.Series(np.nan, index=days)

    def stitch_px(chain):
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        return (1.0 + r.fillna(0.0)).cumprod() * 100.0

    # --- Pull External Macro Feeds (Safe HTTP + Union-Index Alignment) ---
    status = {"ofr_ok": False, "fred_nfci_ok": False, "fred_baa10y_ok": False, "fred_plumb_ok": False}

    ofr_df = pd.DataFrame(index=days)
    ofr_latest_raw, ofr_latest_dt = np.nan, None
    try:
        r_ofr = requests.get("https://www.financialresearch.gov/financial-stress-index/data/fsi.csv", timeout=15)
        r_ofr.raise_for_status()
        _ofr = pd.read_csv(io.StringIO(r_ofr.text))
        _ofr.columns = [c.strip() for c in _ofr.columns]
        _ofr["Date"] = to_naive_index(_ofr["Date"])
        _ofr = _ofr[_ofr["Date"].notna()].set_index("Date").sort_index()
        _ofr = _ofr[~_ofr.index.duplicated(keep="last")]
        for col in ["OFR FSI", "Funding", "Volatility", "United States"]:
            if col in _ofr.columns:
                raw_col = pd.to_numeric(_ofr[col], errors="coerce").dropna()
                # +2 business day real-world publication lag
                ofr_df[col] = align_ffill(raw_col, days, lag_bdays=2)
        if "OFR FSI" in _ofr.columns and not _ofr["OFR FSI"].dropna().empty:
            ofr_latest_raw = float(pd.to_numeric(_ofr["OFR FSI"], errors="coerce").dropna().iloc[-1])
            ofr_latest_dt = _ofr["OFR FSI"].dropna().index[-1]
            status["ofr_ok"] = {"Funding", "United States", "Volatility"}.issubset(ofr_df.columns)
    except Exception:
        pass

    fred_nfci_raw = fetch_fred_csv("NFCI")
    fred_lev_raw = fetch_fred_csv("NFCILEVERAGE")
    fred_baa10y_raw = fetch_fred_csv("BAA10Y")        # Continuous daily credit spread (1986+, no 3y cap)
    fred_oas_raw = fetch_fred_csv("BAMLH0A0HYM2")     # Live display context only (FRED 3y rolling window)
    fred_sofr = fetch_fred_csv("SOFR")
    fred_iorb = fetch_fred_csv("IORB")
    fred_walcl = fetch_fred_csv("WALCL")
    fred_tga = fetch_fred_csv("WTREGEN")
    fred_rrp = fetch_fred_csv("RRPONTSYD")

    # Strict causal publication lags after union-index alignment
    fred_nfci = align_ffill(fred_nfci_raw, days, lag_bdays=5)
    fred_lev = align_ffill(fred_lev_raw, days, lag_bdays=5)
    fred_baa10y = align_ffill(fred_baa10y_raw, days, lag_bdays=1)
    walcl_b_lag = align_ffill(fred_walcl, days, lag_bdays=2) / 1000.0  # Wed snapshot -> Thu 4:30 PM -> Fri actionable
    walcl_4w_pct = walcl_b_lag.pct_change(20) * 100.0
    anti_qe_q8 = walcl_4w_pct.isna() | (walcl_4w_pct < 3.0)

    status["fred_nfci_ok"] = fred_nfci.notna().sum() > 250 and fred_lev.notna().sum() > 250
    status["fred_baa10y_ok"] = fred_baa10y.notna().sum() > 250

    # --- Core Market Series ---
    px_spy, px_qqq = align("SPY"), align("QQQ")
    px_hyg = stitch_px(["HYG", "VWEHX"])
    px_ief = stitch_px(["IEF", "VFITX"])
    hyg_ief = px_hyg / px_ief.replace(0, np.nan)
    hyg_s50 = px_hyg.rolling(50).mean()
    hyg_lt50 = (px_hyg < hyg_s50).fillna(False)
    qqq_gt50 = (px_qqq > px_qqq.rolling(50).mean()).fillna(False)
    spy_rv20 = (px_spy.pct_change(fill_method=None).fillna(0.0).rolling(20).std() * np.sqrt(252)).fillna(0.15)
    tlt_rv20 = (stitch_px(["TLT", "IEF", "VFITX"]).pct_change(fill_method=None).fillna(0.0).rolling(20).std() * np.sqrt(252)).fillna(0.12)

    # Causal Bear-Arming Latch (bust_armed on SPY: <200D-2% & DD_252 <= -15%, resets >200D)
    spy_sma200 = px_spy.rolling(200).mean()
    spy_buf200 = sma_buf_gate(px_spy, 200, 0.98, 1.02)
    spy_dd252 = px_spy / px_spy.rolling(252, min_periods=20).max() - 1.0
    bust_arr = np.zeros(len(days), dtype=bool)
    b_state = False
    for i in range(len(days)):
        c_i, m200_i, dd_i = px_spy.iloc[i], spy_sma200.iloc[i], spy_dd252.iloc[i]
        if pd.notna(m200_i) and c_i > m200_i:
            b_state = False
        elif (not bool(spy_buf200.iloc[i])) and pd.notna(dd_i) and (dd_i <= -0.15):
            b_state = True
        bust_arr[i] = b_state
    bust_armed_s = pd.Series(bust_arr, index=days, dtype=bool)

    # --- CHANNEL 1: US CREDIT & BANK LEVERAGE (L2_PURE vs. PIT_DOM vs. L2_HYB) ---
    if status["ofr_ok"]:
        ofr_dom_raw = 0.40 * ofr_df["Funding"] + 0.35 * ofr_df["United States"] + 0.25 * ofr_df["Volatility"]
        ofr_dom_z = zscore_causal(ofr_dom_raw, 252, invert=True)
    else:
        ofr_dom_z = pd.concat([zscore_causal(hyg_ief, 252), zscore_causal(tlt_rv20, 252, invert=True)], axis=1).mean(axis=1)

    r_dlr = pd.concat(
        [c_all[t].reindex(days).pct_change(fill_method=None) for t in ["GS", "MS", "IAI"] if t in c_all.columns],
        axis=1,
    ).mean(axis=1).fillna(0.0)
    px_dlr = (1.0 + r_dlr).cumprod() * 100.0
    px_xlf = stitch_px(["XLF", "SPY"])
    pit_dlr_z = pd.concat([zscore_causal(px_dlr / px_spy, 252), zscore_causal(px_xlf / px_spy, 252)], axis=1).mean(axis=1)
    pit_hyg_z = zscore_causal(hyg_ief, 252)

    pit_dom = pd.concat([ofr_dom_z, pit_dlr_z, pit_hyg_z], axis=1).mean(axis=1).rolling(5, min_periods=1).median().fillna(0.0)

    if status["fred_nfci_ok"]:
        z_nfci = zscore_causal(fred_nfci, 252, invert=True)
        z_lev = zscore_causal(fred_lev, 252, invert=True)
        l2_pure = pd.concat([z_nfci, z_lev], axis=1).mean(axis=1).rolling(5, min_periods=1).median().fillna(0.0)
    else:
        z_nfci, z_lev = pd.Series(np.nan, index=days), pd.Series(np.nan, index=days)
        l2_pure = pit_dom.copy()

    l2_hybrid = (0.50 * l2_pure + 0.50 * pit_dom).fillna(0.0)
    l2_pure_vel = (l2_pure - l2_pure.shift(21)).fillna(0.0)
    l2_hyb_vel = (l2_hybrid - l2_hybrid.shift(21)).fillna(0.0)
    l2_vel_rescue = (l2_pure_vel >= 0.35) & (l2_pure <= 0.0)

    # --- CHANNEL 2: GLOBAL DOLLAR & FX CARRY (L5 — 100% Unrevised Daily Quotes) ---
    px_dxy = align("DX-Y.NYB") if "DX-Y.NYB" in c_all.columns else stitch_px(["UUP", "USDU"])
    px_audjpy = align("AUDJPY=X").combine_first(align("FXA") / align("FXY").replace(0, np.nan))
    px_eurjpy = align("EURJPY=X")
    px_audchf = align("AUDUSD=X") * align("CHF=X")
    px_mxn_inv = 1.0 / align("MXN=X").replace(0, np.nan)
    px_fxi = align("FXI")

    l5_parts = {
        "US Dollar (DXY, Inverted)": zscore_causal(px_dxy, 252, invert=True),
        "AUD/JPY Carry-to-Risk": carry_to_risk(px_audjpy),
        "EUR/JPY Carry-to-Risk": carry_to_risk(px_eurjpy),
        "AUD/CHF Carry-to-Risk": carry_to_risk(px_audchf),
        "MXN/USD EM Carry": carry_to_risk(px_mxn_inv),
        "China Equities (FXI)": zscore_causal(px_fxi, 252),
    }
    l5_global = pd.DataFrame(l5_parts).mean(axis=1).rolling(5, min_periods=1).median().fillna(0.0)
    l5_vel = (l5_global - l5_global.shift(21)).fillna(0.0)

    # --- CHANNEL 3 (SPLIT): L3_AMIHUD (METALS) vs. L3_FIXED (CONTINUOUS MACRO SPIRAL) ---
    def amihud_log(tkr: str) -> pd.Series:
        if tkr not in c_all.columns or tkr not in v_all.columns:
            return pd.Series(np.nan, index=days)
        c = c_all[tkr].reindex(days)
        v = v_all[tkr].reindex(days).replace(0, np.nan)
        illiq = (c.pct_change(fill_method=None).abs() / (c * v)).replace([np.inf, -np.inf], np.nan)
        return np.log1p((illiq.rolling(20, min_periods=10).mean() * 1e11).clip(lower=0.0))

    amihud_z = pd.concat(
        [zscore_causal(amihud_log("SPY"), 252, invert=False), zscore_causal(amihud_log("HYG"), 252, invert=False)],
        axis=1,
    ).mean(axis=1).fillna(0.0)

    # 3A: Pure Order-Book Illiquidity (100% daily market prices, drives SLV & COPX)
    l3_amihud = (-amihud_z).clip(-2.5, 2.5).rolling(5, min_periods=1).median().fillna(0.0)

    # 3B: Continuous Macro Margin-Call Spiral (50/50 BAA10Y + HYG/IEF, zero 3y FRED truncation)
    z_hyg_stress = zscore_causal(hyg_ief, 252, invert=True)
    if status["fred_baa10y_ok"]:
        z_baa10y_stress = zscore_causal(fred_baa10y, 252, invert=False)
        cred_stress_z = pd.concat([z_baa10y_stress, z_hyg_stress], axis=1).mean(axis=1).fillna(0.0)
    else:
        z_baa10y_stress = pd.Series(np.nan, index=days)
        cred_stress_z = z_hyg_stress.fillna(0.0)

    rv_mult = (1.0 + (spy_rv20 / spy_rv20.rolling(252, min_periods=60).mean().replace(0, np.nan) - 1.0).clip(0.0, 2.0)).fillna(1.0)
    spiral_raw = (
        0.5 * amihud_z
        + 0.5 * (cred_stress_z * rv_mult)
        + 0.35 * (amihud_z.clip(lower=0.0) * cred_stress_z.clip(lower=0.0))
    )
    l3_fixed = (-spiral_raw).clip(-2.5, 2.5).rolling(5, min_periods=1).median().fillna(0.0)

    # --- Live Money-Market Plumbing Snapshot (Context Only) ---
    plumb = {
        "sofr_iorb_5d": np.nan, "sofr_dt": None,
        "net_liq_t": np.nan, "net_liq_13w": np.nan,
        "walcl_t": float(walcl_b_lag.dropna().iloc[-1] / 1000.0) if walcl_b_lag.notna().any() else np.nan,
        "walcl_4w_pct": float(walcl_4w_pct.dropna().iloc[-1]) if walcl_4w_pct.notna().any() else np.nan,
        "ofr_fsi": ofr_latest_raw, "ofr_dt": ofr_latest_dt,
        "nfci_raw": float(fred_nfci_raw.iloc[-1]) if len(fred_nfci_raw) else np.nan,
        "lev_raw": float(fred_lev_raw.iloc[-1]) if len(fred_lev_raw) else np.nan,
        "hy_oas": float(fred_oas_raw.iloc[-1]) if len(fred_oas_raw) else np.nan,
        "baa10y": float(fred_baa10y_raw.iloc[-1]) if len(fred_baa10y_raw) else np.nan,
        "hyg_dist_50d": float((px_hyg.iloc[-1] / hyg_s50.iloc[-1] - 1.0) * 100.0),
    }
    sofr_sp = ((fred_sofr - fred_iorb).dropna() * 100.0).rolling(5).median().dropna()
    if len(sofr_sp) > 0:
        plumb["sofr_iorb_5d"] = float(sofr_sp.iloc[-1])
        plumb["sofr_dt"] = sofr_sp.index[-1]
        status["fred_plumb_ok"] = True
    if len(fred_walcl) > 20 and len(fred_tga) > 20 and len(fred_rrp) > 20:
        nl = (
            fred_walcl.resample("W-WED").last()
            - fred_tga.resample("W-WED").last()
            - fred_rrp.resample("W-WED").last() * 1000.0
        ).dropna() / 1e6
        if len(nl) > 14:
            plumb["net_liq_t"] = float(nl.iloc[-1])
            plumb["net_liq_13w"] = float((nl.iloc[-1] / nl.iloc[-14] - 1.0) * 100.0)

    df = pd.DataFrame({
        "SPY": px_spy,
        "QQQ": px_qqq,
        "L2_PURE": l2_pure,
        "PIT_DOM": pit_dom,
        "L2_HYB": l2_hybrid,
        "L2_PURE_VEL": l2_pure_vel,
        "L2_HYB_VEL": l2_hyb_vel,
        "L5_GLOB": l5_global,
        "L5_VEL": l5_vel,
        "L3_AMIHUD": l3_amihud,
        "L3_FIXED": l3_fixed,
        "L3_SPIRAL": l3_fixed,  # Backwards-compatible alias
        "HYG_LT50": hyg_lt50,
        "QQQ_GT50": qqq_gt50,
        "CAL_TURN": is_calendar_turn(days),
        "WALCL_4W_PCT": walcl_4w_pct,
        "ANTI_QE_Q8": anti_qe_q8,
        "BUST_ARMED": bust_armed_s,
        "L2_VEL_RESCUE": l2_vel_rescue,
    }, index=days)

    components = {
        "US Credit & Leverage (L2)": {
            "Chicago Fed NFCI (Inverted, +5d lag)": z_nfci,
            "Chicago Fed Leverage (Inverted, +5d lag)": z_lev,
            "OFR FSI Domestic (Inverted, +2d lag)": ofr_dom_z,
            "Broker-Dealer RS (GS/MS/IAI/XLF vs SPY)": pit_dlr_z,
            "High-Yield Credit (HYG / IEF)": pit_hyg_z,
        },
        "Global Dollar & FX Carry (L5)": l5_parts,
        "Order-Book Illiquidity & Macro Spiral (L3)": {
            "Pure Order-Book Illiquidity (L3_AMIHUD — SLV/COPX)": l3_amihud,
            "Moody's BAA10Y Spread (Inverted, +1d lag)": -z_baa10y_stress,
            "Stitched HYG/IEF Credit Stress (Inverted)": -z_hyg_stress,
            "Volatility Amplifier (SPY RV20 Multiplier)": rv_mult,
            "Macro Margin-Call Spiral (L3_FIXED — Equity Phase)": l3_fixed,
        },
        "Fed Balance Sheet (Q8 Anti-QE)": {
            "Pure WALCL 4-Week Change (%, +2d lag; Flood ≥ +3.0%)": walcl_4w_pct,
        },
    }

    return {"df": df, "plumb": plumb, "status": status, "components": components}


# ==============================================================================
# 3. SHARED GATE EXPORTS (CONSUMED BY macro.py, fullstack.py & OPTIONS DESK)
# ==============================================================================
def get_liquidity_series(cache_v: int = CACHE_V) -> pd.DataFrame:
    """Returns the full causal GLIQ v2.6 DataFrame for macro.py and fullstack.py."""
    return load_liquidity_data(cache_v=cache_v)["df"]


def get_live_liquidity_gates(dom_mode: str = "pure", cache_v: int = CACHE_V) -> dict:
    """Returns latest-bar sleeve caps and short-disarm liquidity gates as a flat dict."""
    data = load_liquidity_data(cache_v=cache_v)
    df = data["df"]
    last = df.iloc[-1]

    use_pure = dom_mode.lower().startswith("pure")
    dom = float(last["L2_PURE"] if use_pure else last["L2_HYB"])
    dom_vel = float(last["L2_PURE_VEL"] if use_pure else last["L2_HYB_VEL"])
    l2_pure = float(last["L2_PURE"])
    l2_pure_vel = float(last["L2_PURE_VEL"])
    l5 = float(last["L5_GLOB"])
    l5_vel = float(last["L5_VEL"])
    l3_ami = float(last["L3_AMIHUD"])
    l3_fix = float(last["L3_FIXED"])
    hyg_bad = bool(last["HYG_LT50"])
    qqq_ext = bool(last["QQQ_GT50"])
    cal_turn = bool(last["CAL_TURN"])
    bust_armed = bool(last["BUST_ARMED"])
    l2_vel_rescue = bool(last["L2_VEL_RESCUE"])
    q8_qe_flood = not bool(last["ANTI_QE_Q8"])

    # Sleeve caps (v2.6 Primer Section 4 + Final L3_AMIHUD Metals Split)
    if (not cal_turn) and hyg_bad and dom < -1.00:
        spy_max = 0.50
    elif (not cal_turn) and dom <= -0.50:
        spy_max = 1.00
    else:
        spy_max = 2.00

    if (not cal_turn) and hyg_bad and l5 <= -1.00 and l5_vel < 0.35:
        qqq_max = 0.50
    elif (not cal_turn) and ((qqq_ext or hyg_bad) and l5 <= -0.50):
        qqq_max = 1.00
    else:
        qqq_max = 2.00

    btc_exit = bool((not cal_turn) and (dom <= -0.50) and (dom_vel < 0.35))
    smh_trim_half = bool((not cal_turn) and hyg_bad and (l5 <= -0.75))
    slv_exit = bool(l3_ami <= -0.75)
    copx_donch_exit = bool(l3_ami <= -0.75)
    copx_200d_exit = bool(l3_ami <= -1.00)

    # Short disarming liquidity layer (strictly pinned to L2_PURE per Phase 4 / v2.6)
    disarm_tactical_liq = bool((not hyg_bad) or l2_vel_rescue)
    disarm_continuous_liq = bool(l2_vel_rescue or q8_qe_flood)
    l3_macro_spiral_warn = bool(l3_fix <= -0.75)

    return {
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "dom_mode": "L2_PURE" if use_pure else "L2_HYB",
        "dom": dom,
        "dom_vel": dom_vel,
        "l2_pure": l2_pure,
        "l2_pure_vel": l2_pure_vel,
        "l5": l5,
        "l5_vel": l5_vel,
        "l3_amihud": l3_ami,
        "l3_fixed": l3_fix,
        "hyg_lt50": hyg_bad,
        "cal_turn": cal_turn,
        "spy_max_exp": spy_max,
        "qqq_max_exp": qqq_max,
        "btc_exit": btc_exit,
        "smh_trim_half": smh_trim_half,
        "slv_exit": slv_exit,
        "copx_donch_exit": copx_donch_exit,
        "copx_200d_exit": copx_200d_exit,
        "bust_armed": bust_armed,
        "l2_vel_rescue": l2_vel_rescue,
        "q8_qe_flood": q8_qe_flood,
        "l3_macro_spiral_warn": l3_macro_spiral_warn,
        "disarm_tactical_liq": disarm_tactical_liq,
        "disarm_continuous_liq": disarm_continuous_liq,
    }


# ==============================================================================
# 4. PLAIN-ENGLISH REGIME & ACTION EVALUATOR
# ==============================================================================
def quadrant_label(level: float, vel: float) -> tuple[str, str]:
    if level >= 0.0 and vel >= 0.0:
        return "Expansion", "Liquidity is loose and improving."
    if level >= 0.0 and vel < 0.0:
        return "Late-Cycle Stall", "Still loose, but momentum is fading."
    if level < 0.0 and vel >= 0.35:
        return "Rescue / Reflation Turn", "Still tight, but rebounding fast (unlocks BTC/QQQ & disarms shorts)."
    return "Squeeze / Contraction", "Tight and deteriorating — defensive caps apply."


def build_action_table(last: pd.Series, dom_col: str, dom_vel: float, l5_vel: float) -> pd.DataFrame:
    dom = float(last[dom_col])
    l2_pure = float(last["L2_PURE"])
    l2_pure_vel = float(last["L2_PURE_VEL"])
    l5 = float(last["L5_GLOB"])
    l3_ami = float(last["L3_AMIHUD"])
    l3_fix = float(last["L3_FIXED"])
    hyg_bad = bool(last["HYG_LT50"])
    qqq_ext = bool(last["QQQ_GT50"])
    cal_turn = bool(last["CAL_TURN"])
    bust_armed = bool(last["BUST_ARMED"])
    l2_rescue = bool(last["L2_VEL_RESCUE"])
    q8_flood = not bool(last["ANTI_QE_Q8"])
    walcl_pct = float(last["WALCL_4W_PCT"]) if pd.notna(last.get("WALCL_4W_PCT")) else np.nan

    rows = []

    # 1. SPY CleanStack (NO Velocity Rescue per Guardrail #8)
    if cal_turn and dom <= -0.50:
        spy_act, spy_why = "🟢 NORMAL (Turn Filter)", "Calendar-turn window active — ignoring transient tightness."
    elif hyg_bad and dom < -1.00:
        spy_act, spy_why = "🟠 CUT MAX TO 0.5x", f"Deep US squeeze ({dom:+.2f}σ < -1.0) confirmed by HYG < 50D."
    elif dom <= -0.50:
        spy_act, spy_why = "🟡 CAP MAX TO 1.0x", f"US Credit tight ({dom:+.2f}σ ≤ -0.5). No 2x SSO leverage."
    else:
        spy_act, spy_why = "🟢 FULL STACK (Up to 2x)", f"US Credit clear ({dom:+.2f}σ > -0.5)."
    rows.append(("SPY CleanStack", "US Credit & Leverage", f"{dom:+.2f}σ (Δ{dom_vel:+.2f})", spy_act, spy_why))

    # 2. QQQ CleanStack
    if cal_turn and l5 <= -0.50:
        q_act, q_why = "🟢 NORMAL (Turn Filter)", "Calendar-turn window active — ignoring transient FX noise."
    elif hyg_bad and l5 <= -1.00 and l5_vel < 0.35:
        q_act, q_why = "🟠 CUT MAX TO 0.5x", f"Deep Dollar squeeze ({l5:+.2f}σ ≤ -1.0) + HYG < 50D."
    elif hyg_bad and l5 <= -1.00 and l5_vel >= 0.35:
        q_act, q_why = "🔵 CAP 1.0x (Rescue)", f"Deep squeeze rebounding fast (Δ{l5_vel:+.2f} ≥ +0.35) — avoid 0.5x cut."
    elif (qqq_ext or hyg_bad) and l5 <= -0.50:
        q_act, q_why = "🟡 CAP MAX TO 1.0x", f"Dollar tight ({l5:+.2f}σ ≤ -0.5) while QQQ extended or HYG weak."
    else:
        q_act, q_why = "🟢 FULL STACK (Up to 2x)", f"Offshore Dollar clear ({l5:+.2f}σ > -0.5)."
    rows.append(("QQQ CleanStack", "Global Dollar & FX Carry", f"{l5:+.2f}σ (Δ{l5_vel:+.2f})", q_act, q_why))

    # 3. BTC Multi-Speed Donchian
    if cal_turn and dom <= -0.50:
        btc_act, btc_why = "🟢 NORMAL (Turn Filter)", "Calendar-turn window active — holding normal trend signal."
    elif dom <= -0.50 and dom_vel >= 0.35:
        btc_act, btc_why = "🔵 NORMAL (Rescue Override)", f"US Credit tight ({dom:+.2f}σ) but rebounding fast (Δ{dom_vel:+.2f} ≥ +0.35)."
    elif dom <= -0.50:
        btc_act, btc_why = "🔴 EXIT TO CASH (0x)", f"US Credit tight ({dom:+.2f}σ ≤ -0.5) & not rebounding — BTC danger zone."
    else:
        btc_act, btc_why = "🟢 NORMAL (Run Donchian)", f"US Credit clear ({dom:+.2f}σ > -0.5)."
    rows.append(("BTC Multi-Speed", "US Credit & Leverage", f"{dom:+.2f}σ (Δ{dom_vel:+.2f})", btc_act, btc_why))

    # 4. SMH (Top-5 1x Sleeve — v2.6 Section 4)
    if cal_turn and hyg_bad and l5 <= -0.75:
        smh_act, smh_why = "🟢 NORMAL (Turn Filter)", "Calendar-turn window active — holding 1x SMH trend."
    elif hyg_bad and l5 <= -0.75:
        smh_act, smh_why = "🟠 TRIM TO 0.5x", f"Global Dollar crunch ({l5:+.2f}σ ≤ -0.75) + HYG < 50D."
    else:
        smh_act, smh_why = "🟢 FULL 1.0x (Own 200D+2%)", f"Dollar/credit gate clear (L5 {l5:+.2f}σ)."
    rows.append(("SMH (Top-5 1x)", "Global Dollar + HYG", f"{l5:+.2f}σ | HYG {'<' if hyg_bad else '≥'}50D", smh_act, smh_why))

    # 5. SLV Donchian (Pure Order-Book Illiquidity L3_AMIHUD)
    if l3_ami <= -0.75:
        slv_act, slv_why = "🔴 EXIT TO CASH (0x)", f"Order-book illiquidity spike (L3_AMIHUD {l3_ami:+.2f}σ ≤ -0.75)."
    else:
        slv_act, slv_why = "🟢 NORMAL (Run Donchian)", f"Order-book depth normal (L3_AMIHUD {l3_ami:+.2f}σ > -0.75)."
    rows.append(("SLV (Silver Donch)", "Order-Book Illiquidity", f"{l3_ami:+.2f}σ", slv_act, slv_why))

    # 6. COPX (Donchian <= -0.75σ | 200D+2% <= -1.00σ on L3_AMIHUD)
    if l3_ami <= -1.00:
        cop_act, cop_why = "🔴 EXIT BOTH (Donch & 200D)", f"Deep illiquidity shock (L3_AMIHUD {l3_ami:+.2f}σ ≤ -1.00)."
    elif l3_ami <= -0.75:
        cop_act, cop_why = "🟠 EXIT DONCH / HOLD 200D", f"Illiquidity stressed ({l3_ami:+.2f}σ ≤ -0.75 cuts Donchian; 200D+2% cut is -1.00)."
    else:
        cop_act, cop_why = "🟢 NORMAL (Both Sleeves)", f"Order-book depth normal (L3_AMIHUD {l3_ami:+.2f}σ > -0.75)."
    rows.append(("COPX (Copper)", "Order-Book Illiquidity", f"{l3_ami:+.2f}σ", cop_act, cop_why))

    # 7. Bear Short Arming (Macro / Options Desk — strictly pinned to L2_PURE + Q8 + L3_FIXED warning)
    tact_vetos, cont_vetos = [], []
    if not bust_armed:
        tact_vetos.append("Not Bust-Armed")
        cont_vetos.append("Not Bust-Armed")
    if not hyg_bad:
        tact_vetos.append("HYG ≥ 50D")
    if l2_rescue:
        tact_vetos.append(f"L2_PURE Rescue (Δ{l2_pure_vel:+.2f})")
        cont_vetos.append(f"L2_PURE Rescue (Δ{l2_pure_vel:+.2f})")
    if q8_flood:
        cont_vetos.append(f"Q8 QE Flood ({walcl_pct:+.1f}%)")

    tact_on = bust_armed and hyg_bad and (not l2_rescue)
    cont_on = bust_armed and (not l2_rescue) and (not q8_flood)
    spiral_note = f" | ⚡ L3_FIXED Spiral ({l3_fix:+.2f}σ ≤ -0.75 — Pause/Warn Shorts)" if l3_fix <= -0.75 else ""

    if tact_on and cont_on:
        sh_act = "🔴 BOTH ARMED (Check macro.py Stage 1/2)"
        sh_why = f"Bust-Armed + HYG < 50D + no L2 rescue/QE flood.{spiral_note}"
    elif tact_on:
        sh_act = "🟠 TACTICAL ARMED / CONT DISARMED"
        sh_why = f"Tactical OK; Continuous veto: {', '.join(cont_vetos)}.{spiral_note}"
    elif cont_on:
        sh_act = "🟡 CONT ARMED / TACTICAL DISARMED"
        sh_why = f"Tactical veto: {', '.join(tact_vetos)}.{spiral_note}"
    else:
        sh_act = "🛡️ BOTH DISARMED (0x Shorts)"
        sh_why = f"Tactical: {', '.join(tact_vetos)} | Cont: {', '.join(cont_vetos)} (verify Stage 1/2 in macro.py).{spiral_note}"

    rows.append((
        "Bear Short Arming",
        "L2_PURE + HYG + Q8",
        f"L2 {l2_pure:+.2f}σ (Δ{l2_pure_vel:+.2f}) | L3 {l3_fix:+.2f}σ",
        sh_act,
        sh_why,
    ))

    # 8. Ungated Sleeves (Guardrail #11)
    rows.append(("TNKR / LIT / XAR", "None (Ungated)", "—", "🟢 OWN RULES ONLY", "Physical/RS gates outperform liquidity filters here."))

    return pd.DataFrame(rows, columns=["Portfolio Sleeve", "Assigned Gauge", "Current Reading", "Today's Action", "Plain-English Reason"])


# ==============================================================================
# 5. MAIN STREAMLIT TAB RENDERER
# ==============================================================================
def render_liquidity_tab():
    data = load_liquidity_data(cache_v=CACHE_V)
    df = data["df"]
    plumb = data["plumb"]
    status = data["status"]

    # --- Header & Mode Selector ---
    c_head, c_mode = st.columns([3, 1.4])
    with c_head:
        st.subheader("Global Liquidity Radar (GLIQ v2.6)")
        st.caption(
            "Channel-matched liquidity gauges — **> 0 = loose, ≤ -0.5 = tight, ≤ -1.0 = squeeze**. "
            f"Latest close: **{df.index[-1].strftime('%Y-%m-%d')}** | "
            f"Continuous L3_FIXED coverage: **{int(df['L3_FIXED'].notna().sum()):,}d**."
        )
    with c_mode:
        dom_mode = st.radio(
            "US Credit Engine Mode",
            ["Pure NFCI+Lev (Max Sharpe)", "50/50 Hybrid (Daily Market Backup)"],
            index=0,
            horizontal=False,
            help="Pure NFCI+Lev delivered 0.79 Sharpe on SPY & 1.56 on BTC. 50/50 Hybrid blends unrevised daily market stress (OFR FSI + Dealers + HYG/IEF). Bear Short Disarm always stays pinned to L2_PURE.",
        )

    dom_col = "L2_PURE" if dom_mode.startswith("Pure") else "L2_HYB"
    dom_vel_col = "L2_PURE_VEL" if dom_mode.startswith("Pure") else "L2_HYB_VEL"

    last = df.iloc[-1]
    dom_now, dom_vel = float(last[dom_col]), float(last[dom_vel_col])
    l5_now, l5_vel = float(last["L5_GLOB"]), float(last["L5_VEL"])
    l3_ami_now = float(last["L3_AMIHUD"])
    l3_fix_now = float(last["L3_FIXED"])
    hyg_bad = bool(last["HYG_LT50"])
    cal_turn = bool(last["CAL_TURN"])

    # --- Live Status Alerts ---
    if not status["fred_nfci_ok"]:
        st.warning("FRED NFCI feed unavailable right now — automatically using pure daily market-price fallback (PIT_DOM).")
    if not status["fred_baa10y_ok"]:
        st.warning("FRED BAA10Y unavailable — L3_FIXED is using stitched HYG/IEF credit stress fallback.")
    if cal_turn:
        st.info(
            "**Calendar-Turn Window Active (±2d of Quarter-End / Tax Date):** "
            "Repo spreads and short-term funding routinely spike for 1–3 days due to bank window-dressing. "
            "Automatic SPY/QQQ/BTC/SMH liquidity cuts are paused until the turn clears."
        )

    # --- SECTION 1: TODAY'S ACTION MATRIX ---
    st.markdown("#### 1. What To Do Today (Action Matrix)")
    action_df = build_action_table(last, dom_col, dom_vel, l5_vel)
    st.dataframe(action_df, use_container_width=True, hide_index=True)

    # --- SECTION 2: THE WEATHER GAUGES ---
    st.markdown("#### 2. The Liquidity Gauges")
    g1, g2, g3, g4 = st.columns(4)

    dom_q, dom_desc = quadrant_label(dom_now, dom_vel)
    l5_q, l5_desc = quadrant_label(l5_now, l5_vel)

    with g1:
        st.metric(
            "US Credit & Leverage (SPY / BTC)",
            f"{dom_now:+.2f} σ",
            f"21d Change: {dom_vel:+.2f} σ",
            help="Above -0.5σ = clear. Below -0.5σ = cap SPY to 1x & exit BTC (unless 21d change ≥ +0.35σ).",
        )
        st.caption(f"**{dom_q}** — {dom_desc}")

    with g2:
        st.metric(
            "Global Dollar & FX Carry (QQQ / SMH)",
            f"{l5_now:+.2f} σ",
            f"21d Change: {l5_vel:+.2f} σ",
            help="Below -0.5σ = cap QQQ to 1x when extended/HYG weak. Below -0.75σ + HYG<50D = trim SMH to 0.5x.",
        )
        st.caption(f"**{l5_q}** — {l5_desc}")

    with g3:
        ami_state = "ILLIQUIDITY EXIT" if l3_ami_now <= -0.75 else "NORMAL DEPTH"
        st.metric(
            "Order-Book Illiquidity (L3_AMIHUD)",
            f"{l3_ami_now:+.2f} σ",
            ami_state,
            delta_color="inverse" if l3_ami_now <= -0.75 else "normal",
            help="Pure SPY+HYG Amihud depth (zero FRED lag/truncation). Exits SLV & COPX Donchian ≤ -0.75σ, COPX 200D+2% ≤ -1.00σ.",
        )
        fix_lbl = "⚡ SPIRAL WARNING (≤ -0.75σ)" if l3_fix_now <= -0.75 else "Calm (> -0.75σ)"
        st.caption(f"Macro Equity Spiral (`L3_FIXED`): `{l3_fix_now:+.2f}σ` — **{fix_lbl}**")

    with g4:
        veto_txt = "TRIPPED (Bear Armor ON)" if hyg_bad else "CLEAR (Bull Trend OK)"
        st.metric(
            "Credit Veto (HYG vs. 50D SMA)",
            f"{plumb['hyg_dist_50d']:+.2f}%",
            veto_txt,
            delta_color="inverse" if hyg_bad else "normal",
            help="Required before deep 0.5x equity cuts, SMH trims, or credit-confirmed bear shorts can fire.",
        )
        spread_diag = l5_now - dom_now
        tilt_hint = "Favors QQQ" if spread_diag > 0.35 else ("Favors SPY" if spread_diag < -0.35 else "Balanced 50/50")
        st.caption(f"Read-Only `L5−DOM`: `{spread_diag:+.2f}σ` ({tilt_hint}; static 50/50 stays locked)")

    # --- SECTION 3: LIVE MONEY-MARKET PLUMBING (CONTEXT + Q8 READOUT) ---
    st.markdown("#### 3. Live Money-Market Plumbing & Q8 Anti-QE")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "SOFR − IORB (5d Median)",
        f"{plumb['sofr_iorb_5d']:+.1f} bps" if np.isfinite(plumb["sofr_iorb_5d"]) else "N/A",
        "Watch > +5 bps" if np.isfinite(plumb["sofr_iorb_5d"]) else None,
        delta_color="off",
        help="Overnight funding tightness vs. Fed floor. Persistent readings > +5 bps outside quarter-ends signal scarce bank reserves.",
    )
    w4 = plumb["walcl_4w_pct"]
    q8_tag = f"Q8 WALCL 4w: {w4:+.2f}% ({'QE FLOOD' if (np.isfinite(w4) and w4 >= 3.0) else 'Normal'})" if np.isfinite(w4) else "Q8 N/A"
    p2.metric(
        "Fed Net Liquidity / Q8 WALCL",
        f"${plumb['net_liq_t']:.2f}T" if np.isfinite(plumb["net_liq_t"]) else (f"${plumb['walcl_t']:.2f}T" if np.isfinite(plumb["walcl_t"]) else "N/A"),
        f"13w {plumb['net_liq_13w']:+.1f}% | {q8_tag}" if np.isfinite(plumb["net_liq_13w"]) else q8_tag,
        delta_color="off",
        help="Net Liquidity (WALCL − TGA − RRP) for context; Q8 Anti-QE disarms 42d/continuous shorts when pure WALCL 4w ≥ +3.0% (+2b lag).",
    )
    p3.metric(
        "OFR Financial Stress Index",
        f"{plumb['ofr_fsi']:+.2f}" if np.isfinite(plumb["ofr_fsi"]) else "N/A",
        "Normal (< 0) | Stress (> 0)" if np.isfinite(plumb["ofr_fsi"]) else None,
        delta_color="off",
        help="33-variable US Treasury OFR stress gauge (+2b lag in PIT_DOM).",
    )
    cred_val = plumb["hy_oas"] if np.isfinite(plumb["hy_oas"]) else plumb["baa10y"]
    cred_lbl = "US High-Yield OAS" if np.isfinite(plumb["hy_oas"]) else "Moody's BAA10Y Spread"
    p4.metric(
        cred_lbl,
        f"{cred_val:.2f}%" if np.isfinite(cred_val) else "N/A",
        f"BAA10Y: {plumb['baa10y']:.2f}% | NFCI: {plumb['nfci_raw']:+.2f}" if (np.isfinite(plumb["baa10y"]) and np.isfinite(plumb["nfci_raw"])) else None,
        delta_color="off",
    )

    # --- SECTION 4: INTERACTIVE CHARTS ---
    st.markdown("#### 4. Liquidity Trends & Regime Map")
    ctrl1, ctrl2 = st.columns([2.2, 1.4])
    win_options = ["1Y", "3Y", "5Y", "Full (2000+)"]
    with ctrl1:
        if hasattr(st, "segmented_control"):
            lookback = st.segmented_control("Chart Window", win_options, default="3Y") or "3Y"
        else:
            lookback = st.radio("Chart Window", win_options, index=1, horizontal=True)
    with ctrl2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        show_l3_fixed = st.checkbox(
            "Overlay L3_FIXED (Macro Equity Spiral)",
            value=False,
            help="Overlays continuous Amihud × (BAA10Y+HYG/IEF) spiral used by macro.py (-0.75σ phase boundary).",
        )

    win_map = {"1Y": 252, "3Y": 756, "5Y": 1260, "Full (2000+)": len(df.loc["2000-01-01":])}
    sub = df.iloc[-win_map[lookback]:]

    ch1, ch2 = st.columns([1.65, 1.0])

    with ch1:
        fig_ts = go.Figure()
        fig_ts.add_hrect(y0=-1.0, y1=-0.5, fillcolor="rgba(245, 158, 11, 0.10)", line_width=0, annotation_text="Cap 1x / Exit BTC (-0.5σ)", annotation_position="bottom left")
        fig_ts.add_hrect(y0=-2.6, y1=-1.0, fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, annotation_text="Deep Squeeze / COPX 200D (-1.0σ)", annotation_position="bottom left")
        fig_ts.add_hline(y=0.0, line_color="rgba(148,163,184,0.4)", line_width=1)
        fig_ts.add_hline(y=-0.75, line_color="rgba(245,158,11,0.45)", line_dash="dot", line_width=1)

        fig_ts.add_trace(go.Scatter(x=sub.index, y=sub[dom_col], name="US Credit & Leverage (SPY/BTC)", line=dict(color="#22C55E", width=2.2)))
        fig_ts.add_trace(go.Scatter(x=sub.index, y=sub["L5_GLOB"], name="Global Dollar & FX Carry (QQQ/SMH)", line=dict(color="#38BDF8", width=1.9)))
        fig_ts.add_trace(go.Scatter(x=sub.index, y=sub["L3_AMIHUD"], name="Order-Book Illiquidity (L3_AMIHUD — SLV/COPX)", line=dict(color="#F59E0B", width=1.5, dash="dot")))
        if show_l3_fixed:
            fig_ts.add_trace(go.Scatter(x=sub.index, y=sub["L3_FIXED"], name="Macro Margin Spiral (L3_FIXED — Equity Phase)", line=dict(color="#F43F5E", width=1.4, dash="dash")))

        fig_ts.update_layout(
            title="Liquidity Channels Over Time (Z-Score σ)",
            yaxis_title="Liquidity Z-Score (Higher = Looser)",
            yaxis=dict(range=[-2.6, 2.6]),
            height=430,
            margin=dict(l=10, r=10, t=55, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10.5)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with ch2:
        rec = df.iloc[-252:]
        r_dom, r_dv = rec[dom_col], rec[dom_vel_col]
        r_l5, r_lv = rec["L5_GLOB"], rec["L5_VEL"]

        fig_pp = go.Figure()
        fig_pp.add_hline(y=0.0, line_color="rgba(148,163,184,0.4)", line_width=1)
        fig_pp.add_vline(x=0.0, line_color="rgba(148,163,184,0.4)", line_width=1)
        fig_pp.add_hline(y=0.35, line_color="rgba(56,189,248,0.4)", line_dash="dash", line_width=1)

        fig_pp.add_trace(go.Scatter(x=r_dom, y=r_dv, mode="lines", name="US Credit (1Y Path)", line=dict(color="rgba(34,197,94,0.55)", width=1.6)))
        fig_pp.add_trace(go.Scatter(x=r_l5, y=r_lv, mode="lines", name="Global Dollar (1Y Path)", line=dict(color="rgba(56,189,248,0.55)", width=1.6)))
        fig_pp.add_trace(go.Scatter(x=[dom_now], y=[dom_vel], mode="markers+text", name="US Credit Now", text=["US"], textposition="top center", marker=dict(color="#22C55E", size=12, line=dict(color="white", width=1.5))))
        fig_pp.add_trace(go.Scatter(x=[l5_now], y=[l5_vel], mode="markers+text", name="Global Dollar Now", text=["FX"], textposition="top center", marker=dict(color="#38BDF8", size=12, line=dict(color="white", width=1.5))))

        for xq, yq, txt, col in [
            (1.3, 1.15, "EXPANSION", "#22C55E"),
            (1.3, -1.15, "STALL", "#F59E0B"),
            (-1.3, -1.15, "SQUEEZE", "#EF4444"),
            (-1.3, 1.15, "RESCUE TURN", "#38BDF8"),
        ]:
            fig_pp.add_annotation(x=xq, y=yq, text=f"<b>{txt}</b>", showarrow=False, font=dict(size=10, color=col))

        fig_pp.update_layout(
            title="1-Year Phase Plane (Level vs. 21d Speed)",
            xaxis_title="Current Level (Z-Score σ)",
            yaxis_title="21-Day Speed (ΔZ)",
            xaxis=dict(range=[-2.3, 2.3]),
            yaxis=dict(range=[-1.5, 1.5]),
            height=430,
            margin=dict(l=10, r=10, t=55, b=10),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pp, use_container_width=True)

    # --- SECTION 5: TRANSPARENCY EXPANDER ---
    with st.expander("Under the Hood — Exact Sub-Indicators & Rules (Click to Inspect)"):
        comp_rows = []
        for group_name, series_dict in data["components"].items():
            for label, s in series_dict.items():
                val = float(s.dropna().iloc[-1]) if not s.dropna().empty else np.nan
                is_pct = "WALCL" in label
                disp_v = f"{val:+.2f}%" if (np.isfinite(val) and is_pct) else (f"{val:+.2f}" if np.isfinite(val) else "N/A")
                if not np.isfinite(val):
                    st_lbl = "Offline"
                elif is_pct:
                    st_lbl = "QE Flood (≥ +3.0%)" if val >= 3.0 else "Neutral (< +3.0%)"
                elif "Multiplier" in label:
                    st_lbl = "Elevated Vol" if val > 1.25 else "Normal Vol"
                else:
                    st_lbl = "Loose / Calm" if val >= 0 else "Tight / Stressed"
                comp_rows.append({
                    "Gauge": group_name,
                    "Sub-Indicator": label,
                    "Latest Reading": disp_v,
                    "Status": st_lbl,
                })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        st.markdown(
            """
            **Exact Trigger & Lag Cheat Sheet (GLIQ v2.6):**
- **Normalization:** Rolling 252-day causal Z-score clipped to `±2.5σ`, smoothed with a 5-day median. `> 0` = loose, `≤ -0.5` = tight, `≤ -1.0` = deep squeeze.
- **Publication Lags Enforced (Union-Index Aligned):** Weekly `NFCI` / `NFCILEVERAGE` `+5` trading days; `OFR FSI` `+2` business days; `WALCL` `+2` business days; daily `BAA10Y` `+1` trading day.
- **Two-Channel L3 Split (Zero FRED Truncation):** `L3_AMIHUD` (pure SPY+HYG order-book illiquidity) gates **`SLV` Donchian (`≤ -0.75σ`)**, **`COPX` Donchian (`≤ -0.75σ`)**, and **`COPX 200D+2%` (`≤ -1.00σ`)**. `L3_FIXED` (Amihud × continuous `50/50 BAA10Y + HYG/IEF`) drives the **`-0.75σ` macro equity phase warning** exported to `macro.py`.
- **Velocity Rescue (`Δ21d ≥ +0.35σ`):** Unlocks **`BTC`** and prevents `0.5x` cuts on **`QQQ`** (never applied to `SPY` longs per Guardrail #8). Strictly pinned to `L2_PURE` (`≤ 0.0σ`) for Bear Short Disarming.
- **Q8 Anti-QE (`WALCL 4w ≥ +3.0%`):** Scale-invariant Fed balance-sheet flood trigger exported to `macro.py` (`42d` shorts & `DISARM_CONTINUOUS`).
            """
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Global Liquidity Radar (GLIQ v2.6)", layout="wide")
    render_liquidity_tab()
