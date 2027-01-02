import io
import os
import math
import warnings
warnings.filterwarnings("ignore")

import requests
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from shared_data import load_all_fred
except Exception:
    def load_all_fred(_cache_v=12):
        return {}

# ==============================================================================
# CONSTANTS & UNIFIED SIGNAL REGISTRY (v2.6.1 CORE ENGINE)
# ==============================================================================
CACHE_V = 12
SECTORS = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
XASSET_ETFS = ["SPY", "IWM", "EEM", "HYG", "TLT", "GLD", "USO"]
PEAK_BYPASS_DATE = pd.Timestamp("2026-10-06")
WATCHDOG_FREEZE_DATE = pd.Timestamp("2027-01-02")
COST_BPS = 0.10  # 10 bps round-trip friction on t+1 Open execution

SIGNAL_REGISTRY = {
    # --- TIER 1: VALIDATED CORE (ON BY DEFAULT) ---
    "Top_HighIBS": {
        "tier": 1, "side": "SHORT", "hold": 5, "default_on": True, "requires_vix": False,
        "color": "#FACC15", "symbol": "triangle-down", "size": 13,
        "label": "🔥 [T1] High-IBS Blowoff",
        "summary": "Modern-era bear-rally exhaustion: vertical short-covering squeeze closing at the top of its daily range below the 200-DMA. Exit on Close < 5-DMA, RSI(2) <= 20, or Day 10. Ungated by Anti-QE.",
        "rules": "SPX < SMA200 | Has_OHLC | RSI(2) >= 90 | IBS (Close_Pos) >= 0.80 (10d cooldown)."
    },
    "Top_200D": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#EF4444", "symbol": "triangle-down", "size": 12,
        "label": "🔴 [T1] 200-DMA Reject / Trap",
        "summary": "Bear-regime rally tests falling 200-DMA and prints a red rejection day (or bull-trap poke w/o QE flood).",
        "rules": "SPX < SMA200 (falling or >= Oct 6, 2026) | High/Close tests SMA200 -> Red rejection close + Anti-QE (WALCL 4w < +3.0%, 15d cooldown)."
    },
    "Top_100D": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#F97316", "symbol": "triangle-down", "size": 12,
        "label": "🟠 [T1] 100-DMA Reject",
        "summary": "Bear-regime rally tests falling 100-DMA and prints a red rejection close below it (Anti-QE gated).",
        "rules": "SPX < SMA200 | SMA100 falling (5d) | High tests SMA100 (within 1.5%) -> Red close < SMA100 + Anti-QE (WALCL 4w < +3.0%, 15d cooldown)."
    },
    "Top_RSI50": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#E11D48", "symbol": "triangle-down", "size": 11,
        "label": "🎯 [T1] RSI(14) 50-Wall",
        "summary": "Grinding bear-market RSI(14) rebounds into the 48–56 ceiling and rolls over on a red day (Anti-QE gated).",
        "rules": "SPX < SMA200 | Prior RSI(14) in [48, 56] -> RSI rolls down + Red close + Anti-QE (WALCL 4w < +3.0%, 15d cooldown)."
    },
    "Top_RSI_HighWall": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#EC4899", "symbol": "triangle-down-open", "size": 12,
        "label": "🧱 [T1] RSI(14) Vertical Wall (56–68)",
        "summary": "Vertical bear-market rally overshoot stalling inside RSI(14) 56–68 while rejecting >68 escape-velocity thrusts (13.55 PF bear / #2 Credit-Confirmed short).",
        "rules": "SPX < SMA200 | Prior RSI(14) in (56, 68] -> RSI rolls down + Red close + Anti-QE (WALCL 4w < +3.0%, 15d cooldown)."
    },
    "Top_50VIX": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": True,
        "color": "#B91C1C", "symbol": "x", "size": 11,
        "label": "✖️ [T1] 50-DMA + VIX Turn",
        "summary": "Bear-regime 50-DMA test with VIX turning back up on rejection (Anti-QE gated).",
        "rules": "SPX < SMA200 | High tests SMA50 -> Red close < SMA50 + VIX up + Anti-QE (WALCL 4w < +3.0%, 15d cooldown)."
    },
    "Sig_Top_VixEpi": {
        "tier": 1, "side": "SHORT", "hold": 21, "default_on": True, "requires_vix": True,
        "color": "#C77DFF", "symbol": "triangle-down", "size": 12,
        "label": "🟣 [T1] VIX + Dyn. Epicenter",
        "summary": "VIX floor + 10d SPX bounce while auto-detected 60d worst SPDR sector lags (< -1.5%), gated by Q8 Anti-QE & Credit Confirm (HYG < 50D).",
        "rules": "Bear gate | VIX floor (<=21 or 20d low < 50D) + 10d SPX > +2% & Epicenter 10d RS < -1.5% within 5d + Anti-QE."
    },
    "Bot_VIX_T1": {
        "tier": 1, "side": "LONG", "hold": 21, "default_on": True, "requires_vix": True,
        "color": "#10B981", "symbol": "triangle-up", "size": 12,
        "label": "💎 [T1] VIX Exhaustion T1",
        "summary": "All-weather options-plumbing bottom: VIX/VIX3M inversion + VRP flush rollover.",
        "rules": "(VIX/VIX3M >= 1.05 & VRP >= 10) + (VIX_WICK <= -5% or 5d Armed + VIX down), OR (VIX/VIX3M >= 1.10 & VRP >= 8 & VIX_WICK <= -8%)."
    },
    "Bot_AirPkt": {
        "tier": 1, "side": "LONG", "hold": 21, "default_on": True, "requires_vix": True,
        "color": "#06B6D4", "symbol": "star-diamond", "size": 13,
        "label": "💠 [T1] VIX/RSI Bottom + Air Pocket",
        "summary": "Core VIX or RSI(14) washout firing deep inside the ATH-AVWAP Air Pocket (<= -8%). #1 bear-market long (2.87 PF at 21d).",
        "rules": "(Bot_VIX_T1 or Bot_RSI14_Turn) AND (SPX / ATH-AVWAP - 1) <= -8.0%."
    },
    "Bot_Wave2_VolDiv": {
        "tier": 1, "side": "LONG", "hold": 21, "default_on": True, "requires_vix": False,
        "color": "#0EA5E9", "symbol": "star-triangle-up", "size": 13,
        "label": "🌊 [T1] Wave-2 Vol-Divergence Bottom",
        "summary": "Options-free Wave-2 redemption capitulation (Fixed 21d hold): saturated RV20 with decelerating RV5/RV20 & >=2.5x ATR stretch turning up. OOS validated across 4/4 US eras (1929+) & 5/6 unmasked INTL markets (2.06 PF).",
        "rules": "Prior 3d: RV20 >= 30% & RV5/RV20 <= 0.90 & (SMA20 - Close)/ATR14 >= 2.5 & DD252 <= -15% -> Green close + RSI(2) up (15d cooldown)."
    },
    "Sig_Gen_Bottom": {
        "tier": 1, "side": "LONG", "hold": 42, "default_on": True, "requires_vix": True,
        "color": "#22C55E", "symbol": "diamond", "size": 13,
        "label": "🟩 [T1] Generational Bottom",
        "summary": "Rare cycle-turn milestone requiring deep bear drawdown (<= -15%, < 200D), 60d retest, VIX/RSI divergence, and shock-matched macro peak (Credit peak or >200D Rate-Shock peak).",
        "rules": "SPX < SMA200 + DD252 <= -15% (45d) + 60d low retest + VIX/RSI div + (Credit Peak w/ Tsy Guard OR Rate-Shock Peak >200D) + SPX > SMA10 green day (30d cooldown)."
    },
    "Bot_Flow_VRP6": {
        "tier": 1, "side": "LONG", "hold": 21, "default_on": True, "requires_vix": True,
        "color": "#14B8A6", "symbol": "triangle-up", "size": 12,
        "label": "⚡ [T1] Flow & Vol Bounce (VRP>=6)",
        "summary": "Oversold RSI(2) + 2x ATR stretch gated by VRP >= 6 (3.00 PF 21d / 4.39 PF 5-DMA since 1990).",
        "rules": "(DD <= -10% or VIX > 28) & Extreme RSI(2) & (SMA20 - Close >= 2*ATR14) & (VRP >= 6.0) (10d cooldown)."
    },

    # --- TIER 2: SECONDARY / STRUCTURAL CONTEXT (OFF BY DEFAULT) ---
    "Top_50D_Reject": {
        "tier": 2, "side": "SHORT", "hold": 10, "default_on": False, "requires_vix": False,
        "color": "#FB923C", "symbol": "triangle-down", "size": 11,
        "label": "🛡️ [T2] 50-DMA Failed Rally",
        "summary": "Confirmed bear-rally rollover after kissing a declining 50-DMA. Lone shorting rule that outperformed across both 1968–1982 stagflation and 2022.",
        "rules": "SPX < SMA200 | SMA50 falling (10d) | High >= 98% of SMA50 within prior 3d -> Close < SMA5 (15d cooldown)."
    },
    "Top_AVWAP_ATH": {
        "tier": 2, "side": "SHORT", "hold": 42, "default_on": False, "requires_vix": False,
        "color": "#DC2626", "symbol": "diamond", "size": 11,
        "label": "♦️ [T2] ATH-AVWAP Approach Reject",
        "summary": "Upgraded Approach-From-Below rejection: requires prior air-pocket washout (<= -4% below ATH-AVWAP in 20d) rallying back into trapped supply (RSI >= 48) + Anti-QE (6/6 bear).",
        "rules": "SPX < SMA200 | Dist_AVWAP <= -4% in prior 20d | Prior RSI(14) >= 48 | High tests ATH-AVWAP -> Red close < ATH-AVWAP + Anti-QE (15d cooldown)."
    },
    "Sig_Top_Quiet": {
        "tier": 2, "side": "SHORT", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#FB7185", "symbol": "triangle-down", "size": 11,
        "label": "🔻 [T2] Quiet Complacency Top",
        "summary": "Bear gate + RSI(2) >= 80 on compressed range (<= 0.70x ATR) with depressed VIX.",
        "rules": "Bear gate | RSI(2) >= 80 | Range/ATR <= 0.70 | VIX Z <= -0.50."
    },
    "Sig_VIX_Bottom_T2": {
        "tier": 2, "side": "LONG", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#34D399", "symbol": "triangle-up", "size": 10,
        "label": "❇️ [T2] VIX Exhaustion T2",
        "summary": "Higher-frequency tactical VIX bounce (VIX/3M >= 1.01 + VRP >= 6). Strongest in bull dips.",
        "rules": "(VIX/3M >= 1.01 & VRP >= 6) + (-3% VIX wick or 5d Armed + red VIX close)."
    },
    "Bot_RSI14_Turn": {
        "tier": 2, "side": "LONG", "hold": 42, "default_on": False, "requires_vix": True,
        "color": "#059669", "symbol": "star", "size": 11,
        "label": "🟢 [T2] RSI(14) Washout Turn",
        "summary": "Structural 42d momentum washout: deep RSI(14) <= 30 hooking up with green SPX and red VIX. Feeds Bot_AirPkt.",
        "rules": "RSI(14) <= 30 within prior 3d -> RSI(14) hooks up + Green SPX close + Red VIX close (15d cooldown)."
    },

    # --- TIER 3: LEGACY / AUDIT-ONLY (OFF BY DEFAULT) ---
    "Bot_3Way_LowRV": {
        "tier": 3, "side": "LONG", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#9CA3AF", "symbol": "circle", "size": 9,
        "label": "⚪ [T3] 3-Way Low-RV (Audit)",
        "summary": "Unfiltered 3-way confluence in low vol (RV20 < 22%).",
        "rules": "3-way confluence firing while RV20 < 22%."
    },
    "Top_50D_Raw": {
        "tier": 3, "side": "SHORT", "hold": 21, "default_on": False, "requires_vix": False,
        "color": "#D97706", "symbol": "circle-x", "size": 9,
        "label": "⚪ [T3] Raw 50-DMA Reject",
        "summary": "Raw 50-DMA rejection in bear regime without VIX confirmation (higher whipsaw).",
        "rules": "SPX < SMA200 | High/Close tests SMA50 -> Red rejection close (15d cooldown)."
    },
    "Sig_Top_CrisisBounce": {
        "tier": 3, "side": "SHORT", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#E879F9", "symbol": "triangle-down", "size": 10,
        "label": "⚪ [T3] Crisis Vol-Crush Top",
        "summary": "First red close after violent bear bounce where VIX crushes below realized vol (VRP <= -3). Kept legacy after failing OOS.",
        "rules": "(SPX < SMA200 or VIX Z <= -1.4) & RSI(2) >= 75 & VRP <= -3 within prior 2d -> Red close."
    },
    "Sig_Bot_PanicTurn": {
        "tier": 3, "side": "LONG", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#FDE047", "symbol": "triangle-up", "size": 10,
        "label": "⚪ [T3] Panic Flush Turn",
        "summary": "First green SPX + red VIX after >= 2x ATR panic stretch with inverted VIX curve.",
        "rules": "(SMA20 - Low >= 2*ATR14) & VIX/3M >= 1.02 & VRP >= 6 within prior 3d -> Green SPX + Red VIX."
    },
    "Sig_Top_Squeeze": {
        "tier": 3, "side": "SHORT", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#A855F7", "symbol": "triangle-down", "size": 9,
        "label": "⚪ [T3] Legacy Bear-Rally Squeeze",
        "summary": "Short-term overbought fade (RSI5 >= 70 + BB Z >= 1.05 + VIX Z <= -0.70).",
        "rules": "RSI(5) >= 70 & 20d BB Z >= +1.05 & VIX Z <= -0.70 (21d cooldown)."
    },
    "Sig_Flow_Bounce": {
        "tier": 3, "side": "LONG", "hold": 21, "default_on": False, "requires_vix": False,
        "color": "#EAB308", "symbol": "circle", "size": 9,
        "label": "⚪ [T3] Legacy Flow & Vol Bounce (Raw)",
        "summary": "Unfiltered price-only mean-reversion scalp (6/6 unmasked INTL markets, 1.55 PF). Kept for audit contrast vs Bot_Flow_VRP6.",
        "rules": "DD <= -10% or VIX > 28 | Extreme RSI(2) | 2x ATR stretch below SMA20 (no VRP filter)."
    },
}

# Causal Cross-Asset (7-ETF 5d) & Credit (HYG < 50D SMA) Overlay Badge Routing
BADGE_MODES = {
    "Top_HighIBS":      "credit_confirm",
    "Top_200D":         "credit_confirm",
    "Top_100D":         "credit_confirm",
    "Top_RSI50":        "credit_confirm",
    "Top_RSI_HighWall": "credit_confirm",
    "Top_50VIX":        "credit_confirm",
    "Sig_Top_VixEpi":   "credit_confirm",
    "Top_AVWAP_ATH":    "credit_confirm",
    "Sig_Gen_Bottom":   "xasset_inverse_warn",
    "Bot_VIX_T1":       "xasset_half_size",
    "Bot_Flow_VRP6":    "xasset_half_size",
    "Bot_AirPkt":       "xasset_half_size",
    "Bot_Wave2_VolDiv": "xasset_half_size",
    "Sig_Flow_Bounce":  "xasset_confirm",
    "Bot_3Way_LowRV":   "xasset_confirm",
}
BADGE_MODE_LABELS = {
    "credit_confirm":      "Credit Confirm (HYG < 50D)",
    "xasset_inverse_warn": "Inverse Warning (XAsset 5d Clear)",
    "xasset_half_size":    "Tail Size-Cap (0.5x in XAsset 5d)",
    "xasset_confirm":      "Liquidation Confirm (XAsset 5d ON)",
}
for _sig_k, _b_mode in BADGE_MODES.items():
    if _sig_k in SIGNAL_REGISTRY:
        SIGNAL_REGISTRY[_sig_k]["badge_mode"] = _b_mode

ANALOG_PRESETS = {
    "US: 2000–2002 Dot-Com Bust (^GSPC)": ("^GSPC", "2000-09-01", "2003-06-01", False, "#3b82f6"),
    "US: 2000–2002 Nasdaq CapEx Bust (^IXIC — Price Only)": ("^IXIC", "2000-03-10", "2003-03-31", True, "#60a5fa"),
    "US: 2007–2009 Global Financial Crisis (^GSPC)": ("^GSPC", "2007-10-09", "2009-12-31", False, "#f59e0b"),
    "US: 2022 Rate & Inflation Bear (^GSPC)": ("^GSPC", "2022-01-03", "2023-06-01", False, "#a855f7"),
    "US: 1973–1974 Stagflation (Price Only)": ("^GSPC", "1973-01-11", "1975-06-01", True, "#ec4899"),
    "US: 1929–1932 Great Depression (Price Only)": ("^GSPC", "1929-09-03", "1933-06-01", True, "#ef4444"),
    "Intl: 1989–2003 Japan CapEx Bust (^N225 — Price Only)": ("^N225", "1989-12-29", "2003-06-01", True, "#06b6d4"),
    "Intl: 1997–1998 Asian Crisis (^HSI — Price Only)": ("^HSI", "1997-08-07", "1998-12-31", True, "#eab308"),
    "Intl: 2000–2003 Germany DAX CapEx Bust (^GDAXI — Price Only)": ("^GDAXI", "2000-03-07", "2003-06-01", True, "#8b5cf6"),
    "Intl: 2015–2016 China Onshore A-Shares (000001.SS — Price Only)": ("000001.SS", "2015-06-12", "2016-06-01", True, "#10b981"),
    "Intl: 2015 China Equity/CapEx Bust (FXI — Price Only)": ("FXI", "2015-04-28", "2016-06-01", True, "#14b8a6"),
    "Intl: 2021–2024 China CapEx/Property Unwind (FXI — Price Only)": ("FXI", "2021-02-17", "2025-01-01", True, "#f43f5e"),
}

# ==============================================================================
# CAUSAL MATH, FETCHING & BADGE HELPERS
# ==============================================================================
def to_naive_index(idx, is_intraday=False) -> pd.DatetimeIndex:
    if is_intraday:
        dt = pd.DatetimeIndex(pd.to_datetime(idx, errors="coerce", utc=True))
        return dt.tz_convert("America/New_York").tz_localize(None)
    s = pd.Series(idx).astype(str).str.slice(0, 10)
    return pd.DatetimeIndex(pd.to_datetime(s, format="%Y-%m-%d", errors="coerce"))

def extract_series(df_or_s, col_name=None, is_intraday=False) -> pd.Series:
    if isinstance(df_or_s, pd.Series):
        s = df_or_s.dropna()
    elif col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        s = s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    else:
        s = df_or_s.iloc[:, 0].dropna()
    s = s.copy()
    s.index = to_naive_index(s.index, is_intraday=is_intraday)
    s = s[s.index.notna()]
    return s[~s.index.duplicated(keep="last")].sort_index()

def align_ffill(series, target_index, limit=None) -> pd.Series:
    if series is None or len(series) == 0:
        return pd.Series(np.nan, index=target_index)
    s = series.copy()
    s.index = to_naive_index(s.index, is_intraday=False)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    union_idx = target_index.union(s.index).sort_values()
    return s.reindex(union_idx).ffill(limit=limit).reindex(target_index)

@st.cache_data(ttl=14400, show_spinner=False)
def fetch_fred_safe(series_id: str, _cache_v=CACHE_V) -> pd.Series:
    """Timeout-safe FRED CSV fetcher using requests + DatetimeIndex normalization."""
    try:
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        idx = pd.DatetimeIndex(pd.to_datetime(df.iloc[:, 0], errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s.index = idx.normalize()
        s = s.dropna()
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype=float)

def get_fred_series(fred_dict: dict, series_id: str) -> pd.Series:
    s = fred_dict.get(series_id, pd.Series(dtype=float)) if isinstance(fred_dict, dict) else pd.Series(dtype=float)
    if s is not None and len(s) > 0:
        return s
    return fetch_fred_safe(series_id, _cache_v=CACHE_V)

def zscore_causal(s: pd.Series, win: int = 252, min_periods: int = 60, clip_val: float = 2.5, invert: bool = False) -> pd.Series:
    s_num = pd.to_numeric(s, errors="coerce")
    mu = s_num.rolling(win, min_periods=min_periods).mean()
    sd = s_num.rolling(win, min_periods=min_periods).std(ddof=1).replace(0, np.nan)
    z = ((s_num - mu) / sd).clip(-clip_val, clip_val)
    return -z if invert else z

def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(loss != 0, 100.0)

def calc_ath_avwap(high, low, close, vol) -> pd.Series:
    h, l, c, v = high.values, low.values, close.values, vol.fillna(0).values
    tp = (h + l + c) / 3.0
    avwap = np.full(len(c), np.nan)
    ath, cum_pv, cum_v = -np.inf, 0.0, 0.0
    for i in range(len(c)):
        if np.isnan(c[i]) or np.isnan(h[i]):
            continue
        if h[i] >= ath:
            ath = h[i]
            cum_pv, cum_v = tp[i] * v[i], v[i]
        else:
            cum_pv += tp[i] * v[i]
            cum_v += v[i]
        avwap[i] = cum_pv / cum_v if cum_v > 0 else np.nan
    return pd.Series(avwap, index=close.index)

def debounce(series: pd.Series, cooldown: int = 15) -> pd.Series:
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) > cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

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

def route_systemic_schmitt(score_series: pd.Series, arm_hi: float = 55.0, disarm_lo: float = 40.0) -> pd.Series:
    """v2.6 Schmitt-trigger hysteresis (55/40) for v4.2 structural score routing."""
    vals = score_series.values
    out = np.zeros(len(vals), dtype=bool)
    state = False
    for i, v in enumerate(vals):
        if np.isnan(v):
            out[i] = state
            continue
        if (not state) and v > arm_hi:
            state = True
        elif state and v < disarm_lo:
            state = False
        out[i] = state
    return pd.Series(out, index=score_series.index)

def is_q_end_window(idx: pd.DatetimeIndex) -> pd.Series:
    flags = np.array([
        ((d.month in (3, 6, 9, 12) and d.day >= 24) or (d.month in (1, 4, 7, 10) and d.day <= 5))
        for d in idx
    ], dtype=bool)
    return pd.Series(flags, index=idx)

def summarize_returns(vals) -> dict:
    r = np.array(vals, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return {"N": 0, "Win%": "—", "Avg": "—", "Worst": "—", "PF": "—"}
    pos = r[r > 0].sum()
    neg = abs(r[r < 0].sum())
    pf = pos / neg if neg > 0 else np.inf
    return {
        "N": len(r),
        "Win%": f"{(r > 0).mean() * 100:.1f}%",
        "Avg": f"{r.mean():+.2f}%",
        "Worst": f"{r.min():+.2f}%",
        "PF": f"{pf:.2f}" if np.isfinite(pf) else "inf",
    }

def simulate_analog_trade_returns(df: pd.DataFrame, sig_col: str, side: str, hold: int, rsi68_stop: bool = False) -> pd.Series:
    """Causal t+1 Open -> earlier of RSI(14)>68 exit (optional on shorts) or t+1+hold Open - 10 bps."""
    opens = df["SPX_O"].values
    n = len(df)
    sgn = -1.0 if side == "SHORT" else 1.0
    ex_arr = (df["RSI14"] > 68.0).fillna(False).values if (rsi68_stop and side == "SHORT" and "RSI14" in df.columns) else np.zeros(n, dtype=bool)

    rets, dates = [], []
    for pos in np.where(df[sig_col].fillna(False).values)[0]:
        entry_p = pos + 1
        if pos + 1 + hold >= n:
            continue
        exit_p = pos + 1 + hold
        if rsi68_stop and side == "SHORT":
            for j in range(entry_p, pos + hold):
                if ex_arr[j]:
                    exit_p = j + 1
                    break
        if np.isnan(opens[entry_p]) or np.isnan(opens[exit_p]) or opens[entry_p] <= 0:
            continue
        rets.append(sgn * ((opens[exit_p] / opens[entry_p] - 1.0) * 100.0) - COST_BPS)
        dates.append(df.index[pos])
    return pd.Series(rets, index=dates, dtype=float)

def get_signal_badge(sig_name: str, row: pd.Series):
    """Returns confirming/warning/size-cap badge metadata for a signal on a given bar."""
    mode = SIGNAL_REGISTRY.get(sig_name, {}).get("badge_mode")
    if not mode:
        return None

    if mode == "credit_confirm":
        hyg_b50 = row.get("HYG_Below50", np.nan)
        if pd.isna(hyg_b50):
            return {"bucket": "N/A", "tag": "— Pre-2007 (No HYG)", "tone": "neutral", "size_mult": 1.0}
        if bool(hyg_b50):
            return {"bucket": "CONFIRMED", "tag": "✅ Credit Confirm (HYG < 50D)", "tone": "confirm", "size_mult": 1.0}
        return {"bucket": "WARNED", "tag": "⚠️ Credit Healthy (HYG ≥ 50D — V-Bounce Risk)", "tone": "warn", "size_mult": 1.0}

    ctg = row.get("XAsset_Contag_5d", np.nan)
    if pd.isna(ctg):
        return {"bucket": "N/A", "tag": "— Pre-2007 (No 7-ETF)", "tone": "neutral", "size_mult": 1.0}
    is_ctg = bool(ctg)

    if mode == "xasset_inverse_warn":
        if is_ctg:
            return {"bucket": "WARNED", "tag": "⚠️ XAsset Contagion 5d (5+/7 — Dead-Cat Risk)", "tone": "warn", "size_mult": 0.5}
        return {"bucket": "CONFIRMED", "tag": "✅ XAsset Clear (<5/7)", "tone": "confirm", "size_mult": 1.0}

    if mode == "xasset_half_size":
        if is_ctg:
            return {"bucket": "SIZE_CAP", "tag": "⚠️ Contagion 5d (5+/7) — Cap 0.5x Size", "tone": "size_cap", "size_mult": 0.5}
        return {"bucket": "CONFIRMED", "tag": "✅ XAsset Clear (<5/7) — Full 1.0x Size", "tone": "confirm", "size_mult": 1.0}

    if mode == "xasset_confirm":
        if is_ctg:
            return {"bucket": "CONFIRMED", "tag": "✅ XAsset Liquidation Confirm (5+/7)", "tone": "confirm", "size_mult": 1.0}
        return {"bucket": "WARNED", "tag": "⚠️ Isolated Dip (<5/7 — Unconfirmed)", "tone": "warn", "size_mult": 1.0}

    return None

def compute_hy_oas_nowcast_ols(df: pd.DataFrame) -> str:
    """252-day Rolling OLS nowcast of T+0 HY OAS using Adj Close of HYG & IEI."""
    fallback_str = f"20D {df['HY_SMA20'].iloc[-1]:.2f}%" if "HY_SMA20" in df.columns and pd.notna(df["HY_SMA20"].iloc[-1]) else "N/A"
    if "HY_OAS_RAW" not in df.columns or "HYG_ADJ" not in df.columns or "IEI_ADJ" not in df.columns:
        return fallback_str
    valid_oas = df["HY_OAS_RAW"].dropna()
    if valid_oas.empty:
        return fallback_str
    last_fred_dt = valid_oas.index[-1]
    last = df.iloc[-1]
    if pd.isna(df.loc[last_fred_dt, "HYG_ADJ"]) or pd.isna(df.loc[last_fred_dt, "IEI_ADJ"]):
        return fallback_str

    base_oas = float(valid_oas.iloc[-1])
    r_hyg_live = (float(last["HYG_ADJ"]) / float(df.loc[last_fred_dt, "HYG_ADJ"])) - 1.0
    r_iei_live = (float(last["IEI_ADJ"]) / float(df.loc[last_fred_dt, "IEI_ADJ"])) - 1.0
    paired = pd.DataFrame({
        "oas": valid_oas,
        "hyg": df["HYG_ADJ"].reindex(valid_oas.index),
        "iei": df["IEI_ADJ"].reindex(valid_oas.index),
    }).dropna()
    reg_df = pd.DataFrame({
        "y": paired["oas"].diff(),
        "x1": paired["hyg"].pct_change(),
        "x2": paired["iei"].pct_change(),
    }).dropna().tail(252)

    method_lbl = "OLS"
    if len(reg_df) >= 60:
        beta, _, _, _ = np.linalg.lstsq(reg_df[["x1", "x2"]].values, reg_df["y"].values, rcond=None)
        if beta[0] < 0:
            d_oas_pct = float(beta[0] * r_hyg_live + beta[1] * r_iei_live)
        else:
            method_lbl = "Dur"
            d_oas_pct = 0.80 * ((-r_hyg_live / 3.12) + (r_iei_live / 4.26)) * 100.0
    else:
        method_lbl = "Dur"
        d_oas_pct = 0.80 * ((-r_hyg_live / 3.12) + (r_iei_live / 4.26)) * 100.0

    est_oas = max(0.0, base_oas + d_oas_pct)
    return f"T+0 {method_lbl}: {est_oas:.2f}% ({d_oas_pct * 100.0:+.0f} bps)"

@st.cache_data(ttl=21600, show_spinner=False)
def fetch_cftc_es_am_pct():
    """Weekly CFTC E-mini S&P 500 Asset Manager 3Y Percentile (Background Context Only)."""
    try:
        url = (
            "https://publicreporting.cftc.gov/resource/gpe5-46if.csv"
            "?cftc_contract_market_code=13874A"
            "&$limit=300&$order=report_date_as_yyyy_mm_dd%20DESC"
        )
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df["Report_Date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"])
        df = df.sort_values("Report_Date").drop_duplicates("Report_Date", keep="last")
        oi = pd.to_numeric(df["open_interest_all"], errors="coerce").replace(0, np.nan)
        am_net = (
            pd.to_numeric(df["asset_mgr_positions_long"], errors="coerce")
            - pd.to_numeric(df["asset_mgr_positions_short"], errors="coerce")
        ) / oi * 100.0
        pct3y = am_net.rolling(156, min_periods=52).rank(pct=True) * 100.0
        return float(pct3y.iloc[-1]), df["Report_Date"].iloc[-1].strftime("%Y-%m-%d")
    except Exception:
        return None, None

# ==============================================================================
# REAL-TIME BLIND-OOS SIGNAL WATCHDOG (POST-2027-01-02)
# ==============================================================================
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def evaluate_signal_health(
    sig_name: str,
    hist_returns: pd.Series,
    live_returns: pd.Series,
    haircut_mu: float = 0.65,
    prior_n: int = 6,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Scores blind post-freeze live trades against frozen historical return distributions."""
    h = pd.Series(hist_returns, dtype=float).dropna().values
    lv = pd.Series(live_returns, dtype=float).dropna().values
    k = len(lv)

    if len(h) < 5:
        return {
            "Signal": sig_name, "Hist_N": len(h), "Bench_Avg%": np.nan, "Hist_Wst%": np.nan,
            "Live_N": k, "Live_Avg%": np.nan, "Live_Wst%": np.nan, "CUSUM_LLR": 0.0,
            "Boot_Pct": np.nan, "Prob_Pos%": np.nan, "Status": "⚪ NO BENCH",
            "Size_Mult": 1.0, "Reason": "Insufficient historical triggers (<5).",
        }

    mu_hist = float(np.mean(h))
    sd_hist = float(max(np.std(h, ddof=1), 1.0))
    worst_hist = float(np.min(h))
    mu_bench = max(0.25, mu_hist * haircut_mu)

    if k == 0:
        return {
            "Signal": sig_name, "Hist_N": len(h), "Bench_Avg%": round(mu_bench, 2),
            "Hist_Wst%": round(worst_hist, 2), "Live_N": 0, "Live_Avg%": np.nan,
            "Live_Wst%": np.nan, "CUSUM_LLR": 0.00, "Boot_Pct": np.nan,
            "Prob_Pos%": round(_norm_cdf(mu_bench / (sd_hist / math.sqrt(prior_n))) * 100.0, 1),
            "Status": "⚪ WAITING (0 Live)", "Size_Mult": 1.0,
            "Reason": "No closed live trades post-freeze.",
        }

    # 1. Page's CUSUM / One-Sided SPRT (H1: mu=0 noise vs H0: mu=mu_bench)
    llr = 0.0
    for r in lv:
        step = (mu_bench / (sd_hist ** 2)) * ((mu_bench / 2.0) - float(r))
        llr = max(0.0, llr + step)

    # 2. Distribution-Free Bootstrap Percentile (exact k-trade compounded path)
    rng = np.random.default_rng(seed)
    draws = rng.choice(h, size=(n_boot, k), replace=True)
    sim_cum = np.prod(1.0 + draws / 100.0, axis=1) - 1.0
    live_cum = float(np.prod(1.0 + lv / 100.0) - 1.0)
    boot_pct = float((sim_cum <= live_cum).mean() * 100.0)

    # 3. Bayesian Normal-Normal Posterior P(mu_live > 0)
    live_avg = float(np.mean(lv))
    live_worst = float(np.min(lv))
    mu_post = (prior_n * mu_bench + k * live_avg) / (prior_n + k)
    se_post = sd_hist / math.sqrt(prior_n + k)
    prob_pos = _norm_cdf(mu_post / se_post) * 100.0

    # 4. Instant Trade-#1 Tail-Break Guard
    tail_break = (worst_hist < 0) and (live_worst < worst_hist * 1.25)

    reasons = []
    if tail_break:
        reasons.append(f"Tail Break ({live_worst:+.1f}% < 1.25x hist worst {worst_hist:+.1f}%)")
    if llr >= 2.77:
        reasons.append(f"SPRT Decay (LLR {llr:.2f} >= 2.77)")
    elif llr >= 1.39:
        reasons.append(f"SPRT Watch (LLR {llr:.2f} >= 1.39)")
    if k >= 3 and boot_pct <= 5.0:
        reasons.append(f"Bootstrap <=5th pct ({boot_pct:.1f}%)")
    elif k >= 3 and boot_pct <= 10.0:
        reasons.append(f"Bootstrap <=10th pct ({boot_pct:.1f}%)")
    if prob_pos < 50.0:
        reasons.append(f"Posterior P(>0) = {prob_pos:.0f}%")

    if tail_break or llr >= 2.77 or (k >= 3 and boot_pct <= 5.0) or prob_pos < 50.0:
        status, size_mult = "🔴 RED (SHADOW 0x)", 0.0
    elif llr >= 1.39 or (k >= 3 and boot_pct <= 10.0) or prob_pos < 75.0:
        status, size_mult = "🟡 AMBER (CAP 0.5x)", 0.5
    else:
        status, size_mult = "🟢 GREEN (FULL 1.0x)", 1.0
        reasons.append("Within OOS benchmark envelope")

    return {
        "Signal": sig_name, "Hist_N": len(h), "Bench_Avg%": round(mu_bench, 2),
        "Hist_Wst%": round(worst_hist, 2), "Live_N": k, "Live_Avg%": round(live_avg, 2),
        "Live_Wst%": round(live_worst, 2), "CUSUM_LLR": round(llr, 2),
        "Boot_Pct": round(boot_pct, 1), "Prob_Pos%": round(prob_pos, 1),
        "Status": status, "Size_Mult": size_mult, "Reason": " | ".join(reasons),
    }

def build_live_watchdog_table(hist_df: pd.DataFrame, signal_registry: dict, freeze_date=WATCHDOG_FREEZE_DATE) -> pd.DataFrame:
    """Evaluates all Tier 1 & Tier 2 signals on blind OOS trades (> freeze_date), with optional my_fills.csv delta."""
    fills_df = None
    if os.path.exists("my_fills.csv"):
        try:
            f = pd.read_csv("my_fills.csv")
            if {"Date", "Signal", "Filled_Ret_%"}.issubset(f.columns):
                f["Date"] = to_naive_index(f["Date"])
                fills_df = f.dropna(subset=["Date", "Signal", "Filled_Ret_%"])
        except Exception:
            fills_df = None

    rows = []
    for sig_k, meta in signal_registry.items():
        if sig_k not in hist_df.columns or meta.get("tier", 3) > 2:
            continue
        sgn = -1.0 if meta["side"] == "SHORT" else 1.0
        ret_col = f"Ret_{meta['hold']}d"
        if ret_col not in hist_df.columns:
            continue

        tr = hist_df[hist_df[sig_k].fillna(False)].copy()
        tr["Trade_Ret"] = sgn * tr[ret_col]
        if meta.get("badge_mode") == "credit_confirm" and "HYG_Below50" in tr.columns:
            tr = tr[(tr.index < "2007-04-11") | (tr["HYG_Below50"] == True)]

        base_r = tr.loc[(tr.index >= "1998-01-01") & (tr.index <= freeze_date), "Trade_Ret"].dropna()
        live_r = tr.loc[tr.index > freeze_date, "Trade_Ret"].dropna()

        row = evaluate_signal_health(sig_k, base_r, live_r)
        row["Side"] = meta["side"]
        row["Tier"] = f"T{meta['tier']}"

        if fills_df is not None:
            sub_f = fills_df[(fills_df["Signal"] == sig_k) & (fills_df["Date"] > freeze_date)]
            if not sub_f.empty and not live_r.empty:
                paired = sub_f.set_index("Date")["Filled_Ret_%"].reindex(live_r.index).dropna()
                row["Fill_Delta%"] = round(float((paired - live_r.reindex(paired.index)).mean()), 2) if not paired.empty else np.nan
            else:
                row["Fill_Delta%"] = np.nan
        rows.append(row)

    base_cols = [
        "Side", "Tier", "Signal", "Status", "Size_Mult", "Live_N",
        "Live_Avg%", "Bench_Avg%", "Live_Wst%", "Hist_Wst%",
        "CUSUM_LLR", "Boot_Pct", "Prob_Pos%", "Reason",
    ]
    if fills_df is not None:
        base_cols.insert(8, "Fill_Delta%")
    return pd.DataFrame(rows)[base_cols] if rows else pd.DataFrame()

# ==============================================================================
# GLIQ v2.0 OVERLAY LOADER (PROBES liquidity.py FIRST, INLINE FALLBACK)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def load_gliq_overlays(_cache_v=CACHE_V) -> tuple[pd.DataFrame, str]:
    """
    Loads causal L2_PURE (+5d NFCI+Lev, offline PIT_DOM fallback), L2_PURE_VEL,
    and continuous L3_FIXED (Amihud + 50/50 BAA10Y & HYG/IEF).
    First probes liquidity.py; falls back cleanly to inline computation if unavailable.
    """
    try:
        import liquidity
        df_ext = None
        if hasattr(liquidity, "get_liquidity_series"):
            df_ext = liquidity.get_liquidity_series()
        elif hasattr(liquidity, "load_liquidity_data"):
            res = liquidity.load_liquidity_data()
            df_ext = res.get("df") if isinstance(res, dict) else res
        if isinstance(df_ext, pd.DataFrame) and not df_ext.empty:
            if {"L2_PURE", "L3_FIXED"}.issubset(df_ext.columns) and df_ext["L3_FIXED"].dropna().shape[0] > 3000:
                g = df_ext.copy()
                g.index = to_naive_index(g.index)
                if "L2_PURE_VEL" not in g.columns:
                    g["L2_PURE_VEL"] = g["L2_PURE"] - g["L2_PURE"].shift(21)
                if "PIT_DOM" not in g.columns:
                    g["PIT_DOM"] = g["L2_PURE"]
                return g[["L2_PURE", "PIT_DOM", "L2_PURE_VEL", "L3_FIXED"]], "liquidity.py"
    except Exception:
        pass

    tkrs = ["SPY", "HYG", "VWEHX", "IEF", "VFITX", "XLF", "GS", "MS", "IAI"]
    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        return pd.DataFrame(), "Offline"

    c_all = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
    v_all = raw["Volume"].copy() if (isinstance(raw.columns, pd.MultiIndex) and "Volume" in raw.columns.get_level_values(0)) else pd.DataFrame(index=c_all.index)
    c_all.index = to_naive_index(c_all.index)
    c_all = c_all[~c_all.index.duplicated(keep="last")].sort_index()
    v_all.index = to_naive_index(v_all.index)
    v_all = v_all[~v_all.index.duplicated(keep="last")].sort_index()

    if "SPY" not in c_all.columns:
        return pd.DataFrame(), "Offline"
    days = c_all["SPY"].dropna().index

    def _stitch(chain):
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        return (1.0 + r.fillna(0.0)).cumprod() * 100.0

    px_spy = c_all["SPY"].reindex(days).ffill()
    px_hyg = _stitch(["HYG", "VWEHX"])
    px_ief = _stitch(["IEF", "VFITX"])
    hyg_ief = px_hyg / px_ief.replace(0, np.nan)

    ofr_z = None
    try:
        r_ofr = requests.get("https://www.financialresearch.gov/financial-stress-index/data/fsi.csv", timeout=15)
        r_ofr.raise_for_status()
        _ofr = pd.read_csv(io.StringIO(r_ofr.text))
        _ofr.columns = [c.strip() for c in _ofr.columns]
        _ofr["Date"] = to_naive_index(_ofr["Date"])
        _ofr = _ofr.set_index("Date").sort_index()
        if {"Funding", "United States", "Volatility"}.issubset(_ofr.columns):
            ofr_dom = (
                0.40 * align_ffill(pd.to_numeric(_ofr["Funding"], errors="coerce").dropna(), days).shift(2)
                + 0.35 * align_ffill(pd.to_numeric(_ofr["United States"], errors="coerce").dropna(), days).shift(2)
                + 0.25 * align_ffill(pd.to_numeric(_ofr["Volatility"], errors="coerce").dropna(), days).shift(2)
            )
            ofr_z = zscore_causal(ofr_dom, 252, invert=True)
    except Exception:
        ofr_z = None

    r_dlr = pd.concat([c_all[t].reindex(days).pct_change(fill_method=None) for t in ["GS", "MS", "IAI"] if t in c_all.columns], axis=1).mean(axis=1).fillna(0.0)
    px_dlr = (1.0 + r_dlr).cumprod() * 100.0
    px_xlf = _stitch(["XLF", "SPY"])
    pit_dlr_z = pd.concat([zscore_causal(px_dlr / px_spy, 252), zscore_causal(px_xlf / px_spy, 252)], axis=1).mean(axis=1)
    pit_hyg_z = zscore_causal(hyg_ief, 252)
    pit_parts = [pit_dlr_z, pit_hyg_z] if ofr_z is None else [ofr_z, pit_dlr_z, pit_hyg_z]
    pit_dom = pd.concat(pit_parts, axis=1).mean(axis=1).rolling(5, min_periods=1).median().fillna(0.0)

    nfci = fetch_fred_safe("NFCI", _cache_v=_cache_v)
    lev  = fetch_fred_safe("NFCILEVERAGE", _cache_v=_cache_v)
    if len(nfci) > 250 and len(lev) > 250:
        z_nfci = zscore_causal(align_ffill(nfci, days).shift(5), 252, invert=True)
        z_lev  = zscore_causal(align_ffill(lev,  days).shift(5), 252, invert=True)
        l2_pure = pd.concat([z_nfci, z_lev], axis=1).mean(axis=1).rolling(5, min_periods=1).median().fillna(0.0)
        src_lbl = "Inline GLIQ (FRED+OFR)"
    else:
        l2_pure = pit_dom.copy()
        src_lbl = "Inline GLIQ (PIT_DOM Fallback)"

    def _amihud(tkr: str) -> pd.Series:
        if tkr not in c_all.columns or tkr not in v_all.columns:
            return pd.Series(np.nan, index=days)
        c = c_all[tkr].reindex(days)
        v = v_all[tkr].reindex(days).replace(0, np.nan)
        illiq = (c.pct_change(fill_method=None).abs() / (c * v)).replace([np.inf, -np.inf], np.nan)
        return np.log1p((illiq.rolling(20, min_periods=10).mean() * 1e11).clip(lower=0.0))

    amihud_z = pd.concat([zscore_causal(_amihud("SPY"), 252), zscore_causal(_amihud("HYG"), 252)], axis=1).mean(axis=1).fillna(0.0)
    baa10y = fetch_fred_safe("BAA10Y", _cache_v=_cache_v)
    z_hyg_inv = zscore_causal(hyg_ief, 252, invert=True)
    if len(baa10y) > 250:
        z_baa10y = zscore_causal(align_ffill(baa10y, days).shift(1), 252, invert=False)
        cred_fixed = pd.concat([z_baa10y, z_hyg_inv], axis=1).mean(axis=1).fillna(0.0)
    else:
        cred_fixed = z_hyg_inv.fillna(0.0)

    spy_rv20 = (px_spy.pct_change(fill_method=None).fillna(0.0).rolling(20).std() * np.sqrt(252)).fillna(0.15)
    rv_mult = (1.0 + (spy_rv20 / spy_rv20.rolling(252, min_periods=60).mean().replace(0, np.nan) - 1.0).clip(0.0, 2.0)).fillna(1.0)
    sp_raw = 0.5 * amihud_z + 0.5 * (cred_fixed * rv_mult) + 0.35 * (amihud_z.clip(lower=0.0) * cred_fixed.clip(lower=0.0))
    l3_fixed = (-sp_raw).clip(-2.5, 2.5).rolling(5, min_periods=1).median().fillna(0.0)

    out = pd.DataFrame({
        "L2_PURE": l2_pure,
        "PIT_DOM": pit_dom,
        "L2_PURE_VEL": l2_pure - l2_pure.shift(21),
        "L3_FIXED": l3_fixed,
    }, index=days)
    return out, src_lbl

# ==============================================================================
# SIGNAL ENGINE + v2.6.1 CAUSAL SHORT-DISARM STATE MACHINE
# ==============================================================================
def compute_all_signals(df, sector_df=None, xasset_df=None, gliq_df=None, price_only=False, combo_window=5, cooldown=15, epi_lookback=60):
    """Computes all v2.6.1 Tier 1 Core + Tier 2/3 signals + Causal Cross-Asset, Credit & GLIQ Overlays."""
    d = df.copy()
    d["Has_OHLC"] = ((d["SPX_H"] - d["SPX_L"]).abs() > 1e-8).rolling(20).mean() > 0.5
    d["SMA5"]   = d["SPX"].rolling(5).mean()
    d["SMA10"]  = d["SPX"].rolling(10).mean()
    d["SMA20"]  = d["SPX"].rolling(20).mean()
    d["SMA50"]  = d["SPX"].rolling(50).mean()
    d["SMA100"] = d["SPX"].rolling(100).mean()
    d["SMA200"] = d["SPX"].rolling(200).mean()
    d["DMA50_slope"]  = d["SMA50"].diff(5)
    d["DMA100_slope"] = d["SMA100"].diff(5)
    d["DMA200_slope"] = d["SMA200"].diff(10)

    if "SMA200W" not in d.columns or d["SMA200W"].isna().all():
        weekly_close = d["SPX"].resample("W-FRI").last()
        d["SMA200W"] = weekly_close.rolling(200).mean().reindex(d.index, method="ffill")
    d["Dist_200W"] = (d["SPX"] / d["SMA200W"] - 1.0) * 100.0

    if "AVWAP_ATH" not in d.columns or d["AVWAP_ATH"].isna().all():
        vol_s = d["SPX_VOL"] if "SPX_VOL" in d.columns else pd.Series(0.0, index=d.index)
        has_vol = (vol_s > 0).rolling(60).mean() > 0.5
        d["AVWAP_ATH"] = calc_ath_avwap(d["SPX_H"], d["SPX_L"], d["SPX"], vol_s).where(has_vol)
    d["Dist_AVWAP"] = (d["SPX"] / d["AVWAP_ATH"] - 1.0) * 100.0
    d["Air_Pocket_Active"] = d["Dist_AVWAP"] <= -8.0

    ret1 = d["SPX"].pct_change()
    d["RV5"]  = ret1.rolling(5).std() * np.sqrt(252) * 100.0
    d["RV20"] = ret1.rolling(20).std() * np.sqrt(252) * 100.0
    d["Vol_Ratio_5_20"] = d["RV5"] / d["RV20"].clip(lower=4.0)
    d["Vol_Mult"] = (15.0 / d["RV20"].replace(0, np.nan)).clip(lower=0.25, upper=1.00)

    if "ATR14" not in d.columns or d["ATR14"].isna().all():
        prev_c = d["SPX"].shift(1)
        tr = pd.concat([
            d["SPX_H"] - d["SPX_L"],
            (d["SPX_H"] - prev_c).abs(),
            (d["SPX_L"] - prev_c).abs()
        ], axis=1).max(axis=1)
        d["ATR14"] = tr.rolling(14).mean()
    d["ATR_Stretch"] = (d["SMA20"] - d["SPX"]) / d["ATR14"].replace(0, np.nan)

    if "RSI14" not in d.columns or d["RSI14"].isna().all():
        d["RSI14"] = calc_rsi(d["SPX"], 14)
    if "RSI5" not in d.columns or d["RSI5"].isna().all():
        d["RSI5"] = calc_rsi(d["SPX"], 5)
    if "RSI2" not in d.columns or d["RSI2"].isna().all():
        d["RSI2"] = calc_rsi(d["SPX"], 2)

    rng = (d["SPX_H"] - d["SPX_L"]).replace(0, np.nan)
    d["Close_Pos"] = (d["SPX"] - d["SPX_L"]) / rng
    d["Range_ATR"] = rng / d["ATR14"].replace(0, np.nan)
    d["DD_252"]    = d["SPX"] / d["SPX"].rolling(252, min_periods=20).max() - 1.0
    d["Q_END_WIN"] = is_q_end_window(d.index)

    if not price_only and sector_df is not None and not sector_df.empty:
        sec_aligned = sector_df.reindex(d.index).ffill()
        avail_secs = [s for s in SECTORS if s in sec_aligned.columns]
        rs_df = sec_aligned[avail_secs].div(d["SPX"], axis=0)
        rs_60d = rs_df.pct_change(epi_lookback, fill_method=None).shift(1)
        rs_10d = rs_df.pct_change(10, fill_method=None)

        valid_rows = rs_60d.notna().any(axis=1)
        worst_sec = pd.Series(index=d.index, dtype=object)
        worst_sec.loc[valid_rows] = rs_60d.loc[valid_rows].idxmin(axis=1)
        d["Dyn_Epicenter"] = worst_sec

        col_idx = [avail_secs.index(x) if pd.notna(x) else -1 for x in worst_sec]
        vals_10d = rs_10d.values
        d["Dyn_Epi_RS10d"] = [vals_10d[i, c] if c != -1 else np.nan for i, c in enumerate(col_idx)]
        current_epi = worst_sec.dropna().iloc[-1] if worst_sec.notna().any() else "N/A"
    else:
        d["Dyn_Epicenter"] = "N/A"
        d["Dyn_Epi_RS10d"] = np.nan
        current_epi = "N/A"

    for h in [5, 10, 21, 42]:
        d[f"Ret_{h}d"] = (d["SPX_O"].shift(-(h + 1)) / d["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS

    bear_reg   = d["SPX"] < d["SMA200"]
    dd_60      = d["SPX"] / d["SPX"].rolling(60).max() - 1.0
    early_bear = (d["SPX"] < d["SMA50"]) & (d["DMA50_slope"] < 0) & ((dd_60 <= -0.04) | (d.index >= PEAK_BYPASS_DATE))
    gate_bear  = bear_reg | early_bear

    up_day  = d["SPX"] > d["SPX"].shift(1)
    red_day = d["SPX"] < d["SPX"].shift(1)

    # Scale-Invariant Q8 Anti-QE Gate (Pure WALCL 4w < +3.0%, +2b lag)
    if "WALCL_4w_Pct" in d.columns:
        anti_qe = d["WALCL_4w_Pct"].isna() | (d["WALCL_4w_Pct"] < 3.0)
    else:
        anti_qe = pd.Series(True, index=d.index)
    d["Anti_QE_OK"] = anti_qe

    # --- TIER 1 & TIER 2 TOPS ---
    # 1. High-IBS Blowoff (Tier 1 Core: Ungated 5d scalp)
    d["Top_HighIBS"] = debounce(bear_reg & d["Has_OHLC"] & (d["RSI2"] >= 90.0) & (d["Close_Pos"] >= 0.80), 10)

    # 2. 50-DMA Failed Rally Rejection (Tier 2)
    sma50_dn_10 = d["SMA50"] < d["SMA50"].shift(10)
    kissed_50_3d = ((d["SPX_H"] >= d["SMA50"] * 0.98) & sma50_dn_10).rolling(3).max().fillna(0).astype(bool)
    d["Top_50D_Reject"] = debounce(bear_reg & kissed_50_3d & (d["SPX"] < d["SMA5"]), cooldown)

    # 3. 200-DMA, 100-DMA, RSI50, RSI HighWall (56-68), 50-DMA+VIX, ATH-AVWAP Approach (All Q8 Anti-QE Gated)
    slope_200_ok = (d["DMA200_slope"] < 0) | (d.index >= PEAK_BYPASS_DATE)
    test_200 = bear_reg & slope_200_ok & ((d["SPX_H"] >= d["SMA200"] * 0.985) | (d["SPX_H"].shift(1) >= d["SMA200"].shift(1) * 0.985))
    vix_up = (d["VIX"] > d["VIX"].shift(1)) if (not price_only and "VIX" in d.columns) else pd.Series(False, index=d.index)
    vix_dn = (d["VIX"] < d["VIX"].shift(1)) if (not price_only and "VIX" in d.columns) else pd.Series(False, index=d.index)

    t_200_trap = (
        slope_200_ok & d["Has_OHLC"]
        & (d["SPX_H"] >= d["SMA200"] * 0.99) & (d["SPX_H"] <= d["SMA200"] * 1.025)
        & ((d["Close_Pos"] <= 0.30) | (d["SPX"] < d["SPX_O"]))
        & (vix_up if not price_only else red_day)
        & anti_qe
    )
    d["Top_200D"] = debounce((test_200 & red_day & anti_qe) | t_200_trap, cooldown)

    test_100 = bear_reg & (d["DMA100_slope"] < 0) & ((d["SPX_H"] >= d["SMA100"] * 0.985) | (d["SPX_H"].shift(1) >= d["SMA100"].shift(1) * 0.985))
    d["Top_100D"] = debounce(test_100 & red_day & (d["SPX"] < d["SMA100"]) & anti_qe, cooldown)

    test_avwap = bear_reg & d["AVWAP_ATH"].notna() & (
        (d["SPX_H"] >= d["AVWAP_ATH"] * 0.985) | (d["SPX_H"].shift(1) >= d["AVWAP_ATH"].shift(1) * 0.985)
    ) & (d["SPX"] < d["AVWAP_ATH"])
    was_below_avwap_4 = (d["Dist_AVWAP"] <= -4.0).shift(1).rolling(20, min_periods=1).max().fillna(0).astype(bool)
    d["Top_AVWAP_ATH"] = debounce(test_avwap & red_day & anti_qe & was_below_avwap_4 & (d["RSI14"].shift(1) >= 48.0), cooldown)

    d["Top_RSI50"] = debounce(
        bear_reg & (d["RSI14"].shift(1) >= 48.0) & (d["RSI14"].shift(1) <= 56.0)
        & (d["RSI14"] < d["RSI14"].shift(1)) & red_day & anti_qe, cooldown
    )
    d["Top_RSI_HighWall"] = debounce(
        bear_reg & (d["RSI14"].shift(1) > 56.0) & (d["RSI14"].shift(1) <= 68.0)
        & (d["RSI14"] < d["RSI14"].shift(1)) & red_day & anti_qe, cooldown
    )

    test_50 = bear_reg & ((d["SPX_H"] >= d["SMA50"] * 0.99) | (d["SPX_H"].shift(1) >= d["SMA50"].shift(1) * 0.99)) & (d["SPX"] < d["SMA50"])
    d["Top_50D_Raw"] = debounce(test_50 & red_day, cooldown)
    d["Top_50VIX"]   = debounce(test_50 & red_day & vix_up & anti_qe, cooldown) if not price_only else pd.Series(False, index=d.index)

    # --- TIER 1 BOTTOMS & VIX PLUMBING ---
    if not price_only and "VIX" in d.columns and "VIX3M" in d.columns:
        d["VIX_DMA50"] = d["VIX"].rolling(50).mean()
        d["VVIX_Rollover"] = (d["VVIX"].shift(1) >= 100.0) & (d["VVIX"] < d["VVIX"].shift(1)) if "VVIX" in d.columns else False

        arm_t1  = (d["VIX_Ratio"] >= 1.05) & (d["VRP"] >= 10.0)
        b1_wick = (d["VIX_Ratio"] >= 1.10) & (d["VRP"] >= 8.0) & (d["VIX_WICK"] <= -8.0)
        d["Bot_VIX_T1"] = debounce(
            (arm_t1 & (d["VIX_WICK"] <= -5.0)) | (arm_t1.rolling(5).max().fillna(0).astype(bool) & vix_dn) | b1_wick, cooldown
        )

        c_vix = ((d["VIX_Ratio"].shift(1) >= 1.02) & (d["VIX"].pct_change() < -0.03) & up_day).rolling(5).max().fillna(0).astype(bool)
        c_str = ((d["SPX"].shift(1) < d["SMA50"].shift(1) * 0.95) & up_day).rolling(5).max().fillna(0).astype(bool)
        c_rsi = ((d["RSI14"].shift(1) < 35.0) & (d["RSI14"] > d["RSI14"].shift(1)) & up_day).rolling(5).max().fillna(0).astype(bool)
        raw_3way = c_vix & c_str & c_rsi
        rsi14_armed = (d["RSI14"] <= 30.0).rolling(3).max().fillna(0).astype(bool)
        d["Bot_RSI14_Turn"] = debounce(rsi14_armed & (d["RSI14"] > d["RSI14"].shift(1)) & up_day & vix_dn, 15)
        d["Bot_3Way_LowRV"] = debounce(raw_3way & (d["RV20"] < 22.0), cooldown)
        d["Bot_AirPkt"]     = debounce((d["Bot_VIX_T1"] | d["Bot_RSI14_Turn"]) & d["Air_Pocket_Active"], cooldown)
        d["Armed_Bot_VIX"]  = arm_t1 & ~d["Bot_VIX_T1"]

        # Bug 2 Fix: Wire Q8 anti_qe into Sig_Top_VixEpi (credit_confirm added in BADGE_MODES)
        vix_low = (d["VIX"] <= 21.0) | ((d["VIX"] <= d["VIX"].rolling(20).min()) & (d["VIX"] < d["VIX_DMA50"]))
        r_vix = (gate_bear & vix_low).rolling(combo_window).max().fillna(0).astype(bool)
        dyn_epi_exh = gate_bear & (d["SPX"].pct_change(10, fill_method=None) > 0.02) & (d["Dyn_Epi_RS10d"] < -0.015)
        r_epi = dyn_epi_exh.rolling(combo_window).max().fillna(0).astype(bool)
        d["Sig_Top_VixEpi"] = debounce(r_vix & r_epi & anti_qe, 10)

        d["Sig_Top_Quiet"] = debounce(gate_bear & (d["RSI2"] >= 80.0) & (d["Range_ATR"] <= 0.70) & (d["VIX_Z"] <= -0.50), 10)
        cb_arm = (bear_reg | (d["VIX_Z"] <= -1.40)) & (d["RSI2"] >= 75.0) & (d["VRP"] <= -3.0)
        d["Sig_Top_CrisisBounce"] = debounce(cb_arm.shift(1).rolling(2).max().fillna(0).astype(bool) & red_day, 10)

        panic_day = ((d["SMA20"] - d["SPX_L"]) >= (2.0 * d["ATR14"])) & (d["VIX_Ratio"] >= 1.02) & (d["VRP"] >= 6.0)
        d["Sig_Bot_PanicTurn"] = debounce(panic_day.shift(1).rolling(3).max().fillna(0).astype(bool) & up_day & vix_dn, 10)

        d["Sig_Top_Squeeze"] = debounce((d["RSI5"] >= 70.0) & (d["BB_Z"] >= 1.05) & (d["VIX_Z"] <= -0.70), 21)
        arm_t2 = (d["VIX_Ratio"] >= 1.01) & (d["VRP"] >= 6.0)
        d["Sig_VIX_Bottom_T2"] = debounce((arm_t2 & (d["VIX_WICK"] <= -3.0)) | (arm_t2.rolling(5).max().fillna(0).astype(bool) & vix_dn), 21)

        # Bug 1 Fix: Hardened Sig_Gen_Bottom (Mandatory DD<=-15% & SPX<200D + Rate-Shock >200D Uptrend Guard)
        has_dxy = "DXY" in d.columns and d["DXY"].notna().any()
        has_cred_feed = ("BAA10Y" in d.columns and d["BAA10Y"].notna().any()) or ("HY_OAS" in d.columns and d["HY_OAS"].notna().any())
        if has_dxy and has_cred_feed:
            d["DXY_SMA200"]  = d["DXY"].rolling(200, min_periods=60).mean()
            d["DGS2_SMA200"] = d["DGS2"].rolling(200, min_periods=60).mean() if "DGS2" in d.columns else pd.Series(np.nan, index=d.index)

            # Strictly require genuine >=15% bear drawdown (no VIX>30 peak bypass) AND below 200-DMA
            was_bear_45 = (d["DD_252"] <= -0.15).rolling(45).max() > 0
            spx_retest  = (d["SPX"] <= d["SPX"].rolling(60).min().shift(1) * 1.02).rolling(15).max() > 0
            vix_div     = (d["VIX"] < d["VIX"].rolling(60).max() * 0.90) & (d["VIX"].rolling(60).max() >= 25.0)
            rsi_div     = d["RSI14"] > (d["RSI14"].rolling(60).min() + 4.0)

            # Continuous credit shock & peak with v2.6 Treasury-spike guard
            if "BAA10Y" in d.columns and d["BAA10Y"].notna().any():
                baa_s20 = d["BAA10Y"].rolling(20).mean()
                baa_pk  = (d["BAA10Y"] < baa_s20) & (d["BAA10Y"] <= d["BAA10Y"].rolling(120).max() * 0.92)
                if "BAA_Y" in d.columns and "BAA_AAA" in d.columns:
                    tsy_guard = (d["BAA_Y"] <= d["BAA_Y"].rolling(120).max() * 0.98) | (d["BAA_AAA"] < d["BAA_AAA"].rolling(20).mean())
                    baa_pk = baa_pk & tsy_guard.fillna(True)
                is_cred_baa = d["BAA10Y"].rolling(120).max() >= 2.75
            else:
                baa_pk = pd.Series(False, index=d.index)
                is_cred_baa = pd.Series(False, index=d.index)

            if "HY_OAS" in d.columns and "HY_SMA20" in d.columns:
                hy_pk = (d["HY_OAS"] < d["HY_SMA20"]) & (d["HY_OAS"] <= d["HY_OAS"].rolling(45).max() * 0.92)
                is_cred_hy = d["HY_OAS"].rolling(45).max() >= 6.5
                is_cred = is_cred_hy.where(d["HY_OAS"].notna(), is_cred_baa)
                cred_pk = hy_pk.where(d["HY_OAS"].notna(), baa_pk)
            else:
                is_cred, cred_pk = is_cred_baa, baa_pk

            # Optional Private-Credit Arming Branch (BIZD / BKLN)
            pc_arm = pd.Series(False, index=d.index)
            for pc_col in ["BIZD", "BKLN"]:
                if pc_col in d.columns and d[pc_col].notna().sum() > 250:
                    dd_pc = d[pc_col] / d[pc_col].rolling(252, min_periods=60).max() - 1.0
                    pc_arm |= (dd_pc.rolling(120).min() <= -0.20) & (d[pc_col] >= 1.08 * d[pc_col].rolling(120).min())
            cred_pk = cred_pk | pc_arm

            # Guard rate_pk: only fire when DXY or 2Y actually peaked ABOVE its 200-DMA (hawkish rate shock, not Fed cut cycle)
            dxy_was_uptrend  = d["DXY"].rolling(35).max() > d["DXY_SMA200"]
            dgs2_was_uptrend = (d["DGS2"].rolling(35).max() > d["DGS2_SMA200"]) if "DGS2" in d.columns else pd.Series(False, index=d.index)
            rate_pk = (
                (dxy_was_uptrend & (d["DXY"] < d["DXY_SMA20"]) & (d["DXY"] <= d["DXY"].rolling(35).max() * 0.985))
                | (dgs2_was_uptrend & (d["DGS2"] < d["DGS2_SMA20"]) & (d["DGS2"] <= d["DGS2"].rolling(35).max() - 0.20))
            )

            master_pk = pd.Series(np.where(is_cred.fillna(False), cred_pk.fillna(False), rate_pk.fillna(False)), index=d.index)
            price_turn = (d["SPX"] > d["SMA10"]) & up_day
            gen_core = bear_reg & was_bear_45 & spx_retest & vix_div & rsi_div & price_turn
            d["Sig_Gen_Bottom"] = debounce(gen_core & master_pk, 30)
            d["_Stage_1A"] = debounce(gen_core & rate_pk.fillna(False), 30)
            d["_Stage_1B"] = debounce(gen_core & cred_pk.fillna(False), 30)
            d["_Gen_Master_Pk"] = master_pk
        else:
            d["Sig_Gen_Bottom"] = False
            d["_Stage_1A"] = False
            d["_Stage_1B"] = False
            d["_Gen_Master_Pk"] = False
    else:
        d["VVIX_Rollover"] = False
        for col in [
            "Bot_VIX_T1", "Bot_RSI14_Turn", "Bot_3Way_LowRV", "Bot_AirPkt", "Armed_Bot_VIX",
            "Sig_Top_VixEpi", "Sig_Top_Quiet", "Sig_Top_CrisisBounce", "Sig_Bot_PanicTurn",
            "Sig_Top_Squeeze", "Sig_VIX_Bottom_T2", "Sig_Gen_Bottom", "_Stage_1A", "_Stage_1B", "_Gen_Master_Pk"
        ]:
            d[col] = False

    # --- PRICE-ONLY BOTTOMS (WORKS ON LIVE US + ALL PRICE-ONLY ANALOGS) ---
    mid_bar = (d["SPX_H"] + d["SPX_L"]) / 2.0
    d["Bot_200W_Floor"] = debounce(
        d["SMA200W"].notna() & (d["SPX_L"] <= d["SMA200W"] * 1.015) & up_day & (d["SPX"] >= mid_bar), 20
    )

    deep_stress = (d["DD_252"] <= -0.10) | (d["VIX"] > 28.0 if (not price_only and "VIX" in d.columns) else False)
    rsi2_ext = ((d["RSI2"] < 5.0) & (d["RSI2"].shift(1) < 10.0)) | (d["RSI2"] < 2.5)
    atr_stretch = d["ATR_Stretch"] >= 2.0
    d["Sig_Flow_Bounce"] = debounce(deep_stress & rsi2_ext & atr_stretch, 10)

    if not price_only and "VRP" in d.columns:
        d["Bot_Flow_VRP6"] = debounce(deep_stress & rsi2_ext & atr_stretch & (d["VRP"] >= 6.0), 10)
    else:
        d["Bot_Flow_VRP6"] = False

    # TIER 1 LONG: Wave-2 Vol-Divergence Bottom (Fixed 21d, Options-Free)
    w2_arm = (
        (d["RV20"] >= 30.0)
        & (d["Vol_Ratio_5_20"] <= 0.90)
        & (d["ATR_Stretch"] >= 2.5)
        & (d["DD_252"] <= -0.15)
    )
    d["Bot_Wave2_VolDiv"] = debounce(
        w2_arm.shift(1).rolling(3).max().fillna(0).astype(bool) & up_day & (d["RSI2"] > d["RSI2"].shift(1)),
        cooldown
    )

    d["Armed_Top_Struct"] = (test_200 | test_100 | (test_avwap & was_below_avwap_4 & (d["RSI14"] >= 48.0))) & ~red_day

    # --- CAUSAL CROSS-ASSET CONTAGION, CREDIT & GLIQ OVERLAYS ---
    x_base_cols = [
        "XAsset_Count", "XAsset_5of7", "XAsset_Contag_5d",
        "XAsset_DashCash", "XAsset_DashCash_5d", "HYG_SMA50", "HYG_Below50",
    ] + [f"XS_{t}" for t in XASSET_ETFS]

    if not price_only and xasset_df is not None and not xasset_df.empty:
        xa_aligned = xasset_df.reindex(d.index).ffill(limit=2)
        for col in x_base_cols:
            d[col] = xa_aligned[col] if col in xa_aligned.columns else np.nan
    else:
        for col in x_base_cols:
            d[col] = np.nan

    g_cols = ["L2_PURE", "PIT_DOM", "L2_PURE_VEL", "L3_FIXED"]
    if not price_only and gliq_df is not None and not gliq_df.empty:
        ga_aligned = gliq_df.reindex(d.index).ffill(limit=2)
        for col in g_cols:
            d[col] = ga_aligned[col] if col in ga_aligned.columns else np.nan
    else:
        for col in g_cols:
            d[col] = np.nan

    # --- v2.6 CAUSAL BEAR-ARMING & SPLIT SHORT-DISARM STATE MACHINE ---
    if not price_only:
        d = compute_short_disarm_state(d)
    else:
        for col in ["BUST_ARMED", "DISARM_TACTICAL", "DISARM_CONTINUOUS", "L2_VEL_RESCUE", "S1_TACT_DISARM", "S1_CONT_DISARM", "S2_ONEWAY_LATCH", "T1_LOCK_21D"]:
            d[col] = False
        d["DISARM_TACT_REASON"] = "Price-Only Analog"
        d["DISARM_CONT_REASON"] = "Price-Only Analog"

    return d, current_epi

def compute_short_disarm_state(df: pd.DataFrame, v4_2_score: pd.Series = None) -> pd.DataFrame:
    """v2.6 Section 3 Causal Bear-Arming (bust_armed) & Split Disarm Machine."""
    d = df.copy()
    n = len(d)
    spx_buf200 = sma_buf_gate(d["SPX"], 200, 0.98, 1.02)

    if v4_2_score is not None and v4_2_score.notna().any():
        sys_branch = route_systemic_schmitt(v4_2_score.reindex(d.index).ffill(), 55.0, 40.0)
    else:
        baa_hi = (d["BAA10Y"].rolling(120).max() >= 2.75) if "BAA10Y" in d.columns else pd.Series(False, index=d.index)
        vix_hi = (d["VIX"].rolling(120).max() >= 38.0) if "VIX" in d.columns else pd.Series(False, index=d.index)
        sys_branch = (baa_hi | vix_hi).fillna(False)

    s1a = d["_Stage_1A"].fillna(False) if "_Stage_1A" in d.columns else pd.Series(False, index=d.index)
    s1b = d["_Stage_1B"].fillna(False) if "_Stage_1B" in d.columns else pd.Series(False, index=d.index)
    stage_1_routed = pd.Series(np.where(sys_branch, s1b, s1a), index=d.index, dtype=bool)
    d["Stage_1_Routed"] = stage_1_routed

    bust_arr = np.zeros(n, dtype=bool)
    s1_tact_arr = np.zeros(n, dtype=bool)
    s1_cont_arr = np.zeros(n, dtype=bool)
    s2_latch_arr = np.zeros(n, dtype=bool)

    spx_v = d["SPX"].values
    s20_v = d["SMA20"].values
    s50_v = d["SMA50"].values
    s200_v = d["SMA200"].values
    dd_v = d["DD_252"].values
    buf_v = spx_buf200.values
    s1_v = stage_1_routed.values
    spx_20d_up = (d["SPX"] > d["SPX"].shift(20)).fillna(False).values

    bust_st = False
    s1_armed = False
    s1_seen_in_bear = False
    tact_rem = 0
    cont_rem = 0
    s2_latched = False

    for i in range(n):
        c_i, m200_i = spx_v[i], s200_v[i]
        if pd.notna(m200_i) and c_i > m200_i:
            bust_st = False
            s1_armed = False
            s1_seen_in_bear = False
            tact_rem = 0
            cont_rem = 0
            s2_latched = False
        elif (not buf_v[i]) and pd.notna(dd_v[i]) and (dd_v[i] <= -0.15):
            bust_st = True

        if s1_v[i]:
            s1_armed = True
            s1_seen_in_bear = True
            cont_rem = 60

        if s1_armed and pd.notna(s20_v[i]) and c_i > s20_v[i]:
            tact_rem = 60
            s1_armed = False

        if s1_seen_in_bear and (not s2_latched) and pd.notna(s50_v[i]) and (c_i > s50_v[i]) and spx_20d_up[i]:
            s2_latched = True

        bust_arr[i] = bust_st
        s1_tact_arr[i] = tact_rem > 0
        s1_cont_arr[i] = cont_rem > 0
        s2_latch_arr[i] = s2_latched

        if tact_rem > 0:
            tact_rem -= 1
        if cont_rem > 0:
            cont_rem -= 1

    d["BUST_ARMED"]      = bust_arr
    d["S1_TACT_DISARM"]  = s1_tact_arr
    d["S1_CONT_DISARM"]  = s1_cont_arr
    d["S2_ONEWAY_LATCH"] = s2_latch_arr

    hyg_healthy = (d["HYG_Below50"] == False) if "HYG_Below50" in d.columns else pd.Series(False, index=d.index)
    l2_p = d["L2_PURE"] if "L2_PURE" in d.columns else pd.Series(np.nan, index=d.index)
    l2_v = d["L2_PURE_VEL"] if "L2_PURE_VEL" in d.columns else pd.Series(np.nan, index=d.index)
    d["L2_VEL_RESCUE"] = ((l2_v >= 0.35) & (l2_p <= 0.0)).fillna(False)

    t1_any = (
        d["Bot_VIX_T1"].fillna(False)
        | d["Bot_RSI14_Turn"].fillna(False)
        | d["Bot_AirPkt"].fillna(False)
        | d["Bot_Wave2_VolDiv"].fillna(False)
    )
    d["T1_LOCK_21D"] = t1_any.rolling(21, min_periods=1).max().fillna(0).astype(bool)
    qe_flood = ~d["Anti_QE_OK"].fillna(True)

    d["DISARM_TACTICAL"]   = (hyg_healthy.fillna(False) | d["L2_VEL_RESCUE"] | d["S1_TACT_DISARM"]).astype(bool)
    d["DISARM_CONTINUOUS"] = (d["T1_LOCK_21D"] | d["S1_CONT_DISARM"] | d["S2_ONEWAY_LATCH"] | d["L2_VEL_RESCUE"] | qe_flood).astype(bool)

    t_reasons, c_reasons = [], []
    if not bool(d["BUST_ARMED"].iloc[-1]):
        t_reasons.append("Not Bust-Armed (DD > -15% or >200D)")
        c_reasons.append("Not Bust-Armed (DD > -15% or >200D)")
    if bool(hyg_healthy.iloc[-1]):
        t_reasons.append("HYG ≥ 50D (Credit Healthy)")
    if bool(d["L2_VEL_RESCUE"].iloc[-1]):
        t_reasons.append("L2_PURE Velocity Rescue (Δ21d ≥ +0.35σ)")
        c_reasons.append("L2_PURE Velocity Rescue (Δ21d ≥ +0.35σ)")
    if bool(d["S1_TACT_DISARM"].iloc[-1]):
        t_reasons.append("Stage 1 -> SPX>20D 60td Latch")
    if bool(d["T1_LOCK_21D"].iloc[-1]):
        c_reasons.append("T1 21d Lockout Active")
    if bool(d["S1_CONT_DISARM"].iloc[-1]):
        c_reasons.append("Stage 1 60td Immediate Latch")
    if bool(d["S2_ONEWAY_LATCH"].iloc[-1]):
        c_reasons.append("Stage 2 One-Way Latch")
    if bool(qe_flood.iloc[-1]):
        c_reasons.append("Q8 QE Flood (WALCL 4w ≥ +3.0%)")

    d["DISARM_TACT_REASON"] = " | ".join(t_reasons) if t_reasons else "All Tactical Gates Clear"
    d["DISARM_CONT_REASON"] = " | ".join(c_reasons) if c_reasons else "All Continuous Gates Clear"
    return d

# ==============================================================================
# DATA LOADERS (CACHED, _cache_v=12)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_sector_etfs(_cache_v=CACHE_V):
    raw = yf.download(SECTORS, start="1999-01-01", auto_adjust=True, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    frames = {sec: extract_series(close_df, sec) for sec in SECTORS if sec in close_df.columns}
    return pd.concat(frames, axis=1).sort_index().ffill() if frames else pd.DataFrame()

@st.cache_data(ttl=120, show_spinner=False)
def load_xasset_etfs(_cache_v=CACHE_V):
    """Causal 7-ETF Cross-Asset Liquidation (XAsset_5of7, Dash-for-Cash) & HYG 50-DMA credit gate."""
    raw = yf.download(XASSET_ETFS, start="2007-01-01", auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()

    close_df = raw["Close"] if "Close" in raw else raw
    high_df  = raw["High"]  if "High"  in raw else close_df
    low_df   = raw["Low"]   if "Low"   in raw else close_df
    if "SPY" not in close_df.columns:
        return pd.DataFrame()

    spy_c = extract_series(close_df, "SPY")
    out = pd.DataFrame(index=spy_c.index)
    str_flags = pd.DataFrame(index=out.index, dtype=bool)
    valid_flags = pd.DataFrame(index=out.index, dtype=bool)

    for t in XASSET_ETFS:
        if t not in close_df.columns:
            valid_flags[t] = False
            str_flags[t] = False
            continue
        c = extract_series(close_df, t).reindex(out.index)
        h = extract_series(high_df, t).reindex(out.index).fillna(c)
        l = extract_series(low_df, t).reindex(out.index).fillna(c)
        ema10 = c.ewm(span=10, adjust=False).mean()
        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rsi5 = calc_rsi(c, 5)

        is_valid = c.notna() & atr14.notna() & rsi5.notna()
        valid_flags[t] = is_valid
        stretched = ((rsi5 < 30.0) & (c < (ema10 - 1.0 * atr14))).fillna(False)
        str_flags[t] = stretched
        out[f"XS_{t}"] = stretched.where(is_valid)

        if t == "HYG":
            hyg_sma50 = c.rolling(50).mean()
            out["HYG_SMA50"] = hyg_sma50
            out["HYG_Below50"] = (c < hyg_sma50).where(hyg_sma50.notna())

    all7_valid = valid_flags.all(axis=1)
    x_cnt = str_flags.sum(axis=1)
    raw_5of7 = str_flags["SPY"] & (x_cnt >= 5)
    raw_dash = str_flags["SPY"] & str_flags["TLT"] & str_flags["GLD"]

    out["XAsset_Count"]       = x_cnt.where(all7_valid)
    out["XAsset_5of7"]        = raw_5of7.where(all7_valid)
    out["XAsset_Contag_5d"]   = raw_5of7.rolling(6, min_periods=1).max().fillna(0).astype(bool).where(all7_valid)
    out["XAsset_DashCash"]    = raw_dash.where(all7_valid)
    out["XAsset_DashCash_5d"] = raw_dash.rolling(6, min_periods=1).max().fillna(0).astype(bool).where(all7_valid)
    return out

@st.cache_data(ttl=86400, show_spinner=False)
def load_price_only_analog(ticker: str, start_date: str, end_date: str, _cache_v=CACHE_V):
    warmup = (pd.to_datetime(start_date) - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    fetch_end = (pd.to_datetime(end_date) + pd.DateOffset(months=3)).strftime("%Y-%m-%d")
    raw = yf.download(ticker, start=warmup, end=fetch_end, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    close_df = raw["Close"] if "Close" in raw else raw
    c = extract_series(close_df, ticker if isinstance(close_df, pd.DataFrame) and ticker in close_df.columns else None)
    d = pd.DataFrame(index=c.index)
    d["SPX"] = c
    for fld, col in [("Open", "SPX_O"), ("High", "SPX_H"), ("Low", "SPX_L")]:
        if fld in raw:
            sub = raw[fld]
            d[col] = extract_series(sub, ticker if isinstance(sub, pd.DataFrame) and ticker in sub.columns else None).reindex(d.index).fillna(d["SPX"])
        else:
            d[col] = d["SPX"]
    if "Volume" in raw:
        sub_v = raw["Volume"]
        d["SPX_VOL"] = extract_series(sub_v, ticker if isinstance(sub_v, pd.DataFrame) and ticker in sub_v.columns else None).reindex(d.index).fillna(0.0)
    else:
        d["SPX_VOL"] = 0.0
    d, _ = compute_all_signals(d, sector_df=None, xasset_df=None, gliq_df=None, price_only=True)
    return d.loc[(d.index >= start_date) & (d.index <= end_date)]

@st.cache_data(ttl=120, show_spinner=False)
def load_live_data(_cache_v=CACHE_V):
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VVIX", "DX-Y.NYB",
        "GC=F", "SI=F", "HYG", "IEI", "TLT", "^TNX",
        "SPY", "IVE", "IVW", "BIZD", "BKLN"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    adj_df   = raw["Adj Close"] if "Adj Close" in raw else close_df
    fred = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VVIX": "VVIX",
        "^TNX": "TNX", "DX-Y.NYB": "DXY", "GC=F": "GOLD", "SI=F": "SILVER",
        "HYG": "HYG", "IEI": "IEI", "TLT": "TLT", "SPY": "SPY",
        "IVE": "IVE", "IVW": "IVW", "BIZD": "BIZD", "BKLN": "BKLN"
    }
    for k, v in col_map.items():
        df[v] = extract_series(close_df, k).reindex(df.index) if k in close_df.columns else np.nan

    df["HYG_ADJ"] = extract_series(adj_df, "HYG").reindex(df.index) if "HYG" in adj_df.columns else df["HYG"]
    df["IEI_ADJ"] = extract_series(adj_df, "IEI").reindex(df.index) if "IEI" in adj_df.columns else df["IEI"]

    df["SPX_O"] = extract_series(raw["Open"], "^GSPC").reindex(df.index) if ("Open" in raw and "^GSPC" in raw["Open"].columns) else df["SPX"]
    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC").reindex(df.index)
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC").reindex(df.index)
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    df["VIX_H"]   = extract_series(raw["High"], "^VIX").reindex(df.index) if ("High" in raw and "^VIX" in raw["High"].columns) else df["VIX"]
    df["SPX_VOL"] = extract_series(raw["Volume"], "^GSPC").reindex(df.index) if ("Volume" in raw and "^GSPC" in raw["Volume"].columns) else 0.0

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"), ("BAA10Y", "BAA10Y"), ("BAA", "BAA_Y"), ("AAA", "AAA_Y"),
        ("DFII10", "DFII10"), ("DGS10", "DGS10"), ("DGS2", "DGS2"), ("T10Y2Y", "T10Y2Y"),
        ("WALCL", "WALCL"), ("WTREGEN", "TGA"), ("RRPONTSYD", "RRP"),
    ]:
        s = get_fred_series(fred, sid)
        if col == "HY_OAS":
            df["HY_OAS_RAW"] = s.reindex(df.index) if len(s) else np.nan
        df[col] = align_ffill(s, df.index)

    hy_raw = df["HY_OAS_RAW"].copy()
    df = df.ffill().dropna(subset=["SPX", "VIX"])
    df["HY_OAS_RAW"] = hy_raw.reindex(df.index)

    if "TNX" in df.columns and df["TNX"].notna().any():
        df["DGS10"] = df["TNX"].combine_first(df["DGS10"])

    df["T10Y2Y"]        = df["T10Y2Y"].fillna(df["DGS10"] - df["DGS2"])
    df["DGS10_CHG_BP"]  = df["DGS10"].diff() * 100.0
    df["T10Y2Y_CHG_BP"] = df["T10Y2Y"].diff() * 100.0
    df["BAA_AAA"]       = df["BAA_Y"] - df["AAA_Y"]

    df["WALCL_B"]      = (df["WALCL"] / 1000.0).shift(2)
    df["WALCL_4w_Pct"] = df["WALCL_B"].pct_change(20) * 100.0
    df["Net_Liq_B"]    = (df["WALCL"] / 1000.0) - (df["TGA"] / 1000.0) - df["RRP"].fillna(0.0)
    df["Liq_4w_B"]     = df["Net_Liq_B"].diff(20)

    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["STD20"]  = df["SPX"].rolling(20).std()
    df["BB_Z"]   = (df["SPX"] - df["SMA20"]) / df["STD20"].replace(0, np.nan)
    df["RV20"]   = df["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    df["VRP"]    = df["VIX"] - df["RV20"]

    df["VIX_Ratio"]  = df["VIX"] / df["VIX3M"]
    df["VIX_WICK"]   = (df["VIX"] / df["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    df["VIX_SMA20"]  = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]  = df["VIX"].rolling(20).std()
    df["VIX_Z"]      = (df["VIX"] - df["VIX_SMA20"]) / df["VIX_STD20"].replace(0, np.nan)

    df["IVE_IVW"]    = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"] = df["IVE_IVW"].rolling(20).mean()
    df["HY_SMA20"]   = df["HY_OAS"].rolling(20).mean()
    df["TIPS_SMA20"] = df["DFII10"].rolling(20).mean()
    df["DGS2_SMA20"] = df["DGS2"].rolling(20).mean()
    df["DXY_SMA20"]  = df["DXY"].rolling(20).mean()
    df["GSR"]        = df["GOLD"] / df["SILVER"]
    return df

@st.cache_data(ttl=120, show_spinner=False)
def load_intraday_tape():
    try:
        raw = yf.download(["^GSPC", "^VIX"], period="5d", interval="15m", auto_adjust=False, progress=False)
        if raw.empty or "Close" not in raw:
            return None
        vix_c = extract_series(raw["Close"], "^VIX", is_intraday=True)
        if vix_c.empty:
            return None
        return {
            "vix_now": float(vix_c.iloc[-1]),
            "timestamp": vix_c.index[-1].strftime("%Y-%m-%d %H:%M"),
        }
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def load_historical_signals(_cache_v=CACHE_V):
    raw_spx   = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod   = yf.download(["^VIX", "^VIX3M", "^VVIX", "DX-Y.NYB", "SPY", "BIZD", "BKLN"], start="1990-01-01", auto_adjust=False, progress=False)
    sector_df = load_sector_etfs(_cache_v=_cache_v)
    xasset_df = load_xasset_etfs(_cache_v=_cache_v)
    gliq_df, _ = load_gliq_overlays(_cache_v=_cache_v)
    fred      = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]     = spx_c
    h["SPX_O"]   = extract_series(raw_spx, "Open").reindex(h.index).fillna(spx_c) if "Open" in raw_spx else spx_c
    h["SPX_H"]   = extract_series(raw_spx, "High").reindex(h.index).fillna(spx_c)
    h["SPX_L"]   = extract_series(raw_spx, "Low").reindex(h.index).fillna(spx_c)
    h["SPX_VOL"] = extract_series(raw_spx, "Volume").reindex(h.index).fillna(0.0) if "Volume" in raw_spx else 0.0

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [
        ("^VIX", "VIX"), ("^VIX3M", "VIX3M"), ("^VVIX", "VVIX"),
        ("DX-Y.NYB", "DXY"), ("SPY", "SPY"), ("BIZD", "BIZD"), ("BKLN", "BKLN")
    ]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

    h["VIX_H"] = extract_series(raw_mod["High"], "^VIX").reindex(h.index) if ("High" in raw_mod and "^VIX" in raw_mod["High"].columns) else h["VIX"]

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"), ("BAA10Y", "BAA10Y"), ("BAA", "BAA_Y"), ("AAA", "AAA_Y"),
        ("DGS2", "DGS2"), ("WALCL", "WALCL"), ("WTREGEN", "TGA"), ("RRPONTSYD", "RRP")
    ]:
        s = get_fred_series(fred, sid)
        h[col] = align_ffill(s, h.index, limit=25 if sid in ("BAA", "AAA", "WALCL", "WTREGEN") else 15)

    h["BAA10Y"]       = h["BAA10Y"].shift(1)
    h["BAA_Y"]        = h["BAA_Y"].shift(21)
    h["BAA_AAA"]      = (h["BAA_Y"] - h["AAA_Y"].shift(21))
    h["WALCL_B"]      = (h["WALCL"] / 1000.0).shift(2)
    h["WALCL_4w_Pct"] = h["WALCL_B"].pct_change(20) * 100.0
    h["Net_Liq_B"]    = (h["WALCL"] / 1000.0) - (h["TGA"] / 1000.0) - h["RRP"].fillna(0.0)
    h["Liq_4w_B"]     = h["Net_Liq_B"].diff(20)

    h["SMA20"]      = h["SPX"].rolling(20).mean()
    h["STD20"]      = h["SPX"].rolling(20).std()
    h["BB_Z"]       = (h["SPX"] - h["SMA20"]) / h["STD20"].replace(0, np.nan)
    h["VIX_Ratio"]  = h["VIX"] / h["VIX3M"]
    h["VIX_WICK"]   = (h["VIX"] / h["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    h["VIX_SMA20"]  = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]  = h["VIX"].rolling(20).std()
    h["VIX_Z"]      = (h["VIX"] - h["VIX_SMA20"]) / h["VIX_STD20"].replace(0, np.nan)
    h["HY_SMA20"]   = h["HY_OAS"].rolling(20).mean()
    h["DXY_SMA20"]  = h["DXY"].rolling(20).mean()
    h["DGS2_SMA20"] = h["DGS2"].rolling(20).mean()
    h["RV20"]       = h["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    h["VRP"]        = h["VIX"] - h["RV20"]

    h, _ = compute_all_signals(h, sector_df=sector_df, xasset_df=xasset_df, gliq_df=gliq_df, price_only=False)
    return h

def build_spx_chart(
    df: pd.DataFrame,
    active_signals: list,
    title: str,
    price_only: bool = False,
    short_filter_mode: str = "Dim Unconfirmed/Disarmed",
) -> go.Figure:
    has_vix_ratio = (not price_only) and ("VIX_Ratio" in df.columns) and df["VIX_Ratio"].notna().any()
    has_vix_spot  = (not price_only) and (not has_vix_ratio) and ("VIX" in df.columns) and df["VIX"].notna().any()
    show_vol_pane = has_vix_ratio or has_vix_spot

    rows = 2 if show_vol_pane else 1
    row_heights = [0.73, 0.27] if show_vol_pane else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=row_heights)

    fig.add_trace(go.Scatter(x=df.index, y=df["SPX"], name="Close", line=dict(color="#E5E7EB", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA200"], name="200-DMA", line=dict(color="#F59E0B", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA100"], name="100-DMA", line=dict(color="#A855F7", width=1.0, dash="dot")), row=1, col=1)

    if "SMA200W" in df.columns and df["SMA200W"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA200W"], name="200W-SMA (Policy Floor)", line=dict(color="#3B82F6", width=1.4, dash="dash")), row=1, col=1)
    if "AVWAP_ATH" in df.columns and df["AVWAP_ATH"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["AVWAP_ATH"], name="ATH-AVWAP", line=dict(color="#06B6D4", width=1.2, dash="dashdot")), row=1, col=1)

    for sig in active_signals:
        if sig not in df.columns:
            continue
        meta = SIGNAL_REGISTRY[sig]
        pts = df[df[sig].fillna(False)]
        if pts.empty:
            continue

        is_open_sym = str(meta["symbol"]).endswith("-open")
        mk_line = dict(width=2.2, color=meta["color"]) if is_open_sym else dict(width=0.9, color="#111827")

        # Separate active vs. unconfirmed/disarmed shorts when not price-only
        if (not price_only) and (meta["side"] == "SHORT") and (short_filter_mode != "Show All"):
            hyg_healthy_m = (pts["HYG_Below50"] == False) if "HYG_Below50" in pts.columns else pd.Series(False, index=pts.index)
            disarm_m = pts["DISARM_TACTICAL"].fillna(False).astype(bool) if "DISARM_TACTICAL" in pts.columns else pd.Series(False, index=pts.index)
            blocked_m = hyg_healthy_m.fillna(False) | disarm_m
            pts_active  = pts[~blocked_m]
            pts_blocked = pts[blocked_m]
        else:
            pts_active  = pts
            pts_blocked = pts.iloc[0:0]

        def _plot_pts(sub_pts: pd.DataFrame, opacity: float, show_leg: bool, status_note: str):
            if sub_pts.empty:
                return
            y_vals = sub_pts["SPX_H"] * 1.012 if meta["side"] == "SHORT" else sub_pts["SPX_L"] * 0.988
            badge_texts = [
                ((get_signal_badge(sig, r)["tag"] if get_signal_badge(sig, r) else "—") + status_note)
                for _, r in sub_pts.iterrows()
            ]
            custom_arr = np.column_stack([sub_pts["SPX"].values, np.array(badge_texts, dtype=object)])
            fig.add_trace(go.Scatter(
                x=sub_pts.index, y=y_vals, mode="markers", name=meta["label"], showlegend=show_leg,
                marker=dict(color=meta["color"], symbol=meta["symbol"], size=meta["size"], opacity=opacity, line=mk_line),
                hovertemplate=(
                    f"<b>{sig} (T{meta['tier']} {meta['side']})</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>Close: %{customdata[0]:,.2f}<br>"
                    "Overlay: %{customdata[1]}<extra></extra>"
                ),
                customdata=custom_arr,
            ), row=1, col=1)

        _plot_pts(pts_active, opacity=1.0, show_leg=True, status_note="")
        if short_filter_mode == "Dim Unconfirmed/Disarmed" and not pts_blocked.empty:
            _plot_pts(pts_blocked, opacity=0.22, show_leg=pts_active.empty, status_note=" [DIMMED: Disarmed / HYG ≥ 50D]")

    if has_vix_ratio:
        fig.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX / VIX3M", line=dict(color="#F43F5E", width=1.3)), row=2, col=1)
        fig.add_hline(y=1.05, line_dash="dash", line_color="#10B981", annotation_text="1.05 Arm", row=2, col=1)
        fig.update_yaxes(title_text="VIX/VIX3M", row=2, col=1)
    elif has_vix_spot:
        fig.add_trace(go.Scatter(x=df.index, y=df["VIX"], name="Spot VIX", line=dict(color="#A855F7", width=1.4)), row=2, col=1)
        if "RV20" in df.columns and df["RV20"].notna().any():
            fig.add_trace(go.Scatter(x=df.index, y=df["RV20"], name="RV20", line=dict(color="#9CA3AF", width=1.1, dash="dot")), row=2, col=1)
        fig.add_hline(y=30.0, line_dash="dash", line_color="#F59E0B", annotation_text="VIX 30 Stress", row=2, col=1)
        fig.update_yaxes(title_text="VIX / RV20", row=2, col=1)

    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.985, yanchor="top", yref="container", font=dict(size=15)),
        template="plotly_dark",
        height=640 if show_vol_pane else 550,
        margin=dict(l=15, r=15, t=112, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig

# ==============================================================================
# SIDEBAR: CONTROLS & SCENARIO SIMULATOR
# ==============================================================================
st.sidebar.title("Engine Controls (v2.6.1)")
if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Signal Display Controls")
tier1_sigs = [k for k, v in SIGNAL_REGISTRY.items() if v["tier"] == 1]
tier2_sigs = [k for k, v in SIGNAL_REGISTRY.items() if v["tier"] == 2]
tier3_sigs = [k for k, v in SIGNAL_REGISTRY.items() if v["tier"] == 3]

selected_t1 = st.sidebar.multiselect(
    "Tier 1 Core Signals",
    options=tier1_sigs,
    default=tier1_sigs,
    format_func=lambda k: SIGNAL_REGISTRY[k]["label"],
)

show_t2 = st.sidebar.toggle("Show Tier 2 Signals (Secondary)", value=False)
selected_t2 = st.sidebar.multiselect(
    "Tier 2 Secondary Signals",
    options=tier2_sigs,
    default=tier2_sigs if show_t2 else [],
    format_func=lambda k: SIGNAL_REGISTRY[k]["label"],
)

show_t3 = st.sidebar.toggle("Show Tier 3 Signals (Legacy / Audit)", value=False)
selected_t3 = st.sidebar.multiselect(
    "Tier 3 Legacy / Audit Signals",
    options=tier3_sigs,
    default=tier3_sigs if show_t3 else [],
    format_func=lambda k: SIGNAL_REGISTRY[k]["label"],
)

short_chart_mode = st.sidebar.radio(
    "Chart Short Overlay Filter",
    ["Dim Unconfirmed/Disarmed", "Hide Unconfirmed/Disarmed", "Show All"],
    index=0,
    help="Dims or hides short markers fired while HYG ≥ 50D or DISARM_TACTICAL is active (modern US charts).",
)

selected_nc = selected_t2 + selected_t3
active_chart_signals = selected_t1 + selected_nc

st.sidebar.markdown("---")
st.sidebar.subheader("Scenario Simulator")
st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Core Engine v2.6.1 (Tabs 1–3). Live prices refresh every 2m; FRED/GLIQ caches cleanly.")

# ==============================================================================
# AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df_raw    = load_live_data(_cache_v=CACHE_V).copy()
    sector_df = load_sector_etfs(_cache_v=CACHE_V)
    xasset_df = load_xasset_etfs(_cache_v=CACHE_V)
    gliq_df, gliq_src = load_gliq_overlays(_cache_v=CACHE_V)
    hist_df   = load_historical_signals(_cache_v=CACHE_V)
    tape      = load_intraday_tape()
    es_am_pct, es_am_date = fetch_cftc_es_am_pct()

    if len(df_raw) < 65:
        st.error("Unable to load sufficient market history from Yahoo Finance. Click Refresh Now to retry.")
        return

    df_raw["SMA200W"]   = hist_df["SMA200W"].reindex(df_raw.index, method="ffill")
    df_raw["AVWAP_ATH"] = hist_df["AVWAP_ATH"].reindex(df_raw.index, method="ffill")

    sim_on      = st.session_state.get("sim_on", False)
    sim_spx_pct = st.session_state.get("sim_spx_pct", 0.0)
    sim_vix_val = st.session_state.get("sim_vix_val", float(df_raw["VIX"].iloc[-1]))

    if sim_on:
        idx_last = df_raw.index[-1]
        df_raw.loc[idx_last, "SPX"]       = df_raw.loc[idx_last, "SPX"] * (1.0 + sim_spx_pct / 100.0)
        df_raw.loc[idx_last, "SPX_H"]     = max(df_raw.loc[idx_last, "SPX_H"], df_raw.loc[idx_last, "SPX"])
        df_raw.loc[idx_last, "SPX_L"]     = min(df_raw.loc[idx_last, "SPX_L"], df_raw.loc[idx_last, "SPX"])
        df_raw.loc[idx_last, "VIX"]       = sim_vix_val
        df_raw.loc[idx_last, "VIX_H"]     = max(df_raw.loc[idx_last, "VIX_H"], sim_vix_val)
        df_raw.loc[idx_last, "VIX_WICK"]  = (sim_vix_val / df_raw.loc[idx_last, "VIX_H"] - 1.0) * 100.0
        df_raw.loc[idx_last, "VRP"]       = sim_vix_val - df_raw.loc[idx_last, "RV20"]
        v3m_base = float(df_raw.loc[idx_last, "VIX3M"]) if pd.notna(df_raw.loc[idx_last, "VIX3M"]) else sim_vix_val * 0.78
        df_raw.loc[idx_last, "VIX_Ratio"] = sim_vix_val / max(v3m_base, sim_vix_val * 0.78)
        df_raw.loc[idx_last, "RSI14"]     = np.clip(calc_rsi(df_raw["SPX"], 14).iloc[-1], 5.0, 95.0)
        df_raw.loc[idx_last, "RSI5"]      = np.clip(calc_rsi(df_raw["SPX"], 5).iloc[-1], 2.0, 98.0)
        df_raw.loc[idx_last, "RSI2"]      = np.clip(calc_rsi(df_raw["SPX"], 2).iloc[-1], 1.0, 99.0)

    df, current_epi = compute_all_signals(df_raw, sector_df=sector_df, xasset_df=xasset_df, gliq_df=gliq_df, price_only=False)

    if not sim_on and not hist_df.empty:
        h_last = hist_df.iloc[-1]
        for l_col in ["BUST_ARMED", "DISARM_TACTICAL", "DISARM_CONTINUOUS", "S1_TACT_DISARM", "S1_CONT_DISARM", "S2_ONEWAY_LATCH", "T1_LOCK_21D", "DISARM_TACT_REASON", "DISARM_CONT_REASON"]:
            if l_col in hist_df.columns:
                df.iloc[-1, df.columns.get_loc(l_col)] = h_last[l_col]

    last = df.iloc[-1]
    prev = df.iloc[-2]
    latest_date = df.index[-1].strftime("%Y-%m-%d")

    wd_df = build_live_watchdog_table(hist_df, SIGNAL_REGISTRY, freeze_date=WATCHDOG_FREEZE_DATE)
    wd_map = wd_df.set_index("Signal").to_dict("index") if not wd_df.empty else {}

    hy_nowcast_str = compute_hy_oas_nowcast_ols(df)

    credit_stress = bool(pd.notna(last["HY_OAS"]) and pd.notna(last["HY_SMA20"]) and last["HY_OAS"] > last["HY_SMA20"])
    rate_stress   = bool(
        (pd.notna(last["DFII10"]) and pd.notna(last["TIPS_SMA20"]) and last["DFII10"] > last["TIPS_SMA20"]) or
        (pd.notna(last["DXY"]) and pd.notna(last["DXY_SMA20"]) and last["DXY"] > last["DXY_SMA20"])
    )
    macro_regime = (
        "Credit + Rate Stress" if (credit_stress and rate_stress) else
        "Credit Stress" if credit_stress else
        "Rate / Dollar Stress" if rate_stress else
        "Orderly Macro"
    )
    hy_45_max = df["HY_OAS"].tail(45).max()
    is_credit_shock_live = bool(pd.notna(hy_45_max) and hy_45_max >= 6.5)
    ive_pct = (last["IVE_IVW"] / last["IVE_IVW_20"] - 1.0) * 100.0 if pd.notna(last["IVE_IVW_20"]) else 0.0
    shock_profile = "Credit / Bank Shock" if (is_credit_shock_live or ive_pct < -1.5) else "Rate / Valuation Unwind"

    walcl_4w_pct = float(last["WALCL_4w_Pct"]) if pd.notna(last.get("WALCL_4w_Pct")) else np.nan
    anti_qe_l    = bool(pd.isna(walcl_4w_pct) or (walcl_4w_pct < 3.0))
    liq_4w_val   = float(last["Liq_4w_B"]) if pd.notna(last.get("Liq_4w_B")) else np.nan
    liq_str      = f"{liq_4w_val:+,.0f}B" if pd.notna(liq_4w_val) else "N/A"
    walcl_str    = f"{walcl_4w_pct:+.2f}%" if pd.notna(walcl_4w_pct) else "N/A"

    l2_now       = float(last["L2_PURE"]) if pd.notna(last.get("L2_PURE")) else np.nan
    l2_vel_now   = float(last["L2_PURE_VEL"]) if pd.notna(last.get("L2_PURE_VEL")) else np.nan
    l3_now       = float(last["L3_FIXED"]) if pd.notna(last.get("L3_FIXED")) else np.nan
    l3_spiral_on = bool(pd.notna(l3_now) and (l3_now <= -0.75))
    q_end_on     = bool(last.get("Q_END_WIN", False))

    xasset_ctg_5d  = bool(pd.notna(last.get("XAsset_Contag_5d")) and last["XAsset_Contag_5d"])
    xasset_dash_5d = bool(pd.notna(last.get("XAsset_DashCash_5d")) and last["XAsset_DashCash_5d"])
    hyg_below50_n  = bool(pd.notna(last.get("HYG_Below50")) and last["HYG_Below50"])
    xasset_cnt_now = int(last["XAsset_Count"]) if pd.notna(last.get("XAsset_Count")) else 0
    stretched_now  = [t for t in XASSET_ETFS if bool(pd.notna(last.get(f"XS_{t}")) and last[f"XS_{t}"])]

    spot_vix  = float(last["VIX"]) if sim_on else (tape["vix_now"] if tape else float(last["VIX"]))
    vix3m_val = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else np.nan
    vix3m_rat = spot_vix / vix3m_val if pd.notna(vix3m_val) and vix3m_val > 0 else np.nan
    vrp_val   = float(last["VRP"]) if pd.notna(last["VRP"]) else np.nan
    vix_wick_val = float(last["VIX_WICK"]) if pd.notna(last["VIX_WICK"]) else 0.0

    # ==========================================================================
    # HEADER, BEAR SHORT ARMING CARD, NOTIFICATION BANNER & METRIC STRIPS
    # ==========================================================================
    st.title("Macro Cycle & Capitulation Engine (v2.6.1)")
    ts_str = tape["timestamp"] if tape else latest_date
    sim_badge = " | ⚠️ **SIMULATOR ACTIVE**" if sim_on else ""
    l3_hdr = f"{l3_now:+.2f}σ" if pd.notna(l3_now) else "N/A"
    st.caption(
        f"Updated: **{ts_str}** | Macro: **{macro_regime}** | Shock: **{shock_profile}** | "
        f"60d Epicenter: **{current_epi}** | WALCL 4w: **{walcl_str}** | L3_FIXED: **{l3_hdr}** ({gliq_src}) | "
        f"XAsset: **{xasset_cnt_now}/7**{sim_badge}"
    )

    bust_on  = bool(last.get("BUST_ARMED", False))
    dis_tact = bool(last.get("DISARM_TACTICAL", True))
    dis_cont = bool(last.get("DISARM_CONTINUOUS", True))
    tact_armed = bust_on and (not dis_tact)
    cont_armed = bust_on and (not dis_cont)

    sc1, sc2, sc3 = st.columns(3)
    dd_now_pct = float(last["DD_252"] * 100.0) if pd.notna(last.get("DD_252")) else 0.0
    vs_200_pct = float((last["SPX"] / last["SMA200"] - 1.0) * 100.0) if pd.notna(last.get("SMA200")) else 0.0
    sc1.metric(
        "Bear-Arming Latch (bust_armed)",
        "🔴 ARMED" if bust_on else "🟢 FLAT",
        f"DD252: {dd_now_pct:+.1f}% (≤-15%) | vs 200D: {vs_200_pct:+.1f}%",
        delta_color="off",
    )
    sc2.metric(
        "Tactical Shorts (DISARM_TACTICAL)",
        "🔴 ARMED" if tact_armed else "🛡️ DISARMED",
        str(last.get("DISARM_TACT_REASON", "")),
        delta_color="off",
    )
    sc3.metric(
        "Continuous Hedges (DISARM_CONTINUOUS)",
        "🔴 ARMED" if cont_armed else "🛡️ DISARMED",
        str(last.get("DISARM_CONT_REASON", "")),
        delta_color="off",
    )

    recent_5d = df.tail(5)
    active_t1_today = [s for s in tier1_sigs if bool(last[s])]
    active_nc_today = [s for s in selected_nc if bool(last[s])]

    recent_t1_bars = []
    for idx_pos, (dt, row) in enumerate(recent_5d.iterrows()):
        fired = [s for s in tier1_sigs if bool(row[s])]
        if fired:
            recent_t1_bars.append((dt, fired, row, (len(recent_5d) - 1) - idx_pos))

    if active_t1_today:
        sides = {SIGNAL_REGISTRY[s]["side"] for s in active_t1_today}
        banner_fn = st.success if ("LONG" in sides and "SHORT" not in sides) else (st.warning if len(sides) > 1 else st.error)

        sig_badge_notes, wd_notes = [], []
        size_mult = 1.0
        for s in active_t1_today:
            b = get_signal_badge(s, last)
            if b and b["bucket"] != "N/A":
                sig_badge_notes.append(f"{s}: {b['tag']}")
                size_mult = min(size_mult, b["size_mult"])
            if s in wd_map:
                w_mult = float(wd_map[s].get("Size_Mult", 1.0))
                if w_mult < 1.0:
                    size_mult = min(size_mult, w_mult)
                    wd_notes.append(f"{s}: {wd_map[s]['Status']} ({wd_map[s]['Reason']})")

        eff_vol_mult = last["Vol_Mult"] * size_mult
        if size_mult == 0.0:
            size_note = "**0.00x (SHADOW MODE — Watchdog RED)**"
        elif size_mult < 1.0:
            size_note = f"**{eff_vol_mult:.2f}x** Capped Size (`{size_mult:.1f}x` of {last['Vol_Mult']:.2f}x Vol-Target)"
        else:
            size_note = f"**{last['Vol_Mult']:.2f}x** Vol-Target Size (Max 1.0x)"

        badge_suffix = f"  \n**Overlay Badges:** {' | '.join(sig_badge_notes)}" if sig_badge_notes else ""
        wd_suffix    = f"  \n**Watchdog Override:** {' | '.join(wd_notes)}" if wd_notes else ""
        banner_fn(
            f"**ACTIVE TIER 1 TRIGGER ({latest_date}):** {', '.join(active_t1_today)} — "
            f"Deploy **50% Tranche 1 at next Open (t+1)** using {size_note}. "
            f"Zero fixed/trailing stops; deploy remaining 50% on Day 1–5 undercut.{badge_suffix}{wd_suffix}"
        )
    elif active_nc_today:
        nc_notes = []
        for s in active_nc_today:
            b = get_signal_badge(s, last)
            if b and b["bucket"] != "N/A":
                nc_notes.append(f"{s}: {b['tag']}")
        nc_suffix = f" — {' | '.join(nc_notes)}" if nc_notes else ""
        st.warning(f"**NON-CORE TRIGGER ACTIVE ({latest_date}):** {', '.join(active_nc_today)} (Toggled ON — Secondary/Context Only){nc_suffix}.")
    else:
        reg_lbl = "BEAR (< 200-DMA)" if last["SPX"] < last["SMA200"] else "BULL (> 200-DMA)"
        st.info(f"**FLAT / NO TIER 1 TRIGGER ({latest_date})** — SPX: **{last['SPX']:,.2f}** | Regime: **{reg_lbl}**.")

    armed_msgs = []
    if bool(last["Armed_Bot_VIX"]):
        armed_msgs.append(f"VIX Plumbing Armed (`VIX/3M = {last['VIX_Ratio']:.2f}`, `VRP = {last['VRP']:.1f}`) — waiting on VIX down-day or `-5%` wick.")
    if bool(last["Armed_Top_Struct"]):
        armed_msgs.append("Bear-Regime Resistance Test (`100D / 200D / ATH-AVWAP Approach`) — waiting on red rejection close.")
    if armed_msgs:
        st.warning("**ARMED / ON-WATCH (PREP ONLY — DO NOT FRONT-RUN):** " + " | ".join(armed_msgs))

    if recent_t1_bars:
        anc_dt, anc_sigs, anc_row, days_ago = recent_t1_bars[-1]
        t2_val = f"L: {anc_row['SPX_L']:,.1f} / H: {anc_row['SPX_H']:,.1f}"
        t2_sub = f"Locked to {anc_dt.strftime('%Y-%m-%d')} (Day {days_ago + 1}/5)"
    else:
        t2_val = f"L: {last['SPX_L']:,.1f} / H: {last['SPX_H']:,.1f}"
        t2_sub = "Current Bar (No Active 5d Window)"

    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Vol-Target Size (15%/RV20)", f"{last['Vol_Mult']:.2f}x", f"RV20: {last['RV20']:.1f}% | RV5/20: {last['Vol_Ratio_5_20']:.2f}", delta_color="off")
    e2.metric("50/50 Undercut Levels", t2_val, t2_sub, delta_color="off")
    e3.metric("200W-SMA Policy Floor", f"{last['SMA200W']:,.1f}" if pd.notna(last["SMA200W"]) else "N/A", f"{last['Dist_200W']:+.1f}% vs Floor" if pd.notna(last["Dist_200W"]) else "", delta_color="off")
    avwap_val = f"{last['Dist_AVWAP']:+.1f}%" if pd.notna(last["Dist_AVWAP"]) else "N/A"
    e4.metric("ATH-AVWAP Distance", f"{last['AVWAP_ATH']:,.1f}" if pd.notna(last["AVWAP_ATH"]) else "N/A", f"{avwap_val} (Air Pkt <= -8%)", delta_color="off")
    if es_am_pct is not None:
        e5.metric("CFTC ES AssetMgr (3Y)", f"{es_am_pct:.0f}th pct", f"Weekly Context ({es_am_date})", delta_color="off")
    else:
        e5.metric("CFTC ES AssetMgr (3Y)", "N/A", "API Unavailable (Context Only)", delta_color="off")

    badges = []
    if l3_spiral_on:
        badges.append(f"`⚡ L3 MARGIN SPIRAL ACTIVE ({l3_now:+.2f}σ ≤ -0.75σ)` (Boosts T1 Longs [3.94 PF] | Pause/Warn Tactical Shorts)")
    if q_end_on:
        badges.append("`📅 QUARTER-END REDEMPTION WINDOW` (Boosts T1 Liquidation Longs [8.46 PF])")
    if not anti_qe_l:
        badges.append(f"`🟢 Q8 QE FLOOD ACTIVE (WALCL 4w {walcl_str} ≥ +3.0%)` (42d Shorts & Continuous Hedges Disarmed)")
    if bool(last["VVIX_Rollover"]):
        badges.append("`★ VVIX ROLLOVER ACTIVE` (High-Conviction Bottom Context)")
    if bool(last["Air_Pocket_Active"]):
        badges.append("`★ ATH-AVWAP AIR POCKET (<= -8%)`")
    if xasset_ctg_5d:
        st_lbl = f" ({', '.join(stretched_now)})" if stretched_now else ""
        badges.append(f"`⚠️ XASSET CONTAGION 5D ({xasset_cnt_now}/7{st_lbl})` (Cap T1 Bots 0.5x | Wait on GenBot)")
    if xasset_dash_5d:
        badges.append("`⚡ DASH-FOR-CASH 5D (SPY+TLT+GLD)` (Favor QQQ/GLD 21d | Block ZROZ)")
    if last["SPX"] < last["SMA200"]:
        if hyg_below50_n:
            badges.append("`✅ CREDIT CONFIRMS SHORTS (HYG < 50D)`")
        else:
            badges.append("`⚠️ CREDIT HEALTHY (HYG ≥ 50D — Short V-Bounce Risk)`")
    if recent_t1_bars and not active_t1_today:
        anc_dt, anc_sigs, _, _ = recent_t1_bars[-1]
        badges.append(f"`ACTIVE 5D WINDOW ({anc_dt.strftime('%Y-%m-%d')}): {', '.join(anc_sigs)}`")
    if badges:
        st.markdown("**Status Badges:** " + " &nbsp;|&nbsp; ".join(badges))

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
    r1c2.metric("Spot VIX", f"{spot_vix:.1f}", f"VIX/3M {vix3m_rat:.2f} | VRP {vrp_val:+.1f}" if pd.notna(vix3m_rat) and pd.notna(vrp_val) else "", delta_color="off")
    r1c3.metric("Q8 WALCL (4w) / Net Liq", walcl_str, f"{'🟢 QE Flood (≥+3%)' if not anti_qe_l else 'Neutral'} | NetLiq {liq_str}", delta_color="off")
    r1c4.metric("vs 200-DMA", f"{vs_200_pct:+.1f}%", f"200D: {last['SMA200']:,.0f}", delta_color="off")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%" if pd.notna(last.get("HY_OAS")) else "N/A", hy_nowcast_str, delta_color="off")
    r2c2.metric("10Y Treasury Yield", f"{last['DGS10']:.2f}%" if pd.notna(last["DGS10"]) else "N/A", f"{last['DGS10_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["DGS10_CHG_BP"]) else "", delta_color="off")
    s2s10_lbl = "Inverted" if pd.notna(last["T10Y2Y"]) and last["T10Y2Y"] < 0 else "Positive"
    r2c3.metric("2s10s Spread", f"{last['T10Y2Y']:+.2f}%" if pd.notna(last["T10Y2Y"]) else "N/A", f"{s2s10_lbl} | {last['T10Y2Y_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["T10Y2Y_CHG_BP"]) else s2s10_lbl, delta_color="off")
    l2_disp = f"{l2_now:+.2f}σ (Δ{l2_vel_now:+.2f})" if pd.notna(l2_now) and pd.notna(l2_vel_now) else "N/A"
    r2c4.metric("GLIQ L2_PURE / L3_FIXED", l2_disp, f"L3 Spiral: {l3_hdr} ({'SPIRAL' if l3_spiral_on else 'Calm'})", delta_color="off")

    t1, t2, t3 = st.tabs([
        "Market Overview",
        "Historical Analogs",
        "Signal Audit, Watchdog & Glossary",
    ])

    # ==========================================================================
    # TAB 1: MARKET OVERVIEW
    # ==========================================================================
    with t1:
        live_years = st.slider("Live Chart Window (Years)", min_value=1, max_value=10, value=2)
        if live_years <= 2:
            chart_df = df.copy()
        else:
            cutoff = df.index[-1] - pd.DateOffset(years=live_years)
            hist_slice = hist_df.loc[(hist_df.index >= cutoff) & (hist_df.index < df.index[0])]
            chart_df = pd.concat([hist_slice, df], axis=0)
        fig_live = build_spx_chart(
            chart_df, active_chart_signals, f"SPX Live Engine ({live_years}Y)",
            price_only=False, short_filter_mode=short_chart_mode,
        )
        st.plotly_chart(fig_live, width="stretch", theme=None)

        with st.expander("Engine Criteria Breakdown (Live Readiness & Arming Status)", expanded=False):
            _chk = lambda flag, text: f"- {'✅' if flag else '⬜'} {text}"
            _f = lambda val, fmt=".1f": f"{val:{fmt}}" if pd.notna(val) else "N/A"

            def _badge_line(sig_name):
                b = get_signal_badge(sig_name, last)
                if not b or b["bucket"] == "N/A":
                    return ""
                return f"- **Badge:** {b['tag']}"

            bear_now   = bool(last["SPX"] < last["SMA200"])
            dd_60_now  = float(last["SPX"] / df["SPX"].tail(60).max() - 1.0)
            early_bear = bool((last["SPX"] < last["SMA50"]) and (last["DMA50_slope"] < 0) and ((dd_60_now <= -0.04) or (df.index[-1] >= PEAK_BYPASS_DATE)))
            gate_bear  = bear_now or early_bear
            red_now    = bool(last["SPX"] < prev["SPX"])
            up_now     = bool(last["SPX"] > prev["SPX"])
            vix_up_n   = bool(last["VIX"] > prev["VIX"])
            vix_dn_n   = bool(last["VIX"] < prev["VIX"])

            c_vix_5d = bool(((df["VIX_Ratio"].shift(1) >= 1.02) & (df["VIX"].pct_change() < -0.03) & (df["SPX"] > df["SPX"].shift(1))).tail(5).any())
            c_str_5d = bool(((df["SPX"].shift(1) < df["SMA50"].shift(1) * 0.95) & (df["SPX"] > df["SPX"].shift(1))).tail(5).any())
            c_rsi_5d = bool(((df["RSI14"].shift(1) < 35.0) & (df["RSI14"] > df["RSI14"].shift(1)) & (df["SPX"] > df["SPX"].shift(1))).tail(5).any())

            ct1, ct2, ct3 = st.tabs([
                f"Tier 1: Core Signals ({len(tier1_sigs)})",
                f"Tier 2: Secondary / Context ({len(tier2_sigs)})",
                f"Tier 3: Legacy / Audit ({len(tier3_sigs)})",
            ])

            with ct1:
                st.markdown("##### Tier 1 Tops (Short)")
                k1, k2, k3 = st.columns(3)
                with k1:
                    st.markdown("**🔥 Top_HighIBS**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, f"Bear Regime: SPX < 200D ({_f(last['SMA200'], ',.0f')})"),
                        _chk(pd.notna(last["RSI2"]) and (last["RSI2"] >= 90.0), f"RSI(2) ≥ 90 ({_f(last['RSI2'])})"),
                        _chk(pd.notna(last["Close_Pos"]) and (last["Close_Pos"] >= 0.80), f"IBS ≥ 0.80 ({_f(last['Close_Pos'], '.2f')})"),
                        _badge_line("Top_HighIBS"),
                    ])))

                    slope_200_ok = bool((last["DMA200_slope"] < 0) or (df.index[-1] >= PEAK_BYPASS_DATE))
                    near_200 = bool((last["SPX_H"] >= last["SMA200"] * 0.985) or (prev["SPX_H"] >= prev["SMA200"] * 0.985))
                    st.markdown("**🔴 Top_200D**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, f"Bear Regime: SPX < 200D ({_f(last['SMA200'], ',.0f')})"),
                        _chk(slope_200_ok, "200D Falling (or ≥ Oct 6, 2026)"),
                        _chk(near_200, "High Tested 200D (within 1.5%)"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (WALCL 4w < +3%): {walcl_str}"),
                        _chk(red_now, "Red Close Trigger"),
                        _badge_line("Top_200D"),
                    ])))

                with k2:
                    near_100 = bool((last["SPX_H"] >= last["SMA100"] * 0.985) or (prev["SPX_H"] >= prev["SMA100"] * 0.985))
                    st.markdown("**🟠 Top_100D**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now and (last["DMA100_slope"] < 0), f"Bear + 100D Falling ({_f(last['SMA100'], ',.0f')})"),
                        _chk(near_100, "High Tested 100D (within 1.5%)"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (< +3%): {walcl_str}"),
                        _chk(red_now and (last["SPX"] < last["SMA100"]), "Red Close < 100D"),
                        _badge_line("Top_100D"),
                    ])))

                    st.markdown("**🎯 Top_RSI50**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(48.0 <= prev["RSI14"] <= 56.0, f"Prior RSI(14) in 48–56 ({_f(prev['RSI14'])})"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (< +3%): {walcl_str}"),
                        _chk((last["RSI14"] < prev["RSI14"]) and red_now, f"RSI Rolling Down ({_f(last['RSI14'])}) + Red"),
                        _badge_line("Top_RSI50"),
                    ])))

                    st.markdown("**🧱 Top_RSI_HighWall**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(56.0 < prev["RSI14"] <= 68.0, f"Prior RSI(14) in (56, 68] ({_f(prev['RSI14'])})"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (< +3%): {walcl_str}"),
                        _chk((last["RSI14"] < prev["RSI14"]) and red_now, f"RSI Rolling Down ({_f(last['RSI14'])}) + Red"),
                        _badge_line("Top_RSI_HighWall"),
                    ])))

                with k3:
                    near_50 = bool((last["SPX_H"] >= last["SMA50"] * 0.99) or (prev["SPX_H"] >= prev["SMA50"] * 0.99))
                    st.markdown("**✖️ Top_50VIX**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(near_50, f"High Tested 50D ({_f(last['SMA50'], ',.0f')})"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (< +3%): {walcl_str}"),
                        _chk(red_now and (last["SPX"] < last["SMA50"]) and vix_up_n, f"Red < 50D + VIX Up ({_f(last['VIX'])})"),
                        _badge_line("Top_50VIX"),
                    ])))

                    vix_floor_5d = bool((gate_bear and ((df["VIX"] <= 21.0) | ((df["VIX"] <= df["VIX"].rolling(20).min()) & (df["VIX"] < df["VIX_DMA50"]))).tail(5).any()))
                    epi_exh_5d = bool(((df["SPX"].pct_change(10) > 0.02) & (df["Dyn_Epi_RS10d"] < -0.015)).tail(5).any())
                    st.markdown(f"**🟣 Sig_Top_VixEpi ({current_epi})**")
                    st.markdown("\n".join(filter(None, [
                        _chk(gate_bear, "Bear Gate (< 200D or Declining 50D)"),
                        _chk(vix_floor_5d, f"VIX Floor Armed 5d (VIX {_f(spot_vix)})"),
                        _chk(epi_exh_5d, f"SPX 10d > +2% & {current_epi} RS < -1.5% ({_f(last['Dyn_Epi_RS10d']*100 if pd.notna(last['Dyn_Epi_RS10d']) else np.nan, '+.1f')}%)"),
                        _chk(anti_qe_l, f"Q8 Anti-QE (< +3%): {walcl_str}"),
                        _badge_line("Sig_Top_VixEpi"),
                    ])))

                st.markdown("---")
                st.markdown("##### Tier 1 Bottoms (Long)")
                b1, b2, b3 = st.columns(3)
                with b1:
                    arm_t1_5d = bool(((df["VIX_Ratio"].tail(5) >= 1.05) & (df["VRP"].tail(5) >= 10.0)).any())
                    wick_t1   = bool(pd.notna(vix3m_rat) and pd.notna(vrp_val) and (vix3m_rat >= 1.10) and (vrp_val >= 8.0) and (vix_wick_val <= -8.0))
                    st.markdown("**💎 Bot_VIX_T1**")
                    st.markdown("\n".join(filter(None, [
                        _chk(arm_t1_5d, f"Armed (5d): VIX/3M ≥ 1.05 ({_f(vix3m_rat, '.2f')}) & VRP ≥ 10 ({_f(vrp_val, '+.1f')})"),
                        _chk(vix_dn_n or (vix_wick_val <= -5.0), f"Rollover: VIX Down or Wick ≤ -5% ({_f(vix_wick_val)}%)"),
                        _chk(wick_t1, "Alt Climax: Ratio ≥ 1.10 & VRP ≥ 8 & Wick ≤ -8%"),
                        _badge_line("Bot_VIX_T1"),
                    ])))

                    st.markdown("**💠 Bot_AirPkt**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bool(last["Bot_VIX_T1"]) or bool(last["Bot_RSI14_Turn"]), "Core Bottom Fired (VIX T1 or RSI14)"),
                        _chk(bool(last["Air_Pocket_Active"]), f"Dist vs ATH-AVWAP ≤ -8% ({_f(last['Dist_AVWAP'], '+.1f')}%)"),
                        _badge_line("Bot_AirPkt"),
                    ])))

                with b2:
                    w2_arm_3d = bool(((df["RV20"] >= 30.0) & (df["Vol_Ratio_5_20"] <= 0.90) & (df["ATR_Stretch"] >= 2.5) & (df["DD_252"] <= -0.15)).shift(1).tail(3).any())
                    st.markdown("**🌊 Bot_Wave2_VolDiv (Price-Only)**")
                    st.markdown("\n".join(filter(None, [
                        _chk(last["RV20"] >= 30.0, f"RV20 ≥ 30% ({_f(last['RV20'])}%)"),
                        _chk(last["Vol_Ratio_5_20"] <= 0.90, f"Vol Decel RV5/RV20 ≤ 0.90 ({_f(last['Vol_Ratio_5_20'], '.2f')})"),
                        _chk((last["ATR_Stretch"] >= 2.5) and (last["DD_252"] <= -0.15), f"ATR Str ≥ 2.5 ({_f(last['ATR_Stretch'], '.2f')}) & DD ≤ -15% ({_f(last['DD_252']*100)}%)"),
                        _chk(w2_arm_3d and up_now and (last["RSI2"] > prev["RSI2"]), "Prior 3d Armed -> Green + RSI(2) Up"),
                        _badge_line("Bot_Wave2_VolDiv"),
                    ])))

                    st.markdown("**🟩 Sig_Gen_Bottom (Hardened)**")
                    was_bear_dd = bool((df["DD_252"] <= -0.15).tail(45).any())
                    retest_60   = bool((df["SPX"].tail(15) <= df["SPX"].rolling(60).min().shift(1).tail(15) * 1.02).any())
                    vix_div_g   = bool((last["VIX"] < df["VIX"].tail(60).max() * 0.90) and (df["VIX"].tail(60).max() >= 25.0))
                    rsi_div_g   = bool(last["RSI14"] > (df["RSI14"].tail(60).min() + 4.0))
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now and was_bear_dd, f"SPX < 200D + Mandatory DD ≤ -15% 45d ({_f(last['DD_252']*100)}%)"),
                        _chk(retest_60 and vix_div_g and rsi_div_g, "60d Retest + VIX Lower High + RSI(14) Div"),
                        _chk(bool(last.get("_Gen_Master_Pk", False)), "Macro Peak (Cred Peak OR Rate-Shock >200D)"),
                        _chk((last["SPX"] > last["SMA10"]) and up_now, "SPX > 10D + Green Close"),
                        _badge_line("Sig_Gen_Bottom"),
                    ])))

                with b3:
                    st.markdown("**⚡ Bot_Flow_VRP6**")
                    st.markdown("\n".join(filter(None, [
                        _chk((last["DD_252"] <= -0.10) or (last["VIX"] > 28.0), f"Stress: DD {_f(last['DD_252']*100)}% or VIX > 28"),
                        _chk(((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5), f"Extreme RSI(2) ({_f(last['RSI2'])})"),
                        _chk(last["ATR_Stretch"] >= 2.0, f"≥ 2x ATR Below 20-DMA ({_f(last['ATR_Stretch'], '.2f')})"),
                        _chk(pd.notna(vrp_val) and (vrp_val >= 6.0), f"VRP Gate: VRP ≥ 6 ({_f(vrp_val, '+.1f')})"),
                        _badge_line("Bot_Flow_VRP6"),
                    ])))

            with ct2:
                s1, s2, s3 = st.columns(3)
                with s1:
                    sma50_dn_now = bool(pd.notna(last["SMA50"]) and pd.notna(df["SMA50"].iloc[-11]) and (last["SMA50"] < df["SMA50"].iloc[-11]))
                    kiss50_3d = bool(((df["SPX_H"] >= df["SMA50"] * 0.98) & (df["SMA50"] < df["SMA50"].shift(10))).tail(3).any())
                    st.markdown("**🛡️ Top_50D_Reject**")
                    st.markdown("\n".join([
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(sma50_dn_now and kiss50_3d, "50D Falling (10d) & Kissed within 2% (3d)"),
                        _chk(last["SPX"] < last["SMA5"], f"Rollover Close < 5-DMA ({_f(last['SMA5'], ',.0f')})"),
                    ]))

                    has_av = pd.notna(last["AVWAP_ATH"])
                    near_av = bool(has_av and ((last["SPX_H"] >= last["AVWAP_ATH"] * 0.985) or (prev["SPX_H"] >= prev["AVWAP_ATH"] * 0.985)))
                    was_b4 = bool((df["Dist_AVWAP"] <= -4.0).shift(1).tail(20).any())
                    st.markdown("**♦️ Top_AVWAP_ATH (Approach)**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now and was_b4, "Bear + Was ≤ -4% Below AVWAP (20d)"),
                        _chk(prev["RSI14"] >= 48.0, f"Prior RSI(14) ≥ 48 ({_f(prev['RSI14'])})"),
                        _chk(near_av and anti_qe_l, f"Tested AVWAP ({_f(last['AVWAP_ATH'], ',.0f')}) + Q8 Anti-QE"),
                        _chk(red_now and has_av and (last["SPX"] < last["AVWAP_ATH"]), "Red Close < ATH-AVWAP"),
                        _badge_line("Top_AVWAP_ATH"),
                    ])))

                with s2:
                    st.markdown("**🔻 Sig_Top_Quiet**")
                    st.markdown("\n".join([
                        _chk(gate_bear, "Bear Gate"),
                        _chk(last["RSI2"] >= 80.0, f"RSI(2) ≥ 80 ({_f(last['RSI2'])})"),
                        _chk((last["Range_ATR"] <= 0.70) and (last["VIX_Z"] <= -0.50), f"Range {_f(last['Range_ATR'], '.2f')}x ATR & VIX Z {_f(last['VIX_Z'], '+.2f')}σ"),
                    ]))

                    arm_t2_5d = bool(((df["VIX_Ratio"].tail(5) >= 1.01) & (df["VRP"].tail(5) >= 6.0)).any())
                    st.markdown("**❇️ Sig_VIX_Bottom_T2**")
                    st.markdown("\n".join([
                        _chk(arm_t2_5d, f"Armed 5d: Ratio ≥ 1.01 ({_f(vix3m_rat, '.2f')}) & VRP ≥ 6"),
                        _chk(vix_dn_n or (vix_wick_val <= -3.0), f"VIX Down or Wick ≤ -3% ({_f(vix_wick_val)}%)"),
                    ]))

                with s3:
                    rsi14_arm_3d = bool((df["RSI14"].tail(3) <= 30.0).any())
                    rsi14_hook   = bool(pd.notna(last["RSI14"]) and pd.notna(prev["RSI14"]) and (last["RSI14"] > prev["RSI14"]))
                    st.markdown("**🟢 Bot_RSI14_Turn**")
                    st.markdown("\n".join([
                        _chk(rsi14_arm_3d, f"Armed (3d): RSI(14) ≤ 30 ({_f(last['RSI14'])})"),
                        _chk(rsi14_hook,   f"RSI(14) Hooking Up ({_f(last['RSI14'])} vs {_f(prev['RSI14'])})"),
                        _chk(up_now and vix_dn_n, "Green SPX + Red VIX"),
                    ]))

                    mid_now = (last["SPX_H"] + last["SPX_L"]) / 2.0
                    has_200w = pd.notna(last["SMA200W"])
                    st.markdown("**🔵 Bot_200W_Floor (Context)**")
                    st.markdown("\n".join([
                        _chk(has_200w and (last["SPX_L"] <= last["SMA200W"] * 1.015), f"Low Tested 200W-SMA ({_f(last['SMA200W'], ',.0f')})"),
                        _chk(up_now and (last["SPX"] >= mid_now), "Green Close ≥ Intraday Midpoint"),
                    ]))

            with ct3:
                l1, l2, l3 = st.columns(3)
                with l1:
                    st.markdown("**⚪ Bot_3Way_LowRV**")
                    st.markdown("\n".join(filter(None, [
                        _chk(last["RV20"] < 22.0, f"Low Vol: RV20 < 22% ({_f(last['RV20'])}%)"),
                        _chk(c_vix_5d and c_str_5d and c_rsi_5d, "All 3 Confluence Clauses Met (5d)"),
                        _badge_line("Bot_3Way_LowRV"),
                    ])))

                    near_50_l = bool((last["SPX_H"] >= last["SMA50"] * 0.99) or (prev["SPX_H"] >= prev["SMA50"] * 0.99))
                    st.markdown("**⚪ Top_50D_Raw**")
                    st.markdown("\n".join([
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(near_50_l and red_now and (last["SPX"] < last["SMA50"]), "Tested 50D + Red Close < 50D"),
                    ]))

                with l2:
                    cb_armed_2d = bool((((df["SPX"] < df["SMA200"]) | (df["VIX_Z"] <= -1.40)) & (df["RSI2"] >= 75.0) & (df["VRP"] <= -3.0)).shift(1).tail(2).any())
                    st.markdown("**⚪ Sig_Top_CrisisBounce**")
                    st.markdown("\n".join([
                        _chk(cb_armed_2d, f"Prior 2d: RSI(2) ≥ 75 & VRP ≤ -3 ({_f(vrp_val, '+.1f')})"),
                        _chk(red_now, "Red Close Trigger"),
                    ]))

                    panic_3d = bool((((df["SMA20"] - df["SPX_L"]) >= (2.0 * df["ATR14"])) & (df["VIX_Ratio"] >= 1.02) & (df["VRP"] >= 6.0)).shift(1).tail(3).any())
                    st.markdown("**⚪ Sig_Bot_PanicTurn**")
                    st.markdown("\n".join([
                        _chk(panic_3d, "Prior 3d: ≥2x ATR Stretch + Ratio ≥1.02 + VRP ≥6"),
                        _chk(up_now and vix_dn_n, "Green SPX + Red VIX"),
                    ]))

                with l3:
                    st.markdown("**⚪ Sig_Top_Squeeze**")
                    st.markdown("\n".join([
                        _chk(last["RSI5"] >= 70.0, f"RSI(5) ≥ 70 ({_f(last['RSI5'])})"),
                        _chk((last["BB_Z"] >= 1.05) and (last["VIX_Z"] <= -0.70), f"BB Z {_f(last['BB_Z'], '+.2f')}σ & VIX Z {_f(last['VIX_Z'], '+.2f')}σ"),
                    ]))

                    st.markdown("**⚪ Sig_Flow_Bounce (Raw)**")
                    st.markdown("\n".join(filter(None, [
                        _chk((last["DD_252"] <= -0.10) or (last["VIX"] > 28.0), f"Stress: DD {_f(last['DD_252']*100)}% or VIX > 28"),
                        _chk(((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5), f"Extreme RSI(2) ({_f(last['RSI2'])})"),
                        _chk(last["ATR_Stretch"] >= 2.0, "≥ 2x ATR Below 20-DMA"),
                        _badge_line("Sig_Flow_Bounce"),
                    ])))

    # ==========================================================================
    # TAB 2: HISTORICAL ANALOGS (EXPANDED US + INTL + RSI>68 STOP-OUT TOGGLE)
    # ==========================================================================
    with t2:
        bt_view = st.radio("Analog View Mode", ["Historical Signal Audit (US & Intl)", "Bear Market Path Comparison"], horizontal=True)

        if bt_view == "Historical Signal Audit (US & Intl)":
            ac_sel, ac_tog = st.columns([2.2, 1.3])
            with ac_sel:
                analog_name = st.selectbox("Select Historical CapEx / Bear Analog", options=list(ANALOG_PRESETS.keys()))
            a_ticker, a_start, a_end, a_price_only, _ = ANALOG_PRESETS[analog_name]
            with ac_tog:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                use_rsi68_stop = st.toggle(
                    "Price-Only RSI(14) > 68 Short Stop-Out",
                    value=a_price_only,
                    help="Phase 4 OOS circuit breaker: cuts worst short drawdowns 60–70% on Price-Only / International analogs without Anti-QE. Leave OFF on modern US Anti-QE analogs.",
                )

            if a_price_only:
                st.info(
                    "**Price-Only Analog:** VIX/VIX3M options plumbing is unavailable — showing validated price-only Tier 1 signals "
                    "(`Bot_Wave2_VolDiv`, `Top_HighIBS`, `Top_200D`, `Top_100D`, `Top_RSI50`, `Top_RSI_HighWall`), Tier 2 (`Top_50D_Reject`, `Top_AVWAP_ATH` where volume exists), and `200W-SMA`."
                )

            if a_ticker == "^GSPC":
                df_analog = hist_df.loc[(hist_df.index >= a_start) & (hist_df.index <= a_end)]
            else:
                df_analog = load_price_only_analog(a_ticker, a_start, a_end, _cache_v=CACHE_V)

            valid_analog_sigs = [s for s in active_chart_signals if not (a_price_only and SIGNAL_REGISTRY[s]["requires_vix"])]
            if not df_analog.empty:
                chart_title = analog_name if a_ticker in analog_name else f"{analog_name} ({a_ticker})"
                fig_analog = build_spx_chart(
                    df_analog, valid_analog_sigs, chart_title,
                    price_only=a_price_only, short_filter_mode=short_chart_mode,
                )
                st.plotly_chart(fig_analog, width="stretch", theme=None)

                analog_rows = []
                for sig in valid_analog_sigs:
                    if sig not in df_analog.columns:
                        continue
                    meta = SIGNAL_REGISTRY[sig]
                    trig_rets = simulate_analog_trade_returns(df_analog, sig, meta["side"], meta["hold"], rsi68_stop=use_rsi68_stop)
                    stats = summarize_returns(trig_rets)
                    if stats["N"] > 0:
                        analog_rows.append({"Signal": sig, "Tier": f"T{meta['tier']}", "Side": meta["side"], "Hold": f"{meta['hold']}d", **stats})

                if analog_rows:
                    stop_lbl = " + RSI>68 Short Stop" if use_rsi68_stop else ""
                    st.subheader(f"Analog Window Performance (t+1 Open − 10 bps{stop_lbl})")
                    st.dataframe(pd.DataFrame(analog_rows), width="stretch", hide_index=True)

                    with st.expander("Inspect Individual Analog Trigger Dates"):
                        a_sig_pick = st.selectbox("Select Signal in This Analog", options=[r["Signal"] for r in analog_rows], key="analog_audit_pick")
                        a_meta = SIGNAL_REGISTRY[a_sig_pick]
                        a_rets = simulate_analog_trade_returns(df_analog, a_sig_pick, a_meta["side"], a_meta["hold"], rsi68_stop=use_rsi68_stop)
                        a_trigs = df_analog.loc[a_rets.index].copy()
                        a_trigs["Trade_Ret_%"] = a_rets.values
                        a_disp = a_trigs[["SPX", "RV20", "Vol_Mult", "Trade_Ret_%"]].sort_index(ascending=False).copy()
                        a_bmode = a_meta.get("badge_mode")
                        if a_bmode and not a_price_only:
                            a_disp["Overlay Badge"] = [
                                get_signal_badge(a_sig_pick, a_trigs.loc[dt])["tag"] for dt in a_disp.index
                            ]
                        a_disp.index = a_disp.index.strftime("%Y-%m-%d")
                        a_cols = ["Close", "RV20 %", "Vol Size", f"{a_meta['hold']}d Ret % (t+1 Open)"]
                        a_disp.columns = a_cols + (["Overlay Badge"] if (a_bmode and not a_price_only) else [])
                        st.dataframe(a_disp.round(2), width="stretch")
                else:
                    st.caption("No toggled signals triggered in this analog window.")
            else:
                st.warning(f"Could not load data for {a_ticker}.")
        else:
            pc1, pc2, pc3 = st.columns([1.0, 2.2, 1.0])
            with pc1:
                anchor_dt = st.date_input("Current Cycle Peak Date", value=PEAK_BYPASS_DATE.date())
            with pc2:
                path_sel = st.multiselect(
                    "Bear Market Paths to Compare",
                    list(ANALOG_PRESETS.keys()),
                    default=[
                        "US: 2000–2002 Dot-Com Bust (^GSPC)",
                        "US: 2000–2002 Nasdaq CapEx Bust (^IXIC — Price Only)",
                        "US: 2007–2009 Global Financial Crisis (^GSPC)",
                        "US: 2022 Rate & Inflation Bear (^GSPC)",
                        "Intl: 1989–2003 Japan CapEx Bust (^N225 — Price Only)",
                        "Intl: 2021–2024 China CapEx/Property Unwind (FXI — Price Only)",
                    ]
                )
            with pc3:
                bt_days = st.slider("Trading Days From Peak", 150, 650, 420, 20)

            curr_sl = hist_df.loc[pd.Timestamp(anchor_dt):].head(bt_days).copy()
            if len(curr_sl) > 0:
                curr_sl["Rebased"] = (curr_sl["SPX"] / curr_sl["SPX"].iloc[0]) * 100.0
                curr_sl["Day"] = np.arange(len(curr_sl))

            fig_ov = go.Figure()
            m_rows = []
            for cn in path_sel:
                tk, p_dt, e_dt, _, col = ANALOG_PRESETS[cn]
                if tk == "^GSPC":
                    hsl = pd.DataFrame({"PX": hist_df["SPX"].loc[pd.Timestamp(p_dt):].head(bt_days)})
                else:
                    adf = load_price_only_analog(tk, p_dt, e_dt, _cache_v=CACHE_V)
                    hsl = pd.DataFrame({"PX": adf["SPX"].head(bt_days)}) if not adf.empty else pd.DataFrame()

                if len(hsl) > 5:
                    hsl["Rebased"] = (hsl["PX"] / hsl["PX"].iloc[0]) * 100.0
                    hsl["Day"] = np.arange(len(hsl))
                    fig_ov.add_trace(go.Scatter(x=hsl["Day"], y=hsl["Rebased"], mode="lines", name=cn, line=dict(color=col, width=2)))
                    ov = min(len(curr_sl), len(hsl))
                    if ov >= 5:
                        corr = np.corrcoef(curr_sl["Rebased"].values[:ov], hsl["Rebased"].values[:ov])[0, 1]
                        fwd_i = min(ov - 1 + 20, len(hsl) - 1)
                        nxt20 = (hsl["Rebased"].values[fwd_i] / hsl["Rebased"].values[ov - 1] - 1.0) * 100.0
                        m_rows.append({
                            "Cycle": cn, "Day": ov - 1,
                            "Current DD": f"{curr_sl['Rebased'].values[-1]-100:+.1f}%",
                            "Analog DD": f"{hsl['Rebased'].values[ov-1]-100:+.1f}%",
                            "Correlation": f"{corr:.2f}",
                            "Analog Next 20d": f"{nxt20:+.1f}%"
                        })
            if len(curr_sl) > 0:
                fig_ov.add_trace(go.Scatter(x=curr_sl["Day"], y=curr_sl["Rebased"], mode="lines", name="Current S&P 500", line=dict(color="#10b981", width=3.5)))
            fig_ov.add_hline(y=100, line_dash="dot", line_color="gray")
            fig_ov.update_layout(height=440, template="plotly_dark", xaxis_title="Trading Days Since Peak", yaxis_title="Rebased Index (Peak = 100)",
                                 margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            st.plotly_chart(fig_ov, width="stretch", theme=None)
            if m_rows:
                st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

    # ==========================================================================
    # TAB 3: SIGNAL AUDIT, REAL-TIME BLIND-OOS WATCHDOG & GLOSSARY
    # ==========================================================================
    with t3:
        st.subheader(f"Real-Time Blind-OOS Signal Watchdog (Frozen {WATCHDOG_FREEZE_DATE.strftime('%Y-%m-%d')})")
        st.caption(
            "Automatically audits every closed Tier 1 & Tier 2 trade firing strictly AFTER the freeze date against its "
            "0.65x haircut historical benchmark using Page's CUSUM/SPRT, 5,000-draw Monte Carlo bootstrap, Bayesian P(μ>0), and 1.25x Tail-Break guard."
        )
        if not wd_df.empty:
            st.dataframe(wd_df, width="stretch", hide_index=True)

        with st.expander("📖 Watchdog Governance & Human Override Protocol", expanded=False):
            st.markdown("""
            **1. Automated Traffic-Light Rules (No Mid-Year Parameter Tweaking)**
- **🟢 GREEN (`1.0x`):** `CUSUM_LLR < 1.39`, Bootstrap `> 10th` pct, Posterior `P(>0) ≥ 75%`, no tail break.
- **🟡 AMBER (`0.5x` Probation):** `CUSUM_LLR ≥ 1.39` (4:1 decay odds), Bootstrap `≤ 10th` pct (`N ≥ 3`), or `P(>0) < 75%`.
- **🔴 RED (`0.0x` Shadow Mode):** `CUSUM_LLR ≥ 2.77` (16:1 decay odds), Bootstrap `≤ 5th` pct (`N ≥ 3`), `P(>0) < 50%`, OR any single live loss `< 1.25 × Historical_Worst`. Keeps paper-logging; redesign strictly on a semi-annual cadence.
- **Optional Execution Attribution:** Drop a `my_fills.csv` (`Date,Signal,Filled_Ret_%`) next to `macro.py` to track `Fill_Delta%` (live slippage vs. model paper return).

            **2. Asymmetric Human Override Protocol (Man + Machine)**
- **Allowed Overrides (Risk-Reducing Only):** (a) Early short disarm (`-0.5x → 0x`) when an explicit sovereign solvency backstop or unlimited credit guarantee hits before `+2d` `WALCL` / `+5d` `NFCI` lags update; (b) Defensive risk trim when off-model private-credit/plumbing stress or broken data feeds appear; (c) Staging Tranche 1 vs. 2 inside the 1–5d undercut window around FOMC/CPI.
- **Forbidden Overrides:** Never force a short when `DISARM_TACTICAL` or `HYG ≥ 50D` is active; never lever above `Vol_Mult`; never skip a validated Tier 1 panic long out of fear (drop to `0.5x` instead).
            """)

        st.divider()
        st.subheader("Historical Trigger Audit (All Signals — Independent of Chart Toggles)")
        ac1, ac2, ac3 = st.columns([2.0, 0.9, 1.1])
        with ac1:
            audit_sig = st.selectbox(
                "Audit Any Signal (1998–Present Unmasked, t+1 Open − 10 bps)",
                options=list(SIGNAL_REGISTRY.keys()),
                format_func=lambda k: f"[Tier {SIGNAL_REGISTRY[k]['tier']} | {SIGNAL_REGISTRY[k]['side']}] {k}"
            )
        with ac2:
            hold_choice = st.selectbox("Hold Horizon", options=["Default", "5d", "10d", "21d", "42d"], index=0)
        with ac3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            bear_only = st.toggle("Bear Markets Only (2000, 2007, 2020, 2022)", value=False)

        meta = SIGNAL_REGISTRY[audit_sig]
        b_mode = meta.get("badge_mode")
        badge_desc = f"  \n**Overlay Badge:** `{BADGE_MODE_LABELS[b_mode]}` (2007–Present causal)" if b_mode else ""
        st.markdown(f"**Summary:** {meta['summary']}  \n**Exact Rules:** `{meta['rules']}`{badge_desc}")

        sgn = -1.0 if meta["side"] == "SHORT" else 1.0
        h = meta["hold"] if hold_choice == "Default" else int(hold_choice.replace("d", ""))
        df_audit = hist_df.loc[hist_df.index >= "1998-01-01"]

        if bear_only:
            bear_windows = [
                ("2000-03-24", "2002-10-09"),
                ("2007-10-09", "2009-03-09"),
                ("2020-02-19", "2020-03-23"),
                ("2022-01-03", "2022-10-12"),
            ]
            bear_mask = pd.Series(False, index=df_audit.index)
            for b_start, b_end in bear_windows:
                bear_mask |= (df_audit.index >= b_start) & (df_audit.index <= b_end)
            df_audit = df_audit.loc[bear_mask]
            st.caption("Filtered to SPX peak-to-trough bear windows: `2000-03-24→2002-10-09`, `2007-10-09→2009-03-09`, `2020-02-19→2020-03-23`, `2022-01-03→2022-10-12`.")

        trigs = df_audit[df_audit[audit_sig].fillna(False)].copy()
        ret_col = f"Ret_{h}d"
        fwd_ret = hist_df[ret_col] if ret_col in hist_df.columns else (hist_df["SPX_O"].shift(-(h + 1)) / hist_df["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS
        trigs["Trade_Ret_%"] = sgn * fwd_ret.reindex(trigs.index)

        stats = summarize_returns(trigs["Trade_Ret_%"].dropna())
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Triggers (N)", stats["N"])
        m2.metric("Win Rate", stats["Win%"])
        m3.metric(f"Avg ({h}d)", stats["Avg"])
        m4.metric("Worst Trade", stats["Worst"])
        m5.metric("Profit Factor", stats["PF"])

        if b_mode and not trigs.empty:
            trigs_07 = trigs.loc[trigs.index >= "2007-04-11"].copy()
            if not trigs_07.empty:
                trigs_07["_bucket"] = [get_signal_badge(audit_sig, r)["bucket"] for _, r in trigs_07.iterrows()]
                valid_07 = trigs_07[trigs_07["_bucket"] != "N/A"]
                if not valid_07.empty:
                    split_rows = [{"Overlay Bucket (2007–Present)": "Baseline (All 2007+)", **summarize_returns(valid_07["Trade_Ret_%"])}]
                    conf_r = valid_07.loc[valid_07["_bucket"] == "CONFIRMED", "Trade_Ret_%"]
                    other_lbl = "Size-Capped (Contagion 5+/7)" if b_mode == "xasset_half_size" else "Warned / Unconfirmed"
                    other_r = valid_07.loc[valid_07["_bucket"] != "CONFIRMED", "Trade_Ret_%"]
                    split_rows.append({"Overlay Bucket (2007–Present)": "Confirmed / Clear", **summarize_returns(conf_r)})
                    split_rows.append({"Overlay Bucket (2007–Present)": other_lbl, **summarize_returns(other_r)})
                    if b_mode == "xasset_half_size":
                        sized_r = np.where(valid_07["_bucket"] == "SIZE_CAP", 0.5 * valid_07["Trade_Ret_%"], valid_07["Trade_Ret_%"])
                        split_rows.append({"Overlay Bucket (2007–Present)": "Half-Sized (1.0x Clear / 0.5x Contag)", **summarize_returns(sized_r)})
                    st.markdown(f"**Overlay Badge Lift ({audit_sig} | {h}d Hold | 2007–Present Causal):**")
                    st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)

        if not trigs.empty:
            disp = trigs[["SPX", "RV20", "Vol_Mult", "L3_FIXED", "Trade_Ret_%"]].sort_index(ascending=False).copy()
            if b_mode:
                disp["Overlay Badge"] = [get_signal_badge(audit_sig, trigs.loc[dt])["tag"] for dt in disp.index]
            disp.index = disp.index.strftime("%Y-%m-%d")
            base_cols = ["SPX Close", "RV20 %", "Vol Size", "L3_FIXED (σ)", f"{h}d Ret % (t+1 Open)"]
            disp.columns = base_cols + (["Overlay Badge"] if b_mode else [])
            st.dataframe(disp.round(2), width="stretch")
        else:
            st.info("No triggers for this signal inside the selected filter window.")

        st.divider()
        lb_mode = st.select_slider(
            "Leaderboard Overlay Split",
            options=[
                "Combined (1998+)",
                "Split: Confirmed vs Unconfirmed (2007+)",
                "Split + 0.5x Blend (2007+)",
            ],
            value="Combined (1998+)",
            key="lb_overlay_split_slider",
        )
        split_active = lb_mode != "Combined (1998+)"
        include_blend = lb_mode == "Split + 0.5x Blend (2007+)"

        if split_active:
            df_lb = df_audit.loc[df_audit.index >= "2007-04-11"]
            scope_lbl = "2007–Present | Bear Markets Only" if bear_only else "2007–Present (Exact ETF Overlay)"
        else:
            df_lb = df_audit
            scope_lbl = "Bear Markets Only" if bear_only else "1998–Present"

        st.subheader(f"All-Signal Leaderboard ({hold_choice} Hold | {scope_lbl})")

        def _make_lb_row(sig_k, s_meta, sig_h, rets_series, status_lbl, overlay_lbl):
            st_row = summarize_returns(rets_series)
            gross_win = rets_series[rets_series > 0].sum()
            gross_loss = abs(rets_series[rets_series < 0].sum())
            pf_sort = -1.0 if len(rets_series) == 0 else (float("inf") if (gross_loss == 0 and gross_win > 0) else (0.0 if gross_loss == 0 else float(gross_win / gross_loss)))
            return {
                "Side": s_meta["side"], "Tier": f"T{s_meta['tier']}", "Signal": sig_k,
                "Status": status_lbl, "Hold": f"{sig_h}d", "N": st_row["N"],
                "Win Rate": st_row["Win%"], "Avg Ret": st_row["Avg"], "Worst": st_row["Worst"],
                "PF": st_row["PF"], "Overlay": overlay_lbl, "_pf_sort": pf_sort,
            }

        ret_cache = {}
        lb_rows = []
        for sig_k, s_meta in SIGNAL_REGISTRY.items():
            if sig_k not in df_lb.columns:
                continue
            sig_h = s_meta["hold"] if hold_choice == "Default" else int(hold_choice.replace("d", ""))
            if sig_h not in ret_cache:
                r_col = f"Ret_{sig_h}d"
                ret_cache[sig_h] = hist_df[r_col] if r_col in hist_df.columns else (hist_df["SPX_O"].shift(-(sig_h + 1)) / hist_df["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS

            sig_sgn = -1.0 if s_meta["side"] == "SHORT" else 1.0
            sig_rows = df_lb[df_lb[sig_k].fillna(False)]
            rets = (sig_sgn * ret_cache[sig_h].reindex(sig_rows.index)).dropna()
            sig_bmode = s_meta.get("badge_mode")
            ov_lbl = BADGE_MODE_LABELS.get(sig_bmode, "—")

            if not split_active or not sig_bmode:
                status_lbl = "All (No Overlay)" if (split_active and not sig_bmode) else "All"
                lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, rets, status_lbl, ov_lbl))
            else:
                if rets.empty:
                    continue
                matched_rows = sig_rows.reindex(rets.index)
                buckets = pd.Series([get_signal_badge(sig_k, r)["bucket"] for _, r in matched_rows.iterrows()], index=rets.index)
                valid_mask = buckets != "N/A"
                rets_v, b_v = rets[valid_mask], buckets[valid_mask]
                conf_rets = rets_v[b_v == "CONFIRMED"]
                unconf_rets = rets_v[b_v.isin(["WARNED", "SIZE_CAP"])]

                if not conf_rets.empty:
                    conf_lbl = "✅ Clear (1.0x)" if sig_bmode == "xasset_half_size" else "✅ Confirmed"
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, conf_rets, conf_lbl, ov_lbl))
                if not unconf_rets.empty:
                    unconf_lbl = "⚠️ Contagion (1.0x)" if sig_bmode == "xasset_half_size" else "⚠️ Unconfirmed"
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, unconf_rets, unconf_lbl, ov_lbl))
                if include_blend and sig_bmode == "xasset_half_size" and not rets_v.empty:
                    blend_rets = pd.Series(np.where(b_v == "SIZE_CAP", 0.5 * rets_v.values, rets_v.values), index=rets_v.index)
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, blend_rets, "⚖️ 0.5x Capped Blend", ov_lbl))

        if lb_rows:
            lb_df = pd.DataFrame(lb_rows).sort_values(by=["Side", "_pf_sort"], ascending=[True, False]).drop(columns=["_pf_sort"])
            if not split_active:
                lb_df = lb_df.drop(columns=["Status"])
            st.dataframe(lb_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Complete Signal Glossary")
        glossary_df = pd.DataFrame([
            {
                "Signal": k, "Tier": f"Tier {v['tier']}", "Default": "ON" if v["default_on"] else "OFF",
                "Side": v["side"], "Hold": f"{v['hold']}d",
                "Overlay Badge": BADGE_MODE_LABELS.get(v.get("badge_mode"), "—"),
                "Summary": v["summary"], "Exact Rules": v["rules"],
            }
            for k, v in SIGNAL_REGISTRY.items()
        ])
        st.dataframe(glossary_df, width="stretch", hide_index=True)

render_dashboard()
