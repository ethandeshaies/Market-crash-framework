import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shared_data import load_all_fred

SECTORS = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
XASSET_ETFS = ["SPY", "IWM", "EEM", "HYG", "TLT", "GLD", "USO"]
BREADTH_TICKERS = [
    "AAPL", "MSFT", "INTC", "CSCO", "ORCL", "IBM", "TXN", "QCOM", "ADBE", "AMAT", "T", "VZ", "DIS", "CMCSA",
    "JPM", "BAC", "WFC", "C", "AXP", "USB", "PNC", "AIG", "GS", "MS",
    "JNJ", "PFE", "MRK", "ABT", "LLY", "BMY", "AMGN", "UNH", "MDT", "CVS",
    "GE", "CAT", "HON", "BA", "UNP", "MMM", "DE", "EMR", "FDX", "LIN", "APD", "NEM",
    "HD", "MCD", "NKE", "LOW", "TGT", "F", "WMT", "PG", "KO", "PEP", "CL", "GIS",
    "XOM", "CVX", "SLB", "COP", "NEE", "DUK", "SO", "D"
]
PEAK_BYPASS_DATE = pd.Timestamp("2026-10-06")
COST_BPS = 0.10  # 10 bps round-trip friction on t+1 Open execution

# ==============================================================================
# UNIFIED SIGNAL REGISTRY (SINGLE SOURCE OF TRUTH FOR CHART, AUDIT, GLOSSARY)
# ==============================================================================
SIGNAL_REGISTRY = {
    # --- TIER 1: VALIDATED CORE (ON BY DEFAULT) ---
    "Top_HighIBS": {
        "tier": 1, "side": "SHORT", "hold": 5, "default_on": True, "requires_vix": False,
        "color": "#F43F5E", "symbol": "triangle-down", "size": 13,
        "label": "🔥 [T1] High-IBS Blowoff",
        "summary": "Modern-era bear-rally exhaustion: vertical short-covering squeeze closing at the top of its daily range below the 200-DMA. Exit on Close < 5-DMA, RSI(2) <= 20, or Day 10.",
        "rules": "SPX < SMA200 | RSI(2) >= 90 | IBS (Close_Pos) >= 0.80 (10d cooldown). Structural post-1998 ETF/electronic microstructure edge."
    },
    "Top_200D": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#EF4444", "symbol": "triangle-down", "size": 12,
        "label": "🔴 [T1] 200-DMA Reject / Trap",
        "summary": "Bear-regime rally tests falling 200-DMA and prints a red rejection day (or bull-trap poke w/o QE flood).",
        "rules": "SPX < SMA200 (falling or >= Oct 6, 2026) | High/Close tests SMA200 -> Red rejection close (Anti-QE < +$75B, 15d cooldown)."
    },
    "Top_100D": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#F97316", "symbol": "triangle-down", "size": 12,
        "label": "🟠 [T1] 100-DMA Reject",
        "summary": "Bear-regime rally tests falling 100-DMA and prints a red rejection close below it.",
        "rules": "SPX < SMA200 | SMA100 falling (5d) | High tests SMA100 (within 1.5%) -> Red close < SMA100 (15d cooldown)."
    },
    "Top_RSI50": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": False,
        "color": "#E11D48", "symbol": "triangle-down", "size": 12,
        "label": "🎯 [T1] RSI(14) 50-Wall",
        "summary": "Bear-market RSI(14) rebounds into the 48–56 ceiling and rolls over on a red day.",
        "rules": "SPX < SMA200 | Prior RSI(14) in [48, 56] -> RSI rolls down + Red close (15d cooldown)."
    },
    "Top_50VIX": {
        "tier": 1, "side": "SHORT", "hold": 42, "default_on": True, "requires_vix": True,
        "color": "#B91C1C", "symbol": "x", "size": 11,
        "label": "✖️ [T1] 50-DMA + VIX Turn",
        "summary": "Bear-regime 50-DMA test with VIX turning back up on rejection.",
        "rules": "SPX < SMA200 | High tests SMA50 -> Red close < SMA50 + VIX up (15d cooldown)."
    },
    "Sig_Top_VixEpi": {
        "tier": 1, "side": "SHORT", "hold": 21, "default_on": True, "requires_vix": True,
        "color": "#C77DFF", "symbol": "triangle-down", "size": 12,
        "label": "🟣 [T1] VIX + Dyn. Epicenter",
        "summary": "VIX floor + 10d SPX bounce while auto-detected 60d worst SPDR sector lags (< -1.5%).",
        "rules": "Bear gate | VIX floor (<=21 or 20d low < 50D) + 10d SPX > +2% & Epicenter 10d RS < -1.5% within 5d."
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
    "Sig_Gen_Bottom": {
        "tier": 1, "side": "LONG", "hold": 42, "default_on": True, "requires_vix": True,
        "color": "#22C55E", "symbol": "diamond", "size": 13,
        "label": "🟩 [T1] Generational Bottom",
        "summary": "Rare cycle-turn milestone requiring bear retest, VIX & RSI(14) divergence, and peaking macro filter (HY OAS or DXY/2Y).",
        "rules": "Bear 45d + 60d low retest + VIX/RSI divergence + shock-matched macro peak + SPX > SMA10 green day (30d cooldown)."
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
        "label": "♦️ [T2] ATH-AVWAP Reject",
        "summary": "Bear-regime rally kisses ATH-Anchored VWAP from below and rejects.",
        "rules": "SPX < SMA200 | High tests ATH-AVWAP (within 1.5%) -> Red close < ATH-AVWAP (15d cooldown)."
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
        "summary": "First red close after violent bear bounce where VIX crushes below realized vol (VRP <= -3).",
        "rules": "(SPX < SMA200 or VIX Z <= -1.4) & RSI(2) >= 75 & VRP <= -3 within prior 2d -> Red close."
    },
    "Sig_Bot_PanicTurn": {
        "tier": 3, "side": "LONG", "hold": 21, "default_on": False, "requires_vix": True,
        "color": "#FACC15", "symbol": "triangle-up", "size": 10,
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
        "summary": "Unfiltered price-only mean-reversion scalp (1.00 PF since 1928). Kept for audit contrast vs Bot_Flow_VRP6.",
        "rules": "DD <= -10% or VIX > 28 | Extreme RSI(2) | 2x ATR stretch below SMA20 (no VRP filter)."
    },
}

# Causal Cross-Asset (7-ETF 5d) & Credit (HYG < 50D SMA) Overlay Badge Routing
BADGE_MODES = {
    "Top_HighIBS":     "credit_confirm",
    "Top_200D":        "credit_confirm",
    "Top_100D":        "credit_confirm",
    "Top_RSI50":       "credit_confirm",
    "Top_50VIX":       "credit_confirm",
    "Sig_Gen_Bottom":  "xasset_inverse_warn",
    "Bot_VIX_T1":      "xasset_half_size",
    "Bot_Flow_VRP6":   "xasset_half_size",
    "Bot_AirPkt":      "xasset_half_size",
    "Sig_Flow_Bounce": "xasset_confirm",
    "Bot_3Way_LowRV":  "xasset_confirm",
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
    "US: 2000–2002 Dot-Com Bust": ("^GSPC", "2000-09-01", "2003-06-01", False, "#3b82f6"),
    "US: 2007–2009 Global Financial Crisis": ("^GSPC", "2007-10-09", "2009-12-31", False, "#f59e0b"),
    "US: 2022 Rate & Inflation Bear": ("^GSPC", "2022-01-03", "2023-06-01", False, "#a855f7"),
    "US: 1973–1974 Stagflation (Price Only)": ("^GSPC", "1973-01-11", "1975-06-01", True, "#ec4899"),
    "US: 1929–1932 Great Depression (Price Only)": ("^GSPC", "1929-09-03", "1933-06-01", True, "#ef4444"),
    "Intl: 1990–1995 Japan CapEx Bust (^N225 — Price Only)": ("^N225", "1989-12-29", "1995-12-31", True, "#06b6d4"),
    "Intl: 2015 China Equity/CapEx Bust (FXI — Price Only)": ("FXI", "2015-04-28", "2016-06-01", True, "#14b8a6"),
    "Intl: 2021–2024 China CapEx/Property Unwind (FXI — Price Only)": ("FXI", "2021-02-17", "2025-01-01", True, "#f43f5e"),
}

# ==============================================================================
# HELPERS
# ==============================================================================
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

def to_naive_index(idx, is_intraday=False):
    if is_intraday:
        dt = pd.to_datetime(idx, errors="coerce", utc=True)
        return dt.tz_convert("America/New_York").tz_localize(None)
    s = pd.Series(idx).astype(str).str.slice(0, 10)
    return pd.DatetimeIndex(pd.to_datetime(s, format="%Y-%m-%d", errors="coerce"))

def extract_series(df_or_s, col_name=None, is_intraday=False):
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
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s

def align_ffill(series, target_index, limit=None):
    if series is None or len(series) == 0:
        return pd.Series(np.nan, index=target_index)
    s = series.copy()
    s.index = to_naive_index(s.index, is_intraday=False)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    union_idx = target_index.union(s.index).sort_values()
    aligned = s.reindex(union_idx).ffill(limit=limit)
    return aligned.reindex(target_index)

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(loss != 0, 100.0)

def calc_macd(series, fast=12, slow=26, signal=9):
    macd_line = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, sig_line, macd_line - sig_line

def calc_cta_zscore(spx_series):
    ret = spx_series.pct_change()
    rv20 = (ret.rolling(20).std() * np.sqrt(252)).clip(lower=0.06)
    trends = []
    for lb in [10, 20, 60, 120]:
        raw_tr = spx_series.pct_change(lb) / (rv20 * np.sqrt(lb / 252.0))
        trends.append(np.tanh(raw_tr / 1.5))
    raw_pos = sum(trends) / len(trends) / rv20
    mu = raw_pos.rolling(252, min_periods=60).mean()
    sd = raw_pos.rolling(252, min_periods=60).std().replace(0, np.nan)
    return (raw_pos - mu) / sd

def calc_vams_and_kiss(close_s):
    """Volatility-Adjusted Momentum Score (VAMS) & KISS Regime Gate (2d cut / 5d re-entry)."""
    lr = np.log(close_s / close_s.shift(1))
    rv63 = lr.rolling(63).std() * np.sqrt(252)
    mom = (
        0.40 * np.log(close_s / close_s.shift(21)) +
        0.30 * np.log(close_s / close_s.shift(63)) +
        0.20 * np.log(close_s / close_s.shift(126)) +
        0.10 * np.log(close_s / close_s.shift(252))
    )
    vams = mom / rv63.replace(0, np.nan)

    kiss = np.ones(len(vams))
    state, neg_c, pos_c = 1.0, 0, 0
    for i, v in enumerate(vams.values):
        if pd.isna(v):
            kiss[i] = 1.0
            continue
        if v < 0:
            neg_c += 1
            pos_c = 0
            if state == 1.0 and neg_c >= 2:
                state = 0.0
        else:
            pos_c += 1
            neg_c = 0
            if state == 0.0 and pos_c >= 5:
                state = 1.0
        kiss[i] = state
    return vams, pd.Series(kiss, index=vams.index)

def calc_ath_avwap(high, low, close, vol):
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

def debounce(series, cooldown=15):
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) > cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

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

def compute_hy_oas_nowcast_ols(df: pd.DataFrame) -> str:
    """
    252-day Rolling OLS nowcast of T+0 HY OAS using Adj Close of HYG & IEI.
    Removes monthly ex-dividend distortions and shrinks beta for ETF discount-to-NAV overshoots.
    """
    fallback_str = f"20D {df['HY_SMA20'].iloc[-1]:.2f}%" if pd.notna(df["HY_SMA20"].iloc[-1]) else "N/A"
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

    d_oas = paired["oas"].diff()
    r_hyg = paired["hyg"].pct_change()
    r_iei = paired["iei"].pct_change()
    reg_df = pd.DataFrame({"y": d_oas, "x1": r_hyg, "x2": r_iei}).dropna().tail(252)

    method_lbl = "OLS"
    if len(reg_df) >= 60:
        X = reg_df[["x1", "x2"]].values
        y = reg_df["y"].values
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if beta[0] < 0:
            d_oas_pct = float(beta[0] * r_hyg_live + beta[1] * r_iei_live)
        else:
            method_lbl = "Dur"
            d_oas_pct = 0.80 * ((-r_hyg_live / 3.12) + (r_iei_live / 4.26)) * 100.0
    else:
        method_lbl = "Dur"
        d_oas_pct = 0.80 * ((-r_hyg_live / 3.12) + (r_iei_live / 4.26)) * 100.0

    est_oas = max(0.0, base_oas + d_oas_pct)
    d_bps = d_oas_pct * 100.0
    return f"T+0 {method_lbl}: {est_oas:.2f}% ({d_bps:+.0f} bps)"

@st.cache_data(ttl=21600, show_spinner=False)
def fetch_cftc_es_am_pct():
    """Weekly CFTC E-mini S&P 500 Asset Manager 3Y Percentile (Background Context Only)."""
    try:
        url = (
            "https://publicreporting.cftc.gov/resource/gpe5-46if.csv"
            "?cftc_contract_market_code=13874A"
            "&$limit=300&$order=report_date_as_yyyy_mm_dd%20DESC"
        )
        df = pd.read_csv(url)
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

def compute_all_signals(df, sector_df=None, xasset_df=None, price_only=False, combo_window=5, cooldown=15, epi_lookback=60):
    """Computes all v2.2 Tier 1 Core + Tier 2/3 Secondary/Legacy signals + Causal Cross-Asset/Credit Overlays."""
    d = df.copy()
    d["SMA5"]   = d["SPX"].rolling(5).mean()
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

    d["RV20"] = d["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    d["Vol_Mult"] = (15.0 / d["RV20"].replace(0, np.nan)).clip(lower=0.25, upper=1.00)

    if "ATR14" not in d.columns:
        prev_c = d["SPX"].shift(1)
        tr = pd.concat([
            d["SPX_H"] - d["SPX_L"],
            (d["SPX_H"] - prev_c).abs(),
            (d["SPX_L"] - prev_c).abs()
        ], axis=1).max(axis=1)
        d["ATR14"] = tr.rolling(14).mean()

    if "RSI14" not in d.columns:
        d["RSI14"] = calc_rsi(d["SPX"], 14)
    if "RSI5" not in d.columns:
        d["RSI5"] = calc_rsi(d["SPX"], 5)
    if "RSI2" not in d.columns:
        d["RSI2"] = calc_rsi(d["SPX"], 2)

    rng = (d["SPX_H"] - d["SPX_L"]).replace(0, np.nan)
    d["Close_Pos"] = (d["SPX"] - d["SPX_L"]) / rng
    d["Range_ATR"] = rng / d["ATR14"].replace(0, np.nan)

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

        sec_ret = sec_aligned[avail_secs].pct_change()
        net_adv = (sec_ret > 0).sum(axis=1) - (sec_ret < 0).sum(axis=1)
        d["Syn_NYMO"]   = net_adv.ewm(span=19, adjust=False).mean() - net_adv.ewm(span=39, adjust=False).mean()
        d["Syn_NYMO_Z"] = (
            (d["Syn_NYMO"] - d["Syn_NYMO"].rolling(252, min_periods=60).mean())
            / d["Syn_NYMO"].rolling(252, min_periods=60).std().replace(0, np.nan)
        )
    else:
        d["Dyn_Epicenter"] = "N/A"
        d["Dyn_Epi_RS10d"] = np.nan
        d["Syn_NYMO"]      = np.nan
        d["Syn_NYMO_Z"]    = np.nan
        current_epi = "N/A"

    for h in [5, 10, 21, 42]:
        d[f"Ret_{h}d"] = (d["SPX_O"].shift(-(h + 1)) / d["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS

    bear_reg   = d["SPX"] < d["SMA200"]
    dd_60      = d["SPX"] / d["SPX"].rolling(60).max() - 1.0
    early_bear = (d["SPX"] < d["SMA50"]) & (d["DMA50_slope"] < 0) & ((dd_60 <= -0.04) | (d.index >= PEAK_BYPASS_DATE))
    gate_bear  = bear_reg | early_bear

    up_day  = d["SPX"] > d["SPX"].shift(1)
    red_day = d["SPX"] < d["SPX"].shift(1)
    anti_qe = d["Liq_4w_B"].isna() | (d["Liq_4w_B"] < 75.0) if "Liq_4w_B" in d.columns else pd.Series(True, index=d.index)

    # --- NEW HIGH-PF SHORTING SIGNALS ---
    # 1. High-IBS Blowoff (Tier 1 Core: Modern-era bear-rally exhaustion)
    d["Top_HighIBS"] = debounce(bear_reg & (d["RSI2"] >= 90.0) & (d["Close_Pos"] >= 0.80), 10)

    # 2. 50-DMA Failed Rally Rejection (Tier 2: Survived 1968–1982 secular bear & 2022)
    sma50_dn_10 = d["SMA50"] < d["SMA50"].shift(10)
    kissed_50_3d = ((d["SPX_H"] >= d["SMA50"] * 0.98) & sma50_dn_10).rolling(3).max().fillna(0).astype(bool)
    d["Top_50D_Reject"] = debounce(bear_reg & kissed_50_3d & (d["SPX"] < d["SMA5"]), cooldown)

    # --- TIER 1 TOPS ---
    slope_200_ok = (d["DMA200_slope"] < 0) | (d.index >= PEAK_BYPASS_DATE)
    test_200 = bear_reg & slope_200_ok & ((d["SPX_H"] >= d["SMA200"] * 0.985) | (d["SPX_H"].shift(1) >= d["SMA200"].shift(1) * 0.985))
    vix_up = (d["VIX"] > d["VIX"].shift(1)) if (not price_only and "VIX" in d.columns) else pd.Series(False, index=d.index)
    vix_dn = (d["VIX"] < d["VIX"].shift(1)) if (not price_only and "VIX" in d.columns) else pd.Series(False, index=d.index)

    t_200_trap = (
        slope_200_ok
        & (d["SPX_H"] >= d["SMA200"] * 0.99) & (d["SPX_H"] <= d["SMA200"] * 1.025)
        & ((d["Close_Pos"] <= 0.30) | (d["SPX"] < d["SPX_O"]))
        & (vix_up if not price_only else red_day)
        & anti_qe
    )
    d["Top_200D"] = debounce((test_200 & red_day & anti_qe) | t_200_trap, cooldown)

    test_100 = bear_reg & (d["DMA100_slope"] < 0) & ((d["SPX_H"] >= d["SMA100"] * 0.985) | (d["SPX_H"].shift(1) >= d["SMA100"].shift(1) * 0.985))
    d["Top_100D"] = debounce(test_100 & red_day & (d["SPX"] < d["SMA100"]), cooldown)

    test_avwap = bear_reg & d["AVWAP_ATH"].notna() & (
        (d["SPX_H"] >= d["AVWAP_ATH"] * 0.985) | (d["SPX_H"].shift(1) >= d["AVWAP_ATH"].shift(1) * 0.985)
    ) & (d["SPX"] < d["AVWAP_ATH"])
    d["Top_AVWAP_ATH"] = debounce(test_avwap & red_day, cooldown)

    d["Top_RSI50"] = debounce(
        bear_reg & (d["RSI14"].shift(1) >= 48.0) & (d["RSI14"].shift(1) <= 56.0) & (d["RSI14"] < d["RSI14"].shift(1)) & red_day, cooldown
    )

    test_50 = bear_reg & ((d["SPX_H"] >= d["SMA50"] * 0.99) | (d["SPX_H"].shift(1) >= d["SMA50"].shift(1) * 0.99)) & (d["SPX"] < d["SMA50"])
    d["Top_50D_Raw"] = debounce(test_50 & red_day, cooldown)
    d["Top_50VIX"]   = debounce(test_50 & red_day & vix_up, cooldown) if not price_only else pd.Series(False, index=d.index)

    # --- TIER 1 BOTTOMS & VVIX ROLLOVER (VIX PLUMBING) ---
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

        vix_low = (d["VIX"] <= 21.0) | ((d["VIX"] <= d["VIX"].rolling(20).min()) & (d["VIX"] < d["VIX_DMA50"]))
        r_vix = (gate_bear & vix_low).rolling(combo_window).max().fillna(0).astype(bool)
        dyn_epi_exh = gate_bear & (d["SPX"].pct_change(10, fill_method=None) > 0.02) & (d["Dyn_Epi_RS10d"] < -0.015)
        r_epi = dyn_epi_exh.rolling(combo_window).max().fillna(0).astype(bool)
        d["Sig_Top_VixEpi"] = debounce(r_vix & r_epi, 10)

        d["Sig_Top_Quiet"] = debounce(gate_bear & (d["RSI2"] >= 80.0) & (d["Range_ATR"] <= 0.70) & (d["VIX_Z"] <= -0.50), 10)
        cb_arm = (bear_reg | (d["VIX_Z"] <= -1.40)) & (d["RSI2"] >= 75.0) & (d["VRP"] <= -3.0)
        d["Sig_Top_CrisisBounce"] = debounce(cb_arm.shift(1).rolling(2).max().fillna(0).astype(bool) & red_day, 10)

        panic_day = ((d["SMA20"] - d["SPX_L"]) >= (2.0 * d["ATR14"])) & (d["VIX_Ratio"] >= 1.02) & (d["VRP"] >= 6.0)
        d["Sig_Bot_PanicTurn"] = debounce(panic_day.shift(1).rolling(3).max().fillna(0).astype(bool) & up_day & vix_dn, 10)

        d["Sig_Top_Squeeze"] = debounce((d["RSI5"] >= 70.0) & (d["BB_Z"] >= 1.05) & (d["VIX_Z"] <= -0.70), 21)
        arm_t2 = (d["VIX_Ratio"] >= 1.01) & (d["VRP"] >= 6.0)
        d["Sig_VIX_Bottom_T2"] = debounce((arm_t2 & (d["VIX_WICK"] <= -3.0)) | (arm_t2.rolling(5).max().fillna(0).astype(bool) & vix_dn), 21)

        if "HY_OAS" in d.columns and "DXY" in d.columns:
            dd_252 = d["SPX"] / d["SPX"].rolling(252, min_periods=20).max() - 1.0
            has_macro = d["HY_OAS"].notna() & d["DXY"].notna()
            was_bear_45 = ((dd_252 <= -0.15) | (d["VIX"] > 30.0)).rolling(45).max() > 0
            spx_retest = (d["SPX"] <= d["SPX"].rolling(60).min().shift(1) * 1.02).rolling(15).max() > 0
            vix_div = (d["VIX"] < d["VIX"].rolling(60).max() * 0.90) & (d["VIX"].rolling(60).max() >= 25.0)
            rsi_div = d["RSI14"] > (d["RSI14"].rolling(60).min() + 4.0)
            is_cred = d["HY_OAS"].rolling(45).max() >= 6.5
            cred_pk = (d["HY_OAS"] < d["HY_SMA20"]) & (d["HY_OAS"] <= d["HY_OAS"].rolling(45).max() * 0.92)
            rate_pk = (
                ((d["DXY"] < d["DXY_SMA20"]) & (d["DXY"] <= d["DXY"].rolling(35).max() * 0.985)) |
                ((d["DGS2"] < d["DGS2_SMA20"]) & (d["DGS2"] <= d["DGS2"].rolling(35).max() - 0.20))
            )
            master_pk = pd.Series(np.where(is_cred.fillna(False), cred_pk.fillna(False), rate_pk.fillna(False)), index=d.index)
            price_turn = (d["SPX"] > d["SMA10"]) & up_day
            d["Sig_Gen_Bottom"] = debounce(has_macro & was_bear_45 & spx_retest & vix_div & rsi_div & master_pk & price_turn, 30)
        else:
            d["Sig_Gen_Bottom"] = False
    else:
        d["VVIX_Rollover"] = False
        for col in [
            "Bot_VIX_T1", "Bot_RSI14_Turn", "Bot_3Way_LowRV", "Bot_AirPkt", "Armed_Bot_VIX",
            "Sig_Top_VixEpi", "Sig_Top_Quiet", "Sig_Top_CrisisBounce", "Sig_Bot_PanicTurn",
            "Sig_Top_Squeeze", "Sig_VIX_Bottom_T2", "Sig_Gen_Bottom"
        ]:
            d[col] = False

    mid_bar = (d["SPX_H"] + d["SPX_L"]) / 2.0
    d["Bot_200W_Floor"] = debounce(
        d["SMA200W"].notna() & (d["SPX_L"] <= d["SMA200W"] * 1.015) & up_day & (d["SPX"] >= mid_bar), 20
    )
    if "Net_Liq_B" in d.columns:
        d["Sig_Top_LiqDrain"] = debounce(bear_reg & (d["Net_Liq_B"].pct_change(10, fill_method=None) < -0.015) & (d["RSI14"] > 45.0) & red_day, 10)
    else:
        d["Sig_Top_LiqDrain"] = False

    nymo_ob = d["Syn_NYMO_Z"].shift(1).rolling(3).max() >= 1.4
    d["Sig_Top_McClellan"] = debounce(gate_bear & nymo_ob & (d["Syn_NYMO"] < d["Syn_NYMO"].shift(1)) & red_day, 10)

    dd_252_f = d["SPX"] / d["SPX"].rolling(252, min_periods=20).max() - 1.0
    deep_stress = (dd_252_f <= -0.10) | (d["VIX"] > 28.0 if "VIX" in d.columns else False)
    rsi2_ext = ((d["RSI2"] < 5.0) & (d["RSI2"].shift(1) < 10.0)) | (d["RSI2"] < 2.5)
    atr_stretch = (d["SMA20"] - d["SPX"]) >= (2.0 * d["ATR14"]) if "SMA20" in d.columns else False
    d["Sig_Flow_Bounce"] = debounce(deep_stress & rsi2_ext & atr_stretch, 10)
    if not price_only and "VRP" in d.columns:
        d["Bot_Flow_VRP6"] = debounce(deep_stress & rsi2_ext & atr_stretch & (d["VRP"] >= 6.0), 10)
    else:
        d["Bot_Flow_VRP6"] = False

    d["Armed_Top_Struct"] = (test_200 | test_100 | test_avwap) & ~red_day

    # --- CAUSAL CROSS-ASSET CONTAGION & CREDIT OVERLAYS (2007-04-11+ ONLY) ---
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

    return d, current_epi

def render_binary_hero(title, verdict, confidence, band_label, action_text, meta_text, veto_msg=None, high_cut=85):
    if veto_msg:
        bg, border, accent = "#3b1219", "#ef4444", "#fca5a5"
    elif verdict == "YES" and confidence >= high_cut:
        bg, border, accent = "#0d3321", "#22c55e", "#4ade80"
    elif verdict == "YES":
        bg, border, accent = "#0e3138", "#14b8a6", "#2dd4bf"
    elif confidence >= 50:
        bg, border, accent = "#3b2a0c", "#f59e0b", "#fbbf24"
    else:
        bg, border, accent = "#1c2128", "#4b5563", "#9ca3af"

    veto_html = f'<div style="margin-top:8px;color:#fca5a5;font-weight:700;">⛔ HARD VETO: {veto_msg}</div>' if veto_msg else ""
    html = (
        f'<div style="background:{bg};border:2px solid {border};border-radius:10px;padding:18px 22px;margin-bottom:14px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">'
        f'<div>'
        f'<div style="font-size:12px;letter-spacing:1px;text-transform:uppercase;color:#d1d5db;">{title}</div>'
        f'<div style="font-size:34px;font-weight:800;color:{accent};line-height:1.15;margin-top:2px;">'
        f'{verdict} <span style="font-size:18px;font-weight:600;color:#e5e7eb;">— {band_label}</span>'
        f'</div></div>'
        f'<div style="text-align:right;">'
        f'<div style="font-size:12px;text-transform:uppercase;color:#d1d5db;">Confidence</div>'
        f'<div style="font-size:32px;font-weight:800;color:{accent};line-height:1.1;">{confidence}%</div>'
        f'</div></div>'
        f'<div style="margin-top:10px;font-size:15px;color:#f3f4f6;"><b>Stance:</b> {action_text}</div>'
        f'{veto_html}'
        f'<div style="margin-top:8px;font-size:12px;color:#9ca3af;">{meta_text}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

# ==============================================================================
# 1. DATA LOADERS
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_sector_etfs(_cache_v=10):
    raw = yf.download(SECTORS, start="1999-01-01", auto_adjust=True, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    frames = {sec: extract_series(close_df, sec) for sec in SECTORS if sec in close_df.columns}
    return pd.concat(frames, axis=1).sort_index().ffill() if frames else pd.DataFrame()

@st.cache_data(ttl=120, show_spinner=False)
def load_xasset_etfs(_cache_v=10):
    """
    Causal 7-ETF Cross-Asset Liquidation (XAsset_5of7, Dash-for-Cash) & HYG 50-DMA credit gate.
    Exact coverage starts 2007-04-11 (HYG inception); pre-2007 remains NaN.
    """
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

@st.cache_data(ttl=3600, show_spinner=False)
def load_systematic_suite_data(_cache_v=10):
    """Loads 2Y ETFs & 66-stock breadth basket for Tab 7 (Systematic Strategies)."""
    core_syms = ["SPY", "QQQ", "IWM", "TLT", "XLG", "RSP", "KMLM"]
    raw_c = yf.download(core_syms, period="2y", auto_adjust=True, progress=False)
    close_df = raw_c["Close"] if "Close" in raw_c else raw_c
    high_df  = raw_c["High"]  if "High"  in raw_c else close_df
    low_df   = raw_c["Low"]   if "Low"   in raw_c else close_df

    core_data = {}
    for sym in core_syms:
        if sym not in close_df.columns:
            continue
        c = extract_series(close_df, sym)
        h = extract_series(high_df, sym).reindex(c.index).fillna(c)
        l = extract_series(low_df, sym).reindex(c.index).fillna(c)

        d = pd.DataFrame({"Close": c, "High": h, "Low": l}, index=c.index)
        d["SMA5"]   = c.rolling(5).mean()
        d["SMA50"]  = c.rolling(50).mean()
        d["SMA200"] = c.rolling(200).mean()
        d["RSI2"]   = calc_rsi(c, 2)
        d["IBS"]    = (c - l) / (h - l).replace(0, np.nan)
        d["RV21"]   = c.pct_change().rolling(21).std() * np.sqrt(252)
        d["VAMS"], d["KISS"] = calc_vams_and_kiss(c)

        d["High_IBS"] = (c < d["SMA200"]) & (d["RSI2"] >= 90.0) & (d["IBS"] >= 0.80)
        sma50_dn = d["SMA50"] < d["SMA50"].shift(10)
        kissed_50 = ((h >= d["SMA50"] * 0.98) & sma50_dn).rolling(3).max().fillna(0).astype(bool)
        d["Reject_50DMA"] = (c < d["SMA200"]) & kissed_50 & (c < d["SMA5"])
        core_data[sym] = d

    # Breadth Basket for 42-Day Breadth Thrust State Machine
    raw_b = yf.download(BREADTH_TICKERS, period="2y", auto_adjust=True, progress=False)
    b_close = raw_b["Close"] if "Close" in raw_b else raw_b
    b_close = b_close.dropna(axis=1, how="all")
    b_close.index = to_naive_index(b_close.index, is_intraday=False)
    b_close = b_close[~b_close.index.duplicated(keep="last")].sort_index()

    rets_b = b_close.pct_change()
    adv = (rets_b > 0).sum(axis=1)
    dec = (rets_b < 0).sum(axis=1)

    zbt = (adv / (adv + dec).replace(0, np.nan)).ewm(span=10, adjust=False).mean()
    whaley_ratio = adv.rolling(5).sum() / dec.rolling(5).sum().replace(0, np.nan)
    whaley = whaley_ratio >= 3.0

    zbt_done = pd.Series(False, index=zbt.index)
    armed_i = None
    for i, z in enumerate(zbt.values):
        if pd.isna(z):
            continue
        if z < 0.400:
            armed_i = i
        elif armed_i is not None:
            if z >= 0.615 and (i - armed_i) <= 10:
                zbt_done.iloc[i] = True
                armed_i = None
            elif (i - armed_i) > 10:
                armed_i = None

    pct50 = (b_close > b_close.rolling(50).mean()).mean(axis=1)
    t90 = (pct50 >= 0.90) & (pct50.shift(1) < 0.90)

    spy = core_data["SPY"].copy()
    any_thrust = (whaley | zbt_done | t90).reindex(spy.index).fillna(False).astype(bool)
    spy["Any_Thrust"] = any_thrust

    # Replay Base #4 State Machine over 2Y so we have exact live state & chart history
    boost_rem = 0
    in_ibs, days_out = False, 0
    exp_hist = np.ones(len(spy))
    ibs_active_hist = np.zeros(len(spy), dtype=bool)
    thrust_active_hist = np.zeros(len(spy), dtype=bool)

    for i in range(len(spy)):
        if any_thrust.iloc[i]:
            boost_rem = 42
        if not in_ibs:
            if bool(spy["High_IBS"].iloc[i]):
                in_ibs, days_out = True, 0
        else:
            days_out += 1
            if (spy["Close"].iloc[i] < spy["SMA5"].iloc[i]) or (spy["RSI2"].iloc[i] <= 20.0) or (days_out >= 10):
                in_ibs = False

        k_now = spy["KISS"].iloc[i]
        if in_ibs:
            exp_hist[i] = -1.00 if k_now == 0.0 else 0.00
        elif boost_rem > 0:
            exp_hist[i] = 1.50
        else:
            exp_hist[i] = 1.00 if k_now == 1.0 else 0.00

        ibs_active_hist[i] = in_ibs
        thrust_active_hist[i] = boost_rem > 0
        if boost_rem > 0:
            boost_rem -= 1

    spy["Base4_Exp"] = exp_hist
    spy["IBS_Active"] = ibs_active_hist
    spy["Thrust_Active"] = thrust_active_hist
    core_data["SPY"] = spy

    thrust_meta = {
        "boost_rem": boost_rem,
        "in_ibs": in_ibs,
        "ibs_days_out": days_out if in_ibs else 0,
        "last_thrust_date": any_thrust[any_thrust].index[-1].strftime("%Y-%m-%d") if any_thrust.any() else "None (2Y)",
        "pct_above_50": float(pct50.iloc[-1] * 100.0) if len(pct50) else np.nan,
        "zbt_now": float(zbt.iloc[-1]) if len(zbt) else np.nan,
        "whaley_now": float(whaley_ratio.iloc[-1]) if len(whaley_ratio) else np.nan,
    }
    return core_data, thrust_meta

@st.cache_data(ttl=86400, show_spinner=False)
def load_price_only_analog(ticker: str, start_date: str, end_date: str, _cache_v=10):
    warmup = (pd.to_datetime(start_date) - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    raw = yf.download(ticker, start=warmup, end=end_date, auto_adjust=False, progress=False)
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
    d["SMA20"] = d["SPX"].rolling(20).mean()
    d, _ = compute_all_signals(d, sector_df=None, xasset_df=None, price_only=True)
    return d.loc[(d.index >= start_date) & (d.index <= end_date)]

@st.cache_data(ttl=120, show_spinner=False)
def load_live_data(_cache_v=10):
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG", "IEI", "TLT", "^TNX",
        "SPY", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    adj_df   = raw["Adj Close"] if "Adj Close" in raw else close_df
    fred = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "^TNX": "TNX", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "IEI": "IEI", "TLT": "TLT", "SPY": "SPY",
        "IVE": "IVE", "IVW": "IVW"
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

    df["VIX_H"] = extract_series(raw["High"], "^VIX").reindex(df.index) if ("High" in raw and "^VIX" in raw["High"].columns) else df["VIX"]
    df["SPX_VOL"] = extract_series(raw["Volume"], "^GSPC").reindex(df.index) if ("Volume" in raw and "^GSPC" in raw["Volume"].columns) else 0.0
    df["SPY_VOL"] = extract_series(raw["Volume"], "SPY").reindex(df.index) if ("Volume" in raw and "SPY" in raw["Volume"].columns) else np.nan

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"), ("DFII10", "DFII10"), ("DGS10", "DGS10"),
        ("DGS2", "DGS2"), ("T10Y2Y", "T10Y2Y"), ("DFF", "DFF"),
        ("WALCL", "WALCL"), ("WTREGEN", "TGA"), ("RRPONTSYD", "RRP"),
    ]:
        s = fred.get(sid, pd.Series(dtype=float))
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
    df["Net_Liq_B"]     = (df["WALCL"] / 1000.0) - (df["TGA"] / 1000.0) - df["RRP"].fillna(0.0)
    df["Liq_4w_B"]      = df["Net_Liq_B"].diff(20)

    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA10"]  = df["SPX"].rolling(10).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["STD20"]  = df["SPX"].rolling(20).std()
    df["BB_Z"]   = (df["SPX"] - df["SMA20"]) / df["STD20"].replace(0, np.nan)
    df["SMA50"]  = df["SPX"].rolling(50).mean()
    df["SMA200"] = df["SPX"].rolling(200).mean()

    prev_c = df["SPX"].shift(1)
    tr = pd.concat([df["SPX_H"] - df["SPX_L"], (df["SPX_H"] - prev_c).abs(), (df["SPX_L"] - prev_c).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    df["RV10"]  = df["SPX"].pct_change().rolling(10).std() * np.sqrt(252) * 100.0
    df["RV20"]  = df["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    df["VRP"]   = df["VIX"] - df["RV20"]
    df["RSI14"] = calc_rsi(df["SPX"], 14)
    df["RSI5"]  = calc_rsi(df["SPX"], 5)
    df["RSI2"]  = calc_rsi(df["SPX"], 2)
    df["MACD"], df["MACD_SIG"], df["MACD_H"] = calc_macd(df["SPX"])
    df["CTA_Z"] = calc_cta_zscore(df["SPX"])

    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_CHG"]     = df["VIX"].diff()
    df["VIX_WICK"]    = (df["VIX"] / df["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    df["VIX_SMA5"]    = df["VIX"].rolling(5).mean()
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_Z"]       = (df["VIX"] - df["VIX_SMA20"]) / df["VIX_STD20"].replace(0, np.nan)
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["TLT_CHG"]     = df["TLT"].pct_change() * 100.0
    df["HYG_CHG"]     = df["HYG"].pct_change() * 100.0
    df["GOLD_CHG"]    = df["GOLD"].pct_change() * 100.0
    df["DXY_CHG"]     = df["DXY"].pct_change() * 100.0
    df["TIPS_CHG_BP"] = df["DFII10"].diff() * 100.0

    df["IVE_IVW"]     = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"]  = df["IVE_IVW"].rolling(20).mean()
    df["SPY_VOL_20"]  = df["SPY_VOL"].rolling(20).mean()
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DGS2_SMA20"]  = df["DGS2"].rolling(20).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GSR_SMA5"]    = df["GSR"].rolling(5).mean()
    df["GSR_P85"]     = df["GSR"].rolling(252, min_periods=60).quantile(0.85)
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GDX_GLD_5"]   = df["GDX_GLD"].rolling(5).mean()
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    return df

@st.cache_data(ttl=120, show_spinner=False)
def load_intraday_tape():
    try:
        raw = yf.download(["^GSPC", "^VIX"], period="5d", interval="15m", auto_adjust=False, progress=False)
        if raw.empty or "Close" not in raw:
            return None
        spx_l = extract_series(raw["Low"], "^GSPC", is_intraday=True)
        spx_c = extract_series(raw["Close"], "^GSPC", is_intraday=True)
        vix_h = extract_series(raw["High"], "^VIX", is_intraday=True)
        vix_c = extract_series(raw["Close"], "^VIX", is_intraday=True)
        tdf = pd.DataFrame({"SPX_L": spx_l, "SPX_C": spx_c, "VIX_H": vix_h, "VIX_C": vix_c}).dropna()
        if len(tdf) < 12:
            return None
        latest_day = tdf.index[-1].date()
        day_df = tdf[tdf.index.date == latest_day]
        if len(day_df) < 6:
            day_df = tdf.tail(26)

        vix_day_hi = float(day_df["VIX_H"].max())
        vix_now    = float(day_df["VIX_C"].iloc[-1])
        vix_off_hi = (1.0 - vix_now / vix_day_hi) * 100.0 if vix_day_hi > 0 else 0.0

        split = max(3, len(day_df) - 4)
        early, late = day_df.iloc[:split], day_df.iloc[split:]
        spx_lower_low = float(late["SPX_L"].min()) <= float(early["SPX_L"].min()) * 1.002
        vix_lower_hi  = float(late["VIX_H"].max()) <= float(early["VIX_H"].max()) * 0.97
        return {
            "vix_now": vix_now, "vix_day_hi": vix_day_hi,
            "vix_off_hi_pct": vix_off_hi, "intraday_div": spx_lower_low and vix_lower_hi,
            "timestamp": day_df.index[-1].strftime("%Y-%m-%d %H:%M"),
        }
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def load_historical_signals(_cache_v=10):
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(["^VIX", "^VIX3M", "^VVIX", "DX-Y.NYB", "SPY"], start="1990-01-01", auto_adjust=False, progress=False)
    sector_df = load_sector_etfs(_cache_v=_cache_v)
    xasset_df = load_xasset_etfs(_cache_v=_cache_v)
    fred      = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]     = spx_c
    h["SPX_O"]   = extract_series(raw_spx, "Open").reindex(h.index).fillna(spx_c) if "Open" in raw_spx else spx_c
    h["SPX_H"]   = extract_series(raw_spx, "High").reindex(h.index).fillna(spx_c)
    h["SPX_L"]   = extract_series(raw_spx, "Low").reindex(h.index).fillna(spx_c)
    h["SPX_VOL"] = extract_series(raw_spx, "Volume").reindex(h.index).fillna(0.0) if "Volume" in raw_spx else 0.0

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [("^VIX", "VIX"), ("^VIX3M", "VIX3M"), ("^VVIX", "VVIX"), ("DX-Y.NYB", "DXY"), ("SPY", "SPY")]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

    h["SPY_O"]   = extract_series(raw_mod["Open"], "SPY").reindex(h.index) if ("Open" in raw_mod and "SPY" in raw_mod["Open"].columns) else np.nan
    h["VIX_H"]   = extract_series(raw_mod["High"], "^VIX").reindex(h.index) if ("High" in raw_mod and "^VIX" in raw_mod["High"].columns) else h["VIX"]
    h["SPY_VOL"] = extract_series(raw_mod["Volume"], "SPY").reindex(h.index) if ("Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns) else np.nan

    h["SPX_ret"] = h["SPX"].pct_change() * 100.0
    h["ON_ret"]  = ((h["SPY_O"] / h["SPY"].shift(1) - 1.0) * 100.0).combine_first((h["SPX_O"] / h["SPX"].shift(1) - 1.0) * 100.0)
    h["ID_ret"]  = ((h["SPY"] / h["SPY_O"].replace(0, np.nan) - 1.0) * 100.0).combine_first((h["SPX"] / h["SPX_O"].replace(0, np.nan) - 1.0) * 100.0)

    cal_days = pd.date_range(h.index.min(), h.index.max(), freq="D")
    opex_fris = cal_days[(cal_days.weekday == 4) & (cal_days.day >= 15) & (cal_days.day <= 21)]
    opex_weeks = set(zip(opex_fris.isocalendar().year, opex_fris.isocalendar().week))
    iso = h.index.isocalendar()
    h["Is_OpEx_Week"] = [(y, w) in opex_weeks for y, w in zip(iso.year, iso.week)]

    for sid, col in [("BAMLH0A0HYM2", "HY_OAS"), ("DGS2", "DGS2"), ("WALCL", "WALCL"), ("WTREGEN", "TGA"), ("RRPONTSYD", "RRP")]:
        h[col] = align_ffill(fred.get(sid, pd.Series(dtype=float)), h.index, limit=15)

    h["Net_Liq_B"] = (h["WALCL"] / 1000.0) - (h["TGA"] / 1000.0) - h["RRP"].fillna(0.0)
    h["Liq_4w_B"]  = h["Net_Liq_B"].diff(20)

    h["SMA10"]  = h["SPX"].rolling(10).mean()
    h["SMA20"]  = h["SPX"].rolling(20).mean()
    h["STD20"]  = h["SPX"].rolling(20).std()
    h["BB_Z"]   = (h["SPX"] - h["SMA20"]) / h["STD20"].replace(0, np.nan)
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

    h, _ = compute_all_signals(h, sector_df=sector_df, xasset_df=xasset_df, price_only=False)
    return h

def build_spx_chart(df: pd.DataFrame, active_signals: list, title: str, price_only: bool = False) -> go.Figure:
    rows = 1 if price_only else 2
    row_heights = [1.0] if price_only else [0.73, 0.27]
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
        y_vals = pts["SPX_H"] * 1.012 if meta["side"] == "SHORT" else pts["SPX_L"] * 0.988
        badge_texts = [
            (get_signal_badge(sig, r)["tag"] if get_signal_badge(sig, r) else "—")
            for _, r in pts.iterrows()
        ]
        custom_arr = np.column_stack([pts["SPX"].values, np.array(badge_texts, dtype=object)])
        fig.add_trace(go.Scatter(
            x=pts.index, y=y_vals, mode="markers", name=meta["label"],
            marker=dict(color=meta["color"], symbol=meta["symbol"], size=meta["size"], line=dict(width=0.9, color="#111827")),
            hovertemplate=(
                f"<b>{sig} (T{meta['tier']} {meta['side']})</b><br>"
                "Date: %{x|%Y-%m-%d}<br>Close: %{customdata[0]:,.2f}<br>"
                "Overlay: %{customdata[1]}<extra></extra>"
            ),
            customdata=custom_arr
        ), row=1, col=1)

    if not price_only and "VIX_Ratio" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX / VIX3M", line=dict(color="#F43F5E", width=1.3)), row=2, col=1)
        fig.add_hline(y=1.05, line_dash="dash", line_color="#10B981", annotation_text="1.05 Arm", row=2, col=1)
        fig.update_yaxes(title_text="VIX/VIX3M", row=2, col=1)

    fig.update_layout(
        title=title, template="plotly_dark", height=580 if not price_only else 490,
        margin=dict(l=15, r=15, t=42, b=15), legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0)
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig

# ==============================================================================
# 2. SIDEBAR: CONTROLS & SCENARIO SIMULATOR
# ==============================================================================
st.sidebar.title("Engine Controls")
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

selected_nc = selected_t2 + selected_t3
active_chart_signals = selected_t1 + selected_nc

st.sidebar.markdown("---")
st.sidebar.subheader("Scenario Simulator")
st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Live prices refresh every 2m; shared FRED caches for 4h.")

# ==============================================================================
# 3. AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df_raw    = load_live_data(_cache_v=10).copy()
    sector_df = load_sector_etfs(_cache_v=10)
    xasset_df = load_xasset_etfs(_cache_v=10)
    hist_df   = load_historical_signals(_cache_v=10)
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
        df_raw.loc[idx_last, "VIX_CHG"]   = sim_vix_val - df_raw["VIX"].iloc[-2]
        df_raw.loc[idx_last, "VIX_WICK"]  = (sim_vix_val / df_raw.loc[idx_last, "VIX_H"] - 1.0) * 100.0
        df_raw.loc[idx_last, "VRP"]       = sim_vix_val - df_raw.loc[idx_last, "RV20"]
        v3m_base = float(df_raw.loc[idx_last, "VIX3M"]) if pd.notna(df_raw.loc[idx_last, "VIX3M"]) else sim_vix_val * 0.78
        df_raw.loc[idx_last, "VIX_Ratio"] = sim_vix_val / max(v3m_base, sim_vix_val * 0.78)
        df_raw.loc[idx_last, "RSI14"]     = np.clip(df_raw.loc[idx_last, "RSI14"] + sim_spx_pct * 2.2, 5.0, 95.0)
        df_raw.loc[idx_last, "RSI5"]      = np.clip(df_raw.loc[idx_last, "RSI5"] + sim_spx_pct * 4.5, 2.0, 98.0)
        df_raw.loc[idx_last, "RSI2"]      = np.clip(df_raw.loc[idx_last, "RSI2"] + sim_spx_pct * 8.0, 1.0, 99.0)

    df, current_epi = compute_all_signals(df_raw, sector_df=sector_df, xasset_df=xasset_df, price_only=False)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    latest_date = df.index[-1].strftime("%Y-%m-%d")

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

    liq_4w_val  = float(last["Liq_4w_B"]) if pd.notna(last["Liq_4w_B"]) else np.nan
    anti_qe_l   = bool(pd.isna(liq_4w_val) or (liq_4w_val < 75.0))
    liq_drain_l = bool(pd.notna(liq_4w_val) and (liq_4w_val <= -75.0))
    liq_str     = f"{liq_4w_val:+,.0f}B" if pd.notna(liq_4w_val) else "N/A"

    # Cross-Asset & Credit Live State (Causal)
    xasset_ctg_5d  = bool(pd.notna(last.get("XAsset_Contag_5d")) and last["XAsset_Contag_5d"])
    xasset_dash_5d = bool(pd.notna(last.get("XAsset_DashCash_5d")) and last["XAsset_DashCash_5d"])
    hyg_below50_n  = bool(pd.notna(last.get("HYG_Below50")) and last["HYG_Below50"])
    xasset_cnt_now = int(last["XAsset_Count"]) if pd.notna(last.get("XAsset_Count")) else 0
    stretched_now  = [t for t in XASSET_ETFS if bool(pd.notna(last.get(f"XS_{t}")) and last[f"XS_{t}"])]

    # --- AUTOMATED PEAK VIX (>48) ENGINE ---
    spot_vix     = float(last["VIX"]) if sim_on else (tape["vix_now"] if tape else float(last["VIX"]))
    vix3m_val    = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else np.nan
    term_spread  = spot_vix - vix3m_val if pd.notna(vix3m_val) else np.nan
    vix3m_rat    = spot_vix / vix3m_val if pd.notna(vix3m_val) and vix3m_val > 0 else np.nan
    vix9d_rat    = float(last["VIX9D_Ratio"]) if pd.notna(last["VIX9D_Ratio"]) else np.nan
    vvix_val     = float(last["VVIX"]) if pd.notna(last["VVIX"]) else np.nan
    rv10_val     = float(last["RV10"]) if pd.notna(last["RV10"]) else np.nan
    rv20_val     = float(last["RV20"]) if pd.notna(last["RV20"]) else np.nan
    vrp_val      = float(last["VRP"]) if pd.notna(last["VRP"]) else np.nan
    vix_wick_val = float(last["VIX_WICK"]) if pd.notna(last["VIX_WICK"]) else 0.0
    move_val     = float(last["MOVE"]) if pd.notna(last["MOVE"]) else np.nan
    tlt_chg      = float(last["TLT_CHG"]) if pd.notna(last["TLT_CHG"]) else 0.0
    hyg_chg      = float(last["HYG_CHG"]) if pd.notna(last["HYG_CHG"]) else 0.0

    above_48      = spot_vix >= 48.0
    dash_for_cash = (tlt_chg <= -1.0) and (hyg_chg <= -1.0)
    rates_freeze  = pd.notna(move_val) and (move_val >= 155.0)
    vix_veto_msg  = (
        f"Dash-for-Cash Liquidity Freeze (TLT {tlt_chg:+.1f}% & HYG {hyg_chg:+.1f}%)" if dash_for_cash else
        f"Treasury Volatility Freeze (MOVE {move_val:.1f} ≥ 155)" if rates_freeze else None
    )

    air_pocket_hit = bool(pd.notna(term_spread) and ((term_spread >= 15.0) or (vix3m_rat >= 1.25)))
    vix9d_hit      = bool(pd.notna(vix9d_rat) and ((vix9d_rat >= 1.20) or (pd.notna(prev["VIX9D_Ratio"]) and prev["VIX9D_Ratio"] >= 1.20 and vix9d_rat < prev["VIX9D_Ratio"])))
    vvix_hit       = bool(pd.notna(vvix_val) and ((vvix_val >= 140.0) or (pd.notna(prev["VVIX"]) and prev["VVIX"] >= 140.0 and vvix_val < prev["VVIX"])))
    rv_sat_hit     = bool(pd.notna(rv10_val) and (rv10_val >= spot_vix * 0.70))
    tape_div_hit   = bool(tape and tape["intraday_div"])
    tape_fade_hit  = bool(tape and tape["vix_off_hi_pct"] >= 5.0)
    archetype      = "Sub-48 Regime" if not above_48 else ("Illiquidity Air Pocket" if air_pocket_hit else "Systemic Capitulation")

    if not above_48:
        vix_conf, vix_verdict, vix_band = 0, "NO", "INACTIVE (Sub-48 Regime)"
        vix_action = f"Spot VIX ({spot_vix:.1f}) is below the 48.0 crisis threshold."
    else:
        raw_vix_conf = (
            (25 if air_pocket_hit else 0) + (20 if vix9d_hit else 0) +
            (15 if vvix_hit else 0) + (10 if rv_sat_hit else 0) +
            (15 if tape_div_hit else 0) + (15 if tape_fade_hit else 0)
        )
        if not air_pocket_hit and pd.notna(vix3m_rat) and vix3m_rat >= 1.15 and vvix_hit:
            raw_vix_conf = min(100, raw_vix_conf + 15)
        vix_conf = min(raw_vix_conf, 45) if vix_veto_msg else min(100, raw_vix_conf)
        if vix_veto_msg:
            vix_verdict, vix_band, vix_action = "NO", "VETOED", "Do not fade volatility while cross-asset liquidity is freezing."
        elif vix_conf >= 85:
            vix_verdict, vix_band, vix_action = "YES", "HIGH CONFIDENCE PEAK", f"{archetype} exhaustion confirmed across volatility surface and intraday tape."
        elif vix_conf >= 70:
            vix_verdict, vix_band, vix_action = "YES", "MODERATE CONFIDENCE PEAK", f"{archetype} likely peaking. Favor staged entries."
        elif vix_conf >= 50:
            vix_verdict, vix_band, vix_action = "NO", "ARMED / WATCHING", "Surface stress is extreme, but intraday exhaustion has not yet confirmed."
        else:
            vix_verdict, vix_band, vix_action = "NO", "EARLY / UNCONFIRMED", "VIX > 48 without exhaustion signals. Continuation risk remains elevated."

    peak_vix_yes = (vix_verdict == "YES")

    # ==========================================================================
    # HEADER, UPGRADED v2.2 NOTIFICATION BANNER & METRIC STRIPS
    # ==========================================================================
    st.title("Macro Cycle & Capitulation Engine (v2.2)")
    ts_str = tape["timestamp"] if tape else latest_date
    sim_badge = " | ⚠️ **SIMULATOR ACTIVE**" if sim_on else ""
    st.caption(
        f"Updated: **{ts_str}** | Macro: **{macro_regime}** | Shock: **{shock_profile}** | "
        f"60d Epicenter: **{current_epi}** | XAsset Stretch: **{xasset_cnt_now}/7**{sim_badge}"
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

        sig_badge_notes = []
        size_mult = 1.0
        for s in active_t1_today:
            b = get_signal_badge(s, last)
            if b and b["bucket"] != "N/A":
                sig_badge_notes.append(f"{s}: {b['tag']}")
                size_mult = min(size_mult, b["size_mult"])

        eff_vol_mult = last["Vol_Mult"] * size_mult
        size_note = (
            f"**{eff_vol_mult:.2f}x** Contagion-Capped Size (`0.5x` of {last['Vol_Mult']:.2f}x Vol-Target)"
            if size_mult < 1.0 else
            f"**{last['Vol_Mult']:.2f}x** Vol-Target Size (Max 1.0x)"
        )
        badge_suffix = f"  \n**Overlay Badges:** {' | '.join(sig_badge_notes)}" if sig_badge_notes else ""
        banner_fn(
            f"**ACTIVE TIER 1 TRIGGER ({latest_date}):** {', '.join(active_t1_today)} — "
            f"Deploy **50% Tranche 1 at next Open (t+1)** using {size_note}. "
            f"Zero fixed/trailing stops; deploy remaining 50% on Day 1–5 undercut.{badge_suffix}"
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
        armed_msgs.append("Bear-Regime Resistance Test (`100D / 200D / ATH-AVWAP`) — waiting on red rejection close.")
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
    e1.metric("Vol-Target Size (15%/RV20)", f"{last['Vol_Mult']:.2f}x", f"RV20: {last['RV20']:.1f}% (Cap 1.0x)", delta_color="off")
    e2.metric("50/50 Undercut Levels", t2_val, t2_sub, delta_color="off")
    e3.metric("200W-SMA Policy Floor", f"{last['SMA200W']:,.1f}" if pd.notna(last["SMA200W"]) else "N/A", f"{last['Dist_200W']:+.1f}% vs Floor" if pd.notna(last["Dist_200W"]) else "", delta_color="off")
    avwap_val = f"{last['Dist_AVWAP']:+.1f}%" if pd.notna(last["Dist_AVWAP"]) else "N/A"
    e4.metric("ATH-AVWAP Distance", f"{last['AVWAP_ATH']:,.1f}" if pd.notna(last["AVWAP_ATH"]) else "N/A", f"{avwap_val} (Air Pkt <= -8%)", delta_color="off")
    if es_am_pct is not None:
        e5.metric("CFTC ES AssetMgr (3Y)", f"{es_am_pct:.0f}th pct", f"Weekly Context ({es_am_date})", delta_color="off")
    else:
        e5.metric("CFTC ES AssetMgr (3Y)", "N/A", "API Unavailable (Context Only)", delta_color="off")

    badges = []
    if bool(last["VVIX_Rollover"]):
        badges.append("`★ VVIX ROLLOVER ACTIVE` (High-Conviction Bottom Context)")
    if bool(last["Air_Pocket_Active"]):
        badges.append("`★ ATH-AVWAP AIR POCKET (<= -8%)`")
    if xasset_ctg_5d:
        st_lbl = f" ({', '.join(stretched_now)})" if stretched_now else ""
        badges.append(f"`⚠️ XASSET CONTAGION 5D ({xasset_cnt_now}/7{st_lbl})` (Cap T1 Bots 0.5x | Wait on GenBot | Confirms T3 Bounces)")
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
    r1c3.metric("Net Fed Liq (4w)", liq_str, "🔴 Drain (≤-$75B)" if liq_drain_l else ("🟢 QE Flood (≥+$75B)" if not anti_qe_l else "Neutral"), delta_color="off")
    r1c4.metric("vs 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.1f}%", f"200D: {last['SMA200']:,.0f}", delta_color="off")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", hy_nowcast_str, delta_color="off")
    r2c2.metric("10Y Treasury Yield", f"{last['DGS10']:.2f}%" if pd.notna(last["DGS10"]) else "N/A", f"{last['DGS10_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["DGS10_CHG_BP"]) else "", delta_color="off")
    s2s10_lbl = "Inverted" if pd.notna(last["T10Y2Y"]) and last["T10Y2Y"] < 0 else "Positive"
    r2c3.metric("2s10s Spread", f"{last['T10Y2Y']:+.2f}%" if pd.notna(last["T10Y2Y"]) else "N/A", f"{s2s10_lbl} | {last['T10Y2Y_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["T10Y2Y_CHG_BP"]) else s2s10_lbl, delta_color="off")
    r2c4.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}", delta_color="off")

    t1, t2, t3, t4, t5, t6, t7 = st.tabs([
        "Market Overview",
        "Historical Analogs",
        "Signal Audit & Glossary",
        "Peak VIX (>48) & Regime Physics",
        "Gold Secular Bottom",
        "Weekday Anomalies",
        "Systematic Strategies"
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
        fig_live = build_spx_chart(chart_df, active_chart_signals, f"SPX Live Engine ({live_years}Y)", price_only=False)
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
                        _chk(anti_qe_l, f"Anti-QE (< +$75B): {liq_str}"),
                        _chk(red_now, "Red Close Trigger"),
                        _badge_line("Top_200D"),
                    ])))

                with k2:
                    near_100 = bool((last["SPX_H"] >= last["SMA100"] * 0.985) or (prev["SPX_H"] >= prev["SMA100"] * 0.985))
                    st.markdown("**🟠 Top_100D**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now and (last["DMA100_slope"] < 0), f"Bear + 100D Falling ({_f(last['SMA100'], ',.0f')})"),
                        _chk(near_100, "High Tested 100D (within 1.5%)"),
                        _chk(red_now and (last["SPX"] < last["SMA100"]), "Red Close < 100D"),
                        _badge_line("Top_100D"),
                    ])))

                    st.markdown("**🎯 Top_RSI50**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(48.0 <= prev["RSI14"] <= 56.0, f"Prior RSI(14) in 48–56 ({_f(prev['RSI14'])})"),
                        _chk((last["RSI14"] < prev["RSI14"]) and red_now, f"RSI Rolling Down ({_f(last['RSI14'])}) + Red"),
                        _badge_line("Top_RSI50"),
                    ])))

                with k3:
                    near_50 = bool((last["SPX_H"] >= last["SMA50"] * 0.99) or (prev["SPX_H"] >= prev["SMA50"] * 0.99))
                    st.markdown("**✖️ Top_50VIX**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(near_50, f"High Tested 50D ({_f(last['SMA50'], ',.0f')})"),
                        _chk(red_now and (last["SPX"] < last["SMA50"]), "Red Close < 50D"),
                        _chk(vix_up_n, f"VIX Up ({_f(last['VIX'])} vs {_f(prev['VIX'])})"),
                        _badge_line("Top_50VIX"),
                    ])))

                    vix_floor_5d = bool((gate_bear and ((df["VIX"] <= 21.0) | ((df["VIX"] <= df["VIX"].rolling(20).min()) & (df["VIX"] < df["VIX_DMA50"]))).tail(5).any()))
                    epi_exh_5d = bool(((df["SPX"].pct_change(10) > 0.02) & (df["Dyn_Epi_RS10d"] < -0.015)).tail(5).any())
                    st.markdown(f"**🟣 Sig_Top_VixEpi ({current_epi})**")
                    st.markdown("\n".join([
                        _chk(gate_bear, "Bear Gate (< 200D or Declining 50D)"),
                        _chk(vix_floor_5d, f"VIX Floor Armed 5d (VIX {_f(spot_vix)})"),
                        _chk(epi_exh_5d, f"SPX 10d > +2% & {current_epi} RS < -1.5% ({_f(last['Dyn_Epi_RS10d']*100 if pd.notna(last['Dyn_Epi_RS10d']) else np.nan, '+.1f')}%)"),
                    ]))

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

                with b2:
                    st.markdown("**💠 Bot_AirPkt**")
                    st.markdown("\n".join(filter(None, [
                        _chk(bool(last["Bot_VIX_T1"]) or bool(last["Bot_RSI14_Turn"]), "Core Bottom Fired (VIX T1 or RSI14)"),
                        _chk(bool(last["Air_Pocket_Active"]), f"Dist vs ATH-AVWAP ≤ -8% ({_f(last['Dist_AVWAP'], '+.1f')}%)"),
                        _badge_line("Bot_AirPkt"),
                    ])))

                    dd_252_s = df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1.0
                    was_bear = bool(((dd_252_s <= -0.15) | (df["VIX"] > 30.0)).tail(45).any())
                    retest_60 = bool((df["SPX"].tail(15) <= df["SPX"].rolling(60).min().shift(1).tail(15) * 1.02).any())
                    vix_div_g = bool((last["VIX"] < df["VIX"].tail(60).max() * 0.90) and (df["VIX"].tail(60).max() >= 25.0))
                    rsi_div_g = bool(last["RSI14"] > (df["RSI14"].tail(60).min() + 4.0))
                    cred_pk_g = bool(pd.notna(last["HY_OAS"]) and (last["HY_OAS"] < last["HY_SMA20"]) and (last["HY_OAS"] <= df["HY_OAS"].tail(45).max() * 0.92))
                    rate_pk_g = bool(
                        (pd.notna(last["DXY"]) and (last["DXY"] < last["DXY_SMA20"]) and (last["DXY"] <= df["DXY"].tail(35).max() * 0.985)) or
                        (pd.notna(last["DGS2"]) and (last["DGS2"] < last["DGS2_SMA20"]) and (last["DGS2"] <= df["DGS2"].tail(35).max() - 0.20))
                    )
                    master_pk_g = cred_pk_g if is_credit_shock_live else rate_pk_g
                    st.markdown("**🟩 Sig_Gen_Bottom**")
                    st.markdown("\n".join(filter(None, [
                        _chk(was_bear and retest_60, "Bear 45d + 60d Low Retest"),
                        _chk(vix_div_g and rsi_div_g, "VIX Lower High + RSI(14) Div"),
                        _chk(master_pk_g, f"Master Filter ({'HY OAS' if is_credit_shock_live else 'DXY/2Y'}) Peaking"),
                        _chk((last["SPX"] > last["SMA10"]) and up_now, "SPX > 10D + Green Close"),
                        _badge_line("Sig_Gen_Bottom"),
                    ])))

                with b3:
                    dd_252_t1 = float(last["SPX"] / df["SPX"].tail(252).max() - 1.0)
                    st.markdown("**⚡ Bot_Flow_VRP6**")
                    st.markdown("\n".join(filter(None, [
                        _chk((dd_252_t1 <= -0.10) or (last["VIX"] > 28.0), f"Stress: DD {_f(dd_252_t1*100)}% or VIX > 28"),
                        _chk(((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5), f"Extreme RSI(2) ({_f(last['RSI2'])})"),
                        _chk((last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"]), "≥ 2x ATR Below 20-DMA"),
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
                    st.markdown("**♦️ Top_AVWAP_ATH**")
                    st.markdown("\n".join([
                        _chk(bear_now, "Bear Regime (< 200D)"),
                        _chk(near_av, f"High Tested ATH-AVWAP ({_f(last['AVWAP_ATH'], ',.0f')})"),
                        _chk(red_now and has_av and (last["SPX"] < last["AVWAP_ATH"]), "Red Close < ATH-AVWAP"),
                    ]))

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

                    dd_252_now = float(last["SPX"] / df["SPX"].tail(252).max() - 1.0)
                    st.markdown("**⚪ Sig_Flow_Bounce (Raw)**")
                    st.markdown("\n".join(filter(None, [
                        _chk((dd_252_now <= -0.10) or (last["VIX"] > 28.0), f"Stress: DD {_f(dd_252_now*100)}% or VIX > 28"),
                        _chk(((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5), f"Extreme RSI(2) ({_f(last['RSI2'])})"),
                        _chk((last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"]), "≥ 2x ATR Below 20-DMA"),
                        _badge_line("Sig_Flow_Bounce"),
                    ])))

    # ==========================================================================
    # TAB 2: HISTORICAL ANALOGS (US + 1990 JAPAN, 2015 & 2021-24 CHINA)
    # ==========================================================================
    with t2:
        bt_view = st.radio("Analog View Mode", ["Historical Signal Audit (US & Intl)", "Bear Market Path Comparison"], horizontal=True)

        if bt_view == "Historical Signal Audit (US & Intl)":
            analog_name = st.selectbox("Select Historical CapEx / Bear Analog", options=list(ANALOG_PRESETS.keys()))
            a_ticker, a_start, a_end, a_price_only, _ = ANALOG_PRESETS[analog_name]

            if a_price_only:
                st.info(
                    "**Price-Only Analog:** VIX/VIX3M options plumbing is unavailable for this historical/international index — "
                    "showing price-structure tops (`Top_HighIBS`, `Top_50D_Reject`, `Top_200D`, `Top_100D`, `Top_RSI50`, `Top_AVWAP_ATH` where volume exists) and `200W-SMA` only."
                )

            if a_ticker == "^GSPC":
                df_analog = hist_df.loc[(hist_df.index >= a_start) & (hist_df.index <= a_end)]
            else:
                df_analog = load_price_only_analog(a_ticker, a_start, a_end, _cache_v=10)

            valid_analog_sigs = [s for s in active_chart_signals if not (a_price_only and SIGNAL_REGISTRY[s]["requires_vix"])]
            if not df_analog.empty:
                fig_analog = build_spx_chart(df_analog, valid_analog_sigs, f"{analog_name} ({a_ticker})", price_only=a_price_only)
                st.plotly_chart(fig_analog, width="stretch", theme=None)

                analog_rows = []
                for sig in valid_analog_sigs:
                    if sig not in df_analog.columns:
                        continue
                    meta = SIGNAL_REGISTRY[sig]
                    sgn = -1.0 if meta["side"] == "SHORT" else 1.0
                    trig_rets = sgn * df_analog.loc[df_analog[sig].fillna(False), f"Ret_{meta['hold']}d"].dropna()
                    stats = summarize_returns(trig_rets)
                    if stats["N"] > 0:
                        analog_rows.append({"Signal": sig, "Tier": f"T{meta['tier']}", "Side": meta["side"], "Hold": f"{meta['hold']}d", **stats})

                if analog_rows:
                    st.subheader("Analog Window Performance (t+1 Open − 10 bps)")
                    st.dataframe(pd.DataFrame(analog_rows), width="stretch", hide_index=True)

                    with st.expander("Inspect Individual Analog Trigger Dates"):
                        a_sig_pick = st.selectbox("Select Signal in This Analog", options=[r["Signal"] for r in analog_rows], key="analog_audit_pick")
                        a_meta = SIGNAL_REGISTRY[a_sig_pick]
                        a_sgn = -1.0 if a_meta["side"] == "SHORT" else 1.0
                        a_trigs = df_analog[df_analog[a_sig_pick].fillna(False)].copy()
                        a_trigs["Trade_Ret_%"] = a_sgn * a_trigs[f"Ret_{a_meta['hold']}d"]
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
                        "US: 2000–2002 Dot-Com Bust",
                        "US: 2007–2009 Global Financial Crisis",
                        "US: 2022 Rate & Inflation Bear",
                        "Intl: 1990–1995 Japan CapEx Bust (^N225 — Price Only)",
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
                    adf = load_price_only_analog(tk, p_dt, e_dt, _cache_v=10)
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
    # TAB 3: FULL SIGNAL AUDIT DROPDOWN & GLOSSARY (ALWAYS INCLUDES ALL SIGNALS)
    # ==========================================================================
    with t3:
        st.subheader("Historical Trigger Audit (All Signals — Independent of Chart Toggles)")
        ac1, ac2, ac3 = st.columns([2.0, 0.9, 1.1])
        with ac1:
            audit_sig = st.selectbox(
                "Audit Any Signal (1998–Present Unmasked, t+1 Open − 10 bps)",
                options=list(SIGNAL_REGISTRY.keys()),
                format_func=lambda k: f"[Tier {SIGNAL_REGISTRY[k]['tier']} | {SIGNAL_REGISTRY[k]['side']}] {k}"
            )
        with ac2:
            hold_choice = st.selectbox(
                "Hold Horizon",
                options=["Default", "5d", "10d", "21d", "42d"],
                index=0,
            )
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
        if ret_col in hist_df.columns:
            fwd_ret = hist_df[ret_col]
        else:
            fwd_ret = (hist_df["SPX_O"].shift(-(h + 1)) / hist_df["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS
        trigs["Trade_Ret_%"] = sgn * fwd_ret.reindex(trigs.index)

        stats = summarize_returns(trigs["Trade_Ret_%"].dropna())
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Triggers (N)", stats["N"])
        m2.metric("Win Rate", stats["Win%"])
        m3.metric(f"Avg ({h}d)", stats["Avg"])
        m4.metric("Worst Trade", stats["Worst"])
        m5.metric("Profit Factor", stats["PF"])

        # --- LIVE 2007–PRESENT OVERLAY BADGE LIFT AUDIT (EXACT PRODUCTION SIGNALS) ---
        if b_mode and not trigs.empty:
            trigs_07 = trigs.loc[trigs.index >= "2007-04-11"].copy()
            if not trigs_07.empty:
                trigs_07["_bucket"] = [get_signal_badge(audit_sig, r)["bucket"] for _, r in trigs_07.iterrows()]
                valid_07 = trigs_07[trigs_07["_bucket"] != "N/A"]
                if not valid_07.empty:
                    split_rows = [
                        {"Overlay Bucket (2007–Present)": "Baseline (All 2007+)", **summarize_returns(valid_07["Trade_Ret_%"])}
                    ]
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
            disp = trigs[["SPX", "RV20", "Vol_Mult", "VIX_Ratio", "Trade_Ret_%"]].sort_index(ascending=False).copy()
            if b_mode:
                disp["Overlay Badge"] = [
                    get_signal_badge(audit_sig, trigs.loc[dt])["tag"] for dt in disp.index
                ]
            disp.index = disp.index.strftime("%Y-%m-%d")
            base_cols = ["SPX Close", "RV20 %", "Vol Size", "VIX/VIX3M", f"{h}d Ret % (t+1 Open)"]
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
            if len(rets_series) == 0:
                pf_sort = -1.0
            elif gross_loss == 0:
                pf_sort = float("inf") if gross_win > 0 else 0.0
            else:
                pf_sort = float(gross_win / gross_loss)
            return {
                "Side": s_meta["side"],
                "Tier": f"T{s_meta['tier']}",
                "Signal": sig_k,
                "Status": status_lbl,
                "Hold": f"{sig_h}d",
                "N": st_row["N"],
                "Win Rate": st_row["Win%"],
                "Avg Ret": st_row["Avg"],
                "Worst": st_row["Worst"],
                "PF": st_row["PF"],
                "Overlay": overlay_lbl,
                "_pf_sort": pf_sort,
            }

        ret_cache = {}
        lb_rows = []
        for sig_k, s_meta in SIGNAL_REGISTRY.items():
            if sig_k not in df_lb.columns:
                continue
            sig_h = s_meta["hold"] if hold_choice == "Default" else int(hold_choice.replace("d", ""))
            if sig_h not in ret_cache:
                r_col = f"Ret_{sig_h}d"
                if r_col in hist_df.columns:
                    ret_cache[sig_h] = hist_df[r_col]
                else:
                    ret_cache[sig_h] = (hist_df["SPX_O"].shift(-(sig_h + 1)) / hist_df["SPX_O"].shift(-1) - 1.0) * 100.0 - COST_BPS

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
                buckets = pd.Series(
                    [get_signal_badge(sig_k, r)["bucket"] for _, r in matched_rows.iterrows()],
                    index=rets.index,
                )
                valid_mask = buckets != "N/A"
                rets_v = rets[valid_mask]
                b_v = buckets[valid_mask]

                conf_rets = rets_v[b_v == "CONFIRMED"]
                unconf_rets = rets_v[b_v.isin(["WARNED", "SIZE_CAP"])]

                if not conf_rets.empty:
                    conf_lbl = "✅ Clear (1.0x)" if sig_bmode == "xasset_half_size" else "✅ Confirmed"
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, conf_rets, conf_lbl, ov_lbl))
                if not unconf_rets.empty:
                    unconf_lbl = "⚠️ Contagion (1.0x)" if sig_bmode == "xasset_half_size" else "⚠️ Unconfirmed"
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, unconf_rets, unconf_lbl, ov_lbl))
                if include_blend and sig_bmode == "xasset_half_size" and not rets_v.empty:
                    blend_rets = pd.Series(
                        np.where(b_v == "SIZE_CAP", 0.5 * rets_v.values, rets_v.values),
                        index=rets_v.index,
                    )
                    lb_rows.append(_make_lb_row(sig_k, s_meta, sig_h, blend_rets, "⚖️ 0.5x Capped Blend", ov_lbl))

        if lb_rows:
            lb_df = (
                pd.DataFrame(lb_rows)
                .sort_values(by=["Side", "_pf_sort"], ascending=[True, False])
                .drop(columns=["_pf_sort"])
            )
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

    # ==========================================================================
    # TAB 4: PEAK VIX (>48) & REGIME PHYSICS
    # ==========================================================================
    with t4:
        avail_feeds = sum([pd.notna(term_spread), pd.notna(vix9d_rat), pd.notna(vvix_val), pd.notna(rv10_val), tape is not None])
        tape_meta = tape["timestamp"] if tape else "EOD Fallback"
        render_binary_hero(
            "Same-Day Peak VIX (>48) Call",
            vix_verdict, vix_conf, vix_band, vix_action,
            f"Archetype: {archetype} | Live Feeds Active: {avail_feeds}/5 | Intraday Tape: {tape_meta}",
            veto_msg=vix_veto_msg, high_cut=85
        )

        tape_hi_str = f"VIX {tape['vix_off_hi_pct']:.1f}% off intraday high ({tape['vix_day_hi']:.1f})" if tape else "Unavailable"
        div_txt = "Divergence Active" if tape_div_hit else "No Div"
        vix_table = pd.DataFrame([
            {"Factor": "Crisis Gate: Spot VIX ≥ 48", "Status": "✅" if above_48 else "⬜", "Live Reading": f"{spot_vix:.2f}"},
            {"Factor": "Term Structure Dislocation (VIX − VIX3M ≥ 15 or Ratio ≥ 1.25)", "Status": "✅" if air_pocket_hit else "⬜", "Live Reading": f"{term_spread:+.1f} pts | Ratio {vix3m_rat:.2f}" if pd.notna(term_spread) else "N/A"},
            {"Factor": "Near-Term Panic (VIX9D / VIX ≥ 1.20)", "Status": "✅" if vix9d_hit else "⬜", "Live Reading": f"{vix9d_rat:.3f}" if pd.notna(vix9d_rat) else "N/A"},
            {"Factor": "Vol-of-Vol Climax (VVIX ≥ 140) & Realized Vol Saturation", "Status": "✅" if (vvix_hit and rv_sat_hit) else "⬜", "Live Reading": f"VVIX {vvix_val:.1f} | RV10 {rv10_val:.1f}"},
            {"Factor": "Intraday Exhaustion (15m SPX/VIX Divergence & ≥5% Fade)", "Status": "✅" if (tape_div_hit or tape_fade_hit) else "⬜", "Live Reading": f"{div_txt} | {tape_hi_str}"},
            {"Factor": "Plumbing Veto (TLT & HYG Both < -1% or MOVE ≥ 155)", "Status": "⛔" if vix_veto_msg else "✅", "Live Reading": f"TLT {tlt_chg:+.1f}% | HYG {hyg_chg:+.1f}% | MOVE {move_val:.1f}"},
        ])
        st.dataframe(vix_table, width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("VIX Regime Physics & Non-Linear Mechanics (1990–Present)")
        vix_zone = (
            "Deep Floor (<12) — Sticky calm, NOT a coiled spring" if spot_vix < 12 else
            "Normal Baseline (12–18)" if spot_vix < 18 else
            "⚠️ Stress Launchpad (18–22) — Highest historical 90th-pct 63d tail-spike risk" if spot_vix < 22 else
            "Moderate Disruption (22–32)" if spot_vix < 32 else
            "🔥 Violent Crisis Regime (>32)"
        )
        vrp_str = f"{vrp_val:+.2f} pts (RV20 {rv20_val:.1f})" if pd.notna(vrp_val) and pd.notna(rv20_val) else "N/A"
        st.info(f"**Current VIX Regime:** {vix_zone} | **VRP (VIX − RV20):** `{vrp_str}` | **Daily Wick:** `{vix_wick_val:.1f}%`")

        vp1, vp2 = st.columns(2)
        with vp1:
            st.markdown("""
            **1. The 0% VRP Rule (Implied vs. Realized Vol)**
- Across 116 local VIX peaks (`>= 20`) since 1990, **0.0%** occurred with a negative Volatility Risk Premium (`VIX - RV20`).
- Local peaks require implied fear to outrun 20-day realized vol by a wide margin (median peak VRP is **+10.76 pts** vs. `+4.39` baseline).

            **2. Speed vs. Magnitude**
- For the exact same `-5% to -8%` SPX drawdown, a fast 5-day drop pushes median VIX to **32.0** and inverts `VIX/VIX3M` (`1.054`).
- A slow 20-day grind leaves VIX at **26.1** and keeps the curve in contango (`0.978`).
            """)
        with vp2:
            st.markdown("""
            **3. The "Coiled Spring" Myth**
- Sub-12 VIX carries the lowest 63-day probability of hitting VIX 25 (`10.3%`) and the shallowest median SPX drawdown (`-1.58%`).
- Major volatility explosions launch out of the **18–22 Stress Zone** (`+18.7 pts` 90th-pct 63d jump).

            **4. The 0DTE Paradox (2022–Present vs. Pre-2020)**
- Post-2022 median VIX shifted higher (`17.3` vs. `15.5`), yet term-structure inversions became **a third rarer** (`5.45%` vs. `8.07%`).
            """)

        fig_vp = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
            subplot_titles=("Spot VIX vs. 20-Day Realized Vol (RV20) — Watch VRP >= +10 Stretch", "VIX / VIX3M Term Structure Ratio (1.05 = Exhaustion Sweet Spot)")
        )
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["VIX"], name="VIX", line=dict(color="#a855f7", width=1.6)), row=1, col=1)
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["RV20"], name="RV20 (Realized)", line=dict(color="#9ca3af", width=1.2, dash="dot")), row=1, col=1)
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX / VIX3M", line=dict(color="#38bdf8", width=1.4)), row=2, col=1)
        fig_vp.add_hline(y=1.00, line_dash="dot", line_color="white", row=2, col=1)
        fig_vp.add_hline(y=1.05, line_dash="dash", line_color="#ef4444", row=2, col=1)
        fig_vp.add_hline(y=1.15, line_dash="dash", line_color="#f59e0b", row=2, col=1)
        fig_vp.update_layout(height=460, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20), hovermode="x unified")
        st.plotly_chart(fig_vp, width="stretch", theme=None)

    # ==========================================================================
    # TAB 5: GOLD SECULAR BOTTOM (1976-2022 LAYER 1 ONLY)
    # ==========================================================================
    with t5:
        tips_roll_s = ((df["DFII10"] < df["TIPS_SMA20"]) | (df["DFII10"] < df["TIPS_SMA50"])) & (
            (df["DFII10"].rolling(60).max() - df["DFII10"]) >= 0.15
        )
        dgs2_drop_s = (df["DGS2"].rolling(20).max() - df["DGS2"]) * 100.0
        gp_rates_s  = (tips_roll_s | (dgs2_drop_s >= 35.0)).fillna(False)

        walcl_4w_s  = df["WALCL"].diff(20) / 1000.0
        cut_sprd_s  = (df["DFF"] - df["DGS2"]) * 100.0
        dff_drop_s  = (df["DFF"].rolling(30).max() - df["DFF"]) * 100.0
        gp_policy_s = ((walcl_4w_s >= 40.0) | (cut_sprd_s >= 50.0) | (dff_drop_s >= 25.0)).fillna(False)

        g10_s = df["GOLD"].pct_change(10) * 100.0
        s10_s = df["SPX"].pct_change(10) * 100.0
        d10_s = df["DXY"].pct_change(10) * 100.0
        gp_xasset_s = (
            (df["SPX"] < df["SMA50"]) &
            ((df["GOLD"] > df["GOLD"].rolling(20).min() * 1.02) | (g10_s > s10_s + 2.0))
        ).fillna(False)

        gold_hl_s = df["GOLD"].rolling(5).min() > df["GOLD"].shift(5).rolling(10).min()
        dxy_nh_s  = df["DXY"].rolling(5).max() >= df["DXY"].rolling(15).max() * 0.998
        gp_decoup_s = (((d10_s > 0.3) & (g10_s >= 0.0)) | (gold_hl_s & dxy_nh_s)).fillna(False)

        gsr_p85_s = df["GSR_P85"].fillna(85.0)
        gsr_roll_s = (df["GSR"].rolling(20).max() >= gsr_p85_s) & (df["GSR"] < df["GSR_SMA5"])
        gdx_firm_s = (df["GDX_GLD"] > df["GDX_GLD_5"]) | (
            df["GDX_GLD"].rolling(5).min() > df["GDX_GLD"].shift(5).rolling(10).min()
        )
        gp_intern_s = (gsr_roll_s & gdx_firm_s).fillna(False)

        vix_40_cool_s = (
            (df["VIX"].rolling(10).max() >= 40.0) &
            (df["VIX"] < df["VIX_SMA5"]) &
            (df["GOLD"] > df["GOLD"].rolling(10).min())
        ).fillna(False)
        gp_vix_s = vix_40_cool_s.copy()
        if peak_vix_yes:
            gp_vix_s.iloc[-1] = True

        flush_veto_s = ((df["GOLD_CHG"] <= -3.0) & ((df["TIPS_CHG_BP"] >= 10.0) | (df["DXY_CHG"] >= 1.0))).fillna(False)

        raw_gold_s = (
            gp_intern_s.astype(int) * 25 +
            gp_rates_s.astype(int) * 20 +
            gp_policy_s.astype(int) * 20 +
            gp_decoup_s.astype(int) * 15 +
            gp_vix_s.astype(int) * 10 +
            gp_xasset_s.astype(int) * 10
        )
        secular_score_series = pd.Series(
            np.where(flush_veto_s, np.minimum(np.maximum(0, raw_gold_s - 20), 55), np.minimum(100, raw_gold_s)),
            index=df.index, name="Secular_Score"
        )

        gold_conf       = int(secular_score_series.iloc[-1])
        gold_flush_veto = bool(flush_veto_s.iloc[-1])
        gp_internals    = bool(gp_intern_s.iloc[-1])
        gp_rates        = bool(gp_rates_s.iloc[-1])
        gp_policy       = bool(gp_policy_s.iloc[-1])
        gp_decouple     = bool(gp_decoup_s.iloc[-1])
        gp_vix_bridge   = bool(gp_vix_s.iloc[-1])
        gp_xasset       = bool(gp_xasset_s.iloc[-1])
        gdx_firm        = bool(gdx_firm_s.iloc[-1])
        gsr_p85_val     = float(gsr_p85_s.iloc[-1])
        dgs2_drop       = float(dgs2_drop_s.iloc[-1]) if pd.notna(dgs2_drop_s.iloc[-1]) else 0.0
        walcl_4w_b      = float(walcl_4w_s.iloc[-1]) if pd.notna(walcl_4w_s.iloc[-1]) else 0.0
        cut_spread      = float(cut_sprd_s.iloc[-1]) if pd.notna(cut_sprd_s.iloc[-1]) else 0.0
        gold_10d        = float(g10_s.iloc[-1]) if pd.notna(g10_s.iloc[-1]) else 0.0
        spx_10d         = float(s10_s.iloc[-1]) if pd.notna(s10_s.iloc[-1]) else 0.0
        dxy_10d         = float(d10_s.iloc[-1]) if pd.notna(d10_s.iloc[-1]) else 0.0

        if gold_flush_veto:
            g_verd, g_band = "NO", "VETOED (Active Liquidation / Rate Shock)"
            g_act = "Wait for forced-selling flush and real-yield spike to settle before deploying."
        elif gold_conf >= 70:
            g_verd, g_band = "YES", "HIGH CONFIDENCE SECULAR BOTTOM"
            g_act = "55-yr High-Confidence zone (10.8 PF / 73% Win at 63d). Macro and metals internals aligned."
        elif gold_conf >= 60:
            g_verd, g_band = "YES", "MODERATE CONFIDENCE BOTTOM"
            g_act = "55-yr Core YES zone (4.7 PF / 72% Win at 63d). Favor staged accumulation."
        elif gold_conf >= 50:
            g_verd, g_band = "NO", "ARMED / WATCHING"
            g_act = "Divergences building (max score possible in hawkish-Fed regimes without a bond pivot)."
        else:
            g_verd, g_band = "NO", "EARLY / NOT READY"
            g_act = "Macro headwinds or forced-selling risk still dominant."

        gold_above_200 = last["GOLD"] > last["GOLD_SMA200"]
        trend_str = f"Above 200-DMA (${last['GOLD_SMA200']:,.0f})" if gold_above_200 else f"Below 200-DMA (${last['GOLD_SMA200']:,.0f})"
        render_binary_hero(
            "Gold Secular Bottom Call (1976–2022 Framework)",
            g_verd, gold_conf, g_band, g_act,
            f"Trend Context: {trend_str} | Fed Balance Sheet 4w Δ: {walcl_4w_b:+.0f}B | 2Y vs Fed Funds: {-cut_spread:+.0f} bps",
            veto_msg=f"Gold {last['GOLD_CHG']:+.1f}% flush on rate/USD shock" if gold_flush_veto else None,
            high_cut=70
        )

        gdx_txt = "Firm" if gdx_firm else "Weak"
        pvix_txt = "YES" if peak_vix_yes else "NO"
        gold_tbl = pd.DataFrame([
            {"Pillar": "Adaptive GSR (≥1Y 85th Pct) Rollover & Miners (+25%)", "Status": "✅" if gp_internals else "⬜", "Live Reading": f"GSR {last['GSR']:.1f} (1Y 85th: {gsr_p85_val:.1f}, 5D: {last['GSR_SMA5']:.1f}) | GDX/GLD {gdx_txt}"},
            {"Pillar": "Real Yield or 2Y Treasury Plunge (+20%)", "Status": "✅" if gp_rates else "⬜", "Live Reading": f"10Y TIPS {last['DFII10']:.2f}% (20D {last['TIPS_SMA20']:.2f}%) | 2Y Drop: {dgs2_drop:.0f} bps"},
            {"Pillar": "Fed Balance Sheet / Rate-Cut Pricing (+20%)", "Status": "✅" if gp_policy else "⬜", "Live Reading": f"WALCL 4w: {walcl_4w_b:+.0f}B | DFF − 2Y: {cut_spread:+.0f} bps"},
            {"Pillar": "Rolling 10d Dollar Decoupling (+15%)", "Status": "✅" if gp_decouple else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% while DXY {dxy_10d:+.1f}%"},
            {"Pillar": "Peak VIX (>48) Margin-Call Bridge (+10%)", "Status": "✅" if gp_vix_bridge else "⬜", "Live Reading": f"Peak VIX Call: {pvix_txt} | 10d Max VIX {df['VIX'].tail(10).max():.1f}"},
            {"Pillar": "Cross-Asset Divergence vs S&P 500 (+10%)", "Status": "✅" if gp_xasset else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% vs SPX {spx_10d:+.1f}%"},
        ])
        st.dataframe(gold_tbl, width="stretch", hide_index=True)

        with st.expander("📖 Plain-English Guide to the 6 Gold Pillars", expanded=False):
            st.markdown("""
- **Adaptive GSR Rollover & Miners (+25%):** Highest-edge pillar across 55 years (`82%` 6-month win rate). When the Gold/Silver Ratio spikes into its 1-year top 15% and rolls below its 5-DMA while miners firm up, risk appetite is returning to metals.
- **Real Yield or 2Y Treasury Plunge (+20%):** Checks if inflation-adjusted 10Y yields (`TIPS`) or 2Y Treasury yields have rolled over—removing gold's biggest headwind.
- **Fed Balance Sheet / Rate-Cut Pricing (+20%):** Checks if the Fed is expanding its balance sheet (`WALCL` rising) or if the bond market is pricing in aggressive rate cuts.
- **Rolling 10d Dollar Decoupling (+15%):** If the dollar is still climbing and gold refuses to drop, institutional buyers are absorbing the selling.
- **Peak VIX (>48) Margin-Call Bridge (+10%):** Crash-liquidation booster once forced stock margin-call selling ends.
- **Cross-Asset Divergence vs. S&P 500 (+10%):** Checks if stocks are weak (`< 50-DMA`) while gold stops falling and outperforms.
            """)

        st.markdown("---")
        st.markdown("### Why Gold?")
        st.info(
            "Gold tends to outperform in secular bear markets and underperform in secular bull markets. "
            "This is highly relevant information to keep in mind as we steer towards a secular bear. "
            "Why is this? Gold price makes a lot more sense when you think about it in terms of flows. "
            "Gold only tends to go up when a major asset is having a very bad time. In the 1930s, it absorbed "
            "capital fleeing collapsing bank deposits and deflationary equity wipeouts. In the 1970s, it siphoned "
            "trillions in purchasing power out of both long-duration bonds and P/E-compressing equities as "
            "stagflation and the end of Bretton Woods broke the traditional 60/40 portfolio. From 2000 to 2011, "
            "it first fed off the unwinding of the late-90s mega-cap tech bubble and a multi-year dollar bear market, "
            "and then off toxic mortgage credit, bank solvency fears, and repressed 0% cash after 2008. And in this "
            "2020–2026 run, even with U.S. equities holding up, gold has been siphoning massive flows out of long-end "
            "sovereign bonds, sanction-exposed foreign FX reserves, and imploding Chinese property. Because gold’s "
            "float is a fraction of global stocks, real estate, and sovereign debt, even a 1%–2% leak out of "
            "whichever giant asset class is breaking is enough to drive a secular bull run."
        )

    # ==========================================================================
    # TAB 6: WEEKDAY ANOMALIES (EXPLICIT OUTLIER TOGGLE)
    # ==========================================================================
    with t6:
        st.subheader("S&P 500 Weekday Anomalies & Structural Decomposition")

        with st.expander("📖 Explainer: Key Findings from S&P 500 Weekday Metrics", expanded=False):
            st.markdown("""
- **Weekday Drift:** Across 10-year and 30-year windows, compounded S&P 500 returns are unevenly distributed across Monday–Friday.
- **Outlier Resilience:** Use the **Exclude Top/Bottom 3 Outliers** toggle to separate structural weekday drift from a handful of crash or short-squeeze sessions.
- **Overnight vs. Intraday Split (via SPY):** Uses real `SPY` traded opens to avoid synthetic `^GSPC` open distortion in the 1990s–2000s.
- **Regime & OpEx Filters:** Splits by **VIX <= 22 vs. VIX > 22** and **Monthly OpEx Week (3rd Friday)** vs. Regular Weeks.
            """)

        wc1, wc2, wc3, wc4 = st.columns(4)
        w_lookback = wc1.selectbox("Lookback Window", ["10 Years (2017–Present)", "30 Years (1997–Present)", "1 Year (Trailing 252d)"])
        w_vix_flt  = wc2.selectbox("VIX Regime Split", ["All Regimes", "Calm/Normal (VIX <= 22)", "Elevated/Crisis (VIX > 22)"])
        w_opex_flt = wc3.selectbox("OpEx Filter", ["All Weeks", "Monthly OpEx Week Only", "Regular Weeks Only"])
        w_drop_out = wc4.toggle("Exclude Top/Bottom 3 Outliers", value=False)

        wdf = hist_df.dropna(subset=["SPX_ret", "ON_ret", "ID_ret", "VIX"]).copy()
        if w_lookback.startswith("10"):
            wdf = wdf.loc["2017-01-01":]
        elif w_lookback.startswith("30"):
            wdf = wdf.loc["1997-01-01":]
        else:
            wdf = wdf.tail(252)

        if w_vix_flt == "Calm/Normal (VIX <= 22)":
            wdf = wdf[wdf["VIX"] <= 22.0]
        elif w_vix_flt == "Elevated/Crisis (VIX > 22)":
            wdf = wdf[wdf["VIX"] > 22.0]

        if w_opex_flt == "Monthly OpEx Week Only":
            wdf = wdf[wdf["Is_OpEx_Week"]]
        elif w_opex_flt == "Regular Weeks Only":
            wdf = wdf[~wdf["Is_OpEx_Week"]]

        if w_drop_out and len(wdf) > 10:
            drop_idx = wdf["SPX_ret"].nsmallest(3).index.union(wdf["SPX_ret"].nlargest(3).index)
            wdf = wdf.drop(drop_idx)

        day_map = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
        wdf["Weekday"] = wdf.index.weekday.map(day_map)

        w_rows = []
        for d_name in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
            sub = wdf[wdf["Weekday"] == d_name]
            if len(sub) == 0:
                continue
            w_rows.append({
                "Weekday": d_name, "Days": len(sub),
                "Compounded %": ((1.0 + sub["SPX_ret"] / 100.0).prod() - 1.0) * 100.0,
                "Mean %": sub["SPX_ret"].mean(), "Median %": sub["SPX_ret"].median(),
                "Win %": (sub["SPX_ret"] > 0).mean() * 100.0,
                "Overnight %": ((1.0 + sub["ON_ret"] / 100.0).prod() - 1.0) * 100.0,
                "Intraday %": ((1.0 + sub["ID_ret"] / 100.0).prod() - 1.0) * 100.0,
            })
        w_stats = pd.DataFrame(w_rows)

        if len(w_stats) > 0:
            best_row  = w_stats.loc[w_stats["Compounded %"].idxmax()]
            worst_row = w_stats.loc[w_stats["Compounded %"].idxmin()]
            out_badge = "Top/Bottom 3 Excluded" if w_drop_out else "All Days Included"
            st.info(
                f"🏆 **Best Day:** {best_row['Weekday']} (`{best_row['Compounded %']:+.1f}%` comp, `{best_row['Win %']:.1f}%` win)  |  "
                f"📉 **Worst Day:** {worst_row['Weekday']} (`{worst_row['Compounded %']:+.1f}%` comp, `{worst_row['Win %']:.1f}%` win)  |  "
                f"📊 **Outliers:** `{out_badge}`"
            )

            disp_w = w_stats.copy()
            disp_w["Compounded %"] = disp_w["Compounded %"].map(lambda x: f"{x:+.1f}%")
            disp_w["Mean %"]       = disp_w["Mean %"].map(lambda x: f"{x:+.2f}%")
            disp_w["Median %"]     = disp_w["Median %"].map(lambda x: f"{x:+.2f}%")
            disp_w["Win %"]        = disp_w["Win %"].map(lambda x: f"{x:.1f}%")
            disp_w["Overnight %"]  = disp_w["Overnight %"].map(lambda x: f"{x:+.1f}%")
            disp_w["Intraday %"]   = disp_w["Intraday %"].map(lambda x: f"{x:+.1f}%")
            st.dataframe(disp_w, width="stretch", hide_index=True)

            fig_w = make_subplots(
                rows=2, cols=1, vertical_spacing=0.14,
                subplot_titles=("Compounded Total Return by Weekday (%)", "Overnight vs. Intraday Compounded Return (SPY, %)")
            )
            bar_cols = ["#22c55e" if x >= 0 else "#ef4444" for x in w_stats["Compounded %"]]
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Compounded %"], marker_color=bar_cols, name="Total Close-to-Close"), row=1, col=1)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Overnight %"], marker_color="#38bdf8", name="Overnight (Close→Open)"), row=2, col=1)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Intraday %"], marker_color="#f59e0b", name="Intraday (Open→Close)"), row=2, col=1)
            fig_w.update_layout(
                height=620, barmode="group", template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0)
            )
            st.plotly_chart(fig_w, width="stretch", theme=None)
        else:
            st.warning("No trading days match the selected filter combination.")

    # ==========================================================================
    # TAB 7: SYSTEMATIC STRATEGIES (ALL-WEATHER & MULTI-REGIME ENGINES)
    # ==========================================================================
    with t7:
        st.subheader("Systematic Multi-Regime Portfolio Engines")
        st.markdown(
            "Mechanical, end-of-day portfolios engineered to balance **drawdown stress**, **long-term compounding**, and **execution simplicity**. "
            "Signals are evaluated once daily after the 4:00 PM ET close and executed at the next morning's open—requiring ~2–5 minutes per day and roughly 6–15 trades per year."
        )

        sys_data, thrust_meta = load_systematic_suite_data(_cache_v=9)
        spy_df = sys_data["SPY"]
        spy_now = spy_df.iloc[-1]
        spy_kiss = int(spy_now["KISS"])
        spy_vams = float(spy_now["VAMS"]) if pd.notna(spy_now["VAMS"]) else 0.0
        spy_rv21 = float(spy_now["RV21"]) if pd.notna(spy_now["RV21"]) else 0.15
        in_ibs = thrust_meta["in_ibs"]
        boost_rem = thrust_meta["boost_rem"]

        # ----------------------------------------------------------------------
        # STRATEGY 1: ALL-WEATHER LOW-STRESS ENGINE (80% KISS + 20% KMLM)
        # ----------------------------------------------------------------------
        st.markdown("### 1. All-Weather Low-Stress Engine (`80% KISS + 20% Permanent KMLM`)")
        st.caption("Best for: Minimal drawdown stress across both deflationary busts (2008, 2020) and stagflationary rate shocks (1970s, 2022) with zero shorting.")

        s1_eq_wt = 80 if spy_kiss == 1 else 0
        s1_cash_wt = 0 if spy_kiss == 1 else 80
        s1_state_lbl = "RISK-ON (80% Equities / 20% KMLM)" if spy_kiss == 1 else "DEFENSIVE (80% T-Bills / 20% KMLM)"

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("KISS Macro Gate", "BULLISH (1)" if spy_kiss == 1 else "BEARISH (0)", f"VAMS: {spy_vams:+.2f}", delta_color="off")
        a2.metric("Equity Sleeve (SPY / QQQ)", f"{s1_eq_wt}%", "100% of active risk sleeve", delta_color="off")
        a3.metric("T-Bills / Cash (SGOV)", f"{s1_cash_wt}%", "Auto-resets higher in rate shocks", delta_color="off")
        a4.metric("Managed Futures (KMLM)", "20%", "Permanent stagflation shock absorber", delta_color="off")
        st.info(f"**Current Target Allocation:** `{s1_state_lbl}` — Rebalance the 80/20 split quarterly or semi-annually.")

        with st.expander("📖 Finance Explainer: Why `80% KISS + 20% KMLM` Works Across Both 1970s & Modern Regimes", expanded=False):
            st.markdown("""
- **The Core Problem Solved:** Standard 60/40 portfolios fail in **stagflationary reratings** (1973–1974, 2022) because rising rates crush equities and long-duration bonds simultaneously. Conversely, hiding in Gold or Energy tactically fails in **deflationary liquidity panics** (2008) when correlations spike to 1.
- **The 80% Equity Gate (`KISS / VAMS`):** Computes a volatility-adjusted momentum score across 1-, 3-, 6-, and 12-month log returns (`40/30/20/10` weights) divided by 63-day realized volatility. Two consecutive negative closes move the 80% sleeve to **T-Bills (`SGOV`)**; five consecutive positive closes re-enter equities.
  - *64-Year Track Record (1962–Present):* Cut S&P 500 Max Drawdown from `-56.8%` to **`-24.5%`** while beating Buy & Hold price CAGR (`8.01%` vs. `7.41%`). During the 1968–1982 stagflationary secular bear, `KISS -> T-Bills` returned **`8.73%/yr`** with only a **`-12.4%`** Max Drawdown (vs. `-48.2%` B&H).
- **The 20% Permanent `KMLM` Sleeve:** Managed futures systematically trade trend across commodities, currencies, and sovereign bonds (going short bonds and long energy/commodities when inflation surges). Holding 20% permanently avoids the trap of trying to time commodity entries—cutting 2022 Max Drawdown to **`-6.5%`** (vs. `-24.5%` SPY) and delivering a **`1.44` Calmar** since 2021.
            """)

        st.divider()

        # ----------------------------------------------------------------------
        # STRATEGY 2: BASE #4 MULTI-REGIME ENGINE (HIGH-IBS + 42D THRUST + KISS)
        # ----------------------------------------------------------------------
        st.markdown("### 2. High-Return Multi-Regime Engine (`Base #4: High-IBS + 42d Thrust + KISS`)")
        st.caption("Best for: Maximizing long-term equity compounding (~16.4% est. TR CAGR since 1998, 0.70 Sharpe, -32.9% MaxDD at 0.97x avg exposure).")

        vol_target_exp = float(np.clip(0.18 / max(spy_rv21, 0.06), 0.75, 1.50))
        if in_ibs:
            b4_exp = -1.00 if spy_kiss == 0 else 0.00
            b4_tier = f"Tier 1: High-IBS Blowoff (Day {thrust_meta['ibs_days_out']}/10)"
            b4_exec = "Roth: 100% SH | Taxable: -1.0x MES Hedge" if b4_exp == -1.0 else "100% T-Bills (SGOV)"
        elif boost_rem > 0:
            b4_exp = 1.50
            b4_tier = f"Tier 2: 42d Breadth Thrust ({boost_rem}d left)"
            b4_exec = f"Roth: 50% SPY + 50% SSO | Taxable: +0.5x MES (Vol-Tgt Alt: {vol_target_exp:.2f}x)"
        elif spy_kiss == 1:
            b4_exp = 1.00
            b4_tier = "Tier 3: KISS Bullish Trend"
            b4_exec = "100% SPY / VOO"
        else:
            b4_exp = 0.00
            b4_tier = "Tier 3: KISS Bearish Cash"
            b4_exec = "100% T-Bills (SGOV)"

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Target Exposure", f"{b4_exp:+.2f}x", b4_tier, delta_color="off")
        b2.metric("42d Thrust Countdown", f"{boost_rem}d remaining", f"Last: {thrust_meta['last_thrust_date']}", delta_color="off")
        b3.metric("High-IBS State", f"ACTIVE (Day {thrust_meta['ibs_days_out']}/10)" if in_ibs else "Inactive", f"RSI2: {spy_now['RSI2']:.1f} | IBS: {spy_now['IBS']:.2f}", delta_color="off")
        b4.metric("Vol-Targeted Thrust Alt", f"{vol_target_exp:.2f}x", f"18% / RV21 ({spy_rv21*100:.1f}%)", delta_color="off")

        st.success(f"**Execution Blueprint ({spy_df.index[-1].strftime('%Y-%m-%d')}):** {b4_exec}")

        # Live Breadth Thrust Telemetry Strip
        bt1, bt2, bt3 = st.columns(3)
        bt1.metric("Breadth: % Stocks > 50-DMA", f"{thrust_meta['pct_above_50']:.1f}%", "Thrust Trigger: Cross ≥ 90%", delta_color="off")
        bt2.metric("Zweig Breadth Thrust (10-EMA)", f"{thrust_meta['zbt_now']:.3f}", "Trigger: < 0.400 → ≥ 0.615 in ≤10d", delta_color="off")
        bt3.metric("Whaley 5-Day Adv/Dec Ratio", f"{thrust_meta['whaley_now']:.2f} : 1", "Thrust Trigger: ≥ 3.00 : 1", delta_color="off")

        # Interactive Plotly Chart of SPY + KISS Regime + Base #4 Exposure
        plot_spy = spy_df.tail(378)  # ~1.5 years
        fig_sys = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.70, 0.30],
            subplot_titles=("SPY Price, 200-DMA & Systematic Triggers (18M)", "Base #4 Target Exposure (-1.0x to +1.5x)")
        )
        fig_sys.add_trace(go.Scatter(x=plot_spy.index, y=plot_spy["Close"], name="SPY Close", line=dict(color="#E5E7EB", width=1.8)), row=1, col=1)
        fig_sys.add_trace(go.Scatter(x=plot_spy.index, y=plot_spy["SMA200"], name="200-DMA", line=dict(color="#F59E0B", width=1.2, dash="dot")), row=1, col=1)

        ibs_pts = plot_spy[plot_spy["High_IBS"].fillna(False)]
        if not ibs_pts.empty:
            fig_sys.add_trace(go.Scatter(
                x=ibs_pts.index, y=ibs_pts["High"] * 1.012, mode="markers", name="High-IBS Trigger",
                marker=dict(color="#F43F5E", symbol="triangle-down", size=12)
            ), row=1, col=1)

        th_pts = plot_spy[plot_spy["Any_Thrust"].fillna(False)]
        if not th_pts.empty:
            fig_sys.add_trace(go.Scatter(
                x=th_pts.index, y=th_pts["Low"] * 0.988, mode="markers", name="Breadth Thrust (42d Boost)",
                marker=dict(color="#10B981", symbol="triangle-up", size=12)
            ), row=1, col=1)

        fig_sys.add_trace(go.Scatter(
            x=plot_spy.index, y=plot_spy["Base4_Exp"], name="Target Exposure",
            line=dict(color="#38bdf8", width=2.0, shape="hv"), fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.15)"
        ), row=2, col=1)
        fig_sys.add_hline(y=0.0, line_dash="dot", line_color="gray", row=2, col=1)
        fig_sys.add_hline(y=1.0, line_dash="dot", line_color="#22c55e", row=2, col=1)
        fig_sys.update_layout(
            height=520, template="plotly_dark", margin=dict(l=15, r=15, t=35, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0)
        )
        fig_sys.update_yaxes(title_text="SPY ($)", row=1, col=1)
        fig_sys.update_yaxes(title_text="Exposure (x)", row=2, col=1)
        st.plotly_chart(fig_sys, width="stretch", theme=None)

        with st.expander("📖 Finance Explainer: The 3-Tier Priority Hierarchy & Microstructure Edge", expanded=False):
            st.markdown("""
- **Strict Priority Order (Evaluated Daily After Close):**
  1. **Priority 1 — High-IBS Blowoff (`-1.0x` if `KISS == 0`, else `0.0x`):** Fires when `SPY < 200-DMA`, `RSI(2) >= 90`, and `IBS >= 0.80` (closing in the top 20% of the daily bar). Below the 200-DMA, trapped institutional capital turns sharp 2–3 day rallies into mechanical short-covering squeezes that exhaust immediately. Exits back to the underlying regime on the first close `< 5-DMA`, `RSI(2) <= 20`, or Day 10.
     - *Structural Caveat:* High-IBS is a **modern electronic-market edge** (post-1998 decimalization, ETFs, and options-dealer hedging). It did not work in 1962–1997 when daily index returns exhibited short-term momentum, but since 1998 it generalized across `SPY`, `QQQ`, `IWM`, and `TLT`.
  2. **Priority 2 — 42-Day Breadth Thrust (`1.50x` Leverage):** Fires when 90%+ of stocks surge above their 50-DMA, a Whaley 5-day 3:1 advance/decline surge hits, or a Zweig Breadth Thrust completes (`< 0.400` → `>= 0.615` within 10 days). Overrides `KISS == 0` for 42 trading days to capture institutional V-bottom FOMO before slow trend filters turn bullish.
     - *Lower-Stress Sizing Option:* Swapping blind `1.50x` for **Vol-Targeted Thrust (`min(1.50, 18% / RV21)`)** historically cut Max Drawdown from `-32.9%` to **`-22.4%`** (highest Calmar at `0.53`) at the cost of ~2.9%/yr in CAGR.
  3. **Priority 3 — KISS / VAMS Macro Gate (`1.00x` Bull / `0.00x` T-Bills):** Keeps you invested in secular bull markets and safely parked in T-Bills during multi-quarter crashes.
            """)

        st.divider()

        # ----------------------------------------------------------------------
        # SUPPLEMENTAL STRUCTURAL EDGE TRACKERS (FROM RESEARCH)
        # ----------------------------------------------------------------------
        st.markdown("### 3. Supplemental Research Trackers (Index Selection & Passive Flows)")
        sc1, sc2 = st.columns([1.0, 1.25])

        with sc1:
            st.markdown("**Passive-Flow Concentration (`XLG` Top-50 vs. `RSP` Equal-Weight)**")
            if "XLG" in sys_data and "RSP" in sys_data:
                xlg_c = sys_data["XLG"]["Close"]
                rsp_c = sys_data["RSP"]["Close"].reindex(xlg_c.index).ffill()
                ratio = (xlg_c / rsp_c).dropna()
                ratio_200 = ratio.rolling(200).mean()
                r_now = float(ratio.iloc[-1])
                r_200 = float(ratio_200.iloc[-1])
                r_63d = float((r_now / ratio.iloc[-63] - 1.0) * 100.0) if len(ratio) > 63 else 0.0
                p_lbl = "Mega-Cap Passive Bid (XLG/QQQ Leading)" if r_now > r_200 else "Broadening Regime (RSP Leading)"
                st.metric("XLG / RSP Ratio vs. 200-DMA", f"{r_now:.3f}", f"{r_63d:+.1f}% (3m) | {p_lbl}", delta_color="off")

                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(x=ratio.tail(252).index, y=ratio.tail(252), name="XLG / RSP", line=dict(color="#38bdf8", width=1.8)))
                fig_pr.add_trace(go.Scatter(x=ratio_200.tail(252).index, y=ratio_200.tail(252), name="200-DMA", line=dict(color="#F59E0B", width=1.2, dash="dot")))
                fig_pr.update_layout(height=250, template="plotly_dark", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
                st.plotly_chart(fig_pr, width="stretch", theme=None)

                st.caption(
                    "**Why It Matters (Mike Green Passive-Flow Thesis):** When market-cap-weighted 401(k) inflows dominate, marginal dollars push disproportionately into the largest stocks (`XLG` / `QQQ`). "
                    "Our falsification test confirmed `Long XLG / Short RSP` bled `-1.72%/yr` in 2006–2013 (low passive) before flipping to `+4.54%/yr` in 2014–Present (passive-dominant)."
                )

        with sc2:
            st.markdown("**Cross-Asset VAMS Rank & High-IBS Scanner (`SPY`, `QQQ`, `IWM`, `TLT`)**")
            eq_vams = {s: float(sys_data[s]["VAMS"].iloc[-1]) for s in ["SPY", "QQQ", "IWM"] if s in sys_data and pd.notna(sys_data[s]["VAMS"].iloc[-1])}
            top_eq = max(eq_vams, key=eq_vams.get) if eq_vams else "SPY"

            scan_rows = []
            for sym in ["SPY", "QQQ", "IWM", "TLT"]:
                if sym not in sys_data:
                    continue
                row = sys_data[sym].iloc[-1]
                scan_rows.append({
                    "Asset": f"⭐ {sym}" if sym == top_eq else sym,
                    "Regime": "Bull (>200D)" if row["Close"] >= row["SMA200"] else "Bear (<200D)",
                    "VAMS": f"{row['VAMS']:+.2f}" if pd.notna(row["VAMS"]) else "N/A",
                    "KISS": "BULL (1)" if row["KISS"] == 1 else "BEAR (0)",
                    "RSI(2)": f"{row['RSI2']:.1f}",
                    "IBS": f"{row['IBS']:.2f}",
                    "High-IBS": "🔥 TRIGGER" if bool(row["High_IBS"]) else "—",
                    "50D Reject": "🛡️ TRIGGER" if bool(row["Reject_50DMA"]) else "—",
                })
            st.dataframe(pd.DataFrame(scan_rows), width="stretch", hide_index=True)

            st.info(
                f"**VAMS Equity Leader:** `⭐ {top_eq}` currently holds the highest Volatility-Adjusted Momentum among `SPY` / `QQQ` / `IWM`."
            )
            st.caption(
                "**Why Track All Four:** Rotating into the highest-VAMS equity index lifted 2006–Present Base #4 Total Return from `17.16%` (`SPY`) to `20.92%` (`0.85` Sharpe). "
                "Cross-asset High-IBS also generated standalone alpha on `IWM` (`+537 bps/yr`), `QQQ` (`+236 bps/yr`), and `TLT` (`+229 bps/yr`). `GLD` is intentionally excluded because gold behaves as a breakout trend asset rather than a mean-reverter."
            )

render_dashboard()
