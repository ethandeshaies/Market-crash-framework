import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Bottom Timing Engine v2", layout="wide")

# ==============================================================================
# HELPERS: DATA EXTRACTION, INDICATORS & DEBOUNCING
# ==============================================================================
def extract_series(df_or_s, col_name=None):
    if isinstance(df_or_s, pd.Series):
        s = df_or_s.dropna()
    elif col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        s = s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    else:
        s = df_or_s.iloc[:, 0].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s

def load_fred_csv(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True)
    s.columns = [series_id]
    s[series_id] = pd.to_numeric(s[series_id], errors="coerce")
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(loss != 0, 100.0)

def calc_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist

def debounce(series, cooldown=10):
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) >= cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

# ==============================================================================
# 1. LIVE DATA LOADER (15-min cache)
# ==============================================================================
@st.cache_data(ttl=900)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG",
        "SPY", "RSP", "SMH", "IWM", "XLY", "XLP", "XLI", "XLU", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD", "HYG": "HYG",
        "SPY": "SPY", "RSP": "RSP", "SMH": "SMH", "IWM": "IWM",
        "XLY": "XLY", "XLP": "XLP", "XLI": "XLI", "XLU": "XLU", "IVE": "IVE", "IVW": "IVW"
    }
    for k, v in col_map.items():
        if k in close_df.columns:
            df[v] = extract_series(close_df, k).reindex(df.index)
        else:
            df[v] = np.nan

    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC").reindex(df.index)
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC").reindex(df.index)
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    if "Volume" in raw and "SPY" in raw["Volume"].columns:
        df["SPY_VOL"] = extract_series(raw["Volume"], "SPY").reindex(df.index)
    else:
        df["SPY_VOL"] = np.nan

    try:
        hy = load_fred_csv("BAMLH0A0HYM2")
        tips = load_fred_csv("DFII10")
        df = df.join(hy, how="left").join(tips, how="left")
    except Exception:
        df["BAMLH0A0HYM2"] = np.nan
        df["DFII10"] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])
    df["HY_OAS"] = df["BAMLH0A0HYM2"]

    # Price, Moving Averages, ATR, Oscillators
    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA10"]  = df["SPX"].rolling(10).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["SMA50"]  = df["SPX"].rolling(50).mean()
    df["SMA200"] = df["SPX"].rolling(200).mean()

    prev_c = df["SPX"].shift(1)
    tr = pd.concat([
        df["SPX_H"] - df["SPX_L"],
        (df["SPX_H"] - prev_c).abs(),
        (df["SPX_L"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    df["RSI14"] = calc_rsi(df["SPX"], 14)
    df["RSI2"]  = calc_rsi(df["SPX"], 2)
    df["MACD"], df["MACD_SIG"], df["MACD_H"] = calc_macd(df["SPX"])

    # Volatility Surface
    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_SMA5"]    = df["VIX"].rolling(5).mean()
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]

    # Sector Internals & Factors
    df["XLY_XLP"]    = df["XLY"] / df["XLP"]
    df["XLY_XLP_10"] = df["XLY_XLP"].rolling(10).mean()
    df["XLY_XLP_20"] = df["XLY_XLP"].rolling(20).mean()
    df["XLI_XLU"]    = df["XLI"] / df["XLU"]
    df["XLI_XLU_10"] = df["XLI_XLU"].rolling(10).mean()
    df["XLI_XLU_20"] = df["XLI_XLU"].rolling(20).mean()
    df["IWM_SPY"]    = df["IWM"] / df["SPY"]
    df["IWM_SPY_10"] = df["IWM_SPY"].rolling(10).mean()
    df["IWM_SPY_20"] = df["IWM_SPY"].rolling(20).mean()
    df["RSP_SPY"]    = df["RSP"] / df["SPY"]
    df["RSP_SPY_20"] = df["RSP_SPY"].rolling(20).mean()
    df["SMH_SPY"]    = df["SMH"] / df["SPY"]
    df["SMH_SPY_5"]  = df["SMH_SPY"].rolling(5).mean()
    df["SMH_SPY_20"] = df["SMH_SPY"].rolling(20).mean()
    df["IVE_IVW"]    = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"] = df["IVE_IVW"].rolling(20).mean()
    df["SPY_VOL_5"]  = df["SPY_VOL"].rolling(5).mean()
    df["SPY_VOL_20"] = df["SPY_VOL"].rolling(20).mean()

    # Macro & Gold
    df["HY_SMA5"]     = df["HY_OAS"].rolling(5).mean()
    df["HY_SMA10"]    = df["HY_OAS"].rolling(10).mean()
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()

    return df

# ==============================================================================
# 2. HISTORICAL SIGNAL ENGINE (STRICT ERA HYGIENE, 24-hr cache)
# ==============================================================================
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX9D", "SPY", "RSP", "SMH", "IWM", "XLY", "XLP", "XLI", "XLU"],
        start="1990-01-01", auto_adjust=False, progress=False
    )

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]   = spx_c
    h["SPX_H"] = extract_series(raw_spx, "High").reindex(h.index)
    h["SPX_L"] = extract_series(raw_spx, "Low").reindex(h.index)

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [
        ("^VIX", "VIX"), ("^VIX9D", "VIX9D"), ("SPY", "SPY"), ("RSP", "RSP"),
        ("SMH", "SMH"), ("IWM", "IWM"), ("XLY", "XLY"), ("XLP", "XLP"),
        ("XLI", "XLI"), ("XLU", "XLU")
    ]:
        if tk in mod_close.columns:
            h[col] = extract_series(mod_close, tk).reindex(h.index)
        else:
            h[col] = np.nan

    if "Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns:
        h["SPY_VOL"] = extract_series(raw_mod["Volume"], "SPY").reindex(h.index)
    else:
        h["SPY_VOL"] = np.nan

    try:
        hy_hist = load_fred_csv("BAMLH0A0HYM2")["BAMLH0A0HYM2"]
        h["HY_OAS"] = hy_hist.reindex(h.index).ffill(limit=5)
    except Exception:
        h["HY_OAS"] = np.nan

    # Base Technicals & Oscillators
    h["SMA5"]   = h["SPX"].rolling(5).mean()
    h["SMA10"]  = h["SPX"].rolling(10).mean()
    h["SMA20"]  = h["SPX"].rolling(20).mean()
    h["SMA50"]  = h["SPX"].rolling(50).mean()
    h["SMA200"] = h["SPX"].rolling(200).mean()

    prev_c = h["SPX"].shift(1)
    tr = pd.concat([
        h["SPX_H"] - h["SPX_L"],
        (h["SPX_H"] - prev_c).abs(),
        (h["SPX_L"] - prev_c).abs()
    ], axis=1).max(axis=1)
    h["ATR14"] = tr.rolling(14).mean()
    h["RSI14"] = calc_rsi(h["SPX"], 14)
    h["RSI2"]  = calc_rsi(h["SPX"], 2)
    h["MACD"], h["MACD_SIG"], h["MACD_H"] = calc_macd(h["SPX"])

    # Volatility Surface
    h["VIX_SMA5"]    = h["VIX"].rolling(5).mean()
    h["VIX_SMA20"]   = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]   = h["VIX"].rolling(20).std()
    h["VIX_BB_UP"]   = h["VIX_SMA20"] + 2 * h["VIX_STD20"]
    h["VIX_BB_DN"]   = h["VIX_SMA20"] - 2 * h["VIX_STD20"]
    h["VIX9D_Ratio"] = h["VIX9D"] / h["VIX"]

    # Internals & Credit
    h["HY_SMA5"]    = h["HY_OAS"].rolling(5).mean()
    h["HY_SMA10"]   = h["HY_OAS"].rolling(10).mean()
    h["HY_SMA20"]   = h["HY_OAS"].rolling(20).mean()
    h["XLY_XLP"]    = h["XLY"] / h["XLP"]
    h["XLY_XLP_5"]  = h["XLY_XLP"].rolling(5).mean()
    h["XLY_XLP_10"] = h["XLY_XLP"].rolling(10).mean()
    h["XLY_XLP_20"] = h["XLY_XLP"].rolling(20).mean()
    h["XLI_XLU"]    = h["XLI"] / h["XLU"]
    h["XLI_XLU_10"] = h["XLI_XLU"].rolling(10).mean()
    h["XLI_XLU_20"] = h["XLI_XLU"].rolling(20).mean()
    h["IWM_SPY"]    = h["IWM"] / h["SPY"]
    h["IWM_SPY_5"]  = h["IWM_SPY"].rolling(5).mean()
    h["IWM_SPY_10"] = h["IWM_SPY"].rolling(10).mean()
    h["IWM_SPY_20"] = h["IWM_SPY"].rolling(20).mean()
    h["RSP_SPY"]    = h["RSP"] / h["SPY"]
    h["RSP_SPY_20"] = h["RSP_SPY"].rolling(20).mean()
    h["SMH_SPY"]    = h["SMH"] / h["SPY"]
    h["SMH_SPY_5"]  = h["SMH_SPY"].rolling(5).mean()
    h["SPY_VOL_5"]  = h["SPY_VOL"].rolling(5).mean()
    h["SPY_VOL_20"] = h["SPY_VOL"].rolling(20).mean()

    # ==========================================================================
    # ERA GATE: Strict modern availability (prevents 1929 missing-data pollution)
    # ==========================================================================
    has_modern_era = h["HY_OAS"].notna() & h["XLY_XLP_20"].notna() & h["VIX"].notna()

    # Core Market Structure
    bear_regime  = (h["SPX"] < h["SMA200"]) | (h["SMA50"] < h["SMA200"])
    ma_declining = (h["SMA200"] < h["SMA200"].shift(20)) | (h["SMA50"] < h["SMA50"].shift(10))
    near_50_atr  = (h["SPX"] - h["SMA50"]).abs() <= (1.5 * h["ATR14"])
    near_200_atr = (h["SPX"] - h["SMA200"]).abs() <= (1.5 * h["ATR14"])
    overbt_ch    = (h["SPX_H"] >= (h["SMA20"] + 1.0 * h["ATR14"])) & (h["SPX"] < h["SMA200"])
    resist_5d    = (near_50_atr | near_200_atr | overbt_ch).rolling(5).max() > 0

    must_be_rally   = (h["SPX_H"].rolling(5).max() / h["SPX_L"].rolling(15).min() - 1) >= 0.035
    above_10d_5d    = (h["SPX"] > h["SMA10"]).rolling(5).max() > 0
    rally_exhausted = must_be_rally & above_10d_5d
    broke_3d_low    = h["SPX"] < h["SPX_L"].rolling(3).min().shift(1)
    vix_expanding   = h["VIX"].isna() | (h["VIX"] > h["VIX_SMA5"])

    # --- 1) MODERN v2 BEAR RALLY TOP (Strict 1999+ Internals + Divergence) ---
    spx_near_20h  = h["SPX_H"].rolling(5).max() >= (h["SPX_H"].rolling(20).max() * 0.99)
    rsi_bear_div  = spx_near_20h & (h["RSI14"].rolling(5).max() < (h["RSI14"].rolling(25).max() - 2.0))
    macd_bear_div = spx_near_20h & (h["MACD_H"].rolling(25).max() > 0) & (h["MACD_H"].rolling(5).max() < h["MACD_H"].rolling(25).max() * 0.85)
    vix_comp_5d   = ((h["VIX9D_Ratio"] < 0.88) | (h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.86)).rolling(5).max() > 0

    def_lead_top  = (h["XLY_XLP"] < h["XLY_XLP_20"]) | (h["XLI_XLU"] < h["XLI_XLU_20"]) | (h["XLY_XLP"] < h["XLY_XLP_5"])
    cred_widen    = (h["HY_OAS"] > h["HY_SMA5"]) & (h["HY_OAS"] > h["HY_OAS"].rolling(10).min() + 0.04)
    small_lag_top = (h["IWM_SPY"] < h["IWM_SPY_20"]) | (h["RSP_SPY"] < h["RSP_SPY_20"])
    mom_vol_top   = rsi_bear_div | macd_bear_div | vix_comp_5d
    ldr_vol_top   = (h["SMH_SPY"] < h["SMH_SPY_5"]) | (h["SPY_VOL_5"] < h["SPY_VOL_20"])

    def calc_score(pairs):
        num = pd.Series(0.0, index=h.index)
        den = pd.Series(0.0, index=h.index)
        for cond, avail, wt in pairs:
            num += cond.fillna(False).astype(float) * wt
            den += avail.astype(float) * wt
        return np.where(den >= 6.0, (num / den) * 10.0, np.nan)

    h["V2_Top_Score"] = calc_score([
        (def_lead_top,  h["XLY_XLP_20"].notna(), 2.5),
        (cred_widen,    h["HY_OAS"].notna(),     2.0),
        (small_lag_top, h["IWM_SPY_20"].notna() | h["RSP_SPY_20"].notna(), 2.0),
        (mom_vol_top,   h["VIX"].notna(),        2.0),
        (ldr_vol_top,   h["SPY_VOL_20"].notna() | h["SMH_SPY"].notna(), 1.5),
    ])

    h["V2_Bear_Top"] = debounce(
        has_modern_era & bear_regime & ma_declining & resist_5d & rally_exhausted &
        (h["V2_Top_Score"] >= 7.5) & broke_3d_low & vix_expanding,
        12
    )

    # --- 2) MODERN v2 OVERSOLD WARNING (3-5d RSI(2) Rubber-Band Snapback) ---
    dd_10pct      = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.10
    deep_stress   = dd_10pct | (h["VIX"] > 28)
    rsi2_extreme  = ((h["RSI2"] < 5.0) & (h["RSI2"].shift(1) < 10.0)) | (h["RSI2"] < 2.5)
    atr_stretch   = (h["SMA20"] - h["SPX"]) >= (2.0 * h["ATR14"])
    h["V2_Oversold_Warn"] = debounce(deep_stress & rsi2_extreme & atr_stretch, 10)

    # --- 3) MODERN v2 DURABLE BOTTOM (Anchored RSI + MACD-H Div + Internals, 1999+) ---
    dd_12pct       = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12
    was_washed_25d = (dd_12pct | (h["VIX"] > 30)).rolling(25).max() > 0

    # Anchored Multi-Swing Positive Divergence: panic 5-45d ago + retest/lower low + higher RSI & MACD-H
    prior_panic    = ((h["RSI14"] < 34) & (h["MACD_H"] < 0)).shift(5).rolling(40).max() > 0
    near_45d_low   = h["SPX_L"].rolling(8).min() <= (h["SPX_L"].rolling(45).min() * 1.03)
    rsi_pos_div    = h["RSI14"] > (h["RSI14"].rolling(45).min() + 3.0)
    macd_min_45    = h["MACD_H"].rolling(45).min()
    macd_pos_div   = (macd_min_45 < 0) & (h["MACD_H"] > (macd_min_45 * 0.70))
    macd_2d_up     = (h["MACD_H"] > h["MACD_H"].shift(1)) & (h["MACD_H"].shift(1) > h["MACD_H"].shift(2))
    anchored_div   = prior_panic & near_45d_low & rsi_pos_div & macd_pos_div & macd_2d_up

    # At least 2 of 3 Macro/Internal Confirmations
    conf_credit  = ((h["HY_OAS"] > h["HY_SMA20"]).rolling(25).max() > 0) & (h["HY_OAS"] < h["HY_SMA10"]) & (h["HY_OAS"] < h["HY_OAS"].rolling(25).max() - 0.15)
    conf_offense = (h["XLY_XLP"] > h["XLY_XLP_10"]) | (h["XLI_XLU"] > h["XLI_XLU_10"])
    conf_trend   = (h["SPX"] > h["SMA20"]) | (h["IWM_SPY"] > h["IWM_SPY_10"])
    conf_count   = conf_credit.astype(int) + conf_offense.astype(int) + conf_trend.astype(int)

    h["V2_Durable_Bot"] = debounce(has_modern_era & was_washed_25d & anchored_div & (conf_count >= 2), 25)

    # --- LEGACY SIGNALS (Preserved strictly for Strategy Lab comparison) ---
    rsi_ceil_5d = h["RSI14"].between(52, 68).rolling(5).max() > 0
    h["Leg_Top_1"] = debounce(bear_regime & ma_declining & resist_5d & rally_exhausted & rsi_ceil_5d & broke_3d_low & vix_expanding, 10)

    vix_comp_leg = ((h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.85)).rolling(5).max() > 0
    h["Leg_Top_2"] = debounce(h["VIX"].notna() & bear_regime & ma_declining & resist_5d & rally_exhausted & vix_comp_leg & broke_3d_low & vix_expanding, 10)

    prior_10d_low = h["SPX_L"].rolling(10).min().shift(1)
    undercut_rec  = (h["SPX_L"] < prior_10d_low) & (h["SPX"] > prior_10d_low)
    day_rng       = h["SPX_H"] - h["SPX_L"]
    close_pos     = pd.Series(np.where(day_rng > 0, (h["SPX"] - h["SPX_L"]) / day_rng, 0.5), index=h.index)
    rej_bar       = ((day_rng > 0) & (close_pos >= 0.65) & (h["SPX"] > h["SPX"].shift(1)))
    h["Leg_Bot_A"] = debounce((dd_12pct | (h["VIX"] > 30)) & atr_stretch.rolling(3).max().gt(0) & undercut_rec & rej_bar, 10)

    spx_60_low = (h["SPX"] <= h["SPX"].rolling(60).min().shift(1)).rolling(5).max() > 0
    vix_low_hi = (h["VIX"] < h["VIX"].rolling(60).max() * 0.90) & (h["VIX"] > 22)
    h["Leg_Bot_C"] = debounce(h["VIX"].notna() & (dd_12pct | (h["VIX"] > 30)) & spx_60_low & vix_low_hi & rsi_pos_div & rej_bar, 15)

    # Forward Performance Metrics (5d, 10d, 20d)
    h["MFE_5d_Long"]   = (h["SPX_H"].rolling(5).max().shift(-5) / h["SPX"] - 1) * 100.0
    h["MFE_5d_Short"]  = (h["SPX_L"].rolling(5).min().shift(-5) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1) * 100.0
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1) * 100.0

    return h

df = load_live_data()
hist_df = load_historical_signals()

# ==============================================================================
# 3. SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.title("Engine Controls")
if st.sidebar.button("Force Refresh Live Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### What-If Scenario Simulator")
sim_on = st.sidebar.checkbox("Enable What-If Simulator", value=False)
sim_spx_pct = st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_on)
sim_vix_val = st.sidebar.slider("Simulated Spot VIX", 10.0, 80.0, float(round(df["VIX"].iloc[-1], 1)), 0.5, disabled=not sim_on)

st.sidebar.markdown("---")
st.sidebar.markdown("### Peak VIX (>48) & Overrides")
vx1_price = st.sidebar.number_input("Front-Month VIX Future (VX1)", value=float(round(df["VIX"].iloc[-1], 2)), step=0.25)
credit_freezing = st.sidebar.checkbox("Funding / Repo Freeze Active (Veto Buys)", value=False)

last = df.iloc[-1].copy()
prev = df.iloc[-2].copy()
if sim_on:
    last["SPX"] = last["SPX"] * (1 + sim_spx_pct / 100.0)
    last["SPX_H"] = max(last["SPX_H"], last["SPX"])
    last["SPX_L"] = min(last["SPX_L"], last["SPX"])
    last["VIX"] = sim_vix_val
    last["VIX_Ratio"] = last["VIX"] / last["VIX3M"]
    last["RSI14"] = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5, 95)
    last["RSI2"]  = np.clip(last["RSI2"] + sim_spx_pct * 8.0, 1, 99)

# ==============================================================================
# 4. LIVE SIGNAL & REGIME COMPUTATIONS
# ==============================================================================
credit_stress = last["HY_OAS"] > last["HY_SMA20"]
rate_stress   = (last["DFII10"] > last["TIPS_SMA20"]) or (last["DXY"] > last["DXY_SMA20"])
macro_regime  = (
    "Dual Credit + Rate Stress" if (credit_stress and rate_stress) else
    "Credit Stress (HY OAS > 20D)" if credit_stress else
    "Rate / Dollar Pressure (TIPS or DXY > 20D)" if rate_stress else
    "Orderly / Macro Tailwind"
)

# Value vs Growth Crash Profile Classifier
ive_ivw_vs_20 = (last["IVE_IVW"] / last["IVE_IVW_20"] - 1) * 100.0 if pd.notna(last["IVE_IVW_20"]) else 0.0
crash_profile = (
    f"Valuation / Capex Unwind (Value +{ive_ivw_vs_20:.1f}% vs 20D — 2000/2022 Style)"
    if ive_ivw_vs_20 > 0 else
    f"Credit / Cyclical Crunch (Value {ive_ivw_vs_20:.1f}% vs 20D — 2008 Style)"
)

# Live v2 Top Check
recent_5 = df.tail(5)
prior_3d_low   = df["SPX_L"].iloc[-4:-1].min()
bear_live      = (last["SPX"] < last["SMA200"]) or (last["SMA50"] < last["SMA200"])
ma_decl_live   = (last["SMA200"] < df["SMA200"].iloc[-20]) or (last["SMA50"] < df["SMA50"].iloc[-10])
resist_live    = bool((((recent_5["SPX"] - recent_5["SMA50"]).abs() <= 1.5 * recent_5["ATR14"]) |
                       ((recent_5["SPX"] - recent_5["SMA200"]).abs() <= 1.5 * recent_5["ATR14"]) |
                       ((recent_5["SPX_H"] >= recent_5["SMA20"] + 1.0 * recent_5["ATR14"]) & (recent_5["SPX"] < recent_5["SMA200"]))).any())
rally_live     = ((df["SPX_H"].tail(5).max() / df["SPX_L"].tail(15).min() - 1) >= 0.035) and bool((recent_5["SPX"] > recent_5["SMA10"]).any())
broke_3d_live  = last["SPX"] < prior_3d_low
vix_exp_live   = last["VIX"] > last["VIX_SMA5"]

spx_near_20h_l  = df["SPX_H"].tail(5).max() >= (df["SPX_H"].tail(20).max() * 0.99)
rsi_bear_div_l  = spx_near_20h_l and (df["RSI14"].tail(5).max() < df["RSI14"].tail(25).max() - 2.0)
macd_bear_div_l = spx_near_20h_l and (df["MACD_H"].tail(25).max() > 0) and (df["MACD_H"].tail(5).max() < df["MACD_H"].tail(25).max() * 0.85)
vix_comp_l      = bool(((recent_5["VIX9D_Ratio"] < 0.88) | (recent_5["VIX"] <= recent_5["VIX_BB_DN"]) | (recent_5["VIX"] < recent_5["VIX_SMA20"] * 0.86)).any())

def_lead_l   = (last["XLY_XLP"] < last["XLY_XLP_20"]) or (last["XLI_XLU"] < last["XLI_XLU_20"])
cred_widen_l = (last["HY_OAS"] > last["HY_SMA5"]) and (last["HY_OAS"] > df["HY_OAS"].tail(10).min() + 0.04)
small_lag_l  = (last["IWM_SPY"] < last["IWM_SPY_20"]) or (last["RSP_SPY"] < last["RSP_SPY_20"])
mom_vol_l    = rsi_bear_div_l or macd_bear_div_l or vix_comp_l
ldr_vol_l    = (last["SMH_SPY"] < last["SMH_SPY_5"]) or (last["SPY_VOL_5"] < last["SPY_VOL_20"])

v2_top_pts  = def_lead_l * 2.5 + cred_widen_l * 2.0 + small_lag_l * 2.0 + mom_vol_l * 2.0 + ldr_vol_l * 1.5
v2_top_trig = bear_live and ma_decl_live and resist_live and rally_live and (v2_top_pts >= 7.5) and broke_3d_live and vix_exp_live

# Live v2 Oversold Warning Check (3-5d Snapback)
dd_peak_live  = (last["SPX"] / df["SPX"].tail(252).max() - 1) * 100.0
deep_str_live = (dd_peak_live <= -10.0) or (last["VIX"] > 28.0)
rsi2_ext_live = ((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5)
atr_str_live  = (last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"])
v2_snap_score = int(round(sum([deep_str_live, rsi2_ext_live, atr_str_live]) / 3 * 100))
v2_snap_trig  = deep_str_live and rsi2_ext_live and atr_str_live

# Live v2 Durable Bottom Check (20d+ Turn)
was_washed_l  = bool((((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12) | (df["VIX"] > 30)).tail(25).any())
prior_panic_l = bool(((df["RSI14"] < 34) & (df["MACD_H"] < 0)).iloc[-45:-5].any())
near_45_low_l = df["SPX_L"].tail(8).min() <= (df["SPX_L"].tail(45).min() * 1.03)
rsi_pdiv_l    = last["RSI14"] > (df["RSI14"].tail(45).min() + 3.0)
macd_min45_l  = df["MACD_H"].tail(45).min()
macd_pdiv_l   = (macd_min45_l < 0) and (last["MACD_H"] > macd_min45_l * 0.70)
macd_2d_up_l  = (last["MACD_H"] > prev["MACD_H"]) and (prev["MACD_H"] > df["MACD_H"].iloc[-3])
anchored_div_l = prior_panic_l and near_45_low_l and rsi_pdiv_l and macd_pdiv_l and macd_2d_up_l

conf_cred_l  = bool((df["HY_OAS"].tail(25) > df["HY_SMA20"].tail(25)).any()) and (last["HY_OAS"] < last["HY_SMA10"]) and (last["HY_OAS"] < df["HY_OAS"].tail(25).max() - 0.15)
conf_off_l   = (last["XLY_XLP"] > last["XLY_XLP_10"]) or (last["XLI_XLU"] > last["XLI_XLU_10"])
conf_trnd_l  = (last["SPX"] > last["SMA20"]) or (last["IWM_SPY"] > last["IWM_SPY_10"])
conf_cnt_l   = sum([conf_cred_l, conf_off_l, conf_trnd_l])
v2_dur_score = int(round((sum([was_washed_l, prior_panic_l and rsi_pdiv_l and macd_pdiv_l, macd_2d_up_l, conf_cnt_l >= 2]) / 4) * 100))
v2_dur_trig  = was_washed_l and anchored_div_l and (conf_cnt_l >= 2) and (not credit_freezing)

# Gold Secular Bottom Pillars
gold_p1 = (last["DFII10"] > 2.50) and (last["DFII10"] < last["TIPS_SMA50"])
gold_p2 = (last["GOLD"] > df["GOLD"].tail(20).min() * 1.02) and (last["SPX"] < last["SMA50"])
gold_p3 = (last["GOLD"] > prev["GOLD"]) and (last["DXY"] > prev["DXY"])
gold_p4 = (last["GDX_GLD"] > df["GDX_GLD"].tail(20).min() * 1.02) and (last["GSR"] < df["GSR"].tail(20).max())
gold_p5 = last["GOLD"] > last["GOLD_SMA200"]
gold_score = sum([gold_p1, gold_p2, gold_p3, gold_p4, gold_p5])

# ==============================================================================
# 5. HEADER & TOP TICKER STRIP
# ==============================================================================
st.title("Macro Cycle & Market Internals Cockpit (v2)")
sim_badge = "  |  ⚠️ **WHAT-IF SIMULATOR ACTIVE**" if sim_on else ""
st.caption(f"Last Close: **{df.index[-1].strftime('%Y-%m-%d')}** | Data: Yahoo Finance + FRED{sim_badge}")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
c2.metric("VIX / VIX3M", f"{last['VIX_Ratio']:.3f}", f"VIX {last['VIX']:.1f}")
c3.metric("10Y TIPS Real", f"{last['DFII10']:.2f}%", f"50D {last['TIPS_SMA50']:.2f}%")
c4.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", f"10D {last['HY_SMA10']:.2f}%")
c5.metric("Offense/Def (XLY/XLP)", f"{(last['XLY_XLP']/last['XLY_XLP_20']-1)*100:+.1f}%", "vs 20-DMA")
c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

# ==============================================================================
# 6. TABS
# ==============================================================================
t1, t2, t3, t4, t5 = st.tabs([
    "Executive Cockpit",
    "Strategy Lab & Backtest",
    "Peak VIX (>48)",
    "Gold Secular Bottom",
    "Live Macro Charts"
])

def chk(flag, text):
    return f"- {'✅' if flag else '⬜'} {text}"

# ==============================================================================
# TAB 1: EXECUTIVE COCKPIT (PLAIN-ENGLISH DECISIONS + CLEAN CHARTS)
# ==============================================================================
with t1:
    # 1. Three-Card Executive Traffic Light
    e1, e2, e3 = st.columns([1.2, 1.5, 1.1])
    with e1:
        st.markdown("##### 1. Market Regime & Crash Type")
        trend_lbl = "🔴 Bearish (Below 200-DMA)" if last["SPX"] < last["SMA200"] else "🟢 Bullish (Above 200-DMA)"
        st.info(f"**Trend:** {trend_lbl}\n\n**Macro Filter:** {macro_regime}\n\n**Factor Profile:** {crash_profile}")

    with e2:
        st.markdown("##### 2. Current Actionable Stance")
        if v2_dur_trig:
            st.success(f"🟢 **DURABLE BOTTOM TRIGGERED**\n\nAnchored RSI + MACD-H divergence confirmed with {conf_cnt_l}/3 macro internals. Begin staged core accumulation.")
        elif v2_top_trig:
            st.error(f"🔴 **BEAR RALLY TOP TRIGGERED ({v2_top_pts:.1f}/10)**\n\nDefensives leading & 3-day low broken on expanding VIX. High-conviction trim/hedge zone.")
        elif v2_snap_trig:
            st.warning(f"🟡 **OVERSOLD WARNING (3–5d Bounce Risk)**\n\n`RSI(2)` at **{last['RSI2']:.1f}** & stretched >2x ATR. Do not panic-sell or chase fresh shorts here.")
        else:
            st.info(
                f"⚪ **STAND ASIDE / WAIT FOR TRIGGER**\n\n"
                f"No active v2 signal. Watch for a rally top breakdown below **{prior_3d_low:,.1f}** "
                f"(Top Score: **{v2_top_pts:.1f}/10**) or deep washout (**{dd_peak_live:.1f}%** from peak)."
            )

    with e3:
        st.markdown("##### 3. Volatility Guardrails (2x ATR)")
        st.markdown(
            f"- **Daily Volatility (ATR14):** `{last['ATR14']:.1f} pts` ({last['ATR14']/last['SPX']*100:.2f}%)\n"
            f"- **Long Invalidation:** `{last['SPX'] - 2*last['ATR14']:,.1f}`\n"
            f"- **Short Invalidation:** `{last['SPX'] + 2*last['ATR14']:,.1f}`\n"
            f"- **200-DMA Level:** `{last['SMA200']:,.1f}` ({(last['SPX']/last['SMA200']-1)*100:+.1f}%)"
        )

    # 2. Plain-English Market Internals & Momentum Gauges
    st.markdown("---")
    st.subheader("Market Internals & Momentum Gauges")
    xly_pct = (last["XLY_XLP"] / last["XLY_XLP_20"] - 1) * 100.0
    xli_pct = (last["XLI_XLU"] / last["XLI_XLU_20"] - 1) * 100.0
    iwm_pct = (last["IWM_SPY"] / last["IWM_SPY_20"] - 1) * 100.0
    smh_pct = (last["SMH_SPY"] / last["SMH_SPY_20"] - 1) * 100.0
    hy_bps  = (last["HY_OAS"] - last["HY_SMA10"]) * 100.0

    gauges = pd.DataFrame([
        {
            "Market Pillar": "Offense vs. Defense (XLY/XLP & XLI/XLU)",
            "Status": "🔴 Defensives Leading" if (xly_pct < 0 or xli_pct < 0) else "🟢 Offense Leading",
            "Reading": f"Discretionary/Staples {xly_pct:+.1f}% | Ind/Utils {xli_pct:+.1f}% vs 20D",
            "What It Means": "Institutions rotating into Staples/Utilities warns of rally exhaustion."
        },
        {
            "Market Pillar": "Corporate Credit Stress (FRED HY OAS)",
            "Status": "🔴 Widening Stress" if hy_bps > 4 else ("🟢 Tightening / Peaked" if conf_cred_l else "⚪ Stable"),
            "Reading": f"{last['HY_OAS']:.2f}% ({hy_bps:+.0f} bps vs 10-DMA)",
            "What It Means": "True credit spreads (zero bond-duration distortion)."
        },
        {
            "Market Pillar": "Risk Appetite & Breadth (IWM/SPY & RSP/SPY)",
            "Status": "🔴 Narrow / Small Caps Lagging" if small_lag_l else "🟢 Broad Participation",
            "Reading": f"Small Caps {iwm_pct:+.1f}% vs 20D | Equal-Weight {(last['RSP_SPY']/last['RSP_SPY_20']-1)*100:+.1f}%",
            "What It Means": "Healthy rallies pull small caps higher; bear traps narrow to mega-caps."
        },
        {
            "Market Pillar": "Cycle Leader Canary (SMH/SPY)",
            "Status": "🔴 Semis/AI Rolling Over" if last["SMH_SPY"] < last["SMH_SPY_5"] else "🟢 Semis/AI Leading",
            "Reading": f"SMH/SPY {smh_pct:+.1f}% vs 20-DMA",
            "What It Means": "Capex cycle leaders typically break first at tops and stabilize first at bottoms."
        },
        {
            "Market Pillar": "Momentum & Oscillators (RSI & MACD-H)",
            "Status": "🟢 Positive Div + Uptick" if anchored_div_l else ("🔴 Bearish Div" if (rsi_bear_div_l or macd_bear_div_l) else ("🟡 RSI(2) Washout" if rsi2_ext_live else "⚪ Neutral")),
            "Reading": f"RSI(14): {last['RSI14']:.1f} | RSI(2): {last['RSI2']:.1f} | MACD-H: {last['MACD_H']:+.1f}",
            "What It Means": "RSI(2) flags 3–5d snapbacks; Anchored RSI+MACD-H flags multi-week turns."
        },
    ])
    st.dataframe(gauges, use_container_width=True, hide_index=True)

    # 3. Three Clean Signal Readiness Cards
    st.markdown("---")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(f"#### 🔴 Bear Rally Top (`{v2_top_pts:.1f} / 10`)")
        st.progress(min(v2_top_pts / 10.0, 1.0))
        st.markdown("\n".join([
            chk(bear_live and ma_decl_live, "Bear Regime + Declining 50/200-DMA"),
            chk(rally_live and resist_live, "≥3.5% Rally + Resistance Hit (MA or Channel)"),
            chk(def_lead_l, "Defensives Leading (`XLY/XLP` or `XLI/XLU` weak)"),
            chk(cred_widen_l, "FRED HY OAS Widening > 5-DMA"),
            chk(mom_vol_l, "Bearish RSI/MACD-H Div or VIX Compression"),
            chk(broke_3d_live and vix_exp_live, f"**TRIGGER:** Close < 3d Low ({prior_3d_low:,.1f}) + VIX > 5D"),
        ]))

    with s2:
        st.markdown(f"#### 🟡 Oversold Warning (`{v2_snap_score}%`)")
        st.progress(v2_snap_score / 100.0)
        st.markdown("\n".join([
            chk(deep_str_live, f"Stress Context (≤-10% DD or VIX > 28): **{dd_peak_live:.1f}%**"),
            chk(rsi2_ext_live, f"Extreme `RSI(2)` (<5 for 2d or <2.5): **{last['RSI2']:.1f}**"),
            chk(atr_str_live, f"Stretched ≥2x ATR below 20-DMA ({last['SMA20'] - 2*last['ATR14']:,.1f})"),
            "- *Horizon:* **3–5 trading days** (cover shorts / avoid panic selling).",
        ]))

    with s3:
        st.markdown(f"#### 🟢 Durable Bottom (`{v2_dur_score}%`)")
        st.progress(v2_dur_score / 100.0)
        st.markdown("\n".join([
            chk(was_washed_l, "Deep Washout (≤-12% DD or VIX > 30) in 25d"),
            chk(prior_panic_l and rsi_pdiv_l and macd_pdiv_l, "Anchored RSI(14) + MACD-H Positive Divergence"),
            chk(macd_2d_up_l, "MACD Histogram Rising 2 Straight Days"),
            chk(conf_cnt_l >= 2, f"Internals Confirming (**{conf_cnt_l}/3**: Credit, Offense, Trend)"),
            "- *Horizon:* **20+ trading days** (rare 1–3x per bear market).",
        ]))

    # 4. Clean Interactive Chart Explorer (Split into 2 Clean Views)
    st.markdown("---")
    st.subheader("Interactive Market & Analog Chart")
    view_mode = st.radio(
        "Chart View",
        ["View A: Single-Crisis Deep Dive (Clean Signals + Oscillators)", "View B: Multi-Crisis Path Overlay (No Dot Clutter)"],
        horizontal=True
    )

    analog_peaks = {
        "2026 Live Cycle":   (str(df["SPX"].tail(180).idxmax().date()), "#10b981"),
        "2022 Rate Shock":   ("2022-01-03", "#a855f7"),
        "2007–2009 GFC":     ("2007-10-09", "#f59e0b"),
        "2000–2002 Dot-Com": ("2000-09-01", "#3b82f6"),
        "1929–1932 Crash":   ("1929-09-03", "#ef4444"),
    }

    if view_mode.startswith("View A"):
        vc1, vc2 = st.columns([1.5, 1.5])
        with vc1:
            chosen_crisis = st.selectbox("Select Period to Inspect", list(analog_peaks.keys()), index=1)
        with vc2:
            deep_days = st.slider("Trading Days Shown", 90, 500, 280, 20)

        start_dt = pd.Timestamp(analog_peaks[chosen_crisis][0])
        if chosen_crisis == "2026 Live Cycle":
            sub = hist_df.tail(deep_days).copy()
        else:
            sub = hist_df.loc[start_dt:].head(deep_days).copy()

        fig_deep = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.70, 0.30], vertical_spacing=0.06,
            subplot_titles=(f"{chosen_crisis} — S&P 500 & Clean v2 Signals", "MACD Histogram & RSI(14) Momentum")
        )
        fig_deep.add_trace(go.Scatter(x=sub.index, y=sub["SPX"], name="S&P 500", line=dict(color="white", width=2)), row=1, col=1)
        fig_deep.add_trace(go.Scatter(x=sub.index, y=sub["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1.2, dash="dot")), row=1, col=1)
        fig_deep.add_trace(go.Scatter(x=sub.index, y=sub["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.2, dash="dash")), row=1, col=1)

        # Plot only the 3 clean v2 signals
        v2_plot_cfg = [
            ("V2_Bear_Top",      "🔴 Bear Rally Top",     "#ef4444", "triangle-down", 13, "MFE_10d_Short"),
            ("V2_Oversold_Warn", "🟡 Oversold (3–5d)",    "#facc15", "circle",        10, "MFE_5d_Long"),
            ("V2_Durable_Bot",   "🟢 Durable Bottom",     "#22c55e", "diamond",       13, "Fwd_20d_Ret"),
        ]
        for col_k, name_k, color_k, sym_k, sz_k, metric_k in v2_plot_cfg:
            hits = sub[sub[col_k]]
            if len(hits) > 0:
                htexts = [
                    f"<b>{name_k}</b><br>{dt.strftime('%Y-%m-%d')} | SPX: {r['SPX']:,.1f}<br>"
                    f"5d Best: {r['MFE_5d_Long' if 'Top' not in col_k else 'MFE_5d_Short']:+.1f}% | "
                    f"20d Close: {r['Fwd_20d_Ret']:+.1f}%"
                    if pd.notna(r["Fwd_20d_Ret"]) else f"<b>{name_k}</b><br>{dt.strftime('%Y-%m-%d')} | SPX: {r['SPX']:,.1f}"
                    for dt, r in hits.iterrows()
                ]
                fig_deep.add_trace(go.Scatter(
                    x=hits.index, y=hits["SPX"], mode="markers", name=name_k,
                    marker=dict(color=color_k, symbol=sym_k, size=sz_k, line=dict(color="white", width=1)),
                    hovertext=htexts, hoverinfo="text"
                ), row=1, col=1)

        # Sub-panel: MACD Histogram (bars) + RSI(14) line
        macd_colors = np.where(sub["MACD_H"] >= 0, "#22c55e", "#ef4444")
        fig_deep.add_trace(go.Bar(x=sub.index, y=sub["MACD_H"], name="MACD Hist", marker_color=macd_colors, opacity=0.55), row=2, col=1)
        fig_deep.add_trace(go.Scatter(x=sub.index, y=sub["RSI14"] - 50, name="RSI(14) - 50", line=dict(color="#38bdf8", width=1.5)), row=2, col=1)
        fig_deep.add_hline(y=0, line_color="gray", line_width=0.8, row=2, col=1)

        fig_deep.update_layout(
            height=580, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0)
        )
        st.plotly_chart(fig_deep, use_container_width=True, theme=None)

    else:
        oc1, oc2, oc3 = st.columns([1.1, 1.1, 2.8])
        with oc1:
            anchor_date = st.date_input("2026 Cycle Peak Date", value=df["SPX"].tail(180).idxmax().date())
        with oc2:
            horizon_days = st.slider("Trading Days From Peak", 60, 450, 260, 20)
        with oc3:
            sel_analogs = st.multiselect(
                "Compare Historical Crises",
                ["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock", "1929–1932 Crash"],
                default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"]
            )

        curr_slice = hist_df.loc[pd.Timestamp(anchor_date):].head(horizon_days).copy()
        curr_slice["Rebased"] = (curr_slice["SPX"] / curr_slice["SPX"].iloc[0]) * 100.0 if len(curr_slice) else np.nan
        curr_slice["Day"] = np.arange(len(curr_slice))

        fig_ov = go.Figure()
        match_rows = []
        for name in sel_analogs:
            p_date, color = analog_peaks[name]
            h_slice = hist_df.loc[pd.Timestamp(p_date):].head(horizon_days).copy()
            if len(h_slice) > 5:
                h_slice["Rebased"] = (h_slice["SPX"] / h_slice["SPX"].iloc[0]) * 100.0
                h_slice["Day"] = np.arange(len(h_slice))
                fig_ov.add_trace(go.Scatter(
                    x=h_slice["Day"], y=h_slice["Rebased"], mode="lines", name=name,
                    line=dict(color=color, width=2.0), opacity=0.80,
                    customdata=h_slice.index.strftime("%Y-%m-%d"),
                    hovertemplate=f"<b>{name}</b><br>Day %{{x}} (%{{customdata}})<br>Rebased: %{{y:.1f}}<extra></extra>"
                ))
                overlap = min(len(curr_slice), len(h_slice))
                if overlap >= 5:
                    corr = np.corrcoef(curr_slice["Rebased"].values[:overlap], h_slice["Rebased"].values[:overlap])[0, 1]
                    hist_dd = h_slice["Rebased"].values[overlap - 1] - 100.0
                    curr_dd = curr_slice["Rebased"].values[-1] - 100.0
                    fwd_idx = min(overlap - 1 + 20, len(h_slice) - 1)
                    hist_fwd = (h_slice["Rebased"].values[fwd_idx] / h_slice["Rebased"].values[overlap - 1] - 1) * 100.0
                    match_rows.append({
                        "Historical Crisis": name,
                        "Current Day": overlap - 1,
                        "2026 Drawdown": f"{curr_dd:+.1f}%",
                        "Analog Drawdown (Same Day)": f"{hist_dd:+.1f}%",
                        "Path Correlation": f"{corr:.2f}",
                        "Historical Next 20d Move": f"{hist_fwd:+.1f}%"
                    })

        if len(curr_slice) > 0:
            fig_ov.add_trace(go.Scatter(
                x=curr_slice["Day"], y=curr_slice["Rebased"], mode="lines", name="2026 Live SPX",
                line=dict(color="#10b981", width=3.5),
                customdata=curr_slice.index.strftime("%Y-%m-%d"),
                hovertemplate="<b>2026 Live SPX</b><br>Day %{x} (%{customdata})<br>Rebased: %{y:.1f}<extra></extra>"
            ))
        fig_ov.add_hline(y=100, line_dash="dot", line_color="gray")
        fig_ov.update_layout(
            height=460, template="plotly_dark",
            xaxis_title="Trading Days Since Peak (Day 0 = Peak)",
            yaxis_title="Rebased S&P 500 (Peak = 100)",
            margin=dict(l=20, r=20, t=25, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        st.plotly_chart(fig_ov, use_container_width=True, theme=None)
        if match_rows:
            st.dataframe(pd.DataFrame(match_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: STRATEGY LAB & HEAD-TO-HEAD BACKTEST (MODERN v2 vs LEGACY)
# ==============================================================================
with t2:
    st.subheader("Strategy Lab: Multi-Horizon Backtest (Modern v2 vs. Legacy)")
    st.caption("Strict Era Hygiene active: Modern v2 credit/sector strategies only fire & score on 1999+ crises (2000, 2008, 2022) and never pollute 1929.")

    lab_c1, lab_c2 = st.columns([2.2, 1.0])
    with lab_c1:
        lab_crises = st.multiselect(
            "Select Bear Markets to Backtest",
            ["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock", "1929–1932 Crash"],
            default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"]
        )
    with lab_c2:
        lab_days = st.slider("Backtest Window (Trading Days)", 120, 600, 350, 20)

    lab_meta = {
        "V2_Bear_Top":      ("🔴 v2 Bear Rally Top (1999+)",       "Modern v2", "Short (Top)",    "1999+"),
        "V2_Oversold_Warn": ("🟡 v2 Oversold Warning (RSI2)",      "Modern v2", "Bounce (3–5d)",  "All Eras"),
        "V2_Durable_Bot":   ("🟢 v2 Durable Bottom (1999+)",       "Modern v2", "Long (20d+)",    "1999+"),
        "Leg_Top_1":        ("Legacy Top 1 (Inst. Ceiling)",       "Legacy",    "Short (Top)",    "All Eras"),
        "Leg_Top_2":        ("Legacy Top 2 (VIX Compression)",     "Legacy",    "Short (Top)",    "1990+"),
        "Leg_Bot_A":        ("Legacy Bot A (Spring/Rej)",          "Legacy",    "Long (Bounce)",  "All Eras"),
        "Leg_Bot_C":        ("Legacy Bot C (Dual Div)",            "Legacy",    "Long (20d+)",    "1990+"),
    }

    bt_rows = []
    for k, (label, tier, direction, era) in lab_meta.items():
        is_top = "Top" in k
        m5_col  = "MFE_5d_Short" if is_top else "MFE_5d_Long"
        m10_col = "MFE_10d_Short" if is_top else "MFE_10d_Long"
        m5, m10, r20 = [], [], []
        for cname in lab_crises:
            p_date, _ = analog_peaks[cname]
            sub = hist_df.loc[pd.Timestamp(p_date):].head(lab_days)
            hits = sub[sub[k]]
            m5.extend(hits[m5_col].dropna().tolist())
            m10.extend(hits[m10_col].dropna().tolist())
            r20.extend(hits["Fwd_20d_Ret"].dropna().tolist())
        if m5:
            a5, a10, a20 = np.array(m5), np.array(m10), np.array(r20)
            w5  = (a5 <= -2.0).sum() if is_top else (a5 >= 2.0).sum()
            w10 = (a10 <= -3.0).sum() if is_top else (a10 >= 3.0).sum()
            w20 = (a20 <= -3.0).sum() if is_top else (a20 >= 3.0).sum()
            bt_rows.append({
                "Strategy": label,
                "Tier": tier,
                "Era": era,
                "Signals": len(a5),
                "5d Best Win (≥2%)": f"{w5/len(a5)*100:.0f}% ({a5.mean():+.1f}%)",
                "10d Best Win (≥3%)": f"{w10/len(a10)*100:.0f}% ({a10.mean():+.1f}%)",
                "20d Close Win (≥3%)": f"{w20/len(a20)*100:.0f}% ({a20.mean():+.1f}%)" if len(a20) else "N/A",
            })

    if bt_rows:
        st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("No signals fired in the selected crisis window.")

    st.markdown("---")
    st.markdown("##### Audit Any Single Strategy Across a Selected Crisis")
    ac1, ac2 = st.columns(2)
    with ac1:
        audit_crisis = st.selectbox("Crisis to Audit", lab_crises if lab_crises else ["2007–2009 GFC"])
    with ac2:
        audit_strats = st.multiselect(
            "Overlay Specific Strategies",
            list(lab_meta.keys()),
            default=["V2_Bear_Top", "V2_Oversold_Warn", "V2_Durable_Bot", "Leg_Top_2"],
            format_func=lambda x: lab_meta[x][0]
        )

    sub_a = hist_df.loc[pd.Timestamp(analog_peaks[audit_crisis][0]):].head(lab_days)
    fig_lab = go.Figure()
    fig_lab.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SPX"], name=audit_crisis, line=dict(color="white", width=1.8)))
    style_map = {
        "V2_Bear_Top":      ("#ef4444", "triangle-down", 13),
        "V2_Oversold_Warn": ("#facc15", "circle",        10),
        "V2_Durable_Bot":   ("#22c55e", "diamond",       13),
        "Leg_Top_1":        ("#fb7185", "triangle-down", 8),
        "Leg_Top_2":        ("#f97316", "triangle-down", 9),
        "Leg_Bot_A":        ("#a3e635", "triangle-up",   9),
        "Leg_Bot_C":        ("#e879f9", "star",          9),
    }
    for sk in audit_strats:
        hits = sub_a[sub_a[sk]]
        if len(hits) > 0:
            col_s, sym_s, sz_s = style_map[sk]
            fig_lab.add_trace(go.Scatter(
                x=hits.index, y=hits["SPX"], mode="markers", name=lab_meta[sk][0],
                marker=dict(color=col_s, symbol=sym_s, size=sz_s, line=dict(color="black", width=1))
            ))
    fig_lab.update_layout(
        height=440, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig_lab, use_container_width=True, theme=None)

# ==============================================================================
# TAB 3: SAME-DAY PEAK VIX (>48) PROTOCOL
# ==============================================================================
with t3:
    st.subheader("Same-Day Peak VIX (>48) Protocol")
    basis = last["VIX"] - vx1_price
    archetype = (
        "Type A: Illiquidity Air Pocket (Post-Open Crush Likely)" if basis >= 15 else
        "Type B: Systemic Capitulation (Require Divergence + Credit Stabilization)" if last["VIX"] >= 48 else
        "Normal / Sub-48 Regime"
    )
    st.metric("Detected Archetype", archetype, f"Spot - VX1 Basis: {basis:+.2f} pts")
    p1, p2, p3 = st.columns(3)
    p1.metric("VIX9D / VIX", f"{last['VIX9D_Ratio']:.3f}", "Extreme > 1.20")
    p2.metric("VVIX (Vol of Vol)", f"{last['VVIX']:.1f}", "Panic > 140")
    p3.metric("Credit Veto (HYG)", f"${last['HYG']:.2f}", "VETO ACTIVE" if credit_freezing else "Orderly")

# ==============================================================================
# TAB 4: GOLD SECULAR BOTTOM
# ==============================================================================
with t4:
    st.subheader(f"Gold Secular Bottom Checklist ({gold_score} / 5 Pillars Active)")
    st.progress(gold_score / 5)
    pillars = pd.DataFrame([
        {"Pillar": "1. Real Yield Rollover (10Y TIPS < 50-DMA)", "Active": "✅" if gold_p1 else "⬜", "Reading": f"{last['DFII10']:.2f}% vs {last['TIPS_SMA50']:.2f}%"},
        {"Pillar": "2. Cross-Asset Divergence (Gold Holding vs SPX < 50D)", "Active": "✅" if gold_p2 else "⬜", "Reading": f"Gold ${last['GOLD']:,.0f}"},
        {"Pillar": "3. DXY / Gold Decoupling (Both Up Today)", "Active": "✅" if gold_p3 else "⬜", "Reading": f"DXY {last['DXY']:.2f}"},
        {"Pillar": "4. Internal Breadth (GDX/GLD Up & GSR Compressing)", "Active": "✅" if gold_p4 else "⬜", "Reading": f"GSR {last['GSR']:.1f}"},
        {"Pillar": "5. Trend Confirmation (Gold > 200-DMA)", "Active": "✅" if gold_p5 else "⬜", "Reading": f"200D ${last['GOLD_SMA200']:,.0f}"},
    ])
    st.dataframe(pillars, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 5: LIVE MACRO & INTERNAL CHARTS
# ==============================================================================
with t5:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=(
            "S&P 500 & Moving Averages",
            "Offense vs. Defense (XLY/XLP) vs 20-DMA",
            "VIX / VIX3M Term Structure",
            "Macro Filters: FRED HY OAS & 10Y TIPS"
        )
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SPX"], name="SPX", line=dict(color="white")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="50-DMA", line=dict(color="orange")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA200"], name="200-DMA", line=dict(color="red")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["XLY_XLP"], name="XLY/XLP", line=dict(color="#38bdf8")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["XLY_XLP_20"], name="XLY/XLP 20D", line=dict(color="gray", dash="dot")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX/VIX3M", line=dict(color="cyan")), row=3, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["HY_OAS"], name="HY OAS (%)", line=dict(color="lime")), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["DFII10"], name="10Y TIPS (%)", line=dict(color="yellow")), row=4, col=1)
    fig.update_layout(height=900, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True, theme=None)
