import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Bottom Timing Engine", layout="wide")

# --- HELPER: SAFE SERIES EXTRACTION (timezone-naive) ---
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

# --- HELPER: FRED CSV LOADER (no API key needed) ---
def load_fred_csv(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True)
    s.columns = [series_id]
    s[series_id] = pd.to_numeric(s[series_id], errors="coerce")
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s

# --- HELPER: DEBOUNCE SIGNALS ---
def debounce(series, cooldown=7):
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) >= cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

# --- 1. LIVE DATA LOADER (15-min cache) ---
@st.cache_data(ttl=900)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD",
        "HYG", "RSP", "SPY", "SMH"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    spx_close = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_close.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "RSP": "RSP", "SPY": "SPY", "SMH": "SMH"
    }
    for k, v in col_map.items():
        if k in close_df.columns:
            df[v] = extract_series(close_df, k).reindex(df.index)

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

    # Core Technicals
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

    delta = df["SPX"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_SMA5"]    = df["VIX"].rolling(5).mean()
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]

    # Modern Ratios, Volume & FRED Credit MAs
    df["HY_SMA5"]     = df["HY_OAS"].rolling(5).mean()
    df["HY_SMA10"]    = df["HY_OAS"].rolling(10).mean()
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["RSP_SPY"]     = df["RSP"] / df["SPY"]
    df["RSP_SPY_5"]   = df["RSP_SPY"].rolling(5).mean()
    df["SMH_SPY"]     = df["SMH"] / df["SPY"]
    df["SMH_SPY_5"]   = df["SMH_SPY"].rolling(5).mean()
    df["SPY_VOL_5"]   = df["SPY_VOL"].rolling(5).mean()
    df["SPY_VOL_20"]  = df["SPY_VOL"].rolling(20).mean()

    # Gold & Macro
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()

    return df

# --- 2. HISTORICAL ENGINE: FRED HY OAS + ZERO-LAG TOPS + SPLIT BOTTOMS (24-hr cache) ---
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX9D", "^VVIX", "RSP", "SPY", "SMH"],
        start="1990-01-01", auto_adjust=False, progress=False
    )

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]   = spx_c
    h["SPX_H"] = extract_series(raw_spx, "High").reindex(h.index)
    h["SPX_L"] = extract_series(raw_spx, "Low").reindex(h.index)

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [
        ("^VIX", "VIX"), ("^VIX9D", "VIX9D"), ("^VVIX", "VVIX"),
        ("RSP", "RSP"), ("SPY", "SPY"), ("SMH", "SMH")
    ]:
        if tk in mod_close.columns:
            h[col] = extract_series(mod_close, tk).reindex(h.index)
        else:
            h[col] = np.nan

    if "Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns:
        h["SPY_VOL"] = extract_series(raw_mod["Volume"], "SPY").reindex(h.index)
    else:
        h["SPY_VOL"] = np.nan

    # Pull Historical FRED HY OAS (daily back to Dec 1996 — covers 2000, 2008, 2022, 2026)
    try:
        hy_hist = load_fred_csv("BAMLH0A0HYM2")["BAMLH0A0HYM2"]
        h["HY_OAS"] = hy_hist.reindex(h.index).ffill(limit=5)
    except Exception:
        h["HY_OAS"] = np.nan

    # Base Technicals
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

    delta = h["SPX"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    h["RSI14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    h["VIX_SMA5"]    = h["VIX"].rolling(5).mean()
    h["VIX_SMA20"]   = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]   = h["VIX"].rolling(20).std()
    h["VIX_BB_UP"]   = h["VIX_SMA20"] + 2 * h["VIX_STD20"]
    h["VIX_BB_DN"]   = h["VIX_SMA20"] - 2 * h["VIX_STD20"]
    h["VIX9D_Ratio"] = h["VIX9D"] / h["VIX"]

    # Modern Credit, Breadth & Volume Features
    h["HY_SMA5"]    = h["HY_OAS"].rolling(5).mean()
    h["HY_SMA10"]   = h["HY_OAS"].rolling(10).mean()
    h["HY_SMA20"]   = h["HY_OAS"].rolling(20).mean()
    h["RSP_SPY"]    = h["RSP"] / h["SPY"]
    h["RSP_SPY_5"]  = h["RSP_SPY"].rolling(5).mean()
    h["SMH_SPY"]    = h["SMH"] / h["SPY"]
    h["SMH_SPY_5"]  = h["SMH_SPY"].rolling(5).mean()
    h["SPY_VOL_5"]  = h["SPY_VOL"].rolling(5).mean()
    h["SPY_VOL_20"] = h["SPY_VOL"].rolling(20).mean()

    # --- STRUCTURAL REGIME, RESISTANCE & REJECTION GATES ---
    bear_regime  = (h["SPX"] < h["SMA200"]) | (h["SMA50"] < h["SMA200"])
    ma_declining = (h["SMA200"] < h["SMA200"].shift(20)) | (h["SMA50"] < h["SMA50"].shift(10))

    # Resistance: Declining 50/200-DMA tag OR Overbought Mid-Channel Stretch (20-DMA + 1.0x ATR)
    near_50_atr   = (h["SPX"] - h["SMA50"]).abs() <= (1.5 * h["ATR14"])
    near_200_atr  = (h["SPX"] - h["SMA200"]).abs() <= (1.5 * h["ATR14"])
    overbought_ch = (h["SPX_H"] >= (h["SMA20"] + 1.0 * h["ATR14"])) & (h["SPX"] < h["SMA200"])
    resist_hit_5d = (near_50_atr | near_200_atr | overbought_ch).rolling(5).max() > 0

    # Rally Exhaustion Gate: >= +3.5% bounce off 15d low AND closed > 10-DMA in last 5 sessions
    must_be_rally   = (h["SPX_H"].rolling(5).max() / h["SPX_L"].rolling(15).min() - 1) >= 0.035
    above_10d_5d    = (h["SPX"] > h["SMA10"]).rolling(5).max() > 0
    rally_exhausted = must_be_rally & above_10d_5d

    # Breakdown Confirmation: 3-Day Low Break + VIX Expanding (> 5-DMA when VIX exists)
    broke_3d_low  = h["SPX"] < h["SPX_L"].rolling(3).min().shift(1)
    vix_expanding = h["VIX"].isna() | (h["VIX"] > h["VIX_SMA5"])

    # Deep Washout & Candle Rejection Bar (Top 35% of daily range + green close)
    dd_peak      = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12
    deep_washout = dd_peak | (h["VIX"] > 30)

    prior_10d_low    = h["SPX_L"].rolling(10).min().shift(1)
    undercut_reclaim = (h["SPX_L"] < prior_10d_low) & (h["SPX"] > prior_10d_low)
    stretched_22atr  = (h["SMA20"] - h["SPX_L"]) >= (2.2 * h["ATR14"])
    broke_2d_high    = h["SPX"] > h["SPX_H"].rolling(2).max().shift(1)

    day_rng   = h["SPX_H"] - h["SPX_L"]
    close_pos = pd.Series(np.where(day_rng > 0, (h["SPX"] - h["SPX_L"]) / day_rng, 0.5), index=h.index)
    # Handles both modern OHLC bars and flat 1929-1960s Yahoo bars gracefully
    rejection_bar = (
        ((day_rng > 0) & (close_pos >= 0.65) & (h["SPX"] > h["SPX"].shift(1))) |
        ((day_rng == 0) & broke_2d_high)
    )

    # --- LEGACY SIGNALS (Kept for side-by-side comparison) ---
    rsi_ceil_5d = h["RSI14"].between(52, 68).rolling(5).max() > 0
    h["Top_Combo_1"] = debounce(bear_regime & ma_declining & resist_hit_5d & rally_exhausted & rsi_ceil_5d & broke_3d_low & vix_expanding, 10)

    vix_comp = ((h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.85)).rolling(5).max() > 0
    h["Top_Combo_2"] = debounce(bear_regime & ma_declining & resist_hit_5d & rally_exhausted & vix_comp & broke_3d_low & vix_expanding, 10)

    vix_cool = ((h["VIX"] > h["VIX_BB_UP"]).rolling(6).max() > 0) & (h["VIX"] <= h["VIX_BB_UP"])
    h["Bot_Combo_A"] = debounce(deep_washout & stretched_22atr.rolling(3).max().gt(0) & undercut_reclaim & rejection_bar, 10)

    spx_60_low = (h["SPX"] <= h["SPX"].rolling(60).min().shift(1)).rolling(5).max() > 0
    vix_low_hi = (h["VIX"] < h["VIX"].rolling(60).max() * 0.90) & (h["VIX"] > 22)
    rsi_hi_low = h["RSI14"] > h["RSI14"].rolling(60).min() + 3.0
    h["Bot_Combo_C"] = debounce(deep_washout & spx_60_low & vix_low_hi & rsi_hi_low & rejection_bar, 15)

    # --- MODERN 10-POINT ZERO-LAG CONFLUENCE ENGINE ---
    spx_near_10h = h["SPX"] >= (h["SPX"].rolling(10).max() * 0.995)

    # 1. FRED Credit Spread (2.5 pts) — Zero duration distortion
    cred_top = (h["HY_OAS"] > h["HY_SMA5"]) & (h["HY_OAS"] > h["HY_OAS"].rolling(10).min() + 0.05)
    cred_bot = (h["HY_OAS"] < h["HY_SMA5"]) | ((h["HY_OAS"] < h["HY_OAS"].shift(1)) & (h["HY_OAS"] < h["HY_OAS"].rolling(10).max() - 0.05))

    # 2. Auto Breadth Rollover / Negative Divergence (2.0 pts)
    br_top = (h["RSP_SPY"] < h["RSP_SPY_5"]) | (spx_near_10h & (h["RSP_SPY"] < h["RSP_SPY"].rolling(10).max() * 0.995))
    br_bot = h["RSP_SPY"] > h["RSP_SPY_5"]

    # 3. Short-Term Vol Surface (2.0 pts)
    vol_top = ((h["VIX9D_Ratio"] < 0.88) | (h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.88)).rolling(5).max() > 0
    vol_bot = (
        (((h["VIX9D_Ratio"] > 1.08).rolling(6).max() > 0) & (h["VIX9D_Ratio"] < 1.02)) |
        vix_cool |
        ((h["VIX"] < h["VIX_SMA5"]) & (h["VIX"].rolling(6).max() > 28))
    )

    # 4. SPY Volume Drift / Climax (1.5 pts)
    spy_drift_top  = h["SPY_VOL_5"] < h["SPY_VOL_20"]
    spy_climax_bot = ((h["SPX"].diff() < 0) & (h["SPY_VOL"] >= 1.6 * h["SPY_VOL_20"])).rolling(6).max() > 0

    # 5. Bubble-Leader Canary Rollover / Divergence (2.0 pts)
    smh_top = (h["SMH_SPY"] < h["SMH_SPY_5"]) | (spx_near_10h & (h["SMH_SPY"] < h["SMH_SPY"].rolling(10).max() * 0.995))
    smh_bot = h["SMH_SPY"] > h["SMH_SPY_5"]

    def calc_10pt(pairs):
        num = pd.Series(0.0, index=h.index)
        den = pd.Series(0.0, index=h.index)
        for cond, avail, wt in pairs:
            num += cond.fillna(False).astype(float) * wt
            den += avail.astype(float) * wt
        return np.where(den >= 4.0, (num / den) * 10.0, np.nan)

    h["Mod_Top_Score"] = calc_10pt([
        (cred_top, h["HY_OAS"].notna(), 2.5),
        (br_top, h["RSP_SPY"].notna(), 2.0),
        (vol_top, h["VIX"].notna(), 2.0),
        (spy_drift_top, h["SPY_VOL_20"].notna(), 1.5),
        (smh_top, h["SMH_SPY"].notna(), 2.0),
    ])
    h["Mod_Bot_Score"] = calc_10pt([
        (cred_bot, h["HY_OAS"].notna(), 2.5),
        (br_bot, h["RSP_SPY"].notna(), 2.0),
        (vol_bot, h["VIX"].notna(), 2.0),
        (spy_climax_bot, h["SPY_VOL_20"].notna(), 1.5),
        (smh_bot, h["SMH_SPY"].notna(), 2.0),
    ])

    # A) Modern Zero-Lag Top (>= 7.0/10 + Exhaustion + Resistance + 3d Low Break + VIX > 5D)
    h["Mod_Top_10pt"] = debounce(
        bear_regime & resist_hit_5d & rally_exhausted & (h["Mod_Top_Score"] >= 7.0) & broke_3d_low & vix_expanding,
        10
    )

    # B) Modern Tactical Bounce (5–10d): 2-Stage Armed 5d Window + True Rejection Bar
    stage1_panic = deep_washout & (stretched_22atr | (h["RSI14"] < 32))
    armed_5d     = stage1_panic.rolling(5).max() > 0
    h["Mod_Bot_Tactical"] = debounce(
        armed_5d & rejection_bar & (undercut_reclaim | (h["Mod_Bot_Score"].fillna(0) >= 5.5)),
        10
    )

    # C) Modern Structural Bottom (20d+): Washout Context + FRED HY OAS Peaked (< 10-DMA) + Structure Turn
    was_washed_20d  = deep_washout.rolling(20).max() > 0
    credit_peaked   = (
        h["HY_OAS"].isna() | (
            ((h["HY_OAS"] > h["HY_SMA20"]).rolling(20).max() > 0) &
            (h["HY_OAS"] < h["HY_SMA10"]) &
            (h["HY_OAS"] < h["HY_OAS"].rolling(20).max() - 0.15)
        )
    )
    reclaim_20d     = (h["SPX"] > h["SMA20"]) & (h["SPX"].shift(1) <= h["SMA20"].shift(1))
    higher_low_turn = (
        (h["SPX_L"].rolling(5).min() > h["SPX_L"].rolling(20).min()) &
        (h["SPX"] > h["SMA10"]) & (h["SPX"].shift(1) <= h["SMA10"].shift(1))
    )
    h["Mod_Bot_Struct"] = debounce(
        was_washed_20d & credit_peaked & (reclaim_20d | higher_low_turn) & (h["Mod_Bot_Score"].fillna(6.0) >= 6.0),
        20
    )

    # Forward Performance Metrics
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1) * 100.0
    return h

df = load_live_data()
hist_df = load_historical_signals()

# --- 3. SIDEBAR: CONTROLS, OVERRIDES & WHAT-IF SIMULATOR ---
st.sidebar.title("Live Controls & Overrides")
if st.sidebar.button("Force Refresh Live Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### Legacy Breadth & Futures Inputs")
st.sidebar.caption("Only needed for Legacy Combos & Peak VIX. Modern Engines are 100% automated.")
spx_above_50 = st.sidebar.slider("% SPX > 50-DMA (INDEX:S5FI)", 0.0, 100.0, 35.0, 0.5)
nylo_improving = st.sidebar.checkbox("NYSE 52W Lows Making Lower High (NYLO)", value=False)
vx1_price = st.sidebar.number_input("Front-Month VIX Future (VX1)", value=float(round(df["VIX"].iloc[-1], 2)), step=0.25)
credit_freezing = st.sidebar.checkbox("Funding / Repo Freeze Active (Veto Buys)", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("### What-If Scenario Simulator")
sim_on = st.sidebar.checkbox("Enable What-If Simulator", value=False)
sim_spx_pct = st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_on)
sim_vix_val = st.sidebar.slider("Simulated Spot VIX", 10.0, 80.0, float(round(df["VIX"].iloc[-1], 1)), 0.5, disabled=not sim_on)

last = df.iloc[-1].copy()
prev = df.iloc[-2].copy()
if sim_on:
    last["SPX"] = last["SPX"] * (1 + sim_spx_pct / 100.0)
    last["SPX_H"] = max(last["SPX_H"], last["SPX"])
    last["SPX_L"] = min(last["SPX_L"], last["SPX"])
    last["VIX"] = sim_vix_val
    last["VIX_Ratio"] = last["VIX"] / last["VIX3M"]
    last["RSI14"] = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5, 95)

# --- 4. LIVE SIGNAL COMPUTATIONS (ALIGNED WITH UPGRADED ENGINE) ---
credit_stress = last["HY_OAS"] > last["HY_SMA20"]
rate_stress   = (last["DFII10"] > last["TIPS_SMA20"]) or (last["DXY"] > last["DXY_SMA20"])
macro_headwind = credit_stress or rate_stress
active_regime = (
    "Dual Credit + Rate Stress" if (credit_stress and rate_stress) else
    "Corporate Credit Stress (HY OAS > 20D)" if credit_stress else
    "Rate / Dollar Shock (TIPS or DXY > 20D)" if rate_stress else
    "Orderly / Macro Tailwind"
)

prior_3d_low  = df["SPX_L"].iloc[-4:-1].min()
prior_10d_low = df["SPX_L"].iloc[-11:-1].min()
recent_5      = df.tail(5)

broke_3d_low_live     = last["SPX"] < prior_3d_low
vix_expanding_live    = last["VIX"] > last["VIX_SMA5"]
undercut_reclaim_live = (last["SPX_L"] < prior_10d_low) and (last["SPX"] > prior_10d_low)
dd_from_peak_live     = (last["SPX"] / df["SPX"].tail(252).max() - 1) * 100.0
deep_washout_live     = (dd_from_peak_live <= -12.0) or (last["VIX"] > 30.0)

day_rng_live   = last["SPX_H"] - last["SPX_L"]
close_pos_live = (last["SPX"] - last["SPX_L"]) / day_rng_live if day_rng_live > 0 else 0.5
rejection_live = (close_pos_live >= 0.65) and (last["SPX"] > prev["SPX"])

# Stage-1 Armed Window (last 5 days)
s1_series = (
    ((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12) | (df["VIX"] > 30)
) & (((df["SMA20"] - df["SPX_L"]) >= 2.2 * df["ATR14"]) | (df["RSI14"] < 32))
armed_5d_live = bool(s1_series.tail(5).any()) or (deep_washout_live and (((last["SMA20"] - last["SPX_L"]) >= 2.2 * last["ATR14"]) or last["RSI14"] < 32))

# Resistance & Rally Exhaustion Gates
tagged_50   = ((recent_5["SPX"] - recent_5["SMA50"]).abs() <= (1.5 * recent_5["ATR14"])).any()
tagged_200  = ((recent_5["SPX"] - recent_5["SMA200"]).abs() <= (1.5 * recent_5["ATR14"])).any()
overbt_ch   = ((recent_5["SPX_H"] >= (recent_5["SMA20"] + 1.0 * recent_5["ATR14"])) & (recent_5["SPX"] < recent_5["SMA200"])).any()
resist_live = bool(tagged_50 or tagged_200 or overbt_ch)

must_be_rally_live   = (df["SPX_H"].tail(5).max() / df["SPX_L"].tail(15).min() - 1) >= 0.035
above_10d_5d_live    = bool((recent_5["SPX"] > recent_5["SMA10"]).any())
rally_exhaust_live   = must_be_rally_live and above_10d_5d_live

# Modern Zero-Lag Top Score (0–10)
spx_near_10h_live = last["SPX"] >= (df["SPX"].tail(10).max() * 0.995)
m_top_1 = (last["HY_OAS"] > last["HY_SMA5"]) and (last["HY_OAS"] > df["HY_OAS"].tail(10).min() + 0.05)
m_top_2 = (last["RSP_SPY"] < last["RSP_SPY_5"]) or (spx_near_10h_live and last["RSP_SPY"] < df["RSP_SPY"].tail(10).max() * 0.995)
m_top_3 = bool(((recent_5["VIX9D_Ratio"] < 0.88) | (recent_5["VIX"] <= recent_5["VIX_BB_DN"]) | (recent_5["VIX"] < recent_5["VIX_SMA20"] * 0.88)).any())
m_top_4 = last["SPY_VOL_5"] < last["SPY_VOL_20"]
m_top_5 = (last["SMH_SPY"] < last["SMH_SPY_5"]) or (spx_near_10h_live and last["SMH_SPY"] < df["SMH_SPY"].tail(10).max() * 0.995)
mod_top_pts  = m_top_1 * 2.5 + m_top_2 * 2.0 + m_top_3 * 2.0 + m_top_4 * 1.5 + m_top_5 * 2.0
mod_top_trig = (mod_top_pts >= 7.0) and resist_live and rally_exhaust_live and broke_3d_low_live and vix_expanding_live

# Modern Bottom Score (0–10)
vix_inv_10d   = (df["VIX_Ratio"].tail(10).max() >= 1.0) or (last["VIX_Ratio"] >= 1.0)
vix_cool_live = (vix_inv_10d and last["VIX_Ratio"] < 1.0) or (prev["VIX"] > prev["VIX_BB_UP"] and last["VIX"] <= last["VIX_BB_UP"])

m_bot_1 = (last["HY_OAS"] < last["HY_SMA5"]) or ((last["HY_OAS"] < prev["HY_OAS"]) and (last["HY_OAS"] < df["HY_OAS"].tail(10).max() - 0.05))
m_bot_2 = last["RSP_SPY"] > last["RSP_SPY_5"]
m_bot_3 = bool(((df["VIX9D_Ratio"].tail(6) > 1.08).any() and (last["VIX9D_Ratio"] < 1.02)) or vix_cool_live or ((last["VIX"] < last["VIX_SMA5"]) and (df["VIX"].tail(6).max() > 28)))
m_bot_4 = bool(((df["SPX"].diff().tail(6) < 0) & (df["SPY_VOL"].tail(6) >= 1.6 * df["SPY_VOL_20"].tail(6))).any())
m_bot_5 = last["SMH_SPY"] > last["SMH_SPY_5"]
mod_bot_pts = m_bot_1 * 2.5 + m_bot_2 * 2.0 + m_bot_3 * 2.0 + m_bot_4 * 1.5 + m_bot_5 * 2.0

# Split Modern Bottom Triggers
mod_tact_trig = armed_5d_live and rejection_live and (undercut_reclaim_live or (mod_bot_pts >= 5.5)) and (not credit_freezing)

was_washed_20d_live = bool((((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12) | (df["VIX"] > 30)).tail(20).any())
credit_peaked_live  = bool((df["HY_OAS"].tail(20) > df["HY_SMA20"].tail(20)).any()) and (last["HY_OAS"] < last["HY_SMA10"]) and (last["HY_OAS"] < df["HY_OAS"].tail(20).max() - 0.15)
reclaim_20d_live    = (last["SPX"] > last["SMA20"]) and (prev["SPX"] <= prev["SMA20"])
higher_low_live     = (df["SPX_L"].tail(5).min() > df["SPX_L"].tail(20).min()) and (last["SPX"] > last["SMA10"]) and (prev["SPX"] <= prev["SMA10"])
mod_struct_trig     = was_washed_20d_live and credit_peaked_live and (reclaim_20d_live or higher_low_live) and (mod_bot_pts >= 6.0) and (not credit_freezing)

# Legacy Combos
t1_c1 = (last["SMA200"] < df["SMA200"].iloc[-20]) or (last["SMA50"] < df["SMA50"].iloc[-10])
t1_c3 = bool(recent_5["RSI14"].between(52, 68).any()) or (52.0 <= last["RSI14"] <= 68.0)
top_1_score = int(round(sum([t1_c1, resist_live and rally_exhaust_live, t1_c3, broke_3d_low_live and vix_expanding_live]) / 4 * 100))
top_1 = all([t1_c1, resist_live, rally_exhaust_live, t1_c3, broke_3d_low_live, vix_expanding_live])
top_3 = top_1 and macro_headwind

b_a_score = int(round(sum([deep_washout_live, armed_5d_live, undercut_reclaim_live, rejection_live and not credit_freezing]) / 4 * 100))
combo_a   = deep_washout_live and armed_5d_live and undercut_reclaim_live and rejection_live and (not credit_freezing)

low_60    = df["SPX"].tail(61).iloc[:-1].min()
b_c1      = deep_washout_live and ((df["SPX"].tail(5).min() <= low_60) or (last["SPX"] <= low_60))
b_c2      = last["VIX"] < (df["VIX"].tail(60).max() * 0.90)
b_c3      = nylo_improving or (last["RSI14"] > df["RSI14"].tail(60).min() + 3.0)
b_c_score = int(round(sum([b_c1, b_c2, b_c3, rejection_live]) / 4 * 100))
combo_c   = all([b_c1, b_c2, b_c3, rejection_live])

# Gold Secular Bottom Pillars
gold_p1 = (last["DFII10"] > 2.50) and (last["DFII10"] < last["TIPS_SMA50"])
gold_p2 = (last["GOLD"] > df["GOLD"].tail(20).min() * 1.02) and (last["SPX"] < last["SMA50"])
gold_p3 = (last["GOLD"] > prev["GOLD"]) and (last["DXY"] > prev["DXY"])
gold_p4 = (last["GDX_GLD"] > df["GDX_GLD"].tail(20).min() * 1.02) and (last["GSR"] < df["GSR"].tail(20).max())
gold_p5 = last["GOLD"] > last["GOLD_SMA200"]
gold_score = sum([gold_p1, gold_p2, gold_p3, gold_p4, gold_p5])

# --- 5. HEADER METRICS ---
st.title("Macro Cycle, Peak VIX & Gold Bottom Timing Engine")
sim_badge = "  |  ⚠️ **WHAT-IF SIMULATOR ACTIVE**" if sim_on else ""
st.caption(f"Last Market Date: {df.index[-1].strftime('%Y-%m-%d')} | Regime: **{active_regime}**{sim_badge}")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
c2.metric("VIX / VIX3M", f"{last['VIX_Ratio']:.3f}", f"VIX {last['VIX']:.2f}")
c3.metric("10Y TIPS Real", f"{last['DFII10']:.2f}%", f"50D {last['TIPS_SMA50']:.2f}%")
c4.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", f"10D {last['HY_SMA10']:.2f}%")
c5.metric("DXY", f"{last['DXY']:.2f}", f"{(last['DXY']/prev['DXY']-1)*100:+.2f}%")
c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

# --- 6. TABS ---
t1, t2, t3, t4 = st.tabs([
    "Equity Top & Bottom Engine",
    "Same-Day Peak VIX (>48)",
    "Gold Secular Bottom",
    "Live Regime Charts"
])

# ================= TAB 1: ZERO-LAG TOPS + SPLIT BOTTOMS + ANALOGS =================
with t1:
    if mod_struct_trig or combo_c:
        st.success(f"🟢 **STANCE: STRUCTURAL BOTTOM TRIGGERED (20d+ Regime Turn)** — HY OAS Peaked. 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
    elif mod_tact_trig or combo_a:
        st.success(f"🟢 **STANCE: TACTICAL BOUNCE TRIGGERED (5–10d Swing)** — Armed Window + Rejection Bar. 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
    elif mod_top_trig or top_3:
        st.error(f"🔴 **STANCE: HIGH-CONVICTION BEAR RALLY TOP** ({'Modern Zero-Lag Top' if mod_top_trig else 'Legacy Top Combo 3'}) — 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
    elif top_1:
        st.warning(f"🟠 **STANCE: BEAR RALLY TOP (Legacy Combo 1)** — 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
    else:
        st.info(
            f"⚪ **STANCE: NEUTRAL / CHOP (No Active Trigger)** — "
            f"Modern Top: **{mod_top_pts:.1f}/10** | Modern Bottom: **{mod_bot_pts:.1f}/10** | "
            f"Tactical Armed: **{'ARMED (5d)' if armed_5d_live else 'LOCKED'}** | "
            f"HY OAS Peak: **{'CONFIRMED' if credit_peaked_live else 'Waiting'}**"
        )

    def chk(flag, text):
        return f"- {'✅' if flag else '⬜'} {text}"

    st.subheader("Modern Zero-Lag & Split-Horizon Engine (100% Automated)")
    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(f"**★ Modern Zero-Lag Top:** `{mod_top_pts:.1f} / 10`")
        st.progress(min(mod_top_pts / 10.0, 1.0))
        st.markdown("\n".join([
            chk(rally_exhaust_live and resist_live, "**GATE:** ≥3.5% Rally + >10D + MA/Channel Resist"),
            chk(broke_3d_low_live and vix_expanding_live, f"**TRIGGER:** < 3d Low ({prior_3d_low:,.1f}) & VIX > 5D"),
            chk(m_top_1, f"FRED HY OAS Widening > 5D (2.5pt): **{last['HY_OAS']:.2f}%**"),
            chk(m_top_2, f"Breadth `RSP/SPY` < 5D / Div (2.0pt): **{last['RSP_SPY']:.3f}**"),
            chk(m_top_3, f"Vol Complacency (`VIX9D/VIX` <0.88) (2.0pt)"),
            chk(m_top_4, f"Low-Vol Drift (`SPY` 5D < 20D) (1.5pt)"),
            chk(m_top_5, f"AI Leader `SMH/SPY` < 5D / Div (2.0pt)"),
        ]))

    with m2:
        st.markdown(f"**★ Tactical Bounce (5–10d Swing):** `{mod_bot_pts:.1f} / 10`")
        st.progress(min(mod_bot_pts / 10.0, 1.0))
        st.markdown("\n".join([
            chk(armed_5d_live, f"**STAGE 1 (5d Window):** Washout + ≥2.2 ATR Stretch ({dd_from_peak_live:.1f}% DD)"),
            chk(rejection_live, f"**STAGE 2 (Candle):** Top-35% Range ({close_pos_live*100:.0f}%) + Green Close"),
            chk(undercut_reclaim_live or mod_bot_pts >= 5.5, f"**CONFIRM:** Undercut/Reclaim ({prior_10d_low:,.1f}) or Score ≥ 5.5"),
            chk(m_bot_1, f"FRED HY OAS Tightening < 5D (2.5pt): **{last['HY_OAS']:.2f}%**"),
            chk(m_bot_3, f"Vol Surface Rolling Over (2.0pt): **{last['VIX9D_Ratio']:.3f}**"),
            chk(m_bot_4, f"`SPY` Volume Climax ≥1.6x 20D (1.5pt)"),
        ]))

    with m3:
        st.markdown(f"**◆ Structural Bottom (20d+ Turn):** `{mod_bot_pts:.1f} / 10`")
        st.progress(min(mod_bot_pts / 10.0, 1.0))
        st.markdown("\n".join([
            chk(was_washed_20d_live, "**CONTEXT:** Deep Washout in Last 20 Sessions"),
            chk(credit_peaked_live, f"**CREDIT PEAK:** FRED HY OAS < 10D ({last['HY_SMA10']:.2f}%) & -15bps off High"),
            chk(reclaim_20d_live or higher_low_live, f"**STRUCTURE:** Reclaim 20-DMA ({last['SMA20']:,.1f}) or Higher Low > 10D"),
            chk(mod_bot_pts >= 6.0, f"**CONFLUENCE:** Modern Bottom Score ≥ 6.0 (**{mod_bot_pts:.1f}**)") ,
            chk(m_bot_2, f"Breadth `RSP/SPY` > 5D (2.0pt): **{last['RSP_SPY']:.3f}**"),
            chk(m_bot_5, f"AI Leader `SMH/SPY` > 5D (2.0pt): **{last['SMH_SPY']:.3f}**"),
        ]))

    with st.expander("Legacy Combos (For Side-by-Side Comparison)", expanded=False):
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(f"**Legacy Bottom A (Spring + Rejection):** `{b_a_score}% Ready`")
            st.progress(b_a_score / 100)
            st.markdown(f"**Legacy Bottom C (Dual Div + Rejection):** `{b_c_score}% Ready`")
            st.progress(b_c_score / 100)
        with col_r:
            st.markdown(f"**Legacy Top Combo 1 (Inst. Ceiling):** `{top_1_score}% Ready`")
            st.progress(top_1_score / 100)
            st.caption("All legacy rules now include the VIX > 5D breakdown gate and Rejection Bar filter.")

    st.markdown("---")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("14-Day ATR (Volatility)", f"{last['ATR14']:.1f} pts", f"{last['ATR14']/last['SPX']*100:.2f}% daily")
    r2.metric("Long Stop (SPX - 2x ATR)", f"{last['SPX'] - 2*last['ATR14']:,.1f}")
    r3.metric("Short Stop (SPX + 2x ATR)", f"{last['SPX'] + 2*last['ATR14']:,.1f}")
    r4.metric("Distance to 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.2f}%", f"200D: {last['SMA200']:,.1f}")

    # --- LIVE INTERACTIVE HISTORICAL ANALOG OVERLAY ---
    st.markdown("---")
    st.subheader("Live Bear-Market Analog Overlay: Upgraded Signal Audit")

    recent_peak_date = df["SPX"].tail(180).idxmax().date()
    a_col1, a_col2, a_col3 = st.columns([1.1, 1.1, 2.8])
    with a_col1:
        anchor_date = st.date_input("Current Cycle Peak Date", value=recent_peak_date)
    with a_col2:
        horizon_days = st.slider("Trading Days From Peak", 60, 450, 260, 20)
    with a_col3:
        selected_analogs = st.multiselect(
            "Compare Against Historical Crises",
            ["1929–1932 Crash", "2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"],
            default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"]
        )

    signal_meta = {
        "Mod_Top_10pt":     ("★ Modern Zero-Lag Top",            "#facc15", "star",          13),
        "Mod_Bot_Tactical": ("★ Modern Tactical Bounce (5–10d)", "#22d3ee", "star",          13),
        "Mod_Bot_Struct":   ("◆ Modern Structural Bottom (20d+)", "#4ade80", "diamond",       12),
        "Top_Combo_1":      ("Legacy Top Combo 1 (Ceiling)",     "#ef4444", "triangle-down", 9),
        "Top_Combo_2":      ("Legacy Top Combo 2 (Crash-Bnc)",   "#f97316", "triangle-down", 9),
        "Bot_Combo_A":      ("Legacy Bottom A (Spring/Rej)",     "#a3e635", "triangle-up",   9),
        "Bot_Combo_C":      ("Legacy Bottom C (Dual Div)",       "#e879f9", "circle",        9),
    }
    selected_signals = st.multiselect(
        "Plot & Compare Strategy Signals on Curves",
        list(signal_meta.keys()),
        default=["Mod_Top_10pt", "Mod_Bot_Tactical", "Mod_Bot_Struct"],
        format_func=lambda k: signal_meta[k][0]
    )

    analog_peaks = {
        "1929–1932 Crash":   ("1929-09-03", "#ef4444"),
        "2000–2002 Dot-Com": ("2000-09-01", "#3b82f6"),
        "2007–2009 GFC":     ("2007-10-09", "#f59e0b"),
        "2022 Rate Shock":   ("2022-01-03", "#a855f7"),
    }

    curr_slice = hist_df.loc[pd.Timestamp(anchor_date):].head(horizon_days).copy()
    if len(curr_slice) > 0:
        curr_slice["Rebased"] = (curr_slice["SPX"] / curr_slice["SPX"].iloc[0]) * 100.0
        curr_slice["Day"] = np.arange(len(curr_slice))

    fig_analog = go.Figure()
    match_rows = []
    sig_buckets = {k: {"x": [], "y": [], "text": []} for k in selected_signals}

    def collect_dots(slice_df, label):
        for k in selected_signals:
            is_top = "Top" in k
            mfe_col = "MFE_10d_Short" if is_top else "MFE_10d_Long"
            hits = slice_df[slice_df[k]]
            if len(hits) > 0:
                sig_buckets[k]["x"].extend(hits["Day"].tolist())
                sig_buckets[k]["y"].extend(hits["Rebased"].tolist())
                for dt, row in hits.iterrows():
                    fwd_str = f"{row['Fwd_20d_Ret']:+.1f}%" if pd.notna(row["Fwd_20d_Ret"]) else "N/A"
                    mfe_str = f"{row[mfe_col]:+.1f}%" if pd.notna(row[mfe_col]) else "N/A"
                    hy_str  = f"{row['HY_OAS']:.2f}%" if pd.notna(row["HY_OAS"]) else "N/A"
                    sig_buckets[k]["text"].append(
                        f"<b>{signal_meta[k][0]}</b><br>{label} | Day {int(row['Day'])} ({dt.strftime('%Y-%m-%d')})<br>"
                        f"Drawdown: {row['Rebased']-100:+.1f}% | HY OAS: {hy_str}<br>"
                        f"10d Best Move: {mfe_str} | 20d Close: {fwd_str}"
                    )

    for name in selected_analogs:
        p_date, color = analog_peaks[name]
        h_slice = hist_df.loc[pd.Timestamp(p_date):].head(horizon_days).copy()
        if len(h_slice) > 5:
            h_slice["Rebased"] = (h_slice["SPX"] / h_slice["SPX"].iloc[0]) * 100.0
            h_slice["Day"] = np.arange(len(h_slice))

            fig_analog.add_trace(go.Scatter(
                x=h_slice["Day"], y=h_slice["Rebased"], mode="lines", name=name,
                line=dict(color=color, width=1.8), opacity=0.75,
                customdata=h_slice.index.strftime("%Y-%m-%d"),
                hovertemplate=f"<b>{name}</b><br>Day %{{x}} (%{{customdata}})<br>Rebased: %{{y:.1f}}<extra></extra>"
            ))
            collect_dots(h_slice, name)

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
        fig_analog.add_trace(go.Scatter(
            x=curr_slice["Day"], y=curr_slice["Rebased"], mode="lines", name="2026 Live SPX",
            line=dict(color="#10b981", width=3.2),
            customdata=curr_slice.index.strftime("%Y-%m-%d"),
            hovertemplate="<b>2026 Live SPX</b><br>Day %{x} (%{customdata})<br>Rebased: %{y:.1f}<extra></extra>"
        ))
        collect_dots(curr_slice, "2026 Live")

    for k in selected_signals:
        if sig_buckets[k]["x"]:
            label, col, sym, sz = signal_meta[k]
            fig_analog.add_trace(go.Scatter(
                x=sig_buckets[k]["x"], y=sig_buckets[k]["y"], mode="markers", name=label,
                marker=dict(color=col, symbol=sym, size=sz, line=dict(color="black", width=1)),
                hovertext=sig_buckets[k]["text"], hoverinfo="text"
            ))

    fig_analog.add_hline(y=100, line_dash="dot", line_color="gray")
    fig_analog.update_layout(
        height=500, template="plotly_dark",
        xaxis_title="Trading Days Since Cycle Peak (Day 0 = Peak)",
        yaxis_title="Rebased S&P 500 (Peak = 100)",
        margin=dict(l=20, r=20, t=25, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig_analog, use_container_width=True, theme=None)

    # --- HEAD-TO-HEAD BACKTEST SCORECARD ---
    bt_rows = []
    for k in selected_signals:
        is_top = "Top" in k
        mfe_col = "MFE_10d_Short" if is_top else "MFE_10d_Long"
        rets_20, mfe_10 = [], []
        for name in selected_analogs:
            p_date, _ = analog_peaks[name]
            sub = hist_df.loc[pd.Timestamp(p_date):].head(horizon_days)
            hits = sub[sub[k]]
            rets_20.extend(hits["Fwd_20d_Ret"].dropna().tolist())
            mfe_10.extend(hits[mfe_col].dropna().tolist())
        if mfe_10:
            a10 = np.array(mfe_10)
            a20 = np.array(rets_20) if rets_20 else np.array([np.nan])
            wins_10 = (a10 <= -3.0).sum() if is_top else (a10 >= 3.0).sum()
            wins_20 = (a20 <= -3.0).sum() if is_top else (a20 >= 3.0).sum()
            bt_rows.append({
                "Strategy": signal_meta[k][0],
                "Direction": "Short (Top)" if is_top else "Long (Bottom)",
                "Signals": len(a10),
                "10d MFE Win Rate (≥3%)": f"{wins_10 / len(a10) * 100:.0f}%",
                "Avg 10d Best Move": f"{a10.mean():+.1f}%",
                "20d Close Win Rate (≥3%)": f"{wins_20 / len(a20) * 100:.0f}%" if len(rets_20) else "N/A",
                "Avg 20d Close": f"{a20.mean():+.1f}%" if len(rets_20) else "N/A",
            })
    if bt_rows:
        st.markdown("#### Head-to-Head Backtest Scorecard (10-Day Best Move vs. 20-Day Close)")
        st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)

    if match_rows:
        st.markdown("#### Analog Path Comparison")
        st.dataframe(pd.DataFrame(match_rows), use_container_width=True, hide_index=True)

# ================= TAB 2: SAME-DAY PEAK VIX (>48) =================
with t2:
    st.subheader("Same-Day Peak VIX (>48) Protocol")
    basis = last["VIX"] - vx1_price
    archetype = (
        "Type A: Illiquidity Air Pocket" if basis >= 15 else
        "Type B: Systemic Capitulation" if last["VIX"] >= 48 else
        "Normal / Sub-48 Regime"
    )
    st.metric("Detected Archetype", archetype, f"Spot - VX1 Basis: {basis:+.2f} pts")
    p1, p2, p3 = st.columns(3)
    p1.metric("VIX9D / VIX", f"{last['VIX9D_Ratio']:.3f}", "Extreme > 1.20")
    p2.metric("VVIX (Vol of Vol)", f"{last['VVIX']:.1f}", "Panic > 140")
    p3.metric("Credit Veto (HYG)", f"${last['HYG']:.2f}", "VETO ACTIVE" if credit_freezing else "Orderly")

# ================= TAB 3: GOLD SECULAR BOTTOM =================
with t3:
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

# ================= TAB 4: LIVE REGIME CHARTS =================
with t4:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("S&P 500 & Moving Averages", "VIX / VIX3M Term Structure", "Macro Filters: HY OAS & 10Y TIPS")
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SPX"], name="SPX", line=dict(color="white")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="50-DMA", line=dict(color="orange")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA200"], name="200-DMA", line=dict(color="red")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX/VIX3M", line=dict(color="cyan")), row=2, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["HY_OAS"], name="HY OAS (%)", line=dict(color="lime")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["DFII10"], name="10Y TIPS (%)", line=dict(color="yellow")), row=3, col=1)
    fig.update_layout(height=750, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True, theme=None)
