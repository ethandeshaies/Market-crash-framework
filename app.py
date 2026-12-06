import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Bottom Timing Engine", layout="wide")

# --- HELPER: SAFE SERIES EXTRACTION ---
def extract_series(df_or_s, col_name=None):
    if isinstance(df_or_s, pd.Series):
        return df_or_s.dropna()
    if col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        return s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    return df_or_s.iloc[:, 0].dropna()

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
        "HYG", "IEF", "RSP", "SPY", "SMH"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    df = pd.DataFrame(index=close_df.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "IEF": "IEF", "RSP": "RSP", "SPY": "SPY", "SMH": "SMH"
    }
    for k, v in col_map.items():
        if k in close_df.columns:
            df[v] = extract_series(close_df, k)

    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC")
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC")
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    if "Volume" in raw and "SPY" in raw["Volume"].columns:
        df["SPY_VOL"] = extract_series(raw["Volume"], "SPY")
    else:
        df["SPY_VOL"] = np.nan

    def fred_csv(series_id):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        s = pd.read_csv(url, index_col=0, parse_dates=True)
        s.columns = [series_id]
        s[series_id] = pd.to_numeric(s[series_id], errors="coerce")
        return s

    try:
        hy = fred_csv("BAMLH0A0HYM2")
        tips = fred_csv("DFII10")
        df = df.join(hy, how="left").join(tips, how="left")
    except Exception:
        df["BAMLH0A0HYM2"] = np.nan
        df["DFII10"] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])

    # Core Technicals
    df["SMA5"]   = df["SPX"].rolling(5).mean()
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
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]

    # Modern 5-Layer Ratios & Volume
    df["HYG_IEF"]     = df["HYG"] / df["IEF"]
    df["HYG_IEF_20"]  = df["HYG_IEF"].rolling(20).mean()
    df["HYG_IEF_5"]   = df["HYG_IEF"].rolling(5).mean()
    df["RSP_SPY"]     = df["RSP"] / df["SPY"]
    df["RSP_SPY_20"]  = df["RSP_SPY"].rolling(20).mean()
    df["RSP_SPY_5"]   = df["RSP_SPY"].rolling(5).mean()
    df["SMH_SPY"]     = df["SMH"] / df["SPY"]
    df["SMH_SPY_20"]  = df["SMH_SPY"].rolling(20).mean()
    df["SMH_SPY_5"]   = df["SMH_SPY"].rolling(5).mean()
    df["SPY_VOL_5"]   = df["SPY_VOL"].rolling(5).mean()
    df["SPY_VOL_20"]  = df["SPY_VOL"].rolling(20).mean()

    # Gold & Macro
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["HY_SMA20"]    = df["BAMLH0A0HYM2"].rolling(20).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()

    return df

# --- 2. HISTORICAL ENGINE: REFINED LEGACY + MODERN 10-PT CONFLUENCE (24-hr cache) ---
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX9D", "^VVIX", "HYG", "IEF", "RSP", "SPY", "SMH"],
        start="1990-01-01", auto_adjust=False, progress=False
    )

    h = pd.DataFrame()
    h["SPX"]   = extract_series(raw_spx, "Close")
    h["SPX_H"] = extract_series(raw_spx, "High")
    h["SPX_L"] = extract_series(raw_spx, "Low")
    h.index = pd.to_datetime(h.index)

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [
        ("^VIX", "VIX"), ("^VIX9D", "VIX9D"), ("^VVIX", "VVIX"),
        ("HYG", "HYG"), ("IEF", "IEF"), ("RSP", "RSP"), ("SPY", "SPY"), ("SMH", "SMH")
    ]:
        if tk in mod_close.columns:
            s = extract_series(mod_close, tk)
            s.index = pd.to_datetime(s.index)
            h[col] = s.reindex(h.index)
        else:
            h[col] = np.nan

    if "Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns:
        sv = extract_series(raw_mod["Volume"], "SPY")
        sv.index = pd.to_datetime(sv.index)
        h["SPY_VOL"] = sv.reindex(h.index)
    else:
        h["SPY_VOL"] = np.nan

    # Base Technicals
    h["SMA5"]   = h["SPX"].rolling(5).mean()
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

    h["VIX_SMA20"]   = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]   = h["VIX"].rolling(20).std()
    h["VIX_BB_UP"]   = h["VIX_SMA20"] + 2 * h["VIX_STD20"]
    h["VIX_BB_DN"]   = h["VIX_SMA20"] - 2 * h["VIX_STD20"]
    h["VIX9D_Ratio"] = h["VIX9D"] / h["VIX"]

    # Modern Ratios
    h["HYG_IEF"]    = h["HYG"] / h["IEF"]
    h["RSP_SPY"]    = h["RSP"] / h["SPY"]
    h["SMH_SPY"]    = h["SMH"] / h["SPY"]
    h["SPY_VOL_5"]  = h["SPY_VOL"].rolling(5).mean()
    h["SPY_VOL_20"] = h["SPY_VOL"].rolling(20).mean()

    # --- REFINED GATES (RALLY GATE, DEEP WASHOUT, UNDERCUT & RECLAIM) ---
    bear_regime  = (h["SPX"] < h["SMA200"]) | (h["SMA50"] < h["SMA200"])
    ma_declining = (h["SMA200"] < h["SMA200"].shift(20)) | (h["SMA50"] < h["SMA50"].shift(10))
    near_50_atr  = (h["SPX"] - h["SMA50"]).abs() <= (1.5 * h["ATR14"])
    near_200_atr = (h["SPX"] - h["SMA200"]).abs() <= (1.5 * h["ATR14"])
    tagged_5d    = (near_50_atr | near_200_atr).rolling(5).max() > 0

    # Top Gate: Must have rallied >= 3.5% off 15-day low in last 5 days
    must_be_rally = (h["SPX_H"].rolling(5).max() / h["SPX_L"].rolling(15).min() - 1) >= 0.035
    broke_3d_low  = h["SPX"] < h["SPX_L"].rolling(3).min().shift(1)

    # Bottom Gates: Deep Washout (<= -12% from 252d peak OR VIX > 30) + Undercut & Reclaim (Wyckoff Spring)
    dd_peak      = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12
    deep_washout = dd_peak | (h["VIX"] > 30)

    prior_10d_low    = h["SPX_L"].rolling(10).min().shift(1)
    undercut_reclaim = (h["SPX_L"] < prior_10d_low) & (h["SPX"] > prior_10d_low)
    stretched_25atr  = ((h["SMA20"] - h["SPX_L"]) >= (2.5 * h["ATR14"])).rolling(3).max() > 0
    broke_2d_high    = h["SPX"] > h["SPX_H"].rolling(2).max().shift(1)

    # Legacy Signals (Upgraded with Rally & Washout Gates)
    rsi_ceil_5d = h["RSI14"].between(52, 68).rolling(5).max() > 0
    h["Top_Combo_1"] = debounce(bear_regime & ma_declining & tagged_5d & must_be_rally & rsi_ceil_5d & broke_3d_low, 10)

    vix_comp = ((h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.85)).rolling(5).max() > 0
    h["Top_Combo_2"] = debounce(bear_regime & ma_declining & tagged_5d & must_be_rally & vix_comp & broke_3d_low, 10)

    vix_cool = ((h["VIX"] > h["VIX_BB_UP"]).rolling(6).max() > 0) & (h["VIX"] <= h["VIX_BB_UP"])
    h["Bot_Combo_A"] = debounce(deep_washout & stretched_25atr & undercut_reclaim, 10)

    spx_60_low = (h["SPX"] <= h["SPX"].rolling(60).min().shift(1)).rolling(5).max() > 0
    vix_low_hi = (h["VIX"] < h["VIX"].rolling(60).max() * 0.90) & (h["VIX"] > 22)
    rsi_hi_low = h["RSI14"] > h["RSI14"].rolling(60).min() + 3.0
    h["Bot_Combo_C"] = debounce(deep_washout & spx_60_low & vix_low_hi & rsi_hi_low & (undercut_reclaim | broke_2d_high), 15)

    # --- MODERN 10-POINT WEIGHTED CONFLUENCE ENGINE ---
    cred_top = h["HYG_IEF"] < h["HYG_IEF"].rolling(20).mean()
    cred_bot = (h["HYG_IEF"] > h["HYG_IEF"].rolling(5).mean()) & (h["HYG_IEF"] > h["HYG_IEF"].rolling(20).min() * 1.005)
    br_top   = h["RSP_SPY"] < h["RSP_SPY"].rolling(20).mean()
    br_bot   = h["RSP_SPY"] > h["RSP_SPY"].rolling(5).mean()
    vol_top  = ((h["VIX9D_Ratio"] < 0.85) | (h["VIX"] <= h["VIX_BB_DN"])).rolling(5).max() > 0
    vol_bot  = (((h["VIX9D_Ratio"] > 1.10).rolling(6).max() > 0) & (h["VIX9D_Ratio"] < 1.0)) | vix_cool
    spy_drift_top  = h["SPY_VOL_5"] < h["SPY_VOL_20"]
    spy_climax_bot = ((h["SPX"].diff() < 0) & (h["SPY_VOL"] >= 1.8 * h["SPY_VOL_20"])).rolling(6).max() > 0
    smh_top  = h["SMH_SPY"] < h["SMH_SPY"].rolling(20).mean()
    smh_bot  = h["SMH_SPY"] > h["SMH_SPY"].rolling(5).mean()

    def calc_10pt(pairs):
        num = pd.Series(0.0, index=h.index)
        den = pd.Series(0.0, index=h.index)
        for cond, avail, wt in pairs:
            num += cond.fillna(False).astype(float) * wt
            den += avail.astype(float) * wt
        return np.where(den >= 4.0, (num / den) * 10.0, np.nan)

    h["Mod_Top_Score"] = calc_10pt([
        (cred_top, h["HYG_IEF"].notna(), 2.0),
        (br_top, h["RSP_SPY"].notna(), 2.0),
        (vol_top, h["VIX"].notna(), 2.0),
        (spy_drift_top, h["SPY_VOL_20"].notna(), 2.0),
        (smh_top, h["SMH_SPY"].notna(), 2.0),
    ])
    h["Mod_Bot_Score"] = calc_10pt([
        (cred_bot, h["HYG_IEF"].notna(), 2.0),
        (br_bot, h["RSP_SPY"].notna(), 2.0),
        (vol_bot, h["VIX"].notna(), 2.0),
        (spy_climax_bot, h["SPY_VOL_20"].notna(), 2.0),
        (smh_bot, h["SMH_SPY"].notna(), 2.0),
    ])

    # Trigger Modern Signals with Rally Gate (Tops) and Washout + Undercut/Reclaim (Bottoms)
    h["Mod_Top_10pt"] = debounce(bear_regime & tagged_5d & must_be_rally & (h["Mod_Top_Score"] >= 7.5) & broke_3d_low, 10)
    h["Mod_Bot_10pt"] = debounce(deep_washout & (h["Mod_Bot_Score"] >= 6.0) & (undercut_reclaim | (stretched_25atr & broke_2d_high)), 10)

    # Forward Performance Metrics (20-Day Close + 10-Day Max Favorable Excursion)
    h["Fwd_20d_Ret"]    = (h["SPX"].shift(-20) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Long"]   = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Short"]  = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1) * 100.0
    return h

df = load_live_data()
hist_df = load_historical_signals()

# --- 3. SIDEBAR: CONTROLS, OVERRIDES & WHAT-IF SIMULATOR ---
st.sidebar.title("Live Controls & Overrides")
if st.sidebar.button("Force Refresh Live Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### Legacy Breadth & Futures Inputs")
st.sidebar.caption("Only needed for Legacy Combos & Peak VIX. Modern 10-Pt Engine is 100% automated.")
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
    last["SPX_L"] = min(last["SPX_L"], last["SPX"])
    last["VIX"] = sim_vix_val
    last["VIX_Ratio"] = last["VIX"] / last["VIX3M"]
    last["RSI14"] = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5, 95)

# --- 4. LIVE SIGNAL COMPUTATIONS ---
credit_stress = last["BAMLH0A0HYM2"] > last["HY_SMA20"]
rate_stress   = (last["DFII10"] > last["TIPS_SMA20"]) or (last["DXY"] > last["DXY_SMA20"])
macro_headwind = credit_stress or rate_stress
active_regime = (
    "Dual Credit + Rate Stress" if (credit_stress and rate_stress) else
    "Corporate Credit Stress (HY OAS > 20D)" if credit_stress else
    "Rate / Dollar Shock (TIPS or DXY > 20D)" if rate_stress else
    "Orderly / Macro Tailwind"
)

prior_3d_low  = df["SPX_L"].iloc[-4:-1].min()
prior_2d_high = df["SPX_H"].iloc[-3:-1].max()
prior_10d_low = df["SPX_L"].iloc[-11:-1].min()

broke_3d_low_live     = last["SPX"] < prior_3d_low
broke_2d_high_live    = last["SPX"] > prior_2d_high
undercut_reclaim_live = (last["SPX_L"] < prior_10d_low) and (last["SPX"] > prior_10d_low)
stretched_live        = (last["SMA20"] - last["SPX_L"]) >= (2.5 * last["ATR14"])
dd_from_peak_live     = (last["SPX"] / df["SPX"].tail(252).max() - 1) * 100.0
deep_washout_live     = (dd_from_peak_live <= -12.0) or (last["VIX"] > 30.0)
must_be_rally_live    = (df["SPX_H"].tail(5).max() / df["SPX_L"].tail(15).min() - 1) >= 0.035

# Legacy Bottoms
b_a1 = deep_washout_live
b_a2 = stretched_live
b_a3 = undercut_reclaim_live
b_a4 = not credit_freezing
combo_a_score = int(round(sum([b_a1, b_a2, b_a3, b_a4]) / 4 * 100))
combo_a = all([b_a1, b_a2, b_a3, b_a4])

low_60 = df["SPX"].tail(61).iloc[:-1].min()
b_c1 = deep_washout_live and ((df["SPX"].tail(5).min() <= low_60) or (last["SPX"] <= low_60))
b_c2 = last["VIX"] < (df["VIX"].tail(60).max() * 0.90)
b_c3 = nylo_improving or (last["RSI14"] > df["RSI14"].tail(60).min() + 3.0)
b_c4 = undercut_reclaim_live or broke_2d_high_live
combo_c_score = int(round(sum([b_c1, b_c2, b_c3, b_c4]) / 4 * 100))
combo_c = all([b_c1, b_c2, b_c3, b_c4])

# Legacy Tops
t1_c1 = (last["SMA200"] < df["SMA200"].iloc[-20]) or (last["SMA50"] < df["SMA50"].iloc[-10])
recent_5 = df.tail(5)
tagged_50  = ((recent_5["SPX"] - recent_5["SMA50"]).abs() <= (1.5 * recent_5["ATR14"])).any()
tagged_200 = ((recent_5["SPX"] - recent_5["SMA200"]).abs() <= (1.5 * recent_5["ATR14"])).any()
t1_c2 = (tagged_50 or tagged_200) and must_be_rally_live
t1_c3 = (recent_5["RSI14"].between(52, 68).any()) or (52.0 <= last["RSI14"] <= 68.0)
t1_c4 = broke_3d_low_live
top_1_score = int(round(sum([t1_c1, t1_c2, t1_c3, t1_c4]) / 4 * 100))
top_1 = all([t1_c1, t1_c2, t1_c3, t1_c4])

t2_c3 = (last["VIX"] <= last["VIX_BB_DN"]) or (last["VIX"] < last["VIX_SMA20"] * 0.85)
top_2_score = int(round(sum([t1_c1, t1_c2, t2_c3, t1_c4]) / 4 * 100))
top_2 = all([t1_c1, t1_c2, t2_c3, t1_c4])

top_3_score = int(round((sum([t1_c1, t1_c2, t1_c3, t1_c4, macro_headwind]) / 5) * 100))
top_3 = top_1 and macro_headwind

# Modern 5-Layer Live Readings
m_top_1 = last["HYG_IEF"] < last["HYG_IEF_20"]
m_top_2 = last["RSP_SPY"] < last["RSP_SPY_20"]
m_top_3 = (recent_5["VIX9D_Ratio"] < 0.85).any() or (last["VIX"] <= last["VIX_BB_DN"])
m_top_4 = last["SPY_VOL_5"] < last["SPY_VOL_20"]
m_top_5 = last["SMH_SPY"] < last["SMH_SPY_20"]
mod_top_pts = sum([m_top_1, m_top_2, m_top_3, m_top_4, m_top_5]) * 2.0
mod_top_trig = (mod_top_pts >= 7.5) and t1_c2 and broke_3d_low_live

vix_inv_10d = (df["VIX_Ratio"].tail(10).max() >= 1.0) or (last["VIX_Ratio"] >= 1.0)
vix_cool_live = (vix_inv_10d and last["VIX_Ratio"] < 1.0) or (prev["VIX"] > prev["VIX_BB_UP"] and last["VIX"] <= last["VIX_BB_UP"])

m_bot_1 = (last["HYG_IEF"] > last["HYG_IEF_5"]) and (last["HYG_IEF"] > df["HYG_IEF"].tail(20).min() * 1.005)
m_bot_2 = last["RSP_SPY"] > last["RSP_SPY_5"]
m_bot_3 = ((df["VIX9D_Ratio"].tail(6) > 1.10).any() and (last["VIX9D_Ratio"] < 1.0)) or vix_cool_live
m_bot_4 = ((df["SPX"].diff().tail(6) < 0) & (df["SPY_VOL"].tail(6) >= 1.8 * df["SPY_VOL_20"].tail(6))).any()
m_bot_5 = last["SMH_SPY"] > last["SMH_SPY_5"]
mod_bot_pts = sum([m_bot_1, m_bot_2, m_bot_3, m_bot_4, m_bot_5]) * 2.0
mod_bot_trig = deep_washout_live and (mod_bot_pts >= 6.0) and (undercut_reclaim_live or (stretched_live and broke_2d_high_live)) and (not credit_freezing)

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
c4.metric("HY Credit OAS", f"{last['BAMLH0A0HYM2']:.2f}%", f"MOVE {last['MOVE']:.1f}")
c5.metric("DXY", f"{last['DXY']:.2f}", f"{(last['DXY']/prev['DXY']-1)*100:+.2f}%")
c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

# --- 6. TABS ---
t1, t2, t3, t4 = st.tabs([
    "Equity Top & Bottom Engine",
    "Same-Day Peak VIX (>48)",
    "Gold Secular Bottom",
    "Live Regime Charts"
])

# ================= TAB 1: LEGACY vs MODERN + LIVE ANALOGS =================
with t1:
    if combo_c or mod_bot_trig:
        st.success(f"🟢 **STANCE: BOTTOM TRIGGERED** ({'Modern 10-Pt' if mod_bot_trig else 'Legacy Combo C'}) — 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
    elif combo_a:
        st.success(f"🟢 **STANCE: SPRING / RECLAIM BUY (Legacy Combo A)** — 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
    elif top_3 or mod_top_trig:
        st.error(f"🔴 **STANCE: HIGH-CONVICTION BEAR RALLY TOP** ({'Modern 10-Pt' if mod_top_trig else 'Legacy Top Combo 3'}) — 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
    elif top_1 or top_2:
        st.warning(f"🟠 **STANCE: BEAR RALLY TOP (Legacy {'Combo 1' if top_1 else 'Combo 2'})** — 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
    else:
        st.info(
            f"⚪ **STANCE: NEUTRAL / CHOP (No Active Trigger)** — "
            f"Modern Top: **{mod_top_pts:.0f}/10** | Modern Bottom: **{mod_bot_pts:.0f}/10** | "
            f"Washout Gate: **{'OPEN' if deep_washout_live else f'LOCKED ({dd_from_peak_live:.1f}% DD)'}**"
        )

    def chk(flag, text):
        return f"- {'✅' if flag else '⬜'} {text}"

    # --- SECTION A: MODERN 10-POINT CONFLUENCE ENGINE ---
    st.subheader("Modern 10-Point Confluence Engine (100% Automated)")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown(f"**Modern Bottom Score:** `{mod_bot_pts:.0f} / 10` *(Requires Washout Gate + ≥6/10 + Undercut/Reclaim)*")
        st.progress(mod_bot_pts / 10.0)
        st.markdown("\n".join([
            chk(deep_washout_live, f"**GATE:** Deep Washout (≤-12% DD or VIX > 30): **{dd_from_peak_live:.1f}% DD | VIX {last['VIX']:.1f}**"),
            chk(m_bot_1, f"Credit Leading (`HYG/IEF` > 5D & off 20D low): **{last['HYG_IEF']:.3f}**"),
            chk(m_bot_2, f"Auto Breadth (`RSP/SPY` > 5-DMA): **{last['RSP_SPY']:.3f}**"),
            chk(m_bot_3, f"Vol Surface Cooling (`VIX9D/VIX` spike >1.10 → <1.0): **{last['VIX9D_Ratio']:.3f}**"),
            chk(m_bot_4, f"`SPY` Capitulation Volume Climax (≥1.8x 20D avg in 6d)"),
            chk(m_bot_5, f"AI Leader Canary (`SMH/SPY` > 5-DMA): **{last['SMH_SPY']:.3f}**"),
        ]))

    with m_col2:
        st.markdown(f"**Modern Top Score:** `{mod_top_pts:.0f} / 10` *(Requires ≥3.5% Rally Gate + ≥7.5/10 + 3-Day Low Break)*")
        st.progress(mod_top_pts / 10.0)
        st.markdown("\n".join([
            chk(must_be_rally_live, f"**GATE:** Must Be a Rally (≥+3.5% off 15d low in 5d)"),
            chk(m_top_1, f"Credit Divergence (`HYG/IEF` < 20-DMA): **{last['HYG_IEF']:.3f}**"),
            chk(m_top_2, f"Narrow Breadth Trap (`RSP/SPY` < 20-DMA): **{last['RSP_SPY']:.3f}**"),
            chk(m_top_3, f"Short-Term Vol Complacency (`VIX9D/VIX` < 0.85 or VIX ≤ Lower BB): **{last['VIX9D_Ratio']:.3f}**"),
            chk(m_top_4, f"Low-Volume Drift (`SPY` 5D Vol < 20D Vol)"),
            chk(m_top_5, f"AI Leader Rolling Over (`SMH/SPY` < 20-DMA): **{last['SMH_SPY']:.3f}**"),
        ]))

    # --- SECTION B: LEGACY COMBOS ---
    with st.expander("Legacy Combos (Upgraded with Washout, Undercut/Reclaim & Rally Gates)", expanded=False):
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(f"**Legacy Combo A (Wyckoff Spring)** — `{combo_a_score}% Ready`")
            st.progress(combo_a_score / 100)
            st.markdown("\n".join([
                chk(b_a1, f"Deep Washout Gate (≤-12% DD or VIX > 30)"),
                chk(b_a2, f"Stretched ≥2.5x ATR below 20-DMA"),
                chk(b_a3, f"Undercut & Reclaim 10-Day Low ({prior_10d_low:,.1f})"),
                chk(b_a4, f"No Funding Freeze Veto"),
            ]))
            st.markdown(f"**Legacy Combo C (Generational Bottom)** — `{combo_c_score}% Ready`")
            st.progress(combo_c_score / 100)
            st.markdown("\n".join([
                chk(b_c1, f"Deep Washout + 60-Day Lower Low ({low_60:,.1f})"),
                chk(b_c2, f"VIX Lower High (<90% of 60d max)"),
                chk(b_c3, f"Dual Divergence (NYLO or RSI Higher Low)"),
                chk(b_c4, f"Undercut/Reclaim or 2-Day High Break"),
            ]))

        with col_r:
            st.markdown(f"**Legacy Top Combo 1 & 3 (Inst. Ceiling)** — `{top_1_score}%` / `{top_3_score}%`")
            st.progress(top_3_score / 100)
            st.markdown("\n".join([
                chk(t1_c1, "Declining 50/200-DMA Trend"),
                chk(t1_c2, f"ATR-Band Tag + ≥3.5% Rally Gate"),
                chk(t1_c3, f"14-Day RSI in 52–68 in 5d: **{last['RSI14']:.1f}**"),
                chk(t1_c4, f"Close < Prior 3-Day Low ({prior_3d_low:,.1f})"),
                chk(macro_headwind, f"Macro Filter Stressing: **{active_regime}**"),
            ]))
            st.markdown(f"**Legacy Top Combo 2 (Crash-Bounce Short)** — `{top_2_score}% Ready`")
            st.progress(top_2_score / 100)
            st.markdown("\n".join([
                chk(t1_c1 and t1_c2, "Declining MA + ATR-Band Tag + ≥3.5% Rally"),
                chk(t2_c3, f"VIX Compressed (<Lower BB {last['VIX_BB_DN']:.1f})"),
                chk(t1_c4, f"Close < Prior 3-Day Low ({prior_3d_low:,.1f})"),
            ]))

    st.markdown("---")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("14-Day ATR (Volatility)", f"{last['ATR14']:.1f} pts", f"{last['ATR14']/last['SPX']*100:.2f}% daily")
    r2.metric("Long Stop (SPX - 2x ATR)", f"{last['SPX'] - 2*last['ATR14']:,.1f}")
    r3.metric("Short Stop (SPX + 2x ATR)", f"{last['SPX'] + 2*last['ATR14']:,.1f}")
    r4.metric("Distance to 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.2f}%", f"200D: {last['SMA200']:,.1f}")

    # --- LIVE INTERACTIVE HISTORICAL ANALOG OVERLAY ---
    st.markdown("---")
    st.subheader("Live Bear-Market Analog Overlay: Legacy vs. Modern Signal Dots")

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
            default=["2007–2009 GFC", "2022 Rate Shock"]
        )

    signal_meta = {
        "Mod_Top_10pt": ("★ Modern 10-Pt Top (New)",        "#facc15", "star",          13),
        "Mod_Bot_10pt": ("★ Modern 10-Pt Bottom (New)",     "#22d3ee", "star",          13),
        "Top_Combo_1":  ("Legacy Top Combo 1 (Ceiling)",    "#ef4444", "triangle-down", 9),
        "Top_Combo_2":  ("Legacy Top Combo 2 (Crash-Bnc)",  "#f97316", "triangle-down", 9),
        "Bot_Combo_A":  ("Legacy Bottom A (Spring/Recl)",   "#22c55e", "triangle-up",   9),
        "Bot_Combo_C":  ("Legacy Bottom C (Dual Div)",      "#e879f9", "diamond",       9),
    }
    selected_signals = st.multiselect(
        "Plot & Compare Strategy Signals on Curves",
        list(signal_meta.keys()),
        default=["Mod_Top_10pt", "Mod_Bot_10pt", "Top_Combo_1", "Bot_Combo_A"],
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
                    sig_buckets[k]["text"].append(
                        f"<b>{signal_meta[k][0]}</b><br>{label} | Day {int(row['Day'])} ({dt.strftime('%Y-%m-%d')})<br>"
                        f"Drawdown: {row['Rebased']-100:+.1f}% | 10d Best Move: {mfe_str} | 20d Close: {fwd_str}"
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

    # --- HEAD-TO-HEAD BACKTEST SCORECARD (10D MFE + 20D CLOSE) ---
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
    fig.add_trace(go.Scatter(x=df.index, y=df["BAMLH0A0HYM2"], name="HY OAS (%)", line=dict(color="lime")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["DFII10"], name="10Y TIPS (%)", line=dict(color="yellow")), row=3, col=1)
    fig.update_layout(height=750, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True, theme=None)
