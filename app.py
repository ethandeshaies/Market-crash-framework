import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Capitulation Engine", layout="wide")

# ==============================================================================
# HELPERS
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
    macd_line = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, sig_line, macd_line - sig_line

def debounce(series, cooldown=10):
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) >= cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

def chk(flag, text):
    return f"- {'✅' if flag else '⬜'} {text}"

def render_binary_hero(title, verdict, confidence, band_label, action_text, meta_text, veto_msg=None):
    if veto_msg:
        bg, border, accent = "#3b1219", "#ef4444", "#fca5a5"
    elif verdict == "YES" and confidence >= 85:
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
# 1. LIVE & INTRADAY DATA LOADERS (2-min cache for live auto-refresh)
# ==============================================================================
@st.cache_data(ttl=120)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG", "TLT",
        "SPY", "SMH", "IWM", "XLY", "XLP", "XLI", "XLU", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "TLT": "TLT", "SPY": "SPY", "SMH": "SMH", "IWM": "IWM",
        "XLY": "XLY", "XLP": "XLP", "XLI": "XLI", "XLU": "XLU", "IVE": "IVE", "IVW": "IVW"
    }
    for k, v in col_map.items():
        df[v] = extract_series(close_df, k).reindex(df.index) if k in close_df.columns else np.nan

    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC").reindex(df.index)
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC").reindex(df.index)
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    # FRED Macro & Liquidity Feeds
    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"),
        ("DFII10", "DFII10"),
        ("DGS2", "DGS2"),
        ("DFF", "DFF"),
        ("WALCL", "WALCL"),
    ]:
        try:
            s = load_fred_csv(sid)[sid]
            df[col] = s.reindex(df.index, method="ffill")
        except Exception:
            df[col] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])

    # Price, MAs, ATR, Oscillators, Realized Vol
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
    df["RV10"]  = df["SPX"].pct_change().rolling(10).std() * np.sqrt(252) * 100.0
    df["RSI14"] = calc_rsi(df["SPX"], 14)
    df["RSI2"]  = calc_rsi(df["SPX"], 2)
    df["MACD"], df["MACD_SIG"], df["MACD_H"] = calc_macd(df["SPX"])

    # Volatility Surface & Plumbing
    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_SMA5"]    = df["VIX"].rolling(5).mean()
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]
    df["TLT_CHG"]     = df["TLT"].pct_change() * 100.0
    df["HYG_CHG"]     = df["HYG"].pct_change() * 100.0
    df["GOLD_CHG"]    = df["GOLD"].pct_change() * 100.0
    df["DXY_CHG"]     = df["DXY"].pct_change() * 100.0
    df["TIPS_CHG_BP"] = df["DFII10"].diff() * 100.0

    # Internals & Factor Ratios
    df["XLY_XLP"]    = df["XLY"] / df["XLP"]
    df["XLY_XLP_20"] = df["XLY_XLP"].rolling(20).mean()
    df["XLI_XLU"]    = df["XLI"] / df["XLU"]
    df["XLI_XLU_20"] = df["XLI_XLU"].rolling(20).mean()
    df["IWM_SPY"]    = df["IWM"] / df["SPY"]
    df["IWM_SPY_20"] = df["IWM_SPY"].rolling(20).mean()
    df["SMH_SPY"]    = df["SMH"] / df["SPY"]
    df["SMH_SPY_20"] = df["SMH_SPY"].rolling(20).mean()
    df["IVE_IVW"]    = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"] = df["IVE_IVW"].rolling(20).mean()

    # Credit, Rates & Gold Internals
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GSR_SMA5"]    = df["GSR"].rolling(5).mean()
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GDX_GLD_5"]   = df["GDX_GLD"].rolling(5).mean()
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()

    return df

@st.cache_data(ttl=120)
def load_intraday_tape():
    """Pulls recent 15m SPX & VIX bars to detect live intraday exhaustion automatically."""
    try:
        raw = yf.download(["^GSPC", "^VIX"], period="5d", interval="15m", auto_adjust=False, progress=False)
        if raw.empty:
            return None
        spx_l = extract_series(raw["Low"], "^GSPC")
        spx_c = extract_series(raw["Close"], "^GSPC")
        vix_h = extract_series(raw["High"], "^VIX")
        vix_c = extract_series(raw["Close"], "^VIX")
        tdf = pd.DataFrame({"SPX_L": spx_l, "SPX_C": spx_c, "VIX_H": vix_h, "VIX_C": vix_c}).dropna()
        if len(tdf) < 12:
            return None
        # Focus on the most recent trading day
        latest_day = tdf.index[-1].date()
        day_df = tdf[tdf.index.date == latest_day]
        if len(day_df) < 6:
            day_df = tdf.tail(26)

        vix_day_hi = float(day_df["VIX_H"].max())
        vix_now    = float(day_df["VIX_C"].iloc[-1])
        vix_off_hi = (1.0 - vix_now / vix_day_hi) * 100.0 if vix_day_hi > 0 else 0.0

        # Intraday divergence: recent 4 bars made/tested session low while VIX stayed >=3% below session high
        split = max(3, len(day_df) - 4)
        early, late = day_df.iloc[:split], day_df.iloc[split:]
        spx_lower_low = float(late["SPX_L"].min()) <= float(early["SPX_L"].min()) * 1.002
        vix_lower_hi  = float(late["VIX_H"].max()) <= float(early["VIX_H"].max()) * 0.97
        return {
            "vix_now": vix_now,
            "vix_day_hi": vix_day_hi,
            "vix_off_hi_pct": vix_off_hi,
            "intraday_div": spx_lower_low and vix_lower_hi,
            "timestamp": day_df.index[-1].strftime("%Y-%m-%d %H:%M"),
        }
    except Exception:
        return None

# ==============================================================================
# 2. HISTORICAL SIGNAL ENGINE (24-hr cache)
# ==============================================================================
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(["^VIX", "XLY", "XLP"], start="1990-01-01", auto_adjust=False, progress=False)

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]   = spx_c
    h["SPX_H"] = extract_series(raw_spx, "High").reindex(h.index)
    h["SPX_L"] = extract_series(raw_spx, "Low").reindex(h.index)

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [("^VIX", "VIX"), ("XLY", "XLY"), ("XLP", "XLP")]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

    try:
        hy_hist = load_fred_csv("BAMLH0A0HYM2")["BAMLH0A0HYM2"]
        h["HY_OAS"] = hy_hist.reindex(h.index).ffill(limit=5)
    except Exception:
        h["HY_OAS"] = np.nan

    # Technicals & Oscillators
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
    h["RSI14"] = calc_rsi(h["SPX"], 14)
    h["RSI2"]  = calc_rsi(h["SPX"], 2)
    h["MACD"], h["MACD_SIG"], h["MACD_H"] = calc_macd(h["SPX"])

    h["VIX_SMA5"]   = h["VIX"].rolling(5).mean()
    h["VIX_SMA20"]  = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]  = h["VIX"].rolling(20).std()
    h["VIX_BB_DN"]  = h["VIX_SMA20"] - 2 * h["VIX_STD20"]
    h["HY_SMA20"]   = h["HY_OAS"].rolling(20).mean()
    h["XLY_XLP"]    = h["XLY"] / h["XLP"]
    h["XLY_XLP_20"] = h["XLY_XLP"].rolling(20).mean()

    # --- SIGNAL 1: BEAR RALLY TOP (Directional Rally + Anti-Bottom Guardrail) ---
    bear_trend    = (h["SPX"] < h["SMA200"]) | (h["SMA50"] < h["SMA200"])
    # True upward bounce: recent 2-day peak >= +3.5% above the PRIOR 12-day trough
    prior_trough  = h["SPX_L"].shift(3).rolling(12).min()
    recent_peak   = h["SPX_H"].rolling(2).max()
    true_rally    = (recent_peak / prior_trough - 1) >= 0.035
    was_below_20  = (h["SPX"] < h["SMA20"]).shift(2).rolling(12).max() > 0

    # Resistance tagged today or yesterday only (prevents stale signals firing after multi-day selloffs)
    hit_ma_2d     = (
        (h["SPX_H"] >= h["SMA20"] * 0.995) |
        (h["SPX_H"] >= h["SMA50"] * 0.985) |
        (h["SPX_H"] >= h["SMA200"] * 0.985)
    ).rolling(2).max() > 0

    # Anti-Bottom Guardrail: price must still sit in the upper half of its 15d range & near peak
    rng15_hi      = h["SPX_H"].rolling(15).max()
    rng15_lo      = h["SPX_L"].rolling(15).min()
    pos_15d       = (h["SPX"] - rng15_lo) / (rng15_hi - rng15_lo).replace(0, np.nan)
    near_top_zone = (pos_15d >= 0.50) & (h["SPX"] >= h["SPX_H"].rolling(5).max() * 0.975) & (h["RSI14"] >= 46.0) & (h["RSI2"] >= 15.0)

    # Exhaustion tell + Reversal turn (red close below prior day's low or 5-DMA)
    exh_vix       = ((h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.88)).rolling(3).max() > 0
    exh_rsi       = (h["RSI14"] >= 53.0).rolling(3).max() > 0
    exh_def       = (h["XLY_XLP"] < h["XLY_XLP_20"]).fillna(False)
    exhaustion    = exh_vix | exh_rsi | exh_def

    turn_down     = (h["SPX"] < h["SPX"].shift(1)) & ((h["SPX"] < h["SPX_L"].shift(1)) | (h["SPX"] < h["SMA5"]))
    vix_expanding = h["VIX"].isna() | (h["VIX"] > h["VIX"].shift(1))

    h["Sig_Bear_Top"] = debounce(
        bear_trend & was_below_20 & true_rally & hit_ma_2d & near_top_zone & exhaustion & turn_down & vix_expanding,
        12
    )

    # --- SIGNAL 2: OVERSOLD WARNING (RSI(2) 5–10d Snapback) ---
    dd_10pct     = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.10
    deep_stress  = dd_10pct | (h["VIX"] > 28)
    rsi2_ext     = ((h["RSI2"] < 5.0) & (h["RSI2"].shift(1) < 10.0)) | (h["RSI2"] < 2.5)
    atr_stretch  = (h["SMA20"] - h["SPX"]) >= (2.0 * h["ATR14"])
    h["Sig_Oversold"] = debounce(deep_stress & rsi2_ext & atr_stretch, 10)

    # --- SIGNAL 3: DURABLE BOTTOM (Credit Peak + Trend / Offense Reclaim) ---
    has_modern   = h["HY_OAS"].notna() & h["XLY_XLP_20"].notna()
    dd_12pct     = (h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12
    was_washed   = (dd_12pct | (h["VIX"] > 30)).shift(5).rolling(55).max() > 0
    credit_peak  = (
        ((h["HY_OAS"] > h["HY_SMA20"]).rolling(45).max() > 0) &
        (h["HY_OAS"] < h["HY_SMA20"]) &
        (h["HY_OAS"] <= h["HY_OAS"].rolling(45).max() - 0.25)
    )
    reclaim_50   = (h["SPX"] > h["SMA50"]) & ((h["SPX"] < h["SMA50"]).shift(1).rolling(15).max() > 0)
    hl_offense   = (
        (h["SPX"] > h["SMA20"]) &
        (h["SPX_L"].rolling(10).min() > h["SPX_L"].rolling(35).min()) &
        (h["XLY_XLP"] > h["XLY_XLP_20"])
    )
    h["Sig_Durable_Bot"] = debounce(has_modern & was_washed & credit_peak & (reclaim_50 | hl_offense), 25)

    # Forward Performance Metrics
    h["MFE_5d_Long"]   = (h["SPX_H"].rolling(5).max().shift(-5) / h["SPX"] - 1) * 100.0
    h["MFE_5d_Short"]  = (h["SPX_L"].rolling(5).min().shift(-5) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1) * 100.0
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1) * 100.0
    return h

# ==============================================================================
# 3. SIDEBAR: SCENARIO SIMULATOR (OPTIONAL STRESS TESTING)
# ==============================================================================
st.sidebar.title("Scenario Simulator")
if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Auto-refreshes live market feeds every 2 minutes.")

# ==============================================================================
# 4. AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df = load_live_data()
    hist_df = load_historical_signals()
    tape = load_intraday_tape()

    sim_on      = st.session_state.get("sim_on", False)
    sim_spx_pct = st.session_state.get("sim_spx_pct", 0.0)
    sim_vix_val = st.session_state.get("sim_vix_val", float(df["VIX"].iloc[-1]))

    last = df.iloc[-1].copy()
    prev = df.iloc[-2].copy()
    if sim_on:
        last["SPX"]       = last["SPX"] * (1 + sim_spx_pct / 100.0)
        last["SPX_H"]     = max(last["SPX_H"], last["SPX"])
        last["SPX_L"]     = min(last["SPX_L"], last["SPX"])
        last["VIX"]       = sim_vix_val
        last["VIX_Ratio"] = last["VIX"] / max(last["VIX3M"], sim_vix_val * 0.78)
        last["RSI14"]     = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5, 95)
        last["RSI2"]      = np.clip(last["RSI2"] + sim_spx_pct * 8.0, 1, 99)

    # --- MACRO REGIME & FACTOR CLASSIFICATION ---
    credit_stress = last["HY_OAS"] > last["HY_SMA20"]
    rate_stress   = (last["DFII10"] > last["TIPS_SMA20"]) or (last["DXY"] > last["DXY_SMA20"])
    macro_regime  = (
        "Credit + Rate Stress" if (credit_stress and rate_stress) else
        "Credit Stress" if credit_stress else
        "Rate / Dollar Stress" if rate_stress else
        "Orderly Macro"
    )
    ive_pct    = (last["IVE_IVW"] / last["IVE_IVW_20"] - 1) * 100.0 if pd.notna(last["IVE_IVW_20"]) else 0.0
    crash_type = "Valuation / Capex Unwind" if ive_pct > 0 else "Credit / Cyclical Crunch"

    # --- LIVE EQUITY SIGNALS ---
    bear_live    = (last["SPX"] < last["SMA200"]) or (last["SMA50"] < last["SMA200"])
    prior_tr     = df["SPX_L"].iloc[-15:-3].min()
    recent_pk    = max(df["SPX_H"].iloc[-2:].max(), last["SPX_H"])
    true_ral_l   = (recent_pk / prior_tr - 1) >= 0.035
    was_blw_20_l = bool((df["SPX"].iloc[-14:-2] < df["SMA20"].iloc[-14:-2]).any())
    hit_ma_2d_l  = bool(((df["SPX_H"].tail(2) >= df["SMA20"].tail(2) * 0.995) |
                         (df["SPX_H"].tail(2) >= df["SMA50"].tail(2) * 0.985) |
                         (df["SPX_H"].tail(2) >= df["SMA200"].tail(2) * 0.985)).any())
    rng15_hi     = max(df["SPX_H"].tail(15).max(), last["SPX_H"])
    rng15_lo     = min(df["SPX_L"].tail(15).min(), last["SPX_L"])
    pos_15d_l    = (last["SPX"] - rng15_lo) / (rng15_hi - rng15_lo) if rng15_hi > rng15_lo else 0.5
    near_top_l   = (pos_15d_l >= 0.50) and (last["SPX"] >= df["SPX_H"].tail(5).max() * 0.975) and (last["RSI14"] >= 46.0) and (last["RSI2"] >= 15.0)

    exh_vix_l    = bool(((df["VIX"].tail(3) <= df["VIX_BB_DN"].tail(3)) | (df["VIX"].tail(3) < df["VIX_SMA20"].tail(3) * 0.88)).any())
    exh_rsi_l    = bool((df["RSI14"].tail(3) >= 53.0).any()) or (last["RSI14"] >= 53.0)
    exh_def_l    = last["XLY_XLP"] < last["XLY_XLP_20"]
    turn_dn_l    = (last["SPX"] < prev["SPX"]) and ((last["SPX"] < prev["SPX_L"]) or (last["SPX"] < df["SPX"].tail(5).mean()))
    vix_up_l     = last["VIX"] > prev["VIX"]

    top_checks    = [bear_live, was_blw_20_l and true_ral_l and hit_ma_2d_l, near_top_l and (exh_vix_l or exh_rsi_l or exh_def_l), turn_dn_l and vix_up_l]
    top_live_trig = all(top_checks)

    dd_peak_live  = (last["SPX"] / df["SPX"].tail(252).max() - 1) * 100.0
    deep_str_l    = (dd_peak_live <= -10.0) or (last["VIX"] > 28.0)
    rsi2_ext_l    = ((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5)
    atr_str_l     = (last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"])
    oversold_trig = deep_str_l and rsi2_ext_l and atr_str_l

    was_wash_l   = bool((((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1) <= -0.12) | (df["VIX"] > 30)).iloc[-60:-5].any())
    cred_peak_l  = bool((df["HY_OAS"].tail(45) > df["HY_SMA20"].tail(45)).any()) and (last["HY_OAS"] < last["HY_SMA20"]) and (last["HY_OAS"] <= df["HY_OAS"].tail(45).max() - 0.25)
    reclaim_50_l = (last["SPX"] > last["SMA50"]) and bool((df["SPX"].iloc[-16:-1] < df["SMA50"].iloc[-16:-1]).any())
    hl_off_l     = (last["SPX"] > last["SMA20"]) and (df["SPX_L"].tail(10).min() > df["SPX_L"].tail(35).min()) and (last["XLY_XLP"] > last["XLY_XLP_20"])
    durable_trig = was_wash_l and cred_peak_l and (reclaim_50_l or hl_off_l)

    # --- AUTOMATED PEAK VIX (>48) CALCULATION (computed first so Gold Bridge reads it live) ---
    spot_vix    = float(last["VIX"]) if sim_on else (tape["vix_now"] if tape else float(last["VIX"]))
    vix3m_val   = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else np.nan
    term_spread = spot_vix - vix3m_val if pd.notna(vix3m_val) else np.nan
    vix3m_rat   = spot_vix / vix3m_val if pd.notna(vix3m_val) and vix3m_val > 0 else np.nan
    vix9d_rat   = float(last["VIX9D_Ratio"]) if pd.notna(last["VIX9D_Ratio"]) else np.nan
    vvix_val    = float(last["VVIX"]) if pd.notna(last["VVIX"]) else np.nan
    rv10_val    = float(last["RV10"]) if pd.notna(last["RV10"]) else np.nan
    move_val    = float(last["MOVE"]) if pd.notna(last["MOVE"]) else np.nan
    tlt_chg     = float(last["TLT_CHG"]) if pd.notna(last["TLT_CHG"]) else 0.0
    hyg_chg     = float(last["HYG_CHG"]) if pd.notna(last["HYG_CHG"]) else 0.0

    above_48      = spot_vix >= 48.0
    dash_for_cash = (tlt_chg <= -1.0) and (hyg_chg <= -1.0)
    rates_freeze  = pd.notna(move_val) and (move_val >= 155.0)
    vix_veto_msg  = (
        f"Dash-for-Cash Liquidity Freeze (TLT {tlt_chg:+.1f}% & HYG {hyg_chg:+.1f}%)" if dash_for_cash else
        f"Treasury Volatility Freeze (MOVE {move_val:.1f} ≥ 155)" if rates_freeze else None
    )

    air_pocket_hit = pd.notna(term_spread) and ((term_spread >= 15.0) or (vix3m_rat >= 1.25))
    vix9d_hit      = pd.notna(vix9d_rat) and ((vix9d_rat >= 1.20) or (prev["VIX9D_Ratio"] >= 1.20 and vix9d_rat < prev["VIX9D_Ratio"]))
    vvix_hit       = pd.notna(vvix_val) and ((vvix_val >= 140.0) or (prev["VVIX"] >= 140.0 and vvix_val < prev["VVIX"]))
    rv_sat_hit     = pd.notna(rv10_val) and (rv10_val >= spot_vix * 0.70)
    tape_div_hit   = bool(tape and tape["intraday_div"])
    tape_fade_hit  = bool(tape and tape["vix_off_hi_pct"] >= 5.0)

    archetype = (
        "Sub-48 Regime" if not above_48 else
        "Illiquidity Air Pocket" if air_pocket_hit else
        "Systemic Capitulation"
    )

    if not above_48:
        vix_conf, vix_verdict, vix_band = 0, "NO", "INACTIVE (Sub-48 Regime)"
        vix_action = f"Spot VIX ({spot_vix:.1f}) is below the 48.0 crisis threshold."
    else:
        raw_vix_conf = (
            (25 if air_pocket_hit else 0) +
            (20 if vix9d_hit else 0) +
            (15 if vvix_hit else 0) +
            (10 if rv_sat_hit else 0) +
            (15 if tape_div_hit else 0) +
            (15 if tape_fade_hit else 0)
        )
        # Systemic panics with strong term inversion + VVIX + RV saturation earn credit even without air-pocket basis
        if not air_pocket_hit and pd.notna(vix3m_rat) and vix3m_rat >= 1.15 and vvix_hit:
            raw_vix_conf = min(100, raw_vix_conf + 15)
        vix_conf = min(raw_vix_conf, 45) if vix_veto_msg else min(100, raw_vix_conf)

        if vix_veto_msg:
            vix_verdict, vix_band = "NO", "VETOED"
            vix_action = "Do not fade volatility while cross-asset liquidity is freezing."
        elif vix_conf >= 85:
            vix_verdict, vix_band = "YES", "HIGH CONFIDENCE PEAK"
            vix_action = f"{archetype} exhaustion confirmed across volatility surface and intraday tape."
        elif vix_conf >= 70:
            vix_verdict, vix_band = "YES", "MODERATE CONFIDENCE PEAK"
            vix_action = f"{archetype} likely peaking. Favor staged entries with stops above the intraday VIX high."
        elif vix_conf >= 50:
            vix_verdict, vix_band = "NO", "ARMED / WATCHING"
            vix_action = "Surface stress is extreme, but intraday exhaustion has not yet confirmed."
        else:
            vix_verdict, vix_band = "NO", "EARLY / UNCONFIRMED"
            vix_action = "VIX > 48 without exhaustion signals. Continuation risk remains elevated."

    peak_vix_yes = (vix_verdict == "YES")

    # ==========================================================================
    # HEADER & COMPACT TICKER STRIP
    # ==========================================================================
    st.title("Macro Cycle & Capitulation Engine")
    ts_str = tape["timestamp"] if tape else df.index[-1].strftime("%Y-%m-%d")
    sim_badge = " | ⚠️ **SIMULATOR ACTIVE**" if sim_on else ""
    st.caption(f"Updated: **{ts_str}** | Macro: **{macro_regime}** | Profile: **{crash_type}**{sim_badge}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
    c2.metric("Spot VIX", f"{spot_vix:.1f}", f"VIX/3M {vix3m_rat:.2f}" if pd.notna(vix3m_rat) else "")
    c3.metric("10Y TIPS Real", f"{last['DFII10']:.2f}%", f"50D {last['TIPS_SMA50']:.2f}%")
    c4.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", f"20D {last['HY_SMA20']:.2f}%")
    c5.metric("Offense / Defense", f"{(last['XLY_XLP']/last['XLY_XLP_20']-1)*100:+.1f}%", "XLY/XLP vs 20D")
    c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

    t1, t2, t3, t4 = st.tabs([
        "Market Overview",
        "Historical Analogs",
        "Peak VIX (>48)",
        "Gold Secular Bottom"
    ])

    sig_styles = [
        ("Sig_Bear_Top",    "🔴 Bear Rally Top",  "#ef4444", "triangle-down", 13),
        ("Sig_Oversold",    "🟡 Oversold (RSI2)", "#facc15", "circle",        10),
        ("Sig_Durable_Bot", "🟢 Durable Bottom",  "#22c55e", "diamond",       13),
    ]

    # ==========================================================================
    # TAB 1: MARKET OVERVIEW
    # ==========================================================================
    with t1:
        if durable_trig:
            st.success(f"🟢 **DURABLE BOTTOM ACTIVE** — Credit spreads peaked & trend reclaimed. 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
        elif top_live_trig:
            st.error(f"🔴 **BEAR RALLY TOP ACTIVE** — Rally stalling at resistance on expanding VIX. 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
        elif oversold_trig:
            st.warning(f"🟡 **OVERSOLD WARNING (5–10d Bounce Risk)** — `RSI(2)` at **{last['RSI2']:.1f}** & >2x ATR below 20-DMA.")
        else:
            st.info(
                f"⚪ **NEUTRAL — NO ACTIVE SIGNAL** | "
                f"Bear Top: **{sum(top_checks)}/4** | "
                f"Oversold `RSI(2)`: **{last['RSI2']:.1f}** | "
                f"Durable Bottom: **{'Credit Peaked' if cred_peak_l else 'Waiting on Credit Peak'}**"
            )

        xly_d = (last["XLY_XLP"] / last["XLY_XLP_20"] - 1) * 100.0
        iwm_d = (last["IWM_SPY"] / last["IWM_SPY_20"] - 1) * 100.0
        smh_d = (last["SMH_SPY"] / last["SMH_SPY_20"] - 1) * 100.0
        hy_d  = (last["HY_OAS"] - last["HY_SMA20"]) * 100.0

        p1, p2, p3, p4, p5, p6 = st.columns(6)
        p1.metric("Defensives (XLY/XLP)", "🔴 Def Leading" if xly_d < 0 else "🟢 Off Leading", f"{xly_d:+.1f}% vs 20D")
        p2.metric("Credit (HY OAS)", "🔴 Widening" if hy_d > 5 else "🟢 Calm / Peak", f"{hy_d:+.0f} bps vs 20D")
        p3.metric("Small Caps (IWM/SPY)", "🔴 Lagging" if iwm_d < 0 else "🟢 Leading", f"{iwm_d:+.1f}% vs 20D")
        p4.metric("Semis (SMH/SPY)", "🔴 Weak" if smh_d < 0 else "🟢 Strong", f"{smh_d:+.1f}% vs 20D")
        p5.metric("2x ATR Stops (L / S)", f"{last['SPX'] - 2*last['ATR14']:,.0f}", f"Short: {last['SPX'] + 2*last['ATR14']:,.0f}")
        p6.metric("vs 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.1f}%", f"200D: {last['SMA200']:,.0f}")

        live_days = st.slider("Chart Window (Trading Days)", 90, 350, 200, 10)
        sub_live = hist_df.tail(live_days)
        fig_live = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05,
            subplot_titles=("S&P 500 & Timing Signals", "Momentum (MACD Histogram & RSI)")
        )
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SPX"], name="SPX", line=dict(color="white", width=2)), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1.2, dash="dot")), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.2, dash="dash")), row=1, col=1)

        for sk, sname, scol, ssym, ssz in sig_styles:
            hits = sub_live[sub_live[sk]]
            if len(hits) > 0:
                fig_live.add_trace(go.Scatter(
                    x=hits.index, y=hits["SPX"], mode="markers", name=sname,
                    marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=1))
                ), row=1, col=1)

        fig_live.add_trace(go.Bar(
            x=sub_live.index, y=sub_live["MACD_H"], name="MACD Hist",
            marker_color=np.where(sub_live["MACD_H"] >= 0, "#22c55e", "#ef4444"), opacity=0.55
        ), row=2, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["RSI14"] - 50, name="RSI(14) - 50", line=dict(color="#38bdf8", width=1.4)), row=2, col=1)
        fig_live.add_hline(y=0, line_color="gray", line_width=0.8, row=2, col=1)
        fig_live.update_layout(
            height=520, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0)
        )
        st.plotly_chart(fig_live, use_container_width=True, theme=None)

        with st.expander("Signal Criteria Breakdown", expanded=False):
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(f"**🔴 Bear Rally Top ({sum(top_checks)}/4)**")
                st.markdown("\n".join([
                    chk(bear_live, "Bear trend (<200D or 50D < 200D)"),
                    chk(was_blw_20_l and true_ral_l and hit_ma_2d_l, "≥3.5% bounce from <20D into MA resistance"),
                    chk(near_top_l and (exh_vix_l or exh_rsi_l or exh_def_l), "Upper 15d range + exhaustion tell"),
                    chk(turn_dn_l and vix_up_l, "Red break below prior low / 5-DMA + rising VIX"),
                ]))
            with k2:
                st.markdown(f"**🟡 Oversold Warning ({sum([deep_str_l, rsi2_ext_l, atr_str_l])}/3)**")
                st.markdown("\n".join([
                    chk(deep_str_l, f"Stress context (≤-10% DD or VIX > 28): {dd_peak_live:.1f}%"),
                    chk(rsi2_ext_l, f"RSI(2) extreme (<5 2d or <2.5): {last['RSI2']:.1f}"),
                    chk(atr_str_l, f"≥2x ATR below 20-DMA ({last['SMA20']-2*last['ATR14']:,.0f})"),
                ]))
            with k3:
                st.markdown(f"**🟢 Durable Bottom ({sum([was_wash_l, cred_peak_l, reclaim_50_l or hl_off_l])}/3)**")
                st.markdown("\n".join([
                    chk(was_wash_l, "Deep washout (≤-12% DD or VIX > 30) in prior 5–60d"),
                    chk(cred_peak_l, "HY OAS < 20D & ≥25 bps below 45d high"),
                    chk(reclaim_50_l or hl_off_l, "50-DMA reclaim OR higher low + XLY/XLP > 20D"),
                ]))

    # ==========================================================================
    # TAB 2: HISTORICAL ANALOGS & PERFORMANCE
    # ==========================================================================
    with t2:
        analog_peaks = {
            "2000–2002 Dot-Com": ("2000-09-01", "#3b82f6"),
            "2007–2009 GFC":     ("2007-10-09", "#f59e0b"),
            "2022 Rate Shock":   ("2022-01-03", "#a855f7"),
            "1929–1932 Crash":   ("1929-09-03", "#ef4444"),
        }

        b1, b2 = st.columns([2.2, 1.0])
        with b1:
            bt_crises = st.multiselect("Bear Markets", list(analog_peaks.keys()),
                                       default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"])
        with b2:
            bt_days = st.slider("Trading Days From Peak", 120, 600, 350, 20)

        score_meta = [
            ("Sig_Bear_Top",    "🔴 Bear Rally Top",  "Short",        "All Eras"),
            ("Sig_Oversold",    "🟡 Oversold (RSI2)", "5–10d Bounce", "All Eras"),
            ("Sig_Durable_Bot", "🟢 Durable Bottom",  "Long (20d+)",  "1999+"),
        ]
        rows = []
        for k, lbl, dr, era in score_meta:
            is_top = k == "Sig_Bear_Top"
            m5, m10, r20 = [], [], []
            for cn in bt_crises:
                sub = hist_df.loc[pd.Timestamp(analog_peaks[cn][0]):].head(bt_days)
                hits = sub[sub[k]]
                m5.extend(hits["MFE_5d_Short" if is_top else "MFE_5d_Long"].dropna().tolist())
                m10.extend(hits["MFE_10d_Short" if is_top else "MFE_10d_Long"].dropna().tolist())
                r20.extend(hits["Fwd_20d_Ret"].dropna().tolist())
            if m5:
                a5, a10, a20 = np.array(m5), np.array(m10), np.array(r20)
                w5  = (a5 <= -2.0).sum() if is_top else (a5 >= 2.0).sum()
                w10 = (a10 <= -3.0).sum() if is_top else (a10 >= 3.0).sum()
                w20 = (a20 <= -3.0).sum() if is_top else (a20 >= 3.0).sum()
                rows.append({
                    "Signal": lbl, "Horizon": dr, "Coverage": era, "Signals": len(a5),
                    "5d Best (≥2%)": f"{w5/len(a5)*100:.0f}% ({a5.mean():+.1f}%)",
                    "10d Best (≥3%)": f"{w10/len(a10)*100:.0f}% ({a10.mean():+.1f}%)",
                    "20d Close (≥3%)": f"{w20/len(a20)*100:.0f}% ({a20.mean():+.1f}%)" if len(a20) else "N/A",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        bt_view = st.radio("Chart Mode", ["Historical Signal Audit", "Bear Market Path Comparison"], horizontal=True)

        if bt_view == "Historical Signal Audit":
            audit_c = st.selectbox("Cycle", bt_crises if bt_crises else ["2000–2002 Dot-Com"])
            sub_a = hist_df.loc[pd.Timestamp(analog_peaks[audit_c][0]):].head(bt_days)
            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SPX"], name=audit_c, line=dict(color="white", width=1.8)))
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1, dash="dot")))
            for sk, sname, scol, ssym, ssz in sig_styles:
                hits = sub_a[sub_a[sk]]
                if len(hits) > 0:
                    is_top = sk == "Sig_Bear_Top"
                    htxt = [
                        f"<b>{sname}</b><br>{dt.strftime('%Y-%m-%d')} | SPX {r['SPX']:,.0f}<br>"
                        f"10d Best: {r['MFE_10d_Short' if is_top else 'MFE_10d_Long']:+.1f}% | 20d Close: {r['Fwd_20d_Ret']:+.1f}%"
                        for dt, r in hits.iterrows()
                    ]
                    fig_a.add_trace(go.Scatter(
                        x=hits.index, y=hits["SPX"], mode="markers", name=sname,
                        marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=1)),
                        hovertext=htxt, hoverinfo="text"
                    ))
            fig_a.update_layout(height=440, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_a, use_container_width=True, theme=None)
        else:
            anchor_dt = st.date_input("Current Cycle Peak Date", value=df["SPX"].tail(180).idxmax().date())
            curr_sl = hist_df.loc[pd.Timestamp(anchor_dt):].head(bt_days).copy()
            curr_sl["Rebased"] = (curr_sl["SPX"] / curr_sl["SPX"].iloc[0]) * 100.0 if len(curr_sl) else np.nan
            curr_sl["Day"] = np.arange(len(curr_sl))

            fig_ov = go.Figure()
            m_rows = []
            for cn in bt_crises:
                p_dt, col = analog_peaks[cn]
                hsl = hist_df.loc[pd.Timestamp(p_dt):].head(bt_days).copy()
                if len(hsl) > 5:
                    hsl["Rebased"] = (hsl["SPX"] / hsl["SPX"].iloc[0]) * 100.0
                    hsl["Day"] = np.arange(len(hsl))
                    fig_ov.add_trace(go.Scatter(x=hsl["Day"], y=hsl["Rebased"], mode="lines", name=cn, line=dict(color=col, width=2)))
                    ov = min(len(curr_sl), len(hsl))
                    if ov >= 5:
                        corr = np.corrcoef(curr_sl["Rebased"].values[:ov], hsl["Rebased"].values[:ov])[0, 1]
                        fwd_i = min(ov - 1 + 20, len(hsl) - 1)
                        m_rows.append({
                            "Cycle": cn, "Day": ov - 1,
                            "Current DD": f"{curr_sl['Rebased'].values[-1]-100:+.1f}%",
                            "Analog DD": f"{hsl['Rebased'].values[ov-1]-100:+.1f}%",
                            "Correlation": f"{corr:.2f}",
                            "Analog Next 20d": f"{(hsl['Rebased'].values[fwd_i]/hsl['Rebased'].values[ov-1]-1)*100:+.1f}%"
                        })
            if len(curr_sl) > 0:
                fig_ov.add_trace(go.Scatter(x=curr_sl["Day"], y=curr_sl["Rebased"], mode="lines", name="Current S&P 500", line=dict(color="#10b981", width=3.5)))
            fig_ov.add_hline(y=100, line_dash="dot", line_color="gray")
            fig_ov.update_layout(height=420, template="plotly_dark", xaxis_title="Trading Days Since Peak", yaxis_title="Rebased S&P 500 (Peak = 100)",
                                 margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_ov, use_container_width=True, theme=None)
            if m_rows:
                st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 3: PEAK VIX (>48) — 100% AUTOMATED BINARY CALL
    # ==========================================================================
    with t3:
        avail_feeds = sum([pd.notna(term_spread), pd.notna(vix9d_rat), pd.notna(vvix_val), pd.notna(rv10_val), tape is not None])
        render_binary_hero(
            "Same-Day Peak VIX (>48) Call",
            vix_verdict, vix_conf, vix_band, vix_action,
            f"Archetype: {archetype} | Live Feeds Active: {avail_feeds}/5 | Intraday Tape: {tape['timestamp'] if tape else 'EOD Fallback'}",
            veto_msg=vix_veto_msg
        )

        tape_hi_str = f"VIX {tape['vix_off_hi_pct']:.1f}% off intraday high ({tape['vix_day_hi']:.1f})" if tape else "Unavailable"
        vix_table = pd.DataFrame([
            {"Factor": "Crisis Gate: Spot VIX ≥ 48", "Status": "✅" if above_48 else "⬜", "Live Reading": f"{spot_vix:.2f}"},
            {"Factor": "Term Structure Dislocation (VIX − VIX3M ≥ 15 or Ratio ≥ 1.25)", "Status": "✅" if air_pocket_hit else "⬜", "Live Reading": f"{term_spread:+.1f} pts | Ratio {vix3m_rat:.2f}" if pd.notna(term_spread) else "N/A"},
            {"Factor": "Near-Term Panic (VIX9D / VIX ≥ 1.20)", "Status": "✅" if vix9d_hit else "⬜", "Live Reading": f"{vix9d_rat:.3f}" if pd.notna(vix9d_rat) else "N/A"},
            {"Factor": "Vol-of-Vol Climax (VVIX ≥ 140) & Realized Vol Saturation", "Status": "✅" if (vvix_hit and rv_sat_hit) else "⬜", "Live Reading": f"VVIX {vvix_val:.1f} | RV10 {rv10_val:.1f}"},
            {"Factor": "Intraday Exhaustion (15m SPX/VIX Divergence & ≥5% Fade)", "Status": "✅" if (tape_div_hit or tape_fade_hit) else "⬜", "Live Reading": f"{'Divergence Active' if tape_div_hit else 'No Div'} | {tape_hi_str}"},
            {"Factor": "Plumbing Veto (TLT & HYG Both < -1% or MOVE ≥ 155)", "Status": "⛔" if vix_veto_msg else "✅", "Live Reading": f"TLT {tlt_chg:+.1f}% | HYG {hyg_chg:+.1f}% | MOVE {move_val:.1f}"},
        ])
        st.dataframe(vix_table, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: GOLD SECULAR BOTTOM — 100% AUTOMATED BINARY CALL
    # ==========================================================================
    with t4:
        # 1. Real Yield or 2Y Rate Plunge (+20%)
        tips_60_hi = df["DFII10"].tail(60).max()
        tips_roll  = pd.notna(last["DFII10"]) and (last["DFII10"] < last["TIPS_SMA20"] or last["DFII10"] < last["TIPS_SMA50"]) and (tips_60_hi - last["DFII10"] >= 0.15)
        dgs2_drop  = (df["DGS2"].tail(20).max() - last["DGS2"]) * 100.0 if pd.notna(last["DGS2"]) else 0.0
        gp_rates   = tips_roll or (dgs2_drop >= 35.0)

        # 2. Automated Fed Liquidity / Policy Pivot Proxy (+20%)
        walcl_4w_b = (last["WALCL"] - df["WALCL"].iloc[-21]) / 1000.0 if pd.notna(last["WALCL"]) and len(df) > 21 else 0.0
        cut_spread = (last["DFF"] - last["DGS2"]) * 100.0 if pd.notna(last["DFF"]) and pd.notna(last["DGS2"]) else 0.0
        dff_drop   = (df["DFF"].tail(30).max() - last["DFF"]) * 100.0 if pd.notna(last["DFF"]) else 0.0
        gp_policy  = (walcl_4w_b >= 40.0) or (cut_spread >= 50.0) or (dff_drop >= 25.0)

        # 3. Cross-Asset Divergence vs SPX (+15%)
        gold_10d = (last["GOLD"] / df["GOLD"].iloc[-11] - 1) * 100.0
        spx_10d  = (last["SPX"] / df["SPX"].iloc[-11] - 1) * 100.0
        dxy_10d  = (last["DXY"] / df["DXY"].iloc[-11] - 1) * 100.0
        gp_xasset = (last["SPX"] < last["SMA50"]) and ((last["GOLD"] > df["GOLD"].tail(20).min() * 1.02) or (gold_10d > spx_10d + 2.0))

        # 4. Rolling 5–10d DXY Decoupling (+15%)
        gold_hl_10  = df["GOLD"].tail(5).min() > df["GOLD"].iloc[-15:-5].min()
        dxy_nh_10   = df["DXY"].tail(5).max() >= df["DXY"].tail(15).max() * 0.998
        gp_decouple = ((dxy_10d > 0.3) and (gold_10d >= 0.0)) or (gold_hl_10 and dxy_nh_10)

        # 5. Metals Internals (+10%)
        gsr_roll     = (df["GSR"].tail(20).max() >= 85.0) and (last["GSR"] < last["GSR_SMA5"])
        gdx_firm     = (last["GDX_GLD"] > last["GDX_GLD_5"]) or (df["GDX_GLD"].tail(5).min() > df["GDX_GLD"].iloc[-15:-5].min())
        gp_internals = gsr_roll and gdx_firm

        # 6. Peak VIX (>48) Margin-Call Bridge (+20%)
        vix_40_cool   = (df["VIX"].tail(10).max() >= 40.0) and (last["VIX"] < last["VIX_SMA5"]) and (last["GOLD"] > df["GOLD"].tail(10).min())
        gp_vix_bridge = peak_vix_yes or vix_40_cool

        # Automated Forced-Flush / Hawkish Shock Veto
        gold_flush_veto = (last["GOLD_CHG"] <= -3.0) and ((last["TIPS_CHG_BP"] >= 10.0) or (last["DXY_CHG"] >= 1.0))

        raw_gold_conf = (
            (20 if gp_rates else 0) +
            (20 if gp_policy else 0) +
            (15 if gp_xasset else 0) +
            (15 if gp_decouple else 0) +
            (10 if gp_internals else 0) +
            (20 if gp_vix_bridge else 0)
        )
        gold_conf = min(max(0, raw_gold_conf - 20), 65) if gold_flush_veto else min(100, raw_gold_conf)

        if gold_flush_veto:
            g_verd, g_band = "NO", "VETOED (Active Liquidation / Rate Shock)"
            g_act = "Wait for forced-selling flush and real-yield spike to settle before deploying."
        elif gold_conf >= 85:
            g_verd, g_band = "YES", "HIGH CONFIDENCE SECULAR BOTTOM"
            g_act = "Liquidation exhausted with macro, liquidity, and metals internals aligned."
        elif gold_conf >= 70:
            g_verd, g_band = "YES", "MODERATE CONFIDENCE BOTTOM"
            g_act = "Core bottom criteria met. Favor staged accumulation."
        elif gold_conf >= 50:
            g_verd, g_band = "NO", "ARMED / WATCHING"
            g_act = "Divergences building beneath the surface; awaiting final yield or liquidation turn."
        else:
            g_verd, g_band = "NO", "EARLY / NOT READY"
            g_act = "Macro headwinds or forced-selling risk still dominant."

        gold_above_200 = last["GOLD"] > last["GOLD_SMA200"]
        trend_str = f"Above 200-DMA (${last['GOLD_SMA200']:,.0f})" if gold_above_200 else f"Below 200-DMA (${last['GOLD_SMA200']:,.0f})"
        render_binary_hero(
            "Gold Secular Bottom Call",
            g_verd, gold_conf, g_band, g_act,
            f"Trend Context: {trend_str} | Fed Balance Sheet 4w Δ: {walcl_4w_b:+.0f}B | 2Y vs Fed Funds: {-cut_spread:+.0f} bps",
            veto_msg=f"Gold {last['GOLD_CHG']:+.1f}% flush on rate/USD shock" if gold_flush_veto else None
        )

        gold_tbl = pd.DataFrame([
            {"Pillar": "Real Yield or 2Y Treasury Plunge (+20%)", "Status": "✅" if gp_rates else "⬜", "Live Reading": f"10Y TIPS {last['DFII10']:.2f}% (20D {last['TIPS_SMA20']:.2f}%) | 2Y Drop: {dgs2_drop:.0f} bps"},
            {"Pillar": "Fed Balance Sheet / Rate-Cut Pricing (+20%)", "Status": "✅" if gp_policy else "⬜", "Live Reading": f"WALCL 4w: {walcl_4w_b:+.0f}B | DFF − 2Y: {cut_spread:+.0f} bps"},
            {"Pillar": "Cross-Asset Divergence vs S&P 500 (+15%)", "Status": "✅" if gp_xasset else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% vs SPX {spx_10d:+.1f}%"},
            {"Pillar": "Rolling 10d Dollar Decoupling (+15%)", "Status": "✅" if gp_decouple else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% while DXY {dxy_10d:+.1f}%"},
            {"Pillar": "Gold/Silver Ratio Rollover & Miners (+10%)", "Status": "✅" if gp_internals else "⬜", "Live Reading": f"GSR {last['GSR']:.1f} (5D {last['GSR_SMA5']:.1f}) | GDX/GLD {'Firm' if gdx_firm else 'Weak'}"},
            {"Pillar": "Peak VIX (>48) Margin-Call Bridge (+20%)", "Status": "✅" if gp_vix_bridge else "⬜", "Live Reading": f"Peak VIX Call: {'YES' if peak_vix_yes else 'NO'} | 10d Max VIX {df['VIX'].tail(10).max():.1f}"},
        ])
        st.dataframe(gold_tbl, use_container_width=True, hide_index=True)

render_dashboard()
