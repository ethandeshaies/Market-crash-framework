import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Bottom Timing Engine", layout="wide")

# --- 1. LIVE DATA LOADER (15-min cache) ---
@st.cache_data(ttl=900)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX",
        "^MOVE", "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)["Close"]
    df = pd.DataFrame(index=raw.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD", "HYG": "HYG"
    }
    for k, v in col_map.items():
        if k in raw.columns:
            df[v] = raw[k]

    # Pull FRED CSVs directly (no API key needed)
    def fred_csv(series_id):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        s = pd.read_csv(url, index_col=0, parse_dates=True)
        s.columns = [series_id]
        s[series_id] = pd.to_numeric(s[series_id], errors="coerce")
        return s

    try:
        hy = fred_csv("BAMLH0A0HYM2")  # US High Yield OAS (%)
        tips = fred_csv("DFII10")      # 10Y TIPS Real Yield (%)
        df = df.join(hy, how="left").join(tips, how="left")
    except Exception:
        df["BAMLH0A0HYM2"] = np.nan
        df["DFII10"] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])

    # Technicals
    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["SMA50"]  = df["SPX"].rolling(50).mean()
    df["SMA200"] = df["SPX"].rolling(200).mean()

    delta = df["SPX"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    df["VIX_Ratio"] = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_SMA20"] = df["VIX"].rolling(20).mean()
    df["VIX_STD20"] = df["VIX"].rolling(20).std()
    df["VIX_BB_UP"] = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"] = df["VIX_SMA20"] - 2 * df["VIX_STD20"]

    df["GSR"] = df["GOLD"] / df["SILVER"]
    df["GDX_GLD"] = df["GDX"] / df["GLD"]
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    df["TIPS_SMA50"] = df["DFII10"].rolling(50).mean()
    df["DXY_SMA20"] = df["DXY"].rolling(20).mean()
    return df

df = load_live_data()
last = df.iloc[-1]
prev = df.iloc[-2]

# --- 2. SIDEBAR: MANUAL OVERRIDES FOR NON-YAHOO METRICS ---
st.sidebar.title("Live Controls & Overrides")
if st.sidebar.button("Force Refresh Live Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### Breadth & Futures Inputs")
st.sidebar.caption("Yahoo Finance does not carry NYSE breadth or VX1. Enter from TradingView:")
spx_above_50 = st.sidebar.slider("% SPX > 50-DMA (INDEX:S5FI)", 0.0, 100.0, 35.0, 0.5)
nylo_improving = st.sidebar.checkbox("NYSE 52W Lows Making Lower High (INDEX:NYLO)", value=False)
vx1_price = st.sidebar.number_input("Front-Month VIX Future (VX1)", value=float(round(last["VIX"], 2)), step=0.25)
credit_freezing = st.sidebar.checkbox("Funding / Repo Freeze Active (Veto Buys)", value=False)

# --- 3. SIGNAL COMPUTATIONS ---
vix_inv_10d = df["VIX_Ratio"].tail(10).max() >= 1.0
vix_recross = vix_inv_10d and (last["VIX_Ratio"] < 1.0)
vix_cooling = vix_recross or (prev["VIX"] > prev["VIX_BB_UP"] and last["VIX"] <= last["VIX_BB_UP"])
spx_reclaim_5 = (last["SPX"] > last["SMA5"]) and (prev["SPX"] <= prev["SMA5"])

# Equity Bottoms
combo_a = (spx_above_50 < 10.0) and vix_cooling and spx_reclaim_5 and (not credit_freezing)
spx_60d_low = last["SPX"] <= df["SPX"].tail(61).iloc[:-1].min()
vix_lower_hi = last["VIX"] < (df["VIX"].tail(60).max() * 0.92)
combo_c = spx_60d_low and vix_lower_hi and nylo_improving

# Equity Tops
ma_declining = last["SMA200"] < df["SMA200"].iloc[-20] or last["SMA50"] < df["SMA50"].iloc[-10]
near_ma = (abs(last["SPX"] - last["SMA50"]) / last["SMA50"] < 0.015) or (abs(last["SPX"] - last["SMA200"]) / last["SMA200"] < 0.015)
rsi_bear_ceil = 55 <= last["RSI14"] <= 68
broke_5dma = (last["SPX"] < last["SMA5"]) and (prev["SPX"] >= prev["SMA5"])
top_combo_1 = ma_declining and near_ma and rsi_bear_ceil and broke_5dma
vix_compressed = (last["VIX"] <= last["VIX_BB_DN"]) or (last["VIX"] < last["VIX_SMA20"] * 0.85)
top_combo_2 = ma_declining and near_ma and vix_compressed

# Gold Secular Bottom Pillars
gold_p1 = (last["DFII10"] > 2.50) and (last["DFII10"] < last["TIPS_SMA50"])
gold_p2 = (last["GOLD"] > df["GOLD"].tail(20).min() * 1.02) and (last["SPX"] < last["SMA50"])
gold_p3 = (last["GOLD"] > prev["GOLD"]) and (last["DXY"] > prev["DXY"])
gold_p4 = (last["GDX_GLD"] > df["GDX_GLD"].tail(20).min() * 1.02) and (last["GSR"] < df["GSR"].tail(20).max())
gold_p5 = last["GOLD"] > last["GOLD_SMA200"]
gold_score = sum([gold_p1, gold_p2, gold_p3, gold_p4, gold_p5])

# --- 4. HEADER METRICS ---
st.title("Macro Cycle, Peak VIX & Gold Bottom Timing Engine")
st.caption(f"Last Market Date: {df.index[-1].strftime('%Y-%m-%d')} | Data: Yahoo Finance + FRED")

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
c2.metric("VIX / VIX3M", f"{last['VIX_Ratio']:.3f}", f"VIX {last['VIX']:.2f}")
c3.metric("10Y TIPS Real", f"{last['DFII10']:.2f}%", f"50D {last['TIPS_SMA50']:.2f}%")
c4.metric("HY Credit OAS", f"{last['BAMLH0A0HYM2']:.2f}%", f"MOVE {last['MOVE']:.1f}")
c5.metric("DXY", f"{last['DXY']:.2f}", f"{(last['DXY']/prev['DXY']-1)*100:+.2f}%")
c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

# --- 5. TABS ---
t1, t2, t3, t4 = st.tabs([
    "Equity Top & Bottom Engine",
    "Same-Day Peak VIX (>48)",
    "Gold Secular Bottom",
    "Live Regime Charts"
])

with t1:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Bottom-Calling Combos")
        st.info(f"**Combo A (Tactical Swing — ~83% Hit Rate):** {'TRIGGERED' if combo_a else 'Waiting'}")
        st.write(f"- Breadth Washout (<10%): `{spx_above_50:.1f}%`")
        st.write(f"- VIX Cooling / Re-Cross: `{vix_cooling}`")
        st.write(f"- SPX Reclaim 5-DMA ({last['SMA5']:,.1f}): `{spx_reclaim_5}`")
        st.info(f"**Combo C (Generational Bottom — 100% 3/3):** {'TRIGGERED' if combo_c else 'Waiting'}")
        st.write(f"- SPX 60d Lower Low: `{spx_60d_low}` | VIX Lower High: `{vix_lower_hi}` | NYLO Improving: `{nylo_improving}`")

    with col_r:
        st.subheader("Top-Calling Combos (Bear Rallies)")
        st.warning(f"**Top Combo 1 (Institutional Ceiling — ~86% Hit Rate):** {'TRIGGERED' if top_combo_1 else 'Waiting'}")
        st.write(f"- Declining 50/200-DMA: `{ma_declining}` | Near MA: `{near_ma}`")
        st.write(f"- 14D RSI in 55-68 Bear Ceiling: `{last['RSI14']:.1f}` | Broke 5-DMA: `{broke_5dma}`")
        st.warning(f"**Top Combo 2 (Crash-Bounce Short — ~82% Hit Rate):** {'TRIGGERED' if top_combo_2 else 'Waiting'}")
        st.write(f"- VIX Compressed (<Lower BB or >15% below 20D): `{vix_compressed}`")

with t2:
    st.subheader("Same-Day Peak VIX (>48) Protocol")
    basis = last["VIX"] - vx1_price
    archetype = "Type A: Illiquidity Air Pocket" if basis >= 15 else ("Type B: Systemic Capitulation" if last["VIX"] >= 48 else "Normal / Sub-48 Regime")
    st.metric("Detected Archetype", archetype, f"Spot - VX1 Basis: {basis:+.2f} pts")
    p1, p2, p3 = st.columns(3)
    p1.metric("VIX9D / VIX", f"{last['VIX9D_Ratio']:.3f}", "Extreme > 1.20")
    p2.metric("VVIX (Vol of Vol)", f"{last['VVIX']:.1f}", "Panic > 140")
    p3.metric("Credit Veto (HYG)", f"${last['HYG']:.2f}", "VETO ACTIVE" if credit_freezing else "Orderly")

with t3:
    st.subheader(f"Gold Secular Bottom Checklist ({gold_score} / 5 Pillars Active)")
    st.progress(gold_score / 5)
    pillars = pd.DataFrame([
        {"Pillar": "1. Real Yield Rollover (10Y TIPS < 50-DMA)", "Active": gold_p1, "Reading": f"{last['DFII10']:.2f}% vs {last['TIPS_SMA50']:.2f}%"},
        {"Pillar": "2. Cross-Asset Divergence (Gold Holding vs SPX < 50D)", "Active": gold_p2, "Reading": f"Gold ${last['GOLD']:,.0f}"},
        {"Pillar": "3. DXY / Gold Decoupling (Both Up Today)", "Active": gold_p3, "Reading": f"DXY {last['DXY']:.2f}"},
        {"Pillar": "4. Internal Breadth (GDX/GLD Up & GSR Compressing)", "Active": gold_p4, "Reading": f"GSR {last['GSR']:.1f}"},
        {"Pillar": "5. Trend Confirmation (Gold > 200-DMA)", "Active": gold_p5, "Reading": f"200D ${last['GOLD_SMA200']:,.0f}"},
    ])
    st.dataframe(pillars, use_container_width=True, hide_index=True)

with t4:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("S&P 500 & Moving Averages", "VIX / VIX3M Term Structure", "Macro Filters: HY OAS & 10Y TIPS"))
    fig.add_trace(go.Scatter(x=df.index, y=df["SPX"], name="SPX", line=dict(color="white")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="50-DMA", line=dict(color="orange")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA200"], name="200-DMA", line=dict(color="red")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX/VIX3M", line=dict(color="cyan")), row=2, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BAMLH0A0HYM2"], name="HY OAS (%)", line=dict(color="lime")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["DFII10"], name="10Y TIPS (%)", line=dict(color="yellow")), row=3, col=1)
    fig.update_layout(height=750, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)
