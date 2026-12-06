import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Bottom Timing Engine", layout="wide")

# --- HELPER: SAFE SERIES EXTRACTION (handles yfinance MultiIndex changes) ---
def extract_series(df_or_s, col_name=None):
    if isinstance(df_or_s, pd.Series):
        return df_or_s.dropna()
    if col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        return s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    return df_or_s.iloc[:, 0].dropna()

# --- 1. LIVE DATA LOADER (15-min cache) ---
@st.cache_data(ttl=900)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX",
        "^MOVE", "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    df = pd.DataFrame(index=close_df.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD", "HYG": "HYG"
    }
    for k, v in col_map.items():
        if k in close_df.columns:
            df[v] = extract_series(close_df, k)

    # SPX High/Low for 14-Day ATR
    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC")
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC")
    else:
        df["SPX_H"] = df["SPX"]
        df["SPX_L"] = df["SPX"]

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

    # Moving Averages
    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["SMA50"]  = df["SPX"].rolling(50).mean()
    df["SMA200"] = df["SPX"].rolling(200).mean()

    # 14-Day ATR
    prev_c = df["SPX"].shift(1)
    tr = pd.concat([
        df["SPX_H"] - df["SPX_L"],
        (df["SPX_H"] - prev_c).abs(),
        (df["SPX_L"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    # 14-Day RSI
    delta = df["SPX"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    # Volatility & Macro Moving Averages
    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]

    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["HY_SMA20"]    = df["BAMLH0A0HYM2"].rolling(20).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()

    return df

# --- 2. HISTORICAL ANALOG LOADER (24-hr cache) ---
@st.cache_data(ttl=86400)
def load_historical_spx():
    hist = yf.download("^GSPC", start="1929-08-01", auto_adjust=False, progress=False)
    s = extract_series(hist, "Close")
    s.index = pd.to_datetime(s.index)
    return s

df = load_live_data()
hist_spx = load_historical_spx()

# --- 3. SIDEBAR: CONTROLS, OVERRIDES & WHAT-IF SIMULATOR ---
st.sidebar.title("Live Controls & Overrides")
if st.sidebar.button("Force Refresh Live Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### Breadth & Futures Inputs")
st.sidebar.caption("Enter from TradingView (`S5FI`, `NYLO`, `VX1`):")
spx_above_50 = st.sidebar.slider("% SPX > 50-DMA (INDEX:S5FI)", 0.0, 100.0, 35.0, 0.5)
nylo_improving = st.sidebar.checkbox("NYSE 52W Lows Making Lower High (NYLO)", value=False)
vx1_price = st.sidebar.number_input("Front-Month VIX Future (VX1)", value=float(round(df["VIX"].iloc[-1], 2)), step=0.25)
credit_freezing = st.sidebar.checkbox("Funding / Repo Freeze Active (Veto Buys)", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("### What-If Scenario Simulator")
sim_on = st.sidebar.checkbox("Enable What-If Simulator", value=False)
sim_spx_pct = st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_on)
sim_vix_val = st.sidebar.slider("Simulated Spot VIX", 10.0, 80.0, float(round(df["VIX"].iloc[-1], 1)), 0.5, disabled=not sim_on)

# Apply What-If overrides to a working copy of the latest row
last = df.iloc[-1].copy()
prev = df.iloc[-2].copy()
if sim_on:
    last["SPX"] = last["SPX"] * (1 + sim_spx_pct / 100.0)
    last["VIX"] = sim_vix_val
    last["VIX_Ratio"] = last["VIX"] / last["VIX3M"]
    last["RSI14"] = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5, 95)

# --- 4. SIGNAL & PROXIMITY CALCULATIONS ---
# Automated Macro Regime Stress Detection
credit_stress = last["BAMLH0A0HYM2"] > last["HY_SMA20"]
rate_stress   = (last["DFII10"] > last["TIPS_SMA20"]) or (last["DXY"] > last["DXY_SMA20"])
macro_headwind = credit_stress or rate_stress
active_regime = (
    "Dual Credit + Rate Stress" if (credit_stress and rate_stress) else
    "Corporate Credit Stress (HY OAS > 20D)" if credit_stress else
    "Rate / Dollar Shock (TIPS or DXY > 20D)" if rate_stress else
    "Orderly / Macro Tailwind"
)

# Bottom Combo A (Tactical Swing — ~83% Hit Rate)
b_a1 = spx_above_50 < 10.0
vix_inv_10d = (df["VIX_Ratio"].tail(10).max() >= 1.0) or (last["VIX_Ratio"] >= 1.0)
vix_recross = vix_inv_10d and (last["VIX_Ratio"] < 1.0)
b_a2 = vix_recross or (prev["VIX"] > prev["VIX_BB_UP"] and last["VIX"] <= last["VIX_BB_UP"])
b_a3 = (last["SPX"] > last["SMA5"]) and (prev["SPX"] <= prev["SMA5"])
b_a4 = not credit_freezing
combo_a_score = int(round(sum([b_a1, b_a2, b_a3, b_a4]) / 4 * 100))
combo_a = all([b_a1, b_a2, b_a3, b_a4])

# Bottom Combo C (Generational Bottom — 100% 3/3)
b_c1 = last["SPX"] <= df["SPX"].tail(61).iloc[:-1].min()
b_c2 = last["VIX"] < (df["VIX"].tail(60).max() * 0.92)
b_c3 = nylo_improving
combo_c_score = int(round(sum([b_c1, b_c2, b_c3]) / 3 * 100))
combo_c = all([b_c1, b_c2, b_c3])

# Top Combo 1 (Institutional Ceiling — ~86% Hit Rate) — Fixed 5-day MA tag lookback
t1_c1 = (last["SMA200"] < df["SMA200"].iloc[-20]) or (last["SMA50"] < df["SMA50"].iloc[-10])
recent_5 = df.tail(5)
tagged_50  = ((recent_5["SPX"] - recent_5["SMA50"]).abs() / recent_5["SMA50"] < 0.015).any()
tagged_200 = ((recent_5["SPX"] - recent_5["SMA200"]).abs() / recent_5["SMA200"] < 0.015).any()
t1_c2 = tagged_50 or tagged_200
t1_c3 = 55.0 <= last["RSI14"] <= 68.0
t1_c4 = (last["SPX"] < last["SMA5"]) and (prev["SPX"] >= prev["SMA5"])
top_1_score = int(round(sum([t1_c1, t1_c2, t1_c3, t1_c4]) / 4 * 100))
top_1 = all([t1_c1, t1_c2, t1_c3, t1_c4])

# Top Combo 2 (Crash-Bounce Short — ~82% Hit Rate)
t2_c1 = t1_c1
t2_c2 = t1_c2
t2_c3 = (last["VIX"] <= last["VIX_BB_DN"]) or (last["VIX"] < last["VIX_SMA20"] * 0.85)
top_2_score = int(round(sum([t2_c1, t2_c2, t2_c3]) / 3 * 100))
top_2 = all([t2_c1, t2_c2, t2_c3])

# Top Combo 3 (Macro-Filtered High-Conviction Short — ~95% Hit Rate)
top_3_score = int(round((sum([t1_c1, t1_c2, t1_c3, t1_c4, macro_headwind]) / 5) * 100))
top_3 = top_1 and macro_headwind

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

# ================= TAB 1: EQUITY TOP & BOTTOM + LIVE ANALOGS =================
with t1:
    # Master Verdict Banner
    scores = {
        "Bottom Combo A (Tactical Swing)": combo_a_score,
        "Bottom Combo C (Generational)": combo_c_score,
        "Top Combo 1 (Institutional Ceiling)": top_1_score,
        "Top Combo 2 (Crash-Bounce Short)": top_2_score,
        "Top Combo 3 (Macro-Filtered Short)": top_3_score,
    }
    closest_name = max(scores, key=scores.get)
    closest_val = scores[closest_name]

    if combo_c:
        st.success(f"🟢 **STANCE: GENERATIONAL BOTTOM TRIGGERED (Combo C)** — 100% Historical Hit Rate (3/3). Deploy core long tranches.")
    elif combo_a:
        st.success(f"🟢 **STANCE: TACTICAL SWING BUY TRIGGERED (Combo A)** — ~83% Hit Rate. 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}** | Target (50-DMA): **{last['SMA50']:,.1f}**")
    elif top_3:
        st.error(f"🔴 **STANCE: HIGH-CONVICTION BEAR RALLY TOP (Top Combo 3)** — ~95% Hit Rate. 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}** | Macro Filter: {active_regime}")
    elif top_1 or top_2:
        st.warning(f"🟠 **STANCE: BEAR RALLY TOP TRIGGERED ({'Combo 1' if top_1 else 'Combo 2'})** — 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
    else:
        st.info(f"⚪ **STANCE: NEUTRAL / CHOP (No Active Trigger)** — Closest Setup: **{closest_name} ({closest_val}% Ready)** | Active Macro Filter: **{active_regime}**")

    # Helper to render clean checklist cards
    def chk(flag, text):
        return f"{'✅' if flag else '⬜'} {text}"

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Bottom-Calling Combos")

        st.markdown(f"**Combo A: Tactical Swing (~83% Hit Rate)** — `{combo_a_score}% Ready`")
        st.progress(combo_a_score / 100)
        dist_5dma = last["SMA5"] - last["SPX"]
        st.markdown("\n".join([
            chk(b_a1, f"Breadth Washout (<10%): **{spx_above_50:.1f}%**"),
            chk(b_a2, f"VIX Cooling / Re-Cross (<1.0 or inside Upper BB): **{last['VIX_Ratio']:.3f}**"),
            chk(b_a3, f"SPX Reclaims 5-DMA ({last['SMA5']:,.1f}): **{'Above' if last['SPX']>last['SMA5'] else f'Needs +{dist_5dma:,.1f} pts'}**"),
            chk(b_a4, f"No Funding/Repo Freeze Veto: **{'Clear' if b_a4 else 'VETOED'}**"),
        ]))

        st.markdown("---")
        st.markdown(f"**Combo C: Generational Bottom (100% — 3/3)** — `{combo_c_score}% Ready`")
        st.progress(combo_c_score / 100)
        low_60 = df["SPX"].tail(61).iloc[:-1].min()
        st.markdown("\n".join([
            chk(b_c1, f"SPX 60-Day Lower Low (below {low_60:,.1f}): **{last['SPX']:,.1f}**"),
            chk(b_c2, f"VIX Lower High (<92% of 60d max {df['VIX'].tail(60).max():.1f}): **{last['VIX']:.1f}**"),
            chk(b_c3, f"NYSE 52W Lows Improving (NYLO): **{'Yes' if b_c3 else 'No'}**"),
        ]))

    with col_r:
        st.subheader("Top-Calling Combos (Bear Rallies)")

        st.markdown(f"**Top Combo 1 & 3: Institutional Ceiling (~86% / ~95% Macro-Filtered)** — `{top_1_score}%` / `{top_3_score}%`")
        st.progress(top_3_score / 100)
        st.markdown("\n".join([
            chk(t1_c1, f"Declining 50/200-DMA Trend: **{'Declining' if t1_c1 else 'Rising'}**"),
            chk(t1_c2, f"Tagged 50-DMA ({last['SMA50']:,.0f}) or 200-DMA ({last['SMA200']:,.0f}) in last 5d"),
            chk(t1_c3, f"14-Day RSI in Bear Ceiling (55–68): **{last['RSI14']:.1f}**"),
            chk(t1_c4, f"Closed Back Below 5-DMA ({last['SMA5']:,.1f})"),
            chk(macro_headwind, f"Macro Filter Stressing (Combo 3): **{active_regime}**"),
        ]))

        st.markdown("---")
        st.markdown(f"**Top Combo 2: Crash-Bounce Short (~82% Hit Rate)** — `{top_2_score}% Ready`")
        st.progress(top_2_score / 100)
        st.markdown("\n".join([
            chk(t2_c1 and t2_c2, "Declining MA + Tagged within 5 trading days"),
            chk(t2_c3, f"VIX Compressed (<Lower BB {last['VIX_BB_DN']:.1f} or >15% below 20D): **{last['VIX']:.1f}**"),
        ]))

    # Volatility-Adjusted Risk Levels (2x ATR)
    st.markdown("---")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("14-Day ATR (Volatility)", f"{last['ATR14']:.1f} pts", f"{last['ATR14']/last['SPX']*100:.2f}% daily")
    r2.metric("Long Stop (SPX - 2x ATR)", f"{last['SPX'] - 2*last['ATR14']:,.1f}")
    r3.metric("Short Stop (SPX + 2x ATR)", f"{last['SPX'] + 2*last['ATR14']:,.1f}")
    r4.metric("Distance to 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.2f}%", f"200D: {last['SMA200']:,.1f}")

    # --- LIVE INTERACTIVE HISTORICAL ANALOG ENGINE ---
    st.markdown("---")
    st.subheader("Live Bear-Market Analog Overlay (1929 vs. 2000 vs. 2008 vs. 2022 vs. Present)")

    # Auto-detect recent 180-day peak as default anchor
    recent_peak_date = df["SPX"].tail(180).idxmax().date()
    a_col1, a_col2, a_col3 = st.columns([1.2, 1.2, 2.6])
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

    analog_peaks = {
        "1929–1932 Crash":  ("1929-09-03", "#ef4444"),
        "2000–2002 Dot-Com": ("2000-03-24", "#3b82f6"),
        "2007–2009 GFC":    ("2007-10-09", "#f59e0b"),
        "2022 Rate Shock":  ("2022-01-03", "#a855f7"),
    }

    # Current path rebased to 100
    curr_slice = df["SPX"].loc[pd.Timestamp(anchor_date):].head(horizon_days)
    if len(curr_slice) > 0:
        curr_rebased = (curr_slice / curr_slice.iloc[0]) * 100.0
        curr_days = np.arange(len(curr_rebased))
    else:
        curr_rebased = pd.Series(dtype=float)
        curr_days = np.array([])

    fig_analog = go.Figure()
    match_rows = []

    for name in selected_analogs:
        p_date, color = analog_peaks[name]
        h_slice = hist_spx.loc[pd.Timestamp(p_date):].head(horizon_days)
        if len(h_slice) > 5:
            h_rebased = (h_slice / h_slice.iloc[0]) * 100.0
            h_days = np.arange(len(h_rebased))
            fig_analog.add_trace(go.Scatter(
                x=h_days, y=h_rebased.values, mode="lines", name=name,
                line=dict(color=color, width=1.8), opacity=0.75,
                customdata=h_slice.index.strftime("%Y-%m-%d"),
                hovertemplate=f"<b>{name}</b><br>Day %{{x}} (%{{customdata}})<br>Rebased: %{{y:.1f}}<extra></extra>"
            ))

            # Analog Match Metrics
            overlap = min(len(curr_rebased), len(h_rebased))
            if overlap >= 5:
                corr = np.corrcoef(curr_rebased.values[:overlap], h_rebased.values[:overlap])[0, 1]
                hist_dd_at_day = h_rebased.values[overlap - 1] - 100.0
                curr_dd = curr_rebased.values[-1] - 100.0
                # Next 20-day forward move in that historical crisis
                fwd_idx = min(overlap - 1 + 20, len(h_rebased) - 1)
                hist_fwd_20d = (h_rebased.values[fwd_idx] / h_rebased.values[overlap - 1] - 1) * 100.0
                match_rows.append({
                    "Historical Crisis": name,
                    "Current Day": overlap - 1,
                    "2026 Drawdown": f"{curr_dd:+.1f}%",
                    "Analog Drawdown (Same Day)": f"{hist_dd_at_day:+.1f}%",
                    "Path Correlation": f"{corr:.2f}",
                    "Historical Next 20d Move": f"{hist_fwd_20d:+.1f}%"
                })

    if len(curr_rebased) > 0:
        fig_analog.add_trace(go.Scatter(
            x=curr_days, y=curr_rebased.values, mode="lines", name="2026 Live SPX",
            line=dict(color="#22c55e", width=3.2),
            customdata=curr_slice.index.strftime("%Y-%m-%d"),
            hovertemplate="<b>2026 Live SPX</b><br>Day %{x} (%{customdata})<br>Rebased: %{y:.1f}<extra></extra>"
        ))

    fig_analog.add_hline(y=100, line_dash="dot", line_color="gray")
    fig_analog.update_layout(
        height=440, template="plotly_dark",
        xaxis_title="Trading Days Since Cycle Peak (Day 0 = Peak)",
        yaxis_title="Rebased S&P 500 (Peak = 100)",
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_analog, use_container_width=True)

    if match_rows:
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
    st.plotly_chart(fig, use_container_width=True)
