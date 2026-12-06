import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Market Crash Framework",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 1. CACHED DATA INGESTION (Safe MultiIndex Handling)
# ==============================================================================
@st.cache_data(ttl=3600)
def load_market_data():
    tickers = ["^GSPC", "^VIX", "^VIX3M", "GC=F"]
    raw = yf.download(tickers, start="1997-01-01", auto_adjust=False, progress=False)

    def get_col(field, ticker):
        if isinstance(raw.columns, pd.MultiIndex):
            return raw[field][ticker]
        return raw[field]

    df = pd.DataFrame({
        "SPX_Open": get_col("Open", "^GSPC"),
        "SPX": get_col("Close", "^GSPC"),
        "VIX": get_col("Close", "^VIX"),
        "VIX_High": get_col("High", "^VIX"),
        "VIX3M": get_col("Close", "^VIX3M"),
        "Gold": get_col("Close", "GC=F"),
    }).sort_index()

    # Core SPX & Trend Features
    df["SPX_ret"] = df["SPX"].pct_change() * 100
    df["SPX_overnight"] = (df["SPX_Open"] / df["SPX"].shift(1) - 1) * 100
    df["SPX_intraday"] = (df["SPX"] / df["SPX_Open"] - 1) * 100
    df["SPX_200DMA"] = df["SPX"].rolling(200).mean()
    df["In_Bear"] = df["SPX"] < df["SPX_200DMA"]
    df["SPX_bounce_20d"] = (df["SPX"] / df["SPX"].rolling(20).min() - 1) * 100
    df["Break_5d_Low"] = df["SPX"] < df["SPX"].shift(1).rolling(5).min()

    # Core VIX Microstructure Features
    df["RV20"] = df["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100
    df["VRP"] = df["VIX"] - df["RV20"]
    df["VIX_Ratio"] = df["VIX"] / df["VIX3M"]
    df["VIX_60MA"] = df["VIX"].rolling(60).mean()
    df["VIX_chg"] = df["VIX"].diff()
    df["VIX_wick_pct"] = (df["VIX"] / df["VIX_High"] - 1) * 100

    # --- FINALIZED SIGNALS ---
    # Bottom Tier 1: Rare / High-Conviction (Hybrid Peak Fade)
    arm_b1 = (df["VIX_Ratio"] >= 1.05) & (df["VRP"] >= 10.0)
    df["Sig_Bottom_T1"] = (arm_b1 & (df["VIX_wick_pct"] <= -5.0)) | (
        arm_b1.rolling(5).max().fillna(0).astype(bool) & (df["VIX_chg"] < 0)
    )

    # Bottom Tier 2: Frequent / Tactical Exhaustion
    arm_b2 = (df["VIX_Ratio"] >= 1.01) & (df["VRP"] >= 6.0)
    df["Sig_Bottom_T2"] = (arm_b2 & (df["VIX_wick_pct"] <= -3.0)) | (
        arm_b2.rolling(5).max().fillna(0).astype(bool) & (df["VIX_chg"] < 0)
    )

    # Soft Top / Profit-Take Alert (Contango + VIX Compression + 5d Low Break below 200DMA)
    arm_top = (
        df["In_Bear"]
        & (df["SPX_bounce_20d"] >= 5.0)
        & (df["VIX_Ratio"] <= 0.95)
        & (df["VIX"] <= 0.85 * df["VIX_60MA"])
    )
    df["Sig_DeRisk_Alert"] = arm_top.rolling(10).max().fillna(0).astype(bool) & df["Break_5d_Low"]

    # Extreme Crisis Same-Day Peak (VIX_High >= 45 + Inversion + Positive VRP + Blow-off Wick)
    df["Sig_Crisis_Peak"] = (
        (df["VIX_High"] >= 45.0)
        & (df["VIX_Ratio"] >= 1.15)
        & (df["VRP"] > 0)
        & (df["VIX_wick_pct"] <= -5.0)
    )

    # Monthly OpEx Week Flag (Safe against Index .between() AttributeError)
    is_opex_fri = (df.index.weekday == 4) & (df.index.day >= 15) & (df.index.day <= 21)
    opex_weeks = set(zip(df.index[is_opex_fri].isocalendar().year, df.index[is_opex_fri].isocalendar().week))
    iso = df.index.isocalendar()
    df["Is_OpEx_Week"] = [(y, w) in opex_weeks for y, w in zip(iso.year, iso.week)]

    return df


def run_non_overlapping_bt(data, mask_col, direction="long", hold=21):
    sub = data.dropna(subset=["SPX", "VIX", "VIX3M", "VRP"]).copy()
    mask = sub[mask_col].fillna(False)
    trades = []
    last_i = -999
    idx = sub.index
    n = len(sub)

    for i in range(n - hold):
        if mask.iloc[i] and (i - last_i >= hold):
            spx_in, spx_out = sub["SPX"].iloc[i], sub["SPX"].iloc[i + hold]
            vix_in, vix_out = sub["VIX"].iloc[i], sub["VIX"].iloc[i + hold]
            win_spx = sub["SPX"].iloc[i + 1 : i + hold + 1]
            spx_ret = (spx_out / spx_in - 1) * 100
            vix_chg = vix_out - vix_in
            if direction == "long":
                strat_ret = spx_ret
                mae = (win_spx.min() / spx_in - 1) * 100
                vix_win = 1 if vix_chg < 0 else 0
            else:
                strat_ret = -spx_ret
                mae = -(win_spx.max() / spx_in - 1) * 100
                vix_win = 1 if vix_chg > 0 else 0

            trades.append({
                "Entry_Date": idx[i],
                "Regime": "Bear (<200DMA)" if sub["In_Bear"].iloc[i] else "Bull (>200DMA)",
                "VIX": vix_in,
                "Ratio": sub["VIX_Ratio"].iloc[i],
                "VRP": sub["VRP"].iloc[i],
                "SPX_21d%": spx_ret,
                "Strat_21d%": strat_ret,
                "MAE_21d%": mae,
                "VIX_21d_Pts": vix_chg,
                "Win": 1 if strat_ret > 0 else 0,
                "VIX_Win": vix_win,
            })
            last_i = i
    return pd.DataFrame(trades)


def summarize_bt(tdf, label):
    if len(tdf) == 0:
        return {"Signal": label, "Trades": 0}
    w = tdf.loc[tdf["Strat_21d%"] > 0, "Strat_21d%"].sum()
    l = abs(tdf.loc[tdf["Strat_21d%"] <= 0, "Strat_21d%"].sum())
    return {
        "Signal": label,
        "Trades": len(tdf),
        "Win%": round(tdf["Win"].mean() * 100, 1),
        "Med 21d%": round(tdf["Strat_21d%"].median(), 2),
        "Mean 21d%": round(tdf["Strat_21d%"].mean(), 2),
        "Profit Factor": round(w / l, 2) if l > 0 else np.inf,
        "Med MAE%": round(tdf["MAE_21d%"].median(), 2),
        "VIX Crush%": round(tdf["VIX_Win"].mean() * 100, 1),
    }


df = load_market_data()
vix_df = df.dropna(subset=["SPX", "VIX", "VIX3M", "VRP"]).copy()
latest = vix_df.iloc[-1]

# ==============================================================================
# 2. HEADER & TABS
# ==============================================================================
st.title("📉 Market Crash Framework")
st.caption(f"Live Data through {vix_df.index[-1].strftime('%Y-%m-%d')} | Non-Overlapping VIX Microstructure, Weekday Anomalies & Secular Gold Flows")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Bottoms & De-Risk Engine",
    "🌋 Peak VIX & Regime Physics",
    "📅 Weekday Anomalies",
    "🪙 Secular Gold Bottom"
])

# ==============================================================================
# TAB 1: BOTTOMS & DE-RISK ENGINE
# ==============================================================================
with tab1:
    regime_str = "🐻 BEAR (< 200-DMA)" if latest["In_Bear"] else "🐂 BULL (> 200-DMA)"
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("S&P 500", f"{latest['SPX']:,.1f}", regime_str)
    c2.metric("VIX", f"{latest['VIX']:.2f}", f"{latest['VIX_chg']:+.2f} pts")
    c3.metric("VIX / VIX3M", f"{latest['VIX_Ratio']:.3f}", "Inverted" if latest["VIX_Ratio"] >= 1.0 else "Contango")
    c4.metric("VRP (VIX - RV20)", f"{latest['VRP']:+.2f}", "Stretched (>=10)" if latest["VRP"] >= 10 else "Normal")
    c5.metric("VIX Intraday Wick", f"{latest['VIX_wick_pct']:.1f}%", "Rejection" if latest["VIX_wick_pct"] <= -5 else "None")

    # Live Signal Status Banner
    if latest["Sig_Bottom_T1"]:
        st.success("🚨 **ACTIVE: BOTTOM TIER 1 (High-Conviction Exhaustion)** — Ratio >= 1.05, VRP >= 10, Rollover/Wick confirmed.")
    elif latest["Sig_Bottom_T2"]:
        st.info("⚡ **ACTIVE: BOTTOM TIER 2 (Tactical Exhaustion)** — Ratio >= 1.01, VRP >= 6, Rollover/Wick confirmed.")
    elif latest["Sig_DeRisk_Alert"]:
        st.warning("⚠️ **SOFT ALERT: Bear-Rally De-Risk / Profit-Take** — Contango reset + VIX compression + 5d low break below 200-DMA. (Exit longs; not a standalone short).")
    else:
        st.caption("No active Bottom Tier 1, Tier 2, or De-Risk triggers on the latest close.")

    # Compute Non-Overlapping Backtests
    bt_t1 = run_non_overlapping_bt(vix_df, "Sig_Bottom_T1", "long", 21)
    bt_t1_bear = bt_t1[bt_t1["Regime"] == "Bear (<200DMA)"]
    bt_t2 = run_non_overlapping_bt(vix_df, "Sig_Bottom_T2", "long", 21)
    bt_derisk = run_non_overlapping_bt(vix_df, "Sig_DeRisk_Alert", "short", 21)

    st.subheader("Non-Overlapping 21-Day Signal Performance (2006–Present)")
    summary_tbl = pd.DataFrame([
        summarize_bt(bt_t1, "Bottom Tier 1: Rare / High-Conviction (All Regimes)"),
        summarize_bt(bt_t1_bear, "Bottom Tier 1: Bear Leg Exhaustion (< 200-DMA Only)"),
        summarize_bt(bt_t2, "Bottom Tier 2: Frequent / Tactical Exhaustion"),
        summarize_bt(bt_derisk, "Soft De-Risk Alert: Contango + 5d Low Break (Exit Cue)"),
    ])
    st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

    # Interactive SPX Chart with Signals
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=vix_df.index, y=vix_df["SPX"], name="S&P 500", line=dict(color="#1f77b4", width=1.5)))
    fig1.add_trace(go.Scatter(x=vix_df.index, y=vix_df["SPX_200DMA"], name="200-DMA", line=dict(color="gray", dash="dash", width=1)))

    if len(bt_t2) > 0:
        fig1.add_trace(go.Scatter(
            x=bt_t2["Entry_Date"], y=vix_df.loc[bt_t2["Entry_Date"], "SPX"],
            mode="markers", name="Bottom Tier 2 (Tactical)",
            marker=dict(symbol="triangle-up", size=8, color="#2ecc71", opacity=0.75)
        ))
    if len(bt_t1) > 0:
        fig1.add_trace(go.Scatter(
            x=bt_t1["Entry_Date"], y=vix_df.loc[bt_t1["Entry_Date"], "SPX"],
            mode="markers", name="Bottom Tier 1 (High-Conviction)",
            marker=dict(symbol="triangle-up", size=12, color="#145a32", line=dict(width=1, color="white"))
        ))
    if len(bt_derisk) > 0:
        fig1.add_trace(go.Scatter(
            x=bt_derisk["Entry_Date"], y=vix_df.loc[bt_derisk["Entry_Date"], "SPX"],
            mode="markers", name="Soft De-Risk Alert",
            marker=dict(symbol="triangle-down", size=9, color="#e67e22")
        ))

    fig1.update_layout(
        title="S&P 500 (Log Scale) with Tier 1 & Tier 2 VIX Exhaustion Bottoms",
        yaxis_type="log", height=500, hovermode="x unified", template="plotly_dark"
    )
    st.plotly_chart(fig1, use_container_width=True)

    with st.expander("Inspect Last 10 Triggers (Bottom Tier 1 & Tier 2)"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Bottom Tier 1 (Rare / High-Conviction)**")
            st.dataframe(bt_t1[["Entry_Date", "Regime", "VIX", "VRP", "SPX_21d%", "MAE_21d%"]].tail(10), hide_index=True)
        with col_b:
            st.markdown("**Bottom Tier 2 (Frequent / Tactical)**")
            st.dataframe(bt_t2[["Entry_Date", "Regime", "VIX", "VRP", "SPX_21d%", "MAE_21d%"]].tail(10), hide_index=True)

# ==============================================================================
# TAB 2: PEAK VIX & REGIME PHYSICS
# ==============================================================================
with tab2:
    st.subheader("VIX Regime Physics & Extreme Crisis Capitulation")

    # Determine current VIX Danger Zone
    vix_now = latest["VIX"]
    if vix_now < 12:
        zone = "Deep Floor (<12) — Sticky calm, NOT a coiled spring"
    elif vix_now < 18:
        zone = "Normal Baseline (12–18)"
    elif vix_now < 22:
        zone = "⚠️ Stress Launchpad (18–22) — Highest historical 90th-pct tail risk"
    elif vix_now < 32:
        zone = "Moderate Disruption (22–32)"
    else:
        zone = "🔥 Violent Crisis Regime (>32)"

    st.info(f"**Current VIX Regime:** {zone} | **VRP:** `{latest['VRP']:+.2f}` | **VIX/VIX3M:** `{latest['VIX_Ratio']:.3f}`")

    # Empirical Insights Grid
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **1. The 0% VRP Rule (Implied vs. Realized Vol)**
        * Across 116 local VIX peaks (`>= 20`) since 1990, **0.0%** occurred with a negative Volatility Risk Premium (`VIX - RV20`).
        * Local peaks require implied fear to outrun 20-day realized vol by a wide margin (median peak VRP is **+10.76 pts** vs. `+4.39` baseline). If VRP is near 0 or negative, the spike isn't finished.

        **2. Speed vs. Magnitude**
        * For the exact same `-5% to -8%` SPX drawdown, a fast 5-day drop pushes median VIX to **32.0** and inverts `VIX/VIX3M` (`1.054`).
        * A slow 20-day grind leaves VIX at **26.1** and keeps the curve in contango (`0.978`). Speed—not drawdown size—breaks the term structure.
        """)
    with col2:
        st.markdown("""
        **3. The "Coiled Spring" Myth**
        * Sub-12 VIX is **not** a powder keg: it carries the lowest 63-day probability of hitting VIX 25 (`10.3%`) and the shallowest median SPX drawdown (`-1.58%`).
        * Major volatility shocks erupt out of the **18–22 Stress Zone**, which posts the highest 90th-percentile 63-day VIX explosion (`+18.7 pts`).

        **4. The 0DTE Paradox (2022–Present vs. Pre-2020)**
        * Post-2022 median VIX shifted higher (`17.3` vs. `15.5`), yet term-structure inversions became **a third rarer** (`5.45%` of days vs. `8.07%`). 0DTE options absorb intraday shock that used to flow into 30-day VIX.
        """)

    # Dual Chart: VIX vs RV20 (VRP) & VIX/VIX3M with Crisis Peaks
    bt_crisis = run_non_overlapping_bt(vix_df, "Sig_Crisis_Peak", "long", 21)

    fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                         subplot_titles=("VIX vs. 20-Day Realized Vol (RV20) & Extreme Crisis Peaks (VIX_Hi >= 45 + Wick)",
                                         "VIX / VIX3M Term Structure Ratio (1.05 = Exhaustion Sweet Spot)"))

    fig2.add_trace(go.Scatter(x=vix_df.index, y=vix_df["VIX"], name="VIX", line=dict(color="#9b59b6", width=1.4)), row=1, col=1)
    fig2.add_trace(go.Scatter(x=vix_df.index, y=vix_df["RV20"], name="RV20 (Realized)", line=dict(color="#95a5a6", width=1, dash="dot")), row=1, col=1)
    if len(bt_crisis) > 0:
        fig2.add_trace(go.Scatter(
            x=bt_crisis["Entry_Date"], y=vix_df.loc[bt_crisis["Entry_Date"], "VIX"],
            mode="markers", name="Same-Day Crisis Peak (>=45 + Wick)",
            marker=dict(symbol="star", size=14, color="#f1c40f", line=dict(width=1, color="black"))
        ), row=1, col=1)

    fig2.add_trace(go.Scatter(x=vix_df.index, y=vix_df["VIX_Ratio"], name="VIX / VIX3M", line=dict(color="#3498db", width=1.2)), row=2, col=1)
    fig2.add_hline(y=1.00, line_dash="dot", line_color="white", row=2, col=1)
    fig2.add_hline(y=1.05, line_dash="dash", line_color="#e74c3c", row=2, col=1)
    fig2.add_hline(y=1.15, line_dash="dash", line_color="#f1c40f", row=2, col=1)

    fig2.update_layout(height=580, hovermode="x unified", template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)

# ==============================================================================
# TAB 3: WEEKDAY ANOMALIES
# ==============================================================================
with tab3:
    st.subheader("S&P 500 Weekday Anomalies & Structural Decomposition")

    with st.expander("📖 Explainer: Key Findings from S&P 500 Weekday Metrics", expanded=True):
        st.markdown("""
        * **Monday & Wednesday Strength vs. Thursday Weakness:** Across modern 10-year (2017–2026) and 30-year (1997–2026) windows, compounded S&P 500 returns are heavily skewed by day of the week—with **Mondays and Wednesdays** carrying a disproportionate share of gains while **Thursdays** consistently lag.
        * **Outlier Resilience:** Checking both **medians** and results **excluding the top/bottom 3 outlier days** confirms whether a weekday's edge is structural or driven by a handful of crash/short-squeeze sessions.
        * **Overnight vs. Intraday Split:** Separating `Prev Close → Open` (overnight) from `Open → Close` (intraday) reveals how much of each weekday's drift is actually captured in futures/overnight gaps versus cash-session trading.
        * **Regime & OpEx Filters:** Splitting by **VIX <= 22 vs. VIX > 22** isolates calm-market drift from high-volatility mean reversion, while **Monthly OpEx Week (3rd Friday)** vs. Regular Weeks tests whether dealer gamma pinning distorts weekday returns.
        """)

    # Interactive Controls
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    lookback = ctrl1.selectbox("Lookback Window", ["10 Years (2017–Present)", "30 Years (1997–Present)", "1 Year (Trailing 252d)"])
    vix_filter = ctrl2.selectbox("VIX Regime Split", ["All Regimes", "Calm/Normal (VIX <= 22)", "Elevated/Crisis (VIX > 22)"])
    opex_filter = ctrl3.selectbox("OpEx Filter", ["All Weeks", "Monthly OpEx Week Only", "Regular Weeks Only"])
    drop_outliers = ctrl4.checkbox("Exclude Top/Bottom 3 Outlier Days", value=False)

    wdf = df.dropna(subset=["SPX_ret", "SPX_overnight", "SPX_intraday", "VIX"]).copy()
    if lookback.startswith("10"):
        wdf = wdf.loc["2017-01-01":]
    elif lookback.startswith("1 "):
        wdf = wdf.tail(252)

    if vix_filter == "Calm/Normal (VIX <= 22)":
        wdf = wdf[wdf["VIX"] <= 22]
    elif vix_filter == "Elevated/Crisis (VIX > 22)":
        wdf = wdf[wdf["VIX"] > 22]

    if opex_filter == "Monthly OpEx Week Only":
        wdf = wdf[wdf["Is_OpEx_Week"]]
    elif opex_filter == "Regular Weeks Only":
        wdf = wdf[~wdf["Is_OpEx_Week"]]

    if drop_outliers and len(wdf) > 10:
        lo_cut = wdf["SPX_ret"].nsmallest(3).max()
        hi_cut = wdf["SPX_ret"].nlargest(3).min()
        wdf = wdf[(wdf["SPX_ret"] > lo_cut) & (wdf["SPX_ret"] < hi_cut)]

    day_map = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
    wdf["Weekday"] = wdf.index.weekday.map(day_map)
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

    stats_rows = []
    for d in order:
        sub = wdf[wdf["Weekday"] == d]
        if len(sub) == 0:
            continue
        comp_ret = ((1 + sub["SPX_ret"] / 100).prod() - 1) * 100
        comp_on = ((1 + sub["SPX_overnight"] / 100).prod() - 1) * 100
        comp_id = ((1 + sub["SPX_intraday"] / 100).prod() - 1) * 100
        stats_rows.append({
            "Weekday": d,
            "Days": len(sub),
            "Compounded%": round(comp_ret, 2),
            "Mean%": round(sub["SPX_ret"].mean(), 4),
            "Median%": round(sub["SPX_ret"].median(), 4),
            "Win%": round((sub["SPX_ret"] > 0).mean() * 100, 1),
            "Overnight Comp%": round(comp_on, 2),
            "Intraday Comp%": round(comp_id, 2),
        })
    w_stats = pd.DataFrame(stats_rows)

    st.dataframe(w_stats, use_container_width=True, hide_index=True)

    fig3 = make_subplots(rows=1, cols=2, subplot_titles=("Compounded Total Return by Weekday (%)",
                                                         "Overnight vs. Intraday Compounded Return (%)"))
    colors_bar = ["#2ecc71" if x >= 0 else "#e74c3c" for x in w_stats["Compounded%"]]
    fig3.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Compounded%"], marker_color=colors_bar, name="Total Close-to-Close"), row=1, col=1)
    fig3.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Overnight Comp%"], name="Overnight (Close→Open)", marker_color="#3498db"), row=1, col=2)
    fig3.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Intraday Comp%"], name="Intraday (Open→Close)", marker_color="#f39c12"), row=1, col=2)
    fig3.update_layout(height=420, barmode="group", template="plotly_dark")
    st.plotly_chart(fig3, use_container_width=True)

# ==============================================================================
# TAB 4: SECULAR GOLD BOTTOM
# ==============================================================================
with tab4:
    st.subheader("🪙 Secular Gold Bottom & Capital Flow Framework")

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

    # Gold / SPX Relative Flow Ratio Chart
    gdf = df.dropna(subset=["Gold", "SPX"]).copy()
    gdf["Gold_SPX_Ratio"] = gdf["Gold"] / gdf["SPX"]
    gdf["Ratio_200DMA"] = gdf["Gold_SPX_Ratio"].rolling(200).mean()

    fig4 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                         subplot_titles=("Gold Futures (GC=F) — Log Scale", "Gold / S&P 500 Relative Flow Ratio (Rising = Secular Gold Outperformance)"))
    fig4.add_trace(go.Scatter(x=gdf.index, y=gdf["Gold"], name="Gold (GC=F)", line=dict(color="#f1c40f", width=1.6)), row=1, col=1)
    fig4.add_trace(go.Scatter(x=gdf.index, y=gdf["Gold_SPX_Ratio"], name="Gold / SPX Ratio", line=dict(color="#e67e22", width=1.5)), row=2, col=1)
    fig4.add_trace(go.Scatter(x=gdf.index, y=gdf["Ratio_200DMA"], name="Ratio 200-DMA", line=dict(color="gray", dash="dash", width=1)), row=2, col=1)

    fig4.update_yaxes(type="log", row=1, col=1)
    fig4.update_layout(height=550, hovermode="x unified", template="plotly_dark")
    st.plotly_chart(fig4, use_container_width=True)
