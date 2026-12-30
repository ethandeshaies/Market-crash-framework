# pages/breadth_thrust_tab.py
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import altair as alt

BREADTH_TICKERS = [
    "AAPL", "MSFT", "INTC", "CSCO", "ORCL", "IBM", "TXN", "QCOM", "ADBE", "AMAT", "T", "VZ", "DIS", "CMCSA",
    "JPM", "BAC", "WFC", "C", "AXP", "USB", "PNC", "AIG", "GS", "MS",
    "JNJ", "PFE", "MRK", "ABT", "LLY", "BMY", "AMGN", "UNH", "MDT", "CVS",
    "GE", "CAT", "HON", "BA", "UNP", "MMM", "DE", "EMR", "FDX", "LIN", "APD", "NEM",
    "HD", "MCD", "NKE", "LOW", "TGT", "F", "WMT", "PG", "KO", "PEP", "CL", "GIS",
    "XOM", "CVX", "SLB", "COP", "NEE", "DUK", "SO", "D",
]


def _chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


@st.cache_data(ttl=3600, show_spinner="Fetching 66-stock breadth basket & flow data...")
def load_breadth_thrust_data():
    # Fetch 3y so 200-DMA and EMAs are fully warmed up before trimming to 2y
    idx_raw = yf.download(["SPY", "XLG", "RSP"], period="3y", progress=False, auto_adjust=True)["Close"].dropna()
    idx_raw.index = pd.to_datetime(idx_raw.index).tz_localize(None).normalize()

    raw_b = yf.download(BREADTH_TICKERS, period="3y", progress=False, auto_adjust=True)["Close"].dropna(axis=1, how="all")
    raw_b.index = pd.to_datetime(raw_b.index).tz_localize(None).normalize()
    basket_n = raw_b.shape[1]

    rets_b = raw_b.pct_change()
    adv = (rets_b > 0).sum(axis=1)
    dec = (rets_b < 0).sum(axis=1)
    total = (adv + dec).replace(0, np.nan)

    # Core Breadth Series
    pct_up = adv / total
    zbt = pct_up.ewm(span=10, adjust=False).mean()
    whaley_rat = adv.rolling(5).sum() / dec.rolling(5).sum().replace(0, np.nan)

    ma50 = raw_b.rolling(50).mean()
    ma200 = raw_b.rolling(200).mean()
    pct50 = (raw_b > ma50).where(ma50.notna()).mean(axis=1) * 100.0
    pct200 = (raw_b > ma200).where(ma200.notna()).mean(axis=1) * 100.0

    # Ratio-Adjusted McClellan Oscillator (normalized for basket size)
    rana = ((adv - dec) / total) * 1000.0
    mcclellan = rana.ewm(span=19, adjust=False).mean() - rana.ewm(span=39, adjust=False).mean()

    # Thrust Triggers
    whaley_trig = (whaley_rat >= 3.0) & (whaley_rat.shift(1) < 3.0)
    t90_50dma = (pct50 >= 90.0) & (pct50.shift(1) < 90.0)
    up90_day = pct_up >= 0.90

    zbt_trig = pd.Series(False, index=zbt.index)
    zbt_armed_now = False
    armed_i = None
    for i, z in enumerate(zbt.values):
        if pd.isna(z):
            continue
        if z < 0.400:
            armed_i = i
        elif armed_i is not None:
            if z >= 0.615 and (i - armed_i) <= 10:
                zbt_trig.iloc[i] = True
                armed_i = None
            elif (i - armed_i) > 10:
                armed_i = None
    if armed_i is not None and (len(zbt) - 1 - armed_i) <= 10:
        zbt_armed_now = True

    any_thrust = (whaley_trig | zbt_trig | t90_50dma).fillna(False)

    # 42-Day Countdown
    boost_rem = np.zeros(len(any_thrust), dtype=int)
    rem = 0
    for i, fired in enumerate(any_thrust.values):
        if fired:
            rem = 42
        elif rem > 0:
            rem -= 1
        boost_rem[i] = rem

    # Align to SPY index
    xlg_rsp = idx_raw["XLG"] / idx_raw["RSP"]
    df = pd.DataFrame({
        "SPY": idx_raw["SPY"],
        "XLG_RSP": xlg_rsp,
        "XLG_RSP_200": xlg_rsp.rolling(200).mean(),
        "Pct50": pct50,
        "Pct200": pct200,
        "ZBT": zbt,
        "Whaley_Rat": whaley_rat,
        "Pct_Up": pct_up * 100.0,
        "McClellan": mcclellan,
        "Whaley_Trig": whaley_trig,
        "ZBT_Trig": zbt_trig,
        "T90_Trig": t90_50dma,
        "Up90_Day": up90_day,
        "Any_Thrust": any_thrust,
        "Boost_Rem": boost_rem,
    }).dropna(subset=["SPY"])

    # Trim to clean 2-year display window
    cutoff = df.index[-1] - pd.DateOffset(years=2)
    df = df.loc[df.index >= cutoff]

    return df, zbt_armed_now, basket_n


def render_breadth_thrust_tab():
    st.header("Breadth Thrust & Market Participation Radar")

    df, zbt_armed_now, basket_n = load_breadth_thrust_data()
    last = df.iloc[-1]
    as_of = df.index[-1].strftime("%Y-%m-%d")

    st.caption(
        f"Tracks institutional buying thrusts (Whaley 3:1, Zweig ZBT, 90% > 50-DMA, 90% Up-Days), "
        f"internal participation (N={basket_n} large-cap basket), ratio-adjusted McClellan momentum, "
        f"and passive-flow concentration (`XLG / RSP`). Data as of {as_of}."
    )

    thrust_dates = df.index[df["Any_Thrust"]]
    last_thrust_str = thrust_dates[-1].strftime("%Y-%m-%d") if len(thrust_dates) else "None (2y)"

    # ==========================================================================
    # 1. HERO KPIs (High-level regime status; neutral labels use delta_color="off")
    # ==========================================================================
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "42d Thrust Window",
        f"{int(last['Boost_Rem'])}d left" if last["Boost_Rem"] > 0 else "Inactive",
        f"Last: {last_thrust_str}",
        delta_color="normal" if last["Boost_Rem"] > 0 else "off",
    )
    c2.metric("% > 50-DMA", f"{last['Pct50']:.1f}%", "Thrust ≥ 90% | Washout ≤ 20%", delta_color="off")
    c3.metric("% > 200-DMA", f"{last['Pct200']:.1f}%", f"N={basket_n} basket", delta_color="off")
    c4.metric(
        "McClellan Osc. (RA)",
        f"{last['McClellan']:+.1f}",
        "Positive Momentum" if last["McClellan"] >= 0 else "Negative Momentum",
        delta_color="normal" if last["McClellan"] >= 0 else "inverse",
    )

    # ==========================================================================
    # 2. THRUST READINESS & PASSIVE-FLOW TRACKER
    # ==========================================================================
    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Live Thrust Readiness Checklist")
        st.markdown(
            f"- {_chk(last['Whaley_Rat'] >= 3.0)} **Whaley 5-Day 3:1 Thrust:** `{last['Whaley_Rat']:.2f}x` (Trigger `≥ 3.00x`)\n"
            f"- {_chk(last['ZBT_Trig'])} **Zweig Breadth Thrust (ZBT):** `{last['ZBT']:.3f}` "
            f"({'⚡ ARMED — watching for ≥ 0.615' if zbt_armed_now else 'Needs dip < 0.400 → ≥ 0.615 in 10d'})\n"
            f"- {_chk(last['Pct50'] >= 90.0)} **90% > 50-DMA Surge:** `{last['Pct50']:.1f}%` (Trigger `≥ 90.0%`)\n"
            f"- {_chk(last['Up90_Day'])} **Single-Day 90% Up-Day:** `{last['Pct_Up']:.1f}%` advancing today (Trigger `≥ 90.0%`)\n"
            f"- {_chk(last['Pct50'] <= 20.0)} **Oversold Washout Zone:** `% > 50-DMA ≤ 20%` (historical launchpad for thrusts)"
        )

    with col_r:
        st.subheader("Passive-Flow Concentration (`XLG / RSP`)")
        ratio_now = last["XLG_RSP"]
        ratio_200 = last["XLG_RSP_200"]
        ratio_63d = (ratio_now / df["XLG_RSP"].iloc[-63] - 1.0) * 100.0 if len(df) >= 63 else 0.0
        regime_lbl = "Mega-Cap Bid (XLG Leading)" if ratio_now > ratio_200 else "Broadening (RSP Leading)"
        st.metric(
            "XLG / RSP Ratio vs. 200-DMA",
            f"{ratio_now:.3f}",
            f"{ratio_63d:+.1f}% (3m) | {regime_lbl}",
            delta_color="normal" if ratio_63d >= 0 else "inverse",
        )
        st.line_chart(
            df[["XLG_RSP", "XLG_RSP_200"]].rename(columns={"XLG_RSP": "XLG/RSP", "XLG_RSP_200": "200-DMA"}),
            height=135,
        )

    # ==========================================================================
    # 3. INTERACTIVE CHARTS
    # ==========================================================================
    st.divider()
    st.subheader("SPY Price & Breadth Thrust Signals (Last 2 Years)")

    spy_df = pd.DataFrame({"Date": df.index, "SPY": df["SPY"].values})
    ev_rows = []
    for dt, row in df.iterrows():
        sigs = []
        if row["Whaley_Trig"]:
            sigs.append("Whaley 3:1")
        if row["ZBT_Trig"]:
            sigs.append("Zweig ZBT")
        if row["T90_Trig"]:
            sigs.append("90% > 50-DMA")
        if row["Up90_Day"]:
            sigs.append("90% Up-Day")
        if sigs:
            ev_rows.append({
                "Date": dt,
                "SPY": row["SPY"],
                "Category": "Multi-Signal" if len(sigs) > 1 else sigs[0],
                "Details": " + ".join(sigs),
            })
    ev_df = pd.DataFrame(ev_rows) if ev_rows else pd.DataFrame(columns=["Date", "SPY", "Category", "Details"])

    spy_line = alt.Chart(spy_df).mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("SPY:Q", scale=alt.Scale(zero=False), title="SPY Price"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SPY:Q", format=",.2f")],
    )
    if not ev_df.empty:
        pts = alt.Chart(ev_df).mark_point(filled=True, size=120, stroke="#0F172A", strokeWidth=0.8).encode(
            x="Date:T",
            y="SPY:Q",
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=["Multi-Signal", "Whaley 3:1", "Zweig ZBT", "90% > 50-DMA", "90% Up-Day"],
                    range=["#F97316", "#22C55E", "#FACC15", "#38BDF8", "#A855F7"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Details:N", title="Trigger(s)"),
                alt.Tooltip("SPY:Q", format=",.2f"),
            ],
        )
        st.altair_chart((spy_line + pts).properties(height=320).interactive(), use_container_width=True)
    else:
        st.altair_chart(spy_line.properties(height=320).interactive(), use_container_width=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown(f"**% of Basket (N={basket_n}) Above 50-DMA & 200-DMA**")
        st.line_chart(df[["Pct50", "Pct200"]].rename(columns={"Pct50": "% > 50-DMA", "Pct200": "% > 200-DMA"}), height=240)
    with ch2:
        st.markdown("**Ratio-Adjusted McClellan Oscillator (19/39 EMA)**")
        st.area_chart(df[["McClellan"]], height=240)

    # ==========================================================================
    # 4. 2-YEAR THRUST EVENT LOG (WITH FORWARD SPY RETURNS)
    # ==========================================================================
    st.divider()
    st.subheader("Recent Breadth Thrust Log (2-Year History)")
    log_rows = []
    spy_vals = df["SPY"].values
    idx_list = df.index.tolist()
    for pos, dt in enumerate(idx_list):
        row = df.iloc[pos]
        sigs = []
        if row["Whaley_Trig"]:
            sigs.append("Whaley 3:1")
        if row["ZBT_Trig"]:
            sigs.append("Zweig ZBT")
        if row["T90_Trig"]:
            sigs.append("90% > 50-DMA")
        if row["Up90_Day"]:
            sigs.append("90% Up-Day")
        if not sigs:
            continue

        fwd_21 = f"{(spy_vals[pos + 21] / spy_vals[pos] - 1.0) * 100:+.1f}%" if pos + 21 < len(spy_vals) else "Pending"
        fwd_42 = f"{(spy_vals[pos + 42] / spy_vals[pos] - 1.0) * 100:+.1f}%" if pos + 42 < len(spy_vals) else "Pending"
        log_rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Trigger(s)": " + ".join(sigs),
            "SPY Close": f"${row['SPY']:,.2f}",
            "% > 50D": f"{row['Pct50']:.1f}%",
            "FWD +21d": fwd_21,
            "FWD +42d": fwd_42,
        })

    if log_rows:
        st.dataframe(pd.DataFrame(log_rows).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("No breadth thrust events fired in the last 2 years.")


render_breadth_thrust_tab()
