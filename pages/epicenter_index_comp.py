import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# CAPEX OVERSPEND & EXHAUSTION REGIME PRESETS
# Format: Name -> (Epicenter Ticker, Start Date, End Date, Short Context Note)
# ==============================================================================
CAPEX_PRESETS = {
    "2026 Current (AI CapEx)": (
        "SMH", "2026-07-01", "2026-12-31",
        "Hyperscaler AI CapEx unwind; SMH leading SPY/RSP lower."
    ),
    "2021–2022 Cloud & Semi CapEx Unwind (SMH)": (
        "SMH", "2021-11-01", "2022-12-31",
        "Post-COVID hardware/cloud over-ordering & inventory digestion."
    ),
    "2022 Mega-Cap Tech CapEx & Rate Unwind (QQQ)": (
        "QQQ", "2022-01-01", "2022-12-31",
        "Broad tech valuation compression; RSP outperformed SPY."
    ),
    "2021–2024 China Property & Tech CapEx Bust (FXI)": (
        "FXI", "2021-02-01", "2024-06-01",
        "Multi-year Chinese real estate & platform CapEx deleveraging."
    ),
    "2018 Semi / Cloud Inventory Air Pocket (SMH)": (
        "SMH", "2018-06-01", "2019-03-01",
        "Semi/cloud CapEx pause + Fed QT; SMH led SPY into Q4 flush."
    ),
    "2015–2016 China Industrial CapEx Bust (FXI)": (
        "FXI", "2015-04-01", "2016-06-01",
        "Chinese industrial overcapacity & FX devaluation shock."
    ),
    "2014–2016 US Shale E&P CapEx Bust (XOP)": (
        "XOP", "2014-06-01", "2016-06-01",
        "Debt-fueled US shale CapEx boom collapsing without a US recession."
    ),
    "2014–2016 Oilfield Services CapEx Collapse (OIH)": (
        "OIH", "2014-06-01", "2016-06-01",
        "Pick-and-shovel energy equipment bust (closest structural cousin to SMH)."
    ),
    "2011–2015 Mining & Commodity CapEx Bust (XME)": (
        "XME", "2011-04-01", "2016-02-01",
        "Post-China-stimulus mining CapEx supercycle exhaustion."
    ),
    "2011–2013 Solar & Clean-Tech CapEx Bust (TAN)": (
        "TAN", "2011-02-01", "2013-02-01",
        "Massive polysilicon/panel overcapacity & margin collapse."
    ),
    "2007–2009 Housing & Financial Leverage Bust (XLF)": (
        "XLF", "2007-05-01", "2009-06-01",
        "Credit/housing bust; XLF broke 200D a full year before SPY cliff."
    ),
    "2006–2009 Homebuilder CapEx Bust (XHB)": (
        "XHB", "2006-02-01", "2009-03-01",
        "Residential construction overbuild; peaked 20 months before SPY."
    ),
    "2000–2002 Dot-Com CapEx Bust (QQQ)": (
        "QQQ", "2000-03-01", "2002-12-31",
        "Classic IT/Internet CapEx bust (uses MDY as pre-2003 breadth proxy)."
    ),
    "2000–2002 Semiconductor CapEx Bust (SMH)": (
        "SMH", "2000-06-01", "2002-12-31",
        "Hardware/fab overbuild unwind (uses MDY as pre-2003 breadth proxy)."
    ),
    "2000–2002 Telecom / Fiber CapEx Bust (IYZ)": (
        "IYZ", "2000-06-01", "2002-12-31",
        "Dark-fiber & telecom infrastructure glut (uses MDY as pre-2003 proxy)."
    ),
}

@st.cache_data(ttl=1800, show_spinner=False)
def load_overlay_data(epi_ticker: str, eq_ticker: str, start_str: str, end_str: str):
    warmup_start = (pd.to_datetime(start_str) - pd.DateOffset(days=420)).strftime("%Y-%m-%d")
    tickers = list(dict.fromkeys(["SPY", epi_ticker.upper().strip(), eq_ticker]))
    raw = yf.download(tickers, start=warmup_start, end=end_str, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()

    close_df = raw["Close"] if "Close" in raw else raw
    out = pd.DataFrame()
    for tk in tickers:
        if isinstance(close_df, pd.DataFrame) and tk in close_df.columns:
            out[tk] = close_df[tk]
        elif isinstance(close_df, pd.Series) and len(tickers) == 1:
            out[tk] = close_df

    out.index = pd.to_datetime(out.index.astype(str).str.slice(0, 10))
    out = out[~out.index.duplicated(keep="last")].sort_index().ffill()
    return out

def render_epicenter_overlay():
    st.title("Epicenter vs. SPY vs. Equal-Weight (RSP) Overlay")

    # --- TOP CONTROLS ---
    c1, c2, c3, c4 = st.columns([1.6, 1.3, 1.2, 1.0])
    with c1:
        regime = st.selectbox("Historical Regime", options=list(CAPEX_PRESETS.keys()), index=0)
        def_epi, def_start, def_end, regime_note = CAPEX_PRESETS[regime]
        st.caption(regime_note)

    with c2:
        epi_ticker = st.text_input("Epicenter Ticker", value=def_epi, key=f"epi_{regime}").upper().strip()
        y_mode = st.radio(
            "Y-Axis Mode",
            options=["Indexed (Start = 100)", "% Drawdown from Peak"],
            horizontal=True,
        )

    with c3:
        start_dt = st.date_input("Start Date", value=dt.date.fromisoformat(def_start), key=f"sd_{regime}")
        end_dt   = st.date_input("End Date", value=dt.date.fromisoformat(def_end), key=f"ed_{regime}")

    with c4:
        fast_ma = st.number_input("Fast MA (T1)", min_value=5, max_value=150, value=50, step=5)
        slow_ma = st.number_input("Slow MA (T2)", min_value=50, max_value=400, value=200, step=10)

    # Automatic pre-2003 RSP fallback
    use_mdy = start_dt < dt.date(2003, 5, 1)
    eq_ticker = "MDY" if use_mdy else "RSP"
    eq_label  = "MDY (MidCap Proxy)" if use_mdy else "RSP (Equal-Weight)"

    # --- DISPLAY TOGGLES ---
    st.subheader("Display Toggles")
    t1, t2, t3, t4, t5, t6 = st.columns(6)
    show_spy   = t1.checkbox("SPY (Cap-Weight)", value=True)
    show_epi   = t2.checkbox(f"{epi_ticker} (Epicenter)", value=True)
    show_eq    = t3.checkbox(eq_label, value=True)
    show_fast  = t4.checkbox(f"Show {fast_ma} DMA", value=False)
    show_slow  = t5.checkbox(f"Show {slow_ma} DMA", value=True)
    show_ratio = t6.checkbox("Show Ratio Sub-Panel", value=True)

    df_full = load_overlay_data(epi_ticker, eq_ticker, start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
    if df_full.empty or "SPY" not in df_full.columns or epi_ticker not in df_full.columns:
        st.error(f"Could not load sufficient data for SPY and {epi_ticker} in this date range.")
        return

    # Compute MAs on full warmup history before slicing
    ma_dict = {}
    for tk in [t for t in ["SPY", epi_ticker, eq_ticker] if t in df_full.columns]:
        ma_dict[f"{tk}_FAST"] = df_full[tk].rolling(int(fast_ma)).mean()
        ma_dict[f"{tk}_SLOW"] = df_full[tk].rolling(int(slow_ma)).mean()
    df_full = pd.concat([df_full, pd.DataFrame(ma_dict, index=df_full.index)], axis=1)

    df = df_full.loc[(df_full.index >= pd.Timestamp(start_dt)) & (df_full.index <= pd.Timestamp(end_dt))].dropna(subset=["SPY", epi_ticker])
    if len(df) < 5:
        st.warning("Not enough overlapping trading days in the selected window.")
        return

    # --- BUILD PLOTLY FIGURE ---
    rows = 2 if show_ratio else 1
    row_heights = [0.72, 0.28] if show_ratio else [1.0]
    titles = ("Normalized Price & Moving Averages", "Relative Strength Ratios (Indexed = 100)") if show_ratio else ("Normalized Price & Moving Averages",)

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=row_heights, subplot_titles=titles)

    series_cfg = [
        ("SPY", "SPY", "#3b82f6", show_spy),
        (epi_ticker, f"{epi_ticker} (Epicenter)", "#f97316", show_epi),
        (eq_ticker, eq_label, "#22c55e", show_eq and (eq_ticker in df.columns)),
    ]

    for tk, name, color, enabled in series_cfg:
        if not enabled:
            continue
        s = df[tk]
        if y_mode == "Indexed (Start = 100)":
            base = float(s.iloc[0])
            y_px   = (s / base) * 100.0
            y_fast = (df[f"{tk}_FAST"] / base) * 100.0
            y_slow = (df[f"{tk}_SLOW"] / base) * 100.0
        else:
            peak   = s.cummax()
            y_px   = (s / peak - 1.0) * 100.0
            y_fast = (df[f"{tk}_FAST"] / peak - 1.0) * 100.0
            y_slow = (df[f"{tk}_SLOW"] / peak - 1.0) * 100.0

        fig.add_trace(go.Scatter(x=df.index, y=y_px, name=name, line=dict(color=color, width=1.8)), row=1, col=1)
        if show_fast:
            fig.add_trace(go.Scatter(x=df.index, y=y_fast, name=f"{tk} {fast_ma} DMA", line=dict(color=color, width=1.0, dash="dash"), opacity=0.7), row=1, col=1)
        if show_slow:
            fig.add_trace(go.Scatter(x=df.index, y=y_slow, name=f"{tk} {slow_ma} DMA", line=dict(color=color, width=1.1, dash="dot"), opacity=0.75), row=1, col=1)

    if show_ratio:
        epi_rat = (df[epi_ticker] / df["SPY"])
        epi_rat = (epi_rat / epi_rat.iloc[0]) * 100.0
        fig.add_trace(go.Scatter(x=df.index, y=epi_rat, name=f"{epi_ticker} / SPY", line=dict(color="#f97316", width=1.6)), row=2, col=1)

        if eq_ticker in df.columns and df[eq_ticker].notna().any():
            eq_rat = (df[eq_ticker] / df["SPY"])
            eq_rat = (eq_rat / eq_rat.iloc[0]) * 100.0
            fig.add_trace(go.Scatter(x=df.index, y=eq_rat, name=f"{eq_ticker} / SPY", line=dict(color="#22c55e", width=1.6)), row=2, col=1)

        fig.add_hline(y=100, line_dash="dash", line_color="#9ca3af", line_width=1, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=640 if show_ratio else 480,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.5, xanchor="center"),
    )
    fig.update_yaxes(title_text="Index (100)" if y_mode == "Indexed (Start = 100)" else "Drawdown (%)", row=1, col=1)
    st.plotly_chart(fig, width="stretch", theme=None)

render_epicenter_overlay()
