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
# MAJOR BROAD-INDEX CAPEX BUST PRESETS (+ 2014-2016 SHALE EXCEPTION)
# Format: Name -> (Broad Ticker, Epicenter Ticker or None, Breadth Ticker or None, Start, End, Note)
# ==============================================================================
CAPEX_PRESETS = {
    "2026 Current (AI CapEx)": (
        "SPY", "SMH", "RSP", "2026-07-01", "2026-12-31",
        "Hyperscaler AI CapEx unwind; SMH leading SPY/RSP lower."
    ),
    "2022 Mega-Cap Tech & Cloud CapEx Unwind": (
        "SPY", "QQQ", "RSP", "2022-01-01", "2022-12-31",
        "Broad tech CapEx & valuation compression (-25% SPY / -35% QQQ)."
    ),
    "2021–2024 China Property & Platform CapEx Bust": (
        "^HSI", "KWEB", None, "2021-02-01", "2024-06-01",
        "Multi-year Chinese real estate & tech CapEx deleveraging (Hang Seng vs KWEB)."
    ),
    "2014–2016 US Shale CapEx Bust (Exception)": (
        "SPY", "OIH", "RSP", "2014-06-01", "2016-06-01",
        "Debt-fueled shale CapEx collapse (OIH/XOP -60%+) without a broad US recession."
    ),
    "2006–2009 US Housing CapEx Bust (XHB)": (
        "SPY", "XHB", "RSP", "2006-02-01", "2009-06-01",
        "Residential construction overbuild; XHB peaked 20 months before SPY."
    ),
    "2007–2009 GFC Credit / Financials Bust (XLF)": (
        "SPY", "XLF", "RSP", "2007-05-01", "2009-06-01",
        "Systemic credit contagion; XLF broke 200-DMA a full year before the Oct 2008 cliff."
    ),
    "2000–2002 Dot-Com / IT CapEx Bust (QQQ)": (
        "SPY", "QQQ", "MDY", "2000-03-01", "2002-12-31",
        "Classic IT/telecom CapEx bust (-49% SPY / -82% QQQ; MDY breadth proxy)."
    ),
    "2000–2002 Semiconductor CapEx Bust (SMH)": (
        "SPY", "SMH", "MDY", "2000-06-01", "2002-12-31",
        "Hardware/fab overbuild unwind (-75%+ SMH; MDY breadth proxy)."
    ),
    "1990–1995 Japan Bubble & CapEx Bust (^N225)": (
        "^N225", None, None, "1989-12-29", "1995-12-31",
        "Post-1980s Japanese industrial/real-estate CapEx supercycle bust (-63% Nikkei)."
    ),
    "1973–1974 Nifty Fifty / Industrial CapEx Bust": (
        "^GSPC", "^IXIC", None, "1973-01-01", "1975-06-01",
        "Growth/Nifty Fifty & stagflation bust (-48% S&P 500; NASDAQ Composite as growth proxy)."
    ),
    "1929–1932 Great Depression / Electrification Bust (^GSPC)": (
        "^GSPC", None, None, "1929-09-01", "1933-06-01",
        "1920s electrification/radio/auto CapEx boom unwind (-86% S&P 500)."
    ),
}

@st.cache_data(ttl=1800, show_spinner=False)
def load_overlay_data(broad_ticker: str, epi_ticker: str, eq_ticker: str, start_str: str, end_str: str):
    warmup_start = (pd.to_datetime(start_str) - pd.DateOffset(days=420)).strftime("%Y-%m-%d")
    tickers = [t for t in [broad_ticker, epi_ticker, eq_ticker] if t]
    tickers = list(dict.fromkeys([t.upper().strip() for t in tickers]))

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
    st.title("Major CapEx Bust Overlay (Broad Index vs. Epicenter)")

    # --- TOP CONTROLS ---
    c1, c2, c3, c4 = st.columns([1.7, 1.3, 1.2, 1.0])
    with c1:
        regime = st.selectbox("Historical CapEx Bust", options=list(CAPEX_PRESETS.keys()), index=0)
        def_broad, def_epi, def_eq, def_start, def_end, regime_note = CAPEX_PRESETS[regime]
        st.caption(regime_note)

    with c2:
        epi_input = st.text_input(
            "Epicenter Ticker (blank = none)",
            value=def_epi or "",
            key=f"epi_{regime}"
        ).upper().strip()
        epi_ticker = epi_input if epi_input else None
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

    broad_ticker = def_broad
    eq_ticker    = def_eq
    eq_label     = f"{eq_ticker} (Equal-Weight)" if eq_ticker == "RSP" else (f"{eq_ticker} (Breadth Proxy)" if eq_ticker else "Equal-Weight (N/A)")

    # --- DISPLAY TOGGLES ---
    st.subheader("Display Toggles")
    t1, t2, t3, t4, t5, t6 = st.columns(6)
    show_broad = t1.checkbox(f"{broad_ticker} (Broad Index)", value=True)
    show_epi   = t2.checkbox(f"{epi_ticker} (Epicenter)" if epi_ticker else "Epicenter (N/A)", value=bool(epi_ticker), disabled=not bool(epi_ticker))
    show_eq    = t3.checkbox(eq_label, value=bool(eq_ticker), disabled=not bool(eq_ticker))
    show_fast  = t4.checkbox(f"Show {fast_ma} DMA", value=False)
    show_slow  = t5.checkbox(f"Show {slow_ma} DMA", value=True)
    can_ratio  = bool((epi_ticker and show_epi) or (eq_ticker and show_eq))
    show_ratio = t6.checkbox("Show Ratio Sub-Panel", value=can_ratio, disabled=not can_ratio)

    df_full = load_overlay_data(broad_ticker, epi_ticker, eq_ticker, start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
    if df_full.empty or broad_ticker not in df_full.columns:
        st.error(f"Could not load sufficient data for {broad_ticker} in this date range.")
        return

    # Compute MAs on full warmup history before slicing
    ma_dict = {}
    active_tks = [t for t in [broad_ticker, epi_ticker, eq_ticker] if t and t in df_full.columns]
    for tk in active_tks:
        ma_dict[f"{tk}_FAST"] = df_full[tk].rolling(int(fast_ma)).mean()
        ma_dict[f"{tk}_SLOW"] = df_full[tk].rolling(int(slow_ma)).mean()
    df_full = pd.concat([df_full, pd.DataFrame(ma_dict, index=df_full.index)], axis=1)

    df = df_full.loc[(df_full.index >= pd.Timestamp(start_dt)) & (df_full.index <= pd.Timestamp(end_dt))].dropna(subset=[broad_ticker])
    if len(df) < 5:
        st.warning("Not enough trading days in the selected window.")
        return

    # --- BUILD PLOTLY FIGURE ---
    plot_ratio = show_ratio and can_ratio
    rows = 2 if plot_ratio else 1
    row_heights = [0.72, 0.28] if plot_ratio else [1.0]
    titles = (
        ("Normalized Price & Moving Averages", f"Relative Strength vs {broad_ticker} (Indexed = 100)")
        if plot_ratio else ("Normalized Price & Moving Averages",)
    )

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=row_heights, subplot_titles=titles)

    series_cfg = [
        (broad_ticker, f"{broad_ticker} (Broad)", "#3b82f6", show_broad),
        (epi_ticker, f"{epi_ticker} (Epicenter)", "#f97316", bool(epi_ticker and show_epi and epi_ticker in df.columns)),
        (eq_ticker, eq_label, "#22c55e", bool(eq_ticker and show_eq and eq_ticker in df.columns)),
    ]

    for tk, name, color, enabled in series_cfg:
        if not enabled or tk not in df.columns:
            continue
        s = df[tk].dropna()
        if s.empty:
            continue
        if y_mode == "Indexed (Start = 100)":
            base = float(s.iloc[0])
            y_px   = (df[tk] / base) * 100.0
            y_fast = (df[f"{tk}_FAST"] / base) * 100.0
            y_slow = (df[f"{tk}_SLOW"] / base) * 100.0
        else:
            peak   = df[tk].cummax()
            y_px   = (df[tk] / peak - 1.0) * 100.0
            y_fast = (df[f"{tk}_FAST"] / peak - 1.0) * 100.0
            y_slow = (df[f"{tk}_SLOW"] / peak - 1.0) * 100.0

        fig.add_trace(go.Scatter(x=df.index, y=y_px, name=name, line=dict(color=color, width=1.8)), row=1, col=1)
        if show_fast:
            fig.add_trace(go.Scatter(x=df.index, y=y_fast, name=f"{tk} {fast_ma} DMA", line=dict(color=color, width=1.0, dash="dash"), opacity=0.7), row=1, col=1)
        if show_slow:
            fig.add_trace(go.Scatter(x=df.index, y=y_slow, name=f"{tk} {slow_ma} DMA", line=dict(color=color, width=1.1, dash="dot"), opacity=0.75), row=1, col=1)

    if plot_ratio:
        if epi_ticker and show_epi and epi_ticker in df.columns:
            epi_rat = (df[epi_ticker] / df[broad_ticker]).dropna()
            if not epi_rat.empty:
                epi_rat = (epi_rat / epi_rat.iloc[0]) * 100.0
                fig.add_trace(go.Scatter(x=epi_rat.index, y=epi_rat, name=f"{epi_ticker} / {broad_ticker}", line=dict(color="#f97316", width=1.6)), row=2, col=1)

        if eq_ticker and show_eq and eq_ticker in df.columns:
            eq_rat = (df[eq_ticker] / df[broad_ticker]).dropna()
            if not eq_rat.empty:
                eq_rat = (eq_rat / eq_rat.iloc[0]) * 100.0
                fig.add_trace(go.Scatter(x=eq_rat.index, y=eq_rat, name=f"{eq_ticker} / {broad_ticker}", line=dict(color="#22c55e", width=1.6)), row=2, col=1)

        fig.add_hline(y=100, line_dash="dash", line_color="#9ca3af", line_width=1, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=640 if plot_ratio else 480,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.5, xanchor="center"),
    )
    fig.update_yaxes(title_text="Index (100)" if y_mode == "Indexed (Start = 100)" else "Drawdown (%)", row=1, col=1)
    st.plotly_chart(fig, width="stretch", theme=None)

render_epicenter_overlay()
