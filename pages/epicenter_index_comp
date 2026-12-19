import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta

st.set_page_config(layout="wide", page_title="3-Layer Bear Market Overlay")
st.title("Epicenter vs. SPY vs. Equal-Weight (RSP) Overlay")

# --- 1. Controls ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    regime = st.selectbox(
        "Historical Regime",
        ["2026 Current", "2022 Rate Bear", "2007-2009 GFC", "Custom"]
    )
    presets = {
        "2026 Current": ("2026-07-01", "2026-12-31", "SMH"),
        "2022 Rate Bear": ("2022-01-03", "2022-12-30", "QQQ"),
        "2007-2009 GFC": ("2007-06-01", "2009-06-01", "XLF"),
        "Custom": ("2025-01-01", "2026-12-31", "QQQ"),
    }
    def_start, def_end, def_epi = presets[regime]

with col2:
    epicenter_ticker = st.text_input("Epicenter Ticker", value=def_epi).upper()
    view_mode = st.radio("Y-Axis Mode", ["Indexed (Start = 100)", "% Drawdown from Peak"], horizontal=True)

with col3:
    start_date = pd.to_datetime(st.date_input("Start Date", pd.to_datetime(def_start)))
    end_date = pd.to_datetime(st.date_input("End Date", pd.to_datetime(def_end)))

with col4:
    ma_fast = st.number_input("Fast MA (T1)", min_value=5, max_value=200, value=50, step=5)
    ma_slow = st.number_input("Slow MA (T2)", min_value=10, max_value=300, value=200, step=10)

# --- 2. Layer & MA Toggles ---
st.markdown("#### Display Toggles")
t1, t2, t3, t4, t5, t6 = st.columns(6)
show_spy = t1.checkbox("SPY (Cap-Weight)", value=True)
show_epi = t2.checkbox(f"{epicenter_ticker} (Epicenter)", value=True)
show_rsp = t3.checkbox("RSP (Equal-Weight)", value=False)  # Default 2 on to avoid clutter
show_ma1 = t4.checkbox(f"Show {ma_fast} DMA", value=True)
show_ma2 = t5.checkbox(f"Show {ma_slow} DMA", value=False)
show_ratios = t6.checkbox("Show Ratio Sub-Panel", value=True)

# --- 3. Fetch Data (with 300-day buffer for MAs) ---
@st.cache_data(ttl=3600)
def load_prices(tickers, start, end):
    buf_start = start - timedelta(days=320)
    raw = yf.download(tickers, start=buf_start, end=end, auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    return closes.dropna(how="all").ffill()

tickers = ["SPY", "RSP", epicenter_ticker]
df = load_prices(tickers, start_date, end_date)

# Calculate MAs on full buffered data
mas_fast = df.rolling(ma_fast).mean()
mas_slow = df.rolling(ma_slow).mean()

# Slice to display window
mask = (df.index >= start_date) & (df.index <= end_date)
df_view = df.loc[mask]
ma1_view = mas_fast.loc[mask]
ma2_view = mas_slow.loc[mask]

# Normalize price & MAs using the exact same denominator
def normalize(price_s, ma1_s, ma2_s, mode):
    if mode == "Indexed (Start = 100)":
        base = price_s.iloc[0]
        return (price_s / base) * 100, (ma1_s / base) * 100, (ma2_s / base) * 100
    else:
        peak = price_s.cummax()
        return (price_s / peak - 1) * 100, (ma1_s / peak - 1) * 100, (ma2_s / peak - 1) * 100

# --- 4. Build Plotly Chart ---
rows = 2 if show_ratios else 1
row_heights = [0.72, 0.28] if show_ratios else [1.0]

fig = make_subplots(
    rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
    row_heights=row_heights,
    subplot_titles=("Normalized Price & Moving Averages", "Relative Strength Ratios (Indexed = 100)") if show_ratios else ("Normalized Price & Moving Averages",)
)

layers = [
    ("SPY", show_spy, "#1f77b4", "SPY"),
    (epicenter_ticker, show_epi, "#ff7f0e", f"{epicenter_ticker} (Epicenter)"),
    ("RSP", show_rsp, "#2ca02c", "RSP (Equal-Weight)"),
]

for ticker, active, color, label in layers:
    if not active or ticker not in df_view.columns:
        continue
    p_norm, m1_norm, m2_norm = normalize(df_view[ticker], ma1_view[ticker], ma2_view[ticker], view_mode)
    
    # Price Line
    fig.add_trace(go.Scatter(
        x=df_view.index, y=p_norm, name=label,
        line=dict(color=color, width=2.2), legendgroup=ticker
    ), row=1, col=1)
    
    # Fast MA
    if show_ma1:
        fig.add_trace(go.Scatter(
            x=df_view.index, y=m1_norm, name=f"{ticker} {ma_fast} DMA",
            line=dict(color=color, width=1.2, dash="dash"), opacity=0.75, legendgroup=ticker
        ), row=1, col=1)
        
    # Slow MA
    if show_ma2:
        fig.add_trace(go.Scatter(
            x=df_view.index, y=m2_norm, name=f"{ticker} {ma_slow} DMA",
            line=dict(color=color, width=1.2, dash="dot"), opacity=0.6, legendgroup=ticker
        ), row=1, col=1)

# --- 5. Optional Ratio Sub-Panel ---
if show_ratios and "SPY" in df_view.columns:
    if epicenter_ticker in df_view.columns:
        epi_ratio = df_view[epicenter_ticker] / df_view["SPY"]
        epi_ratio = (epi_ratio / epi_ratio.iloc[0]) * 100
        fig.add_trace(go.Scatter(
            x=df_view.index, y=epi_ratio, name=f"{epicenter_ticker} / SPY",
            line=dict(color="#ff7f0e", width=1.8)
        ), row=2, col=1)

    if "RSP" in df_view.columns:
        rsp_ratio = df_view["RSP"] / df_view["SPY"]
        rsp_ratio = (rsp_ratio / rsp_ratio.iloc[0]) * 100
        fig.add_trace(go.Scatter(
            x=df_view.index, y=rsp_ratio, name="RSP / SPY",
            line=dict(color="#2ca02c", width=1.8)
        ), row=2, col=1)

    fig.add_hline(y=100, line_dash="dot", line_color="gray", row=2, col=1)

fig.update_layout(
    height=720 if show_ratios else 520,
    template="plotly_dark",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
fig.update_yaxes(title_text="Index (100)" if view_mode == "Indexed (Start = 100)" else "Drawdown (%)", row=1, col=1)

st.plotly_chart(fig, use_container_width=True)
