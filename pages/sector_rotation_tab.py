import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# Exact 17-ETF universe from your rotation chart
ETF_LABELS = {
    "SGOV": "T-bills SGOV",
    "BIL":  "T-bills BIL",
    "TLT":  "Long Treasuries TLT",
    "GLD":  "Gold GLD",
    "XLF":  "Financials XLF",
    "KRE":  "Regional banks KRE",
    "XLK":  "Technology XLK",
    "XLV":  "Health care XLV",
    "XLY":  "Consumer discretionary XLY",
    "XLP":  "Consumer staples XLP",
    "XLC":  "Communications XLC",
    "XLE":  "Energy XLE",
    "XLI":  "Industrials XLI",
    "XLB":  "Materials XLB",
    "XLRE": "Real estate XLRE",
    "XLU":  "Utilities XLU",
    "IBB":  "Biotech IBB",
}


def _fmt_dollars(val: float) -> str:
    av = abs(val)
    if av >= 1e9:
        return f"${av / 1e9:.1f}bn"
    if av >= 1e6:
        return f"${av / 1e6:.0f}m"
    return f"${av / 1e3:.0f}k"


@st.cache_data(ttl=3600, show_spinner="Downloading ETF flow history...")
def load_weekly_flow_data():
    tickers = list(ETF_LABELS.keys())
    raw = yf.download(tickers, start="1999-01-01", auto_adjust=True, progress=False)

    close = raw["Close"].copy()
    high = raw["High"].copy()
    low = raw["Low"].copy()
    vol = raw["Volume"].copy()

    for df in (close, high, low, vol):
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()

    # Daily Chaikin Money Flow Multiplier: [(C - L) - (H - C)] / (H - L) in [-1, 1]
    hl_range = (high - low).replace(0, np.nan)
    mfm = (((close - low) - (high - close)) / hl_range).clip(-1.0, 1.0).fillna(0.0)

    # Signed Dollar Volume ($)
    signed_dvol = mfm * close * vol

    # Weekly aggregates (week ending Friday; min_count=1 keeps pre-inception ETFs as NaN)
    wk_flow = signed_dvol.resample("W-FRI").sum(min_count=1)
    wk_ret = close.resample("W-FRI").last().pct_change(fill_method=None) * 100.0
    wk_flow_4w = wk_flow.rolling(4, min_periods=1).sum()

    # Keep only weeks with at least 4 active ETFs
    valid_weeks = wk_flow.notna().sum(axis=1) >= 4
    wk_flow = wk_flow.loc[valid_weeks]
    wk_ret = wk_ret.reindex(wk_flow.index)
    wk_flow_4w = wk_flow_4w.reindex(wk_flow.index)

    last_trading_day = close.dropna(how="all").index[-1]
    return wk_flow, wk_ret, wk_flow_4w, last_trading_day


def build_rotation_sankey(week_series: pd.Series) -> go.Figure:
    s = week_series.dropna()
    s = s[s.abs() > 1e5]  # drop near-zero noise

    outflows = s[s < 0].abs().sort_values(ascending=False)
    inflows = s[s > 0].sort_values(ascending=False)

    total_out = float(outflows.sum())
    total_in = float(inflows.sum())
    net_diff = total_in - total_out

    # Left nodes (red outflows + optional gray balancing node)
    left_items = [(f"{ETF_LABELS[t]} <b>{_fmt_dollars(v)}</b>", float(v), "#c92a2a", "rgba(201, 42, 42, 0.38)")
                  for t, v in outflows.items()]
    if net_diff > 1e5:
        left_items.append((f"From outside these funds <b>{_fmt_dollars(net_diff)}</b>", net_diff, "#868e96", "rgba(134, 142, 150, 0.35)"))

    # Right nodes (green inflows + optional gray balancing node)
    right_items = [(f"{ETF_LABELS[t]} <b>{_fmt_dollars(v)}</b>", float(v), "#2b8a3e", "rgba(43, 138, 62, 0.38)")
                   for t, v in inflows.items()]
    if net_diff < -1e5:
        right_items.append((f"To outside these funds <b>{_fmt_dollars(abs(net_diff))}</b>", abs(net_diff), "#868e96", "rgba(134, 142, 150, 0.35)"))

    # Build node arrays: [Left Nodes..., Center Spine, Right Nodes...]
    labels, node_colors, node_x, node_y = [], [], [], []
    sources, targets, values, link_colors = [], [], [], []

    n_left = len(left_items)
    center_idx = n_left

    # Compute proportional Y positions so top-to-bottom sorting stays exact
    left_tot = sum(x[1] for x in left_items) or 1.0
    cum = 0.0
    for idx, (lbl, val, ncol, lcol) in enumerate(left_items):
        mid = (cum + val / 2.0) / left_tot
        cum += val
        labels.append(lbl)
        node_colors.append(ncol)
        node_x.append(0.26)
        node_y.append(float(np.clip(0.02 + 0.96 * mid, 0.01, 0.99)))
        sources.append(idx)
        targets.append(center_idx)
        values.append(val)
        link_colors.append(lcol)

    # Center Spine
    labels.append("")
    node_colors.append("#212529")
    node_x.append(0.50)
    node_y.append(0.50)

    right_tot = sum(x[1] for x in right_items) or 1.0
    cum = 0.0
    for j, (lbl, val, ncol, lcol) in enumerate(right_items):
        r_idx = center_idx + 1 + j
        mid = (cum + val / 2.0) / right_tot
        cum += val
        labels.append(lbl)
        node_colors.append(ncol)
        node_x.append(0.74)
        node_y.append(float(np.clip(0.02 + 0.96 * mid, 0.01, 0.99)))
        sources.append(center_idx)
        targets.append(r_idx)
        values.append(val)
        link_colors.append(lcol)

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                valueformat="$,.0f",
                node=dict(
                    pad=14,
                    thickness=14,
                    line=dict(width=0),
                    label=labels,
                    color=node_colors,
                    x=node_x,
                    y=node_y,
                    hovertemplate="%{label}<extra></extra>",
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color=link_colors,
                    hovertemplate="Flow: %{value}<extra></extra>",
                ),
            )
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        height=640,
        margin=dict(l=20, r=20, t=55, b=20),
        font=dict(size=13, color="#e6edf3"),
        annotations=[
            dict(text="<b>Money out of</b>", x=0.22, y=1.06, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#ff8787")),
            dict(text="<b>Money into</b>", x=0.78, y=1.06, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#69db7c")),
        ],
    )
    return fig


def render_sector_rotation_tab():
    st.subheader("Weekly Sector & Asset Rotation Flow")
    st.caption(
        "Proxy based on **Weekly Signed Dollar Volume** (Chaikin Money Flow Multiplier × Close × Volume) "
        "across 17 sector & macro ETFs. Measures weekly buying/selling pressure rather than official issuer creation/redemption units."
    )

    wk_flow, wk_ret, wk_flow_4w, last_dt = load_weekly_flow_data()
    weeks = wk_flow.index
    max_idx = len(weeks) - 1

    # Initialize to current (most recent) week
    if "rot_week_idx" not in st.session_state:
        st.session_state["rot_week_idx"] = max_idx
    st.session_state["rot_week_idx"] = int(np.clip(st.session_state["rot_week_idx"], 0, max_idx))

    def _prev_week():
        st.session_state["rot_week_idx"] = max(0, st.session_state["rot_week_idx"] - 1)

    def _next_week():
        st.session_state["rot_week_idx"] = min(max_idx, st.session_state["rot_week_idx"] + 1)

    def _jump_week():
        st.session_state["rot_week_idx"] = int(st.session_state["rot_week_jump"])

    # Navigation Bar: [ ← Week before ]   Week to DD Month YYYY   [ Week after → ]
    idx = st.session_state["rot_week_idx"]
    cur_wk = weeks[idx]
    disp_dt = min(cur_wk, last_dt) if idx == max_idx else cur_wk
    wk_tag = "Current week to " if idx == max_idx else "Week to "

    c1, c2, c3 = st.columns([1.2, 3.6, 1.2])
    with c1:
        st.button("← Week before", on_click=_prev_week, disabled=(idx == 0), use_container_width=True)
    with c2:
        st.markdown(
            f"<h4 style='text-align:center; margin:4px 0 0 0;'>{wk_tag}{disp_dt.strftime('%d %B %Y')}</h4>",
            unsafe_allow_html=True,
        )
    with c3:
        st.button("Week after →", on_click=_next_week, disabled=(idx == max_idx), use_container_width=True)

    # Quick Historical Jump (so you don't have to click back hundreds of weeks)
    st.selectbox(
        "Jump to any historical week",
        options=list(range(max_idx, -1, -1)),
        index=max_idx - idx,
        format_func=lambda i: f"Week ending {weeks[i].strftime('%Y-%m-%d')} ({int(wk_flow.iloc[i].notna().sum())} ETFs)",
        key="rot_week_jump",
        on_change=_jump_week,
        label_visibility="collapsed",
    )

    # Sankey Chart
    row_flow = wk_flow.iloc[idx]
    fig = build_rotation_sankey(row_flow)
    st.plotly_chart(fig, use_container_width=True)

    # Underlying Breakdown Table
    tbl = pd.DataFrame({
        "ETF": [ETF_LABELS[t] for t in row_flow.dropna().index],
        "Weekly Flow ($M)": (row_flow.dropna() / 1e6).round(1),
        "4-Week Flow ($M)": (wk_flow_4w.iloc[idx].reindex(row_flow.dropna().index) / 1e6).round(1),
        "Weekly Return (%)": wk_ret.iloc[idx].reindex(row_flow.dropna().index).round(2),
    }).sort_values("Weekly Flow ($M)", ascending=False)

    st.dataframe(tbl, use_container_width=True, hide_index=True)


render_sector_rotation_tab()
