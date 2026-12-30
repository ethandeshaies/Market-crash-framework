import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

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
TBILL_TICKERS = {"SGOV", "BIL"}


def _fmt_dollars(val: float) -> str:
    av = abs(val)
    if av >= 1e9:
        return f"${av / 1e9:.1f}bn"
    if av >= 1e6:
        return f"${av / 1e6:.0f}m"
    return f"${av / 1e3:.0f}k"


@st.cache_data(ttl=3600, show_spinner="Downloading ETF flow history...")
def load_daily_flow_data():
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
    mfm_raw = (((close - low) - (high - close)) / hl_range).clip(-1.0, 1.0).fillna(0.0)

    # Demeaned MFM strips out structural Close==High drift (e.g., T-bill daily interest accrual)
    mfm_demean = (mfm_raw - mfm_raw.rolling(252, min_periods=20).mean()).fillna(0.0)

    dvol_raw = mfm_raw * close * vol
    dvol_demean = mfm_demean * close * vol
    last_trading_day = close.dropna(how="all").index[-1]
    return dvol_raw, dvol_demean, close, last_trading_day


def aggregate_timeframe(signed_dvol: pd.DataFrame, close: pd.DataFrame, timeframe: str, last_dt: pd.Timestamp):
    if timeframe == "Week":
        flow = signed_dvol.resample("W-FRI").sum(min_count=1)
        px = close.resample("W-FRI").last()
        ret = px.pct_change(fill_method=None) * 100.0
        valid = flow.notna().sum(axis=1) >= 4
        flow, ret = flow.loc[valid], ret.loc[valid]

        headers, labels = [], []
        for i, dt in enumerate(flow.index):
            is_last = (i == len(flow) - 1)
            disp_dt = min(dt, last_dt) if is_last else dt
            prefix = "Current week to " if is_last else "Week to "
            headers.append(f"{prefix}{disp_dt.strftime('%d %B %Y')}")
            labels.append(f"Week ending {disp_dt.strftime('%Y-%m-%d')} ({int(flow.iloc[i].notna().sum())} ETFs)")
        return flow, ret, headers, labels

    elif timeframe == "Month":
        p_idx = signed_dvol.index.to_period("M")
        flow = signed_dvol.groupby(p_idx).sum(min_count=1)
        px = close.groupby(p_idx).last()
        ret = px.pct_change(fill_method=None) * 100.0
        valid = flow.notna().sum(axis=1) >= 4
        flow, ret = flow.loc[valid], ret.loc[valid]

        headers = [f"Month of {p.strftime('%B %Y')}" for p in flow.index]
        labels = [f"{p.strftime('%B %Y')} ({int(flow.iloc[i].notna().sum())} ETFs)" for i, p in enumerate(flow.index)]
        return flow, ret, headers, labels

    elif timeframe == "Year":
        p_idx = signed_dvol.index.to_period("Y")
        flow = signed_dvol.groupby(p_idx).sum(min_count=1)
        px = close.groupby(p_idx).last()
        ret = px.pct_change(fill_method=None) * 100.0
        valid = flow.notna().sum(axis=1) >= 4
        flow, ret = flow.loc[valid], ret.loc[valid]

        headers = [f"Year of {p.year}" for p in flow.index]
        labels = [f"{p.year} ({int(flow.iloc[i].notna().sum())} ETFs)" for i, p in enumerate(flow.index)]
        return flow, ret, headers, labels

    else:  # "3 Years"
        p_idx = signed_dvol.index.to_period("Y")
        yr_flow = signed_dvol.groupby(p_idx).sum(min_count=1)
        yr_px = close.groupby(p_idx).last()

        flow = yr_flow.rolling(3, min_periods=1).sum()
        ret = yr_px.pct_change(3, fill_method=None) * 100.0
        valid = (flow.notna().sum(axis=1) >= 4) & (np.arange(len(flow)) >= 2)
        flow, ret = flow.loc[valid], ret.loc[valid]

        headers = [f"3 Years: {p.year - 2}–{p.year}" for p in flow.index]
        labels = [f"{p.year - 2}–{p.year} ({int(flow.iloc[i].notna().sum())} ETFs)" for i, p in enumerate(flow.index)]
        return flow, ret, headers, labels


def build_rotation_sankey(period_series: pd.Series) -> go.Figure:
    s = period_series.dropna()
    s = s[s.abs() > 1e5]

    outflows = s[s < 0].abs().sort_values(ascending=False)
    inflows = s[s > 0].sort_values(ascending=False)

    total_out = float(outflows.sum())
    total_in = float(inflows.sum())
    net_diff = total_in - total_out

    left_items = [
        (f"{ETF_LABELS[t]} <b>{_fmt_dollars(v)}</b>", float(v), "#c92a2a", "rgba(201, 42, 42, 0.38)")
        for t, v in outflows.items()
    ]
    if net_diff > 1e5:
        left_items.append(
            (f"From outside these funds <b>{_fmt_dollars(net_diff)}</b>", net_diff, "#868e96", "rgba(134, 142, 150, 0.35)")
        )

    right_items = [
        (f"{ETF_LABELS[t]} <b>{_fmt_dollars(v)}</b>", float(v), "#2b8a3e", "rgba(43, 138, 62, 0.38)")
        for t, v in inflows.items()
    ]
    if net_diff < -1e5:
        right_items.append(
            (f"To outside these funds <b>{_fmt_dollars(abs(net_diff))}</b>", abs(net_diff), "#868e96", "rgba(134, 142, 150, 0.35)")
        )

    labels, node_colors, node_x, node_y = [], [], [], []
    sources, targets, values, link_colors = [], [], [], []

    center_idx = len(left_items)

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
        height=640,
        margin=dict(l=20, r=20, t=55, b=20),
        font=dict(size=13),
        annotations=[
            dict(text="<b>Money out of</b>", x=0.22, y=1.06, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#c92a2a")),
            dict(text="<b>Money into</b>", x=0.78, y=1.06, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#2b8a3e")),
        ],
    )
    return fig


def render_sector_rotation_tab():
    st.subheader("Sector & Asset Rotation Flow")
    st.caption(
        "Proxy based on **Signed Dollar Volume** (Chaikin Money Flow Multiplier × Close × Volume). "
        "Demeaning strips out structural Close=High drift (such as daily T-bill interest accrual)."
    )

    dvol_raw, dvol_demean, close, last_dt = load_daily_flow_data()

    # Controls row: Timeframe + T-bill & Demean toggles
    ctrl1, ctrl2, ctrl3 = st.columns([2.4, 1.3, 1.5])
    with ctrl1:
        tf = st.radio(
            "Timeframe",
            options=["Week", "Month", "Year", "3 Years"],
            horizontal=True,
            label_visibility="collapsed",
            key="rot_timeframe",
        )
    with ctrl2:
        include_tbills = st.checkbox("Include T-bills (SGOV/BIL)", value=False, key="rot_inc_tbills")
    with ctrl3:
        use_demean = st.checkbox("Demean Flow (Strip Drift)", value=True, key="rot_demean")

    active_dvol = dvol_demean if use_demean else dvol_raw
    if not include_tbills:
        keep_cols = [c for c in active_dvol.columns if c not in TBILL_TICKERS]
        active_dvol = active_dvol[keep_cols]
        active_close = close[keep_cols]
    else:
        active_close = close

    flow_df, ret_df, headers, drop_labels = aggregate_timeframe(active_dvol, active_close, tf, last_dt)
    max_idx = len(flow_df) - 1
    jump_key = f"rot_jump_{tf}"

    # Reset pointer to latest period whenever timeframe changes
    if st.session_state.get("rot_last_tf") != tf:
        st.session_state["rot_period_idx"] = max_idx
        st.session_state[jump_key] = max_idx
        st.session_state["rot_last_tf"] = tf

    if "rot_period_idx" not in st.session_state:
        st.session_state["rot_period_idx"] = max_idx
    st.session_state["rot_period_idx"] = int(np.clip(st.session_state["rot_period_idx"], 0, max_idx))

    if jump_key not in st.session_state or st.session_state[jump_key] not in range(max_idx + 1):
        st.session_state[jump_key] = st.session_state["rot_period_idx"]

    def _prev():
        new_i = max(0, st.session_state["rot_period_idx"] - 1)
        st.session_state["rot_period_idx"] = new_i
        st.session_state[jump_key] = new_i

    def _next():
        new_i = min(max_idx, st.session_state["rot_period_idx"] + 1)
        st.session_state["rot_period_idx"] = new_i
        st.session_state[jump_key] = new_i

    def _jump():
        val = st.session_state.get(jump_key)
        if val is not None:
            st.session_state["rot_period_idx"] = int(np.clip(int(val), 0, max_idx))

    idx = st.session_state["rot_period_idx"]
    prev_lbl = f"← {tf} before" if tf != "3 Years" else "← 1Y earlier"
    next_lbl = f"{tf} after →" if tf != "3 Years" else "1Y later →"

    c1, c2, c3 = st.columns([1.2, 3.6, 1.2])
    with c1:
        st.button(prev_lbl, on_click=_prev, disabled=(idx == 0), use_container_width=True)
    with c2:
        st.markdown(f"<h4 style='text-align:center; margin:4px 0 0 0;'>{headers[idx]}</h4>", unsafe_allow_html=True)
    with c3:
        st.button(next_lbl, on_click=_next, disabled=(idx == max_idx), use_container_width=True)

    st.selectbox(
        "Jump to period",
        options=list(range(max_idx, -1, -1)),
        format_func=lambda i: drop_labels[i],
        key=jump_key,
        on_change=_jump,
        label_visibility="collapsed",
    )

    row_flow = flow_df.iloc[idx]
    fig = build_rotation_sankey(row_flow)
    st.plotly_chart(fig, use_container_width=True)

    tbl = pd.DataFrame({
        "ETF": [ETF_LABELS[t] for t in row_flow.dropna().index],
        f"{tf} Flow ($M)": (row_flow.dropna() / 1e6).round(1),
        f"{tf} Return (%)": ret_df.iloc[idx].reindex(row_flow.dropna().index).round(2),
    }).sort_values(f"{tf} Flow ($M)", ascending=False)

    st.dataframe(tbl, use_container_width=True, hide_index=True)


render_sector_rotation_tab()
