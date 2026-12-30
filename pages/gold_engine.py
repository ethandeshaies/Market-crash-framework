# ==============================================================================
# pages/2_gold_engine.py — SIMPLIFIED 3-BLOCK GOLD SECULAR-ENTRY ENGINE (v2.2)
# ==============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

COST_BPS = 0.10

GOLD_SIGNAL_GLOSSARY = {
    "Gold_Armed": {
        "role": "Tranche 1 (50% Entry)",
        "summary": "Initial GVZ liquidation flush — deploy first 50% at t+1 Open.",
        "rules": "(GLD < SMA50 or 10d drop <= -3%) & GVZ/GVZ_50D >= 1.25 & GVRP >= 4.0 (before GVZ rolls over)."
    },
    "Gold_GVZ_VRP": {
        "role": "Tranche 2 (Remaining 50%)",
        "summary": "Gold volatility flush rolls over — complete full position.",
        "rules": "Armed + GVZ wick <= -4%, OR Armed within last 5d + GVZ down-day + GLD up-day (15d cooldown)."
    },
    "Gold_CrossLiq": {
        "role": "Primary Margin-Call Flush",
        "summary": "Pre-pivot equity liquidation flush spilling into gold.",
        "rules": "Equity VIX/VIX3M >= 1.05 & GLD < SMA20 within last 5d + GVZ down-day + GLD up-day (15d cooldown)."
    },
    "Gold_3Way_RV": {
        "role": "★ High-Conviction Badge",
        "summary": "Rare extreme capitulation confluence (9.29 PF at 42d).",
        "rules": "5d confluence of GVZ rollover + GLD < 96% SMA50 + RSI(14) < 35 turn, gated by RV20 >= 16%."
    },
}


def _extract(raw: pd.DataFrame, field: str, ticker: str, idx=None) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(np.nan, index=idx) if idx is not None else pd.Series(dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0) and ticker in raw[field].columns:
            s = raw[field][ticker].dropna().copy()
        else:
            return pd.Series(np.nan, index=idx) if idx is not None else pd.Series(dtype=float)
    else:
        s = raw[field].dropna().copy() if field in raw.columns else pd.Series(dtype=float)
    s.index = pd.to_datetime(s.index.astype(str).str.slice(0, 10))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(idx).ffill() if idx is not None else s


def _calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).where(loss != 0, 100.0)


def _debounce(sig: pd.Series, cd: int = 15) -> pd.Series:
    arr = sig.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_i = -cd - 1
    for i, val in enumerate(arr):
        if val and (i - last_i) > cd:
            out[i] = True
            last_i = i
    return pd.Series(out, index=sig.index)


def _summarize(vals) -> dict:
    r = np.array(vals, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return {"N": 0, "Win%": "—", "Avg": "—", "Worst": "—", "PF": "—"}
    pos = r[r > 0].sum()
    neg = abs(r[r < 0].sum())
    pf = pos / neg if neg > 0 else np.inf
    return {
        "N": len(r),
        "Win%": f"{(r > 0).mean() * 100:.1f}%",
        "Avg": f"{r.mean():+.2f}%",
        "Worst": f"{r.min():+.2f}%",
        "PF": f"{pf:.2f}" if np.isfinite(pf) else "inf",
    }


@st.cache_data(ttl=3600, show_spinner="Fetching Gold & GVZ plumbing data...")
def load_gold_data() -> pd.DataFrame:
    tickers = ["GLD", "^GVZ", "^VIX", "^VIX3M", "GDX", "TIP"]
    raw = yf.download(tickers, start="2008-01-01", auto_adjust=False, progress=False)

    gld = _extract(raw, "Close", "GLD")
    d = pd.DataFrame(index=gld.index)
    d["GLD"] = gld
    d["GLD_O"] = _extract(raw, "Open", "GLD", d.index).fillna(d["GLD"])
    d["GLD_L"] = _extract(raw, "Low", "GLD", d.index).fillna(d["GLD"])
    d["GVZ"] = _extract(raw, "Close", "^GVZ", d.index)
    d["GVZ_H"] = _extract(raw, "High", "^GVZ", d.index).fillna(d["GVZ"])
    d["VIX"] = _extract(raw, "Close", "^VIX", d.index)
    d["VIX3M"] = _extract(raw, "Close", "^VIX3M", d.index)
    d["GDX"] = _extract(raw, "Close", "GDX", d.index)
    d["TIP"] = _extract(raw, "Close", "TIP", d.index)

    d["SMA20"] = d["GLD"].rolling(20).mean()
    d["SMA50"] = d["GLD"].rolling(50).mean()
    d["SMA200"] = d["GLD"].rolling(200).mean()
    d["GVZ_DMA50"] = d["GVZ"].rolling(50).mean()
    d["GVZ_Ratio"] = d["GVZ"] / d["GVZ_DMA50"]
    d["GVZ_WICK"] = (d["GVZ"] / d["GVZ_H"].replace(0, np.nan) - 1.0) * 100.0
    d["RV20"] = d["GLD"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    d["GVRP"] = d["GVZ"] - d["RV20"]
    d["VIX_Ratio"] = d["VIX"] / d["VIX3M"]
    d["RSI14"] = _calc_rsi(d["GLD"], 14)

    # Vol-Targeted Sizing strictly capped at 1.00x (zero -8% stop loss)
    d["Vol_Mult"] = (15.0 / d["RV20"].replace(0, np.nan)).clip(lower=0.25, upper=1.00)

    # Forward returns (realistic t+1 Open - 10 bps) for Audit Expander
    for h in [21, 42]:
        d[f"Ret_{h}d"] = (d["GLD_O"].shift(-(h + 1)) / d["GLD_O"].shift(-1) - 1.0) * 100.0 - COST_BPS

    # 3-Light Secular Lock-In Strip + Live Deltas
    gdx_gld = d["GDX"] / d["GLD"]
    d["TIP_5d_Pct"] = (d["TIP"] / d["TIP"].shift(5) - 1.0) * 100.0
    d["GDX_GLD_1d_Pct"] = (gdx_gld / gdx_gld.shift(1) - 1.0) * 100.0
    d["GLD_200D_Pct"] = (d["GLD"] / d["SMA200"] - 1.0) * 100.0

    d["TIP_Up5d"] = d["TIP"] > d["TIP"].shift(5)
    d["GDX_GLD_Up"] = gdx_gld > gdx_gld.shift(1)
    d["GLD_Above_200D"] = d["GLD"] > d["SMA200"]
    d["LockIn_Count"] = d["TIP_Up5d"].astype(int) + d["GDX_GLD_Up"].astype(int) + d["GLD_Above_200D"].astype(int)

    # Entry Engines (with critical downside gate to prevent buying blow-off tops)
    up_day = d["GLD"] > d["GLD"].shift(1)
    gvz_dn = d["GVZ"] < d["GVZ"].shift(1)
    down_gate = (d["GLD"] < d["SMA50"]) | (d["GLD"].pct_change(10) <= -0.03)

    arm_gvz = down_gate & (d["GVZ_Ratio"] >= 1.25) & (d["GVRP"] >= 4.0)
    d["GVZ_Flush_Zone"] = (d["GVZ_Ratio"] >= 1.25) & (d["GVRP"] >= 4.0)
    d["Gold_Armed"] = _debounce(arm_gvz & ~(d["GVZ_WICK"] <= -4.0) & ~gvz_dn, 15)
    d["Gold_GVZ_VRP"] = _debounce(
        (arm_gvz & (d["GVZ_WICK"] <= -4.0)) |
        (arm_gvz.rolling(5).max().fillna(0).astype(bool) & gvz_dn & up_day), 15
    )

    arm_liq = (d["VIX_Ratio"] >= 1.05) & (d["GLD"] < d["SMA20"])
    d["Gold_CrossLiq"] = _debounce(arm_liq.rolling(5).max().fillna(0).astype(bool) & gvz_dn & up_day, 15)

    g_vix = (down_gate & (d["GVZ_Ratio"].shift(1) >= 1.20) & (d["GVZ"].pct_change() < -0.03) & up_day).rolling(5).max().fillna(0).astype(bool)
    g_str = ((d["GLD"].shift(1) < d["SMA50"].shift(1) * 0.96) & up_day).rolling(5).max().fillna(0).astype(bool)
    g_rsi = ((d["RSI14"].shift(1) < 35.0) & (d["RSI14"] > d["RSI14"].shift(1)) & up_day).rolling(5).max().fillna(0).astype(bool)
    d["Gold_3Way_RV"] = _debounce(g_vix & g_str & g_rsi, 15) & (d["RV20"] >= 16.0)

    return d


def render_gold_tab():
    st.title("Gold Secular-Entry Engine (v2.2)")
    d = load_gold_data()
    latest = d.iloc[-1]
    latest_date = d.index[-1].strftime("%Y-%m-%d")

    recent_21d = d.tail(21)
    recent_5d = d.tail(5)
    triggered_now = bool(latest["Gold_GVZ_VRP"]) or bool(latest["Gold_CrossLiq"])
    armed_now = bool(latest["Gold_Armed"])
    recent_entry = recent_21d["Gold_Armed"].any() or recent_21d["Gold_GVZ_VRP"].any() or recent_21d["Gold_CrossLiq"].any()
    high_conv_star = "  ★ **HIGH CONVICTION (`Gold_3Way_RV`)**" if bool(latest["Gold_3Way_RV"]) else ""

    # Find most recent signal across all 4 engines for FLAT banner context
    all_sig_cols = ["Gold_Armed", "Gold_GVZ_VRP", "Gold_CrossLiq", "Gold_3Way_RV"]
    any_sig_mask = d[all_sig_cols].fillna(False).any(axis=1)
    last_sig_note = ""
    if any_sig_mask.any():
        last_dt = d.index[any_sig_mask][-1]
        last_pos = d.index.get_loc(last_dt)
        td_ago = (len(d) - 1) - last_pos
        fired_names = [c for c in all_sig_cols if bool(d.loc[last_dt, c])]
        last_sig_note = f" | Last signal: `{' + '.join(fired_names)}` on {last_dt.strftime('%Y-%m-%d')} ({td_ago}d ago)"

    # Lock Tranche 2 Undercut Level to most recent Armed/Triggered bar in last 5 trading days
    entry_cols = ["Gold_Armed", "Gold_GVZ_VRP", "Gold_CrossLiq"]
    recent_anchor = None
    for idx_pos, (dt, row) in enumerate(recent_5d.iterrows()):
        if any(bool(row[c]) for c in entry_cols):
            recent_anchor = (dt, row, (len(recent_5d) - 1) - idx_pos)

    if recent_anchor is not None:
        anc_dt, anc_row, days_ago = recent_anchor
        t2_price = f"${anc_row['GLD_L']:.2f}"
        t2_sub = f"Locked to {anc_dt.strftime('%Y-%m-%d')} (Day {days_ago + 1}/5)"
    else:
        t2_price = None
        t2_sub = None

    # --------------------------------------------------------------------------
    # BLOCK 1: 4-STATE TOP BANNER
    # --------------------------------------------------------------------------
    if triggered_now:
        src = " + ".join([s for s in ["Gold_GVZ_VRP", "Gold_CrossLiq"] if bool(latest[s])])
        st.success(
            f"🟢 **TRIGGERED — DEPLOY REMAINING 50% ({latest_date}):** `{src}` fired.{high_conv_star} "
            f"Complete position at next Open (t+1) using **{latest['Vol_Mult']:.2f}x** Vol-Target Size. Zero `-8%` stop loss."
        )
    elif armed_now:
        undercut_str = t2_price if t2_price else f"${latest['GLD_L']:.2f}"
        st.warning(
            f"🟡 **ARMED — DEPLOY 50% TRANCHE 1 ({latest_date}):** `GVZ` liquidation flush is live "
            f"(`GVZ/50D = {latest['GVZ_Ratio']:.2f}x`, `GVRP = {latest['GVRP']:.1f}`).{high_conv_star} "
            f"Enter 50% at t+1 Open; hold remaining 50% for Triggered rollover or undercut below **{undercut_str}**."
        )
    elif recent_entry and int(latest["LockIn_Count"]) >= 2 and bool(latest["GLD_Above_200D"]):
        st.info(
            f"🔵 **SECULAR LOCK-IN — CORE HOLD ({latest_date}):** Recent entry confirmed by **{int(latest['LockIn_Count'])}/3** "
            f"Secular Lock-In lights with `GLD > 200-DMA`. Drop the 21/42-day timer and hold for the secular run."
        )
    else:
        st.info(
            f"⚪ **FLAT ({latest_date})** — No active `GVZ` liquidation flush or equity margin-call washout. "
            f"GLD: **${latest['GLD']:.2f}** | 200-DMA: **${latest['SMA200']:.2f}**{last_sig_note}"
        )

    # --------------------------------------------------------------------------
    # BLOCK 2: ENTRY ENGINES & EXECUTION READOUT
    # --------------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Vol-Target Size (15%/RV20)",
        f"{latest['Vol_Mult']:.2f}x",
        f"RV20: {latest['RV20']:.1f}% (Max 1.0x)",
        delta_color="off",
    )
    if t2_price is not None:
        c2.metric("Tranche 2 Undercut Level", t2_price, t2_sub, delta_color="off")
    else:
        dist_200 = latest["GLD_200D_Pct"]
        c2.metric(
            "GLD vs. 200-DMA",
            f"{dist_200:+.1f}%",
            f"200-DMA: ${latest['SMA200']:.2f} (No Active 5d T1)",
            delta_color="off",
        )
    c3.metric(
        "GVZ / 50-DMA Ratio",
        f"{latest['GVZ_Ratio']:.2f}x",
        f"GVRP: {latest['GVRP']:+.1f} (Arm >= 1.25x / +4)",
        delta_color="normal" if (latest["GVZ_Ratio"] >= 1.25 and latest["GVRP"] >= 4.0) else "off",
    )
    horizon_lbl = "42d Bull / Core Hold" if bool(latest["GLD_Above_200D"]) else "21d Tactical Bounce"
    c4.metric(
        "Secular Regime Horizon",
        horizon_lbl,
        "Risk: 50/50 Tranche (No -8% SL)",
        delta_color="off",
    )

    # --------------------------------------------------------------------------
    # BLOCK 3: 3-LIGHT SECULAR LOCK-IN STRIP (WITH LIVE VALUES)
    # --------------------------------------------------------------------------
    st.markdown("### Secular Lock-In Strip (Hold Confirmation)")
    l1, l2, l3 = st.columns(3)
    l1.markdown(
        f"{'🟢' if bool(latest['TIP_Up5d']) else '⚪'} **TIP Up 5d** (`{latest['TIP_5d_Pct']:+.2f}%`) "
        f"*(Real Yields Easing — 12.65 PF)*"
    )
    l2.markdown(
        f"{'🟢' if bool(latest['GDX_GLD_Up']) else '⚪'} **GDX / GLD Up** (`{latest['GDX_GLD_1d_Pct']:+.2f}%`) "
        f"*(Miners Leading — 2.10 PF)*"
    )
    l3.markdown(
        f"{'🟢' if bool(latest['GLD_Above_200D']) else '⚪'} **GLD Above 200-DMA** (`{latest['GLD_200D_Pct']:+.1f}%`) "
        f"*(Secular Trend Reclaimed — 4.76 PF)*"
    )

    # Interactive Chart (3-Year Default)
    lookback = st.slider("Gold Chart Window (Years)", min_value=1, max_value=15, value=3, key="gold_lookback")
    plot_df = d.loc[d.index >= d.index[-1] - pd.DateOffset(years=lookback)]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.70, 0.30])
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["GLD"], name="GLD", line=dict(color="#FBBF24", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA200"], name="200-DMA", line=dict(color="#3B82F6", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA50"], name="50-DMA", line=dict(color="#9CA3AF", width=1.0, dash="dot")), row=1, col=1)

    for col, lbl, color, sym in [
        ("Gold_Armed", "Armed (50% T1)", "#F59E0B", "circle"),
        ("Gold_GVZ_VRP", "Gold_GVZ_VRP (Trigger)", "#10B981", "triangle-up"),
        ("Gold_CrossLiq", "Gold_CrossLiq (Margin Flush)", "#06B6D4", "diamond"),
        ("Gold_3Way_RV", "★ Gold_3Way_RV (High Conv)", "#A855F7", "star"),
    ]:
        pts = plot_df[plot_df[col].fillna(False)]
        if not pts.empty:
            fig.add_trace(go.Scatter(
                x=pts.index, y=pts["GLD_L"] * 0.985, mode="markers", name=lbl,
                marker=dict(color=color, symbol=sym, size=10, line=dict(width=1, color="#111827"))
            ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index,
        y=plot_df["GVZ_Ratio"],
        name="GVZ / 50-DMA",
        line=dict(color="#F43F5E", width=1.3),
        customdata=np.stack([plot_df["GVRP"].fillna(np.nan), plot_df["RV20"].fillna(np.nan)], axis=-1),
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>GVZ/50D: %{y:.2f}x<br>GVRP: %{customdata[0]:+.1f}<br>RV20: %{customdata[1]:.1f}%<extra></extra>",
    ), row=2, col=1)

    flush_pts = plot_df[plot_df["GVZ_Flush_Zone"].fillna(False)]
    if not flush_pts.empty:
        fig.add_trace(go.Scatter(
            x=flush_pts.index,
            y=flush_pts["GVZ_Ratio"],
            mode="markers",
            name="GVZ >= 1.25x & GVRP >= 4",
            marker=dict(color="#F59E0B", size=5),
            hoverinfo="skip",
        ), row=2, col=1)

    fig.add_hline(y=1.25, line_dash="dash", line_color="#F59E0B", annotation_text="1.25x Flush", row=2, col=1)
    fig.update_layout(template="plotly_dark", height=580, margin=dict(l=10, r=10, t=35, b=10), legend=dict(orientation="h", y=1.02))
    fig.update_yaxes(title_text="GLD ($)", row=1, col=1)
    fig.update_yaxes(title_text="GVZ / 50D", row=2, col=1)
    st.plotly_chart(fig, width="stretch")

    # Collapsed Signal Audit & Glossary Expander (2008–Present, t+1 Open - 10 bps)
    with st.expander("Signal Audit & Glossary (2008–Present, t+1 Open - 10 bps)", expanded=False):
        g_sig = st.selectbox("Audit Gold Signal", options=list(GOLD_SIGNAL_GLOSSARY.keys()), key="gold_audit_pick")
        st.markdown(f"**Role:** {GOLD_SIGNAL_GLOSSARY[g_sig]['role']} | **Rules:** {GOLD_SIGNAL_GLOSSARY[g_sig]['rules']}")

        g_trigs = d[d[g_sig].fillna(False)].copy()
        s21 = _summarize(g_trigs["Ret_21d"].dropna())
        s42 = _summarize(g_trigs["Ret_42d"].dropna())

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Triggers (N)", s21["N"])
        a2.metric("21d Win | PF", f"{s21['Win%']} | {s21['PF']}")
        a3.metric("42d Win | PF", f"{s42['Win%']} | {s42['PF']}")
        a4.metric("42d Avg", s42["Avg"])
        a5.metric("42d Worst", s42["Worst"])

        if not g_trigs.empty:
            g_disp = g_trigs[["GLD", "GVZ_Ratio", "GVRP", "Vol_Mult", "Ret_21d", "Ret_42d"]].sort_index(ascending=False).copy()
            g_disp.index = g_disp.index.strftime("%Y-%m-%d")
            g_disp.columns = ["GLD ($)", "GVZ/50D", "GVRP", "Vol Size", "21d Ret %", "42d Ret %"]
            st.dataframe(g_disp.round(2), width="stretch")

        st.markdown("#### Gold Signal Glossary")
        g_gloss = pd.DataFrame([
            {"Signal": k, "Role": v["role"], "Summary": v["summary"], "Exact Rules": v["rules"]}
            for k, v in GOLD_SIGNAL_GLOSSARY.items()
        ])
        st.dataframe(g_gloss, width="stretch", hide_index=True)

    # Collapsed Historical Secular Bottoms Reference (Raw Data Only — No Scores/Buckets)
    with st.expander("Historical Secular Bottoms Reference (1976–2022)", expanded=False):
        hist_df = pd.DataFrame([
            {"Secular Bottom": "Aug 1976", "Peak-to-Trough Drawdown": "-47%", "Months to Reclaim 200-DMA": "~4 mo", "Macro Backdrop": "Post-1974 recession deflation scare before late-70s stagflation wave"},
            {"Secular Bottom": "Jun 1982", "Peak-to-Trough Drawdown": "-65%", "Months to Reclaim 200-DMA": "~3 mo", "Macro Backdrop": "Volcker peak real rates & Latin American debt crisis pivot"},
            {"Secular Bottom": "Aug 1999 / Apr 2001", "Peak-to-Trough Drawdown": "-40%", "Months to Reclaim 200-DMA": "~6 mo", "Macro Backdrop": "Dot-com CapEx bust, central bank sales exhaustion, Fed easing cycle"},
            {"Secular Bottom": "Oct 2008", "Peak-to-Trough Drawdown": "-30%", "Months to Reclaim 200-DMA": "~3 mo", "Macro Backdrop": "GFC forced margin-call liquidation flush ahead of QE1"},
            {"Secular Bottom": "Dec 2015", "Peak-to-Trough Drawdown": "-45%", "Months to Reclaim 200-DMA": "~2 mo", "Macro Backdrop": "First Fed rate hike ('sell the rumor, buy the news') & USD peak"},
            {"Secular Bottom": "Mar 2020", "Peak-to-Trough Drawdown": "-13%", "Months to Reclaim 200-DMA": "< 1 mo", "Macro Backdrop": "COVID dash-for-cash liquidation flush ahead of unlimited QE"},
            {"Secular Bottom": "Nov 2022", "Peak-to-Trough Drawdown": "-21%", "Months to Reclaim 200-DMA": "~2 mo", "Macro Backdrop": "Peak Fed hawkishness / real-yield surge; central bank reserve buying floor"},
        ])
        st.dataframe(hist_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Gold Secular-Entry Engine v2.2", layout="wide")
    render_gold_tab()
