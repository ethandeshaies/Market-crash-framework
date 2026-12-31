import io
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, nearest_workday,
    USMartinLutherKingJr, USPresidentsDay, GoodFriday,
    USMemorialDay, USLaborDay, USThanksgivingDay,
)
from pandas.tseries.offsets import CustomBusinessDay

class _NYSECal(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]

_NYSE_BDAY = CustomBusinessDay(calendar=_NYSECal())

# Realistic per-asset one-way friction (bps: spread + EOD close timing drift)
_SLIP_V24 = {
    "QQQ": 3.0,
    "QLD": 6.0,
    "GLD": 3.0,
    "ZROZ": 10.0,
    "DBMF": 6.0,
    "SGOV": 1.0,
}

def _recycle_row(raw_w, recycle_pct, caps):
    if recycle_pct <= 0.0 or raw_w.sum() <= 1e-9:
        return raw_w.copy()
    wt = raw_w.copy()
    idle = max(0.0, 1.0 - wt.sum()) * recycle_pct
    for _ in range(3):
        room = np.where(wt > 1e-9, np.maximum(0.0, caps - wt), 0.0)
        if idle <= 1e-9 or room.sum() <= 1e-9:
            break
        active_w = np.where(room > 1e-9, wt, 0.0)
        add = np.minimum(room, idle * (active_w / active_w.sum()))
        wt += add
        idle = max(0.0, idle - add.sum())
    return wt

@st.cache_data(ttl=86400, show_spinner="Building 1929–Present Prod v2.4 synthetic backtest (Ken French + Shiller + Yahoo)...")
def run_century_backtest_1929(
    base_w=(0.50, 0.15, 0.25, 0.10),
    caps=(0.65, 0.45, 0.35, 0.30),
):
    # 1. Ken French Daily (1926+)
    kf_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    req = urllib.request.Request(kf_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            raw_lines = zf.read(csv_name).decode("latin1").splitlines()

    kf_rows = []
    for line in raw_lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and len(parts[0]) == 8 and parts[0].isdigit():
            kf_rows.append((parts[0], float(parts[1]) / 100.0, float(parts[4]) / 100.0))

    kf_df = pd.DataFrame(kf_rows, columns=["Date", "Mkt_RF", "RF"])
    kf_df["Date"] = pd.to_datetime(kf_df["Date"], format="%Y%m%d")
    kf_df = kf_df.set_index("Date").sort_index()
    kf_df["R_MKT"] = kf_df["Mkt_RF"] + kf_df["RF"]

    # 2. GitHub Shiller 10Y & Monthly Gold Mirrors
    shiller = pd.read_csv("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv")
    shiller["Date"] = pd.to_datetime(shiller["Date"])
    shiller_10y = shiller.set_index("Date")["Long Interest Rate"].dropna()

    gh_gold = pd.read_csv("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv")
    gh_gold["Date"] = pd.to_datetime(gh_gold["Date"]) + pd.offsets.MonthEnd(0)
    gh_gold_s = gh_gold.set_index("Date")["Price"].dropna()

    # 3. Yahoo Finance (1962–Present) — includes SPY, IWM, ^RUT for v2.2 Breadth Gate
    tickers = [
        "^GSPC", "^IXIC", "^NDX", "^RUT", "SPY", "IWM", "QQQ", "QLD",
        "GLD", "GC=F", "VUSTX", "TLT", "ZROZ", "AQMIX", "DBMF", "^IRX", "^TNX",
    ]
    yf_raw = yf.download(tickers, start="1962-01-01", auto_adjust=True, progress=False)["Close"].copy()
    yf_raw.index = pd.to_datetime(yf_raw.index).tz_localize(None).normalize()

    days = kf_df.index.union(yf_raw["^GSPC"].dropna().index).sort_values()
    yf_c = yf_raw.reindex(days)

    rf_yf = ((1.0 + yf_c["^IRX"].ffill() / 100.0) ** (1.0 / 252.0)) - 1.0
    rf_s = kf_df["RF"].reindex(days).combine_first(rf_yf).fillna(0.0)

    r_mkt_kf = kf_df["R_MKT"].reindex(days).combine_first(yf_c["^GSPC"].pct_change(fill_method=None)).fillna(0.0)
    r_qqq = (
        yf_c["QQQ"].pct_change(fill_method=None)
        .combine_first(yf_c["^NDX"].pct_change(fill_method=None))
        .combine_first(yf_c["^IXIC"].pct_change(fill_method=None))
        .combine_first(r_mkt_kf).fillna(0.0)
    )
    r_qld = yf_c["QLD"].pct_change(fill_method=None).combine_first(2.0 * r_qqq - rf_s - (0.0095 / 252.0)).clip(-0.50, 0.50).fillna(0.0)

    xau_d = gh_gold_s.reindex(days.union(gh_gold_s.index)).interpolate("time").reindex(days).ffill().bfill()
    r_gld = (
        yf_c["GLD"].pct_change(fill_method=None)
        .combine_first(yf_c["GC=F"].pct_change(fill_method=None))
        .combine_first(xau_d.pct_change(fill_method=None) - (0.0040 / 252.0)).fillna(0.0)
    )

    y10_shiller = shiller_10y.reindex(days.union(shiller_10y.index)).interpolate("time").reindex(days).ffill().bfill()
    y10 = yf_c["^TNX"].combine_first(y10_shiller).ffill().bfill() / 100.0
    dy10 = y10.diff().fillna(0.0)
    r_10y = ((y10.shift(1).fillna(y10) / 252.0) - 7.5 * dy10 + 0.5 * 65.0 * (dy10 ** 2)).clip(-0.10, 0.10)
    r_z_dgs = ((y10.shift(1).fillna(y10) / 252.0) - 25.0 * dy10 + 0.5 * 625.0 * (dy10 ** 2) - (0.0015 / 252.0)).clip(-0.25, 0.25)
    r_z_syn = (rf_s + 1.55 * (yf_c["TLT"].pct_change(fill_method=None) - rf_s)).combine_first(
        rf_s + 1.75 * (yf_c["VUSTX"].pct_change(fill_method=None) - rf_s)
    ).combine_first(r_z_dgs)
    r_zroz = yf_c["ZROZ"].pct_change(fill_method=None).combine_first(r_z_syn).fillna(0.0)

    gold_active = (days >= "1971-08-15").astype(float)
    tsmom_assets = pd.DataFrame({"EQ": r_mkt_kf, "BOND": r_10y, "GOLD": r_gld}, index=days)
    trend_sig = np.sign((1.0 + tsmom_assets).cumprod().pct_change(252)).shift(1).fillna(0.0)
    trend_sig["GOLD"] = trend_sig["GOLD"] * gold_active
    w_ts = (0.07 / (tsmom_assets.rolling(63).std() * np.sqrt(252)).replace(0, np.nan)).clip(0.0, 2.0).shift(1).fillna(0.0)
    r_mf_syn = (trend_sig * w_ts * tsmom_assets.sub(rf_s, axis=0)).sum(axis=1) + rf_s - (0.0085 / 252.0)
    r_mf = yf_c["DBMF"].pct_change(fill_method=None).combine_first(yf_c["AQMIX"].pct_change(fill_method=None)).combine_first(r_mf_syn).fillna(rf_s)

    # [v2.2] Small-cap breadth ratio (IWM/SPY -> ^RUT/^GSPC from 1987+)
    breadth_63d = (yf_c["IWM"] / yf_c["SPY"]).pct_change(63, fill_method=None).combine_first(
        (yf_c["^RUT"] / yf_c["^GSPC"]).pct_change(63, fill_method=None)
    )

    # 4. Core Prod v2.4 Engine
    n_b, w_warm = len(days), 252
    q_px, g_px, z_px = (1.0 + r_qqq).cumprod() * 100.0, (1.0 + r_gld).cumprod() * 100.0, (1.0 + r_zroz).cumprod() * 100.0

    # Sleeve 1: [v2.3] Asymmetric 2.0% 200D Exit Buffer + [v2.2] Breadth Gate
    q_c = q_px.values
    q_sma50 = q_px.rolling(50).mean().values
    q_sma200 = q_px.rolling(200).mean().values
    q_bull = np.zeros(n_b, dtype=bool)
    in_bull = False
    for i in range(200, n_b):
        if np.isnan(q_sma200[i]):
            in_bull = False
        elif in_bull:
            if q_c[i] < q_sma200[i] * 0.98:
                in_bull = False
        elif q_c[i] > q_sma200[i]:
            in_bull = True
        q_bull[i] = in_bull

    v22_cash = np.where(np.isnan(q_sma50), False, q_c < q_sma50) & (breadth_63d < -0.05).fillna(False).values
    q_hvol = (r_qqq.rolling(20).std() * np.sqrt(252) > 0.25).fillna(False).values
    q_state_eod = np.where(q_bull, np.where(v22_cash, 0, np.where(q_hvol, 1, 2)), 0)
    q_state_held = np.roll(q_state_eod, 1); q_state_held[0] = 0
    r_q_act = np.where(q_state_held == 2, r_qld.values, np.where(q_state_held == 1, r_qqq.values, 0.0))
    e_q = (q_state_held != 0).astype(float)
    q_int_sw = ((np.diff(q_state_held, prepend=q_state_held[0]) != 0) & (q_state_held != 0)).astype(float)

    # Sleeve 2: Gold (Monthly 2-of-3 + 15%/RV20 Vol-Targeting)
    g_c, g_s210 = g_px.values, g_px.rolling(210).mean().values
    g_r126, g_r252 = g_px.pct_change(126, fill_method=None).values, g_px.pct_change(252, fill_method=None).values
    g_rv20 = (r_gld.rolling(20).std() * np.sqrt(252) * 100.0).values
    e_g = np.zeros(n_b); cur_g = 0.0
    for i in range(w_warm, n_b):
        if days[i] < pd.Timestamp("1971-08-15"):
            cur_g = 0.0
        elif days[i].month != days[i - 1].month:
            votes = float(g_r126[i - 1] > 0) + float(g_c[i - 1] > g_s210[i - 1]) + float(g_r252[i - 1] > 0)
            vm = float(np.clip(15.0 / g_rv20[i - 1], 0.25, 1.00)) if (g_rv20[i - 1] > 0 and not np.isnan(g_rv20[i - 1])) else 1.0
            cur_g = (1.0 if votes >= 2.0 else 0.0) * vm
        e_g[i] = cur_g

    # Sleeve 3: [v2.4] ZROZ Monthly 210D SMA x 15%/RV20 Vol-Targeting + Last 5d Flow
    cal = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(2), freq=_NYSE_BDAY)
    rem_cal = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).cumcount(ascending=False) + 1
    rem_days_arr = rem_cal.reindex(days, method="bfill").fillna(99).values
    z_c, z_s210 = z_px.values, z_px.rolling(210).mean().values
    z_rv20 = (r_zroz.rolling(20).std() * np.sqrt(252) * 100.0).values
    z_anc = np.zeros(n_b); cur_z = 0.0
    for i in range(w_warm, n_b):
        if days[i].month != days[i - 1].month and not np.isnan(z_s210[i - 1]):
            z_vm = float(np.clip(15.0 / z_rv20[i - 1], 0.25, 1.00)) if (z_rv20[i - 1] > 0 and not np.isnan(z_rv20[i - 1])) else 1.0
            cur_z = float(z_c[i - 1] > z_s210[i - 1]) * z_vm
        z_anc[i] = cur_z
    e_z = np.where(rem_days_arr <= 5, 1.0, z_anc)

    bw, cap_arr = np.array(base_w, dtype=float), np.array(caps, dtype=float)
    W = np.zeros((n_b, 4))
    for i in range(w_warm, n_b):
        W[i] = _recycle_row(np.array([bw[0] * e_q[i], bw[1] * e_g[i], bw[2] * e_z[i], bw[3] * 1.0]), 1.00, cap_arr)

    # Realistic Per-Asset Execution Friction
    q_bps = np.where(q_state_held == 2, _SLIP_V24["QLD"], np.where(q_state_held == 1, _SLIP_V24["QQQ"], _SLIP_V24["SGOV"]))
    q_bps_prev = np.roll(q_bps, 1); q_bps_prev[0] = q_bps[0]
    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1]))
    cash_w = np.maximum(0.0, 1.0 - W.sum(axis=1))
    dCash = np.abs(np.diff(cash_w, prepend=cash_w[0]))
    cost = (
        dW[:, 0] * q_bps + q_int_sw * W[:, 0] * (q_bps + q_bps_prev)
        + dW[:, 1] * _SLIP_V24["GLD"]
        + dW[:, 2] * _SLIP_V24["ZROZ"]
        + dW[:, 3] * _SLIP_V24["DBMF"]
        + dCash * _SLIP_V24["SGOV"]
    ) / 10000.0

    port_ret = (W[:, 0] * r_q_act) + (W[:, 1] * r_gld.values) + (W[:, 2] * r_zroz.values) + (W[:, 3] * r_mf.values) + (cash_w * rf_s.values) - cost

    w_lbl = f"Prod v2.4 Core ({'/'.join(str(int(w*100)) for w in base_w)})"
    df_ret = pd.DataFrame({
        w_lbl: pd.Series(port_ret, index=days),
        "Equity Buy & Hold": r_qqq,
        "60/40 Benchmark": 0.60 * r_mkt_kf + 0.40 * r_10y,
    }).loc["1929-01-01":]
    return df_ret, rf_s.loc["1929-01-01":], w_lbl

def _era_metrics(df_rets, rf_series):
    rows = []
    for col in df_rets.columns:
        r = df_rets[col].dropna()
        rf = rf_series.reindex(r.index).fillna(0.0)
        eq = (1.0 + r).cumprod()
        yrs = len(eq) / 252.0
        cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
        vol = r.std(ddof=1) * np.sqrt(252) * 100.0
        sh = ((r - rf).mean() / (r - rf).std(ddof=1)) * np.sqrt(252) if vol > 0 else 0.0
        dd = (eq / eq.cummax() - 1.0).min() * 100.0
        rows.append({"Strategy": col, "CAGR %": round(cagr, 2), "Vol %": round(vol, 1),
                     "Sharpe": round(sh, 2), "MaxDD %": round(dd, 1), "Calmar": round(cagr / abs(dd), 2)})
    return pd.DataFrame(rows)

def render_century_backtest():
    st.subheader("1929–Present Synthetic Core Stress Test (Prod v2.4)")

    st.warning(
        "**Synthetic Historical Backtest Disclaimer:** Pre-ETF performance (1929–2019) is a hypothetical, "
        "synthetic reconstruction of the **Prod v2.4 core trend, breadth & vol-targeting engine only**. "
        "It is intended for regime stress-testing—not as a guarantee of live returns."
    )

    with st.expander("Methodology, Proxies & Known Limitations (Read Before Interpreting)", expanded=False):
        st.markdown("""
        * **Prod v2.4 Core Upgrades Included:** Asymmetric **`2.0%` 200D SMA exit buffer** (`v2.3`), **`IWM/SPY` (`^RUT/^GSPC` 1987+) small-cap breadth gate** (`v2.2`), **`ZROZ` `15% / RV20` vol-targeting** (`v2.4`), and realistic per-asset execution friction (`3–10 bps`).
        * **Tactical Overlays Excluded:** Excludes modern options-tape and intraday overlays (`v4.2` CapEx Gate, `Bot_VIX_T1`, post-OpEx shorts, and vol-gated `Z_IBS`) because intraday OHLC and VIX data did not exist prior to 1962–1990.
        * **Gold Forced to 0% Before Aug 15, 1971:** U.S. private gold bullion ownership was restricted under Executive Order 6102 (1933–1974) and pegged at $20.67–$35/oz. The 15% Gold sleeve sits at `0%` pre-1971 and is automatically redistributed via 100% idle cash recycling into active sleeves and T-bills.
        * **Synthetic Sleeve Proxies:**
          * *Equities:* `QQQ` $\\leftarrow$ `^NDX` (1985) $\\leftarrow$ `^IXIC` (1971) $\\leftarrow$ Ken French Daily Total U.S. Market (1926). Synthetic `2x QLD` modeled at `2x Return - RF - 0.95%/yr` (excludes real-world swap spreads).
          * *Bonds (`ZROZ`):* `ZROZ` $\\leftarrow$ `1.55x TLT` $\\leftarrow$ `1.75x VUSTX` $\\leftarrow$ synthetic 25Y zero-coupon duration/convexity from `^TNX` (1962) and interpolated monthly Shiller 10Y yields (1926–1962).
          * *Gold (`GLD`):* `GLD` $\\leftarrow$ `GC=F` $\\leftarrow$ interpolated monthly spot gold (1971–2000). Linear interpolation smooths daily pre-2000 volatility.
          * *Managed Futures (`DBMF`):* `DBMF` $\\leftarrow$ `AQMIX` (2010) $\\leftarrow$ 3-asset 12M TSMOM (Equities, 10Y Bonds, post-1971 Gold) vol-targeted to ~7% per market + T-bill collateral minus `0.85%/yr`.
        * **Tax & Execution Assumptions:** Assumes tax-advantaged execution (e.g., Roth IRA) and per-asset one-way friction (`QQQ/GLD: 3 bps`, `QLD/DBMF: 6 bps`, `ZROZ: 10 bps`, `SGOV: 1 bp`).
        """)

    presets = {
        "50/15/25/10 | 65/45/35/30 Caps (Default — All-Weather)": ((0.50, 0.15, 0.25, 0.10), (0.65, 0.45, 0.35, 0.30)),
        "55/15/20/10 | 70/45/35/30 Caps (Aggressive — Secular Bulls)": ((0.55, 0.15, 0.20, 0.10), (0.70, 0.45, 0.35, 0.30)),
    }
    choice = st.selectbox("Core Allocation Preset", list(presets.keys()), index=0)
    base_w, caps = presets[choice]

    if not st.checkbox("Load 1929–Present Backtest (Downloads Ken French + Shiller)", value=False):
        return

    df_ret, rf_s, w_lbl = run_century_backtest_1929(base_w=base_w, caps=caps)

    # Log-Scale Equity Curve
    eq = (1.0 + df_ret).cumprod()
    fig = go.Figure()
    for col, color in [(w_lbl, "#00d4aa"), ("Equity Buy & Hold", "#ff6b6b"), ("60/40 Benchmark", "#8b949e")]:
        fig.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, line=dict(color=color, width=2 if col == w_lbl else 1.3)))
    fig.update_layout(
        title="Growth of $1 (1929–Present, Log Scale)",
        yaxis_type="log", yaxis_title="Cumulative Value ($)",
        template="plotly_dark", height=420, margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Era-by-Era Tables
    eras = [
        ("Full Century (1929–Present)", "1929-01-01", None),
        ("Depression, WWII & Gold Peg (1929–1971)", "1929-01-01", "1971-08-14"),
        ("Stagflation, Volcker & 90s Boom (1971–1999)", "1971-08-15", "1999-12-31"),
        ("Dot-Com & GFC Lost Decade (2000–2012)", "2000-01-01", "2012-12-31"),
        ("Modern ETF & AI Cycle (2012–Present)", "2012-01-01", None),
    ]
    for title, s_dt, e_dt in eras:
        st.markdown(f"**{title}**")
        st.dataframe(_era_metrics(df_ret.loc[s_dt:e_dt], rf_s.loc[s_dt:e_dt]), use_container_width=True, hide_index=True)

render_century_backtest()
