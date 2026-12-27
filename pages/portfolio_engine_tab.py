import urllib.request
import io
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import altair as alt
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    nearest_workday,
    USMartinLutherKingJr,
    USPresidentsDay,
    GoodFriday,
    USMemorialDay,
    USLaborDay,
    USThanksgivingDay,
)
from pandas.tseries.offsets import CustomBusinessDay


# ==============================================================================
# NYSE MARKET HOLIDAY CALENDAR
# ==============================================================================
class NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


NYSE_BDAY = CustomBusinessDay(calendar=NYSEHolidayCalendar())


def build_rem_trading_days(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.Series:
    """Map each NYSE trading day to remaining trading days in its month (incl. itself)."""
    cal = pd.date_range(start_dt, end_dt + pd.offsets.MonthEnd(2), freq=NYSE_BDAY)
    s = pd.Series(cal, index=cal)
    return s.groupby([cal.year, cal.month]).cumcount(ascending=False) + 1


# ==============================================================================
# DATA & INDICATOR HELPERS (SINGLE CACHED DOWNLOAD FOR BOTH ERAS)
# ==============================================================================
@st.cache_data(ttl=900, show_spinner="Fetching live ETF & 1998–Present proxy data...")
def load_all_market_data():
    tickers = ["^NDX", "QQQ", "QLD", "PSQ", "SPY", "GC=F", "GLD", "^GVZ", "ZROZ", "^TNX", "^IRX"]
    raw = yf.download(tickers, start="1998-01-01", auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    close = raw["Close"].copy()
    high = raw["High"].copy()
    low = raw["Low"].copy()
    for tbl in (close, high, low):
        tbl.index = pd.to_datetime(tbl.index).tz_localize(None).normalize()

    # Optional 1998–2000 spot gold bridge from Stooq (3s timeout so cloud never hangs)
    xau_c = pd.Series(np.nan, index=close.index)
    try:
        req = urllib.request.Request(
            "https://stooq.com/q/d/l/?s=xauusd&i=d",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            stooq = pd.read_csv(io.BytesIO(resp.read()), parse_dates=["Date"]).set_index("Date")
            stooq.index = stooq.index.tz_localize(None).normalize()
            xau_c = stooq["Close"].reindex(close.index).ffill()
    except Exception:
        pass

    # 1. REAL-ETF DATAFRAME (2009-11-04 -> Present)
    real_days = close[["QQQ", "QLD", "PSQ", "SPY", "GLD", "^GVZ", "ZROZ"]].dropna().index
    rf_real = close["^IRX"].reindex(real_days).ffill().bfill().fillna(0.0).values / 100.0
    df_real = pd.DataFrame({
        "Q_High": high.loc[real_days, "QQQ"],
        "Q_Low": low.loc[real_days, "QQQ"],
        "Q_Close": close.loc[real_days, "QQQ"],
        "QLD": close.loc[real_days, "QLD"],
        "PSQ": close.loc[real_days, "PSQ"],
        "SPY": close.loc[real_days, "SPY"],
        "G_Close": close.loc[real_days, "GLD"],
        "GVZ": close.loc[real_days, "^GVZ"],
        "Z_High": high.loc[real_days, "ZROZ"],
        "Z_Low": low.loc[real_days, "ZROZ"],
        "Z_Close": close.loc[real_days, "ZROZ"],
        "R_QQQ": close.loc[real_days, "QQQ"].pct_change(fill_method=None).fillna(0.0),
        "R_QLD": close.loc[real_days, "QLD"].pct_change(fill_method=None).fillna(0.0),
        "R_PSQ": close.loc[real_days, "PSQ"].pct_change(fill_method=None).fillna(0.0),
        "R_GLD": close.loc[real_days, "GLD"].pct_change(fill_method=None).fillna(0.0),
        "R_ZROZ": close.loc[real_days, "ZROZ"].pct_change(fill_method=None).fillna(0.0),
        "Q_IBS": (close.loc[real_days, "QQQ"] - low.loc[real_days, "QQQ"]) / (high.loc[real_days, "QQQ"] - low.loc[real_days, "QQQ"]).replace(0, np.nan),
        "Z_IBS": (close.loc[real_days, "ZROZ"] - low.loc[real_days, "ZROZ"]) / (high.loc[real_days, "ZROZ"] - low.loc[real_days, "ZROZ"]).replace(0, np.nan),
        "RF_D": (1.0 + rf_real) ** (1.0 / 252.0) - 1.0,
    }, index=real_days)

    # 2. EXTENDED PROXY DATAFRAME (1998-01-02 -> Present; eval starts 2000-01-01)
    ext_days = close[["^NDX", "SPY", "^TNX"]].dropna().index
    c_ext, h_ext, l_ext = close.loc[ext_days], high.loc[ext_days], low.loc[ext_days]
    xau_ext = xau_c.reindex(ext_days).ffill()

    rf_ext_ann = c_ext["^IRX"].ffill().bfill().fillna(0.0).values / 100.0
    rf_ext_d = (1.0 + rf_ext_ann) ** (1.0 / 252.0) - 1.0

    r_qqq = c_ext["QQQ"].pct_change(fill_method=None).combine_first(c_ext["^NDX"].pct_change(fill_method=None)).fillna(0.0)
    r_qld = c_ext["QLD"].pct_change(fill_method=None).combine_first(pd.Series((2.0 * r_qqq.values) - rf_ext_d - (0.0095 / 252.0), index=ext_days)).fillna(0.0)
    r_psq = c_ext["PSQ"].pct_change(fill_method=None).combine_first(pd.Series((-1.0 * r_qqq.values) + rf_ext_d - (0.0095 / 252.0), index=ext_days)).fillna(0.0)
    r_gld = (
        c_ext["GLD"].pct_change(fill_method=None)
        .combine_first(c_ext["GC=F"].pct_change(fill_method=None))
        .combine_first(xau_ext.pct_change(fill_method=None))
        .fillna(0.0)
    )

    y = c_ext["^TNX"].clip(lower=0.2) / 100.0
    r_z_syn = (((1.0 + y) ** -(27.0 - 1.0 / 252.0)) / ((1.0 + y.shift(1)) ** -27.0) - 1.0).clip(-0.15, 0.15)
    r_zroz = c_ext["ZROZ"].pct_change(fill_method=None).combine_first(r_z_syn).fillna(0.0)

    q_ibs_real = (c_ext["QQQ"] - l_ext["QQQ"]) / (h_ext["QQQ"] - l_ext["QQQ"]).replace(0, np.nan)
    q_ibs_ndx = (c_ext["^NDX"] - l_ext["^NDX"]) / (h_ext["^NDX"] - l_ext["^NDX"]).replace(0, np.nan)
    z_ibs_real = (c_ext["ZROZ"] - l_ext["ZROZ"]) / (h_ext["ZROZ"] - l_ext["ZROZ"]).replace(0, np.nan)

    df_ext = pd.DataFrame({
        "Q_Close": (1.0 + r_qqq).cumprod() * 100.0,
        "SPY": c_ext["SPY"],
        "G_Close": (1.0 + r_gld).cumprod() * 100.0,
        "GVZ": c_ext["^GVZ"],
        "Z_Close": (1.0 + r_zroz).cumprod() * 100.0,
        "R_QQQ": r_qqq,
        "R_QLD": r_qld,
        "R_PSQ": r_psq,
        "R_GLD": r_gld,
        "R_ZROZ": r_zroz,
        "Q_IBS": q_ibs_real.combine_first(q_ibs_ndx),
        "Z_IBS": z_ibs_real,
        "RF_D": rf_ext_d,
    }, index=ext_days)

    return df_real, df_ext


def calc_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))


def recycle_weights_row(raw_w: np.ndarray, recycle_pct: float, max_cap: float) -> np.ndarray:
    """Redistribute recycle_pct of idle cash pro-rata into active sleeves up to max_cap."""
    if recycle_pct <= 0.0 or raw_w.sum() <= 1e-9:
        return raw_w.copy()
    wt = raw_w.copy()
    idle = max(0.0, 1.0 - wt.sum()) * recycle_pct
    for _ in range(3):
        room = np.where(wt > 1e-9, np.maximum(0.0, max_cap - wt), 0.0)
        if idle <= 1e-9 or room.sum() <= 1e-9:
            break
        active_w = np.where(room > 1e-9, wt, 0.0)
        share = active_w / active_w.sum()
        add = np.minimum(room, idle * share)
        wt += add
        idle = max(0.0, idle - add.sum())
    return wt


# ==============================================================================
# CORE 3-SLEEVE ENGINE (HISTORICAL BACKTEST + LIVE NEXT-SESSION SIGNAL)
# ==============================================================================
def run_portfolio_engine(
    df: pd.DataFrame,
    base_w=(0.50, 0.20, 0.30),
    recycle_pct=1.00,
    max_cap=0.60,
    slip_bps=5.0,
    eval_start_date=None,
):
    dates = df.index
    n_b = len(df)
    w_warm = 252

    r_qqq = df["R_QQQ"].values
    r_qld = df["R_QLD"].values
    r_psq = df["R_PSQ"].values
    r_gld = df["R_GLD"].values
    r_zroz = df["R_ZROZ"].values
    rf_d = df["RF_D"].values

    rem_cal = build_rem_trading_days(dates[0], dates[-1])
    rem_days_arr = rem_cal.reindex(dates, method="bfill").fillna(99).values
    next_bday = dates[-1] + NYSE_BDAY
    next_rem_days = int(rem_cal.get(next_bday, 99))

    # --------------------------------------------------------------------------
    # SLEEVE 1: QQQ CLEANSTACK (2=QLD, 1=QQQ, 0=SGOV, -1=PSQ)
    # --------------------------------------------------------------------------
    q_ibs = df["Q_IBS"]
    q_rsi2 = calc_rsi(df["Q_Close"], 2)
    q_sma3 = df["Q_Close"].rolling(3).mean().values
    q_sma200 = df["Q_Close"].rolling(200).mean()
    q_vol20 = pd.Series(r_qqq, index=dates).rolling(20).std() * np.sqrt(252)
    q_spy5 = (df["Q_Close"] / df["SPY"]).pct_change(5, fill_method=None)

    is_opex = pd.Series((dates.weekday == 4) & (dates.day >= 15) & (dates.day <= 21), index=dates)
    post_opex = pd.Series(False, index=dates)
    for k in range(1, 6):
        post_opex = post_opex | is_opex.shift(k, fill_value=False)

    sig_q_short = (
        ((q_spy5 > 0.020) & (q_rsi2 >= 90) & (q_ibs >= 0.70))
        | (post_opex & (q_rsi2 >= 90) & (q_ibs >= 0.80))
    ).fillna(False).values

    q_c = df["Q_Close"].values
    q_short_next = np.zeros(n_b, dtype=bool)
    in_short, hold_days = False, 0
    for i in range(200, n_b):
        if not in_short:
            if sig_q_short[i]:
                in_short, hold_days = True, 0
        else:
            hold_days += 1
            if q_c[i] < q_sma3[i] or hold_days >= 10:
                in_short = False
        q_short_next[i] = in_short

    q_bull_eod = (df["Q_Close"] > q_sma200).values
    q_hvol_eod = (q_vol20 > 0.25).values
    q_state_eod = np.where(q_short_next, -1, np.where(~q_bull_eod, 0, np.where(q_hvol_eod, 1, 2)))
    q_state_held = np.roll(q_state_eod, 1)
    q_state_held[0] = 0

    r_q_act = np.where(q_state_held == 2, r_qld,
              np.where(q_state_held == 1, r_qqq,
              np.where(q_state_held == -1, r_psq, 0.0)))
    e_q = (q_state_held != 0).astype(float)
    q_int_sw = ((np.diff(q_state_held, prepend=q_state_held[0]) != 0) & (q_state_held != 0)).astype(float)

    # --------------------------------------------------------------------------
    # SLEEVE 2: GOLD (Monthly Blended 6/10/12M + ^GVZ Gold_Armed 21d)
    # --------------------------------------------------------------------------
    g_c = df["G_Close"].values
    g_s50 = df["G_Close"].rolling(50).mean().values
    g_s210 = df["G_Close"].rolling(210).mean().values
    g_r10 = df["G_Close"].pct_change(10, fill_method=None).values
    g_r126 = df["G_Close"].pct_change(126, fill_method=None).values
    g_r252 = df["G_Close"].pct_change(252, fill_method=None).values
    g_rv20 = (pd.Series(r_gld, index=dates).rolling(20).std() * np.sqrt(252) * 100).values
    gvz_v = df["GVZ"].values
    gvz_rat = (df["GVZ"] / df["GVZ"].rolling(50).mean()).values
    gvrp = gvz_v - g_rv20

    g_blend_held = np.zeros(n_b)
    cur_g = 0.0
    for i in range(w_warm, n_b):
        if dates[i].month != dates[i - 1].month:
            cur_g = (float(g_r126[i - 1] > 0) + float(g_c[i - 1] > g_s210[i - 1]) + float(g_r252[i - 1] > 0)) / 3.0
        g_blend_held[i] = cur_g

    live_g_blend = (
        (float(g_r126[-1] > 0) + float(g_c[-1] > g_s210[-1]) + float(g_r252[-1] > 0)) / 3.0
        if rem_days_arr[-1] == 1
        else g_blend_held[-1]
    )

    sig_armed = (((g_c < g_s50) | (g_r10 <= -0.03)) & (gvz_rat >= 1.25) & (gvrp >= 4.0))
    sig_armed = np.nan_to_num(sig_armed, nan=False).astype(bool)

    g_armed_next = np.zeros(n_b, dtype=bool)
    rem_armed = 0
    for i in range(w_warm, n_b):
        if rem_armed > 0:
            rem_armed -= 1
        if rem_armed == 0 and sig_armed[i]:
            rem_armed = 21
        g_armed_next[i] = rem_armed > 0

    g_armed_held = np.roll(g_armed_next, 1)
    g_armed_held[0] = False
    e_g = np.where(g_armed_held, np.maximum(g_blend_held, 1.0), g_blend_held)
    live_e_g = max(live_g_blend, 1.0) if g_armed_next[-1] else live_g_blend

    # --------------------------------------------------------------------------
    # SLEEVE 3: ZROZ FULL STACK (Monthly 10M SMA + Last 5d + Two-Way IBS/RSI2)
    # --------------------------------------------------------------------------
    z_c = df["Z_Close"].values
    z_s210 = df["Z_Close"].rolling(210).mean().values
    z_s3 = df["Z_Close"].rolling(3).mean().values
    z_ibs = df["Z_IBS"].values
    z_rsi2 = calc_rsi(df["Z_Close"], 2).values

    z_anc_held = np.zeros(n_b)
    cur_z = 0.0
    for i in range(w_warm, n_b):
        if dates[i].month != dates[i - 1].month:
            cur_z = float(z_c[i - 1] > z_s210[i - 1])
        z_anc_held[i] = cur_z

    live_z_anc = float(z_c[-1] > z_s210[-1]) if rem_days_arr[-1] == 1 else z_anc_held[-1]

    is_last5_hist = rem_days_arr <= 5
    live_z_last5 = next_rem_days <= 5

    z_step_next = np.zeros(n_b, dtype=bool)
    z_dip_next = np.zeros(n_b, dtype=bool)
    step_out, dip_buy = False, False
    for i in range(w_warm, n_b):
        if not np.isnan(z_ibs[i]):
            if z_ibs[i] >= 0.85 and z_rsi2[i] >= 90:
                step_out = True
            elif step_out and z_c[i] < z_s3[i]:
                step_out = False

            if z_ibs[i] <= 0.15 and z_rsi2[i] <= 10:
                dip_buy = True
            elif dip_buy and z_ibs[i] > 0.75:
                dip_buy = False

        z_step_next[i] = step_out
        z_dip_next[i] = dip_buy

    z_step_held = np.roll(z_step_next, 1); z_step_held[0] = False
    z_dip_held = np.roll(z_dip_next, 1);   z_dip_held[0] = False

    e_z = np.where(is_last5_hist, 1.0, z_anc_held)
    e_z = np.where(z_step_held, 0.0, np.where(z_dip_held, 1.0, e_z))

    live_e_z = 1.0 if live_z_last5 else live_z_anc
    if z_step_next[-1]:
        live_e_z = 0.0
    elif z_dip_next[-1]:
        live_e_z = 1.0

    # --------------------------------------------------------------------------
    # PORTFOLIO WEIGHTS & BACKTEST RETURNS
    # --------------------------------------------------------------------------
    bw = np.array(base_w, dtype=float)
    W = np.zeros((n_b, 3))
    for i in range(w_warm, n_b):
        raw_row = np.array([bw[0] * e_q[i], bw[1] * e_g[i], bw[2] * e_z[i]])
        W[i] = recycle_weights_row(raw_row, recycle_pct, max_cap)

    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1]))
    cost = (dW.sum(axis=1) * slip_bps / 10000.0) + (q_int_sw * W[:, 0] * 10.0 / 10000.0)
    cash_w = np.maximum(0.0, 1.0 - W.sum(axis=1))
    port_ret = (W[:, 0] * r_q_act) + (W[:, 1] * r_gld) + (W[:, 2] * r_zroz) + (cash_w * rf_d) - cost

    # Live Next-Session Target Weights
    live_q_state = int(q_state_eod[-1])
    live_e_q = 1.0 if live_q_state != 0 else 0.0
    live_raw = np.array([bw[0] * live_e_q, bw[1] * live_e_g, bw[2] * live_e_z])
    live_W = recycle_weights_row(live_raw, recycle_pct, max_cap)
    live_cash = max(0.0, 1.0 - live_W.sum())

    ticker_weights = {"QLD": 0.0, "QQQ": 0.0, "PSQ": 0.0, "GLD": live_W[1], "ZROZ": live_W[2], "SGOV": live_cash}
    if live_q_state == 2:
        ticker_weights["QLD"] = live_W[0]
    elif live_q_state == 1:
        ticker_weights["QQQ"] = live_W[0]
    elif live_q_state == -1:
        ticker_weights["PSQ"] = live_W[0]

    s_ret_q = (e_q * r_q_act) + ((1.0 - e_q) * rf_d) - (q_int_sw * 10.0 / 10000.0)
    s_ret_g = (e_g * r_gld) + ((1.0 - e_g) * rf_d) - (np.abs(np.diff(e_g, prepend=e_g[0])) * slip_bps / 10000.0)
    s_ret_z = (e_z * r_zroz) + ((1.0 - e_z) * rf_d) - (np.abs(np.diff(e_z, prepend=e_z[0])) * slip_bps / 10000.0)

    diagnostics = {
        "as_of": dates[-1].strftime("%Y-%m-%d"),
        "next_session": next_bday.strftime("%Y-%m-%d"),
        "ticker_weights": ticker_weights,
        "live_q_state": live_q_state,
        "q_bull": bool(q_bull_eod[-1]),
        "q_vol20": float(q_vol20.iloc[-1]) * 100.0,
        "q_rsi2": float(q_rsi2.iloc[-1]),
        "q_ibs": float(q_ibs.iloc[-1]),
        "q_short_active": bool(q_short_next[-1]),
        "g_blend": float(live_g_blend),
        "g_armed": bool(g_armed_next[-1]),
        "gvz_rat": float(gvz_rat[-1]) if not np.isnan(gvz_rat[-1]) else 0.0,
        "gvrp": float(gvrp[-1]) if not np.isnan(gvrp[-1]) else 0.0,
        "z_anc": float(live_z_anc),
        "z_last5": bool(live_z_last5),
        "z_step_out": bool(z_step_next[-1]),
        "z_dip_buy": bool(z_dip_next[-1]),
        "z_ibs": float(z_ibs[-1]) if not np.isnan(z_ibs[-1]) else 0.0,
        "z_rsi2": float(z_rsi2[-1]),
    }

    hist = pd.DataFrame({
        "Port_Ret": port_ret,
        "QQQ_Ret": r_qqq,
        "RF_D": rf_d,
        "Sleeve_Q": s_ret_q,
        "Sleeve_G": s_ret_g,
        "Sleeve_Z": s_ret_z,
        "Q_Close": df["Q_Close"].values,
        "Q_SMA200": q_sma200.values,
        "Q_State": q_state_held,
        "G_Close": df["G_Close"].values,
        "G_SMA210": g_s210,
        "E_G": e_g,
        "G_Armed": g_armed_held,
        "Z_Close": df["Z_Close"].values,
        "Z_SMA210": z_s210,
        "E_Z": e_z,
        "Z_Anc": z_anc_held,
        "Z_Last5": is_last5_hist,
        "Z_Step": z_step_held,
        "Z_Dip": z_dip_held,
        "W_Q": W[:, 0],
        "W_G": W[:, 1],
        "W_Z": W[:, 2],
        "W_Cash": cash_w,
    }, index=dates).iloc[w_warm:]

    if eval_start_date is not None:
        hist = hist.loc[eval_start_date:]

    return hist, diagnostics


def calc_metrics(ret_s: pd.Series, rf_s: pd.Series):
    eq = (1.0 + ret_s).cumprod()
    yrs = len(eq) / 252.0
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
    vol = ret_s.std(ddof=1) * np.sqrt(252) * 100.0
    ex = ret_s - rf_s
    sharpe = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if vol > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    calmar = cagr / abs(dd) if dd < 0 else np.inf
    return {"CAGR%": cagr, "Vol%": vol, "Sharpe": sharpe, "MaxDD%": dd, "Calmar": calmar}


# ==============================================================================
# INTERACTIVE ALTAIR SLEEVE CHART WITH ENTRANCE & EXIT MARKERS
# ==============================================================================
def build_sleeve_signal_chart(price_df: pd.DataFrame, events_df: pd.DataFrame, sma_label: str, color_map: dict, shape_map: dict, use_log: bool = True):
    y_scale = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)

    base = alt.Chart(price_df).encode(x=alt.X("Date:T", title=None))

    price_line = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        y=alt.Y("Price:Q", scale=y_scale, title="Price"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Price:Q", format=",.2f")],
    )

    sma_line = base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2, opacity=0.8).encode(
        y=alt.Y("SMA:Q", scale=y_scale),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SMA:Q", title=sma_label, format=",.2f")],
    )

    if events_df.empty:
        return (price_line + sma_line).properties(height=340).interactive()

    domain = list(color_map.keys())
    colors = [color_map[k] for k in domain]
    shapes = [shape_map[k] for k in domain]

    markers = (
        alt.Chart(events_df)
        .mark_point(filled=True, size=95, opacity=0.95, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x="Date:T",
            y=alt.Y("Price:Q", scale=y_scale),
            color=alt.Color("Signal:N", scale=alt.Scale(domain=domain, range=colors), legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("Signal:N", scale=alt.Scale(domain=domain, range=shapes), legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Signal:N"),
                alt.Tooltip("Price:Q", format=",.2f"),
            ],
        )
    )

    return (price_line + sma_line + markers).properties(height=360).interactive()


# ==============================================================================
# MAIN STREAMLIT TAB RENDERER
# ==============================================================================
def render_portfolio_engine_tab():
    st.header("Multi-Asset Systematic Portfolio Engine (50/20/30)")
    st.caption("Production Default: 50% QQQ CleanStack | 20% GLD Blend+Armed | 30% ZROZ Full Stack — 100% Capped Cash Recycle (60% Max Sleeve Cap)")

    with st.expander("Strategy Parameters & Account Sizing", expanded=False):
        c1, c2, c3, c4, c5 = st.columns(5)
        acct_size = c1.number_input("Account Size ($)", min_value=1000, value=100000, step=5000)
        w_q = c2.slider("QQQ Base %", 20, 70, 50, 5)
        w_g = c3.slider("GLD Base %", 10, 50, 20, 5)
        w_z = max(0, 100 - w_q - w_g)
        c3.caption(f"ZROZ Base % (auto): **{w_z}%**")
        rec_pct = c4.select_slider("Idle Cash Recycle %", options=[0, 25, 50, 75, 100], value=100) / 100.0
        max_cap = c5.slider("Max Sleeve Cap %", 40, 80, 60, 5) / 100.0

    if w_q + w_g > 100:
        st.error("QQQ + GLD weights cannot exceed 100%.")
        return

    df_real, df_ext = load_all_market_data()
    base_w = (w_q / 100.0, w_g / 100.0, w_z / 100.0)

    # Live EOD Order Ticket ALWAYS uses pure Real ETFs
    hist_real, diag = run_portfolio_engine(df_real, base_w=base_w, recycle_pct=rec_pct, max_cap=max_cap)

    sub_live, sub_bt, sub_sleeves, sub_log, sub_arch = st.tabs([
        "Live EOD Order Ticket",
        "Backtest & Performance",
        "Sleeve Charts & Signal Glossary",
        "Recent Signal Log",
        "Research Archive & Graveyard",
    ])

    # --------------------------------------------------------------------------
    # SUB-TAB 1: LIVE EOD ORDER TICKET
    # --------------------------------------------------------------------------
    with sub_live:
        st.subheader(f"Target Allocation for Next NYSE Session ({diag['next_session']}) — Based on Close {diag['as_of']}")

        tw = diag["ticker_weights"]
        latest_px = {
            "QLD": df_real["QLD"].iloc[-1],
            "QQQ": df_real["Q_Close"].iloc[-1],
            "PSQ": df_real["PSQ"].iloc[-1],
            "GLD": df_real["G_Close"].iloc[-1],
            "ZROZ": df_real["Z_Close"].iloc[-1],
            "SGOV": 100.50,
        }

        ticket_rows = []
        for tkr, wt in tw.items():
            dollars = acct_size * wt
            px = latest_px[tkr]
            shares = int(dollars // px) if tkr != "SGOV" else round(dollars / px, 1)
            ticket_rows.append({
                "Ticker": tkr,
                "Target Weight": f"{wt * 100:.1f}%",
                "Target Dollars": f"${dollars:,.0f}",
                "Last Close": f"${px:,.2f}" if tkr != "SGOV" else "T-Bills (~$100.50)",
                "Est. Shares": shares if wt > 0 else 0,
            })

        m1, m2, m3, m4 = st.columns(4)
        q_lbl = {2: "2x QLD (Bull Low-Vol)", 1: "1x QQQ (Bull High-Vol)", 0: "0x SGOV (Bear)", -1: "-1x PSQ (Tactical Short)"}[diag["live_q_state"]]
        m1.metric("QQQ CleanStack", f"{(tw['QLD']+tw['QQQ']+tw['PSQ'])*100:.1f}%", q_lbl)
        m2.metric("GLD Blend+Armed", f"{tw['GLD']*100:.1f}%", "ARMED (21d)" if diag["g_armed"] else f"Blend {diag['g_blend']*100:.0f}%")
        z_lbl = "Step-Out (OB)" if diag["z_step_out"] else ("Dip-Buy (OS)" if diag["z_dip_buy"] else ("Last 5d Flow" if diag["z_last5"] else ("10M Bull" if diag["z_anc"] > 0 else "10M Cash")))
        m3.metric("ZROZ Full Stack", f"{tw['ZROZ']*100:.1f}%", z_lbl)
        m4.metric("SGOV Cash Buffer", f"{tw['SGOV']*100:.1f}%", f"${acct_size * tw['SGOV']:,.0f}")

        st.dataframe(pd.DataFrame(ticket_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Live Sleeve Diagnostics")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Sleeve 1: QQQ CleanStack**")
            st.write(f"- Above 200D SMA: `{diag['q_bull']}`")
            st.write(f"- 20D Realized Vol: `{diag['q_vol20']:.1f}%` (Throttle > 25%)")
            st.write(f"- RSI(2): `{diag['q_rsi2']:.1f}` | IBS: `{diag['q_ibs']:.2f}`")
            st.write(f"- PSQ Short Active: `{diag['q_short_active']}`")
        with d2:
            st.markdown("**Sleeve 2: GLD Blend+Armed**")
            st.write(f"- Monthly 6/10/12M Score: `{diag['g_blend']*100:.1f}%`")
            st.write(f"- ^GVZ / 50D Ratio: `{diag['gvz_rat']:.2f}` (Trigger >= 1.25)")
            st.write(f"- Gold VRP (^GVZ - RV20): `{diag['gvrp']:.1f}` (Trigger >= 4.0)")
            st.write(f"- Armed 21d Active: `{diag['g_armed']}`")
        with d3:
            st.markdown("**Sleeve 3: ZROZ Full Stack**")
            st.write(f"- Monthly 10M SMA: `{'Bull' if diag['z_anc'] > 0 else 'Cash'}`")
            st.write(f"- Last 5 Trading Days: `{diag['z_last5']}`")
            st.write(f"- ZROZ IBS: `{diag['z_ibs']:.2f}` | RSI(2): `{diag['z_rsi2']:.1f}`")
            st.write(f"- OB Step-Out: `{diag['z_step_out']}` | OS Dip-Buy: `{diag['z_dip_buy']}`")

    # --------------------------------------------------------------------------
    # SUB-TAB 2: BACKTEST & PERFORMANCE (REAL ETFs vs EXTENDED 2000–PRESENT)
    # --------------------------------------------------------------------------
    with sub_bt:
        era = st.radio(
            "Backtest Era",
            ["Real ETFs (2010–Present)", "Extended Proxy (2000–Present — Incl. Dot-Com & GFC)"],
            horizontal=True,
        )

        if era.startswith("Real"):
            hist = hist_real
            era_lbl = "2010+"
        else:
            hist, _ = run_portfolio_engine(
                df_ext, base_w=base_w, recycle_pct=rec_pct, max_cap=max_cap, eval_start_date="2000-01-01"
            )
            era_lbl = "2000+"
            st.caption("Stitches ^NDX/QQQ (synth 2x/-1x pre-2006), GC=F/GLD (^GVZ post-2008), and ^TNX 27Y STRIPS/ZROZ (IBS overlay activates post-2009).")

        full_m = calc_metrics(hist["Port_Ret"], hist["RF_D"])
        qqq_m = calc_metrics(hist["QQQ_Ret"], hist["RF_D"])
        mod = hist.loc["2020-01-01":]
        mod_m = calc_metrics(mod["Port_Ret"], mod["RF_D"])

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(f"Full CAGR ({era_lbl})", f"{full_m['CAGR%']:.2f}%", f"vs QQQ {qqq_m['CAGR%']:.2f}%")
        k2.metric("Sharpe Ratio", f"{full_m['Sharpe']:.2f}", f"Mod (2020+): {mod_m['Sharpe']:.2f}")
        k3.metric("Max Drawdown", f"{full_m['MaxDD%']:.1f}%", f"vs QQQ {qqq_m['MaxDD%']:.1f}%")
        k4.metric("Calmar Ratio", f"{full_m['Calmar']:.2f}", f"Vol: {full_m['Vol%']:.1f}%")
        k5.metric("Avg Cash (SGOV)", f"{hist['W_Cash'].mean()*100:.1f}%", f"Mod CAGR: {mod_m['CAGR%']:.2f}%")

        eq_df = pd.DataFrame({
            "Portfolio Engine": (1.0 + hist["Port_Ret"]).cumprod() * 10000,
            "QQQ Buy & Hold": (1.0 + hist["QQQ_Ret"]).cumprod() * 10000,
        })
        st.markdown(f"#### Growth of $10,000 ({era})")
        st.line_chart(eq_df)

        dd_df = pd.DataFrame({
            "Portfolio DD %": (eq_df["Portfolio Engine"] / eq_df["Portfolio Engine"].cummax() - 1.0) * 100,
            "QQQ B&H DD %": (eq_df["QQQ Buy & Hold"] / eq_df["QQQ Buy & Hold"].cummax() - 1.0) * 100,
        })
        st.markdown("#### Drawdown Comparison (%)")
        st.area_chart(dd_df)

        st.markdown(f"#### Engine Correlation Matrix ({era_lbl})")
        corr = hist[["Sleeve_Q", "Sleeve_G", "Sleeve_Z"]].corr().round(2)
        corr.columns = ["QQQ CleanStack", "GLD Blend+Armed", "ZROZ Full Stack"]
        corr.index = corr.columns
        st.dataframe(corr, use_container_width=True)

    # --------------------------------------------------------------------------
    # SUB-TAB 3: SLEEVE CHARTS (ENTRANCES & EXITS) + SIGNAL GLOSSARY
    # --------------------------------------------------------------------------
    with sub_sleeves:
        sc1, sc2 = st.columns([3, 1])
        zoom = sc1.radio(
            "Chart Window (scroll/drag on any chart to zoom further)",
            ["Last 2 Years", "2020–Present", "Real ETFs (2010–Present)", "Extended Proxy (2000–Present)"],
            index=1,
            horizontal=True,
        )
        use_log = sc2.checkbox("Log Price Scale", value=True)

        if zoom == "Extended Proxy (2000–Present)":
            h_vis, _ = run_portfolio_engine(
                df_ext, base_w=base_w, recycle_pct=rec_pct, max_cap=max_cap, eval_start_date="2000-01-01"
            )
        elif zoom == "Real ETFs (2010–Present)":
            h_vis = hist_real
        elif zoom == "2020–Present":
            h_vis = hist_real.loc["2020-01-01":]
        else:
            h_vis = hist_real.iloc[-504:]

        # --- CHART 1: QQQ CLEANSTACK ---
        qm = calc_metrics(h_vis["Sleeve_Q"], h_vis["RF_D"])
        st.markdown(f"### 1. Equities — QQQ CleanStack (`{qm['CAGR%']:.1f}%` CAGR | `{qm['Sharpe']:.2f}` Sharpe | `{qm['MaxDD%']:.1f}%` MaxDD)")
        q_prev = h_vis["Q_State"].shift(1)
        q_chg = h_vis[h_vis["Q_State"] != q_prev].iloc[1:]
        q_ev = pd.DataFrame({
            "Date": q_chg.index,
            "Price": q_chg["Q_Close"].values,
            "Signal": q_chg["Q_State"].map({
                2: "Enter 2x QLD",
                1: "Enter 1x QQQ (Vol Throttle)",
                0: "Exit to Cash (SGOV)",
                -1: "Enter -1x PSQ (Short)",
            }).values,
        })
        q_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Q_Close"].values, "SMA": h_vis["Q_SMA200"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                q_px_df,
                q_ev,
                sma_label="200D SMA",
                color_map={
                    "Enter 2x QLD": "#22C55E",
                    "Enter 1x QQQ (Vol Throttle)": "#38BDF8",
                    "Exit to Cash (SGOV)": "#F59E0B",
                    "Enter -1x PSQ (Short)": "#EF4444",
                },
                shape_map={
                    "Enter 2x QLD": "triangle-up",
                    "Enter 1x QQQ (Vol Throttle)": "triangle-up",
                    "Exit to Cash (SGOV)": "circle",
                    "Enter -1x PSQ (Short)": "triangle-down",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 2: GLD BLEND+ARMED ---
        gm = calc_metrics(h_vis["Sleeve_G"], h_vis["RF_D"])
        st.markdown(f"### 2. Gold — GLD Blend+Armed (`{gm['CAGR%']:.1f}%` CAGR | `{gm['Sharpe']:.2f}` Sharpe | `{gm['MaxDD%']:.1f}%` MaxDD)")
        g_prev_e = h_vis["E_G"].shift(1)
        g_prev_a = h_vis["G_Armed"].shift(1, fill_value=False)
        g_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe, pa = g_prev_e.loc[dt], g_prev_a.loc[dt]
            if row["G_Armed"] and not pa:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Gold_Armed 21d Override"})
            elif row["E_G"] > pe + 1e-6:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Scale Up / Enter Trend"})
            elif row["E_G"] < pe - 1e-6:
                lbl = "Exit to Cash (SGOV)" if row["E_G"] <= 1e-6 else "Scale Down Trend"
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": lbl})
        g_ev = pd.DataFrame(g_events) if g_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        g_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["G_Close"].values, "SMA": h_vis["G_SMA210"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                g_px_df,
                g_ev,
                sma_label="210D SMA",
                color_map={
                    "Scale Up / Enter Trend": "#22C55E",
                    "Gold_Armed 21d Override": "#FACC15",
                    "Scale Down Trend": "#F59E0B",
                    "Exit to Cash (SGOV)": "#EF4444",
                },
                shape_map={
                    "Scale Up / Enter Trend": "triangle-up",
                    "Gold_Armed 21d Override": "diamond",
                    "Scale Down Trend": "triangle-down",
                    "Exit to Cash (SGOV)": "circle",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 3: ZROZ FULL STACK ---
        zm = calc_metrics(h_vis["Sleeve_Z"], h_vis["RF_D"])
        st.markdown(f"### 3. Bonds — ZROZ Full Stack (`{zm['CAGR%']:.1f}%` CAGR | `{zm['Sharpe']:.2f}` Sharpe | `{zm['MaxDD%']:.1f}%` MaxDD)")
        z_prev_e = h_vis["E_Z"].shift(1)
        z_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe = z_prev_e.loc[dt]
            if row["E_Z"] > pe + 1e-6:
                if row["Z_Dip"]:
                    lbl = "OS Dip-Buy (IBS/RSI2)"
                elif row["Z_Last5"] and row["Z_Anc"] == 0:
                    lbl = "Last 5d Flow Entry"
                else:
                    lbl = "Enter 10M Trend"
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": lbl})
            elif row["E_Z"] < pe - 1e-6:
                lbl = "OB Step-Out (IBS/RSI2)" if row["Z_Step"] else "Exit to Cash (SGOV)"
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": lbl})
        z_ev = pd.DataFrame(z_events) if z_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        z_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Z_Close"].values, "SMA": h_vis["Z_SMA210"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                z_px_df,
                z_ev,
                sma_label="210D SMA",
                color_map={
                    "Enter 10M Trend": "#22C55E",
                    "Last 5d Flow Entry": "#38BDF8",
                    "OS Dip-Buy (IBS/RSI2)": "#A855F7",
                    "OB Step-Out (IBS/RSI2)": "#F59E0B",
                    "Exit to Cash (SGOV)": "#EF4444",
                },
                shape_map={
                    "Enter 10M Trend": "triangle-up",
                    "Last 5d Flow Entry": "diamond",
                    "OS Dip-Buy (IBS/RSI2)": "triangle-up",
                    "OB Step-Out (IBS/RSI2)": "triangle-down",
                    "Exit to Cash (SGOV)": "circle",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- SIGNAL GLOSSARY ---
        st.divider()
        st.markdown("## Signal & Trigger Glossary")
        st.markdown("""
#### Sleeve 1: Equities — QQQ CleanStack (`50%` Base)
* **Enter 2x QLD (Green ▲):** `QQQ Close > 200D SMA` **AND** `QQQ 20D Realized Vol <= 25%` (calm bull market).
* **Enter 1x QQQ — Vol Throttle (Blue ▲):** `QQQ Close > 200D SMA` **AND** `QQQ 20D Realized Vol > 25%` (de-levers from 2x to 1x during choppy bull markets).
* **Exit to Cash — SGOV (Orange ●):** `QQQ Close <= 200D SMA` (bear regime protection).
* **Enter -1x PSQ — Tactical Short (Red ▼):** Overrides the anchor into `-1x PSQ` when **either** exhaustion trigger fires at the close:
  1. **Dispersion Exhaustion:** `(QQQ / SPY 5-day return > +2.0%)` AND `QQQ RSI(2) >= 90` AND `QQQ IBS >= 0.70`.
  2. **Post-OPEX Exhaustion:** Within 1–5 trading days after Monthly OPEX (3rd Friday) AND `QQQ RSI(2) >= 90` AND `QQQ IBS >= 0.80`.
  * **Short Exit:** Covers `PSQ` and returns to the anchor state when `QQQ Close < 3D SMA` (or after a 10-trading-day max hold).

#### Sleeve 2: Gold — GLD Blend+Armed (`20%` Base)
* **Scale Up / Enter Trend (Green ▲) & Scale Down / Exit (Orange ▼ / Red ●):** Evaluated on the **final NYSE trading day of each month** (held all next month). Sleeve weight equals the average (`0%`, `33.3%`, `66.7%`, or `100%`) of three binary rules: `GLD 126d return > 0`, `GLD Close > 210D SMA`, and `GLD 252d return > 0`.
* **Gold_Armed 21d Override (Yellow ◆):** Fires when `((GLD Close < 50D SMA) OR (GLD 10d return <= -3.0%))` **AND** `(^GVZ / 50D SMA of ^GVZ >= 1.25)` **AND** `(^GVZ - GLD 20D Realized Vol >= 4.0)`. Overrides Gold to `100%` of its sleeve weight for 21 trading days to capture options-panic reversals.

#### Sleeve 3: Bonds — ZROZ Full Stack (`30%` Base)
* **Enter 10M Trend (Green ▲) / Exit to Cash (Red ●):** Evaluated on the **final NYSE trading day of each month**. Holds `100%` of sleeve if `ZROZ Close > 210D SMA`, else `0%` (`SGOV`).
* **Last 5d Flow Entry (Blue ◆):** Holds `100%` `ZROZ` during the final 5 NYSE trading days of every calendar month to capture institutional index-extension buying.
* **OS Dip-Buy — IBS/RSI(2) (Purple ▲):** Overrides to `100%` `ZROZ` when `ZROZ IBS <= 0.15` **AND** `ZROZ RSI(2) <= 10`. Exits back to baseline when `ZROZ IBS > 0.75`.
* **OB Step-Out — IBS/RSI(2) (Orange ▼):** Overrides to `0%` (`SGOV`) when `ZROZ IBS >= 0.85` **AND** `ZROZ RSI(2) >= 90`. Exits back to baseline when `ZROZ Close < 3D SMA`.

#### Portfolio-Level Sizing Rule
* **100% Capped Idle-Cash Recycling (`60%` Hard Cap):** Whenever any sleeve is partially or fully in cash, `100%` of that idle cash is redeployed pro-rata into whichever sleeves are currently active, capped at **60% max weight** per sleeve. Any remaining cash sits in `SGOV`.
        """)

    # --------------------------------------------------------------------------
    # SUB-TAB 4: RECENT SIGNAL LOG
    # --------------------------------------------------------------------------
    with sub_log:
        st.markdown("#### Last 25 Trading Days — Realized Sleeve Weights & Cash Buffer")
        recent = hist_real[["Q_State", "W_Q", "W_G", "W_Z", "W_Cash", "Port_Ret"]].tail(25).iloc[::-1].copy()
        recent["Q_State"] = recent["Q_State"].map({2: "QLD (2x)", 1: "QQQ (1x)", 0: "SGOV (0x)", -1: "PSQ (-1x)"})
        for col in ["W_Q", "W_G", "W_Z", "W_Cash"]:
            recent[col] = (recent[col] * 100).map("{:.1f}%".format)
        recent["Port_Ret"] = (recent["Port_Ret"] * 100).map("{:+.2f}%".format)
        recent.index = recent.index.strftime("%Y-%m-%d")
        st.dataframe(recent, use_container_width=True)

    # --------------------------------------------------------------------------
    # SUB-TAB 5: BUILT-IN RESEARCH ARCHIVE & GRAVEYARD
    # --------------------------------------------------------------------------
    with sub_arch:
        st.markdown("""
### Production Design Decisions
* **Why 50/20/30 @ 100% Capped Recycle (Flat 60% Cap):** Maximizes unlevered CAGR (**22.27%–22.61%** real-ETF 2010–2026; **19.04%** over 27 years 2000–2026; **+14.16%/yr** during the 2000–2010 Dot-Com + GFC secular bear vs. `-4.28%/yr` for QQQ) while capping modern MaxDD at **-25.2%** (`-28.9%` worst-case in 2008).
* **Why ZROZ >= GLD:** `ZROZ Full Stack` carries a `-0.14` correlation to `QQQ CleanStack` vs. `+0.05` for `GLD`, absorbing deflationary shocks far more effectively.
* **27-Year Drawdown Attribution Audit:** Top 5 drawdowns (`2008 GFC -28.9%`, `2004–2005 chop -25.8%`, `2020 COVID -25.2%`, `2000 Dot-Com -23.9%`, `2010 Flash Crash -22.5%`) are structural fast-crash lag or Correlation-1 liquidity flushes. Do not curve-fit crash patches.

### Valuable Findings Left Out (Future Modules)
* **4-Sleeve BTC Hybrid (`IBIT` 50D/100D SMA):** `40/25/25/10` hit `24.96%` CAGR (`1.48` Sharpe, `-17.9%` DD) and `50/20/20/10` hit `27.74%` CAGR (`-20.4%` DD) in 2015–2026. Omitted to avoid extrapolating early-adoption crypto returns; BTC lost `-3.34%/yr` (`-46.2%` DD) during equity bear regimes.
* **91-Year FRED YCC Risk Parity Trap (1942–1951):** Under yield curve control, nominal bond vol collapsed to `2.3%–2.6%` while bleeding `-2.59%/yr` real (`-27.2%` real DD). **Rule:** If ever revisiting Risk Parity, enforce a `10%` vol floor and `35%–40%` hard bond cap.
* **All-Era <27% MaxDD Alternative:** `50/20/30` at `75%` recycle stayed strictly under `-27%` in both 2000–2010 (`-26.6%`) and 2010–2026 (`-23.5%`) with `21.7%–21.85%` real CAGR.

### Graveyard (Tested & Failed — Do Not Re-Test)
* **Asymmetric QLD 50% Cap:** Cost `-1.29%/yr` in 2011–2026 (`-0.74%/yr` over 27 years) while saving only `0.4%` in 2008 and `0.0%` in modern MaxDD. Keep the Flat 60% Cap.
* **Daily 200D SMA on Gold/Bonds:** Severe whipsaw drag (`TLT` 200D returned `0.74%` CAGR, `-42.5%` DD).
* **Close-Only `RSI(2)` on Bonds:** `0.57` PF over 64 years; intraday `IBS` is required.
* **Macro/Commodity Brakes on `ZROZ` (`DBC`, `USO`, `TIP`, `ZROZ/IEF`, `RV20`):** All lost `-2.3%` to `-5.8%/yr` in 2020–2026.
* **Bond Vol Capitulation (`RV10` spikes):** No contrarian edge (`1.17` / `0.98` PF), unlike Gold `^GVZ`.
* **Uncapped 100% Cash Recycling (No 60% Cap):** Worse CAGR, Sharpe, and MaxDD than 60%-capped recycling.
        """)


render_portfolio_engine_tab()
