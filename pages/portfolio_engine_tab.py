import io
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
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
# NYSE MARKET HOLIDAY CALENDAR & PER-ASSET EXECUTION FRICTION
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

# Realistic per-asset one-way friction (bps: spread + EOD close timing drift)
SLIP_MAP_V24 = {
    "QQQ": 3.0,
    "QLD": 6.0,
    "PSQ": 6.0,
    "GLD": 3.0,
    "ZROZ": 10.0,
    "DBMF": 6.0,
    "SGOV": 1.0,
}


def build_rem_trading_days(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.Series:
    """Map each NYSE trading day to remaining trading days in its month (incl. itself)."""
    cal = pd.date_range(start_dt, end_dt + pd.offsets.MonthEnd(2), freq=NYSE_BDAY)
    s = pd.Series(cal, index=cal)
    return s.groupby([cal.year, cal.month]).cumcount(ascending=False) + 1


def chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


# ==============================================================================
# DATA & INDICATOR HELPERS (SINGLE CACHED DOWNLOAD FOR BOTH ERAS)
# ==============================================================================
@st.cache_data(ttl=900, show_spinner="Fetching live ETF & 1998–Present proxy data...")
def load_all_market_data():
    tickers = [
        "^GSPC", "^NDX", "^RUT", "QQQ", "QLD", "PSQ", "SPY", "IWM",
        "GC=F", "GLD", "VUSTX", "TLT", "ZROZ", "AQMIX", "DBMF", "SGOV",
        "^VIX", "^VIX3M", "^IRX",
    ]
    raw = yf.download(tickers, start="1998-01-01", auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    open_px = raw["Open"].copy()
    close = raw["Close"].copy()
    high = raw["High"].copy()
    low = raw["Low"].copy()
    for tbl in (open_px, close, high, low):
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
    real_days = close[["^GSPC", "QQQ", "QLD", "PSQ", "SPY", "IWM", "GLD", "ZROZ", "^VIX", "^VIX3M"]].dropna().index
    o_r, c_r, h_r, l_r = open_px.loc[real_days], close.loc[real_days], high.loc[real_days], low.loc[real_days]
    rf_real = c_r["^IRX"].ffill().bfill().fillna(0.0).values / 100.0
    rf_real_d = (1.0 + rf_real) ** (1.0 / 252.0) - 1.0
    rf_real_s = pd.Series(rf_real_d, index=real_days)

    r_mf_real = (
        c_r["DBMF"].pct_change(fill_method=None)
        .combine_first(c_r["AQMIX"].pct_change(fill_method=None))
        .fillna(rf_real_s)
    )
    sgov_px = float(close["SGOV"].dropna().iloc[-1]) if "SGOV" in close and not close["SGOV"].dropna().empty else 100.50
    breadth_real = (c_r["IWM"] / c_r["SPY"]).pct_change(63, fill_method=None)

    df_real = pd.DataFrame({
        "SPX_Open": o_r["^GSPC"],
        "SPX_High": h_r["^GSPC"],
        "SPX_Close": c_r["^GSPC"],
        "Q_Close": c_r["QQQ"],
        "QLD": c_r["QLD"],
        "PSQ": c_r["PSQ"],
        "SPY": c_r["SPY"],
        "Breadth_63d": breadth_real,
        "G_Close": c_r["GLD"],
        "Z_Close": c_r["ZROZ"],
        "MF_Close": (1.0 + r_mf_real).cumprod() * 100.0,
        "DBMF_Px": c_r["DBMF"].ffill(),
        "VIX": c_r["^VIX"],
        "VIX_High": h_r["^VIX"],
        "VIX_Rat": c_r["^VIX"] / c_r["^VIX3M"],
        "R_QQQ": c_r["QQQ"].pct_change(fill_method=None).fillna(0.0),
        "R_QLD": c_r["QLD"].pct_change(fill_method=None).fillna(0.0),
        "R_PSQ": c_r["PSQ"].pct_change(fill_method=None).fillna(0.0),
        "R_SPY": c_r["SPY"].pct_change(fill_method=None).fillna(0.0),
        "R_GLD": c_r["GLD"].pct_change(fill_method=None).fillna(0.0),
        "R_ZROZ": c_r["ZROZ"].pct_change(fill_method=None).fillna(0.0),
        "R_MF": r_mf_real,
        "Q_IBS": (c_r["QQQ"] - l_r["QQQ"]) / (h_r["QQQ"] - l_r["QQQ"]).replace(0, np.nan),
        "Z_IBS": (c_r["ZROZ"] - l_r["ZROZ"]) / (h_r["ZROZ"] - l_r["ZROZ"]).replace(0, np.nan),
        "RF_D": rf_real_d,
    }, index=real_days)

    # 2. EXTENDED PROXY DATAFRAME (1998-01-02 -> Present; eval starts 2000-01-01)
    ext_days = close[["^GSPC", "^NDX", "SPY", "^VIX"]].dropna().index
    o_e, c_e, h_e, l_e = open_px.loc[ext_days], close.loc[ext_days], high.loc[ext_days], low.loc[ext_days]
    xau_ext = xau_c.reindex(ext_days).ffill()

    rf_ext_ann = c_e["^IRX"].ffill().bfill().fillna(0.0).values / 100.0
    rf_ext_d = (1.0 + rf_ext_ann) ** (1.0 / 252.0) - 1.0
    rf_ext_s = pd.Series(rf_ext_d, index=ext_days)

    r_qqq = c_e["QQQ"].pct_change(fill_method=None).combine_first(c_e["^NDX"].pct_change(fill_method=None)).fillna(0.0)
    r_qld = c_e["QLD"].pct_change(fill_method=None).combine_first(2.0 * r_qqq - rf_ext_s - (0.0095 / 252.0)).fillna(0.0)
    r_psq = c_e["PSQ"].pct_change(fill_method=None).combine_first(-1.0 * r_qqq + rf_ext_s - (0.0095 / 252.0)).fillna(0.0)
    r_gld = (
        c_e["GLD"].pct_change(fill_method=None)
        .combine_first(c_e["GC=F"].pct_change(fill_method=None))
        .combine_first(xau_ext.pct_change(fill_method=None))
        .fillna(0.0)
    )
    r_z_syn = (rf_ext_s + 1.55 * (c_e["TLT"].pct_change(fill_method=None) - rf_ext_s)).combine_first(
        rf_ext_s + 1.75 * (c_e["VUSTX"].pct_change(fill_method=None) - rf_ext_s)
    )
    r_zroz = c_e["ZROZ"].pct_change(fill_method=None).combine_first(r_z_syn).fillna(0.0)
    r_mf_ext = (
        c_e["DBMF"].pct_change(fill_method=None)
        .combine_first(c_e["AQMIX"].pct_change(fill_method=None))
        .fillna(rf_ext_s)
    )

    q_ibs_ext = (
        (c_e["QQQ"] - l_e["QQQ"]) / (h_e["QQQ"] - l_e["QQQ"]).replace(0, np.nan)
    ).combine_first(
        (c_e["^NDX"] - l_e["^NDX"]) / (h_e["^NDX"] - l_e["^NDX"]).replace(0, np.nan)
    )
    z_ibs_ext = (
        (c_e["ZROZ"] - l_e["ZROZ"]) / (h_e["ZROZ"] - l_e["ZROZ"]).replace(0, np.nan)
    ).combine_first(
        (c_e["TLT"] - l_e["TLT"]) / (h_e["TLT"] - l_e["TLT"]).replace(0, np.nan)
    )
    vix_rat_ext = (c_e["^VIX"] / c_e["^VIX3M"]).combine_first(c_e["^VIX"] / c_e["^VIX"].rolling(63).mean())
    breadth_ext = (c_e["IWM"] / c_e["SPY"]).pct_change(63, fill_method=None).combine_first(
        (c_e["^RUT"] / c_e["^GSPC"]).pct_change(63, fill_method=None)
    )

    df_ext = pd.DataFrame({
        "SPX_Open": o_e["^GSPC"],
        "SPX_High": h_e["^GSPC"],
        "SPX_Close": c_e["^GSPC"],
        "Q_Close": (1.0 + r_qqq).cumprod() * 100.0,
        "SPY": c_e["SPY"],
        "Breadth_63d": breadth_ext,
        "G_Close": (1.0 + r_gld).cumprod() * 100.0,
        "Z_Close": (1.0 + r_zroz).cumprod() * 100.0,
        "MF_Close": (1.0 + r_mf_ext).cumprod() * 100.0,
        "VIX": c_e["^VIX"],
        "VIX_High": h_e["^VIX"],
        "VIX_Rat": vix_rat_ext,
        "R_QQQ": r_qqq,
        "R_QLD": r_qld,
        "R_PSQ": r_psq,
        "R_SPY": c_e["SPY"].pct_change(fill_method=None).fillna(0.0),
        "R_GLD": r_gld,
        "R_ZROZ": r_zroz,
        "R_MF": r_mf_ext,
        "Q_IBS": q_ibs_ext,
        "Z_IBS": z_ibs_ext,
        "RF_D": rf_ext_d,
    }, index=ext_days)

    return df_real, df_ext, sgov_px


def calc_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))


def recycle_weights_row(raw_w: np.ndarray, recycle_pct: float, caps: np.ndarray) -> np.ndarray:
    """Redistribute recycle_pct of idle cash pro-rata into active sleeves up to per-sleeve caps."""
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


# ==============================================================================
# CORE 4-SLEEVE ENGINE — PROD v2.4 (HISTORICAL BACKTEST + LIVE SIGNAL)
# ==============================================================================
def run_portfolio_engine(
    df: pd.DataFrame,
    base_w=(0.50, 0.15, 0.25, 0.10),
    caps=(0.65, 0.45, 0.35, 0.30),
    recycle_pct=1.00,
    slip_bps=None,  # None = Realistic Per-Asset SLIP_MAP_V24; float = Flat bps
    eval_start_date=None,
    use_v42_overlay: bool = True,
    v42_armed_live: bool = True,
):
    dates = df.index
    n_b = len(df)
    w_warm = 252

    r_qqq = df["R_QQQ"].values
    r_qld = df["R_QLD"].values
    r_psq = df["R_PSQ"].values
    r_spy = df["R_SPY"].values
    r_gld = df["R_GLD"].values
    r_zroz = df["R_ZROZ"].values
    r_mf = df["R_MF"].values
    rf_d = df["RF_D"].values

    rem_cal = build_rem_trading_days(dates[0], dates[-1])
    rem_days_arr = rem_cal.reindex(dates, method="bfill").fillna(99).values
    next_bday = dates[-1] + NYSE_BDAY
    next_rem_days = int(rem_cal.get(next_bday, 99))

    # --------------------------------------------------------------------------
    # SLEEVE 1: QQQ CLEANSTACK + v2.2 BREADTH + v2.3 2% BUF + v4.2 + Bot_VIX_T1
    # --------------------------------------------------------------------------
    q_ibs = df["Q_IBS"]
    q_rsi2 = calc_rsi(df["Q_Close"], 2)
    q_sma3 = df["Q_Close"].rolling(3).mean().values
    q_sma50 = df["Q_Close"].rolling(50).mean().values
    q_sma200 = df["Q_Close"].rolling(200).mean()
    q_sma200_arr = q_sma200.values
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

    # Bot_VIX_T1 (Bear-Market 1x QQQ 21d Override when Unarmed; Cover-Only when v4.2 Armed)
    spy_rv20 = pd.Series(r_spy, index=dates).rolling(20).std() * np.sqrt(252) * 100.0
    vix_rat = df["VIX_Rat"]
    vrp = df["VIX"] - spy_rv20
    vix_wick = (df["VIX"] / df["VIX_High"].replace(0, np.nan) - 1.0) * 100.0
    vix_dn = df["VIX"] < df["VIX"].shift(1)

    arm_vix = ((vix_rat >= 1.05) & (vrp >= 10.0)).fillna(False)
    arm_vix_5d = arm_vix.rolling(5).max().fillna(0).astype(bool)
    rollover = (vix_dn | (vix_wick <= -5.0)).fillna(False)
    alt_climax = ((vix_rat >= 1.10) & (vrp >= 8.0) & (vix_wick <= -8.0)).fillna(False)
    sig_bot_vix = ((arm_vix_5d & rollover) | alt_climax).values

    q_c = df["Q_Close"].values

    # [v2.3] Stateful 200D SMA with Asymmetric 2.0% Exit Buffer
    q_bull_eod = np.zeros(n_b, dtype=bool)
    in_bull = False
    for i in range(200, n_b):
        if np.isnan(q_sma200_arr[i]):
            in_bull = False
        elif in_bull:
            if q_c[i] < q_sma200_arr[i] * 0.98:
                in_bull = False
        else:
            if q_c[i] > q_sma200_arr[i]:
                in_bull = True
        q_bull_eod[i] = in_bull

    # [v2.2] Small-Cap Breadth Gate (IWM/SPY 63d < -5% while QQQ < 50D SMA)
    breadth_63d = df["Breadth_63d"]
    q_below50 = np.where(np.isnan(q_sma50), False, q_c < q_sma50)
    v22_cash = q_below50 & (breadth_63d < -0.05).fillna(False).values
    q_hvol_eod = (q_vol20 > 0.25).fillna(False).values

    q_short_next = np.zeros(n_b, dtype=bool)
    q_sh_hd = np.zeros(n_b, dtype=int)
    in_short, hold_days = False, 0
    for i in range(200, n_b):
        if not in_short:
            if sig_q_short[i]:
                in_short, hold_days = True, 0
        else:
            hold_days += 1
            if q_c[i] < q_sma3[i] or hold_days >= 10:
                in_short, hold_days = False, 0
        q_short_next[i] = in_short
        q_sh_hd[i] = hold_days

    q_bot_next = np.zeros(n_b, dtype=bool)
    q_bot_rem = np.zeros(n_b, dtype=int)
    rem_b = 0
    for i in range(200, n_b):
        if rem_b > 0:
            rem_b -= 1
            if q_bull_eod[i]:
                rem_b = 0
        if rem_b == 0 and (~q_bull_eod[i]) and sig_bot_vix[i]:
            rem_b = 21
        q_bot_next[i] = rem_b > 0
        q_bot_rem[i] = rem_b

    # --- v4.2 ARMED GATE + Top_200D / Top_50VIX ---
    v42_windows = [
        ("1999-10-01", "2002-10-09"),  # Dot-Com (FCF < 0 -> Trough)
        ("2007-02-01", "2009-03-09"),  # GFC
        ("2013-10-01", "2016-02-11"),  # US Shale
        ("2021-10-01", "2022-10-12"),  # Cloud / Rate Bust
    ]
    v42_armed = np.zeros(n_b, dtype=bool)
    if use_v42_overlay:
        for s_dt, e_dt in v42_windows:
            v42_armed |= ((dates >= s_dt) & (dates <= e_dt))
        if v42_armed_live:
            v42_armed |= (dates >= "2026-07-15")

    spx_c = df["SPX_Close"]
    spx_h = df["SPX_High"]
    spx_o = df["SPX_Open"]
    spx_50 = spx_c.rolling(50).mean()
    spx_200 = spx_c.rolling(200).mean()
    bear_spx = spx_c < spx_200
    red_spx = spx_c < spx_o

    sig_top_200d = (
        bear_spx & (spx_200 < spx_200.shift(1)) & (spx_h >= spx_200 * 0.985) & red_spx
    ).fillna(False).values & v42_armed

    sig_top_50vix = (
        bear_spx & (spx_h >= spx_50 * 0.995) & red_spx & (spx_c < spx_50) & (df["VIX"] > df["VIX"].shift(1))
    ).fillna(False).values & v42_armed

    # Below-200D v4.2 tactical short (-0.5x PSQ, max 21d, covered early on Bot_VIX_T1 or QQQ > 200D)
    q_v42_sh_next = np.zeros(n_b, dtype=bool)
    q_v42_sh_rem = np.zeros(n_b, dtype=int)
    rem_v42 = 0
    for i in range(200, n_b):
        if q_bull_eod[i] or sig_bot_vix[i]:
            rem_v42 = 0
        elif sig_top_200d[i] or sig_top_50vix[i]:
            rem_v42 = 21
        elif rem_v42 > 0:
            rem_v42 -= 1
        q_v42_sh_next[i] = rem_v42 > 0
        q_v42_sh_rem[i] = rem_v42

    # When v4.2 is Armed, Bot_VIX_T1 is Cover-Only (no knife-catching FlipLong)
    q_bot_eff = q_bot_next & (~v42_armed)

    # State codes: 2=QLD(2x), 1=QQQ(1x Vol/v4.2), 3=QQQ(Bot_VIX_T1), 0=SGOV(Bear/v2.2), -1=PSQ(-1x), -2=PSQ(-0.5x v4.2)
    bull_state = np.where(v22_cash, 0, np.where(q_hvol_eod | v42_armed, 1, 2))
    q_state_eod = np.where(
        q_short_next, -1,
        np.where(
            q_bull_eod,
            bull_state,
            np.where(q_v42_sh_next, -2, np.where(q_bot_eff, 3, 0)),
        ),
    )
    q_state_held = np.roll(q_state_eod, 1)
    q_state_held[0] = 0

    r_q_act = np.where(
        q_state_held == 2, r_qld,
        np.where(
            (q_state_held == 1) | (q_state_held == 3), r_qqq,
            np.where((q_state_held == -1) | (q_state_held == -2), r_psq, 0.0),
        ),
    )
    e_q = np.where(q_state_held == -2, 0.50, (q_state_held != 0).astype(float))
    q_int_sw = ((np.diff(q_state_held, prepend=q_state_held[0]) != 0) & (q_state_held != 0)).astype(float)

    # --------------------------------------------------------------------------
    # SLEEVE 2: GOLD (Monthly Binary 2-of-3 + Monthly Vol_Mult 15%/RV20)
    # --------------------------------------------------------------------------
    g_c = df["G_Close"].values
    g_s210 = df["G_Close"].rolling(210).mean().values
    g_r126 = df["G_Close"].pct_change(126, fill_method=None).values
    g_r252 = df["G_Close"].pct_change(252, fill_method=None).values
    g_rv20 = (pd.Series(r_gld, index=dates).rolling(20).std() * np.sqrt(252) * 100.0).values

    e_g = np.zeros(n_b)
    cur_g = 0.0
    locked_vm = 1.0
    for i in range(w_warm, n_b):
        if dates[i].month != dates[i - 1].month:
            votes = float(g_r126[i - 1] > 0) + float(g_c[i - 1] > g_s210[i - 1]) + float(g_r252[i - 1] > 0)
            on = 1.0 if votes >= 2.0 else 0.0
            vm = float(np.clip(15.0 / g_rv20[i - 1], 0.25, 1.00)) if (g_rv20[i - 1] > 0 and not np.isnan(g_rv20[i - 1])) else 1.0
            cur_g = on * vm
            locked_vm = vm
        e_g[i] = cur_g

    g_votes_today = int(g_r126[-1] > 0) + int(g_c[-1] > g_s210[-1]) + int(g_r252[-1] > 0)
    g_vm_today = float(np.clip(15.0 / g_rv20[-1], 0.25, 1.00)) if (g_rv20[-1] > 0 and not np.isnan(g_rv20[-1])) else 1.0
    if rem_days_arr[-1] == 1:
        live_e_g = (1.0 if g_votes_today >= 2 else 0.0) * g_vm_today
        live_g_vm = g_vm_today
    else:
        live_e_g = float(e_g[-1])
        live_g_vm = float(locked_vm)

    # --------------------------------------------------------------------------
    # SLEEVE 3: ZROZ v2.4 (15%/RV20 Vol-Tgt Anchor + Vol-Gated Z_IBS >= 18%)
    # --------------------------------------------------------------------------
    z_c = df["Z_Close"].values
    z_s210 = df["Z_Close"].rolling(210).mean().values
    z_s3 = df["Z_Close"].rolling(3).mean().values
    z_ibs = df["Z_IBS"].values
    z_rsi2 = calc_rsi(df["Z_Close"], 2).values
    z_rv20 = (pd.Series(r_zroz, index=dates).rolling(20).std() * np.sqrt(252) * 100.0).values

    # [v2.4] Monthly 210D SMA x 15%/RV20 Vol-Targeting (0.25x - 1.00x)
    z_anc_held = np.zeros(n_b)
    cur_z = 0.0
    locked_z_vm = 1.0
    for i in range(w_warm, n_b):
        if dates[i].month != dates[i - 1].month and not np.isnan(z_s210[i - 1]):
            z_vm = float(np.clip(15.0 / z_rv20[i - 1], 0.25, 1.00)) if (z_rv20[i - 1] > 0 and not np.isnan(z_rv20[i - 1])) else 1.0
            cur_z = float(z_c[i - 1] > z_s210[i - 1]) * z_vm
            locked_z_vm = z_vm
        z_anc_held[i] = cur_z

    z_vm_today = float(np.clip(15.0 / z_rv20[-1], 0.25, 1.00)) if (z_rv20[-1] > 0 and not np.isnan(z_rv20[-1])) else 1.0
    if rem_days_arr[-1] == 1:
        live_z_anc = float(z_c[-1] > z_s210[-1]) * z_vm_today
        live_z_vm = z_vm_today
    else:
        live_z_anc = float(z_anc_held[-1])
        live_z_vm = float(locked_z_vm)

    is_last5_hist = rem_days_arr <= 5
    live_z_last5 = next_rem_days <= 5

    # [v2.4] Vol-Gated Z_IBS (only fire new entries when Z_RV20 >= 18.0%)
    z_step_next = np.zeros(n_b, dtype=bool)
    z_dip_next = np.zeros(n_b, dtype=bool)
    step_out, dip_buy = False, False
    for i in range(w_warm, n_b):
        if not np.isnan(z_ibs[i]) and not np.isnan(z_rv20[i]):
            vol_ok = z_rv20[i] >= 18.0
            if not step_out and vol_ok and z_ibs[i] >= 0.85 and z_rsi2[i] >= 90:
                step_out = True
            elif step_out and z_c[i] < z_s3[i]:
                step_out = False

            if not dip_buy and vol_ok and z_ibs[i] <= 0.15 and z_rsi2[i] <= 10:
                dip_buy = True
            elif dip_buy and z_ibs[i] > 0.75:
                dip_buy = False
        z_step_next[i] = step_out
        z_dip_next[i] = dip_buy

    z_step_held = np.roll(z_step_next, 1); z_step_held[0] = False
    z_dip_held = np.roll(z_dip_next, 1); z_dip_held[0] = False

    e_z = np.where(is_last5_hist, 1.0, z_anc_held)
    e_z = np.where(z_step_held, 0.0, np.where(z_dip_held, 1.0, e_z))

    live_e_z = 1.0 if live_z_last5 else live_z_anc
    if z_step_next[-1]:
        live_e_z = 0.0
    elif z_dip_next[-1]:
        live_e_z = 1.0

    # --------------------------------------------------------------------------
    # PORTFOLIO WEIGHTS & REALISTIC PER-ASSET EXECUTION DRAG
    # --------------------------------------------------------------------------
    bw = np.array(base_w, dtype=float)
    cap_arr = np.array(caps, dtype=float)
    W = np.zeros((n_b, 4))
    for i in range(w_warm, n_b):
        raw_row = np.array([bw[0] * e_q[i], bw[1] * e_g[i], bw[2] * e_z[i], bw[3] * 1.0])
        row_caps = cap_arr.copy()
        if q_state_held[i] == -2:
            row_caps[0] = 0.25
        W[i] = recycle_weights_row(raw_row, recycle_pct, row_caps)

    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1]))
    cash_w = np.maximum(0.0, 1.0 - W.sum(axis=1))
    dCash = np.abs(np.diff(cash_w, prepend=cash_w[0]))

    if slip_bps is not None:
        cost = (dW.sum(axis=1) * slip_bps / 10000.0) + (q_int_sw * W[:, 0] * (2.0 * slip_bps) / 10000.0)
    else:
        q_bps = np.where(
            q_state_held == 2, SLIP_MAP_V24["QLD"],
            np.where(
                (q_state_held == 1) | (q_state_held == 3), SLIP_MAP_V24["QQQ"],
                np.where((q_state_held == -1) | (q_state_held == -2), SLIP_MAP_V24["PSQ"], SLIP_MAP_V24["SGOV"]),
            ),
        )
        q_bps_prev = np.roll(q_bps, 1); q_bps_prev[0] = q_bps[0]
        c_q = dW[:, 0] * q_bps + q_int_sw * W[:, 0] * (q_bps + q_bps_prev)
        c_g = dW[:, 1] * SLIP_MAP_V24["GLD"]
        c_z = dW[:, 2] * SLIP_MAP_V24["ZROZ"]
        c_m = dW[:, 3] * SLIP_MAP_V24["DBMF"]
        c_c = dCash * SLIP_MAP_V24["SGOV"]
        cost = (c_q + c_g + c_z + c_m + c_c) / 10000.0

    port_ret = (W[:, 0] * r_q_act) + (W[:, 1] * r_gld) + (W[:, 2] * r_zroz) + (W[:, 3] * r_mf) + (cash_w * rf_d) - cost

    # Live Next-Session Target Weights
    live_q_state = int(q_state_eod[-1])
    live_e_q = 0.50 if live_q_state == -2 else (1.0 if live_q_state != 0 else 0.0)
    live_raw = np.array([bw[0] * live_e_q, bw[1] * live_e_g, bw[2] * live_e_z, bw[3] * 1.0])
    live_caps = cap_arr.copy()
    if live_q_state == -2:
        live_caps[0] = 0.25
    live_W = recycle_weights_row(live_raw, recycle_pct, live_caps)
    live_cash = max(0.0, 1.0 - live_W.sum())

    ticker_weights = {
        "QLD": 0.0, "QQQ": 0.0, "PSQ": 0.0,
        "GLD": live_W[1], "ZROZ": live_W[2], "DBMF": live_W[3], "SGOV": live_cash,
    }
    if live_q_state == 2:
        ticker_weights["QLD"] = live_W[0]
    elif live_q_state in (1, 3):
        ticker_weights["QQQ"] = live_W[0]
    elif live_q_state in (-1, -2):
        ticker_weights["PSQ"] = live_W[0]

    s_ret_q = (e_q * r_q_act) + ((1.0 - e_q) * rf_d) - (q_int_sw * 10.0 / 10000.0)
    s_ret_g = (e_g * r_gld) + ((1.0 - e_g) * rf_d) - (np.abs(np.diff(e_g, prepend=e_g[0])) * SLIP_MAP_V24["GLD"] / 10000.0)
    s_ret_z = (e_z * r_zroz) + ((1.0 - e_z) * rf_d) - (np.abs(np.diff(e_z, prepend=e_z[0])) * SLIP_MAP_V24["ZROZ"] / 10000.0)
    s_ret_mf = r_mf

    diagnostics = {
        "as_of": dates[-1].strftime("%Y-%m-%d"),
        "next_session": next_bday.strftime("%Y-%m-%d"),
        "rem_today": int(rem_days_arr[-1]),
        "rem_next": next_rem_days,
        "ticker_weights": ticker_weights,
        "live_q_state": live_q_state,
        "v42_armed": bool(v42_armed[-1]),
        "top_200d_now": bool(sig_top_200d[-1]),
        "top_50vix_now": bool(sig_top_50vix[-1]),
        "q_v42_sh_rem": int(q_v42_sh_rem[-1]),
        "q_px": float(q_c[-1]),
        "q_sma50": float(q_sma50[-1]),
        "q_sma200": float(q_sma200.iloc[-1]),
        "q_exit_lvl": float(q_sma200.iloc[-1] * 0.98),
        "q_bull": bool(q_bull_eod[-1]),
        "breadth_63d": float(breadth_63d.iloc[-1] * 100.0) if not np.isnan(breadth_63d.iloc[-1]) else 0.0,
        "v22_cash": bool(v22_cash[-1]),
        "q_vol20": float(q_vol20.iloc[-1]) * 100.0,
        "q_rsi2": float(q_rsi2.iloc[-1]),
        "q_ibs": float(q_ibs.iloc[-1]),
        "q_spy5": float(q_spy5.iloc[-1] * 100.0),
        "q_post_opex": bool(post_opex.iloc[-1]),
        "q_short_active": bool(q_short_next[-1]),
        "q_sh_hd": int(q_sh_hd[-1]),
        "vix_rat": float(vix_rat.iloc[-1]),
        "vrp": float(vrp.iloc[-1]),
        "vix_wick": float(vix_wick.iloc[-1]),
        "vix_arm5d": bool(arm_vix_5d.iloc[-1]),
        "vix_roll": bool(rollover.iloc[-1]),
        "vix_alt": bool(alt_climax.iloc[-1]),
        "q_bot_active": bool(q_bot_eff[-1]),
        "q_bot_rem": int(q_bot_rem[-1]),
        "g_px": float(g_c[-1]),
        "g_sma210": float(g_s210[-1]),
        "g_r6m": float(g_r126[-1] * 100.0),
        "g_r12m": float(g_r252[-1] * 100.0),
        "g_votes": g_votes_today,
        "g_rv20": float(g_rv20[-1]),
        "g_vm_locked": live_g_vm,
        "g_vm_today": g_vm_today,
        "g_exp_live": live_e_g,
        "z_px": float(z_c[-1]),
        "z_sma210": float(z_s210[-1]),
        "z_sma3": float(z_s3[-1]),
        "z_rv20": float(z_rv20[-1]),
        "z_vm_locked": live_z_vm,
        "z_vm_today": z_vm_today,
        "z_ibs_armed": bool(z_rv20[-1] >= 18.0),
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
        "Sleeve_MF": s_ret_mf,
        "Q_Close": df["Q_Close"].values,
        "Q_SMA200": q_sma200.values,
        "Q_State": q_state_held,
        "G_Close": df["G_Close"].values,
        "G_SMA210": g_s210,
        "E_G": e_g,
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
        "W_MF": W[:, 3],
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
def build_sleeve_signal_chart(
    price_df: pd.DataFrame,
    events_df: pd.DataFrame,
    sma_label: str,
    color_map: dict,
    shape_map: dict,
    use_log: bool = True,
):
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
    weight_presets = {
        "50/15/25/10 | 65/45/35/30 Caps (Default — All-Weather Plateau)": (
            (0.50, 0.15, 0.25, 0.10),
            (0.65, 0.45, 0.35, 0.30),
        ),
        "55/15/20/10 | 70/45/35/30 Caps (Aggressive — Optimized for Secular Bulls)": (
            (0.55, 0.15, 0.20, 0.10),
            (0.70, 0.45, 0.35, 0.30),
        ),
        "50/15/25/10 | 60/45/35/30 Caps (Conservative)": (
            (0.50, 0.15, 0.25, 0.10),
            (0.60, 0.45, 0.35, 0.30),
        ),
    }

    with st.expander("Strategy Parameters, Account Sizing & Current Holdings", expanded=False):
        c1, c2, c3, c4 = st.columns([1.0, 1.8, 1.0, 1.0])
        acct_size = c1.number_input("Account Size ($)", min_value=1000, value=100000, step=5000)
        profile_choice = c2.selectbox("Allocation & Cap Profile (Q / G / Z / MF)", list(weight_presets.keys()), index=0)
        drift_band = c3.slider("No-Trade Drift Band (%)", 0.0, 10.0, 5.0, 0.5)
        rec_pct = c4.select_slider("Idle Cash Recycle %", options=[0, 25, 50, 75, 100], value=100) / 100.0

        v1, v2 = st.columns(2)
        use_v42 = v1.toggle("Enable v4.2 CapEx Bust Overlay (De-Lever 1x + Top200D/50VIX)", value=True)
        v42_live = v2.toggle(
            "v4.2 Master Gate Armed (Live)",
            value=bool(st.session_state.get("v42_armed_live", True)),
        )

        st.markdown("**Optional: Current Share Counts (for exact E*TRADE Buy/Sell deltas & Drift Band)**")
        h_cols = st.columns(7)
        cur_shares = {}
        for idx, tkr in enumerate(["QLD", "QQQ", "PSQ", "GLD", "ZROZ", "DBMF", "SGOV"]):
            cur_shares[tkr] = h_cols[idx].number_input(f"{tkr} Sh", min_value=0.0, value=0.0, step=1.0, format="%.2f")

    base_w, caps = weight_presets[profile_choice]
    w_str = "/".join(str(int(w * 100)) for w in base_w)

    st.header(f"Multi-Asset Systematic Portfolio Engine — Prod v2.4 ({w_str})")
    st.caption(
        f"Prod v2.4: {int(base_w[0]*100)}% QQQ CleanStack (+v2.2 IWM/SPY Breadth, v2.3 2% 200D Exit Buf & v4.2 CapEx Gate) | "
        f"{int(base_w[1]*100)}% GLD Monthly 2-of-3 + Vol_Mult | {int(base_w[2]*100)}% ZROZ v2.4 (15%/RV20 Vol-Tgt + RV20>=18% IBS) | "
        f"{int(base_w[3]*100)}% DBMF — {int(rec_pct*100)}% Capped Recycle"
    )
    if base_w[0] >= 0.55:
        st.info(
            "**Secular Bull Preset Active (`55/15/20/10` @ `70%` Q Cap):** Optimized for secular bull compounding "
            "(+1.0% to +2.6%/yr CAGR in 2010+/2020+), with ~1.3%–3.8% deeper drawdown risk during secular busts (1929–45, 2000–09)."
        )

    df_real, df_ext, sgov_px = load_all_market_data()

    # Live EOD Order Ticket ALWAYS uses pure Real ETFs
    hist_real, diag = run_portfolio_engine(
        df_real,
        base_w=base_w,
        caps=caps,
        recycle_pct=rec_pct,
        use_v42_overlay=use_v42,
        v42_armed_live=v42_live,
    )

    sub_live, sub_bt, sub_sleeves, sub_log, sub_arch = st.tabs([
        "Live EOD Order Ticket",
        "Backtest & Performance",
        "Sleeve Charts & Signal Glossary",
        "Recent Signal Log",
        "Research Archive & Graveyard",
    ])

    # --------------------------------------------------------------------------
    # SUB-TAB 1: LIVE EOD ORDER TICKET + ✅/⬜ READINESS & ARMING STATUS
    # --------------------------------------------------------------------------
    with sub_live:
        st.subheader(f"Target Allocation for Next NYSE Session ({diag['next_session']}) — Based on Close {diag['as_of']}")

        tw = diag["ticker_weights"]
        latest_px = {
            "QLD": float(df_real["QLD"].iloc[-1]),
            "QQQ": float(df_real["Q_Close"].iloc[-1]),
            "PSQ": float(df_real["PSQ"].iloc[-1]),
            "GLD": float(df_real["G_Close"].iloc[-1]),
            "ZROZ": float(df_real["Z_Close"].iloc[-1]),
            "DBMF": float(df_real["DBMF_Px"].dropna().iloc[-1]),
            "SGOV": sgov_px,
        }

        m1, m2, m3, m4, m5 = st.columns(5)
        q_lbl = {
            2: "2x QLD (Bull Low-Vol)",
            1: "1x QQQ (v4.2 De-Lever)" if diag["v42_armed"] else "1x QQQ (Bull High-Vol)",
            3: f"1x QQQ (Bot_VIX_T1: {diag['q_bot_rem']}d rem)",
            0: "0x SGOV (v2.2 Breadth Gate)" if (diag["q_bull"] and diag["v22_cash"]) else "0x SGOV (Bear)",
            -1: f"-1x PSQ (Short: {diag['q_sh_hd']}/10d)",
            -2: f"-0.5x PSQ (v4.2 Top200/50VIX: {diag['q_v42_sh_rem']}d rem)",
        }[diag["live_q_state"]]
        m1.metric("QQQ CleanStack", f"{(tw['QLD']+tw['QQQ']+tw['PSQ'])*100:.1f}%", q_lbl)
        m2.metric("GLD Monthly", f"{tw['GLD']*100:.1f}%", f"VolMult {diag['g_vm_locked']:.2f}x ({diag['g_votes']}/3)")
        z_lbl = (
            "Step-Out (OB)" if diag["z_step_out"] else
            ("Dip-Buy (OS)" if diag["z_dip_buy"] else
             ("Last 5d Flow" if diag["z_last5"] else (f"10M Bull ({diag['z_vm_locked']:.2f}x)" if diag["z_anc"] > 0 else "10M Cash")))
        )
        m3.metric("ZROZ v2.4 Stack", f"{tw['ZROZ']*100:.1f}%", z_lbl)
        m4.metric("DBMF Ballast", f"{tw['DBMF']*100:.1f}%", "Always-On")
        m5.metric("SGOV Cash Buffer", f"{tw['SGOV']*100:.1f}%", f"${acct_size * tw['SGOV']:,.0f}")

        cur_total_val = sum(cur_shares[t] * latest_px[t] for t in latest_px)
        has_holdings = cur_total_val > 0
        ref_equity = cur_total_val if has_holdings else acct_size

        ticket_rows = []
        for tkr in ["QLD", "QQQ", "PSQ", "GLD", "ZROZ", "DBMF", "SGOV"]:
            px = latest_px[tkr]
            tgt_w = tw[tkr] * 100.0
            cur_val = cur_shares[tkr] * px
            cur_w = (cur_val / ref_equity * 100.0) if has_holdings else 0.0
            diff_w = tgt_w - cur_w
            tgt_val = (tgt_w / 100.0) * ref_equity
            tgt_sh = tgt_val / px
            delta_sh = tgt_sh - cur_shares[tkr]

            state_flip = (cur_w == 0.0 and tgt_w > 0.0) or (cur_w > 0.0 and tgt_w == 0.0)
            if not has_holdings:
                action = f"TARGET {tgt_sh:.1f} sh" if tgt_w > 0 else "—"
            elif state_flip or abs(diff_w) >= drift_band:
                action = f"🟢 BUY {delta_sh:+.1f} sh" if delta_sh > 0 else f"🔴 SELL {delta_sh:+.1f} sh"
            else:
                action = f"⚪ HOLD (Drift {diff_w:+.1f}% < {drift_band:.1f}%)"

            ticket_rows.append({
                "Ticker": tkr,
                "Last Close": f"${px:,.2f}",
                "Current Wt%": f"{cur_w:.1f}%" if has_holdings else "—",
                "Target Wt%": f"{tgt_w:.1f}%",
                "Drift%": f"{diff_w:+.1f}%" if has_holdings else "—",
                "Target Dollars": f"${tgt_val:,.0f}",
                "Est. Shares": round(tgt_sh, 2) if tgt_w > 0 else 0,
                "Action (EOD)": action,
            })

        st.dataframe(pd.DataFrame(ticket_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 🧭 Live Readiness & Arming Status")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**1. QQQ CleanStack (`v2.2` + `v2.3` + `v4.2`)**")
            bot_lbl = "Cover-Only under v4.2" if diag["v42_armed"] else f"1x QQQ, {diag['q_bot_rem']}d rem"
            st.markdown(
                f"- {chk(diag['v42_armed'])} **v4.2 CapEx Gate Armed** (`Top_200D`: {chk(diag['top_200d_now'])} | `Top_50VIX`: {chk(diag['top_50vix_now'])} | Short Rem: `{diag['q_v42_sh_rem']}d`)\n"
                f"- {chk(diag['q_bull'])} **Bull Regime (`v2.3` 2% Exit Buf):** `${diag['q_px']:.2f}` (Re-Enter `>${diag['q_sma200']:.2f}` | Exit `<${diag['q_exit_lvl']:.2f}`)\n"
                f"- {chk(diag['v22_cash'])} **`v2.2` Breadth Cash Gate:** `QQQ < 50D` (`${diag['q_sma50']:.2f}`) & `IWM/SPY 63d < -5%` (`{diag['breadth_63d']:+.1f}%`)\n"
                f"- {chk(diag['q_vol20'] <= 25.0)} Calm Vol (`2x QLD`): `RV20 ≤ 25%` ({diag['q_vol20']:.1f}%)\n"
                f"- {chk(diag['q_short_active'])} `PSQ` Short Active (Hold: {diag['q_sh_hd']}/10d)\n"
                f"  - {chk(diag['q_rsi2'] >= 90)} `RSI(2) ≥ 90` ({diag['q_rsi2']:.1f}) | {chk(diag['q_ibs'] >= 0.70)} `IBS ≥ 0.70` ({diag['q_ibs']:.2f})\n"
                f"  - {chk(diag['q_spy5'] > 2.0)} `QQQ/SPY 5d > 2%` ({diag['q_spy5']:+.2f}%) | {chk(diag['q_post_opex'])} Post-OpEx\n"
                f"- {chk(diag['q_bot_active'])} **`Bot_VIX_T1`** ({bot_lbl})\n"
                f"  - {chk(diag['vix_arm5d'])} Armed (5d): `VIX/VIX3M ≥ 1.05` ({diag['vix_rat']:.2f}) & `VRP ≥ 10` ({diag['vrp']:+.1f})\n"
                f"  - {chk(diag['vix_roll'])} Rollover: VIX Down or Wick ≤ -5% ({diag['vix_wick']:.1f}%)\n"
                f"  - {chk(diag['vix_alt'])} Alt Climax: `Ratio ≥ 1.10 & VRP ≥ 8 & Wick ≤ -8%`"
            )
        with d2:
            st.markdown("**2. GLD Monthly (`Binary 2-of-3` + `Vol_Mult`)**")
            st.markdown(
                f"- {chk(diag['rem_today'] == 1)} **Month-End Rebalance Day** ({diag['rem_today']} NYSE day(s) left)\n"
                f"- {chk(diag['g_votes'] >= 2)} **Binary 2-of-3 Votes:** `{diag['g_votes']} / 3`\n"
                f"  - {chk(diag['g_r6m'] > 0)} `6M Return > 0%` ({diag['g_r6m']:+.1f}%)\n"
                f"  - {chk(diag['g_px'] > diag['g_sma210'])} `GLD > 210D SMA` (${diag['g_px']:.2f} vs ${diag['g_sma210']:.2f})\n"
                f"  - {chk(diag['g_r12m'] > 0)} `12M Return > 0%` ({diag['g_r12m']:+.1f}%)\n"
                f"- **Vol-Target Sizing (`15% / RV20`):**\n"
                f"  - Locked Month Multiplier: **`{diag['g_vm_locked']:.2f}x`**\n"
                f"  - Live Spot `RV20`: `{diag['g_rv20']:.1f}%` (Preview: `{diag['g_vm_today']:.2f}x`)"
            )
        with d3:
            st.markdown("**3. ZROZ `v2.4` Stack + DBMF**")
            st.markdown(
                f"- {chk(diag['z_anc'] > 0)} Monthly `210D` Anchor (${diag['z_px']:.2f} vs ${diag['z_sma210']:.2f}) × **`{diag['z_vm_locked']:.2f}x`**\n"
                f"  - Live Spot `Z_RV20`: `{diag['z_rv20']:.1f}%` (Preview Mult: `{diag['z_vm_today']:.2f}x`)\n"
                f"- {chk(diag['z_last5'])} Last 5 NYSE Trading Days (Next rem: `{diag['rem_next']}d`)\n"
                f"- {chk(diag['z_ibs_armed'])} **`Z_IBS` Vol Gate Armed (`Z_RV20 ≥ 18%`)**\n"
                f"- {chk(diag['z_step_out'])} **OB Step-Out (`0%`)** (Exit `< 3D SMA` ${diag['z_sma3']:.2f})\n"
                f"  - {chk(diag['z_ibs'] >= 0.85)} `IBS ≥ 0.85` ({diag['z_ibs']:.2f}) & {chk(diag['z_rsi2'] >= 90)} `RSI(2) ≥ 90` ({diag['z_rsi2']:.1f})\n"
                f"- {chk(diag['z_dip_buy'])} **OS Dip-Buy (`100%`)** (Exit `IBS > 0.75`)\n"
                f"  - {chk(diag['z_ibs'] <= 0.15)} `IBS ≤ 0.15` ({diag['z_ibs']:.2f}) & {chk(diag['z_rsi2'] <= 10)} `RSI(2) ≤ 10` ({diag['z_rsi2']:.1f})\n"
                f"- ✅ **DBMF Ballast:** Always-On (`10%` base → `{tw['DBMF']*100:.1f}%` recycled)"
            )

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
                df_ext,
                base_w=base_w,
                caps=caps,
                recycle_pct=rec_pct,
                eval_start_date="2000-01-01",
                use_v42_overlay=use_v42,
                v42_armed_live=v42_live,
            )
            era_lbl = "2000+"
            st.caption(
                "Stitches ^NDX/QQQ (synth 2x/-1x pre-2006), ^RUT/^GSPC -> IWM/SPY breadth, xauusd/GC=F/GLD, "
                "1.75x VUSTX -> 1.55x TLT -> ZROZ, T-Bills -> AQMIX -> DBMF, and VIX/VIX_63DMA -> VIX/VIX3M (Jul 2006+)."
            )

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
        corr = hist[["Sleeve_Q", "Sleeve_G", "Sleeve_Z", "Sleeve_MF"]].corr().round(2)
        corr.columns = ["QQQ CleanStack", "GLD Monthly", "ZROZ v2.4 Stack", "DBMF Ballast"]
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
                df_ext,
                base_w=base_w,
                caps=caps,
                recycle_pct=rec_pct,
                eval_start_date="2000-01-01",
                use_v42_overlay=use_v42,
                v42_armed_live=v42_live,
            )
        elif zoom == "Real ETFs (2010–Present)":
            h_vis = hist_real
        elif zoom == "2020–Present":
            h_vis = hist_real.loc["2020-01-01":]
        else:
            h_vis = hist_real.iloc[-504:]

        # --- CHART 1: QQQ CLEANSTACK + v2.2 + v2.3 + v4.2 + Bot_VIX_T1 ---
        qm = calc_metrics(h_vis["Sleeve_Q"], h_vis["RF_D"])
        st.markdown(f"### 1. Equities — QQQ CleanStack + v2.3/v4.2 (`{qm['CAGR%']:.1f}%` CAGR | `{qm['Sharpe']:.2f}` Sharpe | `{qm['MaxDD%']:.1f}%` MaxDD)")
        q_prev = h_vis["Q_State"].shift(1)
        q_chg = h_vis[h_vis["Q_State"] != q_prev].iloc[1:]
        q_ev = pd.DataFrame({
            "Date": q_chg.index,
            "Price": q_chg["Q_Close"].values,
            "Signal": q_chg["Q_State"].map({
                2: "Enter 2x QLD",
                1: "Enter 1x QQQ (Vol/v4.2 De-Lever)",
                3: "Bot_VIX_T1 (1x QQQ 21d)",
                0: "Exit to Cash (SGOV)",
                -1: "Enter -1x PSQ (Short)",
                -2: "Enter -0.5x PSQ (v4.2 Top200/50VIX)",
            }).values,
        })
        q_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Q_Close"].values, "SMA": h_vis["Q_SMA200"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                q_px_df, q_ev, sma_label="200D SMA",
                color_map={
                    "Enter 2x QLD": "#22C55E",
                    "Enter 1x QQQ (Vol/v4.2 De-Lever)": "#38BDF8",
                    "Bot_VIX_T1 (1x QQQ 21d)": "#A855F7",
                    "Exit to Cash (SGOV)": "#F59E0B",
                    "Enter -1x PSQ (Short)": "#EF4444",
                    "Enter -0.5x PSQ (v4.2 Top200/50VIX)": "#FB7185",
                },
                shape_map={
                    "Enter 2x QLD": "triangle-up",
                    "Enter 1x QQQ (Vol/v4.2 De-Lever)": "triangle-up",
                    "Bot_VIX_T1 (1x QQQ 21d)": "diamond",
                    "Exit to Cash (SGOV)": "circle",
                    "Enter -1x PSQ (Short)": "triangle-down",
                    "Enter -0.5x PSQ (v4.2 Top200/50VIX)": "triangle-down",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 2: GLD MONTHLY BINARY 2-OF-3 + VOL_MULT ---
        gm = calc_metrics(h_vis["Sleeve_G"], h_vis["RF_D"])
        st.markdown(f"### 2. Gold — GLD Monthly 2-of-3 + Vol_Mult (`{gm['CAGR%']:.1f}%` CAGR | `{gm['Sharpe']:.2f}` Sharpe | `{gm['MaxDD%']:.1f}%` MaxDD)")
        g_prev_e = h_vis["E_G"].shift(1)
        g_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe = g_prev_e.loc[dt]
            if row["E_G"] > 1e-6 and pe <= 1e-6:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Enter Gold Trend (2-of-3)"})
            elif row["E_G"] <= 1e-6 and pe > 1e-6:
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": "Exit to Cash (SGOV)"})
            elif abs(row["E_G"] - pe) > 0.05:
                lbl = "Vol_Mult Scale Up" if row["E_G"] > pe else "Vol_Mult Scale Down"
                g_events.append({"Date": dt, "Price": row["G_Close"], "Signal": lbl})
        g_ev = pd.DataFrame(g_events) if g_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        g_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["G_Close"].values, "SMA": h_vis["G_SMA210"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                g_px_df, g_ev, sma_label="210D SMA",
                color_map={
                    "Enter Gold Trend (2-of-3)": "#22C55E",
                    "Vol_Mult Scale Up": "#38BDF8",
                    "Vol_Mult Scale Down": "#F59E0B",
                    "Exit to Cash (SGOV)": "#EF4444",
                },
                shape_map={
                    "Enter Gold Trend (2-of-3)": "triangle-up",
                    "Vol_Mult Scale Up": "diamond",
                    "Vol_Mult Scale Down": "triangle-down",
                    "Exit to Cash (SGOV)": "circle",
                },
                use_log=use_log,
            ),
            use_container_width=True,
        )

        # --- CHART 3: ZROZ v2.4 FULL STACK ---
        zm = calc_metrics(h_vis["Sleeve_Z"], h_vis["RF_D"])
        st.markdown(f"### 3. Bonds — ZROZ v2.4 Stack (`{zm['CAGR%']:.1f}%` CAGR | `{zm['Sharpe']:.2f}` Sharpe | `{zm['MaxDD%']:.1f}%` MaxDD)")
        z_prev_e = h_vis["E_Z"].shift(1)
        z_events = []
        for dt, row in h_vis.iloc[1:].iterrows():
            pe = z_prev_e.loc[dt]
            if row["E_Z"] > pe + 0.05:
                if row["Z_Dip"]:
                    lbl = "OS Dip-Buy (IBS/RSI2)"
                elif row["Z_Last5"] and row["Z_Anc"] == 0:
                    lbl = "Last 5d Flow Entry"
                else:
                    lbl = "Enter 10M Trend"
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": lbl})
            elif row["E_Z"] < pe - 0.05:
                lbl = "OB Step-Out (IBS/RSI2)" if row["Z_Step"] else "Exit to Cash (SGOV)"
                z_events.append({"Date": dt, "Price": row["Z_Close"], "Signal": lbl})
        z_ev = pd.DataFrame(z_events) if z_events else pd.DataFrame(columns=["Date", "Price", "Signal"])
        z_px_df = pd.DataFrame({"Date": h_vis.index, "Price": h_vis["Z_Close"].values, "SMA": h_vis["Z_SMA210"].values})
        st.altair_chart(
            build_sleeve_signal_chart(
                z_px_df, z_ev, sma_label="210D SMA",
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
        st.markdown("## Signal & Trigger Glossary (Prod v2.4)")
        st.markdown("""
#### Sleeve 1: Equities — QQQ CleanStack + `v2.2`/`v2.3`/`v4.2` (`50%` Base | `65%` Cap)
- **Asymmetric `2.0%` 200D Exit Buffer (`v2.3`):** Enters Bull Regime when `QQQ Close > 200D SMA`; stays in Bull Regime until `QQQ Close < 0.98 * 200D SMA` (cuts 200D whipsaws in half).
- **Small-Cap Breadth Gate (`v2.2`):** Steps to `0x SGOV` even in Bull Regime if `QQQ < 50D SMA` **AND** `IWM/SPY 63d < -5.0%`.
- **Enter 2x QLD (Green ▲):** Bull Regime **AND** `v2.2` Clear **AND** `QQQ 20D Realized Vol <= 25%` **AND** `v4.2` Unarmed.
- **Enter 1x QQQ — Vol / `v4.2` De-Lever (Blue ▲):** Bull Regime **AND** `v2.2` Clear **AND** (`QQQ RV20 > 25%` **OR** `v4.2` Armed).
- **Enter -0.5x PSQ — `v4.2` Tactical Short (Rose ▼):** When `v4.2` is Armed and Bear Regime, deploys **`-0.5x PSQ` for up to 21 trading days** on `Top_200D` or `Top_50VIX`, covering early on `Bot_VIX_T1` or Bull Regime re-entry.
- **`Bot_VIX_T1` Override (Purple ◆):** When `v4.2` is Unarmed and Bear Regime, deploys **`1x QQQ` for 21 trading days** on VIX climax rollover; when `v4.2` is Armed, acts strictly as a **cover-only exit** for `-0.5x PSQ`.
- **Enter -1x PSQ — CleanStack Short (Red ▼):** Overrides into `-1x PSQ` when `(QQQ/SPY 5d > +2.0% & RSI(2) >= 90 & IBS >= 0.70)` **OR** `(Post-OPEX 1–5d & RSI(2) >= 90 & IBS >= 0.80)`. Exits when `QQQ < 3D SMA` or `10d` max hold.

#### Sleeve 2: Gold — Monthly `Binary 2-of-3` + `Vol_Mult` (`15%` Base | `45%` Cap)
- **Evaluated Once Per Month (Final NYSE Trading Day):** `ON (1.0)` if at least 2 of 3 rules are positive (`GLD 126d > 0`, `GLD > 210D SMA`, `GLD 252d > 0`), else `OFF (0.0)`.
- **Monthly `Vol_Mult`:** Multiplies the active weight by `clip(15% / GLD_RV20, 0.25, 1.00)` locked for the entire month.

#### Sleeve 3: Bonds — ZROZ `v2.4` Full Stack (`25%` Base | `35%` Cap)
- **Monthly `210D` Anchor × `Vol_Mult` (`v2.4`):** Monthly `ZROZ > 210D SMA` multiplied by `clip(15% / ZROZ_RV20, 0.25, 1.00)`, plus `100%` during the final 5 NYSE trading days of every month.
- **Vol-Gated Two-Way `IBS/RSI(2)` (`v2.4`):** Only triggers new entries when `ZROZ_RV20 >= 18.0%`. OS Dip-Buy (`IBS <= 0.15 & RSI(2) <= 10`, exit `IBS > 0.75`) and OB Step-Out (`IBS >= 0.85 & RSI(2) >= 90`, exit `< 3D SMA`).

#### Sleeve 4: Managed Futures — `DBMF` Ballast (`10%` Base | `30%` Cap)
- **Always-On Crisis & Rate-Shock Release Valve:** Permanently active at `10%` base weight, scaling up to `30%` via idle-cash recycling when Equities/Gold/Bonds step into cash.

#### Portfolio-Level Sizing & Execution
- **100% Capped Idle-Cash Recycling (`65/45/35/30`):** Idle cash is redeployed pro-rata into active sleeves up to each sleeve's individual cap.
- **Realistic Per-Asset Friction (`SLIP_MAP_V24`):** Backtest models one-way live spreads + close drift (`QQQ/GLD: 3 bps`, `QLD/PSQ/DBMF: 6 bps`, `ZROZ: 10 bps`, `SGOV: 1 bp` — `~2.18%/yr` total drag).
""")

    # --------------------------------------------------------------------------
    # SUB-TAB 4: RECENT SIGNAL LOG
    # --------------------------------------------------------------------------
    with sub_log:
        st.markdown("#### Last 25 Trading Days — Realized Sleeve Weights & Cash Buffer")
        recent = hist_real[["Q_State", "W_Q", "W_G", "W_Z", "W_MF", "W_Cash", "Port_Ret"]].tail(25).iloc[::-1].copy()
        recent["Q_State"] = recent["Q_State"].map({
            2: "QLD (2x)", 1: "QQQ (1x)", 3: "QQQ (BotVIX)", 0: "SGOV (0x)", -1: "PSQ (-1x)", -2: "PSQ (-0.5x v4.2)"
        })
        for col in ["W_Q", "W_G", "W_Z", "W_MF", "W_Cash"]:
            recent[col] = (recent[col] * 100).map("{:.1f}%".format)
        recent["Port_Ret"] = (recent["Port_Ret"] * 100).map("{:+.2f}%".format)
        recent.index = recent.index.strftime("%Y-%m-%d")
        st.dataframe(recent, use_container_width=True)

    # --------------------------------------------------------------------------
    # SUB-TAB 5: BUILT-IN RESEARCH ARCHIVE & GRAVEYARD
    # --------------------------------------------------------------------------
    with sub_arch:
        st.markdown("""
### Production Design Decisions (`Prod v2.4`)
- **`v2.2` Breadth Gate (`IWM/SPY 63d < -5%` at `50D`) + `v2.3` Asymmetric `2.0%` 200D Exit Buffer:**
  - Lifted `2000+` Extended Proxy from `20.27%` -> `23.09%` CAGR (`5 bps`) and `2010+` Real ETFs from `24.07%` -> `26.75%` CAGR while cutting 200D flips in half.
- **`v2.4` `ZROZ` `15% / RV20` Vol-Targeting + `Z_IBS` Vol Floor (`Z_RV20 >= 18%`):**
  - Validated across 55 years of bond regimes (`1971–Present`): slashed 1970s & 2020s bond-bear MaxDD, cut ~40% of bond tactical trades, and lifted `Prod v2.4` to **`26.67%` CAGR / `1.43` Sharpe / `-14.29%` MaxDD** under realistic per-asset live friction (`2.18%/yr` drag).
- **Why `ZROZ` Beat `TLT` & `EDV` Net of Spreads:** Even at `10 bps` one-way friction (5x `TLT`'s `2 bps`), `ZROZ` beat `TLT` by `+1.58%` CAGR and `EDV` by `+0.82%` CAGR.
- **Why `GLD` Was Left Unchanged:** 55-year audit (`1971–Present`) confirmed `15% / RV20` vol-targeting is already optimal (`0.75` Sharpe, lowest MaxDD).

### Graveyard (Tested & Failed — Do Not Re-Test)
- **`Q_Short` Sniper Tiers (`RSI >= 93–97`), `VIX/VIX3M` De-Levering Gates, `SLV/GLD` & `DXY` Gold Gates, `2%` Buffer on Monthly `GLD`/`ZROZ`, `G_IBS` Step-Out:** All degraded CAGR or Sharpe across eras.
- **`Top_HighIBS` Bear-Market `PSQ` Shorts, `Bot_AirPkt` & `Bot_Flow_VRP6`, Rule-Based `Bot_VIX_T1` Exits, `70/60/35/30` Caps:** All failed multi-decade stress tests.
""")


if __name__ == "__main__":
    st.set_page_config(page_title="Multi-Asset Tactical Engine — Prod v2.4 (50/15/25/10)", page_icon="📈", layout="wide")
    render_portfolio_engine_tab()
