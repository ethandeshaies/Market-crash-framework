import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, nearest_workday,
    USMartinLutherKingJr, USPresidentsDay, GoodFriday,
    USMemorialDay, USLaborDay, USThanksgivingDay,
)
from pandas.tseries.offsets import CustomBusinessDay

# ==============================================================================
# 1. PAGE CONFIG & CALENDAR
# ==============================================================================
st.set_page_config(
    page_title="Multi-Asset Tactical Engine (50/15/25/10)",
    page_icon="📈",
    layout="wide",
)

class NYSECal(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]

NYSE_BDAY = CustomBusinessDay(calendar=NYSECal())

BASE_WEIGHTS = np.array([0.50, 0.15, 0.25, 0.10])
CAP_PRESETS = {
    "65 / 45 / 35 / 30 (Default — 27-Yr Winner)": np.array([0.65, 0.45, 0.35, 0.30]),
    "70 / 60 / 35 / 30 (Aggressive Modern)":      np.array([0.70, 0.60, 0.35, 0.30]),
    "60 / 45 / 35 / 30 (Conservative)":           np.array([0.60, 0.45, 0.35, 0.30]),
}

# ==============================================================================
# 2. DATA & SIGNAL HELPERS
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner="Fetching live market data from Yahoo Finance...")
def load_market_data(start_date="2018-01-01"):
    tkrs = ["QQQ", "QLD", "PSQ", "SPY", "GLD", "ZROZ", "DBMF", "SGOV", "^VIX", "^VIX3M", "^IRX"]
    raw = yf.download(tkrs, start=start_date, auto_adjust=True, progress=False)
    C = raw["Close"].copy()
    H = raw["High"].copy()
    L = raw["Low"].copy()
    for df in (C, H, L):
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return C, H, L

def calc_rsi(s: pd.Series, n: int = 2) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + g / l.replace(0, np.nan)))

def recycle_w(raw_w: np.ndarray, caps: np.ndarray, rec_pct: float = 1.0) -> np.ndarray:
    if rec_pct <= 0 or raw_w.sum() <= 1e-9:
        return raw_w.copy()
    wt = raw_w.copy()
    idle = max(0.0, 1.0 - wt.sum()) * rec_pct
    for _ in range(3):
        room = np.where(wt > 1e-9, np.maximum(0.0, caps - wt), 0.0)
        if idle <= 1e-9 or room.sum() <= 1e-9:
            break
        act = np.where(room > 1e-9, wt, 0.0)
        add = np.minimum(room, idle * (act / act.sum()))
        wt += add
        idle = max(0.0, idle - add.sum())
    return wt

def calc_perf_metrics(ret: pd.Series, rf: pd.Series) -> dict:
    yrs = len(ret) / 252.0
    eq = (1.0 + ret).cumprod()
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
    vol = ret.std(ddof=1) * np.sqrt(252) * 100.0
    sh = ((ret - rf).mean() / (ret - rf).std(ddof=1)) * np.sqrt(252)
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    return {
        "CAGR%": round(cagr, 2),
        "Vol%": round(vol, 1),
        "Sharpe": round(sh, 2),
        "MaxDD%": round(dd, 1),
        "Calmar": round(cagr / abs(dd), 2) if dd != 0 else 0.0,
    }

def chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"

# ==============================================================================
# 3. CORE ENGINE COMPUTATION (BACKTEST + LIVE EOD NEXT-SESSION TARGETS)
# ==============================================================================
def run_engine(C: pd.DataFrame, H: pd.DataFrame, L: pd.DataFrame, caps: np.ndarray):
    core_cols = ["QQQ", "QLD", "PSQ", "SPY", "GLD", "ZROZ", "^VIX", "^VIX3M"]
    days = C[core_cols].dropna().index
    c, h, l = C.reindex(days), H.reindex(days), L.reindex(days)
    n = len(days)

    rf_ann = c["^IRX"].ffill().bfill().fillna(0.0).values / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0
    rf_ser = pd.Series(rf_d, index=days)

    rq   = c["QQQ"].pct_change(fill_method=None).fillna(0.0)
    rq2  = c["QLD"].pct_change(fill_method=None).fillna(0.0)
    rps  = c["PSQ"].pct_change(fill_method=None).fillna(0.0)
    rspy = c["SPY"].pct_change(fill_method=None).fillna(0.0)
    rg   = c["GLD"].pct_change(fill_method=None).fillna(0.0)
    rz   = c["ZROZ"].pct_change(fill_method=None).fillna(0.0)
    rmf  = c["DBMF"].pct_change(fill_method=None).fillna(rf_ser)

    # NYSE Trading-Day Month-End Countdown
    cal = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(2), freq=NYSE_BDAY)
    rem_cal = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).cumcount(ascending=False) + 1
    rem_arr = rem_cal.reindex(days, method="bfill").fillna(99).values

    # --------------------------------------------------------------------------
    # SLEEVE 1: QQQ CLEANSTACK + Bot_VIX_T1
    # --------------------------------------------------------------------------
    is_opex = pd.Series((days.weekday == 4) & (days.day >= 15) & (days.day <= 21), index=days)
    post_opex = pd.Series(False, index=days)
    for k in range(1, 6):
        post_opex = post_opex | is_opex.shift(k, fill_value=False)

    q_ibs    = (c["QQQ"] - l["QQQ"]) / (h["QQQ"] - l["QQQ"]).replace(0, np.nan)
    q_rsi2   = calc_rsi(c["QQQ"], 2)
    q_sma3   = c["QQQ"].rolling(3).mean()
    q_sma200 = c["QQQ"].rolling(200).mean()
    q_vol20  = rq.rolling(20).std() * np.sqrt(252)
    q_spy5   = (c["QQQ"] / c["SPY"]).pct_change(5, fill_method=None)
    abv_200  = (c["QQQ"] > q_sma200).fillna(False).values

    sig_sh = (
        ((q_spy5 > 0.020) & (q_rsi2 >= 90) & (q_ibs >= 0.70)) |
        (post_opex & (q_rsi2 >= 90) & (q_ibs >= 0.80))
    ).fillna(False).values

    # Bot_VIX_T1
    spy_rv20 = rspy.rolling(20).std() * np.sqrt(252) * 100.0
    vix_rat  = c["^VIX"] / c["^VIX3M"]
    vrp      = c["^VIX"] - spy_rv20
    vix_wick = (c["^VIX"] / h["^VIX"].replace(0, np.nan) - 1.0) * 100.0
    vix_dn   = c["^VIX"] < c["^VIX"].shift(1)

    arm_vix    = ((vix_rat >= 1.05) & (vrp >= 10.0)).fillna(False)
    arm_vix_5d = arm_vix.rolling(5).max().fillna(0).astype(bool)
    rollover   = (vix_dn | (vix_wick <= -5.0)).fillna(False)
    alt_climax = ((vix_rat >= 1.10) & (vrp >= 8.0) & (vix_wick <= -8.0)).fillna(False)
    sig_vix_t1 = ((arm_vix_5d & rollover) | alt_climax).values

    qv = c["QQQ"].values
    q_s3v = q_sma3.values
    sh_next = np.zeros(n, dtype=bool)
    sh_hd_arr = np.zeros(n, dtype=int)
    in_sh, hd = False, 0
    for i in range(200, n):
        if not in_sh:
            if sig_sh[i]:
                in_sh, hd = True, 0
        else:
            hd += 1
            if qv[i] < q_s3v[i] or hd >= 10:
                in_sh, hd = False, 0
        sh_next[i] = in_sh
        sh_hd_arr[i] = hd

    bot_next = np.zeros(n, dtype=bool)
    bot_rem_arr = np.zeros(n, dtype=int)
    rem_b = 0
    for i in range(200, n):
        if rem_b > 0:
            rem_b -= 1
        if rem_b == 0 and (~abv_200[i]) and sig_vix_t1[i]:
            rem_b = 21
        bot_next[i] = rem_b > 0
        bot_rem_arr[i] = rem_b

    raw_q_st = np.where(
        sh_next, -1,
        np.where(abv_200, np.where((q_vol20 > 0.25).values, 1, 2),
                 np.where(bot_next, 1, 0))
    )
    q_st = np.roll(raw_q_st, 1)
    q_st[0] = 0
    rq_act = np.where(q_st == 2, rq2.values, np.where(q_st == 1, rq.values, np.where(q_st == -1, rps.values, 0.0)))
    e_q = (q_st != 0).astype(float)
    sw_q = ((np.diff(q_st, prepend=q_st[0]) != 0) & (q_st != 0)).astype(float)

    # --------------------------------------------------------------------------
    # SLEEVE 2: GLD MONTHLY BINARY 2-OF-3 + MONTHLY VOL_MULT (15% / RV20)
    # --------------------------------------------------------------------------
    gp = c["GLD"].values
    gs210 = c["GLD"].rolling(210).mean().values
    gr126 = c["GLD"].pct_change(126).values
    gr252 = c["GLD"].pct_change(252).values
    grv20 = (rg.rolling(20).std() * np.sqrt(252) * 100.0).values

    e_g = np.zeros(n)
    cur_g = 0.0
    locked_vm = 1.0
    for i in range(252, n):
        if days[i].month != days[i - 1].month:
            votes = float(gr126[i - 1] > 0) + float(gp[i - 1] > gs210[i - 1]) + float(gr252[i - 1] > 0)
            on = 1.0 if votes >= 2.0 else 0.0
            vm = np.clip(15.0 / grv20[i - 1], 0.25, 1.00) if (grv20[i - 1] > 0 and not np.isnan(grv20[i - 1])) else 1.0
            cur_g = on * vm
            locked_vm = vm
        e_g[i] = cur_g

    # Live next-session GLD exposure: only updates if today is last NYSE trading day of month
    g_votes_today = int(gr126[-1] > 0) + int(gp[-1] > gs210[-1]) + int(gr252[-1] > 0)
    g_vm_today = float(np.clip(15.0 / grv20[-1], 0.25, 1.00)) if (grv20[-1] > 0 and not np.isnan(grv20[-1])) else 1.0
    if rem_arr[-1] == 1:
        e_g_live = (1.0 if g_votes_today >= 2 else 0.0) * g_vm_today
        g_vm_live = g_vm_today
    else:
        e_g_live = float(e_g[-1])
        g_vm_live = float(locked_vm)

    # --------------------------------------------------------------------------
    # SLEEVE 3: ZROZ FULL STACK
    # --------------------------------------------------------------------------
    zc = c["ZROZ"].values
    zs210 = c["ZROZ"].rolling(210).mean().values
    zs3 = c["ZROZ"].rolling(3).mean().values
    zi = ((c["ZROZ"] - l["ZROZ"]) / (h["ZROZ"] - l["ZROZ"]).replace(0, np.nan)).values
    zr2 = calc_rsi(c["ZROZ"], 2).values

    z_anc = np.zeros(n)
    cur_z = 0.0
    for i in range(252, n):
        if days[i].month != days[i - 1].month and not np.isnan(zs210[i - 1]):
            cur_z = float(zc[i - 1] > zs210[i - 1])
        z_anc[i] = cur_z

    z_st_n = np.zeros(n, dtype=bool)
    z_dp_n = np.zeros(n, dtype=bool)
    st_o, dp_b = False, False
    for i in range(252, n):
        if not np.isnan(zi[i]):
            if zi[i] >= 0.85 and zr2[i] >= 90:
                st_o = True
            elif st_o and zc[i] < zs3[i]:
                st_o = False
            if zi[i] <= 0.15 and zr2[i] <= 10:
                dp_b = True
            elif dp_b and zi[i] > 0.75:
                dp_b = False
        z_st_n[i], z_dp_n[i] = st_o, dp_b

    z_st_h = np.roll(z_st_n, 1); z_st_h[0] = False
    z_dp_h = np.roll(z_dp_n, 1); z_dp_h[0] = False
    e_z = np.where(rem_arr <= 5, 1.0, z_anc)
    e_z = np.where(z_st_h, 0.0, np.where(z_dp_h, 1.0, e_z))

    # Live next-session ZROZ exposure
    z_anc_live = float(zc[-1] > zs210[-1]) if rem_arr[-1] == 1 else float(z_anc[-1])
    next_bday = days[-1] + NYSE_BDAY
    rem_next = int(rem_cal.get(next_bday, 20))
    e_z_live = 1.0 if rem_next <= 5 else z_anc_live
    if z_st_n[-1]:
        e_z_live = 0.0
    elif z_dp_n[-1]:
        e_z_live = 1.0

    # --------------------------------------------------------------------------
    # PORTFOLIO BACKTEST (WITH 100% IDLE-CASH RECYCLING)
    # --------------------------------------------------------------------------
    raw_W = np.column_stack([BASE_WEIGHTS[0] * e_q, BASE_WEIGHTS[1] * e_g, BASE_WEIGHTS[2] * e_z, np.full(n, BASE_WEIGHTS[3])])
    R_mat = np.column_stack([rq_act, rg.values, rz.values, rmf.values])

    W = np.zeros_like(raw_W)
    for i in range(252, n):
        W[i] = recycle_w(raw_W[i], caps)

    dW = np.abs(np.diff(W, axis=0, prepend=W[0:1]))
    cost = (dW.sum(axis=1) * 5.0 / 10000.0) + (sw_q * W[:, 0] * 10.0 / 10000.0)
    cw = np.maximum(0.0, 1.0 - W.sum(axis=1))
    port_ret = pd.Series((W * R_mat).sum(axis=1) + cw * rf_d - cost, index=days)

    weights_df = pd.DataFrame(
        np.column_stack([W, cw]),
        index=days,
        columns=["QQQ_Sleeve", "GLD", "ZROZ", "DBMF", "SGOV_Cash"],
    )

    # --------------------------------------------------------------------------
    # LIVE NEXT-SESSION TARGETS
    # --------------------------------------------------------------------------
    q_live_state = int(raw_q_st[-1])
    q_ticker_map = {2: "QLD", 1: "QQQ", 0: "SGOV", -1: "PSQ"}
    q_live_ticker = q_ticker_map[q_live_state]
    e_q_live = 1.0 if q_live_state != 0 else 0.0

    raw_live = np.array([BASE_WEIGHTS[0] * e_q_live, BASE_WEIGHTS[1] * e_g_live, BASE_WEIGHTS[2] * e_z_live, BASE_WEIGHTS[3] * 1.0])
    w_live = recycle_w(raw_live, caps)
    cash_live = max(0.0, 1.0 - w_live.sum())

    # Latest prices (fallback to 100.0 if SGOV missing)
    latest_px = {
        "QQQ":  float(c["QQQ"].iloc[-1]),
        "QLD":  float(c["QLD"].iloc[-1]),
        "PSQ":  float(c["PSQ"].iloc[-1]),
        "GLD":  float(c["GLD"].iloc[-1]),
        "ZROZ": float(c["ZROZ"].iloc[-1]),
        "DBMF": float(c["DBMF"].dropna().iloc[-1]),
        "SGOV": float(C["SGOV"].dropna().iloc[-1]) if "SGOV" in C and not C["SGOV"].dropna().empty else 100.0,
    }

    live = {
        "as_of": days[-1],
        "rem_today": int(rem_arr[-1]),
        "rem_next": rem_next,
        "q_state": q_live_state,
        "q_ticker": q_live_ticker,
        "w_sleeves": {"QQQ": float(w_live[0]), "GLD": float(w_live[1]), "ZROZ": float(w_live[2]), "DBMF": float(w_live[3]), "SGOV": float(cash_live)},
        "prices": latest_px,
        # Readiness / Arming Telemetry
        "q_tel": {
            "px": float(c["QQQ"].iloc[-1]),
            "sma200": float(q_sma200.iloc[-1]),
            "abv200": bool(abv_200[-1]),
            "rv20": float(q_vol20.iloc[-1] * 100.0),
            "rsi2": float(q_rsi2.iloc[-1]),
            "ibs": float(q_ibs.iloc[-1]),
            "qqq_spy5": float(q_spy5.iloc[-1] * 100.0),
            "post_opex": bool(post_opex.iloc[-1]),
            "in_psq": bool(sh_next[-1]),
            "psq_hd": int(sh_hd_arr[-1]),
            "vix": float(c["^VIX"].iloc[-1]),
            "vix_rat": float(vix_rat.iloc[-1]),
            "vrp": float(vrp.iloc[-1]),
            "vix_wick": float(vix_wick.iloc[-1]),
            "vix_arm5d": bool(arm_vix_5d.iloc[-1]),
            "vix_roll": bool(rollover.iloc[-1]),
            "vix_alt": bool(alt_climax.iloc[-1]),
            "bot_active": bool(bot_next[-1]),
            "bot_rem": int(bot_rem_arr[-1]),
        },
        "g_tel": {
            "px": float(gp[-1]),
            "sma210": float(gs210[-1]),
            "r6m": float(gr126[-1] * 100.0),
            "r12m": float(gr252[-1] * 100.0),
            "votes": g_votes_today,
            "rv20": float(grv20[-1]),
            "vm_locked": g_vm_live,
            "vm_today": g_vm_today,
            "exp_live": e_g_live,
        },
        "z_tel": {
            "px": float(zc[-1]),
            "sma210": float(zs210[-1]),
            "sma3": float(zs3[-1]),
            "anc_live": bool(z_anc_live > 0),
            "me5_next": bool(rem_next <= 5),
            "ibs": float(zi[-1]),
            "rsi2": float(zr2[-1]),
            "step_out": bool(z_st_n[-1]),
            "dip_buy": bool(z_dp_n[-1]),
            "exp_live": e_z_live,
        },
    }
    return port_ret, rq, rf_ser, weights_df, live

# ==============================================================================
# 4. SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.title("⚙️ Engine Parameters")
cap_choice = st.sidebar.selectbox("Cap Profile (Q / G / Z / MF)", list(CAP_PRESETS.keys()), index=0)
caps = CAP_PRESETS[cap_choice]

acct_equity = st.sidebar.number_input("Portfolio Equity ($)", min_value=1000.0, value=100000.0, step=5000.0, format="%.2f")
drift_band = st.sidebar.slider("No-Trade Drift Band (%)", min_value=0.0, max_value=10.0, value=5.0, step=0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("Current Holdings (Optional)")
st.sidebar.caption("Enter current share counts to calculate exact E*TRADE deltas with the drift band.")
cur_shares = {}
for tkr in ["QLD", "QQQ", "PSQ", "GLD", "ZROZ", "DBMF", "SGOV"]:
    cur_shares[tkr] = st.sidebar.number_input(f"{tkr} Shares", min_value=0.0, value=0.0, step=1.0, format="%.2f")

# ==============================================================================
# 5. RUN ENGINE & HEADER
# ==============================================================================
C, H, L = load_market_data()
port_ret, qqq_ret, rf_ser, weights_df, live = run_engine(C, H, L, caps)

st.title("📈 Multi-Asset Tactical Engine — `50/15/25/10`")
st.caption(
    f"Data as of **{live['as_of'].strftime('%Y-%m-%d')}** | "
    f"Caps: **{int(caps[0]*100)}/{int(caps[1]*100)}/{int(caps[2]*100)}/{int(caps[3]*100)}** | "
    f"NYSE Trading Days Left in Month: **{live['rem_today']}** | "
    f"Drift Band: **±{drift_band:.1f}%**"
)

# Top KPI Strip
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("QQQ Sleeve", f"{live['q_ticker']} ({live['w_sleeves']['QQQ']*100:.1f}%)")
c2.metric("GLD Sleeve", f"{live['w_sleeves']['GLD']*100:.1f}%", f"VolMult {live['g_tel']['vm_locked']:.2f}x")
c3.metric("ZROZ Sleeve", f"{live['w_sleeves']['ZROZ']*100:.1f}%", "ON" if live["z_tel"]["exp_live"] > 0 else "CASH")
c4.metric("DBMF Sleeve", f"{live['w_sleeves']['DBMF']*100:.1f}%", "Always-On")
c5.metric("SGOV / Cash", f"{live['w_sleeves']['SGOV']*100:.1f}%")

# ==============================================================================
# 6. LIVE EOD ORDER TICKET (WITH 5% NO-TRADE DRIFT BAND)
# ==============================================================================
st.markdown("---")
st.subheader("🧾 Live EOD Order Ticket (Next-Session Target)")

target_by_ticker = {"QLD": 0.0, "QQQ": 0.0, "PSQ": 0.0, "GLD": 0.0, "ZROZ": 0.0, "DBMF": 0.0, "SGOV": 0.0}
if live["q_ticker"] == "SGOV":
    target_by_ticker["SGOV"] += live["w_sleeves"]["QQQ"]
else:
    target_by_ticker[live["q_ticker"]] += live["w_sleeves"]["QQQ"]
target_by_ticker["GLD"]  += live["w_sleeves"]["GLD"]
target_by_ticker["ZROZ"] += live["w_sleeves"]["ZROZ"]
target_by_ticker["DBMF"] += live["w_sleeves"]["DBMF"]
target_by_ticker["SGOV"] += live["w_sleeves"]["SGOV"]

cur_total_val = sum(cur_shares[t] * live["prices"][t] for t in target_by_ticker)
has_holdings = cur_total_val > 0
ref_equity = cur_total_val if has_holdings else acct_equity

ticket_rows = []
for tkr in ["QLD", "QQQ", "PSQ", "GLD", "ZROZ", "DBMF", "SGOV"]:
    px = live["prices"][tkr]
    tgt_w = target_by_ticker[tkr] * 100.0
    cur_val = cur_shares[tkr] * px
    cur_w = (cur_val / ref_equity * 100.0) if has_holdings else 0.0
    if tgt_w == 0.0 and cur_w == 0.0:
        continue

    diff_w = tgt_w - cur_w
    tgt_val = (tgt_w / 100.0) * ref_equity
    tgt_sh = tgt_val / px
    delta_sh = tgt_sh - cur_shares[tkr]

    # Drift-Band Logic: Always execute full entry/exit (0% <-> >0%); otherwise require |drift| >= drift_band
    state_flip = (cur_w == 0.0 and tgt_w > 0.0) or (cur_w > 0.0 and tgt_w == 0.0)
    if not has_holdings:
        action = f"TARGET {tgt_sh:.1f} sh"
    elif state_flip or abs(diff_w) >= drift_band:
        action = f"🟢 BUY {delta_sh:+.1f} sh" if delta_sh > 0 else f"🔴 SELL {delta_sh:+.1f} sh"
    else:
        action = f"⚪ HOLD (Drift {diff_w:+.1f}% < {drift_band:.1f}%)"

    ticket_rows.append({
        "Ticker": tkr,
        "Last Px": f"${px:,.2f}",
        "Current Wt%": f"{cur_w:.1f}%" if has_holdings else "—",
        "Target Wt%": f"{tgt_w:.1f}%",
        "Drift%": f"{diff_w:+.1f}%" if has_holdings else "—",
        "Target $": f"${tgt_val:,.0f}",
        "Target Sh": round(tgt_sh, 2),
        "Action (EOD)": action,
    })

st.dataframe(pd.DataFrame(ticket_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# 7. LIVE READINESS & ARMING STATUS PANEL (✅ / ⬜)
# ==============================================================================
st.markdown("---")
st.subheader("🧭 Live Readiness & Arming Status")

col_q, col_g, col_z = st.columns(3)

with col_q:
    qt = live["q_tel"]
    st.markdown("**1. QQQ CleanStack + `Bot_VIX_T1`**")
    st.markdown(
        f"- {chk(qt['abv200'])} Bull Regime: `QQQ > 200D` (${qt['px']:.2f} vs ${qt['sma200']:.2f})\n"
        f"- {chk(qt['rv20'] <= 25.0)} Calm Vol (`2x QLD`): `RV20 ≤ 25%` ({qt['rv20']:.1f}%)\n"
        f"- {chk(qt['in_psq'])} `PSQ` Exhaustion Active (Hold: {qt['psq_hd']}/10d)\n"
        f"  - {chk(qt['rsi2'] >= 90)} `RSI(2) ≥ 90` ({qt['rsi2']:.1f}) | {chk(qt['ibs'] >= 0.70)} `IBS ≥ 0.70` ({qt['ibs']:.2f})\n"
        f"  - {chk(qt['qqq_spy5'] > 2.0)} `QQQ/SPY 5d > 2%` ({qt['qqq_spy5']:+.2f}%) | {chk(qt['post_opex'])} Post-OpEx\n"
        f"- {chk(qt['bot_active'])} **`Bot_VIX_T1` Override (`1x QQQ`)** ({qt['bot_rem']}/21d rem)\n"
        f"  - {chk(qt['vix_arm5d'])} Armed (5d): `VIX/VIX3M ≥ 1.05` ({qt['vix_rat']:.2f}) & `VRP ≥ 10` ({qt['vrp']:+.1f})\n"
        f"  - {chk(qt['vix_roll'])} Rollover: VIX Down or Wick ≤ -5% ({qt['vix_wick']:.1f}%)\n"
        f"  - {chk(qt['vix_alt'])} Alt Climax: `Ratio ≥ 1.10 & VRP ≥ 8 & Wick ≤ -8%`"
    )

with col_g:
    gt = live["g_tel"]
    st.markdown("**2. GLD Monthly (`Binary 2-of-3` + `Vol_Mult`)**")
    st.markdown(
        f"- {chk(live['rem_today'] == 1)} **Month-End Rebalance Day** ({live['rem_today']} trading day(s) left)\n"
        f"- {chk(gt['votes'] >= 2)} **Binary 2-of-3 Votes:** `{gt['votes']} / 3`\n"
        f"  - {chk(gt['r6m'] > 0)} `6M Return > 0%` ({gt['r6m']:+.1f}%)\n"
        f"  - {chk(gt['px'] > gt['sma210'])} `GLD > 210D SMA` (${gt['px']:.2f} vs ${gt['sma210']:.2f})\n"
        f"  - {chk(gt['r12m'] > 0)} `12M Return > 0%` ({gt['r12m']:+.1f}%)\n"
        f"- **Vol-Target Sizing (`15% / RV20`):**\n"
        f"  - Locked Month Multiplier: **`{gt['vm_locked']:.2f}x`**\n"
        f"  - Live Spot `RV20`: `{gt['rv20']:.1f}%` (Preview: `{gt['vm_today']:.2f}x`)"
    )

with col_z:
    zt = live["z_tel"]
    st.markdown("**3. ZROZ Full Stack + DBMF**")
    st.markdown(
        f"- {chk(zt['anc_live'])} Monthly `210D` Anchor (${zt['px']:.2f} vs ${zt['sma210']:.2f})\n"
        f"- {chk(zt['me5_next'])} Month-End 5D Window (Next session rem: `{live['rem_next']}d`)\n"
        f"- {chk(zt['step_out'])} **Step-Out (`0%`) Active** (Exit `< 3D SMA` ${zt['sma3']:.2f})\n"
        f"  - {chk(zt['ibs'] >= 0.85)} `IBS ≥ 0.85` ({zt['ibs']:.2f}) & {chk(zt['rsi2'] >= 90)} `RSI(2) ≥ 90` ({zt['rsi2']:.1f})\n"
        f"- {chk(zt['dip_buy'])} **Dip-Buy (`100%`) Active** (Exit `IBS > 0.75`)\n"
        f"  - {chk(zt['ibs'] <= 0.15)} `IBS ≤ 0.15` ({zt['ibs']:.2f}) & {chk(zt['rsi2'] <= 10)} `RSI(2) ≤ 10` ({zt['rsi2']:.1f})\n"
        f"- ✅ **DBMF Ballast:** Always-On (`10%` base → `{live['w_sleeves']['DBMF']*100:.1f}%` recycled)"
    )

# ==============================================================================
# 8. PERFORMANCE AUDIT & EQUITY / DRAWDOWN / WEIGHTS CHART (2020–PRESENT)
# ==============================================================================
st.markdown("---")
st.subheader("📊 Historical Backtest (2020–Present, Net of Friction)")

eval_start = "2020-01-01"
p_sub = port_ret.loc[eval_start:]
q_sub = qqq_ret.loc[eval_start:]
rf_sub = rf_ser.loc[eval_start:]
w_sub = weights_df.loc[eval_start:]

m_port = calc_perf_metrics(p_sub, rf_sub)
m_qqq  = calc_perf_metrics(q_sub, rf_sub)
perf_df = pd.DataFrame([
    {"Strategy": f"Engine ({int(caps[0]*100)}/{int(caps[1]*100)}/{int(caps[2]*100)}/{int(caps[3]*100)})", **m_port},
    {"Strategy": "QQQ Buy & Hold", **m_qqq},
])
st.dataframe(perf_df, use_container_width=True, hide_index=True)

eq_p = (1.0 + p_sub).cumprod()
eq_q = (1.0 + q_sub).cumprod()
dd_p = (eq_p / eq_p.cummax() - 1.0) * 100.0
dd_q = (eq_q / eq_q.cummax() - 1.0) * 100.0

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
    row_heights=[0.48, 0.24, 0.28],
    subplot_titles=("Growth of $1 (Log Scale)", "Drawdown (%)", "Daily Recycled Portfolio Weights (%)"),
)

fig.add_trace(go.Scatter(x=eq_p.index, y=eq_p, name="Engine", line=dict(color="#00cc96", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=eq_q.index, y=eq_q, name="QQQ B&H", line=dict(color="#888888", width=1.4, dash="dot")), row=1, col=1)

fig.add_trace(go.Scatter(x=dd_p.index, y=dd_p, name="Engine DD", line=dict(color="#00cc96", width=1.5), showlegend=False), row=2, col=1)
fig.add_trace(go.Scatter(x=dd_q.index, y=dd_q, name="QQQ DD", line=dict(color="#888888", width=1.2, dash="dot"), showlegend=False), row=2, col=1)

palette = {"QQQ_Sleeve": "#636efa", "GLD": "#fecb52", "ZROZ": "#ef553b", "DBMF": "#ab63fa", "SGOV_Cash": "#7f7f7f"}
for col in ["QQQ_Sleeve", "GLD", "ZROZ", "DBMF", "SGOV_Cash"]:
    fig.add_trace(
        go.Scatter(
            x=w_sub.index, y=w_sub[col] * 100.0, name=col, stackgroup="one",
            mode="none", fillcolor=palette[col],
        ),
        row=3, col=1,
    )

fig.update_yaxes(type="log", row=1, col=1)
fig.update_yaxes(range=[0, 100], row=3, col=1)
fig.update_layout(height=780, template="plotly_dark", hovermode="x unified", margin=dict(l=40, r=20, t=40, b=20))
st.plotly_chart(fig, use_container_width=True)
