import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shared_data import load_all_fred

SECTORS = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
PEAK_BYPASS_DATE = pd.Timestamp("2026-10-06")

# ==============================================================================
# HELPERS
# ==============================================================================
def to_naive_index(idx, is_intraday=False):
    if is_intraday:
        dt = pd.to_datetime(idx, errors="coerce", utc=True)
        return dt.tz_convert("America/New_York").tz_localize(None)
    s = pd.Series(idx).astype(str).str.slice(0, 10)
    return pd.DatetimeIndex(pd.to_datetime(s, format="%Y-%m-%d", errors="coerce"))

def extract_series(df_or_s, col_name=None, is_intraday=False):
    if isinstance(df_or_s, pd.Series):
        s = df_or_s.dropna()
    elif col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        s = s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    else:
        s = df_or_s.iloc[:, 0].dropna()
    s = s.copy()
    s.index = to_naive_index(s.index, is_intraday=is_intraday)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s

def align_ffill(series, target_index, limit=None):
    if series is None or len(series) == 0:
        return pd.Series(np.nan, index=target_index)
    s = series.copy()
    s.index = to_naive_index(s.index, is_intraday=False)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    union_idx = target_index.union(s.index).sort_values()
    aligned = s.reindex(union_idx).ffill(limit=limit)
    return aligned.reindex(target_index)

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(loss != 0, 100.0)

def calc_macd(series, fast=12, slow=26, signal=9):
    macd_line = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, sig_line, macd_line - sig_line

def calc_cta_zscore(spx_series):
    ret = spx_series.pct_change()
    rv20 = (ret.rolling(20).std() * np.sqrt(252)).clip(lower=0.06)
    trends = []
    for lb in [10, 20, 60, 120]:
        raw_tr = spx_series.pct_change(lb) / (rv20 * np.sqrt(lb / 252.0))
        trends.append(np.tanh(raw_tr / 1.5))
    raw_pos = sum(trends) / len(trends) / rv20
    mu = raw_pos.rolling(252, min_periods=60).mean()
    sd = raw_pos.rolling(252, min_periods=60).std().replace(0, np.nan)
    return (raw_pos - mu) / sd

def calc_5dma_exit_returns(spx_series, sma5_series, max_hold=15):
    spx = spx_series.values
    s5 = sma5_series.values
    n = len(spx)
    out = np.full(n, np.nan)
    for i in range(n - 1):
        if np.isnan(spx[i]):
            continue
        end_j = min(i + max_hold, n - 1)
        exit_px = np.nan
        for j in range(i + 1, end_j + 1):
            if not np.isnan(s5[j]) and spx[j] > s5[j]:
                exit_px = spx[j]
                break
        if np.isnan(exit_px) and (end_j == i + max_hold):
            exit_px = spx[end_j]
        if not np.isnan(exit_px):
            out[i] = (exit_px / spx[i] - 1.0) * 100.0
    return pd.Series(out, index=spx_series.index)

def debounce(series, cooldown=10):
    arr = series.fillna(False).values
    out = np.zeros(len(arr), dtype=bool)
    last_idx = -cooldown - 1
    for i, val in enumerate(arr):
        if val and (i - last_idx) > cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

def compute_hybrid_signals(df, sector_df, combo_window=5, cooldown=10, epi_lookback=60):
    """Computes all core + Revision 2 validated signals, dynamic 60d epicenter, and synthetic McClellan."""
    d = df.copy()
    d["DMA50_slope"]  = d["SMA50"].diff(5)
    d["DMA200_slope"] = d["SMA200"].diff(10)
    d["VIX_DMA50"]    = d["VIX"].rolling(50).mean()

    rng = (d["SPX_H"] - d["SPX_L"]).replace(0, np.nan)
    d["Close_Pos"] = (d["SPX"] - d["SPX_L"]) / rng
    d["Range_ATR"] = rng / d["ATR14"].replace(0, np.nan)

    if sector_df is not None and not sector_df.empty:
        sec_aligned = sector_df.reindex(d.index).ffill()
        avail_secs = [s for s in SECTORS if s in sec_aligned.columns]
        rs_df = sec_aligned[avail_secs].div(d["SPX"], axis=0)
        rs_60d = rs_df.pct_change(epi_lookback, fill_method=None).shift(1)
        rs_10d = rs_df.pct_change(10, fill_method=None)

        valid_rows = rs_60d.notna().any(axis=1)
        worst_sec = pd.Series(index=d.index, dtype=object)
        worst_sec.loc[valid_rows] = rs_60d.loc[valid_rows].idxmin(axis=1)
        d["Dyn_Epicenter"] = worst_sec

        col_idx = [avail_secs.index(x) if pd.notna(x) else -1 for x in worst_sec]
        vals_10d = rs_10d.values
        d["Dyn_Epi_RS10d"] = [vals_10d[i, c] if c != -1 else np.nan for i, c in enumerate(col_idx)]
        current_epi = worst_sec.dropna().iloc[-1] if worst_sec.notna().any() else "N/A"

        # Synthetic McClellan Oscillator (EMA19 - EMA39 of Net Advancing SPDR Sectors)
        sec_ret = sec_aligned[avail_secs].pct_change()
        net_adv = (sec_ret > 0).sum(axis=1) - (sec_ret < 0).sum(axis=1)
        d["Syn_NYMO"]   = net_adv.ewm(span=19, adjust=False).mean() - net_adv.ewm(span=39, adjust=False).mean()
        d["Syn_NYMO_Z"] = (
            (d["Syn_NYMO"] - d["Syn_NYMO"].rolling(252, min_periods=60).mean())
            / d["Syn_NYMO"].rolling(252, min_periods=60).std().replace(0, np.nan)
        )
    else:
        d["Dyn_Epicenter"] = "N/A"
        d["Dyn_Epi_RS10d"] = np.nan
        d["Syn_NYMO"]      = np.nan
        d["Syn_NYMO_Z"]    = np.nan
        current_epi = "N/A"

    gate_200   = d["SPX"] < d["SMA200"]
    dd_60      = d["SPX"] / d["SPX"].rolling(60).max() - 1.0
    early_bear = (d["SPX"] < d["SMA50"]) & (d["DMA50_slope"] < 0) & ((dd_60 <= -0.04) | (d.index >= PEAK_BYPASS_DATE))
    gate_bear  = gate_200 | early_bear

    up_day     = d["SPX"] > d["SPX"].shift(1)
    dn_day     = d["SPX"] < d["SPX"].shift(1)
    vix_up     = d["VIX"] > d["VIX"].shift(1)
    vix_dn     = d["VIX"] < d["VIX"].shift(1)
    anti_qe_ok = d["Liq_4w_B"].isna() | (d["Liq_4w_B"] < 75.0)

    # 1. TOP: 200-DMA Reject (+Bull-Trap & Anti-QE)
    near_200 = (
        (d["SPX"].shift(1) >= d["SMA200"].shift(1) * 0.985)
        & (d["SPX"].shift(1) <= d["SMA200"].shift(1) * 1.020)
    )
    slope_200_ok = (d["DMA200_slope"] < 0) | (d.index >= PEAK_BYPASS_DATE)
    t1_200_base = gate_200 & slope_200_ok & near_200 & dn_day & anti_qe_ok
    t1_200_trap = (
        slope_200_ok
        & (d["SPX_H"] >= d["SMA200"] * 0.99)
        & (d["SPX_H"] <= d["SMA200"] * 1.025)
        & ((d["Close_Pos"] <= 0.30) | (d["SPX"] < d["SPX_O"]))
        & vix_up
        & anti_qe_ok
    )
    t1_200 = t1_200_base | t1_200_trap

    # 2. TOP: 50-DMA + VIX Floor (with Early-Bear Gate)
    near_50 = (
        (d["SPX"].shift(1) >= d["SMA50"].shift(1) * 0.985)
        & (d["SPX"].shift(1) <= d["SMA50"].shift(1) * 1.020)
    )
    dma50_rej = gate_bear & (d["DMA50_slope"] < 0) & near_50 & dn_day
    vix_low = (
        (d["VIX"] <= 21.0)
        | ((d["VIX"] <= d["VIX"].rolling(20).min()) & (d["VIX"] < d["VIX_DMA50"]))
    )
    vix_floor = gate_bear & vix_low
    r_50  = dma50_rej.rolling(combo_window).max().fillna(0).astype(bool)
    r_vix = vix_floor.rolling(combo_window).max().fillna(0).astype(bool)
    t2_50vix = r_50 & r_vix

    # 3. TOP: VIX + Dynamic Epicenter (with Early-Bear Gate)
    dyn_epi_exh = gate_bear & (d["SPX"].pct_change(10, fill_method=None) > 0.02) & (d["Dyn_Epi_RS10d"] < -0.015)
    r_epi = dyn_epi_exh.rolling(combo_window).max().fillna(0).astype(bool)
    t3_vixepi = r_vix & r_epi

    # 4. TOP: Fed Liquidity Drain (10d) — gated by RSI14 > 45
    if "Net_Liq_B" in d.columns:
        t4_fed = gate_200 & (d["Net_Liq_B"].pct_change(10, fill_method=None) < -0.015) & (d["RSI14"] > 45.0) & dn_day
    else:
        t4_fed = pd.Series(False, index=d.index)

    # 5. TOP (NEW): Bear-Market RSI(14) 50-Wall (9.96 PF)
    t5_rsi50 = gate_bear & (d["RSI14"] >= 48.0) & (d["RSI14"] <= 55.0) & (d["RSI2"] >= 80.0) & (d["VIX_Ratio"] <= 0.92)

    # 6. TOP (NEW): Quiet Complacency Top (2.27 PF)
    t6_quiet = gate_bear & (d["RSI2"] >= 80.0) & (d["Range_ATR"] <= 0.70) & (d["VIX_Z"] <= -0.50)

    # 7. TOP (NEW): Crisis / Vol-Crush Bounce Top (2.22 PF)
    cb_arm = (gate_200 | (d["VIX_Z"] <= -1.40)) & (d["RSI2"] >= 75.0) & (d["VRP"] <= -3.0)
    cb_armed = cb_arm.shift(1).rolling(2).max().fillna(0).astype(bool)
    t7_crisis = cb_armed & dn_day

    # 8. TOP (NEW, OPTIONAL): Synthetic McClellan Breadth Top (2.13 PF)
    nymo_ob = d["Syn_NYMO_Z"].shift(1).rolling(3).max() >= 1.4
    t8_mcclellan = gate_bear & nymo_ob & (d["Syn_NYMO"] < d["Syn_NYMO"].shift(1)) & dn_day

    # 9. BOT (NEW): Panic Flush Turn v1 (2.01 PF)
    panic_day = (
        ((d["SMA20"] - d["SPX_L"]) >= (2.0 * d["ATR14"]))
        & (d["VIX_Ratio"] >= 1.02)
        & (d["VRP"] >= 6.0)
    )
    panic_armed = panic_day.shift(1).rolling(3).max().fillna(0).astype(bool)
    b_panic = panic_armed & up_day & vix_dn

    # 10. BOT: 3-Way Major Bottom v1 (2.48 PF)
    vix_high    = (d["VIX"].shift(1) >= d["VIX_DMA50"].shift(1) * 1.20) | (d["VIX"].shift(1) >= 30.0)
    vix_exh     = gate_200 & vix_high & (d["VIX"].pct_change(fill_method=None) < -0.04) & up_day
    stretch_rev = gate_200 & (d["SPX"].shift(1) < d["SMA50"].shift(1) * 0.92) & up_day
    rsi_hook    = gate_200 & (d["RSI14"].shift(1) < 30.0) & (d["RSI14"] > d["RSI14"].shift(1)) & up_day

    rb_vix = vix_exh.rolling(combo_window).max().fillna(0).astype(bool)
    rb_str = stretch_rev.rolling(combo_window).max().fillna(0).astype(bool)
    rb_rsi = rsi_hook.rolling(combo_window).max().fillna(0).astype(bool)
    b_3way = rb_vix & rb_str & rb_rsi

    d["Sig_Top_200D"]         = debounce(t1_200, cooldown)
    d["Sig_Top_50VIX"]        = debounce(t2_50vix, cooldown)
    d["Sig_Top_VixEpi"]       = debounce(t3_vixepi, cooldown)
    d["Sig_Top_LiqDrain"]     = debounce(t4_fed, cooldown)
    d["Sig_Top_RSI50"]        = debounce(t5_rsi50, cooldown)
    d["Sig_Top_Quiet"]        = debounce(t6_quiet, cooldown)
    d["Sig_Top_CrisisBounce"] = debounce(t7_crisis, cooldown)
    d["Sig_Top_McClellan"]    = debounce(t8_mcclellan, cooldown)
    d["Sig_Bot_PanicTurn"]    = debounce(b_panic, cooldown)
    d["Sig_Bot_3Way"]         = debounce(b_3way, cooldown)

    # Diagnostic flags for Criteria Breakdown readiness view
    d["_gate_bear"]      = gate_bear
    d["_raw_vix_floor"]  = r_vix
    d["_raw_50_rej"]     = r_50
    d["_raw_epi_exh"]    = r_epi
    d["_raw_3way_vix"]   = rb_vix
    d["_raw_3way_str"]   = rb_str
    d["_raw_3way_rsi"]   = rb_rsi
    d["_slope_200_ok"]   = slope_200_ok
    d["_near_200"]       = near_200
    d["_cb_armed"]       = cb_arm | cb_armed
    d["_panic_armed"]    = panic_day | panic_armed
    d["_nymo_ob"]        = nymo_ob.fillna(False)
    return d, current_epi

def chk(flag, text):
    return f"- {'✅' if flag else '⬜'} {text}"

def render_signal_alert(active_alerts):
    if not active_alerts:
        return
    has_top = any(a["side"] == "SHORT" for a in active_alerts)
    has_bot = any(a["side"] == "LONG" for a in active_alerts)

    if has_top and has_bot:
        bg, border, accent, hdr = "#3b2a0c", "#f59e0b", "#fbbf24", "⚠️ CONFLICTING SIGNALS ACTIVE (TOP + BOTTOM)"
    elif has_top:
        bg, border, accent, hdr = "#3b0d14", "#ef4444", "#fca5a5", "🚨 ACTIVE TOPPING / SHORT ALERT"
    else:
        bg, border, accent, hdr = "#0a3322", "#22c55e", "#4ade80", "🚨 ACTIVE BOTTOMING / LONG ALERT"

    items_html = "".join(
        f'<div style="margin-top:8px;padding:10px 14px;background:rgba(0,0,0,0.28);'
        f'border-left:4px solid {a["color"]};border-radius:6px;">'
        f'<div style="font-size:17px;font-weight:800;color:#ffffff;">{a["title"]} '
        f'<span style="font-size:13px;font-weight:600;color:{accent};">({a["horizon"]})</span></div>'
        f'<div style="font-size:14px;color:#e5e7eb;margin-top:2px;">{a["detail"]}</div>'
        f'</div>'
        for a in active_alerts
    )

    html = (
        f'<div style="background:{bg};border:2px solid {border};border-radius:12px;'
        f'padding:16px 20px;margin-bottom:16px;box-shadow:0 0 18px rgba(0,0,0,0.45);">'
        f'<div style="font-size:13px;font-weight:800;letter-spacing:1.2px;color:{accent};">{hdr}</div>'
        f'{items_html}</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def render_binary_hero(title, verdict, confidence, band_label, action_text, meta_text, veto_msg=None, high_cut=85):
    if veto_msg:
        bg, border, accent = "#3b1219", "#ef4444", "#fca5a5"
    elif verdict == "YES" and confidence >= high_cut:
        bg, border, accent = "#0d3321", "#22c55e", "#4ade80"
    elif verdict == "YES":
        bg, border, accent = "#0e3138", "#14b8a6", "#2dd4bf"
    elif confidence >= 50:
        bg, border, accent = "#3b2a0c", "#f59e0b", "#fbbf24"
    else:
        bg, border, accent = "#1c2128", "#4b5563", "#9ca3af"

    veto_html = f'<div style="margin-top:8px;color:#fca5a5;font-weight:700;">⛔ HARD VETO: {veto_msg}</div>' if veto_msg else ""
    html = (
        f'<div style="background:{bg};border:2px solid {border};border-radius:10px;padding:18px 22px;margin-bottom:14px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">'
        f'<div>'
        f'<div style="font-size:12px;letter-spacing:1px;text-transform:uppercase;color:#d1d5db;">{title}</div>'
        f'<div style="font-size:34px;font-weight:800;color:{accent};line-height:1.15;margin-top:2px;">'
        f'{verdict} <span style="font-size:18px;font-weight:600;color:#e5e7eb;">— {band_label}</span>'
        f'</div></div>'
        f'<div style="text-align:right;">'
        f'<div style="font-size:12px;text-transform:uppercase;color:#d1d5db;">Confidence</div>'
        f'<div style="font-size:32px;font-weight:800;color:{accent};line-height:1.1;">{confidence}%</div>'
        f'</div></div>'
        f'<div style="margin-top:10px;font-size:15px;color:#f3f4f6;"><b>Stance:</b> {action_text}</div>'
        f'{veto_html}'
        f'<div style="margin-top:8px;font-size:12px;color:#9ca3af;">{meta_text}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

# ==============================================================================
# GOLD TACTICAL OVERLAY (LAYER 2 — STRICTLY TWO-LAYER HIERARCHICAL STATE MACHINE)
# ==============================================================================
def _normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.index = to_naive_index(out.index, is_intraday=False)
    return out[out.index.notna()].sort_index()

def compute_tactical_pillars(gc_df: pd.DataFrame, gld_df=None, gvz_series=None) -> pd.DataFrame:
    out = _normalize_ohlc(gc_df)[["Open", "High", "Low", "Close"]].dropna().copy()
    c, h, l = out["Close"], out["High"], out["Low"]

    if gld_df is not None and not gld_df.empty:
        gld_clean = _normalize_ohlc(gld_df)
        out["GLD_Close"] = gld_clean["Close"].reindex(out.index)
        out["GLD_Volume"] = gld_clean["Volume"].reindex(out.index)

    if gvz_series is not None and not gvz_series.empty:
        gvz_clean = gvz_series.copy()
        gvz_clean.index = to_naive_index(gvz_clean.index, is_intraday=False)
        out["GVZ"] = gvz_clean.reindex(out.index).ffill(limit=5)
    else:
        out["GVZ"] = np.nan

    out["EMA20"] = c.ewm(span=20, adjust=False).mean()
    out["EMA50"] = c.ewm(span=50, adjust=False).mean()
    out["SMA200"] = c.rolling(200).mean()

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["ATR10"] = tr.ewm(alpha=1 / 10, adjust=False).mean()
    out["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["ATR20"] = tr.ewm(alpha=1 / 20, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    out["DD_252"] = (c / c.rolling(252, min_periods=60).max()) - 1.0

    ema20_rising = out["EMA20"] > out["EMA20"].shift(3)
    higher_low = l.rolling(10).min() > l.shift(10).rolling(30).min()
    out["T1_Structure"] = (c > out["EMA20"]) & ema20_rising & higher_low

    above_ema = (c > out["EMA20"]).astype(int)
    out["EMA20_Streak"] = above_ema.groupby((above_ema == 0).cumsum()).cumsum()

    gvz_ma20 = out["GVZ"].rolling(20).mean()
    gvz_calm = (out["GVZ"] < gvz_ma20) | (out["GVZ"] < out["GVZ"].rolling(20).max() * 0.90)
    atr_ratio_calm = (out["ATR10"] / out["ATR20"].replace(0, np.nan)) < 1.00
    out["T2_Volatility"] = np.where(out["GVZ"].notna(), gvz_calm, atr_ratio_calm)

    rsi_shift = (out["RSI14"] > 55.0) & (out["RSI14"].rolling(10).min() > 38.0)
    atr_thrust = c > (out["EMA20"] + 1.0 * out["ATR14"])
    out["T3_Momentum"] = rsi_shift | atr_thrust

    if "GLD_Volume" in out.columns and "GLD_Close" in out.columns:
        gld_up = out["GLD_Close"].diff() > 0
        up_vol = out["GLD_Volume"].where(gld_up, 0.0).rolling(10).sum()
        dn_vol = out["GLD_Volume"].where(~gld_up, 0.0).rolling(10).sum()
        vol_ratio = up_vol / dn_vol.replace(0, np.nan)
        t4_valid = out["GLD_Volume"].rolling(10).count() == 10
        out["GLD_Vol_Ratio"] = vol_ratio
        out["T4_Flow"] = np.where(t4_valid, vol_ratio > 1.20, np.nan)
    else:
        out["GLD_Vol_Ratio"] = np.nan
        out["T4_Flow"] = np.nan

    pillar_cols = ["T1_Structure", "T2_Volatility", "T3_Momentum", "T4_Flow"]
    pillars_num = out[pillar_cols].astype(float)
    out["Tactical_Votes"] = pillars_num.sum(axis=1)
    out["Tactical_Available"] = pillars_num.notna().sum(axis=1).replace(0, np.nan)
    out["Tactical_Ratio"] = (out["Tactical_Votes"] / out["Tactical_Available"]).fillna(0.0)
    out["Capitulation_Stabilize"] = (c > c.shift(1)) & (l > l.rolling(5).min().shift(1))
    return out

def compute_secular_latch(secular_score: pd.Series, index: pd.DatetimeIndex, invalidation_mask=None, latch_days: int = 45):
    score = secular_score.copy()
    score.index = to_naive_index(score.index, is_intraday=False)
    score = score.reindex(index).ffill().fillna(0.0)

    if invalidation_mask is not None:
        inval = invalidation_mask.copy()
        inval.index = to_naive_index(inval.index, is_intraday=False)
        inval = inval.reindex(index).fillna(False).astype(bool)
    else:
        inval = pd.Series(False, index=index)

    n = len(index)
    latched = np.zeros(n)
    days_remaining = np.zeros(n, dtype=int)
    broken_flag = np.zeros(n, dtype=bool)

    curr_val = 0.0
    timer = 0
    s_arr = score.to_numpy()
    inv_arr = inval.to_numpy()

    for i in range(n):
        if inv_arr[i]:
            curr_val = 0.0
            timer = 0
            broken_flag[i] = True
        elif s_arr[i] >= 50.0:
            curr_val = max(curr_val if timer > 0 else 0.0, s_arr[i])
            timer = latch_days
        elif timer > 0:
            timer -= 1
            if timer == 0:
                curr_val = 0.0

        latched[i] = max(s_arr[i], curr_val)
        days_remaining[i] = timer

    return (
        pd.Series(latched, index=index, name="Secular_Latched"),
        pd.Series(days_remaining, index=index, name="Latch_Days_Left"),
        pd.Series(broken_flag, index=index, name="Latch_Broken"),
    )

def evaluate_gold_tactical_overlay(
    gc_df: pd.DataFrame,
    secular_score_series: pd.Series,
    gsr_series=None,
    gld_df=None,
    gvz_series=None,
    qualitative_override: int = 0,
    latch_days: int = 45,
) -> dict:
    df = compute_tactical_pillars(gc_df, gld_df=gld_df, gvz_series=gvz_series)

    invalidation_mask = None
    if gsr_series is not None and not gsr_series.empty:
        gsr = gsr_series.copy()
        gsr.index = to_naive_index(gsr.index, is_intraday=False)
        gsr = gsr.reindex(df.index).ffill()
        invalidation_mask = gsr > gsr.rolling(252, min_periods=120).max().shift(1)

    latched_s, days_left_s, broken_s = compute_secular_latch(
        secular_score=secular_score_series,
        index=df.index,
        invalidation_mask=invalidation_mask,
        latch_days=latch_days,
    )

    raw_score = float(secular_score_series.reindex(df.index).ffill().fillna(0.0).iloc[-1])
    latched_score = float(latched_s.iloc[-1])
    latch_days_left = int(days_left_s.iloc[-1])
    latch_broken_recently = bool(broken_s.iloc[-5:].any())

    tilt = int(np.clip(qualitative_override, -10, 10))
    if latched_score < 90.0:
        effective_score = float(np.clip(latched_score + tilt, 0.0, 85.0))
    else:
        effective_score = float(np.clip(latched_score + tilt, 0.0, 100.0))

    latest = df.iloc[-1]
    close = float(latest["Close"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])
    sma200 = float(latest["SMA200"]) if pd.notna(latest["SMA200"]) else np.nan
    atr14 = float(latest["ATR14"])
    rsi14 = float(latest["RSI14"])
    gvz_val = float(latest["GVZ"]) if pd.notna(latest["GVZ"]) else np.nan
    dd_252 = float(latest["DD_252"]) if pd.notna(latest["DD_252"]) else 0.0
    swing_low_20 = float(df["Low"].iloc[-20:].min())

    ema_buffer_px = ema20 + 0.25 * atr14
    atr_thrust_px = ema20 + 1.00 * atr14
    upgraded_b_pass = (
        (float(latest["Tactical_Ratio"]) >= 0.75)
        and (int(latest["EMA20_Streak"]) >= 2)
        and bool(latest["T3_Momentum"])
        and (close > ema_buffer_px)
    )

    missing = []
    if effective_score >= 90.0:
        tier = "CAPITULATION"
        tier_label = "CAPITULATION (≥90%)"
        triggered = bool(latest["Capitulation_Stabilize"]) or (float(latest["Tactical_Ratio"]) >= 0.50)
        stop_px = min(swing_low_20, close - 3.5 * atr14)
        stop_rule = "3.5× ATR (Crisis Width)"
        target_alloc = "100% (Full Deployment)" if triggered else "0% — Wait for 2d Stabilization"
        if not triggered:
            missing.append("Close > Prior Close + Higher Low (or 2/4 Tactical Pillars)")
    elif effective_score >= 65.0:
        tier = "CONFIRMED_PIVOT"
        tier_label = "CONFIRMED PIVOT (65%–85%)"
        triggered = float(latest["Tactical_Ratio"]) >= 0.50
        stop_px = min(swing_low_20, close - 3.0 * atr14)
        stop_rule = "3.0× ATR"
        target_alloc = "75% (Core Entry)" if triggered else "0% — Wait for 2/4 Tactical Pillars"
        if not triggered:
            missing.append("At least 2 of 4 Tactical Pillars")
    elif effective_score >= 40.0:
        tier = "ARMED_HAWKISH"
        tier_label = "ARMED / HAWKISH (40%–60%)"
        triggered = upgraded_b_pass
        stop_px = max(swing_low_20, close - 2.5 * atr14)
        stop_rule = "2.5× ATR / 20d Swing Low"
        if triggered:
            target_alloc = "50%+ (Scale Above EMA50)" if close > ema50 else "35% (Tranche 1 Starter)"
        else:
            target_alloc = "0% Tactical (Optional 10–15% Unleveraged Core Only)" if tilt > 0 else "0% — Standby (Wait for Upgraded B)"
            if float(latest["Tactical_Ratio"]) < 0.75:
                missing.append("3/4 Tactical Quorum")
            if int(latest["EMA20_Streak"]) < 2:
                missing.append(f"2+ Closes > EMA20 (Currently {int(latest['EMA20_Streak'])}d)")
            if not bool(latest["T3_Momentum"]):
                missing.append(f"Momentum Shift: RSI > 55 (now {rsi14:.1f}) or Close > ${atr_thrust_px:,.0f}")
            if close <= ema_buffer_px:
                missing.append(f"Buffer Close > EMA20 + 0.25×ATR (${ema_buffer_px:,.2f})")
    else:
        tier = "DISARMED"
        tier_label = "DISARMED (<40%)"
        triggered = False
        stop_px = np.nan
        stop_rule = "N/A"
        target_alloc = "0% — Blocked (Secular Gate Closed)"
        missing.append("Secular Score ≥ 40% to Arm Gate")

    status_call = "FIRE — EXECUTE TRANCHE" if triggered else (
        "STANDBY — WATCHING TRIGGER" if effective_score >= 40.0 else "BLOCKED — DISARMED"
    )

    return {
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "close": close, "ema20": ema20, "ema50": ema50, "sma200": sma200,
        "atr14": atr14, "rsi14": rsi14, "gvz": gvz_val, "dd_252_pct": dd_252 * 100.0,
        "ema_buffer_px": ema_buffer_px, "atr_thrust_px": atr_thrust_px,
        "secular_raw": raw_score, "secular_latched": latched_score,
        "latch_days_left": latch_days_left, "latch_broken_recently": latch_broken_recently,
        "qualitative_tilt": tilt, "effective_score": effective_score,
        "tier": tier, "tier_label": tier_label, "triggered": triggered,
        "status_call": status_call, "target_alloc": target_alloc,
        "stop_px": round(stop_px, 2) if pd.notna(stop_px) else None, "stop_rule": stop_rule,
        "tactical_votes": int(latest["Tactical_Votes"]),
        "tactical_available": int(latest["Tactical_Available"]) if pd.notna(latest["Tactical_Available"]) else 0,
        "ema20_streak": int(latest["EMA20_Streak"]),
        "gld_vol_ratio": float(latest["GLD_Vol_Ratio"]) if pd.notna(latest["GLD_Vol_Ratio"]) else np.nan,
        "missing_triggers": missing,
        "pillars": [
            {
                "Pillar": "T1: Structure (Close > EMA20 + Higher Low)",
                "Reading": f"Close ${close:,.2f} vs EMA20 ${ema20:,.2f} ({int(latest['EMA20_Streak'])}d streak)",
                "Status": "✅" if bool(latest["T1_Structure"]) else "⬜",
            },
            {
                "Pillar": "T2: Gold Volatility (GVZ / ATR Calm)",
                "Reading": f"GVZ {gvz_val:.2f}" if pd.notna(gvz_val) else "ATR10/ATR20 fallback",
                "Status": "✅" if bool(latest["T2_Volatility"]) else "⬜",
            },
            {
                "Pillar": "T3: Momentum Polarity (RSI>55 or +1 ATR)",
                "Reading": f"RSI(14): {rsi14:.1f} | 1-ATR Level: ${atr_thrust_px:,.2f}",
                "Status": "✅" if bool(latest["T3_Momentum"]) else "⬜",
            },
            {
                "Pillar": "T4: Institutional Flow (GLD Up/Dn Vol > 1.2)",
                "Reading": f"10d Ratio: {latest['GLD_Vol_Ratio']:.2f}x" if pd.notna(latest["GLD_Vol_Ratio"]) else "GLD Vol Unavailable",
                "Status": "✅" if (pd.notna(latest["T4_Flow"]) and bool(latest["T4_Flow"])) else ("⬜" if pd.notna(latest["T4_Flow"]) else "—"),
            },
        ],
    }

def render_gold_tactical_overlay(gc_df: pd.DataFrame, secular_score_series: pd.Series, gsr_series=None, gld_df=None, gvz_series=None, latch_days: int = 45) -> dict:
    st.markdown("---")
    st.subheader("Tactical Execution Overlay (Layer 2)")

    override_options = {
        "Defensive (-10%) — Expect Deeper Flush": -10,
        "Neutral (0%) — Pure Model": 0,
        "Fed-Bailout Skeptic (+10%) — Expect Stealth Pivot": 10,
    }
    selected_label = st.radio(
        "Qualitative Macro Tilt (Bounded ±10% — adjusts readiness only; never bypasses tactical trigger or stops)",
        options=list(override_options.keys()),
        index=1,
        horizontal=True,
        key="gold_qual_override_radio",
    )
    qual_tilt = override_options[selected_label]

    res = evaluate_gold_tactical_overlay(
        gc_df=gc_df,
        secular_score_series=secular_score_series,
        gsr_series=gsr_series,
        gld_df=gld_df,
        gvz_series=gvz_series,
        qualitative_override=qual_tilt,
        latch_days=latch_days,
    )

    if res["triggered"]:
        border_col, bg_col, accent_col = "#22C55E", "rgba(34, 197, 94, 0.12)", "#4ADE80"
    elif res["effective_score"] >= 40.0:
        border_col, bg_col, accent_col = "#D97706", "rgba(217, 119, 6, 0.14)", "#FBBF24"
    else:
        border_col, bg_col, accent_col = "#64748B", "rgba(100, 116, 139, 0.14)", "#94A3B8"

    stop_str = f"${res['stop_px']:,.2f} ({res['stop_rule']})" if res["stop_px"] else "N/A"
    latch_note = (
        f"Latched ({res['latch_days_left']}d left)"
        if res["latch_days_left"] > 0
        else ("Latch Reset (GSR High)" if res["latch_broken_recently"] else "Unlatched")
    )

    st.markdown(
        f"""
        <div style="border: 1.5px solid {border_col}; background: {bg_col}; border-radius: 12px; padding: 16px 20px; margin: 8px 0 16px 0;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:0.78rem; letter-spacing:0.08em; color:#CBD5E1; text-transform:uppercase;">
                        COMBINED EXECUTION STATE • {res['tier_label']}
                    </div>
                    <div style="font-size:1.55rem; font-weight:700; color:{accent_col}; margin-top:2px;">
                        {res['status_call']}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.78rem; color:#CBD5E1; text-transform:uppercase;">TACTICAL QUORUM</div>
                    <div style="font-size:1.55rem; font-weight:700; color:{accent_col};">
                        {res['tactical_votes']}/{res['tactical_available']}
                    </div>
                </div>
            </div>
            <div style="margin-top:10px; font-size:0.93rem; color:#F1F5F9;">
                <b>Recommended Sizing:</b> {res['target_alloc']} &nbsp;|&nbsp;
                <b>ATR Stop:</b> {stop_str} &nbsp;|&nbsp;
                <b>Scale Level (EMA50):</b> ${res['ema50']:,.2f}
            </div>
            <div style="margin-top:6px; font-size:0.83rem; color:#94A3B8;">
                Secular Raw: {res['secular_raw']:.0f}% → Latched: {res['secular_latched']:.0f}% ({latch_note})
                → Effective (w/ Tilt {res['qualitative_tilt']:+d}%): <b>{res['effective_score']:.0f}%</b>
                &nbsp;|&nbsp; As of {res['as_of']} (252d DD: {res['dd_252_pct']:.1f}%)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gold Close", f"${res['close']:,.2f}", f"vs EMA20: {res['close'] - res['ema20']:+.2f}")
    c2.metric("Trigger Buffer (+0.25 ATR)", f"${res['ema_buffer_px']:,.2f}", f"ATR14: ${res['atr14']:,.1f}", delta_color="off")
    c3.metric("Wilder RSI(14)", f"{res['rsi14']:.1f}", f"1-ATR Thrust: ${res['atr_thrust_px']:,.0f}", delta_color="off")
    c4.metric("Gold Vol (GVZ)", f"{res['gvz']:.2f}" if pd.notna(res["gvz"]) else "ATR Fallback", f"EMA20 Streak: {res['ema20_streak']}d", delta_color="off")

    st.dataframe(pd.DataFrame(res["pillars"]), use_container_width=True, hide_index=True)

    if res["missing_triggers"]:
        st.warning("**Waiting on:** " + " • ".join(res["missing_triggers"]))
    else:
        st.success("**All Tactical & Regime Gates Satisfied — Execution Authorized.**")

    return res

# ==============================================================================
# 1. DATA LOADERS (DECOUPLED & PARALLELIZED VIA SHARED_DATA)
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_sector_etfs(_cache_v=6):
    raw = yf.download(SECTORS, start="1999-01-01", auto_adjust=True, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    frames = {}
    for sec in SECTORS:
        if sec in close_df.columns:
            frames[sec] = extract_series(close_df, sec)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index().ffill()

@st.cache_data(ttl=86400, show_spinner=False)
def load_nikkei_1990(_cache_v=6):
    try:
        raw = yf.download("^N225", start="1989-12-28", end="1993-06-01", auto_adjust=False, progress=False)
        close_df = raw["Close"] if "Close" in raw else raw
        return extract_series(close_df, "^N225")
    except Exception:
        return pd.Series(dtype=float)

@st.cache_data(ttl=120, show_spinner=False)
def load_live_data(_cache_v=6):
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG", "IEI", "TLT",
        "SPY", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw
    fred = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "IEI": "IEI", "TLT": "TLT", "SPY": "SPY",
        "IVE": "IVE", "IVW": "IVW"
    }
    for k, v in col_map.items():
        df[v] = extract_series(close_df, k).reindex(df.index) if k in close_df.columns else np.nan

    for fld, col in [("Open", "GOLD_O"), ("High", "GOLD_H"), ("Low", "GOLD_L")]:
        if fld in raw and "GC=F" in raw[fld].columns:
            df[col] = extract_series(raw[fld], "GC=F").reindex(df.index)
        else:
            df[col] = df["GOLD"]

    if "Open" in raw and "^GSPC" in raw["Open"].columns:
        df["SPX_O"] = extract_series(raw["Open"], "^GSPC").reindex(df.index)
    else:
        df["SPX_O"] = df["SPX"]

    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC").reindex(df.index)
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC").reindex(df.index)
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    if "High" in raw and "^VIX" in raw["High"].columns:
        df["VIX_H"] = extract_series(raw["High"], "^VIX").reindex(df.index)
    else:
        df["VIX_H"] = df["VIX"]

    for tk, vcol in [("SPY", "SPY_VOL"), ("GLD", "GLD_VOL")]:
        if "Volume" in raw and tk in raw["Volume"].columns:
            df[vcol] = extract_series(raw["Volume"], tk).reindex(df.index)
        else:
            df[vcol] = np.nan

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"),
        ("DFII10", "DFII10"),
        ("DGS10", "DGS10"),
        ("DGS2", "DGS2"),
        ("T10Y2Y", "T10Y2Y"),
        ("DFF", "DFF"),
        ("WALCL", "WALCL"),
        ("WTREGEN", "TGA"),
        ("RRPONTSYD", "RRP"),
    ]:
        s = fred.get(sid, pd.Series(dtype=float))
        if col == "HY_OAS":
            df["HY_OAS_RAW"] = s.reindex(df.index) if len(s) else np.nan
        df[col] = align_ffill(s, df.index)

    hy_raw = df["HY_OAS_RAW"].copy()
    df = df.ffill().dropna(subset=["SPX", "VIX"])
    df["HY_OAS_RAW"] = hy_raw.reindex(df.index)

    df["T10Y2Y"]        = df["T10Y2Y"].fillna(df["DGS10"] - df["DGS2"])
    df["DGS10_CHG_BP"]  = df["DGS10"].diff() * 100.0
    df["T10Y2Y_CHG_BP"] = df["T10Y2Y"].diff() * 100.0

    df["Net_Liq_B"] = (df["WALCL"] / 1000.0) - (df["TGA"] / 1000.0) - df["RRP"].fillna(0.0)
    df["Liq_4w_B"]  = df["Net_Liq_B"].diff(20)

    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA10"]  = df["SPX"].rolling(10).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
    df["STD20"]  = df["SPX"].rolling(20).std()
    df["BB_Z"]   = (df["SPX"] - df["SMA20"]) / df["STD20"].replace(0, np.nan)
    df["SMA50"]  = df["SPX"].rolling(50).mean()
    df["SMA200"] = df["SPX"].rolling(200).mean()

    prev_c = df["SPX"].shift(1)
    tr = pd.concat([
        df["SPX_H"] - df["SPX_L"],
        (df["SPX_H"] - prev_c).abs(),
        (df["SPX_L"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    df["RV10"]  = df["SPX"].pct_change().rolling(10).std() * np.sqrt(252) * 100.0
    df["RV20"]  = df["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    df["VRP"]   = df["VIX"] - df["RV20"]
    df["RSI14"] = calc_rsi(df["SPX"], 14)
    df["RSI5"]  = calc_rsi(df["SPX"], 5)
    df["RSI2"]  = calc_rsi(df["SPX"], 2)
    df["MACD"], df["MACD_SIG"], df["MACD_H"] = calc_macd(df["SPX"])
    df["CTA_Z"] = calc_cta_zscore(df["SPX"])

    df["VIX_Ratio"]   = df["VIX"] / df["VIX3M"]
    df["VIX9D_Ratio"] = df["VIX9D"] / df["VIX"]
    df["VIX_CHG"]     = df["VIX"].diff()
    df["VIX_WICK"]    = (df["VIX"] / df["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    df["VIX_SMA5"]    = df["VIX"].rolling(5).mean()
    df["VIX_SMA20"]   = df["VIX"].rolling(20).mean()
    df["VIX_STD20"]   = df["VIX"].rolling(20).std()
    df["VIX_Z"]       = (df["VIX"] - df["VIX_SMA20"]) / df["VIX_STD20"].replace(0, np.nan)
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["TLT_CHG"]     = df["TLT"].pct_change() * 100.0
    df["HYG_CHG"]     = df["HYG"].pct_change() * 100.0
    df["GOLD_CHG"]    = df["GOLD"].pct_change() * 100.0
    df["DXY_CHG"]     = df["DXY"].pct_change() * 100.0
    df["TIPS_CHG_BP"] = df["DFII10"].diff() * 100.0

    df["IVE_IVW"]     = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"]  = df["IVE_IVW"].rolling(20).mean()
    df["SPY_VOL_20"]  = df["SPY_VOL"].rolling(20).mean()
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DGS2_SMA20"]  = df["DGS2"].rolling(20).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GSR_SMA5"]    = df["GSR"].rolling(5).mean()
    df["GSR_P85"]     = df["GSR"].rolling(252, min_periods=60).quantile(0.85)
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GDX_GLD_5"]   = df["GDX_GLD"].rolling(5).mean()
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()

    return df

@st.cache_data(ttl=120, show_spinner=False)
def load_intraday_tape():
    try:
        raw = yf.download(["^GSPC", "^VIX"], period="5d", interval="15m", auto_adjust=False, progress=False)
        if raw.empty or "Close" not in raw:
            return None
        spx_l = extract_series(raw["Low"], "^GSPC", is_intraday=True)
        spx_c = extract_series(raw["Close"], "^GSPC", is_intraday=True)
        vix_h = extract_series(raw["High"], "^VIX", is_intraday=True)
        vix_c = extract_series(raw["Close"], "^VIX", is_intraday=True)
        tdf = pd.DataFrame({"SPX_L": spx_l, "SPX_C": spx_c, "VIX_H": vix_h, "VIX_C": vix_c}).dropna()
        if len(tdf) < 12:
            return None
        latest_day = tdf.index[-1].date()
        day_df = tdf[tdf.index.date == latest_day]
        if len(day_df) < 6:
            day_df = tdf.tail(26)

        vix_day_hi = float(day_df["VIX_H"].max())
        vix_now    = float(day_df["VIX_C"].iloc[-1])
        vix_off_hi = (1.0 - vix_now / vix_day_hi) * 100.0 if vix_day_hi > 0 else 0.0

        split = max(3, len(day_df) - 4)
        early, late = day_df.iloc[:split], day_df.iloc[split:]
        spx_lower_low = float(late["SPX_L"].min()) <= float(early["SPX_L"].min()) * 1.002
        vix_lower_hi  = float(late["VIX_H"].max()) <= float(early["VIX_H"].max()) * 0.97
        return {
            "vix_now": vix_now,
            "vix_day_hi": vix_day_hi,
            "vix_off_hi_pct": vix_off_hi,
            "intraday_div": spx_lower_low and vix_lower_hi,
            "timestamp": day_df.index[-1].strftime("%Y-%m-%d %H:%M"),
        }
    except Exception:
        return None

@st.cache_data(ttl=86400, show_spinner=False)
def load_historical_signals(_cache_v=6):
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX3M", "DX-Y.NYB", "SPY"],
        start="1990-01-01", auto_adjust=False, progress=False
    )
    sector_df = load_sector_etfs(_cache_v=_cache_v)
    fred      = load_all_fred(_cache_v=_cache_v)

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]   = spx_c
    h["SPX_O"] = extract_series(raw_spx, "Open").reindex(h.index) if "Open" in raw_spx else spx_c
    h["SPX_H"] = extract_series(raw_spx, "High").reindex(h.index)
    h["SPX_L"] = extract_series(raw_spx, "Low").reindex(h.index)

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [("^VIX", "VIX"), ("^VIX3M", "VIX3M"), ("DX-Y.NYB", "DXY"), ("SPY", "SPY")]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

    if "Open" in raw_mod and "SPY" in raw_mod["Open"].columns:
        h["SPY_O"] = extract_series(raw_mod["Open"], "SPY").reindex(h.index)
    else:
        h["SPY_O"] = np.nan

    h["SPX_ret"] = h["SPX"].pct_change() * 100.0
    spy_on       = (h["SPY_O"] / h["SPY"].shift(1) - 1.0) * 100.0
    spy_id       = (h["SPY"] / h["SPY_O"].replace(0, np.nan) - 1.0) * 100.0
    spx_on       = (h["SPX_O"] / h["SPX"].shift(1) - 1.0) * 100.0
    spx_id       = (h["SPX"] / h["SPX_O"].replace(0, np.nan) - 1.0) * 100.0
    h["ON_ret"]  = spy_on.combine_first(spx_on)
    h["ID_ret"]  = spy_id.combine_first(spx_id)

    cal_days = pd.date_range(h.index.min(), h.index.max(), freq="D")
    opex_fris = cal_days[(cal_days.weekday == 4) & (cal_days.day >= 15) & (cal_days.day <= 21)]
    opex_weeks = set(zip(opex_fris.isocalendar().year, opex_fris.isocalendar().week))
    iso = h.index.isocalendar()
    h["Is_OpEx_Week"] = [(y, w) in opex_weeks for y, w in zip(iso.year, iso.week)]

    if "High" in raw_mod and "^VIX" in raw_mod["High"].columns:
        h["VIX_H"] = extract_series(raw_mod["High"], "^VIX").reindex(h.index)
    else:
        h["VIX_H"] = h["VIX"]

    if "Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns:
        h["SPY_VOL"] = extract_series(raw_mod["Volume"], "SPY").reindex(h.index)
    else:
        h["SPY_VOL"] = np.nan

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"),
        ("DGS2", "DGS2"),
        ("WALCL", "WALCL"),
        ("WTREGEN", "TGA"),
        ("RRPONTSYD", "RRP"),
    ]:
        h[col] = align_ffill(fred.get(sid, pd.Series(dtype=float)), h.index, limit=15)

    h["Net_Liq_B"] = (h["WALCL"] / 1000.0) - (h["TGA"] / 1000.0) - h["RRP"].fillna(0.0)
    h["Liq_4w_B"]  = h["Net_Liq_B"].diff(20)

    h["SMA5"]   = h["SPX"].rolling(5).mean()
    h["SMA10"]  = h["SPX"].rolling(10).mean()
    h["SMA20"]  = h["SPX"].rolling(20).mean()
    h["STD20"]  = h["SPX"].rolling(20).std()
    h["BB_Z"]   = (h["SPX"] - h["SMA20"]) / h["STD20"].replace(0, np.nan)
    h["SMA50"]  = h["SPX"].rolling(50).mean()
    h["SMA200"] = h["SPX"].rolling(200).mean()

    prev_c = h["SPX"].shift(1)
    tr = pd.concat([
        h["SPX_H"] - h["SPX_L"],
        (h["SPX_H"] - prev_c).abs(),
        (h["SPX_L"] - prev_c).abs()
    ], axis=1).max(axis=1)
    h["ATR14"] = tr.rolling(14).mean()
    h["RV20"]  = h["SPX"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    h["VRP"]   = h["VIX"] - h["RV20"]
    h["RSI14"] = calc_rsi(h["SPX"], 14)
    h["RSI5"]  = calc_rsi(h["SPX"], 5)
    h["RSI2"]  = calc_rsi(h["SPX"], 2)
    h["CTA_Z"] = calc_cta_zscore(h["SPX"])

    h["VIX_Ratio"]  = h["VIX"] / h["VIX3M"]
    h["VIX_CHG"]    = h["VIX"].diff()
    h["VIX_WICK"]   = (h["VIX"] / h["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    h["VIX_SMA5"]   = h["VIX"].rolling(5).mean()
    h["VIX_SMA20"]  = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]  = h["VIX"].rolling(20).std()
    h["VIX_Z"]      = (h["VIX"] - h["VIX_SMA20"]) / h["VIX_STD20"].replace(0, np.nan)
    h["VIX_BB_UP"]  = h["VIX_SMA20"] + 2 * h["VIX_STD20"]
    h["HY_SMA20"]   = h["HY_OAS"].rolling(20).mean()
    h["DXY_SMA20"]  = h["DXY"].rolling(20).mean()
    h["DGS2_SMA20"] = h["DGS2"].rolling(20).mean()
    h["SPY_VOL_20"] = h["SPY_VOL"].rolling(20).mean()

    h, _ = compute_hybrid_signals(h, sector_df, combo_window=5, cooldown=10, epi_lookback=60)

    # VIX Exhaustion T1 (Upgraded with B1_VixWick branch)
    arm_vix_t1 = (h["VIX_Ratio"] >= 1.05) & (h["VRP"] >= 10.0)
    b1_wick    = (h["VIX_Ratio"] >= 1.10) & (h["VRP"] >= 8.0) & (h["VIX_WICK"] <= -8.0)
    raw_vix_t1 = (
        (arm_vix_t1 & (h["VIX_WICK"] <= -5.0))
        | (arm_vix_t1.rolling(5).max().fillna(0).astype(bool) & (h["VIX_CHG"] < 0))
        | b1_wick
    )
    h["Sig_VIX_Bottom_T1"] = debounce(raw_vix_t1, 15)

    dd_252      = h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1.0
    has_macro   = h["HY_OAS"].notna() & h["DXY"].notna()
    was_bear_45 = ((dd_252 <= -0.15) | (h["VIX"] > 30.0)).rolling(45).max() > 0
    spx_retest  = (h["SPX"] <= h["SPX"].rolling(60).min().shift(1) * 1.02).rolling(15).max() > 0
    vix_div     = (h["VIX"] < h["VIX"].rolling(60).max() * 0.90) & (h["VIX"].rolling(60).max() >= 25.0)
    rsi_div     = h["RSI14"] > (h["RSI14"].rolling(60).min() + 4.0)

    is_credit_shock = h["HY_OAS"].rolling(45).max() >= 6.5
    credit_peaking  = (h["HY_OAS"] < h["HY_SMA20"]) & (h["HY_OAS"] <= h["HY_OAS"].rolling(45).max() * 0.92)
    rate_peaking    = (
        ((h["DXY"] < h["DXY_SMA20"]) & (h["DXY"] <= h["DXY"].rolling(35).max() * 0.985)) |
        ((h["DGS2"] < h["DGS2_SMA20"]) & (h["DGS2"] <= h["DGS2"].rolling(35).max() - 0.20))
    )
    master_peak = pd.Series(np.where(is_credit_shock.fillna(False), credit_peaking.fillna(False), rate_peaking.fillna(False)), index=h.index)
    price_turn  = (h["SPX"] > h["SMA10"]) & (h["SPX"] > h["SPX"].shift(1))
    h["Sig_Gen_Bottom"] = debounce(has_macro & was_bear_45 & spx_retest & vix_div & rsi_div & master_peak & price_turn, 30)

    # Optional Legacy Signals
    h["Sig_Top_Squeeze"] = debounce((h["RSI5"] >= 70.0) & (h["BB_Z"] >= 1.05) & (h["VIX_Z"] <= -0.70), 21)

    arm_vix_t2 = (h["VIX_Ratio"] >= 1.01) & (h["VRP"] >= 6.0)
    raw_vix_t2 = (arm_vix_t2 & (h["VIX_WICK"] <= -3.0)) | (
        arm_vix_t2.rolling(5).max().fillna(0).astype(bool) & (h["VIX_CHG"] < 0)
    )
    h["Sig_VIX_Bottom_T2"] = debounce(raw_vix_t2, 21)

    deep_stress = (dd_252 <= -0.10) | (h["VIX"] > 28.0)
    rsi2_ext    = ((h["RSI2"] < 5.0) & (h["RSI2"].shift(1) < 10.0)) | (h["RSI2"] < 2.5)
    atr_stretch = (h["SMA20"] - h["SPX"]) >= (2.0 * h["ATR14"])
    flow_vol_ok = (
        (h["CTA_Z"] <= -1.75) | (h["VIX"] > h["VIX_BB_UP"]) |
        (h["VIX"] >= 35.0) | (h["SPY_VOL"] >= 1.5 * h["SPY_VOL_20"]) | h["VIX"].isna()
    )
    h["Sig_Flow_Bounce"] = debounce(deep_stress & rsi2_ext & atr_stretch & flow_vol_ok, 10)

    h["Fwd_5DMA_Ret"]  = calc_5dma_exit_returns(h["SPX"], h["SMA5"], max_hold=15)
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1.0) * 100.0
    h["Fwd_60d_Ret"]   = (h["SPX"].shift(-60) / h["SPX"] - 1.0) * 100.0
    return h

# ==============================================================================
# 2. SIDEBAR: CONTROLS & SCENARIO SIMULATOR
# ==============================================================================
st.sidebar.title("Engine Controls")
if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Scenario Simulator")
st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Live prices refresh every 2m; shared FRED caches for 4h.")

# ==============================================================================
# 3. AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df_raw      = load_live_data(_cache_v=6).copy()
    sector_df   = load_sector_etfs(_cache_v=6)
    hist_df     = load_historical_signals(_cache_v=6)
    nikkei_1990 = load_nikkei_1990(_cache_v=6)
    fred_cache  = load_all_fred(_cache_v=6)
    tape        = load_intraday_tape()

    if len(df_raw) < 65:
        st.error("Unable to load sufficient market history from Yahoo Finance. Click Refresh Now to retry.")
        return

    sim_on      = st.session_state.get("sim_on", False)
    sim_spx_pct = st.session_state.get("sim_spx_pct", 0.0)
    sim_vix_val = st.session_state.get("sim_vix_val", float(df_raw["VIX"].iloc[-1]))

    if sim_on:
        idx_last = df_raw.index[-1]
        df_raw.loc[idx_last, "SPX"]       = df_raw.loc[idx_last, "SPX"] * (1.0 + sim_spx_pct / 100.0)
        df_raw.loc[idx_last, "SPX_H"]     = max(df_raw.loc[idx_last, "SPX_H"], df_raw.loc[idx_last, "SPX"])
        df_raw.loc[idx_last, "SPX_L"]     = min(df_raw.loc[idx_last, "SPX_L"], df_raw.loc[idx_last, "SPX"])
        df_raw.loc[idx_last, "VIX"]       = sim_vix_val
        df_raw.loc[idx_last, "VIX_H"]     = max(df_raw.loc[idx_last, "VIX_H"], sim_vix_val)
        df_raw.loc[idx_last, "VIX_CHG"]   = sim_vix_val - df_raw["VIX"].iloc[-2]
        df_raw.loc[idx_last, "VIX_WICK"]  = (sim_vix_val / df_raw.loc[idx_last, "VIX_H"] - 1.0) * 100.0
        df_raw.loc[idx_last, "VRP"]       = sim_vix_val - df_raw.loc[idx_last, "RV20"]
        v3m_base = float(df_raw.loc[idx_last, "VIX3M"]) if pd.notna(df_raw.loc[idx_last, "VIX3M"]) else sim_vix_val * 0.78
        df_raw.loc[idx_last, "VIX_Ratio"] = sim_vix_val / max(v3m_base, sim_vix_val * 0.78)
        df_raw.loc[idx_last, "RSI14"]     = np.clip(df_raw.loc[idx_last, "RSI14"] + sim_spx_pct * 2.2, 5.0, 95.0)
        df_raw.loc[idx_last, "RSI5"]      = np.clip(df_raw.loc[idx_last, "RSI5"] + sim_spx_pct * 4.5, 2.0, 98.0)

    df, current_epi = compute_hybrid_signals(df_raw, sector_df, combo_window=5, cooldown=10, epi_lookback=60)
    last = df.iloc[-1]
    prev = df.iloc[-2]

    hy_nowcast_str = f"20D {last['HY_SMA20']:.2f}%"
    last_fred_dt = df["HY_OAS_RAW"].last_valid_index()
    if last_fred_dt is not None and pd.notna(df.loc[last_fred_dt, "HYG"]) and pd.notna(df.loc[last_fred_dt, "IEI"]):
        base_oas = float(df.loc[last_fred_dt, "HY_OAS_RAW"])
        r_hyg = (float(last["HYG"]) / float(df.loc[last_fred_dt, "HYG"])) - 1.0
        r_iei = (float(last["IEI"]) / float(df.loc[last_fred_dt, "IEI"])) - 1.0
        d_oas_pct = ((-r_hyg / 3.12) + (r_iei / 4.26)) * 100.0
        est_oas = max(0.0, base_oas + d_oas_pct)
        d_bps = d_oas_pct * 100.0
        hy_nowcast_str = f"T+0 Est: {est_oas:.2f}% ({d_bps:+.0f} bps)"

    credit_stress = bool(pd.notna(last["HY_OAS"]) and pd.notna(last["HY_SMA20"]) and last["HY_OAS"] > last["HY_SMA20"])
    rate_stress   = bool(
        (pd.notna(last["DFII10"]) and pd.notna(last["TIPS_SMA20"]) and last["DFII10"] > last["TIPS_SMA20"]) or
        (pd.notna(last["DXY"]) and pd.notna(last["DXY_SMA20"]) and last["DXY"] > last["DXY_SMA20"])
    )
    macro_regime = (
        "Credit + Rate Stress" if (credit_stress and rate_stress) else
        "Credit Stress" if credit_stress else
        "Rate / Dollar Stress" if rate_stress else
        "Orderly Macro"
    )
    hy_45_max = df["HY_OAS"].tail(45).max()
    is_credit_shock_live = bool(pd.notna(hy_45_max) and hy_45_max >= 6.5)
    ive_pct = (last["IVE_IVW"] / last["IVE_IVW_20"] - 1.0) * 100.0 if pd.notna(last["IVE_IVW_20"]) else 0.0
    shock_profile = "Credit / Bank Shock" if (is_credit_shock_live or ive_pct < -1.5) else "Rate / Valuation Unwind"

    liq_4w_val  = float(last["Liq_4w_B"]) if pd.notna(last["Liq_4w_B"]) else np.nan
    anti_qe_l   = bool(pd.isna(liq_4w_val) or (liq_4w_val < 75.0))
    liq_drain_l = bool(pd.notna(liq_4w_val) and (liq_4w_val <= -75.0))
    liq_str     = f"{liq_4w_val:+,.0f}B" if pd.notna(liq_4w_val) else "N/A"
    liq_10d_pct = (df["Net_Liq_B"].pct_change(10).iloc[-1] * 100.0) if pd.notna(df["Net_Liq_B"].pct_change(10).iloc[-1]) else 0.0

    # Live triggers
    top_200_trig    = bool(last["Sig_Top_200D"])
    top_50vix_trig  = bool(last["Sig_Top_50VIX"])
    top_vixepi_trig = bool(last["Sig_Top_VixEpi"])
    top_liq_trig    = bool(last["Sig_Top_LiqDrain"])
    top_rsi50_trig  = bool(last["Sig_Top_RSI50"])
    top_quiet_trig  = bool(last["Sig_Top_Quiet"])
    top_crisis_trig = bool(last["Sig_Top_CrisisBounce"])
    top_mcc_trig    = bool(last["Sig_Top_McClellan"])
    bot_panic_trig  = bool(last["Sig_Bot_PanicTurn"])
    bot_3way_trig   = bool(last["Sig_Bot_3Way"])

    vrp_val      = float(last["VRP"]) if pd.notna(last["VRP"]) else np.nan
    vix_wick_val = float(last["VIX_WICK"]) if pd.notna(last["VIX_WICK"]) else 0.0
    vix_red_l    = bool(last["VIX"] < prev["VIX"])
    arm_t1_hist  = ((df["VIX_Ratio"].tail(5) >= 1.05) & (df["VRP"].tail(5) >= 10.0)).any()
    arm_t1_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.05) and (vrp_val >= 10.0))
    b1_wick_now  = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.10) and (vrp_val >= 8.0) and (vix_wick_val <= -8.0))
    vix_t1_trig  = bool((arm_t1_now and (vix_wick_val <= -5.0)) or ((arm_t1_hist or arm_t1_now) and vix_red_l) or b1_wick_now)

    # Legacy signal live criteria
    arm_t2_hist  = ((df["VIX_Ratio"].tail(5) >= 1.01) & (df["VRP"].tail(5) >= 6.0)).any()
    arm_t2_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.01) and (vrp_val >= 6.0))
    dd_peak_l    = (last["SPX"] / df["SPX"].tail(252).max() - 1.0) * 100.0
    flow_stress  = (dd_peak_l <= -10.0) or (last["VIX"] > 28.0)
    flow_rsi2    = ((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5)
    flow_atr     = (last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"])
    cta_z_val    = float(last["CTA_Z"]) if pd.notna(last["CTA_Z"]) else 0.0
    flow_ok_l    = bool((cta_z_val <= -1.75) or (last["VIX"] > last["VIX_BB_UP"]) or (last["VIX"] >= 35.0) or (last["SPY_VOL"] >= 1.5 * last["SPY_VOL_20"]))

    was_bear_l   = bool((((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1.0) <= -0.15) | (df["VIX"] > 30.0)).tail(45).any())
    spx_ret_l    = bool((df["SPX"].tail(15) <= df["SPX"].rolling(60).min().shift(1).tail(15) * 1.02).any())
    vix_div_l    = bool((last["VIX"] < df["VIX"].tail(60).max() * 0.90) and (df["VIX"].tail(60).max() >= 25.0))
    rsi_div_l    = bool(last["RSI14"] > (df["RSI14"].tail(60).min() + 4.0))
    cred_pk_l    = bool(pd.notna(last["HY_OAS"]) and (last["HY_OAS"] < last["HY_SMA20"]) and (last["HY_OAS"] <= df["HY_OAS"].tail(45).max() * 0.92))
    rate_pk_l    = bool(
        (pd.notna(last["DXY"]) and (last["DXY"] < last["DXY_SMA20"]) and (last["DXY"] <= df["DXY"].tail(35).max() * 0.985)) or
        (pd.notna(last["DGS2"]) and (last["DGS2"] < last["DGS2_SMA20"]) and (last["DGS2"] <= df["DGS2"].tail(35).max() - 0.20))
    )
    master_pk_l  = cred_pk_l if is_credit_shock_live else rate_pk_l
    price_trn_l  = bool((last["SPX"] > last["SMA10"]) and (last["SPX"] > prev["SPX"]))
    gen_bot_trig = bool(was_bear_l and spx_ret_l and vix_div_l and rsi_div_l and master_pk_l and price_trn_l)

    # --- AUTOMATED PEAK VIX (>48) ENGINE ---
    spot_vix    = float(last["VIX"]) if sim_on else (tape["vix_now"] if tape else float(last["VIX"]))
    vix3m_val   = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else np.nan
    term_spread = spot_vix - vix3m_val if pd.notna(vix3m_val) else np.nan
    vix3m_rat   = spot_vix / vix3m_val if pd.notna(vix3m_val) and vix3m_val > 0 else np.nan
    vix9d_rat   = float(last["VIX9D_Ratio"]) if pd.notna(last["VIX9D_Ratio"]) else np.nan
    vvix_val    = float(last["VVIX"]) if pd.notna(last["VVIX"]) else np.nan
    rv10_val    = float(last["RV10"]) if pd.notna(last["RV10"]) else np.nan
    rv20_val    = float(last["RV20"]) if pd.notna(last["RV20"]) else np.nan
    move_val    = float(last["MOVE"]) if pd.notna(last["MOVE"]) else np.nan
    tlt_chg     = float(last["TLT_CHG"]) if pd.notna(last["TLT_CHG"]) else 0.0
    hyg_chg     = float(last["HYG_CHG"]) if pd.notna(last["HYG_CHG"]) else 0.0

    above_48      = spot_vix >= 48.0
    dash_for_cash = (tlt_chg <= -1.0) and (hyg_chg <= -1.0)
    rates_freeze  = pd.notna(move_val) and (move_val >= 155.0)
    vix_veto_msg  = (
        f"Dash-for-Cash Liquidity Freeze (TLT {tlt_chg:+.1f}% & HYG {hyg_chg:+.1f}%)" if dash_for_cash else
        f"Treasury Volatility Freeze (MOVE {move_val:.1f} ≥ 155)" if rates_freeze else None
    )

    air_pocket_hit = bool(pd.notna(term_spread) and ((term_spread >= 15.0) or (vix3m_rat >= 1.25)))
    vix9d_hit      = bool(pd.notna(vix9d_rat) and ((vix9d_rat >= 1.20) or (pd.notna(prev["VIX9D_Ratio"]) and prev["VIX9D_Ratio"] >= 1.20 and vix9d_rat < prev["VIX9D_Ratio"])))
    vvix_hit       = bool(pd.notna(vvix_val) and ((vvix_val >= 140.0) or (pd.notna(prev["VVIX"]) and prev["VVIX"] >= 140.0 and vvix_val < prev["VVIX"])))
    rv_sat_hit     = bool(pd.notna(rv10_val) and (rv10_val >= spot_vix * 0.70))
    tape_div_hit   = bool(tape and tape["intraday_div"])
    tape_fade_hit  = bool(tape and tape["vix_off_hi_pct"] >= 5.0)

    archetype = (
        "Sub-48 Regime" if not above_48 else
        "Illiquidity Air Pocket" if air_pocket_hit else
        "Systemic Capitulation"
    )

    if not above_48:
        vix_conf, vix_verdict, vix_band = 0, "NO", "INACTIVE (Sub-48 Regime)"
        vix_action = f"Spot VIX ({spot_vix:.1f}) is below the 48.0 crisis threshold."
    else:
        raw_vix_conf = (
            (25 if air_pocket_hit else 0) + (20 if vix9d_hit else 0) +
            (15 if vvix_hit else 0) + (10 if rv_sat_hit else 0) +
            (15 if tape_div_hit else 0) + (15 if tape_fade_hit else 0)
        )
        if not air_pocket_hit and pd.notna(vix3m_rat) and vix3m_rat >= 1.15 and vvix_hit:
            raw_vix_conf = min(100, raw_vix_conf + 15)
        vix_conf = min(raw_vix_conf, 45) if vix_veto_msg else min(100, raw_vix_conf)

        if vix_veto_msg:
            vix_verdict, vix_band = "NO", "VETOED"
            vix_action = "Do not fade volatility while cross-asset liquidity is freezing."
        elif vix_conf >= 85:
            vix_verdict, vix_band = "YES", "HIGH CONFIDENCE PEAK"
            vix_action = f"{archetype} exhaustion confirmed across volatility surface and intraday tape."
        elif vix_conf >= 70:
            vix_verdict, vix_band = "YES", "MODERATE CONFIDENCE PEAK"
            vix_action = f"{archetype} likely peaking. Favor staged entries with stops above the intraday VIX high."
        elif vix_conf >= 50:
            vix_verdict, vix_band = "NO", "ARMED / WATCHING"
            vix_action = "Surface stress is extreme, but intraday exhaustion has not yet confirmed."
        else:
            vix_verdict, vix_band = "NO", "EARLY / UNCONFIRMED"
            vix_action = "VIX > 48 without exhaustion signals. Continuation risk remains elevated."

    peak_vix_yes = (vix_verdict == "YES")

    # --- BUILD PROMINENT ACTIVE SIGNAL ALERTS ---
    stop_long  = f"{last['SPX'] - 2 * last['ATR14']:,.1f}"
    stop_short = f"{last['SPX'] + 2 * last['ATR14']:,.1f}"
    active_alerts = []

    if top_200_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#ff3b3b",
            "title": "🔴 200-DMA REJECTION / BULL-TRAP (+Anti-QE)",
            "horizon": "21d Short | 100% Hist Win",
            "detail": f"Rejected or failed poke at 200-DMA ({last['SMA200']:,.1f}) with Net Liq 4w Δ {liq_str}. 2x ATR Stop: {stop_short}"
        })
    if top_rsi50_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#f43f5e",
            "title": "🎯 RSI(14) 50-WALL SNIPER",
            "horizon": "21d Short | 88.9% Win | 9.96 PF",
            "detail": f"RSI(14) stalled at {last['RSI14']:.1f} (48–55) + RSI(2) {last['RSI2']:.1f} + VIX contango ({vix3m_rat:.2f}). 2x ATR Stop: {stop_short}"
        })
    if top_50vix_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#ff9f1c",
            "title": "🟠 50-DMA + VIX FLOOR TOP",
            "horizon": "21d Short | 2.29 PF",
            "detail": f"Declining 50-DMA ({last['SMA50']:,.1f}) rejection + VIX floor ({spot_vix:.1f}). 2x ATR Stop: {stop_short}"
        })
    if top_vixepi_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#c77dff",
            "title": f"🟣 VIX + DYN. EPICENTER ({current_epi})",
            "horizon": "21d Short | 2.35 PF",
            "detail": f"VIX floor + 10d SPX bounce while epicenter {current_epi} lags ({last['Dyn_Epi_RS10d']*100:+.1f}%). 2x ATR Stop: {stop_short}"
        })
    if top_quiet_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#fb7185",
            "title": "🩷 QUIET COMPLACENCY TOP",
            "horizon": "21d Short | 2.27 PF",
            "detail": f"RSI(2) {last['RSI2']:.1f} + compressed range ({last['Range_ATR']:.2f}x ATR) + VIX Z {last['VIX_Z']:+.2f}σ. 2x ATR Stop: {stop_short}"
        })
    if top_crisis_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#e879f9",
            "title": "⚡ CRISIS VOL-CRUSH BOUNCE TOP",
            "horizon": "21d Short | 2.22 PF",
            "detail": f"First red close after violent vol-crush bounce (VRP ≤ -3, RSI(2) ≥ 75). 2x ATR Stop: {stop_short}"
        })
    if top_mcc_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#fb923c",
            "title": "📊 McCLELLAN BREADTH TOP",
            "horizon": "21d Short | 2.13 PF",
            "detail": f"Synthetic sector McClellan Z rolled over from ≥+1.4σ on red close. 2x ATR Stop: {stop_short}"
        })
    if top_liq_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#ffe66d",
            "title": "🟡 FED LIQUIDITY DRAIN (10d)",
            "horizon": "10d Short | RSI14 > 45 Gated",
            "detail": f"Net Fed Liq 10d Δ {liq_10d_pct:+.1f}% (< -1.5%) + RSI(14) {last['RSI14']:.1f} on down day. 2x ATR Stop: {stop_short}"
        })
    if gen_bot_trig:
        active_alerts.append({
            "side": "LONG", "color": "#22c55e",
            "title": "🟩 GENERATIONAL BOTTOM",
            "horizon": "60d+ Cycle Turn",
            "detail": f"Shock-matched macro filter peaked with VIX & RSI(14) divergence. 2x ATR Stop: {stop_long}"
        })
    if bot_3way_trig:
        active_alerts.append({
            "side": "LONG", "color": "#00f5a0",
            "title": "🟢 3-WAY MAJOR BOTTOM",
            "horizon": "21d Reversal | 2.48 PF",
            "detail": f"VIX exhaustion + ≥8% below 50-DMA + RSI(14) < 30 hook confirmed. 2x ATR Stop: {stop_long}"
        })
    if bot_panic_trig:
        active_alerts.append({
            "side": "LONG", "color": "#facc15",
            "title": "⭐ PANIC FLUSH TURN",
            "horizon": "21d Reversal | 77.8% Win | 2.01 PF",
            "detail": f"First green SPX + red VIX after ≥2x ATR panic stretch with inverted VIX curve. 2x ATR Stop: {stop_long}"
        })
    if vix_t1_trig:
        active_alerts.append({
            "side": "LONG", "color": "#00d2ff",
            "title": "💎 VIX EXHAUSTION TIER 1 (RARE)",
            "horizon": "21d Fast Snapback | 100% Hist Win",
            "detail": f"VIX/3M ≥ 1.05 (or ≥1.10 w/ -8% wick), VRP {vrp_val:+.1f}, Exhaustion confirmed. 2x ATR Stop: {stop_long}"
        })

    # ==========================================================================
    # HEADER, PROMINENT ALERT BANNER & CORE METRIC STRIP
    # ==========================================================================
    st.title("Macro Cycle & Capitulation Engine")
    ts_str = tape["timestamp"] if tape else df.index[-1].strftime("%Y-%m-%d")
    sim_badge = " | ⚠️ **SIMULATOR ACTIVE**" if sim_on else ""
    st.caption(
        f"Updated: **{ts_str}** | Macro: **{macro_regime}** | Shock: **{shock_profile}** | "
        f"60d Epicenter: **{current_epi}**{sim_badge}"
    )

    render_signal_alert(active_alerts)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
    r1c2.metric("Spot VIX", f"{spot_vix:.1f}", f"VIX/3M {vix3m_rat:.2f} | VRP {vrp_val:+.1f}" if pd.notna(vix3m_rat) and pd.notna(vrp_val) else "", delta_color="off")
    r1c3.metric("Net Fed Liq (4w)", liq_str, "🔴 Drain (≤-$75B)" if liq_drain_l else ("🟢 QE Flood (≥+$75B)" if not anti_qe_l else "Neutral"), delta_color="off")
    r1c4.metric("vs 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.1f}%", f"200D: {last['SMA200']:,.0f}", delta_color="off")

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", hy_nowcast_str, delta_color="off")
    r2c2.metric("RSI(2) / RSI(14)", f"{last['RSI2']:.1f} / {last['RSI14']:.1f}", f"Range {last['Range_ATR']:.2f}x ATR | VIX Z {last['VIX_Z']:+.2f}σ", delta_color="off")
    r2c3.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}", delta_color="off")

    dgs10_val = f"{last['DGS10']:.2f}%" if pd.notna(last["DGS10"]) else "N/A"
    dgs10_dlt = f"{last['DGS10_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["DGS10_CHG_BP"]) else ""
    st.metric("10Y Treasury Yield", dgs10_val, dgs10_dlt, delta_color="off")

    s2s10_val = f"{last['T10Y2Y']:+.2f}%" if pd.notna(last["T10Y2Y"]) else "N/A"
    s2s10_lbl = "Inverted" if pd.notna(last["T10Y2Y"]) and last["T10Y2Y"] < 0 else "Positive / Steepening"
    s2s10_dlt = f"{s2s10_lbl} | {last['T10Y2Y_CHG_BP']:+.0f} bps (1d)" if pd.notna(last["T10Y2Y_CHG_BP"]) else s2s10_lbl
    st.metric("2s10s Yield Curve Spread (10Y − 2Y)", s2s10_val, s2s10_dlt, delta_color="off")

    t1, t2, t3, t4, t5 = st.tabs([
        "Market Overview",
        "Historical Analogs",
        "Peak VIX (>48) & Regime Physics",
        "Gold Secular Bottom",
        "Weekday Anomalies"
    ])

    # Format: (col_key, label, color, symbol, size, is_default)
    sig_styles = [
        ("Sig_Top_200D",         "🔴 200-DMA Reject / Trap",        "#ff3b3b", "triangle-down", 12, True),
        ("Sig_Top_RSI50",        "🎯 RSI(14) 50-Wall Sniper",       "#f43f5e", "triangle-down", 12, True),
        ("Sig_Top_50VIX",        "🟠 50-DMA + VIX Floor",           "#ff9f1c", "triangle-down", 11, True),
        ("Sig_Top_VixEpi",       "🟣 VIX + Dyn. Epicenter",         "#c77dff", "triangle-down", 12, True),
        ("Sig_Top_Quiet",        "🩷 Quiet Complacency Top",        "#fb7185", "triangle-down", 11, True),
        ("Sig_Top_CrisisBounce", "⚡ Crisis Vol-Crush Top",         "#e879f9", "triangle-down", 11, True),
        ("Sig_Top_LiqDrain",     "🟡 Fed Liquidity Drain (10d)",    "#ffe66d", "triangle-down", 11, True),
        ("Sig_VIX_Bottom_T1",    "💎 VIX Exhaustion T1 (Rare)",     "#00d2ff", "triangle-up",   12, True),
        ("Sig_Bot_PanicTurn",    "⭐ Panic Flush Turn",             "#facc15", "triangle-up",   12, True),
        ("Sig_Bot_3Way",         "🟢 3-Way Major Bottom",           "#00f5a0", "triangle-up",   13, True),
        ("Sig_Gen_Bottom",       "🟩 Generational Bottom",          "#22c55e", "diamond",       13, True),
        # Toggleable Optional / Legacy Signals (OFF by default on graph)
        ("Sig_Top_McClellan",    "📊 [Optional] McClellan Top",     "#fb923c", "triangle-down", 10, False),
        ("Sig_Top_Squeeze",      "⚪ [Legacy] Bear-Rally Squeeze",  "#a855f7", "triangle-down", 10, False),
        ("Sig_VIX_Bottom_T2",    "⚪ [Legacy] VIX Exhaustion T2",   "#34d399", "triangle-up",   9,  False),
        ("Sig_Flow_Bounce",      "⚪ [Legacy] Flow & Vol Bounce",   "#eab308", "circle",        9,  False),
    ]
    sig_label_map = {x[0]: x[1] for x in sig_styles}
    default_core_sigs = [x[0] for x in sig_styles if x[5]]

    # ==========================================================================
    # TAB 1: MARKET OVERVIEW
    # ==========================================================================
    with t1:
        master_filter_name = "HY OAS" if is_credit_shock_live else "DXY/2Y"
        master_filter_state = "Peaking" if master_pk_l else "Pressuring"

        if not active_alerts:
            epi_rs_str = f"{last['Dyn_Epi_RS10d']*100:+.1f}%" if pd.notna(last["Dyn_Epi_RS10d"]) else "N/A"
            st.info(
                f"⚪ **STANDBY — NO ACTIVE SIGNAL** | "
                f"60d Epicenter: **{current_epi}** (10d RS: `{epi_rs_str}`) | "
                f"Master Bottom Filter ({master_filter_name}): **{master_filter_state}**"
            )

        c_sl1, c_sl2 = st.columns([1.2, 2.8])
        with c_sl1:
            live_days = st.slider("Chart Window (Trading Days)", 90, 350, 200, 10)
        with c_sl2:
            live_sigs = st.multiselect(
                "Displayed Signals (Toggle Core, Optional & [Legacy] Overlays)",
                [s[0] for s in sig_styles],
                default=default_core_sigs,
                format_func=lambda k: sig_label_map[k]
            )

        sub_live = hist_df.tail(live_days)
        fig_live = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05,
            subplot_titles=("S&P 500 & Hybrid Cycle Signals", "RSI(14) & Thresholds (Hybrid Internals)")
        )
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SPX"], name="SPX", line=dict(color="white", width=2)), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1.2, dash="dot")), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.3, dash="dash")), row=1, col=1)

        for sk, sname, scol, ssym, ssz, _ in sig_styles:
            if sk in live_sigs:
                hits = sub_live[sub_live[sk]]
                if len(hits) > 0:
                    fig_live.add_trace(go.Scatter(
                        x=hits.index, y=hits["SPX"], mode="markers", name=sname,
                        marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=0.8))
                    ), row=1, col=1)

        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["RSI14"], name="RSI(14)", line=dict(color="#c77dff", width=1.5)), row=2, col=1)
        fig_live.add_hline(y=30, line_color="#00f5a0", line_dash="dot", line_width=1, row=2, col=1)
        fig_live.add_hline(y=50, line_color="#f43f5e", line_dash="dot", line_width=1, row=2, col=1)
        fig_live.update_layout(
            height=540, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0)
        )
        st.plotly_chart(fig_live, use_container_width=True, theme=None)

        with st.expander("📖 Dashboard Key & Glossary (Plain-English Guide)", expanded=False):
            st.markdown("""
            **Core Topping Signals (All >2.0 PF Historically)**
            * **🔴 200-DMA Reject / Trap (+Anti-QE):** Fires when SPX rejects below its 200-DMA OR pokes into/above the 200-DMA and reverses into the bottom 30% of its daily range on a green VIX day without a QE flood (`< +$75B`).
            * **🎯 RSI(14) 50-Wall Sniper (9.96 PF):** Elite bear-rally top. Fires inside the bear gate when `RSI(14)` stalls at the classic `48–55` bear-market ceiling while `RSI(2) ≥ 80` and VIX snaps back into contango (`VIX/3M ≤ 0.92`).
            * **🟠 50-DMA + VIX Floor (2.29 PF):** Fires inside the bear gate (below 200-DMA or declining 50-DMA) when SPX rejects a declining 50-DMA while VIX hits a floor (`≤ 21` or 20-day low below its 50-DMA).
            * **🟣 VIX + Dyn. Epicenter (2.35 PF):** Auto-detects the worst-performing SPDR sector over the last 60 days (`60d Epicenter`) and fires when SPX bounces `+2%` over 10 days while the epicenter lags (`< -1.5%`) into a VIX floor.
            * **🩷 Quiet Complacency Top (2.27 PF):** Fires inside the bear gate when `RSI(2) ≥ 80` occurs on a compressed, quiet range bar (`≤ 0.70× ATR`) with VIX depressed (`VIX Z ≤ -0.50σ`).
            * **⚡ Crisis Vol-Crush Top (2.22 PF):** Catches violent bear-market bounces where VIX gets crushed below 20-day realized vol (`VRP ≤ -3.0`) with `RSI(2) ≥ 75`, firing on the **first red SPX close**.
            * **🟡 Fed Liquidity Drain (10d):** Fires below the 200-DMA when Net Fed Liquidity drops `> 1.5%` over 10 days on a down day—gated by `RSI(14) > 45`.

            **Core Bottoming Signals (All >2.0 PF Historically)**
            * **💎 VIX Exhaustion T1 (Rare):** Fires on `VIX/3M ≥ 1.05` + `VRP ≥ 10` rollover, OR an extreme-inversion climax wick (`VIX/3M ≥ 1.10` + `VRP ≥ 8` + `-8%` intraday VIX fade).
            * **⭐ Panic Flush Turn (2.01 PF):** Armed by a real panic day (`≥ 2.0× ATR` below 20-DMA + `VIX/3M ≥ 1.02` + `VRP ≥ 6`), then fires on the **first green SPX + red VIX close**.
            * **🟢 3-Way Major Bottom (2.48 PF):** Major washout reversal combining VIX exhaustion (`-4%` off spike), `≥ 8%` stretch below the 50-DMA, and an `RSI(14) < 30` hook.
            * **🟩 Generational Bottom:** 60d+ cycle turn requiring bear-market retest, VIX & RSI(14) divergence, and a peaking macro filter (`HY OAS` or `DXY/2Y`).

            **Optional & [Legacy] Signals** *(Off by default on chart — toggleable in dropdowns)*
            * **📊 [Optional] McClellan Top (2.13 PF):** Orthogonal sector-breadth oscillator (`EMA19 − EMA39` of net advancing SPDR sectors). Fires inside the bear gate when breadth rolls over from `≥ +1.4σ` on a red SPX day.
            * **⚪ [Legacy] Bear-Rally Squeeze:** Short-term overbought fade (`RSI(5) ≥ 70` + `20d BB Z ≥ +1.05σ` + `VIX Z ≤ -0.70σ`).
            * **⚪ [Legacy] VIX Exhaustion T2:** Higher-frequency tactical bounce (`VIX/3M ≥ 1.01` + `VRP ≥ 6` + `-3%` VIX wick or first red VIX close).
            * **⚪ [Legacy] Flow & Vol Bounce (5D):** Pure 3–5 day mean-reversion scalp targeting the 5-DMA (`-10%` DD or `VIX > 28`, extreme `RSI(2)`, `≥ 2× ATR` stretch below 20-DMA, and CTA/vol stress).
            """)

        with st.expander("Engine Criteria Breakdown (Live Readiness & Arming Status)", expanded=False):
            # Row 1: Core Tops
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown("**🔴 200D Reject / Trap & 🟡 Liq**")
                st.markdown("\n".join([
                    chk(bool(last["SPX"] < last["SMA200"]), "Gate: SPX < 200-DMA"),
                    chk(bool(last["_slope_200_ok"]), "200D Slope < 0 (or ≥ Oct 6, 2026)"),
                    chk(bool(last["_near_200"]) or (last["SPX_H"] >= last["SMA200"] * 0.99), "Near/Poking 200-DMA"),
                    chk(anti_qe_l, f"Anti-QE Veto (< +$75B): {liq_str}"),
                    chk(liq_10d_pct < -1.5 and last["RSI14"] > 45.0, f"Liq 10d {liq_10d_pct:+.1f}% & RSI14 {last['RSI14']:.1f}"),
                ]))
            with k2:
                st.markdown("**🎯 RSI 50-Wall & 🩷 Quiet Top**")
                st.markdown("\n".join([
                    chk(bool(last["_gate_bear"]), "Bear Gate (<200D or Declining 50D)"),
                    chk(48.0 <= last["RSI14"] <= 55.0, f"RSI(14) 48–55 Wall ({last['RSI14']:.1f})"),
                    chk(last["RSI2"] >= 80.0, f"RSI(2) ≥ 80 ({last['RSI2']:.1f})"),
                    chk(pd.notna(vix3m_rat) and vix3m_rat <= 0.92, f"VIX Contango ≤ 0.92 ({vix3m_rat:.2f})"),
                    chk(last["Range_ATR"] <= 0.70 and last["VIX_Z"] <= -0.50, f"Quiet: {last['Range_ATR']:.2f}x ATR | VIX Z {last['VIX_Z']:+.2f}σ"),
                ]))
            with k3:
                st.markdown("**🟠 50D+VIX & 🟣 VIX+Epicenter**")
                st.markdown("\n".join([
                    chk(bool(last["_raw_vix_floor"]), f"VIX Floor Armed (5d) | VIX {spot_vix:.1f}"),
                    chk(bool(last["_raw_50_rej"]), "Declining 50-DMA Reject Armed (5d)"),
                    chk(bool(last["_raw_epi_exh"]), f"Epicenter ({current_epi}) Exhaustion Armed (5d)"),
                ]))
            with k4:
                st.markdown("**⚡ Crisis Bounce & 📊 McClellan**")
                st.markdown("\n".join([
                    chk(bool(last["_cb_armed"]), f"Crisis Bounce Armed (VRP {vrp_val:+.1f} ≤ -3 & RSI2 ≥ 75)"),
                    chk(bool(last["SPX"] < prev["SPX"]), "Red SPX Close Trigger"),
                    chk(bool(last["_nymo_ob"]), f"McClellan Z ≥ +1.4σ ({last['Syn_NYMO_Z']:+.2f}σ)" if pd.notna(last["Syn_NYMO_Z"]) else "McClellan Z N/A"),
                    chk(pd.notna(last["Syn_NYMO"]) and last["Syn_NYMO"] < prev["Syn_NYMO"], "McClellan Rolling Over"),
                ]))

            st.markdown("---")
            # Row 2: Core Bottoms
            b1, b2, b3 = st.columns(3)
            with b1:
                st.markdown("**💎 VIX T1 (+B1 Wick) & ⭐ PanicTurn**")
                st.markdown("\n".join([
                    chk(arm_t1_now or arm_t1_hist, f"T1 Armed (Ratio ≥1.05 & VRP ≥10): {vrp_val:+.1f}"),
                    chk(b1_wick_now, f"B1 Wick (Ratio ≥1.10, VRP ≥8, Wick {vix_wick_val:.1f}%)"),
                    chk(bool(last["_panic_armed"]), "PanicTurn Armed (≥2x ATR + Ratio ≥1.02 + VRP ≥6)"),
                    chk(bool(last["SPX"] > prev["SPX"]) and vix_red_l, "Turn Trigger: Green SPX + Red VIX"),
                ]))
            with b2:
                st.markdown("**🟢 3-Way Major Bottom**")
                st.markdown("\n".join([
                    chk(bool(last["_raw_3way_vix"]), "VIX Exhaustion (-4% off spike) Armed"),
                    chk(bool(last["_raw_3way_str"]), "Stretch (< 92% of 50-DMA) + Up Day"),
                    chk(bool(last["_raw_3way_rsi"]), f"RSI(14) < 30 Hook ({last['RSI14']:.1f})"),
                ]))
            with b3:
                st.markdown("**🟩 Generational Bottom**")
                st.markdown("\n".join([
                    chk(was_bear_l and spx_ret_l, "Bear Regime + 60d Low Retest"),
                    chk(vix_div_l and rsi_div_l, "VIX Lower High + RSI(14) Divergence"),
                    chk(master_pk_l, f"Master Filter ({master_filter_name}) Peaking"),
                    chk(price_trn_l, "Price Turn (SPX > 10-DMA + Green Day)"),
                ]))

            st.markdown("---")
            # Row 3: Legacy Signals
            l1, l2, l3 = st.columns(3)
            with l1:
                st.markdown("**⚪ [Legacy] Bear-Rally Squeeze**")
                st.markdown("\n".join([
                    chk(last["RSI5"] >= 70.0, f"RSI(5) ≥ 70 ({last['RSI5']:.1f})"),
                    chk(last["BB_Z"] >= 1.05, f"20d BB Z-Score ≥ +1.05σ ({last['BB_Z']:+.2f}σ)"),
                    chk(last["VIX_Z"] <= -0.70, f"VIX 20d Z-Score ≤ -0.70σ ({last['VIX_Z']:+.2f}σ)"),
                ]))
            with l2:
                st.markdown("**⚪ [Legacy] VIX Exhaustion T2**")
                st.markdown("\n".join([
                    chk(arm_t2_now or arm_t2_hist, f"T2 Armed (Ratio ≥1.01 & VRP ≥6): {vrp_val:+.1f}"),
                    chk(vix_wick_val <= -3.0, f"Intraday VIX Wick ≤ -3% ({vix_wick_val:.1f}%)"),
                    chk(vix_red_l, "First Red VIX Close Confirmation"),
                ]))
            with l3:
                st.markdown("**⚪ [Legacy] Flow & Vol Bounce (5D)**")
                st.markdown("\n".join([
                    chk(flow_stress and flow_rsi2, f"Stress ({dd_peak_l:+.1f}%) + RSI(2) ({last['RSI2']:.1f})"),
                    chk(flow_atr, "≥ 2x ATR Stretch Below 20-DMA"),
                    chk(flow_ok_l, f"CTA ({cta_z_val:+.2f}σ) / Vol / VIX BB Stress"),
                ]))

    # ==========================================================================
    # TAB 2: HISTORICAL ANALOGS & BEAR MARKET PATH COMPARISON
    # ==========================================================================
    with t2:
        analog_peaks = {
            "2000–2002 Dot-Com":      ("2000-09-01", "#3b82f6"),
            "2007–2009 GFC":          ("2007-10-09", "#f59e0b"),
            "2022 Rate Shock":        ("2022-01-03", "#a855f7"),
            "1973–1974 Stagflation":  ("1973-01-11", "#ec4899"),
            "1929–1932 Crash":        ("1929-09-03", "#ef4444"),
        }

        b1, b2 = st.columns([2.2, 1.0])
        with b1:
            bt_crises = st.multiselect("US Bear Markets (Signal Audit)", list(analog_peaks.keys()),
                                       default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"])
        with b2:
            bt_days = st.slider("Trading Days From Peak", 150, 650, 420, 20)

        score_meta = [
            ("Sig_Top_200D",         "🔴 200-DMA Reject / Trap",     "21d Short",     True),
            ("Sig_Top_RSI50",        "🎯 RSI(14) 50-Wall Sniper",    "21d Short",     True),
            ("Sig_Top_50VIX",        "🟠 50-DMA + VIX Floor",        "21d Short",     True),
            ("Sig_Top_VixEpi",       "🟣 VIX + Dyn. Epicenter",      "21d Short",     True),
            ("Sig_Top_Quiet",        "🩷 Quiet Complacency Top",     "21d Short",     True),
            ("Sig_Top_CrisisBounce", "⚡ Crisis Vol-Crush Top",      "21d Short",     True),
            ("Sig_Top_McClellan",    "📊 [Optional] McClellan Top",  "21d Short",     True),
            ("Sig_Top_LiqDrain",     "🟡 Fed Liquidity Drain (10d)", "10d Short",     True),
            ("Sig_VIX_Bottom_T1",    "💎 VIX Exhaustion T1 (Rare)",  "21d Snapback",  False),
            ("Sig_Bot_PanicTurn",    "⭐ Panic Flush Turn",          "21d Reversal",  False),
            ("Sig_Bot_3Way",         "🟢 3-Way Major Bottom",        "21d Reversal",  False),
            ("Sig_Gen_Bottom",       "🟩 Generational Bottom",       "60d+ Turn",     False),
        ]
        rows = []
        for k, lbl, horizon_lbl, is_top in score_meta:
            r5d, m10, r20, r60 = [], [], [], []
            for cn in bt_crises:
                sub = hist_df.loc[pd.Timestamp(analog_peaks[cn][0]):].head(bt_days)
                hits = sub[sub[k]]
                r5d.extend(hits["Fwd_5DMA_Ret"].dropna().tolist())
                m10.extend(hits["MFE_10d_Short" if is_top else "MFE_10d_Long"].dropna().tolist())
                r20.extend(hits["Fwd_20d_Ret"].dropna().tolist())
                r60.extend(hits["Fwd_60d_Ret"].dropna().tolist())
            if m10:
                a5  = np.array(r5d) if r5d else np.array([])
                a10 = np.array(m10)
                a20 = np.array(r20) if r20 else np.array([])
                a60 = np.array(r60) if r60 else np.array([])

                w5  = (a5 > 0).sum() if (not is_top and len(a5)) else 0
                w10 = (a10 <= -3.0).sum() if is_top else (a10 >= 3.0).sum()
                w20 = (a20 <= -3.0).sum() if is_top else (a20 >= 3.0).sum()
                w60 = (a60 <= -5.0).sum() if is_top else (a60 >= 5.0).sum()

                rows.append({
                    "Signal": lbl,
                    "Target Horizon": horizon_lbl,
                    "Count": len(a10),
                    "5-DMA Exit Win": f"{w5/len(a5)*100:.0f}% ({a5.mean():+.1f}%)" if (not is_top and len(a5)) else "—",
                    "10d Best (≥3%)": f"{w10/len(a10)*100:.0f}% ({a10.mean():+.1f}%)",
                    "20d Close (≥3%)": f"{w20/len(a20)*100:.0f}% ({a20.mean():+.1f}%)" if len(a20) else "N/A",
                    "60d Close (≥5%)": f"{w60/len(a60)*100:.0f}% ({a60.mean():+.1f}%)" if len(a60) else "N/A",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        bt_view = st.radio("Chart Mode", ["Historical Signal Audit", "Bear Market Path Comparison"], horizontal=True)

        if bt_view == "Historical Signal Audit":
            ac1, ac2 = st.columns([1.2, 2.8])
            with ac1:
                audit_c = st.selectbox("Cycle", bt_crises if bt_crises else ["2000–2002 Dot-Com"])
            with ac2:
                audit_sigs = st.multiselect(
                    "Signals to Plot (Toggle Core, Optional & [Legacy] Overlays)",
                    [s[0] for s in sig_styles],
                    default=default_core_sigs,
                    format_func=lambda k: sig_label_map[k]
                )

            sub_a = hist_df.loc[pd.Timestamp(analog_peaks[audit_c][0]):].head(bt_days)
            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SPX"], name=audit_c, line=dict(color="white", width=1.8)))
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1, dash="dot")))
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.1, dash="dash")))

            for sk, sname, scol, ssym, ssz, _ in sig_styles:
                if sk in audit_sigs:
                    hits = sub_a[sub_a[sk]]
                    if len(hits) > 0:
                        is_top = "Top" in sk
                        mfe_col = "MFE_10d_Short" if is_top else "MFE_10d_Long"
                        htxt = [
                            (
                                f"<b>{sname}</b><br>{dt.strftime('%Y-%m-%d')} | SPX {r['SPX']:,.0f}<br>"
                                f"10d Best: {r[mfe_col]:+.1f}% | 20d: {r['Fwd_20d_Ret']:+.1f}% | 60d: {r['Fwd_60d_Ret']:+.1f}%"
                            ) if pd.notna(r["Fwd_60d_Ret"]) else f"<b>{sname}</b><br>{dt.strftime('%Y-%m-%d')} | SPX {r['SPX']:,.0f}"
                            for dt, r in hits.iterrows()
                        ]
                        fig_a.add_trace(go.Scatter(
                            x=hits.index, y=hits["SPX"], mode="markers", name=sname,
                            marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=0.8)),
                            hovertext=htxt, hoverinfo="text"
                        ))
            fig_a.update_layout(height=470, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_a, use_container_width=True, theme=None)
        else:
            path_options = list(analog_peaks.keys()) + ["1989–1992 Japan (Nikkei)"]
            pc1, pc2 = st.columns([1.0, 2.5])
            with pc1:
                anchor_dt = st.date_input("Current Cycle Peak Date", value=PEAK_BYPASS_DATE.date())
            with pc2:
                path_sel = st.multiselect(
                    "Bear Market Paths to Compare",
                    path_options,
                    default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock", "1973–1974 Stagflation", "1989–1992 Japan (Nikkei)"]
                )

            curr_sl = hist_df.loc[pd.Timestamp(anchor_dt):].head(bt_days).copy()
            if len(curr_sl) > 0:
                curr_sl["Rebased"] = (curr_sl["SPX"] / curr_sl["SPX"].iloc[0]) * 100.0
                curr_sl["Day"] = np.arange(len(curr_sl))

            fig_ov = go.Figure()
            m_rows = []
            for cn in path_sel:
                if cn == "1989–1992 Japan (Nikkei)":
                    if len(nikkei_1990) > 5:
                        n_sl = nikkei_1990.loc[pd.Timestamp("1989-12-29"):].head(bt_days)
                        hsl = pd.DataFrame({"PX": n_sl})
                        col = "#06b6d4"
                    else:
                        continue
                else:
                    p_dt, col = analog_peaks[cn]
                    hsl = pd.DataFrame({"PX": hist_df["SPX"].loc[pd.Timestamp(p_dt):].head(bt_days)})

                if len(hsl) > 5:
                    hsl["Rebased"] = (hsl["PX"] / hsl["PX"].iloc[0]) * 100.0
                    hsl["Day"] = np.arange(len(hsl))
                    fig_ov.add_trace(go.Scatter(x=hsl["Day"], y=hsl["Rebased"], mode="lines", name=cn, line=dict(color=col, width=2)))
                    ov = min(len(curr_sl), len(hsl))
                    if ov >= 5:
                        corr = np.corrcoef(curr_sl["Rebased"].values[:ov], hsl["Rebased"].values[:ov])[0, 1]
                        fwd_i = min(ov - 1 + 20, len(hsl) - 1)
                        nxt20 = (hsl["Rebased"].values[fwd_i] / hsl["Rebased"].values[ov - 1] - 1.0) * 100.0
                        m_rows.append({
                            "Cycle": cn, "Day": ov - 1,
                            "Current DD": f"{curr_sl['Rebased'].values[-1]-100:+.1f}%",
                            "Analog DD": f"{hsl['Rebased'].values[ov-1]-100:+.1f}%",
                            "Correlation": f"{corr:.2f}",
                            "Analog Next 20d": f"{nxt20:+.1f}%"
                        })
            if len(curr_sl) > 0:
                fig_ov.add_trace(go.Scatter(x=curr_sl["Day"], y=curr_sl["Rebased"], mode="lines", name="Current S&P 500", line=dict(color="#10b981", width=3.5)))
            fig_ov.add_hline(y=100, line_dash="dot", line_color="gray")
            fig_ov.update_layout(height=420, template="plotly_dark", xaxis_title="Trading Days Since Peak", yaxis_title="Rebased Index (Peak = 100)",
                                 margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_ov, use_container_width=True, theme=None)
            if m_rows:
                st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 3: PEAK VIX (>48) & REGIME PHYSICS
    # ==========================================================================
    with t3:
        avail_feeds = sum([pd.notna(term_spread), pd.notna(vix9d_rat), pd.notna(vvix_val), pd.notna(rv10_val), tape is not None])
        tape_meta = tape["timestamp"] if tape else "EOD Fallback"
        render_binary_hero(
            "Same-Day Peak VIX (>48) Call",
            vix_verdict, vix_conf, vix_band, vix_action,
            f"Archetype: {archetype} | Live Feeds Active: {avail_feeds}/5 | Intraday Tape: {tape_meta}",
            veto_msg=vix_veto_msg, high_cut=85
        )

        tape_hi_str = f"VIX {tape['vix_off_hi_pct']:.1f}% off intraday high ({tape['vix_day_hi']:.1f})" if tape else "Unavailable"
        div_txt = "Divergence Active" if tape_div_hit else "No Div"
        vix_table = pd.DataFrame([
            {"Factor": "Crisis Gate: Spot VIX ≥ 48", "Status": "✅" if above_48 else "⬜", "Live Reading": f"{spot_vix:.2f}"},
            {"Factor": "Term Structure Dislocation (VIX − VIX3M ≥ 15 or Ratio ≥ 1.25)", "Status": "✅" if air_pocket_hit else "⬜", "Live Reading": f"{term_spread:+.1f} pts | Ratio {vix3m_rat:.2f}" if pd.notna(term_spread) else "N/A"},
            {"Factor": "Near-Term Panic (VIX9D / VIX ≥ 1.20)", "Status": "✅" if vix9d_hit else "⬜", "Live Reading": f"{vix9d_rat:.3f}" if pd.notna(vix9d_rat) else "N/A"},
            {"Factor": "Vol-of-Vol Climax (VVIX ≥ 140) & Realized Vol Saturation", "Status": "✅" if (vvix_hit and rv_sat_hit) else "⬜", "Live Reading": f"VVIX {vvix_val:.1f} | RV10 {rv10_val:.1f}"},
            {"Factor": "Intraday Exhaustion (15m SPX/VIX Divergence & ≥5% Fade)", "Status": "✅" if (tape_div_hit or tape_fade_hit) else "⬜", "Live Reading": f"{div_txt} | {tape_hi_str}"},
            {"Factor": "Plumbing Veto (TLT & HYG Both < -1% or MOVE ≥ 155)", "Status": "⛔" if vix_veto_msg else "✅", "Live Reading": f"TLT {tlt_chg:+.1f}% | HYG {hyg_chg:+.1f}% | MOVE {move_val:.1f}"},
        ])
        st.dataframe(vix_table, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("VIX Regime Physics & Non-Linear Mechanics (1990–Present)")

        if spot_vix < 12:
            vix_zone = "Deep Floor (<12) — Sticky calm, NOT a coiled spring"
        elif spot_vix < 18:
            vix_zone = "Normal Baseline (12–18)"
        elif spot_vix < 22:
            vix_zone = "⚠️ Stress Launchpad (18–22) — Highest historical 90th-pct 63d tail-spike risk"
        elif spot_vix < 32:
            vix_zone = "Moderate Disruption (22–32)"
        else:
            vix_zone = "🔥 Violent Crisis Regime (>32)"

        vrp_str = f"{vrp_val:+.2f} pts (RV20 {rv20_val:.1f})" if pd.notna(vrp_val) and pd.notna(rv20_val) else "N/A"
        st.info(f"**Current VIX Regime:** {vix_zone} | **VRP (VIX − RV20):** `{vrp_str}` | **Daily Wick:** `{vix_wick_val:.1f}%`")

        vp1, vp2 = st.columns(2)
        with vp1:
            st.markdown("""
            **1. The 0% VRP Rule (Implied vs. Realized Vol)**
            * Across 116 local VIX peaks (`>= 20`) since 1990, **0.0%** occurred with a negative Volatility Risk Premium (`VIX - RV20`).
            * Local peaks require implied fear to outrun 20-day realized vol by a wide margin (median peak VRP is **+10.76 pts** vs. `+4.39` baseline).

            **2. Speed vs. Magnitude**
            * For the exact same `-5% to -8%` SPX drawdown, a fast 5-day drop pushes median VIX to **32.0** and inverts `VIX/VIX3M` (`1.054`).
            * A slow 20-day grind leaves VIX at **26.1** and keeps the curve in contango (`0.978`).
            """)
        with vp2:
            st.markdown("""
            **3. The "Coiled Spring" Myth**
            * Sub-12 VIX carries the lowest 63-day probability of hitting VIX 25 (`10.3%`) and the shallowest median SPX drawdown (`-1.58%`).
            * Major volatility explosions launch out of the **18–22 Stress Zone** (`+18.7 pts` 90th-pct 63d jump).

            **4. The 0DTE Paradox (2022–Present vs. Pre-2020)**
            * Post-2022 median VIX shifted higher (`17.3` vs. `15.5`), yet term-structure inversions became **a third rarer** (`5.45%` vs. `8.07%`).
            """)

        fig_vp = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
            subplot_titles=("Spot VIX vs. 20-Day Realized Vol (RV20) — Watch VRP >= +10 Stretch", "VIX / VIX3M Term Structure Ratio (1.05 = Exhaustion Sweet Spot)")
        )
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["VIX"], name="VIX", line=dict(color="#a855f7", width=1.6)), row=1, col=1)
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["RV20"], name="RV20 (Realized)", line=dict(color="#9ca3af", width=1.2, dash="dot")), row=1, col=1)
        fig_vp.add_trace(go.Scatter(x=df.index, y=df["VIX_Ratio"], name="VIX / VIX3M", line=dict(color="#38bdf8", width=1.4)), row=2, col=1)
        fig_vp.add_hline(y=1.00, line_dash="dot", line_color="white", row=2, col=1)
        fig_vp.add_hline(y=1.05, line_dash="dash", line_color="#ef4444", row=2, col=1)
        fig_vp.add_hline(y=1.15, line_dash="dash", line_color="#f59e0b", row=2, col=1)
        fig_vp.update_layout(height=460, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20), hovermode="x unified")
        st.plotly_chart(fig_vp, use_container_width=True, theme=None)

    # ==========================================================================
    # TAB 4: GOLD SECULAR BOTTOM (LAYER 1) + TACTICAL OVERLAY (LAYER 2)
    # ==========================================================================
    with t4:
        tips_roll_s = ((df["DFII10"] < df["TIPS_SMA20"]) | (df["DFII10"] < df["TIPS_SMA50"])) & (
            (df["DFII10"].rolling(60).max() - df["DFII10"]) >= 0.15
        )
        dgs2_drop_s = (df["DGS2"].rolling(20).max() - df["DGS2"]) * 100.0
        gp_rates_s  = (tips_roll_s | (dgs2_drop_s >= 35.0)).fillna(False)

        walcl_4w_s  = df["WALCL"].diff(20) / 1000.0
        cut_sprd_s  = (df["DFF"] - df["DGS2"]) * 100.0
        dff_drop_s  = (df["DFF"].rolling(30).max() - df["DFF"]) * 100.0
        gp_policy_s = ((walcl_4w_s >= 40.0) | (cut_sprd_s >= 50.0) | (dff_drop_s >= 25.0)).fillna(False)

        g10_s = df["GOLD"].pct_change(10) * 100.0
        s10_s = df["SPX"].pct_change(10) * 100.0
        d10_s = df["DXY"].pct_change(10) * 100.0
        gp_xasset_s = (
            (df["SPX"] < df["SMA50"]) &
            ((df["GOLD"] > df["GOLD"].rolling(20).min() * 1.02) | (g10_s > s10_s + 2.0))
        ).fillna(False)

        gold_hl_s = df["GOLD"].rolling(5).min() > df["GOLD"].shift(5).rolling(10).min()
        dxy_nh_s  = df["DXY"].rolling(5).max() >= df["DXY"].rolling(15).max() * 0.998
        gp_decoup_s = (((d10_s > 0.3) & (g10_s >= 0.0)) | (gold_hl_s & dxy_nh_s)).fillna(False)

        gsr_p85_s = df["GSR_P85"].fillna(85.0)
        gsr_roll_s = (df["GSR"].rolling(20).max() >= gsr_p85_s) & (df["GSR"] < df["GSR_SMA5"])
        gdx_firm_s = (df["GDX_GLD"] > df["GDX_GLD_5"]) | (
            df["GDX_GLD"].rolling(5).min() > df["GDX_GLD"].shift(5).rolling(10).min()
        )
        gp_intern_s = (gsr_roll_s & gdx_firm_s).fillna(False)

        vix_40_cool_s = (
            (df["VIX"].rolling(10).max() >= 40.0) &
            (df["VIX"] < df["VIX_SMA5"]) &
            (df["GOLD"] > df["GOLD"].rolling(10).min())
        ).fillna(False)
        gp_vix_s = vix_40_cool_s.copy()
        if peak_vix_yes:
            gp_vix_s.iloc[-1] = True

        flush_veto_s = ((df["GOLD_CHG"] <= -3.0) & ((df["TIPS_CHG_BP"] >= 10.0) | (df["DXY_CHG"] >= 1.0))).fillna(False)

        raw_gold_s = (
            gp_intern_s.astype(int) * 25 +
            gp_rates_s.astype(int) * 20 +
            gp_policy_s.astype(int) * 20 +
            gp_decoup_s.astype(int) * 15 +
            gp_vix_s.astype(int) * 10 +
            gp_xasset_s.astype(int) * 10
        )
        secular_score_series = pd.Series(
            np.where(flush_veto_s, np.minimum(np.maximum(0, raw_gold_s - 20), 55), np.minimum(100, raw_gold_s)),
            index=df.index,
            name="Secular_Score"
        )

        gold_conf       = int(secular_score_series.iloc[-1])
        gold_flush_veto = bool(flush_veto_s.iloc[-1])
        gp_internals    = bool(gp_intern_s.iloc[-1])
        gp_rates        = bool(gp_rates_s.iloc[-1])
        gp_policy       = bool(gp_policy_s.iloc[-1])
        gp_decouple     = bool(gp_decoup_s.iloc[-1])
        gp_vix_bridge   = bool(gp_vix_s.iloc[-1])
        gp_xasset       = bool(gp_xasset_s.iloc[-1])
        gdx_firm        = bool(gdx_firm_s.iloc[-1])
        gsr_p85_val     = float(gsr_p85_s.iloc[-1])
        dgs2_drop       = float(dgs2_drop_s.iloc[-1]) if pd.notna(dgs2_drop_s.iloc[-1]) else 0.0
        walcl_4w_b      = float(walcl_4w_s.iloc[-1]) if pd.notna(walcl_4w_s.iloc[-1]) else 0.0
        cut_spread      = float(cut_sprd_s.iloc[-1]) if pd.notna(cut_sprd_s.iloc[-1]) else 0.0
        gold_10d        = float(g10_s.iloc[-1]) if pd.notna(g10_s.iloc[-1]) else 0.0
        spx_10d         = float(s10_s.iloc[-1]) if pd.notna(s10_s.iloc[-1]) else 0.0
        dxy_10d         = float(d10_s.iloc[-1]) if pd.notna(d10_s.iloc[-1]) else 0.0

        if gold_flush_veto:
            g_verd, g_band = "NO", "VETOED (Active Liquidation / Rate Shock)"
            g_act = "Wait for forced-selling flush and real-yield spike to settle before deploying."
        elif gold_conf >= 70:
            g_verd, g_band = "YES", "HIGH CONFIDENCE SECULAR BOTTOM"
            g_act = "55-yr High-Confidence zone (10.8 PF / 73% Win at 63d). Macro and metals internals aligned."
        elif gold_conf >= 60:
            g_verd, g_band = "YES", "MODERATE CONFIDENCE BOTTOM"
            g_act = "55-yr Core YES zone (4.7 PF / 72% Win at 63d). Favor staged accumulation."
        elif gold_conf >= 50:
            g_verd, g_band = "NO", "ARMED / WATCHING"
            g_act = "Divergences building (max score possible in hawkish-Fed regimes without a bond pivot)."
        else:
            g_verd, g_band = "NO", "EARLY / NOT READY"
            g_act = "Macro headwinds or forced-selling risk still dominant."

        gold_above_200 = last["GOLD"] > last["GOLD_SMA200"]
        trend_str = f"Above 200-DMA (${last['GOLD_SMA200']:,.0f})" if gold_above_200 else f"Below 200-DMA (${last['GOLD_SMA200']:,.0f})"
        render_binary_hero(
            "Gold Secular Bottom Call (Layer 1)",
            g_verd, gold_conf, g_band, g_act,
            f"Trend Context: {trend_str} | Fed Balance Sheet 4w Δ: {walcl_4w_b:+.0f}B | 2Y vs Fed Funds: {-cut_spread:+.0f} bps",
            veto_msg=f"Gold {last['GOLD_CHG']:+.1f}% flush on rate/USD shock" if gold_flush_veto else None,
            high_cut=70
        )

        gdx_txt = "Firm" if gdx_firm else "Weak"
        pvix_txt = "YES" if peak_vix_yes else "NO"
        gold_tbl = pd.DataFrame([
            {"Pillar": "Adaptive GSR (≥1Y 85th Pct) Rollover & Miners (+25%)", "Status": "✅" if gp_internals else "⬜", "Live Reading": f"GSR {last['GSR']:.1f} (1Y 85th: {gsr_p85_val:.1f}, 5D: {last['GSR_SMA5']:.1f}) | GDX/GLD {gdx_txt}"},
            {"Pillar": "Real Yield or 2Y Treasury Plunge (+20%)", "Status": "✅" if gp_rates else "⬜", "Live Reading": f"10Y TIPS {last['DFII10']:.2f}% (20D {last['TIPS_SMA20']:.2f}%) | 2Y Drop: {dgs2_drop:.0f} bps"},
            {"Pillar": "Fed Balance Sheet / Rate-Cut Pricing (+20%)", "Status": "✅" if gp_policy else "⬜", "Live Reading": f"WALCL 4w: {walcl_4w_b:+.0f}B | DFF − 2Y: {cut_spread:+.0f} bps"},
            {"Pillar": "Rolling 10d Dollar Decoupling (+15%)", "Status": "✅" if gp_decouple else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% while DXY {dxy_10d:+.1f}%"},
            {"Pillar": "Peak VIX (>48) Margin-Call Bridge (+10%)", "Status": "✅" if gp_vix_bridge else "⬜", "Live Reading": f"Peak VIX Call: {pvix_txt} | 10d Max VIX {df['VIX'].tail(10).max():.1f}"},
            {"Pillar": "Cross-Asset Divergence vs S&P 500 (+10%)", "Status": "✅" if gp_xasset else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% vs SPX {spx_10d:+.1f}%"},
        ])
        st.dataframe(gold_tbl, use_container_width=True, hide_index=True)

        gc_df = df[["GOLD_O", "GOLD_H", "GOLD_L", "GOLD"]].rename(
            columns={"GOLD_O": "Open", "GOLD_H": "High", "GOLD_L": "Low", "GOLD": "Close"}
        ).dropna()
        gld_df = df[["GLD", "GLD_VOL"]].rename(columns={"GLD": "Close", "GLD_VOL": "Volume"}).dropna()
        gvz_s  = fred_cache.get("GVZCLS", pd.Series(dtype=float))
        render_gold_tactical_overlay(gc_df, secular_score_series, gsr_series=df["GSR"], gld_df=gld_df, gvz_series=gvz_s)

        with st.expander("📖 Plain-English Guide to the 6 Gold Pillars", expanded=False):
            st.markdown("""
            * **Adaptive GSR Rollover & Miners (+25%):** Highest-edge pillar across 55 years (`82%` 6-month win rate). When the Gold/Silver Ratio spikes into its 1-year top 15% and rolls below its 5-DMA while miners firm up, risk appetite is returning to metals.
            * **Real Yield or 2Y Treasury Plunge (+20%):** Checks if inflation-adjusted 10Y yields (`TIPS`) or 2Y Treasury yields have rolled over—removing gold's biggest headwind.
            * **Fed Balance Sheet / Rate-Cut Pricing (+20%):** Checks if the Fed is expanding its balance sheet (`WALCL` rising) or if the bond market is pricing in aggressive rate cuts.
            * **Rolling 10d Dollar Decoupling (+15%):** If the dollar is still climbing and gold refuses to drop, institutional buyers are absorbing the selling.
            * **Peak VIX (>48) Margin-Call Bridge (+10%):** Crash-liquidation booster once forced stock margin-call selling ends.
            * **Cross-Asset Divergence vs. S&P 500 (+10%):** Checks if stocks are weak (`< 50-DMA`) while gold stops falling and outperforms.
            """)

        st.markdown("---")
        st.markdown("### Why Gold?")
        st.info(
            "Gold tends to outperform in secular bear markets and underperform in secular bull markets. "
            "This is highly relevant information to keep in mind as we steer towards a secular bear. "
            "Why is this? Gold price makes a lot more sense when you think about it in terms of flows. "
            "Gold only tends to go up when a major asset is having a very bad time. In the 1930s, it absorbed "
            "capital fleeing collapsing bank deposits and deflationary equity wipeouts. In the 1970s, it siphoned "
            "trillions in purchasing power out of both long-duration bonds and P/E-compressing equities as "
            "stagflation and the end of Bretton Woods broke the traditional 60/40 portfolio. From 2000 to 2011, "
            "it first fed off the unwinding of the late-90s mega-cap tech bubble and a multi-year dollar bear market, "
            "and then off toxic mortgage credit, bank solvency fears, and repressed 0% cash after 2008. And in this "
            "2020–2026 run, even with U.S. equities holding up, gold has been siphoning massive flows out of long-end "
            "sovereign bonds, sanction-exposed foreign FX reserves, and imploding Chinese property. Because gold’s "
            "float is a fraction of global stocks, real estate, and sovereign debt, even a 1%–2% leak out of "
            "whichever giant asset class is breaking is enough to drive a secular bull run."
        )

    # ==========================================================================
    # TAB 5: WEEKDAY ANOMALIES (EXPLICIT OUTLIER TOGGLE)
    # ==========================================================================
    with t5:
        st.subheader("S&P 500 Weekday Anomalies & Structural Decomposition")

        with st.expander("📖 Explainer: Key Findings from S&P 500 Weekday Metrics", expanded=False):
            st.markdown("""
            * **Weekday Drift:** Across 10-year and 30-year windows, compounded S&P 500 returns are unevenly distributed across Monday–Friday.
            * **Outlier Resilience:** Use the **Exclude Top/Bottom 3 Outliers** toggle to separate structural weekday drift from a handful of crash or short-squeeze sessions.
            * **Overnight vs. Intraday Split (via SPY):** Uses real `SPY` traded opens to avoid synthetic `^GSPC` open distortion in the 1990s–2000s.
            * **Regime & OpEx Filters:** Splits by **VIX <= 22 vs. VIX > 22** and **Monthly OpEx Week (3rd Friday)** vs. Regular Weeks.
            """)

        wc1, wc2, wc3, wc4 = st.columns(4)
        w_lookback = wc1.selectbox("Lookback Window", ["10 Years (2017–Present)", "30 Years (1997–Present)", "1 Year (Trailing 252d)"])
        w_vix_flt  = wc2.selectbox("VIX Regime Split", ["All Regimes", "Calm/Normal (VIX <= 22)", "Elevated/Crisis (VIX > 22)"])
        w_opex_flt = wc3.selectbox("OpEx Filter", ["All Weeks", "Monthly OpEx Week Only", "Regular Weeks Only"])
        w_drop_out = wc4.toggle("Exclude Top/Bottom 3 Outliers", value=False)

        wdf = hist_df.dropna(subset=["SPX_ret", "ON_ret", "ID_ret", "VIX"]).copy()
        if w_lookback.startswith("10"):
            wdf = wdf.loc["2017-01-01":]
        elif w_lookback.startswith("30"):
            wdf = wdf.loc["1997-01-01":]
        else:
            wdf = wdf.tail(252)

        if w_vix_flt == "Calm/Normal (VIX <= 22)":
            wdf = wdf[wdf["VIX"] <= 22.0]
        elif w_vix_flt == "Elevated/Crisis (VIX > 22)":
            wdf = wdf[wdf["VIX"] > 22.0]

        if w_opex_flt == "Monthly OpEx Week Only":
            wdf = wdf[wdf["Is_OpEx_Week"]]
        elif w_opex_flt == "Regular Weeks Only":
            wdf = wdf[~wdf["Is_OpEx_Week"]]

        if w_drop_out and len(wdf) > 10:
            drop_idx = wdf["SPX_ret"].nsmallest(3).index.union(wdf["SPX_ret"].nlargest(3).index)
            wdf = wdf.drop(drop_idx)

        day_map = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
        wdf["Weekday"] = wdf.index.weekday.map(day_map)

        w_rows = []
        for d in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
            sub = wdf[wdf["Weekday"] == d]
            if len(sub) == 0:
                continue
            w_rows.append({
                "Weekday": d,
                "Days": len(sub),
                "Compounded %": ((1.0 + sub["SPX_ret"] / 100.0).prod() - 1.0) * 100.0,
                "Mean %": sub["SPX_ret"].mean(),
                "Median %": sub["SPX_ret"].median(),
                "Win %": (sub["SPX_ret"] > 0).mean() * 100.0,
                "Overnight %": ((1.0 + sub["ON_ret"] / 100.0).prod() - 1.0) * 100.0,
                "Intraday %": ((1.0 + sub["ID_ret"] / 100.0).prod() - 1.0) * 100.0,
            })
        w_stats = pd.DataFrame(w_rows)

        if len(w_stats) > 0:
            best_row  = w_stats.loc[w_stats["Compounded %"].idxmax()]
            worst_row = w_stats.loc[w_stats["Compounded %"].idxmin()]
            out_badge = "Top/Bottom 3 Excluded" if w_drop_out else "All Days Included"
            st.info(
                f"🏆 **Best Day:** {best_row['Weekday']} (`{best_row['Compounded %']:+.1f}%` comp, `{best_row['Win %']:.1f}%` win)  |  "
                f"📉 **Worst Day:** {worst_row['Weekday']} (`{worst_row['Compounded %']:+.1f}%` comp, `{worst_row['Win %']:.1f}%` win)  |  "
                f"📊 **Outliers:** `{out_badge}`"
            )

            disp_w = w_stats.copy()
            disp_w["Compounded %"] = disp_w["Compounded %"].map(lambda x: f"{x:+.1f}%")
            disp_w["Mean %"]       = disp_w["Mean %"].map(lambda x: f"{x:+.2f}%")
            disp_w["Median %"]     = disp_w["Median %"].map(lambda x: f"{x:+.2f}%")
            disp_w["Win %"]        = disp_w["Win %"].map(lambda x: f"{x:.1f}%")
            disp_w["Overnight %"]  = disp_w["Overnight %"].map(lambda x: f"{x:+.1f}%")
            disp_w["Intraday %"]   = disp_w["Intraday %"].map(lambda x: f"{x:+.1f}%")
            st.dataframe(disp_w, use_container_width=True, hide_index=True)

            fig_w = make_subplots(
                rows=2, cols=1, vertical_spacing=0.14,
                subplot_titles=("Compounded Total Return by Weekday (%)", "Overnight vs. Intraday Compounded Return (SPY, %)")
            )
            bar_cols = ["#22c55e" if x >= 0 else "#ef4444" for x in w_stats["Compounded %"]]
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Compounded %"], marker_color=bar_cols, name="Total Close-to-Close"), row=1, col=1)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Overnight %"], marker_color="#38bdf8", name="Overnight (Close→Open)"), row=2, col=1)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Intraday %"], marker_color="#f59e0b", name="Intraday (Open→Close)"), row=2, col=1)
            fig_w.update_layout(
                height=620, barmode="group", template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
            )
            st.plotly_chart(fig_w, use_container_width=True, theme=None)
        else:
            st.warning("No trading days match the selected filter combination.")

render_dashboard()
