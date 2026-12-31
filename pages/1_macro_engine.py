import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import norm

# ==============================================================================
# 1. DATA ENGINE (YAHOO FINANCE + FRED STRICT T-2 LAG, CACHED 1 HOUR)
# ==============================================================================
def _extract_ohlc_col(df, col_name, tkr):
    """Safely extracts Close/High/Low for a ticker across yfinance MultiIndex versions."""
    if isinstance(df.columns, pd.MultiIndex):
        if col_name in df.columns.get_level_values(0):
            sub = df[col_name]
            if isinstance(sub, pd.DataFrame) and tkr in sub.columns:
                return sub[tkr]
    elif col_name in df.columns:
        return df[col_name]
    return pd.Series(dtype=float)

@st.cache_data(ttl=3600, show_spinner=False)
def load_full_market_data():
    tkrs = [
        "QQQ", "SPY", "RSP", "IWM", "IJR", "GLD", "GLDM", "ZROZ", "TLT",
        "ANGL", "BIZD", "XME", "DBC", "PDBC", "COPX", "HG=F", "GDX",
        "BNO", "USO", "SMH", "SOXX", "HYG", "IEF", "XLK", "XLI", "XLE",
        "IGV", "SLV", "BTC-USD", "SGOV",
        "^VIX", "^VIX3M", "^IRX", "^N225", "^KS11", "^TWII", "^AEX",
    ]
    raw = yf.download(tkrs, start="2006-06-01", auto_adjust=True, progress=False)
    c_all = raw["Close"].copy() if "Close" in raw else pd.DataFrame()
    h_all = raw["High"].copy() if "High" in raw else pd.DataFrame()
    l_all = raw["Low"].copy() if "Low" in raw else pd.DataFrame()

    # Retry individual tickers that timed out (common with TLT/IGV)
    for t in tkrs:
        if t not in c_all.columns or c_all[t].dropna().empty:
            try:
                r1 = yf.download(t, start="2006-06-01", auto_adjust=True, progress=False)
                if not r1.empty:
                    c_all[t] = _extract_ohlc_col(r1, "Close", t)
                    h_all[t] = _extract_ohlc_col(r1, "High", t)
                    l_all[t] = _extract_ohlc_col(r1, "Low", t)
            except Exception:
                pass

    for tbl in (c_all, h_all, l_all):
        tbl.index = pd.to_datetime(tbl.index).tz_localize(None).normalize()

    days = c_all["HYG"].dropna().index
    align = lambda s: s.reindex(days).ffill()

    def stitch_px(chain):
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        return (1.0 + r.fillna(0.0)).cumprod() * 100.0

    px = {
        "QQQ":   align(c_all["QQQ"]),
        "SPY":   align(c_all["SPY"]),
        "RSP":   align(c_all["RSP"]),
        "IWM":   align(c_all["IWM"]),
        "IJR":   align(c_all["IJR"]),
        "GLD":   align(c_all["GLD"]),
        "ZROZ":  stitch_px(["ZROZ", "TLT"]),
        "TLT":   align(c_all["TLT"]),
        "ANGL":  stitch_px(["ANGL", "HYG"]),
        "BIZD":  stitch_px(["BIZD", "HYG"]),
        "XME":   align(c_all["XME"]),
        "DBC":   align(c_all["DBC"]),
        "COPX":  stitch_px(["COPX", "XME"]),
        "HG":    align(c_all["HG=F"]).bfill(),
        "GDX":   align(c_all["GDX"]),
        "OIL":   stitch_px(["BNO", "USO"]),
        "SMH":   align(c_all["SMH"]),
        "HYG":   align(c_all["HYG"]),
        "IEF":   align(c_all["IEF"]),
        "XLK":   align(c_all["XLK"]),
        "XLI":   align(c_all["XLI"]),
        "XLE":   align(c_all["XLE"]),
        "IGV":   stitch_px(["IGV", "XLK"]),
        "SLV":   align(c_all["SLV"]),
        "BTC":   stitch_px(["BTC-USD", "GDX"]),
        "VIX":   align(c_all["^VIX"]).bfill(),
        "VIX3M": align(c_all["^VIX3M"]).bfill(),
        "IRX":   align(c_all["^IRX"]).bfill().fillna(2.0),
    }

    # Live un-stitched latest prices for accurate order-ticket share & strike math
    live_px = {}
    for t in tkrs:
        if t in c_all.columns and not c_all[t].dropna().empty:
            live_px[t] = float(c_all[t].dropna().iloc[-1])
        else:
            live_px[t] = np.nan

    # Fetch FRED series (strict T-2 effective lag via .shift(1) on daily index)
    fred_ok = True
    def fetch_fred(sid):
        nonlocal fred_ok
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            df = pd.read_csv(url, index_col=0, parse_dates=True)
            s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return s.sort_index()
        except Exception:
            fred_ok = False
            return pd.Series(dtype=float)

    fred = {
        "WALCL": fetch_fred("WALCL"),
        "WTREGEN": fetch_fred("WTREGEN"),
        "RRPONTSYD": fetch_fred("RRPONTSYD"),
        "HY_OAS": fetch_fred("BAMLH0A0HYM2") * 100.0,
        "BB_OAS": fetch_fred("BAMLH0A1HYBB") * 100.0,
        "TIPS10": fetch_fred("DFII10"),
        "OK": fred_ok,
    }
    return days, px, live_px, c_all, h_all, l_all, fred


# ==============================================================================
# 2. SIGNAL PRIMITIVES & OPTION PRICERS
# ==============================================================================
def calc_rsi(s, period=2):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    ls = (-d.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + g / ls.replace(0, np.nan)))

def sma_buf_gate(px_s, win=200, exit_buf=0.98):
    v, s = px_s.values, px_s.rolling(win).mean().values
    out, on = np.zeros(len(v), dtype=bool), False
    for i in range(win, len(v)):
        if np.isnan(s[i]):
            on = False
        elif on and v[i] < s[i] * exit_buf:
            on = False
        elif not on and v[i] > s[i]:
            on = True
        out[i] = on
    return out

def build_latch(base_gate, trig_arr, inval_arr):
    out, latched = base_gate.copy(), False
    for i in range(200, len(base_gate)):
        if base_gate[i]:
            latched = False
            out[i] = True
        else:
            if not latched and trig_arr[i]:
                latched = True
            elif latched and inval_arr[i]:
                latched = False
            out[i] = latched
    return out

def vol_ob_cutter(px_s, c_all, h_all, l_all, days, tkr_hl, rv_thresh):
    r = px_s.pct_change(fill_method=None).fillna(0.0)
    rv20 = (r.rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
    ibs = ((c_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days)) /
           (h_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days)).replace(0, np.nan)).fillna(0.5).values
    r2, r14 = calc_rsi(px_s, 2).values, calc_rsi(px_s, 14).values
    v, s3 = px_s.values, px_s.rolling(3).mean().values
    out, f = np.zeros(len(days), dtype=bool), False
    for i in range(20, len(days)):
        trig = ((r2[i] >= 90) and (ibs[i] >= 0.85)) or (r14[i] >= 80)
        if not f and trig and (rv20[i] >= rv_thresh):
            f = True
        elif f and (v[i] < s3[i]):
            f = False
        out[i] = f
    return out

def bs_call(S, K, T, r, sigma):
    if T <= 1e-6 or sigma <= 1e-6:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T)))

def bs_put(S, K, T, r, sigma):
    if T <= 1e-6 or sigma <= 1e-6:
        return max(K - S, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(K * np.exp(-r * T) * norm.cdf(-(d1 - sigma * np.sqrt(T))) - S * norm.cdf(-d1))


# ==============================================================================
# 3. UNIFIED SYSTEMATIC ENGINE (M1-ON, M1-PATCH, M2-OFF, M5-ON, HYBRID)
# ==============================================================================
def run_unified_engines(days, px, c_all, h_all, l_all, fred, recycle_cap=1.5, m5_trend_metals=True):
    n = len(days)
    align = lambda s: s.reindex(days).ffill()
    rf_ann = px["IRX"] / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0
    ret = {k: v.pct_change(fill_method=None).fillna(0.0) for k, v in px.items()}

    # --- Global FRED Switches (Strict T-2 lag) ---
    walcl = (fred["WALCL"] / 1000.0).reindex(days, method="ffill").shift(1)
    tga = (fred["WTREGEN"] / 1000.0).reindex(days, method="ffill").shift(1)
    rrp = fred["RRPONTSYD"].reindex(days, method="ffill").fillna(0.0).shift(1)
    liq_4w = (walcl - tga - rrp).diff(20)
    anti_qe = (liq_4w.isna() | (liq_4w < 75.0)).values

    hy_pct = (fred["HY_OAS"].rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
    bb_pct = (fred["BB_OAS"].rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
    bb_bps = fred["BB_OAS"].reindex(days, method="ffill").shift(1)
    tips10 = fred["TIPS10"].reindex(days, method="ffill").shift(1)

    # --- v4.2 Market Structural Score (P2 Breadth/Canaries + P4 Credit/Rates) ---
    rsp_spy = px["RSP"] / px["SPY"]
    rsp_div = ((rsp_spy <= rsp_spy.rolling(63).max() * 0.97) & (rsp_spy < rsp_spy.rolling(50).mean())) | (rsp_spy < rsp_spy.rolling(200).mean())
    p2_breadth = rsp_div.fillna(False).astype(float) * 8.0

    canaries_brk = pd.Series(0.0, index=days)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in c_all.columns and not c_all[tk].dropna().empty:
            cs = align(c_all[tk])
            cs_dd = (cs / cs.rolling(252, min_periods=20).max() - 1.0) * 100.0
            canaries_brk += ((cs < cs.rolling(200).mean()) | (cs_dd <= -8.0)).fillna(False).astype(float)
    p2_score = p2_breadth + (canaries_brk * 3.0).clip(upper=12.0)

    tips_2y_low = tips10.rolling(504, min_periods=60).min()
    p4_real = ((tips10 >= 2.0) | ((tips10 - tips_2y_low) >= 1.25)).fillna(False).astype(float) * 6.0
    p4_bizd = (px["BIZD"] < px["BIZD"].rolling(50).mean()).fillna(False).astype(float) * 4.0
    p4_bb = ((bb_pct >= 75.0) | (bb_bps >= 200.0)).fillna(False).astype(float) * 3.0
    p4_liq = (hy_pct >= 75.0).fillna(False).astype(float) * 3.0

    mkt_struct_pct = (((p2_score + p4_real + p4_bizd + p4_bb + p4_liq) / 36.0) * 100.0).fillna(0.0).values
    dial_mult = np.clip(1.0 - 0.75 * np.maximum(0.0, mkt_struct_pct - 50.0) / 50.0, 0.25, 1.0)
    v42_gate_50 = (mkt_struct_pct >= 50.0)

    # --- v2.2 SPX Timing Primitives & Plumbing Veto ---
    spy_c, spy_h = px["SPY"].values, align(h_all["SPY"]).fillna(px["SPY"]).values
    spy_50 = px["SPY"].rolling(50).mean().values
    spy_100 = px["SPY"].rolling(100).mean().values
    spy_200 = px["SPY"].rolling(200).mean().values
    spy_5 = px["SPY"].rolling(5).mean().values
    spy_r14 = calc_rsi(px["SPY"], 14).values
    red_day = (px["SPY"] < px["SPY"].shift(1)).fillna(False).values
    vix_up = (px["VIX"] > px["VIX"].shift(1)).fillna(False).values
    vix_dn = (px["VIX"] < px["VIX"].shift(1)).fillna(False).values
    bear_spy = (spy_c < spy_200)

    t_200 = bear_spy & (spy_h >= spy_200 * 0.985) & red_day
    t_100 = bear_spy & (spy_100 < pd.Series(spy_100).shift(5).values) & (spy_h >= spy_100 * 0.985) & red_day & (spy_c < spy_100)
    t_50v = bear_spy & (spy_h >= spy_50 * 0.99) & red_day & (spy_c < spy_50) & vix_up
    t_r50 = bear_spy & (pd.Series(spy_r14).shift(1).between(48, 56).values) & (spy_r14 < pd.Series(spy_r14).shift(1).values) & red_day
    kiss50 = pd.Series((spy_h >= spy_50 * 0.98) & (spy_50 < pd.Series(spy_50).shift(10).values)).rolling(3).max().fillna(0).astype(bool).values
    t_50r = bear_spy & kiss50 & (spy_c < spy_5)

    v22_top_raw = (t_200 | t_100 | t_50v | t_r50 | t_50r)
    v22_top_gate = v22_top_raw & anti_qe & v42_gate_50

    spy_rv20 = (ret["SPY"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(15.0).values
    vrp = px["VIX"].values - spy_rv20
    vix_rat = (px["VIX"] / px["VIX3M"].replace(0, np.nan)).fillna(1.0).values
    arm_t1 = pd.Series((vix_rat >= 1.05) & (vrp >= 10.0), index=days)
    bot_vix_t1 = (arm_t1.rolling(5).max().fillna(0).astype(bool).values) & vix_dn
    plumb_veto = ((ret["TLT"] <= -0.01) & (ret["HYG"] <= -0.01)).values
    bot_airpkt = bot_vix_t1 & ((px["SPY"] / px["SPY"].rolling(252, min_periods=20).max() - 1.0).values <= -0.10) & (~plumb_veto)

    def asset_reject_gate(px_s):
        s200 = px_s.rolling(200).mean().values
        s50 = px_s.rolling(50).mean().values
        s5 = px_s.rolling(5).mean().values
        r14 = calc_rsi(px_s, 14).values
        c = px_s.values
        red = (px_s < px_s.shift(1)).fillna(False).values
        bear = (c < s200)
        k50 = pd.Series((c >= s50 * 0.97) & (s50 < pd.Series(s50).shift(10).values)).rolling(5).max().fillna(0).astype(bool).values
        r_wall = (pd.Series(r14).shift(1).between(46, 56).values) & (r14 < pd.Series(r14).shift(1).values) & red
        return ((bear & ((k50 & (c < s5)) | r_wall)) | v22_top_raw) & anti_qe & v42_gate_50

    # --- 9 Core Locked Sleeves ---
    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)
    cr_dd63 = (hyg_ief / hyg_ief.rolling(63).max() - 1.0)
    cr_heal5 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False)
    cr_heal10 = (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False)
    cred_shock = (hyg_ief.pct_change(5) <= -0.025).fillna(False).values

    sig_qqq = sma_buf_gate(px["QQQ"], 200, 0.98).astype(float) * dial_mult
    sig_gld = sma_buf_gate(px["GLD"], 200, 0.98).astype(float)
    sig_zroz = (px["ZROZ"] > px["ZROZ"].rolling(210).mean()).fillna(False).astype(float).values
    sig_smh = sma_buf_gate(px["SMH"], 200, 0.98).astype(float)

    a_200 = sma_buf_gate(px["ANGL"], 200, 0.98)
    a_f1 = build_latch(
        a_200,
        ((cr_dd63.rolling(20).min() <= -0.08) & cr_heal5 & (px["ANGL"] > px["ANGL"].rolling(10).mean())).fillna(False).values,
        ((px["ANGL"] < px["ANGL"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    a_fast = cred_shock | ((px["VIX"].values >= 25.0) & (px["ANGL"] < px["ANGL"].rolling(20).mean()).values)
    sig_angl = np.where(a_fast | vol_ob_cutter(px["ANGL"], c_all, h_all, l_all, days, "HYG", 12.0), 0.0, a_f1.astype(float))

    b_base = (hyg_ief > hyg_ief.rolling(50).mean()).fillna(False).values
    b_f2 = build_latch(
        b_base,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["BIZD"] > px["BIZD"].rolling(20).mean())).fillna(False).values,
        ((px["BIZD"] < px["BIZD"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    b_fast = cred_shock | ((px["VIX"].values >= 25.0) & (px["BIZD"] < px["BIZD"].rolling(20).mean()).values)
    sig_bizd = np.where(b_fast | vol_ob_cutter(px["BIZD"], c_all, h_all, l_all, days, "HYG", 22.0), 0.0, b_f2.astype(float))

    i_200 = sma_buf_gate(px["IWM"], 200, 0.98)
    i_f2 = build_latch(
        i_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["IWM"] > px["IWM"].rolling(20).mean())).fillna(False).values,
        ((px["IWM"] < px["IWM"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    sig_ijr = np.where(vol_ob_cutter(px["IWM"], c_all, h_all, l_all, days, "IWM", 28.0), 0.0, i_f2.astype(float))

    x_200 = sma_buf_gate(px["XME"], 200, 0.98)
    x_f2 = build_latch(
        x_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["XME"] > px["XME"].rolling(20).mean())).fillna(False).values,
        ((px["XME"] < px["XME"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    sig_xme = np.where(vol_ob_cutter(px["XME"], c_all, h_all, l_all, days, "XME", 38.0), 0.0, x_f2.astype(float))

    hg_200 = sma_buf_gate(px["HG"], 200, 0.98)
    hg_f2 = build_latch(
        hg_200,
        ((cr_dd63.rolling(20).min() <= -0.05) & cr_heal10 & (px["HG"] > px["HG"].rolling(20).mean())).fillna(False).values,
        ((px["HG"] < px["HG"].rolling(20).mean()).values & (~cr_heal5.values)),
    )
    cu_oil = px["HG"] / px["OIL"].replace(0, np.nan)
    sig_copx = hg_f2.astype(float) * np.where((cu_oil > cu_oil.rolling(100).mean()).fillna(True).values, 1.0, 0.5)

    bno_st3 = (
        (px["OIL"].pct_change(63) > 0).fillna(False).values.astype(int) +
        sma_buf_gate(px["OIL"], 200, 0.98).astype(int) +
        (px["OIL"].pct_change(252) > 0).fillna(False).values.astype(int)
    ) >= 2
    vix_roll = ((px["VIX"].rolling(10).max() >= 32.0) & (px["VIX"] < px["VIX"].rolling(5).mean())).fillna(False).values
    sig_gdx, g_on, g_days, bno_st = np.zeros(n, dtype=float), False, 0, 0
    for i in range(200, n):
        bno_st = bno_st + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_roll[i]:
            g_on, g_days = True, 0
        elif g_on:
            g_days += 1
            if bno_st >= 5 or g_days >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0

    def sleeve_ret(sig_arr, px_s, slip_bps=5.0):
        w = pd.Series(sig_arr, index=days).astype(float).shift(1).fillna(0.0).clip(0.0, 1.0)
        r = px_s.pct_change(fill_method=None).fillna(0.0)
        return (w * r) + ((1.0 - w) * rf_d) - (w.diff().abs().fillna(0.0) * slip_bps / 10000.0), w

    r_s, w_s, raw_sig = {}, {}, {}
    for name, sig, p_s in [
        ("QQQ", sig_qqq, px["QQQ"]), ("GLD", sig_gld, px["GLD"]), ("ZROZ", sig_zroz, px["ZROZ"]),
        ("ANGL", sig_angl, px["ANGL"]), ("BIZD", sig_bizd, px["BIZD"]), ("IJR", sig_ijr, px["IJR"]),
        ("GDX", sig_gdx, px["GDX"]), ("SMH", sig_smh, px["SMH"]),
    ]:
        r_s[name], w_s[name] = sleeve_ret(sig, p_s)
        raw_sig[name] = float(sig[-1])

    r_dbc_s, w_dbc_s = sleeve_ret(sig_xme, px["DBC"])
    r_xme_s, w_xme_s = sleeve_ret(sig_xme, px["XME"])
    r_copx_s, w_copx_s = sleeve_ret(sig_copx, px["COPX"])
    r_s["REFL"] = 0.50 * r_dbc_s + 0.25 * r_xme_s + 0.25 * r_copx_s
    w_s["REFL"] = 0.50 * w_dbc_s + 0.25 * w_xme_s + 0.25 * w_copx_s
    raw_sig["REFL"] = float(0.50 * sig_xme[-1] + 0.25 * sig_xme[-1] + 0.25 * sig_copx[-1])

    # --- Reusable Options Simulators ---
    def sim_long_put(px_s, trig_mask, risk_wt, strike_pct=0.90, adaptive=True, min_iv=0.14):
        rv20 = (px_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(22.0).values
        ovl, last_p = pd.Series(0.0, index=days), -100
        for i in range(252, n - 130):
            v_now = float(px["VIX"].iloc[i])
            if trig_mask[i] and (v_now <= 28.0) and (i - last_p) >= 42:
                last_p = i
                e_i = i + 1
                S0, r0 = float(px_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(min_iv, float(rv20[e_i]) / 100.0 * 1.05)
                use_out = (not adaptive) or (v_now <= 22.0)
                if use_out:
                    K1, tgt = S0 * strike_pct, 3.0
                    debit = max(S0 * 0.005, bs_put(S0, K1, 126 / 252, r0, sig0) * 1.04)
                else:
                    K1, K2, tgt = S0 * 0.95, S0 * 0.75, 2.5
                    debit = max(S0 * 0.005, (bs_put(S0, K1, 126 / 252, r0, sig0) - bs_put(S0, K2, 126 / 252, r0, sig0)) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(min_iv, float(rv20[j]) / 100.0 * 1.05)
                    Sj, rj = float(px_s.iloc[j]), float(rf_ann.iloc[j])
                    mtm = max(0.0, bs_put(Sj, K1, rem_T, rj, sig_j) * 0.96) if use_out else \
                          max(0.0, (bs_put(Sj, K1, rem_T, rj, sig_j) - bs_put(Sj, K2, rem_T, rj, sig_j)) * 0.96)
                    if px["VIX"].iloc[j] >= 42.0 or mtm >= tgt * debit or (not anti_qe[j]) or d == 105:
                        ovl.iloc[j] += risk_wt * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break
        return ovl

    def sim_long_call(px_s, trig_mask, risk_wt, strike_pct=1.05, min_iv=0.08):
        rv20 = (px_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(12.0).values
        ovl, last_c = pd.Series(0.0, index=days), -100
        for i in range(252, n - 130):
            if trig_mask[i] and (px["VIX"].iloc[i] <= 28.0) and (i - last_c) >= 42:
                last_c = i
                e_i = i + 1
                S0, r0 = float(px_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(min_iv, float(rv20[e_i]) / 100.0 * 1.05)
                K1 = S0 * strike_pct
                debit = max(S0 * 0.005, bs_call(S0, K1, 126 / 252, r0, sig0) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(min_iv, float(rv20[j]) / 100.0 * 1.05)
                    mtm = max(0.0, bs_call(float(px_s.iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) * 0.96)
                    if px["VIX"].iloc[j] >= 42.0 or mtm >= 3.0 * debit or d == 105:
                        ovl.iloc[j] += risk_wt * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break
        return ovl

    def sim_smh_calls(risk_bear=0.04, risk_bull=0.02):
        smh_rv20 = (ret["SMH"].rolling(20).std() * np.sqrt(252) * 100.0).fillna(25.0).values
        smh_rsi2 = calc_rsi(px["SMH"], 2).values
        cov_vix, cool = np.zeros(n, dtype=bool), 0
        for i in range(n):
            if vix_roll[i]:
                cool = 20
            if cool > 0:
                cov_vix[i] = True
                cool -= 1
        reset_gate = (((px["SPY"] > px["SPY"].rolling(50).mean()).rolling(5).sum() == 5) &
                      (px["BIZD"] > px["BIZD"].rolling(50).mean())).fillna(False).values
        vrp_ok = (px["VIX"].values > spy_rv20)
        contango_ok = (px["VIX"].values < px["VIX3M"].values)
        c2_trig = (sig_smh == 0.0) & (smh_rsi2 >= 80.0) & (~cov_vix) & vrp_ok & contango_ok & (~reset_gate) & anti_qe
        ovl, last_c = pd.Series(0.0, index=days), -100
        for i in range(252, n - 25):
            if c2_trig[i] and (i - last_c) > 21:
                last_c = i
                e_i = i + 1
                rb = risk_bear if bear_spy[i] else risk_bull
                S0, r0 = float(px["SMH"].iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.25, float(smh_rv20[e_i]) / 100.0 * 0.95)
                K1, K2 = S0 * 1.05, S0 * 1.15
                credit = max(1e-4, (bs_call(S0, K1, 21 / 252, r0, sig0) - bs_call(S0, K2, 21 / 252, r0, sig0)) * 0.96)
                max_r = (K2 - K1) - credit
                if max_r <= 0:
                    continue
                for d in range(1, 17):
                    j = min(e_i + d, n - 1)
                    rem_T = max((21 - d) / 252.0, 1e-5)
                    sig_j = max(0.25, float(smh_rv20[j]) / 100.0 * 0.95)
                    mtm = (bs_call(float(px["SMH"].iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) -
                           bs_call(float(px["SMH"].iloc[j]), K2, rem_T, float(rf_ann.iloc[j]), sig_j)) * 1.04
                    if mtm <= 0.50 * credit or d == 16:
                        ovl.iloc[j] += rb * np.clip((credit - mtm) / max_r, -1.0, 1.0)
                        break
        diag = {
            "rsi2": float(smh_rsi2[-1]), "vrp_ok": bool(vrp_ok[-1]), "contango_ok": bool(contango_ok[-1]),
            "vix_cool": bool(cov_vix[-1]), "reset_block": bool(reset_gate[-1]), "fire_now": bool(c2_trig[-1]),
        }
        return ovl, diag

    def sim_act2_csp(risk_wt=0.03):
        ovl, last_csp = pd.Series(0.0, index=days), -100
        for i in range(252, n - 25):
            if bot_vix_t1[i] and (not plumb_veto[i]) and (i - last_csp) > 21:
                last_csp = i
                e_i = i + 1
                S0, r0 = float(px["SPY"].iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.18, float(px["VIX"].iloc[e_i]) / 100.0 * 0.95)
                K1, K2 = S0 * 0.95, S0 * 0.85
                cred = max(1e-4, (bs_put(S0, K1, 21 / 252, r0, sig0) - bs_put(S0, K2, 21 / 252, r0, sig0)) * 0.96)
                max_r = (K1 - K2) - cred
                if max_r <= 0:
                    continue
                for d in range(1, 17):
                    j = min(e_i + d, n - 1)
                    rem_T = max((21 - d) / 252.0, 1e-5)
                    sig_j = max(0.18, float(px["VIX"].iloc[j]) / 100.0 * 0.95)
                    mtm = (bs_put(float(px["SPY"].iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) -
                           bs_put(float(px["SPY"].iloc[j]), K2, rem_T, float(rf_ann.iloc[j]), sig_j)) * 1.04
                    if mtm <= 0.50 * cred or d == 16:
                        ovl.iloc[j] += risk_wt * np.clip((cred - mtm) / max_r, -1.0, 1.0)
                        break
        return ovl

    def sim_high_ibs(tkr, alloc_wt=0.10):
        c, h, l = px[tkr], align(h_all[tkr]).fillna(px[tkr]), align(l_all[tkr]).fillna(px[tkr])
        s200, s5, r2 = c.rolling(200).mean().values, c.rolling(5).mean().values, calc_rsi(c, 2).values
        ibs = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5).values
        rv20 = (c.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
        vol_m = np.clip(15.0 / np.maximum(rv20, 5.0), 0.25, 1.0)
        pos, in_tr, d_out, cool = np.zeros(n), False, 0, 0
        for i in range(200, n):
            if cool > 0:
                cool -= 1
            if not in_tr:
                if cool == 0 and anti_qe[i] and (c.iloc[i] < s200[i]) and (r2[i] >= 90.0) and (ibs[i] >= 0.80):
                    in_tr, d_out, pos[i] = True, 0, -alloc_wt * vol_m[i]
            else:
                d_out += 1
                if (c.iloc[i] < s5[i]) or (r2[i] <= 20.0) or (d_out >= 10) or (not anti_qe[i]):
                    in_tr, cool, pos[i] = False, 10, 0.0
                else:
                    pos[i] = pos[i - 1]
        w_sh = pd.Series(pos, index=days).shift(1).fillna(0.0)
        r_ovl = w_sh * (c.pct_change(fill_method=None).fillna(0.0) - rf_d) - (w_sh.diff().abs().fillna(0.0) * 10.0 / 10000.0)
        live_info = {
            "active": bool(pos[-1] < 0),
            "target_notional_pct": abs(float(pos[-1])) * 100.0,
            "below_200": bool(c.iloc[-1] < s200[-1]),
            "rsi2": float(r2[-1]),
            "ibs": float(ibs[-1]),
            "rv20": float(rv20[-1]),
        }
        return r_ovl, live_info

    # --- Shared Overlays ---
    ovl_smh_4, smh_diag = sim_smh_calls(0.04, 0.02)
    ovl_smh_6, _ = sim_smh_calls(0.06, 0.03)
    ovl_csp_3 = sim_act2_csp(0.03)
    ovl_csp_6 = sim_act2_csp(0.06)
    r_ibs_tlt, ibs_tlt = sim_high_ibs("TLT")
    r_ibs_iwm, ibs_iwm = sim_high_ibs("IWM")
    r_ibs_qqq, ibs_qqq = sim_high_ibs("QQQ")
    ovl_ibs = r_ibs_tlt + r_ibs_iwm + r_ibs_qqq

    # ==========================================================================
    # MODEL 1: M1-ON (Full-Stack Row 5 + v2.2) & M1-PATCH (50/50 Early-Break)
    # ==========================================================================
    sleeves = ["QQQ", "GLD", "ZROZ", "ANGL", "BIZD", "IJR", "REFL", "GDX", "SMH"]
    R_df = pd.DataFrame({k: r_s[k] for k in sleeves})
    W_df = pd.DataFrame({k: w_s[k] for k in sleeves})
    vols = R_df.rolling(63).std().shift(1).clip(lower=0.003).bfill()
    w_inv = (1.0 / vols).div((1.0 / vols).sum(axis=1), axis=0)
    act = (W_df > 0.01).astype(float)

    w_m1 = pd.DataFrame(0.0, index=days, columns=sleeves)
    for i in range(n):
        bw, av = w_inv.iloc[i].values, act.iloc[i].values
        if av.sum() > 0:
            rw = bw * av
            w_m1.iloc[i] = rw * min(recycle_cap, 1.0 / max(rw.sum(), 1e-6))

    # Latest live target weights (using today's raw_sig for tomorrow's open)
    bw_now = w_inv.iloc[-1].values
    av_now = np.array([1.0 if raw_sig[k] > 0.01 else 0.0 for k in sleeves])
    if av_now.sum() > 0:
        rw_now = bw_now * av_now
        m1_live_raw = dict(zip(sleeves, rw_now * min(recycle_cap, 1.0 / max(rw_now.sum(), 1e-6))))
    else:
        m1_live_raw = {k: 0.0 for k in sleeves}
    # Apply exact QQQ 2_DIAL scaling to live display weight
    m1_live_raw["QQQ"] = m1_live_raw["QQQ"] * (float(dial_mult[-1]) if raw_sig["QQQ"] > 0 else 0.0)

    r_m1_base = (w_m1 * R_df).sum(axis=1) + (1.0 - w_m1.sum(axis=1)).clip(lower=0.0) * rf_d + ovl_smh_4 + ovl_ibs + ovl_csp_3
    r_m1_on = r_m1_base + sim_long_put(px["XLK"], v22_top_gate, 0.015) + sim_long_put(px["XLI"], v22_top_gate, 0.015) + sim_long_call(px["TLT"], v22_top_gate, 0.015)

    # M2-OFF Early-Breakdown Trigger (also powers M1 Flash-Crash Patch)
    qqq_b50 = (px["QQQ"] < px["QQQ"].rolling(50).mean()).fillna(False).values
    smh_b200 = (sig_smh == 0.0)
    hy_b50 = (hyg_ief < hyg_ief.rolling(50).mean()).fillna(False).values
    early_brk_raw = qqq_b50 & (smh_b200 | hy_b50) & (px["SPY"] < px["SPY"].rolling(20).mean()).fillna(False).values
    early_brk_gated = early_brk_raw & anti_qe & v42_gate_50

    r_m1_patch = (
        r_m1_base
        + sim_long_put(px["XLK"], v22_top_gate, 0.0075) + sim_long_put(px["XLK"], early_brk_gated, 0.0075)
        + sim_long_put(px["XLI"], v22_top_gate, 0.0075) + sim_long_put(px["XLI"], early_brk_gated, 0.0075)
        + sim_long_call(px["TLT"], v22_top_gate, 0.0075) + sim_long_call(px["TLT"], early_brk_gated, 0.0075)
    )

    # ==========================================================================
    # MODEL 2: M2-OFF (3-Act Early-Break Crash Engine)
    # ==========================================================================
    act_st, cl_t = np.full(n, 3, dtype=int), 0
    for i in range(200, n):
        if px["VIX"].iloc[i] >= 40.0:
            cl_t = 42
        if cl_t > 0:
            act_st[i] = 2
            cl_t -= 1
        elif qqq_b50[i] and (smh_b200[i] or hy_b50[i]):
            act_st[i] = 1
        else:
            act_st[i] = 3
    act_t1 = pd.Series(act_st, index=days).shift(1).fillna(3).astype(int)

    r_m2_etf = pd.Series(0.0, index=days)
    m1_m, m2_m, m3_m = (act_t1 == 1), (act_t1 == 2), (act_t1 == 3)
    r_m2_etf[m1_m] = 0.65 * rf_d[m1_m] + 0.20 * r_s["GLD"][m1_m] + 0.10 * r_s["REFL"][m1_m] + 0.05 * r_s["ANGL"][m1_m]
    r_m2_etf[m2_m] = 0.45 * rf_d[m2_m] + 0.20 * r_s["GLD"][m2_m] + 0.20 * r_s["GDX"][m2_m] + 0.15 * r_s["ANGL"][m2_m]
    r_m2_etf[m3_m] = 0.10 * rf_d[m3_m] + 0.15 * r_s["GLD"][m3_m] + 0.25 * r_s["ANGL"][m3_m] + 0.25 * r_s["IJR"][m3_m] + 0.25 * r_s["REFL"][m3_m]

    r_m2_off = (
        r_m2_etf + ovl_smh_4
        + sim_long_put(px["XLK"], early_brk_raw, 0.015, adaptive=False)
        + sim_long_put(px["XLI"], early_brk_raw, 0.015, adaptive=False)
        + sim_long_call(px["TLT"], early_brk_raw, 0.010)
    )

    live_act = int(act_st[-1])
    if live_act == 1:
        m2_live_raw = {"GLD": 0.20 * (raw_sig["GLD"] > 0), "REFL": 0.10 * (raw_sig["REFL"] > 0), "ANGL": 0.05 * (raw_sig["ANGL"] > 0)}
    elif live_act == 2:
        m2_live_raw = {"GLD": 0.20 * (raw_sig["GLD"] > 0), "GDX": 0.20 * (raw_sig["GDX"] > 0), "ANGL": 0.15 * (raw_sig["ANGL"] > 0)}
    else:
        m2_live_raw = {"ANGL": 0.25 * (raw_sig["ANGL"] > 0), "IJR": 0.25 * (raw_sig["IJR"] > 0), "REFL": 0.25 * (raw_sig["REFL"] > 0), "GLD": 0.15 * (raw_sig["GLD"] > 0)}

    # ==========================================================================
    # MODEL 5: M5-ON (High-Octane Convexity Relay + v2.2 + Fault-Line Scanner)
    # ==========================================================================
    if m5_trend_metals:
        s_gdx_m5 = sma_buf_gate(px["GDX"], 200, 0.98).astype(float)
        s_slv_m5 = sma_buf_gate(px["SLV"], 200, 0.98).astype(float)
        s_btc_m5 = sma_buf_gate(px["BTC"], 200, 0.98).astype(float)
        s_xle_m5 = sma_buf_gate(px["XLE"], 200, 0.98).astype(float)
        s_copx_m5 = sma_buf_gate(px["COPX"], 200, 0.98).astype(float)
        r_gdx_m5, _ = sleeve_ret(s_gdx_m5, px["GDX"])
        r_slv_m5, _ = sleeve_ret(s_slv_m5, px["SLV"])
        r_btc_m5, _ = sleeve_ret(s_btc_m5, px["BTC"])
        r_xle_m5, _ = sleeve_ret(s_xle_m5, px["XLE"])
        r_copx_m5, _ = sleeve_ret(s_copx_m5, px["COPX"])
        m5_hard_r = 0.10 * r_gdx_m5 + 0.05 * r_slv_m5 + 0.05 * r_btc_m5 + 0.025 * r_copx_m5 + 0.025 * r_xle_m5
        m5_live_raw = {
            "GDX": 0.10 * s_gdx_m5[-1], "SLV": 0.05 * s_slv_m5[-1], "BTC": 0.05 * s_btc_m5[-1],
            "COPX": 0.025 * s_copx_m5[-1], "XLE": 0.025 * s_xle_m5[-1],
            "QQQ": 0.05 * raw_sig["QQQ"], "ANGL": 0.05 * (raw_sig["ANGL"] > 0), "REFL": 0.05 * (raw_sig["REFL"] > 0),
        }
    else:
        m5_hard_r = 0.10 * ret["GDX"] + 0.05 * ret["SLV"] + 0.05 * ret["BTC"] + 0.025 * ret["COPX"] + 0.025 * ret["XLE"]
        m5_live_raw = {
            "GDX": 0.10, "SLV": 0.05, "BTC": 0.05, "COPX": 0.025, "XLE": 0.025,
            "QQQ": 0.05 * raw_sig["QQQ"], "ANGL": 0.05 * (raw_sig["ANGL"] > 0), "REFL": 0.05 * (raw_sig["REFL"] > 0),
        }

    g_igv = asset_reject_gate(px["IGV"])
    g_bizd = asset_reject_gate(px["BIZD"])
    g_hyg = asset_reject_gate(px["HYG"])
    g_xlk = asset_reject_gate(px["XLK"])
    g_xli = asset_reject_gate(px["XLI"])

    act1_m5 = (
        sim_long_put(px["XLK"], v22_top_gate, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["XLI"], v22_top_gate, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["IGV"], g_igv, 0.022, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["BIZD"], g_bizd, 0.018, strike_pct=0.85, adaptive=False)
        + sim_long_put(px["HYG"], g_hyg, 0.018, strike_pct=0.90, adaptive=False, min_iv=0.12)
        + sim_long_put(px["SPY"], v22_top_gate, 0.015, strike_pct=0.80, adaptive=False)
        + sim_long_call(px["TLT"], v22_top_gate, 0.030, strike_pct=1.08)
    )

    # Relay 50% of banked Act I profits into GDX/COPX/IJR LEAPS on Bot_AirPkt
    ovl_relay, last_r, bank = pd.Series(0.0, index=days), -100, 0.0
    for i in range(252, n - 130):
        bank = max(0.0, bank * 0.992 + max(0.0, float(act1_m5.iloc[i])))
        if bot_airpkt[i] and bank >= 0.02 and (i - last_r) >= 63:
            last_r = i
            relay_risk = min(0.15, 0.50 * bank)
            bank = 0.0
            e_i = i + 1
            for tkr in ["GDX", "COPX", "IJR"]:
                p_s = px[tkr]
                rv20 = (p_s.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252) * 100.0).fillna(25.0).values
                S0, r0 = float(p_s.iloc[e_i]), float(rf_ann.iloc[e_i])
                sig0 = max(0.20, float(rv20[e_i]) / 100.0 * 1.05)
                K1 = S0 * 1.05
                debit = max(S0 * 0.005, bs_call(S0, K1, 126 / 252, r0, sig0) * 1.04)
                for d in range(1, 106):
                    j = min(e_i + d, n - 1)
                    rem_T = max((126 - d) / 252.0, 1e-5)
                    sig_j = max(0.20, float(rv20[j]) / 100.0 * 1.05)
                    mtm = max(0.0, bs_call(float(p_s.iloc[j]), K1, rem_T, float(rf_ann.iloc[j]), sig_j) * 0.96)
                    if mtm >= 3.0 * debit or d == 105:
                        ovl_relay.iloc[j] += (relay_risk / 3.0) * np.clip((mtm - debit) / debit, -1.0, 6.0)
                        break

    r_m5_on = 0.60 * rf_d + m5_hard_r + 0.05 * r_s["QQQ"] + 0.05 * r_s["ANGL"] + 0.05 * r_s["REFL"] + ovl_smh_6 + ovl_csp_6 + ovl_ibs + act1_m5 + ovl_relay
    r_6040 = 0.60 * ret["SPY"] + 0.40 * ret["IEF"]

    # Expand REFL composite into actual tradable ETF sleeves for live tickets
    def expand_weights(raw_dict):
        out = {}
        for k, v in raw_dict.items():
            if v <= 1e-4:
                continue
            if k == "REFL":
                # Preserve exact 50/25/25 (with COPX half-size if copper/oil < 100D)
                c_mult = float(sig_copx[-1])
                x_mult = float(sig_xme[-1])
                denom = max(0.50 * x_mult + 0.25 * x_mult + 0.25 * c_mult, 1e-6)
                out["DBC"] = out.get("DBC", 0.0) + v * (0.50 * x_mult / denom)
                out["XME"] = out.get("XME", 0.0) + v * (0.25 * x_mult / denom)
                out["COPX"] = out.get("COPX", 0.0) + v * (0.25 * c_mult / denom)
            else:
                out[k] = out.get(k, 0.0) + v
        return out

    live_state = {
        "as_of": days[-1].strftime("%Y-%m-%d"),
        "vix": float(px["VIX"].iloc[-1]),
        "vix3m": float(px["VIX3M"].iloc[-1]),
        "spy_rv20": float(spy_rv20[-1]),
        "vrp": float(vrp[-1]),
        "vix_ratio": float(vix_rat[-1]),
        "liq_4w": float(liq_4w.iloc[-1]) if not pd.isna(liq_4w.iloc[-1]) else np.nan,
        "anti_qe": bool(anti_qe[-1]),
        "v42_pct": float(mkt_struct_pct[-1]),
        "v42_armed": bool(v42_gate_50[-1]),
        "qqq_dial": float(dial_mult[-1]),
        "plumb_veto": bool(plumb_veto[-1]),
        "bear_spy": bool(bear_spy[-1]),
        "v22_top_fire": bool(v22_top_gate[-1]),
        "early_brk_raw": bool(early_brk_raw[-1]),
        "early_brk_gated": bool(early_brk_gated[-1]),
        "bot_vix_t1": bool(bot_vix_t1[-1]),
        "bot_airpkt": bool(bot_airpkt[-1]),
        "m2_act": live_act,
        "copx_half": bool(sig_copx[-1] == 0.5),
        "smh_diag": smh_diag,
        "ibs": {"TLT": ibs_tlt, "IWM": ibs_iwm, "QQQ": ibs_qqq},
        "fault_lines": {
            "IGV":  {"fire": bool(g_igv[-1]),  "blw200": bool(px["IGV"].iloc[-1] < px["IGV"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["IGV"], 14).iloc[-1])},
            "BIZD": {"fire": bool(g_bizd[-1]), "blw200": bool(px["BIZD"].iloc[-1] < px["BIZD"].rolling(200).mean().iloc[-1]), "rsi14": float(calc_rsi(px["BIZD"], 14).iloc[-1])},
            "HYG":  {"fire": bool(g_hyg[-1]),  "blw200": bool(px["HYG"].iloc[-1] < px["HYG"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["HYG"], 14).iloc[-1])},
            "XLK":  {"fire": bool(g_xlk[-1]),  "blw200": bool(px["XLK"].iloc[-1] < px["XLK"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["XLK"], 14).iloc[-1])},
            "XLI":  {"fire": bool(g_xli[-1]),  "blw200": bool(px["XLI"].iloc[-1] < px["XLI"].rolling(200).mean().iloc[-1]),  "rsi14": float(calc_rsi(px["XLI"], 14).iloc[-1])},
        },
        "weights_expanded": {
            "M1-ON": expand_weights(m1_live_raw),
            "M1-PATCH": expand_weights(m1_live_raw),
            "M2-OFF": expand_weights(m2_live_raw),
            "M5-ON": expand_weights(m5_live_raw),
        },
        "raw_sig": raw_sig,
    }

    rets = {
        "M1-ON (Row 5 + v2.2)": r_m1_on,
        "M1-PATCH (50/50 Early-Break)": r_m1_patch,
        "M2-OFF (3-Act Early-Break)": r_m2_off,
        "M5-ON (High-Octane Relay)": r_m5_on,
        "60/40 SPY/IEF": r_6040,
    }
    return rets, rf_d, live_state


# ==============================================================================
# 4. 3-ACCOUNT TAX-SMART ORDER-TICKET ROUTER
# ==============================================================================
def build_3account_tickets(target_wt_map, live_px, acct1_cap, acct2_roth, acct3_opt,
                           tax_smart=True, roth_priority="BIZD"):
    total_cap = acct1_cap + acct2_roth + acct3_opt
    ticker_swap = {
        "GLD":  "GLDM" if tax_smart else "GLD",
        "DBC":  "PDBC" if tax_smart else "DBC",
        "SMH":  "SOXX" if tax_smart else "SMH",   # Firewall vs Account 3 SMH Bear Calls
        "BTC":  "BTC-USD",
    }

    # Route highest tax-drag ETFs to Roth IRA first (zero cross-account overlap)
    roth_order = [roth_priority, "GDX", "BIZD", "ANGL"]
    seen = set()
    roth_order = [x for x in roth_order if not (x in seen or seen.add(x))]

    roth_alloc, taxable_alloc = {}, {}
    roth_rem = acct2_roth

    for key in roth_order:
        if key in target_wt_map and roth_rem > 250.0:
            desired = target_wt_map[key] * total_cap
            # If tax_smart is ON, cap BIZD strictly to Roth (avoid 13% ordinary taxable divs)
            if key == "BIZD" and tax_smart:
                take = min(desired, roth_rem)
                if take > 0:
                    roth_alloc[key] = take
                    roth_rem -= take
                # Overflow BIZD stays in SGOV/cash rather than leaking into taxable
            else:
                # Only assign to Roth if whole sleeve fits (prevents cross-account wash-sale overlap)
                if desired <= roth_rem:
                    roth_alloc[key] = desired
                    roth_rem -= desired

    # Remaining sleeves go to Account 1 (Main Taxable, ETF-Only)
    acct1_used = 0.0
    for key, wt in target_wt_map.items():
        if key in roth_alloc:
            continue
        if key == "BIZD" and tax_smart:
            continue
        dollars = wt * total_cap
        if dollars > 100.0:
            taxable_alloc[key] = dollars
            acct1_used += dollars

    rows = []
    def add_row(account, sleeve_key, exec_tkr, dollars, note):
        p = live_px.get(exec_tkr, live_px.get(sleeve_key, np.nan))
        sh = int(dollars // p) if (p and not np.isnan(p) and p > 0) else 0
        rows.append({
            "Account": account,
            "Sleeve": sleeve_key,
            "Exec Ticker": exec_tkr,
            "Target $": round(dollars, 2),
            "Household %": round(dollars / max(total_cap, 1.0) * 100.0, 2),
            "Live Price": round(p, 2) if not np.isnan(p) else np.nan,
            "Est. Shares": sh,
            "Tax / Firewall Note": note,
        })

    for k, d in sorted(taxable_alloc.items(), key=lambda x: -x[1]):
        tkr = ticker_swap.get(k, k)
        note = "HIFO | ±5% drift band"
        if k == "SMH" and tax_smart:
            note = "SOXX firewall (SMH spreads in Acct 3)"
        elif k == "DBC" and tax_smart:
            note = "PDBC avoids K-1 partnership tax"
        elif k == "GLD" and tax_smart:
            note = "GLDM 0.10% ER"
        add_row("Acct 1 (Main Taxable)", k, tkr, d, note)

    acct1_cash = max(0.0, acct1_cap - acct1_used)
    add_row("Acct 1 (Main Taxable)", "CASH", "SGOV", acct1_cash, "~95% CA state-tax-exempt")

    for k, d in roth_alloc.items():
        add_row("Acct 2 (Roth IRA)", k, k, d, "ZERO OVERLAP w/ Taxable (No Wash Sale)")
    if roth_rem > 10.0:
        add_row("Acct 2 (Roth IRA)", "CASH", "SGOV", roth_rem, "Idle Roth T-Bill yield")

    add_row("Acct 3 (Options Desk)", "COLLATERAL", "T-Bills / SGOV", acct3_opt, "Backs Sec. 1256 & Options Desk")
    return pd.DataFrame(rows), acct1_used, acct1_cap


def eval_metrics(r_s, rf_d, sdt):
    sub_r, sub_rf = r_s.loc[sdt:], rf_d.loc[sdt:]
    eq = (1.0 + sub_r).cumprod()
    yrs = len(eq) / 252.0
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
    vol = sub_r.std(ddof=1) * np.sqrt(252) * 100.0
    sh = ((sub_r - sub_rf).mean() / (sub_r - sub_rf).std(ddof=1)) * np.sqrt(252) if vol > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    return {"CAGR%": cagr, "Vol%": vol, "Sharpe": sh, "MaxDD%": dd, "Calmar": cagr / abs(dd) if dd < 0 else np.inf}


# ==============================================================================
# 5. MAIN RENDERER (CALLABLE AS A TAB INSIDE app.py OR STANDALONE)
# ==============================================================================
def render_systematic_engine_tab():
    st.title("Systematic Portfolio & Crash Engine Suite")
    st.caption("Unified Full-Stack Row 5 (M1-ON) • 3-Act Early-Break (M2-OFF) • High-Octane Convexity Relay (M5-ON) • 3-Account Tax Router")

    with st.sidebar:
        st.header("Portfolio Mode & Accounts")
        mode = st.selectbox(
            "Active Systematic Mode",
            [
                "Hybrid Blend (Custom M1 / M2 / M5)",
                "M1-ON (Row 5 + v2.2)",
                "M1-PATCH (50/50 Early-Break)",
                "M2-OFF (3-Act Early-Break)",
                "M5-ON (High-Octane Relay)",
            ],
            index=0,
        )

        if mode.startswith("Hybrid"):
            st.markdown("**Hybrid Blender Weights (%)**")
            w_h_m1 = st.slider("M1-ON (Row 5) %", 0, 100, 75, 5)
            w_h_m2 = st.slider("M2-OFF (3-Act) %", 0, 100, 0, 5)
            w_h_m5 = st.slider("M5-ON (Relay) %", 0, 100, 25, 5)
            h_sum = max(w_h_m1 + w_h_m2 + w_h_m5, 1)
            hw_m1, hw_m2, hw_m5 = w_h_m1 / h_sum, w_h_m2 / h_sum, w_h_m5 / h_sum
            st.caption(f"Normalized Blend: {hw_m1*100:.0f}% M1 / {hw_m2*100:.0f}% M2 / {hw_m5*100:.0f}% M5")
        else:
            hw_m1 = 1.0 if mode.startswith("M1") else 0.0
            hw_m2 = 1.0 if mode.startswith("M2") else 0.0
            hw_m5 = 1.0 if mode.startswith("M5") else 0.0

        st.divider()
        st.markdown("**3-Account Balances ($)**")
        acct1_cap = st.number_input("Acct 1: Main Taxable (ETF-Only)", min_value=0, value=275000, step=5000)
        acct2_roth = st.number_input("Acct 2: Roth IRA (Shelter)", min_value=0, value=15000, step=1000)
        acct3_opt = st.number_input("Acct 3: Options & Collateral", min_value=0, value=85000, step=5000)
        total_cap = acct1_cap + acct2_roth + acct3_opt
        st.metric("Total Household Capital", f"${total_cap:,.0f}", f"Roth: {acct2_roth/max(total_cap,1)*100:.1f}% | Acct 3: {acct3_opt/max(total_cap,1)*100:.1f}%")

        st.divider()
        st.markdown("**Tax & Execution Controls**")
        tax_smart = st.toggle("Tax-Smart Routing (GLDM/PDBC/SOXX + Sec. 1256)", value=True)
        has_futures = st.toggle("Acct 3 Has Futures (/ZN, /MNQ, /M2K)", value=False)
        collat_type = st.radio("Acct 3 Collateral Vehicle", ["Direct 0-3M T-Bills (~97% BP)", "SGOV ETF (~70% Reg-T BP)"], index=0)
        m5_trend_metals = st.toggle("M5 Trend-Gate Hard Assets (Fixes 2026 Drag)", value=True)
        recycle_cap = st.slider("Row 5 Idle-Cash Recycling Cap", 1.0, 2.0, 1.5, 0.25)
        start_dt = st.selectbox("Backtest Window", ["2008-01-01", "2013-01-01", "2020-01-01"], index=0)

    with st.spinner("Loading Yahoo Finance + FRED macro series & running all engines..."):
        days, px, live_px, c_all, h_all, l_all, fred = load_full_market_data()
        rets, rf_d, ls = run_unified_engines(
            days, px, c_all, h_all, l_all, fred,
            recycle_cap=recycle_cap, m5_trend_metals=m5_trend_metals
        )

    if not fred["OK"]:
        st.warning("One or more FRED series failed to load; Anti-QE / v4.2 credit components defaulted safely. Refresh shortly.")

    # Select Active Return Series & Target Weights
    if mode.startswith("Hybrid"):
        active_r = hw_m1 * rets["M1-ON (Row 5 + v2.2)"] + hw_m2 * rets["M2-OFF (3-Act Early-Break)"] + hw_m5 * rets["M5-ON (High-Octane Relay)"]
        active_lbl = f"Hybrid ({hw_m1*100:.0f}% M1 / {hw_m2*100:.0f}% M2 / {hw_m5*100:.0f}% M5)"
        w_blend = {}
        for k_mod, w_mod in [("M1-ON", hw_m1), ("M2-OFF", hw_m2), ("M5-ON", hw_m5)]:
            if w_mod > 0:
                for tkr, wt in ls["weights_expanded"][k_mod].items():
                    w_blend[tkr] = w_blend.get(tkr, 0.0) + wt * w_mod
        active_wts = w_blend
    else:
        active_r = rets[mode]
        active_lbl = mode
        key_map = "M1-ON" if mode.startswith("M1-ON") else ("M1-PATCH" if mode.startswith("M1-PATCH") else ("M2-OFF" if mode.startswith("M2") else "M5-ON"))
        active_wts = ls["weights_expanded"][key_map]

    # --- Global Kill-Switch Banner ---
    st.markdown(f"### Live Regime & Kill-Switches *(Close: {ls['as_of']})*")
    k1, k2, k3, k4, k5 = st.columns(5)
    liq_txt = f"{ls['liq_4w']:+.1f}B" if not np.isnan(ls["liq_4w"]) else "N/A"
    k1.metric("Anti-QE Gate (<+$75B)", "PASS" if ls["anti_qe"] else "BLOCKED (QE)", f"4W Net Liq: {liq_txt}")
    k2.metric("v4.2 Structural Gate", "ARMED" if ls["v42_armed"] else "STANDBY", f"Score: {ls['v42_pct']:.1f}% | QQQ Dial: {ls['qqq_dial']*100:.0f}%")
    k3.metric("Spot VIX / Regime", f"{ls['vix']:.2f}", f"VIX/VIX3M: {ls['vix_ratio']:.2f} | VRP: {ls['vrp']:+.1f}")
    k4.metric("Plumbing Veto", "VETO ACTIVE" if ls["plumb_veto"] else "CLEAR", "TLT & HYG <= -1% check")
    k5.metric("3-Act State (M2-OFF)", f"ACT {ls['m2_act']}", "Early-Break" if ls["m2_act"] == 1 else ("Climax" if ls["m2_act"] == 2 else "Recovery"))

    m_act = eval_metrics(active_r, rf_d, start_dt)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"{active_lbl[:18]} CAGR", f"{m_act['CAGR%']:.2f}%")
    c2.metric("Sharpe Ratio", f"{m_act['Sharpe']:.2f}")
    c3.metric("Max Drawdown", f"{m_act['MaxDD%']:.2f}%")
    c4.metric("Calmar Ratio", f"{m_act['Calmar']:.2f}")
    c5.metric("Annualized Vol", f"{m_act['Vol%']:.2f}%")

    t1, t2, t3, t4 = st.tabs([
        "1. 3-Account Order Tickets",
        "2. Options Desk & Collateral",
        "3. M5 Fault-Line & Relay Radar",
        "4. All-Model Backtest Audit",
    ])

    # ==========================================================================
    # TAB 1: 3-ACCOUNT ORDER TICKETS
    # ==========================================================================
    with t1:
        st.subheader("3-Account Tax-Smart Order Ticket Router")
        roth_pref = "GDX" if mode.startswith("M2") else "BIZD"
        df_tickets, a1_used, a1_cap = build_3account_tickets(
            active_wts, live_px, acct1_cap, acct2_roth, acct3_opt,
            tax_smart=tax_smart, roth_priority=roth_pref
        )
        if a1_used > a1_cap:
            st.error(f"Account 1 ETF demand (${a1_used:,.0f}) exceeds Account 1 balance (${a1_cap:,.0f}) by ${a1_used - a1_cap:,.0f}. Either reduce Account 3 cash or scale ETF weights down.")
        st.dataframe(df_tickets, use_container_width=True, hide_index=True)

        st.markdown("**9-Sleeve Raw Signal States (Row 5 Core):**")
        sig_cols = st.columns(9)
        for idx, slv in enumerate(["QQQ", "GLD", "ZROZ", "ANGL", "BIZD", "IJR", "REFL", "GDX", "SMH"]):
            val = ls["raw_sig"][slv]
            lbl = f"{val*100:.0f}% ON" if val > 0 else "OFF"
            sig_cols[idx].metric(slv, lbl)

    # ==========================================================================
    # TAB 2: OPTIONS DESK & ACCOUNT 3 COLLATERAL AUDIT
    # ==========================================================================
    with t2:
        st.subheader("Account 3 Live Options Signals & Collateral Adequacy")
        bp_mult = 0.97 if "T-Bills" in collat_type else 0.70
        acct3_bp = acct3_opt * bp_mult

        # Estimate required Account 3 peak funding based on active mode
        req_opt = (hw_m1 * 0.15 + hw_m2 * 0.12 + hw_m5 * 0.31) * total_cap / bp_mult
        o1, o2, o3 = st.columns(3)
        o1.metric("Account 3 Balance", f"${acct3_opt:,.0f}")
        o2.metric("Effective Buying Power", f"${acct3_bp:,.0f}", f"{bp_mult*100:.0f}% collateral factor")
        o3.metric("Recommended Min Acct 3", f"${req_opt:,.0f}", "ADEQUATE" if acct3_opt >= req_opt else f"SHORT ${req_opt - acct3_opt:,.0f}")

        st.divider()
        idx_tech = "XND (Sec. 1256)" if tax_smart else "XLK"
        idx_sp = "XSP / SPX (Sec. 1256)" if tax_smart else "SPY"
        bond_veh = "/ZN Futures Call (Sec. 1256)" if (tax_smart and has_futures) else "TLT 180-DTE Call"

        # 1. SMH Bear Call Spreads
        smh_d = ls["smh_diag"]
        smh_risk = (0.04 if ls["bear_spy"] else 0.02) * (hw_m1 + hw_m2) + (0.06 if ls["bear_spy"] else 0.03) * hw_m5
        smh_px = live_px.get("SMH", 0.0)
        if smh_d["fire_now"] and smh_risk > 0:
            st.success(f"**[ACTIVE] SMH 30-DTE Bear Call Spread:** Sell {smh_px*1.05:.1f} / Buy {smh_px*1.15:.1f} Calls | Max Risk: **${total_cap*smh_risk:,.0f}** ({smh_risk*100:.1f}%). Close at 50% profit or 7 DTE.")
        else:
            st.info(f"**SMH Bear Call Spread: STANDBY** | RSI(2)={smh_d['rsi2']:.1f} (>=80) | VRP={'PASS' if smh_d['vrp_ok'] else 'BLOCK'} | Contango={'PASS' if smh_d['contango_ok'] else 'BLOCK'} | ResetBlock={smh_d['reset_block']}")

        # 2. Act I VIX-Adaptive Puts & Bond Calls
        put_style = "Outright 90% Put (3.0x Hard Exit)" if ls["vix"] <= 22.0 else ("95/75 Put Spread (2.5x Hard Exit)" if ls["vix"] <= 28.0 else "VIX > 28 (NO NEW LONG VOL)")
        act1_fire = ls["v22_top_fire"] or (mode.startswith("M1-PATCH") and ls["early_brk_gated"]) or (mode.startswith("M2") and ls["early_brk_raw"])
        put_budget = total_cap * (0.015 * (hw_m1 + hw_m2) + 0.018 * hw_m5)
        if act1_fire and ls["vix"] <= 28.0:
            st.error(f"**[ACTIVE] Act I Crash Convexity ({put_style}):** Deploy **${put_budget:,.0f}** each into **{idx_tech}** Puts, **XLI/{idx_sp}** Puts, and **{bond_veh}** (105% strike). Hard Exit: VIX >= 42, target hit, Anti-QE OFF, or 30 DTE.")
        else:
            st.info(f"**Act I Puts & Bond Calls: STANDBY** | Structure if triggered: {put_style} | v2.2 Top={ls['v22_top_fire']} | Early-Break(Gated)={ls['early_brk_gated']}")

        # 3. Act II SPY/XSP Put Credit Spreads
        csp_risk = total_cap * (0.03 * hw_m1 + 0.06 * hw_m5)
        spy_px = live_px.get("SPY", 0.0)
        if ls["bot_vix_t1"] and (not ls["plumb_veto"]) and csp_risk > 0:
            st.success(f"**[ACTIVE] Act II {idx_sp} 30-DTE Put Credit Spread:** Sell ~{spy_px*0.95:.1f} / Buy ~{spy_px*0.85:.1f} (SPY-equiv) | Max Risk: **${csp_risk:,.0f}**. Exit at 50% profit or 7 DTE.")
        else:
            st.info(f"**Act II {idx_sp} Put Credit Spread: STANDBY** | Bot_VIX_T1={ls['bot_vix_t1']} | Plumbing Veto={'BLOCKED' if ls['plumb_veto'] else 'CLEAR'}")

        # 4. Cross-Asset Top_HighIBS
        st.markdown("**Cross-Asset `Top_HighIBS` Mean-Reversion Scanner** *(Execute via /MNQ, /M2K, /ZN if futures enabled)*")
        ibs_rows = []
        fut_map = {"TLT": "/ZN", "IWM": "/M2K", "QQQ": "/MNQ"}
        for tk, info in ls["ibs"].items():
            veh = fut_map[tk] if (tax_smart and has_futures) else f"{tk} Short / Put"
            ibs_rows.append({
                "Asset": tk,
                "Tax-Smart Vehicle": veh,
                "Signal": "ACTIVE SHORT" if info["active"] else "FLAT",
                "Below 200D": info["below_200"],
                "RSI(2) [>=90]": round(info["rsi2"], 1),
                "IBS [>=0.80]": round(info["ibs"], 2),
                "Target Notional ($)": round(total_cap * (info["target_notional_pct"] / 100.0) * (hw_m1 + hw_m5), 0),
            })
        st.dataframe(pd.DataFrame(ibs_rows), use_container_width=True, hide_index=True)

        # 5. Taxable Relay Tax-Escrow Calculator
        with st.expander("Taxable Act I Gain -> Tax-Escrow & Relay Calculator (35% CA + Fed Rule)"):
            realized_gain = st.number_input("Closed Taxable Act I Option Profit ($)", min_value=0, value=0, step=1000)
            escrow = realized_gain * 0.35
            net_after_tax = realized_gain - escrow
            relay_amt = net_after_tax * 0.50
            e1, e2, e3 = st.columns(3)
            e1.metric("Lock in T-Bill Tax Escrow (35%)", f"${escrow:,.0f}")
            e2.metric("Net After-Tax Profit", f"${net_after_tax:,.0f}")
            e3.metric("Max Safe Act III Relay (50% Net)", f"${relay_amt:,.0f}")

    # ==========================================================================
    # TAB 3: M5 FAULT-LINE SCANNER & ACT I -> ACT III RELAY RADAR
    # ==========================================================================
    with t3:
        st.subheader("M5-ON Fault-Line Dispersion Scanner (IGV, BIZD, HYG, XLK, XLI)")
        st.caption("Catches stagflationary dispersion breakdowns even if headline SPX remains above its 200-DMA (requires v4.2 >= 50% & Anti-QE).")
        fl_rows = []
        fl_wts = {"IGV": 0.022, "BIZD": 0.018, "HYG": 0.018, "XLK": 0.018, "XLI": 0.018}
        for tk, info in ls["fault_lines"].items():
            px_now = live_px.get(tk, np.nan)
            strike_pct = 0.90 if tk == "HYG" else 0.85
            budget = total_cap * fl_wts[tk] * max(hw_m5, 0.25 if mode.startswith("M5") else hw_m5)
            fl_rows.append({
                "Fault-Line Ticker": tk,
                "Trigger Status": "FIRE 180-DTE PUT" if (info["fire"] and ls["vix"] <= 28.0) else "WATCH",
                "Below 200-DMA": info["blw200"],
                "RSI(14)": round(info["rsi14"], 1),
                "Live Price": round(px_now, 2) if not np.isnan(px_now) else np.nan,
                f"Target Strike ({int(strike_pct*100)}%)": round(px_now * strike_pct, 1) if not np.isnan(px_now) else np.nan,
                "M5 Scaled Budget ($)": round(budget, 0),
            })
        st.dataframe(pd.DataFrame(fl_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Act I -> Act III LEAPS Relay Trigger (`Bot_AirPkt` + Plumbing Veto)")
        if ls["bot_airpkt"]:
            st.success("**RELAY ARMED (`Bot_AirPkt` ACTIVE & PLUMBING VETO CLEAR):** Monetize Act I puts, lock 35% into Tax Escrow, and roll 50% of net profits into 180-DTE 105% LEAPS calls (GDX/COPX/IJR in Roth or XSP/MRUT in Acct 3).")
        else:
            st.info(f"**RELAY STANDBY:** Waiting for SPY >= -10% off 52W high + Bot_VIX_T1 rollover + Plumbing Veto clear (Current VIX/VIX3M: {ls['vix_ratio']:.2f}, VRP: {ls['vrp']:+.1f}).")

    # ==========================================================================
    # TAB 4: FULL ALL-MODEL BACKTEST AUDIT (2008–PRESENT)
    # ==========================================================================
    with t4:
        st.subheader(f"All-Model Performance Comparison ({start_dt} to {ls['as_of']})")
        comp_dict = dict(rets)
        if mode.startswith("Hybrid"):
            comp_dict[active_lbl] = active_r
        df_audit = pd.DataFrame({k: eval_metrics(v, rf_d, start_dt) for k, v in comp_dict.items()}).T
        st.dataframe(df_audit.round(2), use_container_width=True)

        fig = go.Figure()
        for k, r_ser in comp_dict.items():
            eq = (1.0 + r_ser.loc[start_dt:]).cumprod()
            lw = 3.0 if k == active_lbl else 1.5
            dash = "dot" if k == "60/40 SPY/IEF" else "solid"
            fig.add_trace(go.Scatter(x=eq.index, y=eq, name=k, line=dict(width=lw, dash=dash)))
        fig.update_layout(title="Compounded Growth of $1 (Log Scale)", yaxis_type="log", height=430, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

        fig_dd = go.Figure()
        for k, r_ser in comp_dict.items():
            eq = (1.0 + r_ser.loc[start_dt:]).cumprod()
            dd = (eq / eq.cummax() - 1.0) * 100.0
            lw = 2.5 if k == active_lbl else 1.2
            fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=k, line=dict(width=lw)))
        fig_dd.update_layout(title="Underwater Drawdown (%)", height=320, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_dd, use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Systematic Portfolio & Crash Engine Suite", layout="wide")
    render_systematic_engine_tab()
