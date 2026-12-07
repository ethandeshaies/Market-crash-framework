import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Capitulation Engine", layout="wide")

# ==============================================================================
# HELPERS
# ==============================================================================
def to_naive_index(idx):
    dt = pd.to_datetime(idx, errors="coerce", utc=True)
    return dt.tz_convert("America/New_York").tz_localize(None)

def extract_series(df_or_s, col_name=None):
    if isinstance(df_or_s, pd.Series):
        s = df_or_s.dropna()
    elif col_name and col_name in df_or_s.columns:
        s = df_or_s[col_name]
        s = s.iloc[:, 0].dropna() if isinstance(s, pd.DataFrame) else s.dropna()
    else:
        s = df_or_s.iloc[:, 0].dropna()
    s = s.copy()
    s.index = to_naive_index(s.index)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s

def align_ffill(series, target_index, limit=None):
    if series is None or len(series) == 0:
        return pd.Series(np.nan, index=target_index)
    s = series.copy()
    s.index = to_naive_index(s.index)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    union_idx = target_index.union(s.index).sort_values()
    aligned = s.reindex(union_idx).ffill(limit=limit)
    return aligned.reindex(target_index)

def load_fred_csv(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True)
    s.columns = [series_id]
    s[series_id] = pd.to_numeric(s[series_id], errors="coerce")
    s.index = to_naive_index(s.index)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s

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
        if val and (i - last_idx) >= cooldown:
            out[i] = True
            last_idx = i
    return pd.Series(out, index=series.index)

def chk(flag, text):
    return f"- {'✅' if flag else '⬜'} {text}"

def render_signal_alert(active_alerts):
    """Prominent top-of-page alert banner whenever 1+ signals are firing."""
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

def render_binary_hero(title, verdict, confidence, band_label, action_text, meta_text, veto_msg=None):
    if veto_msg:
        bg, border, accent = "#3b1219", "#ef4444", "#fca5a5"
    elif verdict == "YES" and confidence >= 85:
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
# 1. LIVE & INTRADAY DATA LOADERS (2-min cache)
# ==============================================================================
@st.cache_data(ttl=120)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG", "TLT",
        "SPY", "SMH", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "TLT": "TLT", "SPY": "SPY", "SMH": "SMH",
        "IVE": "IVE", "IVW": "IVW"
    }
    for k, v in col_map.items():
        df[v] = extract_series(close_df, k).reindex(df.index) if k in close_df.columns else np.nan

    if "High" in raw and "^GSPC" in raw["High"].columns:
        df["SPX_H"] = extract_series(raw["High"], "^GSPC").reindex(df.index)
        df["SPX_L"] = extract_series(raw["Low"], "^GSPC").reindex(df.index)
    else:
        df["SPX_H"], df["SPX_L"] = df["SPX"], df["SPX"]

    if "High" in raw and "^VIX" in raw["High"].columns:
        df["VIX_H"] = extract_series(raw["High"], "^VIX").reindex(df.index)
    else:
        df["VIX_H"] = df["VIX"]

    if "Volume" in raw and "SPY" in raw["Volume"].columns:
        df["SPY_VOL"] = extract_series(raw["Volume"], "SPY").reindex(df.index)
    else:
        df["SPY_VOL"] = np.nan

    for sid, col in [
        ("BAMLH0A0HYM2", "HY_OAS"),
        ("DFII10", "DFII10"),
        ("DGS2", "DGS2"),
        ("DFF", "DFF"),
        ("WALCL", "WALCL"),
        ("WTREGEN", "TGA"),
        ("RRPONTSYD", "RRP"),
    ]:
        try:
            s = load_fred_csv(sid)[sid]
            df[col] = align_ffill(s, df.index)
        except Exception:
            df[col] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])

    # Net Fed Liquidity ($B): WALCL (M) - TGA (M) - RRP (B)
    df["Net_Liq_B"] = (df["WALCL"] / 1000.0) - (df["TGA"] / 1000.0) - df["RRP"].fillna(0.0)
    df["Liq_4w_B"]  = df["Net_Liq_B"].diff(20)

    # Price, MAs, ATR, Oscillators, CTA Proxy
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

    # Vol Surface & Plumbing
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

    # Internals & Factor Ratios
    df["SMH_SPY"]    = df["SMH"] / df["SPY"]
    df["SMH_SPY_20"] = df["SMH_SPY"].rolling(20).mean()
    df["IVE_IVW"]    = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"] = df["IVE_IVW"].rolling(20).mean()
    df["SPY_VOL_20"] = df["SPY_VOL"].rolling(20).mean()

    # Macro & Gold
    df["HY_SMA20"]    = df["HY_OAS"].rolling(20).mean()
    df["TIPS_SMA20"]  = df["DFII10"].rolling(20).mean()
    df["TIPS_SMA50"]  = df["DFII10"].rolling(50).mean()
    df["DGS2_SMA20"]  = df["DGS2"].rolling(20).mean()
    df["DXY_SMA20"]   = df["DXY"].rolling(20).mean()
    df["GSR"]         = df["GOLD"] / df["SILVER"]
    df["GSR_SMA5"]    = df["GSR"].rolling(5).mean()
    df["GDX_GLD"]     = df["GDX"] / df["GLD"]
    df["GDX_GLD_5"]   = df["GDX_GLD"].rolling(5).mean()
    df["GOLD_SMA200"] = df["GOLD"].rolling(200).mean()

    return df

@st.cache_data(ttl=120)
def load_intraday_tape():
    try:
        raw = yf.download(["^GSPC", "^VIX"], period="5d", interval="15m", auto_adjust=False, progress=False)
        if raw.empty or "Close" not in raw:
            return None
        spx_l = extract_series(raw["Low"], "^GSPC")
        spx_c = extract_series(raw["Close"], "^GSPC")
        vix_h = extract_series(raw["High"], "^VIX")
        vix_c = extract_series(raw["Close"], "^VIX")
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

# ==============================================================================
# 2. HISTORICAL SIGNAL BUILDER (24-hr cache)
# ==============================================================================
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX3M", "DX-Y.NYB", "SPY"],
        start="1990-01-01", auto_adjust=False, progress=False
    )

    spx_c = extract_series(raw_spx, "Close")
    h = pd.DataFrame(index=spx_c.index)
    h["SPX"]   = spx_c
    h["SPX_O"] = extract_series(raw_spx, "Open").reindex(h.index) if "Open" in raw_spx else spx_c
    h["SPX_H"] = extract_series(raw_spx, "High").reindex(h.index)
    h["SPX_L"] = extract_series(raw_spx, "Low").reindex(h.index)

    # Return Decomposition (for Weekday Anomalies tab)
    h["SPX_ret"]       = h["SPX"].pct_change() * 100.0
    h["SPX_overnight"] = (h["SPX_O"] / h["SPX"].shift(1) - 1.0) * 100.0
    h["SPX_intraday"]  = (h["SPX"] / h["SPX_O"].replace(0, np.nan) - 1.0) * 100.0

    # Monthly OpEx Week Flag
    is_opex_fri = (h.index.weekday == 4) & (h.index.day >= 15) & (h.index.day <= 21)
    opex_weeks = set(zip(h.index[is_opex_fri].isocalendar().year, h.index[is_opex_fri].isocalendar().week))
    iso = h.index.isocalendar()
    h["Is_OpEx_Week"] = [(y, w) in opex_weeks for y, w in zip(iso.year, iso.week)]

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [("^VIX", "VIX"), ("^VIX3M", "VIX3M"), ("DX-Y.NYB", "DXY"), ("SPY", "SPY")]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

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
        try:
            s = load_fred_csv(sid)[sid]
            h[col] = align_ffill(s, h.index, limit=15)
        except Exception:
            h[col] = np.nan

    # Net Fed Liquidity ($B)
    h["Net_Liq_B"] = (h["WALCL"] / 1000.0) - (h["TGA"] / 1000.0) - h["RRP"].fillna(0.0)
    h["Liq_4w_B"]  = h["Net_Liq_B"].diff(20)

    # Base Technicals, Oscillators & CTA Proxy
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
    h["MACD"], h["MACD_SIG"], h["MACD_H"] = calc_macd(h["SPX"])
    h["CTA_Z"] = calc_cta_zscore(h["SPX"])

    # Vol, Credit & Volume MAs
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

    # Shared Structural Helpers
    prior_trough   = h["SPX_L"].shift(3).rolling(15).min()
    recent_peak    = h["SPX_H"].rolling(3).max()
    true_rally     = (recent_peak / prior_trough - 1.0) >= 0.035

    rng15_hi       = h["SPX_H"].rolling(15).max()
    rng15_lo       = h["SPX_L"].rolling(15).min()
    pos_15d        = (h["SPX"] - rng15_lo) / (rng15_hi - rng15_lo).replace(0, np.nan)
    near_top_guard = (pos_15d >= 0.48) & (h["SPX"] >= h["SPX_H"].rolling(5).max() * 0.97) & (h["RSI14"] >= 45.0) & (h["RSI2"] >= 15.0)

    broke_2d_low   = h["SPX"] < h["SPX_L"].rolling(2).min().shift(1)
    broke_5d_low   = h["SPX"] < h["SPX"].shift(1).rolling(5).min()
    vix_up         = h["VIX"].isna() | (h["VIX"] > h["VIX"].shift(1))

    # TOP 1: 200-DMA KISS-AND-REJECT + ANTI-QE VETO (21d, PF 1.99)
    below_200_10d = (h["SPX"] < h["SMA200"]).shift(1).rolling(15).sum() >= 10
    ma200_weak    = (h["SMA200"] <= h["SMA200"].shift(20) * 1.005) | (h["SMA50"] < h["SMA200"])
    kiss_200_3d   = ((h["SPX_H"] >= h["SMA200"] * 0.985) & (h["SPX_H"] <= h["SMA200"] * 1.020)).rolling(3).max() > 0
    reject_200    = (h["SPX"] < h["SMA200"]) & (h["SPX"] < h["SPX"].shift(1)) & (broke_2d_low | (h["SPX"] < h["SMA5"]))
    anti_qe_ok    = h["Liq_4w_B"].isna() | (h["Liq_4w_B"] < 75.0)
    h["Sig_Top_200D"] = debounce(
        below_200_10d & ma200_weak & true_rally & kiss_200_3d & reject_200 & near_top_guard & vix_up & anti_qe_ok,
        15
    )

    # TOP 2: NET FED LIQUIDITY DRAIN TOP (10d, PF 2.67)
    in_bear_h    = h["SPX"] < h["SMA200"]
    bounce_20d_h = (h["SPX"] / h["SPX"].rolling(20).min() - 1.0) * 100.0
    bounced_10_h = (bounce_20d_h >= 3.0).rolling(10).max().fillna(0).astype(bool)
    f_liq_h      = h["Liq_4w_B"] <= -75.0
    arm_liq_h    = (bounced_10_h & f_liq_h).rolling(5).max().fillna(0).astype(bool)
    h["Sig_Top_LiqDrain"] = debounce(in_bear_h & arm_liq_h & broke_5d_low, 10)

    # TOP 3: BEAR-RALLY SQUEEZE TOP (21d, PF 1.58–38.92 inside bear regimes)
    h["Sig_Top_Squeeze"] = debounce(
        (h["RSI5"] >= 70.0) & (h["BB_Z"] >= 1.05) & (h["VIX_Z"] <= -0.70),
        21
    )

    # BOTTOM 1 & 2: 2-TIER VIX MICROSTRUCTURE EXHAUSTION (21d, T1 PF 5.82 / T2 PF 2.94)
    arm_vix_t1 = (h["VIX_Ratio"] >= 1.05) & (h["VRP"] >= 10.0)
    raw_vix_t1 = (arm_vix_t1 & (h["VIX_WICK"] <= -5.0)) | (
        arm_vix_t1.rolling(5).max().fillna(0).astype(bool) & (h["VIX_CHG"] < 0)
    )
    h["Sig_VIX_Bottom_T1"] = debounce(raw_vix_t1, 21)

    arm_vix_t2 = (h["VIX_Ratio"] >= 1.01) & (h["VRP"] >= 6.0)
    raw_vix_t2 = (arm_vix_t2 & (h["VIX_WICK"] <= -3.0)) | (
        arm_vix_t2.rolling(5).max().fillna(0).astype(bool) & (h["VIX_CHG"] < 0)
    )
    h["Sig_VIX_Bottom_T2"] = debounce(raw_vix_t2, 21)

    # BOTTOM 3: FLOW & VOL TACTICAL BOUNCE (5-DMA Exit)
    dd_252      = h["SPX"] / h["SPX"].rolling(252, min_periods=20).max() - 1.0
    deep_stress = (dd_252 <= -0.10) | (h["VIX"] > 28.0)
    rsi2_ext    = ((h["RSI2"] < 5.0) & (h["RSI2"].shift(1) < 10.0)) | (h["RSI2"] < 2.5)
    atr_stretch = (h["SMA20"] - h["SPX"]) >= (2.0 * h["ATR14"])
    flow_vol_ok = (
        (h["CTA_Z"] <= -1.75) |
        (h["VIX"] > h["VIX_BB_UP"]) |
        (h["VIX"] >= 35.0) |
        (h["SPY_VOL"] >= 1.5 * h["SPY_VOL_20"]) |
        h["VIX"].isna()
    )
    h["Sig_Flow_Bounce"] = debounce(deep_stress & rsi2_ext & atr_stretch & flow_vol_ok, 10)

    # BOTTOM 4: ADAPTIVE SHOCK-MATCHED GENERATIONAL BOTTOM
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

    # Forward Performance Metrics
    h["Fwd_5DMA_Ret"]  = calc_5dma_exit_returns(h["SPX"], h["SMA5"], max_hold=15)
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1.0) * 100.0
    h["Fwd_60d_Ret"]   = (h["SPX"].shift(-60) / h["SPX"] - 1.0) * 100.0
    return h

# ==============================================================================
# 3. SIDEBAR: REGIME CONTROL & SCENARIO SIMULATOR
# ==============================================================================
st.sidebar.title("Engine Controls")
if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.checkbox(
    "Bear Regime Mode (Arm Squeeze Tops)",
    value=False,
    key="bear_mode",
    help="Enable when your external regime model confirms a secular bear market. Arms the RSI(5) + BB_Z + VIX_Z Bear-Rally Squeeze Top."
)
st.sidebar.markdown("---")
st.sidebar.subheader("Scenario Simulator")
st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Live feeds auto-refresh every 2 minutes.")

# ==============================================================================
# 4. AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df = load_live_data().copy()
    hist_df = load_historical_signals()
    tape = load_intraday_tape()

    if len(df) < 65:
        st.error("Unable to load sufficient market history from Yahoo Finance. Click Refresh Now to retry.")
        return

    bear_mode   = st.session_state.get("bear_mode", False)
    sim_on      = st.session_state.get("sim_on", False)
    sim_spx_pct = st.session_state.get("sim_spx_pct", 0.0)
    sim_vix_val = st.session_state.get("sim_vix_val", float(df["VIX"].iloc[-1]))

    last = df.iloc[-1].copy()
    prev = df.iloc[-2].copy()
    if sim_on:
        last["SPX"]       = last["SPX"] * (1.0 + sim_spx_pct / 100.0)
        last["SPX_H"]     = max(last["SPX_H"], last["SPX"])
        last["SPX_L"]     = min(last["SPX_L"], last["SPX"])
        last["BB_Z"]      = (last["SPX"] - last["SMA20"]) / last["STD20"] if last["STD20"] > 0 else 0.0
        last["VIX"]       = sim_vix_val
        last["VIX_H"]     = max(last["VIX_H"], sim_vix_val)
        last["VIX_CHG"]   = sim_vix_val - prev["VIX"]
        last["VIX_Z"]     = (last["VIX"] - last["VIX_SMA20"]) / last["VIX_STD20"] if last["VIX_STD20"] > 0 else 0.0
        last["VIX_WICK"]  = (last["VIX"] / last["VIX_H"] - 1.0) * 100.0 if last["VIX_H"] > 0 else 0.0
        last["VRP"]       = last["VIX"] - last["RV20"]
        v3m_base          = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else sim_vix_val * 0.78
        last["VIX_Ratio"] = last["VIX"] / max(v3m_base, sim_vix_val * 0.78)
        last["RSI14"]     = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5.0, 95.0)
        last["RSI5"]      = np.clip(last["RSI5"] + sim_spx_pct * 4.5, 2.0, 98.0)
        last["RSI2"]      = np.clip(last["RSI2"] + sim_spx_pct * 8.0, 1.0, 99.0)

    # --- MACRO REGIME & SHOCK CLASSIFICATION ---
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

    # --- LIVE ENGINE EVALUATIONS ---
    liq_4w_val  = float(last["Liq_4w_B"]) if pd.notna(last["Liq_4w_B"]) else np.nan
    anti_qe_l   = bool(pd.isna(liq_4w_val) or (liq_4w_val < 75.0))
    liq_drain_l = bool(pd.notna(liq_4w_val) and (liq_4w_val <= -75.0))
    liq_str     = f"{liq_4w_val:+,.0f}B" if pd.notna(liq_4w_val) else "N/A"

    prior_tr    = df["SPX_L"].iloc[-18:-3].min()
    recent_pk   = max(df["SPX_H"].tail(3).max(), last["SPX_H"])
    true_ral_l  = (recent_pk / prior_tr - 1.0) >= 0.035
    rng15_hi    = max(df["SPX_H"].tail(15).max(), last["SPX_H"])
    rng15_lo    = min(df["SPX_L"].tail(15).min(), last["SPX_L"])
    pos_15d_l   = (last["SPX"] - rng15_lo) / (rng15_hi - rng15_lo) if rng15_hi > rng15_lo else 0.5
    near_top_l  = (pos_15d_l >= 0.48) and (last["SPX"] >= df["SPX_H"].tail(5).max() * 0.97) and (last["RSI14"] >= 45.0) and (last["RSI2"] >= 15.0)
    broke_2d_l  = last["SPX"] < df["SPX_L"].iloc[-3:-1].min()
    broke_5d_l  = last["SPX"] < df["SPX"].iloc[-6:-1].min()
    vix_up_l    = last["VIX"] > prev["VIX"]

    # TOP 1: 200-DMA Kiss & Reject + Anti-QE
    blw_200_10   = int((df["SPX"].iloc[-16:-1] < df["SMA200"].iloc[-16:-1]).sum()) >= 10
    ma200_wk     = (last["SMA200"] <= df["SMA200"].iloc[-21] * 1.005) or (last["SMA50"] < last["SMA200"])
    kiss_200_l   = bool(((df["SPX_H"].tail(3) >= df["SMA200"].tail(3) * 0.985) & (df["SPX_H"].tail(3) <= df["SMA200"].tail(3) * 1.020)).any())
    rej_200_l    = (last["SPX"] < last["SMA200"]) and (last["SPX"] < prev["SPX"]) and (broke_2d_l or last["SPX"] < last["SMA5"])
    top_200_trig = bool(blw_200_10 and ma200_wk and true_ral_l and kiss_200_l and rej_200_l and near_top_l and vix_up_l and anti_qe_l)

    # TOP 2: Net Fed Liquidity Drain (10d)
    in_bear_l    = bool(last["SPX"] < last["SMA200"])
    bounce_20_s  = (df["SPX"] / df["SPX"].rolling(20).min() - 1.0) * 100.0
    arm_liq_l    = bool(((bounce_20_s.rolling(10).max() >= 3.0) & (df["Liq_4w_B"] <= -75.0)).tail(5).any())
    top_liq_trig = bool(in_bear_l and arm_liq_l and broke_5d_l)

    # TOP 3: Bear-Rally Squeeze Top (Armed by Sidebar Bear Regime Mode)
    sqz_raw_l    = bool((last["RSI5"] >= 70.0) and (last["BB_Z"] >= 1.05) and (last["VIX_Z"] <= -0.70))
    top_sqz_trig = bool(bear_mode and sqz_raw_l)

    # BOTTOM 1 & 2: 2-Tier VIX Exhaustion
    vrp_val      = float(last["VRP"]) if pd.notna(last["VRP"]) else np.nan
    vix_wick_val = float(last["VIX_WICK"]) if pd.notna(last["VIX_WICK"]) else 0.0
    vix_red_l    = bool(last["VIX"] < prev["VIX"])

    arm_t1_hist  = ((df["VIX_Ratio"].tail(5) >= 1.05) & (df["VRP"].tail(5) >= 10.0)).any()
    arm_t1_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.05) and (vrp_val >= 10.0))
    vix_t1_trig  = bool((arm_t1_now and (vix_wick_val <= -5.0)) or ((arm_t1_hist or arm_t1_now) and vix_red_l))

    arm_t2_hist  = ((df["VIX_Ratio"].tail(5) >= 1.01) & (df["VRP"].tail(5) >= 6.0)).any()
    arm_t2_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.01) and (vrp_val >= 6.0))
    vix_t2_trig  = bool((arm_t2_now and (vix_wick_val <= -3.0)) or ((arm_t2_hist or arm_t2_now) and vix_red_l))

    # BOTTOM 3: Flow & Vol Bounce
    dd_peak_l     = (last["SPX"] / df["SPX"].tail(252).max() - 1.0) * 100.0
    stress_l      = (dd_peak_l <= -10.0) or (last["VIX"] > 28.0)
    rsi2_ext_l    = ((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5)
    atr_str_l     = (last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"])
    cta_z_val     = float(last["CTA_Z"]) if pd.notna(last["CTA_Z"]) else 0.0
    flow_ok_l     = bool((cta_z_val <= -1.75) or (last["VIX"] > last["VIX_BB_UP"]) or (last["VIX"] >= 35.0) or (last["SPY_VOL"] >= 1.5 * last["SPY_VOL_20"]))
    flow_bnc_trig = bool(stress_l and rsi2_ext_l and atr_str_l and flow_ok_l)

    # BOTTOM 4: Adaptive Generational Bottom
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
            (25 if air_pocket_hit else 0) +
            (20 if vix9d_hit else 0) +
            (15 if vvix_hit else 0) +
            (10 if rv_sat_hit else 0) +
            (15 if tape_div_hit else 0) +
            (15 if tape_fade_hit else 0)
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
            "side": "SHORT", "color": "#ef4444",
            "title": "🔴 200-DMA REJECTION (+Anti-QE)",
            "horizon": "21d Short | 66.7% Win | 1.99 PF",
            "detail": f"Rejected under 200-DMA ({last['SMA200']:,.1f}) with Net Liq 4w Δ {liq_str}. 2x ATR Stop: {stop_short}"
        })
    if top_liq_trig:
        active_alerts.append({
            "side": "SHORT", "color": "#f97316",
            "title": "🟠 FED LIQUIDITY DRAIN TOP",
            "horizon": "10d Short | 68.8% Win | 2.67 PF",
            "detail": f"Net Fed
