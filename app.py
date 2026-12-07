import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro Cycle & Capitulation Engine", layout="wide")

# Liquid S&P 100 Constituents Spanning All 11 Sectors (Synthetic Breadth)
SP100_TICKERS = [
    # Tech
    "AAPL", "MSFT", "ORCL", "CSCO", "INTC", "IBM", "QCOM", "TXN", "ADBE", "AMAT", "HPQ", "ADI",
    # Financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "USB", "BK", "AIG", "TRV", "SCHW", "COF", "PNC",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABT", "LLY", "BMY", "AMGN", "UNH", "MDT", "TMO", "CVS", "CI",
    # Consumer Discretionary
    "HD", "MCD", "NKE", "LOW", "F", "TGT", "SBUX", "TJX", "AMZN",
    # Consumer Staples
    "PG", "KO", "PEP", "WMT", "COST", "CL", "MO", "KMB", "GIS",
    # Industrials
    "GE", "CAT", "BA", "HON", "UNP", "MMM", "LMT", "RTX", "DE", "FDX", "EMR",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "OXY",
    # Utilities, Comm & Materials
    "NEE", "DUK", "SO", "T", "VZ", "DIS", "CMCSA", "APD", "NEM", "FCX"
]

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
# 1. SYNTHETIC S&P 100 BREADTH ENGINE (24-hr cache)
# ==============================================================================
@st.cache_data(ttl=86400)
def load_synthetic_breadth():
    try:
        raw = yf.download(SP100_TICKERS, start="1999-01-01", auto_adjust=False, progress=False, threads=True)
        if raw.empty or "Close" not in raw:
            return pd.DataFrame()
        closes = raw["Close"].copy()
        closes.index = to_naive_index(closes.index)
        closes = closes[closes.index.notna()]
        closes = closes[~closes.index.duplicated(keep="last")].sort_index()

        if "Volume" in raw:
            vols = raw["Volume"].copy()
            vols.index = to_naive_index(vols.index)
            vols = vols[vols.index.notna()]
            vols = vols[~vols.index.duplicated(keep="last")].sort_index()
            vols = vols.reindex_like(closes)
        else:
            vols = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)

        valid_cnt = closes.notna().sum(axis=1)
        mask_ok = valid_cnt >= 30

        sma20 = closes.rolling(20, min_periods=15).mean()
        sma50 = closes.rolling(50, min_periods=35).mean()
        low252 = closes.rolling(252, min_periods=180).min()

        pct_above_20 = ((closes > sma20).sum(axis=1) / valid_cnt.replace(0, np.nan)) * 100.0
        pct_above_50 = ((closes > sma50).sum(axis=1) / valid_cnt.replace(0, np.nan)) * 100.0
        pct_new_52w_low = ((closes <= low252 * 1.005).sum(axis=1) / valid_cnt.replace(0, np.nan)) * 100.0

        up_mask = closes.diff() > 0
        dn_mask = closes.diff() < 0
        up_vol = vols.where(up_mask, 0.0).sum(axis=1)
        dn_vol = vols.where(dn_mask, 0.0).sum(axis=1)
        tot_vol = (up_vol + dn_vol).replace(0, np.nan)
        up_vol_pct = (up_vol / tot_vol) * 100.0

        return pd.DataFrame({
            "Pct_Above_20D": pct_above_20.where(mask_ok),
            "Pct_Above_50D": pct_above_50.where(mask_ok),
            "Pct_New_52W_Low": pct_new_52w_low.where(mask_ok),
            "Up_Vol_Pct": up_vol_pct.where(mask_ok),
        })
    except Exception:
        return pd.DataFrame()

# ==============================================================================
# 2. LIVE & INTRADAY DATA LOADERS (2-min cache)
# ==============================================================================
@st.cache_data(ttl=120)
def load_live_data():
    tickers = [
        "^GSPC", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE",
        "DX-Y.NYB", "GC=F", "SI=F", "GDX", "GLD", "HYG", "TLT",
        "SPY", "RSP", "SMH", "IWM", "XLY", "XLP", "XLI", "XLU", "IVE", "IVW"
    ]
    raw = yf.download(tickers, period="2y", auto_adjust=False, progress=False)
    close_df = raw["Close"] if "Close" in raw else raw

    spx_c = extract_series(close_df, "^GSPC")
    df = pd.DataFrame(index=spx_c.index)
    col_map = {
        "^GSPC": "SPX", "^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D",
        "^VVIX": "VVIX", "^MOVE": "MOVE", "DX-Y.NYB": "DXY",
        "GC=F": "GOLD", "SI=F": "SILVER", "GDX": "GDX", "GLD": "GLD",
        "HYG": "HYG", "TLT": "TLT", "SPY": "SPY", "RSP": "RSP", "SMH": "SMH", "IWM": "IWM",
        "XLY": "XLY", "XLP": "XLP", "XLI": "XLI", "XLU": "XLU", "IVE": "IVE", "IVW": "IVW"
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
    ]:
        try:
            s = load_fred_csv(sid)[sid]
            df[col] = align_ffill(s, df.index)
        except Exception:
            df[col] = np.nan

    df = df.ffill().dropna(subset=["SPX", "VIX"])

    # Price, MAs, ATR, Oscillators, CTA Proxy
    df["SMA5"]   = df["SPX"].rolling(5).mean()
    df["SMA10"]  = df["SPX"].rolling(10).mean()
    df["SMA20"]  = df["SPX"].rolling(20).mean()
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
    df["VIX_BB_UP"]   = df["VIX_SMA20"] + 2 * df["VIX_STD20"]
    df["VIX_BB_DN"]   = df["VIX_SMA20"] - 2 * df["VIX_STD20"]
    df["TLT_CHG"]     = df["TLT"].pct_change() * 100.0
    df["HYG_CHG"]     = df["HYG"].pct_change() * 100.0
    df["GOLD_CHG"]    = df["GOLD"].pct_change() * 100.0
    df["DXY_CHG"]     = df["DXY"].pct_change() * 100.0
    df["TIPS_CHG_BP"] = df["DFII10"].diff() * 100.0

    # Internals & Factor Ratios
    df["RSP_SPY"]    = df["RSP"] / df["SPY"]
    df["RSP_SPY_20"] = df["RSP_SPY"].rolling(20).mean()
    df["XLY_XLP"]    = df["XLY"] / df["XLP"]
    df["XLY_XLP_20"] = df["XLY_XLP"].rolling(20).mean()
    df["IWM_SPY"]    = df["IWM"] / df["SPY"]
    df["IWM_SPY_20"] = df["IWM_SPY"].rolling(20).mean()
    df["SMH_SPY"]    = df["SMH"] / df["SPY"]
    df["SMH_SPY_20"] = df["SMH_SPY"].rolling(20).mean()
    df["IVE_IVW"]    = df["IVE"] / df["IVW"]
    df["IVE_IVW_20"] = df["IVE_IVW"].rolling(20).mean()
    df["SPY_VOL_5"]  = df["SPY_VOL"].rolling(5).mean()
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
# 3. HISTORICAL SIGNAL BUILDER (24-hr cache)
# ==============================================================================
@st.cache_data(ttl=86400)
def load_historical_signals():
    raw_spx = yf.download("^GSPC", start="1929-01-01", auto_adjust=False, progress=False)
    raw_mod = yf.download(
        ["^VIX", "^VIX3M", "^VIX9D", "DX-Y.NYB", "SPY", "RSP", "SMH", "XLY", "XLP"],
        start="1990-01-01", auto_adjust=False, progress=False
    )
    bdf = load_synthetic_breadth()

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

    # Monthly OpEx Week Flag (Safe against Index .between() error)
    is_opex_fri = (h.index.weekday == 4) & (h.index.day >= 15) & (h.index.day <= 21)
    opex_weeks = set(zip(h.index[is_opex_fri].isocalendar().year, h.index[is_opex_fri].isocalendar().week))
    iso = h.index.isocalendar()
    h["Is_OpEx_Week"] = [(y, w) in opex_weeks for y, w in zip(iso.year, iso.week)]

    mod_close = raw_mod["Close"] if "Close" in raw_mod else raw_mod
    for tk, col in [
        ("^VIX", "VIX"), ("^VIX3M", "VIX3M"), ("^VIX9D", "VIX9D"),
        ("DX-Y.NYB", "DXY"), ("SPY", "SPY"), ("RSP", "RSP"),
        ("SMH", "SMH"), ("XLY", "XLY"), ("XLP", "XLP")
    ]:
        h[col] = extract_series(mod_close, tk).reindex(h.index) if tk in mod_close.columns else np.nan

    if "High" in raw_mod and "^VIX" in raw_mod["High"].columns:
        h["VIX_H"] = extract_series(raw_mod["High"], "^VIX").reindex(h.index)
    else:
        h["VIX_H"] = h["VIX"]

    if "Volume" in raw_mod and "SPY" in raw_mod["Volume"].columns:
        h["SPY_VOL"] = extract_series(raw_mod["Volume"], "SPY").reindex(h.index)
    else:
        h["SPY_VOL"] = np.nan

    for sid, col in [("BAMLH0A0HYM2", "HY_OAS"), ("DGS2", "DGS2")]:
        try:
            s = load_fred_csv(sid)[sid]
            h[col] = align_ffill(s, h.index, limit=5)
        except Exception:
            h[col] = np.nan

    if not bdf.empty:
        for c in bdf.columns:
            h[c] = align_ffill(bdf[c], h.index, limit=2)
    else:
        for c in ["Pct_Above_20D", "Pct_Above_50D", "Pct_New_52W_Low", "Up_Vol_Pct"]:
            h[c] = np.nan

    # Base Technicals, Oscillators & CTA Proxy
    h["SMA5"]   = h["SPX"].rolling(5).mean()
    h["SMA10"]  = h["SPX"].rolling(10).mean()
    h["SMA20"]  = h["SPX"].rolling(20).mean()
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
    h["RSI2"]  = calc_rsi(h["SPX"], 2)
    h["MACD"], h["MACD_SIG"], h["MACD_H"] = calc_macd(h["SPX"])
    h["CTA_Z"] = calc_cta_zscore(h["SPX"])

    # Vol, Credit, Breadth & Factor MAs
    h["VIX_Ratio"]   = h["VIX"] / h["VIX3M"]
    h["VIX9D_Ratio"] = h["VIX9D"] / h["VIX"]
    h["VIX_CHG"]     = h["VIX"].diff()
    h["VIX_WICK"]    = (h["VIX"] / h["VIX_H"].replace(0, np.nan) - 1.0) * 100.0
    h["VIX_SMA5"]    = h["VIX"].rolling(5).mean()
    h["VIX_SMA20"]   = h["VIX"].rolling(20).mean()
    h["VIX_STD20"]   = h["VIX"].rolling(20).std()
    h["VIX_BB_UP"]   = h["VIX_SMA20"] + 2 * h["VIX_STD20"]
    h["VIX_BB_DN"]   = h["VIX_SMA20"] - 2 * h["VIX_STD20"]

    h["HY_SMA20"]    = h["HY_OAS"].rolling(20).mean()
    h["DXY_SMA20"]   = h["DXY"].rolling(20).mean()
    h["DGS2_SMA20"]  = h["DGS2"].rolling(20).mean()
    h["RSP_SPY"]     = h["RSP"] / h["SPY"]
    h["RSP_SPY_20"]  = h["RSP_SPY"].rolling(20).mean()
    h["SMH_SPY"]     = h["SMH"] / h["SPY"]
    h["SMH_SPY_20"]  = h["SMH_SPY"].rolling(20).mean()
    h["XLY_XLP"]     = h["XLY"] / h["XLP"]
    h["XLY_XLP_20"]  = h["XLY_XLP"].rolling(20).mean()
    h["SPY_VOL_5"]   = h["SPY_VOL"].rolling(5).mean()
    h["SPY_VOL_20"]  = h["SPY_VOL"].rolling(20).mean()

    # Shared Structural Helpers
    prior_trough   = h["SPX_L"].shift(3).rolling(15).min()
    recent_peak    = h["SPX_H"].rolling(3).max()
    true_rally     = (recent_peak / prior_trough - 1.0) >= 0.035

    rng15_hi       = h["SPX_H"].rolling(15).max()
    rng15_lo       = h["SPX_L"].rolling(15).min()
    pos_15d        = (h["SPX"] - rng15_lo) / (rng15_hi - rng15_lo).replace(0, np.nan)
    near_top_guard = (pos_15d >= 0.48) & (h["SPX"] >= h["SPX_H"].rolling(5).max() * 0.97) & (h["RSI14"] >= 45.0) & (h["RSI2"] >= 15.0)

    broke_2d_low   = h["SPX"] < h["SPX_L"].rolling(2).min().shift(1)
    broke_3d_low   = h["SPX"] < h["SPX_L"].rolling(3).min().shift(1)
    vix_up         = h["VIX"].isna() | (h["VIX"] > h["VIX"].shift(1))

    # ENGINE 1A: TIER-1 200-DMA KISS-AND-REJECT
    below_200_10d = (h["SPX"] < h["SMA200"]).shift(1).rolling(15).sum() >= 10
    ma200_weak    = (h["SMA200"] <= h["SMA200"].shift(20) * 1.005) | (h["SMA50"] < h["SMA200"])
    kiss_200_3d   = ((h["SPX_H"] >= h["SMA200"] * 0.985) & (h["SPX_H"] <= h["SMA200"] * 1.020)).rolling(3).max() > 0
    reject_200    = (h["SPX"] < h["SMA200"]) & (h["SPX"] < h["SPX"].shift(1)) & (broke_2d_low | (h["SPX"] < h["SMA5"]))
    h["Sig_Top_200D"] = debounce(below_200_10d & ma200_weak & true_rally & kiss_200_3d & reject_200 & near_top_guard & vix_up, 15)

    # ENGINE 1B: MACRO CONFLUENCE RALLY TOP
    bear_regime   = (h["SPX"] < h["SMA200"]) | (h["SMA50"] < h["SMA200"])
    ma_declining  = (h["SMA200"] < h["SMA200"].shift(20)) | (h["SMA50"] < h["SMA50"].shift(10))
    tag_50_200    = (
        ((h["SPX_H"] - h["SMA50"]).abs() <= 1.5 * h["ATR14"]) |
        ((h["SPX_H"] - h["SMA200"]).abs() <= 1.5 * h["ATR14"])
    ).rolling(3).max() > 0

    f_cred  = h["HY_OAS"] > h["HY_SMA20"]
    f_br    = (h["RSP_SPY"] < h["RSP_SPY_20"]) | (h["XLY_XLP"] < h["XLY_XLP_20"])
    f_smh   = h["SMH_SPY"] < h["SMH_SPY_20"]
    f_vol   = h["SPY_VOL_5"] < h["SPY_VOL_20"]
    vix_crush_retest = (h["VIX"] / h["VIX"].rolling(10).max()) <= 0.68
    f_vix   = ((h["VIX"] <= h["VIX_BB_DN"]) | (h["VIX"] < h["VIX_SMA20"] * 0.85) | (h["VIX9D_Ratio"] < 0.85) | vix_crush_retest).rolling(4).max() > 0

    def calc_10pt(pairs):
        num = pd.Series(0.0, index=h.index)
        den = pd.Series(0.0, index=h.index)
        for cond, avail, wt in pairs:
            num += cond.fillna(False).astype(float) * wt
            den += avail.astype(float) * wt
        return np.where(den >= 4.0, (num / den) * 10.0, np.nan)

    h["Top_Conf_Score"] = calc_10pt([
        (f_cred, h["HY_OAS"].notna(), 2.0),
        (f_br,   h["RSP_SPY"].notna() | h["XLY_XLP"].notna(), 2.0),
        (f_smh,  h["SMH_SPY"].notna(), 2.0),
        (f_vol,  h["SPY_VOL_20"].notna(), 2.0),
        (f_vix,  h["VIX"].notna(), 2.0),
    ])
    h["Sig_Top_Confluence"] = debounce(
        bear_regime & ma_declining & tag_50_200 & true_rally & near_top_guard &
        (h["Top_Conf_Score"] >= 7.5) & (broke_3d_low | (broke_2d_low & (h["VIX"] > h["VIX_SMA5"]))) & vix_up,
        12
    )

    # ENGINE 2: FLOW & VOL TACTICAL BOUNCE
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

    # ENGINE 2B: 2-TIER VIX MICROSTRUCTURE EXHAUSTION BOTTOMS (HYBRID PEAK FADE)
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

    # ENGINE 3: SYNTHETIC S&P 100 BREADTH & VOLUME THRUST
    has_br       = h["Pct_Above_50D"].notna()
    br_wash_6d   = (h["Pct_Above_50D"] < 12.0).rolling(6).max() > 0
    vix_inv_cool = ((h["VIX_Ratio"] >= 1.0).rolling(10).max() > 0) & (h["VIX_Ratio"] < 1.0)
    vix_bb_cool  = ((h["VIX"] > h["VIX_BB_UP"]).rolling(6).max() > 0) & (h["VIX"] <= h["VIX_BB_UP"])
    reclaim_5d   = (h["SPX"] > h["SMA5"]) & (h["SPX"].shift(1) <= h["SMA5"].shift(1))
    combo_a      = has_br & br_wash_6d & (vix_inv_cool | vix_bb_cool) & reclaim_5d

    down_90_10d  = (h["Up_Vol_Pct"] <= 10.0).shift(1).rolling(10).max() > 0
    up_90_day    = h["Up_Vol_Pct"] >= 88.0
    br_thrust_20 = ((h["Pct_Above_20D"] < 15.0).shift(1).rolling(15).max() > 0) & (h["Pct_Above_20D"] >= 65.0)
    combo_b      = has_br & ((down_90_10d & up_90_day) | br_thrust_20)
    h["Sig_Breadth_Thrust"] = debounce(combo_a | combo_b, 15)

    # ENGINE 4: ADAPTIVE SHOCK-MATCHED GENERATIONAL BOTTOM
    has_macro   = h["HY_OAS"].notna() & h["DXY"].notna()
    was_bear_45 = ((dd_252 <= -0.15) | (h["VIX"] > 30.0)).rolling(45).max() > 0
    spx_retest  = (h["SPX"] <= h["SPX"].rolling(60).min().shift(1) * 1.02).rolling(15).max() > 0
    vix_div     = (h["VIX"] < h["VIX"].rolling(60).max() * 0.90) & (h["VIX"].rolling(60).max() >= 25.0)

    lows_improv = (
        h["Pct_New_52W_Low"].notna() &
        (h["Pct_New_52W_Low"].rolling(60).max() >= 15.0) &
        (h["Pct_New_52W_Low"].rolling(10).max() < h["Pct_New_52W_Low"].rolling(60).max() * 0.75)
    )
    rsi_div      = h["RSI14"] > (h["RSI14"].rolling(60).min() + 4.0)
    internal_div = lows_improv | rsi_div

    is_credit_shock = h["HY_OAS"].rolling(45).max() >= 6.5
    credit_peaking  = (h["HY_OAS"] < h["HY_SMA20"]) & (h["HY_OAS"] <= h["HY_OAS"].rolling(45).max() * 0.92)
    rate_peaking    = (
        ((h["DXY"] < h["DXY_SMA20"]) & (h["DXY"] <= h["DXY"].rolling(35).max() * 0.985)) |
        ((h["DGS2"] < h["DGS2_SMA20"]) & (h["DGS2"] <= h["DGS2"].rolling(35).max() - 0.20))
    )
    master_peak = pd.Series(np.where(is_credit_shock.fillna(False), credit_peaking.fillna(False), rate_peaking.fillna(False)), index=h.index)
    price_turn  = (h["SPX"] > h["SMA10"]) & (h["SPX"] > h["SPX"].shift(1))

    h["Sig_Gen_Bottom"] = debounce(has_macro & was_bear_45 & spx_retest & vix_div & internal_div & master_peak & price_turn, 30)

    # Forward Performance Metrics Across Horizons
    h["Fwd_5DMA_Ret"]  = calc_5dma_exit_returns(h["SPX"], h["SMA5"], max_hold=15)
    h["MFE_10d_Long"]  = (h["SPX_H"].rolling(10).max().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["MFE_10d_Short"] = (h["SPX_L"].rolling(10).min().shift(-10) / h["SPX"] - 1.0) * 100.0
    h["Fwd_20d_Ret"]   = (h["SPX"].shift(-20) / h["SPX"] - 1.0) * 100.0
    h["Fwd_60d_Ret"]   = (h["SPX"].shift(-60) / h["SPX"] - 1.0) * 100.0
    return h

# ==============================================================================
# 4. SIDEBAR: SCENARIO SIMULATOR
# ==============================================================================
st.sidebar.title("Scenario Simulator")
if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.checkbox("Enable What-If Simulator", value=False, key="sim_on")
sim_enabled = st.session_state["sim_on"]
st.sidebar.slider("Simulated SPX Move (%)", -15.0, 15.0, 0.0, 0.5, disabled=not sim_enabled, key="sim_spx_pct")
st.sidebar.slider("Simulated Spot VIX", 10.0, 85.0, 22.0, 0.5, disabled=not sim_enabled, key="sim_vix_val")
st.sidebar.caption("Live feeds auto-refresh every 2 minutes.")

# ==============================================================================
# 5. AUTO-REFRESHING LIVE DASHBOARD FRAGMENT
# ==============================================================================
@st.fragment(run_every="2m")
def render_dashboard():
    df = load_live_data().copy()
    hist_df = load_historical_signals()
    bdf = load_synthetic_breadth()
    tape = load_intraday_tape()

    if len(df) < 65:
        st.error("Unable to load sufficient market history from Yahoo Finance. Click Refresh Now to retry.")
        return

    if not bdf.empty:
        for c in bdf.columns:
            df[c] = align_ffill(bdf[c], df.index)
    else:
        for c in ["Pct_Above_20D", "Pct_Above_50D", "Pct_New_52W_Low", "Up_Vol_Pct"]:
            df[c] = np.nan

    sim_on      = st.session_state.get("sim_on", False)
    sim_spx_pct = st.session_state.get("sim_spx_pct", 0.0)
    sim_vix_val = st.session_state.get("sim_vix_val", float(df["VIX"].iloc[-1]))

    last = df.iloc[-1].copy()
    prev = df.iloc[-2].copy()
    if sim_on:
        last["SPX"]       = last["SPX"] * (1.0 + sim_spx_pct / 100.0)
        last["SPX_H"]     = max(last["SPX_H"], last["SPX"])
        last["SPX_L"]     = min(last["SPX_L"], last["SPX"])
        last["VIX"]       = sim_vix_val
        last["VIX_H"]     = max(last["VIX_H"], sim_vix_val)
        last["VIX_CHG"]   = sim_vix_val - prev["VIX"]
        last["VIX_WICK"]  = (last["VIX"] / last["VIX_H"] - 1.0) * 100.0 if last["VIX_H"] > 0 else 0.0
        last["VRP"]       = last["VIX"] - last["RV20"]
        v3m_base          = float(last["VIX3M"]) if pd.notna(last["VIX3M"]) else sim_vix_val * 0.78
        last["VIX_Ratio"] = last["VIX"] / max(v3m_base, sim_vix_val * 0.78)
        last["RSI14"]     = np.clip(last["RSI14"] + sim_spx_pct * 2.2, 5.0, 95.0)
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
    prior_tr    = df["SPX_L"].iloc[-18:-3].min()
    recent_pk   = max(df["SPX_H"].tail(3).max(), last["SPX_H"])
    true_ral_l  = (recent_pk / prior_tr - 1.0) >= 0.035
    rng15_hi    = max(df["SPX_H"].tail(15).max(), last["SPX_H"])
    rng15_lo    = min(df["SPX_L"].tail(15).min(), last["SPX_L"])
    pos_15d_l   = (last["SPX"] - rng15_lo) / (rng15_hi - rng15_lo) if rng15_hi > rng15_lo else 0.5
    near_top_l  = (pos_15d_l >= 0.48) and (last["SPX"] >= df["SPX_H"].tail(5).max() * 0.97) and (last["RSI14"] >= 45.0) and (last["RSI2"] >= 15.0)
    broke_2d_l  = last["SPX"] < df["SPX_L"].iloc[-3:-1].min()
    broke_3d_l  = last["SPX"] < df["SPX_L"].iloc[-4:-1].min()
    vix_up_l    = last["VIX"] > prev["VIX"]

    # Engine 1A: 200-DMA Kiss & Reject
    blw_200_10   = int((df["SPX"].iloc[-16:-1] < df["SMA200"].iloc[-16:-1]).sum()) >= 10
    ma200_wk     = (last["SMA200"] <= df["SMA200"].iloc[-21] * 1.005) or (last["SMA50"] < last["SMA200"])
    kiss_200_l   = bool(((df["SPX_H"].tail(3) >= df["SMA200"].tail(3) * 0.985) & (df["SPX_H"].tail(3) <= df["SMA200"].tail(3) * 1.020)).any())
    rej_200_l    = (last["SPX"] < last["SMA200"]) and (last["SPX"] < prev["SPX"]) and (broke_2d_l or last["SPX"] < last["SMA5"])
    top_200_trig = bool(blw_200_10 and ma200_wk and true_ral_l and kiss_200_l and rej_200_l and near_top_l and vix_up_l)

    # Engine 1B: Macro Confluence Top
    bear_l       = (last["SPX"] < last["SMA200"]) or (last["SMA50"] < last["SMA200"])
    ma_decl_l    = (last["SMA200"] < df["SMA200"].iloc[-21]) or (last["SMA50"] < df["SMA50"].iloc[-11])
    tag_50_200_l = bool((((df["SPX_H"].tail(3) - df["SMA50"].tail(3)).abs() <= 1.5 * df["ATR14"].tail(3)) |
                         ((df["SPX_H"].tail(3) - df["SMA200"].tail(3)).abs() <= 1.5 * df["ATR14"].tail(3))).any())
    fc1 = credit_stress
    fc2 = bool((last["RSP_SPY"] < last["RSP_SPY_20"]) or (last["XLY_XLP"] < last["XLY_XLP_20"]))
    fc3 = bool(last["SMH_SPY"] < last["SMH_SPY_20"])
    fc4 = bool(last["SPY_VOL_5"] < last["SPY_VOL_20"])
    vix_cr_l = (last["VIX"] / df["VIX"].tail(10).max()) <= 0.68
    fc5 = bool(((df["VIX"].tail(4) <= df["VIX_BB_DN"].tail(4)) | (df["VIX"].tail(4) < df["VIX_SMA20"].tail(4) * 0.85) | (df["VIX9D_Ratio"].tail(4) < 0.85)).any()) or vix_cr_l
    top_conf_pts  = sum([fc1, fc2, fc3, fc4, fc5]) * 2.0
    top_conf_trig = bool(bear_l and ma_decl_l and tag_50_200_l and true_ral_l and near_top_l and (top_conf_pts >= 7.5) and (broke_3d_l or (broke_2d_l and last["VIX"] > last["VIX_SMA5"])) and vix_up_l)

    # Engine 2: Flow & Vol Bounce
    dd_peak_l     = (last["SPX"] / df["SPX"].tail(252).max() - 1.0) * 100.0
    stress_l      = (dd_peak_l <= -10.0) or (last["VIX"] > 28.0)
    rsi2_ext_l    = ((last["RSI2"] < 5.0) and (prev["RSI2"] < 10.0)) or (last["RSI2"] < 2.5)
    atr_str_l     = (last["SMA20"] - last["SPX"]) >= (2.0 * last["ATR14"])
    cta_z_val     = float(last["CTA_Z"]) if pd.notna(last["CTA_Z"]) else 0.0
    flow_ok_l     = bool((cta_z_val <= -1.75) or (last["VIX"] > last["VIX_BB_UP"]) or (last["VIX"] >= 35.0) or (last["SPY_VOL"] >= 1.5 * last["SPY_VOL_20"]))
    flow_bnc_trig = bool(stress_l and rsi2_ext_l and atr_str_l and flow_ok_l)

    # Engine 2B: 2-Tier VIX Microstructure Exhaustion Bottoms (Hybrid Peak Fade)
    vrp_val      = float(last["VRP"]) if pd.notna(last["VRP"]) else np.nan
    vix_wick_val = float(last["VIX_WICK"]) if pd.notna(last["VIX_WICK"]) else 0.0
    vix_red_l    = bool(last["VIX"] < prev["VIX"])

    arm_t1_hist  = ((df["VIX_Ratio"].tail(5) >= 1.05) & (df["VRP"].tail(5) >= 10.0)).any()
    arm_t1_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.05) and (vrp_val >= 10.0))
    vix_t1_trig  = bool((arm_t1_now and (vix_wick_val <= -5.0)) or ((arm_t1_hist or arm_t1_now) and vix_red_l))

    arm_t2_hist  = ((df["VIX_Ratio"].tail(5) >= 1.01) & (df["VRP"].tail(5) >= 6.0)).any()
    arm_t2_now   = bool(pd.notna(last["VIX_Ratio"]) and pd.notna(vrp_val) and (last["VIX_Ratio"] >= 1.01) and (vrp_val >= 6.0))
    vix_t2_trig  = bool((arm_t2_now and (vix_wick_val <= -3.0)) or ((arm_t2_hist or arm_t2_now) and vix_red_l))

    # Engine 3: Synthetic S&P 100 Breadth & Volume Thrust
    pct50_val = float(last["Pct_Above_50D"]) if pd.notna(last["Pct_Above_50D"]) else np.nan
    pct20_val = float(last["Pct_Above_20D"]) if pd.notna(last["Pct_Above_20D"]) else np.nan
    upvol_val = float(last["Up_Vol_Pct"]) if pd.notna(last["Up_Vol_Pct"]) else np.nan
    low52_val = float(last["Pct_New_52W_Low"]) if pd.notna(last["Pct_New_52W_Low"]) else np.nan

    br_wash_l    = bool((df["Pct_Above_50D"].tail(6) < 12.0).any()) if pd.notna(pct50_val) else False
    v_cool_l     = bool((bool((df["VIX_Ratio"].tail(10) >= 1.0).any()) and last["VIX_Ratio"] < 1.0) or (bool((df["VIX"].tail(6) > df["VIX_BB_UP"].tail(6)).any()) and last["VIX"] <= last["VIX_BB_UP"]))
    rec_5d_l     = bool((last["SPX"] > last["SMA5"]) and (prev["SPX"] <= prev["SMA5"]))
    combo_a_l    = br_wash_l and v_cool_l and rec_5d_l

    dn90_l       = bool((df["Up_Vol_Pct"].iloc[-11:-1] <= 10.0).any()) if pd.notna(upvol_val) else False
    up90_l       = bool(pd.notna(upvol_val) and (upvol_val >= 88.0))
    br_thr_l     = bool((df["Pct_Above_20D"].iloc[-16:-1] < 15.0).any()) and pd.notna(pct20_val) and (pct20_val >= 65.0)
    combo_b_l    = (dn90_l and up90_l) or br_thr_l
    breadth_trig = combo_a_l or combo_b_l

    # Engine 4: Adaptive Generational Bottom (Combo C)
    was_bear_l   = bool((((df["SPX"] / df["SPX"].rolling(252, min_periods=20).max() - 1.0) <= -0.15) | (df["VIX"] > 30.0)).tail(45).any())
    spx_ret_l    = bool((df["SPX"].tail(15) <= df["SPX"].rolling(60).min().shift(1).tail(15) * 1.02).any())
    vix_div_l    = bool((last["VIX"] < df["VIX"].tail(60).max() * 0.90) and (df["VIX"].tail(60).max() >= 25.0))
    lows_imp_l   = bool(pd.notna(low52_val) and (df["Pct_New_52W_Low"].tail(60).max() >= 15.0) and (df["Pct_New_52W_Low"].tail(10).max() < df["Pct_New_52W_Low"].tail(60).max() * 0.75))
    rsi_div_l    = bool(last["RSI14"] > (df["RSI14"].tail(60).min() + 4.0))
    cred_pk_l    = bool(pd.notna(last["HY_OAS"]) and (last["HY_OAS"] < last["HY_SMA20"]) and (last["HY_OAS"] <= df["HY_OAS"].tail(45).max() * 0.92))
    rate_pk_l    = bool(
        (pd.notna(last["DXY"]) and (last["DXY"] < last["DXY_SMA20"]) and (last["DXY"] <= df["DXY"].tail(35).max() * 0.985)) or
        (pd.notna(last["DGS2"]) and (last["DGS2"] < last["DGS2_SMA20"]) and (last["DGS2"] <= df["DGS2"].tail(35).max() - 0.20))
    )
    master_pk_l  = cred_pk_l if is_credit_shock_live else rate_pk_l
    price_trn_l  = bool((last["SPX"] > last["SMA10"]) and (last["SPX"] > prev["SPX"]))
    gen_bot_trig = bool(was_bear_l and spx_ret_l and vix_div_l and (lows_imp_l or rsi_div_l) and master_pk_l and price_trn_l)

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

    # ==========================================================================
    # HEADER & TOP STRIP
    # ==========================================================================
    st.title("Macro Cycle & Capitulation Engine")
    ts_str = tape["timestamp"] if tape else df.index[-1].strftime("%Y-%m-%d")
    sim_badge = " | ⚠️ **SIMULATOR ACTIVE**" if sim_on else ""
    st.caption(f"Updated: **{ts_str}** | Macro: **{macro_regime}** | Shock Profile: **{shock_profile}**{sim_badge}")

    pct50_str = f"{pct50_val:.0f}%" if pd.notna(pct50_val) else "N/A"
    pct20_str = f"20D: {pct20_val:.0f}%" if pd.notna(pct20_val) else ""
    cta_lbl = "Crowded Short" if cta_z_val <= -1.75 else ("Crowded Long" if cta_z_val >= 1.75 else "Neutral")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("S&P 500", f"{last['SPX']:,.2f}", f"{(last['SPX']/prev['SPX']-1)*100:+.2f}%")
    c2.metric("Spot VIX", f"{spot_vix:.1f}", f"VIX/3M {vix3m_rat:.2f} | VRP {vrp_val:+.1f}" if pd.notna(vix3m_rat) and pd.notna(vrp_val) else "")
    c3.metric("S&P 100 > 50-DMA", pct50_str, pct20_str)
    c4.metric("CTA Positioning", f"{cta_z_val:+.2f}σ", cta_lbl)
    c5.metric("HY Credit OAS", f"{last['HY_OAS']:.2f}%", f"20D {last['HY_SMA20']:.2f}%")
    c6.metric("Gold / GSR", f"${last['GOLD']:,.0f}", f"GSR {last['GSR']:.1f}")

    t1, t2, t3, t4, t5 = st.tabs([
        "Market Overview",
        "Historical Analogs",
        "Peak VIX (>48) & Regime Physics",
        "Gold Secular Bottom",
        "Weekday Anomalies"
    ])

    sig_styles = [
        ("Sig_Top_200D",       "🔴 200-DMA Rejection",        "#ef4444", "triangle-down", 14),
        ("Sig_Top_Confluence", "🟠 Macro Confluence Top",     "#f97316", "triangle-down", 12),
        ("Sig_VIX_Bottom_T1",  "💎 VIX Exhaustion T1 (Rare)", "#10b981", "triangle-up",   14),
        ("Sig_VIX_Bottom_T2",  "⚡ VIX Exhaustion T2 (Freq)", "#34d399", "triangle-up",   10),
        ("Sig_Flow_Bounce",    "🟡 Flow & Vol Bounce (5D)",   "#facc15", "circle",        10),
        ("Sig_Breadth_Thrust", "🔵 Breadth & Vol Thrust",     "#38bdf8", "star",          13),
        ("Sig_Gen_Bottom",     "🟢 Generational Bottom",      "#22c55e", "diamond",       14),
    ]
    sig_label_map = {x[0]: x[1] for x in sig_styles}

    # ==========================================================================
    # TAB 1: MARKET OVERVIEW
    # ==========================================================================
    with t1:
        master_filter_name = "HY OAS" if is_credit_shock_live else "DXY/2Y"
        master_filter_state = "Peaking" if master_pk_l else "Pressuring"
        bear_tag = "Bear Leg (<200-DMA)" if last["SPX"] < last["SMA200"] else "Bull Pullback (>200-DMA)"

        if gen_bot_trig:
            st.success(f"🟢 **GENERATIONAL BOTTOM ACTIVE** — Shock-matched filter peaked & internal divergence confirmed. 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
        elif vix_t1_trig:
            st.success(f"💎 **VIX EXHAUSTION TIER 1 ACTIVE ({bear_tag})** — Ratio ≥ 1.05, VRP ≥ 10, Rollover/Wick confirmed (21d historical edge: 86–92% win). 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
        elif breadth_trig:
            combo_tag = "Combo A" if combo_a_l else "Combo B"
            st.success(f"🔵 **BREADTH / VOLUME THRUST ACTIVE** — Multi-week rally confirmation ({combo_tag}). 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
        elif top_200_trig:
            st.error(f"🔴 **200-DMA CEILING REJECTION ACTIVE** — Rejected from underside of 200-DMA ({last['SMA200']:,.1f}) on rising VIX. 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
        elif top_conf_trig:
            st.error(f"🟠 **MACRO CONFLUENCE TOP ACTIVE ({top_conf_pts:.0f}/10)** — Resistance breakdown with internals diverging. 2x ATR Stop: **{last['SPX'] + 2*last['ATR14']:,.1f}**")
        elif vix_t2_trig:
            st.info(f"⚡ **VIX EXHAUSTION TIER 2 ACTIVE ({bear_tag})** — Tactical exhaustion (Ratio ≥ 1.01, VRP ≥ 6, Rollover/Wick). 2x ATR Stop: **{last['SPX'] - 2*last['ATR14']:,.1f}**")
        elif flow_bnc_trig:
            st.warning(f"🟡 **FLOW & VOL BOUNCE ACTIVE (Target: 5-DMA {last['SMA5']:,.1f})** — CTA {cta_z_val:+.2f}σ & `RSI(2)` {last['RSI2']:.1f}.")
        else:
            st.info(
                f"⚪ **NEUTRAL — NO ACTIVE SIGNAL** | "
                f"Confluence Top: **{top_conf_pts:.0f}/10** | "
                f"VRP: **{vrp_val:+.1f}** | "
                f"CTA: **{cta_z_val:+.2f}σ** | "
                f"S&P 100 > 50D: **{pct50_str}** | "
                f"Master Bottom Filter ({master_filter_name}): **{master_filter_state}**"
            )

        xly_d = (last["XLY_XLP"] / last["XLY_XLP_20"] - 1.0) * 100.0 if pd.notna(last["XLY_XLP_20"]) else 0.0
        smh_d = (last["SMH_SPY"] / last["SMH_SPY_20"] - 1.0) * 100.0 if pd.notna(last["SMH_SPY_20"]) else 0.0
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        p1.metric("Up Volume %", f"{upvol_val:.0f}%" if pd.notna(upvol_val) else "N/A", "Thrust ≥88% / Wash ≤10%")
        p2.metric("New 52W Lows", f"{low52_val:.0f}%" if pd.notna(low52_val) else "N/A", "S&P 100 Constituents")
        p3.metric("Defensives (XLY/XLP)", "🔴 Def Leading" if xly_d < 0 else "🟢 Off Leading", f"{xly_d:+.1f}% vs 20D")
        p4.metric("Semis (SMH/SPY)", "🔴 Weak" if smh_d < 0 else "🟢 Strong", f"{smh_d:+.1f}% vs 20D")
        p5.metric("2x ATR Stops (L / S)", f"{last['SPX'] - 2*last['ATR14']:,.0f}", f"Short: {last['SPX'] + 2*last['ATR14']:,.0f}")
        p6.metric("vs 200-DMA", f"{(last['SPX']/last['SMA200']-1)*100:+.1f}%", f"200D: {last['SMA200']:,.0f}")

        c_sl1, c_sl2 = st.columns([1.2, 2.8])
        with c_sl1:
            live_days = st.slider("Chart Window (Trading Days)", 90, 350, 200, 10)
        with c_sl2:
            live_sigs = st.multiselect(
                "Displayed Signals",
                [s[0] for s in sig_styles],
                default=[s[0] for s in sig_styles],
                format_func=lambda k: sig_label_map[k]
            )

        sub_live = hist_df.tail(live_days)
        fig_live = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05,
            subplot_titles=("S&P 500 & Cycle Signals", "S&P 100 % Above 50-DMA & CTA Positioning (σ)")
        )
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SPX"], name="SPX", line=dict(color="white", width=2)), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1.2, dash="dot")), row=1, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.3, dash="dash")), row=1, col=1)

        for sk, sname, scol, ssym, ssz in sig_styles:
            if sk in live_sigs:
                hits = sub_live[sub_live[sk]]
                if len(hits) > 0:
                    fig_live.add_trace(go.Scatter(
                        x=hits.index, y=hits["SPX"], mode="markers", name=sname,
                        marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=1))
                    ), row=1, col=1)

        fig_live.add_trace(go.Scatter(x=sub_live.index, y=sub_live["Pct_Above_50D"], name="% > 50-DMA", line=dict(color="#38bdf8", width=1.5)), row=2, col=1)
        fig_live.add_hline(y=12, line_color="#22c55e", line_dash="dot", line_width=1, row=2, col=1)
        fig_live.add_trace(go.Scatter(x=sub_live.index, y=(sub_live["CTA_Z"] * 15 + 50), name="CTA Z (scaled)", line=dict(color="#a855f7", width=1.2, dash="dot")), row=2, col=1)
        fig_live.update_layout(
            height=540, template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0)
        )
        st.plotly_chart(fig_live, use_container_width=True, theme=None)

        with st.expander("Engine Criteria Breakdown", expanded=False):
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.markdown(f"**🔴 200D & 🟠 Conf Top (`{top_conf_pts:.0f}/10`)**")
                st.markdown("\n".join([
                    chk(blw_200_10 and ma200_wk, "≥10/15d below flat/declining 200-DMA"),
                    chk(kiss_200_l and rej_200_l, "Kissed 200D [-1.5%,+2%] & rejected"),
                    chk(fc1, "HY OAS > 20-DMA"),
                    chk(fc2 and fc3, "RSP/XLY & SMH lagging 20D"),
                    chk(fc5, "VIX compressed or ≥32% crush retest"),
                ]))
            with k2:
                st.markdown("**💎 VIX Exhaustion T1 / ⚡ T2**")
                st.markdown("\n".join([
                    chk(arm_t1_now or arm_t1_hist, f"T1 Armed (Ratio ≥1.05 & VRP ≥10): {vrp_val:+.1f}"),
                    chk(arm_t2_now or arm_t2_hist, f"T2 Armed (Ratio ≥1.01 & VRP ≥6)"),
                    chk(vix_wick_val <= -5.0, f"Intraday Wick ≤ -5% ({vix_wick_val:.1f}%)"),
                    chk(vix_red_l, "First Red VIX Close Confirmation"),
                ]))
            with k3:
                st.markdown("**🟡 Flow & Vol Bounce (5D)**")
                st.markdown("\n".join([
                    chk(stress_l, f"Stress (≤-10% DD or VIX>28): {dd_peak_l:.1f}%"),
                    chk(rsi2_ext_l, f"RSI(2) extreme: {last['RSI2']:.1f}"),
                    chk(atr_str_l, f"≥2x ATR below 20D ({last['SMA20']-2*last['ATR14']:,.0f})"),
                    chk(flow_ok_l, f"CTA ≤-1.75σ ({cta_z_val:+.2f}σ) or Vol Climax"),
                ]))
            with k4:
                st.markdown("**🔵 Breadth & Vol Thrust**")
                br_txt = f"Combo A: >50D <12% ({pct50_str})" if pd.notna(pct50_val) else "Combo A: Breadth N/A"
                st.markdown("\n".join([
                    chk(br_wash_l, br_txt),
                    chk(v_cool_l and rec_5d_l, "Combo A: Vol cooling + >5-DMA"),
                    chk(dn90_l and up90_l, "Combo B: ≤10% Dn → ≥88% Up-Vol"),
                    chk(br_thr_l, "Combo B: 20D Thrust (<15%→≥65%)"),
                ]))
            with k5:
                st.markdown("**🟢 Generational Bottom**")
                st.markdown("\n".join([
                    chk(was_bear_l and spx_ret_l, "Bear DD + 60d low retest"),
                    chk(vix_div_l, "VIX lower high (<90% of 60d max)"),
                    chk(lows_imp_l or rsi_div_l, "Fewer 52W lows or RSI higher low"),
                    chk(master_pk_l, f"Master filter ({master_filter_name}) peaking"),
                ]))

    # ==========================================================================
    # TAB 2: HISTORICAL ANALOGS & MULTI-HORIZON PERFORMANCE
    # ==========================================================================
    with t2:
        analog_peaks = {
            "2000–2002 Dot-Com": ("2000-09-01", "#3b82f6"),
            "2007–2009 GFC":     ("2007-10-09", "#f59e0b"),
            "2022 Rate Shock":   ("2022-01-03", "#a855f7"),
            "1929–1932 Crash":   ("1929-09-03", "#ef4444"),
        }

        b1, b2 = st.columns([2.2, 1.0])
        with b1:
            bt_crises = st.multiselect("Bear Markets", list(analog_peaks.keys()),
                                       default=["2000–2002 Dot-Com", "2007–2009 GFC", "2022 Rate Shock"])
        with b2:
            bt_days = st.slider("Trading Days From Peak", 150, 650, 420, 20)

        score_meta = [
            ("Sig_Top_200D",       "🔴 200-DMA Rejection",        "10–25d Short",  True),
            ("Sig_Top_Confluence", "🟠 Macro Confluence Top",     "10–25d Short",  True),
            ("Sig_VIX_Bottom_T1",  "💎 VIX Exhaustion T1 (Rare)", "21d Snapback",  False),
            ("Sig_VIX_Bottom_T2",  "⚡ VIX Exhaustion T2 (Freq)", "21d Tactical",  False),
            ("Sig_Flow_Bounce",    "🟡 Flow & Vol Bounce",        "5-DMA Exit",    False),
            ("Sig_Breadth_Thrust", "🔵 Breadth & Vol Thrust",     "20–60d Rally",  False),
            ("Sig_Gen_Bottom",     "🟢 Generational Bottom",      "60d+ Turn",     False),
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
                    "Signals to Plot",
                    [s[0] for s in sig_styles],
                    default=[s[0] for s in sig_styles],
                    format_func=lambda k: sig_label_map[k]
                )

            sub_a = hist_df.loc[pd.Timestamp(analog_peaks[audit_c][0]):].head(bt_days)
            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SPX"], name=audit_c, line=dict(color="white", width=1.8)))
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SMA50"], name="50-DMA", line=dict(color="#f59e0b", width=1, dash="dot")))
            fig_a.add_trace(go.Scatter(x=sub_a.index, y=sub_a["SMA200"], name="200-DMA", line=dict(color="#ef4444", width=1.1, dash="dash")))

            for sk, sname, scol, ssym, ssz in sig_styles:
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
                            marker=dict(color=scol, symbol=ssym, size=ssz, line=dict(color="white", width=1)),
                            hovertext=htxt, hoverinfo="text"
                        ))
            fig_a.update_layout(height=470, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_a, use_container_width=True, theme=None)
        else:
            anchor_dt = st.date_input("Current Cycle Peak Date", value=df["SPX"].tail(180).idxmax().date())
            curr_sl = hist_df.loc[pd.Timestamp(anchor_dt):].head(bt_days).copy()
            if len(curr_sl) > 0:
                curr_sl["Rebased"] = (curr_sl["SPX"] / curr_sl["SPX"].iloc[0]) * 100.0
                curr_sl["Day"] = np.arange(len(curr_sl))

            fig_ov = go.Figure()
            m_rows = []
            for cn in bt_crises:
                p_dt, col = analog_peaks[cn]
                hsl = hist_df.loc[pd.Timestamp(p_dt):].head(bt_days).copy()
                if len(hsl) > 5:
                    hsl["Rebased"] = (hsl["SPX"] / hsl["SPX"].iloc[0]) * 100.0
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
            fig_ov.update_layout(height=420, template="plotly_dark", xaxis_title="Trading Days Since Peak", yaxis_title="Rebased S&P 500 (Peak = 100)",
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
            veto_msg=vix_veto_msg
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
            * Local peaks require implied fear to outrun 20-day realized vol by a wide margin (median peak VRP is **+10.76 pts** vs. `+4.39` baseline). If VRP is near 0 or negative, the spike isn't done.

            **2. Speed vs. Magnitude**
            * For the exact same `-5% to -8%` SPX drawdown, a fast 5-day drop pushes median VIX to **32.0** and inverts `VIX/VIX3M` (`1.054`).
            * A slow 20-day grind leaves VIX at **26.1** and keeps the curve in contango (`0.978`). Speed—not drawdown depth—breaks the term structure.
            """)
        with vp2:
            st.markdown("""
            **3. The "Coiled Spring" Myth**
            * Sub-12 VIX is **not** a powder keg: it carries the lowest 63-day probability of hitting VIX 25 (`10.3%`) and the shallowest median SPX drawdown (`-1.58%`).
            * Major volatility explosions launch out of the **18–22 Stress Zone**, which posts the highest 90th-percentile 63-day VIX jump (`+18.7 pts`).

            **4. The 0DTE Paradox (2022–Present vs. Pre-2020)**
            * Post-2022 median VIX shifted higher (`17.3` vs. `15.5`), yet term-structure inversions became **a third rarer** (`5.45%` of days vs. `8.07%`). 0DTE options absorb intraday shock that used to flow into 30-day VIX.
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
    # TAB 4: GOLD SECULAR BOTTOM — AUTOMATED BINARY CALL + WHY GOLD EXPLAINER
    # ==========================================================================
    with t4:
        tips_60_hi = df["DFII10"].tail(60).max()
        tips_roll  = bool(pd.notna(last["DFII10"]) and (last["DFII10"] < last["TIPS_SMA20"] or last["DFII10"] < last["TIPS_SMA50"]) and (tips_60_hi - last["DFII10"] >= 0.15))
        dgs2_drop  = (df["DGS2"].tail(20).max() - last["DGS2"]) * 100.0 if pd.notna(last["DGS2"]) else 0.0
        gp_rates   = tips_roll or (dgs2_drop >= 35.0)

        walcl_4w_b = (last["WALCL"] - df["WALCL"].iloc[-21]) / 1000.0 if pd.notna(last["WALCL"]) and pd.notna(df["WALCL"].iloc[-21]) else 0.0
        cut_spread = (last["DFF"] - last["DGS2"]) * 100.0 if pd.notna(last["DFF"]) and pd.notna(last["DGS2"]) else 0.0
        dff_drop   = (df["DFF"].tail(30).max() - last["DFF"]) * 100.0 if pd.notna(last["DFF"]) else 0.0
        gp_policy  = (walcl_4w_b >= 40.0) or (cut_spread >= 50.0) or (dff_drop >= 25.0)

        gold_10d = (last["GOLD"] / df["GOLD"].iloc[-11] - 1.0) * 100.0
        spx_10d  = (last["SPX"] / df["SPX"].iloc[-11] - 1.0) * 100.0
        dxy_10d  = (last["DXY"] / df["DXY"].iloc[-11] - 1.0) * 100.0
        gp_xasset = bool((last["SPX"] < last["SMA50"]) and ((last["GOLD"] > df["GOLD"].tail(20).min() * 1.02) or (gold_10d > spx_10d + 2.0)))

        gold_hl_10  = df["GOLD"].tail(5).min() > df["GOLD"].iloc[-15:-5].min()
        dxy_nh_10   = df["DXY"].tail(5).max() >= df["DXY"].tail(15).max() * 0.998
        gp_decouple = bool(((dxy_10d > 0.3) and (gold_10d >= 0.0)) or (gold_hl_10 and dxy_nh_10))

        gsr_roll     = bool((df["GSR"].tail(20).max() >= 85.0) and (last["GSR"] < last["GSR_SMA5"]))
        gdx_firm     = bool((last["GDX_GLD"] > last["GDX_GLD_5"]) or (df["GDX_GLD"].tail(5).min() > df["GDX_GLD"].iloc[-15:-5].min()))
        gp_internals = gsr_roll and gdx_firm

        vix_40_cool   = bool((df["VIX"].tail(10).max() >= 40.0) and (last["VIX"] < last["VIX_SMA5"]) and (last["GOLD"] > df["GOLD"].tail(10).min()))
        gp_vix_bridge = peak_vix_yes or vix_40_cool

        gold_flush_veto = bool((last["GOLD_CHG"] <= -3.0) and ((last["TIPS_CHG_BP"] >= 10.0) or (last["DXY_CHG"] >= 1.0)))

        raw_gold_conf = (
            (20 if gp_rates else 0) +
            (20 if gp_policy else 0) +
            (15 if gp_xasset else 0) +
            (15 if gp_decouple else 0) +
            (10 if gp_internals else 0) +
            (20 if gp_vix_bridge else 0)
        )
        gold_conf = min(max(0, raw_gold_conf - 20), 65) if gold_flush_veto else min(100, raw_gold_conf)

        if gold_flush_veto:
            g_verd, g_band = "NO", "VETOED (Active Liquidation / Rate Shock)"
            g_act = "Wait for forced-selling flush and real-yield spike to settle before deploying."
        elif gold_conf >= 85:
            g_verd, g_band = "YES", "HIGH CONFIDENCE SECULAR BOTTOM"
            g_act = "Liquidation exhausted with macro, liquidity, and metals internals aligned."
        elif gold_conf >= 70:
            g_verd, g_band = "YES", "MODERATE CONFIDENCE BOTTOM"
            g_act = "Core bottom criteria met. Favor staged accumulation."
        elif gold_conf >= 50:
            g_verd, g_band = "NO", "ARMED / WATCHING"
            g_act = "Divergences building beneath the surface; awaiting final yield or liquidation turn."
        else:
            g_verd, g_band = "NO", "EARLY / NOT READY"
            g_act = "Macro headwinds or forced-selling risk still dominant."

        gold_above_200 = last["GOLD"] > last["GOLD_SMA200"]
        trend_str = f"Above 200-DMA (${last['GOLD_SMA200']:,.0f})" if gold_above_200 else f"Below 200-DMA (${last['GOLD_SMA200']:,.0f})"
        render_binary_hero(
            "Gold Secular Bottom Call",
            g_verd, gold_conf, g_band, g_act,
            f"Trend Context: {trend_str} | Fed Balance Sheet 4w Δ: {walcl_4w_b:+.0f}B | 2Y vs Fed Funds: {-cut_spread:+.0f} bps",
            veto_msg=f"Gold {last['GOLD_CHG']:+.1f}% flush on rate/USD shock" if gold_flush_veto else None
        )

        gdx_txt = "Firm" if gdx_firm else "Weak"
        pvix_txt = "YES" if peak_vix_yes else "NO"
        gold_tbl = pd.DataFrame([
            {"Pillar": "Real Yield or 2Y Treasury Plunge (+20%)", "Status": "✅" if gp_rates else "⬜", "Live Reading": f"10Y TIPS {last['DFII10']:.2f}% (20D {last['TIPS_SMA20']:.2f}%) | 2Y Drop: {dgs2_drop:.0f} bps"},
            {"Pillar": "Fed Balance Sheet / Rate-Cut Pricing (+20%)", "Status": "✅" if gp_policy else "⬜", "Live Reading": f"WALCL 4w: {walcl_4w_b:+.0f}B | DFF − 2Y: {cut_spread:+.0f} bps"},
            {"Pillar": "Cross-Asset Divergence vs S&P 500 (+15%)", "Status": "✅" if gp_xasset else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% vs SPX {spx_10d:+.1f}%"},
            {"Pillar": "Rolling 10d Dollar Decoupling (+15%)", "Status": "✅" if gp_decouple else "⬜", "Live Reading": f"10d Gold {gold_10d:+.1f}% while DXY {dxy_10d:+.1f}%"},
            {"Pillar": "Gold/Silver Ratio Rollover & Miners (+10%)", "Status": "✅" if gp_internals else "⬜", "Live Reading": f"GSR {last['GSR']:.1f} (5D {last['GSR_SMA5']:.1f}) | GDX/GLD {gdx_txt}"},
            {"Pillar": "Peak VIX (>48) Margin-Call Bridge (+20%)", "Status": "✅" if gp_vix_bridge else "⬜", "Live Reading": f"Peak VIX Call: {pvix_txt} | 10d Max VIX {df['VIX'].tail(10).max():.1f}"},
        ])
        st.dataframe(gold_tbl, use_container_width=True, hide_index=True)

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
    # TAB 5: WEEKDAY ANOMALIES
    # ==========================================================================
    with t5:
        st.subheader("S&P 500 Weekday Anomalies & Structural Decomposition")

        with st.expander("📖 Explainer: Key Findings from S&P 500 Weekday Metrics", expanded=True):
            st.markdown("""
            * **Monday & Wednesday Strength vs. Thursday Weakness:** Across modern 10-year (2017–2026) and 30-year (1997–2026) windows, compounded S&P 500 returns are heavily skewed by day of the week—with **Mondays and Wednesdays** carrying a disproportionate share of gains while **Thursdays** consistently lag.
            * **Outlier Resilience:** Comparing **medians** and toggling off the **top/bottom 3 outlier days** separates structural weekday drift from a handful of crash or short-squeeze sessions.
            * **Overnight vs. Intraday Split:** Separating `Prev Close → Open` (overnight gaps) from `Open → Close` (cash-session trading) exposes whether a weekday's edge comes from futures positioning overnight or regular-hours flow.
            * **Regime & OpEx Filters:** Splitting by **VIX <= 22 vs. VIX > 22** isolates calm-market drift from high-volatility mean reversion, while **Monthly OpEx Week (3rd Friday)** vs. Regular Weeks tests whether dealer gamma pinning and VIX settlement distort weekday returns.
            """)

        wc1, wc2, wc3, wc4 = st.columns(4)
        w_lookback = wc1.selectbox("Lookback Window", ["10 Years (2017–Present)", "30 Years (1997–Present)", "1 Year (Trailing 252d)"])
        w_vix_flt  = wc2.selectbox("VIX Regime Split", ["All Regimes", "Calm/Normal (VIX <= 22)", "Elevated/Crisis (VIX > 22)"])
        w_opex_flt = wc3.selectbox("OpEx Filter", ["All Weeks", "Monthly OpEx Week Only", "Regular Weeks Only"])
        w_drop_out = wc4.checkbox("Exclude Top/Bottom 3 Outliers", value=False)

        wdf = hist_df.dropna(subset=["SPX_ret", "SPX_overnight", "SPX_intraday", "VIX"]).copy()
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
            lo_cut = wdf["SPX_ret"].nsmallest(3).max()
            hi_cut = wdf["SPX_ret"].nlargest(3).min()
            wdf = wdf[(wdf["SPX_ret"] > lo_cut) & (wdf["SPX_ret"] < hi_cut)]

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
                "Compounded %": round(((1.0 + sub["SPX_ret"] / 100.0).prod() - 1.0) * 100.0, 2),
                "Mean %": round(sub["SPX_ret"].mean(), 4),
                "Median %": round(sub["SPX_ret"].median(), 4),
                "Win %": round((sub["SPX_ret"] > 0).mean() * 100.0, 1),
                "Overnight Comp %": round(((1.0 + sub["SPX_overnight"] / 100.0).prod() - 1.0) * 100.0, 2),
                "Intraday Comp %": round(((1.0 + sub["SPX_intraday"] / 100.0).prod() - 1.0) * 100.0, 2),
            })
        w_stats = pd.DataFrame(w_rows)

        if len(w_stats) > 0:
            st.dataframe(w_stats, use_container_width=True, hide_index=True)

            fig_w = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Compounded Total Return by Weekday (%)", "Overnight vs. Intraday Compounded Return (%)")
            )
            bar_cols = ["#22c55e" if x >= 0 else "#ef4444" for x in w_stats["Compounded %"]]
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Compounded %"], marker_color=bar_cols, name="Total Close-to-Close"), row=1, col=1)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Overnight Comp %"], marker_color="#38bdf8", name="Overnight (Close→Open)"), row=1, col=2)
            fig_w.add_trace(go.Bar(x=w_stats["Weekday"], y=w_stats["Intraday Comp %"], marker_color="#f59e0b", name="Intraday (Open→Close)"), row=1, col=2)
            fig_w.update_layout(height=420, barmode="group", template="plotly_dark", margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig_w, use_container_width=True, theme=None)
        else:
            st.warning("No trading days match the selected filter combination.")

render_dashboard()
