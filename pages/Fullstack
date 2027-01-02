import io
import urllib.request
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay

warnings.filterwarnings("ignore")
alt.data_transformers.disable_max_rows()


# ==============================================================================
# 1. CALENDAR, FETCH & SIGNAL PRIMITIVES
# ==============================================================================
class _NYSECal(AbstractHolidayCalendar):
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


_NYSE_BDAY = CustomBusinessDay(calendar=_NYSECal())


def _chk(flag: bool) -> str:
    return "✅" if bool(flag) else "⬜"


def _calc_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0)


def _sma_buf_gate(px_s: pd.Series, win: int = 200, exit_buf: float = 0.98) -> np.ndarray:
    v, s = px_s.values, px_s.rolling(win).mean().values
    out, on = np.zeros(len(v), dtype=bool), False
    for i in range(win, len(v)):
        if np.isnan(v[i]) or np.isnan(s[i]):
            on = False
        elif on and v[i] < s[i] * exit_buf:
            on = False
        elif not on and v[i] > s[i]:
            on = True
        out[i] = on
    return out


def _build_latch(base_gate: np.ndarray, trig_arr: np.ndarray, inval_arr: np.ndarray):
    out, is_latch, latched = base_gate.copy(), np.zeros(len(base_gate), dtype=bool), False
    for i in range(200, len(base_gate)):
        if base_gate[i]:
            latched = False
            out[i] = True
            is_latch[i] = False
        else:
            if not latched and trig_arr[i]:
                latched = True
            elif latched and inval_arr[i]:
                latched = False
            out[i] = latched
            is_latch[i] = latched
    return out, is_latch


def _vol_ob_cutter(px_s: pd.Series, c_all: pd.DataFrame, h_all: pd.DataFrame,
                   l_all: pd.DataFrame, days: pd.DatetimeIndex, tkr_hl: str, rv_thresh: float):
    r = px_s.pct_change(fill_method=None).fillna(0.0)
    rv20 = (r.rolling(20).std() * np.sqrt(252) * 100.0).fillna(20.0).values
    if tkr_hl in c_all.columns and tkr_hl in h_all.columns and tkr_hl in l_all.columns:
        ibs = (
            (c_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days))
            / (h_all[tkr_hl].reindex(days) - l_all[tkr_hl].reindex(days)).replace(0, np.nan)
        ).fillna(0.5).values
    else:
        ibs = np.full(len(days), 0.5)
    r2, r14 = _calc_rsi(px_s, 2).values, _calc_rsi(px_s, 14).values
    v, s3 = px_s.values, px_s.rolling(3).mean().values
    out, f = np.zeros(len(days), dtype=bool), False
    for i in range(20, len(days)):
        trig = ((r2[i] >= 90.0) and (ibs[i] >= 0.85)) or (r14[i] >= 80.0)
        if not f and trig and (rv20[i] >= rv_thresh):
            f = True
        elif f and (v[i] < s3[i]):
            f = False
        out[i] = f
    return out, rv20, r2, r14, ibs


def _weekly_vt(r_s: pd.Series, target_vol: float = 6.0, floor: float = 0.25) -> np.ndarray:
    rv20 = (r_s.rolling(20).std() * np.sqrt(252) * 100.0).fillna(target_vol).values
    wk = r_s.index.isocalendar().week.to_numpy()
    out, cur = np.ones(len(r_s), dtype=float), 1.0
    for i in range(25, len(r_s)):
        if wk[i] != wk[i - 1]:
            cur = float(np.clip(target_vol / max(rv20[i], 2.0), floor, 1.0))
        out[i] = cur
    return out


def _apply_deadband(raw_w: np.ndarray, band: float = 0.10) -> np.ndarray:
    out, cur = np.zeros(len(raw_w), dtype=float), 0.0
    for i in range(len(raw_w)):
        tgt = 0.0 if np.isnan(raw_w[i]) else float(raw_w[i])
        if (tgt <= 1e-6) or (cur <= 1e-6 and tgt > 1e-6) or (abs(tgt - cur) >= band):
            cur = tgt
        out[i] = cur
    return out


def _fetch_fred(sid: str, timeout: int = 4) -> pd.Series:
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], dtype="datetime64[ns]"))
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            df = pd.read_csv(io.BytesIO(resp.read()), index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        if s.empty:
            return empty
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize().astype("datetime64[ns]")
        return s.sort_index()
    except Exception:
        return empty


def _calc_metrics(ret_s: pd.Series, rf_s: pd.Series) -> dict:
    r = ret_s.dropna().clip(lower=-0.95)
    if len(r) < 20:
        return {"CAGR%": 0.0, "Vol%": 0.0, "Sharpe": 0.0, "MaxDD%": 0.0, "Calmar": 0.0}
    rf = rf_s.reindex(r.index).ffill().fillna(0.0)
    eq = (1.0 + r).cumprod()
    yrs = max(len(r) / 252.0, 0.1)
    cagr = (eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq.iloc[-1] > 0 else -100.0
    vol = r.std(ddof=1) * np.sqrt(252) * 100.0
    ex = r - rf
    sh = (ex.mean() / ex.std(ddof=1)) * np.sqrt(252) if ex.std(ddof=1) > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0).min() * 100.0
    cal = cagr / abs(dd) if dd < 0 else np.inf
    return {"CAGR%": cagr, "Vol%": vol, "Sharpe": sh, "MaxDD%": dd, "Calmar": cal}


# ==============================================================================
# 2. CACHED DATA & ALL-16 STANDALONE ASSET SIGNAL BUILDER
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner="Loading Full-Stack Asset Universe (1999–Present)...")
def load_and_eval_all_assets() -> dict:
    tkrs = sorted(set([
        "SPY", "QQQ", "RSP", "IWM", "IJR", "^RUT",
        "SMH", "^SOX", "XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB",
        "GLD", "GC=F", "GDX", "^XAU", "SLV", "SI=F",
        "ZROZ", "TLT", "VUSTX", "IEF", "VFITX", "ANGL", "HYG", "VWEHX", "BIZD",
        "XME", "DBC", "PDBC", "COPX", "FCX", "HG=F", "BNO", "USO", "CL=F",
        "USDU", "UUP", "DX-Y.NYB", "^FVX", "^TNX",
        "IBIT", "BTC-USD", "^VIX", "^IRX", "^N225", "^KS11", "^TWII", "^AEX",
    ]))
    raw = yf.download(tkrs, start="1999-03-15", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data. Please refresh.")

    def _fld(name: str) -> pd.DataFrame:
        out = raw[name].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[name]].copy()
        out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
        return out.sort_index()

    c_all, h_all, l_all = _fld("Close"), _fld("High"), _fld("Low")
    days = c_all[["SPY", "QQQ", "^VIX"]].dropna().index
    n = len(days)
    align = lambda s: s.reindex(days).ffill()

    live_px = {t: float(c_all[t].dropna().iloc[-1]) for t in c_all.columns if not c_all[t].dropna().empty}
    rf_ann = align(c_all["^IRX"]).bfill().fillna(2.0).clip(lower=0.0) / 100.0
    rf_d = (1.0 + rf_ann) ** (1.0 / 252.0) - 1.0

    def stitch_px(chain: list[str], anchor: str = None) -> pd.Series:
        r = pd.Series(np.nan, index=days)
        for t in chain:
            if t in c_all.columns and not c_all[t].dropna().empty:
                r = r.combine_first(c_all[t].reindex(days).pct_change(fill_method=None))
        s = (1.0 + r.fillna(0.0)).cumprod() * 100.0
        p_end = live_px.get(anchor or chain[0], np.nan)
        if pd.notna(p_end) and p_end > 0 and s.iloc[-1] > 0:
            s = s * (p_end / s.iloc[-1])
        return s

    def despike(tkr: str, max_dev: float = 0.12) -> pd.Series:
        s = c_all[tkr].reindex(days).ffill()
        return s.where((s / s.rolling(5, min_periods=1).median() - 1.0).abs() <= max_dev, np.nan).ffill().bfill()

    # Core stitched price series (scaled to live ETF close)
    sec9 = ["XLK", "XLF", "XLY", "XLE", "XLI", "XLV", "XLP", "XLU", "XLB"]
    r_rsp = c_all["RSP"].reindex(days).pct_change(fill_method=None).combine_first(
        pd.concat([c_all[s].reindex(days).pct_change(fill_method=None) for s in sec9 if s in c_all.columns], axis=1).mean(axis=1)
    ).fillna(0.0)
    rsp_s = (1.0 + r_rsp).cumprod() * 100.0
    if "RSP" in live_px and rsp_s.iloc[-1] > 0:
        rsp_s *= (live_px["RSP"] / rsp_s.iloc[-1])

    oil_s = stitch_px(["BNO", "USO", "CL=F", "XLE"], "BNO")
    gld_s = stitch_px(["GLD", "GC=F", "^XAU"], "GLD")
    hg_s = stitch_px(["HG=F", "FCX"], "HG=F")

    r_comm = (oil_s.pct_change().fillna(0.0) + gld_s.pct_change().fillna(0.0) + hg_s.pct_change().fillna(0.0)) / 3.0
    r_pdbc = c_all["PDBC"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["DBC"].reindex(days).pct_change(fill_method=None)
    ).combine_first(r_comm).fillna(0.0)
    pdbc_s = (1.0 + r_pdbc).cumprod() * 100.0
    if "PDBC" in live_px and pdbc_s.iloc[-1] > 0:
        pdbc_s *= (live_px["PDBC"] / pdbc_s.iloc[-1])

    r_dxy_tr = despike("DX-Y.NYB", 0.06).pct_change(fill_method=None).clip(-0.06, 0.06) + rf_d - 0.0075 / 252.0
    r_usdu = c_all["USDU"].reindex(days).pct_change(fill_method=None).combine_first(
        c_all["UUP"].reindex(days).pct_change(fill_method=None)
    ).combine_first(r_dxy_tr).fillna(0.0)
    usdu_s = (1.0 + r_usdu).cumprod() * 100.0
    if "USDU" in live_px and usdu_s.iloc[-1] > 0:
        usdu_s *= (live_px["USDU"] / usdu_s.iloc[-1])

    # BTC: strictly live BTC-USD (NO GDX pre-2014 stitching)
    btc_raw = c_all["BTC-USD"].reindex(days).ffill() if "BTC-USD" in c_all.columns else pd.Series(np.nan, index=days)
    btc_valid_start = pd.Timestamp("2015-07-15")

    px = {
        "SPY":  align(c_all["SPY"]),
        "QQQ":  align(c_all["QQQ"]),
        "RSP":  rsp_s,
        "IWM":  stitch_px(["IWM", "^RUT"], "IWM"),
        "IJR":  stitch_px(["IJR", "IWM", "^RUT"], "IJR"),
        "SMH":  stitch_px(["SMH", "^SOX"], "SMH"),
        "GLD":  gld_s,
        "GDX":  stitch_px(["GDX", "^XAU"], "GDX"),
        "SLV":  stitch_px(["SLV", "SI=F", "^XAU"], "SLV"),
        "ZROZ": stitch_px(["ZROZ", "TLT", "VUSTX"], "ZROZ"),
        "IEF":  stitch_px(["IEF", "VFITX"], "IEF"),
        "HYG":  stitch_px(["HYG", "VWEHX"], "HYG"),
        "ANGL": stitch_px(["ANGL", "HYG", "VWEHX"], "ANGL"),
        "BIZD": stitch_px(["BIZD", "HYG", "VWEHX"], "BIZD"),
        "XME":  stitch_px(["XME", "XLB"], "XME"),
        "PDBC": pdbc_s,
        "COPX": stitch_px(["COPX", "FCX"], "COPX"),
        "HG":   hg_s,
        "BNO":  oil_s,
        "XLE":  align(c_all["XLE"]),
        "BTC":  btc_raw,
        "USDU": usdu_s,
        "VIX":  align(c_all["^VIX"]).bfill(),
        "FVX":  despike("^FVX", 0.25),
        "TNX":  despike("^TNX", 0.25),
    }

    # v4.2 Structural Score (for QQQ 2_DIAL) — FRED w/ automatic Yahoo-native fallback
    hy_oas, bb_oas, tips10 = _fetch_fred("BAMLH0A0HYM2") * 100.0, _fetch_fred("BAMLH0A1HYBB") * 100.0, _fetch_fred("DFII10")
    fred_ok = all(len(s) > 100 for s in [hy_oas, bb_oas, tips10])
    hyg_ief = px["HYG"] / px["IEF"].replace(0, np.nan)

    if fred_ok:
        hy_pct = (hy_oas.rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
        bb_pct = (bb_oas.rolling(756, min_periods=60).rank(pct=True) * 100.0).reindex(days, method="ffill").shift(1)
        bb_bps = bb_oas.reindex(days, method="ffill").shift(1)
        t10_s = tips10.reindex(days, method="ffill").shift(1)
        p4_real = ((t10_s >= 2.0) | ((t10_s - t10_s.rolling(504, min_periods=60).min()) >= 1.25)).fillna(False).astype(float) * 6.0
        p4_bb = ((bb_pct >= 75.0) | (bb_bps >= 200.0)).fillna(False).astype(float) * 3.0
        p4_liq = (hy_pct >= 75.0).fillna(False).astype(float) * 3.0
    else:
        cr_rank = ((1.0 / hyg_ief).rolling(756, min_periods=60).rank(pct=True) * 100.0).shift(1)
        tnx_chg = (px["TNX"] - px["TNX"].rolling(504, min_periods=60).min()).shift(1)
        p4_real = ((px["TNX"].shift(1) >= 4.25) | (tnx_chg >= 1.50)).fillna(False).astype(float) * 6.0
        p4_bb = (cr_rank >= 75.0).fillna(False).astype(float) * 3.0
        p4_liq = (cr_rank >= 80.0).fillna(False).astype(float) * 3.0

    rsp_spy = px["RSP"] / px["SPY"]
    p2_br = (((rsp_spy <= rsp_spy.rolling(63).max() * 0.97) & (rsp_spy < rsp_spy.rolling(50).mean())) | (rsp_spy < rsp_spy.rolling(200).mean())).fillna(False).astype(float) * 8.0
    can_brk = pd.Series(0.0, index=days)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in c_all.columns and not c_all[tk].dropna().empty:
            cs = align(c_all[tk])
            can_brk += ((cs < cs.rolling(200).mean()) | ((cs / cs.rolling(252, min_periods=20).max() - 1.0) <= -0.08)).fillna(False).astype(float)
    p4_bizd = (px["BIZD"] < px["BIZD"].rolling(50).mean()).fillna(False).astype(float) * 4.0
    v42_pct = (((p2_br + (can_brk * 3.0).clip(upper=12.0) + p4_real + p4_bizd + p4_bb + p4_liq) / 36.0) * 100.0).fillna(0.0).values
    dial_mult = np.clip(1.0 - 0.75 * np.maximum(0.0, v42_pct - 50.0) / 50.0, 0.25, 1.0)

    # Shared Credit Primitives
    cr_dd63 = hyg_ief / hyg_ief.rolling(63).max() - 1.0
    cr_dd20_min = cr_dd63.rolling(20).min().fillna(0.0).values
    cr_h5 = (hyg_ief > hyg_ief.rolling(5).mean()).fillna(False).values
    cr_h10 = (hyg_ief > hyg_ief.rolling(10).mean()).fillna(False).values
    cr_shock_5d = hyg_ief.pct_change(5).fillna(0.0).values
    cred_shock = (cr_shock_5d <= -0.025)
    vix_arr = px["VIX"].values

    # --------------------------------------------------------------------------
    # COMPUTE ALL 16 STANDALONE ASSET SIGNALS
    # --------------------------------------------------------------------------
    # 1. QQQ
    q_200 = _sma_buf_gate(px["QQQ"], 200, 0.98)
    sig_qqq = q_200.astype(float) * dial_mult
    st_qqq = np.where(~q_200, "OFF", np.where(dial_mult < 0.99, "DIAL", "ON"))

    # 2. GLD
    g_200 = _sma_buf_gate(px["GLD"], 200, 0.98)
    sig_gld = g_200.astype(float)
    st_gld = np.where(g_200, "ON", "OFF")

    # 3. ZROZ
    z_210 = (px["ZROZ"] > px["ZROZ"].rolling(210).mean()).fillna(False).values
    sig_zroz = z_210.astype(float)
    st_zroz = np.where(z_210, "ON", "OFF")

    # 4. ANGL
    a_200 = _sma_buf_gate(px["ANGL"], 200, 0.98)
    a_f1, a_lat = _build_latch(
        a_200,
        (cr_dd20_min <= -0.08) & cr_h5 & (px["ANGL"] > px["ANGL"].rolling(10).mean()).fillna(False).values,
        (px["ANGL"] < px["ANGL"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    a_fast = cred_shock | ((vix_arr >= 25.0) & (px["ANGL"] < px["ANGL"].rolling(20).mean()).fillna(False).values)
    a_ob, a_rv20, a_r2, a_r14, a_ibs = _vol_ob_cutter(px["ANGL"], c_all, h_all, l_all, days, "HYG", 12.0)
    sig_angl = np.where(a_fast | a_ob, 0.0, a_f1.astype(float))
    st_angl = np.where(a_fast & a_f1, "FAST", np.where(a_ob & a_f1, "OB", np.where(a_lat, "LATCH", np.where(a_f1, "ON", "OFF"))))

    # 5. BIZD (Patched: HYG/IEF > 50D + Self 200D+2% Buf + FIX2 + FastExit + OB22)
    b_rat_ok = (hyg_ief > hyg_ief.rolling(50).mean()).fillna(False).values
    b_200 = _sma_buf_gate(px["BIZD"], 200, 0.98)
    b_f2, b_lat = _build_latch(
        b_rat_ok & b_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["BIZD"] > px["BIZD"].rolling(20).mean()).fillna(False).values,
        (px["BIZD"] < px["BIZD"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    b_fast = cred_shock | ((vix_arr >= 25.0) & (px["BIZD"] < px["BIZD"].rolling(20).mean()).fillna(False).values)
    b_ob, b_rv20, b_r2, b_r14, b_ibs = _vol_ob_cutter(px["BIZD"], c_all, h_all, l_all, days, "HYG", 22.0)
    sig_bizd = np.where(b_fast | b_ob, 0.0, b_f2.astype(float))
    st_bizd = np.where(b_fast & b_f2, "FAST", np.where(b_ob & b_f2, "OB", np.where(b_lat, "LATCH", np.where(b_f2, "ON", "OFF"))))

    # 6. IJR (IWM 200D+Buf + FIX2 + OB28)
    i_200 = _sma_buf_gate(px["IWM"], 200, 0.98)
    i_f2, i_lat = _build_latch(
        i_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["IWM"] > px["IWM"].rolling(20).mean()).fillna(False).values,
        (px["IWM"] < px["IWM"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    i_ob, i_rv20, i_r2, i_r14, i_ibs = _vol_ob_cutter(px["IWM"], c_all, h_all, l_all, days, "IWM", 28.0)
    sig_ijr = np.where(i_ob, 0.0, i_f2.astype(float))
    st_ijr = np.where(i_ob & i_f2, "OB", np.where(i_lat, "LATCH", np.where(i_f2, "ON", "OFF")))

    # 7. XME (200D+Buf + FIX2 + OB38)
    x_200 = _sma_buf_gate(px["XME"], 200, 0.98)
    x_f2, x_lat = _build_latch(
        x_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["XME"] > px["XME"].rolling(20).mean()).fillna(False).values,
        (px["XME"] < px["XME"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    x_ob, x_rv20, x_r2, x_r14, x_ibs = _vol_ob_cutter(px["XME"], c_all, h_all, l_all, days, "XME", 38.0)
    sig_xme = np.where(x_ob, 0.0, x_f2.astype(float))
    st_xme = np.where(x_ob & x_f2, "OB", np.where(x_lat, "LATCH", np.where(x_f2, "ON", "OFF")))

    # 8. PDBC / DBC (XME-Gated REFL 50%; also track own 200D+Buf for reference)
    pdbc_own_200 = _sma_buf_gate(px["PDBC"], 200, 0.98)
    sig_pdbc = sig_xme.copy()
    st_pdbc = st_xme.copy()

    # 9. COPX (HG=F 200D+Buf + FIX2 x Cu/Oil > 100D)
    hg_200 = _sma_buf_gate(px["HG"], 200, 0.98)
    hg_f2, hg_lat = _build_latch(
        hg_200,
        (cr_dd20_min <= -0.05) & cr_h10 & (px["HG"] > px["HG"].rolling(20).mean()).fillna(False).values,
        (px["HG"] < px["HG"].rolling(20).mean()).fillna(False).values & (~cr_h5),
    )
    cu_oil = px["HG"] / px["BNO"].replace(0, np.nan)
    cu_oil_ok = (cu_oil > cu_oil.rolling(100).mean()).fillna(True).values
    sig_copx = hg_f2.astype(float) * np.where(cu_oil_ok, 1.0, 0.5)
    st_copx = np.where(~hg_f2, "OFF", np.where(~cu_oil_ok, "HALF", np.where(hg_lat, "LATCH", "ON")))

    # 10. BNO (ST3 2-of-3: 63d, 200D+Buf, 252d)
    bno_v1 = (px["BNO"].pct_change(63) > 0).fillna(False).values
    bno_v2 = _sma_buf_gate(px["BNO"], 200, 0.98)
    bno_v3 = (px["BNO"].pct_change(252) > 0).fillna(False).values
    bno_votes = bno_v1.astype(int) + bno_v2.astype(int) + bno_v3.astype(int)
    bno_st3 = (bno_votes >= 2)
    sig_bno = bno_st3.astype(float)
    st_bno = np.where(bno_st3, "ON", "OFF")

    # 11. GDX Crisis Sniper (BNO ST3 OFF + VIX >= 32 Rollover)
    vix_max10 = px["VIX"].rolling(10).max().fillna(0.0).values
    vix_lt_s5 = (px["VIX"] < px["VIX"].rolling(5).mean()).fillna(False).values
    vix_roll = (vix_max10 >= 32.0) & vix_lt_s5
    sig_gdx, g_on, g_days, b_strk = np.zeros(n, dtype=float), False, 0, 0
    for i in range(200, n):
        b_strk = b_strk + 1 if bno_st3[i] else 0
        if not g_on and (not bno_st3[i]) and vix_roll[i]:
            g_on, g_days = True, 0
        elif g_on:
            g_days += 1
            if b_strk >= 5 or g_days >= 378:
                g_on = False
        sig_gdx[i] = 1.0 if g_on else 0.0
    st_gdx = np.where(sig_gdx > 0, "SNIPER", "OFF")

    # 12. SMH (LT1 200D+Buf)
    smh_200 = _sma_buf_gate(px["SMH"], 200, 0.98)
    sig_smh = smh_200.astype(float)
    st_smh = np.where(smh_200, "ON", "OFF")

    # 13–15. XLE, SLV, BTC (200D+2% Buf)
    xle_200 = _sma_buf_gate(px["XLE"], 200, 0.98)
    slv_200 = _sma_buf_gate(px["SLV"], 200, 0.98)
    btc_200 = np.where(days >= btc_valid_start, _sma_buf_gate(px["BTC"].fillna(0.0), 200, 0.98), False)

    # 16. USDU (Dual MA 50>200 & Px>50 + ^FVX>75D x Weekly VT6 w/ 10% Deadband)
    fvx_s75 = px["FVX"].rolling(75).mean().values
    fvx_up = (px["FVX"].values > fvx_s75)
    us_s50, us_s200 = px["USDU"].rolling(50).mean().values, px["USDU"].rolling(200).mean().values
    us_dual = (us_s50 > us_s200) & (px["USDU"].values > us_s50)
    us_vt6 = _weekly_vt(r_usdu, 6.0, 0.25)
    sig_usdu = _apply_deadband(np.where(fvx_up & us_dual, 1.0, 0.0) * us_vt6, band=0.10)
    st_usdu = np.where(sig_usdu <= 0.01, "OFF", np.where(sig_usdu < 0.99, "SCALED", "ON"))

    # --------------------------------------------------------------------------
    # PACKAGE STANDALONE ASSET RECORDS (SIGNAL + FACTOR CHECKLIST + AUDIT)
    # --------------------------------------------------------------------------
    def _mk_asset(num, ticker, name, group, rule_tag, price_s, sma_win, sig_arr, state_arr, factors, valid_from=None):
        w_h = pd.Series(sig_arr, index=days).astype(float).shift(1).fillna(0.0).clip(0.0, 1.0)
        bh_r = price_s.pct_change(fill_method=None).fillna(0.0)
        sys_r = (w_h * bh_r) + ((1.0 - w_h) * rf_d) - (w_h.diff().abs().fillna(0.0) * 5.0 / 10000.0)
        st_h = pd.Series(state_arr, index=days).shift(1).fillna("OFF")
        live_sig = float(sig_arr[-1])
        live_st = str(state_arr[-1])
        status_badge = "🟢 ON" if live_sig >= 0.99 else ("🟡 PARTIAL" if live_sig > 0.01 else "🔴 OFF")
        sma_s = price_s.rolling(sma_win).mean()
        return {
            "num": num,
            "ticker": ticker,
            "name": name,
            "group": group,
            "rule_tag": rule_tag,
            "status_badge": status_badge,
            "live_sig": live_sig,
            "live_state": live_st,
            "live_px": float(price_s.iloc[-1]),
            "live_sma": float(sma_s.iloc[-1]) if pd.notna(sma_s.iloc[-1]) else np.nan,
            "sma_label": f"{sma_win}D SMA",
            "factors": factors,  # list of (bool_ok, str_label)
            "price": price_s,
            "sma": sma_s,
            "sys_ret": sys_r,
            "bh_ret": bh_r,
            "exp": w_h,
            "state_held": st_h,
            "valid_from": valid_from or pd.Timestamp("2000-03-10"),
        }

    def _p_lvl(s: pd.Series, win: int = 200, buf: float = 0.98):
        c_v = float(s.iloc[-1])
        sm_v = float(s.rolling(win).mean().iloc[-1])
        return c_v, sm_v, sm_v * buf

    q_c, q_s, q_x = _p_lvl(px["QQQ"])
    g_c, g_s, g_x = _p_lvl(px["GLD"])
    z_c, z_s, _ = _p_lvl(px["ZROZ"], 210, 1.0)
    a_c, a_s, a_x = _p_lvl(px["ANGL"])
    b_c, b_s, b_x = _p_lvl(px["BIZD"])
    iw_c, iw_s, iw_x = _p_lvl(px["IWM"])
    x_c, x_s, x_x = _p_lvl(px["XME"])
    pb_c, pb_s, pb_x = _p_lvl(px["PDBC"])
    hg_c, hg_s, hg_x = _p_lvl(px["HG"])
    sm_c, sm_s, sm_x = _p_lvl(px["SMH"])
    bn_c, bn_s, bn_x = _p_lvl(px["BNO"])
    xl_c, xl_s, xl_x = _p_lvl(px["XLE"])
    sl_c, sl_s, sl_x = _p_lvl(px["SLV"])
    bt_c, bt_s, bt_x = _p_lvl(px["BTC"].dropna())
    hy_r_now = float(hyg_ief.iloc[-1])
    hy_s50_now = float(hyg_ief.rolling(50).mean().iloc[-1])
    cu_oil_now = float(cu_oil.iloc[-1])
    cu_oil_s100 = float(cu_oil.rolling(100).mean().iloc[-1])

    assets = [
        _mk_asset(1, "QQQ", "Nasdaq-100", "Equities & Credit", "200D+2% Buf × v4.2 Dial", px["QQQ"], 200, sig_qqq, st_qqq, [
            (q_200[-1], f"200D+2% Buf: `${q_c:.2f}` (Enter `>${q_s:.2f}` | Exit `<${q_x:.2f}`)"),
            (v42_pct[-1] < 50.0, f"v4.2 Structural Dial: `{dial_mult[-1]*100:.0f}%` size (Score `{v42_pct[-1]:.1f}%`, `<50%` = full)"),
        ]),
        _mk_asset(2, "GLD", "Gold Bullion (GLD / GLDM)", "Metals & Energy", "200D+2% Buf", px["GLD"], 200, sig_gld, st_gld, [
            (g_200[-1], f"200D+2% Buf: `${g_c:.2f}` (Enter `>${g_s:.2f}` | Exit `<${g_x:.2f}`)"),
        ]),
        _mk_asset(3, "ZROZ", "Long Zero-Coupon Treasuries", "Equities & Credit", "210D SMA", px["ZROZ"], 210, sig_zroz, st_zroz, [
            (z_210[-1], f"210D SMA: `${z_c:.2f}` vs `${z_s:.2f}`"),
        ]),
        _mk_asset(4, "ANGL", "Fallen Angel High-Yield Bonds", "Equities & Credit", "200D + FIX1 + FastExit + OB12", px["ANGL"], 200, sig_angl, st_angl, [
            (a_200[-1], f"200D+2% Buf: `${a_c:.2f}` (Enter `>${a_s:.2f}` | Exit `<${a_x:.2f}`)"),
            (a_lat[-1], f"FIX1 Latch (HYG/IEF 63d DD ≤ -8% [{cr_dd20_min[-1]*100:.1f}%] + 5D Heal {_chk(cr_h5[-1])})"),
            (not a_fast[-1], f"FastExit Clear (5d Credit `{cr_shock_5d[-1]*100:+.1f}%` > -2.5% & VIX `{vix_arr[-1]:.1f}` < 25 / >20D)"),
            (not a_ob[-1], f"OB12 Vol-Cutter Clear (`RV20 {a_rv20[-1]:.1f}%` vs `12%` | `RSI2 {a_r2[-1]:.0f}` | `RSI14 {a_r14[-1]:.0f}` | `IBS {a_ibs[-1]:.2f}`)"),
        ]),
        _mk_asset(5, "BIZD", "Public BDCs (Private Credit)", "Equities & Credit", "HYG/IEF>50D + Self200D + FIX2 + Fast + OB22", px["BIZD"], 200, sig_bizd, st_bizd, [
            (b_rat_ok[-1], f"HYG/IEF > 50D SMA (`{hy_r_now:.3f}` vs `{hy_s50_now:.3f}`)"),
            (b_200[-1], f"Self 200D+2% Buf (Patched): `${b_c:.2f}` (Enter `>${b_s:.2f}` | Exit `<${b_x:.2f}`)"),
            (b_lat[-1], f"FIX2 Latch (HYG/IEF 63d DD ≤ -5% [{cr_dd20_min[-1]*100:.1f}%] + 10D Heal {_chk(cr_h10[-1])})"),
            (not b_fast[-1], f"FastExit Clear (5d Credit `{cr_shock_5d[-1]*100:+.1f}%` & VIX `{vix_arr[-1]:.1f}`)"),
            (not b_ob[-1], f"OB22 Vol-Cutter Clear (`RV20 {b_rv20[-1]:.1f}%` vs `22%` | `RSI2 {b_r2[-1]:.0f}` | `RSI14 {b_r14[-1]:.0f}`)"),
        ]),
        _mk_asset(6, "IJR", "U.S. Small Caps (IWM-Gated)", "Equities & Credit", "IWM 200D + FIX2 + OB28", px["IJR"], 200, sig_ijr, st_ijr, [
            (i_200[-1], f"IWM 200D+2% Buf: `${iw_c:.2f}` (Enter `>${iw_s:.2f}` | Exit `<${iw_x:.2f}`)"),
            (i_lat[-1], f"FIX2 Latch (HYG/IEF 63d DD ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
            (not i_ob[-1], f"OB28 Vol-Cutter Clear (`RV20 {i_rv20[-1]:.1f}%` vs `28%` | `RSI2 {i_r2[-1]:.0f}` | `RSI14 {i_r14[-1]:.0f}`)"),
        ]),
        _mk_asset(7, "PDBC", "Broad Commodities (PDBC / DBC)", "Metals & Energy", "REFL 50% (XME-Gated)", px["PDBC"], 200, sig_pdbc, st_pdbc, [
            (sig_xme[-1] > 0, f"Primary Gate — XME Signal ON (`{st_xme[-1]}`)"),
            (pdbc_own_200[-1], f"Reference — Own 200D+2% Buf: `${pb_c:.2f}` (Enter `>${pb_s:.2f}` | Exit `<${pb_x:.2f}`)"),
        ]),
        _mk_asset(8, "XME", "Metals & Mining", "Metals & Energy", "200D + FIX2 + OB38", px["XME"], 200, sig_xme, st_xme, [
            (x_200[-1], f"200D+2% Buf: `${x_c:.2f}` (Enter `>${x_s:.2f}` | Exit `<${x_x:.2f}`)"),
            (x_lat[-1], f"FIX2 Latch (HYG/IEF 63d DD ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
            (not x_ob[-1], f"OB38 Vol-Cutter Clear (`RV20 {x_rv20[-1]:.1f}%` vs `38%` | `RSI2 {x_r2[-1]:.0f}` | `RSI14 {x_r14[-1]:.0f}`)"),
        ]),
        _mk_asset(9, "COPX", "Copper Miners (HG=F Gated)", "Metals & Energy", "HG 200D + FIX2 × Cu/Oil 100D", px["COPX"], 200, sig_copx, st_copx, [
            (hg_200[-1], f"HG=F Copper 200D+2% Buf: `${hg_c:.2f}` (Enter `>${hg_s:.2f}` | Exit `<${hg_x:.2f}`)"),
            (hg_lat[-1], f"FIX2 Latch on Copper (HYG/IEF 63d DD ≤ -5% + 10D Heal {_chk(cr_h10[-1])})"),
            (cu_oil_ok[-1], f"Cu/Oil > 100D Margin Gate (`{cu_oil_now:.4f}` vs `{cu_oil_s100:.4f}` — Fail = 50% size)"),
        ]),
        _mk_asset(10, "GDX", "Gold Miners Crisis Sniper", "Metals & Energy", "BNO ST3 OFF + VIX ≥ 32 Rollover", px["GDX"], 200, sig_gdx, st_gdx, [
            (not bno_st3[-1], f"BNO ST3 Oil Filter OFF (`{int(bno_votes[-1])}/3` oil votes — `<2` required to arm)"),
            (vix_max10[-1] >= 32.0, f"VIX 10d Peak ≥ 32 (`{vix_max10[-1]:.1f}` | Spot `{vix_arr[-1]:.1f}`)"),
            (vix_lt_s5[-1], f"VIX Rollover Below 5D SMA (`{vix_arr[-1]:.1f}` < `{float(px['VIX'].rolling(5).mean().iloc[-1]):.1f}`)"),
            (sig_gdx[-1] > 0, f"Sniper Position Active (Hold: `{g_days}/378d` | BNO Streak: `{b_strk}/5d`)"),
        ]),
        _mk_asset(11, "SMH", "Semiconductors (SMH / SOXX)", "Equities & Credit", "LT1 200D+2% Buf (No FIX2)", px["SMH"], 200, sig_smh, st_smh, [
            (smh_200[-1], f"LT1 200D+2% Buf: `${sm_c:.2f}` (Enter `>${sm_s:.2f}` | Exit `<${sm_x:.2f}`)"),
        ]),
        _mk_asset(12, "BNO", "Brent Crude Oil (ST3 Filter)", "Metals & Energy", "ST3 2-of-3 (63d / 200D / 252d)", px["BNO"], 200, sig_bno, st_bno, [
            (bno_v1[-1], f"Vote 1 — 63d Return > 0% (`{float(px['BNO'].pct_change(63).iloc[-1]*100):+.1f}%`)"),
            (bno_v2[-1], f"Vote 2 — 200D+2% Buf: `${bn_c:.2f}` (Enter `>${bn_s:.2f}` | Exit `<${bn_x:.2f}`)"),
            (bno_v3[-1], f"Vote 3 — 252d Return > 0% (`{float(px['BNO'].pct_change(252).iloc[-1]*100):+.1f}%`)"),
            (bno_st3[-1], f"Composite ≥ 2/3 Votes (`{int(bno_votes[-1])}/3` — Blocks GDX Sniper when ON)"),
        ]),
        _mk_asset(13, "XLE", "Energy Equities", "Hard Assets & FX", "200D+2% Buf", px["XLE"], 200, xle_200.astype(float), np.where(xle_200, "ON", "OFF"), [
            (xle_200[-1], f"200D+2% Buf: `${xl_c:.2f}` (Enter `>${xl_s:.2f}` | Exit `<${xl_x:.2f}`)"),
        ]),
        _mk_asset(14, "SLV", "Silver", "Hard Assets & FX", "200D+2% Buf", px["SLV"], 200, slv_200.astype(float), np.where(slv_200, "ON", "OFF"), [
            (slv_200[-1], f"200D+2% Buf: `${sl_c:.2f}` (Enter `>${sl_s:.2f}` | Exit `<${sl_x:.2f}`)"),
        ]),
        _mk_asset(15, "BTC", "Bitcoin (BTC-USD / IBIT)", "Hard Assets & FX", "200D+2% Buf (2015+)", px["BTC"], 200, btc_200.astype(float), np.where(btc_200, "ON", "OFF"), [
            (btc_200[-1], f"200D+2% Buf: `${bt_c:,.0f}` (Enter `>${bt_s:,.0f}` | Exit `<${bt_x:,.0f}`)"),
        ], valid_from=btc_valid_start),
        _mk_asset(16, "USDU", "U.S. Dollar Bullish", "Hard Assets & FX", "Dual MA + ^FVX>75D × Wkly VT6", px["USDU"], 200, sig_usdu, st_usdu, [
            (us_s50[-1] > us_s200[-1], f"50D SMA > 200D SMA (`${us_s50[-1]:.2f}` vs `${us_s200[-1]:.2f}`)"),
            (px["USDU"].iloc[-1] > us_s50[-1], f"Price > 50D SMA (`${float(px['USDU'].iloc[-1]):.2f}` vs `${us_s50[-1]:.2f}`)"),
            (fvx_up[-1], f"5Y Yield (`^FVX`) > 75D SMA (`{float(px['FVX'].iloc[-1]):.2f}%` vs `{fvx_s75[-1]:.2f}%`)"),
            (sig_usdu[-1] > 0.01, f"Weekly VT6 Exposure (10% Deadband): `{sig_usdu[-1]*100:.0f}%` (Raw VT6: `{us_vt6[-1]*100:.0f}%`)"),
        ]),
    ]

    return {
        "as_of": days[-1].strftime("%Y-%m-%d"),
        "next_session": (days[-1] + _NYSE_BDAY).strftime("%Y-%m-%d"),
        "days": days,
        "rf_d": rf_d,
        "fred_ok": fred_ok,
        "assets": assets,
    }


# ==============================================================================
# 3. ALTAIR STANDALONE SIGNAL CHART BUILDER
# ==============================================================================
_SIG_STYLES = {
    "ON":     ("Enter Trend (ON)",     "#22C55E", "triangle-up"),
    "LATCH":  ("Enter FIX Latch",      "#A855F7", "diamond"),
    "SNIPER": ("Enter Crisis Sniper",  "#A855F7", "diamond"),
    "DIAL":   ("v4.2 Dial Scale",      "#38BDF8", "triangle-down"),
    "HALF":   ("Cu/Oil 50% Cap",       "#38BDF8", "triangle-down"),
    "SCALED": ("VT6 Vol Scaled",       "#38BDF8", "diamond"),
    "OB":     ("OB Vol-Cutter Exit",   "#F59E0B", "triangle-down"),
    "FAST":   ("FastExit (Shock/VIX)", "#FB7185", "square"),
    "OFF":    ("Exit to Cash",         "#EF4444", "circle"),
}


def _build_asset_chart(asset: dict, w_start: pd.Timestamp, use_log: bool = True):
    eff_start = max(w_start, asset["valid_from"])
    p_s = asset["price"].loc[eff_start:].dropna()
    s_s = asset["sma"].reindex(p_s.index)
    st_s = asset["state_held"].reindex(p_s.index).fillna("OFF")

    df_p = pd.DataFrame({"Date": p_s.index, "Price": p_s.values, "SMA": s_s.values})
    if use_log:
        df_p = df_p[df_p["Price"] > 0].copy()
        df_p.loc[df_p["SMA"] <= 0, "SMA"] = np.nan

    chg = (st_s != st_s.shift(1))
    if len(chg) > 0:
        chg.iloc[0] = False
    ev_rows = []
    for dt in st_s.index[chg]:
        pv = float(p_s.loc[dt])
        if use_log and pv <= 0:
            continue
        lbl, _, _ = _SIG_STYLES.get(str(st_s.loc[dt]), _SIG_STYLES["OFF"])
        ev_rows.append({"Date": dt, "Price": pv, "Signal": lbl})

    y_sc = alt.Scale(type="log", zero=False) if use_log else alt.Scale(zero=False)
    base = alt.Chart(df_p).encode(x=alt.X("Date:T", title=None))
    p_ln = base.mark_line(color="#E2E8F0", strokeWidth=1.6).encode(
        y=alt.Y("Price:Q", scale=y_sc, title="Price ($)"),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Price:Q", format=",.2f")],
    )
    s_ln = base.mark_line(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1.2, opacity=0.8).encode(
        y=alt.Y("SMA:Q", scale=y_sc),
        tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("SMA:Q", title=asset["sma_label"], format=",.2f")],
    )
    if not ev_rows:
        return (p_ln + s_ln).properties(height=300).interactive()

    ev_df = pd.DataFrame(ev_rows)
    lbl_meta = {v[0]: (v[1], v[2]) for v in _SIG_STYLES.values()}
    present = [k for k in lbl_meta if k in set(ev_df["Signal"])]
    pts = (
        alt.Chart(ev_df)
        .mark_point(filled=True, size=88, opacity=0.95, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x="Date:T",
            y=alt.Y("Price:Q", scale=y_sc),
            color=alt.Color("Signal:N", scale=alt.Scale(domain=present, range=[lbl_meta[k][0] for k in present]), legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("Signal:N", scale=alt.Scale(domain=present, range=[lbl_meta[k][1] for k in present]), legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), "Signal:N", alt.Tooltip("Price:Q", format=",.2f")],
        )
    )
    return (p_ln + s_ln + pts).properties(height=320).interactive()


# ==============================================================================
# 4. MAIN STREAMLIT TAB RENDERER (NO PORTFOLIO LOGIC — PURE SIGNAL MONITOR)
# ==============================================================================
def render_asset_signals_tab():
    pack = load_and_eval_all_assets()
    assets = pack["assets"]
    days, rf_d = pack["days"], pack["rf_d"]

    st.header("Full-Stack Standalone Asset Signals (All 16 Engines)")
    st.caption(
        f"As of Close **{pack['as_of']}** (Next Session: **{pack['next_session']}**) • "
        f"Individual asset ON/OFF monitor & factor checklists — standalone only, no portfolio weighting."
        + ("" if pack["fred_ok"] else " • FRED timed out (Yahoo-native fallback active for QQQ v4.2 dial).")
    )

    n_on = sum(1 for a in assets if a["live_sig"] >= 0.99)
    n_part = sum(1 for a in assets if 0.01 < a["live_sig"] < 0.99)
    n_off = sum(1 for a in assets if a["live_sig"] <= 0.01)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Full ON (100%)", f"{n_on} / {len(assets)}")
    m2.metric("Partial / Scaled", f"{n_part} / {len(assets)}")
    m3.metric("OFF (Cash)", f"{n_off} / {len(assets)}")
    m4.metric("Signal Date", pack["as_of"])

    tab_live, tab_audit = st.tabs(["Live Status & Factor Checklists", "Audit: Performance & Charts"])

    # ==========================================================================
    # TAB 1: CLEAN ON/OFF BOARD + INDIVIDUAL FACTOR CHECKLISTS
    # ==========================================================================
    with tab_live:
        board_rows = []
        for a in assets:
            px_fmt = f"${a['live_px']:,.0f}" if a["ticker"] == "BTC" else f"${a['live_px']:,.2f}"
            sma_fmt = (f"${a['live_sma']:,.0f}" if a["ticker"] == "BTC" else f"${a['live_sma']:,.2f}") if pd.notna(a["live_sma"]) else "—"
            board_rows.append({
                "#": a["num"],
                "Asset": a["ticker"],
                "Name": a["name"],
                "Status": a["status_badge"],
                "Signal %": f"{a['live_sig']*100:.0f}%",
                "State": a["live_state"],
                "Last Price": px_fmt,
                "Primary SMA": f"{sma_fmt} ({a['sma_label']})",
                "Rule Stack": a["rule_tag"],
            })
        st.dataframe(pd.DataFrame(board_rows), use_container_width=True, hide_index=True)

        st.divider()
        f1, f2 = st.columns([1.4, 1.6])
        status_flt = f1.radio("Filter Checklists", ["All 16", "ON / Partial Only", "OFF Only"], horizontal=True, key="as_st_flt")
        group_flt = f2.radio("Group", ["All Groups", "Equities & Credit", "Metals & Energy", "Hard Assets & FX"], horizontal=True, key="as_grp_flt")

        filtered = [
            a for a in assets
            if (status_flt == "All 16" or (status_flt == "ON / Partial Only" and a["live_sig"] > 0.01) or (status_flt == "OFF Only" and a["live_sig"] <= 0.01))
            and (group_flt == "All Groups" or a["group"] == group_flt)
        ]

        cols = st.columns(2)
        for idx, a in enumerate(filtered):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{a['num']}. {a['ticker']} — {a['name']}** &nbsp;|&nbsp; {a['status_badge']} (`{a['live_sig']*100:.0f}%` • `{a['live_state']}`)")
                    st.caption(a["rule_tag"])
                    lines = [f"- {_chk(ok)} {txt}" for ok, txt in a["factors"]]
                    st.markdown("\n".join(lines))

    # ==========================================================================
    # TAB 2: STANDALONE AUDIT — PERFORMANCE SCORECARD & INTERACTIVE CHARTS
    # ==========================================================================
    with tab_audit:
        ac1, ac2 = st.columns([3.0, 1.0])
        zoom = ac1.radio(
            "Audit Window",
            ["Last 2 Years", "2020–Present", "2010–Present", "2000–Present"],
            index=1,
            horizontal=True,
            key="as_aud_zoom",
        )
        use_log = ac2.checkbox("Log Price Scale", value=True, key="as_aud_log")

        if zoom == "Last 2 Years":
            w_start = days[-min(504, len(days))]
        elif zoom == "2020–Present":
            w_start = pd.Timestamp("2020-01-01")
        elif zoom == "2010–Present":
            w_start = pd.Timestamp("2010-01-01")
        else:
            w_start = pd.Timestamp("2000-03-10")

        st.markdown(f"#### Standalone Performance Scorecard ({zoom} — 100% Asset When ON, T-Bills When OFF, 5 bps Slip)")
        audit_rows = []
        for a in assets:
            eff_s = max(w_start, a["valid_from"])
            r_sys = a["sys_ret"].loc[eff_s:]
            r_bh = a["bh_ret"].loc[eff_s:]
            rf_w = rf_d.loc[eff_s:]
            m_s = _calc_metrics(r_sys, rf_w)
            m_b = _calc_metrics(r_bh, rf_w)
            yrs = max(len(r_sys) / 252.0, 0.1)
            st_w = a["state_held"].loc[eff_s:]
            flips = int((st_w != st_w.shift(1)).sum())
            audit_rows.append({
                "#": a["num"],
                "Asset": a["ticker"],
                "Status": a["status_badge"],
                "Sys CAGR%": round(m_s["CAGR%"], 2),
                "B&H CAGR%": round(m_b["CAGR%"], 2),
                "Sys Sharpe": round(m_s["Sharpe"], 2),
                "Sys MaxDD%": round(m_s["MaxDD%"], 1),
                "B&H MaxDD%": round(m_b["MaxDD%"], 1),
                "Calmar": round(m_s["Calmar"], 2),
                "In-Mkt%": round(a["exp"].loc[eff_s:].mean() * 100.0, 1),
                "Flips/Yr": round(flips / yrs, 1),
            })
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        st.divider()
        chart_mode = st.selectbox(
            "Select Assets to Chart",
            ["All 16 Assets", "Equities & Credit", "Metals & Energy", "Hard Assets & FX"] + [f"{a['num']}. {a['ticker']} — {a['name']}" for a in assets],
            index=0,
            key="as_chart_sel",
        )

        for a in assets:
            lbl_single = f"{a['num']}. {a['ticker']} — {a['name']}"
            if chart_mode not in ("All 16 Assets", a["group"], lbl_single):
                continue
            eff_s = max(w_start, a["valid_from"])
            m_s = _calc_metrics(a["sys_ret"].loc[eff_s:], rf_d.loc[eff_s:])
            m_b = _calc_metrics(a["bh_ret"].loc[eff_s:], rf_d.loc[eff_s:])
            st.markdown(
                f"#### {a['num']}. {a['ticker']} — {a['name']} &nbsp;|&nbsp; {a['status_badge']} "
                f"(`{m_s['CAGR%']:.1f}%` vs `{m_b['CAGR%']:.1f}%` B&H | `{m_s['Sharpe']:.2f}` Sh | `{m_s['MaxDD%']:.1f}%` vs `{m_b['MaxDD%']:.1f}%` DD)"
            )
            st.altair_chart(_build_asset_chart(a, w_start, use_log=use_log), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Full-Stack Asset Signal Monitor", page_icon="🧭", layout="wide")
    render_asset_signals_tab()
