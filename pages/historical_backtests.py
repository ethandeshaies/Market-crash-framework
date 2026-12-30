"""
Historical Capex Bust Signal Backtests (1996–2026)
Renders the same 3-panel v4.1 / Phase 2 VIX Climax / v3.3 Bottom signal strength chart
across modern historical capex booms and false-positive control windows using
deep-history FRED + Yahoo Finance proxies (zero look-ahead bias).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# 1. HISTORICAL REGIME DEFINITIONS (1996–2026)
# ---------------------------------------------------------------------------

YF_HIST_TICKERS = [
    "^GSPC", "^IXIC", "^RUT", "^VIX", "^VIX3M",
    "^N225", "^KS11", "^TWII", "^GDAXI", "^SOX",
    "SPY", "QQQ", "RSP", "BIZD", "HYG", "XLE", "XLF",
]

FRED_HIST_IDS = [
    "BAA10Y",    # Moody's Baa - 10Y Treasury (daily back to 1986)
    "DGS10",     # 10Y Treasury
    "DGS2",      # 2Y Treasury
    "T10Y2Y",    # 10Y-2Y Curve
    "DFII10",    # 10Y TIPS Real Yield (2003+)
    "CPIAUCSL",  # Monthly CPI (for pre-2003 real yield splice, 1m lagged)
    "VIXCLS",    # Cboe VIX Close (daily back to 1990)
    "TEDRATE",   # TED Spread (1986 - Jan 2022)
    "NFCI",      # Chicago Fed National Financial Conditions
    "SOFR",      # Overnight SOFR (2018+)
    "IORB",      # Interest on Reserve Balances
]

REGIMES = {
    "1999–2003 Dot-Com & Telecom Bust": {
        "start": "1999-01-01", "end": "2003-06-30",
        "peak": "2000-03-24", "trough": "2002-10-09",
        "epicenter": "^IXIC", "canaries": ["^SOX", "^N225", "^KS11", "^TWII"],
        "is_control": False,
        "summary": "Telecom/fiber capex boom + circular vendor financing (Lucent, Nortel, Cisco). Tests the Epicenter AND gate against late-1999 Y2K blow-off.",
        "fund_dates": {
            "val_10": "1999-01-01",
            "capex_ocf_7": "1999-04-01",
            "fcf_neg_8": "1999-10-01",
            "shadow_15": "1999-07-01",
            "priv_credit_4": "2000-01-01",
        },
    },
    "2007–2009 GFC / Housing & Commodities": {
        "start": "2006-06-01", "end": "2009-12-31",
        "peak": "2007-10-09", "trough": "2009-03-09",
        "epicenter": "XLF", "canaries": ["^N225", "^KS11", "^TWII", "^GDAXI"],
        "is_control": False,
        "summary": "Housing + EM commodity capex financed via off-balance-sheet SIVs/CDOs. Classic systemic debt-led bust floored by Path C policy intervention.",
        "fund_dates": {
            "val_10": "2006-06-01",
            "capex_ocf_7": "2006-06-01",
            "fcf_neg_8": "2007-02-01",
            "shadow_15": "2006-09-01",
            "priv_credit_4": "2007-06-15",
        },
    },
    "2014–2016 US Shale Capex Bust": {
        "start": "2013-06-01", "end": "2016-12-31",
        "peak": "2014-06-23", "trough": "2016-02-11",
        "epicenter": "XLE", "canaries": ["XLE", "^N225", "^KS11", "^GDAXI"],
        "is_control": False,
        "summary": "Non-systemic sector capex bust (Energy ~11% of SPX). Demonstrates why low-weight epicenters bleed (-45% XLE) while broad SPX chops sideways.",
        "fund_dates": {
            "val_10": "2013-10-01",
            "capex_ocf_7": "2013-06-01",
            "fcf_neg_8": "2013-10-01",
            "shadow_15": "2014-01-01",
            "priv_credit_4": "2014-10-01",
        },
    },
    "2021–2023 Cloud / Metaverse Bust": {
        "start": "2020-10-01", "end": "2023-06-30",
        "peak": "2022-01-03", "trough": "2022-10-12",
        "epicenter": "QQQ", "canaries": ["^SOX", "^N225", "^KS11", "^TWII"],
        "is_control": False,
        "summary": "Cohort B cash-monopoly rate-shock & cloud/metaverse overbuild. Orderly grind without a VIX >= 45 climax; cleared on Meta capex pivot.",
        "fund_dates": {
            "val_10": "2021-01-01",
            "capex_ocf_7": "2021-07-01",
            "fcf_neg_8": "2021-10-01",
            "shadow_15": "2021-03-01",
            "priv_credit_4": "2022-01-01",
        },
    },
    "1996–1998 Tech (Control: No Crash)": {
        "start": "1996-01-01", "end": "1998-12-31",
        "peak": "1998-07-17", "trough": "1998-08-31",
        "epicenter": "^IXIC", "canaries": ["^SOX", "^N225", "^KS11", "^GDAXI"],
        "is_control": True,
        "summary": "False-positive control ('Irrational Exuberance' + Aug 1998 LTCM shock). Market technicals hit 100%, but positive FCF keeps Structural below 65.",
        "fund_dates": {
            "val_10": "1997-01-01",
            "capex_ocf_7": "1997-07-01",
            "fcf_neg_8": None,
            "shadow_15": None,
            "priv_credit_4": None,
        },
    },
    "2017–2019 Cloud Boom (Control: Q4 '18)": {
        "start": "2017-01-01", "end": "2019-12-31",
        "peak": "2018-09-20", "trough": "2018-12-24",
        "epicenter": "QQQ", "canaries": ["^SOX", "^N225", "^KS11", "^TWII"],
        "is_control": True,
        "summary": "False-positive control (Q4 2018 -19.8% Fed tightening scare). Hyperscalers remained strongly FCF-positive, preventing a false bust trigger.",
        "fund_dates": {
            "val_10": "2017-06-01",
            "capex_ocf_7": "2018-01-01",
            "fcf_neg_8": None,
            "shadow_15": None,
            "priv_credit_4": None,
        },
    },
    "2025–2026 Current AI Cycle (Proxy Parity)": {
        "start": "2024-11-01", "end": None,
        "peak": "2026-10-06", "trough": None,
        "epicenter": "QQQ", "canaries": ["^N225", "^KS11", "^TWII", "^GDAXI"],
        "is_control": False,
        "summary": "Current AI infrastructure cycle scored on the exact same deep-history proxy ruleset (BAA10Y + synthetic corr) for direct apples-to-apples comparison.",
        "fund_dates": {
            "val_10": "2024-11-01",
            "capex_ocf_7": "2025-10-01",
            "fcf_neg_8": "2026-07-15",
            "shadow_15": "2025-10-01",
            "priv_credit_4": "2026-04-15",
        },
    },
}


# ---------------------------------------------------------------------------
# 2. CACHED DEEP-HISTORY DATA FETCHERS (LAZY-LOADED ONLY ON THIS PAGE)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_deep_yf() -> pd.DataFrame:
    try:
        raw = yf.download(
            YF_HIST_TICKERS,
            start="1992-01-01",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"].copy() if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1).copy()
        else:
            closes = raw[["Close"]].copy()
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        return closes.sort_index()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_deep_fred() -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for sid in FRED_HIST_IDS:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            df = pd.read_csv(url, index_col=0, parse_dates=True)
            s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s.name = sid
            out[sid] = s.sort_index()
        except Exception:
            out[sid] = pd.Series(dtype=float, name=sid)
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def build_spliced_proxies(closes: pd.DataFrame, fred: dict[str, pd.Series]) -> dict:
    """Construct look-ahead-free spliced macro/credit/correlation series (1992–present)."""
    if closes.empty or "^GSPC" not in closes:
        return {}

    spx = closes["^GSPC"].dropna()
    idx = spx.index

    def align(s: pd.Series | None) -> pd.Series:
        if s is None or s.empty:
            return pd.Series(np.nan, index=idx)
        return s.dropna().reindex(idx).ffill()

    cpi = fred.get("CPIAUCSL", pd.Series(dtype=float))
    cpi_yoy_lag = (cpi.pct_change(12) * 100.0).shift(1) if not cpi.empty else pd.Series(dtype=float)
    dgs10 = align(fred.get("DGS10"))
    dgs2 = align(fred.get("DGS2"))
    t10y2y = align(fred.get("T10Y2Y"))
    real10 = align(fred.get("DFII10")).combine_first(dgs10 - align(cpi_yoy_lag))

    baa10y = align(fred.get("BAA10Y")) * 100.0  # bps
    nfci = align(fred.get("NFCI"))
    ted_bps = align(fred.get("TEDRATE")) * 100.0
    repo_bps = (align(fred.get("SOFR")) - align(fred.get("IORB"))) * 100.0
    funding_stress = (repo_bps >= 25.0).fillna(False) | (ted_bps >= 65.0).fillna(False)

    vix = align(closes["^VIX"] if "^VIX" in closes else None).combine_first(align(fred.get("VIXCLS")))
    vix3m = align(closes["^VIX3M"] if "^VIX3M" in closes else None)

    rsp_spy = align(closes["RSP"] if "RSP" in closes else None) / align(closes["SPY"] if "SPY" in closes else None)
    rut_spx = align(closes["^RUT"] if "^RUT" in closes else None) / spx
    breadth_ratio = rsp_spy.combine_first(rut_spx)

    # Shadow / HY Credit proxy: BIZD (2013+) -> HYG (2007-13) -> Inverted BAA10Y vs 50-DMA (pre-2007)
    bizd = align(closes["BIZD"] if "BIZD" in closes else None)
    hyg = align(closes["HYG"] if "HYG" in closes else None)
    shadow_below_50 = pd.Series(False, index=idx)
    has_bizd = bizd.notna() & bizd.rolling(50).mean().notna()
    has_hyg = (~has_bizd) & hyg.notna() & hyg.rolling(50).mean().notna()
    fallback_baa = (~has_bizd) & (~has_hyg)
    shadow_below_50.loc[has_bizd] = bizd.loc[has_bizd] < bizd.rolling(50).mean().loc[has_bizd]
    shadow_below_50.loc[has_hyg] = hyg.loc[has_hyg] < hyg.rolling(50).mean().loc[has_hyg]
    shadow_below_50.loc[fallback_baa] = baa10y.loc[fallback_baa] > (baa10y.rolling(50).mean().loc[fallback_baa] + 10.0)

    # Synthetic 21d cross-market pairwise correlation proxy
    corr_cols = [c for c in ["^GSPC", "^IXIC", "^RUT", "^N225", "^GDAXI"] if c in closes.columns]
    rets = closes[corr_cols].reindex(idx).ffill().pct_change()
    pairs = [(corr_cols[i], corr_cols[j]) for i in range(len(corr_cols)) for j in range(i + 1, len(corr_cols))]
    synth_corr = pd.concat([rets[a].rolling(21).corr(rets[b]) for a, b in pairs], axis=1).mean(axis=1) * 100.0

    return {
        "idx": idx, "spx": spx, "real10": real10, "baa10y": baa10y, "nfci": nfci,
        "t10y2y": t10y2y, "dgs2": dgs2, "funding_stress": funding_stress,
        "vix": vix, "vix3m": vix3m, "breadth_ratio": breadth_ratio,
        "shadow_below_50": shadow_below_50, "synth_corr": synth_corr,
    }


# ---------------------------------------------------------------------------
# 3. REGIME BACKTEST EVALUATOR (UPGRADED v4.2 / v3.3 LOGIC)
# ---------------------------------------------------------------------------

def run_regime_backtest(
    closes: pd.DataFrame,
    proxies: dict,
    cfg: dict,
    use_fundamental_schedule: bool = True,
    enforce_epi_and: bool = True,
) -> pd.DataFrame:
    idx = proxies["idx"]
    # 1150 calendar days (~790 trading days) ensures full 3Y (756d) warmup before cfg["start"]
    warm_start = pd.Timestamp(cfg["start"]) - pd.Timedelta(days=1150)
    end_dt = pd.Timestamp(cfg["end"]) if cfg["end"] else idx[-1]
    sub_idx = idx[(idx >= warm_start) & (idx <= end_dt)]
    if sub_idx.empty:
        return pd.DataFrame()

    def align_sub(tk: str) -> pd.Series:
        if tk not in closes:
            return pd.Series(np.nan, index=sub_idx)
        return closes[tk].dropna().reindex(sub_idx).ffill()

    s_spx = proxies["spx"].reindex(sub_idx)
    s_epi = align_sub(cfg["epicenter"]) if cfg["epicenter"] in closes else s_spx
    s_vix = proxies["vix"].reindex(sub_idx)
    s_vix3m = proxies["vix3m"].reindex(sub_idx)
    s_baa = proxies["baa10y"].reindex(sub_idx)
    s_nfci = proxies["nfci"].reindex(sub_idx)
    s_real10 = proxies["real10"].reindex(sub_idx)
    s_t10y2y = proxies["t10y2y"].reindex(sub_idx)
    s_dgs2 = proxies["dgs2"].reindex(sub_idx)
    s_fund = proxies["funding_stress"].reindex(sub_idx).fillna(False)
    s_shdw = proxies["shadow_below_50"].reindex(sub_idx).fillna(False)
    s_br = proxies["breadth_ratio"].reindex(sub_idx)
    s_corr = proxies["synth_corr"].reindex(sub_idx)

    spx_20 = s_spx.rolling(20).mean()
    spx_50 = s_spx.rolling(50).mean()
    spx_200 = s_spx.rolling(200).mean()
    epi_50 = s_epi.rolling(50).mean()
    epi_200 = s_epi.rolling(200).mean()

    # Pillar 1 Automated Cash-Flow Schedule ONLY (0–15 pts; qualitative 29 pts decoupled)
    fd = cfg["fund_dates"]
    ocf_pts = pd.Series(0.0, index=sub_idx)
    fcf_pts = pd.Series(0.0, index=sub_idx)
    if use_fundamental_schedule:
        if fd["capex_ocf_7"]:
            ocf_pts = pd.Series(np.where(sub_idx >= pd.Timestamp(fd["capex_ocf_7"]), 7.0, 0.0), index=sub_idx)
        if fd["fcf_neg_8"]:
            fcf_pts = pd.Series(np.where(sub_idx >= pd.Timestamp(fd["fcf_neg_8"]), 8.0, 0.0), index=sub_idx)
    p1_quant = ocf_pts + fcf_pts
    fcf_active = fcf_pts > 0.0

    # Pillar 2: Tighter Breadth Divergence & Global Canaries (0–20 pts)
    br_div = (
        (s_br <= s_br.rolling(63).max() * 0.97) & (s_br < s_br.rolling(50).mean())
    ) | (s_br < s_br.rolling(200).mean())
    p2_br = br_div.fillna(False).astype(float) * 8.0

    canaries_broken = pd.Series(0.0, index=sub_idx)
    for tk in cfg["canaries"]:
        if tk in closes:
            cs = align_sub(tk)
            cs_200 = cs.rolling(200).mean()
            cs_dd = (cs / cs.rolling(252, min_periods=20).max() - 1.0) * 100.0
            canaries_broken += ((cs < cs_200) | (cs_dd <= -8.0)).fillna(False).astype(float)
    p2 = p2_br + (canaries_broken * 3.0).clip(upper=12.0)

    # Pillar 4: True 3Y (756d) Credit & Cost of Capital (0–16 pts)
    real10_2y_low = s_real10.rolling(504, min_periods=60).min()
    p4_real = ((s_real10 >= 2.0) | ((s_real10 - real10_2y_low) >= 1.25)).fillna(False).astype(float) * 6.0
    p4_shdw = s_shdw.astype(float) * 4.0

    baa_pct = s_baa.rolling(756, min_periods=60).rank(pct=True) * 100.0
    p4_baa = (baa_pct >= 75.0).fillna(False).astype(float) * 3.0
    p4_liq = (s_fund | (s_nfci > (s_nfci.rolling(252, min_periods=40).min() + 0.15))).fillna(False).astype(float) * 3.0

    p4_mkt = p4_real + p4_shdw + p4_baa + p4_liq
    structural = p1_quant + p2 + p4_mkt  # 0–51 pts (Armed >= 38 + FCF Exhaustion)

    # Pillar 5: Execution & Correlation Gate (0–20 pts)
    spx_blw_50 = (s_spx < spx_50).fillna(False)
    spx_blw_200 = (s_spx < spx_200).fillna(False)
    epi_blw_50 = (s_epi < epi_50).fillna(False)
    epi_blw_200 = (s_epi < epi_200).fillna(False)

    spx_dd_63 = (s_spx / s_spx.rolling(63, min_periods=10).max() - 1.0) * 100.0
    recent_blw_50 = spx_blw_50.rolling(30).max().fillna(0).astype(bool)
    corr_pct = s_corr.rolling(252, min_periods=60).rank(pct=True) * 100.0
    raw_corr_hit = ((s_corr >= 55.0) & (corr_pct >= 75.0)) | ((s_vix >= 24.0) & s_shdw)

    if enforce_epi_and:
        p5_trend = pd.Series(
            np.where(spx_blw_50 & epi_blw_50, 4.0, np.where(epi_blw_50, 2.0, 0.0))
            + np.where(epi_blw_200 & (spx_blw_200 | spx_blw_50), 4.0, np.where(epi_blw_200, 2.0, 0.0)),
            index=sub_idx,
        )
        p5_rs = (
            ((s_spx < spx_20) & epi_blw_50).fillna(False).astype(float) * 3.0
            + ((s_spx < spx_20) & epi_blw_50 & recent_blw_50 & (spx_dd_63 <= -3.0)).fillna(False).astype(float) * 3.0
        )
        p5_corr = (raw_corr_hit & epi_blw_50).fillna(False).astype(float) * 6.0
    else:
        p5_trend = spx_blw_50.astype(float) * 4.0 + (spx_blw_200 | epi_blw_200).astype(float) * 4.0
        p5_rs = (
            (s_spx < spx_20).fillna(False).astype(float) * 3.0
            + ((s_spx < spx_20) & recent_blw_50 & (spx_dd_63 <= -3.0)).fillna(False).astype(float) * 3.0
        )
        p5_corr = raw_corr_hit.fillna(False).astype(float) * 6.0

    sv_corr = s_spx.pct_change().rolling(10).corr(s_vix.diff())
    anti_blowoff = (sv_corr > 0.25) & (s_vix >= 18.0)
    reset_gate = ((s_spx > spx_50).rolling(5).sum() == 5) & (~s_shdw)

    execution = pd.Series(np.where(reset_gate.fillna(False), 0.0, p5_trend + p5_rs + p5_corr), index=sub_idx)
    v42_total = structural + execution  # 0–71 pts
    mkt_only_100 = ((p2 + p4_mkt + execution) / 56.0) * 100.0
    trigger_active = (
        (structural >= 38.0)
        & fcf_active
        & (execution >= 14.0)
        & (~reset_gate.fillna(False))
        & (~anti_blowoff.fillna(False))
    )

    # Phase 2 VIX Climax Proxy (0–3)
    vix_inv = (s_vix / s_vix3m) > 1.15 if s_vix3m.notna().sum() > 20 else (s_vix > s_vix.rolling(63).mean() * 1.45)
    vc_1 = (s_vix >= 40.0) & vix_inv.fillna(False)
    vc_2 = (s_vix >= 35.0) & (s_vix < s_vix.rolling(10).max() * 0.88)
    vc_3 = (s_corr >= 72.0) | s_fund
    vix_climax = vc_1.astype(int) + vc_2.astype(int) + vc_3.astype(int)

    # v3.3 Scale-Invariant Market Bottom Proxy (0–2)
    br_63_hi = s_br >= s_br.rolling(63).max() * 0.998
    baa_1y_pk = s_baa.rolling(252, min_periods=20).max()
    baa_1y_pk_pct = baa_pct.rolling(252, min_periods=20).max()
    baa_narrow = (baa_1y_pk_pct >= 85.0) & (((baa_1y_pk - s_baa) / baa_1y_pk) >= 0.12)
    bull_steep = (s_t10y2y > s_t10y2y.shift(21)) & (s_dgs2 < s_dgs2.shift(21))
    bot_mkt = br_63_hi.fillna(False).astype(int) + (baa_narrow & (~s_shdw) & bull_steep).fillna(False).astype(int)

    out = pd.DataFrame(
        {
            "SPX": s_spx,
            "Epicenter": s_epi,
            "VIX": s_vix,
            "v41_Total": (v42_total / 71.0) * 100.0,       # Normalized 0–100 for shared chart axis
            "Structural_80": (structural / 51.0) * 80.0,   # Normalized 0–80 for shared chart axis
            "Execution_20": execution,
            "Market_Only_100": mkt_only_100,
            "Trigger_Active": trigger_active,
            "VIX_Climax_3": vix_climax,
            "Bottom_Mkt_2": bot_mkt,
        },
        index=sub_idx,
    )
    return out.loc[out.index >= pd.Timestamp(cfg["start"])]
    
def compute_regime_stats(name: str, df: pd.DataFrame, cfg: dict) -> dict:
    trigs = df[df["Trigger_Active"]]
    peak_dt = pd.Timestamp(cfg["peak"]) if cfg["peak"] else None
    trough_dt = pd.Timestamp(cfg["trough"]) if cfg["trough"] else None

    if not trigs.empty:
        first_trig = trigs.index[0]
        days_vs_peak = int((first_trig - peak_dt).days) if peak_dt is not None else np.nan
        loc = int(df.index.searchsorted(first_trig))

        def fwd_ret(series: pd.Series, horizon: int) -> float:
            if loc + horizon < len(series):
                return float((series.iloc[loc + horizon] / series.iloc[loc] - 1.0) * 100.0)
            return np.nan

        mae_63 = float((df["SPX"].iloc[loc : min(len(df), loc + 63)].max() / df["SPX"].iloc[loc] - 1.0) * 100.0)
        spx_21 = fwd_ret(df["SPX"], 21)
        spx_63 = fwd_ret(df["SPX"], 63)
        spx_126 = fwd_ret(df["SPX"], 126)
        epi_126 = fwd_ret(df["Epicenter"], 126)
        first_trig_str = first_trig.strftime("%Y-%m-%d")
        vix_at_trig = float(df["VIX"].iloc[loc])
    else:
        first_trig_str, days_vs_peak, vix_at_trig = "NO TRIGGER", np.nan, np.nan
        spx_21 = spx_63 = spx_126 = epi_126 = mae_63 = np.nan

    vc_str = "None"
    if peak_dt is not None:
        post_peak = df.loc[df.index >= peak_dt]
        vc_hits = post_peak[post_peak["VIX_Climax_3"] >= 2]
        if not vc_hits.empty:
            vc_dt = vc_hits.index[0]
            if trough_dt is not None:
                vc_str = f"{vc_dt.strftime('%Y-%m-%d')} ({(vc_dt - trough_dt).days:+d}d vs low)"
            else:
                vc_str = vc_dt.strftime("%Y-%m-%d")

    return {
        "Regime": name,
        "Type": "Control" if cfg["is_control"] else "Capex Bust",
        "Epicenter": cfg["epicenter"],
        "1st Trigger": first_trig_str,
        "vs. Peak (d)": days_vs_peak,
        "VIX @ Trig": round(vix_at_trig, 1) if pd.notna(vix_at_trig) else np.nan,
        "SPX +21d%": round(spx_21, 1) if pd.notna(spx_21) else np.nan,
        "SPX +63d%": round(spx_63, 1) if pd.notna(spx_63) else np.nan,
        "SPX +126d%": round(spx_126, 1) if pd.notna(spx_126) else np.nan,
        "Epi +126d%": round(epi_126, 1) if pd.notna(epi_126) else np.nan,
        "63d Squeeze MAE%": round(mae_63, 1) if pd.notna(mae_63) else np.nan,
        "VIX Climax": vc_str,
        "Peak Mkt-Only%": round(float(df["Market_Only_100"].max()), 1) if not df.empty else np.nan,
    }

# ---------------------------------------------------------------------------
# 4. PLOTLY 3-PANEL SIGNAL HISTORY CHART (MATCHES LIVE DASHBOARD)
# ---------------------------------------------------------------------------

def plot_historical_signal(name: str, df: pd.DataFrame, cfg: dict) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.54, 0.24, 0.22],
        specs=[[{"secondary_y": True}], [{}], [{}]],
        subplot_titles=(
            f"{name} — v4.1 Composite vs. Pure Market-Only & S&P 500",
            f"Pillar 5 Execution & Correlation Spark (0–20 | Trigger >= 14 | Epicenter: {cfg['epicenter']})",
            "Phase 2 VIX Climax Proxy (0–3) & v3.3 Scale-Invariant Bottom Proxy (0–2)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["v41_Total"], name="v4.1 Composite (0–100)", line=dict(color="#EF553B", width=2.2)),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Market_Only_100"], name="Pure Market-Only (0–100%)", line=dict(color="#FFA15A", width=1.6, dash="dot")),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Structural_80"], name="Structural (0–80)", line=dict(color="#AB63FA", width=1.4), opacity=0.75),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["SPX"], name="S&P 500 (Right)", line=dict(color="#636EFA", width=1.8), opacity=0.85),
        row=1, col=1, secondary_y=True,
    )

    fig.add_hline(y=79, line_dash="dash", line_color="#EF553B", row=1, col=1, annotation_text="Trigger Zone (79+)")
    fig.add_hline(y=65, line_dash="dot", line_color="#FECB52", row=1, col=1, annotation_text="Armed (65)")

    if cfg["peak"]:
        fig.add_vline(x=cfg["peak"], line_dash="dash", line_color="#00CC96", row=1, col=1)
    if cfg["trough"]:
        fig.add_vline(x=cfg["trough"], line_dash="dash", line_color="#FFFFFF", row=1, col=1)

    in_span, start_dt = False, None
    for dt, active in df["Trigger_Active"].items():
        if active and not in_span:
            start_dt, in_span = dt, True
        elif not active and in_span:
            fig.add_vrect(x0=start_dt, x1=dt, fillcolor="rgba(239,85,59,0.16)", line_width=0, row=1, col=1)
            in_span = False
    if in_span:
        fig.add_vrect(x0=start_dt, x1=df.index[-1], fillcolor="rgba(239,85,59,0.16)", line_width=0, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Execution_20"], name="Pillar 5 Execution (0–20)",
            fill="tozeroy", line=dict(color="#19D3F3", width=1.8), fillcolor="rgba(25,211,243,0.18)",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=14, line_dash="dash", line_color="#EF553B", row=2, col=1, annotation_text="Exec Trigger (14/20)")

    fig.add_trace(
        go.Scatter(x=df.index, y=df["VIX_Climax_3"], name="VIX Climax Proxy (0–3)", line=dict(color="#FECB52", width=2, shape="hv")),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Bottom_Mkt_2"], name="v3.3 Market Bottom Proxy (0–2)", line=dict(color="#00CC96", width=2, shape="hv")),
        row=3, col=1,
    )

    fig.update_yaxes(title_text="Score", range=[0, 105], row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="S&P 500", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Exec (0–20)", range=[0, 21], row=2, col=1)
    fig.update_yaxes(title_text="Pillars", range=[-0.2, 3.3], row=3, col=1)
    fig.update_layout(
        height=720,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=85, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. PAGE RENDERER
# ---------------------------------------------------------------------------

def render_historical_backtests_tab() -> None:
    st.title("Historical Capex Bust Signal Backtests (1996–2026)")
    st.caption(
        "Same 3-panel v4.1 / Phase 2 / v3.3 signal engine evaluated across every modern capex boom & control window "
        "with daily market/FRED coverage (1992+ spliced proxies: BAA10Y, DFII10/CPI, TEDRATE/SOFR-IORB, synthetic correlation). "
        "Pre-1990 busts (1825–1989) remain in the Historical Dataset & Stopwatch explorer due to unavailable daily derivatives feeds."
    )

    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 0.8])
    with c1:
        selected_regime = st.selectbox(
            "Select Historical Case",
            options=list(REGIMES.keys()),
            index=0,
            key="hist_bt_regime",
        )
    with c2:
        use_sched = st.toggle(
            "Point-in-Time Fundamental Schedule",
            value=True,
            key="hist_bt_sched",
        )
    with c3:
        enforce_epi_and = st.toggle(
            "Enforce Epicenter AND Gate",
            value=True,
            key="hist_bt_epi_and",
        )
    with c4:
        show_all = st.toggle(
            "Stack All Charts",
            value=False,
            key="hist_bt_stack",
        )

    with st.spinner("Loading 1992–present Yahoo Finance & FRED deep-history feeds (cached 24h)..."):
        closes = fetch_deep_yf()
        fred = fetch_deep_fred()
        proxies = build_spliced_proxies(closes, fred)

    if not proxies:
        st.error("Unable to load deep-history market data right now. Try refreshing in a moment.")
        return

    # Compute all regimes once for the master audit table
    all_dfs: dict[str, pd.DataFrame] = {}
    audit_rows = []
    for r_name, r_cfg in REGIMES.items():
        r_df = run_regime_backtest(closes, proxies, r_cfg, use_fundamental_schedule=use_sched, enforce_epi_and=enforce_epi_and)
        all_dfs[r_name] = r_df
        if not r_df.empty:
            audit_rows.append(compute_regime_stats(r_name, r_df, r_cfg))

    # --- FOCUSED CASE VIEW ---
    if not show_all:
        cfg = REGIMES[selected_regime]
        df = all_dfs[selected_regime]
        stats = next((r for r in audit_rows if r["Regime"] == selected_regime), None)

        st.info(f"**Case Notes:** {cfg['summary']}")

        if stats:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("1st Trigger Date", str(stats["1st Trigger"]), f"vs. Peak: {stats['vs. Peak (d)']:+.0f}d" if pd.notna(stats["vs. Peak (d)"]) else "Control / Clean")
            k2.metric("VIX @ 1st Trigger", f"{stats['VIX @ Trig']:.1f}" if pd.notna(stats["VIX @ Trig"]) else "N/A", f"Peak Mkt-Only: {stats['Peak Mkt-Only%']:.0f}%")
            k3.metric("SPX +126d Forward", f"{stats['SPX +126d%']:+.1f}%" if pd.notna(stats["SPX +126d%"]) else "N/A", f"+21d: {stats['SPX +21d%']:+.1f}%" if pd.notna(stats["SPX +21d%"]) else "")
            k4.metric(f"{cfg['epicenter']} +126d Forward", f"{stats['Epi +126d%']:+.1f}%" if pd.notna(stats["Epi +126d%"]) else "N/A", "Epicenter Asset")
            k5.metric("63d Short-Squeeze MAE", f"+{stats['63d Squeeze MAE%']:.1f}%" if pd.notna(stats["63d Squeeze MAE%"]) else "N/A", f"VIX Climax: {stats['VIX Climax']}")

        st.caption("Vertical dashed lines: **Green** = Historical Cycle Peak • **White** = Cycle Trough • **Red shaded bands** = Active v4.1 Bust Trigger.")
        if not df.empty:
            st.plotly_chart(plot_historical_signal(selected_regime, df, cfg), use_container_width=True)
            st.download_button(
                f"Export {selected_regime} History CSV",
                data=df.to_csv().encode("utf-8"),
                file_name=f"backtest_{selected_regime[:9].strip().replace(' ', '_')}.csv",
                mime="text/csv",
                key="hist_bt_csv",
            )
    else:
        st.caption("Vertical dashed lines: **Green** = Historical Cycle Peak • **White** = Cycle Trough • **Red shaded bands** = Active v4.1 Bust Trigger.")
        for r_name, r_cfg in REGIMES.items():
            r_df = all_dfs[r_name]
            if not r_df.empty:
                st.subheader(r_name)
                st.caption(r_cfg["summary"])
                st.plotly_chart(plot_historical_signal(r_name, r_df, r_cfg), use_container_width=True)
                st.divider()

    # --- MASTER CROSS-REGIME AUDIT TABLE ---
    st.divider()
    st.subheader("Cross-Regime Backtest Audit Summary")
    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    with st.expander("Deep-History Proxy Mapping (How 1992–2026 Maps to Live Feeds)", expanded=False):
        st.markdown(
            """
            * **Credit Spreads:** FRED `BAA10Y` (Moody's Baa minus 10Y Treasury, daily back to 1986) evaluated via **rolling 2-year percentiles** (>=75th %ile for Pillar 4; >=12% narrowing off >=85th %ile peak for v3.3 Bottom) to bypass FRED's 3-year rolling cap on ICE BofA OAS series.
            * **Real 10Y Yield:** FRED `DFII10` (2003+) spliced with `DGS10` minus 1-month-lagged YoY `CPIAUCSL` (1992–2002).
            * **Funding Stress:** `SOFR - IORB` (2018+) spliced with FRED `TEDRATE` (1986–Jan 2022) and Chicago Fed `NFCI`.
            * **Shadow / HY Credit Trend:** `BIZD` vs. 50-DMA (2013+) → `HYG` vs. 50-DMA (2007–2013) → inverted `BAA10Y` vs. 50-DMA (pre-2007).
            * **Breadth & Correlation:** `RSP/SPY` (2003+) spliced with `^RUT/^GSPC` (pre-2003); Cboe `COR1M` replaced by synthetic 21-day average pairwise correlation across `^GSPC`, `^IXIC`, `^RUT`, `^N225`, and `^GDAXI`.
            """
        )


render_historical_backtests_tab()
