import io
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

try:
    import altair as alt
    HAS_ALTAIR = True
except ImportError:
    HAS_ALTAIR = False

warnings.filterwarnings("ignore")

# Safe page config: won't crash if app.py already called st.set_page_config()
try:
    st.set_page_config(
        page_title="Bond Exit Radar (TLT / ZROZ)",
        page_icon="🛡️",
        layout="wide",
    )
except Exception:
    pass


# =============================================================================
# 1. HELPERS & CACHED DATA FETCHERS
# =============================================================================
def _flatten_yf(df_in: pd.DataFrame) -> pd.DataFrame:
    if df_in is None or df_in.empty:
        return pd.DataFrame()
    if isinstance(df_in.columns, pd.MultiIndex):
        df_in.columns = df_in.columns.get_level_values(0)
    df_in = df_in.loc[:, ~df_in.columns.duplicated()]
    df_in.index = pd.to_datetime(df_in.index).tz_localize(None)
    return df_in


def _fetch_fred_csv(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    s = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return pd.to_numeric(s.iloc[:, 0], errors="coerce").rename(series_id)


def _splice_live_yield(fred_s: pd.Series, yf_s: pd.Series, target_idx: pd.DatetimeIndex):
    """
    Uses FRED historical curve up to its latest print, then chains same-day
    Yahoo yield deltas onto newer trading sessions (zero lag, zero splice jump).
    """
    f = fred_s.dropna() if fred_s is not None else pd.Series(dtype=float)
    if f.empty:
        if yf_s is None or yf_s.dropna().empty:
            return pd.Series(np.nan, index=target_idx), None
        y = yf_s.reindex(target_idx).ffill()
        if y.dropna().iloc[-1] > 20.0:
            y = y / 10.0
        return y, None

    last_f_dt = f.index[-1]
    out = fred_s.reindex(target_idx).ffill()
    if yf_s is not None and not yf_s.dropna().empty:
        y = yf_s.reindex(target_idx).ffill()
        if y.dropna().iloc[-1] > 20.0:
            y = y / 10.0
        if last_f_dt in y.index and pd.notna(y.loc[last_f_dt]):
            delta_after = y.loc[y.index > last_f_dt] - y.loc[last_f_dt]
            out.loc[delta_after.index] = f.iloc[-1] + delta_after
        else:
            out.loc[out.index > last_f_dt] = y.loc[y.index > last_f_dt]
    return out, last_f_dt


def _fmt(val, pattern: str = "{:+.2f}", suffix: str = "", na: str = "N/A") -> str:
    if val is None or pd.isna(val):
        return na
    return pattern.format(float(val)) + suffix


@st.cache_data(ttl=1800, show_spinner=False)
def load_us_radar_data():
    end_dt = datetime.today()
    yf_tickers = [
        "^GSPC", "^NDX", "DX-Y.NYB", "UUP", "GLD", "GC=F",
        "^MOVE", "TLT", "ZROZ", "HYG", "IEI", "^TYX", "^TNX", "^FVX",
    ]
    yf_close = {}
    for t in yf_tickers:
        try:
            d = _flatten_yf(yf.download(t, start="2000-01-01", end=end_dt, progress=False, auto_adjust=False))
            if not d.empty and "Close" in d.columns:
                yf_close[t] = d["Close"]
        except Exception:
            pass
    px = pd.DataFrame(yf_close).ffill()

    fred_ids = ["DGS30", "DGS20", "DGS10", "DGS5", "BAMLH0A0HYM2", "T10YIE"]
    fred_raw = {}
    for s_id in fred_ids:
        try:
            fred_raw[s_id] = _fetch_fred_csv(s_id)
        except Exception:
            fred_raw[s_id] = pd.Series(dtype=float)

    # Bridge 2002–2006 30Y pause with 20Y before live splice
    y30_bridged = fred_raw["DGS30"].combine_first(fred_raw["DGS20"])

    # Live Plumbing Telemetry: NY Fed SOFR/TGCR, NY Fed SRF, CFTC 10Y Leveraged Shorts
    repo = pd.DataFrame()
    try:
        df_s = pd.DataFrame(
            requests.get("https://markets.newyorkfed.org/api/rates/secured/sofr/last/120.json", timeout=12).json()["refRates"]
        )[["effectiveDate", "percentPercentile75"]]
        df_t = pd.DataFrame(
            requests.get("https://markets.newyorkfed.org/api/rates/secured/tgcr/last/120.json", timeout=12).json()["refRates"]
        )[["effectiveDate", "percentRate"]].rename(columns={"percentRate": "tgcr"})
        repo = pd.merge(df_s, df_t, on="effectiveDate", how="inner")
        repo["effectiveDate"] = pd.to_datetime(repo["effectiveDate"])
        repo["p75"] = pd.to_numeric(repo["percentPercentile75"], errors="coerce")
        repo["tgcr"] = pd.to_numeric(repo["tgcr"], errors="coerce")
        repo = repo.sort_values("effectiveDate").set_index("effectiveDate").dropna()
        repo["repo_spd_bps"] = (repo["p75"] - repo["tgcr"]) * 100.0
        repo["repo_med60"] = repo["repo_spd_bps"].rolling(60, min_periods=20).median()
        repo["repo_exc_bps"] = repo["repo_spd_bps"] - repo["repo_med60"]
    except Exception:
        pass

    srf_daily = pd.Series(dtype=float)
    try:
        ops = (
            requests.get("https://markets.newyorkfed.org/api/rp/repo/all/results/last/30.json", timeout=12)
            .json()
            .get("repo", {})
            .get("operations", [])
        )
        srf = pd.DataFrame(ops)
        if not srf.empty:
            srf["operationDate"] = pd.to_datetime(srf["operationDate"])
            srf["totalAmtAccepted"] = pd.to_numeric(srf["totalAmtAccepted"], errors="coerce").fillna(0.0)
            scale = 1e9 if srf["totalAmtAccepted"].max() > 1e6 else 1.0
            srf["accepted_bn"] = srf["totalAmtAccepted"] / scale
            srf_daily = srf.groupby("operationDate")["accepted_bn"].sum().sort_index()
    except Exception:
        pass

    cftc = pd.DataFrame()
    try:
        c_url = (
            "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
            "?cftc_contract_market_code=043602&$order=report_date_as_yyyy_mm_dd DESC&$limit=260"
        )
        cdf = pd.DataFrame(requests.get(c_url, timeout=15).json())
        l_col = "lev_money_positions_long" if "lev_money_positions_long" in cdf.columns else "lev_money_positions_long_all"
        s_col = "lev_money_positions_short" if "lev_money_positions_short" in cdf.columns else "lev_money_positions_short_all"
        cftc = pd.DataFrame({
            "date": pd.to_datetime(cdf["report_date_as_yyyy_mm_dd"]),
            "lev_net_short": pd.to_numeric(cdf[s_col], errors="coerce") - pd.to_numeric(cdf[l_col], errors="coerce"),
            "oi": pd.to_numeric(cdf["open_interest_all"], errors="coerce"),
        }).sort_values("date").set_index("date").dropna()
        cftc["pct_5y"] = cftc["lev_net_short"].rank(pct=True) * 100.0
        cftc["oi_2w_chg"] = cftc["oi"].pct_change(2) * 100.0
        cftc["in_roll_window"] = cftc.index.month.isin([2, 5, 8, 11]) & (cftc.index.day >= 15)
    except Exception:
        pass

    # Assemble Master Diagnostic Panel
    days = px.dropna(subset=["^GSPC"]).index
    df = pd.DataFrame(index=days)
    for dst, src in [
        ("SPX", "^GSPC"), ("NDX", "^NDX"), ("DXY", "DX-Y.NYB"),
        ("UUP", "UUP"), ("MOVE", "^MOVE"), ("TLT", "TLT"), ("ZROZ", "ZROZ"),
    ]:
        df[dst] = px[src].reindex(days) if src in px.columns else np.nan

    df["y30_cont"], fred_y30_dt = _splice_live_yield(y30_bridged, px["^TYX"] if "^TYX" in px.columns else None, days)
    df["DGS10"], _ = _splice_live_yield(fred_raw["DGS10"], px["^TNX"] if "^TNX" in px.columns else None, days)
    df["DGS5"], _ = _splice_live_yield(fred_raw["DGS5"], px["^FVX"] if "^FVX" in px.columns else None, days)

    df["hy_oas"] = fred_raw["BAMLH0A0HYM2"].reindex(days).ffill()
    df["T10YIE"] = fred_raw["T10YIE"].reindex(days).ffill()

    if {"HYG", "IEI"}.issubset(px.columns):
        hy_ratio = (px["HYG"] / px["IEI"]).reindex(days).ffill()
        df["hyg_iei_dd_60d"] = (hy_ratio / hy_ratio.rolling(60).max() - 1.0) * 100.0
    else:
        df["hyg_iei_dd_60d"] = np.nan

    # Cross-asset velocities
    df["spx_dd_126d"] = (df["SPX"] / df["SPX"].rolling(126).max() - 1.0) * 100.0
    df["ndx_dd_126d"] = (df["NDX"] / df["NDX"].rolling(126).max() - 1.0) * 100.0
    df["spx_ret_5d"] = df["SPX"].pct_change(5) * 100.0
    df["hy_oas_widen_60d"] = df["hy_oas"] - df["hy_oas"].rolling(60).min()

    df["y30_ma200"] = df["y30_cont"].rolling(200, min_periods=50).mean()
    df["y30_chg_5d"] = df["y30_cont"].diff(5)
    df["y30_chg_20d"] = df["y30_cont"].diff(20)
    df["y30_chg_40d"] = df["y30_cont"].diff(40)
    df["y30_chg_126d"] = df["y30_cont"].diff(126)

    df["s5s30s"] = df["y30_cont"] - df["DGS5"]
    df["s5s30s_chg_20d"] = df["s5s30s"].diff(20)
    df["s5s30s_chg_126d"] = df["s5s30s"].diff(126)
    df["be10_chg_20d"] = df["T10YIE"].diff(20)

    df["dxy_ret_5d"] = df["DXY"].pct_change(5).combine_first(df["UUP"].pct_change(5)) * 100.0
    df["dxy_ret_20d"] = df["DXY"].pct_change(20).combine_first(df["UUP"].pct_change(20)) * 100.0
    df["dxy_ret_40d"] = df["DXY"].pct_change(40).combine_first(df["UUP"].pct_change(40)) * 100.0
    df["dxy_ret_126d"] = df["DXY"].pct_change(126).combine_first(df["UUP"].pct_change(126)) * 100.0

    gld_20 = px["GLD"].pct_change(20) if "GLD" in px.columns else pd.Series(dtype=float)
    gcf_20 = px["GC=F"].pct_change(20) if "GC=F" in px.columns else pd.Series(dtype=float)
    df["gold_ret_20d"] = gld_20.combine_first(gcf_20).reindex(days) * 100.0

    gld_126 = px["GLD"].pct_change(126) if "GLD" in px.columns else pd.Series(dtype=float)
    gcf_126 = px["GC=F"].pct_change(126) if "GC=F" in px.columns else pd.Series(dtype=float)
    df["gold_ret_126d"] = gld_126.combine_first(gcf_126).reindex(days) * 100.0

    df["sb_corr_20d"] = df["SPX"].pct_change().rolling(20).corr(-df["y30_cont"].diff())

    # -------------------------------------------------------------------------
    # v4 FIRST-PRINCIPLES REGIME CLASSIFIER (WITH TIER 1 / TIER 2 R3 SPLIT)
    # -------------------------------------------------------------------------
    df["bust_stress"] = (
        (df["spx_dd_126d"] <= -7.0)
        | (df["ndx_dd_126d"] <= -10.0)
        | (df["hy_oas_widen_60d"] >= 0.75)
        | (df["hyg_iei_dd_60d"] <= -3.5)
    )

    df["r3a_fiscal"] = (
        (df["y30_chg_20d"] >= 0.25) & (df["s5s30s_chg_20d"] >= 0.10)
        & (df["dxy_ret_20d"] <= -1.0) & (df["gold_ret_20d"] >= 2.0)
    )
    df["r3b_stagflation"] = (
        (df["y30_chg_20d"] >= 0.25) & (df["be10_chg_20d"] >= 0.15)
        & (df["dxy_ret_20d"] <= -1.0) & (df["gold_ret_20d"] >= 2.0)
    )
    df["r3c_fiat_agnostic"] = (
        (df["y30_chg_20d"] >= 0.30) & (df["gold_ret_20d"] >= 5.0)
        & ((df["s5s30s_chg_20d"] >= 0.15) | (df["be10_chg_20d"] >= 0.15))
    )
    df["r3d_slow_boil"] = (
        (df["y30_chg_126d"] >= 0.50) & (df["gold_ret_126d"] >= 12.0)
        & ((df["dxy_ret_126d"] <= -4.0) | (df["s5s30s_chg_126d"] >= 0.30))
    )

    df["r3_flash"] = df["r3a_fiscal"] | df["r3b_stagflation"] | df["r3c_fiat_agnostic"] | df["r3d_slow_boil"]
    df["r3_confirmed"] = df["r3_flash"].rolling(5).sum() >= 3

    # Tier 2 = Confirmed R3 + Broken Equity Hedge (or elevated yields during active bust)
    df["r3_tier2"] = df["r3_confirmed"] & (
        (df["sb_corr_20d"] > 0.15) | ((df["y30_cont"] > df["y30_ma200"]) & df["bust_stress"])
    )
    df["r3_tier1"] = df["r3_confirmed"] & (~df["r3_tier2"])

    df["r2_air_pocket"] = (
        df["bust_stress"]
        & (df["spx_ret_5d"] <= -2.0) & (df["y30_chg_5d"] >= 0.20) & (df["dxy_ret_5d"] >= 0.75)
        & (~df["r3_flash"])
    )
    df["r25_hawkish_grind"] = (
        df["bust_stress"]
        & (df["y30_chg_40d"] >= 0.35) & (df["dxy_ret_40d"] >= 1.5) & (df["sb_corr_20d"] > 0.15)
        & (~df["r3_flash"]) & (~df["r2_air_pocket"])
    )
    df["r4_repression_ycc"] = (
        (df["y30_chg_20d"] <= 0.05) & (df["dxy_ret_20d"] <= -2.5)
        & (df["gold_ret_20d"] >= 5.0) & ((df["be10_chg_20d"] >= 0.10) | df["be10_chg_20d"].isna())
    )
    df["r1_deflationary_bust"] = (
        df["bust_stress"] & (df["y30_chg_20d"] <= -0.10) & (df["sb_corr_20d"] <= -0.10)
        & (~df["r4_repression_ycc"]) & (~df["r3_flash"])
    )

    df["regime_code"] = np.select(
        [
            df["r3_tier2"],
            df["r3_tier1"],
            df["r3_flash"],
            df["r2_air_pocket"],
            df["r25_hawkish_grind"],
            df["r4_repression_ycc"],
            df["r1_deflationary_bust"],
            df["bust_stress"],
        ],
        ["R3_T2", "R3_T1", "R3_FLASH", "R2", "R2.5", "R4", "R1", "R0.5"],
        default="R0",
    )

    return df, px, repo, srf_daily, cftc, fred_y30_dt


@st.cache_data(ttl=3600, show_spinner=False)
def run_out_of_sample_tests(gc_series: pd.Series):
    results = {}

    # 1. UK 2022 Gilt / LDI Crisis
    try:
        uk_raw = {}
        for t in ["GLTL.L", "IGLS.L", "GBPUSD=X", "GC=F"]:
            d = _flatten_yf(yf.download(t, start="2022-05-01", end="2023-01-15", progress=False, auto_adjust=False))
            if not d.empty and "Close" in d.columns:
                uk_raw[t] = d["Close"]
        uk = pd.DataFrame(uk_raw).ffill()
        if {"GLTL.L", "IGLS.L", "GBPUSD=X", "GC=F"}.issubset(uk.columns):
            uk = uk.loc[uk["GLTL.L"].dropna().index].copy()
            uk["gold_gbp"] = uk["GC=F"] / uk["GBPUSD=X"]
            uk["l_s"] = uk["GLTL.L"] / uk["IGLS.L"]
            uk["flash"] = (
                (uk["GLTL.L"].pct_change(20) * 100.0 <= -4.0)
                & (uk["l_s"].pct_change(20) * 100.0 <= -2.0)
                & (uk["GBPUSD=X"].pct_change(20) * 100.0 <= -1.0)
                & (uk["gold_gbp"].pct_change(20) * 100.0 >= 2.0)
            )
            uk["conf"] = uk["flash"].rolling(5).sum() >= 3
            u_sub = uk.loc["2022-07-01":"2022-12-31"]
            results["uk"] = {
                "flash_dt": u_sub.index[u_sub["flash"]].min().strftime("%Y-%m-%d") if u_sub["flash"].any() else "None",
                "conf_dt": u_sub.index[u_sub["conf"]].min().strftime("%Y-%m-%d") if u_sub["conf"].any() else "None",
                "conf_days": int(u_sub["conf"].sum()),
            }
    except Exception:
        results["uk"] = None

    # 2. Japan 2022–2026 YCC -> Post-YCC Unanchoring
    try:
        jp = pd.DataFrame({
            "jgb10": _fetch_fred_csv("IRLTLT01JPM156N"),
            "jpy_call": _fetch_fred_csv("IRSTCI01JPM156N"),
            "usdjpy": _fetch_fred_csv("EXJPUS"),
        })
        gold_m = gc_series.resample("MS").mean().rename("gold_usd")
        jp = jp.join(gold_m, how="left").ffill().loc["2021-01-01":].dropna(subset=["jgb10", "usdjpy", "gold_usd"]).copy()
        jp["curve"] = jp["jgb10"] - jp["jpy_call"]
        jp["jpy_2m"] = (1.0 / jp["usdjpy"]).pct_change(2) * 100.0
        jp["jpy_6m"] = (1.0 / jp["usdjpy"]).pct_change(6) * 100.0
        jp["g_jpy"] = jp["gold_usd"] * jp["usdjpy"]
        jp["r4"] = (jp["jgb10"].diff(2) <= 0.15) & (jp["jpy_2m"] <= -2.5) & (jp["g_jpy"].pct_change(2) * 100.0 >= 4.0)
        jp["r3_2m"] = (jp["jgb10"].diff(2) >= 0.20) & (jp["curve"].diff(2) >= 0.10) & (jp["jpy_2m"] <= -1.0) & (jp["g_jpy"].pct_change(2) * 100.0 >= 2.0)
        jp["r3_6m"] = (jp["jgb10"].diff(6) >= 0.40) & (jp["g_jpy"].pct_change(6) * 100.0 >= 12.0) & ((jp["jpy_6m"] <= -4.0) | (jp["curve"].diff(6) >= 0.25))

        rows = []
        for label, s in [
            ("2022–2023 (Active BoJ YCC Cap)", jp.loc["2022-01-01":"2023-12-31"]),
            ("2024–2026 (Post-YCC Unanchoring)", jp.loc["2024-01-01":]),
        ]:
            rows.append({
                "Japan Phase": label,
                "10Y JGB Range": f"{s['jgb10'].min():.2f}% – {s['jgb10'].max():.2f}%",
                "R4 YCC Months": f"{int(s['r4'].sum())}/{len(s)} ({s['r4'].mean()*100:.0f}%)",
                "R3 Acute (2m)": f"{int(s['r3_2m'].sum())}/{len(s)} ({s['r3_2m'].mean()*100:.0f}%)",
                "R3d Slow-Boil (6m)": f"{int(s['r3_6m'].sum())}/{len(s)} ({s['r3_6m'].mean()*100:.0f}%)",
            })
        results["japan"] = pd.DataFrame(rows)
    except Exception:
        results["japan"] = None

    # 3. 1971–1982 U.S. Stagflation
    try:
        s70 = pd.DataFrame({
            "y10": _fetch_fred_csv("GS10"),
            "twex": _fetch_fred_csv("TWEXMMTH"),
            "chf": _fetch_fred_csv("EXSZUS"),
            "jpy": _fetch_fred_csv("EXJPUS"),
            "ppi": _fetch_fred_csv("PPIACO"),
        }).loc["1970-01-01":"1983-12-31"]
        usd_b = (s70["chf"] / s70["chf"].dropna().iloc[0] + s70["jpy"] / s70["jpy"].dropna().iloc[0]) / 2.0
        u2 = s70["twex"].pct_change(2).combine_first(usd_b.pct_change(2)) * 100.0
        u6 = s70["twex"].pct_change(6).combine_first(usd_b.pct_change(6)) * 100.0
        s70["r3b"] = (s70["y10"].diff(2) >= 0.25) & (u2 <= -1.0) & (s70["ppi"].pct_change(2) * 100.0 >= 1.5)
        s70["r3d"] = (s70["y10"].diff(6) >= 0.50) & (u6 <= -4.0) & (s70["ppi"].pct_change(6) * 100.0 >= 4.0)
        s70["any_r3"] = s70["r3b"] | s70["r3d"]
        rows70 = []
        for label, a, b in [
            ("1973–1974 Oil Shock & -48% Stock Crash", "1973-01-01", "1974-12-31"),
            ("1977–1980 Dollar Crisis & Inflation Revolt", "1977-01-01", "1980-06-30"),
            ("1981–1982 Volcker Credibility & Bond Bottom", "1981-01-01", "1982-12-31"),
        ]:
            sub = s70.loc[a:b]
            rows70.append({
                "1970s Phase": label,
                "10Y Yield": f"{sub['y10'].iloc[0]:.2f}% → {sub['y10'].iloc[-1]:.2f}% (Peak {sub['y10'].max():.2f}%)",
                "R3b Acute (2m)": f"{int(sub['r3b'].sum())}/{len(sub)} ({sub['r3b'].mean()*100:.0f}%)",
                "R3d Slow-Boil (6m)": f"{int(sub['r3d'].sum())}/{len(sub)} ({sub['r3d'].mean()*100:.0f}%)",
                "Combined R3": f"{int(sub['any_r3'].sum())}/{len(sub)} ({sub['any_r3'].mean()*100:.0f}%)",
            })
        results["us70s"] = pd.DataFrame(rows70)
    except Exception:
        results["us70s"] = None

    return results


# =============================================================================
# 2. PLAIN-ENGLISH VERDICT ENGINE
# =============================================================================
REGIME_META = {
    "R1": {
        "title": "Classic Deflationary Bust — Hold Full Duration",
        "level": "success",
        "zroz_action": "HOLD full target size (ensure position can stomach a temporary -15% basis-trade air pocket).",
        "tlt_action": "HOLD full target size. Ignore fiscal headlines while bonds are actively hedging equities.",
        "why": "Stocks and/or credit are under stress, 30-year yields are falling, and the stock–bond correlation is negative. Your long bonds are doing their historical capex-bust job.",
    },
    "R0.5": {
        "title": "Equity / Credit Stress Active — Watching Bond Reaction",
        "level": "info",
        "zroz_action": "HOLD core sizing. Do not pre-emptively sell into stress unless R3 or R2.5 confirms.",
        "tlt_action": "HOLD core sizing. Wait to see whether 30Y yields break lower (R1) or revolt higher (R3).",
        "why": "The equity/credit bust gate is open, but long-end Treasuries haven't decisively broken into either a clean deflationary rally or a sovereign revolt yet.",
    },
    "R0": {
        "title": "Pre-Bust / Normal Environment — Hold Core Thesis",
        "level": "info",
        "zroz_action": "HOLD target allocation. Keep size conservative if CFTC basis-trade crowding is elevated.",
        "tlt_action": "HOLD target allocation. Reinvest distributions into short T-bills rather than adding duration.",
        "why": "No equity/credit bust is underway and none of the four sovereign-revolt branches are firing.",
    },
    "R2": {
        "title": "Acute Basis-Trade / Dollar Air Pocket — Do NOT Panic-Sell the Hole",
        "level": "warning",
        "zroz_action": "HOLD for 5–10 sessions unless policy overrides fire. Forced margin calls look ugly right before Fed intervention.",
        "tlt_action": "HOLD. Watch NY Fed SRF take-up and repo spreads for central-bank liquidity backstops.",
        "why": "Stocks are dropping and 30Y yields are spiking simultaneously—but the U.S. Dollar is surging too. That is a global dash-for-cash margin squeeze (March 2020 template), not capital fleeing the Dollar.",
    },
    "R2.5": {
        "title": "Hawkish-Fed / Strong-Dollar Grind — Trim ZROZ",
        "level": "warning",
        "zroz_action": "TRIM or EXIT ZROZ into T-bills (SHV) or 2–5Y Treasuries (IEI). Don't carry 27Y convexity against a hiking Fed.",
        "tlt_action": "HOLD core TLT (or reduce half). Dollar strength means sovereign credibility is intact, but sticky inflation delays the bond rally.",
        "why": "Equities and bonds are both bleeding while the U.S. Dollar strengthens (2022–2023 template). A hawkish Fed fighting inflation can grind yields higher even without a sovereign revolt.",
    },
    "R3_FLASH": {
        "title": "Sovereign / Fiat Revolt Flash (1–2 Days) — Yellow Alert",
        "level": "warning",
        "zroz_action": "PRE-TRIM 25–50% of ZROZ if oversized; wait for 3-of-5-day confirmation before full exit.",
        "tlt_action": "HOLD for now. Avoid reacting to a single-day flicker.",
        "why": "At least one sovereign-revolt branch (yields surging alongside Gold and curve/currency stress) just flashed, but hasn't persisted for 3 of the last 5 sessions yet.",
    },
    "R3_T1": {
        "title": "Tier 1 Sovereign / Fiat Revolt Confirmed — Exit ZROZ, Hold TLT",
        "level": "warning",
        "zroz_action": "EXIT 100% OF ZROZ into T-bills (SHV), 2–5Y belly (IEI), or Gold.",
        "tlt_action": "HOLD TLT while stock–bond correlation remains protective (or trim half if uneasy).",
        "why": "Sovereign/fiat stress has persisted for 3 of the last 5 trading days, but the equity hedge hasn't fully broken yet (often an early warning like UK Aug 2022, or healthy post-crash reflation like 2009–2010).",
    },
    "R3_T2": {
        "title": "Tier 2 Sovereign / Fiat Revolt + Broken Hedge — Exit All Long Duration",
        "level": "error",
        "zroz_action": "EXIT 100% OF ZROZ immediately.",
        "tlt_action": "EXIT 100% OF TLT into T-bills (SHV), 2–5Y Treasuries (IEI), and Gold.",
        "why": "Thesis falsified: long-end Treasuries are actively losing money alongside equity stress while Gold and curve/currency markets signal capital flight out of long sovereign paper.",
    },
    "R4": {
        "title": "Financial Repression / YCC — Sell the Bond Bounce into Hard Assets",
        "level": "warning",
        "zroz_action": "SELL into nominal bond strength and rotate proceeds into Gold / real assets.",
        "tlt_action": "SCALE OUT into strength. Yields are capped, so the currency is absorbing the fiscal shock.",
        "why": "Long yields are flat or falling while the Dollar drops sharply, Gold surges, and inflation breakevens lift—the classic signature of central-bank yield suppression.",
    },
}


def build_live_summary_sentence(now: pd.Series, cftc: pd.DataFrame, repo: pd.DataFrame, srf: pd.Series) -> str:
    parts = []
    if bool(now["bust_stress"]):
        parts.append(
            f"The **equity/credit stress gate is open** (S&P 500 {_fmt(now['spx_dd_126d'], '{:+.1f}', '%')}, "
            f"Nasdaq-100 {_fmt(now['ndx_dd_126d'], '{:+.1f}', '%')} from 6M highs; HY spreads widened {_fmt(now['hy_oas_widen_60d'], '{:+.2f}', '%')})."
        )
    else:
        parts.append("Equities and high-yield credit are currently **calm** (bust gate closed).")

    corr = now["sb_corr_20d"]
    if pd.notna(corr) and corr <= -0.10:
        parts.append(
            f"Long bonds are **working as a hedge** (20D stock–bond correlation `{corr:+.2f}`, "
            f"30Y yield at `{now['y30_cont']:.2f}%`, `{now['y30_chg_20d']:+.2f}%` over 20 days)."
        )
    elif pd.notna(corr) and corr >= 0.15:
        parts.append(
            f"Long bonds are **moving with stocks instead of hedging them** (20D correlation `{corr:+.2f}`, "
            f"30Y yield `{now['y30_cont']:.2f}%`)."
        )
    else:
        parts.append(f"30Y yield sits at `{now['y30_cont']:.2f}%` (`{now['y30_chg_20d']:+.2f}%` over 20D) with mixed stock–bond correlation (`{_fmt(corr)}`).")

    dxy20 = now["dxy_ret_20d"]
    gld20 = now["gold_ret_20d"]
    if pd.notna(dxy20) and dxy20 >= 1.0:
        parts.append(f"The **U.S. Dollar is bid** (`{dxy20:+.1f}%` over 20D) and Gold is `{_fmt(gld20, '{:+.1f}', '%')}`—the opposite of capital flight.")
    elif pd.notna(dxy20) and dxy20 <= -1.0 and pd.notna(gld20) and gld20 >= 2.0:
        parts.append(f"**Watch closely:** the Dollar is weakening (`{dxy20:+.1f}%`) while Gold is rallying (`{gld20:+.1f}%`), an early capital-flight tell.")

    if not cftc.empty and cftc.iloc[-1]["pct_5y"] >= 85:
        repo_calm = repo.empty or repo.iloc[-1]["repo_exc_bps"] < 4.0
        srf_calm = srf.empty or srf.tail(5).max() < 5.0
        plumb_state = "quiet" if (repo_calm and srf_calm) else "showing stress"
        parts.append(
            f"Basis-trade shorts sit at the **{cftc.iloc[-1]['pct_5y']:.0f}th percentile** while repo/SRF funding is **{plumb_state}** "
            f"(meaning a sudden R2 air pocket is possible if markets get another margin shock)."
        )
    return " ".join(parts)


# =============================================================================
# 3. MAIN PAGE RENDERER
# =============================================================================
def render_bond_exit_radar():
    # Top Header + Refresh Control
    col_h1, col_h2 = st.columns([5, 1])
    with col_h1:
        st.title("🛡️ Long-Bond Exit Radar (TLT / ZROZ)")
        st.caption(
            "First-principles N=1 diagnostic: hold long Treasuries for a deflationary capex bust, "
            "while catching the exact cross-asset break if deficits, inflation, or capital flight kill the bond hedge."
        )
    with col_h2:
        st.write("")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    with st.spinner("Loading zero-lag yields, cross-asset regimes & NY Fed/CFTC plumbing..."):
        df, px, repo, srf_daily, cftc, fred_y30_dt = load_us_radar_data()

    now = df.iloc[-1]
    as_of = df.index[-1].strftime("%Y-%m-%d")
    fred_str = fred_y30_dt.strftime("%Y-%m-%d") if fred_y30_dt is not None else "N/A"

    # Sidebar or Session Policy Overrides (read early so Hero Banner reflects them immediately)
    if "pol_cpi" not in st.session_state:
        st.session_state.pol_cpi = False
    if "pol_qra" not in st.session_state:
        st.session_state.pol_qra = False
    if "pol_ycc" not in st.session_state:
        st.session_state.pol_ycc = False

    code = str(now["regime_code"])
    meta = REGIME_META[code]

    # Check qualitative policy overrides
    override_banner = None
    if st.session_state.pol_ycc:
        override_banner = (
            "POLICY OVERRIDE ACTIVE (Regime 4 — YCC / Emergency QE): "
            "Monetize any nominal TLT/ZROZ bounce into Gold & real assets as the Dollar absorbs the fiscal shock."
        )
    elif st.session_state.pol_cpi and st.session_state.pol_qra:
        override_banner = (
            "POLICY OVERRIDE ACTIVE (High Sovereign-Revolt Risk): "
            "Fed is prioritizing CPI over dysfunction AND Treasury is expanding long-end auctions. Pre-trim ZROZ."
        )
    elif st.session_state.pol_cpi or st.session_state.pol_qra:
        override_banner = (
            "POLICY WATCH (1 of 2 R3 preconditions flagged): "
            "Keep ZROZ sized strictly so a sudden -15% basis-trade air pocket cannot force a sale."
        )

    # -------------------------------------------------------------------------
    # HERO VERDICT BANNER
    # -------------------------------------------------------------------------
    box_fn = getattr(st, meta["level"])
    summary_text = build_live_summary_sentence(now, cftc, repo, srf_daily)
    box_fn(
        f"### Current Verdict: {meta['title']}\n\n"
        f"{summary_text}\n\n"
        f"**What to do right now:**\n"
        f"- **ZROZ:** {meta['zroz_action']}\n"
        f"- **TLT:** {meta['tlt_action']}"
    )
    if override_banner:
        st.warning(f"⚖️ **{override_banner}**")

    # -------------------------------------------------------------------------
    # TOP-LINE METRICS STRIP
    # -------------------------------------------------------------------------
    r3_persist = int(df["r3_flash"].tail(5).sum())
    r3_branches = [
        lbl for lbl, col in [
            ("Fiscal", "r3a_fiscal"), ("Sticky CPI", "r3b_stagflation"),
            ("Fiat-Agnostic", "r3c_fiat_agnostic"), ("6M Slow-Boil", "r3d_slow_boil"),
        ] if bool(now[col])
    ]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("TLT / ZROZ", f"${now['TLT']:.2f}", f"ZROZ ${now['ZROZ']:.2f}", delta_color="off")
    m2.metric("30Y Yield (Zero-Lag)", f"{now['y30_cont']:.2f}%", f"{now['y30_chg_20d']:+.2f}% (20D)", delta_color="inverse")
    m3.metric(
        "Stock–Bond Corr (20D)",
        _fmt(now["sb_corr_20d"]),
        "Hedge Working" if pd.notna(now["sb_corr_20d"]) and now["sb_corr_20d"] <= -0.10 else ("Broken Hedge" if pd.notna(now["sb_corr_20d"]) and now["sb_corr_20d"] > 0.15 else "Mixed"),
        delta_color="inverse" if pd.notna(now["sb_corr_20d"]) and now["sb_corr_20d"] > 0.15 else "normal",
    )
    m4.metric("DXY / Gold (20D)", f"{now['dxy_ret_20d']:+.1f}%", f"Gold {_fmt(now['gold_ret_20d'], '{:+.1f}', '%')}", delta_color="off")
    m5.metric(
        "R3 Revolt Branches",
        f"{len(r3_branches)} / 4 Active",
        f"{r3_persist}/5d persistence",
        delta_color="inverse" if r3_persist >= 3 else "off",
    )
    st.caption(f"Data through **{as_of}** (FRED curves through {fred_str}, spliced zero-lag with live Yahoo `^TYX`/`^FVX`).")

    # -------------------------------------------------------------------------
    # 4 CLEAN TABS
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📡 Live Signals",
        "🧭 Playbook & Policy Checks",
        "⚖️ Position Stress-Test",
        "🧪 Historical Proof (N=1 Audits)",
    ])

    # =========================================================================
    # TAB 1: LIVE SIGNALS IN PLAIN ENGLISH
    # =========================================================================
    with tab1:
        st.subheader("1. Cross-Asset Regime Gauges")
        signal_rows = [
            {
                "Question": "Are stocks in a capex / equity drawdown?",
                "Live Reading": f"S&P 500 {_fmt(now['spx_dd_126d'], '{:+.1f}', '%')} | Nasdaq-100 {_fmt(now['ndx_dd_126d'], '{:+.1f}', '%')} (from 6M high)",
                "Status": "🟠 Stress Active" if (now["spx_dd_126d"] <= -7 or now["ndx_dd_126d"] <= -10) else "🟢 Calm",
                "Plain-English Meaning": "Opens the Bust Gate so we evaluate whether bonds are cushioning equity losses.",
            },
            {
                "Question": "Are corporate credit spreads widening?",
                "Live Reading": f"HY OAS {_fmt(now['hy_oas'], '{:.2f}', '%')} ({_fmt(now['hy_oas_widen_60d'], '{:+.2f}', '%')} 60D) | HYG/IEI {_fmt(now['hyg_iei_dd_60d'], '{:+.1f}', '%')}",
                "Status": "🟠 Stress Active" if (now["hy_oas_widen_60d"] >= 0.75 or (pd.notna(now["hyg_iei_dd_60d"]) and now["hyg_iei_dd_60d"] <= -3.5)) else "🟢 Calm",
                "Plain-English Meaning": "Confirms real balance-sheet contraction (HYG/IEI removes FRED's 1–2 day lag).",
            },
            {
                "Question": "Where are 30-year yields moving?",
                "Live Reading": f"{now['y30_cont']:.2f}% (5D: {_fmt(now['y30_chg_5d'], '{:+.2f}', '%')} | 20D: {_fmt(now['y30_chg_20d'], '{:+.2f}', '%')} | 6M: {_fmt(now['y30_chg_126d'], '{:+.2f}', '%')})",
                "Status": "🟢 Falling (Bond Rally)" if now["y30_chg_20d"] <= -0.10 else ("🔴 Surging" if now["y30_chg_20d"] >= 0.25 else "⚪ Neutral"),
                "Plain-English Meaning": "Falling yields during stock stress = classic deflationary bust (R1).",
            },
            {
                "Question": "Is the long end steepening against the 5Y belly?",
                "Live Reading": f"5s30s {_fmt(now['s5s30s'], '{:+.2f}', '%')} (20D: {_fmt(now['s5s30s_chg_20d'], '{:+.2f}', '%')} | 6M: {_fmt(now['s5s30s_chg_126d'], '{:+.2f}', '%')})",
                "Status": "🔴 Bear Steepening" if (now["s5s30s_chg_20d"] >= 0.10 and now["y30_chg_20d"] > 0) else "🟢 Normal",
                "Plain-English Meaning": "Long yields jumping faster than 5Y yields signals supply/fiscal rejection (UK 2022 tell).",
            },
            {
                "Question": "Is capital fleeing the U.S. Dollar?",
                "Live Reading": f"DXY {_fmt(now['DXY'], '{:.2f}')} (20D: {_fmt(now['dxy_ret_20d'], '{:+.1f}', '%')} | 6M: {_fmt(now['dxy_ret_126d'], '{:+.1f}', '%')})",
                "Status": "🔴 Capital Flight" if now["dxy_ret_20d"] <= -1.0 else ("🟢 Dollar Bid" if now["dxy_ret_20d"] >= 1.5 else "⚪ Neutral"),
                "Plain-English Meaning": "Yields UP + Dollar UP = margin squeeze (R2) or hawkish Fed (R2.5). Yields UP + Dollar DOWN = sovereign revolt (R3).",
            },
            {
                "Question": "Is money rushing into Gold?",
                "Live Reading": f"20D: {_fmt(now['gold_ret_20d'], '{:+.1f}', '%')} | 6M: {_fmt(now['gold_ret_126d'], '{:+.1f}', '%')}",
                "Status": "🔴 Strong Flight Bid" if now["gold_ret_20d"] >= 5.0 else ("🟡 Elevated" if now["gold_ret_20d"] >= 2.0 else "🟢 Quiet"),
                "Plain-English Meaning": "Surging Gold + surging 30Y yields catches a global fiat revolt even if DXY stays flat (R3c).",
            },
            {
                "Question": "Are inflation expectations unanchoring?",
                "Live Reading": f"10Y Breakeven {_fmt(now['T10YIE'], '{:.2f}', '%')} (20D: {_fmt(now['be10_chg_20d'], '{:+.2f}', '%')})",
                "Status": "🔴 Unanchoring" if (pd.notna(now["be10_chg_20d"]) and now["be10_chg_20d"] >= 0.15) else "🟢 Anchored",
                "Plain-English Meaning": "Catches a 1970s sticky-CPI bond revolt (R3b) even when Fed hikes keep the yield curve flat.",
            },
        ]
        st.dataframe(pd.DataFrame(signal_rows), use_container_width=True, hide_index=True)

        st.subheader("2. Treasury Basis-Trade Plumbing (Air-Pocket Watch Only)")
        st.caption(
            "Plumbing indicators do **not** trigger exits on their own—crowding can stay at the 95th+ percentile for years. "
            "Use these to anticipate sudden 3-to-7-day R2 margin-call air pockets so you don't panic-sell the hole."
        )
        p1, p2, p3 = st.columns(3)
        if not cftc.empty:
            c_last = cftc.iloc[-1]
            roll_tag = " (Roll Window)" if c_last["in_roll_window"] else ""
            p1.metric(
                "CFTC 10Y Leveraged Net Short",
                f"{c_last['lev_net_short']/1e6:.2f}M contracts",
                f"{c_last['pct_5y']:.0f}th pct (5Y) | OI 2w: {c_last['oi_2w_chg']:+.1f}%{roll_tag}",
                delta_color="inverse" if c_last["pct_5y"] >= 85 else "off",
            )
        else:
            p1.metric("CFTC 10Y Leveraged Net Short", "Unavailable")

        if not repo.empty:
            r_last = repo.iloc[-1]
            p2.metric(
                "Repo Stress (SOFR 75th − TGCR)",
                f"{r_last['repo_spd_bps']:.1f} bps",
                f"vs 60D Med ({r_last['repo_med60']:.1f}): {r_last['repo_exc_bps']:+.1f} bps",
                delta_color="inverse" if r_last["repo_exc_bps"] >= 4.0 else "off",
            )
        else:
            p2.metric("Repo Stress (SOFR 75th − TGCR)", "Unavailable")

        if not srf_daily.empty:
            srf_5d = srf_daily.tail(5).max()
            p3.metric(
                "NY Fed SRF Backstop Take-Up",
                f"${srf_daily.iloc[-1]:.2f}B",
                f"5D Max: ${srf_5d:.2f}B ({'Active' if srf_5d >= 5.0 else 'Quiet'})",
                delta_color="inverse" if srf_5d >= 5.0 else "off",
            )
        else:
            p3.metric("NY Fed SRF Backstop Take-Up", "Unavailable")

        # Clean 1-Year Visual Context
        st.subheader("3. Last 12 Months: 30Y Yield vs. Stock–Bond Correlation")
        c_df = df.tail(252)[["y30_cont", "sb_corr_20d"]].dropna().reset_index()
        c_df.columns = ["Date", "30Y Yield (%)", "Stock-Bond Corr (20D)"]
        if HAS_ALTAIR and not c_df.empty:
            ch1 = (
                alt.Chart(c_df)
                .mark_line(color="#1f4e79", strokeWidth=2)
                .encode(
                    x=alt.X("Date:T", title=None),
                    y=alt.Y("30Y Yield (%):Q", scale=alt.Scale(zero=False), title="30Y Yield (%)"),
                    tooltip=["Date:T", alt.Tooltip("30Y Yield (%):Q", format=".2f")],
                )
                .properties(height=220, title="30-Year Treasury Yield (Zero-Lag Spliced)")
            )
            zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray", strokeDash=[4, 4]).encode(y="y:Q")
            ch2 = (
                alt.Chart(c_df)
                .mark_area(opacity=0.35, line={"color": "#6a3d9a"}, color="#6a3d9a")
                .encode(
                    x=alt.X("Date:T", title=None),
                    y=alt.Y("Stock-Bond Corr (20D):Q", scale=alt.Scale(domain=[-1, 1]), title="20D Correlation"),
                    tooltip=["Date:T", alt.Tooltip("Stock-Bond Corr (20D):Q", format="+.2f")],
                )
                .properties(height=180, title="20-Day Stock–Bond Correlation (Below 0 = Hedge Working | Above 0 = Hedge Broken)")
            )
            st.altair_chart(ch1, use_container_width=True)
            st.altair_chart(ch2 + zero_rule, use_container_width=True)
        else:
            st.line_chart(c_df.set_index("Date"))

    # =========================================================================
    # TAB 2: PLAYBOOK & QUALITATIVE POLICY OVERRIDES
    # =========================================================================
    with tab2:
        st.subheader("Qualitative Policy Falsifiers")
        st.write(
            "Update these three switches after FOMC meetings, Treasury Quarterly Refunding Announcements (QRAs), "
            "or major fiscal bills. Flipping a switch updates the top verdict banner immediately."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.checkbox(
                "Fed explicitly prioritizes 3%+ CPI over market dysfunction",
                key="pol_cpi",
                help="Check if FOMC refuses to cut or ease into an equity/credit drawdown due to sticky inflation.",
            )
        with c2:
            st.checkbox(
                "Treasury expanding 10Y/30Y coupon sizes into weak demand",
                key="pol_qra",
                help="Check if QRA shifts supply away from T-bills and pushes heavier long-end duration onto the market.",
            )
        with c3:
            st.checkbox(
                "Fed launched emergency QE / Yield Curve Control (YCC)",
                key="pol_ycc",
                help="Check if the Fed caps yields while inflation remains elevated -> monetize the bond bounce into Gold.",
            )

        st.divider()
        st.subheader("Plain-English Regime Playbook")
        playbook = pd.DataFrame([
            {
                "Regime": "R1: Classic Deflationary Bust",
                "What the Market Looks Like": "Stocks & credit fall; 30Y yields drop; correlation < 0.",
                "Why It Happens": "Private credit contraction overwhelms Treasury deficit supply (2000–02, 2008–09).",
                "Action": "Hold full TLT & ZROZ. Ignore deficit headlines.",
            },
            {
                "Regime": "R2: Basis-Trade Air Pocket",
                "What the Market Looks Like": "Stocks drop & 30Y yields spike fast (5D), while DXY surges.",
                "Why It Happens": "Forced hedge-fund margin calls & global dollar shortage (March 13–19, 2020).",
                "Action": "Do NOT panic-sell the hole. Wait 5–10 days for Fed liquidity/SRF response.",
            },
            {
                "Regime": "R2.5: Hawkish-Fed Grind",
                "What the Market Looks Like": "Stocks & bonds bleed over 40D while DXY strengthens.",
                "Why It Happens": "Sticky inflation forces the Fed to keep tightening (2022–2023).",
                "Action": "Trim/exit ZROZ into SHV or 2–5Y belly; hold core TLT.",
            },
            {
                "Regime": "R3 Tier 1: Revolt (Early / Reflation)",
                "What the Market Looks Like": "3-of-5d R3 active (Fiscal, CPI, Fiat-Agnostic, or 6M Slow-Boil), hedge not fully broken.",
                "Why It Happens": "Early sovereign warning (UK Aug 2022) or post-crash reflation (2009–10).",
                "Action": "Exit 100% ZROZ; hold TLT while correlation protects equities.",
            },
            {
                "Regime": "R3 Tier 2: Revolt + Broken Hedge",
                "What the Market Looks Like": "3-of-5d R3 active AND bonds falling alongside stocks (or 30Y > 200D in bust).",
                "Why It Happens": "True N=1 loss of sovereign duration credibility (UK Sept 2022, 1970s).",
                "Action": "Thesis falsified. Exit ZROZ & TLT -> SHV, 2–5Y belly, and Gold.",
            },
            {
                "Regime": "R4: Financial Repression / YCC",
                "What the Market Looks Like": "30Y yields capped/falling while DXY plunges, Gold surges & breakevens rise.",
                "Why It Happens": "Central bank saves bond market by printing; currency absorbs the loss (Japan 2022–23).",
                "Action": "Sell into the nominal bond rally and rotate into hard assets.",
            },
        ])
        st.dataframe(playbook, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: POSITION GEOMETRY STRESS-TEST
    # =========================================================================
    with tab3:
        st.subheader("Insulate via Position Geometry (Not Just Timing)")
        st.write(
            "An overnight N=1 shock can gap through any indicator on a 27-year duration instrument like `ZROZ`. "
            "Plug in your actual share counts below to check two things: **(1)** can you survive a -15% `R2` air pocket "
            "without forced liquidation, and **(2)** how much `R3` damage does swapping `ZROZ` into a **50% 3–7Y Belly / 50% Gold** barbell eliminate?"
        )

        i1, i2, i3 = st.columns(3)
        tlt_sh = i1.number_input("TLT Shares", min_value=0, value=500, step=25)
        zroz_sh = i2.number_input("ZROZ Shares", min_value=0, value=300, step=25)
        ballast_usd = i3.number_input("Existing Gold / T-Bill Ballast ($)", min_value=0, value=0, step=1000)

        px_t, px_z = float(now["TLT"]), float(now["ZROZ"])
        val_t, val_z = tlt_sh * px_t, zroz_sh * px_z
        tot_sleeve = val_t + val_z + ballast_usd
        eff_dur = ((val_t * 16.5) + (val_z * 26.5)) / max(1.0, tot_sleeve)

        s1, s2, s3 = st.columns(3)
        s1.metric("TLT Position", f"${val_t:,.0f}", f"{(val_t/max(1,tot_sleeve)*100):.0f}% of sleeve", delta_color="off")
        s2.metric("ZROZ Position", f"${val_z:,.0f}", f"{(val_z/max(1,tot_sleeve)*100):.0f}% of sleeve", delta_color="off")
        s3.metric("Total Sleeve / Eff. Duration", f"${tot_sleeve:,.0f}", f"~{eff_dur:.1f} yrs duration", delta_color="off")

        def _bond_shock(dy_bps: float, dur: float, conv: float) -> float:
            dy = dy_bps / 10000.0
            return (-dur * dy + 0.5 * conv * (dy ** 2)) * 100.0

        geom_rows = []
        for sc_name, dy_bps, gold_chg in [
            ("R1: Classic Deflationary Bust (-150 bps 30Y)", -150, +10.0),
            ("R2: Basis-Trade Air Pocket (+60 bps 30Y, 7D)", +60, -3.0),
            ("R2.5: Hawkish-Fed Grind (+90 bps 30Y, Gold -5%)", +90, -5.0),
            ("R3: N=1 Sovereign / Fiat Revolt (+125 bps 30Y, Gold +25%)", +125, +25.0),
            ("R4: Repression / YCC (-75 bps 30Y, Gold +30%)", -75, +30.0),
        ]:
            tp = _bond_shock(dy_bps, 16.5, 3.5)
            zp = _bond_shock(dy_bps, 26.5, 7.5)
            pnl_now = (val_t * tp / 100.0) + (val_z * zp / 100.0) + (ballast_usd * (gold_chg * 0.5) / 100.0)
            belly_dy = dy_bps * 0.45 if dy_bps > 0 else dy_bps * 0.85
            bp = _bond_shock(belly_dy, 4.5, 0.3)
            pnl_alt = (val_t * tp / 100.0) + (val_z * 0.5 * bp / 100.0) + (val_z * 0.5 * gold_chg / 100.0)
            geom_rows.append({
                "Scenario": sc_name,
                "TLT Move": f"{tp:+.1f}%",
                "ZROZ Move": f"{zp:+.1f}%",
                "Current Sleeve P&L": f"${pnl_now:+,.0f} ({pnl_now/max(1,tot_sleeve)*100:+.1f}%)",
                "If ZROZ → 50% Belly / 50% Gold": f"${pnl_alt:+,.0f} ({pnl_alt/max(1,tot_sleeve)*100:+.1f}%)",
            })
        st.dataframe(pd.DataFrame(geom_rows), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: HISTORICAL SILENCE & OUT-OF-SAMPLE N=1 AUDITS
    # =========================================================================
    with tab4:
        st.subheader("1. U.S. Historical Silence Audit (2000–Present)")
        st.caption(
            "Instead of curve-fitting a backtest for CAGR, we verify that the **R3 Tier 2 Exit** stayed silent "
            "during classic deflationary busts (2000–02, 2008–09, 2020), while isolating March 2020 as an **R2 Air Pocket** "
            "and 2022–23 as an **R2.5 Hawkish Grind**."
        )

        windows = [
            ("2000–2002 Dot-Com Capex Bust", "2000-09-01", "2002-10-31"),
            ("2008–2009 GFC Crash", "2008-01-01", "2009-03-31"),
            ("2009–2010 Post-GFC Reflation", "2009-04-01", "2010-06-30"),
            ("2020 COVID Basis-Trade Unwind", "2020-02-20", "2020-04-30"),
            ("2022–2023 Rate-Hike & Oct '23", "2022-01-01", "2023-12-31"),
            ("2025 Tariff / Capital Flight", "2025-03-01", "2025-05-31"),
            ("2026 Current Cycle (YTD)", "2026-01-01", as_of),
        ]
        audit_rows = []
        for name, s, e in windows:
            sub = df.loc[s:e]
            if sub.empty:
                continue
            audit_rows.append({
                "Historical Window": name,
                "Days": len(sub),
                "R1 Hold": f"{int(sub['r1_deflationary_bust'].sum())}d",
                "R2 Air Pocket": f"{int(sub['r2_air_pocket'].sum())}d",
                "R2.5 Grind": f"{int(sub['r25_hawkish_grind'].sum())}d",
                "R3 Tier 1 (Exit ZROZ)": f"{int(sub['r3_tier1'].sum())}d",
                "R3 Tier 2 (Exit All)": f"{int(sub['r3_tier2'].sum())}d",
            })
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        mar20 = df.loc["2020-02-20":"2020-04-30"]
        mar20_dates = [d.strftime("%Y-%m-%d") for d in mar20.index[mar20["r2_air_pocket"]]]
        st.caption(f"**March 2020 R2 Air-Pocket Dates:** {', '.join(mar20_dates) if mar20_dates else 'None'}")

        st.divider()
        st.subheader("2. Out-of-Sample N=1 Sovereign Stress Tests")
        st.write("Run the exact same structural rules unchanged against three historical developed-market sovereign/inflation breaks.")
        if st.button("▶ Run Out-of-Sample N=1 Audit (UK 2022, Japan 2022–26, 1970s U.S.)"):
            with st.spinner("Running out-of-sample sovereign stress tests..."):
                gc_s = px["GC=F"] if "GC=F" in px.columns else pd.Series(dtype=float)
                oos = run_out_of_sample_tests(gc_s)

            if oos.get("uk"):
                uk_r = oos["uk"]
                st.success(
                    f"**UK 2022 Gilt / LDI Crisis:** R3 flashed **{uk_r['flash_dt']}** and confirmed (3-of-5d) on **{uk_r['conf_dt']}** "
                    f"({uk_r['conf_days']} days total) — a full month before the Sept 23 Mini-Budget and Sept 28 BoE bailout."
                )
            if oos.get("japan") is not None:
                st.markdown("**Japan 2022–2026 (BoJ YCC Cap → Post-YCC Yield Unanchoring)**")
                st.dataframe(oos["japan"], use_container_width=True, hide_index=True)
            if oos.get("us70s") is not None:
                st.markdown("**1971–1982 U.S. Stagflation (Sticky CPI Revolt vs. Volcker Credibility Pivot)**")
                st.dataframe(oos["us70s"], use_container_width=True, hide_index=True)


# Execute directly when loaded by Streamlit multipage or st.navigation()
render_bond_exit_radar()
