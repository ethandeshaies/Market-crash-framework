"""
Global Capex Bust Cycle Framework — Standalone Dashboard & Drop-In Streamlit Tab
Models: v4.1 Peak (80pt Structural + 20pt Execution) | Phase 2 VIX Climax | v3.3 Bottom
Includes: Live yfinance + FRED + Cboe (COR1M/DSPX/SKEW) feeds & Historical Signal Strength Charts

Run standalone:
    streamlit run Capp.py

Integrate later as a tab:
    from Capp import render_capex_cycle_tab
    with tab_capex:
        render_capex_cycle_tab()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# 1. STATIC AUDITED DATASETS & REFERENCE TABLES
# ---------------------------------------------------------------------------

HISTORICAL_CLUSTERS = [
    {
        "Cluster": 1,
        "Shock": "UK Latin American Mining & Canals",
        "Era": "1825–1914",
        "Countries": "UK (#1)",
        "Cases": 1,
        "Peak": "Apr 1825",
        "Trough": "Oct 1826",
        "Duration_Months": 18,
        "Drawdown_Pct": -52,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Secondary mining claims cleared <30c on the pound.",
    },
    {
        "Cluster": 2,
        "Shock": "US Canal, Land & State Debt Boom",
        "Era": "1825–1914",
        "Countries": "US (#2)",
        "Cases": 1,
        "Peak": "Mid-1836",
        "Trough": "1842–1843",
        "Duration_Months": 72,
        "Drawdown_Pct": -46,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: 1838 was a false relief bounce; 7 states defaulted by 1842; ~25% of banks failed.",
    },
    {
        "Cluster": 3,
        "Shock": "British Railway Mania",
        "Era": "1825–1914",
        "Countries": "UK (#3)",
        "Cases": 1,
        "Peak": "Jul/Oct 1845",
        "Trough": "Oct 1848",
        "Duration_Months": 36,
        "Drawdown_Pct": -58,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Pure capex freeze; parliamentary rail capital calls fell -65%.",
    },
    {
        "Cluster": 4,
        "Shock": "US Western Railroads & Telegraph",
        "Era": "1825–1914",
        "Countries": "US (#4)",
        "Cases": 1,
        "Peak": "Aug 1857",
        "Trough": "Oct 1857 / 1858",
        "Duration_Months": 16,
        "Drawdown_Pct": -54,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Ohio Life shadow-bank snap triggered rapid rolling-stock liquidation.",
    },
    {
        "Cluster": 5,
        "Shock": "Transatlantic Rail & Gründerkrach",
        "Era": "1825–1914",
        "Countries": "US (#5), Germany (#6)",
        "Cases": 2,
        "Peak": "Nov 1872 / Sep 1873",
        "Trough": "Jun–Jul 1877",
        "Duration_Months": 50,
        "Drawdown_Pct": -58,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Gold standard + ~18% US Debt/GDP enabled a prolonged 4+ year deflationary cleanse.",
    },
    {
        "Cluster": 6,
        "Shock": "French Union Générale & Bourse Crash",
        "Era": "1825–1914",
        "Countries": "France (#7)",
        "Cases": 1,
        "Peak": "Jan 1882",
        "Trough": "Jan 1885",
        "Duration_Months": 36,
        "Drawdown_Pct": -44,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: Banque de France rescue occurred Jan/Feb 1882 to clear forward settlements; GDP lagged until 1888.",
    },
    {
        "Cluster": 7,
        "Shock": "1890s Global Rail, Land & Credit Bust",
        "Era": "1825–1914",
        "Countries": "Australia (#9), US (#10) [UK #8 EM rescue]",
        "Cases": 3,
        "Peak": "1888–89 (AU) / Jan 1893 (US)",
        "Trough": "1894–95 (AU) / Aug 1896 (US)",
        "Duration_Months": 56,
        "Drawdown_Pct": -52,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: UK 1890 Baring Crisis downgraded to contained EM credit rescue; US/AU suffered multi-year depressions.",
    },
    {
        "Cluster": 8,
        "Shock": "US Copper, Utilities & Trust Panic",
        "Era": "1825–1914",
        "Countries": "US (#11)",
        "Cases": 1,
        "Peak": "Jan 1907",
        "Trough": "Nov 1907",
        "Duration_Months": 10,
        "Drawdown_Pct": -49,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "J.P. Morgan + Treasury clearinghouse liquidity pool truncated broad crash to 10 months.",
    },
    {
        "Cluster": 9,
        "Shock": "1929 Interwar Crash & Great Depression",
        "Era": "1920–1998",
        "Countries": "US (#12), Weimar Germany (#13)",
        "Cases": 2,
        "Peak": "May '27 (DE) / Sep '29 (US)",
        "Trough": "Jul '32 / Mar '33",
        "Duration_Months": 38,
        "Drawdown_Pct": -80,
        "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: Berlin Exchange closed Jul '31–Apr '32; US Path C gold devaluation hit Apr '33.",
    },
    {
        "Cluster": 10,
        "Shock": "1973–74 Nifty Fifty & Stagflation",
        "Era": "1920–1998",
        "Countries": "US (#14)",
        "Cases": 1,
        "Peak": "Jan 1973",
        "Trough": "Oct / Dec 1974",
        "Duration_Months": 22,
        "Drawdown_Pct": -48,
        "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Cash-rich growth monopolies de-rated under real-rate/inflation shock; double-bottom Dec '74.",
    },
    {
        "Cluster": 11,
        "Shock": "1980–82 Energy, Tankers & Rig Glut",
        "Era": "1920–1998",
        "Countries": "Global Energy/Shipping (#15)",
        "Cases": 1,
        "Peak": "Nov 1980",
        "Trough": "Aug 1982 (Oil patch '86)",
        "Duration_Months": 21,
        "Drawdown_Pct": -74,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Massive VLCC/rig orderbook wall; secondhand tanker scrap values fell -70%.",
    },
    {
        "Cluster": 12,
        "Shock": "Japan Zaitech, Land & Bank Bubble",
        "Era": "1920–1998",
        "Countries": "Japan (#16)",
        "Cases": 1,
        "Peak": "Dec 1989",
        "Trough": "Apr 2003 (GFC Mar '09)",
        "Duration_Months": 160,
        "Drawdown_Pct": -80,
        "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Zombie Forbearance",
        "Notes": "Multiple >5% GDP fiscal packages failed because banks evergreened bad loans until Resona nationalization (May '03) + BoJ QE.",
    },
    {
        "Cluster": 13,
        "Shock": "1997–98 Asian Financial Crisis",
        "Era": "1920–1998",
        "Countries": "TH (#17), ID (#18), KR (#19), MY (#20), TW (#21)",
        "Cases": 5,
        "Peak": "Jan/Nov '94 (Primary) / '97 (FX)",
        "Trough": "Jun–Sep '98 / Feb '99",
        "Duration_Months": 48,
        "Drawdown_Pct": -75,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "Audited: TH/KR/MY equities peaked in 1994; 1997 was the FX-peg snap. IMF + bad banks (Danaharta/IBRA) cleared debt.",
    },
    {
        "Cluster": 14,
        "Shock": "2000–03 Global Dot-Com & Telecom Bust",
        "Era": "2000–2003",
        "Countries": "US, UK, DE, FR, SE, FI, CA, JP, KR (#22–30)",
        "Cases": 9,
        "Peak": "Jan–Sep 2000",
        "Trough": "Oct 2002 / Mar 2003",
        "Duration_Months": 31,
        "Drawdown_Pct": -63,
        "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "SOX fell 40% before 1st downward EPS revision; RSP crushed SPY; 2001 Fed cuts triggered +42–45% bear traps.",
    },
    {
        "Cluster": 15,
        "Shock": "2007–09 GFC, Housing & Commodity Bust",
        "Era": "2007–2023",
        "Countries": "CN, AU, BR, RU, IN, NO, GCC, Dry Bulk + US Housing (#31–38, #42)",
        "Cases": 9,
        "Peak": "Oct '07–Jun '08",
        "Trough": "Oct '08–Mar '09",
        "Duration_Months": 11,
        "Drawdown_Pct": -68,
        "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "China 4T RMB (12.5% GDP) + US TARP/QE floored indices rapidly. VIX peaked Nov 20, '08 (80.86), 109 days before SPX 666.",
    },
    {
        "Cluster": 16,
        "Shock": "2011–16 Global Mining & US Shale Bust",
        "Era": "2007–2023",
        "Countries": "Global Mining (#39), US Shale (#40)",
        "Cases": 2,
        "Peak": "Apr '11 (Mining) / Jun '14 (Shale)",
        "Trough": "Jan–Feb 2016",
        "Duration_Months": 38,
        "Drawdown_Pct": -69,
        "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Classic Path A/B cleanse: US rig count -75%, E&P capex -55% (<D&A), Glencore debt cuts.",
    },
    {
        "Cluster": 17,
        "Shock": "2021–23 Cloud, Metaverse, EV & Crypto Bust",
        "Era": "2007–2023",
        "Countries": "US Cloud/ASICs (#41) + EV/Lithium (#44)",
        "Cases": 2,
        "Peak": "Nov 2021",
        "Trough": "Oct 2022 (EV '24)",
        "Duration_Months": 11,
        "Drawdown_Pct": -36,
        "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "Zero 20% Big Tech GAAP write-downs; bottomed on Meta Oct '22 capex pivot + GPU resale -65% + RRP/BoE liquidity.",
    },
]

FALSE_POSITIVE_CONTROLS = pd.DataFrame(
    [
        {
            "Period": "US Tech 1996–1998 ('Irrational Exuberance')",
            "Type": "Peak False-Positive Control",
            "Why Model Stays Out": "Top-decile valuation & rising capex, but Pillar 5 Anti-Blow-Off Gate & tight credit spreads prevented early shorting.",
        },
        {
            "Period": "US Cloud / FAANG 2017–2019",
            "Type": "Peak False-Positive Control",
            "Why Model Stays Out": "Q4 2018 dip hit -19.8%, but hyperscalers remained deeply FCF-positive (Pillar 1 never maxed) and Fed pivoted Jan '19.",
        },
        {
            "Period": "US AI Ramp 2023–2025",
            "Type": "Peak False-Positive Control",
            "Why Model Stays Out": "Extreme concentration & RSP/SPY divergence, but Big Tech self-funded capex from OCF (FCF > 0) with rising ROIC.",
        },
        {
            "Period": "May 2001 (+42% NDX), Nov 2001 (+45% NDX), Dec 2008",
            "Type": "Bottom False-Positive Control",
            "Why Model Stays Out": "Hardened v3.3 requires HY OAS narrowing AND BIZD > 50-DMA AND Valuation/EPS reset floor—blocking bear-market traps.",
        },
    ]
)

MODERN_OVERRIDES = pd.DataFrame(
    [
        {
            "#": 1,
            "Structural Difference (2026–27)": "Sovereign Fiscal Dominance & Debt Wall (~121% Debt/GDP, 6–7% deficit, 2020–21 debt rolling at ~5–7%)",
            "Historical Distortion": "Crash shrinks cap-gains tax receipts -> deficits >10% GDP -> MOVE spikes & TLT supply indigestion before Fed pivots.",
            "Active Override": "Hold 3M T-Bills (SGOV/BIL) during hike pricing; 2Y Notes (SHY/VGSH) on pause. Ban unhedged TLT/ZROZ in Act I. Expect Path C Accord 2.0 to floor nominal SPX in ~6–11m.",
        },
        {
            "#": 2,
            "Structural Difference (2026–27)": "0DTE Options (~66% SPX vol) & Institutional Dispersion (Short index vol / long single-stock vol)",
            "Historical Distortion": "Pins SPX via vanna/charm into quarterly OPEX; 0DTE absorbs crash hedging, capping 30d VIX lower than 2008 (45–58 vs 80+).",
            "Active Override": "Track Cboe DSPX & COR1M. Require COR1M > 25–30 (peaking DSPX) for Pillar 5; trigger Phase 2 VIX Climax at VIX >= 45 + VIX9D/VIX > 1.15 + COR1M > 70.",
        },
        {
            "#": 3,
            "Structural Difference (2026–27)": "$2T+ Private Credit, PE SaaS Wipeout & Off-Balance-Sheet SPVs (GPU ABS, hyperscaler leases)",
            "Historical Distortion": "Quarterly mark-to-model loans & 5% redemption gates keep public HY OAS artificially clean while distress brews off-screen.",
            "Active Override": "Track Public BDCs (BIZD), CCC-vs-B dispersion, distressed par breadth (>7% <80c), ORCL/neocloud CDS, SOFR-IORB, and BTC ($70k liquidity test) alongside BB >= 200 bps.",
        },
        {
            "#": 4,
            "Structural Difference (2026–27)": "Bifurcated Asset Lifespans (3–4 yr rapidly depreciating GPUs vs. 30-yr power/grid shells)",
            "Historical Distortion": "Silicon orders freeze 6–9m before transformer backlogs cancel; 3-yr GPUs become scrap (unlike 2000 dark fiber).",
            "Active Override": "Buy low-IV puts on electrical/power hardware (ETN, cooling) in Act I; trigger Bottom on silicon Book-to-Bill <= 0.80; buy powered shells/grid (never old GPUs) in Act III.",
        },
        {
            "#": 5,
            "Structural Difference (2026–27)": "Price-Inelastic 401(k) Passive Flows (>55% share) vs. Asian 'Godzilla' Repatriation",
            "Historical Distortion": "Bi-weekly payroll bids stretch RSP/SPY divergence 12–18m; 20-day vol-control lookbacks lock out instant systematic V-bounces.",
            "Active Override": "Pair RSP/SPY with white-collar continuing claims & JGB/KRW repatriation flows; fade relief bounces during 20-day vol-control lockout windows.",
        },
        {
            "#": 6,
            "Structural Difference (2026–27)": "Two-Tier Capex Buyers & Moatless LLM Deflation (Cash monopolies vs. cash-burning labs & $0.20/M open-weight models)",
            "Historical Distortion": "MSFT/GOOGL absorb GPU losses quietly via depreciation rather than Ch. 11; 80% of AI capex flipped to external financing.",
            "Active Override": "Apply Cohort B 6–9m Monopoly Stopwatch from Q2 '26 FCF < 0; watch Tier-2 Neoclouds (CRWV) / OpenAI / ORCL RPO cracks & 'permitting delay' excuses.",
        },
        {
            "#": 7,
            "Structural Difference (2026–27)": "Geopolitical / Sovereign AI Floor (Defense & national industrial policy)",
            "Historical Distortion": "State subsidies floor domestic fabs & baseload power ahead of commercial ROI recovery.",
            "Active Override": "Expect early Path C backstops in defense/grid power, reinforcing a bifurcated recovery favoring hard tangibles over commercial silicon multiples.",
        },
    ]
)

# Date-stamped activation dates for slow-moving off-API fundamental pillars (prevents look-ahead bias in history chart)
FUNDAMENTAL_ACTIVATION_DATES = {
    "top_decile_val": "2024-11-01",        # 10 pts: CAPE >= 90th pctile
    "capex_fcf_or_scissor": "2025-10-01",  # 15 pts: Capex > 50% OCF (Q3 '25) -> FCF < 0 (Q2 '26)
    "circular_financing": "2025-10-01",    # 5 pts: Vendor financing / receivables bloat
    "off_bs_spvs": "2025-07-01",           # 5 pts: Off-balance-sheet data-center SPVs
    "customer_conc_ipo": "2026-06-01",     # 5 pts: Top-5 concentration & mega-IPO drain
    "priv_credit_gates_par": "2026-04-15", # 4 pts: Private credit 5% gates / par stress
}

# ---------------------------------------------------------------------------
# 2. LIVE DATA FETCHERS (YFINANCE + FRED + CBOE)
# ---------------------------------------------------------------------------

YF_TICKERS = {
    "US_Core": ["^GSPC", "SPY", "QQQ", "RSP", "IWM", "ETN", "BIZD", "HYG", "SHY", "TLT", "GLD", "GDX", "BTC-USD"],
    "Vol": ["^VIX", "^VIX9D", "^VIX3M", "^VVIX"],
    "Global_Canaries": ["^N225", "^KS11", "^TWII", "^AEX", "^NSEI"],
}

GLOBAL_LABELS = {
    "^N225": "Japan Nikkei 225 (WFE)",
    "^KS11": "S. Korea KOSPI (Memory/HBM)",
    "^TWII": "Taiwan TAIEX (Foundry/ODM)",
    "^AEX": "Netherlands AEX (Lithography)",
    "^NSEI": "India Nifty 50 (Infra Capex)",
    "QQQ": "US Nasdaq-100 (QQQ)",
    "SPY": "US S&P 500 (SPY)",
    "ETN": "Eaton Corp (2nd-Deriv Power)",
}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yf_closes(period: str = "3y") -> pd.DataFrame:
    """Batch-fetch closing prices from Yahoo Finance with MultiIndex safety."""
    all_tickers = YF_TICKERS["US_Core"] + YF_TICKERS["Vol"] + YF_TICKERS["Global_Canaries"]
    try:
        raw = yf.download(
            tickers=all_tickers,
            period=period,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                closes = raw["Close"].copy()
            else:
                closes = raw.xs("Close", axis=1, level=-1).copy()
        else:
            closes = raw[["Close"]].copy()
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        closes = closes.sort_index()
        return closes
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fred_series(series_id: str) -> pd.Series:
    """Fetch a daily FRED time series via public CSV endpoint (no API key required)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        df = pd.read_csv(url, index_col=0, parse_dates=True)
        if df.empty:
            return pd.Series(dtype=float, name=series_id)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        s.name = series_id
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s.sort_index()
    except Exception:
        return pd.Series(dtype=float, name=series_id)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_fred() -> dict[str, pd.Series]:
    series_ids = [
        "BAMLH0A0HYM2",  # US HY OAS (%)
        "BAMLH0A1HYBB",  # US BB OAS (%)
        "BAMLH0A3HYC",   # US CCC OAS (%)
        "DFII10",        # 10Y TIPS Real Yield (%)
        "T10Y2Y",        # 10Y-2Y Spread (%)
        "DGS10",         # 10Y Treasury (%)
        "DGS2",          # 2Y Treasury (%)
        "SOFR",          # Overnight SOFR (%)
        "IORB",          # Interest on Reserve Balances (%)
    ]
    return {sid: fetch_fred_series(sid) for sid in series_ids}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cboe_index(symbol: str) -> pd.Series:
    """Fetch Cboe daily historical index CSV (COR1M, DSPX, SKEW)."""
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
    try:
        df = pd.read_csv(url)
        if df.empty:
            return pd.Series(dtype=float, name=symbol)
        date_col = next((c for c in df.columns if "DATE" in c.upper()), df.columns[0])
        val_col = next(
            (c for c in df.columns if c.upper() in ("CLOSE", symbol.upper())),
            df.columns[-1],
        )
        dates = pd.to_datetime(df[date_col], errors="coerce")
        s = pd.to_numeric(df[val_col], errors="coerce")
        s.index = dates
        s = s.dropna().sort_index()
        s.index = s.index.tz_localize(None)
        s.name = symbol
        return s
    except Exception:
        return pd.Series(dtype=float, name=symbol)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_cboe() -> dict[str, pd.Series]:
    return {sym: fetch_cboe_index(sym) for sym in ["COR1M", "DSPX", "SKEW"]}


# ---------------------------------------------------------------------------
# 3. METRIC HELPERS
# ---------------------------------------------------------------------------

def sma_last(df: pd.DataFrame, col: str, window: int) -> float | None:
    if df.empty or col not in df.columns:
        return None
    s = df[col].dropna()
    if len(s) < window:
        return None
    return float(s.rolling(window).mean().iloc[-1])


def drawdown_from_high(series: pd.Series, lookback_days: int = 252) -> float | None:
    s = series.dropna()
    if s.empty:
        return None
    window = s.iloc[-lookback_days:] if len(s) > lookback_days else s
    peak = window.max()
    if peak == 0 or np.isnan(peak):
        return None
    return float((s.iloc[-1] / peak - 1.0) * 100.0)


def consecutive_days_above_sma(series: pd.Series, window: int = 50, n_days: int = 5) -> bool:
    s = series.dropna()
    if len(s) < window + n_days:
        return False
    sma = s.rolling(window).mean()
    recent = s.iloc[-n_days:] > sma.iloc[-n_days:]
    return bool(recent.all())


def compute_spot_vol_corr(spx: pd.Series, vix: pd.Series, window: int = 10) -> float | None:
    aligned = pd.concat([spx.pct_change(), vix.diff()], axis=1).dropna()
    if len(aligned) < window:
        return None
    aligned.columns = ["spx_ret", "vix_chg"]
    return float(aligned["spx_ret"].rolling(window).corr(aligned["vix_chg"]).iloc[-1])


def fmt_val(val: float | None, fmt: str = "{:.2f}", suffix: str = "") -> str:
    if val is None or np.isnan(val):
        return "N/A"
    return fmt.format(val) + suffix


# ---------------------------------------------------------------------------
# 4. LIVE SCORING ENGINE (v4.1 PEAK, PHASE 2 VIX CLIMAX, v3.3 BOTTOM)
# ---------------------------------------------------------------------------

def evaluate_models(closes: pd.DataFrame, fred: dict[str, pd.Series], manual: dict) -> dict:
    spx_s = closes["^GSPC"].dropna() if "^GSPC" in closes else pd.Series(dtype=float)
    qqq_s = closes["QQQ"].dropna() if "QQQ" in closes else pd.Series(dtype=float)
    rsp_s = closes["RSP"].dropna() if "RSP" in closes else pd.Series(dtype=float)
    spy_s = closes["SPY"].dropna() if "SPY" in closes else pd.Series(dtype=float)
    bizd_s = closes["BIZD"].dropna() if "BIZD" in closes else pd.Series(dtype=float)
    btc_s = closes["BTC-USD"].dropna() if "BTC-USD" in closes else pd.Series(dtype=float)
    vix_s = closes["^VIX"].dropna() if "^VIX" in closes else pd.Series(dtype=float)
    vix9d_s = closes["^VIX9D"].dropna() if "^VIX9D" in closes else pd.Series(dtype=float)
    vix3m_s = closes["^VIX3M"].dropna() if "^VIX3M" in closes else pd.Series(dtype=float)
    vvix_s = closes["^VVIX"].dropna() if "^VVIX" in closes else pd.Series(dtype=float)

    spx_last = float(spx_s.iloc[-1]) if not spx_s.empty else None
    spx_20 = sma_last(closes, "^GSPC", 20)
    spx_50 = sma_last(closes, "^GSPC", 50)
    spx_200 = sma_last(closes, "^GSPC", 200)
    spx_dd = drawdown_from_high(spx_s, 252)

    qqq_last = float(qqq_s.iloc[-1]) if not qqq_s.empty else None
    qqq_200 = sma_last(closes, "QQQ", 200)
    qqq_dd = drawdown_from_high(qqq_s, 252)

    bizd_last = float(bizd_s.iloc[-1]) if not bizd_s.empty else None
    bizd_50 = sma_last(closes, "BIZD", 50)
    btc_last = float(btc_s.iloc[-1]) if not btc_s.empty else None

    vix_last = float(vix_s.iloc[-1]) if not vix_s.empty else None
    vix9d_last = float(vix9d_s.iloc[-1]) if not vix9d_s.empty else None
    vix3m_last = float(vix3m_s.iloc[-1]) if not vix3m_s.empty else None
    vvix_last = float(vvix_s.iloc[-1]) if not vvix_s.empty else None
    vix9d_ratio = (vix9d_last / vix_last) if (vix9d_last and vix_last) else None
    vix_term_ratio = (vix_last / vix3m_last) if (vix_last and vix3m_last) else None
    spot_vol_corr = compute_spot_vol_corr(spx_s, vix_s, 10)

    rsp_spy = (rsp_s / spy_s).dropna()
    rsp_spy_div_60d = False
    rsp_spy_63d_high = False
    if len(rsp_spy) >= 65 and len(spy_s) >= 65:
        rsp_spy_div_60d = bool(
            (rsp_spy.iloc[-1] < rsp_spy.iloc[-63:].max() * 0.99)
            or (rsp_spy.iloc[-1] < rsp_spy.rolling(200).mean().iloc[-1] if len(rsp_spy) >= 200 else False)
        )
        rsp_spy_63d_high = bool(rsp_spy.iloc[-1] >= rsp_spy.iloc[-63:].max() * 0.998)

    canary_tickers = ["^N225", "^KS11", "^TWII", "^AEX"]
    canaries_broken = 0
    canary_details = []
    for tk in canary_tickers:
        if tk in closes:
            s = closes[tk].dropna()
            if len(s) >= 200:
                last_v = float(s.iloc[-1])
                sma200_v = float(s.rolling(200).mean().iloc[-1])
                dd_v = drawdown_from_high(s, 252) or 0.0
                broken = (last_v < sma200_v) or (dd_v <= -8.0)
                if broken:
                    canaries_broken += 1
                canary_details.append((tk, last_v, (last_v / sma200_v - 1) * 100, dd_v, broken))

    hy_s = fred.get("BAMLH0A0HYM2", pd.Series(dtype=float))
    bb_s = fred.get("BAMLH0A1HYBB", pd.Series(dtype=float))
    ccc_s = fred.get("BAMLH0A3HYC", pd.Series(dtype=float))
    tips10_s = fred.get("DFII10", pd.Series(dtype=float))
    t10y2y_s = fred.get("T10Y2Y", pd.Series(dtype=float))
    dgs2_s = fred.get("DGS2", pd.Series(dtype=float))
    sofr_s = fred.get("SOFR", pd.Series(dtype=float))
    iorb_s = fred.get("IORB", pd.Series(dtype=float))

    hy_bps = float(hy_s.iloc[-1] * 100) if not hy_s.empty else None
    hy_3y_low_bps = float(hy_s.min() * 100) if not hy_s.empty else None
    hy_1y_peak_bps = float(hy_s.iloc[-252:].max() * 100) if len(hy_s) >= 20 else None
    bb_bps = float(bb_s.iloc[-1] * 100) if not bb_s.empty else None
    ccc_bps = float(ccc_s.iloc[-1] * 100) if not ccc_s.empty else None
    tips10 = float(tips10_s.iloc[-1]) if not tips10_s.empty else None
    t10y2y = float(t10y2y_s.iloc[-1]) if not t10y2y_s.empty else None
    dgs2 = float(dgs2_s.iloc[-1]) if not dgs2_s.empty else None

    repo_df = pd.concat([sofr_s, iorb_s], axis=1).dropna()
    repo_spread_bps = float((repo_df.iloc[-1, 0] - repo_df.iloc[-1, 1]) * 100) if not repo_df.empty else None

    # --- MODEL 1: v4.1 PEAK SCORECARD ---
    p1_score = (10 if manual["top_decile_val"] else 0) + (15 if manual["capex_fcf_or_scissor"] else 0)
    p2_score = (8 if (rsp_spy_div_60d or manual["force_breadth_div"]) else 0) + min(12, canaries_broken * 3)
    p3_score = (
        (5 if manual["circular_financing"] else 0)
        + (5 if manual["off_bs_spvs"] else 0)
        + (5 if manual["customer_conc_ipo"] else 0)
    )

    p4_real_rate = 6 if (tips10 is not None and tips10 >= 2.0) else 0
    p4_bizd = 4 if (bizd_last is not None and bizd_50 is not None and bizd_last < bizd_50) else 0
    p4_priv_manual = 4 if manual["priv_credit_gates_par"] else 0
    p4_bb = 3 if (bb_bps is not None and bb_bps >= 200.0) else 0
    hy_widened_50 = (hy_bps is not None and hy_3y_low_bps is not None and (hy_bps - hy_3y_low_bps) >= 50.0)
    repo_stressed = (repo_spread_bps is not None and repo_spread_bps >= 25.0)
    btc_broken = (btc_last is not None and btc_last < 70000.0)
    p4_pub_liq = 3 if (hy_widened_50 or repo_stressed or btc_broken) else 0
    p4_score = p4_real_rate + p4_bizd + p4_priv_manual + p4_bb + p4_pub_liq

    structural_score = p1_score + p2_score + p3_score + p4_score

    anti_blowoff_active = bool(
        spot_vol_corr is not None and spot_vol_corr > 0.25 and vix_last is not None and vix_last >= 18.0
    )
    spx_below_50 = bool(spx_last is not None and spx_50 is not None and spx_last < spx_50)
    spx_or_qqq_below_200 = bool(
        (spx_last is not None and spx_200 is not None and spx_last < spx_200)
        or (qqq_last is not None and qqq_200 is not None and qqq_last < qqq_200)
    )
    p5_trend = (4 if spx_below_50 else 0) + (4 if spx_or_qqq_below_200 else 0)

    spx_below_20 = bool(spx_last is not None and spx_20 is not None and spx_last < spx_20)
    p5_right_shoulder = (
        6
        if (manual["failed_right_shoulder"] and spx_below_20)
        else (3 if (manual["failed_right_shoulder"] or (spx_below_20 and (spx_dd or 0) <= -3.0)) else 0)
    )

    corr_confirmed = bool(
        (manual["cor1m"] >= 25.0 and manual["dspx_peaking"])
        or (manual["skew_pctile"] >= 90 and p4_bizd > 0)
    )
    p5_corr = 6 if corr_confirmed else 0

    spx_5d_above_50 = consecutive_days_above_sma(spx_s, 50, 5)
    bizd_above_50 = bool(bizd_last is not None and bizd_50 is not None and bizd_last > bizd_50)
    reset_triggered = bool(
        (spx_5d_above_50 and bizd_above_50)
        or manual["preemptive_bazooka"]
        or manual["organic_ai_rev_catchup"]
    )
    execution_score = 0 if reset_triggered else (p5_trend + p5_right_shoulder + p5_corr)
    v41_total = structural_score + execution_score

    # --- MODEL 2: PHASE 2 VIX CLIMAX ---
    vix_p1 = bool(
        vix_last is not None
        and vix_last >= 45.0
        and ((vix9d_ratio is not None and vix9d_ratio > 1.15) or (vix_term_ratio is not None and vix_term_ratio > 1.15))
    )
    vvix_lower_high = bool(len(vvix_s) >= 20 and vvix_s.iloc[-1] < vvix_s.iloc[-20:].max() * 0.94)
    vix_p2 = bool(vix_last is not None and vix_last >= 40.0 and (vvix_lower_high or manual["vix_intraday_drop_12"]))
    vix_p3 = bool(manual["cor1m"] >= 70.0)
    vix_p4 = bool(repo_stressed or manual["fed_verbal_intervention"])
    vix_climax_count = sum([vix_p1, vix_p2, vix_p3, vix_p4])

    # --- MODEL 3: v3.3 HARDENED BOTTOM ---
    b_p1 = bool(manual["silicon_btb_le_080"])
    b_p2_ab = bool(manual["path_a_capex_cut_30"] or manual["path_b_gpu_resale_50"])
    b_p2_c = bool(manual["path_c_accord_20"])
    b_p2 = b_p2_ab or b_p2_c
    b_p3 = bool(
        manual["sector_wt_drop_35"]
        and (rsp_spy_63d_high or manual["breadth_20d_thrust"])
        and manual["val_or_eps_reset"]
    )

    hy_narrowed_15 = bool(
        hy_bps is not None
        and hy_1y_peak_bps is not None
        and hy_1y_peak_bps >= 450.0
        and ((hy_1y_peak_bps - hy_bps) / hy_1y_peak_bps >= 0.15 or (hy_1y_peak_bps - hy_bps) >= 100.0)
    )
    curve_bull_steepening = False
    if len(t10y2y_s) >= 22 and len(dgs2_s) >= 22:
        curve_bull_steepening = bool(
            (t10y2y_s.iloc[-1] > t10y2y_s.iloc[-21]) and (dgs2_s.iloc[-1] < dgs2_s.iloc[-21])
        )
    b_p4 = bool(hy_narrowed_15 and bizd_above_50 and curve_bull_steepening)
    bottom_count = sum([b_p1, b_p2, b_p3, b_p4])

    return {
        "live": {
            "spx": spx_last, "spx_20": spx_20, "spx_50": spx_50, "spx_200": spx_200, "spx_dd": spx_dd,
            "qqq": qqq_last, "qqq_200": qqq_200, "qqq_dd": qqq_dd,
            "bizd": bizd_last, "bizd_50": bizd_50, "btc": btc_last,
            "vix": vix_last, "vix9d": vix9d_last, "vix3m": vix3m_last, "vvix": vvix_last,
            "vix9d_ratio": vix9d_ratio, "vix_term_ratio": vix_term_ratio, "spot_vol_corr": spot_vol_corr,
            "hy_bps": hy_bps, "bb_bps": bb_bps, "ccc_bps": ccc_bps,
            "tips10": tips10, "t10y2y": t10y2y, "dgs2": dgs2, "repo_spread_bps": repo_spread_bps,
            "canaries_broken": canaries_broken, "canary_details": canary_details,
            "rsp_spy_div_60d": rsp_spy_div_60d, "rsp_spy_63d_high": rsp_spy_63d_high,
            "spx_5d_above_50": spx_5d_above_50, "bizd_above_50": bizd_above_50,
            "curve_bull_steepening": curve_bull_steepening,
        },
        "v41": {
            "p1": p1_score, "p2": p2_score, "p3": p3_score, "p4": p4_score,
            "structural": structural_score,
            "p5_trend": p5_trend, "p5_right_shoulder": p5_right_shoulder, "p5_corr": p5_corr,
            "execution": execution_score, "total": v41_total,
            "anti_blowoff_active": anti_blowoff_active, "reset_triggered": reset_triggered,
            "armed": structural_score >= 65,
            "triggered": (structural_score >= 65 and execution_score >= 14 and not reset_triggered and not anti_blowoff_active),
        },
        "vix_climax": {
            "p1": vix_p1, "p2": vix_p2, "p3": vix_p3, "p4": vix_p4, "count": vix_climax_count,
        },
        "v33_bottom": {
            "p1": b_p1, "p2": b_p2, "p2_ab": b_p2_ab, "p2_c": b_p2_c,
            "p3": b_p3, "p4": b_p4, "count": bottom_count,
        },
    }


# ---------------------------------------------------------------------------
# 5. VECTORIZED HISTORICAL SIGNAL ENGINE (ZERO LOOK-AHEAD BIAS)
# ---------------------------------------------------------------------------

def compute_signal_history(
    closes: pd.DataFrame,
    fred: dict[str, pd.Series],
    cboe: dict[str, pd.Series],
    use_fundamental_schedule: bool = True,
) -> pd.DataFrame:
    """Compute daily history for v4.1 Peak, Pure Market-Only Score, VIX Climax & v3.3 Bottom."""
    if closes.empty or "^GSPC" not in closes:
        return pd.DataFrame()

    spx = closes["^GSPC"].dropna()
    if spx.empty:
        return pd.DataFrame()
    idx = spx.index

    def align(s: pd.Series | None) -> pd.Series:
        if s is None or s.empty:
            return pd.Series(np.nan, index=idx)
        return s.dropna().reindex(idx).ffill()

    qqq = align(closes["QQQ"]) if "QQQ" in closes else pd.Series(np.nan, index=idx)
    rsp = align(closes["RSP"]) if "RSP" in closes else pd.Series(np.nan, index=idx)
    spy = align(closes["SPY"]) if "SPY" in closes else pd.Series(np.nan, index=idx)
    bizd = align(closes["BIZD"]) if "BIZD" in closes else pd.Series(np.nan, index=idx)
    btc = align(closes["BTC-USD"]) if "BTC-USD" in closes else pd.Series(np.nan, index=idx)
    vix = align(closes["^VIX"]) if "^VIX" in closes else pd.Series(np.nan, index=idx)
    vix9d = align(closes["^VIX9D"]) if "^VIX9D" in closes else pd.Series(np.nan, index=idx)
    vix3m = align(closes["^VIX3M"]) if "^VIX3M" in closes else pd.Series(np.nan, index=idx)
    vvix = align(closes["^VVIX"]) if "^VVIX" in closes else pd.Series(np.nan, index=idx)

    spx_20 = spx.rolling(20).mean()
    spx_50 = spx.rolling(50).mean()
    spx_200 = spx.rolling(200).mean()
    qqq_200 = qqq.rolling(200).mean()
    bizd_50 = bizd.rolling(50).mean()

    hy_bps = align(fred.get("BAMLH0A0HYM2")) * 100.0
    bb_bps = align(fred.get("BAMLH0A1HYBB")) * 100.0
    tips10 = align(fred.get("DFII10"))
    t10y2y = align(fred.get("T10Y2Y"))
    dgs2 = align(fred.get("DGS2"))
    repo_bps = (align(fred.get("SOFR")) - align(fred.get("IORB"))) * 100.0

    cor1m = align(cboe.get("COR1M"))
    dspx = align(cboe.get("DSPX"))
    skew = align(cboe.get("SKEW"))
    skew_pctile = skew.rolling(252, min_periods=60).rank(pct=True) * 100.0

    # Pillar 1 & 3 + Private Credit Schedule (44 pts max)
    p1 = pd.Series(0.0, index=idx)
    p3 = pd.Series(0.0, index=idx)
    p4_priv_sched = pd.Series(0.0, index=idx)
    if use_fundamental_schedule:
        p1 += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["top_decile_val"]), 10.0, 0.0)
        p1 += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["capex_fcf_or_scissor"]), 15.0, 0.0)
        p3 += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["circular_financing"]), 5.0, 0.0)
        p3 += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["off_bs_spvs"]), 5.0, 0.0)
        p3 += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["customer_conc_ipo"]), 5.0, 0.0)
        p4_priv_sched += np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["priv_credit_gates_par"]), 4.0, 0.0)

    # Pillar 2: Breadth & 4 Global Canaries (20 pts, 100% Market-Driven)
    rsp_spy = rsp / spy
    rsp_spy_200 = rsp_spy.rolling(200).mean()
    rsp_div = (rsp_spy < rsp_spy.rolling(63).max() * 0.99) | (rsp_spy < rsp_spy_200)
    p2_breadth = rsp_div.fillna(False).astype(float) * 8.0

    canaries_broken = pd.Series(0.0, index=idx)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in closes:
            cs = align(closes[tk])
            cs_200 = cs.rolling(200).mean()
            cs_dd = (cs / cs.rolling(252, min_periods=20).max() - 1.0) * 100.0
            canaries_broken += ((cs < cs_200) | (cs_dd <= -8.0)).fillna(False).astype(float)
    p2_canaries = (canaries_broken * 3.0).clip(upper=12.0)
    p2 = p2_breadth + p2_canaries

    # Pillar 4: Credit & Cost of Capital (16 Market pts + 4 Schedule pts = 20 pts)
    p4_real = (tips10 >= 2.0).fillna(False).astype(float) * 6.0
    p4_bizd = (bizd < bizd_50).fillna(False).astype(float) * 4.0
    p4_bb = (bb_bps >= 200.0).fillna(False).astype(float) * 3.0
    hy_exp_low = hy_bps.expanding(min_periods=20).min()
    hy_widen_50 = (hy_bps - hy_exp_low) >= 50.0
    repo_stress = repo_bps >= 25.0
    btc_stress = (idx >= pd.Timestamp("2025-01-01")) & (btc < 70000.0)
    p4_liq = (hy_widen_50 | repo_stress | btc_stress).fillna(False).astype(float) * 3.0

    p4_market = p4_real + p4_bizd + p4_bb + p4_liq
    p4 = p4_market + p4_priv_sched

    structural = p1 + p2 + p3 + p4

    # Pillar 5: Execution & Correlation Gate (20 pts, 100% Market-Driven)
    p5_trend = (
        (spx < spx_50).fillna(False).astype(float) * 4.0
        + ((spx < spx_200) | (qqq < qqq_200)).fillna(False).astype(float) * 4.0
    )

    spx_dd_63 = (spx / spx.rolling(63, min_periods=10).max() - 1.0) * 100.0
    recently_below_50 = (spx < spx_50).rolling(30).max().fillna(0).astype(bool)
    p5_rs = (
        (spx < spx_20).fillna(False).astype(float) * 3.0
        + ((spx < spx_20) & recently_below_50 & (spx_dd_63 <= -3.0)).fillna(False).astype(float) * 3.0
    )

    dspx_peaking = (dspx < dspx.rolling(10).max() * 0.97) | (cor1m.diff(5) > 3.0)
    corr_confirm = ((cor1m >= 25.0) & dspx_peaking) | ((skew_pctile >= 90.0) & (bizd < bizd_50))
    p5_corr = corr_confirm.fillna(False).astype(float) * 6.0

    reset_gate = ((spx > spx_50).rolling(5).sum() == 5) & (bizd > bizd_50)
    execution = pd.Series(np.where(reset_gate.fillna(False), 0.0, p5_trend + p5_rs + p5_corr), index=idx)

    v41_total = structural + execution

    # Pure Market-Only Score (P2 20 + P4_mkt 16 + P5 20 = 56 pts max -> normalized 0-100)
    market_only_pct = ((p2 + p4_market + execution) / 56.0) * 100.0

    # Phase 2 VIX Climax (0-4)
    vc_p1 = (vix >= 45.0) & (((vix9d / vix) > 1.15) | ((vix / vix3m) > 1.15))
    vc_p2 = (vix >= 40.0) & (vvix < vvix.rolling(20).max() * 0.94)
    vc_p3 = cor1m >= 70.0
    vc_p4 = repo_stress
    vix_climax = (
        vc_p1.fillna(False).astype(int)
        + vc_p2.fillna(False).astype(int)
        + vc_p3.fillna(False).astype(int)
        + vc_p4.fillna(False).astype(int)
    )

    # v3.3 Market-Only Bottom Proxy (0-2 Market Pillars)
    rsp_63_hi = rsp_spy >= rsp_spy.rolling(63).max() * 0.998
    hy_1y_pk = hy_bps.rolling(252, min_periods=20).max()
    hy_narrow = (hy_1y_pk >= 450.0) & (((hy_1y_pk - hy_bps) / hy_1y_pk >= 0.15) | ((hy_1y_pk - hy_bps) >= 100.0))
    bull_steep = (t10y2y > t10y2y.shift(21)) & (dgs2 < dgs2.shift(21))
    bot_p4 = hy_narrow & (bizd > bizd_50) & bull_steep
    bottom_mkt = rsp_63_hi.fillna(False).astype(int) + bot_p4.fillna(False).astype(int)

    return pd.DataFrame(
        {
            "SPX": spx,
            "v41_Total": v41_total,
            "Structural_80": structural,
            "Execution_20": execution,
            "Market_Only_100": market_only_pct,
            "VIX_Climax_4": vix_climax,
            "Bottom_Mkt_2": bottom_mkt,
            "COR1M": cor1m,
            "DSPX": dspx,
            "SKEW_Pctile": skew_pctile,
            "Trigger_Active": (structural >= 65.0) & (execution >= 14.0) & (~reset_gate.fillna(False)),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# 6. PLOTLY VISUALIZATION BUILDERS
# ---------------------------------------------------------------------------

def plot_v41_gauges(v41: dict) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "indicator"}, {"type": "indicator"}]],
        subplot_titles=("v4.1 Structural Fragility ('Fuel')", "Pillar 5 Execution & Correlation ('Spark')"),
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=v41["structural"],
            number={"suffix": " / 80"},
            gauge={
                "axis": {"range": [0, 80]},
                "bar": {"color": "#EF553B" if v41["structural"] >= 65 else "#FFA15A"},
                "steps": [
                    {"range": [0, 40], "color": "rgba(0,204,150,0.18)"},
                    {"range": [40, 65], "color": "rgba(255,161,90,0.22)"},
                    {"range": [65, 80], "color": "rgba(239,85,59,0.28)"},
                ],
                "threshold": {"line": {"color": "#EF553B", "width": 3}, "thickness": 0.8, "value": 65},
            },
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=v41["execution"],
            number={"suffix": " / 20"},
            gauge={
                "axis": {"range": [0, 20]},
                "bar": {"color": "#EF553B" if v41["execution"] >= 14 else "#636EFA"},
                "steps": [
                    {"range": [0, 8], "color": "rgba(0,204,150,0.18)"},
                    {"range": [8, 14], "color": "rgba(255,161,90,0.22)"},
                    {"range": [14, 20], "color": "rgba(239,85,59,0.28)"},
                ],
                "threshold": {"line": {"color": "#EF553B", "width": 3}, "thickness": 0.8, "value": 14},
            },
        ),
        row=1,
        col=2,
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_signal_history(hist: pd.DataFrame, lookback_days: int) -> go.Figure:
    df = hist.iloc[-lookback_days:] if len(hist) > lookback_days else hist

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.52, 0.25, 0.23],
        specs=[[{"secondary_y": True}], [{}], [{}]],
        subplot_titles=(
            "v4.1 Signal Strength Over Time (Full Composite vs. Pure Market-Only) & S&P 500",
            "Pillar 5 Execution & Correlation Gate ('The Spark', 0–20 | Trigger >= 14)",
            "Phase 2 VIX Climax (0–4) & v3.3 Market Bottom Proxy (0–2)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["v41_Total"], name="v4.1 Composite (0–100)",
            line=dict(color="#EF553B", width=2.3),
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Market_Only_100"], name="Pure Market-Only Score (0–100%)",
            line=dict(color="#FFA15A", width=1.6, dash="dot"),
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Structural_80"], name="Structural Fragility (0–80)",
            line=dict(color="#AB63FA", width=1.4), opacity=0.75,
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["SPX"], name="S&P 500 (Right Axis)",
            line=dict(color="#636EFA", width=1.8), opacity=0.85,
        ),
        row=1, col=1, secondary_y=True,
    )
    fig.add_hline(y=79, line_dash="dash", line_color="#EF553B", row=1, col=1, annotation_text="Trigger Zone (79+)")
    fig.add_hline(y=65, line_dash="dot", line_color="#FECB52", row=1, col=1, annotation_text="Armed (65)")

    # Shade active full-trigger windows
    trig_mask = df["Trigger_Active"]
    if trig_mask.any():
        in_span = False
        start_dt = None
        for dt, active in trig_mask.items():
            if active and not in_span:
                start_dt, in_span = dt, True
            elif not active and in_span:
                fig.add_vrect(x0=start_dt, x1=dt, fillcolor="rgba(239,85,59,0.14)", line_width=0, row=1, col=1)
                in_span = False
        if in_span:
            fig.add_vrect(x0=start_dt, x1=df.index[-1], fillcolor="rgba(239,85,59,0.14)", line_width=0, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Execution_20"], name="Pillar 5 Execution (0–20)",
            fill="tozeroy", line=dict(color="#19D3F3", width=1.8), fillcolor="rgba(25,211,243,0.18)",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=14, line_dash="dash", line_color="#EF553B", row=2, col=1, annotation_text="Exec Trigger (14/20)")

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["VIX_Climax_4"], name="Phase 2 VIX Climax (0–4)",
            line=dict(color="#FECB52", width=2, shape="hv"),
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Bottom_Mkt_2"], name="v3.3 Market Bottom Proxy (0–2)",
            line=dict(color="#00CC96", width=2, shape="hv"),
        ),
        row=3, col=1,
    )

    fig.update_yaxes(title_text="Score", range=[0, 105], row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="S&P 500", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Exec (0–20)", range=[0, 21], row=2, col=1)
    fig.update_yaxes(title_text="Pillars", range=[-0.2, 4.3], row=3, col=1)
    fig.update_layout(
        height=740,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def plot_us_technical_gates(closes: pd.DataFrame, lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.42, 0.33, 0.25],
        subplot_titles=(
            "S&P 500 (^GSPC) vs. 20 / 50 / 200-DMA",
            "Nasdaq-100 (QQQ) vs. 50 / 200-DMA",
            "Equal-Weight Breadth Ratio (RSP / SPY) vs. 63-Day High",
        ),
    )
    if "^GSPC" in closes:
        spx = closes["^GSPC"].dropna()
        spx_sma20 = spx.rolling(20).mean()
        spx_sma50 = spx.rolling(50).mean()
        spx_sma200 = spx.rolling(200).mean()
        sl = slice(-lookback_days, None)
        fig.add_trace(go.Scatter(x=spx.index[sl], y=spx.iloc[sl], name="SPX", line=dict(width=2, color="#636EFA")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx_sma20.index[sl], y=spx_sma20.iloc[sl], name="20-DMA", line=dict(width=1, dash="dot", color="#AB63FA")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx_sma50.index[sl], y=spx_sma50.iloc[sl], name="50-DMA", line=dict(width=1.4, color="#FFA15A")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx_sma200.index[sl], y=spx_sma200.iloc[sl], name="200-DMA", line=dict(width=1.8, color="#EF553B")), row=1, col=1)

    if "QQQ" in closes:
        qqq = closes["QQQ"].dropna()
        qqq_50 = qqq.rolling(50).mean()
        qqq_200 = qqq.rolling(200).mean()
        sl = slice(-lookback_days, None)
        fig.add_trace(go.Scatter(x=qqq.index[sl], y=qqq.iloc[sl], name="QQQ", line=dict(width=2, color="#00CC96")), row=2, col=1)
        fig.add_trace(go.Scatter(x=qqq_50.index[sl], y=qqq_50.iloc[sl], name="QQQ 50-DMA", line=dict(width=1.3, color="#FFA15A"), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=qqq_200.index[sl], y=qqq_200.iloc[sl], name="QQQ 200-DMA", line=dict(width=1.8, color="#EF553B"), showlegend=False), row=2, col=1)

    if "RSP" in closes and "SPY" in closes:
        ratio = (closes["RSP"] / closes["SPY"]).dropna()
        r_hi63 = ratio.rolling(63).max()
        sl = slice(-lookback_days, None)
        fig.add_trace(go.Scatter(x=ratio.index[sl], y=ratio.iloc[sl], name="RSP/SPY", line=dict(width=2, color="#19D3F3")), row=3, col=1)
        fig.add_trace(go.Scatter(x=r_hi63.index[sl], y=r_hi63.iloc[sl], name="63d High (v3.3)", line=dict(width=1.2, dash="dash", color="#FECB52")), row=3, col=1)

    fig.update_layout(height=680, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_global_cascade(closes: pd.DataFrame, selected_tickers: list[str], lookback_days: int, mode: str) -> go.Figure:
    fig = go.Figure()
    for tk in selected_tickers:
        if tk not in closes:
            continue
        s = closes[tk].dropna()
        if s.empty:
            continue
        s_win = s.iloc[-lookback_days:] if len(s) > lookback_days else s
        label = GLOBAL_LABELS.get(tk, tk)
        if mode == "Drawdown from Period High (%)":
            y = (s_win / s_win.cummax() - 1.0) * 100.0
        elif mode == "Indexed to 100":
            y = (s_win / s_win.iloc[0]) * 100.0
        else:
            sma200 = s.rolling(200).mean().reindex(s_win.index)
            y = (s_win / sma200 - 1.0) * 100.0
        fig.add_trace(go.Scatter(x=s_win.index, y=y, name=label, mode="lines", line=dict(width=2)))

    if mode == "% Distance from 200-DMA":
        fig.add_hline(y=0, line_dash="dash", line_color="#EF553B", annotation_text="200-DMA Break Line")
    elif mode == "Drawdown from Period High (%)":
        fig.add_hline(y=-8, line_dash="dot", line_color="#FFA15A", annotation_text="Pillar 2 Canary (-8%)")
        fig.add_hline(y=-20, line_dash="dash", line_color="#EF553B", annotation_text="Bear Market (-20%)")

    fig.update_layout(
        title=f"Global AI & Capex Supply-Chain Cascade — {mode}",
        yaxis_title=mode,
        height=460,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_credit_plumbing(closes: pd.DataFrame, fred: dict[str, pd.Series], lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
        subplot_titles=(
            "Public Credit Spreads (FRED: HY OAS & BB OAS, bps)",
            "Private Credit Proxy (BIZD) vs. 50-DMA",
            "10Y TIPS Real Yield (%) & 2s10s Curve (%)",
            "Liquidity Barometers: BTC-USD ($70k Floor) & SPX/Gold",
        ),
        specs=[[{}, {}], [{"secondary_y": True}, {"secondary_y": True}]],
    )
    sl = slice(-lookback_days, None)

    hy = fred.get("BAMLH0A0HYM2", pd.Series(dtype=float)) * 100
    bb = fred.get("BAMLH0A1HYBB", pd.Series(dtype=float)) * 100
    if not hy.empty:
        fig.add_trace(go.Scatter(x=hy.index[sl], y=hy.iloc[sl], name="HY OAS (bps)", line=dict(color="#EF553B", width=2)), row=1, col=1)
    if not bb.empty:
        fig.add_trace(go.Scatter(x=bb.index[sl], y=bb.iloc[sl], name="BB OAS (bps)", line=dict(color="#FFA15A", width=1.8)), row=1, col=1)
        fig.add_hline(y=200, line_dash="dash", line_color="#FECB52", row=1, col=1, annotation_text="BB 200bps Trigger")

    if "BIZD" in closes:
        bizd = closes["BIZD"].dropna()
        bizd_50 = bizd.rolling(50).mean()
        fig.add_trace(go.Scatter(x=bizd.index[sl], y=bizd.iloc[sl], name="BIZD", line=dict(color="#636EFA", width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=bizd_50.index[sl], y=bizd_50.iloc[sl], name="BIZD 50-DMA", line=dict(color="#EF553B", dash="dash", width=1.5)), row=1, col=2)

    tips = fred.get("DFII10", pd.Series(dtype=float))
    curve = fred.get("T10Y2Y", pd.Series(dtype=float))
    if not tips.empty:
        fig.add_trace(go.Scatter(x=tips.index[sl], y=tips.iloc[sl], name="10Y Real Yield (%)", line=dict(color="#AB63FA", width=2)), row=2, col=1, secondary_y=False)
        fig.add_hline(y=2.0, line_dash="dot", line_color="#EF553B", row=2, col=1)
    if not curve.empty:
        fig.add_trace(go.Scatter(x=curve.index[sl], y=curve.iloc[sl], name="10Y-2Y Spread (%)", line=dict(color="#00CC96", width=1.6)), row=2, col=1, secondary_y=True)

    if "BTC-USD" in closes:
        btc = closes["BTC-USD"].dropna()
        fig.add_trace(go.Scatter(x=btc.index[sl], y=btc.iloc[sl], name="BTC-USD", line=dict(color="#FFA15A", width=2)), row=2, col=2, secondary_y=False)
        fig.add_hline(y=70000, line_dash="dash", line_color="#EF553B", row=2, col=2)
    if "^GSPC" in closes and "GLD" in closes:
        spx_gld = (closes["^GSPC"] / closes["GLD"]).dropna()
        fig.add_trace(go.Scatter(x=spx_gld.index[sl], y=spx_gld.iloc[sl], name="SPX / GLD (Real)", line=dict(color="#FECB52", width=1.6)), row=2, col=2, secondary_y=True)

    fig.update_layout(height=620, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_vol_term_structure(closes: pd.DataFrame, cboe: dict[str, pd.Series], lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.42, 0.29, 0.29],
        subplot_titles=(
            "VIX Complex: 9-Day (^VIX9D), 30-Day (^VIX) & 3-Month (^VIX3M)",
            "Term Structure Ratios: VIX9D/VIX & VIX/VIX3M (Inversion Trigger > 1.15)",
            "Cboe Dispersion (DSPX) vs. 1M Implied Correlation (COR1M)",
        ),
    )
    sl = slice(-lookback_days, None)
    for tk, color in [("^VIX9D", "#EF553B"), ("^VIX", "#636EFA"), ("^VIX3M", "#00CC96")]:
        if tk in closes:
            s = closes[tk].dropna()
            fig.add_trace(go.Scatter(x=s.index[sl], y=s.iloc[sl], name=tk.replace("^", ""), line=dict(color=color, width=1.8)), row=1, col=1)
    fig.add_hline(y=45, line_dash="dash", line_color="#EF553B", row=1, col=1, annotation_text="Phase 2 Climax (>=45)")
    fig.add_hline(y=20, line_dash="dot", line_color="#00CC96", row=1, col=1, annotation_text="Low-IV Put Zone (<20)")

    if "^VIX9D" in closes and "^VIX" in closes:
        r9 = (closes["^VIX9D"] / closes["^VIX"]).dropna()
        fig.add_trace(go.Scatter(x=r9.index[sl], y=r9.iloc[sl], name="VIX9D / VIX", line=dict(color="#FFA15A", width=1.8)), row=2, col=1)
    if "^VIX" in closes and "^VIX3M" in closes:
        r3m = (closes["^VIX"] / closes["^VIX3M"]).dropna()
        fig.add_trace(go.Scatter(x=r3m.index[sl], y=r3m.iloc[sl], name="VIX / VIX3M", line=dict(color="#AB63FA", width=1.8)), row=2, col=1)
    fig.add_hline(y=1.15, line_dash="dash", line_color="#EF553B", row=2, col=1, annotation_text="Extreme Backwardation (1.15)")
    fig.add_hline(y=1.0, line_dash="dot", line_color="#FECB52", row=2, col=1)

    cor1m = cboe.get("COR1M", pd.Series(dtype=float))
    dspx = cboe.get("DSPX", pd.Series(dtype=float))
    if not cor1m.empty:
        fig.add_trace(go.Scatter(x=cor1m.index[sl], y=cor1m.iloc[sl], name="COR1M", line=dict(color="#19D3F3", width=2)), row=3, col=1)
        fig.add_hline(y=25, line_dash="dot", line_color="#FFA15A", row=3, col=1, annotation_text="P5C Gate (25)")
        fig.add_hline(y=70, line_dash="dash", line_color="#EF553B", row=3, col=1, annotation_text="Climax (70)")
    if not dspx.empty:
        fig.add_trace(go.Scatter(x=dspx.index[sl], y=dspx.iloc[sl], name="DSPX", line=dict(color="#FF6692", width=1.6)), row=3, col=1)

    fig.update_layout(height=680, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_historical_clusters(df_hist: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df_hist,
        x="Duration_Months",
        y="Drawdown_Pct",
        size="Cases",
        color="Cleansing",
        symbol="Cohort",
        hover_name="Shock",
        hover_data={
            "Countries": True,
            "Peak": True,
            "Trough": True,
            "Duration_Months": True,
            "Drawdown_Pct": True,
            "Notes": True,
            "Cases": True,
        },
        color_discrete_map={
            "Deflationary (Path A/B)": "#636EFA",
            "Policy Bailout (Path C)": "#00CC96",
            "Zombie Forbearance": "#EF553B",
        },
        size_max=34,
        title="Audited Capex Bust Clusters (1825–2023): Peak-to-Trough Duration vs. Equity Drawdown",
    )
    fig.add_vrect(
        x0=6, x1=12, fillcolor="rgba(0,204,150,0.10)", line_width=0,
        annotation_text="Path C Bailout Window (6–12m)", annotation_position="top left",
    )
    fig.add_vrect(
        x0=20, x1=38, fillcolor="rgba(99,110,250,0.08)", line_width=0,
        annotation_text="Classic Unassisted Bust (20–38m)", annotation_position="top right",
    )
    fig.update_layout(
        xaxis_title="Peak-to-Trough Duration (Months)",
        yaxis_title="Peak-to-Trough Equity Drawdown (%)",
        height=490,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_monopoly_stopwatch(months_since_ocf50: int, months_since_fcf_neg: int) -> go.Figure:
    categories = [
        "Cohort A: Debt-Led (Capex > 50% OCF)",
        "Cohort A: Debt-Led (FCF < 0)",
        "Cohort B: Cash Monopoly (Capex > 50% OCF)",
        "Cohort B: Cash Monopoly (FCF < 0)",
    ]
    medians = [28, 22, 13, 6]
    lows = [20, 15, 9, 3]
    highs = [36, 30, 16, 9]

    fig = go.Figure()
    for i, cat in enumerate(categories):
        fig.add_trace(
            go.Scatter(
                x=[lows[i], highs[i]],
                y=[cat, cat],
                mode="lines",
                line=dict(color="#636EFA" if "Cohort A" in cat else "#FFA15A", width=10),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=medians,
            y=categories,
            mode="markers+text",
            marker=dict(size=14, color="#FFFFFF", line=dict(width=2, color="#111111")),
            text=[f"{m}m" for m in medians],
            textposition="top center",
            name="Historical Median Lead Time",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[months_since_ocf50, months_since_fcf_neg],
            y=[categories[2], categories[3]],
            mode="markers+text",
            marker=dict(size=16, symbol="diamond", color="#EF553B"),
            text=[f"2026 AI: {months_since_ocf50}m", f"2026 AI: {months_since_fcf_neg}m"],
            textposition="bottom center",
            name="Current AI Cycle Elapsed Time",
        )
    )
    fig.update_layout(
        title="The 'Monopoly Stopwatch': Lead Time from Cash-Burn Crossover to Crash Start (Months)",
        xaxis_title="Months from Crossover to Equity Crash",
        height=360,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# 7. MAIN TAB ENTRYPOINT (DROP-IN READY)
# ---------------------------------------------------------------------------

def render_capex_cycle_tab() -> None:
    """Drop-in renderer for the Global Capex Bust Cycle Framework tab."""
    st.title("Global Capex Bust Cycle Framework (v4.1 / v3.3)")
    st.caption(
        "Audited 17-Cluster Historical Dataset (41+ Cases, 1825–2023) • "
        "Unified v4.1 Peak Model • Phase 2 VIX Climax • Hardened v3.3 Bottom Model"
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 1.5, 1])
    with ctrl_col1:
        view = st.radio(
            "Section",
            [
                "Live Signals (v4.1 / VIX / v3.3)",
                "Interactive Market & Global Canaries",
                "Historical Dataset & Stopwatch",
                "Methodology, 7 Overrides & Audit",
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="capex_subnav",
        )
    with ctrl_col2:
        lookback_label = st.selectbox(
            "Chart Lookback",
            ["6M (126d)", "1Y (252d)", "2Y (504d)", "3Y (756d)"],
            index=1,
            label_visibility="collapsed",
            key="capex_lookback",
        )
    with ctrl_col3:
        if st.button("Refresh Live Data", key="capex_refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    lookback_map = {"6M (126d)": 126, "1Y (252d)": 252, "2Y (504d)": 504, "3Y (756d)": 756}
    lookback_days = lookback_map[lookback_label]

    with st.spinner("Fetching live market, FRED, and Cboe volatility feeds..."):
        closes = fetch_yf_closes(period="3y")
        fred = fetch_all_fred()
        cboe = fetch_all_cboe()

    # Auto-derive live Cboe defaults for Pillar 5C & VIX Climax (with clean fallbacks)
    cor1m_s = cboe.get("COR1M", pd.Series(dtype=float))
    dspx_s = cboe.get("DSPX", pd.Series(dtype=float))
    skew_s = cboe.get("SKEW", pd.Series(dtype=float))

    cboe_loaded = not cor1m_s.empty
    default_cor1m = float(np.clip(round(float(cor1m_s.iloc[-1]), 1), 5.0, 95.0)) if not cor1m_s.empty else 22.0
    default_dspx_peaking = bool(
        (not dspx_s.empty and len(dspx_s) >= 10 and dspx_s.iloc[-1] < dspx_s.iloc[-10:].max() * 0.97)
        or (not cor1m_s.empty and len(cor1m_s) >= 6 and (cor1m_s.iloc[-1] - cor1m_s.iloc[-6]) > 3.0)
    )
    if not skew_s.empty and len(skew_s) >= 60:
        default_skew_pctile = int(round(float(skew_s.iloc[-252:].rank(pct=True).iloc[-1] * 100)))
    else:
        default_skew_pctile = 82

    with st.expander(
        f"Off-API / Fundamental Calibration Inputs (Cboe Auto-Feed: {'LIVE' if cboe_loaded else 'Fallback'})",
        expanded=False,
    ):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.markdown("**v4.1 Structural & Plumbing**")
            top_decile_val = st.checkbox("Top-Decile CAPE / Normalized EBIT (10 pts)", value=True, key="capex_m_val")
            capex_fcf_or_scissor = st.checkbox("Hyperscaler FCF < 0 / Scissor Gap >=25% (15 pts)", value=True, key="capex_m_capex")
            force_breadth_div = st.checkbox("Confirm 60d+ RSP/SPY Structural Divergence (8 pts)", value=True, key="capex_m_bdiv")
            circular_financing = st.checkbox("Circular Vendor Financing >=1.5x Rev (5 pts)", value=True, key="capex_m_circ")
            off_bs_spvs = st.checkbox("Off-Balance-Sheet SPVs / Leases Active (5 pts)", value=True, key="capex_m_spv")
            customer_conc_ipo = st.checkbox("Top-5 Customer Conc >50% / Mega-IPO Drain (5 pts)", value=True, key="capex_m_conc")
            priv_credit_gates_par = st.checkbox("Private Credit 5% Gates / >7% Bonds <80c (4 pts)", value=True, key="capex_m_gates")
        with mc2:
            st.markdown("**Pillar 5 Correlation & VIX Climax (Auto-Seeded from Cboe)**")
            failed_right_shoulder = st.checkbox("Failed Right-Shoulder Bounce on Weak Vol", value=True, key="capex_m_rs")
            cor1m = st.slider("Cboe 1M Implied Correlation (COR1M)", 5.0, 95.0, default_cor1m, 0.5, key="capex_m_cor1m")
            dspx_peaking = st.checkbox("Dispersion (DSPX) Peaking / Rolling Over", value=default_dspx_peaking, key="capex_m_dspx")
            skew_pctile = st.slider("SPX 1M Skew 1Y Percentile", 0, 100, default_skew_pctile, 1, key="capex_m_skew")
            vix_intraday_drop_12 = st.checkbox("Intraday VIX Dropped >=12% Off Morning High", value=False, key="capex_m_vix12")
            fed_verbal_intervention = st.checkbox("Fed / Treasury Emergency Liquidity Talk", value=False, key="capex_m_fedverb")
            st.markdown("**v4.1 Falsification / Reset Tripwires**")
            preemptive_bazooka = st.checkbox("Pre-Emptive SLR / QE Bazooka (<15% off highs)", value=False, key="capex_m_bazooka")
            organic_ai_rev_catchup = st.checkbox("Organic Non-Circular AI Rev > +35% YoY + Rising ROIC", value=False, key="capex_m_airev")
        with mc3:
            st.markdown("**v3.3 Bottom-Timing Fundamentals**")
            silicon_btb_le_080 = st.checkbox("Pillar 1: CoWoS / GPU Server Book-to-Bill <= 0.80", value=False, key="capex_m_btb")
            path_a_capex_cut_30 = st.checkbox("Pillar 2 (Path A): Hyperscaler Capex Cut >=30% / <=D&A", value=False, key="capex_m_patha")
            path_b_gpu_resale_50 = st.checkbox("Pillar 2 (Path B): Spot GPU -50% & Tier-2 Lab/Neocloud Default", value=False, key="capex_m_pathb")
            path_c_accord_20 = st.checkbox("Pillar 2 (Path C): Accord 2.0 (>=5% GDP + r<g + QE/SLR)", value=False, key="capex_m_pathc")
            sector_wt_drop_35 = st.checkbox("Pillar 3: Dominant Sector Weight Down >=35%", value=False, key="capex_m_secwt")
            breadth_20d_thrust = st.checkbox("Pillar 3: 20d RSP/SPY High + 90% Upside Vol + >=60% >50DMA", value=False, key="capex_m_thrust")
            val_or_eps_reset = st.checkbox("Pillar 3: Valuation/EPS Floor (P/E<=17x or EPS -15%)", value=False, key="capex_m_valreset")

    manual_inputs = {
        "top_decile_val": top_decile_val,
        "capex_fcf_or_scissor": capex_fcf_or_scissor,
        "force_breadth_div": force_breadth_div,
        "circular_financing": circular_financing,
        "off_bs_spvs": off_bs_spvs,
        "customer_conc_ipo": customer_conc_ipo,
        "priv_credit_gates_par": priv_credit_gates_par,
        "failed_right_shoulder": failed_right_shoulder,
        "cor1m": cor1m,
        "dspx_peaking": dspx_peaking,
        "skew_pctile": skew_pctile,
        "vix_intraday_drop_12": vix_intraday_drop_12,
        "fed_verbal_intervention": fed_verbal_intervention,
        "preemptive_bazooka": preemptive_bazooka,
        "organic_ai_rev_catchup": organic_ai_rev_catchup,
        "silicon_btb_le_080": silicon_btb_le_080,
        "path_a_capex_cut_30": path_a_capex_cut_30,
        "path_b_gpu_resale_50": path_b_gpu_resale_50,
        "path_c_accord_20": path_c_accord_20,
        "sector_wt_drop_35": sector_wt_drop_35,
        "breadth_20d_thrust": breadth_20d_thrust,
        "val_or_eps_reset": val_or_eps_reset,
    }

    res = evaluate_models(closes, fred, manual_inputs)
    live = res["live"]
    v41 = res["v41"]
    vc = res["vix_climax"]
    bot = res["v33_bottom"]

    # =======================================================================
    # VIEW 1: LIVE SIGNAL COMMAND CENTER + SIGNAL STRENGTH HISTORY
    # =======================================================================
    if view == "Live Signals (v4.1 / VIX / v3.3)":
        if bot["count"] == 4:
            branch = "PATH C (Accord 2.0 Reflation)" if bot["p2_c"] else "PATH A/B (Deflationary Cleanse)"
            st.success(f"**ACTIVE REGIME: ACT III BOTTOM TRIGGERED (4/4) — {branch}.** Deploy Act III allocation playbook.")
        elif vc["count"] >= 3:
            st.warning("**ACTIVE REGIME: ACT II VOLATILITY CLIMAX.** Monetize long puts, initiate Gold/GDX, begin 3-tranche deep OTM short-vol deployment.")
        elif v41["reset_triggered"]:
            st.info("**v4.1 RESET / INVALIDATION GATE ACTIVE.** Cut tactical short exposure 50%–75% until a fresh breakdown occurs.")
        elif v41["triggered"]:
            st.error("**ACTIVE REGIME: v4.1 PEAK TRIGGERED (ACT I -> ACT II).** Structural Fragility Armed + Execution & Correlation Gate Cleared.")
        elif v41["armed"]:
            st.warning(
                f"**ACTIVE REGIME: TERMINAL FRAGILITY ARMED ({v41['structural']}/80 Structural) — "
                f"Awaiting Full Execution/Correlation Gate ({v41['execution']}/20; Threshold >=14/20).**"
            )
        else:
            st.info("**ACTIVE REGIME: PRE-PEAK / MONITOR.** Structural fragility below Terminal Zone (<65/80).")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("v4.1 Composite", f"{v41['total']} / 100", f"Struct {v41['structural']}/80 | Exec {v41['execution']}/20")
        k2.metric("Phase 2 VIX Climax", f"{vc['count']} / 4 Pillars", f"VIX: {fmt_val(live['vix'])}")
        k3.metric("v3.3 Bottom Model", f"{bot['count']} / 4 Pillars", "0/4 = Do Not Catch Knife")
        k4.metric("SPX vs. 200-DMA", fmt_val(live["spx"], "{:,.1f}"), f"1Y DD: {fmt_val(live['spx_dd'], '{:+.1f}', '%')}")
        k5.metric("BB / HY OAS (FRED)", f"{fmt_val(live['bb_bps'], '{:.0f}')} / {fmt_val(live['hy_bps'], '{:.0f}')} bps", "BB Trigger >= 200 bps")

        g_col, iv_col = st.columns([1.45, 1])
        with g_col:
            st.plotly_chart(plot_v41_gauges(v41), use_container_width=True)
        with iv_col:
            st.subheader("Live Options IV Execution Matrix")
            vix_now = live["vix"]
            if vix_now is None:
                st.info("Live VIX unavailable.")
            elif vix_now >= 45:
                st.error(f"**VIX {vix_now:.2f} (>=45): Climax Zone.** Close 50% long puts; trail rest. Stage 3-tranche 30–60 DTE 15–25Δ CSPs / SPX spreads / Jade Lizards + buy GDX.")
            elif vix_now > 30:
                st.warning(f"**VIX {vix_now:.2f} (>30): Elevated Vol.** NEVER buy outright puts here. Wait for vol compression toward 20–24 or harvest short-dated vega.")
            elif vix_now >= 20:
                st.info(f"**VIX {vix_now:.2f} (20–30): Spread / Diagonal Zone.** Use vertical put debit spreads or put calendars (long May/Jun '27 financed by front-month OPEX puts) on low-IV 2nd-derivative hardware (`ETN`, cooling).")
            else:
                st.success(f"**VIX {vix_now:.2f} (<20): Cheap Vega Zone.** Optimal window for 150–180 DTE outright puts or wide debit spreads on failed Right-Shoulder resistance.")

            if v41["anti_blowoff_active"]:
                st.error(f"**Anti-Blow-Off Stand-Down Active:** 10d Spot-Vol Correlation = {live['spot_vol_corr']:+.2f} with VIX >= 18. Do not short into squeeze.")
            st.caption(
                f"**Reset Gate Status:** SPX 5d > 50-DMA: `{'YES' if live['spx_5d_above_50'] else 'NO'}` • "
                f"BIZD > 50-DMA: `{'YES' if live['bizd_above_50'] else 'NO'}` • "
                f"Act I Cash Rule: `SGOV/BIL` while hikes priced -> `SHY/VGSH` on pause (Zero unhedged `TLT`/`ZROZ`)."
            )

        # --- NEW: SIGNAL STRENGTH HISTORY OVER TIME ---
        st.divider()
        h_col1, h_col2, h_col3 = st.columns([2.4, 1.3, 0.9])
        with h_col1:
            st.subheader("Signal Strength History Over Time")
        with h_col2:
            use_sched = st.toggle(
                "Apply Point-in-Time Fundamental Schedule",
                value=True,
                key="capex_hist_sched",
            )
        hist_df = compute_signal_history(closes, fred, cboe, use_fundamental_schedule=use_sched)
        with h_col3:
            if not hist_df.empty:
                st.download_button(
                    "Export History CSV",
                    data=hist_df.to_csv().encode("utf-8"),
                    file_name="capex_v41_signal_history.csv",
                    mime="text/csv",
                    key="capex_hist_csv",
                    use_container_width=True,
                )

        if not hist_df.empty:
            st.caption(
                "Compares **v4.1 Composite (0–100)** (date-stamped fundamental activations + daily market feeds) against "
                "**Pure Market-Only Score (0–100%)** (100% automated daily breadth, global canaries, FRED credit/rates, BIZD, BTC, Cboe COR1M/DSPX/SKEW). "
                "Red shaded bands mark active full-trigger regimes (Structural >= 65 AND Execution >= 14)."
            )
            st.plotly_chart(plot_signal_history(hist_df, lookback_days), use_container_width=True)
        else:
            st.info("Insufficient price history to plot signal timeline.")

        # --- BREAKDOWN TABLES ---
        st.divider()
        sc1, sc2 = st.columns(2)
        with sc1:
            st.subheader("v4.1 Peak Timing Breakdown")
            v41_df = pd.DataFrame(
                [
                    {"Pillar": "1. Valuation & Capex-to-FCF Distortion", "Score": f"{v41['p1']} / 25", "Live Reading / Input": f"Top-Decile: {manual_inputs['top_decile_val']} | FCF<0/Scissor: {manual_inputs['capex_fcf_or_scissor']}"},
                    {"Pillar": "2. Upstream Canaries & Margin Breadth", "Score": f"{v41['p2']} / 20", "Live Reading / Input": f"{live['canaries_broken']}/4 Asian/EU Canaries broken | RSP/SPY Div: {live['rsp_spy_div_60d'] or manual_inputs['force_breadth_div']}"},
                    {"Pillar": "3. Shadow Financing, SPVs & Conc.", "Score": f"{v41['p3']} / 15", "Live Reading / Input": "Circular Fin / SPVs / Top-5 Customer & Mega-IPO Drain"},
                    {"Pillar": "4. Credit & Cost-of-Capital Plumbing", "Score": f"{v41['p4']} / 20", "Live Reading / Input": f"10Y Real: {fmt_val(live['tips10'], '{:.2f}', '%')} | BB: {fmt_val(live['bb_bps'], '{:.0f}')}bps | BIZD<50DMA: {not live['bizd_above_50']} | BTC: {fmt_val(live['btc'], '${:,.0f}')}"},
                    {"Pillar": "5A. Execution: Primary Trend Break", "Score": f"{v41['p5_trend']} / 8", "Live Reading / Input": f"SPX: {fmt_val(live['spx'], '{:,.0f}')} (50d: {fmt_val(live['spx_50'], '{:,.0f}')}, 200d: {fmt_val(live['spx_200'], '{:,.0f}')}) | QQQ<200d: {bool(live['qqq'] and live['qqq_200'] and live['qqq'] < live['qqq_200'])}"},
                    {"Pillar": "5B. Execution: Failed Right Shoulder", "Score": f"{v41['p5_right_shoulder']} / 6", "Live Reading / Input": f"SPX < 20-DMA ({fmt_val(live['spx_20'], '{:,.0f}')}) & Weak Bounce Confirmed: {manual_inputs['failed_right_shoulder']}"},
                    {"Pillar": "5C. Execution: Correlation Confirm", "Score": f"{v41['p5_corr']} / 6", "Live Reading / Input": f"COR1M: {cor1m:.1f} (>=25) | DSPX Peaking: {dspx_peaking} | 1M Skew: {skew_pctile}th %ile"},
                ]
            )
            st.dataframe(v41_df, use_container_width=True, hide_index=True)

        with sc2:
            st.subheader("Phase 2 VIX Climax & v3.3 Bottom Breakdown")
            vix_bot_df = pd.DataFrame(
                [
                    {"Model": "VIX Climax P1", "Criterion": "VIX >= 45 & VIX9D/VIX or VIX/VIX3M > 1.15", "Status": "PASS" if vc["p1"] else "WAIT", "Live": f"VIX {fmt_val(live['vix'])} | 9D/30D {fmt_val(live['vix9d_ratio'])} | 30D/3M {fmt_val(live['vix_term_ratio'])}"},
                    {"Model": "VIX Climax P2", "Criterion": "VVIX Lower High or VIX -12% Off Intraday High", "Status": "PASS" if vc["p2"] else "WAIT", "Live": f"VVIX: {fmt_val(live['vvix'])}"},
                    {"Model": "VIX Climax P3", "Criterion": "Dispersion Unwind Climax (COR1M >= 70)", "Status": "PASS" if vc["p3"] else "WAIT", "Live": f"COR1M: {cor1m:.1f}"},
                    {"Model": "VIX Climax P4", "Criterion": "SOFR-IORB >= 25 bps or Fed Liquidity Talk", "Status": "PASS" if vc["p4"] else "WAIT", "Live": f"SOFR-IORB: {fmt_val(live['repo_spread_bps'], '{:+.1f}', ' bps')}"},
                    {"Model": "v3.3 Bottom P1", "Criterion": "Silicon / CoWoS Book-to-Bill <= 0.80", "Status": "PASS" if bot["p1"] else "WAIT", "Live": "Manual supply-chain check"},
                    {"Model": "v3.3 Bottom P2", "Criterion": "Path A (Capex -30%) OR Path B (GPU -50%) OR Path C (Accord 2.0)", "Status": "PASS" if bot["p2"] else "WAIT", "Live": f"Path A/B: {bot['p2_ab']} | Path C: {bot['p2_c']}"},
                    {"Model": "v3.3 Bottom P3", "Criterion": "Sector Wt -35% + RSP/SPY 63d High + Val/EPS Floor", "Status": "PASS" if bot["p3"] else "WAIT", "Live": f"RSP/SPY 63d High: {live['rsp_spy_63d_high']}"},
                    {"Model": "v3.3 Bottom P4", "Criterion": "HY OAS -15% Off Peak + BIZD > 50DMA + 2s10s Bull Steep", "Status": "PASS" if bot["p4"] else "WAIT", "Live": f"BIZD>50d: {live['bizd_above_50']} | Bull Steep: {live['curve_bull_steepening']}"},
                ]
            )
            st.dataframe(vix_bot_df, use_container_width=True, hide_index=True)

    # =======================================================================
    # VIEW 2: INTERACTIVE MARKET & GLOBAL CANARY CHARTS
    # =======================================================================
    elif view == "Interactive Market & Global Canaries":
        st.subheader("1. Global AI & Capex Supply-Chain Cascade (Multi-Country)")
        gc1, gc2 = st.columns([2.2, 1])
        with gc1:
            selected_global = st.multiselect(
                "Select Markets / Proxies",
                options=list(GLOBAL_LABELS.keys()),
                default=["^N225", "^KS11", "^TWII", "^AEX", "^NSEI", "QQQ", "SPY", "ETN"],
                format_func=lambda x: GLOBAL_LABELS.get(x, x),
                key="capex_global_select",
            )
        with gc2:
            global_mode = st.selectbox(
                "Chart Normalization",
                ["Drawdown from Period High (%)", "% Distance from 200-DMA", "Indexed to 100"],
                key="capex_global_mode",
            )
        st.plotly_chart(plot_global_cascade(closes, selected_global, lookback_days, global_mode), use_container_width=True)

        if live["canary_details"]:
            cdf = pd.DataFrame(
                [
                    {
                        "Ticker": tk,
                        "Market": GLOBAL_LABELS.get(tk, tk),
                        "Last Price": f"{lv:,.1f}",
                        "vs. 200-DMA": f"{d200:+.1f}%",
                        "1Y Drawdown": f"{dd:+.1f}%",
                        "Pillar 2 Canary Status": "BROKEN (Armed)" if brk else "Intact",
                    }
                    for tk, lv, d200, dd, brk in live["canary_details"]
                ]
            )
            st.dataframe(cdf, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("2. US Technical Gates & Breadth (SPX, QQQ, RSP/SPY)")
        st.plotly_chart(plot_us_technical_gates(closes, lookback_days), use_container_width=True)

        st.divider()
        st.subheader("3. Credit, Shadow Plumbing (BIZD), Real Yields & Liquidity Barometers")
        st.caption("FRED ICE BofA OAS series reflect a 3-year rolling observation window.")
        st.plotly_chart(plot_credit_plumbing(closes, fred, lookback_days), use_container_width=True)

        st.divider()
        st.subheader("4. Volatility Complex, Term Structure & Cboe Dispersion / Correlation")
        st.plotly_chart(plot_vol_term_structure(closes, cboe, lookback_days), use_container_width=True)

    # =======================================================================
    # VIEW 3: HISTORICAL DATASET EXPLORER & MONOPOLY STOPWATCH
    # =======================================================================
    elif view == "Historical Dataset & Stopwatch":
        df_hist = pd.DataFrame(HISTORICAL_CLUSTERS)

        st.subheader("1. Interactive Audited Dataset (17 Independent Macro Clusters / 41+ Historical Cases)")
        st.caption(
            "Audited for pseudo-replication (grouping correlated global shocks into 17 independent clusters) "
            "and historical chronology errors (US 1837, France 1882, UK 1890, Weimar 1929, Asian Tigers 1994 vs 1997)."
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            era_f = st.multiselect("Era", df_hist["Era"].unique().tolist(), default=df_hist["Era"].unique().tolist(), key="capex_h_era")
        with f2:
            cohort_f = st.multiselect("Funding Cohort", df_hist["Cohort"].unique().tolist(), default=df_hist["Cohort"].unique().tolist(), key="capex_h_coh")
        with f3:
            cleanse_f = st.multiselect("Cleansing Type", df_hist["Cleansing"].unique().tolist(), default=df_hist["Cleansing"].unique().tolist(), key="capex_h_cln")

        filtered = df_hist[
            df_hist["Era"].isin(era_f)
            & df_hist["Cohort"].isin(cohort_f)
            & df_hist["Cleansing"].isin(cleanse_f)
        ]

        if not filtered.empty:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Clusters Shown", f"{len(filtered)} ({int(filtered['Cases'].sum())} Cases)")
            s2.metric("Median Duration", f"{filtered['Duration_Months'].median():.0f} Months")
            s3.metric("Median Drawdown", f"{filtered['Drawdown_Pct'].median():.0f}%")
            path_c_med = df_hist[df_hist["Cleansing"] == "Policy Bailout (Path C)"]["Duration_Months"].median()
            s4.metric("Path C Bailout Median", f"{path_c_med:.0f} Months")

            st.plotly_chart(plot_historical_clusters(filtered), use_container_width=True)
            st.dataframe(
                filtered[["Cluster", "Shock", "Countries", "Peak", "Trough", "Duration_Months", "Drawdown_Pct", "Cohort", "Cleansing", "Notes"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No historical clusters match your current filter selection.")

        st.divider()
        st.subheader("2. The 'Monopoly Stopwatch' (Why Cash-Rich Monopolies Crash Faster Post-FCF < 0)")
        sw1, sw2 = st.columns(2)
        with sw1:
            m_ocf = st.slider("Elapsed Months Since Hyperscaler Capex > 50% OCF (Q3 2025)", 1, 36, 15, key="capex_sw_ocf")
        with sw2:
            m_fcf = st.slider("Elapsed Months Since Outright FCF < 0 (Q2 2026)", 1, 30, 6, key="capex_sw_fcf")
        st.plotly_chart(plot_monopoly_stopwatch(m_ocf, m_fcf), use_container_width=True)

        st.divider()
        st.subheader("3. False-Positive Control Cohort ('Dogs That Didn't Bark')")
        st.dataframe(FALSE_POSITIVE_CONTROLS, use_container_width=True, hide_index=True)

    # =======================================================================
    # VIEW 4: METHODOLOGY, 7 MODERN OVERRIDES & AUDIT NOTES
    # =======================================================================
    else:
        st.subheader("Three-Act Cycle Architecture & Asset Allocation Playbook")
        playbook_df = pd.DataFrame(
            [
                {
                    "Phase": "Act I: Distribution -> Panic (Market Peak -> VIX Peak)",
                    "Active Trigger": "v4.1 Structural >= 65/80 AND Pillar 5 >= 14/20",
                    "Core Positioning": "3M T-Bills (SGOV/BIL) while hikes priced -> 2Y Notes (SHY/VGSH) on pause. Ban unhedged TLT/ZROZ. Buy 150–180 DTE 2nd-derivative put spreads (ETN, cooling, leveraged REITs) on low-IV bounces.",
                },
                {
                    "Phase": "Act II: Vol Crush & Final Grind (VIX Peak -> Equity Trough)",
                    "Active Trigger": "Phase 2 VIX Climax (VIX >= 45, VIX9D/VIX > 1.15, COR1M > 70, VVIX lower high)",
                    "Core Positioning": "Close 50% long puts at climax, trail rest. Buy Gold & Gold Miners (GDX). Stage 3-tranche 30–60 DTE 15–25Δ Cash-Secured Puts / SPX Put Spreads / Jade Lizards (100% T-Bill collateralized, close at 50–70% max profit).",
                },
                {
                    "Phase": "Act III-A: Deflationary Cleansing Bottom (Path A/B)",
                    "Active Trigger": "v3.3 All 4 Pillars via >=30% Capex Cut or >=50% GPU Resale Drop",
                    "Core Positioning": "Fallen-Angel Senior Debt, Downstream Cheap Adopters (90% cheaper AI tokens), Permitted Power/Data-Center Shells (never old GPUs), Profitable Small-Cap Value (IJS/VIOV — never IWM), RSP & VYMI.",
                },
                {
                    "Phase": "Act III-B: Sovereign Bailout Bottom (Path C / Accord 2.0)",
                    "Active Trigger": "v3.3 All 4 Pillars via >=5% GDP Bailout + r < g + Fed QE / SLR Relief",
                    "Core Positioning": "Bifurcated Bottom (nominal SPX bottoms in 6–11m; AI silicon lags 18–24m; SPX/Gold falls in real terms). Overweight Gold/GDX, Bitcoin, Starved Commodities (CF, energy, copper), VYMI, RSP. Underweight QQQ/TLT.",
                },
            ]
        )
        st.dataframe(playbook_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("The 7 Structural Differences of 2026–2027 & Navigation Overrides")
        st.dataframe(MODERN_OVERRIDES, use_container_width=True, hide_index=True)

        st.divider()
        with st.expander("Forensic Audit Summary & Methodological Guardrails", expanded=True):
            st.markdown(
                """
                * **Pseudo-Replication Control:** 22 of the original 41 cases (54%) stem from 3 synchronized global shocks (1997 Asia, 2000 Dot-Com, 2008 GFC). Always evaluate statistical confidence across **17 independent macro clusters**, not 41 independent trials.
                * **Historical Chronology Fixes:** Corrected US 1837 true trough to 1842–43 (1838 was a relief bounce); France 1882 Banque de France rescue to Jan/Feb 1882 (not 1885); UK 1890 Baring Crisis downgraded to contained EM credit rescue; Weimar 1929 Berlin Exchange closure (Jul '31–Apr '32) & Papen stimulus (Sep '32); Asian Tigers (TH/KR/MY) primary equity peaks corrected to 1994 (1997 was the FX-peg snap).
                * **No Unadjusted In-Sample Claims:** High-frequency derivatives (`VIX9D`, `VVIX`, `COR1M`, `DSPX`, `BIZD`, `SOFR-IORB`) did not exist pre-1990–2006. Treat pre-1990 events as structural case studies rather than mechanical backtests.
                * **Dispersion vs. Correlation Verification:** Never assume an index drop + VIX spike is a correlation-1 cascade without verifying `COR1M` rising cleanly above 25–30 alongside peaking `DSPX` (preventing false triggers on idiosyncratic single-stock governance shocks like Nov 20, 2026).
                * **Nominal vs. Real Returns:** Under >120% sovereign Debt/GDP, Path C bailouts arrest the *nominal* SPX trough rapidly while shifting the multi-year bear market into *real* (`SPX / Gold`) terms and commercial hardware margins.
                """
            )


# ---------------------------------------------------------------------------
# 8. STANDALONE EXECUTION ENTRYPOINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    st.set_page_config(
        page_title="Global Capex Bust Cycle Framework (v4.1 / v3.3)",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render_capex_cycle_tab()
