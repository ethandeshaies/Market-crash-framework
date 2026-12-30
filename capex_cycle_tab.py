"""
Global Capex Bust Cycle Framework — Standalone Dashboard & Drop-In Streamlit Tab
Models: v4.2 Peak (51pt Quant Structural + 20pt Execution + 29pt Qualitative Overlay) | Phase 2 VIX Climax | v3.3 Bottom
Includes:
- Automated Pillar 1 Quarterly Hyperscaler Cash-Flow Tracker (MSFT, GOOGL, AMZN, META, ORCL)
- Live yfinance + FRED + Cboe (COR1M/DSPX/SKEW) feeds
- Epicenter-Must-Break AND Invariant + Scale-Invariant Credit Stress + Deactivation State Machine
- Trigger Watch List (Pending vs. Flipped) + Vectorized Signal Strength History Over Time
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

HYPERSCALER_TICKERS = ["MSFT", "GOOGL", "AMZN", "META", "ORCL"]

HISTORICAL_CLUSTERS = [
    {
        "Cluster": 1, "Shock": "UK Latin American Mining & Canals", "Era": "1825–1914",
        "Countries": "UK (#1)", "Cases": 1, "Peak": "Apr 1825", "Trough": "Oct 1826",
        "Duration_Months": 18, "Drawdown_Pct": -52, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Secondary mining claims cleared <30c on the pound.",
    },
    {
        "Cluster": 2, "Shock": "US Canal, Land & State Debt Boom", "Era": "1825–1914",
        "Countries": "US (#2)", "Cases": 1, "Peak": "Mid-1836", "Trough": "1842–1843",
        "Duration_Months": 72, "Drawdown_Pct": -46, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: 1838 was a false relief bounce; 7 states defaulted by 1842; ~25% of banks failed.",
    },
    {
        "Cluster": 3, "Shock": "British Railway Mania", "Era": "1825–1914",
        "Countries": "UK (#3)", "Cases": 1, "Peak": "Jul/Oct 1845", "Trough": "Oct 1848",
        "Duration_Months": 36, "Drawdown_Pct": -58, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Pure capex freeze; parliamentary rail capital calls fell -65%.",
    },
    {
        "Cluster": 4, "Shock": "US Western Railroads & Telegraph", "Era": "1825–1914",
        "Countries": "US (#4)", "Cases": 1, "Peak": "Aug 1857", "Trough": "Oct 1857 / 1858",
        "Duration_Months": 16, "Drawdown_Pct": -54, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Ohio Life shadow-bank snap triggered rapid rolling-stock liquidation.",
    },
    {
        "Cluster": 5, "Shock": "Transatlantic Rail & Gründerkrach", "Era": "1825–1914",
        "Countries": "US (#5), Germany (#6)", "Cases": 2, "Peak": "Nov 1872 / Sep 1873", "Trough": "Jun–Jul 1877",
        "Duration_Months": 50, "Drawdown_Pct": -58, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Gold standard + ~18% US Debt/GDP enabled a prolonged 4+ year deflationary cleanse.",
    },
    {
        "Cluster": 6, "Shock": "French Union Générale & Bourse Crash", "Era": "1825–1914",
        "Countries": "France (#7)", "Cases": 1, "Peak": "Jan 1882", "Trough": "Jan 1885",
        "Duration_Months": 36, "Drawdown_Pct": -44, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: Banque de France rescue occurred Jan/Feb 1882 to clear forward settlements; GDP lagged until 1888.",
    },
    {
        "Cluster": 7, "Shock": "1890s Global Rail, Land & Credit Bust", "Era": "1825–1914",
        "Countries": "Australia (#9), US (#10) [UK #8 EM rescue]", "Cases": 3,
        "Peak": "1888–89 (AU) / Jan 1893 (US)", "Trough": "1894–95 (AU) / Aug 1896 (US)",
        "Duration_Months": 56, "Drawdown_Pct": -52, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: UK 1890 Baring Crisis downgraded to contained EM credit rescue; US/AU suffered multi-year depressions.",
    },
    {
        "Cluster": 8, "Shock": "US Copper, Utilities & Trust Panic", "Era": "1825–1914",
        "Countries": "US (#11)", "Cases": 1, "Peak": "Jan 1907", "Trough": "Nov 1907",
        "Duration_Months": 10, "Drawdown_Pct": -49, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "J.P. Morgan + Treasury clearinghouse liquidity pool truncated broad crash to 10 months.",
    },
    {
        "Cluster": 9, "Shock": "1929 Interwar Crash & Great Depression", "Era": "1920–1998",
        "Countries": "US (#12), Weimar Germany (#13)", "Cases": 2, "Peak": "May '27 (DE) / Sep '29 (US)", "Trough": "Jul '32 / Mar '33",
        "Duration_Months": 38, "Drawdown_Pct": -80, "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Audited: Berlin Exchange closed Jul '31–Apr '32; US Path C gold devaluation hit Apr '33.",
    },
    {
        "Cluster": 10, "Shock": "1973–74 Nifty Fifty & Stagflation", "Era": "1920–1998",
        "Countries": "US (#14)", "Cases": 1, "Peak": "Jan 1973", "Trough": "Oct / Dec 1974",
        "Duration_Months": 22, "Drawdown_Pct": -48, "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Cash-rich growth monopolies de-rated under real-rate/inflation shock; double-bottom Dec '74.",
    },
    {
        "Cluster": 11, "Shock": "1980–82 Energy, Tankers & Rig Glut", "Era": "1920–1998",
        "Countries": "Global Energy/Shipping (#15)", "Cases": 1, "Peak": "Nov 1980", "Trough": "Aug 1982 (Oil patch '86)",
        "Duration_Months": 21, "Drawdown_Pct": -74, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Massive VLCC/rig orderbook wall; secondhand tanker scrap values fell -70%.",
    },
    {
        "Cluster": 12, "Shock": "Japan Zaitech, Land & Bank Bubble", "Era": "1920–1998",
        "Countries": "Japan (#16)", "Cases": 1, "Peak": "Dec 1989", "Trough": "Apr 2003 (GFC Mar '09)",
        "Duration_Months": 160, "Drawdown_Pct": -80, "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Zombie Forbearance",
        "Notes": "Multiple >5% GDP fiscal packages failed because banks evergreened bad loans until Resona nationalization (May '03) + BoJ QE.",
    },
    {
        "Cluster": 13, "Shock": "1997–98 Asian Financial Crisis", "Era": "1920–1998",
        "Countries": "TH (#17), ID (#18), KR (#19), MY (#20), TW (#21)", "Cases": 5,
        "Peak": "Jan/Nov '94 (Primary) / '97 (FX)", "Trough": "Jun–Sep '98 / Feb '99",
        "Duration_Months": 48, "Drawdown_Pct": -75, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "Audited: TH/KR/MY equities peaked in 1994; 1997 was the FX-peg snap. IMF + bad banks (Danaharta/IBRA) cleared debt.",
    },
    {
        "Cluster": 14, "Shock": "2000–03 Global Dot-Com & Telecom Bust", "Era": "2000–2003",
        "Countries": "US, UK, DE, FR, SE, FI, CA, JP, KR (#22–30)", "Cases": 9,
        "Peak": "Jan–Sep 2000", "Trough": "Oct 2002 / Mar 2003",
        "Duration_Months": 31, "Drawdown_Pct": -63, "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "SOX fell 40% before 1st downward EPS revision; RSP crushed SPY; 2001 Fed cuts triggered +42–45% bear traps.",
    },
    {
        "Cluster": 15, "Shock": "2007–09 GFC, Housing & Commodity Bust", "Era": "2007–2023",
        "Countries": "CN, AU, BR, RU, IN, NO, GCC, Dry Bulk + US Housing (#31–38, #42)", "Cases": 9,
        "Peak": "Oct '07–Jun '08", "Trough": "Oct '08–Mar '09",
        "Duration_Months": 11, "Drawdown_Pct": -68, "Cohort": "Cohort A (Debt-Led)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "China 4T RMB (12.5% GDP) + US TARP/QE floored indices rapidly. VIX peaked Nov 20, '08 (80.86), 109 days before SPX 666.",
    },
    {
        "Cluster": 16, "Shock": "2011–16 Global Mining & US Shale Bust", "Era": "2007–2023",
        "Countries": "Global Mining (#39), US Shale (#40)", "Cases": 2,
        "Peak": "Apr '11 (Mining) / Jun '14 (Shale)", "Trough": "Jan–Feb 2016",
        "Duration_Months": 38, "Drawdown_Pct": -69, "Cohort": "Mixed",
        "Cleansing": "Deflationary (Path A/B)",
        "Notes": "Classic Path A/B cleanse: US rig count -75%, E&P capex -55% (<D&A), Glencore debt cuts.",
    },
    {
        "Cluster": 17, "Shock": "2021–23 Cloud, Metaverse, EV & Crypto Bust", "Era": "2007–2023",
        "Countries": "US Cloud/ASICs (#41) + EV/Lithium (#44)", "Cases": 2,
        "Peak": "Nov 2021", "Trough": "Oct 2022 (EV '24)",
        "Duration_Months": 11, "Drawdown_Pct": -36, "Cohort": "Cohort B (Cash Monopoly)",
        "Cleansing": "Policy Bailout (Path C)",
        "Notes": "Zero 20% Big Tech GAAP write-downs; bottomed on Meta Oct '22 capex pivot + GPU resale -65% + RRP/BoE liquidity.",
    },
]

FALSE_POSITIVE_CONTROLS = pd.DataFrame(
    [
        {
            "Period": "US Tech 1996–1998 ('Irrational Exuberance')",
            "Type": "Peak False-Positive Control",
            "Why Model Stays Out": "Top-decile valuation & rising capex, but Big Tech stayed FCF-positive (Pillar 1 never maxed) and Epicenter trend stayed intact.",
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
            "Why Model Stays Out": "Hardened v3.3 requires relative credit narrowing AND BIZD > 50-DMA AND Valuation/EPS reset floor—blocking bear-market traps.",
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
            "Active Override": "Track Public BDCs (BIZD), CCC-vs-B dispersion, distressed par breadth (>7% <80c), ORCL/neocloud CDS, SOFR-IORB, and BTC ($70k liquidity test) alongside relative credit percentiles.",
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

FUNDAMENTAL_ACTIVATION_DATES = {
    "top_decile_val": "2024-11-01",        # 10 pts: CAPE >= 90th pctile
    "capex_gt_50_ocf": "2025-10-01",       # 7 pts: Hyperscaler CapEx > 50% OCF (Q3 '25)
    "fcf_negative": "2026-07-15",          # 8 pts: Outright Hyperscaler FCF < 0 (Q2 '26 filings)
    "circular_financing": "2025-10-01",    # 5 pts: Vendor financing / receivables bloat
    "off_bs_spvs": "2025-07-01",           # 5 pts: Off-balance-sheet data-center SPVs
    "customer_conc_ipo": "2026-06-01",     # 5 pts: Top-5 concentration & mega-IPO drain
    "priv_credit_gates_par": "2026-04-15", # 4 pts: Private credit 5% gates / par stress
}

# ---------------------------------------------------------------------------
# 2. LIVE DATA FETCHERS (YFINANCE + FRED + CBOE + HYPERSCALER CASH FLOWS)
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


def _extract_cf_row(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    """Case-insensitive row matcher for yfinance cash-flow / income statement tables."""
    if df is None or df.empty:
        return None
    norm_map = {str(idx).strip().lower(): idx for idx in df.index}
    for cand in candidates:
        key = cand.strip().lower()
        if key in norm_map:
            return pd.to_numeric(df.loc[norm_map[key]], errors="coerce")
    for cand in candidates:
        key = cand.strip().lower()
        for norm_idx, orig_idx in norm_map.items():
            if key in norm_idx:
                return pd.to_numeric(df.loc[orig_idx], errors="coerce")
    return None


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_hyperscaler_cashflows(tickers: tuple[str, ...] = tuple(HYPERSCALER_TICKERS)) -> dict:
    """
    Pull quarterly Operating Cash Flow, CapEx, and Free Cash Flow for top AI hyperscalers.
    Aligns offset fiscal calendars (e.g., ORCL) into calendar quarters (YYYYQ#) and guards
    against incomplete trailing quarters where <4 of 5 peers have reported.
    """
    records = []
    company_latest = []

    ocf_keys = [
        "Operating Cash Flow",
        "Cash Flow From Continuing Operating Activities",
        "Total Cash From Operating Activities",
    ]
    capex_keys = [
        "Capital Expenditure",
        "Capital Expenditures",
        "Capital Expenditure Reported",
        "Purchase Of PPE",
    ]
    fcf_keys = ["Free Cash Flow"]

    for tk in tickers:
        try:
            qcf = yf.Ticker(tk).quarterly_cashflow
            if qcf is None or qcf.empty:
                continue
            ocf_s = _extract_cf_row(qcf, ocf_keys)
            capex_s = _extract_cf_row(qcf, capex_keys)
            fcf_s = _extract_cf_row(qcf, fcf_keys)

            if ocf_s is None or capex_s is None:
                continue

            tk_rows = []
            for col in qcf.columns:
                dt = pd.to_datetime(col, errors="coerce")
                if pd.isna(dt):
                    continue
                ocf_v = ocf_s.get(col, np.nan)
                cap_raw = capex_s.get(col, np.nan)
                if pd.isna(ocf_v) or pd.isna(cap_raw):
                    continue
                cap_v = abs(float(cap_raw))
                ocf_f = float(ocf_v)
                fcf_f = float(fcf_s.get(col)) if (fcf_s is not None and pd.notna(fcf_s.get(col, np.nan))) else (ocf_f - cap_v)
                cal_q = str(pd.Period(dt, freq="Q"))
                row = {
                    "Ticker": tk,
                    "Period_End": dt.tz_localize(None) if dt.tzinfo else dt,
                    "Cal_Quarter": cal_q,
                    "OCF_B": ocf_f / 1e9,
                    "CapEx_B": cap_v / 1e9,
                    "FCF_B": fcf_f / 1e9,
                }
                records.append(row)
                tk_rows.append(row)

            if tk_rows:
                tk_df = pd.DataFrame(tk_rows).sort_values("Period_End")
                latest = tk_df.iloc[-1]
                ttm = tk_df.tail(4)
                ttm_capex = ttm["CapEx_B"].sum()
                ttm_fcf = ttm["FCF_B"].sum()
                company_latest.append(
                    {
                        "Ticker": tk,
                        "Latest Qtr End": latest["Period_End"].strftime("%Y-%m-%d"),
                        "Latest OCF ($B)": round(latest["OCF_B"], 2),
                        "Latest CapEx ($B)": round(latest["CapEx_B"], 2),
                        "Latest FCF ($B)": round(latest["FCF_B"], 2),
                        "Latest CapEx/OCF": f"{(latest['CapEx_B'] / latest['OCF_B'] * 100):.1f}%" if latest["OCF_B"] > 0 else "N/A",
                        "TTM CapEx ($B)": round(ttm_capex, 2),
                        "TTM FCF ($B)": round(ttm_fcf, 2),
                        "FCF Status": "NEGATIVE" if latest["FCF_B"] < 0 else "Positive",
                    }
                )
        except Exception:
            continue

    if not records:
        return {
            "loaded": False,
            "raw_df": pd.DataFrame(),
            "agg_df": pd.DataFrame(),
            "company_df": pd.DataFrame(),
            "latest_complete": None,
        }

    raw_df = pd.DataFrame(records).sort_values(["Cal_Quarter", "Ticker"])
    raw_df = raw_df.sort_values("Period_End").drop_duplicates(subset=["Ticker", "Cal_Quarter"], keep="last")

    agg = (
        raw_df.groupby("Cal_Quarter", as_index=False)
        .agg(
            Peers_Reported=("Ticker", "nunique"),
            Max_Period_End=("Period_End", "max"),
            OCF_B=("OCF_B", "sum"),
            CapEx_B=("CapEx_B", "sum"),
            FCF_B=("FCF_B", "sum"),
            Neg_FCF_Count=("FCF_B", lambda s: int((s < 0).sum())),
        )
        .sort_values("Cal_Quarter")
    )
    agg["CapEx_OCF_Pct"] = np.where(agg["OCF_B"] > 0, (agg["CapEx_B"] / agg["OCF_B"]) * 100.0, np.nan)
    min_peers = max(3, len(tickers) - 1)
    agg["Complete_Quarter"] = agg["Peers_Reported"] >= min_peers
    agg["Effective_Date"] = agg["Max_Period_End"] + pd.Timedelta(days=45)

    complete_qtrs = agg[agg["Complete_Quarter"]]
    latest_complete = complete_qtrs.iloc[-1].to_dict() if not complete_qtrs.empty else agg.iloc[-1].to_dict()

    return {
        "loaded": True,
        "raw_df": raw_df,
        "agg_df": agg,
        "company_df": pd.DataFrame(company_latest),
        "latest_complete": latest_complete,
    }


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
# 4. LIVE SCORING ENGINE — v4.2 (AUTOMATED QUANT + QUALITATIVE OVERLAY + DIAL)
# ---------------------------------------------------------------------------

def _rolling_pctile_last(s: pd.Series, window: int = 756) -> float | None:
    s_clean = s.dropna()
    if len(s_clean) < 60:
        return None
    w = s_clean.iloc[-window:] if len(s_clean) > window else s_clean
    return float(w.rank(pct=True).iloc[-1] * 100.0)


def evaluate_models(
    closes: pd.DataFrame,
    fred: dict[str, pd.Series],
    hyperscalers: dict,
    manual: dict,
) -> dict:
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
    qqq_50 = sma_last(closes, "QQQ", 50)
    qqq_200 = sma_last(closes, "QQQ", 200)
    qqq_dd = drawdown_from_high(qqq_s, 252)

    bizd_last = float(bizd_s.iloc[-1]) if not bizd_s.empty else None
    bizd_50 = sma_last(closes, "BIZD", 50)
    btc_last = float(btc_s.iloc[-1]) if not btc_s.empty else None
    btc_200 = sma_last(closes, "BTC-USD", 200)
    btc_dd = drawdown_from_high(btc_s, 252)

    vix_last = float(vix_s.iloc[-1]) if not vix_s.empty else None
    vix9d_last = float(vix9d_s.iloc[-1]) if not vix9d_s.empty else None
    vix3m_last = float(vix3m_s.iloc[-1]) if not vix3m_s.empty else None
    vvix_last = float(vvix_s.iloc[-1]) if not vvix_s.empty else None
    vix9d_ratio = (vix9d_last / vix_last) if (vix9d_last and vix_last) else None
    vix_term_ratio = (vix_last / vix3m_last) if (vix_last and vix3m_last) else None
    spot_vol_corr = compute_spot_vol_corr(spx_s, vix_s, 10)

    # Tighter RSP/SPY Breadth Divergence: <= -3% off 63d high AND < 50-DMA, OR < 200-DMA
    rsp_spy = (rsp_s / spy_s).dropna()
    rsp_spy_div_60d = False
    rsp_spy_63d_high = False
    if len(rsp_spy) >= 65 and len(spy_s) >= 65:
        rsp_50 = float(rsp_spy.rolling(50).mean().iloc[-1])
        rsp_200 = float(rsp_spy.rolling(200).mean().iloc[-1]) if len(rsp_spy) >= 200 else np.nan
        rsp_last = float(rsp_spy.iloc[-1])
        rsp_63_hi = float(rsp_spy.iloc[-63:].max())
        rsp_spy_div_60d = bool(
            ((rsp_last <= rsp_63_hi * 0.97) and (rsp_last < rsp_50))
            or (pd.notna(rsp_200) and rsp_last < rsp_200)
        )
        rsp_spy_63d_high = bool(rsp_last >= rsp_63_hi * 0.998)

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

    # Standardized 3-Year (756d) FRED Percentiles
    hy_s = fred.get("BAMLH0A0HYM2", pd.Series(dtype=float)).dropna()
    bb_s = fred.get("BAMLH0A1HYBB", pd.Series(dtype=float)).dropna()
    ccc_s = fred.get("BAMLH0A3HYC", pd.Series(dtype=float)).dropna()
    tips10_s = fred.get("DFII10", pd.Series(dtype=float)).dropna()
    t10y2y_s = fred.get("T10Y2Y", pd.Series(dtype=float)).dropna()
    dgs2_s = fred.get("DGS2", pd.Series(dtype=float)).dropna()
    sofr_s = fred.get("SOFR", pd.Series(dtype=float)).dropna()
    iorb_s = fred.get("IORB", pd.Series(dtype=float)).dropna()

    hy_bps = float(hy_s.iloc[-1] * 100) if not hy_s.empty else None
    hy_pctile = _rolling_pctile_last(hy_s, 756)
    hy_roll_pct = hy_s.rolling(756, min_periods=60).rank(pct=True) * 100.0
    hy_1y_peak_bps = float(hy_s.iloc[-252:].max() * 100) if len(hy_s) >= 20 else None
    hy_1y_peak_pctile = float(hy_roll_pct.iloc[-252:].max()) if len(hy_roll_pct.dropna()) >= 20 else None

    bb_bps = float(bb_s.iloc[-1] * 100) if not bb_s.empty else None
    bb_pctile = _rolling_pctile_last(bb_s, 756)
    ccc_bps = float(ccc_s.iloc[-1] * 100) if not ccc_s.empty else None
    tips10 = float(tips10_s.iloc[-1]) if not tips10_s.empty else None
    tips10_2y_low = float(tips10_s.iloc[-504:].min()) if len(tips10_s) >= 60 else None
    t10y2y = float(t10y2y_s.iloc[-1]) if not t10y2y_s.empty else None
    dgs2 = float(dgs2_s.iloc[-1]) if not dgs2_s.empty else None

    repo_df = pd.concat([sofr_s, iorb_s], axis=1).dropna()
    repo_spread_bps = float((repo_df.iloc[-1, 0] - repo_df.iloc[-1, 1]) * 100) if not repo_df.empty else None

    # --- AUTOMATED QUANTITATIVE STRUCTURAL SCORE (0–51 pts | Armed >= 38) ---
    lc = hyperscalers.get("latest_complete") if hyperscalers.get("loaded") else None
    if manual["auto_pillar1"] and lc is not None:
        capex_ocf_pct = lc.get("CapEx_OCF_Pct", np.nan)
        agg_fcf_b = lc.get("FCF_B", np.nan)
        neg_cnt = lc.get("Neg_FCF_Count", 0)
        p1_ocf_flag = bool(pd.notna(capex_ocf_pct) and capex_ocf_pct >= 50.0)
        p1_fcf_flag = bool(
            (pd.notna(agg_fcf_b) and agg_fcf_b < 0.0)
            or (neg_cnt >= 3)
            or (pd.notna(capex_ocf_pct) and capex_ocf_pct >= 90.0)
        )
        p1_source = f"AUTO SEC/YF ({lc['Cal_Quarter']}: CapEx/OCF {capex_ocf_pct:.0f}%, Agg FCF ${agg_fcf_b:+.1f}B, {neg_cnt}/5 Neg)"
    else:
        p1_ocf_flag = bool(manual["capex_gt_50_ocf_manual"])
        p1_fcf_flag = bool(manual["fcf_neg_manual"])
        p1_source = "MANUAL OVERRIDE"

    p1_quant = (7 if p1_ocf_flag else 0) + (8 if p1_fcf_flag else 0)  # 0–15 pts
    p2_score = (8 if (rsp_spy_div_60d or manual["force_breadth_div"]) else 0) + min(12, canaries_broken * 3)  # 0–20 pts

    real_rate_tight = bool(
        tips10 is not None and (tips10 >= 2.0 or (tips10_2y_low is not None and (tips10 - tips10_2y_low) >= 1.25))
    )
    p4_real_rate = 6 if real_rate_tight else 0
    p4_bizd = 4 if (bizd_last is not None and bizd_50 is not None and bizd_last < bizd_50) else 0
    p4_bb = 3 if ((bb_pctile is not None and bb_pctile >= 75.0) or (bb_bps is not None and bb_bps >= 200.0)) else 0
    repo_stressed = (repo_spread_bps is not None and repo_spread_bps >= 25.0)
    btc_broken = bool(
        btc_last is not None and btc_200 is not None and btc_dd is not None
        and (btc_last < btc_200) and (btc_dd <= -20.0)
    )
    hy_rel_stressed = (hy_pctile is not None and hy_pctile >= 75.0)
    p4_pub_liq = 3 if (hy_rel_stressed or repo_stressed or btc_broken) else 0
    p4_quant = p4_real_rate + p4_bizd + p4_bb + p4_pub_liq  # 0–16 pts

    quant_structural = p1_quant + p2_score + p4_quant  # 0–51 pts (Armed >= 38)

    # --- QUALITATIVE CONVICTION OVERLAY (0–29 pts, decoupled from base trigger) ---
    qual_val = 10 if manual["top_decile_val"] else 0
    qual_p3 = (
        (5 if manual["circular_financing"] else 0)
        + (5 if manual["off_bs_spvs"] else 0)
        + (5 if manual["customer_conc_ipo"] else 0)
    )
    qual_priv = 4 if manual["priv_credit_gates_par"] else 0
    qual_overlay = qual_val + qual_p3 + qual_priv  # 0–29 pts

    # --- 2_DIAL_75PCTILE ABOVE-200D SIZING MULTIPLIER ---
    mkt_struct_pct = ((p2_score + p4_quant) / 36.0) * 100.0
    qqq_above_200 = bool(qqq_last is not None and qqq_200 is not None and qqq_last > qqq_200)
    raw_dial = float(np.clip(1.0 - 0.75 * max(0.0, mkt_struct_pct - 50.0) / 50.0, 0.25, 1.0))
    dial_mult_pct = round((raw_dial if qqq_above_200 else 1.0) * 100.0, 1)

    # --- PILLAR 5: AUTOMATED EXECUTION & CORRELATION (0–20 pts | Spark >= 14) ---
    anti_blowoff_active = bool(
        spot_vol_corr is not None and spot_vol_corr > 0.25 and vix_last is not None and vix_last >= 18.0
    )
    epi_below_50 = bool(qqq_last is not None and qqq_50 is not None and qqq_last < qqq_50)
    epi_below_200 = bool(qqq_last is not None and qqq_200 is not None and qqq_last < qqq_200)
    spx_below_50 = bool(spx_last is not None and spx_50 is not None and spx_last < spx_50)
    spx_below_200 = bool(spx_last is not None and spx_200 is not None and spx_last < spx_200)
    spx_below_20 = bool(spx_last is not None and spx_20 is not None and spx_last < spx_20)

    p5_trend = (
        (4 if (spx_below_50 and epi_below_50) else (2 if epi_below_50 else 0))
        + (4 if (epi_below_200 and (spx_below_200 or spx_below_50)) else (2 if epi_below_200 else 0))
    )

    spx_dd_63 = drawdown_from_high(spx_s, 63)
    recently_below_50 = False
    if len(spx_s) >= 80:
        spx_50_ser = spx_s.rolling(50).mean()
        recently_below_50 = bool((spx_s.iloc[-30:] < spx_50_ser.iloc[-30:]).any())
    auto_rs_pts = (
        (3 if (spx_below_20 and epi_below_50) else 0)
        + (3 if (spx_below_20 and epi_below_50 and recently_below_50 and spx_dd_63 is not None and spx_dd_63 <= -3.0) else 0)
    )
    manual_rs_pts = 6 if (manual["failed_right_shoulder"] and spx_below_20 and epi_below_50) else 0
    p5_right_shoulder = max(auto_rs_pts, manual_rs_pts)

    corr_confirmed = bool(
        (manual["cor1m"] >= 25.0 and manual["dspx_peaking"])
        or (manual["skew_pctile"] >= 90 and p4_bizd > 0)
    )
    p5_corr = 6 if (corr_confirmed and epi_below_50) else 0

    spx_5d_above_50 = consecutive_days_above_sma(spx_s, 50, 5)
    bizd_above_50 = bool(bizd_last is not None and bizd_50 is not None and bizd_last > bizd_50)
    reset_triggered = bool(
        (spx_5d_above_50 and bizd_above_50)
        or manual["preemptive_bazooka"]
        or manual["organic_ai_rev_catchup"]
    )
    execution_score = 0 if reset_triggered else (p5_trend + p5_right_shoulder + p5_corr)
    v42_quant_total = quant_structural + execution_score  # 0–71 pts

    # --- MODEL 2: PHASE 2 VIX CLIMAX ---
    vix_p1 = bool(
        vix_last is not None and vix_last >= 45.0
        and ((vix9d_ratio is not None and vix9d_ratio > 1.15) or (vix_term_ratio is not None and vix_term_ratio > 1.15))
    )
    vvix_lower_high = bool(len(vvix_s) >= 20 and vvix_s.iloc[-1] < vvix_s.iloc[-20:].max() * 0.94)
    vix_p2 = bool(vix_last is not None and vix_last >= 40.0 and (vvix_lower_high or manual["vix_intraday_drop_12"]))
    vix_p3 = bool(manual["cor1m"] >= 70.0)
    vix_p4 = bool(repo_stressed or manual["fed_verbal_intervention"])
    vix_climax_count = sum([vix_p1, vix_p2, vix_p3, vix_p4])

    # --- MODEL 3: v3.3 HARDENED BOTTOM (TRUE 3Y RELATIVE CREDIT) ---
    b_p1 = bool(manual["silicon_btb_le_080"])
    b_p2_ab = bool(manual["path_a_capex_cut_30"] or manual["path_b_gpu_resale_50"])
    b_p2_c = bool(manual["path_c_accord_20"])
    b_p2 = b_p2_ab or b_p2_c
    b_p3 = bool(
        manual["sector_wt_drop_35"]
        and (rsp_spy_63d_high or manual["breadth_20d_thrust"])
        and manual["val_or_eps_reset"]
    )
    hy_narrowed_rel = bool(
        hy_bps is not None and hy_1y_peak_bps is not None and hy_1y_peak_pctile is not None
        and hy_1y_peak_pctile >= 85.0 and ((hy_1y_peak_bps - hy_bps) / hy_1y_peak_bps >= 0.12)
    )
    curve_bull_steepening = bool(
        len(t10y2y_s) >= 22 and len(dgs2_s) >= 22
        and (t10y2y_s.iloc[-1] > t10y2y_s.iloc[-21]) and (dgs2_s.iloc[-1] < dgs2_s.iloc[-21])
    )
    b_p4 = bool(hy_narrowed_rel and bizd_above_50 and curve_bull_steepening)
    bottom_count = sum([b_p1, b_p2, b_p3, b_p4])

    # --- CLOSED-LOOP STATE MACHINE ---
    deactivated_path_a = bool(manual["auto_pillar1"] and lc is not None and not p1_ocf_flag and not p1_fcf_flag)
    deactivated_path_b = bool(not manual["top_decile_val"] and manual["val_or_eps_reset"])
    deactivated_path_c = bool(manual["path_c_accord_20"])
    if bottom_count == 4 or deactivated_path_c:
        cycle_state = "CLEANSED (PATH C REFLATION)" if (b_p2_c or deactivated_path_c) else "CLEANSED (PATH A/B)"
    elif deactivated_path_a or deactivated_path_b:
        cycle_state = "RESET (STRUCTURAL HEALING)"
    elif vix_climax_count >= 3:
        cycle_state = "ACT II: VIX CLIMAX"
    elif reset_triggered:
        cycle_state = "INVALIDATED / RESET GATE"
    elif quant_structural >= 38 and execution_score >= 14 and not anti_blowoff_active:
        cycle_state = "BUST ACTIVE (QUANT ARMED + SPARK)"
    elif quant_structural >= 38:
        cycle_state = "ARMED REGIME (HUNT BOUNCE REJECTION)"
    else:
        cycle_state = "EXPANSION / PRE-PEAK"

    # --- WATCH LIST PAYLOAD (EXACT PARITY WITH SCORING ENGINE) ---
    watchlist = [
        {
            "group": "v4.2 Structural (0–51)", "name": "P1A: Hyperscaler CapEx >= 50% OCF",
            "current": f"{lc['CapEx_OCF_Pct']:.1f}%" if (manual["auto_pillar1"] and lc is not None and pd.notna(lc.get("CapEx_OCF_Pct"))) else ("Manual ON" if p1_ocf_flag else "Manual OFF"),
            "target": ">= 50.0% OCF", "points": 7, "flipped": p1_ocf_flag,
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P1B: Hyperscaler FCF < 0 (or >=3/5 Neg / >=90% OCF)",
            "current": f"${lc['FCF_B']:+.1f}B ({int(lc['Neg_FCF_Count'])}/5 Neg)" if (manual["auto_pillar1"] and lc is not None) else ("Manual ON" if p1_fcf_flag else "Manual OFF"),
            "target": "Agg FCF < $0 or >=3/5 Neg", "points": 8, "flipped": p1_fcf_flag,
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P2A: RSP/SPY Breadth Divergence",
            "current": "Diverging" if (rsp_spy_div_60d or manual["force_breadth_div"]) else "Intact",
            "target": "<= -3% off 63d hi & <50D (or <200D)", "points": 8, "flipped": bool(rsp_spy_div_60d or manual["force_breadth_div"]),
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P4A: 10Y Real Yield Tight",
            "current": fmt_val(tips10, "{:.2f}", "%"),
            "target": ">= 2.00% or +125 bps off 2Y low", "points": 6, "flipped": real_rate_tight,
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P4B: Private Credit Proxy (BIZD)",
            "current": f"{fmt_val(bizd_last)} vs 50D {fmt_val(bizd_50)}",
            "target": "BIZD < 50-DMA", "points": 4, "flipped": p4_bizd > 0,
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P4C: BB Credit Spread Stress",
            "current": f"{fmt_val(bb_bps, '{:.0f}', ' bps')} ({fmt_val(bb_pctile, '{:.0f}', '%ile')})",
            "target": ">= 75th 3Y %ile or >= 200 bps", "points": 3, "flipped": p4_bb > 0,
        },
        {
            "group": "v4.2 Structural (0–51)", "name": "P4D: Public Liquidity Stress (HY / Repo / BTC)",
            "current": f"HY {fmt_val(hy_pctile, '{:.0f}', '%ile')} | Repo {fmt_val(repo_spread_bps, '{:+.0f}', 'bps')} | BTC {'BROKEN' if btc_broken else 'OK'}",
            "target": "HY >=75%ile, Repo >=25bps, or BTC <200D & -20%", "points": 3, "flipped": p4_pub_liq > 0,
        },
        {
            "group": "Pillar 5 Execution (0–20)", "name": "P5A-1: 50-DMA Break (SPX & QQQ)",
            "current": f"SPX<50D: {spx_below_50} | QQQ<50D: {epi_below_50}",
            "target": "Both SPX & QQQ < 50-DMA", "points": 4, "flipped": bool(spx_below_50 and epi_below_50),
        },
        {
            "group": "Pillar 5 Execution (0–20)", "name": "P5A-2: 200-DMA Break (QQQ & SPX Confirm)",
            "current": f"QQQ<200D: {epi_below_200} | SPX<200D: {spx_below_200}",
            "target": "QQQ < 200-DMA & SPX < 50/200-DMA", "points": 4, "flipped": bool(epi_below_200 and (spx_below_200 or spx_below_50)),
        },
        {
            "group": "Pillar 5 Execution (0–20)", "name": "P5B: Failed Right-Shoulder Rejection",
            "current": f"SPX<20D: {spx_below_20} | 63d DD: {fmt_val(spx_dd_63, '{:+.1f}', '%')}",
            "target": "SPX<20D + QQQ<50D + 30d<50D + <=-3% DD", "points": 6, "flipped": p5_right_shoulder >= 6,
        },
        {
            "group": "Pillar 5 Execution (0–20)", "name": "P5C: Correlation / Skew Confirmation",
            "current": f"COR1M {manual['cor1m']:.1f} | DSPX Peak: {manual['dspx_peaking']} | Skew {manual['skew_pctile']}%ile",
            "target": "(COR1M>=25 & DSPX peak, or Skew>=90% & BIZD<50D) & QQQ<50D", "points": 6, "flipped": p5_corr > 0,
        },
    ]
    for tk, lv, d200, dd_v, brk in canary_details:
        watchlist.append({
            "group": "v4.2 Structural (0–51)",
            "name": f"P2B Canary: {GLOBAL_LABELS.get(tk, tk)}",
            "current": f"vs 200D: {d200:+.1f}% | 1Y DD: {dd_v:+.1f}%",
            "target": "< 200-DMA or <= -8.0% 1Y DD",
            "points": 3,
            "flipped": brk,
        })

    return {
        "cycle_state": cycle_state,
        "watchlist": watchlist,
        "live": {
            "spx": spx_last, "spx_20": spx_20, "spx_50": spx_50, "spx_200": spx_200, "spx_dd": spx_dd,
            "qqq": qqq_last, "qqq_50": qqq_50, "qqq_200": qqq_200, "qqq_dd": qqq_dd,
            "epi_below_50": epi_below_50, "epi_below_200": epi_below_200, "qqq_above_200": qqq_above_200,
            "bizd": bizd_last, "bizd_50": bizd_50, "btc": btc_last, "btc_broken": btc_broken,
            "vix": vix_last, "vix9d": vix9d_last, "vix3m": vix3m_last, "vvix": vvix_last,
            "vix9d_ratio": vix9d_ratio, "vix_term_ratio": vix_term_ratio, "spot_vol_corr": spot_vol_corr,
            "hy_bps": hy_bps, "hy_pctile": hy_pctile, "bb_bps": bb_bps, "bb_pctile": bb_pctile, "ccc_bps": ccc_bps,
            "tips10": tips10, "t10y2y": t10y2y, "dgs2": dgs2, "repo_spread_bps": repo_spread_bps,
            "canaries_broken": canaries_broken, "canary_details": canary_details,
            "rsp_spy_div_60d": rsp_spy_div_60d, "rsp_spy_63d_high": rsp_spy_63d_high,
            "spx_5d_above_50": spx_5d_above_50, "bizd_above_50": bizd_above_50,
            "curve_bull_steepening": curve_bull_steepening,
            "p1_source": p1_source, "p1_ocf_flag": p1_ocf_flag, "p1_fcf_flag": p1_fcf_flag,
        },
        "v41": {
            "p1": p1_quant, "p2": p2_score, "p3": qual_p3, "p4": p4_quant,
            "structural": quant_structural, "qual_overlay": qual_overlay,
            "mkt_struct_pct": mkt_struct_pct, "dial_mult_pct": dial_mult_pct,
            "p5_trend": p5_trend, "p5_right_shoulder": p5_right_shoulder, "p5_corr": p5_corr,
            "execution": execution_score, "total": v42_quant_total,
            "anti_blowoff_active": anti_blowoff_active, "reset_triggered": reset_triggered,
            "armed": quant_structural >= 38,
            "triggered": (quant_structural >= 38 and execution_score >= 14 and not reset_triggered and not anti_blowoff_active),
        },
        "vix_climax": {"p1": vix_p1, "p2": vix_p2, "p3": vix_p3, "p4": vix_p4, "count": vix_climax_count},
        "v33_bottom": {"p1": b_p1, "p2": b_p2, "p2_ab": b_p2_ab, "p2_c": b_p2_c, "p3": b_p3, "p4": b_p4, "count": bottom_count},
    }


# ---------------------------------------------------------------------------
# 5. VECTORIZED HISTORICAL SIGNAL ENGINE — v4.2 PARITY
# ---------------------------------------------------------------------------

def compute_signal_history(
    closes: pd.DataFrame,
    fred: dict[str, pd.Series],
    cboe: dict[str, pd.Series],
    hyperscalers: dict,
    use_fundamental_schedule: bool = True,
) -> pd.DataFrame:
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

    spx_20, spx_50, spx_200 = spx.rolling(20).mean(), spx.rolling(50).mean(), spx.rolling(200).mean()
    qqq_50, qqq_200 = qqq.rolling(50).mean(), qqq.rolling(200).mean()
    bizd_50 = bizd.rolling(50).mean()

    hy_bps = align(fred.get("BAMLH0A0HYM2")) * 100.0
    bb_bps = align(fred.get("BAMLH0A1HYBB")) * 100.0
    tips10 = align(fred.get("DFII10"))
    t10y2y = align(fred.get("T10Y2Y"))
    dgs2 = align(fred.get("DGS2"))
    repo_bps = (align(fred.get("SOFR")) - align(fred.get("IORB"))) * 100.0

    cor1m, dspx, skew = align(cboe.get("COR1M")), align(cboe.get("DSPX")), align(cboe.get("SKEW"))
    skew_pctile = skew.rolling(252, min_periods=60).rank(pct=True) * 100.0

    # --- Pillar 1 Automated Cash Flow (0–15 pts) ---
    p1_quant = pd.Series(0.0, index=idx)
    if use_fundamental_schedule:
        ocf_pts = pd.Series(np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["capex_gt_50_ocf"]), 7.0, 0.0), index=idx)
        fcf_pts = pd.Series(np.where(idx >= pd.Timestamp(FUNDAMENTAL_ACTIVATION_DATES["fcf_negative"]), 8.0, 0.0), index=idx)
        if hyperscalers.get("loaded") and not hyperscalers["agg_df"].empty:
            comp = hyperscalers["agg_df"][hyperscalers["agg_df"]["Complete_Quarter"]].sort_values("Effective_Date")
            if not comp.empty:
                first_eff = comp["Effective_Date"].iloc[0]
                auto_ocf = pd.Series(np.where(comp["CapEx_OCF_Pct"] >= 50.0, 7.0, 0.0), index=comp["Effective_Date"]).reindex(idx, method="ffill")
                auto_fcf = pd.Series(
                    np.where((comp["FCF_B"] < 0.0) | (comp["Neg_FCF_Count"] >= 3) | (comp["CapEx_OCF_Pct"] >= 90.0), 8.0, 0.0),
                    index=comp["Effective_Date"],
                ).reindex(idx, method="ffill")
                mask = idx >= first_eff
                ocf_pts.loc[mask] = auto_ocf.loc[mask].fillna(ocf_pts.loc[mask])
                fcf_pts.loc[mask] = auto_fcf.loc[mask].fillna(fcf_pts.loc[mask])
        p1_quant = ocf_pts + fcf_pts

    # --- Pillar 2: Tighter Breadth & 4 Global Canaries (0–20 pts) ---
    rsp_spy = rsp / spy
    rsp_div = ((rsp_spy <= rsp_spy.rolling(63).max() * 0.97) & (rsp_spy < rsp_spy.rolling(50).mean())) | (rsp_spy < rsp_spy.rolling(200).mean())
    p2_breadth = rsp_div.fillna(False).astype(float) * 8.0

    canaries_broken = pd.Series(0.0, index=idx)
    for tk in ["^N225", "^KS11", "^TWII", "^AEX"]:
        if tk in closes:
            cs = align(closes[tk])
            cs_dd = (cs / cs.rolling(252, min_periods=20).max() - 1.0) * 100.0
            canaries_broken += ((cs < cs.rolling(200).mean()) | (cs_dd <= -8.0)).fillna(False).astype(float)
    p2 = p2_breadth + (canaries_broken * 3.0).clip(upper=12.0)

    # --- Pillar 4: True 3Y (756d) Credit & Scale-Invariant BTC (0–16 pts) ---
    tips_2y_low = tips10.rolling(504, min_periods=60).min()
    p4_real = ((tips10 >= 2.0) | ((tips10 - tips_2y_low) >= 1.25)).fillna(False).astype(float) * 6.0
    p4_bizd = (bizd < bizd_50).fillna(False).astype(float) * 4.0

    bb_pct = bb_bps.rolling(756, min_periods=60).rank(pct=True) * 100.0
    hy_pct = hy_bps.rolling(756, min_periods=60).rank(pct=True) * 100.0
    p4_bb = ((bb_pct >= 75.0) | (bb_bps >= 200.0)).fillna(False).astype(float) * 3.0
    repo_stress = repo_bps >= 25.0
    btc_dd_1y = (btc / btc.rolling(252, min_periods=20).max() - 1.0) * 100.0
    btc_stress = (btc < btc.rolling(200).mean()) & (btc_dd_1y <= -20.0)
    p4_liq = ((hy_pct >= 75.0) | repo_stress | btc_stress).fillna(False).astype(float) * 3.0
    p4_market = p4_real + p4_bizd + p4_bb + p4_liq

    structural = p1_quant + p2 + p4_market  # 0–51 pts

    # --- Pillar 5: Execution + Anti-Blow-Off Stand-Down (0–20 pts) ---
    epi_blw_50, epi_blw_200 = (qqq < qqq_50).fillna(False), (qqq < qqq_200).fillna(False)
    spx_blw_50, spx_blw_200 = (spx < spx_50).fillna(False), (spx < spx_200).fillna(False)

    p5_trend = pd.Series(
        np.where(spx_blw_50 & epi_blw_50, 4.0, np.where(epi_blw_50, 2.0, 0.0))
        + np.where(epi_blw_200 & (spx_blw_200 | spx_blw_50), 4.0, np.where(epi_blw_200, 2.0, 0.0)),
        index=idx,
    )
    spx_dd_63 = (spx / spx.rolling(63, min_periods=10).max() - 1.0) * 100.0
    recently_below_50 = spx_blw_50.rolling(30).max().fillna(0).astype(bool)
    p5_rs = (
        ((spx < spx_20) & epi_blw_50).fillna(False).astype(float) * 3.0
        + ((spx < spx_20) & epi_blw_50 & recently_below_50 & (spx_dd_63 <= -3.0)).fillna(False).astype(float) * 3.0
    )
    dspx_peaking = (dspx < dspx.rolling(10).max() * 0.97) | (cor1m.diff(5) > 3.0)
    corr_confirm = (((cor1m >= 25.0) & dspx_peaking) | ((skew_pctile >= 90.0) & (bizd < bizd_50))) & epi_blw_50
    p5_corr = corr_confirm.fillna(False).astype(float) * 6.0

    reset_gate = ((spx > spx_50).rolling(5).sum() == 5) & (bizd > bizd_50)
    spot_vol_corr = spx.pct_change().rolling(10).corr(vix.diff())
    anti_blowoff = ((spot_vol_corr > 0.25) & (vix >= 18.0)).fillna(False)

    execution = pd.Series(np.where(reset_gate.fillna(False), 0.0, p5_trend + p5_rs + p5_corr), index=idx)
    v42_total = structural + execution
    market_only_pct = ((p2 + p4_market + execution) / 56.0) * 100.0

    # --- Phase 2 VIX Climax & v3.3 Market Bottom Proxy ---
    vc_p1 = (vix >= 45.0) & (((vix9d / vix) > 1.15) | ((vix / vix3m) > 1.15))
    vc_p2 = (vix >= 40.0) & (vvix < vvix.rolling(20).max() * 0.94)
    vix_climax = (
        vc_p1.fillna(False).astype(int) + vc_p2.fillna(False).astype(int)
        + (cor1m >= 70.0).fillna(False).astype(int) + repo_stress.fillna(False).astype(int)
    )
    rsp_63_hi = rsp_spy >= rsp_spy.rolling(63).max() * 0.998
    hy_1y_pk = hy_bps.rolling(252, min_periods=20).max()
    hy_1y_pk_pct = hy_pct.rolling(252, min_periods=20).max()
    hy_narrow = (hy_1y_pk_pct >= 85.0) & (((hy_1y_pk - hy_bps) / hy_1y_pk) >= 0.12)
    bull_steep = (t10y2y > t10y2y.shift(21)) & (dgs2 < dgs2.shift(21))
    bottom_mkt = rsp_63_hi.fillna(False).astype(int) + (hy_narrow & (bizd > bizd_50) & bull_steep).fillna(False).astype(int)

    return pd.DataFrame(
        {
            "SPX": spx,
            "v41_Total": (v42_total / 71.0) * 100.0,  # Normalized 0–100 (52/71 = 73.2)
            "Structural_80": (structural / 51.0) * 80.0,  # Normalized 0–80 (38/51 = 59.6)
            "Execution_20": execution,
            "Market_Only_100": market_only_pct,
            "VIX_Climax_4": vix_climax,
            "Bottom_Mkt_2": bottom_mkt,
            "COR1M": cor1m, "DSPX": dspx, "SKEW_Pctile": skew_pctile,
            "Trigger_Active": (structural >= 38.0) & (execution >= 14.0) & (~reset_gate.fillna(False)) & (~anti_blowoff),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# 6. PLOTLY VISUALIZATION BUILDERS & WATCH LIST RENDERER
# ---------------------------------------------------------------------------

def plot_v41_gauges(v41: dict) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "indicator"}, {"type": "indicator"}]],
        subplot_titles=("v4.2 Quant Structural ('Fuel')", "Pillar 5 Execution & Correlation ('Spark')"),
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=v41["structural"],
            number={"suffix": " / 51"},
            gauge={
                "axis": {"range": [0, 51]},
                "bar": {"color": "#EF553B" if v41["structural"] >= 38 else "#FFA15A"},
                "steps": [
                    {"range": [0, 25], "color": "rgba(0,204,150,0.18)"},
                    {"range": [25, 38], "color": "rgba(255,161,90,0.22)"},
                    {"range": [38, 51], "color": "rgba(239,85,59,0.28)"},
                ],
                "threshold": {"line": {"color": "#EF553B", "width": 3}, "thickness": 0.8, "value": 38},
            },
        ),
        row=1, col=1,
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
        row=1, col=2,
    )
    fig.update_layout(height=265, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render_trigger_watchlist(res: dict) -> None:
    v41 = res["v41"]
    watchlist = res.get("watchlist", [])
    pending = [t for t in watchlist if not t["flipped"]]
    active = [t for t in watchlist if t["flipped"]]

    st.subheader("Trigger Watch List — What Still Needs to Flip")

    w1, w2, w3, w4 = st.columns(4)
    struct_gap = max(0, 38 - v41["structural"])
    exec_gap = max(0, 14 - v41["execution"])
    w1.metric("Quant Structural", f"{v41['structural']} / 51", "ARMED (>=38)" if struct_gap == 0 else f"{struct_gap} pts to Armed")
    w2.metric("Pillar 5 Execution", f"{v41['execution']} / 20", "SPARK ACTIVE (>=14)" if exec_gap == 0 else f"{exec_gap} pts to Spark")
    w3.metric("Qualitative Overlay", f"{v41['qual_overlay']} / 29", "Conviction Layer (Decoupled)")
    w4.metric("Above-200D Sizing Dial", f"{v41['dial_mult_pct']:.0f}%", f"Mkt Struct: {v41['mkt_struct_pct']:.0f}%")

    if not pending:
        st.error("All tracked Structural and Execution triggers are currently flipped.")
    else:
        df_p = pd.DataFrame(pending)[["group", "name", "current", "target", "points"]]
        df_p.columns = ["Bucket", "Pending Trigger", "Live Reading", "Flip Threshold", "Weight (+pts)"]
        df_p = df_p.sort_values(["Bucket", "Weight (+pts)"], ascending=[True, False])
        st.dataframe(df_p, use_container_width=True, hide_index=True)

    with st.expander(f"Already Flipped Triggers ({len(active)} / {len(watchlist)})", expanded=False):
        if active:
            df_a = pd.DataFrame(active)[["group", "name", "current", "target", "points"]]
            df_a.columns = ["Bucket", "Active Trigger", "Live Reading", "Flip Threshold", "Weight (+pts)"]
            df_a = df_a.sort_values(["Bucket", "Weight (+pts)"], ascending=[True, False])
            st.dataframe(df_a, use_container_width=True, hide_index=True)
        else:
            st.caption("No triggers currently flipped.")


def plot_hyperscaler_cashflows(agg_df: pd.DataFrame) -> go.Figure:
    """Plot quarterly aggregate hyperscaler OCF, CapEx, FCF, and CapEx/OCF %."""
    df = agg_df[agg_df["Complete_Quarter"]].copy()
    if df.empty:
        df = agg_df.copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=df["Cal_Quarter"], y=df["OCF_B"], name="Operating Cash Flow ($B)", marker_color="#636EFA", opacity=0.85),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=df["Cal_Quarter"], y=df["CapEx_B"], name="Capital Expenditure ($B)", marker_color="#EF553B", opacity=0.88),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df["Cal_Quarter"],
            y=df["FCF_B"],
            name="Aggregate FCF ($B)",
            marker_color=["#EF553B" if v < 0 else "#00CC96" for v in df["FCF_B"]],
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Cal_Quarter"],
            y=df["CapEx_OCF_Pct"],
            name="CapEx / OCF % (Right)",
            mode="lines+markers+text",
            text=[f"{v:.0f}%" if pd.notna(v) else "" for v in df["CapEx_OCF_Pct"]],
            textposition="top center",
            line=dict(color="#FECB52", width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=50, line_dash="dot", line_color="#FFA15A", secondary_y=True, annotation_text="Stopwatch 1: 50% OCF")
    fig.add_hline(y=100, line_dash="dash", line_color="#EF553B", secondary_y=True, annotation_text="FCF < 0 Line (100%)")

    fig.update_yaxes(title_text="USD Billions ($B)", secondary_y=False)
    fig.update_yaxes(title_text="CapEx / OCF (%)", secondary_y=True)
    fig.update_layout(
        title="Pillar 1 Automated Filing Feed: Aggregate Big-5 Hyperscaler Quarterly Cash Flow (Complete Quarters)",
        barmode="group",
        height=390,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=75, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
    )
    return fig


def plot_signal_history(hist: pd.DataFrame, lookback_days: int) -> go.Figure:
    df = hist.iloc[-lookback_days:] if len(hist) > lookback_days else hist

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.52, 0.25, 0.23],
        specs=[[{"secondary_y": True}], [{}], [{}]],
        subplot_titles=(
            "v4.2 Signal Strength Over Time (Normalized Composite vs. Pure Market-Only) & S&P 500",
            "Pillar 5 Execution & Correlation Gate ('The Spark', 0–20 | Trigger >= 14 | Requires QQQ < 50-DMA)",
            "Phase 2 VIX Climax (0–4) & v3.3 Market Bottom Proxy (0–2)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["v41_Total"], name="v4.2 Composite (0–100)", line=dict(color="#EF553B", width=2.3)),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Market_Only_100"], name="Pure Market-Only (0–100%)", line=dict(color="#FFA15A", width=1.6, dash="dot")),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Structural_80"], name="Structural (Scaled 0–80)", line=dict(color="#AB63FA", width=1.4), opacity=0.75),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["SPX"], name="S&P 500 (Right)", line=dict(color="#636EFA", width=1.8), opacity=0.85),
        row=1, col=1, secondary_y=True,
    )
    fig.add_hline(y=73.2, line_dash="dash", line_color="#EF553B", row=1, col=1, annotation_text="Trigger Zone (73.2+)")
    fig.add_hline(y=59.6, line_dash="dot", line_color="#FECB52", row=1, col=1, annotation_text="Armed (59.6)")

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
        go.Scatter(x=df.index, y=df["VIX_Climax_4"], name="Phase 2 VIX Climax (0–4)", line=dict(color="#FECB52", width=2, shape="hv")),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df["Bottom_Mkt_2"], name="v3.3 Market Bottom Proxy (0–2)", line=dict(color="#00CC96", width=2, shape="hv")),
        row=3, col=1,
    )

    fig.update_yaxes(title_text="Score", range=[0, 105], row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="S&P 500", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Exec (0–20)", range=[0, 21], row=2, col=1)
    fig.update_yaxes(title_text="Pillars", range=[-0.2, 4.3], row=3, col=1)
    fig.update_layout(
        height=760,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=85, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
    )
    return fig


def plot_us_technical_gates(closes: pd.DataFrame, lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.42, 0.33, 0.25],
        subplot_titles=(
            "S&P 500 (^GSPC) vs. 20 / 50 / 200-DMA",
            "Nasdaq-100 Epicenter (QQQ) vs. 50 / 200-DMA (Mandatory Pillar 5 AND Gate)",
            "Equal-Weight Breadth Ratio (RSP / SPY) vs. 63-Day High",
        ),
    )
    sl = slice(-lookback_days, None)
    if "^GSPC" in closes:
        spx = closes["^GSPC"].dropna()
        fig.add_trace(go.Scatter(x=spx.index[sl], y=spx.iloc[sl], name="SPX", line=dict(width=2, color="#636EFA")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx.index[sl], y=spx.rolling(20).mean().iloc[sl], name="20-DMA", line=dict(width=1, dash="dot", color="#AB63FA")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx.index[sl], y=spx.rolling(50).mean().iloc[sl], name="50-DMA", line=dict(width=1.4, color="#FFA15A")), row=1, col=1)
        fig.add_trace(go.Scatter(x=spx.index[sl], y=spx.rolling(200).mean().iloc[sl], name="200-DMA", line=dict(width=1.8, color="#EF553B")), row=1, col=1)

    if "QQQ" in closes:
        qqq = closes["QQQ"].dropna()
        fig.add_trace(go.Scatter(x=qqq.index[sl], y=qqq.iloc[sl], name="QQQ", line=dict(width=2, color="#00CC96")), row=2, col=1)
        fig.add_trace(go.Scatter(x=qqq.index[sl], y=qqq.rolling(50).mean().iloc[sl], name="QQQ 50-DMA", line=dict(width=1.3, color="#FFA15A"), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=qqq.index[sl], y=qqq.rolling(200).mean().iloc[sl], name="QQQ 200-DMA", line=dict(width=1.8, color="#EF553B"), showlegend=False), row=2, col=1)

    if "RSP" in closes and "SPY" in closes:
        ratio = (closes["RSP"] / closes["SPY"]).dropna()
        fig.add_trace(go.Scatter(x=ratio.index[sl], y=ratio.iloc[sl], name="RSP/SPY", line=dict(width=2, color="#19D3F3")), row=3, col=1)
        fig.add_trace(go.Scatter(x=ratio.index[sl], y=ratio.rolling(63).max().iloc[sl], name="63d High (v3.3)", line=dict(width=1.2, dash="dash", color="#FECB52")), row=3, col=1)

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
        yaxis_title=mode, height=460, hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_credit_plumbing(closes: pd.DataFrame, fred: dict[str, pd.Series], lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2, vertical_spacing=0.14, horizontal_spacing=0.08,
        subplot_titles=(
            "Public Credit Spreads (FRED: HY OAS & BB OAS, bps)",
            "Private Credit Proxy (BIZD) vs. 50-DMA",
            "10Y TIPS Real Yield (%) & 2s10s Curve (%)",
            "Liquidity Barometers: BTC-USD ($70k Floor) & SPX/Gold",
        ),
        specs=[[{}, {}], [{"secondary_y": True}, {"secondary_y": True}]],
    )
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=int(lookback_days * 365 / 252))

    hy = fred.get("BAMLH0A0HYM2", pd.Series(dtype=float)) * 100
    bb = fred.get("BAMLH0A1HYBB", pd.Series(dtype=float)) * 100
    if not hy.empty:
        hy_w = hy.loc[cutoff:]
        fig.add_trace(go.Scatter(x=hy_w.index, y=hy_w, name="HY OAS (bps)", line=dict(color="#EF553B", width=2)), row=1, col=1)
    if not bb.empty:
        bb_w = bb.loc[cutoff:]
        fig.add_trace(go.Scatter(x=bb_w.index, y=bb_w, name="BB OAS (bps)", line=dict(color="#FFA15A", width=1.8)), row=1, col=1)
        fig.add_hline(y=200, line_dash="dash", line_color="#FECB52", row=1, col=1, annotation_text="BB 200bps Ref")

    if "BIZD" in closes:
        bizd = closes["BIZD"].dropna()
        bizd_w = bizd.loc[cutoff:]
        bizd_50_w = bizd.rolling(50).mean().loc[cutoff:]
        fig.add_trace(go.Scatter(x=bizd_w.index, y=bizd_w, name="BIZD", line=dict(color="#636EFA", width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=bizd_50_w.index, y=bizd_50_w, name="BIZD 50-DMA", line=dict(color="#EF553B", dash="dash", width=1.5)), row=1, col=2)

    tips = fred.get("DFII10", pd.Series(dtype=float))
    curve = fred.get("T10Y2Y", pd.Series(dtype=float))
    if not tips.empty:
        tips_w = tips.loc[cutoff:]
        fig.add_trace(go.Scatter(x=tips_w.index, y=tips_w, name="10Y Real Yield (%)", line=dict(color="#AB63FA", width=2)), row=2, col=1, secondary_y=False)
        fig.add_hline(y=2.0, line_dash="dot", line_color="#EF553B", row=2, col=1)
    if not curve.empty:
        curve_w = curve.loc[cutoff:]
        fig.add_trace(go.Scatter(x=curve_w.index, y=curve_w, name="10Y-2Y Spread (%)", line=dict(color="#00CC96", width=1.6)), row=2, col=1, secondary_y=True)

    if "BTC-USD" in closes:
        btc_w = closes["BTC-USD"].dropna().loc[cutoff:]
        fig.add_trace(go.Scatter(x=btc_w.index, y=btc_w, name="BTC-USD", line=dict(color="#FFA15A", width=2)), row=2, col=2, secondary_y=False)
        fig.add_hline(y=70000, line_dash="dash", line_color="#EF553B", row=2, col=2)
    if "^GSPC" in closes and "GLD" in closes:
        spx_gld_w = (closes["^GSPC"] / closes["GLD"]).dropna().loc[cutoff:]
        fig.add_trace(go.Scatter(x=spx_gld_w.index, y=spx_gld_w, name="SPX / GLD (Real)", line=dict(color="#FECB52", width=1.6)), row=2, col=2, secondary_y=True)

    fig.update_layout(height=620, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_vol_term_structure(closes: pd.DataFrame, cboe: dict[str, pd.Series], lookback_days: int) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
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
        df_hist, x="Duration_Months", y="Drawdown_Pct", size="Cases",
        color="Cleansing", symbol="Cohort", hover_name="Shock",
        hover_data={"Countries": True, "Peak": True, "Trough": True, "Duration_Months": True, "Drawdown_Pct": True, "Notes": True, "Cases": True},
        color_discrete_map={"Deflationary (Path A/B)": "#636EFA", "Policy Bailout (Path C)": "#00CC96", "Zombie Forbearance": "#EF553B"},
        size_max=34,
        title="Audited Capex Bust Clusters (1825–2023): Peak-to-Trough Duration vs. Equity Drawdown",
    )
    fig.add_vrect(x0=6, x1=12, fillcolor="rgba(0,204,150,0.10)", line_width=0, annotation_text="Path C Bailout Window (6–12m)", annotation_position="top left")
    fig.add_vrect(x0=20, x1=38, fillcolor="rgba(99,110,250,0.08)", line_width=0, annotation_text="Classic Unassisted Bust (20–38m)", annotation_position="top right")
    fig.update_layout(
        xaxis_title="Peak-to-Trough Duration (Months)", yaxis_title="Peak-to-Trough Equity Drawdown (%)",
        height=490, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_monopoly_stopwatch(months_since_ocf50: int, months_since_fcf_neg: int) -> go.Figure:
    categories = [
        "Cohort A: Debt-Led (Capex > 50% OCF)",
        "Cohort A: Debt-Led (FCF < 0)",
        "Cohort B: Cash Monopoly (Capex > 50% OCF)",
        "Cohort B: Cash Monopoly (FCF < 0)",
    ]
    medians, lows, highs = [28, 22, 13, 6], [20, 15, 9, 3], [36, 30, 16, 9]
    fig = go.Figure()
    for i, cat in enumerate(categories):
        fig.add_trace(
            go.Scatter(
                x=[lows[i], highs[i]], y=[cat, cat], mode="lines",
                line=dict(color="#636EFA" if "Cohort A" in cat else "#FFA15A", width=10),
                showlegend=False, hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=medians, y=categories, mode="markers+text",
            marker=dict(size=14, color="#FFFFFF", line=dict(width=2, color="#111111")),
            text=[f"{m}m" for m in medians], textposition="top center", name="Historical Median Lead Time",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[months_since_ocf50, months_since_fcf_neg], y=[categories[2], categories[3]],
            mode="markers+text", marker=dict(size=16, symbol="diamond", color="#EF553B"),
            text=[f"2026 AI: {months_since_ocf50}m", f"2026 AI: {months_since_fcf_neg}m"],
            textposition="bottom center", name="Current AI Cycle Elapsed Time",
        )
    )
    fig.update_layout(
        title="The 'Monopoly Stopwatch': Lead Time from Cash-Burn Crossover to Crash Start (Months)",
        xaxis_title="Months from Crossover to Equity Crash", height=360,
        margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# 7. MAIN TAB ENTRYPOINT (DROP-IN READY)
# ---------------------------------------------------------------------------

def render_capex_cycle_tab() -> None:
    """Drop-in renderer for the Global Capex Bust Cycle Framework tab."""
    st.title("Global Capex Bust Cycle Framework (v4.2 / v3.3)")
    st.caption(
        "Audited 17-Cluster Historical Dataset (41+ Cases, 1825–2023) • "
        "Automated Pillar 1 Hyperscaler Filings • Epicenter AND Gate • Scale-Invariant Credit Stress"
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 1.5, 1])
    with ctrl_col1:
        view = st.radio(
            "Section",
            [
                "Live Signals (v4.2 / VIX / v3.3)",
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
            index=2,
            label_visibility="collapsed",
            key="capex_lookback",
        )
    with ctrl_col3:
        if st.button("Refresh Live Data", key="capex_refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    lookback_map = {"6M (126d)": 126, "1Y (252d)": 252, "2Y (504d)": 504, "3Y (756d)": 756}
    lookback_days = lookback_map[lookback_label]

    with st.spinner("Fetching live market, FRED, Cboe, and hyperscaler cash-flow statements..."):
        closes = fetch_yf_closes(period="3y")
        fred = fetch_all_fred()
        cboe = fetch_all_cboe()
        hyperscalers = fetch_hyperscaler_cashflows()

    cor1m_s = cboe.get("COR1M", pd.Series(dtype=float))
    dspx_s = cboe.get("DSPX", pd.Series(dtype=float))
    skew_s = cboe.get("SKEW", pd.Series(dtype=float))

    cboe_loaded = not cor1m_s.empty
    default_cor1m = float(np.clip(round(float(cor1m_s.iloc[-1]), 1), 5.0, 95.0)) if not cor1m_s.empty else 22.0
    default_dspx_peaking = bool(
        (not dspx_s.empty and len(dspx_s) >= 10 and dspx_s.iloc[-1] < dspx_s.iloc[-10:].max() * 0.97)
        or (not cor1m_s.empty and len(cor1m_s) >= 6 and (cor1m_s.iloc[-1] - cor1m_s.iloc[-6]) > 3.0)
    )
    default_skew_pctile = (
        int(round(float(skew_s.iloc[-252:].rank(pct=True).iloc[-1] * 100)))
        if (not skew_s.empty and len(skew_s) >= 60)
        else 82
    )

    p1_badge = "LIVE FILINGS" if hyperscalers["loaded"] else "Fallback"
    with st.expander(
        f"Calibration & Override Inputs (Pillar 1 Cash Flow: {p1_badge} • Cboe Vol: {'LIVE' if cboe_loaded else 'Fallback'})",
        expanded=False,
    ):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.markdown("**v4.2 Structural & Qualitative Overlay**")
            auto_pillar1 = st.toggle(
                "Auto-Drive Pillar 1 CapEx/FCF from SEC/YF Quarterly Filings",
                value=hyperscalers["loaded"],
                key="capex_m_autop1",
            )
            top_decile_val = st.checkbox("Qualitative: Top-Decile CAPE / Normalized EBIT (10 pts)", value=True, key="capex_m_val")
            capex_gt_50_ocf_manual = st.checkbox("Manual Fallback: CapEx >= 50% OCF (7 pts)", value=True, disabled=auto_pillar1, key="capex_m_ocf50")
            fcf_neg_manual = st.checkbox("Manual Fallback: Aggregate FCF < 0 / 3+ Neg (8 pts)", value=True, disabled=auto_pillar1, key="capex_m_fcfneg")
            force_breadth_div = st.checkbox("Override: Force RSP/SPY Structural Divergence (8 pts)", value=False, key="capex_m_bdiv")
            circular_financing = st.checkbox("Qualitative: Circular Vendor Financing >=1.5x Rev (5 pts)", value=True, key="capex_m_circ")
            off_bs_spvs = st.checkbox("Qualitative: Off-Balance-Sheet SPVs / Leases Active (5 pts)", value=True, key="capex_m_spv")
            customer_conc_ipo = st.checkbox("Qualitative: Top-5 Customer Conc >50% / Mega-IPO Drain (5 pts)", value=True, key="capex_m_conc")
            priv_credit_gates_par = st.checkbox("Qualitative: Private Credit 5% Gates / >7% Bonds <80c (4 pts)", value=True, key="capex_m_gates")
        with mc2:
            st.markdown("**Pillar 5 Correlation & VIX Climax (Auto-Seeded from Cboe)**")
            failed_right_shoulder = st.checkbox("Override: Force Failed Right-Shoulder Bounce (6 pts)", value=False, key="capex_m_rs")
            cor1m = st.slider("Cboe 1M Implied Correlation (COR1M)", 5.0, 95.0, default_cor1m, 0.5, key="capex_m_cor1m")
            dspx_peaking = st.checkbox("Dispersion (DSPX) Peaking / Rolling Over", value=default_dspx_peaking, key="capex_m_dspx")
            skew_pctile = st.slider("SPX 1M Skew 1Y Percentile", 0, 100, default_skew_pctile, 1, key="capex_m_skew")
            vix_intraday_drop_12 = st.checkbox("Intraday VIX Dropped >=12% Off Morning High", value=False, key="capex_m_vix12")
            fed_verbal_intervention = st.checkbox("Fed / Treasury Emergency Liquidity Talk", value=False, key="capex_m_fedverb")
            st.markdown("**v4.2 Falsification / Reset Tripwires**")
            preemptive_bazooka = st.checkbox("Pre-Emptive SLR / QE Bazooka (<15% off highs)", value=False, key="capex_m_bazooka")
            organic_ai_rev_catchup = st.checkbox("Organic Non-Circular AI Rev > +35% YoY + Rising ROIC", value=False, key="capex_m_airev")
        with mc3:
            st.markdown("**v3.3 Bottom-Timing & Deactivation**")
            silicon_btb_le_080 = st.checkbox("Pillar 1: CoWoS / GPU Server Book-to-Bill <= 0.80", value=False, key="capex_m_btb")
            path_a_capex_cut_30 = st.checkbox("Pillar 2 (Path A): Hyperscaler CapEx Cut >=30% / <=D&A", value=False, key="capex_m_patha")
            path_b_gpu_resale_50 = st.checkbox("Pillar 2 (Path B): Spot GPU -50% & Tier-2 Lab/Neocloud Default", value=False, key="capex_m_pathb")
            path_c_accord_20 = st.checkbox("Pillar 2 (Path C): Accord 2.0 (>=5% GDP + r<g + QE/SLR)", value=False, key="capex_m_pathc")
            sector_wt_drop_35 = st.checkbox("Pillar 3: Dominant Sector Weight Down >=35%", value=False, key="capex_m_secwt")
            breadth_20d_thrust = st.checkbox("Pillar 3: 20d RSP/SPY High + 90% Upside Vol + >=60% >50DMA", value=False, key="capex_m_thrust")
            val_or_eps_reset = st.checkbox("Pillar 3: Valuation/EPS Floor (P/E<=17x or EPS -15%)", value=False, key="capex_m_valreset")

    manual_inputs = {
        "auto_pillar1": auto_pillar1,
        "top_decile_val": top_decile_val,
        "capex_gt_50_ocf_manual": capex_gt_50_ocf_manual,
        "fcf_neg_manual": fcf_neg_manual,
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

    res = evaluate_models(closes, fred, hyperscalers, manual_inputs)
    live = res["live"]
    v41 = res["v41"]
    vc = res["vix_climax"]
    bot = res["v33_bottom"]
    state = res["cycle_state"]

    # =======================================================================
    # VIEW 1: LIVE SIGNAL COMMAND CENTER + WATCH LIST + PILLAR 1 + HISTORY
    # =======================================================================
    if view == "Live Signals (v4.2 / VIX / v3.3)":
        if state.startswith("CLEANSED"):
            st.success(f"**CYCLE STATE: {state}.** All 4 v3.3 Bottom Pillars / Path C override met. Deploy Act III allocation playbook.")
        elif state.startswith("ACT II"):
            st.warning(f"**CYCLE STATE: {state}.** Monetize long puts, initiate Gold/GDX, begin 3-tranche deep OTM short-vol deployment.")
        elif state.startswith("INVALIDATED") or state.startswith("RESET"):
            st.info(f"**CYCLE STATE: {state}.** Cut tactical short exposure 50%–75% until a fresh structural/epicenter breakdown occurs.")
        elif state.startswith("BUST ACTIVE"):
            st.error(
                f"**CYCLE STATE: {state}** (Quant Structural {v41['structural']}/51 + Execution {v41['execution']}/20; "
                f"Epicenter QQQ < 50-DMA Confirmed). Use IV Matrix below for tactical entry—never chase Day-1 panic holes."
            )
        elif state.startswith("ARMED"):
            st.warning(
                f"**CYCLE STATE: {state}** (Quant Structural {v41['structural']}/51 Armed; Execution {v41['execution']}/20). "
                f"Macro regime stays Bearish/Distribution—hold T-Bills and wait for tactical bounce rejection below resistance."
            )
        else:
            st.info(f"**CYCLE STATE: {state}.** Quant structural fragility below Armed Zone (<38/51).")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("v4.2 Quant Composite", f"{v41['total']} / 71", f"Struct {v41['structural']}/51 | Exec {v41['execution']}/20")
        k2.metric("Phase 2 VIX Climax", f"{vc['count']} / 4 Pillars", f"VIX: {fmt_val(live['vix'])}")
        k3.metric("v3.3 Bottom Model", f"{bot['count']} / 4 Pillars", "0/4 = Do Not Catch Knife")
        k4.metric("SPX / QQQ vs. 200d", fmt_val(live["spx"], "{:,.1f}"), f"QQQ<50d: {live['epi_below_50']} | <200d: {live['epi_below_200']}")
        k5.metric(
            "BB / HY OAS (3Y %ile)",
            f"{fmt_val(live['bb_bps'], '{:.0f}')} / {fmt_val(live['hy_bps'], '{:.0f}')} bps",
            f"BB {fmt_val(live['bb_pctile'], '{:.0f}', '%')} | HY {fmt_val(live['hy_pctile'], '{:.0f}', '%')}",
        )

        g_col, iv_col = st.columns([1.45, 1])
        with g_col:
            st.plotly_chart(plot_v41_gauges(v41), use_container_width=True)
        with iv_col:
            st.subheader("Tactical Options IV Execution Matrix")
            vix_now = live["vix"]
            if vix_now is None:
                st.info("Live VIX unavailable.")
            elif vix_now >= 45:
                st.error(f"**VIX {vix_now:.2f} (>=45): Climax Zone.** Close 50% long puts; trail rest. Stage 3-tranche 30–60 DTE 15–25Δ CSPs / SPX spreads + buy GDX.")
            elif vix_now > 30:
                st.warning(f"**VIX {vix_now:.2f} (>30): Elevated Vol.** NEVER buy outright puts here (anti-hole rule). Wait for vol compression toward 17–24.")
            elif vix_now >= 20:
                st.info(f"**VIX {vix_now:.2f} (20–30): Spread / Diagonal Zone.** Use vertical put debit spreads or put calendars (long May/Jun '27 financed by front-month puts) on low-IV 2nd derivatives (`ETN`, cooling).")
            else:
                st.success(f"**VIX {vix_now:.2f} (<20): Cheap Vega Zone.** Optimal convexity for 150–180 DTE outright puts or wide debit spreads *once tactical bounce rejects resistance*.")

            if v41["anti_blowoff_active"]:
                st.error(f"**Anti-Blow-Off Stand-Down:** 10d Spot-Vol Corr = {live['spot_vol_corr']:+.2f} with VIX >= 18.")
            st.caption(
                f"**Reset Gate:** SPX 5d > 50-DMA (`{'YES' if live['spx_5d_above_50'] else 'NO'}`) • "
                f"BIZD > 50-DMA (`{'YES' if live['bizd_above_50'] else 'NO'}`) • "
                f"Epicenter QQQ < 50-DMA (`{'YES' if live['epi_below_50'] else 'NO'}`)"
            )

        # --- TRIGGER WATCH LIST ---
        st.divider()
        render_trigger_watchlist(res)

        # --- AUTOMATED PILLAR 1 HYPERSCALER CASH-FLOW TRACKER ---
        st.divider()
        st.subheader("Pillar 1 Automated Hyperscaler Cash-Flow Tracker (MSFT, GOOGL, AMZN, META, ORCL)")
        if hyperscalers["loaded"] and not hyperscalers["agg_df"].empty:
            lc = hyperscalers["latest_complete"]
            hp1, hp2, hp3, hp4 = st.columns(4)
            hp1.metric("Latest Complete Quarter", f"{lc['Cal_Quarter']} ({int(lc['Peers_Reported'])}/5 Peers)", f"Period End: {lc['Max_Period_End'].strftime('%Y-%m-%d')}")
            hp2.metric("Aggregate CapEx / OCF", f"{lc['CapEx_OCF_Pct']:.1f}%", "Stopwatch 1 >= 50% (+7 pts)")
            hp3.metric("Aggregate Quarterly FCF", f"${lc['FCF_B']:+.1f}B", f"OCF ${lc['OCF_B']:.1f}B vs CapEx ${lc['CapEx_B']:.1f}B")
            hp4.metric("FCF-Negative Hyperscalers", f"{int(lc['Neg_FCF_Count'])} / {int(lc['Peers_Reported'])}", "Stopwatch 2: Agg<0 or >=3 Neg (+8 pts)")

            p1_c1, p1_c2 = st.columns([1.35, 1])
            with p1_c1:
                st.plotly_chart(plot_hyperscaler_cashflows(hyperscalers["agg_df"]), use_container_width=True)
            with p1_c2:
                st.markdown("**Per-Company Latest Quarter & TTM Cash Flow ($B)**")
                st.dataframe(hyperscalers["company_df"], use_container_width=True, hide_index=True)
                incomplete_qtrs = hyperscalers["agg_df"][~hyperscalers["agg_df"]["Complete_Quarter"]]
                if not incomplete_qtrs.empty:
                    q_list = ", ".join(f"{r['Cal_Quarter']} ({int(r['Peers_Reported'])}/5)" for _, r in incomplete_qtrs.iterrows())
                    st.caption(f"Excluded partial quarters from aggregate score: {q_list} (e.g., ORCL's offset fiscal calendar).")
        else:
            st.warning("Unable to fetch live quarterly cash-flow statements from Yahoo Finance right now. Using manual/schedule fallback in Pillar 1.")

        # --- SIGNAL STRENGTH HISTORY OVER TIME ---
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
        hist_df = compute_signal_history(closes, fred, cboe, hyperscalers, use_fundamental_schedule=use_sched)
        with h_col3:
            if not hist_df.empty:
                st.download_button(
                    "Export History CSV",
                    data=hist_df.to_csv().encode("utf-8"),
                    file_name="capex_v42_signal_history.csv",
                    mime="text/csv",
                    key="capex_hist_csv",
                    use_container_width=True,
                )

        if not hist_df.empty:
            st.caption(
                "Split Monopoly Stopwatch (7 pts CapEx>50% OCF + 8 pts FCF<0 w/ 45d filing lag) + Epicenter QQQ<50-DMA AND gate + "
                "3Y relative credit percentiles. Red bands mark active Bust Regimes (Quant Structural >= 38/51 AND Execution >= 14/20)."
            )
            st.plotly_chart(plot_signal_history(hist_df, lookback_days), use_container_width=True)
        else:
            st.info("Insufficient price history to plot signal timeline.")

        # --- BREAKDOWN TABLES ---
        st.divider()
        sc1, sc2 = st.columns(2)
        with sc1:
            st.subheader("v4.2 Peak Timing Breakdown")
            v41_df = pd.DataFrame(
                [
                    {"Pillar": "1. Automated CapEx/FCF (Quant)", "Score": f"{v41['p1']} / 15", "Live Reading / Input": live["p1_source"]},
                    {"Pillar": "2. Upstream Canaries & Margin Breadth (Quant)", "Score": f"{v41['p2']} / 20", "Live Reading / Input": f"{live['canaries_broken']}/4 Asian/EU Canaries broken | RSP/SPY Div: {live['rsp_spy_div_60d'] or manual_inputs['force_breadth_div']}"},
                    {"Pillar": "4. Scale-Invariant Credit & Real Rates (Quant)", "Score": f"{v41['p4']} / 16", "Live Reading / Input": f"10Y Real: {fmt_val(live['tips10'], '{:.2f}', '%')} | BB {fmt_val(live['bb_pctile'], '{:.0f}', '%ile')} | HY {fmt_val(live['hy_pctile'], '{:.0f}', '%ile')} | BIZD<50d: {not live['bizd_above_50']}"},
                    {"Pillar": "5A. Execution: SPX + Epicenter AND Break", "Score": f"{v41['p5_trend']} / 8", "Live Reading / Input": f"SPX: {fmt_val(live['spx'], '{:,.0f}')} (50d: {fmt_val(live['spx_50'], '{:,.0f}')}) | QQQ<50d: {live['epi_below_50']} | QQQ<200d: {live['epi_below_200']}"},
                    {"Pillar": "5B. Execution: Failed Right Shoulder", "Score": f"{v41['p5_right_shoulder']} / 6", "Live Reading / Input": f"SPX < 20-DMA ({fmt_val(live['spx_20'], '{:,.0f}')}) & QQQ < 50-DMA | Auto/Override"},
                    {"Pillar": "5C. Execution: Correlation Confirm", "Score": f"{v41['p5_corr']} / 6", "Live Reading / Input": f"COR1M: {cor1m:.1f} (>=25) | DSPX Peaking: {dspx_peaking} | Skew: {skew_pctile}th %ile"},
                    {"Pillar": "Qualitative Conviction Overlay (Decoupled)", "Score": f"{v41['qual_overlay']} / 29", "Live Reading / Input": f"Val>=90%: {manual_inputs['top_decile_val']} | P3 Shadow: {v41['p3']}/15 | Priv Credit: {manual_inputs['priv_credit_gates_par']}"},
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
                    {"Model": "v3.3 Bottom P2", "Criterion": "Path A (CapEx -30%) OR Path B (GPU -50%) OR Path C (Accord 2.0)", "Status": "PASS" if bot["p2"] else "WAIT", "Live": f"Path A/B: {bot['p2_ab']} | Path C: {bot['p2_c']}"},
                    {"Model": "v3.3 Bottom P3", "Criterion": "Sector Wt -35% + RSP/SPY 63d High + Val/EPS Floor", "Status": "PASS" if bot["p3"] else "WAIT", "Live": f"RSP/SPY 63d High: {live['rsp_spy_63d_high']}"},
                    {"Model": "v3.3 Bottom P4", "Criterion": "Relative HY -12% Off >=85%ile Peak + BIZD > 50d + Bull Steep", "Status": "PASS" if bot["p4"] else "WAIT", "Live": f"BIZD>50d: {live['bizd_above_50']} | Bull Steep: {live['curve_bull_steepening']}"},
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
                    "Active Trigger": "v4.2 Quant Structural >= 38/51 AND Pillar 5 >= 14/20 (Epicenter QQQ < 50-DMA required)",
                    "Core Positioning": "3M T-Bills (SGOV/BIL) while hikes priced -> 2Y Notes (SHY/VGSH) on pause. Ban unhedged TLT/ZROZ. Buy 150–180 DTE 2nd-derivative put spreads (ETN, cooling) on low-IV bounce rejections.",
                },
                {
                    "Phase": "Act II: Vol Crush & Final Grind (VIX Peak -> Equity Trough)",
                    "Active Trigger": "Phase 2 VIX Climax (VIX >= 45, VIX9D/VIX > 1.15, COR1M > 70, VVIX lower high)",
                    "Core Positioning": "Close 50% long puts at climax, trail rest. Buy Gold & Gold Miners (GDX). Stage 3-tranche 30–60 DTE 15–25Δ Cash-Secured Puts / SPX Put Spreads / Jade Lizards (100% T-Bill collateralized).",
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
- **Objective Pillar 1 Precision:** Backtesting 1996–2023 proved market technicals alone hit 89%–100% on non-crash shakeouts (1998, Q4 2018). Automating Big-5 hyperscaler `CapEx/OCF` & `FCF` from quarterly statements removes subjectivity from the engine's decisive filter.
- **Epicenter-Must-Break Invariant (`AND`, Not `OR`):** Requiring the bubble leader (`QQQ < 50-DMA`) to break alongside broad indices prevents premature triggers during unbroken melt-ups (e.g., Sept 1999).
- **Scale-Invariant Relative Stress:** Credit widening/narrowing uses rolling multi-year percentiles instead of fixed 2008-era basis-point walls so triggers travel cleanly across regimes.
- **Pseudo-Replication Control:** 22 of the original 41 cases (54%) stem from 3 synchronized global shocks (1997 Asia, 2000 Dot-Com, 2008 GFC). Evaluate statistical confidence across **17 independent macro clusters**.
- **Closed-Loop Deactivation:** Structural fragility steps down automatically when aggregate `CapEx/OCF` heals (`Path A`), valuations clear (`Path B`), or sovereign liquidity turns real rates negative (`Path C`).
                """
            )


# ---------------------------------------------------------------------------
# 8. STANDALONE EXECUTION ENTRYPOINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        st.set_page_config(
            page_title="Global Capex Bust Cycle Framework (v4.2 / v3.3)",
            layout="wide",
            initial_sidebar_state="collapsed",
        )
    except Exception:
        pass
    render_capex_cycle_tab()
