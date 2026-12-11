from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import streamlit as st

FRED_SERIES = [
    # Shared by both apps
    "BAMLH0A0HYM2", "DFII10", "DGS10", "DGS2", "T10Y2Y",
    # Capitulation Engine
    "DFF", "WALCL", "WTREGEN", "RRPONTSYD", "GVZCLS",
    # Capex Cycle Framework
    "BAMLH0A1HYBB", "BAMLH0A3HYC", "SOFR", "IORB",
]

def _to_naive_daily(idx):
    s = pd.Series(idx).astype(str).str.slice(0, 10)
    return pd.DatetimeIndex(pd.to_datetime(s, format="%Y-%m-%d", errors="coerce"))

def _fetch_single_fred(series_id: str):
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
        s = pd.to_numeric(s, errors="coerce").dropna()
        s.index = _to_naive_daily(s.index)
        s = s[s.index.notna()]
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s.name = series_id
        return series_id, s
    except Exception:
        return series_id, pd.Series(dtype=float, name=series_id)

@st.cache_data(ttl=14400, show_spinner=False)
def load_all_fred(_cache_v=6) -> dict[str, pd.Series]:
    with ThreadPoolExecutor(max_workers=len(FRED_SERIES)) as ex:
        return dict(ex.map(_fetch_single_fred, FRED_SERIES))
