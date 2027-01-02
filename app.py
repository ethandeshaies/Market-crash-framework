import streamlit as st

st.set_page_config(page_title="Macro & Capex Cycle Suite", layout="wide")

pg = st.navigation([
    st.Page("pages/1_macro_engine.py", title="Macro Cycle & Capitulation", icon="📉", default=True),
    st.Page("pages/2_capex_cycle.py", title="Global Capex Bust (v4.1 / v3.3)", icon="🏗️"),
    st.Page("pages/historical_backtests.py", title="Historical Capex Backtests", icon="📚"),
    st.Page("pages/3_bond_exit_radar.py", title="Long-Bond Exit Radar", icon="🛡️"),
    st.Page("pages/gold_engine.py", title="Gold Engine", icon="🪙"),
    st.Page("pages/epicenter_index_comp.py", title="Epicenter vs. Index Comparisons", icon="⚖️"),
    st.Page("pages/breadth_thrust_tab.py", title="Breadth Thrusts", icon="🚀"),
    st.Page("pages/sector_rotation_tab.py", title="Sector & Asset Rotation", icon="🔄"),
    st.Page("pages/portfolio_engine_tab.py", title="50/20/30 Portfolio Engine", icon="💼"),
    st.Page("pages/historical_engine_backtest.py", title="Historical Engine Backtest", icon="🕓"),
    st.Page("pages/demotab.py", title="Crash Specific Portfolios", icon="📈"),
    st.Page("pages/fullstack.py", title="Full Stack Audit", icon="✔"),
    st.Page("pages/liquidity.py", title="Liquidity Demo", icon="✔"),
])
pg.run()
