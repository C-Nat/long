from datetime import datetime
import pytz
import streamlit as st
import pandas as pd
import yfinance as yf
import time

# ==========================================
# 1. FOUNDATION & CONFIGURATION
# ==========================================
st.set_page_config(layout="wide", page_title="Ad Astra: Multi-Universe Dashboard", page_icon="🚀")
# ==========================================
# VERSION CONTROL & TIMESTAMP
# ==========================================
VERSION = "8.0 (Strategic + Fundamental )"
LAST_UPDATED = datetime.now(pytz.timezone('US/Eastern')).strftime("%Y-%m-%d %H:%M:%S EST")

col1, col2 = st.columns([1, 1])
with col1:
    st.markdown(f"**System Version:** `{VERSION}`")
with col2:
    st.markdown(f"**Data Pulse:** `{LAST_UPDATED}`")
st.divider()

MY_WATCHLISTS = {
    "Semiconductors": ["NVDA", "AMD", "TSM", "ARM", "MU", "AVGO", "ASML","AMAT", "ALAB","STX","INTC","LRCX"],
    "AI & Cloud": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "PLTR", "ORCL","CRWV","IREN","NBIS","DELL","SNDK","APLD"],
    "SPACE": ["RKLB", "ASTS", "ONDS","UMAC","LUNR"],
    "OPTICS": ["LITE","COHR","GLW", "MRVL","CRDO","AAOI","POET"],
    "ENERGY": ["VST", "BE", "CEG", "OKLO","CLS","UUUU","GEV"],
    "CYBER": ["CRWD","ZS","PANW"],
    "EVTOLs": ["ACHR","JOBY"],
    "ROBOT": ["OUST","NOK","BB","STI","STM","ADI","TER"],
    "CRYPTO":["HOOD","CRCL","COIN"],
    "SPECULATIVE": ["ROKU","IONQ", "DUOL", "SMCI", "SOFI", "SOUN","KOPN","SLS","RDDT","AXTI","CRCL","UCTT","LWLG","AMPX","NVTS","TMC","CRML"]
}
TOP_20_SP500 = ["NVDA", "AAPL", "GOOGL", "MSFT", "AMZN", "TSM", "AVGO", "META", "TSLA", "WMT", "BRK-B", "LLY", "JPM", "XOM", "V", "MA", "COST", "PG", "HD", "JNJ"]

# ==========================================
# 2. DATA & ENGINE FUNCTIONS
# ==========================================

@st.cache_data(ttl=3600)
def get_sector_data():
    # Added 'SPY' to the list to act as the Baseline
    sectors = {
        'SPY': 'S&P 500', 
        'XLK':'Tech', 'XLC':'Comm', 'XLY':'Disc', 'XLV':'Health', 
        'XLF':'Fin', 'XLI':'Ind', 'XLE':'Energy', 'XLB':'Mat', 
        'XLRE':'RE', 'XLU':'Util', 'XLP':'Staple'
    }
    try:
        data = yf.download(list(sectors.keys()), period="1y", progress=False)['Close']
        if data.empty: return pd.DataFrame()
        
        m1 = data.pct_change(21).iloc[-1] # 1 Month performance
        m3 = data.pct_change(63).iloc[-1] # 3 Month performance
        
        # Get SPY's 1-month performance specifically to compare
        spy_m1 = m1['SPY']
        
        health_df = pd.DataFrame({
            "Sector": [sectors.get(t, t) for t in m1.index],
            "1M %": (m1 * 100).round(1),
            "vs S&P": ((m1 - spy_m1) * 100).round(1), # Shows if sector is beating the market
            "Trend": (m1 - m3).round(2)
        })
        
        def assign_status(row):
            # If beating SPY and Trend is positive = Leader
            if row['vs S&P'] > 0 and row['Trend'] > 0: return "🚀 Leading Market"
            # If Trend is negative = Fading
            if row['Trend'] < -1.5: return "⚠️ Fading"
            return "💎 Stable"
            
        health_df["Status"] = health_df.apply(assign_status, axis=1)
        
        # Move S&P 500 to the top and sort others by performance
        return health_df.sort_values("1M %", ascending=False)
    except Exception: return pd.DataFrame()


def get_macd(series):
    exp1 = series.ewm(span=12, adjust=False).mean()
    exp2 = series.ewm(span=26, adjust=False).mean()
    line = exp1 - exp2
    signal = line.ewm(span=9, adjust=False).mean()
    return line, signal

def optimize_foundations(df):
    """
    TRAINING PHASE: Checks the last 6 months (125 days) to see which EMA 
    acted as a more reliable structural floor.
    """
    # Calculate potential 'bedrocks'
    e8 = df['close'].ewm(span=8, adjust=False).mean()
    e15 = df['close'].ewm(span=15, adjust=False).mean()
    
    # Count 'Violations' (Price closing below the floor)
    # A 'stable' bedrock has fewer messy breaks
    v8 = (df['close'] < e8).sum()
    v15 = (df['close'] < e15).sum()
    
    if v8 <= v15:
        return 8, "Tight (Stable)"
    else:
        return 15, "Wide (Volatile)"
    
def analyze_stock(symbol):
    try:
        # 1. DATA ACQUISITION
        df = yf.download(symbol, period="2y", interval="1d", progress=False, timeout=10)
        if df.empty or len(df) < 50: return None
        df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]

        # 2. TRAINING PHASE (Optimization)
        training_slice = df.iloc[-125:]
        best_ema_period, foundation_type = optimize_foundations(training_slice)

        ticker = yf.Ticker(symbol)
        try:
            live_price = ticker.fast_info['last_price']
            price = live_price if (live_price and live_price > 0) else float(df['close'].iloc[-1])
        except:
            price = float(df['close'].iloc[-1])

 
        # 3. TECHNICAL INDICATORS
        # MACD & RSI
        d_line, d_sig = get_macd(df['close'])
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['rsi_raw'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
        rsi_val = float(df['rsi_raw'].rolling(3).mean().iloc[-1])
        
        df['ema8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['ema15'] = df['close'].ewm(span=15, adjust=False).mean()
        df['opt_ema'] = df['close'].ewm(span=best_ema_period, adjust=False).mean()
        
        # Weekly MA20 (Structural Bedrock)
        df_w = df['close'].resample('W').last().to_frame()
        df_w['wma20'] = df_w['close'].rolling(20).mean()
        wma20_price = df_w['wma20'].iloc[-1]
     
        # 4. PATTERN ENGINE (The "How it's moving")
        avg_vol = df['volume'].rolling(20).mean().iloc[-1]
        vol_dry_up = df['volume'].iloc[-1] < (avg_vol * 0.8)
        is_engulfing = (df['close'].iloc[-1] > df['open'].iloc[-2]) and \
                       (df['open'].iloc[-1] < df['close'].iloc[-2]) and \
                       (df['close'].iloc[-2] < df['open'].iloc[-2])

        # 5. RISK MANAGEMENT (Stop Loss)
        stop_loss = df['opt_ema'].iloc[-1] * 0.97
        above_wma20 = price > wma20_price
        macd_curling_up = d_line.iloc[-1] > d_line.iloc[-2]
        d_bull = d_line.iloc[-1] > d_sig.iloc[-1]
        
        buf = 0.020 if best_ema_period == 8 else 0.035
        retest = "None"
        if abs(price - df['opt_ema'].iloc[-1])/price < buf:
            retest = f"🎯 EMA {best_ema_period}"

        # 6. ACTION LOGIC
        action = "👀 WAIT"
        reason = "Neutral"
        pattern_msg = "Neutral"
        
        if vol_dry_up and price < df['close'].iloc[-2]: 
            pattern_msg = "📉 Vol Dry-Up"
        elif is_engulfing: 
            pattern_msg = "🔥 Bullish Engulfing"

        if not above_wma20:
            if d_bull or (macd_curling_up and is_engulfing): 
                action = "🏹 RECOVERY"
                reason = "Trend Turning"
            else: 
                action = "🚫 AVOID"
                reason = "Bear Market"
        else:
            if d_bull:
                if retest != "None" and (vol_dry_up or is_engulfing or macd_curling_up):
                    action = "💎 PRO BUY"
                    reason = "Confluence Support"
                else: 
                    action = "💎 HOLD"
            elif macd_curling_up:
                action = "🎣 EARLY ENTRY"
                reason = "Momentum Shift"

        # 7. FUNDAMENTAL OVERLAY (The "Safety Check")
        ticker = yf.Ticker(symbol)
        info = ticker.info
        pe_ratio = info.get('trailingPE', 0)
        profit_margin = (info.get('profitMargins', 0) or 0) * 100

        # FINAL OVERRIDES
        if action in ["💎 HOLD", "💎 PRO BUY"] and rsi_val > 75:
            action = "💰 TRIM"
            reason = "Overbought Take Profit"
        elif profit_margin < 0 and symbol not in ["RKLB", "ASTS", "OKLO"]:
            action = "⚠️ RISK"
            reason = "Unprofitable / Dilution Risk"

        return {
            "Symbol": symbol, 
            "Action": action, 
            "Scan Time": datetime.now().strftime("%H:%M"),
            "Pattern": pattern_msg,
            "Price": f"${price:.2f}",
            "P/E": f"{pe_ratio:.1f}" if pe_ratio else "N/A",
            "Margin": f"{profit_margin:.1f}%",
            "Stop Loss": f"${stop_loss:.2f}",
            "W-MA20": f"${wma20_price:.2f}",
            "Volatility": foundation_type,
            "RSI": f"{rsi_val:.1f}",
            "Reason": reason,
            "Zacks": f"https://www.zacks.com/stock/quote/{symbol}"
        }
    except Exception as e:
        return None

# ==========================================
# 3. USER INTERFACE
# ==========================================
st.title("🚀 Ad Astra Dashboard")

with st.sidebar:
    
    st.header("Market Sentiment (Enhanced)")
   # 1. Volatility Factor
    vix_hist = yf.Ticker("^VIX").history(period="5d")
    vix = vix_hist['Close'].iloc[-1]
    vix_delta = vix - vix_hist['Close'].iloc[-2] # Is fear rising?

    # 2. Momentum Factor
    spy = yf.Ticker("SPY").history(period="1y")
    spy_price = spy['Close'].iloc[-1]
    spy_ma125 = spy['Close'].rolling(125).mean().iloc[-1]
    momentum_score = (spy_price / spy_ma125) - 1

    # 3. Enhanced Logic
    if momentum_score > 0.08 and vix < 14:
        st.error("🔥 SENTIMENT: EXTREME GREED")
        st.caption("Structural risk is high. **STRICT DISCIPLINED MODE ONLY.**")
    elif vix_delta > 1.5:
        st.warning("⚠️ SENTIMENT: TURBULENT")
        st.caption("Fear is spiking. High-Beta may trigger false recoveries.")
    elif momentum_score > 0 and vix < 21:
        st.warning("🤑 SENTIMENT: GREED / STABLE")
        st.caption("Standard trend following. **USE DISCIPLINED MODE.**")
    else:
        st.success("🌤️ SENTIMENT: NEUTRAL / FEAR")
        st.caption("Opportunity zone. **HIGH-BETA ENABLED.**")
    st.divider()
    st.header("Sector Health Pulse")
    sector_df = get_sector_data()
    
    if not sector_df.empty:
    # Highlight SPY in the table
        st.subheader("Relative Strength (vs SPY)")
        st.dataframe(
        sector_df[["Sector", "1M %", "vs S&P", "Status"]],
        hide_index=True,
        use_container_width=True
        )
        
    st.divider()
    st.header("Hardware Health")
    hw_t = {'SMH': 'Semis', 'SOXX': 'Devices', 'XSD': 'Equal-Wt'}
    hw_d = yf.download(list(hw_t.keys()), period="6mo", progress=False)
    if isinstance(hw_d.columns, pd.MultiIndex):
        hw_d = hw_d['Close']
    else:
        hw_d = hw_d[['Close']]
    hw_p = (hw_d.pct_change(21).iloc[-1] * 100).round(1)
    st.table(pd.DataFrame({"Group": hw_t.values(), "1M %": hw_p.values}))

    st.header("Software Health")
    sw_t = {'IGV': 'Big Tech SW', 'SKYY': 'Cloud', 'HACK': 'Cyber'}
    sw_d = yf.download(list(sw_t.keys()), period="6mo", progress=False)
    if isinstance(sw_d.columns, pd.MultiIndex):
        sw_d = sw_d['Close']
    else:
        sw_d = sw_d[['Close']]
    sw_p = (sw_d.pct_change(21).iloc[-1] * 100).round(1)
    st.table(pd.DataFrame({"Group": sw_t.values(), "1M %": sw_p.values}))

# --- MAIN SCANNER ---
def color_rows(row):
    c = ''
    if 'PRO BUY' in str(row['Action']): c = 'background-color: #004d00'
    elif 'RECOVERY' in str(row['Action']): c = 'background-color: #4d3300'
    elif 'HOLD' in str(row['Action']): c = 'background-color: #006666'
    elif 'AVOID' in str(row['Action']): c = 'background-color: #4d0000'
    return [c] * len(row)

if st.button("🔍 Execute Multi-Universe Scan"):
    all_t = list(set([t for sub in MY_WATCHLISTS.values() for t in sub] + TOP_20_SP500))
    res_dict = {}
    prog = st.progress(0)
    for i, s in enumerate(all_t):
        r = analyze_stock(s)
        if r: res_dict[s] = r
        prog.progress((i + 1) / len(all_t))
    
    if res_dict:
        final_df = pd.DataFrame(res_dict.values())
        st.dataframe(
            final_df.style.apply(color_rows, axis=1),
            column_config={"Zacks": st.column_config.LinkColumn("Zacks")},
            hide_index=True, 
            use_container_width=True,
            height=1000 # SHOW MORE ROWS AT ONCE
        )