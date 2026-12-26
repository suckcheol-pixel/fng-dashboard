"""
Fear & Greed + EMA20 + Oscillator 대시보드 (S&P500 / NASDAQ / KOSPI / KOSDAQ)

설치:  pip install -U streamlit yfinance plotly pandas requests
실행:  streamlit run fng_dashboard.py
"""
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

MARKETS = {"S&P500": "^GSPC", "NASDAQ": "^IXIC", "KOSPI": "^KS11", "KOSDAQ": "^KQ11"}
US = {"S&P500", "NASDAQ"}


@st.cache_data(ttl=60)
def load_price(ticker):
    df = yf.Ticker(ticker).history(period="4y", interval="1d")
    if df.empty:
        raise ValueError("야후에서 데이터를 받지 못했습니다")
    df.index = df.index.tz_localize(None).normalize()
    return df["Close"].dropna()


@st.cache_data(ttl=300)
def load_cnn():
    """CNN Fear & Greed (비공식 엔드포인트, 최근 약 1년)"""
    start = (date.today() - timedelta(days=365)).isoformat()
    url = f"https://production.dataviz.cnn.io/index/fearandgreed/graphdata/{start}"
    r = requests.get(url, timeout=10, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120 Safari/537.36",
        "Referer": "https://edition.cnn.com/",
    })
    r.raise_for_status()
    d = pd.DataFrame(r.json()["fear_and_greed_historical"]["data"])
    s = pd.Series(d["y"].values, index=pd.to_datetime(d["x"], unit="ms").dt.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def price_fng(close):
    """가격 기반 자체 F&G (0~100): 모멘텀, RSI, 52주 위치, 변동성의 평균"""
    def rank(x):
        return x.rolling(252, min_periods=120).rank(pct=True) * 100

    momentum = rank(close / close.rolling(125).mean() - 1)

    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 * up / (up + down)

    high, low = close.rolling(252).max(), close.rolling(252).min()
    position = (close - low) / (high - low) * 100

    volatility = 100 - rank(close.pct_change().rolling(20).std())

    parts = pd.concat([momentum, rsi, position, volatility], axis=1)
    return parts.mean(axis=1, skipna=False)


def build(name, months, use_cnn):
    close = load_price(MARKETS[name])
    source, fng = "자체 계산", None
    if use_cnn and name in US:
        try:
            cnn = load_cnn()
            fng = cnn.reindex(close.index.union(cnn.index)).ffill().reindex(close.index)
            source = "CNN"
        except Exception:
            source = "자체 계산 (CNN 연결 실패)"
    if fng is None:
        fng = price_fng(close)

    df = pd.DataFrame({"price": close, "fng": fng})
    df["ema20"] = df["fng"].ewm(span=20, adjust=False).mean()
    # 오실레이터: F&G의 MACD(12,26,9) 히스토그램 / 100 (추정 산식)
    macd = (df["fng"].ewm(span=12, adjust=False).mean()
            - df["fng"].ewm(span=26, adjust=False).mean())
    df["osc"] = (macd - macd.ewm(span=9, adjust=False).mean()) / 100
    # 최근 120거래일의 최저=0, 최고=100 으로 변환
    roll = df["osc"].rolling(120, min_periods=20)
    df["osc"] = (df["osc"] - roll.min()) / (roll.max() - roll.min()) * 100
    df = df[df.index >= df.index.max() - pd.DateOffset(months=months)]
    return df.dropna(subset=["fng"]), source


def chart(name, df):
    last = df.iloc[-1]
    fig = go.Figure()
    lines = [
        ("Fear & Greed Index", "fng", "y", "#e31a1c", 2.8),
        ("F&G EMA20", "ema20", "y", "#c8641e", 2),
        ("Fear & Greed Oscillator", "osc", "y3", "#9b1fc9", 1.8),
        (name, "price", "y2", "#555555", 4),
    ]
    for label, col, axis, color, width in lines:
        fig.add_scatter(x=df.index, y=df[col], name=label, yaxis=axis,
                        line=dict(color=color, width=width),
                        yhoverformat=",.2f" if col == "price" else ".1f",
                        hoverlabel=dict(namelength=-1))

    frame = dict(showline=True, linecolor="#333", zeroline=False)
    fig.update_layout(
        height=700, hovermode="x unified",
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#222"),
        title=dict(x=0.45, xanchor="center", text=(
            f"{name} - Fear & Greed Index + EMA20 + Oscillator<br>"
            f"Fear & Greed {last.fng:.1f} | EMA20 {last.ema20:.1f} | "
            f"Oscillator {last.osc:.1f}")),
        margin=dict(l=70, r=80, t=140, b=80),
        legend=dict(x=0, y=1.02, yanchor="bottom", orientation="h", entrywidth=190,
                    entrywidthmode="pixels", bordercolor="#ccc", borderwidth=1,
                    bgcolor="rgba(255,255,255,0.8)"),
        xaxis=dict(domain=[0, 0.88], title="Date", tickformat="%Y-%m",
                   dtick="M1", mirror=True, hoverformat="%Y-%m-%d", automargin=True, **frame),
        yaxis=dict(range=[-4, 104], tick0=0, automargin=True, dtick=20, gridcolor="#ddd",
                   title=dict(text="Fear & Greed Index", font=dict(color="#e31a1c")),
                   **frame),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, title=name, **frame),
        yaxis3=dict(overlaying="y", side="right", anchor="free", position=0.96,
                    showgrid=False, range=[-4, 104], tick0=0, dtick=20, tickformat=".0f", automargin=True,
                    title=dict(text="Oscillator (0~100)", font=dict(color="#9b1fc9")),
                    **frame),
    )
    return fig


st.set_page_config(page_title="Fear & Greed Dashboard", layout="wide")
ua = st.context.headers.get("User-Agent", "")
is_mobile = st.sidebar.toggle("모바일 보기", value=any(k in ua for k in ("Mobile", "Android", "iPhone")))
if is_mobile:
    st.markdown("#### Fear & Greed 대시보드")
else:
    st.title("Fear & Greed + EMA20 + Oscillator")

months = st.sidebar.radio("기간", [3, 6, 12], index=1, format_func=lambda m: f"{m}개월")
use_cnn = st.sidebar.checkbox("미국 지수는 CNN F&G 사용", value=True)


sell_line = st.sidebar.slider("과매수 기준 (F&G·오실레이터 둘 다 이상)", 50, 90, 60)
buy_line = st.sidebar.slider("과매도 기준", 5, 40, 20)


def add_signals(fig, df):
    f = (df["fng"] + df["osc"]) / 2  # F&G와 오실레이터의 평균
    # 과매수(빨강) / 과매도(초록) 기간 배경
    for mask, color in [((df["fng"] >= sell_line) & (df["osc"] >= sell_line), "red"), (f <= buy_line, "green")]:
        groups = (mask != mask.shift()).cumsum()
        for _, part in f[mask].groupby(groups[mask]):
            fig.add_vrect(x0=part.index[0] - pd.Timedelta(hours=12),
                          x1=part.index[-1] + pd.Timedelta(hours=12),
                          fillcolor=color, opacity=0.1, line_width=0, layer="below")
    for level, color in [(sell_line, "red"), (buy_line, "green")]:
        fig.add_shape(type="line", xref="x domain", x0=0, x1=1, yref="y", y0=level,
                      y1=level, line=dict(color=color, width=1, dash="dash"))
    return fig


def mobilize(fig, name, df):
    last = df.iloc[-1]
    fig.update_layout(
        height=480, font=dict(size=11), dragmode=False,
        margin=dict(l=28, r=44, t=60, b=90),
        title=dict(x=0.5, xanchor="center", font=dict(size=14), text=(
            f"{name}<br><sup>F&G {last.fng:.1f} | EMA20 {last.ema20:.1f} | "
            f"Osc {last.osc:.1f}</sup>")),
        legend=dict(x=0, y=-0.1, yanchor="top", entrywidth=0.5,
                    entrywidthmode="fraction", borderwidth=0),
        xaxis=dict(domain=[0, 1], title=None, tickformat="%y.%m", nticks=5,
                   dtick=None, fixedrange=True),
        yaxis=dict(title=None, fixedrange=True),
        yaxis2=dict(title=None, fixedrange=True, nticks=5),
        yaxis3=dict(visible=False, fixedrange=True),  # 왼쪽 0~100 눈금과 같음
    )
    fig.update_traces(line_width=1.5)
    fig.update_traces(line_width=2.8, selector=dict(name=name))
    return fig


@st.fragment(run_every=60)
def dashboard():
    st.caption(f"마지막 갱신 {datetime.now():%Y-%m-%d %H:%M:%S} · 60초마다 자동 갱신")
    for name in MARKETS:
        try:
            df, source = build(name, months, use_cnn)
            st.caption(f"F&G 출처: {source} · 최근 일자 {df.index[-1]:%Y-%m-%d}")
            now = (df["fng"].iloc[-1] + df["osc"].iloc[-1]) / 2
            state = "과매수" if min(df["fng"].iloc[-1], df["osc"].iloc[-1]) >= sell_line else "과매도" if now <= buy_line else "중립"
            st.markdown(f"**{name} 현재 상태: {state} (합산 평균 {now:.1f})**")
            fig = add_signals(chart(name, df), df)
            if is_mobile:
                fig = mobilize(fig, name, df)
            st.plotly_chart(fig, config={"displayModeBar": not is_mobile}, width="stretch", key=name, theme=None)
        except Exception as e:
            st.error(f"{name}: {e}")


dashboard()
