"""
app.py
------
Streamlit web app: "FinSight AI — Equity Research Copilot".

A polished, finance-dashboard front end for the research agent. It reuses the
backend (agent.py, tools.py, prompts.py) and presents results as organized,
card-based sections. The CLI (main.py) is untouched.

Run with:
    streamlit run app.py

Design approach:
  * Reliable numbers (price, financials, news, analyst counts, price history)
    come straight from the tool data -> never misquoted by the model.
  * Narrative prose (snapshot, bull, bear, verdict) is parsed from the
    AI-generated markdown report.

The file is organized as: helpers -> render_* section functions -> main().
"""

import html
import os
import re

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import AgentError, run_research
from report import split_report_sections
from tools import get_price_history

load_dotenv()

PAGE_TITLE = "FinSight AI — Equity Research Copilot"
SUBTITLE = (
    "AI-powered equity research briefs using live market data, financial metrics, "
    "recent news, analyst sentiment, and tool-calling."
)
EXAMPLE_TICKERS = ["AAPL", "MSFT", "NVDA", "JPM", "TSLA"]
PERIODS = {"1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y"}
NA = "N/A"
esc = html.escape

_CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CAD": "C$", "AUD": "A$"}


# ---------------------------------------------------------------------------
# Caching: the (paid, slow) agent runs at most once per ticker+model; price
# history refreshes every 15 min. API keys are read from the environment inside
# the backend, never passed as arguments, so nothing sensitive is cached.
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def get_research(ticker, model):
    return run_research(ticker, model=model)


@st.cache_data(ttl=900, show_spinner=False)
def get_history(ticker, period):
    return get_price_history(ticker, period)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _val(data, key, default=NA):
    if not isinstance(data, dict):
        return default
    value = data.get(key, default)
    return default if value in (None, "") else value


def _has_error(data):
    return isinstance(data, dict) and "error" in data


def _find_section(sections, key):
    for heading, body in sections.items():
        if key in heading:
            return body.strip()
    return ""


def _sym(currency):
    code = (currency or "USD").upper()
    return _CURRENCY_SYMBOLS.get(code, "$" if code == "USD" else code + " ")


def money(value, currency="USD"):
    """Format a raw number as currency: 312.24 -> '$312.24'."""
    if value in (None, "", NA):
        return NA
    try:
        num = float(value)
    except (TypeError, ValueError):
        return f"{_sym(currency)}{value}"  # already a string like '4.27T'
    return f"{_sym(currency)}{num:,.2f}"


def prefix_money(value, currency="USD"):
    """Prefix an already-abbreviated string: '451.44B' -> '$451.44B'."""
    if value in (None, "", NA):
        return NA
    return f"{_sym(currency)}{value}"


def num(value):
    """Trim long decimals: 35.1805 -> '35.18', 0.80 -> '0.8'."""
    if value in (None, "", NA):
        return NA
    try:
        return f"{float(value):.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(value)


def fmt_volume(value):
    """66605744 -> '66.61M'."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return NA
    for unit in ("", "K", "M", "B"):
        if abs(value) < 1000:
            return f"{value:.0f}{unit}" if unit == "" else f"{value:.2f}{unit}"
        value /= 1000
    return f"{value:.2f}T"


def pct_delta(value):
    """Return the % string for st.metric's delta, or None if not numeric."""
    if not isinstance(value, str) or value == NA:
        return None
    try:
        float(value.replace("%", "").replace("+", ""))
        return value
    except ValueError:
        return None


def _change_class(value):
    if not isinstance(value, str) or value == NA:
        return "neutral"
    return "neg" if value.strip().startswith("-") else "pos"


def _consensus_class(rec):
    text = (rec or "").upper()
    if "BUY" in text or "OUTPERFORM" in text:
        return "pos"
    if "SELL" in text or "UNDERPERFORM" in text:
        return "neg"
    return "neutral"


def _bullets_html(text):
    """Convert markdown bullet lines into a styled <ul>."""
    items = []
    for line in text.splitlines():
        line = line.strip()
        if line[:2] in ("- ", "* "):
            items.append(line[2:].strip())
    if items:
        lis = "".join(f"<li>{esc(i)}</li>" for i in items if i)
        return f"<ul class='case-list'>{lis}</ul>"
    return f"<p class='case-text'>{esc(text)}</p>" if text else ""


def section_title(text, sub=""):
    extra = f"<span class='sec-sub'>{esc(sub)}</span>" if sub else ""
    st.markdown(f"<div class='section-title'>{esc(text)}{extra}</div>", unsafe_allow_html=True)


def env_flags():
    return (
        bool(os.getenv("OPENAI_API_KEY")),
        bool(os.getenv("NEWS_API_KEY")),
        os.getenv("OPENAI_MODEL") or "gpt-4.1-mini",
    )


def _set_ticker(value):
    st.session_state.ticker_input = value


# ---------------------------------------------------------------------------
# Custom CSS — the whole visual design system
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1240px; }

/* HERO */
.hero { padding: 4px 2px 14px; border-bottom: 1px solid #e7ecf3; margin-bottom: 16px; }
.hero-title { font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; color: #0f172a; }
.hero-acc { color: #2563eb; font-weight: 700; }
.hero-sub { color: #5b6573; font-size: 1rem; margin-top: 4px; max-width: 840px; line-height: 1.45; }
.hero-badges { margin-top: 13px; display: flex; gap: 8px; flex-wrap: wrap; }
.badge { display: inline-flex; align-items: center; gap: 7px; background: #fff; border: 1px solid #e3e8f0;
  color: #374151; font-size: .8rem; font-weight: 600; padding: 5px 12px; border-radius: 999px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.badge.subtle { color: #6b7280; background: #f8fafc; }
.bdot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.bdot.blue { background: #2563eb; } .bdot.violet { background: #7c3aed; } .bdot.grey { background: #9aa5b1; }

/* SECTION TITLE */
.section-title { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin: 4px 0 10px;
  display: flex; align-items: center; gap: 10px; }
.section-title:before { content: ""; width: 4px; height: 16px; background: #2563eb; border-radius: 3px; }
.section-title .sec-sub { font-weight: 500; color: #8a93a2; font-size: .85rem; }

/* SUMMARY BAR (dark terminal header) */
.summary { display: flex; justify-content: space-between; align-items: center; gap: 18px; flex-wrap: wrap;
  background: #0f172a; color: #e5e9f0; border-radius: 14px; padding: 16px 22px;
  box-shadow: 0 8px 24px rgba(15,23,42,.18); }
.summary-name { font-size: 1.18rem; font-weight: 700; color: #fff; }
.summary-ticker { font-size: .78rem; color: #94a3b8; letter-spacing: .05em; margin-top: 2px; }
.summary-stats { display: flex; gap: 26px; flex-wrap: wrap; }
.stat { text-align: right; }
.stat-l { font-size: .66rem; text-transform: uppercase; letter-spacing: .09em; color: #8b97a8; }
.stat-v { font-size: 1.05rem; font-weight: 700; color: #f1f5f9; margin-top: 3px; }
.stat-v.small { font-size: .82rem; font-weight: 600; color: #cbd5e1; }
.stat-v.pos { color: #4ade80; } .stat-v.neg { color: #f87171; } .stat-v.neutral { color: #e2e8f0; }

/* METRIC CARDS */
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e7ecf3; border-radius: 12px;
  padding: 14px 16px 12px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
div[data-testid="stMetricLabel"] p { font-size: .78rem; color: #6b7280; font-weight: 600; }
div[data-testid="stMetricValue"] { font-size: 1.35rem; font-weight: 700; color: #0f172a; }

/* NEWS */
.news-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }
.news-card { display: block; background: #fff; border: 1px solid #e7ecf3; border-radius: 12px; padding: 14px 16px;
  text-decoration: none; transition: all .15s ease; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.news-card:hover { border-color: #c7d6f5; box-shadow: 0 8px 18px rgba(37,99,235,.10); transform: translateY(-1px); }
.news-title { font-weight: 700; color: #0f172a; font-size: .95rem; line-height: 1.35; }
.news-meta { color: #8a93a2; font-size: .74rem; margin-top: 6px; text-transform: uppercase; letter-spacing: .03em; }
.news-desc { color: #4b5563; font-size: .86rem; margin-top: 8px; line-height: 1.45; }
.news-link { display: inline-block; margin-top: 10px; color: #2563eb; font-weight: 600; font-size: .8rem; }

/* CASE CARDS */
.case-card { background: #fff; border: 1px solid #e7ecf3; border-radius: 12px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.case-card.bull { border-left: 4px solid #16a34a; }
.case-card.bear { border-left: 4px solid #dc2626; }
.case-title { font-weight: 700; font-size: .95rem; margin-bottom: 8px; }
.case-card.bull .case-title { color: #15803d; }
.case-card.bear .case-title { color: #b91c1c; }
.case-list { margin: 0; padding-left: 18px; }
.case-list li { color: #374151; font-size: .9rem; line-height: 1.5; margin-bottom: 6px; }
.case-text { color: #374151; font-size: .9rem; }

/* VERDICT */
.verdict-card { background: linear-gradient(180deg, #f8fbff, #eef4ff); border: 1px solid #d7e3fb;
  border-left: 4px solid #2563eb; border-radius: 14px; padding: 18px 22px; }
.verdict-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; color: #2563eb; font-weight: 700; }
.verdict-text { color: #0f172a; font-size: 1.02rem; line-height: 1.55; margin-top: 8px; }
.verdict-note { color: #8a93a2; font-size: .78rem; margin-top: 13px; border-top: 1px dashed #cdd9ee; padding-top: 9px; }

/* RELIABILITY CHECKS */
.checks { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; }
.check { display: flex; align-items: center; gap: 9px; background: #fff; border: 1px solid #e7ecf3;
  border-radius: 10px; padding: 10px 13px; font-size: .85rem; font-weight: 600; color: #374151; }
.check .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
.check.ok .dot { background: #16a34a; box-shadow: 0 0 0 3px rgba(22,163,74,.14); }
.check.no .dot { background: #cbd2dc; }
.check .mark { margin-left: auto; font-size: .72rem; font-weight: 700; }
.check.ok .mark { color: #15803d; } .check.no .mark { color: #9aa5b1; }

/* EMPTY STATE */
.empty { text-align: center; padding: 30px 10px 6px; }
.empty-title { font-size: 1.5rem; font-weight: 800; color: #0f172a; }
.empty-sub { color: #6b7280; margin-top: 6px; }
.feat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 20px; }
.feat-card { background: #fff; border: 1px solid #e7ecf3; border-radius: 12px; padding: 16px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.feat-name { font-weight: 700; color: #0f172a; font-size: .95rem; }
.feat-name:before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  background: #2563eb; margin-right: 8px; vertical-align: middle; }
.feat-desc { color: #6b7280; font-size: .84rem; margin-top: 6px; line-height: 1.4; }

/* BUTTONS */
.stButton > button, .stDownloadButton > button { border-radius: 9px; font-weight: 600; transition: all .15s ease; }
.stDownloadButton > button { box-shadow: 0 2px 6px rgba(37,99,235,.18); }
.stButton > button[kind="primary"] { box-shadow: 0 2px 6px rgba(37,99,235,.22); }
.stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 8px 18px rgba(37,99,235,.30); }

/* SIDEBAR */
section[data-testid="stSidebar"] { border-right: 1px solid #e7ecf3; }
.side-brand { font-weight: 800; font-size: 1.15rem; color: #0f172a; margin-bottom: 4px; }

/* FOOTER */
.footer { margin-top: 26px; padding-top: 14px; border-top: 1px solid #e7ecf3; color: #9aa5b1;
  font-size: .78rem; text-align: center; }
</style>
"""


# ---------------------------------------------------------------------------
# Layout: hero, sidebar, empty state
# ---------------------------------------------------------------------------
def render_hero():
    st.markdown(
        f"""
        <div class='hero'>
          <div class='hero-title'>FinSight AI <span class='hero-acc'>— Equity Research Copilot</span></div>
          <div class='hero-sub'>{esc(SUBTITLE)}</div>
          <div class='hero-badges'>
            <span class='badge'><span class='bdot blue'></span>Live market data</span>
            <span class='badge'><span class='bdot violet'></span>AI tool-calling</span>
            <span class='badge subtle'><span class='bdot grey'></span>Not financial advice</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render controls. Returns (ticker, generate, show_raw, show_sources)."""
    with st.sidebar:
        st.markdown("<div class='side-brand'>📈 FinSight AI</div>", unsafe_allow_html=True)

        st.markdown("#### Research Controls")
        ticker = st.text_input("Ticker symbol", key="ticker_input", help="e.g. AAPL, MSFT, NVDA")
        ticker = ticker.strip().upper()
        generate = st.button("Generate Research Brief", type="primary", width="stretch")

        st.caption("Quick picks")
        chip_cols = st.columns(len(EXAMPLE_TICKERS))
        for col, example in zip(chip_cols, EXAMPLE_TICKERS):
            col.button(example, key=f"chip_{example}", width="stretch",
                       on_click=_set_ticker, args=(example,))

        st.divider()
        st.markdown("#### Model / Settings")
        openai_ok, news_ok, model_disp = env_flags()
        st.caption(f"Model: `{model_disp}`")
        if not openai_ok:
            st.warning("OPENAI_API_KEY not set in .env")
        if not news_ok:
            st.caption("NEWS_API_KEY not set — news disabled")
        show_raw = st.checkbox("Show raw report", value=False)
        show_sources = st.checkbox("Show data sources", value=True)

        st.divider()
        st.markdown("#### About")
        st.caption(
            "This tool generates neutral AI-assisted equity research briefs using market data, "
            "news, analyst sentiment, and LLM tool-calling. Educational research support only "
            "— not financial advice."
        )
    return ticker, generate, show_raw, show_sources


def render_empty_state():
    st.markdown(
        """
        <div class='empty'>
          <div class='empty-title'>Enter a ticker to generate a research brief</div>
          <div class='empty-sub'>FinSight AI assembles a neutral, analyst-style brief that includes:</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    features = [
        ("Live market data", "Price, day change, 52-week range, volume & market cap"),
        ("Financial metrics", "P/E, EPS, revenue (TTM), profit margin, debt/equity"),
        ("Recent news", "Relevance-filtered headlines with sources & links"),
        ("Analyst sentiment", "Buy / hold / sell counts and average price target"),
        ("Bull & bear case", "A balanced, two-sided view of the thesis"),
        ("Neutral verdict", "An analyst-style summary — never buy/sell advice"),
    ]
    cards = "".join(
        f"<div class='feat-card'><div class='feat-name'>{esc(n)}</div>"
        f"<div class='feat-desc'>{esc(d)}</div></div>"
        for n, d in features
    )
    st.markdown(f"<div class='feat-grid'>{cards}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Dashboard sections
# ---------------------------------------------------------------------------
def render_summary_bar(result, price_data, ratings_data):
    currency = _val(price_data, "currency", "USD")
    name = _val(price_data, "company_name", result.ticker)
    price = money(_val(price_data, "current_price"), currency)
    change = _val(price_data, "day_change_percent")
    mcap = prefix_money(_val(price_data, "market_cap"), currency)
    rec = _val(ratings_data, "recommendation")

    st.markdown(
        f"""
        <div class='summary'>
          <div class='summary-id'>
            <div class='summary-name'>{esc(str(name))}</div>
            <div class='summary-ticker'>{esc(result.ticker)} · {esc(str(currency))}</div>
          </div>
          <div class='summary-stats'>
            <div class='stat'><div class='stat-l'>Price</div><div class='stat-v'>{esc(price)}</div></div>
            <div class='stat'><div class='stat-l'>Day</div>
              <div class='stat-v {_change_class(change)}'>{esc(str(change))}</div></div>
            <div class='stat'><div class='stat-l'>Market cap</div><div class='stat-v'>{esc(mcap)}</div></div>
            <div class='stat'><div class='stat-l'>Consensus</div>
              <div class='stat-v {_consensus_class(rec)}'>{esc(str(rec))}</div></div>
            <div class='stat'><div class='stat-l'>Generated</div>
              <div class='stat-v small'>{esc(result.generated_at)}</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_cards(price_data, fin_data):
    section_title("Key Metrics")
    if _has_error(price_data):
        st.caption("Live price data was unavailable; some values may show N/A.")
    currency = _val(price_data, "currency", "USD")

    row1 = st.columns(4)
    row1[0].metric(
        "Current price",
        money(_val(price_data, "current_price"), currency),
        delta=pct_delta(_val(price_data, "day_change_percent")),
    )
    row1[1].metric("Market cap", prefix_money(_val(price_data, "market_cap"), currency))
    row1[2].metric("P/E ratio", num(_val(fin_data, "pe_ratio")))
    row1[3].metric("EPS", money(_val(fin_data, "eps"), currency))

    row2 = st.columns(4)
    row2[0].metric("Revenue (TTM)", prefix_money(_val(fin_data, "revenue_ttm"), currency))
    row2[1].metric("Profit margin", _val(fin_data, "profit_margin"))
    row2[2].metric("Volume", fmt_volume(_val(price_data, "volume")))
    row2[3].metric("Debt / equity", num(_val(fin_data, "debt_to_equity")))

    low = _val(price_data, "fifty_two_week_low")
    high = _val(price_data, "fifty_two_week_high")
    if low != NA or high != NA:
        st.caption(f"52-week range:  {money(low, currency)}  –  {money(high, currency)}")


def render_price_chart(ticker):
    section_title("Price Performance")
    choice = st.radio(
        "Range", list(PERIODS.keys()), index=2, horizontal=True,
        key="chart_period", label_visibility="collapsed",
    )
    df = get_history(ticker, PERIODS[choice])
    if df is None or df.empty:
        st.info("Price history is unavailable for this ticker.")
        return

    start, end = float(df["Close"].iloc[0]), float(df["Close"].iloc[-1])
    up = end >= start
    color = "#16a34a" if up else "#dc2626"
    fill = "rgba(22,163,74,0.12)" if up else "rgba(220,38,38,0.10)"
    low, high = float(df["Close"].min()), float(df["Close"].max())
    pad = (high - low) * 0.12 or high * 0.02

    fig = go.Figure(
        go.Scatter(
            x=df["Date"], y=df["Close"], mode="lines",
            line=dict(color=color, width=2.2), fill="tozeroy", fillcolor=fill,
            hovertemplate="%{x|%b %d, %Y}<br>$%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=300, margin=dict(l=0, r=0, t=6, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#6b7280"),
        yaxis=dict(showgrid=True, gridcolor="#eef2f7", color="#6b7280",
                   tickprefix="$", range=[low - pad, high + pad]),
        hovermode="x unified", showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    pct = ((end - start) / start * 100) if start else 0
    sign = "+" if pct >= 0 else ""
    st.caption(f"{choice} change: {sign}{pct:.2f}%   ·   Latest close ${end:,.2f}")


def render_news_cards(news_data):
    section_title("Recent News")
    articles = news_data.get("articles") if isinstance(news_data, dict) else None
    if not articles:
        st.info("Recent news unavailable from the current data source.")
        return

    cards = []
    for article in articles[:5]:
        title = esc(_val(article, "title"))
        url = _val(article, "url")
        source = esc(_val(article, "source"))
        date = esc(_val(article, "date"))
        desc = esc(_val(article, "description"))
        meta = "  ·  ".join(x for x in (source, date) if x != NA)

        body = f"<div class='news-title'>{title}</div>"
        if meta:
            body += f"<div class='news-meta'>{meta}</div>"
        if desc != NA:
            body += f"<div class='news-desc'>{desc}</div>"

        if url != NA:
            cards.append(
                f"<a class='news-card' href='{esc(url)}' target='_blank' rel='noopener'>"
                f"{body}<span class='news-link'>Read more ↗</span></a>"
            )
        else:
            cards.append(f"<div class='news-card'>{body}</div>")

    st.markdown(f"<div class='news-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def render_sentiment(ratings_data):
    section_title("Analyst Sentiment")
    if not isinstance(ratings_data, dict) or _has_error(ratings_data):
        st.info("Analyst sentiment is unavailable from the current data source.")
        return

    buy = _val(ratings_data, "buy")
    hold = _val(ratings_data, "hold")
    sell = _val(ratings_data, "sell")
    target = _val(ratings_data, "average_price_target")

    cols = st.columns(4)
    cols[0].metric("Buy", buy)
    cols[1].metric("Hold", hold)
    cols[2].metric("Sell", sell)
    cols[3].metric("Avg price target", money(target) if target != NA else NA)

    if all(isinstance(v, int) for v in (buy, hold, sell)) and (buy + hold + sell) > 0:
        fig = go.Figure(
            go.Bar(
                y=["Buy", "Hold", "Sell"], x=[buy, hold, sell], orientation="h",
                marker_color=["#16a34a", "#9aa5b1", "#dc2626"],
                text=[buy, hold, sell], textposition="outside", cliponaxis=False,
            )
        )
        fig.update_layout(
            height=160, margin=dict(l=0, r=16, t=2, b=2),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False), yaxis=dict(color="#374151"), showlegend=False,
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    rec = _val(ratings_data, "recommendation")
    analysts = _val(ratings_data, "number_of_analysts")
    caption = []
    if rec != NA:
        caption.append(f"Consensus: **{rec}**")
    if analysts != NA:
        caption.append(f"{analysts} analysts")
    if caption:
        st.caption("   ·   ".join(caption))


def render_bull_bear(sections):
    section_title("Bull & Bear Case")
    bull = _bullets_html(_find_section(sections, "bull")) or "<p class='case-text'>Not available.</p>"
    bear = _bullets_html(_find_section(sections, "bear")) or "<p class='case-text'>Not available.</p>"
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"<div class='case-card bull'><div class='case-title'>Bull Case</div>{bull}</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"<div class='case-card bear'><div class='case-title'>Bear Case</div>{bear}</div>",
            unsafe_allow_html=True,
        )


def render_verdict(sections):
    verdict = _find_section(sections, "verdict")
    if not verdict:
        return
    section_title("Neutral Verdict")
    # Show the disclaimer separately/subtly instead of inline.
    text = re.sub(r"\s*not financial advice\.?\s*$", "", verdict.strip(), flags=re.I).strip()
    st.markdown(
        f"""
        <div class='verdict-card'>
          <div class='verdict-label'>Neutral analyst-style verdict</div>
          <div class='verdict-text'>{esc(text)}</div>
          <div class='verdict-note'>Educational research support only. Not financial advice.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reliability_checks(result):
    section_title("AI Reliability Checks", "based on retrieved tool data")
    td = result.tool_data or {}
    price, fin = td.get("get_stock_price", {}), td.get("get_financials", {})
    news, rate = td.get("get_news", {}), td.get("get_analyst_ratings", {})

    checks = [
        ("Price data retrieved", isinstance(price, dict) and not _has_error(price)
         and _val(price, "current_price") != NA),
        ("Financial metrics retrieved", isinstance(fin, dict) and not _has_error(fin)),
        ("Recent news retrieved", bool(isinstance(news, dict) and news.get("articles"))),
        ("Analyst sentiment retrieved", isinstance(rate, dict) and not _has_error(rate)),
        ("Final report generated", bool(result.report and "No report" not in result.report)),
    ]
    items = "".join(
        f"<div class='check {'ok' if ok else 'no'}'><span class='dot'></span>{esc(label)}"
        f"<span class='mark'>{'Yes' if ok else 'No'}</span></div>"
        for label, ok in checks
    )
    st.markdown(f"<div class='checks'>{items}</div>", unsafe_allow_html=True)


def render_sources_method(result):
    with st.expander("Data sources and method", expanded=False):
        st.markdown(
            "- **yfinance** — price, financials, analyst data, and price history\n"
            "- **NewsAPI** — recent headlines (filtered for relevance)\n"
            "- **OpenAI** — structured reasoning and report synthesis via tool-calling\n"
            f"- **Model used** — `{result.model}`\n"
            f"- **Generated at** — {result.generated_at}"
        )
        st.caption(
            "The AI-generated brief is based on fetched data. Users should verify important "
            "information from official filings and trusted financial sources."
        )


def render_footer():
    st.markdown(
        "<div class='footer'>Educational research support only. Not financial advice. "
        "Market data may be delayed or incomplete; always verify with official sources.</div>",
        unsafe_allow_html=True,
    )


def render_dashboard(result, show_raw, show_sources):
    td = result.tool_data or {}
    price = td.get("get_stock_price", {})
    fin = td.get("get_financials", {})
    news = td.get("get_news", {})
    rate = td.get("get_analyst_ratings", {})
    sections = split_report_sections(result.report)

    render_summary_bar(result, price, rate)
    _, dl = st.columns([4, 1])
    with dl:
        st.download_button(
            "Download research brief",
            data=result.report,
            file_name=f"{result.ticker}_research_brief.md",
            mime="text/markdown",
            width="stretch",
        )

    st.write("")
    render_metrics_cards(price, fin)
    st.write("")
    render_price_chart(result.ticker)
    st.write("")
    render_news_cards(news)
    st.write("")
    render_sentiment(rate)
    st.write("")
    render_bull_bear(sections)
    st.write("")
    render_verdict(sections)
    st.write("")
    render_reliability_checks(result)

    if show_sources:
        st.write("")
        render_sources_method(result)
    if show_raw:
        with st.expander("View full AI-generated report", expanded=False):
            st.markdown(result.report)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title=PAGE_TITLE, page_icon="📈", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("ticker_input", "AAPL")

    render_hero()
    ticker, generate, show_raw, show_sources = render_sidebar()

    if generate:
        if not ticker:
            st.warning("Please enter a ticker symbol in the sidebar.")
        elif not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY is not set. Add it to your .env file to generate a brief.")
        else:
            try:
                with st.spinner(f"Researching {ticker}: calling tools and synthesizing the brief…"):
                    model = os.getenv("OPENAI_MODEL") or None
                    st.session_state["result"] = get_research(ticker, model)
            except AgentError as exc:
                st.session_state.pop("result", None)
                st.error(f"Could not generate the brief: {exc}")
            except Exception as exc:  # never crash the page
                st.session_state.pop("result", None)
                st.error(f"Unexpected error: {exc}")

    result = st.session_state.get("result")
    if result is None:
        render_empty_state()
    else:
        render_dashboard(result, show_raw, show_sources)

    render_footer()


main()
