"""
tools.py
--------
External data tools for the AI Stock Research Agent.

Each tool:
  * Wraps a single external data source (yfinance or NewsAPI).
  * Uses try/except so one failing source never crashes the whole app.
  * Returns a plain dict that is easy for the OpenAI model to read.
  * Falls back to "N/A" (or a short message) when data is missing.

The OpenAI function-calling schemas live at the bottom of this file in
TOOL_SCHEMAS, and TOOL_REGISTRY maps each tool name to its callable.
"""

import logging
import os
import re

import pandas as pd
import yfinance as yf

try:
    from newsapi import NewsApiClient
except ImportError:  # newsapi-python not installed yet
    NewsApiClient = None

logger = logging.getLogger(__name__)

NA = "N/A"


# ---------------------------------------------------------------------------
# Small formatting helpers (keep the data human- and model-readable)
# ---------------------------------------------------------------------------
def _safe(value, default=NA):
    """Return value if it is usable, else the default."""
    if value is None or value == "":
        return default
    return value


def _round(value, ndigits=2):
    """Round a numeric value, returning 'N/A' if it isn't a number."""
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return NA


def _format_large_number(value):
    """Turn a big raw number (market cap, revenue) into e.g. '2.45T'."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return NA
    for unit in ("", "K", "M", "B", "T"):
        if abs(value) < 1000:
            return f"{value:.2f}{unit}"
        value /= 1000
    return f"{value:.2f}P"


def _format_percent(ratio, already_percent=False):
    """Format a ratio (0.23 -> '23.00%'). Use already_percent for 23.0 -> '23.00%'."""
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return NA
    if not already_percent:
        value *= 100
    return f"{value:.2f}%"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def get_stock_price(ticker):
    """Latest price snapshot for a ticker (via yfinance)."""
    try:
        info = yf.Ticker(ticker).info or {}

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose")

        # yfinance returns a near-empty dict for invalid/unknown tickers.
        if price is None and prev_close is None:
            return {
                "ticker": ticker.upper(),
                "error": f"No market data found for '{ticker}'. It may be an invalid ticker.",
            }

        day_change = NA
        if price is not None and prev_close:
            try:
                day_change = _format_percent((price - prev_close) / prev_close)
            except (ZeroDivisionError, TypeError):
                day_change = NA

        return {
            "ticker": ticker.upper(),
            "company_name": _safe(info.get("longName") or info.get("shortName")),
            "current_price": _safe(price),
            "day_change_percent": day_change,
            "fifty_two_week_high": _safe(info.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": _safe(info.get("fiftyTwoWeekLow")),
            "volume": _safe(info.get("volume") or info.get("regularMarketVolume")),
            "market_cap": _format_large_number(info.get("marketCap")),
            "currency": _safe(info.get("currency"), "USD"),
        }
    except Exception as exc:
        logger.warning("get_stock_price failed for %s: %s", ticker, exc)
        return {"ticker": ticker.upper(), "error": f"Could not fetch price data: {exc}"}


def get_financials(ticker):
    """Core valuation and fundamental metrics (via yfinance)."""
    try:
        info = yf.Ticker(ticker).info or {}
        if not info:
            return {"ticker": ticker.upper(), "error": "No financial data found."}

        # yfinance reports debt/equity as a percentage-like number (145.0 -> 1.45).
        debt_to_equity = info.get("debtToEquity")
        if isinstance(debt_to_equity, (int, float)):
            debt_to_equity = round(debt_to_equity / 100, 2)

        return {
            "ticker": ticker.upper(),
            "pe_ratio": _round(info.get("trailingPE")),
            "eps": _safe(info.get("trailingEps")),
            "revenue_ttm": _format_large_number(info.get("totalRevenue")),
            "profit_margin": _format_percent(info.get("profitMargins")),
            "debt_to_equity": _safe(debt_to_equity),
        }
    except Exception as exc:
        logger.warning("get_financials failed for %s: %s", ticker, exc)
        return {"ticker": ticker.upper(), "error": f"Could not fetch financials: {exc}"}


# Common corporate suffixes we strip so the news search uses the core brand.
_NAME_SUFFIXES = re.compile(
    r"\b(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|"
    r"holdings?|group|sa|nv|ag|& co)\b\.?",
    re.IGNORECASE,
)
# Words too generic to use as a relevance signal on their own.
_GENERIC_TOKENS = {"the", "and", "group", "holdings", "company", "co", "inc", "corp"}


def _clean_company_name(name):
    """'JPMorgan Chase & Co.' -> 'JPMorgan Chase'."""
    if not name or name == NA:
        return ""
    cleaned = _NAME_SUFFIXES.sub("", name)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)  # drop punctuation incl. stray '&'
    return re.sub(r"\s+", " ", cleaned).strip()


def _company_tokens(clean_name):
    """Significant lowercased words used to judge article relevance."""
    return [
        word.lower()
        for word in clean_name.split()
        if len(word) > 2 and word.lower() not in _GENERIC_TOKENS
    ]


def _article_is_relevant(article, ticker, tokens):
    """True only if the headline/description clearly references the company."""
    text = f"{article.get('title') or ''} {article.get('description') or ''}".lower()
    if re.search(rf"\b{re.escape(ticker.lower())}\b", text):
        return True
    return any(token in text for token in tokens)


def get_news(ticker, company_name=None):
    """Up to 5 RELEVANT recent news headlines (via NewsAPI).

    Builds a precise query ('"JPMorgan Chase" OR JPM') and filters out articles
    that don't actually mention the ticker or company, so unrelated market/AI
    headlines are not shown just to fill the list.
    """
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        return {
            "ticker": ticker.upper(),
            "error": "NEWS_API_KEY is not set; news is unavailable.",
            "articles": [],
        }
    if NewsApiClient is None:
        return {
            "ticker": ticker.upper(),
            "error": "newsapi-python is not installed; news is unavailable.",
            "articles": [],
        }

    # If the caller didn't give us a company name, look it up so we can build a
    # precise query and a good relevance filter.
    if not company_name or company_name == NA:
        try:
            info = yf.Ticker(ticker).info or {}
            company_name = info.get("longName") or info.get("shortName")
        except Exception:
            company_name = None

    clean_name = _clean_company_name(company_name)
    tokens = _company_tokens(clean_name)
    query = f'"{clean_name}" OR {ticker}' if clean_name else ticker

    try:
        client = NewsApiClient(api_key=api_key)
        response = client.get_everything(
            q=query,
            language="en",
            sort_by="publishedAt",
            page_size=20,  # over-fetch, then keep only the relevant ones
        )
        raw = response.get("articles", []) or []

        relevant = []
        seen_titles = set()
        for art in raw:
            title = (art.get("title") or "").strip()
            if not title or title.lower() in seen_titles:
                continue
            if not _article_is_relevant(art, ticker, tokens):
                continue
            seen_titles.add(title.lower())
            relevant.append(
                {
                    "title": _safe(title),
                    "source": _safe((art.get("source") or {}).get("name")),
                    "date": _safe((art.get("publishedAt") or "")[:10]),
                    "url": _safe(art.get("url")),
                    "description": _safe(art.get("description")),
                }
            )
            if len(relevant) >= 5:
                break

        if not relevant:
            return {
                "ticker": ticker.upper(),
                "query": query,
                "articles": [],
                "message": "No clearly relevant recent news found.",
            }
        return {"ticker": ticker.upper(), "query": query, "articles": relevant}
    except Exception as exc:
        logger.warning("get_news failed for %s: %s", ticker, exc)
        return {"ticker": ticker.upper(), "error": f"Could not fetch news: {exc}", "articles": []}


def get_price_history(ticker, period="6mo"):
    """Historical daily closes for charting (via yfinance).

    Returns a pandas DataFrame with columns ['Date', 'Close'], or an empty
    DataFrame if unavailable. Not exposed to the model — used by the web app.
    """
    try:
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if hist is None or hist.empty:
            return pd.DataFrame(columns=["Date", "Close"])
        df = hist[["Close"]].reset_index()
        df.columns = ["Date", "Close"]  # normalize (index may be Date/Datetime)
        return df
    except Exception as exc:
        logger.warning("get_price_history failed for %s: %s", ticker, exc)
        return pd.DataFrame(columns=["Date", "Close"])


def get_analyst_ratings(ticker):
    """Analyst consensus, recommendation, and average price target (via yfinance)."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}

        ratings = {
            "ticker": ticker.upper(),
            "buy": NA,
            "hold": NA,
            "sell": NA,
            "average_price_target": _safe(info.get("targetMeanPrice")),
            "number_of_analysts": _safe(info.get("numberOfAnalystOpinions")),
            "recommendation": (
                str(info.get("recommendationKey")).replace("_", " ").upper()
                if info.get("recommendationKey")
                else NA
            ),
        }

        # Buy/Hold/Sell counts come from the recommendations dataframe.
        try:
            rec = stock.recommendations
            if rec is not None and not rec.empty:
                latest = rec.iloc[0]  # most recent period
                buy = int(latest.get("strongBuy", 0)) + int(latest.get("buy", 0))
                hold = int(latest.get("hold", 0))
                sell = int(latest.get("sell", 0)) + int(latest.get("strongSell", 0))
                ratings["buy"], ratings["hold"], ratings["sell"] = buy, hold, sell
        except Exception as exc:
            logger.debug("recommendations unavailable for %s: %s", ticker, exc)

        return ratings
    except Exception as exc:
        logger.warning("get_analyst_ratings failed for %s: %s", ticker, exc)
        return {"ticker": ticker.upper(), "error": f"Could not fetch analyst ratings: {exc}"}


# ---------------------------------------------------------------------------
# OpenAI function-calling schemas + registry
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": (
                "Get the latest price snapshot for a stock ticker: current price, "
                "day change %, 52-week high/low, volume, market cap, and currency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL'.",
                    }
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_financials",
            "description": (
                "Get core fundamentals for a ticker: P/E ratio, EPS, trailing-twelve-month "
                "revenue, profit margin, and debt/equity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL'.",
                    }
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_news",
            "description": "Get up to 5 recent news headlines for a company.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL'.",
                    },
                    "company_name": {
                        "type": "string",
                        "description": (
                            "Full company name to improve the news search, e.g. "
                            "'Apple Inc.'. Optional; pass it if known from the price tool."
                        ),
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_analyst_ratings",
            "description": (
                "Get analyst consensus for a ticker: buy/hold/sell counts, average price "
                "target, number of analysts, and the overall recommendation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL'.",
                    }
                },
                "required": ["ticker"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "get_stock_price": get_stock_price,
    "get_financials": get_financials,
    "get_news": get_news,
    "get_analyst_ratings": get_analyst_ratings,
}
