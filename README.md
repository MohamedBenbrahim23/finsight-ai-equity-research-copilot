# 📈 FinSight AI — Equity Research Copilot

AI-powered equity research briefs using live market data, financial metrics,
recent news, analyst sentiment, and tool-calling. FinSight AI runs as a polished
**Streamlit dashboard** and a **command-line tool**, sharing one backend.

```bash
streamlit run app.py      # web dashboard (FinSight AI — Equity Research Copilot)
python main.py AAPL        # terminal brief (AI Stock Research Agent)
```

> ⚠️ **Educational research support only. Not financial advice.** FinSight AI
> never tells you to buy, sell, or hold, and it does not predict prices. It
> organizes real data into a balanced brief (bull case, bear case, analyst
> sentiment, neutral verdict).

---

## 1. Overview

Enter a ticker, click **Generate Research Brief**, and get an organized research
dashboard. An LLM uses **tool calling** to gather data from yfinance and NewsAPI,
then writes a structured, neutral brief. The dashboard pairs the AI's narrative
with reliable, straight-from-source numbers so metrics are never misquoted.

## 2. Features

- **Polished dashboard** — dark "finance terminal" summary header, card-based
  metrics, modern typography, and a clean light theme (no default-Streamlit look).
- **Interactive price chart** — 1M / 3M / 6M / 1Y Plotly chart from yfinance
  history, color-coded up/down.
- **Agentic tool calling** — the LLM decides which of four tools to call; order
  is *not* hardcoded.
- **Live market data** (yfinance): price, day change, 52-week range, volume,
  market cap, P/E, EPS, revenue (TTM), profit margin, debt/equity — properly
  formatted (`$312.24`, `$836.65B`, `33.94%`).
- **Relevance-filtered news** (NewsAPI): a precise query (`"JPMorgan Chase" OR
  JPM`) plus filtering, so unrelated headlines are dropped rather than padded in.
- **Analyst sentiment**: buy/hold/sell cards, average price target, consensus,
  and a compact bar chart.
- **Source transparency** — a "Data sources and method" panel listing every data
  source, the model used, and the generation timestamp.
- **AI reliability checks** — a pass/fail panel showing which data the agent
  actually retrieved (price, financials, news, sentiment, final report).
- **Markdown export** — download the full brief as `TICKER_research_brief.md`.
- **Sidebar controls** — ticker input, quick-pick tickers, current model, and
  display toggles (raw report / data sources).
- **CLI** (Rich): the same brief as styled terminal panels.
- **Graceful degradation** — missing data shows `N/A`/friendly fallbacks; one
  failing source never crashes the app.
- **Caching** — repeated lookups of the same ticker reuse results (15-min TTL).
  No API keys are ever part of a cache key.

## 3. Tech stack

| Concern | Choice |
|---|---|
| Language | Python 3.12+ |
| LLM / agent | OpenAI Python SDK + Chat Completions tool calling |
| Web UI | Streamlit + custom CSS + Plotly |
| Terminal UI | Rich |
| Market data | yfinance |
| News | NewsAPI (`newsapi-python`) |
| Data | pandas |
| Secrets | python-dotenv (`.env`) |

## 4. Project structure

```text
stock-agent/
├── app.py                 # Streamlit web app (FinSight AI)
├── main.py                # CLI entry point
├── agent.py               # Agent loop: run_research() + run_agent() wrapper
├── tools.py               # Data tools (price, financials, news, ratings, history)
├── prompts.py             # System prompt, report template, user prompt
├── report.py              # Rich terminal rendering + shared section parser
├── .streamlit/config.toml # App theme (committed; not secrets)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Setup

```bash
# 1) Virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate          # macOS / Linux

# 2) Dependencies
pip install -r requirements.txt

# 3) Environment file
cp .env.example .env                 # Windows: Copy-Item .env.example .env
```

## 6. Environment variables

Create a `.env` file in the project root:

```text
OPENAI_API_KEY=sk-...your key...
NEWS_API_KEY=...your newsapi key...
OPENAI_MODEL=gpt-4.1-mini
```

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | Powers the AI agent. <https://platform.openai.com/api-keys> |
| `NEWS_API_KEY` | Optional | Enables news. Free key at <https://newsapi.org/register>. Without it, news shows as unavailable. |
| `OPENAI_MODEL` | Optional | Defaults to `gpt-4.1-mini`. |

> 🔐 **Never commit `.env`.** It holds your secret keys and is already in
> `.gitignore`. Commit only `.env.example`.

---

## 7. Usage

### Web app

```bash
streamlit run app.py
```

Open the printed URL (default <http://localhost:8501>), pick a ticker in the
sidebar (or a quick-pick chip), and click **Generate Research Brief**.

### Command line

```bash
python main.py AAPL
python main.py JPM
python main.py TSLA --verbose       # show each tool call
python main.py NVDA --model gpt-4.1
```

---

## 8. Screenshots

> _Add screenshots here for GitHub / LinkedIn._

| View | Placeholder |
|---|---|
| Dashboard hero + summary bar | `docs/screenshot-hero.png` |
| Key metrics + price chart | `docs/screenshot-metrics-chart.png` |
| Bull/bear + verdict | `docs/screenshot-verdict.png` |

<!--
![Dashboard hero](docs/screenshot-hero.png)
![Metrics and chart](docs/screenshot-metrics-chart.png)
![Bull/bear and verdict](docs/screenshot-verdict.png)
-->

---

## 9. How the AI agent works

The "agent" is a controlled tool-calling loop (see [`agent.py`](agent.py)):

1. **Setup.** Send the model a *system prompt* (a neutral senior equity analyst
   that must call all four tools first), a *user prompt* (the ticker), and the
   **tool schemas**.
2. **The model requests tools** (e.g. `get_stock_price("AAPL")`).
3. **We execute the tools** in [`tools.py`](tools.py) (yfinance / NewsAPI),
   capture each result, and feed it back into the conversation.
4. **Loop** — the model may call more tools or, once it has everything, write the
   brief. A round cap (`MAX_TOOL_ROUNDS`) guarantees it can't run forever.

Design choices:
- **The model chooses the tool order** — Python doesn't hardcode it.
- `run_research()` returns both the markdown report **and** the raw tool data.
  The web app uses the structured numbers for cards/chart (no hallucinated
  figures) and parses the markdown for prose. The CLI uses the `run_agent()`
  wrapper, which returns just the markdown — so the CLI is unaffected.
- `get_price_history()` powers the chart and is intentionally **not** exposed to
  the model.

---

## 10. Responsible AI / not financial advice

FinSight AI is for **educational and informational purposes only** and is
deliberately designed *not* to give directive investment advice:

- No "buy" / "sell" / "hold" recommendations and no price predictions.
- Every brief presents a balanced **bull case** and **bear case** and ends with a
  neutral verdict containing "Not financial advice."
- Numbers come directly from data sources; the model marks missing data as `N/A`
  rather than guessing.
- The **Data sources & method** and **AI reliability checks** panels make the
  data lineage transparent.

Market data may be delayed or incomplete. Always verify information from official
filings and trusted financial sources, and consult a licensed professional before
making investment decisions.

---

## 11. Future improvements

- **RAG over SEC filings** (10-K / 10-Q) for grounded fundamentals.
- **Earnings call transcript analysis** and sentiment.
- **PDF export** of the generated brief (markdown export is already supported).
- **Saved reports** / history of past briefs.
- **Portfolio comparison** across multiple tickers side by side.

---

## License / disclaimer

Provided as-is for educational use. Not affiliated with any data provider. Not
financial advice.
