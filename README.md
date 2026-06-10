# FinSight AI — Equity Research Copilot

**Live App:** https://finsight-ai-equity-research-copilot-2.streamlit.app/

FinSight AI is an AI-powered equity research copilot that generates analyst-style stock research briefs using live market data, recent news, financial metrics, analyst sentiment, and SEC filing analysis. The app combines **OpenAI tool calling**, financial APIs, interactive Streamlit dashboards, and **RAG over SEC filings** to help users produce structured, source-grounded research summaries.

This project was built to demonstrate how AI engineering can support real finance workflows: gathering market data, retrieving relevant filing sections, analyzing risk factors, and presenting insights in a clean, usable dashboard. It is designed for educational research support and does **not** provide financial advice.


---

## 1. Overview

Enter a ticker and FinSight AI uses **tool calling** to gather live data
(yfinance, NewsAPI), then writes a neutral, analyst-style brief. Separately, the
**Filing-Based Risk Analysis** feature uses **RAG** to read an SEC filing
(uploaded or fetched from EDGAR) and surface the most material risks — grounded
**only** in retrieved filing text, with source citations.

## 2. Main features

- **Agentic tool calling** — the LLM decides which of four data tools to call.
- **Polished dashboard** — dark summary header, card metrics, Plotly price chart
  (1M/3M/6M/1Y), relevance-filtered news cards, analyst sentiment, bull/bear
  cases, neutral verdict.
- **Filing-Based Risk Analysis (RAG)** — ingest → clean → chunk → embed →
  retrieve → grounded risk extraction, with source snippets and citations.
  Two modes: **Upload filing** (.txt/.md/.pdf) and **Fetch latest SEC filing**
  (10-K / 10-Q from EDGAR).
- **Source & method transparency** — every data source, the model, and the
  generation timestamp.
- **AI reliability checks** — pass/fail for both the brief pipeline and the RAG
  pipeline (filing loaded, chunks created, embeddings created, chunks retrieved,
  analysis generated).
- **Combined markdown export** — research brief + filing risk analysis + source
  snippets + timestamp + disclaimer.
- **Refresh data** — clears cached market/news data and regenerates.
- **CLI** — the same brief as styled Rich terminal panels.
- **Graceful degradation** — missing data shows `N/A`; one failing source never
  crashes the app.

## 3. AI engineering skills demonstrated

- **LLM tool calling / function calling** with a multi-round agent loop.
- **Structured outputs** (JSON) for grounded, parseable risk extraction.
- **Retrieval-Augmented Generation**: chunking, **OpenAI embeddings**, vector
  similarity retrieval (NumPy cosine), and context-grounded synthesis.
- **Source-grounded analysis** with citations and anti-hallucination prompting.
- **Financial data integration** (yfinance, NewsAPI, SEC EDGAR).
- **Product/dashboard engineering** (Streamlit, custom CSS, Plotly).
- **Responsible AI**: neutral, non-advisory framing and transparent reliability
  checks.

## 4. Tool-calling architecture (the research brief)

See [`agent.py`](agent.py):

1. Send a system prompt (neutral senior analyst; must call all four tools), a
   user prompt (the ticker), and the **tool schemas**.
2. The model requests tools (e.g. `get_stock_price("AAPL")`).
3. The app executes them in [`tools.py`](tools.py) (yfinance / NewsAPI) and feeds
   results back.
4. Loop until the model writes the brief (a `MAX_TOOL_ROUNDS` cap prevents
   infinite loops). `run_research()` returns the markdown report **and** the raw
   tool data; the CLI uses the `run_agent()` wrapper (markdown only).

## 5. RAG architecture (filing-based risk analysis)

See [`rag.py`](rag.py) — a deliberately simple, explainable pipeline (no
persistent vector DB):

```
filing text → clean → TARGET "Item 1A. Risk Factors" (fallback: broad text)
            → chunk (1200 chars, 200 overlap)
            → embed chunks (OpenAI text-embedding-3-small)
            → retrieve top-k by NumPy cosine similarity (risk-oriented query)
            → grounded risk extraction (OpenAI, JSON, cite chunk ids)
            → RagResult (risks + source snippets + metadata + reliability flags)
```

### Smart SEC targeting (Item 1A. Risk Factors)

Before chunking, `extract_risk_factors_section()` tries to isolate the filing's
actual risk disclosure:

- **10-K**: locate `Item 1A. Risk Factors` and bound it at the next heading
  (`Item 1B` / `Item 1C` / `Item 2`).
- **10-Q**: locate the Part II `Item 1A` risk update where present.
- It ignores the table-of-contents duplicate and *cross-references* (e.g.
  "see Item 1A … on pages 9-31"), and applies a plausibility check: a span that
  is too short (a TOC fragment) or implausibly long (an over-captured "wrapper"
  filing) is rejected.

**Why this matters:** isolating Item 1A *before* any length cap means a very
long filing's risk disclosure is never truncated away, and retrieval runs over
focused risk text instead of the whole document — which materially improves
grounding and relevance. Examples from live filings: Apple's 10-K (~222K chars)
narrows to its ~68K Risk Factors section; JPMorgan's 10-K (~1.43M chars) narrows
to its ~112K Risk Factors section.

**Fallback:** if the section can't be confidently isolated, the app analyzes the
broad filing text instead and clearly labels it **"Fallback: broad filing
search"** (vs **"Risk Factors section detected"**). Each source snippet is also
tagged as coming from the *Risk Factors section* or *broad filing text*, and the
result metadata records filing type/date, whether the section was found, chunks
created/retrieved, and whether fallback was used.

The extraction prompt enforces: *use only the retrieved filing context; if a
claim isn't supported, say it's not available; do not invent risks; no buy/sell
advice.* Each risk cites the supporting chunk so the UI can show the snippet.

## 6. Run the CLI

```bash
python main.py AAPL
python main.py JPM --verbose      # show each tool call
```

## 7. Run the Streamlit app

```bash
streamlit run app.py
```

Open the printed URL (default <http://localhost:8501>), pick a ticker in the
sidebar (or a quick-pick chip), and click **Generate Research Brief**.

## 8. Use filing upload RAG

1. Scroll to **Filing-Based Risk Analysis** and choose **Upload filing**.
2. Upload a `.txt`, `.md`, or `.pdf` SEC filing (e.g. a 10-K).
3. Click **Analyze Uploaded Filing**.
4. Review the key risks, expand source snippets, and check the RAG reliability
   panel.

> Tip: try a small `.txt` first. PDFs are parsed with PyMuPDF.

## 9. Use automatic SEC retrieval (beta)

1. In **Filing-Based Risk Analysis**, choose **Fetch latest SEC filing (beta)**.
2. Enter a ticker and pick **10-K** or **10-Q**.
3. Click **Fetch and Analyze Latest SEC Filing**.

This pulls the latest filing from SEC EDGAR (ticker → CIK → submissions → primary
document), extracts text, and runs the same RAG pipeline. If EDGAR is slow or a
document is unavailable, fall back to Upload mode.

## 10. Environment variables

Create a `.env` file in the project root:

```text
OPENAI_API_KEY=sk-...your key...
NEWS_API_KEY=...your newsapi key...
OPENAI_MODEL=gpt-4.1-mini
```

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | Powers the agent, embeddings, and RAG. |
| `NEWS_API_KEY` | Optional | Enables news (free key at newsapi.org). |
| `OPENAI_MODEL` | Optional | Defaults to `gpt-4.1-mini`. |

> 🔐 **Never commit `.env`.** It's already in `.gitignore`. Commit only
> `.env.example`.

## 11. Responsible AI / not financial advice

- No buy/sell/hold recommendations and no price predictions.
- The brief presents balanced bull/bear cases and a neutral verdict.
- RAG risks are grounded only in retrieved filing chunks, with citations and an
  explicit "verify against the original filing" note.
- Transparency panels show data sources, the model, and reliability checks.

Market data may be delayed or incomplete. Always verify against original SEC
filings and trusted sources, and consult a licensed professional.

## 12. Project structure

```text
stock-agent/
├── app.py                 # Streamlit web app (FinSight AI)
├── main.py                # CLI entry point
├── agent.py               # Tool-calling agent loop
├── tools.py               # Data tools (price, financials, news, ratings, history)
├── rag.py                 # SEC-filing RAG pipeline + EDGAR retrieval
├── prompts.py             # System prompt, report template
├── report.py              # Rich terminal rendering + shared section parser
├── .streamlit/config.toml # App theme
├── .env.example
├── requirements.txt
└── README.md
```

## 13. Screenshots

> _Add screenshots for GitHub / LinkedIn._

| View | Placeholder |
|---|---|
| Dashboard hero + summary | `docs/screenshot-hero.png` |
| Metrics + price chart | `docs/screenshot-metrics-chart.png` |
| Bull/bear + verdict | `docs/screenshot-verdict.png` |
| Filing-based risk analysis (RAG) | `docs/screenshot-rag.png` |

## 14. Future improvements

- **Persistent vector database** (e.g. Chroma/FAISS) instead of in-memory cosine.
- **SEC filing comparison across years** (risk drift over time).
- **Earnings call transcript RAG**.
- **Portfolio comparison** across multiple tickers.
- **PDF report generation** (markdown export is implemented today).
- **Authentication / saved reports** per user.
- **Smarter filing targeting** (locate Item 1A "Risk Factors" before chunking).

---

## License / disclaimer

Provided as-is for educational use. Not affiliated with any data provider or the
SEC. Not financial advice.
