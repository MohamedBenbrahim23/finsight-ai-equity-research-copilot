"""
rag.py
------
Retrieval-Augmented Generation for SEC-filing risk analysis.

This module is self-contained and has no dependency on the Streamlit app, so it
can be unit-tested or reused from the CLI. The pipeline is deliberately simple
and explainable (no persistent vector DB):

    text -> clean -> chunk -> embed (OpenAI) -> retrieve (NumPy cosine)
         -> grounded risk extraction (OpenAI, JSON) -> RagResult

Design rules (see analyze_filing):
  * The model is given ONLY the retrieved filing excerpts.
  * It must not invent risks or give buy/sell advice.
  * Every step records a pass/fail flag so the UI can show reliability checks.

Two entry points:
  * analyze_filing(text, source_label, ...)        -> RagResult  (upload mode)
  * fetch_latest_sec_filing(ticker, filing_type)   -> (text, meta)  (SEC beta)
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)

EMBED_MODEL = "text-embedding-3-small"
DEFAULT_MODEL = "gpt-4.1-mini"
NA = "N/A"

# Bounds so a giant 10-K can't blow up cost / latency.
MAX_CHARS = 600_000
MAX_CHUNKS = 400
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
SNIPPET_CHARS = 420
# Trust an isolated "Item 1A" span only when its length is plausible: long
# enough to be the real section (not a TOC fragment) but not so long that it has
# clearly over-captured the rest of the filing (e.g. unusual "wrapper" 10-Ks).
MIN_RISK_SECTION_CHARS = 600
MAX_RISK_SECTION_CHARS = 350_000

NOTE = "This analysis is generated only from retrieved filing context."

# A risk-oriented query used to retrieve the most relevant chunks.
RISK_QUERY = (
    "Material risk factors and uncertainties facing the company: competition, "
    "regulation and legal proceedings, debt and liquidity, supply chain, "
    "cybersecurity and data, macroeconomic and market risks, operational risks, "
    "and threats to financial condition and results of operations."
)

RAG_SYSTEM = (
    "You are a financial risk analyst. You analyze excerpts retrieved from a "
    "company's SEC filing and identify the most material risks.\n\n"
    "Rules:\n"
    "- Use ONLY the retrieved filing context provided by the user.\n"
    "- If a claim is not supported by the retrieved text, say the information is "
    "not available in the retrieved sections.\n"
    "- Do not invent risks. Do not provide buy, sell, or hold recommendations or "
    "price predictions.\n"
    "- Educational research support only — not financial advice.\n"
    "- Respond strictly in JSON."
)

RAG_USER = (
    "Below are numbered excerpts retrieved from a company's SEC filing. Identify "
    "the 3-5 MOST material risks discussed in these excerpts.\n\n"
    "Return strictly this JSON shape:\n"
    '{{"risks": [{{"title": "short risk title", '
    '"explanation": "1-2 sentence explanation grounded in the excerpts", '
    '"chunk_id": <the excerpt number that best supports this risk>}}]}}\n\n'
    "Only use information present in the excerpts. If the excerpts contain no "
    "clear risk information, return an empty risks array.\n\n"
    "Excerpts:\n{context}"
)

# SEC requires a descriptive User-Agent with contact info.
SEC_HEADERS = {"User-Agent": "FinSight-AI research tool (contact: research@example.com)"}


class RagError(Exception):
    """Raised for unrecoverable RAG setup problems (e.g. missing API key)."""


@dataclass
class RagResult:
    """Structured RAG output consumed by the Streamlit UI."""

    risks: list = field(default_factory=list)         # [{title, explanation, snippet, chunk_id, score, from_risk_section}]
    chunks_used: list = field(default_factory=list)   # [{id, chunk_index, text, score, from_risk_section}]
    filing_type: str = NA
    filing_date: str = NA
    risk_section_found: bool = False   # whether Item 1A / risk section was isolated
    fallback_used: bool = False        # True when broad filing text was used instead
    num_chunks_created: int = 0
    num_chunks_retrieved: int = 0
    source_label: str = ""
    model: str = ""
    note: str = NOTE
    checks: dict = field(default_factory=dict)
    error: str = None


def _client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RagError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# Text ingestion
# ---------------------------------------------------------------------------
def extract_text_from_upload(file_name, file_bytes):
    """Extract plain text from an uploaded .txt/.md/.pdf file."""
    name = (file_name or "").lower()
    if name.endswith(".pdf"):
        return _extract_pdf(file_bytes)
    # .txt / .md (or unknown) -> decode as text
    try:
        return file_bytes.decode("utf-8", errors="replace")
    except Exception:
        return file_bytes.decode("latin-1", errors="replace")


def _extract_pdf(file_bytes):
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise RagError(
            "PyMuPDF (pymupdf) is not installed, so PDFs can't be read. "
            "Install it or upload a .txt / .md file instead."
        )
    pages = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            pages.append(page.get_text())
    return "\n".join(pages)


def clean_filing_text(text):
    """Normalize whitespace and strip common filing artifacts."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\f", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping character windows."""
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
    return chunks


def detect_filing_metadata(text):
    """Best-effort extraction of filing type and date from the document head."""
    head = text[:6000]
    ftype = NA
    match = re.search(r"\bFORM\s+(10-K/?A?|10-Q/?A?|8-K|20-F|S-1)\b", head, re.I)
    if not match:
        match = re.search(r"\b(10-K|10-Q)\b", head, re.I)
    if match:
        ftype = match.group(1).upper()

    fdate = NA
    iso = re.search(r"(20\d{2}-\d{2}-\d{2})", head)
    if iso:
        fdate = iso.group(1)
    else:
        worded = re.search(
            r"((?:January|February|March|April|May|June|July|August|September|"
            r"October|November|December)\s+\d{1,2},\s+20\d{2})",
            head,
            re.I,
        )
        if worded:
            fdate = worded.group(1)
    return ftype, fdate


# Matches the "Item 1A. Risk Factors" heading (tolerant of spacing/punctuation).
_ITEM_1A_RE = re.compile(r"item\s*1a\b.{0,25}?risk\s+factors", re.IGNORECASE | re.DOTALL)

# Phrases that signal a cross-reference ("see Item 1A ... on pages 9-31 for a
# discussion...") rather than the real section heading. Used to skip those.
_REFERENCE_HINTS = ("on page", "for a discussion", "refer to",
                    "incorporated by reference", "see item")


def _looks_like_reference(text, match):
    tail = text[match.end():match.end() + 90].lower()
    return any(hint in tail for hint in _REFERENCE_HINTS)


def _section_end(text, body_start, filing_type):
    """Find where the risk-factors section ends (the next Item heading)."""
    ft = (filing_type or "").upper()
    if ft.startswith("10-Q"):
        # 10-Q Part II: Item 1A is followed by Item 2/3/5/6 (or 1B).
        patterns = (r"item\s*1b\b", r"item\s*2\b", r"item\s*3\b", r"item\s*5\b", r"item\s*6\b")
    else:
        # 10-K: Item 1A is followed by Item 1B / Item 1C / Item 2.
        patterns = (r"item\s*1b\b", r"item\s*1c\b", r"item\s*2\b")
    rest = text[body_start:]
    ends = [body_start + m.start() for pat in patterns
            for m in [re.search(pat, rest, re.IGNORECASE)] if m]
    return min(ends) if ends else len(text)


def extract_risk_factors_section(text, filing_type="10-K"):
    """Isolate the 'Item 1A. Risk Factors' section from filing text.

    Returns (section_text, found). SEC filings mention 'Item 1A' twice — once in
    the table of contents and once as the real section. We pick the candidate
    whose span to the next Item heading is the LONGEST, which reliably selects
    the body section over the short TOC entry. If no sufficiently long span is
    found, returns (None, False) so the caller can fall back to broad text.
    """
    # Skip cross-references; keep real headings. If everything looks like a
    # reference, fall back to considering all matches.
    matches = list(_ITEM_1A_RE.finditer(text))
    headings = [m for m in matches if not _looks_like_reference(text, m)]
    candidates = headings or matches
    if not candidates:
        return None, False

    # For each candidate heading, take the span to its nearest following Item
    # boundary, and keep the longest span whose length is plausible. Spans that
    # are too short (TOC fragments) or implausibly long (over-capture) are
    # rejected, in which case the caller falls back to broad filing text.
    best = None  # (start, end, length)
    for m in candidates:
        start = m.start()
        end = _section_end(text, m.end(), filing_type)
        length = end - start
        if MIN_RISK_SECTION_CHARS <= length <= MAX_RISK_SECTION_CHARS:
            if best is None or length > best[2]:
                best = (start, end, length)
    if best:
        return text[best[0]:best[1]].strip(), True
    return None, False


# ---------------------------------------------------------------------------
# Embeddings + retrieval (OpenAI embeddings, NumPy cosine similarity)
# ---------------------------------------------------------------------------
def embed_texts(texts, client=None):
    """Embed a list of texts; returns an (n, d) float32 array."""
    client = client or _client()
    vectors = []
    for i in range(0, len(texts), 100):  # batch to stay well within limits
        batch = texts[i:i + 100]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors, dtype=np.float32)


def _normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def top_k_by_cosine(query_vec, matrix, k):
    """Return [(row_index, score), ...] for the k most similar rows."""
    if matrix.shape[0] == 0:
        return []
    query_norm = np.linalg.norm(query_vec) or 1.0
    sims = _normalize_rows(matrix) @ (query_vec / query_norm)
    order = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in order]


def _snippet(text):
    text = " ".join((text or "").split())
    return text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else "")


# ---------------------------------------------------------------------------
# Grounded risk extraction
# ---------------------------------------------------------------------------
def _extract_risks(retrieved, client, model=None):
    model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in retrieved)
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": RAG_USER.format(context=context)},
        ],
    )
    data = json.loads(response.choices[0].message.content or "{}")
    by_id = {c["id"]: c for c in retrieved}

    risks = []
    for raw in (data.get("risks") or [])[:5]:
        cid = raw.get("chunk_id")
        chunk = by_id.get(cid) or (retrieved[0] if retrieved else None)
        risks.append(
            {
                "title": str(raw.get("title", "Risk")).strip(),
                "explanation": str(raw.get("explanation", "")).strip(),
                "chunk_id": chunk["id"] if chunk else None,
                "score": chunk["score"] if chunk else None,
                "snippet": _snippet(chunk["text"]) if chunk else "",
                "from_risk_section": chunk.get("from_risk_section", False) if chunk else False,
            }
        )
    return risks


def analyze_filing(text, source_label, filing_type=None, filing_date=None, top_k=6, model=None):
    """Run the full RAG pipeline. Always returns a RagResult (never raises)."""
    model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    checks = {
        "filing_text_loaded": False,
        "chunks_created": False,
        "embeddings_created": False,
        "chunks_retrieved": False,
        "risk_analysis_generated": False,
    }

    cleaned = clean_filing_text(text)
    if not cleaned:
        return RagResult(filing_type=filing_type or NA, filing_date=filing_date or NA,
                         source_label=source_label, model=model, checks=checks,
                         error="No usable text was found in the filing.")
    checks["filing_text_loaded"] = True

    # Resolve metadata from the head of the (full) cleaned text.
    det_type, det_date = detect_filing_metadata(cleaned)
    filing_type = filing_type or det_type
    filing_date = filing_date or det_date

    # Smart targeting: isolate "Item 1A. Risk Factors" BEFORE any truncation, so
    # a long filing's risk disclosure is never chopped off. Fall back to broad
    # filing text when the section can't be located.
    section, found = extract_risk_factors_section(cleaned, filing_type)
    analysis_text = section if (found and section) else cleaned
    fallback_used = not found

    if len(analysis_text) > MAX_CHARS:
        analysis_text = analysis_text[:MAX_CHARS]

    chunks = chunk_text(analysis_text)
    if len(chunks) > MAX_CHUNKS:
        chunks = chunks[:MAX_CHUNKS]
    if not chunks:
        return RagResult(filing_type=filing_type, filing_date=filing_date,
                         risk_section_found=found, fallback_used=fallback_used,
                         source_label=source_label, model=model, checks=checks,
                         error="Could not split the filing into chunks.")
    checks["chunks_created"] = True

    try:
        client = _client()
        matrix = embed_texts(chunks, client)
        checks["embeddings_created"] = True
        query_vec = embed_texts([RISK_QUERY], client)[0]
        ranked = top_k_by_cosine(query_vec, matrix, min(top_k, len(chunks)))
        checks["chunks_retrieved"] = len(ranked) > 0
        retrieved = [
            {"id": pos + 1, "chunk_index": idx, "text": chunks[idx], "score": score,
             "from_risk_section": found}
            for pos, (idx, score) in enumerate(ranked)
        ]
    except RagError as exc:
        return RagResult(filing_type=filing_type, filing_date=filing_date,
                         risk_section_found=found, fallback_used=fallback_used,
                         num_chunks_created=len(chunks), source_label=source_label,
                         model=model, checks=checks, error=str(exc))
    except Exception as exc:
        logger.warning("Embedding/retrieval failed: %s", exc)
        return RagResult(filing_type=filing_type, filing_date=filing_date,
                         risk_section_found=found, fallback_used=fallback_used,
                         num_chunks_created=len(chunks), source_label=source_label,
                         model=model, checks=checks,
                         error=f"Embedding/retrieval failed: {exc}")

    try:
        risks = _extract_risks(retrieved, client, model)
        checks["risk_analysis_generated"] = len(risks) > 0
    except Exception as exc:
        logger.warning("Risk extraction failed: %s", exc)
        return RagResult(risks=[], chunks_used=retrieved, filing_type=filing_type,
                         filing_date=filing_date, risk_section_found=found,
                         fallback_used=fallback_used, num_chunks_created=len(chunks),
                         num_chunks_retrieved=len(retrieved), source_label=source_label,
                         model=model, checks=checks, error=f"Risk analysis failed: {exc}")

    return RagResult(risks=risks, chunks_used=retrieved, filing_type=filing_type,
                     filing_date=filing_date, risk_section_found=found,
                     fallback_used=fallback_used, num_chunks_created=len(chunks),
                     num_chunks_retrieved=len(retrieved), source_label=source_label,
                     model=model, checks=checks, error=None)


# ---------------------------------------------------------------------------
# Automatic SEC EDGAR retrieval (BETA) — best-effort, never breaks the app
# ---------------------------------------------------------------------------
def _ticker_to_cik(ticker):
    import requests

    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=15
    )
    resp.raise_for_status()
    target = ticker.upper()
    for row in resp.json().values():
        if str(row.get("ticker", "")).upper() == target:
            return str(row["cik_str"]).zfill(10)
    return None


def _html_to_text(html_str):
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_str, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(" ")
    except Exception:
        return re.sub(r"<[^>]+>", " ", html_str)


def fetch_latest_sec_filing(ticker, filing_type="10-K"):
    """Fetch the latest 10-K/10-Q text from SEC EDGAR.

    Returns (text, meta_dict). On failure, returns (None, {"error": ...}).
    Heavily guarded so it can never crash the caller.
    """
    try:
        import requests
    except ImportError:
        return None, {"error": "The 'requests' package is not installed for SEC retrieval."}

    try:
        cik = _ticker_to_cik(ticker)
        if not cik:
            return None, {"error": f"Could not find a SEC CIK for ticker '{ticker}'."}

        sub = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json", headers=SEC_HEADERS, timeout=20
        )
        sub.raise_for_status()
        recent = sub.json().get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        documents = recent.get("primaryDocument", [])
        dates = recent.get("filingDate", [])

        index = next((i for i, form in enumerate(forms) if form == filing_type), None)
        if index is None:
            return None, {"error": f"No recent {filing_type} found for {ticker} on SEC EDGAR."}

        accession = accessions[index].replace("-", "")
        document = documents[index]
        filing_date = dates[index]
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{document}"

        page = requests.get(url, headers=SEC_HEADERS, timeout=45)
        page.raise_for_status()
        text = _html_to_text(page.text) if document.lower().endswith((".htm", ".html")) else page.text

        meta = {
            "filing_type": filing_type,
            "filing_date": filing_date,
            "source_label": f"SEC EDGAR · {ticker.upper()} {filing_type} ({filing_date})",
            "url": url,
        }
        return text, meta
    except Exception as exc:
        logger.warning("SEC retrieval failed for %s %s: %s", ticker, filing_type, exc)
        return None, {"error": f"SEC retrieval failed: {exc}"}
