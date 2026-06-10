"""
report.py
---------
Render the model's markdown report nicely in the terminal with Rich.

Strategy:
  * Split the markdown into sections by their "## " headings.
  * Render the core info (snapshot, metrics, news, sentiment) in one panel.
  * Give the bull case a positive (green) panel and the bear case a cautious
    (red) panel, side by side.
  * Make the verdict stand out in its own highlighted panel.
  * If the report can't be parsed as expected, fall back to rendering the whole
    thing as Markdown inside a single clean panel.
"""

from rich.columns import Columns
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel


def split_report_sections(markdown_text):
    """Split markdown into {lowercased_heading: body_text} by '## ' headings.

    Shared by the CLI renderer (below) and the Streamlit web app (app.py).
    """
    sections = {}
    current = None
    buffer = []
    for line in markdown_text.splitlines():
        if line.startswith("## "):
            if current is not None:
                sections[current] = "\n".join(buffer).strip()
            current = line[3:].strip().lower()
            buffer = []
        elif line.startswith("# "):
            continue  # the title line; we render our own header
        elif current is not None:
            buffer.append(line)
    if current is not None:
        sections[current] = "\n".join(buffer).strip()
    return sections


def render_report(report_markdown, ticker, console=None):
    """Pretty-print the research brief to the terminal."""
    console = console or Console()
    sections = split_report_sections(report_markdown)

    # Fallback: structure not recognized -> render the raw markdown in one panel.
    if not sections:
        console.print(
            Panel(
                Markdown(report_markdown),
                title=f"📊 AI Stock Research Brief — {ticker.upper()}",
                border_style="cyan",
                padding=(1, 2),
            )
        )
        return

    def find(key):
        """Return the first section whose heading contains `key`."""
        for heading, body in sections.items():
            if key in heading:
                return body
        return None

    # Header banner
    console.print(
        Panel.fit(
            f"📊  AI Stock Research Brief — {ticker.upper()}",
            border_style="bold cyan",
        )
    )

    # Core info block (snapshot + metrics + news + sentiment)
    blocks = []
    for label, key in (
        ("Company snapshot", "snapshot"),
        ("Key metrics", "metrics"),
        ("Recent news summary", "news"),
        ("Analyst sentiment", "sentiment"),
    ):
        body = find(key)
        if body:
            blocks.append(f"## {label}\n\n{body}")
    if blocks:
        console.print(
            Panel(Markdown("\n\n".join(blocks)), border_style="cyan", padding=(1, 2))
        )

    # Bull (positive) and bear (cautious) cases, side by side when both exist.
    bull, bear = find("bull"), find("bear")
    bull_panel = (
        Panel(Markdown(bull), title="🐂 Bull case", border_style="green", padding=(1, 2))
        if bull else None
    )
    bear_panel = (
        Panel(Markdown(bear), title="🐻 Bear case", border_style="red", padding=(1, 2))
        if bear else None
    )
    if bull_panel and bear_panel:
        console.print(Columns([bull_panel, bear_panel], equal=True, expand=True))
    elif bull_panel:
        console.print(bull_panel)
    elif bear_panel:
        console.print(bear_panel)

    # Verdict stands out on its own.
    verdict = find("verdict")
    if verdict:
        console.print(
            Panel(
                Markdown(verdict),
                title="⚖️  Verdict",
                border_style="bold yellow",
                padding=(1, 2),
            )
        )
