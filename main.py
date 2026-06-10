"""
main.py
-------
CLI entry point for the AI Stock Research Agent.

Usage:
    python main.py AAPL
    python main.py MSFT --model gpt-4.1
    python main.py TSLA --verbose
"""

import argparse
import logging
import sys

from dotenv import load_dotenv
from rich.console import Console

from agent import AgentError, run_agent
from report import render_report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="stock-agent",
        description="Generate an analyst-style research brief for a stock ticker.",
    )
    parser.add_argument("ticker", nargs="?", help="Stock ticker symbol, e.g. AAPL")
    parser.add_argument(
        "--model",
        help="Override the OpenAI model (else uses OPENAI_MODEL from .env or a default).",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show debug logging (tool calls, etc.)."
    )
    return parser.parse_args(argv)


def _make_console():
    """Create a Rich console that renders Unicode safely on Windows terminals."""
    # Windows' legacy console uses cp1252 and crashes on emoji/box characters.
    # Reconfiguring stdout to UTF-8 and disabling the legacy renderer keeps
    # output clean on Windows 11 (which supports VT sequences) and elsewhere.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    return Console(legacy_windows=False)


def main(argv=None):
    load_dotenv()
    args = parse_args(argv)
    console = _make_console()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        # yfinance logs noisy HTTP errors (e.g. 404 for bad tickers) that we
        # already handle and report cleanly ourselves.
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    # Validate that a ticker was provided.
    if not args.ticker:
        console.print(
            "[bold red]Error:[/] please provide a ticker, e.g. "
            "[cyan]python main.py AAPL[/]"
        )
        return 1

    ticker = args.ticker.strip().upper()

    try:
        with console.status(
            f"[cyan]Researching {ticker}…[/] gathering price, financials, news & ratings",
            spinner="dots",
        ):
            report = run_agent(ticker, model=args.model)
    except AgentError as exc:
        # Expected, user-actionable errors (missing key, API failure, etc.).
        console.print(f"[bold red]Error:[/] {exc}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/]")
        return 130
    except Exception as exc:  # last-resort guard so we never dump a raw traceback
        console.print(f"[bold red]Unexpected error:[/] {exc}")
        return 1

    console.print()
    render_report(report, ticker, console=console)
    return 0


if __name__ == "__main__":
    sys.exit(main())
