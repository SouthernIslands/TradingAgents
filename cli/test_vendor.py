#!/usr/bin/env python3
"""
Vendor Tool Tester for TradingAgents
====================================

Test individual vendor tools directly to inspect their outputs.

Usage:
    # Test fundamentals from different vendors
    python -m cli.test_vendor fundamentals AAPL --vendor alpha_vantage
    python -m cli.test_vendor fundamentals AAPL --vendor gemini
    python -m cli.test_vendor fundamentals AAPL --vendor openai

    # Test news from different vendors
    python -m cli.test_vendor news AAPL --vendor alpha_vantage
    python -m cli.test_vendor news AAPL --vendor gemini
    python -m cli.test_vendor news AAPL --vendor openai

    # Test global news
    python -m cli.test_vendor global_news --vendor gemini
    python -m cli.test_vendor global_news --vendor openai

    # Test stock data
    python -m cli.test_vendor stock AAPL --vendor yfinance
    python -m cli.test_vendor stock AAPL --vendor alpha_vantage

    # Test indicators
    python -m cli.test_vendor indicators AAPL --indicator rsi --vendor yfinance

    # Test balance sheet, cashflow, income statement
    python -m cli.test_vendor balance_sheet AAPL --vendor alpha_vantage
    python -m cli.test_vendor cashflow AAPL --vendor yfinance
    python -m cli.test_vendor income_statement AAPL --vendor alpha_vantage

    # Save output to file
    python -m cli.test_vendor fundamentals AAPL --vendor gemini --output results.md

    # Compare vendors side by side
    python -m cli.test_vendor fundamentals AAPL --compare alpha_vantage,gemini,openai

    # List available tools and vendors
    python -m cli.test_vendor --list
"""

import argparse
import datetime
import sys

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

console = Console()

# Tool to vendor mapping
TOOL_VENDORS = {
    "fundamentals": ["finnhub", "alpha_vantage", "gemini", "openai"],
    "news": ["finnhub", "alpha_vantage", "gemini", "openai", "google", "local"],
    "global_news": ["finnhub", "gemini", "openai", "local"],
    "stock": ["yfinance", "finnhub", "alpha_vantage", "local"],
    "indicators": ["yfinance", "finnhub", "alpha_vantage"],
    "balance_sheet": ["finnhub", "alpha_vantage", "yfinance", "local"],
    "cashflow": ["finnhub", "alpha_vantage", "yfinance", "local"],
    "income_statement": ["finnhub", "alpha_vantage", "yfinance", "local"],
    "insider_sentiment": ["finnhub", "local"],
    "insider_transactions": ["finnhub", "alpha_vantage", "yfinance", "local"],
}

AVAILABLE_INDICATORS = [
    "close_50_sma", "close_200_sma", "close_10_ema",
    "macd", "macds", "macdh", "rsi",
    "boll", "boll_ub", "boll_lb", "atr", "vwma"
]


def get_default_dates():
    """Get default date range (last 30 days)."""
    end_date = datetime.datetime.now()
    start_date = end_date - datetime.timedelta(days=30)
    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")

def _days_between(start_date: str, end_date: str) -> int:
    start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")
    return max((end_dt - start_dt).days, 0)


def call_fundamentals(ticker: str, vendor: str, curr_date: str) -> str:
    """Call fundamentals tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_fundamentals
        return get_fundamentals(ticker, curr_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_fundamentals import get_fundamentals
        return get_fundamentals(ticker, curr_date)
    elif vendor == "gemini":
        from tradingagents.dataflows.google import get_fundamentals_gemini
        return get_fundamentals_gemini(ticker, curr_date)
    elif vendor == "openai":
        from tradingagents.dataflows.openai import get_fundamentals_openai
        return get_fundamentals_openai(ticker, curr_date)
    else:
        raise ValueError(f"Unknown vendor for fundamentals: {vendor}")


def call_news(ticker: str, vendor: str, start_date: str, end_date: str) -> str:
    """Call news tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_news
        return get_news(ticker, start_date, end_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_news import get_news
        return get_news(ticker, start_date, end_date)
    elif vendor == "gemini":
        from tradingagents.dataflows.google import get_stock_news_gemini
        return get_stock_news_gemini(ticker, start_date, end_date)
    elif vendor == "openai":
        from tradingagents.dataflows.openai import get_stock_news_openai
        return get_stock_news_openai(ticker, start_date, end_date)
    elif vendor == "google":
        from tradingagents.dataflows.google import get_google_news
        look_back_days = _days_between(start_date, end_date)
        return get_google_news(ticker, end_date, look_back_days)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_finnhub_news
        return get_finnhub_news(ticker, start_date, end_date)
    else:
        raise ValueError(f"Unknown vendor for news: {vendor}")


def call_global_news(vendor: str, curr_date: str, look_back_days: int, limit: int) -> str:
    """Call global news tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_global_news
        return get_global_news(curr_date, look_back_days, limit)
    elif vendor == "gemini":
        from tradingagents.dataflows.google import get_global_news_gemini
        return get_global_news_gemini(curr_date, look_back_days, limit)
    elif vendor == "openai":
        from tradingagents.dataflows.openai import get_global_news_openai
        return get_global_news_openai(curr_date, look_back_days, limit)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_reddit_global_news
        return get_reddit_global_news(curr_date, look_back_days, limit)
    else:
        raise ValueError(f"Unknown vendor for global_news: {vendor}")


def call_stock(ticker: str, vendor: str, start_date: str, end_date: str) -> str:
    """Call stock data tool for a specific vendor."""
    if vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_YFin_data_online
        df = get_YFin_data_online(ticker, start_date, end_date)
        return df.to_string() if hasattr(df, 'to_string') else str(df)
    elif vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_stock
        return get_stock(ticker, start_date, end_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_stock import get_stock
        return get_stock(ticker, start_date, end_date)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_YFin_data
        df = get_YFin_data(ticker, start_date, end_date)
        return df.to_string() if hasattr(df, 'to_string') else str(df)
    else:
        raise ValueError(f"Unknown vendor for stock: {vendor}")


def call_indicators(ticker: str, vendor: str, indicator: str, curr_date: str, look_back_days: int) -> str:
    """Call indicators tool for a specific vendor."""
    if vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_stock_stats_indicators_window
        return get_stock_stats_indicators_window(ticker, indicator, curr_date, look_back_days)
    elif vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_indicator
        return get_indicator(ticker, indicator, curr_date, look_back_days)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_indicator import get_indicator
        return get_indicator(ticker, indicator, curr_date, look_back_days)
    else:
        raise ValueError(f"Unknown vendor for indicators: {vendor}")


def call_balance_sheet(ticker: str, vendor: str, freq: str, curr_date: str) -> str:
    """Call balance sheet tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_balance_sheet
        return get_balance_sheet(ticker, freq, curr_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_fundamentals import get_balance_sheet
        return get_balance_sheet(ticker, freq, curr_date)
    elif vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_balance_sheet
        return get_balance_sheet(ticker, freq, curr_date)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_simfin_balance_sheet
        return get_simfin_balance_sheet(ticker, freq, curr_date)
    else:
        raise ValueError(f"Unknown vendor for balance_sheet: {vendor}")


def call_cashflow(ticker: str, vendor: str, freq: str, curr_date: str) -> str:
    """Call cashflow tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_cashflow
        return get_cashflow(ticker, freq, curr_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_fundamentals import get_cashflow
        return get_cashflow(ticker, freq, curr_date)
    elif vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_cashflow
        return get_cashflow(ticker, freq, curr_date)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_simfin_cashflow
        return get_simfin_cashflow(ticker, freq, curr_date)
    else:
        raise ValueError(f"Unknown vendor for cashflow: {vendor}")


def call_income_statement(ticker: str, vendor: str, freq: str, curr_date: str) -> str:
    """Call income statement tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_income_statement
        return get_income_statement(ticker, freq, curr_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_fundamentals import get_income_statement
        return get_income_statement(ticker, freq, curr_date)
    elif vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_income_statement
        return get_income_statement(ticker, freq, curr_date)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_simfin_income_statements
        return get_simfin_income_statements(ticker, freq, curr_date)
    else:
        raise ValueError(f"Unknown vendor for income_statement: {vendor}")


def call_insider_transactions(ticker: str, vendor: str, curr_date: str) -> str:
    """Call insider transactions tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_insider_transactions
        return get_insider_transactions(ticker, curr_date)
    elif vendor == "alpha_vantage":
        from tradingagents.dataflows.alpha_vantage_news import get_insider_transactions
        return get_insider_transactions(ticker)
    elif vendor == "yfinance":
        from tradingagents.dataflows.y_finance import get_insider_transactions
        return get_insider_transactions(ticker)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_finnhub_company_insider_transactions
        return get_finnhub_company_insider_transactions(ticker, curr_date)
    else:
        raise ValueError(f"Unknown vendor for insider_transactions: {vendor}")


def call_insider_sentiment(ticker: str, vendor: str, curr_date: str) -> str:
    """Call insider sentiment tool for a specific vendor."""
    if vendor == "finnhub":
        from tradingagents.dataflows.finnhub import get_insider_sentiment
        return get_insider_sentiment(ticker, curr_date)
    elif vendor == "local":
        from tradingagents.dataflows.local import get_finnhub_company_insider_sentiment
        return get_finnhub_company_insider_sentiment(ticker, curr_date)
    else:
        raise ValueError(f"Unknown vendor for insider_sentiment: {vendor}")


def show_list():
    """Show available tools and vendors."""
    table = Table(title="Available Tools and Vendors")
    table.add_column("Tool", style="cyan")
    table.add_column("Available Vendors", style="green")

    for tool, vendors in TOOL_VENDORS.items():
        table.add_row(tool, ", ".join(vendors))

    console.print(table)

    console.print("\n[bold]Available Indicators:[/bold]")
    console.print(", ".join(AVAILABLE_INDICATORS))

    console.print("\n[bold]Required Environment Variables:[/bold]")
    env_table = Table(show_header=False, box=None)
    env_table.add_column("Vendor", style="cyan")
    env_table.add_column("Variable", style="yellow")
    env_table.add_row("finnhub", "FINNHUB_API_KEY")
    env_table.add_row("alpha_vantage", "ALPHA_VANTAGE_API_KEY")
    env_table.add_row("openai", "OPENAI_API_KEY")
    env_table.add_row("gemini", "GEMINI_API_KEY or GOOGLE_API_KEY")
    console.print(env_table)


def run_tool(tool: str, args: argparse.Namespace) -> str:
    """Run a specific tool with given arguments."""
    ticker = args.ticker
    vendor = args.vendor
    curr_date = args.date or datetime.datetime.now().strftime("%Y-%m-%d")
    start_date, end_date = get_default_dates()

    if args.start_date:
        start_date = args.start_date
    if args.end_date:
        end_date = args.end_date

    if tool == "fundamentals":
        return call_fundamentals(ticker, vendor, curr_date)
    elif tool == "news":
        return call_news(ticker, vendor, start_date, end_date)
    elif tool == "global_news":
        return call_global_news(vendor, curr_date, args.look_back_days, args.limit)
    elif tool == "stock":
        return call_stock(ticker, vendor, start_date, end_date)
    elif tool == "indicators":
        return call_indicators(ticker, vendor, args.indicator, curr_date, args.look_back_days)
    elif tool == "balance_sheet":
        return call_balance_sheet(ticker, vendor, args.freq, curr_date)
    elif tool == "cashflow":
        return call_cashflow(ticker, vendor, args.freq, curr_date)
    elif tool == "income_statement":
        return call_income_statement(ticker, vendor, args.freq, curr_date)
    elif tool == "insider_transactions":
        return call_insider_transactions(ticker, vendor, curr_date)
    elif tool == "insider_sentiment":
        return call_insider_sentiment(ticker, vendor, curr_date)
    else:
        raise ValueError(f"Unknown tool: {tool}")


def main():
    parser = argparse.ArgumentParser(
        description="Test vendor tools directly",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("tool", nargs="?", choices=list(TOOL_VENDORS.keys()),
                        help="Tool to test")
    parser.add_argument("ticker", nargs="?", help="Stock ticker (e.g., AAPL)")

    parser.add_argument("--vendor", "-v", type=str, help="Vendor to use")
    parser.add_argument("--compare", type=str, help="Compare multiple vendors (comma-separated)")
    parser.add_argument("--date", "-d", type=str, help="Current date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, help="Start date for range queries")
    parser.add_argument("--end-date", type=str, help="End date for range queries")
    parser.add_argument("--indicator", "-i", type=str, default="rsi",
                        choices=AVAILABLE_INDICATORS, help="Indicator name")
    parser.add_argument("--look-back-days", type=int, default=30, help="Look back days")
    parser.add_argument("--limit", type=int, default=20, help="Limit for news items")
    parser.add_argument("--freq", type=str, default="quarterly", choices=["annual", "quarterly"],
                        help="Frequency for financial statements")
    parser.add_argument("--output", "-o", type=str, help="Output file path")
    parser.add_argument("--list", "-l", action="store_true", help="List available tools and vendors")
    parser.add_argument("--raw", action="store_true", help="Output raw result without formatting")

    args = parser.parse_args()

    if args.list:
        show_list()
        return

    if not args.tool:
        parser.error("Tool is required. Use --list to see available tools.")

    # Check if ticker is required
    if args.tool not in ["global_news"] and not args.ticker:
        parser.error(f"Ticker is required for {args.tool}")

    # Handle compare mode
    if args.compare:
        vendors = [v.strip() for v in args.compare.split(",")]
        results = {}

        for vendor in vendors:
            args.vendor = vendor
            console.print(f"\n[bold blue]Testing {args.tool} with vendor: {vendor}[/bold blue]")
            try:
                result = run_tool(args.tool, args)
                results[vendor] = result
                console.print(f"[green]✓ {vendor} succeeded[/green]")
            except Exception as e:
                results[vendor] = f"ERROR: {e}"
                console.print(f"[red]✗ {vendor} failed: {e}[/red]")

        # Display comparison
        console.print("\n" + "=" * 80)
        for vendor, result in results.items():
            console.print(Panel(
                str(result)[:2000] + ("..." if len(str(result)) > 2000 else ""),
                title=f"[bold]{vendor}[/bold]",
                border_style="blue"
            ))

        # Save if output specified
        if args.output:
            with open(args.output, "w") as f:
                for vendor, result in results.items():
                    f.write(f"\n{'=' * 40}\n")
                    f.write(f"VENDOR: {vendor}\n")
                    f.write(f"{'=' * 40}\n\n")
                    f.write(str(result))
                    f.write("\n\n")
            console.print(f"\n[green]Results saved to {args.output}[/green]")

        return

    # Single vendor mode
    if not args.vendor:
        # Use first available vendor as default
        args.vendor = TOOL_VENDORS[args.tool][0]
        console.print(f"[dim]Using default vendor: {args.vendor}[/dim]")

    # Validate vendor
    if args.vendor not in TOOL_VENDORS[args.tool]:
        console.print(f"[red]Error: Vendor '{args.vendor}' not available for {args.tool}[/red]")
        console.print(f"[yellow]Available vendors: {', '.join(TOOL_VENDORS[args.tool])}[/yellow]")
        return

    # Show what we're doing
    info_table = Table(show_header=False, box=None)
    info_table.add_column("Key", style="cyan")
    info_table.add_column("Value", style="white")
    info_table.add_row("Tool", args.tool)
    info_table.add_row("Vendor", args.vendor)
    if args.ticker:
        info_table.add_row("Ticker", args.ticker)
    info_table.add_row("Date", args.date or datetime.datetime.now().strftime("%Y-%m-%d"))

    console.print(Panel(info_table, title="[bold]Test Configuration[/bold]", border_style="green"))

    # Run the tool
    try:
        console.print("\n[bold]Running...[/bold]\n")
        result = run_tool(args.tool, args)

        if args.raw:
            print(result)
        else:
            # Try to render as markdown if it looks like markdown
            if isinstance(result, str) and ("#" in result or "*" in result or "|" in result):
                console.print(Markdown(result))
            else:
                console.print(str(result))

        # Save if output specified
        if args.output:
            with open(args.output, "w") as f:
                f.write(str(result))
            console.print(f"\n[green]Result saved to {args.output}[/green]")

        # Show result stats
        console.print(f"\n[dim]Result length: {len(str(result))} characters[/dim]")

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")
        sys.exit(1)


if __name__ == "__main__":
    main()
