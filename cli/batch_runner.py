#!/usr/bin/env python3
"""
Batch Runner for TradingAgents
==============================

Run multiple stock analyses programmatically for temperature reproducibility testing.

Usage:
    # Single stock, multiple runs (test reproducibility)
    python -m cli.batch_runner --ticker AAPL --date 2025-12-12 --runs 5

    # Multiple stocks, single run each
    python -m cli.batch_runner --tickers AAPL,NVDA,TSLA --date 2025-12-12

    # Full configuration
    python -m cli.batch_runner --ticker AAPL --date 2025-12-12 --runs 3 \
        --provider deepseek --quick-model deepseek-v4-flash --deep-model deepseek-v4-pro --exploration-model deepseek-v4-flash \
        --depth 3 --parallel

    # Using config file
    python -m cli.batch_runner --config batch_config.json
"""

import argparse
import datetime
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from pathlib import Path
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
load_dotenv()

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.layout import Layout

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

console = Console()


# Provider to backend URL mapping
PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/",
    "gemini": "https://generativelanguage.googleapis.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

# Default models per provider
DEFAULT_MODELS = {
    "openai": {"quick": "gpt-5-mini", "deep": "o4-mini"},
    "anthropic": {"quick": "claude-3-5-haiku-latest", "deep": "claude-sonnet-4-0"},
    "gemini": {"quick": "gemini-2.5-flash-preview-09-2025", "deep": "gemini-3-pro-preview"},  # Sep 2025 preview fixes table bug
    "deepseek": {"quick": "deepseek-v4-flash", "deep": "deepseek-v4-pro"},
    "openrouter": {"quick": "google/gemini-2.0-flash-exp:free", "deep": "deepseek/deepseek-r1:free"},
    "ollama": {"quick": "llama3.2", "deep": "llama3.1"},
}


def setup_worker_logger(run_id: str, log_file: Path) -> logging.Logger:
    """Setup a logger for a worker process that writes to a file."""
    logger = logging.getLogger(f"worker_{run_id}")
    logger.setLevel(logging.DEBUG)

    # Clear existing handlers
    logger.handlers = []

    # File handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def extract_content_string(content):
    """Extract string content from various message formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Handle Anthropic's list format
        text_parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif item.get("type") == "tool_use":
                    text_parts.append(f"[Tool: {item.get('name', 'unknown')}]")
            else:
                text_parts.append(str(item))
        return " ".join(text_parts)
    return str(content)


def run_single_analysis(
    ticker: str,
    date: str,
    config: Dict[str, Any],
    analysts: List[str],
    run_id: str,
    output_dir: Path,
    progress_dict: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Run a single analysis and return results."""
    start_time = time.time()

    # Create run-specific output directory
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report_dir = run_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # Setup logger for this worker
    log_file = run_dir / "run.log"
    logger = setup_worker_logger(run_id, log_file)

    # Enable LLM call logging (same as cli/main.py)
    config["debug_llm_logging"] = True
    config["debug_llm_log_dir"] = str(run_dir)

    # Emit message_tool.log transcript (same format as cli.main)
    message_log_file = run_dir / "message_tool.log"
    message_log_file.write_text("", encoding="utf-8")

    def _timestamp() -> str:
        return datetime.datetime.now().strftime("%H:%M:%S")

    def _append_message_log(line: str) -> None:
        with open(message_log_file, "a", encoding="utf-8") as f:
            f.write(f"{line}\n")

    def log_message(message_type: str, content: str) -> None:
        content = (content or "").replace("\n", " ")
        _append_message_log(f"{_timestamp()} [{message_type}] {content}")

    def log_tool_call(tool_name: str, args: Any) -> None:
        if isinstance(args, dict):
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
        else:
            args_str = "" if args is None else str(args)
        _append_message_log(f"{_timestamp()} [Tool Call] {tool_name}({args_str})")

    log_message("System", f"Selected ticker: {ticker}")
    log_message("System", f"Analysis date: {date}")
    log_message("System", f"Selected analysts: {', '.join(analysts)}")

    logger.info(f"{'='*60}")
    logger.info(f"Starting analysis: {ticker} @ {date}")
    logger.info(f"Provider: {config.get('llm_provider')}")
    logger.info(f"Quick Model: {config.get('quick_think_llm')}")
    logger.info(f"Exploration Model: {config.get('exploration_think_llm') or config.get('quick_think_llm')}")
    logger.info(f"Deep Model: {config.get('deep_think_llm')}")
    logger.info(f"Temperatures: retrieval={config.get('retrieval_temperature')}, "
                f"exploration={config.get('exploration_temperature')}, "
                f"decision={config.get('decision_temperature')}")
    logger.info(f"{'='*60}")

    # Update progress dict if provided (for parallel tracking)
    if progress_dict is not None:
        progress_dict[run_id] = {"status": "running", "stage": "initializing"}

    graph = None  # Initialize for cleanup in finally block
    try:
        # Initialize graph
        logger.info("Initializing TradingAgentsGraph...")
        if progress_dict is not None:
            progress_dict[run_id] = {"status": "running", "stage": "init_graph"}
        graph = TradingAgentsGraph(analysts, config=config, debug=False)

        # Create initial state
        logger.info("Creating initial state...")
        init_state = graph.propagator.create_initial_state(ticker, date)
        args = graph.propagator.get_graph_args()

        # Run analysis
        logger.info("Starting graph execution...")
        if progress_dict is not None:
            progress_dict[run_id] = {"status": "running", "stage": "analyzing"}

        trace = []
        chunk_count = 0
        for chunk in graph.graph.stream(init_state, **args):
            chunk_count += 1
            trace.append(chunk)

            # Capture message/tool-call transcript (like cli.main)
            if chunk.get("messages"):
                last_message = chunk["messages"][-1]
                if hasattr(last_message, "content"):
                    content = extract_content_string(last_message.content)
                    msg_type = "Reasoning"
                else:
                    content = str(last_message)
                    msg_type = "System"

                log_message(msg_type, content)

                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        if isinstance(tool_call, dict):
                            log_tool_call(
                                tool_call.get("name", "unknown"),
                                tool_call.get("args", {}),
                            )
                        else:
                            log_tool_call(
                                getattr(tool_call, "name", "unknown"),
                                getattr(tool_call, "args", {}),
                            )

            # Log progress for key stages
            if "market_report" in chunk and chunk["market_report"]:
                logger.info("Market analysis completed")
            if "sentiment_report" in chunk and chunk["sentiment_report"]:
                logger.info("Sentiment analysis completed")
            if "news_report" in chunk and chunk["news_report"]:
                logger.info("News analysis completed")
            if "fundamentals_report" in chunk and chunk["fundamentals_report"]:
                logger.info("Fundamentals analysis completed")
            if "investment_debate_state" in chunk:
                logger.info("Investment debate completed")
            if "trader_investment_plan" in chunk:
                logger.info("Trader plan completed")
            if "risk_debate_state" in chunk:
                logger.info("Risk debate completed")
            if "final_trade_decision" in chunk:
                logger.info("Final decision reached")

        logger.info(f"Graph execution completed with {chunk_count} chunks")

        # Get final state
        final_state = trace[-1] if trace else {}

        # Extract and save reports
        reports = {}
        report_keys = [
            "market_report", "sentiment_report", "news_report",
            "fundamentals_report", "investment_debate_state",
            "trader_investment_plan", "risk_debate_state", "final_trade_decision"
        ]

        for key in report_keys:
            if key in final_state and final_state[key]:
                content = extract_content(final_state[key])
                reports[key] = content

                # Save individual report
                with open(report_dir / f"{key}.md", "w") as f:
                    f.write(content)
                logger.info(f"Saved report: {key}.md")

        # Get final decision
        decision = None
        if "final_trade_decision" in final_state:
            decision = graph.process_signal(final_state["final_trade_decision"])
            logger.info(f"Final decision: {decision}")

        elapsed = time.time() - start_time

        result = {
            "run_id": run_id,
            "ticker": ticker,
            "date": date,
            "status": "success",
            "elapsed_seconds": elapsed,
            "decision": decision,
            "reports": reports,
            "config": {
                "provider": config.get("llm_provider"),
                "quick_model": config.get("quick_think_llm"),
                "exploration_model": config.get("exploration_think_llm") or config.get("quick_think_llm"),
                "deep_model": config.get("deep_think_llm"),
                "retrieval_temp": config.get("retrieval_temperature"),
                "exploration_temp": config.get("exploration_temperature"),
                "decision_temp": config.get("decision_temperature"),
            }
        }

        # Save run metadata
        with open(run_dir / "metadata.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        logger.info(f"{'='*60}")
        logger.info(f"COMPLETED in {elapsed:.1f}s")
        logger.info(f"Decision: {decision}")
        logger.info(f"{'='*60}")

        if progress_dict is not None:
            progress_dict[run_id] = {"status": "completed", "elapsed": elapsed, "decision": str(decision)}

        return result

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"FAILED after {elapsed:.1f}s: {e}")
        import traceback
        logger.error(traceback.format_exc())
        log_message("System", f"FAILED after {elapsed:.1f}s: {e}")

        error_result = {
            "run_id": run_id,
            "ticker": ticker,
            "date": date,
            "status": "error",
            "error": str(e),
            "elapsed_seconds": elapsed,
        }

        with open(run_dir / "error.json", "w") as f:
            json.dump(error_result, f, indent=2)

        if progress_dict is not None:
            progress_dict[run_id] = {"status": "error", "error": str(e)}

        return error_result

    finally:
        # Cleanup ChromaDB collections to free memory
        if graph is not None:
            try:
                graph.cleanup()
                logger.info("Cleaned up ChromaDB collections")
            except Exception as cleanup_error:
                logger.warning(f"Cleanup failed: {cleanup_error}")


def extract_content(value) -> str:
    """Extract string content from various formats."""
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        # Handle debate state dicts
        parts = []
        for k, v in value.items():
            if v and isinstance(v, str):
                parts.append(f"### {k}\n{v}")
        return "\n\n".join(parts)
    elif isinstance(value, list):
        text_parts = []
        for item in value:
            if isinstance(item, dict) and item.get('type') == 'text':
                text_parts.append(item.get('text', ''))
            else:
                text_parts.append(str(item))
        return ' '.join(text_parts)
    return str(value)


def run_batch_sequential(
    tasks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run analyses sequentially with a progress bar."""
    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        main_task = progress.add_task(
            f"[cyan]Running {len(tasks)} analyses...",
            total=len(tasks)
        )

        for task in tasks:
            run_id = task["run_id"]
            progress.update(main_task, description=f"[cyan]Running {run_id}...")

            result = run_single_analysis(**task)
            results.append(result)

            # Show result status
            status = result.get("status", "unknown")
            if status == "success":
                decision = result.get("decision", {})
                if isinstance(decision, dict):
                    action = decision.get("action", "N/A")
                else:
                    action = str(decision)
                console.print(f"  [green]✓[/green] {run_id}: {action} ({result.get('elapsed_seconds', 0):.1f}s)")
            else:
                console.print(f"  [red]✗[/red] {run_id}: {result.get('error', 'Unknown error')}")

            progress.advance(main_task)

    return results


def run_batch_parallel(
    tasks: List[Dict[str, Any]],
    max_workers: int = 3,
) -> List[Dict[str, Any]]:
    # NOTE: Parallel mode is currently experimental/untested in this repo.
    # Entry point: pass the `--parallel` / `-p` CLI flag.
    # TODO: Fix/validate end-to-end behavior later.
    """Run analyses in parallel with a live progress display."""
    results = []

    # Use multiprocessing Manager for shared state
    manager = Manager()
    progress_dict = manager.dict()

    # Initialize all tasks as pending
    for task in tasks:
        progress_dict[task["run_id"]] = {"status": "pending"}

    # Add progress_dict to each task
    tasks_with_progress = []
    for task in tasks:
        task_copy = task.copy()
        task_copy["progress_dict"] = progress_dict
        tasks_with_progress.append(task_copy)

    def create_status_table() -> Table:
        """Create a status table for all tasks."""
        table = Table(title="Parallel Execution Status", box=None, padding=(0, 1))
        table.add_column("Run ID", style="cyan", width=20)
        table.add_column("Status", width=12)
        table.add_column("Stage/Result", width=40)

        for task in tasks:
            run_id = task["run_id"]
            info = dict(progress_dict.get(run_id, {"status": "pending"}))
            status = info.get("status", "pending")

            if status == "pending":
                status_str = "[dim]pending[/dim]"
                detail = ""
            elif status == "running":
                status_str = "[yellow]running[/yellow]"
                detail = info.get("stage", "")
            elif status == "completed":
                status_str = "[green]completed[/green]"
                elapsed = info.get("elapsed", 0)
                decision = info.get("decision", "N/A")
                detail = f"{decision} ({elapsed:.1f}s)"
            elif status == "error":
                status_str = "[red]error[/red]"
                detail = info.get("error", "")[:35]
            else:
                status_str = status
                detail = ""

            table.add_row(run_id, status_str, detail)

        return table

    console.print(f"\n[bold]Starting {len(tasks)} parallel analyses with {max_workers} workers...[/bold]\n")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_single_analysis, **task): task for task in tasks_with_progress}

        # Live display that updates while tasks run
        completed_count = 0
        with Live(create_status_table(), console=console, refresh_per_second=2) as live:
            while completed_count < len(futures):
                # Update the display
                live.update(create_status_table())

                # Check for completed futures (non-blocking)
                for future in list(futures.keys()):
                    if future.done() and future not in [f for f, _ in [(f, results.append(f.result())) for f in futures if f.done() and f.result() not in results]]:
                        pass

                # Count completed
                completed_count = sum(1 for info in progress_dict.values() if dict(info).get("status") in ["completed", "error"])

                time.sleep(0.5)

        # Collect all results
        for future in as_completed(futures):
            try:
                result = future.result()
                if result not in results:
                    results.append(result)
            except Exception as e:
                task = futures[future]
                results.append({
                    "run_id": task["run_id"],
                    "status": "error",
                    "error": str(e),
                })

    return results


def generate_summary(results: List[Dict[str, Any]], output_dir: Path) -> str:
    """Generate a summary comparing all runs."""
    summary_lines = [
        "# Batch Analysis Summary",
        f"\nGenerated: {datetime.datetime.now().isoformat()}",
        f"\nTotal runs: {len(results)}",
        "",
        "## Results Overview",
        "",
        "| Run | Ticker | Date | Status | Decision | Time (s) |",
        "|-----|--------|------|--------|----------|----------|",
    ]

    decisions = []
    for r in results:
        decision = r.get("decision", "N/A")
        # Handle various decision formats
        if isinstance(decision, dict):
            decision = decision.get("action", "N/A")
        elif isinstance(decision, list):
            # Handle Anthropic's list format: [{'type': 'text', 'text': 'HOLD', ...}]
            decision = extract_content_string(decision)
        elif decision is None:
            decision = "N/A"
        else:
            decision = str(decision)
        
        # Clean up decision string (remove extra whitespace)
        decision = decision.strip() if isinstance(decision, str) else str(decision)
        decisions.append(decision)

        summary_lines.append(
            f"| {r.get('run_id', 'N/A')} | {r.get('ticker', 'N/A')} | "
            f"{r.get('date', 'N/A')} | {r.get('status', 'N/A')} | "
            f"{decision} | {r.get('elapsed_seconds', 0):.1f} |"
        )

    # Reproducibility analysis
    summary_lines.extend([
        "",
        "## Reproducibility Analysis",
        "",
    ])

    unique_decisions = set(str(d) for d in decisions if d != "N/A")
    if len(unique_decisions) == 1:
        summary_lines.append(f"✅ **All runs produced the same decision**: {list(unique_decisions)[0]}")
    else:
        summary_lines.append(f"⚠️ **Decisions varied across runs**: {unique_decisions}")
        summary_lines.append("")
        summary_lines.append("Decision distribution:")
        for d in unique_decisions:
            count = sum(1 for x in decisions if str(x) == d)
            summary_lines.append(f"  - {d}: {count}/{len(results)} runs")

    # Config info
    if results and results[0].get("config"):
        cfg = results[0]["config"]
        summary_lines.extend([
            "",
            "## Configuration",
            "",
            f"- Provider: {cfg.get('provider')}",
            f"- Quick Model: {cfg.get('quick_model')}",
            f"- Exploration Model: {cfg.get('exploration_model')}",
            f"- Deep Model: {cfg.get('deep_model')}",
            f"- Retrieval Temperature: {cfg.get('retrieval_temp')}",
            f"- Exploration Temperature: {cfg.get('exploration_temp')}",
            f"- Decision Temperature: {cfg.get('decision_temp')}",
        ])

    summary = "\n".join(summary_lines)

    # Save summary
    with open(output_dir / "summary.md", "w") as f:
        f.write(summary)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Batch runner for TradingAgents analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input options
    parser.add_argument("--ticker", "-t", type=str, help="Single ticker symbol (e.g., AAPL)")
    parser.add_argument("--tickers", type=str, help="Comma-separated tickers (e.g., AAPL,NVDA,TSLA)")
    parser.add_argument("--date", "-d", type=str, default=datetime.datetime.now().strftime("%Y-%m-%d"),
                        help="Analysis date (YYYY-MM-DD)")
    parser.add_argument("--config", "-c", type=str, help="Path to JSON config file")

    # Run options
    parser.add_argument("--runs", "-r", type=int, default=1, help="Number of runs per ticker")
    # NOTE: Parallel mode is experimental/untested; use `--parallel` / `-p` to enable (we'll fix it later).
    parser.add_argument("--parallel", "-p", action="store_true", help="Run in parallel")
    parser.add_argument("--workers", "-w", type=int, default=3, help="Max parallel workers")

    # LLM options
    parser.add_argument("--provider", type=str, choices=list(PROVIDER_URLS.keys()),
                        help="LLM provider")
    parser.add_argument("--quick-model", type=str, help="Quick thinking model")
    parser.add_argument("--exploration-model", type=str, help="Exploration (debate/trader) model; defaults to quick model")
    parser.add_argument("--deep-model", type=str, help="Deep thinking model")

    # Analysis options
    parser.add_argument("--depth", type=int, default=1, choices=[1, 3, 5],
                        help="Research depth (1=shallow, 3=medium, 5=deep)")
    parser.add_argument("--analysts", type=str, default="market,social,news,fundamentals",
                        help="Comma-separated analysts (market,social,news,fundamentals)")

    # Temperature options (for testing)
    parser.add_argument("--retrieval-temp", type=float, help="Retrieval temperature")
    parser.add_argument("--exploration-temp", type=float, help="Exploration temperature")
    parser.add_argument("--decision-temp", type=float, help="Decision temperature")

    # Output options
    parser.add_argument("--output", "-o", type=str, help="Output directory")

    args = parser.parse_args()

    # Load config file if provided
    file_config = {}
    if args.config:
        with open(args.config) as f:
            file_config = json.load(f)

    # Determine tickers
    tickers = []
    if args.ticker:
        tickers = [args.ticker.upper()]
    elif args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    elif "tickers" in file_config:
        tickers = file_config["tickers"]
    else:
        parser.error("Must provide --ticker or --tickers")

    # Build config
    config = DEFAULT_CONFIG.copy()

    # Apply file config
    config.update(file_config.get("config", {}))

    # Apply CLI overrides
    provider = args.provider or file_config.get("provider") or config.get("llm_provider", "openai")
    config["llm_provider"] = provider
    config["backend_url"] = PROVIDER_URLS.get(provider, PROVIDER_URLS["openai"])

    defaults = DEFAULT_MODELS.get(provider, DEFAULT_MODELS["openai"])
    config["quick_think_llm"] = args.quick_model or file_config.get("quick_model") or defaults["quick"]
    config["exploration_think_llm"] = (
        args.exploration_model
        or file_config.get("exploration_model")
        or config.get("exploration_think_llm")
    )
    config["deep_think_llm"] = args.deep_model or file_config.get("deep_model") or defaults["deep"]

    config["max_debate_rounds"] = args.depth
    config["max_risk_discuss_rounds"] = args.depth

    # Temperature overrides
    if args.retrieval_temp is not None:
        config["retrieval_temperature"] = args.retrieval_temp
    if args.exploration_temp is not None:
        config["exploration_temperature"] = args.exploration_temp
    if args.decision_temp is not None:
        config["decision_temperature"] = args.decision_temp

    # Parse analysts
    analysts = [a.strip() for a in args.analysts.split(",")]

    # Setup output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output) if args.output else Path(config["results_dir"]) / "batch" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save batch config
    batch_config = {
        "tickers": tickers,
        "date": args.date,
        "runs": args.runs,
        "parallel": args.parallel,
        "config": config,
        "analysts": analysts,
    }
    with open(output_dir / "batch_config.json", "w") as f:
        json.dump(batch_config, f, indent=2, default=str)

    # Build task list
    tasks = []
    for ticker in tickers:
        for run_num in range(1, args.runs + 1):
            run_id = f"{ticker}_run{run_num:03d}" if args.runs > 1 else ticker
            task_config = config.copy()
            task_config["run_id"] = run_id  # For isolated memory per run
            tasks.append({
                "ticker": ticker,
                "date": args.date,
                "config": task_config,
                "analysts": analysts,
                "run_id": run_id,
                "output_dir": output_dir,
            })

    # Display configuration panel
    config_table = Table(show_header=False, box=None, padding=(0, 2))
    config_table.add_column("Key", style="cyan")
    config_table.add_column("Value", style="white")
    config_table.add_row("Tickers", ", ".join(tickers))
    config_table.add_row("Date", args.date)
    config_table.add_row("Runs per ticker", str(args.runs))
    config_table.add_row("Total tasks", str(len(tasks)))
    config_table.add_row("Mode", "[yellow]Parallel[/yellow]" if args.parallel else "[green]Sequential[/green]")
    config_table.add_row("Provider", provider)
    config_table.add_row("Quick Model", config['quick_think_llm'])
    config_table.add_row("Exploration Model", config.get("exploration_think_llm") or config["quick_think_llm"])
    config_table.add_row("Deep Model", config['deep_think_llm'])
    config_table.add_row("Temperatures", f"retrieval={config['retrieval_temperature']}, "
                         f"exploration={config['exploration_temperature']}, "
                         f"decision={config['decision_temperature']}")
    config_table.add_row("Output", str(output_dir))

    console.print(Panel(config_table, title="[bold]TradingAgents Batch Runner[/bold]", border_style="green"))

    # Run analyses
    start_time = time.time()
    if args.parallel:
        results = run_batch_parallel(tasks, args.workers)
    else:
        results = run_batch_sequential(tasks)

    total_time = time.time() - start_time

    # Generate summary
    summary = generate_summary(results, output_dir)

    # Display completion panel
    console.print()
    completion_table = Table(show_header=False, box=None, padding=(0, 2))
    completion_table.add_column("Key", style="cyan")
    completion_table.add_column("Value", style="white")
    completion_table.add_row("Total time", f"{total_time:.1f}s")
    completion_table.add_row("Results saved to", str(output_dir))

    # Count success/error
    success_count = sum(1 for r in results if r.get("status") == "success")
    error_count = sum(1 for r in results if r.get("status") == "error")
    completion_table.add_row("Success", f"[green]{success_count}[/green]")
    if error_count > 0:
        completion_table.add_row("Errors", f"[red]{error_count}[/red]")

    console.print(Panel(completion_table, title="[bold]Batch Complete[/bold]", border_style="green"))

    # Print summary
    console.print()
    console.print(Panel(summary, title="[bold]Summary[/bold]", border_style="blue"))

    # Remind about log files
    console.print()
    console.print("[dim]Detailed logs for each run are saved in:[/dim]")
    console.print(f"[dim]  {output_dir}/{{run_id}}/run.log[/dim]")
    console.print(f"[dim]  {output_dir}/{{run_id}}/message_tool.log[/dim]")
    console.print(f"[dim]  {output_dir}/{{run_id}}/llm_calls.log[/dim]")


if __name__ == "__main__":
    main()
