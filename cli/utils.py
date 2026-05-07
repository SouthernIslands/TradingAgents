import questionary
from typing import List, Optional, Tuple, Dict

from cli.models import AnalystType

ANALYST_ORDER = [
    ("Market Analyst", AnalystType.MARKET),
    ("Social Media Analyst", AnalystType.SOCIAL),
    ("News Analyst", AnalystType.NEWS),
    ("Fundamentals Analyst", AnalystType.FUNDAMENTALS),
]


def get_ticker() -> str:
    """Prompt the user to enter a ticker symbol."""
    ticker = questionary.text(
        "Enter the ticker symbol to analyze:",
        validate=lambda x: len(x.strip()) > 0 or "Please enter a valid ticker symbol.",
        style=questionary.Style(
            [
                ("text", "fg:green"),
                ("highlighted", "noinherit"),
            ]
        ),
    ).ask()

    if not ticker:
        console.print("\n[red]No ticker symbol provided. Exiting...[/red]")
        exit(1)

    return ticker.strip().upper()


def get_analysis_date() -> str:
    """Prompt the user to enter a date in YYYY-MM-DD format."""
    import re
    from datetime import datetime

    def validate_date(date_str: str) -> bool:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            return False
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
            return True
        except ValueError:
            return False

    date = questionary.text(
        "Enter the analysis date (YYYY-MM-DD):",
        validate=lambda x: validate_date(x.strip())
        or "Please enter a valid date in YYYY-MM-DD format.",
        style=questionary.Style(
            [
                ("text", "fg:green"),
                ("highlighted", "noinherit"),
            ]
        ),
    ).ask()

    if not date:
        console.print("\n[red]No date provided. Exiting...[/red]")
        exit(1)

    return date.strip()


def select_analysts() -> List[AnalystType]:
    """Select analysts using an interactive checkbox."""
    choices = questionary.checkbox(
        "Select Your [Analysts Team]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in ANALYST_ORDER
        ],
        instruction="\n- Press Space to select/unselect analysts\n- Press 'a' to select/unselect all\n- Press Enter when done",
        validate=lambda x: len(x) > 0 or "You must select at least one analyst.",
        style=questionary.Style(
            [
                ("checkbox-selected", "fg:green"),
                ("selected", "fg:green noinherit"),
                ("highlighted", "noinherit"),
                ("pointer", "noinherit"),
            ]
        ),
    ).ask()

    if not choices:
        console.print("\n[red]No analysts selected. Exiting...[/red]")
        exit(1)

    return choices


def select_research_depth() -> int:
    """Select research depth using an interactive selection."""

    # Define research depth options with their corresponding values
    DEPTH_OPTIONS = [
        ("Shallow - Quick research, few debate and strategy discussion rounds", 1),
        ("Medium - Middle ground, moderate debate rounds and strategy discussion", 3),
        ("Deep - Comprehensive research, in depth debate and strategy discussion", 5),
    ]

    choice = questionary.select(
        "Select Your [Research Depth]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in DEPTH_OPTIONS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:yellow noinherit"),
                ("highlighted", "fg:yellow noinherit"),
                ("pointer", "fg:yellow noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No research depth selected. Exiting...[/red]")
        exit(1)

    return choice


def select_shallow_thinking_agent(provider) -> str:
    """Select shallow thinking llm engine using an interactive selection."""

    # Define shallow thinking llm engine options with their corresponding model names
    SHALLOW_AGENT_OPTIONS = {
        "openai": [
            ("GPT-5-mini - Successor to gpt-4o-mini ($0.25/$2.00/M)", "gpt-5-mini"),
            ("GPT-4o-mini - Fast and efficient for quick tasks ($0.15/$0.60/M)", "gpt-4o-mini"),
            ("GPT-4.1-nano - Cheapest OpenAI option ($0.10/$0.40/M)", "gpt-4.1-nano"),
            ("GPT-4.1-mini - Compact model with good performance", "gpt-4.1-mini"),
            ("GPT-4o - Standard model with solid capabilities", "gpt-4o"),
        ],
        "anthropic": [
            ("Claude Haiku 3.5 - Fast inference and standard capabilities", "claude-3-5-haiku-latest"),
            ("Claude Sonnet 3.5 - Highly capable standard model", "claude-3-5-sonnet-latest"),
            ("Claude Sonnet 3.7 - Exceptional hybrid reasoning and agentic capabilities", "claude-3-7-sonnet-latest"),
            ("Claude Sonnet 4 - High performance and excellent reasoning", "claude-sonnet-4-0"),
        ],
        "gemini": [
            ("Gemini 3 Flash - Pro-grade reasoning at flash speed (Dec 2025) ⭐", "gemini-3-flash-preview"),
            ("Gemini 2.5 Flash (Sep 2025) - 50% less verbose, fixes table bug ($0.30/$2.50/M)", "gemini-2.5-flash-preview-09-2025"),
            ("Gemini 2.5 Flash - Best price-performance ($0.30/$2.50/M)", "gemini-2.5-flash"),
            ("Gemini 2.5 Flash-Lite - Cheapest option, no thinking ($0.10/$0.40/M)", "gemini-2.5-flash-lite"),
            ("Gemini 2.0 Flash - Fast with strong retrieval + reasoning", "gemini-2.0-flash"),
        ],
        "deepseek": [
            ("DeepSeek V4 Flash - Fast/value model, 1M context ($0.14/$0.28/M, cache-hit input $0.0028/M)", "deepseek-v4-flash"),
            ("DeepSeek Chat - Legacy V4 Flash non-thinking alias; retires 2026-07-24", "deepseek-chat"),
        ],
        "openrouter": [
            ("Meta: Llama 4 Scout", "meta-llama/llama-4-scout:free"),
            ("Meta: Llama 3.3 8B Instruct - Lightweight and ultra-fast", "meta-llama/llama-3.3-8b-instruct:free"),
            ("Google Gemini 2.0 Flash - Fast time to first token", "google/gemini-2.0-flash-exp:free"),
        ],
        "ollama": [
            ("llama3.1 local", "llama3.1"),
            ("llama3.2 local", "llama3.2"),
        ]
    }

    provider_key = provider.lower()
    if provider_key == "google":
        provider_key = "gemini"

    choice = questionary.select(
        "Select Your [Quick-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in SHALLOW_AGENT_OPTIONS[provider_key]
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print(
            "\n[red]No shallow thinking llm engine selected. Exiting...[/red]"
        )
        exit(1)

    return choice


def select_deep_thinking_agent(provider) -> str:
    """Select deep thinking llm engine using an interactive selection."""

    # Define deep thinking llm engine options with their corresponding model names
    DEEP_AGENT_OPTIONS = {
        "openai": [
            ("o4-mini - Compact reasoning model ($1.10/$4.40/M)", "o4-mini"),
            ("o3-mini - Advanced reasoning model (lightweight)", "o3-mini"),
            ("o3 - Full advanced reasoning model", "o3"),
            ("o1 - Premier reasoning and problem-solving model", "o1"),
            ("GPT-5.4 - OpenAI frontier model ($2.50/$15.00/M, 1.05M context)", "gpt-5.4"),
            ("GPT-5.1 - Latest reasoning with dynamic thinking (Nov 2025)", "gpt-5.1"),
            ("GPT-4o - Standard model with solid capabilities", "gpt-4o"),
        ],
        "anthropic": [
            ("Claude Haiku 3.5 - Fast inference and standard capabilities", "claude-3-5-haiku-latest"),
            ("Claude Sonnet 3.5 - Highly capable standard model", "claude-3-5-sonnet-latest"),
            ("Claude Sonnet 3.7 - Exceptional hybrid reasoning and agentic capabilities", "claude-3-7-sonnet-latest"),
            ("Claude Sonnet 4 - High performance and excellent reasoning", "claude-sonnet-4-0"),
            ("Claude Opus 4 - Most powerful Anthropic model", "claude-opus-4-0"),
        ],
        "gemini": [
            ("Gemini 3 Flash - Pro-grade reasoning at flash speed (Dec 2025) ⭐", "gemini-3-flash-preview"),
            ("Gemini 3 Pro - Latest flagship, beat GPT-5 Pro on 19/20 benchmarks (Nov 2025)", "gemini-3-pro-preview"),
            ("Gemini 2.5 Pro - High-performance thinking ($1.25/$10.00/M, <=200k prompt)", "gemini-2.5-pro"),
            ("Gemini 2.0 Flash Thinking - Fast structured reasoning", "gemini-2.0-flash-thinking-exp-01-21"),
        ],
        "deepseek": [
            ("DeepSeek V4 Pro - Flagship reasoning model, 1M context ($0.435/$0.87/M promo)", "deepseek-v4-pro"),
            ("DeepSeek V4 Flash - Best value reasoning-capable model ($0.14/$0.28/M)", "deepseek-v4-flash"),
            ("DeepSeek Reasoner - Legacy V4 Flash thinking alias; retires 2026-07-24", "deepseek-reasoner"),
            ("DeepSeek Chat - Legacy V4 Flash non-thinking alias; retires 2026-07-24", "deepseek-chat"),
        ],
        "openrouter": [
            ("DeepSeek R1 - Chain-of-thought reasoning", "deepseek/deepseek-r1:free"),
            ("DeepSeek V3 - 685B-parameter MoE model", "deepseek/deepseek-chat-v3-0324:free"),
        ],
        "ollama": [
            ("llama3.1 local", "llama3.1"),
            ("qwen3", "qwen3"),
        ]
    }
    
    provider_key = provider.lower()
    if provider_key == "google":
        provider_key = "gemini"

    choice = questionary.select(
        "Select Your [Deep-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in DEEP_AGENT_OPTIONS[provider_key]
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No deep thinking llm engine selected. Exiting...[/red]")
        exit(1)

    return choice

def select_llm_provider() -> tuple[str, str]:
    """Select the LLM provider/api url using interactive selection."""
    # Define provider options with their corresponding endpoints and slugs
    BASE_URLS = [
        ("OpenAI", "openai", "https://api.openai.com/v1"),
        ("Anthropic", "anthropic", "https://api.anthropic.com/"),
        ("Gemini (Google AI Studio)", "gemini", "https://generativelanguage.googleapis.com/v1"),
        ("DeepSeek", "deepseek", "https://api.deepseek.com/v1"),
        ("Openrouter", "openrouter", "https://openrouter.ai/api/v1"),
        ("Ollama", "ollama", "http://localhost:11434/v1"),        
    ]
    
    choice = questionary.select(
        "Select your LLM Provider:",
        choices=[
            questionary.Choice(display, value=(display, slug, url))
            for display, slug, url in BASE_URLS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()
    
    if choice is None:
        console.print("\n[red]no LLM provider selected. Exiting...[/red]")
        exit(1)
    
    display_name, slug, url = choice
    print(f"You selected: {display_name}\tURL: {url}")
    
    return slug, url
