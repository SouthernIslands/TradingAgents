import os

# ==============================================================================
# TradingAgents Configuration - Updated May 1, 2026
# ==============================================================================
#
# LATEST MODEL RECOMMENDATIONS (Based on May 2026 provider docs):
#
# Quick Model (10 agents) - For fast, high-volume tasks:
#   - deepseek-v4-flash                  - $0.14/$0.28/M   - 1M ctx, fastest DeepSeek V4
#   - gemini-3-flash-preview             - Pro-grade reasoning at flash speed (Dec 2025) ⭐
#   - gemini-2.5-flash-lite              - $0.10/$0.40/M   - CHEAPEST, no thinking
#   - gemini-2.5-flash-preview-09-2025   - $0.30/$2.50/M   - 50% less verbose, fixes table bug
#   - gemini-2.5-flash                   - $0.30/$2.50/M   - Best price-performance (has thinking)
#   - gpt-5-mini                         - $0.25/$2.00/M   - Successor to gpt-4o-mini
#   - deepseek-chat                      - Legacy v4-flash non-thinking alias; retires 2026-07-24
#
# Deep Model (2 agents) - For reasoning tasks:
#   - deepseek-v4-pro         - $0.435/$0.87/M promo      - DeepSeek flagship, 1M ctx
#   - deepseek-v4-flash       - $0.14/$0.28/M             - Best value DeepSeek reasoning
#   - gemini-3-flash-preview   - Pro-grade reasoning at flash speed (Dec 2025) ⭐
#   - gemini-3-pro-preview     - $2.00/$12.00/M         - Google flagship (Nov 18, 2025)
#   - deepseek-reasoner        - Legacy v4-flash thinking alias; retires 2026-07-24
#   - o4-mini                  - $1.10/$4.40/M          - OpenAI compact reasoning (200K ctx)
#   - gpt-5.4                  - $2.50/$15.00/M         - OpenAI frontier model
#
# ==============================================================================


DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", "./results"),
    "data_dir": "/Users/yluo/Documents/Code/ScAI/FR1-data",
    "data_cache_dir": os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
        "dataflows/data_cache",
    ),

    # ===========================================================================
    # LLM SETTINGS - Configuration 1: Default (Balanced) ⚖️
    # ===========================================================================
    # Cost: ~$0.02-0.03 per symbol | Quality: Excellent | Speed: Fast
    # Best for: Reliable production use
    # ---------------------------------------------------------------------------
    "llm_provider": "openai",
    "deep_think_llm": "o4-mini",        # $1.10/$4.40/M - Compact reasoning (200K ctx)
    "quick_think_llm": "gpt-5-mini",    # $0.25/$2.00/M - Successor to gpt-4o-mini
    # Optional: use a stronger model for debate/trading (Tier 2) without upgrading analyst retrieval (Tier 1).
    # If unset/None, the exploration layer defaults to `quick_think_llm`.
    "exploration_think_llm": None,
    "news_llm": "gpt-5.4",              # Force OpenAI model for web search
    "backend_url": "https://api.openai.com/v1",

    # Output-length guardrail (mapped to provider-specific params at runtime):
    # - OpenAI/DeepSeek/Ollama/OpenRouter: `max_tokens`
    # - Anthropic: `max_tokens`
    # - Gemini: `max_output_tokens`
    # NOTE: This is an upper bound; providers/models will clamp or error if above their supported max output.
    "max_output_tokens": 256_000,

    # Runtime prompt/output hygiene to reduce token bloat (esp. padded markdown tables / large tool outputs).
    # Tune these if you hit quota or see "input_token_count" errors from Gemini.
    "llm_runtime": {
        # Conservative heuristic for estimating tokens from characters (lower => more conservative).
        "chars_per_token_estimate": 2.5,
        # Per-message caps (tool outputs are usually the biggest offenders).
        # NOTE: Tuned higher for large-context models (e.g., Gemini Pro) to reduce unnecessary truncation.
        "max_tool_output_chars": 250_000,
        "max_message_chars": 250_000,
        # Optional global caps per request (set smaller to reduce per-call token usage).
        # "max_input_chars": 200_000,
        # "max_input_tokens_estimate": 50_000,
        # Post-processing of model outputs before storing/propagating through the graph.
        # This helps when models emit huge padded markdown tables.
        # "max_output_chars": 80_000,
        "compact_markdown_tables": False,
        "warn_on_input_truncation": True,
        "warn_on_output_truncation": True,
    },

    # ===========================================================================
    # ALTERNATIVE CONFIGURATIONS (Uncomment to use)
    # ===========================================================================

    # ---------------------------------------------------------------------------
    # Configuration 2: Ultra-Budget (DeepSeek V4) 💰 - BEST VALUE - Updated May 2026!
    # ---------------------------------------------------------------------------
    # Cost: ~$0.005-0.01 per symbol | Quality: Rivals GPT-5 | Speed: Fast
    # Best for: High-volume analysis, cost optimization, agentic tasks
    # Setup: Requires DEEPSEEK_API_KEY environment variable
    # Pricing: V4 Flash $0.0028/M cache-hit input, $0.14/M cache-miss input, $0.28/M output
    #          V4 Pro promotional pricing $0.003625/M cache-hit input, $0.435/M cache-miss input, $0.87/M output
    # Features: 1M context, tool-use in thinking/non-thinking modes, 384K max output
    # Note: DeepSeek V4 thinking mode defaults to enabled, and temperature is ignored in thinking mode.
    #       deepseek-chat/deepseek-reasoner are compatibility aliases for V4 Flash until 2026-07-24.
    #       Tool-using analyst calls disable thinking by default because DeepSeek requires
    #       `reasoning_content` to be passed through every tool sub-turn when thinking is enabled.
    # ---------------------------------------------------------------------------
    # "llm_provider": "deepseek",
    # "deep_think_llm": "deepseek-v4-pro",       # DeepSeek V4 Pro flagship reasoning
    # "quick_think_llm": "deepseek-v4-flash",    # DeepSeek V4 Flash fast/value model
    # "exploration_think_llm": "deepseek-v4-flash",
    # "backend_url": "https://api.deepseek.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 3: Speed + Value (Gemini 2.5) ⚡
    # ---------------------------------------------------------------------------
    # Cost: ~$0.05-0.10 per symbol | Quality: Very good | Speed: Fastest
    # Best for: Fast iteration, long context windows (1M tokens)
    # Setup: Requires GEMINI_API_KEY or GOOGLE_API_KEY environment variable
    # ---------------------------------------------------------------------------
    # "llm_provider": "gemini",
    # "deep_think_llm": "gemini-2.5-pro",    # $1.25/$10.00/M - High-performance (<=200k prompt)
    # "quick_think_llm": "gemini-2.5-flash", # $0.30/$2.50/M - Best price-performance
    # "backend_url": "https://generativelanguage.googleapis.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 4: Gemini 2.5 Flash (Sep 2025 Preview) 🔧 - FIXES TABLE BUG
    # ---------------------------------------------------------------------------
    # Cost: ~$0.03-0.05 per symbol | Quality: Very good | Speed: Fastest
    # Best for: Avoiding markdown table padding bug, 50% less verbose output
    # Note: Sep 2025 preview has reduced verbosity and better token efficiency
    # ---------------------------------------------------------------------------
    # "llm_provider": "gemini",
    # "deep_think_llm": "gemini-2.5-flash",                  # $0.30/$2.50/M - For reasoning tasks
    # "quick_think_llm": "gemini-2.5-flash-preview-09-2025", # 50% less verbose!
    # "backend_url": "https://generativelanguage.googleapis.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 5: Maximum Quality (Gemini 3) 🏆 - NEW Nov 18, 2025!
    # ---------------------------------------------------------------------------
    # Cost: ~$0.03-0.05 per symbol | Quality: Best in class | Speed: Fast
    # Best for: Multimodal analysis, latest technology
    # Note: Beat GPT-5 Pro on 19/20 benchmarks! Currently in preview.
    # ---------------------------------------------------------------------------
    # "llm_provider": "gemini",
    # "deep_think_llm": "gemini-3-pro-preview",  # $2.00/$12.00/M - Latest flagship!
    # "quick_think_llm": "gemini-2.5-flash", # $0.30/$2.50/M - Best price-performance
    # "backend_url": "https://generativelanguage.googleapis.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 6: GPT-5.4 (OpenAI) 🚀
    # ---------------------------------------------------------------------------
    # Cost: ~$0.05-0.10 per symbol | Quality: Frontier | Speed: Optimized thinking
    # Best for: Coding, agentic tasks, long-context (1.05M tokens)
    # Features: 1.05M context, 128K output, configurable reasoning effort
    # Knowledge cutoff: August 31, 2025
    # ---------------------------------------------------------------------------
    # "llm_provider": "openai",
    # "deep_think_llm": "gpt-5.4",           # $2.50/$15/M - Frontier model
    # "quick_think_llm": "gpt-5-mini",       # $0.25/$2.00/M - Fast & efficient
    # "backend_url": "https://api.openai.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 7: GPT-5.4 Pro (OpenAI) 👑 - Maximum Quality
    # ---------------------------------------------------------------------------
    # Cost: Premium tier | Quality: Best OpenAI | Speed: Slower (deep thinking)
    # Best for: Difficult questions, maximum accuracy, complex reasoning
    # Note: Responses API only; not wired into TradingAgentsGraph's ChatOpenAI path yet.
    # ---------------------------------------------------------------------------
    # Do not use as a graph config until the OpenAI Responses API is supported here.

    # ===========================================================================
    # TEMPERATURE SETTINGS (3-Tier System)
    # ===========================================================================
    # Controls randomness/creativity of LLM outputs at each stage:
    #   - retrieval_temperature: Analysts fetching data (low = stable input)
    #   - exploration_temperature: Bull/Bear/Debators (low default = reproducible; raise for diversity)
    #   - decision_temperature: Research Manager/Risk Judge (low = reproducible)
    # ---------------------------------------------------------------------------
    "retrieval_temperature": 0.1,    # Tier 1: Data retrieval (0.1 for reproducibility)
    "exploration_temperature": 0.1,  # Tier 2: Opinion generation (raise to 0.3-0.5 for diversity)
    "decision_temperature": 0.0,     # Tier 3: Final decisions (0 for reproducibility)
    "deepseek_disable_thinking_for_tools": True,

    # ===========================================================================
    # DEBATE AND DISCUSSION SETTINGS
    # ===========================================================================
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,

    # ===========================================================================
    # GOOGLE SEARCH GROUNDING (Gemini Only)
    # ===========================================================================
    # When enabled and using Gemini provider, the tool vendors for get_news and
    # get_global_news will automatically be set to "gemini", which uses Gemini
    # with Google Search grounding for real-time web search.
    # This is analogous to OpenAI's web_search_preview for news tools.
    # ---------------------------------------------------------------------------
    "enable_google_search_grounding": True,  # Auto-select gemini vendor for news tools
    "google_search_llm": "gemini-3-pro-preview",  # Model for Google Search (used by get_*_gemini functions)
    "google_search_temperature": 0.1,        # Temperature for Google Search calls

    # ===========================================================================
    # TOOL VENDOR SAFETY CONTROLS
    # ===========================================================================
    # - When llm_provider is "gemini"/"google", OpenAI tool vendors are disabled by default.
    # - Set allow_openai_vendor=True to permit OpenAI-backed tool vendors.
    # - Use disabled_vendors to explicitly block any vendors (e.g., ["openai"]).
    # ---------------------------------------------------------------------------
    "allow_openai_vendor": None,
    "disabled_vendors": [],

    # ===========================================================================
    # DEBUG LOGGING
    # ===========================================================================
    # When enabled, logs all LLM inputs and outputs to llm_calls.log for debugging.
    # The log file is created in the results directory (set by cli.main or batch_runner).
    # ---------------------------------------------------------------------------
    "debug_llm_logging": False,              # Set to True to enable LLM call logging
    "debug_llm_log_dir": None,               # Log directory (set at runtime by CLI)

    # ===========================================================================
    # DATA VENDOR CONFIGURATION
    # ===========================================================================
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: yfinance, finnhub, alpha_vantage, local
        "technical_indicators": "yfinance",  # Options: yfinance, finnhub, alpha_vantage, local
        "fundamental_data": "finnhub",       # Options: openai, finnhub, alpha_vantage, local
        "news_data": "finnhub",              # Options: openai, finnhub, alpha_vantage, google, local
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Use OpenAI web search for global news, fall back to local Reddit cache
        "get_global_news": "openai,local",
        # Example overrides:
        # "get_stock_data": "alpha_vantage",
        # "get_news": "openai",
    },
}

# ==============================================================================
# QUICK SWITCHING HELPER
# ==============================================================================
#
# To quickly switch configurations in your code:
#
# from tradingagents.default_config import DEFAULT_CONFIG
#
# # Option 1: Override specific settings
# config = DEFAULT_CONFIG.copy()
# config["llm_provider"] = "deepseek"
# config["deep_think_llm"] = "deepseek-v4-pro"
# config["quick_think_llm"] = "deepseek-v4-flash"
# config["backend_url"] = "https://api.deepseek.com/v1"
#
# # Option 2: Use interactive CLI
# python -m cli.main
#
# ==============================================================================
