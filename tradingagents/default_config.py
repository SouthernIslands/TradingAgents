import os

# ==============================================================================
# TradingAgents Configuration - Updated November 25, 2025
# ==============================================================================
#
# LATEST MODEL RECOMMENDATIONS (Based on Nov 25, 2025 research):
#
# Quick Model (10 agents) - For fast, high-volume tasks:
#   - gemini-2.5-flash-lite - $0.02/M input          - CHEAPEST option
#   - gemini-2.5-flash      - $0.075/M input         - Best price-performance
#   - gpt-4.1-nano          - $0.10/$0.40/M          - OpenAI budget option
#   - gpt-4o-mini           - $0.15/$0.60/M          - Reliable default
#   - deepseek-chat         - $0.56/$1.68/M (no cache) - DeepSeek V3.1-Terminus
#
# Deep Model (2 agents) - For reasoning tasks:
#   - deepseek-reasoner     - $0.56/$1.68/M (no cache) - BEST VALUE (DeepSeek R1)
#   - o4-mini               - $0.60/$2.40/M          - OpenAI compact reasoning
#   - gemini-3-pro-preview  - $2.00/$12.00/M         - LATEST flagship (Nov 18, 2025)
#   - gemini-2.5-pro        - $4.00/$20.00/M         - High-performance thinking
#   - gpt-5.1               - Premium                - Latest OpenAI (Nov 12, 2025)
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
    "deep_think_llm": "o4-mini",        # $0.60/$2.40/M - Compact reasoning
    "quick_think_llm": "gpt-4o-mini",   # $0.15/$0.60/M - Reliable & fast
    "news_llm": "gpt-4o-mini",          # Force OpenAI-compatible model for web search
    "backend_url": "https://api.openai.com/v1",

    # ===========================================================================
    # ALTERNATIVE CONFIGURATIONS (Uncomment to use)
    # ===========================================================================

    # ---------------------------------------------------------------------------
    # Configuration 2: Ultra-Budget (DeepSeek) 💰 - BEST VALUE
    # ---------------------------------------------------------------------------
    # Cost: ~$0.01-0.02 per symbol | Quality: Rivals o1/o3
    # Best for: High-volume analysis, cost optimization
    # Setup: Requires DEEPSEEK_API_KEY environment variable
    # Pricing: $0.07/M (cache hit), $0.56/M (cache miss) input, $1.68/M output
    # ---------------------------------------------------------------------------
    # "llm_provider": "deepseek",
    # "deep_think_llm": "deepseek-reasoner",  # DeepSeek R1 - Advanced reasoning
    # "quick_think_llm": "deepseek-chat",     # DeepSeek V3.1-Terminus
    # "backend_url": "https://api.deepseek.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 3: Speed + Value (Gemini 2.5) ⚡
    # ---------------------------------------------------------------------------
    # Cost: ~$0.05-0.10 per symbol | Quality: Very good | Speed: Fastest
    # Best for: Fast iteration, long context windows (1M tokens)
    # Setup: Requires GEMINI_API_KEY or GOOGLE_API_KEY environment variable
    # ---------------------------------------------------------------------------
    # "llm_provider": "gemini",
    # "deep_think_llm": "gemini-2.5-pro",    # $4.00/$20.00/M - High-performance
    # "quick_think_llm": "gemini-2.5-flash", # $0.075/M - Best price-performance
    # "backend_url": "https://generativelanguage.googleapis.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 4: Maximum Quality (Gemini 3) 🏆 - NEW Nov 18, 2025!
    # ---------------------------------------------------------------------------
    # Cost: ~$0.03-0.05 per symbol | Quality: Best in class | Speed: Fast
    # Best for: Multimodal analysis, latest technology
    # Note: Beat GPT-5 Pro on 19/20 benchmarks! Currently in preview.
    # ---------------------------------------------------------------------------
    # "llm_provider": "gemini",
    # "deep_think_llm": "gemini-3-pro-preview",  # $2.00/$12.00/M - Latest flagship!
    # "quick_think_llm": "gemini-2.5-flash", # $0.075/M - Best price-performance
    # "backend_url": "https://generativelanguage.googleapis.com/v1",

    # ---------------------------------------------------------------------------
    # Configuration 5: GPT-5.1 Latest (OpenAI) 🚀 - NEW Nov 12, 2025!
    # ---------------------------------------------------------------------------
    # Cost: Premium tier | Quality: Frontier | Speed: Optimized thinking
    # Best for: Latest OpenAI capabilities, agentic tasks
    # Features: Dynamic thinking, apply_patch tool, shell tool
    # ---------------------------------------------------------------------------
    # "llm_provider": "openai",
    # "deep_think_llm": "gpt-5.1",           # Latest reasoning model
    # "quick_think_llm": "gpt-4.1-nano",     # $0.10/$0.40/M - Budget option
    # "backend_url": "https://api.openai.com/v1",

    # ===========================================================================
    # DEBATE AND DISCUSSION SETTINGS
    # ===========================================================================
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,

    # ===========================================================================
    # DATA VENDOR CONFIGURATION
    # ===========================================================================
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: yfinance, alpha_vantage, local
        "technical_indicators": "yfinance",  # Options: yfinance, alpha_vantage, local
        "fundamental_data": "alpha_vantage", # Options: openai, alpha_vantage, local
        "news_data": "alpha_vantage",        # Options: openai, alpha_vantage, google, local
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
# config["deep_think_llm"] = "deepseek-reasoner"
# config["quick_think_llm"] = "deepseek-chat"
# config["backend_url"] = "https://api.deepseek.com/v1"
#
# # Option 2: Use interactive CLI
# python -m cli.main
#
# ==============================================================================
