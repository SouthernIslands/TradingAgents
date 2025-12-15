import os
import time
from typing import Annotated
from datetime import datetime
from dateutil.relativedelta import relativedelta
from .googlenews_utils import getNewsData
from .config import get_config

# Google GenAI SDK for Gemini with Google Search grounding
# Try new google-genai SDK first, fall back to google-generativeai
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
    USE_NEW_SDK = True
except ImportError:
    try:
        import google.generativeai as genai
        GENAI_AVAILABLE = True
        USE_NEW_SDK = False
    except ImportError:
        GENAI_AVAILABLE = False
        USE_NEW_SDK = False


def _build_gemini_model():
    """Build Gemini model with Google Search grounding."""
    if not GENAI_AVAILABLE:
        raise ImportError(
            "google-genai or google-generativeai package is required for Gemini search. "
            "Install with: pip install google-genai"
        )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY or GOOGLE_API_KEY is required for Gemini search."
        )

    config = get_config()
    model_name = config.get("google_search_llm", "gemini-3-pro-preview")
    temperature = config.get("google_search_temperature", 0.1)

    if USE_NEW_SDK:
        # New google-genai SDK
        client = genai.Client(api_key=api_key)
        return client, model_name, temperature
    else:
        # Legacy google-generativeai SDK
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=model_name,
            tools="google_search_retrieval",
            generation_config=genai.GenerationConfig(
                temperature=temperature,
            ),
        )
        return model, None, None


def _try_log_llm_call(*args, **kwargs) -> None:
    try:
        from tradingagents.agents.utils.agent_utils import _log_llm_call
    except Exception:
        return

    try:
        _log_llm_call(*args, **kwargs)
    except Exception:
        # Never let debug logging break data retrieval.
        return


def _run_prompt_gemini(prompt: str, *, log_caller: str = "gemini_search") -> str:
    """Run a prompt using Gemini with Google Search grounding."""
    cfg = get_config()
    model_name = cfg.get("google_search_llm", "gemini-3-pro-preview")
    _try_log_llm_call(
        "INPUT",
        prompt,
        log_caller,
        model_id=model_name,
        provider="gemini",
        vendor="gemini",
    )

    start_time = time.time()
    result = _build_gemini_model()

    try:
        if USE_NEW_SDK:
            client, model_name, temperature = result
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            # Extract text from response
            if hasattr(response, "text"):
                text = response.text
            elif hasattr(response, "candidates") and response.candidates:
                parts = response.candidates[0].content.parts
                text = "".join(part.text for part in parts if hasattr(part, "text"))
            else:
                text = str(response)
        else:
            model, _, _ = result
            response = model.generate_content(prompt)
            # Extract text from response
            if hasattr(response, "text"):
                text = response.text
            elif hasattr(response, "parts"):
                text = "".join(part.text for part in response.parts if hasattr(part, "text"))
            else:
                text = str(response)
    except Exception as e:
        print(f"WARN: Gemini search failed: {e}")
        text = f"Error: {e}"
    finally:
        elapsed_time = time.time() - start_time
        _try_log_llm_call(
            "OUTPUT",
            text,
            log_caller,
            elapsed_time=elapsed_time,
            model_id=model_name,
            provider="gemini",
            vendor="gemini",
        )

    return text


def get_stock_news_gemini(query: str, start_date: str, end_date: str) -> str:
    """Get stock news using Gemini with Google Search grounding."""
    prompt = (
        f"Search for recent news and social media discussions about {query} "
        f"from {start_date} to {end_date}. "
        "Include Reddit discussions, Twitter/X posts, analyst opinions, and company announcements. "
        "Make sure you only get the data posted during that period. "
        "Provide a comprehensive summary with sources."
    )
    result = _run_prompt_gemini(prompt, log_caller="tool:get_news vendor=gemini")
    snippet = result[:200].replace("\n", " ") if isinstance(result, str) else str(result)[:200]
    length = len(result) if hasattr(result, "__len__") else "unknown"
    print(f"DEBUG: Gemini stock news result length={length} | preview='{snippet}...'")
    return result


def get_global_news_gemini(curr_date: str, look_back_days: int = 7, limit: int = 20) -> str:
    """Get global/macroeconomic news using Gemini with Google Search grounding."""
    # Some LLMs will explicitly pass smaller limits (e.g. 10) even when the tool default is 20.
    # Enforce a minimum so Gemini global news stays sufficiently comprehensive.
    min_limit = 20
    try:
        limit = int(limit)
    except Exception:
        limit = min_limit
    if limit < min_limit:
        limit = min_limit

    prompt = (
        f"Search for global and macroeconomic news from {look_back_days} days before {curr_date} "
        f"to {curr_date} that would be informative for trading purposes. "
        "Include: Fed policy, inflation data, GDP reports, employment numbers, "
        "market-moving events, and geopolitical developments. "
        f"Make sure you only get the data posted during that period. Limit to {limit} key articles. "
        "Provide a comprehensive summary with sources."
    )
    result = _run_prompt_gemini(prompt, log_caller="tool:get_global_news vendor=gemini")
    snippet = result[:200].replace("\n", " ") if isinstance(result, str) else str(result)[:200]
    length = len(result) if hasattr(result, "__len__") else "unknown"
    print(f"DEBUG: Gemini global news result length={length} | preview='{snippet}...'")
    return result


def get_fundamentals_gemini(ticker: str, curr_date: str) -> str:
    """Get fundamental data discussions using Gemini with Google Search grounding."""
    prompt = (
        f"Search for fundamental analysis and financial discussions about {ticker} "
        f"during the month before {curr_date} to {curr_date}. "
        "Include: PE ratio, PS ratio, cash flow analysis, earnings reports, "
        "analyst ratings, and institutional holdings. "
        "Make sure you only get the data posted during that period. "
        "List key metrics in a table format with PE/PS/Cash flow/etc."
    )
    result = _run_prompt_gemini(prompt, log_caller="tool:get_fundamentals vendor=gemini")
    snippet = result[:200].replace("\n", " ") if isinstance(result, str) else str(result)[:200]
    length = len(result) if hasattr(result, "__len__") else "unknown"
    print(f"DEBUG: Gemini fundamentals result length={length} | preview='{snippet}...'")
    return result


# Existing function using googlenews_utils (scraping, not LLM)
def get_google_news(
    query: Annotated[str, "Query to search with"],
    curr_date: Annotated[str, "Curr date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    query = query.replace(" ", "+")

    start_date = datetime.strptime(curr_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    news_results = getNewsData(query, before, curr_date)

    news_str = ""

    for news in news_results:
        news_str += (
            f"### {news['title']} (source: {news['source']}) \n\n{news['snippet']}\n\n"
        )

    if len(news_results) == 0:
        return ""

    return f"## {query} Google News, from {before} to {curr_date}:\n\n{news_str}"
