import os
import time
from openai import OpenAI
from .config import get_config

# Default endpoints for OpenAI-compatible providers
_PROVIDER_DEFAULT_URL = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "deepseek": "https://api.deepseek.com/v1",
}


def _ensure_v1_suffix(url: str, fallback: str) -> str:
    """Guarantee an OpenAI-compatible base_url ends with /v1."""
    base = url or fallback
    base = base.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _resolve_api_key(config):
    provider = config.get("llm_provider", "openai").lower()
    if provider == "deepseek":
        return os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if provider == "openrouter":
        return os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    return os.getenv("OPENAI_API_KEY")


def _build_client(config):
    # Always use OpenAI for news/fundamentals to get web_search via Responses API.
    provider = "openai"
    default_url = _PROVIDER_DEFAULT_URL[provider]
    backend_url = config.get("backend_url", default_url)
    if "openai" not in backend_url:
        backend_url = default_url
    backend_url = _ensure_v1_suffix(backend_url, default_url)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is required for news/fundamentals (OpenAI web search)."
        )

    client = OpenAI(base_url=backend_url, api_key=api_key)
    use_responses_api = True
    return client, use_responses_api


def _extract_responses_text(response):
    """Extract text output from the Responses API result."""
    outputs = getattr(response, "output", None) or []
    for output in reversed(outputs):
        content_list = getattr(output, "content", None) or []
        for item in content_list:
            text = getattr(item, "text", None) or item.get("text") if isinstance(item, dict) else None
            if text:
                return text
    # Fallback to a string representation
    return getattr(response, "output_text", None) or str(response)


def _extract_completion_text(completion):
    """Extract text output from Chat Completions."""
    try:
        return completion.choices[0].message.content
    except Exception:
        return str(completion)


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


def _run_prompt(prompt: str, *, log_caller: str = "openai_web_search"):
    """Run a prompt using the configured provider, abstracting endpoint differences."""
    config = get_config()
    client, use_responses_api = _build_client(config)
    model_name = config.get("news_llm") or config["quick_think_llm"]
    # Use retrieval temperature for data fetching (stable output)
    temperature = config.get("retrieval_temperature", 0.1)
    max_output_tokens = config.get("max_output_tokens", 4096)

    _try_log_llm_call(
        "INPUT",
        prompt,
        log_caller,
        model_id=model_name,
        provider="openai",
        vendor="openai",
    )

    start_time = time.time()
    output_text = None

    try:
        if use_responses_api:
            response = client.responses.create(
                model=model_name,
                input=[
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": prompt}],
                    }
                ],
                text={"format": {"type": "text"}},
                reasoning={},
                tools=[
                    {
                        "type": "web_search_preview",
                        "user_location": {"type": "approximate"},
                        "search_context_size": "low",
                    }
                ],
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                top_p=1,
                store=True,
            )
            output_text = _extract_responses_text(response)
            return output_text

        completion_kwargs = {
            "model": model_name,
            "messages": [{"role": "system", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "top_p": 1,
        }

        completion = client.chat.completions.create(**completion_kwargs)
        output_text = _extract_completion_text(completion)
        return output_text
    finally:
        elapsed_time = time.time() - start_time
        _try_log_llm_call(
            "OUTPUT",
            output_text if output_text is not None else "(no output)",
            log_caller,
            elapsed_time=elapsed_time,
            model_id=model_name,
            provider="openai",
            vendor="openai",
        )


def get_stock_news_openai(query, start_date, end_date):
    prompt = (
        f"Can you search Social Media for {query} from {start_date} to {end_date}? "
        "Make sure you only get the data posted during that period."
    )
    return _run_prompt(prompt, log_caller="tool:get_news vendor=openai")


def get_global_news_openai(curr_date, look_back_days=7, limit=20):
    prompt = (
        f"Can you search global or macroeconomics news from {look_back_days} days before {curr_date} "
        f"to {curr_date} that would be informative for trading purposes? "
        f"Make sure you only get the data posted during that period. Limit the results to {limit} articles."
    )
    result = _run_prompt(prompt, log_caller="tool:get_global_news vendor=openai")
    snippet = result[:200].replace("\n", " ") if isinstance(result, str) else str(result)[:200]
    length = len(result) if hasattr(result, "__len__") else "unknown"
    print(f"DEBUG: OpenAI global news result length={length} | preview='{snippet}...'")
    return result


def get_fundamentals_openai(ticker, curr_date):
    prompt = (
        f"Can you search Fundamental for discussions on {ticker} during of the month before {curr_date} "
        f"to the month of {curr_date}. Make sure you only get the data posted during that period. "
        "List as a table, with PE/PS/Cash flow/ etc"
    )
    return _run_prompt(prompt, log_caller="tool:get_fundamentals vendor=openai")
