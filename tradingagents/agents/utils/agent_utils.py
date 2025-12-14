from langchain_core.messages import HumanMessage, RemoveMessage
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)
import time


def is_rate_limit_error(exception):
    """Check if exception is a rate limit error (429 / ResourceExhausted)."""
    error_str = str(exception).lower()
    return any(indicator in error_str for indicator in [
        "429",
        "rate limit",
        "rate_limit",
        "resourceexhausted",
        "resource exhausted",
        "quota exceeded",
        "too many requests",
    ])


@retry(
    retry=retry_if_exception(is_rate_limit_error),
    wait=wait_exponential(multiplier=2, min=16, max=60),  # 16s → 32s → 60s
    stop=stop_after_attempt(4),  # Try up to 4 times (initial + 3 retries)
    before_sleep=lambda retry_state: print(
        f"Rate limit hit. Retrying in {retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/4)"
    ),
)
def invoke_llm_with_retry(llm, prompt_or_messages):
    """
    Invoke LLM with retry logic for rate limit errors.

    Args:
        llm: The LLM instance (ChatOpenAI, ChatGoogleGenerativeAI, etc.)
        prompt_or_messages: Either a string prompt or list of messages

    Returns:
        The LLM response
    """
    return llm.invoke(prompt_or_messages)


@retry(
    retry=retry_if_exception(is_rate_limit_error),
    wait=wait_exponential(multiplier=2, min=16, max=60),
    stop=stop_after_attempt(4),
    before_sleep=lambda retry_state: print(
        f"Rate limit hit. Retrying in {retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/4)"
    ),
)
def invoke_chain_with_retry(chain, input_data):
    """
    Invoke a LangChain chain with retry logic for rate limit errors.

    Args:
        chain: The chain to invoke
        input_data: Input data for the chain

    Returns:
        The chain response
    """
    return chain.invoke(input_data)


# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_sentiment,
    get_insider_transactions,
    get_global_news
)

def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]
        
        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]
        
        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")
        
        return {"messages": removal_operations + [placeholder]}
    
    return delete_messages


        