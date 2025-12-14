from langchain_core.tools import tool
from typing import Annotated
from tradingagents.dataflows.interface import route_to_vendor

@tool
def get_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "EXACTLY ONE technical indicator name (e.g. 'rsi' or 'macd'). Do NOT pass multiple indicators or comma-separated values. Make separate calls for each indicator."],
    curr_date: Annotated[str, "The current trading date you are trading on, YYYY-mm-dd"],
    look_back_days: Annotated[int, "how many days to look back"] = 30,
) -> str:
    """
    Retrieve ONE technical indicator for a given ticker symbol.
    IMPORTANT: This function accepts only ONE indicator per call. Do NOT pass comma-separated
    values like 'rsi,macd'. Make separate function calls for each indicator you need.

    Args:
        symbol (str): Ticker symbol of the company, e.g. AAPL, TSM
        indicator (str): EXACTLY ONE indicator name. Valid values: close_50_sma, close_200_sma,
                        close_10_ema, macd, macds, macdh, rsi, boll, boll_ub, boll_lb, atr, vwma.
                        Do NOT combine multiple indicators in one call.
        curr_date (str): The current trading date you are trading on, YYYY-mm-dd
        look_back_days (int): How many days to look back, default is 30
    Returns:
        str: A formatted dataframe containing the technical indicator data.

    Example correct usage:
        get_indicators("AAPL", "rsi", "2025-01-15", 30)
        get_indicators("AAPL", "macd", "2025-01-15", 30)

    Example INCORRECT usage (will fail):
        get_indicators("AAPL", "rsi,macd,boll", "2025-01-15", 30)  # NO! Multiple indicators not allowed
    """
    return route_to_vendor("get_indicators", symbol, indicator, curr_date, look_back_days)