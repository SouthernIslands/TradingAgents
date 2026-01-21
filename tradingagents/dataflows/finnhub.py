import os
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import requests

API_BASE_URL = "https://finnhub.io/api/v1"
DEFAULT_LOOKBACK_DAYS = 15

# Trading-relevant metrics to include (filters out 100+ less useful metrics)
TRADING_RELEVANT_METRICS = {
    # Valuation
    "peBasicExclExtraTTM", "peTTM", "pbAnnual", "pbQuarterly", "psAnnual", "psTTM",
    "evEbitda", "evSales", "evFcf",
    # Profitability
    "roaRfy", "roeTTM", "roiTTM", "grossMarginTTM", "operatingMarginTTM", "netProfitMarginTTM",
    # Growth
    "revenueGrowthTTMYoy", "epsGrowthTTMYoy", "revenueGrowth3Y", "epsGrowth3Y",
    # Financial Health
    "currentRatioAnnual", "quickRatioAnnual", "debtEquityAnnual", "debtEquityQuarterly",
    "longTermDebtEquityAnnual", "totalDebtToEquityAnnual",
    # Per Share
    "bookValuePerShareAnnual", "bookValuePerShareQuarterly", "cashPerSharePerShareAnnual",
    "revenuePerShareTTM", "epsTTM", "epsBasicExclExtraItemsAnnual",
    # Dividends
    "dividendYieldIndicatedAnnual", "dividendPerShareAnnual", "payoutRatioAnnual",
    # Market Data
    "marketCapitalization", "52WeekHigh", "52WeekLow", "52WeekHighDate", "52WeekLowDate",
    "beta", "10DayAverageTradingVolume", "3MonthAverageTradingVolume",
}


class FinnhubRateLimitError(Exception):
    """Exception raised when Finnhub API rate limit is exceeded."""


def _get_api_key() -> str:
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("FINNHUB_API_KEY environment variable is not set.")
    return api_key


def _make_api_request(path: str, params: Dict[str, Any]) -> Any:
    api_params = params.copy()
    api_params["token"] = _get_api_key()

    response = requests.get(f"{API_BASE_URL}/{path}", params=api_params)
    response.raise_for_status()

    data = response.json()
    if isinstance(data, dict) and data.get("error"):
        message = str(data["error"])
        lowered = message.lower()
        if "rate" in lowered or "limit" in lowered or "quota" in lowered:
            raise FinnhubRateLimitError(message)
        raise RuntimeError(message)

    return data


def _to_epoch(date_str: str, *, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if end_of_day:
        dt = dt + timedelta(days=1) - timedelta(seconds=1)
    dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _format_epoch_date(ts: int) -> str:
    return datetime.utcfromtimestamp(int(ts)).strftime("%Y-%m-%d")


def _format_news_items(items: List[Dict[str, Any]]) -> str:
    news_str = ""
    for item in items:
        headline = item.get("headline") or item.get("title") or "Untitled"
        source = item.get("source", "")
        summary = item.get("summary", "")
        url = item.get("url", "")
        dt = item.get("datetime")
        date_str = _format_epoch_date(dt) if dt else ""
        source_part = f" (source: {source})" if source else ""
        date_part = f" [{date_str}]" if date_str else ""
        news_str += f"### {headline}{source_part}{date_part}\n\n"
        if summary:
            news_str += f"{summary}\n\n"
        if url:
            news_str += f"{url}\n\n"
    return news_str


def get_stock(symbol: str, start_date: str, end_date: str) -> str:
    start_ts = _to_epoch(start_date)
    end_ts = _to_epoch(end_date, end_of_day=True)

    data = _make_api_request(
        "stock/candle",
        {
            "symbol": symbol.upper(),
            "resolution": "D",
            "from": start_ts,
            "to": end_ts,
        },
    )

    if not isinstance(data, dict) or data.get("s") != "ok":
        raise ValueError(f"Finnhub returned no stock candles for {symbol}")

    rows = zip(
        data.get("t", []),
        data.get("o", []),
        data.get("h", []),
        data.get("l", []),
        data.get("c", []),
        data.get("v", []),
    )

    lines = ["date,open,high,low,close,volume"]
    for ts, open_, high, low, close, volume in rows:
        lines.append(
            f"{_format_epoch_date(ts)},{open_},{high},{low},{close},{volume}"
        )

    header = (
        f"# Stock data for {symbol.upper()} from {start_date} to {end_date} (Finnhub)\n"
        f"# Total records: {len(lines) - 1}\n\n"
    )
    return header + "\n".join(lines)


def get_indicator(
    symbol: str,
    indicator: str,
    curr_date: str,
    look_back_days: int,
    interval: str = "D",
    time_period: int = 14,
    series_type: str = "close",
) -> str:
    indicator_map = {
        "close_50_sma": ("sma", 50, "sma"),
        "close_200_sma": ("sma", 200, "sma"),
        "close_10_ema": ("ema", 10, "ema"),
        "macd": ("macd", None, "macd"),
        "macds": ("macd", None, "macdsignal"),
        "macdh": ("macd", None, "macdhist"),
        "rsi": ("rsi", 14, "rsi"),
        "boll": ("bbands", 20, "middleband"),
        "boll_ub": ("bbands", 20, "upperband"),
        "boll_lb": ("bbands", 20, "lowerband"),
        "atr": ("atr", 14, "atr"),
        "vwma": (None, None, None),
    }

    if indicator not in indicator_map:
        raise ValueError(f"Indicator {indicator} is not supported for Finnhub.")

    finnhub_indicator, period, value_key = indicator_map[indicator]
    if finnhub_indicator is None:
        return (
            f"## VWMA for {symbol.upper()}:\n\n"
            "VWMA is not directly available from Finnhub indicators.\n"
        )

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = curr_dt - timedelta(days=look_back_days)
    start_ts = int(start_dt.replace(tzinfo=timezone.utc).timestamp())
    end_ts = int(
        (curr_dt + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp() - 1
    )

    fields: Dict[str, Any] = {}
    if period:
        fields["timeperiod"] = period
    if finnhub_indicator == "macd":
        fields.update({"fastperiod": 12, "slowperiod": 26, "signalperiod": 9})
    if finnhub_indicator == "bbands":
        fields.update({"nbdevup": 2, "nbdevdn": 2, "matype": 0})

    data = _make_api_request(
        "indicator",
        {
            "symbol": symbol.upper(),
            "resolution": interval,
            "from": start_ts,
            "to": end_ts,
            "indicator": finnhub_indicator,
            **fields,
        },
    )

    if not isinstance(data, dict) or data.get("s") != "ok":
        raise ValueError(f"Finnhub returned no indicator data for {symbol}")

    timestamps = data.get("t", [])
    values = data.get(value_key)
    if values is None:
        indicator_blob = data.get("indicator", {})
        timestamps = indicator_blob.get("t", timestamps)
        values = indicator_blob.get(value_key)

    if values is None:
        raise ValueError(f"Finnhub response missing indicator '{value_key}'")

    lines = []
    for ts, value in zip(timestamps, values):
        lines.append(f"{_format_epoch_date(ts)}: {value}")

    if not lines:
        lines.append("No data available for the specified date range.")

    result_str = (
        f"## {indicator} values from {start_dt.strftime('%Y-%m-%d')} to {curr_date}:\n\n"
        + "\n".join(lines)
    )

    return result_str


def get_fundamentals(ticker: str, curr_date: str = None) -> str:
    profile = _make_api_request("stock/profile2", {"symbol": ticker.upper()})
    raw_metrics = _make_api_request(
        "stock/metric", {"symbol": ticker.upper(), "metric": "all"}
    )

    # Filter to trading-relevant metrics only (reduces ~100+ metrics to ~30)
    metric_data = raw_metrics.get("metric", {})
    filtered_metrics = {
        k: v for k, v in metric_data.items()
        if k in TRADING_RELEVANT_METRICS and v is not None
    }
    metrics = {"symbol": raw_metrics.get("symbol"), "metric": filtered_metrics}

    payload = {"profile": profile, "metrics": metrics}
    return json.dumps(payload, separators=(",", ":"))


def _get_financials_reported(ticker: str, freq: str) -> Dict[str, Any]:
    data = _make_api_request(
        "stock/financials-reported",
        {"symbol": ticker.upper(), "freq": freq},
    )
    if not isinstance(data, dict) or not data.get("data"):
        raise ValueError(f"No reported financials for {ticker}")
    return data


def _filter_financials_section(
    data: Dict[str, Any],
    section_key: str,
    curr_date: str,
    limit: int,
) -> Dict[str, Any]:
    items = data.get("data", [])
    filtered: List[Dict[str, Any]] = []
    curr_dt = None
    if curr_date:
        try:
            curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        except ValueError:
            curr_dt = None

    for item in items:
        period = item.get("period")
        if curr_dt and period:
            try:
                period_dt = datetime.strptime(period, "%Y-%m-%d")
                if period_dt > curr_dt:
                    continue
            except ValueError:
                pass

        report = item.get("report", {})
        section = report.get(section_key)
        if not section:
            continue

        filtered.append(
            {
                "period": period,
                "year": item.get("year"),
                "quarter": item.get("quarter"),
                "form": item.get("form"),
                "filed": item.get("filed"),
                "report": section,
            }
        )

    if not filtered:
        raise ValueError("No matching financial section found in Finnhub response.")

    return {"symbol": data.get("symbol"), "section": section_key, "data": filtered[:limit]}


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    freq = "annual" if str(freq).lower() == "annual" else "quarterly"
    limit = 2 if freq == "annual" else 4  # 2 years annual or 4 quarters
    data = _get_financials_reported(ticker, freq)
    filtered = _filter_financials_section(data, "bs", curr_date, limit)
    return json.dumps(filtered, separators=(",", ":"))


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    freq = "annual" if str(freq).lower() == "annual" else "quarterly"
    limit = 2 if freq == "annual" else 4  # 2 years annual or 4 quarters
    data = _get_financials_reported(ticker, freq)
    filtered = _filter_financials_section(data, "cf", curr_date, limit)
    return json.dumps(filtered, separators=(",", ":"))


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    freq = "annual" if str(freq).lower() == "annual" else "quarterly"
    limit = 2 if freq == "annual" else 4  # 2 years annual or 4 quarters
    data = _get_financials_reported(ticker, freq)
    filtered = _filter_financials_section(data, "ic", curr_date, limit)
    return json.dumps(filtered, separators=(",", ":"))


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    news = _make_api_request(
        "company-news",
        {
            "symbol": ticker.upper(),
            "from": start_date,
            "to": end_date,
        },
    )

    if not news:
        return ""

    news_str = _format_news_items(news)
    return f"## {ticker.upper()} News, from {start_date} to {end_date}:\n\n{news_str}"


def get_global_news(curr_date: str, look_back_days: int = 7, limit: int = 20) -> str:
    news = _make_api_request("news", {"category": "general"})

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before_dt = curr_dt - timedelta(days=look_back_days)

    filtered = []
    for item in news:
        ts = item.get("datetime")
        if not ts:
            continue
        item_dt = datetime.utcfromtimestamp(int(ts))
        if before_dt <= item_dt <= curr_dt:
            filtered.append(item)

    filtered.sort(key=lambda x: x.get("datetime", 0), reverse=True)
    filtered = filtered[:limit]

    if not filtered:
        return ""

    news_str = _format_news_items(filtered)
    return f"## Global News (Finnhub), from {before_dt.strftime('%Y-%m-%d')} to {curr_date}:\n\n{news_str}"


def get_insider_sentiment(ticker: str, curr_date: str) -> str:
    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_date = (curr_dt - timedelta(days=DEFAULT_LOOKBACK_DAYS)).strftime("%Y-%m-%d")

    data = _make_api_request(
        "stock/insider-sentiment",
        {
            "symbol": ticker.upper(),
            "from": start_date,
            "to": curr_date,
        },
    )
    return json.dumps(data, separators=(",", ":"))


def get_insider_transactions(ticker: str, curr_date: str) -> str:
    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_date = (curr_dt - timedelta(days=DEFAULT_LOOKBACK_DAYS)).strftime("%Y-%m-%d")

    data = _make_api_request(
        "stock/insider-transactions",
        {
            "symbol": ticker.upper(),
            "from": start_date,
            "to": curr_date,
        },
    )
    return json.dumps(data, separators=(",", ":"))
