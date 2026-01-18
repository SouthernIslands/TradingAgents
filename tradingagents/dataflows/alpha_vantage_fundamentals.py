import json
from datetime import datetime
from .alpha_vantage_common import _make_api_request

# Default limits for financial statements
DEFAULT_QUARTERLY_LIMIT = 4
DEFAULT_ANNUAL_LIMIT = 2


def _filter_financial_reports(
    response_text: str,
    freq: str = "quarterly",
    curr_date: str = None,
    quarterly_limit: int = DEFAULT_QUARTERLY_LIMIT,
    annual_limit: int = DEFAULT_ANNUAL_LIMIT,
) -> str:
    """
    Filter financial statement reports by frequency, date, and limit.

    Args:
        response_text: Raw JSON response from Alpha Vantage
        freq: "quarterly" or "annual"
        curr_date: Only include reports on or before this date (yyyy-mm-dd)
        quarterly_limit: Max number of quarterly reports to return
        annual_limit: Max number of annual reports to return

    Returns:
        Filtered JSON string
    """
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        # Not JSON, return as-is
        return response_text

    # Check for error responses
    if "Error Message" in data or "Information" in data:
        return response_text

    # Determine which reports to use based on freq
    if freq == "annual":
        report_key = "annualReports"
        limit = annual_limit
    else:
        report_key = "quarterlyReports"
        limit = quarterly_limit

    reports = data.get(report_key, [])

    # Filter by curr_date if provided
    if curr_date:
        try:
            curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
            filtered_reports = []
            for report in reports:
                # Alpha Vantage uses "fiscalDateEnding" for the report date
                fiscal_date = report.get("fiscalDateEnding")
                if fiscal_date:
                    try:
                        report_dt = datetime.strptime(fiscal_date, "%Y-%m-%d")
                        if report_dt <= curr_dt:
                            filtered_reports.append(report)
                    except ValueError:
                        # If date parsing fails, include the report
                        filtered_reports.append(report)
                else:
                    filtered_reports.append(report)
            reports = filtered_reports
        except ValueError:
            # If curr_date parsing fails, skip date filtering
            pass

    # Limit to most recent N periods
    reports = reports[:limit]

    # Build filtered response
    filtered_data = {"symbol": data.get("symbol", "")}
    filtered_data[report_key] = reports

    return json.dumps(filtered_data, indent=2)


def get_fundamentals(ticker: str, curr_date: str = None) -> str:
    """
    Retrieve comprehensive fundamental data for a given ticker symbol using Alpha Vantage.

    Args:
        ticker (str): Ticker symbol of the company
        curr_date (str): Current date you are trading at, yyyy-mm-dd (not used for OVERVIEW)

    Returns:
        str: Company overview data including financial ratios and key metrics
    """
    params = {
        "symbol": ticker,
    }

    return _make_api_request("OVERVIEW", params)


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    """
    Retrieve balance sheet data for a given ticker symbol using Alpha Vantage.

    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: "annual" or "quarterly" (default quarterly)
        curr_date (str): Only include reports on or before this date, yyyy-mm-dd

    Returns:
        str: Balance sheet data (last 4 quarters or last 2 years)
    """
    params = {
        "symbol": ticker,
    }

    response = _make_api_request("BALANCE_SHEET", params)
    return _filter_financial_reports(response, freq=freq, curr_date=curr_date)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    """
    Retrieve cash flow statement data for a given ticker symbol using Alpha Vantage.

    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: "annual" or "quarterly" (default quarterly)
        curr_date (str): Only include reports on or before this date, yyyy-mm-dd

    Returns:
        str: Cash flow statement data (last 4 quarters or last 2 years)
    """
    params = {
        "symbol": ticker,
    }

    response = _make_api_request("CASH_FLOW", params)
    return _filter_financial_reports(response, freq=freq, curr_date=curr_date)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    """
    Retrieve income statement data for a given ticker symbol using Alpha Vantage.

    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: "annual" or "quarterly" (default quarterly)
        curr_date (str): Only include reports on or before this date, yyyy-mm-dd

    Returns:
        str: Income statement data (last 4 quarters or last 2 years)
    """
    params = {
        "symbol": ticker,
    }

    response = _make_api_request("INCOME_STATEMENT", params)
    return _filter_financial_reports(response, freq=freq, curr_date=curr_date)
