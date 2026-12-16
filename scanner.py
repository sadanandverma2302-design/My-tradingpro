import os
import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf


# ==========================================================
# MY TRADING PRO - NSE DAILY SCANNER
# Complete scanner with 2-year history validation
# ==========================================================

NSE_URL = (
    "https://nsearchives.nseindia.com/"
    "content/equities/EQUITY_L.csv"
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Market capitalization in crore rupees
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# Technical scanner settings
DOJI_BODY_LIMIT = 5.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0

# Historical data settings
PRICE_PERIOD = "2y"
MIN_HISTORY_CALENDAR_DAYS = 700
MIN_HISTORY_ROWS = 450
MIN_EMA_ROWS = 200

# Data freshness
MAX_DATA_AGE_DAYS = 7

# Download settings
BATCH_SIZE = 50
REQUEST_PAUSE_SECONDS = 2
DOWNLOAD_TIMEOUT_SECONDS = 60

IST = ZoneInfo("Asia/Kolkata")


def today_ist():
    return datetime.now(IST).date()


def get_nse_stocks():
    """Download all NSE EQ symbols."""

    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.nseindia.com/",
        "Accept-Language": "en-US,en;q=0.9",
    })

    home = session.get("https://www.nseindia.com/", timeout=20)
    home.raise_for_status()

    response = session.get(NSE_URL, timeout=30)
    response.raise_for_status()

    stocks = pd.read_csv(io.BytesIO(response.content))
    stocks.columns = stocks.columns.str.strip().str.upper()

    required = {"SERIES", "SYMBOL"}
    if not required.issubset(stocks.columns):
        raise ValueError("NSE CSV missing SERIES or SYMBOL column")

    stocks = stocks[
        stocks["SERIES"].astype(str).str.strip().str.upper() == "EQ"
    ]

    symbols = (
        stocks["SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    if not symbols:
        raise ValueError("NSE EQ stock list is empty")

    return symbols


def normalize_price_data(data):
    """Clean OHLC data and normalize its date index."""

    if data is None or data.empty:
        return None

    data = data.copy()

    # Flatten accidental one-level column indexes, if present.
    if isinstance(data.columns, pd.MultiIndex):
        return None

    data.columns = [str(col).strip().title() for col in data.columns]

    required = ["Open", "High", "Low", "Close"]
    if not all(col in data.columns for col in required):
        return None

    # Remove timezone while preserving the daily date.
    try:
        index = pd.to_datetime(data.index)
        if getattr(index, "tz", None) is not None:
            index = index.tz_localize(None)
        data.index = index
    except Exception:
        return None

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required)
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    if data.empty:
        return None

    return data


def get_ticker_data(prices, ticker):
    """Extract one ticker from either yfinance MultiIndex layout."""

    if prices is None or prices.empty:
        return None

    if not isinstance(prices.columns, pd.MultiIndex):
        # A single ticker download may return ordinary OHLC columns.
        return normalize_price_data(prices)

    for level in range(prices.columns.nlevels):
        try:
            values = prices.columns.get_level_values(level)
            if ticker in values:
                extracted = prices.xs(
                    ticker,
                    axis=1,
                    level=level,
                    drop_level=True
                )

                if isinstance(extracted.columns, pd.MultiIndex):
                    # If another level remains, keep the OHLC field level.
                    extracted.columns = [
                        col[-1] if isinstance(col, tuple) else col
                        for col in extracted.columns
                    ]

                return normalize_price_data(extracted)
        except (KeyError, ValueError, IndexError):
            continue

    return None


def get_latest_data_date(data):
    if data is None or data.empty:
        return None

    try:
        return pd.Timestamp(data.index[-1]).date()
    except Exception:
        return None


def check_freshness(data):
    latest_date = get_latest_data_date(data)

    if latest_date is None:
        return False, None, None

    age_days = (today_ist() - latest_date).days
    is_fresh = 0 <= age_days <= MAX_DATA_AGE_DAYS

    return is_fresh, latest_date, age_days


def check_two_year_history(data):
    """
    Require both:
    - at least 700 calendar days between first and latest valid candle
    - at least 450 valid daily OHLC rows

    This avoids treating a short history as two years while allowing
    for exchange holidays and missing occasional sessions.
    """

    if data is None or data.empty:
        return False, 0, 0, None, None

    rows = len(data)
    first_date = pd.Timestamp(data.index[0]).date()
    latest_date = pd.Timestamp(data.index[-1]).date()
    calendar_days = (latest_date - first_date).days

    enough = (
        rows >= MIN_HISTORY_ROWS
        and calendar_days >= MIN_HISTORY_CALENDAR_DAYS
    )

    return enough, rows, calendar_days, first_date, latest_date


def check_stock(symbol, data):
    """Apply daily candle, 52-week high and EMA filters."""

    if data is None or data.empty:
        return None, "Missing price data"

    data = normalize_price_data(data)
    if data is None or data.empty:
        return None, "Invalid OHLC data"

    enough, rows, span_days, first_date, latest_date = (
        check_two_year_history(data)
    )

    if not enough:
        return (
            None,
            f"Insufficient 2Y history "
            f"(rows={rows}, calendar_days={span_days})"
        )

    if len(data) < MIN_EMA_ROWS:
        return None, "Insufficient data for EMA"

    candle = data.iloc[-1]

    open_price = float(candle["Open"])
    high_price = float(candle["High"])
    low_price = float(candle["Low"])
    close_price = float(candle["Close"])

    candle_range = high_price - low_price
    if candle_range <= 0 or close_price <= 0:
        return None, "Invalid candle range or close"

    # Green daily Doji: small real body and close above open.
    body_percent = (
        abs(close_price - open_price) / candle_range * 100.0
    )

    if close_price <= open_price:
        return None, "Not a green candle"

    if body_percent > DOJI_BODY_LIMIT:
        return None, "Doji body above 5%"

    # 52-week high based on the latest 252 daily sessions.
    high_52 = float(data["High"].tail(252).max())

    if high_52 <= 0:
        return None, "Invalid 52W high"

    distance_from_high = (
        (high_52 - close_price) / high_52 * 100.0
    )

    if (
        distance_from_high < 0
        or distance_from_high > HIGH_DISTANCE_LIMIT
    ):
        return None, "Outside 52W high range"

    # EMA values use daily adjusted closing prices from yfinance.
    close = data["Close"].astype(float)

    ema_periods = [20, 50, 100, 200]
    matched_emas = []
    ema_values = {}

    for period in ema_periods:
        ema_value = float(
            close.ewm(span=period, adjust=False).mean().iloc[-1]
        )
        ema_values[str(period)] = round(ema_value, 2)

        if pd.isna(ema_value) or ema_value <= 0:
            continue

        # Proximity is measured against closing price (not candle range).
        distance = abs(close_price - ema_value) / ema_value * 100.0

        if distance <= EMA_DISTANCE_LIMIT:
            matched_emas.append(str(period))

    if not matched_emas:
        return None, "No EMA within 1% of close"

    result = {
        "symbol": symbol,
        "price": round(close_price, 2),
        "emas": matched_emas,
        "ema_values": ema_values,
        "body": round(body_percent, 2),
        "high_distance": round(distance_from_high, 2),
        "data_date": str(latest_date),
        "history_rows": rows,
        "history_calendar_days": span_days,
    }

    return result, "Technical match"


def check_market_cap(symbol):
    """Get market capitalization in crore rupees."""

    try:
        info = yf.Ticker(symbol + ".NS").get_info()
        market_cap = info.get("marketCap")

        if market_cap is None or market_cap <= 0:
            return False, None, "Market cap unavailable"

        market_cap_cr = float(market_cap) / 10000000.0
        eligible = MIN_CAP_CR <= market_cap_cr <= MAX_CAP_CR

        if eligible:
            return True, round(market_cap_cr, 2), "Within range"

        return False, round(market_cap_cr, 2), "Outside range"

    except Exception as error:
        return False, None, "Lookup error: " + str(error)


def send_telegram_report(
    matches,
    scan_date,
    latest_market_date,
    global_freshness,
    total_stocks,
    insufficient_history,
    technical_matches,
    market_cap_rejected,
    market_cap_unavailable,
    missing_data,
    stale_data,
    batch_errors,
):
    """Send a result or no-match summary to Telegram."""

    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram secrets missing; notification not sent.")
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    header = (
        "MY TRADING PRO - NSE DAILY SCANNER\n\n"
        f"Scan Date (IST): {scan_date}\n"
        f"Latest Market Data: {latest_market_date}\n"
        f"Global Data Freshness: {global_freshness}\n\n"
        f"Total NSE EQ Stocks: {total_stocks}\n"
        f"Insufficient 2Y History: {insufficient_history}\n"
        f"Technical Matches: {technical_matches}\n"
        f"Market Cap Rejected: {market_cap_rejected}\n"
        f"Market Cap Unavailable: {market_cap_unavailable}\n"
        f"Missing Data: {missing_data}\n"
        f"Stale Data Skipped: {stale_data}\n"
        f"Batch Errors: {batch_errors}\n"
        f"Final Matches: {len(matches)}\n\n"
    )

    messages = []
    current_message = header

    if not matches:
        current_message += "No final matching stocks today.\n"
    else:
        for stock in matches:
            item = (
                f"{stock['symbol']}\n"
                f"Price: Rs {stock['price']:.2f}\n"
                f"Market Cap: Rs {stock['market_cap_cr']:.2f} crore\n"
                f"EMA within 1%: {', '.join(stock['emas'])}\n"
                f"EMA values: {stock['ema_values']}\n"
                f"Green Doji body: {stock['body']}%\n"
                f"Distance from 52W high: {stock['high_distance']}%\n"
                f"Latest Data Date: {stock['data_date']}\n\n"
            )

            if len(current_message) + len(item) > 3800:
                messages.append(current_message)
                current_message = "MY TRADING PRO - Continued\n\n"

            current_message += item

    if current_message.strip():
        messages.append(current_message)

    for message in messages:
        response = requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": message},
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(
                "Telegram API returned an unsuccessful response"
            )

    print("Telegram report sent.")


def run_scanner():
    print("MY TRADING PRO SCANNER STARTED")
    scan_date = str(today_ist())
    print("Today's Date (IST):", scan_date)
    print("Downloading NSE stock list...")

    symbols = get_nse_stocks()
    print("Total NSE EQ Stocks:", len(symbols))

    matches = []

    missing_data = 0
    batch_errors = 0
    technical_matches = 0
    market_cap_rejected = 0
    market_cap_unavailable = 0
    stale_data = 0
    insufficient_history = 0
    all_latest_dates = []

    for start in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[start:start + BATCH_SIZE]
        tickers = [symbol + ".NS" for symbol in batch]

        print(
            f"Scanning: {start + 1} to "
            f"{min(start + BATCH_SIZE, len(symbols))}"
        )

        try:
            prices = yf.download(
                tickers=tickers,
                period=PRICE_PERIOD,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=False,
                progress=False,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
            )

            if prices is None or prices.empty:
                missing_data += len(batch)
                print("EMPTY BATCH:", start + 1)
                time.sleep(REQUEST_PAUSE_SECONDS)
                continue

            for symbol in batch:
                ticker = symbol + ".NS"

                try:
                    data = get_ticker_data(prices, ticker)

                    if data is None or data.empty:
                        missing_data += 1
                        print("MISSING PRICE DATA:", symbol)
                        continue

                    latest_date = get_latest_data_date(data)
                    if latest_date is None:
                        missing_data += 1
                        print("MISSING LATEST DATE:", symbol)
                        continue

                    all_latest_dates.append(latest_date)

                    fresh, latest_date, age_days = check_freshness(data)
                    if not fresh:
                        stale_data += 1
                        print(
                            "STALE DATA SKIPPED:",
                            symbol,
                            "Latest:", latest_date,
                            "Age:", age_days,
                        )
                        continue

                    result, reason = check_stock(symbol, data)

                    if result is None:
                        if reason.startswith("Insufficient 2Y history"):
                            insufficient_history += 1
                            print("2Y HISTORY INSUFFICIENT:", symbol, reason)
                        continue

                    technical_matches += 1

                    eligible, market_cap_cr, cap_reason = (
                        check_market_cap(symbol)
                    )

                    if market_cap_cr is None:
                        market_cap_unavailable += 1
                        print(
                            "MARKET CAP UNAVAILABLE:",
                            symbol,
                            cap_reason,
                        )
                        continue

                    result["market_cap_cr"] = market_cap_cr

                    if eligible:
                        matches.append(result)
                        print("FINAL MATCH:", result)
                    else:
                        market_cap_rejected += 1
                        print("CAP REJECTED:", symbol, cap_reason)

                except Exception as error:
                    missing_data += 1
                    print("STOCK PROCESSING ERROR:", symbol, str(error))

        except Exception as error:
            batch_errors += 1
            missing_data += len(batch)
            print("BATCH ERROR:", str(error))

        time.sleep(REQUEST_PAUSE_SECONDS)

    latest_market_date = (
        max(all_latest_dates) if all_latest_dates else None
    )

    if latest_market_date is not None:
        market_age = (today_ist() - latest_market_date).days
        global_freshness = (
            "FRESH"
            if 0 <= market_age <= MAX_DATA_AGE_DAYS
            else "STALE"
        )
    else:
        market_age = None
        global_freshness = "UNAVAILABLE"

    print("\n========== SCANNER REPORT ==========")
    print("Scan Date (IST):", scan_date)
    print("Latest Market Data Date:", latest_market_date)
    print("Market Data Age (Days):", market_age)
    print("Global Data Freshness:", global_freshness)
    print("Total NSE Stocks:", len(symbols))
    print("Missing Data:", missing_data)
    print("Stale Data Skipped:", stale_data)
    print("Insufficient 2Y History:", insufficient_history)
    print("Batch Errors:", batch_errors)
    print("Technical Matches:", technical_matches)
    print("Market Cap Rejected:", market_cap_rejected)
    print("Market Cap Unavailable:", market_cap_unavailable)
    print("Final Matches:", len(matches))

    send_telegram_report(
        matches=matches,
        scan_date=scan_date,
        latest_market_date=latest_market_date,
        global_freshness=global_freshness,
        total_stocks=len(symbols),
        insufficient_history=insufficient_history,
        technical_matches=technical_matches,
        market_cap_rejected=market_cap_rejected,
        market_cap_unavailable=market_cap_unavailable,
        missing_data=missing_data,
        stale_data=stale_data,
        batch_errors=batch_errors,
    )

    print("MY TRADING PRO SCANNER COMPLETED")


if __name__ == "__main__":
    run_scanner()
    
