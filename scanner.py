
import os
import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf

# ==========================================
# MY TRADING PRO - NSE DAILY SCANNER
# ==========================================

NSE_URL = (
    "https://nsearchives.nseindia.com/"
    "content/equities/EQUITY_L.csv"
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Market Cap: Crore Rupees
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# Scanner Settings
DOJI_BODY_LIMIT = 5.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0

# 2 years of trading history
PRICE_PERIOD = "2y"
MIN_HISTORY_ROWS = 500

# Data freshness
MAX_DATA_AGE_DAYS = 7

BATCH_SIZE = 50
REQUEST_PAUSE_SECONDS = 2

IST = ZoneInfo("Asia/Kolkata")


def today_ist():
    return datetime.now(IST).date()


def get_nse_stocks():
    """Download NSE EQ stock symbols."""

    session = requests.Session()

    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0.0.0 "
            "Safari/537.36"
        ),
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.nseindia.com/",
        "Accept-Language": "en-US,en;q=0.9",
    })

    session.get(
        "https://www.nseindia.com/",
        timeout=20
    )

    response = session.get(
        NSE_URL,
        timeout=30
    )

    response.raise_for_status()

    stocks = pd.read_csv(
        io.BytesIO(response.content)
    )

    stocks.columns = (
        stocks.columns.str.strip().str.upper()
    )

    required = {"SERIES", "SYMBOL"}

    if not required.issubset(stocks.columns):
        raise ValueError(
            "NSE CSV missing required columns"
        )

    stocks = stocks[
        stocks["SERIES"].astype(str).str.strip() == "EQ"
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


def get_ticker_data(prices, ticker):
    """Extract one ticker from batch download."""

    if prices is None or prices.empty:
        return None

    if not isinstance(prices.columns, pd.MultiIndex):
        return prices.copy()

    level0 = prices.columns.get_level_values(0)
    level1 = prices.columns.get_level_values(1)

    if ticker in level0:
        return prices[ticker].copy()

    if ticker in level1:
        return prices.xs(
            ticker,
            axis=1,
            level=1
        ).copy()

    return None


def get_latest_data_date(data):
    """Return latest available daily candle date."""

    if data is None or data.empty:
        return None

    try:
        return pd.Timestamp(
            data.index[-1]
        ).date()

    except Exception:
        return None


def check_freshness(data):
    """Check latest data against current IST date."""

    latest_date = get_latest_data_date(data)

    if latest_date is None:
        return False, None, None

    current_date = today_ist()

    age_days = (
        current_date - latest_date
    ).days

    is_fresh = (
        0 <= age_days <= MAX_DATA_AGE_DAYS
    )

    return is_fresh, latest_date, age_days


def check_stock(symbol, data):
    """Apply technical filters."""

    try:
        required = [
            "Open",
            "High",
            "Low",
            "Close"
        ]

        if data is None or data.empty:
            return None, "Missing price data"

        data = data.copy()

        data.columns = [
            str(col).strip()
            for col in data.columns
        ]

        if not all(
            col in data.columns
            for col in required
        ):
            return None, "OHLC columns missing"

        data = data.dropna(
            subset=required
        ).sort_index()

        if len(data) < MIN_HISTORY_ROWS:
            return None, "Insufficient 2Y history"

        candle = data.iloc[-1]

        open_price = float(candle["Open"])
        high_price = float(candle["High"])
        low_price = float(candle["Low"])
        close_price = float(candle["Close"])

        candle_range = high_price - low_price

        if candle_range <= 0:
            return None, "Invalid candle range"

        # Green Doji
        body_percent = (
            abs(close_price - open_price)
            / candle_range
            * 100.0
        )

        if close_price <= open_price:
            return None, "Not a green candle"

        if body_percent > DOJI_BODY_LIMIT:
            return None, "Doji body above 5%"

        # 52-week high
        high_52 = float(
            data["High"].tail(252).max()
        )

        if high_52 <= 0:
            return None, "Invalid 52W high"

        distance_from_high = (
            (high_52 - close_price)
            / high_52
            * 100.0
        )

        if (
            distance_from_high < 0
            or distance_from_high > HIGH_DISTANCE_LIMIT
        ):
            return None, "Outside 52W high range"

        # EMA calculations
        close = data["Close"].astype(float)

        ema_series = {
            "20": close.ewm(
                span=20,
                adjust=False
            ).mean(),

            "50": close.ewm(
                span=50,
                adjust=False
            ).mean(),

            "100": close.ewm(
                span=100,
                adjust=False
            ).mean(),

            "200": close.ewm(
                span=200,
                adjust=False
            ).mean(),
        }

        matched_emas = []

        for name, series in ema_series.items():

            ema_value = float(series.iloc[-1])

            if pd.isna(ema_value) or ema_value <= 0:
                continue

            if low_price <= ema_value <= high_price:
                matched_emas.append(name)
                continue

            if ema_value < low_price:
                distance = (
                    (low_price - ema_value)
                    / ema_value
                    * 100.0
                )
            else:
                distance = (
                    (ema_value - high_price)
                    / ema_value
                    * 100.0
                )

            if distance <= EMA_DISTANCE_LIMIT:
                matched_emas.append(name)

        if not matched_emas:
            return None, "No EMA near candle"

        latest_date = get_latest_data_date(data)

        result = {
            "symbol": symbol,
            "price": round(close_price, 2),
            "emas": matched_emas,
            "body": round(body_percent, 2),
            "high_distance": round(
                distance_from_high, 2
            ),
            "data_date": str(latest_date),
        }

        return result, "Technical match"

    except Exception as error:

        print(
            "Stock calculation error:",
            symbol,
            str(error)
        )

        return None, "Calculation error"


def check_market_cap(symbol):
    """Get market cap in crore rupees."""

    try:
        info = yf.Ticker(
            symbol + ".NS"
        ).get_info()

        market_cap = info.get("marketCap")

        if market_cap is None or market_cap <= 0:
            return False, None, "Market cap unavailable"

        market_cap_cr = (
            float(market_cap) / 10000000.0
        )

        eligible = (
            MIN_CAP_CR
            <= market_cap_cr
            <= MAX_CAP_CR
        )

        if eligible:
            return (
                True,
                round(market_cap_cr, 2),
                "Within range"
            )

        return (
            False,
            round(market_cap_cr, 2),
            "Outside range"
        )

    except Exception as error:

        return (
            False,
            None,
            "Lookup error: " + str(error)
        )


def send_telegram(matches, scan_date, latest_date):

    """Send scanner results with data verification."""

    if not BOT_TOKEN or not CHAT_ID:
        print(
            "Telegram secrets missing; notification not sent."
        )
        return

    url = (
        f"https://api.telegram.org/"
        f"bot{BOT_TOKEN}/sendMessage"
    )

    header = (
        "MY TRADING PRO - NSE DAILY SCANNER\n\n"
        f"Scan Date (IST): {scan_date}\n"
        f"Latest Market Data: {latest_date}\n"
        f"Freshness Limit: {MAX_DATA_AGE_DAYS} days\n"
        "Data Status: FRESH (age within limit)\n\n"
    )

    messages = []
    current_message = header

    for stock in matches:

        item = (
            f"{stock['symbol']}\n"
            f"Price: Rs {stock['price']:.2f}\n"
            f"Market Cap: Rs "
            f"{stock['market_cap_cr']:.2f} crore\n"
            f"EMA near candle: "
            f"{', '.join(stock['emas'])}\n"
            f"Green Doji body: {stock['body']}%\n"
            f"Distance from 52W high: "
            f"{stock['high_distance']}%\n"
            f"Latest Data Date: "
            f"{stock['data_date']}\n\n"
        )

        if len(current_message) + len(item) > 3800:
            messages.append(current_message)

            current_message = (
                "MY TRADING PRO - Continued\n\n"
            )

        current_message += item

    if current_message.strip():
        messages.append(current_message)

    for message in messages:

        response = requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=30
        )

        response.raise_for_status()

    print("Telegram notification sent.")


def run_scanner():

    print("MY TRADING PRO SCANNER STARTED")

    scan_date = str(today_ist())

    print("Today's Date (IST):", scan_date)

    print("Downloading NSE stock list...")

    symbols = get_nse_stocks()

    print(
        "Total NSE EQ Stocks:",
        len(symbols)
    )

    matches = []

    missing_data = 0
    batch_errors = 0
    technical_matches = 0
    market_cap_rejected = 0
    market_cap_unavailable = 0
    stale_data = 0
    insufficient_history = 0

    all_latest_dates = []

    for start in range(
        0,
        len(symbols),
        BATCH_SIZE
    ):

        batch = symbols[
            start:start + BATCH_SIZE
        ]

        tickers = [
            symbol + ".NS"
            for symbol in batch
        ]

        print(
            "Scanning:",
            start + 1,
            "to",
            min(
                start + BATCH_SIZE,
                len(symbols)
            )
        )

        try:

            prices = yf.download(
                tickers=tickers,
                period=PRICE_PERIOD,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
                timeout=30
            )

            if prices is None or prices.empty:

                missing_data += len(batch)

                print("Empty batch:", start + 1)

                continue

            for symbol in batch:

                ticker = symbol + ".NS"

                try:

                    data = get_ticker_data(
                        prices,
                        ticker
                    )

                    if data is None or data.empty:

                        missing_data += 1

                        print(
                            "Missing price data:",
                            symbol
                        )

                        continue

                    data = data.dropna(
                        how="all"
                    )

                    latest_date = (
                        get_latest_data_date(data)
                    )

                    if latest_date is None:

                        missing_data += 1
                        continue

                    all_latest_dates.append(
                        latest_date
                    )

                    fresh, latest_date, age_days = (
                        check_freshness(data)
                    )

                    if not fresh:

                        stale_data += 1

                        print(
                            "STALE DATA SKIPPED:",
                            symbol,
                            "Latest:",
                            latest_date,
                            "Age:",
                            age_days
                        )

                        continue

                    result, reason = check_stock(
                        symbol,
                        data
                    )

                    if result is None:

                        if reason == "Insufficient 2Y history":
                            insufficient_history += 1

                            print(
                                "2Y HISTORY INSUFFICIENT:",
                                symbol
                            )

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
                            cap_reason
                        )

                        continue

                    result["market_cap_cr"] = (
                        market_cap_cr
                    )

                    if eligible:

                        matches.append(result)

                        print(
                            "FINAL MATCH:",
                            result
                        )

                    else:

                        market_cap_rejected += 1

                        print(
                            "CAP REJECTED:",
                            symbol,
                            cap_reason
                        )

                except Exception as error:

                    missing_data += 1

                    print(
                        "Stock processing error:",
                        symbol,
                        str(error)
                    )

        except Exception as error:

            batch_errors += 1
            missing_data += len(batch)

            print(
                "Batch error:",
                str(error)
            )

        time.sleep(
            REQUEST_PAUSE_SECONDS
        )

    latest_market_date = (
        max(all_latest_dates)
        if all_latest_dates
        else None
    )

    if latest_market_date is not None:

        market_age = (
            today_ist() - latest_market_date
        ).days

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

    print(
        "Latest Market Data Date:",
        latest_market_date
    )

    print(
        "Market Data Age (Days):",
        market_age
    )

    print(
        "Global Data Freshness:",
        global_freshness
    )

    print("Total NSE Stocks:", len(symbols))
    print("Missing Data:", missing_data)
    print("Stale Data Skipped:", stale_data)

    print(
        "Insufficient 2Y History:",
        insufficient_history
    )

    print("Batch Errors:", batch_errors)

    print(
        "Technical Matches:",
        technical_matches
    )

    print(
        "Market Cap Rejected:",
        market_cap_rejected
    )

    print(
        "Market Cap Unavailable:",
        market_cap_unavailable
    )

    print(
        "Final Matches:",
        len(matches)
    )

    if matches:

        send_telegram(
            matches,
            scan_date,
            latest_market_date
        )

    else:

        print(
            "No final matching stocks today."
        )

    print(
        "MY TRADING PRO SCANNER COMPLETED."
    )


if __name__ == "__main__":

    run_scanner()
    
