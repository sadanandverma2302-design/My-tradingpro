
import os
import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf

# =========================
# MY TRADING PRO - NSE SCANNER
# =========================

NSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Market cap limits in crore rupees
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# Scanner settings
DOJI_BODY_LIMIT = 8.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0
BATCH_SIZE = 50
PRICE_PERIOD = "2y"
REQUEST_PAUSE_SECONDS = 2


def get_nse_stocks():
    """Download NSE equity list and keep EQ-series symbols."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.nseindia.com/",
        "Accept-Language": "en-US,en;q=0.9",
    })

    session.get("https://www.nseindia.com/", timeout=20)
    response = session.get(NSE_URL, timeout=30)
    response.raise_for_status()

    stocks = pd.read_csv(io.BytesIO(response.content))
    stocks.columns = stocks.columns.str.strip().str.upper()

    required_columns = {"SERIES", "SYMBOL"}
    if not required_columns.issubset(stocks.columns):
        raise ValueError(
            "NSE equity CSV is missing SERIES or SYMBOL columns"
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
    """Extract one ticker's OHLC data from yfinance batch output."""
    if prices is None or prices.empty:
        return None

    if not isinstance(prices.columns, pd.MultiIndex):
        return prices.copy()

    level0 = prices.columns.get_level_values(0)
    level1 = prices.columns.get_level_values(1)

    if ticker in level0:
        return prices[ticker].copy()

    if ticker in level1:
        return prices.xs(ticker, axis=1, level=1).copy()

    return None


def has_fresh_data(data):
    """Accept only data dated today in India."""
    if data is None or data.empty:
        return False

    latest_date = pd.Timestamp(data.index[-1]).date()
    today_ist = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    return latest_date == today_ist


def check_stock(symbol, data):
    """Apply Doji, 52-week-high and EMA-proximity filters."""
    try:
        required = ["Open", "High", "Low", "Close"]

        if data is None or data.empty:
            return None

        data = data.copy()
        data.columns = [
            str(col).strip() for col in data.columns
        ]

        if not all(column in data.columns for column in required):
            return None

        data = data.dropna(
            subset=required
        ).sort_index()

        if len(data) < 252:
            return None

        candle = data.iloc[-1]

        open_price = float(candle["Open"])
        high_price = float(candle["High"])
        low_price = float(candle["Low"])
        close_price = float(candle["Close"])

        candle_range = high_price - low_price

        if candle_range <= 0:
            return None

        # Green Doji: green candle and body below 8% of range
        body_percent = (
            abs(close_price - open_price)
            / candle_range
            * 100.0
        )

        if not (
            close_price > open_price
            and body_percent < DOJI_BODY_LIMIT
        ):
            return None

        # 52-week high from latest 252 sessions
        high_52 = float(data["High"].tail(252).max())

        if pd.isna(high_52) or high_52 <= 0:
            return None

        distance_from_high = (
            (high_52 - close_price) / high_52 * 100.0
        )

        if distance_from_high > HIGH_DISTANCE_LIMIT:
            return None

        close = data["Close"].astype(float)

        ema_series = {
            "20": close.ewm(
                span=20, adjust=False
            ).mean(),
            "50": close.ewm(
                span=50, adjust=False
            ).mean(),
            "100": close.ewm(
                span=100, adjust=False
            ).mean(),
            "200": close.ewm(
                span=200, adjust=False
            ).mean(),
        }

        matched_emas = []

        for name, series in ema_series.items():
            ema_value = float(series.iloc[-1])

            if pd.isna(ema_value) or ema_value <= 0:
                continue

            # EMA inside candle range
            if low_price <= ema_value <= high_price:
                matched_emas.append(name)
            else:
                if ema_value < low_price:
                    distance = (
                        (low_price - ema_value)
                        / ema_value * 100.0
                    )
                else:
                    distance = (
                        (ema_value - high_price)
                        / ema_value * 100.0
                    )

                if distance <= EMA_DISTANCE_LIMIT:
                    matched_emas.append(name)

        if not matched_emas:
            return None

        return {
            "symbol": symbol,
            "price": round(close_price, 2),
            "emas": matched_emas,
            "body": round(body_percent, 2),
            "high_distance": round(distance_from_high, 2),
        }

    except Exception as error:
        print(
            "Stock calculation error:",
            symbol,
            str(error)
        )
        return None


def check_market_cap(symbol):
    """
    Return eligibility, market cap in crore and reason.
    """
    try:
        info = yf.Ticker(symbol + ".NS").get_info()
        market_cap = info.get("marketCap")

        if market_cap is None or market_cap <= 0:
            return False, None, "Market cap unavailable"

        market_cap_cr = float(market_cap) / 10000000.0

        eligible = (
            MIN_CAP_CR <= market_cap_cr <= MAX_CAP_CR
        )

        if eligible:
            return True, round(market_cap_cr, 2), "Within range"

        return False, round(market_cap_cr, 2), "Outside range"

    except Exception as error:
        return False, None, "Lookup error: " + str(error)


def send_telegram(matches):
    """Send matching stocks in safe-sized Telegram messages."""
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram secrets missing; notification not sent.")
        return

    url = (
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    )

    header = "MY TRADING PRO - NSE DAILY SCANNER\n\n"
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
            f"{stock['high_distance']}%\n\n"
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
            timeout=30,
        )
        response.raise_for_status()

    print("Telegram notification sent.")


def run_scanner():
    print("Downloading NSE stock list...")

    symbols = get_nse_stocks()

    print("Total NSE EQ stocks:", len(symbols))

    matches = []
    missing_data = 0
    batch_errors = 0
    technical_matches = 0
    market_cap_rejected = 0
    market_cap_unavailable = 0
    stale_data = 0

    for start in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[start:start + BATCH_SIZE]
        tickers = [
            symbol + ".NS" for symbol in batch
        ]

        print(
            "Scanning:",
            start + 1,
            "to",
            min(start + BATCH_SIZE, len(symbols)),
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
                timeout=30,
            )

            if prices is None or prices.empty:
                missing_data += len(batch)
                print("Empty batch:", start + 1)
                continue

            for symbol in batch:
                ticker = symbol + ".NS"

                try:
                    data = get_ticker_data(
                        prices, ticker
                    )

                    if data is None or data.empty:
                        missing_data += 1
                        print(
                            "Missing price data:",
                            symbol
                        )
                        continue

                    data = data.dropna(how="all")

                    # Skip stale or outdated daily data
                    if not has_fresh_data(data):
                        stale_data += 1
                        print(
                            "STALE DATA SKIPPED:",
                            symbol
                        )
                        continue

                    result = check_stock(symbol, data)

                    if result is None:
                        continue

                    technical_matches += 1

                    eligible, market_cap_cr, reason = (
                        check_market_cap(symbol)
                    )

                    if market_cap_cr is None:
                        market_cap_unavailable += 1
                        print(
                            "MARKET CAP UNAVAILABLE:",
                            symbol,
                            reason,
                        )
                        continue

                    result["market_cap_cr"] = market_cap_cr

                    if eligible:
                        matches.append(result)
                        print("FINAL MATCH:", result)
                    else:
                        market_cap_rejected += 1
                        print(
                            "CAP REJECTED:",
                            result,
                            "|",
                            reason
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
            print("Batch error:", str(error))

        time.sleep(REQUEST_PAUSE_SECONDS)

    print("\n========== SCANNER REPORT ==========")
    print("Total NSE Stocks:", len(symbols))
    print("Missing Data:", missing_data)
    print("Stale Data Skipped:", stale_data)
    print("Batch Errors:", batch_errors)
    print("Technical Matches:", technical_matches)
    print("Market Cap Rejected:", market_cap_rejected)
    print("Market Cap Unavailable:", market_cap_unavailable)
    print("Final Matches:", len(matches))

    if matches:
        send_telegram(matches)
    else:
        print("No final matching stocks today.")

    print("Scanner completed.")


if __name__ == "__main__":
    run_scanner()
    
