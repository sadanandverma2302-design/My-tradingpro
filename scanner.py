
import os
import io
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import yfinance as yf


# ==========================================
# MY TRADING PRO - NSE DAILY SCANNER V2
# ==========================================

NSE_URL = (
    "https://nsearchives.nseindia.com/"
    "content/equities/EQUITY_L.csv"
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


# ==========================================
# SCANNER SETTINGS
# ==========================================

MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

DOJI_BODY_LIMIT = 5.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0

BATCH_SIZE = 50
PRICE_PERIOD = "2y"

MIN_HISTORY_SESSIONS = 400
MIN_HISTORY_DAYS = 700
MIN_52W_SESSIONS = 252

MAX_DATA_AGE_DAYS = 7
REQUEST_PAUSE_SECONDS = 2

IST = ZoneInfo("Asia/Kolkata")


# ==========================================
# NSE STOCK LIST
# ==========================================

def get_nse_stocks():
    """Download NSE EQ stock list."""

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
            "NSE CSV missing SERIES or SYMBOL"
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
        raise ValueError("NSE EQ list is empty")

    return symbols


# ==========================================
# EXTRACT YFINANCE TICKER DATA
# ==========================================

def get_ticker_data(prices, ticker):

    if prices is None or prices.empty:
        return None

    if not isinstance(
        prices.columns,
        pd.MultiIndex
    ):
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


# ==========================================
# CLEAN DAILY DATA
# ==========================================

def clean_daily_data(data):

    if data is None or data.empty:
        return None

    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        return None

    data.columns = [
        str(col).strip().title()
        for col in data.columns
    ]

    required = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    if not all(
        col in data.columns
        for col in required
    ):
        return None

    for col in required:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=required
    )

    data = data[
        (data["Open"] > 0)
        & (data["High"] > 0)
        & (data["Low"] > 0)
        & (data["Close"] > 0)
    ]

    data = data.sort_index()

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data if not data.empty else None


# ==========================================
# DATA FRESHNESS CHECK
# ==========================================

def has_fresh_data(data):

    if data is None or data.empty:
        return False

    latest_date = pd.Timestamp(
        data.index[-1]
    ).date()

    today_ist = datetime.now(IST).date()

    age_days = (
        today_ist - latest_date
    ).days

    if age_days < 0:
        return False

    if age_days > MAX_DATA_AGE_DAYS:
        return False

    return True


# ==========================================
# TWO YEAR HISTORICAL DATA CHECK
# ==========================================

def has_two_year_history(data):

    if data is None or data.empty:
        return False

    if len(data) < MIN_HISTORY_SESSIONS:
        return False

    first_date = pd.Timestamp(
        data.index[0]
    ).date()

    last_date = pd.Timestamp(
        data.index[-1]
    ).date()

    history_days = (
        last_date - first_date
    ).days

    return history_days >= MIN_HISTORY_DAYS


# ==========================================
# TECHNICAL STOCK FILTER
# ==========================================

def check_stock(symbol, data):

    try:

        data = clean_daily_data(data)

        if data is None:
            return None

        if not has_two_year_history(data):
            print(
                "INSUFFICIENT 2Y HISTORY:",
                symbol
            )
            return None

        if len(data) < MIN_52W_SESSIONS:
            return None

        candle = data.iloc[-1]

        open_price = float(candle["Open"])
        high_price = float(candle["High"])
        low_price = float(candle["Low"])
        close_price = float(candle["Close"])

        candle_range = (
            high_price - low_price
        )

        if candle_range <= 0:
            return None

        # ----------------------------------
        # GREEN DOJI - MAXIMUM 5%
        # ----------------------------------

        body_percent = (
            abs(close_price - open_price)
            / candle_range
            * 100.0
        )

        if not (
            close_price > open_price
            and body_percent <= DOJI_BODY_LIMIT
        ):
            return None

        # ----------------------------------
        # 52 WEEK HIGH FILTER
        # ----------------------------------

        high_52 = float(
            data["High"]
            .tail(MIN_52W_SESSIONS)
            .max()
        )

        if pd.isna(high_52) or high_52 <= 0:
            return None

        distance_from_high = (
            (high_52 - close_price)
            / high_52
            * 100.0
        )

        if (
            distance_from_high < 0
            or distance_from_high > HIGH_DISTANCE_LIMIT
        ):
            return None

        # ----------------------------------
        # EMA 20, 50, 100, 200
        # PROXIMITY FROM CLOSING PRICE
        # ----------------------------------

        close = data["Close"].astype(float)

        ema_periods = [20, 50, 100, 200]

        matched_emas = []

        for period in ema_periods:

            ema_value = float(
                close.ewm(
                    span=period,
                    adjust=False
                ).mean().iloc[-1]
            )

            if (
                pd.isna(ema_value)
                or ema_value <= 0
            ):
                continue

            distance = (
                abs(close_price - ema_value)
                / ema_value
                * 100.0
            )

            if distance <= EMA_DISTANCE_LIMIT:
                matched_emas.append(str(period))

        if not matched_emas:
            return None

        return {
            "symbol": symbol,
            "price": round(close_price, 2),
            "emas": matched_emas,
            "body": round(body_percent, 2),
            "high_distance": round(
                distance_from_high, 2
            ),
        }

    except Exception as error:

        print(
            "Stock calculation error:",
            symbol,
            str(error)
        )

        return None


# ==========================================
# MARKET CAP FILTER
# ==========================================

def check_market_cap(symbol):

    try:

        info = yf.Ticker(
            symbol + ".NS"
        ).get_info()

        market_cap = info.get("marketCap")

        if market_cap is None:
            return False, None, "Market cap unavailable"

        market_cap_cr = (
            float(market_cap) / 10000000.0
        )

        if market_cap_cr <= 0:
            return False, None, "Invalid market cap"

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


# ==========================================
# TELEGRAM NOTIFICATION
# ==========================================

def send_telegram(matches):

    if not BOT_TOKEN or not CHAT_ID:

        print(
            "Telegram secrets missing; "
            "notification not sent."
        )

        return

    url = (
        f"https://api.telegram.org/"
        f"bot{BOT_TOKEN}/sendMessage"
    )

    header = (
        "MY TRADING PRO - NSE DAILY SCANNER\n\n"
    )

    messages = []
    current_message = header

    for stock in matches:

        item = (
            f"{stock['symbol']}\n"
            f"Price: Rs {stock['price']:.2f}\n"
            f"Market Cap: Rs "
            f"{stock['market_cap_cr']:.2f} crore\n"
            f"EMA near close: "
            f"{', '.join(stock['emas'])}\n"
            f"Green Doji body: "
            f"{stock['body']}%\n"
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
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):
            raise RuntimeError(
                "Telegram API rejected message"
            )

    print("Telegram notification sent.")


# ==========================================
# MAIN SCANNER
# ==========================================

def run_scanner():

    print("MY TRADING PRO SCANNER STARTED")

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

                print("EMPTY BATCH")

                continue

            for symbol in batch:

                ticker = symbol + ".NS"

                try:

                    data = get_ticker_data(
                        prices,
                        ticker
                    )

                    data = clean_daily_data(data)

                    if data is None:

                        missing_data += 1

                        print(
                            "MISSING DATA:",
                            symbol
                        )

                        continue

                    # ----------------------------------
                    # FRESHNESS VALIDATION
                    # ----------------------------------

                    if not has_fresh_data(data):

                        stale_data += 1

                        print(
                            "STALE DATA SKIPPED:",
                            symbol
                        )

                        continue

                    # ----------------------------------
                    # TWO YEAR VALIDATION
                    # ----------------------------------

                    if not has_two_year_history(data):

                        insufficient_history += 1

                        print(
                            "2Y HISTORY INSUFFICIENT:",
                            symbol
                        )

                        continue

                    # ----------------------------------
                    # TECHNICAL FILTER
                    # ----------------------------------

                    result = check_stock(
                        symbol,
                        data
                    )

                    if result is None:
                        continue

                    technical_matches += 1

                    # ----------------------------------
                    # MARKET CAP VALIDATION
                    # ----------------------------------

                    (
                        eligible,
                        market_cap_cr,
                        reason
                    ) = check_market_cap(symbol)

                    if market_cap_cr is None:

                        market_cap_unavailable += 1

                        print(
                            "MARKET CAP UNAVAILABLE:",
                            symbol,
                            reason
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
                            reason
                        )

                except Exception as error:

                    missing_data += 1

                    print(
                        "STOCK PROCESSING ERROR:",
                        symbol,
                        str(error)
                    )

        except Exception as error:

            batch_errors += 1

            missing_data += len(batch)

            print(
                "BATCH ERROR:",
                str(error)
            )

        time.sleep(
            REQUEST_PAUSE_SECONDS
        )

    # ======================================
    # FINAL SCANNER REPORT
    # ======================================

    print("\n========== SCANNER REPORT ==========")

    print(
        "Total NSE Stocks:",
        len(symbols)
    )

    print(
        "Missing Data:",
        missing_data
    )

    print(
        "Stale Data Skipped:",
        stale_data
    )

    print(
        "Insufficient 2Y History:",
        insufficient_history
    )

    print(
        "Batch Errors:",
        batch_errors
    )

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

    # --------------------------------------
    # SEND TELEGRAM RESULTS
    # --------------------------------------

    if matches:

        send_telegram(matches)

    else:

        print(
            "No final matching stocks today."
        )

    print(
        "MY TRADING PRO SCANNER COMPLETED."
    )


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    run_scanner()
            
