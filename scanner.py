
import os
import io
import time
import requests
import pandas as pd
import yfinance as yf

NSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

MIN_CAP = 1000
MAX_CAP = 100000

DOJI_BODY_LIMIT = 8
EMA_DISTANCE_LIMIT = 1
HIGH_DISTANCE_LIMIT = 15

BATCH_SIZE = 50


def get_nse_stocks():
    session = requests.Session()

    headers = {
        "User-Agent": "Mozilla/5.0 Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.nseindia.com/",
        "Accept-Language": "en-US,en;q=0.9"
    }

    session.headers.update(headers)

    session.get("https://www.nseindia.com/", timeout=20)

    response = session.get(NSE_URL, timeout=30)
    response.raise_for_status()

    df = pd.read_csv(io.BytesIO(response.content))
    df.columns = df.columns.str.strip().str.upper()

    df = df[
        df["SERIES"].astype(str).str.strip() == "EQ"
    ]

    return df["SYMBOL"].dropna().unique().tolist()


def get_ticker_data(prices, ticker, batch_size):

    if not isinstance(prices.columns, pd.MultiIndex):
        if batch_size == 1:
            return prices
        return None

    if ticker in prices.columns.get_level_values(0):
        return prices[ticker]

    if ticker in prices.columns.get_level_values(1):
        return prices.xs(ticker, axis=1, level=1)

    return None


def check_stock(symbol, data):

    try:
        required = ["Open", "High", "Low", "Close"]

        if not all(col in data.columns for col in required):
            return None

        data = data.copy()
        data = data.dropna(subset=required)
        data = data.sort_index()

        close = data["Close"].dropna()

        if len(data) < 252 or len(close) < 252:
            return None

        candle = data.iloc[-1]

        if not all(pd.notna(candle[x]) for x in required):
            return None

        candle_range = candle["High"] - candle["Low"]

        if candle_range <= 0:
            return None

        # Green Doji: Body below 8%

        body_percent = (
            abs(candle["Close"] - candle["Open"])
            / candle_range
        ) * 100

        green_doji = (
            candle["Close"] > candle["Open"]
            and body_percent < DOJI_BODY_LIMIT
        )

        if not green_doji:
            return None

        # 52 Week High

        high_52 = data["High"].tail(252).max()

        if pd.isna(high_52) or high_52 <= 0:
            return None

        distance_from_high = (
            (high_52 - candle["Close"]) / high_52
        ) * 100

        if distance_from_high > HIGH_DISTANCE_LIMIT:
            return None

        # Calculate EMA

        ema20 = close.ewm(
            span=20, adjust=False
        ).mean()

        ema50 = close.ewm(
            span=50, adjust=False
        ).mean()

        ema100 = close.ewm(
            span=100, adjust=False
        ).mean()

        ema200 = close.ewm(
            span=200, adjust=False
        ).mean()

        ema_values = {
            "20": ema20.iloc[-1],
            "50": ema50.iloc[-1],
            "100": ema100.iloc[-1],
            "200": ema200.iloc[-1]
        }

        # Any one EMA proximity

        matched_emas = []

        low = candle["Low"]
        high = candle["High"]

        for name, ema_value in ema_values.items():

            if pd.isna(ema_value) or ema_value <= 0:
                continue

            if low <= ema_value <= high:
                matched_emas.append(name)

            else:
                if ema_value < low:
                    distance = (
                        (low - ema_value) / ema_value
                    ) * 100
                else:
                    distance = (
                        (ema_value - high) / ema_value
                    ) * 100

                if distance <= EMA_DISTANCE_LIMIT:
                    matched_emas.append(name)

        if not matched_emas:
            return None

        # EMA trend information (not a rejection filter)

        rising_emas = []

        for name, ema_series in {
            "20": ema20,
            "50": ema50,
            "100": ema100,
            "200": ema200
        }.items():

            if ema_series.iloc[-1] > ema_series.iloc[-5]:
                rising_emas.append(name)

        return {
            "symbol": symbol,
            "price": round(float(candle["Close"]), 2),
            "emas": matched_emas,
            "rising_emas": rising_emas,
            "body": round(body_percent, 2),
            "high_distance": round(distance_from_high, 2)
        }

    except Exception as error:
        print("Stock error:", symbol, error)
        return None


def check_market_cap(symbol):

    try:
        info = yf.Ticker(symbol + ".NS").get_info()

        cap = info.get("marketCap")

        if not cap:
            return False

        cap_cr = cap / 10000000

        return MIN_CAP <= cap_cr <= MAX_CAP

    except Exception as error:
        print("Market cap error:", symbol, error)
        return False


def send_telegram(matches):

    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram secrets missing!")
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    messages = []
    current_message = (
        "🚀 MY TRADING PRO\n"
        "NSE DAILY SCANNER\n\n"
    )

    for stock in matches:

        item = (
            f"📈 {stock['symbol']}\n"
            f"Price: ₹{stock['price']:.2f}\n"
            f"EMA: {', '.join(stock['emas'])}\n"
            f"Rising EMA: {', '.join(stock['rising_emas'])}\n"
            f"Doji Body: {stock['body']}%\n"
            f"Distance from 52W High: "
            f"{stock['high_distance']}%\n\n"
        )

        if len(current_message) + len(item) > 3800:
            messages.append(current_message)
            current_message = "MY TRADING PRO - Continued\n\n"

        current_message += item

    if current_message:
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


def run_scanner():

    print("Downloading NSE stock list...")

    symbols = get_nse_stocks()

    print("Total NSE EQ stocks:", len(symbols))

    matches = []
    missing_data = 0
    technical_matches = 0
    cap_rejected = 0
    batch_errors = 0

    for start in range(0, len(symbols), BATCH_SIZE):

        batch = symbols[start:start + BATCH_SIZE]
        tickers = [s + ".NS" for s in batch]

        print(
            "Scanning:",
            start + 1,
            "to",
            min(start + BATCH_SIZE, len(symbols))
        )

        try:
            prices = yf.download(
                tickers=tickers,
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
                timeout=30
            )

            if prices.empty:
                missing_data += len(batch)
                print("Empty batch:", start + 1)
                continue

            for symbol in batch:

                ticker = symbol + ".NS"

                try:
                    data = get_ticker_data(
                        prices, ticker, len(batch)
                    )

                    if data is None or data.empty:
                        missing_data += 1
                        print("Missing data:", symbol)
                        continue

                    data = data.dropna(how="all")

                    result = check_stock(symbol, data)

                    if result:

                        technical_matches += 1

                        if check_market_cap(symbol):
                            matches.append(result)
                            print("MATCH:", result)

                                                else:
                            cap_rejected += 1
                            print("CAP REJECTED:", result)

                except Exception as error:
                    missing_data += 1
                    print("Stock processing error:", symbol, error)

        except Exception as error:
            batch_errors += 1
            missing_data += len(batch)
            print("Batch error:", error)

        time.sleep(2)

    print("\n========== SCANNER REPORT ==========")

    print("Total NSE Stocks:", len(symbols))
    print("Missing Data:", missing_data)
    print("Batch Errors:", batch_errors)
    print("Technical Matches:", technical_matches)
    print("Market Cap Rejected:", cap_rejected)
    print("Final Matches:", len(matches))

    if matches:
        send_telegram(matches)
    else:
        print("No matching stocks today.")

    print("Scanner completed.")


if __name__ == "__main__":
    run_scanner()
 
