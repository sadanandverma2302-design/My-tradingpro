 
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


def get_nse_stocks():
    session = requests.Session()

         headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/csv,application/csv,*/*",
        "Referer": "https://www.nseindia.com/",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive"
    }

    session.headers.update(headers)

    session.get(
        "https://www.nseindia.com/",
        timeout=20
    )

    response = session.get(
        NSE_URL,
        timeout=30
    )

    response.raise_for_status()

    df = pd.read_csv(io.BytesIO(response.content))
    df.columns = df.columns.str.strip().str.upper()

    df = df[df["SERIES"].astype(str).str.strip() == "EQ"]

    return df["SYMBOL"].dropna().unique().tolist()

 
def check_stock(symbol, data):
    try:
        if len(data) < 252:
            return None

        close = data["Close"].dropna()

        if len(close) < 252:
            return None
         
 

        candle = data.iloc[-1]

        if pd.isna(candle["Open"]) or pd.isna(candle["Close"]):
            return None

        candle_range = candle["High"] - candle["Low"]

        if candle_range <= 0:
            return None

        body_percent = (
            abs(candle["Close"] - candle["Open"])
            / candle_range
        ) * 100

        # Green Doji: Body below 8%
        green_doji = (
            candle["Close"] > candle["Open"]
            and body_percent < 8
        )

        if not green_doji:
            return None

        # 52 Week High: Maximum 15% below
        high_52 = data["High"].tail(252).max()

        if pd.isna(high_52) or high_52 <= 0:
            return None

        near_high = candle["Close"] >= high_52 * 0.85

        if not near_high:
            return None

        # Calculate EMAs
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema100 = close.ewm(span=100, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()

        # EMA Alignment
        strong_ema = (
            ema20.iloc[-1] > ema50.iloc[-1] >
            ema100.iloc[-1] > ema200.iloc[-1]
        )

        # All four EMAs Rising
        ema_rising = (
            ema20.iloc[-1] > ema20.iloc[-5] and
            ema50.iloc[-1] > ema50.iloc[-5] and
            ema100.iloc[-1] > ema100.iloc[-5] and
            ema200.iloc[-1] > ema200.iloc[-5]
        )

        if not (strong_ema and ema_rising):
            return None

       
        # EMA Proximity: Candle Range + Maximum 1%
        ema_values = {
            "20": ema20.iloc[-1],
            "50": ema50.iloc[-1],
            "100": ema100.iloc[-1],
            "200": ema200.iloc[-1]
        }

        matched_emas = []

        for name, ema_value in ema_values.items():

            if pd.isna(ema_value) or ema_value <= 0:
                continue

            low = candle["Low"]
            high = candle["High"]

            if low <= ema_value <= high:
                matched_emas.append(name)

            else:
                if ema_value < low:
                    distance = ((low - ema_value) / ema_value) * 100
                else:
                    distance = ((ema_value - high) / ema_value) * 100

                if distance <= 1:
                    matched_emas.append(name)

        if not matched_emas:
            return None
 

        return {
            "symbol": symbol,
            "price": float(candle["Close"]),
            "emas": matched_emas,
            "body": round(body_percent, 2)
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

    message = "🚀 MY TRADING PRO\n"
    message += "NSE DAILY SCANNER\n\n"

    for stock in matches:
        message += (
            f"📈 {stock['symbol']}\n"
            f"Price: ₹{stock['price']:.2f}\n"
            f"EMA: {', '.join(stock['emas'])}\n"
            f"Doji Body: {stock['body']}%\n\n"
        )

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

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
    batch_size = 50

    for start in range(0, len(symbols), batch_size):

        batch = symbols[start:start + batch_size]
        tickers = [s + ".NS" for s in batch]

        print(
            "Scanning:",
            start + 1,
            "to",
            min(start + batch_size, len(symbols))
        )

        try:
            prices = yf.download(
                tickers=tickers,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False
            )

            if prices.empty:
                continue

            if not isinstance(prices.columns, pd.MultiIndex):
                print("Unexpected price data format")
                continue

            available_tickers = prices.columns.get_level_values(0)

            for symbol in batch:

                ticker = symbol + ".NS"

                try:
                    if ticker not in available_tickers:
                        continue

                    data = prices[ticker].dropna()

                    result = check_stock(symbol, data)

                    if result and check_market_cap(symbol):
                        matches.append(result)
                        print("MATCH:", result)

                except Exception as error:
                    print(symbol, error)

        except Exception as error:
            print("Batch error:", error)

        time.sleep(2)

    print("Total matches:", len(matches))

    if matches:
        send_telegram(matches)
    else:
        print("No matching stocks today.")


if __name__ == "__main__":
    run_scanner()
