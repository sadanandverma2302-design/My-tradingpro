 
import os
import requests
import yfinance as yf
import pandas as pd

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def scan_stock(symbol):
    try:
        stock = yf.Ticker(symbol + ".NS")
        data = stock.history(period="1y", interval="1d")

        if len(data) < 200:
            return None

        info = stock.info
        market_cap = info.get("marketCap", 0)
        cap_cr = market_cap / 10000000

        # Small/Mid cap filter
        if not (1000 <= cap_cr <= 20000):
            return None

        close = data["Close"]
        open_price = data["Open"]
        high = data["High"]
        low = data["Low"]

        current = data.iloc[-1]
        candle_range = current["High"] - current["Low"]

        if candle_range <= 0:
            return None

        body_percent = (
            abs(current["Close"] - current["Open"])
            / candle_range
        ) * 100

        green_doji = (
            current["Close"] > current["Open"]
            and body_percent < 8
        )

        high_52 = high.max()

        near_52_high = current["Close"] >= high_52 * 0.85

        ema_list = [20, 50, 100, 200]
        matched_emas = []

        for period in ema_list:
            ema = close.ewm(span=period, adjust=False).mean().iloc[-1]

            if current["Low"] <= ema <= current["High"]:
                matched_emas.append(str(period))

        if green_doji and near_52_high and matched_emas:
            return (
                f"{symbol} | Price: {current['Close']:.2f} | "
                f"Market Cap: {cap_cr:.0f} Cr | "
                f"EMA: {', '.join(matched_emas)}"
            )

    except Exception as e:
        print(symbol, e)

    return None


def run_scanner():
    with open("stocks.txt", "r") as file:
        symbols = [
            line.strip()
            for line in file
            if line.strip()
        ]

    matches = []

    for symbol in symbols:
        result = scan_stock(symbol)
        if result:
            matches.append(result)

    if matches and BOT_TOKEN and CHAT_ID:
        message = "🚀 MY TRADING PRO ALERT\n\n"
        message += "\n".join(matches)

        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=20
        )

    print("Scanner completed. Matches:", len(matches))


if __name__ == "__main__":
    run_scanner()
