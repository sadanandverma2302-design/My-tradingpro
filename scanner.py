import io
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf


# ==========================================================
# MY TRADING PRO - NSE + BSE DAILY SCANNER
# Full scanner: 2Y history, freshness, Doji, 52W high, EMA,
# market-cap filter and optional Telegram report.
# ==========================================================

NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]

BSE_BHAVCOPY_URL = (
    "https://www.bseindia.com/download/BhavCopy/Equity/"
    "BhavCopy_BSE_CM_0_0_0_{date}_F_0000.CSV"
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Market capitalization (crore INR)
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# Technical rules
DOJI_BODY_LIMIT = 5.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0

# History and freshness
PRICE_PERIOD = "2y"
MIN_HISTORY_CALENDAR_DAYS = 700
MIN_HISTORY_ROWS = 450
MIN_EMA_ROWS = 200
MAX_DATA_AGE_DAYS = 7

# Download controls
BATCH_SIZE = 50
REQUEST_PAUSE_SECONDS = 2
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_RETRIES = 2
SINGLE_TICKER_PAUSE_SECONDS = 0.25

IST = ZoneInfo("Asia/Kolkata")


def today_ist():
    return datetime.now(IST).date()


def make_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "text/csv,application/csv,*/*;q=0.8"
        ),
        "Referer": "https://www.bseindia.com/",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    })
    return session


def get_nse_stocks(session):
    """Download NSE EQ list and return normalized instrument records."""
    last_error = None

    try:
        warm = session.get("https://www.nseindia.com/", timeout=20)
        print("NSE homepage warm-up HTTP:", warm.status_code)
    except requests.RequestException as exc:
        print("NSE homepage warm-up warning:", exc)

    for url in NSE_URLS:
        try:
            response = session.get(url, timeout=30)
            print("NSE equity CSV HTTP:", response.status_code, url)
            response.raise_for_status()

            frame = pd.read_csv(io.BytesIO(response.content))
            frame.columns = [str(c).strip().upper() for c in frame.columns]

            if not {"SERIES", "SYMBOL"}.issubset(frame.columns):
                raise ValueError("NSE CSV missing SERIES or SYMBOL columns")

            frame = frame[
                frame["SERIES"].astype(str).str.strip().str.upper() == "EQ"
            ]

            isin_col = next(
                (col for col in frame.columns if "ISIN" in col), None
            )

            records = []
            for _, row in frame.iterrows():
                symbol = str(row.get("SYMBOL", "")).strip()
                if not symbol or symbol.lower() == "nan":
                    continue

                raw_isin = row.get(isin_col, "") if isin_col else ""
                isin = (
                    str(raw_isin).strip()
                    if pd.notna(raw_isin) and str(raw_isin).lower() != "nan"
                    else ""
                )

                records.append({
                    "symbol": symbol,
                    "ticker": symbol + ".NS",
                    "exchange": "NSE",
                    "isin": isin,
                })

            if not records:
                raise ValueError("NSE EQ list is empty")

            print("NSE EQ symbols downloaded:", len(records))
            return records

        except Exception as exc:
            last_error = exc
            print("NSE equity source failed:", str(exc))

    raise RuntimeError(f"NSE equity list unavailable: {last_error}")


def read_bse_bhavcopy(content):
    """
    Read BSE bhavcopy defensively.
    Some downloads contain preamble/format changes, so locate the real
    header row instead of assuming it is always the first line.
    """
    raw_text = content.decode("utf-8-sig", errors="replace")
    lines = raw_text.splitlines()

    header_index = None
    for index, line in enumerate(lines[:40]):
        normalized = line.replace('"', "").replace(" ", "").lower()
        if (
            "fininstrmid" in normalized
            and "isin" in normalized
            and "tckrsymb" in normalized
        ):
            header_index = index
            break

    if header_index is not None:
        frame = pd.read_csv(
            io.StringIO("\n".join(lines[header_index:])),
            dtype=str,
            engine="python",
            on_bad_lines="skip",
        )
    else:
        # Fallback for a normal CSV whose header uses a different layout.
        frame = pd.read_csv(
            io.BytesIO(content),
            dtype=str,
            engine="python",
            on_bad_lines="skip",
        )

    frame.columns = [str(c).strip().replace("\ufeff", "") for c in frame.columns]
    return frame


def get_bse_stocks(session):
    """
    Build the BSE universe from the latest available daily equity bhavcopy.
    It is not represented as a complete official active-listing master.
    """
    today = today_ist()
    last_error = None

    for offset in range(0, 15):
        day = today - timedelta(days=offset)
        date_text = day.strftime("%Y%m%d")
        url = BSE_BHAVCOPY_URL.format(date=date_text)

        try:
            response = session.get(url, timeout=30)
            if response.status_code != 200 or len(response.content) < 100:
                continue

            frame = read_bse_bhavcopy(response.content)
            required = {"FinInstrmId", "ISIN", "TckrSymb"}

            if not required.issubset(set(frame.columns)):
                raise ValueError(
                    "BSE columns not recognized: "
                    + ", ".join(frame.columns[:15].astype(str))
                )

            frame["FinInstrmId"] = pd.to_numeric(
                frame["FinInstrmId"], errors="coerce"
            )
            frame = frame.dropna(subset=["FinInstrmId"])
            frame = frame[
                (frame["FinInstrmId"] >= 100000)
                & (frame["FinInstrmId"] <= 999999)
            ]

            records = []
            for _, row in frame.iterrows():
                code = str(int(float(row["FinInstrmId"])))
                raw_symbol = row.get("TckrSymb", "")
                raw_isin = row.get("ISIN", "")

                symbol = (
                    str(raw_symbol).strip()
                    if pd.notna(raw_symbol) and str(raw_symbol).lower() != "nan"
                    else code
                )
                isin = (
                    str(raw_isin).strip()
                    if pd.notna(raw_isin) and str(raw_isin).lower() != "nan"
                    else ""
                )

                records.append({
                    "symbol": symbol,
                    "ticker": code + ".BO",
                    "exchange": "BSE",
                    "isin": isin,
                })

            if records:
                print(
                    "BSE bhavcopy date:", date_text,
                    "BSE equity scrips:", len(records)
                )
                return records

        except Exception as exc:
            last_error = exc
            print("BSE bhavcopy attempt failed:", date_text, str(exc))

    raise RuntimeError(
        "Could not retrieve recent BSE equity bhavcopy. "
        f"Last error: {last_error}"
    )


def get_stock_universe():
    """Combine NSE and BSE, preferring NSE for duplicate ISINs."""
    session = make_session()
    nse_records = get_nse_stocks(session)
    bse_records = get_bse_stocks(session)

    combined = []
    seen_isins = set()
    seen_tickers = set()

    # NSE first: dual-listed companies use the NSE ticker once.
    for record in nse_records + bse_records:
        isin = record["isin"]
        ticker = record["ticker"]

        if isin and isin in seen_isins:
            continue
        if ticker in seen_tickers:
            continue

        combined.append(record)
        seen_tickers.add(ticker)
        if isin:
            seen_isins.add(isin)

    print("NSE unique EQ stocks:", len(nse_records))
    print("BSE bhavcopy EQ scrips:", len(bse_records))
    print("Combined unique instruments:", len(combined))
    print(
        "Note: BSE universe comes from the latest available daily bhavcopy; "
        "it is not a guaranteed complete active listing master."
    )
    return combined


def normalize_price_data(data):
    """Clean OHLC data and normalize the date index."""
    if data is None or data.empty:
        return None

    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        return None

    data.columns = [str(col).strip().title() for col in data.columns]
    required = ["Open", "High", "Low", "Close"]

    if not all(col in data.columns for col in required):
        return None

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
    """Extract one ticker from yfinance MultiIndex or single-ticker output."""
    if prices is None or prices.empty:
        return None

    if not isinstance(prices.columns, pd.MultiIndex):
        return normalize_price_data(prices)

    for level in range(prices.columns.nlevels):
        try:
            if ticker in prices.columns.get_level_values(level):
                extracted = prices.xs(
                    ticker, axis=1, level=level, drop_level=True
                )

                if isinstance(extracted.columns, pd.MultiIndex):
                    # Keep the remaining field names (Open/High/Low/Close).
                    extracted.columns = [
                        item[-1] if isinstance(item, tuple) else item
                        for item in extracted.columns
                    ]

                return normalize_price_data(extracted)
        except (KeyError, ValueError, IndexError):
            continue

    return None


def download_one_ticker(ticker):
    """Fallback download for a ticker missing from a batch result."""
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            data = yf.download(
                tickers=ticker,
                period=PRICE_PERIOD,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
            )
            cleaned = normalize_price_data(data)
            if cleaned is not None and not cleaned.empty:
                return cleaned
        except Exception as exc:
            print(
                "SINGLE TICKER DOWNLOAD ERROR:",
                ticker, "attempt", attempt + 1, str(exc)
            )

        if attempt < DOWNLOAD_RETRIES:
            time.sleep(2 * (attempt + 1))

    return None


def download_batch(tickers):
    """Retry batch download and return its result, if available."""
    for attempt in range(DOWNLOAD_RETRIES + 1):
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
            if prices is not None and not prices.empty:
                return prices
            print("EMPTY BATCH DOWNLOAD, attempt:", attempt + 1)
        except Exception as exc:
            print("BATCH DOWNLOAD ERROR, attempt:", attempt + 1, str(exc))

        if attempt < DOWNLOAD_RETRIES:
            time.sleep(3 * (attempt + 1))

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
    return 0 <= age_days <= MAX_DATA_AGE_DAYS, latest_date, age_days


def check_two_year_history(data):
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


def check_stock(symbol, data, exchange, ticker):
    """Apply 2Y history, green Doji, 52-week-high and EMA filters."""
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

    body_percent = abs(close_price - open_price) / candle_range * 100.0

    if close_price <= open_price:
        return None, "Not a green candle"
    if body_percent > DOJI_BODY_LIMIT:
        return None, "Doji body above 5%"

    # Latest 252 available daily sessions.
    high_52 = float(data["High"].tail(252).max())
    if high_52 <= 0:
        return None, "Invalid 52W high"

    distance_from_high = (high_52 - close_price) / high_52 * 100.0
    if (
        distance_from_high < 0
        or distance_from_high > HIGH_DISTANCE_LIMIT
    ):
        return None, "Outside 52W high range"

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

        distance = abs(close_price - ema_value) / ema_value * 100.0
        if distance <= EMA_DISTANCE_LIMIT:
            matched_emas.append(str(period))

    if not matched_emas:
        return None, "No EMA within 1% of close"

    return {
        "symbol": symbol,
        "exchange": exchange,
        "ticker": ticker,
        "price": round(close_price, 2),
        "emas": matched_emas,
        "ema_values": ema_values,
        "body": round(body_percent, 2),
        "high_distance": round(distance_from_high, 2),
        "data_date": str(latest_date),
        "history_rows": rows,
        "history_calendar_days": span_days,
    }, "Technical match"


def check_market_cap(ticker):
    """Return market cap in crore INR using Yahoo Finance metadata."""
    try:
        info = yf.Ticker(ticker).get_info()
        market_cap = info.get("marketCap")

        if market_cap is None or float(market_cap) <= 0:
            return False, None, "Market cap unavailable"

        market_cap_cr = float(market_cap) / 10000000.0
        if MIN_CAP_CR <= market_cap_cr <= MAX_CAP_CR:
            return True, round(market_cap_cr, 2), "Within range"

        return False, round(market_cap_cr, 2), "Outside range"

    except Exception as exc:
        return False, None, "Lookup error: " + str(exc)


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
        "MY TRADING PRO - NSE + BSE DAILY SCANNER\n\n"
        f"Scan Date (IST): {scan_date}\n"
        f"Latest Market Data: {latest_market_date}\n"
        f"Global Data Freshness: {global_freshness}\n\n"
        f"Total Unique NSE + BSE Instruments: {total_stocks}\n"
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
                f"{stock['exchange']}: {stock['symbol']}\n"
                f"Yahoo Ticker: {stock['ticker']}\n"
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
                "Telegram API returned an unsuccessful response: "
                + str(payload)
            )

    print("Telegram report sent.")


  
def run_scanner():
    print("MY TRADING PRO NSE + BSE SCANNER STARTED")
    scan_date = str(today_ist())

    print("Downloading NSE and BSE equity universes...")
    universe = get_stock_universe()
    total_stocks = len(universe)
    print("Total unique instruments:", total_stocks)

    matches = []
    missing_data = 0
    batch_errors = 0
    technical_matches = 0
    market_cap_rejected = 0
    market_cap_unavailable = 0
    stale_data = 0
    insufficient_history = 0
    all_latest_dates = []

    for start in range(0, total_stocks, BATCH_SIZE):
        batch = universe[start:start + BATCH_SIZE]
        tickers = [record["ticker"] for record in batch]

        try:
            prices = download_batch(tickers)

            if prices is None or prices.empty:
                batch_errors += 1
                print("BATCH DOWNLOAD FAILED; using individual downloads.")

            for record in batch:
                symbol = record["symbol"]
                ticker = record["ticker"]
                exchange = record["exchange"]

                try:
                    data = (
                        get_ticker_data(prices, ticker)
                        if prices is not None else None
                    )

                    if data is None or data.empty:
                        data = download_one_ticker(ticker)
                        if data is not None:
                            time.sleep(SINGLE_TICKER_PAUSE_SECONDS)

                    if data is None or data.empty:
                        missing_data += 1
                        print("MISSING PRICE DATA:", exchange, symbol)
                        continue

                    fresh, latest_date, age_days = check_freshness(data)

                    if not fresh:
                        stale_data += 1
                        print("STALE DATA:", exchange, symbol)
                        continue

                    all_latest_dates.append(latest_date)

                    result, reason = check_stock(
                        symbol, data, exchange, ticker
                    )

                    if result is None:
                        if reason.startswith("Insufficient 2Y history"):
                            insufficient_history += 1
                        continue

                    technical_matches += 1

                    cap_ok, cap_cr, cap_reason = check_market_cap(ticker)

                    if cap_cr is None:
                        market_cap_unavailable += 1
                        print("MARKET CAP UNAVAILABLE:", exchange, symbol)
                        continue

                    if not cap_ok:
                        market_cap_rejected += 1
                        continue

                    result["market_cap_cr"] = cap_cr
                    matches.append(result)

                except Exception as exc:
                    missing_data += 1
                    print("STOCK ERROR:", exchange, symbol, str(exc))

        except Exception as exc:
            batch_errors += 1
            print("BATCH PROCESSING ERROR:", str(exc))

        time.sleep(REQUEST_PAUSE_SECONDS)

    latest_market_date = (
        max(all_latest_dates) if all_latest_dates else None
    )

    global_freshness = (
        "FRESH"
        if latest_market_date is not None
        and (today_ist() - latest_market_date).days <= MAX_DATA_AGE_DAYS
        else "STALE / UNAVAILABLE"
    )

    send_telegram_report(
        matches,
        scan_date,
        str(latest_market_date) if latest_market_date else "Unavailable",
        global_freshness,
        total_stocks,
        insufficient_history,
        technical_matches,
        market_cap_rejected,
        market_cap_unavailable,
        missing_data,
        stale_data,
        batch_errors,
    )


if __name__ == "__main__":
    run_scanner()
    
