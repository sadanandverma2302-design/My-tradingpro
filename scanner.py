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


def _session_with_headers():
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
    """Return NSE EQ records with symbol, ticker, ISIN and exchange."""

    try:
        warm = session.get("https://www.nseindia.com/", timeout=20)
        print("NSE homepage warm-up HTTP:", warm.status_code)
    except requests.RequestException as error:
        print("NSE homepage warm-up warning:", str(error))

    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]

    last_error = None
    for url in urls:
        try:
            response = session.get(url, timeout=30)
            print("NSE equity CSV HTTP:", response.status_code, url)
            response.raise_for_status()

            frame = pd.read_csv(io.BytesIO(response.content))
            frame.columns = frame.columns.str.strip().str.upper()

            if not {"SERIES", "SYMBOL"}.issubset(frame.columns):
                raise ValueError("NSE CSV missing SERIES or SYMBOL")

            frame = frame[
                frame["SERIES"].astype(str).str.strip().str.upper() == "EQ"
            ]

            isin_col = next(
                (col for col in frame.columns if "ISIN" in col), None
            )

            records = []
            for _, row in frame.iterrows():
                symbol = str(row["SYMBOL"]).strip()
                if not symbol or symbol.lower() == "nan":
                    continue
                isin = (
                    str(row[isin_col]).strip()
                    if isin_col and pd.notna(row[isin_col])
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

        except Exception as error:
            last_error = error
            print("NSE equity source failed:", str(error))

    raise RuntimeError(f"NSE equity list unavailable: {last_error}")


def get_bse_stocks(session):
    """
    Build a BSE equity universe from the latest available official BSE
    daily equity bhavcopy. This includes scrips present in that bhavcopy;
    it is not a guaranteed complete master of currently listed scrips.
    """

    today = today_ist()
    last_error = None

    for offset in range(0, 15):
        day = today - pd.Timedelta(days=offset)
        day_text = pd.Timestamp(day).strftime("%Y%m%d")
        url = (
            "https://www.bseindia.com/download/BhavCopy/Equity/"
            f"BhavCopy_BSE_CM_0_0_0_{day_text}_F_0000.CSV"
        )

        try:
            response = session.get(url, timeout=30)
            if response.status_code != 200:
                continue

            if len(response.content) < 100:
                continue

            frame = pd.read_csv(io.BytesIO(response.content))
            frame.columns = frame.columns.str.strip()

            required = {"FinInstrmId", "ISIN", "TckrSymb"}
            if not required.issubset(frame.columns):
                raise ValueError(
                    "BSE bhavcopy columns not recognized: "
                    + ", ".join(frame.columns[:12].astype(str))
                )

            # BSE equity bhavcopy contains cash-market scrips.
            # Retain valid six-digit BSE security codes.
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
                code = str(int(row["FinInstrmId"]))
                symbol = str(row["TckrSymb"]).strip()
                isin = str(row["ISIN"]).strip()

                if not code or code == "0":
                    continue

                records.append({
                    "symbol": symbol if symbol and symbol.lower() != "nan" else code,
                    "ticker": code + ".BO",
                    "exchange": "BSE",
                    "isin": isin if isin.lower() != "nan" else "",
                })

            if records:
                print(
                    "BSE bhavcopy date:", day_text,
                    "BSE equity scrips:", len(records)
                )
                return records

        except Exception as error:
            last_error = error
            print("BSE bhavcopy attempt failed:", day_text, str(error))

    raise RuntimeError(
        "Could not retrieve recent BSE equity bhavcopy. "
        f"Last error: {last_error}"
    )


def get_stock_universe():
    """Combine NSE and BSE; prefer NSE ticker for duplicate ISINs."""

    session = _session_with_headers()
    nse_records = get_nse_stocks(session)
    bse_records = get_bse_stocks(session)

    combined = []
    seen_isins = set()
    seen_tickers = set()

    # Add NSE first, so dual-listed companies use the NSE price series once.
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
        "Note: BSE universe is based on scrips in latest available "
        "daily bhavcopy, not a guaranteed full active listing master."
    )

    return combined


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


def check_stock(symbol, data, exchange, ticker):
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
    }

    return result, "Technical match"


def check_market_cap(ticker):
    """Get market capitalization in crore rupees."""

    try:
        info = yf.Ticker(ticker).get_info()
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
                "Telegram API returned an unsuccessful response"
            )

    print("Telegram report sent.")


def run_scanner():
    print("MY TRADING PRO NSE + BSE SCANNER STARTED")
    scan_date = str(today_ist())

    print("Downloading NSE and BSE equity universes...")
    universe = get_stock_universe()
    print("Total unique instruments:", len(universe))

    matches = []
    missing_data = 0
    batch_errors = 0
    technical_matches = 0
    market_cap_rejected = 0
    market_cap_unavailable = 0
    stale_data = 0
    insufficient_history = 0
    all_latest_dates = []

    for start in range(0, len(universe), BATCH_SIZE):
        batch = universe[start:start + BATCH_SIZE]
        tickers = [record["ticker"] for record in batch]

        print(
            f"Scanning instruments: {start + 1} to "
            f"{min(start + BATCH_SIZE, len(universe))}"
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

            for record in batch:
                symbol = record["symbol"]
                ticker = record["ticker"]
                exchange = record["exchange"]

                try:
                    data = get_ticker_data(prices, ticker)

                    if data is None or data.empty:
                        missing_data += 1
                        print("MISSING PRICE DATA:", exchange, symbol, ticker)
                        continue

                    latest_date = get_latest_data_date(data)
                    if latest_date is None:
                        missing_data += 1
                        print("MISSING LATEST DATE:", exchange, symbol)
                        continue

                     
                    all_latest_dates.append(latest_date)

                    fresh, latest_date, age_days = check_freshness(data)
                    if not fresh:
                        stale_data += 1
                        print(
                            "STALE DATA SKIPPED:",
                            exchange, symbol,
                            "Latest:", latest_date,
                            "Age:", age_days,
                        )
                        continue

                    result, reason = check_stock(
                        symbol, data, exchange, ticker
                    )

                    if result is None:
                        if reason.startswith("Insufficient 2Y history"):
                            insufficient_history += 1
                            print(
                                "2Y HISTORY INSUFFICIENT:",
                                exchange, symbol, reason
                            )
                        continue

                    technical_matches += 1
                    
                    except Exception as e:
                        missing_data += 1
                        print("STOCK ERROR:", exchange, symbol, str(e))

            except Exception as e:
                print("BATCH DOWNLOAD ERROR:", str(e))
                missing_data += len(batch)
                continue
                
