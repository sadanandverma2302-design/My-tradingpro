import io
import os
import time
import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ==========================================================
# MY TRADING PRO - NSE + BSE DAILY SCANNER
# Daily data | 2Y history | Green Doji <= 5%
# Within 15% of 52-week high | Any EMA 20/50/100/200 within 1%
# Market cap: Rs 1,000-1,00,000 crore | Telegram report
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")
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

MIN_CAP_CR = 1000
MAX_CAP_CR = 100000
DOJI_BODY_LIMIT = 5.0
EMA_DISTANCE_LIMIT = 1.0
HIGH_DISTANCE_LIMIT = 15.0
PRICE_PERIOD = "2y"
MIN_HISTORY_CALENDAR_DAYS = 700
MIN_HISTORY_ROWS = 450
MIN_EMA_ROWS = 200
MAX_DATA_AGE_DAYS = 7
BATCH_SIZE = 50
REQUEST_PAUSE_SECONDS = 2
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_RETRIES = 2
SINGLE_TICKER_PAUSE_SECONDS = 0.25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("scanner.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("my_trading_pro")


def today_ist():
    return datetime.now(IST).date()


def make_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.bseindia.com/",
    })
    return s


def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in ("nan", "none", "null") else value


def get_nse_stocks(session):
    last_error = None
    try:
        session.get("https://www.nseindia.com/", timeout=20)
    except requests.RequestException as exc:
        log.warning("NSE warm-up failed: %s", exc)

    for url in NSE_URLS:
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content))
            df.columns = [str(c).strip().upper() for c in df.columns]
            if not {"SERIES", "SYMBOL"}.issubset(df.columns):
                raise ValueError("NSE CSV missing SERIES/SYMBOL")
            df = df[df["SERIES"].astype(str).str.strip().str.upper() == "EQ"]
            isin_col = next((c for c in df.columns if "ISIN" in c), None)
            out = []
            for _, row in df.iterrows():
                symbol = clean_text(row.get("SYMBOL"))
                if not symbol:
                    continue
                out.append({
                    "symbol": symbol,
                    "ticker": symbol + ".NS",
                    "exchange": "NSE",
                    "isin": clean_text(row.get(isin_col, "")) if isin_col else "",
                })
            if not out:
                raise ValueError("NSE EQ list is empty")
            log.info("NSE EQ instruments: %d", len(out))
            return out
        except Exception as exc:
            last_error = exc
            log.warning("NSE source failed %s: %s", url, exc)
    raise RuntimeError(f"NSE list unavailable: {last_error}")


def parse_bse_bhavcopy(content):
    text = content.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    header = None
    for i, line in enumerate(lines[:40]):
        normalized = line.replace('"', "").replace(" ", "").lower()
        if "fininstrmid" in normalized and "isin" in normalized:
            header = i
            break
    source = "\n".join(lines[header:]) if header is not None else text
    return pd.read_csv(io.StringIO(source), dtype=str, engine="python",
                        on_bad_lines="skip")


def get_bse_stocks(session):
    last_error = None
    for offset in range(15):
        day = today_ist() - timedelta(days=offset)
        date_text = day.strftime("%Y%m%d")
        url = BSE_BHAVCOPY_URL.format(date=date_text)
        try:
            r = session.get(url, timeout=30)
            if r.status_code != 200 or len(r.content) < 100:
                continue
            df = parse_bse_bhavcopy(r.content)
            df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
            required = {"FinInstrmId", "ISIN", "TckrSymb"}
            if not required.issubset(df.columns):
                raise ValueError("BSE bhavcopy columns not recognized")

            ids = pd.to_numeric(df["FinInstrmId"], errors="coerce")
            df = df[ids.between(100000, 999999)]
            out = []
            for _, row in df.iterrows():
                raw_id = pd.to_numeric(row.get("FinInstrmId"), errors="coerce")
                if pd.isna(raw_id):
                    continue
                code = str(int(raw_id))
                symbol = clean_text(row.get("TckrSymb")) or code
                isin = clean_text(row.get("ISIN"))
                out.append({
                    "symbol": symbol,
                    "ticker": code + ".BO",
                    "exchange": "BSE",
                    "isin": isin,
                })
            if out:
                log.info("BSE bhavcopy date %s; instruments %d",
                         date_text, len(out))
                return out
        except Exception as exc:
            last_error = exc
            log.warning("BSE attempt %s failed: %s", date_text, exc)
    raise RuntimeError(f"BSE bhavcopy unavailable: {last_error}")


def get_stock_universe():
    session = make_session()
    nse = get_nse_stocks(session)
    bse = get_bse_stocks(session)
    combined, seen_isin, seen_ticker = [], set(), set()
    # NSE first; if same ISIN is listed on both, use NSE ticker once.
    for item in nse + bse:
        isin, ticker = item["isin"], item["ticker"]
        if isin and isin in seen_isin:
            continue
        if ticker in seen_ticker:
            continue
        combined.append(item)
        seen_ticker.add(ticker)
        if isin:
            seen_isin.add(isin)
    log.info("NSE %d | BSE %d | Combined unique %d",
             len(nse), len(bse), len(combined))
    return combined


def normalize_price_data(data):
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        return None
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        return None
    data.columns = [str(c).strip().title() for c in data.columns]
    required = ["Open", "High", "Low", "Close"]
    if not all(c in data.columns for c in required):
        return None
    try:
        idx = pd.to_datetime(data.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        data.index = idx
    except Exception:
        return None
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required)
    data = data[(data["Open"] > 0) & (data["High"] > 0) &
                (data["Low"] > 0) & (data["Close"] > 0)]
    data = data[data["High"] >= data[["Open", "Close", "Low"]].max(axis=1)]
    data = data[data["Low"] <= data[["Open", "Close", "High"]].min(axis=1)]
    data = data[~data.index.duplicated(keep="last")].sort_index()
    return None if data.empty else data


def get_ticker_data(prices, ticker):
    if prices is None or prices.empty:
        return None
    if not isinstance(prices.columns, pd.MultiIndex):
        return normalize_price_data(prices)
    for level in range(prices.columns.nlevels):
        try:
            if ticker in prices.columns.get_level_values(level):
                extracted = prices.xs(ticker, axis=1, level=level, drop_level=True)
                if isinstance(extracted.columns, pd.MultiIndex):
                    extracted.columns = [
                        x[-1] if isinstance(x, tuple) else x
                        for x in extracted.columns
                    ]
                return normalize_price_data(extracted)
        except (KeyError, ValueError, IndexError):
            continue
    return None


def download_one_ticker(ticker):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                tickers=ticker, period=PRICE_PERIOD, interval="1d",
                auto_adjust=True, progress=False, threads=False,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
            )
            cleaned = normalize_price_data(raw)
            if cleaned is not None:
                return cleaned
        except Exception as exc:
            log.warning("Single ticker %s attempt %d: %s",
                        ticker, attempt + 1, exc)
        if attempt < DOWNLOAD_RETRIES:
            time.sleep(2 * (attempt + 1))
    return None


def download_batch(tickers):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                tickers=tickers, period=PRICE_PERIOD, interval="1d",
                group_by="ticker", auto_adjust=True, threads=False,
                progress=False, timeout=DOWNLOAD_TIMEOUT_SECONDS,
            )
            if raw is not None and not raw.empty:
                return raw
            log.warning("Empty batch download attempt %d", attempt + 1)
        except Exception as exc:
            log.warning("Batch attempt %d failed: %s", attempt + 1, exc)
        if attempt < DOWNLOAD_RETRIES:
            time.sleep(3 * (attempt + 1))
    return None


def check_freshness(data):
    if data is None or data.empty:
        return False, None, None
    latest = pd.Timestamp(data.index[-1]).date()
    age = (today_ist() - latest).days
    return 0 <= age <= MAX_DATA_AGE_DAYS, latest, age


def check_two_year_history(data):
    if data is None or data.empty:
        return False, 0, 0
    rows = len(data)
    span = (pd.Timestamp(data.index[-1]).date() -
            pd.Timestamp(data.index[0]).date()).days
    return rows >= MIN_HISTORY_ROWS and span >= MIN_HISTORY_CALENDAR_DAYS, rows, span


def check_stock(symbol, data, exchange, ticker):
    data = normalize_price_data(data)
    if data is None:
        return None, "Invalid/missing OHLC data"
    enough, rows, span = check_two_year_history(data)
    if not enough:
        return None, f"Insufficient 2Y history (rows={rows}, days={span})"
    if len(data) < MIN_EMA_ROWS:
        return None, "Insufficient EMA history"

    candle = data.iloc[-1]
    op, hi, lo, close = map(float, (
        candle["Open"], candle["High"], candle["Low"], candle["Close"]
    ))
    candle_range = hi - lo
    if candle_range <= 0 or close <= 0:
        return None, "Invalid candle"
    body_pct = abs(close - op) / candle_range * 100
    if close <= op:
        return None, "Not green candle"
    if body_pct > DOJI_BODY_LIMIT:
        return None, "Doji body above limit"

    high_52 = float(data["High"].tail(252).max())
    if high_52 <= 0:
        return None, "Invalid 52-week high"
    high_gap = (high_52 - close) / high_52 * 100
    if high_gap < 0 or high_gap > HIGH_DISTANCE_LIMIT:
        return None, "Outside 52-week-high range"

    close_series = data["Close"].astype(float)
    ema_values, matched = {}, []
    for period in (20, 50, 100, 200):
        ema = float(close_series.ewm(span=period, adjust=False).mean().iloc[-1])
        ema_values[str(period)] = round(ema, 2)
        if ema > 0 and abs(close - ema) / ema * 100 <= EMA_DISTANCE_LIMIT:
            matched.append(str(period))
    if not matched:
        return None, "No EMA within 1%"

    return {
        "symbol": symbol, "exchange": exchange, "ticker": ticker,
        "price": round(close, 2), "emas": matched,
        "ema_values": ema_values, "body": round(body_pct, 2),
        "high_distance": round(high_gap, 2),
        "data_date": str(pd.Timestamp(data.index[-1]).date()),
        "history_rows": rows, "history_days": span,
    }, "Technical match"


def check_market_cap(ticker):
    try:
        info = yf.Ticker(ticker).get_info()
        cap = info.get("marketCap")
        if cap is None or float(cap) <= 0:
            return False, None, "Market cap unavailable"
        cap_cr = float(cap) / 10000000
        return (MIN_CAP_CR <= cap_cr <= MAX_CAP_CR,
                round(cap_cr, 2), "Checked")
    except Exception as exc:
        return False, None, str(exc)


def load_previous_results():
    try:
        with open("previous_scan.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_results(matches, scan_date):
    # Keep a dated backup and latest comparison file.
    payload = {
        "scan_date": scan_date,
        "matches": matches,
    }
    with open("previous_scan.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open("latest_scan_backup.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def send_telegram_report(matches, scan_date, latest_date, total,
                         counts, previous):
    if not BOT_TOKEN or not CHAT_ID:
        log.warning("Telegram secrets missing; report not sent")
        return
    old_symbols = {
        x.get("ticker") for x in previous.get("matches", [])
        if isinstance(x, dict)
    }
    lines = [
        "MY TRADING PRO - NSE + BSE DAILY SCANNER",
        f"Scan date: {scan_date}",
        f"Latest market data: {latest_date}",
        f"Total instruments: {total}",
        f"Final matches: {len(matches)}",
        f"Technical matches: {counts['technical']}",
        f"Market-cap rejected: {counts['cap_rejected']}",
        f"Market-cap unavailable: {counts['cap_unavailable']}",
        f"Missing data: {counts['missing']}",
        f"Stale data: {counts['stale']}",
        f"Insufficient 2Y history: {counts['history']}",
        f"Batch errors: {counts['batch_errors']}",
        "",
    ]
    if not matches:
        lines.append("No final matching stocks today.")
    for item in matches:
        status = "PREVIOUS MATCH" if item["ticker"] in old_symbols else "NEW MATCH"
        lines.extend([
            f"{status}: {item['exchange']} {item['symbol']}",
            f"Ticker: {item['ticker']} | Price: Rs {item['price']}",
            f"Market cap: Rs {item['market_cap_cr']} crore",
            f"EMA within 1%: {', '.join(item['emas'])}",
            f"EMA values: {item['ema_values']}",
            f"Green Doji body: {item['body']}%",
            f"Distance from 52W high: {item['high_distance']}%",
            f"Data date: {item['data_date']}",
            "",
        ])

    text = "\n".join(lines)
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    # Telegram text limit is 4096 characters.
    chunks = [text[i:i + 3800] for i in range(0, len(text), 3800)]
    for chunk in chunks:
        response = requests.post(
            url, data={"chat_id": CHAT_ID, "text": chunk}, timeout=30
        )
        response.raise_for_status()
        if not response.json().get("ok"):
            raise RuntimeError("Telegram API rejected message")
    log.info("Telegram report sent")


def run_scanner():
    started = time.time()
    scan_date = str(today_ist())
    log.info("MY TRADING PRO NSE + BSE SCANNER STARTED")
    universe = get_stock_universe()
    total = len(universe)
    matches = []
    counts = {
        "technical": 0, "cap_rejected": 0, "cap_unavailable": 0,
        "missing": 0, "stale": 0, "history": 0, "batch_errors": 0,
    }
    latest_dates = []

    for start in range(0, total, BATCH_SIZE):
        batch = universe[start:start + BATCH_SIZE]
        tickers = [r["ticker"] for r in batch]
        prices = download_batch(tickers)
        if prices is None or prices.empty:
            counts["batch_errors"] += 1
            log.warning("Batch failed; using individual downloads")

        for record in batch:
            symbol, ticker, exchange = (
                record["symbol"], record["ticker"], record["exchange"]
            )
            try:
                data = get_ticker_data(prices, ticker) if prices is not None else None
                if data is None or data.empty:
                    data = download_one_ticker(ticker)
                    if data is not None:
                        time.sleep(SINGLE_TICKER_PAUSE_SECONDS)
                if data is None or data.empty:
                    counts["missing"] += 1
                    log.info("MISSING PRICE DATA: %s %s", exchange, symbol)
                    continue

                fresh, latest, age = check_freshness(data)
                if not fresh:
                    counts["stale"] += 1
                    log.info("STALE DATA: %s %s (%s days)", exchange, symbol, age)
                    continue
                latest_dates.append(latest)

                result, reason = check_stock(symbol, data, exchange, ticker)
                if result is None:
                    if reason.startswith("Insufficient 2Y history"):
                        counts["history"] += 1
                    continue
                counts["technical"] += 1

                cap_ok, cap_cr, cap_reason = check_market_cap(ticker)
                if cap_cr is None:
                    counts["cap_unavailable"] += 1
                    log.info("MARKET CAP UNAVAILABLE: %s %s", exchange, symbol)
                    continue
                if not cap_ok:
                    counts["cap_rejected"] += 1
                    continue
                result["market_cap_cr"] = cap_cr
                matches.append(result)

            except Exception:
                counts["missing"] += 1
                log.exception("STOCK ERROR: %s %s", exchange, symbol)

        time.sleep(REQUEST_PAUSE_SECONDS)

    # Rank only by transparent scanner criteria; not a buy/sell recommendation.
    matches.sort(key=lambda x: (
        x["high_distance"], x["body"], min(
            abs(x["price"] - v) / v for v in x["ema_values"].values() if v > 0
        )
    ))
    latest_date = str(max(latest_dates)) if latest_dates else "Unavailable"
    previous = load_previous_results()
    save_results(matches, scan_date)

    log.info("Scan completed in %.1f seconds; matches=%d",
             time.time() - started, len(matches))
    send_telegram_report(matches, scan_date, latest_date, total, counts, previous)


if __name__ == "__main__":
    run_scanner()
        
