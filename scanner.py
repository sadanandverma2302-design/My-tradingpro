
import io
import os
import time
import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ==========================================================
# MY TRADING PRO - NSE + BSE ADVANCED DAILY SCANNER
# VCP + PRICE CONTRACTION + VOLUME DRY-UP + GREEN DOJI
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")

NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]

BSE_URLS = [
    "https://www.bseindia.com/downloads1/Equity.csv",
]

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# MARKET CAP
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# HISTORY
PRICE_PERIOD = "2y"
MIN_HISTORY_ROWS = 450
MIN_HISTORY_DAYS = 700
MAX_DATA_AGE_DAYS = 7

# 52 WEEK HIGH
HIGH_DISTANCE_LIMIT = 15.0

# DOJI
DOJI_BODY_MAX = 5.0

# VCP
VCP_LOOKBACK = 60
VCP_WINDOW = 10
VCP_MIN_CONTRACTIONS = 3
VOLUME_AVG_PERIOD = 20
VOLUME_DRYUP_RATIO = 0.80

# MOMENTUM
MIN_ATR_PERCENT = 2.0
MIN_20D_RETURN = 0.0

# CHOPPY CHART
CHOPPY_PERIOD = 14
MAX_CHOPPINESS = 61.8

# VOLUME PRICE CONFIRMATION
VOLUME_CONFIRMATION_RATIO = 1.20

# DOWNLOAD
BATCH_SIZE = 40
REQUEST_PAUSE_SECONDS = 2
DOWNLOAD_RETRIES = 2
DOWNLOAD_TIMEOUT = 60

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("scanner.log", encoding="utf-8"),
    ],
)

log = logging.getLogger("MY_TRADING_PRO")


# ==========================================================
# BASIC FUNCTIONS
# ==========================================================

def today_ist():
    return datetime.now(IST).date()


def make_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/json,*/*",
        "Referer": "https://www.nseindia.com/",
    })
    return session


def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    if value.lower() in ("nan", "none", "null"):
        return ""
    return value


def download_csv(session, urls):
    last_error = None

    for url in urls:
        try:
            response = session.get(url, timeout=40)
            response.raise_for_status()

            df = pd.read_csv(io.BytesIO(response.content))
            if not df.empty:
                return df

        except Exception as exc:
            last_error = exc
            log.warning("CSV failed %s: %s", url, exc)

    raise RuntimeError(str(last_error))


# ==========================================================
# NSE STOCK LIST
# ==========================================================

def get_nse_stocks():
    session = make_session()

    for home in (
        "https://www.nseindia.com/",
        "https://www.nseindia.com/market-data/live-equity-market",
    ):
        try:
            session.get(home, timeout=25)
        except Exception:
            pass

    df = download_csv(session, NSE_URLS)
    df.columns = [str(c).strip().upper() for c in df.columns]

    if not {"SYMBOL", "SERIES"}.issubset(df.columns):
        raise ValueError("Invalid NSE equity master")

    df = df[
        df["SERIES"].astype(str).str.strip().str.upper() == "EQ"
    ]

    stocks = []

    for _, row in df.iterrows():
        symbol = clean_text(row.get("SYMBOL"))

        if not symbol:
            continue

        stocks.append({
            "symbol": symbol,
            "ticker": symbol + ".NS",
            "exchange": "NSE",
            "isin": clean_text(row.get("ISIN")),
        })

    if not stocks:
        raise ValueError("NSE stock list empty")

    log.info("NSE instruments: %d", len(stocks))
    return stocks


# ==========================================================
# BSE STOCK LIST
# ==========================================================

def get_bse_stocks():
    session = make_session()
    df = download_csv(session, BSE_URLS)

    df.columns = [
        str(c).strip().upper().replace(" ", "")
        for c in df.columns
    ]

    code_col = next(
        (c for c in df.columns
         if c in ("SECURITYCODE", "SC_CODE", "SCRIPCODE")),
        None
    )

    symbol_col = next(
        (c for c in df.columns
         if c in ("SECURITYID", "SC_NAME", "SCRIPID")),
        None
    )

    isin_col = next(
        (c for c in df.columns if "ISIN" in c),
        None
    )

    if not code_col or not symbol_col:
        raise ValueError(
            "BSE master format changed; cannot identify security columns"
        )

    stocks = []

    for _, row in df.iterrows():
        code = clean_text(row.get(code_col))
        symbol = clean_text(row.get(symbol_col))

        if not code.isdigit() or not symbol:
            continue

        if isin_col and clean_text(row.get(isin_col)) == "":
            continue

        stocks.append({
            "symbol": symbol,
            "ticker": code + ".BO",
            "exchange": "BSE",
            "isin": clean_text(row.get(isin_col)) if isin_col else "",
        })

    if not stocks:
        raise ValueError("BSE stock list empty")

    log.info("BSE instruments: %d", len(stocks))
    return stocks


# ==========================================================
# PRICE DATA NORMALIZATION
# ==========================================================

def normalize_price_data(data):
    if data is None or not isinstance(data, pd.DataFrame):
        return None

    if data.empty:
        return None

    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        return None

    data.columns = [str(c).strip().title() for c in data.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]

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

    data = data[
        (data["Open"] > 0) &
        (data["High"] > 0) &
        (data["Low"] > 0) &
        (data["Close"] > 0) &
        (data["Volume"] > 0)
    ]

    data = data[
        (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1)) &
        (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
    ]

    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    return None if data.empty else data


def get_ticker_data(prices, ticker):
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
                return normalize_price_data(extracted)
        except Exception:
            continue

    return None


# ==========================================================
# YAHOO DOWNLOAD
# ==========================================================

def download_one_ticker(ticker):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                ticker,
                period=PRICE_PERIOD,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=DOWNLOAD_TIMEOUT,
            )

            cleaned = normalize_price_data(raw)

            if cleaned is not None:
                return cleaned

        except Exception as exc:
            log.warning(
                "Download %s attempt %d: %s",
                ticker, attempt + 1, exc
            )

        if attempt < DOWNLOAD_RETRIES:
            time.sleep(2 * (attempt + 1))

    return None


def download_batch(tickers):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                tickers=tickers,
                period=PRICE_PERIOD,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=DOWNLOAD_TIMEOUT,
            )

            if raw is not None and not raw.empty:
                return raw

        except Exception as exc:
            log.warning("Batch attempt %d: %s", attempt + 1, exc)

        if attempt < DOWNLOAD_RETRIES:
            time.sleep(3 * (attempt + 1))

    return None


# ==========================================================
# DATA QUALITY
# ==========================================================

def check_freshness(data):
    if data is None or data.empty:
        return False, None, None

    latest = pd.Timestamp(data.index[-1]).date()
    age = (today_ist() - latest).days

    return 0 <= age <= MAX_DATA_AGE_DAYS, latest, age


def check_history(data):
    if data is None or data.empty:
        return False, 0, 0

    rows = len(data)

    days = (
        pd.Timestamp(data.index[-1]).date() -
        pd.Timestamp(data.index[0]).date()
    ).days

    return (
        rows >= MIN_HISTORY_ROWS and
        days >= MIN_HISTORY_DAYS,
        rows,
        days,
    )


# ==========================================================
# GREEN DOJI - THREE BODY SIZES
# ==========================================================

def check_green_doji(candle):
    op = float(candle["Open"])
    hi = float(candle["High"])
    lo = float(candle["Low"])
    close = float(candle["Close"])

    candle_range = hi - lo

    if candle_range <= 0:
        return None

    if close <= op:
        return None

    body_pct = abs(close - op) / candle_range * 100

    if body_pct > DOJI_BODY_MAX:
        return None

    if body_pct <= 1.5:
        doji_type = "SMALL GREEN DOJI"
    elif body_pct <= 3.0:
        doji_type = "MEDIUM GREEN DOJI"
    else:
        doji_type = "LARGE GREEN DOJI"

    return {
        "type": doji_type,
        "body_pct": round(body_pct, 2),
    }


# ==========================================================
# 52 WEEK HIGH
# ==========================================================

def check_52_week_high(data):
    high_52 = float(data["High"].tail(252).max())
    close = float(data["Close"].iloc[-1])

    if high_52 <= 0:
        return False, None

    gap = (high_52 - close) / high_52 * 100

    return (
        0 <= gap <= HIGH_DISTANCE_LIMIT,
        round(gap, 2),
    )


# ==========================================================
# PRICE MOMENTUM AND FAST MOVEMENT
# ==========================================================

def check_momentum(data):
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)

    if len(data) < 150:
        return None

    close_now = float(close.iloc[-1])
    close_20 = float(close.iloc[-21])
    close_50 = float(close.iloc[-51])
    close_150 = float(close.iloc[-151])

    return_20 = (close_now / close_20 - 1) * 100

    if return_20 <= MIN_20D_RETURN:
        return None

    # ATR percentage
    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)

    atr = float(tr.rolling(14).mean().iloc[-1])
    atr_pct = atr / close_now * 100

    if atr_pct < MIN_ATR_PERCENT:
        return None

    # Long-term positive trend
    if close_50 <= close_150:
        return None

    return {
        "return_20d": round(return_20, 2),
        "atr_pct": round(atr_pct, 2),
    }


# ==========================================================
# CHOPPINESS INDEX
# ==========================================================

def calculate_choppiness(data):
    period = CHOPPY_PERIOD

    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    close = data["Close"].astype(float)

    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)

    tr_sum = tr.rolling(period).sum()
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()

    denominator = highest - lowest

    if denominator.iloc[-1] <= 0:
        return None

    value = (
        100 *
        (
            __import__("math").log10(
                tr_sum.iloc[-1] / denominator.iloc[-1]
            )
        ) /
        __import__("math").log10(period)
    )

    return round(float(value), 2)


# ==========================================================
# VCP - PRICE CONTRACTION
# ==========================================================

def check_vcp(data):
    if len(data) < VCP_LOOKBACK + 10:
        return None

    recent = data.iloc[-VCP_LOOKBACK - 1:-1]

    window = VCP_WINDOW
    contractions = []

    # Divide the recent history into six sequential windows.
    # Each newer window should have a smaller price range.
    for end in range(len(recent), 0, -window):
        start = max(0, end - window)
        segment = recent.iloc[start:end]

        if len(segment) < window:
            continue

        high = float(segment["High"].max())
        low = float(segment["Low"].min())

        if low <= 0:
            return None

        contractions.append((high - low) / low * 100)

        if len(contractions) >= 4:
            break

    if len(contractions) < VCP_MIN_CONTRACTIONS:
        return None

    # Reverse: oldest to newest
    contractions = list(reversed(contractions))

    for i in range(1, len(contractions)):
        if contractions[i] >= contractions[i - 1]:
            return None

    # Volume dry-up
    volumes = data["Volume"].astype(float)

    old_volume = float(
        volumes.iloc[-30:-10].mean()
    )

    recent_volume = float(
        volumes.iloc[-10:-1].mean()
    )

    if old_volume <= 0:
        return None

    dryup_ratio = recent_volume / old_volume

    if dryup_ratio > VOLUME_DRYUP_RATIO:
        return None

    return {
        "contractions": [
            round(x, 2) for x in contractions
        ],
        "volume_dryup": round(dryup_ratio, 2),
    }


# ==========================================================
# PRICE + VOLUME CONFIRMATION
# ==========================================================

def check_price_volume_confirmation(data):
    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)

    if len(data) < 22:
        return False, None

    # VCP setup: latest Green Doji is expected to have lower volume.
    # Breakout confirmation is evaluated separately when it occurs.
    today_close = float(close.iloc[-1])
    yesterday_close = float(close.iloc[-2])

    average_volume = float(volume.iloc[-21:-1].mean())
    today_volume = float(volume.iloc[-1])

    if average_volume <= 0:
        return False, None

    volume_ratio = today_volume / average_volume

    return (
        today_close > yesterday_close,
        round(volume_ratio, 2),
    )


# ==========================================================
# TECHNICAL STOCK CHECK
# ==========================================================

def check_stock(record, data):
    symbol = record["symbol"]
    exchange = record["exchange"]
    ticker = record["ticker"]

    data = normalize_price_data(data)

    if data is None:
        return None, "Invalid OHLCV"

    enough, rows, days = check_history(data)

    if not enough:
        return None, "Insufficient 2Y history"

    # Last fully completed daily candle.
    candle = data.iloc[-1]

    # 1. Green Doji
    doji = check_green_doji(candle)

    if not doji:
        return None, "Last candle is not Green Doji"

    # 2. 52 Week High
    high_ok, high_gap = check_52_week_high(data)

    if not high_ok:
        return None, "Outside 52W high range"

    # 3. Momentum
    momentum = check_momentum(data)

    if not momentum:
        return None, "Momentum/fast movement failed"

    # 4. Clean chart
    chop = calculate_choppiness(data)

    if chop is None or chop >= MAX_CHOPPINESS:
        return None, "Choppy chart"

    # 5. VCP and volume dry-up
    vcp = check_vcp(data)

    if not vcp:
        return None, "VCP/Volume dry-up failed"

    # 6. Price and volume confirmation
    price_up, volume_ratio = check_price_volume_confirmation(data)

    if not price_up:
        return None, "Price confirmation failed"

    close = float(candle["Close"])

    return {
        "symbol": symbol,
        "exchange": exchange,
        "ticker": ticker,
        "price": round(close, 2),
        "doji_type": doji["type"],
        "doji_body": doji["body_pct"],
        "high_distance": high_gap,
        "return_20d": momentum["return_20d"],
        "atr_pct": momentum["atr_pct"],
        "choppiness": chop,
        "contractions": vcp["contractions"],
        "volume_dryup": vcp["volume_dryup"],
        "volume_ratio": volume_ratio,
        "data_date": str(pd.Timestamp(data.index[-1]).date()),
        "history_rows": rows,
        "history_days": days,
    }, "Technical match"


# ==========================================================
# MARKET CAP AND SECTOR
# ==========================================================

def get_stock_info(ticker):
    """Return market-cap details and an explicit eligibility status."""
    try:
        info = yf.Ticker(ticker).get_info()
        cap = info.get("marketCap")

        if cap is None or float(cap) <= 0:
            return {"eligible": False, "available": False}

        cap_cr = float(cap) / 10000000
        return {
            "eligible": MIN_CAP_CR <= cap_cr <= MAX_CAP_CR,
            "available": True,
            "market_cap_cr": round(cap_cr, 2),
            "sector": str(info.get("sector") or "Unknown"),
            "industry": str(info.get("industry") or "Unknown"),
        }
    except Exception as exc:
        log.warning("Info failed %s: %s", ticker, exc)
        return {"eligible": False, "available": False}


def check_sector_strength(candidates):
    """
    Calculate average 20-day return of each represented sector.
    Compare it with NIFTY 50 20-day return.

    This is a sector proxy, not an official sector-index ranking.
    """

    if not candidates:
        return []

    try:
        benchmark = yf.download(
            "^NSEI",
            period="3mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )

        if benchmark is None or benchmark.empty:
            log.warning("NIFTY benchmark unavailable")
            return []

        if isinstance(benchmark.columns, pd.MultiIndex):
            benchmark.columns = benchmark.columns.get_level_values(0)

        benchmark_close = benchmark["Close"].dropna()

        if len(benchmark_close) < 21:
            return []

        nifty_return = (
            float(benchmark_close.iloc[-1]) /
            float(benchmark_close.iloc[-21]) - 1
        ) * 100

    except Exception as exc:
        log.warning("Benchmark error: %s", exc)
        return []

    sector_returns = {}

    for item in candidates:
        sector = item.get("sector", "Unknown")

        if sector == "Unknown":
            continue

        ticker = item["ticker"]

        try:
            prices = yf.download(
                ticker,
                period="3mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )

            if prices is None or prices.empty:
                continue

            if isinstance(prices.columns, pd.MultiIndex):
                prices.columns = prices.columns.get_level_values(0)

            series = prices["Close"].dropna()

            if len(series) < 21:
                continue

            ret = (
                float(series.iloc[-1]) /
                float(series.iloc[-21]) - 1
            ) * 100

            sector_returns.setdefault(sector, []).append(ret)

        except Exception as exc:
            log.warning("Sector data failed for %s: %s", ticker, exc)
            continue


# ==========================================================
# TELEGRAM
# ==========================================================

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.error("Telegram credentials missing: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        # Telegram message limit is 4096 characters; keep a safe margin.
        chunks = []
        while message:
            cut = min(3900, len(message))
            if cut < len(message):
                split_at = message.rfind("\n", 0, cut)
                if split_at > 1000:
                    cut = split_at
            chunks.append(message[:cut])
            message = message[cut:].lstrip("\n")

        for chunk in chunks:
            response = requests.post(
                url,
                json={
                    "chat_id": CHAT_ID,
                    "text": chunk,
                    "disable_web_page_preview": True,
                },
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()
            if not result.get("ok"):
                raise RuntimeError(str(result))
        log.info("Telegram message sent")
        return True
    except Exception as exc:
        log.exception("Telegram send failed: %s", exc)
        return False


# ==========================================================
# INSTRUMENT UNIVERSE
# ==========================================================

def get_all_stocks():
    stocks = []
    errors = []

    try:
        stocks.extend(get_nse_stocks())
    except Exception as exc:
        errors.append(f"NSE list error: {exc}")
        log.exception("NSE stock list failed")

    try:
        stocks.extend(get_bse_stocks())
    except Exception as exc:
        errors.append(f"BSE list error: {exc}")
        log.exception("BSE stock list failed")

    # Remove duplicate exchange/ticker entries without dropping NSE/BSE listings.
    unique = {}
    for item in stocks:
        unique[(item["exchange"], item["ticker"])] = item

    stocks = list(unique.values())
    if not stocks:
        raise RuntimeError("Both NSE and BSE instrument lists are empty. " + " | ".join(errors))

    return stocks, errors


# ==========================================================
# SCAN ENGINE
# ==========================================================

def scan_market():
    scan_date = today_ist().isoformat()
    stocks, list_errors = get_all_stocks()

    counters = {
        "total": len(stocks),
        "technical_matches": 0,
        "market_cap_rejected": 0,
        "market_cap_unavailable": 0,
        "missing_data": 0,
        "stale_data": 0,
        "insufficient_history": 0,
        "batch_errors": 0,
        "other_rejected": 0,
    }

    matches = []
    rejection_reasons = {}

    for offset in range(0, len(stocks), BATCH_SIZE):
        batch = stocks[offset:offset + BATCH_SIZE]
        tickers = [item["ticker"] for item in batch]
        log.info(
            "Downloading batch %d-%d of %d",
            offset + 1, offset + len(batch), len(stocks)
        )

        raw = download_batch(tickers)
        if raw is None or raw.empty:
            counters["batch_errors"] += 1
            counters["missing_data"] += len(batch)
            log.error("Batch download failed: %s", ", ".join(tickers))
            time.sleep(REQUEST_PAUSE_SECONDS)
            continue

        for record in batch:
            ticker = record["ticker"]
            data = get_ticker_data(raw, ticker)

            if data is None or data.empty:
                counters["missing_data"] += 1
                rejection_reasons["Missing price data"] = (
                    rejection_reasons.get("Missing price data", 0) + 1
                )
                continue

            fresh, latest_date, age = check_freshness(data)
            if not fresh:
                counters["stale_data"] += 1
                rejection_reasons["Stale price data"] = (
                    rejection_reasons.get("Stale price data", 0) + 1
                )
                continue

            enough, rows, days = check_history(data)
            if not enough:
                counters["insufficient_history"] += 1
                rejection_reasons["Insufficient 2Y history"] = (
                    rejection_reasons.get("Insufficient 2Y history", 0) + 1
                )
                continue

            result, reason = check_stock(record, data)
            if result is None:
                if reason == "Insufficient 2Y history":
                    counters["insufficient_history"] += 1
                else:
                    counters["other_rejected"] += 1
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                continue

            counters["technical_matches"] += 1

            cap_info = get_stock_info(ticker)
            if not cap_info or not cap_info.get("available"):
                counters["market_cap_unavailable"] += 1
                continue

            if not cap_info.get("eligible"):
                counters["market_cap_rejected"] += 1
                continue

            result["market_cap_cr"] = cap_info["market_cap_cr"]
            result["sector"] = cap_info.get("sector", "Unknown")
            result["industry"] = cap_info.get("industry", "Unknown")
            matches.append(result)

        time.sleep(REQUEST_PAUSE_SECONDS)

    matches.sort(
        key=lambda x: (x["high_distance"], x["volume_dryup"], x["doji_body"])
    )

    return scan_date, matches, counters, rejection_reasons, list_errors


# ==========================================================
# TELEGRAM REPORT
# ==========================================================

def build_report(scan_date, matches, counters, rejection_reasons, list_errors):
    latest_dates = sorted({item["data_date"] for item in matches})
    latest_market_data = latest_dates[-1] if latest_dates else "See scanner log"

    lines = [
        "MY TRADING PRO - NSE + BSE VCP DAILY SCANNER",
        f"Scan date: {scan_date}",
        f"Latest matched data date: {latest_market_data}",
        f"Total instruments: {counters['total']}",
        f"Final matches: {len(matches)}",
        f"Technical matches: {counters['technical_matches']}",
        f"Market-cap rejected: {counters['market_cap_rejected']}",
        f"Market-cap unavailable: {counters['market_cap_unavailable']}",
        f"Missing data: {counters['missing_data']}",
        f"Stale data: {counters['stale_data']}",
        f"Insufficient 2Y history: {counters['insufficient_history']}",
        f"Batch errors: {counters['batch_errors']}",
        "",
    ]

    if list_errors:
        lines.append("INSTRUMENT LIST WARNINGS:")
        lines.extend(f"- {err}" for err in list_errors)
        lines.append("")

    if not matches:
        lines.extend([
            "NO MATCH FOUND",
            "Aaj scanner ki sabhi conditions pass karne wala koi stock nahi mila.",
            "Scanner successfully completed; 0 matches is a valid result.",
        ])
    else:
        lines.append("MATCHED STOCKS:")
        for number, item in enumerate(matches, 1):
            contraction_text = " -> ".join(
                f"{value}%" for value in item["contractions"]
            )
            lines.extend([
                "",
                f"{number}. {item['exchange']}:{item['symbol']}",
                f"Price: {item['price']}",
                f"52W High se neeche: {item['high_distance']}%",
                f"Green Doji: {item['doji_type']} ({item['doji_body']}%)",
                f"Contractions (oldest to newest): {contraction_text}",
                f"Volume dry-up ratio: {item['volume_dryup']}",
                f"20D return: {item['return_20d']}%",
                f"ATR: {item['atr_pct']}%",
                f"Choppiness: {item['choppiness']}",
                f"Market cap: Rs {item['market_cap_cr']} Cr",
                f"Sector: {item['sector']}",
                f"Data date: {item['data_date']}",
            ])

    if rejection_reasons:
        lines.extend(["", "TOP REJECTION REASONS:"])
        for reason, count in sorted(
            rejection_reasons.items(), key=lambda pair: pair[1], reverse=True
        )[:8]:
            lines.append(f"- {reason}: {count}")

    lines.extend([
        "",
        "Note: Scanner output is for research only, not a buy/sell recommendation."
    ])
    return "\n".join(lines)


# ==========================================================
# MAIN
# ==========================================================

def main():
    started = time.time()
    log.info("========== SCANNER STARTED ==========")

    try:
        scan_date, matches, counters, reasons, list_errors = scan_market()
        report = build_report(
            scan_date, matches, counters, reasons, list_errors
        )

        log.info("\n%s", report)
        telegram_ok = send_telegram(report)

        log.info(
            "Completed: matches=%d, telegram_sent=%s, elapsed=%.1f sec",
            len(matches), telegram_ok, time.time() - started
        )
        return 0

    except Exception as exc:
        log.exception("Scanner failed: %s", exc)
        error_message = (
            "MY TRADING PRO SCANNER ERROR\n"
            f"Date: {today_ist()}\n"
            f"Error: {str(exc)[:2500]}"
        )
        send_telegram(error_message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
 
