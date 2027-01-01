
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
# MY TRADING PRO - NSE + BSE DAILY TIGHT-BASE SCANNER
# 25% PRIOR UPTREND + 8-DAY TIGHT BASE + 40% VOLUME DRY-UP + ACCEPTED GREEN SIGNAL
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")

BSE_PASS_FILE = "BSE_PASS_3Y_stocks.csv"

NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]


BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# MARKET CAP
MIN_CAP_CR = 1000
MAX_CAP_CR = 100000

# HISTORY
PRICE_PERIOD = "3y"
MIN_HISTORY_ROWS = 700
MIN_HISTORY_DAYS = 1050
MAX_DATA_AGE_DAYS = 7

# 52 WEEK HIGH
HIGH_DISTANCE_LIMIT = 15.0

# DOJI

# SHORT CONSOLIDATION
SHORT_BASE_DAYS = 8
SHORT_BASE_MAX_RANGE_PCT = 8.0
MIN_UPTREND_PCT = 25.0
VOLUME_LOOKBACK_DAYS = 20
VOLUME_DRYUP_MAX_RATIO = 0.60  # base volume <= 60% of prior 20-day average
WICK_BALANCE_MIN_PCT = 70.0

# DOWNLOAD
BATCH_SIZE = 40
REQUEST_PAUSE_SECONDS = 2
DOWNLOAD_RETRIES = 2
DOWNLOAD_TIMEOUT = 60
RATE_LIMIT_COOLDOWN_SECONDS = 30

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


def get_bse_stocks():
    """Load BSE symbols whose Yahoo Finance .BO mapping passed the 3Y audit."""
    path = BSE_PASS_FILE
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing {path}. Keep BSE_PASS_3Y_stocks.csv in the repository root."
        )

    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"Security Code", "Company", "Security Id", "Working Ticker", "Result"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"BSE validation file missing columns: {sorted(missing)}")

    df["Result"] = df["Result"].astype(str).str.strip().str.upper()
    df = df[df["Result"] == "PASS_3Y_CHECK"].copy()
    df["Working Ticker"] = df["Working Ticker"].astype(str).str.strip().str.upper()
    df = df[df["Working Ticker"].str.endswith(".BO")]
    df = df.drop_duplicates(subset=["Working Ticker"]).reset_index(drop=True)

    stocks = []
    for _, row in df.iterrows():
        ticker = clean_text(row.get("Working Ticker"))
        if not ticker:
            continue
        security_id = clean_text(row.get("Security Id"))
        stocks.append({
            "symbol": security_id or clean_text(row.get("Security Code")),
            "ticker": ticker,
            "exchange": "BSE",
            "isin": "",
            "company": clean_text(row.get("Company")),
        })

    if not stocks:
        raise ValueError("BSE validated ticker list is empty")

    log.info("BSE validated instruments: %d", len(stocks))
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

    required = ["Open", "High", "Low", "Close", "Volume"]

    if isinstance(data.columns, pd.MultiIndex):
        flattened = False
        for level in range(data.columns.nlevels):
            level_names = [str(v).strip().title() for v in data.columns.get_level_values(level)]
            if all(name in level_names for name in required):
                data.columns = level_names
                flattened = True
                break
        if not flattened or data.columns.duplicated().any():
            return None
    else:
        data.columns = [str(c).strip().title() for c in data.columns]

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

def download_one_ticker(ticker, interval="1d", retries=DOWNLOAD_RETRIES, timeout=DOWNLOAD_TIMEOUT):
    for attempt in range(retries + 1):
        try:
            raw = yf.download(
                ticker,
                period=PRICE_PERIOD,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=timeout,
            )

            cleaned = normalize_price_data(raw)

            if cleaned is not None:
                return cleaned

        except Exception as exc:
            log.warning(
                "Download %s attempt %d: %s",
                ticker, attempt + 1, exc
            )

        if attempt < retries:
            time.sleep(2 * (attempt + 1))

    return None


def download_batch(tickers, interval="1d", retries=DOWNLOAD_RETRIES, timeout=DOWNLOAD_TIMEOUT, threads=True):
    for attempt in range(retries + 1):
        try:
            raw = yf.download(
                tickers=tickers,
                period=PRICE_PERIOD,
                interval=interval,
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=threads,
                timeout=timeout,
            )

            if raw is not None and not raw.empty:
                return raw

        except Exception as exc:
            log.warning("Batch attempt %d: %s", attempt + 1, exc)
            if "ratelimit" in type(exc).__name__.lower() or "too many requests" in str(exc).lower():
                if attempt < retries:
                    log.warning("Yahoo rate limit detected; cooling down before retry")
                    time.sleep(RATE_LIMIT_COOLDOWN_SECONDS)
                    continue

        if attempt < retries:
            time.sleep(2 * (attempt + 1))

    return None


# ==========================================================
# DATA QUALITY
# ==========================================================

def check_freshness(data, max_age_days=MAX_DATA_AGE_DAYS):
    if data is None or data.empty:
        return False, None, None

    latest = pd.Timestamp(data.index[-1]).date()
    age = (today_ist() - latest).days

    return 0 <= age <= max_age_days, latest, age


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
# ACCEPTED GREEN SIGNAL CANDLES (10-TYPE CLASSIFICATION)
# ==========================================================

def check_signal_candle(candle):
    """Classify the agreed green candle types. Types 5 and 6 are rejected."""
    op, hi, lo, close = map(float, (
        candle["Open"], candle["High"], candle["Low"], candle["Close"]
    ))
    full_range = hi - lo
    if full_range <= 0 or close <= op:
        return None

    body = close - op
    upper = max(0.0, hi - close)
    lower = max(0.0, op - lo)
    body_pct = body / full_range * 100.0
    upper_pct = upper / full_range * 100.0
    lower_pct = lower / full_range * 100.0
    wick_balance = (min(upper, lower) / max(upper, lower) * 100.0) if max(upper, lower) > 0 else 0.0

    # Dragonfly (#5) and Gravestone (#6): one-sided long wick / missing opposite wick.
    if (upper_pct <= 5.0 and lower_pct >= 35.0) or (lower_pct <= 5.0 and upper_pct >= 35.0):
        return None

    # #10: wide green body candle (explicitly accepted by the user).
    if body_pct >= 50.0:
        candle_type, priority = "10 - WIDE BODY GREEN CANDLE", "ACCEPT"
    # #1: classic tiny-body doji with balanced, non-dominant shadows.
    elif body_pct <= 5.0 and upper_pct >= 5.0 and lower_pct >= 5.0 and wick_balance >= WICK_BALANCE_MIN_PCT and max(upper_pct, lower_pct) <= 45.0:
        candle_type, priority = "1 - CLASSIC DOJI", "BEST"
    # #2: compact short doji; very short and balanced shadows.
    elif body_pct <= 10.0 and upper_pct <= 25.0 and lower_pct <= 25.0 and wick_balance >= WICK_BALANCE_MIN_PCT:
        candle_type, priority = "2 - SHORT / COMPACT DOJI", "BEST"
    # #4, #7, #8: long/balanced two-sided wick variants accepted.
    elif body_pct <= 15.0 and upper_pct >= 30.0 and lower_pct >= 30.0 and wick_balance >= WICK_BALANCE_MIN_PCT:
        candle_type, priority = "4/7/8 - LONG / BALANCED WICK DOJI", "ACCEPT"
    # #3: somewhat larger small-body candle with balanced shadows.
    elif body_pct <= 25.0 and upper_pct > 0 and lower_pct > 0 and wick_balance >= WICK_BALANCE_MIN_PCT:
        candle_type, priority = "3 - SMALL BODY DOJI", "ACCEPT"
    # #9: small spinning-top style green candle.
    elif body_pct <= 35.0 and upper_pct >= 10.0 and lower_pct >= 10.0 and wick_balance >= WICK_BALANCE_MIN_PCT:
        candle_type, priority = "9 - SMALL SPINNING TOP", "ACCEPT"
    else:
        return None

    return {
        "type": candle_type,
        "priority": priority,
        "body_pct": round(body_pct, 2),
        "upper_wick_pct": round(upper_pct, 2),
        "lower_wick_pct": round(lower_pct, 2),
        "wick_balance_pct": round(wick_balance, 1),
    }


def check_52_week_high(data, lookback=252):
    high_52 = float(data["High"].tail(lookback).max())
    close = float(data["Close"].iloc[-1])
    if high_52 <= 0:
        return False, None
    gap = (high_52 - close) / high_52 * 100.0
    return 0.0 <= gap <= HIGH_DISTANCE_LIMIT, round(gap, 2)


# ==========================================================
# PRICE MOMENTUM AND FAST MOVEMENT
# ==========================================================


def check_momentum(data, timeframe="1d"):
    """Require at least 25% rise over the 100 sessions before the 8-day base."""
    close = data["Close"].astype(float)
    # The final 8 sessions are reserved for the base; compare closes before it.
    end_idx = len(close) - SHORT_BASE_DAYS - 1
    start_idx = end_idx - 100
    if start_idx < 0:
        return None
    old_close = float(close.iloc[start_idx])
    recent_close = float(close.iloc[end_idx])
    if old_close <= 0:
        return None
    change = (recent_close / old_close - 1.0) * 100.0
    if change < MIN_UPTREND_PCT:
        return None
    return {"prior_uptrend_pct": round(change, 2)}


def _range_pct(segment):
    high = float(segment["High"].max())
    low = float(segment["Low"].min())
    if low <= 0:
        return None
    return (high - low) / low * 100.0


def check_short_consolidation(data):
    """8-session tight base; return a precise rejection reason for diagnostics."""
    required = SHORT_BASE_DAYS + VOLUME_LOOKBACK_DAYS + 110
    if len(data) < required:
        return None, "insufficient_history"

    base = data.iloc[-SHORT_BASE_DAYS:]
    prior_volume = data["Volume"].iloc[-(SHORT_BASE_DAYS + VOLUME_LOOKBACK_DAYS):-SHORT_BASE_DAYS].astype(float)
    base_volume = base["Volume"].astype(float)
    first_half, second_half = base.iloc[:4], base.iloc[4:]
    total_range = _range_pct(base)
    first_range = _range_pct(first_half)
    second_range = _range_pct(second_half)
    if total_range is None or first_range is None or second_range is None:
        return None, "base_range_invalid"
    if total_range > SHORT_BASE_MAX_RANGE_PCT:
        return None, "base_range_rejected"
    if second_range >= first_range:
        return None, "contraction_rejected"

    red_candles = (base["Close"].astype(float) < base["Open"].astype(float)).sum()
    if red_candles > 4:
        return None, "red_candles_rejected"

    prior_avg_volume = float(prior_volume.mean())
    base_avg_volume = float(base_volume.mean())
    if prior_avg_volume <= 0:
        return None, "volume_data_invalid"
    volume_ratio = base_avg_volume / prior_avg_volume
    if volume_ratio > VOLUME_DRYUP_MAX_RATIO:
        return None, "volume_dryup_rejected"

    signal = check_signal_candle(base.iloc[-1])
    if signal is None:
        return None, "signal_candle_rejected"

    return {
        "pattern": "TIGHT CONSOLIDATION (8 DAILY CANDLES)",
        "contractions": [round(first_range, 2), round(second_range, 2)],
        "signal": signal,
        "red_candles": int(red_candles),
        "signal_date": str(pd.Timestamp(base.index[-1]).date()),
        "base_range_pct": round(total_range, 2),
        "base_avg_volume": round(base_avg_volume, 0),
        "prior_avg_volume": round(prior_avg_volume, 0),
        "volume_dryup_pct": round((1.0 - volume_ratio) * 100.0, 1),
    }, "matched"


def check_pattern(data):
    """Only the agreed short tight-consolidation setup is accepted."""
    return check_short_consolidation(data)



def check_stock(data, timeframe="1d"):
    """Apply conditions only to a completed daily candle (after NSE close)."""
    if timeframe != "1d":
        return None, "unsupported_timeframe"
    if data is None or data.empty:
        return None, "insufficient_history"

    # Yahoo may expose today's still-forming daily bar before the NSE close.
    # Keep today's bar only after 15:45 IST, allowing a short data-finalization buffer.
    now_ist = datetime.now(IST)
    today = now_ist.date()
    if data.index[-1].date() == today and now_ist.hour * 60 + now_ist.minute < 15 * 60 + 45:
        data = data.iloc[:-1]

    if data is None or len(data) < MIN_HISTORY_ROWS:
        return None, "insufficient_history"
    fresh, latest_date, age = check_freshness(data)
    if not fresh or age is None:
        return None, "stale_data"
    history_ok, rows, days = check_history(data)
    if not history_ok:
        return None, "insufficient_history"
    high_ok, high_gap = check_52_week_high(data, 252)
    if not high_ok:
        return None, "52w_high_rejected"
    momentum = check_momentum(data, timeframe="1d")
    if not momentum:
        return None, "momentum_rejected"
    pattern, pattern_reason = check_pattern(data)
    if not pattern:
        return None, pattern_reason
    # ATR(14) is reported for context only; it is not a pass/fail filter.
    prev_close = data["Close"].shift(1)
    true_range = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - prev_close).abs(),
        (data["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = float(true_range.rolling(14).mean().iloc[-1])

    return {
        "latest_date": str(latest_date),
        "close": round(float(data["Close"].iloc[-1]), 2),
        "atr14": round(atr14, 2),
        "signal_type": pattern["signal"]["type"],
        "signal_priority": pattern["signal"]["priority"],
        "body_pct": pattern["signal"]["body_pct"],
        "upper_wick_pct": pattern["signal"]["upper_wick_pct"],
        "lower_wick_pct": pattern["signal"]["lower_wick_pct"],
        "wick_balance_pct": pattern["signal"]["wick_balance_pct"],
        "signal_date": pattern["signal_date"],
        "base_range_pct": pattern["base_range_pct"],
        "volume_dryup_pct": pattern["volume_dryup_pct"],
        "base_avg_volume": pattern["base_avg_volume"],
        "prior_avg_volume": pattern["prior_avg_volume"],
        "high_gap_pct": high_gap,
        "prior_uptrend_pct": momentum["prior_uptrend_pct"],
        "timeframe": "1d",
        "pattern": pattern["pattern"],
        "contractions": pattern["contractions"],
        "red_candles": pattern["red_candles"],
        "history_rows": rows,
        "history_days": days,
    }, "matched"


def get_market_cap_crore(ticker):
    """Return market cap in INR crore; None when Yahoo does not supply INR cap."""
    try:
        info = yf.Ticker(ticker).get_info()
        cap = info.get("marketCap")
        currency = str(info.get("currency", "")).upper()
        if cap is None or currency != "INR":
            return None
        return float(cap) / 10_000_000
    except Exception as exc:
        log.warning("Market cap unavailable for %s: %s", ticker, exc)
        return None


def apply_market_cap(stock, result, stats):
    cap = get_market_cap_crore(stock["ticker"])
    if cap is None:
        stats["market_cap_unavailable"] += 1
        # The configured market-cap band is a required filter. If cap data is
        # unavailable, do not label the stock as a final match.
        result["market_cap_cr"] = None
        return False
    result["market_cap_cr"] = round(cap, 2)
    if not (MIN_CAP_CR <= cap <= MAX_CAP_CR):
        stats["market_cap_rejected"] += 1
        return False
    return True


# ==========================================================
# TELEGRAM
# ==========================================================

def send_telegram_message(message):
    if not BOT_TOKEN or not CHAT_ID:
        log.error("Telegram credentials missing: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        response = requests.post(
            url,
            json={"chat_id": CHAT_ID, "text": message, "disable_web_page_preview": True},
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(str(payload))
        return True
    except Exception as exc:
        log.exception("Telegram send failed: %s", exc)
        return False


def split_telegram_text(message, limit=3900):
    """Split Telegram text safely, including a single unusually long line."""
    chunks = []
    current = ""

    for original_line in message.splitlines() or [""]:
        line = original_line

        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]

        candidate = line if not current else current + "\n" + line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


# ==========================================================
# SCANNER ENGINE - NSE + BSE DAILY
# ==========================================================

def new_stats():
    return {
        "total_instruments": 0,
        "nse_instruments": 0,
        "bse_instruments": 0,
        "technical_matches": 0,
        "market_cap_rejected": 0,
        "market_cap_unavailable": 0,
        "missing_data": 0,
        "stale_data": 0,
        "insufficient_history": 0,
        "batch_errors": 0,
        "52w_high_rejected": 0,
        "momentum_rejected": 0,
        "consolidation_rejected": 0,
        "base_range_rejected": 0,
        "contraction_rejected": 0,
        "red_candles_rejected": 0,
        "volume_dryup_rejected": 0,
        "signal_candle_rejected": 0,
        "base_range_invalid": 0,
        "volume_data_invalid": 0,
        "exchange_failures": [],
    }


def increment_rejection(stats, reason):
    if reason in stats:
        stats[reason] += 1


def process_stock(stock, data, stats, matches):
    if data is None:
        stats["missing_data"] += 1
        return
    result, reason = check_stock(data, timeframe="1d")
    if result is None:
        increment_rejection(stats, reason)
        return
    stats["technical_matches"] += 1
    if not apply_market_cap(stock, result, stats):
        return
    result.update({
        "symbol": stock["symbol"],
        "ticker": stock["ticker"],
        "exchange": stock.get("exchange", "UNKNOWN"),
    })
    matches.append(result)


def scan_exchange(stocks, stats, exchange):
    """Scan one exchange in daily batches; an exchange failure won't stop the other."""
    matches = []
    stats["total_instruments"] += len(stocks)
    stats[f"{exchange.lower()}_instruments"] = len(stocks)
    tickers = [stock["ticker"] for stock in stocks]

    for offset in range(0, len(tickers), BATCH_SIZE):
        batch_stocks = stocks[offset:offset + BATCH_SIZE]
        batch_tickers = [stock["ticker"] for stock in batch_stocks]
        log.info(
            "Downloading %s batch %d-%d of %d",
            exchange, offset + 1, min(offset + len(batch_tickers), len(tickers)), len(tickers)
        )
        try:
            raw = download_batch(batch_tickers, interval="1d")
        except Exception as exc:
            raw = None
            log.exception("%s batch download failed: %s", exchange, exc)

        if raw is None or raw.empty:
            stats["batch_errors"] += 1
            log.warning("%s batch unavailable; trying symbols individually", exchange)
            for stock in batch_stocks:
                try:
                    data = download_one_ticker(stock["ticker"], interval="1d")
                    process_stock(stock, data, stats, matches)
                except Exception as exc:
                    stats["batch_errors"] += 1
                    log.warning("Skipping %s after download error: %s", stock["ticker"], exc)
            continue

        for stock in batch_stocks:
            try:
                data = get_ticker_data(raw, stock["ticker"])
                if data is None:
                    data = download_one_ticker(stock["ticker"], interval="1d")
                process_stock(stock, data, stats, matches)
            except Exception as exc:
                stats["batch_errors"] += 1
                log.exception("%s symbol processing failed for %s: %s", exchange, stock["ticker"], exc)

        if offset + BATCH_SIZE < len(tickers):
            time.sleep(REQUEST_PAUSE_SECONDS)
    return matches



def format_report(matches, stats, scan_date):
    lines = [
        "MY TRADING PRO - NSE + BSE DAILY TIGHT-BASE SCANNER",
        f"Scan date: {scan_date}",
        f"NSE instruments: {stats['nse_instruments']}",
        f"BSE instruments: {stats['bse_instruments']}",
        f"Total instruments: {stats['total_instruments']}",
        f"Final matches: {len(matches)}",
        f"Technical matches: {stats['technical_matches']}",
        "REJECTION BREAKDOWN:",
        f"52-week high rejected: {stats['52w_high_rejected']}",
        f"Prior uptrend rejected: {stats['momentum_rejected']}",
        f"Base range too wide: {stats['base_range_rejected']}",
        f"Contraction not tight enough: {stats['contraction_rejected']}",
        f"Too many red candles: {stats['red_candles_rejected']}",
        f"Volume dry-up failed: {stats['volume_dryup_rejected']}",
        f"Signal candle rejected: {stats['signal_candle_rejected']}",
        f"Market-cap rejected: {stats['market_cap_rejected']}",
        f"Market-cap unavailable: {stats['market_cap_unavailable']}",
        f"Missing data: {stats['missing_data']}",
        f"Stale data: {stats['stale_data']}",
        f"Insufficient 3Y history: {stats['insufficient_history']}",
        f"Batch errors: {stats['batch_errors']}",
        "",
    ]
    if stats["exchange_failures"]:
        lines.append("EXCHANGE SCAN WARNING:")
        lines.extend(f"Error: {failure}" for failure in stats["exchange_failures"])
        lines.append("")

    if not matches:
        if stats["exchange_failures"] or stats["total_instruments"] == 0:
            lines.append("SCAN INCOMPLETE - NSE list/data retrieval failed; zero-stock result is not confirmed.")
        else:
            lines.append("ZERO STOCK - Aaj koi bhi stock saari scanner conditions pass nahi kar saka.")
        return "\n".join(lines)

    lines.append("MATCHED STOCKS:")
    for index, item in enumerate(matches, 1):
        cap_text = f"₹{item['market_cap_cr']:,.0f} Cr"
        contractions = " > ".join(f"{value:.2f}%" for value in item["contractions"])
        lines.extend([
            f"{index}. {item['exchange']} {item['symbol']} ({item['ticker']})",
            f"Close: {item['close']} | Market cap: {cap_text}",
            f"52W high gap: {item['high_gap_pct']}% | ATR(14): {item['atr14']}",
            f"Signal candle: {item['signal_type']} ({item['signal_priority']})",
            f"Body: {item['body_pct']}% | Upper wick: {item['upper_wick_pct']}% | Lower wick: {item['lower_wick_pct']}%",
            f"Wick balance: {item['wick_balance_pct']}% | Prior uptrend: {item['prior_uptrend_pct']}%",
            f"Pattern: {item['pattern']} | Signal date: {item['signal_date']}",
            f"Base range: {item['base_range_pct']}% | Contraction ranges: {contractions} | Red candles: {item['red_candles']}/8",
            f"Volume dry-up: {item['volume_dryup_pct']}% | Base avg: {item['base_avg_volume']} | Prior avg: {item['prior_avg_volume']}",
            f"Completed market data date: {item['latest_date']}",
            "",
        ])
    return "\n".join(lines)


def main():
    started = time.time()
    scan_date = today_ist().isoformat()
    stats = new_stats()
    matches = []

    log.info("Starting NSE + BSE DAILY scanner.")

    # Exchanges are isolated: a BSE list/data error must not cancel the NSE scan.
    try:
        nse_stocks = get_nse_stocks()
        matches.extend(scan_exchange(nse_stocks, stats, "NSE"))
    except Exception as exc:
        log.exception("NSE daily scan failed: %s", exc)
        stats["batch_errors"] += 1
        stats["exchange_failures"].append(f"NSE: {exc}")

    try:
        bse_stocks = get_bse_stocks()
        matches.extend(scan_exchange(bse_stocks, stats, "BSE"))
    except Exception as exc:
        log.exception("BSE daily scan failed: %s", exc)
        stats["batch_errors"] += 1
        stats["exchange_failures"].append(f"BSE: {exc}")

    unique = {item["ticker"]: item for item in matches}
    matches = list(unique.values())
    report = format_report(matches, stats, scan_date)
    log.info("\n%s", report)

    telegram_ok = True
    for part in split_telegram_text(report):
        if not send_telegram_message(part):
            telegram_ok = False
            break
    log.info("Daily Telegram sent: %s", telegram_ok)

    elapsed = round(time.time() - started, 1)
    log.info("NSE + BSE daily scan finished in %s seconds", elapsed)


if __name__ == "__main__":
    main()
