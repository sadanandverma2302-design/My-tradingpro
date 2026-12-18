
import io
import os
import time
import json
import logging
import re
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ==========================================================
# MY TRADING PRO - NSE + BSE ADVANCED DAILY SCANNER
# VCP + 7-8 DAY BASE + VOLUME DRY-UP + GREEN DOJI
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")

NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]

# BSE publishes the equity Scrip Master as SCRIP.ZIP.
# The old /downloads1/Equity.csv endpoint returned HTTP 404.
BSE_URLS = [
    "https://www.bseindia.com/downloads/Help/file/scrip.zip",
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

# VCP + SHORT CONSOLIDATION
VCP_LOOKBACK = 60
VCP_WINDOW = 10
VCP_MIN_CONTRACTIONS = 3
SHORT_BASE_DAYS = 8                 # 7-8 daily candles; use 8 for stable comparison
SHORT_BASE_MAX_RANGE_PCT = 10.0
VOLUME_DRYUP_RATIO = 0.80

# MOMENTUM / VOLATILITY
MIN_ATR_PERCENT = 2.0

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

def _normalise_bse_columns(df):
    """Normalize a BSE master table whether it has headers or positional fields."""
    df = df.copy()
    df.columns = [
        re.sub(r"[^A-Z0-9]", "", str(c).strip().upper())
        for c in df.columns
    ]
    return df


def _read_bse_master_member(content, member_name):
    """
    Read one CSV/TXT member from BSE SCRIP.ZIP.

    BSE's documented standard master starts with:
    1 Scrip Code, 2 Instrument Code, 3 Group, 4 Scrip Name,
    5 ISIN, 8 Security Type Flag, 60 Instrument Status,
    64 Instrument Type.
    """
    last_error = None

    for delimiter in ("|", ",", "\t"):
        try:
            table = pd.read_csv(
                io.BytesIO(content),
                sep=delimiter,
                dtype=str,
                header=None,
                engine="python",
                on_bad_lines="skip",
                encoding_errors="replace",
            )
            if table.shape[1] >= 5 and not table.empty:
                first_row = [
                    re.sub(r"[^A-Z0-9]", "", str(v).strip().upper())
                    for v in table.iloc[0, :min(8, table.shape[1])].tolist()
                ]
                header_tokens = {
                    "SCRIPCODE", "SECURITYCODE", "INSTRUMENTCODE",
                    "SECURITYID", "ISINCODE", "ISIN"
                }

                if any(token in header_tokens for token in first_row):
                    table.columns = table.iloc[0].astype(str).tolist()
                    table = table.iloc[1:].reset_index(drop=True)
                    table = _normalise_bse_columns(table)
                else:
                    table = table.reset_index(drop=True)

                return table
        except Exception as exc:
            last_error = exc

    raise ValueError(
        f"Cannot parse BSE master member {member_name}: {last_error}"
    )


def _column_by_names(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def get_bse_stocks():
    session = make_session()
    session.headers.update({
        "Referer": "https://www.bseindia.com/",
        "Accept": "application/zip,application/octet-stream,text/csv,*/*",
    })

    last_error = None
    for url in BSE_URLS:
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()

            if not zipfile.is_zipfile(io.BytesIO(response.content)):
                raise ValueError(
                    "BSE Scrip Master response is not a ZIP archive"
                )

            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                members = [
                    name for name in archive.namelist()
                    if not name.endswith("/")
                    and name.lower().endswith((".csv", ".txt"))
                ]
                members.sort(
                    key=lambda name: (
                        0 if "scrip" in name.lower() else 1,
                        name.lower()
                    )
                )

                parsed = None
                parse_errors = []

                for member in members:
                    try:
                        content = archive.read(member)
                        candidate = _read_bse_master_member(content, member)
                        if candidate.shape[1] >= 5:
                            parsed = candidate
                            break
                    except Exception as exc:
                        parse_errors.append(f"{member}: {exc}")

                if parsed is None:
                    raise ValueError(
                        "No readable equity master found in SCRIP.ZIP. "
                        + "; ".join(parse_errors[:3])
                    )

            df = parsed

            code_col = _column_by_names(
                df, ["SCRIPCODE", "SECURITYCODE", "SCCODE"]
            )
            symbol_col = _column_by_names(
                df, ["INSTRUMENTCODE", "SECURITYID", "SCRIPID", "SCNAME"]
            )
            isin_col = _column_by_names(df, ["ISINCODE", "ISIN"])
            type_col = _column_by_names(
                df, ["SECURITYTYPEFLAG", "SECURITYTYPE", "INSTRUMENTTYPEFLAG"]
            )
            status_col = _column_by_names(
                df, ["INSTRUMENTSTATUSFLAG", "INSTRUMENTSTATUS", "STATUS"]
            )
            instrument_col = _column_by_names(df, ["INSTRUMENTTYPE"])

            # Positional fields from BSE's standardised master format.
            if code_col is None and df.shape[1] >= 1:
                code_col = df.columns[0]
            if symbol_col is None and df.shape[1] >= 2:
                symbol_col = df.columns[1]
            if isin_col is None and df.shape[1] >= 5:
                isin_col = df.columns[4]
            if type_col is None and df.shape[1] >= 8:
                type_col = df.columns[7]
            if status_col is None and df.shape[1] >= 60:
                status_col = df.columns[59]
            if instrument_col is None and df.shape[1] >= 64:
                instrument_col = df.columns[63]

            if not code_col or not symbol_col:
                raise ValueError(
                    "BSE master format changed; Scrip Code/Instrument Code "
                    "columns could not be identified"
                )

            if type_col:
                df = df[
                    df[type_col].astype(str).str.strip().str.upper().isin(
                        ["EQ", "E", "EQUITY"]
                    )
                ]
            if status_col:
                df = df[
                    df[status_col].astype(str).str.strip().str.upper() == "A"
                ]
            if instrument_col:
                df = df[
                    df[instrument_col].astype(str).str.strip().str.upper()
                    .isin(["E", "EQ", "EQUITY"])
                ]

            stocks = []
            for _, row in df.iterrows():
                code = clean_text(row.get(code_col))
                symbol = clean_text(row.get(symbol_col))
                isin = clean_text(row.get(isin_col)) if isin_col else ""

                if code.endswith(".0") and code[:-2].isdigit():
                    code = code[:-2]

                if not code.isdigit() or not symbol:
                    continue
                if isin and not isin.upper().startswith("IN"):
                    continue

                stocks.append({
                    "symbol": symbol,
                    "ticker": code + ".BO",
                    "exchange": "BSE",
                    "isin": isin,
                })

            if len(stocks) < 100:
                raise ValueError(
                    f"BSE master parsed but only {len(stocks)} valid "
                    "equity records were found; refusing an incomplete list"
                )

            unique = {item["ticker"]: item for item in stocks}
            stocks = list(unique.values())

            log.info("BSE instruments: %d (source: %s)", len(stocks), url)
            return stocks

        except Exception as exc:
            last_error = exc
            log.warning("BSE master download failed %s: %s", url, exc)

    raise RuntimeError(str(last_error))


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

def download_one_ticker(ticker, interval="1d"):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                ticker,
                period=PRICE_PERIOD,
                interval=interval,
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


def download_batch(tickers, interval="1d"):
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            raw = yf.download(
                tickers=tickers,
                period=PRICE_PERIOD,
                interval=interval,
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
# GREEN DOJI - THREE BODY SIZES
# ==========================================================

def check_green_doji(candle):
    """Green small-body candle with approximately equal upper/lower wicks."""
    op = float(candle["Open"])
    hi = float(candle["High"])
    lo = float(candle["Low"])
    close = float(candle["Close"])

    if close <= op or hi <= lo:
        return None

    body = close - op
    upper_wick = hi - close
    lower_wick = op - lo

    # A small body must be no larger than either wick. Wicks are considered
    # approximately equal when the smaller is at least 70% of the larger.
    if min(upper_wick, lower_wick) <= 0:
        return None
    if body > min(upper_wick, lower_wick):
        return None
    wick_ratio = min(upper_wick, lower_wick) / max(upper_wick, lower_wick)
    if wick_ratio < 0.70:
        return None

    candle_range = hi - lo
    body_pct = body / candle_range * 100.0
    return {
        "type": "GREEN SMALL-BODY EQUAL-WICK CANDLE",
        "body_pct": round(body_pct, 2),
        "wick_balance_pct": round(wick_ratio * 100.0, 1),
    }


# ==========================================================
# 52 WEEK HIGH
# ==========================================================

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
    """Require a prior uptrend and minimum ATR; no 20-day return filter."""
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    if timeframe == "1d":
        if len(data) < 151 or float(close.iloc[-51]) <= float(close.iloc[-151]):
            return None
    else:
        if len(data) < 41 or float(close.iloc[-21]) <= float(close.iloc[-41]):
            return None
    previous_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    close_now = float(close.iloc[-1])
    if close_now <= 0:
        return None
    atr_pct = atr / close_now * 100.0
    if atr_pct < MIN_ATR_PERCENT:
        return None
    return {"atr_pct": round(atr_pct, 2)}


# ==========================================================
# VCP + 7-8 DAY SHORT CONSOLIDATION
# ==========================================================

def _range_pct(segment):
    high = float(segment["High"].max())
    low = float(segment["Low"].min())
    if low <= 0:
        return None
    return (high - low) / low * 100.0


def _volume_dryup(segment, baseline):
    base_volume = float(baseline["Volume"].mean())
    recent_volume = float(segment["Volume"].mean())
    if base_volume <= 0:
        return None
    ratio = recent_volume / base_volume
    return ratio if ratio <= VOLUME_DRYUP_RATIO else None


def check_vcp(data):
    """Find three sequentially smaller 10-session ranges and a dry-up."""
    if len(data) < 30:
        return None

    # Exclude the most recent 8 candles from the three completed swings;
    # the doji may appear in any contraction zone, including the latest one.
    sample = data.iloc[-30:]
    segments = [sample.iloc[0:10], sample.iloc[10:20], sample.iloc[20:30]]
    ranges = [_range_pct(part) for part in segments]
    if any(value is None for value in ranges):
        return None
    if not (ranges[0] > ranges[1] > ranges[2]):
        return None

    volume_ratio = _volume_dryup(segments[-1], data.iloc[-60:-30] if len(data) >= 60 else data.iloc[:-30])
    if volume_ratio is None:
        return None

    doji = None
    doji_index = None
    for segment in reversed(segments):
        for idx, candle in segment.iloc[::-1].iterrows():
            found = check_green_doji(candle)
            if found:
                doji, doji_index = found, idx
                break
        if doji:
            break
    if not doji:
        return None

    return {
        "pattern": "VCP",
        "contractions": [round(x, 2) for x in ranges],
        "volume_dryup": round(volume_ratio, 2),
        "doji": doji,
        "doji_date": str(pd.Timestamp(doji_index).date()),
    }


def check_short_consolidation(data):
    """Detect a tight 7-8 candle base with narrowing range and volume dry-up."""
    if len(data) < SHORT_BASE_DAYS + 20:
        return None

    base = data.iloc[-SHORT_BASE_DAYS:]
    first_half = base.iloc[:4]
    second_half = base.iloc[4:]
    total_range = _range_pct(base)
    first_range = _range_pct(first_half)
    second_range = _range_pct(second_half)

    if total_range is None or first_range is None or second_range is None:
        return None
    if total_range > SHORT_BASE_MAX_RANGE_PCT or second_range >= first_range:
        return None

    volume_ratio = _volume_dryup(base, data.iloc[-28:-8])
    if volume_ratio is None:
        return None

    doji = None
    doji_index = None
    for idx, candle in base.iloc[::-1].iterrows():
        found = check_green_doji(candle)
        if found:
            doji, doji_index = found, idx
            break
    if not doji:
        return None

    return {
        "pattern": "SHORT CONSOLIDATION (7-8 DAYS)",
        "contractions": [round(first_range, 2), round(second_range, 2)],
        "volume_dryup": round(volume_ratio, 2),
        "doji": doji,
        "doji_date": str(pd.Timestamp(doji_index).date()),
    }


def check_pattern(data):
    """Accept either the longer 3-contraction VCP or the 7-8 day tight base."""
    return check_vcp(data) or check_short_consolidation(data)


# ==========================================================
# TECHNICAL STOCK CHECK
# ==========================================================

def check_stock(data, timeframe="1d"):
    """Apply the agreed filters to a completed daily or weekly candle series."""
    minimum_rows = MIN_HISTORY_ROWS if timeframe == "1d" else 80
    if data is None or len(data) < minimum_rows:
        return None, "insufficient_history"

    max_age = MAX_DATA_AGE_DAYS if timeframe == "1d" else 14
    fresh, latest_date, age = check_freshness(data, max_age_days=max_age)
    if not fresh or age is None:
        return None, "stale_data"

    history_ok, rows, days = check_history(data) if timeframe == "1d" else (len(data) >= 80 and (pd.Timestamp(data.index[-1]).date() - pd.Timestamp(data.index[0]).date()).days >= 500, len(data), (pd.Timestamp(data.index[-1]).date() - pd.Timestamp(data.index[0]).date()).days)
    if not history_ok:
        return None, "insufficient_history"

    high_ok, high_gap = check_52_week_high(data, 252 if timeframe == "1d" else 52)
    if not high_ok:
        return None, "52w_high_rejected"

    momentum = check_momentum(data, timeframe=timeframe)
    if not momentum:
        return None, "momentum_rejected"

    pattern = check_pattern(data)
    if not pattern:
        return None, "vcp_rejected"

    result = {
        "latest_date": str(latest_date),
        "close": round(float(data["Close"].iloc[-1]), 2),
        "doji_type": pattern["doji"]["type"],
        "doji_body_pct": pattern["doji"]["body_pct"],
        "doji_date": pattern["doji_date"],
        "high_gap_pct": high_gap,
        "atr_pct": momentum["atr_pct"],
        "timeframe": timeframe,
        "pattern": pattern["pattern"],
        "contractions": pattern["contractions"],
        "volume_dryup_ratio": pattern["volume_dryup"],
        "history_rows": rows,
        "history_days": days,
    }
    return result, "matched"


# ==========================================================
# MARKET CAP
# ==========================================================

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
# SCANNER ENGINE
# ==========================================================

def new_stats():
    return {
        "total_instruments": 0,
        "technical_matches": 0,
        "final_matches": 0,
        "market_cap_rejected": 0,
        "market_cap_unavailable": 0,
        "missing_data": 0,
        "stale_data": 0,
        "insufficient_history": 0,
        "batch_errors": 0,
        "doji_rejected": 0,
        "52w_high_rejected": 0,
        "momentum_rejected": 0,
        "vcp_rejected": 0,
        "exchange_failures": [],
    }


def increment_rejection(stats, reason):
    if reason in stats:
        stats[reason] += 1
    elif reason == "stale_data":
        stats["stale_data"] += 1
    elif reason == "insufficient_history":
        stats["insufficient_history"] += 1


def scan_exchange(stocks, stats, timeframe="1d"):
    matches = []
    stats["total_instruments"] += len(stocks)
    tickers = [s["ticker"] for s in stocks]

    for offset in range(0, len(tickers), BATCH_SIZE):
        batch_stocks = stocks[offset:offset + BATCH_SIZE]
        batch_tickers = [s["ticker"] for s in batch_stocks]
        log.info("Downloading batch %d-%d of %d", offset + 1,
                 min(offset + len(batch_tickers), len(tickers)), len(tickers))
        raw = download_batch(batch_tickers, interval=timeframe)

        if raw is None or raw.empty:
            stats["batch_errors"] += 1
            log.warning("Batch returned no data; retrying tickers individually")
            for stock in batch_stocks:
                data = download_one_ticker(stock["ticker"], interval=timeframe)
                if data is None:
                    stats["missing_data"] += 1
                    continue
                result, reason = check_stock(data, timeframe=timeframe)
                if result:
                    stats["technical_matches"] += 1
                    if apply_market_cap(stock, result, stats):
                        result.update({"symbol": stock["symbol"], "ticker": stock["ticker"], "exchange": stock["exchange"]})
                        matches.append(result)
                else:
                    increment_rejection(stats, reason)
            time.sleep(REQUEST_PAUSE_SECONDS)
            continue

        for stock in batch_stocks:
            data = get_ticker_data(raw, stock["ticker"])
            if data is None:
                stats["missing_data"] += 1
                continue

            result, reason = check_stock(data, timeframe=timeframe)
            if result is None:
                increment_rejection(stats, reason)
                continue

            stats["technical_matches"] += 1
            if not apply_market_cap(stock, result, stats):
                continue
            result.update({
                "symbol": stock["symbol"],
                "ticker": stock["ticker"],
                "exchange": stock["exchange"],
            })
            matches.append(result)

        time.sleep(REQUEST_PAUSE_SECONDS)

    return matches


def format_report(matches, stats, scan_date):
    lines = [
        "MY TRADING PRO - NSE + BSE VCP DAILY SCANNER",
        f"Scan date: {scan_date}",
        f"Latest market data: {max((m['latest_date'] for m in matches), default='See data-quality counters')}",
        f"Total instruments: {stats['total_instruments']}",
        f"Final matches: {len(matches)}",
        f"Technical matches: {stats['technical_matches']}",
        f"Market-cap rejected: {stats['market_cap_rejected']}",
        f"Market-cap unavailable: {stats['market_cap_unavailable']}",
        f"Missing data: {stats['missing_data']}",
        f"Stale data: {stats['stale_data']}",
        f"Insufficient 2Y history: {stats['insufficient_history']}",
        f"Batch errors: {stats['batch_errors']}",
        "",
    ]

    if not matches:
        if stats.get("exchange_failures") or stats["total_instruments"] == 0:
            lines.append("SCAN INCOMPLETE - exchange data/list retrieval failed; this is not a confirmed zero-match result.")
            for failure in stats.get("exchange_failures", []):
                lines.append(f"Exchange error: {failure}")
        else:
            lines.append("NO MATCH FOUND TODAY - 0 stocks passed all scanner conditions.")
        return "\n".join(lines)

    for index, item in enumerate(matches, 1):
        cap_text = "Unavailable" if item["market_cap_cr"] is None else f"₹{item['market_cap_cr']:,.0f} Cr"
        contractions = " > ".join(f"{x:.2f}%" for x in item["contractions"])
        lines.extend([
            f"{index}. {item['exchange']} {item['symbol']} ({item['ticker']})",
            f"Close: {item['close']} | Market cap: {cap_text}",
            f"52W high gap: {item['high_gap_pct']}% | Doji: {item['doji_type']} ({item['doji_body_pct']}%)",
            f"ATR: {item['atr_pct']}% | Timeframe: {item['timeframe']}",
            f"Pattern: {item['pattern']} | Doji date: {item['doji_date']}",
            f"Contraction ranges: {contractions}",
            f"Volume dry-up ratio: {item['volume_dryup_ratio']}",
            f"Data date: {item['latest_date']}",
            "",
        ])
    return "\n".join(lines)



def format_weekly_report(matches, stats, scan_date):
    lines = [
        "MY TRADING PRO - NSE + BSE WEEKLY SCANNER",
        f"Scan date: {scan_date}",
        f"Total instruments: {stats['total_instruments']}",
        f"Final matches: {len(matches)}",
        f"Technical matches: {stats['technical_matches']}",
        f"Market-cap rejected: {stats['market_cap_rejected']}",
        f"Market-cap unavailable: {stats['market_cap_unavailable']}",
        f"Missing data: {stats['missing_data']}",
        f"Stale data: {stats['stale_data']}",
        f"Batch errors: {stats['batch_errors']}",
        "",
    ]
    if not matches:
        if stats.get("exchange_failures") or stats["total_instruments"] == 0:
            lines.append("WEEKLY SCAN INCOMPLETE - exchange data/list retrieval failed.")
            lines.extend(f"Exchange error: {x}" for x in stats.get("exchange_failures", []))
        else:
            lines.append("NO MATCH FOUND - 0 weekly stocks passed all conditions.")
        return "\n".join(lines)
    for index, item in enumerate(matches, 1):
        cap_text = f"₹{item['market_cap_cr']:,.0f} Cr"
        lines.extend([
            f"{index}. {item['exchange']} {item['symbol']} ({item['ticker']})",
            f"Weekly close: {item['close']} | Market cap: {cap_text}",
            f"52W high gap: {item['high_gap_pct']}% | {item['doji_type']} ({item['doji_body_pct']}%)",
            f"Pattern: {item['pattern']} | Doji week: {item['doji_date']}",
            f"Contraction ranges: {' > '.join(f'{x:.2f}%' for x in item['contractions'])}",
            f"Volume dry-up ratio: {item['volume_dryup_ratio']} | ATR: {item['atr_pct']}%",
            f"Weekly data date: {item['latest_date']}",
            "",
        ])
    return "\n".join(lines)


def run_weekly_scanner(nse_stocks, bse_stocks, scan_date):
    """Run the independent weekly timeframe scan on Friday only."""
    if today_ist().weekday() != 4:
        log.info("Weekly scanner skipped: today is not Friday")
        return
    stats = new_stats()
    matches = []
    log.info("Starting Friday NSE + BSE weekly scanner")
    if nse_stocks is None:
        stats["exchange_failures"].append("NSE: stock list unavailable")
    if bse_stocks is None:
        stats["exchange_failures"].append("BSE: stock list unavailable")
    for exchange_name, stocks in (("NSE", nse_stocks), ("BSE", bse_stocks)):
        if stocks is None:
            continue
        try:
            matches.extend(scan_exchange(stocks, stats, timeframe="1wk"))
        except Exception as exc:
            log.exception("Weekly %s scan failed: %s", exchange_name, exc)
            stats["batch_errors"] += 1
            stats["exchange_failures"].append(f"{exchange_name}: {exc}")
    unique = {(x["exchange"], x["ticker"]): x for x in matches}
    matches = list(unique.values())
    report = format_weekly_report(matches, stats, scan_date)
    log.info("\n%s", report)
    telegram_ok = True
    for part in split_telegram_text(report):
        if not send_telegram_message(part):
            telegram_ok = False
            break
    log.info("Weekly scanner finished | Telegram sent: %s", telegram_ok)


def main():
    started = time.time()
    scan_date = today_ist().isoformat()
    stats = new_stats()
    all_matches = []
    nse_stocks = None
    bse_stocks = None

    log.info("Starting NSE + BSE daily VCP scanner")
    try:
        nse_stocks = get_nse_stocks()
        all_matches.extend(scan_exchange(nse_stocks, stats, timeframe="1d"))
    except Exception as exc:
        log.exception("NSE daily scan failed: %s", exc)
        stats["batch_errors"] += 1
        stats["exchange_failures"].append(f"NSE: {exc}")

    try:
        bse_stocks = get_bse_stocks()
        all_matches.extend(scan_exchange(bse_stocks, stats, timeframe="1d"))
    except Exception as exc:
        log.exception("BSE daily scan failed: %s", exc)
        stats["batch_errors"] += 1
        stats["exchange_failures"].append(f"BSE: {exc}")

    unique = {(item["exchange"], item["ticker"]): item for item in all_matches}
    all_matches = list(unique.values())
    stats["final_matches"] = len(all_matches)
    report = format_report(all_matches, stats, scan_date)
    log.info("\n%s", report)
    telegram_ok = True
    for part in split_telegram_text(report):
        if not send_telegram_message(part):
            telegram_ok = False
            break
    log.info("Daily Telegram sent: %s", telegram_ok)

    # Friday run: send a separate weekly report, including 0 matches.
    if today_ist().weekday() == 4:
        run_weekly_scanner(nse_stocks, bse_stocks, scan_date)

    elapsed = round(time.time() - started, 1)
    log.info("All scans finished in %s seconds", elapsed)


if __name__ == "__main__":
    main()
