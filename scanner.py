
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
# VCP + PRICE CONTRACTION + VOLUME DRY-UP + GREEN DOJI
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

    if len(data) < 151:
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

    # We need at least three sequentially tighter ranges, oldest to newest.
    if len(contractions) < VCP_MIN_CONTRACTIONS:
        return None

    recent_contractions = contractions[:VCP_MIN_CONTRACTIONS][::-1]
    for older, newer in zip(recent_contractions, recent_contractions[1:]):
        if newer >= older:
            return None

    # Volume should dry up during the contraction.
    vol = data["Volume"].astype(float)
    recent_vol = float(vol.iloc[-11:-1].mean())
    baseline_vol = float(vol.iloc[-31:-11].mean())
    if baseline_vol <= 0 or recent_vol > baseline_vol * VOLUME_DRYUP_RATIO:
        return None

    return {
        "contractions": [round(x, 2) for x in recent_contractions],
        "volume_dryup": round(recent_vol / baseline_vol, 2),
    }


# ==========================================================
# TECHNICAL STOCK CHECK
# ==========================================================

def check_stock(data):
    """Apply all daily-chart filters to one instrument."""
    if data is None or len(data) < MIN_HISTORY_ROWS:
        return None, "insufficient_history"

    fresh, latest_date, age = check_freshness(data)
    if not fresh:
        return None, "stale_data"

    history_ok, rows, days = check_history(data)
    if not history_ok:
        return None, "insufficient_history"

    doji = check_green_doji(data.iloc[-1])
    if not doji:
        return None, "doji_rejected"

    high_ok, high_gap = check_52_week_high(data)
    if not high_ok:
        return None, "52w_high_rejected"

    momentum = check_momentum(data)
    if not momentum:
        return None, "momentum_rejected"

    choppiness = calculate_choppiness(data)
    if choppiness is None or choppiness > MAX_CHOPPINESS:
        return None, "choppiness_rejected"

    vcp = check_vcp(data)
    if not vcp:
        return None, "vcp_rejected"

    # Optional relative-volume confirmation: today's volume must exceed
    # the preceding 20-session average. This is deliberately checked after
    # contraction volume dry-up, so both conditions describe different phases.
    avg_volume = float(data["Volume"].iloc[-21:-1].mean())
    today_volume = float(data["Volume"].iloc[-1])
    volume_ratio = today_volume / avg_volume if avg_volume > 0 else 0
    if volume_ratio < VOLUME_CONFIRMATION_RATIO:
        return None, "volume_confirmation_rejected"

    result = {
        "latest_date": str(latest_date),
        "close": round(float(data["Close"].iloc[-1]), 2),
        "doji_type": doji["type"],
        "doji_body_pct": doji["body_pct"],
        "high_gap_pct": high_gap,
        "return_20d_pct": momentum["return_20d"],
        "atr_pct": momentum["atr_pct"],
        "choppiness": choppiness,
        "contractions": vcp["contractions"],
        "volume_dryup_ratio": vcp["volume_dryup"],
        "volume_confirmation_ratio": round(volume_ratio, 2),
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

        candidate = line if not current else current + "\\n" + line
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
        "choppiness_rejected": 0,
        "vcp_rejected": 0,
        "volume_confirmation_rejected": 0,
    }


def increment_rejection(stats, reason):
    if reason in stats:
        stats[reason] += 1
    elif reason == "stale_data":
        stats["stale_data"] += 1
    elif reason == "insufficient_history":
        stats["insufficient_history"] += 1


def scan_exchange(stocks, stats):
    matches = []
    stats["total_instruments"] += len(stocks)
    tickers = [s["ticker"] for s in stocks]

    for offset in range(0, len(tickers), BATCH_SIZE):
        batch_stocks = stocks[offset:offset + BATCH_SIZE]
        batch_tickers = [s["ticker"] for s in batch_stocks]
        log.info("Downloading batch %d-%d of %d", offset + 1,
                 min(offset + len(batch_tickers), len(tickers)), len(tickers))
        raw = download_batch(batch_tickers)

        if raw is None or raw.empty:
            stats["batch_errors"] += 1
            log.warning("Batch returned no data; retrying tickers individually")
            for stock in batch_stocks:
                data = download_one_ticker(stock["ticker"])
                if data is None:
                    stats["missing_data"] += 1
                    continue
                result, reason = check_stock(data)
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

            result, reason = check_stock(data)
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
        lines.append("NO MATCH FOUND TODAY - 0 stocks passed all scanner conditions.")
        return "\n".join(lines)

    for index, item in enumerate(matches, 1):
        cap_text = "Unavailable" if item["market_cap_cr"] is None else f"₹{item['market_cap_cr']:,.0f} Cr"
        contractions = " > ".join(f"{x:.2f}%" for x in item["contractions"])
        lines.extend([
            f"{index}. {item['exchange']} {item['symbol']} ({item['ticker']})",
            f"Close: {item['close']} | Market cap: {cap_text}",
            f"52W high gap: {item['high_gap_pct']}% | Doji: {item['doji_type']} ({item['doji_body_pct']}%)",
            f"20D return: {item['return_20d_pct']}% | ATR: {item['atr_pct']}% | Choppiness: {item['choppiness']}",
            f"VCP contraction ranges: {contractions}",
            f"Volume dry-up: {item['volume_dryup_ratio']} | Today's volume ratio: {item['volume_confirmation_ratio']}",
            f"Data date: {item['latest_date']}",
            "",
        ])
    return "\n".join(lines)


def main():
    started = time.time()
    scan_date = today_ist().isoformat()
    stats = new_stats()
    all_matches = []

    log.info("Starting NSE + BSE daily VCP scanner")
    try:
        nse_stocks = get_nse_stocks()
        all_matches.extend(scan_exchange(nse_stocks, stats))
    except Exception as exc:
        log.exception("NSE scan failed: %s", exc)
        stats["batch_errors"] += 1

    try:
        bse_stocks = get_bse_stocks()
        all_matches.extend(scan_exchange(bse_stocks, stats))
    except Exception as exc:
        log.exception("BSE scan failed: %s", exc)
        stats["batch_errors"] += 1

    # De-duplicate same underlying ISIN/scrip if it appears on both exchanges.
    unique = {}
    for item in all_matches:
        key = (item["exchange"], item["ticker"])
        unique[key] = item
    all_matches = list(unique.values())
    stats["final_matches"] = len(all_matches)

    report = format_report(all_matches, stats, scan_date)
    log.info("\n%s", report)

    # Always send a report, including the explicit zero-match case.
    telegram_ok = True
    for part in split_telegram_text(report):
        if not send_telegram_message(part):
            telegram_ok = False
            break

    elapsed = round(time.time() - started, 1)
    log.info("Scanner finished in %s seconds | Telegram sent: %s", elapsed, telegram_ok)


if __name__ == "__main__":
    main()
 
