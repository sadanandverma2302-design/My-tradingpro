"""
BSE Yahoo Finance data audit (NSE/BSE scanner ko touch nahi karta).

Input : bse_ticker_mapping_candidates.csv
Output: bse_data_check_all_results.csv

PASS_3Y_CHECK tabhi milega jab:
- kam se kam 700 daily Close observations hon,
- data kam se kam 3 calendar years purana shuru hota ho,
- latest available candle 7 calendar days se purani na ho.

Note: Yahoo Finance ka data availability audit hai; uninterrupted exchange history
ya scanner compatibility ki guarantee nahi.
"""

from pathlib import Path
from datetime import date, timedelta
import time
import pandas as pd
import yfinance as yf

INPUT_FILE = Path("bse_ticker_mapping_candidates.csv")
OUTPUT_FILE = Path("bse_data_check_all_results.csv")

BATCH_SIZE = 30
PERIOD = "5y"
INTERVAL = "1d"
MIN_ROWS_FOR_3Y = 700
MIN_HISTORY_YEARS = 3
MAX_DATA_AGE_DAYS = 7
PAUSE_SECONDS = 2
RETRY_PAUSE_SECONDS = 1
RETRY_ATTEMPTS = 2
DOWNLOAD_TIMEOUT = 30


def clean(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_ticker(value):
    ticker = clean(value).upper()
    if not ticker:
        return ""
    return ticker if ticker.endswith(".BO") else f"{ticker}.BO"


def extract_close(frame, ticker):
    """Extract Close for a ticker across yfinance column-layout variations."""
    empty = pd.Series(dtype="float64")
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return empty

    wanted = normalize_ticker(ticker)
    try:
        columns = frame.columns

        if isinstance(columns, pd.MultiIndex):
            # Common layouts: (Ticker, Price) and (Price, Ticker).
            for column in columns:
                parts = [str(part).strip() for part in column]
                if any(part.lower() == "close" for part in parts) and any(
                    part.upper() == wanted for part in parts
                ):
                    series = frame[column]
                    if isinstance(series, pd.DataFrame):
                        series = series.iloc[:, 0]
                    return clean_close_series(series)

            # Some yfinance versions return a single ticker with a one-level
            # MultiIndex or slightly different ticker labels.
            for column in columns:
                parts = [str(part).strip().lower() for part in column]
                if "close" in parts and len(columns) == 1:
                    series = frame[column]
                    if isinstance(series, pd.DataFrame):
                        series = series.iloc[:, 0]
                    return clean_close_series(series)

        else:
            # A single-ticker download can return ordinary OHLCV columns.
            close_columns = [
                col for col in columns
                if str(col).strip().lower() == "close"
            ]
            if close_columns:
                return clean_close_series(frame[close_columns[0]])

    except Exception:
        return empty

    return empty


def clean_close_series(series):
    if isinstance(series, pd.DataFrame):
        if series.empty:
            return pd.Series(dtype="float64")
        series = series.iloc[:, 0]

    result = pd.to_numeric(series, errors="coerce").dropna()
    if result.empty:
        return pd.Series(dtype="float64")

    try:
        result.index = pd.to_datetime(result.index, errors="coerce")
        result = result[~result.index.isna()]
        result = result[~result.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype="float64")

    return result


def download_batch(tickers):
    """Download a batch; fallback supports older yfinance versions."""
    common = dict(
        tickers=tickers,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        group_by="ticker",
        threads=False,
        progress=False,
        timeout=DOWNLOAD_TIMEOUT,
    )
    try:
        return yf.download(**common, multi_level_index=True)
    except TypeError as exc:
        if "multi_level_index" not in str(exc):
            raise
        return yf.download(**common)


def audit_one_ticker(ticker):
    last_error = ""
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            frame = download_batch([ticker])
            close = extract_close(frame, ticker)
            if not close.empty:
                return close, ""
            last_error = "No usable Close prices returned"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        if attempt < RETRY_ATTEMPTS:
            time.sleep(RETRY_PAUSE_SECONDS)

    return pd.Series(dtype="float64"), last_error


def load_input():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} nahi mili. CSV aur is Python file ko ek hi folder mein rakhein."
        )

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"Security Code": "string", "Security Id": "string"},
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]

    required = {"Security Code", "Issuer Name", "Security Id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Input CSV mein required columns missing hain: {sorted(missing)}"
        )

    df["Security Code"] = df["Security Code"].map(clean)
    df["Security Id"] = df["Security Id"].map(clean)
    df = df[df["Security Code"] != ""]

    if "Instrument" in df.columns:
        df = df[
            df["Instrument"].astype(str).str.strip().str.lower().eq("equity")
        ]
    if "Status" in df.columns:
        df = df[
            df["Status"].astype(str).str.strip().str.lower().eq("active")
        ]

    df = df.drop_duplicates(subset=["Security Code"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Input CSV mein koi Active Equity security nahi mili.")
    return df


def build_ticker_candidates(row):
    candidates = []
    for raw, source in (
        (row["Security Id"], "Security Id"),
        (row["Security Code"], "Security Code"),
    ):
        ticker = normalize_ticker(raw)
        if ticker and ticker not in [item[0] for item in candidates]:
            candidates.append((ticker, source))
    return candidates


def date_info(close):
    if close.empty:
        return "", "", None, None
    first_day = pd.Timestamp(close.index[0]).date()
    last_day = pd.Timestamp(close.index[-1]).date()
    return first_day.isoformat(), last_day.isoformat(), first_day, last_day


def classify_result(rows, first_day, last_day, today=None):
    today = today or date.today()
    if rows <= 0 or first_day is None or last_day is None:
        return "NO_DATA"

    three_year_cutoff = (
        pd.Timestamp(today) - pd.DateOffset(years=MIN_HISTORY_YEARS)
    ).date()
    age_days = (today - last_day).days

    if age_days > MAX_DATA_AGE_DAYS:
        return "STALE_DATA"

    if rows >= MIN_ROWS_FOR_3Y and first_day <= three_year_cutoff:
        return "PASS_3Y_CHECK"

    return "PARTIAL_DATA"


def make_output(df, stats):
    output = []

    for _, row in df.iterrows():
        candidates = build_ticker_candidates(row)
        tested = []

        for ticker, source in candidates:
            stat = stats.get(ticker, {})
            tested.append({
                "ticker": ticker,
                "source": source,
                "rows": int(stat.get("rows", 0)),
                "first": stat.get("first", ""),
                "latest": stat.get("latest", ""),
                "error": stat.get("error", ""),
            })

        # Prefer the candidate with the most usable daily observations.
        # If tied, prefer the first candidate (Security Id).
        best = max(
            tested,
            key=lambda item: item["rows"],
            default={
                "ticker": "", "source": "", "rows": 0,
                "first": "", "latest": "", "error": ""
            },
        )

        first_day = (
            date.fromisoformat(best["first"]) if best["first"] else None
        )
        last_day = (
            date.fromisoformat(best["latest"]) if best["latest"] else None
        )
        result = classify_result(best["rows"], first_day, last_day)

        output.append({
            "Security Code": clean(row["Security Code"]),
            "Company": clean(row["Issuer Name"]),
            "Security Id": clean(row["Security Id"]),
            "Working Ticker": best["ticker"],
            "Ticker Source": best["source"],
            "Daily Rows": best["rows"],
            "First Data Date": best["first"],
            "Latest Data Date": best["latest"],
            "Result": result,
            "Ticker Candidates Checked": "; ".join(x["ticker"] for x in candidates),
            "Candidate Details": " | ".join(
                f'{x["ticker"]}: {x["rows"]} rows'
                + (f', first {x["first"]}' if x["first"] else "")
                + (f', latest {x["latest"]}' if x["latest"] else "")
                + (f', error {x["error"]}' if x["error"] else "")
                for x in tested
            ),
        })

    return pd.DataFrame(output)


def save_progress(df, stats):
    result = make_output(df, stats)
    temp_file = OUTPUT_FILE.with_name(OUTPUT_FILE.stem + ".tmp.csv")
    result.to_csv(temp_file, index=False, encoding="utf-8-sig")
    temp_file.replace(OUTPUT_FILE)
    return result


def main():
    df = load_input()

    ticker_sources = {}
    for _, row in df.iterrows():
        for ticker, source in build_ticker_candidates(row):
            ticker_sources.setdefault(ticker, source)

    tickers = list(ticker_sources)
    stats = {
        ticker: {
            "rows": 0, "first": "", "latest": "", "error": "Not checked"
        }
        for ticker in tickers
    }

    print("=== BSE YAHOO FINANCE DATA AUDIT ===")
    print(f"Active BSE securities: {len(df)}")
    print(f"Unique Yahoo ticker candidates: {len(tickers)}")
    print(
        f"Rules: {PERIOD} daily data | >= {MIN_ROWS_FOR_3Y} rows | "
        f"at least {MIN_HISTORY_YEARS} years span | "
        f"latest data age <= {MAX_DATA_AGE_DAYS} days"
    )

    total_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start:start + BATCH_SIZE]
        batch_no = start // BATCH_SIZE + 1
        print(f"\nBatch {batch_no}/{total_batches}: {len(batch)} tickers")

        try:
            frame = download_batch(batch)
            for ticker in batch:
                close = extract_close(frame, ticker)
                if not close.empty:
                    first, latest, _, _ = date_info(close)
                    stats[ticker] = {
                        "rows": int(len(close)),
                        "first": first,
                        "latest": latest,
                        "error": "",
                    }
                else:
                    stats[ticker]["error"] = (
                        "No Close prices in batch response; individual retry pending"
                    )
        except Exception as exc:
            message = f"Batch error: {type(exc).__name__}: {exc}"
            print(message)
            for ticker in batch:
                stats[ticker]["error"] = message

        retry_list = [ticker for ticker in batch if stats[ticker]["rows"] == 0]
        if retry_list:
            print(f"Individual retry: {len(retry_list)} ticker(s)")
            for number, ticker in enumerate(retry_list, start=1):
                close, error = audit_one_ticker(ticker)
                if not close.empty:
                    first, latest, _, _ = date_info(close)
                    stats[ticker] = {
                        "rows": int(len(close)),
                        "first": first,
                        "latest": latest,
                        "error": "",
                    }
                else:
                    stats[ticker] = {
                        "rows": 0, "first": "", "latest": "", "error": error
                    }
                print(
                    f"  Retry {number}/{len(retry_list)}: {ticker} -> "
                    f"{stats[ticker]['rows']} rows"
                )
                time.sleep(RETRY_PAUSE_SECONDS)

        partial = save_progress(df, stats)
        print(f"Progress saved. Current result counts:")
        print(partial["Result"].value_counts(dropna=False).to_string())
        if start + BATCH_SIZE < len(tickers):
            time.sleep(PAUSE_SECONDS)

    result = save_progress(df, stats)

    print("\n=== FINAL SUMMARY ===")
    print(result["Result"].value_counts(dropna=False).to_string())
    print(f"Total securities audited: {len(result)}")
    print(f"CSV saved: {OUTPUT_FILE.resolve()}")
    print(
        "\nPASS_3Y_CHECK = 700+ daily rows, first data date at least "
        "3 calendar years back, and latest data within 7 days."
    )
    print(
        "PARTIAL_DATA = data exists but the 3-year checks are not all met."
    )
    print("STALE_DATA = data exists but latest candle is older than 7 days.")
    print("NO_DATA = no usable Close prices after individual retries.")


if __name__ == "__main__":
    main()
    
