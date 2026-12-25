"""
BSE Yahoo Finance data audit with individual retries.
Audit only: does not run or modify either stock scanner.
"""
from pathlib import Path
import time
import pandas as pd
import yfinance as yf

INPUT_FILE = Path("bse_ticker_mapping_candidates.csv")
OUTPUT_FILE = Path("bse_data_check_all_results.csv")
BATCH_SIZE = 40
PERIOD = "5y"
INTERVAL = "1d"
MIN_ROWS_FOR_3Y = 700
PAUSE_SECONDS = 2
RETRY_PAUSE_SECONDS = 1
DOWNLOAD_TIMEOUT = 25


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def extract_close(frame, ticker):
    if frame is None or frame.empty:
        return pd.Series(dtype="float64")
    columns = frame.columns
    try:
        if isinstance(columns, pd.MultiIndex):
            for key in (("Close", ticker), (ticker, "Close")):
                if key in columns:
                    return frame[key].dropna()
            for column in columns:
                parts = tuple(str(part) for part in column)
                if "Close" in parts and ticker in parts:
                    return frame[column].dropna()
        elif "Close" in columns:
            return frame["Close"].dropna()
    except Exception:
        pass
    return pd.Series(dtype="float64")


def download_batch(tickers):
    return yf.download(
        tickers=tickers,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        group_by="ticker",
        threads=False,
        progress=False,
        timeout=DOWNLOAD_TIMEOUT,
        multi_level_index=True,
    )


def audit_one_ticker(ticker):
    try:
        frame = download_batch([ticker])
        close = extract_close(frame, ticker)
        if close.empty:
            return 0, "", "No Close prices returned on individual retry"
        latest = pd.Timestamp(close.index[-1]).date().isoformat()
        return int(close.shape[0]), latest, ""
    except Exception as exc:
        return 0, "", f"{type(exc).__name__}: {exc}"


def load_input():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. Put it in the same folder as this script."
        )
    df = pd.read_csv(
        INPUT_FILE,
        dtype={"Security Code": "string", "Security Id": "string"},
    )
    df.columns = [str(c).strip().lstrip("\\ufeff") for c in df.columns]
    required = {"Security Code", "Issuer Name", "Security Id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    df["Security Code"] = df["Security Code"].map(clean)
    df["Security Id"] = df["Security Id"].map(clean)
    df = df[df["Security Code"] != ""]
    if "Instrument" in df.columns:
        df = df[df["Instrument"].astype(str).str.strip().str.lower() == "equity"]
    if "Status" in df.columns:
        df = df[df["Status"].astype(str).str.strip().str.lower() == "active"]
    return df.drop_duplicates(subset=["Security Code"]).reset_index(drop=True)


def build_ticker_candidates(row):
    candidates = []
    sid = clean(row["Security Id"])
    code = clean(row["Security Code"])
    for ticker, source in (
        (f"{sid}.BO" if sid else "", "Security Id"),
        (f"{code}.BO" if code else "", "Security Code"),
    ):
        if ticker and ticker.upper() != ".BO":
            if ticker not in [item[0] for item in candidates]:
                candidates.append((ticker, source))
    return candidates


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
                "latest": stat.get("latest", ""),
                "error": stat.get("error", ""),
            })

        best = max(tested, key=lambda x: x["rows"], default={
            "ticker": "", "source": "", "rows": 0, "latest": "", "error": ""
        })
        rows = best["rows"]
        result = (
            "PASS_3Y_CHECK" if rows >= MIN_ROWS_FOR_3Y
            else "PARTIAL_DATA" if rows > 0
            else "NO_DATA"
        )
        output.append({
            "Security Code": clean(row["Security Code"]),
            "Company": clean(row["Issuer Name"]),
            "Security Id": clean(row["Security Id"]),
            "Working Ticker": best["ticker"],
            "Ticker Source": best["source"],
            "Daily Rows": rows,
            "Latest Data Date": best["latest"],
            "Result": result,
            "Ticker Candidates Checked": "; ".join(x["ticker"] for x in candidates),
            "Candidate Details": " | ".join(
                f'{x["ticker"]}: {x["rows"]} rows'
                + (f', latest {x["latest"]}' if x["latest"] else "")
                + (f', error {x["error"]}' if x["error"] else "")
                for x in tested
            ),
        })
    return pd.DataFrame(output)


def save_progress(df, stats):
    result = make_output(df, stats)
    temp_file = OUTPUT_FILE.with_suffix(".tmp.csv")
    result.to_csv(temp_file, index=False)
    temp_file.replace(OUTPUT_FILE)
    return result


def main():
    df = load_input()
    ticker_sources = {}
    for _, row in df.iterrows():
        for ticker, source in build_ticker_candidates(row):
            ticker_sources.setdefault(ticker, source)

    tickers = list(ticker_sources)
    stats = {t: {"rows": 0, "latest": "", "error": ""} for t in tickers}
    print(f"Active BSE securities: {len(df)}")
    print(f"Unique Yahoo ticker candidates: {len(tickers)}")
    print(f"Downloading {PERIOD} daily data in batches of {BATCH_SIZE}...")

    total_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start:start + BATCH_SIZE]
        batch_no = start // BATCH_SIZE + 1
        print(f"\\nBatch {batch_no}/{total_batches}: {len(batch)} tickers")
        try:
            frame = download_batch(batch)
            for ticker in batch:
                close = extract_close(frame, ticker)
                if not close.empty:
                    stats[ticker] = {
                        "rows": int(close.shape[0]),
                        "latest": pd.Timestamp(close.index[-1]).date().isoformat(),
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

        # Retry every ticker with zero rows individually.
        retry_list = [t for t in batch if stats[t]["rows"] == 0]
        if retry_list:
            print(f"Retrying {len(retry_list)} ticker(s) individually...")
            for number, ticker in enumerate(retry_list, start=1):
                rows, latest, error = audit_one_ticker(ticker)
                stats[ticker] = {"rows": rows, "latest": latest, "error": error}
                print(f"  Retry {number}/{len(retry_list)}: {ticker} -> {rows} rows")
                time.sleep(RETRY_PAUSE_SECONDS)

        save_progress(df, stats)
        print(f"Progress saved: batch {batch_no}/{total_batches}")
        time.sleep(PAUSE_SECONDS)

    result = save_progress(df, stats)
    print("\\n=== FINAL SUMMARY ===")
    print(result["Result"].value_counts(dropna=False).to_string())
    print(f"Total securities audited: {len(result)}")
    print(f"Results saved to {OUTPUT_FILE}")
    print(
        "PASS_3Y_CHECK is a preliminary row-count test (>=700 daily rows), "
        "not a guarantee of uninterrupted history."
    )
    print(
        "NO_DATA after individual retry means Yahoo Finance still returned "
        "no usable Close prices for the tested ticker candidates."
    )


if __name__ == "__main__":
    main()
    
