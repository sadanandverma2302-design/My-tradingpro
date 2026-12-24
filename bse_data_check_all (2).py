"""
Full BSE Yahoo Finance data-availability audit.
Reads bse_ticker_mapping_candidates.csv and tests both Security Id.BO
and numeric Security Code.BO in batches. This is an audit only; it does
not run or modify either stock scanner.
"""
from pathlib import Path
import time
import pandas as pd
import yfinance as yf

INPUT_FILE = Path("bse_ticker_mapping_candidates.csv")
OUTPUT_FILE = Path("bse_data_check_all_results.csv")
BATCH_SIZE = 40
PERIOD = "5y"
MIN_ROWS_FOR_3Y = 700
PAUSE_SECONDS = 2

def clean(v):
    return "" if pd.isna(v) else str(v).strip()

def get_field(frame, ticker, field):
    """Handle yfinance single- and multi-ticker column layouts."""
    if frame is None or frame.empty:
        return None
    cols = frame.columns
    try:
        if isinstance(cols, pd.MultiIndex):
            # Common yfinance layouts: (Price, Ticker) or (Ticker, Price)
            if (field, ticker) in cols:
                return frame[(field, ticker)].dropna()
            if (ticker, field) in cols:
                return frame[(ticker, field)].dropna()
            for col in cols:
                if ticker in col and field in col:
                    return frame[col].dropna()
        elif field in cols and len(frame.columns) > 1:
            return frame[field].dropna()
    except Exception:
        return None
    return None

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing {INPUT_FILE} in repository root")

    df = pd.read_csv(INPUT_FILE)
    required = {"Security Code", "Issuer Name", "Security Id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    if "Instrument" in df:
        df = df[df["Instrument"].astype(str).str.strip().str.lower() == "equity"]
    if "Status" in df:
        df = df[df["Status"].astype(str).str.strip().str.lower() == "active"]
    df = df.drop_duplicates(subset=["Security Code"]).reset_index(drop=True)

    # Build unique ticker list and remember which security each ticker belongs to.
    ticker_map = {}
    for _, row in df.iterrows():
        code, sid = clean(row["Security Code"]), clean(row["Security Id"])
        if sid:
            ticker_map.setdefault(f"{sid}.BO", []).append((code, "Security Id"))
        if code:
            ticker_map.setdefault(f"{code}.BO", []).append((code, "Security Code"))

    tickers = list(ticker_map)
    stats = {t: {"rows": 0, "latest": ""} for t in tickers}
    print(f"Active BSE equity rows: {len(df)}")
    print(f"Unique Yahoo ticker candidates: {len(tickers)}")
    print(f"Downloading {PERIOD} daily data in batches of {BATCH_SIZE}...")

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start:start + BATCH_SIZE]
        batch_no = start // BATCH_SIZE + 1
        print(f"Batch {batch_no}/{(len(tickers) + BATCH_SIZE - 1)//BATCH_SIZE}")
        try:
            data = yf.download(
                tickers=batch,
                period=PERIOD,
                interval="1d",
                auto_adjust=False,
                group_by="ticker",
                threads=True,
                progress=False,
                timeout=25,
                multi_level_index=True,
            )
            for ticker in batch:
                close = get_field(data, ticker, "Close")
                if close is not None and not close.empty:
                    close = close.dropna()
                    stats[ticker] = {
                        "rows": int(close.shape[0]),
                        "latest": close.index[-1].strftime("%Y-%m-%d"),
                    }
        except Exception as exc:
            print(f"Batch {batch_no} error: {type(exc).__name__}: {exc}")
        # Save incremental progress so a later failure does not lose all results.
        if (batch_no % 5 == 0) or (start + BATCH_SIZE >= len(tickers)):
            interim = []
            for _, row in df.iterrows():
                code, sid = clean(row["Security Code"]), clean(row["Security Id"])
                choices = []
                if sid:
                    choices.append((f"{sid}.BO", "Security Id"))
                if code:
                    choices.append((f"{code}.BO", "Security Code"))
                best_ticker, best_source, best = "", "", {"rows": 0, "latest": ""}
                for ticker, source in choices:
                    if stats.get(ticker, {}).get("rows", 0) > best["rows"]:
                        best_ticker, best_source, best = ticker, source, stats[ticker]
                rows = best["rows"]
                interim.append({
                    "Security Code": code,
                    "Company": clean(row["Issuer Name"]),
                    "Security Id": sid,
                    "Working Ticker": best_ticker,
                    "Ticker Source": best_source,
                    "Daily Rows": rows,
                    "Latest Data Date": best["latest"],
                    "Result": "PASS_3Y_CHECK" if rows >= MIN_ROWS_FOR_3Y else (
                        "PARTIAL_DATA" if rows > 0 else "NO_DATA"
                    ),
                })
            pd.DataFrame(interim).to_csv(OUTPUT_FILE, index=False)
        time.sleep(PAUSE_SECONDS)

    result = pd.read_csv(OUTPUT_FILE)
    print("\n=== FINAL SUMMARY ===")
    print(result["Result"].value_counts(dropna=False).to_string())
    print(f"Total securities audited: {len(result)}")
    print(f"Results saved to {OUTPUT_FILE}")
    print("PASS_3Y_CHECK is a preliminary row-count test (>=700 daily rows), "
          "not a guarantee of uninterrupted history.")

if __name__ == "__main__":
    main()
