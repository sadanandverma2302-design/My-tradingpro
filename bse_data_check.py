"""
BSE Yahoo Finance ticker/data availability check.
Tests first 20 active BSE equity rows using Security Id.BO and Security Code.BO.
Diagnostic only; does not run or modify the NSE scanner.
"""
from pathlib import Path
import time
import pandas as pd
import yfinance as yf

INPUT_FILE = Path("bse_ticker_mapping_candidates.csv")
OUTPUT_FILE = Path("bse_data_check_results.csv")
TEST_LIMIT = 20

def clean(value):
    return "" if pd.isna(value) else str(value).strip()

def check_ticker(ticker):
    try:
        data = yf.Ticker(ticker).history(period="3y", interval="1d", auto_adjust=False)
        if data is None or data.empty:
            return 0, "", "NO_DATA"
        data = data.dropna(subset=["Open", "High", "Low", "Close"])
        if data.empty:
            return 0, "", "NO_VALID_OHLC"
        return len(data), data.index[-1].strftime("%Y-%m-%d"), "OK"
    except Exception as exc:
        return 0, "", "ERROR_" + type(exc).__name__

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found in repository root")
    df = pd.read_csv(INPUT_FILE)
    needed = {"Security Code", "Issuer Name", "Security Id"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if "Instrument" in df:
        df = df[df["Instrument"].astype(str).str.strip().str.lower() == "equity"]
    if "Status" in df:
        df = df[df["Status"].astype(str).str.strip().str.lower() == "active"]

    rows = []
    sample = df.head(TEST_LIMIT)
    print(f"Checking {len(sample)} BSE stocks for 3 years of daily data.")
    for _, r in sample.iterrows():
        code, sid = clean(r["Security Code"]), clean(r["Security Id"])
        candidates = []
        if sid:
            candidates.append(f"{sid}.BO")
        if code:
            candidates.append(f"{code}.BO")

        best = {"ticker": "", "count": 0, "date": ""}
        for ticker in dict.fromkeys(candidates):
            count, latest, status = check_ticker(ticker)
            print(f"{ticker}: {status}; rows={count}; latest={latest}")
            if count > best["count"]:
                best = {"ticker": ticker, "count": count, "date": latest}
            if count >= 500:
                break
            time.sleep(0.4)

        rows.append({
            "Security Code": code,
            "Company": clean(r["Issuer Name"]),
            "Security Id": sid,
            "Working Ticker": best["ticker"],
            "Daily Rows": best["count"],
            "Latest Data Date": best["date"],
            "Result": "PASS_3Y_CHECK" if best["count"] >= 500 else (
                "PARTIAL_DATA" if best["count"] else "NO_DATA"
            )
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FILE, index=False)
    print("\nSUMMARY")
    print(result.to_string(index=False))
    print(f"\nSaved {OUTPUT_FILE}")
    print("500 rows is only a preliminary threshold, not a guarantee of complete 3-year history.")

if __name__ == "__main__":
    main()
