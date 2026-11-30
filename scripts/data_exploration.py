
import re
import pandas as pd
from pathlib import Path
from urllib.parse import urlsplit

# Project paths
DATA_FILE = Path("dataset/sample/nasa_combined_150k.log")
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# NASA HTTP log pattern
log_pattern = re.compile(
    r'^(?P<host>\S+) \S+ \S+ '
    r'\[(?P<timestamp>[^\]]+)\] '
    r'"(?P<request>[^"]*)" '
    r'(?P<status>\d{3}|-) '
    r'(?P<bytes>\d+|-)'
)

records = []
invalid_records = 0

print("Reading NASA HTTP dataset...")

with open(DATA_FILE, "r", encoding="latin-1") as file:
    for line in file:
        match = log_pattern.match(line.strip())

        if not match:
            invalid_records += 1
            continue

        data = match.groupdict()

        try:
            timestamp = pd.to_datetime(
                data["timestamp"],
                format="%d/%b/%Y:%H:%M:%S %z"
            )

            request_parts = data["request"].split()

            method = request_parts[0] if len(request_parts) >= 1 else "Unknown"
            requested_url = request_parts[1] if len(request_parts) >= 2 else "Unknown"

            if requested_url.startswith(("http://", "https://")):
                path = urlsplit(requested_url).path
            else:
                path = requested_url.split("?")[0]

            status = (
                int(data["status"])
                if data["status"] != "-"
                else None
            )

            response_bytes = (
                int(data["bytes"])
                if data["bytes"] != "-"
                else 0
            )

            records.append({
                "host": data["host"],
                "timestamp": timestamp,
                "date": timestamp.strftime("%Y-%m-%d"),
                "hour": timestamp.hour,
                "method": method,
                "requested_url": path,
                "status_code": status,
                "response_bytes": response_bytes
            })

        except (ValueError, TypeError):
            invalid_records += 1

# Create DataFrame
df = pd.DataFrame(records)

print("\n========== DATASET OVERVIEW ==========")
print("Total input records:", len(records) + invalid_records)
print("Valid records:", len(df))
print("Invalid records:", invalid_records)
print("Number of columns:", len(df.columns))

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== UNIQUE VISITORS ==========")
print("Unique hosts:", df["host"].nunique())

print("\n========== HTTP STATUS DISTRIBUTION ==========")
status_summary = df["status_code"].value_counts().sort_index()
print(status_summary)

print("\n========== TOP 10 REQUESTED PAGES ==========")
page_summary = df["requested_url"].value_counts().head(10)
print(page_summary)

print("\n========== HOURLY ACTIVITY ==========")
hourly_summary = df.groupby("hour").size().sort_index()
print(hourly_summary)

print("\n========== BANDWIDTH ANALYSIS ==========")
total_bandwidth = df["response_bytes"].sum()
print("Total bandwidth (bytes):", total_bandwidth)
print("Total bandwidth (MB):", round(total_bandwidth / (1024 ** 2), 2))

# Save processed data
df.to_csv(RESULT_DIR / "nasa_processed_data.csv", index=False)

# Save analytical summaries
status_summary.to_csv(RESULT_DIR / "http_status_summary.csv")
page_summary.to_csv(RESULT_DIR / "top_requested_pages.csv")
hourly_summary.to_csv(RESULT_DIR / "hourly_activity.csv")

# Save complete summary
summary = pd.DataFrame({
    "Metric": [
        "Input Records",
        "Valid Records",
        "Invalid Records",
        "Unique Hosts",
        "Total Bandwidth (Bytes)",
        "Total Bandwidth (MB)"
    ],
    "Value": [
        len(records) + invalid_records,
        len(df),
        invalid_records,
        df["host"].nunique(),
        total_bandwidth,
        round(total_bandwidth / (1024 ** 2), 2)
    ]
})

summary.to_csv(RESULT_DIR / "dataset_summary.csv", index=False)

print("\nExploration completed successfully!")
print("Results saved inside:", RESULT_DIR)
