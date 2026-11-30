# NASA Web Server Log Analysis
# Apache Spark 1.6.0 - Python 2.6 compatible

import re
from datetime import datetime
from pyspark import SparkContext

sc = SparkContext.getOrCreate()

input_path = "hdfs:///user/cloudera/nasa_analytics/raw/nasa_combined_150k.log"
logs = sc.textFile(input_path)

# Updated parser: supports requests with or without HTTP version

log_pattern = re.compile(
    r'^(\S+) \S+ \S+ \[([^\]]+)\] "(\S+) (.*?)" (\d{3}) (\S+)$'
)

def parse_log(line):
    match = log_pattern.match(line)

    if not match:
        return None

    try:
        host = match.group(1)
        timestamp = match.group(2)
        method = match.group(3)
        url = match.group(4)
        status = int(match.group(5))
        size_text = match.group(6)


	if size_text == "-":
            size = 0
        else:
            size = int(size_text)

        timestamp_without_timezone = timestamp[:-6]

        parsed_time = datetime.strptime(
            timestamp_without_timezone,
            "%d/%b/%Y:%H:%M:%S"
        )

        hour = parsed_time.hour

        return (
            host, timestamp, method, url,
            status, size, hour
        )

    except Exception:
        return None


# Parse records
parsed_logs = logs.map(parse_log)
valid_logs = parsed_logs.filter(lambda x: x is not None)

valid_logs.cache()

# Validation
total_records = logs.count()
valid_records = valid_logs.count()
invalid_records = total_records - valid_records

print("========== DATA VALIDATION ==========")
print("Total records:", total_records)
print("Valid records:", valid_records)
print("Invalid records:", invalid_records)

print("========== SAMPLE INVALID RECORDS ==========")

invalid_sample = logs.filter(
    lambda line: parse_log(line) is None
).take(15)

for line in invalid_sample:
    print(line)

# HTTP status distribution
print("========== HTTP STATUS DISTRIBUTION ==========")

status_counts = valid_logs.map(
    lambda x: (x[4], 1)
).reduceByKey(lambda a, b: a + b)

for item in sorted(status_counts.collect()):
    print(item)

# Top 10 requested pages
print("========== TOP 10 REQUESTED PAGES ==========")

top_pages = valid_logs.map(
    lambda x: (x[3], 1)
).reduceByKey(lambda a, b: a + b)

for item in top_pages.takeOrdered(10, key=lambda x: -x[1]):
    print(item)


# Hourly traffic
print("========== HOURLY TRAFFIC ==========")

hourly_counts = valid_logs.map(
    lambda x: (x[6], 1)
).reduceByKey(lambda a, b: a + b)

for item in sorted(hourly_counts.collect()):
    print(item)

# Bandwidth
total_bandwidth = valid_logs.map(
    lambda x: x[5]
).sum()

print("========== BANDWIDTH ==========")
print("Total bandwidth in bytes:", total_bandwidth)
print("Total bandwidth in MiB:", round(
    total_bandwidth / (1024.0 * 1024.0), 2
))

sc.stop()
