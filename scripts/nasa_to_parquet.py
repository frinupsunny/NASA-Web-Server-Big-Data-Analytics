import re
from datetime import datetime

from pyspark import SparkContext
from pyspark.sql import SQLContext
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType

sc = SparkContext(appName="NASA_Logs_To_Parquet")
sqlContext = SQLContext(sc)

input_path = "hdfs://quickstart.cloudera:8020/user/cloudera/nasa_analytics/raw/nasa_combined_150k.log"

output_path = "hdfs://quickstart.cloudera:8020/user/cloudera/nasa_analytics/processed/nasa_logs_parquet"

pattern = re.compile(
    r'^(\S+) \S+ \S+ \[([^\]]+)\] "(\S+) (.*?)(?: HTTP/[0-9.]+)?" (\d{3}) (\S+)$'
)

def parse_log(line):
    match = pattern.match(line)

    if not match:
        return None

    try:
        host = match.group(1)
        timestamp = match.group(2)
        method = match.group(3)
        url = match.group(4)
        status = int(match.group(5))

	size_text = match.group(6)
        size = 0 if size_text == "-" else int(size_text)

        parsed_time = datetime.strptime(
            timestamp[:-6], "%d/%b/%Y:%H:%M:%S"
        )

        return (
            host, timestamp, method, url,
            status, size, parsed_time.hour
        )

    except Exception:
        return None


logs = sc.textFile(input_path)
parsed_logs = logs.map(parse_log).filter(lambda x: x is not None)

schema = StructType([
    StructField("host", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("method", StringType(), True),
    StructField("url", StringType(), True),
    StructField("status_code", IntegerType(), True),
    StructField("response_bytes", LongType(), True),
    StructField("hour", IntegerType(), True)
])

df = sqlContext.createDataFrame(parsed_logs, schema)

print("Total parsed records:", df.count())
print("Saving data in Parquet format...")

df.write.mode("overwrite").parquet(output_path)

print("Parquet file saved successfully!")
df.printSchema()
df.show(5, False)

sc.stop()
