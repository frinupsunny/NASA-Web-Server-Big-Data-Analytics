
import random
from pathlib import Path

random.seed(42)

raw_dir = Path("dataset/raw")
sample_dir = Path("dataset/sample")
sample_dir.mkdir(parents=True, exist_ok=True)

def sample_file(input_file, output_file, sample_size=75000):
    print(f"Reading {input_file}...")

    with open(input_file, "r", encoding="latin-1") as f:
        records = [line for line in f if line.strip()]

    print("Total records:", len(records))

    selected = random.sample(
        records,
        min(sample_size, len(records))
    )

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(selected)

    print("Selected records:", len(selected))
    return len(selected)

july_count = sample_file(
    raw_dir / "NASA_access_log_Jul95.log",
    sample_dir / "nasa_july_sample.log"
)

august_count = sample_file(
    raw_dir / "NASA_access_log_Aug95.log",
    sample_dir / "nasa_august_sample.log"
)

combined_file = sample_dir / "nasa_combined_150k.log"

with open(combined_file, "w", encoding="utf-8") as output:
    for filename in [
        sample_dir / "nasa_july_sample.log",
        sample_dir / "nasa_august_sample.log"
    ]:
        with open(filename, "r", encoding="utf-8") as source:
            for line in source:
                output.write(line)

print("\nDataset preparation completed!")
print("July records:", july_count)
print("August records:", august_count)
print("Combined records:", july_count + august_count)
print("Output:", combined_file)
