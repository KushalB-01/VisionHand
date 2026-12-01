import csv

DATA_FILE = "data/gestures.csv"

FEATURE_COLUMNS = [
    "thumb_angle",
    "index_angle",
    "middle_angle",
    "ring_angle",
    "little_angle",
    "thumb_index",
    "index_middle",
    "middle_ring",
    "ring_little",
    "index_reach",
    "middle_reach",
    "ring_reach",
    "little_reach"
]

EXPECTED_HEADER = FEATURE_COLUMNS + ["label"]

# Read existing dataset
with open(DATA_FILE, "r", newline="") as file:
    rows = list(csv.reader(file))

# Validate row lengths
for line_number, row in enumerate(rows[1:], start=2):
    if len(row) != 14:
        raise ValueError(
            f"Invalid row {line_number}: "
            f"Expected 14 values, found {len(row)}"
        )

# Replace only the header
rows[0] = EXPECTED_HEADER

# Save corrected dataset
with open(DATA_FILE, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(rows)

print("Dataset header corrected successfully!")
print("Total samples:", len(rows) - 1)
print("Total columns:", len(rows[0]))