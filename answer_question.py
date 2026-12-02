import argparse
from decimal import Context
import json
from pathlib import Path
from urllib.request import Request, urlopen

# 1. Read the index using argparse

# An index is an item’s position in a list. 
# Python starts counting at zero, so index 0 selects the first example.
parser = argparse.ArgumentParser(
    description="Ask Ollama a question from the FinQA dataset."
)
parser.add_argument(
    "index",
    type=int,
    help="Example number, starting at 0",
)

args = parser.parse_args()

# 2. Load the JSON and select that record
project_folder = Path(__file__).resolve().parent
data_file = project_folder / "data" / "raw" / "finqa-train.json"

with data_file.open(encoding="utf-8") as file:
    records = json.load(file)

if not 0 <= args.index < len(records):
    parser.error(
        f"Index must be between 0 and {len(records) - 1}"
    )

record = records[args.index]

# Checkpoint
# print("Number of examples:", len(records))
# print("Selected record fields:", list(record.keys()))
# print("Selected record content:", record)

# 3. Build the report context
# Context is the source information for the model to answer a question.

before_table = "\n".join(record["pre_text"])

table = "\n".join(
    " | ".join(str(cell) for cell in row)
    for row in record["table"]
)

after_table = "\n".join(record["post_text"])

context = (
    f"TEXT BEFORE TABLE:\n{before_table}\n\n"
    f"TABLE:\n{table}\n\n"
    f"TEXT AFTER TABLE:\n{after_table}"
)