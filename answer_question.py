import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(
    description="Ask Ollama a question from the FinQA dataset."
)
parser.add_argument(
    "index",
    type=int,
    help="Example number, starting at 0",
)

args = parser.parse_args()