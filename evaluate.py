import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from answer_question import load_records, build_context, ask_ollama


PROJECT_FOLDER = Path(__file__).resolve().parent

def parse_number(answer):
    """Accept a single number with optional currency, scale, or percent."""
    if not isinstance(answer, str):
        raise ValueError("Expected the answer to be a string.")

    pattern = (
        r"\s*\$?\s*"
        r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"\s*(?:%|percent|million|million dollars)?\s*"
    )

    match = re.fullmatch(pattern, answer, flags=re.IGNORECASE)

    if match is None:
        raise ValueError(
            f"Cannot interpret answer as one simple number: {answer!r}"
        )

    number = float(match.group("number").replace(",", ""))

    if not math.isfinite(number):
        raise ValueError("Answer must be a finite number.")

    return number

def check_answer(answer, case):
    """Return whether the answer passes, with a readable explanation."""
    expected = case["expected_number"]

    if expected is None:
        passed = answer is None
        return passed, (
            "Correctly returned null."
            if passed
            else "Expected null because the requested information is missing."
        )

    if answer is None:
        return False, "Returned null when a numeric answer was expected."

    actual = parse_number(answer)
    difference = abs(actual - expected)
    # The tiny 1e-9 addition avoids failures caused by floating-point representation near the boundary.
    passed = difference <= case["tolerance"] + 1e-9

    return passed, (
        f"Actual={actual}, expected={expected}, "
        f"tolerance={case['tolerance']}"
    )


def main():
    cases_file = PROJECT_FOLDER / "tests" / "cases.json"

    with cases_file.open(encoding="utf-8") as file:
        cases = json.load(file)

    records = load_records()
    results = []

    for case in cases:
        print(f"Running {case['id']}...", flush=True)

        row = {
            "id": case["id"],
            "record_index": case["record_index"],
            "question": case["question"],
            "expected_number": case["expected_number"],
            "tolerance": case["tolerance"],
            "answer": None,
            "evidence": None,
            "status": "ERROR",
            "details": "",
            "evidence_review": "pending",
        }

        try:
            index = case["record_index"]

            if not 0 <= index < len(records):
                raise ValueError(f"Invalid record index: {index}")

            context = build_context(records[index])

            # Only the report and question go to Ollama.
            response = ask_ollama(context, case["question"])

            row["answer"] = response["answer"]
            row["evidence"] = response["evidence"]

            passed, details = check_answer(response["answer"], case)

            row["status"] = "PASS" if passed else "FAIL"
            row["details"] = details

        except (URLError, TimeoutError, ValueError, KeyError) as error:
            row["details"] = f"{type(error).__name__}: {error}"

        results.append(row)
        print(f"  {row['status']}: {row['details']}", flush=True)

    save_results(results)


def save_results(results):
    output_folder = PROJECT_FOLDER / "data" / "generated"
    output_folder.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    filename = f"evaluation-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    output_file = output_folder / filename

    report = {
        "created_at": now.isoformat(),
        "model": "qwen3:4b",
        "results": results,
    }

    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    passed = sum(row["status"] == "PASS" for row in results)
    failed = sum(row["status"] == "FAIL" for row in results)
    errors = sum(row["status"] == "ERROR" for row in results)

    print(f"\nAnswer checks: {passed}/{len(results)} passed")
    print(f"Failures: {failed}; errors: {errors}")
    print("Evidence review: manual")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()