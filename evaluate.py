"""Evaluate the local financial-report Q&A program against fixed test cases.

Run from the terminal with: python3 evaluate.py

Flow: load tests/cases.json -> load reports -> ask Ollama each question ->
check its answer -> save a timestamped report under data/generated/.
The reusable report-loading, context-building, and model-call functions come
from answer_question.py. Importing this module does not run the evaluation;
the __main__ guard calls main only when this file is executed as a script.

Expected answers are used only for checking, never included in the prompt.
The evaluator does not train the model. Calculator calls are recorded per
case; --no-tools disables them for a comparison run. Numeric checks allow each case's
configured tolerance; missing-information cases expect JSON null. Evidence
is saved for manual review, and units are not automatically validated.
"""

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from answer_question import MODEL, load_records, build_context, ask_ollama


PROJECT_FOLDER = Path(__file__).resolve().parent

def parse_number(answer):
    """Convert a simply formatted model answer into a finite Python float.

    Args:
        answer: A string containing one number, optionally with a dollar sign,
            thousands separators, or a supported suffix (%, percent, million,
            or million dollars). For example, "65.6%" becomes 65.6 and
            "$199 million" becomes 199.0.

    Returns:
        The numeric value with formatting removed. This function does not
        convert scales or validate units: 65.6% stays 65.6, not 0.656, and
        199 million stays 199, not 199000000. Questions and expected answers
        must therefore use the same scale. Incorrect units can still pass.

    Raises:
        ValueError: If the answer is not a string, does not match the whole
            supported format, or produces a non-finite number. Explanations
            containing multiple numbers are rejected rather than guessed at.
    """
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
    """Compare one model answer with a case's expected value.

    Args:
        answer: The model's answer string, or None for JSON null.
        case: A test definition with expected_number and tolerance fields.
            A null expected_number means the model should decline to answer.

    Returns:
        A (passed, explanation) tuple. For a null expectation, only Python
        None passes; the string "null" does not. For a numeric expectation,
        the absolute difference must be at most tolerance plus 1e-9 to allow
        for floating-point rounding near the boundary. An unexpected None
        is a normal failed answer, not a parsing error.

    Raises:
        ValueError: If a non-null answer cannot be parsed by parse_number.
        KeyError: If a required test-definition field is missing.

    This checks the answer value only, not its evidence, units, or reasoning.
    """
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
    """Run each configured question and save a report of the answer checks.

    Read tests/cases.json and load the FinQA dataset once. For each case,
    select its record, build report context, and call ask_ollama with only
    that context and the question. Expected answers stay in this evaluator;
    they are not sent to the model. This runs inference, not model training.

    Store the returned answer and evidence, then assign a status:
        PASS: The answer satisfies check_answer's comparison rule.
        FAIL: The answer was checkable but did not satisfy that rule.
        ERROR: A caught request, timeout, value, or key error prevented checking.

    Errors caught inside the per-case try block are recorded so later cases
    can continue. Startup errors, malformed cases accessed before that block,
    and output-file errors are not caught here and stop the run.

    Print progress and call save_results after all cases. Evidence is stored
    for manual review; a PASS does not establish that the quotation supports
    the answer or that the system is reliable beyond these cases.

    Returns:
        None. Results are printed and written to disk by save_results.
    """
    parser = argparse.ArgumentParser(description="Evaluate Q&A answers and record calculator traces.")
    parser.add_argument("--no-tools", action="store_true", help="Run a direct-answer comparison")
    args = parser.parse_args()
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
            "tool_calls": [],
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
            response = ask_ollama(
                context, case["question"], use_tools=not args.no_tools,
                tool_trace=row["tool_calls"],
            )

            row["answer"] = response["answer"]
            row["evidence"] = response["evidence"]

            passed, details = check_answer(response["answer"], case)

            row["status"] = "PASS" if passed else "FAIL"
            row["details"] = details

        except (URLError, TimeoutError, ValueError, KeyError) as error:
            row["details"] = f"{type(error).__name__}: {error}"

        results.append(row)
        print(f"  {row['status']}: {row['details']}", flush=True)

    save_results(results, use_tools=not args.no_tools)


def save_results(results, *, use_tools=True):
    """Write evaluation results to a timestamped JSON file and print totals.

    Args:
        results: A list of per-case dictionaries produced by main, including
            questions, expectations, answers, evidence, tool calls, statuses,
            and details.
        use_tools: Whether calculator access was enabled for this run.

    Create data/generated if needed, then save an evaluation-<UTC time>.json
    report containing the UTC creation time, model label, and all case results.
    Print PASS, FAIL, and ERROR counts and the output path. Evidence review
    remains manual, regardless of the number of passing answer checks.

    The model label comes from answer_question.MODEL. tools_enabled records
    whether calculator access was allowed; each case stores actual tool calls.
    An empty trace means no calculator call occurred. Traces are preserved
    even when a later request fails. Answer PASS does not verify tool use.

    Returns:
        None. This function writes a file and prints the summary.

    Raises:
        OSError: If the output directory or report cannot be written.
    """
    output_folder = PROJECT_FOLDER / "data" / "generated"
    output_folder.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    filename = f"evaluation-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    output_file = output_folder / filename

    report = {
        "created_at": now.isoformat(),
        "model": MODEL,
        "tools_enabled": use_tools,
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