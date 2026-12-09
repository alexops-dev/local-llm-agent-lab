"""A small calculator that Python executes when the model requests a tool call.

The schema tells Ollama how to request a calculation. It does not execute
anything. calculate() independently validates arguments and performs only
allowlisted operations; no model-generated Python or expressions are run.
"""

import math


CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Perform arithmetic on two numbers from the report or previous tool results. "
            "percentage returns left / right * 100. Use matching units for ratios."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide", "percentage"],
                },
                "left": {"type": "number", "description": "First operand or numerator"},
                "right": {"type": "number", "description": "Second operand or denominator"},
            },
            "required": ["operation", "left", "right"],
            "additionalProperties": False,
        },
    },
}


def calculate(operation, left, right):
    """Return a finite numeric result for one allowed operation.

    Args:
        operation: add, subtract, multiply, divide, or percentage.
        left: First numeric operand (numerator for divide/percentage).
        right: Second numeric operand (denominator for divide/percentage).

    Returns:
        An unrounded float. percentage(1733, 2640) returns approximately
        65.6439; the answer can round this to the requested precision.

    Raises:
        ValueError: For unknown operations, nonnumeric/boolean/nonfinite
            operands, division by zero, or an overflowing result.

    This checks arithmetic inputs, not whether the model chose the correct
    report values, year, formula, or units. Those still require evaluation.
    """
    if operation not in ("add", "subtract", "multiply", "divide", "percentage"):
        raise ValueError(f"Unsupported operation: {operation!r}")
    operands = []
    for name, value in (("left", left), ("right", right)):
        if type(value) not in (int, float):
            raise ValueError(f"{name} must be a number, not text or a boolean.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} is too large.") from error
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        operands.append(value)
    left, right = operands
    if operation in ("divide", "percentage") and right == 0:
        raise ValueError("Cannot divide by zero.")
    if operation == "add":
        result = left + right
    elif operation == "subtract":
        result = left - right
    elif operation == "multiply":
        result = left * right
    elif operation == "divide":
        result = left / right
    else:
        result = (left / right) * 100
    if not math.isfinite(result):
        raise ValueError("Calculation result is not finite.")
    return result


def execute_tool_call(call):
    """Validate one native Ollama tool call and return a trace entry.

    Only the calculate function and exactly its three named arguments are
    accepted. Invalid requests become error entries that can be sent back
    to the model for correction. The caller records successes and errors.
    Unknown names never trigger dynamic imports, shell commands, or eval.
    """
    entry = {"name": None, "arguments": None, "result": None, "error": None}
    try:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("Tool call must contain a function object.")
        function = call["function"]
        entry["name"] = function.get("name")
        entry["arguments"] = function.get("arguments")
        if entry["name"] != "calculate":
            raise ValueError("Only the calculate tool is allowed.")
        arguments = entry["arguments"]
        if not isinstance(arguments, dict) or set(arguments) != {"operation", "left", "right"}:
            raise ValueError("Expected exactly operation, left, and right arguments.")
        entry["result"] = calculate(**arguments)
    except ValueError as error:
        entry["error"] = str(error)
    return entry
