"""Check calculator validation and the tool conversation without calling Ollama.

Run: python3 -B -m unittest discover -s tests -p 'test_*.py' -v
These scripted responses test Python's behavior, not model intelligence.
"""

import io
import json
import unittest
from unittest.mock import patch

import answer_question as qa
from calculator import calculate, execute_tool_call


def tool_call(operation="percentage", left=1733, right=2640, name="calculate"):
    """Build the native Ollama tool-call shape for a test."""
    return {"function": {"name": name, "arguments": {
        "operation": operation, "left": left, "right": right,
    }}}


def response(message):
    """Wrap an assistant message as a mocked HTTP response."""
    return io.BytesIO(json.dumps({"message": message}).encode())


def final_response(answer="65.6%"):
    """Return a final JSON answer in Ollama's HTTP envelope."""
    return response({"role": "assistant", "content": json.dumps({
        "answer": answer, "evidence": "labor 1733; total 2640",
    })})


class CalculatorTests(unittest.TestCase):
    """Arithmetic must be correct and invalid requests must be rejected."""

    def test_operations(self):
        for operation, left, right, expected in [
            ("add", 3, 2, 5), ("subtract", 3, 2, 1),
            ("multiply", 3, 2, 6), ("divide", 3, 2, 1.5),
            ("percentage", 199, 2640, 199 / 2640 * 100),
        ]:
            with self.subTest(operation=operation):
                self.assertAlmostEqual(calculate(operation, left, right), expected)

    def test_invalid_operands_and_overflow(self):
        for args in [("divide", 1, 0), ("percentage", 1, 0),
                     ("add", True, 2), ("add", "3", 2),
                     ("add", float("nan"), 2), ("add", float("inf"), 2),
                     ("multiply", 1e308, 1e308), ("add", 10 ** 400, 2),
                     ("execute", 1, 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                calculate(*args)

    def test_dispatch_rejects_unknown_tool_and_extra_arguments(self):
        self.assertIsNotNone(execute_tool_call(tool_call(name="shell"))["error"])
        call = tool_call()
        call["function"]["arguments"]["code"] = "ignored"
        self.assertIsNotNone(execute_tool_call(call)["error"])
        self.assertIsNotNone(execute_tool_call(None)["error"])


class ConversationTests(unittest.TestCase):
    """The model proposes calls; Python runs them and sends back results."""

    def test_tool_result_is_sent_back_and_recorded(self):
        replies = [response({"role": "assistant", "content": "", "tool_calls": [tool_call()]}),
                   response({"role": "assistant", "content": "Ready"}), final_response()]
        with patch.object(qa, "urlopen", side_effect=replies) as opened:
            result = qa.ask_ollama("labor 1733; total 2640", "What percentage?")
        self.assertEqual(result["answer"], "65.6%")
        self.assertAlmostEqual(result["tool_calls"][0]["result"], 1733 / 2640 * 100)
        second = json.loads(opened.call_args_list[1].args[0].data)
        tool_message = second["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertAlmostEqual(json.loads(tool_message["content"])["result"], 1733 / 2640 * 100)
        final = json.loads(opened.call_args_list[-1].args[0].data)
        self.assertNotIn("tools", final)
        self.assertEqual(final["format"], qa.FINAL_SCHEMA)

    def test_invalid_call_can_be_corrected(self):
        replies = [response({"role": "assistant", "tool_calls": [tool_call("divide", 1, 0)]}),
                   response({"role": "assistant", "tool_calls": [tool_call()]}),
                   response({"role": "assistant", "content": "Ready"}), final_response()]
        with patch.object(qa, "urlopen", side_effect=replies):
            result = qa.ask_ollama("report", "question")
        self.assertIn("zero", result["tool_calls"][0]["error"])
        self.assertIsNone(result["tool_calls"][1]["error"])

    def test_multiple_calls_in_one_message(self):
        calls = [tool_call("divide", 1733, 2640), tool_call()]
        replies = [response({"role": "assistant", "tool_calls": calls}),
                   response({"role": "assistant", "content": "Ready"}), final_response()]
        with patch.object(qa, "urlopen", side_effect=replies):
            result = qa.ask_ollama("report", "question")
        self.assertEqual(len(result["tool_calls"]), 2)

    def test_direct_lookup_does_not_invent_a_tool_trace(self):
        replies = [response({"role": "assistant", "content": "199"}), final_response("199")]
        with patch.object(qa, "urlopen", side_effect=replies):
            result = qa.ask_ollama("fees 199", "What were fees?")
        self.assertEqual(result["tool_calls"], [])

    def test_baseline_never_advertises_tools(self):
        with patch.object(qa, "urlopen", return_value=final_response()) as opened:
            result = qa.ask_ollama("report", "question", use_tools=False)
        self.assertEqual(opened.call_count, 1)
        self.assertNotIn("tools", json.loads(opened.call_args.args[0].data))
        self.assertEqual(result["tool_calls"], [])

    def test_call_limit_preserves_partial_trace(self):
        repeated = [response({"role": "assistant", "tool_calls": [tool_call()]})
                    for _ in range(qa.MAX_TOOL_CALLS)]
        trace = []
        with patch.object(qa, "urlopen", side_effect=repeated), self.assertRaises(ValueError):
            qa.ask_ollama("report", "question", tool_trace=trace)
        self.assertEqual(len(trace), qa.MAX_TOOL_CALLS)

    def test_oversized_batch_is_not_executed(self):
        reply = response({"role": "assistant", "tool_calls": [tool_call()] * 9})
        trace = []
        with patch.object(qa, "urlopen", return_value=reply), self.assertRaises(ValueError):
            qa.ask_ollama("report", "question", tool_trace=trace)
        self.assertEqual(trace, [])


if __name__ == "__main__":
    unittest.main()
