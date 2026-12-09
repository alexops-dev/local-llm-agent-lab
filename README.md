# local-llm-agent-lab
Build and evaluate local LLM agents, reusable skills, and document extraction workflows with Python and Ollama.

Download the public train data:

mkdir -p data/raw
curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json \
  -o data/raw/finqa-train.json

Used in the training commt:

mkdir -p data/raw
curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json \
  -o data/raw/finqa-train.json

This will download a collection of financial questions and answers, together with excerpts from company reports. 
 t’s practice material for the AI system to build.

Each example includes:
Part	What it contains
Report text	Paragraphs taken from a financial report
Table	Financial figures, labels, and years
Question	A question about that report
Expected answer	The answer used to check your system
Calculation and evidence	Annotations explaining how the answer was obtained

For record 0 (the first record), script sends Ollama:
- The report text and table.
- The question: “What is the interest expense in 2009?”
Record 0 has ambiguous wording and inconsistent answer annotations; do not
use 380 as a trusted introductory target. Use record 15 for the current exercises.

The JSON also contains a separate answer field, but script keeps it out of Ollama’s input. Python reads it afterward to display the expected answer.

One small distinction: Python selects the record; Ollama reads the selected excerpt. Ollama isn’t searching the entire JSON file or choosing which record to use.


#########
| Stage | What is done | Lesson learned |
|---|---|---|
| 1. Understand the baseline | Your current Q&A script | Exactly what the model receives and returns |
| 2. Evaluate it | A repeatable set of questions and results | How you know whether a change improved quality |
| 3. Extract structured data | Revenue, year, currency, and supporting evidence | How you validate model output before using it |
| 4. Add a tool | A calculator the model can request | How Python controls and executes tool calls |
| 5. Add retrieval | Find relevant excerpts across reports | How documents are selected before answering |
| 6. Add reusable skills | Instructions your agent explicitly loads | How instructions differ from executable tools |
| 7. Make it usable | An API, logs, error handling, and automated checks | How someone else can operate and maintain it |

# Find a value
python3 answer_question.py 15 --question "What were professional fees in 2013, in millions?"

# Calculate
python3 answer_question.py 15 --question "What percentage of total reorganization items net consisted of professional fees?"

# Recognize missing information
python3 answer_question.py 15 --question "What were professional fees in 2012?"

## Stage 4: calculator tool

Run `python3 answer_question.py 15` to see the model's actual calculator calls,
Python-computed results, and final answer. `calculator.py` defines the tool schema
and validates/executes only five arithmetic operations (add, subtract, multiply,
divide, percentage). No expressions or generated code are executed.

The flow is: report + question -> model tool request -> Python validation and
calculation -> tool result added to conversation -> model's structured answer.
The conversation is local to one ask_ollama call, not training or persistent memory.
Calls and rounds are bounded. Invalid calls are logged and returned as tool errors.
The model may skip the tool; inspect the trace to check what actually happened.

```bash
python3 answer_question.py 15
python3 answer_question.py 15 --no-tools
python3 evaluate.py
python3 evaluate.py --no-tools
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

Evaluation reports store tools_enabled plus each case's tool_calls (name,
arguments, result, error). Expected answers remain outside the model prompt.
The calculator checks arithmetic, not source selection, units, or final-answer
faithfulness. Review operands and evidence as well as answer PASS/FAIL.
Qwen3 thinking is enabled for tool selection (temperature 0.6) and disabled
for final JSON formatting (temperature 0). The context window is 8192 tokens
to retain the report and tool conversation. These settings do not guarantee repeatability. Final output uses a JSON schema.
The structured extraction exercise in extract_fields.py does not need a calculator.
