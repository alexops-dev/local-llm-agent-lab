# Local LLM Agent Lab

Learn AI engineering by building a local financial-report assistant with Python
and Ollama. Start with one question and a report excerpt, measure its answers,
extract structured fields, and then let the model request a Python calculator.

The aim is to understand and maintain each part of the application: what goes
into a prompt, what comes back, how to check it, and how Python controls tools.
The scripts use Python's standard library; no extra pip packages are required.

## Learning roadmap

| Stage | What we build | What we learn | Current scope |
|---|---|---|---|
| 1. Understand the baseline | Report Q&A | Trace model inputs and outputs; keep answer keys separate | Implemented |
| 2. Evaluate it | Fixed questions and saved results | Measure changes and inspect failures | Four development cases on record 15 |
| 3. Extract structured data | Typed financial fields and source quotations | Separate valid JSON, valid structure, and correct information | Parameterized metric; year 2013, record 15 |
| 4. Add a tool | A calculator the model can request | Validate requests, execute Python, and return tool results | Implemented with call traces and tests |
| 5. Add retrieval | Find relevant excerpts across reports | Select source material before answering | Planned |
| 6. Add reusable skills | Instructions the agent explicitly loads | Distinguish reusable instructions from executable tools | Planned |
| 7. Make it usable | API, operational logging, and broader checks | Operate and maintain the application | Planned |

Stages 1–4 have introductory implementations. Passing a small set of exercises
does not establish general reliability across reports.

## Setup

Install Python 3 and [Ollama](https://ollama.com/download), then open the Ollama
app. This project uses the local model `qwen3:4b` and the API at
`http://localhost:11434/api/chat`. No cloud API key is needed for this setup.
See the [Ollama quickstart](https://docs.ollama.com/quickstart).

Open a terminal in this repository. Run all commands below from the repository
root, where `answer_question.py` is located.

Check Python and Ollama, download the model if needed, and confirm the server:

```bash
python3 --version
ollama --version
ollama pull qwen3:4b
ollama list
curl -f http://localhost:11434/api/tags
```

If the API is unavailable, open Ollama. For a terminal-only installation, run
`ollama serve` in another terminal if the server is not already running.
The initial model download needs internet access; the report questions run
against the downloaded local model.

## The FinQA dataset

[FinQA](https://github.com/czyssrs/FinQA) accompanies the EMNLP 2021 research paper
*FinQA: A Dataset of Numerical Reasoning over Financial Data*. It provides
financial-report excerpts, tables, questions, and annotated answers/calculations.
It is a workbook with an answer key for our exercises.

### Download the training split

```bash
mkdir -p data/raw
curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json \
  -o data/raw/finqa-train.json
```

The downloaded copy used in this lab contains 6,251 records and occupies about
78 MB. Repeating the command overwrites the same file; it does not create a
second dataset. The URL follows the upstream `main` branch. Record the upstream
commit and use that revision in the URL when exact dataset reproducibility matters.

The path means:

- `data/`: project data.
- `raw/`: original downloaded material, kept unchanged.
- `finqa-train.json`: a JSON list that Python reads into lists and dictionaries.

### What each record contains

| Field | Role in this lab | Sent to the model? |
|---|---|---|
| `pre_text` | Report paragraphs before the table | Yes |
| `table` | Table rows, headers, years, and values | Yes |
| `post_text` | Report paragraphs after the table | Yes |
| `qa.question` | The default question | Yes, unless replaced with a custom question |
| `qa.answer` | The dataset's expected answer | No; printed afterward for the original question |
| `qa.exe_ans`, `qa.program`, `qa.steps`, `qa.gold_inds` | Calculation/evidence annotations | No |
| Retrieved/annotated evidence fields | Additional dataset material | No |

Python selects the record. The model receives only that record's rendered
report and the chosen question; it does not search the whole JSON file.

The filename says `train` because this is the authors' training split.
**Our scripts do not train or fine-tune the model.** They run inference and
check outputs. Repeated questions do not update model weights. Conversation
messages are retained only within one tool loop; later questions start fresh.

### Inspect a record yourself

```bash
python3 - <<'PYCODE'
from answer_question import load_records, build_context
records = load_records()
record = records[15]
print("Records:", len(records))
print(build_context(record))
print("Question:", record["qa"]["question"])
print("Answer key:", record["qa"]["answer"])
PYCODE
```

Indexes start at zero, so index `15` selects the sixteenth record. The current
exercises use that record's 2013 reorganization table, in millions:

| Item | Amount |
|---|---:|
| Labor-related deemed claim | 1,733 |
| Professional fees | 199 |
| Other | 170 |
| Total reorganization items, net | 2,640 |

This is a selection of rows, not the complete table. For example,
`1733 / 2640 * 100` is approximately `65.6%`.

Our inspected record 0 has ambiguous question wording and inconsistent answer
annotations. Do not treat its stored answer `380` as a trusted introductory
target. Check source text and answer annotations separately when adding cases.

## Project structure

```text
local-llm-agent-lab/
├── answer_question.py          # Report loading, context, Q&A, and tool loop
├── evaluate.py                 # Live model evaluation and saved reports
├── extract_fields.py           # Structured financial extraction and checks
├── calculator.py               # Calculator schema, validation, and execution
├── tests/
│   ├── cases.json              # Fixed questions and expected answers
│   └── test_calculator_agent.py # Offline calculator/conversation tests
├── data/
│   ├── raw/finqa-train.json     # Downloaded report dataset
│   └── generated/              # Timestamped evaluation reports
├── .gitignore
└── README.md
```

## Stage 1: understand the Q&A baseline

**Goal:** answer one question from one report excerpt and display supporting
evidence. Learn what the model sees and how Python parses its response.

`load_records()` reads the dataset. `build_context(record)` renders only the
report text and table. `ask_ollama(context, question)` calls the model and
returns its answer and evidence. `main()` handles CLI arguments and printing.
Importing the module does not run the CLI.

The current script enables tools by default because Stage 4 is implemented.
Use `--no-tools` to exercise direct Q&A:

```bash
python3 answer_question.py 15 --no-tools
```

Use a custom question about the same report:

```bash
python3 answer_question.py 15 --no-tools --question "What were professional fees in 2013, in millions?"
python3 answer_question.py 15 --no-tools --question "What were professional fees in 2012?"
```

The first custom question should identify 199 million. The second should return
JSON `null` because the excerpt does not supply that 2012 figure. Python prints
JSON `null` as `None`; it does not mean zero. The string `"null"` is different.

For the dataset's original question, the CLI prints the dataset expected answer
after the model response. For custom questions it does not display that answer
key, since it belongs to a different question.

**Lesson:** inspect input, answer, and evidence independently. A correct-looking
number is insufficient if its year, units, or evidence are wrong.

## Stage 2: evaluate with repeatable cases

**Goal:** run the same questions after a code or prompt change and inspect
which behaviors improved or broke.

`tests/cases.json` defines each case's ID, record index, question, expected
number, and tolerance. `evaluate.py` loads the dataset once, asks each question,
checks its answer, and writes a timestamped report to `data/generated/`.
Expected answers stay in Python; they are never included in the model prompt.

Run the direct-answer baseline or the current calculator-enabled workflow:

```bash
python3 evaluate.py --no-tools
python3 evaluate.py
```

| Case | Expected behavior |
|---|---|
| `labor_percentage` | Approximately 65.6% from 1733 / 2640 × 100 |
| `professional_fees` | 199, expressed in millions |
| `fees_percentage` | Approximately 7.5% from 199 / 2640 × 100 |
| `missing_year` | Actual JSON null for the unavailable 2012 value |

The evaluator parses simple numeric answer strings and compares the absolute
difference with the case's tolerance. A small floating-point allowance is added
at the comparison boundary. A null expectation passes only for Python `None`.

| Status | Meaning |
|---|---|
| PASS | The answer satisfies the configured value check |
| FAIL | The answer was checkable but did not satisfy that check |
| ERROR | A caught request, parsing, or value error prevented checking |

Caught per-case errors are recorded so later cases can continue. Startup errors,
malformed case fields accessed outside the try block, or report-writing errors
can still stop the run.

Reports include the model label, UTC creation time, `tools_enabled`, and each
case's answer, evidence, status, details, and actual tool calls. Keep reports
from comparison runs and inspect their cases, not just the overall score.
The modes use different workflow instructions and model settings, so this is a
practical workflow comparison, not a controlled measurement of calculator impact alone.

**Lesson:** evaluation makes behavior observable. Numeric PASS does not verify
units, evidence meaning, correct operands, or tool use. The current parser can
accept a numerically correct answer with wrong units. `evidence_review` remains
`pending` because review is manual. These four development cases are not a
held-out benchmark or a general accuracy claim.

## Stage 3: extract structured financial fields

**Goal:** return explicit fields instead of one answer string, and distinguish
valid JSON, a valid structure, and correct extracted information.

`extract_fields.py` reuses report loading and context rendering. It sends a
JSON Schema through Ollama's `format` field, then validates the returned Python
types, expected values, and whether evidence quotations occur in the input.
This exercise calls Ollama directly and does not use the calculator.

```bash
python3 extract_fields.py
```

The current `main()` selects record 15 and these settings:

```python
metric = "other"
expected_amount = 170
```

To repeat the original exercise, change those two lines together:

```python
metric = "professional fees"
expected_amount = 199
```

The requested metric goes into the prompt and a request-specific schema copy.
The expected amount goes only to `check_extraction()`, never to the model.
The year 2013 and expected scale `millions` are still fixed in this exercise;
changing only the metric does not generalize it to other years or records.

The response contains `metric`, `year`, `amount`, `currency`, `scale`, and an
`evidence` object with `row`, `year_header`, `scale_text`, and `currency_text`.
For example, the normalized scale is `"millions"`, while its exact source
quotation can be `"( in millions )"`. The amount stays in the source scale:
199 million is represented as amount 199 and scale `millions`.

If the excerpt does not establish a currency, both currency and currency_text
should be null. A dollar sign alone does not identify USD. The consistency
check does not independently establish whether a currency decision is correct.

**Lesson:** schema-constrained output helps with structure, not factual truth.
Quote-presence checks do not prove that the quotations support the fields.
The metric is constrained to the requested label, so that field's PASS checks
label compliance, not independent metric discovery. Review evidence meaning,
source selection, and currency manually.

## Stage 4: add a calculator tool

**Goal:** let the model request an action while Python controls validation and
execution, then inspect the request and result instead of trusting an answer alone.

`calculator.py` defines the tool description, its argument schema,
`calculate()`, and the allowlisted dispatcher `execute_tool_call()`.

| Operation | Python calculation |
|---|---|
| `add` | left + right |
| `subtract` | left - right |
| `multiply` | left × right |
| `divide` | left / right |
| `percentage` | (left / right) × 100 |

The tool loop in `ask_ollama()` follows this sequence:

1. Send report, question, and calculator description to Ollama.
2. Receive native tool calls selected by the model.
3. Validate each call's function name, exact arguments, and numeric operands.
4. Execute the allowed Python calculation.
5. Append the tool result to the conversation and let the model continue.
6. Request the final answer/evidence JSON using a schema, without tools.

For example, the model can request:

```json
{
  "name": "calculate",
  "arguments": {
    "operation": "percentage",
    "left": 199,
    "right": 2640
  }
}
```

Python returns approximately 7.5378788; the model can report 7.5% when one decimal
place is requested. The model chooses the operands and operation; Python does
the arithmetic. Unknown functions, invalid arguments, nonfinite numbers, and
division by zero are rejected. No expressions or generated code are executed.

Tool errors are recorded and sent back for correction. At most eight calls and
eight selection rounds are allowed. The conversation is local to one question,
not model training or persistent memory.

```bash
python3 answer_question.py 15
python3 answer_question.py 15 --question "What percentage of total reorganization items net consisted of professional fees? Round to one decimal place."
python3 answer_question.py 15 --no-tools
python3 evaluate.py
```

Inspect `TOOL CALLS` in the CLI or `tool_calls` in the saved evaluation report.
Entries contain name, arguments, result, and error. The model can skip a tool;
an empty trace means no calculator execution occurred, even if the answer is
correct. `tools_enabled` records availability, not actual use.

Current Q&A settings use an 8192-token context window, Qwen3 thinking with
temperature 0.6 for tool selection, and no thinking with temperature 0 for final
JSON formatting. These settings do not guarantee repeatability. The separate
extraction script has its own request settings.

**Lesson:** a tool result makes execution inspectable, but does not prove that
the model selected correct report values, matched units, or faithfully used
the result. Check the trace and supporting evidence together.

## Offline tests versus live evaluation

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

`tests/test_calculator_agent.py` uses mocked HTTP responses, so it runs without
Ollama or the downloaded dataset. It tests arithmetic, rejected inputs,
conversation messages, error recovery, multiple calls, and loop limits.
These tests check Python behavior; they do not measure real model quality.
`-B` prevents this test run from writing Python bytecode cache files.

| Command | Purpose | Needs Ollama? | Needs FinQA? |
|---|---|---|---|
| `python3 answer_question.py 15 --no-tools` | Direct report Q&A | Yes | Yes |
| `python3 evaluate.py --no-tools` | Evaluate direct Q&A | Yes | Yes |
| `python3 extract_fields.py` | Extract structured fields | Yes | Yes |
| `python3 answer_question.py 15` | Q&A with calculator access | Yes | Yes |
| `python3 evaluate.py` | Evaluate Q&A and save tool traces | Yes | Yes |
| `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` | Test Python/tool handling | No | No |

## Data, results, and Git

Keep original data separate from code and generated evaluation reports.
The current `.gitignore` ignores Python caches, local environment files, and
`data/generated/`. Its `/data/raw/` rule is currently commented out, so the raw
dataset is not excluded by that rule. To exclude downloads, enable:

```gitignore
/data/raw/
```

An ignore rule affects untracked files. If Git already tracks a file, adding
an ignore rule does not remove it from the index. To stop tracking a cache
while keeping it locally, for example:

```bash
git rm --cached -- __pycache__/answer_question.cpython-314.pyc
```

Use that command only if the cache is still tracked. It was already untracked
in this lab. Commit the removal and ignore rules to preserve the change.

The download command lets you restore the original public dataset later.
Your own code, edited data, and evaluation history need their own commits or
backups if you want to recover them. Downloading FinQA does not back those up.

## Suggested learning sequence

1. Inspect record 15 and independently check its table values.
2. Run direct Q&A and explain exactly what the model receives.
3. Run evaluation and review each answer, year, unit, and quotation.
4. Run extraction for `other` and `professional fees`; inspect field types.
5. Run calculator-enabled Q&A and follow the operands through the tool trace.
6. Run offline tests before changing calculator or conversation code.
7. Add carefully checked cases from other reports before starting retrieval.

Retrieval, reusable skills, and a user-facing service are the next planned
stages; the current scripts do not implement them yet.
