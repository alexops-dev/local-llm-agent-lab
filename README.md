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
Ollama must interpret the question, identify the relevant information in that excerpt, and return 380 with supporting evidence.

The JSON also contains a separate answer field, but script keeps it out of Ollama’s input. Python reads it afterward to display the expected answer.

One small distinction: Python selects the record; Ollama reads the selected excerpt. Ollama isn’t searching the entire JSON file or choosing which record to use.