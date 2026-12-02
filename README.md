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