# Stage 2 Semantic Search Instructions

## What This Script Does

`stage2_semantic_search.py` builds and searches an index of your exported ChatGPT conversations stored in `AllChatFiles/`.

It supports two backends:
- `sentence-transformers` semantic embeddings when the Python environment supports them
- TF-IDF fallback search when the transformer stack is unavailable

## Project Setup

Open Terminal and run:

```bash
cd /Users/johnbruyere/Desktop/ChatGPTChats
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build The Search Index

Run this once before searching:

```bash
python -u stage2_semantic_search.py --mode build
```

What it does:
- scans `AllChatFiles/conversations-*.json`
- extracts text from each conversation
- builds a search index
- writes output files such as `titles.json`, `search_index_metadata.json`, and either semantic embeddings or TF-IDF files

## Run Searches

Single query:

```bash
python -u stage2_semantic_search.py --mode query "attachment and communication with Caro"
```

Interactive mode:

```bash
python -u stage2_semantic_search.py --mode query
```

Example searches:

```text
Caro WhatsApp conversation
attachment conflict
romantic communication
messages about distance
```

## Recommended Shortcut

You can also use the helper script:

```bash
./run_stage2.sh build
./run_stage2.sh query "attachment and communication with Caro"
./run_stage2.sh interactive
```

## Common Notes

- Your exported conversation files must be in `AllChatFiles/`
- If semantic embeddings cannot load, the script will automatically fall back to TF-IDF search
- To leave the virtual environment, run:

```bash
deactivate
```

## Quick Start

```bash
cd /Users/johnbruyere/Desktop/ChatGPTChats
source .venv/bin/activate
python -u stage2_semantic_search.py --mode build
python -u stage2_semantic_search.py --mode query "Caro WhatsApp conversation"
```
