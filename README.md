# Chatbot Conversation Analysis

This tool analyzes chatbot conversation logs (CSV format) using local Ollama models only.

It now supports experiment runs with:
- multiple models
- multiple iterations per model
- concurrent workers per Ollama call
- checkpointing and resume
- per-run CSV outputs and combined Excel summaries

Made by Fabian Kok from the Data Science Pool of the Hogeschool Utrecht for researcher Rhied Al-Othmani of the Hogeschool Utrecht.

**Contact**:
Fabian Kok (fabian.kok@hu.nl) -- for technical questions of the code

## Setup

1. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2. Ensure Ollama is installed and the required local models are available:
    ```bash
  ollama pull gemma4:e4b
    ollama pull gpt-oss:20b
    ```

## Inputs

Set the data folder to:
- `researchdrive/Ruwe Data`

The script processes only these source files:
- `Cleaned_Gesprekken_Efa.csv`
- `Cleaned_Gesprekken_Robin.csv`

Files ending in `_classified.*` are ignored by design.

## Prompts

Prompt files are externalized in:
- `prompts/system_prompt_nl.txt`
- `prompts/examples_nl.txt`

The script stores a SHA256 hash of the combined prompt in the run metadata.

## Run script

Default benchmark run (2 models, 3 iterations, temperature 0.1):

```bash
python analysis.py "/home/fkok2/researchdrive/Ruwe Data" \
  --output ./output \
  --models gemma4:e4b gpt-oss:20b \
  --iterations 3 \
  --temperature 0.1 \
  --checkpoint-every 200 \
  --resume
```

### Concurrent workers

The `--workers` flag controls how many parallel Ollama calls are made per run.
This is useful for smaller models that fit comfortably in GPU memory.

**Model-specific recommendations (RTX 2080 Ti, 11 GB VRAM):**

| Model | Recommended workers | Notes |
|---|---|---|
| `gemma4:e4b` | `--workers 2` | Fits comfortably, benefits from concurrency |
| `gpt-oss:20b` | `--workers 1` | Uses most VRAM; do not increase on 11 GB |

Example with 2 workers for Gemma:

```bash
python analysis.py "/home/fkok2/researchdrive/Ruwe Data" \
  --output ./output \
  --models gemma4:e4b \
  --iterations 3 \
  --temperature 0.1 \
  --workers 2 \
  --checkpoint-every 200 \
  --resume
```

> **Note:** If deployed on a GPU with more VRAM (e.g. A10 24 GB), re-benchmark the worker count for larger models.

## nohup run (VM/server)

Gemma with 2 workers:

```bash
nohup python analysis.py "/home/fkok2/researchdrive/Ruwe Data" \
  --output ./output \
  --models gemma4:e4b \
  --iterations 3 \
  --temperature 0.1 \
  --workers 2 \
  --checkpoint-every 200 \
  --resume \
  > analysis_nohup.log 2>&1 &
```

Both models (Gemma with 2 workers, gpt-oss with 1):

```bash
nohup python analysis.py "/home/fkok2/researchdrive/Ruwe Data" \
  --output ./output \
  --models gemma4:e4b gpt-oss:20b \
  --iterations 3 \
  --temperature 0.1 \
  --workers 2 \
  --checkpoint-every 200 \
  --resume \
  > analysis_nohup.log 2>&1 &
```

Monitor:

```bash
tail -f analysis_nohup.log
```

## Outputs

Each run is written under:

`output/experiment_YYYYMMDD_HHMMSS/`

Per run:
- `model=<name>/iter=<n>/dataset=<name>/classifications.csv`
- `model=<name>/iter=<n>/dataset=<name>/summary.xlsx`
- `model=<name>/iter=<n>/dataset=<name>/checkpoint.json`

Combined:
- `combined/all_runs.csv`
- `combined/model_comparison.xlsx`
- `combined/model_stability.xlsx`
- `experiment_config.json`