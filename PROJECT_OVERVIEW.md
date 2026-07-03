# Chat Interaction Sentiment - Project Overview

## 1) PRD Summary

This project classifies chatbot conversations from CSV logs using local LLMs via Ollama.

Primary objective:
- Run a reproducible benchmark across 2 local models and 3 iterations per model.
- Compare model behavior and estimate stability across repeated runs.
- Keep the original analysis concept (conversation reconstruction + LLM classification), while improving reliability and operational robustness.

Scope agreed for this iteration:
- Input source directory: `researchdrive/Ruwe Data`.
- Only process these source files:
  - `Cleaned_Gesprekken_Efa.csv`
  - `Cleaned_Gesprekken_Robin.csv`
- Exclude classified outputs (`*_classified.*`).
- Local-only inference (no cloud APIs), Dutch prompting, low temperature (0.1).
- Outputs in CSV plus Excel summaries.

## 2) Technical Setup (Implemented)

Core script:
- `analysis.py` (experiment runner)

Prompt configuration:
- `prompts/system_prompt_nl.txt`
- `prompts/examples_nl.txt`
- Prompt hash is written to run metadata for reproducibility.

Execution pattern:
- Models x Iterations x Datasets matrix.
- Current default model set:
  - `gemma4:e4b`
  - `gpt-oss:20b`
- Default iterations: `3`
- Default temperature: `0.1`

Pipeline flow:
1. Discover only approved source files.
2. Reconstruct conversation text per `conversation_id`.
3. Classify each conversation with Ollama chat.
4. Parse JSON output (with fallback parsing for robustness).
5. Persist per-run CSV and run summary Excel.
6. Build combined outputs:
   - all-runs CSV
   - model comparison Excel
   - model stability Excel

Reliability features:
- Checkpointing every N records (`--checkpoint-every`).
- Resume mode (`--resume`) to skip already processed conversation IDs.
- Retry behavior for transient model failures.

Output structure:
- `output/experiment_YYYYMMDD_HHMMSS/`
  - `model=<name>/iter=<n>/dataset=<name>/classifications.csv`
  - `model=<name>/iter=<n>/dataset=<name>/summary.xlsx`
  - `model=<name>/iter=<n>/dataset=<name>/checkpoint.json`
  - `combined/all_runs.csv`
  - `combined/model_comparison.xlsx`
  - `combined/model_stability.xlsx`
  - `experiment_config.json`

## 3) Most Significant Decisions Made

1. Local-only execution
- Ollama is mandatory for inference to satisfy data/privacy constraints.

2. Prompt externalization
- Prompt moved out of code into separate files to support long, versionable Dutch prompts with examples.

3. Experimental design
- Fixed matrix: 2 models, 3 iterations each, identical prompt per iteration for stability measurement.

4. Input strictness
- Only the two agreed source files are ingested; prior classified files are excluded.

5. Output and auditability
- Per-run CSV + Excel summaries, plus combined comparison/stability workbooks.
- No raw model response persistence by default.

6. Runtime optimization decision
- `gemma4:31b` was benchmarked as too slow for practical full runs on the current machine.
- Default switched to `gemma4:e4b` for a major speed improvement while keeping model diversity with `gpt-oss:20b`.

## 4) Current Operational Notes

- Ollama and required models are installed locally.
- A real sample run completed successfully with actual model inference.
- Full-run duration is still substantial; model choice and hardware remain the largest runtime drivers.

## 5) Recommended Run Command (Current Default)

```bash
python analysis.py "/home/fkok2/researchdrive/Ruwe Data" \
  --output ./output \
  --models gemma4:e4b gpt-oss:20b \
  --iterations 3 \
  --temperature 0.1 \
  --checkpoint-every 200 \
  --resume
```
