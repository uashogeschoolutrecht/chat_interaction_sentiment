# Chatbot Conversation Analysis

This tool analyzes chatbot conversation logs (CSV format) using a local LLM (via Ollama) to classify sentiment and success.

Made by Fabian Kok from the Data Science Pool of the Hogeschool Utrecht for researcher Rhied Al-Othmani of the Hogeschool Utrecht.

**Contact**:
Fabian Kok (fabian.kok@hu.nl) -- for technical questions of the code

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure you have Ollama installed and the model pulled:
    ```bash
    ollama pull gemma2:27b
    ```

## Run script

```bash
python analysis.py /path/to/csv/folder --output ./my_results
```

As the analysis can take quite a lot of time -- on an A10 GPU it took 21 hours for an excel file of 23K rows -- you might want to use nohup for running the code.