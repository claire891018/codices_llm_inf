
# Codices Legal Evaluation Package

This package contains the code, data, and prompts used for the analysis of legal text classification using LLMs (specifically optimized for `gemma2:27b` via Ollama).

## Contents
- `evaluate.py`: The main inference script.
- `run_demo.sh`: A script to run a quick test (5 samples).
- `prompt_input/`: Directory containing different System Prompts (VerA, VerB, etc.).
- `codices_data/`: Contains the test dataset (`test_split.json`).
- `codices_thesaurus.csv`: The hierarchical label structure.

## Prerequisites
1. **Python 3**: Ensure you have Python installed with necessary libraries:
   - `pandas`
   - `tqdm`
   - `requests`
   (Install via: `pip install pandas tqdm requests`)
2. **Ollama**: You need an Ollama instance running locally or accessible via network.
   - Default URL: `http://localhost:11434`
3. **Model**: You must pull the model used in the script (default: `gemma2:27b`).
   - Run: `ollama pull gemma2:27b`

## How to Run
1. Open a terminal in this directory.
2. Edit `run_demo.sh` if you need to change the `MODEL` name or `URLS`.
3. Make the script executable:
   ```bash
   chmod +x run_demo.sh
   ```
4. Run the demo:
   ```bash
   ./run_demo.sh
   ```
   
## Output
Results will be saved in the `eval_output/` directory, including:
- `node_predictions.jsonl`: Raw JSON logs of predictions.
- `node_predictions.csv`: A readable CSV summary.
- `report.json`: Aggregate metrics (F1, Precision, Recall).
