#!/bin/bash

# Configuration
# Point to your Ollama instance
URLS="http://localhost:11434"
# Ensure you have pulled this model: `ollama pull gemma2:27b` (or whichever model you want)
MODEL="gemma3:27b" 

# Relative Paths (Do not change unless you move files)
BASE_DIR=$(dirname "$0")
OUTPUT_BASE="$BASE_DIR/eval_output"
CSV_PATH="$BASE_DIR/codices_thesaurus.csv"
DATA_FILE="$BASE_DIR/codices_data/test_split.json"
PROMPT_DIR="$BASE_DIR/prompt_input"

# Prompt to use (Filename inside 0108_prompt_test)
PROMPT_NAME="VerA"

mkdir -p "$OUTPUT_BASE"

echo "========================================================"
echo "Starting Demo Evaluation"
echo "Model: $MODEL"
echo "Prompt: $PROMPT_NAME"
echo "========================================================"

PROMPT_FILE="$PROMPT_DIR/$PROMPT_NAME"
OUT_DIR="$OUTPUT_BASE/$PROMPT_NAME"
mkdir -p "$OUT_DIR"

# Run Evaluation (Python)
# We limit max-samples to 5 for a quick test. Remove '--max-samples 5' to run full set.
python3 -u "$BASE_DIR/evaluate.py" \
    --data "$DATA_FILE" \
    --csv "$CSV_PATH" \
    --model "$MODEL" \
    --base-url "$URLS" \
    --out-dir "$OUT_DIR" \
    --batch-size 10 \
    --threshold 0.8 \
    --print-ollama \
    --system-prompt-file "$PROMPT_FILE" \
    --max-samples 5

echo "--------------------------------------------------------"
echo "Evaluation complete."
echo "Results saved to: $OUT_DIR"

# Convert to CSV for easy viewing
if [ -f "$OUT_DIR/node_predictions.jsonl" ]; then
    echo "Converting predictions to CSV..."
    python3 "$BASE_DIR/jsonl_to_csv.py" "$OUT_DIR/node_predictions.jsonl" "$OUT_DIR/node_predictions.csv"
    echo "CSV created at: $OUT_DIR/node_predictions.csv"
fi
