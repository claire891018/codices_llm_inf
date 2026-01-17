#!/bin/bash
set -euo pipefail

BASE_DIR=$(dirname "$0")

BACKEND="llama_cpp"
URLS="http://127.0.0.1:8081"
MODEL="Qwen3-235B"

CSV_PATH="$BASE_DIR/codices_thesaurus.csv"
PROMPT_DIR="$BASE_DIR/prompt_input"
PROMPT_NAME="VerB"

SPLITS=("train" "val" "test")

for SPLIT in "${SPLITS[@]}"; do
  DATA_FILE="$BASE_DIR/codices_data/${SPLIT}_split.json"
  OUT_DIR="$BASE_DIR/eval_output/${SPLIT}/${PROMPT_NAME}_llama_cpp"
  mkdir -p "$OUT_DIR"

  echo "=============================================="
  echo "Inference on split: $SPLIT"
  echo "Data: $DATA_FILE"
  echo "Out:  $OUT_DIR"
  echo "=============================================="

  python3 -u "$BASE_DIR/evaluate.py" \
    --backend "$BACKEND" \
    --base-url "$URLS" \
    --model "$MODEL" \
    --data "$DATA_FILE" \
    --csv "$CSV_PATH" \
    --out-dir "$OUT_DIR" \
    --batch-size 10 \
    --threshold 0.8 \
    --system-prompt-file "$PROMPT_DIR/$PROMPT_NAME"

  echo "----------------------------------------------"
  echo "Compute F1 for split: $SPLIT"
  echo "----------------------------------------------"

  python3 "$BASE_DIR/compute_f1_from_jsonl.py" \
    --inputs "$OUT_DIR/node_predictions.jsonl" \
    --out "$OUT_DIR/metrics.json" \
    --by-depth
done

echo "=============================================="
echo "Compute OVERALL F1 across train+val+test"
echo "=============================================="

OVERALL_OUT="$BASE_DIR/eval_output/overall/${PROMPT_NAME}_llama_cpp"
mkdir -p "$OVERALL_OUT"

python3 "$BASE_DIR/compute_f1_from_jsonl.py" \
  --inputs \
    "$BASE_DIR/eval_output/train/${PROMPT_NAME}_llama_cpp/node_predictions.jsonl" \
    "$BASE_DIR/eval_output/val/${PROMPT_NAME}_llama_cpp/node_predictions.jsonl" \
    "$BASE_DIR/eval_output/test/${PROMPT_NAME}_llama_cpp/node_predictions.jsonl" \
  --out "$OVERALL_OUT/metrics.json" \
  --by-depth \
  --per-input

echo "[DONE]"
