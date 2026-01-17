import json
import csv
import sys
import os

def main():
    if len(sys.argv) < 3:
        print("Usage: python jsonl_to_csv.py <input.jsonl> <output.csv>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        print(f"Skipping CSV conversion: {input_path} not found.")
        return

    print(f"Converting {input_path} -> {output_path} ...")

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8-sig", newline="") as fout: # utf-8-sig for Excel
        
        writer = csv.writer(fout)
        # Define columns we want
        headers = ["sample_id", "depth", "threshold", "node_prefix", "tp", "fp", "fn", "precision", "recall", "f1", "gt_positive", "predicted_labels", "candidates", "scores"]
        writer.writerow(headers)

        for line in fin:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                
                # Extract fields
                sample_id = data.get("sample_id", "")
                depth = data.get("depth", "")
                threshold = data.get("threshold", "")
                node_prefix = data.get("node_prefix", "")
                
                tp = data.get("tp", 0)
                fp = data.get("fp", 0)
                fn = data.get("fn", 0)
                
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                
                gt_pos = ", ".join(data.get("gt_positive", []))
                pred_labels = ", ".join(data.get("predicted_labels", []))
                cands = ", ".join(data.get("candidates", []))
                
                # Format scores nicely: tag=0.95, other=0.1
                scores_dict = data.get("scores", {})
                scores_str = ", ".join([f"{k}={v:.2f}" for k,v in scores_dict.items()])

                writer.writerow([
                    sample_id, depth, threshold, node_prefix, 
                    tp, fp, fn, 
                    f"{prec:.2f}", f"{rec:.2f}", f"{f1:.2f}",
                    gt_pos, pred_labels, cands, scores_str
                ])
            except Exception as e:
                print(f"Error parsing line: {e}")

    print("Done.")

if __name__ == "__main__":
    main()
