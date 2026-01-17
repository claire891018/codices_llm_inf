import json
import argparse
from collections import defaultdict
from pathlib import Path

def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def compute_counts(records):
    tp = fp = fn = 0
    for r in records:
        pred = set(r.get("predicted_positive", []))
        gt = set(r.get("gt_positive", []))
        tp += len(pred & gt)
        fp += len(pred - gt)
        fn += len(gt - pred)
    return tp, fp, fn

def f1_from_counts(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def metrics_from_records(records, by_depth=False):
    tp, fp, fn = compute_counts(records)
    p, r, f1 = f1_from_counts(tp, fp, fn)
    out = {
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(p, 6),
        "recall": round(r, 6),
        "f1": round(f1, 6),
        "num_records": len(records),
    }

    if by_depth:
        buckets = defaultdict(list)
        for rec in records:
            d = rec.get("depth")
            buckets[d].append(rec)

        bd = {}
        for d, rs in buckets.items():
            tpd, fpd, fnd = compute_counts(rs)
            pd, rd, f1d = f1_from_counts(tpd, fpd, fnd)
            bd[str(d)] = {
                "TP": tpd, "FP": fpd, "FN": fnd,
                "precision": round(pd, 6),
                "recall": round(rd, 6),
                "f1": round(f1d, 6),
                "num_records": len(rs),
            }
        out["by_depth"] = bd

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="one or more node_predictions.jsonl paths (e.g. train/.. val/.. test/..)")
    ap.add_argument("--out", required=True, help="output metrics.json (overall across all inputs)")
    ap.add_argument("--by-depth", action="store_true", help="also compute by-depth metrics")
    ap.add_argument("--per-input", action="store_true",
                    help="also write per-input metrics next to each input (metrics.json)")
    args = ap.parse_args()

    # Load and merge
    all_records = []
    for p in args.inputs:
        all_records.extend(list(iter_jsonl(p)))

    overall = metrics_from_records(all_records, by_depth=args.by_depth)

    # Add a tiny provenance section
    overall["inputs"] = [str(Path(p)) for p in args.inputs]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    print(f"[OK] Overall metrics written to {out_path}")

    if args.per_input:
        for p in args.inputs:
            recs = list(iter_jsonl(p))
            m = metrics_from_records(recs, by_depth=args.by_depth)
            m["input"] = str(Path(p))
            per_out = Path(p).parent / "metrics.json"
            with open(per_out, "w", encoding="utf-8") as f:
                json.dump(m, f, indent=2, ensure_ascii=False)
            print(f"[OK] Per-input metrics written to {per_out}")

if __name__ == "__main__":
    main()
