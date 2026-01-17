#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hierarchical label evaluation with Ollama (with detailed terminal progress).

Input:
- dataset JSON: list[{"text": str, "labels": list[str], ...}]
- thesaurus CSV: columns include "code" (hierarchy like 5.3.1) and "label" (name)

Core logic:
1) Build a label tree from CSV (children by dot-hierarchy).
2) For each sample, query Ollama level-by-level:
   - At each node (prefix), ask among its direct children which labels apply.
   - Descend ONLY along *ground-truth* branches (as requested).
3) Ollama must respond with JSON mapping { "<label_code>": <confidence 0..1>, ... }
4) Scoring per candidate label (binary decision with threshold t):
   - If label is in ground-truth at this depth and score >= t => correct
   - If label is NOT in ground-truth at this depth and score <  t => correct
   - Else => incorrect
5) Report per-depth accuracy (separately).

Progress display requirements implemented:
- Terminal shows: current sample, which node/question, elapsed time, and running per-depth accuracy
  (numerator/denominator) after EVERY node query.
- Every time we descend to a deeper ground-truth label, we print it.
- Optional printing of raw Ollama replies: --print-ollama

Example:
  python hier_ollama_eval.py \
      --data /mnt/data/val_split.json \
      --csv  /mnt/data/systematic_thesaurus.csv \
      --model llama3.1 \
      --threshold 0.55 \
      --batch-size 30 \
      --out-dir out_eval \
      --cache out_eval/ollama_cache.json \
      --print-ollama

Ollama endpoint defaults to http://localhost:11434
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import hashlib
from typing import Dict, List, Tuple, Optional, Any
import concurrent.futures
import threading
import textwrap as _tw

import pandas as pd
import requests
from tqdm import tqdm


# -----------------------------
# Utilities
# -----------------------------

def _num_key(code: str) -> Tuple[int, ...]:
    """Sort codes numerically by segments: '5.3.10' > '5.3.2'."""
    try:
        return tuple(int(x) for x in code.split(".") if x != "")
    except Exception:
        return tuple(int(x) if x.isdigit() else 10**9 for x in re.split(r"\D+", code) if x)


def _extract_json_object(text: str) -> str:
    """
    Extract first top-level JSON object from a possibly messy LLM output.
    Returns a string like '{"1": 0.5, ...}'.
    """
    if not text:
        raise ValueError("Empty model response.")

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not find JSON object in response: {text[:200]}")

    return cleaned[start:end + 1]


def _safe_float(x) -> Optional[float]:
    try:
        v = float(x)
        if v != v:  # NaN
            return None
        return v
    except Exception:
        return None


def _fmt_elapsed(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _resolve_path_label(code: str, mapping: Dict[str, str]) -> str:
    """
    Resolves a taxonomy code to its full hierarchical path.
    Example: 1.1.2 -> Label(1) > Label(1.1) > Label(1.1.2)
    """
    if not code:
        return "Root"
        
    parts = code.split('.')
    path_codes = []
    current_code = ""
    
    for part in parts:
        if current_code:
            current_code += "." + part
        else:
            current_code = part
        path_codes.append(current_code)
    
    path_labels = []
    for c in path_codes:
        label = mapping.get(c, f"[{c}]")
        path_labels.append(label)
    
    return " > ".join(path_labels)


def _print_running_stats(stats: Dict[int, Dict[str, int]]) -> None:
    """
    Print per-depth running accuracy with numerator/denominator.
    """
    if not stats:
        print("  [Stats] (none yet)")
        return
    parts = []
    for d in sorted(stats.keys()):
        s = stats[d]
        tp = s["tp"]
        fp = s["fp"]
        fn = s["fn"]
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        parts.append(f"D{d}: F1={f1:.3f} (P={prec:.2f}/R={rec:.2f})")
    print("  [Stats] " + " | ".join(parts))


# -----------------------------
# LLM clients (Ollama + llama.cpp server)
# -----------------------------

class BaseLLMClient:
    """Minimal interface used by the evaluator."""

    def score_labels(
        self,
        text: str,
        options: List[Tuple[str, str]],
        context_path: str = "",
    ) -> Tuple[Dict[str, float], str, bool]:
        raise NotImplementedError


class OllamaClient(BaseLLMClient):
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1",
        timeout_s: int = 120,
        temperature: float = 0.0,
        force_json: bool = True,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
        cache_path: Optional[str] = None,
        print_ollama: bool = False,
        system_prompt: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.force_json = force_json
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.cache_path = cache_path
        self.print_ollama = print_ollama
        self.system_prompt = system_prompt
        self._cache: Dict[str, Dict[str, float]] = {}
        self._cache_lock = threading.Lock() # Ensure thread safety for cache
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except Exception:
                self._cache = {}

    def _cache_get(self, key: str) -> Optional[Dict[str, float]]:
        if not self.cache_path:
            return None
        with self._cache_lock:
            return self._cache.get(key)

    def _cache_set(self, key: str, value: Dict[str, float]) -> None:
        if not self.cache_path:
            return
        with self._cache_lock:
            self._cache[key] = value

    def _cache_flush(self) -> None:
        if not self.cache_path:
            return
        with self._cache_lock:
            try:
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                tmp = self.cache_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._cache, f, ensure_ascii=False)
                os.replace(tmp, self.cache_path)
            except Exception:
                pass

    def score_labels(self, text: str, options: List[Tuple[str, str]], context_path: str = "") -> Tuple[Dict[str, float], str, bool]:
        """
        Ask Ollama to return confidences for each option label at a given hierarchy node.
        
        Args:
            text: The input text snippet.
            options: List of (code, label) tuples.
            context_path: Human-readable path to current node (e.g. "Law > Constitutional Law").

        Returns:
          scores: dict code -> confidence
          raw_content: raw message content from Ollama (best-effort)
          from_cache: bool
        """
        # Include context in fingerprint
        prompt_fingerprint = hashlib.sha256(
            (self.model + "\n" + text + "\n" + context_path + "\n" + "\n".join(f"{c}\t{n}" for c, n in options)).encode("utf-8")
        ).hexdigest()

        cached = self._cache_get(prompt_fingerprint)
        if cached is not None:
            # Safe recovery: only keep keys that are in options and convertible to float
            valid_codes = {c for c, _ in options}
            safe_scores = {}
            for k, v in cached.items():
                if k in valid_codes:
                    try:
                        safe_scores[k] = float(v)
                    except:
                        pass
            return safe_scores, json.dumps(cached, ensure_ascii=False), True

        if self.system_prompt:
            sys_msg = self.system_prompt
        else:
            sys_msg = (
            "You are a careful multi-label classifier for a hierarchical thesaurus.\n"
            "Given a passage, the CURRENT HIERARCHY PATH, and a list of candidate labels at this level, "
            "output a JSON object mapping EACH label code to a confidence score between 0 and 1.\n"
            "Rules:\n"
            "- Output MUST be a single JSON object.\n"
            "- Include ALL candidate codes exactly once as keys.\n"
            "- Values must be numbers in [0, 1].\n"
            "- No extra text, no markdown, no explanations.\n"
        )

        option_lines = "\n".join([f"- {code}: {name}" for code, name in options])
        
        context_block = ""
        if context_path:
            context_block = f"Current Hierarchy Path:\n{context_path}\n\n"

        user_msg = (
            "Passage:\n"
            f"{text}\n\n"
            f"{context_block}"
            "Candidate labels (same hierarchy level):\n"
            f"{option_lines}\n\n"
            "Return only the JSON object mapping label code -> confidence."
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "options": {"temperature": self.temperature},
            "stream": False,
        }
        if self.force_json:
            payload["format"] = "json"

        url = f"{self.base_url}/api/chat"
        last_err = None

        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(url, json=payload, timeout=self.timeout_s)
                r.raise_for_status()
                data = r.json()
                content = (data.get("message") or {}).get("content", "")
                if self.print_ollama:
                    # print raw reply immediately if enabled
                    print("  [Ollama raw reply]")
                    print(content.strip() if content else "(empty)")
                    print("  [/Ollama raw reply]")

                json_text = _extract_json_object(content)
                parsed = json.loads(json_text)
                
                # Extract logic
                dct = {}
                valid_codes = {c for c, _ in options}
                
                if isinstance(parsed, dict):
                    # Filter useful keys
                    for k, v in parsed.items():
                        if k in valid_codes:
                            try:
                                dct[k] = float(v)
                            except:
                                pass
                
                # Cache the FULL response
                self._cache_set(prompt_fingerprint, parsed)

                # Flush periodically
                if self.cache_path:
                    with self._cache_lock:
                        if len(self._cache) % 50 == 0:
                            self._cache_flush()
                
                return dct, content, False



            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
                else:
                    break

        raise RuntimeError(f"Ollama request failed after {self.max_retries} attempts: {last_err}") from last_err


class LlamaCppClient(BaseLLMClient):
    """Client for llama.cpp's `llama-server` (OpenAI-compatible API)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        model: str = "",
        timeout_s: int = 300,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
        cache_path: Optional[str] = None,
        print_ollama: bool = False,  # keep arg name for CLI compatibility
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model or "llama.cpp"
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.cache_path = cache_path
        self.print_raw = print_ollama
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens

        self._cache: Dict[str, Dict[str, float]] = {}
        self._cache_lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    self._cache = json.load(f)
            except Exception:
                self._cache = {}

    def _cache_get(self, key: str) -> Optional[Dict[str, float]]:
        if not self.cache_path:
            return None
        with self._cache_lock:
            return self._cache.get(key)

    def _cache_set(self, key: str, value: Dict[str, float]) -> None:
        if not self.cache_path:
            return
        with self._cache_lock:
            self._cache[key] = value

    def _cache_flush(self) -> None:
        if not self.cache_path:
            return
        with self._cache_lock:
            try:
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                tmp = self.cache_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._cache, f, ensure_ascii=False)
                os.replace(tmp, self.cache_path)
            except Exception:
                pass

    def score_labels(self, text: str, options: List[Tuple[str, str]], context_path: str = "") -> Tuple[Dict[str, float], str, bool]:
        prompt_fingerprint = hashlib.sha256(
            ("llama.cpp" + "\n" + self.model + "\n" + text + "\n" + context_path + "\n" + "\n".join(f"{c}\t{n}" for c, n in options)).encode("utf-8")
        ).hexdigest()

        cached = self._cache_get(prompt_fingerprint)
        if cached is not None:
            valid_codes = {c for c, _ in options}
            safe_scores = {}
            for k, v in cached.items():
                if k in valid_codes:
                    try:
                        safe_scores[k] = float(v)
                    except Exception:
                        pass
            return safe_scores, json.dumps(cached, ensure_ascii=False), True

        sys_msg = self.system_prompt or (
            "You are a careful multi-label classifier for a hierarchical thesaurus. "
            "Given a passage, the CURRENT HIERARCHY PATH, and a list of candidate labels at this level, "
            "output a JSON object mapping EACH label code to a confidence score between 0 and 1. "
            "Output MUST be a single JSON object. Include ALL candidate codes exactly once. "
            "No extra text, no markdown, no explanations."
        )

        option_lines = "\n".join([f"- {code}: {name}" for code, name in options])
        context_block = f"Current Hierarchy Path:\n{context_path}\n\n" if context_path else ""
        user_msg = (
            "Passage:\n"
            f"{text}\n\n"
            f"{context_block}"
            "Candidate labels (same hierarchy level):\n"
            f"{option_lines}\n\n"
            "Return only the JSON object mapping label code -> confidence."
        )

        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(url, json=payload, timeout=self.timeout_s)
                r.raise_for_status()
                data = r.json()
                content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content", "")

                if self.print_raw:
                    print("  [llama.cpp raw reply]")
                    print(content.strip() if content else "(empty)")
                    print("  [/llama.cpp raw reply]")

                json_text = _extract_json_object(content)
                parsed = json.loads(json_text)

                dct: Dict[str, float] = {}
                valid_codes = {c for c, _ in options}
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if k in valid_codes:
                            try:
                                dct[k] = float(v)
                            except Exception:
                                pass

                self._cache_set(prompt_fingerprint, parsed if isinstance(parsed, dict) else {})
                if self.cache_path:
                    with self._cache_lock:
                        if len(self._cache) % 50 == 0:
                            self._cache_flush()

                return dct, content, False
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
                else:
                    break

        raise RuntimeError(f"llama.cpp request failed after {self.max_retries} attempts: {last_err}") from last_err


def make_llm_client(
    backend: str,
    base_url: str,
    model: str,
    timeout_s: int,
    temperature: float,
    force_json: bool,
    max_retries: int,
    retry_backoff_s: float,
    cache_path: Optional[str],
    print_ollama: bool,
    system_prompt: Optional[str],
) -> BaseLLMClient:
    backend = (backend or "auto").lower().strip()

    if backend == "auto":
        # Heuristics: Ollama typically uses /api/chat on port 11434; llama.cpp uses /v1/chat/completions.
        if base_url.rstrip("/").endswith(":11434"):
            backend = "ollama"
        else:
            backend = "llama_cpp"

    if backend == "ollama":
        return OllamaClient(
            base_url=base_url,
            model=model,
            timeout_s=timeout_s,
            temperature=temperature,
            force_json=force_json,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
            cache_path=cache_path,
            print_ollama=print_ollama,
            system_prompt=system_prompt,
        )

    if backend in {"llama_cpp", "llamacpp", "llama"}:
        return LlamaCppClient(
            base_url=base_url,
            model=model,
            timeout_s=max(timeout_s, 300),
            temperature=temperature,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
            cache_path=cache_path,
            print_ollama=print_ollama,
            system_prompt=system_prompt,
        )

    raise ValueError(f"Unknown backend: {backend}. Use ollama | llama_cpp | auto")


# -----------------------------
# Hierarchy helpers
# -----------------------------

def build_tree_from_csv(csv_path: str) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    df = pd.read_csv(csv_path)
    if "code" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain columns: code, label")

    code_to_name: Dict[str, str] = {}
    children: Dict[str, List[str]] = {}

    for _, row in df.iterrows():
        code = str(row["code"]).strip()
        if not code:
            continue
        name = str(row["label"]).strip() if not pd.isna(row["label"]) else ""
        code_to_name[code] = name
        parent = ".".join(code.split(".")[:-1]) if "." in code else ""
        children.setdefault(parent, []).append(code)

    for pfx, lst in children.items():
        lst.sort(key=_num_key)
    return children, code_to_name


def gt_prefixes_by_depth(gt_labels: List[str]) -> Dict[int, set]:
    """
    For ground-truth full labels, compute prefix set at each depth.
    Example: "5.3.1.4" contributes:
      depth 1: "5"
      depth 2: "5.3"
      depth 3: "5.3.1"
      depth 4: "5.3.1.4"
    """
    out: Dict[int, set] = {}
    for lab in gt_labels:
        parts = str(lab).strip().split(".")
        for d in range(1, len(parts) + 1):
            out.setdefault(d, set()).add(".".join(parts[:d]))
    return out


# -----------------------------
# Worker Function for Parallel Processing
# -----------------------------
def process_single_sample(
    idx: int,
    item: Dict,
    client: BaseLLMClient,
    children: Dict[str, List[str]],
    code_to_name: Dict[str, str],
    threshold: float,
    batch_size: int,
    t0_global: float,
    quiet: bool,
    print_ollama: bool
) -> Dict:
    """
    Process a single sample and return its stats and logs.
    Returns: {
        "pred_record": dict (to write to jsonl),
        "stats": dict (per depth stats),
        "node_stats": dict,
        "logs": list of strings (buffered output)
    }
    """
    logs = []
    def log(s=""):
        logs.append(s)

    text = item.get("text", "")
    gt_labels = item.get("labels", []) or []
    sample_id = str(item.get("codices_id", idx))

    if not quiet:
        log("\n" + "=" * 88)
        log(f"[Sample {idx+1}] sample_id={sample_id}  elapsed={_fmt_elapsed(time.time() - t0_global)}")
        log(f"GT labels count: {len(gt_labels)}")
        if len(gt_labels) > 0:
            gt_joined = ", ".join([str(x) for x in gt_labels])
            log("GT labels (standard answer):")
            for line in _tw.wrap(gt_joined, width=100):
                log("  " + line)
        else:
            log("GT labels (standard answer): (empty)")
        log("=" * 88)

    gt_by_depth = gt_prefixes_by_depth(gt_labels)
    
    local_stats = {}
    local_node_stats = {}
    pred_records = []

    depth = 1
    nodes_to_query = [""]  # root
    
    while nodes_to_query:
        next_nodes: List[str] = []
        for node_prefix in nodes_to_query:
            cand = children.get(node_prefix, [])
            if not cand:
                continue

            gt_pos = gt_by_depth.get(depth, set())
            node_gt_positive = [c for c in cand if c in gt_pos]
            
            # Resolve path for context
            context_path = _resolve_path_label(node_prefix, code_to_name)

            if not quiet:
                node_name = "<ROOT>" if node_prefix == "" else node_prefix
                log(f"\n[Query] depth={depth} node={node_name} ({context_path}) "
                      f"candidates={len(cand)}  gt_positive={len(node_gt_positive)}")

            # Query in batches
            scores_all: Dict[str, float] = {}
            raw_replies: List[Dict[str, str]] = []
            
            for start in range(0, len(cand), batch_size):
                sub = cand[start:start + batch_size]
                options = [(c, code_to_name.get(c, "")) for c in sub]

                if not quiet:
                    log(f"  -> LLM call batch {start//batch_size + 1}")

                sub_scores, raw_content, from_cache = client.score_labels(text, options, context_path=context_path)
                scores_all.update(sub_scores)

                raw_replies.append({
                    "batch_index": str(start//batch_size + 1),
                    "from_cache": str(from_cache),
                    "raw_content": raw_content,
                })

            # Evaluate Metrics (TP/FP/FN)
            tp = 0
            fp = 0
            fn = 0
            correct_count = 0 # keep for basic accuracy compatibility if needed
            
            for c in cand:
                s = float(scores_all.get(c, 0.0))
                pred_pos = s >= threshold
                true_pos = c in gt_pos
                
                if true_pos and pred_pos:
                    tp += 1
                elif not true_pos and pred_pos:
                    fp += 1
                elif true_pos and not pred_pos:
                    fn += 1
                
                # Check for simple accuracy (correct decision)
                if (true_pos and pred_pos) or ((not true_pos) and (not pred_pos)):
                    correct_count += 1

            local_stats.setdefault(depth, {"tp": 0, "fp": 0, "fn": 0})
            local_stats[depth]["tp"] += tp
            local_stats[depth]["fp"] += fp
            local_stats[depth]["fn"] += fn

            node_key = (depth, node_prefix)
            local_node_stats.setdefault(node_key, {"tp": 0, "fp": 0, "fn": 0})
            local_node_stats[node_key]["tp"] += tp
            local_node_stats[node_key]["fp"] += fp
            local_node_stats[node_key]["fn"] += fn

            if not quiet:
                # Calculate local precision/recall for this node to display
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                
                log(f"[Result] depth={depth} node={('<ROOT>' if node_prefix=='' else node_prefix)} "
                      f"F1={f1:.3f} (P={prec:.2f}, R={rec:.2f})")

            # Record
            record = {
                "sample_id": sample_id,
                "depth": depth,
                "node_prefix": node_prefix if node_prefix else "<ROOT>",
                "threshold": threshold,
                "candidates": cand,
                "gt_positive": node_gt_positive,
                "predicted_labels": [c for c in cand if float(scores_all.get(c, 0.0)) >= threshold],
                "scores": {k: float(v) for k, v in scores_all.items()},
                "ollama_raw_batches": raw_replies if print_ollama else None,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "total_candidates": len(cand),
            }
            pred_records.append(record)

            # Descend
            if not quiet:
                for child in node_gt_positive:
                    log(f"  [Descend] -> {child} (next depth={depth+1})")
            next_nodes.extend(node_gt_positive)

        depth += 1
        nodes_to_query = next_nodes

    # Compute Sample-level metrics
    sample_tp = sum(s["tp"] for s in local_stats.values())
    sample_fp = sum(s["fp"] for s in local_stats.values())
    sample_fn = sum(s["fn"] for s in local_stats.values())
    
    sample_prec = sample_tp / (sample_tp + sample_fp) if (sample_tp + sample_fp) > 0 else 0.0
    sample_rec = sample_tp / (sample_tp + sample_fn) if (sample_tp + sample_fn) > 0 else 0.0
    sample_f1 = 2 * sample_prec * sample_rec / (sample_prec + sample_rec) if (sample_prec + sample_rec) > 0 else 0.0
    
    # Calculate sample-level correctness for Global Accuracy
    # Note: We need to sum correct counts from the loop, but we didn't store them in local_stats. 
    # Let's re-calculate from tp/fp/fn implies? 
    # Accuracy = (TP + TN) / Total. 
    # We have TP, FP, FN. We need TN. 
    # Total candidates = TP + FP + FN + TN.
    # So TN = Total - TP - FP - FN.
    # Actually, TP+FN = GT_pos_count. FP+TN = GT_neg_count.
    # Correct = TP + TN.
    
    total_candidates_all = sum(r["total_candidates"] for r in pred_records)
    # tp, fp, fn are summed across all nodes
    total_correct = total_candidates_all - sample_fp - sample_fn # (Total - Errors)

    return {
        "pred_records": pred_records,
        "stats": local_stats,
        "node_stats": local_node_stats,
        "logs": logs,
        "sample_metrics": {
            "f1": sample_f1,
            "precision": sample_prec,
            "recall": sample_rec,
            "accuracy": total_correct / total_candidates_all if total_candidates_all > 0 else 0.0,
            "correct_count": total_correct,
            "total_count": total_candidates_all
        }
    }



# -----------------------------
# Main evaluation loop
# -----------------------------

def evaluate(
    data_path: str,
    csv_path: str,
    model: str,
    base_url: str,
    backend: str,
    threshold: float,
    batch_size: int,
    out_dir: str,
    max_samples: Optional[int] = None,
    timeout_s: int = 120,
    cache_path: Optional[str] = None,
    force_json: bool = True,
    print_ollama: bool = False,
    system_prompt_file: Optional[str] = None,
    quiet: bool = False,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Load custom system prompt if provided
    custom_sys_msg = None
    if system_prompt_file:
        print(f"Loading system prompt from {system_prompt_file}...")
        try:
            with open(system_prompt_file, "r", encoding="utf-8") as f:
                content = f.read()
                # Create a local scope to execute the file content
                local_scope = {}
                exec(content, {}, local_scope)
                if "sys_msg" in local_scope:
                    custom_sys_msg = local_scope["sys_msg"]
                    print("  -> Successfully loaded 'sys_msg'.")
                else:
                    print("  -> Warning: 'sys_msg' variable not found in file. Using default.")
        except Exception as e:
            print(f"  -> Error loading system prompt: {e}")
            raise

    children, code_to_name = build_tree_from_csv(csv_path)

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if not isinstance(dataset, list):
        raise ValueError("Dataset JSON must be a list of objects.")

    # Support multiple URLs separated by comma
    urls = [u.strip() for u in base_url.split(',') if u.strip()]
    
    # Create one client per base_url to act as a worker pool
    # We share the cache via direct memory if possible, or each client can share the same underlying dictionary object
    # But since clients are separate instances, we can just pass a shared cache dict if we didn't lock inside client.
    # The modified OllamaClient uses a file lock effectively via flush, but let's make them share the MEMORY cache if possible.
    # Actually, simpler to just let them have their own caches and flush to the same file.
    
    clients: List[BaseLLMClient] = []
    for url in urls:
        clients.append(
            make_llm_client(
                backend=backend,
                base_url=url,
                model=model,
                timeout_s=timeout_s,
                temperature=0.0,
                force_json=force_json,
                max_retries=3,
                retry_backoff_s=2.0,
                cache_path=cache_path,
                print_ollama=print_ollama,
                system_prompt=custom_sys_msg,
            )
        )

    stats: Dict[int, Dict[str, int]] = {}      # depth -> {"tp": int, "fp": int, "fn": int}
    node_stats: Dict[Tuple[int, str], Dict[str, int]] = {}  # (depth, node_prefix) -> {"tp": int, "fp": int, "fn": int}
    sample_metrics_list = [] # Store per-sample metrics for Macro F1

    pred_path = os.path.join(out_dir, "node_predictions.jsonl")
    report_path = os.path.join(out_dir, "report.json")

    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    t0 = time.time()
    
    print(f"Starting evaluation on {n} samples using {len(clients)} workers.")
    print(f"Workers: {urls}")

    with open(pred_path, "w", encoding="utf-8") as pred_f:
        
        # We will submit tasks to thread pool
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(clients)) as executor:
            future_to_idx = {}
            
            for i in range(n):
                # Round-robin assignment of clients
                worker_client = clients[i % len(clients)]
                item = dataset[i]
                
                f = executor.submit(
                    process_single_sample, 
                    i, item, worker_client, children, code_to_name, 
                    threshold, batch_size, t0, quiet, print_ollama
                )
                future_to_idx[f] = i

            # As results complete
            completed_count = 0
            for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=n, desc="Samples", disable=quiet):
                idx = future_to_idx[future]
                completed_count += 1
                try:
                    res = future.result()
                    
                    # 1. Write predictions
                    for record in res["pred_records"]:
                        pred_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    
                    # 2. Print logs (atomic print)
                    if not quiet:
                        print("\n".join(res["logs"]))
                        
                    # 3. Aggregate stats
                    # Global stats aggregation needs no lock here because only main thread touches 'stats'
                    for d, svals in res["stats"].items():
                        stats.setdefault(d, {"tp": 0, "fp": 0, "fn": 0})
                        stats[d]["tp"] += svals["tp"]
                        stats[d]["fp"] += svals["fp"]
                        stats[d]["fn"] += svals["fn"]
                        
                    for nk, svals in res["node_stats"].items():
                        node_stats.setdefault(nk, {"tp": 0, "fp": 0, "fn": 0})
                        node_stats[nk]["tp"] += svals["tp"]
                        node_stats[nk]["fp"] += svals["fp"]
                        node_stats[nk]["fn"] += svals["fn"]
                        
                    # 4. Show running global stats
                    sample_metrics_list.append(res["sample_metrics"])
                    
                    if not quiet:
                        _print_running_stats(stats)
                        
                except Exception as exc:
                    import traceback
                    print(f"\n[Error] Sample {idx} generated an exception: {exc}")
                    traceback.print_exc()

    if cache_path:
        try:
            for c in clients:
                c._cache_flush()
        except Exception:
            pass

    per_depth = []
    for d in sorted(stats.keys()):
        tp = stats[d]["tp"]
        fp = stats[d]["fp"]
        fn = stats[d]["fn"]
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        per_depth.append({
            "depth": d, 
            "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1
        })

    node_rows = []
    for (d, pfx), ct in node_stats.items():
        tp = ct["tp"]
        
        # Total interactions = candidates processed? Or just stats?
        # Let's just output raw TP/FP/FN for nodes
        node_rows.append({
            "depth": d,
            "node_prefix": pfx if pfx else "<ROOT>",
            "tp": ct["tp"],
            "fp": ct["fp"],
            "fn": ct["fn"],
        })
    node_rows.sort(key=lambda x: (x["depth"], -x["tp"], x["node_prefix"]))

    report = {
        "data_path": data_path,
        "csv_path": csv_path,
        "model": model,
        "base_url": base_url,
        "threshold": threshold,
        "batch_size": batch_size,
        "num_samples": n,
        "elapsed_seconds": time.time() - t0,
        "per_depth": per_depth,
        "per_node_top": node_rows[:50],
        "notes": {
            "metric_definition": "Per-candidate binary decision accuracy at each hierarchy depth, using threshold t.",
            "descent_rule": "Descend only along ground-truth branches (not model predictions).",
            "progress": "After each node query, terminal prints elapsed time and running per-depth accuracy (c/t).",
        },
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "#" * 88)
    print("\n" + "#" * 88)
    print("Final per-depth Metrics:")
    
    global_tp = 0
    global_fp = 0
    global_fn = 0

    for row in per_depth:
        d = row["depth"]
        f1 = row["f1"]
        p = row["precision"]
        r = row["recall"]
        
        global_tp += row["tp"]
        global_fp += row["fp"]
        global_fn += row["fn"]
        
        print(f"  Depth {d}: F1={f1:.4f} (Prec={p:.4f}, Rec={r:.4f})  [TP={row['tp']} FP={row['fp']} FN={row['fn']}]")

    # Global Micro-F1
    g_prec = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0.0
    g_rec = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    g_f1 = 2 * g_prec * g_rec / (g_prec + g_rec) if (g_prec + g_rec) > 0 else 0.0

    print("-" * 40)
    print(f"Overall (Micro) F1: {g_f1:.4f}")
    print(f"Overall Precision:  {g_prec:.4f}")
    print(f"Overall Recall:     {g_rec:.4f}")
    print(f"Total Counts:       TP={global_tp}, FP={global_fp}, FN={global_fn}")
    
    # Macro F1 and Accuracy
    macro_f1 = sum(s["f1"] for s in sample_metrics_list) / n if n > 0 else 0.0
    
    total_decisions = sum(s["total_count"] for s in sample_metrics_list)
    total_correct = sum(s["correct_count"] for s in sample_metrics_list)
    global_acc = total_correct / total_decisions if total_decisions > 0 else 0.0
    
    print(f"Macro F1 (Sample-avg): {macro_f1:.4f}")
    print(f"Overall Accuracy:      {global_acc:.4f} ({int(total_correct)}/{int(total_decisions)})")
    print("-" * 40)
    
    # Add to report structure
    report["overall"] = {
        "micro_f1": g_f1,
        "precision": g_prec,
        "recall": g_rec,
        "tp": global_tp,
        "fp": global_fp,
        "fn": global_fn,
        "macro_f1": macro_f1,
        "accuracy": global_acc,
        "total_decisions": total_decisions,
        "total_correct": total_correct
    }
    
    # Re-save report with overall metrics
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Elapsed: {_fmt_elapsed(time.time() - t0)}")
    print(f"\nSaved:\n  - {pred_path}\n  - {report_path}")
    print("#" * 88)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to dataset JSON (list of {text, labels}).")
    p.add_argument("--csv", required=True, help="Path to thesaurus CSV with columns code,label.")
    p.add_argument("--backend", default="auto", choices=["auto", "ollama", "llama_cpp"],
                   help="LLM backend: auto (infer from base-url), ollama (/api/chat), llama_cpp (llama-server /v1/chat/completions).")
    p.add_argument("--model", default="llama3.1", help="Model identifier. For Ollama: actual model name. For llama.cpp: any string (for logging).")
    p.add_argument("--base-url", default="http://localhost:11434", help="Base URL (comma-separated for parallel). Example: http://localhost:11434 or http://localhost:8080")
    p.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold for pass/fail.")
    p.add_argument("--batch-size", type=int, default=30, help="Max labels per Ollama call (auto-batches).")
    p.add_argument("--out-dir", default="out_eval", help="Output directory.")
    p.add_argument("--max-samples", type=int, default=None, help="Debug: limit number of samples.")
    p.add_argument("--timeout-s", type=int, default=120, help="HTTP timeout seconds.")
    p.add_argument("--cache", default=None, help="Optional JSON cache path (speeds up reruns).")
    p.add_argument("--no-force-json", action="store_true", help="Disable Ollama format=json.")
    p.add_argument("--print-ollama", action="store_true", help="Print raw Ollama replies to terminal (and store per-batch raw in jsonl).")
    p.add_argument("--quiet", action="store_true", help="Only show the tqdm bar + final report (no per-node prints).")
    p.add_argument("--system-prompt-file", type=str, default=None,
                   help="Path to a file that defines a python variable 'sys_msg' (executed via exec).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        data_path=args.data,
        csv_path=args.csv,
        model=args.model,
        base_url=args.base_url,
        backend=args.backend,
        threshold=args.threshold,
        batch_size=max(1, args.batch_size),

        out_dir=args.out_dir,
        max_samples=args.max_samples,
        timeout_s=args.timeout_s,
        cache_path=args.cache,
        force_json=not args.no_force_json,
        print_ollama=args.print_ollama,
        system_prompt_file=args.system_prompt_file,
        quiet=args.quiet,
    )
