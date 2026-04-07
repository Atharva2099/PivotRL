#!/usr/bin/env python3
"""
compute_nll.py — Teacher-forced step NLL scoring on Gemma 4 E4B.

For each structured trace, builds the <STEP>-delimited prefix and computes
the mean token NLL of each step given the expert prefix before it.

Runs on RunPod (needs GPU).

Usage:
  python scripts/compute_nll.py
  python scripts/compute_nll.py --model google/gemma-4-E4B-it --max-traces 50
  python scripts/compute_nll.py --input data/processed/structured_traces.jsonl
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------------------------------------------------------------------------
# FORMATTING: build the <STEP> delimited prompt from structured trace
# ---------------------------------------------------------------------------
def build_step_prompt(question: str, steps: list[str], up_to_step: int) -> str:
    """Build prompt with expert prefix up to (but not including) step `up_to_step`.
    The model will be teacher-forced on step `up_to_step`."""
    parts = [f"<Question>\n{question}\n</Question>\n"]
    for i in range(up_to_step):
        parts.append(f"<STEP>\n{steps[i]}\n</STEP>\n")
    # Open the next step tag — model generates the content
    parts.append("<STEP>\n")
    return "".join(parts)


def build_step_target(step: str) -> str:
    """The target text the model should produce for this step."""
    return f"{step}\n</STEP>\n"


# ---------------------------------------------------------------------------
# NLL COMPUTATION
# ---------------------------------------------------------------------------
def compute_step_nll(
    model,
    tokenizer,
    question: str,
    steps: list[str],
    step_idx: int,
    device: str,
) -> dict:
    """Compute mean token NLL for a single step given expert prefix.

    Returns dict with nll, n_tokens, top1_hit_rate.
    """
    prefix = build_step_prompt(question, steps, step_idx)
    target = build_step_target(steps[step_idx])
    full_text = prefix + target

    # Tokenize
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    full_ids = tokenizer.encode(full_text, add_special_tokens=True)

    # Target tokens are everything after the prefix
    n_prefix = len(prefix_ids)
    n_full = len(full_ids)
    n_target = n_full - n_prefix

    if n_target <= 0:
        return {"nll": 0.0, "n_tokens": 0, "top1_hit_rate": 0.0}

    # Run forward pass
    input_ids = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits  # (1, seq_len, vocab_size)

    # Compute per-token NLL for target region only
    # logits[t] predicts token[t+1], so shift by 1
    target_logits = logits[0, n_prefix - 1 : n_full - 1]  # (n_target, vocab)
    target_ids = input_ids[0, n_prefix:n_full]  # (n_target,)

    nll_per_token = F.cross_entropy(
        target_logits, target_ids, reduction="none"
    )  # (n_target,)

    mean_nll = nll_per_token.mean().item()

    # Top-1 hit rate: how often the model's top prediction matches the expert
    top1_preds = target_logits.argmax(dim=-1)
    top1_hits = (top1_preds == target_ids).float().mean().item()

    return {
        "nll": round(mean_nll, 4),
        "n_tokens": n_target,
        "top1_hit_rate": round(top1_hits, 4),
    }


# ---------------------------------------------------------------------------
# METRIC REPORTING (CORAL DS plugin)
# ---------------------------------------------------------------------------
def report(name: str, val):
    """Report metric to CORAL DS dashboard if available."""
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_metric.sh"
    if script.exists():
        subprocess.run([str(script), name, str(val)], capture_output=True)


def note(text: str):
    """Report note to CORAL DS dashboard if available."""
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_note.sh"
    if script.exists():
        subprocess.run([str(script), text], capture_output=True)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Compute step-level NLL for structured traces.")
    parser.add_argument("--input", default="data/processed/structured_traces.jsonl")
    parser.add_argument("--output", default="data/processed/step_nll.jsonl")
    parser.add_argument("--model", default="google/gemma-4-E4B-it", help="HF model ID")
    parser.add_argument("--max-traces", type=int, default=0, help="Limit traces (0=all)")
    parser.add_argument("--device", default="auto", help="cuda, cpu, or auto")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit (saves VRAM)")
    args = parser.parse_args()

    # Device setup — respect CUDA_VISIBLE_DEVICES from plugin
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load model
    print(f"Loading {args.model}...")
    load_kwargs = {"torch_dtype": torch.float16}

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    note(f"Model loaded: {args.model}")

    # Load traces
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: {input_path} not found. Run segment_traces.py first.", file=sys.stderr)
        sys.exit(1)

    with input_path.open() as f:
        traces = [json.loads(line) for line in f]

    if args.max_traces > 0:
        traces = traces[:args.max_traces]

    print(f"Processing {len(traces)} traces...")

    # Check for already-done
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    already_done = set()
    if output_path.exists():
        with output_path.open() as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} already scored.")

    all_nlls = []

    with output_path.open("a" if already_done else "w") as fout:
        for trace_idx, trace in enumerate(traces):
            if trace["id"] in already_done:
                continue

            question = trace["question"]
            steps = trace["steps"]
            step_nlls = []

            for step_idx in range(len(steps)):
                result = compute_step_nll(
                    model, tokenizer, question, steps, step_idx, device
                )
                step_nlls.append(result["nll"])

            all_nlls.extend(step_nlls)

            # Compute per-trace stats
            import statistics
            if step_nlls:
                stats = {
                    "mean": round(statistics.mean(step_nlls), 4),
                    "std": round(statistics.stdev(step_nlls), 4) if len(step_nlls) > 1 else 0.0,
                    "min": round(min(step_nlls), 4),
                    "max": round(max(step_nlls), 4),
                    "p50": round(sorted(step_nlls)[len(step_nlls) // 2], 4),
                }
            else:
                stats = {}

            record = {
                "id": trace["id"],
                "domain": trace["domain"],
                "n_steps": len(steps),
                "step_nlls": step_nlls,
                "step_nll_stats": stats,
            }

            fout.write(json.dumps(record) + "\n")
            fout.flush()

            report("mean_step_nll", stats.get("mean", 0))
            print(f"  [{trace_idx + 1}/{len(traces)}] {trace['id']} | "
                  f"{len(steps)} steps | mean NLL={stats.get('mean', 0):.3f} "
                  f"| max={stats.get('max', 0):.3f}")

    # --- Summary ---
    if all_nlls:
        import statistics
        sorted_nlls = sorted(all_nlls)
        n = len(sorted_nlls)
        print(f"\n{'='*60}")
        print("NLL SCORING COMPLETE")
        print(f"  Traces scored:  {len(traces) - len(already_done)}")
        print(f"  Total steps:    {n}")
        print(f"  Global mean:    {statistics.mean(sorted_nlls):.4f}")
        print(f"  Global std:     {statistics.stdev(sorted_nlls):.4f}")
        print(f"  p25:            {sorted_nlls[n // 4]:.4f}")
        print(f"  p50:            {sorted_nlls[n // 2]:.4f}")
        print(f"  p75:            {sorted_nlls[3 * n // 4]:.4f}")
        print(f"  p85:            {sorted_nlls[int(0.85 * n)]:.4f}")
        print(f"  p95:            {sorted_nlls[int(0.95 * n)]:.4f}")
        print(f"  Output:         {output_path}")
        print(f"{'='*60}")
        note(f"NLL done: {n} steps, mean={statistics.mean(sorted_nlls):.3f}")
    else:
        print("No new traces to score.")

    print("\nNext: python scripts/detect_pivots.py")


if __name__ == "__main__":
    main()
