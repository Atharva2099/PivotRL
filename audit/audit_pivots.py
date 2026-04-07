#!/usr/bin/env python3
"""
audit_pivots.py — Pivot viability probe: sample one-step actions and score.

For each candidate pivot, samples N=4 one-step completions from Gemma and
scores them with the local verifier. Measures mixed-outcome rate to decide
whether GRPO training is viable.

Decision rule:
  - mixed-outcome rate > 30%: proceed to GRPO
  - mixed-outcome rate < 15%: abort RL, fall back to pivot-weighted SFT

Runs on RunPod (needs GPU).

Usage:
  python scripts/audit_pivots.py
  python scripts/audit_pivots.py --max-pivots 30 --n-samples 4
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add scripts dir to path for local_verifier import
sys.path.insert(0, str(Path(__file__).parent))
from local_verifier import verify_step, rollout_stats


# ---------------------------------------------------------------------------
# ONE-STEP GENERATION
# ---------------------------------------------------------------------------
MAX_PREFIX_TOKENS = 512  # Truncate long Kimi prefixes to keep attention fast


def generate_one_step(
    model,
    tokenizer,
    prefix: str,
    n_samples: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    device: str = "cuda",
) -> list[str]:
    """Generate N one-step completions from the given prefix (batched).

    Prefix ends with '<STEP>\\n'. Model generates until '</STEP>' or max tokens.
    Truncates prefix to MAX_PREFIX_TOKENS tokens (keeping tail) to avoid O(n²) slowdown.
    Returns list of generated step strings (content between <STEP> and </STEP>).
    """
    # Encode and truncate prefix to avoid O(n²) attention on giant Kimi traces
    all_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if len(all_ids) > MAX_PREFIX_TOKENS:
        all_ids = all_ids[-MAX_PREFIX_TOKENS:]
    input_ids = torch.tensor([all_ids], dtype=torch.long).to(device)

    # Batch N samples at once (much faster than N sequential calls)
    input_ids_batch = input_ids.repeat(n_samples, 1)  # (N, seq_len)
    attention_mask = torch.ones_like(input_ids_batch)

    # Build stopping criteria for </STEP>
    stop_token_ids = tokenizer.encode("</STEP>", add_special_tokens=False)
    eos_ids = [tokenizer.eos_token_id] + stop_token_ids

    with torch.no_grad():
        outputs = model.generate(
            input_ids_batch,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=eos_ids,
        )

    prefix_len = input_ids_batch.shape[1]
    generations = []
    for i in range(n_samples):
        new_tokens = outputs[i][prefix_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Extract step content (everything before </STEP>)
        if "</STEP>" in text:
            step_content = text.split("</STEP>")[0].strip()
        else:
            step_content = text.strip()
        generations.append(step_content)

    return generations


def build_pivot_prefix(question: str, steps: list[str], pivot_step: int) -> str:
    """Build the expert prefix up to (but not including) the pivot step."""
    parts = [f"<Question>\n{question}\n</Question>\n"]
    for i in range(pivot_step):
        parts.append(f"<STEP>\n{steps[i]}\n</STEP>\n")
    parts.append("<STEP>\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# METRIC REPORTING
# ---------------------------------------------------------------------------
def report(name: str, val):
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_metric.sh"
    if script.exists():
        subprocess.run([str(script), name, str(val)], capture_output=True)


def note(text: str):
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_note.sh"
    if script.exists():
        subprocess.run([str(script), text], capture_output=True)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Audit pivot viability with rollout probe.")
    parser.add_argument("--traces", default="data/processed/structured_traces.jsonl")
    parser.add_argument("--pivots", default="data/processed/pivot_annotations.jsonl")
    parser.add_argument("--output", default="data/processed/audit_results.jsonl")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--max-pivots", type=int, default=50, help="Max pivots to audit")
    parser.add_argument("--n-samples", type=int, default=4, help="Rollouts per pivot")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"

    print(f"Device: {device}")

    # Monkey-patch Gemma4ClippableLinear before loading
    import torch.nn as nn
    from transformers.models.gemma4 import modeling_gemma4

    class PatchedClippableLinear(nn.Linear):
        def __init__(self, config, in_features, out_features):
            nn.Linear.__init__(self, in_features, out_features, bias=False)
            self.use_clipped_linears = getattr(config, "use_clipped_linears", False)
            if self.use_clipped_linears:
                self.register_buffer("input_min", torch.tensor(-float("inf")))
                self.register_buffer("input_max", torch.tensor(float("inf")))
                self.register_buffer("output_min", torch.tensor(-float("inf")))
                self.register_buffer("output_max", torch.tensor(float("inf")))

        def forward(self, x):
            if self.use_clipped_linears:
                x = torch.clamp(x, self.input_min, self.input_max)
            out = nn.Linear.forward(self, x)
            if self.use_clipped_linears:
                out = torch.clamp(out, self.output_min, self.output_max)
            return out

    modeling_gemma4.Gemma4ClippableLinear = PatchedClippableLinear
    print("Patched Gemma4ClippableLinear -> nn.Linear subclass")

    # Load base model
    base_model_id = "google/gemma-4-E4B-it"
    print(f"Loading {base_model_id} in bf16...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    # Try flash_attention_2 for faster long-context attention; fall back to eager
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
        )
        print("Using flash_attention_2")
    except Exception as e:
        print(f"flash_attention_2 unavailable ({e}), using eager attention")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    # Load LoRA adapter if model path is a local checkpoint
    if args.model != base_model_id and Path(args.model).exists():
        from peft import PeftModel
        print(f"Loading LoRA adapter from {args.model}...")
        model = PeftModel.from_pretrained(model, args.model)
        print("LoRA adapter loaded.")

    model.eval()
    note(f"Audit model loaded: {args.model}")

    # Load structured traces (indexed by ID)
    with open(args.traces) as f:
        trace_map = {}
        for line in f:
            t = json.loads(line)
            trace_map[t["id"]] = t

    # Load pivot annotations
    with open(args.pivots) as f:
        pivot_records = [json.loads(line) for line in f]

    # Collect all candidate pivots
    candidates = []
    for rec in pivot_records:
        trace = trace_map.get(rec["id"])
        if not trace:
            continue
        for region in rec["pivot_regions"]:
            pivot_step = region["pivot_step"]
            if pivot_step > 0 and pivot_step < len(trace["steps"]):
                candidates.append({
                    "trace_id": rec["id"],
                    "pivot_step": pivot_step,
                    "region": region,
                    "question": trace["question"],
                    "steps": trace["steps"],
                    "final_answer": trace["final_answer"],
                })

    if args.max_pivots > 0:
        candidates = candidates[:args.max_pivots]

    print(f"Auditing {len(candidates)} candidate pivots with N={args.n_samples} rollouts each...")

    # Audit each pivot
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_zero = 0
    all_one = 0
    mixed = 0
    malformed = 0
    total = 0

    results = []
    with output_path.open("w") as fout:
        for i, cand in enumerate(candidates):
            prefix = build_pivot_prefix(cand["question"], cand["steps"], cand["pivot_step"])
            previous_step = cand["steps"][cand["pivot_step"] - 1] if cand["pivot_step"] > 0 else ""
            expected_step = cand["steps"][cand["pivot_step"]]

            # Generate rollouts
            rollouts = generate_one_step(
                model, tokenizer, prefix,
                n_samples=args.n_samples,
                device=device,
            )

            # Verify each
            verify_results = [
                verify_step(previous_step, r, expected_step)
                for r in rollouts
            ]
            stats = rollout_stats(verify_results)

            # Track malformed
            n_malformed = sum(1 for r in verify_results if r.method == "reject")
            malformed += n_malformed

            total += 1
            if stats["all_zero"]:
                all_zero += 1
                outcome = "all-0"
            elif stats["all_one"]:
                all_one += 1
                outcome = "all-1"
            else:
                mixed += 1
                outcome = "MIXED"

            record = {
                "trace_id": cand["trace_id"],
                "pivot_step": cand["pivot_step"],
                "expected_step": expected_step[:200],
                "rollouts": rollouts,
                "rewards": [r.reward for r in verify_results],
                "methods": [r.method for r in verify_results],
                "outcome": outcome,
                "n_malformed": n_malformed,
            }
            fout.write(json.dumps(record) + "\n")
            results.append(record)

            report("mixed_rate", mixed / total if total > 0 else 0)
            print(f"  [{i+1}/{len(candidates)}] {cand['trace_id']} step {cand['pivot_step']} "
                  f"| rewards={[r.reward for r in verify_results]} | {outcome}",
                  flush=True)
            fout.flush()

    # --- Summary ---
    print(f"\n{'='*60}")
    print("PIVOT VIABILITY AUDIT COMPLETE")
    print(f"  Total pivots audited: {total}")
    print(f"  All-0 rate:           {all_zero}/{total} ({100*all_zero/max(total,1):.0f}%)")
    print(f"  All-1 rate:           {all_one}/{total} ({100*all_one/max(total,1):.0f}%)")
    print(f"  Mixed-outcome rate:   {mixed}/{total} ({100*mixed/max(total,1):.0f}%)")
    print(f"  Malformed generations: {malformed}/{total*args.n_samples} "
          f"({100*malformed/max(total*args.n_samples,1):.0f}%)")

    # Decision
    mixed_rate = mixed / max(total, 1)
    print(f"\n--- DECISION ---")
    if mixed_rate > 0.30:
        print(f"  PROCEED with GRPO (mixed rate {mixed_rate:.0%} > 30%)")
        note(f"Audit PASS: mixed={mixed_rate:.0%}, proceed to GRPO")
    elif mixed_rate < 0.15:
        print(f"  ABORT RL — fall back to pivot-weighted SFT (mixed rate {mixed_rate:.0%} < 15%)")
        note(f"Audit FAIL: mixed={mixed_rate:.0%}, abort RL")
    else:
        print(f"  BORDERLINE (mixed rate {mixed_rate:.0%}) — consider relaxing verifier or adjusting pivots")
        note(f"Audit BORDERLINE: mixed={mixed_rate:.0%}")

    print(f"\n  Output: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
