#!/usr/bin/env python3
"""
eval_math500.py — Evaluate a checkpoint on MATH-500.

Loads TIGER-Lab/MATH-500, generates solutions, extracts final answers,
and reports solve rate. Works for base model or LoRA checkpoints.

Usage:
  python scripts/eval_math500.py --checkpoint base
  python scripts/eval_math500.py --checkpoint runs/sft_baseline/best
  python scripts/eval_math500.py --checkpoint runs/sft_pivot_weighted/best
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from math_verifier import verify_answer, extract_answer


BASE_MODEL_ID = "google/gemma-4-E4B-it"
REPORT_SCRIPT = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_metric.sh"
NOTE_SCRIPT   = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_note.sh"


def report(name, val):
    if REPORT_SCRIPT.exists():
        subprocess.run([str(REPORT_SCRIPT), name, str(val)], capture_output=True)


def note(text):
    if NOTE_SCRIPT.exists():
        subprocess.run([str(NOTE_SCRIPT), text], capture_output=True)


# ---------------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------------
def load_model(checkpoint: str):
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
    print("Patched Gemma4ClippableLinear", flush=True)

    print(f"Loading {BASE_MODEL_ID} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    if checkpoint != "base" and Path(checkpoint).exists():
        from peft import PeftModel
        print(f"Loading LoRA from {checkpoint}...", flush=True)
        model = PeftModel.from_pretrained(model, checkpoint)
        print("LoRA loaded.", flush=True)
    else:
        print("Using base model (no LoRA).", flush=True)

    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# GENERATION
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a math expert. Solve the problem step by step. "
    "Put your final answer inside \\boxed{}."
)


def build_prompt(tokenizer, question: str) -> str:
    """Format with Gemma chat template."""
    messages = [
        {"role": "user", "content": f"{SYSTEM_PROMPT}\n\nProblem: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_solution(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    """Generate a complete solution for a math problem."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy for eval
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="base",
                        help="'base' or path to LoRA adapter dir")
    parser.add_argument("--n-problems", type=int, default=200,
                        help="Number of MATH-500 problems to evaluate (0=all 500)")
    parser.add_argument("--output", default=None,
                        help="Output JSONL path (auto-named if not set)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    # Auto-name output
    if args.output is None:
        ckpt_tag = "base" if args.checkpoint == "base" else Path(args.checkpoint).parent.name
        args.output = f"data/eval/math500_{ckpt_tag}.jsonl"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load model
    model, tokenizer = load_model(args.checkpoint)
    ckpt_label = "base" if args.checkpoint == "base" else args.checkpoint

    # Load MATH-500
    print("Loading TIGER-Lab/MATH-500...", flush=True)
    dataset = load_dataset("TIGER-Lab/MATH-500", split=args.split)
    problems = list(dataset)
    if args.n_problems > 0:
        problems = problems[:args.n_problems]
    print(f"Evaluating {len(problems)} problems...", flush=True)
    note(f"eval_math500 start: {ckpt_label}, n={len(problems)}")

    # Evaluate
    correct = 0
    total = 0
    t0 = time.time()

    with open(args.output, "w") as fout:
        for i, prob in enumerate(problems):
            question  = prob["problem"]
            gt_answer = prob["answer"]
            level     = prob.get("level", "?")
            subject   = prob.get("subject", prob.get("type", "?"))

            prompt   = build_prompt(tokenizer, question)
            solution = generate_solution(model, tokenizer, prompt, args.max_new_tokens)
            reward, method = verify_answer(solution, gt_answer)
            gen_answer = extract_answer(solution)

            correct += reward
            total   += 1
            acc = correct / total

            record = {
                "idx": i,
                "problem": question[:200],
                "gt_answer": gt_answer,
                "gen_answer": gen_answer,
                "solution": solution[:500],
                "reward": reward,
                "method": method,
                "level": level,
                "subject": subject,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()

            elapsed = time.time() - t0
            eta = (elapsed / total) * (len(problems) - total)
            print(f"  [{i+1}/{len(problems)}] acc={acc:.1%} | "
                  f"gt={gt_answer!r} gen={gen_answer!r} | {method} | "
                  f"ETA {eta/60:.1f}m", flush=True)
            report("accuracy", acc)
            report("correct", correct)

    # Final summary
    acc = correct / max(total, 1)
    print(f"\n{'='*60}", flush=True)
    print(f"MATH-500 EVAL COMPLETE", flush=True)
    print(f"  Checkpoint : {ckpt_label}", flush=True)
    print(f"  Problems   : {total}", flush=True)
    print(f"  Correct    : {correct}", flush=True)
    print(f"  Accuracy   : {acc:.1%}", flush=True)
    print(f"  Output     : {args.output}", flush=True)
    print("="*60, flush=True)
    note(f"eval_math500 done: {ckpt_label}, acc={acc:.1%} ({correct}/{total})")


if __name__ == "__main__":
    main()
