#!/usr/bin/env python3
"""
eval_aime.py — Evaluate a checkpoint on AIME problems.

AIME answers are always integers 0-999, making verification exact.
Tries multiple public AIME datasets from HuggingFace.

Usage:
  python scripts/eval_aime.py --checkpoint base
  python scripts/eval_aime.py --checkpoint runs/sft_baseline/best
  python scripts/eval_aime.py --checkpoint runs/sft_pivot_weighted/best
  python scripts/eval_aime.py --checkpoint base --n-samples 4  # majority vote
"""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from math_verifier import verify_answer, extract_answer


BASE_MODEL_ID = "google/gemma-4-E4B-it"
REPORT_SCRIPT = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_metric.sh"
NOTE_SCRIPT   = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_note.sh"

# Known public AIME datasets on HuggingFace — tried in order
AIME_DATASETS = [
    # (dataset_id, split, question_col, answer_col)
    ("Maxwell-Jia/AIME_1983_2024",   "train", "Problem", "Answer"),
    ("AI-MO/aimo-validation-aime",   "train", "problem", "answer"),
    ("di-dimitrov/AIME",             "train", "question", "answer"),
    ("openai/AIME_2024",             "train", "problem",  "answer"),
]


def report(name, val):
    if REPORT_SCRIPT.exists():
        subprocess.run([str(REPORT_SCRIPT), name, str(val)], capture_output=True)


def note(text):
    if NOTE_SCRIPT.exists():
        subprocess.run([str(NOTE_SCRIPT), text], capture_output=True)


# ---------------------------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------------------------
def load_aime_dataset(dataset_id=None, split="train", question_col=None, answer_col=None):
    """Load AIME dataset, trying known sources until one works."""
    candidates = AIME_DATASETS
    if dataset_id:
        # User specified a dataset — try it first
        candidates = [(dataset_id, split, question_col or "problem", answer_col or "answer")] + candidates

    for ds_id, ds_split, q_col, a_col in candidates:
        try:
            print(f"Trying dataset: {ds_id} (split={ds_split})...", flush=True)
            ds = load_dataset(ds_id, split=ds_split, trust_remote_code=True)
            # Validate columns exist
            sample = ds[0]
            if q_col not in sample or a_col not in sample:
                # Try to find columns by guessing
                cols = list(sample.keys())
                print(f"  Columns: {cols}", flush=True)
                q_col = next((c for c in cols if "problem" in c.lower() or "question" in c.lower()), cols[0])
                a_col = next((c for c in cols if "answer" in c.lower() or "solution" in c.lower()), cols[-1])
                print(f"  Using: question={q_col!r}, answer={a_col!r}", flush=True)
            print(f"  Loaded {len(ds)} problems from {ds_id}", flush=True)
            return ds, q_col, a_col, ds_id
        except Exception as e:
            print(f"  Failed: {e}", flush=True)
            continue

    raise RuntimeError("Could not load any AIME dataset. Try: pip install datasets && huggingface-cli login")


# ---------------------------------------------------------------------------
# MODEL LOADING (identical to eval_math500.py)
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
    "You are a competition math expert. Solve the problem step by step. "
    "AIME answers are always integers from 0 to 999. "
    "Put your final answer inside \\boxed{}."
)


def build_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "user", "content": f"{SYSTEM_PROMPT}\n\nProblem: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_solution(model, tokenizer, prompt: str, max_new_tokens: int = 2048,
                       temperature: float = 1.0, do_sample: bool = False) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=0.95 if do_sample else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def majority_vote(answers: list[str]) -> str:
    """Return the most common non-empty answer."""
    valid = [a for a in answers if a]
    if not valid:
        return ""
    counter = Counter(valid)
    return counter.most_common(1)[0][0]


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="base",
                        help="'base' or path to LoRA adapter dir")
    parser.add_argument("--n-problems", type=int, default=0,
                        help="Number of AIME problems to evaluate (0=all)")
    parser.add_argument("--n-samples", type=int, default=1,
                        help="Samples per problem for majority vote (1=greedy)")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Sampling temperature (used when n_samples > 1)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dataset", default=None,
                        help="HuggingFace dataset ID (auto-detected if not set)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--question-col", default=None)
    parser.add_argument("--answer-col", default=None)
    args = parser.parse_args()

    # Auto-name output
    if args.output is None:
        ckpt_tag = "base" if args.checkpoint == "base" else Path(args.checkpoint).parent.name
        suffix = f"_n{args.n_samples}" if args.n_samples > 1 else ""
        args.output = f"data/eval/aime_{ckpt_tag}{suffix}.jsonl"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load dataset
    dataset, q_col, a_col, ds_id = load_aime_dataset(
        args.dataset, args.split, args.question_col, args.answer_col
    )
    problems = list(dataset)
    if args.n_problems > 0:
        problems = problems[:args.n_problems]
    print(f"\nEvaluating {len(problems)} AIME problems "
          f"(n_samples={args.n_samples})...", flush=True)

    # Load model
    model, tokenizer = load_model(args.checkpoint)
    ckpt_label = "base" if args.checkpoint == "base" else args.checkpoint
    note(f"eval_aime start: {ckpt_label}, n={len(problems)}, dataset={ds_id}")

    use_sampling = args.n_samples > 1

    # Evaluate
    correct = 0
    total = 0
    t0 = time.time()

    with open(args.output, "w") as fout:
        for i, prob in enumerate(problems):
            question  = str(prob[q_col])
            gt_answer = str(prob[a_col]).strip()

            # Strip leading zeros common in AIME answer fields ("042" -> "42")
            gt_answer = gt_answer.lstrip("0") or "0"

            prompt = build_prompt(tokenizer, question)

            # Generate n_samples solutions
            solutions = []
            for _ in range(args.n_samples):
                sol = generate_solution(
                    model, tokenizer, prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    do_sample=use_sampling,
                )
                solutions.append(sol)

            # Extract and vote
            gen_answers = [extract_answer(s) for s in solutions]
            if args.n_samples == 1:
                final_answer = gen_answers[0]
                final_solution = solutions[0]
            else:
                final_answer = majority_vote(gen_answers)
                final_solution = solutions[0]  # keep first for record

            reward, method = verify_answer(final_solution, gt_answer,
                                            extracted_gen=final_answer)
            correct += reward
            total   += 1
            acc = correct / total

            # Try to get year/contest metadata if available
            year = prob.get("Year", prob.get("year", prob.get("Contest", "?")))

            record = {
                "idx": i,
                "problem": question[:300],
                "gt_answer": gt_answer,
                "gen_answer": final_answer,
                "gen_answers_all": gen_answers if args.n_samples > 1 else None,
                "solution": final_solution[:800],
                "reward": reward,
                "method": method,
                "year": str(year),
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()

            elapsed = time.time() - t0
            eta = (elapsed / total) * (len(problems) - total) if total < len(problems) else 0
            print(f"  [{i+1}/{len(problems)}] acc={acc:.1%} | "
                  f"gt={gt_answer!r} gen={final_answer!r} | {method} | "
                  f"ETA {eta/60:.1f}m", flush=True)
            report("aime_accuracy", acc)
            report("aime_correct", correct)

    # Final summary
    acc = correct / max(total, 1)
    print(f"\n{'='*60}", flush=True)
    print(f"AIME EVAL COMPLETE", flush=True)
    print(f"  Dataset    : {ds_id}", flush=True)
    print(f"  Checkpoint : {ckpt_label}", flush=True)
    print(f"  Problems   : {total}", flush=True)
    print(f"  Correct    : {correct}", flush=True)
    print(f"  Accuracy   : {acc:.1%}  ({correct}/{total})", flush=True)
    print(f"  N-samples  : {args.n_samples}", flush=True)
    print(f"  Output     : {args.output}", flush=True)
    print("="*60, flush=True)
    note(f"eval_aime done: {ckpt_label}, acc={acc:.1%} ({correct}/{total}), dataset={ds_id}")


if __name__ == "__main__":
    main()
