#!/usr/bin/env python3
"""
rescore_eval.py — Re-score saved eval JSONL with the current math_verifier.

Reads a saved eval file (with 'solution' and 'gt_answer' fields),
re-runs verification, and prints updated accuracy.

Usage:
  python scripts/rescore_eval.py data/eval/gsm8k_sft_a.jsonl
  python scripts/rescore_eval.py data/eval/gsm8k_sft_b.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from math_verifier import verify_answer, extract_answer


def rescore(path: str):
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))

    correct = 0
    for r in records:
        solution = r.get("solution", "")
        gt = r.get("gt_answer", "")
        reward, method = verify_answer(solution, gt)
        r["reward_v2"] = reward
        r["method_v2"] = method
        r["gen_answer_v2"] = extract_answer(solution)
        correct += reward

    total = len(records)
    acc = correct / max(total, 1)

    # Save updated file
    out_path = path.replace(".jsonl", "_rescored.jsonl")
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"\n{'='*50}")
    print(f"File     : {path}")
    print(f"Problems : {total}")
    print(f"Correct  : {correct}")
    print(f"Accuracy : {acc:.1%}")
    print(f"Saved    : {out_path}")
    print("="*50)

    # Show some fixed cases
    fixed = [(r["gt_answer"], r["gen_answer_v2"], r["method_v2"])
             for r in records if r["reward_v2"] == 1 and r.get("reward", 0) == 0]
    if fixed:
        print(f"\nFixed by rescore ({len(fixed)} cases):")
        for gt, gen, method in fixed[:5]:
            print(f"  gt={gt!r} gen={gen!r} ({method})")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        rescore(path)
