#!/usr/bin/env python3
"""
train_grpo.py — One-step local GRPO at pivot starts (Experiment C).

For each pivot in the training set:
  1. Build prefix from expert trace up to pivot start
  2. Sample N=4 one-step <STEP>...</STEP> completions
  3. Score each with sympy verifier → rewards in {0, 1}
  4. If all same reward → skip (no gradient signal)
  5. If mixed → compute GRPO group-normalized advantage and update

Starts from Experiment A's SFT checkpoint.

Usage:
  python src/train_grpo.py --config configs/grpo.yaml
  python src/train_grpo.py --config configs/grpo.yaml --sft-checkpoint runs/sft_baseline/best
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

# Guard CUDA_VISIBLE_DEVICES
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

sys.path.insert(0, str(Path(__file__).parent.parent / "audit"))
from local_verifier import verify_step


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
# PREFIX BUILDING
# ---------------------------------------------------------------------------
def build_pivot_prefix(question: str, steps: list[str], pivot_step: int) -> str:
    """Build expert prefix up to (but not including) the pivot step."""
    parts = [f"<Question>\n{question}\n</Question>\n"]
    for i in range(pivot_step):
        parts.append(f"<STEP>\n{steps[i]}\n</STEP>\n")
    parts.append("<STEP>\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# ONE-STEP GENERATION WITH LOG-PROBS
# ---------------------------------------------------------------------------
def generate_with_logprobs(
    model,
    tokenizer,
    prefix: str,
    n_samples: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    device: str = "cuda",
) -> list[dict]:
    """Generate N one-step completions and return tokens + log-probs for each.

    Returns list of dicts with keys: text, token_ids, log_probs
    """
    input_ids = tokenizer.encode(prefix, return_tensors="pt").to(device)
    prefix_len = input_ids.shape[1]

    results = []
    for _ in range(n_samples):
        generated_ids = []
        generated_logprobs = []
        current_ids = input_ids.clone()

        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = model(current_ids)
                logits = outputs.logits[:, -1, :] / temperature

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            log_prob = torch.log(probs.gather(1, next_token)).item()

            token_id = next_token.item()
            generated_ids.append(token_id)
            generated_logprobs.append(log_prob)

            current_ids = torch.cat([current_ids, next_token], dim=-1)

            # Check for </STEP> or EOS
            decoded_so_far = tokenizer.decode(generated_ids, skip_special_tokens=False)
            if "</STEP>" in decoded_so_far or token_id == tokenizer.eos_token_id:
                break

        text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        # Extract step content
        if "</STEP>" in text:
            step_content = text.split("</STEP>")[0].strip()
        else:
            step_content = text.strip()

        results.append({
            "text": step_content,
            "token_ids": generated_ids,
            "log_probs": generated_logprobs,
        })

    return results


# ---------------------------------------------------------------------------
# REFERENCE LOG-PROBS (from frozen SFT model)
# ---------------------------------------------------------------------------
def compute_ref_logprobs(
    ref_model,
    tokenizer,
    prefix: str,
    token_ids: list[int],
    device: str = "cuda",
) -> list[float]:
    """Compute log-probs of given tokens under the reference model."""
    prefix_ids = tokenizer.encode(prefix)
    full_ids = prefix_ids + token_ids
    input_tensor = torch.tensor([full_ids], device=device)

    with torch.no_grad():
        outputs = ref_model(input_tensor)
        logits = outputs.logits

    ref_logprobs = []
    for i, tid in enumerate(token_ids):
        pos = len(prefix_ids) + i - 1  # logits[pos] predicts token at pos+1
        if pos >= 0 and pos < logits.shape[1]:
            probs = F.log_softmax(logits[0, pos], dim=-1)
            ref_logprobs.append(probs[tid].item())
        else:
            ref_logprobs.append(0.0)

    return ref_logprobs


# ---------------------------------------------------------------------------
# GRPO UPDATE
# ---------------------------------------------------------------------------
def grpo_step(
    model,
    optimizer,
    tokenizer,
    prefix: str,
    rollouts: list[dict],
    rewards: list[float],
    ref_model=None,
    beta: float = 0.1,
    device: str = "cuda",
) -> dict:
    """Perform one GRPO update on a group of rollouts.

    GRPO advantage: A_i = (r_i - mean(r)) / std(r)
    Loss = -sum(A_i * log_prob_i) + beta * KL(policy || ref)
    """
    n = len(rollouts)
    mean_r = sum(rewards) / n
    std_r = max((sum((r - mean_r) ** 2 for r in rewards) / n) ** 0.5, 1e-8)
    advantages = [(r - mean_r) / std_r for r in rewards]

    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    total_kl = 0.0

    for rollout, advantage in zip(rollouts, advantages):
        if abs(advantage) < 1e-8:
            continue

        token_ids = rollout["token_ids"]
        if not token_ids:
            continue

        # Compute current policy log-probs
        prefix_ids = tokenizer.encode(prefix)
        full_ids = prefix_ids + token_ids
        input_tensor = torch.tensor([full_ids], device=device)

        outputs = model(input_tensor)
        logits = outputs.logits

        policy_logprobs = []
        for i, tid in enumerate(token_ids):
            pos = len(prefix_ids) + i - 1
            if pos >= 0 and pos < logits.shape[1]:
                log_probs = F.log_softmax(logits[0, pos], dim=-1)
                policy_logprobs.append(log_probs[tid])

        if not policy_logprobs:
            continue

        # Policy gradient loss: -advantage * sum(log_probs)
        policy_loss = -advantage * sum(policy_logprobs) / len(policy_logprobs)

        # KL penalty against reference model
        kl_loss = torch.tensor(0.0, device=device)
        if ref_model is not None:
            ref_lps = compute_ref_logprobs(ref_model, tokenizer, prefix, token_ids, device)
            for plp, rlp in zip(policy_logprobs, ref_lps):
                kl_loss = kl_loss + (plp.exp() * (plp - rlp))
            kl_loss = kl_loss / len(policy_logprobs)
            total_kl += kl_loss.item()

        total_loss = total_loss + policy_loss + beta * kl_loss

    # Backward
    if total_loss.requires_grad:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    return {
        "loss": total_loss.item(),
        "mean_reward": mean_r,
        "std_reward": std_r,
        "kl": total_kl / max(n, 1),
        "n_effective": sum(1 for a in advantages if abs(a) > 1e-8),
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="GRPO training at pivot starts.")
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--sft-checkpoint", default=None, help="Path to SFT LoRA checkpoint")
    parser.add_argument("--max-pivots", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load base model
    model_name = config["model"]["name"]
    sft_path = args.sft_checkpoint or config["model"].get("sft_checkpoint", "runs/sft_baseline/best")

    print(f"Loading base model: {model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.float16,
    )

    # Load SFT LoRA as the starting point (policy)
    print(f"Loading SFT checkpoint: {sft_path}")
    model = PeftModel.from_pretrained(base_model, sft_path, is_trainable=True)

    # Reference model: frozen copy of SFT (for KL)
    ref_base = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config,
        device_map="auto", torch_dtype=torch.float16,
    )
    ref_model = PeftModel.from_pretrained(ref_base, sft_path, is_trainable=False)
    ref_model.eval()

    note(f"GRPO: loaded SFT from {sft_path}")

    # Load data
    traces_path = config["data"]["traces_path"]
    pivots_path = config["data"]["pivots_path"]

    with open(traces_path) as f:
        trace_map = {}
        for line in f:
            t = json.loads(line)
            trace_map[t["id"]] = t

    with open(pivots_path) as f:
        pivot_records = [json.loads(line) for line in f]

    # Collect training pivots
    train_pivots = []
    for rec in pivot_records:
        trace = trace_map.get(rec["id"])
        if not trace:
            continue
        for region in rec.get("pivot_regions", []):
            ps = region["pivot_step"]
            if 0 < ps < len(trace["steps"]):
                train_pivots.append({
                    "trace_id": rec["id"],
                    "pivot_step": ps,
                    "question": trace["question"],
                    "steps": trace["steps"],
                    "final_answer": trace["final_answer"],
                })

    if args.max_pivots > 0:
        train_pivots = train_pivots[:args.max_pivots]

    print(f"Training on {len(train_pivots)} pivots")

    # Optimizer
    grpo_cfg = config["grpo"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=grpo_cfg["learning_rate"],
    )

    # Training loop
    n_samples = grpo_cfg["n_samples"]
    beta = grpo_cfg["beta"]
    temperature = grpo_cfg.get("temperature", 0.7)

    output_dir = Path(config["output"]["dir"]) / "grpo"
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {"mixed": 0, "all_same": 0, "total_reward": 0, "updates": 0}

    model.train()
    for epoch in range(grpo_cfg.get("epochs", 1)):
        print(f"\n--- Epoch {epoch + 1} ---")
        for i, pivot in enumerate(train_pivots):
            prefix = build_pivot_prefix(pivot["question"], pivot["steps"], pivot["pivot_step"])
            previous_step = pivot["steps"][pivot["pivot_step"] - 1]
            expected_step = pivot["steps"][pivot["pivot_step"]]

            # Sample rollouts
            rollouts = generate_with_logprobs(
                model, tokenizer, prefix,
                n_samples=n_samples,
                temperature=temperature,
                device=device,
            )

            # Verify
            rewards = []
            for r in rollouts:
                vr = verify_step(previous_step, r["text"], expected_step)
                rewards.append(float(vr.reward))

            stats["total_reward"] += sum(rewards)

            # Skip if all same
            if len(set(rewards)) == 1:
                stats["all_same"] += 1
                if (i + 1) % 10 == 0:
                    print(f"  [{i+1}/{len(train_pivots)}] {pivot['trace_id']} step {pivot['pivot_step']} "
                          f"| all-{int(rewards[0])} | skipped")
                continue

            stats["mixed"] += 1
            stats["updates"] += 1

            # GRPO update
            result = grpo_step(
                model, optimizer, tokenizer, prefix,
                rollouts, rewards,
                ref_model=ref_model,
                beta=beta,
                device=device,
            )

            report("grpo_loss", result["loss"])
            report("grpo_reward", result["mean_reward"])
            report("grpo_kl", result["kl"])

            if (i + 1) % 5 == 0:
                print(f"  [{i+1}/{len(train_pivots)}] {pivot['trace_id']} step {pivot['pivot_step']} "
                      f"| rewards={rewards} | loss={result['loss']:.4f} "
                      f"| reward={result['mean_reward']:.2f} | kl={result['kl']:.4f}")

    # Save
    model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")

    # Summary
    total = stats["mixed"] + stats["all_same"]
    print(f"\n{'='*60}")
    print("GRPO TRAINING COMPLETE")
    print(f"  Total pivots:      {total}")
    print(f"  Mixed (updated):   {stats['mixed']} ({100*stats['mixed']/max(total,1):.0f}%)")
    print(f"  All-same (skipped): {stats['all_same']}")
    print(f"  Mean reward:       {stats['total_reward']/max(total*n_samples,1):.3f}")
    print(f"  Output:            {output_dir}")
    print(f"{'='*60}")
    note(f"GRPO done: {stats['updates']} updates, mixed={stats['mixed']}/{total}")


if __name__ == "__main__":
    main()
