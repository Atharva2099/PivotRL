#!/usr/bin/env python3
"""
train_sft.py — SFT on structured step traces (Experiments A & B).

Uses standard transformers + PEFT in bf16 (no quantization).
Gemma 4 in bf16 uses plain nn.Linear, so standard LoRA works correctly.

Usage:
  # Experiment A: baseline SFT
  python src/train_sft.py --config configs/sft.yaml

  # Experiment B: pivot-weighted SFT
  python src/train_sft.py --config configs/sft.yaml --pivot-weight 2.5 \
      --pivot-annotations data/processed/pivot_annotations.jsonl

  # Quick test
  python src/train_sft.py --config configs/sft.yaml --max-samples 10 --epochs 1
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset, DataLoader

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


# ---------------------------------------------------------------------------
# METRIC REPORTING
# ---------------------------------------------------------------------------
def report(name, val):
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_metric.sh"
    if script.exists():
        subprocess.run([str(script), name, str(val)], capture_output=True)


def note(text):
    script = Path.home() / ".claude/plugins/cache/coral/ds/2.4.2/scripts/report_note.sh"
    if script.exists():
        subprocess.run([str(script), text], capture_output=True)


# ---------------------------------------------------------------------------
# DATA FORMATTING
# ---------------------------------------------------------------------------
def format_trace_for_training(trace):
    parts = [f"<Question>\n{trace['question']}\n</Question>\n"]
    for step in trace["steps"]:
        parts.append(f"<STEP>\n{step}\n</STEP>\n")
    parts.append(f"<FINAL_ANSWER>\n{trace['final_answer']}\n</FINAL_ANSWER>")
    return "".join(parts)


def get_step_token_ranges(tokenizer, formatted_text, trace):
    ranges = []
    prefix = f"<Question>\n{trace['question']}\n</Question>\n"
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    current_pos = len(prefix_ids)
    for step in trace["steps"]:
        step_text = f"<STEP>\n{step}\n</STEP>\n"
        prefix_plus = prefix + "".join(
            f"<STEP>\n{s}\n</STEP>\n" for s in trace["steps"][:trace["steps"].index(step)]
        ) + step_text
        prefix_plus_ids = tokenizer.encode(prefix_plus, add_special_tokens=True)
        end_pos = len(prefix_plus_ids)
        ranges.append((current_pos, end_pos))
        current_pos = end_pos
    return ranges


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class StepTraceDataset(Dataset):
    def __init__(self, traces_path, tokenizer, max_length=2048,
                 pivot_annotations=None, pivot_weight=1.0):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pivot_weight = pivot_weight
        self.pivot_annotations = pivot_annotations or {}
        self.samples = []
        with open(traces_path) as f:
            for line in f:
                trace = json.loads(line)
                formatted = format_trace_for_training(trace)
                ids = tokenizer.encode(formatted, add_special_tokens=True)
                if len(ids) <= max_length:
                    self.samples.append({
                        "trace": trace,
                        "formatted": formatted,
                        "token_ids": ids,
                    })
        print(f"Loaded {len(self.samples)} samples (filtered to <= {max_length} tokens)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ids = sample["token_ids"]
        if len(ids) < self.max_length:
            attention_mask = [1] * len(ids) + [0] * (self.max_length - len(ids))
            ids = ids + [self.tokenizer.pad_token_id or 0] * (self.max_length - len(ids))
        else:
            ids = ids[:self.max_length]
            attention_mask = [1] * self.max_length

        input_ids = torch.tensor(ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        loss_weights = torch.ones(self.max_length, dtype=torch.float32)
        if self.pivot_weight > 1.0:
            trace_id = sample["trace"]["id"]
            if trace_id in self.pivot_annotations:
                pivot_info = self.pivot_annotations[trace_id]
                step_ranges = get_step_token_ranges(
                    self.tokenizer, sample["formatted"], sample["trace"]
                )
                for region in pivot_info.get("pivot_regions", []):
                    for step_idx in range(region["start_step"],
                                         min(region["end_step"] + 1, len(step_ranges))):
                        s, e = step_ranges[step_idx]
                        loss_weights[s:min(e, self.max_length)] = self.pivot_weight

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_weights": loss_weights,
        }


# ---------------------------------------------------------------------------
# LOSS
# ---------------------------------------------------------------------------
def weighted_cross_entropy(logits, labels, weights):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_weights = weights[..., 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    loss = loss.view(shift_labels.shape)
    mask = (shift_labels != -100).float()
    return (loss * shift_weights * mask).sum() / mask.sum()


# ---------------------------------------------------------------------------
# STRUCTURE EVAL
# ---------------------------------------------------------------------------
def evaluate_structure(model, tokenizer, eval_traces, device, max_eval=10):
    model.eval()
    valid_close = single_step = rambles = total = 0
    for trace in eval_traces[:max_eval]:
        if len(trace["steps"]) < 3:
            continue
        pivot = min(2, len(trace["steps"]) - 1)
        prefix = f"<Question>\n{trace['question']}\n</Question>\n"
        for i in range(pivot):
            prefix += f"<STEP>\n{trace['steps'][i]}\n</STEP>\n"
        prefix += "<STEP>\n"
        input_ids = tokenizer.encode(prefix, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                input_ids, max_new_tokens=128, temperature=0.3,
                do_sample=True, pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=False)
        total += 1
        if "</STEP>" in gen_text:
            valid_close += 1
        step_count = gen_text.count("<STEP>")
        if step_count <= 0:
            single_step += 1
        if len(gen_text) > 500 or step_count > 1:
            rambles += 1
    model.train()
    if total == 0:
        return {}
    return {
        "valid_close_rate": round(valid_close / total, 3),
        "single_step_rate": round(single_step / total, 3),
        "ramble_rate": round(rambles / total, 3),
        "n_eval": total,
    }


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------
def train(config, args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # Monkey-patch Gemma4ClippableLinear to inherit from nn.Linear
    # so PEFT can apply LoRA to it (must be done BEFORE from_pretrained)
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    model_name = config["model"]["name"]
    train_cfg = config["training"]
    lora_cfg = config["lora"]

    print(f"Loading {model_name} in bf16 (no quantization)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Enable gradient checkpointing BEFORE LoRA
    model.gradient_checkpointing_enable()

    # Apply LoRA
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg.get("dropout", 0),
        bias="none",
        task_type="CAUSAL_LM",
        # Exclude multimodal towers to avoid Gemma4ClippableLinear PEFT error
        exclude_modules=["vision_tower", "multi_modal_projector", "audio_tower"],
    )
    model = get_peft_model(model, lora_config)

    # Critical: enable input gradients on the PeftModel wrapper
    # (required for gradient checkpointing to flow gradients to LoRA params)
    model.enable_input_require_grads()

    model.print_trainable_parameters()
    note(f"LoRA r={lora_cfg['r']} alpha={lora_cfg['alpha']}")

    # Load pivot annotations (Experiment B)
    pivot_annotations = {}
    if args.pivot_annotations:
        with open(args.pivot_annotations) as f:
            for line in f:
                rec = json.loads(line)
                pivot_annotations[rec["id"]] = rec
        print(f"Loaded pivot annotations for {len(pivot_annotations)} traces")

    # Dataset
    dataset = StepTraceDataset(
        traces_path=config["data"]["traces_path"],
        tokenizer=tokenizer,
        max_length=train_cfg["max_seq_length"],
        pivot_annotations=pivot_annotations,
        pivot_weight=args.pivot_weight,
    )
    if args.max_samples > 0:
        dataset.samples = dataset.samples[:args.max_samples]

    n_eval = max(1, len(dataset) // 10)
    eval_traces = [s["trace"] for s in dataset.samples[-n_eval:]]
    dataset.samples = dataset.samples[:-n_eval]
    print(f"Train: {len(dataset.samples)}, Eval: {n_eval}")

    dataloader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=True)

    # Optimizer — 8-bit AdamW if available
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg.get("weight_decay", 0.01),
        )
        print("Using AdamW8bit optimizer")
    except Exception:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg.get("weight_decay", 0.01),
        )
        print("Using AdamW optimizer")

    # LR scheduler (cosine with warmup)
    total_steps = len(dataloader) * train_cfg["epochs"]
    warmup_steps = int(total_steps * train_cfg.get("warmup_ratio", 0.05))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    grad_accum = train_cfg.get("gradient_accumulation_steps", 4)
    exp_name = "sft_pivot_weighted" if args.pivot_weight > 1.0 else "sft_baseline"

    print(f"\nStarting {exp_name}: {train_cfg['epochs']} epochs, "
          f"batch_size={train_cfg['batch_size']}, grad_accum={grad_accum}")
    note(f"Training {exp_name}: {len(dataset.samples)} samples, {train_cfg['epochs']} epochs")

    output_dir = Path(config["output"]["dir"]) / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    model.train()

    for epoch in range(train_cfg["epochs"]):
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            loss_weights = batch["loss_weights"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            if args.pivot_weight > 1.0:
                loss = weighted_cross_entropy(outputs.logits, labels, loss_weights)
            else:
                loss = weighted_cross_entropy(
                    outputs.logits, labels, torch.ones_like(loss_weights)
                )

            loss = loss / grad_accum
            loss.backward()

            if (batch_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * grad_accum
            n_batches += 1

            if (batch_idx + 1) % 10 == 0:
                avg_loss = epoch_loss / n_batches
                report("train_loss", avg_loss)
                report("lr", scheduler.get_last_lr()[0])
                print(f"  Epoch {epoch+1} | step {batch_idx+1}/{len(dataloader)} | "
                      f"loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.6f}")

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        report("epoch_loss", avg_epoch_loss)
        print(f"\nEpoch {epoch+1} complete | avg loss={avg_epoch_loss:.4f}")

        struct_metrics = evaluate_structure(model, tokenizer, eval_traces, device)
        if struct_metrics:
            print(f"  Structure: valid_close={struct_metrics['valid_close_rate']:.0%} "
                  f"single_step={struct_metrics['single_step_rate']:.0%} "
                  f"ramble={struct_metrics['ramble_rate']:.0%}")
            report("valid_close_rate", struct_metrics["valid_close_rate"])
            report("ramble_rate", struct_metrics["ramble_rate"])

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            model.save_pretrained(output_dir / "best")
            tokenizer.save_pretrained(output_dir / "best")
            print(f"  Saved best checkpoint to {output_dir / 'best'}")

        model.train()

    model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")

    struct_metrics = evaluate_structure(model, tokenizer, eval_traces, device)
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE: {exp_name}")
    print(f"  Best loss:  {best_loss:.4f}")
    if struct_metrics:
        for k, v in struct_metrics.items():
            print(f"    {k}: {v}")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")
    note(f"{exp_name} done: best_loss={best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--pivot-weight", type=float, default=1.0)
    parser.add_argument("--pivot-annotations", default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.epochs > 0:
        config["training"]["epochs"] = args.epochs

    train(config, args)


if __name__ == "__main__":
    main()
