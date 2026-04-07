#!/usr/bin/env python3
"""
format_data.py — Convert raw Kimi traces into Gemma 4 training sequences.

WHAT THIS SCRIPT DOES
─────────────────────
Takes the raw JSON files from scrape_kimi.py and produces a JSONL file where
each line is one training sample ready for train.py. Three jobs:

  1. BUILD the formatted training string using Gemma 4's exact chat template.
  2. ANNOTATE pivot character spans via structural keyword heuristics.
  3. FILTER samples that are too long to fit in the 4096-token training context.

WHY THIS IS A SEPARATE SCRIPT (not done in scrape_kimi.py)
───────────────────────────────────────────────────────────
- scrape_kimi.py can run again to add more samples; format_data.py is idempotent.
- The formatting logic is testable in isolation without calling any API.
- RunPod's annotate_gradients.py will read this output and optionally refine the
  pivot spans using gradient magnitude from the frozen base model.

OUTPUT FORMAT (one JSON object per line in data/processed/train.jsonl)
───────────────────────────────────────────────────────────────────────
{
  "id":               "kimi_00042",
  "domain":           "combinatorics",
  "difficulty":       "hard",
  "formatted_text":   "<bos><|turn>system\\n...<turn|>\\n...<|channel>thought\\n...",
  "pivot_char_spans": [[1234, 1289], [3401, 3455]],   // in formatted_text
  "prompt_end_char":  412,                             // loss mask boundary
  "thinking_start_char": 413,
  "thinking_end_char":   5821,
  "answer_start_char":   5822,
  "estimated_tokens": 3104,
  "source_file":      "data/raw/kimi_00042.json"
}

Usage:
  uv run python scripts/format_data.py
  uv run python scripts/format_data.py --raw-dir data/raw --out data/processed/train.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# GEMMA 4 SPECIAL TOKEN STRINGS
# WHY hard-coded strings not token IDs:
#   We're working with raw text here — the actual tokenizer runs in train.py
#   where the model is loaded. These strings are what Gemma 4's chat template
#   produces; they tokenize to the verified IDs (confirmed from AutoTokenizer):
#     <|think|>   → 98    <|channel>  → 100   <channel|>  → 101
#     <|turn>     → 105   <turn|>     → 106   BOS         → 2
# ---------------------------------------------------------------------------
BOS             = "<bos>"
TURN_OPEN       = "<|turn>"
TURN_CLOSE      = "<turn|>"
THINK_FLAG      = "<|think|>"   # in system turn: tells model to use thinking
CHANNEL_OPEN    = "<|channel>"  # opens thinking block; always followed by "thought\n"
CHANNEL_CLOSE   = "<channel|>"  # closes thinking block

# ---------------------------------------------------------------------------
# PIVOT DETECTION
# WHY keyword heuristics as proxy for RL-detected pivot states:
#   The PivotRL paper identifies pivot states by variance across live rollouts —
#   states where different rollouts diverge most. We don't have live rollouts
#   (we have teacher traces), so we use the linguistic signal that correlates
#   with genuine reasoning pivots: explicit self-correction phrases.
#
#   These phrases appear in the traces because we explicitly asked Kimi to use
#   them (system prompt). They mark real moments of course-correction, which
#   are exactly the tokens we want the student to upweight.
#
#   annotate_gradients.py (RunPod step) can optionally refine these spans using
#   per-token cross-entropy loss from the frozen base model as a secondary signal.
# ---------------------------------------------------------------------------
PIVOT_PHRASES = [
    "Wait,",
    "Wait —",
    "Actually,",
    "Actually —",
    "But hold on",
    "Hold on",
    "Let me reconsider",
    "Let me re-examine",
    "Let me re-check",
    "Hmm,",
    "Hmm.",
    "No,",
    "No —",
    "That's wrong",
    "I made an error",
    "I was wrong",
    "Let me redo",
    "Let me restart",
    "Actually wait",
    "Wait wait",
]

# How many characters to include AFTER a pivot phrase trigger.
# WHY 200: captures the corrective reasoning that follows the pivot signal,
# not just the trigger word. 200 chars ≈ 50 tokens — enough context for the
# model to learn the correction pattern without blowing the 1.5x weight budget.
PIVOT_CONTEXT_CHARS = 200

# ---------------------------------------------------------------------------
# TOKEN ESTIMATION
# WHY estimate instead of real tokenizer:
#   Real tokenization requires loading Gemma 4 (needs HF token + download).
#   For the purpose of filtering >4096-token samples, a char-based estimate
#   (4 chars/token — standard approximation for English+math) is sufficient.
#   train.py uses the real tokenizer for the actual loss mask.
# ---------------------------------------------------------------------------
CHARS_PER_TOKEN = 4.0
MAX_TRAINING_TOKENS = 4096


def build_training_sequence(system: str, user: str, thinking: str, answer: str) -> str:
    """
    Assemble the exact byte sequence Gemma 4 sees during training.

    Template (verified against google/gemma-4-e4b-it AutoTokenizer):

      <bos><|turn>system\\n<|think|>{system}<turn|>\\n
      <|turn>user\\n{user}<turn|>\\n
      <|turn>model\\n<|channel>thought\\n{thinking}<channel|>{answer}<turn|>

    WHY <|think|> in the system turn:
      This special token activates Gemma 4's thinking mode. Without it the
      model won't produce a <|channel>...</channel|> thinking block.

    WHY "thought\\n" after <|channel>:
      The chat template always emits "thought\\n" immediately after opening
      the channel. The thinking content follows. This is a Gemma 4 quirk.
    """
    seq = (
        f"{BOS}"
        f"{TURN_OPEN}system\n{THINK_FLAG}{system}{TURN_CLOSE}\n"
        f"{TURN_OPEN}user\n{user}{TURN_CLOSE}\n"
        f"{TURN_OPEN}model\n"
        f"{CHANNEL_OPEN}thought\n{thinking}{CHANNEL_CLOSE}"
        f"{answer}{TURN_CLOSE}"
    )
    return seq


def find_pivot_spans(formatted_text: str, thinking_start: int, thinking_end: int) -> list:
    """
    Find character spans in the thinking block that contain pivot moments.

    Returns list of [start, end] pairs (closed intervals) in formatted_text
    coordinates, restricted to [thinking_start, thinking_end].

    WHY we restrict to the thinking block:
      Pivot upweighting (1.5x) only applies to thinking tokens. The answer
      region is always 1.0x. We never upweight prompt tokens (0.0x).
    """
    thinking_text = formatted_text[thinking_start:thinking_end]
    spans = []

    for phrase in PIVOT_PHRASES:
        # re.escape so phrases like "Wait," don't break regex special chars
        for match in re.finditer(re.escape(phrase), thinking_text, re.IGNORECASE):
            span_start = thinking_start + match.start()
            span_end   = min(
                thinking_start + match.start() + len(phrase) + PIVOT_CONTEXT_CHARS,
                thinking_end
            )
            spans.append([span_start, span_end])

    # Merge overlapping spans so the loss mask doesn't double-count.
    # WHY merge: if "Wait, actually" triggers both "Wait," and "Actually,"
    # the spans overlap. Merging ensures each token gets exactly one weight.
    if not spans:
        return []

    spans.sort(key=lambda s: s[0])
    merged = [spans[0]]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:          # overlapping or adjacent
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


def process_sample(raw: dict) -> dict | None:
    """
    Convert one raw JSON record into a formatted training sample.
    Returns None if the sample should be filtered out.
    """
    system   = raw["prompt"]["system"]
    user     = raw["prompt"]["user"]
    thinking = raw["teacher"]["raw_thinking"]
    answer   = raw["teacher"]["answer"]

    # Hard filter: skip samples with no answer (shouldn't exist after our guard,
    # but format_data.py is the last line of defense before training data).
    if not answer.strip():
        return None

    seq = build_training_sequence(system, user, thinking, answer)

    # Locate boundaries in the formatted string for the loss mask.
    # We need the char offsets for: prompt end, thinking start/end, answer start.
    #
    # Structure:   [PROMPT][<|channel>thought\n][THINKING][<channel|>][ANSWER][<turn|>]
    #                       ↑ channel_open_pos                 ↑ channel_close_pos
    channel_open_str  = f"{CHANNEL_OPEN}thought\n"
    channel_close_str = CHANNEL_CLOSE

    channel_open_pos  = seq.index(channel_open_str)
    thinking_start    = channel_open_pos + len(channel_open_str)
    channel_close_pos = seq.index(channel_close_str, thinking_start)
    thinking_end      = channel_close_pos
    answer_start      = channel_close_pos + len(channel_close_str)
    prompt_end        = channel_open_pos   # everything before channel_open is prompt

    # Token estimate for pre-filtering
    est_tokens = len(seq) / CHARS_PER_TOKEN
    if est_tokens > MAX_TRAINING_TOKENS:
        return None   # too long to fit in training context; will be logged

    pivot_spans = find_pivot_spans(seq, thinking_start, thinking_end)

    return {
        "id":                raw["id"],
        "domain":            raw["domain"],
        "difficulty":        raw["difficulty"],
        "formatted_text":    seq,
        "pivot_char_spans":  pivot_spans,
        "prompt_end_char":   prompt_end,
        "thinking_start_char": thinking_start,
        "thinking_end_char":   thinking_end,
        "answer_start_char":   answer_start,
        "estimated_tokens":  int(est_tokens),
        "n_pivot_spans":     len(pivot_spans),
        "source_file":       raw.get("_source_file", ""),
    }


def main():
    parser = argparse.ArgumentParser(description="Format raw Kimi traces for Gemma 4 training.")
    parser.add_argument("--raw-dir", default="data/raw",              help="Directory of kimi_*.json files")
    parser.add_argument("--out",     default="data/processed/train.jsonl", help="Output JSONL path")
    parser.add_argument("--overwrite", action="store_true",           help="Overwrite existing output")
    args = parser.parse_args()

    raw_dir  = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("kimi_*.json"))
    if not raw_files:
        print(f"No kimi_*.json files found in {raw_dir}/", file=sys.stderr)
        sys.exit(1)

    # If output exists and we're not overwriting, only process new files.
    # WHY: format_data.py is designed to be re-run as scrape_kimi.py adds samples.
    already_done: set[str] = set()
    if out_path.exists() and not args.overwrite:
        with out_path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    already_done.add(rec["id"])
                except Exception:
                    pass
        print(f"Resuming: {len(already_done)} already formatted, "
              f"{len(raw_files) - len(already_done)} new to process.")
    else:
        print(f"Processing {len(raw_files)} raw files...")

    stats = {"processed": 0, "filtered_empty": 0, "filtered_long": 0,
             "total_pivots": 0, "no_pivot": 0}

    with out_path.open("a" if (out_path.exists() and not args.overwrite) else "w") as fout:
        for raw_file in raw_files:
            raw = json.loads(raw_file.read_text())
            raw["_source_file"] = str(raw_file)

            if raw["id"] in already_done:
                continue

            # Detect filter reason for stats
            if not raw["teacher"]["answer"].strip():
                stats["filtered_empty"] += 1
                continue

            result = process_sample(raw)

            if result is None:
                # process_sample returns None only for >4096 token samples
                # (empty answer already caught above)
                stats["filtered_long"] += 1
                continue

            stats["processed"] += 1
            stats["total_pivots"] += result["n_pivot_spans"]
            if result["n_pivot_spans"] == 0:
                stats["no_pivot"] += 1

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

    # ── Summary ──────────────────────────────────────────────────────────────
    total_in  = stats["processed"] + stats["filtered_empty"] + stats["filtered_long"]
    kept      = stats["processed"]
    print("\n" + "="*60)
    print("FORMAT COMPLETE")
    print(f"  Input files:       {total_in}")
    print(f"  Kept:              {kept}  ({100*kept/max(total_in,1):.1f}%)")
    print(f"  Filtered (empty):  {stats['filtered_empty']}")
    print(f"  Filtered (>4096t): {stats['filtered_long']}")
    print(f"  Total pivot spans: {stats['total_pivots']}  "
          f"(avg {stats['total_pivots']/max(kept,1):.1f}/sample)")
    print(f"  Samples no pivot:  {stats['no_pivot']}  "
          f"({100*stats['no_pivot']/max(kept,1):.1f}%)")
    print(f"  Output:            {out_path}")
    print("="*60)
    print("\nNext step: uv run python scripts/annotate_gradients.py  (optional, RunPod)")
    print("        OR: proceed directly to training with train.py")


if __name__ == "__main__":
    main()
