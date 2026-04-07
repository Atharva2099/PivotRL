#!/usr/bin/env python3
"""
segment_traces.py — Filter and segment Kimi K2.5 traces into atomic <STEP> format.

Takes raw Kimi JSON traces and produces structured JSONL where each trace is
broken into atomic reasoning steps. Uses LLM-assisted segmentation via OpenRouter.

Pipeline:
  1. Parse raw JSON
  2. Filter: algebra + competition_math only, numeric/symbolic answers
  3. LLM-assisted segmentation into atomic steps
  4. Deterministic post-checks on step quality
  5. Normalize and validate
  6. Write structured JSONL

Usage:
  uv run python scripts/segment_traces.py
  uv run python scripts/segment_traces.py --max-traces 25 --dry-run
  uv run python scripts/segment_traces.py --model google/gemma-2-9b-it:free
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Load .env
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            v = v.split("#")[0].strip()
            os.environ[k.strip()] = v

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Cheap model for segmentation — ~$0.05/M tokens or free tier
DEFAULT_SEG_MODEL = "google/gemma-2-9b-it:free"
MAX_WORKERS = 3
REQUEST_DELAY = 0.5

# Domains to keep for v1
TARGET_DOMAINS = {"algebra", "competition_math"}

# Answer extraction patterns — look for \boxed{}, **Final Answer**, or clean numeric
# Handle nested braces in \boxed{} — e.g., \boxed{\sqrt{30}} or \boxed{2\sqrt{rR}}
BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
FINAL_ANSWER_RE = re.compile(
    r"\*\*(?:Final\s+)?Answer[:\s*]*\*\*[:\s]*(.+?)(?:\n\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# Filler words to strip from steps
FILLER_PATTERNS = [
    re.compile(r"^\s*(Now,?\s*|Thus,?\s*|Therefore,?\s*|So,?\s*|Hence,?\s*|Next,?\s*)", re.IGNORECASE),
    re.compile(r"^\s*(Let me |I need to |I should |I'll |We need to |We have )", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# SEGMENTATION PROMPT
# ---------------------------------------------------------------------------
SEGMENTATION_PROMPT = """You are a math step segmenter. Your job is to split a mathematical reasoning trace into atomic steps.

RULES:
- Each step must contain exactly ONE algebraic/mathematical transformation
- Valid step types: setup/rewrite, expansion, simplification, substitution, term combination, evaluation, equation solving, domain check, verification
- Each step should show input → output of one transformation
- Preserve ALL mathematical notation exactly as written (LaTeX, symbols, etc.)
- Do NOT add filler words (no "Now,", "Thus,", "Therefore,", "Let me")
- Do NOT merge multiple transformations into one step
- If a line is pure prose commentary with no math content, skip it
- If the trace has self-corrections ("Wait,", "Actually,"), include the correction as a step only if it contains a real mathematical transformation
- Mark the final answer separately with FINAL_ANSWER: prefix

OUTPUT FORMAT:
Output each step on its own line, prefixed with "STEP: "
Output the final answer on its own line, prefixed with "FINAL_ANSWER: "

EXAMPLE INPUT:
Given a + b = 5 and a² + b² = 15, find ab.
We know (a+b)² = a² + 2ab + b². So 25 = 15 + 2ab. Therefore 2ab = 10, so ab = 5.

EXAMPLE OUTPUT:
STEP: (a+b)² = a² + 2ab + b²
STEP: 25 = 15 + 2ab
STEP: 2ab = 25 - 15 = 10
STEP: ab = 5
FINAL_ANSWER: ab = 5

Now segment this reasoning trace:

QUESTION: {question}

REASONING:
{reasoning}"""


# ---------------------------------------------------------------------------
# ANSWER EXTRACTION
# ---------------------------------------------------------------------------
def extract_final_answer(answer_text: str) -> str | None:
    """Extract a clean final answer from Kimi's answer field.
    Returns None if no extractable numeric/symbolic answer found."""
    # Try \boxed{} first (most reliable)
    boxed = BOXED_RE.findall(answer_text)
    if boxed:
        return boxed[-1].strip()  # last boxed is usually the final answer

    # Try **Final Answer** pattern
    m = FINAL_ANSWER_RE.search(answer_text)
    if m:
        ans = m.group(1).strip()
        # Clean up markdown bold
        ans = re.sub(r"\*\*", "", ans)
        ans = ans.strip().rstrip(".")
        if ans:
            return ans

    return None


def is_numeric_or_symbolic(answer: str) -> bool:
    """Check if answer looks numeric or symbolic (not a prose proof)."""
    if not answer:
        return False
    # Strip LaTeX wrappers
    clean = re.sub(r"[\$\\]", "", answer)
    clean = re.sub(r"(boxed|frac|sqrt|cdot|times|pm|mp|leq|geq|neq|approx|equiv|pmod)", "", clean)
    clean = clean.strip("{}() ")

    # If mostly digits, operators, and math symbols → numeric/symbolic
    math_chars = set("0123456789+-*/=.<>,;:|(){}[]^_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ")
    if not clean:
        return False
    ratio = sum(1 for c in clean if c in math_chars) / len(clean)
    # Also reject very long answers (likely prose)
    return ratio > 0.8 and len(clean) < 200


# ---------------------------------------------------------------------------
# FILTERING
# ---------------------------------------------------------------------------
def should_keep(raw: dict) -> tuple[bool, str]:
    """Check if a trace should be kept. Returns (keep, reason)."""
    domain = raw.get("domain", "")
    if domain not in TARGET_DOMAINS:
        return False, f"domain={domain}"

    answer_text = raw.get("teacher", {}).get("answer", "")
    if not answer_text.strip():
        return False, "empty_answer"

    thinking = raw.get("teacher", {}).get("raw_thinking", "")
    if len(thinking) < 100:
        return False, "thinking_too_short"

    final_ans = extract_final_answer(answer_text)
    if not final_ans:
        return False, "no_extractable_answer"

    if not is_numeric_or_symbolic(final_ans):
        return False, "prose_answer"

    return True, "ok"


# ---------------------------------------------------------------------------
# LLM SEGMENTATION
# ---------------------------------------------------------------------------
def segment_with_llm(client, model: str, question: str, reasoning: str) -> list[str] | None:
    """Call LLM to segment reasoning into atomic steps.
    Returns list of step strings, or None on failure."""
    prompt = SEGMENTATION_PROMPT.format(
        question=question,
        reasoning=reasoning[:8000],  # cap to avoid token limits on free models
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4096,
            temperature=0.1,  # low temp for consistent segmentation
        )
        text = response.choices[0].message.content or ""
        return parse_segmentation_output(text)
    except Exception as e:
        print(f"  LLM segmentation failed: {e}", file=sys.stderr)
        return None


def parse_segmentation_output(text: str) -> list[str]:
    """Parse LLM output into step list and final answer."""
    steps = []
    final_answer = None

    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith("STEP: "):
            step = line[6:].strip()
            if step:
                steps.append(step)
        elif line.startswith("FINAL_ANSWER: "):
            final_answer = line[14:].strip()

    return steps


# ---------------------------------------------------------------------------
# DETERMINISTIC POST-CHECKS
# ---------------------------------------------------------------------------
def check_step_quality(steps: list[str]) -> tuple[list[str], list[str]]:
    """Run deterministic quality checks on segmented steps.
    Returns (cleaned_steps, warnings)."""
    cleaned = []
    warnings = []

    for i, step in enumerate(steps):
        # Strip filler prefixes
        original = step
        for pattern in FILLER_PATTERNS:
            step = pattern.sub("", step)
        step = step.strip()

        if not step:
            warnings.append(f"step {i}: empty after filler removal")
            continue

        # Check: step should not be pure prose (no math symbols at all)
        has_math = bool(re.search(r"[0-9=+\-*/^()²³⁴⁵√∑∫≥≤]|\\[a-z]", step))
        if not has_math and len(step) > 50:
            warnings.append(f"step {i}: prose-only (no math content): {step[:60]}...")
            continue

        # Check: step should not exceed 200 tokens (~800 chars)
        if len(step) > 800:
            warnings.append(f"step {i}: too long ({len(step)} chars): {step[:60]}...")
            # Try to split on double equals if there are chained transformations
            parts = re.split(r"(?<=[^=])=(?=[^=])", step)
            if len(parts) > 3:
                warnings.append(f"step {i}: has {len(parts)} chained '=' — splitting")
                for j in range(len(parts) - 1):
                    cleaned.append(f"{parts[j].strip()} = {parts[j+1].strip()}")
                continue

        # Check: multiple chained equals (a = b = c = d) — split if > 2 equals
        equals_count = len(re.findall(r"(?<![=!<>])=(?!=)", step))
        if equals_count > 3:
            warnings.append(f"step {i}: {equals_count} equals signs — may need splitting")
            # Still keep it but flag it

        cleaned.append(step)

    return cleaned, warnings


# ---------------------------------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------------------------------
def normalize_step(step: str) -> str:
    """Light normalization of a step string."""
    # Normalize whitespace
    step = re.sub(r"\s+", " ", step).strip()
    # Remove trailing periods that aren't part of decimals
    step = re.sub(r"\.(\s*)$", r"\1", step)
    # Normalize common LaTeX spacing
    step = step.replace(r"\ ", " ")
    return step


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def process_trace(client, model: str, raw: dict, dry_run: bool = False) -> dict | None:
    """Process one raw trace into structured format. Returns None on failure."""
    question = raw["prompt"]["user"]
    thinking = raw["teacher"]["raw_thinking"]
    answer_text = raw["teacher"]["answer"]
    final_answer = extract_final_answer(answer_text)

    if dry_run:
        # Show what would be sent to LLM
        prompt = SEGMENTATION_PROMPT.format(question=question, reasoning=thinking[:500])
        return {
            "id": raw["id"],
            "domain": raw["domain"],
            "question": question[:200],
            "thinking_preview": thinking[:300],
            "prompt_preview": prompt[:500],
            "final_answer": final_answer,
        }

    # LLM segmentation
    steps = segment_with_llm(client, model, question, thinking)
    if not steps or len(steps) < 2:
        return None

    # Post-checks
    steps, warnings = check_step_quality(steps)
    if len(steps) < 3:
        return None

    # Normalize
    steps = [normalize_step(s) for s in steps if normalize_step(s)]

    # Final validation
    if len(steps) < 3 or len(steps) > 50:
        return None

    return {
        "id": raw["id"],
        "domain": raw["domain"],
        "difficulty": raw.get("difficulty", "unknown"),
        "question": question,
        "steps": steps,
        "final_answer": final_answer,
        "n_steps": len(steps),
        "warnings": warnings if warnings else [],
        "source_file": f"data/raw/{raw['id']}.json",
    }


def main():
    parser = argparse.ArgumentParser(description="Segment Kimi traces into atomic steps.")
    parser.add_argument("--raw-dir", default="data/raw", help="Directory of kimi_*.json files")
    parser.add_argument("--out", default="data/processed/structured_traces.jsonl", help="Output JSONL path")
    parser.add_argument("--model", default=DEFAULT_SEG_MODEL, help="OpenRouter model for segmentation")
    parser.add_argument("--max-traces", type=int, default=0, help="Max traces to process (0=all)")
    parser.add_argument("--dry-run", action="store_true", help="Show filtering stats + sample prompts only")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Concurrent LLM calls")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load all raw files
    raw_files = sorted(raw_dir.glob("kimi_*.json"))
    if not raw_files:
        print(f"No kimi_*.json files found in {raw_dir}/", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(raw_files)} raw traces.")

    # --- Phase 1: Filter ---
    candidates = []
    filter_reasons = {}
    for f in raw_files:
        raw = json.loads(f.read_text())
        keep, reason = should_keep(raw)
        if keep:
            candidates.append(raw)
        else:
            filter_reasons[reason] = filter_reasons.get(reason, 0) + 1

    print(f"\n--- Filtering ---")
    print(f"  Kept: {len(candidates)}")
    for reason, count in sorted(filter_reasons.items(), key=lambda x: -x[1]):
        print(f"  Filtered ({reason}): {count}")

    # Domain breakdown
    domain_counts = {}
    for c in candidates:
        d = c["domain"]
        domain_counts[d] = domain_counts.get(d, 0) + 1
    print(f"\n  Domain breakdown:")
    for d, count in sorted(domain_counts.items()):
        print(f"    {d}: {count}")

    if args.max_traces > 0:
        candidates = candidates[:args.max_traces]
        print(f"\n  Capped to {len(candidates)} traces (--max-traces)")

    if args.dry_run:
        print(f"\n--- Dry Run: showing 3 sample candidates ---")
        for raw in candidates[:3]:
            ans = extract_final_answer(raw["teacher"]["answer"])
            print(f"\n  ID: {raw['id']} | Domain: {raw['domain']} | Difficulty: {raw['difficulty']}")
            print(f"  Q: {raw['prompt']['user'][:120]}...")
            print(f"  Final answer: {ans}")
            print(f"  Thinking length: {len(raw['teacher']['raw_thinking'])} chars")
        print(f"\n  Total candidates: {len(candidates)}")
        print(f"  Estimated LLM cost: ~${len(candidates) * 0.0003:.2f} (at ~$0.05/M tokens)")
        return

    # --- Phase 2: LLM Segmentation ---
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    try:
        from openai import OpenAI
    except ImportError:
        print("ERROR: openai not installed. Run: uv pip install openai", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/pivotrl-distill",
            "X-Title": "PivotRL-Segmentation",
        },
    )

    # Check for already-processed IDs
    already_done = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    already_done.add(rec["id"])
                except Exception:
                    pass
        print(f"\nResuming: {len(already_done)} already segmented.")

    work = [c for c in candidates if c["id"] not in already_done]
    print(f"Segmenting {len(work)} traces with {args.model}...")

    stats = {"success": 0, "failed": 0, "total_steps": 0, "total_warnings": 0}

    def process_one(raw):
        time.sleep(REQUEST_DELAY)
        return process_trace(client, args.model, raw)

    with out_path.open("a") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_one, raw): raw for raw in work}
            for future in as_completed(futures):
                raw = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    print(f"  X [{raw['id']}] Error: {e}", file=sys.stderr)
                    stats["failed"] += 1
                    continue

                if result is None:
                    print(f"  - [{raw['id']}] Skipped (bad segmentation)")
                    stats["failed"] += 1
                    continue

                stats["success"] += 1
                stats["total_steps"] += result["n_steps"]
                stats["total_warnings"] += len(result["warnings"])

                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

                print(f"  + [{result['id']}] {result['domain']:20s} "
                      f"{result['n_steps']:3d} steps "
                      f"{'(' + str(len(result['warnings'])) + ' warnings)' if result['warnings'] else ''} "
                      f"[{stats['success']}/{len(work)}]")

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SEGMENTATION COMPLETE")
    print(f"  Success:          {stats['success']}")
    print(f"  Failed/skipped:   {stats['failed']}")
    if stats["success"] > 0:
        print(f"  Avg steps/trace:  {stats['total_steps'] / stats['success']:.1f}")
        print(f"  Total warnings:   {stats['total_warnings']}")
    print(f"  Output:           {out_path}")
    print(f"{'='*60}")
    print("\nNext: inspect output manually, then run scripts/compute_nll.py on RunPod")


if __name__ == "__main__":
    main()
