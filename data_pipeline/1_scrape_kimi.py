#!/usr/bin/env python3
"""
scrape_kimi.py — Generate reasoning traces from Kimi K2.5 via OpenRouter.

WHY this script exists:
  We are distilling reasoning capability from Kimi K2.5 (teacher) into Gemma-4-E2B
  (student). To do that we need a dataset of (problem → thinking trace → answer)
  triples. This script generates those triples and saves them as raw JSON so that
  format_data.py can later apply the Gemma 4 chat template and annotate pivot spans.

Budget:   $10 OpenRouter credits
Target:   2,000 samples
Model:    moonshotai/kimi-k2.5  ($0.3827/M input, $1.72/M output)
Estimate: ~$0.0022 per sample → ~$4.40 total, well within budget.

Usage:
  uv run python scripts/scrape_kimi.py --n-samples 2000
  uv run python scripts/scrape_kimi.py --n-samples 50 --dry-run

API key: loaded from .env file (OPENROUTER_API_KEY=...) or env var.
Resume:  Re-running the script skips samples already saved in data/raw/.
"""

import argparse
import json
import os
import time
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Load .env file if present (no external library needed — manual parse)
# WHY direct assignment not setdefault: setdefault silently skips keys that
# already exist in the environment (even as empty/stale values). .env always wins.
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            # strip inline comments (e.g. KEY=value  # comment)
            v = v.split("#")[0].strip()
            os.environ[k.strip()] = v

# ---------------------------------------------------------------------------
# CONFIG — change these without touching logic below
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL_ID            = "moonshotai/kimi-k2.5"
MAX_TOKENS          = 16_000  # generous cap so reasoning never gets truncated mid-thought
                              # WHY 16K not 4096: OpenRouter counts reasoning tokens against
                              # max_tokens too (confirmed: bad samples showed output_tokens=3800
                              # exactly with empty answers). Hard math problems use 3,000–8,000
                              # reasoning tokens. We let Kimi think fully and filter long sequences
                              # in format_data.py (any formatted sequence > 4096 training tokens
                              # is dropped). A complete answer with long thinking is filterable;
                              # a truncated thinking block with no answer is completely useless.
TEMPERATURE         = 0.8     # > 0 so repeated seeds produce different traces
BUDGET_HARD_LIMIT   = 8.50    # script underestimates ~1.72x vs actual dashboard
                              # $8.50 script ≈ $14.62 actual — safely under $15 total balance
RETRY_ATTEMPTS      = 3
RETRY_BACKOFF_BASE  = 2.0     # seconds; doubles each retry
REQUEST_DELAY       = 0.3     # seconds before each request per worker (gentle stagger)
MAX_WORKERS         = 5       # concurrent API calls
# WHY 5: Kimi K2.5 calls take 30–90s each. 5 concurrent requests saturates
# API throughput without hitting OpenRouter's burst rate limit. Adding more
# workers beyond 5 gives diminishing returns — you're still waiting on the
# slowest of 5 in-flight calls before the pool has a free slot.

# Pricing (USD per token, from OpenRouter page 2026-04-04)
PRICE_INPUT_PER_TOKEN  = 0.3827 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 2.96  / 1_000_000   # empirically calibrated: actual dashboard
                                               # ran ~1.72x higher than nominal $1.72/M,
                                               # likely because reasoning tokens are billed
                                               # at a premium rate that completion_tokens
                                               # doesn't distinguish from answer tokens

# ---------------------------------------------------------------------------
# SYSTEM PROMPT
# WHY: We want traces that have "pivot" moments — places where the model
# changes approach, spots an error, or has a key insight. Explicitly asking
# for this in the system prompt increases pivot density in the traces, which
# makes structural annotation more reliable.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert mathematical and logical reasoner.

When solving a problem:
1. Think through every step in full detail. Show your entire reasoning process.
2. If you realize a previous step was wrong or suboptimal, explicitly say so.
   Use phrases like "Wait,", "Actually,", "But hold on,", or "Let me reconsider."
3. If you discover a better approach mid-solution, switch to it and explain why.
4. End with a clearly delimited final answer.

Your reasoning should be honest and exploratory, not a polished proof.
Mistakes followed by corrections are expected and valuable."""

# ---------------------------------------------------------------------------
# SEED PROBLEMS
# WHY: We need diverse, challenging problems that force multi-step reasoning.
# Problems are grouped by domain. Each domain tag becomes the "domain" field
# in the JSONL schema, enabling stratified OOD evaluation later.
#
# For 2,000 samples from this seed set: seeds are sampled with replacement
# at temperature=0.8, so repeated seeds produce genuinely different traces.
# ---------------------------------------------------------------------------
SEED_PROBLEMS = [
    # --- MATH: Number Theory ---
    {"domain": "number_theory", "difficulty": "hard",
     "user": "Find all positive integers n such that n² + 3n + 5 is divisible by 7. Prove your answer is complete."},
    {"domain": "number_theory", "difficulty": "hard",
     "user": "Prove that for any integer n > 1, the number n⁵ - n is always divisible by 30."},
    {"domain": "number_theory", "difficulty": "medium",
     "user": "Find the last two digits of 7^2026. Show all steps."},
    {"domain": "number_theory", "difficulty": "hard",
     "user": "How many integers from 1 to 1000 are not divisible by any of 3, 5, or 7? Derive a formula."},
    {"domain": "number_theory", "difficulty": "hard",
     "user": "Show that there are infinitely many primes of the form 4k + 3."},

    # --- MATH: Combinatorics ---
    {"domain": "combinatorics", "difficulty": "hard",
     "user": "In how many ways can 8 non-attacking rooks be placed on a standard 8×8 chessboard? Then generalize to n rooks on an n×n board."},
    {"domain": "combinatorics", "difficulty": "hard",
     "user": "A committee of 5 is chosen from 6 men and 7 women. How many committees contain at most 2 men? Verify using complementary counting."},
    {"domain": "combinatorics", "difficulty": "hard",
     "user": "Prove the identity: C(n,0)² + C(n,1)² + ... + C(n,n)² = C(2n,n). Use two different methods."},
    {"domain": "combinatorics", "difficulty": "medium",
     "user": "How many 6-digit numbers contain exactly three distinct digits, each appearing at least once? Show systematic counting."},
    {"domain": "combinatorics", "difficulty": "hard",
     "user": "In how many ways can you tile a 2×12 board with 1×2 dominoes? Find the recurrence and closed form."},

    # --- MATH: Algebra ---
    {"domain": "algebra", "difficulty": "hard",
     "user": "Solve the system: x + y + z = 6, xy + yz + zx = 11, xyz = 6. Find all real solutions and verify."},
    {"domain": "algebra", "difficulty": "hard",
     "user": "For what values of k does the quadratic equation kx² - (k+1)x + (k-1) = 0 have two positive real roots? Derive the complete solution set."},
    {"domain": "algebra", "difficulty": "medium",
     "user": "If log₂(x) + log₄(x) + log₈(x) = 11, find x. Show all logarithm manipulations."},
    {"domain": "algebra", "difficulty": "hard",
     "user": "Find all real solutions to: √(x + 5) + √(x - 3) = √(4x - 7). Verify each solution."},
    {"domain": "algebra", "difficulty": "hard",
     "user": "Given that a + b = 5 and a² + b² = 15, find a⁴ + b⁴ and a⁵ + b⁵ without solving for a and b individually."},

    # --- MATH: Probability ---
    {"domain": "probability", "difficulty": "hard",
     "user": "Three people each independently pick a random number from {1, 2, 3, 4, 5}. What is the probability that no two people pick the same number? Then compute the expected value of the maximum of the three numbers."},
    {"domain": "probability", "difficulty": "hard",
     "user": "A biased coin has probability p of heads. If you flip it until you get two consecutive heads, what is the expected number of flips? Derive from first principles."},
    {"domain": "probability", "difficulty": "hard",
     "user": "You have a bag with 5 red and 3 blue balls. You draw balls without replacement until you get a red ball. What is the expected number of draws? Solve using conditional expectation."},
    {"domain": "probability", "difficulty": "medium",
     "user": "In a group of 30 people, what is the probability that at least two share a birthday? Calculate exactly and approximately."},
    {"domain": "probability", "difficulty": "hard",
     "user": "A random walk on the integers starts at 0. At each step, move +1 with probability 2/3 and -1 with probability 1/3. What is the probability of ever returning to 0?"},

    # --- MATH: Calculus / Analysis ---
    {"domain": "calculus", "difficulty": "hard",
     "user": "Evaluate the integral ∫₀^∞ (sin x / x) dx. Explain the technique used and why standard methods fail first."},
    {"domain": "calculus", "difficulty": "hard",
     "user": "Find the maximum value of f(x,y) = x²y subject to the constraint x² + y² = 3. Use Lagrange multipliers and verify with substitution."},
    {"domain": "calculus", "difficulty": "medium",
     "user": "Does the series Σ (n=1 to ∞) of 1/(n·ln(n)) converge? Apply multiple convergence tests and explain which is most efficient."},
    {"domain": "calculus", "difficulty": "hard",
     "user": "Prove that e^x ≥ 1 + x for all real x, with equality only at x=0. Then use this to prove that e > 2.71."},
    {"domain": "calculus", "difficulty": "hard",
     "user": "Find all functions f: ℝ→ℝ satisfying f(x+y) = f(x)·f(y) for all x,y, and f(0) = 1. Prove your answer is complete."},

    # --- LOGIC & PUZZLES ---
    {"domain": "logic", "difficulty": "hard",
     "user": "You have 12 balls, identical in appearance, but one is a different weight (could be heavier or lighter). Using a balance scale exactly 3 times, identify the odd ball and determine if it is heavier or lighter. Describe the complete strategy."},
    {"domain": "logic", "difficulty": "medium",
     "user": "100 prisoners are each assigned a number 1-100. Boxes numbered 1-100 each contain a random prisoner number. Each prisoner may open 50 boxes. If all 100 find their own number, they go free. What strategy maximizes their probability of success, and what is that probability?"},
    {"domain": "logic", "difficulty": "hard",
     "user": "On an island, every inhabitant is either a knight (always tells truth) or a knave (always lies). You meet three inhabitants A, B, C. A says 'At least one of us is a knave.' B says 'At most one of us is a knight.' C says 'A is a knave.' Determine the type of each."},
    {"domain": "logic", "difficulty": "medium",
     "user": "A bat and ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost? After answering, explain why the intuitive answer is wrong and the mechanism behind the cognitive bias."},
    {"domain": "logic", "difficulty": "hard",
     "user": "Three mathematicians are each wearing a hat that is either red or blue (chosen randomly). They can see each other's hats but not their own. Simultaneously, each either guesses their own hat color or passes. They win if at least one guesses correctly and none guesses wrong. Find an optimal strategy with probability > 50%."},

    # --- COMPUTER SCIENCE ---
    {"domain": "cs_algorithms", "difficulty": "hard",
     "user": "Explain why merge sort is O(n log n) in the worst case but insertion sort is O(n²). Then describe a scenario where insertion sort would be preferable in practice. Provide a rigorous argument."},
    {"domain": "cs_algorithms", "difficulty": "hard",
     "user": "Given an array of n integers, find the maximum sum subarray in O(n) time. Prove your algorithm's correctness using a loop invariant."},
    {"domain": "cs_algorithms", "difficulty": "hard",
     "user": "Prove that the halting problem is undecidable. Walk through every step of the proof by contradiction, explaining the logical structure."},
    {"domain": "cs_algorithms", "difficulty": "medium",
     "user": "A hash table uses chaining for collision resolution. If the load factor is α, what is the expected time for a successful search? Derive from the probability model."},
    {"domain": "cs_algorithms", "difficulty": "hard",
     "user": "Explain the P vs NP problem. Define P and NP formally, give an example of an NP-complete problem, and explain what NP-completeness means via polynomial-time reduction."},

    # --- PHYSICS ---
    {"domain": "physics", "difficulty": "hard",
     "user": "A ball is thrown horizontally from a cliff of height h with initial speed v₀. Derive the time of flight, horizontal range, and impact angle. Then find the initial speed that maximizes the range when the cliff height is also a variable."},
    {"domain": "physics", "difficulty": "hard",
     "user": "Derive the equation for the period of a simple pendulum for small angles. Then explain why the approximation breaks down for large angles and estimate the error at 30 degrees."},
    {"domain": "physics", "difficulty": "hard",
     "user": "A 2 kg block is on a frictionless inclined plane of angle 30°. A horizontal force F is applied. Find the minimum F to prevent sliding and the minimum F to cause sliding up the plane, given μs = 0.4."},
    {"domain": "physics", "difficulty": "medium",
     "user": "Explain the twin paradox in special relativity. Why does the traveling twin age less? Address the apparent symmetry violation: if all motion is relative, why aren't the twins symmetric?"},
    {"domain": "physics", "difficulty": "hard",
     "user": "Derive the terminal velocity of a sphere falling through a viscous fluid using dimensional analysis. Then verify using Stokes' law."},

    # --- COMPETITIVE MATH (AMC/AIME style) ---
    {"domain": "competition_math", "difficulty": "hard",
     "user": "Let S = 1 + 11 + 111 + 1111 + ... (n terms). Find a closed-form expression for S in terms of n. Then find the remainder when the 20-term sum is divided by 9."},
    {"domain": "competition_math", "difficulty": "hard",
     "user": "In triangle ABC, the angle bisector from A meets BC at D. If AB = 6, AC = 9, BC = 10, find BD. Then find the length of the angle bisector AD."},
    {"domain": "competition_math", "difficulty": "hard",
     "user": "How many ordered triples (a, b, c) of positive integers satisfy a·b·c = 1000? Show your factoring strategy systematically."},
    {"domain": "competition_math", "difficulty": "hard",
     "user": "Circles O₁ and O₂ of radii 3 and 5 respectively are externally tangent. Find the length of their common external tangent. Generalize to radii r and R."},
    {"domain": "competition_math", "difficulty": "hard",
     "user": "The sum of the first n terms of an arithmetic sequence is 3n² + 2n. Find the 10th term and the common difference. Verify by computing partial sums directly."},
]


# ---------------------------------------------------------------------------
# COST TRACKING
# ---------------------------------------------------------------------------
class BudgetTracker:
    """
    Tracks estimated API spend in real time — thread-safe.

    WHY thread-safe: With MAX_WORKERS concurrent threads all calling record()
    simultaneously, non-atomic read-modify-write on self.total_cost would cause
    a race condition. Two threads could both read the same value, both add their
    cost, and one update would be silently lost. threading.Lock prevents this.

    WHY: OpenRouter charges per token. Tracking spend sample-by-sample lets
    us stop gracefully before hitting the credit limit, avoiding surprise bills.
    """
    def __init__(self, hard_limit: float):
        self.hard_limit = hard_limit
        self.total_cost = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.n_samples = 0
        self._lock = threading.Lock()   # protects all shared counters

    def record(self, input_tokens: int, output_tokens: int):
        cost = (input_tokens  * PRICE_INPUT_PER_TOKEN +
                output_tokens * PRICE_OUTPUT_PER_TOKEN)
        with self._lock:
            self.total_cost          += cost
            self.total_input_tokens  += input_tokens
            self.total_output_tokens += output_tokens
            self.n_samples           += 1
        return cost

    def over_budget(self) -> bool:
        with self._lock:
            return self.total_cost >= self.hard_limit

    def summary(self) -> str:
        with self._lock:
            return (f"Samples: {self.n_samples} | "
                    f"Spend: ${self.total_cost:.4f} / ${self.hard_limit:.2f} | "
                    f"Tokens in: {self.total_input_tokens:,} out: {self.total_output_tokens:,}")


# ---------------------------------------------------------------------------
# API CALL
# WHY the OpenAI SDK:
#   OpenRouter is explicitly built as an OpenAI-compatible API — same endpoint
#   structure, same auth header, same response schema. The openai Python SDK
#   is the correct client. It handles connection pooling, retries, and response
#   parsing. We just point it at OpenRouter's base URL.
# ---------------------------------------------------------------------------
def call_kimi(client, system: str, user: str) -> dict:
    """
    Call Kimi via the OpenAI-compatible OpenRouter API.

    WHY include_reasoning=True:
      Kimi K2.5 natively returns its thinking as a separate "reasoning" field
      when this flag is set. We get clean pre-separated (thinking, answer)
      pairs without any string parsing — maps directly to our JSONL schema.

    Returns a dict with keys:
      thinking      : str  — raw reasoning trace
      answer        : str  — final answer only
      input_tokens  : int
      output_tokens : int
      model         : str
      timestamp     : str
    """
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                extra_body={"include_reasoning": True},
            )

            msg = response.choices[0].message
            # OpenRouter returns reasoning in .reasoning or .reasoning_content
            # depending on the model. Check both defensively.
            thinking = (getattr(msg, "reasoning",         None) or
                        getattr(msg, "reasoning_content", None) or "")
            answer   = msg.content or ""

            # Guard: empty answer means the model was truncated mid-reasoning.
            # finish_reason "length" = hit max_tokens before completing.
            # Treat both as retriable failures — a sample with no answer is
            # completely useless for distillation training.
            finish_reason = response.choices[0].finish_reason
            if not answer.strip() or finish_reason == "length":
                out_tok = response.usage.completion_tokens
                raise ValueError(
                    f"Empty answer (finish_reason={finish_reason!r}, "
                    f"output_tokens={out_tok}). Model likely truncated."
                )

            return {
                "thinking":      thinking.strip(),
                "answer":        answer.strip(),
                "input_tokens":  response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "model":         response.model,
                "timestamp":     datetime.utcnow().isoformat() + "Z",
            }

        except Exception as e:
            wait = RETRY_BACKOFF_BASE ** attempt
            print(f"  [attempt {attempt+1}/{RETRY_ATTEMPTS}] Error: {e}. "
                  f"Retrying in {wait:.0f}s...", file=sys.stderr)
            if attempt < RETRY_ATTEMPTS - 1:
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate reasoning traces from Kimi K2.5.")
    parser.add_argument("--n-samples", type=int, default=2000, help="Total samples to generate")
    parser.add_argument("--out-dir",   default="data/raw",     help="Output directory")
    parser.add_argument("--dry-run",   action="store_true",    help="Print first prompt, don't call API")
    parser.add_argument("--seed",      type=int, default=42,   help="Random seed for reproducibility")
    args = parser.parse_args()

    # Load API key from .env (already parsed at module import) or environment
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key and not args.dry_run:
        print("ERROR: OPENROUTER_API_KEY not set. Add it to your .env file.", file=sys.stderr)
        sys.exit(1)

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
            "X-Title":      "PivotRL-Distillation",
        },
    )

    budget = BudgetTracker(hard_limit=BUDGET_HARD_LIMIT)

    # Build the full sample list by sampling seeds with replacement.
    # WHY: We want 2,000 samples but have ~46 seeds. At temperature=0.8,
    # the same problem generates a meaningfully different reasoning trace
    # each time — different approaches, different pivot moments. This gives
    # us real variation, not just copies.
    seed_pool  = SEED_PROBLEMS * (args.n_samples // len(SEED_PROBLEMS) + 1)
    sample_plan = random.sample(seed_pool, args.n_samples)

    # --- Dry run: just show the first prompt and exit ---
    if args.dry_run:
        print("=== DRY RUN — first prompt that would be sent ===")
        print(f"SYSTEM:\n{SYSTEM_PROMPT}\n")
        s = sample_plan[0]
        print(f"USER ({s['domain']}, {s['difficulty']}):\n{s['user']}")
        print("\nEstimated cost for full run:")
        est = args.n_samples * (270 * PRICE_INPUT_PER_TOKEN + 1800 * PRICE_OUTPUT_PER_TOKEN)
        print(f"  {args.n_samples} samples × ~$0.0032 = ~${est:.2f}")
        return

    # --- Resume: find already-completed sample IDs ---
    existing = {int(f.stem.split("_")[1]) for f in out_dir.glob("kimi_*.json")}
    print(f"Resuming: {len(existing)} samples already done, "
          f"{args.n_samples - len(existing)} remaining.")

    # Build work list: only samples not yet completed
    work_items = [(idx, seed) for idx, seed in enumerate(sample_plan)
                  if idx not in existing]

    # -------------------------------------------------------------------------
    # WHY ThreadPoolExecutor (not asyncio, not multiprocessing):
    #
    #   - asyncio requires an async-compatible HTTP client (httpx.AsyncClient).
    #     The openai SDK supports async but it would mean rewriting call_kimi().
    #     ThreadPoolExecutor lets each thread use the existing sync call_kimi()
    #     unchanged — the GIL releases during I/O so threads truly run in parallel
    #     for network-bound work.
    #
    #   - multiprocessing is for CPU-bound work (e.g., data preprocessing).
    #     It has high startup cost and can't share the BudgetTracker easily.
    #     Overkill here — we're just waiting on HTTP responses.
    #
    #   - 5 workers = 5 concurrent Kimi calls. Each call takes 30–90s, so we
    #     complete ~4–10 samples/minute instead of 1–2 with sequential calls.
    # -------------------------------------------------------------------------
    total_work = len(work_items)
    workers_active = min(MAX_WORKERS, total_work)
    print(f"Launching {workers_active} parallel workers for {total_work} samples...", flush=True)

    def process_one(idx_seed):
        """Worker function: called by each thread for one (idx, seed) pair."""
        idx, seed = idx_seed

        if budget.over_budget():
            return None   # signal: stop accepting new work

        # Small stagger so all 5 workers don't fire simultaneously at startup.
        # WHY idx % MAX_WORKERS: worker 0 fires immediately, worker 1 after 0.3s,
        # etc. After the first wave, workers pick up new tasks immediately.
        time.sleep(REQUEST_DELAY * (idx % MAX_WORKERS))

        # Log that we're starting — visible immediately, before the slow API call.
        # flush=True forces the line out now even if stdout is buffered (common in
        # threaded code where Python may hold output in a per-thread buffer).
        print(f"  → [{idx:05d}] {seed['domain']:20s} starting...", flush=True)

        try:
            result = call_kimi(client, SYSTEM_PROMPT, seed["user"])
        except Exception as e:
            print(f"  ✗ [{idx:05d}] FAILED: {e}", file=sys.stderr, flush=True)
            return None

        budget.record(result["input_tokens"], result["output_tokens"])

        record = {
            "id":         f"kimi_{idx:05d}",
            "source":     MODEL_ID,
            "domain":     seed["domain"],
            "difficulty": seed["difficulty"],
            "prompt": {
                "system": SYSTEM_PROMPT,
                "user":   seed["user"],
            },
            "teacher": {
                "raw_thinking": result["thinking"],
                "answer":       result["answer"],
            },
            "metadata": {
                "openrouter_model": result["model"],
                "generation_timestamp": result["timestamp"],
                "input_tokens":  result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "cost_usd": round(
                    result["input_tokens"]  * PRICE_INPUT_PER_TOKEN +
                    result["output_tokens"] * PRICE_OUTPUT_PER_TOKEN,
                    6
                ),
            },
            # Filled in by format_data.py, not here.
            "pivot_annotations": {"structural": [], "gradient": []},
            "formatted_text": None,
            "token_count":    None,
        }

        # Atomic write: write to .tmp then rename.
        # WHY: If two workers finish near-simultaneously and write to different
        # files (they always do — each idx is unique), there's no conflict.
        # But if the process crashes mid-write, a .tmp file is left rather than
        # a half-written JSON that would look "complete" on next resume.
        out_path  = out_dir / f"kimi_{idx:05d}.json"
        tmp_path  = out_dir / f"kimi_{idx:05d}.tmp"
        tmp_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        tmp_path.rename(out_path)   # atomic on POSIX (Mac/Linux)

        done_so_far = budget.n_samples  # thread-safe read inside BudgetTracker
        print(f"  ✓ [{idx:05d}] {seed['domain']:20s} "
              f"[{done_so_far}/{total_work}] | {budget.summary()}", flush=True)
        return idx

    # --- Parallel generation ---
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_one, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result_idx = future.result()
            except Exception as e:
                # Catches any exception that escaped process_one (shouldn't happen,
                # but guards against the final summary being silently skipped).
                print(f"  ✗ Unexpected worker error: {e}", file=sys.stderr, flush=True)
                continue
            if result_idx is not None:
                completed += 1
            if budget.over_budget():
                print(f"\nBudget limit reached — cancelling pending futures.", flush=True)
                for f in futures:
                    f.cancel()
                break

    # --- Final summary ---
    print("\n" + "="*60)
    print("GENERATION COMPLETE")
    print(budget.summary())
    files = list(out_dir.glob("kimi_*.json"))
    print(f"Files saved: {len(files)} in {out_dir}/")
    print("="*60)
    print("\nNext step: uv run python scripts/format_data.py")


if __name__ == "__main__":
    main()
