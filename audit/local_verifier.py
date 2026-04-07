#!/usr/bin/env python3
"""
local_verifier.py — Context-aware sympy verifier for step-level correctness.

Checks whether a generated step is a valid algebraic transformation from the
previous context. Does NOT just compare to expert next step — a correct
alternative path should also get reward=1.

Verification hierarchy:
  1. Primary: Is generated_step a valid transformation of previous_step? (sympy)
  2. Fallback: Is generated_step equivalent to expected_step? (sympy)
  3. Last resort: Normalized string match

Usage as module:
  from local_verifier import verify_step, StepVerifier
  reward = verify_step(previous_step, generated_step, expected_step)

Usage as standalone test:
  uv run python scripts/local_verifier.py --test
"""

import re
import signal
import sys
from contextlib import contextmanager

try:
    import sympy
    from sympy import simplify, sympify, Eq, Symbol
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
        convert_xor,
    )
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# TIMEOUT UTILITY (Unix only — safe on Mac/Linux)
# ---------------------------------------------------------------------------
@contextmanager
def timeout(seconds: int):
    """Context manager that raises TimeoutError after `seconds`."""
    def _handler(signum, frame):
        raise TimeoutError(f"Sympy call timed out after {seconds}s")
    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# PARSING UTILITIES
# ---------------------------------------------------------------------------
LATEX_CLEANUP = [
    # Unicode superscripts → Python exponents (must come before other rules)
    ("⁰", "**0"), ("¹", "**1"), ("²", "**2"), ("³", "**3"), ("⁴", "**4"),
    ("⁵", "**5"), ("⁶", "**6"), ("⁷", "**7"), ("⁸", "**8"), ("⁹", "**9"),
    # Unicode subscripts (drop — usually variable subscripts like S₀)
    ("₀", "_0"), ("₁", "_1"), ("₂", "_2"), ("₃", "_3"), ("₄", "_4"),
    # Unicode math operators
    ("·", "*"), ("×", "*"), ("−", "-"), ("–", "-"),
    (r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)"),   # \frac{a}{b} -> (a)/(b)
    (r"\\sqrt\{([^}]+)\}", r"sqrt(\1)"),                  # \sqrt{x} -> sqrt(x)
    (r"\\left\s*", ""),                                     # \left
    (r"\\right\s*", ""),                                    # \right
    (r"\\cdot", "*"),                                       # \cdot -> *
    (r"\\times", "*"),                                      # \times -> *
    (r"\\pm", "+-"),                                        # approximate
    (r"\\geq", ">="),
    (r"\\leq", "<="),
    (r"\\neq", "!="),
    (r"\\equiv", "=="),
    (r"\\pmod\{([^}]+)\}", ""),                            # drop modular notation for now
    (r"\\boxed\{([^}]+)\}", r"\1"),                        # \boxed{x} -> x
    (r"\\text\{[^}]*\}", ""),                              # \text{...} -> remove
    (r"\\[a-zA-Z]+", ""),                                  # remaining \commands -> remove
    (r"\$", ""),                                            # strip $ delimiters
    (r"[{}]", ""),                                          # strip remaining braces
]

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def clean_latex(s: str) -> str:
    """Strip LaTeX formatting to get parseable math string."""
    for pattern, repl in LATEX_CLEANUP:
        s = re.sub(pattern, repl, s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_equation_sides(expr_str: str) -> tuple[str, str] | None:
    """Split 'LHS = RHS' into two sides. Returns None if no = found."""
    # Handle chained equals: a = b = c -> check last equality
    parts = re.split(r"(?<![=!<>])=(?!=)", expr_str)
    if len(parts) >= 2:
        return parts[-2].strip(), parts[-1].strip()
    return None


def try_parse(expr_str: str) -> "sympy.Expr | None":
    """Try to parse a string into a sympy expression."""
    if not SYMPY_AVAILABLE:
        return None
    cleaned = clean_latex(expr_str)
    if not cleaned or len(cleaned) > 500:
        return None
    try:
        with timeout(2):
            return parse_expr(cleaned, transformations=TRANSFORMATIONS)
    except Exception:
        return None


def are_equivalent(expr1: "sympy.Expr", expr2: "sympy.Expr") -> bool:
    """Check if two sympy expressions are algebraically equivalent."""
    try:
        with timeout(2):
            diff = simplify(expr1 - expr2)
            return diff == 0 or diff.is_zero
    except Exception:
        return False


# ---------------------------------------------------------------------------
# NORMALIZATION FOR STRING MATCHING
# ---------------------------------------------------------------------------
def normalize_for_match(s: str) -> str:
    """Normalize a step string for fuzzy string comparison."""
    s = clean_latex(s)
    s = s.lower()
    s = re.sub(r"\s+", "", s)  # remove all whitespace
    s = re.sub(r"[(){}[\]]", "", s)  # remove brackets
    s = s.replace("**", "^")
    s = s.replace("·", "*")
    s = s.replace("×", "*")
    return s


# ---------------------------------------------------------------------------
# CORE VERIFIER
# ---------------------------------------------------------------------------
class VerifyResult:
    """Result of step verification with metadata."""
    __slots__ = ("reward", "method", "detail")

    def __init__(self, reward: int, method: str, detail: str = ""):
        self.reward = reward
        self.method = method
        self.detail = detail

    def __repr__(self):
        return f"VerifyResult(reward={self.reward}, method={self.method!r}, detail={self.detail!r})"


def verify_step(
    previous_step: str,
    generated_step: str,
    expected_step: str | None = None,
) -> VerifyResult:
    """
    Check if generated_step is a valid algebraic transformation from previous_step.

    Args:
        previous_step: The step/context immediately before the generated step.
        generated_step: The model's generated step to verify.
        expected_step: Expert's next step (soft fallback, not ground truth).

    Returns:
        VerifyResult with reward in {0, 1}.
    """
    # --- Quick rejection: malformed output ---
    if not generated_step or not generated_step.strip():
        return VerifyResult(0, "reject", "empty step")

    gen_clean = generated_step.strip()

    # Reject multi-step rambling (contains multiple STEP tags)
    if gen_clean.count("<STEP>") > 0 or gen_clean.count("</STEP>") > 0:
        return VerifyResult(0, "reject", "contains STEP tags")

    # Reject if mostly prose (> 80% alphabetic, > 100 chars, no math)
    if len(gen_clean) > 100:
        alpha_ratio = sum(c.isalpha() for c in gen_clean) / len(gen_clean)
        has_math = bool(re.search(r"[0-9=+\-*/^²³]", gen_clean))
        if alpha_ratio > 0.8 and not has_math:
            return VerifyResult(0, "reject", "prose-only")

    # --- Primary check: valid transformation from previous step ---
    if SYMPY_AVAILABLE and previous_step:
        prev_sides = extract_equation_sides(previous_step)
        gen_sides = extract_equation_sides(generated_step)

        if prev_sides and gen_sides:
            prev_lhs_expr = try_parse(prev_sides[0])
            prev_rhs_expr = try_parse(prev_sides[1])
            gen_lhs_expr = try_parse(gen_sides[0])
            gen_rhs_expr = try_parse(gen_sides[1])

            # Check: does the generated equation hold algebraically?
            if gen_lhs_expr is not None and gen_rhs_expr is not None:
                if are_equivalent(gen_lhs_expr, gen_rhs_expr):
                    # The generated step is a true equation — valid!
                    return VerifyResult(1, "sympy_valid_equation",
                                       "generated step is algebraically correct")

            # Check: is generated step a transformation of previous?
            # e.g., prev: "2x + 4 = 10" -> gen: "2x = 6" (subtracted 4)
            if prev_rhs_expr is not None and gen_rhs_expr is not None:
                if prev_lhs_expr is not None and gen_lhs_expr is not None:
                    # Check if the same operation was applied to both sides
                    try:
                        with timeout(2):
                            lhs_diff = simplify(gen_lhs_expr - prev_lhs_expr)
                            rhs_diff = simplify(gen_rhs_expr - prev_rhs_expr)
                            if are_equivalent(lhs_diff, rhs_diff):
                                return VerifyResult(1, "sympy_consistent_transform",
                                                    "same operation applied to both sides")
                    except Exception:
                        pass

        # Check: is the generated expression equivalent to some form of previous?
        gen_expr = try_parse(generated_step)
        prev_expr = try_parse(previous_step)
        if gen_expr is not None and prev_expr is not None:
            if are_equivalent(gen_expr, prev_expr):
                return VerifyResult(1, "sympy_equivalent",
                                    "algebraically equivalent to previous")

    # --- Fallback: compare to expected step ---
    if expected_step and SYMPY_AVAILABLE:
        exp_sides = extract_equation_sides(expected_step)
        gen_sides = extract_equation_sides(generated_step)

        if exp_sides and gen_sides:
            exp_rhs = try_parse(exp_sides[1])
            gen_rhs = try_parse(gen_sides[1])
            if exp_rhs is not None and gen_rhs is not None:
                if are_equivalent(exp_rhs, gen_rhs):
                    return VerifyResult(1, "sympy_matches_expected",
                                        "equivalent to expert next step")

        exp_expr = try_parse(expected_step)
        gen_expr = try_parse(generated_step)
        if exp_expr is not None and gen_expr is not None:
            if are_equivalent(exp_expr, gen_expr):
                return VerifyResult(1, "sympy_matches_expected",
                                    "equivalent to expert next step")

    # --- Last resort: normalized string match ---
    if expected_step:
        norm_gen = normalize_for_match(generated_step)
        norm_exp = normalize_for_match(expected_step)
        if norm_gen and norm_exp and norm_gen == norm_exp:
            return VerifyResult(1, "normalized_match", "exact normalized match")

    # --- Nothing matched ---
    return VerifyResult(0, "no_match", "could not verify as correct")


# ---------------------------------------------------------------------------
# BATCH VERIFY (used by audit_pivots.py and train_grpo.py)
# ---------------------------------------------------------------------------
def verify_rollouts(
    previous_step: str,
    rollouts: list[str],
    expected_step: str | None = None,
) -> list[VerifyResult]:
    """Verify a batch of rollouts from the same prefix."""
    return [verify_step(previous_step, r, expected_step) for r in rollouts]


def rollout_stats(results: list[VerifyResult]) -> dict:
    """Compute stats for a batch of rollout verifications."""
    rewards = [r.reward for r in results]
    n = len(rewards)
    n_correct = sum(rewards)
    return {
        "n": n,
        "n_correct": n_correct,
        "n_incorrect": n - n_correct,
        "all_zero": all(r == 0 for r in rewards),
        "all_one": all(r == 1 for r in rewards),
        "mixed": not all(r == 0 for r in rewards) and not all(r == 1 for r in rewards),
        "methods": [r.method for r in results],
    }


# ---------------------------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------------------------
def run_tests():
    """Run built-in test suite for the verifier."""
    if not SYMPY_AVAILABLE:
        print("ERROR: sympy not installed. Run: uv pip install sympy", file=sys.stderr)
        sys.exit(1)

    test_cases = [
        # (previous, generated, expected, should_be_reward)
        # Basic equivalence
        ("2x + 4 = 10", "2x = 6", None, 1),
        ("x + 3 = 8", "x = 5", None, 1),
        # Correct expansion
        ("(a+b)^2", "a^2 + 2*a*b + b^2", "(a+b)^2 = a^2 + 2ab + b^2", 1),
        # Commutativity
        ("a + b = 5", "b + a = 5", None, 1),
        # Wrong math
        ("2 + 3", "6", "5", 0),
        # Normalized match fallback
        ("x = 5", "x=5", "x = 5", 1),
        # Empty/malformed
        ("x = 5", "", None, 0),
        ("x = 5", "   ", None, 0),
        # Prose rejection
        ("x = 5", "Now let me think about this problem carefully and consider all the possible approaches we could take to solve it in the most elegant way", None, 0),
        # Tag injection
        ("x = 5", "x = 6 <STEP> x = 7 </STEP>", None, 0),
        # Simple evaluation
        ("17 * 16", "272", "272", 1),
        # Equivalent to expected
        ("ab = 5", "a^4 + b^4 = 175", "a^4 + b^4 = 175", 1),
    ]

    passed = 0
    failed = 0
    for i, (prev, gen, exp, expected_reward) in enumerate(test_cases):
        result = verify_step(prev, gen, exp)
        status = "PASS" if result.reward == expected_reward else "FAIL"
        if status == "FAIL":
            failed += 1
            print(f"  {status} test {i}: prev={prev!r}, gen={gen!r}, exp={exp!r}")
            print(f"         got reward={result.reward} ({result.method}: {result.detail})")
            print(f"         expected reward={expected_reward}")
        else:
            passed += 1
            print(f"  {status} test {i}: {result.method} -> reward={result.reward}")

    print(f"\n{passed}/{passed+failed} tests passed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run built-in test suite")
    args = parser.parse_args()

    if args.test:
        run_tests()
    else:
        print("Usage: python scripts/local_verifier.py --test")
        print("Or import as module: from local_verifier import verify_step")
