#!/usr/bin/env python3
"""
math_verifier.py — Robust outcome-level math answer verifier.

Extracts the final answer from a generated solution and checks correctness.
Handles: \boxed{}, unicode, LaTeX, fractions, decimals, symbolic expressions.

Verification pipeline:
  1. Extract answer (boxed > last equation > last number)
  2. Normalize (strip LaTeX, unicode, whitespace)
  3. Try sympy symbolic equality
  4. Try numeric evaluation (substitute test values)
  5. Try string normalization match

Usage:
  from math_verifier import verify_answer, extract_answer
  reward = verify_answer(generated_solution, ground_truth_answer)
"""

import re
import signal
from contextlib import contextmanager

try:
    import sympy
    from sympy import simplify, sympify, N
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
        convert_xor,
    )
    from sympy.parsing.latex import parse_latex
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# TIMEOUT
# ---------------------------------------------------------------------------
@contextmanager
def timeout(seconds: int):
    def _handler(signum, frame):
        raise TimeoutError(f"timed out after {seconds}s")
    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------------------
# UNICODE + LATEX NORMALIZATION
# ---------------------------------------------------------------------------
UNICODE_MAP = {
    "⁰": "**0", "¹": "**1", "²": "**2", "³": "**3", "⁴": "**4",
    "⁵": "**5", "⁶": "**6", "⁷": "**7", "⁸": "**8", "⁹": "**9",
    "₀": "0",  "₁": "1",  "₂": "2",  "₃": "3",  "₄": "4",
    "₅": "5",  "₆": "6",  "₇": "7",  "₈": "8",  "₉": "9",
    "·": "*", "×": "*", "÷": "/",
    "−": "-", "–": "-", "—": "-",
    "π": "pi", "∞": "oo",
    "√": "sqrt", "∑": "Sum", "∏": "Product",
    "\u00bd": "(1/2)",   # ½
    "\u00bc": "(1/4)",   # ¼
    "\u00be": "(3/4)",   # ¾
}

LATEX_SUBS = [
    (r"\\dfrac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)"),
    (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)"),
    (r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)"),
    (r"\\sqrt\[(\d+)\]\{([^{}]+)\}", r"(\2)**(1/\1)"),
    (r"\\left\s*[\(\[\{]", "("),
    (r"\\right\s*[\)\]\}]", ")"),
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\cdot", "*"),
    (r"\\times", "*"),
    (r"\\div", "/"),
    (r"\\pm", ""),
    (r"\\geq", ">="),
    (r"\\leq", "<="),
    (r"\\neq", "!="),
    (r"\\infty", "oo"),
    (r"\\pi", "pi"),
    (r"\\boxed\{([^{}]+)\}", r"\1"),
    (r"\\text\{[^{}]*\}", ""),
    (r"\\mathrm\{([^{}]+)\}", r"\1"),
    (r"\\mathbf\{([^{}]+)\}", r"\1"),
    (r"\\[a-zA-Z]+\*?", ""),
    (r"\$", ""),
    (r"[{}]", ""),
    (r",(?=\d{3})", ""),      # remove thousand separators: 1,000 -> 1000
]


def normalize_math(s: str) -> str:
    """Normalize a math string for parsing or comparison."""
    if not s:
        return ""
    # Unicode substitutions (literal, not regex)
    for uc, repl in UNICODE_MAP.items():
        s = s.replace(uc, repl)
    # LaTeX cleanup (regex)
    for pat, repl in LATEX_SUBS:
        s = re.sub(pat, repl, s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_compare(s: str) -> str:
    """Aggressive normalization for string comparison."""
    s = normalize_math(s)
    s = s.lower()
    # Strip currency/unit prefixes and suffixes common in GSM8K
    s = re.sub(r"\\?\$", "", s)          # $64 or \$64 -> 64
    s = re.sub(r",(?=\d{3})", "", s)      # 1,000 -> 1000
    s = re.sub(r"(\d+)\s*(dollars?|cents?|hours?|minutes?|days?|years?|meters?|km|mph|lbs?|kg)", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[(){}[\]]", "", s)
    s = s.replace("**", "^")
    # Normalize trailing .0
    s = re.sub(r"^(-?\d+)\.0+$", r"\1", s)
    return s


# ---------------------------------------------------------------------------
# ANSWER EXTRACTION
# ---------------------------------------------------------------------------
def extract_answer(text: str) -> str:
    """
    Extract the final answer from a generated solution.

    Priority:
      1. Last \boxed{...} expression
      2. 'the answer is X' patterns
      3. Last standalone equation (RHS)
      4. Last numeric expression
    """
    if not text:
        return ""

    # 1. \boxed{...} — handle nested braces
    boxed_matches = _extract_boxed(text)
    if boxed_matches:
        return boxed_matches[-1].strip()

    # 2. Natural language patterns
    nl_patterns = [
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s]?\s*\\?\$?\s*([\d,]+(?:\.\d+)?)",
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:\s]?\s*([^\n\.]{1,80})",
        r"(?:therefore|thus|so|total)[^.]*?(?:is|=|:)\s*\\?\$?\s*([\d,]+(?:\.\d+)?)",
        r"=\s*\\?\$?\s*([\d,]+(?:\.\d+)?)\s*$",
    ]
    for pat in nl_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate and len(candidate) < 100:
                return candidate

    # 3. Last standalone number (with optional $ prefix) on its own line
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in reversed(lines):
        # Match: 42, $42, $42.00, 1,234
        m = re.match(r"^\\?\$?\s*([\d,]+(?:\.\d+)?)$", line)
        if m:
            return m.group(1).replace(",", "")
        if re.match(r"^[-+]?\d+(\.\d+)?$", line):
            return line
        if re.match(r"^[a-zA-Z]\s*=\s*.+$", line):
            return line.split("=", 1)[1].strip()

    # 4. Last number anywhere in text (last resort)
    nums = re.findall(r"\\?\$?\s*([\d,]+(?:\.\d+)?)", text)
    if nums:
        return nums[-1].replace(",", "")

    return ""


def _extract_boxed(text: str) -> list[str]:
    """Extract all \\boxed{...} contents, handling nested braces."""
    results = []
    i = 0
    while i < len(text):
        idx = text.find(r"\boxed{", i)
        if idx == -1:
            break
        start = idx + len(r"\boxed{")
        depth = 1
        j = start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[start:j-1])
        i = j
    return results


# ---------------------------------------------------------------------------
# SYMPY PARSING
# ---------------------------------------------------------------------------
TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def try_parse(s: str):
    """Try to parse string as sympy expression. Returns None on failure."""
    if not SYMPY_AVAILABLE or not s:
        return None
    s = normalize_math(s)
    if not s or len(s) > 300:
        return None
    # Try parse_expr first
    try:
        with timeout(3):
            return parse_expr(s, transformations=TRANSFORMATIONS)
    except Exception:
        pass
    # Try parse_latex as fallback
    try:
        with timeout(3):
            return parse_latex(s)
    except Exception:
        pass
    return None


def are_equal(expr1, expr2) -> bool:
    """Check symbolic equality, with numeric fallback."""
    if expr1 is None or expr2 is None:
        return False
    try:
        with timeout(3):
            diff = simplify(expr1 - expr2)
            if diff == 0 or diff.is_zero:
                return True
    except Exception:
        pass
    # Numeric evaluation fallback
    try:
        with timeout(2):
            v1 = float(N(expr1, 15))
            v2 = float(N(expr2, 15))
            return abs(v1 - v2) < 1e-6
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# MAIN VERIFIER
# ---------------------------------------------------------------------------
def verify_answer(
    generated: str,
    ground_truth: str,
    *,
    extracted_gen: str | None = None,
) -> tuple[int, str]:
    """
    Verify if generated solution's final answer matches ground truth.

    Args:
        generated: Full generated solution text.
        ground_truth: Ground truth answer string.
        extracted_gen: Pre-extracted answer (skips extraction if provided).

    Returns:
        (reward, method) where reward ∈ {0, 1} and method is a debug string.
    """
    gen_answer = extracted_gen if extracted_gen is not None else extract_answer(generated)
    gt = ground_truth.strip()

    if not gen_answer:
        return 0, "no_answer_extracted"

    # --- 1. Exact string match (after basic strip) ---
    if gen_answer.strip() == gt:
        return 1, "exact_match"

    # --- 2. Normalized string match ---
    if normalize_for_compare(gen_answer) == normalize_for_compare(gt):
        return 1, "normalized_match"

    # --- 3. Sympy symbolic equality ---
    if SYMPY_AVAILABLE:
        gen_expr = try_parse(gen_answer)
        gt_expr = try_parse(gt)
        if are_equal(gen_expr, gt_expr):
            return 1, "sympy_equal"

        # Try parsing GT from boxed if it looks like LaTeX
        gt_boxed = _extract_boxed(gt)
        if gt_boxed:
            gt_expr2 = try_parse(gt_boxed[-1])
            if are_equal(gen_expr, gt_expr2):
                return 1, "sympy_equal_boxed"

    return 0, "no_match"


# ---------------------------------------------------------------------------
# BATCH VERIFY (for GRPO reward computation)
# ---------------------------------------------------------------------------
def batch_verify(
    generated_solutions: list[str],
    ground_truth: str,
) -> list[int]:
    """Verify a batch of rollouts against one ground truth. Returns list of 0/1."""
    rewards = []
    for sol in generated_solutions:
        r, _ = verify_answer(sol, ground_truth)
        rewards.append(r)
    return rewards


# ---------------------------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------------------------
def _test():
    cases = [
        # (generated_solution, ground_truth, expected_reward)
        ("The answer is \\boxed{42}", "42", 1),
        ("Therefore x = 5", "5", 1),
        ("\\boxed{\\frac{1}{2}}", "1/2", 1),
        ("\\boxed{0.5}", "1/2", 1),
        ("\\boxed{2\\sqrt{3}}", "2*sqrt(3)", 1),
        ("The answer is 7", "42", 0),
        ("No answer here", "5", 0),
        # Unicode
        ("\\boxed{a⁴ + b⁴ = 175}", "175", 0),   # full expr != number
        ("The final answer is \\boxed{175}", "175", 1),
        # Fractions
        ("\\boxed{\\frac{3}{4}}", "0.75", 1),
        # Negative
        ("\\boxed{-7}", "-7", 1),
    ]
    passed = failed = 0
    for gen, gt, expected in cases:
        r, method = verify_answer(gen, gt)
        status = "PASS" if r == expected else "FAIL"
        if r != expected:
            failed += 1
            print(f"  {status}: gen={gen!r}, gt={gt!r}")
            print(f"         got {r} ({method}), expected {expected}")
        else:
            passed += 1
            print(f"  {status}: {method!r}")
    print(f"\n{passed}/{passed+failed} tests passed.")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        _test()
    else:
        # Quick demo
        sol = "We have x² + y² = 25. Solving gives x = \\boxed{3}."
        gt = "3"
        r, method = verify_answer(sol, gt)
        print(f"reward={r}, method={method}")
        print(f"extracted: {extract_answer(sol)!r}")
