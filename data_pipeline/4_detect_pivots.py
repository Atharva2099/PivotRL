#!/usr/bin/env python3
"""
detect_pivots.py — Detect pivot regions from step NLL scores.

Uses local spike detection (not fixed percentile thresholds) to find steps
where the student model is genuinely surprised. Merges consecutive spikes
into regions and selects one pivot start per region.

Runs locally (no GPU needed).

Usage:
  python scripts/detect_pivots.py
  python scripts/detect_pivots.py --input data/processed/step_nll.jsonl
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# SPIKE DETECTION
# ---------------------------------------------------------------------------
def detect_spikes(
    nlls: list[float],
    window: int = 3,
    n_sigma: float = 1.0,
    min_nll: float = 0.5,
) -> list[int]:
    """Find steps with NLL significantly above local neighborhood.

    A step is a spike if:
      nll[i] > local_mean + n_sigma * local_std  AND  nll[i] > min_nll

    where local_mean/std are computed from surrounding `window` steps
    (excluding the step itself).
    """
    n = len(nlls)
    if n < 3:
        return []

    spikes = []
    for i in range(n):
        # Get neighborhood (excluding self)
        neighbors = []
        for j in range(max(0, i - window), min(n, i + window + 1)):
            if j != i:
                neighbors.append(nlls[j])

        if not neighbors:
            continue

        local_mean = statistics.mean(neighbors)
        local_std = statistics.stdev(neighbors) if len(neighbors) > 1 else 0.0

        threshold = local_mean + n_sigma * max(local_std, 0.1)  # floor std at 0.1

        if nlls[i] > threshold and nlls[i] > min_nll:
            spikes.append(i)

    return spikes


def percentile_fallback(
    nlls: list[float],
    p_low: float = 0.50,
    p_high: float = 0.85,
) -> list[int]:
    """Fallback: mark steps in the p_low to p_high NLL range."""
    if not nlls:
        return []
    sorted_nlls = sorted(nlls)
    n = len(sorted_nlls)
    low_val = sorted_nlls[int(p_low * n)]
    high_val = sorted_nlls[min(int(p_high * n), n - 1)]

    return [i for i, nll in enumerate(nlls) if low_val <= nll <= high_val]


# ---------------------------------------------------------------------------
# REGION MERGING
# ---------------------------------------------------------------------------
def merge_into_regions(
    spike_indices: list[int],
    nlls: list[float],
    max_gap: int = 1,
) -> list[dict]:
    """Merge consecutive spike steps into regions.

    Steps within `max_gap` of each other are merged.
    Returns list of region dicts with start_step, end_step, nll stats.
    """
    if not spike_indices:
        return []

    spike_indices = sorted(set(spike_indices))
    regions = []
    current_start = spike_indices[0]
    current_end = spike_indices[0]

    for idx in spike_indices[1:]:
        if idx <= current_end + max_gap + 1:
            current_end = idx
        else:
            regions.append(_make_region(current_start, current_end, nlls))
            current_start = idx
            current_end = idx

    regions.append(_make_region(current_start, current_end, nlls))
    return regions


def _make_region(start: int, end: int, nlls: list[float]) -> dict:
    region_nlls = nlls[start : end + 1]
    return {
        "start_step": start,
        "end_step": end,
        "length": end - start + 1,
        "nll_mean": round(statistics.mean(region_nlls), 4),
        "nll_max": round(max(region_nlls), 4),
        "pivot_step": start,  # suppression rule: first step of region
    }


# ---------------------------------------------------------------------------
# MAIN DETECTION LOGIC
# ---------------------------------------------------------------------------
def detect_pivots_for_trace(
    nlls: list[float],
    min_pivots: int = 1,
    max_pivots: int = 5,
) -> list[dict]:
    """Detect pivot regions for one trace.

    Primary: spike detection.
    Fallback: percentile if spike detection finds too few/many.
    """
    # Primary: spike detection
    spikes = detect_spikes(nlls)

    # If too few, relax threshold
    if len(spikes) < min_pivots:
        spikes = detect_spikes(nlls, n_sigma=0.5)

    # If still too few, use percentile fallback
    if len(spikes) < min_pivots:
        spikes = percentile_fallback(nlls)

    # Merge into regions
    regions = merge_into_regions(spikes, nlls)

    # Cap at max_pivots (keep highest NLL regions)
    if len(regions) > max_pivots:
        regions.sort(key=lambda r: r["nll_max"], reverse=True)
        regions = regions[:max_pivots]
        regions.sort(key=lambda r: r["start_step"])

    return regions


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Detect pivot regions from step NLL scores.")
    parser.add_argument("--input", default="data/processed/step_nll.jsonl")
    parser.add_argument("--output", default="data/processed/pivot_annotations.jsonl")
    parser.add_argument("--min-pivots", type=int, default=1)
    parser.add_argument("--max-pivots", type=int, default=5)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: {input_path} not found. Run compute_nll.py first.", file=sys.stderr)
        sys.exit(1)

    with input_path.open() as f:
        nll_records = [json.loads(line) for line in f]

    print(f"Processing {len(nll_records)} traces...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_pivots = 0
    total_region_length = 0
    no_pivot_count = 0
    pivot_count_dist = {}

    with output_path.open("w") as fout:
        for rec in nll_records:
            nlls = rec["step_nlls"]
            regions = detect_pivots_for_trace(
                nlls,
                min_pivots=args.min_pivots,
                max_pivots=args.max_pivots,
            )

            n_pivots = len(regions)
            total_pivots += n_pivots
            total_region_length += sum(r["length"] for r in regions)
            pivot_count_dist[n_pivots] = pivot_count_dist.get(n_pivots, 0) + 1
            if n_pivots == 0:
                no_pivot_count += 1

            record = {
                "id": rec["id"],
                "domain": rec.get("domain", ""),
                "n_steps": rec["n_steps"],
                "n_pivots": n_pivots,
                "pivot_regions": regions,
                "step_nlls": nlls,  # keep for downstream use
            }

            fout.write(json.dumps(record) + "\n")

            # Log
            pivot_steps = [r["pivot_step"] for r in regions]
            print(f"  {rec['id']} | {rec['n_steps']} steps | "
                  f"{n_pivots} pivots at steps {pivot_steps}")

    # --- Summary ---
    n = len(nll_records)
    print(f"\n{'='*60}")
    print("PIVOT DETECTION COMPLETE")
    print(f"  Traces:              {n}")
    print(f"  Total pivot regions: {total_pivots}")
    if n > 0:
        print(f"  Avg pivots/trace:    {total_pivots / n:.1f}")
        print(f"  Avg region length:   {total_region_length / max(total_pivots, 1):.1f} steps")
        print(f"  Traces with 0 pivots: {no_pivot_count} ({100 * no_pivot_count / n:.0f}%)")
    print(f"  Pivot count distribution:")
    for k in sorted(pivot_count_dist.keys()):
        print(f"    {k} pivots: {pivot_count_dist[k]} traces")
    print(f"  Output:              {output_path}")
    print(f"{'='*60}")
    print("\nNext: python scripts/audit_pivots.py")


if __name__ == "__main__":
    main()
