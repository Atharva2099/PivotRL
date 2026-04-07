# PivotRL — Distilling Reasoning at Pivot States

**Distilling Kimi K2.5 → Gemma 4 E4B via step-level RL at "pivot" states**

> *Pivot states* are reasoning steps where the student model is most surprised by the teacher — identified by spikes in teacher-forced NLL. The hypothesis: focusing RL updates at these states transfers the highest-value reasoning patterns more efficiently than uniform SFT.

---

## Results (GSM8K, 200 problems)

| Model | Correct | Accuracy | Δ vs Base |
|-------|---------|----------|-----------|
| Gemma 4 E4B (base) | 171 / 200 | **85.5%** | — |
| SFT-B: pivot-weighted (ours) | 160 / 200 | **80.0%** | −5.5% |
| SFT-A: uniform SFT (baseline) | 149 / 200 | **74.5%** | −11.0% |

**Key finding:** Fine-tuning on competition math (Kimi traces) caused catastrophic forgetting on GSM8K. However, pivot-weighted SFT (SFT-B) **preserved 2× more base capability** than uniform SFT (SFT-A) — 5.5% drop vs 11% drop — suggesting the pivot weighting signal is real even at small scale (182 traces).

AIME evaluation is pending (more appropriate for competition-math training distribution).

---

## Method

```
Kimi K2.5 traces → NLL scoring → pivot detection → SFT-A / SFT-B → audit → GRPO
```

1. **Scrape**: Generate (problem → thinking trace → answer) from Kimi K2.5 via OpenRouter
2. **Segment**: Split traces into discrete `<STEP>` blocks
3. **Score**: Compute teacher-forced NLL of each step under Gemma 4 E4B (student)
4. **Detect pivots**: Find steps with NLL spike > local_mean + 1σ
5. **SFT-A**: Uniform SFT on all steps (baseline)
6. **SFT-B**: Pivot-weighted SFT — 2.5× loss weight on pivot steps
7. **Audit**: Sample generation at pivot prefixes to verify mixed-outcome rate
8. **GRPO** *(planned)*: RL at pivot states using outcome-based reward

---

## Repository Structure

```
PivotRL/
├── configs/                  # Training hyperparameters
│   ├── sft.yaml              # SFT (Experiments A & B)
│   └── grpo.yaml             # GRPO (Experiment C — planned)
│
├── data_pipeline/            # Run in order to build the training dataset
│   ├── 1_scrape_kimi.py      # Generate Kimi K2.5 traces via OpenRouter
│   ├── 2_segment_traces.py   # Segment raw traces into <STEP> blocks
│   ├── 3_compute_nll.py      # Score each step with student NLL (GPU)
│   ├── 4_detect_pivots.py    # Detect NLL spikes → pivot annotations
│   └── 5_format_data.py      # Apply Gemma 4 chat template, write splits
│
├── training/                 # Model training (run on GPU)
│   ├── train_sft.py          # SFT trainer — Experiments A (uniform) & B (pivot-weighted)
│   └── train_grpo.py         # GRPO trainer — Experiment C (planned)
│
├── evaluation/               # Benchmarks
│   ├── eval_gsm8k.py         # GSM8K evaluation (200 problems, greedy)
│   ├── eval_aime.py          # AIME evaluation (competition math)
│   ├── math_verifier.py      # Answer extraction + normalization utilities
│   └── rescore_eval.py       # Re-score saved JSONL with updated verifier
│
├── audit/                    # Pivot quality audit (run before GRPO)
│   ├── audit_pivots.py       # Sample model at pivot prefixes, check outcome variance
│   └── local_verifier.py     # Step-level sympy verifier (for audit)
│
├── results/                  # Committed eval results (JSONL + summary)
│   ├── gsm8k_base.jsonl
│   ├── gsm8k_sft_a.jsonl
│   └── gsm8k_sft_b.jsonl
│
├── data/
│   ├── sample/               # Synthetic format examples (committed)
│   ├── raw/                  # Kimi API responses — gitignored (see below)
│   ├── processed/            # Structured traces, NLL scores — gitignored
│   └── eval/                 # Eval outputs — gitignored (see results/)
│
└── requirements.txt
```

---

## Quickstart

### 1. Environment

```bash
# Requires Python 3.11+, uv recommended
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env  # add OPENROUTER_API_KEY
```

### 2. Build the dataset (local machine)

```bash
# Generate 200 Kimi K2.5 traces (~$0.45 at OpenRouter pricing)
python data_pipeline/1_scrape_kimi.py --n-samples 200

# Segment into steps
python data_pipeline/2_segment_traces.py

# Format for training
python data_pipeline/5_format_data.py
```

### 3. Score and annotate pivots (GPU required)

```bash
# Compute step-level NLL under Gemma 4 E4B
python data_pipeline/3_compute_nll.py

# Detect pivot states
python data_pipeline/4_detect_pivots.py
```

### 4. Train (RunPod 4090 or equivalent, ~24GB VRAM)

```bash
# Set model cache location
export HF_HOME=/workspace/.cache/huggingface

# Experiment A: uniform SFT baseline
python training/train_sft.py --config configs/sft.yaml

# Experiment B: pivot-weighted SFT
python training/train_sft.py --config configs/sft.yaml \
    --pivot-weight 2.5 \
    --pivot-annotations data/processed/pivot_annotations.jsonl
```

### 5. Evaluate

```bash
# GSM8K
python evaluation/eval_gsm8k.py --checkpoint base
python evaluation/eval_gsm8k.py --checkpoint runs/sft_baseline/best
python evaluation/eval_gsm8k.py --checkpoint runs/sft_pivot_weighted/best

# AIME (competition math — more relevant for this training distribution)
python evaluation/eval_aime.py --checkpoint base
python evaluation/eval_aime.py --checkpoint runs/sft_pivot_weighted/best
```

---

## Training Details

| Setting | Value |
|---------|-------|
| Base model | `google/gemma-4-E4B-it` |
| Precision | bf16 (no quantization) |
| LoRA r / α | 16 / 16 |
| LoRA targets | q, k, v, o, gate, up, down proj |
| Batch size | 1 × 4 grad accum = 4 effective |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Hardware | NVIDIA RTX 4090 (24GB) |
| Training traces | 182 Kimi K2.5 competition math traces |
| Pivot weight | 2.5× (SFT-B only) |

---

## Data & Reproducibility

The raw Kimi traces and structured training data are **not included** in this repo for two reasons:
1. **Competition math problems** (AMC/AIME) are copyrighted by the Mathematical Association of America — redistribution is [explicitly prohibited](https://maa.org/student-programs/amc/maa-american-mathematics-competitions-policies/).
2. **Kimi model outputs** are subject to [Moonshot AI's Terms of Service](https://platform.moonshot.ai/docs/agreement/modeluse).

**To reproduce the dataset**, run the data pipeline scripts in order — you'll need an OpenRouter API key (~$0.45 for 200 traces at current pricing):
```bash
python data_pipeline/1_scrape_kimi.py --n-samples 200
python data_pipeline/2_segment_traces.py
python data_pipeline/3_compute_nll.py     # GPU required
python data_pipeline/4_detect_pivots.py
python data_pipeline/5_format_data.py
```

`data/sample/` contains **two synthetic examples** (original problems, not from any competition) illustrating the exact JSON schema used for raw traces and structured traces.

---

## Lessons Learned

- **182 traces is too few** for the training distribution gap between competition math and GSM8K. Both models forgot more than they gained.
- **Pivot weighting had a measurable positive effect** even at this scale: 2× better capability retention (−5.5% vs −11%).
- **The step-level sympy verifier is unreliable** for competition math — Unicode superscripts, multi-variable polynomials, and LaTeX notation all cause false negatives. Outcome-level reward (DeepSeek-R1 style) is the right approach for GRPO.
- **Consistent answer normalization matters**: naive string matching on GSM8K undercounts by ~7% due to `\$64.00`, `\text{miles}`, `60\%` formatting.

---

## Future Work — PivotRL v2

The core pivot detection methodology is sound. The limiting factors in this experiment were **data scale** (182 traces) and **domain choice** (competition math). A stronger follow-up would change both.

### Switch to multi-file code generation

Math was the wrong domain for step-level RL because **intermediate step verification is an unsolved problem**. Sympy fails on Unicode superscripts, LaTeX macros, and multi-variable polynomials — which is why the GRPO stage never ran in this experiment.

Code execution sidesteps this entirely:

```bash
# Math verification — fragile
sympy.simplify(parse_expr("x**2 + 2*x") - parse_expr("x(x+2)")) == 0  # fails on unicode, latex, etc.

# Code verification — trivial
pytest test_solution.py  # pass = 1, fail = 0, always correct
```

**Why code is strictly better for PivotRL:**

| | Math (this work) | Code (proposed) |
|-|-----------------|-----------------|
| Step verification | Sympy — brittle, false negatives | `pytest` — exact, free |
| Reward signal | Binary, hard to extract | Partial credit from N tests |
| Pivot naturalness | "Surprising math step" — vague | File/function boundaries — structural |
| Audit reliability | Broken (100% false negatives) | Run tests — always reliable |
| GRPO feasibility | Blocked by verifier | Works end-to-end |

**Natural pivots in code** occur at interface boundaries — the moment a function needs to call something defined in another file, or a class needs to implement an interface. These are structurally identifiable high-NLL points, not just "hard steps."

### Suggested v2 design

1. **Teacher**: DeepSeek Coder or Claude generating multi-file solutions to competitive programming problems
2. **Student**: A small code model (e.g. Qwen2.5-Coder-3B)
3. **Pivot detection**: Same NLL spike method — spikes at cross-file dependencies and interface definitions
4. **GRPO reward**: `pytest` pass rate — exact, no parsing needed
5. **Benchmark**: HumanEval / MBPP / SWE-bench-lite — all pass/fail, no normalization

---

## Citation

```bibtex
@misc{pivotrl2026,
  title   = {PivotRL: Distilling Reasoning at Pivot States},
  author  = {Atharva},
  year    = {2026},
  url     = {https://github.com/Atharva2099/PivotRL}
}
```
