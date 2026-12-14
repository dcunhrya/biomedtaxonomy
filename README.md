# BioMedTaxonomy-Bench

Official evaluation code, statistical analysis suite, and open-access literature curation protocol for **BioMedTaxonomy-Bench: Localizing Perception Errors Across Biomedical Hierarchies**.

- **Benchmark Dataset (Hugging Face):** `https://huggingface.co/datasets/mmbu/BioMedTaxonomy-Bench-v72`
- **Open-Answer Judge Weights (`BioMed-Jev`):** `https://huggingface.co/mmbu/BioMed-Jev`
- **Code & Protocol Repository:** `https://github.com/dcunhrya/biomedtaxonomy-bench`

---

## Overview

**BioMedTaxonomy-Bench** evaluates biomedical vision-language models across **2,231 images** (**2,479 image files** including 248 paired marked/unmarked dual-view ROI images) and **5,381 questions** organized into **2,231 strictly multi-turn coarse-to-fine ladders** (1,312 two-level and 919 three-level) spanning **12 imaging modalities**, **51 domain-native taxonomies**, and **329 gold labels** drawn from **26 screened public classification datasets** and **859 open-access PubMed Central (PMC) articles** (888 verified clinical panels).

Every ladder supports two paired evaluation formats derived from the identical taxonomy tree:

1. **Single-Turn Unconditioned Open VQA (Primary):** One natural clinical question with no candidate list or parent hint. Responses are mapped gold-blind onto a taxonomy node by **BioMed-Jev** (a two-adapter LoRA ensemble on `h2oai/h2o-lightning-4b`) and scored deterministically along the ladder's gold path `(g0, g1[, g2])` with monotonic per-level accuracy (`L0 >= L1 >= L2`) and 9 exhaustive error buckets (`full_hit`, `stopped_coarse_L0/L1`, `wrong_sib_L1/L2`, `wrong_L0`, `off_taxonomy`, `hedged`, `no_answer`).
2. **Multi-Turn Sibling-Only Closed MCQ (Diagnostic Upper Bound):** Teacher-forced L0–L2 turns presenting 2–5 mutually exclusive taxonomy siblings per turn, paired with matched text-only controls to quantify non-visual shortcuts and true visual gain.

---

## Repository Layout

```text
biomedtaxonomy-bench/
├── eval/
│   ├── build_jobs.py            # Build taxonomy DAG, BioMed-Jev candidate lists, & open/closed job JSONLs
│   ├── run_vllm.py              # Single-GPU vLLM runner for all 11 pinned open-weight VLMs (dual-image)
│   ├── run_batch_anthropic.py   # Anthropic Batch API runner (Claude Opus 5.5, Claude Sonnet 5.5)
│   ├── run_batch_gemini.py      # Google Gemini Batch API runner (Gemini 4 Neon)
│   ├── run_batch_openai.py      # OpenAI /v1/responses Batch API runner
│   ├── score_open.py            # Conservative rule matcher, BioMed-Jev prep, & hierarchical open VQA scorer
│   ├── score_closed.py          # Closed-MCQ parser, label prior, & image-clustered bootstrap scorer
│   ├── compute_metrics.py       # Full closed-MCQ, imaging-type pattern, & contamination audit suite
│   ├── analyze_sec5.py          # Section 5 analyses (Exp. 1-3: depth survival, open-vs-closed, medical pairs)
│   ├── analyze_breakdown.py     # Section 5.4 perception breakdown, shared blind spots, & oncology clinical risk
│   ├── build_abstain_jobs.py    # Stratified 500-ladder abstention-prompt ablation job builder
│   ├── analyze_abstain.py       # Abstention ablation scorer, paired deltas, & transition analysis
│   ├── analyze_curation.py      # PMC literature vs. public dataset curation & temporal recency audit
│   └── audit_judge_gemini.py    # Independent non-Claude Gemini cross-audit on the 547-row judge test gate
├── curation_protocol/
│   ├── paperclip_schema.json    # Sanitized 17-column tabular literature extraction schema
│   ├── curation_rules.md        # Open-access PMC collection, license, & reference-standard rules
│   ├── verification_protocol.md # Independent blind label-verification prompts, gates, & human audit
│   └── overlay_removal_protocol.md # Windowed inpainting, blind trace verification, & dual-view ROI protocol
├── tests/
│   └── test_scoring.py          # Standalone unit & end-to-end CLI tests (pytest)
├── pyproject.toml
└── LICENSE
```

---

## Quickstart & End-to-End Reproduction

### 1. Environment Setup

We recommend [uv](https://docs.astral.sh/uv/) with Python `>= 3.11`:

```bash
git clone https://github.com/dcunhrya/biomedtaxonomy-bench.git
cd biomedtaxonomy-bench

# Base installation (scoring, bootstrap analyses, unit tests)
uv sync --extra dev

# Optional extras for local GPU inference or API batch runners
uv sync --extra vllm
uv sync --extra api
```

Run the standalone unit & CLI test suite to verify your environment:

```bash
uv run pytest tests/test_scoring.py
```

### 2. Download Dataset & BioMed-Jev Judge Weights

Download the benchmark dataset and judge adapters from Hugging Face (set `HF_TOKEN` if authenticating):

```bash
uv run --with huggingface-hub huggingface-cli download \
  mmbu/BioMedTaxonomy-Bench-v72 --repo-type dataset --local-dir ./data

uv run --with huggingface-hub huggingface-cli download \
  mmbu/BioMed-Jev --local-dir ./biomed_jev
```

### 3. Build Evaluation Jobs & Candidate Lists

```bash
uv run python -m eval.build_jobs \
  --data-dir ./data \
  --out-dir ./work
```

This generates `taxonomy_v72.json`, `ladders_open_hier_v72.jsonl`, `cands_open_hier_v72.jsonl`, `open_hier_v72_{img,text}.jsonl`, and `closed_v72_{img,text}.jsonl` under `./work/`.

### 4. Run Model Inference

**Open-weight VLMs (local single-GPU vLLM, 11 pinned checkpoints):**

```bash
# List all 11 pinned open-weight models and revisions
uv run python -m eval.run_vllm --list-models

# Run single-turn open VQA (or closed_v72_img.jsonl / closed_v72_text.jsonl)
CUDA_VISIBLE_DEVICES=0 uv run python -m eval.run_vllm \
  --images-dir ./data/images \
  --jobs ./work/open_hier_v72_img.jsonl \
  --out-dir ./work/raw \
  --model Qwen3-VL-8B-Instruct
```

**Frontier API Batch Runners:**

Set standard environment variables (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) or pass `--env-file <path>`:

```bash
# Google Gemini (gemini-4-neon)
uv run python -m eval.run_batch_gemini canary  --jobs-dir ./work --images-dir ./data/images
uv run python -m eval.run_batch_gemini submit  --jobs-dir ./work --images-dir ./data/images --stems open_hier_v72_img,closed_v72_text,closed_v72_img
uv run python -m eval.run_batch_gemini collect --out-dir ./work/raw --state-dir ./work/batch_state --wait

# Anthropic (claude-opus-5-5, claude-sonnet-5-5)
uv run python -m eval.run_batch_anthropic submit  --jobs-dir ./work --images-dir ./data/images --stem open_hier_v72_img
uv run python -m eval.run_batch_anthropic collect --out-dir ./work/raw --state-dir ./work/batch_state --wait

# OpenAI (/v1/responses Batch API)
uv run python -m eval.run_batch_openai submit  --jobs-dir ./work --images-dir ./data/images --stems open_hier_v72_img,closed_v72_text,closed_v72_img
uv run python -m eval.run_batch_openai collect --out-dir ./work/raw --state-dir ./work/batch_state --wait
```

### 5. Run BioMed-Jev & Score Open-Ended VQA

```bash
# Step 5a: Strip reasoning tags, apply exact rule matching, and emit BioMed-Jev inference rows
uv run python -m eval.score_open prep \
  --data-dir ./work \
  --raw-dir ./work/raw \
  --out-dir ./work/jev \
  --models gemini-4-neon,claude-opus-5-5,Qwen3-VL-8B-Instruct \
  --stem open_hier_v72_img \
  --condition img

# Step 5b: Run BioMed-Jev FINALr3 two-adapter ensemble (on a CUDA GPU)
python ./biomed_jev/code/jev_r6/pod/r6_infer.py \
  --adapter ./biomed_jev/adapters/E2r3 \
  --rows ./work/jev/rows_infer_img.jsonl \
  --out ./work/jev/preds_E2r3.jsonl

python ./biomed_jev/code/jev_r6/pod/r6_infer.py \
  --adapter ./biomed_jev/adapters/E2r3b \
  --rows ./work/jev/rows_infer_img.jsonl \
  --out ./work/jev/preds_E2r3b.jsonl

# Step 5c: Combine rules + BioMed-Jev predictions and compute hierarchical metrics (2,000 bootstrap CIs)
uv run python -m eval.score_open score \
  --data-dir ./work \
  --preds-dir ./work/jev \
  --out-dir ./work/scored \
  --condition img \
  --preds-a ./work/jev/preds_E2r3.jsonl \
  --preds-b ./work/jev/preds_E2r3b.jsonl \
  --threshold 0.55 \
  --bootstrap 2000
```

### 6. Score Closed MCQ, Section 5 Analyses, & Abstention Ablation

```bash
# Score Closed MCQ per model (L0-L2, Ladder HCA/Partial/Depth, vision gain)
uv run python -m eval.score_closed \
  --data-dir ./data \
  --raw-dir ./work/raw \
  --out-dir ./work/scored \
  --models gemini-4-neon

# Compute comprehensive closed metrics, imaging-type patterns, and contamination audit
uv run python -m eval.compute_metrics \
  --data-dir ./data \
  --raw-dir ./work/raw \
  --out-dir ./work/metrics

# Compute Section 5 analyses (Exp. 1 depth survival, Exp. 2 open-vs-closed, Exp. 3 medical pairs)
uv run python -m eval.analyze_sec5 \
  --data-dir ./data \
  --work-dir ./work \
  --out-dir ./work/sec5

# Build and analyze the 500-ladder abstention-prompt ablation (baseline vs. neutral vs. abstain)
uv run python -m eval.build_abstain_jobs \
  --ladders ./work/ladders_open_hier_v72.jsonl \
  --out-dir ./work/abstain

uv run python -m eval.analyze_abstain prep \
  --data-dir ./work \
  --abstain-dir ./work/abstain \
  --raw-dir ./work/abstain/raw

uv run python -m eval.analyze_abstain analyze \
  --data-dir ./work \
  --abstain-dir ./work/abstain \
  --baseline-scored ./work/scored/scored_img.jsonl

# Literature curation & PMC temporal recency diagnostic
uv run python -m eval.analyze_curation \
  --data-dir ./data \
  --raw-dir ./work/raw \
  --out-dir ./work/curation_audit
```

---

## Literature Curation Protocol

The `curation_protocol/` directory documents the full four-step pipeline used to curate the **888 clinical panels from 859 open-access PMC articles** (79.6% histopathology-confirmed, 381 overlay-cleaned):

- [`curation_protocol/paperclip_schema.json`](curation_protocol/paperclip_schema.json): Complete 17-column structured extraction schema and dataset-level validation constraints.
- [`curation_protocol/curation_rules.md`](curation_protocol/curation_rules.md): Open-access license gating (Europe PMC + article text, excluding `ND`), single-answer rule, diagnosis-specific reference-standard gates, resolution/modality filters, and taxonomy-first leaf sampling.
- [`curation_protocol/verification_protocol.md`](curation_protocol/verification_protocol.md): Independent cross-model verification checklist, sanitized prompt template, reason taxonomy, and 200-item blind human audit protocol.
- [`curation_protocol/overlay_removal_protocol.md`](curation_protocol/overlay_removal_protocol.md): Windowed inpainting procedure, blind residual-trace audit, and the dual-view marked/unmarked ROI protocol (248 images / 443 items).

---

## Benchmark Canary String

To discourage accidental inclusion of BioMedTaxonomy-Bench in web-scale training corpora, please retain the following canary GUID when redistributing benchmark items or evaluation prompts:

```text
BIOMEDTAXONOMY-BENCH-CANARY 8285854b-e050-4544-8a4c-c22dc8bf3adf
```

---

## License

- **Code & Protocol Documentation (this repository):** MIT License (`LICENSE`).
- **Dataset (`mmbu/BioMedTaxonomy-Bench-v72`):** `CC BY-NC-SA 4.0` subject to per-source and per-article licenses recorded in `provenance.csv`.
- **Judge Weights (`mmbu/BioMed-Jev`):** Apache-2.0 License.

---

## Citation

```bibtex
@inproceedings{dcunha2026biomedtaxonomy,
  title     = {BioMedTaxonomy-Bench: Localizing Perception Errors Across Biomedical Hierarchies},
  author    = {D'Cunha, Ryan and Lozano, Alejandro and Yeung-Levy, Serena},
  year      = {2026},
  url       = {https://github.com/dcunhrya/biomedtaxonomy-bench}
}
```
