# Pharmaceutical Deductible Estimation Pipeline

> **Context:** Built during an internship with Apollo Care (Sep–Mar 2026).  
> The original dataset (~25 GB of pharmaceutical claims) is proprietary and not included.  
> This repo ships a synthetic data generator that mirrors the real schema so the full  
> pipeline can be run end-to-end. See [Data Note](#data-note) below.

---

## The Problem

Pharmaceutical manufacturers often provide patient assistance programs — coupons that reduce
out-of-pocket costs for expensive drugs. Whether that coupon money is well-spent depends heavily
on whether the patient has already met their insurance deductible.

- **Pre-deductible:** The patient pays ~80–100% of drug cost out of pocket. The coupon has
  maximum impact here.
- **Post-deductible:** Insurance covers most of the cost. The patient's share drops to 5–25%.
  The coupon is far less valuable.

The challenge: there's no field in a pharmacy claim that says "this patient has/hasn't met their
deductible." That information has to be *inferred* from the pattern of how costs have been shared
across a patient's claims history.

---

## Approach

The core signal is the **inflection point** — the moment in a patient's claims history where
their share of drug costs drops sharply. Before that point, they're absorbing most of the cost
(working toward their deductible). After it, insurance takes over.

We built five models that each detect this pattern differently:

| Model | Method | Best For |
|-------|--------|----------|
| `model1` | Payment share threshold (>70% = pre-deductible) | High-cost brand drugs |
| `model2` | Rolling 3-month slope of patient cost share | Gradual inflection patterns |
| `model3` | Piecewise linear regression on cost share over time | Clean step-function patients |
| `model4` | ML classifier using cost share features + drug type | Mixed patient populations |
| `combined_logic_model` | Ensemble: majority vote across models 1–4 | Production use |

After classifying whether a deductible exists, we estimate:
1. **Deductible amount** — by summing patient out-of-pocket costs up to the inflection point
2. **Reset date** — by identifying when the patient's cost share spikes back up each year

**Scale:** The real pipeline processed ~1 million patient records across 1–2 years of history,
working with NDJSON source data flattened to Parquet for efficient columnar access.

---

## Results

On the real dataset, the combined model successfully characterized deductible structures for
approximately **34% of high-spend patients** — the cohort where deductible estimation is most
actionable for Apollo Care's clients. The remaining patients either had insufficient claims
history or plans where the signal was ambiguous.

---

## Repository Structure

```
apollo-deductible-estimation/
├── notebooks/                    # Run in order for full analysis walkthrough
│   ├── 1_eda_demographics.ipynb  # Patient and payment distribution
│   ├── 2_eda_patterns.ipynb      # Cost share patterns over time
│   ├── 3_model_results.ipynb     # Per-model success rates
│   ├── 4_model_agreement.ipynb   # Where models agree vs. diverge
│   ├── 5_model_results_analysis.ipynb
│   ├── 6_reset_date_exploration.ipynb
│   ├── 7_cohort_analysis.ipynb
│   └── 8_drug_type_analysis.ipynb  # Most predictable drug types
│
├── utils/
│   ├── models/                   # Five deductible estimation models
│   │   ├── model1.py             # Threshold-based
│   │   ├── model2.py             # Rolling slope
│   │   ├── model3.py             # Piecewise regression
│   │   ├── model4.py             # ML classifier
│   │   └── combined_logic_model.py
│   ├── data_flattening.py        # NDJSON → Parquet conversion
│   ├── data_sampling.py          # Person-based sampling (preserves full patient history)
│   └── model_runner.py           # Runs all models, collects results
│
├── synthetic_data/
│   └── generate_synthetic_claims.py  # Generates schema-identical fake data for demo
│
├── Dockerfile
├── Makefile
├── pyproject.toml
└── .env.example
```

---

## Running the Pipeline

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/)
- [Make](https://www.gnu.org/software/make/)

### 1. Clone and configure

```bash
git clone https://github.com/your-username/apollo-deductible-estimation.git
cd apollo-deductible-estimation
cp .env.example .env
```

### 2. Generate synthetic data

```bash
uv run python synthetic_data/generate_synthetic_claims.py \
    --n_patients 5000 \
    --output data/synthetic_claims.ndjson
```

This creates `data/synthetic_claims.ndjson` — structurally identical to the real source data.
Each record has a `_synthetic_` prefix on ground-truth label fields (not present in real data).

### 3. Build and start the container

```bash
make build-only
make run-interactive
```

### 4. Prepare data and run models

```bash
# Inside the container:
make generate-filtered-payment-sample   # Sample patients with >$1k spend
make flatten-sample                     # NDJSON → patient.parquet + rx.parquet
make run-deductible-models              # Run all five models
```

### 5. Explore results

```bash
make run-notebooks
# Open localhost:8888, run notebooks 1–8 in order
```

---

## Data Note

**The original dataset is proprietary pharmaceutical claims data and is not included in this
repository.** All real patient records were handled in a HIPAA-compliant environment and
never committed to version control (see `.gitignore`).

The `synthetic_data/generate_synthetic_claims.py` script generates structurally identical
data using randomly sampled values. It accurately reproduces:
- The nested NDJSON schema (monthly records with JSON-encoded rx claims)
- Realistic cost-sharing distributions (pre- vs. post-deductible)
- Brand vs. generic drug cost ranges
- Plan types and deductible reset timing patterns

Synthetic records are prefixed with `SYN_` and include ground-truth `_synthetic_` fields
that do not exist in real claims data — these allow model accuracy to be measured directly
when running on synthetic data.

---

## Tech Stack

`Python` · `PySpark` · `pandas` · `scikit-learn` · `Docker` · `Make` · `uv` · `Jupyter`

---

## Author

**Tejaswini Shashidhar** — MPP Candidate, University of Chicago Harris School of Public Policy  
[LinkedIn](https://linkedin.com/in/tejaswini-shashidhar) · [GitHub](https://github.com/your-username)
