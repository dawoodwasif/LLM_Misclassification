# Instance-Level Misclassification Signals on FEVER

Code for the FEVER (text-classification) experiments in

> Q. Zhang, D. Chen, D. Wasif, S. Madabushi, A. Dogan, J. Liu, S. Chen, and J.-H. Cho.
> *Managing AI Misclassification: A Survey of Instance-Level Detection, Explanation, and Minimization.*
> Under review at ACM Computing Surveys, 2026.

The repository scores every test claim of a fine-tuned FEVER classifier with nine instance-level
risk indicators, evaluates how well each indicator flags misclassifications, and tests decision-time
(abstention) and training-time (class re-weighting) interventions against post-hoc calibration.

**Note on the repository name.** The FEVER classifier is a DeBERTa-v3-base *encoder* with a
three-way classification head (SUPPORTS / REFUTES / NOT ENOUGH INFO), not a generative large
language model. The name `LLM_Misclassification` predates this framing; the paper does not call
this classifier an LLM.

## Where each paper result comes from

Numbers refer to the revised paper and its Supplementary Material. Some file names in this
repository keep the numbering of the first submission (for example `table13_rates.json`).

| Paper item | Reproducible from this repository? | Source |
|---|---|---|
| Table 9; Supplementary Tables S25–S26 (RQ4 training-time study) | Yes, from stored logits or by retraining | `experiments/rq4_compare.py`, `results/rq4_study/` |
| Supplementary Table S14, Supplementary Fig. S4 (latency and memory) | Yes | `experiments/bench_cost.py` |
| Supplementary Table S15 (GraN-Gold mechanism checks) | Yes, on the RQ4-study classifier | `experiments/analyze_run.py` (`mechanism_checks.json`) |
| Supplementary Table S16 (confidence rates of the errors; former Table 13) | Yes, on the RQ4-study classifier | `experiments/analyze_run.py` (`table13_rates.json`) |
| Supplementary Fig. S9 (FEVER UQ–explanation correlations; former Fig. 11) | Figure only, from the stored correlation matrix | `experiments/plot_rq3_corr.py`, `results/reported/` |
| RQ3 null models (Spearman band, top-5 overlap) | Yes, from the reported summaries | `experiments/rq3_null.py` |
| Supplementary Table S13, Fig. S2 and Fig. S3 (poisoning and evidence-shift runs) | No: summary outputs only, see Scope | — |
| Supplementary Table S17 (Integrated-Gradients explanation indicators) | No: summary outputs only, see Scope | — |

## Contents

```
baseline/        Original single-run scoring pipeline (fine-tune, score, aggregate)
experiments/     Revision experiments and analyses (training-time study, statistics, null models, cost)
scripts/         End-to-end run scripts (CPU pilot and multi-seed GPU)
tests/           End-to-end smoke test
results/
  rq4_study/     Outputs of the RQ4 training-time study reported in the paper
  reported/      Summary outputs of the RQ3 analysis (Supplementary Fig. S9 and the overlap null)
```

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or the CPU wheel
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.14, Transformers 5.19 and Datasets 5.1. The FEVER data
(`pietrolesci/nli_fever`) and the pretrained models are downloaded from the Hugging Face Hub on
first use.

## Quick start

All commands run from the repository root.

```bash
bash tests/smoke_test.sh        # every script on a tiny configuration, ~10 min on CPU
bash scripts/run_pilot.sh       # RQ4 training-time study at the reported scale, ~5 h on 2 CPU cores
bash scripts/run_paper_scale.sh # full-scale study over several seeds (GPU)
```

The smoke test checks that each stage runs and writes its outputs; its numbers are not meaningful.

## Indicators

Every per-instance score is oriented so that **larger means more likely misclassified**.

| Short name | Column | Definition | Cost |
|---|---|---|---|
| MSP | `risk_msp` | 1 − max softmax probability | 1 forward pass |
| MSP+TS | `risk_msp_ts` | 1 − MSP after temperature scaling (fitted on validation) | 1 forward pass |
| Entropy | `risk_entropy` | Shannon entropy of the softmax | 1 forward pass |
| Margin | `risk_margin` | −(p₁ − p₂), top-1 minus top-2 probability | 1 forward pass |
| Energy | `risk_energy` | Free energy E(x) = −log Σ exp(z), see note below | 1 forward pass |
| MCD-Var | `risk_mcd_var` | Variance of the max probability over T MC-dropout passes | T forward passes |
| MCD-MI | `risk_mcd_mi` | Mutual information (BALD) over T MC-dropout passes | T forward passes |
| GraN-Pred | `risk_gran_pred` | Mean per-token L2 norm of ∂CE/∂(input embeddings) at the predicted label | forward + backward |
| GraN-Gold | `risk_gran_gold` | Same at the gold label (oracle, not deployable) | forward + backward |

Notes:

- **Energy orientation.** `risk_energy` is the free energy, where higher energy means higher risk.
  Ranking by log Σ exp(z), the negative energy used as an in-distribution score in Liu et al.
  (2020), inverts the AUROC (AUROC < 0.5). The paper's RQ1 tables report Energy in that
  confidence orientation and give the risk-oriented value 1 − AUROC in the captions.
- **GraN-Gold is a label-informed reference.** Its logit-space factor ‖softmax(z) − e_y‖ is a
  function of p(y | x), so it largely reads off correctness. `analyze_run.py` reports this
  decomposition (`mechanism_checks.json`).
- **Labels.** `pietrolesci/nli_fever` uses 0 = SUPPORTS, 1 = NOT ENOUGH INFO, 2 = REFUTES. All outputs
  use class names. The dataset's `premise`/`hypothesis` columns hold the claim and the evidence,
  respectively, and the model input is (evidence, claim).

## Experiments

### Baseline pipeline (`baseline/`)

`run_fever_bert.py` fine-tunes a classifier (default `bert-base-uncased`; any Hugging Face sequence
classifier via `--model_name`), scores the evaluation split with the indicators above, and writes
`fever_eval_scores.csv`. In this pipeline, `grad_norm` is computed at the gold label (GraN-Gold).
`eval_aggregates.py` reports AUROC, AUPRC, FPR@95TPR, precision/recall at k, selective accuracy and an
optional logistic-regression ensemble.

```bash
python baseline/run_fever_bert.py --model_name microsoft/deberta-v3-base --out_dir runs/fever --max_eval 6000
python baseline/eval_aggregates.py --csv runs/fever/fever_eval_scores.csv --out_dir runs/fever
```

### RQ4 training-time study (`experiments/`)

| Step | Script | Output |
|---|---|---|
| Train (standard or REFUTES-weighted CE) and score all indicators | `train_and_score.py` | `val_logits.pt`, `test_logits.pt`, `test_scores.csv`, `meta.json` |
| Detection metrics with confidence intervals, paired DeLong tests, Supplementary Table S16 rates, mechanism checks | `analyze_run.py` | `rq1_indicators.csv`, `rq1_delong_tests.csv`, `rq2_breakdown.csv`, `table13_rates.json`, `mechanism_checks.json` |
| Training-time vs. post-hoc interventions, with abstention at 90% coverage | `rq4_compare.py` | `rq4_all.csv`, `rq4_selection.json`, `rq4_risk_coverage.json` |
| Per-instance latency and peak memory of each indicator | `bench_cost.py` | `cost.json` |
| Mean, std and 95% CI over seeds | `aggregate_seeds.py` | `rq1_indicators_seeds.csv`, `rq4_seeds.csv` |
| LaTeX tables generated from the result files | `make_tables.py` | `tables.tex` |

`rq4_compare.py` compares, on one shared split:

- **CE**: standard cross-entropy.
- **CE+TS, CE+VS, CE+Dir**: temperature, vector and Dirichlet scaling, fitted on validation.
- **WCE**: class-weighted cross-entropy with weight λ on REFUTES. λ is chosen on validation as the
  value with the lowest REFUTES error whose accuracy stays within one point of CE.
- **CE+bias**: CE plus a constant on the REFUTES logit, tuned on validation to match WCE's REFUTES
  error. This control separates loss shaping from a simple threshold shift.

Each system is evaluated with every abstention policy. ΔErr intervals are percentile-bootstrap
intervals with re-ranking inside each resample.

The reported study (`scripts/run_pilot.sh`) uses DeBERTa-v3-base, 5,000 training claims (word-embedding
matrix frozen to fit the CPU memory budget), 600 validation and 1,500 test claims from FEVER `dev`, one
epoch, seed 7. Its outputs are in `results/rq4_study/`, including the stored logits, so every reported
table can be regenerated without retraining:

```bash
S=results/rq4_study/runs
python experiments/analyze_run.py --run $S/ce --out results/check/ce
python experiments/rq4_compare.py --ce $S/ce --wce $S/wce_1.25 $S/wce_1.5 $S/wce_2.0 --out results/check/rq4
```

### RQ3 null models and Supplementary Fig. S9

```bash
# hypergeometric null for top-5 token overlap (median input 59 tokens) and Spearman null band
python experiments/rq3_null.py --hist 6 23 18 3 0 --k 5 --m 28 59 --n_spearman 6000 --rho_max 0.022
# Supplementary Fig. S9 from the stored correlation matrix
python experiments/plot_rq3_corr.py --csv results/reported/correlation_matrix.csv --out fig_s9.png
```

`rq3_null.py --scores` accepts per-instance scores (columns `slice`, `err`, `uq_*`, `xai_*`). It then
computes permutation p-values and a within-group random-attribution null.

## Scope

This release contains the baseline scoring pipeline and all analyses added in the revision. The
poisoning (backdoor and label-flip at 1–20%), evidence-shift (truncation, append), and
Integrated-Gradients explanation experiments behind RQ1–RQ3 were run with an earlier version of the
pipeline, which is not included. Only their summary outputs used in the paper are in
`results/reported/`, so Supplementary Tables S13 and S17 and Supplementary Figs. S2 and S3 cannot be
regenerated from this repository. The baseline pipeline computes the same clean-data indicators,
and everything else listed in the table above can be rerun.

## Hardware and runtime

| Run | Hardware | Time |
|---|---|---|
| `tests/smoke_test.sh` | 2 CPU cores | ~10 min |
| `scripts/run_pilot.sh` | 2 CPU cores, 8 GB RAM | ~5 h |
| `scripts/run_paper_scale.sh` (3 seeds) | 1 GPU, ≥16 GB | ~12 h |

On CPU with less than 8 GB of memory, keep `--freeze_word_emb` and the small batch size with gradient
accumulation used in `run_pilot.sh`.

## Citation

See `CITATION.cff`.
