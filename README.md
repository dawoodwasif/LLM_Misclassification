# FEVER BERT Misclassification & Uncertainty

This project fine-tunes BERT on the FEVER dataset (NLI format) and computes various uncertainty metrics to analyze misclassifications.

## Features

- **Model**: BERT (Fine-tuned for 3-way classification: Supports, Refutes, Not Enough Info).
- **Dataset**: `pietrolesci/nli_fever` (Hugging Face Datasets).
- **Misclassification Signals**:
  1. **Maximum Softmax Probability (MSP) Confidence**
   - **Column(s):** `msp`
   - **Meaning:** model’s predicted-class probability `max_c p(y=c|x)`
   - **Misclassification risk:** **low** `msp` (or use `1 - msp` as a risk score)

    2. **Predictive Entropy (Softmax Entropy)**
    - **Column(s):** `entropy`
    - **Meaning:** uncertainty in the full predictive distribution `-Σ_c p_c log p_c`
    - **Misclassification risk:** **high** `entropy`

    3. **Probability Margin (Top-1 minus Top-2)**
    - **Column(s):** `margin`
    - **Meaning:** separation between the two most likely classes `p1 - p2`
    - **Misclassification risk:** **small** `margin` (or use `-margin` as a risk score)

    4. **Energy Score (Logit Energy, OOD-style confidence proxy)**
    - **Column(s):** `energy`
    - **Meaning:** `-logsumexp(logits)` computed from raw logits
    - **Misclassification risk:** treat **extreme / low-confidence energy values** as higher risk (in your eval script you rank directly by `energy`)

    5. **Temperature-Scaled MSP (Calibrated Confidence)**
    - **Column(s):** `temp` (scalar T), `msp_temp`
    - **Meaning:** MSP after temperature scaling `max softmax(logits / T)`
    - **Misclassification risk:** **low** `msp_temp` (or use `1 - msp_temp`)

    6. **MC Dropout Mutual Information (Epistemic Uncertainty)**
    - **Column(s):** `mc_mutual_info`
    - **Meaning:** `H(mean(p)) - mean(H(p))` across `mc_T` stochastic dropout passes
    - **Misclassification risk:** **high** `mc_mutual_info`

    7. **MC Dropout Max-Prob Variance (Stability of Confidence)**
    - **Column(s):** `mc_var_maxprob`
    - **Meaning:** `Var_t(max_c p_t(c|x))` across dropout passes
    - **Misclassification risk:** **high** `mc_var_maxprob`

    8. **Input-Embedding Gradient Norm (Instance Sensitivity)**
    - **Column(s):** `grad_norm`
    - **Meaning:** average per-token norm of `∂loss/∂embedding` for each example
    - **Misclassification risk:** **high** `grad_norm`
    - **Note:** this version uses the **true label** (needs labels), so it’s not strictly deployment-time unless you switch to a label-free proxy.

## Structure

- `run_fever_bert.py`: Main entry point for training and evaluation.
- `utils.py`: General helpers, label mappings, and TemperatureScaler class.
- `data.py`: Dataset inspection, preprocessing, and text extraction logic.
- `scoring.py`: Implementations of uncertainty scoring algorithms.

## Setup & Installation

1. **Create and activate Conda environment:**
   ```bash
   conda create -n fever python=3.11
   conda activate fever
   ```

2. **Install PyTorch (CUDA 11.8/12.x recommended):**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   # Or for CUDA 12.1:
   # pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   # Or for latest version:
   # pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

**Quick Run (PowerShell):**

```powershell
python run_fever_bert.py --out_dir runs\fever_bert --epochs 1 --max_train 60000 --max_eval 6000 --mc_T 20 --gradN 2000
```

**Evaluate Aggegates:**

To generate summary statistics and plots from the results CSV:

```powershell
python eval_aggregates.py --csv runs\fever_bert\fever_eval_scores.csv
```

**Key Arguments:**

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--out_dir` | Directory to save model and results | `runs\fever_bert` |
| `--dataset_name` | HF Dataset identifier | `pietrolesci/nli_fever` |
| `--mc_T` | Number of MC Dropout passes | `20` |
| `--gradN` | Number of samples to compute Gradient Norm for | `2000` |
| `--swap_pair` | Fix swapped premise/hypothesis column names in nli_fever | `1` |

## Output

The script produces `fever_eval_scores.csv` in the output directory containing:
- True labels, Predicted labels, Correctness boolean.
- Misclassification signal scores (MSP, Entropy, Margin, Energy, MC Vars, Grad Norm).
- Extracted text (claim/evidence) used for classification.
