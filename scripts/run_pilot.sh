#!/usr/bin/env bash
# Reduced-scale (CPU-feasible) run of the RQ4 training-time study and all revision analyses.
# This is the configuration used for the numbers reported in the paper's RQ4 training-time study
# (DeBERTa-v3-base, 5,000 training claims, word embeddings frozen, 600 validation / 1,500 test claims).
# Run from the repository root:  bash scripts/run_pilot.sh
# Runtime: ~5 h on 2 CPU cores; ~20 min on a single modern GPU.
set -euo pipefail
OUT=${OUT:-runs/pilot}
RES=${RES:-results/pilot}
MODEL=${MODEL:-microsoft/deberta-v3-base}
COMMON="--model $MODEL --n_train 5000 --n_val 600 --n_test 1500 --max_len 128 --lr 3e-5 --epochs 1 --seed 7 \
        --bs 4 --grad_accum 4 --eval_bs 8 --freeze_word_emb --threads 2"

python -I experiments/train_and_score.py $COMMON --refutes_weight 1.0 --mc_T 10 --out "$OUT/ce"
for L in 1.25 1.5 2.0; do
  python -I experiments/train_and_score.py $COMMON --refutes_weight "$L" --mc_T 0 --no_gold --out "$OUT/wce_$L"
done

python -I experiments/analyze_run.py --run "$OUT/ce" --out "$RES/ce"
python -I experiments/rq4_compare.py --ce "$OUT/ce" --wce "$OUT/wce_1.25" "$OUT/wce_1.5" "$OUT/wce_2.0" --out "$RES/rq4"
python -I experiments/bench_cost.py --model "$MODEL" --n 48 --bs 1 8 --mc_T 20 --threads 2 --out "$RES/cost"
python -I experiments/make_tables.py --ce_res "$RES/ce" --rq4 "$RES/rq4" --cost "$RES/cost" --out "$RES/tables.tex"
python -I experiments/plot_rq4_riskcov.py --rc "$RES/rq4/rq4_risk_coverage.json" --out "$RES/rq4_risk_coverage.png"
echo "Done. Results in $RES"
