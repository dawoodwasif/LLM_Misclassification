#!/usr/bin/env bash
# Full-scale (GPU) version of the RQ4 training-time study and revision analyses, over several seeds.
# Requires one GPU with >= 16 GB memory; ~1 h per training run on an A100-class card.
# Run from the repository root:
#   bash scripts/run_paper_scale.sh
#   SEEDS="1 2 3 4 5" bash scripts/run_paper_scale.sh
set -euo pipefail
OUT=${OUT:-runs/paper}
RES=${RES:-results/paper}
SEEDS=${SEEDS:-"1 2 3"}
MODEL=${MODEL:-microsoft/deberta-v3-base}
COMMON="--model $MODEL --n_train 60000 --n_val 2000 --n_test 6000 --max_len 256 --lr 2e-5 --epochs 1 --bs 16 --eval_bs 32"

AN=(); RQ=()
for s in $SEEDS; do
  python experiments/train_and_score.py $COMMON --seed "$s" --refutes_weight 1.0 --mc_T 20 --out "$OUT/ce_s$s"
  for L in 1.25 1.5 2.0; do
    python experiments/train_and_score.py $COMMON --seed "$s" --refutes_weight "$L" --mc_T 0 --no_gold --out "$OUT/wce_${L}_s$s"
  done
  python experiments/analyze_run.py --run "$OUT/ce_s$s" --out "$RES/ce_s$s"
  python experiments/rq4_compare.py --ce "$OUT/ce_s$s" --wce "$OUT/wce_1.25_s$s" "$OUT/wce_1.5_s$s" "$OUT/wce_2.0_s$s" --out "$RES/rq4_s$s"
  AN+=("$RES/ce_s$s"); RQ+=("$RES/rq4_s$s")
done
python experiments/aggregate_seeds.py --analyze "${AN[@]}" --rq4 "${RQ[@]}" --out "$RES/seed_summary"
python experiments/bench_cost.py --model "$MODEL" --n 512 --bs 1 32 --mc_T 20 --out "$RES/cost"
first=$(echo $SEEDS | awk '{print $1}')
python experiments/make_tables.py --ce_res "$RES/ce_s$first" --rq4 "$RES/rq4_s$first" --cost "$RES/cost" --out "$RES/tables.tex"
echo "Done. Results in $RES"
