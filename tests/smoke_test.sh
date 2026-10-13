#!/usr/bin/env bash
# End-to-end smoke test of every script on a tiny configuration (~10-15 min on CPU).
# Verifies that the pipeline runs and produces all outputs; the numbers themselves are meaningless.
# Run from the repository root:  bash tests/smoke_test.sh
set -euo pipefail
T=${T:-runs/smoke}
MODEL=${MODEL:-microsoft/deberta-v3-xsmall}
COMMON="--model $MODEL --n_train 64 --n_val 48 --n_test 64 --max_len 64 --bs 8 --eval_bs 8 --threads 2"
rm -rf "$T"; mkdir -p "$T"

echo "[1/9] baseline pipeline"
python baseline/run_fever_bert.py --model_name "$MODEL" --out_dir "$T/baseline" --epochs 1 \
       --max_train 64 --max_eval 80 --mc_T 2 --gradN 16 --max_len 64 > "$T/baseline.log" 2>&1 || { tail -20 "$T/baseline.log"; exit 1; }
python baseline/eval_aggregates.py --csv "$T/baseline/fever_eval_scores.csv" --out_dir "$T/baseline" > /dev/null

echo "[2/9] train_and_score (standard CE, all indicators)"
python -I experiments/train_and_score.py $COMMON --refutes_weight 1.0 --mc_T 2 --out "$T/ce" > /dev/null 2>&1
echo "[3/9] train_and_score (REFUTES-weighted CE)"
python -I experiments/train_and_score.py $COMMON --refutes_weight 1.5 --mc_T 0 --no_gold --out "$T/wce_1.5" > /dev/null 2>&1
echo "[4/9] analyze_run"
python -I experiments/analyze_run.py --run "$T/ce" --out "$T/res_ce" --B 50 > /dev/null 2>&1
echo "[5/9] rq4_compare"
python -I experiments/rq4_compare.py --ce "$T/ce" --wce "$T/wce_1.5" --out "$T/res_rq4" --B 50 > /dev/null 2>&1
echo "[6/9] bench_cost"
python -I experiments/bench_cost.py --model "$MODEL" --n 8 --bs 1 4 --mc_T 2 --threads 1 --out "$T/res_cost" > /dev/null 2>&1
echo "[7/9] make_tables + aggregate_seeds"
python -I experiments/make_tables.py --ce_res "$T/res_ce" --rq4 "$T/res_rq4" --cost "$T/res_cost" --out "$T/tables.tex" > /dev/null
python -I experiments/aggregate_seeds.py --analyze "$T/res_ce" "$T/res_ce" --rq4 "$T/res_rq4" "$T/res_rq4" --out "$T/seeds" > /dev/null
echo "[8/9] rq3_null"
python -I experiments/rq3_null.py --hist 6 23 18 3 0 --k 5 --m 28 59 --n_spearman 6000 --rho_max 0.022 --out "$T/rq3_null.json" > /dev/null
echo "[9/9] figures"
python -I experiments/plot_rq3_corr.py --csv results/reported/correlation_matrix.csv --out "$T/fig11.png" > /dev/null
python -I experiments/plot_rq4_riskcov.py --rc "$T/res_rq4/rq4_risk_coverage.json" --wce "WCE(lambda=1.5)" --out "$T/fig10c.png" > /dev/null

for f in baseline/fever_eval_scores.csv baseline/indicator_aggregates.csv ce/test_scores.csv wce_1.5/test_scores.csv \
         res_ce/rq1_indicators.csv res_ce/mechanism_checks.json res_rq4/rq4_all.csv res_cost/cost.json \
         seeds/rq4_seeds.csv rq3_null.json fig11.png fig10c.png; do
  [ -s "$T/$f" ] || { echo "MISSING: $T/$f"; exit 1; }
done
[ -s "$T/tables.tex" ] || { echo "MISSING tables.tex"; exit 1; }
echo "Smoke test passed."
