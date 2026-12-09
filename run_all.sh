#!/bin/bash
# Runs the whole Mac experiment set in order and writes logs/summary.txt.
# Start it with:  caffeinate -is bash run_all.sh
cd "$(dirname "$0")"
mkdir -p logs
S=logs/summary.txt
echo "start: $(date)" > $S

echo "[1/6] VPT full scan (about 5 min)"
python vpt_fullscan.py > logs/fullscan.log 2>&1
grep -E "^VPT|^observable" logs/fullscan.log >> $S

echo "[2/6] training run 1: seed 1, paper settings (30-50 min)"
python train_sac.py --steps 3000 --seed 1 --tag mac_s1 > logs/run1.log 2>&1
echo "== run 1 (seed 1, paper settings)" >> $S
grep -E "^ep|^done" logs/run1.log | tail -4 >> $S

echo "[3/6] training run 2: batch 64 + auto entropy (30-50 min)"
python train_sac.py --steps 3000 --seed 1 --tag mac_fix --batch 64 --ent auto > logs/run2.log 2>&1
echo "== run 2 (batch 64, ent auto)" >> $S
grep -E "^ep|^done" logs/run2.log | tail -4 >> $S

echo "[4/6] evaluating run 1 (about 5 min)"
python evaluate.py --methods sac,sac_stoch --model results/mac_s1/final.zip --out eval_mac_s1.json > logs/eval1.log 2>&1
echo "== eval run 1" >> $S
grep "^==" logs/eval1.log >> $S

echo "[5/6] evaluating run 2 (about 5 min)"
python evaluate.py --methods sac,sac_stoch --model results/mac_fix/final.zip --out eval_mac_fix.json > logs/eval2.log 2>&1
echo "== eval run 2" >> $S
grep "^==" logs/eval2.log >> $S

echo "[6/6] done"
echo "finished: $(date)" >> $S
echo
cat $S
