#!/bin/bash
# Milestone 3 runs (about 1 hour on the Mac). Writes logs/summary_m3.txt.
# Start it from inside bov/ with:  caffeinate -is bash run_m3.sh
#   1. split the midterm fix: batch 64 alone, auto entropy alone (seed 1, same as the midterm runs)
#   2. a third seed of the paper settings (seed 2)
#   3. random + orbit baselines on the Mac (midterm baselines were from the cloud VM)
#   4. reconstruction after 3, 6 and 12 chosen views (SAC stochastic and random)
cd "$(dirname "$0")"
mkdir -p logs
S=logs/summary_m3.txt
echo "start: $(date)" > $S

echo "[1/8] training: batch 64 only, alpha 0.2 (about 18 min)"
python train_sac.py --steps 3000 --seed 1 --tag m3_b64 --batch 64 --ent 0.2 > logs/m3_b64.log 2>&1
echo "== train batch 64 only" >> $S; grep -E "^done" logs/m3_b64.log >> $S

echo "[2/8] training: auto entropy only, batch 8 (about 12 min)"
python train_sac.py --steps 3000 --seed 1 --tag m3_auto --batch 8 --ent auto > logs/m3_auto.log 2>&1
echo "== train auto alpha only" >> $S; grep -E "^done" logs/m3_auto.log >> $S

echo "[3/8] training: seed 2, paper settings (about 12 min)"
python train_sac.py --steps 3000 --seed 2 --tag m3_s2 > logs/m3_s2.log 2>&1
echo "== train seed 2" >> $S; grep -E "^done" logs/m3_s2.log >> $S

for t in m3_b64 m3_auto m3_s2; do
  echo "[eval] $t (about 4 min)"
  python evaluate.py --methods sac,sac_stoch --model results/$t/final.zip --out eval_$t.json > logs/eval_$t.log 2>&1
  echo "== eval $t" >> $S; grep "^==" logs/eval_$t.log >> $S
done

echo "[7/8] baselines on the Mac (about 3 min)"
python evaluate.py --methods random,orbit --out eval_mac_base.json > logs/eval_mac_base.log 2>&1
echo "== eval baselines (mac)" >> $S; grep "^==" logs/eval_mac_base.log >> $S

echo "[8/8] reconstruction after 3, 6, 12 views (about 3 min)"
python recon_progress.py eval_mac_s1.json sac_stoch sac > logs/recon_sac.log 2>&1
python recon_progress.py eval_mac_base.json random random > logs/recon_random.log 2>&1
echo "== reconstruction progress" >> $S; grep "chosen views" logs/recon_sac.log logs/recon_random.log >> $S

echo "finished: $(date)" >> $S
echo
cat $S
