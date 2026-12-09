#!/bin/bash
# Milestone 4 runs, about 4 hours on the Mac. Start from inside bov/ with:
#   caffeinate -is bash run_m4.sh
# Writes logs/summary_m4.txt and results/eval_m4_*.json
#   1. lighting robustness: the trained agent (paper settings, seed 1) and random views under dim and bright light
#   2. one setting at a time vs the paper settings (seed 1, 3,000 steps): history 1 and 10, words 10 and 60, gamma 0.9
#   3. longer training: 10,000 steps, seeds 0, 1, 2 (evaluated at 3,000 and 10,000 steps)
cd "$(dirname "$0")"
mkdir -p logs
S=logs/summary_m4.txt
echo "start: $(date)" > $S
say() { echo "[$(date +%H:%M)] $1"; }

# ---- 1. lighting (about 15 min)
for L in 0.25 4.0; do
  say "lighting x$L: SAC + random"
  BOV_LIGHT=$L python evaluate.py --methods sac_stoch,sac,random --model results/mac_s1/final.zip \
      --out eval_m4_light_$L.json > logs/m4_light_$L.log 2>&1
  echo "== lighting x$L" >> $S; grep "^==" logs/m4_light_$L.log >> $S
done

# ---- 2. one setting at a time (about 80 min)
hp() {  # tag, eval flags, train flags
  tag=$1; ev=$2; tr=$3
  say "train $tag (about 13 min)"
  python train_sac.py --steps 3000 --seed 1 --tag $tag $tr $ev > logs/$tag.log 2>&1
  echo "== train $tag" >> $S; grep -E "^done" logs/$tag.log >> $S
  say "eval $tag"
  python evaluate.py --methods sac_stoch,sac --model results/$tag/final.zip --out eval_$tag.json $ev > logs/eval_$tag.log 2>&1
  echo "== eval $tag" >> $S; grep "^==" logs/eval_$tag.log >> $S
}
hp m4_hist1  "--tau_hist 1"  ""
hp m4_hist10 "--tau_hist 10" ""
hp m4_words10 "--words 10"   ""
hp m4_words60 "--words 60"   ""
hp m4_gamma09 ""             "--gamma 0.9"

# ---- 3. longer training (about 2 hours 20 min)
for s in 0 1 2; do
  say "train 10,000 steps, seed $s (about 40 min)"
  python train_sac.py --steps 10000 --seed $s --tag m4_long_s$s > logs/m4_long_s$s.log 2>&1
  echo "== train long seed $s" >> $S; grep -E "^done" logs/m4_long_s$s.log >> $S
  for ck in ckpt_3000_steps final; do
    say "eval long seed $s at $ck"
    python evaluate.py --methods sac_stoch,sac --model results/m4_long_s$s/$ck.zip \
        --out eval_m4_long_s${s}_$ck.json > logs/eval_m4_long_s${s}_$ck.log 2>&1
    echo "== eval long seed $s $ck" >> $S; grep "^==" logs/eval_m4_long_s${s}_$ck.log >> $S
  done
done

echo "finished: $(date)" >> $S
echo
cat $S
