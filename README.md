# Replicating Bag of Views (DS 669, Group 17)

Rebuild of the Bag-of-Views next-best-view planner from
S. Hatami Gazani, M. Tucsok, I. Mantegh, H. Najjaran, "Bag of Views: An Appearance-based Approach to
Next-Best-View Planning for 3D Reconstruction", IEEE RA-L 2023 (arXiv 2307.05832),
on the authors' View Planning Toolbox (VPT), trained with Stable-Baselines3 SAC.

Group 17: Ayush Ramashankar Yadav, Brandon Webster, Aliya Laliwala.

## Overview

**What it does.** A reinforcement learning agent chooses where a camera should look next so that a building can be reconstructed in 3D from a few images instead of a full scan. We rebuilt the paper's method, trained it with Soft Actor-Critic (SAC), and added our own baselines and ablations.

**What we found.** The agent's 13 views rebuild the test house about as well as a 289-view scan. Our baselines also show the limits of the method: random views reach nearly the same coverage (89.2% against 89.6%), and the learned policy barely depends on what the camera sees.

![Reconstructed house from 289 scan views and from 13 agent-chosen views](results/fig_meshes.png)

*Left: 289-view scan. Right: 13 views chosen by the SAC agent (stochastic policy, one episode).*

![Surface coverage after each view for SAC, random and orbit policies](results/fig_coverage_curves.png)

*Surface coverage after each chosen view.*

**[Read the final report (PDF)](results/Group17_Final_Report.pdf)**

## Layout

```
project/
  vpt/   VPT, unchanged:  git clone https://github.com/ACIS2021/ViewPlanningToolbox.git vpt
  bov/   this repository
    renderer.py              headless VPT camera (Blender as a Python module), test house, BOV_LIGHT lighting scale
    bov_env.py               the POMDP as a Gymnasium env (state, action, Bag-of-Views reward, coverage metric)
    vpt_fullscan.py          VPT hemisphere scan (289 views) -> results/visible_mask.npy  (run this FIRST)
    train_sac.py             SAC with the paper's Table I settings
    evaluate.py              random / orbit / SAC deterministic / SAC stochastic, 10 starts x 12 views
    tsdf_eval.py             VPT TSDF fusion + Chamfer / Hausdorff
    recon_progress.py        reconstruction after 3, 6 and 12 chosen views
    oracle_and_revisits.py   best fixed 13-view set (greedy, from the full scan) and repeated-view counts
    plots.py                 figures
    verify_tables.py         recomputes the report's Tables 3 to 9 from results/*.json (standard library only, no Blender)
    m4_patch.py              one-time milestone 4 patch (adds --tau_hist, --words and BOV_LIGHT); already applied in this repo
    run_all.sh, run_m3.sh, run_m4.sh   every run for milestones 2, 3 and 4
    results/                 result JSON files, episode logs and figures (model checkpoints not included)
```

## Setup (Python 3.11 is required by bpy 4.2)

```
mkdir project && cd project
git clone https://github.com/ACIS2021/ViewPlanningToolbox.git vpt
git clone https://github.com/ary22-gif/bag-of-views-replication.git bov
conda create -n bov python=3.11 -y && conda activate bov
pip install -r bov/requirements.txt
cd bov && python vpt_fullscan.py
```

Always `conda activate bov` first: in another environment `import bpy` fails and every script exits at once.

## Running

| Experiment | Command |
| --- | --- |
| Train, paper settings | `python train_sac.py --steps 3000 --seed 1 --tag mac_s1` |
| Change settings | `--batch 64`, `--ent auto`, `--gamma 0.9`, `--lr 5e-4`, `--tau_hist 10`, `--words 60`, `--steps 10000` |
| Evaluate a model | `python evaluate.py --methods sac,sac_stoch --model results/mac_s1/final.zip --out eval_mac_s1.json` (same `--tau_hist` / `--words` as training) |
| Baselines | `python evaluate.py --methods random,orbit --out eval_mac_base.json` |
| Lighting test | `BOV_LIGHT=0.25 python evaluate.py --methods sac_stoch,sac,random --model results/mac_s1/final.zip --out eval_m4_light_0.25.json` |
| TSDF | `python tsdf_eval.py fullscan` and `python tsdf_eval.py episode sac_stoch` |
| Reconstruction progress | `python recon_progress.py eval_mac_s1.json sac_stoch sac` |
| Oracle and revisits | `python oracle_and_revisits.py` |
| Check the report's tables | `python verify_tables.py` (reads the saved results; works in any Python 3, no setup) |
| All milestone 4 runs | `caffeinate -is bash run_m4.sh` (about 3 hours on an M4 MacBook) |

Hardware used: Apple MacBook, M4, 16 GB, CPU only (Cycles CPU rendering, PyTorch on CPU).
One 3,000-step training run takes about 11.5 minutes.
The seed 0 run (`results/sac_s0`, evaluated in `eval_all.json` and `eval_stoch.json`) is the earlier milestone 2
cloud VM run (53 minutes); every other run in `results/` is from the Mac.

Model checkpoints are not in the repository, so the `evaluate.py` commands above need a training run first.
The tables can be checked without one: `python verify_tables.py`.

## Main results (12 views after the start view, 10 starts)

| Method | Coverage | Paper return |
| --- | --- | --- |
| Best fixed 13 views (oracle, knows the house) | 93.5% | - |
| SAC stochastic (3 seeds) | 89.6 ± 1.3% | -311.8 ± 1.1 |
| Random views | 89.2% | -320.0 |
| Fixed orbit | 89.1% | -324.5 |
| SAC deterministic (3 seeds) | 60.3 ± 1.6% | -340.2 ± 0.7 |

See the final report for the full analysis (collapse ablation, lighting, settings study, longer training).

## Notes for readers

- **Difference from the paper's reward.** The paper keeps one vocabulary per azimuth sector and scores a new view
  against the vocabulary of its own sector. `bov_env.py` keeps one bag for the whole episode and clusters each
  image on its own (30 words per view).
- **Which model each reconstruction uses.** `tsdf_metrics.json` (report Table 3, Figure 4) is episode 0 of the
  seed 0 model; `recon_progress.json` (report Table 6, Figure 6) is episode 0 of the seed 1 model, so the two
  "episode 0" results differ.
- **What the policy learned.** The saved camera positions show a policy that barely depends on its input. The
  deterministic policy (seed 1) ends at the same pose (R 2.89, azimuth 171°, elevation 21°) from all 10 starts.
  The stochastic policy's azimuths are spread like uniform random (sd 108° against 104°), with a preference for a
  close, low camera (R 2.9, elevation 26°, against 3.45 and 41° for random views). `verify_tables.py` prints
  these numbers.

## Contributions

| Member | Work |
| --- | --- |
| Ayush Ramashankar Yadav | Paper selection and survey; environment, reward and training code; all experiment runs; analysis and figures; slide decks and speaker scripts; final report. |
| Brandon Webster | Milestone 0 topic exploration, the milestone 1 proposal deck and the backup ViewSphere-RL proposal; presented the first half of every milestone video (recap, MDP, replicated experiments) and drafted the speaker notes for that half; verification pass on the final report (`verify_tables.py`, paper values checked against the arXiv PDF); reviewed results and slides; peer discussions. |
| Aliya Laliwala | Presented the second half of every milestone video (new experiments, conclusions); recorded and submitted the milestone videos; reviewed results and slides; peer discussions. |
