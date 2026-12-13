"""Recompute the final report's tables from the saved result files (no rendering, no Blender).

  python verify_tables.py

Needs only the Python standard library. Reads results/*.json and prints the numbers behind
Tables 3 to 9 of the final report, plus a check of the camera positions each policy chose.
Coverage is the last value of each coverage curve (start view + 12 chosen views), in percent.
"""
import json
import math
import os
import statistics as st

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    return json.load(open(os.path.join(R, name)))


def summary(name, method):
    """mean and sd over the 10 starts: coverage %, paper return"""
    m = load(name)[method]
    cov = [c[-1] * 100 for c in m["curves"]]
    ret = m["returns"]
    return st.mean(cov), st.pstdev(cov), st.mean(ret), st.pstdev(ret)


def over_seeds(runs, i):
    """mean and sample sd over training seeds of column i of summary()"""
    v = [summary(f, m)[i] for f, m in runs]
    return st.mean(v), st.stdev(v)


def row(label, name, method):
    c, cs, r, rs = summary(name, method)
    print(f"  {label:34s} coverage {c:5.1f} +/- {cs:4.1f}   return {r:7.1f} +/- {rs:4.1f}")


def seeds_row(label, runs):
    c, cs = over_seeds(runs, 0)
    r, rs = over_seeds(runs, 2)
    print(f"  {label:34s} coverage {c:5.1f} +/- {cs:4.1f}   return {r:7.1f} +/- {rs:4.1f}")


# the three 3,000-step paper-settings models (seed 0, 1, 2)
STOCH = [("eval_stoch.json", "sac_stoch"), ("eval_mac_s1.json", "sac_stoch"), ("eval_m3_s2.json", "sac_stoch")]
DET = [("eval_all.json", "sac"), ("eval_mac_s1.json", "sac"), ("eval_m3_s2.json", "sac")]

print("Table 4 (N1): baselines, 12 views after the start")
seeds_row("SAC stochastic (3 seeds)", STOCH)
row("Random views", "eval_mac_base.json", "random")
row("Fixed orbit", "eval_mac_base.json", "orbit")
seeds_row("SAC deterministic (3 seeds)", DET)

print("\nTable 3 (R2) and Table 6 (N3): reconstructions")
for k, m in load("tsdf_metrics.json").items():
    cov = f"coverage {m['coverage'] * 100:4.1f}" if "coverage" in m else "             "
    print(f"  {k:16s} {cov}  chamfer {m['chamfer_cm']:.2f} cm  hausdorff {m['hausdorff_cm']:5.2f} cm")
for k, m in load("recon_progress.json").items():
    print(f"  {k:16s} coverage {m['coverage'] * 100:4.1f}  chamfer {m['chamfer_cm']:.2f} cm  hausdorff {m['hausdorff_cm']:5.2f} cm")

print("\nTable 5 (N2): one-change ablation, seed 1")
for label, f in [("Paper settings (batch 8, alpha 0.2)", "eval_mac_s1.json"), ("Batch 64 only", "eval_m3_b64.json"),
                 ("Automatic alpha only", "eval_m3_auto.json"), ("Batch 64 + automatic alpha", "eval_mac_fix.json")]:
    s, d = summary(f, "sac_stoch"), summary(f, "sac")
    print(f"  {label:36s} stochastic {s[0]:5.1f}   deterministic {d[0]:5.1f}   det. return {d[2]:7.1f}")

print("\nTable 7 (N4): lighting, same trained model (seed 1)")
for label, f, base in [("Dim (0.25x)", "eval_m4_light_0.25.json", None), ("Normal (1x)", "eval_mac_s1.json", "eval_mac_base.json"),
                       ("Bright (4x)", "eval_m4_light_4.0.json", None)]:
    s, d, r = summary(f, "sac_stoch"), summary(f, "sac"), summary(base or f, "random")
    print(f"  {label:12s} SAC cov {s[0]:5.1f} / {d[0]:5.1f}   random cov {r[0]:5.1f}   "
          f"SAC return {s[2]:7.1f} +/- {s[3]:4.1f}   random return {r[2]:7.1f} +/- {r[3]:4.1f}")

print("\nTable 8 (N5): one design choice at a time, seed 1")
for label, f in [("None (paper settings)", "eval_mac_s1.json"), ("History 1", "eval_m4_hist1.json"),
                 ("History 10", "eval_m4_hist10.json"), ("10 words per view", "eval_m4_words10.json"),
                 ("60 words per view", "eval_m4_words60.json"), ("gamma 0.9", "eval_m4_gamma09.json")]:
    s, d = summary(f, "sac_stoch"), summary(f, "sac")
    print(f"  {label:24s} stochastic {s[0]:5.1f} +/- {s[1]:4.1f}   deterministic {d[0]:5.1f} +/- {d[1]:4.1f}")

print("\nTable 9 (N6): longer training, 3 seeds")
for label, tag in [("3,000 steps (checkpoint)", "ckpt_3000_steps"), ("10,000 steps", "final")]:
    files = [f"eval_m4_long_s{s}_{tag}.json" for s in range(3)]
    sc, ss = over_seeds([(f, "sac_stoch") for f in files], 0)
    dc, ds = over_seeds([(f, "sac") for f in files], 0)
    dr, drs = over_seeds([(f, "sac") for f in files], 2)
    print(f"  {label:26s} stochastic {sc:5.1f} +/- {ss:3.1f}   deterministic {dc:5.1f} +/- {ds:3.1f}   det. return {dr:7.1f} +/- {drs:3.1f}")

# ---- which camera positions did each policy choose? (locs are R, azimuth, elevation in radians)
print("\nCamera positions chosen (all starts, start view excluded)")


def spread(label, name, method):
    locs = [l for ep in load(name)[method]["locs"] for l in ep[1:]]
    Rr = [l[0] for l in locs]
    az = [math.degrees(l[1]) for l in locs]
    el = [math.degrees(l[2]) for l in locs]
    print(f"  {label:24s} R {st.mean(Rr):.2f} +/- {st.pstdev(Rr):.2f}   elevation {st.mean(el):4.1f} +/- {st.pstdev(el):4.1f}   "
          f"azimuth sd {st.pstdev(az):5.1f} deg")


spread("random", "eval_mac_base.json", "random")
spread("SAC stochastic, seed 1", "eval_mac_s1.json", "sac_stoch")
spread("SAC deterministic, seed 1", "eval_mac_s1.json", "sac")
print(f"  (azimuths drawn uniformly from 0-360 deg have sd {360 / math.sqrt(12):.1f} deg)")

print("\nLast pose of the deterministic policy (seed 1) for each of the 10 start azimuths")
for ep in load("eval_mac_s1.json")["sac"]["locs"]:
    s, l = ep[0], ep[-1]
    print(f"  start azimuth {math.degrees(s[1]):5.1f}  ->  R {l[0]:.2f}  azimuth {math.degrees(l[1]):5.1f}  elevation {math.degrees(l[2]):4.1f}")

print("\nLighting test: largest change in any chosen camera coordinate vs normal light (seed 1)")
for L in ("0.25", "4.0"):
    for m in ("sac_stoch", "sac"):
        a, b = load("eval_mac_s1.json")[m]["locs"], load(f"eval_m4_light_{L}.json")[m]["locs"]
        d = max(abs(x - y) for ea, eb in zip(a, b) for la, lb in zip(ea, eb) for x, y in zip(la, lb))
        print(f"  light x{L:4s} {m:10s} {d:.5f}")
