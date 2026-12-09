"""Milestone 4 patch: adds what the new experiments need, without changing anything else.
Run once from inside bov/:   python m4_patch.py
  train_sac.py : --tau_hist (history length, paper 5) and --words (words per view, our default 30)
  evaluate.py  : the same two flags, so a model is evaluated with the env it was trained on
  renderer.py  : BOV_LIGHT environment variable scales the scene lighting (default 1.0 = unchanged)
Safe to run twice: files that are already patched are skipped.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def patch(fn, edits, marker):
    p = os.path.join(HERE, fn)
    s = open(p).read()
    if marker in s:
        print(f"{fn}: already patched")
        return
    for old, new in edits:
        if old not in s:
            sys.exit(f"{fn}: could not find\n  {old}\nnothing was changed in this file; send this message to Claude")
        s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print(f"{fn}: patched")


patch("train_sac.py", [
    ('    ap.add_argument("--gamma", type=float, default=0.99)\n',
     '    ap.add_argument("--gamma", type=float, default=0.99)\n'
     '    ap.add_argument("--tau_hist", type=int, default=5)    # M4: frames/poses in the state (paper 5)\n'
     '    ap.add_argument("--words", type=int, default=30)      # M4: visual words per view\n'),
    ("env = Monitor(BagOfViewsEnv(seed=a.seed))",
     "env = Monitor(BagOfViewsEnv(seed=a.seed, tau=a.tau_hist, n_words=a.words))"),
], "--tau_hist")

patch("evaluate.py", [
    ('    ap.add_argument("--out", default="eval_baselines.json")\n',
     '    ap.add_argument("--out", default="eval_baselines.json")\n'
     '    ap.add_argument("--tau_hist", type=int, default=5)    # M4: must match the trained model\n'
     '    ap.add_argument("--words", type=int, default=30)\n'),
    ("    env = BagOfViewsEnv()\n",
     "    env = BagOfViewsEnv(tau=a.tau_hist, n_words=a.words)\n"
     "    print(f\"lighting x{os.environ.get('BOV_LIGHT', '1.0')}, tau_hist {a.tau_hist}, words {a.words}\", flush=True)\n"),
], "--tau_hist")

patch("renderer.py", [
    ("class BpyUAVCamera:",
     "LIGHT = float(os.environ.get(\"BOV_LIGHT\", \"1.0\"))   # M4 lighting test: scales sun/area light and sky\n\n\nclass BpyUAVCamera:"),
    ('.inputs["Strength"].default_value = 0.8', '.inputs["Strength"].default_value = 0.8 * LIGHT'),
    ("light.data.energy = max(light.data.energy, 3000)", "light.data.energy = max(light.data.energy, 3000) * LIGHT"),
], "BOV_LIGHT")
print("done")
