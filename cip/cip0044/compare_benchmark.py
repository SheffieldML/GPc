"""Compare gpy_reference.txt (GPy CIP-0015) with gpc_benchmark.txt (GPc CIP-0044).

Both files hold "name index value" lines. The two implementations use the same target, but
GPy's coordinates are (log variance, log lengthscale) and GPc's are (log inverse width, log
variance), with inverse width = 1 / lengthscale^2. The change of variables adds a constant
log 2 to the log posterior, so logpost_mode differs by exactly that constant.

Usage: python compare_benchmark.py [gpy_reference.txt] [gpc_benchmark.txt]
"""
import os
import sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))


def load(path):
    out = {}
    for line in open(path):
        name, idx, val = line.split()
        out.setdefault(name, {})[int(idx)] = float(val)
    return {k: np.array([v[i] for i in sorted(v)]) for k, v in out.items()}


gpy = load(os.path.join(here, sys.argv[1] if len(sys.argv) > 1 else "gpy_reference.txt"))
gpc = load(os.path.join(here, sys.argv[2] if len(sys.argv) > 2 else "gpc_benchmark.txt"))

print("Mode (constrained parameters)")
print(f"{'':24s} {'GPy':>14s} {'GPc':>14s} {'|diff|':>12s}")
for name in ["mode_lengthscale", "mode_variance"]:
    g, c = gpy[name][0], gpc[name][0]
    print(f"{name:24s} {g:14.8f} {c:14.8f} {abs(g - c):12.2e}")
shift = gpc["logpost_mode"][0] - gpy["logpost_mode"][0]
print(f"{'logpost_mode':24s} {gpy['logpost_mode'][0]:14.8f} {gpc['logpost_mode'][0]:14.8f} "
      f"GPc - GPy = {shift:.6f} (log 2 = {np.log(2):.6f}, residual {abs(shift + np.log(2)):.1e})")
print()
print(f"{'design':12s} {'n GPy':>6s} {'n GPc':>6s} {'ESS GPy':>9s} {'ESS GPc':>9s}")
for d in ["grid", "ccd", "importance"]:
    print(f"{d:12s} {int(gpy[d + '_n'][0]):6d} {int(gpc[d + '_n'][0]):6d} "
          f"{gpy[d + '_ess'][0]:9.2f} {gpc[d + '_ess'][0]:9.2f}")
print(f"dense reference points: GPy {int(gpy['dense_n'][0])}, GPc {int(gpc['dense_n'][0])}")
print()
print(f"{'latent predictive mixture':40s} {'max |dmean|':>12s} {'max |dvar|':>12s}")
for d in ["grid", "ccd", "importance"]:
    dm = np.abs(gpc[d + "_mean"] - gpy[d + "_mean"]).max()
    dv = np.abs(gpc[d + "_var"] - gpy[d + "_var"]).max()
    print(f"{'GPc ' + d + ' vs GPy ' + d:40s} {dm:12.2e} {dv:12.2e}")
for side, src in [("GPy", gpy), ("GPc", gpc)]:
    for d in ["grid", "ccd", "importance"]:
        dm = np.abs(src[d + "_mean"] - src["dense_mean"]).max()
        dv = np.abs(src[d + "_var"] - src["dense_var"]).max()
        print(f"{side + ' ' + d + ' vs ' + side + ' dense':40s} {dm:12.2e} {dv:12.2e}")
dm = np.abs(gpc["dense_mean"] - gpy["dense_mean"]).max()
dv = np.abs(gpc["dense_var"] - gpy["dense_var"]).max()
print(f"{'GPc dense vs GPy dense':40s} {dm:12.2e} {dv:12.2e}")
