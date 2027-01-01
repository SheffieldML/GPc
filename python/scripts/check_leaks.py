#!/usr/bin/env python3
"""Check that gpc models give their C++ memory back (CIP-0064).

Each case creates, trains, uses and discards a model several times. Memory lost once
per model shows up as many lost blocks; one-off allocations made by Python or pybind11
do not, so no suppressions are needed.

Linux: uses LeakSanitizer. Build the extension with ``make -C python SANITIZE=address``;
memory errors then fail the check as well. macOS: uses the system ``leaks`` tool with an
ordinary build.

    python python/scripts/check_leaks.py              # every case
    python python/scripts/check_leaks.py CSvgp MRD    # some of them
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPS = 20
THRESHOLD = REPS // 4  # stale pointers can hide some of the REPS blocks

if __name__ == "__main__" and "--child" in sys.argv:
    import numpy as np

    import gpc
    from gpc import models


def _data(n=20, d=1):
    rng = np.random.default_rng(0)
    X = np.linspace(0, 1, n)[:, None]
    return X, np.hstack([np.sin((4 + j) * X) for j in range(d)]) + 0.1 * rng.standard_normal((n, d))


def _labels(n=20):
    X, _ = _data(n)
    return X, np.where(X > 0.5, 1.0, -1.0)


def _refused(make):
    """A constructor that fails part-way must not lose what it had built."""
    try:
        make()
    except Exception:
        return
    raise AssertionError("expected an error")


def _round_trip(m, cls=None):
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "m.model")
        m.save(path)
        if cls is None:
            m.load(path)
        else:
            cls.load(path)


def gp_regression():
    X, Y = _data()
    m = models.GPRegression(X, Y)
    m.optimize(iters=3)
    m.predict(X)
    models.GPRegression(X, Y, kernel=gpc.kern.RBF(1) + gpc.kern.Bias(1)).optimize(iters=2)
    _refused(lambda: models.GPRegression(X, Y[:3]))


def sparse_gp_regression():
    X, Y = _data()
    for kw in ({}, {"approx": "fitc"}, {"sparse_linalg": "lq"}):
        m = models.SparseGPRegression(X, Y, X[::4], **kw)
        m.optimize(iters=3)
        m.predict(X)
    _refused(lambda: models.SparseGPRegression(X, Y, X[::4], approx="none"))


def csvgp():
    X, Y = _data()
    for kernel in ("rbf", "rbfard", "matern32", "mlp"):
        m = models.CSvgp(X, Y, X[::4], kernel=kernel)
        m.optimize(iters=3, batch_size=10)
        m.predict(X)
    _round_trip(m)
    _refused(lambda: models.CSvgp(X, Y, X[::4], kernel="none"))
    _refused(lambda: models.CSvgp(X, Y, X[::4], natgrad_linalg="none"))


def svgp_start():
    X, Y = _data(60)
    m = models.SVGP(X, Y, X, start="subset", subset_size=30, inducing_tol=1e-6)
    m.optimize(iters=3, natgrad_gamma=0.1, natgrad_gamma_final=0.01, fix_inducing=True)


def gp_classification():
    X, Y = _labels()
    for inference in ("ep", "laplace"):
        m = models.GPClassification(X, Y, inference=inference)
        m.optimize(iters=2)
        m.predict(X)


def sparse_gp_classification():
    X, Y = _labels()
    m = models.SparseGPClassification(X, Y, num_inducing=5)
    m.optimize(iters=2)
    m.predict(X)


def gp_coregionalized():
    X, Y = _data()
    m = models.GPCoregionalizedRegression([X, X], [Y, -Y], gpc.kern.RBF(1))
    m.optimize(iters=2)


def gp_heteroscedastic():
    X, Y = _data()
    models.GPHeteroscedasticRegression(X, Y).optimize(iters=2)


def gplvm():
    models.GPLVM(_data(d=4)[1], input_dim=2).optimize(iters=2)


def bayesian_gplvm():
    models.BayesianGPLVM(_data(d=4)[1], input_dim=2, num_inducing=5).optimize(iters=2)


def svi_bayesian_gplvm():
    models.SviBayesianGPLVM(_data(d=4)[1], input_dim=2, num_inducing=5).optimize(iters=2)


def mrd():
    Y = _data(d=4)[1]
    models.MRD([Y, -Y], input_dim=2, num_inducing=5).optimize(iters=2)


def deep_gplvm():
    Y = _data(d=4)[1]
    models.DeepGPLVM([Y, -Y], num_inducing_leaf=4, num_inducing_parent=4).optimize(iters=2)


def deep_gp():
    X, Y = _data()
    m = models.DeepGP(X, Y, num_inducing=5)
    m.optimize(iters=2)
    m.predict(X)
    _round_trip(m, models.DeepGP)


def state_space():
    X, Y = _data()
    m = models.StateSpace(X, Y, kernel=gpc.kern.sde_Matern32(1), noise_variance=0.1)
    m.optimize(iters=2)
    m.predict(X)


def ivm():
    X, Y = _labels()
    m = models.IVM(X, Y, num_active=5)
    m.optimize(kern_iters=2, noise_iters=2)


def svm():
    X, Y = _labels()
    m = models.SVM(X, Y)
    m.fit()
    m.predict(X)
    _round_trip(m, models.SVM)


def transcription():
    t = np.linspace(0, 2, 11)  # every second grid node
    Y = 0.4 + 0.2 * np.stack([np.sin(3 * t), np.cos(3 * t)], axis=1)
    m = models.TranscriptionRegulation(t, Y, grid_points=21, responses="linear", link="identity")
    m.log_lik(np.zeros(21))


CASES = {
    "GPRegression": gp_regression,
    "SparseGPRegression": sparse_gp_regression,
    "CSvgp": csvgp,
    "SVGP": svgp_start,
    "GPClassification": gp_classification,
    "SparseGPClassification": sparse_gp_classification,
    "GPCoregionalizedRegression": gp_coregionalized,
    "GPHeteroscedasticRegression": gp_heteroscedastic,
    "GPLVM": gplvm,
    "BayesianGPLVM": bayesian_gplvm,
    "SviBayesianGPLVM": svi_bayesian_gplvm,
    "MRD": mrd,
    "DeepGPLVM": deep_gplvm,
    "DeepGP": deep_gp,
    "StateSpace": state_space,
    "IVM": ivm,
    "SVM": svm,
    "TranscriptionRegulation": transcription,
}


def canary():
    """Lose memory on purpose, to show that the check can see it."""
    calloc = ctypes.CDLL(None).calloc  # zeroed: stale contents can hide other blocks
    calloc.restype, calloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t, ctypes.c_size_t]
    for _ in range(10):
        calloc(1, 100)


def _leaks_tool():
    out = subprocess.run(["leaks", str(os.getpid())], capture_output=True, text=True).stdout
    found = re.search(r"(\d+) leaks? for (\d+) total", out)
    if not found:
        raise RuntimeError("could not read the output of leaks")
    return int(found[1]), out


def _child(name):
    case = canary if name == "canary" else CASES[name]
    for _ in range(2):  # fill caches first
        case()
    before = _leaks_tool()[0] if sys.platform == "darwin" else 0
    for _ in range(REPS):
        case()
    if sys.platform == "darwin":
        after, out = _leaks_tool()
        print(f"GROWTH {after - before}")
        if after - before >= THRESHOLD:
            print("\n".join(re.findall(r"^STACK OF .*|.*ROOT LEAK.*", out, re.M)[:12]))


def _lsan_records(text, frame):
    """LeakSanitizer records with at least THRESHOLD blocks and a matching stack frame."""
    records = re.findall(
        r"^((?:Direct|Indirect) leak of \d+ byte\(s\) in (\d+) object\(s\).*?)(?:\n\s*\n|\Z)", text, re.M | re.S
    )
    return [r for r, count in records if int(count) >= THRESHOLD and re.search(frame, r)]


def _check(name):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONMALLOC="malloc")
    linux = sys.platform != "darwin"
    if linux:
        cxx = os.environ.get("CXX", "g++")
        # libstdc++ must be loaded with libasan, or C++ exceptions abort.
        env["LD_PRELOAD"] = " ".join(
            subprocess.check_output([cxx, f"-print-file-name={lib}"], text=True).strip()
            for lib in ("libasan.so", "libstdc++.so")
        )
        env["ASAN_OPTIONS"] = "detect_leaks=1:fast_unwind_on_malloc=0"
        env["LSAN_OPTIONS"] = "exitcode=0"  # judged below: Python itself loses some blocks
    run = subprocess.run(
        [sys.executable, __file__, "--child", name], env=env, capture_output=True, text=True
    )
    text = run.stdout + run.stderr
    if run.returncode != 0 or "ERROR: AddressSanitizer" in text:
        return False, f"the case itself failed (exit {run.returncode})\n{text[-6000:]}"
    if linux:
        ours = rf"_gpc\.|{re.escape(str(ROOT))}/(?!\S*site-packages)"
        records = _lsan_records(text, "ctypes|libffi" if name == "canary" else ours)
        return not records, "\n\n".join(records[:5])
    growth = int(re.search(r"GROWTH (-?\d+)", text)[1])
    return growth < THRESHOLD, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", help="models to check (default: all)")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        _child(args.child)
        return 0
    unknown = set(args.cases) - set(CASES)
    if unknown:
        parser.error(f"unknown cases {sorted(unknown)}; choose from {', '.join(CASES)}")

    clean, detail = _check("canary")
    if clean:
        print("FAIL: the check did not see memory lost on purpose, so it proves nothing")
        return 1
    if "the case itself failed" in detail:
        print(detail)
        return 1
    print("ok: memory lost on purpose is seen")
    names = args.cases or list(CASES)
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for name, (clean, detail) in zip(names, pool.map(_check, names)):
            print(f"{'ok' if clean else 'FAIL'}: {name}" + ("" if clean else f"\n{detail}"), flush=True)
            failed += not clean
    print(f"{failed} of {len(names)} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
