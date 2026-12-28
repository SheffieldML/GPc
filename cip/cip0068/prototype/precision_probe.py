"""Prototype for CIP-0068: what single precision gains and costs, stage by stage.

    python precision_probe.py speed      ms per operation, double against single
    python precision_probe.py accuracy   error in the collapsed DTCVAR bound
    python precision_probe.py bound      ms for the whole bound, by policy

Calls OpenBLAS directly, on one thread, because NumPy and SciPy may be built on
another BLAS (Accelerate on macOS). Set OPENBLAS_LIB to its path if it is not
found. The kernel exponential is NumPy's. This is not GPc code.
"""
import ctypes
import ctypes.util
import os
import sys
import time

# Before any BLAS or OpenMP library loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

D, S, H = np.float64, np.float32, np.float16
EPS32 = 2.0 ** -24

_brew = "/opt/homebrew/opt/openblas/lib/libopenblas.dylib"
LIB = ctypes.CDLL(os.environ.get("OPENBLAS_LIB") or (
    _brew if os.path.exists(_brew) else ctypes.util.find_library("openblas")))
LIB.openblas_set_num_threads(1)
LIB.openblas_get_config.restype = ctypes.c_char_p


def call(name, t, *args):
    """Call a Fortran BLAS/LAPACK routine; str, int, float and array arguments."""
    real = ctypes.c_double if t is D else ctypes.c_float
    out = []
    for a in args:
        if isinstance(a, str):
            out.append(ctypes.c_char_p(a.encode()))
        elif isinstance(a, np.ndarray):
            assert a.dtype == t and (a.flags.f_contiguous or a.ndim == 1)
            out.append(a.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(a, ctypes.c_int):
            out.append(ctypes.byref(a))
        else:
            out.append(ctypes.byref(ctypes.c_int(a) if isinstance(a, int) else real(a)))
    getattr(LIB, ("d" if t is D else "s") + name + "_")(*out)


def fort(a, t):
    return np.array(a, dtype=t, order="F")


def syrk(a):
    """Lower triangle of a a'."""
    t, (m, n) = a.dtype.type, a.shape
    c = np.zeros((m, m), t, order="F")
    call("syrk", t, "L", "N", m, n, 1.0, a, m, 0.0, c, m)
    return c


def syrk_blocked(a, block=512):
    """a a' for double a: single-precision products of column blocks, summed in double."""
    c = np.zeros((len(a), len(a)), D, order="F")
    for j in range(0, a.shape[1], block):
        c += syrk(fort(a[:, j:j + block], S))
    return c


def gemm_nt(a, b):
    """a b'."""
    t = a.dtype.type
    c = np.zeros((len(a), len(b)), t, order="F")
    call("gemm", t, "N", "T", len(a), len(b), a.shape[1], 1.0, a, len(a), b, len(b), 0.0, c, len(a))
    return c


def trsm(l, b):
    """Overwrites b with l^-1 b."""
    call("trsm", b.dtype.type, "L", "L", "N", "N", b.shape[0], b.shape[1], 1.0, l, len(l), b, len(b))
    return b


def potrf(k):
    """Overwrites the lower triangle of k with its Cholesky factor."""
    info = ctypes.c_int(0)
    call("potrf", k.dtype.type, "L", len(k), k, len(k), info)
    if info.value:
        raise np.linalg.LinAlgError
    return k


def gelqf(a):
    t, (m, n), info = a.dtype.type, a.shape, ctypes.c_int(0)
    tau, work = np.zeros(m, t), np.zeros(64 * m, t)
    call("gelqf", t, m, n, a, m, tau, work, len(work), info)
    return a


# Precision of (kernel K_uf, solve A = L^-1 K_uf, product A A', factorisations)
POLICIES = {
    "double": (D, D, D, D),
    "product": (D, D, S, D),
    "blocked": (D, D, "blocked", D),
    "kernel": (S, D, D, D),
    "kernel+product": (S, D, S, D),
    "all but factors": (S, S, S, D),
    "all single": (S, S, S, S),
}


def best(fs, reps=15):
    """Fastest CPU time in ms for each function, taking turns so load affects all alike."""
    t = [np.inf] * len(fs)
    for _ in range(reps):
        for i, f in enumerate(fs):
            a = time.process_time_ns()
            n = 0
            while True:  # repeat short calls for at least 2 ms
                f()
                n += 1
                b = time.process_time_ns() - a
                if b > 2e6:
                    break
            t[i] = min(t[i], b / n / 1e6)
    return t


def speed():
    rng = np.random.default_rng(0)
    print("CPU ms: double, single, ratio. 'converted' starts and ends in double.")
    print("In-place routines include one copy of their input in both columns.")
    for M, N in ((60, 100), (100, 1000), (200, 1000), (200, 10000), (1000, 2000)):
        A = fort(rng.standard_normal((M, N)), D)
        K = fort(A @ A.T + M * np.eye(M), D)
        L = fort(np.linalg.cholesky(K), D)
        ops = {}
        for t in (D, S):
            a, k, l = fort(A, t), fort(K, t), fort(L, t)
            d2 = np.abs(a)
            for name, f in (("kernel exponential", lambda t=t, d2=d2: np.exp(t(-0.5) * d2)),
                            ("solve L^-1 K_uf", lambda l=l, a=a: trsm(l, a.copy(order="F"))),
                            ("product A A'", lambda a=a: syrk(a)),
                            ("Cholesky M x M", lambda k=k: potrf(k.copy(order="F"))),
                            ("LQ of A", lambda a=a: gelqf(a.copy(order="F")))):
                ops.setdefault(name, []).append(f)
        dd = ops["product A A'"][0]
        ops["product, converted"] = [dd, lambda: syrk(fort(A, S)).astype(D)]
        ops["product, blocked"] = [dd, lambda: syrk_blocked(A)]
        for name, fs in ops.items():
            x, y = best(fs, 5 if N * M > 1e6 else 15)
            print("M=%4d N=%5d  %-19s %9.3f %9.3f %5.2f" % (M, N, name, x, y, x / y), flush=True)
    a = rng.random((200, 200))
    x, y = best([lambda: a.astype(H) @ a.astype(H), lambda: a.astype(S) @ a.astype(S)], 2)
    print("NumPy 200 x 200 product: half %.1f ms, single %.3f ms" % (x, y))


def cast(a, t):
    """No copy when the precision already matches."""
    return a if a.dtype == t else fort(a, t)


def kernel(A, B, ell, t):
    A, B = fort(A / ell, t), fort(B / ell, t)
    d = gemm_nt(A, B)
    d *= t(-2)
    d += (A * A).sum(1)[:, None]
    d += (B * B).sum(1)[None]
    np.maximum(d, 0, out=d)
    d *= t(-0.5)
    return np.exp(d, out=d)


def bound(X, Y, Z, ell, beta, policy, jitter=1e-6):
    """Collapsed bound with unit signal variance; returns it and trace(beta A A')."""
    kern, solve, prod, fac = policy
    M, N = len(Z), len(X)
    L = potrf(fort(kernel(Z, Z, ell, D) + jitter * np.eye(M), fac))
    A = trsm(cast(L, solve), cast(kernel(Z, X, ell, kern), solve))
    A *= solve(np.sqrt(beta))
    C = syrk_blocked(A) if prod == "blocked" else cast(syrk(cast(A, prod)), fac)
    trace = float(np.diag(C).astype(D).sum())
    C[np.diag_indices(M)] += 1
    LB = potrf(C)
    y = fort((np.sqrt(beta) * Y)[None], solve)
    c = trsm(LB, cast(gemm_nt(A, y), fac)).astype(D)
    value = (-0.5 * N * np.log(2 * np.pi / beta) - np.log(np.diag(LB).astype(D)).sum()
             - 0.5 * beta * Y @ Y + 0.5 * (c * c).sum() - 0.5 * (beta * N - trace))
    return float(value), trace


def data(N, M, sd, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((N, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(5 * X[:, 1]) + sd * rng.standard_normal(N)
    return X, Y, X[:M]


def accuracy(seeds=5, M=150):
    names = [n for n in POLICIES if n != "double"]
    print("Largest |error| in the bound over %d datasets, nats. 2-D RBF, M=%d." % (seeds, M))
    print("'jitter' is the change from relative jitter 1e-6 to 1e-8, all in double.")
    print("'indicator' is 2^-24 * trace(beta A A').")
    print("%5s %4s %5s %9s " % ("N", "l", "sd", "indicator") + " ".join("%15s" % n for n in names) + "    jitter")
    for N in (1000, 5000, 25000):
        for ell in (0.1, 0.5):
            for sd in (1.0, 0.1, 0.01):
                err, ind, jit = {n: 0.0 for n in names}, 0.0, 0.0
                for s in range(seeds):
                    X, Y, Z = data(N, M, sd, s)
                    beta = sd ** -2
                    ref, tr = bound(X, Y, Z, ell, beta, POLICIES["double"])
                    ind = max(ind, EPS32 * tr)
                    try:
                        jit = max(jit, abs(bound(X, Y, Z, ell, beta, POLICIES["double"], 1e-8)[0] - ref))
                    except np.linalg.LinAlgError:
                        jit = np.inf
                    for n in names:
                        try:
                            e = abs(bound(X, Y, Z, ell, beta, POLICIES[n])[0] - ref)
                        except np.linalg.LinAlgError:
                            e = np.inf
                        err[n] = max(err[n], e)
                print("%5d %4.1f %5.2f %9.1e " % (N, ell, sd, ind)
                      + " ".join("%15.1e" % err[n] for n in names) + "   %.1e" % jit, flush=True)


def whole_bound():
    print("CPU ms for the whole bound, and speed-up over double")
    names = [n for n in POLICIES if n != "all single"]
    for N, M in ((1000, 100), (10000, 200), (10000, 500), (5000, 1000)):
        X, Y, Z = data(N, M, 0.1, 0)
        t = best([lambda p=POLICIES[n]: bound(X, Y, Z, 0.1, 100.0, p) for n in names], 7)
        print("N=%5d M=%4d  " % (N, M) + "  ".join(
            "%s %.1f (%.2fx)" % (n, v, t[0] / v) for n, v in zip(names, t)), flush=True)


if __name__ == "__main__":
    print("# " + LIB.openblas_get_config().decode())
    {"speed": speed, "accuracy": accuracy, "bound": whole_bound}[sys.argv[1]]()
