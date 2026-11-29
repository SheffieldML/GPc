"""CIP-0048 Phase 0: reference covariance matrices for SIM and LFM.

Two independent references are built here and cross-checked:

1. GPy's EQ_ODE1 (SIM) and EQ_ODE2 (LFM) closed forms for K_uu and K_fu.
   GPy has no full K_ff for outputs (it raises NotImplementedError), and no
   delay term in EQ_ODE1, so these cover the delay-free, GPy-supported surface.

2. A definition-based reference by Gauss-Legendre quadrature. Each output is

       y_d(t) = sum_q W[d,q] * int_0^t G_d(t-s) u_q(s - delta_d) ds,

   with zero initial conditions, where G_d is the impulse response:
     SIM : G_d(tau) = exp(-decay_d * tau)
     LFM : G_d(tau) = Green's function of y'' + C_d y' + B_d y = u,
           with the underdamped, critically damped and overdamped forms.
   and u_q is a zero-mean GP with covariance exp(-(s-s')^2 / l_q^2).
   This gives K_fu, and K_ff by integrating both time arguments, without
   relying on GPy or GPmat.

The script prints agreement between (1) and (2) where both exist, the
quadrature convergence, and the positive semi-definiteness of K_ff.
Fixtures are written to cip/cip0048/fixtures/ as .npz files.

Run with GPy on the path, e.g.

    GPY_ROOT=/Users/neil/SheffieldML/GPy \
        /Users/neil/SheffieldML/GPy/.venv/bin/python \
        cip/cip0048/experiments/phase0_reference.py
"""

import os
import subprocess
import sys

import numpy as np

GPY_ROOT = os.environ.get("GPY_ROOT", "/Users/neil/SheffieldML/GPy")
sys.path.insert(0, GPY_ROOT)
from GPy.kern import EQ_ODE1, EQ_ODE2  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_DIR = os.path.normpath(os.path.join(HERE, "..", "fixtures"))

NODES = 200
XG, WG = np.polynomial.legendre.leggauss(NODES)


def green(tau, kind, par, d):
    """Impulse response G_d(tau) for tau >= 0."""
    if kind == "sim":
        return np.exp(-par["decay"][d] * tau)
    C = par["C"][d]
    B = par["B"][d]
    disc = C * C / 4.0 - B
    if abs(disc) < 1e-12:  # critical damping
        return tau * np.exp(-C / 2.0 * tau)
    root = np.sqrt(complex(disc))
    r1 = -C / 2.0 + root
    r2 = -C / 2.0 - root
    return ((np.exp(r1 * tau) - np.exp(r2 * tau)) / (r1 - r2)).real


def output_rows(t_out, idx_out, kind, par, nodes=NODES):
    """For each (time, output) row, Gauss-Legendre nodes s and weights a with
    a_j = w_j * G_d(t - s_j), so that the output integral is a . f(s)."""
    xg, wg = np.polynomial.legendre.leggauss(nodes)
    rows = []
    for t, d in zip(t_out, idx_out):
        s = 0.5 * t * (xg + 1.0)
        w = 0.5 * t * wg
        a = w * green(t - s, kind, par, d)
        rows.append((s, a, d))
    return rows


def reference_kfu(rows, z, z_q, kind, par):
    """K_fu[r, j] = W[d, q_j] * sum_k a_r[k] k_{q_j}(s_rk - delta_d, z_j)."""
    W = par["W"]
    l = par["lengthscale"]
    delay = par.get("delay", np.zeros(W.shape[0]))
    out = np.zeros((len(rows), len(z)))
    for r, (s, a, d) in enumerate(rows):
        x = s - delay[d]
        for j, (zj, qj) in enumerate(zip(z, z_q)):
            k = np.exp(-((x - zj) ** 2) / l[qj] ** 2)
            out[r, j] = W[d, qj] * np.dot(a, k)
    return out


def reference_kuu(z, z_q, par):
    """K_uu[j, j'] = exp(-(z_j - z_j')^2 / l_q^2) if q_j = q_j', else 0."""
    l = par["lengthscale"]
    diff = z[:, None] - z[None, :]
    same_q = z_q[:, None] == z_q[None, :]
    lq = np.array([l[q] for q in z_q])
    return np.where(same_q, np.exp(-(diff ** 2) / lq[:, None] ** 2), 0.0)


def reference_kff(rows, par):
    """K_ff[r, r'] = sum_q W[d,q] W[d',q] a_r^T K_q(s_r - delta_d, s_r' - delta_d') a_r'."""
    W = par["W"]
    l = par["lengthscale"]
    delay = par.get("delay", np.zeros(W.shape[0]))
    n = len(rows)
    K = np.zeros((n, n))
    for r, (sr, ar, dr) in enumerate(rows):
        xr = sr - delay[dr]
        for c, (sc, ac, dc) in enumerate(rows):
            xc = sc - delay[dc]
            diff = xr[:, None] - xc[None, :]
            val = 0.0
            for q in range(W.shape[1]):
                kq = np.exp(-(diff ** 2) / l[q] ** 2)
                val += W[dr, q] * W[dc, q] * (ar @ kq @ ac)
            K[r, c] = val
    return K


def gpy_kernel(kind, D, Q, par):
    if kind == "sim":
        return EQ_ODE1(input_dim=2, output_dim=D, rank=Q, W=par["W"],
                       lengthscale=par["lengthscale"], decay=par["decay"])
    return EQ_ODE2(input_dim=2, output_dim=D, rank=Q, W=par["W"],
                   lengthscale=par["lengthscale"], C=par["C"], B=par["B"])


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


CASES = {
    # First-order, delay-free: GPy's EQ_ODE1 surface.
    "sim_nodelay": dict(kind="sim", W=np.array([[0.8, -0.5], [0.3, 1.1]]),
                        lengthscale=np.array([0.9, 1.4]), decay=np.array([0.7, 1.3]),
                        delay=np.array([0.0, 0.0]), gpy=True),
    # First-order with delay: GPmat's SIM has delta_d; GPy's EQ_ODE1 does not.
    "sim_delay": dict(kind="sim", W=np.array([[0.8, -0.5], [0.3, 1.1]]),
                      lengthscale=np.array([0.9, 1.4]), decay=np.array([0.7, 1.3]),
                      delay=np.array([0.4, 0.0]), gpy=False),
    # Second-order: one underdamped and one overdamped output in one kernel.
    "lfm_under_over": dict(kind="lfm", W=np.array([[0.8, -0.5], [0.3, 1.1]]),
                           lengthscale=np.array([0.9, 1.4]), C=np.array([0.6, 3.0]),
                           B=np.array([2.0, 0.8]), delay=np.zeros(2), gpy=True),
    # Second-order critically damped outputs (C^2 = 4B).
    "lfm_critical": dict(kind="lfm", W=np.array([[0.8, -0.5], [0.3, 1.1]]),
                         lengthscale=np.array([0.9, 1.4]), C=np.array([2.0, 1.0]),
                         B=np.array([1.0, 0.25]), delay=np.zeros(2), gpy=True),
}

T_OUT = np.array([0.0, 0.5, 1.0, 1.7, 2.5, 3.2, 4.0])
Z = np.array([0.0, 0.8, 1.9, 3.1])
Z_Q = np.array([0, 1, 0, 1])


def run_case(name, spec):
    D, Q = spec["W"].shape
    kind = spec["kind"]
    par = dict(W=spec["W"], lengthscale=spec["lengthscale"], delay=spec["delay"])
    if kind == "sim":
        par["decay"] = spec["decay"]
    else:
        par["C"] = spec["C"]
        par["B"] = spec["B"]

    # Full output grid: every time for every output.
    t_rows = np.repeat(T_OUT, D)
    d_rows = np.tile(np.arange(D), len(T_OUT))
    rows = output_rows(t_rows, d_rows, kind, par)
    rows_hi = output_rows(t_rows, d_rows, kind, par, nodes=2 * NODES)

    kff_ref = reference_kff(rows, par)
    kff_ref_hi = reference_kff(rows_hi, par)
    kfu_ref = reference_kfu(rows, Z, Z_Q, kind, par)
    kuu_ref = reference_kuu(Z, Z_Q, par)

    eig = np.linalg.eigvalsh(0.5 * (kff_ref + kff_ref.T))
    print(f"\n[{name}] kind={kind} D={D} Q={Q} delay={spec['delay']}")
    print(f"  quadrature convergence  max|Kff({NODES})-Kff({2*NODES})| = "
          f"{np.max(np.abs(kff_ref - kff_ref_hi)):.2e}")
    print(f"  K_ff min eigenvalue     = {eig.min():.2e} (PSD if >= -1e-10)")

    fixture = dict(kind=np.array(kind), W=spec["W"], lengthscale=spec["lengthscale"],
                   delay=spec["delay"], t_out=t_rows, idx_out=d_rows, z=Z, z_q=Z_Q,
                   kuu_ref=kuu_ref, kfu_ref=kfu_ref, kff_ref=kff_ref)
    if kind == "sim":
        fixture["decay"] = spec["decay"]
    else:
        fixture["C"] = spec["C"]
        fixture["B"] = spec["B"]

    if spec["gpy"]:
        kern = gpy_kernel(kind, D, Q, spec)
        X_out = np.column_stack([t_rows, d_rows])
        X_lat = np.column_stack([Z, D + Z_Q])
        kuu_gpy = kern.K(X_lat)
        kfu_gpy = kern.K(X_out, X_lat)
        d_uu = np.max(np.abs(kuu_gpy - kuu_ref))
        d_fu = np.max(np.abs(kfu_gpy - kfu_ref))
        print(f"  GPy vs definition: max|K_uu diff| = {d_uu:.2e}, max|K_fu diff| = {d_fu:.2e}")
        d_diag = np.max(np.abs(kern.Kdiag(X_out) - np.diag(kff_ref)))
        print(f"  GPy Kdiag vs definition: max diff = {d_diag:.2e}")
        try:
            kern.K(X_out)
            print("  GPy K_ff: returned a value (unexpected)")
        except NotImplementedError:
            print("  GPy K_ff: NotImplementedError, as documented")
        fixture["kuu_gpy"] = kuu_gpy
        fixture["kfu_gpy"] = kfu_gpy
    else:
        print("  GPy: not compared (GPy has no delay term)")

    os.makedirs(FIXTURE_DIR, exist_ok=True)
    out = os.path.join(FIXTURE_DIR, f"phase0_{name}.npz")
    np.savez(out, **fixture)
    print(f"  wrote {os.path.relpath(out, os.path.join(HERE, '..', '..', '..'))}")


def main():
    print(f"GPy root: {GPY_ROOT} (commit {git_head(GPY_ROOT)})")
    for name, spec in CASES.items():
        run_case(name, spec)


if __name__ == "__main__":
    main()
