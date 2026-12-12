"""CIP-005D: smoke tests for EPDTC (sparse EP DTC) in the Python façade.

Checks that SparseGPClassification with EP inference produces a finite
log-likelihood and that predict returns valid probabilities.

Note: both GPClassification and SparseGPClassification expose `objective()`
(= negative log-likelihood); `log_likelihood = -objective()`.
"""
import numpy as np
import pytest

try:
    from gpc import SparseGPClassification
    _HAVE_GPC = True
except ImportError:
    _HAVE_GPC = False

pytestmark = pytest.mark.skipif(not _HAVE_GPC, reason="gpc._gpc extension not built")


@pytest.fixture
def toy_cls():
    rng = np.random.default_rng(7)
    N = 12
    X = rng.standard_normal((N, 2))
    Y = (X[:, 0] > 0).astype(float).reshape(-1, 1)
    Z = rng.standard_normal((4, 2))   # M=4 < N=12
    return X, Y, Z


def test_epdtc_finite_log_likelihood(toy_cls):
    X, Y, Z = toy_cls
    model = SparseGPClassification(X, Y, Z=Z, inference="ep")
    ll = -model.objective()
    assert np.isfinite(ll), f"Expected finite LL, got {ll}"


def test_epdtc_predict_proba(toy_cls):
    X, Y, Z = toy_cls
    model = SparseGPClassification(X, Y, Z=Z, inference="ep")
    model.objective()   # triggers EP run to populate cache
    prob, _ = model.predict(X[:5])
    assert prob.shape[0] == 5
    assert np.all(prob >= 0.0) and np.all(prob <= 1.0)


def test_epdtc_z_eq_x_finite():
    """EPDTC (Z=X) gives a finite LL.

    The numerical equivalence of DTC EP (Z=X) with dense FTC EP at the same
    kernel hyperparameters is verified by the C++ test testDtcEpMatchesFtcEp
    (testEp.cpp).  Python-side, the kernel compound structures differ between
    GPClassification (RBF+Bias+White) and SparseGPClassification (RBF+White),
    so we only check finiteness here.
    """
    rng = np.random.default_rng(13)
    N = 6
    X = rng.standard_normal((N, 1))
    Y = (X[:, 0] > 0).astype(float).reshape(-1, 1)

    sparse = SparseGPClassification(X, Y, Z=X.copy(), inference="ep")
    ll_sparse = -sparse.objective()

    assert np.isfinite(ll_sparse), f"Sparse EP (Z=X) LL not finite: {ll_sparse}"
    # LL should be strictly negative for a non-trivial classification problem.
    assert ll_sparse < 0.0, f"Expected negative LL, got {ll_sparse}"
