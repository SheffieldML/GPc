"""CIP-0071 Phase 3: gpc.SVM. The solver itself is tested in testSvm.cpp."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import gpc


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(71)
    X = r.standard_normal((300, 3))
    y = np.where(np.sin(2 * X[:, 0]) + X[:, 1] > 0, 1, -1)
    y[r.random(300) < 0.1] *= -1
    return X, y


KERNELS = {
    "rbf": lambda: gpc.kern.RBF(3, lengthscale=1.2),
    "matern+white": lambda: gpc.kern.Matern32(3) + gpc.kern.White(3, variance=0.1),
    "linear": lambda: gpc.kern.Linear(3),
    "rbf*linear": lambda: gpc.kern.RBF(3) * gpc.kern.Linear(3),
    "active dims": lambda: gpc.kern.RBF(2, active_dims=[2, 0]) + gpc.kern.Bias(3),
}


@pytest.mark.parametrize("name", KERNELS)
def test_solution_is_optimal(data, name):
    """Optimality conditions from Kern.K, independent of the solver's own kernel rows."""
    X, y = data
    kernel, C = KERNELS[name](), 2.0
    m = gpc.SVM(X, y, kernel=kernel, C=C).fit()
    b = np.zeros(len(X))
    b[m.support_] = m.dual_coef_
    a = y * b
    f = kernel.K(X) @ b
    v = y - f
    up = np.where(y > 0, a < C, a > 0)
    low = np.where(y > 0, a > 0, a < C)
    assert a.min() >= 0 and a.max() <= C
    assert abs(b.sum()) < 1e-9 * np.abs(b).sum()
    assert v[up].max() - v[low].min() <= 1.01e-3
    assert m.dual_objective_ == pytest.approx(0.5 * b @ f - a.sum(), rel=1e-5)


def test_decision_function_is_the_kernel_expansion(data):
    X, y = data
    kernel = KERNELS["matern+white"]()
    m = gpc.SVM(X, y, kernel=kernel).fit()
    Xt = X[:40] + 0.1
    want = kernel.K(Xt, m.support_vectors_) @ m.dual_coef_ + m.intercept_
    np.testing.assert_allclose(m.decision_function(Xt), want, atol=1e-10)
    np.testing.assert_array_equal(m.support_vectors_, X[m.support_])


@pytest.mark.parametrize("labels", [(0, 1), (-1, 1), (3, 8), (False, True), (0.5, 2.5)])
def test_labels_come_back_as_supplied(data, labels):
    X, y = data
    given = np.asarray(labels)[(y > 0).astype(int)]
    for shape in ((-1,), (-1, 1)):
        m = gpc.SVM(X, given.reshape(shape), C=10.0).fit()
        p = m.predict(X)
        assert p.shape == (300,) and p.dtype == given.dtype
        assert set(np.unique(p)) <= set(labels)
        assert np.mean(p == given) > 0.85


def test_save_and_load(data, tmp_path):
    X, y = data
    m = gpc.SVM(X, y, kernel=KERNELS["active dims"](), C=3.0).fit()
    path = tmp_path / "svm.model"
    m.save(path)
    back = gpc.SVM.load(path)
    np.testing.assert_allclose(back.decision_function(X), m.decision_function(X), atol=1e-12)
    np.testing.assert_array_equal(back.predict(X), m.predict(X))
    assert back.C == 3.0 and len(back.support_) == len(m.support_) and back.n == 300
    with pytest.raises(gpc.GpcError, match="refit"):
        back.fit()


def test_options_do_not_change_the_solution(data):
    X, y = data
    ref = gpc.SVM(X, y, C=5.0).fit()
    for kw in (dict(shrinking=False), dict(cache_mb=0)):
        m = gpc.SVM(X, y, C=5.0).fit(**kw)
        assert m.dual_objective_ == pytest.approx(ref.dual_objective_, rel=1e-5)


def test_refusals(data):
    X, y = data
    with pytest.raises(gpc.GpcError, match="two classes"):
        gpc.SVM(X, np.ones(300))
    with pytest.raises(gpc.GpcError, match="more than two"):
        gpc.SVM(X, np.arange(300))
    with pytest.raises(gpc.GpcError, match="positive"):
        gpc.SVM(X, y, C=-1)
    with pytest.raises(gpc.GpcError, match="finite"):
        gpc.SVM(np.full_like(X, np.nan), y)
    with pytest.raises(TypeError, match="numeric"):
        gpc.SVM(X, np.where(y > 0, "a", "b"))
    with pytest.raises(TypeError, match="kernel"):
        gpc.SVM(X, y, kernel="rbf")
    with pytest.raises(ValueError):
        gpc.SVM(X, y[:-1])
    m = gpc.SVM(X, y)
    with pytest.raises(gpc.GpcError, match="fitted"):
        m.support_
    with pytest.raises(gpc.GpcError, match="fitted"):
        m.predict(X)
    with pytest.raises(gpc.GpcError, match="tol"):
        m.fit(tol=0)
    m.fit()
    with pytest.raises(gpc.GpcError, match="columns"):
        m.predict(X[:, :2])
    assert "Support vectors" in str(m)
    assert not hasattr(m, "predict_proba") and not hasattr(m, "optimize")


def test_matches_scikit_learn(data):
    svm = pytest.importorskip("sklearn.svm")
    X, y = data
    ref = svm.SVC(C=2.0, gamma=0.5 / 1.2**2, tol=1e-6).fit(X, y)
    m = gpc.SVM(X, y, kernel=KERNELS["rbf"](), C=2.0).fit(tol=1e-6)
    np.testing.assert_allclose(m.decision_function(X), ref.decision_function(X), atol=1e-4)


def test_libsvm_notice():
    """LIBSVM's licence requires its notice in binary distributions too."""
    package = pathlib.Path(gpc.__file__).parent
    found = [p for p in (package / "NOTICE", package.parents[1] / "NOTICE") if p.is_file()]
    assert found and "Chih-Chung Chang and Chih-Jen Lin" in found[0].read_text()
