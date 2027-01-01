"""CIP-0071: reference solutions for testSvm.cpp from scikit-learn's SVC.

Run: uv run --no-project --with scikit-learn python testdata/svm/gen_svc_fixture.py
Prints the SvcReference table of testSvm.cpp. The data come from a formula, so that
both programs build the same problem without a data file.
"""
import numpy as np
import sklearn
from sklearn.svm import SVC

N, Q, M = 60, 2, 4


def point(i, d):
    return 1.5 * np.sin(1.0 + 12.9898 * i + 78.233 * d)


X = np.array([[point(i, d) for d in range(Q)] for i in range(N)])
y = np.array([1.0 if X[i, 0] * X[i, 1] + 0.6 * np.sin(5.0 * i) > 0 else -1.0 for i in range(N)])
Xt = np.array([[point(1000 + i, d) for d in range(Q)] for i in range(M)])

print(f"// scikit-learn {sklearn.__version__}, tol=1e-9")
for name, C, kw in (
    ("rbf", 1.0, dict(kernel="rbf", gamma=0.5 / 0.7**2)),
    ("rbf", 100.0, dict(kernel="rbf", gamma=0.5 / 0.7**2)),
    ("lin", 1.0, dict(kernel="linear")),
    ("poly", 1.0, dict(kernel="poly", gamma=0.5, coef0=1.0, degree=2)),
):
    m = SVC(C=C, tol=1e-9, **kw).fit(X, y)
    b = m.dual_coef_[0]
    obj = 0.5 * b @ (m.decision_function(X[m.support_]) - m.intercept_[0]) - np.abs(b).sum()
    f = ", ".join(f"{v:.9f}" for v in m.decision_function(Xt))
    print(f'  {{"{name}", {C}, {obj:.9f}, {m.intercept_[0]:.9f}, {{{f}}}}},')
