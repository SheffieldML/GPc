// CIP-004A Phase 3 (sub-phases 3a to 3d): unit tests for LinearFull, Spline, TruncLinear(_inf) and the BasisFuncKernel family.
//
// LinearFull (GPy linear.py) has K(X, X2) = X (W W^T + diag(kappa)) X2^T. Spline (GPy spline.py)
// is the one-dimensional linear spline with K = v^2 (1 + (1+c) u u'/16 + (c/3)(|d|^3 - (u^3 + u'^3))/4096).
// These tests check the reference values against independent evaluations of those formulas, the
// parameter gradients (cross and self covariance) and the input gradients against central finite
// differences, the stream round-trip, and the guards.

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "CKern.h"
#include "CMatrix.h"
#include "ndlexceptions.h"

using namespace std;

static int nFail = 0;

static void checkNear(const string& label, double got, double want, double tol)
{
  double err = std::fabs(got - want);
  if(!(err <= tol))
  {
    cerr << "FAIL [" << label << "]: got=" << got << " want=" << want
         << " err=" << err << " tol=" << tol << endl;
    nFail++;
  }
}

static void checkTrue(const string& label, bool cond)
{
  if(!cond)
  {
    cerr << "FAIL [" << label << "]" << endl;
    nFail++;
  }
}

static double maxAbsDiff(const CMatrix& A, const CMatrix& B)
{
  double m = 0.0;
  for(unsigned int r = 0; r < A.getRows(); r++)
    for(unsigned int c = 0; c < A.getCols(); c++)
      m = std::max(m, std::fabs(A.getVal(r, c) - B.getVal(r, c)));
  return m;
}

// Deterministic, reasonably spread inputs in roughly [-1.5, 1.5]^d.
static CMatrix inputs(unsigned int n, unsigned int d, double phase)
{
  CMatrix X(n, d);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < d; j++)
      X.setVal(3.0 * (((i * 7 + j * 3 + 1) % 11) / 10.0 - 0.5) + 0.2 * std::sin(phase + i + 2.0 * j), i, j);
  return X;
}

static CMatrix weights(unsigned int n, unsigned int m)
{
  CMatrix C(n, m);
  for(unsigned int r = 0; r < n; r++)
    for(unsigned int c = 0; c < m; c++)
      C.setVal(0.3 + 0.1 * static_cast<double>((r * 5 + c * 3) % 7) - 0.2 * static_cast<double>(r == c), r, c);
  return C;
}

// Independent evaluation of K = X (W W^T + diag kappa) X2^T.
static CMatrix referenceK(const CMatrix& W, const CMatrix& kappa, const CMatrix& X, const CMatrix& X2)
{
  const unsigned int d = X.getCols(), rank = W.getCols();
  CMatrix P(d, d);
  for(unsigned int i = 0; i < d; i++)
    for(unsigned int j = 0; j < d; j++)
    {
      double s = (i == j) ? kappa.getVal(0, i) : 0.0;
      for(unsigned int r = 0; r < rank; r++)
        s += W.getVal(i, r) * W.getVal(j, r);
      P.setVal(s, i, j);
    }
  CMatrix K(X.getRows(), X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int k = 0; k < X2.getRows(); k++)
    {
      double s = 0.0;
      for(unsigned int a = 0; a < d; a++)
        for(unsigned int b = 0; b < d; b++)
          s += X.getVal(i, a) * P.getVal(a, b) * X2.getVal(k, b);
      K.setVal(s, i, k);
    }
  return K;
}

static void setWandKappa(CKern& k, const vector<double>& params)
{
  for(unsigned int p = 0; p < params.size(); p++)
    k.setParam(params[p], p);
}

// Central finite differences of sum(cov .* K) with respect to every parameter, against getGradParam.
static void fdCheckParams(const string& label, CKern& k, const CMatrix& X, const CMatrix& X2)
{
  const unsigned int n = X.getRows(), m = X2.getRows();
  const CMatrix cov = weights(n, m);
  const double eps = 1e-6;
  double largest = 0.0;
  CMatrix K0(n, m);
  k.compute(K0, X, X2);
  double kScale = 0.0;
  for(unsigned int r = 0; r < n; r++)
    for(unsigned int c = 0; c < m; c++)
      kScale = std::max(kScale, std::fabs(K0.getVal(r, c)));
  for(unsigned int p = 0; p < k.getNumParams(); p++)
  {
    const double orig = k.getParam(p);
    CMatrix Kp(n, m), Km(n, m);
    k.setParam(orig + eps, p); k.compute(Kp, X, X2);
    k.setParam(orig - eps, p); k.compute(Km, X, X2);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int r = 0; r < n; r++)
      for(unsigned int c = 0; c < m; c++)
        fd += cov.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
    largest = std::max(largest, std::fabs(fd));
    const double analytic = k.getGradParam(p, X, X2, cov);
    checkNear(label + " dK/dtheta_" + to_string(p), analytic, fd, 1e-6 * (1.0 + std::fabs(fd)));
  }
  checkTrue(label + " gradients are non-trivial", largest > 1e-3 * std::max(kScale, 1e-12));
}

// Self-covariance parameter gradients: getGradParam(p, X, cov) must equal the FD of sum(cov .* K(X,X)).
static void fdCheckParamsSelf(const string& label, CKern& k, const CMatrix& X)
{
  const unsigned int n = X.getRows();
  const CMatrix cov = weights(n, n);
  const double eps = 1e-6;
  for(unsigned int p = 0; p < k.getNumParams(); p++)
  {
    const double orig = k.getParam(p);
    CMatrix Kp(n, n), Km(n, n);
    k.setParam(orig + eps, p); k.compute(Kp, X);
    k.setParam(orig - eps, p); k.compute(Km, X);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int r = 0; r < n; r++)
      for(unsigned int c = 0; c < n; c++)
        fd += cov.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
    const double analytic = k.getGradParam(p, X, cov);
    checkNear(label + " self dK/dtheta_" + to_string(p), analytic, fd, 1e-6 * (1.0 + std::fabs(fd)));
  }
}

// Input gradients: gX(k, j) = d K(X[row], X2[k]) / d X[row][j] and gDiag(i, j) = d K(X[i], X[i]) / d X[i][j].
static void fdCheckInputGrads(const string& label, CKern& k, const CMatrix& X, const CMatrix& X2)
{
  const double eps = 1e-6;
  const unsigned int d = X.getCols();
  for(unsigned int row = 0; row < X.getRows(); row++)
  {
    CMatrix gX(X2.getRows(), d);
    k.getGradX(gX, X, row, X2);
    for(unsigned int j = 0; j < d; j++)
    {
      CMatrix Xp(X), Xm(X);
      Xp.setVal(X.getVal(row, j) + eps, row, j);
      Xm.setVal(X.getVal(row, j) - eps, row, j);
      CMatrix Kp(X.getRows(), X2.getRows()), Km(X.getRows(), X2.getRows());
      k.compute(Kp, Xp, X2);
      k.compute(Km, Xm, X2);
      for(unsigned int kk = 0; kk < X2.getRows(); kk++)
      {
        const double fd = (Kp.getVal(row, kk) - Km.getVal(row, kk)) / (2.0 * eps);
        checkNear(label + " getGradX row " + to_string(row) + " k " + to_string(kk) + " dim " + to_string(j),
                  gX.getVal(kk, j), fd, 1e-6 * (1.0 + std::fabs(fd)));
      }
    }
  }
  CMatrix gDiag(X.getRows(), d);
  k.getDiagGradX(gDiag, X);
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < d; j++)
    {
      CMatrix Xp(X), Xm(X);
      Xp.setVal(X.getVal(i, j) + eps, i, j);
      Xm.setVal(X.getVal(i, j) - eps, i, j);
      CMatrix Kp(X.getRows(), X.getRows()), Km(X.getRows(), X.getRows());
      k.compute(Kp, Xp);
      k.compute(Km, Xm);
      const double fd = (Kp.getVal(i, i) - Km.getVal(i, i)) / (2.0 * eps);
      checkNear(label + " getDiagGradX point " + to_string(i) + " dim " + to_string(j),
                gDiag.getVal(i, j), fd, 1e-6 * (1.0 + std::fabs(fd)));
    }
}

static void testValues()
{
  // d = 3, rank = 2: W is 3x2 (row-major parameters 0..5), kappa is 1x3 (parameters 6..8).
  CMatrix W(3, 2), kappa(1, 3);
  const double wv[6] = {0.7, -0.4, 0.3, 0.9, -0.6, 0.25};
  const double kv[3] = {0.5, 1.3, 0.08};
  for(unsigned int i = 0; i < 3; i++)
    for(unsigned int r = 0; r < 2; r++)
      W.setVal(wv[2 * i + r], i, r);
  for(unsigned int j = 0; j < 3; j++)
    kappa.setVal(kv[j], 0, j);

  CLinearFullKern k(3, 2);
  k.setW(W);
  k.setKappa(kappa);
  checkNear("linfull getParam W(0,0)", k.getParam(0), 0.7, 1e-14);
  checkNear("linfull getParam W(2,1)", k.getParam(5), 0.25, 1e-14);
  checkNear("linfull getParam kappa_0", k.getParam(6), 0.5, 1e-14);
  checkNear("linfull getParam kappa_2", k.getParam(8), 0.08, 1e-14);
  checkTrue("linfull numParams", k.getNumParams() == 9);
  checkTrue("linfull name", k.getType() == "linfull" && k.getRank() == 2);

  const CMatrix X = inputs(7, 3, 0.1), X2 = inputs(5, 3, 0.9);
  CMatrix K(7, 5), Kref = referenceK(W, kappa, X, X2);
  k.compute(K, X, X2);
  checkNear("linfull K(X,X2) vs reference", maxAbsDiff(K, Kref), 0.0, 1e-12);

  CMatrix Kself(7, 7), KselfRef = referenceK(W, kappa, X, X);
  k.compute(Kself, X);
  checkNear("linfull K(X,X) vs reference", maxAbsDiff(Kself, KselfRef), 0.0, 1e-12);
  for(unsigned int i = 0; i < 7; i++)
    for(unsigned int l = 0; l < 7; l++)
      checkNear("linfull symmetry (" + to_string(i) + "," + to_string(l) + ")",
                Kself.getVal(i, l), Kself.getVal(l, i), 1e-12);

  // Diagonal element and row-wise computation.
  for(unsigned int i = 0; i < 7; i++)
    checkNear("linfull diagComputeElement " + to_string(i), k.diagComputeElement(X, i), KselfRef.getVal(i, i), 1e-12);
  for(unsigned int row = 0; row < 5; row++)
  {
    CMatrix col(7, 1);
    k.compute(col, X, X2, row);
    for(unsigned int i = 0; i < 7; i++)
      checkNear("linfull row compute (" + to_string(i) + "," + to_string(row) + ")", col.getVal(i, 0), K.getVal(i, row), 1e-12);
  }

  // Variance is trace(P) = sum_j (sum_r W_jr^2 + kappa_j).
  double trP = kappa.getVal(0, 0) + kappa.getVal(0, 1) + kappa.getVal(0, 2);
  for(unsigned int i = 0; i < 6; i++)
    trP += wv[i] * wv[i];
  checkNear("linfull getVariance is trace(P)", k.getVariance(), trP, 1e-12);

  // Setting the variance is not defined for LinearFull.
  bool threw = false;
  try { k.setVariance(2.0); } catch(...) { threw = true; }
  checkTrue("linfull setVariance throws", threw);
}

static void testParameterGradients()
{
  // Rank 2, d = 2 with a mix of signs and a non-trivial kappa.
  {
    CLinearFullKern k(2, 2);
    setWandKappa(k, {0.7, -0.4, 0.3, 0.9, 0.5, 1.3});
    const CMatrix X = inputs(6, 2, 0.3), X2 = inputs(4, 2, 1.7);
    fdCheckParams("linfull rank2 cross", k, X, X2);
    fdCheckParamsSelf("linfull rank2", k, X);
  }
  // Rank 1, d = 3.
  {
    CLinearFullKern k(3, 1);
    setWandKappa(k, {0.6, -1.1, 0.8, 0.4, 0.2, 1.5});
    const CMatrix X = inputs(5, 3, 2.1), X2 = inputs(6, 3, 0.4);
    fdCheckParams("linfull rank1 cross", k, X, X2);
    fdCheckParamsSelf("linfull rank1", k, X);
  }
}

static void testInputGradients()
{
  CLinearFullKern k(2, 2);
  setWandKappa(k, {0.7, -0.4, 0.3, 0.9, 0.5, 1.3});
  const CMatrix X = inputs(4, 2, 0.2), X2 = inputs(3, 2, 1.1);
  fdCheckInputGrads("linfull", k, X, X2);
}

// Active dimensions: the kernel acts on columns {0, 2} of 3-column inputs (inputDim = 2).
static void testActiveDims()
{
  CLinearFullKern k(2, 1);
  k.setActiveDims({0, 2});
  setWandKappa(k, {0.6, -1.1, 0.8, 0.4});  // W is 2x1, kappa is 1x2
  const CMatrix X = inputs(6, 3, 0.8), X2 = inputs(4, 3, 1.9);

  CMatrix W(2, 1), kappa(1, 2);
  W.setVal(0.6, 0, 0); W.setVal(-1.1, 1, 0);
  kappa.setVal(0.8, 0, 0); kappa.setVal(0.4, 0, 1);
  // Reference: the same formula on the sliced columns.
  CMatrix Xs(6, 2), X2s(4, 2);
  for(unsigned int i = 0; i < 6; i++) { Xs.setVal(X.getVal(i, 0), i, 0); Xs.setVal(X.getVal(i, 2), i, 1); }
  for(unsigned int i = 0; i < 4; i++) { X2s.setVal(X2.getVal(i, 0), i, 0); X2s.setVal(X2.getVal(i, 2), i, 1); }

  CMatrix K(6, 4);
  k.compute(K, X, X2);
  checkNear("linfull active K(X,X2) vs sliced reference", maxAbsDiff(K, referenceK(W, kappa, Xs, X2s)), 0.0, 1e-12);

  CMatrix Kself(6, 6);
  k.compute(Kself, X);
  checkNear("linfull active K(X,X) vs sliced reference", maxAbsDiff(Kself, referenceK(W, kappa, Xs, Xs)), 0.0, 1e-12);

  fdCheckParams("linfull active cross", k, X, X2);
  fdCheckParamsSelf("linfull active", k, X);
  fdCheckInputGrads("linfull active", k, X, X2);
}

static void testStreamAndCopy()
{
  CLinearFullKern k(3, 2);
  setWandKappa(k, {0.7, -0.4, 0.3, 0.9, -0.6, 0.25, 0.5, 1.3, 0.08});
  const CMatrix X = inputs(6, 3, 0.6);
  CMatrix K(6, 6);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("linfull stream type", k2->getType() == "linfull");
  CLinearFullKern* lf = dynamic_cast<CLinearFullKern*>(k2.get());
  checkTrue("linfull stream is LinearFull", lf != nullptr);
  if(lf)
    checkTrue("linfull stream rank", lf->getRank() == 2);
  checkTrue("linfull stream numParams", k2->getNumParams() == 9);
  for(unsigned int p = 0; p < 9; p++)
    checkNear("linfull stream param " + to_string(p), k2->getParam(p), k.getParam(p), 1e-14);
  CMatrix K2(6, 6);
  k2->compute(K2, X);
  checkNear("linfull stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  // Copy constructor must keep W, kappa, rank and the values (setInputDim resets them internally).
  CLinearFullKern kc(k);
  CMatrix Kc(6, 6);
  kc.compute(Kc, X);
  checkTrue("linfull copy rank", kc.getRank() == 2);
  for(unsigned int p = 0; p < 9; p++)
    checkNear("linfull copy param " + to_string(p), kc.getParam(p), k.getParam(p), 1e-14);
  checkNear("linfull copy K", maxAbsDiff(K, Kc), 0.0, 1e-12);

  // Parameter names feed the CIP-0014 paths (W, W_1, ...; kappa, kappa_1, ...).
  checkTrue("linfull param names", k.getParamName(0) == "W" && k.getParamName(6) == "kappa");
}

static void testGuards()
{
  bool threw = false;
  try { CLinearFullKern k(0, 1); } catch(...) { threw = true; }
  checkTrue("linfull inputDim 0 throws", threw);

  threw = false;
  try { CLinearFullKern k(2, 0); } catch(...) { threw = true; }
  checkTrue("linfull rank 0 throws", threw);

  CLinearFullKern k(2, 2);
  threw = false;
  try { k.setW(CMatrix(3, 2)); } catch(...) { threw = true; }
  checkTrue("linfull setW wrong rows throws", threw);

  threw = false;
  try { k.setKappa(CMatrix(2, 1)); } catch(...) { threw = true; }
  checkTrue("linfull setKappa wrong shape throws", threw);
}

// CIP-004A Phase 3b: Spline (GPy spline.py). K = v^2 f with u = x + 8, w = x' + 8, d = x - x',
// f = 1 + (1 + c) u w / 16 + (c/3)(|d|^3 - (u^3 + w^3)) / 4096. Inputs are one-dimensional.
static void testSplineValues()
{
  // Hand value at x = x' = 0 with v = c = 1: f = 1 + 2 * 64 / 16 - (1/3)(1024 / 4096) = 107/12.
  {
    CSplineKern kh(1);
    CMatrix Z(1, 1);
    Z.setVal(0.0, 0, 0);
    checkNear("spline hand value at (0,0)", kh.computeElement(Z, 0, Z, 0), 107.0 / 12.0, 1e-14);
  }
  // With c = 0 the cubic terms vanish and K = v^2 (1 + u w / 16) with u = x + 8.
  CMatrix X(4, 1);
  X.setVal(-2.0, 0, 0); X.setVal(-0.5, 1, 0); X.setVal(1.3, 2, 0); X.setVal(3.0, 3, 0);
  CSplineKern kc0(1);
  kc0.setParam(2.0, 0);   // v = 2
  kc0.setParam(0.0, 1);   // c = 0
  CMatrix K0(4, 4);
  kc0.compute(K0, X);
  for(unsigned int i = 0; i < 4; i++)
    for(unsigned int j = 0; j < 4; j++)
    {
      const double u = X.getVal(i, 0) + 8.0, w = X.getVal(j, 0) + 8.0;
      checkNear("spline c=0 closed form (" + to_string(i) + "," + to_string(j) + ")",
                K0.getVal(i, j), 4.0 * (1.0 + u * w / 16.0), 1e-12);
    }

  // Value path, symmetry and row-wise computation against the scalar element.
  CSplineKern k(1);
  k.setParam(1.7, 0);   // v
  k.setParam(-0.6, 1);  // c, unconstrained
  const CMatrix Xa = inputs(7, 1, 0.4), X2a = inputs(5, 1, 1.2);
  CMatrix K(7, 5);
  k.compute(K, Xa, X2a);
  // Independent scalar evaluation of the GPy formula with v = 1.7 and c = -0.6.
  const double v = 1.7, c = -0.6;
  for(unsigned int i = 0; i < 7; i++)
    for(unsigned int l = 0; l < 5; l++)
    {
      const double a = Xa.getVal(i, 0), b = X2a.getVal(l, 0);
      const double u = a + 8.0, w = b + 8.0, dist = std::fabs(a - b);
      const double f = 1.0 + (1.0 + c) * u * w / 16.0
                       + (c / 3.0) * (dist * dist * dist - (u * u * u + w * w * w)) / 4096.0;
      checkNear("spline K element (" + to_string(i) + "," + to_string(l) + ")", K.getVal(i, l), v * v * f, 1e-12);
    }
  CMatrix Kself(7, 7);
  k.compute(Kself, Xa);
  for(unsigned int i = 0; i < 7; i++)
  {
    checkNear("spline diagComputeElement " + to_string(i), k.diagComputeElement(Xa, i), Kself.getVal(i, i), 1e-12);
    for(unsigned int l = 0; l < 7; l++)
      checkNear("spline symmetry (" + to_string(i) + "," + to_string(l) + ")", Kself.getVal(i, l), Kself.getVal(l, i), 1e-12);
  }
  for(unsigned int row = 0; row < 5; row++)
  {
    CMatrix col(7, 1);
    k.compute(col, Xa, X2a, row);
    for(unsigned int i = 0; i < 7; i++)
      checkNear("spline row compute (" + to_string(i) + "," + to_string(row) + ")", col.getVal(i, 0), K.getVal(i, row), 1e-12);
  }

  // Variance: getVariance is the amplitude v^2 on K; setVariance(s) sets v = sqrt(s); parameter 0 is v.
  checkNear("spline getVariance is v^2", k.getVariance(), 1.7 * 1.7, 1e-12);
  k.setVariance(4.0);
  checkNear("spline setVariance(4) sets v = 2", k.getParam(0), 2.0, 1e-12);
  checkNear("spline getVariance after setVariance", k.getVariance(), 4.0, 1e-12);
  bool threw = false;
  try { k.setVariance(-1.0); } catch(...) { threw = true; }
  checkTrue("spline negative variance throws", threw);
  checkTrue("spline numParams and names", k.getNumParams() == 2 && k.getParamName(0) == "variance" && k.getParamName(1) == "c");
}

static void testSplineGradients()
{
  {
    CSplineKern k(1);
    k.setParam(1.3, 0);
    k.setParam(0.7, 1);
    const CMatrix X = inputs(6, 1, 0.3), X2 = inputs(4, 1, 1.7);
    fdCheckParams("spline cross", k, X, X2);
    fdCheckParamsSelf("spline", k, X);
    fdCheckInputGrads("spline", k, X, X2);
  }
  {
    // Negative c and a wider input range (beyond [-8, 8] the formula is still defined).
    CSplineKern k(1);
    k.setParam(0.8, 0);
    k.setParam(-1.4, 1);
    CMatrix X(5, 1), X2(3, 1);
    const double xs[5] = {-6.0, -2.5, 0.0, 2.2, 7.5}, zs[3] = {-7.0, 1.0, 4.5};
    for(unsigned int i = 0; i < 5; i++) X.setVal(xs[i], i, 0);
    for(unsigned int i = 0; i < 3; i++) X2.setVal(zs[i], i, 0);
    fdCheckParams("spline negative c wide range", k, X, X2);
    fdCheckParamsSelf("spline negative c wide range", k, X);
    fdCheckInputGrads("spline negative c wide range", k, X, X2);
  }
}

// Active dimension: the kernel acts on column 2 of 3-column inputs.
static void testSplineActiveDims()
{
  CSplineKern k(1);
  k.setActiveDims({2});
  k.setParam(1.1, 0);
  k.setParam(0.5, 1);
  const CMatrix X = inputs(6, 3, 0.8), X2 = inputs(4, 3, 1.9);
  CMatrix X1s(6, 1), X2s(4, 1);
  for(unsigned int i = 0; i < 6; i++) X1s.setVal(X.getVal(i, 2), i, 0);
  for(unsigned int i = 0; i < 4; i++) X2s.setVal(X2.getVal(i, 2), i, 0);
  CSplineKern ref(1);
  ref.setParam(1.1, 0);
  ref.setParam(0.5, 1);
  CMatrix K(6, 4), Kref(6, 4);
  k.compute(K, X, X2);
  ref.compute(Kref, X1s, X2s);
  checkNear("spline active K vs sliced reference", maxAbsDiff(K, Kref), 0.0, 1e-12);
  fdCheckParams("spline active cross", k, X, X2);
  fdCheckInputGrads("spline active", k, X, X2);
}

static void testSplineStreamAndCopy()
{
  CSplineKern k(1);
  k.setParam(1.25, 0);
  k.setParam(-0.9, 1);
  const CMatrix X = inputs(6, 1, 0.6);
  CMatrix K(6, 6);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("spline stream type", k2->getType() == "spline");
  checkTrue("spline stream is Spline", dynamic_cast<CSplineKern*>(k2.get()) != nullptr);
  checkTrue("spline stream numParams", k2->getNumParams() == 2);
  for(unsigned int p = 0; p < 2; p++)
    checkNear("spline stream param " + to_string(p), k2->getParam(p), k.getParam(p), 1e-14);
  CMatrix K2(6, 6);
  k2->compute(K2, X);
  checkNear("spline stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  CSplineKern kc(k);
  CMatrix Kc(6, 6);
  kc.compute(Kc, X);
  for(unsigned int p = 0; p < 2; p++)
    checkNear("spline copy param " + to_string(p), kc.getParam(p), k.getParam(p), 1e-14);
  checkNear("spline copy K", maxAbsDiff(K, Kc), 0.0, 1e-12);
}

static void testSplineGuards()
{
  bool threw = false;
  try { CSplineKern k(2); } catch(...) { threw = true; }
  checkTrue("spline inputDim 2 throws", threw);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 3c and 3d: shared checks for the TruncLinear, TruncLinear_inf and BasisFuncKernel families.
// ---------------------------------------------------------------------------

// Pairwise reference: f(A, i, B, k) = K(A[i], B[k]) computed from an independent formula.
typedef function<double(const CMatrix&, unsigned int, const CMatrix&, unsigned int)> PairFn;

// Compare compute(K, X, X2), compute(K, X), diagComputeElement and the row-wise compute against the reference.
static void checkAgainstReference(const string& label, const CKern& k, const CMatrix& X, const CMatrix& X2, const PairFn& ref)
{
  const unsigned int n = X.getRows(), m = X2.getRows();
  CMatrix K(n, m);
  k.compute(K, X, X2);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < m; j++)
      checkNear(label + " K(X,X2) (" + to_string(i) + "," + to_string(j) + ")", K.getVal(i, j), ref(X, i, X2, j), 1e-12);

  CMatrix Ks(n, n);
  k.compute(Ks, X);
  for(unsigned int i = 0; i < n; i++)
  {
    checkNear(label + " diagComputeElement " + to_string(i), k.diagComputeElement(X, i), ref(X, i, X, i), 1e-12);
    for(unsigned int j = 0; j < n; j++)
      checkNear(label + " K(X,X) (" + to_string(i) + "," + to_string(j) + ")", Ks.getVal(i, j), ref(X, i, X, j), 1e-12);
  }
  for(unsigned int j = 0; j < m; j++)
  {
    CMatrix col(n, 1);
    k.compute(col, X, X2, j);
    for(unsigned int i = 0; i < n; i++)
      checkNear(label + " row compute (" + to_string(i) + "," + to_string(j) + ")", col.getVal(i, 0), ref(X, i, X2, j), 1e-12);
  }
}

// Write, read back and copy; the restored kernel must have the same type, parameters and values.
static void checkStreamAndClone(const string& label, const CKern& k, const string& type, const CMatrix& X)
{
  const unsigned int n = X.getRows();
  CMatrix K(n, n);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue(label + " stream type", k2->getType() == type);
  checkTrue(label + " stream numParams", k2->getNumParams() == k.getNumParams());
  for(unsigned int p = 0; p < k.getNumParams() && p < k2->getNumParams(); p++)
    checkNear(label + " stream param " + to_string(p), k2->getParam(p), k.getParam(p), 1e-14);
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear(label + " stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  unique_ptr<CKern> kc(k.clone());
  checkTrue(label + " clone type", kc->getType() == type);
  checkTrue(label + " clone numParams", kc->getNumParams() == k.getNumParams());
  for(unsigned int p = 0; p < k.getNumParams() && p < kc->getNumParams(); p++)
    checkNear(label + " clone param " + to_string(p), kc->getParam(p), k.getParam(p), 1e-14);
  CMatrix Kc(n, n);
  kc->compute(Kc, X);
  checkNear(label + " clone K", maxAbsDiff(K, Kc), 0.0, 1e-12);
}

// CIP-004A Phase 3c: TruncLinear (GPy trunclinear.py). K = sum_q v_q max(0, (x_q - d_q)(x'_q - d_q)).
static void testTruncLinearKernels()
{
  // Non-ARD, d = 2: a single variance and a single delta shared by both dimensions.
  {
    CTruncLinearKern k(2, false);
    setWandKappa(k, {0.8, 0.3});  // variance, delta
    checkTrue("trunclinear non-ARD numParams", k.getNumParams() == 2);
    checkNear("trunclinear getVariance", k.getVariance(), 0.8, 1e-14);
    const CMatrix X = inputs(7, 2, 0.4), X2 = inputs(5, 2, 1.1);
    const vector<double> vq = {0.8, 0.8}, dq = {0.3, 0.3};
    PairFn ref = [vq, dq](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
      double s = 0.0;
      for(unsigned int q = 0; q < 2; q++)
      {
        const double p = (A.getVal(i, q) - dq[q]) * (B.getVal(j, q) - dq[q]);
        if(p > 0.0) s += vq[q] * p;
      }
      return s;
    };
    checkAgainstReference("trunclinear non-ARD", k, X, X2, ref);
    fdCheckParams("trunclinear non-ARD cross", k, X, X2);
    fdCheckParamsSelf("trunclinear non-ARD", k, X);
    fdCheckInputGrads("trunclinear non-ARD", k, X, X2);
    checkStreamAndClone("trunclinear non-ARD", k, "trunclinear", X);
  }
  // ARD, d = 2: variances then deltas, one of each per dimension.
  {
    CTruncLinearKern k(2, true);
    setWandKappa(k, {0.8, 1.5, 0.3, -0.2});
    checkTrue("trunclinear ARD numParams", k.getNumParams() == 4);
    const CMatrix X = inputs(7, 2, 2.4), X2 = inputs(5, 2, 0.7);
    const vector<double> vq = {0.8, 1.5}, dq = {0.3, -0.2};
    PairFn ref = [vq, dq](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
      double s = 0.0;
      for(unsigned int q = 0; q < 2; q++)
      {
        const double p = (A.getVal(i, q) - dq[q]) * (B.getVal(j, q) - dq[q]);
        if(p > 0.0) s += vq[q] * p;
      }
      return s;
    };
    checkAgainstReference("trunclinear ARD", k, X, X2, ref);
    fdCheckParams("trunclinear ARD cross", k, X, X2);
    fdCheckParamsSelf("trunclinear ARD", k, X);
    fdCheckInputGrads("trunclinear ARD", k, X, X2);
    checkStreamAndClone("trunclinear ARD", k, "trunclinear", X);
  }
  // Active dimensions: ARD on columns {0, 2} of 3-column inputs.
  {
    CTruncLinearKern k(2, true);
    k.setActiveDims({0, 2});
    setWandKappa(k, {0.6, 1.2, -0.1, 0.4});
    const CMatrix X = inputs(6, 3, 0.9), X2 = inputs(4, 3, 1.8);
    const vector<double> vq = {0.6, 1.2}, dq = {-0.1, 0.4};
    const vector<unsigned int> cols = {0, 2};
    PairFn ref = [vq, dq, cols](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
      double s = 0.0;
      for(unsigned int q = 0; q < 2; q++)
      {
        const double p = (A.getVal(i, cols[q]) - dq[q]) * (B.getVal(j, cols[q]) - dq[q]);
        if(p > 0.0) s += vq[q] * p;
      }
      return s;
    };
    checkAgainstReference("trunclinear active", k, X, X2, ref);
    fdCheckParams("trunclinear active cross", k, X, X2);
    fdCheckInputGrads("trunclinear active", k, X, X2);
  }
  // Setters enforce the parameter count, and the parameter names are exposed for the CIP-0014 paths.
  {
    CTruncLinearKern k(2, true);
    bool threw = false;
    try { k.setVariances({1.0}); } catch(...) { threw = true; }
    checkTrue("trunclinear ARD setVariances wrong size throws", threw);
    threw = false;
    try { k.setDelta({1.0, 2.0, 3.0}); } catch(...) { threw = true; }
    checkTrue("trunclinear ARD setDelta wrong size throws", threw);
    checkTrue("trunclinear param names", k.getParamName(0) == "variances" && k.getParamName(2) == "delta");
  }
}

// CIP-004A Phase 3c: TruncLinear_inf (GPy trunclinear.py) with a fixed interval [l, u].
//   g(a, b) = |a - b|^3 / 6 + a b (u - l) - (a + b)(u^2 - l^2) / 2 + (u^3 - l^3) / 3,   K = sum_q v_q g(x_q, x'_q).
static void testTruncLinearInfKernels()
{
  const double lo = -0.8, hi = 1.3;
  auto g = [lo, hi](double a, double b) {
    const double d = std::fabs(a - b);
    return d * d * d / 6.0 + a * b * (hi - lo) - (a + b) * (hi * hi - lo * lo) / 2.0 + (hi * hi * hi - lo * lo * lo) / 3.0;
  };
  // Hand value: g(0, 0) = (hi^3 - lo^3)/3.
  {
    CTruncLinearInfKern k(1, lo, hi, false);
    CMatrix Z(1, 1);
    Z.setVal(0.0, 0, 0);
    checkNear("trunclinear_inf hand value g(0,0)", k.computeElement(Z, 0, Z, 0), (hi * hi * hi - lo * lo * lo) / 3.0, 1e-14);
    checkTrue("trunclinear_inf bounds", k.getLower() == lo && k.getUpper() == hi);
  }
  // Non-ARD, d = 2.
  {
    CTruncLinearInfKern k(2, lo, hi, false);
    setWandKappa(k, {0.9});
    const CMatrix X = inputs(7, 2, 0.5), X2 = inputs(5, 2, 1.3);
    const vector<double> vq = {0.9, 0.9};
    PairFn ref = [vq, g](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
      double s = 0.0;
      for(unsigned int q = 0; q < 2; q++)
        s += vq[q] * g(A.getVal(i, q), B.getVal(j, q));
      return s;
    };
    checkAgainstReference("trunclinear_inf non-ARD", k, X, X2, ref);
    fdCheckParams("trunclinear_inf non-ARD cross", k, X, X2);
    fdCheckParamsSelf("trunclinear_inf non-ARD", k, X);
    fdCheckInputGrads("trunclinear_inf non-ARD", k, X, X2);
    checkStreamAndClone("trunclinear_inf non-ARD", k, "trunclinearinf", X);
  }
  // ARD, d = 2, and an active dimension selection on 3-column inputs.
  {
    CTruncLinearInfKern k(2, lo, hi, true);
    k.setActiveDims({1, 2});
    setWandKappa(k, {0.5, 2.0});
    const CMatrix X = inputs(6, 3, 0.2), X2 = inputs(4, 3, 1.4);
    const vector<double> vq = {0.5, 2.0};
    const vector<unsigned int> cols = {1, 2};
    PairFn ref = [vq, cols, g](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
      double s = 0.0;
      for(unsigned int q = 0; q < 2; q++)
        s += vq[q] * g(A.getVal(i, cols[q]), B.getVal(j, cols[q]));
      return s;
    };
    checkAgainstReference("trunclinear_inf ARD active", k, X, X2, ref);
    fdCheckParams("trunclinear_inf ARD active cross", k, X, X2);
    fdCheckInputGrads("trunclinear_inf ARD active", k, X, X2);
    checkStreamAndClone("trunclinear_inf ARD active", k, "trunclinearinf", X);
  }
  // Guards: the interval must be non-empty and the input dimension positive.
  {
    bool threw = false;
    try { CTruncLinearInfKern k(1, 1.0, 1.0, false); } catch(...) { threw = true; }
    checkTrue("trunclinear_inf empty interval throws", threw);
    threw = false;
    try { CTruncLinearInfKern k(0, lo, hi, false); } catch(...) { threw = true; }
    checkTrue("trunclinear_inf inputDim 0 throws", threw);
  }
}

// CIP-004A Phase 3d: the GPy BasisFuncKernel family (basis_funcs.py), one input dimension.
// Each test gives the reference basis phi(x) and the variance vector per basis function.
typedef function<vector<double>(double)> PhiFn;

static PairFn basisPairRef(const vector<double>& vq, const PhiFn& phi, unsigned int col)
{
  return [vq, phi, col](const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j) {
    const vector<double> fa = phi(A.getVal(i, col)), fb = phi(B.getVal(j, col));
    double s = 0.0;
    for(unsigned int q = 0; q < vq.size(); q++)
      s += vq[q] * fa[q] * fb[q];
    return s;
  };
}

static void testBasisKernels()
{
  // Polynomial, degree 2: phi = (1, x, x^2). ARD on (GPy default) and off.
  {
    CPolyBasisFuncKern k(1, 2, true);
    setWandKappa(k, {0.6, 1.1, 0.4});
    checkTrue("polybasis ARD numParams", k.getNumParams() == 3);
    const CMatrix X = inputs(7, 1, 0.3), X2 = inputs(5, 1, 1.5);
    PhiFn phi = [](double x) { return vector<double>{1.0, x, x * x}; };
    checkAgainstReference("polybasis ARD", k, X, X2, basisPairRef({0.6, 1.1, 0.4}, phi, 0));
    fdCheckParams("polybasis ARD cross", k, X, X2);
    fdCheckParamsSelf("polybasis ARD", k, X);
    fdCheckInputGrads("polybasis ARD", k, X, X2);
    checkStreamAndClone("polybasis ARD", k, "polybasis", X);
  }
  {
    CPolyBasisFuncKern k(1, 2, false);
    setWandKappa(k, {0.7});
    checkTrue("polybasis non-ARD numParams", k.getNumParams() == 1);
    const CMatrix X = inputs(7, 1, 0.3), X2 = inputs(5, 1, 1.5);
    PhiFn phi = [](double x) { return vector<double>{1.0, x, x * x}; };
    checkAgainstReference("polybasis non-ARD", k, X, X2, basisPairRef({0.7, 0.7, 0.7}, phi, 0));
    fdCheckParams("polybasis non-ARD cross", k, X, X2);
    fdCheckInputGrads("polybasis non-ARD", k, X, X2);
  }
  // Linear slope: phi_q = clamp(x, s_q, t_q) - (s_q + t_q)/2 with two segments. Non-ARD.
  {
    const vector<double> s0 = {-1.0, 0.2}, s1 = {0.5, 1.4};
    CLinearSlopeBasisFuncKern k(1, s0, s1, false);
    setWandKappa(k, {0.9});
    checkTrue("linslopebasis getStart/getStop", k.getStart() == s0 && k.getStop() == s1);
    const CMatrix X = inputs(7, 1, 0.6), X2 = inputs(5, 1, 1.0);
    PhiFn phi = [s0, s1](double x) {
      vector<double> f(2);
      for(unsigned int q = 0; q < 2; q++)
        f[q] = std::min(std::max(x, s0[q]), s1[q]) - (s0[q] + s1[q]) / 2.0;
      return f;
    };
    checkAgainstReference("linslopebasis non-ARD", k, X, X2, basisPairRef({0.9, 0.9}, phi, 0));
    fdCheckParams("linslopebasis non-ARD cross", k, X, X2);
    fdCheckParamsSelf("linslopebasis non-ARD", k, X);
    fdCheckInputGrads("linslopebasis non-ARD", k, X, X2);
    checkStreamAndClone("linslopebasis non-ARD", k, "linslopebasis", X);
  }
  // Domain indicator: phi_q = 1 when s_q < x < t_q. The input gradient is zero away from the edges.
  {
    const vector<double> s0 = {-1.0, 0.2}, s1 = {0.5, 1.4};
    CDomainKern k(1, s0, s1, true);
    setWandKappa(k, {0.5, 1.7});
    const CMatrix X = inputs(7, 1, 0.9), X2 = inputs(5, 1, 0.1);
    PhiFn phi = [s0, s1](double x) {
      vector<double> f(2);
      for(unsigned int q = 0; q < 2; q++)
        f[q] = (s0[q] < x && x < s1[q]) ? 1.0 : 0.0;
      return f;
    };
    checkAgainstReference("domain ARD", k, X, X2, basisPairRef({0.5, 1.7}, phi, 0));
    fdCheckParams("domain ARD cross", k, X, X2);
    fdCheckParamsSelf("domain ARD", k, X);
    fdCheckInputGrads("domain ARD", k, X, X2);
    checkStreamAndClone("domain ARD", k, "domain", X);
  }
  // Change point: phi_q = -1 when c_q > x, else +1. Derivative zero.
  {
    const vector<double> cp = {-0.5, 0.7, 0.1};
    CChangePointBasisFuncKern k(1, cp, false);
    setWandKappa(k, {1.3});
    const CMatrix X = inputs(7, 1, 1.2), X2 = inputs(5, 1, 0.4);
    PhiFn phi = [cp](double x) {
      vector<double> f(cp.size());
      for(unsigned int q = 0; q < cp.size(); q++)
        f[q] = (cp[q] > x) ? -1.0 : 1.0;
      return f;
    };
    checkAgainstReference("changepoint non-ARD", k, X, X2, basisPairRef({1.3, 1.3, 1.3}, phi, 0));
    fdCheckParams("changepoint non-ARD cross", k, X, X2);
    fdCheckInputGrads("changepoint non-ARD", k, X, X2);
    checkStreamAndClone("changepoint non-ARD", k, "changepointbasis", X);
  }
  // Logistic with ARD variances and per-centre slopes (the GPy default for ARD_slope).
  {
    const vector<double> c = {-0.5, 0.8};
    CLogisticBasisFuncKern k(1, c, true, true);
    setWandKappa(k, {0.9, 1.2, 1.4, 0.6});  // variances, then slopes
    checkTrue("logisticbasis ARD numParams", k.getNumParams() == 4);
    const CMatrix X = inputs(7, 1, 0.7), X2 = inputs(5, 1, 1.9);
    PhiFn phi = [c](double x) {
      const vector<double> s = {1.4, 0.6};
      vector<double> f(2);
      for(unsigned int q = 0; q < 2; q++)
        f[q] = 1.0 / (1.0 + std::exp(-s[q] * (x - c[q])));
      return f;
    };
    checkAgainstReference("logisticbasis ARD", k, X, X2, basisPairRef({0.9, 1.2}, phi, 0));
    fdCheckParams("logisticbasis ARD cross", k, X, X2);
    fdCheckParamsSelf("logisticbasis ARD", k, X);
    fdCheckInputGrads("logisticbasis ARD", k, X, X2);
    checkStreamAndClone("logisticbasis ARD", k, "logisticbasis", X);
  }
  // Logistic with a shared variance and a shared slope: one slope parameter drives every basis function.
  {
    const vector<double> c = {-0.5, 0.8};
    CLogisticBasisFuncKern k(1, c, false, false);
    setWandKappa(k, {0.9, 1.1});  // variance, slope
    checkTrue("logisticbasis shared numParams", k.getNumParams() == 2);
    const CMatrix X = inputs(7, 1, 0.2), X2 = inputs(5, 1, 1.1);
    PhiFn phi = [c](double x) {
      vector<double> f(2);
      for(unsigned int q = 0; q < 2; q++)
        f[q] = 1.0 / (1.0 + std::exp(-1.1 * (x - c[q])));
      return f;
    };
    checkAgainstReference("logisticbasis shared", k, X, X2, basisPairRef({0.9, 0.9}, phi, 0));
    fdCheckParams("logisticbasis shared cross", k, X, X2);
    fdCheckParamsSelf("logisticbasis shared", k, X);
    fdCheckInputGrads("logisticbasis shared", k, X, X2);
    checkStreamAndClone("logisticbasis shared", k, "logisticbasis", X);
  }
  // Active dimension for a basis kernel: the polynomial acts on column 2 of 3-column inputs.
  {
    CPolyBasisFuncKern k(1, 1, false);
    k.setActiveDims({2});
    setWandKappa(k, {0.8});
    const CMatrix X = inputs(6, 3, 0.5), X2 = inputs(4, 3, 1.2);
    PhiFn phi = [](double x) { return vector<double>{1.0, x}; };
    PairFn ref = basisPairRef({0.8, 0.8}, phi, 2);
    checkAgainstReference("polybasis active", k, X, X2, ref);
    fdCheckParams("polybasis active cross", k, X, X2);
    fdCheckInputGrads("polybasis active", k, X, X2);
  }
  // Guards.
  {
    bool threw = false;
    try { CPolyBasisFuncKern k(2, 2, false); } catch(...) { threw = true; }
    checkTrue("polybasis inputDim 2 throws", threw);
    threw = false;
    try { CLinearSlopeBasisFuncKern k(1, {}, {}, false); } catch(...) { threw = true; }
    checkTrue("linslopebasis empty segments throw", threw);
    threw = false;
    try { CChangePointBasisFuncKern k(1, {}, false); } catch(...) { threw = true; }
    checkTrue("changepointbasis empty changepoints throw", threw);
    threw = false;
    try { CLogisticBasisFuncKern k(1, {-0.5, 0.8}, true, false); } catch(...) { threw = true; }
    checkTrue("logisticbasis ARD without ARD_slope throws", threw);
    CPolyBasisFuncKern kp(1, 2, true);
    threw = false;
    try { kp.setVariances({1.0}); } catch(...) { threw = true; }
    checkTrue("polybasis setVariances wrong size throws", threw);
    CLogisticBasisFuncKern kl(1, {-0.5, 0.8}, true, true);
    threw = false;
    try { kl.setSlopes({1.0}); } catch(...) { threw = true; }
    checkTrue("logisticbasis setSlopes wrong size throws", threw);
  }
}

int main()
{
  testValues();
  testParameterGradients();
  testInputGradients();
  testActiveDims();
  testStreamAndCopy();
  testGuards();
  testSplineValues();
  testSplineGradients();
  testSplineActiveDims();
  testSplineStreamAndCopy();
  testSplineGuards();
  testTruncLinearKernels();
  testTruncLinearInfKernels();
  testBasisKernels();

  if(nFail > 0)
  {
    cerr << nFail << " test check(s) failed." << endl;
    return 1;
  }
  cout << "testGpyPhase3Kern: all checks passed." << endl;
  return 0;
}
