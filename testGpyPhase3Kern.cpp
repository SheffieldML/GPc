// CIP-004A Phase 3 (sub-phase 3a): unit tests for LinearFull.
//
// LinearFull (GPy linear.py) has K(X, X2) = X (W W^T + diag(kappa)) X2^T. These tests check
// the reference values against an independent evaluation of that formula, the parameter
// gradients (cross and self covariance) and the input gradients against central finite
// differences, the stream round-trip, and the guards.

#include <algorithm>
#include <cmath>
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

int main()
{
  testValues();
  testParameterGradients();
  testInputGradients();
  testActiveDims();
  testStreamAndCopy();
  testGuards();

  if(nFail > 0)
  {
    cerr << nFail << " test check(s) failed." << endl;
    return 1;
  }
  cout << "testGpyPhase3Kern: all checks passed." << endl;
  return 0;
}
