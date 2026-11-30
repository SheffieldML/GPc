// CIP-004A Phase 4: unit tests for Symmetric (4a), GridRBF (4b), SplitKern (4c), DEtime (4d).
//
// Each kernel is checked against an independent formula, central finite differences for
// parameter gradients (cross and self) and input gradients (getGradX, getDiagGradX), stream
// and clone round-trips, and validation guards.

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

static CMatrix inputs(unsigned int n, unsigned int d, double phase)
{
  CMatrix X(n, d);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < d; j++)
      X.setVal(2.4 * (((i * 7 + j * 3 + 1) % 11) / 10.0 - 0.5) + 0.25 * std::sin(phase + i + 2.0 * j), i, j);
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

static void fdCheckParams(const string& label, CKern& k, const CMatrix& X, const CMatrix& X2)
{
  const unsigned int n = X.getRows(), m = X2.getRows();
  const CMatrix cov = weights(n, m);
  const double eps = 1e-6;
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
    const double analytic = k.getGradParam(p, X, X2, cov);
    checkNear(label + " dK/dtheta_" + to_string(p), analytic, fd, 1e-6 * (1.0 + std::fabs(fd)));
  }
}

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

// ---------------------------------------------------------------------------
// Phase 4a: CSymmetricKern
// ---------------------------------------------------------------------------
static void testSymmetric()
{
  const CMatrix X = inputs(5, 2, 0.3), X2 = inputs(4, 2, 1.1);
  // Reflection across x_0 = 0
  CMatrix Refl(2, 2);
  Refl.setVal(-1.0, 0, 0); Refl.setVal(0.0, 0, 1);
  Refl.setVal(0.0, 1, 0);  Refl.setVal(1.0, 1, 1);

  // Non-symmetric 90-degree rotation (A != A^T)
  CMatrix Rot(2, 2);
  Rot.setVal(0.0, 0, 0); Rot.setVal(-1.0, 0, 1);
  Rot.setVal(1.0, 1, 0); Rot.setVal(0.0, 1, 1);

  CRbfKern base(2);
  base.setInverseWidth(1.5);
  base.setVariance(1.3);

  for(int odd = 0; odd <= 1; odd++)
  {
    const string tag = odd ? "symmetric odd refl" : "symmetric even refl";
    CSymmetricKern k(base, Refl, odd != 0);
    checkTrue(tag + " type", k.getType() == "symmetric");
    checkTrue(tag + " numParams", k.getNumParams() == base.getNumParams());
    fdCheckParams(tag + " cross", k, X, X2);
    fdCheckParamsSelf(tag, k, X);
    fdCheckInputGrads(tag, k, X, X2);

    // Check diagComputeElement matches K(X,X) diagonal
    CMatrix Kself(5, 5);
    k.compute(Kself, X);
    for(unsigned int i = 0; i < 5; i++)
      checkNear(tag + " diag " + to_string(i), k.diagComputeElement(X, i), Kself.getVal(i, i), 1e-12);

    // Stream round-trip and clone
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> k2(readKernFromStream(ss));
    checkTrue(tag + " stream type", k2->getType() == "symmetric");
    CMatrix K2(5, 5);
    k2->compute(K2, X);
    checkNear(tag + " stream K", maxAbsDiff(Kself, K2), 0.0, 1e-12);

    unique_ptr<CKern> kc(k.clone());
    CMatrix Kc(5, 5);
    kc->compute(Kc, X);
    checkNear(tag + " clone K", maxAbsDiff(Kself, Kc), 0.0, 1e-12);
  }

  // Non-symmetric transform: verifies A^T in getGradX and getDiagGradX
  {
    CSymmetricKern k(base, Rot, false);
    fdCheckParams("symmetric rot cross", k, X, X2);
    fdCheckInputGrads("symmetric rot", k, X, X2);
  }

  // Guards
  {
    bool threw = false;
    try { CSymmetricKern k(base, CMatrix(2, 3), false); } catch(...) { threw = true; }
    checkTrue("symmetric non-square transform throws", threw);
  }
}

// ---------------------------------------------------------------------------
// Phase 4b: CGridRbfKern
// ---------------------------------------------------------------------------
static void testGridRbf()
{
  const CMatrix X = inputs(6, 2, 0.4), X2 = inputs(4, 2, 1.5);
  // Non-ARD with originalDimensions = 3
  {
    CGridRbfKern k(2, 3, false);
    k.setVariance(2.1);
    k.setLengthscales({1.3});
    checkTrue("gridrbf non-ARD numParams", k.getNumParams() == 2);
    checkNear("gridrbf diag", k.diagComputeElement(X, 0), std::pow(2.1, 1.0 / 3.0), 1e-14);
    fdCheckParams("gridrbf non-ARD cross", k, X, X2);
    fdCheckParamsSelf("gridrbf non-ARD", k, X);
    fdCheckInputGrads("gridrbf non-ARD", k, X, X2);

    CMatrix Kself(6, 6);
    k.compute(Kself, X);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> k2(readKernFromStream(ss));
    checkTrue("gridrbf stream type", k2->getType() == "gridrbf");
    CMatrix K2(6, 6);
    k2->compute(K2, X);
    checkNear("gridrbf stream K", maxAbsDiff(Kself, K2), 0.0, 1e-12);
  }
  // ARD with active dims
  {
    CGridRbfKern k(2, 2, true);
    k.setActiveDims({0, 2});
    k.setVariance(1.6);
    k.setLengthscales({0.7, 1.4});
    const CMatrix Xa = inputs(5, 3, 0.6), X2a = inputs(4, 3, 1.8);
    fdCheckParams("gridrbf ARD active cross", k, Xa, X2a);
    fdCheckInputGrads("gridrbf ARD active", k, Xa, X2a);
  }
}

// ---------------------------------------------------------------------------
// Phase 4c: CSplitKern
// ---------------------------------------------------------------------------
static void testSplitKern()
{
  // 1D time + 1 branch index column (index_dim = -1)
  CMatrix X(6, 2), X2(4, 2);
  const double t1[6] = {0.1, 0.4, 0.8, 0.2, 0.6, 1.1};
  const double b1[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  for(unsigned int i = 0; i < 6; i++) { X.setVal(t1[i], i, 0); X.setVal(b1[i], i, 1); }
  const double t2[4] = {0.15, 0.9, 0.35, 1.2};
  const double b2[4] = {0.0, 0.0, 1.0, 1.0};
  for(unsigned int i = 0; i < 4; i++) { X2.setVal(t2[i], i, 0); X2.setVal(b2[i], i, 1); }

  CMatrix Xp(1, 1);
  Xp.setVal(0.5, 0, 0);

  CRbfKern base(1);
  base.setInverseWidth(1.8);
  base.setVariance(1.2);

  CSplitKern k(base, Xp, -1);
  checkTrue("split type", k.getType() == "split");
  checkTrue("split numParams", k.getNumParams() == base.getNumParams());
  fdCheckParams("split cross", k, X, X2);
  fdCheckParamsSelf("split", k, X);

  // Input gradients only on the continuous column (dim 0); branch index (dim 1) is discrete.
  {
    const double eps = 1e-6;
    CMatrix gX(X2.getRows(), 2);
    k.getGradX(gX, X, 1, X2);
    CMatrix Xp1(X), Xm1(X);
    Xp1.setVal(X.getVal(1, 0) + eps, 1, 0);
    Xm1.setVal(X.getVal(1, 0) - eps, 1, 0);
    CMatrix Kp(6, 4), Km(6, 4);
    k.compute(Kp, Xp1, X2);
    k.compute(Km, Xm1, X2);
    for(unsigned int j = 0; j < 4; j++)
    {
      const double fd = (Kp.getVal(1, j) - Km.getVal(1, j)) / (2.0 * eps);
      checkNear("split getGradX j=" + to_string(j), gX.getVal(j, 0), fd, 1e-6 * (1.0 + std::fabs(fd)));
      checkNear("split getGradX index col zero", gX.getVal(j, 1), 0.0, 1e-14);
    }
  }

  // Stream round-trip and clone
  CMatrix Kself(6, 6);
  k.compute(Kself, X);
  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("split stream type", k2->getType() == "split");
  CMatrix K2(6, 6);
  k2->compute(K2, X);
  checkNear("split stream K", maxAbsDiff(Kself, K2), 0.0, 1e-12);
}

// ---------------------------------------------------------------------------
// Phase 4d: CDeTimeKern
// ---------------------------------------------------------------------------
static void testDeTimeKern()
{
  CMatrix X(8, 2);
  const double t[8] = {0.0, 0.25, 0.6, 1.0, 0.0, 0.25, 0.6, 1.0};
  const double b[8] = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};
  for(unsigned int i = 0; i < 8; i++) { X.setVal(t[i], i, 0); X.setVal(b[i], i, 1); }

  CMatrix Xp(1, 1);
  Xp.setVal(0.4, 0, 0);

  CRbfKern base(1);
  base.setInverseWidth(1.4);
  base.setVariance(0.9);

  CDeTimeKern k(base, 2, Xp, -1);
  checkTrue("detime type", k.getType() == "detime");
  checkTrue("detime idxP", k.getIdxP() == 2);
  fdCheckParamsSelf("detime", k, X);

  CMatrix Kself(8, 8);
  k.compute(Kself, X);
  for(unsigned int i = 0; i < 8; i++)
    checkNear("detime diag " + to_string(i), k.diagComputeElement(X, i), Kself.getVal(i, i), 1e-12);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("detime stream type", k2->getType() == "detime");
  CMatrix K2(8, 8);
  k2->compute(K2, X);
  checkNear("detime stream K", maxAbsDiff(Kself, K2), 0.0, 1e-12);
}

int main()
{
  testSymmetric();
  testGridRbf();
  testSplitKern();
  testDeTimeKern();

  if(nFail > 0)
  {
    cerr << nFail << " test check(s) failed." << endl;
    return 1;
  }
  cout << "testGpyPhase4Kern: all checks passed." << endl;
  return 0;
}
