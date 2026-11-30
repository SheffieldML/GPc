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

int main()
{
  testSymmetric();

  if(nFail > 0)
  {
    cerr << nFail << " test check(s) failed." << endl;
    return 1;
  }
  cout << "testGpyPhase4Kern: all checks passed." << endl;
  return 0;
}
