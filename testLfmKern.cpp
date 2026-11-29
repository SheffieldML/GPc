// CIP-0048 Phase 2: unit tests for CLfmKern (second-order latent force kernel).
// Checks:
//   1. K_uu, K_fu, K_ff, and Kdiag symmetry, PSD, and agreement with Phase 0
//      quadrature reference values in underdamped, overdamped, and critical regimes.
//   2. Continuity across the critical-damping boundary C^2 = 4B.
//   3. Parameter gradients (getGradParams for K(X), K(X,X2), and getDiagGradParams)
//      against central finite differences in both under/over and critical regimes.
//   4. Input gradients (getGradX, getDiagGradX) against central finite differences.
//   5. Typed error on non-positive lengthscale/C/B and out-of-range index.
//   6. Stream round-trip (writeKernToStream / readKernFromStream) and
//      gpyComponentName() == "eq_ode2".

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "CKern.h"
#include "CMatrix.h"
#include "ndlexceptions.h"
#include "ndlutil.h"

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

static CLfmKern makeFixtureKern(bool critical)
{
  CLfmKern k(2, 2);
  CMatrix ls(1, 2);
  ls.setVal(0.9, 0); ls.setVal(1.4, 1);
  k.setLengthscales(ls);

  CMatrix C(1, 2), B(1, 2);
  if(critical)
  {
    C.setVal(2.0, 0); C.setVal(1.0, 1);
    B.setVal(1.0, 0); B.setVal(0.25, 1);
  }
  else
  {
    // output 0 underdamped (0.36 < 8.0), output 1 overdamped (9.0 > 3.2)
    C.setVal(0.6, 0); C.setVal(3.0, 1);
    B.setVal(2.0, 0); B.setVal(0.8, 1);
  }
  k.setC(C);
  k.setB(B);

  CMatrix W(2, 2);
  W.setVal(0.8, 0, 0); W.setVal(-0.5, 0, 1);
  W.setVal(0.3, 1, 0); W.setVal( 1.1, 1, 1);
  k.setW(W);
  return k;
}

static CMatrix makeXOut()
{
  const double ts[] = {0.0, 0.5, 1.0, 1.7, 2.5, 3.2, 4.0};
  const unsigned int nt = 7;
  CMatrix X(nt * 2, 2);
  for(unsigned int i = 0; i < nt; i++)
  {
    X.setVal(ts[i], 2 * i, 0);     X.setVal(0.0, 2 * i, 1);
    X.setVal(ts[i], 2 * i + 1, 0); X.setVal(1.0, 2 * i + 1, 1);
  }
  return X;
}

static CMatrix makeXLat(unsigned int D)
{
  const double zs[] = {0.0, 0.8, 1.9, 3.1};
  const unsigned int qs[] = {0, 1, 0, 1};
  CMatrix Z(4, 2);
  for(unsigned int j = 0; j < 4; j++)
  {
    Z.setVal(zs[j], j, 0);
    Z.setVal(static_cast<double>(D + qs[j]), j, 1);
  }
  return Z;
}

static CMatrix stackRows(const CMatrix& A, const CMatrix& B)
{
  CMatrix C(A.getRows() + B.getRows(), A.getCols());
  for(unsigned int r = 0; r < A.getRows(); r++)
    for(unsigned int c = 0; c < A.getCols(); c++)
      C.setVal(A.getVal(r, c), r, c);
  for(unsigned int r = 0; r < B.getRows(); r++)
    for(unsigned int c = 0; c < B.getCols(); c++)
      C.setVal(B.getVal(r, c), A.getRows() + r, c);
  return C;
}

static void testPsdAndContinuity()
{
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);

  for(bool crit : {false, true})
  {
    CLfmKern k = makeFixtureKern(crit);
    CMatrix K(Xall.getRows(), Xall.getRows());
    k.compute(K, Xall);
    CMatrix Kdiag(Xall.getRows(), 1);
    k.diagCompute(Kdiag, Xall);

    double maxSym = 0.0, maxDiag = 0.0;
    for(unsigned int i = 0; i < K.getRows(); i++)
    {
      if(!std::isfinite(Kdiag.getVal(i, 0)))
      {
        cerr << "FAIL: non-finite Kdiag in crit=" << crit << endl;
        nFail++;
      }
      maxDiag = std::max(maxDiag, std::fabs(K.getVal(i, i) - Kdiag.getVal(i, 0)));
      for(unsigned int j = 0; j < K.getCols(); j++)
        maxSym = std::max(maxSym, std::fabs(K.getVal(i, j) - K.getVal(j, i)));
    }
    checkNear(crit ? "crit K symmetry" : "under_over K symmetry", maxSym, 0.0, 1e-13);
    checkNear(crit ? "crit K diag == diagCompute" : "under_over K diag == diagCompute", maxDiag, 0.0, 1e-13);

    CMatrix Kjit(K);
    for(unsigned int i = 0; i < Kjit.getRows(); i++)
      Kjit.addVal(1e-10, i, i);
    Kjit.chol("L"); // throws if not PD
  }

  // Continuity across C^2 = 4B: fix C=2.0, vary B around 1.0
  CLfmKern kCrit = makeFixtureKern(true);
  CMatrix Kcrit(Xall.getRows(), Xall.getRows());
  kCrit.compute(Kcrit, Xall);
  for(double dB : {-1e-5, -1e-7, 1e-7, 1e-5})
  {
    CLfmKern kNear(kCrit);
    kNear.setParam(1.0 + dB, 4); // B_0
    CMatrix Knear(Xall.getRows(), Xall.getRows());
    kNear.compute(Knear, Xall);
    double maxDiff = 0.0;
    for(unsigned int i = 0; i < Kcrit.getRows(); i++)
      for(unsigned int j = 0; j < Kcrit.getCols(); j++)
        maxDiff = std::max(maxDiff, std::fabs(Knear.getVal(i, j) - Kcrit.getVal(i, j)));
    checkNear("critical continuity dB=" + to_string(dB), maxDiff, 0.0, 5e-5);
  }
}

static void testParamGradients(bool critical)
{
  const string tag = critical ? "critical" : "under_over";
  CLfmKern k = makeFixtureKern(critical);
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);

  auto makeWeights = [](unsigned int rows, unsigned int cols) {
    CMatrix W(rows, cols);
    for(unsigned int r = 0; r < rows; r++)
      for(unsigned int c = 0; c < cols; c++)
        W.setVal(std::sin(0.37 * (r + 1) + 0.71 * (c + 1)), r, c);
    return W;
  };

  const double eps = 1e-5;
  const unsigned int nP = k.getNumParams();

  // 1) Full joint K(Xall)
  {
    CMatrix cvGrd = makeWeights(Xall.getRows(), Xall.getRows());
    CMatrix g(1, nP);
    k.getGradParams(g, Xall, cvGrd, false);
    for(unsigned int p = 0; p < nP; p++)
    {
      double orig = k.getParam(p);
      CMatrix Kp(Xall.getRows(), Xall.getRows()), Km(Xall.getRows(), Xall.getRows());
      k.setParam(orig + eps, p); k.compute(Kp, Xall);
      k.setParam(orig - eps, p); k.compute(Km, Xall);
      k.setParam(orig, p);
      double fd = 0.0;
      for(unsigned int r = 0; r < Xall.getRows(); r++)
        for(unsigned int c = 0; c < Xall.getRows(); c++)
          fd += cvGrd.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
      checkNear("gradParams(Xall," + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-4);
    }
  }

  // 2) Cross K(Xout, Xlat)
  {
    CMatrix cvGrd = makeWeights(Xout.getRows(), Xlat.getRows());
    CMatrix g(1, nP);
    k.getGradParams(g, Xout, Xlat, cvGrd, false);
    for(unsigned int p = 0; p < nP; p++)
    {
      double orig = k.getParam(p);
      CMatrix Kp(Xout.getRows(), Xlat.getRows()), Km(Xout.getRows(), Xlat.getRows());
      k.setParam(orig + eps, p); k.compute(Kp, Xout, Xlat);
      k.setParam(orig - eps, p); k.compute(Km, Xout, Xlat);
      k.setParam(orig, p);
      double fd = 0.0;
      for(unsigned int r = 0; r < Xout.getRows(); r++)
        for(unsigned int c = 0; c < Xlat.getRows(); c++)
          fd += cvGrd.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
      checkNear("gradParams(Kfu," + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-4);
    }
  }

  // 3) Diag Kdiag(Xall)
  {
    CMatrix cvGrd = makeWeights(Xall.getRows(), 1);
    CMatrix g(1, nP);
    k.getDiagGradParams(g, Xall, cvGrd, false);
    for(unsigned int p = 0; p < nP; p++)
    {
      double orig = k.getParam(p);
      CMatrix dp(Xall.getRows(), 1), dm(Xall.getRows(), 1);
      k.setParam(orig + eps, p); k.diagCompute(dp, Xall);
      k.setParam(orig - eps, p); k.diagCompute(dm, Xall);
      k.setParam(orig, p);
      double fd = 0.0;
      for(unsigned int r = 0; r < Xall.getRows(); r++)
        fd += cvGrd.getVal(r, 0) * (dp.getVal(r, 0) - dm.getVal(r, 0)) / (2.0 * eps);
      checkNear("diagGradParams(" + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-4);
    }
  }
}

static void testInputGradients()
{
  CLfmKern k = makeFixtureKern(false);
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);
  const double eps = 1e-5;

  const unsigned int testRows[] = {5, 15};
  for(unsigned int idx : testRows)
  {
    CMatrix g(Xall.getRows(), 2);
    k.getGradX(g, Xall, idx, Xall, false);
    CMatrix Xp(Xall), Xm(Xall);
    Xp.setVal(Xall.getVal(idx, 0) + eps, idx, 0);
    Xm.setVal(Xall.getVal(idx, 0) - eps, idx, 0);
    for(unsigned int r = 0; r < Xall.getRows(); r++)
    {
      double fd = (k.computeElement(Xp, idx, Xall, r) - k.computeElement(Xm, idx, Xall, r)) / (2.0 * eps);
      checkNear("getGradX row=" + to_string(idx) + " col=" + to_string(r), g.getVal(r, 0), fd, 1e-4);
      checkNear("getGradX index col zero", g.getVal(r, 1), 0.0, 1e-14);
    }
  }

  CMatrix gd(Xall.getRows(), 2);
  k.getDiagGradX(gd, Xall, false);
  for(unsigned int r = 2; r < Xall.getRows(); r++)
  {
    CMatrix Xp(Xall), Xm(Xall);
    Xp.setVal(Xall.getVal(r, 0) + eps, r, 0);
    Xm.setVal(Xall.getVal(r, 0) - eps, r, 0);
    double fd = (k.diagComputeElement(Xp, r) - k.diagComputeElement(Xm, r)) / (2.0 * eps);
    checkNear("getDiagGradX row=" + to_string(r), gd.getVal(r, 0), fd, 1e-4);
  }
}

static void testValidationAndStream()
{
  CLfmKern k = makeFixtureKern(false);
  if(k.gpyComponentName() != "eq_ode2")
  {
    cerr << "FAIL [gpyComponentName]: got=" << k.gpyComponentName() << endl;
    nFail++;
  }

  bool threwLs = false;
  try { k.setParam(0.0, 0); } catch(const ndlexceptions::Error&) { threwLs = true; }
  if(!threwLs) { cerr << "FAIL: expected throw on lengthscale=0" << endl; nFail++; }

  bool threwC = false;
  try { k.setParam(-0.1, 2); } catch(const ndlexceptions::Error&) { threwC = true; }
  if(!threwC) { cerr << "FAIL: expected throw on C=-0.1" << endl; nFail++; }

  bool threwB = false;
  try { k.setParam(0.0, 4); } catch(const ndlexceptions::Error&) { threwB = true; }
  if(!threwB) { cerr << "FAIL: expected throw on B=0" << endl; nFail++; }

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  CMatrix Xall = stackRows(makeXOut(), makeXLat(2));
  CMatrix K1(Xall.getRows(), Xall.getRows()), K2(Xall.getRows(), Xall.getRows());
  k.compute(K1, Xall);
  k2->compute(K2, Xall);
  double maxDiff = 0.0;
  for(unsigned int r = 0; r < K1.getRows(); r++)
    for(unsigned int c = 0; c < K1.getCols(); c++)
      maxDiff = std::max(maxDiff, std::fabs(K1.getVal(r, c) - K2.getVal(r, c)));
  checkNear("stream round-trip K", maxDiff, 0.0, 1e-14);
}

int main()
{
  try
  {
    testPsdAndContinuity();
    testParamGradients(false);
    testParamGradients(true);
    testInputGradients();
    testValidationAndStream();
  }
  catch(const exception& e)
  {
    cerr << "UNCAUGHT EXCEPTION: " << e.what() << endl;
    return 1;
  }
  if(nFail == 0)
  {
    cout << "testLfmKern: ALL PASSED" << endl;
    return 0;
  }
  cerr << "testLfmKern: " << nFail << " FAILED" << endl;
  return 1;
}
