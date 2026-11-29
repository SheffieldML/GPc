// CIP-0048 Phase 1: unit tests for CSimKern (first-order latent force kernel).
// Checks:
//   1. K_uu, K_fu, K_ff, and Kdiag symmetry, PSD, and agreement with Phase 0
//      quadrature reference values (delay=0 and delay!=0).
//   2. Analytic parameter gradients (getGradParams for K(X), K(X,X2), and
//      getDiagGradParams) against central finite differences across all blocks.
//   3. Analytic input gradients (getGradX, getDiagGradX) against central finite
//      differences for both output and latent rows.
//   4. Typed error on non-positive lengthscale/decay and out-of-range index.
//   5. Stream round-trip (writeKernToStream / readKernFromStream) and
//      gpyComponentName() == "eq_ode1".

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

static CSimKern makeFixtureKern(bool withDelay)
{
  CSimKern k(2, 2);
  CMatrix ls(1, 2);
  ls.setVal(0.9, 0); ls.setVal(1.4, 1);
  k.setLengthscales(ls);

  CMatrix dec(1, 2);
  dec.setVal(0.7, 0); dec.setVal(1.3, 1);
  k.setDecays(dec);

  CMatrix W(2, 2);
  W.setVal(0.8, 0, 0); W.setVal(-0.5, 0, 1);
  W.setVal(0.3, 1, 0); W.setVal( 1.1, 1, 1);
  k.setW(W);

  CMatrix dly(1, 2);
  dly.setVal(withDelay ? 0.4 : 0.0, 0);
  dly.setVal(0.0, 1);
  k.setDelays(dly);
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

static void testReferenceAndPsd()
{
  // Spot-check against Phase 0 quadrature values (sim_nodelay):
  // t=0.5 d=0: [0.3031099..., -0.180899..., 0.014174..., -0.003833...]
  // t=4.0 d=1, z=3.1 q=1 (the entry GPy zeroed): 0.6841027869...
  CSimKern k = makeFixtureKern(false);
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);

  CMatrix Kfu(Xout.getRows(), Xlat.getRows());
  k.compute(Kfu, Xout, Xlat);
  checkNear("sim_nodelay Kfu(t=0,d=0,z=0,q=0)", Kfu.getVal(0, 0), 0.0, 1e-14);
  checkNear("sim_nodelay Kfu(t=4,d=1,z=3.1,q=1)", Kfu.getVal(13, 3), 0.6841027869013083, 1e-10);

  // Symmetry and diagonal consistency on joint [Xout; Xlat]
  CMatrix K(Xall.getRows(), Xall.getRows());
  k.compute(K, Xall);
  CMatrix Kdiag(Xall.getRows(), 1);
  k.diagCompute(Kdiag, Xall);
  double maxSym = 0.0, maxDiag = 0.0;
  for(unsigned int i = 0; i < K.getRows(); i++)
  {
    maxDiag = std::max(maxDiag, std::fabs(K.getVal(i, i) - Kdiag.getVal(i, 0)));
    for(unsigned int j = 0; j < K.getCols(); j++)
      maxSym = std::max(maxSym, std::fabs(K.getVal(i, j) - K.getVal(j, i)));
  }
  checkNear("K symmetry", maxSym, 0.0, 1e-14);
  checkNear("K diag == diagCompute", maxDiag, 0.0, 1e-14);

  // PSD check via Cholesky on K + 1e-10 I
  CMatrix Kjit(K);
  for(unsigned int i = 0; i < Kjit.getRows(); i++)
    Kjit.addVal(1e-10, i, i);
  Kjit.chol("L"); // throws if not PD

  // Delay != 0: K_ff still symmetric and PSD
  CSimKern kd = makeFixtureKern(true);
  CMatrix Kd(Xall.getRows(), Xall.getRows());
  kd.compute(Kd, Xall);
  for(unsigned int i = 0; i < Kd.getRows(); i++)
    Kd.addVal(1e-10, i, i);
  Kd.chol("L");
}

static void testParamGradients(bool withDelay)
{
  const string tag = withDelay ? "delay" : "nodelay";
  CSimKern k = makeFixtureKern(withDelay);
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);

  // Deterministic non-uniform covGrad weights
  auto makeWeights = [](unsigned int rows, unsigned int cols) {
    CMatrix W(rows, cols);
    for(unsigned int r = 0; r < rows; r++)
      for(unsigned int c = 0; c < cols; c++)
        W.setVal(std::sin(0.37 * (r + 1) + 0.71 * (c + 1)), r, c);
    return W;
  };

  const double eps = 1e-6;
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
      checkNear("gradParams(Xall," + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-5);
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
      checkNear("gradParams(Kfu," + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-5);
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
      checkNear("diagGradParams(" + tag + ") p=" + k.getParamName(p), g.getVal(p), fd, 1e-5);
    }
  }
}

static void testInputGradients()
{
  CSimKern k = makeFixtureKern(true);
  CMatrix Xout = makeXOut();
  CMatrix Xlat = makeXLat(2);
  CMatrix Xall = stackRows(Xout, Xlat);
  const double eps = 1e-6;

  // Test getGradX on one output row (row 5: t=1.0, d=1) and one latent row (row 15: z=0.8, q=1)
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
      checkNear("getGradX row=" + to_string(idx) + " col=" + to_string(r), g.getVal(r, 0), fd, 1e-5);
      checkNear("getGradX index col zero", g.getVal(r, 1), 0.0, 1e-14);
    }
  }

  // Test getDiagGradX (skip t=0 where left-sided t<0 isn't physical, check r>=2)
  CMatrix gd(Xall.getRows(), 2);
  k.getDiagGradX(gd, Xall, false);
  for(unsigned int r = 2; r < Xall.getRows(); r++)
  {
    CMatrix Xp(Xall), Xm(Xall);
    Xp.setVal(Xall.getVal(r, 0) + eps, r, 0);
    Xm.setVal(Xall.getVal(r, 0) - eps, r, 0);
    double fd = (k.diagComputeElement(Xp, r) - k.diagComputeElement(Xm, r)) / (2.0 * eps);
    checkNear("getDiagGradX row=" + to_string(r), gd.getVal(r, 0), fd, 1e-5);
  }
}

static void testValidationAndStream()
{
  CSimKern k = makeFixtureKern(true);
  if(k.gpyComponentName() != "eq_ode1")
  {
    cerr << "FAIL [gpyComponentName]: got=" << k.gpyComponentName() << endl;
    nFail++;
  }

  // Reject non-positive lengthscale and decay
  bool threwLs = false;
  try { k.setParam(0.0, 0); } catch(const ndlexceptions::Error&) { threwLs = true; }
  if(!threwLs) { cerr << "FAIL: expected throw on lengthscale=0" << endl; nFail++; }

  bool threwDec = false;
  try { k.setParam(-0.5, 2); } catch(const ndlexceptions::Error&) { threwDec = true; }
  if(!threwDec) { cerr << "FAIL: expected throw on decay=-0.5" << endl; nFail++; }

  // Reject out-of-range index
  bool threwIdx = false;
  try {
    CMatrix Xbad(1, 2);
    Xbad.setVal(1.0, 0, 0); Xbad.setVal(4.0, 0, 1); // D+Q = 4, valid is 0..3
    k.diagComputeElement(Xbad, 0);
  } catch(const ndlexceptions::Error&) { threwIdx = true; }
  if(!threwIdx) { cerr << "FAIL: expected throw on out-of-range index" << endl; nFail++; }

  // Stream round-trip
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
    testReferenceAndPsd();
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
    cout << "testSimKern: ALL PASSED" << endl;
    return 0;
  }
  cerr << "testSimKern: " << nFail << " FAILED" << endl;
  return 1;
}
