// CIP-004B Phase 1: exact Markov sde_* matrix formulas vs GPy v1.16.0rc2.
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <limits>

#include "CSde.h"
#include "ndlexceptions.h"

using namespace std;

static int nFail = 0;

static void checkTrue(const string& label, bool cond)
{
  if(!cond)
  {
    cerr << "FAIL [" << label << "]" << endl;
    nFail++;
  }
}

static void checkNear(const string& label, double got, double want, double tol = 1e-12)
{
  double err = std::fabs(got - want);
  if(!(err <= tol) && !(std::isnan(got) && std::isnan(want))
     && !(std::isinf(got) && std::isinf(want) && ((got > 0) == (want > 0))))
  {
    cerr << "FAIL [" << label << "]: got=" << got << " want=" << want
         << " err=" << err << endl;
    nFail++;
  }
}

static void testExp()
{
  CSdeExpKern k(1);
  k.setParam(2.0, 0); // inverseWidth → lengthscale = 0.5
  k.setParam(1.5, 1); // variance
  checkTrue("exp hasSde", k.hasSdeRepresentation());
  CSdeState s;
  k.sdeStateSpace(s);
  checkNear("exp F", s.F.getVal(0, 0), -2.0);
  checkNear("exp Qc", s.Qc.getVal(0, 0), 2.0 * 1.5 / 0.5);
  checkNear("exp Pinf", s.Pinf.getVal(0, 0), 1.5);
  checkNear("exp dF/dw", s.dF[0].getVal(0, 0), -1.0);
  checkNear("exp dQc/dv", s.dQc[1].getVal(0, 0), 2.0 / 0.5);
}

static void testMatern32()
{
  CSdeMatern32Kern k(1);
  const double ell = 2.5;
  const double var = 0.7;
  k.setParam(ell, 0);
  k.setParam(var, 1);
  CSdeState s;
  k.sdeStateSpace(s);
  const double foo = std::sqrt(3.0) / ell;
  checkNear("m32 F00", s.F.getVal(0, 0), 0.0);
  checkNear("m32 F01", s.F.getVal(0, 1), 1.0);
  checkNear("m32 F10", s.F.getVal(1, 0), -(foo * foo));
  checkNear("m32 F11", s.F.getVal(1, 1), -2.0 * foo);
  checkNear("m32 Qc", s.Qc.getVal(0, 0), 12.0 * std::sqrt(3.0) / (ell * ell * ell) * var);
  checkNear("m32 Pinf00", s.Pinf.getVal(0, 0), var);
  checkNear("m32 Pinf11", s.Pinf.getVal(1, 1), 3.0 * var / (ell * ell));
}

static void testMatern52()
{
  CSdeMatern52Kern k(1);
  const double ell = 1.2;
  const double var = 0.4;
  k.setParam(ell, 0);
  k.setParam(var, 1);
  CSdeState s;
  k.sdeStateSpace(s);
  const double lam = std::sqrt(5.0) / ell;
  checkNear("m52 F20", s.F.getVal(2, 0), -(lam * lam * lam));
  checkNear("m52 Qc", s.Qc.getVal(0, 0), var * 400.0 * std::sqrt(5.0) / 3.0 / std::pow(ell, 5.0));
  checkNear("m52 H00", s.H.getVal(0, 0), 1.0);
}

static void testWhiteBias()
{
  CSdeWhiteKern w(1);
  w.setParam(0.3, 0);
  CSdeState sw;
  w.sdeStateSpace(sw);
  checkTrue("white F -inf", std::isinf(sw.F.getVal(0, 0)) && sw.F.getVal(0, 0) < 0);
  checkNear("white Qc", sw.Qc.getVal(0, 0), 0.3);

  CSdeBiasKern b(1);
  b.setParam(0.8, 0);
  CSdeState sb;
  b.sdeStateSpace(sb);
  checkNear("bias F", sb.F.getVal(0, 0), 0.0);
  checkNear("bias P0", sb.P0.getVal(0, 0), 0.8);
  checkNear("bias Pinf", sb.Pinf.getVal(0, 0), 0.0);
}

static void testBrownianLinear()
{
  CSdeBrownianKern br(1);
  br.setParam(1.25, 0);
  CSdeState sb;
  br.sdeStateSpace(sb);
  checkNear("br L00", sb.L.getVal(0, 0), 1.0);
  checkNear("br Pinf01", sb.Pinf.getVal(0, 1), -0.5 * 1.25);

  CMatrix X(3, 1);
  X.setVal(2.0, 0, 0);
  X.setVal(5.0, 1, 0);
  X.setVal(1.0, 2, 0);
  CSdeLinKern lin(X);
  lin.setParam(0.5, 0);
  checkNear("lin t0", lin.getT0(), 1.0);
  CSdeState sl;
  lin.sdeStateSpace(sl);
  checkNear("lin P0 00", sl.P0.getVal(0, 0), 1.0 * 1.0 * 0.5);
  checkNear("lin P0 11", sl.P0.getVal(1, 1), 0.5);
}

static void testExpmIdentity()
{
  CMatrix Z(2, 2); Z.zeros();
  CMatrix E(2, 2);
  ndlsde::matrixExponential(Z, E);
  checkNear("expm0 00", E.getVal(0, 0), 1.0);
  checkNear("expm0 11", E.getVal(1, 1), 1.0);
  checkNear("expm0 01", E.getVal(0, 1), 0.0);
}

static void testStreamRoundTrip()
{
  CSdeMatern32Kern k(1);
  k.setParam(1.7, 0);
  k.setParam(0.9, 1);
  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> loaded(readKernFromStream(ss));
  checkTrue("stream type", loaded->getType() == "sde_matern32");
  checkTrue("stream hasSde", loaded->hasSdeRepresentation());
  CSdeState a, b;
  k.sdeStateSpace(a);
  loaded->sdeStateSpace(b);
  checkNear("stream F10", a.F.getVal(1, 0), b.F.getVal(1, 0));
  checkNear("stream Qc", a.Qc.getVal(0, 0), b.Qc.getVal(0, 0));
}

static void testMoreStreamAndCopy()
{
  {
    CSdeExpKern k(1);
    k.setParam(2.0, 0);
    k.setParam(0.5, 1);
    CSdeExpKern copy(k);
    checkTrue("exp copy type", copy.getType() == "sde_exp");
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("exp stream type", loaded->getType() == "sde_exp");
    checkNear("exp stream p0", loaded->getParam(0), 2.0);
  }
  {
    CSdeMatern52Kern k(1);
    k.setParam(1.1, 0);
    k.setParam(0.4, 1);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("m52 stream type", loaded->getType() == "sde_matern52");
  }
  {
    CSdeWhiteKern k(1);
    k.setParam(0.25, 0);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("white stream type", loaded->getType() == "sde_white");
  }
  {
    CSdeBiasKern k(1);
    k.setParam(0.6, 0);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("bias stream type", loaded->getType() == "sde_bias");
  }
  {
    CSdeBrownianKern k(1);
    k.setParam(1.1, 0);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("br stream type", loaded->getType() == "sde_brownian");
  }
  {
    CMatrix X(4, 1);
    X.setVal(3.0, 0, 0);
    X.setVal(1.5, 1, 0);
    X.setVal(4.0, 2, 0);
    X.setVal(2.0, 3, 0);
    CSdeLinKern lin(X);
    lin.setParam(0.4, 0);
    checkNear("lin t0 min", lin.getT0(), 1.5);
    stringstream ss;
    writeKernToStream(lin, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("lin stream type", loaded->getType() == "sde_lin");
    CSdeLinKern* lk = dynamic_cast<CSdeLinKern*>(loaded.get());
    checkTrue("lin stream cast", lk != 0);
    checkNear("lin stream t0", lk->getT0(), 1.5);
    CSdeLinKern copy(lin);
    checkNear("lin copy t0", copy.getT0(), 1.5);
  }
  {
    // Default / inDim / X / copy constructors (coverage of _markSde paths).
    CMatrix X1(2, 1);
    X1.setVal(0.0, 0, 0);
    X1.setVal(1.0, 1, 0);
    CSdeExpKern e0;
    CSdeExpKern e1(1);
    CSdeExpKern eX(X1);
    CSdeExpKern eC(e1);
    CSdeMatern32Kern m0;
    CSdeMatern32Kern m1(1);
    CSdeMatern32Kern mX(X1);
    CSdeMatern32Kern mC(m1);
    CSdeMatern52Kern m5;
    CSdeMatern52Kern m51(1);
    CSdeMatern52Kern m5X(X1);
    CSdeMatern52Kern m5C(m51);
    CSdeWhiteKern w0;
    CSdeWhiteKern w1(1);
    CSdeWhiteKern wX(X1);
    CSdeWhiteKern wC(w1);
    CSdeBiasKern b0;
    CSdeBiasKern b1(1);
    CSdeBiasKern bX(X1);
    CSdeBiasKern bC(b1);
    CSdeBrownianKern br0;
    CSdeBrownianKern br1(1);
    CSdeBrownianKern brX(X1);
    CSdeBrownianKern brC(br1);
    CSdeLinKern l0;
    CSdeLinKern l1(1);
    CSdeRbfKern r0;
    CSdeRbfKern r1(1);
    CSdeRbfKern rX(X1);
    CSdeRbfKern rC(r1);
    CSdeRatQuadKern rq0;
    CSdeRatQuadKern rq1(1);
    CSdeRatQuadKern rqX(X1);
    CSdeRatQuadKern rqC(rq1);
    CSdeStdPeriodicKern p0;
    CSdeStdPeriodicKern p1(1);
    CSdeStdPeriodicKern pX(X1);
    CSdeStdPeriodicKern pC(p1);
    checkTrue("ctor types",
              e0.getType() == "sde_exp" && eX.getType() == "sde_exp"
              && mC.getType() == "sde_matern32"
              && r0.getType() == "sde_rbf" && rC.getApproxOrder() == r1.getApproxOrder()
              && pC.getType() == "sde_stdperiodic");
    unique_ptr<CKern> cl(e1.clone());
    checkTrue("exp clone", cl->getType() == "sde_exp");
  }
}

static void testBaseRefuses()
{
  CExpKern plain(1);
  checkTrue("plain no sde", !plain.hasSdeRepresentation());
  bool threw = false;
  try
  {
    CSdeState s;
    plain.sdeStateSpace(s);
  }
  catch(const ndlexceptions::NotImplementedError&)
  {
    threw = true;
  }
  checkTrue("plain throws", threw);
}

int main()
{
  testExp();
  testMatern32();
  testMatern52();
  testWhiteBias();
  testBrownianLinear();
  testExpmIdentity();
  testStreamRoundTrip();
  testMoreStreamAndCopy();
  testBaseRefuses();
  if(nFail == 0)
  {
    cout << "testSdeKern: all checks passed" << endl;
    return 0;
  }
  cerr << "testSdeKern: " << nFail << " failure(s)" << endl;
  return 1;
}
