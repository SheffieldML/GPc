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
  testBaseRefuses();
  if(nFail == 0)
  {
    cout << "testSdeKern: all checks passed" << endl;
    return 0;
  }
  cerr << "testSdeKern: " << nFail << " failure(s)" << endl;
  return 1;
}
