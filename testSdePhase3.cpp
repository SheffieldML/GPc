// CIP-004B Phase 3: composition + approximated sde_RBF / sde_StdPeriodic / sde_RatQuad.
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "CSde.h"
#include "CStateSpace.h"
#include "CGp.h"
#include "CNoise.h"
#include "ndlexceptions.h"
#include "ndlutil.h"

using namespace std;

static int nFail = 0;

static void checkTrue(const string& label, bool cond)
{
  if(!cond)
  {
    cerr << "FAIL [" << label << "]" << endl;
    nFail++;
  }
  else
    cout << "PASS [" << label << "]" << endl;
}

static void checkNear(const string& label, double got, double want, double tol = 1e-8)
{
  const double err = std::fabs(got - want);
  if(!(err <= tol))
  {
    cerr << "FAIL [" << label << "]: got=" << got << " want=" << want
         << " err=" << err << endl;
    nFail++;
  }
  else
    cout << "PASS [" << label << "]" << endl;
}

static void testCompoundStack()
{
  CCmpndKern cmp(1);
  CSdeExpKern e(1);
  CSdeMatern32Kern m(1);
  cmp.addKern(&e);
  cmp.addKern(&m);
  checkTrue("cmpnd hasSde", cmp.hasSdeRepresentation());
  CSdeState s;
  cmp.sdeStateSpace(s);
  // Exp state dim 1 + Matern32 dim 2 = 3
  checkNear("cmpnd F dim", static_cast<double>(s.F.getRows()), 3.0);
  checkNear("cmpnd H cols", static_cast<double>(s.H.getCols()), 3.0);
  checkNear("cmpnd nParams derivs", static_cast<double>(s.dF.size()), 4.0); // 2+2
  // Block diagonal: F[0,0] from Exp, F[1:3,1:3] from Matern
  checkNear("cmpnd F00 from exp", s.F.getVal(0, 0), -1.0); // default inverseWidth=1
  checkNear("cmpnd F01 zero", s.F.getVal(0, 1), 0.0);
  checkNear("cmpnd F12 matern", s.F.getVal(1, 2), 1.0);
}

static void testCompoundVsCGp()
{
  const unsigned int N = 10;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    X.setVal(0.25 * i, i, 0);
    y.setVal(std::sin(0.25 * i), i, 0);
  }

  CSdeExpKern e1(1); e1.setParam(1.5, 0); e1.setParam(0.6, 1);
  CSdeExpKern e2(1); e2.setParam(0.8, 0); e2.setParam(0.4, 1);
  CCmpndKern kSs(1);
  kSs.addKern(&e1);
  kSs.addKern(&e2);

  CSdeExpKern g1(1); g1.setParam(1.5, 0); g1.setParam(0.6, 1);
  CSdeExpKern g2(1); g2.setParam(0.8, 0); g2.setParam(0.4, 1);
  CCmpndKern kGp(1);
  kGp.addKern(&g1);
  kGp.addKern(&g2);

  const double noiseVar = 0.12;
  CGaussianNoise noise(&y);
  for(unsigned int j = 0; j < noise.getOutputDim(); j++)
    noise.setBiasVal(0.0, j);
  noise.setSigma2(noiseVar);
  CGp gp(&kGp, &noise, &X, CGp::FTC, 0, 0);
  gp.fixLikelihoodVariance(false);
  gp.setLikelihoodVariance(noiseVar);

  CStateSpace ss(&kSs, &X, &y, noiseVar);
  ss.setVerbosity(0);
  checkNear("cmpnd LL vs CGp", ss.logLikelihood(), gp.logLikelihood(), 1e-7);
}

static void testRbfApprox()
{
  CSdeRbfKern k(1);
  k.setApproxOrder(6);
  k.setParam(1.0, 0); // inverseWidth → lengthscale=1
  k.setParam(1.0, 1);
  checkTrue("rbf hasSde", k.hasSdeRepresentation());
  CSdeState s;
  k.sdeStateSpace(s);
  checkNear("rbf state dim", static_cast<double>(s.F.getRows()), 6.0);
  checkNear("rbf H0", s.H.getVal(0, 0), 1.0);
  checkTrue("rbf Pinf PSD diag", s.Pinf.getVal(0, 0) > 0.0);
  // Companion structure: superdiagonal ones
  checkNear("rbf F01", s.F.getVal(0, 1), 1.0);
  checkNear("rbf F12", s.F.getVal(1, 2), 1.0);
}

static void testStdPeriodic()
{
  CSdeStdPeriodicKern k(1);
  k.setApproxOrder(4); // smaller for speed
  k.setParam(2.0, 0);  // period
  k.setParam(0.5, 1);  // lengthScale
  k.setParam(1.0, 2);  // variance
  CSdeState s;
  k.sdeStateSpace(s);
  checkNear("periodic dim", static_cast<double>(s.F.getRows()), 2.0 * (4 + 1));
  checkNear("periodic H0", s.H.getVal(0, 0), 1.0);
  checkTrue("periodic Pinf00>0", s.Pinf.getVal(0, 0) > 0.0);
}

static void testRatQuadRefuse()
{
  CSdeRatQuadKern k(1);
  checkTrue("rq hasSde flag", k.hasSdeRepresentation());
  CSdeState s;
  bool threw = false;
  try { k.sdeStateSpace(s); }
  catch(const ndlexceptions::NotImplementedError&) { threw = true; }
  checkTrue("rq refuses like GPy", threw);
}

static void testPlainCmpndNoSde()
{
  CCmpndKern cmp(1);
  CRbfKern plain(1);
  CSdeExpKern sde(1);
  cmp.addKern(&plain);
  cmp.addKern(&sde);
  checkTrue("mixed cmpnd no sde", !cmp.hasSdeRepresentation());
  bool threw = false;
  try
  {
    CSdeState s;
    cmp.sdeStateSpace(s);
  }
  catch(const ndlexceptions::NotImplementedError&)
  {
    threw = true;
  }
  checkTrue("mixed cmpnd throws", threw);
}

static void testEmptyCmpndTensor()
{
  CCmpndKern emptyCmp(1);
  checkTrue("empty cmpnd no sde", !emptyCmp.hasSdeRepresentation());
  CTensorKern emptyTen(1);
  checkTrue("empty tensor no sde", !emptyTen.hasSdeRepresentation());
}

static void testTensorStack()
{
  CTensorKern ten(1);
  CSdeExpKern e(1);
  CSdeMatern32Kern m(1);
  e.setParam(1.0, 0);
  e.setParam(0.5, 1);
  m.setParam(1.0, 0);
  m.setParam(0.8, 1);
  ten.addKern(&e);
  ten.addKern(&m);
  checkTrue("tensor hasSde", ten.hasSdeRepresentation());
  CSdeState s;
  ten.sdeStateSpace(s);
  // Kronecker: dim 1 * 2 = 2
  checkNear("tensor F dim", static_cast<double>(s.F.getRows()), 2.0);
  checkNear("tensor nParams", static_cast<double>(s.dF.size()), 4.0);
  checkTrue("tensor Pinf00>0", s.Pinf.getVal(0, 0) > 0.0);
}

static void testTensorWithPeriodic()
{
  // Hits composeMultiplicative periodicParts branch (Qc ← Pinf).
  CTensorKern ten(1);
  CSdeExpKern e(1);
  CSdeStdPeriodicKern p(1);
  p.setApproxOrder(2);
  e.setParam(1.2, 0);
  e.setParam(0.7, 1);
  p.setParam(2.0, 0);
  p.setParam(0.5, 1);
  p.setParam(0.9, 2);
  ten.addKern(&e);
  ten.addKern(&p);
  CSdeState s;
  ten.sdeStateSpace(s);
  checkNear("tensor+per dim", static_cast<double>(s.F.getRows()),
            1.0 * 2.0 * (2 + 1));
  checkTrue("tensor+per H finite", std::isfinite(s.H.getVal(0, 0)));
}

static void testMixedTensorNoSde()
{
  CTensorKern ten(1);
  CRbfKern plain(1);
  CSdeExpKern sde(1);
  ten.addKern(&plain);
  ten.addKern(&sde);
  checkTrue("mixed tensor no sde", !ten.hasSdeRepresentation());
  bool threw = false;
  try
  {
    CSdeState s;
    ten.sdeStateSpace(s);
  }
  catch(const ndlexceptions::NotImplementedError&)
  {
    threw = true;
  }
  checkTrue("mixed tensor throws", threw);
}

static void testApproxStreamRoundTrip()
{
  {
    CSdeRbfKern k(1);
    k.setApproxOrder(5);
    k.setParam(1.3, 0);
    k.setParam(0.7, 1);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("rbf stream type", loaded->getType() == "sde_rbf");
    CSdeRbfKern* rk = dynamic_cast<CSdeRbfKern*>(loaded.get());
    checkTrue("rbf stream cast", rk != 0);
    checkNear("rbf stream order", static_cast<double>(rk->getApproxOrder()), 5.0);
    CSdeState a, b;
    k.sdeStateSpace(a);
    loaded->sdeStateSpace(b);
    checkNear("rbf stream F dim", static_cast<double>(a.F.getRows()),
              static_cast<double>(b.F.getRows()));
    checkNear("rbf stream Qc", a.Qc.getVal(0, 0), b.Qc.getVal(0, 0), 1e-10);
  }
  {
    CSdeStdPeriodicKern k(1);
    k.setApproxOrder(3);
    k.setParam(1.5, 0);
    k.setParam(0.4, 1);
    k.setParam(1.1, 2);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("per stream type", loaded->getType() == "sde_stdperiodic");
    CSdeStdPeriodicKern* pk = dynamic_cast<CSdeStdPeriodicKern*>(loaded.get());
    checkTrue("per stream cast", pk != 0);
    checkNear("per stream order", static_cast<double>(pk->getApproxOrder()), 3.0);
  }
  {
    CSdeRatQuadKern k(1);
    stringstream ss;
    writeKernToStream(k, ss);
    unique_ptr<CKern> loaded(readKernFromStream(ss));
    checkTrue("rq stream type", loaded->getType() == "sde_ratquad");
  }
}

static void testRbfStateSpaceGrad()
{
  const unsigned int N = 8;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    X.setVal(0.3 * i, i, 0);
    y.setVal(std::sin(0.3 * i), i, 0);
  }
  CSdeRbfKern k(1);
  k.setApproxOrder(4); // keep filter cheap
  k.setParam(1.0, 0);
  k.setParam(0.8, 1);
  CStateSpace ss(&k, &X, &y, 0.15);
  ss.setVerbosity(0);
  const unsigned int np = ss.getOptNumParams();
  CMatrix params(1, np);
  ss.getOptParams(params);
  CMatrix gAnal(1, np);
  ss.computeObjectiveGradParams(gAnal);
  const double h = ndlutil::GRADCHANGE;
  double maxDiff = 0.0;
  for(unsigned int j = 0; j < np; j++)
  {
    CMatrix p(params);
    p.setVal(params.getVal(j) + h, j);
    ss.setOptParams(p);
    const double fPlus = ss.computeObjectiveVal();
    p.setVal(params.getVal(j) - h, j);
    ss.setOptParams(p);
    const double fMinus = ss.computeObjectiveVal();
    ss.setOptParams(params);
    const double gNum = 0.5 * (fPlus - fMinus) / h;
    maxDiff = std::max(maxDiff, std::fabs(gAnal.getVal(0, j) - gNum));
  }
  checkNear("rbf ss checkGradients", maxDiff, 0.0, 5e-4);
}

static void testPeriodicStateSpaceGrad()
{
  const unsigned int N = 8;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    X.setVal(0.4 * i, i, 0);
    y.setVal(std::cos(0.4 * i), i, 0);
  }
  CSdeStdPeriodicKern k(1);
  k.setApproxOrder(3);
  k.setParam(2.5, 0);
  k.setParam(0.6, 1);
  k.setParam(0.9, 2);
  CStateSpace ss(&k, &X, &y, 0.2);
  ss.setVerbosity(0);
  const unsigned int np = ss.getOptNumParams();
  CMatrix params(1, np);
  ss.getOptParams(params);
  CMatrix gAnal(1, np);
  ss.computeObjectiveGradParams(gAnal);
  const double h = ndlutil::GRADCHANGE;
  double maxDiff = 0.0;
  for(unsigned int j = 0; j < np; j++)
  {
    CMatrix p(params);
    p.setVal(params.getVal(j) + h, j);
    ss.setOptParams(p);
    const double fPlus = ss.computeObjectiveVal();
    p.setVal(params.getVal(j) - h, j);
    ss.setOptParams(p);
    const double fMinus = ss.computeObjectiveVal();
    ss.setOptParams(params);
    const double gNum = 0.5 * (fPlus - fMinus) / h;
    maxDiff = std::max(maxDiff, std::fabs(gAnal.getVal(0, j) - gNum));
  }
  checkNear("periodic ss checkGradients", maxDiff, 0.0, 5e-4);
}

int main()
{
  testCompoundStack();
  testCompoundVsCGp();
  testRbfApprox();
  testStdPeriodic();
  testRatQuadRefuse();
  testPlainCmpndNoSde();
  testEmptyCmpndTensor();
  testTensorStack();
  testTensorWithPeriodic();
  testMixedTensorNoSde();
  testApproxStreamRoundTrip();
  testRbfStateSpaceGrad();
  testPeriodicStateSpaceGrad();

  if(nFail == 0)
  {
    cout << "All testSdePhase3 checks passed." << endl;
    return 0;
  }
  cerr << nFail << " testSdePhase3 check(s) failed." << endl;
  return 1;
}
