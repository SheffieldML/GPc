// CIP-004B Phase 2: CStateSpace vs dense CGp + checkGradients.
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "CStateSpace.h"
#include "CSde.h"
#include "CGp.h"
#include "CNoise.h"
#include "ndlexceptions.h"
#include "ndlutil.h"
#include "ndlstrutil.h"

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

static void checkNear(const string& label, double got, double want,
                      double tol = ndlutil::MATCHTOL)
{
  double err = std::fabs(got - want);
  if(!(err <= tol))
  {
    cerr << "FAIL [" << label << "]: got=" << got << " want=" << want
         << " err=" << err << " tol=" << tol << endl;
    nFail++;
  }
  else
    cout << "PASS [" << label << "]" << endl;
}

static void fillToy(CMatrix& X, CMatrix& y)
{
  const unsigned int N = X.getRows();
  for(unsigned int i = 0; i < N; i++)
  {
    const double t = 0.2 * static_cast<double>(i);
    X.setVal(t, i, 0);
    y.setVal(std::sin(t) + 0.1 * static_cast<double>(i % 3), i, 0);
  }
}

template <typename KernT>
static void testVsCGp(const string& name, KernT& kernSs, KernT& kernGp)
{
  const unsigned int N = 12;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  fillToy(X, y);

  const double noiseVar = 0.15;
  kernSs.setParam(kernSs.getParam(0), 0);
  kernSs.setParam(kernSs.getParam(1), 1);
  // Copy params into GP kernel
  for(unsigned int i = 0; i < kernSs.getNumParams(); i++)
    kernGp.setParam(kernSs.getParam(i), i);

  CGaussianNoise noise(&y);
  for(unsigned int j = 0; j < noise.getOutputDim(); j++)
    noise.setBiasVal(0.0, j);
  noise.setSigma2(noiseVar);

  CGp gp(&kernGp, &noise, &X, CGp::FTC, 0, 0);
  // Likelihood owns Gram noise; no White in the kernel.
  gp.fixLikelihoodVariance(false);
  gp.setLikelihoodVariance(noiseVar);

  CStateSpace ss(&kernSs, &X, &y, noiseVar);
  ss.setVerbosity(0);

  const double llSs = ss.logLikelihood();
  const double llGp = gp.logLikelihood();
  checkNear(name + " LL", llSs, llGp, 1e-8);

  CMatrix muSs(N, 1);
  CMatrix varSs(N, 1);
  ss.posteriorMeanVar(muSs, varSs);

  CMatrix muGp(N, 1);
  CMatrix varGp(N, 1);
  gp.latentMeanVar(muGp, varGp, X);

  double maxMu = 0.0;
  double maxVar = 0.0;
  for(unsigned int i = 0; i < N; i++)
  {
    maxMu = std::max(maxMu, std::fabs(muSs.getVal(i, 0) - muGp.getVal(i, 0)));
    maxVar = std::max(maxVar, std::fabs(varSs.getVal(i, 0) - varGp.getVal(i, 0)));
  }
  checkNear(name + " post mean max", maxMu, 0.0, 1e-7);
  checkNear(name + " post var max", maxVar, 0.0, 1e-7);

  // Analytic vs central finite differences on the transformed objective.
  {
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
    checkNear(name + " checkGradients", maxDiff, 0.0, 1e-5);
  }
}

static void testPredict()
{
  CSdeExpKern kern(1);
  kern.setParam(1.5, 0);
  kern.setParam(0.8, 1);
  const unsigned int N = 10;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  fillToy(X, y);
  CStateSpace ss(&kern, &X, &y, 0.2);
  ss.setVerbosity(0);

  CMatrix Xte(3, 1);
  Xte.setVal(0.5, 0, 0);
  Xte.setVal(1.1, 1, 0);
  Xte.setVal(2.3, 2, 0);
  CMatrix mu(3, 1);
  CMatrix var(3, 1);
  ss.predict(Xte, mu, var);
  checkTrue("predict finite mu0", std::isfinite(mu.getVal(0, 0)));
  checkTrue("predict var>0", var.getVal(0, 0) > 0.0 && var.getVal(1, 0) > 0.0);
}

static void testNoiseAndStream()
{
  CSdeExpKern kern(1);
  kern.setParam(1.1, 0);
  kern.setParam(0.7, 1);
  const unsigned int N = 8;
  CMatrix X(N, 1);
  CMatrix y(N, 1);
  fillToy(X, y);
  CStateSpace ss(&kern, &X, &y, 0.25);
  ss.setVerbosity(0);
  const double ll0 = ss.logLikelihood();
  ss.setNoiseVariance(0.5);
  const double ll1 = ss.logLikelihood();
  checkTrue("noise change LL", std::fabs(ll1 - ll0) > 1e-8);

  CMatrix pBefore(1, ss.getOptNumParams());
  ss.getOptParams(pBefore);
  stringstream out;
  ss.writeParamsToStream(out);
  ss.setNoiseVariance(0.9);
  CMatrix pPerturb(pBefore);
  pPerturb.setVal(pBefore.getVal(0) + 0.2, 0);
  ss.setOptParams(pPerturb);
  stringstream in(out.str());
  ss.readParamsFromStream(in);
  checkNear("stream noise", ss.getNoiseVariance(), 0.5, 1e-12);
  CMatrix pAfter(1, ss.getOptNumParams());
  ss.getOptParams(pAfter);
  for(unsigned int j = 0; j < ss.getOptNumParams(); j++)
    checkNear("stream param" + std::to_string(j), pAfter.getVal(0, j),
              pBefore.getVal(0, j), 1e-10);

  // Wrong numParams must throw StreamFormatError.
  {
    stringstream bad;
    CStreamInterface::writeToStream(bad, "numParams", ss.getOptNumParams() + 1);
    CStreamInterface::writeToStream(bad, "noiseVariance", 0.5);
    pBefore.toStream(bad);
    stringstream badIn(bad.str());
    bool threw = false;
    try { ss.readParamsFromStream(badIn); }
    catch(const ndlexceptions::StreamFormatError&) { threw = true; }
    checkTrue("stream bad np throws", threw);
  }
}

static void testCtorGuards()
{
  CMatrix X(3, 1); X.zeros();
  CMatrix y(3, 1); y.zeros();
  CRbfKern plain(1);
  bool threwNull = false;
  try { CStateSpace ss(0, &X, &y, 0.1); (void)ss; }
  catch(const ndlexceptions::Error&) { threwNull = true; }
  catch(...) { threwNull = true; }
  checkTrue("null kern throws", threwNull);

  bool threwNoSde = false;
  try { CStateSpace ss(&plain, &X, &y, 0.1); (void)ss; }
  catch(const ndlexceptions::Error&) { threwNoSde = true; }
  catch(...) { threwNoSde = true; }
  checkTrue("plain kern throws", threwNoSde);
}

int main()
{
  {
    CSdeExpKern kSs(1);
    CSdeExpKern kGp(1);
    kSs.setParam(1.2, 0); // inverseWidth
    kSs.setParam(0.9, 1);
    testVsCGp("exp", kSs, kGp);
  }
  {
    CSdeMatern32Kern kSs(1);
    CSdeMatern32Kern kGp(1);
    kSs.setParam(1.4, 0); // lengthScale
    kSs.setParam(0.7, 1);
    testVsCGp("matern32", kSs, kGp);
  }
  {
    CSdeMatern52Kern kSs(1);
    CSdeMatern52Kern kGp(1);
    kSs.setParam(1.1, 0);
    kSs.setParam(0.6, 1);
    testVsCGp("matern52", kSs, kGp);
  }
  testPredict();
  testNoiseAndStream();
  testCtorGuards();

  if(nFail == 0)
  {
    cout << "All testStateSpace checks passed." << endl;
    return 0;
  }
  cerr << nFail << " testStateSpace check(s) failed." << endl;
  return 1;
}
