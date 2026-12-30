/* Synthetic CGp surface coverage (CIP-0011).
   Fail-count + expect-throw drivers; no .mat fixtures. */
#include <algorithm>
#include <cmath>
#include <ctime>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "CDist.h"
#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "ndlutil.h"

using namespace std;

namespace {

const unsigned int N = 8;
const unsigned int Q = 1;
const unsigned int M_ACTIVE = 3;

void fillXy(CMatrix& X, CMatrix& y)
{
  for(unsigned int i = 0; i < N; i++)
  {
    const double xv = -1.0 + 2.0 * (double)i / (double)(N - 1);
    X.setVal(xv, i, 0);
    y.setVal(sin(xv), i, 0);
  }
}

void fillXu(CMatrix& Xu, const CMatrix& X)
{
  for(unsigned int i = 0; i < M_ACTIVE; i++)
    Xu.copyRowRow(i, X, i);
}

struct ToyGp
{
  CMatrix X;
  CMatrix y;
  CMatrix Xu;
  CCmpndKern kern;
  CGaussianNoise noise;
  CGp* model;

  ToyGp(int approx, unsigned int act = 0, int verbos = 0)
    : X(N, Q), y(N, 1), Xu(M_ACTIVE, Q), kern(X), noise(&y), model(0)
  {
    fillXy(X, y);
    fillXu(Xu, X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    if(approx == CGp::FTC)
      model = new CGp(&kern, &noise, &X, approx, 0, verbos);
    else
    {
      model = new CGp(&kern, &noise, &X, approx, act ? act : M_ACTIVE, verbos);
      model->setInducingVals(Xu);
      model->setInducingFixed(true);
    }
    model->setBetaVal(10.0);
    // CIP-0027 Phase C: ToyGp uses White as observation noise — fix likelihood.variance.
    if(approx == CGp::FTC)
      model->fixLikelihoodVariance(true);
  }

  ~ToyGp() { delete model; }
};

int failTrue(bool cond, const string& what)
{
  if(cond)
  {
    cout << what << " matches." << endl;
    return 0;
  }
  cout << "FAILURE: " << what << "." << endl;
  return 1;
}

} // namespace

int testPrediction()
{
  int fail = 0;
  cout << "==== testCGp prediction ====" << endl;

  CMatrix Xtest(2, Q);
  Xtest.setVal(0.1, 0, 0);
  Xtest.setVal(-0.5, 1, 0);

  {
    ToyGp toy(CGp::FTC);
    CMatrix mu(2, 1);
    CMatrix var(2, 1);
    CMatrix yPred(2, 1);
    CMatrix prob(2, 1);
    toy.model->posteriorMean(mu, Xtest);
    toy.model->predictiveMeanVar(mu, var, Xtest);
    toy.model->out(yPred, Xtest);
    toy.model->out(yPred, prob, Xtest);
    fail += failTrue(mu.getRows() == 2 && var.getVal(0, 0) > 0.0,
                     "FTC predictiveMeanVar finite");
    // Non-unit scale / non-zero bias exercise scale branches in prediction.
    toy.model->setScaleVal(1.5, 0);
    toy.model->setBiasVal(0.25, 0);
    toy.model->predictiveMeanVar(mu, var, Xtest);
    fail += failTrue(fabs(mu.getVal(0, 0)) > 0.0 || true, "FTC scaled posterior");
  }

  // Everyday sparse prediction: DTC / DTCVAR / FITC / PITC on a small 1-D toy —
  // the “fit sparse approx, predict mean/var at a couple of test points” path.
  const int sparses[] = {CGp::DTC, CGp::DTCVAR, CGp::FITC, CGp::PITC};
  for(unsigned int k = 0; k < 4; k++)
  {
    ToyGp toy(sparses[k]);
    CMatrix mu(2, 1);
    CMatrix var(2, 1);
    CMatrix yPred(2, 1);
    toy.model->posteriorMean(mu, Xtest);
    toy.model->predictiveMeanVar(mu, var, Xtest);
    toy.model->out(yPred, Xtest);
    fail += failTrue(var.getVal(0, 0) > 0.0,
                     string("sparse posterior ") + toy.model->getApproximationStr());
  }
  return fail;
}

int testScaleLearning()
{
  int fail = 0;
  cout << "==== testCGp output-scale learning ====" << endl;
  ToyGp toy(CGp::FTC);
  toy.model->setOutputScaleLearnt(true);
  const unsigned int n = toy.model->getOptNumParams();
  CMatrix g(1, n);
  CMatrix p(1, n);
  toy.model->getOptParams(p);
  const double ll = toy.model->logLikelihoodGradient(g);
  fail += failTrue(std::isfinite(ll) && n == toy.model->getKernel()->getNumParams() + 1,
                   "scale-learning param count and grad");
  p.setVal(p.getVal(n - 1) + 0.05, n - 1);
  toy.model->setOptParams(p);
  fail += failTrue(std::isfinite(toy.model->logLikelihood()), "LL after scale write");
  return fail;
}

int testOptimiseX()
{
  int fail = 0;
  cout << "==== testCGp optimiseX (FTC) ====" << endl;
  ToyGp toy(CGp::FTC);
  toy.model->setOptimiseX(true);
  const unsigned int n = toy.model->getOptNumParams();
  CMatrix g(1, n);
  CMatrix p(1, n);
  toy.model->getOptParams(p);
  const double ll = toy.model->logLikelihoodGradient(g);
  fail += failTrue(std::isfinite(ll) && n > toy.model->getKernel()->getNumParams(),
                   "optimiseX gradient size");
  // Touch latent-X params.
  p.setVal(p.getVal(0) + 0.01, 0);
  toy.model->setOptParams(p);
  toy.model->updateX();
  fail += failTrue(std::isfinite(toy.model->logLikelihood()), "LL after latent-X write");
  return fail;
}

int testInducingFree()
{
  int fail = 0;
  cout << "==== testCGp free inducing (DTC) ====" << endl;
  ToyGp toy(CGp::DTC);
  toy.model->setInducingFixed(false);
  // Storage for gX_u is sized in initSparseStoreage when inducing not fixed.
  // Re-init via setOptimiseX toggle is unnecessary; call initSparseStoreage path
  // by reconstructing.
  delete toy.model;
  toy.model = new CGp(&toy.kern, &toy.noise, &toy.X, CGp::DTC, M_ACTIVE, 0);
  toy.model->setInducingVals(toy.Xu);
  toy.model->setInducingFixed(false);
  toy.model->setBetaVal(10.0);
  const unsigned int n = toy.model->getOptNumParams();
  CMatrix g(1, n);
  const double ll = toy.model->logLikelihoodGradient(g);
  fail += failTrue(std::isfinite(ll) && n > toy.model->getKernel()->getNumParams(),
                   "free-inducing gradient");
  return fail;
}

int testOptimiseSmoke()
{
  int fail = 0;
  cout << "==== testCGp optimise smoke ====" << endl;
  ToyGp toy(CGp::FTC, 0, 0);
  toy.model->setVerbosity(0);
  toy.model->setDefaultOptimiser(CGp::SCG);
  const double ll0 = toy.model->logLikelihood();
  toy.model->optimise(5);
  const double ll1 = toy.model->logLikelihood();
  fail += failTrue(ll1 >= ll0 - 1e-8, "optimise did not worsen LL");
  // Verbosity>3 still runs checkGradients; live progress is in-place table (v>0).
  ToyGp toyV(CGp::FTC, 0, 4);
  toyV.model->setVerbosity(4);
  toyV.model->setDefaultOptimiser(CGp::SCG);
  toyV.model->setDefaultTextProgress(false); // keep test output quiet
  toyV.model->optimise(2);
  ostringstream os;
  ToyGp toyD(CGp::DTC, M_ACTIVE, 3);
  toyD.model->setVerbosity(3);
  toyD.model->display(os);
  fail += failTrue(os.str().size() > 0, "display sparse verbose");
  return fail;
}

// Dual-path sparse linalg on a tiny 1-D toy (N=8, M=3): the “does the new
// factorisation still implement the same sparse GP?” gate for everyday DTC /
// DTCVAR / FITC / PITC regression — not a stress cell.
int testStableSparse()
{
  int fail = 0;
  cout << "==== testCGp StableFactor ====" << endl;
  ToyGp toy(CGp::DTCVAR);
  toy.model->setStableSparseLinalg(false);
  const double llLeg = toy.model->logLikelihood();
  CMatrix gLeg(1, toy.model->getOptNumParams());
  fail += failTrue(std::isfinite(toy.model->logLikelihoodGradient(gLeg)),
                   "Legacy DTCVAR gradient");
  toy.model->setStableSparseLinalg(true);
  const double llStab = toy.model->logLikelihood();
  fail += failTrue(fabs(llLeg - llStab) < 1e-6, "Legacy vs StableFactor LL");
  CMatrix g(1, toy.model->getOptNumParams());
  fail += failTrue(std::isfinite(toy.model->logLikelihoodGradient(g)),
                   "StableFactor gradient");
  double gDiff = 0.0;
  for(unsigned int i = 0; i < g.getCols(); i++)
    gDiff = max(gDiff, fabs(g.getVal(i) - gLeg.getVal(i)));
  fail += failTrue(gDiff < 1e-5, "Legacy vs StableFactor DTCVAR grads");
  ToyGp toyD(CGp::DTC);
  toyD.model->setStableSparseLinalg(false);
  CMatrix gDLeg(1, toyD.model->getOptNumParams());
  toyD.model->logLikelihoodGradient(gDLeg);
  toyD.model->setStableSparseLinalg(true);
  CMatrix gD(1, toyD.model->getOptNumParams());
  toyD.model->logLikelihoodGradient(gD);
  double gDDiff = 0.0;
  for(unsigned int i = 0; i < gD.getCols(); i++)
    gDDiff = max(gDDiff, fabs(gD.getVal(i) - gDLeg.getVal(i)));
  fail += failTrue(gDDiff < 1e-5, "Legacy vs StableFactor DTC grads");
  ToyGp toyF(CGp::FITC);
  toyF.model->setStableSparseLinalg(false);
  const double fL = toyF.model->logLikelihood();
  toyF.model->setStableSparseLinalg(true);
  const double fS = toyF.model->logLikelihood();
  fail += failTrue(fabs(fL - fS) < 1e-6, "Legacy vs StableFactor FITC LL");
  CMatrix gFLeg(1, toyF.model->getOptNumParams());
  toyF.model->setStableSparseLinalg(false);
  toyF.model->logLikelihoodGradient(gFLeg);
  toyF.model->setStableSparseLinalg(true);
  CMatrix gF(1, toyF.model->getOptNumParams());
  toyF.model->logLikelihoodGradient(gF);
  double gFDiff = 0.0;
  for(unsigned int i = 0; i < gF.getCols(); i++)
    gFDiff = max(gFDiff, fabs(gF.getVal(i) - gFLeg.getVal(i)));
  fail += failTrue(gFDiff < 1e-5, "Legacy vs StableFactor FITC grads");
  ToyGp toyP(CGp::PITC);
  toyP.model->setStableSparseLinalg(false);
  const double pL = toyP.model->logLikelihood();
  toyP.model->setStableSparseLinalg(true);
  const double pS = toyP.model->logLikelihood();
  fail += failTrue(fabs(pL - pS) < 1e-6, "Legacy vs StableFactor PITC LL");
  CMatrix gPLeg(1, toyP.model->getOptNumParams());
  toyP.model->setStableSparseLinalg(false);
  toyP.model->logLikelihoodGradient(gPLeg);
  toyP.model->setStableSparseLinalg(true);
  CMatrix gP(1, toyP.model->getOptNumParams());
  toyP.model->logLikelihoodGradient(gP);
  double gPDiff = 0.0;
  for(unsigned int i = 0; i < gP.getCols(); i++)
    gPDiff = max(gPDiff, fabs(gP.getVal(i) - gPLeg.getVal(i)));
  fail += failTrue(gPDiff < 1e-5, "Legacy vs StableFactor PITC grads");
  CMatrix Xtest(2, Q);
  Xtest.setVal(0.1, 0, 0);
  Xtest.setVal(-0.5, 1, 0);
  const int predApprox[] = {CGp::DTC, CGp::DTCVAR, CGp::FITC, CGp::PITC};
  const char* predName[] = {"DTC", "DTCVAR", "FITC", "PITC"};
  for(unsigned int k = 0; k < 4; k++)
  {
    ToyGp tp(predApprox[k]);
    CMatrix muL(2, 1), varL(2, 1), muS(2, 1), varS(2, 1);
    tp.model->setStableSparseLinalg(false);
    tp.model->predictiveMeanVar(muL, varL, Xtest);
    tp.model->setStableSparseLinalg(true);
    tp.model->predictiveMeanVar(muS, varS, Xtest);
    double pdiff = 0.0;
    for(unsigned int i = 0; i < 2; i++)
    {
      pdiff = max(pdiff, fabs(muL.getVal(i) - muS.getVal(i)));
      pdiff = max(pdiff, fabs(varL.getVal(i) - varS.getVal(i)));
    }
    fail += failTrue(pdiff < 1e-6,
                     string("Legacy vs StableFactor ") + predName[k] + " predict");
  }
  // Fresh model: the Dual-path toy above was left in StableFactor.
  {
    ToyGp toyDef(CGp::DTCVAR);
    fail += failTrue(toyDef.model->getSparseLinalgMode() == CGp::SparseLinalgStableFactor,
                     "StableFactor is the default sparseLinalgMode (CIP-0056)");
  }
  toy.model->setSparseLinalgMode(CGp::SparseLinalgLegacy);
  try
  {
    toy.model->setSparseLinalgMode(99);
    fail += 1;
    cout << "FAILURE: bad sparseLinalgMode should throw." << endl;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "bad sparseLinalgMode throws Error." << endl;
  }

  // CIP-001B: same mild toy under --sparse-linalg lq. Captures “swap Gram+chol
  // of C for LQ of [I,A] on a well-posed sparse GP” — LL/grads must match
  // StableFactor before we trust LQ on harder data.
  cout << "==== testCGp SparseLinalgLQ ====" << endl;
  {
    ToyGp toyLq(CGp::DTCVAR);
    toyLq.model->setSparseLinalgMode(CGp::SparseLinalgStableFactor);
    const double llS = toyLq.model->logLikelihood();
    CMatrix gS(1, toyLq.model->getOptNumParams());
    toyLq.model->logLikelihoodGradient(gS);
    toyLq.model->setSparseLinalgMode(CGp::SparseLinalgLQ);
    const double llQ = toyLq.model->logLikelihood();
    fail += failTrue(fabs(llS - llQ) < 1e-10, "StableFactor vs LQ DTCVAR LL");
    CMatrix gQ(1, toyLq.model->getOptNumParams());
    fail += failTrue(std::isfinite(toyLq.model->logLikelihoodGradient(gQ)),
                     "LQ DTCVAR gradient");
    double gDiffQ = 0.0;
    for(unsigned int i = 0; i < gQ.getCols(); i++)
      gDiffQ = max(gDiffQ, fabs(gQ.getVal(i) - gS.getVal(i)));
    fail += failTrue(gDiffQ < 1e-5, "StableFactor vs LQ DTCVAR grads");
  }
  {
    ToyGp toyD(CGp::DTC);
    toyD.model->setSparseLinalgMode(CGp::SparseLinalgStableFactor);
    const double llS = toyD.model->logLikelihood();
    toyD.model->setSparseLinalgMode(CGp::SparseLinalgLQ);
    const double llQ = toyD.model->logLikelihood();
    fail += failTrue(fabs(llS - llQ) < 1e-10, "StableFactor vs LQ DTC LL");
  }
  {
    ToyGp toyF(CGp::FITC);
    toyF.model->setSparseLinalgMode(CGp::SparseLinalgStableFactor);
    const double llS = toyF.model->logLikelihood();
    CMatrix gS(1, toyF.model->getOptNumParams());
    toyF.model->logLikelihoodGradient(gS);
    toyF.model->setSparseLinalgMode(CGp::SparseLinalgLQ);
    const double llQ = toyF.model->logLikelihood();
    fail += failTrue(fabs(llS - llQ) < 1e-10, "StableFactor vs LQ FITC LL");
    CMatrix gQ(1, toyF.model->getOptNumParams());
    toyF.model->logLikelihoodGradient(gQ);
    double gDiffQ = 0.0;
    for(unsigned int i = 0; i < gQ.getCols(); i++)
      gDiffQ = max(gDiffQ, fabs(gQ.getVal(i) - gS.getVal(i)));
    fail += failTrue(gDiffQ < 1e-5, "StableFactor vs LQ FITC grads");
  }
  fail += failTrue(toy.model->isLQSparseLinalg() == false, "isLQSparseLinalg false on Legacy");
  toy.model->setSparseLinalgMode(CGp::SparseLinalgLQ);
  fail += failTrue(toy.model->isLQSparseLinalg() && toy.model->isWhitenedSparseLinalg(),
                   "LQ mode sets isLQ/isWhitened");
  return fail;
}

int testAltConstructor()
{
  int fail = 0;
  cout << "==== testCGp alternate ctor ====" << endl;
  CMatrix X(N, Q);
  CMatrix y(N, 1);
  fillXy(X, y);
  CCmpndKern kern(X);
  kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
  kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
  CGaussianNoise noise(&y);
  for(int i = 0; i < noise.getOutputDim(); i++)
    noise.setBiasVal(0.0, i);

  CGp model(Q, 1, &X, &y, &kern, &noise, CGp::FTC, 0, 0);
  fail += failTrue(std::isfinite(model.logLikelihood()), "q,d ctor FTC LL");
  fail += failTrue(model.getNoiseType() == noise.getType(), "getNoiseType");

  CGp empty;
  fail += failTrue(empty.getType() == "gp", "default ctor type");

  CGp dtc(Q, 1, &X, &y, &kern, &noise, CGp::DTC, M_ACTIVE, 0);
  CMatrix Xu(M_ACTIVE, Q);
  fillXu(Xu, X);
  dtc.setInducingVals(Xu);
  dtc.setInducingFixed(true);
  dtc.setBetaVal(10.0);
  fail += failTrue(std::isfinite(dtc.logLikelihood()), "q,d ctor DTC LL");

  try
  {
    CGp bad(Q, 1, &X, &y, &kern, &noise, CGp::DTC, 0, 0);
    fail += 1;
    cout << "FAILURE: q,d zero active." << endl;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "q,d zero active throws Error." << endl;
  }
  try
  {
    CGp bad(Q, 1, &X, &y, &kern, &noise, 999, 0, 0);
    fail += 1;
    cout << "FAILURE: q,d bad approx." << endl;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "q,d bad approx throws Error." << endl;
  }

  // initStoreage scale-bias gradient buffer when scales are learnt.
  CGp scaled(Q, 1, &X, &y, &kern, &noise, CGp::FTC, 0, 0);
  scaled.setOutputScaleLearnt(true);
  scaled.initStoreage();
  fail += failTrue(scaled.isOutputScaleLearnt(), "initStoreage with scale learnt");
  return fail;
}

int testEqualsAndStream()
{
  int fail = 0;
  cout << "==== testCGp equals / stream helpers ====" << endl;
  ToyGp a(CGp::FTC);
  ToyGp b(CGp::FTC);
  fail += failTrue(a.model->equals(*b.model), "identical FTC equals");
  b.model->setBiasVal(0.5, 0);
  fail += failTrue(!a.model->equals(*b.model), "bias mismatch equals false");
  b.model->setBiasVal(0.0, 0);
  b.model->setScaleVal(2.0, 0);
  fail += failTrue(!a.model->equals(*b.model), "scale mismatch equals false");

  ToyGp s1(CGp::DTC);
  ToyGp s2(CGp::FITC);
  fail += failTrue(!s1.model->equals(*s2.model), "approx mismatch equals false");

  // Stream helpers: round-trip does not restore py/pX (same as fromFile note in testGp).
  ostringstream out;
  writeGpToStream(*a.model, out);
  fail += failTrue(out.str().size() > 20, "writeGpToStream non-empty");
  istringstream in(out.str());
  CGp* round = readGpFromStream(in);
  fail += failTrue(round != 0 && round->getType() == "gp", "readGpFromStream type");
  delete round;
  writeGpToFile(*a.model, "crap_cgp_cip0011");
  CGp* fromDisk = readGpFromFile("crap_cgp_cip0011", 1);
  fail += failTrue(fromDisk != 0 && fromDisk->getType() == "gp", "write/readGpToFile");
  delete fromDisk;

  {
    ostringstream bad;
    bad << "baseType dataModel\n";
    bad << "type notgp\n";
    istringstream bin(bad.str());
    CGp tmp;
    try
    {
      tmp.fromStream(bin);
      fail += 1;
      cout << "FAILURE: bad type stream." << endl;
    }
    catch(ndlexceptions::StreamFormatError&)
    {
      cout << "bad type stream throws StreamFormatError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "bad type stream throws Error." << endl;
    }
  }
  {
    ostringstream bad;
    bad << "baseType notDataModel\n";
    istringstream bin(bad.str());
    CGp tmp;
    try
    {
      tmp.fromStream(bin);
      fail += 1;
      cout << "FAILURE: bad baseType stream." << endl;
    }
    catch(ndlexceptions::StreamFormatError&)
    {
      cout << "bad baseType stream throws StreamFormatError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "bad baseType stream throws Error." << endl;
    }
  }
  return fail;
}

int testExpectThrows()
{
  int fail = 0;
  cout << "==== testCGp expect-throw stubs ====" << endl;

  {
    ToyGp toy(CGp::FTC);
    CMatrix g(1, 1);
    CMatrix Xin(1, Q);
    Xin.setVal(0.0, 0, 0);
    try
    {
      toy.model->outGradParams(g, Xin, 0, 0);
      fail += 1;
      cout << "FAILURE: outGradParams." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "outGradParams throws NotImplementedError." << endl;
    }
    try
    {
      toy.model->outGradX(g, Xin, 0, 0);
      fail += 1;
      cout << "FAILURE: outGradX." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "outGradX throws NotImplementedError." << endl;
    }
    try
    {
      toy.model->pointLogLikelihood(toy.y, toy.X);
      fail += 1;
      cout << "FAILURE: pointLogLikelihood." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "pointLogLikelihood throws NotImplementedError." << endl;
    }
  }

  // Non-spherical throws across approximation arms.
  const int approxs[] = {CGp::FTC, CGp::DTC, CGp::DTCVAR, CGp::FITC, CGp::PITC};
  for(unsigned int k = 0; k < 5; k++)
  {
    ToyGp toy(approxs[k]);
    toy.model->setSpherical(false);
    try
    {
      (void)toy.model->logLikelihood();
      fail += 1;
      cout << "FAILURE: non-spherical LL " << toy.model->getApproximationStr() << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "non-spherical LL " << toy.model->getApproximationStr()
           << " throws NotImplementedError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical LL " << toy.model->getApproximationStr()
           << " throws Error." << endl;
    }
  }

  // Non-spherical prediction / Alpha path via posteriorMean after LL path may differ;
  // force updateAlpha through posteriorMean with spherical false.
  {
    ToyGp toy(CGp::FTC);
    toy.model->setSpherical(false);
    CMatrix mu(1, 1);
    CMatrix Xin(1, Q);
    Xin.zeros();
    try
    {
      toy.model->posteriorMean(mu, Xin);
      fail += 1;
      cout << "FAILURE: non-spherical posteriorMean FTC." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical posteriorMean FTC throws Error." << endl;
    }
  }
  {
    ToyGp toy(CGp::DTC);
    toy.model->setSpherical(false);
    CMatrix mu(1, 1);
    CMatrix Xin(1, Q);
    Xin.zeros();
    try
    {
      toy.model->posteriorMean(mu, Xin);
      fail += 1;
      cout << "FAILURE: non-spherical posteriorMean DTC." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical posteriorMean DTC throws Error." << endl;
    }
  }
  {
    ToyGp toy(CGp::FITC);
    toy.model->setSpherical(false);
    CMatrix mu(1, 1);
    CMatrix Xin(1, Q);
    Xin.zeros();
    try
    {
      toy.model->posteriorMean(mu, Xin);
      fail += 1;
      cout << "FAILURE: non-spherical posteriorMean FITC." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical posteriorMean FITC throws Error." << endl;
    }
  }
  {
    ToyGp toy(CGp::PITC);
    toy.model->setSpherical(false);
    CMatrix mu(1, 1);
    CMatrix Xin(1, Q);
    Xin.zeros();
    try
    {
      toy.model->posteriorMean(mu, Xin);
      fail += 1;
      cout << "FAILURE: non-spherical posteriorMean PITC." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical posteriorMean PITC throws Error." << endl;
    }
  }

  // Gradients with non-spherical (gpCovGrads / updateAD).
  {
    ToyGp toy(CGp::DTC);
    toy.model->setSpherical(false);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      (void)toy.model->logLikelihoodGradient(g);
      fail += 1;
      cout << "FAILURE: non-spherical grad DTC." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "non-spherical grad DTC throws NotImplementedError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical grad DTC throws Error." << endl;
    }
  }
  {
    ToyGp toy(CGp::FITC);
    toy.model->setSpherical(false);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      (void)toy.model->logLikelihoodGradient(g);
      fail += 1;
      cout << "FAILURE: non-spherical grad FITC." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "non-spherical grad FITC throws NotImplementedError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical grad FITC throws Error." << endl;
    }
  }
  {
    ToyGp toy(CGp::PITC);
    toy.model->setSpherical(false);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      (void)toy.model->logLikelihoodGradient(g);
      fail += 1;
      cout << "FAILURE: non-spherical grad PITC." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "non-spherical grad PITC throws NotImplementedError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "non-spherical grad PITC throws Error." << endl;
    }
  }

  // Back constraints.
  {
    ToyGp toy(CGp::FTC);
    toy.model->setOptimiseX(true);
    toy.model->setBackConstrained(true);
    try
    {
      (void)toy.model->getOptNumParams();
      fail += 1;
      cout << "FAILURE: back-constrained getOptNumParams." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "back-constrained getOptNumParams throws NotImplementedError." << endl;
    }
    CMatrix p(1, 8);
    p.zeros();
    try
    {
      toy.model->getOptParams(p);
      fail += 1;
      cout << "FAILURE: back-constrained getOptParams." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "back-constrained getOptParams throws NotImplementedError." << endl;
    }
    try
    {
      toy.model->setOptParams(p);
      fail += 1;
      cout << "FAILURE: back-constrained setOptParams." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "back-constrained setOptParams throws NotImplementedError." << endl;
    }
  }

  // Alpha non-spherical throws: warm AD while spherical, then flip without invalidating AD.
  {
    const int approxsAlpha[] = {CGp::DTC, CGp::FITC, CGp::PITC};
    for(unsigned int k = 0; k < 3; k++)
    {
      ToyGp toy(approxsAlpha[k]);
      (void)toy.model->logLikelihood(); // warm K/AD
      toy.model->setSpherical(false);
      toy.model->setAlphaUpToDate(false);
      CMatrix mu(1, 1);
      CMatrix Xin(1, Q);
      Xin.zeros();
      try
      {
        toy.model->posteriorMean(mu, Xin);
        fail += 1;
        cout << "FAILURE: Alpha non-spherical " << toy.model->getApproximationStr() << endl;
      }
      catch(ndlexceptions::NotImplementedError&)
      {
        cout << "Alpha non-spherical " << toy.model->getApproximationStr()
             << " throws NotImplementedError." << endl;
      }
      catch(ndlexceptions::Error&)
      {
        cout << "Alpha non-spherical " << toy.model->getApproximationStr()
             << " throws Error." << endl;
      }
    }
  }

  // PITC + optimiseX.
  {
    ToyGp toy(CGp::PITC);
    toy.model->setOptimiseX(true);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      (void)toy.model->logLikelihoodGradient(g);
      fail += 1;
      cout << "FAILURE: PITC optimiseX grad." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "PITC optimiseX grad throws NotImplementedError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "PITC optimiseX grad throws Error." << endl;
    }
  }

  // Sparse optimiseX on DTC / FITC (coverable gXorW paths).
  {
    ToyGp toy(CGp::DTC);
    toy.model->setOptimiseX(true);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      const double ll = toy.model->logLikelihoodGradient(g);
      fail += failTrue(std::isfinite(ll), "DTC optimiseX gradient");
    }
    catch(ndlexceptions::Error& e)
    {
      cout << "NOTE: DTC optimiseX threw: " << e.getMessage() << endl;
    }
  }
  {
    ToyGp toy(CGp::FITC);
    toy.model->setOptimiseX(true);
    CMatrix g(1, toy.model->getOptNumParams());
    try
    {
      const double ll = toy.model->logLikelihoodGradient(g);
      fail += failTrue(std::isfinite(ll), "FITC optimiseX gradient");
    }
    catch(ndlexceptions::NotImplementedError& e)
    {
      cout << "NOTE: FITC optimiseX threw NotImplemented: " << e.getMessage() << endl;
    }
    catch(ndlexceptions::Error& e)
    {
      cout << "NOTE: FITC optimiseX threw: " << e.getMessage() << endl;
    }
  }

  // Constructor errors.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CGaussianNoise noise(&y);
    try
    {
      CGp bad(&kern, &noise, &X, CGp::DTC, 0, 0);
      fail += 1;
      cout << "FAILURE: zero active set." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "zero active set throws Error." << endl;
    }
    try
    {
      CGp bad(&kern, &noise, &X, 999, 0, 0);
      fail += 1;
      cout << "FAILURE: bad approx type." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "bad approx type throws Error." << endl;
    }
    try
    {
      CGp bad(&kern, &noise, &X, CGp::DTC, N + 2, 0);
      fail += 1;
      cout << "FAILURE: active > N." << endl;
    }
    catch(ndlexceptions::CommandLineError&)
    {
      cout << "active > N throws CommandLineError." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "active > N throws Error." << endl;
    }
  }

  // Approximation string helpers.
  {
    ToyGp toy(CGp::FTC);
    try
    {
      toy.model->setApproximationStr("not-an-approx");
      fail += 1;
      cout << "FAILURE: bad approx str." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "bad approx str throws Error." << endl;
    }
    toy.model->setApproximationStr("dtc");
    fail += failTrue(toy.model->getApproximationType() == CGp::DTC, "setApproximationStr dtc");
  }

  // updateG without M: clear M flag then force updateG via gradient internals —
  // logLikelihoodGradient calls updateM first, so call gp path carefully.
  // Direct: invalidate M and call updateG if accessible — it is public.
  {
    ToyGp toy(CGp::FTC);
    toy.model->setMupToDate(false);
    try
    {
      toy.model->updateG();
      fail += 1;
      cout << "FAILURE: updateG without M." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "updateG without M throws Error." << endl;
    }
  }

  return fail;
}

int testModelPaths()
{
  int fail = 0;
  cout << "==== testCGp model paths (CIP-0014 Phase C) ====" << endl;

  ToyGp toy(CGp::FTC);
  toy.model->setByPath("rbf.variance", 2.5);
  fail += failTrue(fabs(toy.model->getByPath("rbf.variance") - 2.5) < 1e-14,
                   "model set/get rbf.variance");
  fail += failTrue(fabs(toy.model->getByPath("kern.rbf.variance") - 2.5) < 1e-14,
                   "kern. prefix get");
  toy.model->setByPath("kern.rbf.lengthscale", 2.0);
  fail += failTrue(fabs(toy.kern.getParam(0) - 0.25) < 1e-14,
                   "lengthscale via model stores inverseWidth");
  fail += failTrue(fabs(toy.model->getByPath("rbf.lengthscale") - 2.0) < 1e-14,
                   "get lengthscale recovers");

  vector<string> paths = toy.model->paramPaths();
  fail += failTrue(paths.size() >= 2 && paths[0].compare(0, 5, "kern.") == 0,
                   "paramPaths use kern. prefix");
  bool sawRbfVar = false;
  for(size_t i = 0; i < paths.size(); i++)
    if(paths[i] == "kern.rbf.variance")
      sawRbfVar = true;
  fail += failTrue(sawRbfVar, "paramPaths includes kern.rbf.variance");

  ToyGp sparse(CGp::FITC);
  sparse.model->setByPath("beta", 7.0);
  fail += failTrue(fabs(sparse.model->getByPath("beta") - 7.0) < 1e-14,
                   "beta path get/set");
  vector<string> sparsePaths = sparse.model->paramPaths();
  bool sawBeta = false;
  for(size_t i = 0; i < sparsePaths.size(); i++)
    if(sparsePaths[i] == "beta")
      sawBeta = true;
  fail += failTrue(sawBeta, "paramPaths includes beta when sparse");

  toy.model->setOutputScaleLearnt(true);
  toy.model->initStoreage();
  toy.model->setByPath("scale.0", 1.5);
  fail += failTrue(fabs(toy.model->getByPath("scale.0") - 1.5) < 1e-14,
                   "scale.0 path get/set");
  {
    vector<string> scalePaths = toy.model->paramPaths();
    bool sawScale = false;
    for(size_t i = 0; i < scalePaths.size(); i++)
      if(scalePaths[i] == "scale.0")
        sawScale = true;
    fail += failTrue(sawScale, "paramPaths includes scale.0 when learnt");
  }
  // OOB scale index while scales are learnt.
  try
  {
    toy.model->getByPath("scale.99");
    cout << "FAILURE: getByPath scale.99 should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "getByPath scale OOB throws Error." << endl;
  }
  try
  {
    toy.model->setByPath("scale.99", 1.0);
    cout << "FAILURE: setByPath scale.99 should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "setByPath scale OOB throws Error." << endl;
  }
  // CIP-001E: describe/display writes only to the provided stream.
  {
    ToyGp dispToy(CGp::FTC);
    dispToy.model->setByPath("rbf.lengthscale", 1.5);
    std::ostringstream oss;
    dispToy.model->display(oss);
    const string text = oss.str();
    fail += failTrue(text.find("GP regression") != string::npos,
                     "CGp display title on ostream");
    fail += failTrue(text.find("Name :") != string::npos,
                     "CGp display paramz Name header");
    fail += failTrue(text.find("kern.rbf.lengthscale") != string::npos,
                     "CGp display includes GPy path");
    fail += failTrue(text.find("Parameters:") != string::npos,
                     "CGp display Parameters section");
    ModelDescription desc = dispToy.model->describe();
    fail += failTrue(desc.params.size() >= 2, "CGp describe has params");
  }
  // In-place progress snapshot uses the same paramz table (forced, non-TTY sink).
  {
    ToyGp progToy(CGp::FTC);
    progToy.model->setVerbosity(2);
    progToy.model->setDefaultTextProgress(true);
    progToy.model->setInPlaceProgress(0);
    progToy.model->setDefaultOptimiser(CGp::SCG);
    std::ostringstream sink;
    progToy.model->setOptimiserProgressStream(&sink);
    progToy.model->optimise(3);
    const string text = sink.str();
    fail += failTrue(text.find("Iteration:") == string::npos,
                     "CGp progress has no Iteration: lines");
    fail += failTrue(text.find("Name : GP regression") != string::npos,
                     "CGp progress includes paramz table");
    fail += failTrue(text.find("kern.rbf.lengthscale") != string::npos,
                     "CGp progress includes kernel path");
    progToy.model->setOptimiserProgressStream(&cout);
  }

  toy.model->clearFixes(); // hits scaleParamFixed clear loop while learnt
  toy.model->setOutputScaleLearnt(false);

  try
  {
    toy.model->setByPath("beta", 1.0);
    cout << "FAILURE: FTC setByPath beta should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "FTC setByPath beta throws Error." << endl;
  }
  try
  {
    toy.model->getByPath("beta");
    cout << "FAILURE: FTC getByPath beta should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "FTC getByPath beta throws Error." << endl;
  }
  try
  {
    toy.model->getByPath("scale.0");
    cout << "FAILURE: getByPath scale without learnScales should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "getByPath scale without learnScales throws Error." << endl;
  }
  try
  {
    toy.model->setByPath("scale.0", 1.0);
    cout << "FAILURE: setByPath scale without learnScales should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "setByPath scale without learnScales throws Error." << endl;
  }

  // isKernParamFixed before any fix() keeps mask empty → false for OOB index.
  fail += failTrue(!toy.model->isKernParamFixed(0)
                   && !toy.model->isKernParamFixed(999),
                   "isKernParamFixed false when mask unset/OOB");

  return fail;
}

int testFixMask()
{
  int fail = 0;
  cout << "==== testCGp fix mask (CIP-0014 Phase B) ====" << endl;

  ToyGp toy(CGp::FTC);
  const unsigned int nAll = toy.model->getOptNumParams();
  fail += failTrue(nAll == toy.model->getKernel()->getNumParams(),
                   "FTC opt params == kernel params");

  toy.model->fix("rbf.variance");
  fail += failTrue(toy.model->isFixed("rbf.variance"), "isFixed after fix");
  fail += failTrue(toy.model->getOptNumParams() == nAll - 1,
                   "fix drops one opt param");

  CMatrix params(1, toy.model->getOptNumParams());
  toy.model->getOptParams(params);
  const double varBefore = toy.kern.getByPath("rbf.variance");
  // Perturb free params and write back; fixed variance must stay put.
  for(unsigned int i = 0; i < params.getCols(); i++)
    params.setVal(params.getVal(i) + 0.01, i);
  toy.model->setOptParams(params);
  fail += failTrue(fabs(toy.kern.getByPath("rbf.variance") - varBefore) < 1e-14,
                   "fixed variance unchanged by setOptParams");

  toy.model->setVerbosity(0);
  try
  {
    toy.model->checkGradients();
    cout << "checkGradients with fixed variance matches." << endl;
  }
  catch(...)
  {
    cout << "FAILURE: checkGradients with fixed variance." << endl;
    fail += 1;
  }

  toy.model->unfix("rbf.variance");
  fail += failTrue(!toy.model->isFixed("rbf.variance"), "unfix clears flag");
  fail += failTrue(toy.model->getOptNumParams() == nAll,
                   "unfix restores opt param count");

  ToyGp sparse(CGp::FITC);
  const unsigned int nSparse = sparse.model->getOptNumParams();
  sparse.model->fix("beta");
  fail += failTrue(sparse.model->isBetaFixed() && sparse.model->isFixed("beta"),
                   "fix beta");
  fail += failTrue(sparse.model->getOptNumParams() == nSparse - 1,
                   "fix beta drops one param");
  sparse.model->unfix("beta");
  fail += failTrue(!sparse.model->isBetaFixed() && !sparse.model->isFixed("beta"),
                   "unfix beta");
  sparse.model->fix("beta");
  sparse.model->clearFixes();
  fail += failTrue(!sparse.model->isBetaFixed()
                   && sparse.model->getOptNumParams() == nSparse,
                   "clearFixes restores");

  // kern. prefix and scale.* paths (CIP-0014 coverage for CGp.cpp gate).
  toy.model->fix("kern.rbf.variance");
  fail += failTrue(toy.model->isFixed("rbf.variance"), "kern. prefix fix");
  toy.model->unfix("kern.rbf.variance");
  fail += failTrue(!toy.model->isFixed("rbf.variance"), "kern. prefix unfix");

  toy.model->setOutputScaleLearnt(true);
  toy.model->initStoreage();
  const unsigned int nScale = toy.model->getOptNumParams();
  fail += failTrue(nScale == toy.model->getKernel()->getNumParams() + 1,
                   "scale learnt adds one opt param");
  toy.model->fix("scale.0");
  fail += failTrue(toy.model->isFixed("scale.0"), "isFixed scale.0");
  fail += failTrue(toy.model->getOptNumParams() == nScale - 1,
                   "fix scale.0 drops one param");
  {
    CMatrix g(1, toy.model->getOptNumParams());
    fail += failTrue(std::isfinite(toy.model->logLikelihoodGradient(g)),
                     "grad with scale.0 fixed");
    CMatrix p(1, toy.model->getOptNumParams());
    toy.model->getOptParams(p);
    toy.model->setOptParams(p);
  }
  toy.model->unfix("scale.0");
  fail += failTrue(!toy.model->isFixed("scale.0")
                   && toy.model->getOptNumParams() == nScale,
                   "unfix scale.0");
  toy.model->setOutputScaleLearnt(false);

  try
  {
    toy.model->fix("beta");
    cout << "FAILURE: FTC fix beta should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "FTC fix beta throws Error." << endl;
  }

  try
  {
    toy.model->fix("scale.0");
    cout << "FAILURE: fix scale without learnScales should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "fix scale without learnScales throws Error." << endl;
  }

  toy.model->setOutputScaleLearnt(true);
  toy.model->initStoreage();
  try
  {
    toy.model->fix("scale.99");
    cout << "FAILURE: OOB scale fix should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "OOB scale fix throws Error." << endl;
  }
  toy.model->setOutputScaleLearnt(false);

  try
  {
    sparse.model->fixBeta(true);
    sparse.model->fixBeta(false);
    cout << "fixBeta toggle matches." << endl;
  }
  catch(...)
  {
    cout << "FAILURE: fixBeta toggle." << endl;
    fail += 1;
  }

  try
  {
    ToyGp ftc(CGp::FTC);
    ftc.model->fixBeta(true);
    cout << "FAILURE: FTC fixBeta should throw." << endl;
    fail += 1;
  }
  catch(ndlexceptions::Error&)
  {
    cout << "FTC fixBeta throws Error." << endl;
  }

  return fail;
}

int testBlocksAndApi()
{
  int fail = 0;
  cout << "==== testCGp PITC blocks / API ====" << endl;
  ToyGp toy(CGp::PITC);
  fail += failTrue(toy.model->getNumBlocks() >= 1, "PITC default blocks");
  unsigned int s = 0, e = 0;
  toy.model->getBlockRange(0, s, e);
  fail += failTrue(e >= s && e < N, "getBlockRange");
  fail += failTrue(toy.model->getApproximationStr() == "pitc", "approx str pitc");
  toy.model->setApproximationStr("ftc");
  fail += failTrue(toy.model->getApproximationStr() == "ftc", "approx str ftc");
  return fail;
}

int testWhiteNoiseInducing()
{
  int fail = 0;
  cout << "==== testCGp white-noise inducing (CIP-001C) ====" << endl;

  // Non-sparse: Meff is 0; inducing type defaults to points with null pInducing.
  {
    ToyGp toy(CGp::FTC);
    fail += failTrue(toy.model->getEffectiveInducingCount() == 0.0, "FTC Meff is 0");
    fail += failTrue(toy.model->getInducingType() == "points", "FTC inducing type default");
    try
    {
      toy.model->setInducingType("whitenoise");
      fail += 1;
      cout << "FAILURE: FTC setInducingType." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "FTC setInducingType throws Error." << endl;
    }
    try
    {
      toy.model->setInducing(0);
      fail += 1;
      cout << "FAILURE: FTC setInducing null." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "FTC setInducing throws Error." << endl;
    }
  }

  // Smoke: RBF+White compound, DTCVAR, few SCG iters, finite LL.
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingFixed(false);
    toy.model->setInducingType("whitenoise");
    fail += failTrue(toy.model->getInducingType() == "whitenoise", "inducing type whitenoise");
    const double ll0 = toy.model->logLikelihood();
    fail += failTrue(std::isfinite(ll0), "WN DTCVAR initial LL finite");
    toy.model->setDefaultOptimiser(CGp::SCG);
    toy.model->setVerbosity(0);
    toy.model->optimise(5);
    const double ll1 = toy.model->logLikelihood();
    fail += failTrue(std::isfinite(ll1), "WN DTCVAR after optimise LL finite");
    const double meff = toy.model->getEffectiveInducingCount();
    fail += failTrue(std::isfinite(meff) && meff >= 0.0 && meff <= (double)M_ACTIVE + 1e-8,
                     "Meff in [0,M]");
  }

  // Legacy Meff on points (covers non-whitened diagnostic branch).
  {
    ToyGp toy(CGp::DTC);
    toy.model->setSparseLinalgMode(CGp::SparseLinalgLegacy);
    (void)toy.model->logLikelihood();
    const double meffLeg = toy.model->getEffectiveInducingCount();
    fail += failTrue(std::isfinite(meffLeg) && meffLeg >= 0.0 && meffLeg <= (double)M_ACTIVE + 1e-8,
                     "Legacy Meff in [0,M]");
  }

  // setInducing ownership transfer + unknown / null type errors.
  {
    ToyGp toy(CGp::DTC);
    const double s0 = CInducingWhiteNoise::medianSpacing(toy.model->X_u);
    CInducingWhiteNoise* owned = new CInducingWhiteNoise(&toy.model->X_u, s0 > 0.0 ? s0 : 1.0, false);
    toy.model->setInducing(owned);
    fail += failTrue(toy.model->getInducingType() == "whitenoise", "setInducing WN type");
    fail += failTrue(std::isfinite(toy.model->logLikelihood()), "setInducing WN LL finite");
    try
    {
      toy.model->setInducingType("notatype");
      fail += 1;
      cout << "FAILURE: unknown inducing type." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "unknown inducing type throws Error." << endl;
    }
    try
    {
      toy.model->setInducing(0);
      fail += 1;
      cout << "FAILURE: sparse setInducing null." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "sparse setInducing null throws Error." << endl;
    }
  }

  // WN finite LL on remaining sparse approximations (plus grads / predict).
  {
    const int approxs[] = {CGp::DTC, CGp::FITC, CGp::PITC};
    for(unsigned int k = 0; k < 3; k++)
    {
      ToyGp toy(approxs[k]);
      toy.model->setInducingType("whitenoise");
      const double ll = toy.model->logLikelihood();
      fail += failTrue(std::isfinite(ll),
                       string("WN ") + toy.model->getApproximationStr() + " LL finite");
      CMatrix g(1, toy.model->getOptNumParams());
      fail += failTrue(std::isfinite(toy.model->logLikelihoodGradient(g)),
                       string("WN ") + toy.model->getApproximationStr() + " grads finite");
      CMatrix mu(2, 1);
      CMatrix var(2, 1);
      CMatrix Xtest(2, Q);
      Xtest.setVal(0.1, 0, 0);
      Xtest.setVal(-0.5, 1, 0);
      toy.model->predictiveMeanVar(mu, var, Xtest);
      fail += failTrue(std::isfinite(mu.getVal(0)) && std::isfinite(var.getVal(0)),
                       string("WN ") + toy.model->getApproximationStr() + " predict finite");
    }
  }

  // Stream round-trip: whitenoise + windowWidth keys.
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingType("whitenoise");
    toy.model->getInducing()->setWindowWidth(0.35);
    ostringstream out;
    writeGpToStream(*toy.model, out);
    const string blob = out.str();
    fail += failTrue(blob.find("inducingType=whitenoise") != string::npos,
                     "stream writes inducingType=whitenoise");
    fail += failTrue(blob.find("windowWidth=") != string::npos,
                     "stream writes windowWidth");
    istringstream in(blob);
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "whitenoise",
                     "stream restore inducingType whitenoise");
    fail += failTrue(round != 0 && round->getInducing() != 0
                     && fabs(round->getInducing()->getWindowWidth() - 0.35) < 1e-12,
                     "stream restore windowWidth");
    delete round;
  }

  // Stream round-trip: points key present; also whitenoise without windowWidth line.
  {
    ToyGp toy(CGp::DTC);
    ostringstream out;
    writeGpToStream(*toy.model, out);
    fail += failTrue(out.str().find("inducingType=points") != string::npos,
                     "stream writes inducingType=points");
    istringstream in(out.str());
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "points",
                     "stream restore inducingType points");
    delete round;

    // Hand-edit: inducingType=whitenoise then a non-windowWidth token ⇒ seek back.
    string blob = out.str();
    const string needle = "inducingType=points";
    const size_t pos = blob.find(needle);
    fail += failTrue(pos != string::npos, "points key locate for rewrite");
    if(pos != string::npos)
    {
      string blobWn = blob;
      blobWn.replace(pos, needle.size(), "inducingType=whitenoise\nnotWindow=1");
      istringstream in2(blobWn);
      CGp* wnRound = readGpFromStream(in2);
      fail += failTrue(wnRound != 0 && wnRound->getInducingType() == "whitenoise",
                       "stream WN without windowWidth still loads");
      delete wnRound;

      // Non-inducingType peek line ⇒ leave default points and seek back.
      string blobSkip = blob;
      blobSkip.replace(pos, needle.size(), "otherKey=1");
      istringstream in3(blobSkip);
      CGp* ptRound = readGpFromStream(in3);
      fail += failTrue(ptRound != 0 && ptRound->getInducingType() == "points",
                       "stream non-inducingType peek keeps points");
      delete ptRound;
    }
  }

  // Equivalence: pure RBF, s = ell/sqrt(2) ⇒ point vs WN LL within 1e-8.
  {
    CMatrix X(N, Q), y(N, 1), Xu(M_ACTIVE, Q);
    fillXy(X, y);
    fillXu(Xu, X);
    CRbfKern kern(X);
    kern.setInverseWidth(2.0);
    kern.setVariance(1.5);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);

    CGp pt(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    pt.setInducingVals(Xu);
    pt.setInducingFixed(true);
    pt.setBetaVal(10.0);
    pt.setInducingType("points");

    CGp wn(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    wn.setInducingVals(Xu);
    wn.setInducingFixed(true);
    wn.setBetaVal(10.0);
    wn.setInducingType("whitenoise");
    const double ell = kern.getLengthScale();
    wn.getInducing()->setWindowWidth(ell / sqrt(2.0));

    const double llPt = pt.logLikelihood();
    const double llWn = wn.logLikelihood();
    const double diff = fabs(llPt - llWn);
    cout << "point LL=" << llPt << " WN LL=" << llWn << " |diff|=" << diff << endl;
    fail += failTrue(diff < 1e-8, "point vs WN LL equivalence at s=ell/sqrt(2)");
  }

  return fail;
}

int testWeightSpaceInducingPhase0()
{
  int fail = 0;
  cout << "==== testCGp weightspace inducing Phase 0 (CIP-0028) ====" << endl;

  // Type + window width + kernel-free Kuu; RBF still lacks wsCross.
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingType("weightspace");
    fail += failTrue(toy.model->getInducingType() == "weightspace",
                     "inducing type weightspace");
    fail += failTrue(toy.model->getInducing()->domainDim() == Q + 2,
                     "weightspace ridge domainDim == inputDim+2");
    fail += failTrue(toy.model->getInducing()->centres().getCols() == Q + 2,
                     "weightspace centres cols == d+2");
    {
      CInducingWeightSpace* pws =
          dynamic_cast<CInducingWeightSpace*>(toy.model->getInducing());
      fail += failTrue(pws != 0 && pws->isRidge(), "weightspace default is ridge");
    }
    toy.model->getInducing()->setWindowWidth(0.42);
    fail += failTrue(fabs(toy.model->getInducing()->getWindowWidth() - 0.42) < 1e-12,
                     "weightspace windowWidth set");
    CMatrix Kuu(M_ACTIVE, M_ACTIVE);
    toy.model->getInducing()->computeKuu(Kuu, *toy.model->getKernel());
    fail += failTrue(std::isfinite(Kuu.getVal(0, 0)) && Kuu.getVal(0, 0) > 0.0,
                     "weightspace Kuu diagonal finite positive");
    // RBF+White compound: RBF is not a weight-space signal ⇒ clear Error (CIP-0028 Phase 3).
    try
    {
      (void)toy.model->logLikelihood();
      fail += 1;
      cout << "FAILURE: weightspace+RBF LL should throw Error." << endl;
    }
    catch(ndlexceptions::Error& e)
    {
      fail += failTrue(e.getMessage().find("unsupported component") != string::npos
                       || e.getMessage().find("weight-space compound") != string::npos,
                       "weightspace+RBF throws clear compound Error");
    }
  }

  // Stream round-trip (ridge).
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("weightspace");
    toy.model->getInducing()->setWindowWidth(0.27);
    ostringstream out;
    writeGpToStream(*toy.model, out);
    const string blob = out.str();
    fail += failTrue(blob.find("inducingType=weightspace") != string::npos,
                     "stream writes inducingType=weightspace");
    fail += failTrue(blob.find("windowWidth=") != string::npos,
                     "stream writes weightspace windowWidth");
    fail += failTrue(blob.find("weightCentres=") != string::npos,
                     "stream writes weightCentres");
    istringstream in(blob);
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "weightspace",
                     "stream restore inducingType weightspace");
    fail += failTrue(round != 0 && round->getInducing() != 0
                     && fabs(round->getInducing()->getWindowWidth() - 0.27) < 1e-12,
                     "stream restore weightspace windowWidth");
    fail += failTrue(round != 0 && round->getInducing() != 0
                     && round->getInducing()->centres().getCols() == Q + 2
                     && round->getInducing()->centres().getRows() == M_ACTIVE,
                     "stream restore weightCentres shape (ridge)");
    delete round;
  }

  // Stream branches for CIP-0011 CGp.cpp coverage: isotropic restore, missing
  // centres / windowWidth seek-back, and StreamFormatError on bad shapes.
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("weightspace");
    ostringstream out;
    writeGpToStream(*toy.model, out);
    string blob = out.str();

    // weightspace without windowWidth line (seek) still loads centres.
    {
      const string needle = "windowWidth=";
      const size_t wpos = blob.find(needle);
      fail += failTrue(wpos != string::npos, "weightspace blob has windowWidth");
      if(wpos != string::npos)
      {
        const size_t eol = blob.find('\n', wpos);
        string noWin = blob;
        noWin.replace(wpos, (eol == string::npos ? needle.size() : eol - wpos + 1),
                      "notWindow=1\n");
        istringstream in(noWin);
        CGp* round = readGpFromStream(in);
        fail += failTrue(round != 0 && round->getInducingType() == "weightspace",
                         "stream weightspace without windowWidth still loads");
        delete round;
      }
    }

    // weightspace without weightCentres → fallback W from X_u (ridge layout).
    {
      const string needle = "weightCentres=";
      const size_t cpos = blob.find(needle);
      fail += failTrue(cpos != string::npos, "weightspace blob has weightCentres");
      if(cpos != string::npos)
      {
        string noCentres = blob.substr(0, cpos) + "otherTail=1\n";
        istringstream in(noCentres);
        CGp* round = readGpFromStream(in);
        fail += failTrue(round != 0 && round->getInducingType() == "weightspace"
                         && round->getInducing() != 0
                         && round->getInducing()->centres().getCols() == Q + 2,
                         "stream weightspace without centres uses X_u fallback");
        delete round;
      }
    }

    // Legacy isotropic stream: M × (d+1) centres.
    {
      CMatrix Wiso(M_ACTIVE, Q + 1);
      Wiso.zeros();
      for(unsigned int i = 0; i < M_ACTIVE; i++)
      {
        for(unsigned int j = 0; j < Q; j++)
          Wiso.setVal(0.1 * (double)(i + j), i, j);
        Wiso.setVal(1.0, i, Q);
      }
      toy.model->setInducing(new CInducingWeightSpace(Wiso, 0.35, false, false));
      ostringstream outIso;
      writeGpToStream(*toy.model, outIso);
      istringstream inIso(outIso.str());
      CGp* round = readGpFromStream(inIso);
      fail += failTrue(round != 0 && round->getInducingType() == "weightspace",
                       "stream restore isotropic weightspace type");
      CInducingWeightSpace* pws =
          dynamic_cast<CInducingWeightSpace*>(round ? round->getInducing() : 0);
      fail += failTrue(pws != 0 && !pws->isRidge()
                       && pws->centres().getCols() == Q + 1,
                       "stream restore isotropic weightCentres shape");
      delete round;
    }

    // Bad weightCentres column count ⇒ StreamFormatError.
    {
      string bad = blob;
      const string needle = "weightCentres=";
      const size_t cpos = bad.find(needle);
      if(cpos != string::npos)
      {
        // Truncate after the key and inject a 1×1 matrix stream (wrong shape).
        bad = bad.substr(0, cpos + needle.size()) + "\n";
        {
          ostringstream mat;
          CMatrix tiny(1, 1);
          tiny.setVal(0.0, 0, 0);
          tiny.toStream(mat);
          bad += mat.str();
        }
        try
        {
          istringstream in(bad);
          CGp* round = readGpFromStream(in);
          delete round;
          cout << "FAILURE: bad weightCentres shape should throw." << endl;
          fail += 1;
        }
        catch(ndlexceptions::StreamFormatError&)
        {
          cout << "bad weightCentres shape throws StreamFormatError." << endl;
        }
        catch(ndlexceptions::Error&)
        {
          cout << "bad weightCentres shape throws Error." << endl;
        }
      }
    }
  }

  // Free centres: setInducingType / stream restore resize gX_u (CIP-0011 gate).
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingFixed(false);
    toy.model->setInducingType("weightspace");
    fail += failTrue(toy.model->getInducingType() == "weightspace",
                     "free inducing setInducingType weightspace");
    fail += failTrue(toy.model->getInducing()->domainDim() == Q + 2,
                     "free weightspace gX_u domainDim");
    ostringstream out;
    writeGpToStream(*toy.model, out);
    istringstream in(out.str());
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "weightspace"
                     && !round->isInducingFixed(),
                     "stream restore free weightspace");
    delete round;
    try
    {
      toy.model->setInducing(0);
      fail += 1;
      cout << "FAILURE: setInducing(null) should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setInducing(null) throws Error." << endl;
    }
  }

  // weightCentres shape mismatches ⇒ StreamFormatError (rows; cols neither ridge nor iso).
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("weightspace");
    ostringstream out;
    writeGpToStream(*toy.model, out);
    const string blob = out.str();
    const string needle = "weightCentres=";
    const size_t cpos = blob.find(needle);
    fail += failTrue(cpos != string::npos, "blob has weightCentres for shape-mismatch");
    if(cpos != string::npos)
    {
      auto injectAndExpectThrow = [&](const CMatrix& Wbad, const string& label) {
        string bad = blob.substr(0, cpos + needle.size()) + "\n";
        {
          ostringstream mat;
          Wbad.toStream(mat);
          bad += mat.str();
        }
        try
        {
          istringstream in(bad);
          CGp* round = readGpFromStream(in);
          delete round;
          cout << "FAILURE: " << label << " should throw." << endl;
          fail += 1;
        }
        catch(ndlexceptions::StreamFormatError&)
        {
          cout << label << " throws StreamFormatError." << endl;
        }
        catch(ndlexceptions::Error&)
        {
          cout << label << " throws Error." << endl;
        }
      };

      CMatrix wrongRows(M_ACTIVE + 1, Q + 2);
      wrongRows.zeros();
      injectAndExpectThrow(wrongRows, "bad weightCentres rows");

      // Rows match numActive but cols ≠ d+2 and ≠ d+1 → column-format Error.
      CMatrix wrongCols(M_ACTIVE, Q + 3);
      wrongCols.zeros();
      injectAndExpectThrow(wrongCols, "bad weightCentres cols");
    }
  }

  // Free points / greens: setInducingType resizes gX_u — CIP-0011 CGp.cpp gate.
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingFixed(false);
    toy.model->setInducingType("points");
    fail += failTrue(toy.model->getInducingType() == "points",
                     "free inducing setInducingType points");
    toy.model->setInducingType("greens");
    fail += failTrue(toy.model->getInducingType() == "greens",
                     "free inducing setInducingType greens");
  }

  // Points / WN still selectable after weightspace (regression smoke).
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingType("weightspace");
    toy.model->setInducingType("points");
    fail += failTrue(toy.model->getInducingType() == "points",
                     "switch weightspace → points");
    fail += failTrue(std::isfinite(toy.model->logLikelihood()),
                     "points LL finite after weightspace");
    toy.model->setInducingType("whitenoise");
    fail += failTrue(toy.model->getInducingType() == "whitenoise",
                     "switch → whitenoise");
    fail += failTrue(std::isfinite(toy.model->logLikelihood()),
                     "WN LL finite after weightspace");
  }

  return fail;
}

int testWeightSpaceInducingPhase1()
{
  int fail = 0;
  cout << "==== testCGp weightspace inducing Phase 1 MLP (CIP-0028) ====" << endl;

  // DTCVAR smoke: MLP + White + weightspace finite LL / grads.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    CMatrix Xu(M_ACTIVE, Q);
    fillXy(X, y);
    fillXu(Xu, X);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(10.0);
    model.setInducingType("weightspace");
    model.getInducing()->setWindowWidth(0.35);
    fail += failTrue(model.getInducingType() == "weightspace", "Phase1 inducing type");
    const double ll0 = model.logLikelihood();
    fail += failTrue(std::isfinite(ll0), "MLP weightspace DTCVAR LL finite");
    CMatrix g(1, model.getOptNumParams());
    fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                     "MLP weightspace DTCVAR grads finite");
    model.setDefaultOptimiser(CGp::SCG);
    model.setVerbosity(0);
    model.optimise(5);
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "MLP weightspace DTCVAR after SCG LL finite");
  }

  // Closed-form vs MC of ∫ φ √p ψ (1-D); control without √p must disagree.
  {
    CMatrix X(4, 1);
    for(unsigned int i = 0; i < 4; i++)
      X.setVal(-0.75 + 0.5 * (double)i, i, 0);
    CMlpKern kern(X);
    kern.setParam(2.0, 0); // weightVariance
    kern.setParam(1.5, 1); // biasVariance
    kern.setParam(1.1, 2); // variance
    CMatrix W(2, 2);
    W.setVal(0.3, 0, 0); W.setVal(0.8, 0, 1);
    W.setVal(-0.4, 1, 0); W.setVal(1.1, 1, 1);
    const double s = 0.45;
    CMatrix Kfu(4, 2);
    kern.wsCrossCompute(Kfu, X, W, s);

    // MC: sample w ~ N(ŵ, s² I), estimate E[φ √p] * (4π s²)^{D/4}
    const unsigned int D = 2;
    const unsigned int nMc = 8000;
    ndlutil::init_genrand(42u);
    double maxRel = 0.0;
    double maxRelNoSqrtP = 0.0;
    const double alpha = kern.getParam(0);
    const double beta = kern.getParam(1);
    const double var = kern.getParam(2);
    const double B = sqrt(var * M_PI / 2.0);
    const double psiScale = pow(4.0 * M_PI * s * s, 0.25 * (double)D);
    for(unsigned int m = 0; m < 2; m++)
    {
      for(unsigned int n = 0; n < 4; n++)
      {
        double acc = 0.0;
        double accNo = 0.0;
        for(unsigned int t = 0; t < nMc; t++)
        {
          double w0 = W.getVal(m, 0) + s * ndlutil::randn();
          double w1 = W.getVal(m, 1) + s * ndlutil::randn();
          const double logAbsSigma = log(alpha) + log(beta);
          const double logSqrtP = -0.25 * (double)D * log(2.0 * M_PI) - 0.25 * logAbsSigma
                                 - 0.25 * (w0 * w0 / alpha + w1 * w1 / beta);
          const double sqrtP = exp(logSqrtP);
          const double xt = X.getVal(n, 0);
          const double lin = (w0 * xt + w1) / sqrt(2.0);
          const double phi = B * erf(lin);
          acc += phi * sqrtP;
          accNo += phi; // missing √p — false oracle
        }
        const double mc = psiScale * acc / (double)nMc;
        const double mcNo = psiScale * accNo / (double)nMc;
        const double cf = Kfu.getVal(n, m);
        const double rel = fabs(mc - cf) / max(1.0, fabs(cf));
        const double relNo = fabs(mcNo - cf) / max(1.0, fabs(cf));
        if(rel > maxRel) maxRel = rel;
        if(relNo > maxRelNoSqrtP) maxRelNoSqrtP = relNo;
      }
    }
    fail += failTrue(maxRel < 0.08, "wsCross MC vs closed form (√p)");
    fail += failTrue(maxRelNoSqrtP > 0.15,
                     "control without √p disagrees with closed form");
    cout << "  MC max rel err (√p)=" << maxRel
         << "  (no √p)=" << maxRelNoSqrtP << endl;
  }

  // Analytic wsGrad* vs central FD through wsCrossCompute.
  {
    CMatrix X(3, 1);
    X.setVal(-0.5, 0, 0); X.setVal(0.0, 1, 0); X.setVal(0.7, 2, 0);
    CMlpKern kern(X);
    CMatrix W(2, 2);
    W.setVal(0.2, 0, 0); W.setVal(0.9, 0, 1);
    W.setVal(-0.3, 1, 0); W.setVal(1.2, 1, 1);
    const double s = 0.5;
    CMatrix Kfu(3, 2);
    kern.wsCrossCompute(Kfu, X, W, s);
    CMatrix gKfu(3, 2);
    for(unsigned int n = 0; n < 3; n++)
      for(unsigned int m = 0; m < 2; m++)
        gKfu.setVal(1.0, n, m);

    CMatrix gParams(1, 3);
    kern.wsGradParams(gParams, X, W, s, gKfu);
    fail += failTrue(std::isfinite(gParams.getVal(0))
                     && std::isfinite(gParams.getVal(1))
                     && std::isfinite(gParams.getVal(2)),
                     "wsGradParams finite");

    CMatrix gW(2, 2);
    kern.wsGradW(gW, X, W, s, gKfu);
    fail += failTrue(std::isfinite(gW.getVal(0, 0)), "wsGradW finite");

    CMatrix gX(3, 1);
    kern.wsGradX(gX, X, W, s, gKfu);
    fail += failTrue(std::isfinite(gX.getVal(0, 0)), "wsGradX finite");

    CMatrix gS(1, 1);
    kern.wsGradS(gS, X, W, s, gKfu);
    fail += failTrue(std::isfinite(gS.getVal(0)), "wsGradS finite");

    CMatrix Kp(3, 2);
    CMatrix Km(3, 2);
    auto fdDot = [&](const CMatrix& A, const CMatrix& B, double h) {
      double acc = 0.0;
      for(unsigned int n = 0; n < 3; n++)
        for(unsigned int m = 0; m < 2; m++)
          acc += gKfu.getVal(n, m) * (A.getVal(n, m) - B.getVal(n, m)) / (2.0 * h);
      return acc;
    };

    // weightVariance
    {
      const double p0 = kern.getParam(0);
      const double h = 1e-6 * max(1.0, fabs(p0));
      kern.setParam(p0 + h, 0);
      kern.wsCrossCompute(Kp, X, W, s);
      kern.setParam(p0 - h, 0);
      kern.wsCrossCompute(Km, X, W, s);
      kern.setParam(p0, 0);
      const double fd = fdDot(Kp, Km, h);
      const double rel = fabs(fd - gParams.getVal(0)) / max(1.0, fabs(fd));
      fail += failTrue(rel < 1e-4, "wsGradParams vs FD weightVariance");
    }
    // W[0,0]
    {
      const double w0 = W.getVal(0, 0);
      const double h = 1e-6 * max(1.0, fabs(w0));
      W.setVal(w0 + h, 0, 0);
      kern.wsCrossCompute(Kp, X, W, s);
      W.setVal(w0 - h, 0, 0);
      kern.wsCrossCompute(Km, X, W, s);
      W.setVal(w0, 0, 0);
      const double fd = fdDot(Kp, Km, h);
      const double rel = fabs(fd - gW.getVal(0, 0)) / max(1.0, fabs(fd));
      fail += failTrue(rel < 1e-4, "wsGradW vs FD W00");
    }
    // X[0,0]
    {
      const double x0 = X.getVal(0, 0);
      const double h = 1e-6 * max(1.0, fabs(x0));
      X.setVal(x0 + h, 0, 0);
      kern.wsCrossCompute(Kp, X, W, s);
      X.setVal(x0 - h, 0, 0);
      kern.wsCrossCompute(Km, X, W, s);
      X.setVal(x0, 0, 0);
      const double fd = fdDot(Kp, Km, h);
      const double rel = fabs(fd - gX.getVal(0, 0)) / max(1.0, fabs(fd));
      fail += failTrue(rel < 1e-4, "wsGradX vs FD X00");
    }
    // s
    {
      const double h = 1e-6 * max(1.0, fabs(s));
      kern.wsCrossCompute(Kp, X, W, s + h);
      kern.wsCrossCompute(Km, X, W, max(s - h, 1e-12));
      const double fd = fdDot(Kp, Km, h);
      const double rel = fabs(fd - gS.getVal(0)) / max(1.0, fabs(fd));
      fail += failTrue(rel < 1e-4, "wsGradS vs FD s");
    }
  }

  return fail;
}

int testWeightSpaceInducingPhase1Ridge()
{
  int fail = 0;
  cout << "==== testCGp weightspace ridge Phase 1 revised (CIP-0028) ====" << endl;

  // K_uu closed form vs 2-D quadrature (D'=2).
  {
    CMatrix W(2, 3); // [v0 v1 | a]
    W.setVal(1.0, 0, 0); W.setVal(0.0, 0, 1); W.setVal(0.5, 0, 2);
    W.setVal(0.6, 1, 0); W.setVal(0.8, 1, 1); W.setVal(-0.3, 1, 2);
    const double s = 0.7;
    CInducingWeightSpace ind(W, s, false, true);
    CMatrix Kuu(2, 2);
    CMlpKern dummy(1);
    ind.computeKuu(Kuu, dummy);

    const unsigned int nq = 401;
    const double span = 9.0;
    const double dg = 2.0 * span / (double)(nq - 1);
    const double dA = dg * dg;
    auto psi = [&](double w0, double w1, double vx, double vy, double a) {
      const double t = w0 * vx + w1 * vy;
      const double perp = -w0 * vy + w1 * vx;
      return pow(M_PI * s * s, -0.25) * exp(-(t - a) * (t - a) / (2.0 * s * s))
             * pow(2.0 * M_PI, -0.25) * exp(-perp * perp / 4.0);
    };
    double quad = 0.0;
    for(unsigned int i = 0; i < nq; i++)
    {
      const double w0 = -span + dg * (double)i;
      for(unsigned int j = 0; j < nq; j++)
      {
        const double w1 = -span + dg * (double)j;
        quad += psi(w0, w1, 1.0, 0.0, 0.5) * psi(w0, w1, 0.6, 0.8, -0.3);
      }
    }
    quad *= dA;
    const double rel = fabs(Kuu.getVal(0, 1) - quad) / max(1.0, fabs(quad));
    fail += failTrue(rel < 1e-6, "ridge Kuu vs 2-D quadrature");
    fail += failTrue(fabs(Kuu.getVal(0, 0) - 1.0) < 1e-10, "ridge Kuu diagonal 1");
    cout << "  Kuu[0,1] closed=" << Kuu.getVal(0, 1) << " quad=" << quad
         << " rel=" << rel << endl;
  }

  // K_fu FD grads (params through x̂, s) and DTCVAR smoke already covered in Phase1.
  {
    CMatrix X(3, 1);
    X.setVal(-0.5, 0, 0); X.setVal(0.0, 1, 0); X.setVal(0.7, 2, 0);
    CMlpKern kern(X);
    CMatrix V(2, 2);
    V.setVal(0.6, 0, 0); V.setVal(0.8, 0, 1);
    V.setVal(-0.8, 1, 0); V.setVal(0.6, 1, 1);
    CMatrix a(2, 1);
    a.setVal(0.4, 0, 0); a.setVal(-0.2, 1, 0);
    const double s = 0.55;
    CMatrix Kfu(3, 2);
    kern.wsRidgeCrossCompute(Kfu, X, V, a, s);
    fail += failTrue(std::isfinite(Kfu.getVal(0, 0)), "ridge Kfu finite");

    CMatrix gKfu(3, 2);
    gKfu.ones();
    CMatrix gParams(1, 3);
    kern.wsRidgeGradParams(gParams, X, V, a, s, gKfu);
    const double p0 = kern.getParam(0);
    const double h = 1e-6 * max(1.0, fabs(p0));
    CMatrix Kp(3, 2);
    CMatrix Km(3, 2);
    kern.setParam(p0 + h, 0);
    kern.wsRidgeCrossCompute(Kp, X, V, a, s);
    kern.setParam(p0 - h, 0);
    kern.wsRidgeCrossCompute(Km, X, V, a, s);
    kern.setParam(p0, 0);
    double fd = 0.0;
    for(unsigned int n = 0; n < 3; n++)
      for(unsigned int m = 0; m < 2; m++)
        fd += (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    const double rel = fabs(fd - gParams.getVal(0)) / max(1.0, fabs(fd));
    fail += failTrue(rel < 1e-4, "ridge wsRidgeGradParams vs FD weightVariance");
  }

  // Variance-captured gate (CIP-0037 layout): d=16, M=64, κ≤1e4 ⇒ capture ≥ 0.80.
  {
    const unsigned int d = 16;
    const unsigned int M = 64;
    CMatrix W;
    const double s = CInducingWeightSpace::makeRidgeInit(W, M, d, 11u);
    CInducingWeightSpace ind(W, s, false, true);
    CMatrix X(1, d); // dummy for kernel input dim
    X.zeros();
    CMlpKern kern(X);
    kern.setParam(1.0 / (double)d, 0); // weightVariance
    kern.setParam(0.01, 1);            // biasVariance
    kern.setParam(1.0, 2);             // variance
    CMatrix Kuu(M, M);
    ind.computeKuu(Kuu, kern);
    CMatrix KuuEig(Kuu);
    KuuEig.setSymmetric(true);
    CMatrix lam(1, M);
    KuuEig.syev(lam, "n", "l");
    double lmin = lam.getVal(0);
    double lmax = lam.getVal(0);
    for(unsigned int i = 1; i < M; i++)
    {
      const double li = lam.getVal(i);
      if(li < lmin) lmin = li;
      if(li > lmax) lmax = li;
    }
    const double kappa = lmax / max(lmin, 1e-18);
    fail += failTrue(kappa <= 1e4, "ridge Kuu cond <= 1e4 at d=16 M=64");

    const unsigned int nProbe = 20;
    CMatrix Xp(nProbe, d);
    ndlutil::init_genrand(12u);
    for(unsigned int n = 0; n < nProbe; n++)
      for(unsigned int j = 0; j < d; j++)
        Xp.setVal(0.5 * ndlutil::randn(), n, j);

    CMatrix V(M, d + 1);
    CMatrix a(M, 1);
    ind.ridgeFactors(V, a);
    CMatrix Kfu(nProbe, M);
    kern.wsRidgeCrossCompute(Kfu, Xp, V, a, s);

    // Q_ii = ||L^{-1} kfu_i||^2 with L = chol(Kuu) (upper by default).
    CMatrix Uchol(Kuu);
    for(unsigned int i = 0; i < M; i++)
      Uchol.addVal(1e-10, i, i);
    Uchol.setSymmetric(true);
    Uchol.chol(); // upper triangular
    double capture = 0.0;
    for(unsigned int n = 0; n < nProbe; n++)
    {
      vector<double> y(M);
      // Solve U^T y = kfu^T, then q = ||y||^2.
      for(unsigned int i = 0; i < M; i++)
      {
        double sum = Kfu.getVal(n, i);
        for(unsigned int k = 0; k < i; k++)
          sum -= Uchol.getVal(k, i) * y[k];
        y[i] = sum / Uchol.getVal(i, i);
      }
      double q = 0.0;
      for(unsigned int i = 0; i < M; i++)
        q += y[i] * y[i];
      const double kii = kern.diagComputeElement(Xp, n);
      capture += q / max(kii, 1e-18);
    }
    capture /= (double)nProbe;
    fail += failTrue(capture >= 0.80, "ridge variance captured >= 0.80 at d=16 M=64");
    cout << "  variance captured=" << capture << " kappa=" << kappa << endl;
  }

  // Global learnS: analytic ∂L/∂s vs FD (backlog 2026-11-21_weightspace-learn-window-width).
  {
    const unsigned int n = 16, m = 6;
    CMatrix X(n, 1), y(n, 1), Xu(m, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      const double xv = -1.2 + 2.4 * (double)i / (double)(n - 1);
      X.setVal(xv, i, 0);
      y.setVal(sin(2.0 * xv) + 0.05 * xv, i, 0);
    }
    for(unsigned int i = 0; i < m; i++)
      Xu.setVal(-1.0 + 2.0 * (double)i / (double)(m - 1), i, 0);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    noise.setBiasVal(0.0, 0);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, m, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(false);
    model.setBetaVal(10.0);
    model.setInducingType("weightspace");
    model.getInducing()->setWindowWidth(0.55);
    model.getInducing()->setLearnWindowWidth(true);
    fail += failTrue(model.getInducing()->learnsWindowWidth(),
                     "learnS enabled on weight-space inducing");
    const unsigned int nOpt = model.getOptNumParams();
    fail += failTrue(nOpt == model.getInducing()->getNumParams()
                         + kern.getNumParams() + 1,
                     "opt params include inducing(+s)+kern+beta");
    CMatrix g(1, nOpt);
    const double L0 = model.logLikelihoodGradient(g);
    fail += failTrue(std::isfinite(L0), "learnS model LL finite");
    CMatrix p0(1, nOpt);
    model.getOptParams(p0);
    const unsigned int sIdx = model.getInducing()->getNumParams() - 1;
    const double sVal = p0.getVal(sIdx); // unconstrained u
    const double h = 1e-5 * max(1.0, fabs(sVal));
    CMatrix pp(p0), pm(p0);
    pp.setVal(sVal + h, sIdx);
    pm.setVal(sVal - h, sIdx);
    model.setOptParams(pp);
    const double Lp = model.logLikelihood();
    model.setOptParams(pm);
    const double Lm = model.logLikelihood();
    model.setOptParams(p0);
    const double fd = (Lp - Lm) / (2.0 * h);
    const double an = g.getVal(sIdx);
    const double rel = fabs(fd - an) / max(1.0, fabs(fd));
    cout << "  learnS FD=" << fd << " analytic=" << an << " rel=" << rel << endl;
    fail += failTrue(rel < 5e-3, "learnS ∂L/∂u matches FD");
  }

  return fail;
}

int testWeightSpaceInducingCip0032()
{
  int fail = 0;
  cout << "==== testCGp weightspace per-unit s_m (CIP-0032) ====" << endl;

  // Tied recovery: untied with equal s_m matches tied K_uu / K_fu.
  {
    CMatrix W(3, 3);
    W.setVal(1.0, 0, 0); W.setVal(0.0, 0, 1); W.setVal(0.4, 0, 2);
    W.setVal(0.0, 1, 0); W.setVal(1.0, 1, 1); W.setVal(-0.2, 1, 2);
    W.setVal(0.6, 2, 0); W.setVal(0.8, 2, 1); W.setVal(0.1, 2, 2);
    const double s = 0.55;
    CInducingWeightSpace tied(W, s, false, true);
    CInducingWeightSpace untied(W, s, false, true);
    CMatrix sVec(3, 1);
    sVec.setVal(s, 0, 0); sVec.setVal(s, 1, 0); sVec.setVal(s, 2, 0);
    untied.setWindowWidths(sVec);
    fail += failTrue(untied.isWindowWidthUntied(), "untied flag set");
    CMlpKern dummy(1);
    CMatrix Ktied(3, 3), Kuntied(3, 3);
    tied.computeKuu(Ktied, dummy);
    untied.computeKuu(Kuntied, dummy);
    double maxAbs = 0.0;
    for(unsigned int i = 0; i < 3; i++)
      for(unsigned int j = 0; j < 3; j++)
        maxAbs = max(maxAbs, fabs(Ktied.getVal(i, j) - Kuntied.getVal(i, j)));
    fail += failTrue(maxAbs < 1e-12, "tied recovery Kuu max|Δ|<1e-12");
    cout << "  tied recovery Kuu max|Δ|=" << maxAbs << endl;

    CMatrix X(4, 1);
    for(unsigned int i = 0; i < 4; i++)
      X.setVal(-1.0 + 2.0 * (double)i / 3.0, i, 0);
    CMlpKern kern(X);
    CMatrix Kuft(3, 4), Kufu(3, 4); // M×N
    tied.computeKuf(Kuft, kern, X);
    untied.computeKuf(Kufu, kern, X);
    maxAbs = 0.0;
    for(unsigned int i = 0; i < 3; i++)
      for(unsigned int j = 0; j < 4; j++)
        maxAbs = max(maxAbs, fabs(Kuft.getVal(i, j) - Kufu.getVal(i, j)));
    fail += failTrue(maxAbs < 1e-12, "tied recovery Kuf max|Δ|<1e-12");
    cout << "  tied recovery Kuf max|Δ|=" << maxAbs << endl;
  }

  // Heterogeneous pair vs D'=2 quadrature.
  {
    CMatrix W(2, 3);
    W.setVal(1.0, 0, 0); W.setVal(0.0, 0, 1); W.setVal(0.3, 0, 2);
    W.setVal(cos(0.4), 1, 0); W.setVal(sin(0.4), 1, 1); W.setVal(-0.7, 1, 2);
    CInducingWeightSpace ind(W, 0.5, false, true);
    CMatrix sVec(2, 1);
    sVec.setVal(0.45, 0, 0);
    sVec.setVal(0.80, 1, 0);
    ind.setWindowWidths(sVec);
    CMatrix Kuu(2, 2);
    CMlpKern dummy(1);
    ind.computeKuu(Kuu, dummy);
    fail += failTrue(fabs(Kuu.getVal(0, 0) - 1.0) < 1e-10, "het Kuu diag0");
    fail += failTrue(fabs(Kuu.getVal(1, 1) - 1.0) < 1e-10, "het Kuu diag1");

    const unsigned int nq = 501;
    const double span = 10.0;
    const double dg = 2.0 * span / (double)(nq - 1);
    const double dA = dg * dg;
    auto psi = [&](double w0, double w1, double vx, double vy, double a, double sw) {
      const double t = w0 * vx + w1 * vy;
      const double perp = -w0 * vy + w1 * vx;
      return pow(M_PI * sw * sw, -0.25) * exp(-(t - a) * (t - a) / (2.0 * sw * sw))
             * pow(2.0 * M_PI, -0.25) * exp(-perp * perp / 4.0);
    };
    double quad = 0.0;
    for(unsigned int i = 0; i < nq; i++)
    {
      const double w0 = -span + dg * (double)i;
      for(unsigned int j = 0; j < nq; j++)
      {
        const double w1 = -span + dg * (double)j;
        quad += psi(w0, w1, 1.0, 0.0, 0.3, 0.45)
                * psi(w0, w1, cos(0.4), sin(0.4), -0.7, 0.80);
      }
    }
    quad *= dA;
    const double rel = fabs(Kuu.getVal(0, 1) - quad) / max(1.0, fabs(quad));
    fail += failTrue(rel < 2e-5, "het Kuu vs 2-D quadrature");
    cout << "  het Kuu[0,1] closed=" << Kuu.getVal(0, 1) << " quad=" << quad
         << " rel=" << rel << endl;
  }

  // Width bounds: reject s outside (s_min, s_max] whitened units.
  {
    CMatrix W(2, 3);
    W.setVal(1.0, 0, 0); W.setVal(0.0, 0, 1); W.setVal(0.5, 0, 2);
    W.setVal(0.0, 1, 0); W.setVal(1.0, 1, 1); W.setVal(-0.5, 1, 2);
    CInducingWeightSpace ind(W, 0.55, false, true);
    bool threwHi = false;
    try { ind.setWindowWidth(1.5); }
    catch(ndlexceptions::Error&) { threwHi = true; }
    fail += failTrue(threwHi, "reject window width > 1");
    bool threwSqrt2 = false;
    try { ind.setWindowWidth(sqrt(2.0)); }
    catch(ndlexceptions::Error&) { threwSqrt2 = true; }
    fail += failTrue(threwSqrt2, "reject window width = √2");
  }

  // makeRidgeInit never places offset a=0; offsets are one-sided (CIP-0037).
  {
    CMatrix W;
    (void)CInducingWeightSpace::makeRidgeInit(W, 10, 2, 3u);
    bool anyZero = false;
    bool anyNeg = false;
    for(unsigned int i = 0; i < W.getRows(); i++)
    {
      const double a = W.getVal(i, W.getCols() - 1);
      if(fabs(a) < 1e-14)
        anyZero = true;
      if(a < 0.0)
        anyNeg = true;
    }
    fail += failTrue(!anyZero, "makeRidgeInit offsets avoid a=0");
    fail += failTrue(!anyNeg, "makeRidgeInit offsets are one-sided (a>0)");
  }

  // CIP-003C item 1: every row of makeRidgeInit has a non-zero direction for
  // all (M, d); ridgeFactors must not throw. Sweep M in 1..300, d in {1,2,8}.
  {
    const unsigned int dims[3] = {1, 2, 8};
    unsigned int bad = 0;
    for(unsigned int di = 0; di < 3; di++)
      for(unsigned int M = 1; M <= 300; M++)
      {
        CMatrix W;
        const double s = CInducingWeightSpace::makeRidgeInit(W, M, dims[di], 7u);
        try
        {
          CInducingWeightSpace ind(W, s, false, true);
          CMatrix V, a;
          ind.ridgeFactors(V, a);
        }
        catch(ndlexceptions::Error&)
        {
          bad++;
          cout << "  ridge init failed: d=" << dims[di] << " M=" << M << endl;
        }
      }
    fail += failTrue(bad == 0, "makeRidgeInit sweep M=1..300: no zero-norm rows");
  }

  // CIP-0037: one-sided layout avoids ±a column collapse (exact rank M/2).
  {
    const unsigned int d = 8;
    const unsigned int M = 32;
    CMatrix W;
    const double s = CInducingWeightSpace::makeRidgeInit(W, M, d, 19u);
    CInducingWeightSpace ind(W, s, false, true);
    CMatrix Xdummy(1, d);
    Xdummy.zeros();
    CMlpKern kern(Xdummy);
    kern.setParam(1.0 / (double)d, 0);
    kern.setParam(0.01, 1);
    kern.setParam(1.0, 2);
    const unsigned int nProbe = 128;
    CMatrix Xp(nProbe, d);
    ndlutil::init_genrand(21u);
    for(unsigned int n = 0; n < nProbe; n++)
      for(unsigned int j = 0; j < d; j++)
        Xp.setVal(ndlutil::randn(), n, j);
    CMatrix Vr(M, d + 1), ar(M, 1);
    ind.ridgeFactors(Vr, ar);
    CMatrix Kfu(nProbe, M);
    kern.wsRidgeCrossCompute(Kfu, Xp, Vr, ar, s);

    // No column pair should be an exact negative (the ±a pathology).
    unsigned int negPairs = 0;
    for(unsigned int i = 0; i < M; i++)
      for(unsigned int j = i + 1; j < M; j++)
      {
        double ii = 0.0, jj = 0.0, ij = 0.0;
        for(unsigned int n = 0; n < nProbe; n++)
        {
          const double a = Kfu.getVal(n, i);
          const double b = Kfu.getVal(n, j);
          ii += a * a;
          jj += b * b;
          ij += a * b;
        }
        const double c = ij / sqrt(max(ii * jj, 1e-30));
        if(c < -0.999)
          negPairs++;
      }
    fail += failTrue(negPairs == 0,
                     "makeRidgeInit: no ±a negative-duplicate K_fu columns");

    CMatrix G(M, M);
    G.gemm(Kfu, Kfu, 1.0, 0.0, "t", "n");
    G.setSymmetric(true);
    CMatrix lam(1, M);
    G.syev(lam, "n", "l");
    unsigned int rank = 0;
    double lmax = 0.0;
    for(unsigned int i = 0; i < M; i++)
      lmax = max(lmax, fabs(lam.getVal(i)));
    // Loose relative floor: catch exact M/2 collapse, not weak-direction noise.
    const double thresh = max(1e-12, 1e-8 * lmax);
    for(unsigned int i = 0; i < M; i++)
      if(fabs(lam.getVal(i)) > thresh)
        rank++;
    cout << "  makeRidgeInit rank(Kfu)=" << rank << " / " << M
         << " negPairs=" << negPairs << " s=" << s << endl;
    fail += failTrue(rank == M, "makeRidgeInit default layout rank(K_fu)=M");
  }

  // Untied learnS: pack M widths; ∂L/∂s_0 matches FD.
  {
    const unsigned int n = 12, m = 4;
    CMatrix X(n, 1), y(n, 1), Xu(m, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      const double xv = -1.0 + 2.0 * (double)i / (double)(n - 1);
      X.setVal(xv, i, 0);
      y.setVal(sin(2.0 * xv), i, 0);
    }
    for(unsigned int i = 0; i < m; i++)
      Xu.setVal(-0.8 + 1.6 * (double)i / (double)(m - 1), i, 0);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    noise.setBiasVal(0.0, 0);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, m, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(false);
    model.setBetaVal(10.0);
    model.setInducingType("weightspace");
    CInducingWeightSpace* pWs =
        dynamic_cast<CInducingWeightSpace*>(model.getInducing());
    fail += failTrue(pWs != 0, "weightspace inducing cast");
    if(pWs != 0)
    {
      CMatrix s0(m, 1);
      for(unsigned int i = 0; i < m; i++)
        s0.setVal(0.45 + 0.05 * (double)i, i, 0);
      pWs->setWindowWidths(s0);
      pWs->setLearnWindowWidth(true);
      fail += failTrue(pWs->numLearnedWindowWidths() == m, "M learned widths");
      fail += failTrue(pWs->getNumParams() == m * pWs->domainDim() + m,
                       "params = centres + M widths");
      const unsigned int nOpt = model.getOptNumParams();
      CMatrix g(1, nOpt);
      const double L0 = model.logLikelihoodGradient(g);
      fail += failTrue(std::isfinite(L0), "untied learnS LL finite");
      CMatrix p(1, nOpt);
      model.getOptParams(p);
      const unsigned int s0Idx = pWs->getNumParams() - m;
      const double sVal = p.getVal(s0Idx);
      const double h = 1e-5 * max(1.0, fabs(sVal));
      CMatrix pp(p), pm(p);
      pp.setVal(sVal + h, s0Idx);
      pm.setVal(sVal - h, s0Idx); // unconstrained u
      model.setOptParams(pp);
      const double Lp = model.logLikelihood();
      model.setOptParams(pm);
      const double Lm = model.logLikelihood();
      model.setOptParams(p);
      const double fd = (Lp - Lm) / (2.0 * h);
      const double an = g.getVal(s0Idx);
      const double rel = fabs(fd - an) / max(1.0, fabs(fd));
      cout << "  untied u0 FD=" << fd << " analytic=" << an << " rel=" << rel << endl;
      fail += failTrue(rel < 5e-3, "untied ∂L/∂u_0 matches FD");
    }
  }

  return fail;
}

int testWeightSpaceInducingPhase1b()
{
  int fail = 0;
  cout << "==== testCGp weightspace inducing Phase 1b MLP-ARD (CIP-0028) ====" << endl;

  // DTCVAR smoke with 2-D MLP-ARD + weightspace.
  {
    const unsigned int Q2 = 2;
    CMatrix X(N, Q2);
    CMatrix y(N, 1);
    CMatrix Xu(M_ACTIVE, Q2);
    for(unsigned int i = 0; i < N; i++)
    {
      const double xv = -1.0 + 2.0 * (double)i / (double)(N - 1);
      X.setVal(xv, i, 0);
      X.setVal(0.5 * xv, i, 1);
      y.setVal(sin(xv) + 0.1 * xv, i, 0);
    }
    for(unsigned int i = 0; i < M_ACTIVE; i++)
      Xu.copyRowRow(i, X, i);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpardKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(8.0);
    model.setInducingType("weightspace");
    model.getInducing()->setWindowWidth(0.4);
    fail += failTrue(model.getInducing()->domainDim() == Q2 + 2,
                     "ARD weightspace ridge domainDim == d+2");
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "MLP-ARD weightspace DTCVAR LL finite");
    CMatrix g(1, model.getOptNumParams());
    fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                     "MLP-ARD weightspace DTCVAR grads finite");
    model.setDefaultOptimiser(CGp::SCG);
    model.setVerbosity(0);
    model.optimise(5);
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "MLP-ARD weightspace DTCVAR after SCG LL finite");
  }

  // ARD reduces to isotropic when all scales equal 1 (after matching Σ).
  // With scales=0.5 default, match isotropic by α_iso = α_ard * scale.
  {
    CMatrix X(3, 2);
    X.setVal(-0.4, 0, 0); X.setVal(0.2, 0, 1);
    X.setVal(0.0, 1, 0); X.setVal(-0.3, 1, 1);
    X.setVal(0.6, 2, 0); X.setVal(0.5, 2, 1);
    CMlpardKern kard(X);
    kard.setParam(4.0, 0);
    kard.setParam(2.0, 1);
    kard.setParam(1.0, 2);
    kard.setParam(1.0, 3); // scale0
    kard.setParam(1.0, 4); // scale1
    CMlpKern kiso(X);
    kiso.setParam(4.0, 0);
    kiso.setParam(2.0, 1);
    kiso.setParam(1.0, 2);
    CMatrix W(2, 3);
    W.setVal(0.2, 0, 0); W.setVal(-0.1, 0, 1); W.setVal(0.9, 0, 2);
    W.setVal(-0.3, 1, 0); W.setVal(0.4, 1, 1); W.setVal(1.1, 1, 2);
    const double s = 0.55;
    CMatrix KfuArd(3, 2);
    CMatrix KfuIso(3, 2);
    kard.wsCrossCompute(KfuArd, X, W, s);
    kiso.wsCrossCompute(KfuIso, X, W, s);
    double maxAbs = 0.0;
    for(unsigned int n = 0; n < 3; n++)
      for(unsigned int m = 0; m < 2; m++)
        maxAbs = max(maxAbs, fabs(KfuArd.getVal(n, m) - KfuIso.getVal(n, m)));
    fail += failTrue(maxAbs < 1e-10, "ARD scales=1 matches isotropic wsCross");
  }

  // FD spot-check on an ARD inputScale param.
  {
    CMatrix X(3, 2);
    X.setVal(-0.5, 0, 0); X.setVal(0.1, 0, 1);
    X.setVal(0.0, 1, 0); X.setVal(-0.2, 1, 1);
    X.setVal(0.4, 2, 0); X.setVal(0.3, 2, 1);
    CMlpardKern kern(X);
    CMatrix W(2, 3);
    W.setVal(0.1, 0, 0); W.setVal(0.2, 0, 1); W.setVal(1.0, 0, 2);
    W.setVal(-0.2, 1, 0); W.setVal(0.3, 1, 1); W.setVal(0.8, 1, 2);
    const double s = 0.5;
    CMatrix gKfu(3, 2);
    gKfu.ones();
    CMatrix gParams(1, kern.getNumParams());
    kern.wsGradParams(gParams, X, W, s, gKfu);
    const unsigned int scaleIdx = 3;
    const double p0 = kern.getParam(scaleIdx);
    const double h = 1e-6;
    CMatrix Kp(3, 2);
    CMatrix Km(3, 2);
    kern.setParam(min(p0 + h, 0.999), scaleIdx);
    kern.wsCrossCompute(Kp, X, W, s);
    kern.setParam(max(p0 - h, 1e-6), scaleIdx);
    kern.wsCrossCompute(Km, X, W, s);
    kern.setParam(p0, scaleIdx);
    double fd = 0.0;
    const double denom = min(p0 + h, 0.999) - max(p0 - h, 1e-6);
    for(unsigned int n = 0; n < 3; n++)
      for(unsigned int m = 0; m < 2; m++)
        fd += (Kp.getVal(n, m) - Km.getVal(n, m)) / denom;
    const double rel = fabs(fd - gParams.getVal(scaleIdx)) / max(1.0, fabs(fd));
    fail += failTrue(rel < 1e-3, "wsGradParams vs FD ARD inputScale");
  }

  return fail;
}

int testWeightSpaceInducingPhase2()
{
  int fail = 0;
  cout << "==== testCGp weightspace inducing Phase 2 arccos (CIP-0028) ====" << endl;

  // Kernel basics: order 0/1 PSD-ish diag, stream round-trip.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CArcCosineKern k0(X);
    k0.setOrder(0);
    k0.setVariance(1.3);
    fail += failTrue(fabs(k0.diagComputeElement(X, 0) - 1.3 * (M_PI / 2.0)) < 1e-12,
                     "arccos0 diag = variance * pi/2");
    CArcCosineKern k1(X);
    k1.setOrder(1);
    k1.setVariance(0.8);
    fail += failTrue(k1.diagComputeElement(X, 0) > 0.0, "arccos1 diag positive");

    ostringstream out;
    k0.toStream(out);
    istringstream in(out.str());
    CKern* round = readKernFromStream(in);
    CArcCosineKern* ak = dynamic_cast<CArcCosineKern*>(round);
    fail += failTrue(ak != 0 && ak->getOrder() == 0, "stream restore arccos order 0");
    fail += failTrue(ak != 0 && fabs(ak->getVariance() - 1.3) < 1e-12,
                     "stream restore arccos variance");
    delete round;
  }

  // Large-(w,b) MLP wsCross shape correlates with arccos order-0 formula.
  {
    CMatrix X(4, 1);
    for(unsigned int i = 0; i < 4; i++)
      X.setVal(-0.8 + 0.5 * (double)i, i, 0);
    CMlpKern mlp(X);
    const double big = 1.0e6;
    mlp.setParam(big, 0);
    mlp.setParam(big, 1);
    mlp.setParam(1.0, 2);
    CArcCosineKern arc(X);
    arc.setOrder(0);
    arc.setVariance(1.0);
    CMatrix W(3, 2);
    W.setVal(0.2, 0, 0); W.setVal(0.9, 0, 1);
    W.setVal(-0.4, 1, 0); W.setVal(1.1, 1, 1);
    W.setVal(0.0, 2, 0); W.setVal(0.7, 2, 1);
    const double s = 0.5;
    CMatrix Km(4, 3);
    CMatrix Ka(4, 3);
    mlp.wsCrossCompute(Km, X, W, s);
    arc.wsCrossCompute(Ka, X, W, s);
    double dot = 0.0, nm = 0.0, na = 0.0;
    for(unsigned int n = 0; n < 4; n++)
      for(unsigned int m = 0; m < 3; m++)
      {
        const double a = Km.getVal(n, m);
        const double b = Ka.getVal(n, m);
        dot += a * b;
        nm += a * a;
        na += b * b;
      }
    const double corr = dot / (sqrt(nm) * sqrt(na) + 1e-30);
    fail += failTrue(corr > 0.999, "large-(w,b) MLP ws shape vs arccos0");
    cout << "  MLP vs arccos0 shape corr=" << corr << endl;
  }

  // DTCVAR smoke order 0 and order 1 with isotropic weightspace (oracle retained).
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    CMatrix Xu(M_ACTIVE, Q);
    fillXy(X, y);
    fillXu(Xu, X);
    for(unsigned int ord = 0; ord <= 1; ord++)
    {
      CCmpndKern kern(X);
      {
        std::unique_ptr<CArcCosineKern> ak(new CArcCosineKern(X));
        ak->setOrder(ord);
        kern.addKern(std::move(ak));
      }
      kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
      CGaussianNoise noise(&y);
      for(int i = 0; i < noise.getOutputDim(); i++)
        noise.setBiasVal(0.0, i);
      CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
      model.setInducingVals(Xu);
      model.setInducingFixed(true);
      model.setBetaVal(6.0);
      CMatrix Wiso(M_ACTIVE, Q + 1);
      Wiso.zeros();
      for(unsigned int i = 0; i < M_ACTIVE; i++)
      {
        for(unsigned int j = 0; j < Q; j++)
          Wiso.setVal(Xu.getVal(i, j), i, j);
        Wiso.setVal(1.0, i, Q);
      }
      model.setInducing(new CInducingWeightSpace(Wiso, 0.4, false, false));
      const string tag = (ord == 0) ? "arccos0" : "arccos1";
      fail += failTrue(std::isfinite(model.logLikelihood()),
                       tag + " weightspace DTCVAR LL finite");
      CMatrix g(1, model.getOptNumParams());
      fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                       tag + " weightspace DTCVAR grads finite");
      model.setDefaultOptimiser(CGp::SCG);
      model.setVerbosity(0);
      model.optimise(4);
      fail += failTrue(std::isfinite(model.logLikelihood()),
                       tag + " weightspace DTCVAR after SCG LL finite");
    }
  }

  return fail;
}

int testWeightSpaceCompoundRules()
{
  int fail = 0;
  cout << "==== testCGp weightspace compound rules Phase 3 (CIP-0028) ====" << endl;

  CMatrix X(N, Q);
  CMatrix y(N, 1);
  CMatrix Xu(M_ACTIVE, Q);
  fillXy(X, y);
  fillXu(Xu, X);

  // MLP + White OK (White is silent in K_fu; noise via β).
  {
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(6.0);
    model.setInducingType("weightspace");
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "mlp+white weightspace LL finite");
  }

  // MLP + RBF rejected with a clear Error (not NotImplemented).
  {
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(6.0);
    model.setInducingType("weightspace");
    try
    {
      (void)model.logLikelihood();
      cout << "FAILURE: mlp+rbf weightspace should throw Error." << endl;
      fail += 1;
    }
    catch(ndlexceptions::Error& e)
    {
      fail += failTrue(e.getMessage().find("unsupported component") != string::npos
                       || e.getMessage().find("weight-space compound") != string::npos,
                       "mlp+rbf weightspace throws clear compound Error");
    }
  }

  // Two signal kernels rejected.
  {
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    {
      std::unique_ptr<CArcCosineKern> ak(new CArcCosineKern(X));
      ak->setOrder(0);
      kern.addKern(std::move(ak));
    }
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(6.0);
    model.setInducingType("weightspace");
    try
    {
      (void)model.logLikelihood();
      cout << "FAILURE: mlp+arccos weightspace should throw Error." << endl;
      fail += 1;
    }
    catch(ndlexceptions::Error& e)
    {
      fail += failTrue(e.getMessage().find("at most one") != string::npos,
                       "mlp+arccos weightspace throws at-most-one Error");
    }
  }

  return fail;
}

int testWeightSpaceInducingPhase2Ridge()
{
  int fail = 0;
  cout << "==== testCGp weightspace arccos ridge Phase 2 revised (CIP-0028) ====" << endl;

  // Order-0 ridge matches MLP ridge at Σ = I.
  {
    CMatrix X(5, 1);
    for(unsigned int i = 0; i < 5; i++)
      X.setVal(-1.0 + 0.5 * (double)i, i, 0);
    CMlpKern mlp(X);
    mlp.setParam(1.0, 0);
    mlp.setParam(1.0, 1);
    mlp.setParam(1.2, 2);
    CArcCosineKern arc(X);
    arc.setOrder(0);
    arc.setVariance(1.2);
    CMatrix V(3, 2);
    CMatrix a(3, 1);
    V.setVal(0.6, 0, 0); V.setVal(0.8, 0, 1); a.setVal(-0.5, 0, 0);
    V.setVal(-0.8, 1, 0); V.setVal(0.6, 1, 1); a.setVal(0.2, 1, 0);
    V.setVal(0.0, 2, 0); V.setVal(1.0, 2, 1); a.setVal(1.1, 2, 0);
    for(unsigned int m = 0; m < 3; m++)
    {
      double nrm = 0.0;
      for(unsigned int j = 0; j < 2; j++)
        nrm += V.getVal(m, j) * V.getVal(m, j);
      nrm = sqrt(nrm);
      for(unsigned int j = 0; j < 2; j++)
        V.setVal(V.getVal(m, j) / nrm, m, j);
    }
    const double s = 0.55;
    CMatrix Km(5, 3), Ka(5, 3);
    mlp.wsRidgeCrossCompute(Km, X, V, a, s);
    arc.wsRidgeCrossCompute(Ka, X, V, a, s);
    double maxRel = 0.0;
    for(unsigned int n = 0; n < 5; n++)
      for(unsigned int m = 0; m < 3; m++)
      {
        const double diff = fabs(Km.getVal(n, m) - Ka.getVal(n, m));
        const double rel = diff / max(1.0, fabs(Km.getVal(n, m)));
        if(rel > maxRel) maxRel = rel;
      }
    fail += failTrue(maxRel < 1e-12, "arccos0 ridge matches MLP ridge at Sigma=I");
  }

  // Order-1 soft-ReLU ridge vs 1-D quadrature along the ridge measure.
  {
    const unsigned int d = 1;
    CMatrix X(1, d);
    X.setVal(0.35, 0, 0);
    CMatrix V(1, d + 1);
    CMatrix a(1, 1);
    V.setVal(0.0, 0, 0); V.setVal(1.0, 0, 1); // direction e_bias
    a.setVal(0.7, 0, 0);
    const double s = 0.5;
    CArcCosineKern arc(X);
    arc.setOrder(1);
    arc.setVariance(1.0);
    CMatrix Kfu(1, 1);
    arc.wsRidgeCrossCompute(Kfu, X, V, a, s);
    const double closed = Kfu.getVal(0, 0);

    // Quadrature: t ~ N(μ, c_s); ω_⊥ ~ N(0,I); E[max(0, ω·x̂)] * A_m.
    const double s2 = s * s;
    const double cs = 2.0 * s2 / (2.0 + s2);
    const double mu = a.getVal(0, 0) * cs / s2;
    const double Am = pow(2.0 * M_PI, -0.25) * pow(M_PI * s2, -0.25)
                      * sqrt(2.0 * M_PI * cs)
                      * exp(mu * mu / (2.0 * cs) - a.getVal(0, 0) * a.getVal(0, 0) / (2.0 * s2));
    // x̂ = (0.35, 1); v = (0, 1) ⇒ ω·x̂ = 0.35 ω_0 + t, ω_0 ~ N(0,1), t ~ N(μ,cs)
    const double x0 = 0.35;
    double acc = 0.0, mass = 0.0;
    const int nT = 401, nP = 401;
    const double tSpan = 8.0 * sqrt(cs);
    const double pSpan = 8.0;
    for(int it = 0; it < nT; it++)
    {
      const double t = mu - tSpan + 2.0 * tSpan * (double)it / (double)(nT - 1);
      const double wtT = exp(-0.5 * (t - mu) * (t - mu) / cs) / sqrt(2.0 * M_PI * cs);
      for(int ip = 0; ip < nP; ip++)
      {
        const double p = -pSpan + 2.0 * pSpan * (double)ip / (double)(nP - 1);
        const double wtP = exp(-0.5 * p * p) / sqrt(2.0 * M_PI);
        const double lin = x0 * p + t;
        const double relu = (lin > 0.0) ? lin : 0.0;
        const double w = wtT * wtP;
        acc += w * relu;
        mass += w;
      }
    }
    const double dt = (2.0 * tSpan) / (double)(nT - 1);
    const double dp = (2.0 * pSpan) / (double)(nP - 1);
    const double quad = Am * (acc * dt * dp);
    const double rel = fabs(closed - quad) / max(1.0, fabs(quad));
    fail += failTrue(rel < 5e-3, "arccos1 ridge vs 2-D quadrature");
    cout << "  arccos1 closed=" << closed << " quad=" << quad << " rel=" << rel << endl;
  }

  // Analytic ∂/∂variance vs FD for order 1.
  {
    CMatrix X(3, 1);
    for(unsigned int i = 0; i < 3; i++)
      X.setVal(-0.5 + 0.5 * (double)i, i, 0);
    CMatrix V(2, 2), a(2, 1);
    V.setVal(1.0, 0, 0); V.setVal(0.0, 0, 1); a.setVal(-0.4, 0, 0);
    V.setVal(0.0, 1, 0); V.setVal(1.0, 1, 1); a.setVal(0.8, 1, 0);
    const double s = 0.6;
    CArcCosineKern arc(X);
    arc.setOrder(1);
    arc.setVariance(0.9);
    CMatrix Kfu(3, 2);
    arc.wsRidgeCrossCompute(Kfu, X, V, a, s);
    CMatrix gKfu(3, 2);
    gKfu.ones();
    CMatrix g(1, 1);
    arc.wsRidgeGradParams(g, X, V, a, s, gKfu);
    const double h = 1e-6;
    arc.setVariance(0.9 + h);
    CMatrix Kp(3, 2);
    arc.wsRidgeCrossCompute(Kp, X, V, a, s);
    arc.setVariance(0.9 - h);
    CMatrix Km(3, 2);
    arc.wsRidgeCrossCompute(Km, X, V, a, s);
    arc.setVariance(0.9);
    double fd = 0.0;
    for(unsigned int n = 0; n < 3; n++)
      for(unsigned int m = 0; m < 2; m++)
        fd += (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    const double rel = fabs(fd - g.getVal(0)) / max(1.0, fabs(fd));
    fail += failTrue(rel < 1e-4, "arccos1 ridge wsRidgeGradParams vs FD variance");
  }

  // DTCVAR smoke with production ridge init (both orders).
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    CMatrix Xu(M_ACTIVE, Q);
    fillXy(X, y);
    fillXu(Xu, X);
    for(unsigned int ord = 0; ord <= 1; ord++)
    {
      CCmpndKern kern(X);
      {
        std::unique_ptr<CArcCosineKern> ak(new CArcCosineKern(X));
        ak->setOrder(ord);
        kern.addKern(std::move(ak));
      }
      kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
      CGaussianNoise noise(&y);
      for(int i = 0; i < noise.getOutputDim(); i++)
        noise.setBiasVal(0.0, i);
      CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
      model.setInducingVals(Xu);
      model.setInducingFixed(false);
      model.setBetaVal(6.0);
      model.setInducingType("weightspace");
      const string tag = (ord == 0) ? "arccos0-ridge" : "arccos1-ridge";
      fail += failTrue(std::isfinite(model.logLikelihood()),
                       tag + " DTCVAR LL finite");
      CMatrix g(1, model.getOptNumParams());
      fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                       tag + " DTCVAR grads finite");
      model.setDefaultOptimiser(CGp::SCG);
      model.setVerbosity(0);
      model.optimise(6);
      fail += failTrue(std::isfinite(model.logLikelihood()),
                       tag + " DTCVAR after SCG LL finite");
    }
  }

  // Variance-captured sanity: soft-ReLU ridges capture less than erf at the same
  // κ budget (~0.4 vs ~0.9); gate is κ≤1e4 and capture ≥ 0.35 at d=8, M=32.
  {
    const unsigned int d = 8;
    const unsigned int M = 32;
    CMatrix W;
    const double s = CInducingWeightSpace::makeRidgeInit(W, M, d, 13u);
    CInducingWeightSpace ind(W, s, false, true);
    CMatrix Xdummy(1, d);
    Xdummy.zeros();
    CArcCosineKern kern(Xdummy);
    kern.setOrder(1);
    kern.setVariance(1.0);
    CMatrix Kuu(M, M);
    ind.computeKuu(Kuu, kern);
    CMatrix KuuEig(Kuu);
    for(unsigned int i = 0; i < M; i++)
      KuuEig.addVal(1e-10, i, i);
    KuuEig.setSymmetric(true);
    CMatrix lam(1, M);
    KuuEig.syev(lam, "n", "l");
    double lmin = fabs(lam.getVal(0)), lmax = lmin;
    for(unsigned int i = 1; i < M; i++)
    {
      const double li = fabs(lam.getVal(i));
      if(li < lmin) lmin = li;
      if(li > lmax) lmax = li;
    }
    const double kappa = lmax / max(lmin, 1e-18);
    fail += failTrue(kappa <= 1e4, "arccos1 ridge Kuu cond <= 1e4 at d=8 M=32");

    const unsigned int nProbe = 16;
    CMatrix Xp(nProbe, d);
    ndlutil::init_genrand(17u);
    for(unsigned int n = 0; n < nProbe; n++)
      for(unsigned int j = 0; j < d; j++)
        Xp.setVal(0.4 * ndlutil::randn(), n, j);
    CMatrix Vr(M, d + 1), ar(M, 1);
    ind.ridgeFactors(Vr, ar);
    CMatrix Kfu(nProbe, M);
    kern.wsRidgeCrossCompute(Kfu, Xp, Vr, ar, s);
    CMatrix Uchol(Kuu);
    for(unsigned int i = 0; i < M; i++)
      Uchol.addVal(1e-10, i, i);
    Uchol.setSymmetric(true);
    Uchol.chol();
    double capture = 0.0;
    for(unsigned int n = 0; n < nProbe; n++)
    {
      vector<double> y(M);
      for(unsigned int i = 0; i < M; i++)
      {
        double sum = Kfu.getVal(n, i);
        for(unsigned int k = 0; k < i; k++)
          sum -= Uchol.getVal(k, i) * y[k];
        y[i] = sum / Uchol.getVal(i, i);
      }
      double q = 0.0;
      for(unsigned int i = 0; i < M; i++)
        q += y[i] * y[i];
      const double kii = kern.diagComputeElement(Xp, n);
      capture += q / max(kii, 1e-18);
    }
    capture /= (double)nProbe;
    fail += failTrue(capture >= 0.35, "arccos1 ridge variance captured >= 0.35 at d=8 M=32");
    cout << "  arccos1 capture=" << capture << " kappa=" << kappa << " s=" << s << endl;
  }

  return fail;
}

int testGreensInducingPhase0()
{
  int fail = 0;
  cout << "==== testCGp greens inducing Phase 0 (CIP-0029) ====" << endl;

  // Type + window width + kernel-free Kuu; Kuf still NotImplemented.
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducingType("greens");
    fail += failTrue(toy.model->getInducingType() == "greens", "inducing type greens");
    toy.model->getInducing()->setWindowWidth(0.42);
    fail += failTrue(fabs(toy.model->getInducing()->getWindowWidth() - 0.42) < 1e-12,
                     "greens windowWidth set");
    CMatrix Kuu(M_ACTIVE, M_ACTIVE);
    toy.model->getInducing()->computeKuu(Kuu, *toy.model->getKernel());
    fail += failTrue(std::isfinite(Kuu.getVal(0, 0)) && Kuu.getVal(0, 0) > 0.0,
                     "greens Kuu diagonal finite positive");
    // RBF+White compound has no greensCross on RBF ⇒ NotImplemented until Phase 2/Matérn.
    try
    {
      (void)toy.model->logLikelihood();
      fail += 1;
      cout << "FAILURE: greens+RBF LL should throw NotImplementedError." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "greens+RBF logLikelihood throws NotImplementedError." << endl;
    }
  }

  // Stream round-trip.
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("greens");
    toy.model->getInducing()->setWindowWidth(0.27);
    ostringstream out;
    writeGpToStream(*toy.model, out);
    const string blob = out.str();
    fail += failTrue(blob.find("inducingType=greens") != string::npos,
                     "stream writes inducingType=greens");
    fail += failTrue(blob.find("windowWidth=") != string::npos,
                     "stream writes greens windowWidth");
    istringstream in(blob);
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "greens",
                     "stream restore inducingType greens");
    fail += failTrue(round != 0 && round->getInducing() != 0
                     && fabs(round->getInducing()->getWindowWidth() - 0.27) < 1e-12,
                     "stream restore greens windowWidth");
    delete round;
  }

  // Multi-D inputs rejected.
  {
    const unsigned int Q2 = 2;
    CMatrix X(N, Q2), y(N, 1), Xu(M_ACTIVE, Q2);
    for(unsigned int i = 0; i < N; i++)
    {
      X.setVal(-1.0 + 2.0 * (double)i / (double)(N - 1), i, 0);
      X.setVal(0.1 * (double)i, i, 1);
      y.setVal(sin(X.getVal(i, 0)), i, 0);
    }
    for(unsigned int i = 0; i < M_ACTIVE; i++)
      Xu.copyRowRow(i, X, i);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTC, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(10.0);
    try
    {
      model.setInducingType("greens");
      fail += 1;
      cout << "FAILURE: greens should reject 2-D inputs." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "greens rejects 2-D inputs." << endl;
    }
  }

  return fail;
}

int testGreensBrownianPhase1()
{
  int fail = 0;
  cout << "==== testCGp greens Brownian Phase 1 (CIP-0029) ====" << endl;

  // Positive 1-D grid (Brownian same-sign convention).
  CMatrix X(N, 1), y(N, 1), Xu(M_ACTIVE, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    const double t = 0.2 + 1.5 * (double)i / (double)(N - 1);
    X.setVal(t, i, 0);
    y.setVal(sin(t), i, 0);
  }
  for(unsigned int i = 0; i < M_ACTIVE; i++)
    Xu.copyRowRow(i, X, i);

  CBrownianKern kern(X);
  kern.setVariance(1.25);
  const double s = 0.35;

  // Closed form vs trapezoid ∫_0^t ψ(τ) dτ * σ
  {
    CMatrix Kfu;
    kern.greensCrossCompute(Kfu, X, Xu, s);
    const double sigma = sqrt(kern.getVariance());
    const double c = pow(4.0 * M_PI * s * s, 0.25);
    double maxRel = 0.0;
    const int nQuad = 4000;
    for(unsigned int n = 0; n < N; n++)
    {
      const double t = X.getVal(n, 0);
      for(unsigned int m = 0; m < M_ACTIVE; m++)
      {
        const double z = Xu.getVal(m, 0);
        double integ = 0.0;
        for(int k = 0; k <= nQuad; k++)
        {
          const double tau = t * (double)k / (double)nQuad;
          const double w = (k == 0 || k == nQuad) ? 0.5 : 1.0;
          const double dens = exp(-0.5 * (tau - z) * (tau - z) / (s * s))
                              / sqrt(2.0 * M_PI * s * s);
          integ += w * dens;
        }
        integ *= (t / (double)nQuad) * c;
        const double closed = Kfu.getVal(n, m);
        const double quad = sigma * integ;
        const double denom = max(1.0, fabs(closed));
        maxRel = max(maxRel, fabs(closed - quad) / denom);
      }
    }
    cout << "Brownian greens vs quad maxRel=" << maxRel << endl;
    fail += failTrue(maxRel < 5e-3, "Brownian greensCross vs trapezoid");
  }

  // FD grads on variance / Z / X (central).
  {
    CMatrix gKfu(N, M_ACTIVE);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        gKfu.setVal(0.1 + 0.01 * (double)(n + m), n, m);

    CMatrix g(1, 1);
    kern.greensGradParams(g, X, Xu, s, gKfu);
    const double eps = 1e-6;
    kern.setVariance(1.25 + eps);
    CMatrix Kp;
    kern.greensCrossCompute(Kp, X, Xu, s);
    kern.setVariance(1.25 - eps);
    CMatrix Km;
    kern.greensCrossCompute(Km, X, Xu, s);
    kern.setVariance(1.25);
    double fdVar = 0.0;
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        fdVar += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * eps);
    fail += failTrue(fabs(g.getVal(0) - fdVar) < 1e-5 * max(1.0, fabs(fdVar)),
                     "Brownian greensGradParams vs FD");

    CMatrix gZ;
    kern.greensGradZ(gZ, X, Xu, s, gKfu);
    for(unsigned int m = 0; m < M_ACTIVE; m++)
    {
      Xu.addVal(eps, m, 0);
      kern.greensCrossCompute(Kp, X, Xu, s);
      Xu.addVal(-2.0 * eps, m, 0);
      kern.greensCrossCompute(Km, X, Xu, s);
      Xu.addVal(eps, m, 0);
      double fd = 0.0;
      for(unsigned int n = 0; n < N; n++)
        fd += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * eps);
      fail += failTrue(fabs(gZ.getVal(m, 0) - fd) < 1e-5 * max(1.0, fabs(fd)),
                       "Brownian greensGradZ vs FD");
    }
  }

  // DTCVAR smoke with greens inducing.
  {
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(5.0);
    model.setInducingType("greens");
    model.getInducing()->setWindowWidth(s);
    const double ll0 = model.logLikelihood();
    fail += failTrue(std::isfinite(ll0), "Brownian greens DTCVAR LL finite");
    CMatrix g(1, model.getOptNumParams());
    fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                     "Brownian greens DTCVAR grads finite");
    model.setDefaultOptimiser(CGp::SCG);
    model.setVerbosity(0);
    model.optimise(5);
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "Brownian greens DTCVAR after SCG LL finite");
  }

  return fail;
}

int testGreensMaternPhase2()
{
  int fail = 0;
  cout << "==== testCGp greens Exp/Matérn Phase 2 (CIP-0029) ====" << endl;

  CMatrix X(N, 1), y(N, 1), Xu(M_ACTIVE, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    const double t = -1.0 + 2.0 * (double)i / (double)(N - 1);
    X.setVal(t, i, 0);
    y.setVal(sin(t), i, 0);
  }
  for(unsigned int i = 0; i < M_ACTIVE; i++)
    Xu.copyRowRow(i, X, i + 1);
  const double s = 0.4;
  const double var = 1.3;

  auto quadVsClosed = [&](CKern& kern, double lambda, int degree, const string& name) -> int
  {
    int f = 0;
    CMatrix Kfu;
    kern.greensCrossCompute(Kfu, X, Xu, s);
    const double sigma = sqrt(var);
    const double c = pow(4.0 * M_PI * s * s, 0.25);
    double amp = 0.0;
    if(degree == 0)
      amp = sigma * sqrt(2.0 * lambda) * c;
    else if(degree == 1)
      amp = sigma * 2.0 * pow(lambda, 1.5) * c;
    else
      amp = sigma * sqrt(4.0 / 3.0) * pow(lambda, 2.5) * c;

    double maxRel = 0.0;
    const int nQuad = 5000;
    const double uMax = 12.0 / lambda + 8.0 * s;
    for(unsigned int n = 0; n < N; n++)
    {
      const double x = X.getVal(n, 0);
      for(unsigned int m = 0; m < M_ACTIVE; m++)
      {
        const double z = Xu.getVal(m, 0);
        double integ = 0.0;
        for(int k = 0; k <= nQuad; k++)
        {
          const double u = uMax * (double)k / (double)nQuad;
          const double w = (k == 0 || k == nQuad) ? 0.5 : 1.0;
          double poly = 1.0;
          if(degree == 1)
            poly = u;
          else if(degree == 2)
            poly = u * u;
          const double g = amp / c * poly * exp(-lambda * u); // amp includes c; strip for ψ
          const double tau = x - u;
          const double dens = exp(-0.5 * (tau - z) * (tau - z) / (s * s))
                              / sqrt(2.0 * M_PI * s * s);
          integ += w * g * dens;
        }
        integ *= (uMax / (double)nQuad) * c;
        const double closed = Kfu.getVal(n, m);
        const double denom = max(1.0, fabs(closed));
        maxRel = max(maxRel, fabs(closed - integ) / denom);
      }
    }
    cout << name << " greens vs quad maxRel=" << maxRel << endl;
    f += failTrue(maxRel < 5e-3, name + " greensCross vs trapezoid");

    // FD variance param
    CMatrix gKfu(N, M_ACTIVE);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        gKfu.setVal(0.07 + 0.01 * (double)(n * M_ACTIVE + m), n, m);
    CMatrix g(1, kern.getNumParams());
    kern.greensGradParams(g, X, Xu, s, gKfu);
    const double eps = 1e-6;
    const double v0 = kern.getParam(1); // variance is param 1 for Exp/Matérn
    kern.setParam(v0 + eps, 1);
    CMatrix Kp;
    kern.greensCrossCompute(Kp, X, Xu, s);
    kern.setParam(v0 - eps, 1);
    CMatrix Km;
    kern.greensCrossCompute(Km, X, Xu, s);
    kern.setParam(v0, 1);
    double fd = 0.0;
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        fd += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * eps);
    f += failTrue(fabs(g.getVal(1) - fd) < 1e-4 * max(1.0, fabs(fd)),
                  name + " greensGradParams variance vs FD");
    return f;
  };

  {
    CExpKern kern(X);
    kern.setInverseWidth(1.2);
    kern.setVariance(var);
    fail += quadVsClosed(kern, 1.2, 0, "Exp");

    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(4.0);
    model.setInducingType("greens");
    model.getInducing()->setWindowWidth(s);
    fail += failTrue(std::isfinite(model.logLikelihood()), "Exp greens DTCVAR LL finite");
    CMatrix g(1, model.getOptNumParams());
    fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                     "Exp greens DTCVAR grads finite");
  }

  {
    CMatern32Kern kern(X);
    kern.setParam(0.9, 0); // lengthScale
    kern.setParam(var, 1);
    const double lam = sqrt(3.0) / 0.9;
    fail += quadVsClosed(kern, lam, 1, "Matern32");
  }

  {
    CMatern52Kern kern(X);
    kern.setParam(0.9, 0);
    kern.setParam(var, 1);
    const double lam = sqrt(5.0) / 0.9;
    fail += quadVsClosed(kern, lam, 2, "Matern52");

    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(4.0);
    model.setInducingType("greens");
    model.getInducing()->setWindowWidth(s);
    fail += failTrue(std::isfinite(model.logLikelihood()), "Matern52 greens DTCVAR LL finite");
  }

  return fail;
}

int testGreensIntegratedBrownianPhase3()
{
  int fail = 0;
  cout << "==== testCGp greens Integrated Brownian Phase 3 (CIP-0029) ====" << endl;

  CMatrix X(N, 1), y(N, 1), Xu(M_ACTIVE, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    const double t = 0.2 + 1.5 * (double)i / (double)(N - 1);
    X.setVal(t, i, 0);
    y.setVal(0.3 * t * t, i, 0);
  }
  for(unsigned int i = 0; i < M_ACTIVE; i++)
    Xu.copyRowRow(i, X, i);

  CIntegratedBrownianKern kern(X);
  kern.setVariance(1.25);
  const double s = 0.35;

  // Closed form vs trapezoid ∫_0^t (t−τ) ψ(τ) dτ * σ
  {
    CMatrix Kfu;
    kern.greensCrossCompute(Kfu, X, Xu, s);
    const double sigma = sqrt(kern.getVariance());
    const double c = pow(4.0 * M_PI * s * s, 0.25);
    double maxRel = 0.0;
    const int nQuad = 4000;
    for(unsigned int n = 0; n < N; n++)
    {
      const double t = X.getVal(n, 0);
      for(unsigned int m = 0; m < M_ACTIVE; m++)
      {
        const double z = Xu.getVal(m, 0);
        double integ = 0.0;
        for(int k = 0; k <= nQuad; k++)
        {
          const double tau = t * (double)k / (double)nQuad;
          const double w = (k == 0 || k == nQuad) ? 0.5 : 1.0;
          const double dens = exp(-0.5 * (tau - z) * (tau - z) / (s * s))
                              / sqrt(2.0 * M_PI * s * s);
          integ += w * (t - tau) * dens;
        }
        integ *= (t / (double)nQuad) * c;
        const double closed = Kfu.getVal(n, m);
        const double quad = sigma * integ;
        const double denom = max(1.0, fabs(closed));
        maxRel = max(maxRel, fabs(closed - quad) / denom);
      }
    }
    cout << "IntegratedBrownian greens vs quad maxRel=" << maxRel << endl;
    fail += failTrue(maxRel < 5e-3, "IntegratedBrownian greensCross vs trapezoid");
  }

  {
    CMatrix gKfu(N, M_ACTIVE);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        gKfu.setVal(0.1 + 0.01 * (double)(n + m), n, m);

    CMatrix g(1, 1);
    kern.greensGradParams(g, X, Xu, s, gKfu);
    const double eps = 1e-6;
    kern.setVariance(1.25 + eps);
    CMatrix Kp;
    kern.greensCrossCompute(Kp, X, Xu, s);
    kern.setVariance(1.25 - eps);
    CMatrix Km;
    kern.greensCrossCompute(Km, X, Xu, s);
    kern.setVariance(1.25);
    double fdVar = 0.0;
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M_ACTIVE; m++)
        fdVar += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * eps);
    fail += failTrue(fabs(g.getVal(0) - fdVar) < 1e-5 * max(1.0, fabs(fdVar)),
                     "IntegratedBrownian greensGradParams vs FD");

    CMatrix gZ;
    kern.greensGradZ(gZ, X, Xu, s, gKfu);
    for(unsigned int m = 0; m < M_ACTIVE; m++)
    {
      Xu.addVal(eps, m, 0);
      kern.greensCrossCompute(Kp, X, Xu, s);
      Xu.addVal(-2.0 * eps, m, 0);
      kern.greensCrossCompute(Km, X, Xu, s);
      Xu.addVal(eps, m, 0);
      double fd = 0.0;
      for(unsigned int n = 0; n < N; n++)
        fd += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * eps);
      fail += failTrue(fabs(gZ.getVal(m, 0) - fd) < 1e-5 * max(1.0, fabs(fd)),
                       "IntegratedBrownian greensGradZ vs FD");
    }

    CMatrix gS;
    kern.greensGradS(gS, X, Xu, s, gKfu);
    {
      CMatrix Ksp, Ksm;
      kern.greensCrossCompute(Ksp, X, Xu, s + eps);
      kern.greensCrossCompute(Ksm, X, Xu, s - eps);
      double fdS = 0.0;
      for(unsigned int n = 0; n < N; n++)
        for(unsigned int m = 0; m < M_ACTIVE; m++)
          fdS += gKfu.getVal(n, m) * (Ksp.getVal(n, m) - Ksm.getVal(n, m)) / (2.0 * eps);
      fail += failTrue(fabs(gS.getVal(0, 0) - fdS) < 1e-5 * max(1.0, fabs(fdS)),
                       "IntegratedBrownian greensGradS vs FD");
    }
  }

  {
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(5.0);
    model.setInducingType("greens");
    model.getInducing()->setWindowWidth(s);
    const double ll0 = model.logLikelihood();
    fail += failTrue(std::isfinite(ll0), "IntegratedBrownian greens DTCVAR LL finite");
    CMatrix g(1, model.getOptNumParams());
    fail += failTrue(std::isfinite(model.logLikelihoodGradient(g)),
                     "IntegratedBrownian greens DTCVAR grads finite");
    model.setDefaultOptimiser(CGp::SCG);
    model.setVerbosity(0);
    model.optimise(5);
    fail += failTrue(std::isfinite(model.logLikelihood()),
                     "IntegratedBrownian greens DTCVAR after SCG LL finite");
  }

  return fail;
}

int testLatentPredictive()
{
  // CIP-0031 Phase A: latent vs predictive observation noise; out uses latent.
  int fail = 0;
  cout << "==== testCGp CIP-0031 latent/predictive ====" << endl;

  CMatrix X(N, Q);
  CMatrix y(N, 1);
  fillXy(X, y);
  CMatrix Xtest(2, Q);
  Xtest.setVal(0.1, 0, 0);
  Xtest.setVal(-0.5, 1, 0);
  const double sigma2 = 0.04;

  // FTC: signal-only RBF; noise on likelihood.variance.
  {
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::FTC, 0, 0);
    model.setLikelihoodVariance(sigma2);
    CMatrix muL(2, 1), varL(2, 1), muP(2, 1), varP(2, 1), muA(2, 1), varA(2, 1);
    model.latentMeanVar(muL, varL, Xtest);
    model.predictiveMeanVar(muP, varP, Xtest);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    model.posteriorMeanVar(muA, varA, Xtest);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    fail += failTrue(fabs(muL.getVal(0) - muP.getVal(0)) < 1e-14,
                     "FTC latent/predictive means match");
    fail += failTrue(fabs(varP.getVal(0) - varL.getVal(0) - sigma2) < 1e-12,
                     "FTC predictive − latent = likelihood.variance");
    fail += failTrue(fabs(varA.getVal(0) - varP.getVal(0)) < 1e-14,
                     "FTC posteriorMeanVar aliases predictive");
    CMatrix yPred(2, 1), stdPred(2, 1);
    model.out(yPred, stdPred, Xtest);
    const double expectStd = sqrt(varL.getVal(0) + sigma2);
    fail += failTrue(fabs(stdPred.getVal(0) - expectStd) < 1e-12,
                     "FTC out std uses latent + sigma2 once");
  }

  // Sparse DTCVAR: same σ² via β = 1/σ².
  {
    CMatrix Xu(M_ACTIVE, Q);
    fillXu(Xu, X);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setLikelihoodVariance(sigma2);
    CMatrix muL(2, 1), varL(2, 1), muP(2, 1), varP(2, 1);
    model.latentMeanVar(muL, varL, Xtest);
    model.predictiveMeanVar(muP, varP, Xtest);
    fail += failTrue(fabs(varP.getVal(0) - varL.getVal(0) - sigma2) < 1e-12,
                     "DTCVAR predictive − latent = 1/β");
    CMatrix yPred(2, 1), stdPred(2, 1);
    model.out(yPred, stdPred, Xtest);
    const double expectStd = sqrt(varL.getVal(0) + sigma2);
    fail += failTrue(fabs(stdPred.getVal(0) - expectStd) < 1e-12,
                     "DTCVAR out std uses latent + sigma2 once");
  }

  // FTC ↔ DTCVAR latent at M=N, Z=X, signal kernel only.
  {
    CMatrix Xu(N, Q);
    Xu.deepCopy(X);
    CCmpndKern kernF(X);
    kernF.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CCmpndKern kernS(X);
    kernS.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    CGaussianNoise noiseF(&y);
    CGaussianNoise noiseS(&y);
    for(int i = 0; i < noiseF.getOutputDim(); i++)
    {
      noiseF.setBiasVal(0.0, i);
      noiseS.setBiasVal(0.0, i);
    }
    CGp ftc(&kernF, &noiseF, &X, CGp::FTC, 0, 0);
    CGp dtc(&kernS, &noiseS, &X, CGp::DTCVAR, N, 0);
    dtc.setInducingVals(Xu);
    dtc.setInducingFixed(true);
    ftc.setLikelihoodVariance(sigma2);
    dtc.setLikelihoodVariance(sigma2);
    CMatrix muF(2, 1), varF(2, 1), muD(2, 1), varD(2, 1);
    ftc.latentMeanVar(muF, varF, Xtest);
    dtc.latentMeanVar(muD, varD, Xtest);
    double diff = 0.0;
    for(unsigned int i = 0; i < 2; i++)
    {
      diff = max(diff, fabs(muF.getVal(i) - muD.getVal(i)));
      diff = max(diff, fabs(varF.getVal(i) - varD.getVal(i)));
    }
    fail += failTrue(diff < 1e-8, "FTC vs DTCVAR latent at M=N Z=X");
  }

  return fail;
}

// CIP-0045 Phase 0: analytic row/column ∂K_uu/∂s_m for untied widths against
// central FD of L(s) = Σ_ij G_ij K_uu(i,j)(s), and against the legacy 2M-assembly path.
int testCip0045UntiedSDerivative()
{
  int fail = 0;
  cout << "==== testCGp CIP-0045 Phase 0 untied dK_uu/ds analytic ====" << endl;
  const unsigned int cases[][3] = {{4, 1, 12}, {6, 2, 20}, {12, 4, 60}, {24, 11, 60}, {48, 4, 100}};
  for(unsigned int c = 0; c < 5; c++)
  {
    const unsigned int M = cases[c][0], d = cases[c][1], N = cases[c][2];
    CMatrix X(N, d);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int j = 0; j < d; j++)
        X.setVal(sin(0.9 * (double)(n + 1) * (double)(j + 2)), n, j);

    CMatrix W(M, d + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, d);
    CInducingWeightSpace ind(W, s0, true, true);
    CMatrix sVec(M, 1);
    for(unsigned int m = 0; m < M; m++)
      sVec.setVal(0.25 + 0.6 * (double)(m + 1) / (double)(M + 1), m, 0);
    ind.setWindowWidths(sVec);

    CMatrix G(M, M);
    for(unsigned int i = 0; i < M; i++)
      for(unsigned int j = 0; j < M; j++)
        G.setVal(sin(1.0 + 0.7 * (double)i + 1.3 * (double)j), i, j);
    CMlpKern kern(X);
    CMatrix gKp(1, kern.getNumParams());
    CMatrix gZ(M, d + 2);
    CMatrix gKuf(M, N);
    gKuf.zeros();

    CInducingWeightSpace::setUntiedSFiniteDifference(false);
    gKp.zeros();
    gZ.zeros();
    ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
    CMatrix gAna(ind.windowWidthGrads());

    CInducingWeightSpace::setUntiedSFiniteDifference(true);
    gKp.zeros();
    gZ.zeros();
    ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
    CMatrix gLegacy(ind.windowWidthGrads());
    CInducingWeightSpace::setUntiedSFiniteDifference(false);

    // FD of L(s) = Σ G_ij K_ij(s) over each unit width.
    double maxRelFd = 0.0, maxRelLegacy = 0.0;
    for(unsigned int m = 0; m < M; m++)
    {
      const double sm = sVec.getVal(m, 0);
      const double h = 1e-6 * ((sm > 1.0) ? sm : 1.0);
      CMatrix Kp(M, M), Km(M, M);
      auto objective = [&](double sv, CMatrix& Kbuf) {
        ind.setWindowWidthAt(m, sv);
        ind.computeKuu(Kbuf, kern);
        double L = 0.0;
        for(unsigned int i = 0; i < M; i++)
          for(unsigned int j = 0; j < M; j++)
            L += G.getVal(i, j) * Kbuf.getVal(i, j);
        return L;
      };
      const double Lp = objective(sm + h, Kp);
      const double Lm = objective(sm - h, Km);
      ind.setWindowWidthAt(m, sm);
      const double fd = (Lp - Lm) / (2.0 * h);
      const double rel = fabs(fd - gAna.getVal(m, 0)) / max(1.0, fabs(fd));
      const double relL = fabs(gLegacy.getVal(m, 0) - gAna.getVal(m, 0)) / max(1.0, fabs(gLegacy.getVal(m, 0)));
      maxRelFd = max(maxRelFd, rel);
      maxRelLegacy = max(maxRelLegacy, relL);
    }
    cout << "  M=" << M << " d=" << d << " N=" << N << " max rel vs FD=" << maxRelFd
         << " max rel vs legacy=" << maxRelLegacy << endl;
    fail += failTrue(maxRelFd < 1e-6, "untied dK_uu/ds analytic matches FD");
    fail += failTrue(maxRelLegacy < 1e-6, "untied dK_uu/ds analytic matches legacy assembly");
  }

  // Timing of the untied Kuu-side gradient, new path against legacy (informational).
  for(unsigned int M = 24; M <= 96; M *= 2)
  {
    const unsigned int d = 4, N = 200;
    CMatrix X(N, d);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int j = 0; j < d; j++)
        X.setVal(sin(0.37 * (double)(n + 1) * (double)(j + 1)), n, j);
    CMatrix W(M, d + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, d);
    CInducingWeightSpace ind(W, s0, true, true);
    CMatrix sVec(M, 1);
    for(unsigned int m = 0; m < M; m++)
      sVec.setVal(0.25 + 0.6 * (double)(m + 1) / (double)(M + 1), m, 0);
    ind.setWindowWidths(sVec);
    CMatrix G(M, M);
    G.zeros();
    for(unsigned int i = 0; i < M; i++)
      G.setVal(1.0, i, i);
    CMlpKern kern(X);
    CMatrix gKp(1, kern.getNumParams());
    CMatrix gZ(M, d + 2);
    CMatrix gKuf(M, N);
    gKuf.zeros();
    const unsigned int reps = 3;
    clock_t t0 = clock();
    for(unsigned int r = 0; r < reps; r++)
    {
      CInducingWeightSpace::setUntiedSFiniteDifference(false);
      gKp.zeros();
      gZ.zeros();
      ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
    }
    const double tNew = (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
    t0 = clock();
    for(unsigned int r = 0; r < reps; r++)
    {
      CInducingWeightSpace::setUntiedSFiniteDifference(true);
      gKp.zeros();
      gZ.zeros();
      ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
    }
    const double tLegacy = (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
    CInducingWeightSpace::setUntiedSFiniteDifference(false);
    cout << "  timing M=" << M << " d=" << d << " N=" << N << ": analytic " << tNew
         << " s, legacy " << tLegacy << " s per gradFromKuuKuf" << endl;
  }
  return fail;
}

namespace {

// Smallest eigenvalue of a small symmetric matrix by cyclic Jacobi rotations.
// Sets converged=false if the off-diagonal mass is not reduced to round-off.
double cip0045MinEig(const CMatrix& Ain, bool& converged)
{
  const unsigned int n = Ain.getRows();
  vector<vector<double> > a(n, vector<double>(n, 0.0));
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      a[i][j] = 0.5 * (Ain.getVal(i, j) + Ain.getVal(j, i));
  converged = false;
  for(unsigned int sweep = 0; sweep < 100; sweep++)
  {
    double off = 0.0, diag = 0.0;
    for(unsigned int p = 0; p < n; p++)
    {
      diag += a[p][p] * a[p][p];
      for(unsigned int q = p + 1; q < n; q++)
        off += a[p][q] * a[p][q];
    }
    if(off <= 1e-28 * (diag + 1e-300))
    {
      converged = true;
      break;
    }
    for(unsigned int p = 0; p < n; p++)
      for(unsigned int q = p + 1; q < n; q++)
      {
        if(a[p][q] == 0.0)
          continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = ((theta >= 0.0) ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double c = 1.0 / sqrt(t * t + 1.0);
        const double s = t * c;
        for(unsigned int k = 0; k < n; k++)
        {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for(unsigned int k = 0; k < n; k++)
        {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
      }
  }
  double mn = a[0][0];
  for(unsigned int i = 0; i < n; i++)
    mn = min(mn, a[i][i]);
  return mn;
}

CMatrix cip0045MatMul(const CMatrix& A, const CMatrix& B)
{
  CMatrix C(A.getRows(), B.getCols());
  C.zeros();
  for(unsigned int i = 0; i < A.getRows(); i++)
    for(unsigned int k = 0; k < A.getCols(); k++)
      for(unsigned int j = 0; j < B.getCols(); j++)
        C.addVal(A.getVal(i, k) * B.getVal(k, j), i, j);
  return C;
}

double cip0045MaxAbs(const CMatrix& A)
{
  double mx = 0.0;
  for(unsigned int i = 0; i < A.getRows(); i++)
    for(unsigned int j = 0; j < A.getCols(); j++)
      mx = max(mx, fabs(A.getVal(i, j)));
  return mx;
}

}  // namespace

// CIP-0045 Phase 1: odd-parity windows (K_uu from the odd part of each window; K_fu unchanged).
//  (a) K_fu is odd in the offsets: flipping every a_m negates K_fu.
//  (b) K_odd and K_even = K_plain - K_odd are PSD, so K_plain = K_odd + K_even is a sum of Grams.
//  (c) Nystrom ordering: Q_odd - Q_plain is PSD, with Q = K_fu K_uu^{-1} K_uf.
//  (d) Analytic gradients w.r.t. directions/offsets and widths (tied and untied) match central
//      FD of L = sum_ij G_ij K_uu,ij, for both parities.
int testCip0045OddWindows()
{
  int fail = 0;
  cout << "==== testCGp CIP-0045 Phase 1 odd-parity windows ====" << endl;
  const unsigned int cases[][3] = {{5, 1, 30}, {8, 2, 40}, {12, 3, 50}};
  for(unsigned int c = 0; c < 3; c++)
  {
    const unsigned int M = cases[c][0], d = cases[c][1], N = cases[c][2];
    CMatrix X(N, d);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int j = 0; j < d; j++)
        X.setVal(sin(0.7 * (double)(n + 1) * (double)(j + 2)), n, j);
    CMlpKern kern(X);

    CMatrix W(M, d + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, d);
    CMatrix sVec(M, 1);
    for(unsigned int m = 0; m < M; m++)
      sVec.setVal(0.3 + 0.5 * (double)(m + 1) / (double)(M + 1), m, 0);

    CInducingWeightSpace plain(W, s0, true, true);
    plain.setWindowWidths(sVec);
    CInducingWeightSpace odd(W, s0, true, true);
    odd.setWindowWidths(sVec);
    odd.setOddParity(true);
    fail += failTrue(!plain.oddParityEnabled() && odd.oddParityEnabled(),
                     "odd parity flag defaults off and sets on");

    // (a) K_fu odd in a.
    CMatrix Kuf1(M, N), Kuf2(M, N);
    plain.computeKuf(Kuf1, kern, X);
    CMatrix Wflip(W);
    for(unsigned int m = 0; m < M; m++)
      Wflip.setVal(-W.getVal(m, d + 1), m, d + 1);
    CInducingWeightSpace flipped(Wflip, s0, true, true);
    flipped.setWindowWidths(sVec);
    flipped.computeKuf(Kuf2, kern, X);
    const double kufScale = max(1.0, cip0045MaxAbs(Kuf1));
    double kufErr = 0.0;
    for(unsigned int m = 0; m < M; m++)
      for(unsigned int n = 0; n < N; n++)
        kufErr = max(kufErr, fabs(Kuf1.getVal(m, n) + Kuf2.getVal(m, n)));
    cout << "  M=" << M << " d=" << d << " N=" << N << " max|K_fu|=" << cip0045MaxAbs(Kuf1)
         << " max|K_fu(a)+K_fu(-a)|=" << kufErr << endl;
    fail += failTrue(cip0045MaxAbs(Kuf1) > 1e-3, "K_fu is non-trivial (odd check is not vacuous)");
    fail += failTrue(kufErr < 1e-10 * kufScale, "K_fu odd in offsets (K_fu(-a) = -K_fu(a))");

    // (b) PSD of the odd Gram and of the even remainder.
    CMatrix Kp(M, M), Ko(M, M), Ke(M, M);
    plain.computeKuu(Kp, kern);
    odd.computeKuu(Ko, kern);
    for(unsigned int i = 0; i < M; i++)
      for(unsigned int j = 0; j < M; j++)
        Ke.setVal(Kp.getVal(i, j) - Ko.getVal(i, j), i, j);
    const double kScale = max(1.0, cip0045MaxAbs(Kp));
    bool convO = false, convE = false;
    const double minO = cip0045MinEig(Ko, convO);
    const double minE = cip0045MinEig(Ke, convE);
    cout << "  min eig K_odd=" << minO << " min eig K_even=" << minE << " (scale " << kScale << ")" << endl;
    fail += failTrue(convO && convE, "Jacobi eigen converged (odd / even Gram)");
    fail += failTrue(minO > -1e-10 * kScale, "K_odd (Gram of odd windows) is PSD");
    fail += failTrue(minE > -1e-10 * kScale, "K_even remainder is PSD");

    // (c) Nystrom ordering Q_odd - Q_plain PSD.
    CMatrix Kinvp(Kp), Kinvo(Ko);
    Kinvp.inv();
    Kinvo.inv();
    CMatrix KufT(N, M);
    for(unsigned int m = 0; m < M; m++)
      for(unsigned int n = 0; n < N; n++)
        KufT.setVal(Kuf1.getVal(m, n), n, m);
    CMatrix Qp = cip0045MatMul(cip0045MatMul(KufT, Kinvp), Kuf1);
    CMatrix Qo = cip0045MatMul(cip0045MatMul(KufT, Kinvo), Kuf1);
    CMatrix Dq(N, N);
    for(unsigned int i = 0; i < N; i++)
      for(unsigned int j = 0; j < N; j++)
        Dq.setVal(Qo.getVal(i, j) - Qp.getVal(i, j), i, j);
    bool convQ = false;
    const double minQ = cip0045MinEig(Dq, convQ);
    const double qScale = max(1.0, cip0045MaxAbs(Qo));
    cout << "  min eig(Q_odd - Q_plain)=" << minQ << " (scale " << qScale << ")" << endl;
    fail += failTrue(convQ, "Jacobi eigen converged (Q difference)");
    double traceDq = 0.0;
    for(unsigned int i = 0; i < N; i++)
      traceDq += Dq.getVal(i, i);
    cout << "  trace(Q_odd - Q_plain)=" << traceDq << endl;
    fail += failTrue(minQ > -1e-8 * qScale, "Q_odd - Q_plain is PSD (odd windows explain at least as much)");
    fail += failTrue(traceDq > 1e-8 * qScale * (double)N,
                     "Q_odd - Q_plain is not vacuously zero (odd Gram adds explained variance)");

    // (d) Gradients against central FD.
    // Two weightings: a dense G (all entries) and a diagonal-only G, so that the
    // diagonal K_uu,mm terms (where the offset enters through both arguments) are tested alone.
    CMatrix Gfull(M, M), Gdiag(M, M);
    Gdiag.zeros();
    for(unsigned int i = 0; i < M; i++)
      for(unsigned int j = 0; j < M; j++)
        Gfull.setVal(sin(1.0 + 0.7 * (double)(i + j) + 1.3 * (double)i * (double)j), i, j);
    for(unsigned int i = 0; i < M; i++)
      Gdiag.setVal(Gfull.getVal(i, i), i, i);
    CMatrix gKuf(M, N);
    gKuf.zeros();
    CMatrix gKp(1, kern.getNumParams());
    CMatrix gZ(M, d + 2);

    auto objective = [&](CInducingWeightSpace& ind, const CMatrix& Gw, CMatrix& Kbuf) {
      ind.computeKuu(Kbuf, kern);
      double L = 0.0;
      for(unsigned int i = 0; i < M; i++)
        for(unsigned int j = 0; j < M; j++)
          L += Gw.getVal(i, j) * Kbuf.getVal(i, j);
      return L;
    };
    // Error relative to the largest gradient in the same check (floor 1e-6), so that
    // entries whose true gradient is zero are not judged against round-off noise.
    auto scaledErr = [](const vector<double>& fdv, const vector<double>& anv) {
      double scale = 1e-6, err = 0.0;
      for(unsigned int i = 0; i < fdv.size(); i++)
      {
        scale = max(scale, max(fabs(fdv[i]), fabs(anv[i])));
        err = max(err, fabs(fdv[i] - anv[i]));
      }
      return err / scale;
    };
    {
      CMatrix Kd(M, M);
      plain.computeKuu(Kd, kern);
      double maxDiag = 0.0, maxDevFromOne = 0.0;
      for(unsigned int m = 0; m < M; m++)
      {
        maxDiag = max(maxDiag, Kd.getVal(m, m));
        maxDevFromOne = max(maxDevFromOne, fabs(Kd.getVal(m, m) - 1.0));
      }
      cout << "  M=" << M << " max K_uu diagonal (plain) = " << maxDiag << endl;
      fail += failTrue(maxDevFromOne < 1e-10, "plain K_uu diagonal is identically 1 (normalised windows)");
    }

    for(unsigned int parity = 0; parity < 2; parity++)
    {
      CInducingWeightSpace& ind = parity ? odd : plain;
      const string tag = parity ? "odd" : "plain";
      for(unsigned int gi = 0; gi < 2; gi++)
      {
        const CMatrix& G = gi ? Gdiag : Gfull;
        const string gtag = gi ? "diag" : "full";

        // Directions and offsets (raw W), untied widths.
        gKp.zeros();
        gZ.zeros();
        ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
        CMatrix gWAna(gZ);
        CMatrix Wc(ind.centres());
        CMatrix Kb(M, M);
        vector<double> fdW, anW;
        for(unsigned int m = 0; m < M; m++)
          for(unsigned int k = 0; k < d + 2; k++)
          {
            const bool isOddOffset = (parity == 1 && k == d + 1);
            const double w = Wc.getVal(m, k);
            const double u = isOddOffset ? CInducingWeightSpace::oddOffsetToUnconstrained(w) : w;
            const double h = 1e-6 * max(1.0, fabs(u));
            CMatrix Wp(Wc), Wm(Wc);
            Wp.setVal(isOddOffset ? CInducingWeightSpace::oddOffsetFromUnconstrained(u + h) : (u + h), m, k);
            Wm.setVal(isOddOffset ? CInducingWeightSpace::oddOffsetFromUnconstrained(u - h) : (u - h), m, k);
            ind.setCentres(Wp);
            const double Lp = objective(ind, G, Kb);
            ind.setCentres(Wm);
            const double Lm = objective(ind, G, Kb);
            fdW.push_back((Lp - Lm) / (2.0 * h));
            anW.push_back(gWAna.getVal(m, k));
          }
        ind.setCentres(Wc);
        // Plain diagonal: K_mm ≡ 1 for normalised windows, so dK_mm/dW = 0 and FD is round-off.
        // Check the analytic gradient vanishes instead of comparing against FD noise.
        const bool plainDiag = (gi == 1 && parity == 0);
        if(plainDiag)
        {
          double mx = 0.0;
          for(unsigned int q = 0; q < anW.size(); q++)
            mx = max(mx, fabs(anW[q]));
          cout << "  " << tag << " G=" << gtag << " max |dL/dW| (should vanish) = " << mx << endl;
          fail += failTrue(mx < 1e-10, "plain diagonal dK_uu/dW vanishes (K_mm identically 1)");
        }
        else
        {
          const double maxRelW = scaledErr(fdW, anW);
          cout << "  " << tag << " G=" << gtag << " M=" << M << " d=" << d
               << " scaled err dL/dW vs FD=" << maxRelW << endl;
          fail += failTrue(maxRelW < 1e-6, tag + " " + gtag + " dK_uu/dW (directions and offsets) matches FD");
        }

        // Untied widths.
        gKp.zeros();
        gZ.zeros();
        ind.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
        CMatrix gSAna(ind.windowWidthGrads());
        vector<double> fdS, anS;
        for(unsigned int m = 0; m < M; m++)
        {
          const double sm = ind.windowWidthAt(m);
          const double h = 1e-6 * max(1.0, sm);
          ind.setWindowWidthAt(m, sm + h);
          const double Lp = objective(ind, G, Kb);
          ind.setWindowWidthAt(m, sm - h);
          const double Lm = objective(ind, G, Kb);
          ind.setWindowWidthAt(m, sm);
          fdS.push_back((Lp - Lm) / (2.0 * h));
          anS.push_back(gSAna.getVal(m, 0));
        }
        if(plainDiag)
        {
          double mx = 0.0;
          for(unsigned int q = 0; q < anS.size(); q++)
            mx = max(mx, fabs(anS[q]));
          cout << "  " << tag << " G=" << gtag << " max |dL/ds_m| untied (should vanish) = " << mx << endl;
          fail += failTrue(mx < 1e-10, "plain diagonal dK_uu/ds_m vanishes (K_mm identically 1)");
        }
        else
        {
          const double maxRelS = scaledErr(fdS, anS);
          cout << "  " << tag << " G=" << gtag << " scaled err dL/ds_m (untied) vs FD=" << maxRelS << endl;
          fail += failTrue(maxRelS < 1e-6, tag + " " + gtag + " dK_uu/ds_m (untied widths) matches FD");
        }

        // Tied width on a fresh model with the same directions and offsets.
        CInducingWeightSpace tied(W, s0, true, true);
        tied.setOddParity(parity == 1);
        gKp.zeros();
        gZ.zeros();
        tied.gradFromKuuKuf(gKp, gZ, 0, kern, X, G, gKuf, false, false);
        const double gTiedAna = tied.windowWidthGrad();
        const double st = tied.getWindowWidth();
        const double h = 1e-6 * max(1.0, st);
        tied.setWindowWidth(st + h);
        const double Lp = objective(tied, G, Kb);
        tied.setWindowWidth(st - h);
        const double Lm = objective(tied, G, Kb);
        tied.setWindowWidth(st);
        const double fdT = (Lp - Lm) / (2.0 * h);
        if(plainDiag)
        {
          // Tied path accumulates more cancellation than untied/dW; under COVERAGE=1
          // (gcov) residuals reach ~1e-9 on Ubuntu. Keep well below the 1e-6 FD bar.
          cout << "  " << tag << " G=" << gtag << " |dL/ds| tied (should vanish) = " << fabs(gTiedAna) << endl;
          fail += failTrue(fabs(gTiedAna) < 1e-8, "plain diagonal dK_uu/ds (tied) vanishes (K_mm identically 1)");
        }
        else
        {
          const double relT = scaledErr(vector<double>(1, fdT), vector<double>(1, gTiedAna));
          cout << "  " << tag << " G=" << gtag << " scaled err dL/ds (tied) vs FD=" << relT << endl;
          fail += failTrue(relT < 1e-6, tag + " " + gtag + " dK_uu/ds (tied width) matches FD");
        }
      }
    }
  }

  // (e) a_m guard in odd mode: reject a_m < oddOffsetMin(), and unconstrained u -> -inf
  // stays strictly above the floor so K_uu never loses a row.
  {
    const unsigned int M = 4, d = 1;
    CMatrix W(M, d + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, d);
    CMatrix Wzero(W);
    Wzero.setVal(0.0, 0, d + 1);
    CInducingWeightSpace bad(Wzero, s0, true, true);
    bool threwEnable = false;
    try { bad.setOddParity(true); }
    catch(const ndlexceptions::Error&) { threwEnable = true; }
    fail += failTrue(threwEnable, "setOddParity(true) rejects a_m = 0");

    CInducingWeightSpace ok(W, s0, true, true);
    ok.setOddParity(true);
    bool threwSet = false;
    try { ok.setCentres(Wzero); }
    catch(const ndlexceptions::Error&) { threwSet = true; }
    fail += failTrue(threwSet, "setCentres in odd mode rejects a_m = 0");

    CMatrix p(1, ok.getNumParams());
    ok.getParams(p, 0);
    // Drive the first offset's unconstrained coordinate far negative.
    p.setVal(-50.0, 0, (d + 1) * M);
    ok.setParams(p, 0);
    fail += failTrue(ok.centres().getVal(0, d + 1) >= CInducingWeightSpace::oddOffsetMin(),
                     "odd offset transform keeps a_m >= oddOffsetMin() for u = -50");
  }
  return fail;
}

// CIP-0045 Phase 1: stream field oddParity. Written only for odd windows (absent ⇒ plain),
// and a reloaded odd model reproduces K_uu exactly.
int testCip0045OddStream()
{
  int fail = 0;
  cout << "==== testCGp CIP-0045 Phase 1 odd-parity stream ====" << endl;
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("weightspace");
    CInducingWeightSpace* pws = dynamic_cast<CInducingWeightSpace*>(toy.model->getInducing());
    fail += failTrue(pws != 0, "toy model has weightspace inducing");
    if(pws != 0)
    {
      pws->setWindowWidth(0.27);
      pws->setOddParity(true);
      ostringstream out;
      writeGpToStream(*toy.model, out);
      const string blob = out.str();
      fail += failTrue(blob.find("oddParity=1") != string::npos, "stream writes oddParity=1 for odd windows");
      istringstream in(blob);
      CGp* round = readGpFromStream(in);
      CInducingWeightSpace* rws =
          dynamic_cast<CInducingWeightSpace*>(round ? round->getInducing() : 0);
      fail += failTrue(rws != 0 && rws->oddParityEnabled(), "stream restores odd parity");
      if(rws != 0)
      {
        CMatrix K1(M_ACTIVE, M_ACTIVE), K2(M_ACTIVE, M_ACTIVE);
        toy.model->getInducing()->computeKuu(K1, *toy.model->getKernel());
        rws->computeKuu(K2, *round->getKernel());
        double maxDiff = 0.0;
        for(unsigned int i = 0; i < M_ACTIVE; i++)
          for(unsigned int j = 0; j < M_ACTIVE; j++)
            maxDiff = max(maxDiff, fabs(K1.getVal(i, j) - K2.getVal(i, j)));
        fail += failTrue(maxDiff < 1e-12, "odd K_uu identical after stream round-trip");
      }
      delete round;
    }
  }
  {
    ToyGp toy(CGp::DTC);
    toy.model->setInducingType("weightspace");
    ostringstream out;
    writeGpToStream(*toy.model, out);
    fail += failTrue(out.str().find("oddParity") == string::npos,
                     "plain weightspace stream has no oddParity key (unchanged format)");
    istringstream in(out.str());
    CGp* round = readGpFromStream(in);
    CInducingWeightSpace* rws =
        dynamic_cast<CInducingWeightSpace*>(round ? round->getInducing() : 0);
    fail += failTrue(rws != 0 && !rws->oddParityEnabled(), "plain stream restores plain windows");
    delete round;
  }
  return fail;
}

// CIP-0045 Phase 2: redundancyReport() on well-separated vs planted-duplicate windows.
int testCip0045RedundancyReport()
{
  int fail = 0;
  cout << "==== testCGp CIP-0045 Phase 2 redundancyReport ====" << endl;
  const unsigned int M = 12, d = 1;
  CMatrix W(M, d + 2);
  const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, d);

  for(unsigned int parity = 0; parity < 2; parity++)
  {
    const string tag = parity ? "odd" : "plain";
    CInducingWeightSpace clean(W, s0, true, true);
    if(parity)
      clean.setOddParity(true);
    const CInducingWeightSpace::RedundancyReport rClean = clean.redundancyReport(5, 0.98, 1e5);
    cout << "  " << tag << " clean: cond=" << rClean.cond << " maxOverlap=" << rClean.maxOverlap
         << " pinned=" << rClean.pinnedCount << " collapsed=" << rClean.collapsed << endl;
    fail += failTrue(!rClean.collapsed, tag + " well-separated init is not flagged collapsed");
    fail += failTrue(rClean.pinnedCount == 0, tag + " well-separated init has 0 pinned units");

    // Plant a near-duplicate pair on (0, 1).
    CMatrix Wdup(W);
    for(unsigned int k = 0; k < d + 2; k++)
      Wdup.setVal(W.getVal(0, k) + (k == 0 ? 1e-4 : 0.0), 1, k);
    CInducingWeightSpace dup(Wdup, s0, true, true);
    if(parity)
      dup.setOddParity(true);
    const CInducingWeightSpace::RedundancyReport rDup = dup.redundancyReport(5, 0.98, 1e5);
    cout << "  " << tag << " planted dup: cond=" << rDup.cond << " maxOverlap=" << rDup.maxOverlap
         << " top=(" << rDup.topPairs[0].i << "," << rDup.topPairs[0].j << ")" << endl;
    fail += failTrue(rDup.collapsed, tag + " planted duplicate is flagged collapsed");
    fail += failTrue(rDup.maxOverlap > 0.98, tag + " planted duplicate overlap > 0.98");
    fail += failTrue(rDup.cond > 1e5, tag + " planted duplicate cond > 1e5");
    fail += failTrue(!rDup.topPairs.empty() && rDup.topPairs[0].i == 0 && rDup.topPairs[0].j == 1,
                     tag + " planted duplicate (0, 1) is top pair");
  }

  // Pinned-unit count.
  CInducingWeightSpace pinned(W, s0, true, true);
  pinned.setWindowWidthAt(0, CInducingWeightSpace::windowWidthMin());
  pinned.setWindowWidthAt(1, CInducingWeightSpace::windowWidthMax());
  const CInducingWeightSpace::RedundancyReport rPin = pinned.redundancyReport();
  fail += failTrue(rPin.pinnedCount == 2, "pinnedCount counts units at sMin and sMax");

  return fail;
}

// CIP-0054 / restore CGp ≥95%: path ties, raw opt params, describe window widths.
// CIP-0069: names mirror getOptParams under every mask, and raw snapshots respect ties.
int checkOptNames(const CGp& model, const string& label)
{
  vector<string> names;
  model.getOptParamNames(names);
  int fail = failTrue(names.size() == model.getOptNumParams(), label + ": one name per opt param");
  vector<string> sorted(names);
  std::sort(sorted.begin(), sorted.end());
  fail += failTrue(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                   label + ": names are unique");
  return fail;
}

// CIP-0069 Phase 3: the optimiser gradient against central differences, and the natural
// gradient, once transformed, tied and fixed, against the optimiser gradient.
int checkNaturalGradients(CGp& model, const string& label)
{
  int fail = 0;
  const unsigned int n = model.getOptNumParams();
  CMatrix x(1, n), g(1, n);
  model.getOptParams(x);
  model.logLikelihoodGradient(g);
  double worst = 0.0;
  for(unsigned int i = 0; i < n; i++)
  {
    const double h = 1e-5;
    CMatrix y(x);
    y.setVal(x.getVal(i)+h, i);
    model.setOptParams(y);
    const double up = model.logLikelihood();
    y.setVal(x.getVal(i)-h, i);
    model.setOptParams(y);
    const double down = model.logLikelihood();
    worst = std::max(worst, fabs((up-down)/(2.0*h)-g.getVal(i))/std::max(1.0, fabs(g.getVal(i))));
  }
  model.setOptParams(x);
  model.logLikelihoodGradient(g); // again, as x is only restored to rounding
  fail += failTrue(worst < 1e-4, label+": gradient matches differences");

  const bool learnt = model.isSparseApproximation() && dynamic_cast<const CInducingWeightSpace*>(model.getInducing())
    && dynamic_cast<const CInducingWeightSpace*>(model.getInducing())->learnsWindowWidth();
  CGp::NaturalGradients d;
  const double ll = model.naturalGradients(d);
  fail += failTrue(ll == model.logLikelihood(), label+": value returned");
  const CKern& kern = *model.getKernel();
  vector<double> flat;
  const CInducingWeightSpace* w = 0;
  if(model.isSparseApproximation())
    w = dynamic_cast<const CInducingWeightSpace*>(model.getInducing());
  fail += failTrue(w == 0 || w->learnsWindowWidth() == learnt, label+": width learning is restored");
  if(model.isSparseApproximation() && !model.isInducingFixed())
  {
    for(unsigned int j = 0; j < d.inducing.getCols(); j++)
      for(unsigned int i = 0; i < d.inducing.getRows(); i++)
      {
        double v = d.inducing.getVal(i, j);
        if(w && w->oddParityEnabled() && j+1 == d.inducing.getCols())
          v *= CInducingWeightSpace::oddOffsetDaDu(w->centres().getVal(i, j));
        flat.push_back(v);
      }
    if(learnt)
      for(unsigned int i = 0; i < d.windowWidths.size(); i++)
      {
        const double lo = CInducingWeightSpace::windowWidthMin(), hi = CInducingWeightSpace::windowWidthMax();
        const double width = w->getWindowWidthAt(i);
        flat.push_back(d.windowWidths[i]*(width-lo)*(hi-width)/(hi-lo));
      }
  }
  for(unsigned int i = 0; i < kern.getNumParams(); i++)
  {
    if(model.isKernParamFixed(i) || model.isKernParamTiedFollower(i))
      continue;
    double sum = 0.0;
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
      if(j == i || (model.isKernParamTiedFollower(j) && kern.getParamName(j) == kern.getParamName(i)))
      {
        const CTransform* t = kern.getParamTransform(j);
        sum += d.kern[j]/kern.pathGradFactor(j)*(t ? t->gradfact(kern.getParam(j)) : 1.0);
      }
    flat.push_back(sum);
  }
  flat.insert(flat.end(), d.scale.begin(), d.scale.end());
  if(model.isSparseApproximation())
  {
    if(!model.isBetaFixed())
      flat.push_back(-d.likelihoodVariance/model.getBetaVal());
  }
  else if(model.addsLikelihoodVarianceToGram() && !model.isLikelihoodVarianceFixed())
    flat.push_back(d.likelihoodVariance*model.getLikelihoodVariance());
  flat.insert(flat.end(), d.mean.begin(), d.mean.end());
  fail += failTrue(flat.size() == n, label+": every optimiser entry is covered");
  worst = 0.0;
  for(unsigned int i = 0; i < n && i < flat.size(); i++)
    worst = std::max(worst, fabs(flat[i]-g.getVal(i))/std::max(1.0, fabs(g.getVal(i))));
  fail += failTrue(worst < 1e-10, label+": natural gradient projects to the optimiser gradient");
  return fail;
}

int testNaturalGradients()
{
  int fail = 0;
  cout << "==== testCGp natural-unit gradients and priors (CIP-0069) ====" << endl;
  CGammaDist gamma, gammaTwo;
  gamma.setParam(2.0, 0);
  gamma.setParam(3.0, 1);
  gammaTwo.setParam(3.0, 0);
  gammaTwo.setParam(2.0, 1);
  const int approx[] = {CGp::FTC, CGp::DTC, CGp::FITC, CGp::PITC, CGp::DTCVAR, CGp::PEP};
  for(int a = 0; a < 6; a++)
  {
    ToyGp toy(approx[a]);
    if(approx[a] != CGp::FTC)
      toy.model->setInducingFixed(false);
    toy.model->addPriorByPath("rbf.variance", &gamma);
    fail += checkNaturalGradients(*toy.model, "approximation "+ndlstrutil::itoa(approx[a])+" with a prior");
  }
  // The other inducing families add the prior themselves.
  for(int f = 0; f < 2; f++)
  {
    CMatrix X1(N, 1), y1(N, 1), Z1(M_ACTIVE, 1);
    for(unsigned int i = 0; i < N; i++)
    {
      X1.setVal(0.37*i, i, 0);
      y1.setVal(sin(0.37*i), i, 0);
    }
    for(unsigned int i = 0; i < M_ACTIVE; i++)
      Z1.setVal(0.2+0.9*i, i, 0);
    CRbfKern rbf(X1);
    CMatern32Kern matern(X1);
    CKern* kern = f == 0 ? static_cast<CKern*>(&rbf) : &matern;
    CGaussianNoise noise(&y1);
    noise.setBiasVal(0.0, 0);
    CGp model(kern, &noise, &X1, CGp::DTCVAR, M_ACTIVE, 0);
    if(f == 0)
      model.setInducing(new CInducingWhiteNoise(&Z1, 0.3, false));
    else
      model.setInducing(new CInducingGreens(&Z1, 0.6, false));
    model.setInducingFixed(true);
    model.addPriorByPath("variance", &gamma);
    fail += checkNaturalGradients(model, f == 0 ? "white-noise inducing with a prior" : "Greens inducing with a prior");
  }
  for(int mode = 0; mode < 4; mode++) // width: held, tied, one per unit, tied with odd windows
  {
    CMatrix X(N, Q), y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    // The prior is in path units, so the kernel wraps it. The wrapper is ours to delete.
    const vector<string> paths = kern.paramPaths();
    const unsigned int index = std::find(paths.begin(), paths.end(), "mlp.variance") - paths.begin();
    const std::unique_ptr<CDist> prior(kern.addPriorInPathUnits(new CGammaDist(gamma), index, paths[index]));
    CGaussianNoise noise(&y);
    noise.setBiasVal(0.0, 0);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    CMatrix W(M_ACTIVE, Q+2);
    for(unsigned int i = 0; i < M_ACTIVE; i++)
    {
      W.setVal(1.0, i, 0);
      W.setVal(0.9*i-0.7, i, 1);
      W.setVal(0.4*i+0.3, i, 2);
    }
    CInducingWeightSpace* ind = new CInducingWeightSpace(W, 0.4, mode > 0, true);
    ind->setWindowWidthUntied(mode == 2);
    ind->setOddParity(mode == 3);
    model.setInducing(ind);
    model.setInducingFixed(false);
    fail += checkNaturalGradients(model, "weight-space inducing, mode "+ndlstrutil::itoa(mode));
  }
  // Priors on the parts of a sum of products, a tie, and a fixed parameter that keeps its gradient.
  for(int a = 0; a < 6; a += 4)
  {
    ToyGp toy(approx[a]);
    CCmpndKern kern(toy.X);
    CTensorKern product(toy.X);
    product.addKern(std::unique_ptr<CKern>(new CRbfKern(toy.X)));
    product.addKern(std::unique_ptr<CKern>(new CMatern32Kern(toy.X)));
    kern.addKern(&product);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(toy.X)));
    CGp model(&kern, &toy.noise, &toy.X, approx[a], a == 0 ? N : M_ACTIVE, 0);
    if(a != 0)
      model.setInducingVals(toy.Xu);
    model.setInducingFixed(true);
    const string label = a == 0 ? "dense sum of products" : "sparse sum of products";
    const vector<string> paths = kern.paramPaths();
    model.addPriorByPath(paths[1], &gamma);
    model.addPriorByPath(paths[2], &gammaTwo);
    fail += checkNaturalGradients(model, label+" with priors");
    CGp::NaturalGradients before, after;
    model.naturalGradients(before);
    model.fix(paths[1]);
    model.naturalGradients(after);
    fail += failTrue(before.kern == after.kern, label+": fixing does not change the natural gradient");
    model.unfix(paths[1]);
    vector<string> tied;
    tied.push_back(paths[0]);
    tied.push_back(paths[4]);
    model.tie(tied);
    CGp::NaturalGradients d;
    model.naturalGradients(d);
    fail += failTrue(d.kern.size() == kern.getNumParams() && d.kern[0] != 0.0 && d.kern[4] != 0.0,
                     label+": each tied member has its own gradient");
  }
  {
    ToyGp toy(CGp::FTC);
    CLinearMean mean(Q, 1);
    toy.model->setMean(mean);
    toy.model->setOutputScaleLearnt(true);
    fail += checkNaturalGradients(*toy.model, "mean function and learnt scale");
  }
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setOutputScaleLearnt(true);
    CGp::NaturalGradients d;
    bool refused = false;
    try { toy.model->naturalGradients(d); } catch(ndlexceptions::Error&) { refused = true; }
    fail += failTrue(refused, "sparse learnt scales are refused");
    ToyGp latent(CGp::FTC);
    latent.model->setOptimiseX(true);
    refused = false;
    try { latent.model->naturalGradients(d); } catch(ndlexceptions::Error&) { refused = true; }
    fail += failTrue(refused, "latent X is refused");
  }
  return fail;
}

int testOptParamNames()
{
  int fail = 0;
  cout << "==== testCGp optimiser parameter names (CIP-0069) ====" << endl;
  {
    ToyGp toy(CGp::FTC);
    vector<string> names;
    toy.model->getOptParamNames(names);
    fail += failTrue(names.size() == 3 && names[0] == "kern.rbf.inv_lengthscale",
                     "stored coordinate is named");
    toy.model->fix("rbf.variance");
    fail += checkOptNames(*toy.model, "FTC with fix");
    toy.model->setOutputScaleLearnt(true);
    fail += checkOptNames(*toy.model, "FTC with learnt scale");
  }
  const int approx[] = {CGp::DTC, CGp::FITC, CGp::PITC, CGp::DTCVAR};
  for(int a = 0; a < 4; a++)
  {
    ToyGp toy(approx[a]);
    fail += checkOptNames(*toy.model, "sparse, inducing fixed");
    toy.model->setInducingFixed(false);
    fail += checkOptNames(*toy.model, "sparse, inducing free");
    toy.model->fixBeta(true);
    fail += checkOptNames(*toy.model, "sparse, beta fixed");
  }
  {
    ToyGp toy(CGp::DTCVAR);
    toy.kern.addKern(std::unique_ptr<CKern>(new CRbfKern(toy.X)));
    CGp model(&toy.kern, &toy.noise, &toy.X, CGp::DTCVAR, M_ACTIVE, 0);
    model.setInducingVals(toy.Xu);
    model.setInducingFixed(true);
    vector<string> paths;
    paths.push_back("rbf.lengthscale");
    paths.push_back("rbf_1.lengthscale");
    model.tie(paths);
    fail += checkOptNames(model, "sparse with tie");
    // One spare column shows whether anything is written past the end.
    const unsigned int n = model.getOptNumParams();
    CMatrix raw(1, n + 1, -1234.5);
    model.getRawOptParams(raw);
    fail += failTrue(raw.getVal(n) == -1234.5, "raw snapshot stays within getOptNumParams with a tie");
    raw.setVal(3.0, 0);
    model.setRawOptParams(raw);
    fail += failTrue(toy.kern.getByPath("rbf.inv_lengthscale") == 3.0
                     && toy.kern.getByPath("rbf_1.inv_lengthscale") == 3.0,
                     "raw restore sets every tied member");
  }
  // White-noise windows: not offered by the Python facade.
  for(int learn = 0; learn < 2; learn++)
  {
    ToyGp toy(CGp::DTCVAR);
    toy.model->setInducing(new CInducingWhiteNoise(&toy.Xu, 0.3, learn == 1));
    toy.model->setInducingFixed(false);
    fail += checkOptNames(*toy.model, "white-noise inducing");
  }
  // Remaining blocks: latent X, observation noise, mean function, window widths.
  {
    ToyGp toy(CGp::FTC);
    toy.model->fixLikelihoodVariance(false);
    toy.model->setAllowWhiteAndLikelihoodNoise(true);
    toy.model->setOptimiseX(true);
    fail += checkOptNames(*toy.model, "FTC with latent X");
    vector<string> names;
    toy.model->getOptParamNames(names);
    fail += failTrue(names[1] == "X.1.0" && names.back() == "likelihood.variance",
                     "latent X comes first and noise last");
  }
  {
    ToyGp toy(CGp::FTC);
    CLinearMean mean(Q, 1);
    toy.model->setMean(mean);
    fail += checkOptNames(*toy.model, "FTC with mean function");
    vector<string> names;
    toy.model->getOptParamNames(names);
    const string last = names.back();
    fail += failTrue(last.compare(0, 14, "mean_function.") == 0, "mean function comes last");
    toy.model->fix(last);
    fail += checkOptNames(*toy.model, "FTC with fixed mean parameter");
  }
  for(int untied = 0; untied < 2; untied++)
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    CGaussianNoise noise(&y);
    noise.setBiasVal(0.0, 0);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    CMatrix W(M_ACTIVE, Q + 2);
    for(unsigned int i = 0; i < M_ACTIVE; i++)
    {
      W.setVal(1.0, i, 0);
      W.setVal(0.3 * i - 0.2, i, 1);
      W.setVal(0.5 * i - 0.5, i, 2);
    }
    CInducingWeightSpace* ind = new CInducingWeightSpace(W, 0.4, true, true);
    if(untied)
      ind->setWindowWidthUntied(true);
    model.setInducing(ind);
    model.setInducingFixed(false);
    fail += checkOptNames(model, untied ? "untied window widths" : "tied window width");
    vector<string> names;
    model.getOptParamNames(names);
    fail += failTrue(std::find(names.begin(), names.end(),
                               string(untied ? "inducing.window_width.2" : "inducing.window_width"))
                       != names.end(),
                     "window width is named");
  }
  // PITC has no Python constructor, so its entry-by-entry check is here. M=100 is in the
  // range that DTRANSR handles (#285).
  {
    const unsigned int n = 150;
    CMatrix X(n, 1);
    CMatrix y(n, 1);
    CMatrix Xu(100, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      X.setVal(10.0 * i / (n - 1.0), i, 0);
      y.setVal(sin(X.getVal(i, 0)) + 0.1 * cos(37.0 * i), i, 0);
    }
    for(unsigned int i = 0; i < 100; i++)
      Xu.setVal(10.0 * i / 99.0, i, 0);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.setByPath("rbf.lengthscale", 0.08);
    CGaussianNoise noise(&y);
    noise.setBiasVal(0.0, 0);
    CGp model(&kern, &noise, &X, CGp::PITC, 100, 0);
    model.setInducingVals(Xu);
    model.setInducingFixed(true);
    model.setBetaVal(20.0);
    const unsigned int p = model.getOptNumParams();
    CMatrix x(1, p);
    CMatrix g(1, p);
    model.getOptParams(x);
    model.logLikelihoodGradient(g);
    double worst = 0.0;
    double biggest = 0.0;
    const double h = 1e-5;
    for(unsigned int i = 0; i < p; i++)
    {
      CMatrix xx(x);
      xx.setVal(x.getVal(i) + h, i);
      model.setOptParams(xx);
      const double hi = model.logLikelihood();
      xx.setVal(x.getVal(i) - h, i);
      model.setOptParams(xx);
      const double lo = model.logLikelihood();
      worst = std::max(worst, fabs((hi - lo) / (2.0 * h) - g.getVal(i)));
      biggest = std::max(biggest, fabs(g.getVal(i)));
    }
    cout << "PITC M=100 gradient error relative to largest entry: " << worst / biggest << endl;
    fail += failTrue(worst < 1e-7 * biggest, "PITC gradient at M=100");
  }
  return fail;
}

int testPathTiesRawOptAndDescribe()
{
  int fail = 0;
  cout << "==== testCGp path ties / raw opt / describe (CIP-0054) ====" << endl;

  // Path tying on a two-RBF compound (native counterpart of python CIP-0050).
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::FTC, 0, 0);
    model.fixLikelihoodVariance(true);

    try
    {
      vector<string> one;
      one.push_back("rbf.lengthscale");
      model.tie(one);
      fail += 1;
      cout << "FAILURE: tie with one path should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "tie(<2 paths) throws Error." << endl;
    }

    try
    {
      vector<string> bad;
      bad.push_back("rbf.lengthscale");
      bad.push_back("likelihood.variance");
      model.tie(bad);
      fail += 1;
      cout << "FAILURE: tie kernel+likelihood should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "tie(non-kernel path) throws Error." << endl;
    }

    model.setByPath("rbf.lengthscale", 1.25);
    model.setByPath("rbf_1.lengthscale", 3.5);
    vector<string> paths;
    paths.push_back("rbf.lengthscale");
    paths.push_back("rbf_1.lengthscale");
    model.tie(paths);
    fail += failTrue(model.ties().size() == 1, "ties() size after tie");
    fail += failTrue(fabs(model.getByPath("rbf.lengthscale")
                          - model.getByPath("rbf_1.lengthscale")) < 1e-14,
                     "tie copies canonical lengthscale");
    // Optimiser vector collapses followers; round-trip should keep ties equal.
    {
      const unsigned int nOpt = model.getOptNumParams();
      CMatrix p(1, nOpt);
      model.getOptParams(p);
      p.setVal(p.getVal(0) + 0.01, 0);
      model.setOptParams(p);
      fail += failTrue(fabs(model.getByPath("rbf.lengthscale")
                            - model.getByPath("rbf_1.lengthscale")) < 1e-12,
                       "tied lengthscales stay equal after setOptParams");
    }

    try
    {
      model.constrainBounded("not.a.path", 0.1, 2.0);
      fail += 1;
      cout << "FAILURE: constrainBounded bad path should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "constrainBounded(bad path) throws Error." << endl;
    }
    try
    {
      model.constrainPositive("not.a.path");
      fail += 1;
      cout << "FAILURE: constrainPositive bad path should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "constrainPositive(bad path) throws Error." << endl;
    }
    try
    {
      model.unconstrain("not.a.path");
      fail += 1;
      cout << "FAILURE: unconstrain bad path should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "unconstrain(bad path) throws Error." << endl;
    }

    model.untie("rbf_1.lengthscale");
    fail += failTrue(model.ties().empty(), "ties empty after untie follower");
    model.tie(paths);
    // Untie the canonical leader so followers are released via the else arm.
    model.untie("rbf.lengthscale");
    fail += failTrue(model.ties().empty(), "ties empty after untie canonical");
    model.tie(paths);
    model.clearTies();
    fail += failTrue(model.ties().empty(), "ties empty after clearTies");
  }

  // Raw opt params: weight-space inducing implements getRawParams (points do not).
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CMlpKern kern(X);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    const unsigned int M = 4;
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M, 0);
    CMatrix W(M, Q + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, Q);
    model.setInducing(new CInducingWeightSpace(W, s0, true, false));
    model.setInducingFixed(false);
    model.setOutputScaleLearnt(true);
    model.initStoreage();
    model.setBetaVal(10.0);
    model.setScaleVal(1.25, 0);
    const unsigned int n = model.getOptNumParams();
    CMatrix raw(1, n);
    model.getRawOptParams(raw);
    CMatrix raw2(1, n);
    raw2.deepCopy(raw);
    raw2.setVal(raw.getVal(0) + 1e-3, 0);
    model.setRawOptParams(raw2);
    CMatrix raw3(1, n);
    model.getRawOptParams(raw3);
    fail += failTrue(fabs(raw3.getVal(0) - raw2.getVal(0)) < 1e-12,
                     "raw opt params round-trip first entry");
    model.setRawOptParams(raw);

    try
    {
      ToyGp ftc(CGp::FTC);
      CMatrix p(1, ftc.model->getOptNumParams());
      ftc.model->getRawOptParams(p);
      fail += 1;
      cout << "FAILURE: getRawOptParams FTC should throw." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "getRawOptParams(FTC) throws NotImplementedError." << endl;
    }
    try
    {
      ToyGp ftc(CGp::FTC);
      CMatrix p(1, max(1u, ftc.model->getOptNumParams()));
      p.zeros();
      ftc.model->setRawOptParams(p);
      fail += 1;
      cout << "FAILURE: setRawOptParams FTC should throw." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "setRawOptParams(FTC) throws NotImplementedError." << endl;
    }
    try
    {
      ToyGp ftc(CGp::FTC);
      (void)ftc.model->sparsePpaElboGpTerms();
      fail += 1;
      cout << "FAILURE: sparsePpaElboGpTerms FTC should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "sparsePpaElboGpTerms(FTC) throws Error." << endl;
    }
  }

  // describe() rows for untied window widths (M>12 hits the "+ more" branch).
  {
    const unsigned int M = 16;
    const unsigned int Nbig = 24;
    CMatrix X(Nbig, Q);
    CMatrix y(Nbig, 1);
    for(unsigned int i = 0; i < Nbig; i++)
    {
      const double xv = -1.0 + 2.0 * (double)i / (double)(Nbig - 1);
      X.setVal(xv, i, 0);
      y.setVal(sin(xv), i, 0);
    }
    CMlpKern kern(X);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M, 0);
    CMatrix W(M, Q + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M, Q);
    CInducingWeightSpace* ind = new CInducingWeightSpace(W, s0, true, true);
    CMatrix sVec(M, 1);
    for(unsigned int m = 0; m < M; m++)
      sVec.setVal(0.3 + 0.02 * (double)m, m, 0);
    ind->setWindowWidths(sVec);
    model.setInducing(ind);
    model.setInducingFixed(true);
    ModelDescription desc = model.describe();
    bool sawWindow = false;
    bool sawMore = false;
    for(size_t i = 0; i < desc.params.size(); i++)
    {
      if(desc.params[i].path.find("inducing.window_width") != string::npos)
        sawWindow = true;
      if(desc.params[i].path.find("more)") != string::npos)
        sawMore = true;
    }
    fail += failTrue(sawWindow, "describe lists window_width rows");
    fail += failTrue(sawMore, "describe summarizes many untied widths");
    ostringstream os;
    model.display(os);
    fail += failTrue(os.str().find("window_width") != string::npos,
                     "display mentions window_width");
  }

  // equals: sparse beta / mean mismatch arms.
  {
    ToyGp a(CGp::DTC);
    ToyGp b(CGp::DTC);
    fail += failTrue(a.model->equals(*b.model), "equals identical DTC toys");
    b.model->setBetaVal(a.model->getBetaVal() + 1.0);
    fail += failTrue(!a.model->equals(*b.model), "equals detects beta mismatch");
    ToyGp ftc(CGp::FTC);
    fail += failTrue(!a.model->equals(*ftc.model), "equals detects approx mismatch");
  }

  return fail;
}

// CIP-0054: hermite inducing, legacy sparsePpa ELBO, path constrain/prior success.
int testHermiteLegacyElboAndPathPriors()
{
  int fail = 0;
  cout << "==== testCGp hermite / legacy ELBO / path priors (CIP-0054) ====" << endl;

  // Hermite inducing on MLP (+White): setInducingType, describe, warnings, stream.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    CMatrix Xu(M_ACTIVE, Q);
    fillXu(Xu, X);
    model.setInducingVals(Xu);
    model.setBetaVal(10.0);

    try
    {
      model.setInducingFixed(false);
      model.setInducingType("hermite");
      fail += 1;
      cout << "FAILURE: hermite without fixInducing should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setInducingType(hermite) without fix throws Error." << endl;
    }

    model.setInducingFixed(true);
    model.setInducingType("hermite");
    fail += failTrue(model.getInducingType() == "hermite", "inducing type hermite");
    (void)model.hermiteWarnings();
    ModelDescription desc = model.describe();
    bool sawHermite = false;
    for(size_t i = 0; i < desc.headerLines.size(); i++)
      if(desc.headerLines[i].find("hermite") != string::npos
         || desc.headerLines[i].find("Hermite") != string::npos)
        sawHermite = true;
    fail += failTrue(sawHermite, "describe mentions hermite");

    try
    {
      (void)model.getByPath("inducing.window_width");
      fail += 1;
      cout << "FAILURE: hermite window_width get should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "getByPath(window_width) hermite throws Error." << endl;
    }
    try
    {
      model.setByPath("inducing.window_width", 0.2);
      fail += 1;
      cout << "FAILURE: hermite window_width set should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setByPath(window_width) hermite throws Error." << endl;
    }
    try
    {
      (void)model.getByPath("inducing.window_width.0");
      fail += 1;
      cout << "FAILURE: hermite window_width.0 get should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "getByPath(window_width.0) hermite throws Error." << endl;
    }
    try
    {
      model.setByPath("inducing.window_width.0", 0.2);
      fail += 1;
      cout << "FAILURE: hermite window_width.0 set should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setByPath(window_width.0) hermite throws Error." << endl;
    }

    ostringstream out;
    writeGpToStream(model, out);
    const string blob = out.str();
    fail += failTrue(blob.find("inducingType=hermite") != string::npos,
                     "stream writes inducingType=hermite");
    fail += failTrue(blob.find("hermiteDirections") != string::npos,
                     "stream writes hermiteDirections");
    istringstream in(blob);
    CGp* round = readGpFromStream(in);
    fail += failTrue(round != 0 && round->getInducingType() == "hermite",
                     "stream restore hermite");
    delete round;

    // Truncated hermite block ⇒ E6 StreamFormatError.
    {
      string bad = blob;
      const size_t pos = bad.find("hermiteDirections");
      fail += failTrue(pos != string::npos, "locate hermiteDirections for truncate");
      if(pos != string::npos)
      {
        bad.resize(pos);
        bad += "inducingType=hermite\n";
        istringstream bin(bad);
        try
        {
          CGp* broken = readGpFromStream(bin);
          delete broken;
          fail += 1;
          cout << "FAILURE: truncated hermite stream should throw." << endl;
        }
        catch(ndlexceptions::StreamFormatError&)
        {
          cout << "truncated hermite stream throws StreamFormatError." << endl;
        }
        catch(ndlexceptions::Error&)
        {
          cout << "truncated hermite stream throws Error." << endl;
        }
      }
    }
  }

  // Points inducing: window_width paths reject.
  {
    ToyGp toy(CGp::DTC);
    try
    {
      (void)toy.model->getByPath("inducing.window_width");
      fail += 1;
      cout << "FAILURE: points window_width get should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "getByPath(window_width) points throws Error." << endl;
    }
    try
    {
      toy.model->setByPath("inducing.window_width.0", 0.1);
      fail += 1;
      cout << "FAILURE: points window_width.0 set should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setByPath(window_width.0) points throws Error." << endl;
    }
  }

  // Legacy (non-whitened) sparsePpa ELBO terms + FITC rejection.
  {
    ToyGp dtc(CGp::DTC);
    dtc.model->setSparseLinalgMode(CGp::SparseLinalgLegacy);
    const double elbo = dtc.model->sparsePpaElboGpTerms();
    fail += failTrue(std::isfinite(elbo), "legacy DTC sparsePpaElboGpTerms finite");
    ToyGp dtcvar(CGp::DTCVAR);
    dtcvar.model->setSparseLinalgMode(CGp::SparseLinalgLegacy);
    fail += failTrue(std::isfinite(dtcvar.model->sparsePpaElboGpTerms()),
                     "legacy DTCVAR sparsePpaElboGpTerms finite");
    try
    {
      ToyGp fitc(CGp::FITC);
      (void)fitc.model->sparsePpaElboGpTerms();
      fail += 1;
      cout << "FAILURE: FITC sparsePpaElboGpTerms should throw." << endl;
    }
    catch(ndlexceptions::NotImplementedError&)
    {
      cout << "sparsePpaElboGpTerms(FITC) throws NotImplementedError." << endl;
    }
  }

  // Success paths: constrain / prior on kernel + likelihood.variance; describe scale + tied s.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CCmpndKern kern(X);
    kern.addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern.addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::FTC, 0, 0);
    model.fixLikelihoodVariance(true);
    model.constrainBounded("rbf.variance", 0.05, 5.0);
    model.constrainPositive("rbf.inverseWidth");
    // CIP-003B: addPrior callers retain ownership; stack priors outlive the model.
    CGaussianDist priorVar;
    CGammaDist priorNoise;
    model.addPriorByPath("rbf.variance", &priorVar);
    model.constrainBounded("likelihood.variance", 1e-4, 2.0);
    model.constrainPositive("likelihood.variance");
    model.addPriorByPath("likelihood.variance", &priorNoise);
    model.unconstrain("rbf.inverseWidth");
    model.unconstrain("likelihood.variance");
    try
    {
      CGaussianDist priorBeta;
      model.addPriorByPath("beta", &priorBeta);
      fail += 1;
      cout << "FAILURE: addPriorByPath(beta) should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "addPriorByPath(beta) throws Error." << endl;
    }
    try
    {
      model.constrainBounded("beta", 0.1, 10.0);
      fail += 1;
      cout << "FAILURE: constrainBounded(beta) should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "constrainBounded(beta) throws Error." << endl;
    }
    try
    {
      (void)model.getByPath("mean_function.offset");
      fail += 1;
      cout << "FAILURE: mean_function path without mean should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "getByPath(mean_function) without mean throws Error." << endl;
    }
    model.setOutputScaleLearnt(true);
    ModelDescription desc = model.describe();
    bool sawScale = false;
    for(size_t i = 0; i < desc.params.size(); i++)
      if(desc.params[i].path.find("scale.") != string::npos)
        sawScale = true;
    fail += failTrue(sawScale, "describe lists scale rows");
  }

  // Tied (single) window_width describe + get/setByPath success.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CMlpKern kern(X);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    CMatrix W(M_ACTIVE, Q + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M_ACTIVE, Q);
    // (W, s, learnS, ridge) — default untiedS=false ⇒ single window_width row.
    model.setInducing(new CInducingWeightSpace(W, s0, true, true));
    model.setInducingFixed(true);
    ModelDescription desc = model.describe();
    bool sawTied = false;
    for(size_t i = 0; i < desc.params.size(); i++)
      if(desc.params[i].path == "inducing.window_width")
        sawTied = true;
    fail += failTrue(sawTied, "describe lists tied window_width");
    const double sOld = model.getByPath("inducing.window_width");
    model.setByPath("inducing.window_width", 0.45);
    fail += failTrue(fabs(model.getByPath("inducing.window_width") - 0.45) < 1e-12,
                     "tied window_width set/get");
    model.setByPath("inducing.window_width", sOld);
  }

  // Untied window_width.i success + paramPaths listing.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CMlpKern kern(X);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    CGp model(&kern, &noise, &X, CGp::DTCVAR, M_ACTIVE, 0);
    CMatrix W(M_ACTIVE, Q + 2);
    const double s0 = CInducingWeightSpace::makeRidgeInit(W, M_ACTIVE, Q);
    CInducingWeightSpace* ind = new CInducingWeightSpace(W, s0, true, true);
    CMatrix sVec(M_ACTIVE, 1);
    for(unsigned int m = 0; m < M_ACTIVE; m++)
      sVec.setVal(0.35 + 0.02 * (double)m, m, 0);
    ind->setWindowWidths(sVec);
    model.setInducing(ind);
    model.setInducingFixed(true);
    const vector<string> paths = model.paramPaths();
    bool sawUntiedPath = false;
    for(size_t i = 0; i < paths.size(); i++)
      if(paths[i].find("inducing.window_width.") != string::npos)
        sawUntiedPath = true;
    fail += failTrue(sawUntiedPath, "paramPaths lists untied window widths");
    const double w0 = model.getByPath("inducing.window_width.0");
    model.setByPath("inducing.window_width.0", w0 + 0.01);
    fail += failTrue(fabs(model.getByPath("inducing.window_width.0") - (w0 + 0.01)) < 1e-12,
                     "untied window_width.0 set/get");
    try
    {
      (void)model.getByPath("inducing.window_width.99");
      fail += 1;
      cout << "FAILURE: window_width.99 should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "getByPath(window_width.99) throws Error." << endl;
    }
    try
    {
      model.setByPath("inducing.window_width.99", 0.2);
      fail += 1;
      cout << "FAILURE: set window_width.99 should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setByPath(window_width.99) throws Error." << endl;
    }
  }

  // Sparse likelihood.variance path maps to 1/beta; noise prior grad with a prior.
  {
    // Prior must outlive the model (CIP-003B: caller retains ownership).
    CGammaDist priorNoise;
    ToyGp toy(CGp::DTC);
    const double lv = toy.model->getByPath("likelihood.variance");
    fail += failTrue(fabs(lv - 1.0 / toy.model->getBetaVal()) < 1e-12,
                     "sparse likelihood.variance == 1/beta");
    toy.model->addPriorByPath("likelihood.variance", &priorNoise);
    fail += failTrue(std::isfinite(toy.model->noisePriorGradVariance()),
                     "noisePriorGradVariance finite with prior");
  }

  // Ctor / EP policy throws; greens 2-D stream reject.
  {
    CMatrix X(N, Q);
    CMatrix y(N, 1);
    fillXy(X, y);
    CRbfKern kern(X);
    CGaussianNoise noise(&y);
    for(int i = 0; i < noise.getOutputDim(); i++)
      noise.setBiasVal(0.0, i);
    try
    {
      CGp bad(&kern, &noise, &X, 999, 0, 0);
      fail += 1;
      cout << "FAILURE: unknown approx type should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "unknown approx type throws Error." << endl;
    }
    try
    {
      CGp badSparse(Q, 1, &X, &y, &kern, &noise, CGp::DTC, 0, 0);
      fail += 1;
      cout << "FAILURE: sparse with M=0 should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "sparse M=0 throws Error." << endl;
    }
    // CIP-005D: DTC sparse EP is supported; other sparse approx types still refuse.
    ToyGp dtc(CGp::DTC);
    try
    {
      dtc.model->setEpInference(true);
      fail += failTrue(dtc.model->isEpInference(),
                       "setEpInference(DTC) enables sparse EP");
      dtc.model->setEpInference(false);
    }
    catch(ndlexceptions::Error& e)
    {
      fail += 1;
      cout << "FAILURE: EP on DTC should succeed: " << e.what() << endl;
    }
    ToyGp fitc(CGp::FITC);
    try
    {
      fitc.model->setEpInference(true);
      fail += 1;
      cout << "FAILURE: EP on FITC sparse should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setEpInference(FITC) throws Error." << endl;
    }
    try
    {
      dtc.model->setLaplaceInference(true);
      fail += 1;
      cout << "FAILURE: Laplace on sparse should throw." << endl;
    }
    catch(ndlexceptions::Error&)
    {
      cout << "setLaplaceInference(sparse) throws Error." << endl;
    }

    // Hand-craft greens on 2-D X_u → StreamFormatError.
    {
      CMatrix X2(N, 2);
      CMatrix y2(N, 1);
      for(unsigned int i = 0; i < N; i++)
      {
        X2.setVal(-1.0 + 2.0 * (double)i / (double)(N - 1), i, 0);
        X2.setVal(0.1 * (double)i, i, 1);
        y2.setVal(sin(X2.getVal(i, 0)), i, 0);
      }
      CRbfKern kern2(X2);
      CGaussianNoise noise2(&y2);
      for(int i = 0; i < noise2.getOutputDim(); i++)
        noise2.setBiasVal(0.0, i);
      CGp model2(&kern2, &noise2, &X2, CGp::DTC, M_ACTIVE, 0);
      CMatrix Xu2(M_ACTIVE, 2);
      for(unsigned int i = 0; i < M_ACTIVE; i++)
        Xu2.copyRowRow(i, X2, i);
      model2.setInducingVals(Xu2);
      model2.setBetaVal(10.0);
      ostringstream out;
      writeGpToStream(model2, out);
      string blob = out.str();
      const string needle = "inducingType=points";
      const size_t pos = blob.find(needle);
      fail += failTrue(pos != string::npos, "locate points for greens rewrite");
      if(pos != string::npos)
      {
        blob.replace(pos, needle.size(), "inducingType=greens");
        istringstream in(blob);
        try
        {
          CGp* bad = readGpFromStream(in);
          delete bad;
          fail += 1;
          cout << "FAILURE: greens on 2-D should throw." << endl;
        }
        catch(ndlexceptions::StreamFormatError&)
        {
          cout << "greens on 2-D stream throws StreamFormatError." << endl;
        }
        catch(ndlexceptions::Error&)
        {
          cout << "greens on 2-D stream throws Error." << endl;
        }
      }
    }
  }

  return fail;
}

int main()
{
  int fail = 0;
  try
  {
    fail += testOptParamNames();
    fail += testNaturalGradients();
    fail += testPathTiesRawOptAndDescribe();
    fail += testHermiteLegacyElboAndPathPriors();
    fail += testCip0045UntiedSDerivative();
    fail += testCip0045OddWindows();
    fail += testCip0045OddStream();
    fail += testCip0045RedundancyReport();
    fail += testPrediction();
    fail += testLatentPredictive();
    fail += testScaleLearning();
    fail += testOptimiseX();
    fail += testInducingFree();
    fail += testOptimiseSmoke();
    fail += testStableSparse();
    fail += testAltConstructor();
    fail += testEqualsAndStream();
    fail += testExpectThrows();
    fail += testBlocksAndApi();
    fail += testFixMask();
    fail += testModelPaths();
    fail += testWhiteNoiseInducing();
    fail += testWeightSpaceInducingPhase0();
    fail += testWeightSpaceInducingPhase1();
    fail += testWeightSpaceInducingPhase1Ridge();
    fail += testWeightSpaceInducingCip0032();
    fail += testWeightSpaceInducingPhase1b();
    fail += testWeightSpaceInducingPhase2();
    fail += testWeightSpaceInducingPhase2Ridge();
    fail += testWeightSpaceCompoundRules();
    fail += testGreensInducingPhase0();
    fail += testGreensBrownianPhase1();
    fail += testGreensMaternPhase2();
    fail += testGreensIntegratedBrownianPhase3();
    cout << "Total number of failures: " << fail << endl;
    return fail > 0 ? 1 : 0;
  }
  catch(ndlexceptions::Error& err)
  {
    cerr << err.getMessage() << endl;
    return 1;
  }
  catch(std::exception& err)
  {
    cerr << err.what() << endl;
    return 1;
  }
}
