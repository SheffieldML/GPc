#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include "CEss.h"
#include "CGp.h"
#include "CControlVar.h"
#include "CLatentLogLik.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

namespace {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
const double TWO_PI = 2.0 * M_PI;

void requireEssNoise(const CNoise& noise, unsigned int outputCols)
{
  const unsigned int bs = noise.blockSize();
  if(bs == 0 || outputCols % bs != 0)
    throw ndlexceptions::Error(
        "CEss: output columns (" + ndlstrutil::itoa(outputCols)
        + ") must be a positive multiple of blockSize="
        + ndlstrutil::itoa(bs) + " for noise type '" + noise.getType() + "'.");
  if(noise.getType() == "gaussian")
    return;
  if((noise.capabilities() & CNoise::CapPointDerivs) == 0)
    throw ndlexceptions::Error(
        "CEss: unsupported noise type '" + noise.getType()
        + "' (need gaussian or CapPointDerivs"
        + (bs > 1 ? " block" : " elementwise")
        + " likelihood).");
}

} // namespace

double essLogLikelihood(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                        CMatrix& logDensScratch, CMatrix& hessScratch)
{
  DIMENSIONMATCH(y.dimensionsMatch(f));
  requireEssNoise(noise, y.getCols());
  const std::string t = noise.getType();
  if(t == "gaussian")
  {
    const CGaussianNoise& gn = dynamic_cast<const CGaussianNoise&>(noise);
    logDensScratch.resize(y.getRows(), y.getCols());
    const double* biasPtr = 0;
    double biasVal = 0.0;
    if(y.getCols() == 1 && gn.getOutputDim() >= 1)
    {
      biasVal = gn.getBiasVal(0);
      biasPtr = &biasVal;
    }
    ndlnoise::gaussianLogDensity(logDensScratch, y, f, gn.getVariance(), biasPtr);
    double total = 0.0;
    for(unsigned int i = 0; i < y.getRows(); i++)
      for(unsigned int j = 0; j < y.getCols(); j++)
        total += logDensScratch.getVal(i, j);
    if(!std::isfinite(total))
      return -std::numeric_limits<double>::infinity();
    return total;
  }

  const unsigned int bs = noise.blockSize();
  double total = 0.0;
  if(bs == 1)
  {
    double g = 0.0;
    hessScratch.resize(1, 1);
    for(unsigned int i = 0; i < y.getRows(); i++)
    {
      for(unsigned int j = 0; j < y.getCols(); j++)
      {
        double lp = 0.0;
        const double yi = y.getVal(i, j);
        double fEff = f.getVal(i, j);
        if(t == "probit")
        {
          const CProbitNoise& pn = dynamic_cast<const CProbitNoise&>(noise);
          if(j < pn.getOutputDim())
            fEff += pn.getBiasVal(j);
        }
        noise.pointDerivsBlock(&yi, &fEff, 0, &lp, &g, hessScratch, 0);
        if(!std::isfinite(lp))
          return -std::numeric_limits<double>::infinity();
        total += lp;
      }
    }
    return total;
  }

  hessScratch.resize(bs, bs);
  std::vector<double> yb(bs), fb(bs), gb(bs);
  const unsigned int groups = y.getCols() / bs;
  for(unsigned int i = 0; i < y.getRows(); i++)
  {
    for(unsigned int g = 0; g < groups; g++)
    {
      const unsigned int j0 = g * bs;
      for(unsigned int a = 0; a < bs; a++)
      {
        yb[a] = y.getVal(i, j0 + a);
        fb[a] = f.getVal(i, j0 + a);
      }
      double lp = 0.0;
      noise.pointDerivsBlock(&yb[0], &fb[0], j0, &lp, &gb[0], hessScratch, 0);
      if(!std::isfinite(lp))
        return -std::numeric_limits<double>::infinity();
      total += lp;
    }
  }
  return total;
}

double essLogLikelihoodGrad(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                            CMatrix& gF, CMatrix& logDensScratch, CMatrix& hessScratch)
{
  DIMENSIONMATCH(y.dimensionsMatch(f));
  requireEssNoise(noise, y.getCols());
  gF.resize(y.getRows(), y.getCols());
  const std::string t = noise.getType();
  if(t == "gaussian")
  {
    const CGaussianNoise& gn = dynamic_cast<const CGaussianNoise&>(noise);
    const double sigma2 = gn.getVariance();
    BOUNDCHECK(sigma2 > 0.0);
    const double inv = 1.0 / sigma2;
    double biasVal = 0.0;
    if(y.getCols() == 1 && gn.getOutputDim() >= 1)
      biasVal = gn.getBiasVal(0);
    logDensScratch.resize(y.getRows(), y.getCols());
    double total = 0.0;
    for(unsigned int i = 0; i < y.getRows(); i++)
    {
      for(unsigned int j = 0; j < y.getCols(); j++)
      {
        const double resid = y.getVal(i, j) - f.getVal(i, j) - biasVal;
        const double lp = -0.5 * (ndlutil::LOGTWOPI + std::log(sigma2) + resid * resid * inv);
        if(!std::isfinite(lp))
          return -std::numeric_limits<double>::infinity();
        logDensScratch.setVal(lp, i, j);
        gF.setVal(resid * inv, i, j);
        total += lp;
      }
    }
    return total;
  }

  const unsigned int bs = noise.blockSize();
  double total = 0.0;
  if(bs == 1)
  {
    hessScratch.resize(1, 1);
    for(unsigned int i = 0; i < y.getRows(); i++)
    {
      for(unsigned int j = 0; j < y.getCols(); j++)
      {
        double lp = 0.0;
        double g = 0.0;
        const double yi = y.getVal(i, j);
        double fEff = f.getVal(i, j);
        if(t == "probit")
        {
          const CProbitNoise& pn = dynamic_cast<const CProbitNoise&>(noise);
          if(j < pn.getOutputDim())
            fEff += pn.getBiasVal(j);
        }
        noise.pointDerivsBlock(&yi, &fEff, 0, &lp, &g, hessScratch, 0);
        if(!std::isfinite(lp))
          return -std::numeric_limits<double>::infinity();
        gF.setVal(g, i, j);
        total += lp;
      }
    }
    return total;
  }

  hessScratch.resize(bs, bs);
  std::vector<double> yb(bs), fb(bs), gb(bs);
  const unsigned int groups = y.getCols() / bs;
  for(unsigned int i = 0; i < y.getRows(); i++)
  {
    for(unsigned int g = 0; g < groups; g++)
    {
      const unsigned int j0 = g * bs;
      for(unsigned int a = 0; a < bs; a++)
      {
        yb[a] = y.getVal(i, j0 + a);
        fb[a] = f.getVal(i, j0 + a);
      }
      double lp = 0.0;
      noise.pointDerivsBlock(&yb[0], &fb[0], j0, &lp, &gb[0], hessScratch, 0);
      if(!std::isfinite(lp))
        return -std::numeric_limits<double>::infinity();
      for(unsigned int a = 0; a < bs; a++)
        gF.setVal(gb[a], i, j0 + a);
      total += lp;
    }
  }
  return total;
}

void CEss::initCommon(const CMatrix& Uchol, const CMatrix* meanOrNull,
                      unsigned long seed)
{
  DIMENSIONMATCH(D >= 1);
  DIMENSIONMATCH(Uchol.getRows() == N);
  DIMENSIONMATCH(Uchol.getCols() == N);
  U.deepCopy(Uchol);
  mean.resize(N, D);
  state.resize(N, D);
  nu.resize(N, D);
  nuPrime.resize(N, D);
  proposal.resize(N, D);
  zScratch.resize(N, D);
  if(meanOrNull != 0)
  {
    DIMENSIONMATCH(meanOrNull->getRows() == N);
    DIMENSIONMATCH(meanOrNull->getCols() == D);
    mean.deepCopy(*meanOrNull);
  }
  else
    mean.zeros();
  state.zeros();
  nu.zeros();
  currentLogLik = 0.0;
  nLikEvals = 0;
  haveState = false;
  ndlutil::init_genrand(seed);
}

CEss::CEss(const CMatrix& Uchol, const CLatentLogLik& likIn,
           const CMatrix* meanOrNull, unsigned long seed)
  : yOwned(), ownedLik(), lik(likIn), N(likIn.latentRows()), D(likIn.latentCols())
{
  initCommon(Uchol, meanOrNull, seed);
}

CEss::CEss(const CMatrix& Uchol, const CMatrix& yin, const CNoise& n,
           const CMatrix* meanOrNull, unsigned long seed)
  : yOwned(new CMatrix(yin)),
    ownedLik(new CNoiseLatentLogLik(n, *yOwned)),
    lik(*ownedLik),
    N(yin.getRows()),
    D(yin.getCols())
{
  requireEssNoise(n, D);
  initCommon(Uchol, meanOrNull, seed);
}

void CEss::setState(const CMatrix& f)
{
  DIMENSIONMATCH(f.getRows() == N);
  DIMENSIONMATCH(f.getCols() == D);
  state.deepCopy(f);
  centredFromState();
  currentLogLik = evalLogLik(state);
  haveState = true;
}

void CEss::centredFromState()
{
  for(unsigned int c = 0; c < D; c++)
    for(unsigned int i = 0; i < N; i++)
      nu.setVal(state.getVal(i, c) - mean.getVal(i, c), i, c);
}

void CEss::stateFromCentred()
{
  for(unsigned int c = 0; c < D; c++)
    for(unsigned int i = 0; i < N; i++)
      state.setVal(nu.getVal(i, c) + mean.getVal(i, c), i, c);
}

double CEss::evalLogLik(const CMatrix& f)
{
  nLikEvals++;
  return lik.logLik(f);
}

void CEss::drawPriorEllipse()
{
  for(unsigned int c = 0; c < D; c++)
    for(unsigned int i = 0; i < N; i++)
      zScratch.setVal(ndlutil::randn(), i, c);
  nuPrime.gemm(U, zScratch, 1.0, 0.0, "t", "n");
}

bool CEss::step()
{
  if(!haveState)
  {
    state.deepCopy(mean);
    nu.zeros();
    currentLogLik = evalLogLik(state);
    haveState = true;
  }

  drawPriorEllipse();
  const double threshold = currentLogLik + std::log(ndlutil::rand());

  double theta = TWO_PI * ndlutil::rand();
  double thetaMin = theta - TWO_PI;
  double thetaMax = theta;

  for(;;)
  {
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    for(unsigned int col = 0; col < D; col++)
      for(unsigned int i = 0; i < N; i++)
      {
        const double nui = nu.getVal(i, col) * c + nuPrime.getVal(i, col) * s;
        proposal.setVal(nui + mean.getVal(i, col), i, col);
      }
    const double ll = evalLogLik(proposal);
    if(ll > threshold)
    {
      for(unsigned int col = 0; col < D; col++)
        for(unsigned int i = 0; i < N; i++)
          nu.setVal(proposal.getVal(i, col) - mean.getVal(i, col), i, col);
      stateFromCentred();
      currentLogLik = ll;
      return true;
    }
    if(theta < 0.0)
      thetaMin = theta;
    else
      thetaMax = theta;
    theta = thetaMin + (thetaMax - thetaMin) * ndlutil::rand();
  }
}

void CGp::ellipticalSlice(unsigned int numSamples, unsigned int burnIn, unsigned int thin,
                          unsigned long seed, CMatrix& samples, CMatrix& logLik) const
{
  if(numSamples == 0)
    throw ndlexceptions::Error("CGp::ellipticalSlice: numSamples must be positive.");
  if(thin == 0)
    throw ndlexceptions::Error("CGp::ellipticalSlice: thin must be at least 1.");
  CMatrix U, priorMean, f0;
  prepareEssPrior(U, priorMean, f0);
  CEss ess(U, *py, *pnoise, &priorMean, seed);
  ess.setState(f0);
  for(unsigned int i = 0; i < burnIn; i++)
    ess.step();
  if(thin == 1)
  {
    ess.sample(numSamples, samples, logLik);
    return;
  }
  CMatrix all, allLl;
  ess.sample(numSamples * thin, all, allLl);
  samples.resize(numSamples, all.getCols());
  logLik.resize(numSamples, 1);
  for(unsigned int s = 0; s < numSamples; s++)
  {
    const unsigned int src = (s + 1) * thin - 1;
    for(unsigned int j = 0; j < all.getCols(); j++)
      samples.setVal(all.getVal(src, j), s, j);
    logLik.setVal(allLl.getVal(src), s);
  }
}

void CGp::controlVariableSample(unsigned int numSamples, unsigned int burnIn,
                                unsigned int thin, unsigned long seed,
                                const CControlPlacementOptions& opts,
                                const CMatrix* XcOrNull,
                                CMatrix& samples, CMatrix& logLik,
                                CMatrix& XcOut, double& acceptRateOut,
                                double& residualTraceFractionOut) const
{
  if(numSamples == 0)
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: numSamples must be positive.");
  if(thin == 0)
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: thin must be at least 1.");
  if(isSparseApproximation() || getApproximationType() != FTC)
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: requires a dense FTC prior (got "
        + getApproximationStr() + ").");
  if(isOptimiseX())
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: refuses optimise-X models.");
  if(isOutputScaleLearnt())
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: refuses learnt output scales.");
  if(getOutputDim() != 1)
    throw ndlexceptions::Error(
        "CGp::controlVariableSample: first delivery requires outputDim=1.");

  CMatrix Ujunk, meanJunk, f0;
  prepareEssPrior(Ujunk, meanJunk, f0);

  CNoiseLatentLogLik lik(*pnoise, *py);
  CMatrix meanX(getNumData(), 1);
  if(pmean)
    pmean->compute(meanX, *pX);
  else
    meanX.zeros();

  CMatrix Xc;
  if(XcOrNull != 0)
  {
    DIMENSIONMATCH(XcOrNull->getCols() == pX->getCols());
    if(XcOrNull->getRows() == 0)
      throw ndlexceptions::Error(
          "CGp::controlVariableSample: explicit Xc must be non-empty.");
    Xc.deepCopy(*XcOrNull);
  }
  else
  {
    Xc.resize(1, pX->getCols());
    Xc.resize(0, pX->getCols());
    adaptControlInputs(*pkern, *pX, Xc, lik, &meanX, 0, seed, opts);
  }

  CMatrix meanXc(Xc.getRows(), 1);
  if(pmean)
    pmean->compute(meanXc, Xc);
  else
    meanXc.zeros();

  CControlVar cv(*pkern, *pX, Xc, lik, &meanX, &meanXc, seed);
  cv.initialiseFromLatent(f0);
  for(unsigned int i = 0; i < burnIn; i++)
    cv.sweep();
  cv.sample(numSamples, thin, samples, logLik);
  XcOut.deepCopy(Xc);
  acceptRateOut = cv.acceptRate();
  residualTraceFractionOut = cv.residualTraceFraction();
}

void CEss::sample(unsigned int n, CMatrix& samples, CMatrix& logLik)
{
  samples.resize(n, N * D);
  logLik.resize(n, 1);
  for(unsigned int s = 0; s < n; s++)
  {
    step();
    for(unsigned int c = 0; c < D; c++)
      for(unsigned int i = 0; i < N; i++)
        samples.setVal(state.getVal(i, c), s, i + N * c);
    logLik.setVal(currentLogLik, s, 0);
  }
}
