#include <cmath>
#include <limits>
#include "CEss.h"
#include "CGp.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

namespace {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
const double TWO_PI = 2.0 * M_PI;

void requireEssNoise(const CNoise& noise)
{
  if(noise.blockSize() != 1)
    throw ndlexceptions::Error(
        "CEss: multi-class / block likelihoods (blockSize="
        + ndlstrutil::itoa(noise.blockSize()) + ", type '" + noise.getType()
        + "') are out of scope for the first delivery.");
  if(noise.getType() == "gaussian")
    return;
  if((noise.capabilities() & CNoise::CapPointDerivs) == 0)
    throw ndlexceptions::Error(
        "CEss: unsupported noise type '" + noise.getType()
        + "' (need gaussian or CapPointDerivs elementwise likelihood).");
}

} // namespace

double essLogLikelihood(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                        CMatrix& logDensScratch, CMatrix& hessScratch)
{
  DIMENSIONMATCH(y.dimensionsMatch(f));
  requireEssNoise(noise);
  const std::string t = noise.getType();
  if(t == "gaussian")
  {
    const CGaussianNoise& gn = dynamic_cast<const CGaussianNoise&>(noise);
    logDensScratch.resize(y.getRows(), y.getCols());
    const double* biasPtr = 0;
    // Single-output bias; gaussianLogDensity expects one entry per column.
    // Multi-column Gaussian is not the first-delivery ESS state (N x 1).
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

  double total = 0.0;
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

double essLogLikelihoodGrad(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                            CMatrix& gF, CMatrix& logDensScratch, CMatrix& hessScratch)
{
  DIMENSIONMATCH(y.dimensionsMatch(f));
  requireEssNoise(noise);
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

  double total = 0.0;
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

CEss::CEss(const CMatrix& Uchol, const CMatrix& yin, const CNoise& n,
           const CMatrix* meanOrNull, unsigned long seed)
  : noise(n), N(yin.getRows()), U(Uchol), y(yin),
    mean(yin.getRows(), 1), state(yin.getRows(), 1),
    nu(yin.getRows(), 1), nuPrime(yin.getRows(), 1),
    proposal(yin.getRows(), 1), zScratch(yin.getRows(), 1),
    logDensScratch(yin.getRows(), 1), hessScratch(1, 1),
    currentLogLik(0.0), nLikEvals(0), haveState(false)
{
  requireEssNoise(noise);
  DIMENSIONMATCH(yin.getCols() == 1);
  DIMENSIONMATCH(Uchol.getRows() == N);
  DIMENSIONMATCH(Uchol.getCols() == N);
  if(meanOrNull != 0)
  {
    DIMENSIONMATCH(meanOrNull->getRows() == N);
    DIMENSIONMATCH(meanOrNull->getCols() == 1);
    mean.deepCopy(*meanOrNull);
  }
  else
    mean.zeros();
  state.zeros();
  nu.zeros();
  ndlutil::init_genrand(seed);
}

void CEss::setState(const CMatrix& f)
{
  DIMENSIONMATCH(f.getRows() == N);
  DIMENSIONMATCH(f.getCols() == 1);
  state.deepCopy(f);
  centredFromState();
  currentLogLik = evalLogLik(state);
  haveState = true;
}

void CEss::centredFromState()
{
  for(unsigned int i = 0; i < N; i++)
    nu.setVal(state.getVal(i) - mean.getVal(i), i);
}

void CEss::stateFromCentred()
{
  for(unsigned int i = 0; i < N; i++)
    state.setVal(nu.getVal(i) + mean.getVal(i), i);
}

double CEss::evalLogLik(const CMatrix& f)
{
  nLikEvals++;
  return essLogLikelihood(noise, y, f, logDensScratch, hessScratch);
}

void CEss::drawPriorEllipse()
{
  // ν' = U^T z, z ~ N(0, I); K = U^T U.
  for(unsigned int i = 0; i < N; i++)
    zScratch.setVal(ndlutil::randn(), i);
  nuPrime.gemv(U, zScratch, 1.0, 0.0, "t");
}

bool CEss::step()
{
  if(!haveState)
  {
    // Default start: mean (ν = 0).
    state.deepCopy(mean);
    nu.zeros();
    currentLogLik = evalLogLik(state);
    haveState = true;
  }

  drawPriorEllipse();
  // ndlutil::rand is genrand_real3 → (0, 1), so log is safe.
  const double threshold = currentLogLik + std::log(ndlutil::rand());

  double theta = TWO_PI * ndlutil::rand();
  double thetaMin = theta - TWO_PI;
  double thetaMax = theta;

  for(;;)
  {
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    for(unsigned int i = 0; i < N; i++)
    {
      const double nui = nu.getVal(i) * c + nuPrime.getVal(i) * s;
      proposal.setVal(nui + mean.getVal(i), i);
    }
    const double ll = evalLogLik(proposal);
    if(ll > threshold)
    {
      for(unsigned int i = 0; i < N; i++)
        nu.setVal(proposal.getVal(i) - mean.getVal(i), i);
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
  // Defined here so CGp.o does not reference CEss. Link lines that only need
  // the GP (bgplvm, matio drivers, benches) stay free of CEss.o.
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

void CEss::sample(unsigned int n, CMatrix& samples, CMatrix& logLik)
{
  samples.resize(n, N);
  logLik.resize(n, 1);
  for(unsigned int s = 0; s < n; s++)
  {
    step();
    for(unsigned int i = 0; i < N; i++)
      samples.setVal(state.getVal(i), s, i);
    logLik.setVal(currentLogLik, s, 0);
  }
}
