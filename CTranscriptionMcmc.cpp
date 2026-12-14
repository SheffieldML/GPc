#include "CTranscriptionMcmc.h"

#include <cmath>

#include "ndlutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {
const double kTargetAcceptRw = 0.25;
const double kAdaptRate = 0.05;
const double kStepMin = 1e-4;
const double kStepMax = 2.0;
} // namespace

CTranscriptionMcmc::CTranscriptionMcmc(CTranscriptionModel& modelIn,
                                       const CKern& kern,
                                       const CMatrix& X, const CMatrix& Xc,
                                       const CMatrix* meanX, const CMatrix* meanXc,
                                       unsigned long seed,
                                       const CMatrix* rwStepOrNull)
  : model(modelIn),
    cv(kern, X, Xc, modelIn, meanX, meanXc, seed),
    kinMode(TranscriptionKinetic::RandomWalk),
    nKinProposed(0), nKinAccepted(0), lastKinAcceptRate(kTargetAcceptRw)
{
  model.assertIdentifiability();
  model.assertProper();
  const unsigned int nPsi = model.getOptNumParams();
  rwStep.resize(1, nPsi);
  if(rwStepOrNull != 0)
  {
    DIMENSIONMATCH(rwStepOrNull->getRows() == 1);
    DIMENSIONMATCH(rwStepOrNull->getCols() == nPsi);
    rwStep.deepCopy(*rwStepOrNull);
  }
  else
    rwStep.setVals(0.05);
  psiScratch.resize(1, nPsi);
  psiProp.resize(1, nPsi);
  // Do not re-seed: CControlVar already initialised the shared RNG.
  hmcSampler.reset(new CHmc(model, model, seed, false));
  hmcSampler->setStepSize(0.05);
  hmcSampler->setNumLeapfrog(8);
}

void CTranscriptionMcmc::setLatent(const CMatrix& f)
{
  cv.initialiseFromLatent(f);
  model.setLatent(cv.getState());
  if(hmcSampler)
    hmcSampler->invalidate();
}

void CTranscriptionMcmc::setKinetic(TranscriptionKinetic mode)
{
  kinMode = mode;
  if(hmcSampler)
    hmcSampler->invalidate();
}

void CTranscriptionMcmc::setHmcStepSize(double eps)
{
  hmcSampler->setStepSize(eps);
}

void CTranscriptionMcmc::setHmcNumLeapfrog(unsigned int steps)
{
  hmcSampler->setNumLeapfrog(steps);
}

double CTranscriptionMcmc::hmcStepSize() const
{
  return hmcSampler->getStepSize();
}

CHmc& CTranscriptionMcmc::hmc()
{
  return *hmcSampler;
}

const CHmc& CTranscriptionMcmc::hmc() const
{
  return *hmcSampler;
}

double CTranscriptionMcmc::kineticAcceptRate() const
{
  if(kinMode == TranscriptionKinetic::Hmc)
    return hmcSampler->acceptRate();
  if(nKinProposed == 0)
    return 0.0;
  return static_cast<double>(nKinAccepted) / static_cast<double>(nKinProposed);
}

double CTranscriptionMcmc::currentTargetEnergy() const
{
  return model.computeSamplingObjective();
}

bool CTranscriptionMcmc::kineticMoveRw(bool adaptSteps)
{
  const unsigned int nPsi = model.getOptNumParams();
  if(nPsi == 0)
    return false;

  model.setLatent(cv.getState());
  model.getOptParams(psiScratch);
  const double E = currentTargetEnergy();

  for(unsigned int j = 0; j < nPsi; j++)
    psiProp.setVal(psiScratch.getVal(j) + rwStep.getVal(j) * ndlutil::randn(), j);

  model.setOptParams(psiProp);
  const double Ep = currentTargetEnergy();
  nKinProposed++;

  bool accepted = false;
  if(isfinite(Ep) && isfinite(E))
  {
    const double logAlpha = E - Ep;
    if(log(ndlutil::rand()) < logAlpha)
    {
      accepted = true;
      nKinAccepted++;
    }
  }
  if(!accepted)
    model.setOptParams(psiScratch);

  if(adaptSteps)
  {
    const double a = accepted ? 1.0 : 0.0;
    lastKinAcceptRate = (1.0 - kAdaptRate) * lastKinAcceptRate + kAdaptRate * a;
    const double scale = exp(kAdaptRate * (lastKinAcceptRate - kTargetAcceptRw));
    for(unsigned int j = 0; j < nPsi; j++)
    {
      double s = rwStep.getVal(j) * scale;
      if(s < kStepMin) s = kStepMin;
      if(s > kStepMax) s = kStepMax;
      rwStep.setVal(s, j);
    }
  }
  if(hmcSampler)
    hmcSampler->invalidate();
  return accepted;
}

bool CTranscriptionMcmc::kineticMoveHmc()
{
  if(model.getOptNumParams() == 0)
    return false;
  model.setLatent(cv.getState());
  hmcSampler->invalidate();
  const bool accepted = hmcSampler->step();
  nKinProposed++;
  if(accepted)
    nKinAccepted++;
  return accepted;
}

bool CTranscriptionMcmc::step(bool adaptSteps)
{
  const bool lat = cv.sweep();
  bool kin = false;
  if(kinMode == TranscriptionKinetic::Hmc)
    kin = kineticMoveHmc();
  else
    kin = kineticMoveRw(adaptSteps);
  return lat || kin;
}

void CTranscriptionMcmc::adaptKinetic(unsigned int burnin, double targetAccept)
{
  if(burnin == 0)
    return;
  if(kinMode == TranscriptionKinetic::RandomWalk)
  {
    for(unsigned int i = 0; i < burnin; i++)
      step(true);
    nKinProposed = 0;
    nKinAccepted = 0;
    return;
  }

  // Dual averaging on the HMC step size, interleaved with CV sweeps so ε is
  // tuned under the alternating target (same scheme as CHmc::adaptStepSize).
  double stepSize = hmcSampler->getStepSize();
  const double mu = log(10.0 * stepSize);
  const double gamma = 0.05, t0 = 10.0, kappa = 0.75;
  double Hbar = 0.0, logEpsBar = 0.0;
  for(unsigned int m = 1; m <= burnin; m++)
  {
    cv.sweep();
    model.setLatent(cv.getState());
    hmcSampler->invalidate();
    hmcSampler->setStepSize(stepSize);
    hmcSampler->step();
    const double alpha = hmcSampler->lastAcceptProb();
    const double w = 1.0 / ((double)m + t0);
    Hbar = (1.0 - w) * Hbar + w * (targetAccept - alpha);
    const double logEps = mu - sqrt((double)m) / gamma * Hbar;
    const double eta = pow((double)m, -kappa);
    logEpsBar = eta * logEps + (1.0 - eta) * logEpsBar;
    stepSize = exp(logEps);
  }
  hmcSampler->setStepSize(exp(logEpsBar));
  hmcSampler->resetAcceptStats();
  nKinProposed = 0;
  nKinAccepted = 0;
}

void CTranscriptionMcmc::sample(unsigned int n, unsigned int thin,
                                CMatrix& fSamples, CMatrix& psiSamples,
                                CMatrix& logLik)
{
  if(n == 0)
    throw ndlexceptions::Error("CTranscriptionMcmc::sample: n must be positive");
  if(thin == 0)
    throw ndlexceptions::Error("CTranscriptionMcmc::sample: thin must be >= 1");
  const unsigned int P = model.latentRows();
  const unsigned int nPsi = model.getOptNumParams();
  fSamples.resize(n, P);
  psiSamples.resize(n, nPsi);
  logLik.resize(n, 1);
  for(unsigned int s = 0; s < n; s++)
  {
    for(unsigned int t = 0; t < thin; t++)
      step(false);
    model.setLatent(cv.getState());
    const CMatrix& f = cv.getState();
    for(unsigned int i = 0; i < P; i++)
      fSamples.setVal(f.getVal(i), s, i);
    model.getOptParams(psiScratch);
    for(unsigned int j = 0; j < nPsi; j++)
      psiSamples.setVal(psiScratch.getVal(j), s, j);
    logLik.setVal(model.logLik(f), s);
  }
}
