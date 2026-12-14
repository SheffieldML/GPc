#include "CTranscriptionMcmc.h"

#include <cmath>

#include "ndlutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {
const double kTargetAccept = 0.25;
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
    nKinProposed(0), nKinAccepted(0), lastKinAcceptRate(kTargetAccept)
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
}

void CTranscriptionMcmc::setLatent(const CMatrix& f)
{
  cv.initialiseFromLatent(f);
  model.setLatent(cv.getState());
}

double CTranscriptionMcmc::kineticAcceptRate() const
{
  if(nKinProposed == 0)
    return 0.0;
  return static_cast<double>(nKinAccepted) / static_cast<double>(nKinProposed);
}

double CTranscriptionMcmc::currentTargetEnergy() const
{
  return model.computeSamplingObjective();
}

bool CTranscriptionMcmc::kineticMove(bool adaptSteps)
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
    const double logAlpha = E - Ep; // Metropolis on energy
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
    const double scale = exp(kAdaptRate * (lastKinAcceptRate - kTargetAccept));
    for(unsigned int j = 0; j < nPsi; j++)
    {
      double s = rwStep.getVal(j) * scale;
      if(s < kStepMin) s = kStepMin;
      if(s > kStepMax) s = kStepMax;
      rwStep.setVal(s, j);
    }
  }
  return accepted;
}

bool CTranscriptionMcmc::step(bool adaptSteps)
{
  const bool lat = cv.sweep();
  const bool kin = kineticMove(adaptSteps);
  return lat || kin;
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
