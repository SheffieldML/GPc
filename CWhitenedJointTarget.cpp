#include "CWhitenedJointTarget.h"
#include "CEss.h"
#include "CCholAdjoint.h"
#include "CKern.h"
#include "CNoise.h"
#include "CMean.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace std;

namespace {

void halveOffDiagSymmetric(CMatrix& S)
{
  const unsigned int n = S.getRows();
  DIMENSIONMATCH(S.isSquare());
  for(unsigned int i = 0; i < n; i++)
  {
    for(unsigned int j = i + 1; j < n; j++)
    {
      const double v = 0.5 * S.getVal(i, j);
      S.setVal(v, i, j);
      S.setVal(v, j, i);
    }
  }
  S.setSymmetric(true);
}

} // namespace

CWhitenedJointTarget::CWhitenedJointTarget(CGp& model)
  : gp(model), N(model.getNumData()), nHyper(0), freezeHyper(false),
    etaState(model.getNumData(), 1),
    U(model.getNumData(), model.getNumData()),
    mean(model.getNumData(), 1),
    fState(model.getNumData(), 1),
    Kwork(model.getNumData(), model.getNumData()),
    gF(model.getNumData(), 1),
    Ubar(model.getNumData(), model.getNumData()),
    Kbar(model.getNumData(), model.getNumData()),
    logDensScratch(model.getNumData(), 1),
    hessScratch(1, 1),
    factorFresh(false)
{
  requireSupported();
  nHyper = gp.getOptNumParams();
  hyperScratch.resize(1, nHyper == 0 ? 1 : nHyper);
  gKern.resize(1, gp.getKernel()->getNumParams() == 0 ? 1 : gp.getKernel()->getNumParams());
  etaState.zeros();
  fState.zeros();
  // Initialise η from prepareEssPrior's f0: η = U^{-T}(f0 - μ).
  CMatrix U0, mean0, f0;
  gp.prepareEssPrior(U0, mean0, f0);
  U.deepCopy(U0);
  mean.deepCopy(mean0);
  CMatrix centred(N, 1);
  for(unsigned int i = 0; i < N; i++)
    centred.setVal(f0.getVal(i) - mean.getVal(i), i);
  // Solve U^T η = centred  ⇒  trsm left, upper, transpose.
  etaState.deepCopy(centred);
  etaState.trsm(U, 1.0, "L", "U", "T", "N");
  factorFresh = true;
  syncFFromEta();
}

void CWhitenedJointTarget::requireSupported() const
{
  if(gp.isSparseApproximation() || gp.getApproximationType() != CGp::FTC)
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: dense FTC required (got "
        + gp.getApproximationStr() + ").");
  if(gp.getNoise() == 0)
    throw ndlexceptions::Error("CWhitenedJointTarget: missing noise model.");
  // Prefer the block-likelihood message over single-output when both apply
  // (softmax / robust-max expose D = numClasses).
  if(gp.getNoise()->blockSize() != 1)
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: block likelihood type '"
        + gp.getNoise()->getType() + "' is not supported.");
  if(gp.getOutputDim() != 1)
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: first delivery is single-output.");
  if(gp.isOptimiseX())
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: optimising X is out of scope.");
  if(gp.isOutputScaleLearnt())
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: learnt output scales are out of scope.");
  if(gp.isEpInference())
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: EP inference is out of scope for the joint target.");
  // Ensure CGp can describe its hyper block (same contract as hyper HMC).
  // Free mean parameters make sampledParams disagree with getOptNumParams and
  // throw; that refusal is intentional for the first delivery.
  vector<SampledParam> probe;
  gp.sampledParams(probe);
  if(probe.size() != gp.getOptNumParams())
    throw ndlexceptions::Error(
        "CWhitenedJointTarget: CGp::sampledParams disagrees with getOptNumParams.");
}

void CWhitenedJointTarget::refreshFactor() const
{
  if(factorFresh)
    return;
  const unsigned int n = N;
  Kwork.resize(n, n);
  gp.getKernel()->compute(Kwork, *gp.pX);
  Kwork.setSymmetric(true);
  gp.assertEssKernelOnlyGram(Kwork);
  U.resize(n, n);
  U.jitChol(Kwork);
  mean.resize(n, 1);
  if(gp.getMean() != 0)
    gp.getMean()->compute(mean, *gp.pX);
  else
    mean.zeros();
  factorFresh = true;
}

void CWhitenedJointTarget::syncFFromEta() const
{
  refreshFactor();
  // f = μ + U^T η
  fState.resize(N, 1);
  fState.gemv(U, etaState, 1.0, 0.0, "t");
  fState.axpy(mean, 1.0);
}

void CWhitenedJointTarget::recoverF(CMatrix& f) const
{
  syncFFromEta();
  f.deepCopy(fState);
}

void CWhitenedJointTarget::setFreezeHyper(bool freeze)
{
  freezeHyper = freeze;
}

void CWhitenedJointTarget::recoverFFromParams(const CMatrix& paramRow, CMatrix& f)
{
  // Accept a full joint row or an η-only row (when hypers are frozen).
  if(paramRow.getRows() == 1 && paramRow.getCols() == getOptNumParams())
  {
    setOptParams(paramRow);
  }
  else if(paramRow.getRows() == 1 && paramRow.getCols() == N)
  {
    CMatrix packed(1, getOptNumParams());
    for(unsigned int i = 0; i < N; i++)
      packed.setVal(paramRow.getVal(i), i);
    if(!freezeHyper && nHyper > 0)
    {
      hyperScratch.resize(1, nHyper);
      gp.getOptParams(hyperScratch);
      for(unsigned int j = 0; j < nHyper; j++)
        packed.setVal(hyperScratch.getVal(j), N + j);
    }
    setOptParams(packed);
  }
  else if(paramRow.getRows() == N && paramRow.getCols() == 1)
  {
    CMatrix row(1, N);
    for(unsigned int i = 0; i < N; i++)
      row.setVal(paramRow.getVal(i), i);
    recoverFFromParams(row, f);
    return;
  }
  else
    throw ndlexceptions::Error(
        "CWhitenedJointTarget::recoverFFromParams: expected 1xP or Nx1.");
  recoverF(f);
}

unsigned int CWhitenedJointTarget::getOptNumParams() const
{
  return freezeHyper ? N : (N + nHyper);
}

void CWhitenedJointTarget::getOptParams(CMatrix& param) const
{
  DIMENSIONMATCH(param.getRows() == 1);
  DIMENSIONMATCH(param.getCols() == getOptNumParams());
  for(unsigned int i = 0; i < N; i++)
    param.setVal(etaState.getVal(i), i);
  if(!freezeHyper && nHyper > 0)
  {
    hyperScratch.resize(1, nHyper);
    gp.getOptParams(hyperScratch);
    for(unsigned int j = 0; j < nHyper; j++)
      param.setVal(hyperScratch.getVal(j), N + j);
  }
}

void CWhitenedJointTarget::setOptParams(const CMatrix& param)
{
  DIMENSIONMATCH(param.getRows() == 1);
  DIMENSIONMATCH(param.getCols() == getOptNumParams());
  for(unsigned int i = 0; i < N; i++)
    etaState.setVal(param.getVal(i), i);
  if(!freezeHyper && nHyper > 0)
  {
    hyperScratch.resize(1, nHyper);
    for(unsigned int j = 0; j < nHyper; j++)
      hyperScratch.setVal(param.getVal(N + j), j);
    gp.setOptParams(hyperScratch);
    factorFresh = false;
  }
  // Frozen θ: U is unchanged; only η moved.
  if(freezeHyper)
    syncFFromEta();
  else
  {
    factorFresh = false;
    syncFFromEta();
  }
}

void CWhitenedJointTarget::sampledParams(vector<SampledParam>& params) const
{
  params.clear();
  params.reserve(getOptNumParams());
  for(unsigned int i = 0; i < N; i++)
  {
    SampledParam sp;
    sp.name = "eta[" + ndlstrutil::itoa((int)i) + "]";
    sp.transform = 0;
    sp.hasPrior = true; // standard normal
    sp.constrainedValue = etaState.getVal(i);
    params.push_back(sp);
  }
  if(freezeHyper)
    return;
  vector<SampledParam> hyper;
  gp.sampledParams(hyper);
  for(size_t j = 0; j < hyper.size(); j++)
    params.push_back(hyper[j]);
}

double CWhitenedJointTarget::hyperPriorLogProb() const
{
  double L = gp.getKernel()->priorLogProb();
  if(gp.addsLikelihoodVarianceToGram() && !gp.isLikelihoodVarianceFixed())
    L += gp.noisePriorLogProb();
  return L;
}

double CWhitenedJointTarget::siteLogLik() const
{
  syncFFromEta();
  return essLogLikelihood(*gp.getNoise(), *gp.py, fState, logDensScratch, hessScratch);
}

double CWhitenedJointTarget::siteLogLikAndGrad(CMatrix& gOut) const
{
  syncFFromEta();
  return essLogLikelihoodGrad(*gp.getNoise(), *gp.py, fState, gOut,
                              logDensScratch, hessScratch);
}

double CWhitenedJointTarget::computeObjectiveVal() const
{
  syncFFromEta();
  const double logL = siteLogLik();
  if(!std::isfinite(logL))
    return std::numeric_limits<double>::infinity();
  double quad = 0.0;
  for(unsigned int i = 0; i < N; i++)
  {
    const double e = etaState.getVal(i);
    quad += e * e;
  }
  // E = ½||η||² - log L - log p(θ)  (Jacobian added by CPosteriorTarget)
  return 0.5 * quad - logL - hyperPriorLogProb();
}

double CWhitenedJointTarget::computeObjectiveGradParams(CMatrix& g) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == getOptNumParams());
  const double logL = siteLogLikAndGrad(gF);
  if(!std::isfinite(logL))
  {
    g.zeros();
    return std::numeric_limits<double>::infinity();
  }

  // ∇_η E = η - U g_f
  CMatrix Ug(N, 1);
  Ug.gemv(U, gF, 1.0, 0.0, "n");
  for(unsigned int i = 0; i < N; i++)
    g.setVal(etaState.getVal(i) - Ug.getVal(i), i);

  // ∇_θ through f: Ubar = η g_f^T, Kbar = cholAdjoint(U, Ubar), half off-diag.
  Ubar.resize(N, N);
  Ubar.zeros();
  for(unsigned int i = 0; i < N; i++)
  {
    const double ei = etaState.getVal(i);
    for(unsigned int j = 0; j < N; j++)
      Ubar.setVal(ei * gF.getVal(j), i, j);
  }
  cholAdjointUpperBlocked(Kbar, U, Ubar);
  halveOffDiagSymmetric(Kbar);

  // getGradTransParams returns ∇_a (⟨Kbar, K⟩ + log p_kern) in unconstrained space.
  // Energy needs -that for the kernel block (and -variance site/prior terms).
  const unsigned int nKern = gp.getKernel()->getNumParams();
  gKern.resize(1, nKern == 0 ? 1 : nKern);
  gKern.zeros();
  if(nKern > 0)
    gp.getKernel()->getGradTransParams(gKern, *gp.pX, Kbar, true);

  // Pack into hyper slice in CGp::getOptParams order (fixed/tied skipped).
  if(!freezeHyper && nHyper > 0)
  {
    hyperScratch.resize(1, nHyper);
    hyperScratch.zeros();
    unsigned int counter = 0;
    for(unsigned int i = 0; i < nKern; i++)
    {
      if(gp.isKernParamFixed(i) || gp.isKernParamTiedFollower(i))
        continue;
      // ∇_a E = -∇_a (log L + log p)
      hyperScratch.setVal(-gKern.getVal(i), counter);
      counter++;
    }
    if(gp.addsLikelihoodVarianceToGram() && !gp.isLikelihoodVarianceFixed())
    {
      // Site score w.r.t. σ² at fixed f (Gaussian only).
      const CGaussianNoise* gn = dynamic_cast<const CGaussianNoise*>(gp.getNoise());
      if(gn == 0)
        throw ndlexceptions::Error(
            "CWhitenedJointTarget: likelihood.variance requires Gaussian noise.");
      const double sigma2 = gn->getVariance();
      BOUNDCHECK(sigma2 > 0.0);
      double biasVal = 0.0;
      if(gn->getOutputDim() >= 1)
        biasVal = gn->getBiasVal(0);
      double dLogL = 0.0;
      for(unsigned int i = 0; i < N; i++)
      {
        const double resid = gp.py->getVal(i) - fState.getVal(i) - biasVal;
        dLogL += -0.5 / sigma2 + 0.5 * resid * resid / (sigma2 * sigma2);
      }
      dLogL += gp.noisePriorGradVariance();
      // Find transform from sampledParams for likelihood.variance.
      vector<SampledParam> hyper;
      gp.sampledParams(hyper);
      const CTransform* tr = 0;
      for(size_t k = 0; k < hyper.size(); k++)
      {
        if(hyper[k].name == "likelihood.variance")
        {
          tr = hyper[k].transform;
          break;
        }
      }
      if(tr == 0)
        throw ndlexceptions::Error(
            "CWhitenedJointTarget: missing transform for likelihood.variance.");
      const double ga = -dLogL * tr->gradfact(sigma2);
      hyperScratch.setVal(ga, counter);
      counter++;
    }
    if(counter != nHyper)
      throw ndlexceptions::Error(
          "CWhitenedJointTarget: hyper gradient packing mismatch ("
          + ndlstrutil::itoa((int)counter) + " vs "
          + ndlstrutil::itoa((int)nHyper) + ").");
    for(unsigned int j = 0; j < nHyper; j++)
      g.setVal(hyperScratch.getVal(j), N + j);
  }

  double quad = 0.0;
  for(unsigned int i = 0; i < N; i++)
  {
    const double e = etaState.getVal(i);
    quad += e * e;
  }
  return 0.5 * quad - logL - hyperPriorLogProb();
}
