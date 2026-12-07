/* CIP-0057: prior-whitened joint HMC target over (η, θ) for dense FTC GPs.

   Free state is η (N) then the CGp hyperparameter block. Latents recover as
   f = μ(X) + U^T η with K = U^T U the kernel-only Gram. Site likelihood via
   essLogLikelihood / essLogLikelihoodGrad; θ gradients through
   cholAdjointUpperBlocked and pkern->getGradTransParams.

   Complements CEss (fixed-θ latents) and CGp hyper-only HMC. */
#ifndef CWHITENEDJOINTTARGET_H
#define CWHITENEDJOINTTARGET_H

#include "CGp.h"
#include "COptimisable.h"
#include "CPosteriorTarget.h"
#include "CMatrix.h"

class CWhitenedJointTarget : public COptimisable, public CPosteriorTarget
{
 public:
  // Borrows gp for the model lifetime. Refuses sparse / non-FTC, multi-output,
  // block likelihoods, optimise-X, learnt scales, free mean params, and EP.
  explicit CWhitenedJointTarget(CGp& gp);

  // Recover f = μ + U^T η at the current state (N x 1).
  void recoverF(CMatrix& f) const;
  const CMatrix& eta() const { return etaState; }
  unsigned int latentDim() const { return N; }
  unsigned int hyperDim() const { return nHyper; }

  // CPosteriorTarget
  void sampledParams(std::vector<SampledParam>& params) const;
  const COptimisable& optimisable() const { return *this; }

  // COptimisable over [η | θ_unconstrained]
  unsigned int getOptNumParams() const;
  void getOptParams(CMatrix& param) const;
  void setOptParams(const CMatrix& param);
  double computeObjectiveGradParams(CMatrix& g) const;
  double computeObjectiveVal() const;

 private:
  void requireSupported() const;
  void refreshFactor() const;
  void syncFFromEta() const;
  double siteLogLikAndGrad(CMatrix& gF) const;
  double siteLogLik() const;
  double hyperPriorLogProb() const;

  CGp& gp;
  unsigned int N;
  unsigned int nHyper;
  CMatrix etaState;           // N x 1
  mutable CMatrix U;          // N x N upper Cholesky
  mutable CMatrix mean;       // N x 1
  mutable CMatrix fState;     // N x 1
  mutable CMatrix Kwork;      // N x N
  mutable CMatrix gF;         // N x 1
  mutable CMatrix Ubar;       // N x N
  mutable CMatrix Kbar;       // N x N
  mutable CMatrix gKern;      // 1 x nKernParams
  mutable CMatrix hyperScratch;
  mutable CMatrix logDensScratch;
  mutable CMatrix hessScratch;
  mutable bool factorFresh;
};

#endif
