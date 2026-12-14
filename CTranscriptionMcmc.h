/* CIP-0063 Phase 2: alternating control-variable + kinetic random-walk sampler.

   One outer step:
     1. CControlVar::sweep over f | Y, ψ, θ
     2. Diagonal Gaussian RW-MH on unconstrained ψ | f, Y (Phase A)

   Kernel hyperparameters θ stay fixed. Step sizes for ψ adapt during burn-in
   only (target acceptance ~0.25). */
#ifndef CTRANSCRIPTIONMCMC_H
#define CTRANSCRIPTIONMCMC_H

#include "CControlVar.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CTranscriptionModel.h"

class CTranscriptionMcmc
{
 public:
  // X / Xc are the GP inputs for the latent grid and control sites (usually time).
  // meanX / meanXc may be null (zero mean). rwStep is 1×nPsi unconstrained scales
  // (copied; resized to getOptNumParams() if empty → default 0.05).
  CTranscriptionMcmc(CTranscriptionModel& model, const CKern& kern,
                     const CMatrix& X, const CMatrix& Xc,
                     const CMatrix* meanX, const CMatrix* meanXc,
                     unsigned long seed, const CMatrix* rwStepOrNull = 0);

  void setLatent(const CMatrix& f);
  const CMatrix& latent() const { return cv.getState(); }
  const CMatrix& controlState() const { return cv.getControlState(); }

  // Outer iteration. If adaptSteps, rescale RW widths from the kinetic accept rate.
  bool step(bool adaptSteps = false);

  // Draw n outer states after burn-in handled by the caller. fSamples: n×P;
  // psiSamples: n×nPsi (unconstrained); logLik: n×1 site log p(Y|f,ψ).
  void sample(unsigned int n, unsigned int thin,
              CMatrix& fSamples, CMatrix& psiSamples, CMatrix& logLik);

  double latentAcceptRate() const { return cv.acceptRate(); }
  double kineticAcceptRate() const;
  const CMatrix& kineticStepSizes() const { return rwStep; }
  unsigned long kineticProposed() const { return nKinProposed; }
  unsigned long kineticAccepted() const { return nKinAccepted; }

 private:
  bool kineticMove(bool adaptSteps);
  double currentTargetEnergy() const;

  CTranscriptionModel& model;
  CControlVar cv;
  CMatrix rwStep;       // 1 × nPsi
  CMatrix psiScratch;   // 1 × nPsi
  CMatrix psiProp;      // 1 × nPsi
  unsigned long nKinProposed;
  unsigned long nKinAccepted;
  double lastKinAcceptRate; // EMA for adaptation
};

#endif
