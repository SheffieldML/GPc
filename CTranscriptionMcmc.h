/* CIP-0063 Phase 2–3: alternating control-variable + kinetic sampler.

   One outer step:
     1. CControlVar::sweep over f | Y, ψ, θ
     2. Kinetic move on ψ | f, Y:
          Phase A — diagonal Gaussian RW-MH in unconstrained space
          Phase B — CHmc on CTranscriptionModel's CPosteriorTarget

   Kernel hyperparameters θ stay fixed. RW step sizes adapt during burn-in
   (target ~0.25). HMC reuses dual-averaging via adaptKinetic(). */
#ifndef CTRANSCRIPTIONMCMC_H
#define CTRANSCRIPTIONMCMC_H

#include <memory>

#include "CControlVar.h"
#include "CHmc.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CTranscriptionModel.h"

enum class TranscriptionKinetic
{
  RandomWalk,
  Hmc
};

class CTranscriptionMcmc
{
 public:
  // X / Xc are the GP inputs for the latent grid and control sites (usually time).
  // meanX / meanXc may be null (zero mean). rwStep is 1×nPsi unconstrained scales
  // (copied; empty → default 0.05). Kinetic mode defaults to RandomWalk (Phase A).
  CTranscriptionMcmc(CTranscriptionModel& model, const CKern& kern,
                     const CMatrix& X, const CMatrix& Xc,
                     const CMatrix* meanX, const CMatrix* meanXc,
                     unsigned long seed, const CMatrix* rwStepOrNull = 0);

  void setLatent(const CMatrix& f);
  const CMatrix& latent() const { return cv.getState(); }
  const CMatrix& controlState() const { return cv.getControlState(); }

  void setKinetic(TranscriptionKinetic mode);
  TranscriptionKinetic kinetic() const { return kinMode; }

  // HMC tuning (no-op / throw if not in Hmc mode where noted).
  void setHmcStepSize(double eps);
  void setHmcNumLeapfrog(unsigned int steps);
  double hmcStepSize() const;
  CHmc& hmc();
  const CHmc& hmc() const;

  // Outer iteration. adaptSteps: RW EMA on proposal width; ignored for HMC
  // (use adaptKinetic for dual averaging).
  bool step(bool adaptSteps = false);

  // Dual-averaging burn-in for HMC (Hoffman & Gelman), interleaved with CV
  // sweeps. For RandomWalk, runs `burnin` steps with adaptSteps=true.
  void adaptKinetic(unsigned int burnin, double targetAccept = 0.8);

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
  bool kineticMoveRw(bool adaptSteps);
  bool kineticMoveHmc();
  double currentTargetEnergy() const;

  CTranscriptionModel& model;
  CControlVar cv;
  TranscriptionKinetic kinMode;
  std::unique_ptr<CHmc> hmcSampler;
  CMatrix rwStep;       // 1 × nPsi
  CMatrix psiScratch;   // 1 × nPsi
  CMatrix psiProp;      // 1 × nPsi
  unsigned long nKinProposed;
  unsigned long nKinAccepted;
  double lastKinAcceptRate; // EMA for RW adaptation
};

#endif
