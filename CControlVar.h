/* CIP-0062 Phase 2: control-variable Metropolis–Hastings for dense GP latents.

   Titsias, Lawrence & Rattray (NIPS 2008). Samples p(f | y, θ) at fixed
   hyperparameters using M ≪ N control variables at explicit inputs Xc.
   Placement / adaptive M is Phase 3. First delivery requires D=1. */
#ifndef CCONTROLVAR_H
#define CCONTROLVAR_H

#include "CKern.h"
#include "CLatentLogLik.h"
#include "CMatrix.h"

class CControlVar
{
 public:
  // Builds kernel-only Kff, Kfc, Kcc (never noise-augmented) and factors A, P, R.
  // meanX (N×D) / meanXc (M×D) may be null (zero mean). D must be 1.
  CControlVar(const CKern& kern, const CMatrix& X, const CMatrix& Xc,
              const CLatentLogLik& lik, const CMatrix* meanX,
              const CMatrix* meanXc, unsigned long seed);

  void setState(const CMatrix& f, const CMatrix& fc);
  // Draw ν_c ~ p(ν_c | ν) from the exact conditional, then set state.
  void initialiseFromLatent(const CMatrix& f);

  // One scan over all control variables. True if any proposal was accepted.
  bool sweep();
  // Draw n states after the current one, thinning by `thin` sweeps between
  // retained draws. samples is n × N; logLik is n × 1.
  void sample(unsigned int n, unsigned int thin, CMatrix& samples, CMatrix& logLik);

  const CMatrix& getState() const { return state; }
  const CMatrix& getControlState() const { return fc; }

  double acceptRate() const;
  unsigned int numControl() const { return M; }
  unsigned int residualRank() const { return rank; }
  double residualTraceFraction() const { return gOverTrKff; }
  double discardedTrace() const { return discardedTr; }
  double kccJitter() const { return kccJit; }
  unsigned long likelihoodEvals() const { return nLikEvals; }
  double lastLogLik() const { return currentLogLik; }

 private:
  double evalLogLik(const CMatrix& f);
  void recomputeCaches();
  void drawResidual(CMatrix& e);
  void proposeSite(unsigned int i, double& nuCiProp, CMatrix& mProp, CMatrix& fProp);

  const CLatentLogLik& lik;
  unsigned int N;
  unsigned int M;
  unsigned int D;
  unsigned int rank;

  CMatrix mean;      // N × 1
  CMatrix meanC;     // M × 1
  CMatrix A;         // N × M = Kfc P
  CMatrix P;         // M × M = Kcc^{-1}
  CMatrix R;         // r × N, Σ ≈ Rᵀ R
  CMatrix Uff;       // N × N upper Cholesky of Kff (initFromLatent)
  CMatrix Kfc;       // N × M (kept for initFromLatent)
  CMatrix Kcc;       // M × M

  CMatrix state;     // N × 1 current f
  CMatrix fc;        // M × 1 current f_c
  CMatrix nuC;       // M × 1 centred control state
  CMatrix m;         // N × 1 = A ν_c
  CMatrix PnuC;      // M × 1 = P ν_c

  // Workspace (no alloc in sweep).
  CMatrix mProp;
  CMatrix fProp;
  CMatrix eScratch;
  CMatrix zScratch;
  CMatrix alphaScratch; // N × 1 for initFromLatent
  CMatrix ScScratch;    // M × M conditional cov of ν_c | ν

  double currentLogLik;
  double gOverTrKff;
  double discardedTr;
  double kccJit;
  unsigned long nLikEvals;
  unsigned long nProposed;
  unsigned long nAccepted;
  bool haveState;
};

#endif
