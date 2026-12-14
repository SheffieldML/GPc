/* CIP-0053 / CIP-005A: Elliptical slice sampling of dense GP latents at fixed θ.

   Target: p(f | y, θ) ∝ N(f; μ(X), K_θ) L(y | f), with K the kernel Gram
   (not noise-augmented). Murray, Adams & MacKay (AISTATS 2010).

   Joint prior for multi-output / block likelihoods is I_D ⊗ K: a single N×N
   Cholesky U is shared across output columns (CIP-005A). State is N×D with
   D = outputDim (one-hot / Laplace fhat layout).

   CIP-0063: also accepts CLatentLogLik directly (ODE / non-site likelihoods).
   The CNoise constructor is a thin wrapper via CNoiseLatentLogLik.

   Complements CHmc (hyperparameters via COptimisable). Current f lives here,
   not on CNoise. No allocations in the accept / bracket-shrink loop beyond
   workspace reserved at construction. */
#ifndef CESS_H
#define CESS_H

#include <memory>

#include "CMatrix.h"
#include "CNoise.h"
#include "CLatentLogLik.h"

// Sum of site log p(y | f). Elementwise (blockSize=1): per entry. Block
// (blockSize=K>1, CapPointDerivs): per row, pointDerivsBlock on K-vectors.
// Gaussian uses ndlnoise::gaussianLogDensity. logDensScratch is resized on the
// Gaussian path; hessScratch holds the negative-Hessian slot (1×1 or K×K).
// Throws a typed error without CapPointDerivs (e.g. robust-max) or when
// output columns are not a multiple of blockSize.
double essLogLikelihood(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                        CMatrix& logDensScratch, CMatrix& hessScratch);

// Site scores g_f = ∂log L / ∂f (N×D). Returns the same scalar as
// essLogLikelihood; fills gF. Same noise contract.
double essLogLikelihoodGrad(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                            CMatrix& gF, CMatrix& logDensScratch, CMatrix& hessScratch);

class CEss
{
 public:
  // Uchol is upper-triangular with K = U^T U (GPc jitChol convention).
  // meanOrNull is μ(X) as N×D (null → zeros). y and the latent state are N×D;
  // D=1 recovers CIP-0053 elementwise. Prior ellipse uses the shared U on each
  // output column (I_D ⊗ K).
  CEss(const CMatrix& Uchol, const CMatrix& y, const CNoise& noise,
       const CMatrix* meanOrNull, unsigned long seed);

  // CIP-0063: target L(y|f) through the CIP-0062 seam (e.g. CTranscriptionModel).
  CEss(const CMatrix& Uchol, const CLatentLogLik& lik,
       const CMatrix* meanOrNull, unsigned long seed);

  void setState(const CMatrix& f);
  const CMatrix& getState() const { return state; }

  // One ESS transition. Always accepts after bracket shrink (Murray).
  bool step();
  // Draw n states after the current one. samples is n × (N*D) with column-major
  // flatten over outputs: samples(s, i + N*c) = f(i, c). logLik is n × 1.
  void sample(unsigned int n, CMatrix& samples, CMatrix& logLik);

  unsigned int likelihoodEvals() const { return nLikEvals; }
  double lastLogLik() const { return currentLogLik; }
  unsigned int dim() const { return N; }
  unsigned int outputDim() const { return D; }

 private:
  void initCommon(const CMatrix& Uchol, const CMatrix* meanOrNull,
                  unsigned long seed);

  double evalLogLik(const CMatrix& f);
  void centredFromState();
  void stateFromCentred();
  void drawPriorEllipse();

  // Noise ctor owns a y copy + adapter; seam ctor leaves both null.
  std::unique_ptr<CMatrix> yOwned;
  std::unique_ptr<CNoiseLatentLogLik> ownedLik;
  const CLatentLogLik& lik;
  unsigned int N;
  unsigned int D;
  CMatrix U;          // N x N upper Cholesky (shared across outputs)
  CMatrix mean;       // N x D
  CMatrix state;      // N x D current f = ν + μ
  CMatrix nu;         // N x D centred state
  CMatrix nuPrime;    // N x D prior ellipse draw
  CMatrix proposal;   // N x D proposed f
  CMatrix zScratch;   // N x D standard normals
  double currentLogLik;
  unsigned int nLikEvals;
  bool haveState;
};

#endif
