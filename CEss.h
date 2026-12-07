/* CIP-0053: Elliptical slice sampling of dense GP latents at fixed θ.

   Target: p(f | y, θ) ∝ N(f; μ(X), K_θ) L(y | f), with K the kernel Gram
   (not noise-augmented). Murray, Adams & MacKay (AISTATS 2010).

   Complements CHmc (hyperparameters via COptimisable). Current f lives here,
   not on CNoise. No allocations in the accept / bracket-shrink loop beyond
   workspace reserved at construction. */
#ifndef CESS_H
#define CESS_H

#include "CMatrix.h"
#include "CNoise.h"

// Sum of site log p(y_i | f_i) for elementwise likelihoods (CIP-0053).
// Gaussian uses ndlnoise::gaussianLogDensity; other Phase-1 families use
// pointDerivsBlock (logp only). logDensScratch must be writable; it is resized
// to y when the Gaussian path runs (no-op when the shape already matches).
// hessScratch is the 1x1 negative-Hessian slot for pointDerivsBlock.
// Throws a typed error for block / unsupported noise. Dimension checks run
// before any site evaluation.
double essLogLikelihood(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                        CMatrix& logDensScratch, CMatrix& hessScratch);

// Site scores g_f = ∂log L / ∂f (N x 1) for CIP-0057 whitened joint HMC.
// Returns the same scalar as essLogLikelihood; fills gF. Same noise contract.
double essLogLikelihoodGrad(const CNoise& noise, const CMatrix& y, const CMatrix& f,
                            CMatrix& gF, CMatrix& logDensScratch, CMatrix& hessScratch);

class CEss
{
 public:
  // Uchol is upper-triangular with K = U^T U (GPc jitChol convention).
  // meanOrNull is μ(X); null means zero mean. y and the latent state are N x 1
  // for the first delivery (elementwise single-output).
  CEss(const CMatrix& Uchol, const CMatrix& y, const CNoise& noise,
       const CMatrix* meanOrNull, unsigned long seed);

  void setState(const CMatrix& f);
  const CMatrix& getState() const { return state; }

  // One ESS transition. Always accepts after bracket shrink (Murray).
  bool step();
  // Draw n states after the current one. samples is n x N; logLik is n x 1.
  void sample(unsigned int n, CMatrix& samples, CMatrix& logLik);

  unsigned int likelihoodEvals() const { return nLikEvals; }
  double lastLogLik() const { return currentLogLik; }
  unsigned int dim() const { return N; }

 private:
  double evalLogLik(const CMatrix& f);
  void centredFromState();
  void stateFromCentred();
  void drawPriorEllipse();

  const CNoise& noise;
  unsigned int N;
  CMatrix U;          // N x N upper Cholesky
  CMatrix y;          // N x 1 observations
  CMatrix mean;       // N x 1
  CMatrix state;      // N x 1 current f = ν + μ
  CMatrix nu;         // N x 1 centred state
  CMatrix nuPrime;    // N x 1 prior ellipse draw
  CMatrix proposal;   // N x 1 proposed f
  CMatrix zScratch;   // N x 1 standard normals
  CMatrix logDensScratch; // N x 1 (Gaussian path)
  CMatrix hessScratch;    // 1 x 1 for pointDerivsBlock
  double currentLogLik;
  unsigned int nLikEvals;
  bool haveState;
};

#endif
