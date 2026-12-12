/* CIP-0033 Phase C / CIP-003A Phase 5: dense Laplace over CNoise oracles. */
#ifndef CLAPLACEINFERENCE_H
#define CLAPLACEINFERENCE_H

#include "CMatrix.h"
#include <vector>
#include "CNoise.h"

// Dense (FTC) Laplace approximation mirroring
// GPy.inference.latent_function_inference.laplace.Laplace.
// Pointwise log-density / Hessian pieces come from ndlnoise::laplacePointDerivs
// when a CNoise is attached; otherwise Bernoulli–probit (CIP-0033 fixtures).
class CLaplaceInference
{
 public:
  CLaplaceInference();

  void setMaxIters(unsigned int n) { maxIters = n; }
  void setTol(double t) { tol = t; }
  void setJitter(double j) { jitter = j; }
  unsigned int getMaxIters() const { return maxIters; }
  double getTol() const { return tol; }
  double getJitter() const { return jitter; }
  // CIP-003A: attach observation model for generalised Laplace (nullptr → probit).
  void setNoise(const CNoise* n) { pnoise = n; }
  const CNoise* getNoise() const { return pnoise; }

  // Mode + approximate log marginal on prior Gram K (N×N), labels Y (N×1).
  // Returns GPy log_marginal (no kernel prior).
  // CIP-0042 Phase 4: optional prior mean m0 (N x 1), f ~ N(m0, K); the mode is
  // f = m0 + K a and lastAlpha() is a = K^{-1}(f_hat - m0).
  double run(const CMatrix& K, const CMatrix& Y, const CMatrix* m0OrNull = 0);
  // dL/dm0 (N x 1) including the mode's response to the prior mean.
  void fillDLDm(CMatrix& dLdm) const;

  // CIP-003E Phase 5: one block of noise->blockSize() latents per datum (Y is
  // N x blockSize, one shared prior Gram K for every latent). The negative Hessian
  // is a dense blockSize x blockSize matrix per datum, so the Newton step and the
  // log determinant work on the stacked (N*blockSize) system with A = K^{-1} + W
  // (SPD): O((N*blockSize)^3), the straightforward version of Rasmussen & Williams
  // 3.3. Requires an attached noise with CapPointDerivs. fillDLDK then returns
  // dL/dK summed over the latents; lastFhat is N x blockSize.
  // Optional prior means m0 (N x blockSize): f ~ N(m0, K) per latent (CIP-0042); after
  // runBlock fillDLDm returns dL/dm0 as N x blockSize.
  double runBlock(const CMatrix& K, const CMatrix& Y, const CMatrix* m0OrNull = 0);
  // Latent predictive marginals for a block fit: mu, varDiag are N_* x blockSize.
  void predictiveMeanVarBlock(const CMatrix& KtrainTest,
                              const CMatrix& kss,
                              CMatrix& mu,
                              CMatrix& varDiag) const;

  // After run: dL/dK including GPy implicit mode term.
  void fillDLDK(CMatrix& dLdK) const;

  // Posterior at test (GPy Laplace._raw_predict): μ_* = K_*ᵀ α,
  // v_* = kss − diag(K_*ᵀ (K+W⁻¹)⁻¹ K_*) with α = K⁻¹ f̂.
  // KtrainTest is N×N_*, kss is N_*×1 prior variances. Requires prior run().
  void predictiveMeanVar(const CMatrix& KtrainTest,
                         const CMatrix& kss,
                         CMatrix& mu,
                         CMatrix& varDiag) const;

  double lastLogMarginal() const { return logMarginal; }
  unsigned int lastIters() const { return itersUsed; }
  bool converged() const { return didConverge; }
  const CMatrix& lastFhat() const { return fHat; }
  const CMatrix& lastAlpha() const { return KiF; } // K^{-1} f̂
  const CMatrix& lastAlphaBlock() const { return blockAlpha; } // N x blockSize after runBlock

 private:
  void computeBStats(const CMatrix& K,
                     const CMatrix& Wdiag,
                     CMatrix& KWiI,
                     CMatrix& KiWI,
                     double& logDetB) const;

  void fillDerivs(const CMatrix& f,
                  const CMatrix& Y,
                  CMatrix& logp,
                  CMatrix& d1,
                  CMatrix& Wdiag,
                  CMatrix& dWdf) const;

  double objective(const CMatrix& KiFvec,
                   const CMatrix& f,
                   const CMatrix& logp) const;

  unsigned int maxIters;
  double tol;
  double jitter;
  unsigned int itersUsed;
  bool didConverge;
  double logMarginal;
  const CNoise* pnoise;

  mutable CMatrix fHat;
  mutable CMatrix KiF;
  mutable CMatrix KWiICache; // (K + W^{-1})^{-1}; GPy woodbury_inv
  mutable CMatrix dLdKCache;
  mutable CMatrix dLdmCache;
  mutable bool haveGradCache;

  // Block-mode state (runBlock).
  unsigned int blockUsed;
  mutable std::vector<CMatrix> blockPostCov;   // S_aa = [(K_f + W^{-1})^{-1}]_aa, N x N
  mutable CMatrix blockAlpha;                  // N x blockSize, K^{-1} f_hat per latent
};

#endif /* CLAPLACEINFERENCE_H */
