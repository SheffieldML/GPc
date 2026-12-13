/* CIP-0033: EP inference workspace (GPy EP mirror), sites not on CNoise. */
#ifndef CEPINFERENCE_H
#define CEPINFERENCE_H

#include "CMatrix.h"
#include "CNoise.h"
#include <vector>

// Gaussian site approximation in GPy natural parameters (tau, v).
struct CEpSites
{
  CMatrix tau; // N×1 site precision τ̃
  CMatrix v;   // N×1 site ν̃ = τ̃ μ̃

  void resize(unsigned int n);                    // N x 1
  void resize(unsigned int n, unsigned int k);    // N x K (CIP-003E block EP)
  void zeros();
};

// Dense (FTC) expectation propagation for Bernoulli–probit, mirroring
// GPy.inference.latent_function_inference.expectation_propagation.EP.
class CEpInference
{
 public:
  CEpInference();

  void setMaxIters(unsigned int n) { maxIters = n; }
  void setEta(double e) { eta = e; invalidateWarmSites(); }
  void setDelta(double d) { delta = d; invalidateWarmSites(); }
  void setTol(double t) { tol = t; }
  void setJitter(double j) { jitter = j; invalidateWarmSites(); }
  // GPy default is sequential rank-1 site updates (parallel_updates=False).
  // Parallel mode keeps the original full-sweep update for fixtures.
  void setParallelUpdates(bool on) { sequentialUpdates = !on; }
  bool parallelUpdates() const { return !sequentialUpdates; }
  void invalidateWarmSites() { warmValid = false; }
  double getEta() const { return eta; }
  double getDelta() const { return delta; }
  double getTol() const { return tol; }
  double getJitter() const { return jitter; }
  unsigned int getMaxIters() const { return maxIters; }

  // Run EP on prior Gram K (N×N), labels Y (N×1 in {0,1} or {-1,1}).
  // Optional prior mean m0 (N×1); if null, zero mean.
  // Fills sites, posterior mean mu, diag variance varDiag.
  // Returns GPy _ep_marginal log Z (approximate log marginal likelihood).
  double run(const CMatrix& K,
             const CMatrix& Y,
             CEpSites& sites,
             CMatrix& mu,
             CMatrix& varDiag,
             const CMatrix* m0OrNull = 0,
             bool refreshOnly = false);

  // After a successful run: dL/dK = ½(ααᵀ − W) with W=(K+Σ̃)^{-1} (GPy).
  // Out must be N×N; written symmetric.
  void fillDLDK(CMatrix& dLdK) const;

  // Posterior at test: μ_* = K_*ᵀ α,  v_* = kss − diag(K_*ᵀ W K_*).
  // KtrainTest is N×N_*, kss is N_*×1 prior variances.
  void predictiveMeanVar(const CMatrix& KtrainTest,
                         const CMatrix& kss,
                         CMatrix& mu,
                         CMatrix& varDiag) const;

  // ---- CIP-003E Phase 2: block EP over a CNoise ----
  // K output columns (one-hot targets N x K for classification), one Gaussian site
  // per (datum, latent) so sites are N x K and diagonal across the K latents.
  // Given the sites the K latent posteriors are independent solves; the only
  // coupling is the moment match, done per datum through
  // CNoise::cavityMomentsBlock / logZBlock (blocks of noise.blockSize() columns).
  //   Ks: one Gram matrix shared by all latents, or K Gram matrices (one per latent).
  //   Y:  N x K targets; m0OrNull: optional N x K prior means.
  // Fills sites (N x K), mu (N x K), varDiag (N x K). Returns the EP log marginal
  // likelihood, summed over latents (GPy's _ep_marginal per latent, with the
  // per-datum log Z entering once per block). For a blockSize-1 likelihood and
  // K = 1 this is the usual EP; for Gaussian noise it equals the exact marginal.
  // refreshOnly: one posterior from the sites already in `sites` (no site
  // loop). Uses the cached log Z_tilde from the last full run. This is GPy's
  // alternated mode: EP once, then a Cholesky per hyperparameter step.
  double runBlock(const std::vector<CMatrix>& Ks,
                  const CMatrix& Y,
                  const CNoise& noise,
                  CEpSites& sites,
                  CMatrix& mu,
                  CMatrix& varDiag,
                  const CMatrix* m0OrNull = 0,
                  bool refreshOnly = false);
  // After runBlock: dL/dK for latent k (N x N, symmetric); ½(ααᵀ − W) as in fillDLDK.
  void fillDLDKBlock(unsigned int k, CMatrix& dLdK) const;
  // Posterior at test inputs for latent k.
  void predictiveMeanVarBlock(unsigned int k,
                              const CMatrix& KtrainTest,
                              const CMatrix& kss,
                              CMatrix& mu,
                              CMatrix& varDiag) const;
  unsigned int numLatentsBlock() const { return (unsigned int)alphaK.size(); }

  // CIP-005D: sparse DTC EP. Kmm = K_uu (M×M), Kmn = K_uf (M×N).
  // Reuses bernoulliProbitEpMoments; posterior via LLT = Kmm + Kmn diag(tau) Kmn^T.
  // Returns approximate log marginal (log Z_tilde + Gaussian DTC term).
  double runDTC(const CMatrix& Kmm, const CMatrix& Kmn,
                const CMatrix& Y, CEpSites& sites,
                CMatrix& mu, CMatrix& varDiag,
                const CMatrix* m0OrNull = 0,
                bool refreshOnly = false);

  // Sparse predictive after runDTC. Kstar_u is N_*×M (k(X*, X_u)), kss is N_*×1 diag prior var.
  void predictiveMeanVarDTC(const CMatrix& Kstar_u,
                             const CMatrix& kss,
                             CMatrix& mu, CMatrix& varDiag) const;

  // Sparse gradients after runDTC (site-fixed approximation).
  // dLdKuu is M×M, dLdKuf is M×N; Kmn = K_uf must equal the one passed to runDTC.
  void fillDLDKuuDTC(CMatrix& dLdKuu) const;
  void fillDLDKufDTC(CMatrix& dLdKuf) const;
  bool haveDtcGradCache() const { return dtcHaveCache; }

  double lastLogMarginal() const { return logMarginal; }
  double lastLogZTilde() const { return logZTilde; }
  unsigned int lastIters() const { return itersUsed; }
  bool converged() const { return didConverge; }
  const CMatrix& lastAlpha() const { return alpha; }
  const CMatrix& lastW() const { return Wi; }
  // CIP-0042: alpha for latent k after runBlock; dL/dm0_k = alpha_k (sites fixed).
  const CMatrix& lastAlphaBlock(unsigned int k) const { return alphaK[k]; }

 private:
  void recomputePosterior(const CMatrix& K,
                          const CEpSites& sites,
                          const CMatrix& m0,
                          CMatrix& mu,
                          CMatrix& Sigma,
                          CMatrix& varDiag,
                          double& logDetB,
                          bool withGradCache);

  // GPy posteriorParams._update_rank1. Sigma is full symmetric N×N;
  // muCol/vdCol select the latent column (0 for scalar EP).
  static void rank1Update(CMatrix& Sigma, CMatrix& mu, unsigned int muCol,
                          CMatrix& varDiag, unsigned int vdCol,
                          unsigned int i, double deltaTau, double deltaV);

  unsigned int maxIters;
  double eta;
  double delta;
  double tol;
  double jitter;
  bool sequentialUpdates;
  unsigned int itersUsed;
  bool didConverge;
  double logMarginal;
  double logZTilde;

  // Sites from the last full run, reused as the next cold-start (GPy ga_approx_old).
  bool warmValid;
  unsigned int warmN;
  unsigned int warmK;
  CMatrix warmTau;
  CMatrix warmV;

  // Cached for dL/dK after run (mean-zero prior).
  mutable CMatrix alpha;
  mutable CMatrix Wi; // (K + Σ̃)^{-1}
  mutable bool haveGradCache;
  // Per-latent caches after runBlock.
  mutable std::vector<CMatrix> alphaK;
  mutable std::vector<CMatrix> WiK;
  mutable bool haveBlockCache = false;

  // CIP-005D: DTC sparse EP cache.
  mutable CMatrix dtcU0;        // M×M upper chol of K_uu+jitter
  mutable CMatrix dtcUllt;      // M×M upper chol of LLT
  mutable CMatrix dtcV;         // M×N  V = Ullt^{-T} K_uf
  mutable CMatrix dtcW;         // M×1  LLT^{-1} K_uf vCentered
  mutable CMatrix dtcVvc;       // M×1  V * vCentered (= Ullt^{-T} K_uf vCentered)
  mutable CMatrix dtcVCentered; // N×1  v - tau * m0
  mutable CMatrix dtcTau;       // N×1  site taus (for gradient)
  mutable CMatrix dtcKuf;       // M×N  K_uf copy (for gradient)
  mutable double dtcLogDetLLT;
  mutable double dtcLogDetKuu;
  mutable bool dtcHaveCache;
};

#endif /* CEPINFERENCE_H */
