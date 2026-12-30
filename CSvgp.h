/* CIP-002A: stochastic variational GP (SVGP), Hensman et al. 2013.
   CIP-0030 Phase 0a: K_uu / K_uf (and inducing grads) via owned CInducing*.
   CIP-0030 Phase 0b: explicit-input core (XB, yRows, c, optional gX) — no
   KL(q(X)) and no ownership of (μ, log S); those stay in CSviBayesGplvm.

   Explicit q(u_j) = N(m_j, S_j) per output column j, shared kernel and inducing
   representation, Gaussian likelihood with scalar precision beta.

     ELBO = sum_j [ sum_i E_q[log N(y_ij | f_ij, 1/beta)] - KL(q(u_j) || p(u)) ]
            + kern.priorLogProb()

   q(u) is updated with natural-gradient steps written in the CVI form
   (likelihood gradients w.r.t. the marginal mean/variance of q(f_i)), so the
   same step serves non-Gaussian likelihoods once E_q[log p(y|f)] and its
   derivatives are available (Phase 4, Gauss-Hermite).  With the full batch,
   Gaussian noise and gamma = 1 one step lands on the Titsias optimum and the
   ELBO equals CGp's DTCVAR bound.

   Kernel matrices go through CInducing (points / white-noise / weight-space /
   Green's). The Z constructor owns a CInducingPoints on member centres storage.
   Whitened parameterisation: u = L v with K_uu = L L^T and q(v) = N(m~, S~).

   Phase 3: CAdam + seeded minibatches live in CAdam / CStochasticOptimisable;
   CSvgp implements the stochastic interface. */

#ifndef CSVGP_H
#define CSVGP_H

#include "CKern.h"
#include "CMean.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "CNdlInterfaces.h"
#include "CTransform.h"
#include "CInducing.h"
#include "CStochasticOptimisable.h"
#include <string>
#include <vector>

using namespace std;

class CSvgp : public CStochasticOptimisable, public CStreamInterface {
 public:
  // X: N x q inputs, y: N x d targets, Z: M x q inducing centres (point inducing).
  // Owns a CInducingPoints on member Z. q(u_j) initialised to the prior.
  // Borrows kernel and data unless setOwnKern / stream load takes ownership.
  CSvgp(CKern* kernel, const CMatrix* X, const CMatrix* y, const CMatrix& Z,
        double beta = 1.0, int verbos = 0);
  virtual ~CSvgp();

  void setOwnKern(bool val) { ownKern = val; }
  bool isOwnKern() const { return ownKern; }

  // Take ownership of pInd (non-null). Resizes q(v) if M changes.
  // For points / white-noise / Green's the object must point at getCentresStorage()
  // (or an external matrix the caller keeps alive). Weight-space owns W itself.
  void setInducing(CInducing* pInd);
  void setInducingType(const string& typeName);
  CInducing* getInducing() { return pInducing; }
  // CIP-003D: W1-W3 for Hermite inducing on this layer's inputs (empty otherwise).
  vector<string> hermiteWarnings() const;
  string hermiteLayoutDescription() const;
  // CIP-0049 Phase 0: K_uu redundancy of a weight-space inducing set.
  CInducingWeightSpace::RedundancyReport redundancyReport(
      unsigned int topN = 5, double overlapThresh = 0.98, double condThresh = 1e5) const;
  // CIP-0049 Phase 2: bit-exact raw optimiser / stochastic snapshot (no transforms).
  // Layout matches getOptParams / getStochasticParams; inducing and beta are raw,
  // and Cholesky q packs natural L_ii (not log) so round-trips are bit-exact.
  void getRawOptParams(CMatrix& param) const;
  void setRawOptParams(const CMatrix& param);
  void getRawStochasticParams(CMatrix& param) const;
  void setRawStochasticParams(const CMatrix& param);
  // CIP-0049 Phase 2: after a merge/respawn, set unit m to the whitened prior
  // (m~_m = 0, S~ row/col m = e_m) while leaving other units' whitened state.
  void resetUnitWhitenedPrior(unsigned int unit);
  // Copy whitened mean of src into dst and scale that unit's S~ block by scale
  // (merge-with-split: two halves share the parent mean, cov scaled by 1/2).
  void copyUnitWhitened(unsigned int dst, unsigned int src, double scale = 1.0);
  const CInducing* getInducing() const { return pInducing; }
  // Centres storage for families that need a non-owned CMatrix* (points, WN, greens).
  CMatrix& getCentresStorage() { return Z; }
  const CMatrix& getCentresStorage() const { return Z; }

  // CIP-0042 Phase 3: GPy-aligned mean function mu(x) on f. The latent is
  // f(x) = mu(x) + a(x)^T v with whitened q(v) = N(m~, S~), i.e. q(u) is centred
  // on mu(Z): u = mu(Z) + L v. The KL(q(v)||N(0,I)) is unchanged, so the mean only
  // shifts marginal means; its parameters follow beta in the optimiser vector and
  // receive c * dE/dmu summed over the batch. getQMean()/setQ() speak in u (GPy's
  // q_u_mean), adding / removing mu(Z). Point inducing only; the deep-GP hidden
  // layer API (marginalsAt, marginalsGradAt) refuses a mean.
  void setMean(const CMean& mean);
  void clearMean();
  bool hasMean() const { return pmean != 0; }
  const CMean* getMean() const { return pmean; }
  CMean* getMean() { return pmean; }

  // Recompute K_uu, K_uf, diag K after kernel or inducing changes.
  void updateKernelMatrices();
  // CIP-0067: first jitter tried, relative to the mean diagonal of K_uu, once a
  // factorisation without jitter has failed. Default 1e-6. Lower values lose less of
  // the bound at low noise. They suit double precision only (CIP-0068).
  void setJitterStart(double rel);
  double getJitterStart() const { return jitterStart; }

  // Lazy full-data matrices: when true, updateKernelMatrices() computes only
  // K_uu and its Cholesky; K_uf, A, diag K, diag Q (all N-sized) are built on
  // first use by the full-data API (elbo(), elboGrad(batch), full batches).
  // The explicit-input API (*At, marginalsAt, ...) never needs them, so deep-GP
  // layer cores avoid O(M N) work per step. Results are identical either way.
  void setLazyFullData(bool val);
  bool isLazyFullData() const { return lazyFullData; }
  bool fullDataBuilt() const { return fullDataValid; }

  // CIP-003F equivalence oracle: when true, use the original element-loop and
  // full-data code paths instead of the O(B) routed / BLAS-3 ones. Results agree
  // to round-off; tests compare the two. Default false.
  void setLegacyPaths(bool val) { legacyPaths = val; }
  bool isLegacyPaths() const { return legacyPaths; }

  // Full-batch ELBO.
  double elbo() const;
  // Unbiased minibatch estimate: data term scaled by N/|batch|.
  double elbo(const vector<unsigned int>& batch) const;

  // Natural-gradient step on q(u) with step size gamma in (0, 1].
  void naturalGradientStep(double gamma);
  void naturalGradientStep(double gamma, const vector<unsigned int>& batch);

  // Linear algebra of the natural-gradient step. Gram (default) forms
  // I + A diag(alpha) A^T and factorises it; LQ factorises [I, A diag(alpha)^{1/2}]
  // (CIP-001B), which stays accurate when beta * N makes the Gram matrix
  // ill-conditioned. LQ needs non-negative site weights: outputs with any negative
  // weight (robust-max, some probit steps) use Gram for that step. With
  // QModeCholesky the LQ step also sets the factor of S without forming S first.
  enum NatGradLinalgMode { NatGradGram = 0, NatGradLQ = 1 };
  void setNatGradLinalgMode(int mode);
  int getNatGradLinalgMode() const { return natGradLinalgMode; }

  // CIP-0031: latent = p(f_*); predictive adds 1/β for Gaussian observation noise.
  void latentMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& Xs) const;
  void predictiveMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& Xs) const;
  [[deprecated("CIP-0031: use latentMeanVar (or predictiveMeanVar for y_*)")]]
  void posteriorMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& Xs) const;

  // KL(q(u_j) || p(u)).
  double klDivergence(unsigned int j) const;

  unsigned int getNumData() const { return nData; }
  unsigned int getNumInducing() const { return numInducing; }
  unsigned int getOutputDim() const { return outputDim; }
  unsigned int getInputDim() const { return pX->getCols(); }
  double getBeta() const { return beta; }
  void setBeta(double val);
  // Inducing centres (point / WN / greens) or weight-space W.
  const CMatrix& getInducingCentres() const { return pInducing->centres(); }
  void setInducingCentres(const CMatrix& Znew);
  CKern* getKern() { return pkern; }
  const CKern* getKern() const { return pkern; }
  const CMatrix& getX() const { return *pX; }
  const CMatrix& getY() const { return *py; }
  void setVerbosity(int val) { verbosity = val; }
  int getVerbosity() const { return verbosity; }
  // Optional non-Gaussian likelihood (Phase 4). Null => internal Gaussian beta.
  void setLikelihood(CNoise* noise);
  CNoise* getLikelihood() const { return pnoise; }

  // CIP-0035 Phase 4: drop Nyström residual k−Q from q(f) variance (finite-network
  // / residual-off mode). Predictive var becomes aᵀ S a only.
  void setDropResidual(bool val) { dropResidual = val; }
  bool isDropResidual() const { return dropResidual; }

  // Unwhitened q(u_j): m = L m~, S = L S~ L^T.
  CMatrix getQMean() const;
  CMatrix getQCov(unsigned int j) const;
  // Set from unwhitened (m, S); maps to whitened internally.
  void setQ(const CMatrix& mean, const vector<CMatrix>& cov);
  // Whitened q(v_j).
  const CMatrix& getWhitenedMean() const { return qMean; }
  const CMatrix& getWhitenedCov(unsigned int j) const { return qCov[j]; }
  void setWhitenedQ(const CMatrix& mean, const vector<CMatrix>& cov);

  // CIP-0035 Phase 0a: Cholesky-mode q(v) for Adam (CVI remains default).
  // qCov[j] = qChol[j] qChol[j]^T with qChol lower-triangular; diagonal of
  // qChol is stored positive, packed unconstrained as log(L_ii).
  enum QParamMode { QModeCvi = 0, QModeCholesky = 1 };
  void setQParamMode(QParamMode mode);
  QParamMode getQParamMode() const { return qParamMode; }
  unsigned int getQParamNum() const;
  void getQParams(CMatrix& param, unsigned int offset = 0) const;
  void setQParams(const CMatrix& param, unsigned int offset = 0);
  // Euclidean grads of ELBO w.r.t. packed q params (Cholesky mode only).
  void qParamsGrad(CMatrix& gQ, const vector<unsigned int>& batch) const;
  void qParamsGrad(CMatrix& gQ) const;
  // Data-term q grads at explicit inputs (no −KL); for deep-GP final layer.
  void qParamsGradAt(CMatrix& gQ, const CMatrix& XB,
                     const std::vector<unsigned int>& yRows, double c) const;

  // ---- Phase 2: gradients at fixed whitened q ----
  // Fills gKern (1 x nKernParams), gZ (same shape as centres()), gBeta.
  // Optional gXOrNull (B x q, same rows as the batch inputs) via Phase 0b core.
  // Returns ELBO on batch.
  double elboGrad(CMatrix& gKern, CMatrix& gZ, double& gBeta,
                  const vector<unsigned int>& batch,
                  CMatrix* gXOrNull = 0, CMatrix* gMeanOrNull = 0) const;
  double elboGrad(CMatrix& gKern, CMatrix& gZ, double& gBeta) const;

  // ---- CIP-0030 Phase 0b: explicit-input core ----
  // Evaluate / differentiate the data term at caller-supplied inputs XB (B x q).
  // yRows indexes rows of Y (size B); c is the minibatch weight (typically N/B).
  // Does not include KL(q(u)), kern prior, or any q(X) terms.
  double dataTermAt(const CMatrix& XB, const vector<unsigned int>& yRows,
                    double c) const;
  // Gradients of (dataTermAt + KL(q(u)) + kern prior) w.r.t. kern / inducing /
  // beta, and optionally ∂dataTerm/∂XB into gXOrNull (B x q).
  double elboGradAt(CMatrix& gKern, CMatrix& gZ, double& gBeta, CMatrix* gXOrNull,
                    const CMatrix& XB, const vector<unsigned int>& yRows,
                    double c, CMatrix* gMeanOrNull = 0) const;
  // CVI natural-gradient step using sites at XB (same c scaling as dataTermAt).
  void naturalGradientStepAt(double gamma, const CMatrix& XB,
                             const vector<unsigned int>& yRows, double c);

  // ---- CIP-0035 Phase 0b: hidden-layer API ----
  // Per-point marginals of q(f) at caller inputs XB (B x q); mean/var are B x p.
  void marginalsAt(const CMatrix& XB, CMatrix& mean, CMatrix& var) const;
  // f = A(X)^T vWhitened (M x p → B x p). Omits Nyström residual — prior
  // weight-space / inducing probe used by CDeepGp::jacobianSpread (V7).
  void applyWhitenedAt(const CMatrix& XB, const CMatrix& vWhitened,
                       CMatrix& fOut) const;
  // Backward: upstream grads of the objective w.r.t. mean and var (B x p).
  // Fills gKern, gInducing; gQ is packed Cholesky q params (empty if QModeCvi).
  // Optional gX (B x q). Does not include KL(q(v)) — see klQ.
  void marginalsGradAt(const CMatrix& XB, const CMatrix& gMean, const CMatrix& gVar,
                       CMatrix& gKern, CMatrix& gInducing, CMatrix& gQ,
                       CMatrix* gXOrNull) const;
  // sum_j KL(q(v_j) || N(0,I)); optional ∂KL/∂packed-q into gQOrNull (Cholesky).
  double klQ(CMatrix* gQOrNull = 0) const;
  // Packed dKL/dq in Cholesky mode without forming S^{-1} (see CSvgp.cpp).
  void klGradPackedQ(CMatrix& gQ) const;

  // Packed unconstrained parameters: kern transforms, then inducing params
  // (CInducing::getParams), then betaTransform(beta).
  unsigned int getOptNumParams() const;
  void getOptParams(CMatrix& param) const;
  void setOptParams(const CMatrix& param);

  // CStochasticOptimisable — in Cholesky mode, appends packed (m~, L) after opt params.
  unsigned int numData() const override { return nData; }
  double objectiveGradBatch(const vector<unsigned int>& batch, CMatrix& g) override;
  void getStochasticParams(CMatrix& param) const override;
  void setStochasticParams(const CMatrix& param) override;
  unsigned int getStochasticNumParams() const override;

  // Optional interleaved natgrad after each Adam step (Phase 3).
  void setNatGradGamma(double g) { natGradGamma = g; }
  double getNatGradGamma() const { return natGradGamma; }
  // CIP-0067: decay the step geometrically from getNatGradGamma() to finalGamma over
  // numSteps calls of afterBatchStep, then hold it there. numSteps = 0 (default) is a
  // constant step. Restarts the count. Training state, so not saved in the stream.
  void setNatGradDecay(double finalGamma, unsigned int numSteps);
  double currentNatGradGamma() const;
  // CIP-0067: hold the inducing parameters fixed in objectiveGradBatch (their gradient
  // is reported as zero). Default false. Training state, so not saved in the stream.
  void setInducingFixed(bool val) { inducingFixed = val; }
  bool isInducingFixed() const { return inducingFixed; }
  void afterBatchStep(const vector<unsigned int>& batch) override;

  // CIP-002A Phase 5: .model stream (type svgp). Writes kernel, inducing, β,
  // whitened q(v), and training data. Point / WN / weight-space / Green's only.
  void writeParamsToStream(ostream& os) const override;
  void readParamsFromStream(istream& is) override;
  void display(ostream& os) const;

 private:
  void initVariationalPrior();
  // Add mu(X) to muOut (B x d), remembering it in wsMean for the CVI sites.
  void addMeanAt(const CMatrix& X, CMatrix& muOut) const;
  void requireNoMean(const char* what) const;
  // Update q(v_j) for every output from the site gradients at AB (M x B).
  void naturalGradientOutputs(double gamma, const CMatrix& AB, double c);
  void naturalGradientOutputLQ(unsigned int j, double gamma, const CMatrix& AB,
                               const CMatrix& alphas, const CMatrix& coeffs);
  // mu_f - mu(x): marginal mean of the whitened part a^T m~ (site linearisation).
  double centredMu(unsigned int k, unsigned int j) const
  { return pmean ? wsMu.getVal(k, j) - wsMean.getVal(k, j) : wsMu.getVal(k, j); }
  // Mean-parameter (and optionally input) gradients from c * dE/dmu at XB.
  void meanGradsAt(CMatrix* gMean, CMatrix* gX, const CMatrix& XB, double c) const;
  void packInducingGrad(CMatrix& gFlat, unsigned int offset, const CMatrix& gZ) const;
  void gatherXB(const vector<unsigned int>& batch, CMatrix& XB) const;
  void syncCovFromChol();
  void syncCovFromChol(unsigned int j);
  void syncCholFromCov();
  void syncCholFromCov(unsigned int j);
  void ensureCholStorage();
  void upperCholOfS(unsigned int j, CMatrix& U) const;
  // Accumulate ∂dataTerm/∂m (M x d) and symmetric ∂dataTerm/∂S_j into gM / gS.
  void dataTermQGrads(const vector<unsigned int>& batch,
                      CMatrix& gM, vector<CMatrix>& gS) const;
  void dataTermQGradsAt(const CMatrix& XB, const vector<unsigned int>& yRows,
                        double c, CMatrix& gM, vector<CMatrix>& gS) const;
  // Pack Euclidean (gM, gS) into Cholesky q-parameter gradients (log-diag).
  void packQGradsFromMS(CMatrix& gQ, const CMatrix& gM,
                        const vector<CMatrix>& gS) const;

  // Gaussian likelihood: E_q[log N(y|f,1/beta)] and its derivatives w.r.t.
  // the marginal mean and variance of q(f).  Non-Gaussian noise plugs in here.
  double expectedLogLik(double yv, double mu, double var,
                        double& gMu, double& gVar, unsigned int j = 0) const;
  double expectedLogLikBetaDeriv(double yv, double mu, double var) const;
  // CIP-003E: batch/block form over all latents (see CSvgp.cpp).
  double expectedLogLikBatch(const vector<unsigned int>& rows, const CMatrix& mu,
                             const CMatrix& var, double c,
                             CMatrix& gMuB, CMatrix& gVarB) const;
  // Marginals of q(f_i) for output j at training point i.
  void marginal(unsigned int i, unsigned int j, double& mu, double& var) const;
  // CIP-002D QW6: batch form of A_B and marginals (BLAS-3).
  bool isFullOrderedBatch(const vector<unsigned int>& batch) const;
  void formAB(const vector<unsigned int>& batch, CMatrix& AB,
              CMatrix& dK, CMatrix& dQ) const;
  void formABFromX(const CMatrix& XB, CMatrix& AB, CMatrix& dK, CMatrix& dQ) const;
  void fillMarginals(const vector<unsigned int>& batch,
                     CMatrix& muOut, CMatrix& varOut) const;
  void fillMarginalsFromX(const CMatrix& XB, CMatrix& muOut, CMatrix& varOut) const;
  double dataTerm(const vector<unsigned int>& batch) const;
  double klPlusPrior() const;
  vector<unsigned int> allIndices() const;
  // Build K_uf, A, diag K, diag Q from the current K_uu factor (no-op if valid).
  void ensureFullData() const;
  void accumulateDataTermQGrads(const CMatrix& Ab, double c, CMatrix& gM,
                                vector<CMatrix>& gS) const;

  CKern* pkern;
  CStationaryWork kernWork;
  void bindKernWork() { if(pkern) pkern->bindStationaryWork(&kernWork); }
  bool ownKern;
  const CMatrix* pX;
  const CMatrix* py;
  bool ownData;          // stream / CLI: pX/py point at Xstore/Ystore
  CMatrix Xstore;
  CMatrix Ystore;
  CNoise* pnoise;  // optional; not owned
  CMean* pmean;    // optional; owned clone (CIP-0042)
  CMatrix Z;       // centres storage for points / WN / greens
  CInducing* pInducing; // owned
  double beta;
  int verbosity;
  CTransform* betaTransform;
  double natGradGamma;  // 0 => skip interleaved natgrad
  double natGradFinal;
  unsigned int natGradDecaySteps, natGradStepCount;
  double jitterStart;
  bool inducingFixed;
  bool dropResidual;    // CIP-0035 Phase 4 residual-off

  unsigned int nData;
  unsigned int numInducing;
  unsigned int outputDim;

  // Kernel quantities.
  CMatrix Kuu;      // M x M (jitter-modified if jitChol needed it)
  CMatrix cholKuu;  // upper Cholesky U of Kuu (Kuu = U^T U, L = U^T)
  // Full-data quantities are mutable caches: see ensureFullData().
  mutable CMatrix Kuf;      // M x N
  mutable CMatrix A;        // M x N, L^{-1} K_uf (whitened projection)
  mutable CMatrix diagK;    // N x 1
  mutable CMatrix diagQ;    // N x 1, column norms^2 of A = diag(K_fu K_uu^{-1} K_uf)
  bool lazyFullData;        // default true (CIP-003F A1); false = eager
  mutable bool fullDataValid;
  bool legacyPaths;         // CIP-003F oracle switch (see setLegacyPaths)
  int natGradLinalgMode;    // NatGradLinalgMode

  // Whitened variational parameters q(v_j) = N(qMean(:,j), qCov[j]).
  CMatrix qMean;         // M x d
  vector<CMatrix> qCov;  // d of M x M
  QParamMode qParamMode;
  vector<CMatrix> qChol; // lower Cholesky of qCov[j] when QModeCholesky

  // CIP-002D QW7: reusable buffers (resized only when shape changes).
  mutable CMatrix wsAB;
  mutable CMatrix wsDK;
  mutable CMatrix wsDQ;
  mutable CMatrix wsMu;
  mutable CMatrix wsGMu, wsGVar; // per-site dE/dmu, dE/dvar (CIP-003E)
  mutable CMatrix wsVar;
  mutable CMatrix wsSAB;
  mutable CMatrix wsABS;
  mutable CMatrix wsCoeffs;
  mutable CMatrix wsXB;
  mutable CMatrix wsMean;  // mu at the rows of the latest marginals (CIP-0042)
};

#endif
