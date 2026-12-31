/* Bayesian GP-LVM with diagonal q(X) and psi statistics — CIP-0017 Phase 2. */
#ifndef CBAYESGPLVM_H
#define CBAYESGPLVM_H

#include <memory>
#include <vector>
#include <algorithm>
#include "CKern.h"
#include "COptimisable.h"
#include "CTransform.h"

const string BAYESGPLVMVERSION = "0.1";

class CBayesGplvm : public CProbabilisticOptimisable, public CStreamInterface
{
public:
  // Owns a copy of Y. Borrows kernel unless readParamsFromStream replaces it
  // (then the model owns the streamed kernel).
  CBayesGplvm(CKern* kernel, const CMatrix& Y, unsigned int latDim,
              unsigned int numInducing, int verbosity = 2);
  virtual ~CBayesGplvm();

  CKern* getKern() const { return pkern; }
  // When true, destructor deletes pkern (default false for borrowed kernels).
  void setOwnKern(bool val) { ownKern = val; }
  bool isOwnKern() const { return ownKern; }

  void initStoreage();
  void initVals();
  void initXpca();
  void initZFromMu();

  double logLikelihood() const;
  double logLikelihoodGradient(CMatrix& g) const;

  // VarDTC bound without KL (CIP-0018 multi-view assembly).
  double varDtcBound() const;
  // Untransformed grads for Z/mu/S; unconstrained (transform-scaled) grads for kern and beta.
  // (Not Fisher-preconditioned natural gradients — see CIP-002A / CSvgp.)
  // If includeKl, subtracts KL grads from gMu/gS. Returns varDtcBound() [- KL if includeKl].
  double computeVarDtcGrads(CMatrix& gKern, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                            double& gBeta, bool includeKl) const;

  // Copy shared latents into this view (MRD).
  void setLatents(const CMatrix& muIn, const CMatrix& SIn, const CMatrix& ZIn);

  // Replace observations (same N x D). Used when a parent deep-GP-LVM layer
  // treats a child latent mean as Y (CIP-0065). Invalidates caches.
  void setObservations(const CMatrix& Yin);

  // ∂ varDtcBound / ∂Y after updateCaches(). Shape N x D.
  void computeVarDtcGradY(CMatrix& gY) const;

  // K_uu diagonal jitter used before the Cholesky of Kmm. Default 1e-8 matches
  // GPy's historical minibatch VarDTC; the interchange path sets 1e-6 to match
  // the sparse-regression / GP-LVM goldens (gp-scuderia CIP-0006).
  void setKuuJitter(double val) { kuuJitter = val; setKupToDate(false); }
  double getKuuJitter() const { return kuuJitter; }

  // Psi statistics after updateCaches(). psi0 is per datum (n); psi1 is n x m;
  // psi2 is m x m summed over n. fillPsi0 calls the kernel once per row.
  void fillPsi0(CMatrix& out) const;
  const CMatrix& getPsi1() const { updateCaches(); return Psi1; }
  const CMatrix& getPsi2() const { updateCaches(); return Psi2; }

  // CIP-0031: latent = p(f_*); predictive adds 1/β.
  void latentMeanVar(CMatrix& means, CMatrix& vars, const CMatrix& Xstar) const;
  void predictiveMeanVar(CMatrix& means, CMatrix& vars, const CMatrix& Xstar) const;
  [[deprecated("CIP-0031: use predictiveMeanVar (or latentMeanVar for f_*)")]]
  void posteriorMeanVar(CMatrix& means, CMatrix& vars, const CMatrix& Xstar) const;

  unsigned int getOptNumParams() const;
  void getOptParams(CMatrix& param) const;
  void setOptParams(const CMatrix& param);

  double klDivergence() const;
  void klGradient(CMatrix& gMu, CMatrix& gS) const;

  void optimise(unsigned int iters = 100);
  void display(ostream& os) const;

  void writeParamsToStream(ostream& os) const;
  void readParamsFromStream(istream& is);

  unsigned int getNumData() const { return numData; }
  unsigned int getOutputDim() const { return outputDim; }
  unsigned int getLatentDim() const { return latentDim; }
  unsigned int getNumActive() const { return numActive; }
  double getBeta() const { return beta; }
  void setBeta(double val) { beta = val; setKupToDate(false); }

  const CMatrix& getY() const { return Y; }
  const CMatrix& getMu() const { return mu; }
  const CMatrix& getS() const { return S; }
  const CMatrix& getZ() const { return Z; }
  CMatrix& getMu() { return mu; }
  CMatrix& getS() { return S; }
  CMatrix& getZ() { return Z; }

  void setLabels(const vector<int>& labs);
  bool isLabels() const { return labelsPresent; }
  int getLabel(unsigned int index) const;
  int getMaxLabelVal() const;
  int getMinLabelVal() const;

  void setKupToDate(bool val) const { KupToDate = val; }
  bool isKupToDate() const { return KupToDate; }

private:
  void updateCaches() const;

  CKern* pkern;
  bool ownKern;
  CMatrix Y;    // N x D
  CMatrix mu;   // N x q
  CMatrix S;    // N x q (variances)
  CMatrix Z;    // M x q
  double beta;

  unsigned int numData;
  unsigned int outputDim;
  unsigned int latentDim;
  unsigned int numActive;

  bool labelsPresent;
  vector<int> labels;

  std::unique_ptr<CTransform> betaTransform;
  std::unique_ptr<CTransform> sTransform;
  double kuuJitter;

  // Working caches (mutable).
  mutable bool KupToDate;
  mutable CMatrix Kmm;
  mutable CMatrix LcholKmm;
  mutable CMatrix Psi1;
  mutable CMatrix Psi2;
  mutable double psi0Sum;
  mutable CMatrix A;
  mutable CMatrix B;
  mutable CMatrix LcholB;
  mutable CMatrix LmiPsi1;       // M x N
  mutable CMatrix LBiLmiPsi1;    // M x N
  mutable CMatrix LBiLmiPsi1Vf;  // M x D
  mutable double dataFit;
  mutable double logDetB;
  mutable CMatrix dL_dKmm;
  mutable CMatrix dL_dpsi0; // N x 1
  mutable CMatrix dL_dpsi1; // N x M
  mutable CMatrix dL_dpsi2; // M x M
  mutable double dL_dbeta;

  static const double JITTER;  // default kuuJitter at construction
};

#endif
