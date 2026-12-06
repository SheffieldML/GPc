/* CIP-004B Phase 2: continuous-discrete Kalman filter / RTS smoother as COptimisable.
 *
 * Regular (non-SVD) path aligned with GPy v1.16.0rc2 ContDescrStateSpace.
 * Parameter vector: [kern transformed params..., noise variance transformed].
 */
#ifndef CSTATESPACE_H
#define CSTATESPACE_H

#include <vector>
#include "CMatrix.h"
#include "CKern.h"
#include "CSde.h"
#include "COptimisable.h"
#include "CTransform.h"
#include "CNdlInterfaces.h"
#include "ndlexceptions.h"

class CStateSpace : public CProbabilisticOptimisable, public CStreamInterface {
 public:
  // Owns nothing: kern, X, Y are borrowed. X must be 1-D time (N x 1), Y N x 1.
  CStateSpace(CKern* kern, CMatrix* Xin, CMatrix* Yin, double noiseVar = 1.0);
  virtual ~CStateSpace();

  unsigned int getOptNumParams() const;
  void getOptParams(CMatrix& param) const;
  void setOptParams(const CMatrix& param);

  double logLikelihood() const;
  // Gradients w.r.t. transformed optimiser parameters (for checkGradients / SCG).
  double logLikelihoodGradient(CMatrix& g) const;

  double getNoiseVariance() const { return sigma2; }
  void setNoiseVariance(double v);

  CKern* getKern() const { return pkern; }
  const CMatrix& getX() const { return *pX; }
  const CMatrix& getY() const { return *pY; }

  // Latent posterior at training times after RTS (Hx mean, HPH^T variance).
  void posteriorMeanVar(CMatrix& mu, CMatrix& varSigma) const;

  // Predict at Xnew: merge times, filter (NaN at test), RTS, extract.
  // Returns latent mean/var (no observation noise added).
  void predict(const CMatrix& Xnew, CMatrix& mu, CMatrix& varSigma) const;

  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void invalidate() const { cacheValid = false; posteriorValid = false; }
  void ensureFilter(bool wantGrad) const;
  void ensurePosterior() const;

  // Run filter on given times/obs (NaN obs → predict-only update).
  // Writes filterMeans[0..N] (index 0 = prior), filterCovs similarly.
  void runFilter(const CMatrix& times,
                 const CMatrix& obs,
                 bool wantGrad,
                 double& ll,
                 CMatrix& gRaw,
                 std::vector<CMatrix>& filterMeans,
                 std::vector<CMatrix>& filterCovs,
                 std::vector<CMatrix>& As,
                 std::vector<CMatrix>& Qs) const;

  void runRts(const std::vector<CMatrix>& filterMeans,
              const std::vector<CMatrix>& filterCovs,
              const std::vector<CMatrix>& As,
              const std::vector<CMatrix>& Qs,
              std::vector<CMatrix>& smoothMeans,
              std::vector<CMatrix>& smoothCovs) const;

  static double Hx(const CMatrix& H, const CMatrix& m);
  static double HPHt(const CMatrix& H, const CMatrix& P);

  CKern* pkern;
  CMatrix* pX;
  CMatrix* pY;
  double sigma2;
  CTransform* noiseTransform; // owned

  mutable bool cacheValid;
  mutable bool posteriorValid;
  mutable bool cachedWantGrad;
  mutable double cachedLL;
  mutable CMatrix cachedGradRaw; // 1 x nOpt, untransformed
  mutable std::vector<CMatrix> cachedFilterMeans;
  mutable std::vector<CMatrix> cachedFilterCovs;
  mutable std::vector<CMatrix> cachedAs;
  mutable std::vector<CMatrix> cachedQs;
  mutable std::vector<CMatrix> cachedSmoothMeans;
  mutable std::vector<CMatrix> cachedSmoothCovs;
};

#endif
