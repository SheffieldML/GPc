/* CIP-0063 Phase 1: transcriptional-regulation model on the CLatentLogLik seam.
 *
 * Owns time-course data, grid, response choices and kinetic parameters.
 * logLik(f) maps the GP latent on the grid through the ODE to observations.
 * COptimisable / CPosteriorTarget act over ψ at a held latent (kinetic moves).
 */
#ifndef CTRANSCRIPTIONMODEL_H
#define CTRANSCRIPTIONMODEL_H

#include <memory>
#include <string>
#include <vector>

#include "CLatentLogLik.h"
#include "CMatrix.h"
#include "COde.h"
#include "COptimisable.h"
#include "CPosteriorTarget.h"
#include "CTransform.h"
#include "CDist.h"

enum class TranscriptionLink
{
  Exp,
  Identity
};

enum class TranscriptionResponse
{
  Linear,
  Activation,
  Repression
};

class CTranscriptionModel : public CLatentLogLik,
                            public CPosteriorTarget,
                            public COptimisable
{
 public:
  // grid: P×1 (odd P); Y: N_obs×J; Yvar optional N_obs×J known variances (null → σ_j).
  // pinReferenceGene >= 0 fixes that gene's sensitivity S (identifiability).
  // Pass pinReferenceGene < 0 only if every free S (and γ for saturating genes)
  // will receive a prior before assertIdentifiability / sampling.
  CTranscriptionModel(const CMatrix& grid,
                      const std::vector<unsigned int>& obsIdx,
                      const CMatrix& Y,
                      const CMatrix* Yvar,
                      const std::vector<TranscriptionResponse>& responses,
                      TranscriptionLink link,
                      int pinReferenceGene);

  ~CTranscriptionModel();

  unsigned int latentRows() const override { return grid.getRows(); }
  unsigned int latentCols() const override { return 1; }
  double logLik(const CMatrix& f) const override;

  void setLatent(const CMatrix& f);
  bool hasLatent() const { return latentValid; }
  const CMatrix& latent() const;

  unsigned int numGenes() const { return nGenes; }
  unsigned int numObs() const { return (unsigned int)obsIdx.size(); }
  double gridStep() const { return h; }

  // Constrained kinetics (gene j).
  double getB(unsigned int j) const;
  double getS(unsigned int j) const;
  double getD(unsigned int j) const;
  double getA(unsigned int j) const;
  double getGamma(unsigned int j) const; // quiet NaN if linear
  double getSigma(unsigned int j) const;
  void setB(unsigned int j, double v);
  void setS(unsigned int j, double v);
  void setD(unsigned int j, double v);
  void setA(unsigned int j, double v);
  void setGamma(unsigned int j, double v);
  void setSigma(unsigned int j, double v);

  bool isSFixed(unsigned int j) const;
  bool isDFixed(unsigned int j) const;
  void fixS(unsigned int j, bool fix=true);
  void fixD(unsigned int j, bool fix=true);
  void fixGamma(unsigned int j, bool fix=true);
  void fixSigma(unsigned int j, bool fix=true);

  // Borrowed prior (caller owns). which: "basal","sensitivity","decay","init","gamma","sigma".
  void addKineticPrior(unsigned int gene, const std::string& which, CDist* prior);

  // Throws with a message naming free directions if unpinned and lacking priors.
  void assertIdentifiability() const;

  // Solve x at observations for the held or provided latent; optional dx/dψ per gene.
  void solveObs(const CMatrix& f, CMatrix& xOut,
                std::vector<CMatrix>* dxdPsiPerGene = 0) const;

  // COptimisable over free ψ (held latent required).
  unsigned int getOptNumParams() const override;
  void getOptParams(CMatrix& param) const override;
  void setOptParams(const CMatrix& param) override;
  double computeObjectiveGradParams(CMatrix& g) const override;
  double computeObjectiveVal() const override;

  // CPosteriorTarget
  void sampledParams(std::vector<SampledParam>& params) const override;
  const COptimisable& optimisable() const override { return *this; }

 private:
  struct GeneParam
  {
    double B, S, D, A, gamma, sigma;
    bool fixB, fixS, fixD, fixA, fixGamma, fixSigma;
    bool hasGamma;
    CDist* priorB;
    CDist* priorS;
    CDist* priorD;
    CDist* priorA;
    CDist* priorGamma;
    CDist* priorSigma;
    std::unique_ptr<CTransform> transPos; // shared positive map instance per gene
    GeneParam()
      : B(0.1), S(1.0), D(1.0), A(0.0), gamma(1.0), sigma(0.1),
        fixB(false), fixS(false), fixD(false), fixA(false),
        fixGamma(false), fixSigma(true),
        hasGamma(false),
        priorB(0), priorS(0), priorD(0), priorA(0), priorGamma(0), priorSigma(0)
    {
    }
  };

  void rebuildGCache(const CMatrix& f) const;
  double logLikFromX(const CMatrix& x) const;
  double logPriorPsi() const;
  CDist*& priorSlot(GeneParam& g, const std::string& which);
  const CDist* priorSlot(const GeneParam& g, const std::string& which) const;
  void geneBounds(unsigned int j) const;

  CMatrix grid;
  double h;
  std::vector<unsigned int> obsIdx;
  CMatrix Y;
  CMatrix Yvar; // empty cols → use σ_j
  bool hasYvar;
  std::vector<TranscriptionResponse> responses;
  TranscriptionLink link;
  int pinGene;
  unsigned int nGenes;
  std::vector<GeneParam> genes;

  mutable CMatrix latentF;
  mutable bool latentValid;
  mutable CMatrix gCache;
  mutable bool gCacheValid;
};

#endif
