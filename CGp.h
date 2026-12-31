#ifndef CGP_H
#define CGP_H
#include "CPosteriorTarget.h"
#include "CMltools.h"
#include "CInducing.h"
#include "CEpInference.h"
#include "CLaplaceInference.h"
#include "CModelDescription.h"
#include "CMean.h"
#include "CControlPlacement.h"
#include <memory>
#include <vector>

using namespace std;

const string GPVERSION="0.1";

class CGp : public CMapModel, public CProbabilisticOptimisable, public CPosteriorTarget, public CStreamInterface, public CMatInterface
{
public:
  enum 
  {
    FTC, 
    DTC, 
    FITC, 
    PITC,
    DTCVAR,
    PEP
  };

  // Sparse factorisation schedule ([CIP-000E](cip/cip000E.md) / [CIP-0012](cip/cip0012.md) / [CIP-001B](cip/cip001B.md)).
  enum SparseLinalgMode
  {
    SparseLinalgLegacy = 0,
    SparseLinalgStableFactor = 1,
    SparseLinalgLQ = 2
  };

  CGp();

  // Constructor given a kernel
  //  CGp(CKern& kernel, CScaleNoise& nois, CMatrix& Xin, int verbos=2);
  // Constructor given a kernel and sparse approximation
  CGp(CKern* kernel, CNoise* nois, CMatrix* Xin, int approxType=FTC, unsigned int actSetSize=0, int verbos=2);

  CGp(unsigned int q, unsigned int d, CMatrix* Xin, CMatrix* yin, CKern* kernel, CNoise* nois, int approxType=FTC, unsigned int actSetSize=0, int verbos=2);

#ifdef _NDLMATLAB
  // Constructor using file containing gpInfo.
  CGp(CMatrix* inData, CMatrix* targetData, CKern* kernel, CNoise* noiseModel, const string gpInfoFile, const string gpInfoVariable, int verbos=2);
#endif

  // initialise storeage associated with optimizing inputs.
  void initOptimiseXStoreage();
  // initialise storeage associated with active set size.
  void initSparseStoreage();
  // Initialise storeage for anything dependent on number of kernel parameters.
  void initKernStoreage();
  // Initialise the storeage for the model.
  void initStoreage();
  // Set the initial values for the model.
  void initVals();
  
  // For MapModel interface.
  void out(CMatrix& yPred, const CMatrix& inData) const;
  void out(CMatrix& yPred, CMatrix& probPred, const CMatrix& inData) const;
  double outGradParams(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const;
  double outGradX(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const;

  // update alpha representation.
  void updateAlpha() const;
  // CIP-0031: latent = p(f_*); predictive = p(y_*) for Gaussian (adds obs noise once).
  void latentMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  void predictiveMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  [[deprecated("CIP-0031: use predictiveMeanVar (or latentMeanVar for f_*)")]]
  void posteriorMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  void posteriorMean(CMatrix& mu, const CMatrix& X) const;
  // Gradient routines
  void updateCovGradient(unsigned int index, CMatrix &work_invK_Y) const;


  virtual void updateX();
  void updateM() const;
  // update K and dynK and all derived quantities if they are dirty.
  void updateK() const;
  // Update A and D representations
  void updateAD() const;
  // update the gradient matrices.
  void updateG() const;

  // Explicit cache protocol ([CIP-0009](cip/cip0009.md)): mutators call
  // invalidateCache(); const evaluators call ensure* before reading factors.
  // A single CGp instance is single-threaded.
  void invalidateCache();
  void ensureMUpToDate() const { updateM(); }
  void ensureKUpToDate() const { updateK(); }
  void ensureADUpToDate() const { updateAD(); }
  void ensureAlphaUpToDate() const { updateAlpha(); }

  // CIP-0042: parametric prior mean function mu(x) on the latent function, applied
  // after bias/scale: m = (y - bias)/scale - mu(X), E[f*] = scale*(k*' alpha + mu(X*)) + bias.
  // The model clones the mean. Phase 1: dense FTC regression with Gaussian noise only;
  // every other path refuses (typed error) rather than ignoring the mean.
  void setMean(const CMean& mean);
  void clearMean();
  bool hasMean() const { return pmean.get() != 0; }
  const CMean* getMean() const { return pmean.get(); }
  bool isMeanParamFixed(unsigned int i) const { return i<meanParamFixed.size() && meanParamFixed[i]; }
  CMean* getMean() { return pmean.get(); }
  // Throws NotImplementedError if the current configuration cannot honour a mean function.
  void checkMeanSupported(const string& what) const;
  void checkMeanSupportedFor(bool ep, bool laplace, const string& what) const;

  // CIP-0056: SparseLinalgStableFactor is the shipped default (REQ-0007 1.3×).
  // CIP-001B SparseLinalgLQ (LQ of [I,A]) remains opt-in (--sparse-linalg lq).
  // (Seeger et al., arXiv:1710.08717 §3.3 BLR / §4.3 adjoint).
  // Legacy remains for dual-path archaeology via --sparse-linalg legacy.
  bool isStableSparseLinalg() const
  {
    return sparseLinalgMode == SparseLinalgStableFactor;
  }
  bool isLQSparseLinalg() const
  {
    return sparseLinalgMode == SparseLinalgLQ;
  }
  // Whitened B / C path shared by StableFactor and LQ (vs Legacy pdinv).
  bool isWhitenedSparseLinalg() const
  {
    return sparseLinalgMode == SparseLinalgStableFactor
      || sparseLinalgMode == SparseLinalgLQ;
  }
  void setStableSparseLinalg(bool val)
  {
    const int mode = val ? SparseLinalgStableFactor : SparseLinalgLegacy;
    if(mode != sparseLinalgMode)
    {
      sparseLinalgMode = mode;
      setADupToDate(false);
    }
  }
  void setSparseLinalgMode(int mode)
  {
    if(mode != SparseLinalgLegacy
       && mode != SparseLinalgStableFactor
       && mode != SparseLinalgLQ)
      throw ndlexceptions::Error("Unknown sparseLinalgMode");
    if(mode != sparseLinalgMode)
    {
      sparseLinalgMode = mode;
      setADupToDate(false);
    }
  }
  int getSparseLinalgMode() const { return sparseLinalgMode; }

  // compute the approximation to the log likelihood.
  virtual double logLikelihood() const;
  // compute the gradients of the approximation wrt parameters.
  virtual double logLikelihoodGradient(CMatrix& g) const;

  // CIP-0069: the same gradient for every stored value, in the units of its path and
  // before transforms, ties and fixes: fixed parameters and each tied member have an entry.
  struct NaturalGradients
  {
    CMatrix inducing;            // M x domainDim; 1 x 1 for a dense model
    vector<double> windowWidths; // one, or one per unit; weight-space only
    vector<double> mean;
    vector<double> kern;
    vector<double> scale;        // empty unless output scales are learnt
    double likelihoodVariance;   // also for sparse models, which store beta
  };
  double naturalGradients(NaturalGradients& g) const;

  // CIP-0033: GPy-style EP / Laplace on FTC (Bernoulli–probit). Prior K =
  // kern(X,X); no likelihood.variance on the Gram. Requires FTC and outputDim==1.
  // EP and Laplace are mutually exclusive.
  void setEpInference(bool on);
  bool isEpInference() const { return epInference; }
  void setLaplaceInference(bool on);
  bool isLaplaceInference() const { return laplaceInference; }
  // CIP-005D: EP hyper-parameters (damping η, step δ).
  void setEpEta(double e) { epEngine.setEta(e); epUpToDate = false; epSitesLocked = false; }
  void setEpDelta(double d) { epEngine.setDelta(d); epUpToDate = false; epSitesLocked = false; }
  double getEpEta() const { return epEngine.getEta(); }
  double getEpDelta() const { return epEngine.getDelta(); }
  // Newton stopping rule of the Laplace mode search (defaults mirror GPy: 30 iterations, 1e-4).
  void setLaplaceSolver(unsigned int maxIters, double tol, double jitter = 1e-6) { laplaceEngine.setMaxIters(maxIters); laplaceEngine.setTol(tol); laplaceEngine.setJitter(jitter); laplaceUpToDate = false; }
  void setLaplaceTol(double t) { laplaceEngine.setTol(t); laplaceUpToDate = false; }
  void setLaplaceJitter(double j) { laplaceEngine.setJitter(j); laplaceUpToDate = false; }
  void setLaplaceMaxIters(unsigned int n) { laplaceEngine.setMaxIters(n); laplaceUpToDate = false; }
  double getLaplaceTol() const { return laplaceEngine.getTol(); }
  double getLaplaceJitter() const { return laplaceEngine.getJitter(); }
  unsigned int getLaplaceMaxIters() const { return laplaceEngine.getMaxIters(); }
  // Posterior latent mean / var after last EP evaluation (empty if unused).
  const CMatrix& epPosteriorMean() const { return epMu; }
  const CMatrix& epPosteriorVarDiag() const { return epVarDiag; }
  const CMatrix& laplaceMode() const { return laplaceFhat; }
  // CIP-0053: kernel-only prior for elliptical slice sampling at the current θ, X.
  // Uchol is upper-triangular with K = U^T U (kernel Gram, no likelihood variance).
  // mean is μ(X) from CMean, or zeros. f0 is the Laplace mode (column 0) when
  // Laplace inference is on; otherwise the prior mean; otherwise zeros.
  // Does not read Gaussian-path Alpha. Refuses sparse / non-FTC, outputDim != 1,
  // and block likelihoods.
  void prepareEssPrior(CMatrix& Uchol, CMatrix& mean, CMatrix& f0) const;
  // Throws if K is the FTC noise-augmented Gram (likelihood variance on the diagonal).
  void assertEssKernelOnlyGram(const CMatrix& K) const;
  // Draw training latents at the current θ. thin keeps every thin-th state after burn-in.
  // samples is numSamples x N; logLik is numSamples x 1 (site log-likelihood, not the marginal).
  void ellipticalSlice(unsigned int numSamples, unsigned int burnIn, unsigned int thin,
                       unsigned long seed, CMatrix& samples, CMatrix& logLik) const;
  // CIP-0062: control-variable MH of training latents at fixed θ (dense FTC, D=1).
  // XcOrNull null → place/adapt via opts; non-null → use that Xc (no placement).
  // XcOut receives the frozen control inputs. samples is numSamples × N.
  void controlVariableSample(unsigned int numSamples, unsigned int burnIn,
                             unsigned int thin, unsigned long seed,
                             const CControlPlacementOptions& opts,
                             const CMatrix* XcOrNull,
                             CMatrix& samples, CMatrix& logLik, CMatrix& XcOut,
                             double& acceptRateOut,
                             double& residualTraceFractionOut) const;
  // CIP-0033 Phase D / CIP-0036: latent predictive at Xin (EP or Laplace).
  void epLatentMeanVar(CMatrix& mu, CMatrix& varDiag, const CMatrix& Xin) const;
  void laplaceLatentMeanVar(CMatrix& mu, CMatrix& varDiag, const CMatrix& Xin) const;
  // CIP-0026: -KL(q(u)||p(u)) - ½β tr(Cov_f̄) [+ DTCVAR residual] + kern prior.
  // Matches dense CPpa approxLogLikelihood parts 1–4 when DTC/DTCVAR and M=N, Xu=X.
  // Throws for FITC/PITC (different A; use interim CGp LML + noise monitor).
  double sparsePpaElboGpTerms() const;
  void gpCovGrads() const;
  virtual void pointLogLikelihood(const CMatrix& y, const CMatrix& X) const;
  void optimise(unsigned int iters=1000);
  bool equals(const CGp& model, double tol=ndlutil::MATCHTOL) const;
  ModelDescription describe() const;
  void display(ostream& os) const;
  virtual std::string progressSnapshot(const OptimiserEvent& event) const;
  
  virtual unsigned int getOptNumParams() const;
  virtual void getOptParams(CMatrix& param) const;
  // CIP-0069: one name per getOptParams entry, in the same order. Kernel names
  // are the stored coordinate (inv_lengthscale, not lengthscale); a tie group
  // is named after its canonical member.
  void getOptParamNames(vector<string>& names) const;
  virtual void setOptParams(const CMatrix& param);
  // CIP-0046: bit-exact snapshot of the sparse-GP optimiser state. Same layout as
  // getOptParams, but every block is raw (kernel params, beta and inducing W and widths
  // without transforms). getOptParams/setOptParams is not exactly invertible in floating
  // point, so use these to roll back. Sparse approximations only; GP-LVM X is not covered.
  void getRawOptParams(CMatrix& param) const;
  void setRawOptParams(const CMatrix& param);

  virtual string getNoiseType() const;

#ifdef _NDLMATLAB
  mxArray* toMxArray() const;
  void fromMxArray(const mxArray* matlabArray);
#endif

  void readParamsFromStream(istream& in);
  void writeParamsToStream(ostream& out) const;

  inline unsigned int getNumActive() const 
  {
    return numActive;
  }
  void setNumActive(unsigned int val) 
  {
    numActive = val;
  }
  
  void setTargetVals(CMatrix& yvals) 
  {
    DIMENSIONMATCH(yvals.getCols()==getOutputDim());
    DIMENSIONMATCH(yvals.getRows()==getNumData());
    py=&yvals;
    pnoise->setTarget(py);
  }
  void setTargetVals(CMatrix* pyvals) 
  {
    DIMENSIONMATCH(pyvals->getCols()==getOutputDim());
    DIMENSIONMATCH(pyvals->getRows()==getNumData());
    py=pyvals;
    pnoise->setTarget(py);
  }
  void setInputVals(CMatrix& Xvals) 
  {
    DIMENSIONMATCH(Xvals.getCols()==getInputDim());
    DIMENSIONMATCH(Xvals.getRows()==getNumData());
    pX=&Xvals;
  }
  void setInputVals(CMatrix* pXvals) 
  {
    DIMENSIONMATCH(pXvals->getCols()==getInputDim());
    DIMENSIONMATCH(pXvals->getRows()==getNumData());
    pX=pXvals;
  }
  void setInducingVals(CMatrix& Xvals) 
  {
    SANITYCHECK(isSparseApproximation());
    DIMENSIONMATCH(Xvals.getCols()==getInputDim());
    DIMENSIONMATCH(Xvals.getRows()==numActive);
    X_u.deepCopy(Xvals);
  }
  // Flag which indicates whether scales are to be learnt.
  bool isOutputScaleLearnt() const 
  {
    return outputScaleLearnt;
  }
  void setOutputScaleLearnt(const bool val) {
    if(val && hasMean() && isSparseApproximation())
      throw ndlexceptions::NotImplementedError("Learnt output scales with a mean function and a sparse approximation (CIP-0042).");
    outputScaleLearnt=val;
    if(outputScaleLearnt)
    {
      scaleParamFixed.assign(getOutputDim(), false);
      // Match initStoreage(): g_scaleBias is only allocated when scales are learnt.
      g_scaleBias.resize(1, getOutputDim());
    }
    else
      scaleParamFixed.clear();
  }
  bool isOutputBiasLearnt() const 
  {
    return outputBiasLearnt;
  }
  void setOutputBiasLearnt(const bool val) {
    outputBiasLearnt=val;
  }
  double getScaleVal(unsigned int index) const {
    BOUNDCHECK(index<getOutputDim());
    return scale.getVal(0, index);
  }
  void setScaleVal(double val, unsigned int index) {
    BOUNDCHECK(index<getOutputDim());
    scale.setVal(val, 0, index);
    setMupToDate(false);
  }
  void setScale(const CMatrix& scal) {
    DIMENSIONMATCH(scal.getRows()==1);
    DIMENSIONMATCH(scal.getCols()==getOutputDim());
    scale.deepCopy(scal);
    setMupToDate(false);
  } 
  void setActiveSet(const CMatrix& Xu) {
    DIMENSIONMATCH(Xu.getRows()==numActive);
    DIMENSIONMATCH(Xu.getCols()==getInputDim());
    X_u.deepCopy(Xu);
    setKupToDate(false);
  }
  double getBiasVal(unsigned int index) const {
    BOUNDCHECK(index<getOutputDim());
    return bias.getVal(0, index);
  }
  void setBiasVal(double val, unsigned int index) {
    BOUNDCHECK(index<getOutputDim());
    bias.setVal(val, 0, index);
    setMupToDate(false);
  }
  void setBias(const CMatrix& bia) {
    DIMENSIONMATCH(bia.getRows()==1);
    DIMENSIONMATCH(bia.getCols()==getOutputDim());
    bias.deepCopy(bia);
    setMupToDate(false);
  }
  double getBetaVal(unsigned int i=0, unsigned int j=0) const {
    BOUNDCHECK(i<beta.getRows());
    BOUNDCHECK(j<beta.getCols());
    return beta.getVal(i, j);
  }
  void setBetaVal(double val, unsigned int i=0, unsigned int j=0) {
    BOUNDCHECK(i<beta.getRows());
    BOUNDCHECK(j<beta.getCols());
    beta.setVal(val, i, j);
    setADupToDate(false);
    if(isGaussianNoise())
      syncLikelihoodVarianceFromSparseBeta();
  }
  void setBetaVals(double val) {
    beta.setVals(val);
    setADupToDate(false);
    if(isGaussianNoise())
      syncLikelihoodVarianceFromSparseBeta();
  }
  void setBeta(const CMatrix& bet) {
    DIMENSIONMATCH(bet.dimensionsMatch(beta));
    beta.deepCopy(bet);
    setADupToDate(false);
    if(isGaussianNoise())
      syncLikelihoodVarianceFromSparseBeta();
  }
  int getApproximationType() const {
    return approximationType;
  }
  string getApproximationStr() const {
    switch(approximationType) {
    case FTC:
      return "ftc";
    case DTC:
      return "dtc";
    case DTCVAR:
      return "dtcvar";
    case FITC:
      return "fitc";
    case PITC:
      return "pitc";
    case PEP:
      return "pep";
    default:
      throw ndlexceptions::Error("Unknown approximation type");
    }
  }
  void setApproximationStr(const string val) {
    if(val=="ftc") 
      setApproximationType(FTC);
    else if(val=="dtc")
      setApproximationType(DTC);
    else if(val=="dtcvar")
      setApproximationType(DTCVAR);
    else if(val=="fitc")
      setApproximationType(FITC);
    else if(val=="pitc")
      setApproximationType(PITC);
    else if(val=="pep")
      setApproximationType(PEP);
    else
      throw ndlexceptions::Error("Unknown approximation type");
  }

  void setPepAlpha(double a) {
    if(!(a > 0.0 && a <= 1.0))
      throw ndlexceptions::Error("PEP alpha must be in (0, 1]");
    pepAlpha = a;
    invalidateCache();
  }
  double getPepAlpha() const { return pepAlpha; }

  void setApproximationType(unsigned int val) {
    if(hasMean() && val!=FTC && isOutputScaleLearnt())
      throw ndlexceptions::NotImplementedError("Mean function with a sparse approximation and learnt output scales (CIP-0042).");
    approximationType=val;
    if(approximationType == FTC)
      setSparseApproximation(false);
    else if(approximationType == DTC)
      setSparseApproximation(true);
    else if(approximationType == DTCVAR)
      setSparseApproximation(true);
    else if(approximationType == FITC)
      setSparseApproximation(true);
    else if (approximationType == PITC)
      setSparseApproximation(true);
    else if (approximationType == PEP)
      setSparseApproximation(true);
    else
      throw ndlexceptions::Error("Unknown approximation type");
    invalidateCache();
  }

  // CIP-000F: GPmat-compatible contiguous PITC blocks (0-based inclusive ends).
  void initDefaultBlockEnd();
  unsigned int getNumBlocks() const { return (unsigned int)blockEnd.size(); }
  void getBlockRange(unsigned int block, unsigned int& start, unsigned int& endInclusive) const;

  // Flag which indicates if a sparse approximation is used.
  bool isSparseApproximation() const 
  {
    return sparseApproximation;
  }
  void setSparseApproximation(const bool val) 
  {
    sparseApproximation=val;
  }
  // Whether noise model on outputs is spherical.
  bool isSpherical() const 
  {
    return spherical;
  }
  void setSpherical(const bool val) {
    spherical = val;
  }
  // Whether inducing variables are fixed.
  bool isInducingFixed() const 
  {
    return inducingFixed;
  }
  void setInducingFixed(const bool val) 
  {
    if(!val && pInducing != 0 && pInducing->typeName() == "hermite")
      throw ndlexceptions::Error(
          "Hermite inducing (E4): windows have no free parameters; inducing cannot be unfixed.");
    inducingFixed = val;
  }

  // CIP-001C: inducing-variable family ("points" | "whitenoise").
  void setInducingType(const string& typeName);
  void setInducing(CInducing* pInd);
  string getInducingType() const;
  // CIP-003D: W1-W3 for Hermite inducing on this model's data (empty otherwise).
  vector<string> hermiteWarnings() const;
  CInducing* getInducing() { return pInducing; }
  const CInducing* getInducing() const { return pInducing; }
  // Meff = M - tr(C^{-1}) after ensureAD (whitened path); legacy uses A.
  double getEffectiveInducingCount() const;

  // Model-level GPy-style paths (CIP-0014 Phase C): kern.*, beta, scale.j,
  // likelihood.variance (CIP-0027; alias Gaussian_noise.variance).
  vector<string> paramPaths() const;
  double getByPath(const string& path) const;
  void setByPath(const string& path, double val);

  // Per-parameter fix masks (CIP-0014 Phase B). Paths use Phase A kernel
  // names (e.g. rbf.variance); also beta, scale.j, likelihood.variance.
  // Not stream-persisted yet.
  void fix(const string& path);
  void unfix(const string& path);
  bool isFixed(const string& path) const;
  void fixKernParam(unsigned int index);
  void unfixKernParam(unsigned int index);
  bool isKernParamFixed(unsigned int index) const;
  void fixBeta(bool val=true);
  bool isBetaFixed() const { return betaFixed; }
  void fixLikelihoodVariance(bool val=true);
  bool isLikelihoodVarianceFixed() const { return likelihoodVarianceFixed; }
  void clearFixes();

  // CIP-0027: Gaussian observation noise on the likelihood.
  bool isGaussianNoise() const;
  double getLikelihoodVariance() const;
  // CIP-003B: attach a prior to a parameter named as in fix()/setByPath
  // (kernel paths such as rbf.lengthscale, or likelihood.variance). The model
  // does not take ownership of dist; it must outlive the model.
  void addPriorByPath(const string& path, CDist* dist);
  void constrainBounded(const string& path, double lower, double upper);
  void constrainPositive(const string& path);
  void unconstrain(const string& path);
  // CIP-0050: Path-based parameter tying (gather/scatter tie-group projection).
  void tie(const vector<string>& paths);
  void untie(const string& path);
  void clearTies();
  vector<vector<string>> ties() const;
  bool isKernParamTiedFollower(unsigned int index) const;
  // CIP-003B: log prior and its gradient (log-likelihood convention) for likelihood.variance.
  // CIP-003B: sampling target (exact FTC, Gaussian likelihood only for now).
  void sampledParams(std::vector<SampledParam>& params) const;
  const COptimisable& optimisable() const { return *this; }
  double noisePriorLogProb() const;
  double noisePriorGradBeta() const;
  double noisePriorGradVariance() const;
  void setLikelihoodVariance(double val);
  bool addsLikelihoodVarianceToGram() const;
  // Phase C: permit free White and free likelihood.variance together (FTC).
  void setAllowWhiteAndLikelihoodNoise(bool val) { allowWhiteAndLikelihoodNoise = val; }
  bool isAllowWhiteAndLikelihoodNoise() const { return allowWhiteAndLikelihoodNoise; }
  // Throws if FTC Gaussian has trainable White and free likelihood.variance
  // without allowWhiteAndLikelihoodNoise (CIP-0027 Phase C harden).
  void enforceObservationNoisePolicy() const;
  // Flag which indicates if K/Kinv/DynK/DynKInv need recomputation.
  bool isKupToDate() const 
  {
    return KupToDate;
  }
  void setKupToDate(const bool val) const
  {
    KupToDate = val;
    if(!KupToDate)
    {
      epUpToDate = false;
      setAlphaUpToDate(false);
      setADupToDate(false);
    }
  }
  // Flag which indicates if A,D etc. need recomputation.
  bool isADupToDate() const 
  {
    return ADupToDate;
  }
  void setADupToDate(const bool val) const 
  {
    ADupToDate = val;
  }
  // Flag which indicates if alphas need recomputation.
  bool isAlphaUpToDate() const 
  {
    return AlphaUpToDate;
  }
  void setAlphaUpToDate(const bool val) const 
  {
    AlphaUpToDate = val;
  }
  // Flag which indicates if M needs recomputation.
  bool isMupToDate() const 
  {
    return MupToDate;
  }
  void setMupToDate(const bool val) const 
  {
    MupToDate = val;
    if(!MupToDate)
    {
      setAlphaUpToDate(false);
      setADupToDate(false);
    }
  }
  bool isOptimiseX() const 
  {
    return optimiseX;
  }
  void setOptimiseX(const bool val) 
  {
    if(val && hasMean())
      throw ndlexceptions::NotImplementedError("Optimising inputs with a mean function (CIP-0042).");
    bool change = false;
    if(val!=optimiseX)
      change = true;
    optimiseX = val;
    if(change)
      initOptimiseXStoreage();
  }
  bool isBackConstrained() const
  {
    return backConstrained;
  }
  void setBackConstrained(const bool val)
  {
    backConstrained = val;
  }
  inline const CKern* getKernel() const {
    return pkern;
  }
  // CIP-0057: façades / joint targets need the noise model without DBG builds.
  inline const CNoise* getNoise() const { return pnoise; }
  inline CNoise* getNoise() { return pnoise; }
 
  CMapModel* backConstraintModel; // for mapping constraints on latent variables.
  CMatrix X_u; // for inducing variables if needed (centres storage; inducing object aliases).
  ~CGp();

  CMatrix* pX;
  CMatrix* py;  // target data.

  // if debugging, make lots of these variables available for checking in python.
#ifndef DBG  
 private:
#endif
  bool optimiseX;
  bool backConstrained;

  mutable CMatrix m;  // scaled and biased Y (less the mean function, if any)
  std::shared_ptr<CMean> pmean; // CIP-0042 prior mean (null: zero mean). Shared by copies, as pkern/pnoise are.
  mutable CMatrix meanX;        // mu(X), N x D, valid when pmean and MupToDate
  vector<bool> meanParamFixed;
  mutable CMatrix Alpha; // SVM style 'alphas'.
  

  // Temporary variables for sparse approximations.
  mutable CMatrix Am;  
  mutable CMatrix Lm;  
  mutable CMatrix invLmV;  
  mutable CMatrix bet;  
  mutable CMatrix diagD;  
  mutable CMatrix sqrtDiagD;  
  mutable CMatrix scaledM; // numData*outputDim storage matrix.
  mutable CMatrix V;  // numActive*numData storage matrix
  mutable CMatrix E; // numActive*numData storage matrix
  mutable CMatrix EET; // numActive*numActive storage matrix.
  mutable CMatrix AinvE; // numActive*outputDim storage matrix.
  mutable CMatrix AinvEET; // numActive*numActive storage matrix.
  mutable CMatrix AinvEETAinv; // numActive*numActive storage matrix.
  mutable CMatrix AinvK_uf; // numActive*numData storage matrix.
  mutable CMatrix EMT; // numActive*numData storage matrix.
  mutable CMatrix AinvEMT; // numActive*numData storage matrix.
  mutable CMatrix invK_uuK_uf; // numActive*numData storage matrix.
  mutable CMatrix invK_uuK_ufDinv; // numActive*numData storage matrix. 
  mutable CMatrix invK_uuK_ufDinvQ; // numActive*numData storage matrix. 
  mutable CMatrix diagMMT; // numData*1 storage matrix.
  mutable CMatrix diagQ; // numData*1 storage matrix.
  mutable CMatrix diagK_ufdAinvplusAinvEETAinvK_fu; // numData*1 storage matrix.
  mutable CMatrix K_ufdotTimesAinvEMT; // numActive*numData storage matrix.
  mutable CMatrix diagK_ufAinvEMT; // numData*1 storage matrix.

  // PITC block state ([CIP-000F](cip/cip000F.md)).
  vector<unsigned int> blockEnd; // inclusive 0-based end index per block
  mutable vector<CMatrix> blockK;
  mutable vector<CMatrix> blockD;
  mutable vector<CMatrix> blockDinv;
  mutable vector<CMatrix> blockLcholD;
  mutable vector<double> logDetD;
  mutable vector<CMatrix> gLambdaBlock; // covGrad w.r.t. each block kernel
  mutable CMatrix pitcKufDinvm; // numActive * outputDim
  mutable double logDetDSum;
  
  
  CMatrix beta;
  CMatrix nu;
  CMatrix scale;
  CMatrix bias;
  
  CMatrix g;
  CKern* pkern;
  CStationaryWork kernWork;
  CNoise* pnoise;
  // CIP-0064: constructors borrow pkern/pnoise; stream / MATLAB load may allocate
  // replacements and set these so ~CGp frees them.
  bool ownKernel;
  bool ownNoise;
  
  unsigned int maxTries;

  mutable vector<int> inducingIndices;
  mutable CMatrix gDiagX;
  mutable CMatrix gK_uf;
  mutable CMatrix gK_uu;
  mutable CMatrix gK_star;
  mutable CMatrix gLambda;
  mutable CMatrix gBeta;

  mutable CMatrix K;
  mutable CMatrix invK;
  mutable CMatrix diagK;
  mutable CMatrix LcholK;
  mutable double logDetK;

  mutable CMatrix covGrad;
  mutable CMatrix tempgX;

  mutable CMatrix K_uu;
  mutable CMatrix invK_uu;
  mutable double logDetK_uu;

  mutable CMatrix StorekN;

  mutable CMatrix K_uf;

  mutable CMatrix A;
  mutable CMatrix Ainv;
  mutable CMatrix LcholA;
  mutable double logDetA;

  // CIP-0012 / CIP-001B whitened state (spherical sparse).
  mutable CMatrix B;       // U^{-T} K_uf (M × N)
  mutable CMatrix Cmat;    // I + β B B^T (StableFactor); unused for LQ forward
  mutable CMatrix LcholC;  // upper chol(C) or upper R = L^T from LQ of [I,A]
  mutable double logDetC;
  // CIP-001B: Q from LQ of [I, A] (M × (M+N)), rows orthonormal; needed for lqAdjoint.
  // Formed lazily via lqFormQ from Householder (Wlq, tauLq) — skip dorglq in updateAD.
  mutable CMatrix Qlq;
  mutable CMatrix Wlq;
  mutable std::vector<double> tauLq;
  mutable bool QlqReady;

  // Representations for intermediate gradients.
  mutable CMatrix dgKX;
  mutable CMatrix gKX;
  mutable CMatrix gKX_uf;
  mutable CMatrix gKX_uf2;

  // Matrices where gradients are temporarily stored.
  mutable CMatrix g_scaleBias;
  mutable CMatrix g_param; 
  mutable CMatrix gX_u;
  mutable CMatrix gXorW;
  CMapModel* pbackModel;
  // if debugging, still make the remainder available.
#ifdef DBG
 private:
#endif
  void _init();
  void _updateK() const; // update K with the inverse of the kernel plus beta terms computed from the active points.
  void _updateInvK(unsigned int dim=0) const;
  // out := invK_uu * rhs (Legacy: gemm; StableFactor: two trsm against upper LcholK).
  void _multiplyInvKuu(CMatrix& out, const CMatrix& rhs) const;
  // CIP-0012: B := U^{-T} K_uf (one trsm on upper LcholK).
  void _whitenKuf(CMatrix& B, const CMatrix& Kuf) const;
  void _testComputeKx(CMatrix& kX, const CMatrix& Xin) const; /// compute the kernel for some test points.
  
  void _posteriorMean(CMatrix& mu, const CMatrix& kX) const; /// compute the posterior mean given the kernel evaluated at test points.
  void _meanGradientWeights(CMatrix& G) const;
  void _addMeanToPosterior(CMatrix& mu, const CMatrix& Xin) const; // CIP-0042: mu += scale * mean(Xin)
  // CIP-0031: includeObservationNoise adds 1/β (sparse) or likelihood.variance (FTC Gram path).
  void _posteriorVar(CMatrix& varSigma, CMatrix& kX, const CMatrix& Xin,
                     bool includeObservationNoise) const;
  void _posteriorMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& Xin,
                         bool includeObservationNoise) const;
  double _observationNoiseVariance() const;
  double jitter;

  CTransform* betaTransform;

  unsigned int numActive;
  int approximationType; /// FTC, DTC, FITC, PITC, DTCVAR, PEP
  double pepAlpha; /// CIP-0051: PEP power parameter alpha in (0, 1]
  int sparseLinalgMode; /// SparseLinalgLegacy, StableFactor, or LQ
  int numCovStruct;

  bool outputScaleLearnt;
  bool outputBiasLearnt;
  bool sparseApproximation;
  bool terminate;
  bool epUpdate; // legacy IVM-era flag (unused on CGp); prefer epInference
  bool epInference; // CIP-0033 FTC EP
  bool laplaceInference; // CIP-0033 FTC Laplace
  mutable bool epUpToDate;
  mutable bool laplaceUpToDate;
  // During optimise(), match GPy's alternated EP: one full site loop, then
  // each hyperparameter step only refreshes the Gaussian term from frozen sites.
  mutable bool epAlternate;
  mutable bool epSitesLocked;
  mutable CEpInference epEngine;
  mutable CLaplaceInference laplaceEngine; // solver settings (template for the columns)
  mutable std::vector<CLaplaceInference> laplaceCols; // one per output (CIP-003E)
  mutable CEpSites epSites;
  mutable CMatrix epMu;
  mutable CMatrix epVarDiag;
  mutable CMatrix laplaceFhat;
  mutable double epLogMarginalCache;
  mutable double laplaceLogMarginalCache;
  double epLogLikelihood() const; // GPy EP marginal + kern prior
  // CIP-003E: EP always uses the block engine (legacy run() remains for fixtures).
  bool epUsesBlockEngine() const { return true; }
  double laplaceLogLikelihood() const;
  bool loadedModel;
  bool spherical;
  bool inducingFixed;
  bool betaFixed;
  bool likelihoodVarianceFixed;
  bool allowWhiteAndLikelihoodNoise;
  mutable bool dualNoiseWarned;
  vector<bool> kernParamFixed;
  vector<int> kernParamTieCanonical; // -1 if free/canonical, else canonical kern param index (CIP-0050)
  vector<vector<string>> tieGroupPaths; // canonical + followers for ties() introspection (CIP-0050)
  vector<bool> scaleParamFixed;
  void ensureKernFixedSize();
  void ensureKernTieSize();
  void resolveFixPath(const string& path, int& kind, unsigned int& index) const;
  // kind: 0=kern, 1=beta, 2=scale, 3=likelihood.variance (CIP-0027)
  bool isLikelihoodVariancePath(const string& path) const;
  bool hasWhiteComponent() const;
  bool hasTrainableWhite() const;
  void syncSparseBetaFromLikelihoodVariance();
  void syncLikelihoodVarianceFromSparseBeta();
  void maybeWarnDualObservationNoise() const;
  mutable bool KupToDate;
  mutable bool AlphaUpToDate;
  mutable bool ADupToDate;
  mutable bool MupToDate;

  CInducing* pInducing; // owned; points / white-noise inducing contract
  
  string type;
};

// Functions which operate on the object
void writeGpToStream(const CGp& model, ostream& out);
void writeGpToFile(const CGp& model, const string modelFileName, const string comment="");
CGp* readGpFromStream(istream& in);
CGp* readGpFromFile(const string modelfileName, int verbosity=2);


#endif /* CGP_H */
