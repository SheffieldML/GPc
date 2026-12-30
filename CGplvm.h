/* This file contains classes for representing Gaussian processes latent variable models. The model relies on the CKern class.

05/11/2005 Changed use of abs (which was calling f2c code) to fabs to improve compatability with MSVC.

21/10/2005 Major structural changes to the class. William V. Baxter has included code to allow the `GP-DM' of Wang et al. to be run with this code. As part of this change the back constrained classes and the standard model have been merged. There are many comments added as part of Bill's addition of this material. For the moment, 

20/10/2005 Incorporating William V. Baxter's changes for compiling under MSVC. In this file key changes include, use of the new addVal matrix method, addition of comments Bill used while going through the code (which may be helpful to other users). Finally there are a couple of code tidy ups (formatting etc.). */

#ifndef CGPLVM_H
#define CGPLVM_H
#include "CMltools.h"
#include "CPosteriorTarget.h"

using namespace std;

const double NULOW=1e-16;
const string GPLVMVERSION="0.2";

class CGplvm : public CDataModel, public CProbabilisticOptimisable, public CPosteriorTarget, public CStreamInterface, public CMatInterface
{
public:
  CGplvm();
  // Constructor given a kernel
  CGplvm(CKern* kernel, CScaleNoise* nois, const int latDim=2, const int verbos=2);
  // Constructor given a regular kernel and a kernel for dynamics (GPDM)
  CGplvm(CKern* kernel, CKern* dynKernel, CScaleNoise* nois, const int latDim=2, const int verbos=2);

  CGplvm(CKern* kernel, CMatrix* backKernel, CScaleNoise* nois, const int latDim=2, const int verbos=2);
  CGplvm(CKern* kernel, CKern* dynKernel, CMatrix* backKernel, CScaleNoise* nois, const int latDim=2, const int verbos=2);


  // Owns gX. pX, bK, the kernels and the noise belong to the caller.
  ~CGplvm();
  CGplvm(const CGplvm&) = delete;
  CGplvm& operator=(const CGplvm&) = delete;

  void writeParamsToStream(ostream& os) const;
  void readParamsFromStream(istream& is);

  // Initialise the storeage for the model.
  virtual void initStoreage();
  // Set the initial values for the model.
  virtual void initVals();
  void initX();
  virtual void initXpca();
  virtual void initXrand();

  void out(CMatrix& yPred, const CMatrix& inData) const;
  void out(CMatrix& yPred, CMatrix& probPred, const CMatrix& inData) const;
  // CIP-0031: MAP GPLVM has no separate observation-noise term in prediction;
  // latent and predictive are identical (FTC-style signal posterior).
  void latentMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  void predictiveMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  [[deprecated("CIP-0031: use latentMeanVar / predictiveMeanVar (identical on MAP GPLVM)")]]
  void posteriorMeanVar(CMatrix& mu, CMatrix& varSigma, const CMatrix& X) const;
  // Gradient routines
  void updateCovGradient(int index, CMatrix &work_invK_Y) const;
  void updateDynCovGradient(int index, CMatrix &work_invK_X) const;
  
  virtual void updateX();
  // update K and dynK and all derived quantities if they are dirty.
  void updateK() const;

  // Explicit cache protocol ([CIP-0009](cip/cip0009.md)). Single-threaded.
  void invalidateCache();
  void ensureKUpToDate() const { updateK(); }
  // compute the approximation to the log likelihood.
  virtual double logLikelihood() const;
  // compute the gradients of the approximation wrt parameters.
  double logLikelihoodGradient(CMatrix& g) const;
  virtual void pointLogLikelihood(const CMatrix& y, const CMatrix& X) const;
  void optimise(const int iters=1000);
  bool equals(const CGplvm& model, const double tol=ndlutil::MATCHTOL) const;
  void display(ostream& os) const;
  
  // CIP-003B: posterior-sampling description of the optimiser parameters
  // (kernel parameters, then latent positions X[i,j] in getOptParams order).
  // Supports the plain MAP GPLVM only; the N(0, I) latent regulariser is the
  // prior on X. Dynamics, back constraints and learnt input scales refuse.
  void sampledParams(std::vector<SampledParam>& params) const;
  const COptimisable& optimisable() const { return *this; }

  virtual unsigned int getOptNumParams() const;
  virtual void getOptParams(CMatrix& param) const;
  virtual void setOptParams(const CMatrix& param);
  double computeObjectiveGradParams(CMatrix& g) const
  {
    double ll = logLikelihoodGradient(g);
    g.negate();
    return -ll;
  }
  double computeObjectiveVal() const
  {
    return -logLikelihood();
  }
#ifdef _NDLMATLAB
  mxArray* toMxArray() const { 
 SANITYCHECK(false && "NOT IMPLEMENTED"); return 0;
                                       }
  void fromMxArray(const mxArray* matlabArray) {
 SANITYCHECK(false && "NOT IMPLEMENTED");
   }
#endif

  int getNumProcesses() const
  {
    return dataDim;
  }
  void setNumProcesses(const int val)
  {
    dataDim = val;
  }
  int getLatentDim() const
  {
    return latentDim;
  }
  void setLatentDim(const int val) 
  {
    latentDim = val;
  }
  inline unsigned int getNumData() const
  {
    return numData;
  }
  void setNumData(const int val)
  {
    numData = val;
  }
  inline int getNumActive() const
  {
    return numActive;
  }
  void setNumActive(const int val)
  {
    numActive = val;
  }
  
  void setLatentVals(CMatrix* Xvals) 
  {
    DIMENSIONMATCH(pX->getCols()==latentDim);
    DIMENSIONMATCH(pX->getRows()==numData);
    pX = Xvals;
  }
  // Flag which indicates whether scales are to be learnt.
  // (WVB: These are equivalent to the scales in Grochow et al's SGPLVM,
  //  but here we use Y_i/w_i instead of Y_i*w_i)
  bool isInputScaleLearnt() const
  {
    return inputScaleLearnt;
  }
  void setInputScaleLearnt(const bool val)
  {
    inputScaleLearnt=val;
  }
  // Flag which indicates if a dynamic model is to be learnt.
  bool isDynamicModelLearnt() const
  {
    return dynamicsLearnt;
  }
  void setDynamicModelLearnt(const bool val)
  {
    dynamicsLearnt=val;
    if(!val)
      setDynamicKernelLearnt(val);
  }
  // Flag which indicates if the kernel parameters of the dynamics are to be learnt.
  bool isDynamicKernelLearnt() const
  {
    return dynamicKernelLearnt;
  }
  void setDynamicKernelLearnt(const bool val)
  {
    dynamicKernelLearnt=val;
  }
  // Flag which indicates if the dynamics portion of log-likelihood is
  // to be scaled.  If you learn kernel parameters, the GPDM extension
  // doesn't normally have much impact, the dynamicScalingVal acts as
  // a multiplier to the GPDM terms of the log likelihood. This isn't
  // theoretically justified, but has been used by practitioners so is
  // made available here. The scale is automatically set to the ratio
  // of the data dimension over the latent dimension.
  bool isDynamicScaling() const
  {
    if(dynamicScalingVal == 1.0)
      return false;
    else
      return true;
  }
  void setDynamicScaling(const bool val)
  {
    if(val)
      dynamicScalingVal = (double)dataDim/(double)latentDim;
    else 
      dynamicScalingVal = 1.0;
    
  }
  // Flag which indicates if back-constraint is used.
  bool isBackConstrained() const
  {
    return backConstraint;
  }
  void setBackConstrained(const bool val)
  {
    backConstraint=val;
  }
  string getApproximationType() const
  {
    return approximationType;
  }
  void setApproximationType(const string val) 
  {
    approximationType=val;
    if(approximationType == "ftc")
      setSparseApproximation(false);
    else if(approximationType == "dtc")
      setSparseApproximation(true);
    else if(approximationType == "fitc")
      setSparseApproximation(true);
    else if (approximationType == "pitc")
      setSparseApproximation(true);
    else
      throw ndlexceptions::Error("Unknown approximation type");
  }
  // Flag which indicates if a sparse approximation is used.
  bool isSparseApproximation() const
  {
    return sparseApproximation;
  }
  void setSparseApproximation(const bool val)
  {
    sparseApproximation=val;
  }
  // Flag which indicates if K/Kinv/DynK/DynKInv need recomputation.
  bool isKupToDate() const
  {
    return KupToDate;
  }
  void setKupToDate(const bool val) const
  {
    KupToDate = val;
  }
  
  void setLabels(const vector<int> labs)
  {
    DIMENSIONMATCH(labs.size()==numData);
    labels = labs;
    labelsPresent = true;
  }
  bool isLabels() const
  {
    return labelsPresent;
  }
  void setLabel(const int val, const int index)
  {
    BOUNDCHECK(index<numData);
    BOUNDCHECK(index>=0);
    labels[index] = val;
  }
  int getLabel(const int index) const
  {
    BOUNDCHECK(index<numData);
    BOUNDCHECK(index>=0);
    return labels[index];
  }
  int getMaxLabelVal() const
  {
    return *max_element(labels.begin(), labels.end());
  }
  int getMinLabelVal() const
  {
    return *min_element(labels.begin(), labels.end());
  }
  bool isLatentRegularised() const
  {
    return regulariseLatent;
  }
  void setLatentRegularised(const bool val)
  {
    regulariseLatent=val;
  }
  
  CMatrix* pX;
  CMatrix X_u; // for inducing variables if needed.
  CMatrix Xout; // for dynamics: row-shifted X with break rows zeroed
  CMatrix m;  // scaled and biased Y
  CMatrix beta;
  CMatrix nu;
  CMatrix g;
  CKern* pkern;
  CStationaryWork kernWork;
  CKern* dynKern;
  CStationaryWork dynKernWork;
  CScaleNoise* pnoise;
  vector<int> dynBreakList; // Sequence start frames (usually just 0)
  CMatrix* bK;   // the back kernel if back-constrained
  CMatrix A;  // raw updated X before transform by bK (if back-constrained)
  mutable CMatrix K;
  mutable CMatrix dynK;
  
protected:
  mutable vector<CMatrix*> gX;
  mutable CMatrix gDiagX;
  mutable CMatrix invK;
  mutable CMatrix invDynK;
  mutable CMatrix LcholK;
  mutable CMatrix LcholDynK;
  mutable double logDetK;
  mutable double logDetDynK;
  mutable CMatrix covGrad;
  mutable CMatrix tempgX;
 
private:

  void _init();

  void _updateK() const; // update K with the inverse of the kernel plus beta terms computed from the active points.
  void _updateInvK(int dim=0) const;
  void _updateDynK() const;
  void _updateInvDynK(int dim=0) const;
  bool inputScaleLearnt;
  bool dynamicsLearnt;
  bool dynamicKernelLearnt;
  double dynamicScalingVal;
  bool backConstraint;
  bool sparseApproximation;
  bool regulariseLatent;
  bool labelsPresent;
  vector<int> labels;
  int latentDim;
  int dataDim;
  int numData;
  int numActive;
  bool terminate;
  bool epUpdate;
  bool loadedModel;
  string approximationType;
  mutable bool KupToDate;
  int numCovStruct;

  string type;
};

// Functions which operate on the object
void writeGplvmToStream(const CGplvm& model, ostream& out);
void writeGplvmToFile(const CGplvm& model, const string modelFileName, const string comment="");
CGplvm* readGplvmFromStream(istream& in);
CGplvm* readGplvmFromFile(const string modelfileName, const int verbosity=2);


#endif /* CGPLVM_H */
