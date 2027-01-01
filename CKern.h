/* This file and CKern.cpp contains classes for representing kernels. These classes do not store the kernel matrix, they merely store the kernels characteristics. There are several types of kernel provided, and it should be easy to add others. CCmpndKern provides a class which forms an additive kernel from individual kernels (i.e. a linear plus an RBF kernel).

16/03/2007 Added code to compute parameter gradients when two X matrices are provided. This enables use of the toolbox with DTC, FITC, PITC approximations. Also changed the transformation of kernel parameters to be by exponential rather than negLogLogit, in line with the default in the MATLAB kern toolbox.

22/10/2005 Added updateX method to class, from William V. Baxter's changes to make computation more efficient. The changes involve precomputing the distance matrix and a portion of the kernel matrix and storing it for later use. UpdateX is called when X has changed so that these stored values are recomputed.

21/10/2005 More changes from William V. Baxter. Most are removal of redundant const modifiers, but also vector<CMatrix*> is now being passed as a reference, rather than by value.

20/10/2005 Incorporated changes from William V. Baxter to allow compilation under MSVC. */

#ifndef CKERN_H
#define CKERN_H
#include <cmath>
#include <iostream>
#include <memory>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <algorithm>
#include "ndlassert.h"
#include "CTransform.h"
#include "CDataModel.h"
#include "CMatrix.h"
#include "CDist.h"
#include "ndlstrutil.h"
#include "ndlutil.h"
#include "CModelDescription.h"
using namespace std;


const string KERNVERSION="0.1";

// CIP-005B Part 5: stationary distance/K scratch owned outside the kernel.
struct CStationaryWork {
  CMatrix r2Sym;
  CMatrix kSym;
  CMatrix r2Rect;
  CMatrix kRect;
  const void* owner;
  unsigned int symEpoch;
  unsigned int rectEpoch;
  const CMatrix* symX;
  const CMatrix* rectX;
  const CMatrix* rectX2;
  bool symValid;
  bool rectValid;
  CStationaryWork()
    : owner(0), symEpoch(0), rectEpoch(0),
      symX(0), rectX(0), rectX2(0), symValid(false), rectValid(false) {}
};

// CIP-004B: LTI SDE / state-space matrices for a kernel (native param order).
struct CSdeState {
  CMatrix F;
  CMatrix L;
  CMatrix Qc;
  CMatrix H;
  CMatrix Pinf;
  CMatrix P0;
  vector<CMatrix> dF;
  vector<CMatrix> dQc;
  vector<CMatrix> dPinf;
  vector<CMatrix> dP0;

  void resizeDerivs(unsigned int nParams, unsigned int stateDim, unsigned int noiseDim)
  {
    dF.assign(nParams, CMatrix(stateDim, stateDim));
    dQc.assign(nParams, CMatrix(noiseDim, noiseDim));
    dPinf.assign(nParams, CMatrix(stateDim, stateDim));
    dP0.assign(nParams, CMatrix(stateDim, stateDim));
    for(unsigned int p = 0; p < nParams; p++)
    {
      dF[p].zeros();
      dQc[p].zeros();
      dPinf[p].zeros();
      dP0[p].zeros();
    }
  }
};

// The base class for all kernels. It implements: CMatinterface, for
// saving and loading from MATLAB; CRegularisable, for placing priors
// over parameters; CTransformable, for allowing parameters to be
// transformed so that they are only optimised in, for example,
// positive half-spaces

// CIP-0043: which Hermite window degrees give a non-trivial K_fu for a kernel.
//   ODD:  odd k >= 1 (erf-type kernels: CMlpKern, CMlpardKern).
//   RELU: k = 0, k = 1 and even k >= 2 (ReLU is not odd; odd k >= 3 vanish identically).
enum HermiteDegreeFamily { HERMITE_DEGREES_ODD = 0, HERMITE_DEGREES_RELU = 1 };

class CKern : public CMatInterface, public CStreamInterface, public CTransformable, public CRegularisable {
 public:
  CKern() : updateXused(false), inputDim(0), stationary(false) {}
  CKern(const CMatrix& X) : updateXused(false), inputDim(0), stationary(false) {}
  CKern(unsigned int inDim) : updateXused(false), inputDim(0), stationary(false) {}
  CKern(const CKern& kern)
    : CRegularisable(kern),
      nParams(kern.nParams),
      kernName(kern.kernName),
      type(kern.type),
      paramNames(kern.paramNames),
      activeDims(kern.activeDims),
      updateXused(kern.updateXused),
      inputDim(kern.inputDim),
      stationary(kern.stationary) {}
  
  virtual ~CKern()  {}
  virtual CKern* clone() const=0;
  // set initial parameters.
  virtual void setInitParam()=0;
  // compute an element of the diagonal.
  virtual double diagComputeElement(const CMatrix& X, unsigned int index) const=0;
  // compute the entire diagonal
  virtual void diagCompute(CMatrix& d, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.rowsMatch(d));
    DIMENSIONMATCH(d.getCols()==1);
    for(unsigned int i=0; i<X.getRows(); i++)
      d.setVal(diagComputeElement(X, i), i);
  }
  // Compute the diagonal at particular indices.
  virtual void diagCompute(CMatrix& d, const CMatrix& X, const vector<unsigned int> indices) const
  {
    DIMENSIONMATCH(d.getRows()==indices.size());
    DIMENSIONMATCH(d.getCols()==1);
    for(unsigned int i=0; i<indices.size(); i++)
      d.setVal(diagComputeElement(X, indices[i]), i);
  }
 
  // Set the parameters of the kernel.
  virtual void setParam(double, unsigned int)=0;
  // Get gradients of the kernel with respect to input values.
  //   g[i].val(k,j) = d kern(X_row_i,X2_row_k)/ d x_component_j
  virtual void getGradX(vector<CMatrix*>& gX, const CMatrix& X, const CMatrix& X2, bool addG=false) const
  {
    for(unsigned int i=0; i<X.getRows(); i++)
      getGradX(*gX[i], X, i, X2, addG);
  }
  virtual void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const=0;
  // Get gradients of the kernel diagonal with respect to input values.
  // WVB: I think this is separate from getGradX just because the diagonal vals
  // (i.e. kern(X_row_i,X_row_i) should always be taken from the same matrix X.
  // Not to imply that I understand why we need X and X2 in getGradX, really.
  virtual void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const=0;
  // CIP-002D follow-up: accumulate ∂L/∂Z for point inducing from cotangents
  // gKuu (M×M) and gKuf (M×N). Default loops getGradX; RBF/Lin override with GEMM.
  // Optional KuuCached/KufCached skip recomputing kernel matrices (CoE 2026-11-22).
  virtual void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuu, const CMatrix& gKuf,
                             const CMatrix* KuuCached = 0,
                             const CMatrix* KufCached = 0) const;
  // CIP-003F A3: process-wide switch selecting the per-element reference
  // implementation of the CIP-0028 ridge windows (K_fu and its gradients) in
  // place of the GEMM-based bulk path.  Intended for equivalence tests only.
  static void setLegacyRidge(bool legacy);
  static bool legacyRidge();

  // CIP-003F A2: accumulate into gX (N x d) the input gradient of the cross
  // covariance, gX(b,:) += sum_m gKuf(m,b) dK(z_m, x_b)/dx_b.  Default loops
  // getGradX per datum (the oracle); stationary and MLP kernels override with
  // GEMM forms.  KufCached, when given, must be this kernel's own K(Z, X).
  virtual void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  // CIP-0040 Phase 1c: true when diagCompute is a stochastic unbiased estimate of the exact
  // diagonal (it may then fall below the Nystrom term; callers must not clamp it).
  virtual bool diagIsEstimated() const { return false; }
  // CIP-005B Phase 2: true when whole-matrix compute / grad paths are native
  // matrix ops (not element-loop adapters). Device backends may refuse false.
  virtual bool isBulkNative() const { return false; }
  // CIP-004B: continuous-time SDE representation for state-space inference.
  virtual bool hasSdeRepresentation() const { return false; }
  virtual void sdeStateSpace(CSdeState& out) const;
  // Dimension of the space the weight-space families (ridge / Hermite windows) live over:
  // the input dimension, except for the convolutional kernel, where it is the patch dimension.
  virtual unsigned int wsDomainDim() const { return getInputDim(); }
  // Draw fresh samples for the next minibatch (no-op unless the diagonal is estimated).
  virtual void advanceDiagSeed() {}
  // return the `signal strength' of the kernel.
  virtual double getVariance() const=0;
  // set the `signal strength' of the kernel.
  virtual void setVariance(double val)=0;
  // Return the white noise component of the kernel.
  virtual double getWhite() const
  {
    return 0.0;
  }
  // Compute an element of the kernel matrix.
  virtual double computeElement(const CMatrix& X1, unsigned int index1,
			 const CMatrix& X2, unsigned int index2) const=0;
  // Compute specified rows and columns of the kernel matrix.
  virtual void compute(CMatrix& K, const CMatrix& X1, const vector<unsigned int> indices1,
			  const CMatrix& X2, const vector<unsigned int> indices2) const
  {
    DIMENSIONMATCH(K.getRows()==indices1.size());
    DIMENSIONMATCH(K.getCols()==indices2.size());
    for(unsigned int i=0; i<indices1.size(); i++)
    {
      for(unsigned int j=0; j<indices2.size(); j++)
      {
	BOUNDCHECK(indices1[i]<X1.getRows());
	BOUNDCHECK(indices2[j]<X2.getRows());
	K.setVal(computeElement(X1, indices1[i], X2, indices2[j]), i, j);
      }
    }
  }
  virtual void compute(CMatrix& K, const CMatrix& X, const vector<unsigned int> indices) const
  {
    DIMENSIONMATCH(K.getRows()==indices.size());
    MATRIXPROPERTIES(K.isSquare());
    double k = 0.0;
    for(unsigned int i=0; i<indices.size(); i++)
    {
      for(unsigned int j=0; j<i; j++)
      {
	BOUNDCHECK(indices[i]<X.getRows());
	BOUNDCHECK(indices[j]<X.getRows());
	k = computeElement(X, indices[i], X, indices[j]);
	K.setVal(k, i, j);
	K.setVal(k, j, i);
      }
      K.setVal(diagComputeElement(X, indices[i]), i, i);
    }
  }
  // Compute the kernel matrix for a data set.
  virtual void compute(CMatrix& K, const CMatrix& X) const
  {
    DIMENSIONMATCH(K.rowsMatch(X));
    MATRIXPROPERTIES(K.isSquare());
    double k = 0.0;
    for(unsigned int i=0; i<K.getRows(); i++)
    {
      for(unsigned int j=0; j<i; j++)
      {
	k = computeElement(X, i, X, j);
	K.setVal(k, i, j);
	K.setVal(k, j, i);
      }
      K.setVal(diagComputeElement(X, i), i, i);
    }	      
    K.setSymmetric(true);
  }
  // Compute portions of the kernel matrix.
  virtual void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
  {
    DIMENSIONMATCH(K.rowsMatch(X));
    DIMENSIONMATCH(K.getCols()==X2.getRows());
    for(unsigned int i=0; i<K.getRows(); i++)
    {
      for(unsigned int j=0; j<K.getCols(); j++)
      {
	K.setVal(computeElement(X, i, X2, j), i, j);
      }
    }	      
  }
  // Compute portions of the kernel matrix.
  virtual void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
  {
    DIMENSIONMATCH(K.rowsMatch(X));
    DIMENSIONMATCH(K.getCols()==1);
    for(unsigned int i=0; i<K.getRows(); i++)
    {
      K.setVal(computeElement(X, i, X2, row), i, 0);
    }
  }
  // CIP-0071: part of one row of compute(K, X), k[j] = K(i, j) for start <= j < end.
  // Entries of k outside the range are untouched, and k[i] is the diagonal element.
  // sqNorms (N x 1) is X.rowNormsSquared, which callers compute once and reuse.
  // The default makes one computeElement call per entry; kernels that are functions of
  // distances or inner products override it with a single matrix-vector product.
  virtual void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                          unsigned int i, unsigned int start, unsigned int end) const;
  // True if the kernel looks values up by row number rather than computing them from the
  // inputs, so that reordering the rows of X changes K by more than a permutation.
  virtual bool usesRowNumbers() const { return false; }
  // Dummy function to allow CTransformable to be used.
  virtual void getGradParams(CMatrix& g) const
  {
    // This is a dummy function
    cerr << "getGradParams should not be used in CKern" << endl;
    exit(1);
  }
  // Compute the gradient of the kernel matrix with respect to parameters given an additional gradient matrix.
  virtual void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const
  {
    DIMENSIONMATCH(g.getRows()==1);
    DIMENSIONMATCH(g.getCols()==nParams);
    DIMENSIONMATCH(X.getRows()==cvGrd.getRows());
    DIMENSIONMATCH(X2.getRows()==cvGrd.getCols());
    for(unsigned int i=0; i<nParams; i++)
      g.setVal(getGradParam(i, X, X2, cvGrd), i);
    if(regularise)
      addPriorGrad(g);
  }
  virtual void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const
  {
    DIMENSIONMATCH(g.getRows()==1);
    DIMENSIONMATCH(g.getCols()==nParams);
    DIMENSIONMATCH(X.rowsMatch(cvGrd));
    DIMENSIONMATCH(cvGrd.isSquare());
    for(unsigned int i=0; i<nParams; i++)
      g.setVal(getGradParam(i, X, cvGrd), i);
    if(regularise)
      addPriorGrad(g); /// don't forget to add prior gradient at the end.
  }
  // CIP-002D follow-up: bulk diagonal ∂/∂θ. Stationary leaves use closed form
  // (K_ii = variance); CCmpndKern / CTensorKern override for composition.
  // regularise applies the prior once (not per data point).
  virtual void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise=true) const;
  // Get gradient of a particular parameter.
  virtual double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const=0;
  virtual double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const=0;
  // Called to indicate the value of X has changed and kernel should do any
  // precomputation it needs to do per value of X.
  virtual void updateX(const CMatrix& X) {}
  // CIP-005B Part 5: attach model-owned stationary scratch (no-op unless stationary/cmpnd).
  virtual void bindStationaryWork(CStationaryWork*) {}

  // Psi statistics under diagonal Gaussian q(X)=N(mu, diag(S)) ([CIP-0017]).
  // mu, S: N x Q; Z: M x Q. Defaults throw NotImplementedError.
  // psi0 = sum_n E[k(x_n,x_n)]; psi1 = E[K_fu] (N x M); psi2 = sum_n E[k(x_n,Z)k(Z,x_n)^T] (M x M).
  virtual double psi0(const CMatrix& mu, const CMatrix& S) const;
  virtual void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  virtual void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  // Gradients of a scalar that depends on (psi0, psi1, psi2).
  // dL_dpsi0: N x 1; dL_dpsi1: N x M; dL_dpsi2: M x M. Outputs gParams (1 x nParams),
  // gZ (M x Q), gMu (N x Q), gS (N x Q). If add, accumulate into existing outputs.
  virtual void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                          const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                          const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                          bool add=false) const;

  // White-noise inducing cross-covariance (CIP-001C Phase 2).
  // Kfu is N×M; defaults throw NotImplementedError.
  virtual void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  virtual void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                            const CMatrix& gKfu) const;
  virtual void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const;
  virtual void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const;
  virtual void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const;

  // Green's / causal-root inducing cross-covariance (CIP-0029). Kfu is N×M; 1-D.
  virtual void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  virtual void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const;
  virtual void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const;
  virtual void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const;
  virtual void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const;

  // Weight-space inducing cross-covariance (CIP-0028). Kfu is N×M; W is M×(d+1).
  // Isotropic windows (low-d oracle). Ridge (shipping): V is M×(d+1) unit directions, a is M×1.
  virtual void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  virtual void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                            const CMatrix& gKfu) const;
  virtual void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const;
  virtual void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const;
  virtual void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const;

  // CIP-003D: fixed Hermite ridge windows. Kfu is N x M with
  //   Kfu[n,m] = sqrt(variance) * c_k * rho^k,  rho = v_m.xhat_n / sqrt(1+|xhat_n|^2),
  //   c_k = (-1)^j (2j-1)!! / sqrt(k!),  j = (k-1)/2  (k odd),
  // derived for this library's MLP kernel
  //   variance * asin(xhat.xhat' / sqrt((1+|xhat|^2)(1+|xhat'|^2))).
  // V is M x (d+1) with unit rows; ks holds the M odd degrees.
  virtual void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                     const std::vector<unsigned int>& ks) const;
  // Prior variance k(x_i,x_i) of the part that K_fu represents. Equals the kernel's own
  // diagonal except for compounds, where noise components (white) are excluded because
  // no window family can express them.
  virtual double wsSignalDiagElement(const CMatrix& X, unsigned int i) const
  {
    return diagComputeElement(X, i);
  }
  // Gradients of <gKfu, Kfu> for the Hermite windows: wsHermiteGradParams fills a
  // 1 x nParams row (overwritten, in kernel-parameter order); wsHermiteGradX fills N x d.
  virtual void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                   const std::vector<unsigned int>& ks,
                                   const CMatrix& gKfu) const;
  virtual void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                              const std::vector<unsigned int>& ks,
                              const CMatrix& gKfu) const;

  virtual void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                   const CMatrix& a, double s) const;
  virtual void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                 const CMatrix& a, double s, const CMatrix& gKfu) const;
  virtual void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                            const CMatrix& a, double s, const CMatrix& gKfu) const;
  virtual void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                            const CMatrix& a, double s, const CMatrix& gKfu) const;
  // Analytic grads w.r.t. unit directions V (M×(d+1)) and offsets a (M×1).
  virtual void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                             const CMatrix& a, double s, const CMatrix& gKfu) const;

  // CIP-0043: true iff this kernel implements the weight-space ridge-window hooks
  // (wsRidge*).  Callers use this instead of testing the kernel name string.
  virtual bool supportsRidgeWindows() const { return false; }
  // True iff the wsHermite* hooks are implemented (a subset of the ridge-capable kernels:
  // not CArcCosineKern).
  virtual bool supportsHermiteWindows() const { return false; }
  // Degree family for Hermite ridge windows (see HermiteDegreeFamily); default ODD.
  virtual HermiteDegreeFamily hermiteDegreeFamily() const { return HERMITE_DEGREES_ODD; }

  virtual bool isUpdateXused() const
  {
    return updateXused;
  }
  virtual void setUpdateXused(bool val) 
  {
    updateXused = val;
  }
  // CIP-003B: add a prior to parameter `index` of this kernel, where for a
  // compound kernel the index runs over the concatenated component parameters
  // (the same indexing as getParam). Plain addPrior refuses on compounds.
  virtual void addPrior(CDist* prior, unsigned int index);
  virtual void addPriorAt(CDist* prior, unsigned int index);
  void syncParamLeavesFromIndexLists() override;
  virtual void collectPriors(unsigned int offset, vector<pair<unsigned int, CDist*> >& out) const;
  // For compound kernels when a new kernel is added.
  // Clone path: caller retains kern. Prefer addKern(unique_ptr) for allocated temporaries.
  virtual unsigned int addKern(const CKern* kern)
  {
    cerr << "You cannot add a kernel to this kernel." << endl;
    return 0;
  }
  // Take-ownership path (CIP-000A / CIP-0064); base refuses — CComponentKern overrides.
  virtual unsigned int addKern(std::unique_ptr<CKern> kern)
  {
    (void)kern;
    cerr << "You cannot add a kernel to this kernel." << endl;
    return 0;
  }
  // Get a particular parameter.
  virtual double getParam(unsigned int) const=0;
  // Test if kernel leads to stationary functions.
  bool isStationary() const
  {
    return stationary;
  }
  void setStationary(bool val)
  {
    stationary = val;
  }
  // Set the parameters from a vector of parameters.
  void setParams(const CMatrix& paramVec)
    {
      for(unsigned int i=0; i<nParams; i++)
	setParam(paramVec.getVal(i), i);
    }
  // Place the parameters in a vector.
  void getParams(CMatrix& paramVec) const
    {
      for(unsigned int i=0; i<nParams; i++)
	paramVec.setVal(getParam(i), i);
    }
  // Return a string representing the kernel type.
  inline string getType() const
  {
      return type;
  }
  // Set a string representing the kernel type.
  inline void setType(const string name)
  {
    type = name;
  }
  string getBaseType() const
  {
    return "kern";
  }
  // Get the long name of the kernel.
  inline string getName() const
    {
      return kernName;
    }
  // Set the long name of the kernel.
  inline void setName(const string name)
    {
      kernName = name;
    }
  // Set the input dimension (also resets activeDims to 0..dim-1).
  inline void setInputDim(unsigned int dim)
    {
      inputDim = dim;
      initDefaultActiveDims();
      setInitParam();
    }
  // Get the input dimension (number of columns this kernel reads).
  inline unsigned getInputDim() const
    {
      return inputDim;
    }
  // Columns of a possibly wider X that this kernel reads (GPy active_dims).
  // Size always equals getInputDim(). Default is 0..inputDim-1.
  void setActiveDims(const vector<unsigned int>& dims);
  const vector<unsigned int>& getActiveDims() const { return activeDims; }
  bool isDefaultActiveDims() const;
  // Streams add an optional trailing "activeDims=" line for non-default column
  // selections (ICM/LCM layouts); readKernFromStream restores it. Older readers
  // never see the line for kernels that read every column.
  void toStream(ostream& out) const override;
  // Squared Euclidean distance on activeDims only. Falls back to dist2Row
  // when activeDims is the default and both matrices have inputDim columns.
  double dist2Active(const CMatrix& X1, unsigned int i1,
                     const CMatrix& X2, unsigned int i2) const;
  // Cast a stored double index (CIP-000D): llround + near-integer + range.
  static unsigned int indexFromDouble(double x, unsigned int outputDim);
  // How many kernel parameters are there?
  inline unsigned int getNumParams() const
  {
    return nParams;
  }
  // CIP-005B Phase 3: one leaf per named parameter + contiguous paramBlock.
  void initParamBlockLeaves();
  void rebuildParamTree();
  void resolveParamTreePath(const string& path, unsigned int& leafIndex, unsigned int& local) const;
  void syncParamBlockEntry(unsigned int paramNo, double val);
  // Assign a name to the kernel parameters.
  void setParamName(const string name, unsigned int index)
    {
      BOUNDCHECK(index<nParams);
      if(paramNames.size() == index)
	paramNames.push_back(name);
      else 
	{
	  if(paramNames.size()<index)
	    paramNames.resize(index+1, "no name");
	  paramNames[index] = name;
	}
    }
  // Get the name of a kernel parameter.
  virtual string getParamName(unsigned int index) const
    {
      BOUNDCHECK(index<paramNames.size());
      return paramNames[index];
    }
  // CIP-003B: name of the quantity a prior or sample actually refers to. Paths
  // such as rbf.lengthscale are GPy units converted from the native inverse
  // width; priors and samples live on the native value, so they are named
  // rbf.inv_lengthscale. Other parameters use their path name.
  virtual string getSampleParamName(unsigned int index) const;
  // CIP-003B: c > 0 if parameter `index` is an inverse width whose GPy view is
  // the lengthscale x^(-c) (RBF family 1/2, exponential 1); 0 otherwise.
  virtual double lengthscalePower(unsigned int index) const;
  // The kernel that a parameter belongs to; index becomes its index there. Kernels
  // that wrap others and copy their parameter names override this, so that paths
  // convert in the units of the wrapped kernel.
  virtual const CKern& paramOwner(unsigned int& index) const { return *this; }
  // CIP-0070: the value a path reports is pathScale(index) times the stored one
  // (pi/2 for the MLP variance, 1 otherwise). Not used with lengthscalePower.
  virtual double pathScale(unsigned int index) const;
  // CIP-0069: the value a path reports for parameter `index`, and the derivative
  // of the stored value with respect to it, which takes a gradient to path units.
  double pathValue(unsigned int index) const;
  double pathGradFactor(unsigned int index) const;
  // CIP-003B: attach a prior to parameter `index`, stated in the units of the
  // path it was named by. A path ending in `lengthscale` on an inverse-width
  // parameter wraps the prior in CPowerViewDist so it is stated on the
  // lengthscale; any other path attaches to the stored value. Returns the
  // distribution actually attached (the wrapper if one was made). The caller
  // keeps ownership of the returned object for as long as the kernel lives.
  CDist* addPriorInPathUnits(CDist* prior, unsigned int index, const string& path);

  // GPy-aligned path façade (CIP-0014 / REQ-0008). Indexed setParam remains
  // native storage; these methods use GPy names/units at the boundary.
  virtual vector<string> paramPaths() const;
  virtual unsigned int paramIndex(const string& path) const;
  virtual double getByPath(const string& path) const;
  virtual void setByPath(const string& path, double val);
  virtual void constrainPositive(const string& path);
  virtual void constrainZeroOne(const string& path);
  virtual void constrainBounded(const string& path, double lower, double upper);
  virtual void constrainNone(const string& path);
  // GPy default component name for this kernel type (e.g. Mat32, rbf).
  virtual string gpyComponentName() const;

  // Write out the kernel parameters to a stream.
  virtual void writeParamsToStream(ostream& out) const;
  // Written after the type, for kernels whose stored form has changed (CIP-0070).
  virtual void writeFormToStream(ostream&) const {}
  // Read in the kernel parameters from a stream.
  virtual void readParamsFromStream(istream& in);
  // Get the gradients of the parameters associated with the priors.
  void getGradPrior(CMatrix& g) const;
  // Get the log probabilities associated with the priors.
  void getPriorLogProb(CMatrix& L) const;
  // Structured description for display / façades (CIP-001E).
  virtual ModelDescription describe() const;
  // Display the kernel on an ostream.
  virtual ostream& display(ostream& os) const;
  
#ifdef _NDLMATLAB
  // Create a kernel from an mxArray* object
  CKern(mxArray* kern){}
  // returns an mxArray of the kern for use with matlab.
  virtual mxArray* toMxArray() const;
  virtual void fromMxArray(const mxArray* matlabArray);
  // Adds parameters to the mxArray.
  virtual void addParamToMxArray(mxArray* matlabArray) const;
  // Gets the parameters from the mxArray.
  virtual void extractParamFromMxArray(const mxArray* matlabArray);
#endif /* _NDLMATLAB*/
  // Get the gradient of the transformed parameters.
  void getGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getDiagGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  // specify tests for equality between kernels.
  bool equals(const CKern& kern, double tol=ndlutil::MATCHTOL) const;

 protected:
  unsigned int nParams;
  string kernName;
  string type;
  vector<string> paramNames;
  void initDefaultActiveDims();
  vector<unsigned int> activeDims;
 private:
  bool updateXused;
  unsigned int inputDim;
  bool stationary;
};

// CIP-005B Phase 2: opt-in adapter documenting kernels that implement only the
// element-wise APIs (computeElement, getGradParam, per-point getGradX). CKern
// already supplies default whole-matrix methods by looping those calls; derive
// here to mark that contract (out-of-tree and long-tail in-tree kernels).
class CElementwiseKern : public CKern {
 protected:
  CElementwiseKern() : CKern() {}
  CElementwiseKern(unsigned int inDim) : CKern(inDim) {}
  CElementwiseKern(const CMatrix& X) : CKern(X) {}
};

// CArdKern is the base class for any kernel that uses multiple input parameters.
class CArdKern : public CKern {
 public:
  CArdKern() : CKern() {}
  CArdKern(const CMatrix& X) : CKern(X) {}
  CArdKern(unsigned int inDim) : CKern(inDim) {}
  CArdKern(const CKern& kern) : CKern(kern) {}
#ifdef _NDLMATLAB
  virtual void addParamToMxArray(mxArray* matlabArray) const;
  // Gets the parameters from the mxArray.
  virtual void extractParamFromMxArray(const mxArray* matlabArray);
  // returns sum(sum(cvGrd.*dK/dparam)) 
#endif
 protected: 
  // Give each input scale its default transform; firstScale is the parameter
  // number of the first one. Safe to call again: a scale that has a transform
  // keeps it, because a compound may share the pointer.
  void initScaleTransforms(unsigned int firstScale);
  CMatrix scales;
};

// CIP-0013 P4: GPy Stationary-shaped base. Owns bulk compute via distances + K_of_r.
// Concrete isotropic kernels reparent here and supply radial maps only.
class CStationaryKern : public CKern {
 public:
  CStationaryKern()
    : CKern(), m_boundWs(0), m_wsEpoch(0)
  { setStationary(true); }
  CStationaryKern(const CMatrix& X)
    : CKern(X), m_boundWs(0), m_wsEpoch(0)
  { setStationary(true); }
  CStationaryKern(unsigned int inDim)
    : CKern(inDim), m_boundWs(0), m_wsEpoch(0)
  { setStationary(true); }
  CStationaryKern(const CKern& kern)
    : CKern(kern), m_boundWs(0), m_wsEpoch(0)
  { setStationary(true); }
  virtual ~CStationaryKern() {}
  bool isBulkNative() const override { return true; }

  // Multiplier turning unscaled Euclidean distance into GPy-style scaled r
  // (RBF: sqrt(inverseWidth)).
  virtual double scaleFactor() const = 0;
  // k(r) with r already lengthscale-scaled (GPy K_of_r).
  virtual double K_of_r(double r) const = 0;

  // CIP-001C Phase 3: Bochner spectral density S(||ω||). Default throws.
  virtual double spectralDensity(double rho) const;
  // Lengthscale for spectral formulas. Default 1/scaleFactor(); Matérn overrides to lengthScale.
  virtual double spectralLengthScale() const;
  // Hankel / cosine path for white-noise cross-cov (N×M Kfu).
  void wnCrossComputeHankel(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  // Default wnCross* for stationary: Hankel (+ FD grads). RBF keeps closed-form overrides.
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                    const CMatrix& gKfu) const;
  void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;

  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  // CIP-0013 P5: fill the symmetric (X,X) workspace (GPLVM still calls this
  // after element-wise K). Parameter changes bump the epoch so a stale
  // workspace cannot survive into the next evaluation. Validity is also
  // bound to the X / X2 addresses used when filling (PITC block grads must
  // not reuse an Xu-sized workspace).
  void updateX(const CMatrix& X);
  void invalidateWorkspace();
  void bindStationaryWork(CStationaryWork* w) override { m_boundWs = w; }

 protected:
  bool hasSymWorkspace(const CMatrix& X) const;
  bool hasRectWorkspace(const CMatrix& X, const CMatrix& X2) const;
  double symR2(unsigned int i, unsigned int j) const { return work().r2Sym.getVal(i, j); }
  double symK(unsigned int i, unsigned int j) const { return work().kSym.getVal(i, j); }
  double rectR2(unsigned int i, unsigned int j) const { return work().r2Rect.getVal(i, j); }
  double rectK(unsigned int i, unsigned int j) const { return work().kRect.getVal(i, j); }
  const double* symR2Vals() const { return work().r2Sym.getVals(); }
  const double* symKVals() const { return work().kSym.getVals(); }
  const double* rectR2Vals() const { return work().r2Rect.getVals(); }
  const double* rectKVals() const { return work().kRect.getVals(); }

  // CoE 2026-11-22: map unscaled r² buffer → K (column-major, n entries).
  // Default: K_of_r(scaleFactor()*sqrt(r2)); RBF overrides (no sqrt, fused exp).
  virtual void mapR2ToK(double* Kvals, const double* r2vals, unsigned int n) const;

 private:
  void fillSymWorkspace(const CMatrix& X) const;
  void fillRectWorkspace(const CMatrix& X, const CMatrix& X2) const;
  CStationaryWork& work() const;

  CStationaryWork* m_boundWs;
  unsigned int m_wsEpoch;
};

// Component kernel (such as cmpnd or tensor)
class CComponentKern : public CKern 
{
 public:
  bool usesRowNumbers() const override {
    for(size_t i = 0; i < components.size(); i++)
      if(components[i]->usesRowNumbers())
        return true;
    return false;
  }
  CComponentKern() : CKern() {}
  CComponentKern(unsigned int inDim) : CKern(inDim) {}
  CComponentKern(const CMatrix& X) : CKern(X) {}
  // Borrowed transforms point into children; unlink before ~CTransformable deletes.
  virtual ~CComponentKern()
  {
    unlinkTransforms();
  }
  // Components are unique_ptr-owned; shallow copy would share ownership incorrectly.
  CComponentKern(const CComponentKern&) = delete;
  CComponentKern& operator=(const CComponentKern&) = delete;
  // Clone the argument into an owned component (caller retains kern).
  virtual unsigned int addKern(const CKern* kern)
  {
    return addKern(std::unique_ptr<CKern>(kern->clone()));
  }
  // Take ownership of kern (no clone). Prefer for factories that allocate.
  virtual unsigned int addKern(std::unique_ptr<CKern> kern)
  {
    unsigned int oldNParams = nParams;
    nParams+=kern->getNumParams();
    for(size_t i=0; i<kern->getNumTransforms(); i++)
      addTransform(kern->getTransform(i), kern->getTransformIndex(i)+oldNParams);
    setStationary(isStationary() && kern->isStationary());
    components.push_back(std::move(kern));
    // CIP-005B Phase 3: compound owns a flat paramBlock covering all children.
    initParamBlockLeaves();
    return static_cast<unsigned int>(components.size()-1);
  }
  virtual void setParam(double val, unsigned int paramNo)
  {
    unsigned int start = 0;
    unsigned int end = 0;
    for(size_t i=0; i<components.size(); i++)
    {
      end = start+components[i]->getNumParams()-1;
      if(paramNo <= end)
      {
	components[i]->setParam(val, paramNo-start);
	syncParamBlockEntry(paramNo, val);
	return;
      }      
      start = end + 1;
    }
  }
  // Parameters are kernel parameters
  virtual double getParam(unsigned int paramNo) const
  {
    unsigned int start = 0;
    unsigned int end = 0;
    for(size_t i=0; i<components.size(); i++)
    {
      end = start+components[i]->getNumParams()-1;
      if(paramNo <= end)
	return components[i]->getParam(paramNo-start);
      start = end + 1;
    }
    return -1;
  }
  virtual string getParamName(unsigned int paramNo) const;
  virtual string getSampleParamName(unsigned int paramNo) const;
  virtual double lengthscalePower(unsigned int paramNo) const;
  virtual double pathScale(unsigned int paramNo) const;
  virtual vector<string> paramPaths() const;
  virtual unsigned int paramIndex(const string& path) const;
  virtual double getByPath(const string& path) const;
  virtual void setByPath(const string& path, double val);
  virtual void constrainPositive(const string& path);
  virtual void constrainZeroOne(const string& path);
  virtual void constrainBounded(const string& path, double lower, double upper);
  virtual void constrainNone(const string& path);
  // Rebuild parent transform list from children (shared pointers, no delete).
  void syncTransformsFromComponents();
  string componentPathLabel(unsigned int componentIndex) const;
  unsigned int findComponent(const string& comp) const;
  void splitComponentPath(const string& path, unsigned int& componentIndex, string& leaf) const;
  virtual void updateX(const CMatrix& X)
  {
    for(size_t i=0; i<components.size(); i++)
      components[i]->updateX(X);
  }
  void bindStationaryWork(CStationaryWork* w) override
  {
    for(size_t i=0; i<components.size(); i++)
      components[i]->bindStationaryWork(w);
  }
  virtual void addPrior(CDist* prior, unsigned int index) 
  {
    throw ndlexceptions::Error("Error cannot add priors to component kernels directly, please add to the components.");
  }
  virtual void addPriorAt(CDist* prior, unsigned int index)
  {
    unsigned int start = 0;
    for(size_t i=0; i<components.size(); i++)
    {
      const unsigned int n = components[i]->getNumParams();
      if(index < start+n)
      {
        components[i]->addPriorAt(prior, index-start);
        if(paramLeavesCoverBlock())
          syncParamLeavesFromIndexLists();
        return;
      }
      start += n;
    }
    throw ndlexceptions::Error("addPriorAt: parameter index out of range.");
  }
  void collectPriors(unsigned int offset, vector<pair<unsigned int, CDist*> >& out) const override;
  // Priors live on the components.
  void addPriorGrad(CMatrix& g) const override;

  // CIP-003B: priors live on the components; map the compound index.
  virtual bool paramHasPrior(unsigned int paramNo) const
  {
    unsigned int start = 0;
    for(size_t i=0; i<components.size(); i++)
    {
      const unsigned int n = components[i]->getNumParams();
      if(paramNo < start+n)
        return components[i]->paramHasPrior(paramNo-start);
      start += n;
    }
    return false;
  }

  virtual double priorLogProb() const
  {
    double L = 0.0;
    for(unsigned int i=0; i<components.size(); i++)
    {
      L+=components[i]->priorLogProb();
    }
    return L;
  }
  
  virtual void readParamsFromStream(istream& in); 
  virtual void writeParamsToStream(ostream& out) const;
  virtual unsigned int getNumKerns() const
  {
    return components.size();
  }
  // Read-only access to a component (CIP-0016 export walks the kernel tree).
  const CKern* getComponent(unsigned int i) const
  {
    return components.at(i).get();
  }

  
  
#ifdef _NDLMATLAB
  // sets the parameters in the mxArray.
  virtual void addParamToMxArray(mxArray* matlabArray) const;
  // Gets the parameters from the mxArray.
  virtual void extractParamFromMxArray(const mxArray* matlabArray); 
#endif
 protected:
  // Heterogeneous owned components (CIP-000A).
  vector<std::unique_ptr<CKern> > components;
  
};
// Compound Kernel --- This kernel combines other kernels additively together.
class CCmpndKern: public CComponentKern {
 public:
  CCmpndKern();
  CCmpndKern(unsigned int inDim);
  CCmpndKern(const CMatrix& X);
  ~CCmpndKern() = default;
  CCmpndKern(const CCmpndKern&);
  CCmpndKern* clone() const
  {
    return new CCmpndKern(*this);
  }
  //CCmpndKern(vector<CKern*> kernels);

  // CIP-004B: block-diagonal SDE stack when every component has an SDE form.
  bool hasSdeRepresentation() const;
  void sdeStateSpace(CSdeState& out) const;
  
  double getVariance() const;
  void setVariance(double val)
  {
    double totalVariance = getVariance();
    double factor = val/totalVariance;
    for(size_t i=0; i<components.size(); i++)
    {
      double newVariance = components[i]->getVariance()*factor;
      components[i]->setVariance(newVariance);
    }  
  }
  double getWhite() const;
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index1) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
		 const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise=true) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                    const CMatrix& gKfu) const;
  void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu) const;
  void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  bool supportsRidgeWindows() const;
  bool supportsHermiteWindows() const;
  HermiteDegreeFamily hermiteDegreeFamily() const;
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const;
  double wsSignalDiagElement(const CMatrix& X, unsigned int i) const;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;
private:
  void _init();
};

// Tensor Kernel --- This kernel combines other multiplicitavely together.
class CTensorKern: public CComponentKern {
 public:
  CTensorKern();
  CTensorKern(unsigned int inDim);
  CTensorKern(const CMatrix& X);
  ~CTensorKern() = default;
  CTensorKern(const CTensorKern&);
  CTensorKern* clone() const
  {
    return new CTensorKern(*this);
  }
  CTensorKern(const CTensorKern&, unsigned int i);
  //CTensorKern(vector<CKern*> kernels);

  // CIP-004B: Kronecker-product SDE composition (GPy Prod.sde).
  bool hasSdeRepresentation() const;
  void sdeStateSpace(CSdeState& out) const;
  
  double getVariance() const;
  void setVariance(double val)
  {
    double totalVariance = getVariance();
    double factor = val/totalVariance;
    for(size_t i=0; i<components.size(); i++)
    {
      double newVariance = components[i]->getVariance()*factor;
      components[i]->setVariance(newVariance);
    } 
  }
  double getWhite() const;
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index1) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double computeElement(const CMatrix& X1, unsigned int index1, const CMatrix& X2, unsigned int index2) const;
/*   void compute(CMatrix& K, const CMatrix& X) const; */
/*   void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const; */
/*   void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const; */
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  unsigned int addKern(const CKern* kern);
  unsigned int addKern(std::unique_ptr<CKern> kern);
private:
  void _init();
};

// White Noise Kernel.
class CWhiteKern: public CKern {
 public:
  CWhiteKern();
  CWhiteKern(unsigned int inDim);
  CWhiteKern(const CMatrix& X);
  ~CWhiteKern();
  CWhiteKern(const CWhiteKern&);
  CWhiteKern* clone() const
  {
    return new CWhiteKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                    const CMatrix& gKfu) const;
  void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu) const;
  void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
};
// Whitefixed Noise Kernel.
class CWhitefixedKern: public CKern {
 public:
  CWhitefixedKern();
  CWhitefixedKern(unsigned int inDim);
  CWhitefixedKern(const CMatrix& X);
  ~CWhitefixedKern();
  CWhitefixedKern(const CWhitefixedKern&);
  CWhitefixedKern* clone() const
  {
    return new CWhitefixedKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
  ostream& display(ostream& os) const;


 private:
  void _init();
  double variance;
};

// Bias Kernel.
class CBiasKern: public CKern {
 public:
  CBiasKern();
  CBiasKern(unsigned int inDim);
  CBiasKern(const CMatrix& X);
  ~CBiasKern();
  CBiasKern(const CBiasKern&);
  CBiasKern* clone() const
  {
    return new CBiasKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1,
		 const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;

 private:
  void _init();
  double variance;

};

// RBF Kernel, also known as the Gaussian or squared exponential kernel.
class CRbfKern: public CStationaryKern {
 public:
  CRbfKern();
  CRbfKern(unsigned int inDim);
  CRbfKern(const CMatrix& X);
  ~CRbfKern();
  CRbfKern(const CRbfKern&);
  CRbfKern* clone() const
  {
    return new CRbfKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  void setInverseWidth(double val)
  {
    inverseWidth = val;
    invalidateWorkspace();
  }
  double getInverseWidth() const
  {
    return inverseWidth;
  }
  void setLengthScale(double val)
  {
    inverseWidth = 1/(val*val);
    invalidateWorkspace();
  }
  double getLengthScale() const
  {
    return 1/sqrt(inverseWidth);
  }
  double scaleFactor() const { return sqrt(inverseWidth); }
  double K_of_r(double r) const { return variance * exp(-0.5 * r * r); }
  void mapR2ToK(double* Kvals, const double* r2vals, unsigned int n) const;
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;
  double spectralDensity(double rho) const;
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                    const CMatrix& gKfu) const;
  void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
  double inverseWidth;

};

// Exponentiated quadratic (GPy ExpQuad): same maths as CRbfKern, lengthscale-first
// GPy surface (CIP-0024 / REQ-0012). Storage remains inverseWidth via the RBF engine.
class CEqKern: public CRbfKern {
 public:
  CEqKern();
  CEqKern(unsigned int inDim);
  CEqKern(const CMatrix& X);
  CEqKern(const CEqKern& kern);
  ~CEqKern();
  CEqKern* clone() const
  {
    return new CEqKern(*this);
  }
  string gpyComponentName() const;

 private:
  void _markEq();
};

// Exponential Kernel, written by Karel Lebeda with no guarantees whatsoever...
class CExpKern: public CStationaryKern {
 public:
  CExpKern();
  CExpKern(unsigned int inDim);
  CExpKern(const CMatrix& X);
  ~CExpKern();
  CExpKern(const CExpKern&);
  CExpKern* clone() const
  {
    return new CExpKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  void setInverseWidth(double val)
  {
    inverseWidth = val;
    invalidateWorkspace();
  }
  double getInverseWidth() const
  {
    return inverseWidth;
  }
  void setLengthScale(double val)
  {
    inverseWidth = 1/(val*val);
    invalidateWorkspace();
  }
  double getLengthScale() const
  {
    return 1/sqrt(inverseWidth);
  }
  double scaleFactor() const { return inverseWidth; }
  double K_of_r(double r) const { return variance * exp(-r); }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double spectralDensity(double rho) const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
  double inverseWidth;

};

// Rational Quadratic Kernel
class CRatQuadKern: public CStationaryKern {
 public:
  CRatQuadKern();
  CRatQuadKern(unsigned int inDim);
  CRatQuadKern(const CMatrix& X);
  ~CRatQuadKern();
  CRatQuadKern(const CRatQuadKern&);
  CRatQuadKern* clone() const
  {
    return new CRatQuadKern(*this);
  }
  void readParamsFromStream(istream& in);
#ifdef _NDLMATLAB
  void addParamToMxArray(mxArray* matlabArray) const;
  void extractParamFromMxArray(const mxArray* matlabArray);
#endif
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return 1.0 / lengthScale; }
  double K_of_r(double r) const
  {
    return variance * pow(1.0 + 0.5 * r * r, -alpha);
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  
 protected:
  void writeFormToStream(ostream& out) const override;
 private:
  void _init();
  double variance;
  double alpha;
  double lengthScale;
  
};

// Matern kernel with dof=3/2.
class CMatern32Kern: public CStationaryKern {
 public:
  CMatern32Kern();
  CMatern32Kern(unsigned int inDim);
  CMatern32Kern(const CMatrix& X);
  ~CMatern32Kern();
  CMatern32Kern(const CMatern32Kern&);
  CMatern32Kern* clone() const
  {
    return new CMatern32Kern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return sqrt(3.0) / lengthScale; }
  double K_of_r(double r) const { return variance * (1.0 + r) * exp(-r); }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double spectralDensity(double rho) const;
  double spectralLengthScale() const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  
 private:
  void _init();
  double variance;
  double lengthScale;
  
};

// Matern kernel with dof=5/2.
class CMatern52Kern: public CStationaryKern {
 public:
  CMatern52Kern();
  CMatern52Kern(unsigned int inDim);
  CMatern52Kern(const CMatrix& X);
  ~CMatern52Kern();
  CMatern52Kern(const CMatern52Kern&);
  CMatern52Kern* clone() const
  {
    return new CMatern52Kern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return sqrt(5.0) / lengthScale; }
  double K_of_r(double r) const
  {
    return variance * (1.0 + r + r * r / 3.0) * exp(-r);
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double spectralDensity(double rho) const;
  double spectralLengthScale() const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  
 private:
  void _init();
  double variance;
  double lengthScale;
  
};

// Linear Kernel, also known as the inner product kernel.
class CLinKern: public CKern {
 public:
  CLinKern();
  CLinKern(unsigned int inDim);
  CLinKern(const CMatrix& X);
  ~CLinKern();
  CLinKern(const CLinKern&);
  CLinKern* clone() const
  {
    return new CLinKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise=true) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;

 private:
  void _init();
  double variance;
};

// MLP Kernel or arcsin kernel. Based on a multi-layer perceptron with infinite hidden nodes. See Williams (1996) "Computing with Infinite Networks" in NIPS 9.
class CMlpKern: public CKern {
 public:
  CMlpKern();
  CMlpKern(unsigned int inDim);
  CMlpKern(const CMatrix& X);
  ~CMlpKern();
  CMlpKern(const CMlpKern&);
  CMlpKern* clone() const
  {
    return new CMlpKern(*this);
  }
  bool isBulkNative() const override { return true; }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  bool supportsRidgeWindows() const { return true; }
  bool supportsHermiteWindows() const { return true; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  // CIP-002D follow-up: gemm inner products + element-wise asin map.
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

  // CIP-0028: isotropic (oracle) and ridge erf weight-space features.
  void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu) const;
  void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;

 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
  mutable CMatrix innerProdi;
  mutable CMatrix innerProdj;
};

// Arc-cosine kernel (Cho & Saul). Order 0 ≈ Williams MLP at infinite weight/bias variance
// (CIP-0028); order 1 is the ReLU / ridge form. Inputs are augmented as x̃=(x,1).
class CArcCosineKern: public CKern {
 public:
  CArcCosineKern();
  CArcCosineKern(unsigned int inDim);
  CArcCosineKern(const CMatrix& X);
  ~CArcCosineKern();
  CArcCosineKern(const CArcCosineKern&);
  CArcCosineKern* clone() const
  {
    return new CArcCosineKern(*this);
  }
  double getVariance() const;
  void setVariance(double val) { variance = val; }
  void setOrder(unsigned int ord);
  unsigned int getOrder() const { return order; }
  bool supportsRidgeWindows() const { return true; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

  // CIP-0028 Phase 2: weight-space (order 0 = no √p; order 1 = smoothed ReLU).
  void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu) const;
  void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;

  // CIP-0028 Phase 2 revised: ridge windows (order 0 erf; order 1 soft-ReLU).
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
  unsigned int order; // 0 or 1
};

// Polynomial Kernel, not generally recommended as it `extreme behaviour' outside the region where the argument's absolute value is less than 1.
class CPolyKern: public CKern {
 public:
  CPolyKern();
  CPolyKern(unsigned int inDim);
  CPolyKern(const CMatrix& X);
  ~CPolyKern();
  CPolyKern(const CPolyKern&);
  CPolyKern* clone() const
  {
    return new CPolyKern(*this);
  }
  void setDegree(double val)
  {
    degree = val;
  }
  double getDegree() const
  {
    return degree;
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                  unsigned int i, unsigned int start, unsigned int end) const override;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
#ifdef _NDLMATLAB
  void addParamToMxArray(mxArray* matlabArray) const;
  void extractParamFromMxArray(const mxArray* matlabArray);
#endif
 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
  double degree;
  mutable CMatrix innerProdi;
};

// Linear ARD Kernel --- automatic relevance determination version of the linear kernel.
class CLinardKern: public CArdKern {
 public:
  CLinardKern();
  CLinardKern(unsigned int inDim);
  CLinardKern(const CMatrix& X);
  ~CLinardKern();
  CLinardKern(const CLinardKern&);
  CLinardKern* clone() const
  {
    return new CLinardKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise = true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise = true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  
  
 private:
  void _init();
  double variance;
};

// RBF ARD Kernel --- automatic relevance determination of the RBF kernel.
class CRbfardKern: public CArdKern {
 public:
  CRbfardKern();
  CRbfardKern(unsigned int inDim);
  CRbfardKern(const CMatrix& X);
  ~CRbfardKern();
  CRbfardKern(const CRbfardKern&);
  CRbfardKern* clone() const
  {
    return new CRbfardKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  double psi0(const CMatrix& mu, const CMatrix& S) const;
  void psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const;
  void getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                  const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                  const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                  bool add=false) const;
  void wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                    const CMatrix& gKfu) const;
  void wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;
  void wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
               const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
  double inverseWidth;
  mutable CMatrix gscales;
};

// MLP ARD Kernel --- automatic relevance determination version of the MLP kernel.
class CMlpardKern: public CArdKern {
 public:
  CMlpardKern();
  CMlpardKern(unsigned int inDim);
  CMlpardKern(const CMatrix& X);
  ~CMlpardKern();
  CMlpardKern(const CMlpardKern&);
  CMlpardKern* clone() const
  {
    return new CMlpardKern(*this);
  }
  bool isBulkNative() const override { return true; }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  bool supportsRidgeWindows() const { return true; }
  bool supportsHermiteWindows() const { return true; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

  // CIP-0028 Phase 1b: isotropic oracle + ridge via whitened x̂ (diagonal Σ).
  void wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const;
  void wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu) const;
  void wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
               const CMatrix& gKfu) const;
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;

 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
  mutable CMatrix innerProdi;
  mutable CMatrix innerProdj;
  mutable CMatrix gscales;
};

// ReLU kernel (CIP-0043): the ReLU counterpart of the MLP kernel above.  For weights
// w ~ N(0, diag(weightVariance I, biasVariance)) and x~ = (x, 1),
//   k(x,x') = E[max(0,w.x~) max(0,w.x~')]
//           = variance/(2 pi) sqrt(a a') (sin t + (pi - t) cos t),
// with a = weightVariance |x|^2 + biasVariance and cos t = (weightVariance x.x' + biasVariance)/sqrt(a a').
// Unlike the MLP kernel there is no `+1' in the denominator, so the kernel is positively
// homogeneous.  NOTE: k is unchanged under (weightVariance, biasVariance) -> c (weightVariance,
// biasVariance) with variance -> variance / c, so the three parameters have one flat direction.
// Parameter order matches CMlpKern: weightVariance, biasVariance, variance.
class CReluKern: public CKern {
 public:
  CReluKern();
  CReluKern(unsigned int inDim);
  CReluKern(const CMatrix& X);
  ~CReluKern();
  CReluKern(const CReluKern&);
  CReluKern* clone() const
  {
    return new CReluKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  // gemm inner products + element-wise map.
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

  HermiteDegreeFamily hermiteDegreeFamily() const { return HERMITE_DEGREES_RELU; }
  // CIP-0043 Phase 2b: fixed Hermite ridge windows. K_fu = sqrt(variance) C_k t^k |x_hat|^(1-k),
  // t = v . x_hat, for k = 0, 1 and even k; odd k >= 3 raise (the feature vanishes identically).
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  // CIP-0043 Phase 2: ridge windows in prior-whitened weight space (general Sigma).
  bool supportsRidgeWindows() const { return true; }
  bool supportsHermiteWindows() const { return true; }
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;
 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
};

// ReLU ARD kernel (CIP-0043): per-dimension input scales as in CMlpardKern, so that
// <x,x'> -> sum_q inputScale_q x_q x'_q.  Parameters: weightVariance, biasVariance, variance,
// inputScale_0 .. inputScale_{d-1}.
class CReluardKern: public CArdKern {
 public:
  CReluardKern();
  CReluardKern(unsigned int inDim);
  CReluardKern(const CMatrix& X);
  ~CReluardKern();
  CReluardKern(const CReluardKern&);
  CReluardKern* clone() const
  {
    return new CReluardKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  void inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuf, const CMatrix* KufCached = 0) const;
  void inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                     const CMatrix& gKuu, const CMatrix& gKuf,
                     const CMatrix* KuuCached = 0,
                     const CMatrix* KufCached = 0) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

  HermiteDegreeFamily hermiteDegreeFamily() const { return HERMITE_DEGREES_RELU; }
  // CIP-0043 Phase 2b: fixed Hermite ridge windows. K_fu = sqrt(variance) C_k t^k |x_hat|^(1-k),
  // t = v . x_hat, for k = 0, 1 and even k; odd k >= 3 raise (the feature vanishes identically).
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const;
  // CIP-0043 Phase 2: ridge windows in prior-whitened weight space (general Sigma).
  bool supportsRidgeWindows() const { return true; }
  bool supportsHermiteWindows() const { return true; }
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const;
 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
};

// Polynomial ARD Kernel --- automatic relevance determination version of the polynomial kernel.
class CPolyardKern: public CArdKern {
 public:
  CPolyardKern();
  CPolyardKern(unsigned int inDim);
  CPolyardKern(const CMatrix& X);
  ~CPolyardKern();
  CPolyardKern(const CPolyardKern&);
  CPolyardKern* clone() const
  {
    return new CPolyardKern(*this);
  }
  void setDegree(double val)
  {
    degree = val;
  }
  double getDegree() const
  {
    return degree;
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
  
  
 private:
  void _init();
  double weightVariance;
  double biasVariance;
  double variance;
  double degree;
  mutable CMatrix innerProdi;
  mutable CMatrix innerProdj;
  mutable CMatrix gscales;
};

// Matern 3/2 ARD Kernel --- automatic relevance determination version of the Matern dof=3/2 kernel.
class CMatern32ardKern: public CArdKern {
 public:
  CMatern32ardKern();
  CMatern32ardKern(unsigned int inDim);
  CMatern32ardKern(const CMatrix& X);
  ~CMatern32ardKern();
  CMatern32ardKern(const CMatern32ardKern&);
  CMatern32ardKern* clone() const
  {
    return new CMatern32ardKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  
  
 private:
  void _init();
  double variance;
  double lengthScale;
  mutable CMatrix gscales;
};

// Matern 5/2 ARD Kernel --- automatic relevance determination version of the Matern dof=5/2 kernel.
class CMatern52ardKern: public CArdKern {
 public:
  CMatern52ardKern();
  CMatern52ardKern(unsigned int inDim);
  CMatern52ardKern(const CMatrix& X);
  ~CMatern52ardKern();
  CMatern52ardKern(const CMatern52ardKern&);
  CMatern52ardKern* clone() const
  {
    return new CMatern52ardKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  
  
 private:
  void _init();
  double variance;
  double lengthScale;
  mutable CMatrix gscales;
};

// Rational Quadratic ARD Kernel --- automatic relevance determination version of the rational quadratic kernel.
class CRatQuadardKern: public CArdKern {
 public:
  CRatQuadardKern();
  CRatQuadardKern(unsigned int inDim);
  CRatQuadardKern(const CMatrix& X);
  ~CRatQuadardKern();
  CRatQuadardKern(const CRatQuadardKern&);
  CRatQuadardKern* clone() const
  {
    return new CRatQuadardKern(*this);
  }
  void readParamsFromStream(istream& in);
#ifdef _NDLMATLAB
  void addParamToMxArray(mxArray* matlabArray) const;
  void extractParamFromMxArray(const mxArray* matlabArray);
#endif
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addGrad=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  
  
 protected:
  void writeFormToStream(ostream& out) const override;
 private:
  void _init();
  double variance;
  double alpha;
  double lengthScale;
  mutable CMatrix gscales;
};

// Standard Periodic Kernel --- GPy-aligned StdPeriodic kernel (isotropic period/lengthScale, CIP-000C v1).
class CStdPeriodicKern: public CKern {
 public:
  CStdPeriodicKern();
  CStdPeriodicKern(unsigned int inDim);
  CStdPeriodicKern(const CMatrix& X);
  ~CStdPeriodicKern();
  CStdPeriodicKern(const CStdPeriodicKern&);
  CStdPeriodicKern* clone() const
  {
    return new CStdPeriodicKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

 private:
  void _init();
  double variance;
  double lengthScale;
  double period;
};

// Cosine Kernel --- GPy-aligned stationary Cosine kernel: k(r)=variance*cos(r).
class CCosineKern: public CStationaryKern {
 public:
  CCosineKern();
  CCosineKern(unsigned int inDim);
  CCosineKern(const CMatrix& X);
  ~CCosineKern();
  CCosineKern(const CCosineKern&);
  CCosineKern* clone() const
  {
    return new CCosineKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return 1.0 / lengthScale; }
  double K_of_r(double r) const { return variance * cos(r); }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

 private:
  void _init();
  double variance;
  double lengthScale;
};

// Sinc Kernel --- GPy-aligned stationary Sinc: k(r)=variance*sinc(2r) with numpy sinc (CIP-0038).
class CSincKern: public CStationaryKern {
 public:
  CSincKern();
  CSincKern(unsigned int inDim);
  CSincKern(const CMatrix& X);
  ~CSincKern();
  CSincKern(const CSincKern&);
  CSincKern* clone() const
  {
    return new CSincKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return 1.0 / lengthScale; }
  double K_of_r(double r) const;
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

 private:
  void _init();
  double dK_dr(double r) const;
  double variance;
  double lengthScale;
};

// ExpQuadCosine --- GPy spectral-mixture style: σ² exp(-2π² r²) cos(2π r / T) (CIP-0038).
class CExpQuadCosineKern: public CStationaryKern {
 public:
  CExpQuadCosineKern();
  CExpQuadCosineKern(unsigned int inDim);
  CExpQuadCosineKern(const CMatrix& X);
  ~CExpQuadCosineKern();
  CExpQuadCosineKern(const CExpQuadCosineKern&);
  CExpQuadCosineKern* clone() const
  {
    return new CExpQuadCosineKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
    invalidateWorkspace();
  }
  double scaleFactor() const { return 1.0 / lengthScale; }
  double K_of_r(double r) const;
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;

 private:
  void _init();
  double dK_dr(double r) const;
  double variance;
  double lengthScale;
  double period;
};

// Brownian Motion Kernel --- GPy-aligned Brownian kernel, k(x,x')=variance*min(x,x') for a 1-D, same-signed index.
class CBrownianKern: public CKern {
 public:
  CBrownianKern();
  CBrownianKern(unsigned int inDim);
  CBrownianKern(const CMatrix& X);
  ~CBrownianKern();
  CBrownianKern(const CBrownianKern&);
  CBrownianKern* clone() const
  {
    return new CBrownianKern(*this);
  }
  double getVariance() const;
  void setVariance(double val)
  {
    variance = val;
  }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1, 
			const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
};

// Integrated Brownian --- I(t)=∫_0^t W(s) ds on a same-signed 1-D index (CIP-0029 Phase 3).
// For 0≤s≤t: k(s,t)=variance*(s² t / 2 − s³ / 6). Causal root g(u)=σ u 1_{u≥0}
// gives smoothed-ramp (soft-ReLU) features under Gaussian windows.
class CIntegratedBrownianKern: public CKern {
 public:
  CIntegratedBrownianKern();
  CIntegratedBrownianKern(unsigned int inDim);
  CIntegratedBrownianKern(const CMatrix& X);
  ~CIntegratedBrownianKern();
  CIntegratedBrownianKern(const CIntegratedBrownianKern&);
  CIntegratedBrownianKern* clone() const
  {
    return new CIntegratedBrownianKern(*this);
  }
  double getVariance() const;
  void setVariance(double val) { variance = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const;
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const;
  void greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                        const CMatrix& gKfu) const;
  void greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;
  void greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                   const CMatrix& gKfu) const;

 private:
  void _init();
  double variance;
};

// WienerVelocity (GPy 1.16rc, CIP-004A Phase 1): the once-integrated Brownian covariance of
// CIntegratedBrownianKern, exposed under GPy's name so parameter paths read WienerVelocity.variance.
// GPy's K(t,t') = variance*(min^3/3 + |t-t'| min^2/2) for same-signed t,t' and zero otherwise,
// which is the CIntegratedBrownianKern formula.
class CWienerVelocityKern: public CIntegratedBrownianKern {
 public:
  CWienerVelocityKern();
  CWienerVelocityKern(unsigned int inDim);
  CWienerVelocityKern(const CMatrix& X);
  ~CWienerVelocityKern();
  CWienerVelocityKern(const CWienerVelocityKern&);
  CWienerVelocityKern* clone() const
  {
    return new CWienerVelocityKern(*this);
  }

 private:
  void _initName();
};

// Fixed covariance (GPy Fixed, CIP-004A Phase 1): K = variance*C on the n training points that C
// was built for, so K(X,X) requires X to have n rows. Cross-covariances K(X,X2) are zero, as in GPy.
// computeElement is the self element variance*C(i,j); every two-argument compute path returns zero.
class CFixedKern: public CKern {
 public:
  bool usesRowNumbers() const override { return true; }
  CFixedKern();
  CFixedKern(unsigned int inDim, const CMatrix& covariance);
  CFixedKern(const CFixedKern&);
  ~CFixedKern();
  CFixedKern* clone() const
  {
    return new CFixedKern(*this);
  }
  const CMatrix& getCovariance() const { return covariance; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const vector<unsigned int> indices) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void compute(CMatrix& K, const CMatrix& X1, const vector<unsigned int> indices1,
               const CMatrix& X2, const vector<unsigned int> indices2) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _checkTrainingRows(const CMatrix& X) const;
  double variance;
  CMatrix covariance;
};

// Precomputed covariance (GPy Precomputed, CIP-004A Phase 1): a 1-D index column selects rows and
// columns of a stored matrix, K(x,x') = variance*C(x,x'). Unlike CFixedKern this is valid for
// cross-covariances, because the index identifies the stored element.
class CPrecomputedKern: public CKern {
 public:
  CPrecomputedKern();
  CPrecomputedKern(unsigned int inDim, const CMatrix& covariance);
  CPrecomputedKern(const CPrecomputedKern&);
  ~CPrecomputedKern();
  CPrecomputedKern* clone() const
  {
    return new CPrecomputedKern(*this);
  }
  const CMatrix& getCovariance() const { return covariance; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int _indexOf(const CMatrix& X, unsigned int row) const;
  double variance;
  CMatrix covariance;
};

// Heteroscedastic white noise (GPy WhiteHeteroscedastic, CIP-004A Phase 1): one nugget variance per
// training point. K(X,X) = diag(v) when X has numData rows, zero otherwise; cross-covariances are zero.
class CWhiteHeteroscedasticKern: public CKern {
 public:
  bool usesRowNumbers() const override { return true; }
  CWhiteHeteroscedasticKern();
  CWhiteHeteroscedasticKern(unsigned int inDim, unsigned int numData);
  CWhiteHeteroscedasticKern(const CWhiteHeteroscedasticKern&);
  ~CWhiteHeteroscedasticKern();
  CWhiteHeteroscedasticKern* clone() const
  {
    return new CWhiteHeteroscedasticKern(*this);
  }
  unsigned int getNumData() const { return numData; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int numData;
  CMatrix variances;  // 1 x numData
};

// CIP-004A Phase 3: LinearFull (GPy linear.py LinearFull). K(x,x') = x^T P x' with
// P = W W^T + diag(kappa), W of size inputDim x rank and kappa >= 0 (positive transform).
// Parameters are the entries of W (row-major, names W, W_1, ...) followed by kappa
// (names kappa, kappa_1, ...); the GPy defaults are W = ones and kappa = ones.
// Multi-output linear covariances with a shared low-rank factor are the intended use.
class CLinearFullKern: public CKern {
 public:
  using CKern::compute;
  CLinearFullKern();
  CLinearFullKern(unsigned int inDim, unsigned int rank);
  CLinearFullKern(const CLinearFullKern&);
  ~CLinearFullKern();
  CLinearFullKern* clone() const
  {
    return new CLinearFullKern(*this);
  }
  unsigned int getRank() const { return rank; }
  const CMatrix& getW() const { return W; }
  const CMatrix& getKappa() const { return kappa; }
  void setW(const CMatrix& newW);
  void setKappa(const CMatrix& newKappa);
  double getVariance() const;  // trace(P): the total variance, as in CCoregionalizeKern
  void setVariance(double val);  // not defined for LinearFull; throws
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _initParams();
        CMatrix _P() const;
        CMatrix _gather(const CMatrix& X) const;  // active columns of X, inputDim wide
  vector<double> _gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  unsigned int rank;
  CMatrix W;      // inputDim x rank
  CMatrix kappa;  // 1 x inputDim
};

// CIP-004A Phase 3b: Spline (GPy spline.py), the linear spline kernel of Wahba (1990). It is defined
// on one active dimension, with u = x + 8 and u' = x' + 8 (GPy's formula; inputs are assumed to lie
// in roughly [-8, 8]):
//   K(x, x') = v^2 [1 + (1 + c) u u' / 16 + (c/3) (|x - x'|/16)^3 - (c/3) ((u/16)^3 + (u'/16)^3)].
// Parameters: "variance" = v (positive transform, GPy's variance parameter; K scales with v^2) and
// "c" (unconstrained). getVariance() returns v^2, the amplitude on K, as CGplvm and other callers expect;
// setVariance(s) sets v = sqrt(s). GPy's formula is one-dimensional, so inputDim must be 1.
class CSplineKern: public CKern {
 public:
  using CKern::compute;
  CSplineKern();
  CSplineKern(unsigned int inDim);
  CSplineKern(const CSplineKern&);
  ~CSplineKern();
  CSplineKern* clone() const
  {
    return new CSplineKern(*this);
  }
  double getScale() const { return v; }  // GPy variance parameter v
  double getC() const { return c; }
  void setScale(double newV);
  void setC(double newC) { c = newC; }
  double getVariance() const;  // v^2
  void setVariance(double val);  // sets v = sqrt(val); val must be non-negative
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _initParams();
  double _f(double a, double b) const;  // f(a, b) = K / v^2 for scalar inputs a, b
  double _x(const CMatrix& X, unsigned int row) const;  // the active-dimension value of row
  vector<double> _gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double v;  // GPy variance
  double c;
};

// CIP-004A Phase 3c: TruncLinear (GPy trunclinear.py). K(x, x') = sum_q v_q max(0, (x_q - d_q)(x'_q - d_q)).
// Parameters: variances (positive; one per input dimension when ARD, otherwise one shared value), then
// delta (same layout, unconstrained). Any inputDim >= 1.
class CTruncLinearKern: public CKern {
 public:
  using CKern::compute;
  CTruncLinearKern();
  CTruncLinearKern(unsigned int inDim, bool ARD);
  CTruncLinearKern(const CTruncLinearKern&);
  ~CTruncLinearKern();
  CTruncLinearKern* clone() const
  {
    return new CTruncLinearKern(*this);
  }
  bool isARD() const { return ard; }
  const vector<double>& getVariances() const { return variances; }
  const vector<double>& getDelta() const { return delta; }
  void setVariances(const vector<double>& newVariances);
  void setDelta(const vector<double>& newDelta);
  double getVariance() const;  // mean of the variances (the single variance when ARD is off)
  void setVariance(double val);  // sets every variance
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _initParams();
  unsigned int _nVar() const { return ard ? getInputDim() : 1; }
  double _var(unsigned int q) const { return variances[ard ? q : 0]; }
  double _del(unsigned int q) const { return delta[ard ? q : 0]; }
  vector<double> _gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  bool ard;
  vector<double> variances;
  vector<double> delta;
};

// CIP-004A Phase 3c: TruncLinear_inf (GPy trunclinear.py), with a fixed interval [lower, upper]:
//   g(x, x') = |x - x'|^3 / 6 + x x' (u - l) - (x + x') (u^2 - l^2) / 2 + (u^3 - l^3) / 3,
//   K(x, x') = sum_q v_q g(x_q, x'_q).
// Parameters: variances (positive; one per dimension when ARD, otherwise shared). Any inputDim >= 1.
// GPy's gradients_X for this kernel refers to a non-existent delta attribute and fails; the input
// gradients here are the analytic derivatives of g, checked by finite differences.
class CTruncLinearInfKern: public CKern {
 public:
  using CKern::compute;
  CTruncLinearInfKern();
  CTruncLinearInfKern(unsigned int inDim, double lower, double upper, bool ARD);
  CTruncLinearInfKern(const CTruncLinearInfKern&);
  ~CTruncLinearInfKern();
  CTruncLinearInfKern* clone() const
  {
    return new CTruncLinearInfKern(*this);
  }
  bool isARD() const { return ard; }
  double getLower() const { return lower; }
  double getUpper() const { return upper; }
  const vector<double>& getVariances() const { return variances; }
  void setVariances(const vector<double>& newVariances);
  double getVariance() const;  // mean of the variances
  void setVariance(double val);  // sets every variance
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _initParams();
  unsigned int _nVar() const { return ard ? getInputDim() : 1; }
  double _var(unsigned int q) const { return variances[ard ? q : 0]; }
  double _g(double a, double b) const;
  double _dgda(double a, double b) const;
  vector<double> _gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  bool ard;
  double lower, upper;
  vector<double> variances;
};

// CIP-004A Phase 3d: the GPy BasisFuncKernel family (basis_funcs.py). K(x, x') = sum_q v_q phi_q(x) phi_q(x'),
// for one input dimension. Variances are one shared value (ARD off) or one per basis function (ARD on).
// Subclasses supply the basis phi(x), its derivative in x, and any shape parameters (e.g. logistic slopes),
// whose gradients come from dphi/dtheta. Input gradients are an addition over GPy (which has none).
// Parameter order: variances, then shape parameters. The abstract base has no stream type of its own.
class CBasisFuncKern: public CKern {
 public:
  using CKern::compute;
  CBasisFuncKern(const CBasisFuncKern&);
  virtual ~CBasisFuncKern();
  bool isARD() const { return ard; }
  unsigned int getNumBasis() const { return nBasis; }
  const vector<double>& getVariances() const { return variances; }
  void setVariances(const vector<double>& newVariances);
  double getVariance() const;  // mean of the variances (the single variance when ARD is off)
  void setVariance(double val);  // sets every variance
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 protected:
  CBasisFuncKern(unsigned int numBasis, bool useARD);
  // Basis values and derivatives at a scalar input (out has getNumBasis() entries).
  virtual void phiRow(double x, vector<double>& out) const = 0;
  virtual void dphiRow(double x, vector<double>& out) const = 0;
  // Shape parameters after the variances (none by default) and their gradients dphi_q/dtheta_p.
  virtual unsigned int numShapeParams() const { return 0; }
  virtual double getShapeParam(unsigned int) const;
  virtual void setShapeParam(double, unsigned int);
  virtual void dphiShapeRow(unsigned int p, double x, vector<double>& out) const;
  virtual string shapeParamName(unsigned int) const { return "shape"; }
  virtual void initShapeParams() {}
  // Subclass structure in the stream, written after the ARD flag and read before setInputDim.
  virtual void writeStructure(ostream& out) const = 0;
  virtual void readStructure(istream& in) = 0;
  // Shared helpers for the stream and gradient code.
  static void _writeVec(ostream& out, const string& name, const vector<double>& v);
  static vector<double> _readVec(istream& in, const string& name);
  void _setNumBasis(unsigned int n) { nBasis = n; }
  void _setARD(bool useARD) { ard = useARD; }
  double _x(const CMatrix& X, unsigned int row) const;
  // Row-major n x nBasis feature matrices: phi, dphi/dx, and dphi/dtheta_p.
  void _phiMatrix(const CMatrix& X, vector<double>& F) const;
  void _dphiMatrix(const CMatrix& X, vector<double>& F) const;
  void _dphiShapeMatrix(unsigned int p, const CMatrix& X, vector<double>& F) const;
  vector<double> _gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  unsigned int _nVar() const { return ard ? nBasis : 1; }
  unsigned int nBasis;
  bool ard;
  vector<double> variances;
};

// Polynomial basis phi_i(x) = x^i, i = 0..degree (GPy PolynomialBasisFuncKernel; ARD defaults to true there).
class CPolyBasisFuncKern: public CBasisFuncKern {
 public:
  CPolyBasisFuncKern();
  CPolyBasisFuncKern(unsigned int inDim, unsigned int degree, bool ARD);
  CPolyBasisFuncKern(const CPolyBasisFuncKern&);
  ~CPolyBasisFuncKern();
  CPolyBasisFuncKern* clone() const
  {
    return new CPolyBasisFuncKern(*this);
  }
  unsigned int getDegree() const { return degree; }
 protected:
  void phiRow(double x, vector<double>& out) const;
  void dphiRow(double x, vector<double>& out) const;
  void writeStructure(ostream& out) const;
  void readStructure(istream& in);
 private:
  void _init();
  unsigned int degree;
};

// Linear-slope basis (GPy LinearSlopeBasisFuncKernel): phi_q(x) = clamp(x, start_q, stop_q) - (start_q + stop_q)/2.
class CLinearSlopeBasisFuncKern: public CBasisFuncKern {
 public:
  CLinearSlopeBasisFuncKern();
  CLinearSlopeBasisFuncKern(unsigned int inDim, const vector<double>& start, const vector<double>& stop, bool ARD);
  CLinearSlopeBasisFuncKern(const CLinearSlopeBasisFuncKern&);
  ~CLinearSlopeBasisFuncKern();
  CLinearSlopeBasisFuncKern* clone() const
  {
    return new CLinearSlopeBasisFuncKern(*this);
  }
  const vector<double>& getStart() const { return start; }
  const vector<double>& getStop() const { return stop; }
 protected:
  void phiRow(double x, vector<double>& out) const;
  void dphiRow(double x, vector<double>& out) const;
  void writeStructure(ostream& out) const;
  void readStructure(istream& in);
  void _setLimits(const vector<double>& newStart, const vector<double>& newStop);
  void _init();
  vector<double> start, stop;
};

// Domain indicator basis (GPy DomainKernel): phi_q(x) = 1 if start_q < x < stop_q, else 0. Derives from the
// linear-slope basis for its structure; the basis values differ and the derivative is zero.
class CDomainKern: public CLinearSlopeBasisFuncKern {
 public:
  CDomainKern();
  CDomainKern(unsigned int inDim, const vector<double>& start, const vector<double>& stop, bool ARD);
  CDomainKern(const CDomainKern&);
  ~CDomainKern();
  CDomainKern* clone() const
  {
    return new CDomainKern(*this);
  }
 protected:
  void phiRow(double x, vector<double>& out) const;
  void dphiRow(double x, vector<double>& out) const;
};

// Change-point basis (GPy ChangePointBasisFuncKernel): phi_q(x) = -1 if changepoint_q > x, else 1. Derivative zero.
class CChangePointBasisFuncKern: public CBasisFuncKern {
 public:
  CChangePointBasisFuncKern();
  CChangePointBasisFuncKern(unsigned int inDim, const vector<double>& changepoint, bool ARD);
  CChangePointBasisFuncKern(const CChangePointBasisFuncKern&);
  ~CChangePointBasisFuncKern();
  CChangePointBasisFuncKern* clone() const
  {
    return new CChangePointBasisFuncKern(*this);
  }
  const vector<double>& getChangePoints() const { return changepoint; }
 protected:
  void phiRow(double x, vector<double>& out) const;
  void dphiRow(double x, vector<double>& out) const;
  void writeStructure(ostream& out) const;
  void readStructure(istream& in);
 private:
  void _init();
  vector<double> changepoint;
};

// Logistic basis (GPy LogisticBasisFuncKernel): phi_q(x) = 1 / (1 + exp(-s_q (x - c_q))). Shape parameters are the
// slopes s: one per basis function when ARD_slope is on, otherwise one shared slope. Default slope 1.
class CLogisticBasisFuncKern: public CBasisFuncKern {
 public:
  CLogisticBasisFuncKern();
  CLogisticBasisFuncKern(unsigned int inDim, const vector<double>& centers, bool ARD, bool ARDslope);
  CLogisticBasisFuncKern(const CLogisticBasisFuncKern&);
  ~CLogisticBasisFuncKern();
  CLogisticBasisFuncKern* clone() const
  {
    return new CLogisticBasisFuncKern(*this);
  }
  bool isARDSlope() const { return ardSlope; }
  const vector<double>& getCenters() const { return centers; }
  const vector<double>& getSlopes() const { return slopes; }
  void setSlopes(const vector<double>& newSlopes);
 protected:
  void phiRow(double x, vector<double>& out) const;
  void dphiRow(double x, vector<double>& out) const;
  unsigned int numShapeParams() const { return slopes.size(); }
  double getShapeParam(unsigned int p) const { return slopes[p]; }
  void setShapeParam(double val, unsigned int p) { slopes[p] = val; }
  void dphiShapeRow(unsigned int p, double x, vector<double>& out) const;
  string shapeParamName(unsigned int) const { return "slope"; }
  void initShapeParams();
  void writeStructure(ostream& out) const;
  void readStructure(istream& in);
 private:
  void _init();
  double _s(unsigned int q) const { return slopes[ardSlope ? q : 0]; }
  vector<double> centers;
  vector<double> slopes;
  bool ardSlope;
};

// CIP-004A Phase 4a: Symmetric kernel (GPy symmetric.py).
// Models even (s = +1) or odd (s = -1) symmetry under a linear transform A (d x d):
//   K(x, x') = k(x, x') + s k(x, x'A) + s k(xA, x') + k(xA, x'A),
// where k is an owned base CKern and x is a row vector (X_sym = X * A).
class CSymmetricKern: public CKern {
 public:
  bool usesRowNumbers() const override { return baseKern && baseKern->usesRowNumbers(); }
  using CKern::compute;
  CSymmetricKern();
  CSymmetricKern(const CKern& base, const CMatrix& transformMatrix, bool odd=false);
  CSymmetricKern(std::unique_ptr<CKern> base, const CMatrix& transformMatrix, bool odd=false);
  CSymmetricKern(const CSymmetricKern&);
  ~CSymmetricKern();
  CSymmetricKern* clone() const
  {
    return new CSymmetricKern(*this);
  }
  const CKern* getBaseKern() const { return baseKern.get(); }
  CKern* getBaseKern() { return baseKern.get(); }
  const CMatrix& getTransformMatrix() const { return transform; }
  bool isOdd() const { return symmetrySign < 0.0; }
  double getSymmetrySign() const { return symmetrySign; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return baseKern ? baseKern->getWhite() : 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromBase();
  CMatrix _applyTransform(const CMatrix& X) const;
  std::unique_ptr<CKern> baseKern;
  CMatrix transform;
  double symmetrySign;
};

// CIP-004A Phase 4b: GridRBF kernel (GPy grid_kerns.py).
// K(x, x') = variance^(1 / originalDimensions) * exp(-0.5 * sum_q ((x_q - x'_q) / l_q)^2).
// Parameters: variance (positive), then lengthscales (1 when !ARD, inputDim when ARD).
class CGridRbfKern: public CKern {
 public:
  using CKern::compute;
  CGridRbfKern();
  CGridRbfKern(unsigned int inDim, unsigned int origDims=1, bool ARD=false);
  CGridRbfKern(const CGridRbfKern&);
  ~CGridRbfKern();
  CGridRbfKern* clone() const
  {
    return new CGridRbfKern(*this);
  }
  unsigned int getOriginalDimensions() const { return originalDimensions; }
  bool isARD() const { return ard; }
  const vector<double>& getLengthscales() const { return lengthscales; }
  void setLengthscales(const vector<double>& newLs);
  double getVariance() const { return variance; }
  void setVariance(double val) { variance = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _initParams();
  unsigned int _nLs() const { return ard ? getInputDim() : 1; }
  double _ls(unsigned int q) const { return lengthscales[ard ? q : 0]; }
  double _amp() const { return std::pow(variance, 1.0 / static_cast<double>(originalDimensions)); }
  unsigned int originalDimensions;
  bool ard;
  double variance;
  vector<double> lengthscales;
};

// CIP-004A Phase 4c: SplitKern (GPy splitKern.py).
// Branching covariance over two branches indicated by column indexDim (0 or 1):
//   same branch:  k(x_base, x'_base)
//   cross branch: k(x_base, Xp) * k(Xp, x'_base) / k(Xp, Xp).
class CSplitKern: public CKern {
 public:
  bool usesRowNumbers() const override { return baseKern && baseKern->usesRowNumbers(); }
  using CKern::compute;
  CSplitKern();
  CSplitKern(const CKern& base, const CMatrix& splitPoint, int idxDim=-1);
  CSplitKern(std::unique_ptr<CKern> base, const CMatrix& splitPoint, int idxDim=-1);
  CSplitKern(const CSplitKern&);
  CSplitKern& operator=(const CSplitKern&);
  ~CSplitKern();
  CSplitKern* clone() const
  {
    return new CSplitKern(*this);
  }
  const CKern* getBaseKern() const { return baseKern.get(); }
  CKern* getBaseKern() { return baseKern.get(); }
  const CMatrix& getXp() const { return Xp; }
  int getIndexDim() const { return indexDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return baseKern ? baseKern->getWhite() : 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromBase();
  unsigned int _resolveCol(const CMatrix& X) const;
  CMatrix _stripIndex(const CMatrix& X, unsigned int col) const;
  std::unique_ptr<CKern> baseKern;
  CMatrix Xp;
  int indexDim;
};

// CIP-004A Phase 4d: DEtime / DiffGenomeKern (GPy splitKern.py).
// Wraps CSplitKern and ties the first idx_p points of branch 1 to the first idx_p points of branch 0.
class CDeTimeKern: public CKern {
 public:
  using CKern::compute;
  CDeTimeKern();
  CDeTimeKern(const CKern& base, unsigned int idxP, const CMatrix& splitPoint, int idxDim=-1);
  CDeTimeKern(std::unique_ptr<CKern> base, unsigned int idxP, const CMatrix& splitPoint, int idxDim=-1);
  CDeTimeKern(const CDeTimeKern&);
  ~CDeTimeKern();
  CDeTimeKern* clone() const
  {
    return new CDeTimeKern(*this);
  }
  const CSplitKern& getSplitKern() const { return splitKern; }
  unsigned int getIdxP() const { return idxP; }
  int getIndexDim() const { return splitKern.getIndexDim(); }
  double getVariance() const { return splitKern.getVariance(); }
  void setVariance(double val) { splitKern.setVariance(val); }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return splitKern.getWhite(); }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromSplit();
  bool _findBranch1Start(const CMatrix& X, unsigned int& idxStart) const;
  static CMatrix _sliceRows(const CMatrix& X, unsigned int r0, unsigned int r1);
  static CMatrix _sliceSub(const CMatrix& M, unsigned int r0, unsigned int r1, unsigned int c0, unsigned int c1);
  CSplitKern splitKern;
  unsigned int idxP;
};

// CIP-004A Phase 5a: Integral kernels (GPy integral.py, integral_limits.py,
// multidimensional_integral_limits.py).
// Self-covariance K(X) is integral-to-integral K_xx; cross-covariance K(X, X2) is
// integral-to-latent K_xf; diagComputeElement(X, i) is latent K_ff(x_i, x_i) = variance.
// Parameters: variance (positive), then lengthscale(s) (positive).
class CIntegralKern: public CKern {
 public:
  using CKern::compute;
  CIntegralKern();
  CIntegralKern(unsigned int inDim);
  CIntegralKern(const CIntegralKern&);
  ~CIntegralKern();
  CIntegralKern* clone() const { return new CIntegralKern(*this); }
  double getVariance() const { return variance; }
  void setVariance(double val) { variance = val; }
  double getLengthscale() const { return lengthscale; }
  void setLengthscale(double val) { lengthscale = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double variance;
  double lengthscale;
};

class CIntegralLimitsKern: public CKern {
 public:
  using CKern::compute;
  CIntegralLimitsKern();
  CIntegralLimitsKern(unsigned int inDim);
  CIntegralLimitsKern(const CIntegralLimitsKern&);
  ~CIntegralLimitsKern();
  CIntegralLimitsKern* clone() const { return new CIntegralLimitsKern(*this); }
  double getVariance() const { return variance; }
  void setVariance(double val) { variance = val; }
  double getLengthscale() const { return lengthscale; }
  void setLengthscale(double val) { lengthscale = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double variance;
  double lengthscale;
};

class CMultiDimIntegralLimitsKern: public CKern {
 public:
  using CKern::compute;
  CMultiDimIntegralLimitsKern();
  CMultiDimIntegralLimitsKern(unsigned int inDim);
  CMultiDimIntegralLimitsKern(const CMultiDimIntegralLimitsKern&);
  ~CMultiDimIntegralLimitsKern();
  CMultiDimIntegralLimitsKern* clone() const { return new CMultiDimIntegralLimitsKern(*this); }
  double getVariance() const { return variance; }
  void setVariance(double val) { variance = val; }
  const vector<double>& getLengthscales() const { return lengthscales; }
  void setLengthscales(const vector<double>& newLs);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int _nDim() const { return getInputDim() / 2; }
  double variance;
  vector<double> lengthscales;
};

// CIP-004A Phase 5b: DiffKern (GPy diff_kern.py).
// Partial-derivative wrapper: K(X, X2) = d^2 k(X, X2) / (dX_{dim1} dX2_{dim2}).
// Also exposes 1st-derivative cross blocks (dK/dX, dK/dX2) and their parameter gradients
// for CMultioutputDerivKern.
class CDiffKern: public CKern {
 public:
  bool usesRowNumbers() const override { return baseKern && baseKern->usesRowNumbers(); }
  using CKern::compute;
  CDiffKern();
  CDiffKern(const CKern& base, unsigned int dimension);
  CDiffKern(std::unique_ptr<CKern> base, unsigned int dimension);
  CDiffKern(const CDiffKern&);
  ~CDiffKern();
  CDiffKern* clone() const
  {
    return new CDiffKern(*this);
  }
  const CKern* getBaseKern() const { return baseKern.get(); }
  CKern* getBaseKern() { return baseKern.get(); }
  unsigned int getDimension() const { return diffDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  // Derivative block helpers used by CMultioutputDerivKern
  void computeDKdX(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeDKdX2(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void computeDK2dXdX2(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int dimX2) const;
  void getGradParamsDKdX(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParamsDKdX2(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParamsDK2dXdX2(CMatrix& g, const CMatrix& X, const CMatrix& X2, unsigned int dimX2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromBase();
  std::unique_ptr<CKern> baseKern;
  unsigned int diffDim;
};

// CIP-004A Phase 5c: IndependentOutputs (GPy independent_outputs.py).
// Block-diagonal covariance across output indices stored in column `indexDim` (default -1).
class CIndependentOutputsKern: public CKern {
 public:
  bool usesRowNumbers() const override {
    for(size_t i = 0; i < kerns.size(); i++)
      if(kerns[i]->usesRowNumbers())
        return true;
    return false;
  }
  using CKern::compute;
  CIndependentOutputsKern();
  // Single shared kernel across all output indices.
  CIndependentOutputsKern(const CKern& kern, int idxDim=-1);
  // Per-output kernel list.
  CIndependentOutputsKern(const std::vector<const CKern*>& kerns, int idxDim=-1);
  CIndependentOutputsKern(const CIndependentOutputsKern&);
  ~CIndependentOutputsKern();
  CIndependentOutputsKern* clone() const
  {
    return new CIndependentOutputsKern(*this);
  }
  bool isSingleKern() const { return singleKern; }
  unsigned int getNumKerns() const { return static_cast<unsigned int>(kerns.size()); }
  const CKern* getKern(unsigned int i) const { return kerns[i].get(); }
  int getIndexDim() const { return indexDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromKerns();
  unsigned int _resolveCol(const CMatrix& X) const;
  CMatrix _extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows, unsigned int col, const CKern* k) const;
  std::vector<std::unique_ptr<CKern>> kerns;
  bool singleKern;
  int indexDim;
};

// CIP-004A Phase 5c: Hierarchical (GPy independent_outputs.py).
// Base kernel computed everywhere plus per-level kernels gated by extra index columns.
class CHierarchicalKern: public CKern {
 public:
  bool usesRowNumbers() const override {
    for(size_t i = 0; i < kerns.size(); i++)
      if(kerns[i]->usesRowNumbers())
        return true;
    return false;
  }
  using CKern::compute;
  CHierarchicalKern();
  CHierarchicalKern(const std::vector<const CKern*>& kerns);
  CHierarchicalKern(const CHierarchicalKern&);
  ~CHierarchicalKern();
  CHierarchicalKern* clone() const
  {
    return new CHierarchicalKern(*this);
  }
  unsigned int getNumKerns() const { return static_cast<unsigned int>(kerns.size()); }
  const CKern* getKern(unsigned int i) const { return kerns[i].get(); }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromKerns();
  CMatrix _extractBase(const CMatrix& X, const std::vector<unsigned int>& rows) const;
  std::vector<std::unique_ptr<CKern>> kerns;
  unsigned int baseInputDim;
};

// CIP-004A Phase 5c: MultioutputKern (GPy multioutput_kern.py).
// Combines per-output kernels with optional cross-covariance kernels keyed by (i, j).
class CMultioutputKern: public CKern {
 public:
  bool usesRowNumbers() const override {
    for(size_t i = 0; i < kerns.size(); i++)
      if(kerns[i]->usesRowNumbers())
        return true;
    return false;
  }
  using CKern::compute;
  CMultioutputKern();
  CMultioutputKern(const std::vector<const CKern*>& kerns,
                   const std::vector<std::tuple<unsigned int, unsigned int, const CKern*>>& crossKerns = {},
                   int idxDim = -1);
  CMultioutputKern(const CMultioutputKern&);
  ~CMultioutputKern();
  CMultioutputKern* clone() const
  {
    return new CMultioutputKern(*this);
  }
  unsigned int getNumKerns() const { return static_cast<unsigned int>(kerns.size()); }
  const CKern* getKern(unsigned int i) const { return kerns[i].get(); }
  int getIndexDim() const { return indexDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromKerns();
  unsigned int _resolveCol(const CMatrix& X) const;
  CMatrix _extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows, unsigned int col, const CKern* k) const;
  const CKern* _findCross(unsigned int i, unsigned int j) const;
  std::vector<std::unique_ptr<CKern>> kerns;
  struct CrossEntry {
    unsigned int i;
    unsigned int j;
    std::unique_ptr<CKern> kern;
  };
  std::vector<CrossEntry> crossKerns;
  int indexDim;
};

// CIP-004A Phase 5c: MultioutputDerivativeKern (GPy multioutput_derivative_kern.py).
// Automatically wires derivative cross-covariances between a base kernel and CDiffKern(base, d)
// outputs, sharing parameters across outputs with the same baseOwner index.
class CMultioutputDerivKern: public CKern {
 public:
  bool usesRowNumbers() const override {
    for(size_t i = 0; i < kerns.size(); i++)
      if(kerns[i]->usesRowNumbers())
        return true;
    return false;
  }
  using CKern::compute;
  CMultioutputDerivKern();
  // `baseOwners[i]` gives the canonical output index whose parameters output `i` shares
  // (e.g. if output 0 is base RBF and output 1 is DiffKern(RBF, 0), baseOwners = {0, 0}).
  CMultioutputDerivKern(const std::vector<const CKern*>& kerns,
                        const std::vector<unsigned int>& baseOwners,
                        int idxDim = -1);
  CMultioutputDerivKern(const CMultioutputDerivKern&);
  ~CMultioutputDerivKern();
  CMultioutputDerivKern* clone() const
  {
    return new CMultioutputDerivKern(*this);
  }
  unsigned int getNumKerns() const { return static_cast<unsigned int>(kerns.size()); }
  const CKern* getKern(unsigned int i) const { return kerns[i].get(); }
  int getIndexDim() const { return indexDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  const CKern& paramOwner(unsigned int& index) const override;
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _syncFromKerns();
  void _propagateParamsFromOwner(unsigned int ownerIdx);
  unsigned int _resolveCol(const CMatrix& X) const;
  CMatrix _extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows, unsigned int col, const CKern* k) const;
  std::vector<std::unique_ptr<CKern>> kerns;
  std::vector<unsigned int> baseOwners;
  std::vector<unsigned int> uniqueOwners;
  int indexDim;
};

// CIP-004A Phase 6: Remaining GPy ODE kernels (ode_uy.py, ode_uyc.py, ode_st.py, ode_t.py).

class COdeUyKern: public CKern {
 public:
  using CKern::compute;
  COdeUyKern();
  COdeUyKern(unsigned int inDim);
  COdeUyKern(const CMatrix& X);
  COdeUyKern(const COdeUyKern&);
  ~COdeUyKern();
  COdeUyKern* clone() const { return new COdeUyKern(*this); }
  double getVariance() const { return varianceY; }
  void setVariance(double val) { varianceY = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double varianceY;
  double varianceU;
  double lengthscaleY;
  double lengthscaleU;
};

class COdeUycKern: public CKern {
 public:
  using CKern::compute;
  COdeUycKern();
  COdeUycKern(unsigned int inDim);
  COdeUycKern(const CMatrix& X);
  COdeUycKern(const COdeUycKern&);
  ~COdeUycKern();
  COdeUycKern* clone() const { return new COdeUycKern(*this); }
  double getVariance() const { return varianceY; }
  void setVariance(double val) { varianceY = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double varianceY;
  double varianceU;
  double lengthscaleY;
  double lengthscaleU;
  double ubias;
};

class COdeStKern: public CKern {
 public:
  using CKern::compute;
  COdeStKern();
  COdeStKern(unsigned int inDim);
  COdeStKern(const CMatrix& X);
  COdeStKern(const COdeStKern&);
  ~COdeStKern();
  COdeStKern* clone() const { return new COdeStKern(*this); }
  double getVariance() const { return varianceYt * varianceYx; }
  void setVariance(double val) { varianceYt = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double a;
  double b;
  double c;
  double varianceYt;
  double varianceYx;
  double lengthscaleYt;
  double lengthscaleYx;
};

class COdeTKern: public CKern {
 public:
  using CKern::compute;
  COdeTKern();
  COdeTKern(unsigned int inDim);
  COdeTKern(const CMatrix& X);
  COdeTKern(const COdeTKern&);
  ~COdeTKern();
  COdeTKern* clone() const { return new COdeTKern(*this); }
  double getVariance() const { return varianceYt; }
  void setVariance(double val) { varianceYt = val; }
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  double a;
  double c;
  double varianceYt;
  double lengthscaleYt;
  double ubias;
};

// CIP-004A Phase 2: GPy spectral periodic kernels (GPy periodic.py).
// K(x,x') = F(x) G^{-1} F(x')^T with the truncated Fourier basis
// F_k(x) = cos(omega_k x + phi_k), omega_k = 2 pi (floor(k/2)+1) / period,
// phi_k = -pi/2 (k even) or 0 (k odd), and the RKHS Gram matrix G built from
// the spectral integral over [lower, upper] (GPy periodic.py, Gram_matrix).
// Parameters: variance, lengthscale, period. n_freq, lower, upper are fixed.
// CPeriodicSpectralKern holds the shared machinery: Gram matrix, basis, streams, and the
// analytic parameter gradients (ported from GPy's update_gradients_full) and input gradients
// (an addition over GPy 1.16rc2, which defines none for periodic kernels). A subclass supplies
// the family (exponential, Matern-3/2, ...) through the protected coefficient hooks.
class CPeriodicSpectralKern: public CKern {
 public:
  CPeriodicSpectralKern(const CPeriodicSpectralKern&);
  virtual ~CPeriodicSpectralKern();
  using CKern::compute;
  unsigned int getNFreq() const { return nFreq; }
  double getLower() const { return lower; }
  double getUpper() const { return upper; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 protected:
  // Validates the constructor arguments; family names the kernel in error messages.
  CPeriodicSpectralKern(unsigned int inDim, unsigned int nFreq, double lower, double upper, const char* family);
  // Registers the subclass type and name with the three positive parameters, then builds the Gram matrix.
  void _initSpectral(const std::string& type, const std::string& name);

  // Family hooks. Each basis function is factorised into _gramColumns() cosine terms: term j has
  // amplitude _coef(lengthscale, j) * omega^j and phase phi + j pi/2. The Gram matrix is
  // G = (_gramScale(l) * Gint + sum_{m,n} B_mn(l) F^(m)(lower) F^(n)(lower)^T) / variance, where
  // B_mn = _boundaryWeight(l, m, n) is symmetric, m, n = 0, ..., _boundaryOrders()-1, and F^(m) is
  // the m-th derivative of the basis. Matern-5/2 has off-diagonal boundary weights (B_02 = B_20).
  virtual unsigned int _gramColumns() const = 0;
  virtual double _coef(double ell, unsigned int j) const = 0;
  virtual double _dcoef(double ell, unsigned int j) const = 0;
  virtual double _gramScale(double ell) const = 0;
  virtual double _dGramScale(double ell) const = 0;
  virtual unsigned int _boundaryOrders() const = 0;
  virtual double _boundaryWeight(double ell, unsigned int m, unsigned int n) const = 0;
  virtual double _dBoundaryWeight(double ell, unsigned int m, unsigned int n) const = 0;

 private:
  void _updateGram();  // rebuilds basis frequencies/phases and Ginv after any parameter change
  void _gramDerivative(unsigned int index, CMatrix& dG) const;  // dG/dtheta for lengthscale (1) or period (2), including 1/variance
  double _input(const CMatrix& X, unsigned int row) const;
  void _basisRow(double x, std::vector<double>& F) const;
  unsigned int nFreq;
  double lower;
  double upper;
  double variance;
  double lengthscale;
  double period;
  std::vector<double> basisOmega;  // length 2 nFreq
  std::vector<double> basisPhase;  // length 2 nFreq
  CMatrix Ginv;                    // (2 nFreq) x (2 nFreq), cached inverse of the Gram matrix
};

// PeriodicExponential (GPy): one lengthscale-dependent cosine pair, boundary order 1.
class CPeriodicExpKern: public CPeriodicSpectralKern {
 public:
  CPeriodicExpKern();
  CPeriodicExpKern(unsigned int inDim, unsigned int nFreq, double lower, double upper);
  CPeriodicExpKern(const CPeriodicExpKern&);
  ~CPeriodicExpKern();
  CPeriodicExpKern* clone() const
  {
    return new CPeriodicExpKern(*this);
  }

 protected:
  unsigned int _gramColumns() const;
  double _coef(double ell, unsigned int j) const;
  double _dcoef(double ell, unsigned int j) const;
  double _gramScale(double ell) const;
  double _dGramScale(double ell) const;
  unsigned int _boundaryOrders() const;
  double _boundaryWeight(double ell, unsigned int m, unsigned int n) const;
  double _dBoundaryWeight(double ell, unsigned int m, unsigned int n) const;
};

// PeriodicMatern32 (GPy): three cosine terms and two boundary orders.
class CPeriodicMatern32Kern: public CPeriodicSpectralKern {
 public:
  CPeriodicMatern32Kern();
  CPeriodicMatern32Kern(unsigned int inDim, unsigned int nFreq, double lower, double upper);
  CPeriodicMatern32Kern(const CPeriodicMatern32Kern&);
  ~CPeriodicMatern32Kern();
  CPeriodicMatern32Kern* clone() const
  {
    return new CPeriodicMatern32Kern(*this);
  }

 protected:
  unsigned int _gramColumns() const;
  double _coef(double ell, unsigned int j) const;
  double _dcoef(double ell, unsigned int j) const;
  double _gramScale(double ell) const;
  double _dGramScale(double ell) const;
  unsigned int _boundaryOrders() const;
  double _boundaryWeight(double ell, unsigned int m, unsigned int n) const;
  double _dBoundaryWeight(double ell, unsigned int m, unsigned int n) const;
};

// PeriodicMatern52 (GPy): four cosine terms and three boundary orders with off-diagonal weights.
class CPeriodicMatern52Kern: public CPeriodicSpectralKern {
 public:
  CPeriodicMatern52Kern();
  CPeriodicMatern52Kern(unsigned int inDim, unsigned int nFreq, double lower, double upper);
  CPeriodicMatern52Kern(const CPeriodicMatern52Kern&);
  ~CPeriodicMatern52Kern();
  CPeriodicMatern52Kern* clone() const
  {
    return new CPeriodicMatern52Kern(*this);
  }

 protected:
  unsigned int _gramColumns() const;
  double _coef(double ell, unsigned int j) const;
  double _dcoef(double ell, unsigned int j) const;
  double _gramScale(double ell) const;
  double _dGramScale(double ell) const;
  unsigned int _boundaryOrders() const;
  double _boundaryWeight(double ell, unsigned int m, unsigned int n) const;
  double _dBoundaryWeight(double ell, unsigned int m, unsigned int n) const;
};

// AperiodicMatern32/52 (GPy 1.20, Durrande et al. 2016): K = K_Matern - K_PeriodicMatern, the
// complement of the periodic sub-RKHS in the Matern RKHS. The two parts share variance and
// lengthscale. Parameters: variance, lengthscale, period; n_freq, lower, upper are fixed.
// Note the Matern parameter order is (lengthscale, variance), the reverse of this kernel's.
class CAperiodicMaternKern: public CKern {
 public:
  CAperiodicMaternKern(const CAperiodicMaternKern&);
  CAperiodicMaternKern& operator=(const CAperiodicMaternKern&) = delete;
  virtual ~CAperiodicMaternKern();
  using CKern::compute;
  using CKern::getGradParams;
  unsigned int getNFreq() const { return per->getNFreq(); }
  double getLower() const { return per->getLower(); }
  double getUpper() const { return per->getUpper(); }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 protected:
  CAperiodicMaternKern(std::unique_ptr<CKern> whole, std::unique_ptr<CPeriodicSpectralKern> per,
                       const std::string& type, const std::string& name);
  virtual std::unique_ptr<CPeriodicSpectralKern> _makePeriodic(unsigned int nFreq, double lower, double upper) const = 0;

 private:
  // The children read the parent's active column; setActiveDims is not virtual, so copy it on use.
  void _syncDims() const;
  // Maps this kernel's parameter gradients from the Matern (lengthscale, variance) and periodic
  // (variance, lengthscale, period) gradients.
  void _combine(CMatrix& g, const CMatrix& gWhole, const CMatrix& gPer) const;
  std::unique_ptr<CKern> whole;
  std::unique_ptr<CPeriodicSpectralKern> per;
};

class CAperiodicMatern32Kern: public CAperiodicMaternKern {
 public:
  CAperiodicMatern32Kern();
  CAperiodicMatern32Kern(unsigned int inDim, unsigned int nFreq, double lower, double upper);
  CAperiodicMatern32Kern* clone() const
  {
    return new CAperiodicMatern32Kern(*this);
  }

 protected:
  std::unique_ptr<CPeriodicSpectralKern> _makePeriodic(unsigned int nFreq, double lower, double upper) const;
};

class CAperiodicMatern52Kern: public CAperiodicMaternKern {
 public:
  CAperiodicMatern52Kern();
  CAperiodicMatern52Kern(unsigned int inDim, unsigned int nFreq, double lower, double upper);
  CAperiodicMatern52Kern* clone() const
  {
    return new CAperiodicMatern52Kern(*this);
  }

 protected:
  std::unique_ptr<CPeriodicSpectralKern> _makePeriodic(unsigned int nFreq, double lower, double upper) const;
};

// Coregionalize Kernel --- GPy Coregionalize: B = W W' + diag(kappa), K_nm = B_{i_n,i_m}.
// inputDim is 1; setActiveDims({q}) when X has the index in column q (CIP-000D).
class CCoregionalizeKern: public CKern {
 public:
  CCoregionalizeKern();
  CCoregionalizeKern(unsigned int outputDim, unsigned int rank=1);
  CCoregionalizeKern(unsigned int inDim, unsigned int outputDim, unsigned int rank);
  CCoregionalizeKern(const CMatrix& X, unsigned int outputDim, unsigned int rank=1);
  ~CCoregionalizeKern();
  CCoregionalizeKern(const CCoregionalizeKern&);
  CCoregionalizeKern* clone() const
  {
    return new CCoregionalizeKern(*this);
  }
  unsigned int getOutputDim() const { return outputDim; }
  unsigned int getRank() const { return rank; }
  void setW(const CMatrix& Win);
  void setKappa(const CMatrix& kappaIn);
  const CMatrix& getB() const { return B; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  void _rebuildB();
  unsigned int _indexOf(const CMatrix& X, unsigned int row) const;
  unsigned int outputDim;
  unsigned int rank;
  CMatrix W;      // outputDim x rank
  CMatrix kappa;  // 1 x outputDim
  CMatrix B;      // outputDim x outputDim
};

// Index-white Kernel --- per-output Gaussian noise diagonal: K_nn = sigma^2_{i_n}, off-diag 0.
// GPy MixedNoise marginal form (CIP-000D). Sum outside a tensor product, never inside CTensorKern.
class CIndexWhiteKern: public CKern {
 public:
  CIndexWhiteKern();
  CIndexWhiteKern(unsigned int outputDim);
  CIndexWhiteKern(unsigned int inDim, unsigned int outputDim);
  CIndexWhiteKern(const CMatrix& X, unsigned int outputDim);
  ~CIndexWhiteKern();
  CIndexWhiteKern(const CIndexWhiteKern&);
  CIndexWhiteKern* clone() const
  {
    return new CIndexWhiteKern(*this);
  }
  unsigned int getOutputDim() const { return outputDim; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int _indexOf(const CMatrix& X, unsigned int row) const;
  unsigned int outputDim;
  CMatrix variances; // 1 x outputDim
};

// ICM: spatial.prod(Coregionalize) with GPy active_dims (CIP-000D).
// Takes ownership of clones of spatial and returns a new CTensorKern with inputDim = spatialDim+1.
CTensorKern* createIcmKern(const CKern& spatial, unsigned int numOutputs, unsigned int rank=1);
// LCM: sum of ICMs; takes ownership of nothing (clones each spatial).
CCmpndKern* createLcmKern(const vector<const CKern*>& spatials, unsigned int numOutputs, unsigned int rank=1);


// CIP-0040 Phase 1a: convolutional covariance function (van der Wilk et al., 2017).
// Inputs are flattened H x W x C images (row-major, channel fastest). With patch
// kernel k_g and patch weights w,
//   k(x, x') = sum_{p,p'} w_p w_{p'} k_g(x^[p], x'^[p']).
// Patches are the valid (no padding) h x w windows at the given stride, ordered
// row-major over positions; a patch vector is row-major (di, dj, c).
// Parameters are [patch kernel parameters..., weight parameters...]; the weight
// parameters are P (learned), 1 (tied: one shared value for every patch) or 0
// (fixed at 1/P).  Full N x N2 matrices cost O(N N2 P^2 q) and are intended for
// tests and small N; training uses K_uf against inducing patches (Phase 1b).
class CConvKern : public CKern {
 public:
  enum WeightMode { WEIGHTS_LEARNED, WEIGHTS_TIED, WEIGHTS_FIXED };
  CConvKern();
  CConvKern(const CKern& patchKern, unsigned int imageH, unsigned int imageW,
            unsigned int channels, unsigned int patchH, unsigned int patchW,
            unsigned int stride = 1, WeightMode mode = WEIGHTS_LEARNED);
  CConvKern(const CConvKern&);
  CConvKern& operator=(const CConvKern&) = delete;
  ~CConvKern();
  CConvKern* clone() const { return new CConvKern(*this); }

  // Geometry and the narrow interface used by CInducingPatches.
  unsigned int numPatches() const { return P; }
  unsigned int patchDim() const { return patchH * patchW * channels; }
  unsigned int imageHeight() const { return imageH; }
  unsigned int imageWidth() const { return imageW; }
  unsigned int numChannels() const { return channels; }
  unsigned int getPatchHeight() const { return patchH; }
  unsigned int getPatchWidth() const { return patchW; }
  unsigned int getStride() const { return stride; }
  WeightMode getWeightMode() const { return mode; }
  const CKern& patchKernel() const { return *patch; }
  CKern& patchKernel() { return *patch; }
  const vector<double>& patchWeights() const { return w; }
  // CIP-0040 Phase 3: translation-insensitive kernel (Dutordoir et al., 2020),
  //   k(x, x') = sum_{p,p'} k_g(x^[p], x'^[p']) k_loc(l_p, l_p'),
  // with k_loc a squared-exponential kernel on patch locations l_p in [0,1]^2 (patch-grid
  // row and column, each scaled to [0,1]) and one extra parameter log(lengthscale).
  // Requires WEIGHTS_FIXED (the location kernel replaces the weights; k_loc == 1 recovers
  // the weighted kernel with tied weight 1).  Inducing pairs (patch, location) are handled
  // by CInducingPatches.  Weight-space windows are not defined (the response depends on
  // location) and throw.
  void enableLocation(double lengthscale);
  bool hasLocation() const { return locEnabled; }
  double locationLengthscale() const { return exp(locLogLs); }
  void patchLocation(unsigned int p, double& li, double& lj) const;
  // Xp is (N P) x q; row n*P+p is patch p of image n.
  void extractPatches(CMatrix& Xp, const CMatrix& X) const;

  // CIP-0040 Phase 1c: unbiased diagonal estimator.  With S >= 2 and S < P the
  // diagonal sum_{a,b} w_a w_b k_g(x^a, x^b) is estimated per image from S patches
  // drawn uniformly with replacement, using the off-diagonal (i != j) terms of
  // their S x S Gram matrix: a U-statistic, unbiased, O(S^2 q) rather than O(P^2 q).
  // Samples are a pure function of (seed, row of X, draw), so diagCompute and
  // getDiagGradParams agree for the same batch; call advanceDiagSeed() between
  // optimiser steps to draw fresh samples.  S = 0 (default) or S >= P is exact.
  // Not written to streams: a reloaded kernel is exact.
  void setDiagEstimator(unsigned int S, uint64_t seed = 0);
  unsigned int getDiagSamples() const { return diagSamples; }
  bool diagIsEstimated() const override { return diagSamples >= 2 && diagSamples < P; }
  void advanceDiagSeed() override { ++diagSeed; }

  // CIP-0040 Phase 2: weight-space inducing variables over filters.  Windows live in patch
  // space (V is M x (q+1)); K_fu[n,m] = sum_p w_p K_patch(x_n^[p], window m), one call of the
  // patch kernel's hook on the stacked patches.  Needs an MLP-family patch kernel.
  unsigned int wsDomainDim() const override { return patchDim(); }
  void wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                           const CMatrix& a, double s) const override;
  void wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu) const override;
  void wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const override;
  void wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                     const CMatrix& a, double s, const CMatrix& gKfu) const override;
  void wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                    const CMatrix& a, double s, const CMatrix& gKfu) const override;
  void wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                             const std::vector<unsigned int>& ks) const override;
  void wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                           const std::vector<unsigned int>& ks, const CMatrix& gKfu) const override;
  void wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                      const std::vector<unsigned int>& ks, const CMatrix& gKfu) const override;

  void setInitParam();
  double getVariance() const { return patch->getVariance(); }
  void setVariance(double val) { patch->setVariance(val); }
  void setParam(double val, unsigned int paramNo);
  double getParam(unsigned int paramNo) const;
  string getParamName(unsigned int paramNo) const;

  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void diagCompute(CMatrix& d, const CMatrix& X) const;
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void compute(CMatrix& K, const CMatrix& X) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const;
  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const;
  using CKern::compute;
  using CKern::getGradParams;

  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd,
                     bool regularise = true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd,
                     bool regularise = true) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad,
                         bool regularise = true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  // Input gradients are not needed while the convolutional kernel is a first layer.
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG = false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG = false) const;

  // Priors live on the patch kernel's parameters.
  void addPrior(CDist* prior, unsigned int index);
  void addPriorAt(CDist* prior, unsigned int index);
  bool paramHasPrior(unsigned int paramNo) const;
  double priorLogProb() const { return patch->priorLogProb(); }
  void addPriorGrad(CMatrix& g) const;

  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void configure(unsigned int H, unsigned int Wd, unsigned int C, unsigned int ph,
                 unsigned int pw, unsigned int st, WeightMode m);
  void rebuildParams();   // nParams, names, transforms from patch + weight mode
  void setWeightsFromParams();
  void imagePatches(CMatrix& Xn, const CMatrix& Xp, unsigned int n) const;
  double quadForm(const CMatrix& G) const;  // sum_{ab} A_ab G_ab for a P x P block
  // Pair coefficient: w_a w_b (weighted kernel) or k_loc(l_a, l_b) (location kernel), and its
  // derivative with respect to log(lengthscale) (zero without locations).
  double pairCoef(unsigned int a, unsigned int b) const
  { return locEnabled ? locA[a * P + b] : w[a] * w[b]; }
  double pairCoefLoc(unsigned int a, unsigned int b) const
  { return locEnabled ? locdA[a * P + b] : 0.0; }
  void refreshLocation();
  void rejectLocation(const char* what) const;
  unsigned int locParamIndex() const { return patch->getNumParams() + (unsigned int)wParams.size(); }
  // Stacked-patch helpers for the weight-space hooks.
  void expandKfuGrad(CMatrix& G, const CMatrix& gKfu) const;           // (N P) x M, w_p gKfu[n,m]
  void contractKp(CMatrix& Kfu, const CMatrix& Kp, unsigned int N) const;  // sum_p w_p Kp[nP+p, m]
  void addWeightGrad(CMatrix& g, const CMatrix& Kp, const CMatrix& gKfu) const;
  void sampleDiagPatches(CMatrix& Xs, std::vector<unsigned int>& idx, const CMatrix& Xp, unsigned int n, unsigned int seedRow) const;

  std::unique_ptr<CKern> patch;
  unsigned int imageH, imageW, channels, patchH, patchW, stride;
  unsigned int nPatchRows, nPatchCols, P;
  WeightMode mode;
  vector<double> w;        // effective weights, length P
  vector<double> wParams;  // parameter storage: P (learned), 1 (tied), 0 (fixed)
  bool locEnabled = false;
  double locLogLs = 0.0;
  vector<double> locA, locdA;  // P x P, row-major: k_loc and d k_loc / d log(lengthscale)
  unsigned int diagSamples = 0;  // 0: exact diagonal
  uint64_t diagSeed = 0;
};

// CIP-0048 Phase 1: first-order latent force covariance function (SIM / EQ_ODE1).
// Each output d in [0, outputDim) obeys
//   dy_d/dt = sum_{q=0}^{rank-1} W_{d,q} u_q(t - delay_d) - decay_d y_d(t), y_d(0) = 0,
// where u_q are independent zero-mean GPs with k_{u_q}(z, z') = exp(-(z - z')^2 / l_q^2).
// Inputs have 2 columns: column 0 is time t, column 1 is integer index i in [0, outputDim + rank):
//   0 <= i < outputDim       : observed output d = i
//   outputDim <= i < D + Q   : latent force q = i - outputDim.
// Parameter order: lengthscale[0..Q-1], decay[0..D-1], W[d*Q+q], delay[0..D-1].
class CSimKern: public CKern {
 public:
  CSimKern();
  CSimKern(unsigned int outputDim, unsigned int rank=1);
  CSimKern(const CMatrix& X, unsigned int outputDim, unsigned int rank=1);
  ~CSimKern();
  CSimKern(const CSimKern&);
  CSimKern* clone() const
  {
    return new CSimKern(*this);
  }
  unsigned int getOutputDim() const { return outputDim; }
  unsigned int getRank() const { return rank; }
  void setLengthscales(const CMatrix& lsIn);
  void setDecays(const CMatrix& decIn);
  void setW(const CMatrix& Win);
  void setDelays(const CMatrix& delayIn);
  const CMatrix& getLengthscales() const { return lengthscales; }
  const CMatrix& getDecays() const { return decays; }
  const CMatrix& getW() const { return W; }
  const CMatrix& getDelays() const { return delays; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int _indexOf(const CMatrix& X, unsigned int row) const;
  unsigned int outputDim;
  unsigned int rank;
  CMatrix lengthscales; // 1 x rank
  CMatrix decays;       // 1 x outputDim
  CMatrix W;            // outputDim x rank
  CMatrix delays;       // 1 x outputDim
};

// CIP-0048 Phase 2: second-order latent force covariance function (LFM / EQ_ODE2).
// Each output d in [0, outputDim) obeys
//   d^2 y_d / dt^2 + C_d (dy_d / dt) + B_d y_d(t) = sum_{q=0}^{rank-1} W_{d,q} u_q(t),
//   y_d(0) = 0, dy_d/dt(0) = 0,
// where u_q are independent zero-mean GPs with k_{u_q}(z, z') = exp(-(z - z')^2 / l_q^2).
// Covers underdamped (C^2 < 4B), critically damped (C^2 = 4B), and overdamped (C^2 > 4B).
// Inputs have 2 columns: column 0 is time t, column 1 is integer index i in [0, outputDim + rank):
//   0 <= i < outputDim       : observed output d = i
//   outputDim <= i < D + Q   : latent force q = i - outputDim.
// Parameter order: lengthscale[0..Q-1], C[0..D-1], B[0..D-1], W[d*Q+q].
class CLfmKern: public CKern {
 public:
  CLfmKern();
  CLfmKern(unsigned int outputDim, unsigned int rank=1);
  CLfmKern(const CMatrix& X, unsigned int outputDim, unsigned int rank=1);
  ~CLfmKern();
  CLfmKern(const CLfmKern&);
  CLfmKern* clone() const
  {
    return new CLfmKern(*this);
  }
  unsigned int getOutputDim() const { return outputDim; }
  unsigned int getRank() const { return rank; }
  void setLengthscales(const CMatrix& lsIn);
  void setC(const CMatrix& CIn);
  void setB(const CMatrix& BIn);
  void setW(const CMatrix& Win);
  const CMatrix& getLengthscales() const { return lengthscales; }
  const CMatrix& getC() const { return C; }
  const CMatrix& getB() const { return B; }
  const CMatrix& getW() const { return W; }
  double getVariance() const;
  void setVariance(double val);
  void setInitParam();
  double diagComputeElement(const CMatrix& X, unsigned int index) const;
  void setParam(double val, unsigned int paramNum);
  double getParam(unsigned int paramNum) const;
  void getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG=false) const;
  void getDiagGradX(CMatrix& g, const CMatrix& X, bool addG=false) const;
  double getWhite() const { return 0.0; }
  double computeElement(const CMatrix& X1, unsigned int index1,
                        const CMatrix& X2, unsigned int index2) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise=true) const;
  void getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  void getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise=true) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const;
  double getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);

 private:
  void _init();
  unsigned int _indexOf(const CMatrix& X, unsigned int row) const;
  unsigned int outputDim;
  unsigned int rank;
  CMatrix lengthscales; // 1 x rank
  CMatrix C;            // 1 x outputDim (damping)
  CMatrix B;            // 1 x outputDim (stiffness)
  CMatrix W;            // outputDim x rank
};

ostream& operator<<(ostream& os, const CKern& A);
void writeKernToStream(const CKern& kern, ostream& out);
CKern* readKernFromStream(istream& in);




#endif
