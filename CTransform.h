/* This file contains classes that enable non-linear transformation of parameters. This is so that in the space where these parameters are optimised they can be optimised in a unconstrained way, but in the real parameter space they are effectively constrained. The `right' way to do this is through constrained optimisation, but this approach allows for the use of simple, effective algorithms such as scaled conjugate gradient. One commonly used transformation is a log transformation of a positive parameter. 

16/3/2007 Added CExpTransform for performing logarithmic transformations of kernel parameters in line with the new default in the MATLAB optimi toolbox.

21/10/2005 More minor changes to do with removing redundant const modifiers.

20/10/2005 Changes from William V. Baxter for compilation under MSVC. The psoition of a couple of declarations has been changed and redundant consts have been removed.*/
#ifndef CTRANSFORM_H
#define CTRANSFORM_H

#include <cmath>
#include <string>
#include <vector>
#include "CMatrix.h"
#include "ndlutil.h"

using namespace std;

const double limVal=36;

class CDist;
class CTransform;

// CIP-005B Part 4 / CIP-005F Phase A: leaf descriptor matching GPy ParameterTree.Leaf.
// Values are a view into the owning paramBlock (offset + size), not a copy.
// Nested Node / flatten is CIP-005F Phase B.
struct CParamLeaf
{
  struct TransformAttach
  {
    const CTransform* transform;
    vector<unsigned int> localIndices;
  };
  struct PriorAttach
  {
    CDist* prior;
    vector<unsigned int> localIndices;
  };

  string name;
  vector<unsigned int> shape; // empty or {1} = scalar; e.g. {d}
  unsigned int offset = 0;    // flat index into the owning param block
  unsigned int size = 1;      // span in the block; product of shape, else 1
  vector<TransformAttach> transforms;
  vector<char> fixed;         // length size; char, not vector<bool>
  vector<PriorAttach> priors;

  unsigned int span() const
  {
    if(size > 0)
      return size;
    if(shape.empty())
      return 1;
    unsigned int s = 1;
    for(size_t i = 0; i < shape.size(); i++)
      s *= shape[i];
    return s;
  }
};

// CIP-005F Phase B: named nesting over the flat leaf list (GPy ParameterTree.Node).
// Children are in insertion (paramz / GPy) order. A node either holds nested
// nodes or leaf indices into the owner's paramLeaves.
struct CParamNode
{
  string name;
  vector<CParamNode> children;
  vector<unsigned int> leafIndices;
};

// This is a base class for non-linear variable transformation.
class CTransform 
{

 public:
  CTransform() 
  {
    transform = 0;
  }
  virtual ~CTransform() {}
  CTransform(const CTransform& rhs) : type(rhs.type) {}
  virtual CTransform* clone() const=0;
  virtual double atox(double x) const=0;
  virtual double xtoa(double x) const=0;
  virtual double gradfact(double x) const=0;
  // CIP-005B Phase 3: array forms over a contiguous range (in/out may alias).
  virtual void atox(CMatrix& out, const CMatrix& in) const
  {
    DIMENSIONMATCH(out.dimensionsMatch(in));
    for(unsigned int i = 0; i < in.getRows() * in.getCols(); i++)
      out.getVals()[i] = atox(in.getVals()[i]);
  }
  virtual void xtoa(CMatrix& out, const CMatrix& in) const
  {
    DIMENSIONMATCH(out.dimensionsMatch(in));
    for(unsigned int i = 0; i < in.getRows() * in.getCols(); i++)
      out.getVals()[i] = xtoa(in.getVals()[i]);
  }
  virtual void gradfact(CMatrix& out, const CMatrix& in) const
  {
    DIMENSIONMATCH(out.dimensionsMatch(in));
    for(unsigned int i = 0; i < in.getRows() * in.getCols(); i++)
      out.getVals()[i] = gradfact(in.getVals()[i]);
  }
  // CIP-003B: change-of-variables terms for sampling in the unconstrained
  // space a, where x = atox(a) is the constrained value (the argument here,
  // matching gradfact). The density of a is p_x(x(a)) |dx/da|, so
  //   logJacobian(x)     = log |dx/da|
  //   gradLogJacobian(x) = d/da log |dx/da|
  // Transforms that do not override these refuse rather than silently
  // sampling the wrong density.
  virtual double logJacobian(double x) const
  {
    throw ndlexceptions::NotImplementedError("logJacobian not implemented for transform type " + getType());
  }
  virtual double gradLogJacobian(double x) const
  {
    throw ndlexceptions::NotImplementedError("gradLogJacobian not implemented for transform type " + getType());
  }
  // True if the image of atox is bounded on both sides, so that a flat
  // prior over the constrained value is still proper.
  virtual bool isBounded() const
  {
    return false;
  }
  virtual void setType(const string name) 
  {
    type = name;
  }
  virtual string getType() const 
  {
    return type;
  }
  static CTransform* defaultPositive();
  static CTransform* defaultZeroOne();
  static CTransform* getNewTransformPointer(const string transformType);
 
 private:
  string type;
 protected:
  bool transform;
  #ifndef SWIG 
  // swig gives an error here
  const static double eps;
  #else 
  static double eps;
  #endif
};

// This transform transforms from real to positive numbers.
class CExpTransform : public CTransform  
{
 public:
  CExpTransform();
 CExpTransform(const CExpTransform& rhs) : CTransform(rhs), transform(rhs.transform) {}
  CTransform* clone() const {return new CExpTransform(*this);}
  double atox(double a) const;
  double xtoa(double x) const;
  double gradfact(double x) const;
  double logJacobian(double x) const;
  double gradLogJacobian(double x) const;
  
 private:
  bool transform;

};
// CIP-003B: x = exp(-a). Describes a variance x whose optimiser parameter is
// a = log(beta) = -log(x), as in the sparse approximations that optimise the
// noise precision. Used by the sampler only; it is not a streamed type.
class CReciprocalExpTransform : public CTransform  
{
 public:
  CReciprocalExpTransform();
  CReciprocalExpTransform(const CReciprocalExpTransform& rhs) : CTransform(rhs) {}
  CTransform* clone() const {return new CReciprocalExpTransform(*this);}
  double atox(double a) const;
  double xtoa(double x) const;
  double gradfact(double x) const;
  double logJacobian(double x) const;
  double gradLogJacobian(double x) const;
};
// This transform transforms from real to positive numbers.
class CNegLogLogitTransform : public CTransform  
{
 public:
  CNegLogLogitTransform();
 CNegLogLogitTransform(const CNegLogLogitTransform& rhs) : CTransform(rhs), transform(rhs.transform) {}
  CTransform* clone() const {return new CNegLogLogitTransform(*this);}
  double atox(double a) const;
  double xtoa(double x) const;
  double gradfact(double x) const;
  double logJacobian(double x) const;
  double gradLogJacobian(double x) const;
  
 private:
  bool transform;

};
class CLinearTransform : public CTransform  
{
 public:
  CLinearTransform()
  {
    transform = 1;
    setType("linear");
    m = 1.0;
    c = 0.0;
  }
 CLinearTransform(const CLinearTransform& rhs) : CTransform(rhs), transform(rhs.transform), m(rhs.m), c(rhs.c) {}
  CTransform* clone() const {return new CLinearTransform(*this);}
  
  double atox(double a) const
  {
    return (a-c)/m;
  }
  double xtoa(double x) const 
  {
    return m*x+c;
  }
  double gradfact(double x) const
  {
    return 1/m;
  }
  double logJacobian(double x) const
  {
    return -log(fabs(m));
  }
  double gradLogJacobian(double x) const
  {
    return 0.0;
  }
  void setM(double val)
  {
    m = val;
  }
  double getM() const
  {
    return m;
  }
  void setC(double val)
  {
    c = val;
  }
  double getC() const
  {
    return c;
  }
 private:
  bool transform;
  double m;
  double c;

};

// This transformation goes from real numbers to the range [0->1]
class CSigmoidTransform : public CTransform  
{
 public:
  CSigmoidTransform();  
 CSigmoidTransform(const CSigmoidTransform& rhs) : CTransform(rhs), transform(rhs.transform) {}
  CTransform* clone() const {return new CSigmoidTransform(*this);}
  double atox(double a) const;
  double xtoa(double x) const;
  double gradfact(double x) const;
  double logJacobian(double x) const;
  double gradLogJacobian(double x) const;
  bool isBounded() const {return true;}
  
 private:
  bool transform;
  
};

// CIP-004D: Logistic transformation from real numbers to (lower, upper).
// x = lower + (upper - lower) * sigmoid(a).
class CBoundedTransform : public CTransform
{
 public:
  CBoundedTransform(double lower, double upper);
  CBoundedTransform(const CBoundedTransform& rhs)
    : CTransform(rhs), lower(rhs.lower), upper(rhs.upper) {}
  CTransform* clone() const { return new CBoundedTransform(*this); }
  double atox(double a) const;
  double xtoa(double x) const;
  double gradfact(double x) const;
  double logJacobian(double x) const;
  double gradLogJacobian(double x) const;
  bool isBounded() const { return true; }
  double getLower() const { return lower; }
  double getUpper() const { return upper; }

 private:
  double lower;
  double upper;
};

// A class for storing the parameter transformations.
// Owns the CTransform* entries (from getNewTransformPointer / stream load).
// Do not register the same pointer at multiple indices without cloning.
class CParamTransforms : public CMatInterface, public CStreamInterface
{
  
 public:
  CParamTransforms() {}
  ~CParamTransforms()
  {
    clearTransforms();
  }
  CParamTransforms(const CParamTransforms&) = delete;
  CParamTransforms& operator=(const CParamTransforms&) = delete;
  string getType() const
  { 
    return "transforms";
  }
  string getBaseType() const
  {
    return "transforms";
  }
  bool equals(const CParamTransforms& transforms) const;
  void display(ostream& out) const;
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
#ifdef _NDLMATLAB
  mxArray* toMxArray() const;
  void fromMxArray(const mxArray* transformArray);
#endif
  void addTransform(const CTransform* trans, unsigned int index) 
  {
    transIndex.push_back(index);
    transforms.push_back(trans);
  }

  void clearTransforms() 
  {
    for(size_t i = 0; i < transforms.size(); i++)
      delete transforms[i];
    transIndex.clear();
    transforms.clear();
  }
  inline string getTransformType(unsigned int ind) const 
  {
    BOUNDCHECK(ind<getNumTransforms());
    return transforms[ind]->getType();
  }
  inline unsigned int getTransformIndex(unsigned int ind) const 
  {
    BOUNDCHECK(ind<getNumTransforms());
    return transIndex[ind];
  }
  inline unsigned int getNumTransforms() const 
  {
    return transforms.size();
  }

  vector<const CTransform*> transforms;
  vector<unsigned int> transIndex;
};




// This is an abstract base class for making the parameters of a class transformable.
class CTransformable 
{

 public:

  // these are the pure virtual functions.
  // Own transforms allocated via addTransform/defaultPositive/getNewTransformPointer.
  // Classes that only *borrow* transforms (CComponentKern, CConvKern) must
  // unlinkTransforms() in their destructor body before base destruction.
  // Do not call clearTransforms() here: it may sync leaves via getNumParams()
  // after the most-derived class is already destroyed (pure virtual).
  virtual ~CTransformable()
  {
    for(size_t i = 0; i < transArray.transforms.size(); i++)
      delete transArray.transforms[i];
    transArray.transforms.clear();
    transArray.transIndex.clear();
  }
  virtual unsigned int getNumParams() const=0;
  virtual double getParam(unsigned int paramNo) const=0;
  virtual void setParam(double val, unsigned int paramNo)=0;
  virtual void getGradParams(CMatrix& g) const=0;

  // these are default implementations.
  virtual void getParams(CMatrix& params) const 
  {
    if(params.getRows()!=1)
      throw ndlexceptions::RuntimeError("getParams(): Dimension match check failed, numbers of rows should be 1, currently it is " + ndlstrutil::itoa(params.getRows()));
    if(params.getCols()!=getNumParams())
      throw ndlexceptions::RuntimeError("getParams(): Dimension match check failed, numbers of columns should be " + ndlstrutil::itoa(getNumParams()) + ", currently it is " + ndlstrutil::itoa(params.getRows()));
    // CIP-005B: prefer contiguous block when active (block copy, no per-i virtual).
    if(paramBlockActive())
    {
      params.copy(paramBlock);
      return;
    }
    for(unsigned int i=0; i<params.getCols(); i++)
      params.setVal(getParam(i), i);
  }
  virtual void setParams(const CMatrix& params) 
  {
    if(params.getRows()!=1)
      throw ndlexceptions::RuntimeError("setParams(): Dimension match check failed, numbers of rows should be 1, currently it is " + ndlstrutil::itoa(params.getRows()));
    if(params.getCols()!=getNumParams())
      throw ndlexceptions::RuntimeError("setParams(): Dimension match check failed, numbers of columns should be " + ndlstrutil::itoa(getNumParams()) + ", currently it is " + ndlstrutil::itoa(params.getRows()));
    if(paramBlockActive())
    {
      paramBlock.copy(params);
      for(unsigned int i=0; i<params.getCols(); i++)
        setParam(params.getVal(i), i);
      onParamsChanged();
      return;
    }
    for(unsigned int i=0; i<params.getCols(); i++)
      setParam(params.getVal(i), i);
  }
  
  virtual double getTransParam(unsigned int paramNo) const 
  {
    BOUNDCHECK(paramNo<getNumParams());
    double param = getParam(paramNo);
    vector<unsigned int>::const_iterator pos = find(transArray.transIndex.begin(), 
					   transArray.transIndex.end(), 
					   paramNo);
    if(pos == transArray.transIndex.end())
      return param;
    else 
    {
      unsigned int ind = pos - transArray.transIndex.begin();
      return transArray.transforms[ind]->xtoa(param);
    }
  }
  virtual void getTransParams(CMatrix& transParam) const 
  {
    if(transParam.getRows()!=1)
      throw ndlexceptions::RuntimeError("getTransParams(): Dimension match check failed, numbers of rows should be 1, currently it is " + ndlstrutil::itoa(transParam.getRows()));
    if(transParam.getCols()!=getNumParams())
      throw ndlexceptions::RuntimeError("getTransParams(): Dimension match check failed, numbers of columns should be " + ndlstrutil::itoa(getNumParams()) + ", currently it is " + ndlstrutil::itoa(transParam.getRows()));
    getParams(transParam);
    double val;
    for(unsigned int i=0; i<transArray.transIndex.size(); i++) {
      val=transParam.getVal(transArray.transIndex[i]);
      transParam.setVal(transArray.transforms[i]->xtoa(val), transArray.transIndex[i]);
    }  
  }
  virtual void setTransParam(double val, unsigned int paramNo) 
  {
    BOUNDCHECK(paramNo<getNumParams());
    // this casting is required under solaris for some reason
    vector<unsigned int>::iterator pos=find(transArray.transIndex.begin(), 
					    transArray.transIndex.end(), 
					    paramNo);
    if(pos==transArray.transIndex.end())
      setParam(val, paramNo);
    else {
      unsigned int ind = pos - transArray.transIndex.begin();
      setParam(transArray.transforms[ind]->atox(val), paramNo);
    }
  }
  virtual void setTransParams(const CMatrix& transParam) 
  {
    if(transParam.getRows()!=1)
      throw ndlexceptions::RuntimeError("setTransParams(): Dimension match check failed, numbers of rows should be 1, currently it is " + ndlstrutil::itoa(transParam.getRows()));
    if(transParam.getCols()!=getNumParams())
      throw ndlexceptions::RuntimeError("setTransParams(): Dimension match check failed, numbers of columns should be " + ndlstrutil::itoa(getNumParams()) + ", currently it is " + ndlstrutil::itoa(transParam.getRows()));
    CMatrix param(transParam);
    double val = 0.0;
    for(unsigned int i=0; i<transArray.transIndex.size(); i++) 
    {
      val = param.getVal(transArray.transIndex[i]);
      param.setVal(transArray.transforms[i]->atox(val), transArray.transIndex[i]);
    }
    setParams(param);
  }
  virtual void getGradTransParams(CMatrix& g) const 
  {
    if(g.getRows()!=1)
      throw ndlexceptions::RuntimeError("getGradTransParams(): Dimension match check failed, numbers of rows should be 1, currently it is " + ndlstrutil::itoa(g.getRows()));
    if(g.getCols()!=getNumParams())
      throw ndlexceptions::RuntimeError("getGradTransParams(): Dimension match check failed, numbers of columns should be " + ndlstrutil::itoa(getNumParams()) + ", currently it is " + ndlstrutil::itoa(g.getRows()));
    getGradParams(g);
    double val;
    double param;
    for(size_t i=0; i<transArray.transIndex.size(); i++) 
    {
      val=g.getVal(transArray.transIndex[i]);
      param=getParam(transArray.transIndex[i]);
      g.setVal(val*transArray.transforms[i]->gradfact(param), transArray.transIndex[i]);
    }  
  }
  
  // CIP-003B: transform attached to parameter paramNo, or null if none.
  const CTransform* getParamTransform(unsigned int paramNo) const
  {
    for(size_t i=0; i<transArray.transIndex.size(); i++)
      if(transArray.transIndex[i]==paramNo)
        return transArray.transforms[i];
    return 0;
  }
  // These are non-modifiable methods.
  inline unsigned int getNumTransforms() const 
  {
    return transArray.getNumTransforms();
  }
  inline const CTransform* getTransform(unsigned int ind) const 
  {
    
    BOUNDCHECK(ind<getNumTransforms());
    return transArray.transforms[ind];
  }
  inline string getTransformType(unsigned int ind) const 
  {
    return transArray.getTransformType(ind);
  }
  inline unsigned int getTransformIndex(unsigned int ind) const 
  {
    return transArray.getTransformIndex(ind);
  }
  inline double getTransformGradFact(double val, unsigned int ind) const 
  {
    return transArray.transforms[ind]->gradfact(val);
  }
  void addTransform(const CTransform* trans, unsigned int index) 
  {
    BOUNDCHECK(index<getNumParams());
    transArray.addTransform(trans, index);
    if(paramLeavesCoverBlock())
      syncParamLeavesFromIndexLists();
  }

  // Remove transform entries for paramNo. If destroy is true, delete the
  // CTransform objects (unique ownership). If false, only unlink pointers
  // (used when a parent compound shares transforms with child kernels).
  void removeTransformsAt(unsigned int paramNo, bool destroy=true)
  {
    BOUNDCHECK(paramNo<getNumParams());
    for(size_t i=0; i<transArray.transIndex.size(); )
    {
      if(transArray.transIndex[i]==paramNo)
      {
        if(destroy)
          delete transArray.transforms[i];
        transArray.transforms.erase(transArray.transforms.begin()+static_cast<long>(i));
        transArray.transIndex.erase(transArray.transIndex.begin()+static_cast<long>(i));
      }
      else
        ++i;
    }
    if(paramLeavesCoverBlock())
      syncParamLeavesFromIndexLists();
  }

  // Delete transforms for parameters that no longer exist (after nParams fell).
  void removeStaleTransforms()
  {
    for(size_t i=0; i<transArray.transIndex.size(); )
    {
      if(transArray.transIndex[i]>=getNumParams())
      {
        delete transArray.transforms[i];
        transArray.transforms.erase(transArray.transforms.begin()+static_cast<long>(i));
        transArray.transIndex.erase(transArray.transIndex.begin()+static_cast<long>(i));
      }
      else
        ++i;
    }
  }

  // Replace (or clear, if trans is null) the transform for a parameter index.
  void replaceTransform(const CTransform* trans, unsigned int paramNo)
  {
    removeTransformsAt(paramNo, true);
    if(trans!=0)
      addTransform(trans, paramNo);
  }

  void clearTransforms() 
  {
    for(size_t i = 0; i<transArray.transforms.size(); i++)
      delete transArray.transforms[i];
    transArray.transIndex.clear();
    transArray.transforms.clear();
    if(paramLeavesCoverBlock())
      syncParamLeavesFromIndexLists();
  }

  // Drop transform pointer lists without deleting (compound rebuild).
  void unlinkTransforms()
  {
    transArray.transIndex.clear();
    transArray.transforms.clear();
  }

  // CIP-005B Part 4: optional contiguous parameter block + leaf descriptors.
  // When paramBlockActive(), getParams/setParams prefer the block; subclasses
  // still implement getParam/setParam until fully migrated.
  bool paramBlockActive() const { return paramBlock.getCols() == getNumParams() && paramBlock.getRows() == 1; }
  const CMatrix& getParamBlock() const { return paramBlock; }
  CMatrix& getParamBlock() { return paramBlock; }
  const vector<CParamLeaf>& getParamLeaves() const { return paramLeaves; }
  vector<CParamLeaf>& getParamLeaves() { return paramLeaves; }
  void clearParamLeaves() { paramLeaves.clear(); paramRoot = CParamNode(); }
  void addParamLeaf(const CParamLeaf& leaf) { paramLeaves.push_back(leaf); }
  bool paramLeavesCoverBlock() const;
  // Fill size / transforms / fixed from transArray and the fix mask.
  // CKern overrides this to attach priors from CRegularisable.
  virtual void syncParamLeavesFromIndexLists();
  void setParamFixed(unsigned int index, bool val);
  bool isParamFixed(unsigned int index) const;
  const CParamNode& getParamRoot() const { return paramRoot; }
  void rebuildParamTree(const string& rootName);
  bool findParamLeaf(unsigned int globalIndex, unsigned int& leafIndex, unsigned int& local) const;
  void setParamTreeTie(unsigned int memberIndex, unsigned int ownerIndex);
  void clearParamTreeTies();
  bool isParamTreeFollower(unsigned int index) const;
  int paramTreeOwner(unsigned int index) const;
  void flattenParamTree(CMatrix& out) const;
  void unflattenParamTree(const CMatrix& opt);
  // Allocate 1×nParams block from virtual getParam (not getParams: that prefers
  // the block once sized and would self-copy before fields are loaded).
  void syncParamBlockFromParams()
  {
    const unsigned int n = getNumParams();
    paramBlock.resize(1, n);
    for(unsigned int i = 0; i < n; i++)
      paramBlock.setVal(getParam(i), i);
  }
  virtual void onParamsChanged() {}

#ifdef _NDLMATLAB
  mxArray* transformsToMxArray() const 
  {
    return transArray.toMxArray();
  }
  void transformsFromMxArray(const mxArray* matlabArray)  
  {
    transArray.fromMxArray(matlabArray);
  }
#endif
 private:
  CParamTransforms transArray;
  CMatrix paramBlock;
  vector<CParamLeaf> paramLeaves;
  vector<char> paramFixed;
  CParamNode paramRoot;
  vector<int> paramTieOwner;

};


#endif 

