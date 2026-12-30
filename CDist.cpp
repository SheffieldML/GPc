#include "CDist.h"
#include <limits>

namespace {
const double kPi = 3.14159265358979323846;
}


void CDist::writeParamsToStream(ostream& out) const
{
  // Match CKern/CNoise: readers expect baseType/type before parameters.
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
}
void CDist::readParamsFromStream(istream& in)
{
  // baseType/type are consumed by readDistFromStream (and by fromStream
  // callers that peel them first). Do not re-read here.
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars==getNumParams())
    setParams(par);
  else
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
}
bool CDist::equals(const CDist& dist, double tol) const
{
  if(getType()!=dist.getType())
    return false;
  if(getNumParams()!=dist.getNumParams())
    return false;
  CMatrix params(1, getNumParams());
  getParams(params);
  CMatrix distParams(1, getNumParams());
  dist.getParams(distParams);
  if(!params.equals(distParams, tol))
    return false;
  return true;
}

#ifdef _NDLMATLAB
mxArray* CDist::toMxArray() const
{
  size_t dims[1];
  dims[0] = 1;
  const char *fieldNames[] = {"type", "transforms"};
  mxArray* matlabArray = mxCreateStructArray(1, dims, 2, fieldNames);
    
  // type field.
  const char *typeName[1];
  string ty=getType();
  typeName[0] = ty.c_str();
  mxSetField(matlabArray, 0, "type", 
	     mxCreateCharMatrixFromStrings(1, typeName));
  
  // transforms field.
  mxSetField(matlabArray, 0, "transforms", transformsToMxArray());
  
  // Class specific code.
  addParamToMxArray(matlabArray);
  return matlabArray;

}
void CDist::fromMxArray(const mxArray* matlabArray) 
{
  string mxType = mxArrayExtractStringField(matlabArray, "type");
  if(mxType!=getType())
  {
    throw ndlexceptions::FileReadError("Error mismatch between saved type, " + mxType + ", and Class type, " + getType() + ".");
  }
  mxArray* transformArray = mxArrayExtractMxArrayField(matlabArray, "transforms");
  // transforms field.
  transformsFromMxArray(transformArray);
  extractParamFromMxArray(matlabArray);
}
void CDist::extractParamFromMxArray(const mxArray* matlabArray)
{
  nParams = mxArrayExtractIntField(matlabArray, "nParams");
  string pName;
  for(unsigned int i=0; i<nParams; i++)
    {
      pName=getParamName(i);
      setParam(mxArrayExtractDoubleField(matlabArray, pName), i);  
    }
}
void CDist::addParamToMxArray(mxArray* matlabArray) const
{
  mxAddField(matlabArray, "nParams");
  mxSetField(matlabArray, 0, "nParams", convertMxArray((double)nParams));
  string pName;
  for(unsigned int i=0; i<nParams; i++)
    {      
      pName = getParamName(i);
      mxAddField(matlabArray, pName.c_str());      
      mxSetField(matlabArray, 0, pName.c_str(), convertMxArray(getParam(i))); 
    }
}
#endif /* _NDLMATLAB*/
CGaussianDist::CGaussianDist()
{
  _init();
  setInitParam();
}
CGaussianDist::CGaussianDist(const CGaussianDist& dist) : precision(dist.precision)
{
  _init();
}
CGaussianDist::~CGaussianDist()
{
}
// Gaussian prior.
void CGaussianDist::setParam(double val, unsigned int index)
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    precision = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  } 
}
double CGaussianDist::getParam(unsigned int index) const
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    return precision;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CGaussianDist::_init()
{
  setNumParams(1);
  setType("gaussian");
  setName("Gaussian prior");
  setParamName("precision", 0);
  addTransform(new CNegLogLogitTransform, 0);
}
void CGaussianDist::setInitParam()
{
  precision = 1.0;
}
double CGaussianDist::logProb(double x) const
{
  return -0.5*precision*x*x -0.5*(ndlutil::LOGTWOPI - log(precision));
}
double CGaussianDist::getGradInput(double x) const
{
  return -precision*x;
}

// Gamma prior.
CGammaDist::CGammaDist()
{
  _init();
  setInitParam();
}
CGammaDist::CGammaDist(const CGammaDist& dist) : a(dist.a), b(dist.b)
{
  _init();
}
CGammaDist::~CGammaDist()
{
}
void CGammaDist::setParam( double val,  unsigned int index)
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    a = val;
    break;
  case 1:
    b = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CGammaDist::getParam(unsigned int index) const
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    return a;
  case 1:
    return b;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CGammaDist::_init()
{
  setNumParams(2);  
  setType("gamma");
  setName("gamma prior");
  setParamName("a", 0);
  addTransform(new CNegLogLogitTransform, 0);
  setParamName("b", 1);
  addTransform(new CNegLogLogitTransform, 1);
}
void CGammaDist::setInitParam()
{
  a=1e-6;
  b=1e-6;
}
double CGammaDist::logProb(double x) const
{
  return a*log(b) - ndlutil::gammaln(a) + ndlutil::xlogy(a-1.0,x)-b*x;  
}
double CGammaDist::getGradInput(double x) const
{
  return (a-1.0)/x - b;
}

// Prior on y = x^(-c) of the stored parameter x (CIP-003B).
CPowerViewDist::CPowerViewDist() : c(0.5)
{
  inner.reset(new CGammaDist());
  _init();
}
CPowerViewDist::CPowerViewDist(CDist* in, double exponent) : inner(in), c(exponent)
{
  if(!inner)
    throw ndlexceptions::Error("CPowerViewDist needs an inner distribution.");
  if(!(c>0.0))
    throw ndlexceptions::Error("CPowerViewDist needs a positive exponent.");
  _init();
}
CPowerViewDist::CPowerViewDist(const CPowerViewDist& dist) : inner(dist.inner->clone()), c(dist.c)
{
  _init();
}
CPowerViewDist::~CPowerViewDist()
{
}
void CPowerViewDist::_init()
{
  setNumParams(1+inner->getNumParams());
  setType("powerview");
  setName("prior on x^(-c)");
  setParamName("exponent", 0);
  for(unsigned int i=0; i<inner->getNumParams(); i++)
    setParamName(inner->getParamName(i), i+1);
}
void CPowerViewDist::setInitParam()
{
  c=0.5;
  inner->setInitParam();
}
double CPowerViewDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index<getNumParams());
  return index==0 ? c : inner->getParam(index-1);
}
void CPowerViewDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index<getNumParams());
  if(index==0)
    c=val;
  else
    inner->setParam(val, index-1);
}
double CPowerViewDist::logProb(double x) const
{
  const double y=pow(x, -c);
  return inner->logProb(y)+log(c)-(c+1.0)*log(x);
}
double CPowerViewDist::getGradInput(double x) const
{
  const double y=pow(x, -c);
  return inner->getGradInput(y)*(-c*y/x)-(c+1.0)/x;
}
void CPowerViewDist::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "exponent", c);
  writeDistToStream(*inner, out);
}
void CPowerViewDist::readParamsFromStream(istream& in)
{
  c=readDoubleFromStream(in, "exponent");
  inner.reset(readDistFromStream(in));
  _init();
}

// Prior on y = s*x of the stored parameter x (CIP-0070).
CScaleViewDist::CScaleViewDist() : inner(new CGammaDist()), s(1.0)
{
  _init();
}
CScaleViewDist::CScaleViewDist(CDist* in, double scale) : inner(in), s(scale)
{
  if(!inner)
    throw ndlexceptions::Error("CScaleViewDist needs an inner distribution.");
  if(!(s>0.0))
    throw ndlexceptions::Error("CScaleViewDist needs a positive scale.");
  _init();
}
CScaleViewDist::CScaleViewDist(const CScaleViewDist& dist) : inner(dist.inner->clone()), s(dist.s)
{
  _init();
}
CScaleViewDist::~CScaleViewDist()
{
}
void CScaleViewDist::_init()
{
  setNumParams(1+inner->getNumParams());
  setType("scaleview");
  setName("prior on scale*x");
  setParamName("scale", 0);
  for(unsigned int i=0; i<inner->getNumParams(); i++)
    setParamName(inner->getParamName(i), i+1);
}
void CScaleViewDist::setInitParam()
{
  s=1.0;
  inner->setInitParam();
}
double CScaleViewDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index<getNumParams());
  return index==0 ? s : inner->getParam(index-1);
}
void CScaleViewDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index<getNumParams());
  if(index==0)
    s=val;
  else
    inner->setParam(val, index-1);
}
double CScaleViewDist::logProb(double x) const
{
  return inner->logProb(s*x)+log(s);
}
double CScaleViewDist::getGradInput(double x) const
{
  return s*inner->getGradInput(s*x);
}
void CScaleViewDist::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "scale", s);
  writeDistToStream(*inner, out);
}
void CScaleViewDist::readParamsFromStream(istream& in)
{
  s=readDoubleFromStream(in, "scale");
  inner.reset(readDistFromStream(in));
  _init();
}

// Wang's unusual prior from the GPDM thesis.
CWangDist::CWangDist()
{
  _init();
  setInitParam();
}
CWangDist::CWangDist(const CWangDist& dist) : M(dist.M)
{
  _init();
}
CWangDist::~CWangDist()
{
}
void CWangDist::setParam( double val,  unsigned int index)
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    M = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CWangDist::getParam(unsigned int index) const
{
  
  BOUNDCHECK(index<getNumParams());
  switch(index)
  {
  case 0:
    return M;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CWangDist::_init()
{
  setType("wang");
  setName("Wang's GPDM prior");
  setNumParams(1);  
  setParamName("M", 0);
  addTransform(new CNegLogLogitTransform, 0);
}
void CWangDist::setInitParam()
{
  M=1;
}
double CWangDist::logProb(double x) const
{
  return -M*log(x);
}
double CWangDist::getGradInput(double x) const
{
  return -M/x;
}

// CIP-004D: General-mean Gaussian prior N(mu, sigma^2).
CNormalDist::CNormalDist(double m, double s) : mu(m), sigma(s)
{
  if(!(sigma > 0.0))
    throw ndlexceptions::Error("CNormalDist requires sigma > 0");
  _init();
}
CNormalDist::CNormalDist(const CNormalDist& dist) : mu(dist.mu), sigma(dist.sigma)
{
  _init();
}
void CNormalDist::_init()
{
  setNumParams(2);
  setType("normal");
  setName("Normal prior");
  setParamName("mu", 0);
  setParamName("sigma", 1);
  addTransform(new CNegLogLogitTransform, 1);
}
void CNormalDist::setInitParam()
{
  mu = 0.0;
  sigma = 1.0;
}
double CNormalDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return index == 0 ? mu : sigma;
}
void CNormalDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(index == 0)
    mu = val;
  else
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CNormalDist requires sigma > 0");
    sigma = val;
  }
}
double CNormalDist::logProb(double x) const
{
  double s2 = sigma * sigma;
  double d = x - mu;
  return -0.5 * (ndlutil::LOGTWOPI + log(s2)) - 0.5 * (d * d) / s2;
}
double CNormalDist::getGradInput(double x) const
{
  return -(x - mu) / (sigma * sigma);
}

// CIP-004D: Log-Gaussian prior LogN(mu, sigma^2).
CLogGaussianDist::CLogGaussianDist(double m, double s) : mu(m), sigma(s)
{
  if(!(sigma > 0.0))
    throw ndlexceptions::Error("CLogGaussianDist requires sigma > 0");
  _init();
}
CLogGaussianDist::CLogGaussianDist(const CLogGaussianDist& dist) : mu(dist.mu), sigma(dist.sigma)
{
  _init();
}
void CLogGaussianDist::_init()
{
  setNumParams(2);
  setType("loggaussian");
  setName("Log-Gaussian prior");
  setParamName("mu", 0);
  setParamName("sigma", 1);
  addTransform(new CNegLogLogitTransform, 1);
}
void CLogGaussianDist::setInitParam()
{
  mu = 0.0;
  sigma = 1.0;
}
double CLogGaussianDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return index == 0 ? mu : sigma;
}
void CLogGaussianDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(index == 0)
    mu = val;
  else
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CLogGaussianDist requires sigma > 0");
    sigma = val;
  }
}
double CLogGaussianDist::logProb(double x) const
{
  double s2 = sigma * sigma;
  double lx = log(x);
  double d = lx - mu;
  return -0.5 * (ndlutil::LOGTWOPI + log(s2)) - 0.5 * (d * d) / s2 - lx;
}
double CLogGaussianDist::getGradInput(double x) const
{
  double s2 = sigma * sigma;
  return -((log(x) - mu) / s2 + 1.0) / x;
}

// CIP-004D: Half-Student-t prior HalfT(A, nu) on x > 0.
CHalfTDist::CHalfTDist(double aVal, double nuVal) : A(aVal), nu(nuVal)
{
  if(!(A > 0.0) || !(nu > 0.0))
    throw ndlexceptions::Error("CHalfTDist requires A > 0 and nu > 0");
  _init();
}
CHalfTDist::CHalfTDist(const CHalfTDist& dist) : A(dist.A), nu(dist.nu)
{
  _init();
}
void CHalfTDist::_init()
{
  setNumParams(2);
  setType("halft");
  setName("Half-t prior");
  setParamName("A", 0);
  addTransform(new CNegLogLogitTransform, 0);
  setParamName("nu", 1);
  addTransform(new CNegLogLogitTransform, 1);
}
void CHalfTDist::setInitParam()
{
  A = 1.0;
  nu = 1.0;
}
double CHalfTDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return index == 0 ? A : nu;
}
void CHalfTDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(!(val > 0.0))
    throw ndlexceptions::Error("CHalfTDist requires positive parameters");
  if(index == 0)
    A = val;
  else
    nu = val;
}
double CHalfTDist::logProb(double x) const
{
  if(!(x > 0.0))
    return 0.0;
  double c = log(2.0) + ndlutil::gammaln(0.5 * (nu + 1.0)) - ndlutil::gammaln(0.5 * nu)
    - 0.5 * log(kPi * nu) - log(A);
  double r = x / A;
  return c - 0.5 * (nu + 1.0) * log(1.0 + (r * r) / nu);
}
double CHalfTDist::getGradInput(double x) const
{
  if(!(x > 1e-6))
    return 0.0;
  return -(nu + 1.0) * x / (nu * A * A + x * x);
}

// CIP-004D: Inverse-Gamma prior IG(a, b) on x > 0.
CInverseGammaDist::CInverseGammaDist(double aVal, double bVal) : a(aVal), b(bVal)
{
  if(!(a > 0.0) || !(b > 0.0))
    throw ndlexceptions::Error("CInverseGammaDist requires a > 0 and b > 0");
  _init();
}
CInverseGammaDist::CInverseGammaDist(const CInverseGammaDist& dist) : a(dist.a), b(dist.b)
{
  _init();
}
void CInverseGammaDist::_init()
{
  setNumParams(2);
  setType("invgamma");
  setName("Inverse-Gamma prior");
  setParamName("a", 0);
  addTransform(new CNegLogLogitTransform, 0);
  setParamName("b", 1);
  addTransform(new CNegLogLogitTransform, 1);
}
void CInverseGammaDist::setInitParam()
{
  a = 1.0;
  b = 1.0;
}
double CInverseGammaDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return index == 0 ? a : b;
}
void CInverseGammaDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(!(val > 0.0))
    throw ndlexceptions::Error("CInverseGammaDist requires positive parameters");
  if(index == 0)
    a = val;
  else
    b = val;
}
double CInverseGammaDist::logProb(double x) const
{
  return a * log(b) - ndlutil::gammaln(a) - (a + 1.0) * log(x) - b / x;
}
double CInverseGammaDist::getGradInput(double x) const
{
  return -(a + 1.0) / x + b / (x * x);
}

// CIP-004D: Uniform prior U(lower, upper).
CUniformDist::CUniformDist(double lo, double hi) : lower(lo), upper(hi)
{
  if(!(lower < upper))
    throw ndlexceptions::Error("CUniformDist requires lower < upper");
  _init();
}
CUniformDist::CUniformDist(const CUniformDist& dist) : lower(dist.lower), upper(dist.upper)
{
  _init();
}
void CUniformDist::_init()
{
  setNumParams(2);
  setType("uniform");
  setName("Uniform prior");
  setParamName("lower", 0);
  setParamName("upper", 1);
}
void CUniformDist::setInitParam()
{
  lower = 0.0;
  upper = 1.0;
}
double CUniformDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return index == 0 ? lower : upper;
}
void CUniformDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(index == 0)
    lower = val;
  else
    upper = val;
}
double CUniformDist::logProb(double x) const
{
  if(x >= lower && x <= upper)
    return -log(upper - lower);
  return -std::numeric_limits<double>::infinity();
}
double CUniformDist::getGradInput(double x) const
{
  return 0.0;
}

// CIP-004D: Exponential prior Exp(l) on x > 0.
CExponentialDist::CExponentialDist(double lVal) : l(lVal)
{
  if(!(l > 0.0))
    throw ndlexceptions::Error("CExponentialDist requires l > 0");
  _init();
}
CExponentialDist::CExponentialDist(const CExponentialDist& dist) : l(dist.l)
{
  _init();
}
void CExponentialDist::_init()
{
  setNumParams(1);
  setType("exponential");
  setName("Exponential prior");
  setParamName("l", 0);
  addTransform(new CNegLogLogitTransform, 0);
}
void CExponentialDist::setInitParam()
{
  l = 1.0;
}
double CExponentialDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  return l;
}
void CExponentialDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(!(val > 0.0))
    throw ndlexceptions::Error("CExponentialDist requires l > 0");
  l = val;
}
double CExponentialDist::logProb(double x) const
{
  return log(l) - l * x;
}
double CExponentialDist::getGradInput(double x) const
{
  return -l;
}

// CIP-004D: Student-t prior t(mu, sigma, nu).
CStudentTDist::CStudentTDist(double m, double s, double n) : mu(m), sigma(s), nu(n)
{
  if(!(sigma > 0.0) || !(nu > 0.0))
    throw ndlexceptions::Error("CStudentTDist requires sigma > 0 and nu > 0");
  _init();
}
CStudentTDist::CStudentTDist(const CStudentTDist& dist) : mu(dist.mu), sigma(dist.sigma), nu(dist.nu)
{
  _init();
}
void CStudentTDist::_init()
{
  setNumParams(3);
  setType("studentt");
  setName("Student-t prior");
  setParamName("mu", 0);
  setParamName("sigma", 1);
  addTransform(new CNegLogLogitTransform, 1);
  setParamName("nu", 2);
  addTransform(new CNegLogLogitTransform, 2);
}
void CStudentTDist::setInitParam()
{
  mu = 0.0;
  sigma = 1.0;
  nu = 1.0;
}
double CStudentTDist::getParam(unsigned int index) const
{
  BOUNDCHECK(index < getNumParams());
  if(index == 0) return mu;
  if(index == 1) return sigma;
  return nu;
}
void CStudentTDist::setParam(double val, unsigned int index)
{
  BOUNDCHECK(index < getNumParams());
  if(index == 0)
    mu = val;
  else if(index == 1)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CStudentTDist requires sigma > 0");
    sigma = val;
  }
  else
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CStudentTDist requires nu > 0");
    nu = val;
  }
}
double CStudentTDist::logProb(double x) const
{
  double c = ndlutil::gammaln(0.5 * (nu + 1.0)) - ndlutil::gammaln(0.5 * nu)
    - 0.5 * log(kPi * nu) - log(sigma);
  double z = (x - mu) / sigma;
  return c - 0.5 * (nu + 1.0) * log(1.0 + (z * z) / nu);
}
double CStudentTDist::getGradInput(double x) const
{
  double d = x - mu;
  return -(nu + 1.0) * d / (nu * sigma * sigma + d * d);
}

// CIP-004D: Multivariate Gaussian prior N(mu, var).
CMvGaussianDist::CMvGaussianDist() : mu(1, 1), var(1, 1), invVar(1, 1), constant(0.0)
{
  mu.setVal(0.0, 0, 0);
  var.setVal(1.0, 0, 0);
  _init();
  updateInv();
}
CMvGaussianDist::CMvGaussianDist(const CMatrix& muIn, const CMatrix& varIn)
  : mu(muIn), var(varIn), invVar(varIn.getRows(), varIn.getCols()), constant(0.0)
{
  unsigned int d = mu.getRows() * mu.getCols();
  if(var.getRows() != d || var.getCols() != d)
    throw ndlexceptions::Error("CMvGaussianDist: var must be (D x D) matching mu length D");
  _init();
  updateInv();
}
CMvGaussianDist::CMvGaussianDist(const CMvGaussianDist& dist)
  : mu(dist.mu), var(dist.var), invVar(dist.invVar), constant(dist.constant)
{
  _init();
}
void CMvGaussianDist::_init()
{
  setNumParams(0);
  setType("mvgaussian");
  setName("Multivariate Gaussian prior");
}
void CMvGaussianDist::setInitParam()
{
  mu.resize(1, 1);
  mu.setVal(0.0, 0, 0);
  var.resize(1, 1);
  var.setVal(1.0, 0, 0);
  updateInv();
}
void CMvGaussianDist::updateInv()
{
  unsigned int d = var.getRows();
  CMatrix L(var);
  L.chol("U");
  double logDet = 0.0;
  for(unsigned int i = 0; i < d; i++)
    logDet += 2.0 * log(L.getVal(i, i));
  invVar.resize(d, d);
  invVar.pdinv(L);
  constant = -0.5 * (double(d) * ndlutil::LOGTWOPI + logDet);
}
double CMvGaussianDist::getParam(unsigned int index) const
{
  throw ndlexceptions::Error("CMvGaussianDist has no scalar parameters.");
}
void CMvGaussianDist::setParam(double val, unsigned int index)
{
  throw ndlexceptions::Error("CMvGaussianDist has no scalar parameters.");
}
double CMvGaussianDist::logProb(double val) const
{
  CMatrix x(1, 1);
  x.setVal(val, 0, 0);
  return logProb(x);
}
double CMvGaussianDist::getGradInput(double val) const
{
  CMatrix x(1, 1), g(1, 1);
  x.setVal(val, 0, 0);
  const_cast<CMvGaussianDist*>(this)->getGradInputs(g, x);
  return g.getVal(0, 0);
}
double CMvGaussianDist::logProb(const CMatrix& x) const
{
  unsigned int d = var.getRows();
  DIMENSIONMATCH(x.getRows() * x.getCols() == d);
  std::vector<double> diff(d);
  for(unsigned int i = 0; i < d; i++)
    diff[i] = x.getVal(i) - mu.getVal(i);
  double quad = 0.0;
  for(unsigned int i = 0; i < d; i++)
    for(unsigned int j = 0; j < d; j++)
      quad += diff[i] * invVar.getVal(i, j) * diff[j];
  return constant - 0.5 * quad;
}
void CMvGaussianDist::getGradInputs(CMatrix& g, const CMatrix& x)
{
  unsigned int d = var.getRows();
  DIMENSIONMATCH(x.getRows() * x.getCols() == d);
  DIMENSIONMATCH(g.getRows() == x.getRows() && g.getCols() == x.getCols());
  std::vector<double> diff(d);
  for(unsigned int i = 0; i < d; i++)
    diff[i] = x.getVal(i) - mu.getVal(i);
  for(unsigned int i = 0; i < d; i++)
  {
    double s = 0.0;
    for(unsigned int j = 0; j < d; j++)
      s += invVar.getVal(i, j) * diff[j];
    g.setVal(-s, i);
  }
}
void CMvGaussianDist::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  mu.toStream(out);
  var.toStream(out);
}
void CMvGaussianDist::readParamsFromStream(istream& in)
{
  mu.fromStream(in);
  var.fromStream(in);
  updateInv();
}

#ifdef _NDLMATLAB
mxArray* CParamPriors::toMxArray() const
{
  size_t dims[1];
  // dists field.
  const char *transFieldNames[] = {"index", "type"};
  dims[0]=getNumDists();
  mxArray* distsArray = mxCreateStructArray(1, dims, 2, transFieldNames);
  CMatrix ind(1, 1);
  const char *compType[1];
  string trType;
  for(unsigned int i=0; i<getNumDists(); i++)
  {
    ind.setVals((double)(getDistIndex(i)+1));
    mxSetField(distsArray, i, "index", ind.toMxArray());
    trType = getDistType(i);
    compType[0] = trType.c_str();
    mxSetField(distsArray, i, "type", 
	       mxCreateCharMatrixFromStrings(1, compType));
  }
  return distsArray;
}
void CParamPriors::fromMxArray(const mxArray* distArray)
{
  unsigned int numDists = mxGetNumberOfElements(distArray);
  string distType;
  vector<unsigned int> distIndex;
  unsigned int counter = 0;
  for(unsigned int i=0; i<numDists; i++)
  {
    distType=mxArrayExtractStringField(distArray, "type", i);
    distIndex=mxArrayExtractVectorUintField(distArray, "index", i);
    for(unsigned int j=0; j<distIndex.size(); j++)
    {
      counter++;
      if(distType=="gamma")
	addDist(new CGammaDist, distIndex[j]-1);
      else if(distType=="wang")
	addDist(new CWangDist, distIndex[j]-1);
      else if(distType=="gaussian")
	addDist(new CGaussianDist, distIndex[j]-1);
      else
	throw ndlexceptions::NotImplementedError("Dist type " + distType + " is currently not implemented.");
    }
  }    
}

#endif

void writeDistToStream(const CDist& dist, ostream& out)
{
  dist.toStream(out);
}
CDist* readDistFromStream(istream& in)
{
  double ver = CStreamInterface::readVersionFromStream(in); 
  string tbaseType = CStreamInterface::getBaseTypeStream(in);
  if(tbaseType != "dist")
    throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, dist.");
  CDist* pdist;

  string type = CStreamInterface::getTypeStream(in);
  if(type=="gaussian")
    pdist = new CGaussianDist();
  else if(type=="gamma")
    pdist = new CGammaDist();
  else if(type=="wang")
    pdist = new CWangDist();
  else if(type=="powerview")
    pdist = new CPowerViewDist();
  else if(type=="scaleview")
    pdist = new CScaleViewDist();
  else if(type=="normal")
    pdist = new CNormalDist();
  else if(type=="loggaussian")
    pdist = new CLogGaussianDist();
  else if(type=="halft")
    pdist = new CHalfTDist();
  else if(type=="invgamma")
    pdist = new CInverseGammaDist();
  else if(type=="uniform")
    pdist = new CUniformDist();
  else if(type=="exponential")
    pdist = new CExponentialDist();
  else if(type=="studentt")
    pdist = new CStudentTDist();
  else if(type=="mvgaussian")
    pdist = new CMvGaussianDist();
  else
    throw ndlexceptions::StreamFormatError("type", "Unknown distribution type " + type + ".");
  pdist->readParamsFromStream(in);  
  return pdist;
}
