#include "CKern.h"
#include "CSde.h"
#include <complex>
#include <cmath>
#include <vector>
#ifdef GPC_OPENMP
#include <omp.h>
#endif

using namespace std;

// CIP-0025 / CIP-002D QW5: prefer GEMM distance when input dim is large enough
// that dgemm amortises, or when the block is large (sparse K_uf at q=2).
// Small n,q keep the scalar path (CIP-0025 knee: n≈100, q<8).
static const unsigned int kGemmDistMinQ = 8;
static const unsigned int kGemmDistMinNM = 256;

static bool useGemmDistance(unsigned int q, unsigned int inputDim,
                            bool defaultActive, unsigned int nRows,
                            unsigned int nCols)
{
  if(!defaultActive || q != inputDim)
    return false;
  if(q >= kGemmDistMinQ)
    return true;
  return nRows * nCols >= kGemmDistMinNM;
}

namespace {

enum LeafConv {
  LEAF_NATIVE = 0,
  LEAF_RBF_LENGTHSCALE = 1,
  LEAF_EXP_LENGTHSCALE = 2,
  LEAF_MLP_VARIANCE = 3
};

// GPy's MLP covariance is (2/pi)*variance*asin(...). GPc, like GPmat, stores the
// factor of the arcsine itself, so GPy's variance is pi/2 times the stored one.
const double MLP_VARIANCE_SCALE = M_PI/2.0;

double toGpyValue(double native, LeafConv conv)
{
  switch(conv)
  {
  case LEAF_RBF_LENGTHSCALE:
    if(!(native>0.0))
      throw ndlexceptions::Error("inverseWidth must be positive to convert to lengthscale.");
    return 1.0/std::sqrt(native);
  case LEAF_EXP_LENGTHSCALE:
    if(!(native>0.0))
      throw ndlexceptions::Error("inverseWidth must be positive to convert to lengthscale.");
    return 1.0/native;
  case LEAF_MLP_VARIANCE:
    return MLP_VARIANCE_SCALE*native;
  case LEAF_NATIVE:
  default:
    return native;
  }
}

double fromGpyValue(double gpy, LeafConv conv)
{
  switch(conv)
  {
  case LEAF_RBF_LENGTHSCALE:
    if(!(gpy>0.0))
      throw ndlexceptions::Error("lengthscale must be positive.");
    return 1.0/(gpy*gpy);
  case LEAF_EXP_LENGTHSCALE:
    if(!(gpy>0.0))
      throw ndlexceptions::Error("lengthscale must be positive.");
    return 1.0/gpy;
  case LEAF_MLP_VARIANCE:
    return gpy/MLP_VARIANCE_SCALE;
  case LEAF_NATIVE:
  default:
    return gpy;
  }
}

bool typesCompatible(const string& type, const string& name)
{
  if(name==type)
    return true;
  if((type=="matern32" || type=="matern32ard") && (name=="Mat32" || name=="matern32" || name=="matern32ard"))
    return true;
  if((type=="matern52" || type=="matern52ard") && (name=="Mat52" || name=="matern52" || name=="matern52ard"))
    return true;
  if((type=="exp" || type=="sde_exp")
     && (name=="Exponential" || name=="exp" || name=="sde_Exponential" || name=="sde_exp"))
    return true;
  if((type=="ratquad" || type=="ratquadard") && (name=="RatQuad" || name=="ratquad"))
    return true;
  if((type=="lin" || type=="linard") && (name=="linear" || name=="lin"))
    return true;
  if(type=="stdperiodic" && (name=="std_periodic" || name=="stdperiodic"))
    return true;
  if(type=="cosine" && (name=="Cosine" || name=="cosine"))
    return true;
  if(type=="sinc" && (name=="Sinc" || name=="sinc"))
    return true;
  if((type=="expquadcosine") && (name=="ExpQuadCosine" || name=="expquadcosine"))
    return true;
  if(type=="brownian" && (name=="Brownian" || name=="brownian"))
    return true;
  if((type=="ibrownian" || type=="integratedbrownian")
     && (name=="IntegratedBrownian" || name=="ibrownian" || name=="integratedbrownian"))
    return true;
  if((type=="rbf" || type=="rbfard") && name=="rbf")
    return true;
  if(type=="eq" && (name=="ExpQuad" || name=="eq" || name=="expquad"))
    return true;
  if((type=="mlp" || type=="mlpard") && name=="mlp")
    return true;
  if((type=="relu" || type=="reluard") && (name=="relu" || name=="ReLU"))
    return true;
  if((type=="arccos" || type=="arccosine") && (name=="ArcCosine" || name=="arccos" || name=="arccosine"))
    return true;
  if(type=="poly" && name=="poly")
    return true;
  if(type=="white" && name=="white")
    return true;
  if(type=="bias" && name=="bias")
    return true;
  if(type=="coregionalize" && name=="coregionalize")
    return true;
  if(type=="wienervelocity" && (name=="WienerVelocity" || name=="wienervelocity"))
    return true;
  if(type=="fixed" && (name=="fixed" || name=="Fixed"))
    return true;
  if(type=="precomputed" && (name=="precomputed" || name=="Precomputed"))
    return true;
  if(type=="whitehetero" && (name=="white_hetero" || name=="whitehetero"))
    return true;
  if(type=="periodicexp" && (name=="PeriodicExponential" || name=="periodic_exponential"))
    return true;
  if(type=="periodicmatern32" && (name=="PeriodicMatern32" || name=="periodic_matern32"))
    return true;
  if(type=="periodicmatern52" && (name=="PeriodicMatern52" || name=="periodic_matern52"))
    return true;
  if(type=="aperiodicmatern32" && (name=="AperiodicMatern32" || name=="aperiodic_Matern32"))
    return true;
  if(type=="aperiodicmatern52" && (name=="AperiodicMatern52" || name=="aperiodic_Matern52"))
    return true;
  if(type=="spline" && (name=="Spline" || name=="spline"))
    return true;
  if(type=="trunclinear" && (name=="TruncLinear" || name=="trunclinear"))
    return true;
  if(type=="trunclinearinf" && (name=="TruncLinear_inf" || name=="trunclinearinf"))
    return true;
  if(type=="polybasis" && (name=="PolynomialBasisFuncKernel" || name=="polybasis"))
    return true;
  if(type=="linslopebasis" && (name=="LinearSlopeBasisFuncKernel" || name=="linslopebasis"))
    return true;
  if(type=="changepointbasis" && (name=="ChangePointBasisFuncKernel" || name=="changepointbasis"))
    return true;
  if(type=="domain" && (name=="DomainKernel" || name=="domain"))
    return true;
  if(type=="logisticbasis" && (name=="LogisticBasisFuncKernel" || name=="logisticbasis"))
    return true;
  if(type=="symmetric" && (name=="Symmetric" || name=="symmetric"))
    return true;
  if(type=="gridrbf" && (name=="GridRBF" || name=="gridrbf" || name=="gridRBF"))
    return true;
  if(type=="split" && (name=="SplitKern" || name=="split"))
    return true;
  if(type=="detime" && (name=="DEtime" || name=="DiffGenomeKern" || name=="detime"))
    return true;
  if(type=="integral" && (name=="Integral" || name=="integral"))
    return true;
  if(type=="integrallimits" && (name=="Integral_Limits" || name=="integrallimits"))
    return true;
  if(type=="mdintegrallimits" && (name=="Multidimensional_Integral_Limits" || name=="mdintegrallimits"))
    return true;
  if(type=="diff" && (name=="DiffKern" || name=="diff"))
    return true;
  if(type=="independ" && (name=="IndependentOutputs" || name=="independ"))
    return true;
  if(type=="hierarchy" && (name=="Hierarchical" || name=="hierarchy"))
    return true;
  if(type=="multioutput" && (name=="MultioutputKern" || name=="multioutput"))
    return true;
  if(type=="multioutputderiv" && (name=="MultioutputDerivativeKern" || name=="multioutputderiv"))
    return true;
  if(type=="ode_uy" && (name=="ODE_UY" || name=="ode_uy"))
    return true;
  if(type=="ode_uyc" && (name=="ODE_UYC" || name=="ode_uyc"))
    return true;
  if(type=="ode_st" && (name=="ODE_st" || name=="ode_st"))
    return true;
  if(type=="ode_t" && (name=="ODE_t" || name=="ode_t"))
    return true;
  if(type=="linfull" && (name=="LinearFull" || name=="linear_full"))
    return true;
  return false;
}

} // namespace

string CKern::gpyComponentName() const
{
  const string t = getType();
  if(t=="matern32" || t=="matern32ard") return "Mat32";
  if(t=="matern52" || t=="matern52ard") return "Mat52";
  if(t=="exp") return "Exponential";
  if(t=="ratquad" || t=="ratquadard") return "RatQuad";
  if(t=="lin" || t=="linard") return "linear";
  if(t=="stdperiodic") return "std_periodic";
  if(t=="cosine") return "Cosine";
  if(t=="sinc") return "Sinc";
  if(t=="expquadcosine") return "ExpQuadCosine";
  if(t=="brownian") return "Brownian";
  if(t=="ibrownian" || t=="integratedbrownian") return "IntegratedBrownian";
  if(t=="wienervelocity") return "WienerVelocity";
  if(t=="whitehetero") return "white_hetero";
  if(t=="periodicexp") return "PeriodicExponential";
  if(t=="periodicmatern32") return "PeriodicMatern32";
  if(t=="periodicmatern52") return "PeriodicMatern52";
  if(t=="aperiodicmatern32") return "AperiodicMatern32";
  if(t=="aperiodicmatern52") return "AperiodicMatern52";
  if(t=="linfull") return "LinearFull";
  if(t=="spline") return "Spline";
  if(t=="trunclinear") return "TruncLinear";
  if(t=="trunclinearinf") return "TruncLinear_inf";
  if(t=="polybasis") return "PolynomialBasisFuncKernel";
  if(t=="linslopebasis") return "LinearSlopeBasisFuncKernel";
  if(t=="changepointbasis") return "ChangePointBasisFuncKernel";
  if(t=="domain") return "DomainKernel";
  if(t=="logisticbasis") return "LogisticBasisFuncKernel";
  if(t=="symmetric") return "Symmetric";
  if(t=="gridrbf") return "GridRBF";
  if(t=="split") return "SplitKern";
  if(t=="detime") return "DEtime";
  if(t=="integral") return "Integral";
  if(t=="integrallimits") return "Integral_Limits";
  if(t=="mdintegrallimits") return "Multidimensional_Integral_Limits";
  if(t=="diff") return "DiffKern";
  if(t=="independ") return "IndependentOutputs";
  if(t=="hierarchy") return "Hierarchical";
  if(t=="multioutput") return "MultioutputKern";
  if(t=="multioutputderiv") return "MultioutputDerivativeKern";
  if(t=="ode_uy") return "ODE_UY";
  if(t=="ode_uyc") return "ODE_UYC";
  if(t=="ode_st") return "ODE_st";
  if(t=="ode_t") return "ODE_t";
  if(t=="sim") return "eq_ode1";
  if(t=="lfm") return "eq_ode2";
  if(t=="rbfard") return "rbf";
  if(t=="eq") return "ExpQuad";
  if(t=="mlpard") return "mlp";
  if(t=="relu" || t=="reluard") return "relu";
  if(t=="poly" || t=="polyard") return "poly";
  if(t=="arccos" || t=="arccosine") return "ArcCosine";
  return t;
}

namespace {

string canonicalLeafName(const CKern& kern, unsigned int index)
{
  BOUNDCHECK(index<kern.getNumParams());
  const string native = kern.getParamName(index);
  const string t = kern.getType();
  if(native=="inverseWidth")
    return "lengthscale";
  if(native=="lengthScale")
    return "lengthscale";
  if(t=="poly" || t=="polyard")
  {
    if(native=="weightVariance")
      return "scale";
    if(native=="biasVariance")
      return "bias";
  }
  if(native=="weightVariance")
    return "weight_variance";
  if(native=="biasVariance")
    return "bias_variance";
  if(native=="alpha" && (t=="ratquad" || t=="ratquadard" || t=="sde_ratquad"))
    return "power";
  if(native=="inputScale")
  {
    unsigned int k=0;
    for(unsigned int j=0; j<index; j++)
    {
      if(kern.getParamName(j)=="inputScale")
        k++;
    }
    return string("inputScale_")+ndlstrutil::itoa(k);
  }
  // Disambiguate duplicate identical native names (besides inputScale).
  unsigned int prior=0;
  for(unsigned int j=0; j<index; j++)
  {
    if(kern.getParamName(j)==native)
      prior++;
  }
  if(prior>0)
    return native+string("_")+ndlstrutil::itoa(prior);
  return native;
}

bool matchAtomicLeaf(const CKern& kern, unsigned int index, const string& leaf, LeafConv& conv)
{
  const string native = kern.getParamName(index);
  const string canon = canonicalLeafName(kern, index);
  const string t = kern.getType();

  if(leaf=="inv_lengthscale" && native=="inverseWidth")
  {
    conv = LEAF_NATIVE;
    return true;
  }
  if(leaf=="lengthscale" && native=="inverseWidth")
  {
    // CExpKern and CIP-004B CSdeExpKern store inverseWidth = 1/ℓ (not 1/ℓ²).
    if(kern.lengthscalePower(index)==1.0)
      conv = LEAF_EXP_LENGTHSCALE;
    else
      conv = LEAF_RBF_LENGTHSCALE; // rbf / rbfard / sde_rbf shared width
    return true;
  }
  if((leaf==canon || leaf==native) && kern.pathScale(index)!=1.0)
  {
    conv = LEAF_MLP_VARIANCE;
    return true;
  }
  if(leaf==canon || leaf==native)
  {
    conv = LEAF_NATIVE;
    return true;
  }
  if(native=="lengthScale" && leaf=="lengthscale")
  {
    conv = LEAF_NATIVE;
    return true;
  }
  if(native=="weightVariance" && leaf=="weight_variance")
  {
    conv = LEAF_NATIVE;
    return true;
  }
  if(native=="biasVariance" && leaf=="bias_variance")
  {
    conv = LEAF_NATIVE;
    return true;
  }
  if(native=="alpha" && leaf=="power" && (t=="ratquad" || t=="ratquadard" || t=="sde_ratquad"))
  {
    conv = LEAF_NATIVE;
    return true;
  }
  return false;
}

void resolveAtomicPath(const CKern& kern, const string& path, unsigned int& index, LeafConv& conv)
{
  if(path.find('.')!=string::npos)
    throw ndlexceptions::Error("Path '"+path+"' has a component prefix but kernel '"+kern.getType()+"' is not compound.");
  unsigned int matches=0;
  unsigned int found=0;
  LeafConv foundConv=LEAF_NATIVE;
  for(unsigned int i=0; i<kern.getNumParams(); i++)
  {
    LeafConv c=LEAF_NATIVE;
    if(matchAtomicLeaf(kern, i, path, c))
    {
      matches++;
      found=i;
      foundConv=c;
    }
  }
  if(matches==0)
    throw ndlexceptions::Error("Unknown parameter path '"+path+"' for kernel '"+kern.getType()+"'.");
  if(matches>1)
    throw ndlexceptions::Error("Ambiguous parameter path '"+path+"' for kernel '"+kern.getType()+"'.");
  index=found;
  conv=foundConv;
}

} // namespace

vector<string> CKern::paramPaths() const
{
  vector<string> paths;
  paths.reserve(getNumParams());
  for(unsigned int i=0; i<getNumParams(); i++)
    paths.push_back(canonicalLeafName(*this, i));
  return paths;
}

unsigned int CKern::paramIndex(const string& path) const
{
  unsigned int index=0;
  LeafConv conv=LEAF_NATIVE;
  resolveAtomicPath(*this, path, index, conv);
  return index;
}

double CKern::getByPath(const string& path) const
{
  unsigned int index=0;
  LeafConv conv=LEAF_NATIVE;
  resolveAtomicPath(*this, path, index, conv);
  return toGpyValue(getParam(index), conv);
}

void CKern::setByPath(const string& path, double val)
{
  unsigned int index=0;
  LeafConv conv=LEAF_NATIVE;
  resolveAtomicPath(*this, path, index, conv);
  setParam(fromGpyValue(val, conv), index);
}

void CKern::constrainPositive(const string& path)
{
  replaceTransform(CTransform::defaultPositive(), paramIndex(path));
}

void CKern::constrainZeroOne(const string& path)
{
  const unsigned int index=paramIndex(path);
  if(pathScale(index)!=1.0)
    constrainBounded(path, 0.0, 1.0);
  else
    replaceTransform(CTransform::defaultZeroOne(), index);
}

void CKern::constrainBounded(const string& path, double lower, double upper)
{
  unsigned int index=0;
  LeafConv conv=LEAF_NATIVE;
  resolveAtomicPath(*this, path, index, conv);
  double lo = lower;
  double hi = upper;
  if(conv == LEAF_MLP_VARIANCE)
  {
    lo = fromGpyValue(lower, conv);
    hi = fromGpyValue(upper, conv);
  }
  else if(conv != LEAF_NATIVE)
  {
    if(!(lower > 0.0) || !(lower < upper))
      throw ndlexceptions::Error("constrainBounded on lengthscale requires 0 < lower < upper");
    lo = fromGpyValue(upper, conv);
    hi = fromGpyValue(lower, conv);
  }
  CBoundedTransform* tr = new CBoundedTransform(lo, hi);
  replaceTransform(tr, index);
  double cur = getParam(index);
  double margin = 1e-6 * (hi - lo);
  if(cur <= lo || cur >= hi)
    setParam(0.5 * (lo + hi), index);
  else if(cur < lo + margin)
    setParam(lo + margin, index);
  else if(cur > hi - margin)
    setParam(hi - margin, index);
}

void CKern::constrainNone(const string& path)
{
  replaceTransform(0, paramIndex(path));
}

string CComponentKern::componentPathLabel(unsigned int componentIndex) const
{
  BOUNDCHECK(componentIndex<components.size());
  const string base = components[componentIndex]->gpyComponentName();
  unsigned int prior=0;
  for(unsigned int j=0; j<componentIndex; j++)
  {
    if(components[j]->gpyComponentName()==base)
      prior++;
  }
  if(prior==0)
    return base;
  return base+string("_")+ndlstrutil::itoa(prior);
}

void CArdKern::initScaleTransforms(unsigned int firstScale)
{
  removeStaleTransforms();
  vector<bool> has(getNumParams(), false);
  for(unsigned int t=0; t<getNumTransforms(); t++)
    has[getTransformIndex(t)] = true;
  for(unsigned int i=firstScale; i<firstScale+getInputDim(); i++)
    if(!has[i])
      addTransform(CTransform::defaultZeroOne(), i);
}

void CComponentKern::syncTransformsFromComponents()
{
  unlinkTransforms();
  unsigned int offset=0;
  for(size_t i=0; i<components.size(); i++)
  {
    for(unsigned int j=0; j<components[i]->getNumTransforms(); j++)
      addTransform(components[i]->getTransform(j), components[i]->getTransformIndex(j)+offset);
    offset+=components[i]->getNumParams();
  }
}

void CComponentKern::collectPriors(unsigned int offset, vector<pair<unsigned int, CDist*> >& out) const
{
  unsigned int start = offset;
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->collectPriors(start, out);
    start += components[i]->getNumParams();
  }
}

void CComponentKern::addPriorGrad(CMatrix& g) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    const unsigned int n = components[i]->getNumParams();
    if(n==0)
      continue;
    CMatrix sub(1, n);
    sub.zeros();
    components[i]->addPriorGrad(sub);
    for(unsigned int j = 0; j < n; j++)
      g.addVal(sub.getVal(j), start + j);
    start += n;
  }
}

string CKern::getSampleParamName(unsigned int index) const
{
  if(getParamName(index)=="inverseWidth")
    return "inv_lengthscale";
  return canonicalLeafName(*this, index);
}

CDist* CKern::addPriorInPathUnits(CDist* prior, unsigned int index, const string& path)
{
  const string suffix=".lengthscale";
  const string plain=(path.compare(0, 5, "kern.")==0) ? path.substr(5) : path;
  const bool nameIsLengthscale=(plain=="lengthscale")
    || (plain.size()>suffix.size() && plain.compare(plain.size()-suffix.size(), suffix.size(), suffix)==0);
  const double c=lengthscalePower(index);
  if(nameIsLengthscale && c>0.0)
    prior=new CPowerViewDist(prior, c); // takes ownership of the inner prior
  else if(pathScale(index)!=1.0)
    prior=new CScaleViewDist(prior, pathScale(index));
  addPriorAt(prior, index);
  return prior;
}

double CKern::lengthscalePower(unsigned int index) const
{
  const CKern& owner = paramOwner(index);
  if(&owner!=this)
    return owner.lengthscalePower(index);
  if(getParamName(index)!="inverseWidth")
    return 0.0;
  const string t = getType();
  return (t=="exp" || t=="sde_exp") ? 1.0 : 0.5;
}

double CKern::pathValue(unsigned int index) const
{
  const double c = lengthscalePower(index);
  if(!(c>0.0))
    return pathScale(index)*getParam(index);
  return c==0.5 ? 1.0/std::sqrt(getParam(index)) : std::pow(getParam(index), -c);
}

double CKern::pathGradFactor(unsigned int index) const
{
  // stored = lengthscale^(-1/c), or value/pathScale.
  const double c = lengthscalePower(index);
  return c>0.0 ? -getParam(index)/(c*pathValue(index)) : 1.0/pathScale(index);
}

double CKern::pathScale(unsigned int index) const
{
  const CKern& owner = paramOwner(index);
  if(&owner!=this)
    return owner.pathScale(index);
  const string t = getType();
  return ((t=="mlp" || t=="mlpard") && getParamName(index)=="variance") ? MLP_VARIANCE_SCALE : 1.0;
}

double CComponentKern::pathScale(unsigned int paramNo) const
{
  unsigned int start=0;
  for(size_t i=0; i<components.size(); i++)
  {
    const unsigned int end=start+components[i]->getNumParams();
    if(paramNo<end)
      return components[i]->pathScale(paramNo-start);
    start=end;
  }
  return 1.0;
}

double CComponentKern::lengthscalePower(unsigned int paramNo) const
{
  unsigned int start=0;
  for(size_t i=0; i<components.size(); i++)
  {
    const unsigned int end=start+components[i]->getNumParams()-1;
    if(paramNo<=end)
      return components[i]->lengthscalePower(paramNo-start);
    start=end+1;
  }
  return 0.0;
}

string CComponentKern::getSampleParamName(unsigned int paramNo) const
{
  unsigned int start=0;
  for(size_t i=0; i<components.size(); i++)
  {
    const unsigned int end=start+components[i]->getNumParams()-1;
    if(paramNo<=end)
      return componentPathLabel(static_cast<unsigned int>(i))+string(".")+components[i]->getSampleParamName(paramNo-start);
    start=end+1;
  }
  return "";
}

string CComponentKern::getParamName(unsigned int paramNo) const
{
  unsigned int start=0;
  unsigned int end=0;
  for(size_t i=0; i<components.size(); i++)
  {
    end=start+components[i]->getNumParams()-1;
    if(paramNo<=end)
    {
      const unsigned int local=paramNo-start;
      return componentPathLabel(static_cast<unsigned int>(i))+string(".")+canonicalLeafName(*components[i], local);
    }
    start=end+1;
  }
  return "";
}

vector<string> CComponentKern::paramPaths() const
{
  vector<string> paths;
  for(size_t i=0; i<components.size(); i++)
  {
    const string label=componentPathLabel(static_cast<unsigned int>(i));
    vector<string> childPaths=components[i]->paramPaths();
    for(size_t j=0; j<childPaths.size(); j++)
      paths.push_back(label+string(".")+childPaths[j]);
  }
  return paths;
}

namespace {

// Strip a redundant own-type prefix only (GPy `sum.rbf…` on a cmpnd root,
// `tensor.rbf…` on a tensor root). Do not strip when `tensor` / `cmpnd` is a
// child component label of a parent compound — e.g. ICM+indexwhite paths
// `tensor.rbf.lengthscale` on the outer cmpnd.
void stripOwnCompoundPrefix(const CComponentKern& self, string& path)
{
  const string t = self.getType();
  if(t=="cmpnd" || t=="sum")
  {
    if(path.compare(0, 4, "sum.")==0)
      path = path.substr(4);
    else if(path.compare(0, 6, "cmpnd.")==0)
      path = path.substr(6);
  }
  else if(t=="tensor")
  {
    if(path.compare(0, 7, "tensor.")==0)
      path = path.substr(7);
  }
}

} // namespace

unsigned int CComponentKern::findComponent(const string& comp) const
{
  unsigned int matches=0;
  unsigned int found=0;
  for(size_t i=0; i<components.size(); i++)
  {
    const string label=componentPathLabel(static_cast<unsigned int>(i));
    bool hit=(comp==label);
    if(!hit && typesCompatible(components[i]->getType(), comp))
    {
      unsigned int prior=0;
      for(size_t j=0; j<i; j++)
        if(components[j]->gpyComponentName()==components[i]->gpyComponentName())
          prior++;
      // Bare type/GPy name matches only the first instance; use rbf_1 for later ones.
      if(prior==0)
        hit=true;
    }
    if(hit)
    {
      matches++;
      found=static_cast<unsigned int>(i);
    }
  }
  if(matches==0)
    throw ndlexceptions::Error("Unknown component '"+comp+"'.");
  if(matches>1)
    throw ndlexceptions::Error("Ambiguous component '"+comp+"'.");
  return found;
}

void CComponentKern::splitComponentPath(const string& path, unsigned int& componentIndex, string& leaf) const
{
  string p=path;
  stripOwnCompoundPrefix(*this, p);
  const size_t dot=p.find('.');
  if(dot==string::npos || dot+1>=p.size())
    throw ndlexceptions::Error("Compound kernel path '"+path+"' must be component.leaf.");
  componentIndex=findComponent(p.substr(0, dot));
  leaf=p.substr(dot+1);
}

unsigned int CComponentKern::paramIndex(const string& path) const
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  unsigned int offset=0;
  for(unsigned int i=0; i<c; i++)
    offset+=components[i]->getNumParams();
  return offset+components[c]->paramIndex(leaf);
}

double CComponentKern::getByPath(const string& path) const
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  return components[c]->getByPath(leaf);
}

void CComponentKern::setByPath(const string& path, double val)
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  components[c]->setByPath(leaf, val);
}

void CComponentKern::constrainPositive(const string& path)
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  unlinkTransforms();
  components[c]->constrainPositive(leaf);
  syncTransformsFromComponents();
}

void CComponentKern::constrainZeroOne(const string& path)
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  unlinkTransforms();
  components[c]->constrainZeroOne(leaf);
  syncTransformsFromComponents();
}

void CComponentKern::constrainBounded(const string& path, double lower, double upper)
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  unlinkTransforms();
  components[c]->constrainBounded(leaf, lower, upper);
  syncTransformsFromComponents();
}

void CComponentKern::constrainNone(const string& path)
{
  unsigned int c=0;
  string leaf;
  splitComponentPath(path, c, leaf);
  unlinkTransforms();
  components[c]->constrainNone(leaf);
  syncTransformsFromComponents();
}

ModelDescription CKern::describe() const
{
  ModelDescription desc;
  desc.title = getName() + " kernel:";
  const vector<string> paths = paramPaths();
  // Flat storage index -> transform type (e.g. exp, sigmoid).
  vector<string> transformByIndex(getNumParams());
  for(unsigned int t = 0; t < getNumTransforms(); t++)
  {
    const unsigned int idx = getTransformIndex(t);
    if(idx < transformByIndex.size())
      transformByIndex[idx] = getTransformType(t);
  }
  for(unsigned int i = 0; i < paths.size(); i++)
  {
    ParamRow row(paths[i], getByPath(paths[i]));
    try
    {
      const unsigned int idx = paramIndex(paths[i]);
      if(idx < transformByIndex.size())
        row.transform = transformByIndex[idx];
    }
    catch(...)
    {
      // leave transform empty if path resolution fails
    }
    desc.params.push_back(row);
  }
  return desc;
}

ostream& CKern::display(ostream& os) const
{
  return formatModelDescription(describe(), os);
}

void CKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeFormToStream(out);
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}

void CKern::getGradPrior(CMatrix& G) const
{
}

void CKern::getPriorLogProb(CMatrix& G) const
{
}

void CKern::getGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  getGradParams(g, X, X2, cvGrd, regularise);
  double val;
  double param;
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    val=g.getVal(getTransformIndex(i));
    param=getParam(getTransformIndex(i));
    g.setVal(val*getTransformGradFact(param, i), getTransformIndex(i));
  }
}
void CKern::getGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  getGradParams(g, X, cvGrd, regularise);
  double val;
  double param;
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    val=g.getVal(getTransformIndex(i));
    param=getParam(getTransformIndex(i));
    g.setVal(val*getTransformGradFact(param, i), getTransformIndex(i));
  }  
}
void CKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuu, const CMatrix& gKuf,
                          const CMatrix* /*KuuCached*/,
                          const CMatrix* /*KufCached*/) const
{
  // Default: per-inducing getGradX (oracle for bulk overrides).
  // Caches unused here — element path does not form full K.
  const unsigned int M = Z.getRows();
  const unsigned int d = Z.getCols();
  const unsigned int N = X.getRows();
  DIMENSIONMATCH(gKuu.getRows()==M && gKuu.getCols()==M);
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);
  gZ.resize(M, d);
  gZ.zeros();
  CMatrix dgKX(M, d);
  CMatrix gKX(M, d);
  CMatrix gKX_uf(N, d);
  getDiagGradX(dgKX, Z);
  for(unsigned int i=0; i<M; i++)
  {
    getGradX(gKX_uf, Z, i, X);
    getGradX(gKX, Z, i, Z);
    gKX.scale(2.0);
    gKX.copyRowRow(i, dgKX, i);
    for(unsigned int j=0; j<d; j++)
      gZ.setVal(gKX.dotColCol(j, gKuu, i), i, j);
    for(unsigned int j=0; j<d; j++)
      gZ.addVal(gKX_uf.dotColRow(j, gKuf, i), i, j);
  }
}
void CKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  // Default: per-datum getGradX (CIP-003F A2 oracle for the batched overrides).
  const unsigned int M = Z.getRows();
  const unsigned int d = Z.getCols();
  const unsigned int N = X.getRows();
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);
  DIMENSIONMATCH(gX.getRows()==N && gX.getCols()==d);
  CMatrix gKX(M, d);
  for(unsigned int i=0; i<N; i++)
  {
    getGradX(gKX, X, i, Z);
    for(unsigned int j=0; j<d; j++)
      gX.addVal(gKX.dotColCol(j, gKuf, i), i, j);
  }
}
void CKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise) const
{
  // CIP-002D follow-up: bulk diagonal parameter gradients.
  // cvGrad is N×1 (FITC/DTCVAR λ weights). Stationary leaves have K_ii =
  // variance, so ∂diag/∂variance = 1 and lengthscale grads are zero.
  // Compound/tensor kernels override; non-stationary leaves fall back to a
  // per-point path with regularise applied once (not ×N).
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  DIMENSIONMATCH(cvGrad.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrad.getCols()==1);

  if(isStationary())
  {
    g.zeros();
    const double s = cvGrad.sum();
    for(unsigned int p=0; p<getNumParams(); p++)
    {
      if(getParamName(p)=="variance")
        g.setVal(s, p);
    }
    if(regularise)
      addPriorGrad(g);
    return;
  }

  CMatrix xi(1, X.getCols());
  CMatrix cvGradi(1, 1);
  CMatrix gtemp(1, g.getCols());
  g.zeros();
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    xi.copyRowRow(0, X, i);
    cvGradi.copyRowRow(0, cvGrad, i);
    cvGradi.setSymmetric(true);
    getGradParams(gtemp, xi, cvGradi, false);
    g.axpy(gtemp, 1.0);
  }
  if(regularise)
    addPriorGrad(g);
}
void CKern::getDiagGradTransParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  getDiagGradParams(g, X, cvGrd, regularise);
  double val;
  double param;
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    val=g.getVal(getTransformIndex(i));
    param=getParam(getTransformIndex(i));
    g.setVal(val*getTransformGradFact(param, i), getTransformIndex(i));
  }  
}
bool CKern::equals(const CKern& kern, double tol) const
{
  if(getType()!=kern.getType())
    return false;
  if(getNumParams()!=kern.getNumParams())
    return false;
  CMatrix params(1, getNumParams());
  getParams(params);
  CMatrix kernParams(1, getNumParams());
  kern.getParams(kernParams);
  if(!params.equals(kernParams, tol))
    return false;
  return true;
}
void CKern::initDefaultActiveDims()
{
  activeDims.resize(inputDim);
  for(unsigned int i=0; i<inputDim; i++)
    activeDims[i] = i;
}

void CKern::initParamBlockLeaves()
{
  // CIP-005B Phase 3: one leaf per optimiser coordinate (name from getParamName).
  clearParamLeaves();
  const unsigned int n = getNumParams();
  for(unsigned int i = 0; i < n; i++)
  {
    CParamLeaf leaf;
    leaf.name = getParamName(i);
    leaf.offset = i;
    leaf.size = 1;
    addParamLeaf(leaf);
  }
  syncParamLeavesFromIndexLists();
  syncParamBlockFromParams();
  rebuildParamTree();
}

void CKern::rebuildParamTree()
{
  CTransformable::rebuildParamTree(gpyComponentName());
}

void CKern::resolveParamTreePath(const string& path, unsigned int& leafIndex, unsigned int& local) const
{
  const unsigned int global = paramIndex(path);
  if(!findParamLeaf(global, leafIndex, local))
    throw ndlexceptions::Error("Parameter path '" + path + "' is not covered by a param leaf.");
}

void CKern::addPrior(CDist* prior, unsigned int index)
{
  CRegularisable::addPrior(prior, index);
  if(paramLeavesCoverBlock())
    syncParamLeavesFromIndexLists();
}

void CKern::addPriorAt(CDist* prior, unsigned int index)
{
  addPrior(prior, index);
}

void CKern::syncParamLeavesFromIndexLists()
{
  CTransformable::syncParamLeavesFromIndexLists();
  vector<pair<unsigned int, CDist*> > listed;
  collectPriors(0, listed);
  vector<CParamLeaf>& leaves = getParamLeaves();
  for(size_t pi = 0; pi < listed.size(); pi++)
  {
    const unsigned int global = listed[pi].first;
    CDist* prior = listed[pi].second;
    for(size_t li = 0; li < leaves.size(); li++)
    {
      CParamLeaf& leaf = leaves[li];
      if(global < leaf.offset || global >= leaf.offset + leaf.size)
        continue;
      const unsigned int local = global - leaf.offset;
      bool merged = false;
      for(size_t p = 0; p < leaf.priors.size(); p++)
      {
        if(leaf.priors[p].prior != 0 && prior != 0
           && leaf.priors[p].prior->getType() == prior->getType())
        {
          leaf.priors[p].localIndices.push_back(local);
          merged = true;
          break;
        }
      }
      if(!merged)
      {
        CParamLeaf::PriorAttach attach;
        attach.prior = prior;
        attach.localIndices.push_back(local);
        leaf.priors.push_back(attach);
      }
    }
  }
}

void CKern::collectPriors(unsigned int offset, vector<pair<unsigned int, CDist*> >& out) const
{
  for(unsigned int i = 0; i < getNumPriors(); i++)
    out.push_back(make_pair(getPriorIndex(i) + offset, getPrior(i)));
}

void CKern::syncParamBlockEntry(unsigned int paramNo, double val)
{
  if(paramBlockActive())
    getParamBlock().setVal(val, paramNo);
}

bool CKern::isDefaultActiveDims() const
{
  if(activeDims.size()!=inputDim)
    return false;
  for(unsigned int i=0; i<inputDim; i++)
  {
    if(activeDims[i]!=i)
      return false;
  }
  return true;
}
void CKern::setActiveDims(const vector<unsigned int>& dims)
{
  DIMENSIONMATCH(dims.size()==inputDim);
  for(unsigned int i=0; i<dims.size(); i++)
  {
    for(unsigned int j=i+1; j<dims.size(); j++)
      BOUNDCHECK(dims[i]!=dims[j]);
  }
  activeDims = dims;
}
void CKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                       unsigned int i, unsigned int start, unsigned int end) const
{
  BOUNDCHECK(i < X.getRows());
  BOUNDCHECK(start <= end && end <= X.getRows());
  for(unsigned int j = start; j < end; j++)
    k[j] = computeElement(X, i, X, j);
  if(i >= start && i < end)
    k[i] = diagComputeElement(X, i);
}
double CKern::dist2Active(const CMatrix& X1, unsigned int i1,
                          const CMatrix& X2, unsigned int i2) const
{
  BOUNDCHECK(i1<X1.getRows());
  BOUNDCHECK(i2<X2.getRows());
  if(isDefaultActiveDims()
     && X1.getCols()==inputDim
     && X2.getCols()==inputDim)
    return X1.dist2Row(i1, X2, i2);
  double val = 0.0;
  for(unsigned int d=0; d<activeDims.size(); d++)
  {
    unsigned int col = activeDims[d];
    BOUNDCHECK(col<X1.getCols());
    BOUNDCHECK(col<X2.getCols());
    double diff = X1.getVal(i1, col) - X2.getVal(i2, col);
    val += diff*diff;
  }
  return val;
}
unsigned int CKern::indexFromDouble(double x, unsigned int outputDim)
{
  // Always reject bad casts (CIP-000D). Do not use BOUNDCHECK: at the default
  // GPC_CHECKS=1 level that macro is a no-op (CIP-002D), and index validation
  // is an API-boundary invariant like indexToSlices.
  const long long rounded = llround(x);
  if(fabs(x - static_cast<double>(rounded)) >= ndlutil::MATCHTOL)
    throw ndlexceptions::Error("indexFromDouble: non-integer index");
  if(rounded < 0)
    throw ndlexceptions::Error("indexFromDouble: negative index");
  const unsigned int i = static_cast<unsigned int>(rounded);
  if(i >= outputDim)
    throw ndlexceptions::Error("indexFromDouble: index out of range");
  return i;
}
// The Component kernel
void CComponentKern::readParamsFromStream(istream& in) 
{
//   string tbaseType = getBaseTypeStream(in);
//   if(tbaseType != getBaseType())
//     throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, " + getType() + ".");
//   string ttype = getTypeStream(in);
//   if(ttype != getType())
//     throw ndlexceptions::StreamFormatError("type", "Error mismatch between saved type, " + ttype + ", and Class type, " + getType() + ".");
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPar = readIntFromStream(in, "numParams");
  unsigned int numKerns = readIntFromStream(in, "numKerns");
  for(unsigned int i=0; i<numKerns; i++)
  {
    if(i<components.size())
      components[i]->fromStream(in);
    else
      addKern(std::unique_ptr<CKern>(readKernFromStream(in)));
  }
  
}
void CComponentKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  writeToStream(out, "numKerns", (unsigned int)components.size());
  for(unsigned int i=0; i<components.size(); i++)
  {
    components[i]->toStream(out);
  }
}


// The Compound kernel.
CCmpndKern::CCmpndKern() : CComponentKern()
{
  _init();
}
CCmpndKern::CCmpndKern(unsigned int inDim) : CComponentKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CCmpndKern::CCmpndKern(const CMatrix& X) : CComponentKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CCmpndKern::CCmpndKern(const CCmpndKern& kern) : CComponentKern()
{
  _init();
  setInputDim(kern.getInputDim());
  // Deep-copy via cloning addKern (components are unique_ptr-owned).
  for(size_t i=0; i<kern.components.size(); i++)
    addKern(kern.components[i].get());
}
void CCmpndKern::_init()
{
  nParams=0;
  setType("cmpnd");
  setName("compound");
  setStationary(true);
}
void CCmpndKern::setInitParam()
{
}
double CCmpndKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double y=0.0;
  for(size_t i=0; i<components.size(); i++)
    y+=components[i]->diagComputeElement(X, index);
  return y;
}
void CCmpndKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.zeros();
  CMatrix dStore(d.getRows(), d.getCols(), 0.0);
  for(size_t i=0; i < components.size(); i++)
  {
    components[i]->diagCompute(dStore, X);
    d.axpy(dStore, 1.0);
  }
}
void CCmpndKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
  for(size_t i=0; i<components.size(); i++)
    components[i]->getGradX(gX, X, row, X2, true);
}
void CCmpndKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
  for(size_t i=0; i<components.size(); i++)
  {
    components[i]->getDiagGradX(gX, X, true);
  }
}
double CCmpndKern::getWhite() const
{
  double white = 0.0;
  for(size_t i=0; i<components.size(); i++)
    white += components[i]->getWhite();
  return white;
}
double CCmpndKern::getVariance() const
{
  double totVariance = 0.0;
  for(size_t i=0; i<components.size(); i++)
    totVariance += components[i]->getVariance();
  return totVariance;
}

double CCmpndKern::computeElement(const CMatrix& X1, unsigned int index1, 
				  const CMatrix& X2, unsigned int index2) const
{
  double y=0.0;
  for(size_t i=0; i<components.size(); i++)
    y+=components[i]->computeElement(X1, index1, X2, index2);
  return y;
}

// CIP-0013 P4: dispatch to each child's compute and accumulate.
void CCmpndKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  K.zeros();
  CMatrix K2(K.getRows(), K.getCols());
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->compute(K2, X);
    K.axpy(K2, 1.0);
  }
  K.setSymmetric(true);
}
void CCmpndKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  K.zeros();
  CMatrix K2(K.getRows(), K.getCols());
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->compute(K2, X, X2);
    K.axpy(K2, 1.0);
  }
}
void CCmpndKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                            unsigned int i, unsigned int start, unsigned int end) const
{
  if(components.size() == 1)
  {
    components[0]->computeRow(k, X, sqNorms, i, start, end);
    return;
  }
  for(unsigned int j = start; j < end; j++)
    k[j] = 0.0;
  vector<double> part(end);
  for(size_t c = 0; c < components.size(); c++)
  {
    components[c]->computeRow(part.data(), X, sqNorms, i, start, end);
    for(unsigned int j = start; j < end; j++)
      k[j] += part[j];
  }
}
void CCmpndKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  unsigned int start = 0;
  unsigned int end = 0;
  for(size_t i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->getGradParams(subg, X, X2, covGrad, regularise);
    g.setMatrix(0, start, subg);
    start = end+1;
  }
}
void CCmpndKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  unsigned int start = 0;
  unsigned int end = 0;
  for(size_t i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->getGradParams(subg, X, covGrad, regularise);
    g.setMatrix(0, start, subg);
    start = end+1;
  }
}
void CCmpndKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise) const
{
  // O(components) allocations, independent of N — avoids N× getGradParams
  // temporaries from the old per-point 1×1 loop through compound.
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  DIMENSIONMATCH(cvGrad.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrad.getCols()==1);
  g.zeros();
  unsigned int start = 0;
  for(size_t i=0; i<components.size(); i++)
  {
    const unsigned int np = components[i]->getNumParams();
    CMatrix subg(1, np);
    components[i]->getDiagGradParams(subg, X, cvGrad, false);
    g.setMatrix(0, start, subg);
    start += np;
  }
  if(regularise)
    addPriorGrad(g);
}
void CCmpndKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                               const CMatrix& gKuu, const CMatrix& gKuf,
                               const CMatrix* KuuCached,
                               const CMatrix* KufCached) const
{
  // K = Σ_c K_c ⇒ ∂L/∂Z = Σ_c ∂L_c/∂Z with the same cotangents.
  // Do not forward GP K_uu/K_uf caches: compound K includes Bias/Lin/White
  // terms, while CRbfKern::inducingGradZ needs the RBF slice only
  // (testGp matfiles are rbf+lin+bias+white).
  const unsigned int M = Z.getRows();
  const unsigned int d = Z.getCols();
  gZ.resize(M, d);
  gZ.zeros();
  CMatrix gZc(M, d);
  for(size_t i=0; i<components.size(); i++)
  {
    components[i]->inducingGradZ(gZc, Z, X, gKuu, gKuf, 0, 0);
    gZ.axpy(gZc, 1.0);
  }
  (void)KuuCached;
  (void)KufCached;
}
void CCmpndKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                               const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  // K = sum_c K_c: accumulate component contributions (no cache forwarding, as
  // for inducingGradZ: the cache would be the compound K_uf).
  for(size_t i=0; i<components.size(); i++)
    components[i]->inducingGradX(gX, Z, X, gKuf, 0);
}
double CCmpndKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  unsigned int start=0;
  unsigned int end=0;
  for(size_t i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    if(index<end)
      return components[i]->getGradParam(index-start, X, X2, covGrad);
    start = end + 1;
  }
  return -1;
}
double CCmpndKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  unsigned int start=0;
  unsigned int end=0;
  for(size_t i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    if(index<end)
      return components[i]->getGradParam(index-start, X, covGrad);
    start = end + 1;
  }
  return -1;
}

// The Tensor kernel.
CTensorKern::CTensorKern() : CComponentKern()
{
  _init();
}
CTensorKern::CTensorKern(unsigned int inDim) : CComponentKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CTensorKern::CTensorKern(const CMatrix& X) : CComponentKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CTensorKern::CTensorKern(const CTensorKern& kern) : CComponentKern()
{
  _init();
  setInputDim(kern.getInputDim());
  for(size_t i=0; i<kern.components.size(); i++)
    addKern(kern.components[i].get());
}
CTensorKern::CTensorKern(const CTensorKern& kern, unsigned int comp) : CComponentKern()
{
  // Leave-one-out (slash) tensor for product-rule gradients. Must not
  // inherit shallow-copied component pointers from kern.
  _init();
  BOUNDCHECK(comp<kern.components.size());
  setInputDim(kern.getInputDim());
  for(size_t i=0; i<comp; i++)
    addKern(kern.components[i].get());
  for(size_t i=comp+1; i<kern.components.size(); i++)
    addKern(kern.components[i].get());
}
void CTensorKern::_init()
{
  nParams=0;
  setType("tensor");
  setName("tensor");
  setStationary(true);
}
void CTensorKern::setInitParam()
{
}
unsigned int CTensorKern::addKern(const CKern* kern)
{
  if(kern->getWhite())
  {
    throw ndlexceptions::Error("Components of a tensor kernel should not contain white noise");

  }
  if(kern->getType()=="indexwhite" || kern->getType()=="fixed" || kern->getType()=="whitehetero")
  {
    throw ndlexceptions::Error("indexwhite, fixed and whitehetero must be summed outside a tensor (CIP-000D, CIP-004A), not multiplied inside it");
  }
  return CComponentKern::addKern(kern);
}
unsigned int CTensorKern::addKern(std::unique_ptr<CKern> kern)
{
  if(kern->getWhite())
  {
    throw ndlexceptions::Error("Components of a tensor kernel should not contain white noise");
  }
  if(kern->getType()=="indexwhite" || kern->getType()=="fixed" || kern->getType()=="whitehetero")
  {
    throw ndlexceptions::Error("indexwhite, fixed and whitehetero must be summed outside a tensor (CIP-000D, CIP-004A), not multiplied inside it");
  }
  return CComponentKern::addKern(std::move(kern));
}
double CTensorKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double y=1.0;
  for(size_t i=0; i<components.size(); i++)
    y*=components[i]->diagComputeElement(X, index);
  return y;
}
void CTensorKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.ones();
  CMatrix dStore(d.getRows(), d.getCols(), 0.0);
  for(size_t i=0; i < components.size(); i++)
  {
    components[i]->diagCompute(dStore, X);
    d.dotMultiply(dStore);
  }
}
double CTensorKern::getWhite() const
{
  return 0.0;
}
double CTensorKern::getVariance() const
{
  double totVariance = 1.0;
  for(size_t i=0; i<components.size(); i++)
    totVariance *= components[i]->getVariance();
  return totVariance;
}

double CTensorKern::computeElement(const CMatrix& X1, unsigned int index1, 
				   const CMatrix& X2, unsigned int index2) const
{
  double y=1.0;
  for(size_t i=0; i<components.size(); i++)
    y*=components[i]->computeElement(X1, index1, X2, index2);
  return y;
}

// void CTensorKern::compute(CMatrix& K, const CMatrix& X) const
// {
//   DIMENSIONMATCH(K.rowsMatch(X));
//   DIMENSIONMATCH(K.isSquare());
//   K.ones();
//   CMatrix K2(K.getRows(), K.getCols());
//   for(size_t i=0; i<components.size(); i++)
//   {
//     components[i]->compute(K2, X);
//     K.dotMultiply(K2);
//   }
// }

// void CTensorKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
// {
//   DIMENSIONMATCH(K.rowsMatch(X));
//   DIMENSIONMATCH(K.getCols()==X2.getRows());
//   //CMatrix K2(K.getRows(), K.getCols());
//   for(unsigned int i=0; i<X.getRows(); i++)
//   {
//     for(unsigned int j=0; j<X2.getRows(); j++)
//     {
//       double kval=1.0;
//       for(size_t k=0; k<components.size(); k++)
// 	kval*=components[k]->computeElement(X, i, X2, j);
//       K.setVal(kval, i, j);
//     }
//   }
// }
// void CTensorKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
// {
//   DIMENSIONMATCH(K.rowsMatch(X));
//   DIMENSIONMATCH(K.getCols()==1);
//   //CMatrix K2(K.getRows(), K.getCols());
//   for(unsigned int i=0; i<X.getRows(); i++)
//   {
//     double kval=1.0;
//     for(size_t k=0; k<components.size(); k++)
//       kval*=components[k]->computeElement(X, i, X2, row);
//     K.setVal(kval, i, row);
//   }
// }
void CTensorKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
  CMatrix gXTemp(gX.getRows(), gX.getCols());
  CMatrix Kslash(X2.getRows(), 1);
  for(size_t i=0; i<components.size(); i++)
  {
    CTensorKern slashKern(*this, (unsigned int)i);
    components[i]->getGradX(gXTemp, X, row, X2);
    slashKern.compute(Kslash, X2, X, row);
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      gXTemp.dotMultiplyColCol(j, Kslash, 0);
    }
    gX.add(gXTemp);
  }
}
void CTensorKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
  CMatrix gXTemp(gX.getRows(), gX.getCols());
  CMatrix diagKslash(X.getRows(), 1);
  for(size_t i=0; i<components.size(); i++)
  {
    CTensorKern slashKern(*this, (unsigned int)i);
    components[i]->getDiagGradX(gXTemp, X);
    slashKern.diagCompute(diagKslash, X);
    for(unsigned int k=0; k<getInputDim(); k++)
    {
      gXTemp.dotMultiplyColCol(k, diagKslash, 0);
    }
    gX.add(gXTemp);
  }
}
void CTensorKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  unsigned int start = 0;
  unsigned int end = 0;
  CMatrix tempCovGrad(covGrad.getRows(), covGrad.getCols());
  for(size_t i=0; i<components.size(); i++)
  {
    CTensorKern slashKern(*this, (unsigned int)i);
    slashKern.compute(tempCovGrad, X, X2);
    tempCovGrad.dotMultiply(covGrad);
    end = start+components[i]->getNumParams()-1;
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->getGradParams(subg, X, X2, tempCovGrad, regularise);
    g.setMatrix(0, start, subg);
    start = end+1;
  }
}
void CTensorKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  unsigned int start = 0;
  unsigned int end = 0;
  CMatrix tempCovGrad(covGrad.getRows(), covGrad.getCols());
  for(size_t i=0; i<components.size(); i++)
  {
    CTensorKern slashKern(*this, (unsigned int)i);
    slashKern.compute(tempCovGrad, X);
    tempCovGrad.dotMultiply(covGrad);
    end = start+components[i]->getNumParams()-1;
    CMatrix subg(1, components[i]->getNumParams());
    tempCovGrad.setSymmetric(true);
    components[i]->getGradParams(subg, X, tempCovGrad, regularise);
    g.setMatrix(0, start, subg);
    start = end+1;
  }
}
void CTensorKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise) const
{
  // Product rule: ∂/∂θ_i of ∏_j diag_j = (∏_{j≠i} diag_j) · ∂diag_i/∂θ_i.
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  DIMENSIONMATCH(cvGrad.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrad.getCols()==1);
  g.zeros();
  const unsigned int N = X.getRows();
  CMatrix w(N, 1);
  unsigned int start = 0;
  for(size_t i=0; i<components.size(); i++)
  {
    for(unsigned int n=0; n<N; n++)
    {
      double p = cvGrad.getVal(n);
      for(size_t j=0; j<components.size(); j++)
      {
        if(j!=i)
          p *= components[j]->diagComputeElement(X, n);
      }
      w.setVal(p, n);
    }
    const unsigned int np = components[i]->getNumParams();
    CMatrix subg(1, np);
    components[i]->getDiagGradParams(subg, X, w, false);
    g.setMatrix(0, start, subg);
    start += np;
  }
  if(regularise)
    addPriorGrad(g);
}
double CTensorKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  unsigned int start=0;
  unsigned int end=0;
  CMatrix tempCovGrad(covGrad.getRows(), covGrad.getCols());
  for(size_t i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    if(index<=end)
    {
      CTensorKern slashKern(*this, (unsigned int)i);
      slashKern.compute(tempCovGrad, X, X2);
      tempCovGrad.dotMultiply(covGrad);
      return components[i]->getGradParam(index-start, X, X2, tempCovGrad);
    }
    start = end + 1;
  }
  return -1;
}
double CTensorKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  unsigned int start=0;
  unsigned int end=0;
  CMatrix tempCovGrad(covGrad.getRows(), covGrad.getCols());
  for(unsigned int i=0; i<components.size(); i++)
  {
    end = start+components[i]->getNumParams()-1;
    if(index<=end)
    {
      CTensorKern slashKern(*this, i);
      slashKern.compute(tempCovGrad, X);
      tempCovGrad.dotMultiply(covGrad);
      tempCovGrad.setSymmetric(true);

      return components[i]->getGradParam(index-start, X, tempCovGrad);
    }
    start = end + 1;
  }
  return -1;
}
// the white noise kernel.
CWhiteKern::CWhiteKern() : CKern()
{
  _init();
}
CWhiteKern::CWhiteKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CWhiteKern::CWhiteKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CWhiteKern::CWhiteKern(const CWhiteKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
}
// Class destructor
CWhiteKern::~CWhiteKern()
{
}
double CWhiteKern::getVariance() const
{
  return variance;
}
void CWhiteKern::_init()
{
  nParams = 1;
  setType("white");
  setName("white noise");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(true);
}
void CWhiteKern::setInitParam()
{
  variance = exp(-2.0);
  initParamBlockLeaves();
}

inline double CWhiteKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CWhiteKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
void CWhiteKern::setParam(double val, unsigned int paramNo)
{
  DIMENSIONMATCH(paramNo==0);
  switch(paramNo)
  {
  case 0:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  syncParamBlockEntry(paramNo, val);
}
// Parameters are kernel parameters
double CWhiteKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CWhiteKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2,  bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
  {
    gX.zeros();
  }
}
void CWhiteKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CWhiteKern::getWhite() const
{
  return variance;
}

inline double CWhiteKern::computeElement(const CMatrix& X1, unsigned int index1,
					 const CMatrix& X2, unsigned int index2) const
{
  return 0.0;
}

void CWhiteKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  // CIP-005B Phase 1: diagonal fill inside CMatrix (no O(N) setVal from kern).
  K.diag(variance);
  K.setSymmetric(true);
}

void CWhiteKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  K.zeros();
}
void CWhiteKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  K.zeros();
}
void CWhiteKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                            unsigned int i, unsigned int start, unsigned int end) const
{
  for(unsigned int j = start; j < end; j++)
    k[j] = 0.0;
  if(i >= start && i < end)
    k[i] = variance;
}
double CWhiteKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index==0);
  return 0.0;
}
double CWhiteKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index==0);
  return trace(covGrad);
}

// the white noise kernel.
CWhitefixedKern::CWhitefixedKern() : CKern()
{
  _init();
}
CWhitefixedKern::CWhitefixedKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CWhitefixedKern::CWhitefixedKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CWhitefixedKern::CWhitefixedKern(const CWhitefixedKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
}
// Class destructor
CWhitefixedKern::~CWhitefixedKern()
{
}
ostream& CWhitefixedKern::display(ostream& os) const
{
  os << getName() << " kernel:" << endl;
  os << "variance: " << variance << endl;
  return os;
}

void CWhitefixedKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  writeToStream(out, "variance", variance);
}
void CWhitefixedKern::readParamsFromStream(istream& in)
{
//   string tbaseType = getBaseTypeStream(in);
//   if(tbaseType != getBaseType())
//     throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, " + getType() + ".");
//   string ttype = getTypeStream(in);
//   if(ttype != getType())
//     throw ndlexceptions::StreamFormatError("type", "Error mismatch between saved type, " + ttype + ", and Class type, " + getType() + ".");
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int numParams=readIntFromStream(in, "numParams");
  setVariance(readDoubleFromStream(in, "variance"));
}

double CWhitefixedKern::getVariance() const
{
  return variance;
}
void CWhitefixedKern::_init()
{
  nParams = 0;
  setType("whitefixed");
  setName("fixed white noise");
  setStationary(true);
}
void CWhitefixedKern::setInitParam()
{
  variance = exp(-2.0);  
}

inline double CWhitefixedKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CWhitefixedKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
void CWhitefixedKern::setParam(double val, unsigned int paramNo)
{
  throw ndlexceptions::Error("Requested parameter doesn't exist.");
}
// Parameters are kernel parameters
double CWhitefixedKern::getParam(unsigned int paramNo) const
{
  throw ndlexceptions::Error("Requested parameter doesn't exist.");
}
void CWhitefixedKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2,  bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
  {
    gX.zeros();
  }
}
void CWhitefixedKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CWhitefixedKern::getWhite() const
{
  return variance;
}

inline double CWhitefixedKern::computeElement(const CMatrix& X1, unsigned int index1,
					 const CMatrix& X2, unsigned int index2) const
{
  return 0.0;
}

void CWhitefixedKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  K.zeros();
  for(unsigned int i=0; i<K.getRows(); i++)
    K.setVal(variance, i, i);
  K.setSymmetric(true);
}

void CWhitefixedKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  K.zeros();
}
void CWhitefixedKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  K.zeros();
}
double CWhitefixedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  throw ndlexceptions::Error("Requested parameter doesn't exist.");

}
double CWhitefixedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  throw ndlexceptions::Error("Requested parameter doesn't exist.");
}

// the bias kernel.
CBiasKern::CBiasKern() : CKern()
{
  _init();
}
CBiasKern::CBiasKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CBiasKern::CBiasKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CBiasKern::CBiasKern(const CBiasKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  
}
// Class destructor
CBiasKern::~CBiasKern()
{
}
double CBiasKern::getVariance() const
{
  return variance;
}
void CBiasKern::_init()
{
  nParams = 1;
  setType("bias");
  setName("bias");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(true);
}

void CBiasKern::setInitParam()
{
  variance = exp(-2.0);
  initParamBlockLeaves();
}

double CBiasKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CBiasKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CBiasKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  syncParamBlockEntry(paramNo, val);
}
double CBiasKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CBiasKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
  {
    gX.zeros();
  }
}
void CBiasKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CBiasKern::getWhite() const
{
  return 0.0;
}

inline double CBiasKern::computeElement(const CMatrix& X1, unsigned int index1, 
					const CMatrix& X2, unsigned int index2) const
{
  return variance;
}

void CBiasKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  K.setVals(variance);
  K.setSymmetric(true);
}

void CBiasKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  K.setVals(variance);
}
void CBiasKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  K.setVals(variance);
}
void CBiasKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                           unsigned int i, unsigned int start, unsigned int end) const
{
  for(unsigned int j = start; j < end; j++)
    k[j] = variance;
}
double CBiasKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const 
{
  BOUNDCHECK(index==0);
  return covGrad.sum();
}
double CBiasKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const 
{
  BOUNDCHECK(index==0);
  return covGrad.sum();
}


// CIP-0013 P4/P5: Stationary base — bulk compute + per-eval workspace.
void CStationaryKern::mapR2ToK(double* Kvals, const double* r2vals, unsigned int n) const
{
  const double s = scaleFactor();
  for(unsigned int t = 0; t < n; t++)
  {
    double r2 = r2vals[t];
    if(r2 < 0.0) r2 = 0.0;
    Kvals[t] = K_of_r(s * sqrt(r2));
  }
}
void CRbfKern::mapR2ToK(double* Kvals, const double* r2vals, unsigned int n) const
{
  // K_of_r(s√r²) = variance·exp(-½ inverseWidth · r²) — no per-entry sqrt.
  const double halfInv = -0.5 * inverseWidth;
  const double var = variance;
  for(unsigned int t = 0; t < n; t++)
  {
    double r2 = r2vals[t];
    if(r2 < 0.0) r2 = 0.0;
    Kvals[t] = var * exp(halfInv * r2);
  }
}
void CStationaryKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                                 unsigned int i, unsigned int start, unsigned int end) const
{
  if(!isDefaultActiveDims() || X.getCols() != getInputDim())
  {
    CKern::computeRow(k, X, sqNorms, i, start, end);
    return;
  }
  DIMENSIONMATCH(sqNorms.getRows() == X.getRows());
  // r2 = |x_i|^2 + |x_j|^2 - 2 x_i.x_j; rounding can leave it just below zero.
  X.dotRowRange(k + start, i, start, end, -2.0);
  const double* norms = sqNorms.getVals();
  const double ni = norms[i];
  for(unsigned int j = start; j < end; j++)
  {
    const double r2 = k[j] + (ni + norms[j]);
    k[j] = r2 > 0.0 ? r2 : 0.0;
  }
  mapR2ToK(k + start, k + start, end - start);
  if(i >= start && i < end)
    k[i] = diagComputeElement(X, i);
}
CStationaryWork& CStationaryKern::work() const
{
  if(m_boundWs)
    return *m_boundWs;
  static thread_local CStationaryWork tls;
  return tls;
}
void CStationaryKern::invalidateWorkspace()
{
  ++m_wsEpoch;
  CStationaryWork& w = work();
  if(w.owner == this)
  {
    w.symValid = false;
    w.rectValid = false;
    w.symX = 0;
    w.rectX = 0;
    w.rectX2 = 0;
  }
  setUpdateXused(false);
}
bool CStationaryKern::hasSymWorkspace(const CMatrix& X) const
{
  const unsigned int n = X.getRows();
  const CStationaryWork& w = work();
  return w.owner == this && w.symValid && w.symEpoch == m_wsEpoch && w.symX == &X
    && w.r2Sym.getRows() == n && w.r2Sym.getCols() == n
    && w.kSym.getRows() == n && w.kSym.getCols() == n;
}
bool CStationaryKern::hasRectWorkspace(const CMatrix& X, const CMatrix& X2) const
{
  const unsigned int n = X.getRows();
  const unsigned int m = X2.getRows();
  const CStationaryWork& w = work();
  return w.owner == this && w.rectValid && w.rectEpoch == m_wsEpoch
    && w.rectX == &X && w.rectX2 == &X2
    && w.r2Rect.getRows() == n && w.r2Rect.getCols() == m
    && w.kRect.getRows() == n && w.kRect.getCols() == m;
}
void CStationaryKern::fillSymWorkspace(const CMatrix& X) const
{
  const unsigned int n = X.getRows();
  CStationaryWork& w = work();
  w.r2Sym.resize(n, n);
  w.kSym.resize(n, n);
  const double s = scaleFactor();
  const unsigned int q = X.getCols();

  if(useGemmDistance(q, getInputDim(), isDefaultActiveDims(), n, n))
  {
    w.r2Sym.gemm(X, X, -2.0, 0.0, "n", "t");
    CMatrix rn;
    X.rowNormsSquared(rn);
    w.r2Sym.addOuterSum(rn, rn);
    w.r2Sym.clampNonneg();
    w.r2Sym.zeroDiag();
    mapR2ToK(w.kSym.getVals(), w.r2Sym.getVals(), n * n);
    CMatrix d(n, 1);
    diagCompute(d, X);
    w.kSym.setDiagFromCol(d);
  }
  else
  {
#ifdef GPC_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(unsigned int i = 0; i < n; i++)
    {
      w.r2Sym.setVal(0.0, i, i);
      w.kSym.setVal(diagComputeElement(X, i), i, i);
      for(unsigned int j = 0; j < i; j++)
      {
        const double r2 = dist2Active(X, i, X, j);
        const double k = K_of_r(s * sqrt(r2));
        w.r2Sym.setVal(r2, i, j);
        w.r2Sym.setVal(r2, j, i);
        w.kSym.setVal(k, i, j);
        w.kSym.setVal(k, j, i);
      }
    }
  }
  (void)s;
  w.owner = this;
  w.symX = &X;
  w.symEpoch = m_wsEpoch;
  w.symValid = true;
}
void CStationaryKern::fillRectWorkspace(const CMatrix& X, const CMatrix& X2) const
{
  const unsigned int n = X.getRows();
  const unsigned int m = X2.getRows();
  CStationaryWork& w = work();
  w.r2Rect.resize(n, m);
  w.kRect.resize(n, m);
  const double s = scaleFactor();
  const unsigned int q = X.getCols();

  if(X2.getCols() == getInputDim()
     && useGemmDistance(q, getInputDim(), isDefaultActiveDims(), n, m))
  {
    w.r2Rect.gemm(X, X2, -2.0, 0.0, "n", "t");
    CMatrix rnX;
    CMatrix rnX2;
    X.rowNormsSquared(rnX);
    X2.rowNormsSquared(rnX2);
    w.r2Rect.addOuterSum(rnX, rnX2);
    w.r2Rect.clampNonneg();
    mapR2ToK(w.kRect.getVals(), w.r2Rect.getVals(), n * m);
  }
  else
  {
#ifdef GPC_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(unsigned int i = 0; i < n; i++)
    {
      for(unsigned int j = 0; j < m; j++)
      {
        const double r2 = dist2Active(X, i, X2, j);
        const double k = K_of_r(s * sqrt(r2));
        w.r2Rect.setVal(r2, i, j);
        w.kRect.setVal(k, i, j);
      }
    }
  }
  (void)s;
  w.owner = this;
  w.rectX = &X;
  w.rectX2 = &X2;
  w.rectEpoch = m_wsEpoch;
  w.rectValid = true;
}
void CStationaryKern::updateX(const CMatrix& X)
{
  if(!isDefaultActiveDims() || X.getCols() != getInputDim())
  {
    setUpdateXused(false);
    CStationaryWork& w = work();
    if(w.owner == this)
    {
      w.symValid = false;
      w.symX = 0;
    }
    return;
  }
  fillSymWorkspace(X);
  setUpdateXused(true);
}
double CStationaryKern::computeElement(const CMatrix& X1, unsigned int index1,
                                       const CMatrix& X2, unsigned int index2) const
{
  const double r2 = dist2Active(X1, index1, X2, index2);
  const double r = scaleFactor() * sqrt(r2);
  return K_of_r(r);
}
void CStationaryKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  fillSymWorkspace(X);
  K.deepCopy(work().kSym);
  K.setSymmetric(true);
}
void CStationaryKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  fillRectWorkspace(X, X2);
  K.deepCopy(work().kRect);
}

// the RBF kernel.
CRbfKern::CRbfKern() : CStationaryKern()
{
  _init();
}
CRbfKern::CRbfKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CRbfKern::CRbfKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CRbfKern::CRbfKern(const CRbfKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variance = kern.variance;
  inverseWidth = kern.inverseWidth;
}
// Class destructor
CRbfKern::~CRbfKern()
{
}
double CRbfKern::getVariance() const
{
  return variance;
}
void CRbfKern::_init()
{
  nParams = 2;
  setType("rbf");
  setName("RBF");
  setParamName("inverseWidth", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}

// CIP-0024: GPy ExpQuad / EQ — thin RBF subclass, lengthscale-first surface.
void CEqKern::_markEq()
{
  setType("eq");
  setName("ExpQuad");
}
CEqKern::CEqKern() : CRbfKern()
{
  _markEq();
}
CEqKern::CEqKern(unsigned int inDim) : CRbfKern(inDim)
{
  _markEq();
}
CEqKern::CEqKern(const CMatrix& X) : CRbfKern(X)
{
  _markEq();
}
CEqKern::CEqKern(const CEqKern& kern) : CRbfKern(kern)
{
  _markEq();
}
CEqKern::~CEqKern()
{
}
string CEqKern::gpyComponentName() const
{
  return "ExpQuad";
}
void CRbfKern::setInitParam()
{
  inverseWidth = 1.0;
  variance = 1.0;
  initParamBlockLeaves();
}

inline double CRbfKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CRbfKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CRbfKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    inverseWidth = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
  syncParamBlockEntry(paramNo, val);
}
double CRbfKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return inverseWidth;
    break;
  case 1:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CRbfKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 0.5*inverseWidth;
  double pf = variance*inverseWidth;
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
  // CIP-002D QW5: hoist isDefaultActiveDims out of the inner loop (via dist2Active).
  const bool defaultActive = isDefaultActiveDims();
  const unsigned int q = defaultActive ? X.getCols() : 0;
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double n2 = 0.0;
    if(defaultActive)
    {
      for(unsigned int j = 0; j < q; j++)
      {
        const double d = X2.getVal(k, j) - X.getVal(row, j);
        n2 += d * d;
      }
    }
    else
      n2 = dist2Active(X, row, X2, k);
    const double e = exp(-n2*wi2);
    for(unsigned int d=0; d<activeDims.size(); d++)
    {
      unsigned int j = activeDims[d];
      BOUNDCHECK(j<X2.getCols());
      double val = pf*(X2.getVal(k, j)-X.getVal(row, j))*e;
      gX.addVal(val, k, j);
    }
  }
}
void CRbfKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
void CRbfKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuu, const CMatrix& gKuf,
                             const CMatrix* KuuCached,
                             const CMatrix* KufCached) const
{
  // CIP-002D QW5: gZ = γ (W X − diag(W 1) Z) with W = K ⊙ gK (+ 2× for Kuu).
  // Falls back when activeDims is a subset (getGradX only touches those cols).
  if(!isDefaultActiveDims())
  {
    CKern::inducingGradZ(gZ, Z, X, gKuu, gKuf, KuuCached, KufCached);
    return;
  }
  const unsigned int M = Z.getRows();
  const unsigned int N = X.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuu.getRows()==M && gKuu.getCols()==M);
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);

  CMatrix KufLocal(M, N);
  const CMatrix* pKuf = KufCached;
  if(pKuf == 0)
  {
    compute(KufLocal, Z, X);
    pKuf = &KufLocal;
  }
  else
  {
    // Caller must pass RBF K(Z,X). CCmpndKern does not forward compound K_uf.
    DIMENSIONMATCH(pKuf->getRows()==M && pKuf->getCols()==N);
  }
  CMatrix Wuf(M, N);
  Wuf.deepCopy(*pKuf);
  Wuf.dotMultiply(gKuf);
  Wuf.scale(inverseWidth);
  gZ.resize(M, d);
  gZ.gemm(Wuf, X, 1.0, 0.0, "n", "n");
  CMatrix rowSum(M, 1);
  rowSum.zeros();
  rowSum.sumRow(Wuf, 1.0, 0.0);
  CMatrix Zs(Z);
  Zs.scaleRowsFrom(rowSum);
  gZ.axpy(Zs, -1.0);

  CMatrix KuuLocal(M, M);
  const CMatrix* pKuu = KuuCached;
  if(pKuu == 0)
  {
    compute(KuuLocal, Z);
    pKuu = &KuuLocal;
  }
  else
  {
    DIMENSIONMATCH(pKuu->getRows()==M && pKuu->getCols()==M);
  }
  CMatrix Wuu(M, M);
  Wuu.deepCopy(*pKuu);
  Wuu.dotMultiply(gKuu);
  Wuu.scale(2.0 * inverseWidth);
  CMatrix gZuu(M, d);
  gZuu.gemm(Wuu, Z, 1.0, 0.0, "n", "n");
  CMatrix rowSumU(M, 1);
  rowSumU.zeros();
  rowSumU.sumRow(Wuu, 1.0, 0.0);
  CMatrix Zu(Z);
  Zu.scaleRowsFrom(rowSumU);
  gZuu.axpy(Zu, -1.0);
  gZ.axpy(gZuu, 1.0);

  // Diagonal ∂k(z,z)/∂z correction (zero for RBF; kept for API parity).
  CMatrix dgKX(M, d);
  getDiagGradX(dgKX, Z);
  CMatrix gii;
  gKuu.copyDiagToCol(gii);
  dgKX.scaleRowsFrom(gii);
  gZ.axpy(dgKX, 1.0);
}
void CRbfKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuf, const CMatrix* KufCached) const
{
  // CIP-003F A2: gX = gamma (W^T Z - diag(W^T 1) X), W = K_uf (.) gKuf.
  if(!isDefaultActiveDims())
  {
    CKern::inducingGradX(gX, Z, X, gKuf, KufCached);
    return;
  }
  const unsigned int M = Z.getRows();
  const unsigned int N = X.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);
  DIMENSIONMATCH(gX.getRows()==N && gX.getCols()==d);
  CMatrix KufLocal;
  const CMatrix* pKuf = KufCached;
  if(pKuf == 0)
  {
    KufLocal.resize(M, N);
    compute(KufLocal, Z, X);
    pKuf = &KufLocal;
  }
  else
    DIMENSIONMATCH(pKuf->getRows()==M && pKuf->getCols()==N);
  CMatrix W(*pKuf);
  W.dotMultiply(gKuf);
  CMatrix T(N, d);
  T.gemm(W, Z, inverseWidth, 0.0, "t", "n");
  CMatrix onesM(M, 1);
  onesM.ones();
  CMatrix cs(N, 1);
  cs.gemv(W, onesM, inverseWidth, 0.0, "t");
  CMatrix Xs(X);
  Xs.scaleRowsFrom(cs);
  T.axpy(Xs, -1.0);
  gX.axpy(T, 1.0);
}
double CRbfKern::getWhite() const
{
  return 0.0;
}

void CRbfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  double halfInverseWidth=0.5*inverseWidth;
  double halfVariance=0.5*variance;
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  if(useWork)
  {
    // CIP-002D QW5: fuse K ⊙ r² ⊙ covGrad over contiguous workspaces.
    const double* r2 = rectR2Vals();
    const double* Kw = rectKVals();
    const double* cg = covGrad.getVals();
    for(unsigned int i = 0; i < ncols; i++)
    {
      const size_t col = (size_t)i * nrows;
      for(unsigned int j = 0; j < nrows; j++)
      {
        const size_t ix = col + j;
        const double k = Kw[ix] * invVar;
        const double kcg = k * cg[ix];
        g1 -= halfVariance * r2[ix] * kcg;
        g2 += kcg;
      }
    }
  }
  else
  {
    for(unsigned int j=0; j<nrows; j++)
    {
      for(unsigned int i=0; i<ncols; i++)
      {
        const double dist2 = dist2Active(X, j, X2, i);
        const double k = exp(-dist2*halfInverseWidth);
        const double kcg_ij = k*covGrad.getVal(j,i);
        g1 -= halfVariance*dist2*kcg_ij;
        g2 += kcg_ij;
      }
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}

void CRbfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  double halfInverseWidth=0.5*inverseWidth;
  double halfVariance=0.5*variance;
  const unsigned int nrows = X.getRows();
  const bool useWork = hasSymWorkspace(X);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  if(useWork)
  {
    // CIP-002D QW5: fused symmetric pass over workspace (lower triangle + diag).
    const double* r2 = symR2Vals();
    const double* Kw = symKVals();
    const double* cg = covGrad.getVals();
    for(unsigned int j = 0; j < nrows; j++)
    {
      g2 += cg[j + (size_t)j * nrows];
      for(unsigned int i = 0; i < j; i++)
      {
        const size_t ix = i + (size_t)j * nrows;
        const double k = Kw[ix] * invVar;
        const double kcg = k * cg[ix];
        g1 -= 2.0 * halfVariance * r2[ix] * kcg;
        g2 += 2.0 * kcg;
      }
    }
  }
  else
  {
    for(unsigned int j=0; j<nrows; j++)
    {
      g2 += covGrad.getVal(j,j);
      for(unsigned int i=0; i<j; i++)
      {
        const double dist2 = dist2Active(X, i, X, j);
        const double k = exp(-dist2*halfInverseWidth);
        const double kcg_ij = k*covGrad.getVal(i,j);
        g1 -= 2.0*halfVariance*dist2*kcg_ij;
        g2 += 2.0*kcg_ij;
      }
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}

double CRbfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CRbfKern");
  
}
double CRbfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CRbfKern");
  
}


//////////////////////////////////////////////////////////////////////////////////////////////
// Exponential kernel, written by Karel Lebeda with no guarantees whatsoever...
//////////////////////////////////////////////////////////////////////////////////////////////
CExpKern::CExpKern() : CStationaryKern()
{
  _init();
}
CExpKern::CExpKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CExpKern::CExpKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CExpKern::CExpKern(const CExpKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  inverseWidth = kern.inverseWidth;
}
// Class destructor
CExpKern::~CExpKern()
{
}
double CExpKern::getVariance() const
{
  return variance;
}
void CExpKern::_init()
{
  nParams = 2;
  setType("exp");
  setName("EXP");
  setParamName("inverseWidth", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CExpKern::setInitParam()
{
  inverseWidth = 1.0;
  variance = 1.0;
}

inline double CExpKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CExpKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CExpKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    inverseWidth = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CExpKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return inverseWidth;
    break;
  case 1:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
// gradient of the kernel function w.r.t. the data
void CExpKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
	DIMENSIONMATCH(gX.getRows() == X2.getRows());
	BOUNDCHECK(row < X.getRows());
	DIMENSIONMATCH(X.getCols()==X2.getCols());
	DIMENSIONMATCH(gX.getCols()==X2.getCols());
	for(unsigned int k=0; k<X2.getRows(); k++)
	{
		double dist = sqrt(dist2Active(X, row, X2, k))*inverseWidth;
		for(unsigned int j=0; j<X2.getCols(); j++)
			{
			// ddist_dX = (X[:, None, :] - X2[None, :, :]) / self.lengthscale ** 2 / np.where(dist != 0., dist, np.inf)
			double ddist_dX = (X2.getVal(k, j) - X.getVal(row, j)) * inverseWidth * inverseWidth;
			if (dist != 0) {
				ddist_dX /= dist;
			} else {
				ddist_dX = 0;
			}
			// dK_dX = -np.transpose(self.variance * np.exp(-dist) * ddist_dX, (1, 0, 2))
			double val = variance * exp(-dist) * ddist_dX;
			if(addG)
				gX.addVal(val, k, j);
			else
				gX.setVal(val, k, j);
		}
	}
}
// gradient of the kernel function w.r.t. the data - some special diagonal version?
void CExpKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CExpKern::getWhite() const
{
  return 0.0;
}

// gradient of the kernel function w.r.t. the parameters (0:inverseWidth=1/gamma, 1:variance=alpha, with two data matrices given)
void CExpKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
	DIMENSIONMATCH(g.getRows()==1);
	DIMENSIONMATCH(g.getCols()==nParams);
	DIMENSIONMATCH(X.getRows()==covGrad.getRows());
	DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
	double g1=0.0;
	double g2=0.0;
	const unsigned int nrows = X.getRows();
	const unsigned int ncols = X2.getRows();
	const bool useWork = hasRectWorkspace(X, X2);
	const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

	for(unsigned int j=0; j<nrows; j++)
	{
		for(unsigned int i=0; i<ncols; i++)
		{
			double dist2 = 0.0;
			double k = 0.0;
			if(useWork)
			{
				dist2 = rectR2(j, i);
				k = rectK(j, i) * invVar;
			}
			else
			{
				dist2 = dist2Active(X, j, X2, i);
				k = exp(-sqrt(dist2) * inverseWidth);
			}
			double dist = sqrt(dist2) * inverseWidth;
			double invdist = (dist != 0.0) ? (1.0 / dist) : 0.0;
			g2 += k * covGrad.getVal(j,i);
			double dl = - dist2 * k * inverseWidth * variance * invdist;
			g1 += dl * covGrad.getVal(j,i);
		}
	}
	g.setVal(g1, 0);
	g.setVal(g2, 1);
	if(regularise)
		addPriorGrad(g);
}

// gradient of the kernel function w.r.t. the parameters (0:inverseWidth, 1:variance, with one data matrix given)
void CExpKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
	getGradParams(g, X, X, covGrad, regularise); // just call it like the non-sym. case
	return; // it could be sped up by exploiting the fact it's symmetric
}

double CExpKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CExpKern");
}
double CExpKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CExpKern");
}
//////////////////////////////////////////////////////////////////////////////////////////////


// the Rational Quadratic kernel, in GPy's form (CIP-0070):
//   k = variance*(1 + r^2/2)^(-alpha),  r = |x-x'|/lengthScale.
// GPmat, and streams written before CIP-0070, divide r^2 by alpha as well, so
// their lengthscale is lengthScale/sqrt(alpha).
namespace {

const char* const RATQUAD_FORM_KEY = "lengthScaleForm";

// True if the stream holds the GPy form; older streams have no key.
bool readRatQuadForm(istream& in)
{
  const streampos pos = in.tellg();
  string line;
  if(ndlstrutil::getline(in, line))
  {
    vector<string> tokens;
    ndlstrutil::tokenise(tokens, line, "=");
    if(tokens.size() == 2 && tokens[0] == RATQUAD_FORM_KEY)
    {
      if(tokens[1] != "gpy")
        throw ndlexceptions::StreamFormatError(RATQUAD_FORM_KEY, "Unknown rational quadratic form, " + tokens[1] + ".");
      return true;
    }
  }
  in.clear();
  in.seekg(pos);
  return false;
}

// Parameters 0 and 1 are alpha and lengthScale.
void ratQuadFromGpmat(CKern& kern)
{
  kern.setParam(kern.getParam(1)*sqrt(kern.getParam(0)), 1);
}

} // namespace

CRatQuadKern::CRatQuadKern() : CStationaryKern()
{
  _init();
}
CRatQuadKern::CRatQuadKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CRatQuadKern::CRatQuadKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CRatQuadKern::CRatQuadKern(const CRatQuadKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  alpha = kern.alpha;
  lengthScale = kern.lengthScale;
}
// Class destructor
CRatQuadKern::~CRatQuadKern()
{
}
void CRatQuadKern::writeFormToStream(ostream& out) const
{
  writeToStream(out, RATQUAD_FORM_KEY, "gpy");
}
void CRatQuadKern::readParamsFromStream(istream& in)
{
  const bool isGpyForm = readRatQuadForm(in);
  CKern::readParamsFromStream(in);
  if(!isGpyForm)
    ratQuadFromGpmat(*this);
}
#ifdef _NDLMATLAB
void CRatQuadKern::addParamToMxArray(mxArray* matlabArray) const
{
  CKern::addParamToMxArray(matlabArray);
  mxSetField(matlabArray, 0, "lengthScale", convertMxArray(lengthScale/sqrt(alpha)));
}
void CRatQuadKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  CKern::extractParamFromMxArray(matlabArray);
  ratQuadFromGpmat(*this);
}
#endif
double CRatQuadKern::getVariance() const
{
  return variance;
}
void CRatQuadKern::_init()
{
  nParams = 3;
  setType("ratquad");
  setName("Rational Quadratic");
  setParamName("alpha", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("lengthScale", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(true);
}
void CRatQuadKern::setInitParam()
{
  alpha = 1.0;
  lengthScale = 1.0;
  variance = 1.0;
}

inline double CRatQuadKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CRatQuadKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CRatQuadKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    alpha = val;
    break;
  case 1:
    lengthScale = val;
    break;
  case 2:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CRatQuadKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return alpha;
    break;
  case 1:
    return lengthScale;
    break;
  case 2:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}

void CRatQuadKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 0.5/(lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double n2 = X.dist2Row(row, X2, k);
    double ratquadPart = alpha*variance*pow((1+n2*wi2),-(alpha+1))/(lengthScale*lengthScale);
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = ratquadPart*(X2.getVal(k, j)-X.getVal(row, j));
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CRatQuadKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CRatQuadKern::getWhite() const
{
  return 0.0;
}

void CRatQuadKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  double wi2=0.5/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<ncols; i++)
    {
      double dist2 = 0.0;
      double kbase = 0.0;
      if(useWork)
      {
        dist2 = rectR2(j, i);
        kbase = rectK(j, i) * invVar;
      }
      else
      {
        dist2 = dist2Active(X, j, X2, i);
        kbase = pow(1.0 + dist2*wi2, -alpha);
      }
      double baseVal = (1+dist2*wi2);
      double kbase2 = -alpha*kbase/baseVal;
      double cgVal = covGrad.getVal(j,i);
      double kcg_ij = kbase*cgVal;
      g1 -= cgVal*log(baseVal)*kbase;
      g2 -= cgVal*(dist2*kbase2);
      g3 += kcg_ij;                   
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2*variance*2*wi2/lengthScale, 1);
  g.setVal(g3, 2);
  if(regularise)
    addPriorGrad(g);
}

void CRatQuadKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  double wi2=0.5/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const bool useWork = hasSymWorkspace(X);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double dist2 = 0.0;
      double kbase = 0.0;
      if(useWork)
      {
        dist2 = symR2(i, j);
        kbase = symK(i, j) * invVar;
      }
      else
      {
        dist2 = dist2Active(X, i, X, j);
        kbase = pow(1.0 + dist2*wi2, -alpha);
      }
      double baseVal = (1+dist2*wi2);
      double kbase2 = -alpha*kbase/baseVal;
      double cgVal = covGrad.getVal(j,i);
      double kcg_ij = kbase*cgVal;
      g1 -= cgVal*log(baseVal)*kbase;
      g2 -= cgVal*(dist2*kbase2);
      g3 += kcg_ij;                   
    }
    g3+=0.5*covGrad.getVal(j, j);
  }
  g.setVal(2.0*g1*variance, 0);
  g.setVal(4.0*g2*variance*wi2/lengthScale, 1);
  g.setVal(2.0*g3, 2);
  if(regularise)
    addPriorGrad(g);
}

double CRatQuadKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CRatQuadKern.");
}
double CRatQuadKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CRatQuadKern.");
}


// the Matern 3/2 kernel.
CMatern32Kern::CMatern32Kern() : CStationaryKern()
{
  _init();
}
CMatern32Kern::CMatern32Kern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMatern32Kern::CMatern32Kern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CMatern32Kern::CMatern32Kern(const CMatern32Kern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
}
// Class destructor
CMatern32Kern::~CMatern32Kern()
{
}
double CMatern32Kern::getVariance() const
{
  return variance;
}
void CMatern32Kern::_init()
{
  nParams = 2;
  setType("matern32");
  setName("Matern dof=3/2");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CMatern32Kern::setInitParam()
{
  lengthScale = 1.0;
  variance = 1.0;
}

inline double CMatern32Kern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CMatern32Kern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CMatern32Kern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CMatern32Kern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
    break;
  case 1:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}

void CMatern32Kern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2= 3.0/(lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double n2 = dist2Active(X, row, X2, k);
    double sqrtn2wi2 = sqrt(n2*wi2);
    double expmSqrtn2wi2 = exp(-sqrtn2wi2);
    double K = variance*(1+sqrtn2wi2)*expmSqrtn2wi2;
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double ratio;
      if(sqrtn2wi2 != 0)
	ratio = (X2.getVal(k, j)-X.getVal(row, j))/sqrtn2wi2;
      else
	ratio = 1.0;
      double val = wi2*ratio*(K-variance*expmSqrtn2wi2);
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CMatern32Kern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CMatern32Kern::getWhite() const
{
  return 0.0;
}

void CMatern32Kern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  double wi2=3.0/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<ncols; i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double n2 = 0.0;
      double sqrtn2wi2 = 0.0;
      double k = 0.0;
      if(useWork)
      {
        n2 = rectR2(j, i);
        sqrtn2wi2 = scaleFactor() * sqrt(n2);
        k = rectK(j, i) * invVar;
      }
      else
      {
        n2 = dist2Active(X, j, X2, i);
        sqrtn2wi2 = sqrt(n2*wi2);
        k = (1+sqrtn2wi2)*exp(-sqrtn2wi2);
      }
      double expmsq = (sqrtn2wi2 == 0.0) ? 1.0 : (k / (1.0 + sqrtn2wi2));
      double ratio;
      if(sqrtn2wi2==0.0)
	ratio = 1.0;
      else
	ratio = n2/sqrtn2wi2;
      g1 += cgVal*wi2/lengthScale*ratio*(k-expmsq);
      g2 += cgVal*k;
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}

void CMatern32Kern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  double wi2=3.0/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const bool useWork = hasSymWorkspace(X);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double n2 = 0.0;
      double sqrtwi2n2 = 0.0;
      double k = 0.0;
      if(useWork)
      {
	n2 = symR2(i, j);
	sqrtwi2n2 = scaleFactor() * sqrt(n2);
	k = symK(i, j) * invVar;
      }
      else
      {
	n2 = dist2Active(X, i, X, j);
	sqrtwi2n2 = sqrt(n2*wi2);
	k = (1+sqrtwi2n2)*exp(-sqrtwi2n2);
      }
      double ratio;
      if(sqrtwi2n2==0.0)
	ratio = 1.0;
      else
	ratio = n2/sqrtwi2n2;
      double expmsqrtwi2n2 = (sqrtwi2n2 == 0.0) ? 1.0 : (k / (1.0 + sqrtwi2n2));
      double cgVal = covGrad.getVal(j,i);
      g1 += cgVal*wi2/lengthScale*ratio*(k-expmsqrtwi2n2);
      g2 += cgVal*k;
    }
    g2 += 0.5*covGrad.getVal(j, j);
  }
  g.setVal(2.0*g1*variance, 0);
  g.setVal(2.0*g2, 1);
  if(regularise)
    addPriorGrad(g);
}

double CMatern32Kern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern32Kern");
  
}
double CMatern32Kern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern32Kern"); 
}

// the Matern 5/2 kernel.
CMatern52Kern::CMatern52Kern() : CStationaryKern()
{
  _init();
}
CMatern52Kern::CMatern52Kern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMatern52Kern::CMatern52Kern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CMatern52Kern::CMatern52Kern(const CMatern52Kern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
}
// Class destructor
CMatern52Kern::~CMatern52Kern()
{
}
double CMatern52Kern::getVariance() const
{
  return variance;
}
void CMatern52Kern::_init()
{
  nParams = 2;
  setType("matern52");
  setName("Matern dof=5/2");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CMatern52Kern::setInitParam()
{
  lengthScale = 1.0;
  variance = 1.0;
}

inline double CMatern52Kern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CMatern52Kern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CMatern52Kern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CMatern52Kern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
    break;
  case 1:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CMatern52Kern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2= 5.0/(lengthScale*lengthScale);
  double n2 = 0.0;
  double n2wi2 = 0.0;
  double sqrtn2wi2 = 0.0;
  double K = 0.0;
  double ratio = 0.0;
  double val = 0.0;
  double expmSqrtn2wi2 = 0.0;
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    n2 = dist2Active(X, row, X2, k);
    n2wi2 = n2*wi2;
    sqrtn2wi2 = sqrt(n2wi2);
    expmSqrtn2wi2 = exp(-sqrtn2wi2);
    K = variance*(1+sqrtn2wi2+n2wi2/3.0)*expmSqrtn2wi2;
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      if(sqrtn2wi2 != 0.0)
	ratio = (X2.getVal(k, j)-X.getVal(row, j))/sqrtn2wi2;
      else
	ratio = 1.0;
      val = wi2*ratio*(K-variance*expmSqrtn2wi2)-variance*2.0*wi2/3.0*(X2.getVal(k, j)-X.getVal(row, j))*expmSqrtn2wi2;
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  } 
}
void CMatern52Kern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CMatern52Kern::getWhite() const
{
  return 0.0;
}

void CMatern52Kern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  double wi2=5.0/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<ncols; i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double n2 = 0.0;
      double k = 0.0;
      if(useWork)
      {
        n2 = rectR2(j, i);
        k = rectK(j, i) * invVar;
      }
      else
      {
        n2 = dist2Active(X, j, X2, i);
      }
      double n2wi2 = n2*wi2;
      double sqrtn2wi2 = sqrt(n2wi2);
      double expmsqrtn2wi2 = exp(-sqrtn2wi2);
      if(!useWork)
        k = (1+sqrtn2wi2+n2wi2/3.0)*expmsqrtn2wi2;
      double ratio;
      if(sqrtn2wi2==0.0)
	ratio = 1.0;
      else
	ratio = n2/sqrtn2wi2;
      g1 += cgVal*(wi2/lengthScale*ratio*(k-expmsqrtn2wi2)-2.0*wi2/(3.0*lengthScale)*n2*expmsqrtn2wi2);
      g2 += cgVal*k;
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}

void CMatern52Kern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  double wi2=5.0/(lengthScale*lengthScale);
  const unsigned int nrows = X.getRows();
  const bool useWork = hasSymWorkspace(X);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;

  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double n2 = 0.0;
      double k = 0.0;
      if(useWork)
      {
	n2 = symR2(i, j);
	k = symK(i, j) * invVar;
      }
      else
      {
	n2 = dist2Active(X, i, X, j);
      }
      double n2wi2 = n2*wi2;
      double sqrtwi2n2 = sqrt(n2wi2);
      double ratio;
      if(sqrtwi2n2==0.0)
	ratio = 1.0;
      else
	ratio = n2/sqrtwi2n2;
      double expmsqrtwi2n2 = exp(-sqrtwi2n2);
      double cgVal = covGrad.getVal(j,i);
      if(!useWork)
        k = (1+sqrtwi2n2+n2wi2/3.0)*expmsqrtwi2n2;
      g1 += cgVal*(wi2/lengthScale*ratio*(k-expmsqrtwi2n2)-2.0*wi2/(3.0*lengthScale)*n2*expmsqrtwi2n2);
      g2 += cgVal*k;
    }
    g2 += 0.5*covGrad.getVal(j, j);
  }
  g.setVal(2.0*g1*variance, 0);
  g.setVal(2.0*g2, 1);
  if(regularise)
    addPriorGrad(g);
}

double CMatern52Kern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern52Kern");
  
}
double CMatern52Kern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern52Kern"); 
}


// the Linear kernel.
CLinKern::CLinKern() : CKern()
{
  _init();
}
CLinKern::CLinKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CLinKern::CLinKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CLinKern::CLinKern(const CLinKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
}
// Class destructor
CLinKern::~CLinKern()
{
}
double CLinKern::getVariance() const
{
  return variance;
}
void CLinKern::_init()
{
  nParams = 1;
  setType("lin");
  setName("linear");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(false);
}
void CLinKern::setInitParam()
{
  variance = 1.0;
}

double CLinKern::diagComputeElement(const CMatrix& X, unsigned int index1) const
{
  return variance*X.norm2Row(index1);  
}
// Parameters are kernel parameters
void CLinKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CLinKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CLinKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());  

  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += variance*X2.getVal(k, j);
      gX.setVal(val, k, j);
    }
  }
}

void CLinKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
  {
    gX.deepCopy(X);
    gX.scale(2.0*variance);
  }
  else
  {
    gX.axpy(X, 2.0*variance);
  }
}
double CLinKern::getWhite() const
{
  return 0.0;
}

double CLinKern::computeElement(const CMatrix& X1, unsigned int index1, 
				const CMatrix& X2, unsigned int index2) const
{
  return variance*X1.dotRowRow(index1, X2, index2);
}

void CLinKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                          unsigned int i, unsigned int start, unsigned int end) const
{
  if(!isDefaultActiveDims() || X.getCols() != getInputDim())
  {
    CKern::computeRow(k, X, sqNorms, i, start, end);
    return;
  }
  X.dotRowRange(k + start, i, start, end, variance);
}
void CLinKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  K.setSymmetric(true);
  K.syrk(X, variance, 0.0, "u", "n");
}

void CLinKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  K.gemm(X, X2, variance, 0.0, "n", "t");
}
void CLinKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  K.gemvRowRow(0, X, X2, row, variance, 0.0, "n");
}
double CLinKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index==0);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double dot;
  double g1=0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      dot = X.dotRowRow(i, X2, j);
      g1 += dot*covGrad.getVal(i, j);
    }
  return g1;
}
double CLinKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index==0);
  DIMENSIONMATCH(X.rowsMatch(covGrad));
  MATRIXPROPERTIES(covGrad.isSquare());
  double dot;
  double g1=0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
    {
      dot = X.dotRowRow(i, X, j);
      g1 += dot*covGrad.getVal(i, j);
    }
  return g1;
}
void CLinKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad, bool regularise) const
{
  // K_ii = variance * ||x_i||^2 → ∂diag/∂variance = ||x_i||^2.
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==getNumParams());
  DIMENSIONMATCH(cvGrad.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrad.getCols()==1);
  double s = 0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    s += cvGrad.getVal(i) * X.norm2Row(i);
  g.setVal(s, 0);
  if(regularise)
    addPriorGrad(g);
}
void CLinKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  // dk(z,x)/dx = sigma z  =>  gX += sigma gKuf^T Z.
  DIMENSIONMATCH(gKuf.getRows()==Z.getRows() && gKuf.getCols()==X.getRows());
  DIMENSIONMATCH(gX.getRows()==X.getRows() && gX.getCols()==Z.getCols());
  gX.gemm(gKuf, Z, variance, 1.0, "t", "n");
}
void CLinKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuu, const CMatrix& gKuf,
                             const CMatrix* /*KuuCached*/,
                             const CMatrix* /*KufCached*/) const
{
  // ∂k(z,x)/∂z = σ x; after ×2 on Kuu and diag replace (no-op for Lin):
  // gZ = σ gKuf X + 2σ gKuu Z. (no K matrices — caches unused)
  const unsigned int M = Z.getRows();
  const unsigned int N = X.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuu.getRows()==M && gKuu.getCols()==M);
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);
  gZ.resize(M, d);
  gZ.gemm(gKuf, X, variance, 0.0, "n", "n");
  CMatrix gZuu(M, d);
  gZuu.gemm(gKuu, Z, 2.0 * variance, 0.0, "n", "n");
  gZ.axpy(gZuu, 1.0);
}
  

CMlpKern::CMlpKern() : CKern()
{
  _init();
}
CMlpKern::CMlpKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMlpKern::CMlpKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CMlpKern::CMlpKern(const CMlpKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  weightVariance = kern.weightVariance;
  biasVariance = kern.biasVariance;
}
// Class destructor
CMlpKern::~CMlpKern()
{
}
double CMlpKern::getVariance() const
{
  return variance;
}
void CMlpKern::_init()
{
  nParams = 3;
  setType("mlp");
  setName("MLP");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);
}
void CMlpKern::setInitParam()
{
  weightVariance = 10.0;
  biasVariance = 10.0;
  variance = 1.0;
  initParamBlockLeaves();
}

inline double CMlpKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double numer=weightVariance*X.norm2Row(index)+biasVariance;  
  double denom = numer+1.0;
  return variance*asin(numer/denom);
}
// Parameters are kernel parameters
void CMlpKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    weightVariance = val;
    break;
  case 1:
    biasVariance = val;
    break;
  case 2:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  syncParamBlockEntry(paramNo, val);
}
double CMlpKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return weightVariance;
    break;
  case 1:
    return biasVariance;
    break;
  case 2:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}

// out(p,:) += sum_q G(p,q) dk(a_p, b_q)/da_p for k = var asin(n/sqrt(a b)),
// n = w <a,b>_s + beta, a = w |a|_s^2 + beta + 1 (<.,.>_s weighted by per-dimension
// scales when scales != 0).  With c = var w / (sqrt(1-u^2) sqrt(a b)) the gradient is
// c s (b_q - (n/a_p) a_p); both sums are GEMMs over the P x Q matrix T = G (.) c.
// CIP-003F A2.
static void mlpFirstArgGrad(CMatrix& out, const CMatrix& G, const CMatrix& A,
                            const CMatrix& Bm, double w, double beta, double var,
                            const CMatrix* scales)
{
  const unsigned int P = A.getRows();
  const unsigned int Q = Bm.getRows();
  const unsigned int d = A.getCols();
  DIMENSIONMATCH(G.getRows()==P && G.getCols()==Q);
  DIMENSIONMATCH(Bm.getCols()==d);
  DIMENSIONMATCH(out.getRows()==P && out.getCols()==d);
  CMatrix As(A), Bs(Bm);
  if(scales != 0)
    for(unsigned int j=0; j<d; j++)
    {
      const double sq = sqrt(scales->getVal(j));
      As.scaleCol(j, sq);
      Bs.scaleCol(j, sq);
    }
  CMatrix N(P, Q);
  N.gemm(As, Bs, 1.0, 0.0, "n", "t");
  vector<double> aP(P), bQ(Q);
  for(unsigned int p=0; p<P; p++)
    aP[p] = w * As.norm2Row(p) + beta + 1.0;
  for(unsigned int q=0; q<Q; q++)
    bQ[q] = w * Bs.norm2Row(q) + beta + 1.0;
  CMatrix T(P, Q);
  vector<double> r(P, 0.0);
  for(unsigned int q=0; q<Q; q++)
    for(unsigned int p=0; p<P; p++)
    {
      const double n = w * N.getVal(p, q) + beta;
      const double ab = sqrt(aP[p] * bQ[q]);
      const double u = n / ab;
      const double c = var * w / (sqrt(1.0 - u * u) * ab);
      const double t = G.getVal(p, q) * c;
      T.setVal(t, p, q);
      r[p] += t * n / aP[p];
    }
  CMatrix R(P, d);
  R.gemm(T, Bm, 1.0, 0.0, "n", "n");
  for(unsigned int p=0; p<P; p++)
    for(unsigned int j=0; j<d; j++)
    {
      double v = R.getVal(p, j) - r[p] * A.getVal(p, j);
      if(scales != 0)
        v *= scales->getVal(j);
      out.addVal(v, p, j);
    }
}
// Shared by CMlpKern / CMlpardKern: gZ = d/dZ of <gKuf, K_uf> + <gKuu, K_uu>.
static void mlpInducingGradZ(CMatrix& gZ, const CKern& kern, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuu, const CMatrix& gKuf, double w, double beta,
                             double var, const CMatrix* scales)
{
  const unsigned int M = Z.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuu.getRows()==M && gKuu.getCols()==M);
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==X.getRows());
  DIMENSIONMATCH(X.getCols()==d);
  gZ.resize(M, d);
  gZ.zeros();
  mlpFirstArgGrad(gZ, gKuf, Z, X, w, beta, var, scales);
  // K_uu is symmetric: factor 2 off the diagonal; the diagonal uses the full
  // d k(z,z)/dz from getDiagGradX.
  CMatrix Gu(gKuu);
  Gu.scale(2.0);
  for(unsigned int i=0; i<M; i++)
    Gu.setVal(0.0, i, i);
  mlpFirstArgGrad(gZ, Gu, Z, Z, w, beta, var, scales);
  CMatrix dgKX(M, d);
  kern.getDiagGradX(dgKX, Z);
  for(unsigned int i=0; i<M; i++)
    for(unsigned int j=0; j<d; j++)
      gZ.addVal(dgKX.getVal(i, j) * gKuu.getVal(i, i), i, j);
}
void CMlpKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  DIMENSIONMATCH(gKuf.getRows()==Z.getRows() && gKuf.getCols()==X.getRows());
  DIMENSIONMATCH(gX.getRows()==X.getRows() && gX.getCols()==Z.getCols());
  CMatrix G(X.getRows(), Z.getRows());
  for(unsigned int m=0; m<Z.getRows(); m++)
    for(unsigned int b=0; b<X.getRows(); b++)
      G.setVal(gKuf.getVal(m, b), b, m);
  mlpFirstArgGrad(gX, G, X, Z, weightVariance, biasVariance, variance, 0);
}
void CMlpKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                             const CMatrix& gKuu, const CMatrix& gKuf,
                             const CMatrix* /*KuuCached*/,
                             const CMatrix* /*KufCached*/) const
{
  mlpInducingGradZ(gZ, *this, Z, X, gKuu, gKuf, weightVariance, biasVariance, variance, 0);
}
void CMlpKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double denomPart1 = weightVariance*X.norm2Row(row) + biasVariance + 1.0;
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double numer=weightVariance*X.dotRowRow(row, X2, k) + biasVariance;
    double denomPart2=weightVariance*X2.norm2Row(k) + biasVariance + 1.0;
    double denom=sqrt(denomPart1*denomPart2);
    double arg = numer/denom;
    double kval=variance*weightVariance/sqrt(1-arg*arg);
    
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += (X2.getVal(k, j)/denom-X.getVal(row, j)*denomPart2*numer/(denom*denom*denom))*kval;
      gX.setVal(val, k, j);
    }
  } 
}
void CMlpKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double numer=weightVariance*X.norm2Row(i) + biasVariance;
    double denom=numer+1.0;
    double arg=numer/denom;
    double kval=variance*weightVariance/sqrt(1-arg*arg);
    for(unsigned int j=0; j<X.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(i, j);
      val += 2*(1/denom - numer/(denom*denom))*kval*X.getVal(i, j);
      gX.setVal(val, i, j);
    }
  }
}
double CMlpKern::getWhite() const
{
  return 0.0;
}

double CMlpKern::computeElement(const CMatrix& X1, unsigned int index1, 
				const CMatrix& X2, unsigned int index2) const
{
  double numer= weightVariance*X1.dotRowRow(index1, X2, index2) + biasVariance;
  double denom1=weightVariance*X1.norm2Row(index1)+biasVariance+1.0;  
  double denom2=weightVariance*X2.norm2Row(index2)+biasVariance+1.0;  
  return variance*asin(numer/sqrt(denom1*denom2));
}
void CMlpKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                          unsigned int i, unsigned int start, unsigned int end) const
{
  if(!isDefaultActiveDims() || X.getCols() != getInputDim())
  {
    CKern::computeRow(k, X, sqNorms, i, start, end);
    return;
  }
  DIMENSIONMATCH(sqNorms.getRows() == X.getRows());
  X.dotRowRange(k + start, i, start, end, weightVariance);
  const double* norms = sqNorms.getVals();
  const double di = weightVariance*norms[i] + biasVariance + 1.0;
  for(unsigned int j = start; j < end; j++)
  {
    const double dj = weightVariance*norms[j] + biasVariance + 1.0;
    k[j] = variance*asin((k[j] + biasVariance)/sqrt(di*dj));
  }
}
void CMlpKern::compute(CMatrix& K, const CMatrix& X) const
{
  // CIP-002D QW5: syrk for G=XXᵀ then element-wise asin map.
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  const unsigned int N = X.getRows();
  K.syrk(X, 1.0, 0.0, "u", "n");
  K.copySymmetric("u");
  K.setSymmetric(true);
  innerProdi.resize(1, N);
  for(unsigned int i=0; i<N; i++)
    innerProdi.setVal(X.norm2Row(i), i);
  for(unsigned int j=0; j<N; j++)
  {
    const double denomj = weightVariance*innerProdi.getVal(j)+biasVariance+1.0;
    for(unsigned int i=0; i<=j; i++)
    {
      const double denomi = weightVariance*innerProdi.getVal(i)+biasVariance+1.0;
      const double numer = weightVariance*K.getVal(i, j)+biasVariance;
      const double arg = numer/sqrt(denomi*denomj);
      const double kij = variance*asin(arg);
      K.setVal(kij, i, j);
      if(i!=j)
        K.setVal(kij, j, i);
    }
  }
  K.setSymmetric(true);
}
void CMlpKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  // CIP-002D QW5: gemm for G=XX2ᵀ then element-wise asin map.
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  const unsigned int N = X.getRows();
  const unsigned int M = X2.getRows();
  K.gemm(X, X2, 1.0, 0.0, "n", "t");
  innerProdi.resize(1, N);
  innerProdj.resize(1, M);
  for(unsigned int i=0; i<N; i++)
    innerProdi.setVal(X.norm2Row(i), i);
  for(unsigned int j=0; j<M; j++)
    innerProdj.setVal(X2.norm2Row(j), j);
  for(unsigned int j=0; j<M; j++)
  {
    const double denomj = weightVariance*innerProdj.getVal(j)+biasVariance+1.0;
    for(unsigned int i=0; i<N; i++)
    {
      const double denomi = weightVariance*innerProdi.getVal(i)+biasVariance+1.0;
      const double numer = weightVariance*K.getVal(i, j)+biasVariance;
      K.setVal(variance*asin(numer/sqrt(denomi*denomj)), i, j);
    }
  }
}
void CMlpKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row < X2.getRows());
  const unsigned int N = X.getRows();
  for(unsigned int i=0; i<N; i++)
    K.setVal(X.dotRowRow(i, X2, row), i, 0);
  const double denom2 = weightVariance*X2.norm2Row(row)+biasVariance+1.0;
  for(unsigned int i=0; i<N; i++)
  {
    const double denom1 = weightVariance*X.norm2Row(i)+biasVariance+1.0;
    const double numer = weightVariance*K.getVal(i, 0)+biasVariance;
    K.setVal(variance*asin(numer/sqrt(denom1*denom2)), i, 0);
  }
}

// CIP-005B Phase 2: MLP ∂L/∂θ helpers — gemm/syrk Gram plus one map/reduction pass.
static inline void mlpGradParamsAccumPair(double crossProd, double norm2i, double norm2j,
                                          double covG, double w, double b, double v,
                                          double& g1, double& g2, double& g3)
{
  const double numer = w * crossProd + b;
  const double denomi = w * norm2i + b + 1.0;
  const double denomj = w * norm2j + b + 1.0;
  const double denom = sqrt(denomi * denomj);
  const double arg = numer / denom;
  const double baseCovGrad = v / sqrt(1.0 - arg * arg) * covG;
  const double denom3 = denom * denom * denom;
  g1 += baseCovGrad * (crossProd / denom
                       - 0.5 * numer / denom3 * (denomi * norm2j + norm2i * denomj));
  g2 += baseCovGrad * (1.0 / denom
                       - 0.5 * numer / denom3 * ((norm2i + norm2j) * w + 2.0 * b + 2.0));
  g3 += asin(arg) * covG;
}

static void mlpGradParamsAccumDiag(double norm2i, double covG, double w, double b, double v,
                                   double& g1, double& g2, double& g3)
{
  const double numer = w * norm2i + b;
  const double denom = numer + 1.0;
  const double denom3 = denom * denom * denom;
  const double arg = numer / denom;
  const double baseCovGrad = v / sqrt(1.0 - arg * arg) * covG;
  g1 += baseCovGrad * (norm2i / denom - 0.5 * numer / denom3 * (2.0 * denom * norm2i));
  g2 += baseCovGrad * (1.0 / denom
                       - 0.5 * numer / denom3 * (2.0 * w * norm2i + 2.0 * b + 2.0));
  g3 += asin(arg) * covG;
}

static void mlpFillRowNorm2Unweighted(CMatrix& norms, const CMatrix& X)
{
  norms.resize(1, X.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    norms.setVal(X.norm2Row(i), i);
}

static void mlpGradParamsBulkRect(const CMatrix& G, const CMatrix& norm2i, const CMatrix& norm2j,
                                  const CMatrix& covGrad, double w, double b, double v,
                                  double& g1, double& g2, double& g3)
{
  const unsigned int N = G.getRows();
  const unsigned int M = G.getCols();
  DIMENSIONMATCH(covGrad.getRows() == N && covGrad.getCols() == M);
  g1 = g2 = g3 = 0.0;
  const double* gp = G.getVals();
  const double* cgp = covGrad.getVals();
  for(unsigned int j = 0; j < M; j++)
  {
    const double n2j = norm2j.getVal(j);
    for(unsigned int i = 0; i < N; i++)
    {
      const size_t ix = (size_t)i + (size_t)N * j;
      mlpGradParamsAccumPair(gp[ix], norm2i.getVal(i), n2j, cgp[ix], w, b, v, g1, g2, g3);
    }
  }
}

static void mlpGradParamsBulkSym(const CMatrix& G, const CMatrix& norm2i, const CMatrix& covGrad,
                                 double w, double b, double v,
                                 double& g1, double& g2, double& g3)
{
  const unsigned int N = G.getRows();
  MATRIXPROPERTIES(G.isSquare());
  MATRIXPROPERTIES(covGrad.isSymmetric());
  g1 = g2 = g3 = 0.0;
  for(unsigned int j = 0; j < N; j++)
    for(unsigned int i = 0; i < j; i++)
      mlpGradParamsAccumPair(G.getVal(i, j), norm2i.getVal(i), norm2i.getVal(j),
                             covGrad.getVal(i, j), w, b, v, g1, g2, g3);
  g1 *= 2.0;
  g2 *= 2.0;
  g3 *= 2.0;
  for(unsigned int i = 0; i < N; i++)
    mlpGradParamsAccumDiag(norm2i.getVal(i), covGrad.getVal(i, i), w, b, v, g1, g2, g3);
}

static void mlpArdFillGram(CMatrix& G, CMatrix& norm2i, CMatrix& norm2j,
                           const CMatrix& X, const CMatrix& X2, const CMatrix& scales)
{
  CMatrix Xs(X), X2s(X2);
  for(unsigned int j = 0; j < X.getCols(); j++)
  {
    const double sq = sqrt(scales.getVal(j));
    Xs.scaleCol(j, sq);
    X2s.scaleCol(j, sq);
  }
  G.gemm(Xs, X2s, 1.0, 0.0, "n", "t");
  norm2i.resize(1, X.getRows());
  norm2j.resize(1, X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    norm2i.setVal(Xs.norm2Row(i), i);
  for(unsigned int j = 0; j < X2.getRows(); j++)
    norm2j.setVal(X2s.norm2Row(j), j);
}

static void mlpGradParamsBulkRectScales(CMatrix& gscales,
                                        const CMatrix& X, const CMatrix& X2,
                                        const CMatrix& G, const CMatrix& norm2i,
                                        const CMatrix& norm2j, const CMatrix& covGrad,
                                        double w, double b, double v)
{
  const unsigned int N = X.getRows();
  const unsigned int M = X2.getRows();
  const unsigned int d = X.getCols();
  gscales.zeros();
  for(unsigned int j = 0; j < M; j++)
  {
    const double n2j = norm2j.getVal(j);
    const double denomj = w * n2j + b + 1.0;
    for(unsigned int i = 0; i < N; i++)
    {
      const double cross = G.getVal(i, j);
      const double n2i = norm2i.getVal(i);
      const double numer = w * cross + b;
      const double denomi = w * n2i + b + 1.0;
      const double denom = sqrt(denomi * denomj);
      const double arg = numer / denom;
      const double baseCovGrad = v / sqrt(1.0 - arg * arg) * covGrad.getVal(i, j);
      const double denom3 = denom * denom * denom;
      for(unsigned int k = 0; k < d; k++)
      {
        const double xik = X.getVal(i, k);
        const double xjk = X2.getVal(j, k);
        gscales.addVal((xik * xjk / denom
                        - 0.5 * numer / denom3 * (xik * xik * denomj + xjk * xjk * denomi))
                           * baseCovGrad * w,
                       k);
      }
    }
  }
}

static void mlpGradParamsBulkSymScales(CMatrix& gscales, const CMatrix& X,
                                       const CMatrix& G, const CMatrix& norm2i,
                                       const CMatrix& covGrad,
                                       double w, double b, double v)
{
  const unsigned int N = X.getRows();
  const unsigned int d = X.getCols();
  gscales.zeros();
  for(unsigned int j = 0; j < N; j++)
  {
    const double n2j = norm2i.getVal(j);
    const double denomj = w * n2j + b + 1.0;
    for(unsigned int i = 0; i < j; i++)
    {
      const double cross = G.getVal(i, j);
      const double n2i = norm2i.getVal(i);
      const double numer = w * cross + b;
      const double denomi = w * n2i + b + 1.0;
      const double denom = sqrt(denomi * denomj);
      const double arg = numer / denom;
      const double baseCovGrad = v / sqrt(1.0 - arg * arg) * covGrad.getVal(i, j);
      const double denom3 = denom * denom * denom;
      for(unsigned int k = 0; k < d; k++)
      {
        const double xik = X.getVal(i, k);
        const double xjk = X.getVal(j, k);
        gscales.addVal((xik * xjk / denom
                        - 0.5 * numer / denom3 * (xik * xik * denomj + xjk * xjk * denomi))
                           * baseCovGrad * w,
                       k);
      }
    }
  }
  gscales.scale(2.0);
  for(unsigned int i = 0; i < N; i++)
  {
    const double n2i = norm2i.getVal(i);
    const double numer = w * n2i + b;
    const double denom = numer + 1.0;
    const double denom3 = denom * denom * denom;
    const double arg = numer / denom;
    const double baseCovGrad = v / sqrt(1.0 - arg * arg) * covGrad.getVal(i, i);
    for(unsigned int k = 0; k < d; k++)
    {
      const double xik = X.getVal(i, k);
      gscales.addVal((xik * xik / denom - 0.5 * numer / denom3 * (2.0 * xik * xik * denom))
                         * baseCovGrad * w,
                     k);
    }
  }
}

void CMlpKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const double w = weightVariance;
  const double b = biasVariance;
  const double v = variance;
  mlpFillRowNorm2Unweighted(innerProdi, X);
  mlpFillRowNorm2Unweighted(innerProdj, X2);
  CMatrix G(X.getRows(), X2.getRows());
  G.gemm(X, X2, 1.0, 0.0, "n", "t");
  double g1, g2, g3;
  // Bulk vs element/syrk-vs-gemm agreement is verified in testKern, not on the
  // hot path: MATCHTOL absolute checks fail under Adam (BLAS reassociation).
  mlpGradParamsBulkRect(G, innerProdi, innerProdj, covGrad, w, b, v, g1, g2, g3);
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  if(regularise)
    addPriorGrad(g);
}
void CMlpKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  const double w = weightVariance;
  const double b = biasVariance;
  const double v = variance;
  mlpFillRowNorm2Unweighted(innerProdi, X);
  CMatrix G(X.getRows(), X.getRows());
  G.syrk(X, 1.0, 0.0, "u", "n");
  double g1, g2, g3;
  mlpGradParamsBulkSym(G, innerProdi, covGrad, w, b, v, g1, g2, g3);
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  if(regularise)
    addPriorGrad(g);
}
double CMlpKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CMlpKern");
  
}
double CMlpKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CMlpKern");
  
}

// ---- CIP-0028 Phase 1: MLP weight-space inducing (√p Gaussian product) ----
namespace {

// φ = sqrt(π variance / 2) erf(wᵀx̃ / √2) recovers MLP asin (no 2/π).
// K_fu = ∫ φ √p ψ with ψ L²-normalised Gaussian windows on weight space.
// sigmaDiag length D=d+1: isotropic uses (α,...,α,β); ARD uses (α s_0,...,α s_{d-1},β).
inline double mlpWsKfuElementDiag(double variance, const vector<double>& sigmaDiag,
                                  const CMatrix& X, unsigned int n,
                                  const CMatrix& W, unsigned int m, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  BOUNDCHECK(W.getCols() == D);
  BOUNDCHECK(sigmaDiag.size() == D);
  BOUNDCHECK(s > 0.0 && variance >= 0.0);

  const double s2 = s * s;
  const double invS2 = 1.0 / s2;
  double logDetSeff = 0.0;
  double quadW = 0.0;
  double quadMuLamW = 0.0;
  double logAbsSigma = 0.0;
  vector<double> mu(D);
  vector<double> Sdiag(D);
  for(unsigned int j = 0; j < D; j++)
  {
    const double sig2 = sigmaDiag[j];
    BOUNDCHECK(sig2 > 0.0);
    const double lamP = 1.0 / (2.0 * sig2);
    const double lamEff = invS2 + lamP;
    Sdiag[j] = 1.0 / lamEff;
    const double wh = W.getVal(m, j);
    mu[j] = Sdiag[j] * invS2 * wh;
    logDetSeff += log(Sdiag[j]);
    logAbsSigma += log(sig2);
    quadW += wh * wh * invS2;
    quadMuLamW += mu[j] * wh * invS2;
  }

  const double logCsqrtP = -0.25 * (double)D * log(2.0 * M_PI) - 0.25 * logAbsSigma;
  const double logCpsi = 0.25 * (double)D * log(4.0 * M_PI * s2)
                         - 0.5 * (double)D * log(2.0 * M_PI * s2);
  const double logInt = logCsqrtP + logCpsi
                        + 0.5 * (double)D * log(2.0 * M_PI)
                        + 0.5 * logDetSeff
                        + (-0.5 * quadW + 0.5 * quadMuLamW);
  const double intSqrtPPsi = exp(logInt);

  double muDot = mu[d];
  double xSx = Sdiag[d];
  for(unsigned int j = 0; j < d; j++)
  {
    const double xj = X.getVal(n, j);
    muDot += mu[j] * xj;
    xSx += Sdiag[j] * xj * xj;
  }
  const double erfArg = (muDot / sqrt(2.0)) / sqrt(1.0 + xSx);
  const double erfMean = erf(erfArg);
  const double B = sqrt(variance * M_PI / 2.0);
  return B * intSqrtPPsi * erfMean;
}

inline double mlpWsKfuElement(double variance, double weightVar, double biasVar,
                              const CMatrix& X, unsigned int n,
                              const CMatrix& W, unsigned int m, double s)
{
  const unsigned int d = X.getCols();
  vector<double> sigmaDiag(d + 1, weightVar);
  sigmaDiag[d] = biasVar;
  return mlpWsKfuElementDiag(variance, sigmaDiag, X, n, W, m, s);
}

// Analytic isotropic √p Gaussian-product feature state (one n,m).
struct IsoKfuState
{
  double B, I, z, erfz, ep, muDot, xSx, r, s2, invS2;
  vector<double> Sdiag;
  vector<double> mu;
  vector<double> sigmaDiag;
  vector<double> wh;
  vector<double> xt; // x̃ = (x, 1)
};

inline void isoKfuFillState(IsoKfuState& st, double variance, const vector<double>& sigmaDiag,
                            const CMatrix& X, unsigned int n, const CMatrix& W, unsigned int m,
                            double s)
{
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  st.sigmaDiag = sigmaDiag;
  st.s2 = s * s;
  st.invS2 = 1.0 / st.s2;
  st.Sdiag.resize(D);
  st.mu.resize(D);
  st.wh.resize(D);
  st.xt.resize(D);
  double logDetSeff = 0.0;
  double logAbsSigma = 0.0;
  double quadW = 0.0;
  double quadMuLamW = 0.0;
  for(unsigned int j = 0; j < D; j++)
  {
    const double sig2 = sigmaDiag[j];
    const double lamP = 1.0 / (2.0 * sig2);
    const double lamEff = st.invS2 + lamP;
    st.Sdiag[j] = 1.0 / lamEff;
    st.wh[j] = W.getVal(m, j);
    st.mu[j] = st.Sdiag[j] * st.invS2 * st.wh[j];
    logDetSeff += log(st.Sdiag[j]);
    logAbsSigma += log(sig2);
    quadW += st.wh[j] * st.wh[j] * st.invS2;
    quadMuLamW += st.mu[j] * st.wh[j] * st.invS2;
  }
  const double logCsqrtP = -0.25 * (double)D * log(2.0 * M_PI) - 0.25 * logAbsSigma;
  const double logCpsi = 0.25 * (double)D * log(4.0 * M_PI * st.s2)
                         - 0.5 * (double)D * log(2.0 * M_PI * st.s2);
  st.I = exp(logCsqrtP + logCpsi + 0.5 * (double)D * log(2.0 * M_PI)
             + 0.5 * logDetSeff - 0.5 * quadW + 0.5 * quadMuLamW);
  st.B = sqrt(variance * M_PI / 2.0);
  st.muDot = st.mu[d];
  st.xSx = st.Sdiag[d];
  st.xt[d] = 1.0;
  for(unsigned int j = 0; j < d; j++)
  {
    st.xt[j] = X.getVal(n, j);
    st.muDot += st.mu[j] * st.xt[j];
    st.xSx += st.Sdiag[j] * st.xt[j] * st.xt[j];
  }
  st.r = sqrt(1.0 + st.xSx);
  st.z = (st.muDot / sqrt(2.0)) / st.r;
  st.erfz = erf(st.z);
  st.ep = (2.0 / sqrt(M_PI)) * exp(-st.z * st.z);
}

inline void isoAccumX(CMatrix& gX, unsigned int n, const IsoKfuState& st, double gScale)
{
  const unsigned int d = gX.getCols();
  const double pref = gScale * st.B * st.I * st.ep;
  for(unsigned int j = 0; j < d; j++)
  {
    const double dz = (st.mu[j] / sqrt(2.0)) / st.r
                      - st.z * (st.Sdiag[j] * st.xt[j]) / (st.r * st.r);
    gX.addVal(pref * dz, n, j);
  }
}

inline void isoAccumW(CMatrix& gW, unsigned int m, const IsoKfuState& st, double gScale)
{
  const unsigned int D = st.wh.size();
  for(unsigned int k = 0; k < D; k++)
  {
    const double dlogI = st.wh[k] * (-st.invS2 + st.Sdiag[k] / (st.s2 * st.s2));
    const double dI = st.I * dlogI;
    const double dz = (st.Sdiag[k] * st.xt[k] * st.invS2 / sqrt(2.0)) / st.r;
    gW.addVal(gScale * st.B * (dI * st.erfz + st.I * st.ep * dz), m, k);
  }
}

inline double isoDKdS(const IsoKfuState& st, double s)
{
  const unsigned int D = st.wh.size();
  const double invS2 = st.invS2;
  const double dInvS2 = -2.0 / (s * s * s);
  double dlogI = -0.5 * (double)D / s; // ∂logCpsi/∂s
  vector<double> dS(D), dmu(D);
  for(unsigned int j = 0; j < D; j++)
  {
    dS[j] = -st.Sdiag[j] * st.Sdiag[j] * dInvS2;
    dmu[j] = dS[j] * invS2 * st.wh[j] + st.Sdiag[j] * dInvS2 * st.wh[j];
    dlogI += 0.5 * dS[j] / st.Sdiag[j];
    dlogI += st.wh[j] * st.wh[j] / (s * s * s); // ∂(-½ w²/s²)/∂s
    dlogI += 0.5 * (dmu[j] * st.wh[j] * invS2 + st.mu[j] * st.wh[j] * dInvS2);
  }
  const double dI = st.I * dlogI;
  double dmuDot = 0.0;
  double dxSx = 0.0;
  for(unsigned int j = 0; j < D; j++)
  {
    dmuDot += dmu[j] * st.xt[j];
    dxSx += dS[j] * st.xt[j] * st.xt[j];
  }
  const double dr = dxSx / (2.0 * st.r);
  const double dz = ((dmuDot / sqrt(2.0)) * st.r - (st.muDot / sqrt(2.0)) * dr)
                    / (st.r * st.r);
  return st.B * (dI * st.erfz + st.I * st.ep * dz);
}

inline void isoAccumSigma(vector<double>& gSig, const IsoKfuState& st, double gScale)
{
  const unsigned int D = st.sigmaDiag.size();
  for(unsigned int j = 0; j < D; j++)
  {
    const double sig2 = st.sigmaDiag[j];
    const double dS = st.Sdiag[j] * st.Sdiag[j] / (2.0 * sig2 * sig2);
    const double dmu = dS * st.invS2 * st.wh[j];
    const double dlogI = -0.25 / sig2 + 0.5 * dS / st.Sdiag[j]
                         + 0.5 * dmu * st.wh[j] * st.invS2;
    const double dI = st.I * dlogI;
    const double dmuDot = dmu * st.xt[j];
    const double dxSx = dS * st.xt[j] * st.xt[j];
    const double dr = dxSx / (2.0 * st.r);
    const double dz = ((dmuDot / sqrt(2.0)) * st.r - (st.muDot / sqrt(2.0)) * dr)
                      / (st.r * st.r);
    gSig[j] += gScale * st.B * (dI * st.erfz + st.I * st.ep * dz);
  }
}

void mlpIsoGradParamsDiag(CMatrix& g, double variance, const vector<double>& sigmaDiag,
                          bool ardScales, const CMatrix& scales, double weightVar,
                          const CMatrix& X, const CMatrix& W, double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = X.getCols();
  g.zeros();
  IsoKfuState st;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      isoKfuFillState(st, variance, sigmaDiag, X, n, W, m, s);
      const double dKdVar = (st.B / (2.0 * variance)) * st.I * st.erfz;
      vector<double> gSig(d + 1, 0.0);
      isoAccumSigma(gSig, st, wgt);
      if(!ardScales)
      {
        double gAlpha = 0.0;
        for(unsigned int j = 0; j < d; j++)
          gAlpha += gSig[j];
        g.addVal(gAlpha, 0);
        g.addVal(gSig[d], 1);
        g.addVal(wgt * dKdVar, 2);
      }
      else
      {
        double gAlpha = 0.0;
        for(unsigned int j = 0; j < d; j++)
          gAlpha += gSig[j] * scales.getVal(j);
        g.addVal(gAlpha, 0);
        g.addVal(gSig[d], 1);
        g.addVal(wgt * dKdVar, 2);
        for(unsigned int j = 0; j < d; j++)
          g.addVal(gSig[j] * weightVar, 3 + j);
      }
    }
  }
}

void mlpIsoGradWDiag(CMatrix& gW, double variance, const vector<double>& sigmaDiag,
                     const CMatrix& X, const CMatrix& W, double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  gW.resize(M, W.getCols());
  gW.zeros();
  IsoKfuState st;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      isoKfuFillState(st, variance, sigmaDiag, X, n, W, m, s);
      isoAccumW(gW, m, st, wgt);
    }
}

void mlpIsoGradXDiag(CMatrix& gX, double variance, const vector<double>& sigmaDiag,
                     const CMatrix& X, const CMatrix& W, double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  gX.resize(N, X.getCols());
  gX.zeros();
  IsoKfuState st;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      isoKfuFillState(st, variance, sigmaDiag, X, n, W, m, s);
      isoAccumX(gX, n, st, wgt);
    }
}

void mlpIsoGradSDiag(CMatrix& gS, double variance, const vector<double>& sigmaDiag,
                     const CMatrix& X, const CMatrix& W, double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  gS.resize(1, 1);
  gS.zeros();
  IsoKfuState st;
  double acc = 0.0;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      isoKfuFillState(st, variance, sigmaDiag, X, n, W, m, s);
      acc += wgt * isoDKdS(st, s);
    }
  gS.setVal(acc, 0);
}

} // namespace

void CMlpKern::wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(W.getCols() == d + 1);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      Kfu.setVal(mlpWsKfuElement(variance, weightVariance, biasVariance, X, n, W, m, s), n, m);
}

void CMlpardKern::wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(W.getCols() == d + 1);
  BOUNDCHECK(s > 0.0);
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      Kfu.setVal(mlpWsKfuElementDiag(variance, sigmaDiag, X, n, W, m, s), n, m);
}

void CMlpardKern::wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                               const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradParamsDiag(g, variance, sigmaDiag, true, scales, weightVariance, X, W, s, gKfu);
}

void CMlpardKern::wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradWDiag(gW, variance, sigmaDiag, X, W, s, gKfu);
}

void CMlpardKern::wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradXDiag(gX, variance, sigmaDiag, X, W, s, gKfu);
}

void CMlpardKern::wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradSDiag(gS, variance, sigmaDiag, X, W, s, gKfu);
}

void CMlpKern::wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                            const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  CMatrix dummyScales(1, 1);
  mlpIsoGradParamsDiag(g, variance, sigmaDiag, false, dummyScales, weightVariance,
                       X, W, s, gKfu);
}

void CMlpKern::wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradWDiag(gW, variance, sigmaDiag, X, W, s, gKfu);
}

void CMlpKern::wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradXDiag(gX, variance, sigmaDiag, X, W, s, gKfu);
}

void CMlpKern::wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpIsoGradSDiag(gS, variance, sigmaDiag, X, W, s, gKfu);
}

// ---- CIP-0028 ridge erf windows (prior-whitened weight space) ----
namespace {

// GPc MLP feature φ = √(π v / 2) erf(ωᵀ x̂ / √2). Ridge measure: t~N(μ,c_s) along v,
// N(0,I) on the orthogonal complement. Matches CMlpKern::computeElement (v asin, no 2/π).
inline double mlpRidgeKfuElementDiag(double variance, const vector<double>& sigmaDiag,
                                     const CMatrix& X, unsigned int n,
                                     const CMatrix& V, unsigned int m,
                                     double a, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int Dp = d + 1;
  BOUNDCHECK(V.getCols() == Dp);
  BOUNDCHECK(sigmaDiag.size() == Dp);
  BOUNDCHECK(s > 0.0 && variance >= 0.0);

  const double s2 = s * s;
  const double cs = 2.0 * s2 / (2.0 + s2);
  const double mu = a * cs / s2;
  const double Am = pow(2.0 * M_PI, -0.25) * pow(M_PI * s2, -0.25)
                    * sqrt(2.0 * M_PI * cs)
                    * exp(mu * mu / (2.0 * cs) - a * a / (2.0 * s2));
  const double B = sqrt(variance * M_PI / 2.0);

  // x̂ = Σ^{1/2} x̃
  double xhatN2 = 0.0;
  double vtx = 0.0;
  for(unsigned int j = 0; j < d; j++)
  {
    const double xh = sqrt(sigmaDiag[j]) * X.getVal(n, j);
    xhatN2 += xh * xh;
    vtx += V.getVal(m, j) * xh;
  }
  {
    const double xh = sqrt(sigmaDiag[d]); // bias coord of x̃ is 1
    xhatN2 += xh * xh;
    vtx += V.getVal(m, d) * xh;
  }

  const double varLin = xhatN2 - (1.0 - cs) * vtx * vtx;
  const double den = sqrt(1.0 + max(varLin, 0.0));
  const double erfArg = (mu * vtx / sqrt(2.0)) / den;
  return B * Am * erf(erfArg);
}

inline double mlpRidgeKfuElement(double variance, double weightVar, double biasVar,
                                 const CMatrix& X, unsigned int n,
                                 const CMatrix& V, unsigned int m,
                                 double a, double s)
{
  const unsigned int d = X.getCols();
  vector<double> sigmaDiag(d + 1, weightVar);
  sigmaDiag[d] = biasVar;
  return mlpRidgeKfuElementDiag(variance, sigmaDiag, X, n, V, m, a, s);
}

// Analytic ridge feature state for one (n,m); used by all ∂K_fu paths.
struct RidgeKfuState
{
  double B, Am, mu, cs, s2, t, n2, den, z, erfz, ep;
  vector<double> xhat;
  vector<double> v;
};

inline void ridgeKfuFillState(RidgeKfuState& st, double variance, const vector<double>& sigmaDiag,
                              const CMatrix& X, unsigned int n, const CMatrix& V, unsigned int m,
                              double a, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int Dp = d + 1;
  st.s2 = s * s;
  st.cs = 2.0 * st.s2 / (2.0 + st.s2);
  st.mu = a * st.cs / st.s2;
  st.Am = pow(2.0 * M_PI, -0.25) * pow(M_PI * st.s2, -0.25)
          * sqrt(2.0 * M_PI * st.cs)
          * exp(st.mu * st.mu / (2.0 * st.cs) - a * a / (2.0 * st.s2));
  st.B = sqrt(variance * M_PI / 2.0);
  st.xhat.resize(Dp);
  st.v.resize(Dp);
  st.n2 = 0.0;
  st.t = 0.0;
  for(unsigned int j = 0; j < d; j++)
  {
    st.xhat[j] = sqrt(sigmaDiag[j]) * X.getVal(n, j);
    st.v[j] = V.getVal(m, j);
    st.n2 += st.xhat[j] * st.xhat[j];
    st.t += st.v[j] * st.xhat[j];
  }
  st.xhat[d] = sqrt(sigmaDiag[d]);
  st.v[d] = V.getVal(m, d);
  st.n2 += st.xhat[d] * st.xhat[d];
  st.t += st.v[d] * st.xhat[d];
  const double varLin = st.n2 - (1.0 - st.cs) * st.t * st.t;
  st.den = sqrt(1.0 + max(varLin, 0.0));
  st.z = (st.mu * st.t / sqrt(2.0)) / st.den;
  st.erfz = erf(st.z);
  st.ep = (2.0 / sqrt(M_PI)) * exp(-st.z * st.z);
}

inline void ridgeAccumX(CMatrix& gX, unsigned int n, const RidgeKfuState& st,
                        const vector<double>& sigmaDiag, double gScale)
{
  const unsigned int d = gX.getCols();
  const double pref = gScale * st.B * st.Am * st.ep * (st.mu / sqrt(2.0)) / (st.den * st.den * st.den);
  for(unsigned int j = 0; j < d; j++)
  {
    const double dz_dxh = st.v[j] * (1.0 + st.n2) - st.t * st.xhat[j];
    gX.addVal(pref * dz_dxh * sqrt(sigmaDiag[j]), n, j);
  }
}

inline void ridgeAccumVA(CMatrix& gV, CMatrix& ga, unsigned int m, const RidgeKfuState& st,
                         double a, double gScale)
{
  const unsigned int Dp = st.v.size();
  const double prefZ = gScale * st.B * st.Am * st.ep * (st.mu / sqrt(2.0)) / (st.den * st.den * st.den);
  for(unsigned int k = 0; k < Dp; k++)
    gV.addVal(prefZ * st.xhat[k] * (1.0 + st.n2), m, k);

  const double dmu_da = st.cs / st.s2;
  const double dAm_da = st.Am * (st.mu - a) / st.s2;
  const double dz_da = dmu_da * (st.t / sqrt(2.0)) / st.den;
  ga.addVal(gScale * st.B * (dAm_da * st.erfz + st.Am * st.ep * dz_da), m, 0);
}

inline double ridgeDKdS(const RidgeKfuState& st, double a, double s)
{
  const double dcs = 8.0 * s / ((2.0 + s * s) * (2.0 + s * s));
  const double dmu = a * (s * dcs - 2.0 * st.cs) / (s * s * s);
  const double dden = (st.t * st.t * dcs) / (2.0 * st.den);
  const double dz = (st.t / sqrt(2.0)) * (dmu * st.den - st.mu * dden)
                    / (st.den * st.den);
  const double dlogA = -0.5 / s + 0.5 * dcs / st.cs + st.mu * dmu / st.cs
                       - st.mu * st.mu * dcs / (2.0 * st.cs * st.cs)
                       + a * a / (s * s * s);
  const double dAm = st.Am * dlogA;
  return st.B * (dAm * st.erfz + st.Am * st.ep * dz);
}

inline void ridgeAccumSigmaDiag(vector<double>& gSigma, const RidgeKfuState& st,
                                const vector<double>& sigmaDiag, double gScale)
{
  const unsigned int Dp = st.xhat.size();
  const double pref = gScale * st.B * st.Am * st.ep * (st.mu / sqrt(2.0))
                      / (st.den * st.den * st.den);
  for(unsigned int j = 0; j < Dp; j++)
  {
    const double dz_dxh = st.v[j] * (1.0 + st.n2) - st.t * st.xhat[j];
    const double dK_dxh = pref * dz_dxh;
    gSigma[j] += dK_dxh * st.xhat[j] / (2.0 * sigmaDiag[j]);
  }
}

// CIP-003F A3: GEMM-based bulk evaluation of the ridge windows.  The O(N M d)
// work (t = x̂ᵀv for every pair, then P V and Pᵀ X̂ in the gradients) goes
// through BLAS; per-pair scalars (erf, exp) are computed once.  The per-element
// functions above remain the reference (CKern::setLegacyRidge(true)).
bool gRidgeLegacy = false;

struct RidgeBulk
{
  unsigned int N, M, Dp;
  double s2, cs, B, variance;
  CMatrix Xh;             // N x Dp, x̂ = Σ^{1/2} x̃ (bias coordinate appended)
  vector<double> n2;      // |x̂_n|²
  vector<double> mu, Am, aVec;
  CMatrix T, Den, Erf, Ep; // N x M

  void fill(double var, const vector<double>& sigmaDiag, const CMatrix& X,
            const CMatrix& V, const CMatrix& a, double s)
  {
    N = X.getRows();
    M = V.getRows();
    const unsigned int d = X.getCols();
    Dp = d + 1;
    BOUNDCHECK(V.getCols() == Dp);
    BOUNDCHECK(sigmaDiag.size() == Dp);
    BOUNDCHECK(s > 0.0 && var >= 0.0);
    variance = var;
    s2 = s * s;
    cs = 2.0 * s2 / (2.0 + s2);
    B = sqrt(var * M_PI / 2.0);
    vector<double> sq(Dp);
    for(unsigned int j = 0; j < Dp; j++)
      sq[j] = sqrt(sigmaDiag[j]);
    Xh.resize(N, Dp);
    n2.assign(N, 0.0);
    for(unsigned int n = 0; n < N; n++)
    {
      double acc = 0.0;
      for(unsigned int j = 0; j < d; j++)
      {
        const double xh = sq[j] * X.getVal(n, j);
        Xh.setVal(xh, n, j);
        acc += xh * xh;
      }
      Xh.setVal(sq[d], n, d);
      acc += sq[d] * sq[d];
      n2[n] = acc;
    }
    T.resize(N, M);
    T.gemm(Xh, V, 1.0, 0.0, "N", "T");
    mu.resize(M);
    Am.resize(M);
    aVec.resize(M);
    const double a0 = pow(2.0 * M_PI, -0.25) * pow(M_PI * s2, -0.25) * sqrt(2.0 * M_PI * cs);
    for(unsigned int m = 0; m < M; m++)
    {
      const double am = a.getVal(m, 0);
      aVec[m] = am;
      mu[m] = am * cs / s2;
      Am[m] = a0 * exp(mu[m] * mu[m] / (2.0 * cs) - am * am / (2.0 * s2));
    }
    Den.resize(N, M);
    Erf.resize(N, M);
    Ep.resize(N, M);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M; m++)
      {
        const double t = T.getVal(n, m);
        const double varLin = n2[n] - (1.0 - cs) * t * t;
        const double den = sqrt(1.0 + max(varLin, 0.0));
        const double z = (mu[m] * t / sqrt(2.0)) / den;
        Den.setVal(den, n, m);
        Erf.setVal(erf(z), n, m);
        Ep.setVal((2.0 / sqrt(M_PI)) * exp(-z * z), n, m);
      }
  }

  void kfu(CMatrix& Kfu) const
  {
    Kfu.resize(N, M);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M; m++)
        Kfu.setVal(B * Am[m] * Erf.getVal(n, m), n, m);
  }

  // P(n,m) = w B A_m e' (μ_m/√2) / den³  (∂K/∂z weighted by gKfu).
  void weightedP(CMatrix& P, const CMatrix& gKfu) const
  {
    P.resize(N, M);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M; m++)
      {
        const double den = Den.getVal(n, m);
        P.setVal(gKfu.getVal(n, m) * B * Am[m] * Ep.getVal(n, m) * (mu[m] / sqrt(2.0))
                     / (den * den * den),
                 n, m);
      }
  }

  // Q(n,j) = (P V)(n,j) (1+|x̂_n|²) - (Σ_m P t)_n x̂_nj.
  void inputQ(CMatrix& Q, const CMatrix& P, const CMatrix& V) const
  {
    Q.resize(N, Dp);
    Q.gemm(P, V, 1.0, 0.0, "N", "N");
    for(unsigned int n = 0; n < N; n++)
    {
      double r = 0.0;
      for(unsigned int m = 0; m < M; m++)
        r += P.getVal(n, m) * T.getVal(n, m);
      const double scale = 1.0 + n2[n];
      for(unsigned int j = 0; j < Dp; j++)
        Q.setVal(Q.getVal(n, j) * scale - r * Xh.getVal(n, j), n, j);
    }
  }
};

void mlpRidgeGradParamsDiag(CMatrix& g, double variance, const vector<double>& sigmaDiag,
                            bool ardScales, const CMatrix& scales,
                            double weightVar, const CMatrix& X, const CMatrix& V,
                            const CMatrix& a, double s, const CMatrix& gKfu)
{
  if(!gRidgeLegacy)
  {
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    CMatrix P, Q;
    rb.weightedP(P, gKfu);
    rb.inputQ(Q, P, V);
    const unsigned int dd = X.getCols();
    vector<double> gSig(dd + 1, 0.0);
    for(unsigned int n = 0; n < rb.N; n++)
      for(unsigned int j = 0; j <= dd; j++)
        gSig[j] += rb.Xh.getVal(n, j) * Q.getVal(n, j) / (2.0 * sigmaDiag[j]);
    double gVar = 0.0;
    for(unsigned int n = 0; n < rb.N; n++)
      for(unsigned int m = 0; m < rb.M; m++)
        gVar += gKfu.getVal(n, m) * (rb.B / (2.0 * variance)) * rb.Am[m] * rb.Erf.getVal(n, m);
    g.zeros();
    double gAlpha = 0.0;
    for(unsigned int j = 0; j < dd; j++)
      gAlpha += ardScales ? gSig[j] * scales.getVal(j) : gSig[j];
    g.addVal(gAlpha, 0);
    g.addVal(gSig[dd], 1);
    g.addVal(gVar, 2);
    if(ardScales)
      for(unsigned int j = 0; j < dd; j++)
        g.addVal(gSig[j] * weightVar, 3 + j);
    return;
  }
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = X.getCols();
  const unsigned int nParams = g.getCols();
  g.zeros();
  RidgeKfuState st;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      ridgeKfuFillState(st, variance, sigmaDiag, X, n, V, m, a.getVal(m, 0), s);
      // variance (last MLP param before optional ARD scales)
      const double dKdVar = (st.B / (2.0 * variance)) * st.Am * st.erfz;
      // param layout: MLP = [weightVar, biasVar, variance]; ARD adds scales after.
      if(!ardScales)
      {
        vector<double> gSig(d + 1, 0.0);
        ridgeAccumSigmaDiag(gSig, st, sigmaDiag, w);
        double gAlpha = 0.0;
        for(unsigned int j = 0; j < d; j++)
          gAlpha += gSig[j];
        g.addVal(gAlpha, 0);           // weightVariance
        g.addVal(gSig[d], 1);          // biasVariance
        g.addVal(w * dKdVar, 2);       // variance
      }
      else
      {
        vector<double> gSig(d + 1, 0.0);
        ridgeAccumSigmaDiag(gSig, st, sigmaDiag, w);
        double gAlpha = 0.0;
        for(unsigned int j = 0; j < d; j++)
          gAlpha += gSig[j] * scales.getVal(j);
        g.addVal(gAlpha, 0);
        g.addVal(gSig[d], 1);
        g.addVal(w * dKdVar, 2);
        for(unsigned int j = 0; j < d; j++)
          g.addVal(gSig[j] * weightVar, 3 + j);
      }
      (void)nParams;
    }
  }
}

void mlpRidgeGradXDiag(CMatrix& gX, double variance, const vector<double>& sigmaDiag,
                       const CMatrix& X, const CMatrix& V, const CMatrix& a, double s,
                       const CMatrix& gKfu)
{
  if(!gRidgeLegacy)
  {
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    CMatrix P, Q;
    rb.weightedP(P, gKfu);
    rb.inputQ(Q, P, V);
    const unsigned int dd = X.getCols();
    gX.resize(rb.N, dd);
    for(unsigned int n = 0; n < rb.N; n++)
      for(unsigned int j = 0; j < dd; j++)
        gX.setVal(sqrt(sigmaDiag[j]) * Q.getVal(n, j), n, j);
    return;
  }
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  gX.resize(N, X.getCols());
  gX.zeros();
  RidgeKfuState st;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      ridgeKfuFillState(st, variance, sigmaDiag, X, n, V, m, a.getVal(m, 0), s);
      ridgeAccumX(gX, n, st, sigmaDiag, w);
    }
}

void mlpRidgeGradSDiag(CMatrix& gS, double variance, const vector<double>& sigmaDiag,
                       const CMatrix& X, const CMatrix& V, const CMatrix& a, double s,
                       const CMatrix& gKfu)
{
  if(!gRidgeLegacy)
  {
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    const double dcs = 8.0 * s / ((2.0 + s * s) * (2.0 + s * s));
    const double cs = rb.cs;
    double acc = 0.0;
    for(unsigned int m = 0; m < rb.M; m++)
    {
      const double am = rb.aVec[m];
      const double mum = rb.mu[m];
      const double dmu = am * (s * dcs - 2.0 * cs) / (s * s * s);
      const double dlogA = -0.5 / s + 0.5 * dcs / cs + mum * dmu / cs
                           - mum * mum * dcs / (2.0 * cs * cs) + am * am / (s * s * s);
      const double dAm = rb.Am[m] * dlogA;
      for(unsigned int n = 0; n < rb.N; n++)
      {
        const double t = rb.T.getVal(n, m);
        const double den = rb.Den.getVal(n, m);
        const double dden = (t * t * dcs) / (2.0 * den);
        const double dz = (t / sqrt(2.0)) * (dmu * den - mum * dden) / (den * den);
        acc += gKfu.getVal(n, m) * rb.B
               * (dAm * rb.Erf.getVal(n, m) + rb.Am[m] * rb.Ep.getVal(n, m) * dz);
      }
    }
    gS.resize(1, 1);
    gS.setVal(acc, 0);
    return;
  }
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  gS.resize(1, 1);
  gS.zeros();
  RidgeKfuState st;
  double acc = 0.0;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      ridgeKfuFillState(st, variance, sigmaDiag, X, n, V, m, a.getVal(m, 0), s);
      acc += w * ridgeDKdS(st, a.getVal(m, 0), s);
    }
  gS.setVal(acc, 0);
}

void mlpRidgeGradVADiag(CMatrix& gV, CMatrix& ga, double variance,
                        const vector<double>& sigmaDiag, const CMatrix& X,
                        const CMatrix& V, const CMatrix& a, double s,
                        const CMatrix& gKfu)
{
  if(!gRidgeLegacy)
  {
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    CMatrix P, XS;
    rb.weightedP(P, gKfu);
    XS.resize(rb.N, rb.Dp);
    for(unsigned int n = 0; n < rb.N; n++)
      for(unsigned int j = 0; j < rb.Dp; j++)
        XS.setVal(rb.Xh.getVal(n, j) * (1.0 + rb.n2[n]), n, j);
    gV.resize(rb.M, rb.Dp);
    gV.gemm(P, XS, 1.0, 0.0, "T", "N");
    ga.resize(rb.M, 1);
    ga.zeros();
    const double dmuDa = rb.cs / rb.s2;
    for(unsigned int m = 0; m < rb.M; m++)
    {
      const double dAmDa = rb.Am[m] * (rb.mu[m] - rb.aVec[m]) / rb.s2;
      double acc = 0.0;
      for(unsigned int n = 0; n < rb.N; n++)
      {
        const double dzDa = dmuDa * (rb.T.getVal(n, m) / sqrt(2.0)) / rb.Den.getVal(n, m);
        acc += gKfu.getVal(n, m) * rb.B
               * (dAmDa * rb.Erf.getVal(n, m) + rb.Am[m] * rb.Ep.getVal(n, m) * dzDa);
      }
      ga.setVal(acc, m, 0);
    }
    return;
  }
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int Dp = V.getCols();
  gV.resize(M, Dp);
  gV.zeros();
  ga.resize(M, 1);
  ga.zeros();
  RidgeKfuState st;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      ridgeKfuFillState(st, variance, sigmaDiag, X, n, V, m, a.getVal(m, 0), s);
      ridgeAccumVA(gV, ga, m, st, a.getVal(m, 0), w);
    }
}


// CIP-003D: Hermite window feature constants and K_fu.
//   c_k = (-1)^j (2j-1)!! / sqrt(k!),  j=(k-1)/2, via lgamma ((2j-1)!! = (2j)!/(2^j j!)).
inline double hermiteCk(unsigned int k)
{
  const unsigned int j = (k - 1) / 2;
  const double logAbs = lgamma(2.0 * j + 1.0) - j * log(2.0) - lgamma(j + 1.0)
                        - 0.5 * lgamma((double)k + 1.0);
  return ((j % 2) ? -1.0 : 1.0) * exp(logAbs);
}

void mlpHermiteKfuDiag(CMatrix& Kfu, double variance, const vector<double>& sigmaDiag,
                       const CMatrix& X, const CMatrix& V, const vector<unsigned int>& ks)
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = X.getCols();
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(ks.size() == M);
  BOUNDCHECK(variance > 0.0);
  vector<double> ck(M);
  for(unsigned int m = 0; m < M; m++)
  {
    if(ks[m] == 0 || (ks[m] % 2) == 0)
      throw ndlexceptions::Error("Hermite window degrees must be odd and >= 1.");
    ck[m] = hermiteCk(ks[m]);
  }
  const double sig = sqrt(variance);
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
  {
    double n2 = 0.0;
    for(unsigned int j = 0; j < d; j++)
    {
      const double xj = sqrt(sigmaDiag[j]) * X.getVal(n, j);
      n2 += xj * xj;
    }
    n2 += sigmaDiag[d];
    const double invDen = 1.0 / sqrt(1.0 + n2);
    for(unsigned int m = 0; m < M; m++)
    {
      double t = 0.0;
      for(unsigned int j = 0; j < d; j++)
        t += V.getVal(m, j) * sqrt(sigmaDiag[j]) * X.getVal(n, j);
      t += V.getVal(m, d) * sqrt(sigmaDiag[d]);
      Kfu.setVal(sig * ck[m] * pow(t * invDen, (int)ks[m]), n, m);
    }
  }
}


// Gradients of sum_nm gKfu[n,m] K_fu[n,m] for K = sigma c_k rho^k,
// rho = t / sqrt(1+n2), t = v.xhat, n2 = |xhat|^2, xhat_j = sqrt(s_j) x_j (bias: x=1).
//   dK/dvariance = K / (2 variance)
//   dK/ds_j = sigma c k rho^(k-1) [ v_j x_j / (2 sqrt(s_j) sqrt(1+n2)) - t x_j^2 / (2 (1+n2)^(3/2)) ]
//   dK/dx_j = sigma c k rho^(k-1) [ v_j sqrt(s_j) / sqrt(1+n2) - t s_j x_j / (1+n2)^(3/2) ]
void mlpHermiteGradsDiag(vector<double>& gSig, double& gVar, CMatrix* gX, double variance,
                         const vector<double>& sigmaDiag, const CMatrix& X, const CMatrix& V,
                         const vector<unsigned int>& ks, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = X.getCols();
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(ks.size() == M);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(variance > 0.0);
  for(unsigned int j = 0; j <= d; j++)
    BOUNDCHECK(sigmaDiag[j] > 0.0);
  gSig.assign(d + 1, 0.0);
  gVar = 0.0;
  if(gX)
  {
    gX->resize(N, d);
    gX->zeros();
  }
  vector<double> ck(M);
  for(unsigned int m = 0; m < M; m++)
  {
    if(ks[m] == 0 || (ks[m] % 2) == 0)
      throw ndlexceptions::Error("Hermite window degrees must be odd and >= 1.");
    ck[m] = hermiteCk(ks[m]);
  }
  const double sig = sqrt(variance);
  vector<double> xe(d + 1), sq(d + 1);
  for(unsigned int j = 0; j <= d; j++)
    sq[j] = sqrt(sigmaDiag[j]);
  for(unsigned int n = 0; n < N; n++)
  {
    double n2 = 0.0;
    for(unsigned int j = 0; j < d; j++)
      xe[j] = X.getVal(n, j);
    xe[d] = 1.0;
    for(unsigned int j = 0; j <= d; j++)
      n2 += sigmaDiag[j] * xe[j] * xe[j];
    const double den = sqrt(1.0 + n2);
    const double den3 = den * den * den;
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      double t = 0.0;
      for(unsigned int j = 0; j <= d; j++)
        t += V.getVal(m, j) * sq[j] * xe[j];
      const double rho = t / den;
      const unsigned int k = ks[m];
      gVar += w * sig * ck[m] * pow(rho, (int)k) / (2.0 * variance);
      const double pre = w * sig * ck[m] * k * pow(rho, (int)k - 1);
      for(unsigned int j = 0; j <= d; j++)
      {
        gSig[j] += pre * (V.getVal(m, j) * xe[j] / (2.0 * sq[j] * den) -
                          t * xe[j] * xe[j] / (2.0 * den3));
        if(gX && j < d)
          gX->addVal(pre * (V.getVal(m, j) * sq[j] / den -
                            t * sigmaDiag[j] * xe[j] / den3), n, j);
      }
    }
  }
}

} // namespace

void CMlpKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                   const CMatrix& a, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(a.getRows() == M && a.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  if(!gRidgeLegacy)
  {
    vector<double> sigmaDiag(d + 1, weightVariance);
    sigmaDiag[d] = biasVariance;
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    rb.kfu(Kfu);
    return;
  }
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      Kfu.setVal(mlpRidgeKfuElement(variance, weightVariance, biasVariance, X, n, V, m,
                                    a.getVal(m, 0), s),
                 n, m);
}

void CMlpKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                     const vector<unsigned int>& ks) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpHermiteKfuDiag(Kfu, variance, sigmaDiag, X, V, ks);
}

void CMlpKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                   const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> sigmaDiag(d + 1, weightVariance), gSig;
  sigmaDiag[d] = biasVariance;
  double gVar = 0.0;
  mlpHermiteGradsDiag(gSig, gVar, 0, variance, sigmaDiag, X, V, ks, gKfu);
  g.zeros();
  double gW = 0.0;
  for(unsigned int j = 0; j < d; j++)
    gW += gSig[j];
  g.setVal(gW, 0);
  g.setVal(gSig[d], 1);
  g.setVal(gVar, 2);
}

void CMlpKern::wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                              const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> sigmaDiag(d + 1, weightVariance), gSig;
  sigmaDiag[d] = biasVariance;
  double gVar = 0.0;
  mlpHermiteGradsDiag(gSig, gVar, &gX, variance, sigmaDiag, X, V, ks, gKfu);
}

void CMlpKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                 const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  CMatrix dummyScales(1, 1);
  mlpRidgeGradParamsDiag(g, variance, sigmaDiag, false, dummyScales, weightVariance,
                         X, V, a, s, gKfu);
}

void CMlpKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                            const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradXDiag(gX, variance, sigmaDiag, X, V, a, s, gKfu);
}

void CMlpKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                            const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradSDiag(gS, variance, sigmaDiag, X, V, a, s, gKfu);
}

void CMlpKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                             const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1, weightVariance);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradVADiag(gV, ga, variance, sigmaDiag, X, V, a, s, gKfu);
}

void CMlpardKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                      const CMatrix& a, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(a.getRows() == M && a.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  if(!gRidgeLegacy)
  {
    RidgeBulk rb;
    rb.fill(variance, sigmaDiag, X, V, a, s);
    rb.kfu(Kfu);
    return;
  }
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      Kfu.setVal(mlpRidgeKfuElementDiag(variance, sigmaDiag, X, n, V, m, a.getVal(m, 0), s),
                 n, m);
}

void CMlpardKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                        const vector<unsigned int>& ks) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpHermiteKfuDiag(Kfu, variance, sigmaDiag, X, V, ks);
}

void CMlpardKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                      const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> sigmaDiag(d + 1), gSig;
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  double gVar = 0.0;
  mlpHermiteGradsDiag(gSig, gVar, 0, variance, sigmaDiag, X, V, ks, gKfu);
  g.zeros();
  double gW = 0.0;
  for(unsigned int j = 0; j < d; j++)
  {
    gW += gSig[j] * scales.getVal(j);
    g.setVal(gSig[j] * weightVariance, 3 + j);
  }
  g.setVal(gW, 0);
  g.setVal(gSig[d], 1);
  g.setVal(gVar, 2);
}

void CMlpardKern::wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                                 const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> sigmaDiag(d + 1), gSig;
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  double gVar = 0.0;
  mlpHermiteGradsDiag(gSig, gVar, &gX, variance, sigmaDiag, X, V, ks, gKfu);
}

void CMlpardKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                    const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradParamsDiag(g, variance, sigmaDiag, true, scales, weightVariance,
                         X, V, a, s, gKfu);
}

void CMlpardKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                               const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradXDiag(gX, variance, sigmaDiag, X, V, a, s, gKfu);
}

void CMlpardKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                               const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradSDiag(gS, variance, sigmaDiag, X, V, a, s, gKfu);
}

void CMlpardKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                                const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  vector<double> sigmaDiag(d + 1);
  for(unsigned int j = 0; j < d; j++)
    sigmaDiag[j] = weightVariance * scales.getVal(j);
  sigmaDiag[d] = biasVariance;
  mlpRidgeGradVADiag(gV, ga, variance, sigmaDiag, X, V, a, s, gKfu);
}

// ---- CIP-0028 Phase 2: arc-cosine kernel ----
namespace {

inline void arccosAugmentStats(const CMatrix& X1, unsigned int i1,
                               const CMatrix& X2, unsigned int i2,
                               double& dot, double& n1, double& n2)
{
  const unsigned int d = X1.getCols();
  dot = 1.0; // bias components
  double n1sq = 1.0;
  double n2sq = 1.0;
  for(unsigned int j = 0; j < d; j++)
  {
    const double a = X1.getVal(i1, j);
    const double b = X2.getVal(i2, j);
    dot += a * b;
    n1sq += a * a;
    n2sq += b * b;
  }
  n1 = sqrt(n1sq);
  n2 = sqrt(n2sq);
}

inline double arccosClampCos(double c)
{
  if(c > 1.0) return 1.0;
  if(c < -1.0) return -1.0;
  return c;
}

inline double arccosNormPdf(double z)
{
  return exp(-0.5 * z * z) / sqrt(2.0 * M_PI);
}

inline double arccosNormCdf(double z)
{
  return 0.5 * (1.0 + erf(z / sqrt(2.0)));
}

inline double arccos0WsElement(double variance, const CMatrix& X, unsigned int n,
                               const CMatrix& W, unsigned int m, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  double n2 = 1.0;
  double muDot = W.getVal(m, d); // bias weight × 1
  for(unsigned int j = 0; j < d; j++)
  {
    const double xj = X.getVal(n, j);
    n2 += xj * xj;
    muDot += W.getVal(m, j) * xj;
  }
  const double psiScale = pow(4.0 * M_PI * s * s, 0.25 * (double)D);
  const double B = sqrt(variance * M_PI / 2.0);
  const double erfArg = (muDot / sqrt(2.0)) / sqrt(1.0 + s * s * n2);
  return B * psiScale * erf(erfArg);
}

inline double arccos1WsElement(double variance, const CMatrix& X, unsigned int n,
                               const CMatrix& W, unsigned int m, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  double n2 = 1.0;
  double mu = W.getVal(m, d);
  for(unsigned int j = 0; j < d; j++)
  {
    const double xj = X.getVal(n, j);
    n2 += xj * xj;
    mu += W.getVal(m, j) * xj;
  }
  const double nx = sqrt(n2);
  const double psiScale = pow(4.0 * M_PI * s * s, 0.25 * (double)D);
  const double B = sqrt(variance);
  const double sig = s * nx;
  double soft = 0.0;
  if(sig < 1e-14)
    soft = (mu > 0.0) ? mu : 0.0;
  else
  {
    const double z = mu / sig;
    soft = mu * arccosNormCdf(z) + sig * arccosNormPdf(z);
  }
  return B * psiScale * soft;
}

void arccos0GradAll(CMatrix& gParams, CMatrix& gW, CMatrix& gX, CMatrix& gS,
                    double variance, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu, bool doParams, bool doW, bool doX, bool doS)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  if(doParams) { gParams.zeros(); }
  if(doW) { gW.resize(M, D); gW.zeros(); }
  if(doX) { gX.resize(N, d); gX.zeros(); }
  if(doS) { gS.resize(1, 1); gS.zeros(); }
  double accS = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      double n2 = 1.0;
      double muDot = W.getVal(m, d);
      vector<double> xt(D);
      xt[d] = 1.0;
      for(unsigned int j = 0; j < d; j++)
      {
        xt[j] = X.getVal(n, j);
        n2 += xt[j] * xt[j];
        muDot += W.getVal(m, j) * xt[j];
      }
      const double psi = pow(4.0 * M_PI * s * s, 0.25 * (double)D);
      const double B = sqrt(variance * M_PI / 2.0);
      const double den = sqrt(1.0 + s * s * n2);
      const double z = (muDot / sqrt(2.0)) / den;
      const double erfz = erf(z);
      const double ep = (2.0 / sqrt(M_PI)) * exp(-z * z);
      if(doParams)
        gParams.addVal(wgt * (B / (2.0 * variance)) * psi * erfz, 0);
      if(doW)
      {
        for(unsigned int k = 0; k < D; k++)
        {
          const double dz = (xt[k] / sqrt(2.0)) / den;
          gW.addVal(wgt * B * psi * ep * dz, m, k);
        }
      }
      if(doX)
      {
        for(unsigned int j = 0; j < d; j++)
        {
          const double dz = (W.getVal(m, j) / sqrt(2.0)) / den
                            - z * (s * s * xt[j]) / (den * den);
          gX.addVal(wgt * B * psi * ep * dz, n, j);
        }
      }
      if(doS)
      {
        const double dpsi = psi * (0.5 * (double)D / s);
        const double dz = -z * (s * n2) / (den * den);
        accS += wgt * B * (dpsi * erfz + psi * ep * dz);
      }
    }
  }
  if(doS)
    gS.setVal(accS, 0);
}

void arccos1GradAll(CMatrix& gParams, CMatrix& gW, CMatrix& gX, CMatrix& gS,
                    double variance, const CMatrix& X, const CMatrix& W, double s,
                    const CMatrix& gKfu, bool doParams, bool doW, bool doX, bool doS)
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = X.getCols();
  const unsigned int D = d + 1;
  if(doParams) { gParams.zeros(); }
  if(doW) { gW.resize(M, D); gW.zeros(); }
  if(doX) { gX.resize(N, d); gX.zeros(); }
  if(doS) { gS.resize(1, 1); gS.zeros(); }
  double accS = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double wgt = gKfu.getVal(n, m);
      if(wgt == 0.0)
        continue;
      double n2 = 1.0;
      double mu = W.getVal(m, d);
      vector<double> xt(D);
      xt[d] = 1.0;
      for(unsigned int j = 0; j < d; j++)
      {
        xt[j] = X.getVal(n, j);
        n2 += xt[j] * xt[j];
        mu += W.getVal(m, j) * xt[j];
      }
      const double nx = sqrt(n2);
      const double psi = pow(4.0 * M_PI * s * s, 0.25 * (double)D);
      const double B = sqrt(variance);
      const double sig = s * nx;
      double soft = 0.0;
      double Phi = 0.0;
      double phi = 0.0;
      if(sig < 1e-14)
      {
        soft = (mu > 0.0) ? mu : 0.0;
        Phi = (mu > 0.0) ? 1.0 : 0.0;
        phi = 0.0;
      }
      else
      {
        const double z = mu / sig;
        Phi = arccosNormCdf(z);
        phi = arccosNormPdf(z);
        soft = mu * Phi + sig * phi;
      }
      if(doParams)
        gParams.addVal(wgt * (0.5 / sqrt(variance)) * psi * soft, 0);
      if(doW)
      {
        for(unsigned int k = 0; k < D; k++)
          gW.addVal(wgt * B * psi * Phi * xt[k], m, k);
      }
      if(doX)
      {
        for(unsigned int j = 0; j < d; j++)
        {
          const double dsoft = Phi * W.getVal(m, j)
                               + phi * s * xt[j] / max(nx, 1e-15);
          gX.addVal(wgt * B * psi * dsoft, n, j);
        }
      }
      if(doS)
      {
        const double dpsi = psi * (0.5 * (double)D / s);
        accS += wgt * B * (dpsi * soft + psi * phi * nx);
      }
    }
  }
  if(doS)
    gS.setVal(accS, 0);
}

} // namespace

CArcCosineKern::CArcCosineKern() : CKern(), order(0)
{
  _init();
}
CArcCosineKern::CArcCosineKern(unsigned int inDim) : CKern(inDim), order(0)
{
  _init();
  setInputDim(inDim);
}
CArcCosineKern::CArcCosineKern(const CMatrix& X) : CKern(X), order(0)
{
  _init();
  setInputDim(X.getCols());
}
CArcCosineKern::CArcCosineKern(const CArcCosineKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  order = kern.order;
}
CArcCosineKern::~CArcCosineKern()
{
}
double CArcCosineKern::getVariance() const
{
  return variance;
}
void CArcCosineKern::setOrder(unsigned int ord)
{
  if(ord > 1)
    throw ndlexceptions::Error("CArcCosineKern order must be 0 or 1.");
  order = ord;
}
void CArcCosineKern::_init()
{
  nParams = 1;
  setType("arccos");
  setName("ArcCosine");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(false);
  order = 0;
}
void CArcCosineKern::setInitParam()
{
  variance = 1.0;
}
void CArcCosineKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  variance = val;
}
double CArcCosineKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  return variance;
}
double CArcCosineKern::getWhite() const
{
  return 0.0;
}

double CArcCosineKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  if(order == 0)
    return variance * (M_PI / 2.0); // asin(1)
  // order 1: σ² ||x̃||²
  double n2 = 1.0;
  for(unsigned int j = 0; j < X.getCols(); j++)
  {
    const double x = X.getVal(index, j);
    n2 += x * x;
  }
  return variance * n2;
}

double CArcCosineKern::computeElement(const CMatrix& X1, unsigned int index1,
                                      const CMatrix& X2, unsigned int index2) const
{
  double dot = 0.0, n1 = 0.0, n2 = 0.0;
  arccosAugmentStats(X1, index1, X2, index2, dot, n1, n2);
  if(!(n1 > 0.0) || !(n2 > 0.0))
    return 0.0;
  const double c = arccosClampCos(dot / (n1 * n2));
  const double theta = acos(c);
  if(order == 0)
    return variance * asin(c); // Williams infinite-MLP angular form
  // Cho & Saul order 1: (σ²/π) ||x||||y|| (sinθ + (π-θ)cosθ)
  const double J1 = sin(theta) + (M_PI - theta) * c;
  return variance * (n1 * n2 / M_PI) * J1;
}

void CArcCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                                   const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getCols() == nParams);
  double g0 = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      const double k = computeElement(X, i, X2, j);
      if(variance > 0.0)
        g0 += (k / variance) * covGrad.getVal(i, j);
    }
  g.setVal(g0, 0);
  if(regularise)
    addPriorGrad(g);
}

void CArcCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad,
                                   bool regularise) const
{
  DIMENSIONMATCH(g.getCols() == nParams);
  double g0 = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    for(unsigned int j = 0; j < i; j++)
    {
      const double k = computeElement(X, i, X, j);
      if(variance > 0.0)
        g0 += 2.0 * (k / variance) * covGrad.getVal(i, j);
    }
    const double kd = diagComputeElement(X, i);
    if(variance > 0.0)
      g0 += (kd / variance) * covGrad.getVal(i, i);
  }
  g.setVal(g0, 0);
  if(regularise)
    addPriorGrad(g);
}

double CArcCosineKern::getGradParam(unsigned int /*index*/, const CMatrix& /*X*/,
                                    const CMatrix& /*X2*/, const CMatrix& /*cvGrd*/) const
{
  throw ndlexceptions::NotImplementedError("getGradParam not implemented for CArcCosineKern");
}
double CArcCosineKern::getGradParam(unsigned int /*index*/, const CMatrix& /*X*/,
                                    const CMatrix& /*cvGrd*/) const
{
  throw ndlexceptions::NotImplementedError("getGradParam not implemented for CArcCosineKern");
}

void CArcCosineKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row,
                              const CMatrix& X2, bool addG) const
{
  // FD w.r.t. X row for both orders (keeps order-1 tractable).
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols() == X2.getCols());
  CMatrix Xp(X);
  CMatrix Xm(X);
  const double eps = 1e-6;
  for(unsigned int j = 0; j < X.getCols(); j++)
  {
    const double x0 = X.getVal(row, j);
    const double h = eps * max(1.0, fabs(x0));
    Xp.setVal(x0 + h, row, j);
    Xm.setVal(x0 - h, row, j);
    for(unsigned int k = 0; k < X2.getRows(); k++)
    {
      const double gp = computeElement(Xp, row, X2, k);
      const double gm = computeElement(Xm, row, X2, k);
      double val = 0.0;
      if(addG)
        val = gX.getVal(k, j);
      val += (gp - gm) / (2.0 * h);
      gX.setVal(val, k, j);
    }
    Xp.setVal(x0, row, j);
    Xm.setVal(x0, row, j);
  }
}

void CArcCosineKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  CMatrix Xp(X);
  CMatrix Xm(X);
  const double eps = 1e-6;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    for(unsigned int j = 0; j < X.getCols(); j++)
    {
      const double x0 = X.getVal(i, j);
      const double h = eps * max(1.0, fabs(x0));
      Xp.setVal(x0 + h, i, j);
      Xm.setVal(x0 - h, i, j);
      const double gp = diagComputeElement(Xp, i);
      const double gm = diagComputeElement(Xm, i);
      double val = 0.0;
      if(addG)
        val = gX.getVal(i, j);
      val += (gp - gm) / (2.0 * h);
      gX.setVal(val, i, j);
      Xp.setVal(x0, i, j);
      Xm.setVal(x0, i, j);
    }
  }
}

void CArcCosineKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  writeToStream(out, "order", (int)order);
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}

void CArcCosineKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int numParams = readIntFromStream(in, "numParams");
  setOrder((unsigned int)readIntFromStream(in, "order"));
  CMatrix par(1, numParams);
  par.fromStream(in);
  if(numParams == getNumParams())
    setParams(par);
  else
    throw ndlexceptions::StreamFormatError("numParams",
        "Listed number of parameters does not match computed number of parameters.");
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

void CArcCosineKern::wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = W.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(W.getCols() == d + 1);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double val = (order == 0)
        ? arccos0WsElement(variance, X, n, W, m, s)
        : arccos1WsElement(variance, X, n, W, m, s);
      Kfu.setVal(val, n, m);
    }
  }
}

void CArcCosineKern::wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                                  const CMatrix& gKfu) const
{
  CMatrix dummyW(1, 1), dummyX(1, 1), dummyS(1, 1);
  if(order == 0)
    arccos0GradAll(g, dummyW, dummyX, dummyS, variance, X, W, s, gKfu,
                   true, false, false, false);
  else
    arccos1GradAll(g, dummyW, dummyX, dummyS, variance, X, W, s, gKfu,
                   true, false, false, false);
}
void CArcCosineKern::wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
                             const CMatrix& gKfu) const
{
  CMatrix dummyP(1, 1), dummyX(1, 1), dummyS(1, 1);
  if(order == 0)
    arccos0GradAll(dummyP, gW, dummyX, dummyS, variance, X, W, s, gKfu,
                   false, true, false, false);
  else
    arccos1GradAll(dummyP, gW, dummyX, dummyS, variance, X, W, s, gKfu,
                   false, true, false, false);
}
void CArcCosineKern::wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
                             const CMatrix& gKfu) const
{
  CMatrix dummyP(1, 1), dummyW(1, 1), dummyS(1, 1);
  if(order == 0)
    arccos0GradAll(dummyP, dummyW, gX, dummyS, variance, X, W, s, gKfu,
                   false, false, true, false);
  else
    arccos1GradAll(dummyP, dummyW, gX, dummyS, variance, X, W, s, gKfu,
                   false, false, true, false);
}
void CArcCosineKern::wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
                             const CMatrix& gKfu) const
{
  CMatrix dummyP(1, 1), dummyW(1, 1), dummyX(1, 1);
  if(order == 0)
    arccos0GradAll(dummyP, dummyW, dummyX, gS, variance, X, W, s, gKfu,
                   false, false, false, true);
  else
    arccos1GradAll(dummyP, dummyW, dummyX, gS, variance, X, W, s, gKfu,
                   false, false, false, true);
}

namespace {

// Soft-ReLU E[max(0,z)] for z~N(m,v).
inline double arccosSoftReLU(double m, double v)
{
  if(!(v > 1e-28))
    return (m > 0.0) ? m : 0.0;
  const double sig = sqrt(v);
  const double z = m / sig;
  return m * arccosNormCdf(z) + sig * arccosNormPdf(z);
}

// Arc-cosine ridge K_fu (Σ = I in whitened coords). Order 0: erf; order 1: soft-ReLU.
inline double arccosRidgeKfuElement(unsigned int ord, double variance,
                                    const CMatrix& X, unsigned int n,
                                    const CMatrix& V, unsigned int m,
                                    double a, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int Dp = d + 1;
  BOUNDCHECK(V.getCols() == Dp);
  BOUNDCHECK(s > 0.0 && variance >= 0.0);
  const double s2 = s * s;
  const double cs = 2.0 * s2 / (2.0 + s2);
  const double mu = a * cs / s2;
  const double Am = pow(2.0 * M_PI, -0.25) * pow(M_PI * s2, -0.25)
                    * sqrt(2.0 * M_PI * cs)
                    * exp(mu * mu / (2.0 * cs) - a * a / (2.0 * s2));

  double n2 = 0.0;
  double vtx = 0.0;
  for(unsigned int j = 0; j < d; j++)
  {
    const double xh = X.getVal(n, j);
    n2 += xh * xh;
    vtx += V.getVal(m, j) * xh;
  }
  {
    const double xh = 1.0; // bias coord
    n2 += xh * xh;
    vtx += V.getVal(m, d) * xh;
  }
  const double varLin = n2 - (1.0 - cs) * vtx * vtx;

  if(ord == 0)
  {
    const double B = sqrt(variance * M_PI / 2.0);
    const double den = sqrt(1.0 + max(varLin, 0.0));
    const double erfArg = (mu * vtx / sqrt(2.0)) / den;
    return B * Am * erf(erfArg);
  }
  const double B = sqrt(variance);
  return B * Am * arccosSoftReLU(mu * vtx, max(varLin, 0.0));
}

struct ArcRidge1State
{
  double B, Am, mu, cs, s2, t, n2, vlin, soft, z, sig;
  vector<double> xhat;
  vector<double> vdir;
};

inline void arcRidge1Fill(ArcRidge1State& st, double variance, const CMatrix& X,
                          unsigned int n, const CMatrix& V, unsigned int m,
                          double a, double s)
{
  const unsigned int d = X.getCols();
  const unsigned int Dp = d + 1;
  st.s2 = s * s;
  st.cs = 2.0 * st.s2 / (2.0 + st.s2);
  st.mu = a * st.cs / st.s2;
  st.Am = pow(2.0 * M_PI, -0.25) * pow(M_PI * st.s2, -0.25)
          * sqrt(2.0 * M_PI * st.cs)
          * exp(st.mu * st.mu / (2.0 * st.cs) - a * a / (2.0 * st.s2));
  st.B = sqrt(variance);
  st.xhat.resize(Dp);
  st.vdir.resize(Dp);
  st.n2 = 0.0;
  st.t = 0.0;
  for(unsigned int j = 0; j < d; j++)
  {
    st.xhat[j] = X.getVal(n, j);
    st.vdir[j] = V.getVal(m, j);
    st.n2 += st.xhat[j] * st.xhat[j];
    st.t += st.vdir[j] * st.xhat[j];
  }
  st.xhat[d] = 1.0;
  st.vdir[d] = V.getVal(m, d);
  st.n2 += 1.0;
  st.t += st.vdir[d];
  st.vlin = st.n2 - (1.0 - st.cs) * st.t * st.t;
  if(st.vlin < 0.0) st.vlin = 0.0;
  const double mean = st.mu * st.t;
  st.soft = arccosSoftReLU(mean, st.vlin);
  if(st.vlin > 1e-28)
  {
    st.sig = sqrt(st.vlin);
    st.z = mean / st.sig;
  }
  else
  {
    st.sig = 0.0;
    st.z = (mean > 0.0) ? 1e6 : -1e6;
  }
}

// ∂soft/∂mean = Φ(z); ∂soft/∂vlin = φ(z)/(2√v).
inline void arcRidge1DSoft(const ArcRidge1State& st, double& dMean, double& dV)
{
  dMean = arccosNormCdf(st.z);
  dV = (st.vlin > 1e-28) ? (0.5 * arccosNormPdf(st.z) / st.sig) : 0.0;
}

void arccos1RidgeGradAll(CMatrix& gParams, CMatrix& gV, CMatrix& ga, CMatrix& gX, CMatrix& gS,
                         double variance, const CMatrix& X, const CMatrix& V,
                         const CMatrix& a, double s, const CMatrix& gKfu,
                         bool doParams, bool doVA, bool doX, bool doS)
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = X.getCols();
  const unsigned int Dp = d + 1;
  if(doParams) { gParams.resize(1, 1); gParams.zeros(); }
  if(doVA) { gV.resize(M, Dp); gV.zeros(); ga.resize(M, 1); ga.zeros(); }
  if(doX) { gX.resize(N, d); gX.zeros(); }
  if(doS) { gS.resize(1, 1); gS.zeros(); }
  double accS = 0.0;
  ArcRidge1State st;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      const double am = a.getVal(m, 0);
      arcRidge1Fill(st, variance, X, n, V, m, am, s);
      double dSoftMean = 0.0, dSoftV = 0.0;
      arcRidge1DSoft(st, dSoftMean, dSoftV);
      const double pref = w * st.B * st.Am;

      if(doParams && variance > 0.0)
        gParams.addVal(w * (0.5 / variance) * st.B * st.Am * st.soft, 0);

      if(doX || doVA || doS)
      {
        // d soft / d t and helpers for chain rules.
        const double dMean_dt = st.mu;
        const double dV_dt = -2.0 * (1.0 - st.cs) * st.t;
        const double dSoft_dt = dSoftMean * dMean_dt + dSoftV * dV_dt;

        if(doX)
        {
          for(unsigned int j = 0; j < d; j++)
          {
            const double dt = st.vdir[j];
            const double dv = 2.0 * st.xhat[j] - 2.0 * (1.0 - st.cs) * st.t * dt;
            const double dmean = st.mu * dt;
            const double dsoft = dSoftMean * dmean + dSoftV * dv;
            gX.addVal(pref * dsoft, n, j);
          }
        }
        if(doVA)
        {
          for(unsigned int k = 0; k < Dp; k++)
            gV.addVal(pref * dSoft_dt * st.xhat[k], m, k);
          const double dmu_da = st.cs / st.s2;
          const double dAm_da = st.Am * (st.mu - am) / st.s2;
          const double dsoft_da = dSoftMean * (dmu_da * st.t);
          ga.addVal(w * st.B * (dAm_da * st.soft + st.Am * dsoft_da), m, 0);
        }
        if(doS)
        {
          const double dcs = 8.0 * s / ((2.0 + s * s) * (2.0 + s * s));
          const double dmu = am * (s * dcs - 2.0 * st.cs) / (s * s * s);
          const double dlogA = -0.5 / s + 0.5 * dcs / st.cs + st.mu * dmu / st.cs
                               - st.mu * st.mu * dcs / (2.0 * st.cs * st.cs)
                               + am * am / (s * s * s);
          const double dAm = st.Am * dlogA;
          const double dmean = dmu * st.t;
          const double dv = st.t * st.t * dcs; // ∂vlin/∂cs * dcs
          const double dsoft = dSoftMean * dmean + dSoftV * dv;
          accS += w * st.B * (dAm * st.soft + st.Am * dsoft);
        }
      }
    }
  }
  if(doS)
    gS.setVal(accS, 0);
}

} // namespace

void CArcCosineKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                         const CMatrix& a, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = V.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(a.getRows() == M && a.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      Kfu.setVal(arccosRidgeKfuElement(order, variance, X, n, V, m, a.getVal(m, 0), s),
                 n, m);
}

void CArcCosineKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                       const CMatrix& a, double s, const CMatrix& gKfu) const
{
  if(order == 0)
  {
    // Order-0 ridge ≡ MLP ridge with Σ = I.
    const unsigned int d = getInputDim();
    vector<double> sigmaDiag(d + 1, 1.0);
    CMatrix dummyScales(1, 1);
    // Remap: MLP grads land on [wv, bv, var]; we only need variance.
    CMatrix gMlp(1, 3);
    mlpRidgeGradParamsDiag(gMlp, variance, sigmaDiag, false, dummyScales, 1.0,
                           X, V, a, s, gKfu);
    g.resize(1, 1);
    g.setVal(gMlp.getVal(2), 0);
    return;
  }
  CMatrix dummyV(1, 1), dummyA(1, 1), dummyX(1, 1), dummyS(1, 1);
  arccos1RidgeGradAll(g, dummyV, dummyA, dummyX, dummyS, variance, X, V, a, s, gKfu,
                      true, false, false, false);
}

void CArcCosineKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                                  const CMatrix& a, double s, const CMatrix& gKfu) const
{
  if(order == 0)
  {
    const unsigned int d = getInputDim();
    vector<double> sigmaDiag(d + 1, 1.0);
    mlpRidgeGradXDiag(gX, variance, sigmaDiag, X, V, a, s, gKfu);
    return;
  }
  CMatrix dummyP(1, 1), dummyV(1, 1), dummyA(1, 1), dummyS(1, 1);
  arccos1RidgeGradAll(dummyP, dummyV, dummyA, gX, dummyS, variance, X, V, a, s, gKfu,
                      false, false, true, false);
}

void CArcCosineKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                                  const CMatrix& a, double s, const CMatrix& gKfu) const
{
  if(order == 0)
  {
    const unsigned int d = getInputDim();
    vector<double> sigmaDiag(d + 1, 1.0);
    mlpRidgeGradSDiag(gS, variance, sigmaDiag, X, V, a, s, gKfu);
    return;
  }
  CMatrix dummyP(1, 1), dummyV(1, 1), dummyA(1, 1), dummyX(1, 1);
  arccos1RidgeGradAll(dummyP, dummyV, dummyA, dummyX, gS, variance, X, V, a, s, gKfu,
                      false, false, false, true);
}

void CArcCosineKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                                   const CMatrix& a, double s, const CMatrix& gKfu) const
{
  if(order == 0)
  {
    const unsigned int d = getInputDim();
    vector<double> sigmaDiag(d + 1, 1.0);
    mlpRidgeGradVADiag(gV, ga, variance, sigmaDiag, X, V, a, s, gKfu);
    return;
  }
  CMatrix dummyP(1, 1), dummyX(1, 1), dummyS(1, 1);
  arccos1RidgeGradAll(dummyP, gV, ga, dummyX, dummyS, variance, X, V, a, s, gKfu,
                      false, true, false, false);
}

CPolyKern::CPolyKern() : CKern()
{
  _init();
}
CPolyKern::CPolyKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CPolyKern::CPolyKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CPolyKern::CPolyKern(const CPolyKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  weightVariance = kern.weightVariance;
  biasVariance = kern.biasVariance;
  degree = kern.degree;
}
// Class destructor
CPolyKern::~CPolyKern()
{
}
void CPolyKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  double deg = getDegree();
  if((deg - (int)deg)==0)
    writeToStream(out, "degree", (int)deg);
  else
    writeToStream(out, "degree", deg);
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CPolyKern::readParamsFromStream(istream& in)
{
//   string tbaseType = getBaseTypeStream(in);
//   if(tbaseType != getBaseType())
//     throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, " + getType() + ".");
//   string ttype = getTypeStream(in);
//   if(ttype != getType())
//     throw ndlexceptions::StreamFormatError("type", "Error mismatch between saved type, " + ttype + ", and Class type, " + getType() + ".");
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int numParams=readIntFromStream(in, "numParams");
  setDegree(readDoubleFromStream(in, "degree"));

  CMatrix par(1, numParams);
  par.fromStream(in);
  if(numParams==getNumParams())
    setParams(par);
  else
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}
double CPolyKern::getVariance() const
{
  return variance;
}
void CPolyKern::_init()
{
  nParams = 3;
  setType("poly");
  setName("Polynomial");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);
}
void CPolyKern::setInitParam()
{
  weightVariance = 1.0;
  biasVariance = 1.0;
  variance = 1.0;
  degree = 2.0;
}

inline double CPolyKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double arg=weightVariance*X.norm2Row(index)+biasVariance;  
  return variance*pow(arg, degree);
}
// Parameters are kernel parameters
void CPolyKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    weightVariance = val;
    break;
  case 1:
    biasVariance = val;
    break;
  case 2:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CPolyKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return weightVariance;
    break;
  case 1:
    return biasVariance;
    break;
  case 2:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}

void CPolyKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double arg=weightVariance*X.dotRowRow(row, X2, k) + biasVariance;
    double kval=degree*variance*weightVariance*pow(arg, degree-1);
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += kval*X2.getVal(k, j);
      gX.setVal(val, k, j);
    }
  }
}
void CPolyKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double arg=weightVariance*X.norm2Row(i) + biasVariance;
    double kval=degree*variance*weightVariance*pow(arg, degree-1);
    for(unsigned int j=0; j<X.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(i, j);
      val += 2*kval*X.getVal(i, j);
      gX.setVal(val, i, j);
    }
  }
}
double CPolyKern::getWhite() const
{
  return 0.0;
}

double CPolyKern::computeElement(const CMatrix& X1, unsigned int index1, 
				 const CMatrix& X2, unsigned int index2) const
{
  double arg=weightVariance*X1.dotRowRow(index1, X2, index2) + biasVariance;
  return variance*pow(arg, degree);
}
void CPolyKern::computeRow(double* k, const CMatrix& X, const CMatrix& sqNorms,
                           unsigned int i, unsigned int start, unsigned int end) const
{
  if(!isDefaultActiveDims() || X.getCols() != getInputDim())
  {
    CKern::computeRow(k, X, sqNorms, i, start, end);
    return;
  }
  X.dotRowRange(k + start, i, start, end, weightVariance);
  for(unsigned int j = start; j < end; j++)
    k[j] = variance*pow(k[j] + biasVariance, degree);
}
void CPolyKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  innerProdi.resize(1, X.getRows());
  // do off diagonal gradients first.
  for(unsigned int i=0; i<X.getRows(); i++) {
    innerProdi.setVal(X.norm2Row(i),i);
    for(unsigned int j=0; j<X2.getRows(); j++) {
      double crossProd=X.dotRowRow(i, X2, j);
      double arg=weightVariance*crossProd + biasVariance;
      double base = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, j);	  
      g1+=crossProd*base;
      g2+=base;
      g3+=pow(arg, degree)*covGrad.getVal(i, j);
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  if(regularise)
    addPriorGrad(g);

}
void CPolyKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  innerProdi.resize(1, X.getRows());
  // do off diagonal gradients first.
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    innerProdi.setVal(X.norm2Row(i),i);
    for(unsigned int j=0; j<i; j++)
    {
	  
      double crossProd=X.dotRowRow(i, X, j);
      double arg=weightVariance*crossProd + biasVariance;
      double base = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, j);	  
      g1+=crossProd*base;
      g2+=base;
      g3+=pow(arg, degree)*covGrad.getVal(i, j);
    }
  }
  // double the result due to symmetry.
  g1*=2;
  g2*=2;
  g3*=2;
  // add effect of diagonals.
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double arg = weightVariance*innerProdi.getVal(i)+biasVariance;
    double base = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, i);	  
    g1+=innerProdi.getVal(i)*base;
    g2+=base;
    g3+=pow(arg,degree)*covGrad.getVal(i, i);

  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  if(regularise)
    addPriorGrad(g);

}
double CPolyKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CPolyKern");
  
}
double CPolyKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CPolyKern");
  
}
#ifdef _NDLMATLAB
void CPolyKern::addParamToMxArray(mxArray* matlabArray) const
{
  mxAddField(matlabArray, "degree");
  mxSetField(matlabArray, 0, "degree", convertMxArray(degree));
  CKern::addParamToMxArray(matlabArray);
}
void CPolyKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  degree = mxArrayExtractIntField(matlabArray, "degree");
  CKern::extractParamFromMxArray(matlabArray);
}
#endif

// the Linear ARD kernel.
CLinardKern::CLinardKern() : CArdKern()
{
  _init();
}
CLinardKern::CLinardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CLinardKern::CLinardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CLinardKern::CLinardKern(const CLinardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  scales = kern.scales;
}
// Class destructor
CLinardKern::~CLinardKern()
{
}
double CLinardKern::getVariance() const
{
  return variance;
}
void CLinardKern::_init()
{
  nParams = 1;
  setType("linard");
  setName("linear ARD");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(false);
}
void CLinardKern::setInitParam()
{ 
  nParams = 1+getInputDim();
  variance = 1.0;
  scales.resize(1, getInputDim());
  for(unsigned int i=1; i<getInputDim()+1; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  scales.setVals(0.5);
  initScaleTransforms(1);
}

double CLinardKern::diagComputeElement(const CMatrix& X, unsigned int index1) const
{
  double val = 0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    double x=X.getVal(index1, i);
    val += x*x*scales.getVal(i);
  }
  return val*variance;
}
// Parameters are kernel parameters
void CLinardKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    variance = val;
    break;
  default:
    if(paramNo<getInputDim()+1)
      scales.setVal(val, paramNo-1);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
double CLinardKern::getParam(unsigned int paramNo) const
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return variance;
    break;
  default:
    if(paramNo<getInputDim()+1)
      return scales.getVal(paramNo-1);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CLinardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += variance*X2.getVal(k, j)*scales.getVal(j);
      gX.setVal(val, k, j);
    }
  }
}
void CLinardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
  {
    gX.deepCopy(X);
    double baseScale = 2.0*variance;
    for(unsigned int j=0; j<gX.getCols(); j++)
      gX.scaleCol(j, baseScale*scales.getVal(j));
  }
  else
  {
    double baseScale = 2.0*variance;
    for(unsigned int j=0; j<gX.getCols(); j++)
      gX.axpyColCol(j, X, j, baseScale*scales.getVal(j));
  }
}
double CLinardKern::getWhite() const
{
  return 0.0;
}

double CLinardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				   const CMatrix& X2, unsigned int index2) const
{
  double val = 0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    val += X1.getVal(index1, i)*X2.getVal(index2, i)*scales.getVal(i);
  }
  return val*variance;
}
void CLinardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  for(unsigned int i=0; i<X.getRows(); i++) {
    for(unsigned int j=0; j<X2.getRows(); j++) {
      double val=0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
	val += X.getVal(i, k)*X2.getVal(j, k)*scales.getVal(k);
      g1+=covGrad.getVal(i, j)*val;
    }
  }
  g.setVal(g1, 0);
  for(unsigned int k=0; k<getInputDim(); k++) {
    double g2=0.0;
    for(unsigned int i=0; i<X.getRows(); i++) {
      for(unsigned int j=0; j<X2.getRows(); j++) {
	g2+=X.getVal(i, k)*X2.getVal(j, k)*covGrad.getVal(i, j);
      }
    }
    g2*=variance;
    g.setVal(g2, k+1);
  }
  if(regularise)
    addPriorGrad(g);

}
void CLinardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    for(unsigned int j=0; j<i; j++)
    {
      double val=0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
	val += X.getVal(i, k)*X.getVal(j, k)*scales.getVal(k);
      g1+=covGrad.getVal(i, j)*val;
    }
  }
  g1*=2.0;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double val=0.0;
    for(unsigned int k=0; k<getInputDim(); k++)
      val += X.getVal(i, k)*X.getVal(i, k)*scales.getVal(k);
    g1+=covGrad.getVal(i, i)*val;
  }
  g.setVal(g1, 0);
  for(unsigned int k=0; k<getInputDim(); k++)
  {
    double g2=0.0;
    for(unsigned int i=0; i<X.getRows(); i++)
    {
      for(unsigned int j=0; j<i; j++)
      {
	g2+=X.getVal(i, k)*X.getVal(j, k)*covGrad.getVal(i, j);
      }
    }
    g2*=2;
    for(unsigned int i=0; i<X.getRows(); i++)
      g2+=X.getVal(i, k)*X.getVal(i, k)*covGrad.getVal(i, i);
    g2*=variance;
    g.setVal(g2, k+1);
  }
  if(regularise)
    addPriorGrad(g);

}
double CLinardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CLinardKern");
  
}
double CLinardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CLinardKern");
  
}
// the RBF ARD kernel.
CRbfardKern::CRbfardKern() : CArdKern()
{
  _init();
}
CRbfardKern::CRbfardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CRbfardKern::CRbfardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CRbfardKern::CRbfardKern(const CRbfardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  inverseWidth = kern.inverseWidth;
  scales = kern.scales;
}
// Class destructor
CRbfardKern::~CRbfardKern()
{
}
double CRbfardKern::getVariance() const
{
  return variance;
}
void CRbfardKern::_init()
{
  nParams = 2;
  setType("rbfard");
  setName("RBF ARD");
  setParamName("inverseWidth", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CRbfardKern::setInitParam()
{
  nParams = 2+getInputDim();
  inverseWidth=1.0;
  variance = 1.0;

  // input scales.
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=2; i<getInputDim()+2; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(2);

}

double CRbfardKern::diagComputeElement(const CMatrix& X, unsigned int index1) const
{
  return variance;
}
// Parameters are kernel parameters
void CRbfardKern::setParam(double val, unsigned int paramNo)
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    inverseWidth=val;
    break;
  case 1:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }    
  }
}
double CRbfardKern::getParam(unsigned int paramNo) const
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return inverseWidth;
    break;
  case 1:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CRbfardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 0.5*inverseWidth;
  double pf = variance*inverseWidth;
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double n2=0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double x = X.getVal(row, j);
      x = x-X2.getVal(k, j);
      n2+=x*scales.getVal(j)*x;
    }
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += pf*(X2.getVal(k, j)-X.getVal(row, j))*exp(-n2*wi2)*scales.getVal(j);
      gX.setVal(val, k, j);	      
    }
  }
}
void CRbfardKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                                const CMatrix& gKuf, const CMatrix* KufCached) const
{
  // As CRbfKern::inducingGradX with each column scaled by the ARD weight.
  const unsigned int M = Z.getRows();
  const unsigned int N = X.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuf.getRows()==M && gKuf.getCols()==N);
  DIMENSIONMATCH(X.getCols()==d);
  DIMENSIONMATCH(gX.getRows()==N && gX.getCols()==d);
  CMatrix KufLocal;
  const CMatrix* pKuf = KufCached;
  if(pKuf == 0)
  {
    KufLocal.resize(M, N);
    compute(KufLocal, Z, X);
    pKuf = &KufLocal;
  }
  CMatrix W(*pKuf);
  W.dotMultiply(gKuf);
  CMatrix T(N, d);
  T.gemm(W, Z, 1.0, 0.0, "t", "n");
  for(unsigned int b=0; b<N; b++)
  {
    double cs = 0.0;
    for(unsigned int m=0; m<M; m++)
      cs += W.getVal(m, b);
    for(unsigned int j=0; j<d; j++)
      gX.addVal(inverseWidth * scales.getVal(j) * (T.getVal(b, j) - cs * X.getVal(b, j)), b, j);
  }
}
void CRbfardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CRbfardKern::getWhite() const
{
  return 0.0;
}

double CRbfardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				   const CMatrix& X2, unsigned int index2) const
{
  double val = 0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    double x = X1.getVal(index1, i);
    x = x-X2.getVal(index2, i);
    val+=x*scales.getVal(i)*x;
  }
  return variance*exp(-val*inverseWidth*0.5);
}

void CRbfardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double halfInverseWidth = 0.5*inverseWidth;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      double val = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double x = X.getVal(i, k);
	x-=X2.getVal(j, k);
	val+=x*scales.getVal(k)*x;
      }
      double kCovGrad = exp(-halfInverseWidth*val)*covGrad.getVal(i, j);
      g1-=0.5*val*kCovGrad*variance;
      g2+=kCovGrad;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double g3=gscales.getVal(k);
	double xi=X.getVal(i, k);
	double xj=X2.getVal(j, k);
	g3+=inverseWidth*kCovGrad*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, k);
      }
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k), k+2);
  if(regularise)
    addPriorGrad(g);

}

void CRbfardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double halfInverseWidth = 0.5*inverseWidth;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    for(unsigned int j=0; j<i; j++)
    {
      double val = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double x = X.getVal(i, k);
	x-=X.getVal(j, k);
	val+=x*scales.getVal(k)*x;
      }
      double kCovGrad = exp(-halfInverseWidth*val)*covGrad.getVal(i, j);
      g1-=0.5*val*kCovGrad*variance;
      g2+=kCovGrad;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double g3=gscales.getVal(k);
	double xi=X.getVal(i, k);
	double xj=X.getVal(j, k);
	g3+=inverseWidth*kCovGrad*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, k);
      }
    }
  }
  g1*=2.0;
  g2*=2.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    g2+=covGrad.getVal(i, i);
  gscales.scale(2.0);
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k), k+2);
  if(regularise)
    addPriorGrad(g);

}
double CRbfardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CRbfardKern");
  
}
double CRbfardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CRbfardKern");
  
}

// the MLP ARD kernel.
CMlpardKern::CMlpardKern() : CArdKern()
{
  _init();
}
CMlpardKern::CMlpardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMlpardKern::CMlpardKern(const CMatrix& X) : CArdKern(X) 
{
  _init();
  setInputDim(X.getCols());
}  
CMlpardKern::CMlpardKern(const CMlpardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  weightVariance=kern.weightVariance;
  biasVariance=kern.biasVariance;
  scales = kern.scales;
}
// Class destructor
CMlpardKern::~CMlpardKern()
{
}
double CMlpardKern::getVariance() const
{
  return variance;
}
void CMlpardKern::_init()
{
  nParams = 3;
  setType("mlpard");
  setName("MLP ARD");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);

}
void CMlpardKern::setInitParam()
{
  nParams = 3+getInputDim();
  weightVariance=10.0;
  biasVariance=10.0;
  variance = 1.0;
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=3; i<getInputDim()+3; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(3);
  // CIP-005B Phase 3: scalar leaves + one scales leaf with shape {d}.
  clearParamLeaves();
  for(unsigned int i = 0; i < 3; i++)
  {
    CParamLeaf leaf;
    leaf.name = getParamName(i);
    leaf.offset = i;
    leaf.size = 1;
    addParamLeaf(leaf);
  }
  CParamLeaf scalesLeaf;
  scalesLeaf.name = "inputScale";
  scalesLeaf.shape.push_back(getInputDim());
  scalesLeaf.offset = 3;
  scalesLeaf.size = getInputDim();
  addParamLeaf(scalesLeaf);
  syncParamLeavesFromIndexLists();
  syncParamBlockFromParams();
  rebuildParamTree();
}

double CMlpardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double val=0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    double x = X.getVal(index, i);
    val+=x*x*scales.getVal(i);
  }
  double numer=weightVariance*val+biasVariance;  
  double denom = numer+1.0;
  return variance*asin(numer/denom);
}
// Parameters are kernel parameters
void CMlpardKern::setParam(double val, unsigned int paramNo)
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    weightVariance=val;
    break;
  case 1:
    biasVariance=val;
    break;
  case 2:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
  syncParamBlockEntry(paramNo, val);
}
double CMlpardKern::getParam(unsigned int paramNo) const
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return weightVariance;
    break;
  case 1:
    return biasVariance;
    break;
  case 2:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}

void CMlpardKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                                const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  DIMENSIONMATCH(gKuf.getRows()==Z.getRows() && gKuf.getCols()==X.getRows());
  DIMENSIONMATCH(gX.getRows()==X.getRows() && gX.getCols()==Z.getCols());
  CMatrix G(X.getRows(), Z.getRows());
  for(unsigned int m=0; m<Z.getRows(); m++)
    for(unsigned int b=0; b<X.getRows(); b++)
      G.setVal(gKuf.getVal(m, b), b, m);
  mlpFirstArgGrad(gX, G, X, Z, weightVariance, biasVariance, variance, &scales);
}
void CMlpardKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                                const CMatrix& gKuu, const CMatrix& gKuf,
                                const CMatrix* /*KuuCached*/,
                                const CMatrix* /*KufCached*/) const
{
  mlpInducingGradZ(gZ, *this, Z, X, gKuu, gKuf, weightVariance, biasVariance, variance, &scales);
}
void CMlpardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double val=0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
  {
    double x = X.getVal(row, j);
    val+=x*x*scales.getVal(j);
  }
  double denomPart1=weightVariance*val+biasVariance+1.0;  
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double val=0.0;
    double val2=0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double xk = X2.getVal(k, j);
      double xi = X.getVal(row, j);
      double scalesX = xk*scales.getVal(j);
      val+=xk*scalesX;
      val2+=xi*scalesX;
    }
    double numer=weightVariance*val2 + biasVariance;
    double denomPart2=weightVariance*val+biasVariance+1.0;  
    double denom=sqrt(denomPart1*denomPart2);
    double arg = numer/denom;
    double kval=variance*weightVariance/sqrt(1-arg*arg);
    
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += (X2.getVal(k, j)/denom-X.getVal(row, j)*denomPart2*numer/(denom*denom*denom))*kval*scales.getVal(j);
      gX.setVal(val, k, j);
    }
  }
}
void CMlpardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double val=0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double x = X.getVal(i, j);
      val+=x*x*scales.getVal(j);
    }
    double numer=weightVariance*val+biasVariance;  
    double denom=numer+1.0;
    double arg=numer/denom;
    double kval=variance*weightVariance/sqrt(1-arg*arg);
    for(unsigned int j=0; j<X.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(i, j);
      val += 2*(1/denom - numer/(denom*denom))*kval*X.getVal(i, j)*scales.getVal(j);
      gX.setVal(val, i, j);
    }
  }
}
double CMlpardKern::getWhite() const
{
  return 0.0;
}

double CMlpardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				   const CMatrix& X2, unsigned int index2) const
{
  double valij=0.0;
  double valii=0.0;
  double valjj=0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    double xi = X1.getVal(index1, i);
    double xj = X2.getVal(index2, i);
    valij+=xi*xj*scales.getVal(i);
    valii+=xi*xi*scales.getVal(i);
    valjj+=xj*xj*scales.getVal(i);
  }
  double numer=weightVariance*valij + biasVariance;
  double denom1=weightVariance*valii+biasVariance+1.0;  
  double denom2=weightVariance*valjj+biasVariance+1.0;  
  return variance*asin(numer/sqrt(denom1*denom2));
}

void CMlpardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const double w = weightVariance;
  const double b = biasVariance;
  const double v = variance;
  CMatrix G(X.getRows(), X2.getRows());
  mlpArdFillGram(G, innerProdi, innerProdj, X, X2, scales);
  double g1, g2, g3;
  mlpGradParamsBulkRect(G, innerProdi, innerProdj, covGrad, w, b, v, g1, g2, g3);
  gscales.resize(1, getInputDim());
  mlpGradParamsBulkRectScales(gscales, X, X2, G, innerProdi, innerProdj, covGrad, w, b, v);
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  for(unsigned int k = 0; k < getInputDim(); k++)
    g.setVal(gscales.getVal(k), k + 3);
  if(regularise)
    addPriorGrad(g);
}
void CMlpardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  const double w = weightVariance;
  const double b = biasVariance;
  const double v = variance;
  CMatrix Xs(X);
  for(unsigned int j = 0; j < X.getCols(); j++)
    Xs.scaleCol(j, sqrt(scales.getVal(j)));
  CMatrix G(X.getRows(), X.getRows());
  G.syrk(Xs, 1.0, 0.0, "u", "n");
  innerProdi.resize(1, X.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    innerProdi.setVal(Xs.norm2Row(i), i);
  double g1, g2, g3;
  mlpGradParamsBulkSym(G, innerProdi, covGrad, w, b, v, g1, g2, g3);
  gscales.resize(1, getInputDim());
  mlpGradParamsBulkSymScales(gscales, X, G, innerProdi, covGrad, w, b, v);
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  for(unsigned int k = 0; k < getInputDim(); k++)
    g.setVal(gscales.getVal(k), k + 3);
  if(regularise)
    addPriorGrad(g);
}
double CMlpardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CMlpardKern");
  
}
double CMlpardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CMlpardKern");
  
}

// the POLY ARD kernel.
CPolyardKern::CPolyardKern() : CArdKern()
{
  _init();
}
CPolyardKern::CPolyardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
  
}
CPolyardKern::CPolyardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CPolyardKern::CPolyardKern(const CPolyardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  weightVariance=kern.weightVariance;
  biasVariance=kern.biasVariance;
  scales = kern.scales;
}
// Class destructor
CPolyardKern::~CPolyardKern()
{
}
void CPolyardKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  double deg = getDegree();
  if((deg - (int)deg)==0)
    writeToStream(out, "degree", (int)deg);
  else
    writeToStream(out, "degree", deg);
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);



}
void CPolyardKern::readParamsFromStream(istream& in)
{
//   string tbaseType = getBaseTypeStream(in);
//   if(tbaseType != getBaseType())
//     throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, " + getType() + ".");
//   string ttype = getTypeStream(in);
//   if(ttype != getType())
//     throw ndlexceptions::StreamFormatError("type", "Error mismatch between saved type, " + ttype + ", and Class type, " + getType() + ".");
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int numParams=readIntFromStream(in, "numParams");
  setDegree(readDoubleFromStream(in, "degree"));

  CMatrix par(1, numParams);
  par.fromStream(in);
  if(numParams==getNumParams())
    setParams(par);
  else
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);

}
double CPolyardKern::getVariance() const
{
  return variance;
}
void CPolyardKern::_init()
{
  nParams = 3;
  setType("polyard");
  setName("Polynomial ARD");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);
}
void CPolyardKern::setInitParam()
{
  nParams = 3+getInputDim();
  weightVariance=1.0;
  biasVariance=1.0;
  variance = 1.0;
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=3; i<getInputDim()+3; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(3);
  degree = 2.0;
}

double CPolyardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  double val=0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    double x = X.getVal(index, i);
    val+=x*x*scales.getVal(i);
  }
  double arg=weightVariance*val+biasVariance;  
  return variance*pow(arg, degree);
}
// Parameters are kernel parameters
void CPolyardKern::setParam(double val, unsigned int paramNo)
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    weightVariance=val;
    break;
  case 1:
    biasVariance=val;
    break;
  case 2:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }    
  }
}
double CPolyardKern::getParam(unsigned int paramNo) const
{
  
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return weightVariance;
    break;
  case 1:
    return biasVariance;
    break;
  case 2:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CPolyardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double valik=0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      valik+=X.getVal(row, j)*X2.getVal(k, j)*scales.getVal(j);
    }
    double arg=weightVariance*valik + biasVariance;
    double kval=degree*variance*weightVariance*pow(arg, degree-1);
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(k, j);
      val += kval*X2.getVal(k, j)*scales.getVal(j);
      gX.setVal(val, k, j);
    }
  }
}
void CPolyardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double val=0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double x = X.getVal(i, j);
      val+=x*x*scales.getVal(j);
    }
    double arg=weightVariance*val + biasVariance;
    double kval=degree*variance*weightVariance*pow(arg, degree-1);
    for(unsigned int j=0; j<X.getCols(); j++)
    {
      double val = 0.0;
      if(addG)
	val = gX.getVal(i, j);
      val += 2*kval*X.getVal(i, j)*scales.getVal(j);
      gX.setVal(val, i, j);
    }
  }
}
double CPolyardKern::getWhite() const
{
  return 0.0;
}

double CPolyardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				    const CMatrix& X2, unsigned int index2) const
{
  double valij=0.0;
  for(unsigned int i=0; i<getInputDim(); i++)
  {
    valij+=X1.getVal(index1, i)*X2.getVal(index2, i)*scales.getVal(i);
  }
  double arg=weightVariance*valij + biasVariance;
  return variance*pow(arg, degree);
}

void CPolyardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  innerProdi.resize(1, X.getRows());
  gscales.zeros();
  
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      double val=0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	val+=X.getVal(i, k)*X2.getVal(j, k)*scales.getVal(k);
      }
      double arg=weightVariance*val + biasVariance;
      double baseCovGrad = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, j);
      g1+=baseCovGrad*val;
      g2+=baseCovGrad;
      g3+=pow(arg, degree)*covGrad.getVal(i, j);


      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double g4=gscales.getVal(k);
	g4+=X.getVal(i, k)*X2.getVal(j, k)*baseCovGrad*weightVariance;
	gscales.setVal(g4, k);
      }
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k), k+3);
  if(regularise)
    addPriorGrad(g);

}
void CPolyardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  innerProdi.resize(1, X.getRows());
  gscales.zeros();
  innerProdi.zeros();
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double val=0.0;
    for(unsigned int k=0; k<getInputDim(); k++)
    {
      double x = X.getVal(i, k);
      val+=x*x*scales.getVal(k);
    }
    innerProdi.setVal(val, i);
  }
  
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    for(unsigned int j=0; j<i; j++)
    {
      double val=0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	val+=X.getVal(i, k)*X.getVal(j, k)*scales.getVal(k);
      }
      double arg=weightVariance*val + biasVariance;
      double baseCovGrad = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, j);
      g1+=baseCovGrad*val;
      g2+=baseCovGrad;
      g3+=pow(arg, degree)*covGrad.getVal(i, j);


      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double g4=gscales.getVal(k);
	g4+=X.getVal(i, k)*X.getVal(j, k)*baseCovGrad*weightVariance;
	gscales.setVal(g4, k);
      }
    }
  }
  // double due to symmetry.
  g1*=2.0;
  g2*=2.0;
  g3*=2.0;
  gscales.scale(2.0);
  // add effect of diagonals.
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double arg = weightVariance*innerProdi.getVal(i)+biasVariance;
    double baseCovGrad = variance*degree*pow(arg, degree-1)*covGrad.getVal(i, i);
    g1+=baseCovGrad*innerProdi.getVal(i);
      
    g2+=baseCovGrad;
    g3+=pow(arg, degree)*covGrad.getVal(i, i);

    for(unsigned int k=0; k<getInputDim(); k++)
    {
      double g4=gscales.getVal(k);
      double xik=X.getVal(i, k);
      g4+=xik*xik*baseCovGrad*weightVariance;
      gscales.setVal(g4, k);
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  g.setVal(g3, 2);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k), k+3);
  if(regularise)
    addPriorGrad(g);

}
double CPolyardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CPolyardKern");
  
}
double CPolyardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError( "Error getGradParam is not currently implemented for CPolyardKern");
  
}

// the Matern 3/2 ARD kernel.
CMatern32ardKern::CMatern32ardKern() : CArdKern()
{
  _init();
}
CMatern32ardKern::CMatern32ardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMatern32ardKern::CMatern32ardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CMatern32ardKern::CMatern32ardKern(const CMatern32ardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
  scales = kern.scales;
}
// Class destructor
CMatern32ardKern::~CMatern32ardKern()
{
}
double CMatern32ardKern::getVariance() const
{
  return variance;
}
void CMatern32ardKern::_init()
{
  nParams = 2;
  setType("matern32ard");
  setName("Matern dof=3/2 ARD");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CMatern32ardKern::setInitParam()
{
  nParams = 2+getInputDim();
  lengthScale = 1.0;
  variance = 1.0;

  // input scales.
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=2; i<getInputDim()+2; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(2);
}

inline double CMatern32ardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
// Parameters are kernel parameters
void CMatern32ardKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale=val;
    break;
  case 1:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }    
  }
}
double CMatern32ardKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
    break;
  case 1:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CMatern32ardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 3.0/(lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r2 = 0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double dx = X.getVal(row, j)-X2.getVal(k, j);
      r2 += scales.getVal(j)*dx*dx;
    }
    double t = sqrt(r2*wi2);
    double expmt = exp(-t);
    double K = variance*(1+t)*expmt;
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(t != 0.0)
      {
	double dx = X2.getVal(k, j)-X.getVal(row, j);
	val = wi2*scales.getVal(j)*dx/t*(K-variance*expmt);
      }
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CMatern32ardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CMatern32ardKern::getWhite() const
{
  return 0.0;
}

double CMatern32ardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				     const CMatrix& X2, unsigned int index2) const
{
  double r2 = 0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
  {
    double dx = X1.getVal(index1, j)-X2.getVal(index2, j);
    r2 += scales.getVal(j)*dx*dx;
  }
  double wi2 = 3.0/(lengthScale*lengthScale);
  double t = sqrt(r2*wi2);
  return variance*(1+t)*exp(-t);
}

void CMatern32ardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double wi2=3.0/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<X2.getRows(); i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X2.getVal(i, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double t = sqrt(r2*wi2);
      double expmt = exp(-t);
      double k = (1+t)*expmt;
      double ratio;
      if(t==0.0)
	ratio = 1.0;
      else
	ratio = r2/t;
      g1 += cgVal*wi2/lengthScale*ratio*(k-expmt);
      g2 += cgVal*k;
      for(unsigned int kk=0; kk<getInputDim(); kk++)
      {
	double xi = X.getVal(j, kk);
	double xj = X2.getVal(i, kk);
	double g3 = gscales.getVal(kk);
	g3 += wi2*cgVal*expmt*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, kk);
      }
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2, 1);
  for(unsigned int kk=0; kk<getInputDim(); kk++)
    g.setVal(gscales.getVal(kk), kk+2);
  if(regularise)
    addPriorGrad(g);
}

void CMatern32ardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double wi2=3.0/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X.getVal(i, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double t = sqrt(r2*wi2);
      double expmt = exp(-t);
      double k = (1+t)*expmt;
      double ratio;
      if(t==0.0)
	ratio = 1.0;
      else
	ratio = r2/t;
      g1 += cgVal*wi2/lengthScale*ratio*(k-expmt);
      g2 += cgVal*k;
      for(unsigned int kk=0; kk<getInputDim(); kk++)
      {
	double xi = X.getVal(j, kk);
	double xj = X.getVal(i, kk);
	double g3 = gscales.getVal(kk);
	g3 += wi2*cgVal*expmt*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, kk);
      }
    }
    g2 += 0.5*covGrad.getVal(j, j);
  }
  gscales.scale(2.0);
  g.setVal(2.0*g1*variance, 0);
  g.setVal(2.0*g2, 1);
  for(unsigned int kk=0; kk<getInputDim(); kk++)
    g.setVal(gscales.getVal(kk), kk+2);
  if(regularise)
    addPriorGrad(g);
}

double CMatern32ardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern32ardKern");
}
double CMatern32ardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern32ardKern");
}

// the Matern 5/2 ARD kernel.
CMatern52ardKern::CMatern52ardKern() : CArdKern()
{
  _init();
}
CMatern52ardKern::CMatern52ardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CMatern52ardKern::CMatern52ardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CMatern52ardKern::CMatern52ardKern(const CMatern52ardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
  scales = kern.scales;
}
// Class destructor
CMatern52ardKern::~CMatern52ardKern()
{
}
double CMatern52ardKern::getVariance() const
{
  return variance;
}
void CMatern52ardKern::_init()
{
  nParams = 2;
  setType("matern52ard");
  setName("Matern dof=5/2 ARD");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CMatern52ardKern::setInitParam()
{
  nParams = 2+getInputDim();
  lengthScale = 1.0;
  variance = 1.0;

  // input scales.
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=2; i<getInputDim()+2; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(2);
}

inline double CMatern52ardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
// Parameters are kernel parameters
void CMatern52ardKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale=val;
    break;
  case 1:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }    
  }
}
double CMatern52ardKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
    break;
  case 1:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-2);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CMatern52ardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 5.0/(lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r2 = 0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double dx = X.getVal(row, j)-X2.getVal(k, j);
      r2 += scales.getVal(j)*dx*dx;
    }
    double n2wi2 = r2*wi2;
    double t = sqrt(n2wi2);
    double expmt = exp(-t);
    double K = variance*(1+t+n2wi2/3.0)*expmt;
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double dx = X2.getVal(k, j)-X.getVal(row, j);
      double ratio = (t != 0.0) ? dx/t : 0.0;
      double val = scales.getVal(j)*(wi2*ratio*(K-variance*expmt) - variance*2.0*wi2/3.0*dx*expmt);
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CMatern52ardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CMatern52ardKern::getWhite() const
{
  return 0.0;
}

double CMatern52ardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				     const CMatrix& X2, unsigned int index2) const
{
  double r2 = 0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
  {
    double dx = X1.getVal(index1, j)-X2.getVal(index2, j);
    r2 += scales.getVal(j)*dx*dx;
  }
  double wi2 = 5.0/(lengthScale*lengthScale);
  double n2wi2 = r2*wi2;
  double t = sqrt(n2wi2);
  return variance*(1+t+n2wi2/3.0)*exp(-t);
}

void CMatern52ardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double wi2=5.0/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<X2.getRows(); i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X2.getVal(i, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double n2wi2 = r2*wi2;
      double t = sqrt(n2wi2);
      double expmt = exp(-t);
      double k = (1+t+n2wi2/3.0)*expmt;
      double ratio;
      if(t==0.0)
	ratio = 1.0;
      else
	ratio = r2/t;
      g1 += cgVal*(wi2/lengthScale*ratio*(k-expmt)-2.0*wi2/(3.0*lengthScale)*r2*expmt);
      g2 += cgVal*k;
      double factor = wi2*(1+t)*expmt/3.0;
      for(unsigned int kk=0; kk<getInputDim(); kk++)
      {
	double xi = X.getVal(j, kk);
	double xj = X2.getVal(i, kk);
	double g3 = gscales.getVal(kk);
	g3 += factor*cgVal*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, kk);
      }
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2, 1);
  for(unsigned int kk=0; kk<getInputDim(); kk++)
    g.setVal(gscales.getVal(kk), kk+2);
  if(regularise)
    addPriorGrad(g);
}

void CMatern52ardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  gscales.zeros();
  double wi2=5.0/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double cgVal = covGrad.getVal(j,i);
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X.getVal(i, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double n2wi2 = r2*wi2;
      double t = sqrt(n2wi2);
      double expmt = exp(-t);
      double k = (1+t+n2wi2/3.0)*expmt;
      double ratio;
      if(t==0.0)
	ratio = 1.0;
      else
	ratio = r2/t;
      g1 += cgVal*(wi2/lengthScale*ratio*(k-expmt)-2.0*wi2/(3.0*lengthScale)*r2*expmt);
      g2 += cgVal*k;
      double factor = wi2*(1+t)*expmt/3.0;
      for(unsigned int kk=0; kk<getInputDim(); kk++)
      {
	double xi = X.getVal(j, kk);
	double xj = X.getVal(i, kk);
	double g3 = gscales.getVal(kk);
	g3 += factor*cgVal*(xi*xj-.5*xi*xi-.5*xj*xj)*variance;
	gscales.setVal(g3, kk);
      }
    }
    g2 += 0.5*covGrad.getVal(j, j);
  }
  gscales.scale(2.0);
  g.setVal(2.0*g1*variance, 0);
  g.setVal(2.0*g2, 1);
  for(unsigned int kk=0; kk<getInputDim(); kk++)
    g.setVal(gscales.getVal(kk), kk+2);
  if(regularise)
    addPriorGrad(g);
}

double CMatern52ardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern52ardKern");
}
double CMatern52ardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CMatern52ardKern");
}

// the Rational Quadratic ARD kernel.
CRatQuadardKern::CRatQuadardKern() : CArdKern()
{
  _init();
}
CRatQuadardKern::CRatQuadardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CRatQuadardKern::CRatQuadardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CRatQuadardKern::CRatQuadardKern(const CRatQuadardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  alpha = kern.alpha;
  lengthScale = kern.lengthScale;
  scales = kern.scales;
}
// Class destructor
CRatQuadardKern::~CRatQuadardKern()
{
}
void CRatQuadardKern::writeFormToStream(ostream& out) const
{
  writeToStream(out, RATQUAD_FORM_KEY, "gpy");
}
void CRatQuadardKern::readParamsFromStream(istream& in)
{
  const bool isGpyForm = readRatQuadForm(in);
  CKern::readParamsFromStream(in);
  if(!isGpyForm)
    ratQuadFromGpmat(*this);
}
#ifdef _NDLMATLAB
void CRatQuadardKern::addParamToMxArray(mxArray* matlabArray) const
{
  CArdKern::addParamToMxArray(matlabArray);
  mxSetField(matlabArray, 0, "lengthScale", convertMxArray(lengthScale/sqrt(alpha)));
}
void CRatQuadardKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  CArdKern::extractParamFromMxArray(matlabArray);
  ratQuadFromGpmat(*this);
}
#endif
double CRatQuadardKern::getVariance() const
{
  return variance;
}
void CRatQuadardKern::_init()
{
  nParams = 3;
  setType("ratquadard");
  setName("Rational Quadratic ARD");
  setParamName("alpha", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("lengthScale", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(true);
}
void CRatQuadardKern::setInitParam()
{
  nParams = 3+getInputDim();
  alpha = 1.0;
  lengthScale = 1.0;
  variance = 1.0;

  // input scales.
  scales.resize(1, getInputDim());
  gscales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i=3; i<getInputDim()+3; i++)
  {
    string name = "inputScale";
    setParamName(name, i);
  }
  initScaleTransforms(3);
}

inline double CRatQuadardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
// Parameters are kernel parameters
void CRatQuadardKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    alpha=val;
    break;
  case 1:
    lengthScale=val;
    break;
  case 2:
    variance=val;
    break;
  default:
    if(paramNo<nParams)
      scales.setVal(val, paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }    
  }
}
double CRatQuadardKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  switch(paramNo)
  {
  case 0:
    return alpha;
    break;
  case 1:
    return lengthScale;
    break;
  case 2:
    return variance;
    break;
  default:
    if(paramNo<nParams)
      return scales.getVal(paramNo-3);
    else
    {
      throw ndlexceptions::Error("Requested parameter doesn't exist.");
    }  
  }
}
void CRatQuadardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double wi2 = 0.5/(lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r2 = 0.0;
    for(unsigned int j=0; j<getInputDim(); j++)
    {
      double dx = X.getVal(row, j)-X2.getVal(k, j);
      r2 += scales.getVal(j)*dx*dx;
    }
    double ratquadPart = alpha*variance*pow((1+r2*wi2),-(alpha+1))/(lengthScale*lengthScale);
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = ratquadPart*scales.getVal(j)*(X2.getVal(k, j)-X.getVal(row, j));
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CRatQuadardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CRatQuadardKern::getWhite() const
{
  return 0.0;
}

double CRatQuadardKern::computeElement(const CMatrix& X1, unsigned int index1, 
				     const CMatrix& X2, unsigned int index2) const
{
  double r2 = 0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
  {
    double dx = X1.getVal(index1, j)-X2.getVal(index2, j);
    r2 += scales.getVal(j)*dx*dx;
  }
  double wi2 = 0.5/(lengthScale*lengthScale);
  return variance*pow(1+r2*wi2, -alpha);
}

void CRatQuadardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  gscales.zeros();
  double wi2=0.5/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<X2.getRows(); i++)
    {
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X2.getVal(i, k)-X.getVal(j, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double baseVal = (1+r2*wi2);
      double kbase = pow(baseVal, -alpha);
      double kbase2 = -alpha*kbase/baseVal;
      double cgVal = covGrad.getVal(j,i);
      g1 -= cgVal*log(baseVal)*kbase;
      g2 -= cgVal*(r2*kbase2);
      g3 += kbase*cgVal;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X2.getVal(i, k);
	double gs = gscales.getVal(k);
	gs += cgVal*kbase2*dx*dx;
	gscales.setVal(gs, k);
      }
    }
  }
  g.setVal(g1*variance, 0);
  g.setVal(g2*variance*2*wi2/lengthScale, 1);
  g.setVal(g3, 2);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k)*variance*wi2, k+3);
  if(regularise)
    addPriorGrad(g);
}

void CRatQuadardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  MATRIXPROPERTIES(covGrad.isSymmetric());
  double g1=0.0;
  double g2=0.0;
  double g3=0.0;
  gscales.zeros();
  double wi2=0.5/(lengthScale*lengthScale);
  unsigned int nrows = X.getRows();
  for(unsigned int j=0; j<nrows; j++)
  {
    for(unsigned int i=0; i<j; i++)
    {
      double r2 = 0.0;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(i, k)-X.getVal(j, k);
	r2 += scales.getVal(k)*dx*dx;
      }
      double baseVal = (1+r2*wi2);
      double kbase = pow(baseVal, -alpha);
      double kbase2 = -alpha*kbase/baseVal;
      double cgVal = covGrad.getVal(j,i);
      g1 -= cgVal*log(baseVal)*kbase;
      g2 -= cgVal*(r2*kbase2);
      g3 += kbase*cgVal;
      for(unsigned int k=0; k<getInputDim(); k++)
      {
	double dx = X.getVal(j, k)-X.getVal(i, k);
	double gs = gscales.getVal(k);
	gs += cgVal*kbase2*dx*dx;
	gscales.setVal(gs, k);
      }
    }
    g3 += 0.5*covGrad.getVal(j, j);
  }
  gscales.scale(2.0*variance*wi2);
  g.setVal(2.0*g1*variance, 0);
  g.setVal(4.0*g2*variance*wi2/lengthScale, 1);
  g.setVal(2.0*g3, 2);
  for(unsigned int k=0; k<getInputDim(); k++)
    g.setVal(gscales.getVal(k), k+3);
  if(regularise)
    addPriorGrad(g);
}

double CRatQuadardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CRatQuadardKern");
}
double CRatQuadardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CRatQuadardKern");
}

// the Standard Periodic kernel (GPy-aligned, isotropic period/lengthScale: CIP-000C v1).
CStdPeriodicKern::CStdPeriodicKern() : CKern()
{
  _init();
}
CStdPeriodicKern::CStdPeriodicKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CStdPeriodicKern::CStdPeriodicKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CStdPeriodicKern::CStdPeriodicKern(const CStdPeriodicKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
  period = kern.period;
}
// Class destructor
CStdPeriodicKern::~CStdPeriodicKern()
{
}
double CStdPeriodicKern::getVariance() const
{
  return variance;
}
void CStdPeriodicKern::_init()
{
  nParams = 3;
  setType("stdperiodic");
  setName("Standard Periodic");
  setParamName("period", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("lengthScale", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(true);
}
void CStdPeriodicKern::setInitParam()
{
  period = 1.0;
  lengthScale = 1.0;
  variance = 1.0;
}

inline double CStdPeriodicKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CStdPeriodicKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CStdPeriodicKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    period = val;
    break;
  case 1:
    lengthScale = val;
    break;
  case 2:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CStdPeriodicKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return period;
    break;
  case 1:
    return lengthScale;
    break;
  case 2:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CStdPeriodicKern::computeElement(const CMatrix& X1, unsigned int index1, 
				      const CMatrix& X2, unsigned int index2) const
{
  double term = 0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
  {
    double base = M_PI*(X1.getVal(index1, j)-X2.getVal(index2, j))/period;
    double s = sin(base)/lengthScale;
    term += s*s;
  }
  return variance*exp(-0.5*term);
}
// gradient of the kernel function w.r.t. the data (derivative with respect to X, the `row' point).
void CStdPeriodicKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double factor = M_PI/(period*lengthScale*lengthScale);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double kval = computeElement(X, row, X2, k);
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double base = M_PI*(X.getVal(row, j)-X2.getVal(k, j))/period;
      double val = -kval*factor*sin(base)*cos(base);
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CStdPeriodicKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CStdPeriodicKern::getWhite() const
{
  return 0.0;
}
// gradient of the kernel function w.r.t. the parameters (0:period, 1:lengthScale, 2:variance, two data matrices given)
void CStdPeriodicKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double gPeriod=0.0;
  double gLs=0.0;
  double gVar=0.0;
  unsigned int nrows = X.getRows();
  for(unsigned int i=0; i<nrows; i++)
  {
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      double term = 0.0;
      double sumBaseSin2Base = 0.0;
      for(unsigned int d=0; d<getInputDim(); d++)
      {
	double base = M_PI*(X.getVal(i, d)-X2.getVal(j, d))/period;
	double s = sin(base);
	term += (s*s)/(lengthScale*lengthScale);
	sumBaseSin2Base += base*sin(2.0*base);
      }
      double expTerm = exp(-0.5*term);
      double k = variance*expTerm;
      double cgVal = covGrad.getVal(i,j);
      gVar += cgVal*expTerm;
      gLs += cgVal*k*term/lengthScale;
      gPeriod += cgVal*k*0.5/(period*lengthScale*lengthScale)*sumBaseSin2Base;
    }
  }
  g.setVal(gPeriod, 0);
  g.setVal(gLs, 1);
  g.setVal(gVar, 2);
  if(regularise)
    addPriorGrad(g);
}
// gradient of the kernel function w.r.t. the parameters (one data matrix given)
void CStdPeriodicKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise); // just call it like the non-sym. case
  return; // it could be sped up by exploiting the fact it's symmetric
}

double CStdPeriodicKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CStdPeriodicKern");
}
double CStdPeriodicKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CStdPeriodicKern");
}

// the Cosine kernel (GPy-aligned, stationary: k(r)=variance*cos(r)).
CCosineKern::CCosineKern() : CStationaryKern()
{
  _init();
}
CCosineKern::CCosineKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CCosineKern::CCosineKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CCosineKern::CCosineKern(const CCosineKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
}
// Class destructor
CCosineKern::~CCosineKern()
{
}
double CCosineKern::getVariance() const
{
  return variance;
}
void CCosineKern::_init()
{
  nParams = 2;
  setType("cosine");
  setName("Cosine");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CCosineKern::setInitParam()
{
  lengthScale = 1.0;
  variance = 1.0;
}

inline double CCosineKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CCosineKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
// Parameters are kernel parameters
void CCosineKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CCosineKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
    break;
  case 1:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
// gradient of the kernel function w.r.t. the data (derivative with respect to X, the `row' point).
void CCosineKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r = scaleFactor() * sqrt(dist2Active(X, row, X2, k));
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(r != 0.0)
      {
	double dx = X.getVal(row, j)-X2.getVal(k, j);
	val = -variance*sin(r)*dx/(lengthScale*lengthScale*r);
      }
      if(addG)
	gX.addVal(val, k, j);
      else 
	gX.setVal(val, k, j);
    }
  }
}
void CCosineKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CCosineKern::getWhite() const
{
  return 0.0;
}
// gradient of the kernel function w.r.t. the parameters (0:lengthScale, 1:variance, two data matrices given)
void CCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;
  for(unsigned int i=0; i<nrows; i++)
  {
    for(unsigned int j=0; j<ncols; j++)
    {
      double d2 = 0.0;
      double cosr = 0.0;
      if(useWork)
      {
        d2 = rectR2(i, j);
        cosr = rectK(i, j) * invVar;
      }
      else
      {
        d2 = dist2Active(X, i, X2, j);
        cosr = cos(sqrt(d2)/lengthScale);
      }
      double r = sqrt(d2)/lengthScale;
      double cgVal = covGrad.getVal(i,j);
      g1 += cgVal*sin(r)*r;
      g2 += cgVal*cosr;
    }
  }
  g.setVal(g1*variance/lengthScale, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}
// gradient of the kernel function w.r.t. the parameters (one data matrix given)
void CCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise); // just call it like the non-sym. case
  return; // it could be sped up by exploiting the fact it's symmetric
}

double CCosineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CCosineKern");
}
double CCosineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CCosineKern");
}

namespace {
// numpy.sinc(x) = sin(π x)/(π x); GPy Sinc uses variance * np.sinc(2 r).
inline double numpySinc(double x)
{
  if(fabs(x) < 1e-8)
    return 1.0;
  const double pix = M_PI * x;
  return sin(pix) / pix;
}
} // namespace

// CIP-0038: GPy Sinc — k(r) = variance * sinc(2 r) with numpy sinc.
CSincKern::CSincKern() : CStationaryKern()
{
  _init();
}
CSincKern::CSincKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CSincKern::CSincKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CSincKern::CSincKern(const CSincKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
}
CSincKern::~CSincKern()
{
}
double CSincKern::getVariance() const
{
  return variance;
}
void CSincKern::_init()
{
  nParams = 2;
  setType("sinc");
  setName("Sinc");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setStationary(true);
}
void CSincKern::setInitParam()
{
  lengthScale = 1.0;
  variance = 1.0;
}
double CSincKern::K_of_r(double r) const
{
  return variance * numpySinc(2.0 * r);
}
double CSincKern::dK_dr(double r) const
{
  // Match GPy.kern.Sinc.dK_dr (small-angle guard at 1e-5).
  if(fabs(r) < 1e-5)
    return -variance * (4.0 / 3.0) * M_PI * M_PI * r;
  return variance * (cos(2.0 * M_PI * r) - numpySinc(2.0 * r)) / r;
}
inline double CSincKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CSincKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
void CSincKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale = val;
    break;
  case 1:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CSincKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
  case 1:
    return variance;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CSincKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r = scaleFactor() * sqrt(dist2Active(X, row, X2, k));
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(r != 0.0)
      {
	double dx = X.getVal(row, j)-X2.getVal(k, j);
	val = dK_dr(r) * dx / (lengthScale * lengthScale * r);
      }
      if(addG)
	gX.addVal(val, k, j);
      else
	gX.setVal(val, k, j);
    }
  }
}
void CSincKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CSincKern::getWhite() const
{
  return 0.0;
}
void CSincKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1=0.0;
  double g2=0.0;
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  const bool useWork = hasRectWorkspace(X, X2);
  const double invVar = (variance == 0.0) ? 0.0 : 1.0 / variance;
  for(unsigned int i=0; i<nrows; i++)
  {
    for(unsigned int j=0; j<ncols; j++)
    {
      double d2 = 0.0;
      double kvar = 0.0;
      if(useWork)
      {
        d2 = rectR2(i, j);
        kvar = rectK(i, j) * invVar;
      }
      else
      {
        d2 = dist2Active(X, i, X2, j);
        const double r = sqrt(d2)/lengthScale;
        kvar = numpySinc(2.0 * r);
      }
      const double r = sqrt(d2)/lengthScale;
      const double cgVal = covGrad.getVal(i,j);
      // ∂K/∂ℓ = dK/dr * ∂r/∂ℓ = dK/dr * (-r/ℓ)
      g1 += cgVal * dK_dr(r) * (-r / lengthScale);
      g2 += cgVal * kvar;
    }
  }
  g.setVal(g1, 0);
  g.setVal(g2, 1);
  if(regularise)
    addPriorGrad(g);
}
void CSincKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise);
}
double CSincKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CSincKern");
}
double CSincKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CSincKern");
}

// CIP-0038: GPy ExpQuadCosine — σ² exp(-2π² r²) cos(2π r / T).
CExpQuadCosineKern::CExpQuadCosineKern() : CStationaryKern()
{
  _init();
}
CExpQuadCosineKern::CExpQuadCosineKern(unsigned int inDim) : CStationaryKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CExpQuadCosineKern::CExpQuadCosineKern(const CMatrix& X) : CStationaryKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CExpQuadCosineKern::CExpQuadCosineKern(const CExpQuadCosineKern& kern) : CStationaryKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
  lengthScale = kern.lengthScale;
  period = kern.period;
}
CExpQuadCosineKern::~CExpQuadCosineKern()
{
}
double CExpQuadCosineKern::getVariance() const
{
  return variance;
}
void CExpQuadCosineKern::_init()
{
  nParams = 3;
  setType("expquadcosine");
  setName("ExpQuadCosine");
  setParamName("lengthScale", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("variance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("period", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(true);
}
void CExpQuadCosineKern::setInitParam()
{
  lengthScale = 1.0;
  variance = 1.0;
  period = 1.0;
}
double CExpQuadCosineKern::K_of_r(double r) const
{
  return variance * exp(-2.0 * M_PI * M_PI * r * r) * cos(2.0 * M_PI * r / period);
}
double CExpQuadCosineKern::dK_dr(double r) const
{
  const double a = exp(-2.0 * M_PI * M_PI * r * r);
  const double ang = 2.0 * M_PI * r / period;
  return variance * a * (-4.0 * M_PI * M_PI * r * cos(ang)
                         - (2.0 * M_PI / period) * sin(ang));
}
inline double CExpQuadCosineKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance;
}
void CExpQuadCosineKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(d.getCols()==1);
  DIMENSIONMATCH(X.rowsMatch(d));
  d.setVals(variance);
}
void CExpQuadCosineKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    lengthScale = val;
    break;
  case 1:
    variance = val;
    break;
  case 2:
    period = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
  invalidateWorkspace();
}
double CExpQuadCosineKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0:
    return lengthScale;
  case 1:
    return variance;
  case 2:
    return period;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
void CExpQuadCosineKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double r = scaleFactor() * sqrt(dist2Active(X, row, X2, k));
    for(unsigned int j=0; j<X2.getCols(); j++)
    {
      double val = 0.0;
      if(r != 0.0)
      {
	double dx = X.getVal(row, j)-X2.getVal(k, j);
	val = dK_dr(r) * dx / (lengthScale * lengthScale * r);
      }
      if(addG)
	gX.addVal(val, k, j);
      else
	gX.setVal(val, k, j);
    }
  }
}
void CExpQuadCosineKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CExpQuadCosineKern::getWhite() const
{
  return 0.0;
}
void CExpQuadCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double gLs=0.0;
  double gVar=0.0;
  double gPer=0.0;
  const unsigned int nrows = X.getRows();
  const unsigned int ncols = X2.getRows();
  for(unsigned int i=0; i<nrows; i++)
  {
    for(unsigned int j=0; j<ncols; j++)
    {
      const double d2 = dist2Active(X, i, X2, j);
      const double r = sqrt(d2)/lengthScale;
      const double a = exp(-2.0 * M_PI * M_PI * r * r);
      const double ang = 2.0 * M_PI * r / period;
      const double c = cos(ang);
      const double s = sin(ang);
      const double cgVal = covGrad.getVal(i,j);
      gLs += cgVal * dK_dr(r) * (-r / lengthScale);
      gVar += cgVal * a * c;
      // ∂K/∂T = variance * a * (2π r / T²) * sin(2π r / T)
      gPer += cgVal * variance * a * (2.0 * M_PI * r / (period * period)) * s;
    }
  }
  g.setVal(gLs, 0);
  g.setVal(gVar, 1);
  g.setVal(gPer, 2);
  if(regularise)
    addPriorGrad(g);
}
void CExpQuadCosineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise);
}
double CExpQuadCosineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CExpQuadCosineKern");
}
double CExpQuadCosineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not currently implemented for CExpQuadCosineKern");
}

// the Brownian motion kernel (GPy-aligned, non-stationary, 1-D index: k(x,x')=variance*min(x,x') for same-signed, non-zero x, x').
CBrownianKern::CBrownianKern() : CKern()
{
  _init();
}
CBrownianKern::CBrownianKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CBrownianKern::CBrownianKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}  
CBrownianKern::CBrownianKern(const CBrownianKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
}
// Class destructor
CBrownianKern::~CBrownianKern()
{
}
double CBrownianKern::getVariance() const
{
  return variance;
}
void CBrownianKern::_init()
{
  nParams = 1;
  setType("brownian");
  setName("Brownian motion");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(false);
}
void CBrownianKern::setInitParam()
{
  if(getInputDim()!=1)
    throw ndlexceptions::Error("The Brownian kernel is only defined for a single (1-D) input dimension.");
  variance = 1.0;
}

double CBrownianKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variance*fabs(X.getVal(index, 0));
}
// Parameters are kernel parameters
void CBrownianKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    variance = val;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CBrownianKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo==0);
  switch(paramNo)
  {
  case 0:
    return variance;
    break;
  default:
    throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CBrownianKern::computeElement(const CMatrix& X1, unsigned int index1, 
				     const CMatrix& X2, unsigned int index2) const
{
  double x = X1.getVal(index1, 0);
  double y = X2.getVal(index2, 0);
  bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
  if(!sameSign)
    return 0.0;
  double ax = fabs(x);
  double ay = fabs(y);
  return variance*(ax<ay?ax:ay);
}
// gradient of the kernel function w.r.t. the data (derivative with respect to X, the `row' point).
void CBrownianKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  double x = X.getVal(row, 0);
  double sgnX = (x>0.0) - (x<0.0);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    double y = X2.getVal(k, 0);
    bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
    double val = 0.0;
    if(sameSign && fabs(x)<fabs(y))
      val = variance*sgnX;
    if(addG)
      gX.addVal(val, k, 0);
    else 
      gX.setVal(val, k, 0);
  }
}
// gradient of the diagonal of the kernel matrix w.r.t. the data: d(variance*|x|)/dx = variance*sign(x).
void CBrownianKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    double x = X.getVal(i, 0);
    double sgnX = (x>0.0) - (x<0.0);
    double val = variance*sgnX;
    if(addG)
      gX.addVal(val, i, 0);
    else
      gX.setVal(val, i, 0);
  }
}
double CBrownianKern::getWhite() const
{
  return 0.0;
}
// gradient of the kernel function w.r.t. the parameters (0:variance, two data matrices given)
void CBrownianKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1 = 0.0;
  unsigned int nrows = X.getRows();
  for(unsigned int i=0; i<nrows; i++)
  {
    double x = X.getVal(i, 0);
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      double y = X2.getVal(j, 0);
      bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
      double base = 0.0;
      if(sameSign)
      {
	double ax = fabs(x);
	double ay = fabs(y);
	base = (ax<ay?ax:ay);
      }
      g1 += covGrad.getVal(i,j)*base;
    }
  }
  g.setVal(g1, 0);
  if(regularise)
    addPriorGrad(g);
}
// gradient of the kernel function w.r.t. the parameters (one data matrix given)
void CBrownianKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise); // just call it like the non-sym. case
  return; // it could be sped up by exploiting the fact it's symmetric
}

double CBrownianKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CBrownianKern");
}
double CBrownianKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("Error getGradParam is not currently implemented for CBrownianKern");
}

// CIP-0029 Phase 1: Wiener causal root × Gaussian windows.
// f(t)=σ∫_0^t ξ, u_m=∫ψ_m ξ, ψ=(4πs²)^{1/4} N(·;z,s²)
// ⇒ K_fu = σ (4πs²)^{1/4} [Φ((t-z)/s) − Φ(−z/s)].
namespace {
inline double greensPsiNorm(double s)
{
  return pow(4.0 * M_PI * s * s, 0.25);
}
} // namespace

void CBrownianKern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                       double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp = sigma * c;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double dPhi = ndlutil::cumGaussian((t - z) / s) - ndlutil::cumGaussian(-z / s);
      Kfu.setVal(amp * dPhi, n, m);
    }
  }
}

void CBrownianKern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                     const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  // ∂K/∂variance = K/(2 variance)
  double gVar = 0.0;
  const double inv2var = (variance == 0.0) ? 0.0 : 0.5 / variance;
  CMatrix Kfu;
  greensCrossCompute(Kfu, X, Z, s);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      gVar += gKfu.getVal(n, m) * Kfu.getVal(n, m) * inv2var;
  g.setVal(gVar, 0);
}

void CBrownianKern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gZ.resize(M, 1);
  gZ.zeros();
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp_s = sigma * c / s;
  for(unsigned int m = 0; m < M; m++)
  {
    const double z = Z.getVal(m, 0);
    const double phiBeta = ndlutil::ngaussian(-z / s);
    double acc = 0.0;
    for(unsigned int n = 0; n < N; n++)
    {
      const double t = X.getVal(n, 0);
      const double phiAlpha = ndlutil::ngaussian((t - z) / s);
      // ∂K/∂z = σ c / s (−φ(α) + φ(β))
      acc += gKfu.getVal(n, m) * amp_s * (-phiAlpha + phiBeta);
    }
    gZ.setVal(acc, m, 0);
  }
}

void CBrownianKern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gX.resize(N, 1);
  gX.zeros();
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp_s = sigma * c / s;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    double acc = 0.0;
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      // ∂K/∂t = σ c / s φ((t-z)/s)
      acc += gKfu.getVal(n, m) * amp_s * ndlutil::ngaussian((t - z) / s);
    }
    gX.setVal(acc, n, 0);
  }
}

void CBrownianKern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gS.resize(1, 1);
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  double acc = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double alpha = (t - z) / s;
      const double beta = -z / s;
      const double dPhi = ndlutil::cumGaussian(alpha) - ndlutil::cumGaussian(beta);
      const double dKdS = sigma * (
          (c / (2.0 * s)) * dPhi
          + c * (-ndlutil::ngaussian(alpha) * alpha / s
                 + ndlutil::ngaussian(beta) * beta / s));
      acc += gKfu.getVal(n, m) * dKdS;
    }
  }
  gS.setVal(acc, 0, 0);
}

// CIP-0029 Phase 3: integrated Brownian I(t)=∫_0^t W.
CIntegratedBrownianKern::CIntegratedBrownianKern() : CKern()
{
  _init();
}
CIntegratedBrownianKern::CIntegratedBrownianKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CIntegratedBrownianKern::CIntegratedBrownianKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CIntegratedBrownianKern::CIntegratedBrownianKern(const CIntegratedBrownianKern& kern)
  : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  variance = kern.variance;
}
CIntegratedBrownianKern::~CIntegratedBrownianKern()
{
}
double CIntegratedBrownianKern::getVariance() const
{
  return variance;
}
void CIntegratedBrownianKern::_init()
{
  nParams = 1;
  setType("ibrownian");
  setName("Integrated Brownian");
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setStationary(false);
}
void CIntegratedBrownianKern::setInitParam()
{
  if(getInputDim()!=1)
    throw ndlexceptions::Error("The integrated Brownian kernel is only defined for a single (1-D) input dimension.");
  variance = 1.0;
}
double CIntegratedBrownianKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  const double ax = fabs(X.getVal(index, 0));
  return variance * ax * ax * ax / 3.0;
}
void CIntegratedBrownianKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo==0);
  variance = val;
}
double CIntegratedBrownianKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo==0);
  return variance;
}
double CIntegratedBrownianKern::computeElement(const CMatrix& X1, unsigned int index1,
                                              const CMatrix& X2, unsigned int index2) const
{
  const double x = X1.getVal(index1, 0);
  const double y = X2.getVal(index2, 0);
  const bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
  if(!sameSign)
    return 0.0;
  const double a = fabs(x) < fabs(y) ? fabs(x) : fabs(y);
  const double b = fabs(x) < fabs(y) ? fabs(y) : fabs(x);
  // 0≤a≤b: k = variance (a² b / 2 − a³ / 6)
  return variance * (0.5 * a * a * b - a * a * a / 6.0);
}
void CIntegratedBrownianKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row,
                                      const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  BOUNDCHECK(row < X.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  const double x = X.getVal(row, 0);
  const double sgnX = (x>0.0) - (x<0.0);
  const double ax = fabs(x);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    const double y = X2.getVal(k, 0);
    const bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
    double val = 0.0;
    if(sameSign)
    {
      const double ay = fabs(y);
      // ∂/∂ax of k(ax,ay); chain with sgnX.
      double dAbs = 0.0;
      if(ax <= ay)
        dAbs = variance * (ax * ay - 0.5 * ax * ax);
      else
        dAbs = variance * (0.5 * ay * ay);
      val = dAbs * sgnX;
    }
    if(addG)
      gX.addVal(val, k, 0);
    else
      gX.setVal(val, k, 0);
  }
}
void CIntegratedBrownianKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    const double x = X.getVal(i, 0);
    const double sgnX = (x>0.0) - (x<0.0);
    const double ax = fabs(x);
    // d(v |x|³/3)/dx = v x² sgn(x)
    const double val = variance * ax * ax * sgnX;
    if(addG)
      gX.addVal(val, i, 0);
    else
      gX.setVal(val, i, 0);
  }
}
double CIntegratedBrownianKern::getWhite() const
{
  return 0.0;
}
void CIntegratedBrownianKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                                           const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(X.getRows()==covGrad.getRows());
  DIMENSIONMATCH(X2.getRows()==covGrad.getCols());
  double g1 = 0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    const double x = X.getVal(i, 0);
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      const double y = X2.getVal(j, 0);
      const bool sameSign = (x>0.0 && y>0.0) || (x<0.0 && y<0.0);
      double base = 0.0;
      if(sameSign)
      {
        const double a = fabs(x) < fabs(y) ? fabs(x) : fabs(y);
        const double b = fabs(x) < fabs(y) ? fabs(y) : fabs(x);
        base = 0.5 * a * a * b - a * a * a / 6.0;
      }
      g1 += covGrad.getVal(i, j) * base;
    }
  }
  g.setVal(g1, 0);
  if(regularise)
    addPriorGrad(g);
}
void CIntegratedBrownianKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad,
                                           bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise);
}
double CIntegratedBrownianKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2,
                                             const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not implemented for CIntegratedBrownianKern");
}
double CIntegratedBrownianKern::getGradParam(unsigned int index, const CMatrix& X,
                                             const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  throw ndlexceptions::NotImplementedError("getGradParam is not implemented for CIntegratedBrownianKern");
}

// Causal root g(u)=σ u 1_{u≥0} on [0,t]:
// K_fu = σ c [(t−z)(Φ(α)−Φ(β)) + s(φ(α)−φ(β))], α=(t−z)/s, β=−z/s.
void CIntegratedBrownianKern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X,
                                                 const CMatrix& Z, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp = sigma * c;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double alpha = (t - z) / s;
      const double beta = -z / s;
      const double dPhi = ndlutil::cumGaussian(alpha) - ndlutil::cumGaussian(beta);
      const double dPhiDens = ndlutil::ngaussian(alpha) - ndlutil::ngaussian(beta);
      Kfu.setVal(amp * ((t - z) * dPhi + s * dPhiDens), n, m);
    }
  }
}
void CIntegratedBrownianKern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z,
                                               double s, const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  double gVar = 0.0;
  const double inv2var = (variance == 0.0) ? 0.0 : 0.5 / variance;
  CMatrix Kfu;
  greensCrossCompute(Kfu, X, Z, s);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      gVar += gKfu.getVal(n, m) * Kfu.getVal(n, m) * inv2var;
  g.setVal(gVar, 0);
}
void CIntegratedBrownianKern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z,
                                          double s, const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gZ.resize(M, 1);
  gZ.zeros();
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp = sigma * c;
  for(unsigned int m = 0; m < M; m++)
  {
    const double z = Z.getVal(m, 0);
    const double beta = -z / s;
    const double phiBeta = ndlutil::ngaussian(beta);
    double acc = 0.0;
    for(unsigned int n = 0; n < N; n++)
    {
      const double t = X.getVal(n, 0);
      const double alpha = (t - z) / s;
      const double phiAlpha = ndlutil::ngaussian(alpha);
      const double dPhi = ndlutil::cumGaussian(alpha) - ndlutil::cumGaussian(beta);
      // ∂B/∂z, B=(t−z)ΔΦ + s Δφ
      const double dBdz = -dPhi
                          + (t - z) / s * (-phiAlpha + phiBeta)
                          + alpha * phiAlpha - beta * phiBeta;
      acc += gKfu.getVal(n, m) * amp * dBdz;
    }
    gZ.setVal(acc, m, 0);
  }
}
void CIntegratedBrownianKern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z,
                                          double s, const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gX.resize(N, 1);
  gX.zeros();
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  const double amp = sigma * c;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    double acc = 0.0;
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double alpha = (t - z) / s;
      const double beta = -z / s;
      const double dPhi = ndlutil::cumGaussian(alpha) - ndlutil::cumGaussian(beta);
      // ∂B/∂t = ΔΦ
      acc += gKfu.getVal(n, m) * amp * dPhi;
    }
    gX.setVal(acc, n, 0);
  }
}
void CIntegratedBrownianKern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z,
                                          double s, const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gS.resize(1, 1);
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm(s);
  double acc = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    const double t = X.getVal(n, 0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double alpha = (t - z) / s;
      const double beta = -z / s;
      const double phiA = ndlutil::ngaussian(alpha);
      const double phiB = ndlutil::ngaussian(beta);
      const double dPhi = ndlutil::cumGaussian(alpha) - ndlutil::cumGaussian(beta);
      const double dPhiDens = phiA - phiB;
      const double B = (t - z) * dPhi + s * dPhiDens;
      const double dBds = -(t - z) / s * (alpha * phiA - beta * phiB)
                          + dPhiDens
                          + alpha * alpha * phiA - beta * beta * phiB;
      // K = σ c B; dc/ds = c/(2s)
      const double dKdS = sigma * ((c / (2.0 * s)) * B + c * dBds);
      acc += gKfu.getVal(n, m) * dKdS;
    }
  }
  gS.setVal(acc, 0, 0);
}

// Coregionalize kernel (CIP-000D / GPy Coregionalize).
CCoregionalizeKern::CCoregionalizeKern() : CKern(), outputDim(1), rank(1)
{
  _init();
  setInputDim(1);
}
CCoregionalizeKern::CCoregionalizeKern(unsigned int outDim, unsigned int r)
  : CKern(), outputDim(outDim), rank(r)
{
  _init();
  setInputDim(1);
}
CCoregionalizeKern::CCoregionalizeKern(unsigned int inDim, unsigned int outDim, unsigned int r)
  : CKern(), outputDim(outDim), rank(r)
{
  _init();
  setInputDim(inDim);
}
CCoregionalizeKern::CCoregionalizeKern(const CMatrix& X, unsigned int outDim, unsigned int r)
  : CKern(X), outputDim(outDim), rank(r)
{
  _init();
  setInputDim(1);
}
CCoregionalizeKern::CCoregionalizeKern(const CCoregionalizeKern& kern)
  : CKern(kern), outputDim(kern.outputDim), rank(kern.rank),
    W(kern.W), kappa(kern.kappa), B(kern.B)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  W = kern.W;
  kappa = kern.kappa;
  _rebuildB();
}
CCoregionalizeKern::~CCoregionalizeKern()
{
}
void CCoregionalizeKern::_init()
{
  BOUNDCHECK(outputDim>=1);
  BOUNDCHECK(rank>=1);
  nParams = outputDim*rank + outputDim;
  setType("coregionalize");
  setName("coregionalize");
  setStationary(false);
  W.resize(outputDim, rank);
  kappa.resize(1, outputDim);
  B.resize(outputDim, outputDim);
  paramNames.clear();
  clearTransforms();
  for(unsigned int d=0; d<outputDim; d++)
  {
    for(unsigned int r=0; r<rank; r++)
      setParamName("W_" + ndlstrutil::itoa(d) + "_" + ndlstrutil::itoa(r), d*rank + r);
  }
  for(unsigned int d=0; d<outputDim; d++)
  {
    unsigned int idx = outputDim*rank + d;
    setParamName("kappa_" + ndlstrutil::itoa(d), idx);
    addTransform(CTransform::defaultPositive(), idx);
  }
}
void CCoregionalizeKern::setInitParam()
{
  // GPy defaults: W ~ 0.5 N(0,1)/sqrt(rank), kappa = 0.5. Deterministic fill for tests.
  for(unsigned int d=0; d<outputDim; d++)
  {
    for(unsigned int r=0; r<rank; r++)
      W.setVal(0.5/sqrt(static_cast<double>(rank)), d, r);
    kappa.setVal(0.5, d);
  }
  _rebuildB();
}
void CCoregionalizeKern::_rebuildB()
{
  B.resize(outputDim, outputDim);
  B.gemm(W, W, 1.0, 0.0, "n", "t");
  for(unsigned int d=0; d<outputDim; d++)
    B.setVal(B.getVal(d, d) + kappa.getVal(d), d, d);
  B.setSymmetric(true);
}
void CCoregionalizeKern::setW(const CMatrix& Win)
{
  DIMENSIONMATCH(Win.getRows()==outputDim);
  DIMENSIONMATCH(Win.getCols()==rank);
  W.deepCopy(Win);
  _rebuildB();
}
void CCoregionalizeKern::setKappa(const CMatrix& kappaIn)
{
  DIMENSIONMATCH(kappaIn.getRows()==1 || kappaIn.getCols()==outputDim || kappaIn.getRows()==outputDim);
  if(kappaIn.getRows()==1 && kappaIn.getCols()==outputDim)
    kappa.deepCopy(kappaIn);
  else if(kappaIn.getCols()==1 && kappaIn.getRows()==outputDim)
  {
    for(unsigned int d=0; d<outputDim; d++)
      kappa.setVal(kappaIn.getVal(d, 0), d);
  }
  else
    throw ndlexceptions::Error("kappa must be length outputDim");
  _rebuildB();
}
double CCoregionalizeKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int d=0; d<outputDim; d++)
    s += B.getVal(d, d);
  return s/static_cast<double>(outputDim);
}
void CCoregionalizeKern::setVariance(double val)
{
  double cur = getVariance();
  if(cur<=0.0)
    return;
  double scale = val/cur;
  for(unsigned int d=0; d<outputDim; d++)
  {
    for(unsigned int r=0; r<rank; r++)
      W.setVal(W.getVal(d, r)*sqrt(scale), d, r);
    kappa.setVal(kappa.getVal(d)*scale, d);
  }
  _rebuildB();
}
unsigned int CCoregionalizeKern::_indexOf(const CMatrix& X, unsigned int row) const
{
  BOUNDCHECK(activeDims.size()==1);
  unsigned int col = activeDims[0];
  BOUNDCHECK(col<X.getCols());
  return indexFromDouble(X.getVal(row, col), outputDim);
}
double CCoregionalizeKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  unsigned int i = _indexOf(X, index);
  return B.getVal(i, i);
}
double CCoregionalizeKern::computeElement(const CMatrix& X1, unsigned int index1,
                                         const CMatrix& X2, unsigned int index2) const
{
  unsigned int i = _indexOf(X1, index1);
  unsigned int j = _indexOf(X2, index2);
  return B.getVal(i, j);
}
void CCoregionalizeKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo < outputDim*rank)
  {
    unsigned int d = paramNo / rank;
    unsigned int r = paramNo % rank;
    W.setVal(val, d, r);
  }
  else
    kappa.setVal(val, paramNo - outputDim*rank);
  _rebuildB();
}
double CCoregionalizeKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo < outputDim*rank)
  {
    unsigned int d = paramNo / rank;
    unsigned int r = paramNo % rank;
    return W.getVal(d, r);
  }
  return kappa.getVal(paramNo - outputDim*rank);
}
void CCoregionalizeKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
}
void CCoregionalizeKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
void CCoregionalizeKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  // Reduce covGrad onto B indices (GPy _gradient_reduce), then
  // dkappa = diag(dL); dL = dL + dL'; dW[j,r] = sum_i W[i,r]*dL[i,j].
  CMatrix dL(outputDim, outputDim);
  dL.zeros();
  for(unsigned int n=0; n<X.getRows(); n++)
  {
    unsigned int i = _indexOf(X, n);
    for(unsigned int m=0; m<X2.getRows(); m++)
    {
      unsigned int j = _indexOf(X2, m);
      dL.addVal(covGrad.getVal(n, m), j, i);
    }
  }
  for(unsigned int d=0; d<outputDim; d++)
    g.setVal(dL.getVal(d, d), outputDim*rank + d);
  CMatrix dLsym(outputDim, outputDim);
  for(unsigned int i=0; i<outputDim; i++)
    for(unsigned int j=0; j<outputDim; j++)
      dLsym.setVal(dL.getVal(i, j) + dL.getVal(j, i), i, j);
  for(unsigned int j=0; j<outputDim; j++)
  {
    for(unsigned int r=0; r<rank; r++)
    {
      double acc = 0.0;
      for(unsigned int i=0; i<outputDim; i++)
        acc += W.getVal(i, r) * dLsym.getVal(i, j);
      g.setVal(acc, j*rank + r);
    }
  }
  if(regularise)
    addPriorGrad(g);
}
void CCoregionalizeKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  getGradParams(g, X, X, covGrad, regularise);
}
double CCoregionalizeKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CCoregionalizeKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  return getGradParam(index, X, X, cvGrd);
}
void CCoregionalizeKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "outputDim", outputDim);
  writeToStream(out, "rank", rank);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CCoregionalizeKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  outputDim = readIntFromStream(in, "outputDim");
  rank = readIntFromStream(in, "rank");
  _init();
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// Index-white kernel (CIP-000D).
CIndexWhiteKern::CIndexWhiteKern() : CKern(), outputDim(1)
{
  _init();
  setInputDim(1);
}
CIndexWhiteKern::CIndexWhiteKern(unsigned int outDim) : CKern(), outputDim(outDim)
{
  _init();
  setInputDim(1);
}
CIndexWhiteKern::CIndexWhiteKern(unsigned int inDim, unsigned int outDim)
  : CKern(), outputDim(outDim)
{
  _init();
  setInputDim(inDim);
}
CIndexWhiteKern::CIndexWhiteKern(const CMatrix& X, unsigned int outDim)
  : CKern(X), outputDim(outDim)
{
  _init();
  setInputDim(1);
}
CIndexWhiteKern::CIndexWhiteKern(const CIndexWhiteKern& kern)
  : CKern(kern), outputDim(kern.outputDim), variances(kern.variances)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CIndexWhiteKern::~CIndexWhiteKern()
{
}
void CIndexWhiteKern::_init()
{
  BOUNDCHECK(outputDim>=1);
  nParams = outputDim;
  setType("indexwhite");
  setName("index white");
  setStationary(false);
  variances.resize(1, outputDim);
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
  {
    setParamName("variance_" + ndlstrutil::itoa(i), i);
    addTransform(CTransform::defaultPositive(), i);
  }
}
void CIndexWhiteKern::setInitParam()
{
  for(unsigned int d=0; d<outputDim; d++)
    variances.setVal(exp(-2.0), d);
}
unsigned int CIndexWhiteKern::_indexOf(const CMatrix& X, unsigned int row) const
{
  BOUNDCHECK(activeDims.size()==1);
  unsigned int col = activeDims[0];
  BOUNDCHECK(col<X.getCols());
  return indexFromDouble(X.getVal(row, col), outputDim);
}
double CIndexWhiteKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int d=0; d<outputDim; d++)
    s += variances.getVal(d);
  return s/static_cast<double>(outputDim);
}
void CIndexWhiteKern::setVariance(double val)
{
  for(unsigned int d=0; d<outputDim; d++)
    variances.setVal(val, d);
}
double CIndexWhiteKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return variances.getVal(_indexOf(X, index));
}
double CIndexWhiteKern::computeElement(const CMatrix& X1, unsigned int index1,
                                       const CMatrix& X2, unsigned int index2) const
{
  return 0.0;
}
void CIndexWhiteKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  variances.setVal(val, paramNo);
}
double CIndexWhiteKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return variances.getVal(paramNo);
}
void CIndexWhiteKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
}
void CIndexWhiteKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CIndexWhiteKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  return 0.0;
}
double CIndexWhiteKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  double g = 0.0;
  for(unsigned int n=0; n<X.getRows(); n++)
  {
    if(_indexOf(X, n)==index)
      g += covGrad.getVal(n, n);
  }
  return g;
}
void CIndexWhiteKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "outputDim", outputDim);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CIndexWhiteKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  outputDim = readIntFromStream(in, "outputDim");
  _init();
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 1: GPy-parity static and precomputed covariances.
// ---------------------------------------------------------------------------

// WienerVelocity: CIntegratedBrownianKern under GPy's name.
CWienerVelocityKern::CWienerVelocityKern() : CIntegratedBrownianKern()
{
  _initName();
}
CWienerVelocityKern::CWienerVelocityKern(unsigned int inDim) : CIntegratedBrownianKern(inDim)
{
  _initName();
}
CWienerVelocityKern::CWienerVelocityKern(const CMatrix& X) : CIntegratedBrownianKern(X)
{
  _initName();
}
CWienerVelocityKern::CWienerVelocityKern(const CWienerVelocityKern& kern)
  : CIntegratedBrownianKern(kern)
{
  _initName();
}
CWienerVelocityKern::~CWienerVelocityKern()
{
}
void CWienerVelocityKern::_initName()
{
  setType("wienervelocity");
  setName("WienerVelocity");
}

// Fixed: K = variance*C on the n training points that C was built for.
CFixedKern::CFixedKern() : CKern(), variance(1.0)
{
  _init();
  setInputDim(1);
}
CFixedKern::CFixedKern(unsigned int inDim, const CMatrix& K)
  : CKern(), variance(1.0), covariance(K)
{
  if(!K.isSquare())
    throw ndlexceptions::Error("Fixed kernel covariance must be square.");
  _init();
  setInputDim(inDim);
}
CFixedKern::CFixedKern(const CFixedKern& kern)
  : CKern(kern), variance(kern.variance), covariance(kern.covariance)
{
  _init();
  setInputDim(kern.getInputDim());  // resets variance to 1 via setInitParam ...
  activeDims = kern.activeDims;
  variance = kern.variance;         // ... so restore it
}
CFixedKern::~CFixedKern()
{
}
void CFixedKern::_init()
{
  nParams = 1;
  setType("fixed");
  setName("fixed");
  setStationary(false);
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
}
void CFixedKern::_checkTrainingRows(const CMatrix& X) const
{
  if(X.getRows()!=covariance.getRows())
    throw ndlexceptions::Error("Fixed kernel: covariance is " + ndlstrutil::itoa(covariance.getRows())
                               + " x " + ndlstrutil::itoa(covariance.getCols()) + " but X has "
                               + ndlstrutil::itoa(X.getRows()) + " rows. Fixed applies only to the "
                               + "training set it was built for (GPy Fixed).");
}
double CFixedKern::getVariance() const
{
  return variance;
}
void CFixedKern::setVariance(double val)
{
  variance = val;
}
void CFixedKern::setInitParam()
{
  variance = 1.0;
}
double CFixedKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  _checkTrainingRows(X);
  return variance*covariance.getVal(index, index);
}
void CFixedKern::setParam(double val, unsigned int paramNo)
{
  if(paramNo!=0)
    throw ndlexceptions::Error("CFixedKern: parameter index out of range.");
  variance = val;
}
double CFixedKern::getParam(unsigned int paramNo) const
{
  if(paramNo!=0)
    throw ndlexceptions::Error("CFixedKern: parameter index out of range.");
  return variance;
}
void CFixedKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
}
void CFixedKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CFixedKern::computeElement(const CMatrix& X1, unsigned int index1,
                                  const CMatrix& X2, unsigned int index2) const
{
  if(index1>=covariance.getRows() || index2>=covariance.getCols())
    throw ndlexceptions::Error("CFixedKern: index out of range of the stored covariance.");
  return variance*covariance.getVal(index1, index2);
}
void CFixedKern::compute(CMatrix& K, const CMatrix& X) const
{
  _checkTrainingRows(X);
  DIMENSIONMATCH(K.getRows()==covariance.getRows());
  DIMENSIONMATCH(K.getCols()==covariance.getCols());
  for(unsigned int i=0; i<covariance.getRows(); i++)
    for(unsigned int j=0; j<covariance.getCols(); j++)
      K.setVal(variance*covariance.getVal(i, j), i, j);
  K.setSymmetric(true);
}
void CFixedKern::compute(CMatrix& K, const CMatrix& X, const vector<unsigned int> indices) const
{
  _checkTrainingRows(X);
  DIMENSIONMATCH(K.getRows()==indices.size());
  DIMENSIONMATCH(K.getCols()==indices.size());
  for(unsigned int a=0; a<indices.size(); a++)
  {
    for(unsigned int b=0; b<indices.size(); b++)
    {
      if(indices[a]>=covariance.getRows() || indices[b]>=covariance.getCols())
        throw ndlexceptions::Error("CFixedKern: index out of range of the stored covariance.");
      K.setVal(variance*covariance.getVal(indices[a], indices[b]), a, b);
    }
  }
}
void CFixedKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  // GPy Fixed: cross-covariances are zero.
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  K.zeros();
}
void CFixedKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  K.zeros();
}
void CFixedKern::compute(CMatrix& K, const CMatrix& X1, const vector<unsigned int> indices1,
                         const CMatrix& X2, const vector<unsigned int> indices2) const
{
  DIMENSIONMATCH(K.getRows()==indices1.size());
  DIMENSIONMATCH(K.getCols()==indices2.size());
  K.zeros();
}
double CFixedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  if(index!=0)
    throw ndlexceptions::Error("CFixedKern: parameter index out of range.");
  return 0.0;
}
double CFixedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  if(index!=0)
    throw ndlexceptions::Error("CFixedKern: parameter index out of range.");
  _checkTrainingRows(X);
  DIMENSIONMATCH(covGrad.getRows()==covariance.getRows());
  DIMENSIONMATCH(covGrad.getCols()==covariance.getCols());
  double g = 0.0;
  for(unsigned int i=0; i<covariance.getRows(); i++)
    for(unsigned int j=0; j<covariance.getCols(); j++)
      g += covGrad.getVal(i, j)*covariance.getVal(i, j);
  return g;
}
void CFixedKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "covarianceSize", covariance.getRows());
  covariance.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CFixedKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPars = readIntFromStream(in, "numParams");
  _init();
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int n = readIntFromStream(in, "covarianceSize");
  covariance.resize(n, n);
  covariance.fromStream(in);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// Precomputed: K(x,x') = variance*C(idx(x), idx(x')), idx read from the active 1-D index column.
CPrecomputedKern::CPrecomputedKern() : CKern(), variance(1.0)
{
  _init();
  setInputDim(1);
}
CPrecomputedKern::CPrecomputedKern(unsigned int inDim, const CMatrix& K)
  : CKern(), variance(1.0), covariance(K)
{
  if(!K.isSquare())
    throw ndlexceptions::Error("Precomputed kernel covariance must be square.");
  if(inDim!=1)
    throw ndlexceptions::Error("Precomputed is defined on a 1-D index (GPy Precomputed).");
  _init();
  setInputDim(inDim);
}
CPrecomputedKern::CPrecomputedKern(const CPrecomputedKern& kern)
  : CKern(kern), variance(kern.variance), covariance(kern.covariance)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
}
CPrecomputedKern::~CPrecomputedKern()
{
}
void CPrecomputedKern::_init()
{
  nParams = 1;
  setType("precomputed");
  setName("precomputed");
  setStationary(false);
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
}
unsigned int CPrecomputedKern::_indexOf(const CMatrix& X, unsigned int row) const
{
  if(activeDims.size()!=1)
    throw ndlexceptions::Error("CPrecomputedKern: expects exactly one active dimension holding the index.");
  const unsigned int col = activeDims[0];
  if(col>=X.getCols())
    throw ndlexceptions::Error("CPrecomputedKern: index column out of range of X.");
  return indexFromDouble(X.getVal(row, col), covariance.getRows());
}
double CPrecomputedKern::getVariance() const
{
  return variance;
}
void CPrecomputedKern::setVariance(double val)
{
  variance = val;
}
void CPrecomputedKern::setInitParam()
{
  variance = 1.0;
}
double CPrecomputedKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  const unsigned int u = _indexOf(X, index);
  return variance*covariance.getVal(u, u);
}
void CPrecomputedKern::setParam(double val, unsigned int paramNo)
{
  if(paramNo!=0)
    throw ndlexceptions::Error("CPrecomputedKern: parameter index out of range.");
  variance = val;
}
double CPrecomputedKern::getParam(unsigned int paramNo) const
{
  if(paramNo!=0)
    throw ndlexceptions::Error("CPrecomputedKern: parameter index out of range.");
  return variance;
}
void CPrecomputedKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
}
void CPrecomputedKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CPrecomputedKern::computeElement(const CMatrix& X1, unsigned int index1,
                                        const CMatrix& X2, unsigned int index2) const
{
  const unsigned int u = _indexOf(X1, index1);
  const unsigned int v = _indexOf(X2, index2);
  return variance*covariance.getVal(u, v);
}
double CPrecomputedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  if(index!=0)
    throw ndlexceptions::Error("CPrecomputedKern: parameter index out of range.");
  DIMENSIONMATCH(covGrad.getRows()==X.getRows());
  DIMENSIONMATCH(covGrad.getCols()==X2.getRows());
  vector<unsigned int> u(X.getRows()), v(X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    u[i] = _indexOf(X, i);
  for(unsigned int j=0; j<X2.getRows(); j++)
    v[j] = _indexOf(X2, j);
  double g = 0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      g += covGrad.getVal(i, j)*covariance.getVal(u[i], v[j]);
  return g;
}
double CPrecomputedKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  return getGradParam(index, X, X, covGrad);
}
void CPrecomputedKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "covarianceSize", covariance.getRows());
  covariance.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CPrecomputedKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPars = readIntFromStream(in, "numParams");
  _init();
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int n = readIntFromStream(in, "covarianceSize");
  covariance.resize(n, n);
  covariance.fromStream(in);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// WhiteHeteroscedastic: one nugget variance per training point (diagonal only).
CWhiteHeteroscedasticKern::CWhiteHeteroscedasticKern() : CKern(), numData(1)
{
  _init();
  setInputDim(1);
}
CWhiteHeteroscedasticKern::CWhiteHeteroscedasticKern(unsigned int inDim, unsigned int n)
  : CKern(), numData(n)
{
  if(numData<1)
    throw ndlexceptions::Error("WhiteHeteroscedastic requires numData >= 1.");
  _init();
  setInputDim(inDim);
}
CWhiteHeteroscedasticKern::CWhiteHeteroscedasticKern(const CWhiteHeteroscedasticKern& kern)
  : CKern(kern), numData(kern.numData), variances(kern.variances)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CWhiteHeteroscedasticKern::~CWhiteHeteroscedasticKern()
{
}
void CWhiteHeteroscedasticKern::_init()
{
  nParams = numData;
  setType("whitehetero");
  setName("white_hetero");
  setStationary(false);
  variances.resize(1, numData);
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
  {
    setParamName("variance_" + ndlstrutil::itoa(i), i);
    addTransform(CTransform::defaultPositive(), i);
  }
}
double CWhiteHeteroscedasticKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int d=0; d<numData; d++)
    s += variances.getVal(d);
  return s/static_cast<double>(numData);
}
void CWhiteHeteroscedasticKern::setVariance(double val)
{
  for(unsigned int d=0; d<numData; d++)
    variances.setVal(val, d);
}
void CWhiteHeteroscedasticKern::setInitParam()
{
  variances.setVals(1.0);
}
double CWhiteHeteroscedasticKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  // GPy WhiteHeteroscedastic: the diagonal is zero unless X is the training set.
  if(X.getRows()!=numData)
    return 0.0;
  return variances.getVal(index);
}
void CWhiteHeteroscedasticKern::setParam(double val, unsigned int paramNo)
{
  if(paramNo>=nParams)
    throw ndlexceptions::Error("CWhiteHeteroscedasticKern: parameter index out of range.");
  variances.setVal(val, paramNo);
}
double CWhiteHeteroscedasticKern::getParam(unsigned int paramNo) const
{
  if(paramNo>=nParams)
    throw ndlexceptions::Error("CWhiteHeteroscedasticKern: parameter index out of range.");
  return variances.getVal(paramNo);
}
void CWhiteHeteroscedasticKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(X.getCols()==X2.getCols());
  if(!addG)
    gX.zeros();
}
void CWhiteHeteroscedasticKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    gX.zeros();
}
double CWhiteHeteroscedasticKern::computeElement(const CMatrix& X1, unsigned int index1,
                                                 const CMatrix& X2, unsigned int index2) const
{
  return 0.0;
}
double CWhiteHeteroscedasticKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  return 0.0;
}
double CWhiteHeteroscedasticKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index<nParams);
  if(X.getRows()!=numData)
    return 0.0;
  return covGrad.getVal(index, index);
}
void CWhiteHeteroscedasticKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numData", numData);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CWhiteHeteroscedasticKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  numData = readIntFromStream(in, "numData");
  if(numData<1)
    throw ndlexceptions::StreamFormatError("numData", "WhiteHeteroscedastic requires numData >= 1.");
  _init();
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// CIP-004A Phase 3: LinearFull (GPy linear.py LinearFull). K = X P X'^T with P = W W^T + diag(kappa).
// Parameter gradients: d/dkappa_j = sum_ik c_ik X_ij X'_kj and
// d/dW_jr = sum_ik c_ik (X_ij (X'W)_kr + X'_kj (XW)_ir), for cross and self covariance alike.
// ---------------------------------------------------------------------------
CLinearFullKern::CLinearFullKern() : CKern(), rank(1)
{
  _init();
  setInputDim(1);
}
CLinearFullKern::CLinearFullKern(unsigned int inDim, unsigned int r) : CKern(), rank(r)
{
  if(inDim<1)
    throw ndlexceptions::Error("LinearFull requires inputDim >= 1.");
  if(r<1)
    throw ndlexceptions::Error("LinearFull requires rank >= 1.");
  _init();
  setInputDim(inDim);
}
CLinearFullKern::CLinearFullKern(const CLinearFullKern& kern)
  : CKern(kern), rank(kern.rank)
{
  _init();
  setInputDim(kern.getInputDim());  // resets W and kappa via setInitParam ...
  activeDims = kern.activeDims;
  W = kern.W;                       // ... so restore them
  kappa = kern.kappa;
}
CLinearFullKern::~CLinearFullKern()
{
}
void CLinearFullKern::_init()
{
  setType("linfull");
  setName("LinearFull");
  setStationary(false);
}
// Sizes, names and positivity transforms for the current inputDim and rank. Values are not touched.
void CLinearFullKern::_initParams()
{
  const unsigned int d = getInputDim();
  if(d<1)
    throw ndlexceptions::Error("LinearFull requires inputDim >= 1.");
  if(W.getRows()!=d || W.getCols()!=rank)
    W.resize(d, rank);
  if(kappa.getRows()!=1 || kappa.getCols()!=d)
    kappa.resize(1, d);
  nParams = d*rank + d;
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
  {
    if(i<d*rank)
      setParamName("W", i);
    else
    {
      setParamName("kappa", i);
      addTransform(CTransform::defaultPositive(), i);
    }
  }
}
double CLinearFullKern::getVariance() const
{
  const CMatrix P = _P();
  double s = 0.0;
  for(unsigned int j=0; j<getInputDim(); j++)
    s += P.getVal(j, j);
  return s;
}
void CLinearFullKern::setVariance(double /*val*/)
{
  throw ndlexceptions::Error("LinearFull has no single variance; set W and kappa instead.");
}
void CLinearFullKern::setInitParam()
{
  _initParams();
  for(unsigned int i=0; i<W.getRows(); i++)
    for(unsigned int m=0; m<W.getCols(); m++)
      W.setVal(1.0, i, m);
  for(unsigned int j=0; j<kappa.getCols(); j++)
    kappa.setVal(1.0, 0, j);
}
void CLinearFullKern::setW(const CMatrix& newW)
{
  DIMENSIONMATCH(newW.getRows()==getInputDim());
  DIMENSIONMATCH(newW.getCols()==rank);
  W = newW;
}
void CLinearFullKern::setKappa(const CMatrix& newKappa)
{
  DIMENSIONMATCH(newKappa.getRows()==1);
  DIMENSIONMATCH(newKappa.getCols()==getInputDim());
  kappa = newKappa;
}
CMatrix CLinearFullKern::_P() const
{
  const unsigned int d = getInputDim();
  CMatrix P(d, d);
  for(unsigned int i=0; i<d; i++)
    for(unsigned int j=0; j<d; j++)
    {
      double s = (i==j) ? kappa.getVal(0, i) : 0.0;
      for(unsigned int m=0; m<rank; m++)
        s += W.getVal(i, m)*W.getVal(j, m);
      P.setVal(s, i, j);
    }
  return P;
}
double CLinearFullKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CLinearFullKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int d = getInputDim();
  if(paramNo<d*rank)
    W.setVal(val, paramNo/rank, paramNo%rank);
  else
    kappa.setVal(val, 0, paramNo-d*rank);
}
double CLinearFullKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int d = getInputDim();
  if(paramNo<d*rank)
    return W.getVal(paramNo/rank, paramNo%rank);
  return kappa.getVal(0, paramNo-d*rank);
}
// Active columns of X (full input width) in the kernel's own order. Other kernels in this file read
// X through activeDims; LinearFull does the same so that it works on sub-spaces (e.g. ICM slices).
CMatrix CLinearFullKern::_gather(const CMatrix& X) const
{
  const unsigned int d = getInputDim();
  for(unsigned int a=0; a<d; a++)
    if(activeDims[a] >= X.getCols())
      throw ndlexceptions::Error("LinearFull: active dimension exceeds the number of input columns.");
  CMatrix Y(X.getRows(), d);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int a=0; a<d; a++)
      Y.setVal(X.getVal(i, activeDims[a]), i, a);
  return Y;
}
void CLinearFullKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  // d K(X[row], X2[k]) / d X[row] = P X2[k]^T, one row per X2 point; scattered to the active columns.
  const unsigned int d = getInputDim();
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  const CMatrix P = _P();
  const CMatrix X2a = _gather(X2);
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  for(unsigned int k=0; k<X2.getRows(); k++)
    for(unsigned int j=0; j<d; j++)
    {
      double val = 0.0;
      for(unsigned int b=0; b<d; b++)
        val += P.getVal(j, b)*X2a.getVal(k, b);
      gX.addVal(val, k, activeDims[j]);
    }
}
void CLinearFullKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  // d K(x_i, x_i) / d x_i = 2 P x_i, scattered to the active columns.
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  const CMatrix P = _P();
  const CMatrix Xa = _gather(X);
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<d; j++)
    {
      double val = 0.0;
      for(unsigned int b=0; b<d; b++)
        val += 2.0*P.getVal(j, b)*Xa.getVal(i, b);
      gX.addVal(val, i, activeDims[j]);
    }
}
double CLinearFullKern::computeElement(const CMatrix& X1, unsigned int index1,
                                       const CMatrix& X2, unsigned int index2) const
{
  const unsigned int d = getInputDim();
  const CMatrix P = _P();
  double s = 0.0;
  for(unsigned int a=0; a<d; a++)
  {
    double pa = 0.0;
    for(unsigned int b=0; b<d; b++)
      pa += P.getVal(a, b)*X2.getVal(index2, activeDims[b]);
    s += X1.getVal(index1, activeDims[a])*pa;
  }
  return s;
}
void CLinearFullKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  const CMatrix Xa = _gather(X);
  const CMatrix X2a = _gather(X2);
  CMatrix XP(Xa.getRows(), d);
  XP.gemm(Xa, _P(), 1.0, 0.0, "n", "n");
  K.gemm(XP, X2a, 1.0, 0.0, "n", "t");
}
void CLinearFullKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CLinearFullKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  // K(i, 0) = k(X[i], X2[row]).
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  const unsigned int d = getInputDim();
  const CMatrix P = _P();
  const CMatrix Xa = _gather(X);
  const CMatrix X2a = _gather(X2);
  vector<double> pv(d, 0.0);
  for(unsigned int a=0; a<d; a++)
    for(unsigned int b=0; b<d; b++)
      pv[a] += P.getVal(a, b)*X2a.getVal(row, b);
  for(unsigned int i=0; i<Xa.getRows(); i++)
  {
    double s = 0.0;
    for(unsigned int a=0; a<d; a++)
      s += Xa.getVal(i, a)*pv[a];
    K.setVal(s, i, 0);
  }
}
vector<double> CLinearFullKern::_gradVector(const CMatrix& Xfull, const CMatrix& X2full, const CMatrix& cvGrd) const
{
  const unsigned int d = getInputDim();
  const CMatrix X = _gather(Xfull);
  const CMatrix X2 = _gather(X2full);
  const unsigned int n = X.getRows(), mm = X2.getRows();
  DIMENSIONMATCH(cvGrd.getRows()==n);
  DIMENSIONMATCH(cvGrd.getCols()==mm);
  // XW = X W and X2W = X2 W (row-major, rank columns).
  vector<double> XW(n*rank, 0.0), X2W(mm*rank, 0.0);
  for(unsigned int i=0; i<n; i++)
    for(unsigned int r=0; r<rank; r++)
      for(unsigned int j=0; j<d; j++)
        XW[i*rank+r] += X.getVal(i, j)*W.getVal(j, r);
  for(unsigned int k=0; k<mm; k++)
    for(unsigned int r=0; r<rank; r++)
      for(unsigned int j=0; j<d; j++)
        X2W[k*rank+r] += X2.getVal(k, j)*W.getVal(j, r);
  vector<double> g(nParams, 0.0);
  for(unsigned int i=0; i<n; i++)
    for(unsigned int k=0; k<mm; k++)
    {
      const double c = cvGrd.getVal(i, k);
      for(unsigned int j=0; j<d; j++)
      {
        const double xij = X.getVal(i, j), x2kj = X2.getVal(k, j);
        g[d*rank + j] += c*xij*x2kj;  // kappa_j
        for(unsigned int r=0; r<rank; r++)
          g[j*rank + r] += c*(xij*X2W[k*rank+r] + x2kj*XW[i*rank+r]);  // W_jr
      }
    }
  return g;
}
double CLinearFullKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  return _gradVector(X, X2, cvGrd)[index];
}
double CLinearFullKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  return _gradVector(X, X, cvGrd)[index];
}
void CLinearFullKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const vector<double> v = _gradVector(X, X2, cvGrd);
  for(unsigned int i=0; i<nParams; i++)
    g.setVal(v[i], i);
  if(regularise)
    addPriorGrad(g);
}
void CLinearFullKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CLinearFullKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "rank", rank);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CLinearFullKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  rank = readIntFromStream(in, "rank");
  if(rank<1)
    throw ndlexceptions::StreamFormatError("rank", "LinearFull requires rank >= 1.");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 3b: Spline (GPy spline.py). K = v^2 f(x, x') with u = x + 8, w = x' + 8, d = x - x',
//   f = 1 + (1 + c) u w / 16 + (c/3) (|d|^3 - (u^3 + w^3)) / 4096.
// Derivatives (K = v^2 f):
//   dK/dv = 2 v f,   dK/dc = v^2 [u w / 16 + (|d|^3 - (u^3 + w^3)) / (3 * 4096)],
//   dK/dx = v^2 [(1 + c) w / 16 + c d |d| / 4096 - c u^2 / 4096] (first argument),
//   d K(x, x) / dx = 2 v^2 [(1 + c) u / 16 - c u^2 / 4096].
// ---------------------------------------------------------------------------
CSplineKern::CSplineKern() : CKern(), v(1.0), c(1.0)
{
  _init();
  setInputDim(1);
}
CSplineKern::CSplineKern(unsigned int inDim) : CKern(), v(1.0), c(1.0)
{
  if(inDim!=1)
    throw ndlexceptions::Error("Spline requires inputDim == 1 (GPy's Spline formula is one-dimensional).");
  _init();
  setInputDim(1);
}
CSplineKern::CSplineKern(const CSplineKern& kern)
  : CKern(kern), v(kern.v), c(kern.c)
{
  _init();
  setInputDim(kern.getInputDim());  // resets v and c via setInitParam ...
  activeDims = kern.activeDims;
  v = kern.v;                       // ... so restore them
  c = kern.c;
}
CSplineKern::~CSplineKern()
{
}
void CSplineKern::_init()
{
  setType("spline");
  setName("Spline");
  setStationary(false);
}
void CSplineKern::_initParams()
{
  if(getInputDim()!=1)
    throw ndlexceptions::Error("Spline requires inputDim == 1.");
  nParams = 2;
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("c", 1);
}
void CSplineKern::setInitParam()
{
  _initParams();
  v = 1.0;
  c = 1.0;
}
void CSplineKern::setScale(double newV)
{
  v = newV;
}
double CSplineKern::getVariance() const
{
  return v*v;
}
void CSplineKern::setVariance(double val)
{
  if(val<0.0)
    throw ndlexceptions::Error("Spline variance must be non-negative.");
  v = std::sqrt(val);
}
void CSplineKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo==0)
    v = val;
  else
    c = val;
}
double CSplineKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return (paramNo==0) ? v : c;
}
double CSplineKern::_x(const CMatrix& X, unsigned int row) const
{
  if(activeDims[0] >= X.getCols())
    throw ndlexceptions::Error("Spline: active dimension exceeds the number of input columns.");
  return X.getVal(row, activeDims[0]);
}
double CSplineKern::_f(double a, double b) const
{
  const double u = a + 8.0, w = b + 8.0, dist = std::fabs(a - b);
  const double cubic = (dist*dist*dist - (u*u*u + w*w*w))/4096.0;
  return 1.0 + (1.0 + c)*u*w/16.0 + c*cubic/3.0;
}
double CSplineKern::computeElement(const CMatrix& X1, unsigned int index1,
                                   const CMatrix& X2, unsigned int index2) const
{
  return v*v*_f(_x(X1, index1), _x(X2, index2));
}
double CSplineKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CSplineKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int k=0; k<X2.getRows(); k++)
      K.setVal(computeElement(X, i, X2, k), i, k);
}
void CSplineKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CSplineKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  // K(i, 0) = k(X[i], X2[row]).
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CSplineKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  // d K(X[row], X2[k]) / d X[row], scattered to the active column.
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int col=0; col<gX.getCols(); col++)
        gX.setVal(0.0, k, col);
  const double a = _x(X, row);
  const double u = a + 8.0;
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    const double b = _x(X2, k);
    const double w = b + 8.0, dist = a - b;
    const double val = v*v*((1.0 + c)*w/16.0 + c*dist*std::fabs(dist)/4096.0 - c*u*u/4096.0);
    gX.addVal(val, k, activeDims[0]);
  }
}
void CSplineKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  // d K(x_i, x_i) / d x_i = 2 v^2 [(1 + c) u / 16 - c u^2 / 4096], scattered to the active column.
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int col=0; col<gX.getCols(); col++)
        gX.setVal(0.0, i, col);
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    const double u = _x(X, i) + 8.0;
    const double val = 2.0*v*v*((1.0 + c)*u/16.0 - c*u*u/4096.0);
    gX.addVal(val, i, activeDims[0]);
  }
}
vector<double> CSplineKern::_gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  const unsigned int n = X.getRows(), mm = X2.getRows();
  DIMENSIONMATCH(cvGrd.getRows()==n);
  DIMENSIONMATCH(cvGrd.getCols()==mm);
  double gv = 0.0, gc = 0.0;
  for(unsigned int i=0; i<n; i++)
    for(unsigned int k=0; k<mm; k++)
    {
      const double cv = cvGrd.getVal(i, k);
      const double a = _x(X, i), b = _x(X2, k);
      const double u = a + 8.0, w = b + 8.0, dist = std::fabs(a - b);
      const double cubic = (dist*dist*dist - (u*u*u + w*w*w))/4096.0;
      gv += cv*2.0*v*_f(a, b);
      gc += cv*v*v*(u*w/16.0 + cubic/3.0);
    }
  return vector<double>{gv, gc};
}
double CSplineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  return _gradVector(X, X2, cvGrd)[index];
}
double CSplineKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  return _gradVector(X, X, cvGrd)[index];
}
void CSplineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const vector<double> gv = _gradVector(X, X2, cvGrd);
  for(unsigned int i=0; i<nParams; i++)
    g.setVal(gv[i], i);
  if(regularise)
    addPriorGrad(g);
}
void CSplineKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CSplineKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CSplineKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  if(d!=1)
    throw ndlexceptions::StreamFormatError("inputDim", "Spline requires inputDim == 1.");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 3c: TruncLinear (GPy trunclinear.py).
//   K = sum_q v_q max(0, (x_q - d_q)(x'_q - d_q)).
// Gradients: dK/dv_q = max(0, p_q) (summed over q when ARD is off), and dK/dd_q = v_q (2 d_q - x_q - x'_q)
// where p_q > 0, with p_q = (x_q - d_q)(x'_q - d_q). Input gradient: dK/dx_q = v_q (x'_q - d_q) where p_q > 0.
// ---------------------------------------------------------------------------
namespace {
// Active-dimension check shared by the Phase 3c/3d kernels.
void requireActiveColumns(const CMatrix& X, const vector<unsigned int>& activeDims, const char* who)
{
  for(unsigned int a = 0; a < activeDims.size(); a++)
    if(activeDims[a] >= X.getCols())
      throw ndlexceptions::Error(string(who) + ": active dimension exceeds the number of input columns.");
}
}

CTruncLinearKern::CTruncLinearKern() : CKern(), ard(false)
{
  _init();
  setInputDim(1);
}
CTruncLinearKern::CTruncLinearKern(unsigned int inDim, bool useARD) : CKern(), ard(useARD)
{
  if(inDim<1)
    throw ndlexceptions::Error("TruncLinear requires inputDim >= 1.");
  _init();
  setInputDim(inDim);
}
CTruncLinearKern::CTruncLinearKern(const CTruncLinearKern& kern)
  : CKern(kern), ard(kern.ard)
{
  _init();
  setInputDim(kern.getInputDim());  // resets variances and delta via setInitParam ...
  activeDims = kern.activeDims;
  variances = kern.variances;       // ... so restore them
  delta = kern.delta;
}
CTruncLinearKern::~CTruncLinearKern()
{
}
void CTruncLinearKern::_init()
{
  setType("trunclinear");
  setName("TruncLinear");
  setStationary(false);
}
void CTruncLinearKern::_initParams()
{
  if(getInputDim()<1)
    throw ndlexceptions::Error("TruncLinear requires inputDim >= 1.");
  const unsigned int nv = _nVar();
  nParams = 2*nv;
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nv; i++)
  {
    setParamName("variances", i);
    addTransform(CTransform::defaultPositive(), i);
  }
  for(unsigned int i=0; i<nv; i++)
    setParamName("delta", nv+i);
}
void CTruncLinearKern::setInitParam()
{
  _initParams();
  variances.assign(_nVar(), 1.0);
  delta.assign(_nVar(), 0.0);
}
void CTruncLinearKern::setVariances(const vector<double>& newVariances)
{
  if(newVariances.size()!=_nVar())
    throw ndlexceptions::Error("TruncLinear variances must have one entry per input dimension when ARD is on, otherwise one entry.");
  variances = newVariances;
}
void CTruncLinearKern::setDelta(const vector<double>& newDelta)
{
  if(newDelta.size()!=_nVar())
    throw ndlexceptions::Error("TruncLinear delta must have one entry per input dimension when ARD is on, otherwise one entry.");
  delta = newDelta;
}
double CTruncLinearKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int q=0; q<variances.size(); q++)
    s += variances[q];
  return s/static_cast<double>(variances.size());
}
void CTruncLinearKern::setVariance(double val)
{
  for(unsigned int q=0; q<variances.size(); q++)
    variances[q] = val;
}
void CTruncLinearKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int nv = _nVar();
  if(paramNo<nv)
    variances[paramNo] = val;
  else
    delta[paramNo-nv] = val;
}
double CTruncLinearKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int nv = _nVar();
  return (paramNo<nv) ? variances[paramNo] : delta[paramNo-nv];
}
double CTruncLinearKern::computeElement(const CMatrix& X1, unsigned int index1,
                                        const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "TruncLinear");
  requireActiveColumns(X2, activeDims, "TruncLinear");
  double s = 0.0;
  for(unsigned int q=0; q<getInputDim(); q++)
  {
    const double p = (X1.getVal(index1, activeDims[q]) - _del(q))*(X2.getVal(index2, activeDims[q]) - _del(q));
    if(p>0.0)
      s += _var(q)*p;
  }
  return s;
}
double CTruncLinearKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CTruncLinearKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int k=0; k<X2.getRows(); k++)
      K.setVal(computeElement(X, i, X2, k), i, k);
}
void CTruncLinearKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CTruncLinearKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  // K(i, 0) = k(X[i], X2[row]).
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CTruncLinearKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "TruncLinear");
  requireActiveColumns(X2, activeDims, "TruncLinear");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  for(unsigned int k=0; k<X2.getRows(); k++)
    for(unsigned int q=0; q<getInputDim(); q++)
    {
      const double b = X2.getVal(k, activeDims[q]) - _del(q);
      const double a = X.getVal(row, activeDims[q]) - _del(q);
      if(a*b>0.0)
        gX.addVal(_var(q)*b, k, activeDims[q]);
    }
}
void CTruncLinearKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  requireActiveColumns(X, activeDims, "TruncLinear");
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int q=0; q<getInputDim(); q++)
    {
      const double t = X.getVal(i, activeDims[q]) - _del(q);
      if(t*t>0.0)
        gX.addVal(2.0*_var(q)*t, i, activeDims[q]);
    }
}
vector<double> CTruncLinearKern::_gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  const unsigned int n = X.getRows(), mm = X2.getRows(), nv = _nVar();
  DIMENSIONMATCH(cvGrd.getRows()==n);
  DIMENSIONMATCH(cvGrd.getCols()==mm);
  requireActiveColumns(X, activeDims, "TruncLinear");
  requireActiveColumns(X2, activeDims, "TruncLinear");
  vector<double> g(2*nv, 0.0);
  for(unsigned int i=0; i<n; i++)
    for(unsigned int k=0; k<mm; k++)
    {
      const double c = cvGrd.getVal(i, k);
      for(unsigned int q=0; q<getInputDim(); q++)
      {
        const double a = X.getVal(i, activeDims[q]), b = X2.getVal(k, activeDims[q]);
        const double p = (a - _del(q))*(b - _del(q));
        if(p>0.0)
        {
          const unsigned int idx = ard ? q : 0;
          g[idx] += c*p;                                                       // variances
          g[nv + idx] += c*_var(q)*(2.0*_del(q) - a - b);                      // delta
        }
      }
    }
  return g;
}
double CTruncLinearKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  return _gradVector(X, X2, cvGrd)[index];
}
double CTruncLinearKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  return _gradVector(X, X, cvGrd)[index];
}
void CTruncLinearKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const vector<double> gv = _gradVector(X, X2, cvGrd);
  for(unsigned int i=0; i<nParams; i++)
    g.setVal(gv[i], i);
  if(regularise)
    addPriorGrad(g);
}
void CTruncLinearKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CTruncLinearKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "ARD", ard ? 1u : 0u);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CTruncLinearKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  ard = readIntFromStream(in, "ARD") != 0;
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 3c: TruncLinear_inf (GPy trunclinear.py), with the interval [l, u] fixed.
//   g(a, b) = |a - b|^3 / 6 + a b (u - l) - (a + b)(u^2 - l^2) / 2 + (u^3 - l^3) / 3,   K = sum_q v_q g(x_q, x'_q).
//   dg/da = (a - b)|a - b| / 2 + b (u - l) - (u^2 - l^2) / 2.
// ---------------------------------------------------------------------------
CTruncLinearInfKern::CTruncLinearInfKern() : CKern(), ard(false), lower(0.0), upper(1.0)
{
  _init();
  setInputDim(1);
}
CTruncLinearInfKern::CTruncLinearInfKern(unsigned int inDim, double lo, double hi, bool useARD)
  : CKern(), ard(useARD), lower(lo), upper(hi)
{
  if(inDim<1)
    throw ndlexceptions::Error("TruncLinear_inf requires inputDim >= 1.");
  if(!(hi>lo))
    throw ndlexceptions::Error("TruncLinear_inf requires upper > lower.");
  _init();
  setInputDim(inDim);
}
CTruncLinearInfKern::CTruncLinearInfKern(const CTruncLinearInfKern& kern)
  : CKern(kern), ard(kern.ard), lower(kern.lower), upper(kern.upper)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CTruncLinearInfKern::~CTruncLinearInfKern()
{
}
void CTruncLinearInfKern::_init()
{
  setType("trunclinearinf");
  setName("TruncLinear_inf");
  setStationary(false);
}
void CTruncLinearInfKern::_initParams()
{
  if(getInputDim()<1)
    throw ndlexceptions::Error("TruncLinear_inf requires inputDim >= 1.");
  const unsigned int nv = _nVar();
  nParams = nv;
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nv; i++)
  {
    setParamName("variances", i);
    addTransform(CTransform::defaultPositive(), i);
  }
}
void CTruncLinearInfKern::setInitParam()
{
  _initParams();
  variances.assign(_nVar(), 1.0);
}
void CTruncLinearInfKern::setVariances(const vector<double>& newVariances)
{
  if(newVariances.size()!=_nVar())
    throw ndlexceptions::Error("TruncLinear_inf variances must have one entry per input dimension when ARD is on, otherwise one entry.");
  variances = newVariances;
}
double CTruncLinearInfKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int q=0; q<variances.size(); q++)
    s += variances[q];
  return s/static_cast<double>(variances.size());
}
void CTruncLinearInfKern::setVariance(double val)
{
  for(unsigned int q=0; q<variances.size(); q++)
    variances[q] = val;
}
void CTruncLinearInfKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  variances[paramNo] = val;
}
double CTruncLinearInfKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return variances[paramNo];
}
double CTruncLinearInfKern::_g(double a, double b) const
{
  const double L = upper - lower;
  const double M = upper*upper - lower*lower;
  const double N = upper*upper*upper - lower*lower*lower;
  const double d = a - b;
  return std::fabs(d)*d*d/6.0 + a*b*L - (a + b)*M/2.0 + N/3.0;
}
double CTruncLinearInfKern::_dgda(double a, double b) const
{
  const double L = upper - lower;
  const double M = upper*upper - lower*lower;
  const double d = a - b;
  return d*std::fabs(d)/2.0 + b*L - M/2.0;
}
double CTruncLinearInfKern::computeElement(const CMatrix& X1, unsigned int index1,
                                           const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "TruncLinear_inf");
  requireActiveColumns(X2, activeDims, "TruncLinear_inf");
  double s = 0.0;
  for(unsigned int q=0; q<getInputDim(); q++)
    s += _var(q)*_g(X1.getVal(index1, activeDims[q]), X2.getVal(index2, activeDims[q]));
  return s;
}
double CTruncLinearInfKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CTruncLinearInfKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int k=0; k<X2.getRows(); k++)
      K.setVal(computeElement(X, i, X2, k), i, k);
}
void CTruncLinearInfKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CTruncLinearInfKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CTruncLinearInfKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "TruncLinear_inf");
  requireActiveColumns(X2, activeDims, "TruncLinear_inf");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  for(unsigned int k=0; k<X2.getRows(); k++)
    for(unsigned int q=0; q<getInputDim(); q++)
      gX.addVal(_var(q)*_dgda(X.getVal(row, activeDims[q]), X2.getVal(k, activeDims[q])), k, activeDims[q]);
}
void CTruncLinearInfKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  requireActiveColumns(X, activeDims, "TruncLinear_inf");
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int q=0; q<getInputDim(); q++)
    {
      const double x = X.getVal(i, activeDims[q]);
      gX.addVal(2.0*_var(q)*_dgda(x, x), i, activeDims[q]);
    }
}
vector<double> CTruncLinearInfKern::_gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  const unsigned int n = X.getRows(), mm = X2.getRows(), nv = _nVar();
  DIMENSIONMATCH(cvGrd.getRows()==n);
  DIMENSIONMATCH(cvGrd.getCols()==mm);
  requireActiveColumns(X, activeDims, "TruncLinear_inf");
  requireActiveColumns(X2, activeDims, "TruncLinear_inf");
  vector<double> g(nv, 0.0);
  for(unsigned int i=0; i<n; i++)
    for(unsigned int k=0; k<mm; k++)
    {
      const double c = cvGrd.getVal(i, k);
      for(unsigned int q=0; q<getInputDim(); q++)
        g[ard ? q : 0] += c*_g(X.getVal(i, activeDims[q]), X2.getVal(k, activeDims[q]));
    }
  return g;
}
double CTruncLinearInfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  return _gradVector(X, X2, cvGrd)[index];
}
double CTruncLinearInfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  return _gradVector(X, X, cvGrd)[index];
}
void CTruncLinearInfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const vector<double> gv = _gradVector(X, X2, cvGrd);
  for(unsigned int i=0; i<nParams; i++)
    g.setVal(gv[i], i);
  if(regularise)
    addPriorGrad(g);
}
void CTruncLinearInfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CTruncLinearInfKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "ARD", ard ? 1u : 0u);
  writeToStream(out, "lower", lower);
  writeToStream(out, "upper", upper);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CTruncLinearInfKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  ard = readIntFromStream(in, "ARD") != 0;
  lower = readDoubleFromStream(in, "lower");
  upper = readDoubleFromStream(in, "upper");
  if(!(upper>lower))
    throw ndlexceptions::StreamFormatError("upper", "TruncLinear_inf requires upper > lower.");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 3d: the GPy BasisFuncKernel family (basis_funcs.py).
//   K(x, x') = sum_q v_q phi_q(x) phi_q(x'),  one input dimension.
// Gradients: dK/dv_q = phi_q(x) phi_q(x') (summed over q when ARD is off); for a shape parameter theta_p,
//   dK/dtheta_p = sum_q v_q [dphi_q(x)/dtheta_p phi_q(x') + phi_q(x) dphi_q(x')/dtheta_p].
// Input gradient: dK/dx = sum_q v_q dphi_q(x)/dx phi_q(x').
// ---------------------------------------------------------------------------
CBasisFuncKern::CBasisFuncKern(unsigned int numBasis, bool useARD)
  : CKern(), nBasis(numBasis), ard(useARD)
{
}
CBasisFuncKern::CBasisFuncKern(const CBasisFuncKern& kern)
  : CKern(kern), nBasis(kern.nBasis), ard(kern.ard), variances(kern.variances)
{
}
CBasisFuncKern::~CBasisFuncKern()
{
}
double CBasisFuncKern::getShapeParam(unsigned int) const
{
  throw ndlexceptions::Error("BasisFuncKern: this basis has no shape parameters.");
}
void CBasisFuncKern::setShapeParam(double, unsigned int)
{
  throw ndlexceptions::Error("BasisFuncKern: this basis has no shape parameters.");
}
void CBasisFuncKern::dphiShapeRow(unsigned int, double, vector<double>&) const
{
  throw ndlexceptions::Error("BasisFuncKern: this basis has no shape parameters.");
}
void CBasisFuncKern::setInitParam()
{
  if(getInputDim()!=1)
    throw ndlexceptions::Error("Basis function kernels require inputDim == 1 (GPy's BasisFuncKernel).");
  if(nBasis<1)
    throw ndlexceptions::Error("Basis function kernels need at least one basis function.");
  initShapeParams();
  const unsigned int nv = _nVar(), ns = numShapeParams();
  nParams = nv + ns;
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nv; i++)
  {
    setParamName("variance", i);
    addTransform(CTransform::defaultPositive(), i);
  }
  for(unsigned int p=0; p<ns; p++)
    setParamName(shapeParamName(p), nv+p);
  variances.assign(nv, 1.0);
}
void CBasisFuncKern::setVariances(const vector<double>& newVariances)
{
  if(newVariances.size()!=_nVar())
    throw ndlexceptions::Error("Basis function variances must have one entry per basis function when ARD is on, otherwise one entry.");
  variances = newVariances;
}
double CBasisFuncKern::getVariance() const
{
  double s = 0.0;
  for(unsigned int q=0; q<variances.size(); q++)
    s += variances[q];
  return s/static_cast<double>(variances.size());
}
void CBasisFuncKern::setVariance(double val)
{
  for(unsigned int q=0; q<variances.size(); q++)
    variances[q] = val;
}
void CBasisFuncKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int nv = _nVar();
  if(paramNo<nv)
    variances[paramNo] = val;
  else
    setShapeParam(val, paramNo-nv);
}
double CBasisFuncKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  const unsigned int nv = _nVar();
  return (paramNo<nv) ? variances[paramNo] : getShapeParam(paramNo-nv);
}
double CBasisFuncKern::_x(const CMatrix& X, unsigned int row) const
{
  requireActiveColumns(X, activeDims, "BasisFuncKern");
  return X.getVal(row, activeDims[0]);
}
void CBasisFuncKern::_phiMatrix(const CMatrix& X, vector<double>& F) const
{
  const unsigned int n = X.getRows();
  F.assign(static_cast<size_t>(n)*nBasis, 0.0);
  vector<double> row;
  for(unsigned int i=0; i<n; i++)
  {
    phiRow(_x(X, i), row);
    for(unsigned int q=0; q<nBasis; q++)
      F[static_cast<size_t>(i)*nBasis+q] = row[q];
  }
}
void CBasisFuncKern::_dphiMatrix(const CMatrix& X, vector<double>& F) const
{
  const unsigned int n = X.getRows();
  F.assign(static_cast<size_t>(n)*nBasis, 0.0);
  vector<double> row;
  for(unsigned int i=0; i<n; i++)
  {
    dphiRow(_x(X, i), row);
    for(unsigned int q=0; q<nBasis; q++)
      F[static_cast<size_t>(i)*nBasis+q] = row[q];
  }
}
void CBasisFuncKern::_dphiShapeMatrix(unsigned int p, const CMatrix& X, vector<double>& F) const
{
  const unsigned int n = X.getRows();
  F.assign(static_cast<size_t>(n)*nBasis, 0.0);
  vector<double> row;
  for(unsigned int i=0; i<n; i++)
  {
    dphiShapeRow(p, _x(X, i), row);
    for(unsigned int q=0; q<nBasis; q++)
      F[static_cast<size_t>(i)*nBasis+q] = row[q];
  }
}
double CBasisFuncKern::computeElement(const CMatrix& X1, unsigned int index1,
                                      const CMatrix& X2, unsigned int index2) const
{
  vector<double> p1, p2;
  phiRow(_x(X1, index1), p1);
  phiRow(_x(X2, index2), p2);
  double s = 0.0;
  for(unsigned int q=0; q<nBasis; q++)
    s += variances[ard ? q : 0]*p1[q]*p2[q];
  return s;
}
double CBasisFuncKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CBasisFuncKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  vector<double> F1, F2;
  _phiMatrix(X, F1);
  _phiMatrix(X2, F2);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int k=0; k<X2.getRows(); k++)
    {
      double s = 0.0;
      for(unsigned int q=0; q<nBasis; q++)
        s += variances[ard ? q : 0]*F1[static_cast<size_t>(i)*nBasis+q]*F2[static_cast<size_t>(k)*nBasis+q];
      K.setVal(s, i, k);
    }
}
void CBasisFuncKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CBasisFuncKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CBasisFuncKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  vector<double> dphi, phi2;
  dphiRow(_x(X, row), dphi);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    phiRow(_x(X2, k), phi2);
    double s = 0.0;
    for(unsigned int q=0; q<nBasis; q++)
      s += variances[ard ? q : 0]*dphi[q]*phi2[q];
    gX.addVal(s, k, activeDims[0]);
  }
}
void CBasisFuncKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
  vector<double> phi, dphi;
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    const double x = _x(X, i);
    phiRow(x, phi);
    dphiRow(x, dphi);
    double s = 0.0;
    for(unsigned int q=0; q<nBasis; q++)
      s += 2.0*variances[ard ? q : 0]*phi[q]*dphi[q];
    gX.addVal(s, i, activeDims[0]);
  }
}
vector<double> CBasisFuncKern::_gradVector(const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  const unsigned int n = X.getRows(), mm = X2.getRows(), q_ = nBasis;
  const unsigned int nv = _nVar(), ns = numShapeParams();
  DIMENSIONMATCH(cvGrd.getRows()==n);
  DIMENSIONMATCH(cvGrd.getCols()==mm);
  vector<double> F1, F2;
  _phiMatrix(X, F1);
  _phiMatrix(X2, F2);
  vector<vector<double>> S1(ns), S2(ns);
  for(unsigned int p=0; p<ns; p++)
  {
    _dphiShapeMatrix(p, X, S1[p]);
    _dphiShapeMatrix(p, X2, S2[p]);
  }
  vector<double> g(nv + ns, 0.0);
  for(unsigned int i=0; i<n; i++)
    for(unsigned int k=0; k<mm; k++)
    {
      const double c = cvGrd.getVal(i, k);
      for(unsigned int q=0; q<q_; q++)
      {
        const double f1 = F1[static_cast<size_t>(i)*q_+q], f2 = F2[static_cast<size_t>(k)*q_+q];
        const double v = variances[ard ? q : 0];
        g[ard ? q : 0] += c*f1*f2;
        for(unsigned int p=0; p<ns; p++)
          g[nv+p] += c*v*(S1[p][static_cast<size_t>(i)*q_+q]*f2 + f1*S2[p][static_cast<size_t>(k)*q_+q]);
      }
    }
  return g;
}
double CBasisFuncKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  return _gradVector(X, X2, cvGrd)[index];
}
double CBasisFuncKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  return _gradVector(X, X, cvGrd)[index];
}
void CBasisFuncKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const vector<double> gv = _gradVector(X, X2, cvGrd);
  for(unsigned int i=0; i<nParams; i++)
    g.setVal(gv[i], i);
  if(regularise)
    addPriorGrad(g);
}
void CBasisFuncKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CBasisFuncKern::_writeVec(ostream& out, const string& name, const vector<double>& v)
{
  writeToStream(out, name+"Size", static_cast<unsigned int>(v.size()));
  CMatrix M(1, static_cast<unsigned int>(v.size()));
  for(unsigned int j=0; j<v.size(); j++)
    M.setVal(v[j], 0, j);
  M.toStream(out);
}
vector<double> CBasisFuncKern::_readVec(istream& in, const string& name)
{
  const int n = readIntFromStream(in, name+"Size");
  if(n<1)
    throw ndlexceptions::StreamFormatError(name, "Basis function structure needs at least one entry.");
  CMatrix M(1, static_cast<unsigned int>(n));
  M.fromStream(in);
  vector<double> v(static_cast<size_t>(n));
  for(int j=0; j<n; j++)
    v[static_cast<size_t>(j)] = M.getVal(0, static_cast<unsigned int>(j));
  return v;
}
void CBasisFuncKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "ARD", ard ? 1u : 0u);
  writeStructure(out);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CBasisFuncKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  ard = readIntFromStream(in, "ARD") != 0;
  readStructure(in);
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// Polynomial basis phi_i(x) = x^i, i = 0..degree.
CPolyBasisFuncKern::CPolyBasisFuncKern() : CBasisFuncKern(2, true), degree(1)
{
  _init();
  setInputDim(1);
}
CPolyBasisFuncKern::CPolyBasisFuncKern(unsigned int inDim, unsigned int deg, bool useARD)
  : CBasisFuncKern(deg+1, useARD), degree(deg)
{
  if(inDim!=1)
    throw ndlexceptions::Error("PolynomialBasisFuncKernel requires inputDim == 1.");
  _init();
  setInputDim(1);
}
CPolyBasisFuncKern::CPolyBasisFuncKern(const CPolyBasisFuncKern& kern)
  : CBasisFuncKern(kern), degree(kern.degree)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CPolyBasisFuncKern::~CPolyBasisFuncKern()
{
}
void CPolyBasisFuncKern::_init()
{
  setType("polybasis");
  setName("PolynomialBasisFuncKernel");
  setStationary(false);
}
void CPolyBasisFuncKern::phiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  double p = 1.0;
  for(unsigned int i=0; i<nBasis; i++)
  {
    out[i] = p;
    p *= x;
  }
}
void CPolyBasisFuncKern::dphiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  double p = 1.0;  // x^{i-1}
  for(unsigned int i=1; i<nBasis; i++)
  {
    out[i] = static_cast<double>(i)*p;
    p *= x;
  }
}
void CPolyBasisFuncKern::writeStructure(ostream& out) const
{
  writeToStream(out, "degree", degree);
}
void CPolyBasisFuncKern::readStructure(istream& in)
{
  const int deg = readIntFromStream(in, "degree");
  if(deg<0)
    throw ndlexceptions::StreamFormatError("degree", "PolynomialBasisFuncKernel requires degree >= 0.");
  degree = static_cast<unsigned int>(deg);
  _setNumBasis(degree+1);
}

// Linear-slope basis: phi_q(x) = min(max(x, start_q), stop_q) - (start_q + stop_q)/2.
CLinearSlopeBasisFuncKern::CLinearSlopeBasisFuncKern()
  : CBasisFuncKern(1, false), start(1, -1.0), stop(1, 1.0)
{
  _init();
  setInputDim(1);
}
CLinearSlopeBasisFuncKern::CLinearSlopeBasisFuncKern(unsigned int inDim, const vector<double>& s0,
                                                     const vector<double>& s1, bool useARD)
  : CBasisFuncKern(static_cast<unsigned int>(s0.size()), useARD), start(s0), stop(s1)
{
  if(inDim!=1)
    throw ndlexceptions::Error("LinearSlopeBasisFuncKernel requires inputDim == 1.");
  if(start.empty() || start.size()!=stop.size())
    throw ndlexceptions::Error("LinearSlopeBasisFuncKernel needs one stop per start, and at least one segment.");
  _init();
  setInputDim(1);
}
CLinearSlopeBasisFuncKern::CLinearSlopeBasisFuncKern(const CLinearSlopeBasisFuncKern& kern)
  : CBasisFuncKern(kern), start(kern.start), stop(kern.stop)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CLinearSlopeBasisFuncKern::~CLinearSlopeBasisFuncKern()
{
}
void CLinearSlopeBasisFuncKern::_init()
{
  setType("linslopebasis");
  setName("LinearSlopeBasisFuncKernel");
  setStationary(false);
}
void CLinearSlopeBasisFuncKern::_setLimits(const vector<double>& newStart, const vector<double>& newStop)
{
  start = newStart;
  stop = newStop;
  _setNumBasis(static_cast<unsigned int>(start.size()));
}
void CLinearSlopeBasisFuncKern::phiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
    out[q] = std::min(std::max(x, start[q]), stop[q]) - (start[q] + stop[q])/2.0;
}
void CLinearSlopeBasisFuncKern::dphiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
    out[q] = (start[q] < x && x < stop[q]) ? 1.0 : 0.0;
}
void CLinearSlopeBasisFuncKern::writeStructure(ostream& out) const
{
  _writeVec(out, "start", start);
  _writeVec(out, "stop", stop);
}
void CLinearSlopeBasisFuncKern::readStructure(istream& in)
{
  vector<double> s0 = _readVec(in, "start");
  vector<double> s1 = _readVec(in, "stop");
  if(s0.size()!=s1.size())
    throw ndlexceptions::StreamFormatError("stop", "LinearSlopeBasisFuncKernel needs one stop per start.");
  _setLimits(s0, s1);
}

// Domain indicator: phi_q(x) = 1 if start_q < x < stop_q, else 0; the derivative is zero.
CDomainKern::CDomainKern() : CLinearSlopeBasisFuncKern()
{
  setType("domain");
  setName("DomainKernel");
}
CDomainKern::CDomainKern(unsigned int inDim, const vector<double>& s0, const vector<double>& s1, bool useARD)
  : CLinearSlopeBasisFuncKern(inDim, s0, s1, useARD)
{
  setType("domain");
  setName("DomainKernel");
}
CDomainKern::CDomainKern(const CDomainKern& kern) : CLinearSlopeBasisFuncKern(kern)
{
  setType("domain");
  setName("DomainKernel");
}
CDomainKern::~CDomainKern()
{
}
void CDomainKern::phiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
    out[q] = (start[q] < x && x < stop[q]) ? 1.0 : 0.0;
}
void CDomainKern::dphiRow(double, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
}

// Change-point basis: phi_q(x) = -1 if changepoint_q > x, else 1; the derivative is zero.
CChangePointBasisFuncKern::CChangePointBasisFuncKern() : CBasisFuncKern(1, false), changepoint(1, 0.0)
{
  _init();
  setInputDim(1);
}
CChangePointBasisFuncKern::CChangePointBasisFuncKern(unsigned int inDim, const vector<double>& cp, bool useARD)
  : CBasisFuncKern(static_cast<unsigned int>(cp.size()), useARD), changepoint(cp)
{
  if(inDim!=1)
    throw ndlexceptions::Error("ChangePointBasisFuncKernel requires inputDim == 1.");
  if(changepoint.empty())
    throw ndlexceptions::Error("ChangePointBasisFuncKernel needs at least one changepoint.");
  _init();
  setInputDim(1);
}
CChangePointBasisFuncKern::CChangePointBasisFuncKern(const CChangePointBasisFuncKern& kern)
  : CBasisFuncKern(kern), changepoint(kern.changepoint)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
}
CChangePointBasisFuncKern::~CChangePointBasisFuncKern()
{
}
void CChangePointBasisFuncKern::_init()
{
  setType("changepointbasis");
  setName("ChangePointBasisFuncKernel");
  setStationary(false);
}
void CChangePointBasisFuncKern::phiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
    out[q] = (changepoint[q] > x) ? -1.0 : 1.0;
}
void CChangePointBasisFuncKern::dphiRow(double, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
}
void CChangePointBasisFuncKern::writeStructure(ostream& out) const
{
  _writeVec(out, "changepoint", changepoint);
}
void CChangePointBasisFuncKern::readStructure(istream& in)
{
  changepoint = _readVec(in, "changepoint");
  _setNumBasis(static_cast<unsigned int>(changepoint.size()));
}

// Logistic basis: phi_q(x) = 1 / (1 + exp(-s_q (x - c_q))). The shape parameters are the slopes s.
CLogisticBasisFuncKern::CLogisticBasisFuncKern()
  : CBasisFuncKern(1, false), centers(1, 0.0), slopes(), ardSlope(true)
{
  _init();
  setInputDim(1);
}
CLogisticBasisFuncKern::CLogisticBasisFuncKern(unsigned int inDim, const vector<double>& c, bool useARD, bool useARDslope)
  : CBasisFuncKern(static_cast<unsigned int>(c.size()), useARD), centers(c), slopes(), ardSlope(useARDslope)
{
  if(inDim!=1)
    throw ndlexceptions::Error("LogisticBasisFuncKernel requires inputDim == 1.");
  if(centers.empty())
    throw ndlexceptions::Error("LogisticBasisFuncKernel needs at least one centre.");
  if(useARD && !useARDslope)
    throw ndlexceptions::Error("LogisticBasisFuncKernel: one variance per centre needs one slope per centre (ARD_slope).");
  _init();
  setInputDim(1);
}
CLogisticBasisFuncKern::CLogisticBasisFuncKern(const CLogisticBasisFuncKern& kern)
  : CBasisFuncKern(kern), centers(kern.centers), slopes(kern.slopes), ardSlope(kern.ardSlope)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variances = kern.variances;
  slopes = kern.slopes;
}
CLogisticBasisFuncKern::~CLogisticBasisFuncKern()
{
}
void CLogisticBasisFuncKern::_init()
{
  setType("logisticbasis");
  setName("LogisticBasisFuncKernel");
  setStationary(false);
}
void CLogisticBasisFuncKern::initShapeParams()
{
  slopes.assign(ardSlope ? nBasis : 1, 1.0);
}
void CLogisticBasisFuncKern::setSlopes(const vector<double>& newSlopes)
{
  if(newSlopes.size()!=(ardSlope ? nBasis : 1u))
    throw ndlexceptions::Error("LogisticBasisFuncKernel slope must have one entry per centre when ARD_slope is on, otherwise one entry.");
  slopes = newSlopes;
}
void CLogisticBasisFuncKern::phiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
    out[q] = 1.0/(1.0 + std::exp(-_s(q)*(x - centers[q])));
}
void CLogisticBasisFuncKern::dphiRow(double x, vector<double>& out) const
{
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
  {
    const double phi = 1.0/(1.0 + std::exp(-_s(q)*(x - centers[q])));
    out[q] = _s(q)*phi*(1.0 - phi);
  }
}
void CLogisticBasisFuncKern::dphiShapeRow(unsigned int p, double x, vector<double>& out) const
{
  // Shared slope (ARD_slope off) touches every basis function; per-centre slopes touch only their own.
  out.assign(nBasis, 0.0);
  for(unsigned int q=0; q<nBasis; q++)
  {
    if(ardSlope && q!=p)
      continue;
    const double phi = 1.0/(1.0 + std::exp(-_s(q)*(x - centers[q])));
    out[q] = phi*(1.0 - phi)*(x - centers[q]);
  }
}
void CLogisticBasisFuncKern::writeStructure(ostream& out) const
{
  _writeVec(out, "centers", centers);
  writeToStream(out, "ARDslope", ardSlope ? 1u : 0u);
}
void CLogisticBasisFuncKern::readStructure(istream& in)
{
  centers = _readVec(in, "centers");
  ardSlope = readIntFromStream(in, "ARDslope") != 0;
  _setNumBasis(static_cast<unsigned int>(centers.size()));
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 4a: Symmetric kernel (GPy symmetric.py).
// K(X, X2) = k(X, X2) + s k(X, X2 A) + s k(X A, X2) + k(X A, X2 A), s = +1 (even) or -1 (odd).
// ---------------------------------------------------------------------------
CSymmetricKern::CSymmetricKern() : CKern(), baseKern(), transform(), symmetrySign(1.0)
{
  _init();
}
CSymmetricKern::CSymmetricKern(const CKern& base, const CMatrix& transformMatrix, bool odd)
  : CSymmetricKern(std::unique_ptr<CKern>(base.clone()), transformMatrix, odd)
{
}
CSymmetricKern::CSymmetricKern(std::unique_ptr<CKern> base, const CMatrix& transformMatrix, bool odd)
  : CKern(), baseKern(std::move(base)), transform(transformMatrix), symmetrySign(odd ? -1.0 : 1.0)
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric requires a non-null base kernel.");
  if(transform.getRows()<1 || transform.getRows()!=transform.getCols())
    throw ndlexceptions::Error("Symmetric requires a non-empty square transform matrix.");
  _init();
  setInputDim(transform.getRows());
  _syncFromBase();
}
CSymmetricKern::CSymmetricKern(const CSymmetricKern& kern)
  : CKern(kern),
    baseKern(kern.baseKern ? std::unique_ptr<CKern>(kern.baseKern->clone()) : nullptr),
    transform(kern.transform),
    symmetrySign(kern.symmetrySign)
{
  _init();
  if(transform.getRows()>0)
    setInputDim(transform.getRows());
  activeDims = kern.activeDims;
  if(baseKern)
    _syncFromBase();
}
CSymmetricKern::~CSymmetricKern()
{
}
void CSymmetricKern::_init()
{
  setType("symmetric");
  setName("Symmetric");
  setStationary(false);
}
void CSymmetricKern::_syncFromBase()
{
  if(!baseKern)
    return;
  nParams = baseKern->getNumParams();
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
    setParamName(baseKern->getParamName(i), i);
  for(size_t i=0; i<baseKern->getNumTransforms(); i++)
    addTransform(baseKern->getTransform(i)->clone(), baseKern->getTransformIndex(i));
}
void CSymmetricKern::setInitParam()
{
  if(baseKern)
    _syncFromBase();
}
double CSymmetricKern::getVariance() const
{
  if(!baseKern)
    return 0.0;
  return baseKern->getVariance();
}
void CSymmetricKern::setVariance(double val)
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  baseKern->setVariance(val);
}
void CSymmetricKern::setParam(double val, unsigned int paramNo)
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  BOUNDCHECK(paramNo<nParams);
  baseKern->setParam(val, paramNo);
}
const CKern& CSymmetricKern::paramOwner(unsigned int& index) const
{
  if(!baseKern)
    return *this;
  return baseKern->paramOwner(index);
}
double CSymmetricKern::getParam(unsigned int paramNo) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  BOUNDCHECK(paramNo<nParams);
  return baseKern->getParam(paramNo);
}
CMatrix CSymmetricKern::_applyTransform(const CMatrix& X) const
{
  const unsigned int d = transform.getRows();
  if(X.getCols()!=d)
    throw ndlexceptions::Error("Symmetric: input columns must match transform matrix dimension.");
  CMatrix Xsym(X.getRows(), d);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<d; j++)
    {
      double s = 0.0;
      for(unsigned int c=0; c<d; c++)
        s += X.getVal(i, c)*transform.getVal(c, j);
      Xsym.setVal(s, i, j);
    }
  return Xsym;
}
double CSymmetricKern::computeElement(const CMatrix& X1, unsigned int index1,
                                      const CMatrix& X2, unsigned int index2) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  const unsigned int d = transform.getRows();
  if(X1.getCols()!=d || X2.getCols()!=d)
    throw ndlexceptions::Error("Symmetric: input columns must match transform matrix dimension.");
  CMatrix r1(1, d), r2(1, d);
  for(unsigned int c=0; c<d; c++)
  {
    r1.setVal(X1.getVal(index1, c), 0, c);
    r2.setVal(X2.getVal(index2, c), 0, c);
  }
  const CMatrix r1s = _applyTransform(r1);
  const CMatrix r2s = _applyTransform(r2);
  return baseKern->computeElement(r1, 0, r2, 0)
       + symmetrySign*baseKern->computeElement(r1, 0, r2s, 0)
       + symmetrySign*baseKern->computeElement(r1s, 0, r2, 0)
       + baseKern->computeElement(r1s, 0, r2s, 0);
}
double CSymmetricKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  const unsigned int d = transform.getRows();
  if(X.getCols()!=d)
    throw ndlexceptions::Error("Symmetric: input columns must match transform matrix dimension.");
  CMatrix r(1, d);
  for(unsigned int c=0; c<d; c++)
    r.setVal(X.getVal(index, c), 0, c);
  const CMatrix rs = _applyTransform(r);
  return baseKern->diagComputeElement(r, 0)
       + 2.0*symmetrySign*baseKern->computeElement(r, 0, rs, 0)
       + baseKern->diagComputeElement(rs, 0);
}
void CSymmetricKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  const CMatrix Xsym = _applyTransform(X);
  const CMatrix X2sym = _applyTransform(X2);
  CMatrix K1(X.getRows(), X2.getRows()), K2(X.getRows(), X2.getRows()),
          K3(X.getRows(), X2.getRows()), K4(X.getRows(), X2.getRows());
  baseKern->compute(K1, X, X2);
  baseKern->compute(K2, X, X2sym);
  baseKern->compute(K3, Xsym, X2);
  baseKern->compute(K4, Xsym, X2sym);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      K.setVal(K1.getVal(i, j) + symmetrySign*K2.getVal(i, j) + symmetrySign*K3.getVal(i, j) + K4.getVal(i, j), i, j);
}
void CSymmetricKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CSymmetricKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CSymmetricKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  const unsigned int d = transform.getRows();
  const CMatrix Xsym = _applyTransform(X);
  const CMatrix X2sym = _applyTransform(X2);
  CMatrix g1(X2.getRows(), d), g2(X2.getRows(), d), g3(X2.getRows(), d), g4(X2.getRows(), d);
  baseKern->getGradX(g1, X, row, X2, false);
  baseKern->getGradX(g2, X, row, X2sym, false);
  baseKern->getGradX(g3, Xsym, row, X2, false);
  baseKern->getGradX(g4, Xsym, row, X2sym, false);
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<d; c++)
        gX.setVal(0.0, k, c);
  for(unsigned int k=0; k<X2.getRows(); k++)
    for(unsigned int c=0; c<d; c++)
    {
      double val = g1.getVal(k, c) + symmetrySign*g2.getVal(k, c);
      for(unsigned int j=0; j<d; j++)
        val += (symmetrySign*g3.getVal(k, j) + g4.getVal(k, j))*transform.getVal(c, j);
      gX.addVal(val, k, c);
    }
}
void CSymmetricKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  const unsigned int n = X.getRows(), d = transform.getRows();
  const CMatrix Xsym = _applyTransform(X);
  CMatrix gd1(n, d), gd4(n, d);
  baseKern->getDiagGradX(gd1, X, false);
  baseKern->getDiagGradX(gd4, Xsym, false);
  if(!addG)
    for(unsigned int i=0; i<n; i++)
      for(unsigned int c=0; c<d; c++)
        gX.setVal(0.0, i, c);
  for(unsigned int i=0; i<n; i++)
  {
    CMatrix r(1, d), rs(1, d);
    for(unsigned int c=0; c<d; c++)
    {
      r.setVal(X.getVal(i, c), 0, c);
      rs.setVal(Xsym.getVal(i, c), 0, c);
    }
    CMatrix g2(1, d), g3(1, d);
    baseKern->getGradX(g2, r, 0, rs, false);
    baseKern->getGradX(g3, rs, 0, r, false);
    for(unsigned int c=0; c<d; c++)
    {
      double val = gd1.getVal(i, c) + 2.0*symmetrySign*g2.getVal(0, c);
      for(unsigned int j=0; j<d; j++)
        val += (2.0*symmetrySign*g3.getVal(0, j) + gd4.getVal(i, j))*transform.getVal(c, j);
      gX.addVal(val, i, c);
    }
  }
}
void CSymmetricKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const CMatrix Xsym = _applyTransform(X);
  const CMatrix X2sym = _applyTransform(X2);
  CMatrix g1(1, nParams), g2(1, nParams), g3(1, nParams), g4(1, nParams);
  baseKern->getGradParams(g1, X, X2, cvGrd, false);
  baseKern->getGradParams(g2, X, X2sym, cvGrd, false);
  baseKern->getGradParams(g3, Xsym, X2, cvGrd, false);
  baseKern->getGradParams(g4, Xsym, X2sym, cvGrd, false);
  for(unsigned int p=0; p<nParams; p++)
    g.setVal(g1.getVal(p) + symmetrySign*g2.getVal(p) + symmetrySign*g3.getVal(p) + g4.getVal(p), p);
  if(regularise)
    addPriorGrad(g);
}
void CSymmetricKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CSymmetricKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CSymmetricKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  return getGradParam(index, X, X, cvGrd);
}
void CSymmetricKern::writeParamsToStream(ostream& out) const
{
  if(!baseKern)
    throw ndlexceptions::Error("Symmetric: base kernel not set.");
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "symmetrySign", symmetrySign);
  transform.toStream(out);
  writeKernToStream(*baseKern, out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CSymmetricKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  symmetrySign = readDoubleFromStream(in, "symmetrySign");
  transform.resize(d, d);
  transform.fromStream(in);
  baseKern.reset(readKernFromStream(in));
  setInputDim(d);
  _syncFromBase();
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 4b: GridRBF kernel (GPy grid_kerns.py).
// K(x, x') = variance^(1 / originalDimensions) * exp(-0.5 * sum_q ((x_q - x'_q) / l_q)^2).
// ---------------------------------------------------------------------------
CGridRbfKern::CGridRbfKern() : CKern(), originalDimensions(1), ard(false), variance(1.0)
{
  _init();
  setInputDim(1);
}
CGridRbfKern::CGridRbfKern(unsigned int inDim, unsigned int origDims, bool useARD)
  : CKern(), originalDimensions(origDims), ard(useARD), variance(1.0)
{
  if(inDim<1)
    throw ndlexceptions::Error("GridRBF requires inputDim >= 1.");
  if(origDims<1)
    throw ndlexceptions::Error("GridRBF requires originalDimensions >= 1.");
  _init();
  setInputDim(inDim);
}
CGridRbfKern::CGridRbfKern(const CGridRbfKern& kern)
  : CKern(kern), originalDimensions(kern.originalDimensions), ard(kern.ard), variance(kern.variance)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variance = kern.variance;
  lengthscales = kern.lengthscales;
}
CGridRbfKern::~CGridRbfKern()
{
}
void CGridRbfKern::_init()
{
  setType("gridrbf");
  setName("GridRBF");
  setStationary(true);
}
void CGridRbfKern::_initParams()
{
  if(getInputDim()<1)
    throw ndlexceptions::Error("GridRBF requires inputDim >= 1.");
  const unsigned int nl = _nLs();
  nParams = 1 + nl;
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  for(unsigned int i=0; i<nl; i++)
  {
    setParamName("lengthscale", 1 + i);
    addTransform(CTransform::defaultPositive(), 1 + i);
  }
}
void CGridRbfKern::setInitParam()
{
  _initParams();
  variance = 1.0;
  lengthscales.assign(_nLs(), 1.0);
}
void CGridRbfKern::setLengthscales(const vector<double>& newLs)
{
  if(newLs.size()!=_nLs())
    throw ndlexceptions::Error("GridRBF lengthscales must have one entry per input dimension when ARD is on, otherwise one entry.");
  lengthscales = newLs;
}
void CGridRbfKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo==0)
    variance = val;
  else
    lengthscales[paramNo-1] = val;
}
double CGridRbfKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return (paramNo==0) ? variance : lengthscales[paramNo-1];
}
double CGridRbfKern::computeElement(const CMatrix& X1, unsigned int index1,
                                    const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "GridRBF");
  requireActiveColumns(X2, activeDims, "GridRBF");
  double r2 = 0.0;
  for(unsigned int q=0; q<getInputDim(); q++)
  {
    const double d = (X1.getVal(index1, activeDims[q]) - X2.getVal(index2, activeDims[q])) / _ls(q);
    r2 += d*d;
  }
  return _amp() * std::exp(-0.5 * r2);
}
double CGridRbfKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  requireActiveColumns(X, activeDims, "GridRBF");
  BOUNDCHECK(index<X.getRows());
  return _amp();
}
void CGridRbfKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void CGridRbfKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CGridRbfKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CGridRbfKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "GridRBF");
  requireActiveColumns(X2, activeDims, "GridRBF");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    const double kval = computeElement(X, row, X2, k);
    for(unsigned int q=0; q<getInputDim(); q++)
    {
      const double l = _ls(q);
      const double diff = X.getVal(row, activeDims[q]) - X2.getVal(k, activeDims[q]);
      gX.addVal(-kval * diff / (l * l), k, activeDims[q]);
    }
  }
}
void CGridRbfKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
}
void CGridRbfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(cvGrd.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrd.getCols()==X2.getRows());
  requireActiveColumns(X, activeDims, "GridRBF");
  requireActiveColumns(X2, activeDims, "GridRBF");
  vector<double> gv(nParams, 0.0);
  const double invDvar = 1.0 / (static_cast<double>(originalDimensions) * variance);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      const double kval = computeElement(X, i, X2, j);
      gv[0] += c * kval * invDvar;
      for(unsigned int q=0; q<getInputDim(); q++)
      {
        const double l = _ls(q);
        const double diff = X.getVal(i, activeDims[q]) - X2.getVal(j, activeDims[q]);
        gv[1 + (ard ? q : 0)] += c * kval * (diff * diff) / (l * l * l);
      }
    }
  for(unsigned int p=0; p<nParams; p++)
    g.setVal(gv[p], p);
  if(regularise)
    addPriorGrad(g);
}
void CGridRbfKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CGridRbfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CGridRbfKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  return getGradParam(index, X, X, cvGrd);
}
void CGridRbfKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "originalDimensions", originalDimensions);
  writeToStream(out, "ARD", ard ? 1u : 0u);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CGridRbfKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  originalDimensions = readIntFromStream(in, "originalDimensions");
  if(originalDimensions<1)
    throw ndlexceptions::StreamFormatError("originalDimensions", "GridRBF requires originalDimensions >= 1.");
  ard = readIntFromStream(in, "ARD") != 0;
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 4c: SplitKern (GPy splitKern.py).
// Same branch: k(x_base, x'_base). Cross branch: k(x_base, Xp) * k(Xp, x'_base) / k(Xp, Xp).
// ---------------------------------------------------------------------------
CSplitKern::CSplitKern() : CKern(), baseKern(), Xp(), indexDim(-1)
{
  _init();
}
CSplitKern::CSplitKern(const CKern& base, const CMatrix& splitPoint, int idxDim)
  : CSplitKern(std::unique_ptr<CKern>(base.clone()), splitPoint, idxDim)
{
}
CSplitKern::CSplitKern(std::unique_ptr<CKern> base, const CMatrix& splitPoint, int idxDim)
  : CKern(), baseKern(std::move(base)), Xp(splitPoint), indexDim(idxDim)
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern requires a non-null base kernel.");
  if(Xp.getRows()!=1 || Xp.getCols()!=baseKern->getInputDim())
    throw ndlexceptions::Error("SplitKern requires Xp to have shape (1, base.inputDim).");
  _init();
  setInputDim(baseKern->getInputDim() + 1);
  _syncFromBase();
}
CSplitKern::CSplitKern(const CSplitKern& kern)
  : CKern(kern),
    baseKern(kern.baseKern ? std::unique_ptr<CKern>(kern.baseKern->clone()) : nullptr),
    Xp(kern.Xp),
    indexDim(kern.indexDim)
{
  _init();
  if(baseKern)
  {
    setInputDim(baseKern->getInputDim() + 1);
    _syncFromBase();
  }
  activeDims = kern.activeDims;
}
CSplitKern& CSplitKern::operator=(const CSplitKern& kern)
{
  if(this == &kern)
    return *this;
  baseKern.reset(kern.baseKern ? kern.baseKern->clone() : nullptr);
  Xp = kern.Xp;
  indexDim = kern.indexDim;
  _init();
  if(baseKern)
  {
    setInputDim(baseKern->getInputDim() + 1);
    _syncFromBase();
  }
  activeDims = kern.activeDims;
  return *this;
}
CSplitKern::~CSplitKern()
{
}
void CSplitKern::_init()
{
  setType("split");
  setName("SplitKern");
  setStationary(false);
}
void CSplitKern::_syncFromBase()
{
  if(!baseKern)
    return;
  nParams = baseKern->getNumParams();
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
    setParamName(baseKern->getParamName(i), i);
  for(size_t i=0; i<baseKern->getNumTransforms(); i++)
    addTransform(baseKern->getTransform(i)->clone(), baseKern->getTransformIndex(i));
}
void CSplitKern::setInitParam()
{
  if(baseKern)
    _syncFromBase();
}
double CSplitKern::getVariance() const
{
  return baseKern ? baseKern->getVariance() : 0.0;
}
void CSplitKern::setVariance(double val)
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  baseKern->setVariance(val);
}
void CSplitKern::setParam(double val, unsigned int paramNo)
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  BOUNDCHECK(paramNo<nParams);
  baseKern->setParam(val, paramNo);
}
const CKern& CSplitKern::paramOwner(unsigned int& index) const
{
  if(!baseKern)
    return *this;
  return baseKern->paramOwner(index);
}
double CSplitKern::getParam(unsigned int paramNo) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  BOUNDCHECK(paramNo<nParams);
  return baseKern->getParam(paramNo);
}
unsigned int CSplitKern::_resolveCol(const CMatrix& X) const
{
  const int ncols = static_cast<int>(X.getCols());
  const int col = (indexDim < 0) ? (ncols + indexDim) : indexDim;
  if(col < 0 || col >= ncols)
    throw ndlexceptions::Error("SplitKern: index_dim out of range for input matrix.");
  if(static_cast<unsigned int>(ncols - 1) != baseKern->getInputDim())
    throw ndlexceptions::Error("SplitKern: input columns minus index_dim must match base kernel inputDim.");
  return static_cast<unsigned int>(col);
}
CMatrix CSplitKern::_stripIndex(const CMatrix& X, unsigned int col) const
{
  const unsigned int n = X.getRows(), d = X.getCols() - 1;
  CMatrix Xb(n, d);
  for(unsigned int i=0; i<n; i++)
  {
    unsigned int dst = 0;
    for(unsigned int c=0; c<X.getCols(); c++)
      if(c != col)
        Xb.setVal(X.getVal(i, c), i, dst++);
  }
  return Xb;
}
double CSplitKern::computeElement(const CMatrix& X1, unsigned int index1,
                                  const CMatrix& X2, unsigned int index2) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  const unsigned int col1 = _resolveCol(X1), col2 = _resolveCol(X2);
  const long b1 = std::lround(X1.getVal(index1, col1));
  const long b2 = std::lround(X2.getVal(index2, col2));
  const unsigned int d = baseKern->getInputDim();
  CMatrix r1(1, d), r2(1, d);
  unsigned int dst = 0;
  for(unsigned int c=0; c<X1.getCols(); c++)
    if(c != col1) r1.setVal(X1.getVal(index1, c), 0, dst++);
  dst = 0;
  for(unsigned int c=0; c<X2.getCols(); c++)
    if(c != col2) r2.setVal(X2.getVal(index2, c), 0, dst++);
  if(b1 == b2)
    return baseKern->computeElement(r1, 0, r2, 0);
  const double k1 = baseKern->computeElement(r1, 0, Xp, 0);
  const double k2 = baseKern->computeElement(Xp, 0, r2, 0);
  const double k3 = baseKern->computeElement(Xp, 0, Xp, 0);
  return (k1 * k2) / k3;
}
double CSplitKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  const unsigned int col = _resolveCol(X);
  const unsigned int d = baseKern->getInputDim();
  CMatrix r(1, d);
  unsigned int dst = 0;
  for(unsigned int c=0; c<X.getCols(); c++)
    if(c != col) r.setVal(X.getVal(index, c), 0, dst++);
  return baseKern->diagComputeElement(r, 0);
}
void CSplitKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  const unsigned int col1 = _resolveCol(X), col2 = _resolveCol(X2);
  const CMatrix Xb = _stripIndex(X, col1), X2b = _stripIndex(X2, col2);
  const unsigned int n = X.getRows(), m = X2.getRows();
  CMatrix Ksame(n, m), k1(n, 1), k2(1, m), k3(1, 1);
  baseKern->compute(Ksame, Xb, X2b);
  baseKern->compute(k1, Xb, Xp);
  baseKern->compute(k2, Xp, X2b);
  baseKern->compute(k3, Xp, Xp);
  const double invk3 = 1.0 / k3.getVal(0, 0);
  for(unsigned int i=0; i<n; i++)
  {
    const long b1 = std::lround(X.getVal(i, col1));
    for(unsigned int j=0; j<m; j++)
    {
      const long b2 = std::lround(X2.getVal(j, col2));
      K.setVal((b1 == b2) ? Ksame.getVal(i, j) : (k1.getVal(i, 0) * k2.getVal(0, j) * invk3), i, j);
    }
  }
}
void CSplitKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}
void CSplitKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CSplitKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  const unsigned int col1 = _resolveCol(X), col2 = _resolveCol(X2);
  const CMatrix Xb = _stripIndex(X, col1), X2b = _stripIndex(X2, col2);
  const unsigned int m = X2.getRows(), d = baseKern->getInputDim();
  CMatrix gSame(m, d), gXp(1, d), k2(1, m), k3(1, 1);
  baseKern->getGradX(gSame, Xb, row, X2b, false);
  baseKern->getGradX(gXp, Xb, row, Xp, false);
  baseKern->compute(k2, Xp, X2b);
  baseKern->compute(k3, Xp, Xp);
  const double invk3 = 1.0 / k3.getVal(0, 0);
  const long b1 = std::lround(X.getVal(row, col1));
  if(!addG)
    for(unsigned int j=0; j<m; j++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, j, c);
  for(unsigned int j=0; j<m; j++)
  {
    const long b2 = std::lround(X2.getVal(j, col2));
    unsigned int src = 0;
    for(unsigned int c=0; c<gX.getCols(); c++)
    {
      if(c == col1) continue;
      const double v = (b1 == b2) ? gSame.getVal(j, src) : (gXp.getVal(0, src) * k2.getVal(0, j) * invk3);
      gX.addVal(v, j, c);
      src++;
    }
  }
}
void CSplitKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  const unsigned int col = _resolveCol(X);
  const CMatrix Xb = _stripIndex(X, col);
  CMatrix gd(X.getRows(), baseKern->getInputDim());
  baseKern->getDiagGradX(gd, Xb, false);
  if(!addG)
    for(unsigned int i=0; i<X.getRows(); i++)
      for(unsigned int c=0; c<X.getCols(); c++)
        gX.setVal(0.0, i, c);
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    unsigned int src = 0;
    for(unsigned int c=0; c<X.getCols(); c++)
    {
      if(c == col) continue;
      gX.addVal(gd.getVal(i, src++), i, c);
    }
  }
}
void CSplitKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  const unsigned int col1 = _resolveCol(X), col2 = _resolveCol(X2);
  const CMatrix Xb = _stripIndex(X, col1), X2b = _stripIndex(X2, col2);
  const unsigned int n = X.getRows(), m = X2.getRows();
  CMatrix cvSame(n, m), cvCross(n, m);
  bool hasCross = false;
  for(unsigned int i=0; i<n; i++)
  {
    const long b1 = std::lround(X.getVal(i, col1));
    for(unsigned int j=0; j<m; j++)
    {
      const long b2 = std::lround(X2.getVal(j, col2));
      if(b1 == b2)
      {
        cvSame.setVal(cvGrd.getVal(i, j), i, j);
        cvCross.setVal(0.0, i, j);
      }
      else
      {
        cvSame.setVal(0.0, i, j);
        cvCross.setVal(cvGrd.getVal(i, j), i, j);
        hasCross = true;
      }
    }
  }
  CMatrix gTot(1, nParams);
  baseKern->getGradParams(gTot, Xb, X2b, cvSame, false);
  if(hasCross)
  {
    CMatrix k1(n, 1), k2(1, m), k3(1, 1);
    baseKern->compute(k1, Xb, Xp);
    baseKern->compute(k2, Xp, X2b);
    baseKern->compute(k3, Xp, Xp);
    const double k3v = k3.getVal(0, 0), invk3 = 1.0 / k3v, invk3sq = invk3 * invk3;
    CMatrix dL_dk1(n, 1), dL_dk2(1, m), dL_dk3(1, 1);
    double s3 = 0.0;
    for(unsigned int i=0; i<n; i++)
    {
      double s1 = 0.0;
      for(unsigned int j=0; j<m; j++)
      {
        const double c = cvCross.getVal(i, j);
        if(c == 0.0) continue;
        s1 += c * k2.getVal(0, j) * invk3;
        s3 -= c * k1.getVal(i, 0) * k2.getVal(0, j) * invk3sq;
      }
      dL_dk1.setVal(s1, i, 0);
    }
    for(unsigned int j=0; j<m; j++)
    {
      double s2 = 0.0;
      for(unsigned int i=0; i<n; i++)
      {
        const double c = cvCross.getVal(i, j);
        if(c != 0.0)
          s2 += c * k1.getVal(i, 0) * invk3;
      }
      dL_dk2.setVal(s2, 0, j);
    }
    dL_dk3.setVal(s3, 0, 0);
    CMatrix g1(1, nParams), g2(1, nParams), g3(1, nParams);
    baseKern->getGradParams(g1, Xb, Xp, dL_dk1, false);
    baseKern->getGradParams(g2, Xp, X2b, dL_dk2, false);
    baseKern->getGradParams(g3, Xp, Xp, dL_dk3, false);
    for(unsigned int p=0; p<nParams; p++)
      gTot.addVal(g1.getVal(p) + g2.getVal(p) + g3.getVal(p), p);
  }
  for(unsigned int p=0; p<nParams; p++)
    g.setVal(gTot.getVal(p), p);
  if(regularise)
    addPriorGrad(g);
}
void CSplitKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CSplitKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CSplitKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  return getGradParam(index, X, X, cvGrd);
}
void CSplitKern::writeParamsToStream(ostream& out) const
{
  if(!baseKern)
    throw ndlexceptions::Error("SplitKern: base kernel not set.");
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "indexDim", indexDim);
  writeToStream(out, "xpCols", Xp.getCols());
  Xp.toStream(out);
  writeKernToStream(*baseKern, out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CSplitKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  indexDim = readIntFromStream(in, "indexDim");
  const unsigned int xpCols = readIntFromStream(in, "xpCols");
  Xp.resize(1, xpCols);
  Xp.fromStream(in);
  baseKern.reset(readKernFromStream(in));
  setInputDim(d);
  _syncFromBase();
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 4d: DEtime / DiffGenomeKern (GPy splitKern.py).
// Wraps CSplitKern and ties the first idxP points of branch 1 to the first idxP points of branch 0.
// ---------------------------------------------------------------------------
CDeTimeKern::CDeTimeKern() : CKern(), splitKern(), idxP(0)
{
  _init();
}
CDeTimeKern::CDeTimeKern(const CKern& base, unsigned int idx_p, const CMatrix& splitPoint, int idxDim)
  : CKern(), splitKern(base, splitPoint, idxDim), idxP(idx_p)
{
  _init();
  setInputDim(splitKern.getInputDim());
  _syncFromSplit();
}
CDeTimeKern::CDeTimeKern(std::unique_ptr<CKern> base, unsigned int idx_p, const CMatrix& splitPoint, int idxDim)
  : CKern(), splitKern(std::move(base), splitPoint, idxDim), idxP(idx_p)
{
  _init();
  setInputDim(splitKern.getInputDim());
  _syncFromSplit();
}
CDeTimeKern::CDeTimeKern(const CDeTimeKern& kern)
  : CKern(kern), splitKern(kern.splitKern), idxP(kern.idxP)
{
  _init();
  if(splitKern.getBaseKern())
  {
    setInputDim(splitKern.getInputDim());
    _syncFromSplit();
  }
  activeDims = kern.activeDims;
}
CDeTimeKern::~CDeTimeKern()
{
}
void CDeTimeKern::_init()
{
  setType("detime");
  setName("DEtime");
  setStationary(false);
}
void CDeTimeKern::_syncFromSplit()
{
  nParams = splitKern.getNumParams();
  paramNames.clear();
  clearTransforms();
  for(unsigned int i=0; i<nParams; i++)
    setParamName(splitKern.getParamName(i), i);
  for(size_t i=0; i<splitKern.getNumTransforms(); i++)
    addTransform(splitKern.getTransform(i)->clone(), splitKern.getTransformIndex(i));
}
void CDeTimeKern::setInitParam()
{
  if(splitKern.getBaseKern())
    _syncFromSplit();
}
void CDeTimeKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  splitKern.setParam(val, paramNo);
}
const CKern& CDeTimeKern::paramOwner(unsigned int& index) const
{
  return splitKern.paramOwner(index);
}
double CDeTimeKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return splitKern.getParam(paramNo);
}
bool CDeTimeKern::_findBranch1Start(const CMatrix& X, unsigned int& idxStart) const
{
  if(idxP == 0 || idxP > X.getRows() / 2)
    return false;
  const int ncols = static_cast<int>(X.getCols());
  const int col = (splitKern.getIndexDim() < 0) ? (ncols + splitKern.getIndexDim()) : splitKern.getIndexDim();
  if(col < 0 || col >= ncols)
    throw ndlexceptions::Error("DEtime: index_dim out of range.");
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    if(std::lround(X.getVal(i, static_cast<unsigned int>(col))) == 1)
    {
      idxStart = i;
      return (idxStart + idxP <= X.getRows());
    }
  }
  return false;
}
CMatrix CDeTimeKern::_sliceRows(const CMatrix& X, unsigned int r0, unsigned int r1)
{
  CMatrix out(r1 - r0, X.getCols());
  for(unsigned int i=r0; i<r1; i++)
    for(unsigned int c=0; c<X.getCols(); c++)
      out.setVal(X.getVal(i, c), i - r0, c);
  return out;
}
CMatrix CDeTimeKern::_sliceSub(const CMatrix& M, unsigned int r0, unsigned int r1, unsigned int c0, unsigned int c1)
{
  CMatrix out(r1 - r0, c1 - c0);
  for(unsigned int i=r0; i<r1; i++)
    for(unsigned int j=c0; j<c1; j++)
      out.setVal(M.getVal(i, j), i - r0, j - c0);
  return out;
}
double CDeTimeKern::computeElement(const CMatrix& X1, unsigned int index1,
                                   const CMatrix& X2, unsigned int index2) const
{
  return splitKern.computeElement(X1, index1, X2, index2);
}
double CDeTimeKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  unsigned int idxStart = 0;
  if(_findBranch1Start(X, idxStart) && index >= idxStart && index < idxStart + idxP)
    return splitKern.diagComputeElement(X, index - idxStart);
  return splitKern.diagComputeElement(X, index);
}
void CDeTimeKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  splitKern.compute(K, X);
  unsigned int idxStart = 0;
  if(_findBranch1Start(X, idxStart))
  {
    const unsigned int idxEnd = idxStart + idxP;
    CMatrix Kc = _sliceSub(K, idxStart, idxEnd, idxStart, idxEnd);
    for(unsigned int i=0; i<idxP; i++)
      for(unsigned int j=0; j<X.getRows(); j++)
        K.setVal(K.getVal(i, j), idxStart + i, j);
    for(unsigned int i=0; i<X.getRows(); i++)
      for(unsigned int j=0; j<idxP; j++)
        K.setVal(K.getVal(i, j), i, idxStart + j);
    for(unsigned int i=0; i<idxP; i++)
      for(unsigned int j=0; j<idxP; j++)
        K.setVal(Kc.getVal(i, j), idxStart + i, idxStart + j);
  }
  K.setSymmetric(true);
}
void CDeTimeKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  splitKern.compute(K, X, X2);
}
void CDeTimeKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  splitKern.compute(K, X, X2, row);
}
void CDeTimeKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  splitKern.getGradX(gX, X, row, X2, addG);
}
void CDeTimeKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  splitKern.getDiagGradX(gX, X, addG);
}
void CDeTimeKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  unsigned int idxStart = 0;
  if(!_findBranch1Start(X, idxStart))
  {
    splitKern.getGradParams(g, X, cvGrd, regularise);
    return;
  }
  const unsigned int idxEnd = idxStart + idxP;
  const unsigned int n = X.getRows();
  const CMatrix X0 = _sliceRows(X, 0, idxP);
  const CMatrix X1 = _sliceRows(X, idxStart, idxEnd);
  const CMatrix dL_row = _sliceSub(cvGrd, idxStart, idxEnd, 0, n);
  const CMatrix dL_col = _sliceSub(cvGrd, 0, n, idxStart, idxEnd);
  const CMatrix dL_blk = _sliceSub(cvGrd, idxStart, idxEnd, idxStart, idxEnd);

  CMatrix gp1(1, nParams), gp2(1, nParams), gp3(1, nParams), gp4(1, nParams);
  CMatrix gn1(1, nParams), gn2(1, nParams), gn3(1, nParams), gBase(1, nParams);
  splitKern.getGradParams(gp1, X0, X, dL_row, false);
  splitKern.getGradParams(gp2, X, X0, dL_col, false);
  splitKern.getGradParams(gp3, X0, X1, dL_blk, false);
  splitKern.getGradParams(gp4, X1, X0, dL_blk, false);
  splitKern.getGradParams(gn1, X1, X, dL_row, false);
  splitKern.getGradParams(gn2, X, X1, dL_col, false);
  splitKern.getGradParams(gn3, X1, X1, dL_blk, false);
  splitKern.getGradParams(gBase, X, cvGrd, false);
  for(unsigned int p=0; p<nParams; p++)
    g.setVal(gBase.getVal(p) + gp1.getVal(p) + gp2.getVal(p) - gp3.getVal(p) - gp4.getVal(p)
             - gn1.getVal(p) - gn2.getVal(p) + 2.0 * gn3.getVal(p), p);
  if(regularise)
    addPriorGrad(g);
}
void CDeTimeKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(&X == &X2 || (X.dimensionsMatch(X2) && X.equals(X2)))
  {
    getGradParams(g, X, cvGrd, regularise);
    return;
  }
  splitKern.getGradParams(g, X, X2, cvGrd, regularise);
}
double CDeTimeKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CDeTimeKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CDeTimeKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "idxP", idxP);
  writeKernToStream(splitKern, out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CDeTimeKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  idxP = readIntFromStream(in, "idxP");
  unique_ptr<CKern> sk(readKernFromStream(in));
  CSplitKern* sp = dynamic_cast<CSplitKern*>(sk.get());
  if(!sp)
    throw ndlexceptions::StreamFormatError("type", "DEtime expected a SplitKern in stream.");
  splitKern = CSplitKern(*sp);
  setInputDim(d);
  _syncFromSplit();
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5a: Integral kernels (GPy integral.py, integral_limits.py,
// multidimensional_integral_limits.py).
// ---------------------------------------------------------------------------
namespace {
const double SQRT_PI = 1.7724538509055159;

inline double integral_g(double z)
{
  return z * SQRT_PI * std::erf(z) + std::exp(-z * z);
}
inline double integral_h(double z)
{
  return 0.5 * z * SQRT_PI * std::erf(z) + std::exp(-z * z);
}
inline double integral_kxx_1d(double t, double tp, double l)
{
  return 0.5 * l * l * (integral_g(t / l) - integral_g((t - tp) / l) + integral_g(tp / l) - 1.0);
}
inline double integral_dkdl_1d(double t, double tp, double l)
{
  return l * (integral_h(t / l) - integral_h((t - tp) / l) + integral_h(tp / l) - 1.0);
}
inline double integral_kxf_1d(double t, double tp, double l)
{
  return 0.5 * SQRT_PI * l * (std::erf((t - tp) / l) + std::erf(tp / l));
}
inline double integral_kxx_lim(double t, double tp, double s, double sp, double l)
{
  return 0.5 * l * l * (integral_g((t - sp) / l) + integral_g((tp - s) / l)
                        - integral_g((t - tp) / l) - integral_g((s - sp) / l));
}
inline double integral_dkdl_lim(double t, double tp, double s, double sp, double l)
{
  return l * (integral_h((t - sp) / l) - integral_h((t - tp) / l)
              + integral_h((tp - s) / l) - integral_h((s - sp) / l));
}
inline double integral_kxf_lim(double t, double tp, double s, double l)
{
  return 0.5 * SQRT_PI * l * (std::erf((t - tp) / l) + std::erf((tp - s) / l));
}
}

// --- CIntegralKern ---
CIntegralKern::CIntegralKern() : CKern(), variance(1.0), lengthscale(1.0)
{
  _init();
  setInputDim(1);
}
CIntegralKern::CIntegralKern(unsigned int inDim) : CKern(), variance(1.0), lengthscale(1.0)
{
  if(inDim<1)
    throw ndlexceptions::Error("Integral requires inputDim >= 1.");
  _init();
  setInputDim(inDim);
}
CIntegralKern::CIntegralKern(const CIntegralKern& kern)
  : CKern(kern), variance(kern.variance), lengthscale(kern.lengthscale)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variance = kern.variance;
  lengthscale = kern.lengthscale;
}
CIntegralKern::~CIntegralKern() {}
void CIntegralKern::_init()
{
  setType("integral");
  setName("Integral");
  setStationary(false);
}
void CIntegralKern::setInitParam()
{
  nParams = 2;
  paramNames.clear();
  clearTransforms();
  setParamName("variances", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("lengthscale", 1);
  addTransform(CTransform::defaultPositive(), 1);
  variance = 1.0;
  lengthscale = 1.0;
}
void CIntegralKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo==0) variance = val;
  else lengthscale = val;
}
double CIntegralKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return (paramNo==0) ? variance : lengthscale;
}
double CIntegralKern::computeElement(const CMatrix& X1, unsigned int index1,
                                     const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "Integral");
  requireActiveColumns(X2, activeDims, "Integral");
  return variance * integral_kxf_1d(X1.getVal(index1, activeDims[0]), X2.getVal(index2, activeDims[0]), lengthscale);
}
double CIntegralKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  requireActiveColumns(X, activeDims, "Integral");
  BOUNDCHECK(index<X.getRows());
  return variance;
}
void CIntegralKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  requireActiveColumns(X, activeDims, "Integral");
  const unsigned int c0 = activeDims[0];
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
      K.setVal(variance * integral_kxx_1d(X.getVal(i, c0), X.getVal(j, c0), lengthscale), i, j);
  K.setSymmetric(true);
}
void CIntegralKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  requireActiveColumns(X, activeDims, "Integral");
  requireActiveColumns(X2, activeDims, "Integral");
  const unsigned int c0 = activeDims[0];
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      K.setVal(variance * integral_kxf_1d(X.getVal(i, c0), X2.getVal(j, c0), lengthscale), i, j);
}
void CIntegralKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CIntegralKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "Integral");
  requireActiveColumns(X2, activeDims, "Integral");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  const unsigned int c0 = activeDims[0];
  const double t = X.getVal(row, c0);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    const double z = (t - X2.getVal(k, c0)) / lengthscale;
    gX.addVal(variance * std::exp(-z * z), k, c0);
  }
}
void CIntegralKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
}
void CIntegralKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(cvGrd.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrd.getCols()==X.getRows());
  requireActiveColumns(X, activeDims, "Integral");
  const unsigned int c0 = activeDims[0];
  double gv = 0.0, gl = 0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      const double t = X.getVal(i, c0), tp = X.getVal(j, c0);
      gv += c * integral_kxx_1d(t, tp, lengthscale);
      gl += c * variance * integral_dkdl_1d(t, tp, lengthscale);
    }
  g.setVal(gv, 0);
  g.setVal(gl, 1);
  if(regularise)
    addPriorGrad(g);
}
void CIntegralKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(&X == &X2 || (X.dimensionsMatch(X2) && X.equals(X2)))
  {
    getGradParams(g, X, cvGrd, regularise);
    return;
  }
  throw ndlexceptions::NotImplementedError("Integral: parameter gradients for cross-covariance K_xf are not implemented.");
}
double CIntegralKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CIntegralKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CIntegralKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CIntegralKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// --- CIntegralLimitsKern ---
CIntegralLimitsKern::CIntegralLimitsKern() : CKern(), variance(1.0), lengthscale(1.0)
{
  _init();
  setInputDim(2);
}
CIntegralLimitsKern::CIntegralLimitsKern(unsigned int inDim) : CKern(), variance(1.0), lengthscale(1.0)
{
  if(inDim<2)
    throw ndlexceptions::Error("Integral_Limits requires inputDim >= 2.");
  _init();
  setInputDim(inDim);
}
CIntegralLimitsKern::CIntegralLimitsKern(const CIntegralLimitsKern& kern)
  : CKern(kern), variance(kern.variance), lengthscale(kern.lengthscale)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variance = kern.variance;
  lengthscale = kern.lengthscale;
}
CIntegralLimitsKern::~CIntegralLimitsKern() {}
void CIntegralLimitsKern::_init()
{
  setType("integrallimits");
  setName("Integral_Limits");
  setStationary(false);
}
void CIntegralLimitsKern::setInitParam()
{
  nParams = 2;
  paramNames.clear();
  clearTransforms();
  setParamName("variances", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("lengthscale", 1);
  addTransform(CTransform::defaultPositive(), 1);
  variance = 1.0;
  lengthscale = 1.0;
}
void CIntegralLimitsKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo==0) variance = val;
  else lengthscale = val;
}
double CIntegralLimitsKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return (paramNo==0) ? variance : lengthscale;
}
double CIntegralLimitsKern::computeElement(const CMatrix& X1, unsigned int index1,
                                           const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "Integral_Limits");
  requireActiveColumns(X2, activeDims, "Integral_Limits");
  return variance * integral_kxf_lim(X1.getVal(index1, activeDims[0]), X2.getVal(index2, activeDims[0]),
                                     X1.getVal(index1, activeDims[1]), lengthscale);
}
double CIntegralLimitsKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  requireActiveColumns(X, activeDims, "Integral_Limits");
  BOUNDCHECK(index<X.getRows());
  return variance;
}
void CIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  requireActiveColumns(X, activeDims, "Integral_Limits");
  const unsigned int c0 = activeDims[0], c1 = activeDims[1];
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
      K.setVal(variance * integral_kxx_lim(X.getVal(i, c0), X.getVal(j, c0), X.getVal(i, c1), X.getVal(j, c1), lengthscale), i, j);
  K.setSymmetric(true);
}
void CIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  requireActiveColumns(X, activeDims, "Integral_Limits");
  requireActiveColumns(X2, activeDims, "Integral_Limits");
  const unsigned int c0 = activeDims[0], c1 = activeDims[1];
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      K.setVal(variance * integral_kxf_lim(X.getVal(i, c0), X2.getVal(j, c0), X.getVal(i, c1), lengthscale), i, j);
}
void CIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CIntegralLimitsKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "Integral_Limits");
  requireActiveColumns(X2, activeDims, "Integral_Limits");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  const unsigned int c0 = activeDims[0], c1 = activeDims[1];
  const double t = X.getVal(row, c0), s = X.getVal(row, c1);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    const double tp = X2.getVal(k, c0);
    const double zt = (t - tp) / lengthscale, zs = (tp - s) / lengthscale;
    gX.addVal(variance * std::exp(-zt * zt), k, c0);
    gX.addVal(-variance * std::exp(-zs * zs), k, c1);
  }
}
void CIntegralLimitsKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
}
void CIntegralLimitsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(cvGrd.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrd.getCols()==X.getRows());
  requireActiveColumns(X, activeDims, "Integral_Limits");
  const unsigned int c0 = activeDims[0], c1 = activeDims[1];
  double gv = 0.0, gl = 0.0;
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      const double t = X.getVal(i, c0), tp = X.getVal(j, c0);
      const double s = X.getVal(i, c1), sp = X.getVal(j, c1);
      gv += c * integral_kxx_lim(t, tp, s, sp, lengthscale);
      gl += c * variance * integral_dkdl_lim(t, tp, s, sp, lengthscale);
    }
  g.setVal(gv, 0);
  g.setVal(gl, 1);
  if(regularise)
    addPriorGrad(g);
}
void CIntegralLimitsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(&X == &X2 || (X.dimensionsMatch(X2) && X.equals(X2)))
  {
    getGradParams(g, X, cvGrd, regularise);
    return;
  }
  throw ndlexceptions::NotImplementedError("Integral_Limits: parameter gradients for cross-covariance K_xf are not implemented.");
}
double CIntegralLimitsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CIntegralLimitsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CIntegralLimitsKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CIntegralLimitsKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// --- CMultiDimIntegralLimitsKern ---
CMultiDimIntegralLimitsKern::CMultiDimIntegralLimitsKern() : CKern(), variance(1.0)
{
  _init();
  setInputDim(2);
}
CMultiDimIntegralLimitsKern::CMultiDimIntegralLimitsKern(unsigned int inDim) : CKern(), variance(1.0)
{
  if(inDim < 2 || (inDim % 2) != 0)
    throw ndlexceptions::Error("Multidimensional_Integral_Limits requires an even inputDim >= 2.");
  _init();
  setInputDim(inDim);
}
CMultiDimIntegralLimitsKern::CMultiDimIntegralLimitsKern(const CMultiDimIntegralLimitsKern& kern)
  : CKern(kern), variance(kern.variance), lengthscales(kern.lengthscales)
{
  _init();
  setInputDim(kern.getInputDim());
  activeDims = kern.activeDims;
  variance = kern.variance;
  lengthscales = kern.lengthscales;
}
CMultiDimIntegralLimitsKern::~CMultiDimIntegralLimitsKern() {}
void CMultiDimIntegralLimitsKern::_init()
{
  setType("mdintegrallimits");
  setName("Multidimensional_Integral_Limits");
  setStationary(false);
}
void CMultiDimIntegralLimitsKern::setInitParam()
{
  const unsigned int nd = _nDim();
  nParams = 1 + nd;
  paramNames.clear();
  clearTransforms();
  setParamName("variances", 0);
  addTransform(CTransform::defaultPositive(), 0);
  for(unsigned int i=0; i<nd; i++)
  {
    setParamName("lengthscale", 1 + i);
    addTransform(CTransform::defaultPositive(), 1 + i);
  }
  variance = 1.0;
  lengthscales.assign(nd, 1.0);
}
void CMultiDimIntegralLimitsKern::setLengthscales(const vector<double>& newLs)
{
  if(newLs.size()!=_nDim())
    throw ndlexceptions::Error("Multidimensional_Integral_Limits lengthscales must have inputDim/2 entries.");
  lengthscales = newLs;
}
void CMultiDimIntegralLimitsKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo<nParams);
  if(paramNo==0) variance = val;
  else lengthscales[paramNo-1] = val;
}
double CMultiDimIntegralLimitsKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo<nParams);
  return (paramNo==0) ? variance : lengthscales[paramNo-1];
}
double CMultiDimIntegralLimitsKern::computeElement(const CMatrix& X1, unsigned int index1,
                                                   const CMatrix& X2, unsigned int index2) const
{
  requireActiveColumns(X1, activeDims, "Multidimensional_Integral_Limits");
  requireActiveColumns(X2, activeDims, "Multidimensional_Integral_Limits");
  double prod = 1.0;
  for(unsigned int q=0; q<_nDim(); q++)
  {
    const unsigned int c0 = activeDims[2*q], c1 = activeDims[2*q+1];
    prod *= integral_kxf_lim(X1.getVal(index1, c0), X2.getVal(index2, c0), X1.getVal(index1, c1), lengthscales[q]);
  }
  return variance * prod;
}
double CMultiDimIntegralLimitsKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  requireActiveColumns(X, activeDims, "Multidimensional_Integral_Limits");
  BOUNDCHECK(index<X.getRows());
  return variance;
}
void CMultiDimIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  requireActiveColumns(X, activeDims, "Multidimensional_Integral_Limits");
  const unsigned int nd = _nDim();
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
    {
      double prod = 1.0;
      for(unsigned int q=0; q<nd; q++)
      {
        const unsigned int c0 = activeDims[2*q], c1 = activeDims[2*q+1];
        prod *= integral_kxx_lim(X.getVal(i, c0), X.getVal(j, c0), X.getVal(i, c1), X.getVal(j, c1), lengthscales[q]);
      }
      K.setVal(variance * prod, i, j);
    }
  K.setSymmetric(true);
}
void CMultiDimIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void CMultiDimIntegralLimitsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==1);
  BOUNDCHECK(row<X2.getRows());
  for(unsigned int i=0; i<X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CMultiDimIntegralLimitsKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  BOUNDCHECK(row<X.getRows());
  DIMENSIONMATCH(gX.getRows()==X2.getRows());
  DIMENSIONMATCH(gX.getCols()==X2.getCols());
  requireActiveColumns(X, activeDims, "Multidimensional_Integral_Limits");
  requireActiveColumns(X2, activeDims, "Multidimensional_Integral_Limits");
  if(!addG)
    for(unsigned int k=0; k<gX.getRows(); k++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, k, c);
  const unsigned int nd = _nDim();
  vector<double> f(nd);
  for(unsigned int k=0; k<X2.getRows(); k++)
  {
    for(unsigned int q=0; q<nd; q++)
    {
      const unsigned int c0 = activeDims[2*q], c1 = activeDims[2*q+1];
      f[q] = integral_kxf_lim(X.getVal(row, c0), X2.getVal(k, c0), X.getVal(row, c1), lengthscales[q]);
    }
    for(unsigned int q=0; q<nd; q++)
    {
      double other = variance;
      for(unsigned int r=0; r<nd; r++)
        if(r != q) other *= f[r];
      const unsigned int c0 = activeDims[2*q], c1 = activeDims[2*q+1];
      const double t = X.getVal(row, c0), s = X.getVal(row, c1), tp = X2.getVal(k, c0);
      const double zt = (t - tp) / lengthscales[q], zs = (tp - s) / lengthscales[q];
      gX.addVal(other * std::exp(-zt * zt), k, c0);
      gX.addVal(-other * std::exp(-zs * zs), k, c1);
    }
  }
}
void CMultiDimIntegralLimitsKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG)
    for(unsigned int i=0; i<gX.getRows(); i++)
      for(unsigned int c=0; c<gX.getCols(); c++)
        gX.setVal(0.0, i, c);
}
void CMultiDimIntegralLimitsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  DIMENSIONMATCH(cvGrd.getRows()==X.getRows());
  DIMENSIONMATCH(cvGrd.getCols()==X.getRows());
  requireActiveColumns(X, activeDims, "Multidimensional_Integral_Limits");
  const unsigned int nd = _nDim();
  vector<double> gv(nParams, 0.0);
  vector<double> kt(nd), dkt(nd);
  for(unsigned int i=0; i<X.getRows(); i++)
    for(unsigned int j=0; j<X.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      double prod = 1.0;
      for(unsigned int q=0; q<nd; q++)
      {
        const unsigned int c0 = activeDims[2*q], c1 = activeDims[2*q+1];
        const double t = X.getVal(i, c0), tp = X.getVal(j, c0);
        const double s = X.getVal(i, c1), sp = X.getVal(j, c1);
        kt[q] = integral_kxx_lim(t, tp, s, sp, lengthscales[q]);
        dkt[q] = integral_dkdl_lim(t, tp, s, sp, lengthscales[q]);
        prod *= kt[q];
      }
      gv[0] += c * prod;
      for(unsigned int q=0; q<nd; q++)
      {
        double dprod = variance * dkt[q];
        for(unsigned int r=0; r<nd; r++)
          if(r != q) dprod *= kt[r];
        gv[1 + q] += c * dprod;
      }
    }
  for(unsigned int p=0; p<nParams; p++)
    g.setVal(gv[p], p);
  if(regularise)
    addPriorGrad(g);
}
void CMultiDimIntegralLimitsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  if(&X == &X2 || (X.dimensionsMatch(X2) && X.equals(X2)))
  {
    getGradParams(g, X, cvGrd, regularise);
    return;
  }
  throw ndlexceptions::NotImplementedError("Multidimensional_Integral_Limits: parameter gradients for cross-covariance K_xf are not implemented.");
}
double CMultiDimIntegralLimitsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CMultiDimIntegralLimitsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index<nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CMultiDimIntegralLimitsKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CMultiDimIntegralLimitsKern::readParamsFromStream(istream& in)
{
  const unsigned int d = readIntFromStream(in, "inputDim");
  setInputDim(d);
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars!=getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5b: DiffKern (GPy diff_kern.py).
// Partial-derivative wrapper using central finite differences on baseKern for
// K, dK_dX, dK_dX2, dK2_dXdX2 and exact parameter-gradient propagation via
// baseKern->getGradParams.
// ---------------------------------------------------------------------------
namespace {
constexpr double DIFF_H1 = 1e-6;
constexpr double DIFF_H2 = 1e-5;

CMatrix shiftCol(const CMatrix& X, unsigned int col, double delta)
{
  CMatrix Y(X);
  for(unsigned int i = 0; i < Y.getRows(); i++)
    Y.setVal(Y.getVal(i, col) + delta, i, col);
  return Y;
}

CMatrix extractSubmatrix(const CMatrix& M, const std::vector<unsigned int>& rows, const std::vector<unsigned int>& cols)
{
  CMatrix out(static_cast<unsigned int>(rows.size()), static_cast<unsigned int>(cols.size()));
  for(unsigned int i = 0; i < rows.size(); i++)
    for(unsigned int j = 0; j < cols.size(); j++)
      out.setVal(M.getVal(rows[i], cols[j]), i, j);
  return out;
}

// Group row indices by integer-rounded value in column `col`.
// Returns sorted vector of (group_id, row_indices).
std::vector<std::pair<int, std::vector<unsigned int>>> groupRowsByIndex(const CMatrix& X, unsigned int col)
{
  std::vector<std::pair<int, std::vector<unsigned int>>> groups;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    int idx = static_cast<int>(std::llround(X.getVal(i, col)));
    bool found = false;
    for(auto& kv : groups)
    {
      if(kv.first == idx)
      {
        kv.second.push_back(i);
        found = true;
        break;
      }
    }
    if(!found)
      groups.push_back({idx, {i}});
  }
  std::sort(groups.begin(), groups.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return groups;
}
} // namespace

CDiffKern::CDiffKern() : CKern(), baseKern(new CRbfKern(1)), diffDim(0)
{
  _init();
}
CDiffKern::CDiffKern(const CKern& base, unsigned int dimension)
  : CKern(), baseKern(base.clone()), diffDim(dimension)
{
  _init();
}
CDiffKern::CDiffKern(std::unique_ptr<CKern> base, unsigned int dimension)
  : CKern(), baseKern(std::move(base)), diffDim(dimension)
{
  if(!baseKern)
    throw ndlexceptions::Error("DiffKern requires a non-null base kernel");
  _init();
}
CDiffKern::CDiffKern(const CDiffKern& k)
  : CKern(k), baseKern(k.baseKern ? k.baseKern->clone() : nullptr), diffDim(k.diffDim)
{
  _syncFromBase();
}
CDiffKern::~CDiffKern() {}

void CDiffKern::_init()
{
  if(diffDim >= baseKern->getInputDim())
    throw ndlexceptions::Error("DiffKern: dimension must be < base_kern.input_dim");
  setType("diff");
  setName("DiffKern");
  setStationary(false);
  _syncFromBase();
}
void CDiffKern::_syncFromBase()
{
  setInputDim(baseKern->getInputDim());
  nParams = baseKern->getNumParams();
  clearTransforms();
  for(unsigned int i = 0; i < baseKern->getNumTransforms(); i++)
    addTransform(baseKern->getTransform(i)->clone(), baseKern->getTransformIndex(i));
  for(unsigned int i = 0; i < nParams; i++)
    setParamName(baseKern->getParamName(i), i);
}
double CDiffKern::getVariance() const { return baseKern->getVariance(); }
void CDiffKern::setVariance(double val) { baseKern->setVariance(val); }
void CDiffKern::setInitParam() {}
void CDiffKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  baseKern->setParam(val, paramNo);
}
const CKern& CDiffKern::paramOwner(unsigned int& index) const
{
  return baseKern->paramOwner(index);
}
double CDiffKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  return baseKern->getParam(paramNo);
}
void CDiffKern::computeDKdX(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  CMatrix Xp = shiftCol(X, diffDim, DIFF_H1);
  CMatrix Xm = shiftCol(X, diffDim, -DIFF_H1);
  CMatrix Kp(X.getRows(), X2.getRows()), Km(X.getRows(), X2.getRows());
  baseKern->compute(Kp, Xp, X2);
  baseKern->compute(Km, Xm, X2);
  const double inv = 1.0 / (2.0 * DIFF_H1);
  for(unsigned int i = 0; i < K.getRows(); i++)
    for(unsigned int j = 0; j < K.getCols(); j++)
      K.setVal((Kp.getVal(i, j) - Km.getVal(i, j)) * inv, i, j);
}
void CDiffKern::computeDKdX2(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  CMatrix X2p = shiftCol(X2, diffDim, DIFF_H1);
  CMatrix X2m = shiftCol(X2, diffDim, -DIFF_H1);
  CMatrix Kp(X.getRows(), X2.getRows()), Km(X.getRows(), X2.getRows());
  baseKern->compute(Kp, X, X2p);
  baseKern->compute(Km, X, X2m);
  const double inv = 1.0 / (2.0 * DIFF_H1);
  for(unsigned int i = 0; i < K.getRows(); i++)
    for(unsigned int j = 0; j < K.getCols(); j++)
      K.setVal((Kp.getVal(i, j) - Km.getVal(i, j)) * inv, i, j);
}
void CDiffKern::computeDK2dXdX2(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int dimX2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  CMatrix Xp = shiftCol(X, diffDim, DIFF_H2);
  CMatrix Xm = shiftCol(X, diffDim, -DIFF_H2);
  CMatrix X2p = shiftCol(X2, dimX2, DIFF_H2);
  CMatrix X2m = shiftCol(X2, dimX2, -DIFF_H2);
  CMatrix Kpp(X.getRows(), X2.getRows()), Kpm(X.getRows(), X2.getRows());
  CMatrix Kmp(X.getRows(), X2.getRows()), Kmm(X.getRows(), X2.getRows());
  baseKern->compute(Kpp, Xp, X2p);
  baseKern->compute(Kpm, Xp, X2m);
  baseKern->compute(Kmp, Xm, X2p);
  baseKern->compute(Kmm, Xm, X2m);
  const double inv = 1.0 / (4.0 * DIFF_H2 * DIFF_H2);
  for(unsigned int i = 0; i < K.getRows(); i++)
    for(unsigned int j = 0; j < K.getCols(); j++)
      K.setVal((Kpp.getVal(i, j) - Kpm.getVal(i, j) - Kmp.getVal(i, j) + Kmm.getVal(i, j)) * inv, i, j);
}
double CDiffKern::computeElement(const CMatrix& X1, unsigned int index1,
                                 const CMatrix& X2, unsigned int index2) const
{
  CMatrix x1(1, X1.getCols()), x2(1, X2.getCols());
  for(unsigned int c = 0; c < X1.getCols(); c++) x1.setVal(X1.getVal(index1, c), 0, c);
  for(unsigned int c = 0; c < X2.getCols(); c++) x2.setVal(X2.getVal(index2, c), 0, c);
  CMatrix K(1, 1);
  computeDK2dXdX2(K, x1, x2, diffDim);
  return K.getVal(0, 0);
}
double CDiffKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CDiffKern::compute(CMatrix& K, const CMatrix& X) const
{
  computeDK2dXdX2(K, X, X, diffDim);
  K.setSymmetric(true);
}
void CDiffKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  computeDK2dXdX2(K, X, X2, diffDim);
}
void CDiffKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  CMatrix x2(1, X2.getCols());
  for(unsigned int c = 0; c < X2.getCols(); c++) x2.setVal(X2.getVal(row, c), 0, c);
  computeDK2dXdX2(K, X, x2, diffDim);
}
void CDiffKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
  const double eps = 1e-6;
  CMatrix xRow(1, X.getCols());
  for(unsigned int c = 0; c < X.getCols(); c++) xRow.setVal(X.getVal(row, c), 0, c);
  for(unsigned int d = 0; d < X.getCols(); d++)
  {
    CMatrix xp(xRow), xm(xRow);
    xp.setVal(xRow.getVal(0, d) + eps, 0, d);
    xm.setVal(xRow.getVal(0, d) - eps, 0, d);
    CMatrix Kp(1, X2.getRows()), Km(1, X2.getRows());
    computeDK2dXdX2(Kp, xp, X2, diffDim);
    computeDK2dXdX2(Km, xm, X2, diffDim);
    for(unsigned int k = 0; k < X2.getRows(); k++)
      gX.addVal((Kp.getVal(0, k) - Km.getVal(0, k)) / (2.0 * eps), k, d);
  }
}
void CDiffKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void CDiffKern::getGradParamsDKdX(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  CMatrix Xp = shiftCol(X, diffDim, DIFF_H1);
  CMatrix Xm = shiftCol(X, diffDim, -DIFF_H1);
  CMatrix gp(1, nParams), gm(1, nParams);
  baseKern->getGradParams(gp, Xp, X2, cvGrd, false);
  baseKern->getGradParams(gm, Xm, X2, cvGrd, false);
  const double inv = 1.0 / (2.0 * DIFF_H1);
  for(unsigned int p = 0; p < nParams; p++)
    g.setVal((gp.getVal(0, p) - gm.getVal(0, p)) * inv, 0, p);
  if(regularise) addPriorGrad(g);
}
void CDiffKern::getGradParamsDKdX2(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  CMatrix X2p = shiftCol(X2, diffDim, DIFF_H1);
  CMatrix X2m = shiftCol(X2, diffDim, -DIFF_H1);
  CMatrix gp(1, nParams), gm(1, nParams);
  baseKern->getGradParams(gp, X, X2p, cvGrd, false);
  baseKern->getGradParams(gm, X, X2m, cvGrd, false);
  const double inv = 1.0 / (2.0 * DIFF_H1);
  for(unsigned int p = 0; p < nParams; p++)
    g.setVal((gp.getVal(0, p) - gm.getVal(0, p)) * inv, 0, p);
  if(regularise) addPriorGrad(g);
}
void CDiffKern::getGradParamsDK2dXdX2(CMatrix& g, const CMatrix& X, const CMatrix& X2, unsigned int dimX2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  CMatrix Xp = shiftCol(X, diffDim, DIFF_H2);
  CMatrix Xm = shiftCol(X, diffDim, -DIFF_H2);
  CMatrix X2p = shiftCol(X2, dimX2, DIFF_H2);
  CMatrix X2m = shiftCol(X2, dimX2, -DIFF_H2);
  CMatrix gpp(1, nParams), gpm(1, nParams), gmp(1, nParams), gmm(1, nParams);
  baseKern->getGradParams(gpp, Xp, X2p, cvGrd, false);
  baseKern->getGradParams(gpm, Xp, X2m, cvGrd, false);
  baseKern->getGradParams(gmp, Xm, X2p, cvGrd, false);
  baseKern->getGradParams(gmm, Xm, X2m, cvGrd, false);
  const double inv = 1.0 / (4.0 * DIFF_H2 * DIFF_H2);
  for(unsigned int p = 0; p < nParams; p++)
    g.setVal((gpp.getVal(0, p) - gpm.getVal(0, p) - gmp.getVal(0, p) + gmm.getVal(0, p)) * inv, 0, p);
  if(regularise) addPriorGrad(g);
}
void CDiffKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  getGradParamsDK2dXdX2(g, X, X2, diffDim, cvGrd, regularise);
}
void CDiffKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParamsDK2dXdX2(g, X, X, diffDim, cvGrd, regularise);
}
double CDiffKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double CDiffKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void CDiffKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "diffDim", diffDim);
  baseKern->toStream(out);
}
void CDiffKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  diffDim = static_cast<unsigned int>(readIntFromStream(in, "diffDim"));
  baseKern.reset(readKernFromStream(in));
  _syncFromBase();
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5c: IndependentOutputs (GPy independent_outputs.py).
// ---------------------------------------------------------------------------
CIndependentOutputsKern::CIndependentOutputsKern()
  : CKern(), singleKern(true), indexDim(-1)
{
  kerns.emplace_back(new CRbfKern(1));
  _init();
}
CIndependentOutputsKern::CIndependentOutputsKern(const CKern& kern, int idxDim)
  : CKern(), singleKern(true), indexDim(idxDim)
{
  kerns.emplace_back(kern.clone());
  _init();
}
CIndependentOutputsKern::CIndependentOutputsKern(const std::vector<const CKern*>& ks, int idxDim)
  : CKern(), singleKern(false), indexDim(idxDim)
{
  if(ks.empty())
    throw ndlexceptions::Error("IndependentOutputs requires at least one kernel");
  for(const CKern* k : ks)
  {
    if(!k) throw ndlexceptions::Error("IndependentOutputs: null kernel");
    kerns.emplace_back(k->clone());
  }
  _init();
}
CIndependentOutputsKern::CIndependentOutputsKern(const CIndependentOutputsKern& k)
  : CKern(k), singleKern(k.singleKern), indexDim(k.indexDim)
{
  for(const auto& ptr : k.kerns)
    kerns.emplace_back(ptr->clone());
  _syncFromKerns();
}
CIndependentOutputsKern::~CIndependentOutputsKern() {}

void CIndependentOutputsKern::_init()
{
  setType("independ");
  setName("IndependentOutputs");
  setStationary(false);
  _syncFromKerns();
}
void CIndependentOutputsKern::_syncFromKerns()
{
  unsigned int maxD = 0;
  unsigned int totalP = 0;
  for(const auto& k : kerns)
  {
    if(k->getInputDim() > maxD) maxD = k->getInputDim();
    totalP += k->getNumParams();
  }
  setInputDim(maxD + 1);
  nParams = totalP;
  clearTransforms();
  unsigned int offset = 0;
  for(unsigned int ki = 0; ki < kerns.size(); ki++)
  {
    const CKern* k = kerns[ki].get();
    for(unsigned int t = 0; t < k->getNumTransforms(); t++)
      addTransform(k->getTransform(t)->clone(), offset + k->getTransformIndex(t));
    for(unsigned int p = 0; p < k->getNumParams(); p++)
      setParamName(k->getParamName(p), offset + p);
    offset += k->getNumParams();
  }
}
unsigned int CIndependentOutputsKern::_resolveCol(const CMatrix& X) const
{
  int c = indexDim < 0 ? static_cast<int>(X.getCols()) + indexDim : indexDim;
  if(c < 0 || c >= static_cast<int>(X.getCols()))
    throw ndlexceptions::Error("IndependentOutputs: index_dim out of bounds");
  return static_cast<unsigned int>(c);
}
CMatrix CIndependentOutputsKern::_extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows,
                                                  unsigned int col, const CKern* k) const
{
  const bool keepAll = (k->getInputDim() == X.getCols());
  const unsigned int ncols = keepAll ? X.getCols() : (X.getCols() - 1);
  CMatrix out(static_cast<unsigned int>(rows.size()), ncols);
  for(unsigned int i = 0; i < rows.size(); i++)
  {
    unsigned int dst = 0;
    for(unsigned int c = 0; c < X.getCols(); c++)
    {
      if(!keepAll && c == col) continue;
      out.setVal(X.getVal(rows[i], c), i, dst++);
    }
  }
  return out;
}
double CIndependentOutputsKern::getVariance() const { return kerns[0]->getVariance(); }
void CIndependentOutputsKern::setVariance(double val) { kerns[0]->setVariance(val); }
void CIndependentOutputsKern::setInitParam() {}
void CIndependentOutputsKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
    {
      k->setParam(val, paramNo - offset);
      return;
    }
    offset += k->getNumParams();
  }
}
namespace {

// The kernel in a list, whose parameters are concatenated, that owns one of them.
const CKern& ownerInList(const CKern& self, const std::vector<std::unique_ptr<CKern>>& kerns, unsigned int& index)
{
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    if(index < offset + k->getNumParams())
    {
      index -= offset;
      return k->paramOwner(index);
    }
    offset += k->getNumParams();
  }
  return self;
}

} // namespace

const CKern& CIndependentOutputsKern::paramOwner(unsigned int& index) const
{
  return ownerInList(*this, kerns, index);
}
double CIndependentOutputsKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
      return k->getParam(paramNo - offset);
    offset += k->getNumParams();
  }
  return 0.0;
}
double CIndependentOutputsKern::computeElement(const CMatrix& X1, unsigned int index1,
                                               const CMatrix& X2, unsigned int index2) const
{
  const unsigned int col1 = _resolveCol(X1);
  const unsigned int col2 = _resolveCol(X2);
  const int idx1 = static_cast<int>(std::llround(X1.getVal(index1, col1)));
  const int idx2 = static_cast<int>(std::llround(X2.getVal(index2, col2)));
  if(idx1 != idx2 || idx1 < 0) return 0.0;
  const CKern* k = singleKern ? kerns[0].get()
                              : (static_cast<unsigned int>(idx1) < kerns.size() ? kerns[idx1].get() : nullptr);
  if(!k) return 0.0;
  CMatrix x1 = _extractFeatures(X1, {index1}, col1, k);
  CMatrix x2 = _extractFeatures(X2, {index2}, col2, k);
  return k->computeElement(x1, 0, x2, 0);
}
double CIndependentOutputsKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CIndependentOutputsKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X.getRows());
  K.zeros();
  const unsigned int col = _resolveCol(X);
  auto groups = groupRowsByIndex(X, col);
  for(const auto& grp : groups)
  {
    int idx = grp.first;
    if(idx < 0) continue;
    const CKern* k = singleKern ? kerns[0].get()
                                : (static_cast<unsigned int>(idx) < kerns.size() ? kerns[idx].get() : nullptr);
    if(!k) continue;
    const auto& rows = grp.second;
    CMatrix Xsub = _extractFeatures(X, rows, col, k);
    CMatrix Ksub(static_cast<unsigned int>(rows.size()), static_cast<unsigned int>(rows.size()));
    k->compute(Ksub, Xsub);
    for(unsigned int i = 0; i < rows.size(); i++)
      for(unsigned int j = 0; j < rows.size(); j++)
        K.setVal(Ksub.getVal(i, j), rows[i], rows[j]);
  }
  K.setSymmetric(true);
}
void CIndependentOutputsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  K.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  for(const auto& a : g1)
  {
    int idx = a.first;
    if(idx < 0) continue;
    const CKern* k = singleKern ? kerns[0].get()
                                : (static_cast<unsigned int>(idx) < kerns.size() ? kerns[idx].get() : nullptr);
    if(!k) continue;
    for(const auto& b : g2)
    {
      if(b.first != idx) continue;
      CMatrix X1sub = _extractFeatures(X, a.second, col1, k);
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, k);
      CMatrix Ksub(static_cast<unsigned int>(a.second.size()), static_cast<unsigned int>(b.second.size()));
      k->compute(Ksub, X1sub, X2sub);
      for(unsigned int i = 0; i < a.second.size(); i++)
        for(unsigned int j = 0; j < b.second.size(); j++)
          K.setVal(Ksub.getVal(i, j), a.second[i], b.second[j]);
    }
  }
}
void CIndependentOutputsKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CIndependentOutputsKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void CIndependentOutputsKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void CIndependentOutputsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  g.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  std::vector<unsigned int> offsets(kerns.size(), 0);
  for(unsigned int i = 1; i < kerns.size(); i++)
    offsets[i] = offsets[i - 1] + kerns[i - 1]->getNumParams();
  for(const auto& a : g1)
  {
    int idx = a.first;
    if(idx < 0) continue;
    unsigned int ki = singleKern ? 0 : static_cast<unsigned int>(idx);
    if(ki >= kerns.size()) continue;
    const CKern* k = kerns[ki].get();
    for(const auto& b : g2)
    {
      if(b.first != idx) continue;
      CMatrix X1sub = _extractFeatures(X, a.second, col1, k);
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, k);
      CMatrix cgSub = extractSubmatrix(cvGrd, a.second, b.second);
      CMatrix gk(1, k->getNumParams());
      k->getGradParams(gk, X1sub, X2sub, cgSub, false);
      for(unsigned int p = 0; p < k->getNumParams(); p++)
        g.addVal(gk.getVal(0, p), 0, offsets[ki] + p);
    }
  }
  if(regularise) addPriorGrad(g);
}
void CIndependentOutputsKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CIndependentOutputsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double CIndependentOutputsKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void CIndependentOutputsKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "singleKern", singleKern ? 1 : 0);
  writeToStream(out, "indexDim", indexDim);
  writeToStream(out, "numKerns", static_cast<unsigned int>(kerns.size()));
  for(const auto& k : kerns)
    k->toStream(out);
}
void CIndependentOutputsKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  singleKern = (readIntFromStream(in, "singleKern") != 0);
  indexDim = readIntFromStream(in, "indexDim");
  unsigned int n = static_cast<unsigned int>(readIntFromStream(in, "numKerns"));
  kerns.clear();
  for(unsigned int i = 0; i < n; i++)
    kerns.emplace_back(readKernFromStream(in));
  _syncFromKerns();
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5c: Hierarchical (GPy independent_outputs.py).
// ---------------------------------------------------------------------------
CHierarchicalKern::CHierarchicalKern() : CKern(), baseInputDim(1)
{
  kerns.emplace_back(new CRbfKern(1));
  kerns.emplace_back(new CRbfKern(1));
  _init();
}
CHierarchicalKern::CHierarchicalKern(const std::vector<const CKern*>& ks)
  : CKern(), baseInputDim(1)
{
  if(ks.size() < 2)
    throw ndlexceptions::Error("Hierarchical requires at least 2 kernels (base + >=1 level)");
  baseInputDim = ks[0]->getInputDim();
  for(const CKern* k : ks)
  {
    if(!k) throw ndlexceptions::Error("Hierarchical: null kernel");
    if(k->getInputDim() != baseInputDim)
      throw ndlexceptions::Error("Hierarchical: all kernels must have the same input_dim");
    kerns.emplace_back(k->clone());
  }
  _init();
}
CHierarchicalKern::CHierarchicalKern(const CHierarchicalKern& k)
  : CKern(k), baseInputDim(k.baseInputDim)
{
  for(const auto& ptr : k.kerns)
    kerns.emplace_back(ptr->clone());
  _syncFromKerns();
}
CHierarchicalKern::~CHierarchicalKern() {}

void CHierarchicalKern::_init()
{
  setType("hierarchy");
  setName("Hierarchical");
  setStationary(false);
  _syncFromKerns();
}
void CHierarchicalKern::_syncFromKerns()
{
  baseInputDim = kerns[0]->getInputDim();
  setInputDim(baseInputDim + static_cast<unsigned int>(kerns.size()) - 1);
  unsigned int totalP = 0;
  for(const auto& k : kerns) totalP += k->getNumParams();
  nParams = totalP;
  clearTransforms();
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    for(unsigned int t = 0; t < k->getNumTransforms(); t++)
      addTransform(k->getTransform(t)->clone(), offset + k->getTransformIndex(t));
    for(unsigned int p = 0; p < k->getNumParams(); p++)
      setParamName(k->getParamName(p), offset + p);
    offset += k->getNumParams();
  }
}
CMatrix CHierarchicalKern::_extractBase(const CMatrix& X, const std::vector<unsigned int>& rows) const
{
  CMatrix out(static_cast<unsigned int>(rows.size()), baseInputDim);
  for(unsigned int i = 0; i < rows.size(); i++)
    for(unsigned int c = 0; c < baseInputDim; c++)
      out.setVal(X.getVal(rows[i], c), i, c);
  return out;
}
double CHierarchicalKern::getVariance() const { return kerns[0]->getVariance(); }
void CHierarchicalKern::setVariance(double val) { kerns[0]->setVariance(val); }
void CHierarchicalKern::setInitParam() {}
void CHierarchicalKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
    {
      k->setParam(val, paramNo - offset);
      return;
    }
    offset += k->getNumParams();
  }
}
const CKern& CHierarchicalKern::paramOwner(unsigned int& index) const
{
  return ownerInList(*this, kerns, index);
}
double CHierarchicalKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
      return k->getParam(paramNo - offset);
    offset += k->getNumParams();
  }
  return 0.0;
}
double CHierarchicalKern::computeElement(const CMatrix& X1, unsigned int index1,
                                         const CMatrix& X2, unsigned int index2) const
{
  CMatrix x1 = _extractBase(X1, {index1});
  CMatrix x2 = _extractBase(X2, {index2});
  double val = kerns[0]->computeElement(x1, 0, x2, 0);
  for(unsigned int l = 1; l < kerns.size(); l++)
  {
    unsigned int col = baseInputDim + l - 1;
    int g1 = static_cast<int>(std::llround(X1.getVal(index1, col)));
    int g2 = static_cast<int>(std::llround(X2.getVal(index2, col)));
    if(g1 == g2)
      val += kerns[l]->computeElement(x1, 0, x2, 0);
  }
  return val;
}
double CHierarchicalKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CHierarchicalKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X.getRows());
  std::vector<unsigned int> allRows(X.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++) allRows[i] = i;
  CMatrix Xb = _extractBase(X, allRows);
  kerns[0]->compute(K, Xb);
  for(unsigned int l = 1; l < kerns.size(); l++)
  {
    unsigned int col = baseInputDim + l - 1;
    auto groups = groupRowsByIndex(X, col);
    for(const auto& grp : groups)
    {
      const auto& rows = grp.second;
      CMatrix Xsub = _extractBase(X, rows);
      CMatrix Ksub(static_cast<unsigned int>(rows.size()), static_cast<unsigned int>(rows.size()));
      kerns[l]->compute(Ksub, Xsub);
      for(unsigned int i = 0; i < rows.size(); i++)
        for(unsigned int j = 0; j < rows.size(); j++)
          K.addVal(Ksub.getVal(i, j), rows[i], rows[j]);
    }
  }
  K.setSymmetric(true);
}
void CHierarchicalKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  std::vector<unsigned int> r1(X.getRows()), r2(X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++) r1[i] = i;
  for(unsigned int j = 0; j < X2.getRows(); j++) r2[j] = j;
  CMatrix X1b = _extractBase(X, r1);
  CMatrix X2b = _extractBase(X2, r2);
  kerns[0]->compute(K, X1b, X2b);
  for(unsigned int l = 1; l < kerns.size(); l++)
  {
    unsigned int col = baseInputDim + l - 1;
    auto g1 = groupRowsByIndex(X, col);
    auto g2 = groupRowsByIndex(X2, col);
    for(const auto& a : g1)
      for(const auto& b : g2)
      {
        if(a.first != b.first) continue;
        CMatrix X1sub = _extractBase(X, a.second);
        CMatrix X2sub = _extractBase(X2, b.second);
        CMatrix Ksub(static_cast<unsigned int>(a.second.size()), static_cast<unsigned int>(b.second.size()));
        kerns[l]->compute(Ksub, X1sub, X2sub);
        for(unsigned int i = 0; i < a.second.size(); i++)
          for(unsigned int j = 0; j < b.second.size(); j++)
            K.addVal(Ksub.getVal(i, j), a.second[i], b.second[j]);
      }
  }
}
void CHierarchicalKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CHierarchicalKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void CHierarchicalKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void CHierarchicalKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  g.zeros();
  std::vector<unsigned int> r1(X.getRows()), r2(X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++) r1[i] = i;
  for(unsigned int j = 0; j < X2.getRows(); j++) r2[j] = j;
  CMatrix X1b = _extractBase(X, r1);
  CMatrix X2b = _extractBase(X2, r2);
  {
    CMatrix g0(1, kerns[0]->getNumParams());
    kerns[0]->getGradParams(g0, X1b, X2b, cvGrd, false);
    for(unsigned int p = 0; p < kerns[0]->getNumParams(); p++)
      g.setVal(g0.getVal(0, p), 0, p);
  }
  unsigned int offset = kerns[0]->getNumParams();
  for(unsigned int l = 1; l < kerns.size(); l++)
  {
    unsigned int col = baseInputDim + l - 1;
    auto g1 = groupRowsByIndex(X, col);
    auto g2 = groupRowsByIndex(X2, col);
    for(const auto& a : g1)
      for(const auto& b : g2)
      {
        if(a.first != b.first) continue;
        CMatrix X1sub = _extractBase(X, a.second);
        CMatrix X2sub = _extractBase(X2, b.second);
        CMatrix cgSub = extractSubmatrix(cvGrd, a.second, b.second);
        CMatrix gl(1, kerns[l]->getNumParams());
        kerns[l]->getGradParams(gl, X1sub, X2sub, cgSub, false);
        for(unsigned int p = 0; p < kerns[l]->getNumParams(); p++)
          g.addVal(gl.getVal(0, p), 0, offset + p);
      }
    offset += kerns[l]->getNumParams();
  }
  if(regularise) addPriorGrad(g);
}
void CHierarchicalKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CHierarchicalKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double CHierarchicalKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void CHierarchicalKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numKerns", static_cast<unsigned int>(kerns.size()));
  for(const auto& k : kerns)
    k->toStream(out);
}
void CHierarchicalKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int n = static_cast<unsigned int>(readIntFromStream(in, "numKerns"));
  kerns.clear();
  for(unsigned int i = 0; i < n; i++)
    kerns.emplace_back(readKernFromStream(in));
  _syncFromKerns();
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5c: MultioutputKern (GPy multioutput_kern.py).
// ---------------------------------------------------------------------------
CMultioutputKern::CMultioutputKern() : CKern(), indexDim(-1)
{
  kerns.emplace_back(new CRbfKern(1));
  _init();
}
CMultioutputKern::CMultioutputKern(const std::vector<const CKern*>& ks,
                                   const std::vector<std::tuple<unsigned int, unsigned int, const CKern*>>& xks,
                                   int idxDim)
  : CKern(), indexDim(idxDim)
{
  if(ks.empty())
    throw ndlexceptions::Error("MultioutputKern requires at least one kernel");
  for(const CKern* k : ks)
  {
    if(!k) throw ndlexceptions::Error("MultioutputKern: null kernel");
    kerns.emplace_back(k->clone());
  }
  for(const auto& t : xks)
  {
    const CKern* ck = std::get<2>(t);
    if(!ck) throw ndlexceptions::Error("MultioutputKern: null cross kernel");
    crossKerns.push_back({std::get<0>(t), std::get<1>(t), std::unique_ptr<CKern>(ck->clone())});
  }
  _init();
}
CMultioutputKern::CMultioutputKern(const CMultioutputKern& k)
  : CKern(k), indexDim(k.indexDim)
{
  for(const auto& ptr : k.kerns)
    kerns.emplace_back(ptr->clone());
  for(const auto& e : k.crossKerns)
    crossKerns.push_back({e.i, e.j, std::unique_ptr<CKern>(e.kern->clone())});
  _syncFromKerns();
}
CMultioutputKern::~CMultioutputKern() {}

void CMultioutputKern::_init()
{
  setType("multioutput");
  setName("MultioutputKern");
  setStationary(false);
  _syncFromKerns();
}
void CMultioutputKern::_syncFromKerns()
{
  unsigned int maxD = 0;
  unsigned int totalP = 0;
  for(const auto& k : kerns)
  {
    if(k->getInputDim() > maxD) maxD = k->getInputDim();
    totalP += k->getNumParams();
  }
  setInputDim(maxD + 1);
  nParams = totalP;
  clearTransforms();
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    for(unsigned int t = 0; t < k->getNumTransforms(); t++)
      addTransform(k->getTransform(t)->clone(), offset + k->getTransformIndex(t));
    for(unsigned int p = 0; p < k->getNumParams(); p++)
      setParamName(k->getParamName(p), offset + p);
    offset += k->getNumParams();
  }
}
unsigned int CMultioutputKern::_resolveCol(const CMatrix& X) const
{
  int c = indexDim < 0 ? static_cast<int>(X.getCols()) + indexDim : indexDim;
  if(c < 0 || c >= static_cast<int>(X.getCols()))
    throw ndlexceptions::Error("MultioutputKern: index_dim out of bounds");
  return static_cast<unsigned int>(c);
}
CMatrix CMultioutputKern::_extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows,
                                           unsigned int col, const CKern* k) const
{
  const bool keepAll = (k->getInputDim() == X.getCols());
  const unsigned int ncols = keepAll ? X.getCols() : (X.getCols() - 1);
  CMatrix out(static_cast<unsigned int>(rows.size()), ncols);
  for(unsigned int i = 0; i < rows.size(); i++)
  {
    unsigned int dst = 0;
    for(unsigned int c = 0; c < X.getCols(); c++)
    {
      if(!keepAll && c == col) continue;
      out.setVal(X.getVal(rows[i], c), i, dst++);
    }
  }
  return out;
}
const CKern* CMultioutputKern::_findCross(unsigned int i, unsigned int j) const
{
  for(const auto& e : crossKerns)
    if(e.i == i && e.j == j)
      return e.kern.get();
  return nullptr;
}
double CMultioutputKern::getVariance() const { return kerns[0]->getVariance(); }
void CMultioutputKern::setVariance(double val) { kerns[0]->setVariance(val); }
void CMultioutputKern::setInitParam() {}
void CMultioutputKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
    {
      k->setParam(val, paramNo - offset);
      return;
    }
    offset += k->getNumParams();
  }
}
const CKern& CMultioutputKern::paramOwner(unsigned int& index) const
{
  return ownerInList(*this, kerns, index);
}
double CMultioutputKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(const auto& k : kerns)
  {
    if(paramNo < offset + k->getNumParams())
      return k->getParam(paramNo - offset);
    offset += k->getNumParams();
  }
  return 0.0;
}
double CMultioutputKern::computeElement(const CMatrix& X1, unsigned int index1,
                                        const CMatrix& X2, unsigned int index2) const
{
  const unsigned int col1 = _resolveCol(X1);
  const unsigned int col2 = _resolveCol(X2);
  const int idx1 = static_cast<int>(std::llround(X1.getVal(index1, col1)));
  const int idx2 = static_cast<int>(std::llround(X2.getVal(index2, col2)));
  if(idx1 < 0 || idx2 < 0) return 0.0;
  const unsigned int u1 = static_cast<unsigned int>(idx1);
  const unsigned int u2 = static_cast<unsigned int>(idx2);
  const CKern* k = (u1 == u2)
    ? (u1 < kerns.size() ? kerns[u1].get() : nullptr)
    : _findCross(u1, u2);
  if(!k) return 0.0;
  CMatrix x1 = _extractFeatures(X1, {index1}, col1, k);
  CMatrix x2 = _extractFeatures(X2, {index2}, col2, k);
  return k->computeElement(x1, 0, x2, 0);
}
double CMultioutputKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CMultioutputKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void CMultioutputKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  K.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  for(const auto& a : g1)
  {
    if(a.first < 0) continue;
    unsigned int u1 = static_cast<unsigned int>(a.first);
    for(const auto& b : g2)
    {
      if(b.first < 0) continue;
      unsigned int u2 = static_cast<unsigned int>(b.first);
      const CKern* k = (u1 == u2)
        ? (u1 < kerns.size() ? kerns[u1].get() : nullptr)
        : _findCross(u1, u2);
      if(!k) continue;
      CMatrix X1sub = _extractFeatures(X, a.second, col1, k);
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, k);
      CMatrix Ksub(static_cast<unsigned int>(a.second.size()), static_cast<unsigned int>(b.second.size()));
      k->compute(Ksub, X1sub, X2sub);
      for(unsigned int i = 0; i < a.second.size(); i++)
        for(unsigned int j = 0; j < b.second.size(); j++)
          K.setVal(Ksub.getVal(i, j), a.second[i], b.second[j]);
    }
  }
}
void CMultioutputKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CMultioutputKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void CMultioutputKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void CMultioutputKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  g.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  std::vector<unsigned int> offsets(kerns.size(), 0);
  for(unsigned int i = 1; i < kerns.size(); i++)
    offsets[i] = offsets[i - 1] + kerns[i - 1]->getNumParams();
  for(const auto& a : g1)
  {
    if(a.first < 0) continue;
    unsigned int u1 = static_cast<unsigned int>(a.first);
    if(u1 >= kerns.size()) continue;
    for(const auto& b : g2)
    {
      if(b.first != a.first) continue;
      const CKern* k = kerns[u1].get();
      CMatrix X1sub = _extractFeatures(X, a.second, col1, k);
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, k);
      CMatrix cgSub = extractSubmatrix(cvGrd, a.second, b.second);
      CMatrix gk(1, k->getNumParams());
      k->getGradParams(gk, X1sub, X2sub, cgSub, false);
      for(unsigned int p = 0; p < k->getNumParams(); p++)
        g.addVal(gk.getVal(0, p), 0, offsets[u1] + p);
    }
  }
  if(regularise) addPriorGrad(g);
}
void CMultioutputKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CMultioutputKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double CMultioutputKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void CMultioutputKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "indexDim", indexDim);
  writeToStream(out, "numKerns", static_cast<unsigned int>(kerns.size()));
  for(const auto& k : kerns)
    k->toStream(out);
  writeToStream(out, "numCrossKerns", static_cast<unsigned int>(crossKerns.size()));
  for(const auto& e : crossKerns)
  {
    writeToStream(out, "crossI", e.i);
    writeToStream(out, "crossJ", e.j);
    e.kern->toStream(out);
  }
}
void CMultioutputKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  indexDim = readIntFromStream(in, "indexDim");
  unsigned int n = static_cast<unsigned int>(readIntFromStream(in, "numKerns"));
  kerns.clear();
  for(unsigned int i = 0; i < n; i++)
    kerns.emplace_back(readKernFromStream(in));
  unsigned int nc = static_cast<unsigned int>(readIntFromStream(in, "numCrossKerns"));
  crossKerns.clear();
  for(unsigned int i = 0; i < nc; i++)
  {
    unsigned int ci = static_cast<unsigned int>(readIntFromStream(in, "crossI"));
    unsigned int cj = static_cast<unsigned int>(readIntFromStream(in, "crossJ"));
    crossKerns.push_back({ci, cj, std::unique_ptr<CKern>(readKernFromStream(in))});
  }
  _syncFromKerns();
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 5c: MultioutputDerivativeKern (GPy multioutput_derivative_kern.py).
// ---------------------------------------------------------------------------
CMultioutputDerivKern::CMultioutputDerivKern() : CKern(), indexDim(-1)
{
  kerns.emplace_back(new CRbfKern(1));
  kerns.emplace_back(new CDiffKern(*kerns[0], 0));
  baseOwners = {0, 0};
  _init();
}
CMultioutputDerivKern::CMultioutputDerivKern(const std::vector<const CKern*>& ks,
                                             const std::vector<unsigned int>& owners,
                                             int idxDim)
  : CKern(), baseOwners(owners), indexDim(idxDim)
{
  if(ks.empty())
    throw ndlexceptions::Error("MultioutputDerivativeKern requires at least one kernel");
  if(owners.size() != ks.size())
    throw ndlexceptions::Error("MultioutputDerivativeKern: baseOwners size must match kernels size");
  for(const CKern* k : ks)
  {
    if(!k) throw ndlexceptions::Error("MultioutputDerivativeKern: null kernel");
    kerns.emplace_back(k->clone());
  }
  _init();
}
CMultioutputDerivKern::CMultioutputDerivKern(const CMultioutputDerivKern& k)
  : CKern(k), baseOwners(k.baseOwners), indexDim(k.indexDim)
{
  for(const auto& ptr : k.kerns)
    kerns.emplace_back(ptr->clone());
  _syncFromKerns();
}
CMultioutputDerivKern::~CMultioutputDerivKern() {}

void CMultioutputDerivKern::_init()
{
  setType("multioutputderiv");
  setName("MultioutputDerivativeKern");
  setStationary(false);
  _syncFromKerns();
}
void CMultioutputDerivKern::_syncFromKerns()
{
  uniqueOwners.clear();
  for(unsigned int i = 0; i < kerns.size(); i++)
  {
    unsigned int own = baseOwners[i];
    if(std::find(uniqueOwners.begin(), uniqueOwners.end(), own) == uniqueOwners.end())
      uniqueOwners.push_back(own);
  }
  unsigned int maxD = 0;
  for(const auto& k : kerns)
    if(k->getInputDim() > maxD) maxD = k->getInputDim();
  setInputDim(maxD + 1);
  unsigned int totalP = 0;
  for(unsigned int own : uniqueOwners)
    totalP += kerns[own]->getNumParams();
  nParams = totalP;
  clearTransforms();
  unsigned int offset = 0;
  for(unsigned int own : uniqueOwners)
  {
    const CKern* k = kerns[own].get();
    for(unsigned int t = 0; t < k->getNumTransforms(); t++)
      addTransform(k->getTransform(t)->clone(), offset + k->getTransformIndex(t));
    for(unsigned int p = 0; p < k->getNumParams(); p++)
      setParamName(k->getParamName(p), offset + p);
    offset += k->getNumParams();
  }
}
void CMultioutputDerivKern::_propagateParamsFromOwner(unsigned int ownerIdx)
{
  const CKern* src = kerns[ownerIdx].get();
  for(unsigned int i = 0; i < kerns.size(); i++)
  {
    if(i == ownerIdx || baseOwners[i] != ownerIdx) continue;
    for(unsigned int p = 0; p < src->getNumParams(); p++)
      kerns[i]->setParam(src->getParam(p), p);
  }
}
unsigned int CMultioutputDerivKern::_resolveCol(const CMatrix& X) const
{
  int c = indexDim < 0 ? static_cast<int>(X.getCols()) + indexDim : indexDim;
  if(c < 0 || c >= static_cast<int>(X.getCols()))
    throw ndlexceptions::Error("MultioutputDerivativeKern: index_dim out of bounds");
  return static_cast<unsigned int>(c);
}
CMatrix CMultioutputDerivKern::_extractFeatures(const CMatrix& X, const std::vector<unsigned int>& rows,
                                                unsigned int col, const CKern* k) const
{
  const bool keepAll = (k->getInputDim() == X.getCols());
  const unsigned int ncols = keepAll ? X.getCols() : (X.getCols() - 1);
  CMatrix out(static_cast<unsigned int>(rows.size()), ncols);
  for(unsigned int i = 0; i < rows.size(); i++)
  {
    unsigned int dst = 0;
    for(unsigned int c = 0; c < X.getCols(); c++)
    {
      if(!keepAll && c == col) continue;
      out.setVal(X.getVal(rows[i], c), i, dst++);
    }
  }
  return out;
}
double CMultioutputDerivKern::getVariance() const { return kerns[uniqueOwners[0]]->getVariance(); }
void CMultioutputDerivKern::setVariance(double val)
{
  kerns[uniqueOwners[0]]->setVariance(val);
  _propagateParamsFromOwner(uniqueOwners[0]);
}
void CMultioutputDerivKern::setInitParam() {}
void CMultioutputDerivKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(unsigned int own : uniqueOwners)
  {
    unsigned int np = kerns[own]->getNumParams();
    if(paramNo < offset + np)
    {
      kerns[own]->setParam(val, paramNo - offset);
      _propagateParamsFromOwner(own);
      return;
    }
    offset += np;
  }
}
const CKern& CMultioutputDerivKern::paramOwner(unsigned int& index) const
{
  unsigned int offset = 0;
  for(unsigned int own : uniqueOwners)
  {
    const unsigned int np = kerns[own]->getNumParams();
    if(index < offset + np)
    {
      index -= offset;
      return kerns[own]->paramOwner(index);
    }
    offset += np;
  }
  return *this;
}
double CMultioutputDerivKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  unsigned int offset = 0;
  for(unsigned int own : uniqueOwners)
  {
    unsigned int np = kerns[own]->getNumParams();
    if(paramNo < offset + np)
      return kerns[own]->getParam(paramNo - offset);
    offset += np;
  }
  return 0.0;
}
double CMultioutputDerivKern::computeElement(const CMatrix& X1, unsigned int index1,
                                             const CMatrix& X2, unsigned int index2) const
{
  CMatrix x1(1, X1.getCols()), x2(1, X2.getCols());
  for(unsigned int c = 0; c < X1.getCols(); c++) x1.setVal(X1.getVal(index1, c), 0, c);
  for(unsigned int c = 0; c < X2.getCols(); c++) x2.setVal(X2.getVal(index2, c), 0, c);
  CMatrix K(1, 1);
  compute(K, x1, x2);
  return K.getVal(0, 0);
}
double CMultioutputDerivKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CMultioutputDerivKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void CMultioutputDerivKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  K.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  for(const auto& a : g1)
  {
    if(a.first < 0) continue;
    unsigned int u1 = static_cast<unsigned int>(a.first);
    if(u1 >= kerns.size()) continue;
    for(const auto& b : g2)
    {
      if(b.first < 0) continue;
      unsigned int u2 = static_cast<unsigned int>(b.first);
      if(u2 >= kerns.size()) continue;
      if(baseOwners[u1] != baseOwners[u2]) continue;

      const CDiffKern* d1 = dynamic_cast<const CDiffKern*>(kerns[u1].get());
      const CDiffKern* d2 = dynamic_cast<const CDiffKern*>(kerns[u2].get());
      CMatrix X1sub = _extractFeatures(X, a.second, col1, kerns[u1].get());
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, kerns[u2].get());
      CMatrix Ksub(static_cast<unsigned int>(a.second.size()), static_cast<unsigned int>(b.second.size()));
      if(!d1 && !d2)
        kerns[u1]->compute(Ksub, X1sub, X2sub);
      else if(d1 && !d2)
        d1->computeDKdX(Ksub, X1sub, X2sub);
      else if(!d1 && d2)
        d2->computeDKdX2(Ksub, X1sub, X2sub);
      else
        d1->computeDK2dXdX2(Ksub, X1sub, X2sub, d2->getDimension());

      for(unsigned int i = 0; i < a.second.size(); i++)
        for(unsigned int j = 0; j < b.second.size(); j++)
          K.setVal(Ksub.getVal(i, j), a.second[i], b.second[j]);
    }
  }
}
void CMultioutputDerivKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CMultioutputDerivKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void CMultioutputDerivKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void CMultioutputDerivKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  g.zeros();
  const unsigned int col1 = _resolveCol(X);
  const unsigned int col2 = _resolveCol(X2);
  auto g1 = groupRowsByIndex(X, col1);
  auto g2 = groupRowsByIndex(X2, col2);
  std::vector<unsigned int> ownerOffsets(kerns.size(), 0);
  {
    unsigned int off = 0;
    for(unsigned int own : uniqueOwners)
    {
      ownerOffsets[own] = off;
      off += kerns[own]->getNumParams();
    }
  }
  for(const auto& a : g1)
  {
    if(a.first < 0) continue;
    unsigned int u1 = static_cast<unsigned int>(a.first);
    if(u1 >= kerns.size()) continue;
    for(const auto& b : g2)
    {
      if(b.first < 0) continue;
      unsigned int u2 = static_cast<unsigned int>(b.first);
      if(u2 >= kerns.size()) continue;
      if(baseOwners[u1] != baseOwners[u2]) continue;

      unsigned int own = baseOwners[u1];
      unsigned int np = kerns[own]->getNumParams();
      const CDiffKern* d1 = dynamic_cast<const CDiffKern*>(kerns[u1].get());
      const CDiffKern* d2 = dynamic_cast<const CDiffKern*>(kerns[u2].get());
      CMatrix X1sub = _extractFeatures(X, a.second, col1, kerns[u1].get());
      CMatrix X2sub = _extractFeatures(X2, b.second, col2, kerns[u2].get());
      CMatrix cgSub = extractSubmatrix(cvGrd, a.second, b.second);
      CMatrix gk(1, np);
      if(!d1 && !d2)
        kerns[u1]->getGradParams(gk, X1sub, X2sub, cgSub, false);
      else if(d1 && !d2)
        d1->getGradParamsDKdX(gk, X1sub, X2sub, cgSub, false);
      else if(!d1 && d2)
        d2->getGradParamsDKdX2(gk, X1sub, X2sub, cgSub, false);
      else
        d1->getGradParamsDK2dXdX2(gk, X1sub, X2sub, d2->getDimension(), cgSub, false);

      for(unsigned int p = 0; p < np; p++)
        g.addVal(gk.getVal(0, p), 0, ownerOffsets[own] + p);
    }
  }
  if(regularise) addPriorGrad(g);
}
void CMultioutputDerivKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double CMultioutputDerivKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double CMultioutputDerivKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void CMultioutputDerivKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "indexDim", indexDim);
  writeToStream(out, "numKerns", static_cast<unsigned int>(kerns.size()));
  for(unsigned int i = 0; i < kerns.size(); i++)
  {
    writeToStream(out, "baseOwner", baseOwners[i]);
    kerns[i]->toStream(out);
  }
}
void CMultioutputDerivKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  indexDim = readIntFromStream(in, "indexDim");
  unsigned int n = static_cast<unsigned int>(readIntFromStream(in, "numKerns"));
  kerns.clear();
  baseOwners.clear();
  for(unsigned int i = 0; i < n; i++)
  {
    baseOwners.push_back(static_cast<unsigned int>(readIntFromStream(in, "baseOwner")));
    kerns.emplace_back(readKernFromStream(in));
  }
  _syncFromKerns();
}

// ---------------------------------------------------------------------------
// CIP-004A Phase 6: Remaining GPy ODE kernels (ode_uy.py, ode_uyc.py,
// ode_st.py, ode_t.py).
// ---------------------------------------------------------------------------
namespace {

double odeUyElement(double dt, int idx1, int idx2,
                    double Vy, double Vu, double lsY, double lsU, double ubias)
{
  const double ly = 1.0 / lsY;
  const double lu = std::sqrt(3.0) / lsU;
  if(idx1 == 0 && idx2 == 0)
  {
    const double ad = std::fabs(dt);
    return Vu * (1.0 + lu * ad) * std::exp(-lu * ad) + ubias;
  }
  if(idx1 == 1 && idx2 == 1)
  {
    const double d = std::fabs(dt);
    const double s = lu + ly;
    const double dm = ly - lu;
    const double k1 = std::exp(-ly * d) * (2.0 * lu + ly) / (s * s);
    const double k2 = (std::exp(-lu * d) * (ly - 2.0 * lu + lu * ly * d - lu * lu * d)
                       + std::exp(-ly * d) * (2.0 * lu - ly)) / (dm * dm);
    const double k3 = std::exp(-lu * d) * ((1.0 + lu * d) / s + lu / (s * s));
    return Vu * Vy * (k1 + k2 + k3);
  }
  const double s = lu + ly;
  const double Vyu = std::sqrt(Vy * ly * 2.0);
  auto kyu3 = [&](double d) {
    return std::exp(-lu * d) / s * (1.0 + lu * (d + 1.0 / s));
  };
  auto kcros = [&](double d) {
    const double diff = lu - ly;
    const double e = std::exp(diff * d);
    const double k1c = std::exp(ly * d) / diff * (1.0 - e + lu * (d * e + (1.0 - e) / diff));
    const double k2c = std::exp(ly * d) * (1.0 / s + lu / (s * s));
    return k1c + k2c;
  };
  if(idx1 == 0 && idx2 == 1)
    return Vu * Vyu * (dt > 0.0 ? kyu3(dt) : kcros(dt));
  if(idx1 == 1 && idx2 == 0)
    return Vu * Vyu * (dt > 0.0 ? kcros(-dt) : kyu3(-dt));
  return 0.0;
}

} // namespace

// --- COdeUyKern ---
COdeUyKern::COdeUyKern() : CKern() { setInputDim(2); _init(); }
COdeUyKern::COdeUyKern(unsigned int inDim) : CKern()
{
  if(inDim != 2) throw ndlexceptions::Error("ODE_UY requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeUyKern::COdeUyKern(const CMatrix& X) : CKern()
{
  if(X.getCols() != 2) throw ndlexceptions::Error("ODE_UY requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeUyKern::COdeUyKern(const COdeUyKern& k)
  : CKern(k), varianceY(k.varianceY), varianceU(k.varianceU),
    lengthscaleY(k.lengthscaleY), lengthscaleU(k.lengthscaleU) {}
COdeUyKern::~COdeUyKern() {}

void COdeUyKern::_init()
{
  setType("ode_uy");
  setName("ODE_UY");
  setStationary(false);
  nParams = 4;
  setParamName("variance_Y", 0);
  setParamName("variance_U", 1);
  setParamName("lengthscale_Y", 2);
  setParamName("lengthscale_U", 3);
  addTransform(new CExpTransform(), 0);
  addTransform(new CExpTransform(), 1);
  addTransform(new CExpTransform(), 2);
  addTransform(new CExpTransform(), 3);
  setInitParam();
}
void COdeUyKern::setInitParam()
{
  varianceY = 1.0;
  varianceU = 3.0;
  lengthscaleY = 1.0;
  lengthscaleU = 1.0;
}
void COdeUyKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) varianceY = val;
  else if(paramNo == 1) varianceU = val;
  else if(paramNo == 2) lengthscaleY = val;
  else lengthscaleU = val;
}
double COdeUyKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) return varianceY;
  if(paramNo == 1) return varianceU;
  if(paramNo == 2) return lengthscaleY;
  return lengthscaleU;
}
double COdeUyKern::computeElement(const CMatrix& X1, unsigned int index1,
                                  const CMatrix& X2, unsigned int index2) const
{
  const double dt = X1.getVal(index1, 0) - X2.getVal(index2, 0);
  const int i1 = static_cast<int>(std::llround(X1.getVal(index1, 1)));
  const int i2 = static_cast<int>(std::llround(X2.getVal(index2, 1)));
  return odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU, 0.0);
}
double COdeUyKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void COdeUyKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void COdeUyKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void COdeUyKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void COdeUyKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void COdeUyKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void COdeUyKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  const double eps = 1e-6;
  double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const int i1 = static_cast<int>(std::llround(X.getVal(i, 1)));
    const double t1 = X.getVal(i, 0);
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      if(c == 0.0) continue;
      const int i2 = static_cast<int>(std::llround(X2.getVal(j, 1)));
      const double dt = t1 - X2.getVal(j, 0);
      const double val = odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU, 0.0);
      // dK / d(varianceY): 0 for (0,0), val/Vy for (1,1), 0.5*val/Vy for cross
      if(i1 == 1 && i2 == 1) g0 += c * val / varianceY;
      else if(i1 != i2) g0 += c * 0.5 * val / varianceY;
      // dK / d(varianceU): val / Vu for all blocks
      g1 += c * val / varianceU;
      // dK / d(lengthscaleY) and dK / d(lengthscaleU) via high-accuracy central FD
      const double hy = eps * std::max(1.0, lengthscaleY);
      const double hu = eps * std::max(1.0, lengthscaleU);
      g2 += c * (odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY + hy, lengthscaleU, 0.0)
                 - odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY - hy, lengthscaleU, 0.0)) / (2.0 * hy);
      g3 += c * (odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU + hu, 0.0)
                 - odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU - hu, 0.0)) / (2.0 * hu);
    }
  }
  g.setVal(g0, 0, 0);
  g.setVal(g1, 0, 1);
  g.setVal(g2, 0, 2);
  g.setVal(g3, 0, 3);
  if(regularise) addPriorGrad(g);
}
void COdeUyKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double COdeUyKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double COdeUyKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void COdeUyKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", nParams);
  CMatrix par(1, nParams);
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void COdeUyKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  nParams = readIntFromStream(in, "numParams");
  CMatrix par(1, nParams);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// --- COdeUycKern ---
COdeUycKern::COdeUycKern() : CKern() { setInputDim(2); _init(); }
COdeUycKern::COdeUycKern(unsigned int inDim) : CKern()
{
  if(inDim != 2) throw ndlexceptions::Error("ODE_UYC requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeUycKern::COdeUycKern(const CMatrix& X) : CKern()
{
  if(X.getCols() != 2) throw ndlexceptions::Error("ODE_UYC requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeUycKern::COdeUycKern(const COdeUycKern& k)
  : CKern(k), varianceY(k.varianceY), varianceU(k.varianceU),
    lengthscaleY(k.lengthscaleY), lengthscaleU(k.lengthscaleU), ubias(k.ubias) {}
COdeUycKern::~COdeUycKern() {}

void COdeUycKern::_init()
{
  setType("ode_uyc");
  setName("ODE_UYC");
  setStationary(false);
  nParams = 5;
  setParamName("variance_Y", 0);
  setParamName("variance_U", 1);
  setParamName("lengthscale_Y", 2);
  setParamName("lengthscale_U", 3);
  setParamName("ubias", 4);
  for(unsigned int p = 0; p < 5; p++)
    addTransform(new CExpTransform(), p);
  setInitParam();
}
void COdeUycKern::setInitParam()
{
  varianceY = 1.0;
  varianceU = 3.0;
  lengthscaleY = 1.0;
  lengthscaleU = 1.0;
  ubias = 1.0;
}
void COdeUycKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) varianceY = val;
  else if(paramNo == 1) varianceU = val;
  else if(paramNo == 2) lengthscaleY = val;
  else if(paramNo == 3) lengthscaleU = val;
  else ubias = val;
}
double COdeUycKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) return varianceY;
  if(paramNo == 1) return varianceU;
  if(paramNo == 2) return lengthscaleY;
  if(paramNo == 3) return lengthscaleU;
  return ubias;
}
double COdeUycKern::computeElement(const CMatrix& X1, unsigned int index1,
                                   const CMatrix& X2, unsigned int index2) const
{
  const double dt = X1.getVal(index1, 0) - X2.getVal(index2, 0);
  const int i1 = static_cast<int>(std::llround(X1.getVal(index1, 1)));
  const int i2 = static_cast<int>(std::llround(X2.getVal(index2, 1)));
  return odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU, ubias);
}
double COdeUycKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void COdeUycKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void COdeUycKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void COdeUycKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void COdeUycKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void COdeUycKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void COdeUycKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  const double eps = 1e-6;
  double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const int i1 = static_cast<int>(std::llround(X.getVal(i, 1)));
    const double t1 = X.getVal(i, 0);
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      const double c = cvGrd.getVal(i, j);
      if(c == 0.0) continue;
      const int i2 = static_cast<int>(std::llround(X2.getVal(j, 1)));
      const double dt = t1 - X2.getVal(j, 0);
      const double val0 = odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU, 0.0);
      if(i1 == 1 && i2 == 1) g0 += c * val0 / varianceY;
      else if(i1 != i2) g0 += c * 0.5 * val0 / varianceY;
      g1 += c * val0 / varianceU;
      const double hy = eps * std::max(1.0, lengthscaleY);
      const double hu = eps * std::max(1.0, lengthscaleU);
      g2 += c * (odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY + hy, lengthscaleU, 0.0)
                 - odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY - hy, lengthscaleU, 0.0)) / (2.0 * hy);
      g3 += c * (odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU + hu, 0.0)
                 - odeUyElement(dt, i1, i2, varianceY, varianceU, lengthscaleY, lengthscaleU - hu, 0.0)) / (2.0 * hu);
      if(i1 == 0 && i2 == 0) g4 += c;
    }
  }
  g.setVal(g0, 0, 0);
  g.setVal(g1, 0, 1);
  g.setVal(g2, 0, 2);
  g.setVal(g3, 0, 3);
  g.setVal(g4, 0, 4);
  if(regularise) addPriorGrad(g);
}
void COdeUycKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double COdeUycKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double COdeUycKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void COdeUycKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", nParams);
  CMatrix par(1, nParams);
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void COdeUycKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  nParams = readIntFromStream(in, "numParams");
  CMatrix par(1, nParams);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// --- COdeStKern ---
COdeStKern::COdeStKern() : CKern() { setInputDim(3); _init(); }
COdeStKern::COdeStKern(unsigned int inDim) : CKern()
{
  if(inDim != 3) throw ndlexceptions::Error("ODE_st requires input_dim == 3");
  setInputDim(3);
  _init();
}
COdeStKern::COdeStKern(const CMatrix& X) : CKern()
{
  if(X.getCols() != 3) throw ndlexceptions::Error("ODE_st requires input_dim == 3");
  setInputDim(3);
  _init();
}
COdeStKern::COdeStKern(const COdeStKern& k)
  : CKern(k), a(k.a), b(k.b), c(k.c),
    varianceYt(k.varianceYt), varianceYx(k.varianceYx),
    lengthscaleYt(k.lengthscaleYt), lengthscaleYx(k.lengthscaleYx) {}
COdeStKern::~COdeStKern() {}

void COdeStKern::_init()
{
  setType("ode_st");
  setName("ODE_st");
  setStationary(false);
  nParams = 7;
  setParamName("a", 0);
  setParamName("b", 1);
  setParamName("c", 2);
  setParamName("variance_Yt", 3);
  setParamName("variance_Yx", 4);
  setParamName("lengthscale_Yt", 5);
  setParamName("lengthscale_Yx", 6);
  for(unsigned int p = 0; p < 7; p++)
    addTransform(new CExpTransform(), p);
  setInitParam();
}
void COdeStKern::setInitParam()
{
  a = 1.0; b = 1.0; c = 1.0;
  varianceYt = 1.5; varianceYx = 3.0;
  lengthscaleYt = 1.5; lengthscaleYx = 1.5;
}
void COdeStKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) a = val;
  else if(paramNo == 1) b = val;
  else if(paramNo == 2) c = val;
  else if(paramNo == 3) varianceYt = val;
  else if(paramNo == 4) varianceYx = val;
  else if(paramNo == 5) lengthscaleYt = val;
  else lengthscaleYx = val;
}
double COdeStKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) return a;
  if(paramNo == 1) return b;
  if(paramNo == 2) return c;
  if(paramNo == 3) return varianceYt;
  if(paramNo == 4) return varianceYx;
  if(paramNo == 5) return lengthscaleYt;
  return lengthscaleYx;
}
double COdeStKern::computeElement(const CMatrix& X1, unsigned int index1,
                                  const CMatrix& X2, unsigned int index2) const
{
  const double dt = X1.getVal(index1, 0) - X2.getVal(index2, 0);
  const double dx = X1.getVal(index1, 1) - X2.getVal(index2, 1);
  const double td = dt * dt;
  const double xd = dx * dx;
  const int i1 = static_cast<int>(std::llround(X1.getVal(index1, 2)));
  const int i2 = static_cast<int>(std::llround(X2.getVal(index2, 2)));
  const double lyt = 1.0 / (2.0 * lengthscaleYt);
  const double lyx = 1.0 / (2.0 * lengthscaleYx);
  const double kyy = std::exp(-lyt * td - lyx * xd);
  const double vv = varianceYt * varianceYx;
  const double k1 = 2.0 * lyt - 4.0 * lyt * lyt * td;
  const double k2 = 4.0 * lyx * lyx * xd - 2.0 * lyx;
  const double k3 = 12.0 * lyx * lyx - 48.0 * xd * lyx * lyx * lyx + 16.0 * xd * xd * lyx * lyx * lyx * lyx;
  const double k4 = 2.0 * lyt * dt;
  if(i1 == 0 && i2 == 0) return vv * kyy;
  if(i1 == 0 && i2 == 1) return (-a * k2 + b * k4 + c) * vv * kyy;
  if(i1 == 1 && i2 == 1) return (b * b * k1 - 2.0 * a * c * k2 + a * a * k3 + c * c) * vv * kyy;
  if(i1 == 1 && i2 == 0) return (-a * k2 - b * k4 + c) * vv * kyy;
  return 0.0;
}
double COdeStKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void COdeStKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void COdeStKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void COdeStKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void COdeStKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void COdeStKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void COdeStKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  const double lyt = 1.0 / (2.0 * lengthscaleYt);
  const double lyx = 1.0 / (2.0 * lengthscaleYx);
  const double dlyt_dlt = -0.5 / (lengthscaleYt * lengthscaleYt);
  const double dlyx_dlx = -0.5 / (lengthscaleYx * lengthscaleYx);
  const double vv = varianceYt * varianceYx;
  double ga = 0.0, gb = 0.0, gc = 0.0, gvt = 0.0, gvx = 0.0, glt = 0.0, glx = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const int i1 = static_cast<int>(std::llround(X.getVal(i, 2)));
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      const double w = cvGrd.getVal(i, j);
      if(w == 0.0) continue;
      const int i2 = static_cast<int>(std::llround(X2.getVal(j, 2)));
      const double dt = X.getVal(i, 0) - X2.getVal(j, 0);
      const double dx = X.getVal(i, 1) - X2.getVal(j, 1);
      const double td = dt * dt;
      const double xd = dx * dx;
      const double kyy = std::exp(-lyt * td - lyx * xd);
      const double k1 = 2.0 * lyt - 4.0 * lyt * lyt * td;
      const double dk1 = 2.0 - 8.0 * lyt * td;
      const double k2 = 4.0 * lyx * lyx * xd - 2.0 * lyx;
      const double dk2 = 8.0 * lyx * xd - 2.0;
      const double lyx2 = lyx * lyx;
      const double k3 = 12.0 * lyx2 - 48.0 * xd * lyx2 * lyx + 16.0 * xd * xd * lyx2 * lyx2;
      const double dk3 = 24.0 * lyx - 144.0 * xd * lyx2 + 64.0 * xd * xd * lyx2 * lyx;
      const double k4 = 2.0 * lyt * dt;
      const double dk4 = 2.0 * dt;

      double poly = 0.0, dpa = 0.0, dpb = 0.0, dpc = 0.0, dplyt = 0.0, dplyx = 0.0;
      if(i1 == 0 && i2 == 0)
      {
        poly = 1.0;
      }
      else if(i1 == 0 && i2 == 1)
      {
        poly = -a * k2 + b * k4 + c;
        dpa = -k2; dpb = k4; dpc = 1.0;
        dplyt = b * dk4; dplyx = -a * dk2;
      }
      else if(i1 == 1 && i2 == 1)
      {
        poly = b * b * k1 - 2.0 * a * c * k2 + a * a * k3 + c * c;
        dpa = -2.0 * c * k2 + 2.0 * a * k3;
        dpb = 2.0 * b * k1;
        dpc = -2.0 * a * k2 + 2.0 * c;
        dplyt = b * b * dk1;
        dplyx = -2.0 * a * c * dk2 + a * a * dk3;
      }
      else if(i1 == 1 && i2 == 0)
      {
        poly = -a * k2 - b * k4 + c;
        dpa = -k2; dpb = -k4; dpc = 1.0;
        dplyt = -b * dk4; dplyx = -a * dk2;
      }
      const double wk = w * kyy;
      ga += wk * vv * dpa;
      gb += wk * vv * dpb;
      gc += wk * vv * dpc;
      gvt += wk * varianceYx * poly;
      gvx += wk * varianceYt * poly;
      glt += wk * vv * (dplyt - td * poly) * dlyt_dlt;
      glx += wk * vv * (dplyx - xd * poly) * dlyx_dlx;
    }
  }
  g.setVal(ga, 0, 0);
  g.setVal(gb, 0, 1);
  g.setVal(gc, 0, 2);
  g.setVal(gvt, 0, 3);
  g.setVal(gvx, 0, 4);
  g.setVal(glt, 0, 5);
  g.setVal(glx, 0, 6);
  if(regularise) addPriorGrad(g);
}
void COdeStKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double COdeStKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double COdeStKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void COdeStKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", nParams);
  CMatrix par(1, nParams);
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void COdeStKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  nParams = readIntFromStream(in, "numParams");
  CMatrix par(1, nParams);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// --- COdeTKern ---
COdeTKern::COdeTKern() : CKern() { setInputDim(2); _init(); }
COdeTKern::COdeTKern(unsigned int inDim) : CKern()
{
  if(inDim != 2) throw ndlexceptions::Error("ODE_t requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeTKern::COdeTKern(const CMatrix& X) : CKern()
{
  if(X.getCols() != 2) throw ndlexceptions::Error("ODE_t requires input_dim == 2");
  setInputDim(2);
  _init();
}
COdeTKern::COdeTKern(const COdeTKern& k)
  : CKern(k), a(k.a), c(k.c), varianceYt(k.varianceYt), lengthscaleYt(k.lengthscaleYt), ubias(k.ubias) {}
COdeTKern::~COdeTKern() {}

void COdeTKern::_init()
{
  setType("ode_t");
  setName("ODE_t");
  setStationary(false);
  nParams = 5;
  setParamName("a", 0);
  setParamName("c", 1);
  setParamName("variance_Yt", 2);
  setParamName("lengthscale_Yt", 3);
  setParamName("ubias", 4);
  for(unsigned int p = 0; p < 5; p++)
    addTransform(new CExpTransform(), p);
  setInitParam();
}
void COdeTKern::setInitParam()
{
  a = 1.0; c = 1.0;
  varianceYt = 3.0; lengthscaleYt = 1.5; ubias = 1.0;
}
void COdeTKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) a = val;
  else if(paramNo == 1) c = val;
  else if(paramNo == 2) varianceYt = val;
  else if(paramNo == 3) lengthscaleYt = val;
  else ubias = val;
}
double COdeTKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  if(paramNo == 0) return a;
  if(paramNo == 1) return c;
  if(paramNo == 2) return varianceYt;
  if(paramNo == 3) return lengthscaleYt;
  return ubias;
}
double COdeTKern::computeElement(const CMatrix& X1, unsigned int index1,
                                 const CMatrix& X2, unsigned int index2) const
{
  const double dt = X1.getVal(index1, 0) - X2.getVal(index2, 0);
  const double td = dt * dt;
  const int i1 = static_cast<int>(std::llround(X1.getVal(index1, 1)));
  const int i2 = static_cast<int>(std::llround(X2.getVal(index2, 1)));
  const double lyt = 1.0 / (2.0 * lengthscaleYt);
  const double kyy = std::exp(-lyt * td);
  const double k1 = 2.0 * lyt - 4.0 * lyt * lyt * td;
  const double k4 = 2.0 * lyt * dt;
  if(i1 == 0 && i2 == 0) return varianceYt * kyy;
  if(i1 == 0 && i2 == 1) return (k4 + 1.0) * varianceYt * kyy;
  if(i1 == 1 && i2 == 1) return (k1 + 1.0) * varianceYt * kyy + ubias;
  if(i1 == 1 && i2 == 0) return (-k4 + 1.0) * varianceYt * kyy;
  return 0.0;
}
double COdeTKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void COdeTKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
void COdeTKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      K.setVal(computeElement(X, i, X2, j), i, j);
}
void COdeTKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void COdeTKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X2));
  if(!addG) gX.zeros();
}
void COdeTKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  if(!addG) gX.zeros();
}
void COdeTKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  const double lyt = 1.0 / (2.0 * lengthscaleYt);
  const double dlyt_dlt = -0.5 / (lengthscaleYt * lengthscaleYt);
  double gvt = 0.0, glt = 0.0, gub = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const int i1 = static_cast<int>(std::llround(X.getVal(i, 1)));
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      const double w = cvGrd.getVal(i, j);
      if(w == 0.0) continue;
      const int i2 = static_cast<int>(std::llround(X2.getVal(j, 1)));
      const double dt = X.getVal(i, 0) - X2.getVal(j, 0);
      const double td = dt * dt;
      const double kyy = std::exp(-lyt * td);
      const double k1 = 2.0 * lyt - 4.0 * lyt * lyt * td;
      const double dk1 = 2.0 - 8.0 * lyt * td;
      const double k4 = 2.0 * lyt * dt;
      const double dk4 = 2.0 * dt;
      double poly = 0.0, dplyt = 0.0;
      if(i1 == 0 && i2 == 0) { poly = 1.0; }
      else if(i1 == 0 && i2 == 1) { poly = k4 + 1.0; dplyt = dk4; }
      else if(i1 == 1 && i2 == 1) { poly = k1 + 1.0; dplyt = dk1; gub += w; }
      else if(i1 == 1 && i2 == 0) { poly = -k4 + 1.0; dplyt = -dk4; }
      gvt += w * kyy * poly;
      glt += w * varianceYt * kyy * (dplyt - td * poly) * dlyt_dlt;
    }
  }
  g.setVal(0.0, 0, 0);
  g.setVal(0.0, 0, 1);
  g.setVal(gvt, 0, 2);
  g.setVal(glt, 0, 3);
  g.setVal(gub, 0, 4);
  if(regularise) addPriorGrad(g);
}
void COdeTKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
double COdeTKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(0, index);
}
double COdeTKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(0, index);
}
void COdeTKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", nParams);
  CMatrix par(1, nParams);
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void COdeTKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  nParams = readIntFromStream(in, "numParams");
  CMatrix par(1, nParams);
  par.fromStream(in);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// CIP-004A Phase 2: GPy spectral periodic kernels (GPy periodic.py).
// Value path (K, Kdiag), analytic parameter gradients (port of GPy's update_gradients_full) and
// input gradients (an addition over GPy). Checked by finite differences in testGpyPhase2Kern and
// against GPy in python/tests/test_cip004a_phase2_gpy_parity.py.
// ---------------------------------------------------------------------------
namespace {

// Dense row-major matrix for the periodic spectral algebra.
struct PDense
{
  unsigned int rows, cols;
  std::vector<double> v;
  PDense(unsigned int r, unsigned int c) : rows(r), cols(c), v(static_cast<size_t>(r) * c, 0.0) {}
  double& at(unsigned int i, unsigned int j) { return v[static_cast<size_t>(i) * cols + j]; }
  double at(unsigned int i, unsigned int j) const { return v[static_cast<size_t>(i) * cols + j]; }
};

// A (n x k) * B (k x m)
PDense pdMul(const PDense& A, const PDense& B)
{
  PDense C(A.rows, B.cols);
  for(unsigned int i = 0; i < A.rows; i++)
    for(unsigned int p = 0; p < A.cols; p++)
      for(unsigned int j = 0; j < B.cols; j++)
        C.at(i, j) += A.at(i, p) * B.at(p, j);
  return C;
}

// A (n x k) * B^T with B (m x k)
PDense pdMulT(const PDense& A, const PDense& B)
{
  PDense C(A.rows, B.rows);
  for(unsigned int i = 0; i < A.rows; i++)
    for(unsigned int j = 0; j < B.rows; j++)
    {
      double s = 0.0;
      for(unsigned int p = 0; p < A.cols; p++)
        s += A.at(i, p) * B.at(j, p);
      C.at(i, j) = s;
    }
  return C;
}

// GPy _cos_factorization: sum_j amp_kj cos(phase_kj) + i sum_j amp_kj sin(phase_kj) = r_k exp(i psi_k).
// psi = atan2(r2, r1) agrees with GPy's arctan form modulo 2 pi, which leaves every cos/sin of psi unchanged.
void cosFactor(const PDense& amp, const PDense& phase, vector<double>& r, vector<double>& psi)
{
  r.assign(amp.rows, 0.0);
  psi.assign(amp.rows, 0.0);
  for(unsigned int k = 0; k < amp.rows; k++)
  {
    double r1 = 0.0, r2 = 0.0;
    for(unsigned int j = 0; j < amp.cols; j++)
    {
      r1 += amp.at(k, j) * cos(phase.at(k, j));
      r2 += amp.at(k, j) * sin(phase.at(k, j));
    }
    r[k] = sqrt(r1 * r1 + r2 * r2);
    psi[k] = atan2(r2, r1);
  }
}

// GPy _int_computation: G_kl = r1_k r2_l / 2 * I_kl, where I_kl is the integral over [lower, upper]
// of cos(om1_k x + ph1_k) cos(om2_l x + ph2_l) (sum/difference split), falling back to the
// alternative closed form where the general formula is NaN (equal frequencies).
PDense intComp(const vector<double>& r1, const vector<double>& om1, const vector<double>& ph1,
               const vector<double>& r2, const vector<double>& om2, const vector<double>& ph2,
               double lower, double upper)
{
  PDense G(static_cast<unsigned int>(r1.size()), static_cast<unsigned int>(r2.size()));
  for(size_t i = 0; i < r1.size(); i++)
    for(size_t j = 0; j < r2.size(); j++)
    {
      const double sp = om1[i] + om2[j];
      const double sm = om1[i] - om2[j];
      const double pp = ph1[i] + ph2[j];
      const double pm = ph1[i] - ph2[j];
      const double plusPart = 1.0 / sp * (sin(sp * upper + pp) - sin(sp * lower + pp));
      const double minusPart = 1.0 / sm * (sin(sm * upper + pm) - sin(sm * lower + pm));
      const double gint1 = plusPart + minusPart;
      const double gint2 = plusPart + cos(pm) * (upper - lower);
      const double gint = std::isnan(gint1) ? gint2 : gint1;
      G.at(static_cast<unsigned int>(i), static_cast<unsigned int>(j)) = r1[i] * r2[j] / 2.0 * gint;
    }
  return G;
}

// GPy IPPprim and IPPint (integration-by-parts terms of dGint/dperiod), with the GPy fallbacks:
// IPPprim uses the second form when the first is NaN or inf; IPPint uses the second when the first is NaN.
void ippTerms(const vector<double>& om, const vector<double>& ph,
              const vector<double>& om1, const vector<double>& ph1,
              double lower, double upper, PDense& prim, PDense& integ)
{
  prim = PDense(static_cast<unsigned int>(om.size()), static_cast<unsigned int>(om1.size()));
  integ = prim;
  for(size_t i = 0; i < om.size(); i++)
    for(size_t j = 0; j < om1.size(); j++)
    {
      const double sp = om[i] + om1[j];
      const double sm = om[i] - om1[j];
      const double pp = ph[i] + ph1[j];
      const double pm = ph[i] - ph1[j];
      const double isp = 1.0 / sp;
      const double ism = 1.0 / sm;
      const double isp2 = 1.0 / (sp * sp);
      const double ism2 = 1.0 / (sm * sm);
      const unsigned int ii = static_cast<unsigned int>(i), jj = static_cast<unsigned int>(j);

      double p1 = upper * (isp * cos(sp * upper + pp - 0.5 * M_PI) + ism * cos(sm * upper + pm - 0.5 * M_PI));
      p1 -= lower * (isp * cos(sp * lower + pp - 0.5 * M_PI) + ism * cos(sm * lower + pm - 0.5 * M_PI));
      double p2 = upper * (isp * cos(sp * upper + pp - 0.5 * M_PI) + upper * cos(pm));
      p2 -= lower * (isp * cos(sp * lower + pp - 0.5 * M_PI) + lower * cos(pm));
      prim.at(ii, jj) = std::isfinite(p1) ? p1 : p2;

      double i1 = isp2 * cos(sp * upper + pp - M_PI) + ism2 * cos(sm * upper + pm - M_PI);
      i1 -= isp2 * cos(sp * lower + pp - M_PI) + ism2 * cos(sm * lower + pm - M_PI);
      double i2 = isp2 * cos(sp * upper + pp - M_PI) + 0.5 * upper * upper * cos(pm);
      i2 -= isp2 * cos(sp * lower + pp - M_PI) + 0.5 * lower * lower * cos(pm);
      integ.at(ii, jj) = std::isnan(i1) ? i2 : i1;
    }
}

// Basis derivatives at the lower limit: row m holds F^(m)_k(lower) = omega_k^m cos(omega_k lower + phi_k + m pi/2).
vector<vector<double>> lowerDerivs(const vector<double>& om, const vector<double>& ph, double lower, unsigned int M)
{
  vector<vector<double>> F(M, vector<double>(om.size()));
  for(unsigned int m = 0; m < M; m++)
    for(size_t k = 0; k < om.size(); k++)
      F[m][k] = pow(om[k], m) * cos(om[k] * lower + ph[k] + 0.5 * M_PI * m);
  return F;
}

// d/dperiod of F^(m)_k(lower). With omega = 2 pi n / period and theta = omega lower + phi + m pi/2:
// d/dperiod [omega^m cos theta] = -(m omega^m / period) cos theta + (lower omega^(m+1) / period) sin theta.
vector<vector<double>> lowerDerivsDPeriod(const vector<double>& om, const vector<double>& ph, double lower,
                                          double period, unsigned int M)
{
  vector<vector<double>> dF(M, vector<double>(om.size()));
  for(unsigned int m = 0; m < M; m++)
    for(size_t k = 0; k < om.size(); k++)
    {
      const double theta = om[k] * lower + ph[k] + 0.5 * M_PI * m;
      dF[m][k] = -(m * pow(om[k], m) / period) * cos(theta)
                 + (lower * pow(om[k], m + 1) / period) * sin(theta);
    }
  return dF;
}

}  // namespace

// Shared machinery. The Gram matrix and its derivatives are built from the family hooks; the
// spectral integrals are the GPy _int_computation / IPP forms applied to the J-term factorisation.
CPeriodicSpectralKern::CPeriodicSpectralKern(unsigned int inDim, unsigned int nFreqIn, double lowerIn,
                                             double upperIn, const char* family)
  : CKern(), nFreq(nFreqIn), lower(lowerIn), upper(upperIn), variance(1.0), lengthscale(1.0), period(2.0*M_PI)
{
  const std::string name(family);
  if(inDim != 1)
    throw ndlexceptions::Error(name + " is defined for input_dim == 1 (GPy).");
  if(nFreq < 1)
    throw ndlexceptions::Error(name + " requires n_freq >= 1.");
  if(!(upper > lower))
    throw ndlexceptions::Error(name + " requires upper > lower.");
}
CPeriodicSpectralKern::CPeriodicSpectralKern(const CPeriodicSpectralKern& kern)
  : CKern(kern), nFreq(kern.nFreq), lower(kern.lower), upper(kern.upper),
    variance(kern.variance), lengthscale(kern.lengthscale), period(kern.period),
    basisOmega(kern.basisOmega), basisPhase(kern.basisPhase), Ginv(kern.Ginv)
{
  // CKern's copy does not carry the transforms; restore the three positive transforms.
  clearTransforms();
  addTransform(CTransform::defaultPositive(), 0);
  addTransform(CTransform::defaultPositive(), 1);
  addTransform(CTransform::defaultPositive(), 2);
}
CPeriodicSpectralKern::~CPeriodicSpectralKern()
{
}
void CPeriodicSpectralKern::_initSpectral(const std::string& type, const std::string& name)
{
  nParams = 3;
  setType(type);
  setName(name);
  setStationary(false);
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  setParamName("lengthscale", 1);
  setParamName("period", 2);
  addTransform(CTransform::defaultPositive(), 0);
  addTransform(CTransform::defaultPositive(), 1);
  addTransform(CTransform::defaultPositive(), 2);
  _updateGram();
}
void CPeriodicSpectralKern::_updateGram()
{
  const unsigned int nB = 2*nFreq;
  basisOmega.assign(nB, 0.0);
  basisPhase.assign(nB, 0.0);
  for(unsigned int k = 0; k < nB; k++)
  {
    // Frequency index m = floor(k/2)+1, cos/sin pair per frequency (GPy basis_omega / basis_phi).
    const unsigned int m = k/2 + 1;
    basisOmega[k] = 2.0*M_PI*static_cast<double>(m)/period;
    basisPhase[k] = (k%2 == 0) ? -0.5*M_PI : 0.0;
  }
  const unsigned int J = _gramColumns();
  PDense amp(nB, J), phase(nB, J);
  for(unsigned int k = 0; k < nB; k++)
    for(unsigned int j = 0; j < J; j++)
    {
      amp.at(k, j) = _coef(lengthscale, j) * pow(basisOmega[k], j);
      phase.at(k, j) = basisPhase[k] + 0.5 * M_PI * j;
    }
  vector<double> r, psi;
  cosFactor(amp, phase, r, psi);
  PDense Gint = intComp(r, basisOmega, psi, r, basisOmega, psi, lower, upper);
  const unsigned int M = _boundaryOrders();
  vector<vector<double>> F = lowerDerivs(basisOmega, basisPhase, lower, M);
  CMatrix G(nB, nB);
  for(unsigned int k = 0; k < nB; k++)
    for(unsigned int l = 0; l < nB; l++)
    {
      double bnd = 0.0;
      for(unsigned int m = 0; m < M; m++)
        for(unsigned int n = 0; n < M; n++)
          bnd += _boundaryWeight(lengthscale, m, n) * F[m][k] * F[n][l];
      G.setVal((_gramScale(lengthscale) * Gint.at(k, l) + bnd) / variance, k, l);
    }
  Ginv = inv(G);
}
// dG/dtheta for theta = lengthscale (index 1) or period (index 2), including the 1/variance factor,
// so that dK = F (-Ginv dG Ginv) F2^T plus, for the period, the basis-derivative terms.
void CPeriodicSpectralKern::_gramDerivative(unsigned int index, CMatrix& dGOut) const
{
  const unsigned int nB = 2*nFreq;
  const unsigned int J = _gramColumns();
  const unsigned int M = _boundaryOrders();
  const vector<double>& om = basisOmega;
  const vector<double>& ph = basisPhase;
  const double ell = lengthscale;

  PDense amp(nB, J), phase(nB, J);
  for(unsigned int k = 0; k < nB; k++)
    for(unsigned int j = 0; j < J; j++)
    {
      amp.at(k, j) = _coef(ell, j) * pow(om[k], j);
      phase.at(k, j) = ph[k] + 0.5 * M_PI * j;
    }
  vector<double> r, psi;
  cosFactor(amp, phase, r, psi);
  PDense Gint = intComp(r, om, psi, r, om, psi, lower, upper);
  vector<vector<double>> F = lowerDerivs(om, ph, lower, M);

  PDense dG(nB, nB);
  if(index == 1)
  {
    // d amp_j / d lengthscale = dcoef_j(lengthscale) omega^j, with the same phases.
    PDense damp(nB, J);
    for(unsigned int k = 0; k < nB; k++)
      for(unsigned int j = 0; j < J; j++)
        damp.at(k, j) = _dcoef(ell, j) * pow(om[k], j);
    vector<double> r1, psi1;
    cosFactor(damp, phase, r1, psi1);
    PDense T = intComp(r1, om, psi1, r, om, psi, lower, upper);
    for(unsigned int k = 0; k < nB; k++)
      for(unsigned int l = 0; l < nB; l++)
      {
        const double dGintLen = T.at(k, l) + T.at(l, k);
        double bnd = 0.0;
        for(unsigned int m = 0; m < M; m++)
          for(unsigned int n = 0; n < M; n++)
            bnd += _dBoundaryWeight(ell, m, n) * F[m][k] * F[n][l];
        dG.at(k, l) = (_dGramScale(ell) * Gint.at(k, l) + _gramScale(ell) * dGintLen + bnd) / variance;
      }
  }
  else
  {
    // Period: d amp_j / d period = -coef_j omega^(j+1) / period with phases phi + (j+1) pi/2 (first
    // factor), and -j coef_j omega^j / period with phases phi + j pi/2 for j >= 1 (second factor).
    PDense dAmp(nB, J), dPhase(nB, J);
    for(unsigned int k = 0; k < nB; k++)
      for(unsigned int j = 0; j < J; j++)
      {
        dAmp.at(k, j) = -_coef(ell, j) * pow(om[k], j + 1) / period;
        dPhase.at(k, j) = ph[k] + 0.5 * M_PI * (j + 1);
      }
    vector<double> rP, psiP;
    cosFactor(dAmp, dPhase, rP, psiP);
    PDense prim(nB, nB), integ(nB, nB);
    ippTerms(om, psi, om, psiP, lower, upper, prim, integ);
    PDense Ssum(nB, nB);
    for(unsigned int k = 0; k < nB; k++)
      for(unsigned int l = 0; l < nB; l++)
        Ssum.at(k, l) = r[k] * rP[l] / 2.0 * (prim.at(k, l) - integ.at(k, l));
    if(J > 1)
    {
      PDense dAmp2(nB, J - 1), dPhase2(nB, J - 1);
      for(unsigned int k = 0; k < nB; k++)
        for(unsigned int j = 1; j < J; j++)
        {
          dAmp2.at(k, j - 1) = -static_cast<double>(j) * _coef(ell, j) * pow(om[k], j) / period;
          dPhase2.at(k, j - 1) = ph[k] + 0.5 * M_PI * j;
        }
      vector<double> r2, psi2;
      cosFactor(dAmp2, dPhase2, r2, psi2);
      PDense T = intComp(r2, om, psi2, r, om, psi, lower, upper);
      for(unsigned int k = 0; k < nB; k++)
        for(unsigned int l = 0; l < nB; l++)
          Ssum.at(k, l) += T.at(k, l);
    }
    vector<vector<double>> dF = lowerDerivsDPeriod(om, ph, lower, period, M);
    for(unsigned int k = 0; k < nB; k++)
      for(unsigned int l = 0; l < nB; l++)
      {
        const double dGintPer = Ssum.at(k, l) + Ssum.at(l, k);
        double bnd = 0.0;
        for(unsigned int m = 0; m < M; m++)
          for(unsigned int n = 0; n < M; n++)
            bnd += _boundaryWeight(ell, m, n) * (dF[m][k] * F[n][l] + F[m][k] * dF[n][l]);
        dG.at(k, l) = (_gramScale(ell) * dGintPer + bnd) / variance;
      }
  }
  for(unsigned int k = 0; k < nB; k++)
    for(unsigned int l = 0; l < nB; l++)
      dGOut.setVal(dG.at(k, l), k, l);
}
double CPeriodicSpectralKern::getVariance() const
{
  return variance;
}
void CPeriodicSpectralKern::setVariance(double val)
{
  setParam(val, 0);
}
void CPeriodicSpectralKern::setInitParam()
{
  variance = 1.0;
  lengthscale = 1.0;
  period = 2.0*M_PI;
  _updateGram();
}
void CPeriodicSpectralKern::setParam(double val, unsigned int paramNum)
{
  if(paramNum > 2)
    throw ndlexceptions::Error("Periodic kernel: parameter index out of range.");
  if(!(val > 0.0))
    throw ndlexceptions::Error("Periodic kernel parameters must be positive.");
  switch(paramNum)
  {
    case 0: variance = val; break;
    case 1: lengthscale = val; break;
    default: period = val; break;
  }
  _updateGram();
}
double CPeriodicSpectralKern::getParam(unsigned int paramNum) const
{
  switch(paramNum)
  {
    case 0: return variance;
    case 1: return lengthscale;
    case 2: return period;
    default: throw ndlexceptions::Error("Periodic kernel: parameter index out of range.");
  }
}
double CPeriodicSpectralKern::_input(const CMatrix& X, unsigned int row) const
{
  if(activeDims.size() != 1)
    throw ndlexceptions::Error("Periodic kernel: expects exactly one active dimension.");
  const unsigned int col = activeDims[0];
  if(col >= X.getCols())
    throw ndlexceptions::Error("Periodic kernel: input column out of range of X.");
  return X.getVal(row, col);
}
void CPeriodicSpectralKern::_basisRow(double x, std::vector<double>& F) const
{
  const unsigned int nB = 2*nFreq;
  F.resize(nB);
  for(unsigned int k=0; k<nB; k++)
    F[k] = cos(basisOmega[k]*x + basisPhase[k]);
}
double CPeriodicSpectralKern::computeElement(const CMatrix& X1, unsigned int index1,
                                             const CMatrix& X2, unsigned int index2) const
{
  std::vector<double> F1, F2;
  _basisRow(_input(X1, index1), F1);
  _basisRow(_input(X2, index2), F2);
  const unsigned int nB = 2*nFreq;
  double s = 0.0;
  for(unsigned int p=0; p<nB; p++)
    for(unsigned int q=0; q<nB; q++)
      s += F1[p]*Ginv.getVal(p, q)*F2[q];
  return s;
}
double CPeriodicSpectralKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return computeElement(X, index, X, index);
}
void CPeriodicSpectralKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows()==X.getRows());
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  const unsigned int nB = 2*nFreq;
  std::vector<double> F;
  // A = F(X) Ginv, one row per point of X; K = A F(X2)^T.
  CMatrix A(X.getRows(), nB);
  for(unsigned int i=0; i<X.getRows(); i++)
  {
    _basisRow(_input(X, i), F);
    for(unsigned int q=0; q<nB; q++)
    {
      double s = 0.0;
      for(unsigned int p=0; p<nB; p++)
        s += F[p]*Ginv.getVal(p, q);
      A.setVal(s, i, q);
    }
  }
  for(unsigned int j=0; j<X2.getRows(); j++)
  {
    _basisRow(_input(X2, j), F);
    for(unsigned int i=0; i<X.getRows(); i++)
    {
      double s = 0.0;
      for(unsigned int q=0; q<nB; q++)
        s += A.getVal(i, q)*F[q];
      K.setVal(s, i, j);
    }
  }
}
void CPeriodicSpectralKern::compute(CMatrix& K, const CMatrix& X) const
{
  compute(K, X, X);
  K.setSymmetric(true);
}
// Input gradients (CIP-004A Phase 2). K(x, x') = F(x) Ginv F(x')^T with F_p(x) = cos(omega_p x + phi_p),
// so dF_p/dx = -omega_p sin(omega_p x + phi_p). Only the active input column enters the kernel, so the
// gradient is zero in every other column. GPy 1.16rc2 defines no input gradient for periodic kernels;
// this is an addition, checked against finite differences in testGpyPhase2Kern.
void CPeriodicSpectralKern::getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(g.getRows() == X2.getRows());
  DIMENSIONMATCH(g.getCols() == X2.getCols());
  DIMENSIONMATCH(X.getCols() == X2.getCols());
  BOUNDCHECK(pointNo < X.getRows());
  const unsigned int nB = 2*nFreq;
  const double x = _input(X, pointNo);
  const unsigned int col = activeDims[0];

  // dK(x, x2_k)/dx = sum_pq dF_p(x) Ginv_pq F_q(x2_k) = sum_q dFG_q F_q(x2_k), with dFG = dF^T Ginv.
  vector<double> dF(nB), dFG(nB, 0.0), F2(nB);
  for(unsigned int p = 0; p < nB; p++)
    dF[p] = -basisOmega[p] * sin(basisOmega[p] * x + basisPhase[p]);
  for(unsigned int q = 0; q < nB; q++)
    for(unsigned int p = 0; p < nB; p++)
      dFG[q] += dF[p] * Ginv.getVal(p, q);

  for(unsigned int k = 0; k < X2.getRows(); k++)
  {
    _basisRow(_input(X2, k), F2);
    double val = 0.0;
    for(unsigned int q = 0; q < nB; q++)
      val += dFG[q] * F2[q];
    for(unsigned int j = 0; j < X2.getCols(); j++)
    {
      const double v = (j == col) ? val : 0.0;
      if(addG)
        g.addVal(v, k, j);
      else
        g.setVal(v, k, j);
    }
  }
}
void CPeriodicSpectralKern::getDiagGradX(CMatrix& g, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(g.dimensionsMatch(X));
  if(!addG)
    g.zeros();
  const unsigned int nB = 2*nFreq;
  vector<double> dF(nB), F(nB);
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const double x = _input(X, i);  // validates activeDims before it is read below
    _basisRow(x, F);
    for(unsigned int p = 0; p < nB; p++)
      dF[p] = -basisOmega[p] * sin(basisOmega[p] * x + basisPhase[p]);
    // d/dx [F(x) Ginv F(x)^T] = dF Ginv F^T + F Ginv dF^T.
    double val = 0.0;
    for(unsigned int p = 0; p < nB; p++)
      for(unsigned int q = 0; q < nB; q++)
        val += dF[p] * Ginv.getVal(p, q) * F[q] + F[p] * Ginv.getVal(p, q) * dF[q];
    g.addVal(val, i, activeDims[0]);
  }
}
double CPeriodicSpectralKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  if(index > 2)
    throw ndlexceptions::Error("Periodic kernel: parameter index out of range.");
  DIMENSIONMATCH(covGrad.getRows()==X.getRows());
  DIMENSIONMATCH(covGrad.getCols()==X2.getRows());
  const unsigned int nB = 2*nFreq;
  const unsigned int n = X.getRows(), m = X2.getRows();

  // Basis matrices F(X), F(X2) and, for the period, their derivatives with respect to period:
  // d/dperiod cos(omega x + phi) = (x omega / period) sin(omega x + phi).
  PDense F(n, nB), F2(m, nB), dF(n, nB), dF2(m, nB);
  for(unsigned int i = 0; i < n; i++)
  {
    const double x = _input(X, i);
    for(unsigned int k = 0; k < nB; k++)
    {
      F.at(i, k) = cos(basisOmega[k] * x + basisPhase[k]);
      if(index == 2)
        dF.at(i, k) = x * basisOmega[k] / period * sin(basisOmega[k] * x + basisPhase[k]);
    }
  }
  for(unsigned int j = 0; j < m; j++)
  {
    const double x = _input(X2, j);
    for(unsigned int k = 0; k < nB; k++)
    {
      F2.at(j, k) = cos(basisOmega[k] * x + basisPhase[k]);
      if(index == 2)
        dF2.at(j, k) = x * basisOmega[k] / period * sin(basisOmega[k] * x + basisPhase[k]);
    }
  }

  PDense Gi(nB, nB);
  for(unsigned int p = 0; p < nB; p++)
    for(unsigned int q = 0; q < nB; q++)
      Gi.at(p, q) = Ginv.getVal(p, q);

  // dK = F M F2^T with M = d(Ginv)/dtheta.
  PDense M(nB, nB);
  if(index == 0)
  {
    // G is proportional to 1/variance, so dGinv/dvariance = Ginv / variance.
    for(unsigned int p = 0; p < nB; p++)
      for(unsigned int q = 0; q < nB; q++)
        M.at(p, q) = Gi.at(p, q) / variance;
  }
  else
  {
    CMatrix dGm(nB, nB);
    _gramDerivative(index, dGm);
    PDense dG(nB, nB);
    for(unsigned int p = 0; p < nB; p++)
      for(unsigned int q = 0; q < nB; q++)
        dG.at(p, q) = dGm.getVal(p, q);
    M = pdMul(pdMul(Gi, dG), Gi);
    for(unsigned int p = 0; p < nB; p++)
      for(unsigned int q = 0; q < nB; q++)
        M.at(p, q) = -M.at(p, q);
  }
  PDense dK = pdMulT(pdMul(F, M), F2);
  if(index == 2)
  {
    PDense extra1 = pdMulT(pdMul(dF, Gi), F2);
    PDense extra2 = pdMulT(pdMul(F, Gi), dF2);
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < m; j++)
        dK.at(i, j) += extra1.at(i, j) + extra2.at(i, j);
  }

  double g = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < m; j++)
      g += covGrad.getVal(i, j) * dK.at(i, j);
  return g;
}
double CPeriodicSpectralKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  return getGradParam(index, X, X, covGrad);
}
void CPeriodicSpectralKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "nFreq", nFreq);
  writeToStream(out, "lower", lower);
  writeToStream(out, "upper", upper);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CPeriodicSpectralKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars != 3)
    throw ndlexceptions::StreamFormatError("numParams", "Periodic spectral kernels have 3 parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  nFreq = readIntFromStream(in, "nFreq");
  lower = readDoubleFromStream(in, "lower");
  upper = readDoubleFromStream(in, "upper");
  if(nFreq < 1 || !(upper > lower))
    throw ndlexceptions::StreamFormatError("nFreq", "Periodic spectral kernels require n_freq >= 1 and upper > lower.");
  _updateGram();
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// PeriodicExponential (GPy): factor terms (1/lengthscale, 1) times omega^j; Gram scale lengthscale/2;
// one boundary term b_0 = 1.
CPeriodicExpKern::CPeriodicExpKern()
  : CPeriodicSpectralKern(1, 10, 0.0, 4.0*M_PI, "PeriodicExponential")
{
  _initSpectral("periodicexp", "PeriodicExponential");
  setInputDim(1);
}
CPeriodicExpKern::CPeriodicExpKern(unsigned int inDim, unsigned int nFreqIn, double lowerIn, double upperIn)
  : CPeriodicSpectralKern(inDim, nFreqIn, lowerIn, upperIn, "PeriodicExponential")
{
  _initSpectral("periodicexp", "PeriodicExponential");
  setInputDim(inDim);
}
CPeriodicExpKern::CPeriodicExpKern(const CPeriodicExpKern& kern)
  : CPeriodicSpectralKern(kern)
{
}
CPeriodicExpKern::~CPeriodicExpKern()
{
}
unsigned int CPeriodicExpKern::_gramColumns() const
{
  return 2;
}
double CPeriodicExpKern::_coef(double ell, unsigned int j) const
{
  return (j == 0) ? 1.0/ell : 1.0;
}
double CPeriodicExpKern::_dcoef(double ell, unsigned int j) const
{
  return (j == 0) ? -1.0/(ell*ell) : 0.0;
}
double CPeriodicExpKern::_gramScale(double ell) const
{
  return ell/2.0;
}
double CPeriodicExpKern::_dGramScale(double ell) const
{
  return 0.5;
}
unsigned int CPeriodicExpKern::_boundaryOrders() const
{
  return 1;
}
double CPeriodicExpKern::_boundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  return (m == 0 && n == 0) ? 1.0 : 0.0;
}
double CPeriodicExpKern::_dBoundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  return 0.0;
}

// PeriodicMatern32 (GPy): coefficients (3/l^2, 2 sqrt(3)/l, 1) times omega^j; Gram scale l^3/(12 sqrt 3);
// boundary terms b_0 = 1 and b_1 = l^2/3 on the first basis derivative at the lower limit.
CPeriodicMatern32Kern::CPeriodicMatern32Kern()
  : CPeriodicSpectralKern(1, 10, 0.0, 4.0*M_PI, "PeriodicMatern32")
{
  _initSpectral("periodicmatern32", "PeriodicMatern32");
  setInputDim(1);
}
CPeriodicMatern32Kern::CPeriodicMatern32Kern(unsigned int inDim, unsigned int nFreqIn, double lowerIn, double upperIn)
  : CPeriodicSpectralKern(inDim, nFreqIn, lowerIn, upperIn, "PeriodicMatern32")
{
  _initSpectral("periodicmatern32", "PeriodicMatern32");
  setInputDim(inDim);
}
CPeriodicMatern32Kern::CPeriodicMatern32Kern(const CPeriodicMatern32Kern& kern)
  : CPeriodicSpectralKern(kern)
{
}
CPeriodicMatern32Kern::~CPeriodicMatern32Kern()
{
}
unsigned int CPeriodicMatern32Kern::_gramColumns() const
{
  return 3;
}
double CPeriodicMatern32Kern::_coef(double ell, unsigned int j) const
{
  switch(j)
  {
    case 0: return 3.0/(ell*ell);
    case 1: return 2.0*sqrt(3.0)/ell;
    default: return 1.0;
  }
}
double CPeriodicMatern32Kern::_dcoef(double ell, unsigned int j) const
{
  switch(j)
  {
    case 0: return -6.0/(ell*ell*ell);
    case 1: return -2.0*sqrt(3.0)/(ell*ell);
    default: return 0.0;
  }
}
double CPeriodicMatern32Kern::_gramScale(double ell) const
{
  return ell*ell*ell/(12.0*sqrt(3.0));
}
double CPeriodicMatern32Kern::_dGramScale(double ell) const
{
  return ell*ell/(4.0*sqrt(3.0));
}
unsigned int CPeriodicMatern32Kern::_boundaryOrders() const
{
  return 2;
}
double CPeriodicMatern32Kern::_boundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  if(m != n)
    return 0.0;
  return (m == 0) ? 1.0 : ell*ell/3.0;
}
double CPeriodicMatern32Kern::_dBoundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  if(m != n)
    return 0.0;
  return (m == 0) ? 0.0 : 2.0*ell/3.0;
}

// PeriodicMatern52 (GPy): coefficients (5 sqrt5/l^3, 15/l^2, 3 sqrt5/l, 1) times omega^j, Gram scale
// 3 l^5 / (400 sqrt5), and the boundary weights of GPy's Gram_matrix: B_00 = 9/8, B_11 = 3 l^2/5,
// B_22 = 9 l^4/200, B_02 = B_20 = 3 l^2/40 (the cross pair pairs F_0 with the second derivative F_2).
CPeriodicMatern52Kern::CPeriodicMatern52Kern()
  : CPeriodicSpectralKern(1, 10, 0.0, 4.0*M_PI, "PeriodicMatern52")
{
  _initSpectral("periodicmatern52", "PeriodicMatern52");
  setInputDim(1);
}
CPeriodicMatern52Kern::CPeriodicMatern52Kern(unsigned int inDim, unsigned int nFreqIn, double lowerIn, double upperIn)
  : CPeriodicSpectralKern(inDim, nFreqIn, lowerIn, upperIn, "PeriodicMatern52")
{
  _initSpectral("periodicmatern52", "PeriodicMatern52");
  setInputDim(inDim);
}
CPeriodicMatern52Kern::CPeriodicMatern52Kern(const CPeriodicMatern52Kern& kern)
  : CPeriodicSpectralKern(kern)
{
}
CPeriodicMatern52Kern::~CPeriodicMatern52Kern()
{
}
unsigned int CPeriodicMatern52Kern::_gramColumns() const
{
  return 4;
}
double CPeriodicMatern52Kern::_coef(double ell, unsigned int j) const
{
  switch(j)
  {
    case 0: return 5.0*sqrt(5.0)/(ell*ell*ell);
    case 1: return 15.0/(ell*ell);
    case 2: return 3.0*sqrt(5.0)/ell;
    default: return 1.0;
  }
}
double CPeriodicMatern52Kern::_dcoef(double ell, unsigned int j) const
{
  switch(j)
  {
    case 0: return -15.0*sqrt(5.0)/(ell*ell*ell*ell);
    case 1: return -30.0/(ell*ell*ell);
    case 2: return -3.0*sqrt(5.0)/(ell*ell);
    default: return 0.0;
  }
}
double CPeriodicMatern52Kern::_gramScale(double ell) const
{
  return 3.0*ell*ell*ell*ell*ell/(400.0*sqrt(5.0));
}
double CPeriodicMatern52Kern::_dGramScale(double ell) const
{
  return 15.0*ell*ell*ell*ell/(400.0*sqrt(5.0));
}
unsigned int CPeriodicMatern52Kern::_boundaryOrders() const
{
  return 3;
}
double CPeriodicMatern52Kern::_boundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  if(m == 0 && n == 0)
    return 9.0/8.0;
  if(m == 1 && n == 1)
    return 3.0*ell*ell/5.0;
  if(m == 2 && n == 2)
    return 9.0*ell*ell*ell*ell/200.0;
  if((m == 0 && n == 2) || (m == 2 && n == 0))
    return 3.0*ell*ell/40.0;
  return 0.0;
}
double CPeriodicMatern52Kern::_dBoundaryWeight(double ell, unsigned int m, unsigned int n) const
{
  if(m == 1 && n == 1)
    return 6.0*ell/5.0;
  if(m == 2 && n == 2)
    return 9.0*ell*ell*ell/50.0;
  if((m == 0 && n == 2) || (m == 2 && n == 0))
    return 3.0*ell/20.0;
  return 0.0;
}

// AperiodicMatern32/52 (GPy 1.20 periodic.py): K = K_Matern - K_PeriodicMatern.
CAperiodicMaternKern::CAperiodicMaternKern(std::unique_ptr<CKern> wholeIn, std::unique_ptr<CPeriodicSpectralKern> perIn,
                                           const std::string& type, const std::string& name)
  : CKern(), whole(std::move(wholeIn)), per(std::move(perIn))
{
  nParams = 3;
  setType(type);
  setName(name);
  setStationary(false);
  paramNames.clear();
  clearTransforms();
  setParamName("variance", 0);
  setParamName("lengthscale", 1);
  setParamName("period", 2);
  addTransform(CTransform::defaultPositive(), 0);
  addTransform(CTransform::defaultPositive(), 1);
  addTransform(CTransform::defaultPositive(), 2);
  setInputDim(1);
  setInitParam();
}
CAperiodicMaternKern::CAperiodicMaternKern(const CAperiodicMaternKern& kern)
  : CKern(kern), whole(kern.whole->clone()),
    per(static_cast<CPeriodicSpectralKern*>(kern.per->clone()))
{
  // CKern's copy does not carry the transforms; restore the three positive transforms.
  clearTransforms();
  addTransform(CTransform::defaultPositive(), 0);
  addTransform(CTransform::defaultPositive(), 1);
  addTransform(CTransform::defaultPositive(), 2);
}
CAperiodicMaternKern::~CAperiodicMaternKern()
{
}
void CAperiodicMaternKern::_syncDims() const
{
  if(activeDims.size() != 1)
    throw ndlexceptions::Error("Aperiodic Matern kernel: expects exactly one active dimension.");
  if(whole->getActiveDims() != activeDims)
    whole->setActiveDims(activeDims);
  if(per->getActiveDims() != activeDims)
    per->setActiveDims(activeDims);
}
double CAperiodicMaternKern::getVariance() const
{
  return per->getParam(0);
}
void CAperiodicMaternKern::setVariance(double val)
{
  setParam(val, 0);
}
void CAperiodicMaternKern::setInitParam()
{
  setParam(1.0, 0);
  setParam(1.0, 1);
  setParam(2.0*M_PI, 2);
}
void CAperiodicMaternKern::setParam(double val, unsigned int paramNum)
{
  if(paramNum > 2)
    throw ndlexceptions::Error("Aperiodic Matern kernel: parameter index out of range.");
  // The periodic part validates positivity before the Matern part changes.
  per->setParam(val, paramNum);
  if(paramNum == 0)
    whole->setParam(val, 1);
  else if(paramNum == 1)
    whole->setParam(val, 0);
}
double CAperiodicMaternKern::getParam(unsigned int paramNum) const
{
  if(paramNum > 2)
    throw ndlexceptions::Error("Aperiodic Matern kernel: parameter index out of range.");
  return per->getParam(paramNum);
}
double CAperiodicMaternKern::computeElement(const CMatrix& X1, unsigned int index1,
                                            const CMatrix& X2, unsigned int index2) const
{
  _syncDims();
  return whole->computeElement(X1, index1, X2, index2) - per->computeElement(X1, index1, X2, index2);
}
double CAperiodicMaternKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  _syncDims();
  return whole->diagComputeElement(X, index) - per->diagComputeElement(X, index);
}
void CAperiodicMaternKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols()==X2.getRows());
  _syncDims();
  whole->compute(K, X, X2);
  CMatrix Kp(K.getRows(), K.getCols());
  per->compute(Kp, X, X2);
  K.axpy(Kp, -1.0);
}
void CAperiodicMaternKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  _syncDims();
  whole->compute(K, X);
  CMatrix Kp(K.getRows(), K.getCols());
  per->compute(Kp, X);
  K.axpy(Kp, -1.0);
  K.setSymmetric(true);
}
void CAperiodicMaternKern::getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo, const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(g.getRows()==X2.getRows());
  DIMENSIONMATCH(g.getCols()==X2.getCols());
  _syncDims();
  CMatrix gw(g.getRows(), g.getCols()), gp(g.getRows(), g.getCols());
  whole->getGradX(gw, X, pointNo, X2, false);
  per->getGradX(gp, X, pointNo, X2, false);
  // The Matern gradient fills every column; only the active column depends on this kernel.
  const unsigned int col = activeDims[0];
  if(!addG)
    g.zeros();
  for(unsigned int k = 0; k < g.getRows(); k++)
    g.addVal(gw.getVal(k, col) - gp.getVal(k, col), k, col);
}
void CAperiodicMaternKern::getDiagGradX(CMatrix& g, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(g.dimensionsMatch(X));
  _syncDims();
  // The Matern diagonal is the constant variance, so only the periodic part contributes.
  CMatrix gp(X.getRows(), X.getCols());
  per->getDiagGradX(gp, X, false);
  if(!addG)
    g.zeros();
  g.axpy(gp, -1.0);
}
void CAperiodicMaternKern::_combine(CMatrix& g, const CMatrix& gWhole, const CMatrix& gPer) const
{
  g.setVal(gWhole.getVal(1) - gPer.getVal(0), 0);
  g.setVal(gWhole.getVal(0) - gPer.getVal(1), 1);
  g.setVal(-gPer.getVal(2), 2);
}
void CAperiodicMaternKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  _syncDims();
  CMatrix gw(1, 2), gp(1, 3);
  whole->getGradParams(gw, X, X2, cvGrd, false);
  per->getGradParams(gp, X, X2, cvGrd, false);
  _combine(g, gw, gp);
  if(regularise)
    addPriorGrad(g);
}
void CAperiodicMaternKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows()==1);
  DIMENSIONMATCH(g.getCols()==nParams);
  _syncDims();
  CMatrix gw(1, 2), gp(1, 3);
  whole->getGradParams(gw, X, cvGrd, false);
  per->getGradParams(gp, X, cvGrd, false);
  _combine(g, gw, gp);
  if(regularise)
    addPriorGrad(g);
}
double CAperiodicMaternKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  if(index > 2)
    throw ndlexceptions::Error("Aperiodic Matern kernel: parameter index out of range.");
  _syncDims();
  if(index == 2)
    return -per->getGradParam(2, X, X2, covGrad);
  // The Matern kernels implement only the bulk parameter gradient.
  CMatrix gw(1, 2);
  whole->getGradParams(gw, X, X2, covGrad, false);
  return gw.getVal(index == 0 ? 1 : 0) - per->getGradParam(index, X, X2, covGrad);
}
double CAperiodicMaternKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  return getGradParam(index, X, X, covGrad);
}
void CAperiodicMaternKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "nFreq", getNFreq());
  writeToStream(out, "lower", getLower());
  writeToStream(out, "upper", getUpper());
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CAperiodicMaternKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPars = readIntFromStream(in, "numParams");
  if(nPars != 3)
    throw ndlexceptions::StreamFormatError("numParams", "Aperiodic Matern kernels have 3 parameters.");
  CMatrix par(1, nPars);
  par.fromStream(in);
  const unsigned int nFreqIn = readIntFromStream(in, "nFreq");
  const double lowerIn = readDoubleFromStream(in, "lower");
  const double upperIn = readDoubleFromStream(in, "upper");
  if(nFreqIn < 1 || !(upperIn > lowerIn))
    throw ndlexceptions::StreamFormatError("nFreq", "Aperiodic Matern kernels require n_freq >= 1 and upper > lower.");
  per = _makePeriodic(nFreqIn, lowerIn, upperIn);
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

CAperiodicMatern32Kern::CAperiodicMatern32Kern()
  : CAperiodicMaternKern(std::make_unique<CMatern32Kern>(1),
                         std::make_unique<CPeriodicMatern32Kern>(1, 10, 0.0, 4.0*M_PI),
                         "aperiodicmatern32", "AperiodicMatern32")
{
}
CAperiodicMatern32Kern::CAperiodicMatern32Kern(unsigned int inDim, unsigned int nFreqIn, double lowerIn, double upperIn)
  : CAperiodicMaternKern(std::make_unique<CMatern32Kern>(1),
                         std::make_unique<CPeriodicMatern32Kern>(inDim, nFreqIn, lowerIn, upperIn),
                         "aperiodicmatern32", "AperiodicMatern32")
{
}
std::unique_ptr<CPeriodicSpectralKern> CAperiodicMatern32Kern::_makePeriodic(unsigned int nFreqIn, double lowerIn, double upperIn) const
{
  return std::make_unique<CPeriodicMatern32Kern>(1, nFreqIn, lowerIn, upperIn);
}

CAperiodicMatern52Kern::CAperiodicMatern52Kern()
  : CAperiodicMaternKern(std::make_unique<CMatern52Kern>(1),
                         std::make_unique<CPeriodicMatern52Kern>(1, 10, 0.0, 4.0*M_PI),
                         "aperiodicmatern52", "AperiodicMatern52")
{
}
CAperiodicMatern52Kern::CAperiodicMatern52Kern(unsigned int inDim, unsigned int nFreqIn, double lowerIn, double upperIn)
  : CAperiodicMaternKern(std::make_unique<CMatern52Kern>(1),
                         std::make_unique<CPeriodicMatern52Kern>(inDim, nFreqIn, lowerIn, upperIn),
                         "aperiodicmatern52", "AperiodicMatern52")
{
}
std::unique_ptr<CPeriodicSpectralKern> CAperiodicMatern52Kern::_makePeriodic(unsigned int nFreqIn, double lowerIn, double upperIn) const
{
  return std::make_unique<CPeriodicMatern52Kern>(1, nFreqIn, lowerIn, upperIn);
}

CTensorKern* createIcmKern(const CKern& spatial, unsigned int numOutputs, unsigned int rank)
{
  unsigned int q = spatial.getInputDim();
  if(!spatial.isDefaultActiveDims())
  {
    // Still OK if caller already set active dims on spatial; we clone and keep them.
  }
  CKern* space = spatial.clone();
  if(space->isDefaultActiveDims())
  {
    vector<unsigned int> spaceDims(q);
    for(unsigned int i=0; i<q; i++)
      spaceDims[i] = i;
    space->setActiveDims(spaceDims);
  }
  CCoregionalizeKern* coreg = new CCoregionalizeKern(numOutputs, rank);
  vector<unsigned int> idx(1, q);
  coreg->setActiveDims(idx);
  CTensorKern* icm = new CTensorKern(q+1);
  icm->addKern(space);
  icm->addKern(coreg);
  delete space;
  delete coreg;
  return icm;
}
CCmpndKern* createLcmKern(const vector<const CKern*>& spatials, unsigned int numOutputs, unsigned int rank)
{
  if(spatials.empty())
    throw ndlexceptions::Error("LCM requires at least one spatial kernel");
  unsigned int q = spatials[0]->getInputDim();
  CCmpndKern* lcm = new CCmpndKern(q+1);
  for(size_t i=0; i<spatials.size(); i++)
  {
    DIMENSIONMATCH(spatials[i]->getInputDim()==q);
    CTensorKern* icm = createIcmKern(*spatials[i], numOutputs, rank);
    lcm->addKern(icm);
    delete icm;
  }
  return lcm;
}

// Functions that operate on CKern.
ostream& operator<<(ostream& out, const CKern& kern)
{
  // display() already writes to the stream and returns it; do not stream the ostream itself.
  kern.display(out);
  return out;
}
void writeKernToStream(const CKern& kern, ostream& out)
{
  kern.toStream(out);
}
void CKern::toStream(ostream& out) const
{
  CStreamInterface::toStream(out);
  if(!isDefaultActiveDims())
    writeToStream(out, "activeDims", activeDims);
}
// Optional trailing key written by CKern::toStream (absent => default dims).
static void readOptionalActiveDims(istream& in, CKern* pkern)
{
  if(!in.good() || in.eof())
    return;
  streampos pos = in.tellg();
  string line;
  bool matched = false;
  if(ndlstrutil::getline(in, line) && line.size() > 0)
  {
    vector<string> tokens;
    ndlstrutil::tokenise(tokens, line, "=");
    if(tokens.size() == 2 && tokens[0] == "activeDims")
    {
      vector<string> cols;
      ndlstrutil::tokenise(cols, tokens[1], " ");
      vector<unsigned int> dims;
      for(size_t i=0; i<cols.size(); i++)
        if(cols[i].size() > 0)
          dims.push_back(static_cast<unsigned int>(atoi(cols[i].c_str())));
      pkern->setActiveDims(dims);
      matched = true;
    }
  }
  if(!matched)
  {
    in.clear();
    in.seekg(pos);
  }
}
CKern* readKernFromStream(istream& in)
{
  double ver = CStreamInterface::readVersionFromStream(in); 
  string tbaseType = CStreamInterface::getBaseTypeStream(in);
  if(tbaseType != "kern")
    throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, kern.");
  CKern* pkern;

  string type = CStreamInterface::getTypeStream(in);
  if(type=="white")
    pkern = new CWhiteKern();
  else if(type=="sde_white")
    pkern = new CSdeWhiteKern();
  else if(type=="whitefixed")
    pkern = new CWhitefixedKern();
  else if(type=="bias")
    pkern = new CBiasKern();
  else if(type=="sde_bias")
    pkern = new CSdeBiasKern();

  else if(type=="rbf")
    pkern = new CRbfKern();
  else if(type=="sde_rbf")
    pkern = new CSdeRbfKern();
  else if(type=="eq" || type=="ExpQuad" || type=="expquad")
    pkern = new CEqKern();
  else if(type=="exp")
    pkern = new CExpKern();
  else if(type=="sde_exp")
    pkern = new CSdeExpKern();
  else if(type=="ratquad")
    pkern = new CRatQuadKern();
  else if(type=="sde_ratquad")
    pkern = new CSdeRatQuadKern();
  else if(type=="matern32")
    pkern = new CMatern32Kern();
  else if(type=="sde_matern32")
    pkern = new CSdeMatern32Kern();
  else if(type=="matern52")
    pkern = new CMatern52Kern();
  else if(type=="sde_matern52")
    pkern = new CSdeMatern52Kern();
  else if(type=="lin")
    pkern = new CLinKern();
  else if(type=="sde_lin")
    pkern = new CSdeLinKern();
  else if(type=="poly")
    pkern = new CPolyKern();
  else if(type=="mlp")
    pkern = new CMlpKern();
  else if(type=="arccos" || type=="arccosine")
    pkern = new CArcCosineKern();
  else if(type=="rbfard")
    pkern = new CRbfardKern();
  else if(type=="linard")
    pkern = new CLinardKern();
  else if(type=="polyard")
    pkern = new CPolyardKern();
  else if(type=="mlpard")
    pkern = new CMlpardKern();
  else if(type=="relu")
    pkern = new CReluKern();
  else if(type=="reluard")
    pkern = new CReluardKern();
  else if(type=="matern32ard")
    pkern = new CMatern32ardKern();
  else if(type=="matern52ard")
    pkern = new CMatern52ardKern();
  else if(type=="ratquadard")
    pkern = new CRatQuadardKern();
  else if(type=="stdperiodic")
    pkern = new CStdPeriodicKern();
  else if(type=="sde_stdperiodic")
    pkern = new CSdeStdPeriodicKern();
  else if(type=="cosine")
    pkern = new CCosineKern();
  else if(type=="sinc")
    pkern = new CSincKern();
  else if(type=="expquadcosine" || type=="ExpQuadCosine")
    pkern = new CExpQuadCosineKern();
  else if(type=="brownian")
    pkern = new CBrownianKern();
  else if(type=="sde_brownian")
    pkern = new CSdeBrownianKern();
  else if(type=="ibrownian" || type=="integratedbrownian")
    pkern = new CIntegratedBrownianKern();
  else if(type=="coregionalize")
    pkern = new CCoregionalizeKern();
  else if(type=="indexwhite")
    pkern = new CIndexWhiteKern();
  else if(type=="sim" || type=="eq_ode1")
    pkern = new CSimKern();
  else if(type=="lfm" || type=="eq_ode2")
    pkern = new CLfmKern();
  else if(type=="cmpnd")
    pkern = new CCmpndKern();
  else if(type=="tensor")
    pkern = new CTensorKern();
  else if(type=="conv")
    pkern = new CConvKern();
  else if(type=="wienervelocity")
    pkern = new CWienerVelocityKern();
  else if(type=="fixed")
    pkern = new CFixedKern();
  else if(type=="precomputed")
    pkern = new CPrecomputedKern();
  else if(type=="whitehetero")
    pkern = new CWhiteHeteroscedasticKern();
  else if(type=="periodicexp")
    pkern = new CPeriodicExpKern();
  else if(type=="periodicmatern32")
    pkern = new CPeriodicMatern32Kern();
  else if(type=="periodicmatern52")
    pkern = new CPeriodicMatern52Kern();
  else if(type=="aperiodicmatern32")
    pkern = new CAperiodicMatern32Kern();
  else if(type=="aperiodicmatern52")
    pkern = new CAperiodicMatern52Kern();
  else if(type=="linfull")
    pkern = new CLinearFullKern();
  else if(type=="spline")
    pkern = new CSplineKern();
  else if(type=="trunclinear")
    pkern = new CTruncLinearKern();
  else if(type=="trunclinearinf")
    pkern = new CTruncLinearInfKern();
  else if(type=="polybasis")
    pkern = new CPolyBasisFuncKern();
  else if(type=="linslopebasis")
    pkern = new CLinearSlopeBasisFuncKern();
  else if(type=="changepointbasis")
    pkern = new CChangePointBasisFuncKern();
  else if(type=="domain")
    pkern = new CDomainKern();
  else if(type=="logisticbasis")
    pkern = new CLogisticBasisFuncKern();
  else if(type=="symmetric")
    pkern = new CSymmetricKern();
  else if(type=="gridrbf")
    pkern = new CGridRbfKern();
  else if(type=="split")
    pkern = new CSplitKern();
  else if(type=="detime")
    pkern = new CDeTimeKern();
  else if(type=="integral")
    pkern = new CIntegralKern();
  else if(type=="integrallimits")
    pkern = new CIntegralLimitsKern();
  else if(type=="mdintegrallimits")
    pkern = new CMultiDimIntegralLimitsKern();
  else if(type=="diff")
    pkern = new CDiffKern();
  else if(type=="independ")
    pkern = new CIndependentOutputsKern();
  else if(type=="hierarchy")
    pkern = new CHierarchicalKern();
  else if(type=="multioutput")
    pkern = new CMultioutputKern();
  else if(type=="multioutputderiv")
    pkern = new CMultioutputDerivKern();
  else if(type=="ode_uy")
    pkern = new COdeUyKern();
  else if(type=="ode_uyc")
    pkern = new COdeUycKern();
  else if(type=="ode_st")
    pkern = new COdeStKern();
  else if(type=="ode_t")
    pkern = new COdeTKern();
  else
    throw ndlexceptions::StreamFormatError("type", "Unknown kernel type " + type);
  pkern->readParamsFromStream(in);  
  readOptionalActiveDims(in, pkern);
  return pkern;
}
void CKern::readParamsFromStream(istream& in)
{
//   string tbaseType = getBaseTypeStream(in);
//   if(tbaseType != getBaseType())
//     throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbaseType + ", and Class base type, " + getType() + ".");
//   string ttype = getTypeStream(in);
//   if(ttype != getType())
//     throw ndlexceptions::StreamFormatError("type", "Error mismatch between saved type, " + ttype + ", and Class type, " + getType() + ".");
  setInputDim(readIntFromStream(in, "inputDim"));
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars==getNumParams())
    setParams(par);
  else
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}
#ifdef _NDLMATLAB
mxArray* CKern::toMxArray() const
{
  size_t dims[1];
  dims[0] = 1;
  const char *fieldNames[] = {"type", "transforms", "inputDimension"};
  mxArray* matlabArray = mxCreateStructArray(1, dims, 3, fieldNames);
    
  // type field.
  const char *typeName[1];
  string ty=getType();
  typeName[0] = ty.c_str();
  mxSetField(matlabArray, 0, "type", 
	     mxCreateCharMatrixFromStrings(1, typeName));
  
  // transforms field.
  mxSetField(matlabArray, 0, "transforms", transformsToMxArray());

  // inputDimension field.
  mxSetField(matlabArray, 0, "inputDimension", convertMxArray((double)inputDim));

  
  // whiteVariance field.
  double whiteVar = getWhite();
  if(whiteVar !=0.0)
  {
    mxAddField(matlabArray, "whiteVariance");      
    mxSetField(matlabArray, 0, "whiteVariance", convertMxArray(whiteVar)); 
  }
  
  // priors field.
  /// if priros exist need to add the field.

  // Kernel specific code.
  addParamToMxArray(matlabArray);
  return matlabArray;

}
void CKern::fromMxArray(const mxArray* matlabArray) 
{
  string mxType = mxArrayExtractStringField(matlabArray, "type");
  if(mxType!=getType())
  {
    throw ndlexceptions::FileReadError("Error mismatch between saved type, " + mxType + ", and Class type, " + type + ".");
  }
  mxArray* transformArray = mxArrayExtractMxArrayField(matlabArray, "transforms");
  // transforms field.
  transformsFromMxArray(transformArray);
  extractParamFromMxArray(matlabArray);
}
void CKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  inputDim = mxArrayExtractIntField(matlabArray, "inputDimension");
  nParams = mxArrayExtractIntField(matlabArray, "nParams");
  string pName;
  for(unsigned int i=0; i<nParams; i++)
  {
    pName=getParamName(i);
    setParam(mxArrayExtractDoubleField(matlabArray, pName), i);  
  }
}
void CKern::addParamToMxArray(mxArray* matlabArray) const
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
void CArdKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  setInputDim(mxArrayExtractIntField(matlabArray, "inputDimension"));
  DIMENSIONMATCH(nParams == mxArrayExtractIntField(matlabArray, "nParams"));
  string pName;
  for(unsigned int i=0; i<nParams; i++)
  {
    pName=getParamName(i);
    if(pName!="inputScale")
      setParam(mxArrayExtractDoubleField(matlabArray, pName), i);  
  }
  scales.fromMxArray(mxArrayExtractMxArrayField(matlabArray, "inputScales"));
}
void CArdKern::addParamToMxArray(mxArray* matlabArray) const
{
  mxAddField(matlabArray, "nParams");
  mxSetField(matlabArray, 0, "nParams", convertMxArray((double)nParams));
  string pName;
  for(unsigned int i=0; i<nParams; i++)
  {      
    pName = getParamName(i);
    if(pName!="inputScale")
    {
      mxAddField(matlabArray, pName.c_str());      
      mxSetField(matlabArray, 0, pName.c_str(), convertMxArray(getParam(i))); 
    }
  }
  mxAddField(matlabArray, "inputScales");
  mxSetField(matlabArray, 0, "inputScales", scales.toMxArray());
}
void CComponentKern::extractParamFromMxArray(const mxArray* matlabArray)
{
  nParams=0;
  mxArray* compArray=mxArrayExtractMxArrayField(matlabArray, "comp");
  unsigned int numComps = mxGetNumberOfElements(compArray);
  mxArray* compElement;
  string kernType;
  unsigned int kernNum = 0;
  for(unsigned int i=0; i<numComps; i++)
  {
    // TODO this is a pretty ugly way of doing things ... perhaps dynamic casting can be used?
    compElement = mxGetCell(compArray, i);
    kernType = mxArrayExtractStringField(compElement, "type");
    if(kernType == "lin")
      kernNum = addKern(std::unique_ptr<CKern>(new CLinKern(getInputDim())));
    else if(kernType == "rbf")  
      kernNum = addKern(std::unique_ptr<CKern>(new CRbfKern(getInputDim())));
    else if(kernType == "eq" || kernType == "ExpQuad" || kernType == "expquad")
      kernNum = addKern(std::unique_ptr<CKern>(new CEqKern(getInputDim())));
    else if(kernType == "ratquad")  
      kernNum = addKern(std::unique_ptr<CKern>(new CRatQuadKern(getInputDim())));
    else if(kernType == "matern32")  
      kernNum = addKern(std::unique_ptr<CKern>(new CMatern32Kern(getInputDim())));
    else if(kernType == "matern52")  
      kernNum = addKern(std::unique_ptr<CKern>(new CMatern52Kern(getInputDim())));
    else if(kernType == "mlp")  
      kernNum = addKern(std::unique_ptr<CKern>(new CMlpKern(getInputDim())));
    else if(kernType == "poly")  
      kernNum = addKern(std::unique_ptr<CKern>(new CPolyKern(getInputDim())));
    else if(kernType == "polyard")  
      kernNum = addKern(std::unique_ptr<CKern>(new CPolyardKern(getInputDim())));
    else if(kernType == "linard")  
      kernNum = addKern(std::unique_ptr<CKern>(new CLinardKern(getInputDim())));
    else if(kernType == "rbfard")  
      kernNum = addKern(std::unique_ptr<CKern>(new CRbfardKern(getInputDim())));
    else if(kernType == "mlpard")  
      kernNum = addKern(std::unique_ptr<CKern>(new CMlpardKern(getInputDim())));
    else if(kernType == "white")
      kernNum = addKern(std::unique_ptr<CKern>(new CWhiteKern(getInputDim())));
    else if(kernType == "bias")
      kernNum = addKern(std::unique_ptr<CKern>(new CBiasKern(getInputDim())));
    else if(kernType == "cmpnd")
      kernNum = addKern(std::unique_ptr<CKern>(new CCmpndKern(getInputDim())));
    else if(kernType == "tensor")
      kernNum = addKern(std::unique_ptr<CKern>(new CTensorKern(getInputDim())));
    else
      throw ndlexceptions::Error("Unknown kernel type.");
    components[kernNum]->fromMxArray(compElement);
  }
}
void CComponentKern::addParamToMxArray(mxArray* matlabArray) const
{
  // Add comp field to mxArray.
  size_t dims[1];
  mxAddField(matlabArray, "comp");
  dims[0] = components.size();
  mxArray* compArray = mxCreateCellArray(1, dims);
  mxSetField(matlabArray, 0, "comp", 
	     compArray); 
  mxArray* currentKern;
  for(size_t i=0; i<components.size(); i++)
  {
    currentKern = components[i]->toMxArray();
    mxAddField(currentKern, "index");
    mxSetCell(compArray, i, currentKern);
  }
  
}
#endif /* _NDLMATLAB */

/* Psi statistics under diagonal Gaussian q(X) — CIP-0017 Phase 1.
   Closed forms follow GPy kern.src.psi_comp (rbf / linear) and kern.src.add. */
namespace {

void checkPsiInputs(const CMatrix& mu, const CMatrix& S, unsigned int inputDim)
{
  DIMENSIONMATCH(mu.dimensionsMatch(S));
  DIMENSIONMATCH(mu.getCols() == inputDim);
  for(unsigned int n = 0; n < mu.getRows(); n++)
    for(unsigned int q = 0; q < inputDim; q++)
      BOUNDCHECK(S.getVal(n, q) > 0.0);
}

void checkPsiZ(const CMatrix& Z, unsigned int inputDim)
{
  DIMENSIONMATCH(Z.getCols() == inputDim);
}

void zeroGradOutputs(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                     unsigned int nParams, unsigned int N, unsigned int M, unsigned int Q,
                     bool add)
{
  if(!add)
  {
    gParams.resize(1, nParams);
    gParams.zeros();
    gZ.resize(M, Q);
    gZ.zeros();
    gMu.resize(N, Q);
    gMu.zeros();
    gS.resize(N, Q);
    gS.zeros();
  }
  else
  {
    DIMENSIONMATCH(gParams.getRows() == 1 && gParams.getCols() == nParams);
    DIMENSIONMATCH(gZ.getRows() == M && gZ.getCols() == Q);
    DIMENSIONMATCH(gMu.dimensionsMatch(gS));
    DIMENSIONMATCH(gMu.getRows() == N && gMu.getCols() == Q);
  }
}

// lengthscale2[q] = ℓ_q². Gradients returned w.r.t. variance and ℓ_q (GPy convention).
void rbfPsi1(CMatrix& Psi1, double variance, const vector<double>& lengthscale2,
             const CMatrix& mu, const CMatrix& S, const CMatrix& Z)
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = mu.getCols();
  Psi1.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
  {
    double logdenom = 0.0;
    for(unsigned int q = 0; q < Q; q++)
      logdenom += log(S.getVal(n, q) / lengthscale2[q] + 1.0);
    for(unsigned int m = 0; m < M; m++)
    {
      double quad = 0.0;
      for(unsigned int q = 0; q < Q; q++)
      {
        const double d = mu.getVal(n, q) - Z.getVal(m, q);
        quad += d * d / (S.getVal(n, q) + lengthscale2[q]);
      }
      Psi1.setVal(variance * exp(-0.5 * (logdenom + quad)), n, m);
    }
  }
}

void rbfPsi2(CMatrix& Psi2, double variance, const vector<double>& lengthscale2,
             const CMatrix& mu, const CMatrix& S, const CMatrix& Z)
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = mu.getCols();
  Psi2.resize(M, M);
  Psi2.zeros();
  const double var2 = variance * variance;
  for(unsigned int n = 0; n < N; n++)
  {
    double logdenom = 0.0;
    for(unsigned int q = 0; q < Q; q++)
      logdenom += log(2.0 * S.getVal(n, q) / lengthscale2[q] + 1.0);
    logdenom *= -0.5;
    for(unsigned int m1 = 0; m1 < M; m1++)
    {
      for(unsigned int m2 = 0; m2 <= m1; m2++)
      {
        double exp1 = 0.0;
        double exp2 = 0.0;
        for(unsigned int q = 0; q < Q; q++)
        {
          const double z1 = Z.getVal(m1, q);
          const double z2 = Z.getVal(m2, q);
          const double l2 = lengthscale2[q];
          const double Snq = S.getVal(n, q);
          const double dZ = z1 - z2;
          const double zhat = 0.5 * (z1 + z2);
          const double muq = mu.getVal(n, q);
          exp1 += (dZ * dZ) / l2;
          const double denom = 1.0 / (2.0 * Snq + l2);
          exp2 += -(muq - zhat) * (muq - zhat) * denom;
        }
        exp1 *= -0.25;
        const double val = var2 * exp(logdenom + exp1 + exp2);
        Psi2.addVal(val, m1, m2);
        if(m1 != m2)
          Psi2.addVal(val, m2, m1);
      }
    }
  }
  Psi2.setSymmetric(true);
}

// Per-n psi2 element (for gradients); returns var^2 * exp(...).
double rbfPsi2nElement(double variance, const vector<double>& lengthscale2,
                       const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                       unsigned int n, unsigned int m1, unsigned int m2)
{
  const unsigned int Q = mu.getCols();
  double logdenom = 0.0;
  double exp1 = 0.0;
  double exp2 = 0.0;
  for(unsigned int q = 0; q < Q; q++)
  {
    const double l2 = lengthscale2[q];
    const double Snq = S.getVal(n, q);
    logdenom += log(2.0 * Snq / l2 + 1.0);
    const double z1 = Z.getVal(m1, q);
    const double z2 = Z.getVal(m2, q);
    const double dZ = z1 - z2;
    const double zhat = 0.5 * (z1 + z2);
    const double muq = mu.getVal(n, q);
    exp1 += (dZ * dZ) / l2;
    const double denom = 1.0 / (2.0 * Snq + l2);
    exp2 += -(muq - zhat) * (muq - zhat) * denom;
  }
  logdenom *= -0.5;
  exp1 *= -0.25;
  return variance * variance * exp(logdenom + exp1 + exp2);
}

void rbfGradPsi(vector<double>& gLengthscale,
                CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                double& gVariance,
                const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                double variance, const vector<double>& lengthscale2,
                const CMatrix& mu, const CMatrix& S, const CMatrix& Z)
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = mu.getCols();
  gVariance = 0.0;
  gLengthscale.assign(Q, 0.0);
  gZ.zeros();
  gMu.zeros();
  gS.zeros();

  CMatrix Psi1(N, M);
  rbfPsi1(Psi1, variance, lengthscale2, mu, S, Z);

  // psi0: each diagonal is variance → dL/dvar += sum_n dL_dpsi0_n
  for(unsigned int n = 0; n < N; n++)
    gVariance += dL_dpsi0.getVal(n);

  // psi1 grads (GPy _psi1compDer)
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double Lpsi1 = dL_dpsi1.getVal(n, m) * Psi1.getVal(n, m);
      gVariance += Lpsi1 / variance;
      for(unsigned int q = 0; q < Q; q++)
      {
        const double l2 = lengthscale2[q];
        const double l = sqrt(l2);
        const double Snq = S.getVal(n, q);
        const double denom = 1.0 / (Snq + l2);
        const double Zmu = Z.getVal(m, q) - mu.getVal(n, q);
        const double Zmu2_denom = Zmu * Zmu * denom;
        gMu.addVal(Lpsi1 * Zmu * denom, n, q); // wait: GPy uses (Z-mu)? _dL_dmu = einsum Lpsi1, Zmu, denom with Zmu=Z-mu
        // GPy: Zmu = Z[None,:,:] - mu[:,None,:] so Z - mu
        // _dL_dmu = einsum("nm,nmq,nq->nq", Lpsi1, Zmu, denom)  → contributes (Z-mu)*denom
        // But then they return that as dmu — actually derivative of exp(-0.5 (mu-Z)^2/(S+l2)) w.r.t mu is
        // -(mu-Z)/(S+l2) * psi1 = (Z-mu)/(S+l2) * psi1. Yes Zmu = Z-mu.
        gS.addVal(0.5 * Lpsi1 * (Zmu2_denom - 1.0) * denom, n, q);
        gZ.addVal(-Lpsi1 * Zmu * denom, m, q);
        // dL/dl : einsum Lpsi1, (Zmu2_denom + S/l2), denom * lengthscale
        gLengthscale[q] += Lpsi1 * (Zmu2_denom + Snq / l2) * denom * l;
      }
    }
  }
  // Fix: I used addVal for gMu incorrectly in comment block — set the mu grad properly in loop.
  // The loop above already did gMu.addVal(Lpsi1 * Zmu * denom) — correct.

  // psi2 grads — accumulate over n without storing N x M x M
  // Symmetrise dL_dpsi2
  CMatrix dL2(M, M);
  for(unsigned int m1 = 0; m1 < M; m1++)
    for(unsigned int m2 = 0; m2 < M; m2++)
      dL2.setVal(0.5 * (dL_dpsi2.getVal(m1, m2) + dL_dpsi2.getVal(m2, m1)), m1, m2);

  vector<double> lengthscale(Q);
  for(unsigned int q = 0; q < Q; q++)
    lengthscale[q] = sqrt(lengthscale2[q]);

  for(unsigned int n = 0; n < N; n++)
  {
    // Build psi2_n (M x M) and Lpsi2 = dL2 * psi2_n
    CMatrix psi2n(M, M);
    CMatrix Lpsi2(M, M);
    double Lpsi2sum = 0.0;
    for(unsigned int m1 = 0; m1 < M; m1++)
    {
      for(unsigned int m2 = 0; m2 <= m1; m2++)
      {
        const double p = rbfPsi2nElement(variance, lengthscale2, mu, S, Z, n, m1, m2);
        psi2n.setVal(p, m1, m2);
        if(m1 != m2)
          psi2n.setVal(p, m2, m1);
      }
    }
    for(unsigned int m1 = 0; m1 < M; m1++)
      for(unsigned int m2 = 0; m2 < M; m2++)
      {
        const double Lp = dL2.getVal(m1, m2) * psi2n.getVal(m1, m2);
        Lpsi2.setVal(Lp, m1, m2);
        Lpsi2sum += Lp;
      }

    gVariance += Lpsi2sum * 2.0 / variance;

    // Accumulators per GPy _psi2compDer
    vector<double> Lpsi2Z(Q, 0.0);
    vector<double> Lpsi2Z2(Q, 0.0);
    vector<double> Lpsi2Z2p(Q, 0.0);
    for(unsigned int m1 = 0; m1 < M; m1++)
    {
      for(unsigned int m2 = 0; m2 < M; m2++)
      {
        const double Lp = Lpsi2.getVal(m1, m2);
        for(unsigned int q = 0; q < Q; q++)
        {
          const double z2 = Z.getVal(m2, q);
          const double z1 = Z.getVal(m1, q);
          Lpsi2Z[q] += Lp * z2;           // sum_{m1,m2} Lpsi2[m1,m2] * Z[m2,q] then... GPy: tmp=Lpsi2.reshape(N*M,M).dot(Z) then sum over m1
          // Actually GPy: tmp[n,m1,q] = sum_m2 Lpsi2[n,m1,m2]*Z[m2,q]; Lpsi2Z = tmp.sum(1) = sum_{m1,m2} L*Z[m2]
          Lpsi2Z2[q] += Lp * z2 * z2;
          Lpsi2Z2p[q] += Lp * z1 * z2;
        }
      }
    }
    // Fix Lpsi2Z: should be sum_{m1,m2} Lpsi2[m1,m2] * Z[m2,q]
    // Already correct as written.

    for(unsigned int q = 0; q < Q; q++)
    {
      const double l2 = lengthscale2[q];
      const double l = lengthscale[q];
      const double Snq = S.getVal(n, q);
      const double denom = 1.0 / (2.0 * Snq + l2);
      const double denom2 = denom * denom;
      const double muq = mu.getVal(n, q);
      const double Lpsi2Zhat = Lpsi2Z[q];
      const double Lpsi2Zhat2 = 0.5 * (Lpsi2Z2[q] + Lpsi2Z2p[q]);

      gMu.addVal((-2.0 * denom) * (muq * Lpsi2sum - Lpsi2Zhat), n, q);
      gS.addVal(2.0 * denom2 * (muq * muq * Lpsi2sum - 2.0 * muq * Lpsi2Zhat + Lpsi2Zhat2)
                - denom * Lpsi2sum, n, q);

      gLengthscale[q] += 2.0 * l * (
        (Snq / l2 * denom + (muq * denom) * (muq * denom)) * Lpsi2sum
        + (Lpsi2Z2[q] - Lpsi2Z2p[q]) / (2.0 * l2 * l2)
        - (2.0 * muq * denom2) * Lpsi2Zhat
        + denom2 * Lpsi2Zhat2);
    }

    // dL/dZ from psi2 — GPy formula
    for(unsigned int m = 0; m < M; m++)
    {
      for(unsigned int q = 0; q < Q; q++)
      {
        const double l2 = lengthscale2[q];
        const double Snq = S.getVal(n, q);
        const double denom = 1.0 / (2.0 * Snq + l2);
        const double muq = mu.getVal(n, q);
        const double Zm = Z.getVal(m, q);

        // Terms from GPy (per n, accumulate):
        // -Lpsi2_N.sum(0)[:,None]*Z/l2 + Lpsi2_N.dot(Z)/l2 + 2*Lpsi2_M.T.dot(mu*denom)
        // - Lpsi2_M.T.dot(denom)*Z - (Lpsi2.reshape ... denom * Z).sum(1)
        double Lpsi2_N_row_sum = 0.0; // sum over m2 of Lpsi2[m, m2]  → for fixed first index as row of Lpsi2_N
        double Lpsi2_N_dot_Z = 0.0;
        double Lpsi2_M_col = 0.0; // sum over m1 of Lpsi2[m1, m]
        double cross = 0.0;
        for(unsigned int m2 = 0; m2 < M; m2++)
        {
          Lpsi2_N_row_sum += Lpsi2.getVal(m, m2);
          Lpsi2_N_dot_Z += Lpsi2.getVal(m, m2) * Z.getVal(m2, q);
          Lpsi2_M_col += Lpsi2.getVal(m2, m);
          cross += Lpsi2.getVal(m, m2) * denom * Z.getVal(m2, q);
        }
        // Also need -Lpsi2_N.sum(0) * Z / l2 where Lpsi2_N.sum(0) is sum_{m1} Lpsi2[m1,m] wait
        // Lpsi2_N = Lpsi2.sum(0) in numpy for NxMxM → for our MxM, Lpsi2_N[m2,q related] = sum_m1 Lpsi2[m1,m2]
        double sum_over_m1 = 0.0;
        for(unsigned int m1 = 0; m1 < M; m1++)
          sum_over_m1 += Lpsi2.getVal(m1, m);

        double g = -sum_over_m1 * Zm / l2
                   + Lpsi2_N_dot_Z / l2
                   + 2.0 * Lpsi2_M_col * muq * denom
                   - Lpsi2_M_col * denom * Zm
                   - cross;
        gZ.addVal(g, m, q);
      }
    }
  }
}

} // namespace

// ---- CKern defaults ----
double CKern::psi0(const CMatrix& /*mu*/, const CMatrix& /*S*/) const
{
  throw ndlexceptions::NotImplementedError("psi0 not implemented for kernel type " + getType());
}
void CKern::psi1(CMatrix& /*Psi1*/, const CMatrix& /*mu*/, const CMatrix& /*S*/, const CMatrix& /*Z*/) const
{
  throw ndlexceptions::NotImplementedError("psi1 not implemented for kernel type " + getType());
}
void CKern::psi2(CMatrix& /*Psi2*/, const CMatrix& /*mu*/, const CMatrix& /*S*/, const CMatrix& /*Z*/) const
{
  throw ndlexceptions::NotImplementedError("psi2 not implemented for kernel type " + getType());
}
void CKern::getGradPsi(CMatrix& /*gParams*/, CMatrix& /*gZ*/, CMatrix& /*gMu*/, CMatrix& /*gS*/,
                       const CMatrix& /*dL_dpsi0*/, const CMatrix& /*dL_dpsi1*/, const CMatrix& /*dL_dpsi2*/,
                       const CMatrix& /*mu*/, const CMatrix& /*S*/, const CMatrix& /*Z*/,
                       bool /*add*/) const
{
  throw ndlexceptions::NotImplementedError("getGradPsi not implemented for kernel type " + getType());
}

void CKern::wnCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/) const
{
  throw ndlexceptions::NotImplementedError("wnCrossCompute not implemented for kernel type " + getType());
}
void CKern::wnGradParams(CMatrix& /*g*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError("wnGradParams not implemented for kernel type " + getType());
}
void CKern::wnGradZ(CMatrix& /*gZ*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError("wnGradZ not implemented for kernel type " + getType());
}
void CKern::wnGradX(CMatrix& /*gX*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError("wnGradX not implemented for kernel type " + getType());
}
void CKern::wnGradS(CMatrix& /*gS*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError("wnGradS not implemented for kernel type " + getType());
}

void CKern::greensCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*Z*/,
                               double /*s*/) const
{
  throw ndlexceptions::NotImplementedError(
      "greensCrossCompute not implemented for kernel type " + getType());
}
void CKern::greensGradParams(CMatrix& /*g*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                             const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "greensGradParams not implemented for kernel type " + getType());
}
void CKern::greensGradZ(CMatrix& /*gZ*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                        const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "greensGradZ not implemented for kernel type " + getType());
}
void CKern::greensGradX(CMatrix& /*gX*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                        const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "greensGradX not implemented for kernel type " + getType());
}
void CKern::greensGradS(CMatrix& /*gS*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                        const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "greensGradS not implemented for kernel type " + getType());
}

void CKern::wsCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*W*/,
                           double /*s*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsCrossCompute not implemented for kernel type " + getType());
}
void CKern::wsGradParams(CMatrix& /*g*/, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsGradParams not implemented for kernel type " + getType());
}
void CKern::wsGradW(CMatrix& /*gW*/, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsGradW not implemented for kernel type " + getType());
}
void CKern::wsGradX(CMatrix& /*gX*/, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsGradX not implemented for kernel type " + getType());
}
void CKern::wsGradS(CMatrix& /*gS*/, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                    const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsGradS not implemented for kernel type " + getType());
}

void CKern::wsHermiteCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                                  const vector<unsigned int>& /*ks*/) const
{
  throw ndlexceptions::NotImplementedError(
      "Hermite inducing (E2): wsHermiteCrossCompute not implemented for kernel type " +
      getType() + "; use an 'mlp', 'mlpard', 'relu' or 'reluard' kernel.");
}
void CKern::wsHermiteGradParams(CMatrix& /*g*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                                const vector<unsigned int>& /*ks*/, const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "Hermite inducing (E2): wsHermiteGradParams not implemented for kernel type " +
      getType() + "; use an 'mlp', 'mlpard', 'relu' or 'reluard' kernel.");
}

void CKern::wsHermiteGradX(CMatrix& /*gX*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                           const vector<unsigned int>& /*ks*/, const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "Hermite inducing (E2): wsHermiteGradX not implemented for kernel type " +
      getType() + "; use an 'mlp', 'mlpard', 'relu' or 'reluard' kernel.");
}

void CKern::wsRidgeCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                                const CMatrix& /*a*/, double /*s*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsRidgeCrossCompute not implemented for kernel type " + getType());
}
void CKern::wsRidgeGradParams(CMatrix& /*g*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                              const CMatrix& /*a*/, double /*s*/, const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsRidgeGradParams not implemented for kernel type " + getType());
}
void CKern::wsRidgeGradX(CMatrix& /*gX*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                         const CMatrix& /*a*/, double /*s*/, const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsRidgeGradX not implemented for kernel type " + getType());
}
void CKern::wsRidgeGradS(CMatrix& /*gS*/, const CMatrix& /*X*/, const CMatrix& /*V*/,
                         const CMatrix& /*a*/, double /*s*/, const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsRidgeGradS not implemented for kernel type " + getType());
}
void CKern::wsRidgeGradVA(CMatrix& /*gV*/, CMatrix& /*ga*/, const CMatrix& /*X*/,
                          const CMatrix& /*V*/, const CMatrix& /*a*/, double /*s*/,
                          const CMatrix& /*gKfu*/) const
{
  throw ndlexceptions::NotImplementedError(
      "wsRidgeGradVA not implemented for kernel type " + getType());
}

// CIP-001C Phase 3: Bochner spectral density + Hankel / cosine K_fu path.
namespace {

double hatPsiFourier(double rho, double s, unsigned int d)
{
  return pow(4.0 * M_PI * s * s, 0.25 * (double)d) * exp(-0.5 * s * s * rho * rho);
}

double maternSpectralDensity(double rho, double variance, double ell, double nu, unsigned int d)
{
  // GPML angular-frequency form.
  const double twoNu = 2.0 * nu;
  const double pref = variance * pow(2.0, (double)d) * pow(M_PI, 0.5 * (double)d)
    * ndlutil::gamma(nu + 0.5 * (double)d) * pow(twoNu, nu)
    / (ndlutil::gamma(nu) * pow(ell, 2.0 * nu));
  return pref * pow(twoNu / (ell * ell) + rho * rho, -(nu + 0.5 * (double)d));
}

double besselJnu(double nu, double x)
{
  if(nu == 0.0)
    return ::j0(x);
  if(nu == 1.0)
    return ::j1(x);
  return std::cyl_bessel_j(nu, x);
}

// Composite Simpson ∫_0^{ρmax} on a uniform ρ grid (n must be odd ⇒ even panels).
double simpsonRho(const vector<double>& y, double dRho)
{
  const unsigned int n = y.size();
  if(n < 2)
    return 0.0;
  if(n == 2)
    return 0.5 * dRho * (y[0] + y[1]);
  // Ensure even number of panels: if n even, drop last point (tiny tail).
  unsigned int nUse = n;
  if(((nUse - 1) % 2) != 0)
    nUse--;
  double acc = y[0] + y[nUse - 1];
  for(unsigned int i = 1; i + 1 < nUse; i++)
    acc += ((i % 2) == 0) ? 2.0 * y[i] : 4.0 * y[i];
  return acc * dRho / 3.0;
}

double hankelKfuAtR(const vector<double>& F, double dRho, double r, unsigned int d)
{
  const unsigned int nRho = F.size();
  const double nu = 0.5 * (double)d - 1.0;
  vector<double> y(nRho);
  if(d == 1)
  {
    for(unsigned int i = 0; i < nRho; i++)
    {
      const double rho = dRho * (double)i;
      y[i] = F[i] * cos(rho * r);
    }
    return simpsonRho(y, dRho) / M_PI;
  }

  // General: (2π)^{-d/2} r^{-ν} ∫ F(ρ) ρ^{ν+1} J_ν(ρ r) dρ
  // At r→0: r^{-ν} J_ν(ρ r) → (ρ/2)^ν / Γ(ν+1)
  const double pref = pow(2.0 * M_PI, -0.5 * (double)d);
  if(r < 1e-14)
  {
    if(nu <= 0.0)
    {
      for(unsigned int i = 0; i < nRho; i++)
      {
        const double rho = dRho * (double)i;
        y[i] = F[i] * rho; // ν=0 → ρ^{1} J_0(0) = ρ
      }
      return pref * simpsonRho(y, dRho);
    }
    const double limScale = 1.0 / (ndlutil::gamma(nu + 1.0) * pow(2.0, nu));
    for(unsigned int i = 0; i < nRho; i++)
    {
      const double rho = dRho * (double)i;
      y[i] = F[i] * pow(rho, 2.0 * nu + 1.0);
    }
    return pref * limScale * simpsonRho(y, dRho);
  }

  const double rInvNu = pow(r, -nu);
  for(unsigned int i = 0; i < nRho; i++)
  {
    const double rho = dRho * (double)i;
    y[i] = F[i] * pow(rho, nu + 1.0) * besselJnu(nu, rho * r);
  }
  return pref * rInvNu * simpsonRho(y, dRho);
}

void buildFGrid(const CStationaryKern& kern, double s, unsigned int nRho,
                vector<double>& F, double& dRho)
{
  const unsigned int d = kern.getInputDim();
  auto evalF = [&](double rho) -> double
  {
    const double S = kern.spectralDensity(rho);
    if(!(S > 0.0))
      return 0.0;
    return sqrt(S) * hatPsiFourier(rho, s, d);
  };

  // ˆψ supplies a Gaussian tail; pick ρ_max from F decay so the grid stays dense.
  const double F0 = evalF(0.0);
  const double thr = 1e-20 * max(fabs(F0), 1e-300);
  double rhoHi = 1.0 / max(s, 1e-12);
  for(int k = 0; k < 60; k++)
  {
    if(evalF(rhoHi) < thr)
      break;
    rhoHi *= 1.2;
  }
  // Binary search for a tight cutoff once an upper bracket is known.
  double rhoLo = 0.0;
  for(int k = 0; k < 40; k++)
  {
    const double mid = 0.5 * (rhoLo + rhoHi);
    if(evalF(mid) > thr)
      rhoLo = mid;
    else
      rhoHi = mid;
  }
  double rhoMax = max(rhoHi * 1.05, 8.0 / max(s, 1e-12));

  // Odd nRho for Simpson (even number of panels).
  unsigned int nUse = nRho;
  if(((nUse - 1) % 2) != 0)
    nUse++;
  dRho = rhoMax / (double)(nUse - 1);
  F.resize(nUse);
  for(unsigned int i = 0; i < nUse; i++)
    F[i] = evalF(dRho * (double)i);
}

const unsigned int WN_HANKEL_NRHO = 4097; // odd → even Simpson panels
const double WN_FD_EPS = 1e-6;
const double WN_DKDR_EPS = 1e-5;

} // namespace

double CStationaryKern::spectralDensity(double /*rho*/) const
{
  throw ndlexceptions::NotImplementedError("spectralDensity not implemented for kernel type " + getType());
}

double CStationaryKern::spectralLengthScale() const
{
  return 1.0 / scaleFactor();
}

double CRbfKern::spectralDensity(double rho) const
{
  const unsigned int d = getInputDim();
  const double ell = spectralLengthScale();
  return variance * pow(2.0 * M_PI * ell * ell, 0.5 * (double)d) * exp(-0.5 * ell * ell * rho * rho);
}

double CExpKern::spectralDensity(double rho) const
{
  // Matérn ν=1/2; ℓ = 1/inverseWidth = 1/scaleFactor().
  return maternSpectralDensity(rho, variance, spectralLengthScale(), 0.5, getInputDim());
}

double CMatern32Kern::spectralLengthScale() const
{
  return lengthScale;
}

double CMatern32Kern::spectralDensity(double rho) const
{
  return maternSpectralDensity(rho, variance, lengthScale, 1.5, getInputDim());
}

double CMatern52Kern::spectralLengthScale() const
{
  return lengthScale;
}

double CMatern52Kern::spectralDensity(double rho) const
{
  return maternSpectralDensity(rho, variance, lengthScale, 2.5, getInputDim());
}

// CIP-0029 Phase 2: causal Matérn / Exp × Gaussian windows (1-D).
namespace {

inline double greensPsiNorm1d(double s)
{
  return pow(4.0 * M_PI * s * s, 0.25);
}

// Shared FD grads for greensCrossCompute (mirrors Hankel wnGrad* FD).
const double GREENS_FD_EPS = 1e-6;

void greensFdGradParams(CKern& kern, CMatrix& g, const CMatrix& X, const CMatrix& Z,
                        double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int nParams = kern.getNumParams();
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  g.zeros();
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  for(unsigned int p = 0; p < nParams; p++)
  {
    const double p0 = kern.getParam(p);
    const double h = GREENS_FD_EPS * max(1.0, fabs(p0));
    kern.setParam(p0 + h, p);
    kern.greensCrossCompute(Kp, X, Z, s);
    kern.setParam(p0 - h, p);
    kern.greensCrossCompute(Km, X, Z, s);
    kern.setParam(p0, p);
    double gp = 0.0;
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M; m++)
        gp += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    g.setVal(gp, p);
  }
}

void greensFdGradZ(const CKern& kern, CMatrix& gZ, const CMatrix& X, CMatrix& Z,
                   double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(Z.getCols() == 1);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gZ.resize(M, 1);
  gZ.zeros();
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  for(unsigned int m = 0; m < M; m++)
  {
    const double z0 = Z.getVal(m, 0);
    const double h = GREENS_FD_EPS * max(1.0, fabs(z0));
    Z.setVal(z0 + h, m, 0);
    kern.greensCrossCompute(Kp, X, Z, s);
    Z.setVal(z0 - h, m, 0);
    kern.greensCrossCompute(Km, X, Z, s);
    Z.setVal(z0, m, 0);
    double acc = 0.0;
    for(unsigned int n = 0; n < N; n++)
      acc += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    gZ.setVal(acc, m, 0);
  }
}

void greensFdGradX(const CKern& kern, CMatrix& gX, CMatrix& X, const CMatrix& Z,
                   double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  gX.resize(N, 1);
  gX.zeros();
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  for(unsigned int n = 0; n < N; n++)
  {
    const double x0 = X.getVal(n, 0);
    const double h = GREENS_FD_EPS * max(1.0, fabs(x0));
    X.setVal(x0 + h, n, 0);
    kern.greensCrossCompute(Kp, X, Z, s);
    X.setVal(x0 - h, n, 0);
    kern.greensCrossCompute(Km, X, Z, s);
    X.setVal(x0, n, 0);
    double acc = 0.0;
    for(unsigned int m = 0; m < M; m++)
      acc += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    gX.setVal(acc, n, 0);
  }
}

void greensFdGradS(const CKern& kern, CMatrix& gS, const CMatrix& X, const CMatrix& Z,
                   double s, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gS.resize(1, 1);
  const double h = GREENS_FD_EPS * max(1.0, fabs(s));
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  kern.greensCrossCompute(Kp, X, Z, s + h);
  kern.greensCrossCompute(Km, X, Z, max(s - h, 1e-12));
  double acc = 0.0;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      acc += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
  gS.setVal(acc, 0, 0);
}

// Causal g*ψ for Matérn ν=1/2,3/2,5/2 (polynomial × exp decay).
// degree 0: g ∝ e^{-λt}; 1: ∝ t e^{-λt}; 2: ∝ t² e^{-λt}.
void maternCausalGreensKfu(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                           double s, double variance, double lambda, int polyDegree)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(X.getCols() == 1 && Z.getCols() == 1);
  BOUNDCHECK(s > 0.0);
  BOUNDCHECK(lambda > 0.0);
  Kfu.resize(N, M);
  const double sigma = sqrt(variance);
  const double c = greensPsiNorm1d(s);
  double amp = 0.0;
  if(polyDegree == 0)
    amp = sigma * sqrt(2.0 * lambda) * c;
  else if(polyDegree == 1)
    amp = sigma * 2.0 * pow(lambda, 1.5) * c;
  else if(polyDegree == 2)
    amp = sigma * sqrt(4.0 / 3.0) * pow(lambda, 2.5) * c;
  else
    throw ndlexceptions::Error("maternCausalGreensKfu: unsupported polyDegree");

  for(unsigned int n = 0; n < N; n++)
  {
    const double x = X.getVal(n, 0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double z = Z.getVal(m, 0);
      const double mu = z + lambda * s * s;
      const double alpha = (x - mu) / s;
      const double Phi = ndlutil::cumGaussian(alpha);
      const double phi = ndlutil::ngaussian(alpha);
      const double efac = exp(-lambda * (x - z) + 0.5 * lambda * lambda * s * s);
      double shape = 0.0;
      if(polyDegree == 0)
        shape = Phi;
      else if(polyDegree == 1)
      {
        // ∫ (x-τ) e^{λτ} N = efac_raw * [(x-μ)Φ + s φ]; overall efac includes e^{-λx+...}
        shape = (x - mu) * Phi + s * phi;
      }
      else
      {
        // ∫ (x-τ)² e^{λτ} N; I0,I1,I2 without outer e^{-λx}
        const double I0 = Phi;
        const double I1 = mu * Phi - s * phi;
        const double I2 = (mu * mu + s * s) * Phi - s * (mu + x) * phi;
        shape = x * x * I0 - 2.0 * x * I1 + I2;
      }
      Kfu.setVal(amp * efac * shape, n, m);
    }
  }
}

} // namespace

void CExpKern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                  double s) const
{
  // λ = inverseWidth (scaleFactor); g(t)=σ√(2λ) e^{-λt} 1_{t≥0}.
  maternCausalGreensKfu(Kfu, X, Z, s, variance, inverseWidth, 0);
}
void CExpKern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  greensFdGradParams(const_cast<CExpKern&>(*this), g, X, Z, s, gKfu);
}
void CExpKern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const
{
  CMatrix Zmut(Z);
  greensFdGradZ(*this, gZ, X, Zmut, s, gKfu);
}
void CExpKern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const
{
  CMatrix Xmut(X);
  greensFdGradX(*this, gX, Xmut, Z, s, gKfu);
}
void CExpKern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                           const CMatrix& gKfu) const
{
  greensFdGradS(*this, gS, X, Z, s, gKfu);
}

void CMatern32Kern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                       double s) const
{
  maternCausalGreensKfu(Kfu, X, Z, s, variance, scaleFactor(), 1);
}
void CMatern32Kern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                     const CMatrix& gKfu) const
{
  greensFdGradParams(const_cast<CMatern32Kern&>(*this), g, X, Z, s, gKfu);
}
void CMatern32Kern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  CMatrix Zmut(Z);
  greensFdGradZ(*this, gZ, X, Zmut, s, gKfu);
}
void CMatern32Kern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  CMatrix Xmut(X);
  greensFdGradX(*this, gX, Xmut, Z, s, gKfu);
}
void CMatern32Kern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  greensFdGradS(*this, gS, X, Z, s, gKfu);
}

void CMatern52Kern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                       double s) const
{
  maternCausalGreensKfu(Kfu, X, Z, s, variance, scaleFactor(), 2);
}
void CMatern52Kern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                     const CMatrix& gKfu) const
{
  greensFdGradParams(const_cast<CMatern52Kern&>(*this), g, X, Z, s, gKfu);
}
void CMatern52Kern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  CMatrix Zmut(Z);
  greensFdGradZ(*this, gZ, X, Zmut, s, gKfu);
}
void CMatern52Kern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  CMatrix Xmut(X);
  greensFdGradX(*this, gX, Xmut, Z, s, gKfu);
}
void CMatern52Kern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                                const CMatrix& gKfu) const
{
  greensFdGradS(*this, gS, X, Z, s, gKfu);
}

void CStationaryKern::wnCrossComputeHankel(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && Z.getCols() == d);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);

  // Build F(ρ)=√S(ρ)ˆψ(ρ) once; evaluate the Hankel/cosine integral at each ||x-z||.
  vector<double> F;
  double dRho = 0.0;
  buildFGrid(*this, s, WN_HANKEL_NRHO, F, dRho);

  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      Kfu.setVal(hankelKfuAtR(F, dRho, sqrt(r2), d), n, m);
    }
  }
}

void CStationaryKern::wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const
{
  wnCrossComputeHankel(Kfu, X, Z, s);
}

void CStationaryKern::wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                   const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  g.zeros();

  // Central FD of Hankel Kfu w.r.t. each raw kernel parameter.
  CStationaryKern* mutableThis = const_cast<CStationaryKern*>(this);
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  for(unsigned int p = 0; p < nParams; p++)
  {
    const double p0 = getParam(p);
    const double h = WN_FD_EPS * max(1.0, fabs(p0));
    mutableThis->setParam(p0 + h, p);
    wnCrossComputeHankel(Kp, X, Z, s);
    mutableThis->setParam(p0 - h, p);
    wnCrossComputeHankel(Km, X, Z, s);
    mutableThis->setParam(p0, p);
    double gp = 0.0;
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int m = 0; m < M; m++)
        gp += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / (2.0 * h);
    g.setVal(gp, p);
  }
}

void CStationaryKern::wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                              const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gZ.resize(M, d);
  gZ.zeros();

  vector<double> F;
  double dRho = 0.0;
  buildFGrid(*this, s, WN_HANKEL_NRHO, F, dRho);

  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double r = sqrt(r2);
      if(r < 1e-14)
        continue; // ∂K/∂z = 0 by radial symmetry at coincidence
      const double h = WN_DKDR_EPS * max(1.0, r);
      const double dKdr = (hankelKfuAtR(F, dRho, r + h, d) - hankelKfuAtR(F, dRho, max(r - h, 0.0), d))
        / ((r + h) - max(r - h, 0.0));
      const double scale = gKfu.getVal(n, m) * dKdr / r;
      // ∂r/∂z_q = -(x_q - z_q)/r  ⇒  ∂K/∂z_q = dKdr * ∂r/∂z_q
      for(unsigned int q = 0; q < d; q++)
        gZ.addVal(-scale * (X.getVal(n, q) - Z.getVal(m, q)), m, q);
    }
  }
}

void CStationaryKern::wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                              const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gX.resize(N, d);
  gX.zeros();

  vector<double> F;
  double dRho = 0.0;
  buildFGrid(*this, s, WN_HANKEL_NRHO, F, dRho);

  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double r = sqrt(r2);
      if(r < 1e-14)
        continue;
      const double h = WN_DKDR_EPS * max(1.0, r);
      const double dKdr = (hankelKfuAtR(F, dRho, r + h, d) - hankelKfuAtR(F, dRho, max(r - h, 0.0), d))
        / ((r + h) - max(r - h, 0.0));
      const double scale = gKfu.getVal(n, m) * dKdr / r;
      // ∂r/∂x_q = (x_q - z_q)/r
      for(unsigned int q = 0; q < d; q++)
        gX.addVal(scale * (X.getVal(n, q) - Z.getVal(m, q)), n, q);
    }
  }
}

void CStationaryKern::wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                              const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gS.resize(1, 1);
  const double h = WN_FD_EPS * max(1.0, fabs(s));
  CMatrix Kp(N, M);
  CMatrix Km(N, M);
  wnCrossComputeHankel(Kp, X, Z, s + h);
  wnCrossComputeHankel(Km, X, Z, max(s - h, 0.5 * s));
  const double hEff = (s + h) - max(s - h, 0.5 * s);
  double gs = 0.0;
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
      gs += gKfu.getVal(n, m) * (Kp.getVal(n, m) - Km.getVal(n, m)) / hEff;
  gS.setVal(gs, 0);
}

// ---- White ----
double CWhiteKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  checkPsiInputs(mu, S, getInputDim());
  return variance * static_cast<double>(mu.getRows());
}
void CWhiteKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  Psi1.resize(mu.getRows(), Z.getRows());
  Psi1.zeros();
}
void CWhiteKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  Psi2.resize(Z.getRows(), Z.getRows());
  Psi2.zeros();
  Psi2.setSymmetric(true);
}
void CWhiteKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                            const CMatrix& dL_dpsi0, const CMatrix& /*dL_dpsi1*/, const CMatrix& /*dL_dpsi2*/,
                            const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                            bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  checkPsiInputs(mu, S, Q);
  checkPsiZ(Z, Q);
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);
  double g = 0.0;
  for(unsigned int n = 0; n < N; n++)
    g += dL_dpsi0.getVal(n);
  gParams.addVal(g, 0);
}

// ---- Bias ----
double CBiasKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  checkPsiInputs(mu, S, getInputDim());
  return variance * static_cast<double>(mu.getRows());
}
void CBiasKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  Psi1.resize(mu.getRows(), Z.getRows());
  Psi1.setVals(variance);
}
void CBiasKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  Psi2.resize(Z.getRows(), Z.getRows());
  Psi2.setVals(variance * variance * static_cast<double>(mu.getRows()));
  Psi2.setSymmetric(true);
}
void CBiasKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                           const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                           const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                           bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  checkPsiInputs(mu, S, Q);
  checkPsiZ(Z, Q);
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);
  double g = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    g += dL_dpsi0.getVal(n);
    for(unsigned int m = 0; m < M; m++)
      g += dL_dpsi1.getVal(n, m);
  }
  // psi2 = N * var^2 * ones → d/dvar = 2 N var * sum(dL_dpsi2)
  double sum2 = 0.0;
  for(unsigned int m1 = 0; m1 < M; m1++)
    for(unsigned int m2 = 0; m2 < M; m2++)
      sum2 += dL_dpsi2.getVal(m1, m2);
  g += 2.0 * variance * static_cast<double>(N) * sum2;
  gParams.addVal(g, 0);
}

void CWhiteKern::wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double /*s*/) const
{
  Kfu.resize(X.getRows(), Z.getRows());
  Kfu.zeros();
}
void CWhiteKern::wnGradParams(CMatrix& g, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                              const CMatrix& /*gKfu*/) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
}
void CWhiteKern::wnGradZ(CMatrix& gZ, const CMatrix& /*X*/, const CMatrix& Z, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gZ.resize(Z.getRows(), Z.getCols());
  gZ.zeros();
}
void CWhiteKern::wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& /*Z*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
}
void CWhiteKern::wnGradS(CMatrix& gS, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gS.resize(1, 1);
  gS.zeros();
}

void CWhiteKern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                    double /*s*/) const
{
  Kfu.resize(X.getRows(), Z.getRows());
  Kfu.zeros();
}
void CWhiteKern::greensGradParams(CMatrix& g, const CMatrix& /*X*/, const CMatrix& /*Z*/,
                                  double /*s*/, const CMatrix& /*gKfu*/) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
}
void CWhiteKern::greensGradZ(CMatrix& gZ, const CMatrix& /*X*/, const CMatrix& Z, double /*s*/,
                             const CMatrix& /*gKfu*/) const
{
  gZ.resize(Z.getRows(), Z.getCols());
  gZ.zeros();
}
void CWhiteKern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& /*Z*/, double /*s*/,
                             const CMatrix& /*gKfu*/) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
}
void CWhiteKern::greensGradS(CMatrix& gS, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/,
                             const CMatrix& /*gKfu*/) const
{
  gS.resize(1, 1);
  gS.zeros();
}

void CWhiteKern::wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double /*s*/) const
{
  Kfu.resize(X.getRows(), W.getRows());
  Kfu.zeros();
}
void CWhiteKern::wsGradParams(CMatrix& g, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                              const CMatrix& /*gKfu*/) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
}
void CWhiteKern::wsGradW(CMatrix& gW, const CMatrix& /*X*/, const CMatrix& W, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gW.resize(W.getRows(), W.getCols());
  gW.zeros();
}
void CWhiteKern::wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& /*W*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
}
void CWhiteKern::wsGradS(CMatrix& gS, const CMatrix& /*X*/, const CMatrix& /*W*/, double /*s*/,
                         const CMatrix& /*gKfu*/) const
{
  gS.resize(1, 1);
  gS.zeros();
}

void CWhiteKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                     const CMatrix& /*a*/, double /*s*/) const
{
  Kfu.resize(X.getRows(), V.getRows());
  Kfu.zeros();
}
void CWhiteKern::wsRidgeGradParams(CMatrix& g, const CMatrix& /*X*/, const CMatrix& /*V*/,
                                   const CMatrix& /*a*/, double /*s*/,
                                   const CMatrix& /*gKfu*/) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
}
void CWhiteKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& /*V*/,
                              const CMatrix& /*a*/, double /*s*/,
                              const CMatrix& /*gKfu*/) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
}
void CWhiteKern::wsRidgeGradS(CMatrix& gS, const CMatrix& /*X*/, const CMatrix& /*V*/,
                              const CMatrix& /*a*/, double /*s*/,
                              const CMatrix& /*gKfu*/) const
{
  gS.resize(1, 1);
  gS.zeros();
}
void CWhiteKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& /*X*/,
                               const CMatrix& V, const CMatrix& a, double /*s*/,
                               const CMatrix& /*gKfu*/) const
{
  gV.resize(V.getRows(), V.getCols());
  gV.zeros();
  ga.resize(a.getRows(), 1);
  ga.zeros();
}

void CBiasKern::wnCrossCompute(CMatrix& /*Kfu*/, const CMatrix& /*X*/, const CMatrix& /*Z*/, double /*s*/) const
{
  throw ndlexceptions::Error(
    "Bias kernel has no L2 square-root: white-noise inducing is not defined for bias. "
    "Remove CBiasKern from the compound, or use point inducing.");
}

// ---- Linear ----
double CLinKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  checkPsiInputs(mu, S, getInputDim());
  double s = 0.0;
  for(unsigned int n = 0; n < mu.getRows(); n++)
    for(unsigned int q = 0; q < getInputDim(); q++)
      s += variance * (mu.getVal(n, q) * mu.getVal(n, q) + S.getVal(n, q));
  return s;
}
void CLinKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  Psi1.resize(mu.getRows(), Z.getRows());
  Psi1.gemm(mu, Z, variance, 0.0, "n", "t");
}
void CLinKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  CMatrix Psi1(N, M);
  psi1(Psi1, mu, S, Z);
  // psi2 = Psi1^T Psi1 + Z (var^2 diag(sum_n S_nq)) Z^T  — GPy: tdot(psi1.T) + (S.sum(0)*Zv) @ Zv.T
  Psi2.resize(M, M);
  Psi2.gemm(Psi1, Psi1, 1.0, 0.0, "t", "n");
  vector<double> Ssum(Q, 0.0);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int q = 0; q < Q; q++)
      Ssum[q] += S.getVal(n, q);
  for(unsigned int m1 = 0; m1 < M; m1++)
  {
    for(unsigned int m2 = 0; m2 <= m1; m2++)
    {
      double extra = 0.0;
      for(unsigned int q = 0; q < Q; q++)
        extra += Ssum[q] * (variance * Z.getVal(m1, q)) * (variance * Z.getVal(m2, q));
      Psi2.addVal(extra, m1, m2);
      if(m1 != m2)
        Psi2.addVal(extra, m2, m1);
    }
  }
  Psi2.setSymmetric(true);
}
void CLinKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                          const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                          const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                          bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  checkPsiInputs(mu, S, Q);
  checkPsiZ(Z, Q);
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);

  // Symmetrise dL_dpsi2
  CMatrix dL2(M, M);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < M; j++)
      dL2.setVal(0.5 * (dL_dpsi2.getVal(i, j) + dL_dpsi2.getVal(j, i)), i, j);

  double gVar = 0.0;
  // psi0 + psi1 contributions (GPy linear_psi_comp)
  for(unsigned int n = 0; n < N; n++)
  {
    const double d0 = dL_dpsi0.getVal(n);
    for(unsigned int q = 0; q < Q; q++)
    {
      const double muq = mu.getVal(n, q);
      const double Snq = S.getVal(n, q);
      gVar += d0 * (muq * muq + Snq);
      gMu.addVal(2.0 * d0 * variance * muq, n, q);
      gS.addVal(d0 * variance, n, q);
    }
  }
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      const double d1 = dL_dpsi1.getVal(n, m);
      for(unsigned int q = 0; q < Q; q++)
      {
        gVar += d1 * mu.getVal(n, q) * Z.getVal(m, q);
        gMu.addVal(d1 * variance * Z.getVal(m, q), n, q);
        gZ.addVal(d1 * variance * mu.getVal(n, q), m, q);
      }
    }
  }

  // psi2: common_sum = mu @ (var Z)^T = Psi1
  CMatrix Psi1(N, M);
  psi1(Psi1, mu, S, Z);
  const double var2 = variance * variance;
  for(unsigned int q = 0; q < Q; q++)
  {
    double Z_expect = 0.0;
    for(unsigned int m1 = 0; m1 < M; m1++)
      for(unsigned int m2 = 0; m2 < M; m2++)
        Z_expect += dL2.getVal(m1, m2) * Z.getVal(m1, q) * Z.getVal(m2, q);

    double Ssum = 0.0;
    for(unsigned int n = 0; n < N; n++)
      Ssum += S.getVal(n, q);
    gVar += 2.0 * Ssum * variance * Z_expect;

    for(unsigned int n = 0; n < N; n++)
    {
      double common_expect_q = 0.0;
      for(unsigned int m1 = 0; m1 < M; m1++)
      {
        double row = 0.0;
        for(unsigned int m2 = 0; m2 < M; m2++)
          row += (dL2.getVal(m1, m2) + dL2.getVal(m2, m1)) * Z.getVal(m2, q);
        common_expect_q += Psi1.getVal(n, m1) * row;
      }
      // GPy: common_expect = common_sum @ (dL2T @ Z); dL_dmu = common_expect * var
      // Simpler path matching _psiDerivativecomputations_block for 2d dL_dpsi2:
      gMu.addVal(0.0, n, q); // filled below
    }
  }

  // Clearer psi2 grads following GPy 2d branch
  CMatrix dL2T(M, M);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < M; j++)
      dL2T.setVal(dL2.getVal(i, j) + dL2.getVal(j, i), i, j);

  CMatrix Zv(M, Q);
  for(unsigned int m = 0; m < M; m++)
    for(unsigned int q = 0; q < Q; q++)
      Zv.setVal(variance * Z.getVal(m, q), m, q);

  // common_sum = Psi1 (N x M)
  CMatrix common_expect(N, Q); // (common_sum @ (dL2T @ Z)) 
  CMatrix dL2TZ(M, Q);
  dL2TZ.gemm(dL2T, Z, 1.0, 0.0, "n", "n");
  common_expect.gemm(Psi1, dL2TZ, 1.0, 0.0, "n", "n");

  for(unsigned int n = 0; n < N; n++)
    for(unsigned int q = 0; q < Q; q++)
    {
      gVar += common_expect.getVal(n, q) * mu.getVal(n, q);
      gMu.addVal(common_expect.getVal(n, q) * variance, n, q);
      // dS from psi2: Z_expect * var^2 for each n
    }

  for(unsigned int q = 0; q < Q; q++)
  {
    double Z_expect = 0.0;
    for(unsigned int m1 = 0; m1 < M; m1++)
      for(unsigned int m2 = 0; m2 < M; m2++)
        Z_expect += dL2.getVal(m1, m2) * Z.getVal(m1, q) * Z.getVal(m2, q);
    for(unsigned int n = 0; n < N; n++)
      gS.addVal(Z_expect * var2, n, q);
  }

  // dZ from psi2: var2 * S.sum * (dL2T @ Z) + (Z2_expect)^T @ (var * mu)
  // Z2_expect = common_sum.T @ dL2T  → (M x N)(N?) GPy: Z2_expect = inner(common_sum, dL2T) → N x M
  CMatrix Z2_expect(N, M);
  Z2_expect.gemm(Psi1, dL2T, 1.0, 0.0, "n", "n");
  CMatrix Z1_expect(M, Q);
  Z1_expect.gemm(dL2T, Z, 1.0, 0.0, "n", "n");

  vector<double> Ssum(Q, 0.0);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int q = 0; q < Q; q++)
      Ssum[q] += S.getVal(n, q);

  for(unsigned int m = 0; m < M; m++)
    for(unsigned int q = 0; q < Q; q++)
    {
      double g = var2 * Ssum[q] * Z1_expect.getVal(m, q);
      for(unsigned int n = 0; n < N; n++)
        g += Z2_expect.getVal(n, m) * variance * mu.getVal(n, q);
      gZ.addVal(g, m, q);
    }

  // Remove double-counting of Z_expect in gVar from the incomplete first psi2 loop —
  // the first loop already added 2*Ssum*var*Z_expect; second adds common_expect*mu. Good.
  // But first incomplete loop also had empty gMu.addVal(0) — harmless.

  gParams.addVal(gVar, 0);
}

// ---- RBF isotropic ----
static vector<double> isoLengthscale2(double inverseWidth, unsigned int Q)
{
  vector<double> l2(Q, 1.0 / inverseWidth);
  return l2;
}

double CRbfKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  checkPsiInputs(mu, S, getInputDim());
  return variance * static_cast<double>(mu.getRows());
}
void CRbfKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  rbfPsi1(Psi1, variance, isoLengthscale2(inverseWidth, getInputDim()), mu, S, Z);
}
void CRbfKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  rbfPsi2(Psi2, variance, isoLengthscale2(inverseWidth, getInputDim()), mu, S, Z);
}
void CRbfKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                          const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                          const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                          bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  checkPsiInputs(mu, S, Q);
  checkPsiZ(Z, Q);
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);

  vector<double> l2 = isoLengthscale2(inverseWidth, Q);
  vector<double> gL(Q, 0.0);
  double gVar = 0.0;
  CMatrix gZloc(M, Q);
  CMatrix gMuloc(N, Q);
  CMatrix gSloc(N, Q);
  rbfGradPsi(gL, gZloc, gMuloc, gSloc, gVar, dL_dpsi0, dL_dpsi1, dL_dpsi2, variance, l2, mu, S, Z);

  // Map dL/dℓ → dL/dγ with ℓ = γ^{-1/2}, ∂ℓ/∂γ = -0.5 ℓ / γ
  double gGamma = 0.0;
  const double ell = 1.0 / sqrt(inverseWidth);
  for(unsigned int q = 0; q < Q; q++)
    gGamma += gL[q] * (-0.5 * ell / inverseWidth);

  gParams.addVal(gGamma, 0);
  gParams.addVal(gVar, 1);
  for(unsigned int m = 0; m < M; m++)
    for(unsigned int q = 0; q < Q; q++)
      gZ.addVal(gZloc.getVal(m, q), m, q);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int q = 0; q < Q; q++)
    {
      gMu.addVal(gMuloc.getVal(n, q), n, q);
      gS.addVal(gSloc.getVal(n, q), n, q);
    }
}

// CIP-001C: isotropic RBF × Gaussian white-noise windows.
void CRbfKern::wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && Z.getCols() == d);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  const double ell = 1.0 / sqrt(inverseWidth);
  const double sigma = sqrt(variance);
  const double v = ell * ell + 2.0 * s * s;
  const double amp = sigma * pow(2.0 * sqrt(2.0) * ell * s / v, 0.5 * (double)d);
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      Kfu.setVal(amp * exp(-r2 / v), n, m);
    }
  }
}

void CRbfKern::wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                            const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  const double ell = 1.0 / sqrt(inverseWidth);
  const double v = ell * ell + 2.0 * s * s;
  const double sigma = sqrt(variance);
  const double amp = sigma * pow(2.0 * sqrt(2.0) * ell * s / v, 0.5 * (double)d);
  const double dlogK_dell_base = 0.5 * (double)d * (1.0 / ell - 2.0 * ell / v);
  double gEll = 0.0;
  double gVar = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double k = amp * exp(-r2 / v);
      const double cg = gKfu.getVal(n, m);
      const double dlogK_dell = dlogK_dell_base + 2.0 * ell * r2 / (v * v);
      gEll += cg * k * dlogK_dell;
      // ∂K/∂var = K / (2 var)
      gVar += cg * k / (2.0 * variance);
    }
  }
  // ∂ℓ/∂γ = -0.5 ℓ / γ
  const double gGamma = gEll * (-0.5 * ell / inverseWidth);
  g.setVal(gGamma, 0);
  g.setVal(gVar, 1);
}

void CRbfKern::wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gZ.resize(M, d);
  gZ.zeros();
  const double ell = 1.0 / sqrt(inverseWidth);
  const double v = ell * ell + 2.0 * s * s;
  const double sigma = sqrt(variance);
  const double amp = sigma * pow(2.0 * sqrt(2.0) * ell * s / v, 0.5 * (double)d);
  const double twoOverV = 2.0 / v;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double k = amp * exp(-r2 / v);
      const double cg = gKfu.getVal(n, m) * k * twoOverV;
      for(unsigned int q = 0; q < d; q++)
        gZ.addVal(cg * (X.getVal(n, q) - Z.getVal(m, q)), m, q);
    }
  }
}

void CRbfKern::wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gX.resize(N, d);
  gX.zeros();
  const double ell = 1.0 / sqrt(inverseWidth);
  const double v = ell * ell + 2.0 * s * s;
  const double sigma = sqrt(variance);
  const double amp = sigma * pow(2.0 * sqrt(2.0) * ell * s / v, 0.5 * (double)d);
  const double twoOverV = 2.0 / v;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double k = amp * exp(-r2 / v);
      // ∇_x log Kfu = -∇_z log Kfu = -2(x-z)/v
      const double cg = gKfu.getVal(n, m) * k * (-twoOverV);
      for(unsigned int q = 0; q < d; q++)
        gX.addVal(cg * (X.getVal(n, q) - Z.getVal(m, q)), n, q);
    }
  }
}

void CRbfKern::wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                       const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gS.resize(1, 1);
  const double ell = 1.0 / sqrt(inverseWidth);
  const double v = ell * ell + 2.0 * s * s;
  const double sigma = sqrt(variance);
  const double amp = sigma * pow(2.0 * sqrt(2.0) * ell * s / v, 0.5 * (double)d);
  const double dlogK_ds_base = 0.5 * (double)d * (1.0 / s - 4.0 * s / v);
  double gs = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double r2 = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        r2 += dz * dz;
      }
      const double k = amp * exp(-r2 / v);
      const double dlogK_ds = dlogK_ds_base + 4.0 * s * r2 / (v * v);
      gs += gKfu.getVal(n, m) * k * dlogK_ds;
    }
  }
  gS.setVal(gs, 0);
}

// ---- RBF ARD ----
static vector<double> ardLengthscale2(double inverseWidth, const CMatrix& scales)
{
  vector<double> l2(scales.getCols());
  for(unsigned int q = 0; q < scales.getCols(); q++)
  {
    const double s = scales.getVal(q);
    BOUNDCHECK(s > 0.0);
    l2[q] = 1.0 / (inverseWidth * s);
  }
  return l2;
}

double CRbfardKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  checkPsiInputs(mu, S, getInputDim());
  return variance * static_cast<double>(mu.getRows());
}
void CRbfardKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  rbfPsi1(Psi1, variance, ardLengthscale2(inverseWidth, scales), mu, S, Z);
}
void CRbfardKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  checkPsiInputs(mu, S, getInputDim());
  checkPsiZ(Z, getInputDim());
  rbfPsi2(Psi2, variance, ardLengthscale2(inverseWidth, scales), mu, S, Z);
}
void CRbfardKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                             const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                             const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                             bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  checkPsiInputs(mu, S, Q);
  checkPsiZ(Z, Q);
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);

  vector<double> l2 = ardLengthscale2(inverseWidth, scales);
  vector<double> gL(Q, 0.0);
  double gVar = 0.0;
  CMatrix gZloc(M, Q);
  CMatrix gMuloc(N, Q);
  CMatrix gSloc(N, Q);
  rbfGradPsi(gL, gZloc, gMuloc, gSloc, gVar, dL_dpsi0, dL_dpsi1, dL_dpsi2, variance, l2, mu, S, Z);

  // ℓ_q = (γ s_q)^{-1/2}; ∂ℓ/∂γ = -0.5 ℓ/γ; ∂ℓ/∂s = -0.5 ℓ/s
  double gGamma = 0.0;
  for(unsigned int q = 0; q < Q; q++)
  {
    const double s = scales.getVal(q);
    const double ell = sqrt(l2[q]);
    gGamma += gL[q] * (-0.5 * ell / inverseWidth);
    gParams.addVal(gL[q] * (-0.5 * ell / s), q + 2);
  }
  gParams.addVal(gGamma, 0);
  gParams.addVal(gVar, 1);
  for(unsigned int m = 0; m < M; m++)
    for(unsigned int q = 0; q < Q; q++)
      gZ.addVal(gZloc.getVal(m, q), m, q);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int q = 0; q < Q; q++)
    {
      gMu.addVal(gMuloc.getVal(n, q), n, q);
      gS.addVal(gSloc.getVal(n, q), n, q);
    }
}

// CIP-001C: RBF-ARD × shared-s Gaussian windows (product over dims).
void CRbfardKern::wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && Z.getCols() == d);
  BOUNDCHECK(s > 0.0);
  Kfu.resize(N, M);
  const double sigma = sqrt(variance);
  vector<double> ell(d);
  vector<double> v(d);
  double amp = sigma;
  for(unsigned int q = 0; q < d; q++)
  {
    const double aq = scales.getVal(q);
    BOUNDCHECK(aq > 0.0);
    ell[q] = 1.0 / sqrt(inverseWidth * aq);
    v[q] = ell[q] * ell[q] + 2.0 * s * s;
    amp *= sqrt(2.0 * sqrt(2.0) * ell[q] * s / v[q]);
  }
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double expo = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        expo += dz * dz / v[q];
      }
      Kfu.setVal(amp * exp(-expo), n, m);
    }
  }
}

void CRbfardKern::wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                               const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  const double sigma = sqrt(variance);
  vector<double> ell(d);
  vector<double> v(d);
  double amp = sigma;
  for(unsigned int q = 0; q < d; q++)
  {
    const double aq = scales.getVal(q);
    ell[q] = 1.0 / sqrt(inverseWidth * aq);
    v[q] = ell[q] * ell[q] + 2.0 * s * s;
    amp *= sqrt(2.0 * sqrt(2.0) * ell[q] * s / v[q]);
  }
  double gGamma = 0.0;
  double gVar = 0.0;
  vector<double> gScale(d, 0.0);
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double expo = 0.0;
      vector<double> dz2(d);
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        dz2[q] = dz * dz;
        expo += dz2[q] / v[q];
      }
      const double k = amp * exp(-expo);
      const double cg = gKfu.getVal(n, m);
      gVar += cg * k / (2.0 * variance);
      for(unsigned int q = 0; q < d; q++)
      {
        // ∂ log K / ∂ℓ_q = 1/2 (1/ℓ_q - 2ℓ_q/v_q) + 2ℓ_q dz2_q / v_q^2
        const double dlog_dell = 0.5 * (1.0 / ell[q] - 2.0 * ell[q] / v[q])
          + 2.0 * ell[q] * dz2[q] / (v[q] * v[q]);
        const double dK_dell = cg * k * dlog_dell;
        // ℓ_q = (γ a_q)^{-1/2}; ∂ℓ/∂γ = -0.5 ℓ/γ; ∂ℓ/∂a = -0.5 ℓ/a
        gGamma += dK_dell * (-0.5 * ell[q] / inverseWidth);
        gScale[q] += dK_dell * (-0.5 * ell[q] / scales.getVal(q));
      }
    }
  }
  g.setVal(gGamma, 0);
  g.setVal(gVar, 1);
  for(unsigned int q = 0; q < d; q++)
    g.setVal(gScale[q], q + 2);
}

void CRbfardKern::wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gZ.resize(M, d);
  gZ.zeros();
  const double sigma = sqrt(variance);
  vector<double> ell(d);
  vector<double> v(d);
  double amp = sigma;
  for(unsigned int q = 0; q < d; q++)
  {
    ell[q] = 1.0 / sqrt(inverseWidth * scales.getVal(q));
    v[q] = ell[q] * ell[q] + 2.0 * s * s;
    amp *= sqrt(2.0 * sqrt(2.0) * ell[q] * s / v[q]);
  }
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double expo = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        expo += dz * dz / v[q];
      }
      const double k = amp * exp(-expo);
      const double cg = gKfu.getVal(n, m) * k;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        gZ.addVal(cg * 2.0 * dz / v[q], m, q);
      }
    }
  }
}

void CRbfardKern::wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gX.resize(N, d);
  gX.zeros();
  const double sigma = sqrt(variance);
  vector<double> ell(d);
  vector<double> v(d);
  double amp = sigma;
  for(unsigned int q = 0; q < d; q++)
  {
    ell[q] = 1.0 / sqrt(inverseWidth * scales.getVal(q));
    v[q] = ell[q] * ell[q] + 2.0 * s * s;
    amp *= sqrt(2.0 * sqrt(2.0) * ell[q] * s / v[q]);
  }
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double expo = 0.0;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        expo += dz * dz / v[q];
      }
      const double k = amp * exp(-expo);
      const double cg = gKfu.getVal(n, m) * k;
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        gX.addVal(cg * (-2.0 * dz / v[q]), n, q);
      }
    }
  }
}

void CRbfardKern::wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                          const CMatrix& gKfu) const
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(s > 0.0);
  gS.resize(1, 1);
  const double sigma = sqrt(variance);
  vector<double> ell(d);
  vector<double> v(d);
  double amp = sigma;
  for(unsigned int q = 0; q < d; q++)
  {
    ell[q] = 1.0 / sqrt(inverseWidth * scales.getVal(q));
    v[q] = ell[q] * ell[q] + 2.0 * s * s;
    amp *= sqrt(2.0 * sqrt(2.0) * ell[q] * s / v[q]);
  }
  double gs = 0.0;
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int m = 0; m < M; m++)
    {
      double expo = 0.0;
      vector<double> dz2(d);
      for(unsigned int q = 0; q < d; q++)
      {
        const double dz = X.getVal(n, q) - Z.getVal(m, q);
        dz2[q] = dz * dz;
        expo += dz2[q] / v[q];
      }
      const double k = amp * exp(-expo);
      double dlog = 0.0;
      for(unsigned int q = 0; q < d; q++)
        dlog += 0.5 * (1.0 / s - 4.0 * s / v[q]) + 4.0 * s * dz2[q] / (v[q] * v[q]);
      gs += gKfu.getVal(n, m) * k * dlog;
    }
  }
  gS.setVal(gs, 0);
}

// ---- Compound ----
double CCmpndKern::psi0(const CMatrix& mu, const CMatrix& S) const
{
  double s = 0.0;
  for(size_t i = 0; i < components.size(); i++)
    s += components[i]->psi0(mu, S);
  return s;
}
void CCmpndKern::psi1(CMatrix& Psi1, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  DIMENSIONMATCH(components.size() > 0);
  components[0]->psi1(Psi1, mu, S, Z);
  CMatrix tmp;
  for(size_t i = 1; i < components.size(); i++)
  {
    components[i]->psi1(tmp, mu, S, Z);
    Psi1.axpy(tmp, 1.0);
  }
}
void CCmpndKern::psi2(CMatrix& Psi2, const CMatrix& mu, const CMatrix& S, const CMatrix& Z) const
{
  DIMENSIONMATCH(components.size() > 0);
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  components[0]->psi2(Psi2, mu, S, Z);
  CMatrix tmp;
  for(size_t i = 1; i < components.size(); i++)
  {
    components[i]->psi2(tmp, mu, S, Z);
    Psi2.axpy(tmp, 1.0);
  }
  // Cross terms (GPy Add.psi2): skip White; Bias x other → var * (psi1_sum[:,None]+psi1_sum[None,:]);
  // else einsum psi1_i, psi1_j
  for(size_t i = 0; i < components.size(); i++)
  {
    for(size_t j = i + 1; j < components.size(); j++)
    {
      CKern* p1 = components[i].get();
      CKern* p2 = components[j].get();
      if(p1->getType() == "white" || p2->getType() == "white")
        continue;
      if(p1->getType() == "bias" && (p2->getType() == "rbf" || p2->getType() == "rbfard" || p2->getType() == "lin"))
      {
        CMatrix P1;
        p2->psi1(P1, mu, S, Z);
        for(unsigned int m1 = 0; m1 < M; m1++)
        {
          double s1 = 0.0;
          for(unsigned int n = 0; n < N; n++)
            s1 += P1.getVal(n, m1);
          for(unsigned int m2 = 0; m2 < M; m2++)
          {
            double s2 = 0.0;
            for(unsigned int n = 0; n < N; n++)
              s2 += P1.getVal(n, m2);
            const double addv = p1->getVariance() * (s1 + s2);
            Psi2.addVal(addv, m1, m2);
          }
        }
      }
      else if(p2->getType() == "bias" && (p1->getType() == "rbf" || p1->getType() == "rbfard" || p1->getType() == "lin"))
      {
        CMatrix P1;
        p1->psi1(P1, mu, S, Z);
        for(unsigned int m1 = 0; m1 < M; m1++)
        {
          double s1 = 0.0;
          for(unsigned int n = 0; n < N; n++)
            s1 += P1.getVal(n, m1);
          for(unsigned int m2 = 0; m2 < M; m2++)
          {
            double s2 = 0.0;
            for(unsigned int n = 0; n < N; n++)
              s2 += P1.getVal(n, m2);
            const double addv = p2->getVariance() * (s1 + s2);
            Psi2.addVal(addv, m1, m2);
          }
        }
      }
      else if(p1->getType() != "bias" && p2->getType() != "bias")
      {
        CMatrix A, B;
        p1->psi1(A, mu, S, Z);
        p2->psi1(B, mu, S, Z);
        // sum_n (A[n,:]^T B[n,:] + B[n,:]^T A[n,:])
        for(unsigned int n = 0; n < N; n++)
        {
          for(unsigned int m1 = 0; m1 < M; m1++)
          {
            for(unsigned int m2 = 0; m2 < M; m2++)
            {
              const double v = A.getVal(n, m1) * B.getVal(n, m2) + B.getVal(n, m1) * A.getVal(n, m2);
              Psi2.addVal(v, m1, m2);
            }
          }
        }
      }
      else
      {
        throw ndlexceptions::NotImplementedError("psi2 cross term not implemented for these compound parts");
      }
    }
  }
  Psi2.setSymmetric(true);
}

void CCmpndKern::getGradPsi(CMatrix& gParams, CMatrix& gZ, CMatrix& gMu, CMatrix& gS,
                            const CMatrix& dL_dpsi0, const CMatrix& dL_dpsi1, const CMatrix& dL_dpsi2,
                            const CMatrix& mu, const CMatrix& S, const CMatrix& Z,
                            bool add) const
{
  const unsigned int N = mu.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int Q = getInputDim();
  zeroGradOutputs(gParams, gZ, gMu, gS, getNumParams(), N, M, Q, add);

  // tmp = dL_dpsi2.sum(0) + dL_dpsi2.sum(1)  (M,)
  vector<double> tmp(M, 0.0);
  for(unsigned int m1 = 0; m1 < M; m1++)
    for(unsigned int m2 = 0; m2 < M; m2++)
    {
      tmp[m1] += dL_dpsi2.getVal(m1, m2);
      tmp[m2] += dL_dpsi2.getVal(m1, m2);
    }

  unsigned int paramOffset = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    CKern* p1 = components[i].get();
    CMatrix eff_dL_dpsi1 = dL_dpsi1;
    // copy
    eff_dL_dpsi1.deepCopy(dL_dpsi1);
    for(size_t j = 0; j < components.size(); j++)
    {
      if(j == i)
        continue;
      CKern* p2 = components[j].get();
      if(p2->getType() == "white")
        continue;
      if(p2->getType() == "bias")
      {
        const double v = p2->getVariance();
        for(unsigned int n = 0; n < N; n++)
          for(unsigned int m = 0; m < M; m++)
            eff_dL_dpsi1.addVal(tmp[m] * v, n, m);
      }
      else
      {
        CMatrix P2;
        p2->psi1(P2, mu, S, Z);
        for(unsigned int n = 0; n < N; n++)
          for(unsigned int m = 0; m < M; m++)
            eff_dL_dpsi1.addVal(tmp[m] * P2.getVal(n, m), n, m);
      }
    }

    CMatrix gP(1, p1->getNumParams());
    CMatrix gZc(M, Q);
    CMatrix gMuc(N, Q);
    CMatrix gSc(N, Q);
    p1->getGradPsi(gP, gZc, gMuc, gSc, dL_dpsi0, eff_dL_dpsi1, dL_dpsi2, mu, S, Z, false);
    for(unsigned int p = 0; p < p1->getNumParams(); p++)
      gParams.addVal(gP.getVal(p), paramOffset + p);
    for(unsigned int m = 0; m < M; m++)
      for(unsigned int q = 0; q < Q; q++)
        gZ.addVal(gZc.getVal(m, q), m, q);
    for(unsigned int n = 0; n < N; n++)
      for(unsigned int q = 0; q < Q; q++)
      {
        gMu.addVal(gMuc.getVal(n, q), n, q);
        gS.addVal(gSc.getVal(n, q), n, q);
      }
    paramOffset += p1->getNumParams();
  }
}

void CCmpndKern::wnCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z, double s) const
{
  DIMENSIONMATCH(components.size() > 0);
  // Shared white-noise drive: Kfu = sum_c g_c * psi; Kuu unchanged (inducing-side).
  components[0]->wnCrossCompute(Kfu, X, Z, s);
  CMatrix tmp;
  for(size_t i = 1; i < components.size(); i++)
  {
    components[i]->wnCrossCompute(tmp, X, Z, s);
    Kfu.axpy(tmp, 1.0);
  }
}

void CCmpndKern::wnGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                              const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->wnGradParams(subg, X, Z, s, gKfu);
    g.setMatrix(0, start, subg);
    start += components[i]->getNumParams();
  }
}

void CCmpndKern::wnGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                         const CMatrix& gKfu) const
{
  gZ.resize(Z.getRows(), Z.getCols());
  gZ.zeros();
  CMatrix tmp;
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->wnGradZ(tmp, X, Z, s, gKfu);
    gZ.axpy(tmp, 1.0);
  }
}

void CCmpndKern::wnGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                         const CMatrix& gKfu) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
  CMatrix tmp;
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->wnGradX(tmp, X, Z, s, gKfu);
    gX.axpy(tmp, 1.0);
  }
}

void CCmpndKern::wnGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                         const CMatrix& gKfu) const
{
  gS.resize(1, 1);
  gS.zeros();
  CMatrix tmp(1, 1);
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->wnGradS(tmp, X, Z, s, gKfu);
    gS.axpy(tmp, 1.0);
  }
}

void CCmpndKern::greensCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& Z,
                                    double s) const
{
  DIMENSIONMATCH(components.size() > 0);
  components[0]->greensCrossCompute(Kfu, X, Z, s);
  CMatrix tmp;
  for(size_t i = 1; i < components.size(); i++)
  {
    components[i]->greensCrossCompute(tmp, X, Z, s);
    Kfu.axpy(tmp, 1.0);
  }
}

void CCmpndKern::greensGradParams(CMatrix& g, const CMatrix& X, const CMatrix& Z, double s,
                                  const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->greensGradParams(subg, X, Z, s, gKfu);
    g.setMatrix(0, start, subg);
    start += components[i]->getNumParams();
  }
}

void CCmpndKern::greensGradZ(CMatrix& gZ, const CMatrix& X, const CMatrix& Z, double s,
                             const CMatrix& gKfu) const
{
  gZ.resize(Z.getRows(), Z.getCols());
  gZ.zeros();
  CMatrix tmp;
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->greensGradZ(tmp, X, Z, s, gKfu);
    gZ.axpy(tmp, 1.0);
  }
}

void CCmpndKern::greensGradX(CMatrix& gX, const CMatrix& X, const CMatrix& Z, double s,
                             const CMatrix& gKfu) const
{
  gX.resize(X.getRows(), X.getCols());
  gX.zeros();
  CMatrix tmp;
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->greensGradX(tmp, X, Z, s, gKfu);
    gX.axpy(tmp, 1.0);
  }
}

void CCmpndKern::greensGradS(CMatrix& gS, const CMatrix& X, const CMatrix& Z, double s,
                             const CMatrix& gKfu) const
{
  gS.resize(1, 1);
  gS.zeros();
  CMatrix tmp(1, 1);
  for(size_t i = 0; i < components.size(); i++)
  {
    components[i]->greensGradS(tmp, X, Z, s, gKfu);
    gS.axpy(tmp, 1.0);
  }
}

namespace {

// CIP-0028 Phase 3: weight-space compounds allow exactly one signal kernel
// (mlp / mlpard / arccos / relu / reluard) plus optional white (contributes 0 to K_fu; put
// observation noise in β / Gaussian_noise.variance — CIP-0027).
inline bool wsIsSignalType(const string& t)
{
  return t == "mlp" || t == "mlpard" || t == "arccos" || t == "arccosine"
         || t == "relu" || t == "reluard";
}
inline bool wsIsSilentType(const string& t)
{
  return t == "white";
}
inline CKern* wsSelectCompoundSignal(const vector<std::unique_ptr<CKern> >& components)
{
  CKern* signal = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    const string t = components[i]->getType();
    if(wsIsSilentType(t))
      continue;
    if(wsIsSignalType(t))
    {
      if(signal != 0)
        throw ndlexceptions::Error(
            "weight-space compound: at most one of mlp / mlpard / arccos / relu / reluard "
            "(got a second '" + t + "')");
      signal = components[i].get();
      continue;
    }
    throw ndlexceptions::Error(
        "weight-space compound: unsupported component '" + t
        + "' (allowed: one mlp|mlpard|arccos|relu|reluard plus optional white; "
          "put observation noise in beta / Gaussian_noise.variance)");
  }
  if(signal == 0)
    throw ndlexceptions::Error(
        "weight-space compound: need one mlp|mlpard|arccos|relu|reluard component");
  return signal;
}

} // namespace

bool CCmpndKern::supportsRidgeWindows() const
{
  // Non-throwing mirror of wsSelectCompoundSignal: exactly one signal component
  // (plus optional white) and that component supports ridge windows.
  const CKern* signal = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    const string t = components[i]->getType();
    if(wsIsSilentType(t))
      continue;
    if(!wsIsSignalType(t) || signal != 0)
      return false;
    signal = components[i].get();
  }
  return signal != 0 && signal->supportsRidgeWindows();
}

bool CCmpndKern::supportsHermiteWindows() const
{
  const CKern* signal = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    const string t = components[i]->getType();
    if(wsIsSilentType(t))
      continue;
    if(!wsIsSignalType(t) || signal != 0)
      return false;
    signal = components[i].get();
  }
  return signal != 0 && signal->supportsHermiteWindows();
}

HermiteDegreeFamily CCmpndKern::hermiteDegreeFamily() const
{
  // Family of the (single) signal component; plain ODD when there is none (the Hermite hooks
  // themselves then raise through wsSelectCompoundSignal).
  for(size_t i = 0; i < components.size(); i++)
    if(wsIsSignalType(components[i]->getType()))
      return components[i]->hermiteDegreeFamily();
  return HERMITE_DEGREES_ODD;
}

void CCmpndKern::wsCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& W, double s) const
{
  DIMENSIONMATCH(components.size() > 0);
  wsSelectCompoundSignal(components)->wsCrossCompute(Kfu, X, W, s);
}

void CCmpndKern::wsGradParams(CMatrix& g, const CMatrix& X, const CMatrix& W, double s,
                              const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
  wsSelectCompoundSignal(components); // validate before filling
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->wsGradParams(subg, X, W, s, gKfu);
    g.setMatrix(0, start, subg);
    start += components[i]->getNumParams();
  }
}

void CCmpndKern::wsGradW(CMatrix& gW, const CMatrix& X, const CMatrix& W, double s,
                         const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsGradW(gW, X, W, s, gKfu);
}

void CCmpndKern::wsGradX(CMatrix& gX, const CMatrix& X, const CMatrix& W, double s,
                         const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsGradX(gX, X, W, s, gKfu);
}

void CCmpndKern::wsGradS(CMatrix& gS, const CMatrix& X, const CMatrix& W, double s,
                         const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsGradS(gS, X, W, s, gKfu);
}

void CCmpndKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                     const CMatrix& a, double s) const
{
  DIMENSIONMATCH(components.size() > 0);
  wsSelectCompoundSignal(components)->wsRidgeCrossCompute(Kfu, X, V, a, s);
}

void CCmpndKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                       const vector<unsigned int>& ks) const
{
  DIMENSIONMATCH(components.size() > 0);
  wsSelectCompoundSignal(components)->wsHermiteCrossCompute(Kfu, X, V, ks);
}

double CCmpndKern::wsSignalDiagElement(const CMatrix& X, unsigned int i) const
{
  DIMENSIONMATCH(components.size() > 0);
  return wsSelectCompoundSignal(components)->diagComputeElement(X, i);
}

void CCmpndKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                     const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
  const CKern* signal = wsSelectCompoundSignal(components);
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    // Only the signal component contributes to K_fu (noise components are zero there).
    if(components[i].get() == signal)
    {
      CMatrix subg(1, components[i]->getNumParams());
      components[i]->wsHermiteGradParams(subg, X, V, ks, gKfu);
      g.setMatrix(0, start, subg);
    }
    start += components[i]->getNumParams();
  }
}

void CCmpndKern::wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                                const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  wsSelectCompoundSignal(components)->wsHermiteGradX(gX, X, V, ks, gKfu);
}

void CCmpndKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                   const CMatrix& a, double s, const CMatrix& gKfu) const
{
  DIMENSIONMATCH(g.getCols() == getNumParams());
  g.zeros();
  wsSelectCompoundSignal(components);
  unsigned int start = 0;
  for(size_t i = 0; i < components.size(); i++)
  {
    CMatrix subg(1, components[i]->getNumParams());
    components[i]->wsRidgeGradParams(subg, X, V, a, s, gKfu);
    g.setMatrix(0, start, subg);
    start += components[i]->getNumParams();
  }
}

void CCmpndKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                              const CMatrix& a, double s, const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsRidgeGradX(gX, X, V, a, s, gKfu);
}

void CCmpndKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                              const CMatrix& a, double s, const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsRidgeGradS(gS, X, V, a, s, gKfu);
}

void CCmpndKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X,
                               const CMatrix& V, const CMatrix& a, double s,
                               const CMatrix& gKfu) const
{
  CKern* signal = wsSelectCompoundSignal(components);
  signal->wsRidgeGradVA(gV, ga, X, V, a, s, gKfu);
}

// CIP-003F A3 switch (see CKern.h).
void CKern::setLegacyRidge(bool legacy) { gRidgeLegacy = legacy; }
bool CKern::legacyRidge() { return gRidgeLegacy; }

// ---- CIP-0040 Phase 1a: convolutional covariance function ----
CConvKern::CConvKern()
  : imageH(0), imageW(0), channels(0), patchH(0), patchW(0), stride(1),
    nPatchRows(0), nPatchCols(0), P(0), mode(WEIGHTS_LEARNED)
{
  setType("conv");
  setName("convolutional");
  nParams = 0;
}

CConvKern::CConvKern(const CKern& patchKern, unsigned int H, unsigned int Wd,
                     unsigned int C, unsigned int ph, unsigned int pw,
                     unsigned int st, WeightMode m)
  : patch(patchKern.clone())
{
  setType("conv");
  setName("convolutional");
  configure(H, Wd, C, ph, pw, st, m);
}

CConvKern::CConvKern(const CConvKern& k)
  : CKern(k), patch(k.patch ? k.patch->clone() : nullptr),
    imageH(k.imageH), imageW(k.imageW), channels(k.channels),
    patchH(k.patchH), patchW(k.patchW), stride(k.stride),
    nPatchRows(k.nPatchRows), nPatchCols(k.nPatchCols), P(k.P), mode(k.mode),
    w(k.w), wParams(k.wParams)
{
  setType("conv");
  setName("convolutional");
  diagSamples = k.diagSamples;
  diagSeed = k.diagSeed;
  setInputDim(k.getInputDim());  // resets the weights via setInitParam ...
  w = k.w;                       // ... so restore them afterwards
  wParams = k.wParams;
  locEnabled = k.locEnabled;
  locLogLs = k.locLogLs;
  locA = k.locA;
  locdA = k.locdA;
  if(patch)
    rebuildParams();
}

CConvKern::~CConvKern()
{
  // Transforms are shared with the owned patch kernel; do not delete them.
  unlinkTransforms();
}

void CConvKern::configure(unsigned int H, unsigned int Wd, unsigned int C,
                          unsigned int ph, unsigned int pw, unsigned int st, WeightMode m)
{
  if(H == 0 || Wd == 0 || C == 0 || ph == 0 || pw == 0 || st == 0)
    throw ndlexceptions::Error("CConvKern: image, patch and stride sizes must be positive.");
  if(ph > H || pw > Wd)
    throw ndlexceptions::Error("CConvKern: patch larger than image.");
  imageH = H; imageW = Wd; channels = C; patchH = ph; patchW = pw; stride = st;
  nPatchRows = (H - ph) / st + 1;
  nPatchCols = (Wd - pw) / st + 1;
  P = nPatchRows * nPatchCols;
  mode = m;
  if(patch->getInputDim() != patchDim())
    throw ndlexceptions::Error("CConvKern: patch kernel input dimension ("
                               + ndlstrutil::itoa(patch->getInputDim())
                               + ") must equal patch size h*w*C ("
                               + ndlstrutil::itoa(patchDim()) + ").");
  setInputDim(H * Wd * C);
  w.assign(P, 1.0 / P);
  wParams.assign(mode == WEIGHTS_LEARNED ? P : (mode == WEIGHTS_TIED ? 1 : 0), 1.0 / P);
  rebuildParams();
}

void CConvKern::rebuildParams()
{
  const unsigned int nk = patch->getNumParams();
  nParams = nk + (unsigned int)wParams.size() + (locEnabled ? 1u : 0u);
  paramNames.clear();
  for(unsigned int i = 0; i < nParams; i++)
    setParamName(getParamName(i), i);
  unlinkTransforms();  // transforms are shared with the patch kernel; never delete them here
  for(unsigned int i = 0; i < patch->getNumTransforms(); i++)
    addTransform(patch->getTransform(i), patch->getTransformIndex(i));
  setStationary(false);
}

string CConvKern::getParamName(unsigned int i) const
{
  const unsigned int nk = patch->getNumParams();
  if(i < nk)
    return "patch." + patch->getParamName(i);
  if(locEnabled && i == nk + wParams.size())
    return "log_location_lengthscale";
  return mode == WEIGHTS_TIED ? string("weight") : "weight_" + ndlstrutil::itoa(i - nk);
}

void CConvKern::setWeightsFromParams()
{
  if(mode == WEIGHTS_LEARNED)
    w = wParams;
  else if(mode == WEIGHTS_TIED)
    w.assign(P, wParams[0]);
}

void CConvKern::setInitParam()
{
  // Only the weights are reset: setInputDim() calls this, and the patch
  // kernel's own parameters must survive construction and cloning.
  if(P == 0)
    return;
  w.assign(P, 1.0 / P);
  for(double& v : wParams)
    v = 1.0 / P;
}

void CConvKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  const unsigned int nk = patch->getNumParams();
  if(paramNo < nk)
    patch->setParam(val, paramNo);
  else if(locEnabled && paramNo == locParamIndex())
  {
    locLogLs = val;
    refreshLocation();
  }
  else
  {
    wParams[paramNo - nk] = val;
    setWeightsFromParams();
  }
}

double CConvKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  const unsigned int nk = patch->getNumParams();
  if(paramNo < nk)
    return patch->getParam(paramNo);
  if(locEnabled && paramNo == locParamIndex())
    return locLogLs;
  return wParams[paramNo - nk];
}

void CConvKern::patchLocation(unsigned int p, double& li, double& lj) const
{
  BOUNDCHECK(p < P);
  const unsigned int pr = p / nPatchCols, pc = p % nPatchCols;
  li = nPatchRows > 1 ? (double)pr / (double)(nPatchRows - 1) : 0.0;
  lj = nPatchCols > 1 ? (double)pc / (double)(nPatchCols - 1) : 0.0;
}

void CConvKern::enableLocation(double lengthscale)
{
  if(!(lengthscale > 0.0))
    throw ndlexceptions::Error("CConvKern: location lengthscale must be positive.");
  if(mode != WEIGHTS_FIXED)
    throw ndlexceptions::Error("CConvKern: the location kernel replaces the patch weights; use WEIGHTS_FIXED.");
  locEnabled = true;
  locLogLs = log(lengthscale);
  rebuildParams();
  refreshLocation();
}

void CConvKern::refreshLocation()
{
  if(!locEnabled)
    return;
  const double l2 = exp(2.0 * locLogLs);
  locA.assign((size_t)P * P, 0.0);
  locdA.assign((size_t)P * P, 0.0);
  for(unsigned int a = 0; a < P; a++)
  {
    double ai, aj;
    patchLocation(a, ai, aj);
    for(unsigned int b = 0; b < P; b++)
    {
      double bi, bj;
      patchLocation(b, bi, bj);
      const double d2 = (ai - bi) * (ai - bi) + (aj - bj) * (aj - bj);
      const double k = exp(-0.5 * d2 / l2);
      locA[(size_t)a * P + b] = k;
      locdA[(size_t)a * P + b] = k * d2 / l2;
    }
  }
}

void CConvKern::rejectLocation(const char* what) const
{
  if(locEnabled)
    throw ndlexceptions::NotImplementedError(
        string("CConvKern: ") + what + " is not defined for the translation-insensitive (location) kernel.");
}

void CConvKern::extractPatches(CMatrix& Xp, const CMatrix& X) const
{
  DIMENSIONMATCH(X.getCols() == getInputDim());
  const unsigned int N = X.getRows();
  Xp.resize(N * P, patchDim());
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int pr = 0; pr < nPatchRows; pr++)
      for(unsigned int pc = 0; pc < nPatchCols; pc++)
      {
        const unsigned int row = n * P + pr * nPatchCols + pc;
        unsigned int col = 0;
        for(unsigned int di = 0; di < patchH; di++)
          for(unsigned int dj = 0; dj < patchW; dj++)
          {
            const unsigned int base = ((pr * stride + di) * imageW + (pc * stride + dj)) * channels;
            for(unsigned int c = 0; c < channels; c++)
              Xp.setVal(X.getVal(n, base + c), row, col++);
          }
      }
}

void CConvKern::imagePatches(CMatrix& Xn, const CMatrix& Xp, unsigned int n) const
{
  Xn.resize(P, patchDim());
  for(unsigned int p = 0; p < P; p++)
    Xn.copyRowRow(p, Xp, n * P + p);
}

double CConvKern::quadForm(const CMatrix& G) const
{
  double s = 0.0;
  for(unsigned int a = 0; a < P; a++)
    for(unsigned int b = 0; b < P; b++)
      s += pairCoef(a, b) * G.getVal(a, b);
  return s;
}

double CConvKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  BOUNDCHECK(index < X.getRows());
  CMatrix x1(1, X.getCols());
  x1.copyRowRow(0, X, index);
  CMatrix Xp, G(P, P);
  extractPatches(Xp, x1);
  if(diagIsEstimated())
  {
    // Same estimate as diagCompute for this row (seeded by the row index).
    const unsigned int S = diagSamples;
    std::vector<unsigned int> idx;
    CMatrix Xs, Gs(S, S);
    sampleDiagPatches(Xs, idx, Xp, 0, index);
    patch->compute(Gs, Xs);
    double s = 0.0;
    for(unsigned int i = 0; i < S; i++)
      for(unsigned int j = 0; j < S; j++)
        if(i != j)
          s += pairCoef(idx[i], idx[j]) * Gs.getVal(i, j);
    return (double)P * (double)P / ((double)S * (double)(S - 1)) * s;
  }
  patch->compute(G, Xp);
  return quadForm(G);
}

void CConvKern::setDiagEstimator(unsigned int S, uint64_t seed)
{
  if(S == 1)
    throw ndlexceptions::Error("CConvKern::setDiagEstimator: need S >= 2 samples (or 0 for exact).");
  diagSamples = S;
  diagSeed = seed;
}

// Stateless draw: splitmix64 of (seed, image row, draw number).
static inline uint64_t convMix(uint64_t x)
{
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

void CConvKern::sampleDiagPatches(CMatrix& Xs, std::vector<unsigned int>& idx,
                                  const CMatrix& Xp, unsigned int n, unsigned int seedRow) const
{
  idx.resize(diagSamples);
  Xs.resize(diagSamples, patchDim());
  for(unsigned int i = 0; i < diagSamples; i++)
  {
    const uint64_t r = convMix(convMix(diagSeed) ^ (convMix((uint64_t)seedRow + 1) + i));
    idx[i] = (unsigned int)(r % P);
    Xs.copyRowRow(i, Xp, n * P + idx[i]);
  }
}

void CConvKern::diagCompute(CMatrix& d, const CMatrix& X) const
{
  DIMENSIONMATCH(X.rowsMatch(d));
  DIMENSIONMATCH(d.getCols() == 1);
  CMatrix Xp, Xn, G(P, P);
  extractPatches(Xp, X);
  if(diagIsEstimated())
  {
    const unsigned int S = diagSamples;
    const double scale = (double)P * (double)P / ((double)S * (double)(S - 1));
    std::vector<unsigned int> idx;
    CMatrix Xs, Gs(S, S);
    for(unsigned int n = 0; n < X.getRows(); n++)
    {
      sampleDiagPatches(Xs, idx, Xp, n, n);
      patch->compute(Gs, Xs);
      double s = 0.0;
      for(unsigned int i = 0; i < S; i++)
        for(unsigned int j = 0; j < S; j++)
          if(i != j)
            s += pairCoef(idx[i], idx[j]) * Gs.getVal(i, j);
      d.setVal(scale * s, n);
    }
    return;
  }
  for(unsigned int n = 0; n < X.getRows(); n++)
  {
    imagePatches(Xn, Xp, n);
    patch->compute(G, Xn);
    d.setVal(quadForm(G), n);
  }
}

double CConvKern::computeElement(const CMatrix& X1, unsigned int index1,
                                 const CMatrix& X2, unsigned int index2) const
{
  CMatrix x1(1, X1.getCols()), x2(1, X2.getCols());
  x1.copyRowRow(0, X1, index1);
  x2.copyRowRow(0, X2, index2);
  CMatrix K(1, 1);
  compute(K, x1, x2);
  return K.getVal(0, 0);
}

void CConvKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == X2.getRows());
  const unsigned int N2 = X2.getRows();
  CMatrix Xp, X2p, Xn, Kn(P, N2 * P);
  extractPatches(Xp, X);
  extractPatches(X2p, X2);
  for(unsigned int n = 0; n < X.getRows(); n++)
  {
    imagePatches(Xn, Xp, n);
    patch->compute(Kn, Xn, X2p);
    for(unsigned int m = 0; m < N2; m++)
    {
      double s = 0.0;
      for(unsigned int a = 0; a < P; a++)
        for(unsigned int b = 0; b < P; b++)
          s += pairCoef(a, b) * Kn.getVal(a, m * P + b);
      K.setVal(s, n, m);
    }
  }
}

void CConvKern::compute(CMatrix& K, const CMatrix& X) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  MATRIXPROPERTIES(K.isSquare());
  compute(K, X, X);
  K.setSymmetric(true);
}

void CConvKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.getRows() == X.getRows());
  DIMENSIONMATCH(K.getCols() == 1);
  CMatrix x2(1, X2.getCols());
  x2.copyRowRow(0, X2, row);
  compute(K, X, x2);
}

void CConvKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                              const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == nParams);
  DIMENSIONMATCH(cvGrd.getRows() == X.getRows());
  DIMENSIONMATCH(cvGrd.getCols() == X2.getRows());
  const unsigned int nk = patch->getNumParams();
  const unsigned int N2 = X2.getRows();
  CMatrix Xp, X2p, Xn, Kn(P, N2 * P), Gn(P, N2 * P), gp(1, nk);
  extractPatches(Xp, X);
  extractPatches(X2p, X2);
  vector<double> gw(P, 0.0);
  double gloc = 0.0;
  g.zeros();
  for(unsigned int n = 0; n < X.getRows(); n++)
  {
    imagePatches(Xn, Xp, n);
    patch->compute(Kn, Xn, X2p);
    for(unsigned int m = 0; m < N2; m++)
    {
      const double c = cvGrd.getVal(n, m);
      for(unsigned int a = 0; a < P; a++)
      {
        double rowSum = 0.0, colSum = 0.0;
        for(unsigned int b = 0; b < P; b++)
        {
          if(!locEnabled)
          {
            rowSum += Kn.getVal(a, m * P + b) * w[b];
            colSum += w[b] * Kn.getVal(b, m * P + a);
          }
          else
            gloc += c * pairCoefLoc(a, b) * Kn.getVal(a, m * P + b);
          Gn.setVal(pairCoef(a, b) * c, a, m * P + b);
        }
        gw[a] += c * (rowSum + colSum);
      }
    }
    patch->getGradParams(gp, Xn, X2p, Gn, false);
    for(unsigned int i = 0; i < nk; i++)
      g.addVal(gp.getVal(i), i);
  }
  if(mode == WEIGHTS_LEARNED)
    for(unsigned int a = 0; a < P; a++)
      g.setVal(gw[a], nk + a);
  else if(mode == WEIGHTS_TIED)
  {
    double s = 0.0;
    for(unsigned int a = 0; a < P; a++)
      s += gw[a];
    g.setVal(s, nk);
  }
  if(locEnabled)
    g.setVal(gloc, locParamIndex());
  if(regularise)
    addPriorGrad(g);
}

// ---- CIP-0040 Phase 2: weight-space hooks over patches ---------------------------------------

void CConvKern::contractKp(CMatrix& Kfu, const CMatrix& Kp, unsigned int N) const
{
  const unsigned int M = Kp.getCols();
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      double s = 0.0;
      for(unsigned int p = 0; p < P; p++)
        s += w[p] * Kp.getVal(n * P + p, m);
      Kfu.setVal(s, n, m);
    }
}

void CConvKern::expandKfuGrad(CMatrix& G, const CMatrix& gKfu) const
{
  const unsigned int N = gKfu.getRows(), M = gKfu.getCols();
  G.resize(N * P, M);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int p = 0; p < P; p++)
      for(unsigned int m = 0; m < M; m++)
        G.setVal(w[p] * gKfu.getVal(n, m), n * P + p, m);
}

void CConvKern::addWeightGrad(CMatrix& g, const CMatrix& Kp, const CMatrix& gKfu) const
{
  if(mode == WEIGHTS_FIXED)
    return;
  const unsigned int nk = patch->getNumParams();
  const unsigned int N = gKfu.getRows(), M = gKfu.getCols();
  vector<double> gw(P, 0.0);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int m = 0; m < M; m++)
    {
      const double c = gKfu.getVal(n, m);
      for(unsigned int p = 0; p < P; p++)
        gw[p] += c * Kp.getVal(n * P + p, m);
    }
  if(mode == WEIGHTS_LEARNED)
    for(unsigned int p = 0; p < P; p++)
      g.setVal(gw[p], nk + p);
  else
  {
    double s = 0.0;
    for(unsigned int p = 0; p < P; p++)
      s += gw[p];
    g.setVal(s, nk);
  }
}

void CConvKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                    const CMatrix& a, double s) const
{
  rejectLocation("weight-space inducing");
  CMatrix Xp, Kp(X.getRows() * P, V.getRows());
  extractPatches(Xp, X);
  patch->wsRidgeCrossCompute(Kp, Xp, V, a, s);
  contractKp(Kfu, Kp, X.getRows());
}

void CConvKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                  const CMatrix& a, double s, const CMatrix& gKfu) const
{
  rejectLocation("weight-space inducing");
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == nParams);
  const unsigned int N = X.getRows(), M = V.getRows(), nk = patch->getNumParams();
  CMatrix Xp, Kp(N * P, M), G, gp(1, nk);
  extractPatches(Xp, X);
  patch->wsRidgeCrossCompute(Kp, Xp, V, a, s);
  expandKfuGrad(G, gKfu);
  gp.zeros();
  patch->wsRidgeGradParams(gp, Xp, V, a, s, G);
  g.zeros();
  for(unsigned int i = 0; i < nk; i++)
    g.setVal(gp.getVal(i), i);
  addWeightGrad(g, Kp, gKfu);
}

void CConvKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                             const CMatrix& a, double s, const CMatrix& gKfu) const
{
  CMatrix Xp, G;
  extractPatches(Xp, X);
  expandKfuGrad(G, gKfu);
  patch->wsRidgeGradS(gS, Xp, V, a, s, G);
}

void CConvKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                              const CMatrix& a, double s, const CMatrix& gKfu) const
{
  CMatrix Xp, G;
  extractPatches(Xp, X);
  expandKfuGrad(G, gKfu);
  patch->wsRidgeGradVA(gV, ga, Xp, V, a, s, G);
}

void CConvKern::wsRidgeGradX(CMatrix&, const CMatrix&, const CMatrix&, const CMatrix&, double,
                             const CMatrix&) const
{
  throw ndlexceptions::NotImplementedError(
      "CConvKern: input gradients are not implemented (convolutional first layer only; CIP-0040 Phase 4).");
}

void CConvKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                      const std::vector<unsigned int>& ks) const
{
  rejectLocation("weight-space inducing");
  CMatrix Xp, Kp(X.getRows() * P, V.getRows());
  extractPatches(Xp, X);
  patch->wsHermiteCrossCompute(Kp, Xp, V, ks);
  contractKp(Kfu, Kp, X.getRows());
}

void CConvKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                    const std::vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  rejectLocation("weight-space inducing");
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == nParams);
  const unsigned int N = X.getRows(), M = V.getRows(), nk = patch->getNumParams();
  CMatrix Xp, Kp(N * P, M), G, gp(1, nk);
  extractPatches(Xp, X);
  patch->wsHermiteCrossCompute(Kp, Xp, V, ks);
  expandKfuGrad(G, gKfu);
  gp.zeros();
  patch->wsHermiteGradParams(gp, Xp, V, ks, G);
  g.zeros();
  for(unsigned int i = 0; i < nk; i++)
    g.setVal(gp.getVal(i), i);
  addWeightGrad(g, Kp, gKfu);
}

void CConvKern::wsHermiteGradX(CMatrix&, const CMatrix&, const CMatrix&,
                               const std::vector<unsigned int>&, const CMatrix&) const
{
  throw ndlexceptions::NotImplementedError(
      "CConvKern: input gradients are not implemented (convolutional first layer only; CIP-0040 Phase 4).");
}

void CConvKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd,
                              bool regularise) const
{
  DIMENSIONMATCH(X.rowsMatch(cvGrd));
  DIMENSIONMATCH(cvGrd.isSquare());
  getGradParams(g, X, X, cvGrd, regularise);
}

void CConvKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrad,
                                  bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == nParams);
  DIMENSIONMATCH(cvGrad.getRows() == X.getRows() && cvGrad.getCols() == 1);
  const unsigned int nk = patch->getNumParams();
  CMatrix Xp, Xn, G(P, P), Ge(P, P), gp(1, nk);
  extractPatches(Xp, X);
  vector<double> gw(P, 0.0);
  double gloc = 0.0;
  g.zeros();
  const bool est = diagIsEstimated();
  const unsigned int S = diagSamples;
  const double scale = est ? (double)P * (double)P / ((double)S * (double)(S - 1)) : 0.0;
  std::vector<unsigned int> idx;
  CMatrix Xs, Gs, Ges;
  if(est)
  {
    Gs.resize(S, S);
    Ges.resize(S, S);
  }
  for(unsigned int n = 0; n < X.getRows(); n++)
  {
    const double c = cvGrad.getVal(n);
    if(est)
    {
      sampleDiagPatches(Xs, idx, Xp, n, n);
      patch->compute(Gs, Xs);
      for(unsigned int i = 0; i < S; i++)
      {
        double r = 0.0;
        for(unsigned int j = 0; j < S; j++)
        {
          const bool off = (i != j);
          r += (off && !locEnabled) ? Gs.getVal(i, j) * w[idx[j]] : 0.0;
          if(off && locEnabled)
            gloc += c * scale * pairCoefLoc(idx[i], idx[j]) * Gs.getVal(i, j);
          Ges.setVal(off ? c * scale * pairCoef(idx[i], idx[j]) : 0.0, i, j);
        }
        gw[idx[i]] += 2.0 * c * scale * r;
      }
      Ges.setSymmetric(true);
      patch->getGradParams(gp, Xs, Ges, false);
      for(unsigned int i = 0; i < nk; i++)
        g.addVal(gp.getVal(i), i);
      continue;
    }
    imagePatches(Xn, Xp, n);
    patch->compute(G, Xn);
    for(unsigned int a = 0; a < P; a++)
    {
      double r = 0.0;
      for(unsigned int b = 0; b < P; b++)
      {
        if(!locEnabled)
          r += G.getVal(a, b) * w[b];
        else
          gloc += c * pairCoefLoc(a, b) * G.getVal(a, b);
        Ge.setVal(pairCoef(a, b) * c, a, b);
      }
      gw[a] += 2.0 * c * r;
    }
    Ge.setSymmetric(true);
    patch->getGradParams(gp, Xn, Ge, false);
    for(unsigned int i = 0; i < nk; i++)
      g.addVal(gp.getVal(i), i);
  }
  if(mode == WEIGHTS_LEARNED)
    for(unsigned int a = 0; a < P; a++)
      g.setVal(gw[a], nk + a);
  else if(mode == WEIGHTS_TIED)
  {
    double s = 0.0;
    for(unsigned int a = 0; a < P; a++)
      s += gw[a];
    g.setVal(s, nk);
  }
  if(locEnabled)
    g.setVal(gloc, locParamIndex());
  if(regularise)
    addPriorGrad(g);
}

double CConvKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2,
                               const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}

double CConvKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X, cvGrd, false);
  return g.getVal(index);
}

void CConvKern::getGradX(CMatrix&, const CMatrix&, unsigned int, const CMatrix&, bool) const
{
  throw ndlexceptions::NotImplementedError(
      "CConvKern::getGradX: input gradients are not implemented (convolutional first layer only; CIP-0040 Phase 4).");
}

void CConvKern::getDiagGradX(CMatrix&, const CMatrix&, bool) const
{
  throw ndlexceptions::NotImplementedError(
      "CConvKern::getDiagGradX: input gradients are not implemented (convolutional first layer only; CIP-0040 Phase 4).");
}

void CConvKern::addPrior(CDist* prior, unsigned int index)
{
  addPriorAt(prior, index);
}

void CConvKern::addPriorAt(CDist* prior, unsigned int index)
{
  if(index >= patch->getNumParams())
    throw ndlexceptions::Error("CConvKern: priors are supported on the patch kernel parameters only.");
  patch->addPriorAt(prior, index);
}

bool CConvKern::paramHasPrior(unsigned int paramNo) const
{
  return paramNo < patch->getNumParams() && patch->paramHasPrior(paramNo);
}

void CConvKern::addPriorGrad(CMatrix& g) const
{
  const unsigned int nk = patch->getNumParams();
  CMatrix sub(1, nk);
  for(unsigned int i = 0; i < nk; i++)
    sub.setVal(g.getVal(i), i);
  patch->addPriorGrad(sub);
  for(unsigned int i = 0; i < nk; i++)
    g.setVal(sub.getVal(i), i);
}

void CConvKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "imageHeight", imageH);
  writeToStream(out, "imageWidth", imageW);
  writeToStream(out, "channels", channels);
  writeToStream(out, "patchHeight", patchH);
  writeToStream(out, "patchWidth", patchW);
  writeToStream(out, "stride", stride);
  writeToStream(out, "weightMode", string(locEnabled ? "location"
                                          : (mode == WEIGHTS_LEARNED ? "learned"
                                             : (mode == WEIGHTS_TIED ? "tied" : "fixed"))));
  writeToStream(out, "numWeightParams", (unsigned int)wParams.size());
  if(!wParams.empty())
  {
    CMatrix wp(1, (unsigned int)wParams.size());
    for(unsigned int i = 0; i < wParams.size(); i++)
      wp.setVal(wParams[i], i);
    wp.toStream(out);
  }
  if(locEnabled)
    writeToStream(out, "locationLogLengthscale", locLogLs);
  patch->toStream(out);
}

void CConvKern::readParamsFromStream(istream& in)
{
  const unsigned int inDim = readIntFromStream(in, "inputDim");
  const unsigned int H = readIntFromStream(in, "imageHeight");
  const unsigned int Wd = readIntFromStream(in, "imageWidth");
  const unsigned int C = readIntFromStream(in, "channels");
  const unsigned int ph = readIntFromStream(in, "patchHeight");
  const unsigned int pw = readIntFromStream(in, "patchWidth");
  const unsigned int st = readIntFromStream(in, "stride");
  const string ms = readStringFromStream(in, "weightMode");
  WeightMode m;
  if(ms == "learned") m = WEIGHTS_LEARNED;
  else if(ms == "tied") m = WEIGHTS_TIED;
  else if(ms == "fixed" || ms == "location") m = WEIGHTS_FIXED;
  else throw ndlexceptions::StreamFormatError("weightMode", "Unknown weight mode " + ms);
  const unsigned int nw = readIntFromStream(in, "numWeightParams");
  CMatrix wp(1, nw > 0 ? nw : 1);
  if(nw > 0)
    wp.fromStream(in);
  const bool loc = (ms == "location");
  double locLs = 0.0;
  if(loc)
    locLs = readDoubleFromStream(in, "locationLogLengthscale");
  patch.reset(readKernFromStream(in));
  locEnabled = false;
  configure(H, Wd, C, ph, pw, st, m);
  if(loc)
  {
    enableLocation(1.0);
    locLogLs = locLs;
    refreshLocation();
  }
  if(inDim != getInputDim())
    throw ndlexceptions::StreamFormatError("inputDim", "Stored input dimension does not match the image geometry.");
  if(nw != wParams.size())
    throw ndlexceptions::StreamFormatError("numWeightParams", "Stored weight count does not match the weight mode.");
  for(unsigned int i = 0; i < nw; i++)
    wParams[i] = wp.getVal(i);
  setWeightsFromParams();
}

// ============================================================================
// CIP-0048 Phase 1: CSimKern (first-order latent force covariance, SIM/EQ_ODE1)
// ============================================================================
namespace {

static const double kSqrtPi = 1.7724538509055160273;
static const double kInvSqrtPi = 0.56418958354775628695;

// Compute s * exp(expo + log|erf(a) - erf(b)|) stably for all real a, b,
// where s = sign(erf(a) - erf(b)) in {-1, 0, +1}.
static double simExpLnDiffErf(double expo, double a, double b)
{
  if(a == b)
    return 0.0;
  double s = (a > b) ? 1.0 : -1.0;
  double hi = (a > b) ? a : b;
  double lo = (a > b) ? b : a;
  double logDiff;
  if(lo <= 0.0 && hi >= 0.0)
  {
    double diff = std::erf(hi) - std::erf(lo);
    if(diff <= 0.0)
      return 0.0;
    logDiff = std::log(diff);
  }
  else if(lo > 0.0)
  {
    double diff = derfcx_(lo) - derfcx_(hi) * std::exp(lo * lo - hi * hi);
    if(diff <= 0.0)
      return 0.0;
    logDiff = -lo * lo + std::log(diff);
  }
  else
  {
    // lo < hi < 0: erf(hi) - erf(lo) = erf(-lo) - erf(-hi), 0 < -hi < -lo
    double u = -hi;
    double v = -lo;
    double diff = derfcx_(u) - derfcx_(v) * std::exp(u * u - v * v);
    if(diff <= 0.0)
      return 0.0;
    logDiff = -u * u + std::log(diff);
  }
  return s * std::exp(expo + logDiff);
}

struct SimUpsilon1 {
  double val;
  double dt;
  double dz;
  double dD;
  double dl;
};

static double simUpsilon1Val(double t, double zp, double D, double l)
{
  if(t == 0.0)
    return 0.0;
  double nu = 0.5 * D * l;
  return simExpLnDiffErf(nu * nu - D * (t - zp), zp / l + nu, (zp - t) / l + nu);
}

static SimUpsilon1 simUpsilon1Grad(double t, double zp, double D, double l)
{
  SimUpsilon1 r;
  double u = simUpsilon1Val(t, zp, D, l);
  r.val = u;
  double invL = 1.0 / l;
  double invL2 = invL * invL;
  double tz = t - zp;
  double E0 = std::exp(-zp * zp * invL2 - D * t);
  double Et = std::exp(-tz * tz * invL2);
  double twoOverSqrtPi = 2.0 * kInvSqrtPi;
  r.dt = -D * u + (twoOverSqrtPi * invL) * Et;
  r.dz = D * u + (twoOverSqrtPi * invL) * (E0 - Et);
  r.dD = (0.5 * D * l * l - tz) * u + (l * kInvSqrtPi) * (E0 - Et);
  r.dl = 0.5 * D * D * l * u
       + twoOverSqrtPi * ((0.5 * D - zp * invL2) * E0 + ((zp - t) * invL2 - 0.5 * D) * Et);
  return r;
}

struct SimPart1 {
  double val;
  double dt1;
  double dt2;
  double dD1;
  double dD2;
  double dDelta;
  double dl;
};

static double simPart1Val(double t1, double t2, double D1, double D2, double delta, double l)
{
  double A = simUpsilon1Val(t1, t2 + delta, D1, l);
  double B = simUpsilon1Val(t1, delta, D1, l);
  double e2 = std::exp(-D2 * t2);
  return (A - e2 * B) / (D1 + D2);
}

static SimPart1 simPart1Grad(double t1, double t2, double D1, double D2, double delta, double l)
{
  SimUpsilon1 A = simUpsilon1Grad(t1, t2 + delta, D1, l);
  SimUpsilon1 B = simUpsilon1Grad(t1, delta, D1, l);
  double e2 = std::exp(-D2 * t2);
  double invS = 1.0 / (D1 + D2);
  SimPart1 p;
  p.val = (A.val - e2 * B.val) * invS;
  p.dt1 = (A.dt - e2 * B.dt) * invS;
  p.dt2 = (A.dz + D2 * e2 * B.val) * invS;
  p.dD1 = (A.dD - e2 * B.dD - p.val) * invS;
  p.dD2 = (t2 * e2 * B.val - p.val) * invS;
  p.dDelta = (A.dz - e2 * B.dz) * invS;
  p.dl = (A.dl - e2 * B.dl) * invS;
  return p;
}

} // namespace

CSimKern::CSimKern() : CKern(), outputDim(1), rank(1)
{
  _init();
  setInputDim(2);
  setInitParam();
}
CSimKern::CSimKern(unsigned int outDim, unsigned int rnk) : CKern(), outputDim(outDim), rank(rnk)
{
  _init();
  setInputDim(2);
  setInitParam();
}
CSimKern::CSimKern(const CMatrix& X, unsigned int outDim, unsigned int rnk)
  : CKern(), outputDim(outDim), rank(rnk)
{
  _init();
  setInputDim(X.getCols());
  DIMENSIONMATCH(getInputDim() == 2);
  setInitParam();
}
CSimKern::CSimKern(const CSimKern& kern)
  : CKern(kern), outputDim(kern.outputDim), rank(kern.rank),
    lengthscales(kern.lengthscales), decays(kern.decays), W(kern.W), delays(kern.delays)
{
}
CSimKern::~CSimKern()
{
}
void CSimKern::_init()
{
  BOUNDCHECK(outputDim >= 1);
  BOUNDCHECK(rank >= 1);
  nParams = rank + outputDim + outputDim * rank + outputDim;
  setType("sim");
  setName("First-order latent force (SIM)");
  setStationary(false);
  lengthscales.resize(1, rank);
  decays.resize(1, outputDim);
  W.resize(outputDim, rank);
  delays.resize(1, outputDim);
  paramNames.clear();
  clearTransforms();
  for(unsigned int q = 0; q < rank; q++)
  {
    setParamName("lengthscale_" + ndlstrutil::itoa(q), q);
    addTransform(CTransform::defaultPositive(), q);
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    unsigned int idx = rank + d;
    setParamName("decay_" + ndlstrutil::itoa(d), idx);
    addTransform(CTransform::defaultPositive(), idx);
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    for(unsigned int q = 0; q < rank; q++)
    {
      unsigned int idx = rank + outputDim + d * rank + q;
      setParamName("W_" + ndlstrutil::itoa(d) + "_" + ndlstrutil::itoa(q), idx);
    }
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    unsigned int idx = rank + outputDim + outputDim * rank + d;
    setParamName("delay_" + ndlstrutil::itoa(d), idx);
  }
}
void CSimKern::setInitParam()
{
  for(unsigned int q = 0; q < rank; q++)
    lengthscales.setVal(1.0, q);
  for(unsigned int d = 0; d < outputDim; d++)
  {
    decays.setVal(1.0, d);
    delays.setVal(0.0, d);
    for(unsigned int q = 0; q < rank; q++)
      W.setVal(0.5 / std::sqrt(static_cast<double>(rank)), d, q);
  }
}
void CSimKern::setLengthscales(const CMatrix& lsIn)
{
  DIMENSIONMATCH(lsIn.getNumElements() == rank);
  for(unsigned int q = 0; q < rank; q++)
  {
    double v = lsIn.getVal(q);
    if(!(v > 0.0))
      throw ndlexceptions::Error("CSimKern: lengthscale must be strictly positive.");
    lengthscales.setVal(v, q);
  }
}
void CSimKern::setDecays(const CMatrix& decIn)
{
  DIMENSIONMATCH(decIn.getNumElements() == outputDim);
  for(unsigned int d = 0; d < outputDim; d++)
  {
    double v = decIn.getVal(d);
    if(!(v > 0.0))
      throw ndlexceptions::Error("CSimKern: decay must be strictly positive.");
    decays.setVal(v, d);
  }
}
void CSimKern::setW(const CMatrix& Win)
{
  DIMENSIONMATCH(Win.getRows() == outputDim);
  DIMENSIONMATCH(Win.getCols() == rank);
  W.deepCopy(Win);
}
void CSimKern::setDelays(const CMatrix& delayIn)
{
  DIMENSIONMATCH(delayIn.getNumElements() == outputDim);
  for(unsigned int d = 0; d < outputDim; d++)
    delays.setVal(delayIn.getVal(d), d);
}
double CSimKern::getVariance() const
{
  return 1.0;
}
void CSimKern::setVariance(double /*val*/)
{
}
unsigned int CSimKern::_indexOf(const CMatrix& X, unsigned int row) const
{
  DIMENSIONMATCH(X.getCols() == 2);
  return indexFromDouble(X.getVal(row, 1), outputDim + rank);
}
void CSimKern::setParam(double val, unsigned int paramNum)
{
  BOUNDCHECK(paramNum < nParams);
  if(paramNum < rank)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CSimKern: lengthscale must be strictly positive.");
    lengthscales.setVal(val, paramNum);
  }
  else if(paramNum < rank + outputDim)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CSimKern: decay must be strictly positive.");
    decays.setVal(val, paramNum - rank);
  }
  else if(paramNum < rank + outputDim + outputDim * rank)
  {
    unsigned int k = paramNum - rank - outputDim;
    W.setVal(val, k / rank, k % rank);
  }
  else
  {
    delays.setVal(val, paramNum - rank - outputDim - outputDim * rank);
  }
}
double CSimKern::getParam(unsigned int paramNum) const
{
  BOUNDCHECK(paramNum < nParams);
  if(paramNum < rank)
    return lengthscales.getVal(paramNum);
  else if(paramNum < rank + outputDim)
    return decays.getVal(paramNum - rank);
  else if(paramNum < rank + outputDim + outputDim * rank)
  {
    unsigned int k = paramNum - rank - outputDim;
    return W.getVal(k / rank, k % rank);
  }
  else
    return delays.getVal(paramNum - rank - outputDim - outputDim * rank);
}
double CSimKern::computeElement(const CMatrix& X1, unsigned int index1,
                                const CMatrix& X2, unsigned int index2) const
{
  unsigned int i1 = _indexOf(X1, index1);
  unsigned int i2 = _indexOf(X2, index2);
  double t1 = X1.getVal(index1, 0);
  double t2 = X2.getVal(index2, 0);
  if(i1 >= outputDim && i2 >= outputDim)
  {
    unsigned int q1 = i1 - outputDim;
    unsigned int q2 = i2 - outputDim;
    if(q1 != q2)
      return 0.0;
    double r = (t1 - t2) / lengthscales.getVal(q1);
    return std::exp(-r * r);
  }
  else if(i1 < outputDim && i2 >= outputDim)
  {
    unsigned int d = i1;
    unsigned int q = i2 - outputDim;
    double l = lengthscales.getVal(q);
    double u = simUpsilon1Val(t1, t2 + delays.getVal(d), decays.getVal(d), l);
    return W.getVal(d, q) * 0.5 * kSqrtPi * l * u;
  }
  else if(i1 >= outputDim && i2 < outputDim)
  {
    unsigned int q = i1 - outputDim;
    unsigned int d = i2;
    double l = lengthscales.getVal(q);
    double u = simUpsilon1Val(t2, t1 + delays.getVal(d), decays.getVal(d), l);
    return W.getVal(d, q) * 0.5 * kSqrtPi * l * u;
  }
  else
  {
    unsigned int d1 = i1;
    unsigned int d2 = i2;
    double D1 = decays.getVal(d1);
    double D2 = decays.getVal(d2);
    double Delta = delays.getVal(d1) - delays.getVal(d2);
    double sum = 0.0;
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      double h12 = simPart1Val(t1, t2, D1, D2, Delta, l);
      double h21 = simPart1Val(t2, t1, D2, D1, -Delta, l);
      sum += W.getVal(d1, q) * W.getVal(d2, q) * 0.5 * kSqrtPi * l * (h12 + h21);
    }
    return sum;
  }
}
double CSimKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  unsigned int i = _indexOf(X, index);
  if(i >= outputDim)
    return 1.0;
  double t = X.getVal(index, 0);
  double D = decays.getVal(i);
  double sum = 0.0;
  for(unsigned int q = 0; q < rank; q++)
  {
    double l = lengthscales.getVal(q);
    double h = simPart1Val(t, t, D, D, 0.0, l);
    double w = W.getVal(i, q);
    sum += w * w * kSqrtPi * l * h;
  }
  return sum;
}
void CSimKern::getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo,
                        const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(g.getRows() == X2.getRows());
  DIMENSIONMATCH(g.getCols() == 2);
  DIMENSIONMATCH(X.getCols() == 2);
  DIMENSIONMATCH(X2.getCols() == 2);
  if(!addG)
    g.zeros();
  unsigned int i1 = _indexOf(X, pointNo);
  double t1 = X.getVal(pointNo, 0);
  for(unsigned int r = 0; r < X2.getRows(); r++)
  {
    unsigned int i2 = _indexOf(X2, r);
    double t2 = X2.getVal(r, 0);
    double dt1 = 0.0;
    if(i1 >= outputDim && i2 >= outputDim)
    {
      unsigned int q1 = i1 - outputDim;
      unsigned int q2 = i2 - outputDim;
      if(q1 == q2)
      {
        double l = lengthscales.getVal(q1);
        double invL2 = 1.0 / (l * l);
        double diff = t1 - t2;
        dt1 = -2.0 * diff * invL2 * std::exp(-diff * diff * invL2);
      }
    }
    else if(i1 < outputDim && i2 >= outputDim)
    {
      unsigned int d = i1;
      unsigned int q = i2 - outputDim;
      double l = lengthscales.getVal(q);
      SimUpsilon1 u = simUpsilon1Grad(t1, t2 + delays.getVal(d), decays.getVal(d), l);
      dt1 = W.getVal(d, q) * 0.5 * kSqrtPi * l * u.dt;
    }
    else if(i1 >= outputDim && i2 < outputDim)
    {
      unsigned int q = i1 - outputDim;
      unsigned int d = i2;
      double l = lengthscales.getVal(q);
      SimUpsilon1 u = simUpsilon1Grad(t2, t1 + delays.getVal(d), decays.getVal(d), l);
      dt1 = W.getVal(d, q) * 0.5 * kSqrtPi * l * u.dz;
    }
    else
    {
      unsigned int d1 = i1;
      unsigned int d2 = i2;
      double D1 = decays.getVal(d1);
      double D2 = decays.getVal(d2);
      double Delta = delays.getVal(d1) - delays.getVal(d2);
      for(unsigned int q = 0; q < rank; q++)
      {
        double l = lengthscales.getVal(q);
        SimPart1 h12 = simPart1Grad(t1, t2, D1, D2, Delta, l);
        SimPart1 h21 = simPart1Grad(t2, t1, D2, D1, -Delta, l);
        dt1 += W.getVal(d1, q) * W.getVal(d2, q) * 0.5 * kSqrtPi * l * (h12.dt1 + h21.dt2);
      }
    }
    g.addVal(dt1, r, 0);
  }
}
void CSimKern::getDiagGradX(CMatrix& g, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(g.getRows() == X.getRows());
  DIMENSIONMATCH(g.getCols() == 2);
  DIMENSIONMATCH(X.getCols() == 2);
  if(!addG)
    g.zeros();
  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i = _indexOf(X, r);
    if(i >= outputDim)
      continue;
    double t = X.getVal(r, 0);
    double D = decays.getVal(i);
    double dt = 0.0;
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      SimPart1 h = simPart1Grad(t, t, D, D, 0.0, l);
      double w = W.getVal(i, q);
      dt += w * w * kSqrtPi * l * (h.dt1 + h.dt2);
    }
    g.addVal(dt, r, 0);
  }
}
void CSimKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                             const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(cvGrd.getRows() == X.getRows());
  DIMENSIONMATCH(cvGrd.getCols() == X2.getRows());
  g.zeros();
  const unsigned int offD = rank;
  const unsigned int offW = rank + outputDim;
  const unsigned int offDel = rank + outputDim + outputDim * rank;

  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i1 = _indexOf(X, r);
    double t1 = X.getVal(r, 0);
    for(unsigned int c = 0; c < X2.getRows(); c++)
    {
      double cov = cvGrd.getVal(r, c);
      if(cov == 0.0)
        continue;
      unsigned int i2 = _indexOf(X2, c);
      double t2 = X2.getVal(c, 0);
      if(i1 >= outputDim && i2 >= outputDim)
      {
        unsigned int q1 = i1 - outputDim;
        unsigned int q2 = i2 - outputDim;
        if(q1 == q2)
        {
          double l = lengthscales.getVal(q1);
          double diff = t1 - t2;
          double r2 = (diff * diff) / (l * l);
          double dl = std::exp(-r2) * (2.0 * r2 / l);
          g.addVal(cov * dl, q1);
        }
      }
      else if(i1 < outputDim && i2 >= outputDim)
      {
        unsigned int d = i1;
        unsigned int q = i2 - outputDim;
        double l = lengthscales.getVal(q);
        double w = W.getVal(d, q);
        SimUpsilon1 u = simUpsilon1Grad(t1, t2 + delays.getVal(d), decays.getVal(d), l);
        double pref = 0.5 * kSqrtPi * l;
        g.addVal(cov * w * 0.5 * kSqrtPi * (u.val + l * u.dl), q);
        g.addVal(cov * w * pref * u.dD, offD + d);
        g.addVal(cov * pref * u.val, offW + d * rank + q);
        g.addVal(cov * w * pref * u.dz, offDel + d);
      }
      else if(i1 >= outputDim && i2 < outputDim)
      {
        unsigned int q = i1 - outputDim;
        unsigned int d = i2;
        double l = lengthscales.getVal(q);
        double w = W.getVal(d, q);
        SimUpsilon1 u = simUpsilon1Grad(t2, t1 + delays.getVal(d), decays.getVal(d), l);
        double pref = 0.5 * kSqrtPi * l;
        g.addVal(cov * w * 0.5 * kSqrtPi * (u.val + l * u.dl), q);
        g.addVal(cov * w * pref * u.dD, offD + d);
        g.addVal(cov * pref * u.val, offW + d * rank + q);
        g.addVal(cov * w * pref * u.dz, offDel + d);
      }
      else
      {
        unsigned int d1 = i1;
        unsigned int d2 = i2;
        double D1 = decays.getVal(d1);
        double D2 = decays.getVal(d2);
        double Delta = delays.getVal(d1) - delays.getVal(d2);
        for(unsigned int q = 0; q < rank; q++)
        {
          double l = lengthscales.getVal(q);
          double w1 = W.getVal(d1, q);
          double w2 = W.getVal(d2, q);
          double w12 = w1 * w2;
          SimPart1 h12 = simPart1Grad(t1, t2, D1, D2, Delta, l);
          SimPart1 h21 = simPart1Grad(t2, t1, D2, D1, -Delta, l);
          double hSum = h12.val + h21.val;
          double pref = 0.5 * kSqrtPi * l;
          g.addVal(cov * w12 * 0.5 * kSqrtPi * (hSum + l * (h12.dl + h21.dl)), q);
          g.addVal(cov * w12 * pref * (h12.dD1 + h21.dD2), offD + d1);
          g.addVal(cov * w12 * pref * (h12.dD2 + h21.dD1), offD + d2);
          g.addVal(cov * w2 * pref * hSum, offW + d1 * rank + q);
          g.addVal(cov * w1 * pref * hSum, offW + d2 * rank + q);
          double dDel = cov * w12 * pref * (h12.dDelta - h21.dDelta);
          g.addVal(dDel, offDel + d1);
          g.addVal(-dDel, offDel + d2);
        }
      }
    }
  }
  if(regularise)
    addPriorGrad(g);
}
void CSimKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CSimKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(cvGrd.getRows() == X.getRows());
  DIMENSIONMATCH(cvGrd.getCols() == 1);
  g.zeros();
  const unsigned int offD = rank;
  const unsigned int offW = rank + outputDim;
  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i = _indexOf(X, r);
    if(i >= outputDim)
      continue;
    double cov = cvGrd.getVal(r, 0);
    if(cov == 0.0)
      continue;
    double t = X.getVal(r, 0);
    double D = decays.getVal(i);
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      double w = W.getVal(i, q);
      SimPart1 h = simPart1Grad(t, t, D, D, 0.0, l);
      g.addVal(cov * w * w * kSqrtPi * (h.val + l * h.dl), q);
      g.addVal(cov * w * w * kSqrtPi * l * (h.dD1 + h.dD2), offD + i);
      g.addVal(cov * 2.0 * w * kSqrtPi * l * h.val, offW + i * rank + q);
      // diag is invariant to delay_i (Delta = 0)
    }
  }
  if(regularise)
    addPriorGrad(g);
}
double CSimKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CSimKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CSimKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "outputDim", outputDim);
  writeToStream(out, "rank", rank);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CSimKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  outputDim = readIntFromStream(in, "outputDim");
  rank = readIntFromStream(in, "rank");
  _init();
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars != getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ============================================================================
// CIP-0048 Phase 2: CLfmKern (second-order latent force covariance, LFM/EQ_ODE2)
// ============================================================================
namespace {

using cplx = std::complex<double>;

// Weideman (1994) N=40 rational approximation for Faddeeva w(z) = exp(-z^2) erfc(-i z)
// in the upper half-plane Im(z) >= 0 (max rel err < 1e-14).
static const double kWeidemanL = 5.3182958969449885;
static const double kWeidemanA[40] = {
  -1.7782104277376346e-15, 1.2442163732423919e-15, 1.1330330646562234e-14, -5.394808429316202e-15,
  -7.0794779778713792e-14, 1.3636041457690459e-14, 4.5307339276301687e-13, 1.2009598791424322e-13,
  -2.9076379707248684e-12, -2.7274182912151447e-12, 1.7714363309551116e-11, 3.4727332121065047e-11,
  -9.0551299791741255e-11, -3.5632341521818489e-10, 2.1085999613035256e-10, 3.0177804921649453e-09,
  3.2497465163316973e-09, -1.8315616800990142e-08, -6.3517734893991926e-08, 1.4198642359075642e-08,
  5.9121369529110952e-07, 1.4835661133546716e-06, -1.0660138983310546e-06, -1.8007447144659883e-05,
  -5.5913092642314872e-05, -3.9393631454787331e-05, 0.0004398070159869397, 0.0027054056330738348,
  0.010048186242783461, 0.029202916471241864, 0.071823617790743227, 0.15504263802479484,
  0.29989437996150048, 0.5266528988277086, 0.8472174576593815, 1.2563815675765131,
  1.7253830848179779, 2.2015137948783119, 2.6160541527618606, 2.8996245093897053
};

static cplx lfmWofzUpper(cplx z)
{
  cplx iz(-z.imag(), z.real()); // i * z
  cplx denom = cplx(kWeidemanL, 0.0) - iz;
  cplx Z = (cplx(kWeidemanL, 0.0) + iz) / denom;
  cplx p = kWeidemanA[0];
  for(int i = 1; i < 40; i++)
    p = p * Z + kWeidemanA[i];
  return (2.0 * p) / (denom * denom) + kInvSqrtPi / denom;
}

static cplx lfmWofz(cplx z)
{
  if(z.imag() >= 0.0)
    return lfmWofzUpper(z);
  return 2.0 * std::exp(-z * z) - lfmWofzUpper(-z);
}

// Complex Upsilon_1(t, z, gamma, l) = (2 / (sqrt(pi) l)) int_0^t exp(-gamma(t-s)) exp(-(s-z)^2/l^2) ds
static cplx lfmUpsilon1(double t, double z, cplx gamma, double l)
{
  if(t == 0.0)
    return cplx(0.0, 0.0);
  double invL = 1.0 / l;
  cplx nu = 0.5 * gamma * l;
  cplx u1 = cplx((z - t) * invL, 0.0) + nu;
  cplx u2 = cplx(z * invL, 0.0) + nu;
  cplx iu1(-u1.imag(), u1.real());
  cplx iu2(-u2.imag(), u2.real());
  double tz = (t - z) * invL;
  double zl = z * invL;
  return std::exp(-tz * tz) * lfmWofz(iu1) - std::exp(-zl * zl - gamma * t) * lfmWofz(iu2);
}

static cplx lfmDUpsilon1DGamma(double t, double z, cplx gamma, double l)
{
  if(t == 0.0)
    return cplx(0.0, 0.0);
  cplx u = lfmUpsilon1(t, z, gamma, l);
  double invL = 1.0 / l;
  double tz = t - z;
  cplx E0 = std::exp(-(z * invL) * (z * invL) - gamma * t);
  double Et = std::exp(-(tz * invL) * (tz * invL));
  return (0.5 * gamma * l * l - tz) * u + (l * kInvSqrtPi) * (E0 - Et);
}

static cplx lfmH(double t1, double t2, cplx g1, cplx g2, double l)
{
  return (lfmUpsilon1(t1, t2, g1, l) - std::exp(-g2 * t2) * lfmUpsilon1(t1, 0.0, g1, l)) / (g1 + g2);
}

static cplx lfmDHDg1(double t1, double t2, cplx g1, cplx g2, double l)
{
  cplx hv = lfmH(t1, t2, g1, g2, l);
  return (lfmDUpsilon1DGamma(t1, t2, g1, l) - std::exp(-g2 * t2) * lfmDUpsilon1DGamma(t1, 0.0, g1, l) - hv) / (g1 + g2);
}

static cplx lfmDHDg2(double t1, double t2, cplx g1, cplx g2, double l)
{
  cplx hv = lfmH(t1, t2, g1, g2, l);
  return (t2 * std::exp(-g2 * t2) * lfmUpsilon1(t1, 0.0, g1, l) - hv) / (g1 + g2);
}

static cplx lfmD2HDg1Dg2(double t1, double t2, cplx g1, cplx g2, double l)
{
  cplx h1 = lfmDHDg1(t1, t2, g1, g2, l);
  cplx h2 = lfmDHDg2(t1, t2, g1, g2, l);
  return (t2 * std::exp(-g2 * t2) * lfmDUpsilon1DGamma(t1, 0.0, g1, l) - h2 - h1) / (g1 + g2);
}

// Scalar LFM K_fu kernel integral / (W_{d,q} * sqrt(pi)/2 * l)
static double lfmKfuBase(double t, double z, double C, double B, double l)
{
  if(t == 0.0)
    return 0.0;
  double disc = 0.25 * C * C - B;
  if(std::fabs(disc) < 1e-10)
    return -lfmDUpsilon1DGamma(t, z, cplx(0.5 * C, 0.0), l).real();
  cplx r = std::sqrt(cplx(disc, 0.0));
  cplx gp = cplx(0.5 * C, 0.0) + r;
  cplx gm = cplx(0.5 * C, 0.0) - r;
  return ((lfmUpsilon1(t, z, gm, l) - lfmUpsilon1(t, z, gp, l)) / (gp - gm)).real();
}

// Scalar LFM K_ff kernel integral / (W_{d1,q} W_{d2,q} * sqrt(pi)/2 * l)
static double lfmKffBase(double t1, double C1, double B1, double t2, double C2, double B2, double l)
{
  if(t1 == 0.0 || t2 == 0.0)
    return 0.0;
  double disc1 = 0.25 * C1 * C1 - B1;
  double disc2 = 0.25 * C2 * C2 - B2;
  bool crit1 = (std::fabs(disc1) < 1e-10);
  bool crit2 = (std::fabs(disc2) < 1e-10);
  if(!crit1 && !crit2)
  {
    cplx r1 = std::sqrt(cplx(disc1, 0.0));
    cplx r2 = std::sqrt(cplx(disc2, 0.0));
    cplx gp1 = cplx(0.5 * C1, 0.0) + r1, gm1 = cplx(0.5 * C1, 0.0) - r1;
    cplx gp2 = cplx(0.5 * C2, 0.0) + r2, gm2 = cplx(0.5 * C2, 0.0) - r2;
    cplx g1s[2] = {gm1, gp1}, g2s[2] = {gm2, gp2};
    double s1s[2] = {1.0, -1.0}, s2s[2] = {1.0, -1.0};
    cplx val(0.0, 0.0);
    for(int a = 0; a < 2; a++)
      for(int b = 0; b < 2; b++)
        val += (s1s[a] * s2s[b]) * (lfmH(t1, t2, g1s[a], g2s[b], l) + lfmH(t2, t1, g2s[b], g1s[a], l));
    return (val / ((gp1 - gm1) * (gp2 - gm2))).real();
  }
  else if(crit1 && crit2)
  {
    cplx a1(0.5 * C1, 0.0), a2(0.5 * C2, 0.0);
    return (lfmD2HDg1Dg2(t1, t2, a1, a2, l) + lfmD2HDg1Dg2(t2, t1, a2, a1, l)).real();
  }
  else if(crit1)
  {
    cplx a1(0.5 * C1, 0.0);
    cplx r2 = std::sqrt(cplx(disc2, 0.0));
    cplx gp2 = cplx(0.5 * C2, 0.0) + r2, gm2 = cplx(0.5 * C2, 0.0) - r2;
    cplx val = -(lfmDHDg1(t1, t2, a1, gm2, l) + lfmDHDg2(t2, t1, gm2, a1, l))
               +(lfmDHDg1(t1, t2, a1, gp2, l) + lfmDHDg2(t2, t1, gp2, a1, l));
    return (val / (gp2 - gm2)).real();
  }
  else
  {
    cplx a2(0.5 * C2, 0.0);
    cplx r1 = std::sqrt(cplx(disc1, 0.0));
    cplx gp1 = cplx(0.5 * C1, 0.0) + r1, gm1 = cplx(0.5 * C1, 0.0) - r1;
    cplx val = -(lfmDHDg2(t1, t2, gm1, a2, l) + lfmDHDg1(t2, t1, a2, gm1, l))
               +(lfmDHDg2(t1, t2, gp1, a2, l) + lfmDHDg1(t2, t1, a2, gp1, l));
    return (val / (gp1 - gm1)).real();
  }
}

struct LfmKfuGrad {
  double val;
  double dt;
  double dz;
  double dC;
  double dB;
  double dl;
};

static LfmKfuGrad lfmKfuBaseGrad(double t, double z, double C, double B, double l)
{
  LfmKfuGrad r;
  r.val = lfmKfuBase(t, z, C, B, l);
  const double h = 1e-6;
  double ht = (t > h) ? h : 0.5 * t;
  r.dt = (ht > 0.0) ? (lfmKfuBase(t + ht, z, C, B, l) - lfmKfuBase(t - ht, z, C, B, l)) / (2.0 * ht)
                    : (lfmKfuBase(t + h, z, C, B, l) - r.val) / h;
  r.dz = (lfmKfuBase(t, z + h, C, B, l) - lfmKfuBase(t, z - h, C, B, l)) / (2.0 * h);
  double hC = std::min(h, 0.25 * C);
  double hB = std::min(h, 0.25 * B);
  double hl = std::min(h, 0.25 * l);
  r.dC = (lfmKfuBase(t, z, C + hC, B, l) - lfmKfuBase(t, z, C - hC, B, l)) / (2.0 * hC);
  r.dB = (lfmKfuBase(t, z, C, B + hB, l) - lfmKfuBase(t, z, C, B - hB, l)) / (2.0 * hB);
  r.dl = (lfmKfuBase(t, z, C, B, l + hl) - lfmKfuBase(t, z, C, B, l - hl)) / (2.0 * hl);
  return r;
}

struct LfmKffGrad {
  double val;
  double dt1;
  double dt2;
  double dC1;
  double dB1;
  double dC2;
  double dB2;
  double dl;
};

static LfmKffGrad lfmKffBaseGrad(double t1, double C1, double B1,
                                 double t2, double C2, double B2, double l)
{
  LfmKffGrad r;
  r.val = lfmKffBase(t1, C1, B1, t2, C2, B2, l);
  const double h = 1e-6;
  double ht1 = (t1 > h) ? h : 0.5 * t1;
  double ht2 = (t2 > h) ? h : 0.5 * t2;
  r.dt1 = (ht1 > 0.0) ? (lfmKffBase(t1 + ht1, C1, B1, t2, C2, B2, l) - lfmKffBase(t1 - ht1, C1, B1, t2, C2, B2, l)) / (2.0 * ht1)
                      : (lfmKffBase(t1 + h, C1, B1, t2, C2, B2, l) - r.val) / h;
  r.dt2 = (ht2 > 0.0) ? (lfmKffBase(t1, C1, B1, t2 + ht2, C2, B2, l) - lfmKffBase(t1, C1, B1, t2 - ht2, C2, B2, l)) / (2.0 * ht2)
                      : (lfmKffBase(t1, C1, B1, t2 + h, C2, B2, l) - r.val) / h;
  double hC1 = std::min(h, 0.25 * C1), hB1 = std::min(h, 0.25 * B1);
  double hC2 = std::min(h, 0.25 * C2), hB2 = std::min(h, 0.25 * B2);
  double hl  = std::min(h, 0.25 * l);
  r.dC1 = (lfmKffBase(t1, C1 + hC1, B1, t2, C2, B2, l) - lfmKffBase(t1, C1 - hC1, B1, t2, C2, B2, l)) / (2.0 * hC1);
  r.dB1 = (lfmKffBase(t1, C1, B1 + hB1, t2, C2, B2, l) - lfmKffBase(t1, C1, B1 - hB1, t2, C2, B2, l)) / (2.0 * hB1);
  r.dC2 = (lfmKffBase(t1, C1, B1, t2, C2 + hC2, B2, l) - lfmKffBase(t1, C1, B1, t2, C2 - hC2, B2, l)) / (2.0 * hC2);
  r.dB2 = (lfmKffBase(t1, C1, B1, t2, C2, B2 + hB2, l) - lfmKffBase(t1, C1, B1, t2, C2, B2 - hB2, l)) / (2.0 * hB2);
  r.dl  = (lfmKffBase(t1, C1, B1, t2, C2, B2, l + hl) - lfmKffBase(t1, C1, B1, t2, C2, B2, l - hl)) / (2.0 * hl);
  return r;
}

} // namespace

CLfmKern::CLfmKern() : CKern(), outputDim(1), rank(1)
{
  _init();
  setInputDim(2);
  setInitParam();
}
CLfmKern::CLfmKern(unsigned int outDim, unsigned int rnk) : CKern(), outputDim(outDim), rank(rnk)
{
  _init();
  setInputDim(2);
  setInitParam();
}
CLfmKern::CLfmKern(const CMatrix& X, unsigned int outDim, unsigned int rnk)
  : CKern(), outputDim(outDim), rank(rnk)
{
  _init();
  setInputDim(X.getCols());
  DIMENSIONMATCH(getInputDim() == 2);
  setInitParam();
}
CLfmKern::CLfmKern(const CLfmKern& kern)
  : CKern(kern), outputDim(kern.outputDim), rank(kern.rank),
    lengthscales(kern.lengthscales), C(kern.C), B(kern.B), W(kern.W)
{
}
CLfmKern::~CLfmKern()
{
}
void CLfmKern::_init()
{
  BOUNDCHECK(outputDim >= 1);
  BOUNDCHECK(rank >= 1);
  nParams = rank + 2 * outputDim + outputDim * rank;
  setType("lfm");
  setName("Second-order latent force (LFM)");
  setStationary(false);
  lengthscales.resize(1, rank);
  C.resize(1, outputDim);
  B.resize(1, outputDim);
  W.resize(outputDim, rank);
  paramNames.clear();
  clearTransforms();
  for(unsigned int q = 0; q < rank; q++)
  {
    setParamName("lengthscale_" + ndlstrutil::itoa(q), q);
    addTransform(CTransform::defaultPositive(), q);
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    unsigned int idx = rank + d;
    setParamName("C_" + ndlstrutil::itoa(d), idx);
    addTransform(CTransform::defaultPositive(), idx);
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    unsigned int idx = rank + outputDim + d;
    setParamName("B_" + ndlstrutil::itoa(d), idx);
    addTransform(CTransform::defaultPositive(), idx);
  }
  for(unsigned int d = 0; d < outputDim; d++)
  {
    for(unsigned int q = 0; q < rank; q++)
    {
      unsigned int idx = rank + 2 * outputDim + d * rank + q;
      setParamName("W_" + ndlstrutil::itoa(d) + "_" + ndlstrutil::itoa(q), idx);
    }
  }
}
void CLfmKern::setInitParam()
{
  for(unsigned int q = 0; q < rank; q++)
    lengthscales.setVal(1.0, q);
  for(unsigned int d = 0; d < outputDim; d++)
  {
    C.setVal(1.0, d);
    B.setVal(1.0, d);
    for(unsigned int q = 0; q < rank; q++)
      W.setVal(1.0, d, q);
  }
}
void CLfmKern::setLengthscales(const CMatrix& lsIn)
{
  DIMENSIONMATCH(lsIn.getNumElements() == rank);
  for(unsigned int q = 0; q < rank; q++)
  {
    double v = lsIn.getVal(q);
    if(!(v > 0.0))
      throw ndlexceptions::Error("CLfmKern: lengthscale must be strictly positive.");
    lengthscales.setVal(v, q);
  }
}
void CLfmKern::setC(const CMatrix& CIn)
{
  DIMENSIONMATCH(CIn.getNumElements() == outputDim);
  for(unsigned int d = 0; d < outputDim; d++)
  {
    double v = CIn.getVal(d);
    if(!(v > 0.0))
      throw ndlexceptions::Error("CLfmKern: damping C must be strictly positive.");
    C.setVal(v, d);
  }
}
void CLfmKern::setB(const CMatrix& BIn)
{
  DIMENSIONMATCH(BIn.getNumElements() == outputDim);
  for(unsigned int d = 0; d < outputDim; d++)
  {
    double v = BIn.getVal(d);
    if(!(v > 0.0))
      throw ndlexceptions::Error("CLfmKern: stiffness B must be strictly positive.");
    B.setVal(v, d);
  }
}
void CLfmKern::setW(const CMatrix& Win)
{
  DIMENSIONMATCH(Win.getRows() == outputDim);
  DIMENSIONMATCH(Win.getCols() == rank);
  W.deepCopy(Win);
}
double CLfmKern::getVariance() const
{
  return 1.0;
}
void CLfmKern::setVariance(double /*val*/)
{
}
unsigned int CLfmKern::_indexOf(const CMatrix& X, unsigned int row) const
{
  DIMENSIONMATCH(X.getCols() == 2);
  return indexFromDouble(X.getVal(row, 1), outputDim + rank);
}
void CLfmKern::setParam(double val, unsigned int paramNum)
{
  BOUNDCHECK(paramNum < nParams);
  if(paramNum < rank)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CLfmKern: lengthscale must be strictly positive.");
    lengthscales.setVal(val, paramNum);
  }
  else if(paramNum < rank + outputDim)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CLfmKern: damping C must be strictly positive.");
    C.setVal(val, paramNum - rank);
  }
  else if(paramNum < rank + 2 * outputDim)
  {
    if(!(val > 0.0))
      throw ndlexceptions::Error("CLfmKern: stiffness B must be strictly positive.");
    B.setVal(val, paramNum - rank - outputDim);
  }
  else
  {
    unsigned int k = paramNum - rank - 2 * outputDim;
    W.setVal(val, k / rank, k % rank);
  }
}
double CLfmKern::getParam(unsigned int paramNum) const
{
  BOUNDCHECK(paramNum < nParams);
  if(paramNum < rank)
    return lengthscales.getVal(paramNum);
  else if(paramNum < rank + outputDim)
    return C.getVal(paramNum - rank);
  else if(paramNum < rank + 2 * outputDim)
    return B.getVal(paramNum - rank - outputDim);
  else
  {
    unsigned int k = paramNum - rank - 2 * outputDim;
    return W.getVal(k / rank, k % rank);
  }
}
double CLfmKern::computeElement(const CMatrix& X1, unsigned int index1,
                                const CMatrix& X2, unsigned int index2) const
{
  unsigned int i1 = _indexOf(X1, index1);
  unsigned int i2 = _indexOf(X2, index2);
  double t1 = X1.getVal(index1, 0);
  double t2 = X2.getVal(index2, 0);
  if(i1 >= outputDim && i2 >= outputDim)
  {
    unsigned int q1 = i1 - outputDim;
    unsigned int q2 = i2 - outputDim;
    if(q1 != q2)
      return 0.0;
    double r = (t1 - t2) / lengthscales.getVal(q1);
    return std::exp(-r * r);
  }
  else if(i1 < outputDim && i2 >= outputDim)
  {
    unsigned int d = i1;
    unsigned int q = i2 - outputDim;
    double l = lengthscales.getVal(q);
    return W.getVal(d, q) * 0.5 * kSqrtPi * l * lfmKfuBase(t1, t2, C.getVal(d), B.getVal(d), l);
  }
  else if(i1 >= outputDim && i2 < outputDim)
  {
    unsigned int q = i1 - outputDim;
    unsigned int d = i2;
    double l = lengthscales.getVal(q);
    return W.getVal(d, q) * 0.5 * kSqrtPi * l * lfmKfuBase(t2, t1, C.getVal(d), B.getVal(d), l);
  }
  else
  {
    unsigned int d1 = i1;
    unsigned int d2 = i2;
    double sum = 0.0;
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      sum += W.getVal(d1, q) * W.getVal(d2, q) * 0.5 * kSqrtPi * l
           * lfmKffBase(t1, C.getVal(d1), B.getVal(d1), t2, C.getVal(d2), B.getVal(d2), l);
    }
    return sum;
  }
}
double CLfmKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  unsigned int i = _indexOf(X, index);
  if(i >= outputDim)
    return 1.0;
  double t = X.getVal(index, 0);
  double Cd = C.getVal(i);
  double Bd = B.getVal(i);
  double sum = 0.0;
  for(unsigned int q = 0; q < rank; q++)
  {
    double l = lengthscales.getVal(q);
    double w = W.getVal(i, q);
    sum += w * w * 0.5 * kSqrtPi * l * lfmKffBase(t, Cd, Bd, t, Cd, Bd, l);
  }
  return sum;
}
void CLfmKern::getGradX(CMatrix& g, const CMatrix& X, unsigned int pointNo,
                        const CMatrix& X2, bool addG) const
{
  DIMENSIONMATCH(g.getRows() == X2.getRows());
  DIMENSIONMATCH(g.getCols() == 2);
  DIMENSIONMATCH(X.getCols() == 2);
  DIMENSIONMATCH(X2.getCols() == 2);
  if(!addG)
    g.zeros();
  unsigned int i1 = _indexOf(X, pointNo);
  double t1 = X.getVal(pointNo, 0);
  for(unsigned int r = 0; r < X2.getRows(); r++)
  {
    unsigned int i2 = _indexOf(X2, r);
    double t2 = X2.getVal(r, 0);
    double dt1 = 0.0;
    if(i1 >= outputDim && i2 >= outputDim)
    {
      unsigned int q1 = i1 - outputDim;
      unsigned int q2 = i2 - outputDim;
      if(q1 == q2)
      {
        double l = lengthscales.getVal(q1);
        double invL2 = 1.0 / (l * l);
        double diff = t1 - t2;
        dt1 = -2.0 * diff * invL2 * std::exp(-diff * diff * invL2);
      }
    }
    else if(i1 < outputDim && i2 >= outputDim)
    {
      unsigned int d = i1;
      unsigned int q = i2 - outputDim;
      double l = lengthscales.getVal(q);
      LfmKfuGrad u = lfmKfuBaseGrad(t1, t2, C.getVal(d), B.getVal(d), l);
      dt1 = W.getVal(d, q) * 0.5 * kSqrtPi * l * u.dt;
    }
    else if(i1 >= outputDim && i2 < outputDim)
    {
      unsigned int q = i1 - outputDim;
      unsigned int d = i2;
      double l = lengthscales.getVal(q);
      LfmKfuGrad u = lfmKfuBaseGrad(t2, t1, C.getVal(d), B.getVal(d), l);
      dt1 = W.getVal(d, q) * 0.5 * kSqrtPi * l * u.dz;
    }
    else
    {
      unsigned int d1 = i1;
      unsigned int d2 = i2;
      for(unsigned int q = 0; q < rank; q++)
      {
        double l = lengthscales.getVal(q);
        LfmKffGrad k = lfmKffBaseGrad(t1, C.getVal(d1), B.getVal(d1),
                                      t2, C.getVal(d2), B.getVal(d2), l);
        dt1 += W.getVal(d1, q) * W.getVal(d2, q) * 0.5 * kSqrtPi * l * k.dt1;
      }
    }
    g.addVal(dt1, r, 0);
  }
}
void CLfmKern::getDiagGradX(CMatrix& g, const CMatrix& X, bool addG) const
{
  DIMENSIONMATCH(g.getRows() == X.getRows());
  DIMENSIONMATCH(g.getCols() == 2);
  DIMENSIONMATCH(X.getCols() == 2);
  if(!addG)
    g.zeros();
  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i = _indexOf(X, r);
    if(i >= outputDim)
      continue;
    double t = X.getVal(r, 0);
    double Cd = C.getVal(i), Bd = B.getVal(i);
    double dt = 0.0;
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      double w = W.getVal(i, q);
      LfmKffGrad k = lfmKffBaseGrad(t, Cd, Bd, t, Cd, Bd, l);
      dt += w * w * 0.5 * kSqrtPi * l * (k.dt1 + k.dt2);
    }
    g.addVal(dt, r, 0);
  }
}
void CLfmKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                             const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(cvGrd.getRows() == X.getRows());
  DIMENSIONMATCH(cvGrd.getCols() == X2.getRows());
  g.zeros();
  const unsigned int offC = rank;
  const unsigned int offB = rank + outputDim;
  const unsigned int offW = rank + 2 * outputDim;

  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i1 = _indexOf(X, r);
    double t1 = X.getVal(r, 0);
    for(unsigned int c = 0; c < X2.getRows(); c++)
    {
      double cov = cvGrd.getVal(r, c);
      if(cov == 0.0)
        continue;
      unsigned int i2 = _indexOf(X2, c);
      double t2 = X2.getVal(c, 0);
      if(i1 >= outputDim && i2 >= outputDim)
      {
        unsigned int q1 = i1 - outputDim;
        unsigned int q2 = i2 - outputDim;
        if(q1 == q2)
        {
          double l = lengthscales.getVal(q1);
          double diff = t1 - t2;
          double r2 = (diff * diff) / (l * l);
          double dl = std::exp(-r2) * (2.0 * r2 / l);
          g.addVal(cov * dl, q1);
        }
      }
      else if(i1 < outputDim && i2 >= outputDim)
      {
        unsigned int d = i1;
        unsigned int q = i2 - outputDim;
        double l = lengthscales.getVal(q);
        double w = W.getVal(d, q);
        LfmKfuGrad u = lfmKfuBaseGrad(t1, t2, C.getVal(d), B.getVal(d), l);
        double pref = 0.5 * kSqrtPi * l;
        g.addVal(cov * w * 0.5 * kSqrtPi * (u.val + l * u.dl), q);
        g.addVal(cov * w * pref * u.dC, offC + d);
        g.addVal(cov * w * pref * u.dB, offB + d);
        g.addVal(cov * pref * u.val, offW + d * rank + q);
      }
      else if(i1 >= outputDim && i2 < outputDim)
      {
        unsigned int q = i1 - outputDim;
        unsigned int d = i2;
        double l = lengthscales.getVal(q);
        double w = W.getVal(d, q);
        LfmKfuGrad u = lfmKfuBaseGrad(t2, t1, C.getVal(d), B.getVal(d), l);
        double pref = 0.5 * kSqrtPi * l;
        g.addVal(cov * w * 0.5 * kSqrtPi * (u.val + l * u.dl), q);
        g.addVal(cov * w * pref * u.dC, offC + d);
        g.addVal(cov * w * pref * u.dB, offB + d);
        g.addVal(cov * pref * u.val, offW + d * rank + q);
      }
      else
      {
        unsigned int d1 = i1;
        unsigned int d2 = i2;
        for(unsigned int q = 0; q < rank; q++)
        {
          double l = lengthscales.getVal(q);
          double w1 = W.getVal(d1, q);
          double w2 = W.getVal(d2, q);
          double w12 = w1 * w2;
          LfmKffGrad k = lfmKffBaseGrad(t1, C.getVal(d1), B.getVal(d1),
                                        t2, C.getVal(d2), B.getVal(d2), l);
          double pref = 0.5 * kSqrtPi * l;
          g.addVal(cov * w12 * 0.5 * kSqrtPi * (k.val + l * k.dl), q);
          g.addVal(cov * w12 * pref * k.dC1, offC + d1);
          g.addVal(cov * w12 * pref * k.dC2, offC + d2);
          g.addVal(cov * w12 * pref * k.dB1, offB + d1);
          g.addVal(cov * w12 * pref * k.dB2, offB + d2);
          g.addVal(cov * w2 * pref * k.val, offW + d1 * rank + q);
          g.addVal(cov * w1 * pref * k.val, offW + d2 * rank + q);
        }
      }
    }
  }
  if(regularise)
    addPriorGrad(g);
}
void CLfmKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  getGradParams(g, X, X, cvGrd, regularise);
}
void CLfmKern::getDiagGradParams(CMatrix& g, const CMatrix& X, const CMatrix& cvGrd, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(cvGrd.getRows() == X.getRows());
  DIMENSIONMATCH(cvGrd.getCols() == 1);
  g.zeros();
  const unsigned int offC = rank;
  const unsigned int offB = rank + outputDim;
  const unsigned int offW = rank + 2 * outputDim;
  for(unsigned int r = 0; r < X.getRows(); r++)
  {
    unsigned int i = _indexOf(X, r);
    if(i >= outputDim)
      continue;
    double cov = cvGrd.getVal(r, 0);
    if(cov == 0.0)
      continue;
    double t = X.getVal(r, 0);
    double Cd = C.getVal(i), Bd = B.getVal(i);
    for(unsigned int q = 0; q < rank; q++)
    {
      double l = lengthscales.getVal(q);
      double w = W.getVal(i, q);
      LfmKffGrad k = lfmKffBaseGrad(t, Cd, Bd, t, Cd, Bd, l);
      double pref = 0.5 * kSqrtPi * l;
      g.addVal(cov * w * w * 0.5 * kSqrtPi * (k.val + l * k.dl), q);
      g.addVal(cov * w * w * pref * (k.dC1 + k.dC2), offC + i);
      g.addVal(cov * w * w * pref * (k.dB1 + k.dB2), offB + i);
      g.addVal(cov * 2.0 * w * pref * k.val, offW + i * rank + q);
    }
  }
  if(regularise)
    addPriorGrad(g);
}
double CLfmKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, cvGrd, false);
  return g.getVal(index);
}
double CLfmKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& cvGrd) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, cvGrd, false);
  return g.getVal(index);
}
void CLfmKern::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "baseType", getBaseType());
  writeToStream(out, "type", getType());
  writeToStream(out, "inputDim", getInputDim());
  writeToStream(out, "outputDim", outputDim);
  writeToStream(out, "rank", rank);
  writeToStream(out, "numParams", getNumParams());
  CMatrix par(1, getNumParams());
  getParams(par);
  par.toStream(out);
  writeToStream(out, "numPriors", getNumPriors());
  writePriorsToStream(out);
}
void CLfmKern::readParamsFromStream(istream& in)
{
  setInputDim(readIntFromStream(in, "inputDim"));
  outputDim = readIntFromStream(in, "outputDim");
  rank = readIntFromStream(in, "rank");
  _init();
  unsigned int nPars = readIntFromStream(in, "numParams");
  CMatrix par(1, nPars);
  par.fromStream(in);
  if(nPars != getNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "Listed number of parameters does not match computed number of parameters.");
  setParams(par);
  unsigned int numPriors = readIntFromStream(in, "numPriors");
  readPriorsFromStream(in, numPriors);
}

// ---------------------------------------------------------------------------
// CIP-0043 Phase 0: ReLU kernels (CReluKern, CReluardKern).
//
//   k(x,x') = var/(2 pi) sqrt(a a') J1(t),  J1 = sin t + (pi - t) cos t,
//   P = w <x,x'>_s + beta,  a = w <x,x>_s + beta,  cos t = P / sqrt(a a'),
//
// where <.,.>_s is the Euclidean inner product (CReluKern) or the inputScale-weighted
// one (CReluardKern).  With f = sqrt(a a') J1(P/sqrt(a a')) the partials are finite at
// t = 0 and t = pi:  df/dP = pi - t,  df/da = sqrt(a a') sin t / (2 a),  likewise for a'.
// ---------------------------------------------------------------------------
namespace {

struct ReluGeom
{
  double a, b, r, sinT, dP, kOverVar;
};

inline ReluGeom reluGeom(double w, double beta, double sxy, double sxx, double syy)
{
  ReluGeom e;
  e.a = w * sxx + beta;
  e.b = w * syy + beta;
  e.r = sqrt(e.a * e.b);
  double c = (w * sxy + beta) / e.r;
  if(c > 1.0) c = 1.0;
  if(c < -1.0) c = -1.0;
  const double theta = acos(c);
  e.sinT = sqrt(max(0.0, 1.0 - c * c));
  e.dP = M_PI - theta;
  e.kOverVar = e.r * (e.sinT + e.dP * c) / (2.0 * M_PI);
  return e;
}

// <A_i, B_j>_s with optional per-dimension scales.
inline double reluDot(const CMatrix& A, unsigned int i, const CMatrix& B, unsigned int j,
                      const CMatrix* sc)
{
  const unsigned int d = A.getCols();
  double s = 0.0;
  if(sc != 0)
    for(unsigned int q = 0; q < d; q++)
      s += A.getVal(i, q) * B.getVal(j, q) * sc->getVal(q);
  else
    for(unsigned int q = 0; q < d; q++)
      s += A.getVal(i, q) * B.getVal(j, q);
  return s;
}

inline double reluElement(const CMatrix& X1, unsigned int i1, const CMatrix& X2, unsigned int i2,
                          double w, double beta, double var, const CMatrix* sc)
{
  DIMENSIONMATCH(X1.getCols() == X2.getCols());
  return var * reluGeom(w, beta, reluDot(X1, i1, X2, i2, sc), reluDot(X1, i1, X1, i1, sc),
                        reluDot(X2, i2, X2, i2, sc)).kOverVar;
}

inline double reluDiagElement(const CMatrix& X, unsigned int i, double w, double beta,
                              double var, const CMatrix* sc)
{
  return 0.5 * var * (w * reluDot(X, i, X, i, sc) + beta);
}

CMatrix reluScaledCopy(const CMatrix& X, const CMatrix* sc)
{
  CMatrix Xs(X);
  if(sc != 0)
  {
    DIMENSIONMATCH(sc->getCols() == X.getCols());
    for(unsigned int j = 0; j < X.getCols(); j++)
      Xs.scaleCol(j, sqrt(sc->getVal(j)));
  }
  return Xs;
}

// X2 == 0: symmetric K(X,X) via syrk; otherwise K(X,X2) via gemm.
void reluCompute(CMatrix& K, const CMatrix& X, const CMatrix* X2, double w, double beta,
                 double var, const CMatrix* sc)
{
  DIMENSIONMATCH(K.rowsMatch(X));
  const unsigned int N = X.getRows();
  CMatrix Xs = reluScaledCopy(X, sc);
  vector<double> nx(N);
  for(unsigned int i = 0; i < N; i++)
    nx[i] = Xs.norm2Row(i);
  if(X2 == 0)
  {
    MATRIXPROPERTIES(K.isSquare());
    K.syrk(Xs, 1.0, 0.0, "u", "n");
    K.copySymmetric("u");
    for(unsigned int j = 0; j < N; j++)
      for(unsigned int i = 0; i <= j; i++)
      {
        const double kij = var * reluGeom(w, beta, K.getVal(i, j), nx[i], nx[j]).kOverVar;
        K.setVal(kij, i, j);
        if(i != j)
          K.setVal(kij, j, i);
      }
    K.setSymmetric(true);
    return;
  }
  DIMENSIONMATCH(X.getCols() == X2->getCols());
  DIMENSIONMATCH(K.getCols() == X2->getRows());
  const unsigned int M = X2->getRows();
  CMatrix X2s = reluScaledCopy(*X2, sc);
  vector<double> ny(M);
  for(unsigned int j = 0; j < M; j++)
    ny[j] = X2s.norm2Row(j);
  K.gemm(Xs, X2s, 1.0, 0.0, "n", "t");
  for(unsigned int j = 0; j < M; j++)
    for(unsigned int i = 0; i < N; i++)
      K.setVal(var * reluGeom(w, beta, K.getVal(i, j), nx[i], ny[j]).kOverVar, i, j);
}

// Gradient of <covGrad, K> with respect to (w, beta, var[, inputScale_q]).  X2 == 0 means
// K(X,X) with a symmetric covGrad (lower triangle used and doubled, plus the diagonal).
void reluGradParams(CMatrix& g, const CMatrix& X, const CMatrix* X2, const CMatrix& G,
                    double w, double beta, double var, const CMatrix* sc)
{
  const unsigned int d = X.getCols();
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  vector<double> gs(sc != 0 ? d : 0, 0.0);
  const double c0 = var / (2.0 * M_PI);
  const CMatrix& B = (X2 != 0) ? *X2 : X;
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    const double sxx = reluDot(X, i, X, i, sc);
    const unsigned int jEnd = (X2 != 0) ? B.getRows() : i + 1;
    for(unsigned int j = 0; j < jEnd; j++)
    {
      double wt = G.getVal(i, j);
      if(X2 == 0 && j < i)
        wt *= 2.0;
      if(wt == 0.0)
        continue;
      const double sxy = (X2 == 0 && j == i) ? sxx : reluDot(X, i, B, j, sc);
      const double syy = (X2 == 0 && j == i) ? sxx : reluDot(B, j, B, j, sc);
      const ReluGeom e = reluGeom(w, beta, sxy, sxx, syy);
      const double da = e.r * e.sinT / (2.0 * e.a);
      const double db = e.r * e.sinT / (2.0 * e.b);
      g0 += wt * c0 * (e.dP * sxy + da * sxx + db * syy);
      g1 += wt * c0 * (e.dP + da + db);
      g2 += wt * e.kOverVar;
      if(sc != 0)
        for(unsigned int q = 0; q < d; q++)
        {
          const double xa = X.getVal(i, q);
          const double xb = B.getVal(j, q);
          gs[q] += wt * c0 * w * (e.dP * xa * xb + da * xa * xa + db * xb * xb);
        }
    }
  }
  g.setVal(g0, 0);
  g.setVal(g1, 1);
  g.setVal(g2, 2);
  for(unsigned int q = 0; q < gs.size(); q++)
    g.setVal(gs[q], 3 + q);
}

// gX(k,:) (+)= d k(X_row, X2_k) / d X_row.
void reluGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG,
               double w, double beta, double var, const CMatrix* sc)
{
  DIMENSIONMATCH(gX.getRows() == X2.getRows());
  DIMENSIONMATCH(gX.getCols() == X.getCols());
  DIMENSIONMATCH(X.getCols() == X2.getCols());
  BOUNDCHECK(row < X.getRows());
  const double c0 = var / (2.0 * M_PI);
  const double sxx = reluDot(X, row, X, row, sc);
  for(unsigned int k = 0; k < X2.getRows(); k++)
  {
    const ReluGeom e = reluGeom(w, beta, reluDot(X, row, X2, k, sc), sxx, reluDot(X2, k, X2, k, sc));
    const double rs = e.r * e.sinT / e.a;
    for(unsigned int j = 0; j < X.getCols(); j++)
    {
      const double s = (sc != 0) ? sc->getVal(j) : 1.0;
      double val = c0 * w * s * (e.dP * X2.getVal(k, j) + rs * X.getVal(row, j));
      if(addG)
        val += gX.getVal(k, j);
      gX.setVal(val, k, j);
    }
  }
}

void reluDiagGradX(CMatrix& gX, const CMatrix& X, bool addG, double w, double var,
                   const CMatrix* sc)
{
  DIMENSIONMATCH(gX.dimensionsMatch(X));
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X.getCols(); j++)
    {
      const double s = (sc != 0) ? sc->getVal(j) : 1.0;
      double val = var * w * s * X.getVal(i, j);
      if(addG)
        val += gX.getVal(i, j);
      gX.setVal(val, i, j);
    }
}

// out(p,:) += sum_q G(p,q) dk(A_p, B_q)/dA_p (CIP-0043 Phase 1).  With T1 = G (.) (pi - t) and
// r_p = sum_q G sqrt(a a') sin t / a_p, the gradient is c0 w s_j [ (T1 B)(p,j) + r_p A(p,j) ]:
// one GEMM for the Gram matrix and one for T1 B.  Finite at t = 0 and t = pi.
void reluFirstArgGrad(CMatrix& out, const CMatrix& G, const CMatrix& A, const CMatrix& Bm,
                      double w, double beta, double var, const CMatrix* sc)
{
  const unsigned int P = A.getRows();
  const unsigned int Q = Bm.getRows();
  const unsigned int d = A.getCols();
  DIMENSIONMATCH(G.getRows() == P && G.getCols() == Q);
  DIMENSIONMATCH(Bm.getCols() == d);
  DIMENSIONMATCH(out.getRows() == P && out.getCols() == d);
  CMatrix As = reluScaledCopy(A, sc);
  CMatrix Bs = reluScaledCopy(Bm, sc);
  CMatrix N(P, Q);
  N.gemm(As, Bs, 1.0, 0.0, "n", "t");
  vector<double> nA(P), nB(Q);
  for(unsigned int p = 0; p < P; p++)
    nA[p] = As.norm2Row(p);
  for(unsigned int q = 0; q < Q; q++)
    nB[q] = Bs.norm2Row(q);
  CMatrix T(P, Q);
  vector<double> r(P, 0.0);
  for(unsigned int q = 0; q < Q; q++)
    for(unsigned int p = 0; p < P; p++)
    {
      const ReluGeom e = reluGeom(w, beta, N.getVal(p, q), nA[p], nB[q]);
      const double g = G.getVal(p, q);
      T.setVal(g * e.dP, p, q);
      r[p] += g * e.r * e.sinT / e.a;
    }
  CMatrix R(P, d);
  R.gemm(T, Bm, 1.0, 0.0, "n", "n");
  const double c0 = var / (2.0 * M_PI);
  for(unsigned int p = 0; p < P; p++)
    for(unsigned int j = 0; j < d; j++)
    {
      const double s = (sc != 0) ? sc->getVal(j) : 1.0;
      out.addVal(c0 * w * s * (R.getVal(p, j) + r[p] * A.getVal(p, j)), p, j);
    }
}

// gX(b,:) += sum_m gKuf(m,b) dk(z_m, x_b)/dx_b.
void reluInducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X, const CMatrix& gKuf,
                       double w, double beta, double var, const CMatrix* sc)
{
  DIMENSIONMATCH(gKuf.getRows() == Z.getRows() && gKuf.getCols() == X.getRows());
  DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == Z.getCols());
  CMatrix G(X.getRows(), Z.getRows());
  for(unsigned int m = 0; m < Z.getRows(); m++)
    for(unsigned int b = 0; b < X.getRows(); b++)
      G.setVal(gKuf.getVal(m, b), b, m);
  reluFirstArgGrad(gX, G, X, Z, w, beta, var, sc);
}

// gZ = d/dZ of <gKuf, K_uf> + <gKuu, K_uu> (overwrites gZ), as for the MLP kernels.
void reluInducingGradZ(CMatrix& gZ, const CKern& kern, const CMatrix& Z, const CMatrix& X,
                       const CMatrix& gKuu, const CMatrix& gKuf, double w, double beta,
                       double var, const CMatrix* sc)
{
  const unsigned int M = Z.getRows();
  const unsigned int d = Z.getCols();
  DIMENSIONMATCH(gKuu.getRows() == M && gKuu.getCols() == M);
  DIMENSIONMATCH(gKuf.getRows() == M && gKuf.getCols() == X.getRows());
  DIMENSIONMATCH(X.getCols() == d);
  gZ.resize(M, d);
  gZ.zeros();
  reluFirstArgGrad(gZ, gKuf, Z, X, w, beta, var, sc);
  // K_uu symmetric: factor 2 off the diagonal; the diagonal uses d k(z,z)/dz (getDiagGradX).
  CMatrix Gu(gKuu);
  Gu.scale(2.0);
  for(unsigned int i = 0; i < M; i++)
    Gu.setVal(0.0, i, i);
  reluFirstArgGrad(gZ, Gu, Z, Z, w, beta, var, sc);
  CMatrix dgKX(M, d);
  kern.getDiagGradX(dgKX, Z);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      gZ.addVal(dgKX.getVal(i, j) * gKuu.getVal(i, i), i, j);
}

} // namespace

// ---- CReluKern ----
CReluKern::CReluKern() : CKern()
{
  _init();
}
CReluKern::CReluKern(unsigned int inDim) : CKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CReluKern::CReluKern(const CMatrix& X) : CKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CReluKern::CReluKern(const CReluKern& kern) : CKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  weightVariance = kern.weightVariance;
  biasVariance = kern.biasVariance;
  variance = kern.variance;
}
CReluKern::~CReluKern()
{
}
double CReluKern::getVariance() const
{
  return variance;
}
void CReluKern::_init()
{
  nParams = 3;
  setType("relu");
  setName("ReLU");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);
}
void CReluKern::setInitParam()
{
  weightVariance = 10.0;
  biasVariance = 10.0;
  variance = 1.0;
}
void CReluKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0: weightVariance = val; break;
  case 1: biasVariance = val; break;
  case 2: variance = val; break;
  default: throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CReluKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0: return weightVariance;
  case 1: return biasVariance;
  case 2: return variance;
  default: throw ndlexceptions::Error("Requested parameter doesn't exist.");
  }
}
double CReluKern::getWhite() const
{
  return 0.0;
}
double CReluKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return reluDiagElement(X, index, weightVariance, biasVariance, variance, 0);
}
double CReluKern::computeElement(const CMatrix& X1, unsigned int index1,
                                 const CMatrix& X2, unsigned int index2) const
{
  return reluElement(X1, index1, X2, index2, weightVariance, biasVariance, variance, 0);
}
void CReluKern::compute(CMatrix& K, const CMatrix& X) const
{
  reluCompute(K, X, 0, weightVariance, biasVariance, variance, 0);
}
void CReluKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  reluCompute(K, X, &X2, weightVariance, biasVariance, variance, 0);
}
void CReluKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols() == 1);
  BOUNDCHECK(row < X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CReluKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  reluGradX(gX, X, row, X2, addG, weightVariance, biasVariance, variance, 0);
}
void CReluKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  reluDiagGradX(gX, X, addG, weightVariance, variance, 0);
}
void CReluKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                              const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(covGrad.getRows() == X.getRows() && covGrad.getCols() == X2.getRows());
  reluGradParams(g, X, &X2, covGrad, weightVariance, biasVariance, variance, 0);
  if(regularise)
    addPriorGrad(g);
}
void CReluKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(X.rowsMatch(covGrad));
  reluGradParams(g, X, 0, covGrad, weightVariance, biasVariance, variance, 0);
  if(regularise)
    addPriorGrad(g);
}
double CReluKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, covGrad, false);
  return g.getVal(index);
}
double CReluKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, covGrad, false);
  return g.getVal(index);
}

// ---- CReluardKern ----
CReluardKern::CReluardKern() : CArdKern()
{
  _init();
}
CReluardKern::CReluardKern(unsigned int inDim) : CArdKern(inDim)
{
  _init();
  setInputDim(inDim);
}
CReluardKern::CReluardKern(const CMatrix& X) : CArdKern(X)
{
  _init();
  setInputDim(X.getCols());
}
CReluardKern::CReluardKern(const CReluardKern& kern) : CArdKern(kern)
{
  _init();
  setInputDim(kern.getInputDim());
  weightVariance = kern.weightVariance;
  biasVariance = kern.biasVariance;
  variance = kern.variance;
  scales = kern.scales;
}
CReluardKern::~CReluardKern()
{
}
double CReluardKern::getVariance() const
{
  return variance;
}
void CReluardKern::_init()
{
  nParams = 3;
  setType("reluard");
  setName("ReLU ARD");
  setParamName("weightVariance", 0);
  addTransform(CTransform::defaultPositive(), 0);
  setParamName("biasVariance", 1);
  addTransform(CTransform::defaultPositive(), 1);
  setParamName("variance", 2);
  addTransform(CTransform::defaultPositive(), 2);
  setStationary(false);
}
void CReluardKern::setInitParam()
{
  nParams = 3 + getInputDim();
  weightVariance = 10.0;
  biasVariance = 10.0;
  variance = 1.0;
  scales.resize(1, getInputDim());
  scales.setVals(0.5);
  for(unsigned int i = 3; i < getInputDim() + 3; i++)
  {
    setParamName("inputScale", i);
  }
  initScaleTransforms(3);
}
void CReluardKern::setParam(double val, unsigned int paramNo)
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0: weightVariance = val; break;
  case 1: biasVariance = val; break;
  case 2: variance = val; break;
  default: scales.setVal(val, paramNo - 3);
  }
}
double CReluardKern::getParam(unsigned int paramNo) const
{
  BOUNDCHECK(paramNo < nParams);
  switch(paramNo)
  {
  case 0: return weightVariance;
  case 1: return biasVariance;
  case 2: return variance;
  default: return scales.getVal(paramNo - 3);
  }
}
double CReluardKern::getWhite() const
{
  return 0.0;
}
double CReluardKern::diagComputeElement(const CMatrix& X, unsigned int index) const
{
  return reluDiagElement(X, index, weightVariance, biasVariance, variance, &scales);
}
double CReluardKern::computeElement(const CMatrix& X1, unsigned int index1,
                                    const CMatrix& X2, unsigned int index2) const
{
  return reluElement(X1, index1, X2, index2, weightVariance, biasVariance, variance, &scales);
}
void CReluardKern::compute(CMatrix& K, const CMatrix& X) const
{
  reluCompute(K, X, 0, weightVariance, biasVariance, variance, &scales);
}
void CReluardKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const
{
  reluCompute(K, X, &X2, weightVariance, biasVariance, variance, &scales);
}
void CReluardKern::compute(CMatrix& K, const CMatrix& X, const CMatrix& X2, unsigned int row) const
{
  DIMENSIONMATCH(K.rowsMatch(X));
  DIMENSIONMATCH(K.getCols() == 1);
  BOUNDCHECK(row < X2.getRows());
  for(unsigned int i = 0; i < X.getRows(); i++)
    K.setVal(computeElement(X, i, X2, row), i, 0);
}
void CReluardKern::getGradX(CMatrix& gX, const CMatrix& X, unsigned int row, const CMatrix& X2, bool addG) const
{
  reluGradX(gX, X, row, X2, addG, weightVariance, biasVariance, variance, &scales);
}
void CReluardKern::getDiagGradX(CMatrix& gX, const CMatrix& X, bool addG) const
{
  reluDiagGradX(gX, X, addG, weightVariance, variance, &scales);
}
void CReluardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& X2,
                                 const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(covGrad.getRows() == X.getRows() && covGrad.getCols() == X2.getRows());
  reluGradParams(g, X, &X2, covGrad, weightVariance, biasVariance, variance, &scales);
  if(regularise)
    addPriorGrad(g);
}
void CReluardKern::getGradParams(CMatrix& g, const CMatrix& X, const CMatrix& covGrad, bool regularise) const
{
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == nParams);
  DIMENSIONMATCH(X.rowsMatch(covGrad));
  reluGradParams(g, X, 0, covGrad, weightVariance, biasVariance, variance, &scales);
  if(regularise)
    addPriorGrad(g);
}
double CReluardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& X2, const CMatrix& covGrad) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, X2, covGrad, false);
  return g.getVal(index);
}
double CReluardKern::getGradParam(unsigned int index, const CMatrix& X, const CMatrix& covGrad) const
{
  BOUNDCHECK(index < nParams);
  CMatrix g(1, nParams);
  getGradParams(g, X, covGrad, false);
  return g.getVal(index);
}

// CIP-0043 Phase 1: batched inducing gradients.
void CReluKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  reluInducingGradX(gX, Z, X, gKuf, weightVariance, biasVariance, variance, 0);
}
void CReluKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuu, const CMatrix& gKuf,
                          const CMatrix* /*KuuCached*/, const CMatrix* /*KufCached*/) const
{
  reluInducingGradZ(gZ, *this, Z, X, gKuu, gKuf, weightVariance, biasVariance, variance, 0);
}
void CReluardKern::inducingGradX(CMatrix& gX, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuf, const CMatrix* /*KufCached*/) const
{
  reluInducingGradX(gX, Z, X, gKuf, weightVariance, biasVariance, variance, &scales);
}
void CReluardKern::inducingGradZ(CMatrix& gZ, const CMatrix& Z, const CMatrix& X,
                          const CMatrix& gKuu, const CMatrix& gKuf,
                          const CMatrix* /*KuuCached*/, const CMatrix* /*KufCached*/) const
{
  reluInducingGradZ(gZ, *this, Z, X, gKuu, gKuf, weightVariance, biasVariance, variance, &scales);
}

// ---------------------------------------------------------------------------------------------
// CIP-0043 Phase 2: ReLU ridge windows in prior-whitened weight space (general Sigma).
//
// With x_hat = Sigma^{1/2} x_tilde (bias coordinate appended) the ridge feature is
// sqrt(variance) relu(omega . x_hat), omega ~ N(0, I).  Against a Gaussian ridge window
// (direction v_m, offset a_m, softness s) the integral is
//   K_fu[n,m] = sqrt(variance) A_m softReLU(mu_m t, |x_hat|^2 - (1 - c_s) t^2),  t = v_m . x_hat,
// with c_s, mu_m, A_m exactly as for the arc-cosine order-1 windows (which are the Sigma = I case).
// There is no "+1" in the denominator, so unlike the MLP erf windows the result is homogeneous.
// Gradients follow x_hat -> Sigma_j through dx_hat_j / dSigma_j = x_hat_j / (2 Sigma_j).
//
// Two evaluation paths: a per-element reference (CKern::setLegacyRidge(true)) and a GEMM bulk path
// (default) in the style of CIP-003F.  The scalar soft-ReLU maths is shared.
// ---------------------------------------------------------------------------------------------
namespace {

inline void reluSoftEval(double mean, double vlin, double& soft, double& dM, double& dV)
{
  if(!(vlin > 1e-28))
  {
    soft = (mean > 0.0) ? mean : 0.0;
    dM = (mean > 0.0) ? 1.0 : 0.0;
    dV = 0.0;
    return;
  }
  const double sig = sqrt(vlin);
  const double z = mean / sig;
  const double Phi = arccosNormCdf(z);
  const double phi = arccosNormPdf(z);
  soft = mean * Phi + sig * phi;
  dM = Phi;
  dV = 0.5 * phi / sig;
}

struct ReluRidgeSetup
{
  unsigned int N, M, Dp, d;
  double s, s2, cs, dcs, B, var;
  vector<double> sq, n2, mu, Am, aVec, dmuDs, dAmDs;
  CMatrix Xh; // N x Dp, x_hat = Sigma^{1/2} x_tilde

  void init(double variance, const vector<double>& sigmaDiag, const CMatrix& X,
            const CMatrix& V, const CMatrix& a, double sIn)
  {
    N = X.getRows();
    M = V.getRows();
    d = X.getCols();
    Dp = d + 1;
    DIMENSIONMATCH(V.getCols() == Dp);
    DIMENSIONMATCH(sigmaDiag.size() == Dp);
    DIMENSIONMATCH(a.getRows() == M && a.getCols() == 1);
    BOUNDCHECK(sIn > 0.0 && variance >= 0.0);
    for(unsigned int j = 0; j < Dp; j++)
      BOUNDCHECK(sigmaDiag[j] > 0.0);
    var = variance;
    s = sIn;
    s2 = s * s;
    cs = 2.0 * s2 / (2.0 + s2);
    dcs = 8.0 * s / ((2.0 + s2) * (2.0 + s2));
    B = sqrt(variance);
    sq.resize(Dp);
    for(unsigned int j = 0; j < Dp; j++)
      sq[j] = sqrt(sigmaDiag[j]);
    Xh.resize(N, Dp);
    n2.assign(N, 0.0);
    for(unsigned int n = 0; n < N; n++)
    {
      double acc = 0.0;
      for(unsigned int j = 0; j < d; j++)
      {
        const double xh = sq[j] * X.getVal(n, j);
        Xh.setVal(xh, n, j);
        acc += xh * xh;
      }
      Xh.setVal(sq[d], n, d);
      n2[n] = acc + sigmaDiag[d];
    }
    mu.resize(M);
    Am.resize(M);
    aVec.resize(M);
    dmuDs.resize(M);
    dAmDs.resize(M);
    const double a0 = pow(2.0 * M_PI, -0.25) * pow(M_PI * s2, -0.25) * sqrt(2.0 * M_PI * cs);
    for(unsigned int m = 0; m < M; m++)
    {
      const double am = a.getVal(m, 0);
      aVec[m] = am;
      mu[m] = am * cs / s2;
      Am[m] = a0 * exp(mu[m] * mu[m] / (2.0 * cs) - am * am / (2.0 * s2));
      dmuDs[m] = am * (s * dcs - 2.0 * cs) / (s2 * s);
      const double dlogA = -0.5 / s + 0.5 * dcs / cs + mu[m] * dmuDs[m] / cs
                           - mu[m] * mu[m] * dcs / (2.0 * cs * cs) + am * am / (s2 * s);
      dAmDs[m] = Am[m] * dlogA;
    }
  }

  // Scalar state of pair (n,m) given t = v_m . x_hat_n.
  inline void pair(unsigned int n, unsigned int m, double t, double& soft, double& dM,
                   double& dV) const
  {
    const double vlin = max(n2[n] - (1.0 - cs) * t * t, 0.0);
    reluSoftEval(mu[m] * t, vlin, soft, dM, dV);
  }
};

void reluRidgeKfu(CMatrix& Kfu, double variance, const vector<double>& sigmaDiag,
                  const CMatrix& X, const CMatrix& V, const CMatrix& a, double s)
{
  ReluRidgeSetup st;
  st.init(variance, sigmaDiag, X, V, a, s);
  Kfu.resize(st.N, st.M);
  CMatrix T;
  if(!gRidgeLegacy)
  {
    T.resize(st.N, st.M);
    T.gemm(st.Xh, V, 1.0, 0.0, "N", "T");
  }
  for(unsigned int n = 0; n < st.N; n++)
    for(unsigned int m = 0; m < st.M; m++)
    {
      double t;
      if(gRidgeLegacy)
      {
        t = 0.0;
        for(unsigned int k = 0; k < st.Dp; k++)
          t += V.getVal(m, k) * st.Xh.getVal(n, k);
      }
      else
        t = T.getVal(n, m);
      double soft, dM, dV;
      st.pair(n, m, t, soft, dM, dV);
      Kfu.setVal(st.B * st.Am[m] * soft, n, m);
    }
}

// <gKfu, dK_fu/d(.)> for every ridge quantity; a null pointer skips that output.
//   gSig : (d+1) gradient w.r.t. the diagonal prior variances Sigma_j (bias last)
//   gVar : kernel variance;  gV, ga : window directions / offsets;  gX : inputs;  gS : softness
void reluRidgeGradAll(double variance, const vector<double>& sigmaDiag, const CMatrix& X,
                      const CMatrix& V, const CMatrix& a, double s, const CMatrix& gKfu,
                      vector<double>* gSig, double* gVar, CMatrix* gV, CMatrix* ga,
                      CMatrix* gX, double* gS)
{
  ReluRidgeSetup st;
  st.init(variance, sigmaDiag, X, V, a, s);
  const unsigned int N = st.N, M = st.M, Dp = st.Dp, d = st.d;
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  if(gSig) gSig->assign(Dp, 0.0);
  if(gVar) *gVar = 0.0;
  if(gV) { gV->resize(M, Dp); gV->zeros(); }
  if(ga) { ga->resize(M, 1); ga->zeros(); }
  if(gX) { gX->resize(N, d); gX->zeros(); }
  double accS = 0.0, accVar = 0.0;
  const bool needDx = (gSig != 0) || (gX != 0);
  const bool needP = needDx || (gV != 0);
  const double c1 = 1.0 - st.cs;

  CMatrix T, P, Q;
  vector<double> R;
  if(!gRidgeLegacy)
  {
    T.resize(N, M);
    T.gemm(st.Xh, V, 1.0, 0.0, "N", "T");
  }
  if(needP && !gRidgeLegacy)
    P.resize(N, M);
  if(needDx && !gRidgeLegacy)
    R.assign(N, 0.0);
  // Legacy accumulation of d K / d x_hat (row-wise) and of gV.
  vector<double> dxh(Dp);

  for(unsigned int n = 0; n < N; n++)
  {
    if(gRidgeLegacy && needDx)
      std::fill(dxh.begin(), dxh.end(), 0.0);
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      double t;
      if(gRidgeLegacy)
      {
        t = 0.0;
        for(unsigned int k = 0; k < Dp; k++)
          t += V.getVal(m, k) * st.Xh.getVal(n, k);
      }
      else
        t = T.getVal(n, m);
      if(w == 0.0)
      {
        if(!gRidgeLegacy && needP)
          P.setVal(0.0, n, m);
        continue;
      }
      double soft, dM, dV;
      st.pair(n, m, t, soft, dM, dV);
      const double pref = w * st.B * st.Am[m];
      accVar += pref * soft;
      const double Dt = dM * st.mu[m] - 2.0 * c1 * t * dV; // d soft / d t
      if(needP)
      {
        if(gRidgeLegacy)
        {
          if(needDx)
            for(unsigned int k = 0; k < Dp; k++)
              dxh[k] += pref * (Dt * V.getVal(m, k) + 2.0 * dV * st.Xh.getVal(n, k));
          if(gV)
            for(unsigned int k = 0; k < Dp; k++)
              gV->addVal(pref * Dt * st.Xh.getVal(n, k), m, k);
        }
        else
        {
          P.setVal(pref * Dt, n, m);
          if(needDx)
            R[n] += pref * 2.0 * dV;
        }
      }
      if(ga)
      {
        const double dAmDa = st.Am[m] * (st.mu[m] - st.aVec[m]) / st.s2;
        const double dmuDa = st.cs / st.s2;
        ga->addVal(w * st.B * (dAmDa * soft + st.Am[m] * dM * dmuDa * t), m, 0);
      }
      if(gS)
      {
        const double dsoft = dM * st.dmuDs[m] * t + dV * t * t * st.dcs;
        accS += w * st.B * (st.dAmDs[m] * soft + st.Am[m] * dsoft);
      }
    }
    if(gRidgeLegacy && needDx)
      for(unsigned int j = 0; j < Dp; j++)
      {
        if(gSig)
          (*gSig)[j] += dxh[j] * st.Xh.getVal(n, j) / (2.0 * sigmaDiag[j]);
        if(gX && j < d)
          gX->addVal(dxh[j] * st.sq[j], n, j);
      }
  }
  if(!gRidgeLegacy && needP)
  {
    if(needDx)
    {
      Q.resize(N, Dp);
      Q.gemm(P, V, 1.0, 0.0, "N", "N");
      for(unsigned int n = 0; n < N; n++)
        for(unsigned int j = 0; j < Dp; j++)
        {
          const double q = Q.getVal(n, j) + R[n] * st.Xh.getVal(n, j);
          if(gSig)
            (*gSig)[j] += q * st.Xh.getVal(n, j) / (2.0 * sigmaDiag[j]);
          if(gX && j < d)
            gX->addVal(q * st.sq[j], n, j);
        }
    }
    if(gV)
      gV->gemm(P, st.Xh, 1.0, 0.0, "T", "N");
  }
  if(gVar && variance > 0.0)
    *gVar = 0.5 * accVar / variance;
  if(gS)
    *gS = accS;
}

// Map (gSig, gVar) to the parameter row of CReluKern / CReluardKern
// (weightVariance, biasVariance, variance[, inputScale_0..d-1]).
inline void reluRidgeParamRow(CMatrix& g, const vector<double>& gSig, double gVar,
                              unsigned int d, double weightVariance, const CMatrix* scales)
{
  g.zeros();
  double gW = 0.0;
  for(unsigned int j = 0; j < d; j++)
    gW += scales ? gSig[j] * scales->getVal(j) : gSig[j];
  g.setVal(gW, 0);
  g.setVal(gSig[d], 1);
  g.setVal(gVar, 2);
  if(scales)
    for(unsigned int j = 0; j < d; j++)
      g.setVal(gSig[j] * weightVariance, 3 + j);
}

inline vector<double> reluSigmaDiag(unsigned int d, double weightVariance, double biasVariance,
                                    const CMatrix* scales)
{
  vector<double> sigmaDiag(d + 1, weightVariance);
  if(scales)
    for(unsigned int j = 0; j < d; j++)
      sigmaDiag[j] = weightVariance * scales->getVal(j);
  sigmaDiag[d] = biasVariance;
  return sigmaDiag;
}

} // namespace

void CReluKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                    const CMatrix& a, double s) const
{
  DIMENSIONMATCH(X.getCols() == getInputDim());
  reluRidgeKfu(Kfu, variance, reluSigmaDiag(getInputDim(), weightVariance, biasVariance, 0),
               X, V, a, s);
}
void CReluKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                  const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> gSig;
  double gVar = 0.0;
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, 0), X, V, a, s, gKfu,
                   &gSig, &gVar, 0, 0, 0, 0);
  reluRidgeParamRow(g, gSig, gVar, d, weightVariance, 0);
}
void CReluKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                             const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, 0), X, V, a, s, gKfu,
                   0, 0, 0, 0, &gX, 0);
}
void CReluKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                             const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  double acc = 0.0;
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, 0), X, V, a, s, gKfu,
                   0, 0, 0, 0, 0, &acc);
  gS.resize(1, 1);
  gS.setVal(acc, 0);
}
void CReluKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                              const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, 0), X, V, a, s, gKfu,
                   0, 0, &gV, &ga, 0, 0);
}

void CReluardKern::wsRidgeCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                       const CMatrix& a, double s) const
{
  DIMENSIONMATCH(X.getCols() == getInputDim());
  reluRidgeKfu(Kfu, variance, reluSigmaDiag(getInputDim(), weightVariance, biasVariance, &scales),
               X, V, a, s);
}
void CReluardKern::wsRidgeGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                     const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> gSig;
  double gVar = 0.0;
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales), X, V, a, s,
                   gKfu, &gSig, &gVar, 0, 0, 0, 0);
  reluRidgeParamRow(g, gSig, gVar, d, weightVariance, &scales);
}
void CReluardKern::wsRidgeGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                                const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales), X, V, a, s,
                   gKfu, 0, 0, 0, 0, &gX, 0);
}
void CReluardKern::wsRidgeGradS(CMatrix& gS, const CMatrix& X, const CMatrix& V,
                                const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  double acc = 0.0;
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales), X, V, a, s,
                   gKfu, 0, 0, 0, 0, 0, &acc);
  gS.resize(1, 1);
  gS.setVal(acc, 0);
}
void CReluardKern::wsRidgeGradVA(CMatrix& gV, CMatrix& ga, const CMatrix& X, const CMatrix& V,
                                 const CMatrix& a, double s, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  reluRidgeGradAll(variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales), X, V, a, s,
                   gKfu, 0, 0, &gV, &ga, 0, 0);
}

// ---------------------------------------------------------------------------------------------
// CIP-0043 Phase 2b: fixed Hermite ridge windows for ReLU.
//
// Window psi_{v,k}(omega) = He_k(v . omega) / sqrt(k!) sqrt(N(omega; 0, I)), |v| = 1, so
//   K_fu = sqrt(variance) E_N[ relu(omega . x_hat) He_k(v . omega) ] / sqrt(k!).
// Gaussian integration by parts moves the k derivatives onto the feature:
//   E[F(omega) He_k(v . omega)] = E[(v . grad)^k F] = t^k E[relu^(k)(z)],  z ~ N(0, n^2),
// with t = v . x_hat, n = |x_hat| (> 0 because the bias coordinate is positive).  Then
//   k = 0 : E relu(z)  = n / sqrt(2 pi)
//   k = 1 : E step(z)  = 1/2
//   k >= 2: relu^(k) = delta^(k-2), whose expectation is (-1)^((k-2)/2) (k-3)!! / (sqrt(2 pi) n^(k-1))
//           for even k and 0 for odd k.
// All three live cases collapse to
//   K_fu = sqrt(variance) C_k n rho^k,   rho = t / n  (|rho| <= 1),
//   C_0 = 1/sqrt(2 pi), C_1 = 1/2, C_k = (-1)^((k-2)/2) (k-3)!! / (sqrt(k!) sqrt(2 pi)) (k even >= 2).
// Odd k >= 3 give identically zero features and are refused (never silently zero).
// Unlike the MLP erf windows there is no "+1" in the denominator, so K_fu is homogeneous.
// ---------------------------------------------------------------------------------------------
namespace {

inline double reluHermiteCk(unsigned int k)
{
  const double r2pi = 1.0 / sqrt(2.0 * M_PI);
  if(k == 0)
    return r2pi;
  if(k == 1)
    return 0.5;
  const unsigned int j = (k - 2) / 2; // (k-3)!! = (2j-1)!! = (2j)! / (2^j j!)
  const double logAbs = lgamma(2.0 * j + 1.0) - j * log(2.0) - lgamma(j + 1.0)
                        - 0.5 * lgamma((double)k + 1.0);
  return ((j % 2) ? -1.0 : 1.0) * exp(logAbs) * r2pi;
}

inline void reluHermiteCheckDegrees(const vector<unsigned int>& ks)
{
  for(size_t m = 0; m < ks.size(); m++)
    if(ks[m] > 1 && (ks[m] % 2) == 1)
      throw ndlexceptions::Error(
          "relu Hermite windows: window " + to_string(m) + " has odd degree " +
          to_string(ks[m]) + " >= 3, for which the ReLU feature vanishes identically; "
          "use degrees 0, 1 or even (HermiteDegreeFamily HERMITE_DEGREES_RELU).");
}

void reluHermiteKfu(CMatrix& Kfu, double variance, const vector<double>& sigmaDiag,
                    const CMatrix& X, const CMatrix& V, const vector<unsigned int>& ks)
{
  const unsigned int N = X.getRows(), M = V.getRows(), d = X.getCols();
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(ks.size() == M);
  DIMENSIONMATCH(sigmaDiag.size() == d + 1);
  BOUNDCHECK(variance > 0.0);
  for(unsigned int j = 0; j <= d; j++)
    BOUNDCHECK(sigmaDiag[j] > 0.0);
  reluHermiteCheckDegrees(ks);
  const double sig = sqrt(variance);
  vector<double> ck(M), sq(d + 1);
  for(unsigned int m = 0; m < M; m++)
    ck[m] = reluHermiteCk(ks[m]);
  for(unsigned int j = 0; j <= d; j++)
    sq[j] = sqrt(sigmaDiag[j]);
  Kfu.resize(N, M);
  for(unsigned int n = 0; n < N; n++)
  {
    double n2 = sigmaDiag[d];
    for(unsigned int j = 0; j < d; j++)
    {
      const double xj = sq[j] * X.getVal(n, j);
      n2 += xj * xj;
    }
    const double nrm = sqrt(n2);
    for(unsigned int m = 0; m < M; m++)
    {
      double t = V.getVal(m, d) * sq[d];
      for(unsigned int j = 0; j < d; j++)
        t += V.getVal(m, j) * sq[j] * X.getVal(n, j);
      Kfu.setVal(sig * ck[m] * nrm * pow(t / nrm, (int)ks[m]), n, m);
    }
  }
}

// <gKfu, dK_fu/d(.)> for K = e n rho^k, e = sqrt(variance) C_k:
//   dK = e [ (1-k) rho^k dn + k rho^(k-1) dt ]  (k = 0: second term absent)
//   dn/dSigma_j = xe_j^2 / (2 n),  dt/dSigma_j = v_j xe_j / (2 sq_j)      (xe_d = 1, bias)
//   dn/dx_j     = Sigma_j x_j / n, dt/dx_j     = v_j sq_j
void reluHermiteGrads(vector<double>& gSig, double& gVar, CMatrix* gX, double variance,
                      const vector<double>& sigmaDiag, const CMatrix& X, const CMatrix& V,
                      const vector<unsigned int>& ks, const CMatrix& gKfu)
{
  const unsigned int N = X.getRows(), M = V.getRows(), d = X.getCols();
  DIMENSIONMATCH(V.getCols() == d + 1);
  DIMENSIONMATCH(ks.size() == M);
  DIMENSIONMATCH(sigmaDiag.size() == d + 1);
  DIMENSIONMATCH(gKfu.getRows() == N && gKfu.getCols() == M);
  BOUNDCHECK(variance > 0.0);
  for(unsigned int j = 0; j <= d; j++)
    BOUNDCHECK(sigmaDiag[j] > 0.0);
  reluHermiteCheckDegrees(ks);
  gSig.assign(d + 1, 0.0);
  gVar = 0.0;
  if(gX)
  {
    gX->resize(N, d);
    gX->zeros();
  }
  const double sig = sqrt(variance);
  vector<double> ck(M), sq(d + 1), xe(d + 1);
  for(unsigned int m = 0; m < M; m++)
    ck[m] = reluHermiteCk(ks[m]);
  for(unsigned int j = 0; j <= d; j++)
    sq[j] = sqrt(sigmaDiag[j]);
  for(unsigned int n = 0; n < N; n++)
  {
    for(unsigned int j = 0; j < d; j++)
      xe[j] = X.getVal(n, j);
    xe[d] = 1.0;
    double n2 = 0.0;
    for(unsigned int j = 0; j <= d; j++)
      n2 += sigmaDiag[j] * xe[j] * xe[j];
    const double nrm = sqrt(n2);
    for(unsigned int m = 0; m < M; m++)
    {
      const double w = gKfu.getVal(n, m);
      if(w == 0.0)
        continue;
      double t = 0.0;
      for(unsigned int j = 0; j <= d; j++)
        t += V.getVal(m, j) * sq[j] * xe[j];
      const unsigned int k = ks[m];
      const double rho = t / nrm;
      const double e = w * sig * ck[m];
      const double rk = pow(rho, (int)k);
      gVar += e * nrm * rk / (2.0 * variance);
      const double cn = e * (1.0 - (double)k) * rk;                       // multiplies dn
      const double ct = (k > 0) ? e * (double)k * pow(rho, (int)k - 1) : 0.0; // multiplies dt
      for(unsigned int j = 0; j <= d; j++)
      {
        gSig[j] += cn * xe[j] * xe[j] / (2.0 * nrm) + ct * V.getVal(m, j) * xe[j] / (2.0 * sq[j]);
        if(gX && j < d)
          gX->addVal(cn * sigmaDiag[j] * xe[j] / nrm + ct * V.getVal(m, j) * sq[j], n, j);
      }
    }
  }
}

} // namespace

void CReluKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                      const vector<unsigned int>& ks) const
{
  DIMENSIONMATCH(X.getCols() == getInputDim());
  reluHermiteKfu(Kfu, variance, reluSigmaDiag(getInputDim(), weightVariance, biasVariance, 0),
                 X, V, ks);
}
void CReluKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                    const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> gSig;
  double gVar = 0.0;
  reluHermiteGrads(gSig, gVar, 0, variance, reluSigmaDiag(d, weightVariance, biasVariance, 0),
                   X, V, ks, gKfu);
  reluRidgeParamRow(g, gSig, gVar, d, weightVariance, 0);
}
void CReluKern::wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                               const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> gSig;
  double gVar = 0.0;
  reluHermiteGrads(gSig, gVar, &gX, variance, reluSigmaDiag(d, weightVariance, biasVariance, 0),
                   X, V, ks, gKfu);
}

void CReluardKern::wsHermiteCrossCompute(CMatrix& Kfu, const CMatrix& X, const CMatrix& V,
                                         const vector<unsigned int>& ks) const
{
  DIMENSIONMATCH(X.getCols() == getInputDim());
  reluHermiteKfu(Kfu, variance,
                 reluSigmaDiag(getInputDim(), weightVariance, biasVariance, &scales), X, V, ks);
}
void CReluardKern::wsHermiteGradParams(CMatrix& g, const CMatrix& X, const CMatrix& V,
                                       const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d && g.getCols() == getNumParams());
  vector<double> gSig;
  double gVar = 0.0;
  reluHermiteGrads(gSig, gVar, 0, variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales),
                   X, V, ks, gKfu);
  reluRidgeParamRow(g, gSig, gVar, d, weightVariance, &scales);
}
void CReluardKern::wsHermiteGradX(CMatrix& gX, const CMatrix& X, const CMatrix& V,
                                  const vector<unsigned int>& ks, const CMatrix& gKfu) const
{
  const unsigned int d = getInputDim();
  DIMENSIONMATCH(X.getCols() == d);
  vector<double> gSig;
  double gVar = 0.0;
  reluHermiteGrads(gSig, gVar, &gX, variance, reluSigmaDiag(d, weightVariance, biasVariance, &scales),
                   X, V, ks, gKfu);
}
