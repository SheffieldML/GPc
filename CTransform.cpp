#include "CTransform.h"
#include "ndlassert.h"
#include <iomanip>
#include <sstream>

namespace {

void addTransformAttach(CParamLeaf& leaf, const CTransform* trans, unsigned int local)
{
  if(trans == 0)
    return;
  for(size_t i = 0; i < leaf.transforms.size(); i++)
  {
    const CTransform* existing = leaf.transforms[i].transform;
    if(existing != 0 && existing->getType() == trans->getType())
    {
      leaf.transforms[i].localIndices.push_back(local);
      return;
    }
  }
  CParamLeaf::TransformAttach attach;
  attach.transform = trans;
  attach.localIndices.push_back(local);
  leaf.transforms.push_back(attach);
}

} // namespace

bool CTransformable::paramLeavesCoverBlock() const
{
  if(paramLeaves.empty())
    return false;
  unsigned int covered = 0;
  for(size_t i = 0; i < paramLeaves.size(); i++)
    covered += paramLeaves[i].span();
  return covered == getNumParams();
}

void CTransformable::syncParamLeavesFromIndexLists()
{
  const unsigned int n = getNumParams();
  for(size_t li = 0; li < paramLeaves.size(); li++)
  {
    CParamLeaf& leaf = paramLeaves[li];
    unsigned int span = 1;
    if(!leaf.shape.empty())
    {
      span = 1;
      for(size_t s = 0; s < leaf.shape.size(); s++)
        span *= leaf.shape[s];
    }
    leaf.size = span;
    leaf.transforms.clear();
    leaf.priors.clear();
    leaf.fixed.assign(leaf.size, 0);
    SANITYCHECK(leaf.offset + leaf.size <= n);
    for(unsigned int local = 0; local < leaf.size; local++)
    {
      const unsigned int global = leaf.offset + local;
      if(isParamFixed(global))
        leaf.fixed[local] = 1;
      for(size_t ti = 0; ti < transArray.transIndex.size(); ti++)
      {
        if(transArray.transIndex[ti] == global)
          addTransformAttach(leaf, transArray.transforms[ti], local);
      }
    }
  }
}

void CTransformable::setParamFixed(unsigned int index, bool val)
{
  BOUNDCHECK(index < getNumParams());
  if(paramFixed.size() != getNumParams())
    paramFixed.assign(getNumParams(), 0);
  paramFixed[index] = val ? 1 : 0;
  if(paramLeavesCoverBlock())
    syncParamLeavesFromIndexLists();
}

bool CTransformable::isParamFixed(unsigned int index) const
{
  if(index >= paramFixed.size())
    return false;
  return paramFixed[index] != 0;
}

namespace {

void splitDotPath(const string& path, vector<string>& parts)
{
  parts.clear();
  size_t start = 0;
  while(start <= path.size())
  {
    size_t dot = path.find('.', start);
    if(dot == string::npos)
    {
      parts.push_back(path.substr(start));
      break;
    }
    parts.push_back(path.substr(start, dot - start));
    start = dot + 1;
  }
}

CParamNode& ensureChild(CParamNode& node, const string& name)
{
  for(size_t i = 0; i < node.children.size(); i++)
  {
    if(node.children[i].name == name)
      return node.children[i];
  }
  CParamNode child;
  child.name = name;
  node.children.push_back(child);
  return node.children.back();
}

void insertLeafPath(CParamNode& node, const vector<string>& parts, unsigned int part,
                    unsigned int leafIndex)
{
  if(parts.empty())
    return;
  if(part + 1 >= parts.size())
  {
    node.leafIndices.push_back(leafIndex);
    return;
  }
  insertLeafPath(ensureChild(node, parts[part]), parts, part + 1, leafIndex);
}

} // namespace

void CTransformable::rebuildParamTree(const string& rootName)
{
  paramRoot = CParamNode();
  paramRoot.name = rootName;
  for(unsigned int i = 0; i < paramLeaves.size(); i++)
  {
    vector<string> parts;
    splitDotPath(paramLeaves[i].name, parts);
    if(parts.size() <= 1)
      paramRoot.leafIndices.push_back(i);
    else
      insertLeafPath(paramRoot, parts, 0, i);
  }
}

bool CTransformable::findParamLeaf(unsigned int globalIndex, unsigned int& leafIndex,
                                  unsigned int& local) const
{
  for(unsigned int i = 0; i < paramLeaves.size(); i++)
  {
    const CParamLeaf& leaf = paramLeaves[i];
    if(globalIndex >= leaf.offset && globalIndex < leaf.offset + leaf.size)
    {
      leafIndex = i;
      local = globalIndex - leaf.offset;
      return true;
    }
  }
  return false;
}

void CTransformable::setParamTreeTie(unsigned int memberIndex, unsigned int ownerIndex)
{
  BOUNDCHECK(memberIndex < getNumParams());
  BOUNDCHECK(ownerIndex < getNumParams());
  if(memberIndex == ownerIndex)
    return;
  if(paramTieOwner.size() != getNumParams())
    paramTieOwner.assign(getNumParams(), -1);
  // Follow existing owner chain; refuse cycles.
  int walk = static_cast<int>(ownerIndex);
  while(walk >= 0 && walk < static_cast<int>(paramTieOwner.size()) && paramTieOwner[walk] >= 0)
  {
    if(paramTieOwner[walk] == static_cast<int>(memberIndex))
      throw ndlexceptions::Error("param tree ties form a cycle");
    walk = paramTieOwner[walk];
  }
  paramTieOwner[memberIndex] = static_cast<int>(ownerIndex);
}

void CTransformable::clearParamTreeTies()
{
  paramTieOwner.clear();
}

bool CTransformable::isParamTreeFollower(unsigned int index) const
{
  return paramTreeOwner(index) >= 0;
}

int CTransformable::paramTreeOwner(unsigned int index) const
{
  if(index >= paramTieOwner.size())
    return -1;
  return paramTieOwner[index];
}

void CTransformable::flattenParamTree(CMatrix& out) const
{
  vector<double> packed;
  packed.reserve(getNumParams());
  for(size_t li = 0; li < paramLeaves.size(); li++)
  {
    const CParamLeaf& leaf = paramLeaves[li];
    for(unsigned int local = 0; local < leaf.size; local++)
    {
      const unsigned int g = leaf.offset + local;
      if(isParamFixed(g) || isParamTreeFollower(g))
        continue;
      packed.push_back(getTransParam(g));
    }
  }
  out.resize(1, static_cast<unsigned int>(packed.size()));
  for(unsigned int i = 0; i < packed.size(); i++)
    out.setVal(packed[i], i);
}

void CTransformable::unflattenParamTree(const CMatrix& opt)
{
  unsigned int k = 0;
  for(size_t li = 0; li < paramLeaves.size(); li++)
  {
    const CParamLeaf& leaf = paramLeaves[li];
    for(unsigned int local = 0; local < leaf.size; local++)
    {
      const unsigned int g = leaf.offset + local;
      if(isParamFixed(g) || isParamTreeFollower(g))
        continue;
      if(k >= opt.getCols())
        throw ndlexceptions::Error("unflattenParamTree: optimiser vector is too short");
      setTransParam(opt.getVal(k), g);
      k++;
    }
  }
  if(k != opt.getCols())
    throw ndlexceptions::Error("unflattenParamTree: optimiser vector is too long");
  for(unsigned int i = 0; i < getNumParams(); i++)
  {
    const int owner = paramTreeOwner(i);
    if(owner >= 0)
      setTransParam(getTransParam(static_cast<unsigned int>(owner)), i);
  }
}

const double CTransform::eps = 1e-16;
CTransform* CTransform::defaultPositive()
{
  return new CExpTransform();
}
CTransform* CTransform::defaultZeroOne()
{
  return new CSigmoidTransform();
}
CTransform* CTransform::getNewTransformPointer(const string transformType)
{
  if(transformType=="negLogLogit")
    return new CNegLogLogitTransform();
  else if(transformType=="sigmoid")
    return new CSigmoidTransform();
  else if(transformType=="exp")
    return new CExpTransform();
  else if(transformType=="linear")
    return new CLinearTransform();
  else if(transformType.compare(0, 8, "bounded:") == 0)
  {
    string body = transformType.substr(8);
    size_t comma = body.find(',');
    if(comma == string::npos)
      throw ndlexceptions::Error("Invalid bounded transform spec: " + transformType);
    double lo = atof(body.substr(0, comma).c_str());
    double hi = atof(body.substr(comma + 1).c_str());
    return new CBoundedTransform(lo, hi);
  }
  else
    throw ndlexceptions::Error("Transform type " + transformType + " is currently unknown.");
}
CExpTransform::CExpTransform()
{
  transform = true;
  setType("exp");
}
  
double CExpTransform::atox(double a) const
{
  double x=0;
  if(a<-limVal)
    x = exp(-limVal);
  else if(a<limVal)
    x=exp(a);
  else
    x = exp(limVal);
  SANITYCHECK(!isnan(x));
  return x;
}
double CExpTransform::xtoa(double x) const
{
  SANITYCHECK(x>0);
  double a=log(x);
  SANITYCHECK(!isnan(a));
  return a;
}
double CExpTransform::gradfact(double x) const
{
  return x;
}
// x = exp(a): log|dx/da| = a = log x, derivative 1.
double CExpTransform::logJacobian(double x) const
{
  SANITYCHECK(x>0);
  return log(x);
}
double CExpTransform::gradLogJacobian(double x) const
{
  return 1.0;
}

CReciprocalExpTransform::CReciprocalExpTransform()
{
  setType("reciprocalexp");
}
double CReciprocalExpTransform::atox(double a) const
{
  double x=0;
  if(a<-limVal)
    x = exp(limVal);
  else if(a<limVal)
    x = exp(-a);
  else
    x = exp(-limVal);
  SANITYCHECK(!isnan(x));
  return x;
}
double CReciprocalExpTransform::xtoa(double x) const
{
  SANITYCHECK(x>0);
  double a=-log(x);
  SANITYCHECK(!isnan(a));
  return a;
}
// dx/da = -x, so the magnitude is x.
double CReciprocalExpTransform::gradfact(double x) const
{
  return -x;
}
// log|dx/da| = log x = -a, derivative -1.
double CReciprocalExpTransform::logJacobian(double x) const
{
  SANITYCHECK(x>0);
  return log(x);
}
double CReciprocalExpTransform::gradLogJacobian(double x) const
{
  return -1.0;
}

CNegLogLogitTransform::CNegLogLogitTransform()
{
  transform = 1;
  setType("negLogLogit");
}
  
double CNegLogLogitTransform::atox(double a) const
{
  double x=0;
  if(a<-limVal)
    x = exp(-limVal);
  else if(a<limVal)
    x=log(1+exp(a));
  else
    x = a; // softplus(a) ≈ a once exp(a) overflows the stable branch
  SANITYCHECK(!isnan(x));
  return x;
}
double CNegLogLogitTransform::xtoa(double x) const
{
  double a=x;
  SANITYCHECK(a>-limVal);
  if(a<limVal)
    a=log(exp(x)-1);
  SANITYCHECK(!isnan(a));
  return a;
}
double CNegLogLogitTransform::gradfact(double x) const
{
  double g;
  if(x<limVal)
    g=(exp(x)-1)/exp(x);
  else
    g=1.0;
  return g;
}

// x = log(1+exp(a)): dx/da = 1-exp(-x), so log|dx/da| = log(-expm1(-x))
// and its derivative with respect to a is exp(-x).
double CNegLogLogitTransform::logJacobian(double x) const
{
  SANITYCHECK(x>0);
  return log(-expm1(-x));
}
double CNegLogLogitTransform::gradLogJacobian(double x) const
{
  return exp(-x);
}

CSigmoidTransform::CSigmoidTransform()
{
  transform = 1;
  setType("sigmoid");
}

double CSigmoidTransform::atox(double a) const
{
  if(a<-limVal)
    return ndlutil::EPS;
  if(a<limVal)
    return ndlutil::sigmoid(a);
  else
    return 1-ndlutil::EPS;
}
double CSigmoidTransform::xtoa(double x) const
{
  return ndlutil::invSigmoid(x);
}
double CSigmoidTransform::gradfact(double x) const
{
  return x*(1-x);
}
// x = sigmoid(a): log|dx/da| = log x + log(1-x), derivative 1-2x.
double CSigmoidTransform::logJacobian(double x) const
{
  SANITYCHECK(x>0 && x<1);
  return log(x) + log1p(-x);
}
double CSigmoidTransform::gradLogJacobian(double x) const
{
  return 1.0 - 2.0*x;
}

CBoundedTransform::CBoundedTransform(double lo, double hi)
  : lower(lo), upper(hi)
{
  if(!std::isfinite(lower) || !std::isfinite(upper) || !(lower < upper))
    throw ndlexceptions::Error("CBoundedTransform requires finite lower < upper");
  transform = true;
  std::ostringstream oss;
  oss << "bounded:" << std::setprecision(17) << lower << "," << upper;
  setType(oss.str());
}

double CBoundedTransform::atox(double a) const
{
  double s;
  if(a < -limVal)
    s = ndlutil::EPS;
  else if(a < limVal)
    s = ndlutil::sigmoid(a);
  else
    s = 1.0 - ndlutil::EPS;
  return lower + (upper - lower) * s;
}

double CBoundedTransform::xtoa(double x) const
{
  double s = (x - lower) / (upper - lower);
  SANITYCHECK(s > 0.0 && s < 1.0);
  return ndlutil::invSigmoid(s);
}

double CBoundedTransform::gradfact(double x) const
{
  double s = (x - lower) / (upper - lower);
  return (upper - lower) * s * (1.0 - s);
}

double CBoundedTransform::logJacobian(double x) const
{
  double s = (x - lower) / (upper - lower);
  SANITYCHECK(s > 0.0 && s < 1.0);
  return log(upper - lower) + log(s) + log1p(-s);
}

double CBoundedTransform::gradLogJacobian(double x) const
{
  double s = (x - lower) / (upper - lower);
  return 1.0 - 2.0 * s;
}

void CParamTransforms::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "numTransforms", getNumTransforms());
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    writeToStream(out, "type", getTransformType(i));
    writeToStream(out, "index", getTransformIndex(i));
  }
}
void CParamTransforms::readParamsFromStream(istream& in)
{
  clearTransforms();
  int numTrans = readIntFromStream(in, "numTransforms");
  for(int i=0; i<numTrans; i++)
  {
    string trtype = readStringFromStream(in, "type");
    int trIndex = readIntFromStream(in, "index");
    addTransform(CTransform::getNewTransformPointer(trtype), trIndex);
  }
}
void CParamTransforms::display(ostream& out) const
{
  out << "Parameter Transforms:" << endl;
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    out << "Transform type: " << getTransformType(i) << endl;
    out << "Transform index: " << getTransformIndex(i) << endl;
  }
}
bool CParamTransforms::equals(const CParamTransforms& transforms) const
{
  if(getNumTransforms()!=transforms.getNumTransforms())
    return false;
  for(unsigned int i=0; i<getNumTransforms(); i++)
  {
    if(getTransformType(i)!=transforms.getTransformType(i))
      return false;
    if(getTransformIndex(i)!=transforms.getTransformIndex(i))
      return false;
  }
  return true;
}

#ifdef _NDLMATLAB
mxArray* CParamTransforms::toMxArray() const
{
  size_t dims[1];
  // transforms field.
  const char *transFieldNames[] = {"index", "type"};
  dims[0]=getNumTransforms();
  mxArray* transformsArray = mxCreateStructArray(1, dims, 2, transFieldNames);
  CMatrix ind(1, 1);
  const char *compType[1];
  string trType;
  for(int i=0; i<getNumTransforms(); i++)
  {
    ind.setVals((double)(getTransformIndex(i)+1));
    mxSetField(transformsArray, i, "index", ind.toMxArray());
    trType = getTransformType(i);
    compType[0] = trType.c_str();
    mxSetField(transformsArray, i, "type", mxCreateCharMatrixFromStrings(1, compType));
  }
  return transformsArray;
}
void CParamTransforms::fromMxArray(const mxArray* transformArray)
{
  clearTransforms();
  int numTransforms = mxGetNumberOfElements(transformArray);
  string transformType;
  vector<int> transformIndex;
  int counter = 0;
  for(int i=0; i<numTransforms; i++)
  {
    transformType=mxArrayExtractStringField(transformArray, "type", i);
    transformIndex=mxArrayExtractVectorIntField(transformArray, "index", i);
    for(int j=0; j<transformIndex.size(); j++)
    {
      counter++;
      CTransform* trans = CTransform::getNewTransformPointer(transformType);
      addTransform(trans, transformIndex[j]-1);
    }
  }
}

#endif
