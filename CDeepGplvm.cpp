/* Collapsed deep GP-LVM — CIP-0065 / REQ-0028. */
#include "CDeepGplvm.h"
#include "ndlutil.h"

using namespace std;

CDeepGplvm::CDeepGplvm(const vector<CMatrix>& Ys,
                       const vector<CKern*>& leafKerns,
                       CKern* parentKern,
                       unsigned int qLeafIn,
                       unsigned int qParentIn,
                       unsigned int numInducingLeaf,
                       unsigned int numInducingParent,
                       int verbosity)
  : numData(0), qLeaf(qLeafIn), qParent(qParentIn), leaf(0), parent(0)
{
  setVerbosity(verbosity);
  if(Ys.size() < 2)
    throw ndlexceptions::Error("CDeepGplvm requires at least two leaf views.");
  if(parentKern == 0)
    throw ndlexceptions::Error("CDeepGplvm: null parent kernel.");
  if(parentKern->getInputDim() != qParent)
    throw ndlexceptions::Error("CDeepGplvm: parent kernel input dim must equal qParent.");
  if(qLeaf < 1 || qParent < 1)
    throw ndlexceptions::Error("CDeepGplvm: latent dims must be positive.");

  leaf = new CMrd(Ys, leafKerns, qLeaf, numInducingLeaf, verbosity);
  numData = leaf->getNumData();

  // Parent observes leaf μ (N x qLeaf). Seed with current leaf mean.
  CMatrix Yparent(leaf->getMu());
  parent = new CBayesGplvm(parentKern, Yparent, qParent, numInducingParent, verbosity);
  parent->setOwnKern(true);
  initParentFromLeaf();
}

CDeepGplvm::~CDeepGplvm()
{
  delete parent;
  delete leaf;
}

void CDeepGplvm::syncParentObservations() const
{
  parent->setObservations(leaf->getMu());
}

void CDeepGplvm::initParentFromLeaf()
{
  syncParentObservations();
  // Re-init parent latents from the leaf mean used as observations.
  parent->initXpca();
  parent->getS().setVals(0.5);
  parent->initZFromMu();
  parent->setKupToDate(false);
}

double CDeepGplvm::logLikelihood() const
{
  syncParentObservations();
  return leaf->logLikelihood() + parent->logLikelihood();
}

unsigned int CDeepGplvm::getOptNumParams() const
{
  return leaf->getOptNumParams() + parent->getOptNumParams();
}

void CDeepGplvm::getOptParams(CMatrix& param) const
{
  DIMENSIONMATCH(param.getRows() == 1 && param.getCols() == getOptNumParams());
  syncParentObservations();
  const unsigned int nLeaf = leaf->getOptNumParams();
  const unsigned int nParent = parent->getOptNumParams();
  CMatrix pLeaf(1, nLeaf);
  CMatrix pParent(1, nParent);
  leaf->getOptParams(pLeaf);
  parent->getOptParams(pParent);
  for(unsigned int i = 0; i < nLeaf; i++)
    param.setVal(pLeaf.getVal(i), i);
  for(unsigned int i = 0; i < nParent; i++)
    param.setVal(pParent.getVal(i), nLeaf + i);
}

void CDeepGplvm::setOptParams(const CMatrix& param)
{
  DIMENSIONMATCH(param.getRows() == 1 && param.getCols() == getOptNumParams());
  const unsigned int nLeaf = leaf->getOptNumParams();
  const unsigned int nParent = parent->getOptNumParams();
  CMatrix pLeaf(1, nLeaf);
  CMatrix pParent(1, nParent);
  for(unsigned int i = 0; i < nLeaf; i++)
    pLeaf.setVal(param.getVal(i), i);
  for(unsigned int i = 0; i < nParent; i++)
    pParent.setVal(param.getVal(nLeaf + i), i);
  leaf->setOptParams(pLeaf);
  syncParentObservations();
  parent->setOptParams(pParent);
}

double CDeepGplvm::logLikelihoodGradient(CMatrix& g) const
{
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == getOptNumParams());
  g.zeros();
  syncParentObservations();

  const unsigned int nLeaf = leaf->getOptNumParams();
  const unsigned int nParent = parent->getOptNumParams();
  CMatrix gLeaf(1, nLeaf);
  CMatrix gParent(1, nParent);
  leaf->logLikelihoodGradient(gLeaf);
  parent->logLikelihoodGradient(gParent);

  // Chain ∂ parent VarDTC / ∂Y into leaf μ grads.
  // Leaf packing: [kern+beta per view...][Z...][mu...][S...].
  CMatrix gY(numData, qLeaf);
  parent->computeVarDtcGradY(gY);

  const unsigned int nViews = leaf->getNumViews();
  unsigned int c = 0;
  for(unsigned int v = 0; v < nViews; v++)
    c += leaf->getView(v)->getKern()->getNumParams() + 1;
  const unsigned int zCount = leaf->getNumActive() * qLeaf;
  c += zCount; // skip Z
  // μ block: add gY (parent observes leaf μ as Y).
  for(unsigned int n = 0; n < numData; n++)
    for(unsigned int q = 0; q < qLeaf; q++)
      gLeaf.addVal(gY.getVal(n, q), c++);

  for(unsigned int i = 0; i < nLeaf; i++)
    g.setVal(gLeaf.getVal(i), i);
  for(unsigned int i = 0; i < nParent; i++)
    g.setVal(gParent.getVal(i), nLeaf + i);

  return logLikelihood();
}

void CDeepGplvm::optimise(unsigned int iters)
{
  if(getVerbosity() > 2 && getOptNumParams() < 120)
    checkGradients();
  setMaxIters(iters);
  runDefaultOptimiser();
}

void CDeepGplvm::optimiseStaged(unsigned int itersLeaf, unsigned int itersParent,
                                unsigned int itersJoint)
{
  if(itersLeaf > 0)
  {
    if(getVerbosity() > 1)
      cout << "CDeepGplvm staged: optimising leaf (" << itersLeaf << ")" << endl;
    leaf->optimise(itersLeaf);
  }
  initParentFromLeaf();
  if(itersParent > 0)
  {
    if(getVerbosity() > 1)
      cout << "CDeepGplvm staged: optimising parent (" << itersParent << ")" << endl;
    syncParentObservations();
    parent->optimise(itersParent);
  }
  if(itersJoint > 0)
  {
    if(getVerbosity() > 1)
      cout << "CDeepGplvm staged: joint (" << itersJoint << ")" << endl;
    optimise(itersJoint);
  }
}

void CDeepGplvm::display(ostream& os) const
{
  syncParentObservations();
  os << "Deep GP-LVM (collapsed):" << endl;
  os << "  N=" << numData << " qLeaf=" << qLeaf << " qParent=" << qParent << endl;
  os << "  ELBO=" << logLikelihood() << endl;
  os << "Leaf (MRD):" << endl;
  leaf->display(os);
  os << "Parent (Bayesian GP-LVM on leaf μ):" << endl;
  parent->display(os);
}

void CDeepGplvm::writeParamsToStream(ostream& os) const
{
  writeToStream(os, "baseType", "deepgplvm");
  writeToStream(os, "type", "deepgplvm");
  writeToStream(os, "version", DEEPGPLVMVERSION);
  writeToStream(os, "qLeaf", (int)qLeaf);
  writeToStream(os, "qParent", (int)qParent);
  // Full layer streams deferred; parameters go through getOptParams for now.
  CMatrix params(1, getOptNumParams());
  getOptParams(params);
  params.toStream(os);
}

void CDeepGplvm::readParamsFromStream(istream& is)
{
  string tbase = getBaseTypeStream(is);
  if(tbase != "deepgplvm")
    throw ndlexceptions::StreamFormatError("baseType", "Expected deepgplvm");
  string t = getTypeStream(is);
  if(t != "deepgplvm")
    throw ndlexceptions::StreamFormatError("type", "Expected deepgplvm");
  readStringFromStream(is, "version");
  const unsigned int qL = (unsigned int)readIntFromStream(is, "qLeaf");
  const unsigned int qP = (unsigned int)readIntFromStream(is, "qParent");
  if(qL != qLeaf || qP != qParent)
    throw ndlexceptions::StreamFormatError("qLeaf/qParent", "Dimension mismatch on read");
  CMatrix params(1, getOptNumParams());
  params.fromStream(is);
  setOptParams(params);
}
