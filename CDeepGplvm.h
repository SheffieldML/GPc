/* Collapsed deep GP-LVM — CIP-0065 / REQ-0028.
   Two latent layers: MRD leaf (V≥2) + Bayesian GP-LVM parent observing leaf μ. */
#ifndef CDEEPGPLVM_H
#define CDEEPGPLVM_H

#include <vector>
#include <string>
#include "CMrd.h"
#include "CBayesGplvm.h"

const string DEEPGPLVMVERSION = "0.1";

class CDeepGplvm : public CProbabilisticOptimisable, public CStreamInterface
{
public:
  // Takes ownership of leafKerns and parentKern (deleted with owned models).
  // Ys must share N; V >= 2. Parent maps qParent → qLeaf (observes leaf μ).
  CDeepGplvm(const std::vector<CMatrix>& Ys,
             const std::vector<CKern*>& leafKerns,
             CKern* parentKern,
             unsigned int qLeaf,
             unsigned int qParent,
             unsigned int numInducingLeaf,
             unsigned int numInducingParent,
             int verbosity = 2);
  virtual ~CDeepGplvm();

  double logLikelihood() const;
  double logLikelihoodGradient(CMatrix& g) const;

  unsigned int getOptNumParams() const;
  void getOptParams(CMatrix& param) const;
  void setOptParams(const CMatrix& param);

  void optimise(unsigned int iters = 100);
  // Matlab / PyDeepGP staged warm-start: leaf then parent, then joint.
  void optimiseStaged(unsigned int itersLeaf, unsigned int itersParent,
                      unsigned int itersJoint = 0);

  void display(ostream& os) const;

  void writeParamsToStream(ostream& os) const;
  void readParamsFromStream(istream& is);

  unsigned int getNumData() const { return numData; }
  unsigned int getNumViews() const { return leaf->getNumViews(); }
  unsigned int getLeafLatentDim() const { return qLeaf; }
  unsigned int getParentLatentDim() const { return qParent; }

  CMrd* getLeaf() { return leaf; }
  const CMrd* getLeaf() const { return leaf; }
  CBayesGplvm* getParent() { return parent; }
  const CBayesGplvm* getParent() const { return parent; }

  const CMatrix& getLeafMu() const { return leaf->getMu(); }
  const CMatrix& getParentMu() const { return parent->getMu(); }

private:
  void syncParentObservations() const;
  void initParentFromLeaf();

  unsigned int numData;
  unsigned int qLeaf;
  unsigned int qParent;
  CMrd* leaf;
  CBayesGplvm* parent;
};

#endif
