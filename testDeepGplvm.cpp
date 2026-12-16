/* CIP-0065: CDeepGplvm ELBO and checkGradients. */
#include <iostream>
#include <cmath>
#include <vector>
#include "CDeepGplvm.h"
#include "ndlutil.h"

using namespace std;

namespace {
const unsigned int N = 8;
const unsigned int Q_LEAF = 2;
const unsigned int Q_PARENT = 1;
const unsigned int M_LEAF = 3;
const unsigned int M_PARENT = 3;
const unsigned int D0 = 2;
const unsigned int D1 = 2;

void fillViewY(CMatrix& Y, unsigned int sharedQ, unsigned int privateQ, double scale)
{
  for(unsigned int n = 0; n < Y.getRows(); n++)
  {
    const double xs = 0.4 * sin(0.7 * n + sharedQ);
    const double xp = 0.3 * cos(0.5 * n + privateQ);
    for(unsigned int d = 0; d < Y.getCols(); d++)
      Y.setVal(scale * (xs + 0.5 * xp + 0.05 * d), n, d);
  }
}

CDeepGplvm* makeToy(int verbosity = 0)
{
  CMatrix Y0(N, D0);
  CMatrix Y1(N, D1);
  fillViewY(Y0, 0, 1, 1.0);
  fillViewY(Y1, 0, 2, 1.2);
  vector<CMatrix> Ys;
  Ys.push_back(Y0);
  Ys.push_back(Y1);

  // Isotropic RBF for FD stability (same rationale as testMrd).
  CRbfKern* k0 = new CRbfKern(Q_LEAF);
  k0->setInitParam();
  CRbfKern* k1 = new CRbfKern(Q_LEAF);
  k1->setInitParam();
  CRbfKern* kP = new CRbfKern(Q_PARENT);
  kP->setInitParam();
  vector<CKern*> ks;
  ks.push_back(k0);
  ks.push_back(k1);
  return new CDeepGplvm(Ys, ks, kP, Q_LEAF, Q_PARENT, M_LEAF, M_PARENT, verbosity);
}

int testElboFinite()
{
  CDeepGplvm* model = makeToy();
  const double L = model->logLikelihood();
  delete model;
  if(std::isnan(L) || std::isinf(L))
  {
    cout << "FAILURE: DeepGplvm ELBO not finite: " << L << endl;
    return 1;
  }
  cout << "OK: DeepGplvm ELBO finite (" << L << ")" << endl;
  return 0;
}

int testGradYHook()
{
  CMatrix Y(N, D0);
  fillViewY(Y, 0, 1, 1.0);
  CRbfKern* k = new CRbfKern(Q_LEAF);
  k->setInitParam();
  CBayesGplvm model(k, Y, Q_LEAF, M_LEAF, 0);
  model.setOwnKern(true);

  CMatrix gY(N, D0);
  model.computeVarDtcGradY(gY);

  const double change = ndlutil::GRADCHANGE;
  double maxAbs = 0.0;
  double maxRel = 0.0;
  CMatrix Yfd(Y);
  for(unsigned int n = 0; n < N; n++)
    for(unsigned int d = 0; d < D0; d++)
    {
      const double orig = Yfd.getVal(n, d);
      Yfd.setVal(orig + change, n, d);
      model.setObservations(Yfd);
      const double plus = model.varDtcBound();
      Yfd.setVal(orig - change, n, d);
      model.setObservations(Yfd);
      const double minus = model.varDtcBound();
      Yfd.setVal(orig, n, d);
      model.setObservations(Yfd);
      const double numerical = 0.5 * (plus - minus) / change;
      const double a = gY.getVal(n, d);
      const double diff = fabs(a - numerical);
      if(diff > maxAbs)
        maxAbs = diff;
      const double rel = diff / (1.0 + fabs(a) + fabs(numerical));
      if(rel > maxRel)
        maxRel = rel;
    }
  if(maxAbs > 5e-3 && maxRel > 5e-3)
  {
    cout << "FAILURE: computeVarDtcGradY maxAbs=" << maxAbs
         << " maxRel=" << maxRel << endl;
    return 1;
  }
  cout << "OK: computeVarDtcGradY (maxAbs=" << maxAbs << " maxRel=" << maxRel << ")" << endl;
  return 0;
}

int testCheckGradients()
{
  CMatrix Y0(N, D0);
  CMatrix Y1(N, D1);
  fillViewY(Y0, 0, 1, 1.0);
  fillViewY(Y1, 0, 2, 1.2);
  vector<CMatrix> Ys;
  Ys.push_back(Y0);
  Ys.push_back(Y1);
  CRbfKern* k0 = new CRbfKern(Q_LEAF);
  k0->setInitParam();
  CRbfKern* k1 = new CRbfKern(Q_LEAF);
  k1->setInitParam();
  CRbfKern* kP = new CRbfKern(Q_PARENT);
  kP->setInitParam();
  vector<CKern*> ks;
  ks.push_back(k0);
  ks.push_back(k1);
  CDeepGplvm model2(Ys, ks, kP, Q_LEAF, Q_PARENT, M_LEAF, M_PARENT, 0);

  const unsigned int nParams = model2.getOptNumParams();
  CMatrix analytic(1, nParams);
  CMatrix params(1, nParams);
  model2.getOptParams(params);
  model2.computeObjectiveGradParams(analytic);
  const double change = ndlutil::GRADCHANGE;
  double maxAbsDiff = 0.0;
  double maxRelDiff = 0.0;
  for(unsigned int j = 0; j < nParams; j++)
  {
    const double orig = params.getVal(j);
    params.setVal(orig + change, j);
    model2.setOptParams(params);
    const double plus = model2.computeObjectiveVal();
    params.setVal(orig - change, j);
    model2.setOptParams(params);
    const double minus = model2.computeObjectiveVal();
    params.setVal(orig, j);
    model2.setOptParams(params);
    const double numerical = 0.5 * (plus - minus) / change;
    const double a = analytic.getVal(j);
    const double diff = fabs(a - numerical);
    if(diff > maxAbsDiff)
      maxAbsDiff = diff;
    const double scale = 1.0 + fabs(a) + fabs(numerical);
    const double rel = diff / scale;
    if(rel > maxRelDiff)
      maxRelDiff = rel;
  }
  if(maxAbsDiff > 5e-3 && maxRelDiff > 5e-3)
  {
    cout << "FAILURE: DeepGplvm checkGradients maxAbs=" << maxAbsDiff
         << " maxRel=" << maxRelDiff << endl;
    return 1;
  }
  cout << "OK: DeepGplvm checkGradients (maxAbs=" << maxAbsDiff
       << " maxRel=" << maxRelDiff << ")" << endl;
  return 0;
}

int testStagedSmoke()
{
  CDeepGplvm* model = makeToy(0);
  const double L0 = model->logLikelihood();
  model->optimiseStaged(5, 5, 0);
  const double L1 = model->logLikelihood();
  delete model;
  if(std::isnan(L1) || std::isinf(L1))
  {
    cout << "FAILURE: staged optimise non-finite ELBO" << endl;
    return 1;
  }
  cout << "OK: staged optimise ELBO " << L0 << " -> " << L1 << endl;
  return 0;
}

} // namespace

int main()
{
  int fails = 0;
  fails += testElboFinite();
  fails += testGradYHook();
  fails += testCheckGradients();
  fails += testStagedSmoke();
  if(fails == 0)
    cout << "All DeepGplvm tests passed." << endl;
  else
    cout << fails << " DeepGplvm test(s) failed." << endl;
  return fails == 0 ? 0 : 1;
}
