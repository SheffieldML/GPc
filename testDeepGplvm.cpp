/* CIP-0065: CDeepGplvm ELBO and checkGradients. */
#include <iostream>
#include <sstream>
#include <cmath>
#include <vector>
#include "CDeepGplvm.h"
#include "ndlutil.h"
#include "ndlexceptions.h"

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

int testCtorErrors()
{
  CMatrix Y0(N, D0);
  CMatrix Y1(N, D1);
  fillViewY(Y0, 0, 1, 1.0);
  fillViewY(Y1, 0, 2, 1.2);
  vector<CMatrix> oneView;
  oneView.push_back(Y0);
  CRbfKern* k0 = new CRbfKern(Q_LEAF);
  k0->setInitParam();
  vector<CKern*> ksOne;
  ksOne.push_back(k0);
  try
  {
    CDeepGplvm bad(oneView, ksOne, k0, Q_LEAF, Q_PARENT, M_LEAF, M_PARENT, 0);
    cout << "FAILURE: expected throw for V=1" << endl;
    delete k0;
    return 1;
  }
  catch(ndlexceptions::Error&)
  {
    delete k0;
  }

  vector<CMatrix> Ys;
  Ys.push_back(Y0);
  Ys.push_back(Y1);
  CRbfKern* kA = new CRbfKern(Q_LEAF);
  kA->setInitParam();
  CRbfKern* kB = new CRbfKern(Q_LEAF);
  kB->setInitParam();
  vector<CKern*> ks;
  ks.push_back(kA);
  ks.push_back(kB);
  try
  {
    CDeepGplvm bad(Ys, ks, 0, Q_LEAF, Q_PARENT, M_LEAF, M_PARENT, 0);
    cout << "FAILURE: expected throw for null parent kern" << endl;
    delete kA;
    delete kB;
    return 1;
  }
  catch(ndlexceptions::Error&)
  {
  }

  CRbfKern* kWrong = new CRbfKern(Q_LEAF); // input dim != qParent
  kWrong->setInitParam();
  try
  {
    CDeepGplvm bad(Ys, ks, kWrong, Q_LEAF, Q_PARENT, M_LEAF, M_PARENT, 0);
    cout << "FAILURE: expected throw for parent dim mismatch" << endl;
    delete kA;
    delete kB;
    delete kWrong;
    return 1;
  }
  catch(ndlexceptions::Error&)
  {
    delete kWrong;
  }

  CRbfKern* kP = new CRbfKern(Q_PARENT);
  kP->setInitParam();
  try
  {
    CDeepGplvm bad(Ys, ks, kP, 0, Q_PARENT, M_LEAF, M_PARENT, 0);
    cout << "FAILURE: expected throw for qLeaf=0" << endl;
    delete kA;
    delete kB;
    delete kP;
    return 1;
  }
  catch(ndlexceptions::Error&)
  {
    delete kA;
    delete kB;
    delete kP;
  }

  cout << "OK: ctor error paths" << endl;
  return 0;
}

int testOptimiseDisplayStream()
{
  CDeepGplvm* model = makeToy(2); // verbosity > 1 for staged messages
  model->setDefaultTextProgress(false);
  model->getLeaf()->setDefaultTextProgress(false);
  model->getParent()->setDefaultTextProgress(false);
  model->optimise(3);
  // verbosity > 2 triggers checkGradients inside optimise when nParams < 120.
  model->setVerbosity(3);
  model->optimise(1);
  model->setVerbosity(2);
  model->optimiseStaged(2, 2, 2); // hits joint branch + verbosity prints

  ostringstream oss;
  model->display(oss);
  if(oss.str().find("Deep GP-LVM") == string::npos)
  {
    cout << "FAILURE: display missing header" << endl;
    delete model;
    return 1;
  }

  CMatrix p0(1, model->getOptNumParams());
  model->getOptParams(p0);
  ostringstream out;
  model->writeParamsToStream(out);
  istringstream in(out.str());
  CDeepGplvm* model2 = makeToy(0);
  model2->readParamsFromStream(in);
  CMatrix p1(1, model2->getOptNumParams());
  model2->getOptParams(p1);
  double maxDiff = 0.0;
  for(unsigned int i = 0; i < p0.getCols(); i++)
  {
    const double d = fabs(p0.getVal(i) - p1.getVal(i));
    if(d > maxDiff)
      maxDiff = d;
  }
  if(maxDiff > 1e-10)
  {
    cout << "FAILURE: stream round-trip maxDiff=" << maxDiff << endl;
    delete model;
    delete model2;
    return 1;
  }

  // Stream format errors.
  {
    istringstream bad("baseType=mrd\n");
    try
    {
      model2->readParamsFromStream(bad);
      cout << "FAILURE: expected bad baseType throw" << endl;
      delete model;
      delete model2;
      return 1;
    }
    catch(ndlexceptions::StreamFormatError&)
    {
    }
  }
  {
    ostringstream good;
    model->writeParamsToStream(good);
    string s = good.str();
    size_t pos = s.find("type=deepgplvm");
    if(pos == string::npos)
    {
      cout << "FAILURE: stream missing type=deepgplvm" << endl;
      delete model;
      delete model2;
      return 1;
    }
    s.replace(pos, string("type=deepgplvm").size(), "type=mrd");
    istringstream bad(s);
    try
    {
      model2->readParamsFromStream(bad);
      cout << "FAILURE: expected bad type throw" << endl;
      delete model;
      delete model2;
      return 1;
    }
    catch(ndlexceptions::StreamFormatError&)
    {
    }
  }
  {
    ostringstream good;
    model->writeParamsToStream(good);
    string s = good.str();
    size_t pos = s.find("qLeaf=");
    if(pos == string::npos)
    {
      cout << "FAILURE: stream missing qLeaf" << endl;
      delete model;
      delete model2;
      return 1;
    }
    // Force qLeaf mismatch against the constructed model2 widths.
    s.replace(pos, string("qLeaf=2").size(), "qLeaf=9");
    istringstream bad(s);
    try
    {
      model2->readParamsFromStream(bad);
      cout << "FAILURE: expected qLeaf mismatch throw" << endl;
      delete model;
      delete model2;
      return 1;
    }
    catch(ndlexceptions::StreamFormatError&)
    {
    }
  }

  delete model;
  delete model2;
  cout << "OK: optimise / display / stream" << endl;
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
  fails += testCtorErrors();
  fails += testOptimiseDisplayStream();
  if(fails == 0)
    cout << "All DeepGplvm tests passed." << endl;
  else
    cout << fails << " DeepGplvm test(s) failed." << endl;
  return fails == 0 ? 0 : 1;
}
