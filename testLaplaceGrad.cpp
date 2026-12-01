/* CIP-0044 Phase 1: the Laplace objective gradient must be correct.

   INLA-style hyperparameter integration (CInlaHyperparameters) forms the
   Hessian of -log p(theta | y) by differencing the model gradient, so the
   gradient of the Laplace objective with respect to every optimiser parameter
   (kernel and noise) has to match finite differences of the objective, for
   every likelihood the Laplace engine supports. testLikelihoodZoo only checks
   that these gradients are finite; this test checks that they are right.

   Also checks that the Hessian built by differencing gradients agrees with the
   Hessian built by differencing objective values.

   No .mat fixtures. */
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "CDist.h"

using namespace std;

namespace {

const unsigned int N = 12;

struct Problem
{
  string label;
  CMatrix X;
  CMatrix Y;
  Problem(const string& l) : label(l), X(N, 1), Y(N, 1)
  {
    for(unsigned int i = 0; i < N; i++)
      X.setVal(-1.5 + 3.0 * (double)i / (double)(N - 1), i, 0);
  }
};

// Central-difference gradient of the objective in the optimiser's space.
void fdGradient(CGp& model, CMatrix& fd)
{
  const unsigned int P = model.getOptNumParams();
  CMatrix a(1, P);
  model.getOptParams(a);
  const double h = 1e-5;
  for(unsigned int p = 0; p < P; p++)
  {
    CMatrix ap(a), am(a);
    ap.setVal(a.getVal(p) + h, p);
    am.setVal(a.getVal(p) - h, p);
    model.setOptParams(ap);
    const double fp = model.computeObjectiveVal();
    model.setOptParams(am);
    const double fm = model.computeObjectiveVal();
    fd.setVal((fp - fm) / (2.0 * h), p);
  }
  model.setOptParams(a);
}

// Hessian by differencing gradients (what CInlaHyperparameters will do) and by
// differencing objective values (the fallback). Both symmetrised.
void hessianFromGradients(CGp& model, CMatrix& H, double h)
{
  const unsigned int P = model.getOptNumParams();
  CMatrix a(1, P);
  model.getOptParams(a);
  for(unsigned int j = 0; j < P; j++)
  {
    CMatrix ap(a), am(a), gp(1, P), gm(1, P);
    ap.setVal(a.getVal(j) + h, j);
    am.setVal(a.getVal(j) - h, j);
    gp.zeros(); gm.zeros();
    model.setOptParams(ap);
    model.computeObjectiveGradParams(gp);
    model.setOptParams(am);
    model.computeObjectiveGradParams(gm);
    for(unsigned int i = 0; i < P; i++)
      H.setVal((gp.getVal(i) - gm.getVal(i)) / (2.0 * h), i, j);
  }
  model.setOptParams(a);
  for(unsigned int i = 0; i < P; i++)
    for(unsigned int j = i + 1; j < P; j++)
    {
      const double s = 0.5 * (H.getVal(i, j) + H.getVal(j, i));
      H.setVal(s, i, j);
      H.setVal(s, j, i);
    }
}

void hessianFromValues(CGp& model, CMatrix& H, double h)
{
  const unsigned int P = model.getOptNumParams();
  CMatrix a(1, P);
  model.getOptParams(a);
  const double f0 = model.computeObjectiveVal();
  for(unsigned int i = 0; i < P; i++)
    for(unsigned int j = i; j < P; j++)
    {
      double v;
      if(i == j)
      {
        CMatrix ap(a), am(a);
        ap.setVal(a.getVal(i) + h, i);
        am.setVal(a.getVal(i) - h, i);
        model.setOptParams(ap);
        const double fp = model.computeObjectiveVal();
        model.setOptParams(am);
        const double fm = model.computeObjectiveVal();
        v = (fp - 2.0 * f0 + fm) / (h * h);
      }
      else
      {
        CMatrix pp(a), pm(a), mp(a), mm(a);
        pp.setVal(a.getVal(i) + h, i); pp.setVal(a.getVal(j) + h, j);
        pm.setVal(a.getVal(i) + h, i); pm.setVal(a.getVal(j) - h, j);
        mp.setVal(a.getVal(i) - h, i); mp.setVal(a.getVal(j) + h, j);
        mm.setVal(a.getVal(i) - h, i); mm.setVal(a.getVal(j) - h, j);
        model.setOptParams(pp); const double fpp = model.computeObjectiveVal();
        model.setOptParams(pm); const double fpm = model.computeObjectiveVal();
        model.setOptParams(mp); const double fmp = model.computeObjectiveVal();
        model.setOptParams(mm); const double fmm = model.computeObjectiveVal();
        v = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
      }
      H.setVal(v, i, j);
      H.setVal(v, j, i);
    }
  model.setOptParams(a);
}

// Gamma priors on every kernel parameter, so the target is proper in kernel
// space and the prior gradient is exercised alongside the Laplace gradient.
std::unique_ptr<CKern> makeKern(const CMatrix& X)
{
  std::unique_ptr<CRbfKern> rbf(new CRbfKern(X));
  rbf->setVariance(1.0);
  rbf->setLengthScale(0.8);
  for(unsigned int j = 0; j < rbf->getNumParams(); j++)
  {
    CGammaDist* kp = new CGammaDist();
    kp->setParam(2.0, 0);
    kp->setParam(1.0, 1);
    rbf->addPrior(kp, j);
  }
  return std::unique_ptr<CKern>(rbf.release());
}

// Distance of each Laplace mode from its observation, as a guard for kinked likelihoods.
double minModeDistance(const CGp& model, const CMatrix& Y)
{
  const CMatrix& f = model.laplaceMode();
  double m = 1e300;
  for(unsigned int i = 0; i < N; i++)
    m = std::min(m, fabs(f.getVal(i, 0) - Y.getVal(i, 0)));
  return m;
}

int checkProblem(const Problem& pr, CNoise& noise, bool kinked = false)
{
  int fail = 0;
  std::unique_ptr<CKern> kern = makeKern(pr.X);
  CMatrix X(pr.X);
  CGp model(kern.get(), &noise, &X, CGp::FTC, 0, 0);
  model.setLaplaceInference(true);
  model.setVerbosity(0);

  const unsigned int P = model.getOptNumParams();
  CMatrix a(1, P);
  model.getOptParams(a);
  CMatrix g(1, P), fd(1, P);
  g.zeros(); fd.zeros();
  const double val = model.computeObjectiveGradParams(g);
  const double val0 = model.computeObjectiveVal();
  if(kinked)
  {
    const double d = minModeDistance(model, pr.Y);
    if(d < 1e-2)
    {
      cout << "FAIL " << pr.label << ": a mode lies " << d << " from a likelihood kink" << endl;
      return 1;
    }
  }
  if(!std::isfinite(val) || fabs(val - val0) > 1e-10 * (1.0 + fabs(val)))
  {
    cout << "FAIL " << pr.label << ": objective " << val << " vs " << val0 << endl;
    return 1;
  }
  fdGradient(model, fd);
  double worst = 0.0;
  for(unsigned int p = 0; p < P; p++)
  {
    const double err = fabs(g.getVal(p) - fd.getVal(p)) / (1.0 + fabs(fd.getVal(p)));
    worst = std::max(worst, err);
    if(err > 1e-4)
    {
      cout << "FAIL " << pr.label << ": param " << p << " analytic " << g.getVal(p)
           << " finite difference " << fd.getVal(p) << endl;
      fail++;
    }
  }
  cout << (fail ? "FAIL " : "PASS ") << pr.label << ": gradient vs finite differences, "
       << P << " params, worst relative error " << worst << endl;

  // Hessian: gradient differences against value differences.
  CMatrix Hg(P, P), Hv(P, P);
  hessianFromGradients(model, Hg, 1e-4);
  hessianFromValues(model, Hv, 1e-3);
  double hworst = 0.0;
  for(unsigned int i = 0; i < P; i++)
    for(unsigned int j = 0; j < P; j++)
      hworst = std::max(hworst, fabs(Hg.getVal(i, j) - Hv.getVal(i, j))
                                / (1.0 + fabs(Hv.getVal(i, j))));
  const bool hok = hworst < 5e-3;
  cout << (hok ? "PASS " : "FAIL ") << pr.label << ": Hessian (gradient vs value differences), worst relative difference "
       << hworst << endl;
  if(!hok) fail++;
  model.setOptParams(a);
  return fail;
}

} // namespace

int main()
{
  int fail = 0;
  {
    Problem pr("StudentT");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(0.3 * pr.X.getVal(i, 0) + 0.2 * ((i % 3) - 1.0), i, 0);
    CStudentTNoise noise(&pr.Y);
    noise.setVariance(0.25);
    noise.setDegFree(6.0);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("Poisson");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal((double)((i * 3 + 1) % 5), i, 0);
    CPoissonNoise noise(&pr.Y);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("Probit");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(((i * 5 + 2) % 7) < 3 ? -1.0 : 1.0, i, 0);
    CProbitNoise noise(&pr.Y);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("Exponential");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(0.5 + 0.3 * (double)((i * 2) % 5), i, 0);
    CExponentialNoise noise(&pr.Y);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("Gamma");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(0.5 + 0.3 * (double)((i * 2) % 5), i, 0);
    CGammaNoise noise(&pr.Y);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("SkewGaussian");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(0.3 * pr.X.getVal(i, 0) + 0.2 * ((i % 3) - 1.0), i, 0);
    CSkewGaussianNoise noise(&pr.Y);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("Binomial");
    const unsigned int trials = 6;
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal((double)((i * 5 + 1) % (trials + 1)), i, 0);
    CBinomialNoise noise(&pr.Y, trials);
    fail += checkProblem(pr, noise);
  }
  {
    Problem pr("SkewExponential");
    for(unsigned int i = 0; i < N; i++)
      pr.Y.setVal(0.3 * pr.X.getVal(i, 0) + 0.2 * ((i % 3) - 1.0), i, 0);
    CSkewExponentialNoise noise(&pr.Y);
    // The likelihood has a kink at f = y. When the mode sits on a kink the Laplace
    // objective is not smooth in theta and no gradient can match differences. A small
    // rate keeps the prior pull above the kink slope, so every mode stays off a kink
    // and this checks the gradient where it is defined.
    noise.setRate(0.1);
    noise.setAlpha(0.7);
    fail += checkProblem(pr, noise, true);
  }
  if(fail)
  {
    cout << "testLaplaceGrad: " << fail << " failure(s)." << endl;
    return 1;
  }
  cout << "All Laplace gradient and Hessian checks passed." << endl;
  return 0;
}
