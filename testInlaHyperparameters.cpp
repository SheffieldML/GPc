/* CIP-0044 Phases 2 and 3: CInlaHyperparameters with the grid, CCD and importance designs.

   Checks against a reference that does not use the driver's design code: dense
   quadrature of p(u | y) in the unconstrained space, with the same per-point
   Laplace predictions (the construction GPy's check_inla_prototype.py uses).
   Also checks that weights are normalised, that the model state is restored,
   that failure paths throw, and that the mixture collapses to the MAP under a
   tight prior.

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
#include "CInlaHyperparameters.h"

using namespace std;

namespace {

const unsigned int N = 25;
const unsigned int NT = 15;

struct Fixture
{
  CMatrix X, Y, Xt;
  std::unique_ptr<CRbfKern> kern;
  CProbitNoise noise;
  std::unique_ptr<CGp> model;

  // priorShape/priorRate: Gamma prior on every kernel parameter (none if shape <= 0).
  Fixture(double priorShape, double priorRate, bool laplace = true, bool separable = false)
    : X(N, 1), Y(N, 1), Xt(NT, 1)
  {
    for(unsigned int i = 0; i < N; i++)
    {
      const double x = -2.0 + 4.0 * (double)i / (double)(N - 1);
      X.setVal(x, i, 0);
      if(separable)
        Y.setVal(x > 0.0 ? 1.0 : -1.0, i, 0); // perfectly separable: the likelihood never bounds the amplitude
      else
        Y.setVal(sin(2.0 * x) + 0.3 * x + 0.4 * (((i * 7) % 5) - 2.0) > 0.0 ? 1.0 : -1.0, i, 0);
    }
    for(unsigned int i = 0; i < NT; i++)
      Xt.setVal(-2.5 + 5.0 * (double)i / (double)(NT - 1), i, 0);
    kern.reset(new CRbfKern(X));
    kern->setVariance(1.5);
    kern->setLengthScale(1.0);
    if(priorShape > 0.0)
      for(unsigned int j = 0; j < kern->getNumParams(); j++)
      {
        CGammaDist* p = new CGammaDist();
        p->setParam(priorShape, 0);
        p->setParam(priorRate, 1);
        kern->addPrior(p, j);
      }
    noise.setTarget(&Y);
    model.reset(new CGp(kern.get(), &noise, &X, CGp::FTC, 0, 0));
    if(laplace)
      model->setLaplaceInference(true);
    model->setVerbosity(0);
  }
};


// ARD RBF problem with Gamma priors on every parameter. CRbfardKern has 2 + inDim parameters
// (overall inverse width, variance, one scale per input): 3 hyperparameters for one input and 4
// for two. The overall width and the scales are partly redundant, so the target is weakly
// identified along one direction, which is what the importance proposal's heavy tails are for.
struct FixtureArd
{
  CMatrix X, Y, Xt;
  std::unique_ptr<CRbfardKern> kern;
  CProbitNoise noise;
  std::unique_ptr<CGp> model;

  explicit FixtureArd(unsigned int inDim)
    : X(N, inDim), Y(N, 1), Xt(NT, inDim)
  {
    for(unsigned int i = 0; i < N; i++)
    {
      double score = 0.0;
      for(unsigned int q = 0; q < inDim; q++)
      {
        const double x = -2.0 + 4.0 * (double)((i * (2 * q + 3) + q) % N) / (double)(N - 1);
        X.setVal(x, i, q);
        score += (q == 0 ? 1.0 : 0.3) * sin(1.5 * x);
      }
      Y.setVal(score + 0.3 * (((i * 7) % 5) - 2.0) > 0.0 ? 1.0 : -1.0, i, 0);
    }
    for(unsigned int i = 0; i < NT; i++)
      for(unsigned int q = 0; q < inDim; q++)
        Xt.setVal(-2.0 + 4.0 * (double)((i * (q + 2)) % NT) / (double)(NT - 1), i, q);
    kern.reset(new CRbfardKern(X));
    for(unsigned int j = 0; j < kern->getNumParams(); j++)
    {
      CGammaDist* p = new CGammaDist();
      p->setParam(2.0, 0);
      p->setParam(1.0, 1);
      kern->addPrior(p, j);
    }
    noise.setTarget(&Y);
    model.reset(new CGp(kern.get(), &noise, &X, CGp::FTC, 0, 0));
    model->setLaplaceInference(true);
    model->setVerbosity(0);
  }
};

double maxAbsDiff(const CMatrix& a, const CMatrix& b)
{
  double m = 0.0;
  for(unsigned int i = 0; i < a.getRows(); i++)
    for(unsigned int j = 0; j < a.getCols(); j++)
      m = max(m, fabs(a.getVal(i, j) - b.getVal(i, j)));
  return m;
}

int check(bool ok, const string& label, const string& detail = "")
{
  cout << (ok ? "PASS " : "FAIL ") << label;
  if(!detail.empty()) cout << ": " << detail;
  cout << endl;
  return ok ? 0 : 1;
}

// Dense quadrature of p(u | y) on a uniform grid in the standardised z space of the driver's
// Hessian (a constant Jacobian, so uniform weights in z are uniform weights in u), with the same
// per-point Laplace predictions. Independent of the driver's designs.
void quadratureReference(CInlaHyperparameters& inla, CGp& gp, const CMatrix& Xt,
                         unsigned int perAxis, double halfWidth,
                         CMatrix& mu, CMatrix& var)
{
  const unsigned int d = inla.numHyperparameters();
  unsigned int total = 1;
  for(unsigned int i = 0; i < d; i++) total *= perAxis;
  vector<vector<double> > pts;
  vector<double> lps;
  for(unsigned int k = 0; k < total; k++)
  {
    vector<double> z(d);
    unsigned int r = k;
    for(unsigned int i = 0; i < d; i++)
    {
      const unsigned int idx = r % perAxis;
      r /= perAxis;
      z[i] = -halfWidth + 2.0 * halfWidth * idx / (perAxis - 1.0);
    }
    const vector<double> u = inla.designPoint(z);
    const double lp = inla.logPosterior(u);
    if(std::isfinite(lp))
    {
      pts.push_back(u);
      lps.push_back(lp);
    }
  }
  double top = lps[0];
  for(size_t k = 1; k < lps.size(); k++) top = max(top, lps[k]);
  double sum = 0.0;
  vector<double> w(lps.size());
  for(size_t k = 0; k < lps.size(); k++) { w[k] = exp(lps[k] - top); sum += w[k]; }
  CMatrix sm, sq, m, v;
  CMatrix a(1, d), keep(1, d);
  gp.getOptParams(keep);
  for(size_t k = 0; k < pts.size(); k++)
  {
    for(unsigned int i = 0; i < d; i++) a.setVal(pts[k][i], i);
    gp.setOptParams(a);
    gp.laplaceLatentMeanVar(m, v, Xt);
    if(k == 0) { sm.resize(m.getRows(), 1); sq.resize(m.getRows(), 1); sm.zeros(); sq.zeros(); }
    for(unsigned int i = 0; i < m.getRows(); i++)
    {
      const double mv = m.getVal(i, 0), p = w[k] / sum;
      sm.setVal(sm.getVal(i, 0) + p * mv, i, 0);
      sq.setVal(sq.getVal(i, 0) + p * (v.getVal(i, 0) + mv * mv), i, 0);
    }
  }
  gp.setOptParams(keep);
  mu.resize(sm.getRows(), 1);
  var.resize(sm.getRows(), 1);
  for(unsigned int i = 0; i < mu.getRows(); i++)
  {
    mu.setVal(sm.getVal(i, 0), i, 0);
    var.setVal(sq.getVal(i, 0) - sm.getVal(i, 0) * sm.getVal(i, 0), i, 0);
  }
}

int testAgainstQuadrature(const string& label, bool fixVariance,
                          CInlaHyperparameters::Design design,
                          double meanTol, double varTol)
{
  int fail = 0;
  Fixture fx(2.0, 1.0);
  if(fixVariance)
    fx.model->fixKernParam(0);
  CInlaHyperparameters::Options opts;
  opts.design = design;
  CInlaHyperparameters inla(*fx.model, opts);
  inla.fit();
  CMatrix mu, var, muRef, varRef;
  inla.predictLatent(mu, var, fx.Xt);
  const unsigned int d = inla.numHyperparameters();
  quadratureReference(inla, *fx.model, fx.Xt, d == 1 ? 401 : 81, 8.0, muRef, varRef);
  const double em = maxAbsDiff(mu, muRef), ev = maxAbsDiff(var, varRef);
  cout << "  " << label << ": d=" << d << ", " << inla.numDesignPoints() << " points, ESS "
       << inla.effectiveSampleSize() << ", max |mean err| " << em << ", max |var err| " << ev << endl;
  fail += check(em < meanTol, label + " latent mean vs quadrature");
  fail += check(ev < varTol, label + " latent variance vs quadrature");
  return fail;
}

int testStateAndWeights()
{
  int fail = 0;
  Fixture fx(2.0, 1.0);
  CGp& gp = *fx.model;
  CInlaHyperparameters inla(gp);
  CMatrix before(1, gp.getOptNumParams());
  gp.getOptParams(before);
  inla.fit();
  double sum = 0.0;
  for(size_t k = 0; k < inla.weights().size(); k++) sum += inla.weights()[k];
  fail += check(fabs(sum - 1.0) < 1e-12, "weights sum to one");
  fail += check(inla.effectiveSampleSize() >= 1.0 &&
                inla.effectiveSampleSize() <= (double)inla.numDesignPoints() + 1e-9,
                "effective sample size within [1, points]");
  // After fit the model sits at the mode.
  CMatrix a(1, gp.getOptNumParams());
  gp.getOptParams(a);
  double dm = 0.0;
  for(unsigned int i = 0; i < a.getCols(); i++)
    dm = max(dm, fabs(a.getVal(i) - inla.mode()[i]));
  fail += check(dm < 1e-12, "model left at the mode after fit");
  // The mode is a stationary point of the sampling target.
  CMatrix g(1, gp.getOptNumParams());
  g.zeros();
  gp.computeSamplingObjectiveGrad(g);
  double gm = 0.0;
  for(unsigned int i = 0; i < g.getCols(); i++) gm = max(gm, fabs(g.getVal(i)));
  fail += check(gm < 1e-2, "gradient of the sampling target vanishes at the mode");
  // predictLatent restores whatever point the caller left.
  CMatrix other(a);
  other.setVal(a.getVal(0) + 0.3, 0);
  gp.setOptParams(other);
  CMatrix mu, var;
  inla.predictLatent(mu, var, fx.Xt);
  CMatrix after(1, gp.getOptNumParams());
  gp.getOptParams(after);
  fail += check(maxAbsDiff(after, other) < 1e-12, "predictLatent restores the caller's parameters");
  return fail;
}

int testErrorPaths()
{
  int fail = 0;
  {
    Fixture fx(0.0, 0.0); // no priors: improper target
    CInlaHyperparameters inla(*fx.model);
    CMatrix before(1, fx.model->getOptNumParams());
    fx.model->getOptParams(before);
    bool threw = false;
    try { inla.fit(); }
    catch(ndlexceptions::Error& e) { threw = e.getMessage().find("improper") != string::npos; }
    fail += check(threw, "missing priors: fit throws and names the problem");
    CMatrix after(1, fx.model->getOptNumParams());
    fx.model->getOptParams(after);
    fail += check(maxAbsDiff(before, after) < 1e-14, "failed fit leaves the model where it was");
  }
  {
    Fixture fx(2.0, 1.0, false); // not Laplace
    CInlaHyperparameters inla(*fx.model);
    bool threw = false;
    try { inla.fit(); } catch(ndlexceptions::Error&) { threw = true; }
    fail += check(threw, "non-Laplace model: fit throws");
  }
  {
    Fixture fx(2.0, 1.0);
    CInlaHyperparameters inla(*fx.model);
    CMatrix mu, var;
    bool threw = false;
    try { inla.predictLatent(mu, var, fx.Xt); } catch(ndlexceptions::Error&) { threw = true; }
    fail += check(threw, "predict before fit throws");
  }
  {
    CMatrix X(8, 1), Y(8, 1);
    for(unsigned int i = 0; i < 8; i++) { X.setVal(-1.0 + 0.3 * i, i, 0); Y.setVal(0.1 * i, i, 0); }
    CRbfKern kern(X);
    CSkewExponentialNoise noise(&Y);
    CGp model(&kern, &noise, &X, CGp::FTC, 0, 0);
    model.setLaplaceInference(true);
    model.setVerbosity(0);
    CInlaHyperparameters inla(model);
    bool threw = false;
    try { inla.fit(); }
    catch(ndlexceptions::Error& e) { threw = e.getMessage().find("kink") != string::npos; }
    fail += check(threw, "skew_exponential noise is refused with the kink explanation");
  }
  return fail;
}

int testCollapseToMap()
{
  // A very tight prior makes p(theta | y) a spike, so the mixture must equal the prediction at the mode.
  Fixture fx(4000.0, 4000.0); // Gamma with mean 1, sd ~ 0.016
  CGp& gp = *fx.model;
  CInlaHyperparameters inla(gp);
  inla.fit();
  CMatrix mu, var, m0, v0;
  inla.predictLatent(mu, var, fx.Xt);
  gp.laplaceLatentMeanVar(m0, v0, fx.Xt); // model sits at the mode after fit
  const double em = maxAbsDiff(mu, m0), ev = maxAbsDiff(var, v0);
  cout << "  tight prior: max |mean diff| " << em << ", max |var diff| " << ev << endl;
  return check(em < 0.02 && ev < 0.02, "tight prior collapses the mixture to the MAP prediction");
}


int testImportance()
{
  int fail = 0;
  // d = 2, importance against dense quadrature, with and without the skew-aware proposal.
  double essSkew = 0.0, essPlain = 0.0;
  for(int skew = 1; skew >= 0; skew--)
  {
    Fixture fx(2.0, 1.0);
    CInlaHyperparameters::Options opts;
    opts.design = CInlaHyperparameters::IMPORTANCE;
    opts.nSamples = 1000;
    opts.skew = skew == 1;
    CInlaHyperparameters inla(*fx.model, opts);
    inla.fit();
    CMatrix mu, var, muRef, varRef;
    inla.predictLatent(mu, var, fx.Xt);
    quadratureReference(inla, *fx.model, fx.Xt, 81, 8.0, muRef, varRef);
    const double em = maxAbsDiff(mu, muRef), ev = maxAbsDiff(var, varRef);
    (skew ? essSkew : essPlain) = inla.effectiveSampleSize();
    const string lab = skew ? "importance d=2 (skew)" : "importance d=2 (no skew)";
    cout << "  " << lab << ": " << inla.numDesignPoints() << " points, ESS "
         << inla.effectiveSampleSize() << ", max |mean err| " << em << ", max |var err| " << ev << endl;
    fail += check(em < 0.10, lab + " latent mean vs quadrature");
    fail += check(ev < 0.20, lab + " latent variance vs quadrature");
    double sum = 0.0;
    for(size_t k = 0; k < inla.weights().size(); k++) sum += inla.weights()[k];
    fail += check(fabs(sum - 1.0) < 1e-12, lab + " weights sum to one");
    if(skew)
    {
      bool inRange = inla.skewScalesPlus().size() == 2 && inla.skewScalesMinus().size() == 2;
      for(unsigned int j = 0; inRange && j < 2; j++)
        inRange = inla.skewScalesPlus()[j] >= 0.25 && inla.skewScalesPlus()[j] <= 4.0 &&
                  inla.skewScalesMinus()[j] >= 0.25 && inla.skewScalesMinus()[j] <= 4.0;
      fail += check(inRange, "skew scales lie in [0.25, 4]");
      cout << "  skew scales: plus (" << inla.skewScalesPlus()[0] << ", " << inla.skewScalesPlus()[1]
           << ") minus (" << inla.skewScalesMinus()[0] << ", " << inla.skewScalesMinus()[1] << ")" << endl;
    }
  }
  cout << "  ESS skew " << essSkew << " vs plain " << essPlain << endl;
  fail += check(essSkew > 20.0 && essPlain > 20.0, "importance effective sample size above the warning level");
  return fail;
}

int testImportanceReproducible()
{
  int fail = 0;
  CInlaHyperparameters::Options opts;
  opts.design = CInlaHyperparameters::IMPORTANCE;
  opts.nSamples = 200;
  vector<vector<double> > W;
  vector<unsigned long> seeds;
  seeds.push_back(0); seeds.push_back(0); seeds.push_back(7);
  vector<vector<vector<double> > > Zs;
  for(size_t r = 0; r < seeds.size(); r++)
  {
    Fixture fx(2.0, 1.0);
    opts.seed = seeds[r];
    CInlaHyperparameters inla(*fx.model, opts);
    inla.fit();
    W.push_back(inla.weights());
    Zs.push_back(inla.designZ());
  }
  bool same = W[0].size() == W[1].size();
  for(size_t k = 0; same && k < W[0].size(); k++)
    same = W[0][k] == W[1][k];
  fail += check(same, "same seed reproduces the weights exactly");
  fail += check(Zs[0][0] != Zs[2][0], "a different seed gives different draws");
  // Antithetic pairs: before skew scaling draws come in +-z0 pairs, so with skew off the design
  // is symmetric about the mode.
  Fixture fx(2.0, 1.0);
  opts.skew = false;
  opts.seed = 3;
  CInlaHyperparameters inla(*fx.model, opts);
  inla.fit();
  const vector<vector<double> >& Z = inla.designZ();
  double asym = 0.0;
  if(inla.numDroppedPoints() == 0 && Z.size() % 2 == 0)
    for(size_t k = 0; k < Z.size() / 2; k++)
      for(size_t i = 0; i < Z[k].size(); i++)
        asym = max(asym, fabs(Z[k][i] + Z[k + Z.size() / 2][i]));
  fail += check(inla.numDroppedPoints() == 0 && asym < 1e-12, "draws are antithetic when skew is off");
  return fail;
}

// Perfectly separable labels with vague priors: the likelihood never bounds the amplitude, so the
// posterior over (variance, inverse width) is skewed (fitted one-sided scales differ from 1). A
// wrong proposal density in the skewed design shows up as bias here, which the near-symmetric
// problems above cannot expose; the skewed proposal should also beat the symmetric one.
int testImportanceSkewedPosterior()
{
  int fail = 0;
  double emSkew = 0.0, emPlain = 0.0, essSkew = 0.0, essPlain = 0.0;
  for(int skew = 1; skew >= 0; skew--)
  {
    Fixture fx(1.2, 0.1, true, true);
    CInlaHyperparameters::Options opts;
    opts.design = CInlaHyperparameters::IMPORTANCE;
    opts.nSamples = 2000;
    opts.skew = skew == 1;
    CInlaHyperparameters inla(*fx.model, opts);
    inla.fit();
    CMatrix mu, var, muRef, varRef;
    inla.predictLatent(mu, var, fx.Xt);
    quadratureReference(inla, *fx.model, fx.Xt, 121, 12.0, muRef, varRef);
    const double em = maxAbsDiff(mu, muRef), ev = maxAbsDiff(var, varRef);
    (skew ? emSkew : emPlain) = em;
    (skew ? essSkew : essPlain) = inla.effectiveSampleSize();
    cout << "  separable data, " << (skew ? "skew" : "plain") << ": ESS " << inla.effectiveSampleSize()
         << ", max |mean err| " << em << ", max |var err| " << ev;
    if(skew)
      cout << ", scales plus (" << inla.skewScalesPlus()[0] << ", " << inla.skewScalesPlus()[1]
           << ") minus (" << inla.skewScalesMinus()[0] << ", " << inla.skewScalesMinus()[1] << ")";
    cout << endl;
    fail += check(skew ? (em < 0.05 && ev < 0.15) : (em < 0.15 && ev < 0.30),
                  string("separable data ") + (skew ? "skew" : "plain") + " importance matches quadrature");
  }
  fail += check(emSkew <= emPlain, "skewed proposal is no worse than the symmetric one on the skewed posterior",
                "mean error " + to_string(emSkew) + " vs " + to_string(emPlain));
  (void)essSkew; (void)essPlain;
  return fail;
}

int testArdThreeHyperparameters()
{
  // d = 3: importance against 3-D quadrature (the auto rule would still use the grid here).
  FixtureArd fx(1);
  CInlaHyperparameters::Options opts;
  opts.design = CInlaHyperparameters::IMPORTANCE;
  opts.nSamples = 1000;
  CInlaHyperparameters inla(*fx.model, opts);
  inla.fit();
  int fail = check(inla.numHyperparameters() == 3, "ARD with one input has three hyperparameters");
  CMatrix mu, var, muRef, varRef;
  inla.predictLatent(mu, var, fx.Xt);
  quadratureReference(inla, *fx.model, fx.Xt, 33, 8.0, muRef, varRef);
  const double em = maxAbsDiff(mu, muRef), ev = maxAbsDiff(var, varRef);
  cout << "  importance d=3 ARD: " << inla.numDesignPoints() << " points, ESS "
       << inla.effectiveSampleSize() << ", max |mean err| " << em << ", max |var err| " << ev << endl;
  fail += check(em < 0.15, "importance d=3 latent mean vs quadrature");
  fail += check(ev < 0.30, "importance d=3 latent variance vs quadrature");
  return fail;
}

int testAutoRule()
{
  int fail = 0;
  {
    Fixture fx(2.0, 1.0);
    CInlaHyperparameters inla(*fx.model);
    inla.fit();
    fail += check(inla.designUsed() == CInlaHyperparameters::GRID, "auto uses the grid for d = 2");
  }
  {
    FixtureArd fx(2); // d = 4
    CInlaHyperparameters::Options opts;
    opts.nSamples = 200;
    CInlaHyperparameters inla(*fx.model, opts);
    inla.fit();
    fail += check(inla.numHyperparameters() == 4 && inla.designUsed() == CInlaHyperparameters::IMPORTANCE,
                  "auto uses the importance design above three hyperparameters");
    CMatrix mu, var;
    inla.predictLatent(mu, var, fx.Xt);
    bool finite = true;
    for(unsigned int i = 0; i < mu.getRows(); i++)
      finite = finite && std::isfinite(mu.getVal(i, 0)) && var.getVal(i, 0) > 0.0;
    fail += check(finite, "d = 4 importance prediction is finite with positive variance");
  }
  return fail;
}

} // namespace

int main()
{
  int fail = 0;
  fail += testStateAndWeights();
  fail += testErrorPaths();
  fail += testCollapseToMap();
  fail += testAgainstQuadrature("grid d=1", true, CInlaHyperparameters::GRID, 0.05, 0.10);
  fail += testAgainstQuadrature("grid d=2", false, CInlaHyperparameters::GRID, 0.10, 0.20);
  fail += testAgainstQuadrature("ccd d=2", false, CInlaHyperparameters::CCD, 0.15, 0.80);
  fail += testImportance();
  fail += testImportanceReproducible();
  fail += testImportanceSkewedPosterior();
  fail += testArdThreeHyperparameters();
  fail += testAutoRule();
  if(fail)
  {
    cout << "testInlaHyperparameters: " << fail << " failure(s)." << endl;
    return 1;
  }
  cout << "All CInlaHyperparameters Phase 2 and 3 checks passed." << endl;
  return 0;
}
