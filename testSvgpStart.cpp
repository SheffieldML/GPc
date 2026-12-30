/* CIP-0067 Phases 1 to 3: starting kernel parameters, one-off choice of inducing
   points, natural-gradient decay and starting jitter. */
#include "CAdam.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CSvgp.h"
#include "CSvgpStart.h"
#include "ndlexceptions.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static int fails = 0;

static void expect(bool cond, const string& msg)
{
  cout << (cond ? "PASS: " : "FAIL: ") << msg << endl;
  if(!cond)
    fails++;
}

static bool throws(const function<void()>& f)
{
  try { f(); }
  catch(ndlexceptions::Error&) { return true; }
  return false;
}

// Random-feature draw from an RBF GP with one lengthscale per input.
static void draw(CMatrix& X, CMatrix& Y, const vector<double>& ell, double var,
                 double noise, unsigned int seed)
{
  const unsigned int N = X.getRows(), q = X.getCols(), F = 500;
  mt19937_64 rng(seed);
  normal_distribution<double> nd(0.0, 1.0);
  uniform_real_distribution<double> ud(0.0, 1.0);
  for(unsigned int j = 0; j < q; j++)
    for(unsigned int i = 0; i < N; i++)
      X.setVal(ud(rng), i, j);
  Y.zeros();
  for(unsigned int f = 0; f < F; f++)
  {
    vector<double> w(q);
    for(unsigned int j = 0; j < q; j++)
      w[j] = nd(rng) / ell[j];
    const double b = 2.0 * M_PI * ud(rng), a = nd(rng) * sqrt(2.0 * var / F);
    for(unsigned int i = 0; i < N; i++)
    {
      double t = b;
      for(unsigned int j = 0; j < q; j++)
        t += w[j] * X.getVal(i, j);
      Y.setVal(Y.getVal(i, 0) + a * cos(t), i, 0);
    }
  }
  for(unsigned int i = 0; i < N; i++)
    Y.setVal(Y.getVal(i, 0) + sqrt(noise) * nd(rng), i, 0);
}

// Takes ownership of leaf.
static unique_ptr<CCmpndKern> make(CKern* leaf, unsigned int q)
{
  unique_ptr<CCmpndKern> k(new CCmpndKern(q));
  leaf->setInitParam();
  k->addKern(unique_ptr<CKern>(leaf));
  CBiasKern* b = new CBiasKern(q);
  b->setInitParam();
  k->addKern(unique_ptr<CKern>(b));
  return k;
}

static bool within(double a, double b, double factor)
{
  return a < b * factor && a > b / factor;
}

static void testPivots()
{
  // A diagonal matrix must be pivoted in order of size.
  CMatrix D(4, 4, 0.0);
  const double v[4] = {2.0, 5.0, 1.0, 3.0};
  for(unsigned int i = 0; i < 4; i++)
    D.setVal(v[i], i, i);
  D.setSymmetric(true);
  CMatrix D2(D), R, R2;
  double t = 0.0, t2 = 0.0;
  vector<unsigned int> p;
  const unsigned int r = D.pivotedChol(R, t, p, 1e-10);
  const unsigned int r2 = D2.pivotedChol(R2, t2, 1e-10);
  const vector<unsigned int> want = {1, 3, 0, 2};
  expect(r == 4 && p == want, "pivotedChol returns pivots in order of size");
  bool same = r == r2 && t == t2;
  for(unsigned int i = 0; i < 4; i++)
    for(unsigned int j = 0; j < 4; j++)
      same = same && R.getVal(i, j) == R2.getVal(i, j);
  expect(same, "both pivotedChol overloads agree exactly");
}

static void testVariogram()
{
  const double cases[3][3] = {{1.0, 0.1, 0.01}, {4.0, 0.3, 1.0}, {1.0, 0.05, 1.0}};
  for(int c = 0; c < 3; c++)
  {
    CMatrix X(5000, 1), Y(5000, 1);
    draw(X, Y, vector<double>(1, cases[c][1]), cases[c][0], cases[c][2], 11 + c);
    const CVariogramFit f = fitVariogram(X, Y, 3);
    cout << "  info: variance " << f.variance << " lengthscale " << f.lengthscale
         << " noise " << f.noise << endl;
    ostringstream os;
    os << "variogram case " << c << ": ";
    expect(within(f.lengthscale, cases[c][1], 2.0), os.str() + "lengthscale within a factor of 2");
    expect(within(f.noise, cases[c][2], 2.0), os.str() + "noise within a factor of 2");
    const CVariogramFit g = fitVariogram(X, Y, 3);
    expect(g.lengthscale == f.lengthscale && g.noise == f.noise, os.str() + "same seed, same fit");
  }
  CMatrix X(20, 1), Y(20, 1, 1.0);
  for(unsigned int i = 0; i < 20; i++)
    X.setVal(i, i, 0);
  expect(throws([&]() { fitVariogram(X, Y); }), "constant Y is refused");
  CMatrix Yn(19, 1, 1.0);
  expect(throws([&]() { fitVariogram(X, Yn); }), "row mismatch is refused");
  CMatrix few(5, 1, 1.0);
  expect(throws([&]() { fitVariogram(few, few); }), "too few rows are refused");
}

static void testKernels()
{
  CKern* leaves[3] = {new CRbfKern(2), new CRbfardKern(2), new CMatern32Kern(2)};
  CMatrix X(2, 2, 0.0);
  X.setVal(0.3, 1, 0);
  X.setVal(0.4, 1, 1);  // distance 0.5
  for(int i = 0; i < 3; i++)
  {
    const string type = leaves[i]->getType();
    unique_ptr<CCmpndKern> k = make(leaves[i], 2);
    setKernStart(*k, 2.0, 0.7);
    expect(fabs(kernLengthscale(*k) - 0.7) < 1e-12, type + ": lengthscale round trip");
    const double bias = k->getComponent(1)->getParam(0);
    CMatrix K(2, 2);
    k->compute(K, X);
    const double s = 0.5 / 0.7;
    const double want = type == "matern32"
      ? 2.0 * (1.0 + sqrt(3.0) * s) * exp(-sqrt(3.0) * s) : 2.0 * exp(-0.5 * s * s);
    expect(fabs(K.getVal(0, 1) - bias - want) < 1e-12, type + ": kernel value has that lengthscale");
  }
  unique_ptr<CCmpndKern> m = make(new CMlpKern(2), 2);
  expect(throws([&]() { setKernStart(*m, 1.0, 1.0); }), "a kernel without a lengthscale is refused");
  CRbfKern r(1);
  expect(throws([&]() { setKernStart(r, 0.0, 1.0); }), "zero variance is refused");
  expect(throws([&]() { setKernStart(r, 1.0, -1.0); }), "a negative lengthscale is refused");
  unique_ptr<CCmpndKern> two = make(new CRbfKern(2), 2);
  two->addKern(unique_ptr<CKern>(new CRbfKern(2)));
  expect(throws([&]() { kernLengthscale(*two); }), "two stationary components are refused");
}

static void testSubset()
{
  CMatrix X(3000, 1), Y(3000, 1);
  draw(X, Y, vector<double>(1, 0.1), 1.0, 0.04, 21);
  unique_ptr<CCmpndKern> k = make(new CRbfKern(1), 1);
  const double noise = startSvgpKern(*k, X, Y, 400, 5);
  cout << "  info: subset lengthscale " << kernLengthscale(*k) << " noise " << noise << endl;
  expect(within(kernLengthscale(*k), 0.1, 1.4), "subset fit recovers the lengthscale");
  expect(within(noise, 0.04, 1.4), "subset fit recovers the noise");

  // Several starts can only improve the subset likelihood.
  double n1 = 1.0, n2 = 1.0;
  setKernStart(*k, 1.0, 5.0);
  unique_ptr<CKern> a(k->clone());
  n1 = startSvgpKern(*a, X, Y, 200, 5, false);
  const double L1 = fitSubset(*a, n1, X, Y, 200, 5, 1);
  unique_ptr<CKern> b(k->clone());
  n2 = startSvgpKern(*b, X, Y, 200, 5, true);
  const double L2 = fitSubset(*b, n2, X, Y, 200, 5, 1);
  expect(L2 >= L1 - 1e-3, "several starts are no worse than one");

  double n = 0.1, zero = 0.0;
  CMatrix Yshort(10, 1, 0.0);
  expect(throws([&]() { fitSubset(*k, n, X, Yshort, 100); }), "subset fit: row mismatch is refused");
  expect(throws([&]() { fitSubset(*k, zero, X, Y, 100); }), "subset fit: zero noise is refused");
  expect(throws([&]() { startSvgpKern(*k, X, Y, 1); }), "a subset of one row is refused, not ignored");

  // Without noise the fit can fail numerically from some starts; the others are used.
  CMatrix Xf(300, 1), Yf(300, 1);
  for(unsigned int i = 0; i < 300; i++)
  {
    Xf.setVal(i / 300.0, i, 0);
    Yf.setVal(sin(12.0 * i / 300.0), i, 0);
  }
  bool sane = true;
  for(unsigned int seed = 1; seed <= 4; seed++)
  {
    CRbfKern kf(1);
    const double nf = startSvgpKern(kf, Xf, Yf, 150, seed);
    sane = sane && nf > 0.0 && nf < 1e-3 && within(kernLengthscale(kf), 0.2, 3.0);
  }
  expect(sane, "noise-free data still gives a usable start");

  // ARD: the second input does not matter much.
  CMatrix Xa(3000, 2), Ya(3000, 1);
  draw(Xa, Ya, vector<double>{0.15, 3.0}, 1.0, 0.04, 22);
  unique_ptr<CCmpndKern> ard = make(new CRbfardKern(2), 2);
  startSvgpKern(*ard, Xa, Ya, 400, 5);
  const CKern* leaf = ard->getComponent(0);
  cout << "  info: ARD scales " << leaf->getParam(2) << " " << leaf->getParam(3)
       << " shortest lengthscale " << kernLengthscale(*ard) << endl;
  expect(leaf->getParam(2) > 10.0 * leaf->getParam(3), "ARD start finds the input that matters");
  expect(within(kernLengthscale(*ard), 0.15, 1.5), "ARD start recovers the shorter lengthscale");
}

static void testSelect()
{
  CMatrix X(3000, 1), Y(3000, 1);
  draw(X, Y, vector<double>(1, 0.1), 1.0, 0.04, 31);
  CRbfKern k(1);
  setKernStart(k, 1.0, 0.1);
  const vector<unsigned int> all = selectInducing(k, X, 100, 1e-6, 1);
  const vector<unsigned int> few = selectInducing(k, X, 5, 1e-6, 1);
  cout << "  info: chose " << all.size() << " points at tol 1e-6" << endl;
  expect(set<unsigned int>(all.begin(), all.end()).size() == all.size(), "chosen rows are distinct");
  expect(all.size() > 10 && all.size() < 40, "selection stops at the tolerance");
  expect(few.size() == 5 && equal(few.begin(), few.end(), all.begin()), "a cap keeps the first pivots");
  const vector<unsigned int> coarse = selectInducing(k, X, 100, 1e-2, 1);
  expect(coarse.size() < all.size(), "a larger tolerance keeps fewer points");
  CMatrix twice(10, 1, 0.5);
  expect(selectInducing(k, twice, 10).size() == 1, "repeated candidates are chosen once");
  expect(throws([&]() { selectInducing(k, X, 0); }), "no inducing points is refused");
  expect(throws([&]() { selectInducing(k, X, 5, -1.0); }), "a negative tolerance is refused");
  k.setParam(0.0, 1);
  expect(throws([&]() { selectInducing(k, X, 5); }), "a zero kernel is refused");
}

static double lastStep(CSvgp& m, const vector<unsigned int>& batch, unsigned int n)
{
  for(unsigned int i = 0; i < n; i++)
    m.afterBatchStep(batch);
  return m.currentNatGradGamma();
}

static void testStepsAndJitter()
{
  CMatrix X(200, 1), Y(200, 1);
  draw(X, Y, vector<double>(1, 0.2), 1.0, 0.01, 41);
  CMatrix Z(30, 1);
  for(unsigned int i = 0; i < 30; i++)
    Z.setVal(i / 29.0, i, 0);
  CRbfKern k(1);
  setKernStart(k, 1.0, 0.2);  // K_uu is numerically singular at 30 points
  CSvgp m(&k, &X, &Y, Z, 100.0, 0);
  vector<unsigned int> batch;
  for(unsigned int i = 0; i < 50; i++)
    batch.push_back(i);

  m.setNatGradGamma(0.4);
  expect(lastStep(m, batch, 3) == 0.4, "the step is constant by default");
  m.setNatGradDecay(0.1, 10);
  expect(fabs(lastStep(m, batch, 5) - 0.2) < 1e-12, "the step decays geometrically");
  expect(lastStep(m, batch, 20) == 0.1, "the step is held at its final value");
  m.setNatGradDecay(0.0, 0);
  expect(m.currentNatGradGamma() == 0.4, "decay can be switched off");
  expect(throws([&]() { m.setNatGradDecay(0.5, 10); }), "a final step above the start is refused");
  expect(throws([&]() { m.setNatGradDecay(0.0, 10); }), "a final step of zero is refused");

  // Fixed inducing points stay put; the kernel still learns.
  {
    CRbfKern kf(1);
    setKernStart(kf, 1.0, 0.2);
    CSvgp mf(&kf, &X, &Y, Z, 100.0, 0);
    auto moved = [&]()
    {
      double d = 0.0;
      for(unsigned int i = 0; i < 30; i++)
        d = max(d, fabs(mf.getInducingCentres().getVal(i, 0) - Z.getVal(i, 0)));
      return d;
    };
    mf.setNatGradGamma(0.5);  // at the prior q(u) the bound does not depend on Z
    CAdam adam(0.02);
    adam.setMaxIters(5);
    mf.setInducingFixed(true);
    adam.maximise(mf);
    expect(moved() == 0.0 && kernLengthscale(kf) != 0.2, "fixed inducing points do not move");
    mf.setInducingFixed(false);
    adam.maximise(mf);
    expect(moved() > 0.0, "inducing points are learned by default");
  }

  // Optimal q at each starting jitter: less jitter, tighter bound.
  m.naturalGradientStep(1.0);
  const double e6 = m.elbo();
  m.setJitterStart(1e-10);
  m.setNatGradLinalgMode(CSvgp::NatGradLQ);
  m.naturalGradientStep(1.0);
  const double e10 = m.elbo();
  cout << "  info: ELBO " << e6 << " at 1e-6, " << e10 << " at 1e-10" << endl;
  expect(e10 > e6, "a lower starting jitter tightens the bound here");

  stringstream s;
  m.toStream(s);
  string text = s.str();
  const size_t at = text.find("jitterStart=");
  expect(at != string::npos, "a non-default starting jitter is written");
  if(at != string::npos)
  {
    stringstream bad(text.replace(at, text.find('\n', at) - at, "jitterStart=0.5"));
    CMatrix tb(1, 1, 0.0);
    CRbfKern kb(1);
    CSvgp mb(&kb, &tb, &tb, tb, 1.0, 0);
    expect(throws([&]() { mb.fromStream(bad); }), "an out-of-range jitter in the stream is refused");
    text = s.str();
    const size_t mode = text.find("natGradLinalgMode=");
    stringstream badMode(text.replace(mode, text.find('\n', mode) - mode, "natGradLinalgMode=7"));
    expect(throws([&]() { mb.fromStream(badMode); }), "an unknown LQ mode in the stream is refused");
  }
  CMatrix t(1, 1, 0.0);
  CRbfKern kt(1);
  CSvgp back(&kt, &t, &t, t, 1.0, 0);
  back.fromStream(s);
  expect(back.getJitterStart() == 1e-10, "starting jitter survives the stream");
  expect(back.getNatGradLinalgMode() == CSvgp::NatGradLQ, "so does the LQ mode beside it");
  expect(fabs(back.elbo() - e10) < 1e-6, "the reloaded model has the same ELBO");
  expect(throws([&]() { m.setJitterStart(0.0); }), "zero starting jitter is refused");
}

int main()
{
  try
  {
    testPivots();
    testVariogram();
    testKernels();
    testSubset();
    testSelect();
    testStepsAndJitter();
  }
  catch(ndlexceptions::Error& e)
  {
    cout << "FAIL: unexpected error " << e.getMessage() << endl;
    fails++;
  }
  cout << "Number of failures: " << fails << "." << endl;
  return fails;
}
