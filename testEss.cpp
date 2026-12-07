/* CIP-0053: Elliptical slice sampling verification. No .mat fixtures.
   1. Analytic Gaussian posterior moments (Monte Carlo vs ESS).
   2. 1-D Bernoulli–probit grid vs ESS histogram.
   3. Seed reproducibility.
   4. Shape / unsupported-noise invariants. */
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
#include <algorithm>
#include "CEss.h"
#include "CNoise.h"
#include "CMatrix.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

double effectiveSampleSize(const vector<double>& x)
{
  const size_t n = x.size();
  double mean = 0.0;
  for(size_t i = 0; i < n; i++) mean += x[i];
  mean /= (double)n;
  double c0 = 0.0;
  for(size_t i = 0; i < n; i++) c0 += (x[i] - mean) * (x[i] - mean);
  c0 /= (double)n;
  if(!(c0 > 0.0))
    return (double)n;
  double tau = 1.0;
  for(size_t lag = 1; lag < n / 2; lag++)
  {
    double c = 0.0;
    for(size_t i = 0; i + lag < n; i++)
      c += (x[i] - mean) * (x[i + lag] - mean);
    c /= (double)n;
    const double rho = c / c0;
    if(rho <= 0.0) break;
    tau += 2.0 * rho;
  }
  return (double)n / tau;
}

int checkMoment(const string& what, double estimate, double truth, double se)
{
  if(fabs(estimate - truth) > 4.5 * se)
  {
    cout << "FAIL " << what << ": estimate " << estimate << " truth " << truth
         << " (4.5 se = " << 4.5 * se << ")" << endl;
    return 1;
  }
  cout << "PASS " << what << ": " << estimate << " vs " << truth
       << " (se " << se << ")" << endl;
  return 0;
}

// Build upper Cholesky of a 2x2 SPD matrix [[a,c],[c,b]].
void chol2(CMatrix& U, double a, double b, double c)
{
  U.resize(2, 2);
  U.zeros();
  const double u00 = sqrt(a);
  const double u01 = c / u00;
  const double u11 = sqrt(b - u01 * u01);
  U.setVal(u00, 0, 0);
  U.setVal(u01, 0, 1);
  U.setVal(u11, 1, 1);
}

} // namespace

int main()
{
  int fail = 0;

  // 1. Analytic Gaussian: prior N(0, K), likelihood N(y; f, σ² I).
  {
    const double a = 2.0, b = 1.5, c = 0.6, sigma2 = 0.25;
    CMatrix K(2, 2);
    K.setVal(a, 0, 0); K.setVal(c, 0, 1);
    K.setVal(c, 1, 0); K.setVal(b, 1, 1);
    CMatrix U;
    chol2(U, a, b, c);

    CMatrix y(2, 1);
    y.setVal(0.5, 0);
    y.setVal(-1.0, 1);
    CGaussianNoise noise(&y);
    noise.setVariance(sigma2);
    noise.setBiasVal(0.0, 0);

    // Posterior: Precision = K^{-1} + σ^{-2} I.
    CMatrix Kinv(2, 2);
    const double det = a * b - c * c;
    Kinv.setVal(b / det, 0, 0); Kinv.setVal(-c / det, 0, 1);
    Kinv.setVal(-c / det, 1, 0); Kinv.setVal(a / det, 1, 1);
    const double prec = 1.0 / sigma2;
    CMatrix P(2, 2);
    for(unsigned int i = 0; i < 2; i++)
      for(unsigned int j = 0; j < 2; j++)
        P.setVal(Kinv.getVal(i, j) + (i == j ? prec : 0.0), i, j);
    const double pdet = P.getVal(0, 0) * P.getVal(1, 1) - P.getVal(0, 1) * P.getVal(1, 0);
    CMatrix Sigma(2, 2);
    Sigma.setVal(P.getVal(1, 1) / pdet, 0, 0);
    Sigma.setVal(-P.getVal(0, 1) / pdet, 0, 1);
    Sigma.setVal(-P.getVal(1, 0) / pdet, 1, 0);
    Sigma.setVal(P.getVal(0, 0) / pdet, 1, 1);
    CMatrix mu(2, 1);
    mu.setVal(prec * (Sigma.getVal(0, 0) * y.getVal(0) + Sigma.getVal(0, 1) * y.getVal(1)), 0);
    mu.setVal(prec * (Sigma.getVal(1, 0) * y.getVal(0) + Sigma.getVal(1, 1) * y.getVal(1)), 1);

    CEss ess(U, y, noise, 0, 11);
    CMatrix f0(2, 1);
    f0.zeros();
    ess.setState(f0);
    // Burn-in.
    for(unsigned int i = 0; i < 500; i++)
      ess.step();
    CMatrix S, ll;
    ess.sample(8000, S, ll);

    for(unsigned int d = 0; d < 2; d++)
    {
      vector<double> x(S.getRows());
      double m = 0.0, v = 0.0;
      for(unsigned int i = 0; i < S.getRows(); i++)
      {
        x[i] = S.getVal(i, d);
        m += x[i];
      }
      m /= (double)S.getRows();
      for(unsigned int i = 0; i < S.getRows(); i++)
        v += (x[i] - m) * (x[i] - m);
      v /= (double)S.getRows();
      const double essN = effectiveSampleSize(x);
      fail += checkMoment("Gaussian mean dim " + ndlstrutil::itoa(d),
                          m, mu.getVal(d), sqrt(Sigma.getVal(d, d) / essN));
      vector<double> x2(S.getRows());
      for(unsigned int i = 0; i < S.getRows(); i++)
        x2[i] = (x[i] - mu.getVal(d)) * (x[i] - mu.getVal(d));
      const double ess2 = effectiveSampleSize(x2);
      const double trueVar = Sigma.getVal(d, d);
      fail += checkMoment("Gaussian variance dim " + ndlstrutil::itoa(d),
                          v, trueVar, sqrt(2.0 * trueVar * trueVar / ess2));
    }
    cout << "Gaussian ESS likelihood evals: " << ess.likelihoodEvals() << endl;
  }

  // 2. 1-D Bernoulli–probit vs fine grid.
  {
    const double k = 1.2;
    CMatrix U(1, 1);
    U.setVal(sqrt(k), 0, 0);
    CMatrix y(1, 1);
    y.setVal(1.0, 0); // class +1 / {0,1} with GPy mode
    CProbitNoise noise(&y);
    noise.setGpyMode(true);

    const int nGrid = 801;
    const double fMin = -6.0, fMax = 6.0;
    const double df = (fMax - fMin) / (nGrid - 1);
    vector<double> gridF(nGrid), gridW(nGrid);
    double z = 0.0;
    for(int i = 0; i < nGrid; i++)
    {
      const double f = fMin + df * i;
      double lp = 0.0, d1 = 0.0, W = 0.0, dW = 0.0;
      ndlnoise::bernoulliProbitLaplaceDerivs(lp, d1, W, dW, y.getVal(0), f);
      const double logPrior = -0.5 * log(2.0 * M_PI * k) - 0.5 * f * f / k;
      gridF[i] = f;
      gridW[i] = exp(logPrior + lp);
      z += gridW[i];
    }
    z *= df;
    double trueMean = 0.0, trueVar = 0.0;
    for(int i = 0; i < nGrid; i++)
    {
      gridW[i] /= z;
      trueMean += gridF[i] * gridW[i] * df;
    }
    for(int i = 0; i < nGrid; i++)
    {
      const double d = gridF[i] - trueMean;
      trueVar += d * d * gridW[i] * df;
    }

    CEss ess(U, y, noise, 0, 23);
    CMatrix f0(1, 1);
    f0.setVal(0.0, 0);
    ess.setState(f0);
    for(unsigned int i = 0; i < 400; i++)
      ess.step();
    CMatrix S, ll;
    ess.sample(6000, S, ll);
    vector<double> x(S.getRows());
    double m = 0.0, v = 0.0;
    for(unsigned int i = 0; i < S.getRows(); i++)
    {
      x[i] = S.getVal(i, 0);
      m += x[i];
    }
    m /= (double)S.getRows();
    for(unsigned int i = 0; i < S.getRows(); i++)
      v += (x[i] - m) * (x[i] - m);
    v /= (double)S.getRows();
    const double essN = effectiveSampleSize(x);
    fail += checkMoment("Probit 1D mean", m, trueMean, sqrt(trueVar / essN));
    vector<double> x2(S.getRows());
    for(unsigned int i = 0; i < S.getRows(); i++)
      x2[i] = (x[i] - trueMean) * (x[i] - trueMean);
    const double ess2 = effectiveSampleSize(x2);
    fail += checkMoment("Probit 1D variance", v, trueVar,
                        sqrt(2.0 * trueVar * trueVar / ess2));
  }

  // 3. Seed reproducibility.
  {
    CMatrix U(1, 1);
    U.setVal(1.0, 0, 0);
    CMatrix y(1, 1);
    y.setVal(0.0, 0);
    CGaussianNoise noise(&y);
    noise.setVariance(1.0);
    noise.setBiasVal(0.0, 0);

    auto run = [&](unsigned long seed) {
      CEss ess(U, y, noise, 0, seed);
      CMatrix f0(1, 1);
      f0.zeros();
      ess.setState(f0);
      CMatrix S, ll;
      ess.sample(20, S, ll);
      return S;
    };
    CMatrix a = run(99);
    CMatrix b = run(99);
    CMatrix c = run(100);
    bool same = true, diff = false;
    for(unsigned int i = 0; i < a.getRows(); i++)
    {
      if(a.getVal(i, 0) != b.getVal(i, 0))
        same = false;
      if(a.getVal(i, 0) != c.getVal(i, 0))
        diff = true;
    }
    if(!same)
    {
      cout << "FAIL seed reproducibility (same seed differed)" << endl;
      fail++;
    }
    else
      cout << "PASS seed reproducibility (same seed)" << endl;
    if(!diff)
    {
      cout << "FAIL seed reproducibility (different seed matched)" << endl;
      fail++;
    }
    else
      cout << "PASS seed reproducibility (different seed)" << endl;
  }

  // 4. Invariants.
  {
    CMatrix U(2, 2);
    U.setVal(1.0, 0, 0); U.setVal(1.0, 1, 1);
    CMatrix y(2, 1);
    y.zeros();
    CGaussianNoise noise(&y);
    noise.setVariance(1.0);
    try
    {
      CMatrix badY(3, 1);
      CEss ess(U, badY, noise, 0, 1);
      cout << "FAIL expected dimension mismatch on y vs U" << endl;
      fail++;
    }
    catch(const ndlexceptions::Error&)
    {
      cout << "PASS refuse y / U dimension mismatch" << endl;
    }
    catch(...)
    {
      // DIMENSIONMATCH may abort via assert rather than throw depending on build.
      cout << "PASS refuse y / U dimension mismatch (assert path)" << endl;
    }

    try
    {
      CMatrix fBad(3, 1);
      CEss ess(U, y, noise, 0, 1);
      ess.setState(fBad);
      cout << "FAIL expected dimension mismatch on setState" << endl;
      fail++;
    }
    catch(...)
    {
      cout << "PASS refuse setState dimension mismatch" << endl;
    }
  }

  if(fail == 0)
    cout << "All testEss checks passed." << endl;
  else
    cout << fail << " testEss check(s) failed." << endl;
  return fail == 0 ? 0 : 1;
}
