/* CIP-0062 Phase 2: CControlVar with explicit Xc — gates G1–G4 (+ seed G7). */
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>

#include "CControlVar.h"
#include "CEss.h"
#include "CLatentLogLik.h"
#include "CKern.h"
#include "CNoise.h"
#include "CMatrix.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

void exactGaussianPosterior(const CMatrix& K, const CMatrix& y, double sigma2,
                            CMatrix& mu, CMatrix& Sigma)
{
  const unsigned int n = K.getRows();
  CMatrix Knoise(K);
  Knoise.addDiag(sigma2);
  CMatrix U(n, n);
  jitChol(U, Knoise, 20);
  CMatrix Kinv(n, n);
  Kinv.setSymmetric(true);
  Kinv.pdinv(U);

  // α = (K+σ²I)^{-1} y
  CMatrix alpha(n, 1);
  alpha.deepCopy(y);
  alpha.trsm(U, 1.0, "L", "U", "T", "N");
  alpha.trsm(U, 1.0, "L", "U", "N", "N");

  mu.resize(n, 1);
  mu.gemv(K, alpha, 1.0, 0.0, "n");

  // Σ = K - K (K+σ²I)^{-1} K
  CMatrix tmp(n, n);
  tmp.gemm(K, Kinv, 1.0, 0.0, "n", "n");
  Sigma.deepCopy(K);
  Sigma.gemm(tmp, K, -1.0, 1.0, "n", "n");
  Sigma.setSymmetric(true);
}

int checkGaussianMoments(const string& tag, const CMatrix& samples,
                         const CMatrix& mu, const CMatrix& Sigma)
{
  int fail = 0;
  const unsigned int n = mu.getRows();
  for(unsigned int d = 0; d < n; d++)
  {
    vector<double> x(samples.getRows());
    double m = 0.0, v = 0.0;
    for(unsigned int i = 0; i < samples.getRows(); i++)
    {
      x[i] = samples.getVal(i, d);
      m += x[i];
    }
    m /= (double)samples.getRows();
    for(unsigned int i = 0; i < samples.getRows(); i++)
      v += (x[i] - m) * (x[i] - m);
    v /= (double)samples.getRows();
    const double essN = effectiveSampleSize(x);
    fail += checkMoment(tag + " mean[" + ndlstrutil::itoa(d) + "]",
                        m, mu.getVal(d), sqrt(Sigma.getVal(d, d) / essN));
    vector<double> x2(samples.getRows());
    for(unsigned int i = 0; i < samples.getRows(); i++)
      x2[i] = (x[i] - mu.getVal(d)) * (x[i] - mu.getVal(d));
    const double ess2 = effectiveSampleSize(x2);
    const double trueVar = Sigma.getVal(d, d);
    fail += checkMoment(tag + " var[" + ndlstrutil::itoa(d) + "]",
                        v, trueVar, sqrt(2.0 * trueVar * trueVar / ess2));
  }
  return fail;
}

void sampleMoments(const CMatrix& samples, vector<double>& mean, vector<double>& var)
{
  const unsigned int n = samples.getCols();
  const unsigned int S = samples.getRows();
  mean.assign(n, 0.0);
  var.assign(n, 0.0);
  for(unsigned int s = 0; s < S; s++)
    for(unsigned int i = 0; i < n; i++)
      mean[i] += samples.getVal(s, i);
  for(unsigned int i = 0; i < n; i++)
    mean[i] /= (double)S;
  for(unsigned int s = 0; s < S; s++)
    for(unsigned int i = 0; i < n; i++)
    {
      const double d = samples.getVal(s, i) - mean[i];
      var[i] += d * d;
    }
  for(unsigned int i = 0; i < n; i++)
    var[i] /= (double)S;
}

int checkAgreeBands(const string& tag,
                    const vector<double>& mA, const vector<double>& vA,
                    const vector<double>& mB, const vector<double>& vB,
                    double meanBand, double varBand)
{
  int fail = 0;
  double maxMean = 0.0, maxVar = 0.0;
  for(size_t i = 0; i < mA.size(); i++)
  {
    maxMean = max(maxMean, fabs(mA[i] - mB[i]));
    maxVar = max(maxVar, fabs(vA[i] - vB[i]));
  }
  if(maxMean > meanBand)
  {
    cout << "FAIL " << tag << " mean gap " << maxMean << " > " << meanBand << endl;
    fail++;
  }
  else
    cout << "PASS " << tag << " mean gap " << maxMean << " (band " << meanBand << ")" << endl;
  if(maxVar > varBand)
  {
    cout << "FAIL " << tag << " var gap " << maxVar << " > " << varBand << endl;
    fail++;
  }
  else
    cout << "PASS " << tag << " var gap " << maxVar << " (band " << varBand << ")" << endl;
  return fail;
}

} // namespace

int main()
{
  int fail = 0;

  // --- G1: Gaussian likelihood vs exact posterior (small 1-D regression). ---
  {
    const unsigned int n = 8;
    CMatrix X(n, 1), y(n, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      X.setVal(0.4 * i, i);
      y.setVal(sin(0.7 * i) - 0.2 * i, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.2);
    kern.setInverseWidth(1.5);
    const double sigma2 = 0.16;
    CGaussianNoise noise(&y);
    noise.setVariance(sigma2);
    noise.setBiasVal(0.0, 0);
    CNoiseLatentLogLik lik(noise, y);

    CMatrix K(n, n);
    kern.compute(K, X);
    CMatrix mu, Sigma;
    exactGaussianPosterior(K, y, sigma2, mu, Sigma);

    // Reasonable Xc: every other training input.
    CMatrix Xc(3, 1);
    Xc.setVal(X.getVal(1), 0);
    Xc.setVal(X.getVal(3), 1);
    Xc.setVal(X.getVal(6), 2);

    CControlVar cv(kern, X, Xc, lik, 0, 0, 42);
    CMatrix f0(n, 1);
    f0.zeros();
    cv.initialiseFromLatent(f0);
    for(unsigned int i = 0; i < 400; i++)
      cv.sweep();
    CMatrix S, ll;
    cv.sample(6000, 2, S, ll);
    fail += checkGaussianMoments("G1", S, mu, Sigma);
    cout << "G1 acceptRate=" << cv.acceptRate()
         << " residualTraceFraction=" << cv.residualTraceFraction()
         << " rank=" << cv.residualRank() << endl;
  }

  // --- G2: placement-invariance (same target, three Xc choices). ---
  {
    const unsigned int n = 6;
    CMatrix X(n, 1), y(n, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      X.setVal(0.5 * i, i);
      y.setVal(0.4 * i - 0.3, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(1.0);
    const double sigma2 = 0.25;
    CGaussianNoise noise(&y);
    noise.setVariance(sigma2);
    noise.setBiasVal(0.0, 0);
    CNoiseLatentLogLik lik(noise, y);

    CMatrix K(n, n);
    kern.compute(K, X);
    CMatrix mu, Sigma;
    exactGaussianPosterior(K, y, sigma2, mu, Sigma);

    auto runXc = [&](const CMatrix& Xc, const char* label, unsigned long seed,
                     unsigned int burn, unsigned int nSamp, unsigned int thin) {
      CControlVar cv(kern, X, Xc, lik, 0, 0, seed);
      CMatrix f0(n, 1);
      f0.zeros();
      cv.initialiseFromLatent(f0);
      for(unsigned int i = 0; i < burn; i++)
        cv.sweep();
      CMatrix S, ll;
      cv.sample(nSamp, thin, S, ll);
      fail += checkGaussianMoments(string("G2 ") + label, S, mu, Sigma);
      cout << "G2 " << label << " acceptRate=" << cv.acceptRate()
           << " G/tr=" << cv.residualTraceFraction()
           << " rank=" << cv.residualRank() << endl;
    };

    // (a) interior controls
    CMatrix XcGood(2, 1);
    XcGood.setVal(0.75, 0);
    XcGood.setVal(1.75, 1);
    runXc(XcGood, "good", 7, 500, 5000, 2);

    // (b) deliberately poor: M=1 at domain edge
    CMatrix XcPoor(1, 1);
    XcPoor.setVal(-2.0, 0);
    runXc(XcPoor, "poor-edge", 11, 800, 8000, 3);

    // (c) Xc ⊂ X → singular Σ (pivoted path)
    CMatrix XcSub(2, 1);
    XcSub.setVal(X.getVal(1), 0);
    XcSub.setVal(X.getVal(4), 1);
    runXc(XcSub, "subset", 13, 500, 5000, 2);
  }

  // --- G3: cross-check with ESS (probit / Poisson / Student-t). ---
  {
    auto runCross = [&](const char* name, unique_ptr<CNoise> noise,
                        const CMatrix& X, const CMatrix& y,
                        double kernVar, double invW,
                        double meanBand, double varBand) {
      CRbfKern kern(X);
      kern.setVariance(kernVar);
      kern.setInverseWidth(invW);
      CNoiseLatentLogLik lik(*noise, y);

      CMatrix K(X.getRows(), X.getRows());
      kern.compute(K, X);
      CMatrix U(X.getRows(), X.getRows());
      jitChol(U, K, 20);

      CEss ess(U, y, *noise, 0, 21);
      CMatrix f0(X.getRows(), 1);
      f0.zeros();
      ess.setState(f0);
      for(unsigned int i = 0; i < 400; i++)
        ess.step();
      CMatrix SEss, llEss;
      ess.sample(4000, SEss, llEss);

      CMatrix Xc(2, 1);
      Xc.setVal(X.getVal(0), 0);
      Xc.setVal(X.getVal(X.getRows() - 1), 1);
      CControlVar cv(kern, X, Xc, lik, 0, 0, 21);
      cv.initialiseFromLatent(f0);
      for(unsigned int i = 0; i < 400; i++)
        cv.sweep();
      CMatrix SCv, llCv;
      cv.sample(4000, 2, SCv, llCv);

      vector<double> mE, vE, mC, vC;
      sampleMoments(SEss, mE, vE);
      sampleMoments(SCv, mC, vC);
      fail += checkAgreeBands(string("G3 ") + name + " CV vs ESS",
                              mC, vC, mE, vE, meanBand, varBand);
    };

    {
      CMatrix X(6, 1), y(6, 1);
      for(unsigned int i = 0; i < 6; i++)
      {
        X.setVal(0.4 * i, i);
        y.setVal(i < 3 ? 0.0 : 1.0, i);
      }
      unique_ptr<CProbitNoise> pr(new CProbitNoise(&y));
      pr->setGpyMode(true);
      runCross("probit", unique_ptr<CNoise>(pr.release()), X, y, 1.0, 1.2, 0.35, 0.45);
    }
    {
      CMatrix X(6, 1), y(6, 1);
      for(unsigned int i = 0; i < 6; i++)
      {
        X.setVal(0.35 * i, i);
        y.setVal((double)((i + 1) % 3), i);
      }
      runCross("poisson", unique_ptr<CNoise>(new CPoissonNoise(&y)), X, y,
               0.8, 1.0, 0.45, 0.55);
    }
    {
      CMatrix X(6, 1), y(6, 1);
      for(unsigned int i = 0; i < 6; i++)
      {
        X.setVal(0.4 * i, i);
        y.setVal(0.3 * sin(0.8 * i), i);
      }
      unique_ptr<CStudentTNoise> st(new CStudentTNoise(&y));
      st->setVariance(0.5);
      st->setDegFree(5.0);
      runCross("student-t", unique_ptr<CNoise>(st.release()), X, y,
               1.0, 1.0, 0.4, 0.5);
    }
  }

  // --- G4: N=2 probit vs 2-D quadrature. ---
  {
    CMatrix X(2, 1);
    X.setVal(0.0, 0);
    X.setVal(1.0, 1);
    CMatrix y(2, 1);
    y.setVal(1.0, 0);
    y.setVal(0.0, 1);
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(1.0);
    CProbitNoise noise(&y);
    noise.setGpyMode(true);
    CNoiseLatentLogLik lik(noise, y);

    CMatrix K(2, 2);
    kern.compute(K, X);
    // Quadrature over f on a grid.
    const int nGrid = 81;
    const double fMin = -4.0, fMax = 4.0;
    const double df = (fMax - fMin) / (nGrid - 1);
    CMatrix U(2, 2);
    jitChol(U, K, 20);
    const double logDet = 2.0 * (log(U.getVal(0, 0)) + log(U.getVal(1, 1)));
    double Z = 0.0;
    double m0 = 0.0, m1 = 0.0, m00 = 0.0, m11 = 0.0, m01 = 0.0;
    CMatrix f(2, 1), scratch, hess(1, 1);
    for(int i = 0; i < nGrid; i++)
    {
      const double f0 = fMin + df * i;
      for(int j = 0; j < nGrid; j++)
      {
        const double f1 = fMin + df * j;
        f.setVal(f0, 0);
        f.setVal(f1, 1);
        // Prior N(0,K): solve U^T U α = f, logp = -0.5 (logdet + α·f) - log(2π)
        CMatrix alpha(2, 1);
        alpha.deepCopy(f);
        alpha.trsm(U, 1.0, "L", "U", "T", "N");
        alpha.trsm(U, 1.0, "L", "U", "N", "N");
        const double quad = alpha.getVal(0) * f0 + alpha.getVal(1) * f1;
        const double logPrior = -0.5 * (logDet + quad) - log(2.0 * M_PI);
        const double ll = essLogLikelihood(noise, y, f, scratch, hess);
        const double w = exp(logPrior + ll);
        Z += w;
        m0 += w * f0;
        m1 += w * f1;
        m00 += w * f0 * f0;
        m11 += w * f1 * f1;
        m01 += w * f0 * f1;
      }
    }
    const double cell = df * df;
    Z *= cell;
    m0 = m0 * cell / Z;
    m1 = m1 * cell / Z;
    m00 = m00 * cell / Z - m0 * m0;
    m11 = m11 * cell / Z - m1 * m1;

    CMatrix Xc(1, 1);
    Xc.setVal(0.5, 0);
    CControlVar cv(kern, X, Xc, lik, 0, 0, 3);
    CMatrix f0(2, 1);
    f0.zeros();
    cv.initialiseFromLatent(f0);
    for(unsigned int i = 0; i < 600; i++)
      cv.sweep();
    CMatrix S, ll;
    cv.sample(8000, 2, S, ll);

    CMatrix mu(2, 1), Sigma(2, 2);
    mu.setVal(m0, 0);
    mu.setVal(m1, 1);
    Sigma.setVal(m00, 0, 0);
    Sigma.setVal(m11, 1, 1);
    Sigma.setVal(0.0, 0, 1);
    Sigma.setVal(0.0, 1, 0);
    Sigma.setSymmetric(true);
    fail += checkGaussianMoments("G4 probit quad", S, mu, Sigma);
  }

  // --- G7 (partial): same seed → identical draws. ---
  {
    CMatrix X(4, 1), y(4, 1);
    for(unsigned int i = 0; i < 4; i++)
    {
      X.setVal(0.5 * i, i);
      y.setVal(0.2 * i, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(1.0);
    CGaussianNoise noise(&y);
    noise.setVariance(0.2);
    noise.setBiasVal(0.0, 0);
    CNoiseLatentLogLik lik(noise, y);
    CMatrix Xc(2, 1);
    Xc.setVal(0.25, 0);
    Xc.setVal(1.25, 1);

    auto run = [&](unsigned long seed) {
      CControlVar cv(kern, X, Xc, lik, 0, 0, seed);
      CMatrix f0(4, 1);
      f0.zeros();
      cv.initialiseFromLatent(f0);
      for(unsigned int i = 0; i < 20; i++)
        cv.sweep();
      CMatrix S, ll;
      cv.sample(5, 1, S, ll);
      return make_pair(S, ll);
    };
    auto a = run(99);
    auto b = run(99);
    bool same = a.first.maxAbsDiff(b.first) == 0.0
                && a.second.maxAbsDiff(b.second) == 0.0;
    if(!same)
    {
      cout << "FAIL G7 seed reproducibility" << endl;
      fail++;
    }
    else
      cout << "PASS G7 same seed identical draws" << endl;
  }

  // D>1 refusal.
  {
    CMatrix X(2, 1), y(2, 2), Xc(1, 1);
    X.zeros(); y.zeros(); Xc.zeros();
    CRbfKern kern(X);
    CGaussianNoise noise(&y);
    noise.setVariance(1.0);
    CNoiseLatentLogLik lik(noise, y);
    bool threw = false;
    try { CControlVar cv(kern, X, Xc, lik, 0, 0, 1); }
    catch(const ndlexceptions::Error& e)
    {
      threw = (e.getMessage().find("latentCols=1") != string::npos);
    }
    if(!threw)
    {
      cout << "FAIL expected D>1 refusal" << endl;
      fail++;
    }
    else
      cout << "PASS refuse D>1" << endl;
  }

  if(fail == 0)
    cout << "All testControlVar checks passed." << endl;
  else
    cout << fail << " testControlVar check(s) failed." << endl;
  return fail == 0 ? 0 : 1;
}
