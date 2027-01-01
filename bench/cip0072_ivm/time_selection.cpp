// CIP-0072: time IVM selection, or (with -DPPA) the E-steps of CPpa and CSparsePpa, which
// also call CNoise::getNuG. Build once against each version of libgp: see README.md.
// The last columns identify the result, to compare between versions.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "ndlutil.h"
#ifdef PPA // CIvm.h and CPpa.h cannot be included together
#include "CPpa.h"
#include "CSparsePpa.h"
#else
#include "CIvm.h"
#endif
#ifndef CRITERION // or EXPECTED, from Phase 2 on
#define CRITERION ENTROPY
#endif

static double seconds()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void makeData(CMatrix& X, CMatrix& y)
{
  X.randn();
  for(unsigned int i = 0; i < X.getRows(); i++)
    y.setVal(sin(2*X.getVal(i, 0)) + X.getVal(i, 1) > 0 ? 1 : -1, i, 0);
}
static void addKernels(CCmpndKern& k, const CMatrix& X)
{
  CRbfKern r(X);
  r.setLengthScale(0.7*sqrt((double)X.getCols()));
  CWhiteKern w(X);
  k.addKern(&r);
  k.addKern(&w);
}

int main()
{
  ndlutil::init_genrand(1UL);
#ifdef PPA
  printf("model       N    best E-step (ms)\n");
  {
    CMatrix X(1000, 2), y(1000, 1);
    makeData(X, y);
    CCmpndKern k(X);
    addKernels(k, X);
    CProbitNoise noise(&y);
    CPpa m(X, y, k, noise, 0);
    double best = 1e9;
    for(int r = 0; r < 20; r++)
    {
      const double t = seconds();
      m.eStep();
      best = fmin(best, seconds() - t);
    }
    printf("CPpa        1000  %8.3f   log likelihood %.12g\n", best*1e3, m.logLikelihood());
  }
  {
    CMatrix X(10000, 2), y(10000, 1);
    makeData(X, y);
    CCmpndKern k(X);
    addKernels(k, X);
    CProbitNoise noise(&y);
    CSparsePpa m(X, y, k, noise, CGp::DTC, 50, 1.0, 0);
    double best = 1e9;
    for(int r = 0; r < 20; r++)
    {
      const double t = seconds();
      m.eStep();
      best = fmin(best, seconds() - t);
    }
    printf("CSparsePpa 10000  %8.3f   bound %.12g\n", best*1e3, m.ppaBound());
  }
#else
  printf("  q    M  criterion  best select (ms)  active set   sum of |latent mean|\n");
  const unsigned int qs[] = {2, 20, 100}, Ms[] = {50, 500};
  for(unsigned int q : qs)
    for(unsigned int M : Ms)
    {
      CMatrix X(10000, q), y(10000, 1);
      makeData(X, y);
      CCmpndKern k(X);
      addKernels(k, X);
      double best = 1e9, sum = 0.0;
      unsigned long hash = 0;
      std::string name;
      for(int r = 0; r < (M == 50 ? 7 : 3); r++)
      {
        CProbitNoise noise(&y);
        noise.setGpyMode(true);
        CIvm m(&X, &y, &k, &noise, CIvm::CRITERION, M, 0);
        name = m.getTypeSelection();
        const double t = seconds();
        m.selectPoints();
        best = fmin(best, seconds() - t);
        hash = 0;
        for(unsigned int i = 0; i < M; i++)
          hash = (hash*31 + m.getActivePoint(i)) % 1000000007UL;
        CMatrix Xt(200, q), mu(200, 1), var(200, 1);
        for(unsigned int i = 0; i < 200; i++)
          Xt.copyRowRow(i, X, i);
        m.latentMeanVar(mu, var, Xt);
        sum = 0.0;
        for(unsigned int i = 0; i < 200; i++)
          sum += fabs(mu.getVal(i, 0));
      }
      printf("%3u %4u  %-9s  %10.1f        %-10lu   %.12g\n", q, M, name.c_str(), best*1e3, hash, sum);
      fflush(stdout);
    }
#endif
  return 0;
}
