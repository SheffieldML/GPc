// CIP-004A Phase 6 unit tests: ODE_UY, ODE_UYC, ODE_st, ODE_t.
#include <cmath>
#include <iostream>
#include <sstream>
#include "CKern.h"

namespace {

int gFail = 0;

void checkNear(double a, double b, double tol, const char* label)
{
  if(std::fabs(a - b) > tol)
  {
    std::cerr << "FAIL [" << label << "]: got " << a << " expected " << b
              << " diff=" << std::fabs(a - b) << " tol=" << tol << "\n";
    gFail++;
  }
}

void checkFdGrad(CKern& k, const CMatrix& X, const CMatrix& cvGrd, double tol, const char* label)
{
  const unsigned int np = k.getNumParams();
  CMatrix g(1, np);
  k.getGradParams(g, X, cvGrd, false);
  const double eps = 1e-6;
  for(unsigned int p = 0; p < np; p++)
  {
    double orig = k.getParam(p);
    k.setParam(orig + eps, p);
    CMatrix Kp(X.getRows(), X.getRows());
    k.compute(Kp, X);
    k.setParam(orig - eps, p);
    CMatrix Km(X.getRows(), X.getRows());
    k.compute(Km, X);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int i = 0; i < X.getRows(); i++)
      for(unsigned int j = 0; j < X.getRows(); j++)
        fd += cvGrd.getVal(i, j) * (Kp.getVal(i, j) - Km.getVal(i, j)) / (2.0 * eps);
    checkNear(g.getVal(0, p), fd, tol, label);
  }
}

void checkStreamRoundTrip(const CKern& k, const CMatrix& X, const char* label)
{
  std::stringstream ss;
  k.toStream(ss);
  std::unique_ptr<CKern> k2(readKernFromStream(ss));
  CMatrix K1(X.getRows(), X.getRows()), K2(X.getRows(), X.getRows());
  k.compute(K1, X);
  k2->compute(K2, X);
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X.getRows(); j++)
      checkNear(K2.getVal(i, j), K1.getVal(i, j), 1e-10, label);
}

CMatrix makeCovGrad(unsigned int n)
{
  CMatrix cg(n, n);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      cg.setVal(0.1 * static_cast<double>((i + 1) * (j + 2)) - 0.3, i, j);
  return cg;
}

} // namespace

int main()
{
  CMatrix X2(4, 2);
  X2.setVal(0.2, 0, 0); X2.setVal(0.0, 0, 1);
  X2.setVal(1.3, 1, 0); X2.setVal(0.0, 1, 1);
  X2.setVal(0.7, 2, 0); X2.setVal(1.0, 2, 1);
  X2.setVal(2.1, 3, 0); X2.setVal(1.0, 3, 1);

  // 1. ODE_UY
  {
    COdeUyKern k(2);
    k.setParam(1.2, 0); k.setParam(2.5, 1); k.setParam(0.8, 2); k.setParam(1.4, 3);
    checkFdGrad(k, X2, makeCovGrad(4), 1e-5, "ODE_UY FD");
    checkStreamRoundTrip(k, X2, "ODE_UY stream");
  }

  // 2. ODE_UYC
  {
    COdeUycKern k(2);
    k.setParam(1.2, 0); k.setParam(2.5, 1); k.setParam(0.8, 2); k.setParam(1.4, 3); k.setParam(0.6, 4);
    checkFdGrad(k, X2, makeCovGrad(4), 1e-5, "ODE_UYC FD");
    checkStreamRoundTrip(k, X2, "ODE_UYC stream");
  }

  // 3. ODE_st
  {
    CMatrix X3(4, 3);
    X3.setVal(0.2, 0, 0); X3.setVal(0.5, 0, 1); X3.setVal(0.0, 0, 2);
    X3.setVal(1.3, 1, 0); X3.setVal(-0.4, 1, 1); X3.setVal(0.0, 1, 2);
    X3.setVal(0.7, 2, 0); X3.setVal(0.9, 2, 1); X3.setVal(1.0, 2, 2);
    X3.setVal(2.1, 3, 0); X3.setVal(0.1, 3, 1); X3.setVal(1.0, 3, 2);
    COdeStKern k(3);
    k.setParam(0.9, 0); k.setParam(1.3, 1); k.setParam(0.7, 2);
    k.setParam(1.6, 3); k.setParam(2.4, 4); k.setParam(1.1, 5); k.setParam(1.8, 6);
    checkFdGrad(k, X3, makeCovGrad(4), 1e-5, "ODE_st FD");
    checkStreamRoundTrip(k, X3, "ODE_st stream");
  }

  // 4. ODE_t
  {
    COdeTKern k(2);
    k.setParam(1.0, 0); k.setParam(1.0, 1);
    k.setParam(2.2, 2); k.setParam(1.3, 3); k.setParam(0.8, 4);
    checkFdGrad(k, X2, makeCovGrad(4), 1e-5, "ODE_t FD");
    checkStreamRoundTrip(k, X2, "ODE_t stream");
  }

  if(gFail == 0)
  {
    std::cout << "testGpyPhase6Kern: all checks passed.\n";
    return 0;
  }
  std::cerr << "testGpyPhase6Kern: " << gFail << " failure(s).\n";
  return 1;
}
