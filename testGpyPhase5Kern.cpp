// CIP-004A Phase 5 unit tests: Integral, Integral_Limits, Multidimensional_Integral_Limits,
// DiffKern, IndependentOutputs, Hierarchical, MultioutputKern, MultioutputDerivativeKern.
#include <cmath>
#include <iostream>
#include <sstream>
#include <vector>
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

void checkFdGrad(CKern& k, const CMatrix& X, const CMatrix& cvGrd, double tol, const char* label, double eps = 1e-6)
{
  const unsigned int np = k.getNumParams();
  CMatrix g(1, np);
  k.getGradParams(g, X, cvGrd, false);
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
  // 1. Integral
  {
    CMatrix X(4, 1);
    X.setVal(0.3, 0, 0); X.setVal(1.1, 1, 0); X.setVal(2.4, 2, 0); X.setVal(0.7, 3, 0);
    CIntegralKern k(1);
    k.setVariance(1.4);
    k.setLengthscale(0.9);
    checkFdGrad(k, X, makeCovGrad(4), 1e-5, "Integral FD");
    checkStreamRoundTrip(k, X, "Integral stream");
  }

  // 2. Integral_Limits
  {
    CMatrix X(4, 2);
    X.setVal(1.0, 0, 0); X.setVal(0.2, 0, 1);
    X.setVal(2.1, 1, 0); X.setVal(0.8, 1, 1);
    X.setVal(3.0, 2, 0); X.setVal(1.5, 2, 1);
    X.setVal(1.6, 3, 0); X.setVal(0.5, 3, 1);
    CIntegralLimitsKern k(2);
    k.setVariance(1.3);
    k.setLengthscale(1.1);
    checkFdGrad(k, X, makeCovGrad(4), 1e-5, "Integral_Limits FD");
    checkStreamRoundTrip(k, X, "Integral_Limits stream");
  }

  // 3. Multidimensional_Integral_Limits
  {
    CMatrix X(3, 4);
    X.setVal(1.0, 0, 0); X.setVal(0.1, 0, 1); X.setVal(0.9, 0, 2); X.setVal(0.0, 0, 3);
    X.setVal(2.0, 1, 0); X.setVal(0.7, 1, 1); X.setVal(1.8, 1, 2); X.setVal(0.4, 1, 3);
    X.setVal(2.8, 2, 0); X.setVal(1.2, 2, 1); X.setVal(2.5, 2, 2); X.setVal(1.0, 2, 3);
    CMultiDimIntegralLimitsKern k(4);
    k.setVariance(1.2);
    k.setLengthscales({0.8, 1.4});
    checkFdGrad(k, X, makeCovGrad(3), 1e-5, "MultidimIntegralLimits FD");
    checkStreamRoundTrip(k, X, "MultidimIntegralLimits stream");
  }

  // 4. DiffKern
  {
    CMatrix X(4, 2);
    X.setVal(0.1, 0, 0); X.setVal(-0.2, 0, 1);
    X.setVal(0.8, 1, 0); X.setVal(0.5, 1, 1);
    X.setVal(-0.4, 2, 0); X.setVal(1.1, 2, 1);
    X.setVal(1.3, 3, 0); X.setVal(-0.7, 3, 1);
    CRbfKern base(2);
    base.setVariance(1.5);
    base.setInverseWidth(1.0 / (0.8 * 0.8));
    CDiffKern k(base, 0);
    checkFdGrad(k, X, makeCovGrad(4), 1e-2, "DiffKern FD", 1e-3);
    checkStreamRoundTrip(k, X, "DiffKern stream");
  }

  // 5. IndependentOutputs
  {
    CMatrix X(4, 2);
    X.setVal(0.2, 0, 0); X.setVal(0.0, 0, 1);
    X.setVal(1.1, 1, 0); X.setVal(0.0, 1, 1);
    X.setVal(0.5, 2, 0); X.setVal(1.0, 2, 1);
    X.setVal(1.7, 3, 0); X.setVal(1.0, 3, 1);
    CRbfKern k0(1), k1(1);
    k0.setVariance(1.2); k0.setInverseWidth(2.0);
    k1.setVariance(0.8); k1.setInverseWidth(0.5);
    CIndependentOutputsKern k({&k0, &k1});
    checkFdGrad(k, X, makeCovGrad(4), 1e-5, "IndependentOutputs FD");
    checkStreamRoundTrip(k, X, "IndependentOutputs stream");
  }

  // 6. Hierarchical
  {
    CMatrix X(4, 2);
    X.setVal(0.2, 0, 0); X.setVal(0.0, 0, 1);
    X.setVal(1.1, 1, 0); X.setVal(0.0, 1, 1);
    X.setVal(0.5, 2, 0); X.setVal(1.0, 2, 1);
    X.setVal(1.7, 3, 0); X.setVal(1.0, 3, 1);
    CRbfKern k0(1), k1(1);
    k0.setVariance(1.4); k0.setInverseWidth(0.7);
    k1.setVariance(0.7); k1.setInverseWidth(1.5);
    CHierarchicalKern k({&k0, &k1});
    checkFdGrad(k, X, makeCovGrad(4), 1e-5, "Hierarchical FD");
    checkStreamRoundTrip(k, X, "Hierarchical stream");
  }

  // 7. MultioutputKern
  {
    CMatrix X(4, 2);
    X.setVal(0.2, 0, 0); X.setVal(0.0, 0, 1);
    X.setVal(1.1, 1, 0); X.setVal(0.0, 1, 1);
    X.setVal(0.5, 2, 0); X.setVal(1.0, 2, 1);
    X.setVal(1.7, 3, 0); X.setVal(1.0, 3, 1);
    CRbfKern k0(1), k1(1);
    k0.setVariance(1.2); k0.setInverseWidth(1.3);
    k1.setVariance(0.7); k1.setInverseWidth(0.6);
    CMultioutputKern k({&k0, &k1});
    checkFdGrad(k, X, makeCovGrad(4), 1e-5, "MultioutputKern FD");
    checkStreamRoundTrip(k, X, "MultioutputKern stream");
  }

  // 8. MultioutputDerivativeKern
  {
    CMatrix X(4, 2);
    X.setVal(0.2, 0, 0); X.setVal(0.0, 0, 1);
    X.setVal(1.1, 1, 0); X.setVal(0.0, 1, 1);
    X.setVal(0.5, 2, 0); X.setVal(1.0, 2, 1);
    X.setVal(1.7, 3, 0); X.setVal(1.0, 3, 1);
    CRbfKern base(1);
    base.setVariance(1.4);
    base.setInverseWidth(1.0 / (0.9 * 0.9));
    CDiffKern dk(base, 0);
    CMultioutputDerivKern k({&base, &dk}, {0, 0});
    checkFdGrad(k, X, makeCovGrad(4), 1e-2, "MultioutputDerivKern FD", 1e-3);
    checkStreamRoundTrip(k, X, "MultioutputDerivKern stream");
  }

  if(gFail == 0)
  {
    std::cout << "testGpyPhase5Kern: all checks passed.\n";
    return 0;
  }
  std::cerr << "testGpyPhase5Kern: " << gFail << " failure(s).\n";
  return 1;
}
