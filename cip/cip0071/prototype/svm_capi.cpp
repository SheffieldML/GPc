// CIP-0071 prototype: C entry points for compare_svc.py (ctypes).
#include "svm_smo.h"
#include <memory>

static std::unique_ptr<CKern> makeKern(int type, int q, double var, double ell)
{
  if(type == 0)
  {
    std::unique_ptr<CRbfKern> k(new CRbfKern(q));
    k->setVariance(var); k->setLengthScale(ell);
    return k;
  }
  std::unique_ptr<CMatern32Kern> k(new CMatern32Kern(q));
  k->setParam(ell, 0); k->setParam(var, 1);
  return k;
}
static void fill(CMatrix& M, const double* x)
{
  std::copy(x, x + (size_t)M.getRows()*M.getCols(), M.getVals());
}
extern "C" {
// X is column-ordered, n x q. y is +1/-1.
int gpc_svm_fit(const double* x, int n, int q, const double* y, int type, double var, double ell,
                double C, double tol, double cacheMb, int shrink, int fast,
                double* alpha, double* rho, double* stats)
{
  try
  {
    CMatrix X(n, q);
    fill(X, x);
    std::unique_ptr<CKern> k = makeKern(type, q, var, ell);
    Smo s(*k, X, y, C, tol, cacheMb, shrink != 0, fast != 0);
    s.solve(alpha, rho, reinterpret_cast<Stats*>(stats));
    return 0;
  }
  catch(...) { return 1; }
}
// f = K(Xtest, SV) coef - rho, in blocks through the library's bulk compute.
int gpc_svm_decision(const double* xt, int nt, const double* sv, int m, int q, const double* coef,
                     double rho, int type, double var, double ell, double* f)
{
  try
  {
    std::unique_ptr<CKern> k = makeKern(type, q, var, ell);
    CMatrix S(m, q);
    fill(S, sv);
    const int B = 256, one = 1;
    for(int s = 0; s < nt; s += B)
    {
      const int b = std::min(B, nt - s);
      CMatrix T(b, q), K(b, m);
      for(int d = 0; d < q; d++)
        for(int i = 0; i < b; i++) T.setVal(xt[s + i + (size_t)d*nt], i, d);
      k->compute(K, T, S);
      const double a = 1.0, z = 0.0;
      svm_dgemv("N", &b, &m, &a, K.getVals(), &b, coef, &one, &z, f + s, &one);
      for(int i = 0; i < b; i++) f[s + i] -= rho;
    }
    return 0;
  }
  catch(...) { return 1; }
}
}
