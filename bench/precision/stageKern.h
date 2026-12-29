/* CIP-0068 Phase 0: stationary kernels whose cross-covariance K_uf can be evaluated in
 * single precision, distances included, and whose K_uu can carry a fixed jitter. */
#ifndef STAGEKERN_H
#define STAGEKERN_H
#include "CKern.h"
#include "precBlas.h"
#include <cmath>
#include <vector>

extern "C" void sgemm_(const char*, const char*, const int&, const int&, const int&,
                       const float&, const float*, const int&, const float*, const int&,
                       const float&, float*, const int&);

struct RbfTraits
{
  typedef CRbfKern Base;
  // p0, p1: raw parameters (inverse width, variance); r2 is the unscaled distance.
  template <class T> static T k(T r2, T p0, T p1) { using std::exp; return p1 * exp(T(-0.5) * p0 * r2); }
  static double p0(double ell) { return 1.0 / (ell * ell); }
  static double ell(double p0) { return 1.0 / std::sqrt(p0); }
  static const char* name() { return "rbf"; }
};

struct Matern32Traits
{
  typedef CMatern32Kern Base;
  template <class T> static T k(T r2, T p0, T p1)
  {
    using std::exp;
    using std::sqrt;
    const T r = sqrt(T(3.0) * r2) / p0;
    return p1 * (T(1.0) + r) * exp(-r);
  }
  static double p0(double ell) { return ell; }
  static double ell(double p0) { return p0; }
  static const char* name() { return "matern32"; }
};

template <class Tr>
class StageKern : public Tr::Base
{
 public:
  typedef typename Tr::Base Base;
  explicit StageKern(const CMatrix& X) : Base(X), jitter(0.0), wastedMs(0.0), bound(0)
  { this->bindStationaryWork(&own); }
  StageKern(const StageKern& k) : Base(k), jitter(k.jitter), wastedMs(0.0), bound(0)
  { this->bindStationaryWork(&own); }
  StageKern* clone() const override { return new StageKern(*this); }

  void bindStationaryWork(CStationaryWork* w) override
  {
    bound = w ? w : &own;
    Base::bindStationaryWork(bound);
  }

  using Base::compute;
  void compute(CMatrix& K, const CMatrix& X) const override
  {
    // K_uu stays in double under every policy: only K_uf is the kernel stage. Its
    // distances also go through GEMM, so switch the redirection off here.
    const bool on = prec::st.single[prec::KERNEL];
    prec::st.single[prec::KERNEL] = false;
    const prec::State before = prec::st;
    Base::compute(K, X);
    prec::st = before;
    prec::st.single[prec::KERNEL] = on;
    if(jitter > 0.0)
      K.addDiag(jitter);
  }

  void compute(CMatrix& K, const CMatrix& X, const CMatrix& X2) const override
  {
    using namespace prec;
    // The GEMM inside belongs to this stage, so keep its own count out of the totals.
    const double nested0 = st.ms[KERNEL];
    const unsigned long calls0 = st.calls[KERNEL], single0 = st.singleCalls[KERNEL];
    const bool on = st.single[KERNEL];
    st.single[KERNEL] = false;
    const double t0 = cpuMs();
    Base::compute(K, X, X2);
    const double t1 = cpuMs();
    st.single[KERNEL] = on;
    st.ms[KERNEL] = nested0;
    st.calls[KERNEL] = calls0 + 1;
    st.singleCalls[KERNEL] = single0 + (on ? 1 : 0);
    if(!on)
    {
      st.ms[KERNEL] += t1 - t0;
      return;
    }
    wastedMs += t1 - t0;  // double evaluation, needed only to mark the workspace valid
    const int n = X.getRows(), m = X2.getRows(), q = X.getCols();
    static std::vector<float> a, b, r2, k, na, nb;
    a.resize((size_t)n * q); b.resize((size_t)m * q);
    r2.resize((size_t)n * m); k.resize((size_t)n * m);
    na.assign(n, 0.0f); nb.assign(m, 0.0f);
    for(int d = 0; d < q; d++)
    {
      for(int i = 0; i < n; i++)
      { a[i + (size_t)d * n] = (float)X.getVal(i, d); na[i] += a[i + (size_t)d * n] * a[i + (size_t)d * n]; }
      for(int j = 0; j < m; j++)
      { b[j + (size_t)d * m] = (float)X2.getVal(j, d); nb[j] += b[j + (size_t)d * m] * b[j + (size_t)d * m]; }
    }
    sgemm_("N", "T", n, m, q, -2.0f, a.data(), n, b.data(), m, 0.0f, r2.data(), n);
    const float p0 = (float)this->getParam(0), p1 = (float)this->getParam(1);
    for(int j = 0; j < m; j++)
      for(int i = 0; i < n; i++)
      {
        float& r = r2[i + (size_t)j * n];
        r += na[i] + nb[j];
        if(r < 0.0f) r = 0.0f;
        k[i + (size_t)j * n] = Tr::k(r, p0, p1);
      }
    const double t2 = cpuMs();
    double *K0 = K.getVals(), *w0 = bound->kRect.getVals(), *d0 = bound->r2Rect.getVals();
    for(size_t i = 0; i < k.size(); i++)
    {
      K0[i] = w0[i] = k[i];
      d0[i] = r2[i];  // gradients read the same values
    }
    const double t3 = cpuMs();
    st.ms[KERNEL] += t3 - t1;
    st.convertMs[KERNEL] += t3 - t2;
  }

  double jitter;            // added to the diagonal of K_uu
  mutable double wastedMs;  // to subtract when timing a single-precision kernel

 private:
  CStationaryWork own;
  CStationaryWork* bound;
};
#endif
