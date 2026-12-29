#include "precBlas.h"
#include "lapack.h"
#include <algorithm>
#include <ctime>
#include <vector>

// Single-precision twins of the routines in lapack.h.
extern "C" {
void sgemm_(const char*, const char*, const int&, const int&, const int&, const float&,
            const float*, const int&, const float*, const int&, const float&, float*, const int&);
void ssyrk_(const char*, const char*, const int&, const int&, const float&, const float*,
            const int&, const float&, float*, const int&);
void strsm_(const char*, const char*, const char*, const char*, const int&, const int&,
            const float&, const float*, const int&, float*, const int&);
void strmm_(const char*, const char*, const char*, const char*, const int&, const int&,
            const float&, const float*, const int&, float*, const int&);
void ssymm_(const char*, const char*, const int&, const int&, const float&, const float*,
            const int&, const float*, const int&, const float&, float*, const int&);
void sgemv_(const char*, const int&, const int&, const float&, const float*, const int&,
            const float*, const int&, const float&, float*, const int&);
void spotrf_(const char*, const int&, float*, const int&, int&);
void spotri_(const char*, const int&, float*, const int&, int&);
void sgelqf_(const int&, const int&, float*, const int&, float*, float*, const int&, int&);
void sorglq_(const int&, const int&, const int&, float*, const int&, const float*, float*,
             const int&, int&);
}

namespace prec {

const char* const stageName[NSTAGE] = {"kernel", "solve", "product", "factor"};
State st = {};

double cpuMs()
{
  timespec t;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return 1e3 * t.tv_sec + 1e-6 * t.tv_nsec;
}

void clearCounts()
{
  for(int s = 0; s < NSTAGE; s++)
  {
    st.calls[s] = st.singleCalls[s] = 0;
    st.ms[s] = st.convertMs[s] = 0.0;
  }
}

void setSingle(bool kernel, bool solve, bool product, bool factor)
{
  st.single[KERNEL] = kernel;
  st.single[SOLVE] = solve;
  st.single[PRODUCT] = product;
  st.single[FACTOR] = factor;
}

void setDims(unsigned int M, unsigned int q)
{
  st.M = M;
  st.q = q;
}

}  // namespace prec

using namespace prec;

namespace {

const int BLOCK = 512;  // data points converted at a time, to stay in cache
typedef std::vector<float> Buf;

// A dimension that runs over data points.
bool isData(int d) { return d > 1 && d != (int)st.M && d != (int)st.q; }

// Counts and times one call.
struct Call
{
  Stage s;
  double t0;
  explicit Call(Stage stage) : s(stage), t0(cpuMs()) { st.calls[s]++; }
  ~Call() { st.ms[s] += cpuMs() - t0; }
  bool single()
  {
    if(st.single[s])
      st.singleCalls[s]++;
    return st.single[s];
  }
};

struct Convert
{
  Stage s;
  double t0;
  explicit Convert(Stage stage) : s(stage), t0(cpuMs()) {}
  ~Convert() { st.convertMs[s] += cpuMs() - t0; }
};

void toFloat(Buf& out, const double* A, int m, int n, int lda, Stage s)
{
  Convert c(s);
  out.resize((size_t)m * n);
  for(int j = 0; j < n; j++)
    for(int i = 0; i < m; i++)
      out[i + (size_t)j * m] = (float)A[i + (size_t)j * lda];
}

// C <- beta C + F, on the part of C that the routine references ('U', 'L' or 'A').
void addBack(double* C, const Buf& F, int m, int n, int ldc, double beta, char part, Stage s)
{
  Convert c(s);
  for(int j = 0; j < n; j++)
  {
    const int lo = part == 'L' ? j : 0, hi = part == 'U' ? std::min(j + 1, m) : m;
    double* cj = C + (size_t)j * ldc;
    const float* fj = F.data() + (size_t)j * m;
    if(beta == 0.0)
      for(int i = lo; i < hi; i++)
        cj[i] = fj[i];
    else
      for(int i = lo; i < hi; i++)
        cj[i] = beta * cj[i] + fj[i];
  }
}

bool upperCase(const char* c, char v) { return (*c & ~32) == v; }

}  // namespace

extern "C" {

void gpcprec_dgemm_(const char* ta, const char* tb, const int& m, const int& n, const int& k,
                    const double& alpha, const double* A, const int& lda, const double* B,
                    const int& ldb, const double& beta, double* C, const int& ldc)
{
  const Stage s = (k == (int)st.q && k != (int)st.M && m > 1 && n > 1) ? KERNEL
    : (isData(m) || isData(n) || isData(k)) ? PRODUCT : FACTOR;
  Call call(s);
  if(!call.single())
  {
    dgemm_(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return;
  }
  static Buf a, b, c;
  const bool na = upperCase(ta, 'N'), nb = upperCase(tb, 'N');
  if(isData(k))  // sum over data: single-precision blocks, accumulated in double
  {
    double scale = beta;
    for(int j = 0; j < k; j += BLOCK)
    {
      const int kb = std::min(BLOCK, k - j);
      const double* Aj = na ? A + (size_t)j * lda : A + j;
      const double* Bj = nb ? B + j : B + (size_t)j * ldb;
      const int ma = na ? m : kb, mb = nb ? kb : n;
      toFloat(a, Aj, ma, na ? kb : m, lda, s);
      toFloat(b, Bj, mb, nb ? n : kb, ldb, s);
      c.resize((size_t)m * n);
      sgemm_(ta, tb, m, n, kb, (float)alpha, a.data(), ma, b.data(), mb, 0.0f, c.data(), m);
      addBack(C, c, m, n, ldc, scale, 'A', s);
      scale = 1.0;
    }
    return;
  }
  const int ma = na ? m : k;
  toFloat(a, A, ma, na ? k : m, lda, s);
  for(int j = 0; j < n; j += BLOCK)
  {
    const int nn = std::min(BLOCK, n - j), mb = nb ? k : nn;
    toFloat(b, nb ? B + (size_t)j * ldb : B + j, mb, nb ? nn : k, ldb, s);
    c.resize((size_t)m * nn);
    sgemm_(ta, tb, m, nn, k, (float)alpha, a.data(), ma, b.data(), mb, 0.0f, c.data(), m);
    addBack(C + (size_t)j * ldc, c, m, nn, ldc, beta, 'A', s);
  }
}

void gpcprec_dsyrk_(const char* uplo, const char* trans, const int& n, const int& k,
                    const double& alpha, const double* A, const int& lda, const double& beta,
                    const double* C, const int& ldc)
{
  const Stage s = isData(k) || isData(n) ? PRODUCT : FACTOR;
  Call call(s);
  if(!call.single())
  {
    dsyrk_(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
    return;
  }
  static Buf a, c;
  const bool nt = upperCase(trans, 'N');
  double scale = beta;
  for(int j = 0; j < k; j += BLOCK)
  {
    const int kb = std::min(BLOCK, k - j), ma = nt ? n : kb;
    toFloat(a, nt ? A + (size_t)j * lda : A + j, ma, nt ? kb : n, lda, s);
    c.resize((size_t)n * n);
    ssyrk_(uplo, trans, n, kb, (float)alpha, a.data(), ma, 0.0f, c.data(), n);
    // lapack.h declares C const, but dsyrk writes to it.
    addBack(const_cast<double*>(C), c, n, n, ldc, scale, upperCase(uplo, 'U') ? 'U' : 'L', s);
    scale = 1.0;
  }
}

void gpcprec_dsymm_(const char* side, const char* uplo, const int& m, const int& n,
                    const double& alpha, const double* A, const int& lda, const double* B,
                    const int& ldb, const double& beta, double* C, const int& ldc)
{
  const Stage s = isData(m) || isData(n) ? PRODUCT : FACTOR;
  Call call(s);
  if(!call.single())
  {
    dsymm_(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
    return;
  }
  static Buf a, b, c;
  const bool left = upperCase(side, 'L');
  const int na = left ? m : n;
  toFloat(a, A, na, na, lda, s);
  const int step = left ? BLOCK : n;
  for(int j = 0; j < n; j += step)
  {
    const int nn = std::min(step, n - j);
    toFloat(b, B + (size_t)j * ldb, m, nn, ldb, s);
    c.resize((size_t)m * nn);
    ssymm_(side, uplo, m, nn, (float)alpha, a.data(), na, b.data(), m, 0.0f, c.data(), m);
    addBack(C + (size_t)j * ldc, c, m, nn, ldc, beta, 'A', s);
  }
}

static void triangular(bool solve, const char* side, const char* uplo, const char* trans,
                       const char* diag, const int& m, const int& n, const double& alpha,
                       const double* A, const int& lda, double* B, const int& ldb)
{
  // Triangle with a block of data points: the solve stage. M x M or a vector: factor.
  const Stage s = isData(m) || isData(n) ? (solve ? SOLVE : PRODUCT) : FACTOR;
  Call call(s);
  if(!call.single())
  {
    (solve ? dtrsm_ : dtrmm_)(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
    return;
  }
  static Buf a, b;
  const bool left = upperCase(side, 'L');
  const int na = left ? m : n, step = left ? BLOCK : n;
  toFloat(a, A, na, na, lda, s);
  for(int j = 0; j < n; j += step)
  {
    const int nn = std::min(step, n - j);
    double* Bj = B + (size_t)j * ldb;
    toFloat(b, Bj, m, nn, ldb, s);
    (solve ? strsm_ : strmm_)(side, uplo, trans, diag, m, nn, (float)alpha, a.data(), na, b.data(), m);
    addBack(Bj, b, m, nn, ldb, 0.0, 'A', s);
  }
}

void gpcprec_dtrsm_(const char* side, const char* uplo, const char* trans, const char* diag,
                    const int& m, const int& n, const double& alpha, const double* A,
                    const int& lda, double* B, const int& ldb)
{
  triangular(true, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

void gpcprec_dtrmm_(const char* side, const char* uplo, const char* trans, const char* diag,
                    const int& m, const int& n, const double& alpha, const double* A,
                    const int& lda, double* B, const int& ldb)
{
  triangular(false, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

void gpcprec_dgemv_(const char* trans, const int& m, const int& n, const double& alpha,
                    const double* A, const int& lda, const double* x, const int& incx,
                    const double& beta, double* y, const int& incy)
{
  const Stage s = isData(m) || isData(n) ? PRODUCT : FACTOR;
  Call call(s);
  if(!call.single())
  {
    dgemv_(trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
    return;
  }
  static Buf a, xf, yf;
  const bool nt = upperCase(trans, 'N');
  const int nx = nt ? n : m, ny = nt ? m : n;
  toFloat(a, A, m, n, lda, s);
  toFloat(xf, x, 1, nx, incx, s);
  yf.resize(ny);
  sgemv_(trans, m, n, (float)alpha, a.data(), m, xf.data(), 1, 0.0f, yf.data(), 1);
  addBack(y, yf, 1, ny, incy, beta, 'A', s);
}

void gpcprec_dpotrf_(const char* uplo, const int& n, double* A, const int& lda, int& info)
{
  Call call(FACTOR);
  if(!call.single())
  {
    dpotrf_(uplo, n, A, lda, info);
    return;
  }
  static Buf a;
  toFloat(a, A, n, n, lda, FACTOR);
  spotrf_(uplo, n, a.data(), n, info);
  addBack(A, a, n, n, lda, 0.0, 'A', FACTOR);
}

void gpcprec_dpotri_(const char* uplo, const int& n, double* A, const int& lda, int& info)
{
  Call call(FACTOR);
  if(!call.single())
  {
    dpotri_(uplo, n, A, lda, info);
    return;
  }
  static Buf a;
  toFloat(a, A, n, n, lda, FACTOR);
  spotri_(uplo, n, a.data(), n, info);
  addBack(A, a, n, n, lda, 0.0, 'A', FACTOR);
}

void gpcprec_dgelqf_(const int& m, const int& n, double* A, const int& lda, double* tau,
                     double* work, const int& lwork, int& info)
{
  if(lwork == -1)  // workspace query; the double answer is large enough for both
  {
    dgelqf_(m, n, A, lda, tau, work, lwork, info);
    return;
  }
  Call call(FACTOR);
  if(!call.single())
  {
    dgelqf_(m, n, A, lda, tau, work, lwork, info);
    return;
  }
  static Buf a, t, w;
  toFloat(a, A, m, n, lda, FACTOR);
  t.resize(std::min(m, n));
  w.resize(lwork);
  sgelqf_(m, n, a.data(), m, t.data(), w.data(), lwork, info);
  addBack(A, a, m, n, lda, 0.0, 'A', FACTOR);
  std::copy(t.begin(), t.end(), tau);
}

void gpcprec_dorglq_(const int& m, const int& n, const int& k, double* A, const int& lda,
                     const double* tau, double* work, const int& lwork, int& info)
{
  if(lwork == -1)
  {
    dorglq_(m, n, k, A, lda, tau, work, lwork, info);
    return;
  }
  Call call(FACTOR);
  if(!call.single())
  {
    dorglq_(m, n, k, A, lda, tau, work, lwork, info);
    return;
  }
  static Buf a, t, w;
  toFloat(a, A, m, n, lda, FACTOR);
  toFloat(t, tau, k, 1, k, FACTOR);
  w.resize(lwork);
  sorglq_(m, n, k, a.data(), m, t.data(), w.data(), lwork, info);
  addBack(A, a, m, n, lda, 0.0, 'A', FACTOR);
}

}  // extern "C"
