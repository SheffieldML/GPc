/* CIP-0068 Phase 0: the collapsed DTCVAR bound and its exact derivatives, written
 * independently of GPc. Plain loops, no BLAS, forward-mode dual numbers, in long double
 * (80-bit on x86; the same as double on Apple Silicon). */
#ifndef PRECREFERENCE_H
#define PRECREFERENCE_H
#include "CMatrix.h"
#include <cmath>
#include <vector>

typedef long double Real;

struct Dual
{
  Real v, d;
  Dual(Real a = 0, Real b = 0) : v(a), d(b) {}
};
inline Dual operator+(Dual a, Dual b) { return Dual(a.v + b.v, a.d + b.d); }
inline Dual operator-(Dual a, Dual b) { return Dual(a.v - b.v, a.d - b.d); }
inline Dual operator-(Dual a) { return Dual(-a.v, -a.d); }
inline Dual operator*(Dual a, Dual b) { return Dual(a.v * b.v, a.d * b.v + a.v * b.d); }
inline Dual operator/(Dual a, Dual b) { const Real q = a.v / b.v; return Dual(q, (a.d - q * b.d) / b.v); }
inline Dual exp(Dual a) { const Real e = std::exp(a.v); return Dual(e, e * a.d); }
inline Dual log(Dual a) { return Dual(std::log(a.v), a.d / a.v); }
inline Dual sqrt(Dual a) { const Real s = std::sqrt(a.v); return Dual(s, s > 0 ? a.d / (2 * s) : 0); }

// Seeds: 0 and 1 the raw kernel parameters, 2 beta, 3 + i + j*M the entry Z(i, j).
template <class Tr>
Dual referenceBound(const CMatrix& X, const CMatrix& Y, const CMatrix& Z, double p0, double p1,
                    double beta, unsigned int seed)
{
  const unsigned int N = X.getRows(), M = Z.getRows(), q = X.getCols();
  const Dual a(p0, seed == 0), b(p1, seed == 1), be(beta, seed == 2);
  std::vector<Dual> z(M * q), L(M * M), C(M * M), A(M * N), Ay(M);
  for(unsigned int i = 0; i < M * q; i++)
    z[i] = Dual(Z.getVals()[i], seed == 3 + i);
  auto kern = [&](unsigned int i, bool dat, unsigned int j) {
    Dual r2;
    for(unsigned int d = 0; d < q; d++)
    {
      const Dual e = z[i + d * M] - (dat ? Dual(X.getVal(j, d)) : z[j + d * M]);
      r2 = r2 + e * e;
    }
    return Tr::template k<Dual>(r2, a, b);
  };
  auto chol = [&](std::vector<Dual>& S) {  // lower, in place, row-major
    for(unsigned int i = 0; i < M; i++)
      for(unsigned int j = 0; j <= i; j++)
      {
        Dual s = S[i * M + j];
        for(unsigned int k = 0; k < j; k++)
          s = s - S[i * M + k] * S[j * M + k];
        S[i * M + j] = i == j ? sqrt(s) : s / S[j * M + j];
      }
  };
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j <= i; j++)
      L[i * M + j] = kern(i, false, j);
  chol(L);
  Dual trace, yy;
  for(unsigned int n = 0; n < N; n++)
  {
    Dual* c = &A[(size_t)n * M];
    const Dual y(Y.getVal(n, 0));
    yy = yy + y * y;
    for(unsigned int i = 0; i < M; i++)
    {
      Dual s = kern(i, true, n);
      for(unsigned int k = 0; k < i; k++)
        s = s - L[i * M + k] * c[k];
      c[i] = s / L[i * M + i];
      trace = trace + c[i] * c[i];
      Ay[i] = Ay[i] + c[i] * y;
      for(unsigned int k = 0; k <= i; k++)
        C[i * M + k] = C[i * M + k] + c[i] * c[k];
    }
  }
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j <= i; j++)
      C[i * M + j] = be * C[i * M + j] + Dual(i == j);
  chol(C);
  Dual logdet, quad;
  for(unsigned int i = 0; i < M; i++)
  {
    Dual s = Ay[i];
    for(unsigned int k = 0; k < i; k++)
      s = s - C[i * M + k] * Ay[k];
    Ay[i] = s / C[i * M + i];
    logdet = logdet + log(C[i * M + i]);
    quad = quad + Ay[i] * Ay[i];
  }
  const Real twoPi = 2 * 3.141592653589793238462643383279502884L;
  const Dual half(0.5L), n((Real)N);
  return half * n * log(be / Dual(twoPi)) - logdet - half * be * yy + half * be * be * quad
    - half * be * (n * b - trace);
}
#endif
