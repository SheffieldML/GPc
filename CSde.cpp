/* CIP-004B: SDE discretisation utilities and exact Markov sde_* kernels. */
#include "CSde.h"
#include "ndlutil.h"
#include <complex>
#include <limits>

using namespace std;

namespace {

void set1(CMatrix& M, double v00)
{
  M.resize(1, 1);
  M.setVal(v00, 0, 0);
}

void set2(CMatrix& M, double a00, double a01, double a10, double a11)
{
  M.resize(2, 2);
  M.setVal(a00, 0, 0); M.setVal(a01, 0, 1);
  M.setVal(a10, 1, 0); M.setVal(a11, 1, 1);
}

void set3(CMatrix& M,
          double a00, double a01, double a02,
          double a10, double a11, double a12,
          double a20, double a21, double a22)
{
  M.resize(3, 3);
  M.setVal(a00, 0, 0); M.setVal(a01, 0, 1); M.setVal(a02, 0, 2);
  M.setVal(a10, 1, 0); M.setVal(a11, 1, 1); M.setVal(a12, 1, 2);
  M.setVal(a20, 2, 0); M.setVal(a21, 2, 1); M.setVal(a22, 2, 2);
}

} // namespace

void CKern::sdeStateSpace(CSdeState& /*out*/) const
{
  throw ndlexceptions::NotImplementedError(
      "SDE / state-space representation is not implemented for kernel type '" + getType() + "'");
}

namespace ndlsde {

void matrixExponential(const CMatrix& F, CMatrix& expF)
{
  DIMENSIONMATCH(F.isSquare());
  const unsigned int n = F.getRows();
  // Scaling-and-squaring with Padé (3,3) approximant.
  // ||F||_1 for scaling.
  double norm1 = 0.0;
  for(unsigned int j = 0; j < n; j++)
  {
    double col = 0.0;
    for(unsigned int i = 0; i < n; i++)
      col += std::fabs(F.getVal(i, j));
    if(col > norm1) norm1 = col;
  }
  int s = 0;
  if(norm1 > 0.5)
    s = static_cast<int>(std::ceil(std::log(norm1 / 0.5) / std::log(2.0)));
  if(s < 0) s = 0;

  CMatrix A(n, n);
  A.deepCopy(F);
  if(s > 0)
  {
    const double scale = std::ldexp(1.0, -s);
    A.scale(scale);
  }

  // Padé (3,3): R = (U+V)^{-1}(U-V) wait — standard form
  // N = sum_{k=0}^{3} c_k A^k, D = sum_{k=0}^{3} (-1)^k c_k A^k
  // c = [1, 1/2, 1/10, 1/120]
  CMatrix I(n, n); I.eye();
  CMatrix A2(n, n); A2.gemm(A, A, 1.0, 0.0, "n", "n");
  CMatrix A3(n, n); A3.gemm(A2, A, 1.0, 0.0, "n", "n");

  const double c0 = 1.0;
  const double c1 = 0.5;
  const double c2 = 1.0 / 10.0;
  const double c3 = 1.0 / 120.0;

  CMatrix U(n, n); U.zeros();
  U.axpy(I, c0);
  U.axpy(A, c1);
  U.axpy(A2, c2);
  U.axpy(A3, c3);

  CMatrix V(n, n); V.zeros();
  V.axpy(I, c0);
  V.axpy(A, -c1);
  V.axpy(A2, c2);
  V.axpy(A3, -c3);

  // exp ≈ V^{-1} U
  CMatrix Vinv(V);
  Vinv.inv();
  expF.resize(n, n);
  expF.gemm(Vinv, U, 1.0, 0.0, "n", "n");

  for(int i = 0; i < s; i++)
  {
    CMatrix sq(n, n);
    sq.gemm(expF, expF, 1.0, 0.0, "n", "n");
    expF.deepCopy(sq);
  }
}

namespace {

void symmetriseInPlace(CMatrix& M)
{
  const unsigned int n = M.getRows();
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = i + 1; j < n; j++)
    {
      double s = 0.5 * (M.getVal(i, j) + M.getVal(j, i));
      M.setVal(s, i, j);
      M.setVal(s, j, i);
    }
}

} // namespace

void discretiseStationary(const CSdeState& cont, double dt, CMatrix& A, CMatrix& Q)
{
  BOUNDCHECK(dt >= 0.0);
  const unsigned int n = cont.F.getRows();
  if(dt == 0.0)
  {
    A.resize(n, n); A.eye();
    Q.resize(n, n); Q.zeros();
    return;
  }
  CMatrix Fdt(cont.F);
  Fdt.scale(dt);
  matrixExponential(Fdt, A);
  // Q = Pinf - A Pinf A^T
  CMatrix AP(n, n);
  AP.gemm(A, cont.Pinf, 1.0, 0.0, "n", "n");
  CMatrix APA(n, n);
  APA.gemm(AP, A, 1.0, 0.0, "n", "t");
  Q.deepCopy(cont.Pinf);
  Q.axpy(APA, -1.0);
  symmetriseInPlace(Q);
}

void discretiseStationaryGrad(const CSdeState& cont, double dt,
                              CMatrix& A, CMatrix& Q,
                              std::vector<CMatrix>& dA,
                              std::vector<CMatrix>& dQ)
{
  BOUNDCHECK(dt >= 0.0);
  const unsigned int n = cont.F.getRows();
  const unsigned int nP = cont.dF.size();
  dA.assign(nP, CMatrix(n, n));
  dQ.assign(nP, CMatrix(n, n));
  for(unsigned int p = 0; p < nP; p++)
  {
    dA[p].zeros();
    dQ[p].zeros();
  }

  if(dt == 0.0)
  {
    A.resize(n, n); A.eye();
    Q.resize(n, n); Q.zeros();
    return;
  }

  // A and Q without needing p==0 special case from GPy.
  discretiseStationary(cont, dt, A, Q);

  // Augmented expm: FF = [[F, 0], [dF, F]], AA = exp(FF dt), dA = AA[n:, :n].
  const unsigned int n2 = 2 * n;
  CMatrix FF(n2, n2);
  for(unsigned int p = 0; p < nP; p++)
  {
    FF.zeros();
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
      {
        FF.setVal(cont.F.getVal(i, j), i, j);
        FF.setVal(cont.dF[p].getVal(i, j), n + i, j);
        FF.setVal(cont.F.getVal(i, j), n + i, n + j);
      }
    FF.scale(dt);
    CMatrix AA(n2, n2);
    matrixExponential(FF, AA);
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
        dA[p].setVal(AA.getVal(n + i, j), i, j);

    // dQ = dPinf - dA Pinf A^T - A dPinf A^T - A Pinf dA^T
    CMatrix tmp(n, n);
    tmp.gemm(dA[p], cont.Pinf, 1.0, 0.0, "n", "n");
    CMatrix dAPinfAt(n, n);
    dAPinfAt.gemm(tmp, A, 1.0, 0.0, "n", "t");

    CMatrix AdP(n, n);
    AdP.gemm(A, cont.dPinf[p], 1.0, 0.0, "n", "n");
    CMatrix AdPAt(n, n);
    AdPAt.gemm(AdP, A, 1.0, 0.0, "n", "t");

    dQ[p].deepCopy(cont.dPinf[p]);
    dQ[p].axpy(dAPinfAt, -1.0);
    dQ[p].axpy(AdPAt, -1.0);
    // - (dA Pinf A^T)^T = - A Pinf dA^T
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
        dQ[p].setVal(dQ[p].getVal(i, j) - dAPinfAt.getVal(j, i), i, j);
    symmetriseInPlace(dQ[p]);
  }
}

void continuousLyapunov(const CMatrix& F, const CMatrix& L, const CMatrix& Qc, CMatrix& P)
{
  // Solve vec(F P + P F^T) = -vec(L Qc L^T) via dense n^2 system.
  DIMENSIONMATCH(F.isSquare());
  const unsigned int n = F.getRows();
  CMatrix LQ(n, L.getCols());
  LQ.gemm(L, Qc, 1.0, 0.0, "n", "n");
  CMatrix RHS(n, n);
  RHS.gemm(LQ, L, 1.0, 0.0, "n", "t");
  RHS.scale(-1.0);

  const unsigned int N = n * n;
  CMatrix A(N, N); A.zeros();
  CMatrix b(N, 1);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      b.setVal(RHS.getVal(i, j), i * n + j, 0);

  // Kronecker: (I ⊗ F) + (F ⊗ I) with row-major vec.
  // (I ⊗ F): for each block (j,k), contribute F to rows of column j when k==j... 
  // Using column-major style matching CMatrix storage: index = i + j*n? 
  // CMatrix is row-major in setVal(i,j). Use idx = i*n + j.
  CMatrix I(n, n); I.eye();
  for(unsigned int p = 0; p < n; p++)
    for(unsigned int q = 0; q < n; q++)
    {
      const unsigned int row = p * n + q;
      for(unsigned int r = 0; r < n; r++)
      {
        // F P term: sum_r F(p,r) P(r,q) → column of P is q
        A.setVal(A.getVal(row, r * n + q) + F.getVal(p, r), row, r * n + q);
        // P F^T term: sum_r P(p,r) F(q,r) → F^T(r,q)=F(q,r)
        A.setVal(A.getVal(row, p * n + r) + F.getVal(q, r), row, p * n + r);
      }
    }
  CMatrix x(b);
  // Solve A x = b with LU via sysv on a square copy — use inv for small n.
  CMatrix Ainv(A);
  Ainv.inv();
  x.gemm(Ainv, b, 1.0, 0.0, "n", "n");
  P.resize(n, n);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      P.setVal(x.getVal(i * n + j, 0), i, j);
}

} // namespace ndlsde

// ---- Exact Markov wrappers ----

void CSdeExpKern::_markSde() { setType("sde_exp"); setName("sde Exponential"); }
CSdeExpKern::CSdeExpKern() : CExpKern() { _markSde(); }
CSdeExpKern::CSdeExpKern(unsigned int inDim) : CExpKern(inDim) { _markSde(); }
CSdeExpKern::CSdeExpKern(const CMatrix& X) : CExpKern(X) { _markSde(); }
CSdeExpKern::CSdeExpKern(const CSdeExpKern& kern) : CExpKern(kern) { _markSde(); }

void CSdeExpKern::sdeStateSpace(CSdeState& out) const
{
  // GPy sde_Exponential with lengthscale = 1/inverseWidth (CExp scaleFactor).
  const double w = getParam(0);       // inverseWidth
  const double variance = getParam(1);
  BOUNDCHECK(w > 0.0);
  const double lengthscale = 1.0 / w;

  set1(out.F, -1.0 / lengthscale);
  set1(out.L, 1.0);
  set1(out.Qc, 2.0 * variance / lengthscale);
  set1(out.H, 1.0);
  set1(out.Pinf, variance);
  out.P0.deepCopy(out.Pinf);

  out.resizeDerivs(2, 1, 1);
  // p0 = inverseWidth = w = 1/\ell : F=-w, dF/dw=-1; Qc=2 v w, dQc/dw=2v; Pinf independent of w
  out.dF[0].setVal(-1.0, 0, 0);
  out.dQc[0].setVal(2.0 * variance, 0, 0);
  // p1 = variance
  out.dQc[1].setVal(2.0 / lengthscale, 0, 0);
  out.dPinf[1].setVal(1.0, 0, 0);
  out.dP0[1].deepCopy(out.dPinf[1]);
}

void CSdeMatern32Kern::_markSde() { setType("sde_matern32"); setName("sde Matern 3/2"); }
CSdeMatern32Kern::CSdeMatern32Kern() : CMatern32Kern() { _markSde(); }
CSdeMatern32Kern::CSdeMatern32Kern(unsigned int inDim) : CMatern32Kern(inDim) { _markSde(); }
CSdeMatern32Kern::CSdeMatern32Kern(const CMatrix& X) : CMatern32Kern(X) { _markSde(); }
CSdeMatern32Kern::CSdeMatern32Kern(const CSdeMatern32Kern& kern) : CMatern32Kern(kern) { _markSde(); }

void CSdeMatern32Kern::sdeStateSpace(CSdeState& out) const
{
  const double lengthscale = getParam(0);
  const double variance = getParam(1);
  BOUNDCHECK(lengthscale > 0.0);
  const double foo = std::sqrt(3.0) / lengthscale;

  set2(out.F, 0.0, 1.0, -(foo * foo), -2.0 * foo);
  out.L.resize(2, 1); out.L.zeros(); out.L.setVal(1.0, 1, 0);
  set1(out.Qc, 12.0 * std::sqrt(3.0) / (lengthscale * lengthscale * lengthscale) * variance);
  out.H.resize(1, 2); out.H.zeros(); out.H.setVal(1.0, 0, 0);
  set2(out.Pinf, variance, 0.0, 0.0, 3.0 * variance / (lengthscale * lengthscale));
  out.P0.deepCopy(out.Pinf);

  out.resizeDerivs(2, 2, 1);
  // p0 = lengthscale (GPy dFlengthscale / dQclengthscale / dPinflengthscale)
  set2(out.dF[0], 0.0, 0.0, 6.0 / (lengthscale * lengthscale * lengthscale),
       2.0 * std::sqrt(3.0) / (lengthscale * lengthscale));
  out.dQc[0].setVal(-3.0 * 12.0 * std::sqrt(3.0) / (lengthscale * lengthscale * lengthscale * lengthscale) * variance, 0, 0);
  set2(out.dPinf[0], 0.0, 0.0, 0.0, -6.0 * variance / (lengthscale * lengthscale * lengthscale));
  out.dP0[0].deepCopy(out.dPinf[0]);
  // p1 = variance
  out.dQc[1].setVal(12.0 * std::sqrt(3.0) / (lengthscale * lengthscale * lengthscale), 0, 0);
  set2(out.dPinf[1], 1.0, 0.0, 0.0, 3.0 / (lengthscale * lengthscale));
  out.dP0[1].deepCopy(out.dPinf[1]);
}

void CSdeMatern52Kern::_markSde() { setType("sde_matern52"); setName("sde Matern 5/2"); }
CSdeMatern52Kern::CSdeMatern52Kern() : CMatern52Kern() { _markSde(); }
CSdeMatern52Kern::CSdeMatern52Kern(unsigned int inDim) : CMatern52Kern(inDim) { _markSde(); }
CSdeMatern52Kern::CSdeMatern52Kern(const CMatrix& X) : CMatern52Kern(X) { _markSde(); }
CSdeMatern52Kern::CSdeMatern52Kern(const CSdeMatern52Kern& kern) : CMatern52Kern(kern) { _markSde(); }

void CSdeMatern52Kern::sdeStateSpace(CSdeState& out) const
{
  const double lengthscale = getParam(0);
  const double variance = getParam(1);
  BOUNDCHECK(lengthscale > 0.0);
  const double lamda = std::sqrt(5.0) / lengthscale;
  const double kappa = 5.0 / 3.0 * variance / (lengthscale * lengthscale);

  set3(out.F,
       0.0, 1.0, 0.0,
       0.0, 0.0, 1.0,
       -(lamda * lamda * lamda), -3.0 * lamda * lamda, -3.0 * lamda);
  out.L.resize(3, 1); out.L.zeros(); out.L.setVal(1.0, 2, 0);
  set1(out.Qc, variance * 400.0 * std::sqrt(5.0) / 3.0 / std::pow(lengthscale, 5.0));
  out.H.resize(1, 3); out.H.zeros(); out.H.setVal(1.0, 0, 0);
  set3(out.Pinf,
       variance, 0.0, -kappa,
       0.0, kappa, 0.0,
       -kappa, 0.0, 25.0 * variance / std::pow(lengthscale, 4.0));
  out.P0.deepCopy(out.Pinf);

  out.resizeDerivs(2, 3, 1);
  // p0 = lengthscale
  set3(out.dF[0],
       0.0, 0.0, 0.0,
       0.0, 0.0, 0.0,
       15.0 * std::sqrt(5.0) / std::pow(lengthscale, 4.0),
       30.0 / std::pow(lengthscale, 3.0),
       3.0 * std::sqrt(5.0) / (lengthscale * lengthscale));
  out.dQc[0].setVal(-variance * 2000.0 * std::sqrt(5.0) / 3.0 / std::pow(lengthscale, 6.0), 0, 0);
  {
    const double kappa2 = -2.0 * kappa / lengthscale;
    set3(out.dPinf[0],
         0.0, 0.0, -kappa2,
         0.0, kappa2, 0.0,
         -kappa2, 0.0, -100.0 * variance / std::pow(lengthscale, 5.0));
  }
  out.dP0[0].deepCopy(out.dPinf[0]);
  // p1 = variance
  out.dQc[1].setVal(400.0 * std::sqrt(5.0) / 3.0 / std::pow(lengthscale, 5.0), 0, 0);
  for(unsigned int i = 0; i < 3; i++)
    for(unsigned int j = 0; j < 3; j++)
      out.dPinf[1].setVal(out.Pinf.getVal(i, j) / variance, i, j);
  out.dP0[1].deepCopy(out.dPinf[1]);
}

void CSdeWhiteKern::_markSde() { setType("sde_white"); setName("sde White"); }
CSdeWhiteKern::CSdeWhiteKern() : CWhiteKern() { _markSde(); }
CSdeWhiteKern::CSdeWhiteKern(unsigned int inDim) : CWhiteKern(inDim) { _markSde(); }
CSdeWhiteKern::CSdeWhiteKern(const CMatrix& X) : CWhiteKern(X) { _markSde(); }
CSdeWhiteKern::CSdeWhiteKern(const CSdeWhiteKern& kern) : CWhiteKern(kern) { _markSde(); }

void CSdeWhiteKern::sdeStateSpace(CSdeState& out) const
{
  const double variance = getParam(0);
  set1(out.F, -std::numeric_limits<double>::infinity());
  set1(out.L, 1.0);
  set1(out.Qc, variance);
  set1(out.H, 1.0);
  set1(out.Pinf, variance);
  out.P0.deepCopy(out.Pinf);
  out.resizeDerivs(1, 1, 1);
  out.dQc[0].setVal(1.0, 0, 0);
  out.dPinf[0].setVal(1.0, 0, 0);
  out.dP0[0].deepCopy(out.dPinf[0]);
}

void CSdeBiasKern::_markSde() { setType("sde_bias"); setName("sde Bias"); }
CSdeBiasKern::CSdeBiasKern() : CBiasKern() { _markSde(); }
CSdeBiasKern::CSdeBiasKern(unsigned int inDim) : CBiasKern(inDim) { _markSde(); }
CSdeBiasKern::CSdeBiasKern(const CMatrix& X) : CBiasKern(X) { _markSde(); }
CSdeBiasKern::CSdeBiasKern(const CSdeBiasKern& kern) : CBiasKern(kern) { _markSde(); }

void CSdeBiasKern::sdeStateSpace(CSdeState& out) const
{
  const double variance = getParam(0);
  set1(out.F, 0.0);
  set1(out.L, 1.0);
  set1(out.Qc, 0.0);
  set1(out.H, 1.0);
  set1(out.Pinf, 0.0);
  set1(out.P0, variance);
  out.resizeDerivs(1, 1, 1);
  out.dP0[0].setVal(1.0, 0, 0);
}

void CSdeBrownianKern::_markSde() { setType("sde_brownian"); setName("sde Brownian"); }
CSdeBrownianKern::CSdeBrownianKern() : CBrownianKern() { _markSde(); }
CSdeBrownianKern::CSdeBrownianKern(unsigned int inDim) : CBrownianKern(inDim) { _markSde(); }
CSdeBrownianKern::CSdeBrownianKern(const CMatrix& X) : CBrownianKern(X) { _markSde(); }
CSdeBrownianKern::CSdeBrownianKern(const CSdeBrownianKern& kern) : CBrownianKern(kern) { _markSde(); }

void CSdeBrownianKern::sdeStateSpace(CSdeState& out) const
{
  const double variance = getParam(0);
  // Match GPy sde_Brownian exactly (including the unusual L/Pinf layout).
  set2(out.F, 0.0, 1.0, 0.0, 0.0);
  out.L.resize(2, 1); out.L.zeros(); out.L.setVal(1.0, 0, 0);
  set1(out.Qc, variance);
  out.H.resize(1, 2); out.H.zeros(); out.H.setVal(1.0, 0, 0);
  set2(out.Pinf, 0.0, -0.5 * variance, -0.5 * variance, 0.0);
  set2(out.P0, 0.0, 0.0, 0.0, 0.0);
  out.resizeDerivs(1, 2, 1);
  out.dQc[0].setVal(1.0, 0, 0);
  set2(out.dPinf[0], 0.0, -0.5, -0.5, 0.0);
}

void CSdeLinKern::_markSde() { setType("sde_lin"); setName("sde Linear"); }
CSdeLinKern::CSdeLinKern() : CLinKern(), t0(0.0) { _markSde(); }
CSdeLinKern::CSdeLinKern(unsigned int inDim) : CLinKern(inDim), t0(0.0) { _markSde(); }
CSdeLinKern::CSdeLinKern(const CMatrix& X) : CLinKern(X), t0(0.0)
{
  _markSde();
  BOUNDCHECK(X.getCols() >= 1);
  double mn = X.getVal(0, 0);
  for(unsigned int i = 1; i < X.getRows(); i++)
  {
    const double v = X.getVal(i, 0);
    if(v < mn) mn = v;
  }
  t0 = mn;
}
CSdeLinKern::CSdeLinKern(const CSdeLinKern& kern) : CLinKern(kern), t0(kern.t0) { _markSde(); }

void CSdeLinKern::sdeStateSpace(CSdeState& out) const
{
  const double variance = getParam(0);
  set2(out.F, 0.0, 1.0, 0.0, 0.0);
  out.L.resize(2, 1); out.L.zeros(); out.L.setVal(1.0, 1, 0);
  set1(out.Qc, 0.0);
  out.H.resize(1, 2); out.H.zeros(); out.H.setVal(1.0, 0, 0);
  set2(out.Pinf, 0.0, 0.0, 0.0, 0.0);
  set2(out.P0, t0 * t0 * variance, t0 * variance, t0 * variance, variance);
  out.resizeDerivs(1, 2, 1);
  set2(out.dP0[0], t0 * t0, t0, t0, 1.0);
}

void CSdeLinKern::writeParamsToStream(ostream& out) const
{
  CKern::writeParamsToStream(out);
  writeToStream(out, "t0", t0);
}

void CSdeLinKern::readParamsFromStream(istream& in)
{
  CKern::readParamsFromStream(in);
  t0 = readDoubleFromStream(in, "t0");
  _markSde();
}

// --- Phase 3 helpers: composition, poly roots, approx kernels ---

namespace {

unsigned long factorialUL(unsigned int n)
{
  unsigned long f = 1;
  for(unsigned int i = 2; i <= n; i++) f *= i;
  return f;
}

void blockDiagPlace(CMatrix& dest, const CMatrix& src, unsigned int row0, unsigned int col0)
{
  for(unsigned int i = 0; i < src.getRows(); i++)
    for(unsigned int j = 0; j < src.getCols(); j++)
      dest.setVal(src.getVal(i, j), row0 + i, col0 + j);
}

void kronecker(const CMatrix& A, const CMatrix& B, CMatrix& C)
{
  const unsigned int ra = A.getRows(), ca = A.getCols();
  const unsigned int rb = B.getRows(), cb = B.getCols();
  C.resize(ra * rb, ca * cb);
  for(unsigned int i = 0; i < ra; i++)
    for(unsigned int j = 0; j < ca; j++)
      for(unsigned int k = 0; k < rb; k++)
        for(unsigned int l = 0; l < cb; l++)
          C.setVal(A.getVal(i, j) * B.getVal(k, l), i * rb + k, j * cb + l);
}

// Durand–Kerner roots for monic polynomial given high→low coeffs (c[0]=leading).
void polyRoots(const std::vector<double>& c, std::vector<std::complex<double> >& roots)
{
  const unsigned int deg = static_cast<unsigned int>(c.size()) - 1;
  BOUNDCHECK(deg >= 1);
  BOUNDCHECK(std::fabs(c[0]) > 0.0);
  // Normalise to monic
  std::vector<double> a(deg + 1);
  for(unsigned int i = 0; i <= deg; i++) a[i] = c[i] / c[0];

  roots.resize(deg);
  const double pi = M_PI;
  for(unsigned int i = 0; i < deg; i++)
  {
    const double ang = 2.0 * pi * static_cast<double>(i) / static_cast<double>(deg);
    roots[i] = std::polar(1.0, ang);
  }

  for(int iter = 0; iter < 200; iter++)
  {
    double maxStep = 0.0;
    for(unsigned int i = 0; i < deg; i++)
    {
      std::complex<double> p = a[0];
      for(unsigned int k = 1; k <= deg; k++)
        p = p * roots[i] + a[k];
      std::complex<double> den(1.0, 0.0);
      for(unsigned int j = 0; j < deg; j++)
        if(j != i) den *= (roots[i] - roots[j]);
      if(std::abs(den) < 1e-30) continue;
      const std::complex<double> step = p / den;
      roots[i] -= step;
      maxStep = std::max(maxStep, std::abs(step));
    }
    if(maxStep < 1e-14) break;
  }
}

// Coefficients of monic poly with given roots: (z-r0)(z-r1)... → high→low.
void polyFromRoots(const std::vector<std::complex<double> >& roots, std::vector<double>& coeffs)
{
  const unsigned int n = static_cast<unsigned int>(roots.size());
  std::vector<std::complex<double> > c(1, std::complex<double>(1.0, 0.0));
  for(unsigned int i = 0; i < n; i++)
  {
    std::vector<std::complex<double> > next(c.size() + 1, std::complex<double>(0.0, 0.0));
    for(unsigned int k = 0; k < c.size(); k++)
    {
      next[k] += c[k];
      next[k + 1] -= c[k] * roots[i];
    }
    c.swap(next);
  }
  coeffs.resize(c.size());
  for(unsigned int i = 0; i < c.size(); i++)
    coeffs[i] = c[i].real(); // roots come in conj pairs → real coeffs
}

void seriesCoeffPeriodic(int m, double lengthScale, double magnSigma2,
                         std::vector<double>& coeffs, std::vector<double>& coeffs_dl)
{
  // GPy seriescoeff(..., true_covariance=False) via modified Bessel I_nu.
  coeffs.resize(static_cast<unsigned int>(m) + 1);
  coeffs_dl.resize(static_cast<unsigned int>(m) + 1);
  const double invLs2 = 1.0 / (lengthScale * lengthScale);
  const double expTerm = std::exp(-invLs2);
  for(int j = 0; j <= m; j++)
    coeffs[static_cast<unsigned int>(j)] = 2.0 * magnSigma2 * expTerm * std::cyl_bessel_i(static_cast<double>(j), invLs2);
  coeffs[0] *= 0.5;

  if(m >= 1)
  {
    for(int j = 1; j <= m; j++)
    {
      const double Ivjm1 = std::cyl_bessel_i(static_cast<double>(j - 1), invLs2);
      const double Ivj = std::cyl_bessel_i(static_cast<double>(j), invLs2);
      coeffs_dl[static_cast<unsigned int>(j)] =
          magnSigma2 * std::pow(lengthScale, -3.0) * expTerm
          * (-4.0 * Ivjm1 + 4.0 * (1.0 + static_cast<double>(j) * lengthScale * lengthScale) * Ivj);
    }
  }
  {
    const double I0 = std::cyl_bessel_i(0.0, invLs2);
    const double I1 = std::cyl_bessel_i(1.0, invLs2);
    coeffs_dl[0] = magnSigma2 * std::pow(lengthScale, -3.0) * expTerm * (2.0 * I0 - 2.0 * I1);
  }
}

} // namespace

namespace ndlsde {

void composeAdditive(const std::vector<CSdeState>& parts, CSdeState& out)
{
  BOUNDCHECK(!parts.empty());
  unsigned int n = 0, nq = 0, nd = 0;
  for(size_t i = 0; i < parts.size(); i++)
  {
    n += parts[i].F.getRows();
    nq += parts[i].Qc.getRows();
    nd += static_cast<unsigned int>(parts[i].dF.size());
  }
  out.F.resize(n, n); out.F.zeros();
  out.L.resize(n, nq); out.L.zeros();
  out.Qc.resize(nq, nq); out.Qc.zeros();
  out.H.resize(1, n); out.H.zeros();
  out.Pinf.resize(n, n); out.Pinf.zeros();
  out.P0.resize(n, n); out.P0.zeros();
  out.resizeDerivs(nd, n, nq);

  unsigned int r = 0, rq = 0, pd = 0;
  for(size_t p = 0; p < parts.size(); p++)
  {
    const CSdeState& s = parts[p];
    const unsigned int ni = s.F.getRows();
    const unsigned int nqi = s.Qc.getRows();
    const unsigned int ndi = static_cast<unsigned int>(s.dF.size());
    blockDiagPlace(out.F, s.F, r, r);
    blockDiagPlace(out.L, s.L, r, rq);
    blockDiagPlace(out.Qc, s.Qc, rq, rq);
    for(unsigned int j = 0; j < ni; j++)
      out.H.setVal(s.H.getVal(0, j), 0, r + j);
    blockDiagPlace(out.Pinf, s.Pinf, r, r);
    blockDiagPlace(out.P0, s.P0, r, r);
    for(unsigned int d = 0; d < ndi; d++)
    {
      blockDiagPlace(out.dF[pd + d], s.dF[d], r, r);
      blockDiagPlace(out.dQc[pd + d], s.dQc[d], rq, rq);
      blockDiagPlace(out.dPinf[pd + d], s.dPinf[d], r, r);
      blockDiagPlace(out.dP0[pd + d], s.dP0[d], r, r);
    }
    r += ni;
    rq += nqi;
    pd += ndi;
  }
}

void composeMultiplicative(const std::vector<CSdeState>& parts,
                           const std::vector<bool>& periodicParts,
                           CSdeState& out)
{
  BOUNDCHECK(!parts.empty());
  BOUNDCHECK(periodicParts.size() == parts.size());

  // Start from identity 1×1 blocks as in GPy Prod.sde
  CMatrix F(1, 1); F.setVal(0.0, 0, 0);
  CMatrix L(1, 1); L.setVal(1.0, 0, 0);
  CMatrix Qc(1, 1); Qc.setVal(1.0, 0, 0);
  CMatrix H(1, 1); H.setVal(1.0, 0, 0);
  CMatrix Pinf(1, 1); Pinf.setVal(1.0, 0, 0);
  CMatrix P0(1, 1); P0.setVal(1.0, 0, 0);
  std::vector<CMatrix> dF, dQc, dPinf, dP0;

  for(size_t p = 0; p < parts.size(); p++)
  {
    CSdeState s = parts[p];
    CMatrix Qct = s.Qc;
    std::vector<CMatrix> dQct = s.dQc;
    if(periodicParts[p])
    {
      Qct.deepCopy(s.Pinf);
      dQct = s.dPinf;
    }
    const unsigned int nA = F.getRows();
    const unsigned int nB = s.F.getRows();
    const unsigned int nParamA = static_cast<unsigned int>(dF.size());
    const unsigned int nParamB = static_cast<unsigned int>(s.dF.size());

    // dF ← kron-sum derivatives
    std::vector<CMatrix> dFnew(nParamA + nParamB, CMatrix(nA * nB, nA * nB));
    for(unsigned int k = 0; k < nParamA + nParamB; k++) dFnew[k].zeros();
    CMatrix I_B(nB, nB); I_B.eye();
    CMatrix I_A(nA, nA); I_A.eye();
    for(unsigned int k = 0; k < nParamA; k++)
      kronecker(dF[k], I_B, dFnew[k]);
    for(unsigned int k = 0; k < nParamB; k++)
      kronecker(I_A, s.dF[k], dFnew[nParamA + k]);

    auto dKronProd = [&](const CMatrix& A, const std::vector<CMatrix>& dA,
                         const CMatrix& B, const std::vector<CMatrix>& dB,
                         std::vector<CMatrix>& dC) {
      const unsigned int nPA = static_cast<unsigned int>(dA.size());
      const unsigned int nPB = static_cast<unsigned int>(dB.size());
      dC.assign(nPA + nPB, CMatrix(A.getRows() * B.getRows(), A.getCols() * B.getCols()));
      for(unsigned int k = 0; k < nPA + nPB; k++) dC[k].zeros();
      for(unsigned int k = 0; k < nPA; k++)
        kronecker(dA[k], B, dC[k]);
      for(unsigned int k = 0; k < nPB; k++)
        kronecker(A, dB[k], dC[nPA + k]);
    };

    std::vector<CMatrix> dQcNew, dPinfNew, dP0New;
    dKronProd(Qc, dQc, Qct, dQct, dQcNew);
    dKronProd(Pinf, dPinf, s.Pinf, s.dPinf, dPinfNew);
    dKronProd(P0, dP0, s.P0, s.dP0, dP0New);

    // F ← kron(F, I) + kron(I, Ft)
    CMatrix F1, F2, Fnew;
    kronecker(F, I_B, F1);
    kronecker(I_A, s.F, F2);
    Fnew.deepCopy(F1);
    Fnew.axpy(F2, 1.0);

    CMatrix Lnew, Qcnew, Hnew, PinfNew, P0New;
    kronecker(L, s.L, Lnew);
    kronecker(Qc, Qct, Qcnew);
    kronecker(H, s.H, Hnew);
    kronecker(Pinf, s.Pinf, PinfNew);
    kronecker(P0, s.P0, P0New);

    F.deepCopy(Fnew);
    L.deepCopy(Lnew);
    Qc.deepCopy(Qcnew);
    H.deepCopy(Hnew);
    Pinf.deepCopy(PinfNew);
    P0.deepCopy(P0New);
    dF.swap(dFnew);
    dQc.swap(dQcNew);
    dPinf.swap(dPinfNew);
    dP0.swap(dP0New);
  }

  out.F.deepCopy(F);
  out.L.deepCopy(L);
  out.Qc.deepCopy(Qc);
  out.H.deepCopy(H);
  out.Pinf.deepCopy(Pinf);
  out.P0.deepCopy(P0);
  out.dF = dF;
  out.dQc = dQc;
  out.dPinf = dPinf;
  out.dP0 = dP0;
}

} // namespace ndlsde

bool CCmpndKern::hasSdeRepresentation() const
{
  if(getNumKerns() == 0) return false;
  for(unsigned int i = 0; i < getNumKerns(); i++)
    if(!getComponent(i)->hasSdeRepresentation()) return false;
  return true;
}

void CCmpndKern::sdeStateSpace(CSdeState& out) const
{
  if(!hasSdeRepresentation())
    throw ndlexceptions::NotImplementedError(
        "CCmpndKern SDE requires every component to have an SDE representation");
  std::vector<CSdeState> parts(getNumKerns());
  for(unsigned int i = 0; i < getNumKerns(); i++)
    getComponent(i)->sdeStateSpace(parts[i]);
  ndlsde::composeAdditive(parts, out);
}

bool CTensorKern::hasSdeRepresentation() const
{
  if(getNumKerns() == 0) return false;
  for(unsigned int i = 0; i < getNumKerns(); i++)
    if(!getComponent(i)->hasSdeRepresentation()) return false;
  return true;
}

void CTensorKern::sdeStateSpace(CSdeState& out) const
{
  if(!hasSdeRepresentation())
    throw ndlexceptions::NotImplementedError(
        "CTensorKern SDE requires every component to have an SDE representation");
  std::vector<CSdeState> parts(getNumKerns());
  std::vector<bool> periodic(getNumKerns(), false);
  for(unsigned int i = 0; i < getNumKerns(); i++)
  {
    getComponent(i)->sdeStateSpace(parts[i]);
    const string t = getComponent(i)->getType();
    periodic[i] = (t == "sde_stdperiodic" || t == "stdperiodic");
  }
  ndlsde::composeMultiplicative(parts, periodic, out);
}

// --- CSdeRbfKern ---

void CSdeRbfKern::_markSde()
{
  setType("sde_rbf");
  setName("sde RBF");
}
CSdeRbfKern::CSdeRbfKern() : CRbfKern(), approxOrder(6) { _markSde(); }
CSdeRbfKern::CSdeRbfKern(unsigned int inDim) : CRbfKern(inDim), approxOrder(6) { _markSde(); }
CSdeRbfKern::CSdeRbfKern(const CMatrix& X) : CRbfKern(X), approxOrder(6) { _markSde(); }
CSdeRbfKern::CSdeRbfKern(const CSdeRbfKern& kern) : CRbfKern(kern), approxOrder(kern.approxOrder) { _markSde(); }

void CSdeRbfKern::sdeStateSpace(CSdeState& out) const
{
  const int N = (approxOrder > 0) ? approxOrder : 6;
  const double lengthscale = getLengthScale(); // 1/sqrt(inverseWidth)
  const double variance = getParam(1);
  const double inverseWidth = getParam(0);
  BOUNDCHECK(lengthscale > 0.0);
  const double kappa = 1.0 / (2.0 * lengthscale * lengthscale);
  const unsigned long fn = factorialUL(static_cast<unsigned int>(N));

  set1(out.Qc, variance * std::sqrt(M_PI / kappa) * static_cast<double>(fn)
                   * std::pow(4.0 * kappa, static_cast<double>(N)));

  // Polynomial coeffs high→low, degree 2N
  std::vector<double> pp1(static_cast<unsigned int>(2 * N + 1), 0.0);
  for(int n = 0; n <= N; n++)
  {
    const double coef = static_cast<double>(fn)
                        * std::pow(4.0 * kappa, static_cast<double>(N - n))
                        / static_cast<double>(factorialUL(static_cast<unsigned int>(n)))
                        * ((n % 2 == 0) ? 1.0 : -1.0);
    pp1[static_cast<unsigned int>(2 * (N - n))] = coef;
  }

  std::vector<std::complex<double> > roots;
  polyRoots(pp1, roots);
  std::vector<std::complex<double> > negRoots;
  for(size_t i = 0; i < roots.size(); i++)
    if(std::round(roots[i].real() * 1e6) / 1e6 < 0.0)
      negRoots.push_back(roots[i]);
  BOUNDCHECK(negRoots.size() == static_cast<size_t>(N));

  std::vector<double> aa;
  polyFromRoots(negRoots, aa); // size N+1, monic

  out.F.resize(static_cast<unsigned int>(N), static_cast<unsigned int>(N));
  out.F.zeros();
  for(int i = 0; i < N - 1; i++)
    out.F.setVal(1.0, static_cast<unsigned int>(i), static_cast<unsigned int>(i + 1));
  // GPy: F[-1,:] = -aa[-1:0:-1] with aa = poly1d(roots).coeffs (high→low).
  // aa[-1:0:-1] = [aN, aN-1, ..., a1] ⇒ F[-1,j] = -aa[N-j].
  for(int j = 0; j < N; j++)
    out.F.setVal(-aa[static_cast<unsigned int>(N - j)],
                 static_cast<unsigned int>(N - 1), static_cast<unsigned int>(j));

  out.L.resize(static_cast<unsigned int>(N), 1); out.L.zeros();
  out.L.setVal(1.0, static_cast<unsigned int>(N - 1), 0);
  out.H.resize(1, static_cast<unsigned int>(N)); out.H.zeros();
  out.H.setVal(1.0, 0, 0);

  ndlsde::continuousLyapunov(out.F, out.L, out.Qc, out.Pinf);
  out.P0.deepCopy(out.Pinf);

  // Derivatives in GPy order (variance, lengthscale), then map to (inverseWidth, variance).
  CMatrix dF_var(static_cast<unsigned int>(N), static_cast<unsigned int>(N)); dF_var.zeros();
  CMatrix dF_ls(static_cast<unsigned int>(N), static_cast<unsigned int>(N)); dF_ls.zeros();
  // dFlengthscale[-1,:] = -aa[-1:0:-1]/ls * arange(-N,0)
  // arange(-N,0) = [-N, -N+1, ..., -1]
  for(int j = 0; j < N; j++)
  {
    const double aa_entry = aa[static_cast<unsigned int>(N - j)]; // aa[-1:0:-1][j]
    const double ar = static_cast<double>(-N + j);
    dF_ls.setVal(-aa_entry / lengthscale * ar,
                 static_cast<unsigned int>(N - 1), static_cast<unsigned int>(j));
  }

  CMatrix dQc_var(1, 1); dQc_var.setVal(out.Qc.getVal(0, 0) / variance, 0, 0);
  CMatrix dQc_ls(1, 1);
  dQc_ls.setVal(variance * std::sqrt(2.0 * M_PI) * static_cast<double>(fn)
                    * std::pow(2.0, static_cast<double>(N))
                    * std::pow(lengthscale, -2.0 * N) * (1.0 - 2.0 * N),
                0, 0);

  CMatrix dPinf_var(out.Pinf);
  dPinf_var.scale(1.0 / variance);
  CMatrix dPinf_ls(static_cast<unsigned int>(N), static_cast<unsigned int>(N));
  for(int i = 0; i < N; i++)
    for(int j = 0; j < N; j++)
    {
      int coeff = (i + 1) + (j + 1) - 2;
      if(coeff % 2 != 0) coeff = 0;
      dPinf_ls.setVal(-1.0 / lengthscale * out.Pinf.getVal(static_cast<unsigned int>(i), static_cast<unsigned int>(j))
                          * static_cast<double>(coeff),
                      static_cast<unsigned int>(i), static_cast<unsigned int>(j));
    }

  // Chain rule: lengthscale = w^{-1/2}, dl/dw = -0.5 w^{-3/2}
  const double dls_dw = -0.5 * std::pow(inverseWidth, -1.5);

  out.resizeDerivs(2, static_cast<unsigned int>(N), 1);
  // p0 = inverseWidth
  out.dF[0].deepCopy(dF_ls); out.dF[0].scale(dls_dw);
  out.dQc[0].deepCopy(dQc_ls); out.dQc[0].scale(dls_dw);
  out.dPinf[0].deepCopy(dPinf_ls); out.dPinf[0].scale(dls_dw);
  out.dP0[0].deepCopy(out.dPinf[0]);
  // p1 = variance
  out.dF[1].deepCopy(dF_var);
  out.dQc[1].deepCopy(dQc_var);
  out.dPinf[1].deepCopy(dPinf_var);
  out.dP0[1].deepCopy(out.dPinf[1]);
}

void CSdeRbfKern::writeParamsToStream(ostream& out) const
{
  CKern::writeParamsToStream(out);
  writeToStream(out, "approxOrder", static_cast<unsigned int>(approxOrder));
}

void CSdeRbfKern::readParamsFromStream(istream& in)
{
  CKern::readParamsFromStream(in);
  approxOrder = static_cast<int>(readDoubleFromStream(in, "approxOrder"));
  _markSde();
}

// --- CSdeRatQuadKern ---

void CSdeRatQuadKern::_markSde()
{
  setType("sde_ratquad");
  setName("sde RatQuad");
}
CSdeRatQuadKern::CSdeRatQuadKern() : CRatQuadKern() { _markSde(); }
CSdeRatQuadKern::CSdeRatQuadKern(unsigned int inDim) : CRatQuadKern(inDim) { _markSde(); }
CSdeRatQuadKern::CSdeRatQuadKern(const CMatrix& X) : CRatQuadKern(X) { _markSde(); }
CSdeRatQuadKern::CSdeRatQuadKern(const CSdeRatQuadKern& kern) : CRatQuadKern(kern) { _markSde(); }

void CSdeRatQuadKern::sdeStateSpace(CSdeState& /*out*/) const
{
  // GPy v1.16.0rc2 parity: sde_RatQuad.sde raises AssertionError("Not Implemented").
  throw ndlexceptions::NotImplementedError(
      "sde_RatQuad: SDE form is not implemented (matches GPy v1.16.0rc2)");
}

// --- CSdeStdPeriodicKern ---

void CSdeStdPeriodicKern::_markSde()
{
  setType("sde_stdperiodic");
  setName("sde StdPeriodic");
}
CSdeStdPeriodicKern::CSdeStdPeriodicKern() : CStdPeriodicKern(), approxOrder(7) { _markSde(); }
CSdeStdPeriodicKern::CSdeStdPeriodicKern(unsigned int inDim) : CStdPeriodicKern(inDim), approxOrder(7) { _markSde(); }
CSdeStdPeriodicKern::CSdeStdPeriodicKern(const CMatrix& X) : CStdPeriodicKern(X), approxOrder(7) { _markSde(); }
CSdeStdPeriodicKern::CSdeStdPeriodicKern(const CSdeStdPeriodicKern& kern)
  : CStdPeriodicKern(kern), approxOrder(kern.approxOrder) { _markSde(); }

void CSdeStdPeriodicKern::sdeStateSpace(CSdeState& out) const
{
  const int N = (approxOrder > 0) ? approxOrder : 7;
  const double period = getParam(0);
  const double lengthScale = getParam(1);
  const double variance = getParam(2);
  BOUNDCHECK(period > 0.0);
  BOUNDCHECK(lengthScale > 0.0);

  const double p_lengthscale = 2.0 * lengthScale; // GPy definition difference
  const double w0 = 2.0 * M_PI / period;

  std::vector<double> q2, dq2l;
  seriesCoeffPeriodic(N, p_lengthscale, variance, q2, dq2l);
  for(size_t i = 0; i < dq2l.size(); i++) dq2l[i] *= 2.0; // chain rule through *2

  const unsigned int dim = 2 * static_cast<unsigned int>(N + 1);
  out.F.resize(dim, dim); out.F.zeros();
  out.L.resize(dim, dim); out.L.eye();
  out.Qc.resize(dim, dim); out.Qc.zeros();
  out.Pinf.resize(dim, dim); out.Pinf.zeros();
  out.H.resize(1, dim); out.H.zeros();

  // F = kron(diag(0..N), [[0,-w0],[w0,0]])
  for(int j = 0; j <= N; j++)
  {
    const unsigned int b = 2 * static_cast<unsigned int>(j);
    out.F.setVal(-w0 * static_cast<double>(j), b, b + 1);
    out.F.setVal(w0 * static_cast<double>(j), b + 1, b);
    out.Pinf.setVal(q2[static_cast<unsigned int>(j)], b, b);
    out.Pinf.setVal(q2[static_cast<unsigned int>(j)], b + 1, b + 1);
    out.H.setVal(1.0, 0, b);
  }
  out.P0.deepCopy(out.Pinf);

  // Native order: period, lengthScale, variance
  out.resizeDerivs(3, dim, dim);
  // dF / d period
  for(int j = 0; j <= N; j++)
  {
    const unsigned int b = 2 * static_cast<unsigned int>(j);
    out.dF[0].setVal(w0 * static_cast<double>(j) / period, b, b + 1);
    out.dF[0].setVal(-w0 * static_cast<double>(j) / period, b + 1, b);
  }
  // dPinf / d lengthScale
  for(int j = 0; j <= N; j++)
  {
    const unsigned int b = 2 * static_cast<unsigned int>(j);
    out.dPinf[1].setVal(dq2l[static_cast<unsigned int>(j)], b, b);
    out.dPinf[1].setVal(dq2l[static_cast<unsigned int>(j)], b + 1, b + 1);
  }
  out.dP0[1].deepCopy(out.dPinf[1]);
  // dPinf / d variance
  out.dPinf[2].deepCopy(out.Pinf);
  out.dPinf[2].scale(1.0 / variance);
  out.dP0[2].deepCopy(out.dPinf[2]);
}

void CSdeStdPeriodicKern::writeParamsToStream(ostream& out) const
{
  CKern::writeParamsToStream(out);
  writeToStream(out, "approxOrder", static_cast<unsigned int>(approxOrder));
}

void CSdeStdPeriodicKern::readParamsFromStream(istream& in)
{
  CKern::readParamsFromStream(in);
  approxOrder = static_cast<int>(readDoubleFromStream(in, "approxOrder"));
  _markSde();
}
