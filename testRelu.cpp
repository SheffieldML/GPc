/* CIP-0043 Phase 0: gates for CReluKern / CReluardKern.
 *
 * No MATLAB fixture exists for the ReLU kernel, so the references are
 *   - an independent Monte Carlo covariance of a wide finite ReLU network,
 *   - the Cho & Saul order-1 arc-cosine kernel (CArcCosineKern) at unit parameters,
 *   - finite differences of the kernel itself for every gradient,
 * plus symmetry, positive semi-definiteness, bulk-versus-element consistency, the
 * documented flat direction, and a stream round trip.
 */
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "CKern.h"
#include "ndlutil.h"

using namespace std;

namespace {

int fails = 0;

string str(double x)
{
  ostringstream os;
  os.precision(12);
  os << x;
  return os.str();
}

void expect(bool ok, const string& msg)
{
  if(!ok)
  {
    cerr << "FAIL: " << msg << endl;
    ++fails;
  }
  else
    cout << "ok: " << msg << endl;
}

void expectNear(double a, double b, double tol, const string& msg)
{
  expect(fabs(a - b) <= tol, msg + " (got " + str(a) + " vs " + str(b) + ", diff " + str(a - b) + ")");
}

// Inputs: generic points, an exact duplicate (theta = 0) and a point very close to the
// reflection of another through the origin (theta close to pi when the bias is small).
CMatrix testInputs(unsigned int d)
{
  const unsigned int N = 7;
  CMatrix X(N, d);
  for(unsigned int i = 0; i < N; i++)
    for(unsigned int j = 0; j < d; j++)
      X.setVal(0.9 * sin(1.3 * (i + 1) + 0.7 * (j + 1)) + 0.15 * (i % 3) - 0.1 * j, i, j);
  for(unsigned int j = 0; j < d; j++)
  {
    X.setVal(X.getVal(0, j), 5, j);        // duplicate of row 0
    X.setVal(-X.getVal(1, j), 6, j);       // reflection of row 1
  }
  return X;
}

CMatrix testInputs2(unsigned int d)
{
  const unsigned int M = 4;
  CMatrix X(M, d);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      X.setVal(0.7 * cos(0.9 * (i + 2) - 0.4 * (j + 1)) - 0.05 * i, i, j);
  return X;
}

CMatrix randomSymmetric(unsigned int N, unsigned int seed)
{
  mt19937 gen(seed);
  normal_distribution<double> nd(0.0, 1.0);
  CMatrix G(N, N);
  for(unsigned int i = 0; i < N; i++)
    for(unsigned int j = 0; j <= i; j++)
    {
      const double v = nd(gen);
      G.setVal(v, i, j);
      G.setVal(v, j, i);
    }
  G.setSymmetric(true);
  return G;
}

CMatrix randomMatrix(unsigned int N, unsigned int M, unsigned int seed)
{
  mt19937 gen(seed);
  normal_distribution<double> nd(0.0, 1.0);
  CMatrix G(N, M);
  for(unsigned int i = 0; i < N; i++)
    for(unsigned int j = 0; j < M; j++)
      G.setVal(nd(gen), i, j);
  return G;
}

double inner(const CMatrix& G, const CMatrix& K)
{
  double s = 0.0;
  for(unsigned int i = 0; i < G.getRows(); i++)
    for(unsigned int j = 0; j < G.getCols(); j++)
      s += G.getVal(i, j) * K.getVal(i, j);
  return s;
}

// Set the three MLP-style parameters (and ARD scales) to non-trivial values.
void setParams(CKern& k, double w, double b, double v)
{
  k.setParam(w, 0);
  k.setParam(b, 1);
  k.setParam(v, 2);
  for(unsigned int p = 3; p < k.getNumParams(); p++)
    k.setParam(0.3 + 0.17 * (p - 3), p);
}

// ---- 1. Monte Carlo oracle -------------------------------------------------------------
void testMonteCarlo(const string& label, CKern& kern, bool ard)
{
  const unsigned int d = 3;
  CMatrix X(3, d);
  const double xv[3][3] = {{0.4, -0.8, 0.3}, {-0.2, 0.5, 0.9}, {0.7, 0.1, -0.6}};
  for(unsigned int i = 0; i < 3; i++)
    for(unsigned int j = 0; j < d; j++)
      X.setVal(xv[i][j], i, j);
  const double w = 0.7, b = 0.4, var = 1.8;
  setParams(kern, w, b, var);
  const unsigned long H = 4000000;
  mt19937_64 gen(20261128ULL);
  normal_distribution<double> nd(0.0, 1.0);
  vector<double> sd(d + 1);
  for(unsigned int q = 0; q < d; q++)
    sd[q] = sqrt(w * (ard ? kern.getParam(3 + q) : 1.0));
  sd[d] = sqrt(b);
  // Accumulate sums of the 6 distinct products and their squares.
  double sum[3][3] = {{0}}, sumsq[3][3] = {{0}};
  for(unsigned long h = 0; h < H; h++)
  {
    double wv[d + 1];
    for(unsigned int q = 0; q <= d; q++)
      wv[q] = sd[q] * nd(gen);
    double act[3];
    for(unsigned int i = 0; i < 3; i++)
    {
      double z = wv[d];
      for(unsigned int q = 0; q < d; q++)
        z += wv[q] * X.getVal(i, q);
      act[i] = z > 0.0 ? z : 0.0;
    }
    for(unsigned int i = 0; i < 3; i++)
      for(unsigned int j = 0; j <= i; j++)
      {
        const double p = act[i] * act[j];
        sum[i][j] += p;
        sumsq[i][j] += p * p;
      }
  }
  CMatrix K(3, 3);
  kern.compute(K, X);
  for(unsigned int i = 0; i < 3; i++)
    for(unsigned int j = 0; j <= i; j++)
    {
      const double mean = sum[i][j] / H;
      const double varp = sumsq[i][j] / H - mean * mean;
      const double se = var * sqrt(varp / H);
      const double mc = var * mean;
      expect(fabs(mc - K.getVal(i, j)) <= 5.0 * se,
             label + " Monte Carlo K(" + str(i) + "," + str(j) + "): MC " + str(mc) + " closed form "
             + str(K.getVal(i, j)) + " (5 se = " + str(5.0 * se) + ")");
    }
}

// ---- 2. Cross-kernel pin ----------------------------------------------------------------
void testArcCosinePin()
{
  const unsigned int d = 3;
  CMatrix X = testInputs(d);
  CMatrix X2 = testInputs2(d);
  CReluKern relu(d);
  setParams(relu, 1.0, 1.0, 1.0);
  CArcCosineKern arc(d);
  arc.setOrder(1);
  arc.setParam(1.0, 0);
  CMatrix Kr(X.getRows(), X2.getRows()), Ka(X.getRows(), X2.getRows());
  relu.compute(Kr, X, X2);
  arc.compute(Ka, X, X2);
  double worst = 0.0;
  for(unsigned int i = 0; i < Kr.getRows(); i++)
    for(unsigned int j = 0; j < Kr.getCols(); j++)
      worst = max(worst, fabs(Kr.getVal(i, j) - 0.5 * Ka.getVal(i, j)));
  expect(worst < 1e-13, "relu(1,1,1) equals 0.5 * arccos order 1 (max diff " + str(worst) + ")");
  CMatrix dr(X.getRows(), 1), da(X.getRows(), 1);
  relu.diagCompute(dr, X);
  arc.diagCompute(da, X);
  worst = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
    worst = max(worst, fabs(dr.getVal(i) - 0.5 * da.getVal(i)));
  expect(worst < 1e-13, "relu diagonal equals 0.5 * arccos order 1 diagonal (max diff " + str(worst) + ")");
}

// ---- 3. Bulk compute versus element, symmetry, PSD --------------------------------------
void testBulk(const string& label, CKern& kern, unsigned int d)
{
  setParams(kern, 1.3, 0.6, 0.9);
  CMatrix X = testInputs(d);
  CMatrix X2 = testInputs2(d);
  const unsigned int N = X.getRows(), M = X2.getRows();
  CMatrix K(N, N), Kx(N, M), kd(N, 1), kr(N, 1);
  kern.compute(K, X);
  kern.compute(Kx, X, X2);
  kern.diagCompute(kd, X);
  kern.compute(kr, X, X2, 2);
  double e1 = 0, e2 = 0, e3 = 0, e4 = 0, sym = 0;
  for(unsigned int i = 0; i < N; i++)
  {
    for(unsigned int j = 0; j < N; j++)
    {
      e1 = max(e1, fabs(K.getVal(i, j) - kern.computeElement(X, i, X, j)));
      sym = max(sym, fabs(K.getVal(i, j) - K.getVal(j, i)));
    }
    for(unsigned int j = 0; j < M; j++)
      e2 = max(e2, fabs(Kx.getVal(i, j) - kern.computeElement(X, i, X2, j)));
    e3 = max(e3, fabs(kd.getVal(i) - K.getVal(i, i)));
    e4 = max(e4, fabs(kr.getVal(i) - Kx.getVal(i, 2)));
  }
  expect(e1 < 1e-12, label + " compute(K,X) matches computeElement (" + str(e1) + ")");
  expect(e2 < 1e-12, label + " compute(K,X,X2) matches computeElement (" + str(e2) + ")");
  expect(e3 < 1e-12, label + " diagCompute matches diagonal of K (" + str(e3) + ")");
  expect(e4 < 1e-12, label + " compute(K,X,X2,row) matches column of K(X,X2) (" + str(e4) + ")");
  expect(sym < 1e-13, label + " K symmetric (" + str(sym) + ")");
  // PSD: v'Kv >= 0 for many random vectors (K has a duplicate row so it is only PSD).
  mt19937 gen(7);
  normal_distribution<double> nd(0.0, 1.0);
  double minq = 1e300;
  for(unsigned int t = 0; t < 400; t++)
  {
    vector<double> v(N);
    double nv = 0.0;
    for(unsigned int i = 0; i < N; i++)
    {
      v[i] = nd(gen);
      nv += v[i] * v[i];
    }
    double q = 0.0;
    for(unsigned int i = 0; i < N; i++)
      for(unsigned int j = 0; j < N; j++)
        q += v[i] * K.getVal(i, j) * v[j];
    minq = min(minq, q / nv);
  }
  expect(minq > -1e-10, label + " K positive semi-definite on random vectors (min Rayleigh " + str(minq) + ")");
}

// ---- 4. Finite-difference gradients -----------------------------------------------------
void testGradients(const string& label, CKern& kern, unsigned int d, double w, double b, double v)
{
  setParams(kern, w, b, v);
  CMatrix X = testInputs(d);
  CMatrix X2 = testInputs2(d);
  const unsigned int N = X.getRows(), M = X2.getRows();
  const unsigned int np = kern.getNumParams();
  CMatrix Gs = randomSymmetric(N, 11);
  CMatrix Gr = randomMatrix(N, M, 13);

  CMatrix gSym(1, np), gRect(1, np);
  kern.getGradParams(gSym, X, Gs, false);
  kern.getGradParams(gRect, X, X2, Gr, false);

  double worstSym = 0.0, worstRect = 0.0;
  for(unsigned int p = 0; p < np; p++)
  {
    const double p0 = kern.getParam(p);
    const double h = 1e-6 * max(1.0, fabs(p0));
    CMatrix Kp(N, N), Km(N, N), Rp(N, M), Rm(N, M);
    kern.setParam(p0 + h, p);
    kern.compute(Kp, X);
    kern.compute(Rp, X, X2);
    kern.setParam(p0 - h, p);
    kern.compute(Km, X);
    kern.compute(Rm, X, X2);
    kern.setParam(p0, p);
    const double fdSym = (inner(Gs, Kp) - inner(Gs, Km)) / (2.0 * h);
    const double fdRect = (inner(Gr, Rp) - inner(Gr, Rm)) / (2.0 * h);
    const double scaleS = max(1.0, fabs(fdSym));
    const double scaleR = max(1.0, fabs(fdRect));
    worstSym = max(worstSym, fabs(fdSym - gSym.getVal(p)) / scaleS);
    worstRect = max(worstRect, fabs(fdRect - gRect.getVal(p)) / scaleR);
    // Single-index accessors agree with the full gradient.
    expectNear(kern.getGradParam(p, X, Gs), gSym.getVal(p), 1e-12 * scaleS,
               label + " getGradParam(" + str(p) + ", X, G) equals getGradParams");
    expectNear(kern.getGradParam(p, X, X2, Gr), gRect.getVal(p), 1e-12 * scaleR,
               label + " getGradParam(" + str(p) + ", X, X2, G) equals getGradParams");
  }
  expect(worstSym < 1e-6, label + " getGradParams(X) vs finite differences, rel err " + str(worstSym));
  expect(worstRect < 1e-6, label + " getGradParams(X,X2) vs finite differences, rel err " + str(worstRect));

  // Input gradients.
  double worstX = 0.0, worstD = 0.0;
  for(unsigned int row = 0; row < N; row++)
  {
    CMatrix gX(M, d);
    gX.setVals(0.25); // check addG accumulates
    kern.getGradX(gX, X, row, X2, true);
    CMatrix Xp(X), Xm(X);
    for(unsigned int j = 0; j < d; j++)
    {
      const double x0 = X.getVal(row, j);
      const double h = 1e-6;
      Xp.setVal(x0 + h, row, j);
      Xm.setVal(x0 - h, row, j);
      for(unsigned int k = 0; k < M; k++)
      {
        const double fd = (kern.computeElement(Xp, row, X2, k) - kern.computeElement(Xm, row, X2, k)) / (2.0 * h);
        worstX = max(worstX, fabs(fd - (gX.getVal(k, j) - 0.25)) / max(1.0, fabs(fd)));
      }
      Xp.setVal(x0, row, j);
      Xm.setVal(x0, row, j);
    }
  }
  CMatrix gD(N, d);
  kern.getDiagGradX(gD, X, false);
  CMatrix Xp(X), Xm(X);
  for(unsigned int i = 0; i < N; i++)
    for(unsigned int j = 0; j < d; j++)
    {
      const double x0 = X.getVal(i, j);
      const double h = 1e-6;
      Xp.setVal(x0 + h, i, j);
      Xm.setVal(x0 - h, i, j);
      const double fd = (kern.diagComputeElement(Xp, i) - kern.diagComputeElement(Xm, i)) / (2.0 * h);
      worstD = max(worstD, fabs(fd - gD.getVal(i, j)) / max(1.0, fabs(fd)));
      Xp.setVal(x0, i, j);
      Xm.setVal(x0, i, j);
    }
  expect(worstX < 1e-6, label + " getGradX vs finite differences, rel err " + str(worstX));
  expect(worstD < 1e-6, label + " getDiagGradX vs finite differences, rel err " + str(worstD));
}

// ---- 5. Flat direction ------------------------------------------------------------------
void testFlatDirection(const string& label, CKern& kern, unsigned int d)
{
  CMatrix X = testInputs(d);
  const unsigned int N = X.getRows();
  setParams(kern, 0.8, 0.5, 1.7);
  CMatrix K0(N, N), K1(N, N);
  kern.compute(K0, X);
  const double c = 3.7;
  kern.setParam(0.8 * c, 0);
  kern.setParam(0.5 * c, 1);
  kern.setParam(1.7 / c, 2);
  kern.compute(K1, X);
  expect(K0.maxAbsDiff(K1) < 1e-12,
         label + " K invariant under (w,b,var) -> (c w, c b, var / c): documented flat direction (" + str(K0.maxAbsDiff(K1)) + ")");
  // The gradient along the flat direction vanishes: w g_w + b g_b - var g_var = 0.
  setParams(kern, 0.8, 0.5, 1.7);
  CMatrix G = randomSymmetric(N, 5);
  CMatrix g(1, kern.getNumParams());
  kern.getGradParams(g, X, G, false);
  const double flat = 0.8 * g.getVal(0) + 0.5 * g.getVal(1) - 1.7 * g.getVal(2);
  expect(fabs(flat) < 1e-10 * max(1.0, fabs(g.getVal(0))), label + " gradient along flat direction is zero (" + str(flat) + ")");
}

// ---- 6. Stream round trip and clone -----------------------------------------------------
void testStream(const string& label, CKern& kern)
{
  setParams(kern, 1.1, 0.7, 2.3);
  stringstream ss;
  writeKernToStream(kern, ss);
  CKern* back = readKernFromStream(ss);
  expect(back->getType() == kern.getType(), label + " stream round trip preserves type '" + kern.getType() + "'");
  expect(back->equals(kern), label + " stream round trip: equals");
  CKern* cl = kern.clone();
  expect(cl->equals(kern), label + " clone equals original");
  delete cl;
  delete back;
}

} // namespace


// ---- 6. Phase 2: ridge windows in weight space --------------------------------------------

struct RidgeCase
{
  CMatrix X, V, a, G;
  double s;
};

RidgeCase ridgeCase(unsigned int d)
{
  RidgeCase rc;
  rc.X = testInputs(d);
  const unsigned int N = rc.X.getRows(), M = 5, Dp = d + 1;
  rc.V.resize(M, Dp);
  rc.a.resize(M, 1);
  rc.G.resize(N, M);
  for(unsigned int m = 0; m < M; m++)
  {
    double nrm = 0.0;
    for(unsigned int k = 0; k < Dp; k++)
    {
      const double v = sin(0.9 * (m + 1) + 1.7 * (k + 1)) + 0.2 * (double)k - 0.3;
      rc.V.setVal(v, m, k);
      nrm += v * v;
    }
    for(unsigned int k = 0; k < Dp; k++)
      rc.V.setVal(rc.V.getVal(m, k) / sqrt(nrm), m, k);
    rc.a.setVal(0.8 * cos(1.1 * (m + 1)), m, 0);
    for(unsigned int n = 0; n < N; n++)
      rc.G.setVal(cos(0.6 * (n + 1) * (m + 2)) + 0.1, n, m);
  }
  rc.s = 0.7;
  return rc;
}

double ridgeObjective(const CKern& k, const RidgeCase& rc)
{
  CMatrix K;
  k.wsRidgeCrossCompute(K, rc.X, rc.V, rc.a, rc.s);
  return inner(rc.G, K);
}

double maxAbsDiff(const CMatrix& A, const CMatrix& B)
{
  double w = 0.0;
  for(unsigned int i = 0; i < A.getRows(); i++)
    for(unsigned int j = 0; j < A.getCols(); j++)
      w = max(w, fabs(A.getVal(i, j) - B.getVal(i, j)));
  return w;
}

// Every ridge gradient against central finite differences of <G, K_fu>.
void testRidgeGradients(const string& label, CKern& kern, unsigned int d)
{
  RidgeCase rc = ridgeCase(d);
  const double h = 1e-6;
  CMatrix g(1, kern.getNumParams()), gX, gS, gV, ga;
  kern.wsRidgeGradParams(g, rc.X, rc.V, rc.a, rc.s, rc.G);
  kern.wsRidgeGradX(gX, rc.X, rc.V, rc.a, rc.s, rc.G);
  kern.wsRidgeGradS(gS, rc.X, rc.V, rc.a, rc.s, rc.G);
  kern.wsRidgeGradVA(gV, ga, rc.X, rc.V, rc.a, rc.s, rc.G);

  double worstP = 0.0, worstX = 0.0, worstV = 0.0, worstA = 0.0;
  for(unsigned int p = 0; p < kern.getNumParams(); p++)
  {
    const double p0 = kern.getParam(p);
    kern.setParam(p0 + h, p);
    const double fp = ridgeObjective(kern, rc);
    kern.setParam(p0 - h, p);
    const double fm = ridgeObjective(kern, rc);
    kern.setParam(p0, p);
    worstP = max(worstP, fabs(g.getVal(p) - (fp - fm) / (2.0 * h)) / (1.0 + fabs(g.getVal(p))));
  }
  for(unsigned int n = 0; n < rc.X.getRows(); n++)
    for(unsigned int j = 0; j < d; j++)
    {
      const double x0 = rc.X.getVal(n, j);
      rc.X.setVal(x0 + h, n, j);
      const double fp = ridgeObjective(kern, rc);
      rc.X.setVal(x0 - h, n, j);
      const double fm = ridgeObjective(kern, rc);
      rc.X.setVal(x0, n, j);
      worstX = max(worstX, fabs(gX.getVal(n, j) - (fp - fm) / (2.0 * h)) / (1.0 + fabs(gX.getVal(n, j))));
    }
  for(unsigned int m = 0; m < rc.V.getRows(); m++)
  {
    for(unsigned int k = 0; k <= d; k++)
    {
      const double v0 = rc.V.getVal(m, k);
      rc.V.setVal(v0 + h, m, k);
      const double fp = ridgeObjective(kern, rc);
      rc.V.setVal(v0 - h, m, k);
      const double fm = ridgeObjective(kern, rc);
      rc.V.setVal(v0, m, k);
      worstV = max(worstV, fabs(gV.getVal(m, k) - (fp - fm) / (2.0 * h)) / (1.0 + fabs(gV.getVal(m, k))));
    }
    const double a0 = rc.a.getVal(m, 0);
    rc.a.setVal(a0 + h, m, 0);
    const double fp = ridgeObjective(kern, rc);
    rc.a.setVal(a0 - h, m, 0);
    const double fm = ridgeObjective(kern, rc);
    rc.a.setVal(a0, m, 0);
    worstA = max(worstA, fabs(ga.getVal(m, 0) - (fp - fm) / (2.0 * h)) / (1.0 + fabs(ga.getVal(m, 0))));
  }
  const double s0 = rc.s;
  rc.s = s0 + h;
  const double fp = ridgeObjective(kern, rc);
  rc.s = s0 - h;
  const double fm = ridgeObjective(kern, rc);
  rc.s = s0;
  const double worstS = fabs(gS.getVal(0) - (fp - fm) / (2.0 * h)) / (1.0 + fabs(gS.getVal(0)));
  expect(worstP < 1e-6, label + ": wsRidgeGradParams matches finite differences (" + str(worstP) + ")");
  expect(worstX < 1e-6, label + ": wsRidgeGradX matches finite differences (" + str(worstX) + ")");
  expect(worstV < 1e-6, label + ": wsRidgeGradVA (V) matches finite differences (" + str(worstV) + ")");
  expect(worstA < 1e-6, label + ": wsRidgeGradVA (a) matches finite differences (" + str(worstA) + ")");
  expect(worstS < 1e-6, label + ": wsRidgeGradS matches finite differences (" + str(worstS) + ")");
}

// GEMM bulk path versus the per-element reference (CKern::setLegacyRidge).
void testRidgeBulkVsReference(const string& label, const CKern& kern, unsigned int d)
{
  RidgeCase rc = ridgeCase(d);
  struct Out { CMatrix K, g, gX, gS, gV, ga; };
  Out bulk, ref;
  for(int pass = 0; pass < 2; pass++)
  {
    CKern::setLegacyRidge(pass == 1);
    Out& o = (pass == 0) ? bulk : ref;
    o.g.resize(1, kern.getNumParams());
    kern.wsRidgeCrossCompute(o.K, rc.X, rc.V, rc.a, rc.s);
    kern.wsRidgeGradParams(o.g, rc.X, rc.V, rc.a, rc.s, rc.G);
    kern.wsRidgeGradX(o.gX, rc.X, rc.V, rc.a, rc.s, rc.G);
    kern.wsRidgeGradS(o.gS, rc.X, rc.V, rc.a, rc.s, rc.G);
    kern.wsRidgeGradVA(o.gV, o.ga, rc.X, rc.V, rc.a, rc.s, rc.G);
  }
  CKern::setLegacyRidge(false);
  expect(maxAbsDiff(bulk.K, ref.K) < 1e-12, label + ": bulk K_fu equals per-element reference");
  expect(maxAbsDiff(bulk.g, ref.g) < 1e-12, label + ": bulk wsRidgeGradParams equals reference");
  expect(maxAbsDiff(bulk.gX, ref.gX) < 1e-12, label + ": bulk wsRidgeGradX equals reference");
  expect(maxAbsDiff(bulk.gS, ref.gS) < 1e-12, label + ": bulk wsRidgeGradS equals reference");
  expect(maxAbsDiff(bulk.gV, ref.gV) < 1e-12, label + ": bulk grad V equals reference");
  expect(maxAbsDiff(bulk.ga, ref.ga) < 1e-12, label + ": bulk grad a equals reference");
}

void testRidgeArcCosinePin(unsigned int d)
{
  // relu(1,1,1) has Sigma = I, which is exactly the whitened setting of the arc-cosine ridge.
  CReluKern relu(d);
  setParams(relu, 1.0, 1.0, 1.0);
  CArcCosineKern arc(d);
  arc.setOrder(1);
  arc.setVariance(1.0);
  RidgeCase rc = ridgeCase(d);
  CMatrix Kr, Ka;
  relu.wsRidgeCrossCompute(Kr, rc.X, rc.V, rc.a, rc.s);
  arc.wsRidgeCrossCompute(Ka, rc.X, rc.V, rc.a, rc.s);
  expect(maxAbsDiff(Kr, Ka) < 1e-12, "ridge K_fu of relu(1,1,1) equals arc-cosine order-1 ridge K_fu");
  setParams(relu, 1.0, 1.0, 2.5);
  arc.setVariance(2.5);
  relu.wsRidgeCrossCompute(Kr, rc.X, rc.V, rc.a, rc.s);
  arc.wsRidgeCrossCompute(Ka, rc.X, rc.V, rc.a, rc.s);
  expect(maxAbsDiff(Kr, Ka) < 1e-12, "... and with variance 2.5");
}

// Positive homogeneity: (weightVariance, biasVariance, variance) -> (c w, c b, variance / c) scales
// x_hat by sqrt(c) and the soft-ReLU by sqrt(c), so the ridge K_fu is exactly invariant (the
// documented flat direction, now for the weight-space windows).  Unlike the MLP erf windows this
// holds because there is no "+1" in the denominator.  A control with variance NOT rescaled must differ.
void testRidgeFlatDirection(unsigned int d)
{
  CReluKern a(d), b(d), ctrl(d);
  setParams(a, 1.3, 0.6, 0.9);
  setParams(b, 1.3 * 2.5, 0.6 * 2.5, 0.9 / 2.5);
  setParams(ctrl, 1.3 * 2.5, 0.6 * 2.5, 0.9);
  RidgeCase rc = ridgeCase(d);
  CMatrix Ka, Kb, Kc;
  a.wsRidgeCrossCompute(Ka, rc.X, rc.V, rc.a, rc.s);
  b.wsRidgeCrossCompute(Kb, rc.X, rc.V, rc.a, rc.s);
  ctrl.wsRidgeCrossCompute(Kc, rc.X, rc.V, rc.a, rc.s);
  expect(maxAbsDiff(Ka, Kb) < 1e-12, "ridge K_fu is invariant along the flat direction");
  expect(maxAbsDiff(Ka, Kc) > 1e-3, "... and the control (variance not rescaled) differs");
}

void testRidgeCompound(unsigned int d)
{
  CReluKern relu(d);
  setParams(relu, 1.3, 0.6, 0.9);
  CWhiteKern white(d);
  CCmpndKern cmp(d);
  cmp.addKern(&relu);
  cmp.addKern(&white);
  RidgeCase rc = ridgeCase(d);
  CMatrix Kc, Kr, gc(1, cmp.getNumParams()), gr(1, relu.getNumParams());
  cmp.wsRidgeCrossCompute(Kc, rc.X, rc.V, rc.a, rc.s);
  relu.wsRidgeCrossCompute(Kr, rc.X, rc.V, rc.a, rc.s);
  expect(maxAbsDiff(Kc, Kr) < 1e-14, "relu + white compound: K_fu equals the relu K_fu");
  cmp.wsRidgeGradParams(gc, rc.X, rc.V, rc.a, rc.s, rc.G);
  relu.wsRidgeGradParams(gr, rc.X, rc.V, rc.a, rc.s, rc.G);
  double worst = 0.0;
  for(unsigned int p = 0; p < relu.getNumParams(); p++)
    worst = max(worst, fabs(gc.getVal(p) - gr.getVal(p)));
  expect(worst < 1e-14 && fabs(gc.getVal(relu.getNumParams())) < 1e-14,
         "relu + white compound: parameter gradients match, white slot is zero");
  testRidgeGradients("relu + white", cmp, d);

  CReluardKern ard(d);
  setParams(ard, 1.3, 0.6, 0.9);
  CCmpndKern cmpArd(d);
  cmpArd.addKern(&ard);
  cmpArd.addKern(&white);
  testRidgeGradients("reluard + white", cmpArd, d);

  CRbfKern rbf(d);
  CCmpndKern bad(d);
  bad.addKern(&relu);
  bad.addKern(&rbf);
  bool threw = false;
  try { bad.wsRidgeCrossCompute(Kc, rc.X, rc.V, rc.a, rc.s); }
  catch(ndlexceptions::Error&) { threw = true; }
  expect(threw, "relu + rbf compound still raises a typed error for weight-space windows");
  CCmpndKern two(d);
  two.addKern(&relu);
  two.addKern(&ard);
  threw = false;
  try { two.wsRidgeCrossCompute(Kc, rc.X, rc.V, rc.a, rc.s); }
  catch(ndlexceptions::Error&) { threw = true; }
  expect(threw, "relu + reluard compound (two signals) raises a typed error");
}

void testSupportsRidge(unsigned int d)
{
  CReluKern relu(d);
  CReluardKern reluard(d);
  CMlpKern mlp(d);
  CMlpardKern mlpard(d);
  CArcCosineKern arc(d);
  CRbfKern rbf(d);
  CWhiteKern white(d);
  expect(relu.supportsRidgeWindows() && reluard.supportsRidgeWindows(),
         "supportsRidgeWindows: relu, reluard");
  expect(mlp.supportsRidgeWindows() && mlpard.supportsRidgeWindows() && arc.supportsRidgeWindows(),
         "supportsRidgeWindows: mlp, mlpard, arccos");
  expect(!rbf.supportsRidgeWindows() && !white.supportsRidgeWindows(),
         "supportsRidgeWindows: rbf, white are false");
  // Hermite windows: a strict subset of ridge windows (arccos has ridge but no Hermite).
  expect(relu.supportsHermiteWindows() && reluard.supportsHermiteWindows() &&
             mlp.supportsHermiteWindows() && mlpard.supportsHermiteWindows(),
         "supportsHermiteWindows: relu, reluard, mlp, mlpard");
  expect(!arc.supportsHermiteWindows() && !rbf.supportsHermiteWindows() &&
             !white.supportsHermiteWindows(),
         "supportsHermiteWindows: arccos, rbf, white are false");
  CCmpndKern a(d), b(d), c(d), e(d), f(d);
  f.addKern(&arc); f.addKern(&white);
  expect(f.supportsRidgeWindows() && !f.supportsHermiteWindows(),
         "arccos + white compound: ridge yes, Hermite no");
  a.addKern(&relu); a.addKern(&white);
  b.addKern(&relu); b.addKern(&rbf);
  c.addKern(&relu); c.addKern(&mlp);
  e.addKern(&white);
  expect(a.supportsRidgeWindows() && a.supportsHermiteWindows(),
         "supportsRidge/HermiteWindows: relu + white compound");
  expect(!b.supportsHermiteWindows() && !c.supportsHermiteWindows() && !e.supportsHermiteWindows(),
         "supportsHermiteWindows: relu + rbf, two signals, white alone are false");
  expect(!b.supportsRidgeWindows(), "supportsRidgeWindows: relu + rbf compound is false");
  expect(!c.supportsRidgeWindows(), "supportsRidgeWindows: two signal kernels is false");
  expect(!e.supportsRidgeWindows(), "supportsRidgeWindows: white alone is false");
}

// Odd Hermite degrees >= 3 vanish identically for ReLU and must be refused (never silently zero);
// the isotropic oracle is deliberately not implemented (see CIP-0043).  Both raise typed errors.
void testUnsupportedWindows(unsigned int d)
{
  CReluKern relu(d);
  RidgeCase rc = ridgeCase(d);
  CMatrix K;
  vector<unsigned int> ks(rc.V.getRows(), 2);
  ks[1] = 3;
  bool threw = false;
  try { relu.wsHermiteCrossCompute(K, rc.X, rc.V, ks); }
  catch(ndlexceptions::Error&) { threw = true; }
  expect(threw, "relu: Hermite degree 3 is refused");
  threw = false;
  try { relu.wsCrossCompute(K, rc.X, rc.V, rc.s); }
  catch(ndlexceptions::NotImplementedError&) { threw = true; }
  expect(threw, "relu: isotropic weight-space windows raise NotImplementedError");
}

int main()
{
  try
  {
    const unsigned int d = 3;
    CReluKern relu(d);
    CReluardKern reluard(d);

    cout << "-- parameters" << endl;
    expect(relu.getNumParams() == 3, "CReluKern has 3 parameters");
    expect(reluard.getNumParams() == 3 + d, "CReluardKern has 3 + d parameters");
    expect(relu.getParamName(0) == "weightVariance" && relu.getParamName(1) == "biasVariance"
           && relu.getParamName(2) == "variance", "CReluKern parameter names match CMlpKern");
    expect(reluard.getParamName(3) == "inputScale", "CReluardKern names input scales");

    cout << "-- parameter paths (CIP-0014)" << endl;
    {
      CReluKern k(d);
      expect(k.paramPaths()[0] == "weight_variance" && k.paramPaths()[1] == "bias_variance"
             && k.paramPaths()[2] == "variance", "relu paths: weight_variance, bias_variance, variance");
      k.setByPath("weight_variance", 2.5);
      k.setByPath("bias_variance", 0.25);
      k.setByPath("variance", 3.0);
      expectNear(k.getParam(0), 2.5, 1e-14, "relu setByPath weight_variance");
      expectNear(k.getByPath("weightVariance"), 2.5, 1e-14, "relu legacy alias weightVariance");
      expectNear(k.getParam(1), 0.25, 1e-14, "relu setByPath bias_variance");
      expectNear(k.getParam(2), 3.0, 1e-14, "relu setByPath variance");
      CReluardKern a(d);
      expect(a.paramPaths()[3] == "inputScale_0", "reluard paths include inputScale_0");
      a.setByPath("inputScale_1", 0.75);
      expectNear(a.getParam(4), 0.75, 1e-14, "reluard setByPath inputScale_1");
    }

    cout << "-- Monte Carlo oracle" << endl;
    testMonteCarlo("relu", relu, false);
    testMonteCarlo("reluard", reluard, true);

    cout << "-- arc-cosine pin" << endl;
    testArcCosinePin();

    cout << "-- bulk / element / symmetry / PSD" << endl;
    testBulk("relu", relu, d);
    testBulk("reluard", reluard, d);

    cout << "-- gradients" << endl;
    testGradients("relu", relu, d, 1.3, 0.6, 0.9);
    testGradients("reluard", reluard, d, 1.3, 0.6, 0.9);
    // Small bias: the reflected pair is within a hair of theta = pi.
    testGradients("relu (small bias)", relu, d, 2.0, 1e-3, 1.4);
    testGradients("reluard (small bias)", reluard, d, 2.0, 1e-3, 1.4);

    cout << "-- flat direction" << endl;
    testFlatDirection("relu", relu, d);
    testFlatDirection("reluard", reluard, d);

    cout << "-- stream" << endl;
    testStream("relu", relu);
    testStream("reluard", reluard);

    cout << "-- ridge windows (CIP-0043 Phase 2)" << endl;
    testSupportsRidge(d);
    {
      CReluKern r(d), rs(d);
      CReluardKern ra(d), ras(d);
      setParams(r, 1.3, 0.6, 0.9);
      setParams(rs, 2.0, 1e-3, 1.4);
      setParams(ra, 1.3, 0.6, 0.9);
      setParams(ras, 2.0, 1e-3, 1.4);
      testRidgeGradients("relu", r, d);
      testRidgeGradients("reluard", ra, d);
      testRidgeGradients("relu (small bias)", rs, d);
      testRidgeGradients("reluard (small bias)", ras, d);
      testRidgeBulkVsReference("relu", r, d);
      testRidgeBulkVsReference("reluard", ra, d);
      testRidgeBulkVsReference("relu (small bias)", rs, d);
    }
    testRidgeArcCosinePin(d);
    testRidgeFlatDirection(d);
    testRidgeCompound(d);
    testUnsupportedWindows(d);

    cout << "Number of failures: " << fails << "." << endl;
    return fails > 0 ? 1 : 0;
  }
  catch(ndlexceptions::Error& err)
  {
    cerr << err.getMessage() << endl;
    return 1;
  }
  catch(std::exception& err)
  {
    cerr << "Unhandled exception: " << err.what() << endl;
    return 1;
  }
}
