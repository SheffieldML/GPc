// CIP-004A Phase 2: unit tests for the GPy spectral periodic kernels (PeriodicExponential,
// Phase 2a/2b, and PeriodicMatern32, Phase 2c; the Matern-3/2 checks are at the end of the file).
//   1. Exact periodicity: K(x + period, x') == K(x, x') (the spectral basis has
//      frequencies 2*pi*m/period).
//   2. K(X,X) symmetric and positive semidefinite; Kdiag equals diag(K); the
//      compute(K,X) and compute(K,X,X) overloads agree.
//   3. Variance scales K linearly.
//   4. Stream round-trip reproduces K and the parameters (copy too).
//   5. Input guards: inDim != 1, n_freq < 1, upper <= lower, non-positive params.
//   6. Parameter gradients (variance, lengthscale, period; Phase 2b) agree with
//      central finite differences of K for self and cross covariances.
//   7. Input gradients (getGradX, getDiagGradX) agree with finite differences; they
//      are zero in inactive input columns. GPy 1.16rc2 has none, so there is no GPy check.
//
// CIP-0066 Phase 2 adds AperiodicMatern32/52 (GPy 1.20), K = Matern - PeriodicMatern with
// shared variance and lengthscale: the identity, Kdiag, symmetry, PSD, streams, copy/clone,
// guards (a failed setParam leaves the kernel unchanged), parameter and input gradients.
//
// Agreement with GPy's PeriodicExponential values and gradients is checked from
// Python (tests/test_cip004a_phase2_gpy_parity.py); this file checks the C++ kernel.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "CDist.h"
#include "CKern.h"
#include "CMatrix.h"
#include "ndlexceptions.h"

using namespace std;

static int nFail = 0;

static void checkNear(const string& label, double got, double want, double tol)
{
  double err = std::fabs(got - want);
  if(!(err <= tol))
  {
    cerr << "FAIL [" << label << "]: got=" << got << " want=" << want
         << " err=" << err << " tol=" << tol << endl;
    nFail++;
  }
}

static void checkTrue(const string& label, bool cond)
{
  if(!cond)
  {
    cerr << "FAIL [" << label << "]" << endl;
    nFail++;
  }
}

static CMatrix column(const vector<double>& v)
{
  CMatrix X(v.size(), 1);
  for(unsigned int i = 0; i < v.size(); i++)
    X.setVal(v[i], i, 0);
  return X;
}

static double maxAbsDiff(const CMatrix& A, const CMatrix& B)
{
  double m = 0.0;
  for(unsigned int r = 0; r < A.getRows(); r++)
    for(unsigned int c = 0; c < A.getCols(); c++)
      m = std::max(m, std::fabs(A.getVal(r, c) - B.getVal(r, c)));
  return m;
}

static vector<double> grid(unsigned int n, double lo, double hi)
{
  vector<double> x(n);
  for(unsigned int i = 0; i < n; i++)
    x[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
  return x;
}

static void testPeriodicity()
{
  const double period = 2.5;
  CPeriodicExpKern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(period, 2);
  k.setParam(0.8, 1);
  vector<double> x = grid(15, -1.0, 4.0);
  vector<double> xShift(x.size());
  for(unsigned int i = 0; i < x.size(); i++)
    xShift[i] = x[i] + period;
  CMatrix X = column(x), XS = column(xShift);
  CMatrix K(x.size(), x.size()), KS(x.size(), x.size());
  k.compute(K, X, X);
  k.compute(KS, XS, X);
  checkNear("periodicity K(x+p,x)-K(x,x)", maxAbsDiff(K, KS), 0.0, 1e-10);
}

static void testSymmetryPsdDiag()
{
  CPeriodicExpKern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.7, 0);
  k.setParam(0.8, 1);
  k.setParam(3.0, 2);
  const unsigned int n = 20;
  CMatrix X = column(grid(n, 0.0, 6.0));

  CMatrix K(n, n), K2(n, n);
  k.compute(K, X);
  k.compute(K2, X, X);
  checkNear("compute(K,X) == compute(K,X,X)", maxAbsDiff(K, K2), 0.0, 1e-14);

  double asym = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      asym = std::max(asym, std::fabs(K.getVal(i, j) - K.getVal(j, i)));
  checkNear("K(X,X) symmetric", asym, 0.0, 1e-12);

  for(unsigned int i = 0; i < n; i++)
    checkNear("Kdiag matches diag(K) at " + to_string(i),
              k.diagComputeElement(X, i), K.getVal(i, i), 1e-12);

  // Positive semidefinite: v' K v >= 0 for several deterministic vectors.
  for(unsigned int trial = 0; trial < 5; trial++)
  {
    double q = 0.0;
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
      {
        double vi = std::sin(0.3 * (i + 1) * (trial + 1) + 0.1 * trial);
        double vj = std::sin(0.3 * (j + 1) * (trial + 1) + 0.1 * trial);
        q += vi * K.getVal(i, j) * vj;
      }
    checkTrue("K PSD quadratic form trial " + to_string(trial), q >= -1e-10);
  }
}

static void testVarianceScaling()
{
  CPeriodicExpKern k(1, 4, 0.0, 4.0 * M_PI);
  const unsigned int n = 8;
  CMatrix X = column(grid(n, 0.0, 3.0));
  CMatrix K1(n, n), K3(n, n);
  k.compute(K1, X);
  k.setVariance(3.0);
  checkNear("getVariance after setVariance", k.getVariance(), 3.0, 1e-14);
  k.compute(K3, X);
  double maxErr = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      maxErr = std::max(maxErr, std::fabs(K3.getVal(i, j) - 3.0 * K1.getVal(i, j)));
  checkNear("variance scales K linearly", maxErr, 0.0, 1e-12);
}

static void testStreamRoundTrip()
{
  CPeriodicExpKern k(1, 5, 0.0, 4.0 * M_PI);
  k.setParam(2.2, 0);
  k.setParam(0.6, 1);
  k.setParam(1.9, 2);
  const unsigned int n = 12;
  CMatrix X = column(grid(n, -2.0, 5.0));
  CMatrix K(n, n);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("periodicexp stream type", k2->getType() == "periodicexp");
  checkNear("periodicexp stream variance", k2->getParam(0), 2.2, 1e-14);
  checkNear("periodicexp stream lengthscale", k2->getParam(1), 0.6, 1e-14);
  checkNear("periodicexp stream period", k2->getParam(2), 1.9, 1e-14);
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear("periodicexp stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  // Copy constructor must keep parameters (setInputDim resets them internally).
  CPeriodicExpKern kc(k);
  CMatrix Kc(n, n);
  kc.compute(Kc, X);
  checkNear("periodicexp copy keeps parameters", kc.getParam(0), 2.2, 1e-14);
  checkNear("periodicexp copy K", maxAbsDiff(K, Kc), 0.0, 1e-12);
}

static void testGuards()
{
  bool threw = false;
  try { CPeriodicExpKern bad(2, 5, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicexp rejects inDim != 1", threw);

  threw = false;
  try { CPeriodicExpKern bad(1, 0, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicexp rejects n_freq < 1", threw);

  threw = false;
  try { CPeriodicExpKern bad(1, 5, 2.0, 2.0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicexp rejects upper <= lower", threw);

  CPeriodicExpKern k(1, 5, 0.0, 4.0 * M_PI);
  threw = false;
  try { k.setParam(0.0, 1); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicexp rejects zero lengthscale", threw);

  threw = false;
  try { k.setParam(-1.0, 0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicexp rejects negative variance", threw);
}

// Deterministic non-uniform weights for the covariance gradient.
static CMatrix weights(unsigned int rows, unsigned int cols)
{
  CMatrix W(rows, cols);
  for(unsigned int r = 0; r < rows; r++)
    for(unsigned int c = 0; c < cols; c++)
      W.setVal(std::sin(0.37 * (r + 1) + 0.71 * (c + 1)), r, c);
  return W;
}

// Central finite-difference check of getGradParam(p, X, X2, cov) against sum(cov .* dK/dtheta_p).
static void fdCheck(const string& label, CKern& k, const CMatrix& X, const CMatrix& X2)
{
  const unsigned int n = X.getRows(), m = X2.getRows();
  const CMatrix cov = weights(n, m);
  const double eps = 1e-6;
  double largest = 0.0;
  // Scale of the kernel itself: very smooth kernels (e.g. Matern-5/2 with a large lengthscale and
  // a short period) can have |K| ~ 1e-5, so an absolute threshold would be meaningless.
  CMatrix K0(n, m);
  k.compute(K0, X, X2);
  double kScale = 0.0;
  for(unsigned int r = 0; r < n; r++)
    for(unsigned int c = 0; c < m; c++)
      kScale = std::max(kScale, std::fabs(K0.getVal(r, c)));
  for(unsigned int p = 0; p < k.getNumParams(); p++)
  {
    const double orig = k.getParam(p);
    CMatrix Kp(n, m), Km(n, m);
    k.setParam(orig + eps, p); k.compute(Kp, X, X2);
    k.setParam(orig - eps, p); k.compute(Km, X, X2);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int r = 0; r < n; r++)
      for(unsigned int c = 0; c < m; c++)
        fd += cov.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
    largest = std::max(largest, std::fabs(fd));
    const double analytic = k.getGradParam(p, X, X2, cov);
    checkNear(label + " dK/dtheta_" + to_string(p), analytic, fd, 1e-6 * (1.0 + std::fabs(fd)));
  }
  // Guard against a vacuous pass: the finite differences must not all be ~0.
  checkTrue(label + " gradients are non-trivial", largest > 1e-3 * kScale);
}

static void testGradientsFD()
{
  struct Case { double variance, lengthscale, period; unsigned int nFreq; double lower, upper; };
  const Case cases[] = {
    {1.0, 1.0, 2.0 * M_PI, 10, 0.0, 4.0 * M_PI},
    {2.3, 0.7, 3.0, 6, 0.0, 4.0 * M_PI},
    {0.5, 2.5, 1.2, 4, -1.0, 3.0},
    {1.8, 0.2, 5.0, 12, 0.0, 10.0},
  };
  for(const Case& c : cases)
  {
    CPeriodicExpKern k(1, c.nFreq, c.lower, c.upper);
    k.setParam(c.variance, 0);
    k.setParam(c.lengthscale, 1);
    k.setParam(c.period, 2);
    // Inputs inside and outside [lower, upper]; the derivative identities are exact everywhere.
    CMatrix X = column(grid(9, c.lower - 1.0, c.upper + 1.0));
    CMatrix X2 = column(grid(7, c.lower - 0.5, c.upper + 0.5));
    const string tag = "var=" + to_string(c.variance) + " len=" + to_string(c.lengthscale)
                     + " per=" + to_string(c.period) + " nFreq=" + to_string(c.nFreq);
    fdCheck("self " + tag, k, X, X);
    fdCheck("cross " + tag, k, X, X2);
  }
}

// Finite-difference check of getGradX(g, X, row, X2) against d K(X, X2)[row, k] / d X[row, col].
static void fdCheckGradX(const string& label, CKern& k, const CMatrix& X, unsigned int row,
                         const CMatrix& X2, unsigned int col)
{
  const double eps = 1e-6;
  const unsigned int n = X.getRows(), m = X2.getRows();
  CMatrix g(m, X2.getCols());
  k.getGradX(g, X, row, X2, false);
  double largest = 0.0;
  for(unsigned int kk = 0; kk < m; kk++)
  {
    CMatrix Xp = X, Xm = X;
    Xp.setVal(X.getVal(row, col) + eps, row, col);
    Xm.setVal(X.getVal(row, col) - eps, row, col);
    CMatrix Kp(n, m), Km(n, m);
    k.compute(Kp, Xp, X2);
    k.compute(Km, Xm, X2);
    const double fd = (Kp.getVal(row, kk) - Km.getVal(row, kk)) / (2.0 * eps);
    largest = std::max(largest, std::fabs(fd));
    checkNear(label + " dK/dx row " + to_string(row) + " k " + to_string(kk) + " col " + to_string(col),
              g.getVal(kk, col), fd, 1e-6 * (1.0 + std::fabs(fd)));
  }
  checkTrue(label + " input gradient is non-trivial", largest > 1e-3);
}

// Finite-difference check of getDiagGradX against d K(x_i, x_i) / d X[i, col] (total derivative).
static void fdCheckDiagGradX(const string& label, CKern& k, const CMatrix& X, unsigned int col)
{
  const double eps = 1e-6;
  CMatrix g(X.getRows(), X.getCols());
  k.getDiagGradX(g, X, false);
  for(unsigned int i = 0; i < X.getRows(); i++)
  {
    CMatrix Xp = X, Xm = X;
    Xp.setVal(X.getVal(i, col) + eps, i, col);
    Xm.setVal(X.getVal(i, col) - eps, i, col);
    const double fd = (k.diagComputeElement(Xp, i) - k.diagComputeElement(Xm, i)) / (2.0 * eps);
    checkNear(label + " dKdiag/dx point " + to_string(i), g.getVal(i, col), fd, 1e-6 * (1.0 + std::fabs(fd)));
    // Columns the kernel does not read must have zero gradient.
    for(unsigned int j = 0; j < X.getCols(); j++)
      if(j != col)
        checkNear(label + " inactive column " + to_string(j), g.getVal(i, j), 0.0, 0.0);
  }
}

static void testGradientsX()
{
  CPeriodicExpKern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.6, 0);
  k.setParam(0.9, 1);
  k.setParam(2.7, 2);
  CMatrix X = column(grid(6, -1.0, 4.5));
  CMatrix X2 = column(grid(5, -0.5, 5.0));
  for(unsigned int row : {0u, 3u, 5u})
    fdCheckGradX("1-D", k, X, row, X2, 0);
  fdCheckGradX("1-D self", k, X, 2, X, 0);
  fdCheckDiagGradX("1-D", k, X, 0);

  // addG accumulates onto existing contents.
  CMatrix g0(X2.getRows(), 1), g1(X2.getRows(), 1);
  k.getGradX(g0, X, 1, X2, false);
  g1.setVals(0.5);
  k.getGradX(g1, X, 1, X2, true);
  double maxErr = 0.0;
  for(unsigned int i = 0; i < X2.getRows(); i++)
    maxErr = std::max(maxErr, std::fabs(g1.getVal(i, 0) - g0.getVal(i, 0) - 0.5));
  checkNear("getGradX addG accumulates", maxErr, 0.0, 1e-12);

  // Two input columns; the kernel reads only column 1.
  CPeriodicExpKern k2(1, 6, 0.0, 4.0 * M_PI);
  k2.setParam(1.6, 0);
  k2.setParam(0.9, 1);
  k2.setParam(2.7, 2);
  k2.setActiveDims({1});
  const unsigned int n = 6;
  CMatrix X2d(n, 2), X2e(5, 2);
  vector<double> xs = grid(n, -1.0, 4.5);
  vector<double> zs = grid(5, -0.5, 5.0);
  for(unsigned int i = 0; i < n; i++) { X2d.setVal(0.3 * i - 1.0, i, 0); X2d.setVal(xs[i], i, 1); }
  for(unsigned int i = 0; i < 5; i++) { X2e.setVal(-0.7 + 0.2 * i, i, 0); X2e.setVal(zs[i], i, 1); }
  for(unsigned int row : {1u, 4u})
    fdCheckGradX("two-column", k2, X2d, row, X2e, 1);
  fdCheckDiagGradX("two-column", k2, X2d, 1);
}

// CIP-004A Phase 2c: PeriodicMatern32 (GPy periodic.py). Same checks as the exponential kernel.
static void testMatern32Values()
{
  CPeriodicMatern32Kern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.7, 0);
  k.setParam(0.8, 1);
  k.setParam(2.5, 2);

  // Exact periodicity in the input.
  vector<double> x = grid(15, -1.0, 4.0);
  vector<double> xShift(x.size());
  for(unsigned int i = 0; i < x.size(); i++)
    xShift[i] = x[i] + 2.5;
  CMatrix X = column(x), XS = column(xShift);
  CMatrix K(x.size(), x.size()), KS(x.size(), x.size());
  k.compute(K, X, X);
  k.compute(KS, XS, X);
  checkNear("matern32 periodicity", maxAbsDiff(K, KS), 0.0, 1e-10);

  // Symmetry, Kdiag = diag(K), and positive semidefiniteness.
  const unsigned int n = 20;
  CMatrix Xg = column(grid(n, 0.0, 6.0));
  CMatrix Kg(n, n), Kg2(n, n);
  k.compute(Kg, Xg);
  k.compute(Kg2, Xg, Xg);
  checkNear("matern32 compute(K,X) == compute(K,X,X)", maxAbsDiff(Kg, Kg2), 0.0, 1e-14);
  double asym = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      asym = std::max(asym, std::fabs(Kg.getVal(i, j) - Kg.getVal(j, i)));
  checkNear("matern32 K(X,X) symmetric", asym, 0.0, 1e-12);
  for(unsigned int i = 0; i < n; i++)
    checkNear("matern32 Kdiag at " + to_string(i), k.diagComputeElement(Xg, i), Kg.getVal(i, i), 1e-12);
  for(unsigned int trial = 0; trial < 5; trial++)
  {
    double q = 0.0;
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
      {
        const double vi = std::sin(0.3 * (i + 1) * (trial + 1) + 0.1 * trial);
        const double vj = std::sin(0.3 * (j + 1) * (trial + 1) + 0.1 * trial);
        q += vi * Kg.getVal(i, j) * vj;
      }
    checkTrue("matern32 PSD trial " + to_string(trial), q >= -1e-10);
  }

  // Variance scales K linearly.
  CMatrix K1(n, n), K3(n, n);
  k.setParam(1.0, 0);
  k.compute(K1, Xg);
  k.setParam(3.0, 0);
  k.compute(K3, Xg);
  double maxErr = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      maxErr = std::max(maxErr, std::fabs(K3.getVal(i, j) - 3.0 * K1.getVal(i, j)));
  checkNear("matern32 variance scales K linearly", maxErr, 0.0, 1e-12);
}

static void testMatern32StreamAndGuards()
{
  CPeriodicMatern32Kern k(1, 5, 0.0, 4.0 * M_PI);
  k.setParam(2.2, 0);
  k.setParam(0.6, 1);
  k.setParam(1.9, 2);
  const unsigned int n = 12;
  CMatrix X = column(grid(n, -2.0, 5.0));
  CMatrix K(n, n);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("periodicmatern32 stream type", k2->getType() == "periodicmatern32");
  checkNear("periodicmatern32 stream variance", k2->getParam(0), 2.2, 1e-14);
  checkNear("periodicmatern32 stream lengthscale", k2->getParam(1), 0.6, 1e-14);
  checkNear("periodicmatern32 stream period", k2->getParam(2), 1.9, 1e-14);
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear("periodicmatern32 stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  CPeriodicMatern32Kern kc(k);
  CMatrix Kc(n, n);
  kc.compute(Kc, X);
  checkNear("periodicmatern32 copy keeps parameters", kc.getParam(0), 2.2, 1e-14);
  checkNear("periodicmatern32 copy K", maxAbsDiff(K, Kc), 0.0, 1e-12);

  bool threw = false;
  try { CPeriodicMatern32Kern bad(2, 5, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern32 rejects inDim != 1", threw);
  threw = false;
  try { CPeriodicMatern32Kern bad(1, 0, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern32 rejects n_freq < 1", threw);
  threw = false;
  try { CPeriodicMatern32Kern bad(1, 5, 2.0, 2.0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern32 rejects upper <= lower", threw);
  threw = false;
  try { k.setParam(0.0, 1); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern32 rejects zero lengthscale", threw);
}

static void testMatern32Gradients()
{
  struct Case { double variance, lengthscale, period; unsigned int nFreq; double lower, upper; };
  const Case cases[] = {
    {1.0, 1.0, 2.0 * M_PI, 10, 0.0, 4.0 * M_PI},
    {2.3, 0.7, 3.0, 6, 0.0, 4.0 * M_PI},
    {0.5, 2.5, 1.2, 4, -1.0, 3.0},
    {1.8, 0.2, 5.0, 12, 0.0, 10.0},
  };
  for(const Case& c : cases)
  {
    CPeriodicMatern32Kern k(1, c.nFreq, c.lower, c.upper);
    k.setParam(c.variance, 0);
    k.setParam(c.lengthscale, 1);
    k.setParam(c.period, 2);
    CMatrix X = column(grid(9, c.lower - 1.0, c.upper + 1.0));
    CMatrix X2 = column(grid(7, c.lower - 0.5, c.upper + 0.5));
    const string tag = "matern32 var=" + to_string(c.variance) + " len=" + to_string(c.lengthscale)
                     + " per=" + to_string(c.period) + " nFreq=" + to_string(c.nFreq);
    fdCheck("self " + tag, k, X, X);
    fdCheck("cross " + tag, k, X, X2);
  }

  CPeriodicMatern32Kern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.6, 0);
  k.setParam(0.9, 1);
  k.setParam(2.7, 2);
  CMatrix X = column(grid(6, -1.0, 4.5));
  CMatrix X2 = column(grid(5, -0.5, 5.0));
  for(unsigned int row : {0u, 3u, 5u})
    fdCheckGradX("matern32 1-D", k, X, row, X2, 0);
  fdCheckDiagGradX("matern32 1-D", k, X, 0);
}

// CIP-004A Phase 2d: PeriodicMatern52 (GPy periodic.py). Same checks as the Matern-3/2 kernel.
static void testMatern52Values()
{
  CPeriodicMatern52Kern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.7, 0);
  k.setParam(0.8, 1);
  k.setParam(2.5, 2);

  vector<double> x = grid(15, -1.0, 4.0);
  vector<double> xShift(x.size());
  for(unsigned int i = 0; i < x.size(); i++)
    xShift[i] = x[i] + 2.5;
  CMatrix X = column(x), XS = column(xShift);
  CMatrix K(x.size(), x.size()), KS(x.size(), x.size());
  k.compute(K, X, X);
  k.compute(KS, XS, X);
  checkNear("matern52 periodicity", maxAbsDiff(K, KS), 0.0, 1e-10);

  const unsigned int n = 20;
  CMatrix Xg = column(grid(n, 0.0, 6.0));
  CMatrix Kg(n, n), Kg2(n, n);
  k.compute(Kg, Xg);
  k.compute(Kg2, Xg, Xg);
  checkNear("matern52 compute(K,X) == compute(K,X,X)", maxAbsDiff(Kg, Kg2), 0.0, 1e-14);
  double asym = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      asym = std::max(asym, std::fabs(Kg.getVal(i, j) - Kg.getVal(j, i)));
  checkNear("matern52 K(X,X) symmetric", asym, 0.0, 1e-12);
  for(unsigned int i = 0; i < n; i++)
    checkNear("matern52 Kdiag at " + to_string(i), k.diagComputeElement(Xg, i), Kg.getVal(i, i), 1e-12);
  for(unsigned int trial = 0; trial < 5; trial++)
  {
    double q = 0.0;
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
      {
        const double vi = std::sin(0.3 * (i + 1) * (trial + 1) + 0.1 * trial);
        const double vj = std::sin(0.3 * (j + 1) * (trial + 1) + 0.1 * trial);
        q += vi * Kg.getVal(i, j) * vj;
      }
    checkTrue("matern52 PSD trial " + to_string(trial), q >= -1e-10);
  }

  CMatrix K1(n, n), K3(n, n);
  k.setParam(1.0, 0);
  k.compute(K1, Xg);
  k.setParam(3.0, 0);
  k.compute(K3, Xg);
  double maxErr = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      maxErr = std::max(maxErr, std::fabs(K3.getVal(i, j) - 3.0 * K1.getVal(i, j)));
  checkNear("matern52 variance scales K linearly", maxErr, 0.0, 1e-12);
}

static void testMatern52StreamAndGuards()
{
  CPeriodicMatern52Kern k(1, 5, 0.0, 4.0 * M_PI);
  k.setParam(2.2, 0);
  k.setParam(0.6, 1);
  k.setParam(1.9, 2);
  const unsigned int n = 12;
  CMatrix X = column(grid(n, -2.0, 5.0));
  CMatrix K(n, n);
  k.compute(K, X);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("periodicmatern52 stream type", k2->getType() == "periodicmatern52");
  checkNear("periodicmatern52 stream variance", k2->getParam(0), 2.2, 1e-14);
  checkNear("periodicmatern52 stream lengthscale", k2->getParam(1), 0.6, 1e-14);
  checkNear("periodicmatern52 stream period", k2->getParam(2), 1.9, 1e-14);
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear("periodicmatern52 stream round-trip K", maxAbsDiff(K, K2), 0.0, 1e-12);

  CPeriodicMatern52Kern kc(k);
  CMatrix Kc(n, n);
  kc.compute(Kc, X);
  checkNear("periodicmatern52 copy keeps parameters", kc.getParam(0), 2.2, 1e-14);
  checkNear("periodicmatern52 copy K", maxAbsDiff(K, Kc), 0.0, 1e-12);

  bool threw = false;
  try { CPeriodicMatern52Kern bad(2, 5, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern52 rejects inDim != 1", threw);
  threw = false;
  try { CPeriodicMatern52Kern bad(1, 0, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern52 rejects n_freq < 1", threw);
  threw = false;
  try { CPeriodicMatern52Kern bad(1, 5, 2.0, 2.0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern52 rejects upper <= lower", threw);
  threw = false;
  try { k.setParam(0.0, 1); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("periodicmatern52 rejects zero lengthscale", threw);
}

static void testMatern52Gradients()
{
  struct Case { double variance, lengthscale, period; unsigned int nFreq; double lower, upper; };
  const Case cases[] = {
    {1.0, 1.0, 2.0 * M_PI, 10, 0.0, 4.0 * M_PI},
    {2.3, 0.7, 3.0, 6, 0.0, 4.0 * M_PI},
    {0.5, 2.5, 1.2, 4, -1.0, 3.0},
    {1.8, 0.2, 5.0, 12, 0.0, 10.0},
  };
  for(const Case& c : cases)
  {
    CPeriodicMatern52Kern k(1, c.nFreq, c.lower, c.upper);
    k.setParam(c.variance, 0);
    k.setParam(c.lengthscale, 1);
    k.setParam(c.period, 2);
    CMatrix X = column(grid(9, c.lower - 1.0, c.upper + 1.0));
    CMatrix X2 = column(grid(7, c.lower - 0.5, c.upper + 0.5));
    const string tag = "matern52 var=" + to_string(c.variance) + " len=" + to_string(c.lengthscale)
                     + " per=" + to_string(c.period) + " nFreq=" + to_string(c.nFreq);
    fdCheck("self " + tag, k, X, X);
    fdCheck("cross " + tag, k, X, X2);
  }

  CPeriodicMatern52Kern k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.6, 0);
  k.setParam(0.9, 1);
  k.setParam(2.7, 2);
  CMatrix X = column(grid(6, -1.0, 4.5));
  CMatrix X2 = column(grid(5, -0.5, 5.0));
  for(unsigned int row : {0u, 3u, 5u})
    fdCheckGradX("matern52 1-D", k, X, row, X2, 0);
  fdCheckDiagGradX("matern52 1-D", k, X, 0);
}

// CIP-0066 Phase 2: AperiodicMatern32/52 (GPy 1.20): K = Matern(variance, lengthscale) minus
// PeriodicMatern(variance, lengthscale, period).
template <class TAper>
static void testAperiodicApi(const string& tag);

template <class TAper, class TMatern, class TPer>
static void testAperiodic(const string& tag)
{
  TAper k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.7, 0);
  k.setParam(0.8, 1);
  k.setParam(2.5, 2);
  checkTrue(tag + " default name", k.getName() == (tag == "aperiodicmatern32" ? "AperiodicMatern32" : "AperiodicMatern52"));
  checkTrue(tag + " type", k.getType() == tag);

  // Decomposition against the two component kernels.
  const unsigned int n = 18;
  CMatrix X = column(grid(n, -1.0, 6.0));
  CMatrix X2 = column(grid(7, -0.5, 5.5));
  TMatern km(1);
  km.setParam(0.8, 0);  // Matern order: lengthscale, variance
  km.setParam(1.7, 1);
  TPer kp(1, 6, 0.0, 4.0 * M_PI);
  kp.setParam(1.7, 0);
  kp.setParam(0.8, 1);
  kp.setParam(2.5, 2);
  CMatrix K(n, 7), Km(n, 7), Kp(n, 7);
  k.compute(K, X, X2);
  km.compute(Km, X, X2);
  kp.compute(Kp, X, X2);
  Km.axpy(Kp, -1.0);
  checkNear(tag + " K = Matern - periodic", maxAbsDiff(K, Km), 0.0, 1e-12);

  CMatrix Kg(n, n), Kg2(n, n);
  k.compute(Kg, X);
  k.compute(Kg2, X, X);
  checkNear(tag + " compute(K,X) == compute(K,X,X)", maxAbsDiff(Kg, Kg2), 0.0, 1e-13);
  for(unsigned int i = 0; i < n; i++)
    checkNear(tag + " Kdiag at " + to_string(i), k.diagComputeElement(X, i), Kg.getVal(i, i), 1e-12);
  double asym = 0.0;
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      asym = std::max(asym, std::fabs(Kg.getVal(i, j) - Kg.getVal(j, i)));
  checkNear(tag + " symmetric", asym, 0.0, 1e-12);
  for(unsigned int trial = 0; trial < 5; trial++)
  {
    double q = 0.0;
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
        q += std::sin(0.3 * (i + 1) * (trial + 1)) * Kg.getVal(i, j) * std::sin(0.3 * (j + 1) * (trial + 1));
    checkTrue(tag + " PSD trial " + to_string(trial), q >= -1e-10);
  }

  // Stream round-trip, copy and clone.
  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> kr(readKernFromStream(ss));
  checkTrue(tag + " stream type", kr->getType() == tag);
  checkTrue(tag + " stream equals", kr->equals(k));
  CMatrix Kr(n, n);
  kr->compute(Kr, X);
  checkNear(tag + " stream round-trip K", maxAbsDiff(Kg, Kr), 0.0, 1e-12);
  TAper kc(k);
  CMatrix Kc(n, n);
  kc.compute(Kc, X);
  checkNear(tag + " copy K", maxAbsDiff(Kg, Kc), 0.0, 1e-12);
  unique_ptr<CKern> kcl(k.clone());
  kcl->setParam(3.0, 2);
  checkNear(tag + " clone is independent", k.getParam(2), 2.5, 0.0);

  // Guards.
  bool threw = false;
  try { TAper bad(2, 5, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " rejects inDim != 1", threw);
  threw = false;
  try { TAper bad(1, 0, 0.0, 4.0 * M_PI); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " rejects n_freq < 1", threw);
  threw = false;
  try { TAper bad(1, 5, 2.0, 2.0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " rejects upper <= lower", threw);
  threw = false;
  try { k.setParam(-1.0, 0); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " rejects negative variance", threw);
  checkNear(tag + " failed setParam leaves variance", k.getParam(0), 1.7, 0.0);

  // Parameter gradients, per-index and bulk.
  struct Case { double variance, lengthscale, period; unsigned int nFreq; double lower, upper; };
  const Case cases[] = {
    {1.0, 1.0, 2.0 * M_PI, 10, 0.0, 4.0 * M_PI},
    {2.3, 0.7, 3.0, 6, 0.0, 4.0 * M_PI},
    {0.5, 2.5, 1.2, 4, -1.0, 3.0},
  };
  for(const Case& c : cases)
  {
    TAper kk(1, c.nFreq, c.lower, c.upper);
    kk.setParam(c.variance, 0);
    kk.setParam(c.lengthscale, 1);
    kk.setParam(c.period, 2);
    CMatrix Xa = column(grid(9, c.lower - 1.0, c.upper + 1.0));
    CMatrix Xb = column(grid(7, c.lower - 0.5, c.upper + 0.5));
    const string ctag = tag + " var=" + to_string(c.variance) + " len=" + to_string(c.lengthscale);
    fdCheck("self " + ctag, kk, Xa, Xa);
    fdCheck("cross " + ctag, kk, Xa, Xb);
    const CMatrix cov = weights(9, 7);
    CMatrix g(1, 3);
    kk.getGradParams(g, Xa, Xb, cov, false);
    for(unsigned int p = 0; p < 3; p++)
      checkNear(ctag + " bulk grad " + to_string(p), g.getVal(p), kk.getGradParam(p, Xa, Xb, cov), 1e-12);
  }

  // Input gradients, 1-D and with the input in the second of two columns.
  CMatrix Xs = column(grid(6, -1.0, 4.5));
  for(unsigned int row : {0u, 3u, 5u})
    fdCheckGradX(tag + " 1-D", k, Xs, row, X2, 0);
  fdCheckDiagGradX(tag + " 1-D", k, Xs, 0);
  TAper k2(1, 6, 0.0, 4.0 * M_PI);
  k2.setParam(1.6, 0);
  k2.setParam(0.9, 1);
  k2.setParam(2.7, 2);
  k2.setActiveDims({1});
  CMatrix X2d(6, 2), X2e(5, 2);
  vector<double> xs = grid(6, -1.0, 4.5), zs = grid(5, -0.5, 5.0);
  for(unsigned int i = 0; i < 6; i++) { X2d.setVal(0.3 * i - 1.0, i, 0); X2d.setVal(xs[i], i, 1); }
  for(unsigned int i = 0; i < 5; i++) { X2e.setVal(-0.7 + 0.2 * i, i, 0); X2e.setVal(zs[i], i, 1); }
  for(unsigned int row : {1u, 4u})
  {
    fdCheckGradX(tag + " two-column", k2, X2d, row, X2e, 1);
    CMatrix g(5, 2);
    k2.getGradX(g, X2d, row, X2e, false);
    for(unsigned int i = 0; i < 5; i++)
      checkNear(tag + " two-column inactive gradX", g.getVal(i, 0), 0.0, 0.0);
  }
  fdCheckDiagGradX(tag + " two-column", k2, X2d, 1);

  testAperiodicApi<TAper>(tag);
}

// Accessors, the self-covariance and prior-regularised gradient paths, addG accumulation,
// index and stream guards, and GPy name resolution inside a compound kernel.
template <class TAper>
static void testAperiodicApi(const string& tag)
{
  TAper k(1, 6, 0.0, 4.0 * M_PI);
  k.setParam(1.4, 0);
  k.setParam(0.9, 1);
  k.setParam(2.6, 2);
  checkTrue(tag + " getNFreq", k.getNFreq() == 6);
  checkNear(tag + " getLower", k.getLower(), 0.0, 0.0);
  checkNear(tag + " getUpper", k.getUpper(), 4.0 * M_PI, 0.0);
  checkNear(tag + " getWhite", k.getWhite(), 0.0, 0.0);
  k.setVariance(2.1);
  checkNear(tag + " setVariance/getVariance", k.getVariance(), 2.1, 0.0);
  checkNear(tag + " setVariance sets param 0", k.getParam(0), 2.1, 0.0);

  const unsigned int n = 8;
  CMatrix X = column(grid(n, -1.0, 5.0));
  // The self-covariance overloads take a symmetric covariance gradient.
  CMatrix cov = weights(n, n);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < i; j++)
    {
      const double s = 0.5 * (cov.getVal(i, j) + cov.getVal(j, i));
      cov.setVal(s, i, j);
      cov.setVal(s, j, i);
    }
  cov.setSymmetric(true);
  CMatrix gSelf(1, 3), gCross(1, 3);
  k.getGradParams(gSelf, X, cov, false);
  k.getGradParams(gCross, X, X, cov, false);
  for(unsigned int p = 0; p < 3; p++)
  {
    checkNear(tag + " self bulk grad " + to_string(p), gSelf.getVal(p), gCross.getVal(p), 1e-12);
    checkNear(tag + " self getGradParam " + to_string(p), k.getGradParam(p, X, cov), gSelf.getVal(p), 1e-12);
  }

  // regularise=true adds the prior gradient on top of the likelihood part.
  CGaussianDist* prior = new CGaussianDist();
  prior->setParam(1.0, 0);
  k.addPrior(prior, 0);
  CMatrix priorOnly(1, 3);
  priorOnly.zeros();
  k.addPriorGrad(priorOnly);
  checkTrue(tag + " prior gradient is non-zero", std::fabs(priorOnly.getVal(0)) > 1e-6);
  CMatrix gRegSelf(1, 3), gRegCross(1, 3);
  k.getGradParams(gRegSelf, X, cov, true);
  k.getGradParams(gRegCross, X, X, cov, true);
  for(unsigned int p = 0; p < 3; p++)
  {
    checkNear(tag + " regularised self grad " + to_string(p),
              gRegSelf.getVal(p), gSelf.getVal(p) + priorOnly.getVal(p), 1e-12);
    checkNear(tag + " regularised cross grad " + to_string(p),
              gRegCross.getVal(p), gCross.getVal(p) + priorOnly.getVal(p), 1e-12);
  }

  // addG accumulates onto existing contents.
  CMatrix X2 = column(grid(5, -0.5, 4.0));
  CMatrix g0(5, 1), g1(5, 1);
  k.getGradX(g0, X, 2, X2, false);
  g1.setVals(0.5);
  k.getGradX(g1, X, 2, X2, true);
  double maxErr = 0.0;
  for(unsigned int i = 0; i < 5; i++)
    maxErr = std::max(maxErr, std::fabs(g1.getVal(i, 0) - g0.getVal(i, 0) - 0.5));
  checkNear(tag + " getGradX addG accumulates", maxErr, 0.0, 1e-12);
  CMatrix d0(n, 1), d1(n, 1);
  k.getDiagGradX(d0, X, false);
  d1.setVals(0.25);
  k.getDiagGradX(d1, X, true);
  maxErr = 0.0;
  for(unsigned int i = 0; i < n; i++)
    maxErr = std::max(maxErr, std::fabs(d1.getVal(i, 0) - d0.getVal(i, 0) - 0.25));
  checkNear(tag + " getDiagGradX addG accumulates", maxErr, 0.0, 1e-12);

  // Parameter index guards.
  bool threw = false;
  try { k.setParam(1.0, 3); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " setParam rejects index 3", threw);
  threw = false;
  try { k.getParam(3); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " getParam rejects index 3", threw);
  threw = false;
  try { k.getGradParam(3, X, X, cov); } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " getGradParam rejects index 3", threw);

  CMatrix Kfull(X.getRows(), X.getRows());
  k.compute(Kfull, X);
  double maxElemDiff = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X.getRows(); j++)
      maxElemDiff = std::max(maxElemDiff, std::fabs(k.computeElement(X, i, X, j) - Kfull.getVal(i, j)));
  checkTrue(tag + " computeElement matches compute", maxElemDiff < 1e-10);

  std::unique_ptr<CKern> kc(k.clone());
  CMatrix Kclone(X.getRows(), X.getRows());
  kc->compute(Kclone, X);
  double maxCloneDiff = 0.0;
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X.getRows(); j++)
      maxCloneDiff = std::max(maxCloneDiff, std::fabs(Kclone.getVal(i, j) - Kfull.getVal(i, j)));
  checkTrue(tag + " clone matches original", maxCloneDiff < 1e-12 && kc->getType() == k.getType());

  // More than one active dimension is rejected at use.
  TAper kd(1, 6, 0.0, 4.0 * M_PI);
  CMatrix X3(4, 3);
  for(unsigned int i = 0; i < 4; i++)
    for(unsigned int j = 0; j < 3; j++)
      X3.setVal(0.2 * i + 0.1 * j, i, j);
  threw = false;
  try
  {
    kd.setInputDim(2);
    kd.setActiveDims({0, 2});
    CMatrix K3(4, 4);
    kd.compute(K3, X3);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue(tag + " rejects two active dimensions", threw);

  // Corrupt streams: wrong parameter count, then n_freq < 1.
  TAper ks(1, 6, 0.0, 4.0 * M_PI);
  stringstream good;
  writeKernToStream(ks, good);
  const string text = good.str();
  const auto corrupt = [&](const string& from, const string& to) {
    string s = text;
    const size_t pos = s.find(from);
    checkTrue(tag + " stream contains '" + from + "'", pos != string::npos);
    if(pos != string::npos)
      s.replace(pos, from.size(), to);
    return s;
  };
  for(const auto& edit : {make_pair(string("numParams=3"), string("numParams=2")),
                          make_pair(string("nFreq=6"), string("nFreq=0"))})
  {
    stringstream bad(corrupt(edit.first, edit.second));
    threw = false;
    try { unique_ptr<CKern> kb(readKernFromStream(bad)); } catch(const ndlexceptions::Error&) { threw = true; }
    checkTrue(tag + " stream rejects " + edit.second, threw);
  }

  // GPy names resolve the component inside a compound kernel.
  CCmpndKern cmp(1);
  cmp.addKern(std::make_unique<CRbfKern>(1));
  cmp.addKern(std::make_unique<TAper>(1, 6, 0.0, 4.0 * M_PI));
  const string gpyName = tag == "aperiodicmatern32" ? "AperiodicMatern32" : "AperiodicMatern52";
  const string gpyAlias = tag == "aperiodicmatern32" ? "aperiodic_Matern32" : "aperiodic_Matern52";
  checkTrue(tag + " gpyComponentName", k.gpyComponentName() == gpyName);
  checkTrue(tag + " findComponent by GPy name", cmp.findComponent(gpyName) == 1);
  checkTrue(tag + " findComponent by GPy alias", cmp.findComponent(gpyAlias) == 1);
}

int main()
{
  try
  {
    testPeriodicity();
    testSymmetryPsdDiag();
    testVarianceScaling();
    testStreamRoundTrip();
    testGuards();
    testGradientsFD();
    testGradientsX();
    testMatern32Values();
    testMatern32StreamAndGuards();
    testMatern32Gradients();
    testMatern52Values();
    testMatern52StreamAndGuards();
    testMatern52Gradients();
    testAperiodic<CAperiodicMatern32Kern, CMatern32Kern, CPeriodicMatern32Kern>("aperiodicmatern32");
    testAperiodic<CAperiodicMatern52Kern, CMatern52Kern, CPeriodicMatern52Kern>("aperiodicmatern52");
  }
  catch(const exception& e)
  {
    cerr << "UNCAUGHT EXCEPTION: " << e.what() << endl;
    return 1;
  }
  if(nFail == 0)
  {
    cout << "testGpyPhase2Kern: ALL PASSED" << endl;
    return 0;
  }
  cerr << "testGpyPhase2Kern: " << nFail << " FAILED" << endl;
  return 1;
}
