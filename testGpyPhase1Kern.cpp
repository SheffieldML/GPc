// CIP-004A Phase 1: unit tests for the GPy-parity static and precomputed kernels.
//   1. WienerVelocity: closed form min^3/3 + |t-t'| min^2/2 (times variance),
//      Kdiag = variance |t|^3 / 3, identical to CIntegratedBrownianKern, and
//      gpyComponentName() == "WienerVelocity".
//   2. Fixed: K(X,X) = variance*C, cross-covariances zero, row-count guard,
//      analytic and finite-difference parameter gradients, stream round-trip.
//   3. Precomputed: K(x,x') = variance*C(idx(x), idx(x')), out-of-range index
//      rejected, inDim != 1 rejected, gradients, stream round-trip.
//   4. WhiteHeteroscedastic: K(X,X) = diag(variances) on the training set, zero
//      cross-covariance, per-point gradients, stream round-trip.
//   5. Tensor guard: fixed and whitehetero cannot be multiplied inside a tensor.

#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <algorithm>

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

// Gaussian-kernel SPD matrix on 0..n-1 with a small nugget.
static CMatrix spdMatrix(unsigned int n)
{
  CMatrix C(n, n);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
    {
      double d = static_cast<double>(i) - static_cast<double>(j);
      C.setVal(std::exp(-0.5 * d * d / 2.0) + (i == j ? 0.1 : 0.0), i, j);
    }
  return C;
}

// Deterministic non-uniform weights for covGrad.
static CMatrix weights(unsigned int rows, unsigned int cols)
{
  CMatrix W(rows, cols);
  for(unsigned int r = 0; r < rows; r++)
    for(unsigned int c = 0; c < cols; c++)
      W.setVal(std::sin(0.37 * (r + 1) + 0.71 * (c + 1)), r, c);
  return W;
}

// Finite-difference check of getGradParams for K(X,X) against cov weights.
static void fdCheckSelf(const string& label, CKern& k, const CMatrix& X, double tol)
{
  const unsigned int n = X.getRows();
  const unsigned int nP = k.getNumParams();
  const CMatrix cov = weights(n, n);
  const double eps = 1e-6;
  CMatrix g(1, nP);
  k.getGradParams(g, X, cov, false);
  for(unsigned int p = 0; p < nP; p++)
  {
    double orig = k.getParam(p);
    CMatrix Kp(n, n), Km(n, n);
    k.setParam(orig + eps, p); k.compute(Kp, X);
    k.setParam(orig - eps, p); k.compute(Km, X);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int r = 0; r < n; r++)
      for(unsigned int c = 0; c < n; c++)
        fd += cov.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
    checkNear(label + " gradParams p=" + k.getParamName(p), g.getVal(p), fd, tol);
  }
}

// Finite-difference check of getGradParams for K(X,X2).
static void fdCheckCross(const string& label, CKern& k, const CMatrix& X, const CMatrix& X2, double tol)
{
  const unsigned int n = X.getRows(), m = X2.getRows();
  const unsigned int nP = k.getNumParams();
  const CMatrix cov = weights(n, m);
  const double eps = 1e-6;
  CMatrix g(1, nP);
  k.getGradParams(g, X, X2, cov, false);
  for(unsigned int p = 0; p < nP; p++)
  {
    double orig = k.getParam(p);
    CMatrix Kp(n, m), Km(n, m);
    k.setParam(orig + eps, p); k.compute(Kp, X, X2);
    k.setParam(orig - eps, p); k.compute(Km, X, X2);
    k.setParam(orig, p);
    double fd = 0.0;
    for(unsigned int r = 0; r < n; r++)
      for(unsigned int c = 0; c < m; c++)
        fd += cov.getVal(r, c) * (Kp.getVal(r, c) - Km.getVal(r, c)) / (2.0 * eps);
    checkNear(label + " cross gradParams p=" + k.getParamName(p), g.getVal(p), fd, tol);
  }
}

static double maxAbsDiff(const CMatrix& A, const CMatrix& B)
{
  double m = 0.0;
  for(unsigned int r = 0; r < A.getRows(); r++)
    for(unsigned int c = 0; c < A.getCols(); c++)
      m = std::max(m, std::fabs(A.getVal(r, c) - B.getVal(r, c)));
  return m;
}

static void testWienerVelocity()
{
  const double sigma = 1.7;
  const vector<double> ts = {0.3, 1.1, 2.0, 3.5};
  CMatrix X = column(ts);

  CKern* wv = new CWienerVelocityKern(1);
  wv->setParam(sigma, 0);

  checkTrue("WienerVelocity type", wv->getType() == "wienervelocity");
  checkTrue("WienerVelocity gpyComponentName", wv->gpyComponentName() == "WienerVelocity");

  // Closed form for same-signed inputs: sigma*(m^3/3 + |t-t'| m^2/2), m = min(t,t').
  CMatrix K(ts.size(), ts.size());
  wv->compute(K, X);
  for(unsigned int i = 0; i < ts.size(); i++)
    for(unsigned int j = 0; j < ts.size(); j++)
    {
      double m = std::min(ts[i], ts[j]);
      double want = sigma * (m * m * m / 3.0 + std::fabs(ts[i] - ts[j]) * m * m / 2.0);
      checkNear("WienerVelocity K(" + to_string(i) + "," + to_string(j) + ")", K.getVal(i, j), want, 1e-12);
    }

  CMatrix Kdiag(ts.size(), 1);
  wv->diagCompute(Kdiag, X);
  for(unsigned int i = 0; i < ts.size(); i++)
    checkNear("WienerVelocity Kdiag " + to_string(i), Kdiag.getVal(i, 0), sigma * ts[i] * ts[i] * ts[i] / 3.0, 1e-12);

  // Must agree with the IntegratedBrownian kernel it is built on.
  CIntegratedBrownianKern ib(1);
  ib.setParam(sigma, 0);
  CMatrix Kib(ts.size(), ts.size());
  ib.compute(Kib, X);
  checkNear("WienerVelocity == IntegratedBrownian", maxAbsDiff(K, Kib), 0.0, 1e-14);

  fdCheckSelf("WienerVelocity", *wv, X, 1e-5);

  stringstream ss;
  writeKernToStream(*wv, ss);
  unique_ptr<CKern> wv2(readKernFromStream(ss));
  checkTrue("WienerVelocity stream type", wv2->getType() == "wienervelocity");
  CMatrix K2(ts.size(), ts.size());
  wv2->compute(K2, X);
  checkNear("WienerVelocity stream round-trip", maxAbsDiff(K, K2), 0.0, 1e-14);

  delete wv;
}

static void testFixed()
{
  const unsigned int n = 5;
  CMatrix C = spdMatrix(n);
  CMatrix X = column({0.0, 1.0, 2.0, 3.0, 4.0});
  CMatrix X2 = column({0.5, 2.5, 4.5});

  CFixedKern k(1, C);
  k.setParam(0.8, 0);
  checkTrue("Fixed gpyComponentName", k.gpyComponentName() == "fixed");

  CMatrix K(n, n);
  k.compute(K, X);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      checkNear("Fixed K(" + to_string(i) + "," + to_string(j) + ")", K.getVal(i, j), 0.8 * C.getVal(i, j), 1e-14);

  CMatrix Kdiag(n, 1);
  k.diagCompute(Kdiag, X);
  for(unsigned int i = 0; i < n; i++)
    checkNear("Fixed Kdiag " + to_string(i), Kdiag.getVal(i, 0), 0.8 * C.getVal(i, i), 1e-14);

  CMatrix Kx(n, X2.getRows());
  k.compute(Kx, X, X2);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      checkNear("Fixed cross zero", Kx.getVal(i, j), 0.0, 1e-14);

  // Training-set guard: X with the wrong number of rows must throw.
  bool threw = false;
  try {
    CMatrix X4 = column({0.0, 1.0, 2.0, 3.0});
    CMatrix K4(4, 4);
    k.compute(K4, X4);
  } catch(const ndlexceptions::Error&) { threw = true; }
  checkTrue("Fixed rejects wrong row count", threw);

  fdCheckSelf("Fixed", k, X, 1e-5);
  fdCheckCross("Fixed", k, X, X2, 1e-5);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear("Fixed stream round-trip", maxAbsDiff(K, K2), 0.0, 1e-14);

  // Copy constructor must keep the variance (setInputDim resets it internally).
  CFixedKern kc(k);
  checkNear("Fixed copy keeps variance", kc.getParam(0), 0.8, 1e-14);
  CMatrix Kc(n, n);
  kc.compute(Kc, X);
  checkNear("Fixed copy K", maxAbsDiff(K, Kc), 0.0, 1e-14);
}

static void testPrecomputed()
{
  CMatrix C = spdMatrix(4);
  // Index column: each row is an index into C.
  CMatrix X = column({0.0, 1.0, 2.0, 3.0, 1.0, 2.0});
  CMatrix X2 = column({3.0, 0.0});

  CPrecomputedKern k(1, C);
  k.setParam(1.3, 0);
  checkTrue("Precomputed gpyComponentName", k.gpyComponentName() == "precomputed");

  CMatrix K(X.getRows(), X.getRows());
  k.compute(K, X);
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X.getRows(); j++)
    {
      unsigned int u = static_cast<unsigned int>(X.getVal(i, 0));
      unsigned int v = static_cast<unsigned int>(X.getVal(j, 0));
      checkNear("Precomputed K(" + to_string(i) + "," + to_string(j) + ")", K.getVal(i, j), 1.3 * C.getVal(u, v), 1e-14);
    }

  CMatrix Kx(X.getRows(), X2.getRows());
  k.compute(Kx, X, X2);
  for(unsigned int i = 0; i < X.getRows(); i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
    {
      unsigned int u = static_cast<unsigned int>(X.getVal(i, 0));
      unsigned int v = static_cast<unsigned int>(X2.getVal(j, 0));
      checkNear("Precomputed cross", Kx.getVal(i, j), 1.3 * C.getVal(u, v), 1e-14);
    }

  fdCheckSelf("Precomputed", k, X, 1e-5);
  fdCheckCross("Precomputed", k, X, X2, 1e-5);

  // Out-of-range index must be rejected.
  bool threwIdx = false;
  try {
    CMatrix Xbad = column({0.0, 4.0});
    CMatrix Kb(2, 2);
    k.compute(Kb, Xbad);
  } catch(const ndlexceptions::Error&) { threwIdx = true; }
  checkTrue("Precomputed rejects out-of-range index", threwIdx);

  // Precomputed is a 1-D index kernel.
  bool threwDim = false;
  try {
    CPrecomputedKern bad(2, C);
  } catch(const ndlexceptions::Error&) { threwDim = true; }
  checkTrue("Precomputed rejects inDim != 1", threwDim);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  CMatrix K2(X.getRows(), X.getRows());
  k2->compute(K2, X);
  checkNear("Precomputed stream round-trip", maxAbsDiff(K, K2), 0.0, 1e-14);
}

static void testWhiteHeteroscedastic()
{
  const vector<double> vars = {0.5, 1.0, 2.0, 0.25};
  const unsigned int n = vars.size();
  CMatrix X = column({0.0, 1.0, 2.0, 3.0});
  CMatrix X2 = column({0.5, 2.5});

  CWhiteHeteroscedasticKern k(1, n);
  checkTrue("WhiteHeteroscedastic numParams", k.getNumParams() == n);
  checkTrue("WhiteHeteroscedastic gpyComponentName", k.gpyComponentName() == "white_hetero");
  for(unsigned int i = 0; i < n; i++)
    k.setParam(vars[i], i);

  CMatrix K(n, n);
  k.compute(K, X);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < n; j++)
      checkNear("WhiteHet K(" + to_string(i) + "," + to_string(j) + ")", K.getVal(i, j), (i == j) ? vars[i] : 0.0, 1e-14);

  CMatrix Kdiag(n, 1);
  k.diagCompute(Kdiag, X);
  for(unsigned int i = 0; i < n; i++)
    checkNear("WhiteHet Kdiag " + to_string(i), Kdiag.getVal(i, 0), vars[i], 1e-14);

  // Off-training-set: diagonal is zero and cross-covariance is zero.
  CMatrix Kx(n, X2.getRows());
  k.compute(Kx, X, X2);
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j < X2.getRows(); j++)
      checkNear("WhiteHet cross zero", Kx.getVal(i, j), 0.0, 1e-14);
  CMatrix Kd2(X2.getRows(), 1);
  k.diagCompute(Kd2, X2);
  for(unsigned int j = 0; j < X2.getRows(); j++)
    checkNear("WhiteHet diag on new X zero", Kd2.getVal(j, 0), 0.0, 1e-14);

  checkNear("WhiteHet getVariance mean", k.getVariance(), (0.5 + 1.0 + 2.0 + 0.25) / 4.0, 1e-14);

  fdCheckSelf("WhiteHet", k, X, 1e-5);

  stringstream ss;
  writeKernToStream(k, ss);
  unique_ptr<CKern> k2(readKernFromStream(ss));
  checkTrue("WhiteHet stream type", k2->getType() == "whitehetero");
  CMatrix K2(n, n);
  k2->compute(K2, X);
  checkNear("WhiteHet stream round-trip", maxAbsDiff(K, K2), 0.0, 1e-14);
}

static void testTensorGuard()
{
  CMatrix C = spdMatrix(3);
  {
    CTensorKern t(1);
    bool threw = false;
    try {
      t.addKern(std::unique_ptr<CKern>(new CFixedKern(1, C)));
    } catch(const ndlexceptions::Error&) { threw = true; }
    checkTrue("tensor rejects fixed", threw);
  }
  {
    CTensorKern t(1);
    bool threw = false;
    try {
      t.addKern(std::unique_ptr<CKern>(new CWhiteHeteroscedasticKern(1, 3)));
    } catch(const ndlexceptions::Error&) { threw = true; }
    checkTrue("tensor rejects whitehetero", threw);
  }
}

int main()
{
  try
  {
    testWienerVelocity();
    testFixed();
    testPrecomputed();
    testWhiteHeteroscedastic();
    testTensorGuard();
  }
  catch(const exception& e)
  {
    cerr << "UNCAUGHT EXCEPTION: " << e.what() << endl;
    return 1;
  }
  if(nFail == 0)
  {
    cout << "testGpyPhase1Kern: ALL PASSED" << endl;
    return 0;
  }
  cerr << "testGpyPhase1Kern: " << nFail << " FAILED" << endl;
  return 1;
}
