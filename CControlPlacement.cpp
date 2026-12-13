#include "CControlPlacement.h"
#include "CControlVar.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"
#include "ndlutil.h"

#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

namespace {
std::string ftoa(double v)
{
  std::ostringstream os;
  os << v;
  return os.str();
}
}

using namespace std;

namespace {

void computeDiagSigma(const CMatrix& Kff, const CMatrix& A, const CMatrix& Kfc,
                      CMatrix& diagOut)
{
  const unsigned int N = Kff.getRows();
  diagOut.resize(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    double s = Kff.getVal(i, i);
    for(unsigned int m = 0; m < A.getCols(); m++)
      s -= A.getVal(i, m) * Kfc.getVal(i, m); // (A Kcf)_ii = sum_m A_im Kfc_im
    diagOut.setVal(s, i);
  }
}

unsigned int argmaxDiag(const CMatrix& diag)
{
  unsigned int best = 0;
  double bestVal = -numeric_limits<double>::infinity();
  for(unsigned int i = 0; i < diag.getRows(); i++)
  {
    const double v = diag.getVal(i);
    if(v > bestVal)
    {
      bestVal = v;
      best = i;
    }
  }
  return best;
}

void appendRow(CMatrix& Xc, const CMatrix& X, unsigned int row)
{
  const unsigned int M = Xc.getRows();
  const unsigned int d = X.getCols();
  CMatrix next(M + 1, d);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      next.setVal(Xc.getVal(i, j), i, j);
  for(unsigned int j = 0; j < d; j++)
    next.setVal(X.getVal(row, j), M, j);
  Xc.deepCopy(next);
}

void optimiseXc(CControlPlacement& place, unsigned int iters)
{
  place.setVerbosity(0);
  place.setDefaultOptimiser(COptimisable::SCG);
  place.setMaxIters(iters);
  place.setIterTerminate(true);
  place.scgOptimise();
}

} // namespace

CControlPlacement::CControlPlacement(const CKern& kernIn, const CMatrix& Xin,
                                     const CMatrix& XcIn)
  : kern(kernIn), X(Xin), Xc(XcIn),
    Kff(Xin.getRows(), Xin.getRows()),
    Kfc(Xin.getRows(), XcIn.getRows()),
    Kcc(XcIn.getRows(), XcIn.getRows()),
    A(Xin.getRows(), XcIn.getRows()),
    P(XcIn.getRows(), XcIn.getRows()),
    gKuu(XcIn.getRows(), XcIn.getRows()),
    gKuf(XcIn.getRows(), Xin.getRows()),
    gZ(XcIn.getRows(), Xin.getCols()),
    trKff(0.0), gVal(0.0), kccJit(0.0), factorsFresh(false)
{
  DIMENSIONMATCH(X.getCols() == Xc.getCols());
  if(Xc.getRows() == 0)
    throw ndlexceptions::Error("CControlPlacement: need at least one control input.");
  kern.compute(Kff, X);
  Kff.setSymmetric(true);
  trKff = Kff.trace();
  if(!(trKff > 0.0))
    throw ndlexceptions::Error("CControlPlacement: tr(Kff) must be positive.");
}

unsigned int CControlPlacement::getOptNumParams() const
{
  return Xc.getRows() * Xc.getCols();
}

void CControlPlacement::paramsFromXc(CMatrix& param) const
{
  const unsigned int M = Xc.getRows();
  const unsigned int d = Xc.getCols();
  param.resize(1, M * d);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      param.setVal(Xc.getVal(i, j), i * d + j);
}

void CControlPlacement::xcFromParams(const CMatrix& param)
{
  const unsigned int M = Xc.getRows();
  const unsigned int d = Xc.getCols();
  DIMENSIONMATCH(param.getRows() == 1);
  DIMENSIONMATCH(param.getCols() == M * d);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      Xc.setVal(param.getVal(i * d + j), i, j);
  factorsFresh = false;
}

void CControlPlacement::getOptParams(CMatrix& param) const
{
  paramsFromXc(param);
}

void CControlPlacement::setOptParams(const CMatrix& param)
{
  xcFromParams(param);
}

void CControlPlacement::setXc(const CMatrix& XcIn)
{
  DIMENSIONMATCH(XcIn.getCols() == X.getCols());
  if(XcIn.getRows() == 0)
    throw ndlexceptions::Error("CControlPlacement::setXc: empty Xc.");
  Xc.deepCopy(XcIn);
  Kfc.resize(X.getRows(), Xc.getRows());
  Kcc.resize(Xc.getRows(), Xc.getRows());
  A.resize(X.getRows(), Xc.getRows());
  P.resize(Xc.getRows(), Xc.getRows());
  gKuu.resize(Xc.getRows(), Xc.getRows());
  gKuf.resize(Xc.getRows(), X.getRows());
  gZ.resize(Xc.getRows(), X.getCols());
  factorsFresh = false;
}

void CControlPlacement::rebuildFactors() const
{
  if(factorsFresh)
    return;
  const unsigned int M = Xc.getRows();
  const unsigned int N = X.getRows();
  kern.compute(Kfc, X, Xc);
  kern.compute(Kcc, Xc);
  Kcc.setSymmetric(true);

  CMatrix Ucc(M, M);
  kccJit = jitChol(Ucc, Kcc, 20);
  P.resize(M, M);
  P.setSymmetric(true);
  P.pdinv(Ucc);

  A.resize(N, M);
  A.gemm(Kfc, P, 1.0, 0.0, "n", "n");

  double g = 0.0;
  for(unsigned int i = 0; i < N; i++)
  {
    double s = Kff.getVal(i, i);
    for(unsigned int m = 0; m < M; m++)
      s -= A.getVal(i, m) * Kfc.getVal(i, m);
    g += s;
  }
  gVal = g;
  factorsFresh = true;
}

double CControlPlacement::residualTraceFraction() const
{
  rebuildFactors();
  return gVal / trKff;
}

double CControlPlacement::computeObjectiveVal() const
{
  rebuildFactors();
  return gVal;
}

double CControlPlacement::computeObjectiveGradParams(CMatrix& g) const
{
  rebuildFactors();
  const unsigned int M = Xc.getRows();
  const unsigned int N = X.getRows();
  const unsigned int d = Xc.getCols();

  // gKuu = ∂G/∂Kcc = Aᵀ A
  gKuu.resize(M, M);
  gKuu.gemm(A, A, 1.0, 0.0, "t", "n");
  gKuu.setSymmetric(true);

  // gKuf = ∂G/∂Kuf = -2 Aᵀ, with Kuf = K(Xc, X) = Kfcᵀ (M×N)
  gKuf.resize(M, N);
  for(unsigned int m = 0; m < M; m++)
    for(unsigned int n = 0; n < N; n++)
      gKuf.setVal(-2.0 * A.getVal(n, m), m, n);

  gZ.resize(M, d);
  gZ.zeros();
  // inducingGradZ expects Z=Xc, X=training, gKuu, gKuf (M×N)
  kern.inducingGradZ(gZ, Xc, X, gKuu, gKuf, &Kcc, 0);

  g.resize(1, M * d);
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < d; j++)
      g.setVal(gZ.getVal(i, j), i * d + j);
  return gVal;
}

void placeControlInputs(const CKern& kern, const CMatrix& X, CMatrix& Xc,
                        const CControlPlacementOptions& opts)
{
  const unsigned int N = X.getRows();
  const unsigned int d = X.getCols();
  unsigned int maxM = opts.maxControl;
  if(maxM == 0)
    maxM = (N < 100u) ? N : 100u;
  if(maxM < 1)
    throw ndlexceptions::Error("placeControlInputs: maxControl must be ≥ 1.");

  CMatrix Kff(N, N);
  kern.compute(Kff, X);
  Kff.setSymmetric(true);
  const double trKff = Kff.trace();

  if(Xc.getRows() == 0)
  {
    // Seed m0 controls at the worst-explained training points (prior var = diag Kff).
    CMatrix diag(N, 1);
    for(unsigned int i = 0; i < N; i++)
      diag.setVal(Kff.getVal(i, i), i);
    Xc.resize(0, d);
    vector<char> used(N, 0);
    const unsigned int mStart = (opts.m0 < 1) ? 1u : opts.m0;
    for(unsigned int m = 0; m < mStart && m < maxM; m++)
    {
      unsigned int best = 0;
      double bestVal = -numeric_limits<double>::infinity();
      for(unsigned int i = 0; i < N; i++)
      {
        if(used[i]) continue;
        const double v = diag.getVal(i);
        if(v > bestVal)
        {
          bestVal = v;
          best = i;
        }
      }
      used[best] = 1;
      appendRow(Xc, X, best);
      // After adding a point at X[best], that diagonal residual drops; approximate
      // by zeroing so we pick distinct seeds.
      diag.setVal(0.0, best);
    }
  }
  DIMENSIONMATCH(Xc.getCols() == d);

  CControlPlacement place(kern, X, Xc);
  optimiseXc(place, opts.optimIters);
  if(place.lastKccJitter() > opts.maxKccJitter)
    throw ndlexceptions::Error(
        "placeControlInputs: Kcc jitter " + ftoa(place.lastKccJitter())
        + " exceeds maxKccJitter " + ftoa(opts.maxKccJitter)
        + " (control inputs too close).");
  Xc.deepCopy(place.getXc());

  while(place.residualTraceFraction() > opts.traceThreshold
        && Xc.getRows() < maxM)
  {
    // Rebuild diag(Σ) at current Xc and add the worst-explained training input.
    CMatrix Kfc(N, Xc.getRows());
    CMatrix Kcc(Xc.getRows(), Xc.getRows());
    kern.compute(Kfc, X, Xc);
    kern.compute(Kcc, Xc);
    Kcc.setSymmetric(true);
    CMatrix Ucc(Xc.getRows(), Xc.getRows());
    jitChol(Ucc, Kcc, 20);
    CMatrix P(Xc.getRows(), Xc.getRows());
    P.setSymmetric(true);
    P.pdinv(Ucc);
    CMatrix A(N, Xc.getRows());
    A.gemm(Kfc, P, 1.0, 0.0, "n", "n");
    CMatrix diag;
    computeDiagSigma(Kff, A, Kfc, diag);
    const unsigned int add = argmaxDiag(diag);
    appendRow(Xc, X, add);

    place.setXc(Xc);
    optimiseXc(place, opts.optimIters);
    if(place.lastKccJitter() > opts.maxKccJitter)
      throw ndlexceptions::Error(
          "placeControlInputs: Kcc jitter " + ftoa(place.lastKccJitter())
          + " exceeds maxKccJitter after growth.");
    Xc.deepCopy(place.getXc());
  }
  (void)trKff;
}

void adaptControlInputs(const CKern& kern, const CMatrix& X, CMatrix& Xc,
                        const CLatentLogLik& lik, const CMatrix* meanX,
                        const CMatrix* meanXc, unsigned long seed,
                        const CControlPlacementOptions& opts)
{
  placeControlInputs(kern, X, Xc, opts);
  if(!opts.adaptAccept)
    return;

  const unsigned int N = X.getRows();
  unsigned int maxM = opts.maxControl;
  if(maxM == 0)
    maxM = (N < 100u) ? N : 100u;

  CMatrix Kff(N, N);
  kern.compute(Kff, X);
  Kff.setSymmetric(true);

  for(;;)
  {
    CControlVar cv(kern, X, Xc, lik, meanX, meanXc, seed);
    CMatrix f0(N, 1);
    f0.zeros();
    if(meanX != 0)
      f0.deepCopy(*meanX);
    cv.initialiseFromLatent(f0);
    for(unsigned int s = 0; s < opts.pilotSweeps; s++)
      cv.sweep();
    // Per-sweep acceptance ≈ fraction of sweeps with ≥1 accept. Use site acceptRate
    // scaled by M as a proxy for per-sweep rate (paper: ~0.25 per sweep).
    const double perSweep = cv.acceptRate() * static_cast<double>(cv.numControl());
    if(perSweep >= opts.targetAccept || Xc.getRows() >= maxM)
      break;

    // Add at worst residual diagonal and re-place.
    CMatrix Kfc(N, Xc.getRows());
    CMatrix Kcc(Xc.getRows(), Xc.getRows());
    kern.compute(Kfc, X, Xc);
    kern.compute(Kcc, Xc);
    Kcc.setSymmetric(true);
    CMatrix Ucc(Xc.getRows(), Xc.getRows());
    jitChol(Ucc, Kcc, 20);
    CMatrix P(Xc.getRows(), Xc.getRows());
    P.setSymmetric(true);
    P.pdinv(Ucc);
    CMatrix A(N, Xc.getRows());
    A.gemm(Kfc, P, 1.0, 0.0, "n", "n");
    CMatrix diag;
    computeDiagSigma(Kff, A, Kfc, diag);
    appendRow(Xc, X, argmaxDiag(diag));

    CControlPlacementOptions priorOnly = opts;
    priorOnly.adaptAccept = false;
    // Re-optimise current set (no further prior growth beyond the one we added).
    CControlPlacement place(kern, X, Xc);
    optimiseXc(place, opts.optimIters);
    Xc.deepCopy(place.getXc());
    seed += 1; // fresh pilots
  }
}
