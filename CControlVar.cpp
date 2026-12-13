#include "CControlVar.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

#include <cmath>
#include <limits>

using namespace std;

CControlVar::CControlVar(const CKern& kern, const CMatrix& X, const CMatrix& Xc,
                         const CLatentLogLik& likIn, const CMatrix* meanX,
                         const CMatrix* meanXc, unsigned long seed)
  : lik(likIn), N(X.getRows()), M(Xc.getRows()), D(likIn.latentCols()),
    rank(0), mean(X.getRows(), 1), meanC(Xc.getRows(), 1),
    A(X.getRows(), Xc.getRows()), P(Xc.getRows(), Xc.getRows()),
    R(1, X.getRows()), Uff(X.getRows(), X.getRows()),
    Kfc(X.getRows(), Xc.getRows()), Kcc(Xc.getRows(), Xc.getRows()),
    state(X.getRows(), 1), fc(Xc.getRows(), 1), nuC(Xc.getRows(), 1),
    m(X.getRows(), 1), PnuC(Xc.getRows(), 1),
    mProp(X.getRows(), 1), fProp(X.getRows(), 1),
    eScratch(X.getRows(), 1), zScratch(1, 1),
    alphaScratch(X.getRows(), 1), ScScratch(Xc.getRows(), Xc.getRows()),
    currentLogLik(0.0), gOverTrKff(0.0), discardedTr(0.0), kccJit(0.0),
    nLikEvals(0), nProposed(0), nAccepted(0), haveState(false)
{
  if(D != 1)
    throw ndlexceptions::Error(
        "CControlVar: first delivery requires latentCols=1 (got "
        + ndlstrutil::itoa(D) + ").");
  if(M == 0)
    throw ndlexceptions::Error("CControlVar: need at least one control input.");
  DIMENSIONMATCH(lik.latentRows() == N);
  DIMENSIONMATCH(X.getCols() == Xc.getCols());
  if(meanX != 0)
  {
    DIMENSIONMATCH(meanX->getRows() == N);
    DIMENSIONMATCH(meanX->getCols() == 1);
    mean.deepCopy(*meanX);
  }
  else
    mean.zeros();
  if(meanXc != 0)
  {
    DIMENSIONMATCH(meanXc->getRows() == M);
    DIMENSIONMATCH(meanXc->getCols() == 1);
    meanC.deepCopy(*meanXc);
  }
  else
    meanC.zeros();

  CMatrix Kff(N, N);
  kern.compute(Kff, X);
  kern.compute(Kfc, X, Xc);
  kern.compute(Kcc, Xc);
  Kff.setSymmetric(true);
  Kcc.setSymmetric(true);

  const double trKff = Kff.trace();
  if(!(trKff > 0.0))
    throw ndlexceptions::Error("CControlVar: tr(Kff) must be positive.");

  // P = Kcc^{-1} via jitChol (M×M; well-conditioned after placement).
  CMatrix Ucc(M, M);
  kccJit = jitChol(Ucc, Kcc, 20);
  P.resize(M, M);
  P.setSymmetric(true);
  P.pdinv(Ucc);

  // A = Kfc P (N×M).
  A.resize(N, M);
  A.gemm(Kfc, P, 1.0, 0.0, "n", "n");

  // Σ = Kff - A Kcf = Kff - A Kfcᵀ.
  CMatrix Sigma(N, N);
  Sigma.deepCopy(Kff);
  Sigma.gemm(A, Kfc, -1.0, 1.0, "n", "t");
  Sigma.setSymmetric(true);

  double g = 0.0;
  for(unsigned int i = 0; i < N; i++)
    g += Sigma.getVal(i, i);
  gOverTrKff = g / trKff;

  // Factor Σ without jitter (pivoted Cholesky).
  CMatrix SigmaWork(Sigma);
  rank = SigmaWork.pivotedChol(R, discardedTr, 1e-10);
  if(rank == 0)
    throw ndlexceptions::Error(
        "CControlVar: pivotedChol returned rank 0 for conditional covariance.");
  zScratch.resize(rank, 1);

  // Kff Cholesky for initialiseFromLatent (exact conditional ν_c | ν).
  {
    CMatrix Utmp(N, N);
    jitChol(Utmp, Kff, 20);
    Uff.deepCopy(Utmp);
  }

  state.zeros();
  fc.zeros();
  nuC.zeros();
  m.zeros();
  PnuC.zeros();
  ndlutil::init_genrand(seed);
}

double CControlVar::acceptRate() const
{
  if(nProposed == 0)
    return 0.0;
  return static_cast<double>(nAccepted) / static_cast<double>(nProposed);
}

double CControlVar::evalLogLik(const CMatrix& f)
{
  nLikEvals++;
  return lik.logLik(f);
}

void CControlVar::recomputeCaches()
{
  // ν_c = f_c - μ_c
  for(unsigned int i = 0; i < M; i++)
    nuC.setVal(fc.getVal(i) - meanC.getVal(i), i);
  // m = A ν_c
  m.gemv(A, nuC, 1.0, 0.0, "n");
  // Pν_c = P ν_c
  PnuC.gemv(P, nuC, 1.0, 0.0, "n");
}

void CControlVar::setState(const CMatrix& f, const CMatrix& fcIn)
{
  DIMENSIONMATCH(f.getRows() == N);
  DIMENSIONMATCH(f.getCols() == 1);
  DIMENSIONMATCH(fcIn.getRows() == M);
  DIMENSIONMATCH(fcIn.getCols() == 1);
  state.deepCopy(f);
  fc.deepCopy(fcIn);
  recomputeCaches();
  currentLogLik = evalLogLik(state);
  haveState = true;
}

void CControlVar::initialiseFromLatent(const CMatrix& f)
{
  DIMENSIONMATCH(f.getRows() == N);
  DIMENSIONMATCH(f.getCols() == 1);
  state.deepCopy(f);

  // ν = f - μ
  for(unsigned int i = 0; i < N; i++)
    alphaScratch.setVal(f.getVal(i) - mean.getVal(i), i);

  // Solve Kff α = ν via Uᵀ U α = ν (U = Uff upper).
  Uff.setTriangular(true);
  {
    CMatrix rhs(N, 1);
    rhs.deepCopy(alphaScratch);
    rhs.trsm(Uff, 1.0, "L", "U", "T", "N");
    rhs.trsm(Uff, 1.0, "L", "U", "N", "N");
    alphaScratch.deepCopy(rhs);
  }

  // μ_{c|f} = Kcf α = Kfcᵀ α
  CMatrix muC(M, 1);
  muC.gemv(Kfc, alphaScratch, 1.0, 0.0, "t");

  // Σ_{c|f} = Kcc - Kfcᵀ Kff^{-1} Kfc = Kcc - Kfcᵀ B, B = Kff^{-1} Kfc.
  CMatrix B(N, M);
  B.deepCopy(Kfc);
  B.trsm(Uff, 1.0, "L", "U", "T", "N");
  B.trsm(Uff, 1.0, "L", "U", "N", "N");
  ScScratch.deepCopy(Kcc);
  ScScratch.gemm(Kfc, B, -1.0, 1.0, "t", "n");
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < i; j++)
    {
      const double v = 0.5 * (ScScratch.getVal(i, j) + ScScratch.getVal(j, i));
      ScScratch.setVal(v, i, j);
      ScScratch.setVal(v, j, i);
    }
  ScScratch.setSymmetric(true);

  // When Xc ⊂ X, Σ_{c|f} is numerically singular (delta conditional). Draw via
  // pivoted Cholesky; fall back to the conditional mean if rank is 0.
  nuC.deepCopy(muC);
  {
    CMatrix ScWork(ScScratch);
    ScWork.setSymmetric(true);
    CMatrix Rsc;
    double disc = 0.0;
    const unsigned int rSc = ScWork.pivotedChol(Rsc, disc, 1e-10);
    if(rSc > 0)
    {
      CMatrix zM(rSc, 1);
      for(unsigned int i = 0; i < rSc; i++)
        zM.setVal(ndlutil::randn(), i);
      CMatrix noiseDraw(M, 1);
      noiseDraw.gemv(Rsc, zM, 1.0, 0.0, "t");
      nuC.axpy(noiseDraw, 1.0);
    }
  }

  for(unsigned int i = 0; i < M; i++)
    fc.setVal(nuC.getVal(i) + meanC.getVal(i), i);

  recomputeCaches();
  currentLogLik = evalLogLik(state);
  haveState = true;
}

void CControlVar::drawResidual(CMatrix& e)
{
  for(unsigned int i = 0; i < rank; i++)
    zScratch.setVal(ndlutil::randn(), i);
  // e = Rᵀ z, R is r×N, z is r×1 → e is N×1
  e.gemv(R, zScratch, 1.0, 0.0, "t");
}

void CControlVar::proposeSite(unsigned int i, double& nuCiProp,
                              CMatrix& mOut, CMatrix& fOut)
{
  BOUNDCHECK(i < M);
  const double Pii = P.getVal(i, i);
  if(!(Pii > 0.0))
    throw ndlexceptions::Error(
        "CControlVar: non-positive P_ii at control index "
        + ndlstrutil::itoa(i) + ".");
  const double meanI = nuC.getVal(i) - PnuC.getVal(i) / Pii;
  const double sd = std::sqrt(1.0 / Pii);
  nuCiProp = meanI + sd * ndlutil::randn();
  const double delta = nuCiProp - nuC.getVal(i);

  // m' = m + A[:,i] Δ
  mOut.deepCopy(m);
  mOut.axpyColCol(0, A, i, delta);

  drawResidual(eScratch);
  for(unsigned int n = 0; n < N; n++)
    fOut.setVal(mean.getVal(n) + mOut.getVal(n) + eScratch.getVal(n), n);
}

bool CControlVar::sweep()
{
  if(!haveState)
  {
    // Default: zero latents, draw control from prior p(ν_c), then one residual.
    fc.deepCopy(meanC);
    nuC.zeros();
    // Draw ν_c ~ N(0, Kcc) via Ucc from P^{-1}... use chol of Kcc again.
    CMatrix Ucc(M, M);
    jitChol(Ucc, Kcc, 20);
    CMatrix zM(M, 1);
    for(unsigned int i = 0; i < M; i++)
      zM.setVal(ndlutil::randn(), i);
    nuC.gemv(Ucc, zM, 1.0, 0.0, "t");
    for(unsigned int i = 0; i < M; i++)
      fc.setVal(nuC.getVal(i) + meanC.getVal(i), i);
    recomputeCaches();
    drawResidual(eScratch);
    for(unsigned int n = 0; n < N; n++)
      state.setVal(mean.getVal(n) + m.getVal(n) + eScratch.getVal(n), n);
    currentLogLik = evalLogLik(state);
    haveState = true;
  }

  bool any = false;
  for(unsigned int i = 0; i < M; i++)
  {
    double nuCiProp = 0.0;
    proposeSite(i, nuCiProp, mProp, fProp);
    const double llProp = evalLogLik(fProp);
    nProposed++;

    const double logRatio = llProp - currentLogLik;
    bool accept = false;
    if(llProp > currentLogLik)
      accept = true;
    else if(std::isfinite(logRatio) && std::log(ndlutil::rand()) < logRatio)
      accept = true;

    if(accept)
    {
      const double delta = nuCiProp - nuC.getVal(i);
      nuC.setVal(nuCiProp, i);
      fc.setVal(nuCiProp + meanC.getVal(i), i);
      m.deepCopy(mProp);
      state.deepCopy(fProp);
      // Rank-one update: Pν_c ← Pν_c + P[:,i] Δ
      PnuC.axpyColCol(0, P, i, delta);
      currentLogLik = llProp;
      nAccepted++;
      any = true;
    }
  }
  return any;
}

void CControlVar::sample(unsigned int n, unsigned int thin,
                         CMatrix& samples, CMatrix& logLikOut)
{
  if(n == 0)
    throw ndlexceptions::Error("CControlVar::sample: n must be positive.");
  if(thin == 0)
    throw ndlexceptions::Error("CControlVar::sample: thin must be at least 1.");
  if(!haveState)
    sweep(); // establishes an initial state

  samples.resize(n, N);
  logLikOut.resize(n, 1);
  for(unsigned int s = 0; s < n; s++)
  {
    for(unsigned int t = 0; t < thin; t++)
      sweep();
    for(unsigned int i = 0; i < N; i++)
      samples.setVal(state.getVal(i), s, i);
    logLikOut.setVal(currentLogLik, s);
  }
}
