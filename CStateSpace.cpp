/* CIP-004B Phase 2: Kalman filter + RTS + COptimisable StateSpace. */
#include "CStateSpace.h"
#include "ndlutil.h"
#include <cmath>
#include <limits>
#include <algorithm>

using namespace std;

namespace {

void symmetrise(CMatrix& M)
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

bool isNanObs(double y)
{
  return std::isnan(y);
}

} // namespace

CStateSpace::CStateSpace(CKern* kern, CMatrix* Xin, CMatrix* Yin, double noiseVar)
  : pkern(kern), pX(Xin), pY(Yin), sigma2(noiseVar),
    noiseTransform(CTransform::defaultPositive()),
    cacheValid(false), posteriorValid(false), cachedWantGrad(false),
    cachedLL(0.0)
{
  if(pkern == 0 || pX == 0 || pY == 0)
    throw ndlexceptions::Error("CStateSpace: null kern/X/Y");
  if(!pkern->hasSdeRepresentation())
    throw ndlexceptions::Error("CStateSpace: kernel has no SDE representation");
  DIMENSIONMATCH(pX->getCols() == 1);
  DIMENSIONMATCH(pY->getCols() == 1);
  DIMENSIONMATCH(pX->getRows() == pY->getRows());
  BOUNDCHECK(sigma2 > 0.0);
  // Ensure times are sorted ascending.
  for(unsigned int i = 1; i < pX->getRows(); i++)
    BOUNDCHECK(pX->getVal(i, 0) >= pX->getVal(i - 1, 0));
}

CStateSpace::~CStateSpace()
{
  delete noiseTransform;
}

void CStateSpace::setNoiseVariance(double v)
{
  BOUNDCHECK(v > 0.0);
  sigma2 = v;
  invalidate();
}

unsigned int CStateSpace::getOptNumParams() const
{
  return pkern->getNumParams() + 1;
}

void CStateSpace::getOptParams(CMatrix& param) const
{
  DIMENSIONMATCH(param.getRows() == 1);
  DIMENSIONMATCH(param.getCols() == getOptNumParams());
  for(unsigned int i = 0; i < pkern->getNumParams(); i++)
    param.setVal(pkern->getTransParam(i), i);
  param.setVal(noiseTransform->xtoa(sigma2), pkern->getNumParams());
}

void CStateSpace::setOptParams(const CMatrix& param)
{
  DIMENSIONMATCH(param.getRows() == 1);
  DIMENSIONMATCH(param.getCols() == getOptNumParams());
  for(unsigned int i = 0; i < pkern->getNumParams(); i++)
    pkern->setTransParam(param.getVal(i), i);
  sigma2 = noiseTransform->atox(param.getVal(pkern->getNumParams()));
  invalidate();
}

double CStateSpace::Hx(const CMatrix& H, const CMatrix& m)
{
  double s = 0.0;
  for(unsigned int j = 0; j < H.getCols(); j++)
    s += H.getVal(0, j) * m.getVal(j, 0);
  return s;
}

double CStateSpace::HPHt(const CMatrix& H, const CMatrix& P)
{
  // H is 1 x n; return H P H^T.
  const unsigned int n = H.getCols();
  CMatrix PH(n, 1);
  for(unsigned int i = 0; i < n; i++)
  {
    double s = 0.0;
    for(unsigned int j = 0; j < n; j++)
      s += P.getVal(i, j) * H.getVal(0, j);
    PH.setVal(s, i, 0);
  }
  double s = 0.0;
  for(unsigned int j = 0; j < n; j++)
    s += H.getVal(0, j) * PH.getVal(j, 0);
  return s;
}

void CStateSpace::runFilter(const CMatrix& times,
                            const CMatrix& obs,
                            bool wantGrad,
                            double& ll,
                            CMatrix& gRaw,
                            vector<CMatrix>& filterMeans,
                            vector<CMatrix>& filterCovs,
                            vector<CMatrix>& As,
                            vector<CMatrix>& Qs) const
{
  CSdeState cont;
  pkern->sdeStateSpace(cont);
  const unsigned int n = cont.F.getRows();
  const unsigned int nPk = pkern->getNumParams();
  const unsigned int nG = nPk + 1;
  const unsigned int N = times.getRows();
  DIMENSIONMATCH(obs.getRows() == N);

  // Extend derivative tensors with a trailing noise-parameter slot (all zero).
  // cont.d* already size nPk; we handle noise via dR only.

  filterMeans.resize(N + 1);
  filterCovs.resize(N + 1);
  As.resize(N);
  Qs.resize(N);

  CMatrix m(n, 1); m.zeros();
  CMatrix P(cont.P0);
  symmetrise(P);

  vector<CMatrix> dm(nG, CMatrix(n, 1));
  vector<CMatrix> dP(nG, CMatrix(n, n));
  for(unsigned int p = 0; p < nG; p++)
  {
    dm[p].zeros();
    dP[p].zeros();
  }
  for(unsigned int p = 0; p < nPk; p++)
    dP[p].deepCopy(cont.dP0[p]);

  filterMeans[0].deepCopy(m);
  filterCovs[0].deepCopy(P);

  ll = 0.0;
  gRaw.resize(1, nG);
  gRaw.zeros();

  const CMatrix& H = cont.H;
  DIMENSIONMATCH(H.getRows() == 1);
  DIMENSIONMATCH(H.getCols() == n);

  for(unsigned int k = 0; k < N; k++)
  {
    const double dt = (k == 0) ? 0.0 : (times.getVal(k, 0) - times.getVal(k - 1, 0));
    CMatrix A(n, n);
    CMatrix Q(n, n);
    vector<CMatrix> dA;
    vector<CMatrix> dQ;
    if(wantGrad)
      ndlsde::discretiseStationaryGrad(cont, dt, A, Q, dA, dQ);
    else
      ndlsde::discretiseStationary(cont, dt, A, Q);
    As[k].deepCopy(A);
    Qs[k].deepCopy(Q);

    // Prediction: m- = A m, P- = A P A^T + Q
    CMatrix mPred(n, 1);
    mPred.gemm(A, m, 1.0, 0.0, "n", "n");
    CMatrix AP(n, n);
    AP.gemm(A, P, 1.0, 0.0, "n", "n");
    CMatrix PPred(n, n);
    PPred.gemm(AP, A, 1.0, 0.0, "n", "t");
    PPred.axpy(Q, 1.0);
    symmetrise(PPred);

    vector<CMatrix> dmPred(nG, CMatrix(n, 1));
    vector<CMatrix> dPPred(nG, CMatrix(n, n));
    if(wantGrad)
    {
      for(unsigned int p = 0; p < nG; p++)
      {
        CMatrix dAp(n, n); dAp.zeros();
        CMatrix dQp(n, n); dQp.zeros();
        if(p < nPk)
        {
          dAp.deepCopy(dA[p]);
          dQp.deepCopy(dQ[p]);
        }
        // dm_pred = dA m + A dm
        dmPred[p].zeros();
        dmPred[p].gemm(dAp, m, 1.0, 0.0, "n", "n");
        CMatrix Adm(n, 1);
        Adm.gemm(A, dm[p], 1.0, 0.0, "n", "n");
        dmPred[p].axpy(Adm, 1.0);

        // dP_pred = dA P A^T + (dA P A^T)^T + A dP A^T + dQ
        CMatrix dAP(n, n);
        dAP.gemm(dAp, P, 1.0, 0.0, "n", "n");
        CMatrix dAPAt(n, n);
        dAPAt.gemm(dAP, A, 1.0, 0.0, "n", "t");
        dPPred[p].deepCopy(dAPAt);
        for(unsigned int i = 0; i < n; i++)
          for(unsigned int j = 0; j < n; j++)
            dPPred[p].setVal(dPPred[p].getVal(i, j) + dAPAt.getVal(j, i), i, j);
        CMatrix AdP(n, n);
        AdP.gemm(A, dP[p], 1.0, 0.0, "n", "n");
        CMatrix AdPAt(n, n);
        AdPAt.gemm(AdP, A, 1.0, 0.0, "n", "t");
        dPPred[p].axpy(AdPAt, 1.0);
        dPPred[p].axpy(dQp, 1.0);
        symmetrise(dPPred[p]);
      }
    }

    const double y = obs.getVal(k, 0);
    if(isNanObs(y))
    {
      m.deepCopy(mPred);
      P.deepCopy(PPred);
      if(wantGrad)
      {
        for(unsigned int p = 0; p < nG; p++)
        {
          dm[p].deepCopy(dmPred[p]);
          dP[p].deepCopy(dPPred[p]);
        }
      }
      filterMeans[k + 1].deepCopy(m);
      filterCovs[k + 1].deepCopy(P);
      continue;
    }

    // Update (scalar measurement)
    const double v = y - Hx(H, mPred);
    const double S = HPHt(H, PPred) + sigma2;
    if(!(S > 0.0))
      throw ndlexceptions::Error("CStateSpace: non-positive innovation variance");

    // K = P_pred H^T / S  (n x 1)
    CMatrix K(n, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      double s = 0.0;
      for(unsigned int j = 0; j < n; j++)
        s += PPred.getVal(i, j) * H.getVal(0, j);
      K.setVal(s / S, i, 0);
    }

    ll += -0.5 * (ndlutil::LOGTWOPI + std::log(S) + (v * v) / S);

    if(wantGrad)
    {
      for(unsigned int p = 0; p < nG; p++)
      {
        const double dR = (p == nPk) ? 1.0 : 0.0;
        // dv = -H dm_pred (dH = 0)
        double dv = 0.0;
        for(unsigned int j = 0; j < n; j++)
          dv -= H.getVal(0, j) * dmPred[p].getVal(j, 0);
        const double dS = HPHt(H, dPPred[p]) + dR;

        // dK = (dP H^T)/S + P (0)/S - P H^T (dS) / S^2
        CMatrix dK(n, 1);
        for(unsigned int i = 0; i < n; i++)
        {
          double dPH = 0.0;
          for(unsigned int j = 0; j < n; j++)
            dPH += dPPred[p].getVal(i, j) * H.getVal(0, j);
          double PH = 0.0;
          for(unsigned int j = 0; j < n; j++)
            PH += PPred.getVal(i, j) * H.getVal(0, j);
          dK.setVal(dPH / S - PH * dS / (S * S), i, 0);
        }

        // dm = dm_pred + dK v + K dv
        dm[p].deepCopy(dmPred[p]);
        for(unsigned int i = 0; i < n; i++)
          dm[p].setVal(dm[p].getVal(i, 0) + dK.getVal(i, 0) * v + K.getVal(i, 0) * dv, i, 0);

        // dP = dP_pred - dK S K^T - K S dK^T - K dS K^T
        dP[p].deepCopy(dPPred[p]);
        for(unsigned int i = 0; i < n; i++)
          for(unsigned int j = 0; j < n; j++)
          {
            double corr = dK.getVal(i, 0) * S * K.getVal(j, 0)
                        + K.getVal(i, 0) * S * dK.getVal(j, 0)
                        + K.getVal(i, 0) * dS * K.getVal(j, 0);
            dP[p].setVal(dP[p].getVal(i, j) - corr, i, j);
          }
        symmetrise(dP[p]);

        // dLL = -(0.5 dS/S + (v/S) dv - 0.5 (v/S)^2 dS) wait GPy:
        // tmp5 = v/S; dLL = -(0.5*dS/S? via tmp3=dS/S : 0.5*trace(tmp3) + tmp5*dv - 0.5*tmp5*dS*tmp5)
        const double tmp5 = v / S;
        const double tmp3 = dS / S; // scalar
        const double dLLp = -(0.5 * tmp3 + tmp5 * dv - 0.5 * tmp5 * dS * tmp5);
        gRaw.setVal(gRaw.getVal(0, p) + dLLp, 0, p);
      }
    }

    // m = m_pred + K v; P = P_pred - K S K^T
    m.deepCopy(mPred);
    for(unsigned int i = 0; i < n; i++)
      m.setVal(m.getVal(i, 0) + K.getVal(i, 0) * v, i, 0);
    P.deepCopy(PPred);
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
        P.setVal(P.getVal(i, j) - K.getVal(i, 0) * S * K.getVal(j, 0), i, j);
    symmetrise(P);

    filterMeans[k + 1].deepCopy(m);
    filterCovs[k + 1].deepCopy(P);
  }
}

void CStateSpace::runRts(const vector<CMatrix>& filterMeans,
                         const vector<CMatrix>& filterCovs,
                         const vector<CMatrix>& As,
                         const vector<CMatrix>& Qs,
                         vector<CMatrix>& smoothMeans,
                         vector<CMatrix>& smoothCovs) const
{
  const unsigned int N = As.size();
  DIMENSIONMATCH(filterMeans.size() == N + 1);
  DIMENSIONMATCH(filterCovs.size() == N + 1);
  DIMENSIONMATCH(Qs.size() == N);
  smoothMeans.resize(N + 1);
  smoothCovs.resize(N + 1);
  smoothMeans[N].deepCopy(filterMeans[N]);
  smoothCovs[N].deepCopy(filterCovs[N]);

  for(int k = static_cast<int>(N) - 1; k >= 0; --k)
  {
    const unsigned int uk = static_cast<unsigned int>(k);
    const CMatrix& A = As[uk];
    const CMatrix& Q = Qs[uk];
    const unsigned int n = A.getRows();

    CMatrix mPred(n, 1);
    mPred.gemm(A, filterMeans[uk], 1.0, 0.0, "n", "n");
    CMatrix AP(n, n);
    AP.gemm(A, filterCovs[uk], 1.0, 0.0, "n", "n");
    CMatrix PPred(n, n);
    PPred.gemm(AP, A, 1.0, 0.0, "n", "t");
    PPred.axpy(Q, 1.0);
    symmetrise(PPred);

    // G = P_f A^T P_pred^{-1}
    CMatrix PfAt(n, n);
    PfAt.gemm(filterCovs[uk], A, 1.0, 0.0, "n", "t");
    CMatrix G(n, n);
    if(n == 1)
    {
      const double pp = PPred.getVal(0, 0);
      BOUNDCHECK(std::fabs(pp) > 0.0);
      G.setVal(PfAt.getVal(0, 0) / pp, 0, 0);
    }
    else
    {
      CMatrix Pinv(PPred);
      Pinv.inv();
      G.gemm(PfAt, Pinv, 1.0, 0.0, "n", "n");
    }

    // m_s = m_f + G (m_s_next - m_pred)
    CMatrix diffM(n, 1);
    for(unsigned int i = 0; i < n; i++)
      diffM.setVal(smoothMeans[uk + 1].getVal(i, 0) - mPred.getVal(i, 0), i, 0);
    smoothMeans[uk].deepCopy(filterMeans[uk]);
    CMatrix Gdiff(n, 1);
    Gdiff.gemm(G, diffM, 1.0, 0.0, "n", "n");
    smoothMeans[uk].axpy(Gdiff, 1.0);

    // P_s = P_f + G (P_s_next - P_pred) G^T
    CMatrix dP(n, n);
    dP.deepCopy(smoothCovs[uk + 1]);
    dP.axpy(PPred, -1.0);
    CMatrix GdP(n, n);
    GdP.gemm(G, dP, 1.0, 0.0, "n", "n");
    CMatrix GdPGt(n, n);
    GdPGt.gemm(GdP, G, 1.0, 0.0, "n", "t");
    smoothCovs[uk].deepCopy(filterCovs[uk]);
    smoothCovs[uk].axpy(GdPGt, 1.0);
    symmetrise(smoothCovs[uk]);
  }
}

void CStateSpace::ensureFilter(bool wantGrad) const
{
  if(cacheValid && (!wantGrad || cachedWantGrad))
    return;

  runFilter(*pX, *pY, wantGrad, cachedLL, cachedGradRaw,
            cachedFilterMeans, cachedFilterCovs, cachedAs, cachedQs);
  cacheValid = true;
  cachedWantGrad = wantGrad;
  posteriorValid = false;
}

void CStateSpace::ensurePosterior() const
{
  ensureFilter(false);
  if(posteriorValid)
    return;
  runRts(cachedFilterMeans, cachedFilterCovs, cachedAs, cachedQs,
         cachedSmoothMeans, cachedSmoothCovs);
  posteriorValid = true;
}

double CStateSpace::logLikelihood() const
{
  ensureFilter(false);
  return cachedLL;
}

double CStateSpace::logLikelihoodGradient(CMatrix& g) const
{
  ensureFilter(true);
  DIMENSIONMATCH(g.getRows() == 1);
  DIMENSIONMATCH(g.getCols() == getOptNumParams());
  // Transform raw grads: ∂LL/∂a = ∂LL/∂θ · ∂θ/∂a = ∂LL/∂θ · gradfact(θ)
  for(unsigned int i = 0; i < pkern->getNumParams(); i++)
  {
    double raw = cachedGradRaw.getVal(0, i);
    const CTransform* tr = pkern->getParamTransform(i);
    if(tr != 0)
      raw *= tr->gradfact(pkern->getParam(i));
    g.setVal(raw, 0, i);
  }
  {
    double raw = cachedGradRaw.getVal(0, pkern->getNumParams());
    raw *= noiseTransform->gradfact(sigma2);
    g.setVal(raw, 0, pkern->getNumParams());
  }
  return cachedLL;
}

void CStateSpace::posteriorMeanVar(CMatrix& mu, CMatrix& varSigma) const
{
  ensurePosterior();
  CSdeState cont;
  pkern->sdeStateSpace(cont);
  const unsigned int N = pX->getRows();
  mu.resize(N, 1);
  varSigma.resize(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    // Observation i corresponds to filter/smooth index i+1
    mu.setVal(Hx(cont.H, cachedSmoothMeans[i + 1]), i, 0);
    varSigma.setVal(HPHt(cont.H, cachedSmoothCovs[i + 1]), i, 0);
  }
}

void CStateSpace::predict(const CMatrix& Xnew, CMatrix& mu, CMatrix& varSigma) const
{
  DIMENSIONMATCH(Xnew.getCols() == 1);
  const unsigned int Ntr = pX->getRows();
  const unsigned int Nte = Xnew.getRows();
  const unsigned int N = Ntr + Nte;

  // Merge and sort times; mark test entries with NaN observations.
  vector<pair<double, int> > order; // time, source index (>=0 train, -1-j test)
  order.reserve(N);
  for(unsigned int i = 0; i < Ntr; i++)
    order.push_back(make_pair(pX->getVal(i, 0), static_cast<int>(i)));
  for(unsigned int j = 0; j < Nte; j++)
    order.push_back(make_pair(Xnew.getVal(j, 0), -1 - static_cast<int>(j)));
  sort(order.begin(), order.end());

  CMatrix times(N, 1);
  CMatrix obs(N, 1);
  vector<int> testPos(Nte, -1);
  for(unsigned int i = 0; i < N; i++)
  {
    times.setVal(order[i].first, i, 0);
    if(order[i].second >= 0)
      obs.setVal(pY->getVal(static_cast<unsigned int>(order[i].second), 0), i, 0);
    else
    {
      obs.setVal(numeric_limits<double>::quiet_NaN(), i, 0);
      const unsigned int tj = static_cast<unsigned int>(-1 - order[i].second);
      testPos[tj] = static_cast<int>(i);
    }
  }

  double ll = 0.0;
  CMatrix gRaw(1, getOptNumParams());
  vector<CMatrix> fMeans, fCovs, As, Qs, sMeans, sCovs;
  runFilter(times, obs, false, ll, gRaw, fMeans, fCovs, As, Qs);
  runRts(fMeans, fCovs, As, Qs, sMeans, sCovs);

  CSdeState cont;
  pkern->sdeStateSpace(cont);
  mu.resize(Nte, 1);
  varSigma.resize(Nte, 1);
  for(unsigned int j = 0; j < Nte; j++)
  {
    BOUNDCHECK(testPos[j] >= 0);
    const unsigned int idx = static_cast<unsigned int>(testPos[j]) + 1; // smooth index
    mu.setVal(Hx(cont.H, sMeans[idx]), j, 0);
    varSigma.setVal(HPHt(cont.H, sCovs[idx]), j, 0);
  }
}

void CStateSpace::writeParamsToStream(ostream& out) const
{
  writeToStream(out, "numParams", getOptNumParams());
  writeToStream(out, "noiseVariance", sigma2);
  CMatrix p(1, getOptNumParams());
  getOptParams(p);
  p.toStream(out);
}

void CStateSpace::readParamsFromStream(istream& in)
{
  const unsigned int np = (unsigned int)readDoubleFromStream(in, "numParams");
  if(np != getOptNumParams())
    throw ndlexceptions::StreamFormatError("numParams", "CStateSpace parameter count mismatch");
  sigma2 = readDoubleFromStream(in, "noiseVariance");
  CMatrix p(1, np);
  p.fromStream(in);
  setOptParams(p);
}
