/* CIP-0063 Phase 0–2: ndlode (O1–O2), CTranscriptionModel (O6), CV+ESS+RW (O3–O5). */
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>

#include "COde.h"
#include "CTranscriptionModel.h"
#include "CTranscriptionMcmc.h"
#include "CControlVar.h"
#include "CEss.h"
#include "CKern.h"
#include "CNoise.h"
#include "CLatentLogLik.h"
#include "CMatrix.h"
#include "CDist.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

int gFails = 0;

void expect(bool ok, const string& msg)
{
  if(ok)
    cout << "PASS " << msg << endl;
  else
  {
    cout << "FAIL " << msg << endl;
    gFails++;
  }
}

void fillConstant(CMatrix& g, double c)
{
  g.setVals(c);
}

void fillExp(CMatrix& g, double h, double lam)
{
  for(unsigned int i = 0; i < g.getRows(); i++)
    g.setVal(exp(lam * (double)i * h), i);
}

void fillSin(CMatrix& g, double h, double omega)
{
  for(unsigned int i = 0; i < g.getRows(); i++)
    g.setVal(sin(omega * (double)i * h), i);
}

// Closed-form x(t) = B/D + A e^{-Dt} + S I(t) for constant g ≡ c.
double xConst(double t, double B, double S, double D, double A, double c)
{
  const double eDt = exp(-D * t);
  const double I = (c / D) * (1.0 - eDt);
  return B / D + A * eDt + S * I;
}

// g(t) = e^{λ t}, I = (e^{λt} - e^{-Dt}) / (D+λ).
double xExp(double t, double B, double S, double D, double A, double lam)
{
  const double eDt = exp(-D * t);
  const double I = (fabs(D + lam) < 1e-14)
                       ? t * eDt  // limit λ → -D
                       : (exp(lam * t) - eDt) / (D + lam);
  return B / D + A * eDt + S * I;
}

// g(t) = sin(ω t); I = ∫_0^t e^{-D(t-u)} sin(ω u) du
//      = [D sin(ωt) - ω cos(ωt) + ω e^{-Dt}] / (D² + ω²).
double xSin(double t, double B, double S, double D, double A, double omega)
{
  const double eDt = exp(-D * t);
  const double den = D * D + omega * omega;
  const double I = (D * sin(omega * t) - omega * cos(omega * t) + omega * eDt) / den;
  return B / D + A * eDt + S * I;
}

vector<unsigned int> allEven(unsigned int P)
{
  vector<unsigned int> idx;
  for(unsigned int i = 0; i < P; i += 2)
    idx.push_back(i);
  return idx;
}

vector<unsigned int> evenObs(unsigned int P, unsigned int stride)
{
  vector<unsigned int> idx;
  for(unsigned int i = 0; i < P; i += stride)
    if((i % 2) == 0)
      idx.push_back(i);
  if(idx.empty() || idx.back() != P - 1)
    idx.push_back(P - 1);
  return idx;
}

double maxAbsErr(const CMatrix& xNum, const vector<unsigned int>& obsIdx, double h,
                 double B, double S, double D, double A, int kind, double param)
{
  double m = 0.0;
  for(unsigned int n = 0; n < obsIdx.size(); n++)
  {
    const double t = (double)obsIdx[n] * h;
    double truth = 0.0;
    if(kind == 0)
      truth = xConst(t, B, S, D, A, param);
    else if(kind == 1)
      truth = xExp(t, B, S, D, A, param);
    else
      truth = xSin(t, B, S, D, A, param);
    m = max(m, fabs(xNum.getVal(n) - truth));
  }
  return m;
}

void testO1Quadrature()
{
  cout << "=== O1 quadrature / overflow ===" << endl;
  const double B = 0.3;
  const double S = 1.2;
  const double D = 0.7;
  const double A = -0.2;

  // Three refinements of [0, T] with odd P.
  const double T = 4.0;
  const unsigned int Ps[3] = {41, 81, 161}; // h = T/(P-1)
  double errs[3][3]; // force kind × refinement

  for(int kind = 0; kind < 3; kind++)
  {
    const double param = (kind == 0) ? 0.8 : (kind == 1) ? -0.25 : 1.7;
    for(int r = 0; r < 3; r++)
    {
      const unsigned int P = Ps[r];
      const double h = T / (double)(P - 1);
      CMatrix g(P, 1);
      if(kind == 0)
        fillConstant(g, param);
      else if(kind == 1)
        fillExp(g, h, param);
      else
        fillSin(g, h, param);

      vector<unsigned int> obs = allEven(P);
      CMatrix xOut;
      ndlode::firstOrderResponse(g, h, B, S, D, A, obs, xOut, 0);
      errs[kind][r] = maxAbsErr(xOut, obs, h, B, S, D, A, kind, param);
    }
    const string name = (kind == 0) ? "constant" : (kind == 1) ? "exp" : "sin";
    expect(errs[kind][0] > 0.0 || errs[kind][2] < 1e-12,
           "O1 " + name + ": coarse error recorded");
    // Simpson O(h^4): err(h)/err(h/2) ≈ 16. Allow slack for coarse grids.
    const double ratio01 = errs[kind][0] / max(errs[kind][1], 1e-18);
    const double ratio12 = errs[kind][1] / max(errs[kind][2], 1e-18);
    cout << "  info: O1 " << name << " errs " << errs[kind][0] << " "
         << errs[kind][1] << " " << errs[kind][2]
         << " ratios " << ratio01 << " " << ratio12 << endl;
    expect(ratio01 > 8.0 && ratio12 > 8.0,
           "O1 " + name + ": observed ~O(h^4) (ratios > 8)");
    expect(errs[kind][2] < 5e-8, "O1 " + name + ": fine-grid abs err < 5e-8");
  }

  // Overflow regime: paper form accumulates e^{D u} which overflows for D t ≳ 710;
  // the recursion only uses e^{-D h} and stays finite (accuracy under large D h is
  // a separate stiff-grid question — not this gate).
  {
    const double Dbig = 50.0;
    const double Tbig = 20.0; // D*T = 1000 > 710
    const unsigned int P = 101;
    const double h = Tbig / (double)(P - 1);
    expect(!(exp(Dbig * Tbig) < 1e300),
           "O1 overflow regime: paper integrand e^{D t} overflows");
    CMatrix g(P, 1);
    fillConstant(g, 1.0);
    vector<unsigned int> obs;
    obs.push_back(0);
    obs.push_back(P - 1);
    CMatrix xOut;
    ndlode::firstOrderResponse(g, h, 0.1, 1.0, Dbig, 0.0, obs, xOut, 0);
    expect(isfinite(xOut.getVal(0)) && isfinite(xOut.getVal(1)),
           "O1 overflow regime: recursion finite at D t = 1000");
  }
}

void testO2Gradients()
{
  cout << "=== O2 ∂x/∂ψ finite differences ===" << endl;
  const unsigned int P = 81;
  const double T = 3.0;
  const double h = T / (double)(P - 1);
  const double B = 0.4;
  const double S = 0.9;
  const double D = 1.1;
  const double A = -0.15;
  CMatrix g(P, 1);
  fillSin(g, h, 2.3);
  vector<unsigned int> obs = evenObs(P, 8);

  CMatrix x0;
  CMatrix dx;
  ndlode::firstOrderResponse(g, h, B, S, D, A, obs, x0, &dx);

  const double eps = 1e-6;
  const double params[4] = {B, S, D, A};
  double maxRel = 0.0;
  for(int p = 0; p < 4; p++)
  {
    double pp[4] = {B, S, D, A};
    double pm[4] = {B, S, D, A};
    pp[p] += eps;
    pm[p] -= eps;
    CMatrix xp, xm;
    ndlode::firstOrderResponse(g, h, pp[0], pp[1], pp[2], pp[3], obs, xp, 0);
    ndlode::firstOrderResponse(g, h, pm[0], pm[1], pm[2], pm[3], obs, xm, 0);
    for(unsigned int n = 0; n < obs.size(); n++)
    {
      const double fd = (xp.getVal(n) - xm.getVal(n)) / (2.0 * eps);
      const double an = dx.getVal(n, (unsigned int)p);
      const double scale = max(1.0, max(fabs(fd), fabs(an)));
      maxRel = max(maxRel, fabs(fd - an) / scale);
    }
  }
  cout << "  info: O2 max relative FD diff = " << maxRel << endl;
  expect(maxRel < 5e-5, "O2: analytic ∂x/∂ψ matches central FD");
}

void testGuards()
{
  cout << "=== guards ===" << endl;
  CMatrix g(5, 1);
  fillConstant(g, 1.0);
  vector<unsigned int> odd;
  odd.push_back(1);
  CMatrix xOut;
  bool threw = false;
  try
  {
    ndlode::firstOrderResponse(g, 0.1, 0.0, 1.0, 1.0, 0.0, odd, xOut, 0);
  }
  catch(const ndlexceptions::Error&)
  {
    threw = true;
  }
  expect(threw, "guard: odd obsIdx refused");

  threw = false;
  try
  {
    ndlode::firstOrderResponse(g, 0.1, 0.0, 1.0, -1.0, 0.0, evenObs(5, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&)
  {
    threw = true;
  }
  expect(threw, "guard: D <= 0 refused");

  // 1×P gGrid path + empty obsIdx (walk full grid).
  {
    CMatrix gRow(1, 5);
    for(unsigned int i = 0; i < 5; i++)
      gRow.setVal(1.0, 0, i);
    vector<unsigned int> empty;
    CMatrix xEmpty;
    ndlode::firstOrderResponse(gRow, 0.1, 0.0, 1.0, 1.0, 0.0, empty, xEmpty, 0);
    expect(xEmpty.getRows() == 0, "guard: empty obsIdx yields empty x");

    vector<unsigned int> mid;
    mid.push_back(2);
    CMatrix xMid, xCol;
    ndlode::firstOrderResponse(gRow, 0.1, 0.2, 1.0, 0.8, -0.1, mid, xMid, 0);
    CMatrix gCol(5, 1);
    fillConstant(gCol, 1.0);
    ndlode::firstOrderResponse(gCol, 0.1, 0.2, 1.0, 0.8, -0.1, mid, xCol, 0);
    expect(fabs(xMid.getVal(0) - xCol.getVal(0)) < 1e-14,
           "guard: 1×P gGrid matches P×1");
  }

  threw = false;
  try
  {
    ndlode::firstOrderResponse(g, -0.1, 0.0, 1.0, 1.0, 0.0, evenObs(5, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: non-positive h refused");

  threw = false;
  try
  {
    ndlode::firstOrderResponse(g, 0.1, nan(""), 1.0, 1.0, 0.0, evenObs(5, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: non-finite B refused");

  threw = false;
  try
  {
    vector<unsigned int> bad;
    bad.push_back(99);
    ndlode::firstOrderResponse(g, 0.1, 0.0, 1.0, 1.0, 0.0, bad, xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: obsIdx out of range refused");

  threw = false;
  try
  {
    CMatrix bad(2, 2);
    ndlode::firstOrderResponse(bad, 0.1, 0.0, 1.0, 1.0, 0.0, evenObs(2, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: non-vector gGrid refused");

  threw = false;
  try
  {
    CMatrix evenP(4, 1);
    fillConstant(evenP, 1.0);
    ndlode::firstOrderResponse(evenP, 0.1, 0.0, 1.0, 1.0, 0.0, evenObs(4, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: even grid length refused");

  threw = false;
  try
  {
    CMatrix gNan(5, 1);
    fillConstant(gNan, 1.0);
    gNan.setVal(nan(""), 0);
    ndlode::firstOrderResponse(gNan, 0.1, 0.0, 1.0, 1.0, 0.0, evenObs(5, 2), xOut, 0);
  }
  catch(const ndlexceptions::Error&) { threw = true; }
  expect(threw, "guard: non-finite force yields non-finite x refused");
}

CMatrix makeUniformGrid(unsigned int P, double T)
{
  CMatrix grid(P, 1);
  const double h = T / (double)(P - 1);
  for(unsigned int i = 0; i < P; i++)
    grid.setVal((double)i * h, i);
  return grid;
}

void testO6Identifiability()
{
  cout << "=== O6 identifiability ===" << endl;
  const unsigned int P = 21;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  CMatrix Y((unsigned int)obs.size(), 2);
  Y.zeros();
  vector<TranscriptionResponse> resp(2, TranscriptionResponse::Linear);

  bool threw = false;
  try
  {
    CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Exp, -1);
    m.assertIdentifiability();
  }
  catch(const ndlexceptions::Error& e)
  {
    threw = true;
    expect(e.getMessage().find("S_gene_") != string::npos,
           "O6: message names free S directions");
  }
  expect(threw, "O6: unpinned model without S priors refused");

  {
    CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    bool ok = true;
    try { m.assertIdentifiability(); }
    catch(...) { ok = false; }
    expect(ok && m.isSFixed(0), "O6: pinReferenceGene=0 accepted");
  }

  {
    CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, -1);
    unique_ptr<CGammaDist> p0(new CGammaDist());
    unique_ptr<CGammaDist> p1(new CGammaDist());
    m.addKineticPrior(0, "sensitivity", p0.get());
    m.addKineticPrior(1, "sensitivity", p1.get());
    bool ok = true;
    try { m.assertIdentifiability(); }
    catch(...) { ok = false; }
    expect(ok, "O6: priors on every free S accepted");
  }

  {
    vector<TranscriptionResponse> act(1, TranscriptionResponse::Activation);
    CMatrix Y1((unsigned int)obs.size(), 1);
    Y1.zeros();
    CTranscriptionModel m(grid, obs, Y1, 0, act, TranscriptionLink::Exp, 0);
    threw = false;
    try { m.assertIdentifiability(); }
    catch(const ndlexceptions::Error& e)
    {
      threw = true;
      expect(e.getMessage().find("gamma") != string::npos,
             "O6: message names free gamma");
    }
    expect(threw, "O6: pinned S but free gamma under exp link refused");
    m.fixGamma(0, true);
    bool ok = true;
    try { m.assertIdentifiability(); }
    catch(...) { ok = false; }
    expect(ok, "O6: fixing gamma clears saturating free direction");
  }
}

void testPhase1LogLikAndGrad()
{
  cout << "=== Phase 1 logLik / ψ checkGradients / O3 precursor ===" << endl;
  const unsigned int P = 41;
  const double T = 2.0;
  const double h = T / (double)(P - 1);
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();

  CMatrix f(P, 1);
  for(unsigned int i = 0; i < P; i++)
    f.setVal(0.2 * sin(2.0 * M_PI * grid.getVal(i) / T), i);

  // O3 precursor: identity + linear → model x matches firstOrderResponse(g=f).
  {
    CMatrix Ytmp(nObs, 1);
    Ytmp.zeros();
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
    CTranscriptionModel m(grid, obs, Ytmp, 0, resp, TranscriptionLink::Identity, 0);
    m.setB(0, 0.05);
    m.setS(0, 1.3);
    m.setD(0, 0.8);
    m.setA(0, -0.05);
    CMatrix gCol(P, 1);
    for(unsigned int i = 0; i < P; i++)
      gCol.setVal(f.getVal(i), i);
    CMatrix xDirect;
    ndlode::firstOrderResponse(gCol, h, 0.05, 1.3, 0.8, -0.05, obs, xDirect, 0);
    CMatrix xModel;
    m.solveObs(f, xModel, 0);
    double maxDiff = 0.0;
    for(unsigned int n = 0; n < nObs; n++)
      maxDiff = max(maxDiff, fabs(xModel.getVal(n) - xDirect.getVal(n)));
    expect(maxDiff < 1e-12, "O3 precursor: identity/linear matches firstOrderResponse");
  }

  // Plant Y = x(f) and check Gaussian logLik at zero residual.
  CMatrix Y(nObs, 1);
  {
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
    CTranscriptionModel mPlant(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    mPlant.setB(0, 0.05);
    mPlant.setS(0, 1.3);
    mPlant.setD(0, 0.8);
    mPlant.setA(0, -0.05);
    mPlant.setSigma(0, 0.2);
    CMatrix xTrue;
    mPlant.solveObs(f, xTrue, 0);
    for(unsigned int n = 0; n < nObs; n++)
      Y.setVal(xTrue.getVal(n), n, 0);
  }

  vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
  CTranscriptionModel m2(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
  m2.setB(0, 0.05);
  m2.setS(0, 1.3);
  m2.setD(0, 0.8);
  m2.setA(0, -0.05);
  m2.setSigma(0, 0.2);

  const double ll = m2.logLik(f);
  const double sig = 0.2;
  const double llExpect = -0.5 * (double)nObs * (ndlutil::LOGTWOPI + log(sig * sig));
  expect(fabs(ll - llExpect) < 1e-10, "Phase 1: logLik at planted x matches Gaussian");

  // Perturb Y so ∂logL/∂x ≠ 0 (otherwise ψ grads vanish at the planted point).
  for(unsigned int n = 0; n < nObs; n++)
    Y.setVal(Y.getVal(n) + 0.15 * sin((double)n), n, 0);
  CTranscriptionModel m3(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
  m3.setB(0, 0.05);
  m3.setS(0, 1.3);
  m3.setD(0, 0.8);
  m3.setA(0, -0.05);
  m3.setSigma(0, 0.2);
  m3.setLatent(f);
  m3.fixSigma(0, true);
  CMatrix gAn;
  m3.computeObjectiveGradParams(gAn);
  CMatrix params(1, m3.getOptNumParams());
  m3.getOptParams(params);
  expect(params.getCols() >= 3, "Phase 1: free ψ includes B/D/A with S pinned");
  const double eps = ndlutil::GRADCHANGE;
  double maxRel = 0.0;
  double maxAbs = 0.0;
  for(unsigned int j = 0; j < params.getCols(); j++)
  {
    CMatrix pp(params), pm(params);
    pp.setVal(params.getVal(j) + eps, j);
    pm.setVal(params.getVal(j) - eps, j);
    m3.setOptParams(pp);
    const double fp = m3.computeObjectiveVal();
    m3.setOptParams(pm);
    const double fm = m3.computeObjectiveVal();
    m3.setOptParams(params);
    const double fd = 0.5 * (fp - fm) / eps;
    const double an = gAn.getVal(j);
    maxAbs = max(maxAbs, fabs(an));
    const double scale = max(1.0, max(fabs(fd), fabs(an)));
    maxRel = max(maxRel, fabs(fd - an) / scale);
  }
  cout << "  info: Phase 1 ψ FD max relative diff = " << maxRel
       << " (max |analytic| = " << maxAbs << ")" << endl;
  expect(maxAbs > 1e-6, "Phase 1: ψ gradient nonzero away from planted x");
  expect(maxRel < 5e-5, "Phase 1: analytic ψ gradient matches central FD");
}

void checkPsiGradients(CTranscriptionModel& m, const string& label, double tol = 5e-5)
{
  CMatrix gAn;
  m.computeObjectiveGradParams(gAn);
  CMatrix params(1, m.getOptNumParams());
  m.getOptParams(params);
  const double eps = ndlutil::GRADCHANGE;
  double maxRel = 0.0;
  for(unsigned int j = 0; j < params.getCols(); j++)
  {
    CMatrix pp(params), pm(params);
    pp.setVal(params.getVal(j) + eps, j);
    pm.setVal(params.getVal(j) - eps, j);
    m.setOptParams(pp);
    const double fp = m.computeObjectiveVal();
    m.setOptParams(pm);
    const double fm = m.computeObjectiveVal();
    m.setOptParams(params);
    const double fd = 0.5 * (fp - fm) / eps;
    const double an = gAn.getVal(j);
    const double scale = max(1.0, max(fabs(fd), fabs(an)));
    maxRel = max(maxRel, fabs(fd - an) / scale);
  }
  cout << "  info: " << label << " ψ FD max relative diff = " << maxRel << endl;
  expect(maxRel < tol, label + ": analytic ψ gradient matches central FD");
}

void testCoverageExpand()
{
  cout << "=== coverage: links / responses / Yvar / sigma / priors / sampled ===" << endl;
  const unsigned int P = 41;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();

  CMatrix f(P, 1);
  for(unsigned int i = 0; i < P; i++)
    f.setVal(0.15 * cos(2.0 * M_PI * grid.getVal(i) / T), i);

  // Exp + Activation + Repression: solve, logLik, free γ with prior, free σ.
  {
    CMatrix Y(nObs, 2);
    Y.zeros();
    vector<TranscriptionResponse> resp;
    resp.push_back(TranscriptionResponse::Activation);
    resp.push_back(TranscriptionResponse::Repression);
    unique_ptr<CGammaDist> priorG0(new CGammaDist());
    unique_ptr<CGammaDist> priorG1(new CGammaDist());
    unique_ptr<CGammaDist> priorB(new CGammaDist());
    unique_ptr<CGammaDist> priorD(new CGammaDist());
    unique_ptr<CGammaDist> priorA(new CGammaDist());
    unique_ptr<CGammaDist> priorSig(new CGammaDist());

    CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Exp, 0);
    m.setB(0, 0.08); m.setS(0, 1.0); m.setD(0, 0.9); m.setA(0, 0.02);
    m.setGamma(0, 0.7); m.setSigma(0, 0.25);
    m.setB(1, 0.06); m.setS(1, 0.8); m.setD(1, 1.1); m.setA(1, -0.03);
    m.setGamma(1, 1.2); m.setSigma(1, 0.3);
    m.fixGamma(0, false);
    m.fixGamma(1, false);
    m.fixSigma(0, false);
    m.fixSigma(1, false);
    m.addKineticPrior(0, "gamma", priorG0.get());
    m.addKineticPrior(1, "gamma", priorG1.get());
    m.addKineticPrior(0, "basal", priorB.get());
    m.addKineticPrior(0, "decay", priorD.get());
    m.addKineticPrior(1, "init", priorA.get());
    m.addKineticPrior(1, "sigma", priorSig.get());

    CMatrix xPlant;
    m.solveObs(f, xPlant, 0);
    for(unsigned int n = 0; n < nObs; n++)
    {
      Y.setVal(xPlant.getVal(n, 0) + 0.12 * sin((double)n), n, 0);
      Y.setVal(xPlant.getVal(n, 1) + 0.09 * cos((double)n), n, 1);
    }
    CTranscriptionModel m2(grid, obs, Y, 0, resp, TranscriptionLink::Exp, 0);
    m2.setB(0, 0.08); m2.setS(0, 1.0); m2.setD(0, 0.9); m2.setA(0, 0.02);
    m2.setGamma(0, 0.7); m2.setSigma(0, 0.25);
    m2.setB(1, 0.06); m2.setS(1, 0.8); m2.setD(1, 1.1); m2.setA(1, -0.03);
    m2.setGamma(1, 1.2); m2.setSigma(1, 0.3);
    m2.fixGamma(0, false);
    m2.fixGamma(1, false);
    m2.fixSigma(0, false);
    m2.fixSigma(1, false);
    m2.addKineticPrior(0, "gamma", priorG0.get());
    m2.addKineticPrior(1, "gamma", priorG1.get());
    m2.addKineticPrior(0, "basal", priorB.get());
    m2.addKineticPrior(0, "decay", priorD.get());
    m2.addKineticPrior(1, "init", priorA.get());
    m2.addKineticPrior(1, "sigma", priorSig.get());

    const double ll = m2.logLik(f);
    expect(isfinite(ll), "coverage: exp/act/rep logLik finite");
    expect(m2.getGamma(0) == 0.7 && m2.getGamma(1) == 1.2,
           "coverage: gamma getters");
    expect(isnan(m2.getGamma(0)) == false, "coverage: saturating gamma not NaN");
    expect(m2.numGenes() == 2 && m2.numObs() == nObs, "coverage: size accessors");
    expect(fabs(m2.gridStep() - T / (double)(P - 1)) < 1e-14, "coverage: gridStep");
    expect(m2.latentRows() == P && m2.latentCols() == 1, "coverage: latent dims");

    m2.setLatent(f);
    expect(m2.hasLatent(), "coverage: hasLatent after setLatent");
    expect(m2.latent().getRows() == P, "coverage: latent() accessor");
    checkPsiGradients(m2, "coverage exp/act/rep + free γ/σ + priors");

    vector<SampledParam> sampled;
    m2.sampledParams(sampled);
    expect(sampled.size() == m2.getOptNumParams(),
           "coverage: sampledParams count matches free ψ");
    bool sawGamma = false, sawSigma = false, sawInit = false;
    for(unsigned int i = 0; i < sampled.size(); i++)
    {
      if(sampled[i].name.find("gamma") != string::npos) sawGamma = true;
      if(sampled[i].name.find("sigma") != string::npos) sawSigma = true;
      if(sampled[i].name.find("init") != string::npos) sawInit = true;
    }
    expect(sawGamma && sawSigma && sawInit, "coverage: sampledParams names include γ/σ/A");
    const COptimisable& opt = m2.optimisable();
    expect(&opt == static_cast<const COptimisable*>(&m2),
           "coverage: optimisable() returns *this");
  }

  // Identity + Activation with Yvar (σ not free); free S via prior (no pin).
  {
    CMatrix Y(nObs, 1);
    CMatrix Yvar(nObs, 1);
    for(unsigned int n = 0; n < nObs; n++)
    {
      Y.setVal(0.4 * sin((double)n), n, 0);
      Yvar.setVal(0.05 + 0.01 * (double)(n % 3), n, 0);
    }
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Activation);
    unique_ptr<CGammaDist> priorS(new CGammaDist());
    unique_ptr<CGammaDist> priorG(new CGammaDist());
    CTranscriptionModel m(grid, obs, Y, &Yvar, resp, TranscriptionLink::Identity, -1);
    m.setB(0, 0.1); m.setS(0, 0.9); m.setD(0, 1.0); m.setA(0, 0.0);
    m.setGamma(0, 0.5);
    m.fixGamma(0, false);
    m.addKineticPrior(0, "sensitivity", priorS.get());
    m.addKineticPrior(0, "gamma", priorG.get());
    m.assertIdentifiability();
    m.setLatent(f);
    expect(m.getOptNumParams() >= 5, "coverage: Yvar drops free σ from opt");
    // With Yvar, sigma is excluded from opt params.
    unsigned int nFree = m.getOptNumParams();
    vector<SampledParam> sampled;
    m.sampledParams(sampled);
    expect(sampled.size() == nFree, "coverage: Yvar sampledParams omit σ");
    bool sawSigma = false;
    for(unsigned int i = 0; i < sampled.size(); i++)
      if(sampled[i].name.find("sigma") != string::npos) sawSigma = true;
    expect(!sawSigma, "coverage: Yvar path has no free sigma in sampledParams");
    const double ll = m.logLik(f);
    expect(isfinite(ll), "coverage: Yvar logLik finite");
    checkPsiGradients(m, "coverage Yvar + activation + free γ");
  }

  // Linear gene: getGamma is NaN; fixD / free S pinned by reference.
  {
    CMatrix Y(nObs, 1);
    Y.zeros();
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
    CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    expect(isnan(m.getGamma(0)), "coverage: linear getGamma is NaN");
    expect(m.isSFixed(0), "coverage: pin sets isSFixed");
    m.fixD(0, true);
    expect(m.isDFixed(0), "coverage: fixD");
    m.setA(0, 0.25);
    expect(m.getA(0) == 0.25 && m.getB(0) > 0 && m.getS(0) > 0 && m.getD(0) > 0,
           "coverage: kinetic getters");
    m.setSigma(0, 0.15);
    expect(m.getSigma(0) == 0.15, "coverage: sigma getter");
  }

  // 1×P grid constructor normalisation.
  {
    CMatrix gridRow(1, P);
    for(unsigned int i = 0; i < P; i++)
      gridRow.setVal((double)i * T / (double)(P - 1), 0, i);
    CMatrix Y(nObs, 1);
    Y.zeros();
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
    CTranscriptionModel m(gridRow, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    expect(fabs(m.gridStep() - T / (double)(P - 1)) < 1e-14,
           "coverage: 1×P grid normalised");
    m.setLatent(f);
    expect(isfinite(m.computeObjectiveVal()), "coverage: objective after 1×P grid");
  }

  // Constructor / setter / prior refusal paths.
  {
    CMatrix Y(nObs, 1);
    Y.zeros();
    vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
    bool threw = false;
    try
    {
      CMatrix evenP = makeUniformGrid(20, T); // even length
      CTranscriptionModel m(evenP, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: even P refused");

    threw = false;
    try
    {
      CMatrix nonuni = makeUniformGrid(P, T);
      nonuni.setVal(nonuni.getVal(5) + 0.05, 5);
      CTranscriptionModel m(nonuni, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-uniform grid refused");

    threw = false;
    try
    {
      CMatrix badShape(2, 2);
      CTranscriptionModel m(badShape, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-vector grid refused");

    threw = false;
    try
    {
      vector<unsigned int> empty;
      CTranscriptionModel m(grid, empty, Y, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: empty obsIdx refused");

    threw = false;
    try
    {
      CMatrix Ybad(nObs + 1, 1);
      CTranscriptionModel m(grid, obs, Ybad, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: Y rows mismatch refused");

    threw = false;
    try
    {
      vector<TranscriptionResponse> resp2(2, TranscriptionResponse::Linear);
      CTranscriptionModel m(grid, obs, Y, 0, resp2, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: responses size mismatch refused");

    threw = false;
    try
    {
      vector<unsigned int> oddObs;
      oddObs.push_back(1);
      CMatrix Y1(1, 1);
      Y1.zeros();
      CTranscriptionModel m(grid, oddObs, Y1, 0, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: odd obsIdx refused");

    threw = false;
    try
    {
      CMatrix Yv(nObs, 2);
      CTranscriptionModel m(grid, obs, Y, &Yv, resp, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: Yvar shape mismatch refused");

    threw = false;
    try
    {
      CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 9);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: pinReferenceGene out of range refused");

    CTranscriptionModel mOk(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    threw = false;
    try { mOk.setB(0, -1.0); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-positive B refused");
    threw = false;
    try { mOk.setS(0, 0.0); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-positive S refused");
    threw = false;
    try { mOk.setD(0, -0.1); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-positive D refused");
    threw = false;
    try { mOk.setSigma(0, -0.2); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: non-positive sigma refused");
    threw = false;
    try { mOk.setGamma(0, 1.0); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: setGamma on linear refused");
    threw = false;
    try { mOk.fixGamma(0, true); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: fixGamma on linear refused");
    threw = false;
    try { mOk.getB(3); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: gene out of range refused");
    threw = false;
    try { mOk.addKineticPrior(0, "gamma", 0); }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: null prior refused");
    threw = false;
    try
    {
      unique_ptr<CGammaDist> p(new CGammaDist());
      mOk.addKineticPrior(0, "gamma", p.get());
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: gamma prior on linear refused");
    threw = false;
    try
    {
      unique_ptr<CGammaDist> p(new CGammaDist());
      mOk.addKineticPrior(0, "notAParam", p.get());
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: unknown kinetic name refused");
    threw = false;
    try { (void)mOk.latent(); } catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: latent() without setLatent refused");
    threw = false;
    try { (void)mOk.computeObjectiveVal(); }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: objective without latent refused");
    threw = false;
    try
    {
      CMatrix g;
      mOk.computeObjectiveGradParams(g);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: grad without latent refused");

    // Non-positive Yvar entry.
    {
      CMatrix Yv(nObs, 1);
      Yv.setVals(0.1);
      Yv.setVal(0.0, 0, 0);
      CTranscriptionModel mY(grid, obs, Y, &Yv, resp, TranscriptionLink::Identity, 0);
      threw = false;
      try { (void)mY.logLik(f); }
      catch(const ndlexceptions::Error&) { threw = true; }
      expect(threw, "coverage: non-positive Yvar refused in logLik");
    }
  }

  // O6: gamma prior (not fix) clears saturating free direction under exp.
  {
    vector<TranscriptionResponse> act(1, TranscriptionResponse::Activation);
    CMatrix Y1(nObs, 1);
    Y1.zeros();
    CTranscriptionModel m(grid, obs, Y1, 0, act, TranscriptionLink::Exp, 0);
    unique_ptr<CGammaDist> pg(new CGammaDist());
    m.addKineticPrior(0, "gamma", pg.get());
    bool ok = true;
    try { m.assertIdentifiability(); }
    catch(...) { ok = false; }
    expect(ok, "coverage: gamma prior clears O6 saturating direction");
  }

  // O6 message joins multiple free gamma names; P=1 refuses h; fixS; γ cache refresh.
  {
    vector<TranscriptionResponse> act(2, TranscriptionResponse::Activation);
    CMatrix Y2(nObs, 2);
    Y2.zeros();
    CTranscriptionModel m(grid, obs, Y2, 0, act, TranscriptionLink::Exp, 0);
    bool threw = false;
    try { m.assertIdentifiability(); }
    catch(const ndlexceptions::Error& e)
    {
      threw = true;
      expect(e.getMessage().find(",") != string::npos,
             "coverage: multi-gamma O6 message joins with comma");
    }
    expect(threw, "coverage: two free gammas under exp refused");

    CMatrix one(1, 1);
    one.setVal(0.0, 0);
    vector<unsigned int> obs0;
    obs0.push_back(0);
    CMatrix Y0(1, 1);
    Y0.zeros();
    vector<TranscriptionResponse> lin(1, TranscriptionResponse::Linear);
    threw = false;
    try
    {
      CTranscriptionModel m1(one, obs0, Y0, 0, lin, TranscriptionLink::Identity, 0);
    }
    catch(const ndlexceptions::Error&) { threw = true; }
    expect(threw, "coverage: P=1 zero step h refused");

    CMatrix Yfix(nObs, 1);
    Yfix.zeros();
    CTranscriptionModel mFix(grid, obs, Yfix,
                             0, vector<TranscriptionResponse>(1, TranscriptionResponse::Linear),
                             TranscriptionLink::Identity, 0);
    mFix.fixS(0, false);
    expect(!mFix.isSFixed(0), "coverage: fixS(false) clears pin");
    mFix.fixS(0, true);
    expect(mFix.isSFixed(0), "coverage: fixS(true)");

    // Invalidate g-cache via setOptParams(gamma), then computeObjectiveVal rebuilds.
    vector<TranscriptionResponse> act1(1, TranscriptionResponse::Activation);
    CMatrix Y1(nObs, 1);
    for(unsigned int n = 0; n < nObs; n++)
      Y1.setVal(0.2 * sin((double)n), n, 0);
    unique_ptr<CGammaDist> pg(new CGammaDist());
    CTranscriptionModel mG(grid, obs, Y1, 0, act1, TranscriptionLink::Identity, 0);
    mG.setGamma(0, 0.8);
    mG.fixGamma(0, false);
    mG.addKineticPrior(0, "gamma", pg.get());
    mG.fixSigma(0, true);
    mG.setLatent(f);
    CMatrix params(1, mG.getOptNumParams());
    mG.getOptParams(params);
    // Bump unconstrained gamma slot (last free param that is gamma — search by set/get).
    const double g0 = mG.getGamma(0);
    for(unsigned int j = 0; j < params.getCols(); j++)
    {
      CMatrix trial(params);
      trial.setVal(params.getVal(j) + 0.05, j);
      mG.setOptParams(trial);
      if(fabs(mG.getGamma(0) - g0) > 1e-12)
      {
        expect(isfinite(mG.computeObjectiveVal()),
               "coverage: computeObjectiveVal rebuilds g-cache after gamma setOptParams");
        mG.setOptParams(params);
        break;
      }
      mG.setOptParams(params);
    }
  }
}

double essMean(const CMatrix& S, unsigned int col)
{
  double m = 0.0;
  for(unsigned int s = 0; s < S.getRows(); s++)
    m += S.getVal(s, col);
  return m / (double)S.getRows();
}

double essVar(const CMatrix& S, unsigned int col, double mean)
{
  double v = 0.0;
  for(unsigned int s = 0; s < S.getRows(); s++)
  {
    const double d = S.getVal(s, col) - mean;
    v += d * d;
  }
  return v / (double)S.getRows();
}

void exactLinObsPosterior(const CMatrix& K, const CMatrix& H, const CMatrix& y,
                          double sigma2, CMatrix& mu, CMatrix& Sigma)
{
  // Prior f ~ N(0,K); y | f ~ N(H f, σ² I).
  const unsigned int P = K.getRows();
  const unsigned int nObs = H.getRows();
  CMatrix Kinv(P, P);
  {
    CMatrix U(P, P);
    CMatrix Kwork(K);
    jitChol(U, Kwork, 20);
    Kinv.setSymmetric(true);
    Kinv.pdinv(U);
  }
  CMatrix HtH(P, P);
  HtH.gemm(H, H, 1.0, 0.0, "t", "n");
  CMatrix Prec(Kinv);
  Prec.axpy(HtH, 1.0 / sigma2);
  Prec.setSymmetric(true);
  CMatrix Uprec(P, P);
  jitChol(Uprec, Prec, 20);
  Sigma.resize(P, P);
  Sigma.setSymmetric(true);
  Sigma.pdinv(Uprec);

  CMatrix Hty(P, 1);
  Hty.gemv(H, y, 1.0, 0.0, "t");
  mu.resize(P, 1);
  mu.gemv(Sigma, Hty, 1.0 / sigma2, 0.0, "n");
  (void)nObs;
}

void buildLinearObsMap(CTranscriptionModel& m, CMatrix& H, CMatrix& x0)
{
  // x(f) = x(0) + H f for identity/linear (affine from B,A).
  const unsigned int P = m.latentRows();
  const unsigned int nObs = m.numObs();
  CMatrix f(P, 1);
  f.zeros();
  m.solveObs(f, x0, 0);
  H.resize(nObs, P);
  CMatrix x;
  for(unsigned int j = 0; j < P; j++)
  {
    f.setVal(1.0, j);
    m.solveObs(f, x, 0);
    for(unsigned int n = 0; n < nObs; n++)
      H.setVal(x.getVal(n, 0) - x0.getVal(n, 0), n, j);
    f.setVal(0.0, j);
  }
}

void testEssLatentSeam()
{
  cout << "=== CEss(CLatentLogLik) seam ===" << endl;
  const unsigned int n = 5;
  CMatrix X(n, 1), y(n, 1);
  for(unsigned int i = 0; i < n; i++)
  {
    X.setVal(0.4 * (double)i, i);
    y.setVal(0.2 * (double)i - 0.1, i);
  }
  CRbfKern kern(X);
  kern.setVariance(1.0);
  kern.setInverseWidth(1.5);
  CMatrix K(n, n);
  kern.compute(K, X);
  CMatrix U(n, n);
  jitChol(U, K, 20);
  CGaussianNoise noise(&y);
  noise.setVariance(0.2);
  noise.setBiasVal(0.0, 0);
  CNoiseLatentLogLik adapter(noise, y);

  CMatrix f0(n, 1);
  f0.zeros();
  CMatrix logDens(n, 1), hess(1, 1);
  const double ll0 = essLogLikelihood(noise, y, f0, logDens, hess);
  // Shared global RNG: run each path from the same seed separately.
  CMatrix Snoise, Slik, llN, llL;
  {
    CEss essNoise(U, y, noise, 0, 99);
    essNoise.setState(f0);
    expect(fabs(essNoise.lastLogLik() - ll0) < 1e-12,
           "CEss seam: noise-ctor logLik matches oracle");
    for(unsigned int i = 0; i < 40; i++)
      essNoise.step();
    essNoise.sample(8, Snoise, llN);
  }
  {
    CEss essLik(U, adapter, 0, 99);
    essLik.setState(f0);
    expect(fabs(essLik.lastLogLik() - ll0) < 1e-12,
           "CEss seam: lik-ctor logLik matches oracle");
    for(unsigned int i = 0; i < 40; i++)
      essLik.step();
    essLik.sample(8, Slik, llL);
  }
  double maxDiff = 0.0;
  for(unsigned int s = 0; s < Snoise.getRows(); s++)
  {
    maxDiff = max(maxDiff, fabs(llN.getVal(s) - llL.getVal(s)));
    for(unsigned int j = 0; j < Snoise.getCols(); j++)
      maxDiff = max(maxDiff, fabs(Snoise.getVal(s, j) - Slik.getVal(s, j)));
  }
  expect(maxDiff < 1e-12, "CEss seam: same seed → identical samples vs noise ctor");
}

void testO3LinearGaussian()
{
  cout << "=== O3 linear-Gaussian CV vs exact posterior ===" << endl;
  const unsigned int P = 21;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();
  CMatrix Y(nObs, 1);
  for(unsigned int n = 0; n < nObs; n++)
    Y.setVal(0.15 * sin(2.0 * M_PI * (double)n / (double)nObs), n, 0);

  vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
  CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
  m.setB(0, 1e-8); // ~0 for O3 (positive constraint)
  m.setS(0, 1.0);
  m.setD(0, 0.8);
  m.setA(0, 0.0);
  m.setSigma(0, 0.25);
  m.fixSigma(0, true);

  CMatrix H, x0;
  buildLinearObsMap(m, H, x0);
  CMatrix yLin(nObs, 1);
  for(unsigned int n = 0; n < nObs; n++)
    yLin.setVal(Y.getVal(n) - x0.getVal(n), n);

  CRbfKern kern(grid);
  kern.setVariance(1.0);
  kern.setInverseWidth(2.0);
  CMatrix K(P, P);
  kern.compute(K, grid);
  CMatrix mu, Sigma;
  exactLinObsPosterior(K, H, yLin, 0.25 * 0.25, mu, Sigma);

  CMatrix Xc(3, 1);
  Xc.setVal(grid.getVal(4), 0);
  Xc.setVal(grid.getVal(10), 1);
  Xc.setVal(grid.getVal(16), 2);
  CControlVar cv(kern, grid, Xc, m, 0, 0, 17);
  CMatrix f0(P, 1);
  f0.zeros();
  cv.initialiseFromLatent(f0);
  for(unsigned int i = 0; i < 500; i++)
    cv.sweep();
  CMatrix S, ll;
  cv.sample(4000, 2, S, ll);

  // Check a few grid sites (mean within MC band; var relative).
  const unsigned int checkIdx[] = {0, 5, 10, 15, 20};
  for(unsigned int c = 0; c < 5; c++)
  {
    const unsigned int j = checkIdx[c];
    const double mHat = essMean(S, j);
    const double vHat = essVar(S, j, mHat);
    const double mTrue = mu.getVal(j);
    const double vTrue = Sigma.getVal(j, j);
    const double se = sqrt(max(vHat, 1e-12) / (double)S.getRows()) * 3.0; // crude; ESS ≪ n
    // Inflate for autocorrelation.
    const double band = max(0.15, 8.0 * se + 0.05 * fabs(mTrue));
    expect(fabs(mHat - mTrue) < band,
           "O3: CV mean near exact at grid " + ndlstrutil::itoa((int)j));
    const double vBand = max(0.2 * max(vTrue, 0.05), 0.05);
    expect(fabs(vHat - vTrue) < vBand,
           "O3: CV var near exact at grid " + ndlstrutil::itoa((int)j));
    cout << "  info: O3 j=" << j << " mean " << mHat << " vs " << mTrue
         << " var " << vHat << " vs " << vTrue << endl;
  }
}

void testO4CvVsEss()
{
  cout << "=== O4 CV vs ESS (exp / activation, fixed ψ) ===" << endl;
  const unsigned int P = 21;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();
  CMatrix Y(nObs, 1);
  for(unsigned int n = 0; n < nObs; n++)
    Y.setVal(0.3 + 0.2 * cos(2.0 * M_PI * (double)n / (double)nObs), n, 0);

  vector<TranscriptionResponse> resp(1, TranscriptionResponse::Activation);
  unique_ptr<CGammaDist> pg(new CGammaDist());
  CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Exp, 0);
  m.setB(0, 0.05); m.setS(0, 1.0); m.setD(0, 1.0); m.setA(0, 0.0);
  m.setGamma(0, 0.8); m.setSigma(0, 0.2);
  m.fixGamma(0, true);
  m.fixSigma(0, true);
  m.addKineticPrior(0, "gamma", pg.get()); // proper even if fixed

  CRbfKern kern(grid);
  kern.setVariance(0.8);
  kern.setInverseWidth(1.5);
  CMatrix K(P, P);
  kern.compute(K, grid);
  CMatrix U(P, P);
  jitChol(U, K, 20);

  CMatrix f0(P, 1);
  f0.zeros();
  CEss ess(U, m, 0, 31);
  ess.setState(f0);
  for(unsigned int i = 0; i < 400; i++)
    ess.step();
  CMatrix SEss, llEss;
  ess.sample(3000, SEss, llEss);

  CMatrix Xc(3, 1);
  Xc.setVal(grid.getVal(2), 0);
  Xc.setVal(grid.getVal(10), 1);
  Xc.setVal(grid.getVal(18), 2);
  CControlVar cv(kern, grid, Xc, m, 0, 0, 31);
  cv.initialiseFromLatent(f0);
  for(unsigned int i = 0; i < 400; i++)
    cv.sweep();
  CMatrix SCv, llCv;
  cv.sample(3000, 2, SCv, llCv);

  const unsigned int checkIdx[] = {0, 10, 20};
  for(unsigned int c = 0; c < 3; c++)
  {
    const unsigned int j = checkIdx[c];
    const double mE = essMean(SEss, j);
    const double mC = essMean(SCv, j);
    const double vE = essVar(SEss, j, mE);
    const double vC = essVar(SCv, j, mC);
    const double meanBand = max(0.25, 0.35 * max(fabs(mE), fabs(mC)));
    const double varBand = max(0.15, 0.5 * max(vE, vC));
    expect(fabs(mE - mC) < meanBand,
           "O4: CV/ESS mean agree at grid " + ndlstrutil::itoa((int)j));
    expect(fabs(vE - vC) < varBand,
           "O4: CV/ESS var agree at grid " + ndlstrutil::itoa((int)j));
    cout << "  info: O4 j=" << j << " mean ESS=" << mE << " CV=" << mC
         << " var ESS=" << vE << " CV=" << vC << endl;
  }
}

void testO5SyntheticRecovery()
{
  cout << "=== O5 synthetic recovery (alternating sampler smoke) ===" << endl;
  const unsigned int P = 21;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();

  // Plant f and ψ, simulate Y.
  CMatrix fTrue(P, 1);
  for(unsigned int i = 0; i < P; i++)
    fTrue.setVal(0.4 * sin(2.0 * M_PI * grid.getVal(i) / T), i);
  CMatrix Y(nObs, 1);
  Y.zeros();
  vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
  {
    CTranscriptionModel plant(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    plant.setB(0, 0.12); plant.setS(0, 1.0); plant.setD(0, 0.9); plant.setA(0, 0.05);
    plant.setSigma(0, 0.15);
    CMatrix x;
    plant.solveObs(fTrue, x, 0);
    ndlutil::init_genrand(7);
    for(unsigned int n = 0; n < nObs; n++)
      Y.setVal(x.getVal(n) + 0.15 * ndlutil::randn(), n, 0);
  }

  unique_ptr<CGammaDist> pB(new CGammaDist());
  unique_ptr<CGammaDist> pD(new CGammaDist());
  unique_ptr<CGaussianDist> pA(new CGaussianDist());
  CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
  m.setB(0, 0.2); m.setS(0, 1.0); m.setD(0, 1.2); m.setA(0, 0.0);
  m.setSigma(0, 0.15);
  m.fixSigma(0, true);
  m.addKineticPrior(0, "basal", pB.get());
  m.addKineticPrior(0, "decay", pD.get());
  m.addKineticPrior(0, "init", pA.get());

  CRbfKern kern(grid);
  kern.setVariance(1.0);
  kern.setInverseWidth(2.0);
  CMatrix Xc(3, 1);
  Xc.setVal(grid.getVal(4), 0);
  Xc.setVal(grid.getVal(10), 1);
  Xc.setVal(grid.getVal(16), 2);

  CTranscriptionMcmc mcmc(m, kern, grid, Xc, 0, 0, 41, 0);
  mcmc.setLatent(fTrue);
  for(unsigned int i = 0; i < 200; i++)
    mcmc.step(true); // burn-in with step adaptation
  CMatrix fS, psiS, ll;
  mcmc.sample(800, 2, fS, psiS, ll);

  // True B in constrained space; compare to posterior mean of basal via getOptParams order:
  // free: B, D, A (S pinned, sigma fixed).
  vector<double> Bdraws;
  CMatrix params(1, m.getOptNumParams());
  for(unsigned int s = 0; s < psiS.getRows(); s++)
  {
    for(unsigned int j = 0; j < params.getCols(); j++)
      params.setVal(psiS.getVal(s, j), j);
    m.setOptParams(params);
    Bdraws.push_back(m.getB(0));
  }
  sort(Bdraws.begin(), Bdraws.end());
  const double Blo = Bdraws[(size_t)(0.05 * (double)Bdraws.size())];
  const double Bhi = Bdraws[(size_t)(0.95 * (double)Bdraws.size())];
  expect(Blo <= 0.12 && 0.12 <= Bhi,
         "O5: planted B=0.12 inside 90% posterior interval");
  cout << "  info: O5 B 90% CI [" << Blo << ", " << Bhi << "] "
       << "kinAccept=" << mcmc.kineticAcceptRate()
       << " latAccept=" << mcmc.latentAcceptRate() << endl;
  expect(mcmc.kineticAcceptRate() > 0.05 && mcmc.kineticAcceptRate() < 0.8,
         "O5: kinetic accept rate in a sane band after adaptation");
}

void testPhase3HmcKinetic()
{
  cout << "=== Phase 3 HMC kinetic move ===" << endl;
  const unsigned int P = 21;
  const double T = 2.0;
  CMatrix grid = makeUniformGrid(P, T);
  vector<unsigned int> obs = allEven(P);
  const unsigned int nObs = (unsigned int)obs.size();

  CMatrix fTrue(P, 1);
  for(unsigned int i = 0; i < P; i++)
    fTrue.setVal(0.35 * sin(2.0 * M_PI * grid.getVal(i) / T), i);
  CMatrix Y(nObs, 1);
  Y.zeros();
  vector<TranscriptionResponse> resp(1, TranscriptionResponse::Linear);
  {
    CTranscriptionModel plant(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
    plant.setB(0, 0.15); plant.setS(0, 1.0); plant.setD(0, 1.0); plant.setA(0, 0.0);
    plant.setSigma(0, 0.12);
    CMatrix x;
    plant.solveObs(fTrue, x, 0);
    ndlutil::init_genrand(3);
    for(unsigned int n = 0; n < nObs; n++)
      Y.setVal(x.getVal(n) + 0.12 * ndlutil::randn(), n, 0);
  }

  unique_ptr<CGammaDist> pB(new CGammaDist());
  unique_ptr<CGammaDist> pD(new CGammaDist());
  unique_ptr<CGaussianDist> pA(new CGaussianDist());
  CTranscriptionModel m(grid, obs, Y, 0, resp, TranscriptionLink::Identity, 0);
  m.setB(0, 0.25); m.setS(0, 1.0); m.setD(0, 1.3); m.setA(0, 0.0);
  m.setSigma(0, 0.12);
  m.fixSigma(0, true);
  m.addKineticPrior(0, "basal", pB.get());
  m.addKineticPrior(0, "decay", pD.get());
  m.addKineticPrior(0, "init", pA.get());

  CRbfKern kern(grid);
  kern.setVariance(1.0);
  kern.setInverseWidth(2.0);
  CMatrix Xc(3, 1);
  Xc.setVal(grid.getVal(4), 0);
  Xc.setVal(grid.getVal(10), 1);
  Xc.setVal(grid.getVal(16), 2);

  // Fixed-f HMC: invalidate after setLatent; samples move ψ.
  {
    CTranscriptionMcmc mcmc(m, kern, grid, Xc, 0, 0, 53, 0);
    mcmc.setLatent(fTrue);
    mcmc.setKinetic(TranscriptionKinetic::Hmc);
    mcmc.setHmcStepSize(0.08);
    mcmc.setHmcNumLeapfrog(6);
    expect(mcmc.kinetic() == TranscriptionKinetic::Hmc, "Phase 3: kinetic mode Hmc");
    CMatrix params0(1, m.getOptNumParams());
    m.getOptParams(params0);
    for(unsigned int i = 0; i < 50; i++)
    {
      // Hold f fixed: only kinetic HMC (skip CV by calling hmc path after setLatent).
      m.setLatent(fTrue);
      mcmc.hmc().invalidate();
      mcmc.hmc().step();
    }
    CMatrix params1(1, m.getOptNumParams());
    m.getOptParams(params1);
    double moved = 0.0;
    for(unsigned int j = 0; j < params0.getCols(); j++)
      moved += fabs(params1.getVal(j) - params0.getVal(j));
    expect(moved > 1e-4, "Phase 3: fixed-f HMC moves ψ");
    expect(mcmc.hmc().acceptRate() > 0.1, "Phase 3: fixed-f HMC accept rate > 0.1");
    cout << "  info: fixed-f HMC accept=" << mcmc.hmc().acceptRate()
         << " step=" << mcmc.hmcStepSize() << endl;
  }

  // Alternating CV + HMC with dual-averaging burn-in; planted B in 90% CI.
  {
    m.setB(0, 0.25); m.setD(0, 1.3); m.setA(0, 0.0);
    CTranscriptionMcmc mcmc(m, kern, grid, Xc, 0, 0, 59, 0);
    mcmc.setLatent(fTrue);
    mcmc.setKinetic(TranscriptionKinetic::Hmc);
    mcmc.setHmcStepSize(0.05);
    mcmc.setHmcNumLeapfrog(8);
    mcmc.adaptKinetic(150, 0.8);
    expect(mcmc.hmcStepSize() > 0.0, "Phase 3: adaptKinetic left positive step size");
    CMatrix fS, psiS, ll;
    mcmc.sample(600, 2, fS, psiS, ll);
    vector<double> Bdraws;
    CMatrix params(1, m.getOptNumParams());
    for(unsigned int s = 0; s < psiS.getRows(); s++)
    {
      for(unsigned int j = 0; j < params.getCols(); j++)
        params.setVal(psiS.getVal(s, j), j);
      m.setOptParams(params);
      Bdraws.push_back(m.getB(0));
    }
    sort(Bdraws.begin(), Bdraws.end());
    const double Blo = Bdraws[(size_t)(0.05 * (double)Bdraws.size())];
    const double Bhi = Bdraws[(size_t)(0.95 * (double)Bdraws.size())];
    expect(Blo <= 0.15 && 0.15 <= Bhi,
           "Phase 3: planted B=0.15 inside 90% HMC posterior interval");
    cout << "  info: Phase 3 HMC B 90% CI [" << Blo << ", " << Bhi << "] "
         << "kinAccept=" << mcmc.kineticAcceptRate()
         << " step=" << mcmc.hmcStepSize() << endl;
    expect(mcmc.kineticAcceptRate() > 0.15 && mcmc.kineticAcceptRate() < 0.95,
           "Phase 3: HMC accept rate in a sane band after adaptation");
  }

  // Switching back to RW still works.
  {
    CTranscriptionMcmc mcmc(m, kern, grid, Xc, 0, 0, 61, 0);
    mcmc.setLatent(fTrue);
    mcmc.setKinetic(TranscriptionKinetic::Hmc);
    mcmc.step(false);
    mcmc.setKinetic(TranscriptionKinetic::RandomWalk);
    expect(mcmc.kinetic() == TranscriptionKinetic::RandomWalk,
           "Phase 3: can switch back to RandomWalk");
    mcmc.step(true);
    expect(true, "Phase 3: RW step after HMC switch");
  }
}

} // namespace

int main()
{
  try
  {
    testO1Quadrature();
    testO2Gradients();
    testGuards();
    testO6Identifiability();
    testPhase1LogLikAndGrad();
    testCoverageExpand();
    testEssLatentSeam();
    testO3LinearGaussian();
    testO4CvVsEss();
    testO5SyntheticRecovery();
    testPhase3HmcKinetic();
  }
  catch(const exception& e)
  {
    cout << "FAIL exception: " << e.what() << endl;
    return 1;
  }
  if(gFails)
  {
    cout << gFails << " FAILURES" << endl;
    return 1;
  }
  cout << "ALL TESTS PASSED" << endl;
  return 0;
}
