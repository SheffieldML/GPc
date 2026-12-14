/* CIP-0063 Phase 0–1: ndlode solver (O1–O2) and CTranscriptionModel (O6 + ψ FD / O3 precursor). */
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "COde.h"
#include "CTranscriptionModel.h"
#include "CMatrix.h"
#include "CDist.h"
#include "ndlutil.h"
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
