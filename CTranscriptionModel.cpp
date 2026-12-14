#include "CTranscriptionModel.h"

#include <cmath>
#include <limits>
#include <sstream>

#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

double responseG(TranscriptionResponse r, double a, double gamma)
{
  switch(r)
  {
  case TranscriptionResponse::Linear:
    return a;
  case TranscriptionResponse::Activation:
    return a / (gamma + a);
  case TranscriptionResponse::Repression:
    return 1.0 / (gamma + a);
  }
  return a;
}

double dResponseDa(TranscriptionResponse r, double a, double gamma)
{
  switch(r)
  {
  case TranscriptionResponse::Linear:
    return 1.0;
  case TranscriptionResponse::Activation:
    return gamma / ((gamma + a) * (gamma + a));
  case TranscriptionResponse::Repression:
    return -1.0 / ((gamma + a) * (gamma + a));
  }
  return 1.0;
}

double dResponseDgamma(TranscriptionResponse r, double a, double gamma)
{
  switch(r)
  {
  case TranscriptionResponse::Linear:
    return 0.0;
  case TranscriptionResponse::Activation:
    return -a / ((gamma + a) * (gamma + a));
  case TranscriptionResponse::Repression:
    return -1.0 / ((gamma + a) * (gamma + a));
  }
  return 0.0;
}

} // namespace

CTranscriptionModel::CTranscriptionModel(const CMatrix& gridIn,
                                         const vector<unsigned int>& obsIdxIn,
                                         const CMatrix& YIn,
                                         const CMatrix* YvarIn,
                                         const vector<TranscriptionResponse>& responsesIn,
                                         TranscriptionLink linkIn,
                                         int pinReferenceGene)
  : grid(gridIn),
    obsIdx(obsIdxIn),
    Y(YIn),
    hasYvar(false),
    responses(responsesIn),
    link(linkIn),
    pinGene(pinReferenceGene),
    nGenes(YIn.getCols()),
    latentValid(false),
    gCacheValid(false)
{
  if(grid.getCols() != 1 && grid.getRows() != 1)
    throw ndlexceptions::Error("CTranscriptionModel: grid must be P×1 or 1×P");
  if(grid.getCols() != 1)
  {
    // Normalise to P×1.
    CMatrix tmp(grid.getCols(), 1);
    for(unsigned int i = 0; i < grid.getCols(); i++)
      tmp.setVal(grid.getVal(0, i), i);
    grid = tmp;
  }
  const unsigned int P = grid.getRows();
  if(P < 1 || (P % 2) == 0)
    throw ndlexceptions::Error("CTranscriptionModel: grid length P must be odd and >= 1");
  h = grid.getVal(P - 1) - grid.getVal(0);
  if(P > 1)
    h /= (double)(P - 1);
  if(!(h > 0.0))
    throw ndlexceptions::Error("CTranscriptionModel: grid step h must be positive");

  for(unsigned int i = 1; i < P; i++)
  {
    const double hi = grid.getVal(i) - grid.getVal(i - 1);
    if(fabs(hi - h) > 1e-12 * max(1.0, fabs(h)))
      throw ndlexceptions::Error("CTranscriptionModel: grid must be uniform");
  }

  if(obsIdx.size() == 0)
    throw ndlexceptions::Error("CTranscriptionModel: empty observation index");
  if(Y.getRows() != obsIdx.size())
    throw ndlexceptions::Error("CTranscriptionModel: Y rows must match obsIdx");
  if(responses.size() != nGenes)
    throw ndlexceptions::Error("CTranscriptionModel: responses size must equal Y cols");

  for(unsigned int n = 0; n < obsIdx.size(); n++)
  {
    if(obsIdx[n] >= P || (obsIdx[n] % 2) != 0)
      throw ndlexceptions::Error(
          "CTranscriptionModel: obsIdx must be even grid nodes in range");
  }

  if(YvarIn != 0)
  {
    if(YvarIn->getRows() != Y.getRows() || YvarIn->getCols() != Y.getCols())
      throw ndlexceptions::Error("CTranscriptionModel: Yvar shape must match Y");
    Yvar = *YvarIn;
    hasYvar = true;
  }

  genes.resize(nGenes);
  for(unsigned int j = 0; j < nGenes; j++)
  {
    genes[j].hasGamma = (responses[j] != TranscriptionResponse::Linear);
    genes[j].transPos.reset(CTransform::defaultPositive());
    if(pinGene >= 0 && (unsigned int)pinGene == j)
      genes[j].fixS = true;
  }
  if(pinGene >= (int)nGenes)
    throw ndlexceptions::Error("CTranscriptionModel: pinReferenceGene out of range");
}

CTranscriptionModel::~CTranscriptionModel()
{
}

void CTranscriptionModel::geneBounds(unsigned int j) const
{
  if(j >= nGenes)
    throw ndlexceptions::Error("CTranscriptionModel: gene index out of range");
}

double CTranscriptionModel::getB(unsigned int j) const { geneBounds(j); return genes[j].B; }
double CTranscriptionModel::getS(unsigned int j) const { geneBounds(j); return genes[j].S; }
double CTranscriptionModel::getD(unsigned int j) const { geneBounds(j); return genes[j].D; }
double CTranscriptionModel::getA(unsigned int j) const { geneBounds(j); return genes[j].A; }
double CTranscriptionModel::getGamma(unsigned int j) const
{
  geneBounds(j);
  if(!genes[j].hasGamma)
    return numeric_limits<double>::quiet_NaN();
  return genes[j].gamma;
}
double CTranscriptionModel::getSigma(unsigned int j) const { geneBounds(j); return genes[j].sigma; }

void CTranscriptionModel::setB(unsigned int j, double v)
{
  geneBounds(j);
  if(!(v > 0.0)) throw ndlexceptions::Error("CTranscriptionModel: B must be positive");
  genes[j].B = v;
}
void CTranscriptionModel::setS(unsigned int j, double v)
{
  geneBounds(j);
  if(!(v > 0.0)) throw ndlexceptions::Error("CTranscriptionModel: S must be positive");
  genes[j].S = v;
}
void CTranscriptionModel::setD(unsigned int j, double v)
{
  geneBounds(j);
  if(!(v > 0.0)) throw ndlexceptions::Error("CTranscriptionModel: D must be positive");
  genes[j].D = v;
}
void CTranscriptionModel::setA(unsigned int j, double v)
{
  geneBounds(j);
  genes[j].A = v;
}
void CTranscriptionModel::setGamma(unsigned int j, double v)
{
  geneBounds(j);
  if(!genes[j].hasGamma)
    throw ndlexceptions::Error("CTranscriptionModel: linear response has no gamma");
  if(!(v > 0.0)) throw ndlexceptions::Error("CTranscriptionModel: gamma must be positive");
  genes[j].gamma = v;
  gCacheValid = false;
}
void CTranscriptionModel::setSigma(unsigned int j, double v)
{
  geneBounds(j);
  if(!(v > 0.0)) throw ndlexceptions::Error("CTranscriptionModel: sigma must be positive");
  genes[j].sigma = v;
}

bool CTranscriptionModel::isSFixed(unsigned int j) const { geneBounds(j); return genes[j].fixS; }
bool CTranscriptionModel::isDFixed(unsigned int j) const { geneBounds(j); return genes[j].fixD; }
void CTranscriptionModel::fixS(unsigned int j, bool fix) { geneBounds(j); genes[j].fixS = fix; }
void CTranscriptionModel::fixD(unsigned int j, bool fix) { geneBounds(j); genes[j].fixD = fix; }
void CTranscriptionModel::fixGamma(unsigned int j, bool fix)
{
  geneBounds(j);
  if(!genes[j].hasGamma)
    throw ndlexceptions::Error("CTranscriptionModel: linear response has no gamma");
  genes[j].fixGamma = fix;
}
void CTranscriptionModel::fixSigma(unsigned int j, bool fix) { geneBounds(j); genes[j].fixSigma = fix; }

CDist*& CTranscriptionModel::priorSlot(GeneParam& g, const string& which)
{
  if(which == "basal" || which == "B") return g.priorB;
  if(which == "sensitivity" || which == "S") return g.priorS;
  if(which == "decay" || which == "D") return g.priorD;
  if(which == "init" || which == "A") return g.priorA;
  if(which == "gamma") return g.priorGamma;
  if(which == "sigma") return g.priorSigma;
  throw ndlexceptions::Error("CTranscriptionModel: unknown kinetic name '" + which + "'");
}

const CDist* CTranscriptionModel::priorSlot(const GeneParam& g, const string& which) const
{
  if(which == "basal" || which == "B") return g.priorB;
  if(which == "sensitivity" || which == "S") return g.priorS;
  if(which == "decay" || which == "D") return g.priorD;
  if(which == "init" || which == "A") return g.priorA;
  if(which == "gamma") return g.priorGamma;
  if(which == "sigma") return g.priorSigma;
  throw ndlexceptions::Error("CTranscriptionModel: unknown kinetic name '" + which + "'");
}

void CTranscriptionModel::addKineticPrior(unsigned int gene, const string& which, CDist* prior)
{
  geneBounds(gene);
  if(prior == 0)
    throw ndlexceptions::Error("CTranscriptionModel: null prior");
  if((which == "gamma") && !genes[gene].hasGamma)
    throw ndlexceptions::Error("CTranscriptionModel: linear response has no gamma prior");
  priorSlot(genes[gene], which) = prior;
}

void CTranscriptionModel::assertIdentifiability() const
{
  // Scale of a (shift in f under exp link) vs free S_j: need a pinned S or a
  // prior on every free sensitivity.
  bool anyPinnedS = false;
  string freeS;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    if(genes[j].fixS)
      anyPinnedS = true;
    else if(genes[j].priorS == 0)
    {
      if(!freeS.empty())
        freeS += ", ";
      freeS += "S_gene_" + ndlstrutil::itoa((long)j);
    }
  }
  if(!freeS.empty() && !anyPinnedS)
  {
    throw ndlexceptions::Error(
        string("unidentifiable: free directions scale(a) vs ") + freeS
        + " (pin a reference gene's sensitivity, or put a prior on every free S)");
  }

  // Under exp link, saturating g(a) is invariant to joint rescaling of a and γ.
  if(link == TranscriptionLink::Exp)
  {
    string freeG;
    for(unsigned int j = 0; j < nGenes; j++)
    {
      if(genes[j].hasGamma && !genes[j].fixGamma && genes[j].priorGamma == 0)
      {
        if(!freeG.empty())
          freeG += ", ";
        freeG += "gamma_gene_" + ndlstrutil::itoa((long)j);
      }
    }
    if(!freeG.empty())
    {
      throw ndlexceptions::Error(
          string("unidentifiable: free directions scale(a) vs ") + freeG
          + " (add a prior on gamma, or fix gamma)");
    }
  }
}

void CTranscriptionModel::rebuildGCache(const CMatrix& f) const
{
  DIMENSIONMATCH(f.getRows() == grid.getRows());
  DIMENSIONMATCH(f.getCols() == 1);
  const unsigned int P = grid.getRows();
  gCache.resize(P, nGenes);
  for(unsigned int i = 0; i < P; i++)
  {
    const double fi = f.getVal(i);
    double a = fi;
    if(link == TranscriptionLink::Exp)
      a = exp(fi);
    for(unsigned int j = 0; j < nGenes; j++)
    {
      const double gamma = genes[j].hasGamma ? genes[j].gamma : 0.0;
      gCache.setVal(responseG(responses[j], a, gamma), i, j);
    }
  }
  gCacheValid = true;
}

void CTranscriptionModel::setLatent(const CMatrix& f)
{
  assertIdentifiability();
  DIMENSIONMATCH(f.getRows() == grid.getRows());
  DIMENSIONMATCH(f.getCols() == 1);
  latentF = f;
  latentValid = true;
  rebuildGCache(f);
}

const CMatrix& CTranscriptionModel::latent() const
{
  if(!latentValid)
    throw ndlexceptions::Error("CTranscriptionModel: no latent set");
  return latentF;
}

void CTranscriptionModel::solveObs(const CMatrix& f, CMatrix& xOut,
                                  vector<CMatrix>* dxdPsiPerGene) const
{
  assertIdentifiability();
  rebuildGCache(f);
  const unsigned int nObs = (unsigned int)obsIdx.size();
  xOut.resize(nObs, nGenes);
  if(dxdPsiPerGene != 0)
  {
    dxdPsiPerGene->assign(nGenes, CMatrix(nObs, (unsigned int)ndlode::PsiCount));
  }
  CMatrix gCol(grid.getRows(), 1);
  CMatrix xCol;
  CMatrix dx;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    for(unsigned int i = 0; i < grid.getRows(); i++)
      gCol.setVal(gCache.getVal(i, j), i);
    CMatrix* dxPtr = 0;
    if(dxdPsiPerGene != 0)
      dxPtr = &dx;
    ndlode::firstOrderResponse(gCol, h, genes[j].B, genes[j].S, genes[j].D,
                               genes[j].A, obsIdx, xCol, dxPtr);
    for(unsigned int n = 0; n < nObs; n++)
      xOut.setVal(xCol.getVal(n), n, j);
    if(dxdPsiPerGene != 0)
      (*dxdPsiPerGene)[j] = dx;
  }
}

double CTranscriptionModel::logLikFromX(const CMatrix& x) const
{
  const unsigned int nObs = x.getRows();
  double ll = 0.0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    for(unsigned int n = 0; n < nObs; n++)
    {
      const double y = Y.getVal(n, j);
      const double mu = x.getVal(n, j);
      double var = genes[j].sigma * genes[j].sigma;
      if(hasYvar)
        var = Yvar.getVal(n, j);
      if(!(var > 0.0))
        throw ndlexceptions::Error("CTranscriptionModel: non-positive observation variance");
      const double r = y - mu;
      ll += -0.5 * (ndlutil::LOGTWOPI + log(var) + r * r / var);
    }
  }
  return ll;
}

double CTranscriptionModel::logLik(const CMatrix& f) const
{
  assertIdentifiability();
  CMatrix x;
  solveObs(f, x, 0);
  return logLikFromX(x);
}

double CTranscriptionModel::logPriorPsi() const
{
  double lp = 0.0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    const GeneParam& g = genes[j];
    if(g.priorB) lp += g.priorB->logProb(g.B);
    if(g.priorS) lp += g.priorS->logProb(g.S);
    if(g.priorD) lp += g.priorD->logProb(g.D);
    if(g.priorA) lp += g.priorA->logProb(g.A);
    if(g.priorGamma) lp += g.priorGamma->logProb(g.gamma);
    if(g.priorSigma) lp += g.priorSigma->logProb(g.sigma);
  }
  return lp;
}

unsigned int CTranscriptionModel::getOptNumParams() const
{
  unsigned int n = 0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    const GeneParam& g = genes[j];
    if(!g.fixB) n++;
    if(!g.fixS) n++;
    if(!g.fixD) n++;
    if(!g.fixA) n++;
    if(g.hasGamma && !g.fixGamma) n++;
    if(!g.fixSigma && !hasYvar) n++;
  }
  return n;
}

void CTranscriptionModel::getOptParams(CMatrix& param) const
{
  param.resize(1, getOptNumParams());
  unsigned int c = 0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    const GeneParam& g = genes[j];
    const CTransform* tp = g.transPos.get();
    if(!g.fixB) param.setVal(tp->xtoa(g.B), c++);
    if(!g.fixS) param.setVal(tp->xtoa(g.S), c++);
    if(!g.fixD) param.setVal(tp->xtoa(g.D), c++);
    if(!g.fixA) param.setVal(g.A, c++);
    if(g.hasGamma && !g.fixGamma) param.setVal(tp->xtoa(g.gamma), c++);
    if(!g.fixSigma && !hasYvar) param.setVal(tp->xtoa(g.sigma), c++);
  }
}

void CTranscriptionModel::setOptParams(const CMatrix& param)
{
  DIMENSIONMATCH(param.getCols() == getOptNumParams());
  unsigned int c = 0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    GeneParam& g = genes[j];
    const CTransform* tp = g.transPos.get();
    if(!g.fixB) g.B = tp->atox(param.getVal(c++));
    if(!g.fixS) g.S = tp->atox(param.getVal(c++));
    if(!g.fixD) g.D = tp->atox(param.getVal(c++));
    if(!g.fixA) g.A = param.getVal(c++);
    if(g.hasGamma && !g.fixGamma)
    {
      g.gamma = tp->atox(param.getVal(c++));
      gCacheValid = false;
    }
    if(!g.fixSigma && !hasYvar) g.sigma = tp->atox(param.getVal(c++));
  }
}

double CTranscriptionModel::computeObjectiveVal() const
{
  assertIdentifiability();
  if(!latentValid)
    throw ndlexceptions::Error("CTranscriptionModel: setLatent before optimising ψ");
  // Refresh g-cache if gamma may have changed via setOptParams.
  if(!gCacheValid)
    rebuildGCache(latentF);
  CMatrix x;
  solveObs(latentF, x, 0);
  return -logLikFromX(x) - logPriorPsi();
}

double CTranscriptionModel::computeObjectiveGradParams(CMatrix& g) const
{
  assertIdentifiability();
  if(!latentValid)
    throw ndlexceptions::Error("CTranscriptionModel: setLatent before optimising ψ");
  if(!gCacheValid)
    rebuildGCache(latentF);

  vector<CMatrix> dxdPsi;
  CMatrix x;
  solveObs(latentF, x, &dxdPsi);

  const unsigned int nObs = (unsigned int)obsIdx.size();
  // ∂logL/∂x_{nj} = (y-x)/var
  CMatrix dLdx(nObs, nGenes);
  for(unsigned int j = 0; j < nGenes; j++)
  {
    for(unsigned int n = 0; n < nObs; n++)
    {
      double var = genes[j].sigma * genes[j].sigma;
      if(hasYvar)
        var = Yvar.getVal(n, j);
      dLdx.setVal((Y.getVal(n, j) - x.getVal(n, j)) / var, n, j);
    }
  }

  // Also need ∂x/∂γ through g(a): finite-difference on g-cache path for γ, or
  // re-solve with d g / dγ. Closed form: regenerate g with ∂g/∂γ and run
  // firstOrderResponse for the S*I part only (B=A=0, S=1) times S... simpler FD
  // on γ in constrained space then chain through transform — but for analytic
  // grads of B,S,D,A we have dxdPsi. For γ: one extra forward with dg.

  g.resize(1, getOptNumParams());
  g.zeros();
  unsigned int c = 0;
  for(unsigned int j = 0; j < nGenes; j++)
  {
    const GeneParam& gj = genes[j];
    const CTransform* tp = gj.transPos.get();
    const CMatrix& dx = dxdPsi[j];

    auto addPsiGrad = [&](int psiCol, double xVal, const CTransform* tr, CDist* prior) {
      double dL = 0.0;
      for(unsigned int n = 0; n < nObs; n++)
        dL += dLdx.getVal(n, j) * dx.getVal(n, (unsigned int)psiCol);
      double dPrior = 0.0;
      if(prior)
        dPrior = prior->getGradInput(xVal);
      // E = -L - logPrior; dE/dx = -dL/dx - dPrior/dx; dE/da = dE/dx * dx/da
      const double dEdx = -dL - dPrior;
      if(tr)
        g.setVal(dEdx * tr->gradfact(xVal), c);
      else
        g.setVal(dEdx, c);
      c++;
    };

    if(!gj.fixB) addPsiGrad(ndlode::PsiB, gj.B, tp, gj.priorB);
    if(!gj.fixS) addPsiGrad(ndlode::PsiS, gj.S, tp, gj.priorS);
    if(!gj.fixD) addPsiGrad(ndlode::PsiD, gj.D, tp, gj.priorD);
    if(!gj.fixA) addPsiGrad(ndlode::PsiA, gj.A, 0, gj.priorA);

    if(gj.hasGamma && !gj.fixGamma)
    {
      // ∂x/∂γ via ∂g/∂γ: build g_γ column and S * I(g_γ) with B=A=0.
      CMatrix gGamma(grid.getRows(), 1);
      for(unsigned int i = 0; i < grid.getRows(); i++)
      {
        const double fi = latentF.getVal(i);
        double a = (link == TranscriptionLink::Exp) ? exp(fi) : fi;
        gGamma.setVal(dResponseDgamma(responses[j], a, gj.gamma), i);
      }
      CMatrix xg;
      ndlode::firstOrderResponse(gGamma, h, 0.0, gj.S, gj.D, 0.0, obsIdx, xg, 0);
      double dL = 0.0;
      for(unsigned int n = 0; n < nObs; n++)
        dL += dLdx.getVal(n, j) * xg.getVal(n);
      double dPrior = gj.priorGamma ? gj.priorGamma->getGradInput(gj.gamma) : 0.0;
      g.setVal((-dL - dPrior) * tp->gradfact(gj.gamma), c++);
    }

    if(!gj.fixSigma && !hasYvar)
    {
      // ∂logL/∂σ = sum_n [ -1/σ + (y-x)²/σ³ ] = sum (-1/σ + r²/σ³)
      double dL = 0.0;
      const double sig = gj.sigma;
      for(unsigned int n = 0; n < nObs; n++)
      {
        const double r = Y.getVal(n, j) - x.getVal(n, j);
        dL += -1.0 / sig + (r * r) / (sig * sig * sig);
      }
      double dPrior = gj.priorSigma ? gj.priorSigma->getGradInput(sig) : 0.0;
      g.setVal((-dL - dPrior) * tp->gradfact(sig), c++);
    }
  }
  return computeObjectiveVal();
}

void CTranscriptionModel::sampledParams(vector<SampledParam>& params) const
{
  params.clear();
  for(unsigned int j = 0; j < nGenes; j++)
  {
    const GeneParam& gj = genes[j];
    auto push = [&](const string& name, double x, bool fixed, CDist* prior,
                    const CTransform* tr) {
      if(fixed) return;
      SampledParam sp;
      sp.name = "kinetics.gene_" + ndlstrutil::itoa((int)j) + "." + name;
      sp.transform = tr;
      sp.hasPrior = (prior != 0);
      sp.constrainedValue = x;
      params.push_back(sp);
    };
    const CTransform* tp = gj.transPos.get();
    push("basal", gj.B, gj.fixB, gj.priorB, tp);
    push("sensitivity", gj.S, gj.fixS, gj.priorS, tp);
    push("decay", gj.D, gj.fixD, gj.priorD, tp);
    push("init", gj.A, gj.fixA, gj.priorA, 0);
    if(gj.hasGamma)
      push("gamma", gj.gamma, gj.fixGamma, gj.priorGamma, tp);
    if(!hasYvar)
      push("sigma", gj.sigma, gj.fixSigma, gj.priorSigma, tp);
  }
}
