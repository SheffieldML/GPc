/* CIP-0044: see CInlaHyperparameters.h. */
#include "CInlaHyperparameters.h"
#include "COptimisable.h"
#include "ndlexceptions.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <string>

using namespace std;

namespace {

const double NEG_INF = -numeric_limits<double>::infinity();
const size_t MAX_GRID_POINTS = 50000;

// Restores the optimiser parameters of a model on scope exit, also during unwinding.
struct RestoreParams
{
  CGp& gp;
  CMatrix saved;
  explicit RestoreParams(CGp& g) : gp(g), saved(1, g.getOptNumParams())
  {
    gp.getOptParams(saved);
  }
  ~RestoreParams()
  {
    try { gp.setOptParams(saved); } catch(...) {}
  }
};

// The mode of log p(u | y) is the mode of the sampling target, which includes the transform
// Jacobian. CGp's own optimiser objective leaves the Jacobian out, so it would find a
// different point; this adapter lets the standard optimiser minimise the right objective.
class SamplingObjective : public COptimisable
{
 public:
  explicit SamplingObjective(CGp& g) : gp(g) {}
  unsigned int getOptNumParams() const { return gp.getOptNumParams(); }
  void getOptParams(CMatrix& p) const { gp.getOptParams(p); }
  void setOptParams(const CMatrix& p) { gp.setOptParams(p); }
  double computeObjectiveGradParams(CMatrix& g) const
  {
    g.zeros();
    return gp.computeSamplingObjectiveGrad(g);
  }
  double computeObjectiveVal() const { return gp.computeSamplingObjective(); }
 private:
  CGp& gp;
};

} // namespace

CInlaHyperparameters::CInlaHyperparameters(CGp& g, const Options& o)
  : gp(g), opts(o), fitted(false), dim(0), designUsed_(AUTO), ess_(0.0), dropped_(0)
{
}

void CInlaHyperparameters::refuseUnsupported() const
{
  if(!gp.isLaplaceInference())
    throw ndlexceptions::Error("CInlaHyperparameters needs a CGp with setLaplaceInference(true).");
  if(gp.getNoiseType() == "skew_exponential")
    throw ndlexceptions::Error(
        "CInlaHyperparameters does not support skew_exponential noise: its log density has a kink "
        "at f = y, and when a Laplace mode sits on a kink the objective is not smooth in the "
        "hyperparameters, so the Hessian by differencing is meaningless (CIP-0044 Phase 1).");
  if(!gp.getIncludeJacobian())
    throw ndlexceptions::Error(
        "CInlaHyperparameters needs setIncludeJacobian(true): without the transform Jacobian the "
        "density in the unconstrained space is not the posterior of the hyperparameters.");
}

void CInlaHyperparameters::setU(const vector<double>& u) const
{
  CMatrix a(1, dim);
  for(unsigned int i = 0; i < dim; i++)
    a.setVal(u[i], i);
  gp.setOptParams(a);
}

double CInlaHyperparameters::logPosterior(const vector<double>& u)
{
  DIMENSIONMATCH(u.size() == dim);
  try
  {
    setU(u);
    const double lp = -gp.computeSamplingObjective();
    return std::isfinite(lp) ? lp : NEG_INF;
  }
  catch(const std::exception&)
  {
    // The Laplace fit or the Gram factorisation failed at this point: it carries no weight.
    return NEG_INF;
  }
}

void CInlaHyperparameters::findMode(bool optimise)
{
  if(optimise)
  {
    SamplingObjective obj(gp);
    obj.setVerbosity(0);
    obj.scgOptimise();
  }
  CMatrix a(1, dim);
  gp.getOptParams(a);
  uStar_.assign(dim, 0.0);
  for(unsigned int i = 0; i < dim; i++)
    uStar_[i] = a.getVal(i);
  CMatrix g(1, dim);
  g.zeros();
  gp.computeSamplingObjectiveGrad(g);
  double gmax = 0.0;
  for(unsigned int i = 0; i < dim; i++)
    gmax = max(gmax, fabs(g.getVal(i)));
  if(gmax > 1e-2 && gp.getVerbosity() > 0)
    cerr << "CInlaHyperparameters: hyperparameters are not at a stationary point (max |gradient| = "
         << gmax << "); the Gaussian approximation to p(theta | y) may be poor." << endl;
  setU(uStar_);
}

void CInlaHyperparameters::buildHessian()
{
  // Hessian of -log p(u | y) by central differences of the sampling-target gradient.
  const double h = opts.hessianStep;
  H_.resize(dim, dim);
  H_.zeros();
  CMatrix gp_(1, dim), gm_(1, dim);
  for(unsigned int j = 0; j < dim; j++)
  {
    vector<double> up(uStar_), um(uStar_);
    up[j] += h;
    um[j] -= h;
    gp_.zeros();
    gm_.zeros();
    setU(up);
    gp.computeSamplingObjectiveGrad(gp_);
    setU(um);
    gp.computeSamplingObjectiveGrad(gm_);
    for(unsigned int i = 0; i < dim; i++)
      H_.setVal((gp_.getVal(i) - gm_.getVal(i)) / (2.0 * h), i, j);
  }
  setU(uStar_);
  for(unsigned int i = 0; i < dim; i++)
    for(unsigned int j = i + 1; j < dim; j++)
    {
      const double s = 0.5 * (H_.getVal(i, j) + H_.getVal(j, i));
      H_.setVal(s, i, j);
      H_.setVal(s, j, i);
    }

  // Eigendecomposition through LAPACK. CMatrix does not document the storage of the
  // eigenvectors it returns, so we find which index order gives H v = lambda v and refuse
  // to continue if neither does.
  CMatrix A(H_);
  A.setSymmetric(true);
  CMatrix evals(1, dim);
  A.syev(evals, "v", "u");
  double minEval = evals.getVal(0);
  for(unsigned int j = 1; j < dim; j++)
    minEval = min(minEval, evals.getVal(j));
  if(!(minEval > 0.0))
  {
    string msg = "Hessian of the negative log posterior at the mode is not positive definite "
                 "(smallest eigenvalue " + to_string(minEval) + "): the hyperparameters are not "
                 "identified or the optimiser did not reach a maximum.";
    throw ndlexceptions::MatrixError(msg);
  }
  for(int layout = 0; layout < 2; layout++)
  {
    vector<vector<double> > vecs(dim, vector<double>(dim));
    for(unsigned int j = 0; j < dim; j++)
      for(unsigned int i = 0; i < dim; i++)
        vecs[j][i] = (layout == 0) ? A.getVal(i, j) : A.getVal(j, i);
    double resid = 0.0;
    for(unsigned int j = 0; j < dim; j++)
      for(unsigned int i = 0; i < dim; i++)
      {
        double hv = 0.0;
        for(unsigned int k = 0; k < dim; k++)
          hv += H_.getVal(i, k) * vecs[j][k];
        resid = max(resid, fabs(hv - evals.getVal(j) * vecs[j][i]));
      }
    double scale = 1.0;
    for(unsigned int j = 0; j < dim; j++)
      scale = max(scale, fabs(evals.getVal(j)));
    if(resid < 1e-8 * scale)
    {
      axes_.assign(dim, vector<double>(dim));
      for(unsigned int j = 0; j < dim; j++)
        for(unsigned int i = 0; i < dim; i++)
          axes_[j][i] = vecs[j][i] / sqrt(evals.getVal(j));
      return;
    }
  }
  throw ndlexceptions::MatrixError("CInlaHyperparameters: eigenvectors of the Hessian do not satisfy H v = lambda v.");
}

vector<double> CInlaHyperparameters::zToU(const vector<double>& z) const
{
  vector<double> u(uStar_);
  for(unsigned int j = 0; j < dim; j++)
    if(z[j] != 0.0)
      for(unsigned int i = 0; i < dim; i++)
        u[i] += z[j] * axes_[j][i];
  return u;
}

vector<vector<double> > CInlaHyperparameters::gridDesign()
{
  // Explore a z-grid outward from the mode while the density stays within the cutoff.
  // Log densities are cached in gridLp_ so that evaluateDesign does not refit.
  const double step = opts.gridStep;
  map<vector<int>, double> seen;
  vector<vector<int> > frontier(1, vector<int>(dim, 0));
  double best = NEG_INF;
  while(!frontier.empty())
  {
    vector<int> idx = frontier.back();
    frontier.pop_back();
    if(seen.count(idx))
      continue;
    if(seen.size() >= MAX_GRID_POINTS)
      throw ndlexceptions::Error("CInlaHyperparameters: grid design exceeded the point limit; "
                                 "use fewer hyperparameters or a larger gridStep.");
    vector<double> z(dim);
    for(unsigned int i = 0; i < dim; i++)
      z[i] = idx[i] * step;
    const double lp = logPosterior(zToU(z));
    seen[idx] = lp;
    if(!std::isfinite(lp))
      continue;
    best = max(best, lp);
    if(lp > best - opts.gridCutoff)
      for(unsigned int i = 0; i < dim; i++)
        for(int s = -1; s <= 1; s += 2)
        {
          vector<int> nb(idx);
          nb[i] += s;
          if(!seen.count(nb))
            frontier.push_back(nb);
        }
  }
  vector<vector<double> > Z;
  gridLp_.clear();
  for(map<vector<int>, double>::const_iterator it = seen.begin(); it != seen.end(); ++it)
  {
    vector<double> z(dim);
    for(unsigned int i = 0; i < dim; i++)
      z[i] = it->first[i] * step;
    Z.push_back(z);
    gridLp_.push_back(it->second);
  }
  return Z;
}

vector<vector<double> > CInlaHyperparameters::ccdDesign() const
{
  // Centre, 2d star points, and 2^d corners (a fixed random subset of 32 for d > 5).
  const double radius = opts.ccdRadius > 0.0 ? opts.ccdRadius : 1.1 * sqrt((double)dim);
  vector<vector<double> > Z(1, vector<double>(dim, 0.0));
  for(unsigned int i = 0; i < dim; i++)
    for(int s = -1; s <= 1; s += 2)
    {
      vector<double> z(dim, 0.0);
      z[i] = s * radius;
      Z.push_back(z);
    }
  if(dim <= 5)
  {
    for(unsigned int c = 0; c < (1u << dim); c++)
    {
      vector<double> z(dim);
      for(unsigned int i = 0; i < dim; i++)
        z[i] = (c >> i & 1u) ? 1.0 : -1.0;
      Z.push_back(z);
    }
  }
  else
  {
    mt19937 rng(0);
    for(unsigned int c = 0; c < 32; c++)
    {
      vector<double> z(dim);
      for(unsigned int i = 0; i < dim; i++)
        z[i] = (rng() & 1u) ? 1.0 : -1.0;
      Z.push_back(z);
    }
  }
  return Z;
}

void CInlaHyperparameters::computeSkewScales()
{
  // One-sided scales per standardised axis from the log-density drop at +-skewProbe. A Gaussian
  // with scale sigma loses t^2 / (2 sigma^2) nats at distance t, so sigma = t / sqrt(2 drop).
  // Scales are clipped to [0.25, 4] and fall back to 1 where the density does not drop.
  const double t = opts.skewProbe;
  const double centre = logPosterior(uStar_);
  skewPlus_.assign(dim, 1.0);
  skewMinus_.assign(dim, 1.0);
  for(int side = 0; side < 2; side++)
  {
    const double sign = side == 0 ? 1.0 : -1.0;
    for(unsigned int j = 0; j < dim; j++)
    {
      vector<double> z(dim, 0.0);
      z[j] = sign * t;
      const double drop = centre - logPosterior(zToU(z));
      double sc = 1.0;
      if(std::isfinite(drop) && drop > 1e-8)
        sc = min(4.0, max(0.25, t / sqrt(2.0 * drop)));
      else if(!std::isfinite(drop))
        sc = 0.25; // the density vanishes there: stay close to the mode
      (side == 0 ? skewPlus_ : skewMinus_)[j] = sc;
    }
  }
  setU(uStar_);
}

vector<vector<double> > CInlaHyperparameters::importanceDesign(vector<double>& logQ)
{
  // Antithetic multivariate-t draws in z, optionally skewed per axis. Draws are z = z0 * s with
  // z0 multivariate-t and s the plus or minus scale of each coordinate's sign, so
  // log q(z) = log t(z0) - sum log s. Constants are dropped: only differences matter.
  mt19937_64 rng(opts.seed);
  normal_distribution<double> normal(0.0, 1.0);
  chi_squared_distribution<double> chi(opts.proposalDof);
  const unsigned int half = (opts.nSamples + 1) / 2;
  const double dof = opts.proposalDof, scale = opts.proposalScale;
  vector<vector<double> > base(half, vector<double>(dim));
  for(unsigned int k = 0; k < half; k++)
  {
    const double c = chi(rng);
    for(unsigned int i = 0; i < dim; i++)
      base[k][i] = scale * normal(rng) / sqrt(c / dof);
  }
  vector<vector<double> > Z0(base);
  for(unsigned int k = 0; k < half; k++)
  {
    vector<double> neg(base[k]);
    for(unsigned int i = 0; i < dim; i++)
      neg[i] = -neg[i];
    Z0.push_back(neg);
  }
  if(opts.skew)
    computeSkewScales();
  else
  {
    skewPlus_.clear();
    skewMinus_.clear();
  }
  vector<vector<double> > Z(Z0);
  logQ.assign(Z0.size(), 0.0);
  for(size_t k = 0; k < Z0.size(); k++)
  {
    double sq = 0.0;
    for(unsigned int i = 0; i < dim; i++)
      sq += (Z0[k][i] / scale) * (Z0[k][i] / scale);
    double lq = -0.5 * (dof + dim) * log1p(sq / dof);
    if(opts.skew)
      for(unsigned int i = 0; i < dim; i++)
      {
        const double sc = Z0[k][i] >= 0.0 ? skewPlus_[i] : skewMinus_[i];
        Z[k][i] = Z0[k][i] * sc;
        lq -= log(sc);
      }
    logQ[k] = lq;
  }
  return Z;
}

void CInlaHyperparameters::evaluateDesign(const vector<vector<double> >& Z, const vector<double>* lpIn,
                                          const vector<double>* logQ)
{
  Z_.clear();
  U_.clear();
  logPost_.clear();
  dropped_ = 0;
  vector<vector<double> > Zk, Uk;
  vector<double> lp, lq;
  for(size_t k = 0; k < Z.size(); k++)
  {
    const vector<double> u = zToU(Z[k]);
    const double v = lpIn ? (*lpIn)[k] : logPosterior(u);
    if(!std::isfinite(v))
    {
      dropped_++;
      continue;
    }
    Zk.push_back(Z[k]);
    Uk.push_back(u);
    lp.push_back(v);
    if(logQ)
      lq.push_back((*logQ)[k]);
  }
  if(lp.empty())
    throw ndlexceptions::Error("CInlaHyperparameters: the Laplace fit failed at every design point.");
  // Log weight: the posterior density, divided by the proposal density for importance draws.
  vector<double> lw(lp);
  if(logQ)
    for(size_t k = 0; k < lw.size(); k++)
      lw[k] -= lq[k];
  const double top = *max_element(lw.begin(), lw.end());
  const double topLp = *max_element(lp.begin(), lp.end());
  vector<double> keepW;
  for(size_t k = 0; k < lp.size(); k++)
  {
    if(designUsed_ == GRID && !(lp[k] > topLp - opts.gridCutoff))
      continue;
    Z_.push_back(Zk[k]);
    U_.push_back(Uk[k]);
    logPost_.push_back(lp[k]);
    keepW.push_back(exp(lw[k] - top));
  }
  weights_ = keepW;
  double sum = 0.0;
  for(size_t k = 0; k < weights_.size(); k++)
    sum += weights_[k];
  double sq = 0.0;
  for(size_t k = 0; k < weights_.size(); k++)
  {
    weights_[k] /= sum;
    sq += weights_[k] * weights_[k];
  }
  ess_ = 1.0 / sq;
}

void CInlaHyperparameters::fit(bool optimise)
{
  fitted = false;
  refuseUnsupported();
  gp.assertProper();
  dim = gp.getOptNumParams();
  RestoreParams guard(gp); // on failure the model returns to where the caller left it
  if(dim == 0)
  {
    // Nothing to integrate over: the design is the single point at the mode.
    uStar_.clear();
    H_.resize(0, 0);
    axes_.clear();
    designUsed_ = GRID;
    vector<vector<double> > Z(1, vector<double>());
    evaluateDesign(Z, 0, 0);
    fitted = true;
    return;
  }
  findMode(optimise);
  buildHessian();
  designUsed_ = opts.design;
  if(designUsed_ == AUTO)
    designUsed_ = dim <= opts.autoGridMaxDim ? GRID : IMPORTANCE;
  if(designUsed_ == GRID)
  {
    const vector<vector<double> > Z = gridDesign();
    evaluateDesign(Z, &gridLp_, 0);
  }
  else if(designUsed_ == IMPORTANCE)
  {
    vector<double> logQ;
    const vector<vector<double> > Z = importanceDesign(logQ);
    evaluateDesign(Z, 0, &logQ);
    if(ess_ < 20.0 && gp.getVerbosity() > 0)
      cerr << "CInlaHyperparameters: importance design has an effective sample size of only " << ess_
           << " from " << weights_.size() << " points; increase nSamples or proposalScale." << endl;
  }
  else
    evaluateDesign(ccdDesign(), 0, 0);
  // Leave the model at the mode (the guard would restore the caller's point instead).
  fitted = true;
  guard.saved.zeros();
  for(unsigned int i = 0; i < dim; i++)
    guard.saved.setVal(uStar_[i], i);
}

void CInlaHyperparameters::predictLatent(CMatrix& mu, CMatrix& varDiag, const CMatrix& Xnew) const
{
  if(!fitted)
    throw ndlexceptions::Error("CInlaHyperparameters: call fit() before predicting.");
  RestoreParams guard(gp);
  CMatrix sumMu, sumSq;
  CMatrix m, v;
  for(size_t k = 0; k < weights_.size(); k++)
  {
    setU(U_[k]);
    gp.laplaceLatentMeanVar(m, v, Xnew);
    if(k == 0)
    {
      sumMu.resize(m.getRows(), m.getCols());
      sumSq.resize(m.getRows(), m.getCols());
      sumMu.zeros();
      sumSq.zeros();
    }
    for(unsigned int i = 0; i < m.getRows(); i++)
      for(unsigned int j = 0; j < m.getCols(); j++)
      {
        const double mv = m.getVal(i, j);
        sumMu.setVal(sumMu.getVal(i, j) + weights_[k] * mv, i, j);
        sumSq.setVal(sumSq.getVal(i, j) + weights_[k] * (v.getVal(i, j) + mv * mv), i, j);
      }
  }
  mu.resize(sumMu.getRows(), sumMu.getCols());
  varDiag.resize(sumMu.getRows(), sumMu.getCols());
  for(unsigned int i = 0; i < mu.getRows(); i++)
    for(unsigned int j = 0; j < mu.getCols(); j++)
    {
      const double mean = sumMu.getVal(i, j);
      mu.setVal(mean, i, j);
      varDiag.setVal(sumSq.getVal(i, j) - mean * mean, i, j);
    }
}
