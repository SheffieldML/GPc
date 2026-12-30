#include "CSvgpStart.h"
#include "CGp.h"
#include "CNoise.h"
#include "ndlexceptions.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <random>

using namespace std;

namespace {

struct Leaf {
  const CKern* kern;
  unsigned int offset;  // of its parameters in the whole kernel
};

Leaf findLeaf(const CKern& kern)
{
  Leaf leaf = {0, 0};
  unsigned int offset = 0, found = 0;
  const CCmpndKern* cmpnd = dynamic_cast<const CCmpndKern*>(&kern);
  const unsigned int n = cmpnd ? cmpnd->getNumKerns() : 1;
  for(unsigned int i = 0; i < n; i++)
  {
    const CKern* k = cmpnd ? cmpnd->getComponent(i) : &kern;
    const string type = k->getType();
    if(type == "rbf" || type == "rbfard" || type == "matern32")
    {
      leaf.kern = k;
      leaf.offset = offset;
      found++;
    }
    else if(type != "bias")
      throw ndlexceptions::Error("CSvgpStart: kernel component '" + type
                                 + "' is not supported (use rbf, rbfard or matern32, with an optional bias)");
    offset += k->getNumParams();
  }
  if(found != 1)
    throw ndlexceptions::Error("CSvgpStart: the kernel needs exactly one rbf, rbfard or matern32 component");
  return leaf;
}

vector<unsigned int> randomRows(unsigned int n, unsigned int m, uint64_t seed)
{
  vector<unsigned int> idx(n);
  iota(idx.begin(), idx.end(), 0u);
  if(m >= n)
    return idx;
  mt19937_64 rng(seed);
  for(unsigned int i = 0; i < m; i++)
    swap(idx[i], idx[i + rng() % (n - i)]);
  idx.resize(m);
  return idx;
}

CMatrix takeRows(const CMatrix& A, const vector<unsigned int>& rows)
{
  CMatrix B(rows.size(), A.getCols());
  for(unsigned int j = 0; j < A.getCols(); j++)
    for(unsigned int i = 0; i < rows.size(); i++)
      B.setVal(A.getVal(rows[i], j), i, j);
  return B;
}

}  // namespace

CVariogramFit fitVariogram(const CMatrix& X, const CMatrix& Y, uint64_t seed,
                           unsigned int numPairs, unsigned int numBins)
{
  const unsigned int N = X.getRows(), q = X.getCols(), d = Y.getCols();
  if(Y.getRows() != N)
    throw ndlexceptions::Error("fitVariogram: X and Y must have the same number of rows");
  if(N < 10 || numPairs < 100 || numBins < 5)
    throw ndlexceptions::Error("fitVariogram: needs at least 10 rows, 100 pairs and 5 bins");

  mt19937_64 rng(seed);
  vector<pair<double, double> > hg;
  hg.reserve(numPairs);
  for(unsigned int p = 0; p < numPairs; p++)
  {
    const unsigned int i = rng() % N, j = rng() % N;
    if(i == j)
      continue;
    double h2 = 0.0, g = 0.0;
    for(unsigned int k = 0; k < q; k++)
      h2 += (X.getVal(i, k) - X.getVal(j, k)) * (X.getVal(i, k) - X.getVal(j, k));
    for(unsigned int k = 0; k < d; k++)
      g += (Y.getVal(i, k) - Y.getVal(j, k)) * (Y.getVal(i, k) - Y.getVal(j, k));
    hg.push_back(make_pair(sqrt(h2), 0.5 * g / d));
  }
  sort(hg.begin(), hg.end());

  // Equal-count bins over the nearest 80% of pairs, where the curve has its shape.
  // The first bin is split again: the noise and short lengthscales are decided there.
  vector<double> H, G, W;
  const size_t used = hg.size() * 8 / 10, per = max<size_t>(used / numBins, 1);
  const size_t fine = max<size_t>(per / 8, min<size_t>(per, 30));
  for(size_t s = 0; s < used;)
  {
    const size_t e = min(used, s + (s < per ? fine : per));
    double h = 0.0, g = 0.0;
    for(size_t i = s; i < e; i++)
    {
      h += hg[i].first;
      g += hg[i].second;
    }
    H.push_back(h / (e - s));
    G.push_back(g / (e - s));
    W.push_back((double)(e - s));
    s = e;
  }
  const double total = accumulate(G.begin(), G.end(), 0.0) / G.size();
  if(!(total > 0.0) || !isfinite(total) || !(H.back() > 0.0))
    throw ndlexceptions::Error("fitVariogram: X or Y is constant or not finite");

  // For a fixed lengthscale this is weighted linear least squares in (noise,
  // variance), both at least floorV. The spread of g is proportional to its mean,
  // so residuals are relative to the fitted curve, reweighted a few times.
  const double floorV = 1e-6 * total;
  double hmin = H.back();
  for(size_t b = 0; b < H.size(); b++)
    if(H[b] > 0.0)
    {
      hmin = H[b];
      break;
    }
  CVariogramFit bestFit = {0.0, 0.0, 0.0};
  auto cost = [&](double logl, CVariogramFit& f)
  {
    const double l = exp(logl);
    f.lengthscale = l;
    f.noise = f.variance = 0.5 * total;
    vector<double> m(G);
    for(size_t b = 0; b < G.size(); b++)
      m[b] = max(G[b], floorV);
    double c = 0.0;
    for(int pass = 0; pass < 6; pass++)
    {
      double s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0;
      for(size_t b = 0; b < G.size(); b++)
      {
        const double u = -expm1(-0.5 * H[b] * H[b] / (l * l)), w = W[b] / (m[b] * m[b]);
        s0 += w; s1 += w * u; s2 += w * u * u;
        t0 += w * G[b]; t1 += w * u * G[b];
      }
      const double det = s0 * s2 - s1 * s1;
      double v = det > 1e-12 * s0 * s2 ? (s0 * t1 - s1 * t0) / det : floorV;
      double n = (t0 - s1 * v) / s0;
      if(n < floorV)
      {
        n = floorV;
        v = s2 > 0.0 ? (t1 - n * s1) / s2 : floorV;
      }
      if(v < floorV)
      {
        v = floorV;
        n = max((t0 - s1 * v) / s0, floorV);
      }
      f.noise = n;
      f.variance = v;
      c = 0.0;
      for(size_t b = 0; b < G.size(); b++)
      {
        m[b] = n - v * expm1(-0.5 * H[b] * H[b] / (l * l));
        const double r = (G[b] - m[b]) / m[b];
        c += W[b] * r * r;
      }
    }
    return c;
  };
  const double lo = log(0.5 * hmin), hi = log(2.0 * H.back());
  const int grid = 60;
  double best = INFINITY, at = lo;
  for(int i = 0; i <= grid; i++)
  {
    const double x = lo + (hi - lo) * i / grid;
    CVariogramFit f;
    const double c = cost(x, f);
    if(c < best)
    {
      best = c;
      at = x;
      bestFit = f;
    }
  }
  double a = at - (hi - lo) / grid, b = at + (hi - lo) / grid;
  for(int i = 0; i < 30; i++)
  {
    const double x1 = b - 0.6180339887 * (b - a), x2 = a + 0.6180339887 * (b - a);
    CVariogramFit f1, f2;
    const double c1 = cost(x1, f1), c2 = cost(x2, f2);
    if(c1 < best) { best = c1; bestFit = f1; }
    if(c2 < best) { best = c2; bestFit = f2; }
    if(c1 < c2) b = x2; else a = x1;
  }
  return bestFit;
}

double kernLengthscale(const CKern& kern)
{
  const CKern* k = findLeaf(kern).kern;
  if(k->getType() == "matern32")
    return k->getParam(0);
  double scale = 1.0;
  if(k->getType() == "rbfard")
  {
    scale = 0.0;
    for(unsigned int i = 2; i < k->getNumParams(); i++)
      scale = max(scale, k->getParam(i));
  }
  return 1.0 / sqrt(k->getParam(0) * scale);
}

void setKernStart(CKern& kern, double variance, double lengthscale)
{
  if(!(variance > 0.0) || !(lengthscale > 0.0))
    throw ndlexceptions::Error("setKernStart: variance and lengthscale must be positive");
  const Leaf leaf = findLeaf(kern);
  const string type = leaf.kern->getType();
  const unsigned int n = leaf.kern->getNumParams();
  // rbfard scales are constrained to (0, 1), so start in the middle.
  const double scale = type == "rbfard" ? 0.5 : 1.0;
  kern.setParam(type == "matern32" ? lengthscale : 1.0 / (lengthscale * lengthscale * scale),
                leaf.offset);
  kern.setParam(variance, leaf.offset + 1);
  for(unsigned int i = 2; i < n; i++)
    kern.setParam(scale, leaf.offset + i);
}

double fitSubset(CKern& kern, double& noise, const CMatrix& X, const CMatrix& Y,
                 unsigned int subsetSize, uint64_t seed, unsigned int iters)
{
  if(X.getRows() != Y.getRows())
    throw ndlexceptions::Error("fitSubset: X and Y must have the same number of rows");
  if(subsetSize < 2 || !(noise > 0.0))
    throw ndlexceptions::Error("fitSubset: needs at least 2 rows and positive noise");
  const vector<unsigned int> rows = randomRows(X.getRows(), subsetSize, seed);
  CMatrix Xs = takeRows(X, rows), Ys = takeRows(Y, rows);
  CGaussianNoise lik(&Ys);
  for(unsigned int j = 0; j < Ys.getCols(); j++)
    lik.setBiasVal(0.0, j);
  lik.setVariance(noise);
  CGp gp(&kern, &lik, &Xs, CGp::FTC, 0, 0);
  for(unsigned int j = 0; j < Ys.getCols(); j++)
  {
    gp.setBiasVal(0.0, j);
    gp.setScaleVal(1.0, j);
  }
  gp.invalidateCache();
  gp.setVerbosity(0);
  gp.setDefaultOptimiser(CGp::BFGS);
  gp.optimise(iters);
  noise = lik.getVariance();
  return gp.logLikelihood();
}

double startSvgpKern(CKern& kern, const CMatrix& X, const CMatrix& Y,
                     unsigned int subsetSize, uint64_t seed, bool severalStarts)
{
  const CVariogramFit f = fitVariogram(X, Y, seed);
  setKernStart(kern, f.variance, f.lengthscale);
  if(subsetSize == 0)
    return f.noise;
  const double factors[3] = {1.0, 1.0 / 3.0, 3.0};
  unique_ptr<CKern> start(kern.clone());
  double bestL = -INFINITY, bestNoise = f.noise;
  for(int s = 0; s < (severalStarts ? 3 : 1); s++)
  {
    unique_ptr<CKern> k(start->clone());
    setKernStart(*k, f.variance, f.lengthscale * factors[s]);
    double noise = f.noise;
    double L = -INFINITY;
    try
    {
      L = fitSubset(*k, noise, X, Y, subsetSize, seed);
    }
    catch(ndlexceptions::MatrixError&)
    {
      continue;  // numerical failure from this start; keep the best of the others
    }
    if(L > bestL)
    {
      bestL = L;
      bestNoise = noise;
      for(unsigned int i = 0; i < kern.getNumParams(); i++)
        kern.setParam(k->getParam(i), i);
    }
  }
  return bestNoise;  // the variogram values if every fit failed
}

vector<unsigned int> selectInducing(const CKern& kern, const CMatrix& candidates,
                                    unsigned int maxInducing, double tol,
                                    uint64_t seed, unsigned int maxCandidates)
{
  if(maxInducing < 1 || candidates.getRows() < 1)
    throw ndlexceptions::Error("selectInducing: needs at least one candidate and one inducing point");
  if(!(tol >= 0.0))
    throw ndlexceptions::Error("selectInducing: tol must not be negative");
  const vector<unsigned int> rows = randomRows(candidates.getRows(), maxCandidates, seed);
  const CMatrix C = takeRows(candidates, rows);
  CMatrix K(C.getRows(), C.getRows());
  kern.compute(K, C);
  K.setSymmetric(true);
  CMatrix R;
  double discarded = 0.0;
  vector<unsigned int> pivots;
  const unsigned int rank = K.pivotedChol(R, discarded, pivots, tol);
  vector<unsigned int> chosen;
  for(unsigned int i = 0; i < min(rank, maxInducing); i++)
    chosen.push_back(rows[pivots[i]]);
  if(chosen.empty())
    throw ndlexceptions::Error("selectInducing: the kernel matrix is zero");
  return chosen;
}
