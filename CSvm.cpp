/* CIP-0071: support vector machine.

   Sequential minimal optimisation with second-order working set selection (Fan, Chen &
   Lin, JMLR 6, 2005), a row cache, shrinking and gradient reconstruction (Chang & Lin,
   LIBSVM, 2011). The structure and several details follow LIBSVM's implementation: see
   NOTICE for its licence. */
#include "CSvm.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <list>
#include <sstream>
#include <utility>
#include "ndlexceptions.h"

using namespace std;

namespace {

const double INF = numeric_limits<double>::infinity();
const double MIN_CURVATURE = 1e-12; // for pairs along which the objective is flat

typedef vector<pair<unsigned int, unsigned int> > Swaps;

// Reductions in four independent lanes, which compilers can vectorise without being
// allowed to reorder floating-point arithmetic in general.
template <class F>
inline double laneMax(unsigned int n, F f)
{
  double m0 = -INF, m1 = -INF, m2 = -INF, m3 = -INF;
  unsigned int t = 0;
  for(; t + 4 <= n; t += 4)
  {
    const double v0 = f(t), v1 = f(t + 1), v2 = f(t + 2), v3 = f(t + 3);
    m0 = v0 > m0 ? v0 : m0;
    m1 = v1 > m1 ? v1 : m1;
    m2 = v2 > m2 ? v2 : m2;
    m3 = v3 > m3 ? v3 : m3;
  }
  for(; t < n; t++)
  {
    const double v = f(t);
    m0 = v > m0 ? v : m0;
  }
  return max(max(m0, m1), max(m2, m3));
}

// Least-recently-used cache of kernel rows in single precision. A row may hold only its
// leading entries.
class RowCache
{
 public:
  RowCache(unsigned int n, double bytes)
    : rows(n), room(max((long long)(min(bytes, 1e18)/sizeof(float)), 2LL*n)) {}

  // Row i with space for len entries; the first `have` of them are valid.
  // The two most recently requested rows are never evicted.
  float* get(unsigned int i, unsigned int len, unsigned int& have)
  {
    Row& r = rows[i];
    if(r.cached)
      order.erase(r.place);
    r.cached = false;
    have = r.len;
    if(len > r.capacity)
    {
      const long long more = (long long)len - r.capacity;
      unique_ptr<float[]> space;
      while(room < more)
      {
        Row& old = rows[order.front()];
        order.pop_front();
        room += old.capacity;
        // Reuse a buffer of the right size rather than return it to the system.
        if(old.capacity == len)
          space = move(old.v);
        old.v.reset();
        old.len = old.capacity = 0;
        old.cached = false;
      }
      if(!space)
        space.reset(new float[len]);
      copy(r.v.get(), r.v.get() + r.len, space.get());
      r.v = move(space);
      r.capacity = len;
      room -= more;
    }
    r.len = max(r.len, len);
    r.place = order.insert(order.end(), i);
    r.cached = true;
    return r.v.get();
  }

  // Apply a round of swaps (i < j; i ascending, j descending) in one pass over each row.
  void swapPoints(const Swaps& swaps)
  {
    for(size_t s = 0; s < swaps.size(); s++)
      swap(rows[swaps[s].first], rows[swaps[s].second]);
    for(size_t s = 0; s < swaps.size(); s++)
    {
      renumber(swaps[s].first);
      renumber(swaps[s].second);
    }
    for(list<unsigned int>::iterator it = order.begin(); it != order.end(); ++it)
    {
      Row& r = rows[*it];
      float* v = r.v.get();
      for(size_t s = 0; s < swaps.size(); s++)
      {
        const unsigned int i = swaps[s].first, j = swaps[s].second;
        if(j < r.len)
          swap(v[i], v[j]);
        else
        {
          // The value that belongs at i was never computed: keep what comes before it.
          r.len = min(r.len, i);
          break;
        }
      }
    }
  }

 private:
  struct Row
  {
    unique_ptr<float[]> v;
    unsigned int len = 0, capacity = 0;
    bool cached = false;
    list<unsigned int>::iterator place;
  };
  void renumber(unsigned int i)
  {
    if(rows[i].cached)
      *rows[i].place = i;
  }
  vector<Row> rows;
  list<unsigned int> order; // least recently used first
  long long room;           // free entries
};

// Minimises 0.5 a'Qa - sum(a) subject to 0 <= a <= C and y'a = 0, Q_ij = y_i y_j K_ij.
class Solver
{
 public:
  Solver(const CKern& kern_, const CMatrix& X_, const CMatrix& y_, double C_,
         const CSvmOptions& options)
    : kern(kern_), X(X_), norms(X_.getRows(), 1), n(X_.getRows()), active(n), C(C_),
      tol(options.tol),
      // Shrinking moves points, which a kernel that looks up row numbers cannot follow.
      shrinking(options.shrinking && !kern_.usesRowNumbers()), restored(false),
      cache(n, options.cacheMb*1048576.0), y(n), a(n, 0.0), G(n, -1.0), boundG(n, 0.0),
      diag(n), up(n), low(n), gain(n), krow(n), index(n), iterations(0)
  {
    X.rowNormsSquared(norms);
    for(unsigned int t = 0; t < n; t++)
    {
      y[t] = y_.getVal(t, 0);
      index[t] = t;
      diag[t] = kern.diagComputeElement(X, t);
      if(!isfinite(diag[t]))
        throw ndlexceptions::Error("CSvm: the kernel is not finite on the training data.");
      updateMasks(t);
    }
  }

  // Returns false at the iteration limit.
  bool solve()
  {
    const double limit = max(1e7, 100.0*n);
    const unsigned int period = min(n, 1000u);
    unsigned int countdown = period + 1, i = 0, j = 0;
    bool done = false;
    while(!done && iterations < limit)
    {
      if(--countdown == 0)
      {
        countdown = period;
        if(shrinking)
          shrink();
      }
      if(!selectPair(i, j))
      {
        if(active == n)
          done = true;
        else
        {
          // Optimal for the active points: check the rest before stopping.
          restoreAll();
          done = !selectPair(i, j);
          countdown = 1;
        }
      }
      if(!done)
      {
        iterations++;
        step(i, j);
      }
    }
    restoreAll();
    return done;
  }

  // In the original order of the points.
  void getAlpha(vector<double>& alpha) const
  {
    alpha.resize(n);
    for(unsigned int t = 0; t < n; t++)
      alpha[index[t]] = a[t];
  }
  double getObjective() const
  {
    double v = 0.0;
    for(unsigned int t = 0; t < n; t++)
      v += a[t]*(G[t] - 1.0);
    return 0.5*v;
  }
  // Free points lie on the margin; without any, take the middle of the allowed interval.
  double getBias() const
  {
    double sum = 0.0, hi = INF, lo = -INF;
    unsigned int numFree = 0;
    for(unsigned int t = 0; t < n; t++)
    {
      const double v = -y[t]*G[t];
      if(isFree(t))
      {
        numFree++;
        sum += v;
      }
      else if(up[t] == 0.0)
        lo = max(lo, v);
      else
        hi = min(hi, v);
    }
    return numFree > 0 ? sum/numFree : 0.5*(hi + lo);
  }
  double getIterations() const { return iterations; }

 private:
  bool atUpper(unsigned int t) const { return a[t] >= C; }
  bool atLower(unsigned int t) const { return a[t] <= 0.0; }
  bool isFree(unsigned int t) const { return !atUpper(t) && !atLower(t); }
  // up/low are 0 where y_t a_t may still increase/decrease and -inf elsewhere, so that
  // the searches over points need no branches.
  void updateMasks(unsigned int t)
  {
    const bool canRise = y[t] > 0 ? !atUpper(t) : !atLower(t);
    const bool canFall = y[t] > 0 ? !atLower(t) : !atUpper(t);
    up[t] = canRise ? 0.0 : -INF;
    low[t] = canFall ? 0.0 : -INF;
  }

  // The first len entries of row i of Q.
  const float* row(unsigned int i, unsigned int len)
  {
    unsigned int have;
    float* q = cache.get(i, len, have);
    if(have < len)
    {
      kern.computeRow(krow.data(), X, norms, i, have, len);
      const double yi = y[i];
      const double* k = krow.data();
      const double* yy = y.data();
      for(unsigned int j = have; j < len; j++)
        q[j] = (float)(yi*yy[j]*k[j]);
    }
    return q;
  }

  // The most violating point i, and the j that promises the largest decrease with it.
  // Returns false when the largest violation is within tolerance.
  bool selectPair(unsigned int& iOut, unsigned int& jOut)
  {
    const double *g = G.data(), *yy = y.data(), *u = up.data(), *l = low.data(), *d = diag.data();
    const double top = laneMax(active, [=](unsigned int t) { return u[t] - yy[t]*g[t]; });
    const double bottom = laneMax(active, [=](unsigned int t) { return l[t] + yy[t]*g[t]; });
    if(!(top + bottom >= tol))
      return false;
    unsigned int i = active;
    while(i-- > 0)
      if(u[i] - yy[i]*g[i] == top)
        break;
    const float* Qi = row(i, active);
    const double yi2 = 2.0*yy[i], di = diag[i];
    double* e = gain.data();
    const double best = laneMax(active, [=](unsigned int t) {
      double v = top + (l[t] + yy[t]*g[t]);
      v = v > 0.0 ? v : 0.0;
      double curvature = di + d[t] - yi2*yy[t]*Qi[t];
      curvature = curvature > 0.0 ? curvature : MIN_CURVATURE;
      return e[t] = v*v/curvature;
    });
    unsigned int j = active;
    while(j-- > 0)
      if(e[j] == best)
        break;
    iOut = i;
    jOut = j;
    return true;
  }

  // Minimise over the pair: y_i a_i rises and y_j a_j falls by the same amount.
  void step(unsigned int i, unsigned int j)
  {
    const float* Qi = row(i, active);
    const float* Qj = row(j, active);
    const double ai = a[i], aj = a[j];
    const bool upperI = atUpper(i), upperJ = atUpper(j);
    double curvature = diag[i] + diag[j] - 2.0*y[i]*y[j]*Qi[j];
    if(!(curvature > 0.0))
      curvature = MIN_CURVATURE;
    const double move = (y[j]*G[j] - y[i]*G[i])/curvature;
    const double roomI = y[i] > 0 ? C - ai : ai;
    const double roomJ = y[j] > 0 ? aj : C - aj;
    const double d = min(move, min(roomI, roomJ));
    // Land exactly on a bound, so that the tests above can use equality.
    a[i] = d == roomI ? (y[i] > 0 ? C : 0.0) : ai + y[i]*d;
    a[j] = d == roomJ ? (y[j] > 0 ? 0.0 : C) : aj - y[j]*d;
    updateMasks(i);
    updateMasks(j);
    const double di = a[i] - ai, dj = a[j] - aj;
    double* g = G.data();
    for(unsigned int t = 0; t < active; t++)
      g[t] += Qi[t]*di + Qj[t]*dj;
    if(upperI != atUpper(i))
      updateBoundG(i);
    if(upperJ != atUpper(j))
      updateBoundG(j);
  }
  // boundG is the part of the gradient due to points at C, kept for every point.
  void updateBoundG(unsigned int i)
  {
    const float* Qi = row(i, n);
    const double c = atUpper(i) ? C : -C;
    double* b = boundG.data();
    for(unsigned int t = 0; t < n; t++)
      b[t] += c*Qi[t];
  }

  // Bring back every point, with its gradient.
  void restoreAll()
  {
    if(active == n)
      return;
    vector<unsigned int> freeSet;
    for(unsigned int t = 0; t < active; t++)
      if(isFree(t))
        freeSet.push_back(t);
    for(unsigned int t = active; t < n; t++)
      G[t] = boundG[t] - 1.0;
    // Use the rows of whichever set needs fewer new kernel entries.
    if((double)freeSet.size()*n > 2.0*active*(double)(n - active))
      for(unsigned int t = active; t < n; t++)
      {
        const float* Qt = row(t, active);
        for(size_t s = 0; s < freeSet.size(); s++)
          G[t] += a[freeSet[s]]*Qt[freeSet[s]];
      }
    else
      for(size_t s = 0; s < freeSet.size(); s++)
      {
        const float* Qs = row(freeSet[s], n);
        const double as = a[freeSet[s]];
        for(unsigned int t = active; t < n; t++)
          G[t] += as*Qs[t];
      }
    active = n;
  }

  void shrink()
  {
    const double *g = G.data(), *yy = y.data(), *u = up.data(), *l = low.data();
    const double top = laneMax(active, [=](unsigned int t) { return u[t] - yy[t]*g[t]; });
    const double bottom = laneMax(active, [=](unsigned int t) { return l[t] + yy[t]*g[t]; });
    if(!restored && top + bottom <= 10.0*tol)
    {
      // Close to the solution: start again from every point, once.
      restored = true;
      restoreAll();
    }
    // A point is settled if it is at a bound and not among the violating pairs.
    vector<char> settled(active);
    for(unsigned int t = 0; t < active; t++)
    {
      const double v = -y[t]*G[t];
      settled[t] = (up[t] != 0.0 && v > top) || (low[t] != 0.0 && -v > bottom);
    }
    Swaps swaps;
    unsigned int i = 0, end = active;
    while(true)
    {
      while(i < end && !settled[i])
        i++;
      while(end > i && settled[end - 1])
        end--;
      if(i >= end)
        break;
      swaps.push_back(make_pair(i++, --end));
    }
    active = end;
    if(!swaps.empty())
      swapPoints(swaps);
  }
  template <class T>
  static void swapEntries(T* v, const Swaps& swaps)
  {
    for(size_t s = 0; s < swaps.size(); s++)
      swap(v[swaps[s].first], v[swaps[s].second]);
  }
  void swapPoints(const Swaps& swaps)
  {
    for(unsigned int d = 0; d < X.getCols(); d++)
      swapEntries(X.getVals() + (size_t)d*n, swaps);
    swapEntries(norms.getVals(), swaps);
    swapEntries(y.data(), swaps);
    swapEntries(a.data(), swaps);
    swapEntries(G.data(), swaps);
    swapEntries(boundG.data(), swaps);
    swapEntries(diag.data(), swaps);
    swapEntries(up.data(), swaps);
    swapEntries(low.data(), swaps);
    swapEntries(index.data(), swaps);
    cache.swapPoints(swaps);
  }

  const CKern& kern;
  CMatrix X; // own copy: shrinking reorders the points
  CMatrix norms;
  const unsigned int n;
  unsigned int active; // points [0, active) are being optimised
  const double C, tol;
  const bool shrinking;
  bool restored;
  RowCache cache;
  vector<double> y, a, G, boundG, diag, up, low, gain, krow;
  vector<unsigned int> index;
  double iterations;
};

void checkFinite(const CMatrix& M, const char* what)
{
  const double* v = M.getVals();
  const size_t num = (size_t)M.getRows()*M.getCols();
  for(size_t i = 0; i < num; i++)
    if(!isfinite(v[i]))
      throw ndlexceptions::Error(string("CSvm: ") + what + " contains a value that is not finite.");
}

} // namespace

void CSvm::_init()
{
  setType("svm");
  setName("support vector machine");
  setOutputDim(1);
  C = 1.0;
  labelNeg = -1.0;
  labelPos = 1.0;
  fitted = converged = false;
  bias = objective = iterations = 0.0;
}
CSvm::CSvm() : CMapModel()
{
  _init();
  setInputDim(0);
  setNumData(0);
}
CSvm::CSvm(const CMatrix& Xin, const CMatrix& yin, const CKern& kernel, double Cin)
  : CMapModel(Xin.getCols(), 1, Xin.getRows()), X(Xin), y(yin), kern(kernel.clone())
{
  _init();
  C = Cin;
  if(yin.getRows() != Xin.getRows() || yin.getCols() != 1)
    throw ndlexceptions::Error("CSvm: y must have one column and as many rows as X.");
  if(!(C > 0.0) || !isfinite(C))
    throw ndlexceptions::Error("CSvm: C must be positive and finite.");
  checkFinite(X, "X");
  checkFinite(y, "y");
  labelNeg = INF;
  labelPos = -INF;
  for(unsigned int i = 0; i < y.getRows(); i++)
  {
    labelNeg = min(labelNeg, y.getVal(i, 0));
    labelPos = max(labelPos, y.getVal(i, 0));
  }
  if(!(labelNeg < labelPos))
    throw ndlexceptions::Error("CSvm: y must contain two classes.");
  for(unsigned int i = 0; i < y.getRows(); i++)
  {
    const double v = y.getVal(i, 0);
    if(v != labelNeg && v != labelPos)
      throw ndlexceptions::Error("CSvm: y contains more than two classes.");
    y.setVal(v == labelPos ? 1.0 : -1.0, i, 0);
  }
}

void CSvm::fit(const CSvmOptions& options)
{
  if(X.getRows() != getNumData() || !kern || getNumData() == 0)
    throw ndlexceptions::Error("CSvm: there is no training data (a loaded model cannot be refitted).");
  if(!(options.tol > 0.0 && options.tol <= 1.0))
    throw ndlexceptions::Error("CSvm: tol must be in (0, 1].");
  if(!(options.cacheMb >= 0.0))
    throw ndlexceptions::Error("CSvm: cacheMb must not be negative.");
  fitted = false;
  Solver solver(*kern, X, y, C, options);
  converged = solver.solve();
  objective = solver.getObjective();
  bias = solver.getBias();
  iterations = solver.getIterations();
  if(!isfinite(objective) || !isfinite(bias))
    throw ndlexceptions::Error("CSvm: the kernel is not finite on the training data.");
  vector<double> alpha;
  solver.getAlpha(alpha);
  support.clear();
  for(unsigned int i = 0; i < alpha.size(); i++)
    if(alpha[i] > 0.0)
      support.push_back(i);
  const unsigned int m = getNumSupport();
  supportX.resize(m, getInputDim());
  dualCoef.resize(m, 1);
  for(unsigned int s = 0; s < m; s++)
  {
    supportX.copyRowRow(s, X, support[s]);
    dualCoef.setVal(alpha[support[s]]*y.getVal(support[s], 0), s, 0);
  }
  fitted = true;
}

void CSvm::checkFitted() const
{
  if(!fitted)
    throw ndlexceptions::Error("CSvm: the model has not been fitted.");
}
const CKern& CSvm::getKernel() const
{
  if(!kern)
    throw ndlexceptions::Error("CSvm: the model has no kernel.");
  return *kern;
}

void CSvm::out(CMatrix& yPred, const CMatrix& Xin) const
{
  checkFitted();
  if(Xin.getCols() != getInputDim())
    throw ndlexceptions::Error("CSvm: inputs have the wrong number of columns.");
  const unsigned int n = Xin.getRows();
  if(yPred.getRows() != n || yPred.getCols() != 1)
    throw ndlexceptions::Error("CSvm: outputs must have one column and a row for each input.");
  // In blocks, so that memory does not grow with the number of inputs.
  const unsigned int block = 256;
  for(unsigned int start = 0; start < n; start += block)
  {
    const unsigned int b = min(block, n - start);
    CMatrix Xb(b, getInputDim()), K(b, getNumSupport()), f(b, 1);
    for(unsigned int i = 0; i < b; i++)
      Xb.copyRowRow(i, Xin, start + i);
    kern->compute(K, Xb, supportX);
    f.gemv(K, dualCoef, 1.0, 0.0, "n");
    for(unsigned int i = 0; i < b; i++)
      yPred.setVal(f.getVal(i, 0) + bias, start + i, 0);
  }
}
void CSvm::predict(CMatrix& labels, const CMatrix& Xin) const
{
  out(labels, Xin);
  for(unsigned int i = 0; i < labels.getRows(); i++)
    labels.setVal(labels.getVal(i, 0) > 0.0 ? labelPos : labelNeg, i, 0);
}
double CSvm::outGradX(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const
{
  checkFitted();
  DIMENSIONMATCH(g.getRows() == 1 && g.getCols() == getInputDim());
  BOUNDCHECK(outputNo == 0);
  BOUNDCHECK(pointNo < Xin.getRows());
  CMatrix gK(getNumSupport(), getInputDim());
  kern->getGradX(gK, Xin, pointNo, supportX);
  CMatrix gt(getInputDim(), 1);
  gt.gemv(gK, dualCoef, 1.0, 0.0, "t");
  for(unsigned int d = 0; d < getInputDim(); d++)
    g.setVal(gt.getVal(d, 0), 0, d);
  CMatrix x(1, getInputDim()), f(1, 1);
  x.copyRowRow(0, Xin, pointNo);
  out(f, x);
  return f.getVal(0, 0);
}
double CSvm::outGradParams(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const
{
  throw ndlexceptions::NotImplementedError("CSvm has no gradient with respect to its parameters.");
}

void CSvm::display(ostream& os) const
{
  os << "Support vector machine:" << endl;
  os << "C: " << C << endl;
  if(fitted)
  {
    os << "Support vectors: " << getNumSupport() << " of " << getNumData() << endl;
    os << "Dual objective: " << objective << endl;
    if(!converged)
      os << "Warning: stopped at the iteration limit." << endl;
  }
  else
    os << "Not fitted." << endl;
  if(kern)
    kern->display(os);
}

void CSvm::writeParamsToStream(ostream& os) const
{
  checkFitted();
  writeToStream(os, "baseType", getBaseType());
  writeToStream(os, "type", getType());
  writeToStream(os, "numData", getNumData());
  writeToStream(os, "outputDim", getOutputDim());
  writeToStream(os, "inputDim", getInputDim());
  writeToStream(os, "C", C);
  writeToStream(os, "labelNegative", labelNeg);
  writeToStream(os, "labelPositive", labelPos);
  writeToStream(os, "bias", bias);
  writeToStream(os, "dualObjective", objective);
  writeToStream(os, "numIterations", iterations);
  writeToStream(os, "converged", converged);
  kern->toStream(os);
  writeToStream(os, "supportIndices", support);
  supportX.toStream(os);
  dualCoef.toStream(os);
}
void CSvm::readParamsFromStream(istream& is)
{
  const string tbase = getBaseTypeStream(is);
  if(tbase != getBaseType())
    throw ndlexceptions::StreamFormatError("baseType", "Saved base type " + tbase + " is not " + getBaseType() + ".");
  const string ttype = getTypeStream(is);
  if(ttype != getType())
    throw ndlexceptions::StreamFormatError("type", "Saved type " + ttype + " is not " + getType() + ".");
  fitted = false;
  X.resize(0, 0); // a loaded model has no training data
  y.resize(0, 0);
  setNumData(readIntFromStream(is, "numData"));
  setOutputDim(readIntFromStream(is, "outputDim"));
  setInputDim(readIntFromStream(is, "inputDim"));
  C = readDoubleFromStream(is, "C");
  labelNeg = readDoubleFromStream(is, "labelNegative");
  labelPos = readDoubleFromStream(is, "labelPositive");
  bias = readDoubleFromStream(is, "bias");
  objective = readDoubleFromStream(is, "dualObjective");
  iterations = readDoubleFromStream(is, "numIterations");
  converged = readBoolFromStream(is, "converged");
  kern.reset(readKernFromStream(is));
  support = readVectorUintFromStream(is, "supportIndices");
  supportX.fromStream(is);
  dualCoef.fromStream(is);
  if(supportX.getCols() != getInputDim())
    throw ndlexceptions::StreamFormatError("inputDim", "Support vectors have the wrong number of columns.");
  if(supportX.getRows() != support.size() || dualCoef.getRows() != support.size() || dualCoef.getCols() != 1)
    throw ndlexceptions::StreamFormatError("supportIndices", "Numbers of support vectors do not match.");
  fitted = true;
}
