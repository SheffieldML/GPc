// CIP-0071 prototype: C-SVC on GPc kernels. Not part of libgp.
//
// Implements the algorithm of LIBSVM: working set selection with second-order
// information (Fan, Chen & Lin, JMLR 6, 2005), and the row cache, shrinking and
// gradient reconstruction described by Chang & Lin (2011). The code is new, but its
// structure and several details follow LIBSVM's implementation, so LIBSVM's notice
// is kept in LIBSVM_COPYRIGHT.
#ifndef SVM_SMO_H
#define SVM_SMO_H
#include "CKern.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <list>
#include <vector>

extern "C" void svm_dgemv(const char*, const int*, const int*, const double*, const double*,
                          const int*, const double*, const int*, const double*, double*,
                          const int*) __asm__(
#ifdef __APPLE__
  "_dgemv_"
#else
  "dgemv_"
#endif
);

inline double now()
{
  return std::chrono::duration<double>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Reach the protected r^2 -> K map without changing the library.
struct StationaryAccess : public CStationaryKern
{
  static void map(const CStationaryKern& k, double* out, const double* r2, unsigned int n)
  {
    void (CStationaryKern::*f)(double*, const double*, unsigned int) const
      = &StationaryAccess::mapR2ToK;
    (k.*f)(out, r2, n);
  }
};

struct Stats
{
  double iters, rows, entries, rowSec, swaps, swapSec, totalSec, obj, gap, shrinks;
};

// Kernel rows [start, len) for the current ordering of the data.
class RowKernel
{
 public:
  RowKernel(const CKern& k, const CMatrix& X_, bool fast_)
    : kern(k), X(X_), n(X_.getRows()), q(X_.getCols()), norms(n, 0.0), xi(q), buf(n)
  {
    stat = fast_ ? dynamic_cast<const CStationaryKern*>(&k) : 0;
    const double* x = X.getVals();
    for(int d = 0; d < q; d++)
      for(int i = 0; i < n; i++)
        norms[i] += x[i + (size_t)d*n]*x[i + (size_t)d*n];
  }
  double diag(int i) const { return kern.diagComputeElement(X, i); }
  const double* row(int i, int start, int len)
  {
    if(!stat)
    {
      for(int j = start; j < len; j++)
        buf[j] = kern.computeElement(X, i, X, j);
    }
    else
    {
      const double* x = X.getVals();
      for(int d = 0; d < q; d++)
        xi[d] = x[i + (size_t)d*n];
      const int m = len - start, one = 1;
      const double a = -2.0, z = 0.0;
      svm_dgemv("N", &m, &q, &a, x + start, &n, xi.data(), &one, &z, &buf[start], &one);
      const double ni = norms[i];
      for(int j = start; j < len; j++)
        buf[j] += ni + norms[j];
      StationaryAccess::map(*stat, &buf[start], &buf[start], m);
    }
    if(i >= start && i < len)
      buf[i] = diag(i);
    return buf.data();
  }
  void swap(int i, int j)
  {
    double* x = X.getVals();
    for(int d = 0; d < q; d++)
      std::swap(x[i + (size_t)d*n], x[j + (size_t)d*n]);
    std::swap(norms[i], norms[j]);
  }
 private:
  const CKern& kern;
  const CStationaryKern* stat;
  CMatrix X; // own copy: shrinking reorders it
  int n, q;
  std::vector<double> norms, xi, buf;
};

// Least-recently-used cache of single-precision rows; a row may be partly filled.
class RowCache
{
 public:
  RowCache(int n_, double bytes) : rows(n_), n(n_)
  {
    room = std::max<long long>((long long)(bytes/sizeof(float)), 2LL*n);
  }
  // Returns the row; `have` is how many leading entries were already valid.
  float* get(int i, int len, int& have)
  {
    Row& r = rows[i];
    if(r.in) lru.erase(r.pos);
    r.in = false;
    have = (int)r.v.size();
    if(len > have)
    {
      const long long more = len - have;
      while(room < more) drop(lru.front());
      r.v.resize(len);
      room -= more;
    }
    r.pos = lru.insert(lru.end(), i);
    r.in = true;
    return r.v.data();
  }
  void swap(int i, int j)
  {
    if(i == j) return;
    if(i > j) std::swap(i, j);
    std::swap(rows[i].v, rows[j].v);
    std::swap(rows[i].in, rows[j].in);
    std::swap(rows[i].pos, rows[j].pos);
    if(rows[i].in) *rows[i].pos = i;
    if(rows[j].in) *rows[j].pos = j;
    for(std::list<int>::iterator it = lru.begin(); it != lru.end(); )
    {
      const int r = *it++;
      std::vector<float>& v = rows[r].v;
      if((int)v.size() > j) std::swap(v[i], v[j]);
      else if((int)v.size() > i) drop(r);
    }
  }
 private:
  struct Row { std::vector<float> v; std::list<int>::iterator pos; bool in = false; };
  void drop(int r)
  {
    lru.erase(rows[r].pos);
    rows[r].in = false;
    room += rows[r].v.size();
    std::vector<float>().swap(rows[r].v);
  }
  std::vector<Row> rows;
  std::list<int> lru;
  int n;
  long long room;
};

class Smo
{
 public:
  Smo(const CKern& k, const CMatrix& X, const double* y_, double C_, double eps_,
      double cacheMb, bool shrink_, bool fast)
    : n(X.getRows()), C(C_), eps(eps_), doShrink(shrink_), K(k, X, fast),
      cache(n, cacheMb*1048576.0), y(y_, y_ + n), a(n, 0.0), G(n, -1.0), Gbar(n, 0.0),
      QD(n), maskUp(n), maskLow(n), work(n), idx(n), active(n), unshrunk(false), st()
  {
    for(int i = 0; i < n; i++) { idx[i] = i; QD[i] = K.diag(i); mask(i); }
  }
  void solve(double* alpha, double* rho, Stats* out)
  {
    const double t0 = now();
    const long long maxIter = std::max<long long>(10000000, 100LL*n);
    int counter = std::min(n, 1000) + 1, i, j;
    while(st.iters < maxIter)
    {
      if(--counter == 0)
      {
        counter = std::min(n, 1000);
        if(doShrink) shrink();
      }
      if(select(i, j))
      {
        reconstruct();
        active = n;
        if(select(i, j)) break;
        counter = 1;
      }
      st.iters++;
      step(i, j);
    }
    *rho = bias();
    double obj = 0;
    for(int t = 0; t < n; t++) obj += a[t]*(G[t] - 1.0);
    st.obj = obj/2;
    for(int t = 0; t < n; t++) alpha[idx[t]] = a[t];
    st.totalSec = now() - t0;
    *out = st;
  }
 private:
  bool upper(int t) const { return a[t] >= C; }
  bool lower(int t) const { return a[t] <= 0; }
  bool inUp(int t) const { return y[t] > 0 ? !upper(t) : !lower(t); }
  bool inLow(int t) const { return y[t] > 0 ? !lower(t) : !upper(t); }

  void mask(int t)
  {
    maskUp[t] = inUp(t) ? 0.0 : -HUGE_VAL;
    maskLow[t] = inLow(t) ? 0.0 : -HUGE_VAL;
  }
  const float* row(int i, int len)
  {
    int have;
    float* q = cache.get(i, len, have);
    if(have < len)
    {
      const double t = now();
      const double* k = K.row(i, have, len);
      const double yi = y[i];
      for(int j = have; j < len; j++) q[j] = (float)(yi*y[j]*k[j]);
      st.rows++;
      st.entries += len - have;
      st.rowSec += now() - t;
    }
    return q;
  }
  // True when the largest violation is below tolerance.
  bool select(int& oi, int& oj)
  {
    // Masks are 0 or -inf/+inf, so each pass is a branch-free reduction that vectorises;
    // the index is then found by a second, cheap scan (last match, as with >=).
    const double* g = G.data(); const double* yy = y.data();
    const double* mu = maskUp.data(); const double* ml = maskLow.data();
    double* o = work.data();
    double gmax = -HUGE_VAL, gmax2 = -HUGE_VAL, best = 0.0;
    int i = -1, j = -1;
#pragma omp simd reduction(max:gmax)
    for(int t = 0; t < active; t++)
    {
      const double v = mu[t] - yy[t]*g[t];
      gmax = v > gmax ? v : gmax;
    }
    if(gmax == -HUGE_VAL) { st.gap = 0; return true; }
    for(int t = active - 1; t >= 0; t--)
      if(mu[t] - yy[t]*g[t] == gmax) { i = t; break; }
    const float* Qi = row(i, active);
    const double yi = y[i], qi = QD[i];
    const double* qd = QD.data();
#pragma omp simd reduction(max:gmax2) reduction(min:best)
    for(int t = 0; t < active; t++)
    {
      const double v = ml[t] + yy[t]*g[t];
      gmax2 = v > gmax2 ? v : gmax2;
      double d = gmax + v;
      d = d > 0 ? d : 0.0;
      double quad = qi + qd[t] - 2.0*yi*yy[t]*Qi[t];
      quad = quad > 0 ? quad : 1e-12;
      const double e = -d*d/quad;
      o[t] = e;
      best = e < best ? e : best;
    }
    if(best < 0)
      for(int t = active - 1; t >= 0; t--)
        if(o[t] == best) { j = t; break; }
    st.gap = gmax + gmax2;
    if(st.gap < eps || j < 0) return true;
    oi = i; oj = j;
    return false;
  }
  void step(int i, int j)
  {
    const float* Qi = row(i, active);
    const float* Qj = row(j, active); // the cache always has room for two rows
    Qi = row(i, active);
    const double ai = a[i], aj = a[j], s = y[i]*y[j];
    const bool ui = upper(i), uj = upper(j);
    double quad = QD[i] + QD[j] - 2.0*s*Qi[j];
    if(quad <= 0) quad = 1e-12;
    // Move along y_i da_i = -y_j da_j, then clip to the box.
    double d = (-y[i]*G[i] + y[j]*G[j])/quad; // step in y_i a_i
    const double maxI = y[i] > 0 ? C - ai : ai;
    const double maxJ = y[j] > 0 ? aj : C - aj;
    const double lim = std::min(maxI, maxJ);
    if(d >= lim)
    {
      d = lim;
      a[i] = ai + y[i]*d;
      a[j] = aj - y[j]*d;
      if(maxI <= maxJ) a[i] = y[i] > 0 ? C : 0.0; // land exactly on the bound
      if(maxJ <= maxI) a[j] = y[j] > 0 ? 0.0 : C;
    }
    else { a[i] = ai + y[i]*d; a[j] = aj - y[j]*d; }
    mask(i); mask(j);
    const double di = a[i] - ai, dj = a[j] - aj;
    double* g = G.data();
    for(int t = 0; t < active; t++) g[t] += Qi[t]*di + Qj[t]*dj;
    if(ui != upper(i)) bar(i, ui);
    if(uj != upper(j)) bar(j, uj);
  }
  void bar(int i, bool was)
  {
    const float* Q = row(i, n);
    const double c = was ? -C : C;
    for(int t = 0; t < n; t++) Gbar[t] += c*Q[t];
  }
  void reconstruct()
  {
    if(active == n) return;
    for(int t = active; t < n; t++) G[t] = Gbar[t] - 1.0;
    int nfree = 0;
    for(int t = 0; t < active; t++) nfree += !upper(t) && !lower(t);
    if((double)nfree*n > 2.0*active*(n - active))
    {
      for(int i = active; i < n; i++)
      {
        const float* Q = row(i, active);
        for(int t = 0; t < active; t++)
          if(!upper(t) && !lower(t)) G[i] += a[t]*Q[t];
      }
    }
    else
      for(int i = 0; i < active; i++)
        if(!upper(i) && !lower(i))
        {
          const float* Q = row(i, n);
          for(int t = active; t < n; t++) G[t] += a[i]*Q[t];
        }
  }
  bool settled(int t, double m1, double m2) const
  {
    if(upper(t)) return y[t] > 0 ? -G[t] > m1 : -G[t] > m2;
    if(lower(t)) return y[t] > 0 ? G[t] > m2 : G[t] > m1;
    return false;
  }
  void shrink()
  {
    double m1 = -HUGE_VAL, m2 = -HUGE_VAL;
    for(int t = 0; t < active; t++)
    {
      if(inUp(t)) m1 = std::max(m1, -y[t]*G[t]);
      if(inLow(t)) m2 = std::max(m2, y[t]*G[t]);
    }
    if(!unshrunk && m1 + m2 <= eps*10)
    {
      unshrunk = true;
      reconstruct();
      active = n;
    }
    st.shrinks++;
    for(int t = 0; t < active; t++)
      if(settled(t, m1, m2))
        for(active--; active > t; active--)
          if(!settled(active, m1, m2)) { swap(t, active); break; }
  }
  void swap(int i, int j)
  {
    const double t = now();
    K.swap(i, j); cache.swap(i, j);
    std::swap(y[i], y[j]); std::swap(a[i], a[j]); std::swap(G[i], G[j]);
    std::swap(Gbar[i], Gbar[j]); std::swap(QD[i], QD[j]); std::swap(idx[i], idx[j]);
    std::swap(maskUp[i], maskUp[j]); std::swap(maskLow[i], maskLow[j]);
    st.swaps++;
    st.swapSec += now() - t;
  }
  double bias() const
  {
    double ub = HUGE_VAL, lb = -HUGE_VAL, sum = 0;
    int nf = 0;
    for(int t = 0; t < n; t++)
    {
      const double yG = y[t]*G[t];
      if(!upper(t) && !lower(t)) { nf++; sum += yG; }
      else if(upper(t) == (y[t] > 0)) lb = std::max(lb, yG);
      else ub = std::min(ub, yG);
    }
    return nf ? sum/nf : (ub + lb)/2;
  }
  int n;
  double C, eps;
  bool doShrink;
  RowKernel K;
  RowCache cache;
  std::vector<double> y, a, G, Gbar, QD, maskUp, maskLow, work;
  std::vector<int> idx;
  int active;
  bool unshrunk;
  Stats st;
};
#endif
