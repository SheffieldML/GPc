/* CIP-0068 Phase 0 jobs, on the unmodified CGp and CSvgp.
 *
 *   benchPrecision check                    which calls run in single; wrapper tests
 *   benchPrecision speed [passes]           CPU time by stage and for whole evaluations
 *   benchPrecision accuracy                 FP64 against a reference; error by stage
 *   benchPrecision svgp 1d|2d sd jitter seeds steps
 *                                           train CSvgp with stages in single
 *
 * See bench/precision/README.md. One thread throughout.
 */
#include "CAdam.h"
#include "CGp.h"
#include "CSvgp.h"
#include "precBlas.h"
#include "reference.h"
#include "stageKern.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>

using namespace prec;
using std::string;
using std::vector;

extern "C" {
void openblas_set_num_threads(int);
char* openblas_get_config(void);
void gpcprec_dtrsm_(const char*, const char*, const char*, const char*, const int&, const int&,
                    const double&, const double*, const int&, double*, const int&);
void gpcprec_dsyrk_(const char*, const char*, const int&, const int&, const double&,
                    const double*, const int&, const double&, const double*, const int&);
void gpcprec_dgemm_(const char*, const char*, const int&, const int&, const int&, const double&,
                    const double*, const int&, const double*, const int&, const double&, double*,
                    const int&);
}

namespace {

struct Policy { const char* name; bool k, s, p, f; };
void apply(const Policy& c) { setSingle(c.k, c.s, c.p, c.f); }
const Policy DOUBLE = {"double", false, false, false, false};

int failures = 0;

void metric(const string& name, const char* category, double value, double budget, const char* unit)
{
  const char* cell = getenv("GPC_NS_CELL");
  printf("METRIC name=%s category=%s value=%.6g budget=%.3g unit=%s cell=%s\n", name.c_str(),
         category, value, budget, unit, cell ? cell : "local");
}

// value must be at most budget; NaN fails.
void require(const string& name, const char* category, double value, double budget, const char* unit)
{
  metric(name, category, value, budget, unit);
  const bool ok = value <= budget;
  printf("OUTCOME name=%s result=%s\n", name.c_str(), ok ? "passed" : "failed");
  failures += !ok;
}

struct Data { CMatrix X, Y, Z; };

// Inputs uniform on the unit square, a smooth function plus noise, Z the first M inputs.
Data makeData(unsigned int N, unsigned int M, double sd, unsigned int seed, unsigned int q = 2)
{
  std::mt19937_64 r(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::normal_distribution<double> g(0.0, 1.0);
  Data d;
  d.X.resize(N, q);
  d.Y.resize(N, 1);
  d.Z.resize(M, q);
  for(unsigned int i = 0; i < N; i++)
  {
    for(unsigned int j = 0; j < q; j++)
      d.X.setVal(u(r), i, j);
    d.Y.setVal(sin(6 * d.X.getVal(i, 0)) * cos(5 * d.X.getVal(i, q - 1)) + sd * g(r), i, 0);
  }
  for(unsigned int i = 0; i < M; i++)
    for(unsigned int j = 0; j < q; j++)
      d.Z.setVal(d.X.getVal(i, j), i, j);
  return d;
}

template <class Tr>
struct Collapsed
{
  Data d;
  StageKern<Tr> kern;
  CGaussianNoise noise;
  std::unique_ptr<CGp> gp;
  CMatrix p0;

  Collapsed(const Data& dat, double ell, double beta, int mode = CGp::SparseLinalgStableFactor)
    : d(dat), kern(d.X), noise(&d.Y)
  {
    apply(DOUBLE);
    setDims(d.Z.getRows(), d.X.getCols());
    kern.setParam(Tr::p0(ell), 0);
    kern.setParam(1.0, 1);
    noise.setBias(0.0);
    gp.reset(new CGp(&kern, &noise, &d.X, CGp::DTCVAR, d.Z.getRows(), 0));
    gp->setVerbosity(0);
    gp->setActiveSet(d.Z);
    gp->setBetaVals(beta);
    gp->setSparseLinalgMode(mode);
    p0.resize(1, gp->getOptNumParams());
    gp->getOptParams(p0);
  }

  // Bound and gradient; a nonzero rep moves every parameter so no cache is reused.
  double eval(CMatrix& g, unsigned int rep = 0)
  {
    CMatrix p(p0);
    if(rep)
      for(unsigned int i = 0; i < p.getCols(); i++)
        p.setVal(p.getVal(i) + 1e-6 * rep * (1.0 + fabs(p.getVal(i))) * ((rep + i) % 2 ? 1 : -1), i);
    g.resize(1, p.getCols());
    gp->setOptParams(p);
    return -gp->computeObjectiveGradParams(g);
  }
  // As eval at p0, but certain to recompute.
  double fresh(CMatrix& g) { eval(g, 1); return eval(g); }
};

// ---------------------------------------------------------------- check

int check()
{
  // 1. The wrapper: exact when off, FP32 when on.
  const int M = 40, N = 1300;
  setDims(M, 2);
  std::mt19937_64 r(1);
  std::normal_distribution<double> g(0.0, 1.0);
  vector<double> A(M * N), L(M * M, 0.0);
  for(double& a : A) a = g(r);
  for(int j = 0; j < M; j++)
    for(int i = 0; i < M; i++)
      L[i + j * M] = i == j ? 8.0 + 1.0 / (3.0 + i) : i < j ? 0.1 * g(r) : 0.0;
  auto diff = [](const vector<double>& a, const vector<double>& b) {
    double s = 0.0, t = 0.0;
    for(size_t i = 0; i < a.size(); i++) { s += (a[i] - b[i]) * (a[i] - b[i]); t += b[i] * b[i]; }
    return sqrt(s / t);
  };
  auto run = [&](int op, bool wrapped) {
    vector<double> out = op == 0 ? A : vector<double>(M * M, 1.0);
    if(op == 0)
      (wrapped ? gpcprec_dtrsm_ : dtrsm_)("L", "U", "T", "N", M, N, 1.0, L.data(), M, out.data(), M);
    else if(op == 1)
      (wrapped ? gpcprec_dsyrk_ : dsyrk_)("U", "N", M, N, 0.7, A.data(), M, 1.0, out.data(), M);
    else
      (wrapped ? gpcprec_dgemm_ : dgemm_)("N", "T", M, M, N, 0.7, A.data(), M, A.data(), M, 1.0, out.data(), M);
    return out;
  };
  const char* names[3] = {"dtrsm", "dsyrk", "dgemm"};
  for(int op = 0; op < 3; op++)
  {
    apply(DOUBLE);
    const vector<double> plain = run(op, false), off = run(op, true);
    setSingle(true, true, true, true);
    const double e = diff(run(op, true), plain);
    require(string("wrap_off_") + names[op], "A_machine", diff(off, plain), 0.0, "rel");
    require(string("wrap_on_error_") + names[op], "A_machine", e, 1e-5, "rel");
    // Rounding must be visible, or the call was not redirected.
    require(string("wrap_on_is_single_") + names[op], "A_machine", e > 1e-9 ? 0 : 1, 0, "abs");
  }

  // 2. The library: calls per stage in one evaluation, and that each policy redirects
  // exactly the stages it names.
  const Data d = makeData(1300, M, 0.3, 1);
  const Policy each[4] = {{"kernel", true, false, false, false}, {"solve", false, true, false, false},
                          {"product", false, false, true, false}, {"factor", false, false, false, true}};
  for(int model = 0; model < 3; model++)
  {
    const char* label[3] = {"cgp_dtcvar", "csvgp_gram", "csvgp_lq"};
    Collapsed<Matern32Traits> gp(d, 0.3, 11.0);
    StageKern<Matern32Traits> kern(d.X);
    kern.setParam(0.3, 0);
    CSvgp sv(&kern, &d.X, &d.Y, d.Z, 11.0);
    sv.setLazyFullData(true);
    sv.setNatGradLinalgMode(model == 2 ? CSvgp::NatGradLQ : CSvgp::NatGradGram);
    vector<unsigned int> batch(700);
    for(unsigned int i = 0; i < batch.size(); i++) batch[i] = i;
    for(int c = 0; c < 4; c++)
    {
      apply(each[c]);
      clearCounts();
      CMatrix grad;
      if(model == 0)
        gp.fresh(grad);
      else
      {
        sv.updateKernelMatrices();
        sv.naturalGradientStep(0.1, batch);
        sv.objectiveGradBatch(batch, grad);
      }
      int wrong = 0;
      for(int s = 0; s < NSTAGE; s++)
        wrong += st.singleCalls[s] != (s == c ? st.calls[s] : 0) || st.calls[s] == 0;
      if(c == 0)
        printf("CALLS model=%s kernel=%lu solve=%lu product=%lu factor=%lu\n", label[model],
               st.calls[KERNEL], st.calls[SOLVE], st.calls[PRODUCT], st.calls[FACTOR]);
      require(string("redirect_") + label[model] + "_" + each[c].name, "A_machine", wrong, 0, "abs");
    }
  }
  // 3. K_uu stays in double when the kernel stage is single; K_uf does not.
  StageKern<RbfTraits> kern(d.X);
  kern.setParam(100.0, 0);
  CMatrix uu(M, M), uuS(M, M), uf(M, 1300), ufS(M, 1300);
  apply(DOUBLE);
  kern.compute(uu, d.Z);
  kern.compute(uf, d.Z, d.X);
  setSingle(true, true, true, true);
  kern.compute(uuS, d.Z);
  kern.compute(ufS, d.Z, d.X);
  double euu = 0.0, euf = 0.0;
  for(int i = 0; i < M; i++)
    for(int j = 0; j < 1300; j++)
    {
      euf = std::max(euf, fabs(uf.getVal(i, j) - ufS.getVal(i, j)));
      if(j < M)
        euu = std::max(euu, fabs(uu.getVal(i, j) - uuS.getVal(i, j)));
    }
  require("kuu_stays_double", "A_machine", euu, 0.0, "abs");
  require("kuf_single_error", "A_machine", euf, 1e-4, "abs");
  require("kuf_is_single", "A_machine", euf > 1e-9 ? 0 : 1, 0, "abs");
  apply(DOUBLE);
  return failures;
}

// ---------------------------------------------------------------- speed

struct Timing { double ms, noConvert; double stage[NSTAGE], convert[NSTAGE]; };

template <class F, class K>
Timing timeOnce(const Policy& c, const K& kern, F f)
{
  apply(c);
  clearCounts();
  const double wasted = kern.wastedMs, t0 = cpuMs();
  f();
  Timing t;
  t.ms = cpuMs() - t0 - (kern.wastedMs - wasted);
  t.noConvert = t.ms;
  for(int s = 0; s < NSTAGE; s++)
  {
    t.stage[s] = st.ms[s];
    t.convert[s] = st.convertMs[s];
    t.noConvert -= st.convertMs[s];
  }
  return t;
}

const Policy SPEED[] = {
  DOUBLE,
  {"product", false, false, true, false},
  {"kernel+product", true, false, true, false},
  {"kernel+solve+product", true, true, true, false},
  {"all", true, true, true, true}};
const int NSPEED = 5;

// Policies take turns within one process, so load affects all of them alike. The
// fastest of the repeats is kept for each.
template <class F, class K>
vector<Timing> compare(const K& kern, unsigned int reps, F f)
{
  vector<Timing> best(NSPEED);
  for(unsigned int r = 0; r <= reps; r++)
    for(int c = 0; c < NSPEED; c++)
    {
      const Timing t = timeOnce(SPEED[c], kern, [&] { f(1 + r * NSPEED + c); });
      if(r == 0)
        continue;  // warm up
      Timing& b = best[c];
      if(r == 1)
        b = t;
      b.ms = std::min(b.ms, t.ms);
      b.noConvert = std::min(b.noConvert, t.noConvert);
      for(int s = 0; s < NSTAGE; s++)
      {
        b.stage[s] = std::min(b.stage[s], t.stage[s]);
        b.convert[s] = std::min(b.convert[s], t.convert[s]);
      }
    }
  apply(DOUBLE);
  return best;
}

void printTiming(const string& label, const vector<Timing>& t)
{
  const Timing &d = t[0], &a = t[NSPEED - 1];
  printf("| %s | %.2f |", label.c_str(), d.ms);
  for(int c = 1; c < NSPEED; c++)
    printf(" %.2f / %.2f |", d.ms / t[c].ms, d.ms / t[c].noConvert);
  for(int s = 0; s < NSTAGE; s++)
    printf(" %.0f%%, %.2f / %.2f |", 100 * d.stage[s] / d.ms, d.stage[s] / a.stage[s],
           d.stage[s] / (a.stage[s] - a.convert[s]));
  printf("\n");
  fflush(stdout);
}

int speed(int passes)
{
  printf("OpenBLAS: %s\n\n", openblas_get_config());
  printf("One thread, CPU time. `CGp` DTCVAR and `CSvgp`, RBF kernel, 2 inputs, bound and gradients.\n"
         "Speed-ups are FP64 time over FP32 time, given twice: with the conversions that\n"
         "`CMatrix` needs, and without them. Stage columns start with the stage's share of the\n"
         "FP64 time.\n\n");
  const unsigned int collapsed[][2] = {{1000, 100}, {10000, 200}, {10000, 500}, {5000, 1000}};
  const unsigned int svgp[][2] = {{1000, 100}, {1000, 200}, {1000, 500}};
  double permitted[2] = {0.0, 0.0};
  for(int pass = 1; pass <= passes; pass++)
  {
    printf("Pass %d\n\n| Case | FP64 ms |", pass);
    for(int c = 1; c < NSPEED; c++)
      printf(" %s |", SPEED[c].name);
    for(int s = 0; s < NSTAGE; s++)
      printf(" %s stage |", stageName[s]);
    printf("\n|---|---|");
    for(int c = 1; c < NSPEED + NSTAGE; c++)
      printf("---|");
    printf("\n");
    for(const auto& c : collapsed)
    {
      Collapsed<RbfTraits> m(makeData(c[0], c[1], 0.3, 7), 0.1, 11.0);
      CMatrix g;
      const vector<Timing> t = compare(m.kern, c[1] >= 500 ? 5 : 9, [&](unsigned int r) { m.eval(g, r); });
      printTiming("DTCVAR N=" + std::to_string(c[0]) + " M=" + std::to_string(c[1]), t);
      if(c[0] == 10000)
        for(int k = 1; k <= 2; k++)
        {
          permitted[0] = std::max(permitted[0], t[0].ms / t[k].ms);
          permitted[1] = std::max(permitted[1], t[0].ms / t[k].noConvert);
        }
    }
    for(int lq = 0; lq < 2; lq++)
      for(const auto& c : svgp)
      {
        const Data d = makeData(20000, c[1], 0.3, 7);
        setDims(c[1], 2);
        StageKern<RbfTraits> kern(d.X);
        kern.setParam(100.0, 0);
        kern.jitter = 1e-6;
        apply(DOUBLE);
        CSvgp sv(&kern, &d.X, &d.Y, d.Z, 11.0);
        sv.setLazyFullData(true);
        sv.setNatGradLinalgMode(lq ? CSvgp::NatGradLQ : CSvgp::NatGradGram);
        vector<unsigned int> batch(c[0]);
        for(unsigned int i = 0; i < c[0]; i++) batch[i] = i;
        // Every policy starts from the same q(v), a few steps in.
        for(int i = 0; i < 5; i++) sv.naturalGradientStep(0.1, batch);
        const CMatrix m0 = sv.getWhitenedMean();
        const vector<CMatrix> S0(1, sv.getWhitenedCov(0));
        CMatrix g;
        const vector<Timing> t = compare(kern, c[1] >= 500 ? 5 : 9, [&](unsigned int) {
          sv.setWhitenedQ(m0, S0);
          sv.updateKernelMatrices();
          sv.naturalGradientStep(0.1, batch);
          sv.objectiveGradBatch(batch, g);
        });
        printTiming(string("SVGP step, ") + (lq ? "LQ" : "Gram") + ", B=" + std::to_string(c[0])
                    + " M=" + std::to_string(c[1]), t);
      }
    printf("\n");
  }
  printf("CIP-0068 CPU rule (N=10,000; kernel and product only): best %.2f with conversions, "
         "%.2f without; needs 1.30. %s\n", permitted[0], permitted[1],
         permitted[0] >= 1.3 ? "Met here." : "Not met here.");
  return 0;  // a warning, never a failure
}

// ---------------------------------------------------------------- accuracy

double relDiff(const CMatrix& a, const CMatrix& b, unsigned int from = 0)
{
  double s = 0.0, t = 0.0;
  for(unsigned int i = from; i < b.getCols(); i++)
  {
    const double e = a.getVal(i) - b.getVal(i);
    s += e * e;
    t += b.getVal(i) * b.getVal(i);
  }
  return sqrt(s / t);
}

// GPc in double against the reference: every CGp whitened mode, and CSvgp, whose bound and
// gradients at the optimal q(v) equal the collapsed ones.
template <class Tr>
void referenceCheck(double ell, unsigned int N, unsigned int M, bool hard)
{
  apply(DOUBLE);
  const double beta = 11.0;
  const Data d = makeData(N, M, 0.3, 3);
  const Dual b0 = referenceBound<Tr>(d.X, d.Y, d.Z, Tr::p0(ell), 1.0, beta, 0);
  vector<double> ref;  // d bound / d (p0, p1, beta, some Z entries), raw parameters
  const unsigned int zs[4] = {0, M / 2, M + 1, 2 * M - 1};
  ref.push_back(b0.d);
  for(unsigned int s = 1; s < 3; s++)
    ref.push_back(referenceBound<Tr>(d.X, d.Y, d.Z, Tr::p0(ell), 1.0, beta, s).d);
  for(unsigned int z : zs)
    ref.push_back(referenceBound<Tr>(d.X, d.Y, d.Z, Tr::p0(ell), 1.0, beta, 3 + z).d);

  const char* modes[4] = {"stable", "lq", "legacy", "svgp"};
  for(int mode = 0; mode < 5; mode++)
  {
    double value;
    vector<double> g(ref.size());
    StageKern<Tr> k2(d.X);
    if(mode < 3)
    {
      const int which[3] = {CGp::SparseLinalgStableFactor, CGp::SparseLinalgLQ, CGp::SparseLinalgLegacy};
      Collapsed<Tr> m(d, ell, beta, which[mode]);
      CMatrix gv;
      value = m.fresh(gv);
      const unsigned int nz = 2 * M;  // order: Z, kernel, beta; gradient of the negative bound
      for(unsigned int i = 0; i < 2; i++)
        g[i] = -gv.getVal(nz + i) / m.kern.getTransformGradFact(m.kern.getParam(i), i);
      g[2] = -gv.getVal(nz + 2) / beta;  // exp transform
      for(unsigned int i = 0; i < 4; i++)
        g[3 + i] = -gv.getVal(zs[i]);
    }
    else
    {
      k2.setParam(Tr::p0(ell), 0);
      k2.setParam(1.0, 1);
      setDims(M, 2);
      CSvgp sv(&k2, &d.X, &d.Y, d.Z, beta);
      sv.setNatGradLinalgMode(mode == 4 ? CSvgp::NatGradLQ : CSvgp::NatGradGram);
      sv.naturalGradientStep(1.0);
      CMatrix gK(1, 2), gZ(M, 2);
      double gB = 0.0;
      value = sv.elboGrad(gK, gZ, gB);
      for(unsigned int i = 0; i < 2; i++)
        g[i] = gK.getVal(i) / k2.getTransformGradFact(k2.getParam(i), i);
      g[2] = gB / beta;  // exp transform
      for(unsigned int i = 0; i < 4; i++)
        g[3 + i] = gZ.getVals()[zs[i]];
    }
    // Kernel and noise gradients are each compared relative to themselves; Z as a block.
    double worst = 0.0, zd = 0.0, zr = 0.0;
    for(unsigned int i = 0; i < 3; i++)
      worst = std::max(worst, fabs(g[i] - ref[i]) / fabs(ref[i]));
    for(unsigned int i = 3; i < ref.size(); i++)
    {
      zd += (g[i] - ref[i]) * (g[i] - ref[i]);
      zr += ref[i] * ref[i];
    }
    worst = std::max(worst, sqrt(zd / zr));
    const string name = string("fp64_") + Tr::name() + "_"
      + (mode < 4 ? modes[mode] : "svgp_lq") + (hard ? "_hard" : "_easy");
    const double eb = fabs(value - (double)b0.v) / fabs((double)b0.v);
    // Legacy uses explicit inverses, so it loses digits when K_uu is ill conditioned (the
    // hard case). That is reported there and held to the same budget in the easy case.
    if(mode == 2 && hard)
    {
      metric(name + "_bound", "B_linalg", eb, 1e-10, "rel");
      metric(name + "_grad", "B_linalg", worst, 1e-9, "rel");
    }
    else
    {
      require(name + "_bound", "B_linalg", eb, 1e-10, "rel");
      require(name + "_grad", "B_linalg", worst, 1e-9, "rel");
    }
  }
}

const Policy ACC[] = {
  {"product", false, false, true, false},
  {"kernel", true, false, false, false},
  {"kernel+product", true, false, true, false},
  {"kernel+solve+product", true, true, true, false}};
const int NACC = 4;

struct Worst { double bound = 0, grad = 0, ratio = 0; int cells = 0, badBound = 0, badGrad = 0, badTheta = 0; };

template <class Tr>
void stageErrors(double jitter, Worst* w, int* guardAt)
{
  for(unsigned int N : {500u, 2000u, 10000u})
    for(unsigned int M : {50u, 200u})
      for(double ell : {0.1, 0.5})
        for(double sd : {1.0, 0.3, 0.1, 0.01})
        {
          const double beta = 1.0 / (sd * sd);
          Collapsed<Tr> m(makeData(N, M, sd, 11), ell, beta);
          m.kern.jitter = jitter;
          CMatrix g0, g;
          const double L0 = m.fresh(g0);
          // Guard: eta = 2^-24 tr(beta A A') <= 2^-24 beta N variance, which needs no
          // factorisation. The CIP's prototype found errors up to 7 eta for the product
          // and 50 eta with the kernel; 0.1 nats is the limit.
          const double eta = ldexp(beta * N, -24);
          printf("| %s | %.0e | %u | %u | %.1f | %.2f | %.1e |", Tr::name(), jitter, N, M, ell, sd, eta);
          for(int c = 0; c < NACC; c++)
          {
            apply(ACC[c]);
            double eL = NAN, eg = NAN, et = NAN;
            try
            {
              eL = fabs(m.fresh(g) - L0);
              eg = relDiff(g, g0);
              et = relDiff(g, g0, 2 * M);  // kernel parameters and noise only
            }
            catch(ndlexceptions::Error&) {}
            const bool allowed = (ACC[c].k ? 50 : 7) * eta <= 0.1;
            printf(" %.1e, %.1e, %.1e%s |", eL, et, eg, allowed ? "" : " (refused)");
            w[c].ratio = std::max(w[c].ratio, std::isfinite(eL) ? eL / eta : INFINITY);
            if(N == 10000 && sd == 0.3)
              guardAt[c] = allowed;
            if(!allowed)
              continue;
            w[c].cells++;
            w[c].badBound += !(eL <= 0.1);
            w[c].badGrad += !(eg <= 1e-4);
            w[c].badTheta += !(et <= 1e-4);
            w[c].bound = std::max(w[c].bound, std::isfinite(eL) ? eL : INFINITY);
            w[c].grad = std::max(w[c].grad, std::isfinite(eg) ? eg : INFINITY);
          }
          apply(DOUBLE);
          printf("\n");
        }
}

int accuracy()
{
  referenceCheck<RbfTraits>(0.06, 600, 40, false);
  referenceCheck<RbfTraits>(0.12, 600, 40, true);
  referenceCheck<Matern32Traits>(0.1, 600, 100, false);
  referenceCheck<Matern32Traits>(0.3, 600, 100, true);
  printf("\nChange from FP64 by the stages in FP32: DTCVAR bound (nats), then the relative change in\n"
         "the gradient of the kernel parameters and noise, then of all parameters including Z.\n"
         "Jitter is what the test adds to K_uu; GPc itself adds none unless a factorisation fails.\n"
         "\"Refused\": the guard would keep FP64.\n\n"
         "| Kernel | Jitter | N | M | Lengthscale | Noise sd | eta |");
  for(int c = 0; c < NACC; c++)
    printf(" %s |", ACC[c].name);
  printf("\n|---|---|---|---|---|---|---|---|---|---|---|\n");
  Worst w[2][NACC];
  int guardAt[NACC] = {0};
  for(int k = 0; k < 2; k++)
  {
    stageErrors<RbfTraits>(k ? 1e-6 : 0.0, w[k], guardAt);
    stageErrors<Matern32Traits>(k ? 1e-6 : 0.0, w[k], guardAt);
  }
  printf("\n");
  for(int k = 0; k < 2; k++)
    for(int c = 0; c < NACC; c++)
    {
      const Worst& v = w[k][c];
      printf("RULES jitter=%s stages=%s allowed=%d bound_over_0.1=%d theta_grad_over_1e-4=%d "
             "all_grad_over_1e-4=%d worst_error_over_eta=%.3g allowed_at_N10000_sd0.3=%s\n",
             k ? "1e-6" : "0", ACC[c].name, v.cells, v.badBound, v.badTheta, v.badGrad, v.ratio,
             guardAt[c] ? "yes" : "no");
      const string n = string("fp32_") + ACC[c].name + (k ? "_jitter" : "");
      // A gate for the product, the stage CIP-0068 would build first. The rest is evidence:
      // it is known not to meet the limits (see README.md), so it is reported, not failed.
      if(c == 0)
        require(n + "_bound", "C_model", v.bound, 0.1, "abs");
      else
        metric(n + "_bound", "C_model", v.bound, 0.1, "abs");
      metric(n + "_grad", "C_model", v.grad, 1e-4, "rel");
    }
  printf("%d failed\n", failures);
  return failures;
}

// ---------------------------------------------------------------- svgp

class Trainer : public CSvgp
{
 public:
  Trainer(CKern* k, const CMatrix* X, const CMatrix* y, const CMatrix& Z, double beta)
    : CSvgp(k, X, y, Z, beta), step(0) {}
  double objectiveGradBatch(const vector<unsigned int>& batch, CMatrix& g) override
  {
    const double L = CSvgp::objectiveGradBatch(batch, g);
    for(unsigned int i = 0; i < getInducing()->getNumParams(); i++)  // Z fixed
      g.setVal(0.0, getKern()->getNumParams() + i);
    for(unsigned int i = 0; i < g.getCols(); i++)
      if(!std::isfinite(g.getVal(i)))
        throw ndlexceptions::Error("gradient is not finite");
    return L;
  }
  void afterBatchStep(const vector<unsigned int>& batch) override
  {
    setNatGradGamma(step++ < 200 ? 0.1 : 0.02);
    CSvgp::afterBatchStep(batch);
  }
  unsigned int step;
};

struct Fit { bool ok; vector<double> mu, var; double ell, noise; unsigned long singles; };

double klBetween(const Fit& a, const Fit& b)  // mean KL of predictive marginals, millinats
{
  double s = 0.0;
  for(size_t i = 0; i < a.mu.size(); i++)
    s += 0.5 * (log(b.var[i] / a.var[i])
                + (a.var[i] + (a.mu[i] - b.mu[i]) * (a.mu[i] - b.mu[i])) / b.var[i] - 1.0);
  return 1e3 * s / a.mu.size();
}

int svgp(const string& problem, double sd, double jitter, unsigned int seeds, unsigned int steps)
{
  const unsigned int N = 50000, Ns = 1000, B = 1000, F = 1000;
  const bool one = problem == "1d";
  const unsigned int q = one ? 1 : 2, M = one ? 60 : 100;
  const double ell = one ? 0.05 : 0.3;
  std::mt19937_64 r(5);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::normal_distribution<double> g(0.0, 1.0);
  CMatrix X(N, q), Y(N, 1), Z(M, q), Xs(Ns, q);
  vector<double> W(F * q), b(F), w(F);
  for(double& v : W) v = g(r) / ell;
  for(double& v : b) v = 2 * M_PI * u(r);
  for(double& v : w) v = g(r) * sqrt(2.0 / F);
  for(unsigned int i = 0; i < N; i++)  // random-feature draw from an RBF GP
  {
    double f = 0.0;
    for(unsigned int d = 0; d < q; d++) X.setVal(u(r), i, d);
    for(unsigned int k = 0; k < F; k++)
    {
      double a = b[k];
      for(unsigned int d = 0; d < q; d++) a += X.getVal(i, d) * W[k + d * F];
      f += w[k] * cos(a);
    }
    Y.setVal(f + sd * g(r), i, 0);
  }
  for(unsigned int i = 0; i < Ns; i++)
    for(unsigned int d = 0; d < q; d++) Xs.setVal(u(r), i, d);
  for(unsigned int i = 0; i < M; i++)
    if(one) Z.setVal(i / 59.0, i, 0);
    else { Z.setVal((i / 10) / 9.0, i, 0); Z.setVal((i % 10) / 9.0, i, 1); }
  setDims(M, q);

  auto fit = [&](const Policy& c, bool lq, unsigned int seed) {
    Fit f;
    f.ok = false;
    f.singles = 0;
    apply(c);
    clearCounts();
    try
    {
      StageKern<RbfTraits> kern(X);
      kern.jitter = jitter;
      // Start 0.3 above the truth in each log parameter.
      kern.setParam(RbfTraits::p0(ell * exp(0.3)), 0);
      kern.setParam(exp(0.3), 1);
      Trainer m(&kern, &X, &Y, Z, exp(-0.3) / (sd * sd));
      m.setLazyFullData(true);
      m.updateKernelMatrices();
      m.setNatGradLinalgMode(lq ? CSvgp::NatGradLQ : CSvgp::NatGradGram);
      m.setNatGradGamma(0.1);
      // One step on q(v) first, as in the prototype. From the prior, the first gradient is so
      // large that Adam's second moment then holds the kernel parameters and noise still.
      vector<unsigned int> first(B);
      for(unsigned int i = 0; i < B; i++) first[i] = i;
      m.naturalGradientStep(0.1, first);
      CAdam adam(0.02);
      adam.setLearningRateSchedule(exp(log(0.05) / steps));
      adam.setBatchSize(B);
      adam.setMaxIters(steps);
      adam.setSeed(seed);
      adam.maximise(m);
      for(int s = 0; s < NSTAGE; s++) f.singles += st.singleCalls[s];
      apply(DOUBLE);  // predict in double
      m.updateKernelMatrices();
      CMatrix mu(Ns, 1), v(Ns, 1);
      m.predictiveMeanVar(mu, v, Xs);
      f.mu.assign(mu.getVals(), mu.getVals() + Ns);
      f.var.assign(v.getVals(), v.getVals() + Ns);
      f.ell = RbfTraits::ell(kern.getParam(0));
      f.noise = 1.0 / m.getBeta();
      f.ok = true;
      for(unsigned int i = 0; i < Ns; i++)
        f.ok = f.ok && std::isfinite(f.mu[i]) && f.var[i] > 0.0;
    }
    catch(ndlexceptions::Error&) {}
    apply(DOUBLE);
    return f;
  };

  const Policy run[] = {{"solve", false, true, false, false},
                        {"solve+product", false, true, true, false},
                        {"kernel+solve+product", true, true, true, false},
                        {"all", true, true, true, true}};
  for(int lq = 0; lq < 2; lq++)
  {
    vector<Fit> base;
    for(unsigned int s = 1; s <= seeds + 1; s++)
      base.push_back(fit(DOUBLE, lq, s));
    printf("SVGP problem=%s sd=%g jitter=%g natgrad=%s stages=double", problem.c_str(), sd, jitter,
           lq ? "lq" : "gram");
    for(unsigned int s = 0; s < seeds; s++)  // the yardstick: the next seed's minibatches
      if(base[s].ok && base[s + 1].ok) printf(" %.3g", klBetween(base[s], base[s + 1]));
      else printf(" fail");
    printf(" ell_ratio=%.3f noise_ratio=%.3f\n", base[0].ok ? base[0].ell / ell : NAN,
           base[0].ok ? base[0].noise / (sd * sd) : NAN);
    for(const Policy& c : run)
    {
      printf("SVGP problem=%s sd=%g jitter=%g natgrad=%s stages=%s", problem.c_str(), sd, jitter,
             lq ? "lq" : "gram", c.name);
      unsigned long singles = 0;
      for(unsigned int s = 0; s < seeds; s++)
      {
        const Fit f = fit(c, lq, s + 1);
        singles = std::max(singles, f.singles);
        if(f.ok && base[s].ok) printf(" %.3g", klBetween(base[s], f));
        else printf(" fail");
      }
      printf(" single_calls=%lu\n", singles);
      fflush(stdout);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  // OpenBLAS and OpenMP read these when they load, so set them and start again.
  if(!getenv("GPC_PREC_CHILD"))
  {
    setenv("OPENBLAS_NUM_THREADS", "1", 1);
    setenv("OMP_NUM_THREADS", "1", 1);
    setenv("GPC_PREC_CHILD", "1", 1);
    execvp(argv[0], argv);
  }
  openblas_set_num_threads(1);
  const string cmd = argc > 1 ? argv[1] : "";
  try
  {
    if(cmd == "check") return check() ? 1 : 0;
    if(cmd == "speed") return speed(argc > 2 ? atoi(argv[2]) : 2);
    if(cmd == "accuracy") return accuracy() ? 1 : 0;
    if(cmd == "svgp" && argc == 7)
      return svgp(argv[2], atof(argv[3]), atof(argv[4]), atoi(argv[5]), atoi(argv[6]));
  }
  catch(ndlexceptions::Error& e)
  {
    fprintf(stderr, "benchPrecision: %s\n", e.getMessage().c_str());
    return 2;
  }
  fprintf(stderr, "usage: benchPrecision check | speed [passes] | accuracy | "
                  "svgp 1d|2d sd jitter seeds steps\n");
  return 2;
}
