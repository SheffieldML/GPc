// CIP-0067 Phase 4: the start, one-off Z, step decay and lower jitter beyond the
// Phase 0 cases. Uses the library functions, with CSvgp's natural-gradient step by LQ.
//
//   phase4_eval problem seed [steps [M [arm]]]
//
// M overrides the most inducing points allowed; arm runs only arms whose name contains it.
//
// problem: rbf1 (1-D, noise sd 0.1), low1 (1-D, noise sd 0.01), ard5 (5 inputs, 2
// matter), mat2 (2-D Matern 3/2), probit2 (2-D binary labels).
// Prints, for each arm, the excess test loss over the true function and noise, in
// millinats per test point, the final ELBO and the CPU seconds.
#include "CAdam.h"
#include "CGp.h"
#include "CNoise.h"
#include "CSvgp.h"
#include "CSvgpStart.h"
#include "ndlexceptions.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <random>
#include <string>
#include <vector>
using namespace std;

struct Problem {
  string kern;
  unsigned int q, M;
  double noiseSd;
  bool probit;
  vector<double> ell;
};

static double phi(double z) { return 0.5 * erfc(-z / sqrt(2.0)); }

class Model : public CSvgp
{
 public:
  Model(CKern* k, const CMatrix* X, const CMatrix* y, const CMatrix& Z, double beta, bool fix)
    : CSvgp(k, X, y, Z, beta), fixZ(fix) {}
  double objectiveGradBatch(const vector<unsigned int>& b, CMatrix& g) override
  {
    const double L = CSvgp::objectiveGradBatch(b, g);
    for(unsigned int i = 0; fixZ && i < getInducing()->getNumParams(); i++)
      g.setVal(0.0, getKern()->getNumParams() + i);
    return L;
  }
  bool fixZ;
};

int main(int argc, char** argv)
{
  if(argc < 3)
    return 2;
  const string name = argv[1];
  const unsigned int seed = atoi(argv[2]), steps = argc > 3 ? atoi(argv[3]) : 1000;
  const unsigned int N = 20000, Ns = 2000, B = 500, F = 1000;
  Problem p;
  if(name == "rbf1") p = {"rbf", 1, 60, 0.1, false, {0.05}};
  else if(name == "low1") p = {"rbf", 1, 60, 0.01, false, {0.05}};
  else if(name == "ard5") p = {"rbfard", 5, 150, 0.2, false, {0.3, 0.5, 1e6, 1e6, 1e6}};
  else if(name == "mat2") p = {"matern32", 2, 150, 0.2, false, {0.3, 0.3}};
  else if(name == "probit2") p = {"rbf", 2, 100, 0.0, true, {0.2, 0.2}};
  else return 2;

  if(argc > 4) p.M = atoi(argv[4]);
  const string only = argc > 5 ? argv[5] : "";

  // Random-feature draw; Student-t frequencies with 3 degrees of freedom give Matern 3/2.
  mt19937_64 rng(1000 + seed);
  normal_distribution<double> nd;
  uniform_real_distribution<double> ud;
  CMatrix X(N, p.q), Y(N, 1), Xs(Ns, p.q), fs(Ns, 1, 0.0), ys(Ns, 1), f(N, 1, 0.0);
  for(unsigned int j = 0; j < p.q; j++)
  {
    for(unsigned int i = 0; i < N; i++) X.setVal(ud(rng), i, j);
    for(unsigned int i = 0; i < Ns; i++) Xs.setVal(ud(rng), i, j);
  }
  const double var = p.probit ? 4.0 : 1.0;
  for(unsigned int k = 0; k < F; k++)
  {
    double s = 1.0;
    if(p.kern == "matern32")
    {
      const double a = nd(rng), b = nd(rng), c = nd(rng);
      s = 1.0 / sqrt((a * a + b * b + c * c) / 3.0);
    }
    vector<double> w(p.q);
    for(unsigned int j = 0; j < p.q; j++) w[j] = s * nd(rng) / p.ell[j];
    const double b = 2 * M_PI * ud(rng), a = nd(rng) * sqrt(2 * var / F);
    for(int t = 0; t < 2; t++)
    {
      const CMatrix& Q = t ? Xs : X;
      CMatrix& g = t ? fs : f;
      for(unsigned int i = 0; i < Q.getRows(); i++)
      {
        double u = b;
        for(unsigned int j = 0; j < p.q; j++) u += w[j] * Q.getVal(i, j);
        g.setVal(g.getVal(i) + a * cos(u), i);
      }
    }
  }
  double mean = 0.0;
  for(unsigned int i = 0; i < N && !p.probit; i++) mean += f.getVal(i) / N;
  for(unsigned int i = 0; i < N; i++)
    Y.setVal(p.probit ? (ud(rng) < phi(f.getVal(i)) ? 1.0 : -1.0)
                      : f.getVal(i) - mean + p.noiseSd * nd(rng), i);
  for(unsigned int i = 0; i < Ns; i++)
    ys.setVal(p.probit ? (ud(rng) < phi(fs.getVal(i)) ? 1.0 : -1.0)
                       : fs.getVal(i) - mean + p.noiseSd * nd(rng), i);

  // Latent mean and variance in, excess loss out.
  auto excess = [&](const CMatrix& mu, const CMatrix& v, double noise)
  {
    double L = 0.0;
    for(unsigned int i = 0; i < Ns; i++)
    {
      const double y = ys.getVal(i);
      if(p.probit)
        L += log(max(phi(y * fs.getVal(i)), 1e-300))
          - log(max(phi(y * mu.getVal(i) / sqrt(1 + v.getVal(i))), 1e-300));
      else
      {
        const double s = v.getVal(i) + noise, n0 = p.noiseSd * p.noiseSd;
        const double r = y - mu.getVal(i), r0 = y - fs.getVal(i) + mean;
        L += 0.5 * (log(s / n0) + r * r / s - r0 * r0 / n0);
      }
    }
    return 1e3 * L / Ns;
  };

  auto makeKern = [&]() -> CKern*
  {
    CKern* k = 0;
    if(p.kern == "rbf") k = new CRbfKern(p.q);
    else if(p.kern == "rbfard") k = new CRbfardKern(p.q);
    else k = new CMatern32Kern(p.q);
    k->setInitParam();
    return k;
  };
  // Starting parameters, shared by the arms that use them.
  unique_ptr<CKern> k0(makeKern());
  clock_t t = clock();
  double noise0;
  if(p.probit)
  {
    // The variogram of the labels gives a lengthscale; the latent variance is set to 1.
    const CVariogramFit fit = fitVariogram(X, Y, seed);
    setKernStart(*k0, 1.0, fit.lengthscale);
    noise0 = 1.0;
  }
  else
    noise0 = startSvgpKern(*k0, X, Y, 1000, seed);
  const double startSec = double(clock() - t) / CLOCKS_PER_SEC;
  printf("%s seed %u start: lengthscale %.3g noise %.3g, %.1f s\n", name.c_str(), seed,
         kernLengthscale(*k0), noise0, startSec);

  struct Arm { const char* name; bool start, pivot, fixZ; double g, gEnd, jit; };
  const Arm arms[] = {
    {"defaults", false, false, false, 0.5, 0, 1e-6},
    {"defaults, decay", false, false, false, 0.1, 0.01, 1e-6},
    {"start", true, false, false, 0.5, 0, 1e-6},
    {"start, decay", true, false, false, 0.1, 0.01, 1e-6},
    {"start, pivot, decay", true, true, false, 0.1, 0.01, 1e-6},
    {"  same, Z fixed", true, true, true, 0.1, 0.01, 1e-6},
    {"  same, jitter 1e-8", true, true, false, 0.1, 0.01, 1e-8},
    {"grid Z fixed, 1e-6", true, false, true, 0.1, 0.01, 1e-6},
    {"grid Z fixed, 1e-8", true, false, true, 0.1, 0.01, 1e-8}};
  for(const Arm& a : arms)
  {
    const bool grid = string(a.name).compare(0, 4, "grid") == 0;
    if((grid && p.q != 1) || string(a.name).find(only) == string::npos)
      continue;
    try
    {
      t = clock();
      unique_ptr<CKern> k(a.start ? k0->clone() : makeKern());
      CMatrix Z(p.M, p.q);
      if(a.pivot)
      {
        const vector<unsigned int> r = selectInducing(*k, X, p.M, 1e-6, seed);
        Z.resize(r.size(), p.q);
        for(unsigned int m = 0; m < r.size(); m++) Z.copyRowRow(m, X, r[m]);
      }
      else
        for(unsigned int m = 0; m < p.M; m++)
          for(unsigned int j = 0; j < p.q; j++)
            Z.setVal(grid ? m / (p.M - 1.0) : X.getVal(m, j), m, j);
      Model m(k.get(), &X, &Y, Z, a.start ? 1.0 / noise0 : (p.probit ? 1.0 : 100.0), a.fixZ);
      CProbitNoise lik(&Y);
      if(p.probit) m.setLikelihood(&lik);
      if(a.jit != 1e-6) m.setJitterStart(a.jit);
      m.setNatGradLinalgMode(CSvgp::NatGradLQ);
      m.setNatGradGamma(a.g);
      if(a.gEnd > 0) m.setNatGradDecay(a.gEnd, steps);
      CAdam adam(0.02);
      adam.setLearningRateSchedule(pow(0.1, 1.0 / steps));
      adam.setBatchSize(B);
      adam.setMaxIters(steps);
      adam.setSeed(seed);
      adam.maximise(m);
      const double sec = double(clock() - t) / CLOCKS_PER_SEC + (a.start ? startSec : 0);
      CMatrix mu(Ns, 1), v(Ns, 1);
      m.latentMeanVar(mu, v, Xs);
      if(p.probit)  // CProbitNoise adds its own bias to f
        for(unsigned int i = 0; i < Ns; i++) mu.setVal(mu.getVal(i) + lik.getBiasVal(0), i);
      printf("%s seed %u %-22s M %3u excess %9.2f elbo %12.1f l %.3g sec %5.1f\n", name.c_str(), seed,
             a.name, m.getNumInducing(), excess(mu, v, 1.0 / m.getBeta()), m.elbo(),
             kernLengthscale(*k), sec);
    }
    catch(ndlexceptions::Error& e)
    {
      printf("%s seed %u %-22s FAILED %s\n", name.c_str(), seed, a.name, e.getMessage().c_str());
    }
    fflush(stdout);
  }
  return 0;
}
