// CIP-0067 Phase 0: train the unmodified CSvgp with fixed Z and report the
// conditioning of K_uu. Driven by phase0_baseline.py.
//
// phase0_svgp dir N q M Ns ell var noise steps batch lr decay gamma lq seed gdecay
// gdecay multiplies gamma after each step. Reads X, Y, Z, Xs (column-major doubles) from dir; writes mu, s2 there.
// Prints: ell var noise seconds steps_with_jitter max_jitter max_cond elbo
#include "CAdam.h"
#include "CKern.h"
#include "CSvgp.h"
#include "lapack.h"
#include "ndlexceptions.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using std::string;
typedef std::chrono::steady_clock Clock;

static void load(CMatrix& A, const string& path)
{
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char*>(A.getVals()),
          sizeof(double) * A.getRows() * A.getCols());
  if(!in)
  {
    std::cerr << "cannot read " << path << std::endl;
    std::exit(2);
  }
}

static void save(const CMatrix& A, const string& path)
{
  std::ofstream out(path, std::ios::binary);
  for(unsigned int j = 0; j < A.getCols(); j++)
    for(unsigned int i = 0; i < A.getRows(); i++)
    {
      const double v = A.getVal(i, j);
      out.write(reinterpret_cast<const char*>(&v), sizeof(double));
    }
}

class FixedZ : public CSvgp
{
 public:
  FixedZ(CKern* k, const CMatrix* X, const CMatrix* y, const CMatrix& Z, double beta)
    : CSvgp(k, X, y, Z, beta), jitterSteps(0), maxJitter(0.0), maxCond(0.0),
      diagSeconds(0.0), gammaDecay(1.0), step(0) {}

  double objectiveGradBatch(const vector<unsigned int>& batch, CMatrix& g) override
  {
    const double L = CSvgp::objectiveGradBatch(batch, g);
    const unsigned int k = getKern()->getNumParams();
    const unsigned int nz = getInducing()->getNumParams();
    for(unsigned int i = 0; i < nz; i++)
      g.setVal(0.0, k + i);
    return L;
  }

  void afterBatchStep(const vector<unsigned int>& batch) override
  {
    CSvgp::afterBatchStep(batch);
    setNatGradGamma(getNatGradGamma() * gammaDecay);
    const Clock::time_point t = Clock::now();
    diagnose();
    diagSeconds += std::chrono::duration<double>(Clock::now() - t).count();
  }

  // Repeat the factorisation CSvgp makes and see whether it changed K_uu.
  void diagnose()
  {
    const unsigned int M = getNumInducing();
    CMatrix K(M, M);
    getInducing()->computeKuu(K, *getKern());
    K.setSymmetric(true);
    if(step % 25 == 0)
    {
      vector<double> a(M * M), w(M), work(8 * M);
      for(unsigned int j = 0; j < M; j++)
        for(unsigned int i = 0; i < M; i++)
          a[i + j * M] = K.getVal(i, j);
      const int n = M, lwork = 8 * M;
      int info = 0;
      dsyev_("N", "U", n, a.data(), n, w.data(), work.data(), lwork, info);
      const double c = w[0] > 0.0 ? w[M - 1] / w[0] : INFINITY;
      if(c > maxCond)
        maxCond = c;
    }
    const double d0 = K.getVal(0, 0);
    CMatrix U(M, M);
    U.jitChol(K);
    const double added = K.getVal(0, 0) - d0;
    if(added > 0.0)
      jitterSteps++;
    if(added > maxJitter)
      maxJitter = added;
    step++;
  }

  unsigned int jitterSteps;
  double maxJitter, maxCond, diagSeconds, gammaDecay;
  unsigned int step;
};

int main(int argc, char** argv)
{
  if(argc != 17)
  {
    std::cerr << "usage: see phase0_svgp.cpp" << std::endl;
    return 2;
  }
  const string dir = argv[1];
  const unsigned int N = atoi(argv[2]), q = atoi(argv[3]), M = atoi(argv[4]),
    Ns = atoi(argv[5]);
  const double ell = atof(argv[6]), var = atof(argv[7]), noise = atof(argv[8]);
  const unsigned int steps = atoi(argv[9]), B = atoi(argv[10]);
  CMatrix X(N, q), Y(N, 1), Z(M, q), Xs(Ns, q);
  load(X, dir + "/X");
  load(Y, dir + "/Y");
  load(Z, dir + "/Z");
  load(Xs, dir + "/Xs");
  try
  {
    CRbfKern kern(X);
    kern.setParam(1.0 / (ell * ell), 0);
    kern.setParam(var, 1);
    const Clock::time_point t0 = Clock::now();
    FixedZ model(&kern, &X, &Y, Z, 1.0 / noise);
    model.setLazyFullData(true);
    model.updateKernelMatrices();
    model.setNatGradGamma(atof(argv[13]));
    model.setNatGradLinalgMode(atoi(argv[14]) ? CSvgp::NatGradLQ : CSvgp::NatGradGram);
    model.gammaDecay = atof(argv[16]);
    CAdam adam(atof(argv[11]));
    adam.setLearningRateSchedule(atof(argv[12]));
    adam.setBatchSize(B);
    adam.setMaxIters(steps);
    adam.setSeed(atoi(argv[15]));
    adam.maximise(model);
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count()
      - model.diagSeconds;
    CMatrix mu(Ns, 1), s2(Ns, 1);
    model.predictiveMeanVar(mu, s2, Xs);
    save(mu, dir + "/mu");
    save(s2, dir + "/s2");
    printf("RESULT %.10g %.10g %.10g %.4f %u %.3g %.3g %.6f\n",
           1.0 / sqrt(kern.getParam(0)), kern.getParam(1), 1.0 / model.getBeta(), sec,
           model.jitterSteps, model.maxJitter, model.maxCond, model.elbo());
  }
  catch(ndlexceptions::Error& e)
  {
    printf("FAILED %s\n", e.getMessage().c_str());
    return 1;
  }
  return 0;
}
