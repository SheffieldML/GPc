/* CIP-0057: whitened joint HMC target verification.
   1. Finite-difference grads for η and θ on a tiny probit design.
   2. Sparse / block / EP / scale / optimise-X / free-mean refusals.
   3. Seed reproducibility of a short CHmc chain.
   4. Rejection restores parameters.
   5. Conditional @ held θ: whitened HMC vs analytic Gaussian and vs ESS (probit).
   6. Free likelihood.variance FD, recoverFFromParams shapes, mean, non-finite. */
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include "CWhitenedJointTarget.h"
#include "CEss.h"
#include "CHmc.h"
#include "CGp.h"
#include "CKern.h"
#include "CNoise.h"
#include "CMean.h"
#include "CDist.h"
#include "CMatrix.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

int checkClose(const string& what, double a, double b, double tol)
{
  if(!(fabs(a - b) <= tol))
  {
    cout << "FAIL " << what << ": " << a << " vs " << b << " (tol " << tol << ")" << endl;
    return 1;
  }
  cout << "PASS " << what << ": " << a << " vs " << b << endl;
  return 0;
}

double effectiveSampleSize(const vector<double>& x)
{
  const size_t n = x.size();
  double mean = 0.0;
  for(size_t i = 0; i < n; i++) mean += x[i];
  mean /= (double)n;
  double c0 = 0.0;
  for(size_t i = 0; i < n; i++) c0 += (x[i] - mean) * (x[i] - mean);
  c0 /= (double)n;
  if(!(c0 > 0.0))
    return (double)n;
  double tau = 1.0;
  for(size_t lag = 1; lag < n / 2; lag++)
  {
    double c = 0.0;
    for(size_t i = 0; i + lag < n; i++)
      c += (x[i] - mean) * (x[i + lag] - mean);
    c /= (double)n;
    const double rho = c / c0;
    if(rho <= 0.0) break;
    tau += 2.0 * rho;
  }
  return (double)n / tau;
}

int checkMoment(const string& what, double estimate, double truth, double se)
{
  if(fabs(estimate - truth) > 4.5 * se)
  {
    cout << "FAIL " << what << ": estimate " << estimate << " truth " << truth
         << " (4.5 se = " << 4.5 * se << ")" << endl;
    return 1;
  }
  cout << "PASS " << what << ": " << estimate << " vs " << truth
       << " (se " << se << ")" << endl;
  return 0;
}

void sampleMoments(const CMatrix& S, unsigned int dim,
                   double& mean, double& var, double& essN)
{
  vector<double> x(S.getRows());
  mean = 0.0;
  for(unsigned int i = 0; i < S.getRows(); i++)
  {
    x[i] = S.getVal(i, dim);
    mean += x[i];
  }
  mean /= (double)S.getRows();
  var = 0.0;
  for(unsigned int i = 0; i < S.getRows(); i++)
    var += (x[i] - mean) * (x[i] - mean);
  var /= (double)S.getRows();
  essN = effectiveSampleSize(x);
}

} // namespace

int main()
{
  int fail = 0;

  // 1. FD gradients on N=2 Bernoulli–probit, RBF with priors.
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(-0.4, 0); X.setVal(0.7, 1);
    Y.setVal(1.0, 0); Y.setVal(0.0, 1);
    CRbfKern kern(X);
    kern.setVariance(1.1);
    kern.setInverseWidth(0.8);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
    {
      CGammaDist* kp = new CGammaDist();
      kp->setParam(2.0, 0);
      kp->setParam(1.5, 1);
      kern.addPrior(kp, j);
    }
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    CWhitenedJointTarget target(gp);

    CMatrix p(1, target.getOptNumParams());
    target.getOptParams(p);
    // Nudge η away from the prior-mean init so grads are non-trivial.
    for(unsigned int i = 0; i < N; i++)
      p.setVal(p.getVal(i) + 0.15 * (i == 0 ? 1.0 : -0.7), i);
    target.setOptParams(p);

    CMatrix g(1, target.getOptNumParams());
    const double E = target.computeObjectiveGradParams(g);
    if(!isfinite(E))
    {
      cout << "FAIL objective not finite at FD point" << endl;
      fail++;
    }
    else
    {
      const double h = 1e-5;
      for(unsigned int j = 0; j < target.getOptNumParams(); j++)
      {
        CMatrix pp(p), pm(p);
        pp.setVal(p.getVal(j) + h, j);
        pm.setVal(p.getVal(j) - h, j);
        target.setOptParams(pp);
        const double Ep = target.computeObjectiveVal();
        target.setOptParams(pm);
        const double Em = target.computeObjectiveVal();
        target.setOptParams(p);
        const double fd = 0.5 * (Ep - Em) / h;
        const double tol = 5e-4 * (1.0 + fabs(g.getVal(j)));
        fail += checkClose("FD grad idx " + ndlstrutil::itoa((int)j),
                           g.getVal(j), fd, tol);
      }
    }
  }

  // 2. Refuse sparse / block / multi-output / EP / optimise-X / scale / free mean.
  {
    auto expectRefuse = [&](const string& label, CGp& model, const string& needle) {
      bool threw = false;
      string msg;
      try { CWhitenedJointTarget t(model); }
      catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
      if(!threw || msg.find(needle) == string::npos)
      {
        cout << "FAIL expected " << label << " refusal containing '" << needle
             << "', got '" << msg << "'" << endl;
        fail++;
      }
      else
        cout << "PASS refuse " << label << endl;
    };

    CMatrix X(3, 1), Y(3, 1);
    for(unsigned int i = 0; i < 3; i++)
    {
      X.setVal(0.3 * i, i);
      Y.setVal((i % 2 == 0) ? 1.0 : 0.0, i);
    }
    CRbfKern kern(X);
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp sparse(&kern, &noise, &X, CGp::DTC, 2, 0);
    CMatrix Xu(2, 1);
    Xu.setVal(0.0, 0); Xu.setVal(0.6, 1);
    sparse.setInducingVals(Xu);
    expectRefuse("sparse DTC", sparse, "FTC");

    CMatrix Yoh(3, 2);
    Yoh.zeros();
    Yoh.setVal(1.0, 0, 0); Yoh.setVal(1.0, 1, 1); Yoh.setVal(1.0, 2, 0);
    CSoftmaxNoise sm(&Yoh, 2, 64, 3);
    CRbfKern kernSm(X);
    CGp blockGp(&kernSm, &sm, &X, CGp::FTC, 0, 0);
    expectRefuse("block softmax", blockGp, "block");

    CMatrix Y2(3, 2);
    for(unsigned int i = 0; i < 3; i++)
    {
      Y2.setVal(0.1 * i, i, 0);
      Y2.setVal(-0.2 * i, i, 1);
    }
    CGaussianNoise noise2(&Y2);
    noise2.setVariance(0.2);
    CRbfKern kern2(X);
    CGp multi(&kern2, &noise2, &X, CGp::FTC, 0, 0);
    expectRefuse("multi-output", multi, "single-output");

    CGp epGp(&kern, &noise, &X, CGp::FTC, 0, 0);
    epGp.setEpInference(true);
    expectRefuse("EP", epGp, "EP");

    CMatrix Yg(3, 1);
    for(unsigned int i = 0; i < 3; i++)
      Yg.setVal(0.2 * i - 0.1, i);
    CGaussianNoise gn(&Yg);
    gn.setVariance(0.3);
    CRbfKern kernG(X);
    CGp ox(&kernG, &gn, &X, CGp::FTC, 0, 0);
    ox.fixLikelihoodVariance(true);
    ox.setOptimiseX(true);
    expectRefuse("optimise-X", ox, "optimising X");

    CGp scaleGp(&kernG, &gn, &X, CGp::FTC, 0, 0);
    scaleGp.fixLikelihoodVariance(true);
    scaleGp.setOutputScaleLearnt(true);
    expectRefuse("learnt scales", scaleGp, "output scales");

    CGp meanGp(&kernG, &gn, &X, CGp::FTC, 0, 0);
    meanGp.fixLikelihoodVariance(true);
    CConstantMean cmean(1, 1, 0.1);
    meanGp.setMean(cmean);
    expectRefuse("free mean", meanGp, "sampledParams");
  }

  // 3. Seed reproducibility of a short HMC chain (separate kern/noise so the
  // first chain cannot mutate the second model's hyperparameters).
  {
    const unsigned int N = 3;
    CMatrix X(N, 1), Y(N, 1);
    for(unsigned int i = 0; i < N; i++)
    {
      X.setVal(-0.5 + 0.5 * i, i);
      Y.setVal((i % 2 == 0) ? 1.0 : 0.0, i);
    }
    CRbfKern kern1(X), kern2(X);
    kern1.setVariance(1.0); kern1.setInverseWidth(1.2);
    kern2.setVariance(1.0); kern2.setInverseWidth(1.2);
    for(unsigned int j = 0; j < kern1.getNumParams(); j++)
    {
      CGammaDist* kp1 = new CGammaDist();
      kp1->setParam(2.0, 0); kp1->setParam(2.0, 1);
      kern1.addPrior(kp1, j);
      CGammaDist* kp2 = new CGammaDist();
      kp2->setParam(2.0, 0); kp2->setParam(2.0, 1);
      kern2.addPrior(kp2, j);
    }
    CProbitNoise noise1(&Y), noise2(&Y);
    noise1.setGpyMode(true);
    noise2.setGpyMode(true);
    CGp gp1(&kern1, &noise1, &X, CGp::FTC, 0, 0);
    CGp gp2(&kern2, &noise2, &X, CGp::FTC, 0, 0);
    CWhitenedJointTarget t1(gp1);
    CWhitenedJointTarget t2(gp2);
    CMatrix p0(1, t1.getOptNumParams());
    t1.getOptParams(p0);
    t2.setOptParams(p0);

    CHmc h1(t1, t1, 42);
    h1.setStepSize(0.05);
    h1.setNumLeapfrog(4);
    CMatrix S1, L1;
    h1.sample(12, S1, L1);
    CHmc h2(t2, t2, 42);
    h2.setStepSize(0.05);
    h2.setNumLeapfrog(4);
    CMatrix S2, L2;
    h2.sample(12, S2, L2);
    bool match = S1.dimensionsMatch(S2) && L1.dimensionsMatch(L2);
    if(match)
    {
      for(unsigned int i = 0; i < S1.getRows() && match; i++)
      {
        if(fabs(L1.getVal(i) - L2.getVal(i)) > 0.0)
          match = false;
        for(unsigned int j = 0; j < S1.getCols(); j++)
          if(fabs(S1.getVal(i, j) - S2.getVal(i, j)) > 0.0)
            match = false;
      }
    }
    if(!match)
    {
      cout << "FAIL seed reproducibility" << endl;
      fail++;
    }
    else
      cout << "PASS seed reproducibility (12 draws)" << endl;
  }

  // 4. Rejection restores joint parameters.
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(0.0, 0); X.setVal(1.0, 1);
    Y.setVal(1.0, 0); Y.setVal(0.0, 1);
    CRbfKern kern(X);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
    {
      CGammaDist* kp = new CGammaDist();
      kp->setParam(1.5, 0);
      kp->setParam(1.0, 1);
      kern.addPrior(kp, j);
    }
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    CWhitenedJointTarget target(gp);
    CHmc hmc(target, target, 99);
    hmc.setStepSize(2.5); // intentionally large → many rejects
    hmc.setNumLeapfrog(3);
    unsigned int rejected = 0;
    bool restored = true;
    for(unsigned int k = 0; k < 25; k++)
    {
      CMatrix pre(1, target.getOptNumParams());
      target.getOptParams(pre);
      if(!hmc.step())
      {
        rejected++;
        CMatrix after(1, target.getOptNumParams());
        target.getOptParams(after);
        for(unsigned int j = 0; j < pre.getCols(); j++)
          if(fabs(after.getVal(j) - pre.getVal(j)) > 0.0)
            restored = false;
      }
    }
    if(rejected == 0 || !restored)
    {
      cout << "FAIL rejection restore (rejected " << rejected
           << ", restored " << restored << ")" << endl;
      fail++;
    }
    else
      cout << "PASS rejection restores parameters (" << rejected << " rejects)" << endl;
  }

  // 5a. Gaussian conditional @ held θ: whitened HMC (η only) vs analytic posterior.
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(0.0, 0); X.setVal(1.0, 1);
    Y.setVal(0.5, 0); Y.setVal(-1.0, 1);
    CRbfKern kern(X);
    kern.setVariance(1.5);
    kern.setInverseWidth(0.8);
    CGaussianNoise noise(&Y);
    noise.setVariance(0.25);
    noise.setBiasVal(0.0, 0);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    gp.fixLikelihoodVariance(true);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
      gp.fixKernParam(j);

    // Analytic p(f|y,θ): Precision = K^{-1} + σ^{-2} I.
    CMatrix K(N, N);
    kern.compute(K, X);
    K.setSymmetric(true);
    CMatrix Kinv(N, N);
    const double a = K.getVal(0, 0), b = K.getVal(1, 1), c = K.getVal(0, 1);
    const double det = a * b - c * c;
    Kinv.setVal(b / det, 0, 0); Kinv.setVal(-c / det, 0, 1);
    Kinv.setVal(-c / det, 1, 0); Kinv.setVal(a / det, 1, 1);
    const double prec = 1.0 / 0.25;
    CMatrix Sigma(N, N), mu(N, 1);
    CMatrix P(N, N);
    for(unsigned int i = 0; i < N; i++)
      for(unsigned int j = 0; j < N; j++)
        P.setVal(Kinv.getVal(i, j) + (i == j ? prec : 0.0), i, j);
    const double pdet = P.getVal(0, 0) * P.getVal(1, 1) - P.getVal(0, 1) * P.getVal(1, 0);
    Sigma.setVal(P.getVal(1, 1) / pdet, 0, 0);
    Sigma.setVal(-P.getVal(0, 1) / pdet, 0, 1);
    Sigma.setVal(-P.getVal(1, 0) / pdet, 1, 0);
    Sigma.setVal(P.getVal(0, 0) / pdet, 1, 1);
    mu.setVal(prec * (Sigma.getVal(0, 0) * Y.getVal(0) + Sigma.getVal(0, 1) * Y.getVal(1)), 0);
    mu.setVal(prec * (Sigma.getVal(1, 0) * Y.getVal(0) + Sigma.getVal(1, 1) * Y.getVal(1)), 1);

    CWhitenedJointTarget target(gp);
    if(target.hyperDim() != 0 || target.getOptNumParams() != N)
    {
      cout << "FAIL expected η-only target, hyperDim=" << target.hyperDim()
           << " P=" << target.getOptNumParams() << endl;
      fail++;
    }
    else
    {
      CHmc hmc(target, target, 17);
      hmc.setStepSize(0.2);
      hmc.setNumLeapfrog(8);
      hmc.adaptStepSize(400);
      for(unsigned int i = 0; i < 400; i++)
        hmc.step();
      CMatrix Seta, lp;
      hmc.sample(5000, Seta, lp);
      CMatrix Sf(Seta.getRows(), N);
      CMatrix row(1, N), f(N, 1);
      for(unsigned int s = 0; s < Seta.getRows(); s++)
      {
        for(unsigned int j = 0; j < N; j++)
          row.setVal(Seta.getVal(s, j), j);
        target.recoverFFromParams(row, f);
        for(unsigned int j = 0; j < N; j++)
          Sf.setVal(f.getVal(j), s, j);
      }
      cout << "Gaussian conditional HMC accept " << hmc.acceptRate()
           << " step " << hmc.getStepSize() << endl;
      for(unsigned int d = 0; d < N; d++)
      {
        double m = 0.0, v = 0.0, essN = 0.0;
        sampleMoments(Sf, d, m, v, essN);
        fail += checkMoment("whitened|θ Gaussian mean dim " + ndlstrutil::itoa(d),
                            m, mu.getVal(d), sqrt(Sigma.getVal(d, d) / essN));
        vector<double> x2(Sf.getRows());
        for(unsigned int i = 0; i < Sf.getRows(); i++)
          x2[i] = (Sf.getVal(i, d) - mu.getVal(d)) * (Sf.getVal(i, d) - mu.getVal(d));
        const double ess2 = effectiveSampleSize(x2);
        const double trueVar = Sigma.getVal(d, d);
        fail += checkMoment("whitened|θ Gaussian var dim " + ndlstrutil::itoa(d),
                            v, trueVar, sqrt(2.0 * trueVar * trueVar / ess2));
      }
    }
  }

  // 5b. Probit conditional @ held θ: ESS vs whitened HMC on recovered f.
  {
    const unsigned int N = 3;
    CMatrix X(N, 1), Y(N, 1);
    for(unsigned int i = 0; i < N; i++)
    {
      X.setVal(-0.6 + 0.6 * i, i);
      Y.setVal((i % 2 == 0) ? 1.0 : 0.0, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.2);
    kern.setInverseWidth(1.0);
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
      gp.fixKernParam(j);

    CMatrix U, mean, f0;
    gp.prepareEssPrior(U, mean, f0);
    CEss ess(U, Y, noise, &mean, 31);
    ess.setState(f0);
    for(unsigned int i = 0; i < 800; i++)
      ess.step();
    CMatrix Sess, Lless;
    ess.sample(6000, Sess, Lless);

    CWhitenedJointTarget target(gp);
    target.setFreezeHyper(true);
    CHmc hmc(target, target, 37);
    hmc.setStepSize(0.15);
    hmc.setNumLeapfrog(6);
    hmc.adaptStepSize(500);
    for(unsigned int i = 0; i < 500; i++)
      hmc.step();
    CMatrix Seta, lp;
    hmc.sample(6000, Seta, lp);
    CMatrix Shmc(Seta.getRows(), N);
    CMatrix row(1, N), f(N, 1);
    for(unsigned int s = 0; s < Seta.getRows(); s++)
    {
      for(unsigned int j = 0; j < N; j++)
        row.setVal(Seta.getVal(s, j), j);
      target.recoverFFromParams(row, f);
      for(unsigned int j = 0; j < N; j++)
        Shmc.setVal(f.getVal(j), s, j);
    }
    cout << "Probit conditional HMC accept " << hmc.acceptRate()
         << " step " << hmc.getStepSize() << endl;

    for(unsigned int d = 0; d < N; d++)
    {
      double mEss = 0.0, vEss = 0.0, essEss = 0.0;
      double mHmc = 0.0, vHmc = 0.0, essHmc = 0.0;
      sampleMoments(Sess, d, mEss, vEss, essEss);
      sampleMoments(Shmc, d, mHmc, vHmc, essHmc);
      // Difference of means vs pooled Monte Carlo SE (ESS-scaled).
      const double seMean = sqrt(vEss / essEss + vHmc / essHmc);
      fail += checkMoment("ESS vs whitened mean dim " + ndlstrutil::itoa(d),
                          mHmc, mEss, seMean);
      // Variances: compare HMC var to ESS var with SE from HMC's ESS.
      const double seVar = sqrt(2.0 * vEss * vEss / essEss + 2.0 * vHmc * vHmc / essHmc);
      fail += checkMoment("ESS vs whitened var dim " + ndlstrutil::itoa(d),
                          vHmc, vEss, seVar);
    }
  }

  // 6a. Gaussian with free likelihood.variance: FD on full joint (η, kern, σ²).
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(-0.3, 0); X.setVal(0.5, 1);
    Y.setVal(0.4, 0); Y.setVal(-0.7, 1);
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(0.9);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
    {
      CGammaDist* kp = new CGammaDist();
      kp->setParam(2.0, 0);
      kp->setParam(1.5, 1);
      kern.addPrior(kp, j);
    }
    CGaussianNoise noise(&Y);
    noise.setVariance(0.35);
    noise.setBiasVal(0.05, 0);
    CGammaDist* vp = new CGammaDist();
    vp->setParam(2.0, 0);
    vp->setParam(2.0, 1);
    noise.addPrior(vp, noise.getNumParams() - 1);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    // Signal-only RBF; observation noise on likelihood.variance (CIP-0027).
    CIdentityMean id(1);
    gp.setMean(id);

    CWhitenedJointTarget target(gp);
    if(target.hyperDim() < 3)
    {
      cout << "FAIL expected free kern+variance hyperDim>=3, got "
           << target.hyperDim() << endl;
      fail++;
    }
    else
    {
      CMatrix p(1, target.getOptNumParams());
      target.getOptParams(p);
      for(unsigned int i = 0; i < N; i++)
        p.setVal(p.getVal(i) + 0.12 * (i == 0 ? 1.0 : -0.8), i);
      // Nudge unconstrained hypers slightly so FD is non-trivial.
      for(unsigned int j = N; j < p.getCols(); j++)
        p.setVal(p.getVal(j) + 0.05 * (j % 2 == 0 ? 1.0 : -1.0), j);
      target.setOptParams(p);

      CMatrix g(1, target.getOptNumParams());
      const double E = target.computeObjectiveGradParams(g);
      if(!isfinite(E))
      {
        cout << "FAIL free-variance objective not finite" << endl;
        fail++;
      }
      else
      {
        const double h = 1e-5;
        for(unsigned int j = 0; j < target.getOptNumParams(); j++)
        {
          CMatrix pp(p), pm(p);
          pp.setVal(p.getVal(j) + h, j);
          pm.setVal(p.getVal(j) - h, j);
          target.setOptParams(pp);
          const double Ep = target.computeObjectiveVal();
          target.setOptParams(pm);
          const double Em = target.computeObjectiveVal();
          target.setOptParams(p);
          const double fd = 0.5 * (Ep - Em) / h;
          const double tol = 5e-4 * (1.0 + fabs(g.getVal(j)));
          fail += checkClose("FD free-σ² grad idx " + ndlstrutil::itoa((int)j),
                             g.getVal(j), fd, tol);
        }
      }
    }
  }

  // 6b. recoverFFromParams: full joint row, η-only, Nx1, and bad shape.
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(0.0, 0); X.setVal(1.0, 1);
    Y.setVal(1.0, 0); Y.setVal(0.0, 1);
    CRbfKern kern(X);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
    {
      CGammaDist* kp = new CGammaDist();
      kp->setParam(1.5, 0);
      kp->setParam(1.0, 1);
      kern.addPrior(kp, j);
    }
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    CWhitenedJointTarget target(gp);

    CMatrix p(1, target.getOptNumParams());
    target.getOptParams(p);
    for(unsigned int i = 0; i < N; i++)
      p.setVal(0.25 * (i == 0 ? 1.0 : -1.0), i);
    target.setOptParams(p);

    CMatrix fFull(N, 1), fEta(N, 1), fCol(N, 1), fFrozen(N, 1);
    target.recoverFFromParams(p, fFull);

    CMatrix etaRow(1, N);
    for(unsigned int i = 0; i < N; i++)
      etaRow.setVal(p.getVal(i), i);
    target.recoverFFromParams(etaRow, fEta);
    fail += checkClose("recoverF 1xP vs 1xN", fFull.getVal(0), fEta.getVal(0), 1e-12);
    fail += checkClose("recoverF 1xP vs 1xN dim1", fFull.getVal(1), fEta.getVal(1), 1e-12);

    CMatrix etaCol(N, 1);
    for(unsigned int i = 0; i < N; i++)
      etaCol.setVal(p.getVal(i), i);
    target.recoverFFromParams(etaCol, fCol);
    fail += checkClose("recoverF Nx1", fFull.getVal(0), fCol.getVal(0), 1e-12);

    target.setFreezeHyper(true);
    CMatrix etaOnly(1, N);
    for(unsigned int i = 0; i < N; i++)
      etaOnly.setVal(p.getVal(i) + 0.05, i);
    target.recoverFFromParams(etaOnly, fFrozen);
    CMatrix fDirect(N, 1);
    target.recoverF(fDirect);
    fail += checkClose("recoverF frozen η", fFrozen.getVal(0), fDirect.getVal(0), 1e-12);

    bool threw = false;
    try
    {
      CMatrix bad(2, 2);
      bad.zeros();
      target.recoverFFromParams(bad, fFull);
    }
    catch(const ndlexceptions::Error& e)
    {
      threw = (e.getMessage().find("recoverFFromParams") != string::npos);
    }
    if(!threw)
    {
      cout << "FAIL expected recoverFFromParams shape refusal" << endl;
      fail++;
    }
    else
      cout << "PASS recoverFFromParams shape refusal" << endl;
  }

  // 6c. Non-finite site likelihood → infinite energy (covers defensive branches).
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(0.0, 0); X.setVal(1.0, 1);
    Y.setVal(0.5, 0); Y.setVal(-0.5, 1);
    CRbfKern kern(X);
    CGaussianNoise noise(&Y);
    noise.setVariance(0.2);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    gp.fixLikelihoodVariance(true);
    for(unsigned int j = 0; j < kern.getNumParams(); j++)
      gp.fixKernParam(j);
    CWhitenedJointTarget target(gp);
    target.setFreezeHyper(true);
    CMatrix p(1, N);
    p.setVal(std::numeric_limits<double>::quiet_NaN(), 0);
    p.setVal(0.0, 1);
    target.setOptParams(p);
    const double Ev = target.computeObjectiveVal();
    CMatrix g(1, N);
    const double Eg = target.computeObjectiveGradParams(g);
    if(!std::isinf(Ev) || !std::isinf(Eg))
    {
      cout << "FAIL expected +inf energy on NaN η, got Ev=" << Ev
           << " Eg=" << Eg << endl;
      fail++;
    }
    else
      cout << "PASS non-finite site → infinite energy" << endl;
  }

  // 6d. Fixed kernel param skipped in hyper packing (continue branch).
  {
    const unsigned int N = 2;
    CMatrix X(N, 1), Y(N, 1);
    X.setVal(-0.2, 0); X.setVal(0.4, 1);
    Y.setVal(0.3, 0); Y.setVal(-0.6, 1);
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(1.1);
    CGammaDist* kp = new CGammaDist();
    kp->setParam(2.0, 0);
    kp->setParam(1.5, 1);
    kern.addPrior(kp, 1); // prior only on free lengthscale
    CGaussianNoise noise(&Y);
    noise.setVariance(0.25);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
    gp.fixKernParam(0); // fix variance → packing skips it
    gp.fixLikelihoodVariance(true);
    CWhitenedJointTarget target(gp);
    CMatrix p(1, target.getOptNumParams());
    target.getOptParams(p);
    CMatrix g(1, target.getOptNumParams());
    const double E = target.computeObjectiveGradParams(g);
    if(!isfinite(E) || target.hyperDim() != 1)
    {
      cout << "FAIL fixed-kern packing: E=" << E
           << " hyperDim=" << target.hyperDim() << endl;
      fail++;
    }
    else
      cout << "PASS fixed kern param skipped in hyper packing" << endl;
  }

  if(fail == 0)
    cout << "All whitened-joint tests passed." << endl;
  else
    cout << fail << " whitened-joint test(s) failed." << endl;
  return fail == 0 ? 0 : 1;
}
