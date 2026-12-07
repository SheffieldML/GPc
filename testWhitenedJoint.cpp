/* CIP-0057: whitened joint HMC target verification.
   1. Finite-difference grads for η and θ on a tiny probit design.
   2. Sparse / block refusals.
   3. Seed reproducibility of a short CHmc chain.
   4. Rejection restores parameters. */
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "CWhitenedJointTarget.h"
#include "CHmc.h"
#include "CGp.h"
#include "CKern.h"
#include "CNoise.h"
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

  // 2. Refuse sparse DTC.
  {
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
    bool threw = false;
    string msg;
    try { CWhitenedJointTarget t(sparse); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("FTC") == string::npos)
    {
      cout << "FAIL expected sparse FTC refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse sparse DTC" << endl;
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

  if(fail == 0)
    cout << "All whitened-joint tests passed." << endl;
  else
    cout << fail << " whitened-joint test(s) failed." << endl;
  return fail == 0 ? 0 : 1;
}
