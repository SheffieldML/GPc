/* CIP-0063 Phase 4: synthetic transcriptional-regulation demo (p53-shaped).

   Uses synthetic observations on a uniform grid (p53/LexA fixtures are not
   committed until redistribution rights are confirmed). Runs a short
   alternating CV + RW kinetic chain and prints summary accept rates. */
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "CKern.h"
#include "CTranscriptionMcmc.h"
#include "CTranscriptionModel.h"
#include "CDist.h"
#include "ndlutil.h"

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main()
{
  const unsigned int P = 41;
  const double T = 6.0;
  const double h = T / (double)(P - 1);
  CMatrix grid(P, 1);
  for(unsigned int i = 0; i < P; i++)
    grid.setVal((double)i * h, i);

  vector<unsigned int> obs;
  for(unsigned int i = 0; i < P; i += 4)
    if((i % 2) == 0)
      obs.push_back(i);
  if(obs.back() != P - 1)
    obs.push_back(P - 1);
  const unsigned int nObs = (unsigned int)obs.size();
  const unsigned int J = 3;

  CMatrix fTrue(P, 1);
  for(unsigned int i = 0; i < P; i++)
    fTrue.setVal(0.5 * sin(2.0 * M_PI * grid.getVal(i) / T), i);

  CMatrix Y(nObs, J);
  Y.zeros();
  vector<TranscriptionResponse> resp(J, TranscriptionResponse::Activation);
  {
    CTranscriptionModel plant(grid, obs, Y, 0, resp, TranscriptionLink::Exp, 0);
    for(unsigned int j = 0; j < J; j++)
    {
      plant.setB(j, 0.05 + 0.02 * (double)j);
      plant.setD(j, 0.8 + 0.1 * (double)j);
      plant.setA(j, 0.0);
      plant.setGamma(j, 0.6);
      plant.fixGamma(j, true);
      plant.setSigma(j, 0.1);
    }
    CMatrix x;
    plant.solveObs(fTrue, x, 0);
    ndlutil::init_genrand(1);
    for(unsigned int j = 0; j < J; j++)
      for(unsigned int n = 0; n < nObs; n++)
        Y.setVal(x.getVal(n, j) + 0.1 * ndlutil::randn(), n, j);
  }

  vector<unique_ptr<CDist> > priors;
  CTranscriptionModel model(grid, obs, Y, 0, resp, TranscriptionLink::Exp, 0);
  for(unsigned int j = 0; j < J; j++)
  {
    model.setB(j, 0.1);
    model.setD(j, 1.0);
    model.setA(j, 0.0);
    model.setGamma(j, 0.6);
    model.fixGamma(j, true);
    model.setSigma(j, 0.1);
    priors.emplace_back(new CGammaDist());
    model.addKineticPrior(j, "basal", priors.back().get());
    priors.emplace_back(new CGammaDist());
    model.addKineticPrior(j, "decay", priors.back().get());
    priors.emplace_back(new CGaussianDist());
    model.addKineticPrior(j, "init", priors.back().get());
    // Free S on non-reference genes needs a prior (O6).
    if(j != 0)
    {
      priors.emplace_back(new CGammaDist());
      model.addKineticPrior(j, "sensitivity", priors.back().get());
    }
  }

  CRbfKern kern(grid);
  kern.setVariance(1.0);
  kern.setInverseWidth(1.0);
  CMatrix Xc(5, 1);
  for(unsigned int m = 0; m < 5; m++)
    Xc.setVal(grid.getVal((m * (P - 1)) / 4), m);

  CTranscriptionMcmc mcmc(model, kern, grid, Xc, 0, 0, 11, 0);
  mcmc.setLatent(fTrue);
  mcmc.adaptKinetic(50);
  CMatrix fS, psiS, ll;
  mcmc.sample(100, 2, fS, psiS, ll);

  cout << "demo_p53 (synthetic): genes=" << J << " obs=" << nObs
       << " grid=" << P << " samples=" << fS.getRows()
       << " latAccept=" << mcmc.latentAcceptRate()
       << " kinAccept=" << mcmc.kineticAcceptRate()
       << endl;
  return 0;
}
