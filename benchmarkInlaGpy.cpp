/* CIP-0044 benchmark: CInlaHyperparameters against GPy's INLA wrapper (GPy CIP-0015).

   Same problem as cip/cip0044/gpy_reference.py: the 25 Bernoulli points in benchmark_data.txt,
   RBF kernel with probit likelihood and Laplace inference, Gamma(2, 1) rate priors on lengthscale
   and variance (lengthscale via CPowerViewDist with exponent 1/2 on the inverse width), and exp
   transforms on both positive parameters. With these choices the unconstrained parameterisations
   differ only by an affine map (log x = -2 log l), so the Gaussian approximation, the design
   points and the weights should coincide, up to Laplace and finite-difference tolerances.

   Writes "name index value" lines in the same format as gpy_reference.txt.

   Usage: benchmarkInlaGpy [data.txt] [out.txt]
   Build: make benchmarkInlaGpy
*/
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "CDist.h"
#include "CGp.h"
#include "CInlaHyperparameters.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"

using namespace std;

namespace {

void put(ostream& os, const string& name, const CMatrix& M)
{
  for(unsigned int i = 0; i < M.getRows(); i++)
    for(unsigned int j = 0; j < M.getCols(); j++)
      os << name << " " << i * M.getCols() + j << " " << setprecision(12) << M.getVal(i, j) << "\n";
}

void put(ostream& os, const string& name, double v)
{
  os << name << " 0 " << setprecision(12) << v << "\n";
}

void put(ostream& os, const string& name, const vector<double>& v)
{
  for(size_t i = 0; i < v.size(); i++)
    os << name << " " << i << " " << setprecision(12) << v[i] << "\n";
}

// Latent predictive mixture on Xs from a fitted driver.
void record(ostream& os, const string& prefix, CInlaHyperparameters& inla, const CMatrix& Xs)
{
  CMatrix mu, var;
  inla.predictLatent(mu, var, Xs);
  put(os, prefix + "_n", (double)inla.numDesignPoints());
  put(os, prefix + "_ess", inla.effectiveSampleSize());
  put(os, prefix + "_mean", mu);
  put(os, prefix + "_var", var);
}

// Dense reference over a 41 x 41 grid in the standardised space of the fitted driver's Hessian,
// the same construction as GPy's check_inla_prototype.py. Restores the model afterwards.
void denseReference(ostream& os, CInlaHyperparameters& inla, CGp& gp, const CMatrix& Xs)
{
  const unsigned int d = inla.numHyperparameters();
  const unsigned int perAxis = 41;
  const double halfWidth = 5.0;
  CMatrix keep(1, gp.getOptNumParams());
  gp.getOptParams(keep);
  vector<vector<double> > U;
  vector<double> lp;
  unsigned int total = 1;
  for(unsigned int i = 0; i < d; i++) total *= perAxis;
  for(unsigned int k = 0; k < total; k++)
  {
    vector<double> z(d);
    unsigned int r = k;
    for(unsigned int i = 0; i < d; i++)
    {
      const unsigned int idx = r % perAxis;
      r /= perAxis;
      z[i] = -halfWidth + 2.0 * halfWidth * idx / (perAxis - 1.0);
    }
    const vector<double> u = inla.designPoint(z);
    const double v = inla.logPosterior(u);
    if(std::isfinite(v))
    {
      U.push_back(u);
      lp.push_back(v);
    }
  }
  double top = lp[0];
  for(size_t k = 1; k < lp.size(); k++) top = max(top, lp[k]);
  double sum = 0.0;
  vector<double> w(lp.size());
  for(size_t k = 0; k < lp.size(); k++)
  {
    w[k] = exp(lp[k] - top);
    sum += w[k];
  }
  CMatrix sm, sq, m, v;
  CMatrix a(1, d);
  for(size_t k = 0; k < U.size(); k++)
  {
    for(unsigned int i = 0; i < d; i++) a.setVal(U[k][i], i);
    gp.setOptParams(a);
    gp.laplaceLatentMeanVar(m, v, Xs);
    if(k == 0)
    {
      sm.resize(m.getRows(), m.getCols());
      sq.resize(m.getRows(), m.getCols());
      sm.zeros();
      sq.zeros();
    }
    const double p = w[k] / sum;
    for(unsigned int i = 0; i < m.getRows(); i++)
      for(unsigned int j = 0; j < m.getCols(); j++)
      {
        const double mv = m.getVal(i, j);
        sm.setVal(sm.getVal(i, j) + p * mv, i, j);
        sq.setVal(sq.getVal(i, j) + p * (v.getVal(i, j) + mv * mv), i, j);
      }
  }
  gp.setOptParams(keep);
  CMatrix var(sm.getRows(), sm.getCols());
  for(unsigned int i = 0; i < sm.getRows(); i++)
    for(unsigned int j = 0; j < sm.getCols(); j++)
      var.setVal(sq.getVal(i, j) - sm.getVal(i, j) * sm.getVal(i, j), i, j);
  put(os, "dense_n", (double)U.size());
  put(os, "dense_mean", sm);
  put(os, "dense_var", var);
}

} // namespace

int main(int argc, char** argv)
{
  const string dataPath = argc > 1 ? argv[1] : "cip/cip0044/benchmark_data.txt";
  const string outPath = argc > 2 ? argv[2] : "cip/cip0044/gpc_benchmark.txt";

  vector<double> xs, ys;
  {
    ifstream in(dataPath.c_str());
    if(!in)
    {
      cerr << "cannot open " << dataPath << endl;
      return 1;
    }
    double x, y;
    while(in >> x >> y)
    {
      xs.push_back(x);
      ys.push_back(y);
    }
  }
  const unsigned int N = (unsigned int)xs.size();
  CMatrix X(N, 1), Y(N, 1);
  for(unsigned int i = 0; i < N; i++)
  {
    X.setVal(xs[i], i, 0);
    Y.setVal(ys[i], i, 0);
  }
  CMatrix Xs(8, 1);
  for(unsigned int i = 0; i < 8; i++)
    Xs.setVal(-3.5 + 7.0 * i / 7.0, i, 0);

  // Kernel parameters: 0 = inverse width x = 1/l^2, 1 = variance. Exp transforms are the default.
  CRbfKern kern(X);
  kern.setVariance(1.0);
  kern.setLengthScale(1.0);
  {
    // Gamma(2, 1) (rate) on the lengthscale l = x^(-1/2): CPowerViewDist with exponent 1/2.
    CGammaDist* g = new CGammaDist();
    g->setParam(2.0, 0);
    g->setParam(1.0, 1);
    kern.addPrior(new CPowerViewDist(g, 0.5), 0);
  }
  {
    CGammaDist* g = new CGammaDist();
    g->setParam(2.0, 0);
    g->setParam(1.0, 1);
    kern.addPrior(g, 1);
  }

  CProbitNoise noise;
  noise.setTarget(&Y);
  CGp model(&kern, &noise, &X, CGp::FTC, 0, 0);
  model.setLaplaceInference(true);
  model.setVerbosity(0);

  ofstream os(outPath.c_str());
  os << setprecision(12);

  // Grid first: finds the mode of the sampling target and leaves the model there.
  CInlaHyperparameters::Options gridOpts;
  gridOpts.design = CInlaHyperparameters::GRID;
  CInlaHyperparameters grid(model, gridOpts);
  grid.fit(true);
  put(os, "mode_lengthscale", 1.0 / sqrt(kern.getParam(0)));
  put(os, "mode_variance", kern.getParam(1));
  put(os, "mode_u", grid.mode());
  put(os, "logpost_mode", grid.logPosterior(grid.mode()));
  record(os, "grid", grid, Xs);

  CInlaHyperparameters::Options ccdOpts;
  ccdOpts.design = CInlaHyperparameters::CCD;
  CInlaHyperparameters ccd(model, ccdOpts);
  ccd.fit(false);
  record(os, "ccd", ccd, Xs);

  CInlaHyperparameters::Options impOpts;
  impOpts.design = CInlaHyperparameters::IMPORTANCE;
  impOpts.nSamples = 500;
  impOpts.seed = 0;
  CInlaHyperparameters imp(model, impOpts);
  imp.fit(false);
  record(os, "importance", imp, Xs);

  denseReference(os, grid, model, Xs);
  os.close();

  cout << "wrote " << outPath << ": grid " << grid.numDesignPoints() << " points, ccd "
       << ccd.numDesignPoints() << ", importance " << imp.numDesignPoints() << ", mode lengthscale "
       << 1.0 / sqrt(kern.getParam(0)) << ", variance " << kern.getParam(1) << endl;
  return 0;
}
