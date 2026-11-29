/* CIP-0042 Phase 4: a prior mean function in EP and Laplace inference.

   EP: the engine takes mu(X) as its prior mean, dL/dmu = alpha (sites fixed), checked
   against GPy's EP with mean_function. Laplace: f = mu + K a, with dL/dmu including the
   mode's response; GPy asserts here, so the reference is an independent numpy Newton
   solve with the mean added (scripts/gen_mean_fixtures.py). Both are also checked by
   finite differences, reduce exactly to the zero-mean results, and refuse unsupported
   configurations. */

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CMean.h"
#include "CNoise.h"
#include "ndlexceptions.h"

using namespace std;

static int failures = 0;

static void check(bool ok, const string& label)
{
  cout << (ok ? "PASS " : "FAIL ") << label << endl;
  if(!ok)
    failures++;
}

static void checkNear(double a, double b, double tol, const string& label)
{
  const bool ok = fabs(a - b) <= tol * (1.0 + fabs(b));
  if(!ok)
    cout << setprecision(12) << "  got " << a << " expected " << b << endl;
  check(ok, label);
}

static vector<vector<string> > readCsv(const string& path, bool skipHeader)
{
  ifstream in(path.c_str());
  if(!in)
    throw ndlexceptions::Error("cannot open " + path + " (run from the repository root)");
  vector<vector<string> > rows;
  string line;
  bool first = true;
  while(getline(in, line))
  {
    if(line.empty() || line[0] == '#')
      continue;
    if(first && skipHeader)
    {
      first = false;
      continue;
    }
    first = false;
    vector<string> cells;
    string cell;
    stringstream ss(line);
    while(getline(ss, cell, ','))
      cells.push_back(cell);
    rows.push_back(cells);
  }
  return rows;
}

static CMatrix readMatrix(const string& path)
{
  vector<vector<string> > r = readCsv(path, false);
  CMatrix M(r.size(), r[0].size());
  for(size_t i = 0; i < r.size(); i++)
    for(size_t j = 0; j < r[i].size(); j++)
      M.setVal(atof(r[i][j].c_str()), i, j);
  return M;
}

static CMean* makeMean(const string& kind, unsigned int q)
{
  if(kind == "linear")
    return new CLinearMean(q, 1);
  CLinearMean lin(q, 1);
  CConstantMean con(q, 1);
  return new CAdditiveMean(lin, con);
}

// Mean parameters from a fixture: values in the mean's own parameter order, found by name.
static void setMeanFromFixture(CMean& mean, const vector<vector<string> >& params)
{
  vector<string> names;
  mean.paramNames(names);
  for(size_t r = 0; r < params.size(); r++)
  {
    string n = params[r][0];
    // GPy: "gp.mapping.linmap.A[[0 0]]" ; twin: "linmap.A[0,0]"
    const size_t dot = n.find('.');
    if(n.compare(0, 3, "gp.") == 0)
      n = n.substr(3);
    size_t b = n.find("[[");
    if(b != string::npos)
    {
      string idx = n.substr(b + 2, n.size() - b - 4);
      for(size_t k = 0; k < idx.size(); k++)
        if(idx[k] == ' ')
          idx[k] = ',';
      n = n.substr(0, b) + "[" + idx + "]";
    }
    (void)dot;
    for(size_t i = 0; i < names.size(); i++)
    {
      // Single-element parameters print without an index in GPy's flat names; compare tails.
      const string& full = names[i];
      if(full == n || (full.size() >= n.size() && full.compare(full.size() - n.size(), n.size(), n) == 0
                       && (n.compare(0, 4, "rbf.") != 0)))
      {
        mean.setParam(atof(params[r][1].c_str()), i);
        break;
      }
    }
  }
}

static void setKernFromFixture(CRbfKern& k, const vector<vector<string> >& params)
{
  for(size_t r = 0; r < params.size(); r++)
  {
    const string& n = params[r][0];
    const double v = atof(params[r][1].c_str());
    if(n.find("rbf.variance") != string::npos)
      k.setVariance(v);
    else if(n.find("rbf.lengthscale") != string::npos)
      k.setLengthScale(v);
  }
}

static double fdOpt(CGp& gp, unsigned int idx, double h)
{
  CMatrix p;
  p.resize(1, gp.getOptNumParams());
  gp.getOptParams(p);
  const double p0 = p.getVal(idx);
  p.setVal(p0 + h, idx);
  gp.setOptParams(p);
  const double lp = gp.logLikelihood();
  p.setVal(p0 - h, idx);
  gp.setOptParams(p);
  const double lm = gp.logLikelihood();
  p.setVal(p0, idx);
  gp.setOptParams(p);
  return (lp - lm) / (2.0 * h);
}

static void checkFiniteDifferences(CGp& gp, const string& label, double tol)
{
  CMatrix g(1, gp.getOptNumParams());
  gp.logLikelihoodGradient(g);
  bool ok = true;
  for(unsigned int i = 0; i < g.getCols(); i++)
  {
    const double fd = fdOpt(gp, i, 1e-5);
    if(fabs(g.getVal(i) - fd) > tol * (1.0 + fabs(fd)))
    {
      ok = false;
      cout << "  param " << i << " analytic " << g.getVal(i) << " fd " << fd << endl;
    }
  }
  check(ok, label);
}

int main()
{
  try
  {
    // ---------- 1. EP against GPy ----------
    const char* epCases[] = {"ep_linear_2d", "ep_additive_1d"};
    for(size_t c = 0; c < 2; c++)
    {
      const string name = epCases[c];
      const string dir = "testdata/mean/" + name;
      CMatrix X = readMatrix(dir + "/X.csv"), Y = readMatrix(dir + "/Y.csv");
      CMatrix Xs = readMatrix(dir + "/Xtest.csv");
      vector<vector<string> > params = readCsv(dir + "/params.csv", true);
      const unsigned int q = X.getCols();
      CRbfKern kern(X);
      setKernFromFixture(kern, params);
      unique_ptr<CMean> mean(makeMean(name.compare(0, 9, "ep_linear") == 0 ? "linear" : "additive", q));
      setMeanFromFixture(*mean, params);
      CProbitNoise noise(&Y);
      CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
      gp.setVerbosity(0);
      gp.setEpInference(true);
      gp.setMean(*mean);

      const double ref = readMatrix(dir + "/loglik.csv").getVal(0, 0);
      checkNear(gp.logLikelihood(), ref, 1e-6, name + ": EP log marginal equals GPy");

      CMatrix mu, var;
      gp.epLatentMeanVar(mu, var, Xs);
      CMatrix pr = readMatrix(dir + "/predict_latent.csv");
      bool ok = true;
      for(unsigned int i = 0; i < mu.getRows(); i++)
        if(fabs(mu.getVal(i, 0) - pr.getVal(i, 0)) > 1e-5 * (1 + fabs(pr.getVal(i, 0)))
           || fabs(var.getVal(i, 0) - pr.getVal(i, 1)) > 1e-5 * (1 + fabs(pr.getVal(i, 1))))
          ok = false;
      check(ok, name + ": latent mean (incl. mu(X*)) and variance equal GPy");

      // Mean-parameter gradients are the last entries of the optimiser vector.
      CMatrix g(1, gp.getOptNumParams());
      gp.logLikelihoodGradient(g);
      const unsigned int nm = mean->getNumParams();
      const unsigned int off = gp.getOptNumParams() - nm;
      bool gOk = true;
      vector<string> mnames;
      mean->paramNames(mnames);
      for(unsigned int i = 0; i < nm; i++)
      {
        // GPy lists mean parameters first, in the same order as the mean's own.
        const double gref = atof(params[i][3].c_str());
        if(fabs(g.getVal(off + i) - gref) > 1e-5 * (1 + fabs(gref)))
        {
          gOk = false;
          cout << "  " << mnames[i] << " got " << g.getVal(off + i) << " GPy " << gref << endl;
        }
      }
      check(gOk, name + ": mean-parameter gradients equal GPy's dL_dm path");
      checkFiniteDifferences(gp, name + ": analytic gradient matches finite differences (kernel and mean)", 1e-4);
    }

    // ---------- 2. Laplace against an independent numpy Newton solve ----------
    {
      const string name = "laplace_linear_2d";
      const string dir = "testdata/mean/" + name;
      CMatrix X = readMatrix(dir + "/X.csv"), Y = readMatrix(dir + "/Y.csv");
      CMatrix Xs = readMatrix(dir + "/Xtest.csv");
      vector<vector<string> > params = readCsv(dir + "/params.csv", true);
      const unsigned int q = X.getCols();
      CRbfKern kern(X);
      setKernFromFixture(kern, params);
      unique_ptr<CMean> mean(makeMean("additive", q));
      for(size_t r = 2; r < params.size(); r++)
        mean->setParam(atof(params[r][1].c_str()), r - 2);
      CProbitNoise noise(&Y);
      CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);
      gp.setVerbosity(0);
      gp.setLaplaceInference(true);
      gp.setMean(*mean);
      checkNear(gp.logLikelihood(), readMatrix(dir + "/loglik.csv").getVal(0, 0), 1e-4,
                name + ": Laplace log marginal equals the numpy Newton solve");
      CMatrix mu, var;
      gp.laplaceLatentMeanVar(mu, var, Xs);
      CMatrix pr = readMatrix(dir + "/predict_latent.csv");
      bool ok = true;
      for(unsigned int i = 0; i < mu.getRows(); i++)
        if(fabs(mu.getVal(i, 0) - pr.getVal(i, 0)) > 1e-4 * (1 + fabs(pr.getVal(i, 0)))
           || fabs(var.getVal(i, 0) - pr.getVal(i, 1)) > 1e-4 * (1 + fabs(pr.getVal(i, 1))))
          ok = false;
      check(ok, name + ": latent mean and variance equal the numpy solve");
      CMatrix g(1, gp.getOptNumParams());
      gp.logLikelihoodGradient(g);
      const unsigned int nm = mean->getNumParams();
      const unsigned int off = gp.getOptNumParams() - nm;
      bool gOk = true;
      for(unsigned int i = 0; i < nm; i++)
      {
        const double gref = atof(params[2 + i][2].c_str());
        if(fabs(g.getVal(off + i) - gref) > 1e-4 * (1 + fabs(gref)))
        {
          gOk = false;
          cout << "  mean param " << i << " got " << g.getVal(off + i) << " twin " << gref << endl;
        }
      }
      check(gOk, name + ": mean-parameter gradients equal the numpy twin's finite differences");
      checkFiniteDifferences(gp, name + ": analytic gradient matches finite differences (kernel and mean)", 1e-4);
    }

    // ---------- 3. a zero mean reproduces the zero-mean results exactly ----------
    {
      CMatrix X = readMatrix("testdata/mean/ep_linear_2d/X.csv");
      CMatrix Y = readMatrix("testdata/mean/ep_linear_2d/Y.csv");
      CMatrix Xs = readMatrix("testdata/mean/ep_linear_2d/Xtest.csv");
      for(int mode = 0; mode < 2; mode++)
      {
        CRbfKern k1(X), k2(X);
        CProbitNoise n1(&Y), n2(&Y);
        CGp none(&k1, &n1, &X, CGp::FTC, 0, 0), zero(&k2, &n2, &X, CGp::FTC, 0, 0);
        none.setVerbosity(0);
        zero.setVerbosity(0);
        if(mode == 0)
        {
          none.setEpInference(true);
          zero.setEpInference(true);
        }
        else
        {
          none.setLaplaceInference(true);
          zero.setLaplaceInference(true);
        }
        CConstantMean z(X.getCols(), 1);
        zero.setMean(z);
        const string what = mode == 0 ? "EP" : "Laplace";
        check(none.logLikelihood() == zero.logLikelihood(), what + ": zero mean gives the identical log marginal");
        CMatrix m0, v0, m1, v1;
        if(mode == 0)
        {
          none.epLatentMeanVar(m0, v0, Xs);
          zero.epLatentMeanVar(m1, v1, Xs);
        }
        else
        {
          none.laplaceLatentMeanVar(m0, v0, Xs);
          zero.laplaceLatentMeanVar(m1, v1, Xs);
        }
        bool same = true;
        for(unsigned int i = 0; i < m0.getRows(); i++)
          if(m0.getVal(i, 0) != m1.getVal(i, 0) || v0.getVal(i, 0) != v1.getVal(i, 0))
            same = false;
        check(same, what + ": zero mean gives identical predictions");
        CMatrix ga(1, none.getOptNumParams()), gb(1, zero.getOptNumParams());
        none.logLikelihoodGradient(ga);
        zero.logLikelihoodGradient(gb);
        bool gs = true;
        for(unsigned int i = 0; i < ga.getCols(); i++)
          if(ga.getVal(i) != gb.getVal(i))
            gs = false;
        check(gs, what + ": zero mean gives identical kernel gradients");
      }
    }

    // ---------- 3b. a Laplace model with a mean survives the stream ----------
    {
      CMatrix X = readMatrix("testdata/mean/ep_linear_2d/X.csv");
      CMatrix Y = readMatrix("testdata/mean/ep_linear_2d/Y.csv");
      CRbfKern k(X);
      CProbitNoise n(&Y);
      CGp gp(&k, &n, &X, CGp::FTC, 0, 0);
      gp.setVerbosity(0);
      gp.setLaplaceInference(true);
      CLinearMean lin(X.getCols(), 1);
      lin.setParam(0.7, 0);
      lin.setParam(-0.4, 1);
      gp.setMean(lin);
      stringstream ss;
      gp.toStream(ss);
      CGp loaded;
      loaded.fromStream(ss);
      check(loaded.hasMean() && loaded.getMean()->equals(lin), "Laplace model: the mean survives the stream");
      CMatrix p0(1, gp.getOptNumParams()), p1(1, loaded.getOptNumParams());
      gp.getOptParams(p0);
      loaded.getOptParams(p1);
      check(p0.getCols() == p1.getCols() && p0.equals(p1, 1e-12), "Laplace model: optimiser parameters equal after the stream");
    }

    // ---------- 4. refusals ----------
    {
      CMatrix X = readMatrix("testdata/mean/ep_linear_2d/X.csv");
      CMatrix Y = readMatrix("testdata/mean/ep_linear_2d/Y.csv");
      CLinearMean lin(X.getCols(), 1);
      {
        CRbfKern k(X);
        CProbitNoise n(&Y);
        CGp gp(&k, &n, &X, CGp::FTC, 0, 0);
        bool threw = false;
        try { gp.setMean(lin); } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(threw, "non-Gaussian likelihood with a mean but no EP / Laplace is refused");
        gp.setEpInference(true);
        threw = false;
        try { gp.setMean(lin); threw = false; } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(!threw, "the same model is accepted once EP is on");
        threw = false;
        try { gp.setEpInference(false); } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(threw, "turning EP off under a mean with non-Gaussian noise is refused");
        gp.clearMean();
        gp.setEpInference(false);
      }
      {
        // Block Laplace (softmax, b = 3) with a mean: gradients, mode identity, zero mean.
        const unsigned int N = 18, D = 3;
        CMatrix Xb(N, 1), Yb(N, D);
        Yb.zeros();
        for(unsigned int i = 0; i < N; i++)
        {
          const double x = -2.5 + 5.0 * i / (N - 1.0);
          Xb.setVal(x, i, 0);
          Yb.setVal(1.0, i, x < -0.8 ? 0 : (x < 0.9 ? 1 : 2));
        }
        CRbfKern k(Xb);
        CSoftmaxNoise sm(&Yb, D, 16, 3);
        CGp gp(&k, &sm, &Xb, CGp::FTC, 0, 0);
        gp.setLaplaceInference(true);
        gp.setLaplaceSolver(200, 1e-13);
        const double L0 = gp.logLikelihood();
        CLinearMean lm(1, D);
        CMatrix pm(1, lm.getNumParams());
        const double init[6] = {0.4, -0.3, 0.2, 0.1, -0.2, 0.3};
        for(unsigned int q = 0; q < pm.getCols(); q++) pm.setVal(init[q % 6], q);
        lm.setParams(pm);
        gp.setMean(lm);
        const double L1 = gp.logLikelihood();
        check(std::isfinite(L1) && fabs(L1 - L0) > 1e-8, "block Laplace with a mean changes the marginal");
        CMatrix g(1, gp.getOptNumParams()), p0(1, gp.getOptNumParams());
        gp.logLikelihoodGradient(g);
        gp.getOptParams(p0);
        double worst = 0.0;
        for(unsigned int q = 0; q < p0.getCols(); q++)
        {
          const double h = 1e-5;
          CMatrix pp(p0), pn(p0);
          pp.setVal(p0.getVal(q) + h, q);
          pn.setVal(p0.getVal(q) - h, q);
          gp.setOptParams(pp);
          const double Lp = gp.logLikelihood();
          gp.setOptParams(pn);
          const double Lm = gp.logLikelihood();
          gp.setOptParams(p0);
          const double fd = (Lp - Lm) / (2.0 * h);
          worst = max(worst, fabs(fd - g.getVal(q)) / (1.0 + fabs(fd)));
        }
        cout << "  block Laplace mean max gradient error " << worst << endl;
        check(worst < 5e-5, "block Laplace gradients (kernel and mean) match finite differences");
        gp.logLikelihood();
        CMatrix mu, var;
        gp.laplaceLatentMeanVar(mu, var, Xb);
        double dev = 0.0;
        for(unsigned int i = 0; i < N; i++)
          for(unsigned int c = 0; c < D; c++)
            dev = max(dev, fabs(mu.getVal(i, c) - gp.laplaceMode().getVal(i, c)));
        check(dev < 1e-4, "block Laplace prediction at training inputs reproduces the mode");
        // Zero mean is bit-identical to no mean.
        const double Lref = L0;
        CMatrix z(1, lm.getNumParams());
        z.zeros();
        lm.setParams(z);
        gp.clearMean();
        gp.setMean(lm);
        check(gp.logLikelihood() == Lref, "block Laplace zero mean is bit-identical to no mean");
      }
    }
  }
  catch(ndlexceptions::Error& err)
  {
    cout << "ERROR: " << err.getMessage() << endl;
    return 2;
  }
  if(failures)
  {
    cout << failures << " FAILED" << endl;
    return 1;
  }
  cout << "ALL PASS (0 failed)" << endl;
  return 0;
}
