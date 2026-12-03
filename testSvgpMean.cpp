/* CIP-0042 Phase 3b: a GPy-aligned mean function inside CSvgp.

   The latent is f(x) = mu(x) + a(x)^T v with whitened q(v), so q(u) is centred
   on mu(Z). We check
     1. the ELBO, the gradients (with q(u) held fixed, GPy's convention) and the
        latent predictions against GPy's SVGP on the full batch and a minibatch;
     2. analytic gradients against finite differences at fixed whitened q;
     3. identities: a constant mean equals centring the data, a CVI step with a
        mean lands on the DTCVAR bound of CGp with the same mean;
     4. the minibatch step does not touch the full-data matrices;
     5. typed refusals. */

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
#include "CSvgp.h"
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

static CMean* makeMean(const string& caseName, unsigned int q, unsigned int D)
{
  if(caseName.compare(0, 8, "constant") == 0)
    return new CConstantMean(q, D);
  if(caseName.compare(0, 6, "linear") == 0)
    return new CLinearMean(q, D);
  if(caseName.compare(0, 8, "additive") == 0)
  {
    CLinearMean lin(q, D);
    CConstantMean con(q, D);
    return new CAdditiveMean(lin, con);
  }
  throw ndlexceptions::Error("unknown fixture case " + caseName);
}

// GPy flat name ("SVGP.mapping.linmap.A[[0 1]]") -> mean parameter name ("mapping.linmap.A[0,1]").
static string meanName(string name)
{
  const string pre = "SVGP.";
  if(name.compare(0, pre.size(), pre) == 0)
    name = name.substr(pre.size());
  size_t b = name.find("[[");
  if(b != string::npos)
  {
    string idx = name.substr(b + 2, name.size() - b - 4);
    for(size_t k = 0; k < idx.size(); k++)
      if(idx[k] == ' ')
        idx[k] = ',';
    name = name.substr(0, b) + "[" + idx + "]";
  }
  return name;
}

static void setMeanParam(CMean& mean, const string& name, double val)
{
  vector<string> names;
  mean.paramNames(names);
  for(size_t i = 0; i < names.size(); i++)
    if(names[i] == name)
    {
      mean.setParam(val, i);
      return;
    }
  throw ndlexceptions::Error("unknown mean parameter " + name);
}

static vector<unsigned int> readBatch(const string& path)
{
  CMatrix b = readMatrix(path);
  vector<unsigned int> rows;
  for(unsigned int k = 0; k < b.getCols(); k++)
    rows.push_back((unsigned int)b.getVal(0, k));
  return rows;
}

static vector<unsigned int> allRows(unsigned int N)
{
  vector<unsigned int> r(N);
  for(unsigned int i = 0; i < N; i++)
    r[i] = i;
  return r;
}

// Random q(u) in GPy's unwhitened parameterisation, from the fixture.
static void readQ(const string& dir, unsigned int M, unsigned int D, CMatrix& m, vector<CMatrix>& S)
{
  m = readMatrix(dir + "/q_u_mean.csv");
  CMatrix Lall = readMatrix(dir + "/q_u_chol.csv");
  S.assign(D, CMatrix(M, M));
  for(unsigned int j = 0; j < D; j++)
  {
    CMatrix L(M, M);
    for(unsigned int r = 0; r < M; r++)
      for(unsigned int c = 0; c < M; c++)
        L.setVal(Lall.getVal(j * M + r, c), r, c);
    CMatrix T(M, M);
    T.gemm(L, L, 1.0, 0.0, "n", "t");
    T.setSymmetric(true);
    S[j] = T;
  }
}

// Apply a fixture's parameters (kernel, noise, mean) and its unwhitened q(u).
static void applyParams(CSvgp& sv, CRbfKern& rbf, CMean& mean, const vector<vector<string> >& params,
                        const CMatrix& qm, const vector<CMatrix>& qS)
{
  for(size_t r = 0; r < params.size(); r++)
  {
    const string& n = params[r][0];
    const double v = atof(params[r][1].c_str());
    if(n == "SVGP.rbf.variance")
      rbf.setByPath("variance", v);
    else if(n == "SVGP.rbf.lengthscale")
      rbf.setByPath("lengthscale", v);
    else if(n == "SVGP.Gaussian_noise.variance")
      sv.setBeta(1.0 / v);
    else
      setMeanParam(mean, meanName(n), v);
  }
  sv.setMean(mean);
  sv.updateKernelMatrices();
  sv.setQ(qm, qS);
}

static double fdGrad(CSvgp& sv, const vector<unsigned int>& batch, unsigned int idx, double h)
{
  CMatrix p;
  sv.getOptParams(p);
  const double p0 = p.getVal(idx);
  p.setVal(p0 + h, idx);
  sv.setOptParams(p);
  const double lp = sv.elbo(batch);
  p.setVal(p0 - h, idx);
  sv.setOptParams(p);
  const double lm = sv.elbo(batch);
  p.setVal(p0, idx);
  sv.setOptParams(p);
  return (lp - lm) / (2.0 * h);
}

int main()
{
  try
  {
    // ---------- 1. GPy SVGP with a mean function ----------
    const char* cases[] = {"svgp_linear_1d", "svgp_additive_2d_2out"};
    for(size_t c = 0; c < 2; c++)
    {
      const string name = cases[c];
      const string dir = "testdata/mean/" + name;
      CMatrix X = readMatrix(dir + "/X.csv");
      CMatrix Y = readMatrix(dir + "/Y.csv");
      CMatrix Xs = readMatrix(dir + "/Xtest.csv");
      CMatrix Z = readMatrix(dir + "/Z.csv");
      const unsigned int q = X.getCols(), D = Y.getCols(), M = Z.getRows(), N = X.getRows();
      CMatrix qm;
      vector<CMatrix> qS;
      readQ(dir, M, D, qm, qS);
      const vector<unsigned int> batch = readBatch(dir + "/batch.csv");
      const string tags[] = {"full", "batch"};

      CRbfKern rbf(q);
      CSvgp sv(&rbf, &X, &Y, Z, 20.0, 0);
      unique_ptr<CMean> mean(makeMean(name.substr(5), q, D));
      sv.setMean(*mean);

      for(int t = 0; t < 2; t++)
      {
        const string tag = tags[t];
        const vector<unsigned int> rows = t ? batch : allRows(N);
        vector<vector<string> > params = readCsv(dir + "/params_" + tag + ".csv", true);
        applyParams(sv, rbf, *mean, params, qm, qS);
        const double ref = readMatrix(dir + "/loglik_" + tag + ".csv").getVal(0, 0);
        checkNear(sv.elbo(rows), ref, 1e-8, name + "/" + tag + ": ELBO equals GPy SVGP");

        // GPy differentiates at fixed q(u): re-impose the same unwhitened q after each perturbation.
        bool gradOk = true;
        for(size_t r = 0; r < params.size(); r++)
        {
          const string& n = params[r][0];
          const double v0 = atof(params[r][1].c_str());
          const double gref = atof(params[r][2].c_str());
          const double h = 1e-6 * (1.0 + fabs(v0));
          double e[2];
          for(int s = 0; s < 2; s++)
          {
            const double v = v0 + (s ? -h : h);
            if(n == "SVGP.rbf.variance")
              rbf.setByPath("variance", v);
            else if(n == "SVGP.rbf.lengthscale")
              rbf.setByPath("lengthscale", v);
            else if(n == "SVGP.Gaussian_noise.variance")
              sv.setBeta(1.0 / v);
            else
              setMeanParam(*sv.getMean(), meanName(n), v);
            sv.updateKernelMatrices();
            sv.setQ(qm, qS);
            e[s] = sv.elbo(rows);
          }
          applyParams(sv, rbf, *sv.getMean(), params, qm, qS);
          const double g = (e[0] - e[1]) / (2.0 * h);
          if(fabs(g - gref) > 1e-4 * (1.0 + fabs(gref)))
          {
            gradOk = false;
            cout << "  " << n << " got " << g << " expected " << gref << endl;
          }
        }
        check(gradOk, name + "/" + tag + ": gradients at fixed q(u) equal GPy's");
      }

      // Latent predictions.
      {
        vector<vector<string> > params = readCsv(dir + "/params_full.csv", true);
        applyParams(sv, rbf, *sv.getMean(), params, qm, qS);
        CMatrix mu, var;
        sv.latentMeanVar(mu, var, Xs);
        CMatrix ref = readMatrix(dir + "/predict_noiseless.csv");
        bool ok = true;
        for(unsigned int i = 0; i < mu.getRows(); i++)
          for(unsigned int d = 0; d < D; d++)
            if(fabs(mu.getVal(i, d) - ref.getVal(i, d)) > 1e-8 * (1 + fabs(ref.getVal(i, d)))
               || fabs(var.getVal(i, d) - ref.getVal(i, D + d)) > 1e-8 * (1 + fabs(ref.getVal(i, D + d))))
              ok = false;
        check(ok, name + ": latent mean and variance equal GPy's");
        CMatrix qmBack = sv.getQMean();
        bool qOk = true;
        for(unsigned int i = 0; i < M; i++)
          for(unsigned int d = 0; d < D; d++)
            if(fabs(qmBack.getVal(i, d) - qm.getVal(i, d)) > 1e-9)
              qOk = false;
        check(qOk, name + ": getQMean() returns the u-space mean that setQ() was given");
      }

      // ---------- 2. analytic gradients at fixed whitened q ----------
      for(int t = 0; t < 2; t++)
      {
        const vector<unsigned int> rows = t ? batch : allRows(N);
        vector<vector<string> > params = readCsv(dir + "/params_full.csv", true);
        applyParams(sv, rbf, *sv.getMean(), params, qm, qS);
        CMatrix g;
        const double L = sv.objectiveGradBatch(rows, g);
        checkNear(L, sv.elbo(rows), 1e-12, string(t ? "minibatch" : "full batch") + ": objectiveGradBatch returns the ELBO");
        check(g.getCols() == sv.getOptNumParams(), "optimiser vector carries the mean parameters");
        bool ok = true;
        for(unsigned int i = 0; i < g.getCols(); i++)
        {
          const double fd = fdGrad(sv, rows, i, 1e-6);
          if(fabs(g.getVal(i) - fd) > 1e-5 * (1.0 + fabs(fd)))
          {
            ok = false;
            cout << "  param " << i << " analytic " << g.getVal(i) << " fd " << fd << endl;
          }
        }
        check(ok, name + string(t ? "/batch" : "/full") + ": analytic gradient matches finite differences (kernel, Z, beta, mean)");
      }
    }

    // ---------- 3. identities ----------
    {
      const unsigned int N = 24, q = 2, D = 2, M = 5;
      CMatrix X(N, q), Y(N, D), Z(M, q);
      for(unsigned int i = 0; i < N; i++)
      {
        for(unsigned int k = 0; k < q; k++)
          X.setVal(sin(1.7 * i + 2.3 * k) * 1.8, i, k);
        for(unsigned int d = 0; d < D; d++)
          Y.setVal(cos(0.9 * i + d) + 0.4 * X.getVal(i, 0) + 0.3 * d, i, d);
      }
      for(unsigned int i = 0; i < M; i++)
        for(unsigned int k = 0; k < q; k++)
          Z.setVal(X.getVal(i * 4, k), i, k);

      // A constant mean c on Y equals no mean on Y - c, at the same whitened q(v).
      CConstantMean cm(q, D);
      cm.setParam(0.7, 0);
      cm.setParam(-0.4, 1);
      CMatrix Yc(Y);
      for(unsigned int i = 0; i < N; i++)
      {
        Yc.setVal(Y.getVal(i, 0) - 0.7, i, 0);
        Yc.setVal(Y.getVal(i, 1) + 0.4, i, 1);
      }
      CRbfKern k1(q), k2(q);
      CSvgp withMean(&k1, &X, &Y, Z, 8.0, 0);
      CSvgp centred(&k2, &X, &Yc, Z, 8.0, 0);
      withMean.setMean(cm);
      centred.naturalGradientStep(0.6);
      withMean.naturalGradientStep(0.6);
      bool qSame = true;
      for(unsigned int i = 0; i < M; i++)
        for(unsigned int d = 0; d < D; d++)
          if(fabs(withMean.getWhitenedMean().getVal(i, d) - centred.getWhitenedMean().getVal(i, d)) > 1e-10)
            qSame = false;
      check(qSame, "CVI step with a constant mean equals the step on centred data");
      checkNear(withMean.elbo(), centred.elbo(), 1e-10, "ELBO with a constant mean equals ELBO on centred data");
      const vector<unsigned int> sub = {2, 5, 11, 17};
      withMean.naturalGradientStep(0.3, sub);
      centred.naturalGradientStep(0.3, sub);
      checkNear(withMean.elbo(sub), centred.elbo(sub), 1e-10, "minibatch CVI step agrees with centred data");

      // A zero mean changes nothing.
      CRbfKern k3(q), k4(q);
      CSvgp none(&k3, &X, &Y, Z, 8.0, 0), zero(&k4, &X, &Y, Z, 8.0, 0);
      CConstantMean z0(q, D);
      zero.setMean(z0);
      none.naturalGradientStep(0.5);
      zero.naturalGradientStep(0.5);
      checkNear(zero.elbo(), none.elbo(), 1e-12, "zero mean leaves the ELBO unchanged");

      // One full-batch gamma = 1 CVI step lands on CGp's DTCVAR bound with the same mean.
      CLinearMean lin(q, D);
      lin.setParam(0.5, 0);
      lin.setParam(-0.3, 1);
      lin.setParam(0.8, 2);
      lin.setParam(0.2, 3);
      CRbfKern ks(q);
      CSvgp sv(&ks, &X, &Y, Z, 8.0, 0);
      sv.setMean(lin);
      sv.naturalGradientStep(1.0);

      CRbfKern kg(q);
      CMatrix Xg(X), Yg(Y);
      CGaussianNoise gnoise(&Yg);
      for(unsigned int d = 0; d < D; d++)
        gnoise.setBiasVal(0.0, d);
      CGp gp(q, D, &Xg, &Yg, &kg, &gnoise, CGp::DTCVAR, M, 0);
      gp.setActiveSet(Z);
      for(unsigned int d = 0; d < D; d++)
      {
        gp.setBiasVal(0.0, d);
        gp.setScaleVal(1.0, d);
      }
      gp.setBetaVal(8.0);
      gp.setMean(lin);
      gp.invalidateCache();
      checkNear(sv.elbo(), gp.logLikelihood(), 1e-8, "CVI step with a linear mean lands on CGp's DTCVAR bound with that mean");
    }

    // ---------- 4. minibatch cost does not depend on N ----------
    {
      const unsigned int N = 400, q = 1, D = 1, M = 6;
      CMatrix X(N, q), Y(N, D), Z(M, q);
      for(unsigned int i = 0; i < N; i++)
      {
        X.setVal(-3.0 + 6.0 * i / (N - 1.0), i, 0);
        Y.setVal(sin(X.getVal(i, 0)), i, 0);
      }
      for(unsigned int i = 0; i < M; i++)
        Z.setVal(-3.0 + 6.0 * i / (M - 1.0), i, 0);
      CRbfKern k(q);
      CSvgp sv(&k, &X, &Y, Z, 5.0, 0);
      CLinearMean lin(q, D);
      lin.setParam(0.3, 0);
      sv.setMean(lin);
      const vector<unsigned int> sub = {3, 90, 177, 250, 399};
      CMatrix g;
      sv.objectiveGradBatch(sub, g);
      // Whitened q away from the prior so every gradient is exercised (B*4 < N: explicit-input path).
      {
        CMatrix mw(M, D);
        for(unsigned int i = 0; i < M; i++)
          mw.setVal(0.3 * sin(1.0 + i), i, 0);
        vector<CMatrix> Sw(D, CMatrix(M, M, 0.0));
        for(unsigned int i = 0; i < M; i++)
          Sw[0].setVal(0.5 + 0.1 * i, i, i);
        Sw[0].setSymmetric(true);
        sv.setWhitenedQ(mw, Sw);
        sv.objectiveGradBatch(sub, g);
        bool ok = true;
        for(unsigned int i = 0; i < g.getCols(); i++)
        {
          const double fd = fdGrad(sv, sub, i, 1e-6);
          if(fabs(g.getVal(i) - fd) > 1e-5 * (1.0 + fabs(fd)))
          {
            ok = false;
            cout << "  param " << i << " analytic " << g.getVal(i) << " fd " << fd << endl;
          }
        }
        check(ok, "small minibatch (explicit-input path): analytic gradient matches finite differences");
      }
      sv.naturalGradientStep(0.5, sub);
      check(!sv.fullDataBuilt(), "a small minibatch with a mean never builds the full-data matrices");
    }

    // ---------- 5. refusals ----------
    {
      CMatrix X(6, 1), Y(6, 1), Z(3, 1);
      for(unsigned int i = 0; i < 6; i++)
      {
        X.setVal(i, i, 0);
        Y.setVal(i * 0.1, i, 0);
      }
      for(unsigned int i = 0; i < 3; i++)
        Z.setVal(2.0 * i, i, 0);
      CRbfKern k(1);
      CSvgp sv(&k, &X, &Y, Z, 1.0, 0);
      bool threw = false;
      try
      {
        CLinearMean wrong(2, 1);
        sv.setMean(wrong);
      }
      catch(ndlexceptions::Error&)
      {
        threw = true;
      }
      check(threw, "mean with the wrong input dimension is refused");
      CLinearMean lin(1, 1);
      sv.setMean(lin);
      threw = false;
      try
      {
        CMatrix mean, var;
        sv.marginalsAt(X, mean, var);
      }
      catch(ndlexceptions::Error&)
      {
        threw = true;
      }
      check(threw, "deep-GP hidden-layer marginals refuse a mean");
      sv.clearMean();
      check(!sv.hasMean(), "clearMean removes the mean");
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
