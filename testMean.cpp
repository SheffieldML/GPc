/* CIP-0042 Phase 1: mean functions in dense FTC regression.

   Gates (assert-and-verify tenet):
   - finite-difference gradients for every parameter of every Phase 1 mapping,
     with and without learnt output scales;
   - agreement with GPy fixtures (testdata/mean, CIP-0042 Phase 0): log marginal
     likelihood, gradients, predictions, in GPy's own parameter names;
   - the model with mean mu equals the model without a mean on y - mu(X);
   - stream round trip, parameter paths, fix masks;
   - every unsupported configuration is a typed refusal.
   Run from the repository root (fixtures are read from testdata/mean). */
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CMean.h"
#include "CNoise.h"
#include "ndlutil.h"

using namespace std;

namespace {

int failures = 0;

void check(bool ok, const string& label)
{
  if(ok)
    cout << "PASS " << label << endl;
  else
  {
    cout << "FAIL " << label << endl;
    failures++;
  }
}

void checkNear(double a, double b, double tol, const string& label)
{
  const bool ok = fabs(a - b) <= tol * (1.0 + fabs(b));
  if(!ok)
    cout << setprecision(12) << "  got " << a << " expected " << b << endl;
  check(ok, label);
}

// ---- tiny CSV helpers (fixtures are plain text) ----
vector<vector<string> > readCsv(const string& path, bool skipHeader)
{
  ifstream in(path.c_str());
  if(!in.is_open())
    throw ndlexceptions::Error("cannot open fixture " + path + " (run from the repository root)");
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

CMatrix readMatrix(const string& path)
{
  vector<vector<string> > r = readCsv(path, false);
  CMatrix M(r.size(), r[0].size());
  for(size_t i = 0; i < r.size(); i++)
    for(size_t j = 0; j < r[i].size(); j++)
      M.setVal(atof(r[i][j].c_str()), i, j);
  return M;
}

// GPy flat name -> GPc path.
string gpcPath(string name)
{
  const string pre = "GP_regression.";
  const string spre = "sparse_gp.";
  if(name.compare(0, pre.size(), pre) == 0)
    name = name.substr(pre.size());
  else if(name.compare(0, spre.size(), spre) == 0)
    name = name.substr(spre.size());
  if(name == "Gaussian_noise.variance")
    return "likelihood.variance";
  size_t b = name.find("[[");
  if(b != string::npos)
  {
    string idx = name.substr(b + 2, name.size() - b - 4); // "0 1" or "0"
    for(size_t k = 0; k < idx.size(); k++)
      if(idx[k] == ' ')
        idx[k] = ',';
    name = name.substr(0, b) + "[" + idx + "]";
  }
  if(name.compare(0, 4, "rbf.") == 0)
    return "kern." + name;
  return "mean_function." + name;
}

struct Fixture
{
  CMatrix X, Y, Xtest;
  string dir;
  explicit Fixture(const string& d)
    : X(readMatrix("testdata/mean/" + d + "/X.csv")),
      Y(readMatrix("testdata/mean/" + d + "/Y.csv")),
      Xtest(readMatrix("testdata/mean/" + d + "/Xtest.csv")),
      dir("testdata/mean/" + d) {}
};

CMean* makeMean(const string& caseName, unsigned int q, unsigned int D)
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

// Model owning its kernel and noise, for use in tests.
struct Model
{
  unique_ptr<CCmpndKern> kern;
  unique_ptr<CRbfKern> rbf;
  unique_ptr<CGaussianNoise> noise;
  unique_ptr<CGp> gp;
  CMatrix X, Y;
  Model(const CMatrix& Xin, const CMatrix& Yin) : X(Xin), Y(Yin)
  {
    kern.reset(new CCmpndKern(X));
    rbf.reset(new CRbfKern(X));
    kern->addKern(rbf.get());
    noise.reset(new CGaussianNoise(&Y));
    for(unsigned int i = 0; i < noise->getOutputDim(); i++)
      noise->setBiasVal(0.0, i);
    gp.reset(new CGp(kern.get(), noise.get(), &X, CGp::FTC, 0, 0));
    gp->setByPath("kern.rbf.variance", 1.3);
    gp->setByPath("kern.rbf.lengthscale", 0.8);
    gp->setLikelihoodVariance(0.05);
  }
};

// Sparse counterpart of Model: inducing inputs are every `stride`-th row of X.
struct SparseModel
{
  unique_ptr<CCmpndKern> kern;
  unique_ptr<CRbfKern> rbf;
  unique_ptr<CGaussianNoise> noise;
  unique_ptr<CGp> gp;
  CMatrix X, Y, Xu;
  SparseModel(const CMatrix& Xin, const CMatrix& Yin, int approx, unsigned int stride) : X(Xin), Y(Yin)
  {
    const unsigned int M = (X.getRows() + stride - 1) / stride;
    Xu.resize(M, X.getCols());
    for(unsigned int i = 0; i < M; i++)
      Xu.copyRowRow(i, X, i * stride);
    init(approx, M);
  }
  SparseModel(const CMatrix& Xin, const CMatrix& Yin, int approx, const CMatrix& Z) : X(Xin), Y(Yin), Xu(Z)
  {
    init(approx, Z.getRows());
  }
  // Inducing inputs equal to the data (stride 1) give the FTC limit.
  void init(int approx, unsigned int M)
  {
    kern.reset(new CCmpndKern(X));
    rbf.reset(new CRbfKern(X));
    kern->addKern(rbf.get());
    noise.reset(new CGaussianNoise(&Y));
    for(unsigned int i = 0; i < noise->getOutputDim(); i++)
      noise->setBiasVal(0.0, i);
    gp.reset(new CGp(kern.get(), noise.get(), &X, approx, M, 0));
    gp->setInducingVals(Xu);
    gp->setByPath("kern.rbf.variance", 1.3);
    gp->setByPath("kern.rbf.lengthscale", 0.8);
    gp->setLikelihoodVariance(0.05);
  }
};

// Finite-difference check of the optimiser-space gradient.
int checkGradient(CGp& model, const string& label, double tol = 1e-5)
{
  const unsigned int P = model.getOptNumParams();
  CMatrix a(1, P), g(1, P);
  model.getOptParams(a);
  g.zeros();
  model.computeObjectiveGradParams(g);
  int fail = 0;
  const double h = 1e-6;
  for(unsigned int p = 0; p < P; p++)
  {
    CMatrix ap(a), am(a);
    ap.setVal(a.getVal(p) + h, p);
    am.setVal(a.getVal(p) - h, p);
    model.setOptParams(ap);
    const double fp = model.computeObjectiveVal();
    model.setOptParams(am);
    const double fm = model.computeObjectiveVal();
    const double fd = (fp - fm) / (2 * h);
    if(fabs(fd - g.getVal(p)) > tol * (1.0 + fabs(fd)))
    {
      cout << "  param " << p << " analytic " << g.getVal(p) << " finite difference " << fd << endl;
      fail++;
    }
  }
  model.setOptParams(a);
  check(fail == 0, "gradient matches finite differences: " + label + " (" + ndlstrutil::itoa(P) + " params)");
  return fail;
}

CMatrix makeData(unsigned int N, unsigned int q, unsigned int D, CMatrix& Y)
{
  CMatrix X(N, q);
  Y.resize(N, D);
  for(unsigned int n = 0; n < N; n++)
  {
    double s = 0.0;
    for(unsigned int j = 0; j < q; j++)
    {
      const double v = -1.5 + 3.0 * (double)((n * 7 + j * 3) % N) / (double)N + 0.05 * j;
      X.setVal(v, n, j);
      s += v;
    }
    for(unsigned int d = 0; d < D; d++)
      Y.setVal(0.8 * s * (d + 1) + 0.3 * sin(2.0 * s) + 0.1 * (double)d + 0.02 * cos(5.0 * n), n, d);
  }
  return X;
}

void randomise(CMean& m, unsigned int seed)
{
  for(unsigned int i = 0; i < m.getNumParams(); i++)
    m.setParam(0.4 * sin(1.7 * (i + 1) + seed), i);
}

} // namespace

int main()
{
  try
  {
    // ---------- 1. finite-difference gradients ----------
    {
      CMatrix Y;
      CMatrix X = makeData(14, 2, 2, Y);
      for(int pass = 0; pass < 2; pass++)
      {
        const string tag = pass ? " (scales learnt)" : "";
        {
          Model M(X, Y);
          CConstantMean c(2, 2);
          randomise(c, 1);
          M.gp->setMean(c);
          if(pass) M.gp->setOutputScaleLearnt(true);
          checkGradient(*M.gp, "constant" + tag);
        }
        {
          Model M(X, Y);
          CLinearMean l(2, 2);
          randomise(l, 2);
          M.gp->setMean(l);
          if(pass) M.gp->setOutputScaleLearnt(true);
          checkGradient(*M.gp, "linear" + tag);
        }
        {
          Model M(X, Y);
          CLinearMean l(2, 2);
          CConstantMean c(2, 2);
          randomise(l, 3);
          randomise(c, 4);
          CAdditiveMean a(l, c);
          M.gp->setMean(a);
          if(pass) M.gp->setOutputScaleLearnt(true);
          checkGradient(*M.gp, "additive(linear, constant)" + tag);
        }
      }
      {
        Model M(X, Y);
        CIdentityMean id(2);
        M.gp->setMean(id);
        checkGradient(*M.gp, "identity (no mean parameters)");
      }
    }

    // ---------- 2. GPy fixtures ----------
    const char* cases[] = {"constant_1d", "linear_1d", "additive_1d", "linear_2d_2out", "additive_3d_2out"};
    for(size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++)
    {
      const string name = cases[c];
      Fixture fx(name);
      for(int stage = 0; stage < 2; stage++)
      {
        const string tag = stage ? "optimised" : "initial";
        Model M(fx.X, fx.Y);
        unique_ptr<CMean> mean(makeMean(name, fx.X.getCols(), fx.Y.getCols()));
        M.gp->setMean(*mean);
        vector<vector<string> > params = readCsv(fx.dir + "/params_" + tag + ".csv", true);
        // GPy's exact inference adds 1e-8 to the noise variance on the diagonal of K;
        // we reproduce that so the comparison is exact (checked against a numpy Cholesky).
        const double gpyNoiseJitter = 1e-8;
        for(size_t r = 0; r < params.size(); r++)
        {
          const string p = gpcPath(params[r][0]);
          double v = atof(params[r][1].c_str());
          if(p == "likelihood.variance")
            v += gpyNoiseJitter;
          M.gp->setByPath(p, v);
        }

        // Names: every GPy mean parameter is listed as a GPc path, in GPy's order.
        {
          vector<string> paths = M.gp->paramPaths();
          bool allThere = true;
          for(size_t r = 0; r < params.size(); r++)
          {
            const string p = gpcPath(params[r][0]);
            if(p.compare(0, 14, "mean_function.") != 0)
              continue;
            bool found = false;
            for(size_t k = 0; k < paths.size(); k++)
              if(paths[k] == p)
                found = true;
            allThere = allThere && found;
          }
          check(allThere, name + "/" + tag + ": GPy mean parameter names are GPc paths");
        }

        const double refLoglik = readMatrix(fx.dir + "/loglik_" + tag + ".csv").getVal(0, 0);
        checkNear(M.gp->logLikelihood(), refLoglik, 1e-8, name + "/" + tag + ": log marginal likelihood equals GPy");

        // Gradients in model units: finite differences through the paths against GPy's gradients.
        bool gradOk = true;
        for(size_t r = 0; r < params.size(); r++)
        {
          const string path = gpcPath(params[r][0]);
          const double v0 = atof(params[r][1].c_str()) + (path == "likelihood.variance" ? gpyNoiseJitter : 0.0);
          const double gRef = atof(params[r][2].c_str());
          const double h = 1e-6 * (1.0 + fabs(v0));
          M.gp->setByPath(path, v0 + h);
          const double lp = M.gp->logLikelihood();
          M.gp->setByPath(path, v0 - h);
          const double lm = M.gp->logLikelihood();
          M.gp->setByPath(path, v0);
          const double fd = (lp - lm) / (2 * h);
          // At the optimum GPy's noise gradient is optimiser residue, so only require it to be small.
          const bool noiseAtOptimum = (path == "likelihood.variance" && stage == 1);
          if(noiseAtOptimum ? fabs(fd) > 0.05 : fabs(fd - gRef) > 1e-4 * (1.0 + fabs(gRef)))
          {
            cout << "  " << path << ": finite difference " << fd << " GPy " << gRef << endl;
            gradOk = false;
          }
        }
        check(gradOk, name + "/" + tag + ": gradients equal GPy's in GPy's parameter units");

        // The analytic mean gradients (tail of the optimiser vector) equal GPy's.
        {
          const unsigned int P = M.gp->getOptNumParams();
          CMatrix g(1, P);
          g.zeros();
          M.gp->computeObjectiveGradParams(g);
          const unsigned int nm = M.gp->getMean()->getNumParams();
          bool ok = true;
          unsigned int k = 0;
          for(size_t r = 0; r < params.size(); r++)
          {
            if(gpcPath(params[r][0]).compare(0, 14, "mean_function.") != 0)
              continue;
            // objective is -log L, so the tail holds -dL/dtheta.
            const double analytic = -g.getVal(P - nm + k);
            const double gRef = atof(params[r][2].c_str());
            if(fabs(analytic - gRef) > 1e-7 * (1.0 + fabs(gRef)))
            {
              cout << "  mean param " << k << " analytic " << analytic << " GPy " << gRef << endl;
              ok = false;
            }
            k++;
          }
          check(ok && k == nm, name + "/" + tag + ": analytic mean gradients equal GPy's");
        }

        // Predictions.
        {
          CMatrix mu(fx.Xtest.getRows(), fx.Y.getCols()), var(fx.Xtest.getRows(), fx.Y.getCols());
          CMatrix ref = readMatrix(fx.dir + "/predict_" + tag + ".csv");
          CMatrix refF = readMatrix(fx.dir + "/predict_noiseless_" + tag + ".csv");
          const unsigned int D = fx.Y.getCols();
          M.gp->predictiveMeanVar(mu, var, fx.Xtest);
          bool ok = true;
          for(unsigned int i = 0; i < mu.getRows(); i++)
            for(unsigned int d = 0; d < D; d++)
              if(fabs(mu.getVal(i, d) - ref.getVal(i, d)) > 1e-7 * (1 + fabs(ref.getVal(i, d)))
                 || fabs(var.getVal(i, d) - ref.getVal(i, D)) > 1e-7 * (1 + fabs(ref.getVal(i, D))))
                ok = false;
          check(ok, name + "/" + tag + ": predictive mean and variance equal GPy");
          M.gp->latentMeanVar(mu, var, fx.Xtest);
          ok = true;
          for(unsigned int i = 0; i < mu.getRows(); i++)
            for(unsigned int d = 0; d < D; d++)
              if(fabs(mu.getVal(i, d) - refF.getVal(i, d)) > 1e-7 * (1 + fabs(refF.getVal(i, d)))
                 || fabs(var.getVal(i, d) - refF.getVal(i, D)) > 1e-7 * (1 + fabs(refF.getVal(i, D))))
                ok = false;
          check(ok, name + "/" + tag + ": latent mean and variance equal GPy");
          // The mean function itself, as GPy evaluates it.
          CMatrix refMu = readMatrix(fx.dir + "/mean_at_test_" + tag + ".csv");
          CMatrix mx(fx.Xtest.getRows(), D);
          M.gp->getMean()->compute(mx, fx.Xtest);
          check(mx.equals(refMu, 1e-9), name + "/" + tag + ": mean function values equal GPy");
        }
      }
    }

    // ---------- 2b. GPy SparseGPRegression (VarDTC = DTCVAR) with a mean function ----------
    {
      const char* sparseCases[] = {"sparse_linear_1d", "sparse_additive_2d_2out"};
      for(size_t c = 0; c < 2; c++)
      {
        const string name = sparseCases[c];
        Fixture fx(name);
        CMatrix Z = readMatrix(fx.dir + "/Z.csv");
        for(int stage = 0; stage < 2; stage++)
        {
          const string tag = stage ? "optimised" : "initial";
          SparseModel S(fx.X, fx.Y, CGp::DTCVAR, Z);
          const unsigned int D = fx.Y.getCols();
          unique_ptr<CMean> mean(makeMean(name.substr(7), fx.X.getCols(), D));
          S.gp->setMean(*mean);
          S.gp->setInducingFixed(true);
          vector<vector<string> > params = readCsv(fx.dir + "/params_" + tag + ".csv", true);
          for(size_t r = 0; r < params.size(); r++)
            S.gp->setByPath(gpcPath(params[r][0]), atof(params[r][1].c_str()));
          // At the optimum the noise is small and K_uu ill-conditioned (cond ~ 3e5): GPy's jitter then
          // moves its bound by ~5e-3 while GPc matches an exact numpy Titsias bound to 1e-10.
          const double tol = stage ? 2e-2 : 1e-6;
          const double refLoglik = readMatrix(fx.dir + "/loglik_" + tag + ".csv").getVal(0, 0);
          checkNear(S.gp->logLikelihood(), refLoglik, tol, name + "/" + tag + ": DTCVAR log marginal likelihood equals GPy VarDTC");

          // Predictions (GPy returns a single variance column).
          CMatrix mu(fx.Xtest.getRows(), D), var(fx.Xtest.getRows(), D);
          CMatrix ref = readMatrix(fx.dir + "/predict_" + tag + ".csv");
          CMatrix refF = readMatrix(fx.dir + "/predict_noiseless_" + tag + ".csv");
          S.gp->predictiveMeanVar(mu, var, fx.Xtest);
          bool ok = true;
          for(unsigned int i = 0; i < mu.getRows(); i++)
            for(unsigned int d = 0; d < D; d++)
              if(fabs(mu.getVal(i, d) - ref.getVal(i, d)) > tol * (1 + fabs(ref.getVal(i, d)))
                 || fabs(var.getVal(i, d) - ref.getVal(i, D)) > tol * (1 + fabs(ref.getVal(i, D))))
                ok = false;
          check(ok, name + "/" + tag + ": DTCVAR predictive mean and variance equal GPy");
          S.gp->latentMeanVar(mu, var, fx.Xtest);
          ok = true;
          for(unsigned int i = 0; i < mu.getRows(); i++)
            for(unsigned int d = 0; d < D; d++)
              if(fabs(mu.getVal(i, d) - refF.getVal(i, d)) > tol * (1 + fabs(refF.getVal(i, d)))
                 || fabs(var.getVal(i, d) - refF.getVal(i, D)) > tol * (1 + fabs(refF.getVal(i, D))))
                ok = false;
          check(ok, name + "/" + tag + ": DTCVAR latent mean and variance equal GPy");

          if(stage == 0)
          {
            // Gradients at the initial point (the optimum's gradients are optimiser residue).
            const unsigned int P = S.gp->getOptNumParams();
            const unsigned int nm = S.gp->getMean()->getNumParams();
            CMatrix g(1, P);
            g.zeros();
            S.gp->computeObjectiveGradParams(g);
            bool gok = true;
            unsigned int k = 0;
            for(size_t r = 0; r < params.size(); r++)
            {
              const string path = gpcPath(params[r][0]);
              const double gRef = atof(params[r][2].c_str());
              if(path.compare(0, 14, "mean_function.") == 0)
              {
                const double analytic = -g.getVal(P - nm + k);
                if(fabs(analytic - gRef) > 1e-5 * (1.0 + fabs(gRef)))
                {
                  cout << "  " << path << " analytic " << analytic << " GPy " << gRef << endl;
                  gok = false;
                }
                k++;
              }
              else
              {
                const double v0 = atof(params[r][1].c_str());
                const double h = 1e-6 * (1.0 + fabs(v0));
                S.gp->setByPath(path, v0 + h);
                const double lp = S.gp->logLikelihood();
                S.gp->setByPath(path, v0 - h);
                const double lm = S.gp->logLikelihood();
                S.gp->setByPath(path, v0);
                const double fd = (lp - lm) / (2 * h);
                if(fabs(fd - gRef) > 1e-4 * (1.0 + fabs(gRef)))
                {
                  cout << "  " << path << " finite difference " << fd << " GPy " << gRef << endl;
                  gok = false;
                }
              }
            }
            check(gok && k == nm, name + ": DTCVAR gradients equal GPy's");
          }
        }
      }
    }

    // ---------- 3. y with mean mu  ==  y - mu(X) without a mean ----------
    {
      CMatrix Y;
      CMatrix X = makeData(16, 2, 2, Y);
      CLinearMean l(2, 2);
      CConstantMean c(2, 2);
      randomise(l, 5);
      randomise(c, 6);
      CAdditiveMean a(l, c);
      Model with(X, Y);
      with.gp->setMean(a);
      CMatrix mx(X.getRows(), 2);
      a.compute(mx, X);
      CMatrix Ys(Y);
      Ys.axpy(mx, -1.0);
      Model without(X, Ys);
      checkNear(with.gp->logLikelihood(), without.gp->logLikelihood(), 1e-12, "mean(y) equals no-mean(y - mu): log likelihood");
      CMatrix Xs(5, 2);
      for(unsigned int i = 0; i < 5; i++)
        for(unsigned int j = 0; j < 2; j++)
          Xs.setVal(-1.0 + 0.5 * i + 0.1 * j, i, j);
      CMatrix m1(5, 2), v1(5, 2), m0(5, 2), v0(5, 2), mxs(5, 2);
      with.gp->latentMeanVar(m1, v1, Xs);
      without.gp->latentMeanVar(m0, v0, Xs);
      a.compute(mxs, Xs);
      m0.axpy(mxs, 1.0);
      check(m1.equals(m0, 1e-10), "mean(y) equals no-mean(y - mu) + mu(X*): latent mean");
      check(v1.equals(v0, 1e-10), "mean does not change the latent variance");
      // out() (map interface) adds the mean too.
      CMatrix yp(5, 2);
      with.gp->out(yp, Xs);
      CMatrix yp0(5, 2);
      without.gp->out(yp0, Xs);
      yp0.axpy(mxs, 1.0);
      check(yp.equals(yp0, 1e-10), "out() includes the mean");
      // With output scales != 1 and a bias the mean acts on the latent function.
      with.gp->setScaleVal(2.0, 0);
      with.gp->setScaleVal(0.5, 1);
      const double s0 = with.gp->getScaleVal(0), s1 = with.gp->getScaleVal(1);
      CMatrix Yt(Y);
      for(unsigned int n = 0; n < Yt.getRows(); n++)
      {
        Yt.setVal((Y.getVal(n, 0)) / s0 - mx.getVal(n, 0), n, 0);
        Yt.setVal((Y.getVal(n, 1)) / s1 - mx.getVal(n, 1), n, 1);
      }
      Model scaled(X, Yt);
      // log likelihood of y under scaled model differs by the Jacobian terms only if scales are learnt;
      // compare the quadratic form through predictions instead.
      CMatrix ms(5, 2), vs(5, 2), mu0(5, 2), vu0(5, 2);
      with.gp->latentMeanVar(ms, vs, Xs);
      scaled.gp->latentMeanVar(mu0, vu0, Xs);
      bool ok = true;
      for(unsigned int i = 0; i < 5; i++)
      {
        ok = ok && fabs(ms.getVal(i, 0) - s0 * (mu0.getVal(i, 0) + mxs.getVal(i, 0))) < 1e-9;
        ok = ok && fabs(ms.getVal(i, 1) - s1 * (mu0.getVal(i, 1) + mxs.getVal(i, 1))) < 1e-9;
      }
      check(ok, "scale/bias: E[f*] = scale (k*' alpha + mu(X*)) + bias");
    }

    // ---------- 3b. identities with bias ----------
    {
      CMatrix Y;
      CMatrix X = makeData(14, 2, 2, Y);
      Model none(X, Y);
      Model zero(X, Y);
      CConstantMean z(2, 2);
      zero.gp->setMean(z);
      checkNear(zero.gp->logLikelihood(), none.gp->logLikelihood(), 1e-14, "zero constant mean equals no mean");
      Model viaBias(X, Y);
      viaBias.gp->setBiasVal(0.7, 0);
      viaBias.gp->setBiasVal(-0.3, 1);
      Model viaMean(X, Y);
      CConstantMean c(2, 2);
      c.setParam(0.7, 0);
      c.setParam(-0.3, 1);
      viaMean.gp->setMean(c);
      checkNear(viaMean.gp->logLikelihood(), viaBias.gp->logLikelihood(), 1e-12, "constant mean equals bias: log likelihood");
    }

    // ---------- 4. stream round trip ----------
    {
      CMatrix Y;
      CMatrix X = makeData(10, 2, 2, Y);
      CLinearMean l(2, 2);
      CConstantMean c(2, 2);
      randomise(l, 7);
      randomise(c, 8);
      CAdditiveMean a(l, c);
      Model M(X, Y);
      M.gp->setMean(a);
      stringstream ss;
      M.gp->toStream(ss);
      CGp loaded;
      loaded.fromStream(ss);
      check(loaded.hasMean() && loaded.getMean()->equals(a), "stream round trip preserves a nested additive mean");
      // (CGp::equals compares lazily computed state that differs even without a mean, so
      // compare the optimiser vector; a streamed model carries no data.)
      {
        const unsigned int P = M.gp->getOptNumParams();
        CMatrix p0(1, P), p1(1, loaded.getOptNumParams());
        M.gp->getOptParams(p0);
        loaded.getOptParams(p1);
        check(P == loaded.getOptNumParams() && p0.equals(p1, 1e-12), "stream round trip: optimiser parameters equal");
      }
      Model plain(X, Y);
      stringstream ss2;
      plain.gp->toStream(ss2);
      check(ss2.str().find("meanFunction") == string::npos, "no mean function: stream has no meanFunction key");
      CGp loaded2;
      loaded2.fromStream(ss2);
      check(!loaded2.hasMean(), "stream without a mean loads as zero mean");
    }

    // ---------- 5. paths and fix masks ----------
    {
      CMatrix Y;
      CMatrix X = makeData(10, 2, 2, Y);
      CLinearMean l(2, 2);
      CConstantMean c(2, 2);
      CAdditiveMean a(l, c);
      Model M(X, Y);
      const unsigned int P0 = M.gp->getOptNumParams();
      M.gp->setMean(a);
      check(M.gp->getOptNumParams() == P0 + 6, "mean parameters add to the optimiser vector");
      vector<string> paths = M.gp->paramPaths();
      bool has = false;
      for(size_t i = 0; i < paths.size(); i++)
        if(paths[i] == "mean_function.mapping.linmap.A[1,0]")
          has = true;
      check(has, "paramPaths lists GPy-named mean parameters");
      M.gp->setByPath("mean_function.mapping.constmap.C[1]", 0.75);
      checkNear(M.gp->getByPath("mean_function.mapping.constmap.C[1]"), 0.75, 1e-14, "set/get by mean path");
      M.gp->fix("mean_function.mapping.linmap.A[0,0]");
      check(M.gp->isFixed("mean_function.mapping.linmap.A[0,0]") && M.gp->getOptNumParams() == P0 + 5,
            "fix removes a mean parameter from the optimiser vector");
      checkGradient(*M.gp, "with a fixed mean parameter");
      M.gp->unfix("mean_function.mapping.linmap.A[0,0]");
      check(M.gp->getOptNumParams() == P0 + 6, "unfix restores it");
      bool threw = false;
      try { M.gp->getByPath("mean_function.nonsense"); } catch(ndlexceptions::Error&) { threw = true; }
      check(threw, "unknown mean path throws");
      // two constants: paramz numbers the second.
      CConstantMean c1(2, 2), c2(2, 2);
      CAdditiveMean cc(c1, c2);
      vector<string> names;
      cc.paramNames(names);
      check(names.size() == 4 && names[0] == "mapping.constmap.C[0]" && names[2] == "mapping.constmap_1.C[0]",
            "duplicate siblings are numbered constmap, constmap_1");
    }

    // ---------- 7. sparse approximations ----------
    {
      const int approxes[] = {CGp::DTC, CGp::DTCVAR, CGp::FITC, CGp::PITC};
      const char* approxNames[] = {"DTC", "DTCVAR", "FITC", "PITC"};
      const int modes[] = {CGp::SparseLinalgLegacy, CGp::SparseLinalgStableFactor, CGp::SparseLinalgLQ};
      const char* modeNames[] = {"legacy", "stable", "lq"};
      for(int a = 0; a < 4; a++)
      {
        for(int md = 0; md < 3; md++)
        {
          CMatrix Y;
          CMatrix X = makeData(24, 2, 2, Y);
          SparseModel S(X, Y, approxes[a], 3);
          S.gp->setSparseLinalgMode(modes[md]);
          CLinearMean l(2, 2);
          CConstantMean c(2, 2);
          randomise(l, 11);
          randomise(c, 12);
          CAdditiveMean am(l, c);
          S.gp->setMean(am);
          S.gp->setInducingFixed(true);
          // The legacy A = K_uf K_fu + K_uu/beta path is ill-conditioned: its finite differences
          // are only good to ~1e-3 even for the kernel parameters without any mean (checked below).
          const double tol = (modes[md] == CGp::SparseLinalgLegacy) ? 1e-3 : 1e-5;
          checkGradient(*S.gp, string(approxNames[a]) + "/" + modeNames[md] + " additive mean, fixed inducing", tol);
          S.gp->setInducingFixed(false);
          checkGradient(*S.gp, string(approxNames[a]) + "/" + modeNames[md] + " additive mean, learnt inducing",
                        modes[md] == CGp::SparseLinalgLegacy ? 1e-2 : 1e-5);
        }
        // Baseline: legacy mode without any mean shows the same finite-difference slack.
        {
          CMatrix Y;
          CMatrix X = makeData(24, 2, 2, Y);
          SparseModel S(X, Y, approxes[a], 3);
          S.gp->setSparseLinalgMode(CGp::SparseLinalgLegacy);
          S.gp->setInducingFixed(true);
          checkGradient(*S.gp, string(approxNames[a]) + "/legacy without a mean (baseline), fixed inducing", 1e-3);
          S.gp->setInducingFixed(false);
          checkGradient(*S.gp, string(approxNames[a]) + "/legacy without a mean (baseline), learnt inducing", 1e-2);
        }
        // Mean equals no mean on y - mu(X).
        {
          CMatrix Y;
          CMatrix X = makeData(24, 2, 2, Y);
          CLinearMean l(2, 2);
          randomise(l, 13);
          SparseModel with(X, Y, approxes[a], 3);
          with.gp->setMean(l);
          CMatrix mx(24, 2);
          l.compute(mx, X);
          CMatrix Ys(Y);
          Ys.axpy(mx, -1.0);
          SparseModel without(X, Ys, approxes[a], 3);
          checkNear(with.gp->logLikelihood(), without.gp->logLikelihood(), 1e-12,
                    string(approxNames[a]) + ": mean(y) equals no-mean(y - mu)");
          CMatrix Xs(4, 2), m1(4, 2), v1(4, 2), m0(4, 2), v0(4, 2), mxs(4, 2);
          for(unsigned int i = 0; i < 4; i++)
            for(unsigned int j = 0; j < 2; j++)
              Xs.setVal(-1.0 + 0.6 * i + 0.1 * j, i, j);
          with.gp->latentMeanVar(m1, v1, Xs);
          without.gp->latentMeanVar(m0, v0, Xs);
          l.compute(mxs, Xs);
          m0.axpy(mxs, 1.0);
          check(m1.equals(m0, 1e-10) && v1.equals(v0, 1e-10), string(approxNames[a]) + ": prediction adds mu(X*), variance unchanged");
        }
        // Inducing inputs equal to the data: the sparse model equals FTC with the same mean.
        {
          CMatrix Y;
          CMatrix X = makeData(12, 2, 2, Y);
          CLinearMean l(2, 2);
          CConstantMean c(2, 2);
          randomise(l, 14);
          randomise(c, 15);
          CAdditiveMean am(l, c);
          SparseModel S(X, Y, approxes[a], 1);
          S.gp->setMean(am);
          Model F(X, Y);
          F.gp->setMean(am);
          checkNear(S.gp->logLikelihood(), F.gp->logLikelihood(), 1e-5,
                    string(approxNames[a]) + " with Z = X equals FTC: log likelihood");
          const unsigned int P = S.gp->getOptNumParams();
          const unsigned int nm = am.getNumParams();
          CMatrix gs(1, P);
          gs.zeros();
          S.gp->computeObjectiveGradParams(gs);
          const unsigned int PF = F.gp->getOptNumParams();
          CMatrix gf(1, PF);
          gf.zeros();
          F.gp->computeObjectiveGradParams(gf);
          bool ok = true;
          for(unsigned int k = 0; k < nm; k++)
            if(fabs(gs.getVal(P - nm + k) - gf.getVal(PF - nm + k)) > 1e-4 * (1.0 + fabs(gf.getVal(PF - nm + k))))
              ok = false;
          check(ok, string(approxNames[a]) + " with Z = X equals FTC: mean gradients");
        }
      }
      // Learnt output scales are refused with a sparse approximation and a mean.
      {
        CMatrix Y;
        CMatrix X = makeData(12, 2, 1, Y);
        CConstantMean c(2, 1);
        SparseModel S(X, Y, CGp::DTC, 2);
        S.gp->setMean(c);
        bool threw = false;
        try { S.gp->setOutputScaleLearnt(true); } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(threw, "sparse + mean + learnt output scale is refused");
      }
    }

    // ---------- 8. the remaining mappings: GPy forward values, gradients and gradX ----------
    {
      struct MapCase { const char* name; };
      const char* mapCases[] = {"map_mlp_2d_2out", "map_kernel_2d_2out", "map_piecewise_1d", "map_compound_2d_2out"};
      for(size_t c = 0; c < 4; c++)
      {
        const string name = mapCases[c];
        const string dir = "testdata/mean/" + name;
        CMatrix X = readMatrix(dir + "/X.csv");
        CMatrix dLdF = readMatrix(dir + "/dLdF.csv");
        CMatrix Fref = readMatrix(dir + "/F.csv");
        CMatrix gXref = readMatrix(dir + "/gradX.csv");
        const unsigned int q = X.getCols(), D = dLdF.getCols();
        unique_ptr<CMean> mean;
        CRbfKern rbf(q);
        if(name == "map_mlp_2d_2out")
          mean.reset(new CMlpMean(2, 2, 3));
        else if(name == "map_kernel_2d_2out")
        {
          rbf.setByPath("variance", 1.1);
          rbf.setByPath("lengthscale", 0.9);
          mean.reset(new CKernelMean(rbf, readMatrix(dir + "/Z.csv"), D));
        }
        else if(name == "map_piecewise_1d")
          mean.reset(new CPiecewiseLinearMean(vector<double>(4, 0.0), vector<double>(4, 0.0)));
        else
        {
          CMlpMean first(2, 3, 2);
          CLinearMean second(3, 2);
          mean.reset(new CCompoundMean(first, second));
        }
        vector<vector<string> > params = readCsv(dir + "/params.csv", true);
        vector<string> ours;
        mean->paramNames(ours);
        bool namesOk = ours.size() == params.size() && mean->getNumParams() == params.size();
        for(size_t r = 0; r < params.size() && namesOk; r++)
        {
          string nm = params[r][0];
          const size_t b = nm.find("[[");
          if(b != string::npos)
          {
            string idx = nm.substr(b + 2, nm.size() - b - 4);
            for(size_t k = 0; k < idx.size(); k++)
              if(idx[k] == ' ')
                idx[k] = ',';
            nm = nm.substr(0, b) + "[" + idx + "]";
          }
          namesOk = (ours[r] == nm);
        }
        check(namesOk, name + ": parameter names and order equal GPy's");
        if(!namesOk)
          continue;
        for(size_t r = 0; r < params.size(); r++)
          mean->setParam(atof(params[r][1].c_str()), (unsigned int)r);

        CMatrix F(X.getRows(), D);
        mean->compute(F, X);
        check(F.equals(Fref, 1e-12), name + ": forward values equal GPy");
        CMatrix g(1, mean->getNumParams());
        mean->gradParams(g, dLdF, X);
        bool gok = true;
        for(size_t r = 0; r < params.size(); r++)
          if(fabs(g.getVal((unsigned int)r) - atof(params[r][2].c_str())) > 1e-10 * (1.0 + fabs(atof(params[r][2].c_str()))))
            gok = false;
        check(gok, name + ": parameter gradients equal GPy's");
        CMatrix gX(X.getRows(), q);
        mean->gradX(gX, dLdF, X);
        check(gX.equals(gXref, 1e-10), name + ": gradX equals GPy's");

        // Finite differences of sum(dLdF .* mu) for both parameters and inputs.
        auto objective = [&](const CMean& mm, const CMatrix& Xin) {
          CMatrix Fm(Xin.getRows(), D);
          mm.compute(Fm, Xin);
          double s = 0.0;
          for(unsigned int n = 0; n < Fm.getRows(); n++)
            for(unsigned int d = 0; d < D; d++)
              s += dLdF.getVal(n, d) * Fm.getVal(n, d);
          return s;
        };
        bool fdOk = true;
        unique_ptr<CMean> work(mean->clone());
        for(unsigned int k = 0; k < work->getNumParams(); k++)
        {
          const double v0 = work->getParam(k), h = 1e-6;
          work->setParam(v0 + h, k);
          const double fp = objective(*work, X);
          work->setParam(v0 - h, k);
          const double fm = objective(*work, X);
          work->setParam(v0, k);
          if(fabs((fp - fm) / (2 * h) - g.getVal(k)) > 1e-6 * (1.0 + fabs(g.getVal(k))))
            fdOk = false;
        }
        check(fdOk, name + ": parameter gradients match finite differences");
        bool fdX = true;
        for(unsigned int n = 0; n < X.getRows() && fdX; n++)
          for(unsigned int j = 0; j < q; j++)
          {
            CMatrix Xp(X), Xm(X);
            const double h = 1e-6;
            Xp.setVal(X.getVal(n, j) + h, n, j);
            Xm.setVal(X.getVal(n, j) - h, n, j);
            if(fabs((objective(*mean, Xp) - objective(*mean, Xm)) / (2 * h) - gX.getVal(n, j)) > 1e-6 * (1.0 + fabs(gX.getVal(n, j))))
              fdX = false;
          }
        check(fdX, name + ": gradX matches finite differences");

        // Stream round trip through the factory.
        stringstream ss;
        mean->toStream(ss);
        unique_ptr<CMean> back(readMeanFromStream(ss));
        check(back->equals(*mean), name + ": stream round trip");
        CMatrix F2(X.getRows(), D);
        back->compute(F2, X);
        check(F2.equals(F, 1e-14), name + ": streamed mean computes the same values");
      }
      // A mapping in a model: the kernel mean works inside CGp.
      {
        CMatrix Y;
        CMatrix X = makeData(14, 2, 2, Y);
        CRbfKern rbfm(2);
        CMatrix Zb = readMatrix("testdata/mean/map_kernel_2d_2out/Z.csv");
        CKernelMean km(rbfm, Zb, 2);
        randomise(km, 21);
        Model M(X, Y);
        M.gp->setMean(km);
        checkGradient(*M.gp, "kernel mean inside CGp");
        CMlpMean mlp(2, 2, 3);
        randomise(mlp, 22);
        Model M2(X, Y);
        M2.gp->setMean(mlp);
        checkGradient(*M2.gp, "MLP mean inside CGp");
      }
    }

    // ---------- 6. refusals ----------
    {
      CMatrix Y;
      CMatrix X = makeData(10, 2, 1, Y);
      CConstantMean c(2, 1);
      {
        Model M(X, Y);
        M.gp->setMean(c);
        bool threw = false;
        try { M.gp->setApproximationType(CGp::DTC); threw = false; } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(!threw, "sparse approximation after a mean function is accepted");
        threw = false;
        try { M.gp->setEpInference(true); } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(threw, "EP with a mean function is refused");
        threw = false;
        try { M.gp->setOptimiseX(true); } catch(ndlexceptions::NotImplementedError&) { threw = true; }
        check(threw, "optimising inputs with a mean function is refused");
      }
      {
        Model M(X, Y);
        CConstantMean wrongOut(2, 2);
        CConstantMean wrongIn(3, 1);
        bool t1 = false, t2 = false;
        try { M.gp->setMean(wrongOut); } catch(...) { t1 = true; }
        try { M.gp->setMean(wrongIn); } catch(...) { t2 = true; }
        check(t1 && t2, "dimension mismatch between mean and data is refused");
      }
    }
  }
  catch(ndlexceptions::Error& err)
  {
    cout << "EXCEPTION: " << err.getMessage() << endl;
    return 2;
  }
  cout << (failures == 0 ? "ALL PASS" : "FAILURES") << " (" << failures << " failed)" << endl;
  return failures == 0 ? 0 : 1;
}
