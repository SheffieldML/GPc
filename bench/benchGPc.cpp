/* CIP-0013: GPc-side objective+gradient timing (q=2 spherical RBF + white).
 * Prints one key=value line for harness aggregation. Shared data comes from
 * run_bench.py (--data-dir); without it, a portable protocol fill is used.
 *
 * Protocol metric (cip0013.md): median wall time of setOptParams + one
 * objective-plus-gradient evaluation, with parameters perturbed between
 * repeats so CIP-0009 / kernel caches cannot reuse factorisations. The
 * printed ll is always evaluated at the unperturbed protocol parameters
 * so run_bench.py's agreement gate stays meaningful.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "CGp.h"
#include "CSvgp.h"
#include "CDeepGp.h"
#include "CKern.h"
#include "CNoise.h"
#include "CMatrix.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

// Portable LCG so C++ and Python can regenerate the same toy without files.
unsigned int lcgNext(unsigned int& state)
{
  state = 1664525u * state + 1013904223u;
  return state;
}
double lcgUniform(unsigned int& state)
{
  return (lcgNext(state) & 0x00ffffffu) / double(0x01000000u);
}

void fillProtocol(CMatrix& X, CMatrix& y, CMatrix& Xu,
                  unsigned int N, unsigned int q, unsigned int M, unsigned seed)
{
  unsigned int state = seed;
  X.resize(N, q);
  y.resize(N, 1);
  for(unsigned int n = 0; n < N; n++)
  {
    double s = 0.0;
    for(unsigned int d = 0; d < q; d++)
    {
      // Uniform on [-3, 3].
      double v = -3.0 + 6.0 * lcgUniform(state);
      X.setVal(v, n, d);
      s += sin(v);
    }
    // Observation noise std 0.1 (variance 0.01).
    double eps = 0.1 * (2.0 * lcgUniform(state) - 1.0) * sqrt(3.0); // rough; data-dir preferred
    y.setVal(s + eps, n, 0);
  }
  // Evenly spaced inducing subset (deterministic; run_bench.py overrides via files).
  Xu.resize(M, q);
  for(unsigned int i = 0; i < M; i++)
  {
    unsigned int idx = (M == 1) ? 0 : (i * (N - 1)) / (M - 1);
    for(unsigned int d = 0; d < q; d++)
      Xu.setVal(X.getVal(idx, d), i, d);
  }
}

bool loadTxt(CMatrix& A, const string& path)
{
  ifstream in(path.c_str());
  if(!in)
    return false;
  vector<vector<double> > rows;
  string line;
  while(getline(in, line))
  {
    if(line.empty() || line[0] == '#')
      continue;
    istringstream iss(line);
    vector<double> r;
    double v;
    while(iss >> v)
      r.push_back(v);
    if(!r.empty())
      rows.push_back(r);
  }
  if(rows.empty())
    return false;
  const unsigned int ncols = (unsigned)rows[0].size();
  A.resize((unsigned)rows.size(), ncols);
  for(unsigned int i = 0; i < rows.size(); i++)
  {
    if(rows[i].size() != ncols)
      return false;
    for(unsigned int j = 0; j < ncols; j++)
      A.setVal(rows[i][j], i, j);
  }
  return true;
}

CGp* makeModel(const string& kind, CMatrix* X, CMatrix* y, CKern* kern, CNoise* noise,
               unsigned int M)
{
  if(kind == "ftc")
    return new CGp(kern, noise, X, CGp::FTC, 0, 0);
  if(kind == "dtcvar")
    return new CGp(kern, noise, X, CGp::DTCVAR, M, 0);
  if(kind == "fitc")
    return new CGp(kern, noise, X, CGp::FITC, M, 0);
  throw ndlexceptions::Error("unknown model kind: " + kind);
}

double median(vector<double>& v)
{
  sort(v.begin(), v.end());
  size_t n = v.size();
  if(n % 2)
    return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Cache-busting step: distinct from the base vector on every repeat so
// invalidate-on-param-change paths recompute K / factorisations.
void perturbFromBase(CMatrix& p, const CMatrix& p0, unsigned int rep)
{
  const unsigned int n = p0.getCols();
  p.resize(1, n);
  for(unsigned int i = 0; i < n; i++)
  {
    const double v = p0.getVal(i);
    const double h = 1e-6 * (1.0 + fabs(v)) * (1.0 + 0.01 * double(rep + 1));
    const double sign = ((rep + i) % 2 == 0) ? 1.0 : -1.0;
    p.setVal(v + sign * h, i);
  }
}

}  // namespace

int main(int argc, char** argv)
{
  string kind = "ftc";
  string kernName = "rbf";  // CIP-002D QW8: rbf (default), mlp or relu
  string sparseLinalg = "stable";  // CIP-0056 shipped default | lq | legacy
  string dataDir;
  unsigned int N = 1000;
  unsigned int q = 2;
  unsigned int M = 50;
  unsigned int reps = 7;
  unsigned int warm = 2;
  bool inducingFixed = false;
  // CIP-003F A6: synthetic deep GP (no download): N x q inputs uniform on [0,1],
  // `out` one-hot outputs, one step = objectiveGradBatch on a random batch.
  unsigned int layers = 3, hidden = 20, batch = 256, outDim = 10;
  string inducingKind = "points";
  // CIP-0040 Phase 1c: convgp = deep GP with a convolutional first layer on side x side images.
  unsigned int patchSide = 5, convStride = 1, diagSamples = 0;
  for(int i = 1; i < argc; i++)
  {
    if(!strcmp(argv[i], "--kind") && i + 1 < argc)
      kind = argv[++i];
    else if(!strcmp(argv[i], "--kern") && i + 1 < argc)
      kernName = argv[++i];
    else if(!strcmp(argv[i], "--sparse-linalg") && i + 1 < argc)
      sparseLinalg = argv[++i];
    else if(!strcmp(argv[i], "--N") && i + 1 < argc)
      N = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--q") && i + 1 < argc)
      q = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--M") && i + 1 < argc)
      M = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--reps") && i + 1 < argc)
      reps = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--warm") && i + 1 < argc)
      warm = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--data-dir") && i + 1 < argc)
      dataDir = argv[++i];
    else if(!strcmp(argv[i], "--inducing-fixed"))
      inducingFixed = true;
    else if(!strcmp(argv[i], "--layers") && i + 1 < argc)
      layers = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--hidden") && i + 1 < argc)
      hidden = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--batch") && i + 1 < argc)
      batch = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--out") && i + 1 < argc)
      outDim = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--inducing") && i + 1 < argc)
      inducingKind = argv[++i];
    else if(!strcmp(argv[i], "--patch") && i + 1 < argc)
      patchSide = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--stride") && i + 1 < argc)
      convStride = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--diag-samples") && i + 1 < argc)
      diagSamples = (unsigned)atoi(argv[++i]);
    else if(!strcmp(argv[i], "--help"))
    {
      cout << "Usage: benchGPc [--kind ftc|dtcvar|fitc|svgp|deepgp|convgp] [--kern rbf|mlp|relu]\n"
           << "                [--sparse-linalg lq|stable|legacy]\n"
           << "                [--N N] [--q q] [--M M] [--reps R] [--warm W]\n"
           << "                [--data-dir DIR] [--inducing-fixed]\n"
           << "  deepgp: [--layers L] [--hidden H] [--batch B] [--out D]\n"
           << "          [--inducing points|weightspace]  (kernel via --kern rbf|mlp|relu)\n"
           << "  convgp: [--q side^2] [--patch p] [--stride t] [--diag-samples S] [--hidden H] [--batch B]\n"
           << "Checked-build timings: make CHECKS=full bench && ./benchGPc ...\n"
           << "  (gpc_checks=on|off is printed; RELEASE=1 is the competitive path)\n";
      return 0;
    }
  }

  if(kind == "convgp")
  {
    // One objectiveGradBatch step of a 2-layer deep GP whose first layer is a
    // convolutional kernel with inducing patches (q = side*side greyscale pixels).
    srand(13);
    unsigned int side = 1;
    while(side * side < q)
      ++side;
    if(side * side != q)
    {
      cerr << "benchGPc: convgp needs --q to be a perfect square (image side^2)" << endl;
      return 2;
    }
    CMatrix Xd(N, q), Yd(N, outDim);
    Yd.zeros();
    for(unsigned int i = 0; i < N; i++)
    {
      for(unsigned int d = 0; d < q; d++)
        Xd.setVal((double)rand() / (double)RAND_MAX, i, d);
      Yd.setVal(1.0, i, (unsigned)rand() % outDim);
    }
    CRbfKern base(patchSide * patchSide);
    base.setInitParam();
    CConvKern conv(base, side, side, 1, patchSide, patchSide, convStride, CConvKern::WEIGHTS_LEARNED);
    if(diagSamples > 0)
      conv.setDiagEstimator(diagSamples, 1);
    CRbfKern top(hidden);
    top.setInitParam();
    vector<CKern*> kerns = {&conv, &top};
    CDeepGp dgp(Xd, Yd, kerns, vector<unsigned int>{q, hidden, outDim}, vector<unsigned int>{M, M},
                10.0, 1.0, 0);
    dgp.setLayerInducingType(0, "patches");
    CMatrix g;
    vector<unsigned int> idx(batch);
    auto fillBatch = [&](unsigned int rep) {
      for(unsigned int k = 0; k < batch; k++)
        idx[k] = (unsigned)(((unsigned long)rep * 7919u + (unsigned long)k * 104729u) % N);
    };
    for(unsigned int w = 0; w < warm; w++)
    {
      fillBatch(w);
      (void)dgp.objectiveGradBatch(idx, g);
    }
    vector<double> times;
    for(unsigned int r = 0; r < reps; r++)
    {
      fillBatch(warm + r);
      conv.advanceDiagSeed();
      auto t0 = chrono::steady_clock::now();
      (void)dgp.objectiveGradBatch(idx, g);
      auto t1 = chrono::steady_clock::now();
      times.push_back(chrono::duration<double, milli>(t1 - t0).count());
    }
    cout << "kind=convgp"
         << " kern=conv"
         << " inducing=patches"
         << " layers=2"
         << " N=" << N
         << " q=" << q
         << " M=" << M
         << " P=" << conv.numPatches()
         << " stride=" << convStride
         << " diag_samples=" << diagSamples
         << " hidden=" << hidden
         << " batch=" << batch
         << " nparams=" << g.getCols()
         << " ll=0"
         << " median_ms=" << median(times)
         << " allocs_per_eval=0"
         << " reps=" << reps
         << " threads=see_OPENBLAS_NUM_THREADS"
         << endl;
    return 0;
  }

  if(kind == "deepgp")
  {
    // Synthetic deep GP step timing (CIP-003F A6).
    srand(13);
    CMatrix Xd(N, q), Yd(N, outDim);
    Yd.zeros();
    for(unsigned int i = 0; i < N; i++)
    {
      for(unsigned int d = 0; d < q; d++)
        Xd.setVal((double)rand() / (double)RAND_MAX, i, d);
      Yd.setVal(1.0, i, (unsigned)rand() % outDim);
    }
    vector<unsigned int> dims(layers + 1, hidden);
    dims[0] = q;
    dims[layers] = outDim;
    vector<unsigned int> Ms(layers, M);
    vector<CKern*> kerns;
    CMatrix Xdummy(1, 1);
    for(unsigned int l = 0; l < layers; l++)
    {
      CKern* k;
      if(kernName == "mlp")
        k = new CMlpKern(dims[l]);
      else if(kernName == "relu")
        k = new CReluKern(dims[l]);
      else
        k = new CRbfKern(dims[l]);
      kerns.push_back(k);
    }
    CDeepGp dgp(Xd, Yd, kerns, dims, Ms, 10.0, 1.0, 0);
    if(inducingKind != "points")
      for(unsigned int l = 0; l < layers; l++)
        dgp.setLayerInducingType(l, inducingKind);
    CMatrix g;
    vector<unsigned int> idx(batch);
    auto fillBatch = [&](unsigned int rep) {
      for(unsigned int k = 0; k < batch; k++)
        idx[k] = (unsigned)(((unsigned long)rep * 7919u + (unsigned long)k * 104729u) % N);
    };
    for(unsigned int w = 0; w < warm; w++)
    {
      fillBatch(w);
      (void)dgp.objectiveGradBatch(idx, g);
    }
    vector<double> times;
    for(unsigned int r = 0; r < reps; r++)
    {
      fillBatch(warm + r);
      auto t0 = chrono::steady_clock::now();
      (void)dgp.objectiveGradBatch(idx, g);
      auto t1 = chrono::steady_clock::now();
      times.push_back(chrono::duration<double, milli>(t1 - t0).count());
    }
    cout << "kind=deepgp"
         << " kern=" << kernName
         << " inducing=" << inducingKind
         << " layers=" << layers
         << " N=" << N
         << " q=" << q
         << " M=" << M
         << " hidden=" << hidden
         << " batch=" << batch
         << " nparams=" << g.getCols()
         << " ll=0"
         << " median_ms=" << median(times)
         << " allocs_per_eval=0"
         << " reps=" << reps
         << " threads=see_OPENBLAS_NUM_THREADS"
         << endl;
    for(unsigned int l = 0; l < layers; l++)
      delete kerns[l];
    return 0;
  }

  CMatrix X, y, Xu;
  if(!dataDir.empty())
  {
    if(!loadTxt(X, dataDir + "/X.txt") || !loadTxt(y, dataDir + "/y.txt"))
    {
      cerr << "benchGPc: failed to load X.txt/y.txt from " << dataDir << endl;
      return 2;
    }
    N = X.getRows();
    q = X.getCols();
    if(kind != "ftc")
    {
      if(!loadTxt(Xu, dataDir + "/Xu.txt"))
      {
        cerr << "benchGPc: failed to load Xu.txt from " << dataDir << endl;
        return 2;
      }
      M = Xu.getRows();
    }
  }
  else
  {
    fillProtocol(X, y, Xu, N, q, M, 13);
  }

  CCmpndKern kern(X);
  if(kernName == "rbf")
  {
    kern.addKern(new CRbfKern(X));
    kern.addKern(new CWhiteKern(X));
    kern.setByPath("rbf.lengthscale", 1.0);
    kern.setByPath("rbf.variance", 1.0);
    kern.setByPath("white.variance", 0.01);
  }
  else if(kernName == "mlp")
  {
    kern.addKern(new CMlpKern(X));
    kern.addKern(new CWhiteKern(X));
    kern.setByPath("mlp.weightVariance", 1.0);
    kern.setByPath("mlp.biasVariance", 1.0);
    kern.setByPath("mlp.variance", 1.0);
    kern.setByPath("white.variance", 0.01);
  }
  else if(kernName == "relu")
  {
    kern.addKern(new CReluKern(X));
    kern.addKern(new CWhiteKern(X));
    kern.setByPath("relu.weightVariance", 1.0);
    kern.setByPath("relu.biasVariance", 1.0);
    kern.setByPath("relu.variance", 1.0);
    kern.setByPath("white.variance", 0.01);
  }
  else
  {
    cerr << "benchGPc: unknown --kern " << kernName << " (want rbf|mlp|relu)" << endl;
    return 2;
  }

#if defined(NDEBUG)
  const char* flags = "O2-DNDEBUG";
#else
  const char* flags = "ggdb-DDBG";
#endif
#if GPC_CHECKS
  const char* checks = "on";
#else
  const char* checks = "off";
#endif

  // CIP-002D QW6/QW7: SVGP objective+grad path with allocation count.
  if(kind == "svgp")
  {
    CSvgp sv(&kern, &X, &y, Xu, 100.0, 0);
    sv.naturalGradientStep(1.0);
    CMatrix gKern(1, kern.getNumParams());
    CMatrix gZ(M, q);
    double gBeta = 0.0;
    CMatrix p0(1, sv.getOptNumParams());
    CMatrix p(1, sv.getOptNumParams());
    sv.getOptParams(p0);
    for(unsigned int w = 0; w < warm; w++)
    {
      perturbFromBase(p, p0, w);
      sv.setOptParams(p);
      (void)sv.elboGrad(gKern, gZ, gBeta);
    }

    vector<double> times;
    times.reserve(reps);
    unsigned int allocs = 0;
    for(unsigned int r = 0; r < reps; r++)
    {
      perturbFromBase(p, p0, warm + r);
      CMatrix::resetTotalAlloc();
      auto t0 = chrono::steady_clock::now();
      sv.setOptParams(p);
      (void)sv.elboGrad(gKern, gZ, gBeta);
      auto t1 = chrono::steady_clock::now();
      times.push_back(chrono::duration<double, milli>(t1 - t0).count());
      allocs += CMatrix::getTotalAlloc();
    }
    sv.setOptParams(p0);
    const double ll = sv.elboGrad(gKern, gZ, gBeta);
    const double med = median(times);
    cout << "kind=svgp"
         << " kern=" << kernName
         << " N=" << N
         << " q=" << q
         << " M=" << M
         << " nparams=" << sv.getOptNumParams()
         << " ll=" << ll
         << " median_ms=" << med
         << " allocs_per_eval=" << (allocs / reps)
         << " reps=" << reps
         << " flags=" << flags
         << " gpc_checks=" << checks
         << " blas=openblas_or_platform"
         << " threads=see_OPENBLAS_NUM_THREADS"
         << endl;
    return 0;
  }

  CGaussianNoise noise(&y);
  noise.setBias(0.0);

  CGp* model = 0;
  try
  {
    model = makeModel(kind, &X, &y, &kern, &noise, M);
  }
  catch(ndlexceptions::Error& e)
  {
    cerr << "benchGPc: construct failed: " << e.what() << endl;
    return 2;
  }
  model->setVerbosity(0);
  // CIP-0027 Phase C: bench compounds include White as observation noise.
  if(kind == "ftc")
    model->fixLikelihoodVariance(true);
  if(kind != "ftc")
  {
    model->setActiveSet(Xu);
    model->setInducingFixed(inducingFixed);
    model->setBetaVals(100.0);
    int mode = CGp::SparseLinalgLQ;
    if(sparseLinalg == "lq" || sparseLinalg == "LQ")
      mode = CGp::SparseLinalgLQ;
    else if(sparseLinalg == "stable" || sparseLinalg == "StableFactor"
            || sparseLinalg == "chol")
      mode = CGp::SparseLinalgStableFactor;
    else if(sparseLinalg == "legacy" || sparseLinalg == "Legacy")
      mode = CGp::SparseLinalgLegacy;
    else
    {
      cerr << "benchGPc: unknown --sparse-linalg " << sparseLinalg
           << " (want lq|stable|legacy)" << endl;
      delete model;
      return 2;
    }
    model->setSparseLinalgMode(mode);
    if(model->getSparseLinalgMode() == CGp::SparseLinalgLQ)
      sparseLinalg = "lq";
    else if(model->getSparseLinalgMode() == CGp::SparseLinalgStableFactor)
      sparseLinalg = "stable";
    else
      sparseLinalg = "legacy";
  }
  else
    sparseLinalg = "n/a";

  CMatrix g(1, model->getOptNumParams());
  CMatrix p0(1, model->getOptNumParams());
  CMatrix p(1, model->getOptNumParams());
  model->getOptParams(p0);
  for(unsigned int w = 0; w < warm; w++)
  {
    perturbFromBase(p, p0, w);
    model->setOptParams(p);
    (void)model->computeObjectiveGradParams(g);
  }

  vector<double> times;
  times.reserve(reps);
  unsigned int allocs = 0;
  for(unsigned int r = 0; r < reps; r++)
  {
    perturbFromBase(p, p0, warm + r);
    CMatrix::resetTotalAlloc();
    auto t0 = chrono::steady_clock::now();
    model->setOptParams(p);
    (void)model->computeObjectiveGradParams(g);
    auto t1 = chrono::steady_clock::now();
    times.push_back(chrono::duration<double, milli>(t1 - t0).count());
    allocs += CMatrix::getTotalAlloc();
  }
  model->setOptParams(p0);
  const double ll = -model->computeObjectiveGradParams(g);
  double med = median(times);

  cout << "kind=" << kind
       << " kern=" << kernName
       << " N=" << N
       << " q=" << q
       << " M=" << (kind == "ftc" ? 0 : M)
       << " nparams=" << model->getOptNumParams()
       << " ll=" << ll
       << " median_ms=" << med
       << " allocs_per_eval=" << (allocs / reps)
       << " reps=" << reps
       << " sparse_linalg=" << sparseLinalg
       << " flags=" << flags
       << " gpc_checks=" << checks
       << " blas=openblas_or_platform"
       << " threads=see_OPENBLAS_NUM_THREADS"
       << endl;

  delete model;
  return 0;
}
