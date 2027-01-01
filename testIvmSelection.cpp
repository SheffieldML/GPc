/* CIP-0072: the IVM's sequential updates against a direct calculation. No .mat fixtures.

   After selection, the means and variances that CIvm has updated point by point must be
   those of a GP with the same active set and sites, computed from the bulk kernel matrix. */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "CIvm.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "ndlutil.h"

using namespace std;

namespace {

int failures = 0;
void check(bool ok, const string& what)
{
  cout << (ok ? "" : "FAIL ") << what << endl;
  if(!ok)
    failures++;
}

typedef vector<vector<double> > Rows;

// Solve A Z = B for symmetric positive definite A, by Gaussian elimination.
Rows solve(Rows A, Rows B)
{
  const size_t n = A.size(), k = B[0].size();
  for(size_t p = 0; p < n; p++)
    for(size_t i = p + 1; i < n; i++)
    {
      const double f = A[i][p]/A[p][p];
      for(size_t j = p; j < n; j++)
        A[i][j] -= f*A[p][j];
      for(size_t j = 0; j < k; j++)
        B[i][j] -= f*B[p][j];
    }
  for(size_t p = n; p-- > 0;)
    for(size_t j = 0; j < k; j++)
    {
      for(size_t i = p + 1; i < n; i++)
        B[p][j] -= A[p][i]*B[i][j];
      B[p][j] /= A[p][p];
    }
  return B;
}

void checkPosterior(const string& what, CKern& kern, CMatrix& X, CMatrix& y, int crit)
{
  const unsigned int n = X.getRows(), M = 30;
  CProbitNoise noise(&y);
  noise.setGpyMode(true);
  CIvm model(&X, &y, &kern, &noise, crit, M, 0);
  model.selectPoints();

  CMatrix K(n, n);
  kern.compute(K, X);
  Rows A(M, vector<double>(M)), B(M, vector<double>(n + 1));
  for(unsigned int a = 0; a < M; a++)
  {
    const unsigned int i = model.getActivePoint(a);
    for(unsigned int b = 0; b < M; b++)
      A[a][b] = K.getVal(i, model.getActivePoint(b));
    A[a][a] += 1.0/model.beta.getVal(a, 0);
    for(unsigned int j = 0; j < n; j++)
      B[a][j] = K.getVal(i, j);
    B[a][n] = model.m.getVal(a, 0);
  }
  const Rows Z = solve(A, B);
  double worst = 0.0;
  for(unsigned int j = 0; j < n; j++)
  {
    double mean = 0.0, var = K.getVal(j, j);
    for(unsigned int a = 0; a < M; a++)
    {
      mean += B[a][j]*Z[a][n];
      var -= B[a][j]*Z[a][j];
    }
    worst = fmax(worst, fmax(fabs(mean - noise.getMu(j, 0)), fabs(var - noise.getVarSigma(j, 0))));
  }
  cout << what << ": largest difference " << worst << endl;
  check(worst < 1e-10, what + " agrees with the direct posterior.");
}

void testLeadingRows()
{
  const unsigned int m = 7, n = 5;
  CMatrix A(m, n), x(m, 1), y(n, 1);
  A.randn();
  x.randn();
  for(unsigned int rows = 0; rows <= m; rows++)
  {
    y.setVals(0.5);
    y.gemvLeadingRows(A, rows, x, -2.0, 3.0);
    double worst = 0.0;
    for(unsigned int j = 0; j < n; j++)
    {
      double want = 3.0*0.5;
      for(unsigned int i = 0; i < rows; i++)
        want -= 2.0*A.getVal(i, j)*x.getVal(i, 0);
      worst = fmax(worst, fabs(want - y.getVal(j, 0)));
    }
    check(worst < 1e-14, "gemvLeadingRows with " + to_string(rows) + " of 7 rows.");
  }
}

vector<unsigned int> activePoints(CMatrix& X, CMatrix& y, CKern& kern, CNoise& noise, int crit, unsigned int M)
{
  CIvm model(&X, &y, &kern, &noise, crit, M, 0);
  model.selectPoints();
  vector<unsigned int> active;
  for(unsigned int i = 0; i < M; i++)
    active.push_back(model.getActivePoint(i));
  return active;
}

// Against quadrature of p(f)p(y|f), which shares no code with the closed form.
void testExpectedReduction(CMatrix& y)
{
  CProbitNoise noise(&y);
  noise.setGpyMode(true);
  const double h = 0.005;
  double worst = 0.0;
  for(double mu = -3.0; mu <= 3.0; mu += 0.5)
    for(double var = 0.1; var < 20.0; var *= 3.0)
    {
      double want = 0.0;
      for(int label = -1; label <= 1; label += 2)
      {
        double z = 0.0, first = 0.0, second = 0.0;
        for(int k = -2400; k <= 2400; k++)
        {
          const double t = k*h, f = mu + sqrt(var)*t;
          const double w = h*exp(-0.5*t*t)/sqrt(8.0*atan(1.0))*0.5*erfc(-label*f/sqrt(2.0));
          z += w;
          first += w*f;
          second += w*f*f;
        }
        want += z*0.5*log(var/(second/z - (first/z)*(first/z)));
      }
      worst = fmax(worst, fabs(want - noise.expectedEntropyReduction(mu, var, 0)));
    }
  cout << "Expected reduction: largest difference from quadrature " << worst << endl;
  check(worst < 1e-9, "expected entropy reduction agrees with quadrature.");

  // the step-function convention, and means far from the boundary.
  CProbitNoise step(&y);
  bool finite = true;
  for(double mu = -300.0; mu <= 300.0; mu += 7.0)
    for(double var = 1e-8; var < 1e6; var *= 10.0)
      for(CProbitNoise* p : {&step, &noise})
      {
        const double r = p->expectedEntropyReduction(mu, var, 0);
        finite = finite && std::isfinite(r) && r >= 0.0;
      }
  check(finite, "expected entropy reduction is finite and not negative at extreme values.");
}

void testExpectedSelection(CKern& kern, CMatrix& X, CMatrix& y)
{
  const unsigned int M = 20, n = X.getRows();
  {
    // The two must score every point alike. The points chosen can differ, because all
    // points tie at the first step and rounding then decides.
    CGaussianNoise gaussian(&y);
    gaussian.setParam(0.1, gaussian.getNumParams()-1); // variance
    CIvm model(&X, &y, &kern, &gaussian, CIvm::EXPECTED, M, 0);
    double worst = 0.0, spread = 0.0;
    vector<bool> chosen(n, false);
    for(unsigned int k = 0; k < M; k++)
    {
      double lowest = 1e9, highest = 0.0;
      for(unsigned int p = 0; p < n; p++)
      {
        if(chosen[p])
          continue;
        const double e = model.entropyChangeAdd(p);
        worst = fmax(worst, fabs(e - model.expectedEntropyChangeAdd(p)));
        lowest = fmin(lowest, e);
        highest = fmax(highest, e);
      }
      spread = highest - lowest;
      const unsigned int next = model.selectPointAdd();
      model.addPoint(next);
      chosen[next] = true;
    }
    cout << "Gaussian noise: largest difference in score " << worst << ", range of scores " << spread << endl;
    check(worst < 1e-12 && spread > 0.1, "Gaussian noise: expected and entropy score every point alike.");
  }
  // Labels of points that are not chosen must have no influence.
  const int crits[2] = {CIvm::EXPECTED, CIvm::ENTROPY};
  for(int c = 0; c < 2; c++)
  {
    CProbitNoise a(&y);
    a.setGpyMode(true);
    const vector<unsigned int> first = activePoints(X, y, kern, a, crits[c], M);
    CMatrix flipped(y);
    for(unsigned int i = 0; i < n; i++)
      if(find(first.begin(), first.end(), i) == first.end())
        flipped.setVal(-y.getVal(i, 0), i, 0);
    CProbitNoise b(&flipped);
    b.setGpyMode(true);
    const bool same = first == activePoints(X, flipped, kern, b, crits[c], M);
    check(c == 0 ? same : !same, c == 0 ? "expected ignores the labels of points it has not chosen."
          : "entropy does not ignore them (so the check above can fail).");
  }
  CNcnmNoise ncnm(&y);
  bool refused = false;
  try
  {
    activePoints(X, y, kern, ncnm, CIvm::EXPECTED, M);
  }
  catch(ndlexceptions::NotImplementedError&)
  {
    refused = true;
  }
  check(refused, "expected raises NotImplementedError for an unsupported likelihood.");
}

void testMislabelled()
{
  const unsigned int n = 1000, M = 50;
  CMatrix X(n, 2), y(n, 1);
  X.randn();
  for(unsigned int i = 0; i < n; i++)
  {
    const bool up = sin(2.0*X.getVal(i, 0)) + X.getVal(i, 1) > 0;
    y.setVal(up != (i%10 == 0) ? 1.0 : -1.0, i, 0); // every tenth label is wrong
  }
  CRbfKern rbf(X);
  CWhiteKern white(X);
  white.setVariance(0.01);
  CCmpndKern kern(X);
  kern.addKern(&rbf);
  kern.addKern(&white);
  double share[2];
  const int crits[2] = {CIvm::ENTROPY, CIvm::EXPECTED};
  for(int c = 0; c < 2; c++)
  {
    CProbitNoise noise(&y);
    noise.setGpyMode(true);
    const vector<unsigned int> active = activePoints(X, y, kern, noise, crits[c], M);
    share[c] = (double)count_if(active.begin(), active.end(), [](unsigned int i) { return i%10 == 0; })/M;
  }
  cout << "Mislabelled share of the active set, 10% in the data: entropy " << share[0]
       << ", expected " << share[1] << endl;
  check(share[1] <= 0.2 && share[0] > 0.2, "expected does not seek out mislabelled points.");
}

void testStream(CKern& kern, CMatrix& X, CMatrix& y)
{
  CProbitNoise noise(&y);
  CIvm model(&X, &y, &kern, &noise, CIvm::EXPECTED, 20, 0);
  check(model.getTypeSelection() == "expected", "the criterion is named expected.");
  model.setTypeSelection("random");
  model.setTypeSelection("expected");
  check(model.getTypeSelection() == "expected", "the criterion can be set by name.");
  model.selectPoints();
  writeIvmToFile(model, "crap_ivm_expected");
  CIvm* reread = readIvmFromFile("crap_ivm_expected", 0);
  const unsigned int n = X.getRows();
  CMatrix mu(n, 1), var(n, 1), mu2(n, 1), var2(n, 1);
  model.latentMeanVar(mu, var, X);
  reread->latentMeanVar(mu2, var2, X);
  check(mu.maxAbsDiff(mu2) < 1e-6 && var.maxAbsDiff(var2) < 1e-6,
        "a model selected with expected survives writing and reading.");
  delete reread;
}

} // namespace

int main()
{
  ndlutil::init_genrand(72UL);
  const unsigned int n = 150;
  CMatrix X(n, 3), y(n, 1);
  X.randn();
  for(unsigned int i = 0; i < n; i++)
    y.setVal(sin(2.0*X.getVal(i, 0)) + X.getVal(i, 1) > 0 ? 1.0 : -1.0, i, 0);

  CRbfKern rbf(X);
  CMlpKern mlp(X);
  CRbfardKern ard(X);
  CWhiteKern white(X);
  white.setVariance(0.2);
  CWhiteHeteroscedasticKern het(3, n);
  for(unsigned int i = 0; i < n; i++)
    het.setParam(0.05 + 0.1*(i % 5), i);

  CCmpndKern rbfWhite(X), mlpWhite(X), ardWhite(X), rbfHet(X);
  rbfWhite.addKern(&rbf);
  rbfWhite.addKern(&white);
  mlpWhite.addKern(&mlp);
  mlpWhite.addKern(&white);
  ardWhite.addKern(&ard);
  ardWhite.addKern(&white);
  rbfHet.addKern(&rbf);
  rbfHet.addKern(&het);
  checkPosterior("RBF + White, entropy", rbfWhite, X, y, CIvm::ENTROPY);
  checkPosterior("RBF + White, random", rbfWhite, X, y, CIvm::RANDOM);
  checkPosterior("MLP + White", mlpWhite, X, y, CIvm::ENTROPY);
  checkPosterior("ARD RBF + White (default row)", ardWhite, X, y, CIvm::ENTROPY);
  checkPosterior("RBF + heteroscedastic White", rbfHet, X, y, CIvm::ENTROPY);
  checkPosterior("RBF + White, expected", rbfWhite, X, y, CIvm::EXPECTED);
  testLeadingRows();
  testExpectedReduction(y);
  testExpectedSelection(rbfWhite, X, y);
  testMislabelled();
  testStream(rbfWhite, X, y);

  cout << "Number of failures: " << failures << "." << endl;
  return failures;
}
