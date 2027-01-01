/* CIP-0072: the IVM's sequential updates against a direct calculation. No .mat fixtures.

   After selection, the means and variances that CIvm has updated point by point must be
   those of a GP with the same active set and sites, computed from the bulk kernel matrix. */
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
  testLeadingRows();

  cout << "Number of failures: " << failures << "." << endl;
  return failures;
}
