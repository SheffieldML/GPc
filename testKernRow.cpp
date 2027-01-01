/* CIP-0071 Phase 1: CKern::computeRow against computeElement / diagComputeElement.
   No .mat fixtures. */
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include "CKern.h"
#include "CMatrix.h"
#include "ndlutil.h"

using namespace std;

namespace {

// Two duplicated rows, so that rounding can push a squared distance below zero.
CMatrix makeX(unsigned int n, unsigned int q)
{
  CMatrix X(n, q);
  X.randn();
  for(unsigned int d = 0; d < q; d++)
    X.setVal(X.getVal(2, d), n - 1, d);
  return X;
}

// Parameters that are all different, so that a wrong scale or a shared one shows.
void spreadParams(CKern& kern)
{
  for(unsigned int p = 0; p < kern.getNumParams(); p++)
    kern.setParam(0.6 + 0.17*p, p);
}

int checkRow(const string& what, const CKern& kern, const CMatrix& X, double tol)
{
  const unsigned int n = X.getRows();
  CMatrix norms(n, 1);
  X.rowNormsSquared(norms);
  const unsigned int ranges[5][2] = {{0, n}, {0, 5}, {7, n}, {3, 9}, {4, 4}};
  const double mark = -12345.0;
  for(unsigned int i = 0; i < n; i++)
    for(int r = 0; r < 5; r++)
    {
      vector<double> k(n, mark);
      kern.computeRow(k.data(), X, norms, i, ranges[r][0], ranges[r][1]);
      for(unsigned int j = 0; j < n; j++)
      {
        const bool inside = j >= ranges[r][0] && j < ranges[r][1];
        double want = mark;
        if(inside)
          want = i == j ? kern.diagComputeElement(X, i) : kern.computeElement(X, i, X, j);
        // Written so that NaN fails.
        if(!(fabs(k[j] - want) <= (inside ? tol*(1.0 + fabs(want)) : 0.0)))
        {
          cout << "FAIL " << what << ": row " << i << " entry " << j << " got " << k[j]
               << " want " << want << endl;
          return 1;
        }
      }
    }
  cout << what << " computeRow matches." << endl;
  return 0;
}

} // namespace

int main()
{
  int fail = 0;
  ndlutil::init_genrand(71UL);
  const unsigned int n = 12, q = 4;
  CMatrix X = makeX(n, q);
  const double tol = 1e-13;
  // k depends on r, not r^2, near zero: the rounding of r^2 enters as its square root.
  // The bulk compute has the same property.
  const double tolRough = 1e-7;

  CRbfKern rbf(q);
  CExpKern expk(q);
  CRatQuadKern rq(q);
  CMatern32Kern m32(q);
  CMatern52Kern m52(q);
  CLinKern lin(q);
  CPolyKern poly(q);
  CMlpKern mlp(q);
  CWhiteKern white(q);
  CBiasKern bias(q);
  CRbfardKern ard(q);
  CMatern32ardKern m32ard(q);
  CLinardKern linard(q);
  CCosineKern cosine(q);
  CSincKern sinc(q);
  CExpQuadCosineKern eqcos(q);
  CKern* all[] = {&rbf, &expk, &rq, &m32, &m52, &lin, &poly, &mlp, &white, &bias,
                  &ard, &m32ard, &linard, &cosine, &sinc, &eqcos};
  for(CKern* k : all)
    spreadParams(*k);

  fail += checkRow("rbf", rbf, X, tol);
  fail += checkRow("exp", expk, X, tolRough);
  fail += checkRow("ratquad", rq, X, tol);
  fail += checkRow("matern32", m32, X, tol);
  fail += checkRow("matern52", m52, X, tol);
  fail += checkRow("lin", lin, X, tol);
  fail += checkRow("poly", poly, X, tol);
  fail += checkRow("mlp", mlp, X, tol);
  fail += checkRow("white", white, X, tol);
  fail += checkRow("bias", bias, X, tol);
  fail += checkRow("rbfard (default path)", ard, X, tol);

  fail += checkRow("matern32ard (default path)", m32ard, X, tol);
  fail += checkRow("linard (default path)", linard, X, tol);
  fail += checkRow("cosine", cosine, X, tol);
  fail += checkRow("sinc", sinc, X, tol);
  fail += checkRow("expquad cosine", eqcos, X, tol);

  // One of two inputs: must not use the norms of the whole row.
  CRbfKern sub(2);
  vector<unsigned int> dims;
  dims.push_back(3);
  dims.push_back(1);
  sub.setActiveDims(dims);
  fail += checkRow("rbf with active dims", sub, X, tol);

  CCmpndKern sum(X);
  sum.addKern(&rbf);
  sum.addKern(&lin);
  sum.addKern(&white);
  sum.addKern(&bias);
  sum.addKern(&sub);
  fail += checkRow("compound with white", sum, X, tol);

  CTensorKern prod(X);
  prod.addKern(&rbf);
  prod.addKern(&lin);
  fail += checkRow("product (default path)", prod, X, tol);

  // Values by row number.
  CWhiteHeteroscedasticKern het(q, n);
  spreadParams(het);
  fail += checkRow("heteroscedastic white (default path)", het, X, tol);
  CCmpndKern withHet(X), nested(X);
  withHet.addKern(&rbf);
  withHet.addKern(&het);
  nested.addKern(&withHet);
  fail += checkRow("compound with heteroscedastic white", nested, X, tol);
  if(!het.usesRowNumbers() || !nested.usesRowNumbers() || sum.usesRowNumbers())
  {
    cout << "FAIL usesRowNumbers" << endl;
    fail++;
  }

  cout << "Number of failures: " << fail << "." << endl;
  return fail;
}
