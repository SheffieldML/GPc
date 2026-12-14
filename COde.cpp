#include "COde.h"

#include <cmath>
#include <string>

#include "ndlexceptions.h"
#include "ndlutil.h"

using namespace std;

namespace ndlode {

namespace {

unsigned int gridLength(const CMatrix& gGrid)
{
  if(gGrid.getCols() == 1)
    return gGrid.getRows();
  if(gGrid.getRows() == 1)
    return gGrid.getCols();
  throw ndlexceptions::Error(
      "ndlode::firstOrderResponse: gGrid must be P×1 or 1×P");
}

double gAt(const CMatrix& gGrid, unsigned int i)
{
  if(gGrid.getCols() == 1)
    return gGrid.getVal(i);
  return gGrid.getVal(0, i);
}

} // namespace

void firstOrderResponse(const CMatrix& gGrid, double h, double B, double S,
                        double D, double A,
                        const vector<unsigned int>& obsIdx,
                        CMatrix& xOut, CMatrix* dxdPsi)
{
  if(!(h > 0.0) || !isfinite(h))
    throw ndlexceptions::Error("ndlode::firstOrderResponse: h must be positive and finite");
  if(!(D > 0.0) || !isfinite(D))
    throw ndlexceptions::Error("ndlode::firstOrderResponse: D must be positive and finite");
  if(!isfinite(B) || !isfinite(S) || !isfinite(A))
    throw ndlexceptions::Error("ndlode::firstOrderResponse: B, S, A must be finite");

  const unsigned int P = gridLength(gGrid);
  if(P < 1 || (P % 2) == 0)
    throw ndlexceptions::Error(
        "ndlode::firstOrderResponse: grid length P must be odd and >= 1");

  const unsigned int nObs = (unsigned int)obsIdx.size();
  for(unsigned int n = 0; n < nObs; n++)
  {
    const unsigned int idx = obsIdx[n];
    if(idx >= P)
      throw ndlexceptions::Error(
          "ndlode::firstOrderResponse: obsIdx out of range");
    if((idx % 2) != 0)
      throw ndlexceptions::Error(
          "ndlode::firstOrderResponse: obsIdx must lie on even grid nodes");
  }

  // Walk the even-node recursion up to the last observation (or whole grid).
  unsigned int lastEven = 0;
  for(unsigned int n = 0; n < nObs; n++)
    if(obsIdx[n] > lastEven)
      lastEven = obsIdx[n];
  if(nObs == 0)
    lastEven = P - 1;

  const double alpha = exp(-D * h);
  const double beta = alpha * alpha; // exp(-2 D h)
  const double invD = 1.0 / D;
  const double h3 = h / 3.0;

  // I and dI/dD at even nodes; stream forward.
  vector<double> Ieven((lastEven / 2) + 1, 0.0);
  vector<double> dIeven((lastEven / 2) + 1, 0.0);
  double I = 0.0;
  double dI = 0.0;
  Ieven[0] = 0.0;
  dIeven[0] = 0.0;

  for(unsigned int k = 0; k + 2 <= lastEven; k += 2)
  {
    const double gk = gAt(gGrid, k);
    const double gmid = gAt(gGrid, k + 1);
    const double gnext = gAt(gGrid, k + 2);
    // I_{k+2} = β I_k + (h/3)[β g_k + 4 α g_{k+1} + g_{k+2}]
    const double Inew = beta * I + h3 * (beta * gk + 4.0 * alpha * gmid + gnext);
    // ∂β/∂D = -2h β, ∂α/∂D = -h α
    // dI_{k+2} = β dI_k - 2h β I_k + (h/3)(-2h β g_k - 4 h α g_{k+1})
    const double dInew = beta * dI - 2.0 * h * beta * I
        - (2.0 * h * h / 3.0) * beta * gk
        - (4.0 * h * h / 3.0) * alpha * gmid;
    I = Inew;
    dI = dInew;
    Ieven[(k + 2) / 2] = I;
    dIeven[(k + 2) / 2] = dI;
  }

  xOut.resize(nObs, 1);
  if(dxdPsi != 0)
  {
    dxdPsi->resize(nObs, (unsigned int)PsiCount);
    dxdPsi->zeros();
  }

  for(unsigned int n = 0; n < nObs; n++)
  {
    const unsigned int idx = obsIdx[n];
    const double t = (double)idx * h;
    const double eDt = exp(-D * t);
    const double Iobs = Ieven[idx / 2];
    const double x = B * invD + A * eDt + S * Iobs;
    if(!isfinite(x))
      throw ndlexceptions::Error(
          "ndlode::firstOrderResponse: non-finite solution at observation");
    xOut.setVal(x, n, 0);

    if(dxdPsi != 0)
    {
      const double dIdD = dIeven[idx / 2];
      // ∂x/∂B = 1/D; ∂x/∂S = I; ∂x/∂A = e^{-Dt};
      // ∂x/∂D = -B/D² - A t e^{-Dt} + S ∂I/∂D
      dxdPsi->setVal(invD, n, (unsigned int)PsiB);
      dxdPsi->setVal(Iobs, n, (unsigned int)PsiS);
      dxdPsi->setVal(-B * invD * invD - A * t * eDt + S * dIdD, n, (unsigned int)PsiD);
      dxdPsi->setVal(eDt, n, (unsigned int)PsiA);
    }
  }
}

} // namespace ndlode
