/* CIP-0063 Phase 0: pure first-order transcriptional ODE response on a uniform grid.
 *
 * Solves dx/dt = B + S g(t) - D x with the stable Simpson recursion of
 * Titsias, Lawrence and Rattray (NIPS 2008), avoiding the overflowing
 * e^{-Dt} ∫ e^{Du} form. Optional closed-form ∂x/∂ψ for ψ = (B, S, D, A).
 */
#ifndef CODE_H
#define CODE_H

#include <vector>
#include "CMatrix.h"

namespace ndlode {

enum FirstOrderPsi {
  PsiB = 0,
  PsiS = 1,
  PsiD = 2,
  PsiA = 3,
  PsiCount = 4
};

// Pure: Simpson-recursion solution of dx/dt = B + S g - D x on a uniform grid
// of length P (must be odd, P >= 1) with spacing h. gGrid is P×1 (or 1×P).
// Observation indices obsIdx must be even and in [0, P). Writes xOut as
// N_obs×1. If dxdPsi is non-null, writes N_obs×4 with columns ∂/∂B, ∂/∂S,
// ∂/∂D, ∂/∂A. Requires D > 0 and h > 0. x(0) = B/D + A.
void firstOrderResponse(const CMatrix& gGrid, double h, double B, double S,
                        double D, double A,
                        const std::vector<unsigned int>& obsIdx,
                        CMatrix& xOut, CMatrix* dxdPsi = 0);

} // namespace ndlode

#endif
