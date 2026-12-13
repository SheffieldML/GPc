/* CIP-0062 Phase 3: place control inputs by minimising residual prior variance G.

   G(Xc) = tr(Kff) - tr(Kfc Kcc^{-1} Kcf). Gradients chain through
   inducingGradZ with ∂G/∂Kcc = AᵀA and ∂G/∂Kuf = -2 Aᵀ (Kuf = K(Xc,X)). */
#ifndef CCONTROLPLACEMENT_H
#define CCONTROLPLACEMENT_H

#include "CKern.h"
#include "CLatentLogLik.h"
#include "CMatrix.h"
#include "COptimisable.h"

struct CControlPlacementOptions
{
  double traceThreshold;   // ρ: stop prior growth when G/tr(Kff) ≤ ρ (default 0.05)
  double targetAccept;     // per-sweep accept rate target (default 0.25)
  unsigned int maxControl; // 0 → min(N, 100)
  unsigned int m0;         // starting M when Xc is empty (default 1)
  unsigned int optimIters; // SCG iters per re-placement (default 40)
  unsigned int pilotSweeps;// sweeps per acceptance pilot (default 40)
  bool adaptAccept;        // run acceptance-stage growth (default true)
  double maxKccJitter;     // refuse / assert if jitChol on Kcc exceeds this

  CControlPlacementOptions()
    : traceThreshold(0.05), targetAccept(0.25), maxControl(0), m0(1),
      optimIters(40), pilotSweeps(40), adaptAccept(true), maxKccJitter(1e-4)
  {
  }
};

// COptimisable over flattened Xc (row-major: params[i*d + j] = Xc(i,j)).
// Borrows kern and X; owns a working copy of Xc.
class CControlPlacement : public COptimisable
{
 public:
  CControlPlacement(const CKern& kern, const CMatrix& X, const CMatrix& Xc);

  unsigned int getOptNumParams() const override;
  void getOptParams(CMatrix& param) const override;
  void setOptParams(const CMatrix& param) override;
  double computeObjectiveVal() const override;
  double computeObjectiveGradParams(CMatrix& g) const override;

  const CMatrix& getXc() const { return Xc; }
  void setXc(const CMatrix& XcIn);
  double residualTraceFraction() const;
  double lastKccJitter() const { return kccJit; }
  double traceKff() const { return trKff; }

 private:
  void rebuildFactors() const;
  void paramsFromXc(CMatrix& param) const;
  void xcFromParams(const CMatrix& param);

  const CKern& kern;
  const CMatrix& X;
  mutable CMatrix Xc;
  mutable CMatrix Kff;
  mutable CMatrix Kfc; // N × M
  mutable CMatrix Kcc; // M × M
  mutable CMatrix A;   // N × M
  mutable CMatrix P;   // M × M
  mutable CMatrix gKuu;
  mutable CMatrix gKuf;
  mutable CMatrix gZ;
  mutable double trKff;
  mutable double gVal;
  mutable double kccJit;
  mutable bool factorsFresh;
};

// Prior stage: grow Xc until G/tr(Kff) ≤ ρ (or maxControl). Mutates Xc in place.
// If Xc is empty, starts from m0 points at the worst-explained training inputs.
void placeControlInputs(const CKern& kern, const CMatrix& X, CMatrix& Xc,
                        const CControlPlacementOptions& opts);

// Prior stage + optional acceptance-stage growth (needs lik for pilot sweeps).
// Seeds the shared RNG. Returns frozen Xc in the inout argument.
void adaptControlInputs(const CKern& kern, const CMatrix& X, CMatrix& Xc,
                        const CLatentLogLik& lik, const CMatrix* meanX,
                        const CMatrix* meanXc, unsigned long seed,
                        const CControlPlacementOptions& opts);

#endif
