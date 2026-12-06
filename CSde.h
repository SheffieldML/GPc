/* CIP-004B: continuous-time SDE / state-space representation for kernels.
 *
 * CSdeState holds the LTI matrices (F, L, Qc, H, Pinf, P0) and per-parameter
 * derivative tensors in native CKern parameter order. Exact Markov sde_*
 * kernels are thin subclasses of the matching covariance kernels.
 */
#ifndef CSDE_H
#define CSDE_H

#include <cmath>
#include <string>
#include <vector>
#include "CMatrix.h"
#include "CKern.h"
#include "ndlexceptions.h"

namespace ndlsde {
  // Scaling-and-squaring Padé approximant for square F → exp(F).
  void matrixExponential(const CMatrix& F, CMatrix& expF);
  // Discrete transition A = exp(F dt) and process noise
  // Q = Pinf - A Pinf A^T (stationary). White (F=-inf) is handled by the caller.
  void discretiseStationary(const CSdeState& cont, double dt, CMatrix& A, CMatrix& Q);
  // Same as discretiseStationary plus dA/dQ for each continuous-parameter index
  // (size of cont.dF). Uses the augmented matrix-exponential trick from GPy.
  void discretiseStationaryGrad(const CSdeState& cont, double dt,
                                CMatrix& A, CMatrix& Q,
                                std::vector<CMatrix>& dA,
                                std::vector<CMatrix>& dQ);
  // Continuous Lyapunov: solve F P + P F^T + L Qc L^T = 0 for P (small state).
  void continuousLyapunov(const CMatrix& F, const CMatrix& L, const CMatrix& Qc, CMatrix& P);
  // Block-diagonal sum of component SDE states (GPy Add.sde).
  void composeAdditive(const std::vector<CSdeState>& parts, CSdeState& out);
  // Kronecker-product composition (GPy Prod.sde); periodicParts[i] true → use Pinf as Qc.
  void composeMultiplicative(const std::vector<CSdeState>& parts,
                             const std::vector<bool>& periodicParts,
                             CSdeState& out);
}

// --- Exact Markov SDE wrappers (GPy v1.16.0rc2 formulas) ---

class CSdeExpKern : public CExpKern {
 public:
  CSdeExpKern();
  CSdeExpKern(unsigned int inDim);
  CSdeExpKern(const CMatrix& X);
  CSdeExpKern(const CSdeExpKern& kern);
  CSdeExpKern* clone() const { return new CSdeExpKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Exponential"; }
 private:
  void _markSde();
};

class CSdeMatern32Kern : public CMatern32Kern {
 public:
  CSdeMatern32Kern();
  CSdeMatern32Kern(unsigned int inDim);
  CSdeMatern32Kern(const CMatrix& X);
  CSdeMatern32Kern(const CSdeMatern32Kern& kern);
  CSdeMatern32Kern* clone() const { return new CSdeMatern32Kern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Matern32"; }
 private:
  void _markSde();
};

class CSdeMatern52Kern : public CMatern52Kern {
 public:
  CSdeMatern52Kern();
  CSdeMatern52Kern(unsigned int inDim);
  CSdeMatern52Kern(const CMatrix& X);
  CSdeMatern52Kern(const CSdeMatern52Kern& kern);
  CSdeMatern52Kern* clone() const { return new CSdeMatern52Kern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Matern52"; }
 private:
  void _markSde();
};

class CSdeWhiteKern : public CWhiteKern {
 public:
  CSdeWhiteKern();
  CSdeWhiteKern(unsigned int inDim);
  CSdeWhiteKern(const CMatrix& X);
  CSdeWhiteKern(const CSdeWhiteKern& kern);
  CSdeWhiteKern* clone() const { return new CSdeWhiteKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_White"; }
 private:
  void _markSde();
};

class CSdeBiasKern : public CBiasKern {
 public:
  CSdeBiasKern();
  CSdeBiasKern(unsigned int inDim);
  CSdeBiasKern(const CMatrix& X);
  CSdeBiasKern(const CSdeBiasKern& kern);
  CSdeBiasKern* clone() const { return new CSdeBiasKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Bias"; }
 private:
  void _markSde();
};

class CSdeBrownianKern : public CBrownianKern {
 public:
  CSdeBrownianKern();
  CSdeBrownianKern(unsigned int inDim);
  CSdeBrownianKern(const CMatrix& X);
  CSdeBrownianKern(const CSdeBrownianKern& kern);
  CSdeBrownianKern* clone() const { return new CSdeBrownianKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Brownian"; }
 private:
  void _markSde();
};

class CSdeLinKern : public CLinKern {
 public:
  CSdeLinKern();
  CSdeLinKern(unsigned int inDim);
  CSdeLinKern(const CMatrix& X);
  CSdeLinKern(const CSdeLinKern& kern);
  CSdeLinKern* clone() const { return new CSdeLinKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_Linear"; }
  void setT0(double t0In) { t0 = t0In; }
  double getT0() const { return t0; }
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
 private:
  void _markSde();
  double t0;
};

// --- Approximated SDE wrappers (GPy v1.16.0rc2) ---

class CSdeRbfKern : public CRbfKern {
 public:
  CSdeRbfKern();
  CSdeRbfKern(unsigned int inDim);
  CSdeRbfKern(const CMatrix& X);
  CSdeRbfKern(const CSdeRbfKern& kern);
  CSdeRbfKern* clone() const { return new CSdeRbfKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_RBF"; }
  void setApproxOrder(int n) { approxOrder = n; }
  int getApproxOrder() const { return approxOrder; }
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
 private:
  void _markSde();
  int approxOrder; // GPy default 6
};

class CSdeRatQuadKern : public CRatQuadKern {
 public:
  CSdeRatQuadKern();
  CSdeRatQuadKern(unsigned int inDim);
  CSdeRatQuadKern(const CMatrix& X);
  CSdeRatQuadKern(const CSdeRatQuadKern& kern);
  CSdeRatQuadKern* clone() const { return new CSdeRatQuadKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  // GPy v1.16.0rc2 raises AssertionError("Not Implemented") — match that refusal.
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_RatQuad"; }
 private:
  void _markSde();
};

class CSdeStdPeriodicKern : public CStdPeriodicKern {
 public:
  CSdeStdPeriodicKern();
  CSdeStdPeriodicKern(unsigned int inDim);
  CSdeStdPeriodicKern(const CMatrix& X);
  CSdeStdPeriodicKern(const CSdeStdPeriodicKern& kern);
  CSdeStdPeriodicKern* clone() const { return new CSdeStdPeriodicKern(*this); }
  bool hasSdeRepresentation() const { return true; }
  void sdeStateSpace(CSdeState& out) const;
  std::string gpyComponentName() const { return "sde_StdPeriodic"; }
  void setApproxOrder(int n) { approxOrder = n; }
  int getApproxOrder() const { return approxOrder; }
  void writeParamsToStream(ostream& out) const;
  void readParamsFromStream(istream& in);
 private:
  void _markSde();
  int approxOrder; // GPy default 7
};

#endif
