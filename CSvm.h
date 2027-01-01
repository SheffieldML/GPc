/* CIP-0071: support vector machine for binary classification with any CKern.

   A non-probabilistic baseline for the IVM and the GP classifiers. It has no marginal
   likelihood, so kernel parameters and C are given by the caller, not learnt, and
   out() returns decision values, not probabilities. */
#ifndef CSVM_H
#define CSVM_H
#include <iostream>
#include <memory>
#include <vector>
#include "CDataModel.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNdlInterfaces.h"

struct CSvmOptions
{
  double tol = 1e-3;      // stop when the largest KKT violation is below this; in (0, 1]
  double cacheMb = 200.0; // memory for cached kernel rows; at least two rows are kept
  bool shrinking = true;  // set aside points that look settled at a bound
};

class CSvm : public CMapModel, public CStreamInterface
{
 public:
  CSvm(); // empty model, for fromStream
  // y (N x 1) holds exactly two distinct labels; the larger is the positive class.
  // The data and the kernel are copied.
  CSvm(const CMatrix& X, const CMatrix& y, const CKern& kern, double C = 1.0);

  void fit(const CSvmOptions& options = CSvmOptions());
  bool isFitted() const { return fitted; }
  // False if fit() stopped at its iteration limit.
  bool isConverged() const { return converged; }

  // Decision values f(x) = sum_j dualCoef_j k(x, sv_j) + bias; positive for the larger label.
  void out(CMatrix& yPred, const CMatrix& inData) const;
  // The label on the side of the boundary that each row falls.
  void predict(CMatrix& labels, const CMatrix& inData) const;
  // Gradient of the decision value with respect to one input; returns the value.
  double outGradX(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const;
  // Not available: throws NotImplementedError.
  double outGradParams(CMatrix& g, const CMatrix& Xin, unsigned int pointNo, unsigned int outputNo) const;

  double getC() const { return C; }
  double getBias() const { return bias; }
  double getNegativeLabel() const { return labelNeg; }
  double getPositiveLabel() const { return labelPos; }
  // 0.5 a'Qa - sum(a), which fit() minimises. Rows of Q are stored in single precision,
  // so this carries their rounding.
  double getDualObjective() const { return objective; }
  double getNumIterations() const { return iterations; }
  unsigned int getNumSupport() const { return (unsigned int)support.size(); }
  // Row numbers in the training data, in ascending order.
  const std::vector<unsigned int>& getSupportIndices() const { return support; }
  const CMatrix& getSupportVectors() const { return supportX; }
  const CMatrix& getDualCoef() const { return dualCoef; } // y_i alpha_i
  const CKern& getKernel() const;

  unsigned int getOptNumParams() const { return 0; }
  void display(ostream& os) const;
  // A stream holds the support vectors only, so a loaded model predicts but cannot be refitted.
  void writeParamsToStream(ostream& os) const;
  void readParamsFromStream(istream& is);

 private:
  void _init();
  void checkFitted() const;

  CMatrix X, y; // training inputs; labels as +1/-1
  std::unique_ptr<CKern> kern;
  double C, labelNeg, labelPos;
  bool fitted, converged;
  double bias, objective, iterations;
  std::vector<unsigned int> support;
  CMatrix supportX, dualCoef;
};
#endif
