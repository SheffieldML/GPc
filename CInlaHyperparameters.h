/* CIP-0044: INLA-style integration over GP hyperparameters for a CGp that uses
   Laplace inference.

   For fixed hyperparameters theta the Laplace approximation gives a Gaussian
   p(f | theta, y). INLA approximates

       p(f* | y) ~= sum_k w_k p(f* | theta_k, y),   w_k ~ p(theta_k | y),

   by exploring p(theta | y) around its mode and mixing the per-point
   predictions. This follows GPy's INLAHyperparameters (GPy CIP-0015); R-INLA
   uses the same one-sided skew probe but different designs and weights, which
   we do not reproduce.

   Everything happens in the unconstrained optimiser space u (CGp's
   getOptParams), where positivity constraints are smooth transforms and a
   Gaussian approximation to p(u | y) is reasonable. The target density in u is
   log p(y | u) + log p(u), i.e. -CGp::computeSamplingObjective(), which
   includes the transform Jacobian (CPosteriorTarget, CIP-003B). Every free
   hyperparameter must therefore have a prior or a bounded transform, else the
   density is improper and the driver throws.

   Scope of this version (CIP-0044 Phase 3): kernel hyperparameters (and the
   Gaussian likelihood variance where CGp already optimises it); grid, CCD and
   skew-aware importance designs; moments of the latent predictive only. Likelihood hyperparameters
   of non-Gaussian noise are not optimiser parameters of CGp, so they are not
   integrated over.

   The wrapper leaves the model untouched except while evaluating design
   points; the optimiser parameters are restored to the mode afterwards, also
   when an exception is thrown. It is not safe to use the model from another
   thread during fit() or predictLatent().
*/
#ifndef CINLAHYPERPARAMETERS_H
#define CINLAHYPERPARAMETERS_H

#include <vector>
#include "CMatrix.h"
#include "CGp.h"

class CInlaHyperparameters
{
 public:
  enum Design { AUTO, GRID, CCD, IMPORTANCE };

  struct Options
  {
    Design design;
    // Grid spacing in standardised z units, and the log-density drop (nats) beyond which
    // grid points are dropped. Weakly identified hyperparameters have heavy tails on the
    // constrained scale, so a tight cutoff understates their spread (GPy tried 3).
    double gridStep;
    double gridCutoff;
    // Radius of the CCD star points; a negative value means 1.1 * sqrt(d).
    double ccdRadius;
    // Largest dimension AUTO still uses the grid for. Above it AUTO uses the importance
    // design: the grid grows exponentially with the number of hyperparameters, CCD is cheap
    // but coarse, and importance has a fixed budget of Laplace fits.
    unsigned int autoGridMaxDim;
    // Importance design: number of draws (antithetic pairs, rounded up to even), degrees of
    // freedom and scale (in z units) of the multivariate-t proposal, and a seed so fits are
    // reproducible. Heavy tails guard against weakly identified hyperparameters.
    unsigned int nSamples;
    double proposalDof;
    double proposalScale;
    // Scale each standardised axis separately on its positive and negative sides, matched to
    // the log-density drop at skewProbe (the one-sided probe R-INLA uses for its skewness
    // correction). Real posteriors are often steep on one side and heavy-tailed on the other.
    bool skew;
    double skewProbe;
    unsigned long seed;
    // Finite-difference step in u for the Hessian of -log p(u | y).
    double hessianStep;
    Options() : design(AUTO), gridStep(1.5), gridCutoff(9.0), ccdRadius(-1.0),
                autoGridMaxDim(3), nSamples(500), proposalDof(5.0), proposalScale(1.2),
                skew(true), skewProbe(2.0), seed(0), hessianStep(1e-3) {}
  };

  explicit CInlaHyperparameters(CGp& gp, const Options& opts = Options());

  // Find the hyperparameter mode (unless optimise is false and the model is already at its
  // MAP of the sampling target), the Hessian there, the design and the weights.
  void fit(bool optimise = true);

  // Mixture mean and variance of the latent function at Xnew (law of total variance).
  void predictLatent(CMatrix& mu, CMatrix& varDiag, const CMatrix& Xnew) const;

  bool isFitted() const { return fitted; }
  Design designUsed() const { return designUsed_; }
  unsigned int numHyperparameters() const { return dim; }
  unsigned int numDesignPoints() const { return (unsigned int)weights_.size(); }
  const std::vector<double>& weights() const { return weights_; }
  const std::vector<double>& logPosterior() const { return logPost_; }
  const std::vector<std::vector<double> >& designU() const { return U_; }
  const std::vector<std::vector<double> >& designZ() const { return Z_; }
  const std::vector<double>& mode() const { return uStar_; }
  const CMatrix& hessian() const { return H_; }
  // 1 / sum(weights^2). For the importance design this is the reliability diagnostic (fit()
  // warns below 20 when verbosity > 0); raise nSamples when it is small. For the grid and CCD
  // designs it only describes how concentrated the weights are.
  double effectiveSampleSize() const { return ess_; }
  // Design points whose Laplace fit failed numerically and were dropped.
  unsigned int numDroppedPoints() const { return dropped_; }
  // One-sided scales (plus, minus) per axis used by the skewed importance proposal; empty
  // otherwise.
  const std::vector<double>& skewScalesPlus() const { return skewPlus_; }
  const std::vector<double>& skewScalesMinus() const { return skewMinus_; }

  // The optimiser-space point u = u* + sum_j z_j evec_j / sqrt(eval_j) for standardised z (after
  // fit()). Lets callers build their own designs or reference quadratures.
  std::vector<double> designPoint(const std::vector<double>& z) const { return zToU(z); }

  // log p(u | y) up to a constant; -infinity where the model cannot be evaluated.
  double logPosterior(const std::vector<double>& u);

 private:
  CGp& gp;
  Options opts;
  bool fitted;
  unsigned int dim;
  Design designUsed_;
  std::vector<double> uStar_;
  CMatrix H_;
  // u = u* + sum_j evec_j z_j / sqrt(eval_j); column j of axes_ is evec_j / sqrt(eval_j).
  std::vector<std::vector<double> > axes_;
  std::vector<std::vector<double> > Z_, U_;
  std::vector<double> logPost_, weights_;
  double ess_;
  unsigned int dropped_;
  std::vector<double> gridLp_;
  std::vector<double> skewPlus_, skewMinus_;

  void setU(const std::vector<double>& u) const;
  void refuseUnsupported() const;
  void findMode(bool optimise);
  void buildHessian();
  std::vector<std::vector<double> > gridDesign();
  std::vector<std::vector<double> > ccdDesign() const;
  // lpIn, when non-null, holds log densities already computed for Z (the grid caches them).
  // logQ, when non-null, holds the log proposal density of each point (importance weights are
  // p / q); the other designs weight by the posterior density alone.
  void evaluateDesign(const std::vector<std::vector<double> >& Z, const std::vector<double>* lpIn,
                      const std::vector<double>* logQ);
  std::vector<std::vector<double> > importanceDesign(std::vector<double>& logQ);
  void computeSkewScales();
  std::vector<double> zToU(const std::vector<double>& z) const;
};

#endif
