/* CIP-0062 Phase 1: scalar log p(y | f) seam for latent samplers.

   Pure interface so CControlVar (and later CEss) can target likelihoods that are
   not a per-site CNoise — e.g. the ODE functionals of CIP-0063. CNoiseLatentLogLik
   adapts the existing essLogLikelihood oracle; implementations borrow observations
   (target-architecture rule 1) and keep only scratch buffers. */
#ifndef CLATENTLOGLIK_H
#define CLATENTLOGLIK_H

#include "CMatrix.h"
#include "CNoise.h"

class CLatentLogLik
{
 public:
  virtual ~CLatentLogLik() {}
  virtual unsigned int latentRows() const = 0;  // N
  virtual unsigned int latentCols() const = 0;  // D
  // Pure scalar log p(y | f). Caller-sized f is N×D. Must not mutate owned data.
  virtual double logLik(const CMatrix& f) const = 0;
};

// Adapter over essLogLikelihood for CapPointDerivs / Gaussian site noises.
// Borrows y and noise; owns only mutable scratch for the hot path.
class CNoiseLatentLogLik : public CLatentLogLik
{
 public:
  CNoiseLatentLogLik(const CNoise& noise, const CMatrix& y);

  unsigned int latentRows() const override { return y.getRows(); }
  unsigned int latentCols() const override { return y.getCols(); }
  double logLik(const CMatrix& f) const override;

  const CNoise& getNoise() const { return noise; }
  const CMatrix& getY() const { return y; }

 private:
  const CNoise& noise;
  const CMatrix& y;
  mutable CMatrix logDensScratch;
  mutable CMatrix hessScratch;
};

#endif
