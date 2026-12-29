/* CIP-0067 Phases 1 and 2: starting kernel parameters and a one-off choice of
   inducing points for CSvgp. Opt-in; nothing here changes CSvgp's defaults.

   Kernels must have one rbf, rbfard or matern32 component. Bias components are
   left alone by the variogram and trained by the subset fit. */
#ifndef CSVGPSTART_H
#define CSVGPSTART_H

#include "CKern.h"
#include "CMatrix.h"
#include <cstdint>
#include <vector>

struct CVariogramFit {
  double variance;      // signal variance
  double lengthscale;
  double noise;         // noise variance
};

// Fit noise + variance (1 - exp(-h^2 / 2 l^2)) to half the squared differences of
// Y, averaged over outputs and binned by distance h, over random pairs of rows.
CVariogramFit fitVariogram(const CMatrix& X, const CMatrix& Y, uint64_t seed = 0,
                           unsigned int numPairs = 500000, unsigned int numBins = 60);

// Shortest lengthscale over the inputs; throws if the kernel has none.
double kernLengthscale(const CKern& kern);
// Same lengthscale for every input. For rbfard the relative scales are reset.
void setKernStart(CKern& kern, double variance, double lengthscale);

// Exact GP on subsetSize random rows, started from kern and noise, both of which are
// overwritten. Returns the subset log likelihood. Y should be centred.
double fitSubset(CKern& kern, double& noise, const CMatrix& X, const CMatrix& Y,
                 unsigned int subsetSize = 1000, uint64_t seed = 0,
                 unsigned int iters = 100);

// Variogram start, then fitSubset from lengthscales of 1, 1/3 and 3 times it, keeping
// the best. subsetSize = 0 stops at the variogram. Returns the noise variance.
double startSvgpKern(CKern& kern, const CMatrix& X, const CMatrix& Y,
                     unsigned int subsetSize = 1000, uint64_t seed = 0,
                     bool severalStarts = true);

// Rows of candidates chosen by pivoted Cholesky of the kernel matrix, stopping at
// maxInducing or when the largest residual variance is below tol times the mean
// variance. If there are more than maxCandidates rows, a random subset is used.
std::vector<unsigned int> selectInducing(const CKern& kern, const CMatrix& candidates,
                                         unsigned int maxInducing, double tol = 1e-6,
                                         uint64_t seed = 0,
                                         unsigned int maxCandidates = 2000);
#endif
