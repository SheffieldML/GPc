#include "CLatentLogLik.h"
#include "CEss.h"
#include "ndlexceptions.h"

CNoiseLatentLogLik::CNoiseLatentLogLik(const CNoise& noiseIn, const CMatrix& yIn)
  : noise(noiseIn), y(yIn)
{
  hessScratch.resize(1, 1);
}

double CNoiseLatentLogLik::logLik(const CMatrix& f) const
{
  DIMENSIONMATCH(f.getRows() == y.getRows());
  DIMENSIONMATCH(f.getCols() == y.getCols());
  return essLogLikelihood(noise, y, f, logDensScratch, hessScratch);
}
