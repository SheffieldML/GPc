/* CIP-0068 Phase 0: run chosen BLAS/LAPACK calls of the real GPc library in single
 * precision, without changing the library.
 *
 * The makefile compiles CMatrix.cpp and CLQAdjoint.cpp a second time with their
 * Fortran names renamed (dsyrk_ -> gpcprec_dsyrk_ and so on). Those wrappers sort each
 * call into a stage by its dimensions, and either forward it untouched or convert to
 * float, call the single-precision routine and convert back. Only calls made by GPc are
 * seen, not those that OpenBLAS makes internally.
 */
#ifndef PRECBLAS_H
#define PRECBLAS_H

namespace prec {

enum Stage { KERNEL = 0, SOLVE, PRODUCT, FACTOR, NSTAGE };
extern const char* const stageName[NSTAGE];

struct State
{
  bool single[NSTAGE];        // which stages run in FP32
  unsigned int M, q;          // inducing points and input dimension, to sort calls
  unsigned long calls[NSTAGE], singleCalls[NSTAGE];
  double ms[NSTAGE];          // CPU time in the stage, conversions included
  double convertMs[NSTAGE];   // of which conversions between double and float
};
extern State st;

void clearCounts();
void setSingle(bool kernel, bool solve, bool product, bool factor);
void setDims(unsigned int M, unsigned int q);
double cpuMs();               // CPU time of this thread

}  // namespace prec
#endif
