/* CIP-002A Phase 3: Adam on seeded minibatches for CStochasticOptimisable.
   CIP-0049 Phase 2: persist minibatch schedule across maximise() calls and
   expose a bit-exact state snapshot for deferred-acceptance rollback. */

#ifndef CADAM_H
#define CADAM_H

#include "CMatrix.h"
#include "CStochasticOptimisable.h"
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <vector>

class CAdam {
 public:
  CAdam(double learningRate = 1e-2, double beta1 = 0.9, double beta2 = 0.999,
        double epsilon = 1e-8);

  void setLearningRate(double lr) { alpha = lr; }
  void setBatchSize(unsigned int b) { batchSize = b; }
  void setMaxIters(unsigned int n) { maxIters = n; }
  // Changing the seed invalidates the persisted minibatch schedule.
  void setSeed(uint64_t s);
  void setLearningRateSchedule(double decay) { lrDecay = decay; }

  // Maximise objectiveEstimate (Adam on +g). Returns final estimate.
  // Moment estimates, step count and the minibatch schedule persist across
  // calls on the same CAdam object (CIP-003C / CIP-0049), so chunked runs equal
  // one long run. They are discarded if the parameter count or data size
  // changes; call resetState() to discard them explicitly.
  double maximise(CStochasticOptimisable& model);

  void resetState();
  unsigned long getStepCount() const { return stepCount; }
  bool hasState() const { return stateParams > 0; }

  // CIP-0049 Phase 2: bit-exact Adam + schedule snapshot for deferred acceptance.
  void getMomentState(CMatrix& mOut, CMatrix& vOut, unsigned long& stepOut) const;
  void setMomentState(const CMatrix& mIn, const CMatrix& vIn, unsigned long stepIn);
  std::vector<unsigned int> getScheduleOrder() const { return order; }
  unsigned int getScheduleCursor() const { return cursor; }
  std::string getRngState() const;
  void setScheduleState(const std::vector<unsigned int>& orderIn,
                        unsigned int cursorIn, const std::string& rngState,
                        unsigned int nDataIn);

 private:
  double alpha;
  double beta1;
  double beta2;
  double eps;
  double lrDecay;
  unsigned int batchSize;
  unsigned int maxIters;
  uint64_t seed;

  CMatrix mState;
  CMatrix vState;
  unsigned int stateParams;
  unsigned long stepCount;

  // Persisted minibatch schedule (CIP-0049).
  std::mt19937_64 rng;
  std::vector<unsigned int> order;
  unsigned int cursor;
  unsigned int scheduleN;
  bool scheduleValid;
};

#endif
