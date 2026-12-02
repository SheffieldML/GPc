#include "CAdam.h"
#include "ndlexceptions.h"
#include <algorithm>
#include <cmath>

using namespace std;

CAdam::CAdam(double learningRate, double b1, double b2, double epsilon)
  : alpha(learningRate), beta1(b1), beta2(b2), eps(epsilon), lrDecay(1.0),
    batchSize(32), maxIters(100), seed(0), mState(1, 1), vState(1, 1),
    stateParams(0), stepCount(0), rng(0), cursor(0), scheduleN(0),
    scheduleValid(false)
{
  if(!(alpha > 0.0) || !(beta1 >= 0.0 && beta1 < 1.0) || !(beta2 >= 0.0 && beta2 < 1.0)
     || !(eps > 0.0))
    throw ndlexceptions::Error("CAdam: invalid hyperparameters");
}

void CAdam::setSeed(uint64_t s)
{
  seed = s;
  scheduleValid = false;
}

void CAdam::resetState()
{
  stateParams = 0;
  stepCount = 0;
  scheduleValid = false;
  order.clear();
  cursor = 0;
  scheduleN = 0;
}

void CAdam::getMomentState(CMatrix& mOut, CMatrix& vOut, unsigned long& stepOut) const
{
  mOut.deepCopy(mState);
  vOut.deepCopy(vState);
  stepOut = stepCount;
}

void CAdam::setMomentState(const CMatrix& mIn, const CMatrix& vIn, unsigned long stepIn)
{
  DIMENSIONMATCH(mIn.getRows() == 1 && vIn.getRows() == 1);
  DIMENSIONMATCH(mIn.getCols() == vIn.getCols());
  mState.deepCopy(mIn);
  vState.deepCopy(vIn);
  stateParams = mIn.getCols();
  stepCount = stepIn;
}

string CAdam::getRngState() const
{
  ostringstream oss;
  oss << rng;
  return oss.str();
}

void CAdam::setScheduleState(const vector<unsigned int>& orderIn,
                             unsigned int cursorIn, const string& rngState,
                             unsigned int nDataIn)
{
  if(orderIn.size() != nDataIn)
    throw ndlexceptions::Error("CAdam::setScheduleState: order length must equal nData");
  if(cursorIn > nDataIn)
    throw ndlexceptions::Error("CAdam::setScheduleState: cursor out of range");
  order = orderIn;
  cursor = cursorIn;
  scheduleN = nDataIn;
  istringstream iss(rngState);
  iss >> rng;
  if(!iss)
    throw ndlexceptions::Error("CAdam::setScheduleState: failed to parse rng state");
  scheduleValid = true;
}

double CAdam::maximise(CStochasticOptimisable& model)
{
  const unsigned int N = model.numData();
  const unsigned int P = model.getStochasticNumParams();
  if(N == 0 || P == 0)
    throw ndlexceptions::Error("CAdam: empty model");
  const unsigned int B = min(batchSize, N);

  CMatrix param(1, P);
  model.getStochasticParams(param);
  if(stateParams != P)
  {
    mState.resize(1, P);
    vState.resize(1, P);
    mState.zeros();
    vState.zeros();
    stateParams = P;
    stepCount = 0;
  }
  CMatrix& m = mState;
  CMatrix& v = vState;
  CMatrix g(1, P);

  if(!scheduleValid || scheduleN != N)
  {
    order.resize(N);
    for(unsigned int i = 0; i < N; i++)
      order[i] = i;
    rng.seed(seed);
    cursor = N;  // force reshuffle on first batch
    scheduleN = N;
    scheduleValid = true;
  }

  double lastObj = 0.0;
  double lr = alpha;

  for(unsigned int it = 1; it <= maxIters; it++)
  {
    const unsigned long t = ++stepCount;
    if(cursor + B > N)
    {
      shuffle(order.begin(), order.end(), rng);
      cursor = 0;
    }
    vector<unsigned int> batch(order.begin() + cursor, order.begin() + cursor + B);
    cursor += B;

    lastObj = model.objectiveGradBatch(batch, g);
    // Maximise: ascend.
    const double bc1 = 1.0 - pow(beta1, (double)t);
    const double bc2 = 1.0 - pow(beta2, (double)t);
    for(unsigned int i = 0; i < P; i++)
    {
      const double gi = g.getVal(i);
      const double mi = beta1 * m.getVal(i) + (1.0 - beta1) * gi;
      const double vi = beta2 * v.getVal(i) + (1.0 - beta2) * gi * gi;
      m.setVal(mi, i);
      v.setVal(vi, i);
      const double mhat = mi / bc1;
      const double vhat = vi / bc2;
      param.setVal(param.getVal(i) + lr * mhat / (sqrt(vhat) + eps), i);
    }
    model.setStochasticParams(param);
    model.afterBatchStep(batch);

    StochasticOptimiserEvent ev;
    ev.iteration = it;
    ev.objectiveEstimate = lastObj;
    ev.batchSize = B;
    ev.terminal = (it == maxIters);
    model.notifyProgress(ev);

    lr *= lrDecay;
  }
  return lastObj;
}
