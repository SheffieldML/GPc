#include "ndlutil.h"
#include "CMatrix.h"
#include <atomic>
#include <iostream>
#include <thread>
#include <vector>

int testFunctions();
int testFunction(string funcName);
int testGaussOverDiffCumGaussian();
int testLnDiffCumGaussian();
int testConsts();
int testThreadLocalRng();

int main()
{
  cout << "eps is: " << ndlutil::EPS << endl;
  cout << "matchtol is: " << ndlutil::MATCHTOL << endl;
  int fail = 0;
  fail+= testFunctions();
  fail+= testConsts();
  fail+= testThreadLocalRng();
  cout << "Total failures: " << fail << endl;
  return fail > 0 ? 1 : 0;
}

// CIP-001F / REQ-0010: per-thread Mersenne + Box-Muller.
int testThreadLocalRng()
{
  int fail = 0;
  ndlutil::init_genrand(42UL);
  (void)ndlutil::randn();  // leave a Box-Muller spare
  ndlutil::init_genrand(42UL);
  const double a0 = ndlutil::randn();
  const double a1 = ndlutil::randn();
  const double a2 = ndlutil::rand();
  ndlutil::init_genrand(42UL);
  if(ndlutil::randn() != a0 || ndlutil::randn() != a1 || ndlutil::rand() != a2)
  {
    cout << "FAILURE: same-thread reseed must reproduce randn/rand after resetRandn." << endl;
    fail++;
  }
  else
    cout << "same-thread RNG reseed passes." << endl;

  atomic<int> ok{1};
  vector<double> first(2, 0.0);
  vector<thread> workers;
  for(int t = 0; t < 2; t++)
  {
    workers.emplace_back([t, &first, &ok]() {
      ndlutil::init_genrand(100UL + static_cast<unsigned long>(t));
      first[t] = ndlutil::randn();
      for(int i = 0; i < 64; i++)
      {
        (void)ndlutil::randn();
        (void)ndlutil::rand();
      }
      if(!(first[t] == first[t]))  // NaN check
        ok.store(0);
    });
  }
  for(auto& th : workers)
    th.join();
  if(!ok.load())
  {
    cout << "FAILURE: two-thread RNG drew non-finite values." << endl;
    fail++;
  }
  else if(first[0] == first[1])
  {
    cout << "FAILURE: independent thread seeds should not share the first randn." << endl;
    fail++;
  }
  else
    cout << "two-thread RNG isolation smoke passes." << endl;
  return fail;
}

int testConsts()
{
  // Compare stored constants to recomputed values with MATCHTOL (not DBL_EPSILON):
  // cross-library / MATLAB-era fixtures disagree at ~1e-15..1e-14.
  int fail=0;
  double diff=abs(ndlutil::LOGTWOPI-log(2*M_PI));
  if(diff<=ndlutil::MATCHTOL)
    cout << "log(2*pi) passes." << endl;
  else 
  {
    cout << "FAILURE: log(2*pi)." << ": absolute difference " << diff << endl;
    fail++;
  }
  diff=abs(ndlutil::HALFLOGTWOPI-.5*log(2*M_PI));
  if(diff<=ndlutil::MATCHTOL)
    cout << ".5*log(2*pi) passes." << endl;
  else 
  {
    cout << "FAILURE: .5*log(2*pi)." << ": absolute difference " << diff << endl;
    fail++;
  }
  diff=abs(ndlutil::HALFSQRTTWO-.5*sqrt(2.0));
  if(diff<=ndlutil::MATCHTOL)
    cout << ".5*sqrt(2) passes." << endl;
  else 
  {
    cout << "FAILURE: .5*sqrt(2)." << ": absolute difference " << diff << endl;
    fail++;
  }
  diff=abs(ndlutil::SQRTTWOPI-sqrt(2*M_PI));
  if(diff<=ndlutil::MATCHTOL)
    cout << "sqrt(2*pi) passes." << endl;
  else 
  {
    cout << "FAILURE: sqrt(2*pi)." << ": absolute difference " << diff  << endl;
    fail++;
  }
  return fail;
}
//y=ndlutil::lnCumGaussSum(double u1, double u2, double w1, double w2);

int testFunctions()
{
  int fail = 0;
  fail+=testFunction("ngaussian");
  fail+=testFunction("cumGaussian");
  fail+=testFunction("invCumGaussian");
  fail+=testFunction("gradLnCumGaussian");
  fail+=testFunction("lnCumGaussian");
  fail+=testFunction("sigmoid");
  fail+=testFunction("invSigmoid");
  fail+=testFunction("erfcinv");
  fail+=testFunction("gamma");
  fail+=testFunction("gammaln");
  fail+=testFunction("digamma");
  fail+=testGaussOverDiffCumGaussian();
  fail+=testLnDiffCumGaussian();
  return fail;
}
int testLnDiffCumGaussian()
{
  int fail = 0;
  string fileName = "matfiles" + ndlstrutil::dirSep() + "lnDiffCumGaussianNdlutilTest.mat";
  CMatrix uprime(1, 1);
  uprime.readMatlabFile(fileName, "uprime");
  CMatrix u(1, 1);
  u.readMatlabFile(fileName, "u");
  CMatrix y(1, 1);
  y.readMatlabFile(fileName, "y");
  for(int i=0; i<y.getNumElements(); i++)
  {
    double diff = y.getVal(i)-ndlutil::lnDiffCumGaussian(u.getVal(i), uprime.getVal(i));
    if(abs(diff)>ndlutil::MATCHTOL)
    {
	  
      cout << "FAILURE: lnDiffCumGaussian for u = " << u.getVal(i) << " and uprime =  " << uprime.getVal(i)  <<  ": absolute difference " << diff << endl;
      fail++;
    }
  }
  if(fail==0)
    cout << "lnDiffCumGaussian test passed." << endl;
  return fail;  
}
int testGaussOverDiffCumGaussian()
{
  int fail = 0;
  string fileName = "matfiles" + ndlstrutil::dirSep() + "gaussOverDiffCumGaussianNdlutilTest.mat";
  CMatrix uprime(1, 1);
  uprime.readMatlabFile(fileName, "uprime");
  CMatrix u(1, 1);
  u.readMatlabFile(fileName, "u");
  CMatrix order(1, 1);
  order.readMatlabFile(fileName, "order");
  CMatrix y(1, 1);
  y.readMatlabFile(fileName, "y");
  for(int i=0; i<y.getNumElements(); i++)
  {
    double diff = y.getVal(i)-ndlutil::gaussOverDiffCumGaussian(u.getVal(i), uprime.getVal(i), (int)order.getVal(i));
    if(abs(diff)>ndlutil::MATCHTOL)
    {	  
      cout << "FAILURE: gaussOverDiffCumGaussian for u = " << u.getVal(i) << " and uprime =  " << uprime.getVal(i)  <<  " and order = " << order.getVal(i) << ": absolute difference " << diff << endl;
      fail++;
    }
  }
  if(fail==0)
    cout << "gaussOverDiffCumGaussian test passed." << endl;
  return fail;  
}
int testFunction(string funcName)
{
  int fail = 0;
  string fileName = "matfiles" + ndlstrutil::dirSep() + funcName+"NdlutilTest.mat";
  CMatrix xMat(1, 1);
  xMat.readMatlabFile(fileName, "x");
  CMatrix yMat(1, 1);
  yMat.readMatlabFile(fileName, "y");
  double x=xMat.getVal(0);
  double trueY=yMat.getVal(0);
  double y;
  if(funcName=="ngaussian")
    y=ndlutil::ngaussian(x);
  else if(funcName=="cumGaussian")    
    y=ndlutil::cumGaussian(x);
  else if(funcName=="gradLnCumGaussian")
    y=ndlutil::gradLnCumGaussian(x);
  else if(funcName=="invCumGaussian")
    y=ndlutil::invCumGaussian(x);
  else if(funcName=="lnCumGaussian")
    y=ndlutil::lnCumGaussian(x);
  else if(funcName=="sigmoid")
    y=ndlutil::sigmoid(x);
  else if(funcName=="invSigmoid")
    y=ndlutil::invSigmoid(x);
  else if(funcName=="erfcinv")
    y=ndlutil::erfcinv(x);
  else if(funcName=="gamma")
    y=ndlutil::gamma(x);
  else if(funcName=="gammaln")
    y=ndlutil::gammaln(x);
  else if(funcName=="digamma")
    y=ndlutil::digamma(x);
  double diff = abs(y-trueY);
  if(diff<=ndlutil::MATCHTOL)
    cout << funcName << " test passed." << endl;
  else
  {
    cout << "FAILURE: " << funcName << ": absolute difference " << diff << endl;
    fail++;
  }
  return fail;
}
  
