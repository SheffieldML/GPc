#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdlib>
#include "CIvm.h"
#include "CKern.h"
#include "ndlutil.h"
#ifndef ROUNDS
#define ROUNDS 6
#endif
// CIP-0073: candidate defaults on synthetic data. Arguments: seeds. Build with -DROUNDS=15 for
// the number of learning rounds in gpc.IVM. Columns: seed, % of labels flipped, points,
// criterion (for learning, then for the final choice), error, negative log probability.
// gpc.IVM's settings: RBF + White at their defaults, GPy-mode probit. learn/final criterion pairs.
int main(int c,char** a){ int E=CIvm::ENTROPY,R=CIvm::RANDOM,X_=CIvm::EXPECTED;
 struct{const char*n;int l,f;} C[]={{"entropy",E,E},{"random",R,R},{"expected",X_,X_},{"random-then-expected",R,X_},{"random-then-entropy",R,E}};
 for(int q=1;q<c;q++){ int seed=atoi(a[q]); for(int fl=0;fl<2;fl++){ ndlutil::init_genrand(900+seed); int n=2000; CMatrix X(n,2),y(n,1); X.randn(); std::vector<int> t(n);
  for(int i=0;i<n;i++){ t[i]=sin(2*X.getVal(i,0))+X.getVal(i,1)>0?1:-1; double u=ndlutil::rand(); y.setVal(fl&&u<0.1?-t[i]:t[i],i,0);} 
  for(int M:{10,25,50,100,200}) for(auto&k:C){ double e=NAN,nl=NAN; try{ CCmpndKern K(X); CRbfKern r(X); CWhiteKern w(X); K.addKern(&r); K.addKern(&w); CProbitNoise nz(&y); nz.setGpyMode(true);
    CIvm m(&X,&y,&K,&nz,k.l,M,0); m.optimise(ROUNDS,30,0); if(k.f!=k.l){ m.setTypeSelection((unsigned)k.f); m.init(); m.selectPoints(); }
    CMatrix mu(n,1),v(n,1); m.latentMeanVar(mu,v,X); int b=0; double s=0; for(int i=0;i<n;i++){ double z=mu.getVal(i,0)/sqrt(1+v.getVal(i,0)); b+=(z>0?1:-1)!=t[i]; s-=ndlutil::lnCumGaussian(z*t[i]); } e=(double)b/n; nl=s/n; }catch(ndlexceptions::Error&){ }
   printf("%d %d %d %s %.4f %.4f\n",seed,fl*10,M,k.n,e,nl); fflush(stdout);} } } }
