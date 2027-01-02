// CIP-0073: candidate defaults on real data, from the CIP-0072 program. Input from
// cip/cip0072/experiments/real_data/make_data.py TASK 5. stdin: repeated "task split flip ntr nte q" + rows "flipped y x..." (train), "0 y x..." (test)
#include <iostream>
#include <cstdio>
#include <cmath>
#include <string>
#include <chrono>
#include "CIvm.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"
#include "ndlutil.h"
using namespace std;
int main()
{
  string task; int split, M; double flip; unsigned int ntr, nte, q;
  while(cin >> task >> split >> flip >> ntr >> nte >> q)
  {
    CMatrix X(ntr,q), y(ntr,1), Xt(nte,q), yt(nte,1); vector<int> bad(ntr);
    double v;
    for(unsigned int i=0;i<ntr;i++){ cin>>bad[i]>>v; y.setVal(v,i,0); for(unsigned int j=0;j<q;j++){cin>>v; X.setVal(v,i,j);} }
    for(unsigned int i=0;i<nte;i++){ int b; cin>>b>>v; yt.setVal(v,i,0); for(unsigned int j=0;j<q;j++){cin>>v; Xt.setVal(v,i,j);} }
    const int Ms[]={10,25,100}; const char* names[]={"entropy","random","expected","random-then-expected"}; const int crit[]={CIvm::ENTROPY,CIvm::RANDOM,CIvm::EXPECTED,CIvm::RANDOM};
    for(int mi=0;mi<3;mi++) for(int c=0;c<4;c++)
    {
      M=Ms[mi];
      ndlutil::init_genrand(1000UL*split+M);
      double err=NAN,nlpd=NAN,share=NAN,ls=NAN,rv=NAN,wv=NAN; string status="ok";
      auto t0=chrono::steady_clock::now();
      try {
        CCmpndKern k(X); CRbfKern r(X); r.setLengthScale(sqrt((double)q));
#ifdef SECOND_START
        r.setLengthScale(2*sqrt((double)q)); r.setVariance(4.0);
#endif
        CBiasKern b(X); CWhiteKern w(X); w.setVariance(0.01);
        k.addKern(&r); k.addKern(&b); k.addKern(&w);
        CProbitNoise noise(&y); noise.setGpyMode(true);
        CIvm m(&X,&y,&k,&noise,crit[c],M,0);
        m.optimise(4,30,0);
        if(c==3) m.setTypeSelection((unsigned)CIvm::EXPECTED); m.init(); m.selectPoints();
        CMatrix mu(nte,1), var(nte,1); m.latentMeanVar(mu,var,Xt);
        int e=0; double nl=0; 
        for(unsigned int i=0;i<nte;i++){ double z=yt.getVal(i,0)*(mu.getVal(i,0)+noise.getBiasVal(0))/sqrt(1+var.getVal(i,0)); e+=!(z>0); nl-=ndlutil::lnCumGaussian(z);} 
        err=(double)e/nte; nlpd=nl/nte; int nb=0; for(int i=0;i<M;i++) nb+=bad[m.getActivePoint(i)]; share=(double)nb/M;
        CMatrix p(1,k.getNumParams()); k.getParams(p); ls=p.getVal(0); rv=p.getVal(1); wv=p.getVal(3);
        if(!isfinite(nlpd)) status="nonfinite";
      } catch(ndlexceptions::Error& e){ status="error"; cerr<<task<<" "<<split<<" "<<names[c]<<" "<<M<<": "<<e.getMessage()<<endl; }
      double s=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
      printf("%s,%d,%g,%d,%s,%.6f,%.6f,%.4f,%.5g,%.5g,%.5g,%.2f,%s\n",task.c_str(),split,flip,M,names[c],err,nlpd,share,ls,rv,wv,s,status.c_str()); fflush(stdout);
    }
  }
}
