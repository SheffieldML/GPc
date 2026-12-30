/* CIP-0014 Phase A: GPy-like parameter path façade tests (no matio). */
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "CKern.h"
#include "CDist.h"
#include "CPosteriorTarget.h"
#include "CSde.h"
#include "CModelDescription.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

int failures = 0;

void expect(bool cond, const string& label)
{
  if(cond)
    cout << "PASS: " << label << endl;
  else
  {
    cout << "FAIL: " << label << endl;
    failures++;
  }
}

void expectNear(double got, double want, double tol, const string& label)
{
  if(std::fabs(got-want)<=tol)
    cout << "PASS: " << label << endl;
  else
  {
    cout << "FAIL: " << label << " (got " << got << ", want " << want << ")" << endl;
    failures++;
  }
}

} // namespace

int main()
{
  const double tol=1e-12;

  // --- Atomic RBF: lengthscale conversion ---
  {
    CRbfKern rbf(2);
    rbf.setByPath("lengthscale", 2.0);
    expectNear(rbf.getParam(0), 0.25, tol, "RBF set lengthscale=2 stores inverseWidth=1/4");
    expectNear(rbf.getByPath("lengthscale"), 2.0, tol, "RBF get lengthscale recovers 2");
    rbf.setByPath("inv_lengthscale", 4.0);
    expectNear(rbf.getParam(0), 4.0, tol, "RBF inv_lengthscale sets inverseWidth directly");
    expectNear(rbf.getByPath("lengthscale"), 0.5, tol, "RBF lengthscale after inv_lengthscale=4");
    rbf.setByPath("inverseWidth", 9.0);
    expectNear(rbf.getParam(0), 9.0, tol, "RBF legacy inverseWidth alias");
    rbf.setByPath("variance", 1.5);
    expectNear(rbf.getByPath("variance"), 1.5, tol, "RBF variance path");

    vector<string> paths=rbf.paramPaths();
    expect(paths.size()==2 && paths[0]=="lengthscale" && paths[1]=="variance",
           "RBF paramPaths are GPy names");
  }

  // --- Exp lengthscale ---
  {
    CExpKern expk(1);
    expk.setByPath("lengthscale", 5.0);
    expectNear(expk.getParam(0), 0.2, tol, "Exp lengthscale=5 stores inverseWidth=1/5");
    expectNear(expk.getByPath("lengthscale"), 5.0, tol, "Exp get lengthscale");
  }

  // --- CIP-004B sde_exp: same inverseWidth=1/ℓ conversion as CExpKern ---
  {
    CSdeExpKern sde(1);
    sde.setByPath("lengthscale", 5.0);
    expectNear(sde.getParam(0), 0.2, tol, "sde_exp lengthscale=5 stores inverseWidth=1/5");
    expectNear(sde.getByPath("lengthscale"), 5.0, tol, "sde_exp get lengthscale");
    expectNear(sde.lengthscalePower(0), 1.0, tol, "sde_exp lengthscalePower is 1");
  }

  // --- CIP-0024 EQ / ExpQuad: lengthscale-first surface, shared RBF maths ---
  {
    CEqKern eq(2);
    CRbfKern rbf(2);
    expect(eq.getType()=="eq", "EQ stream type is eq");
    expect(eq.gpyComponentName()=="ExpQuad", "EQ gpyComponentName is ExpQuad");
    eq.setByPath("lengthscale", 2.0);
    eq.setByPath("variance", 1.5);
    expectNear(eq.getParam(0), 0.25, tol, "EQ set lengthscale=2 stores inverseWidth=1/4");
    expectNear(eq.getByPath("lengthscale"), 2.0, tol, "EQ get lengthscale recovers 2");
    rbf.setInverseWidth(0.25);
    rbf.setVariance(1.5);

    CMatrix X(3, 2);
    X.randn(1.0, 0.0);
    CMatrix Keq(3, 3);
    CMatrix Krbf(3, 3);
    eq.compute(Keq, X);
    rbf.compute(Krbf, X);
    expect(Keq.equals(Krbf, 1e-12), "EQ K matches RBF at equivalent inverseWidth");

    CCmpndKern cmpnd(2);
    CEqKern eqLeaf(2);
    CWhiteKern white(2);
    cmpnd.addKern(&eqLeaf);
    cmpnd.addKern(&white);
    vector<string> paths=cmpnd.paramPaths();
    expect(paths.size()>=3 && paths[0]=="ExpQuad.lengthscale" && paths[1]=="ExpQuad.variance",
           "compound EQ paths use ExpQuad component name");
    cmpnd.setByPath("ExpQuad.lengthscale", 3.0);
    expectNear(cmpnd.getByPath("ExpQuad.lengthscale"), 3.0, tol, "compound ExpQuad.lengthscale round-trip");

    // Stream write preserves type eq (read aliases covered by factory).
    ostringstream out;
    eq.writeParamsToStream(out);
    expect(out.str().find("eq")!=string::npos, "EQ writeParamsToStream mentions type eq");
  }

  // --- Matern spelling ---
  {
    CMatern32Kern m32(1);
    m32.setByPath("lengthscale", 1.25);
    expectNear(m32.getParam(0), 1.25, tol, "Mat32 lengthscale is identity on lengthScale");
    expect(m32.gpyComponentName()=="Mat32", "Mat32 gpyComponentName");
  }

  // --- Compound rbf+white + duplicate rbf ---
  {
    CCmpndKern cmpnd(1);
    CRbfKern rbf(1);
    CWhiteKern white(1);
    CRbfKern rbf2(1);
    cmpnd.addKern(&rbf);
    cmpnd.addKern(&white);
    cmpnd.addKern(&rbf2);

    vector<string> paths=cmpnd.paramPaths();
    expect(paths.size()==5, "cmpnd rbf+white+rbf has 5 paths");
    expect(paths[0]=="rbf.lengthscale" && paths[1]=="rbf.variance", "first rbf paths");
    expect(paths[2]=="white.variance", "white path");
    expect(paths[3]=="rbf_1.lengthscale" && paths[4]=="rbf_1.variance", "second rbf is rbf_1");

    cmpnd.setByPath("rbf.lengthscale", 2.0);
    cmpnd.setByPath("rbf.variance", 3.0);
    cmpnd.setByPath("white.variance", 1e-4);
    cmpnd.setByPath("rbf_1.lengthscale", 4.0);
    expectNear(cmpnd.getByPath("rbf.lengthscale"), 2.0, tol, "cmpnd get rbf.lengthscale");
    expectNear(cmpnd.getByPath("rbf_1.lengthscale"), 4.0, tol, "cmpnd get rbf_1.lengthscale");
    expectNear(cmpnd.getParam(0), 0.25, tol, "cmpnd flat index 0 is first inverseWidth");
    expect(cmpnd.getParamName(0)=="rbf.lengthscale", "dotted getParamName");

    bool threw=false;
    try { cmpnd.paramIndex("nope.variance"); }
    catch(ndlexceptions::Error&) { threw=true; }
    expect(threw, "unknown path throws");
  }

  // --- constrainPositive / None ---
  {
    CRbfKern rbf(1);
    const unsigned int nTransBefore=rbf.getNumTransforms();
    expect(nTransBefore>=1, "RBF starts with transforms");
    rbf.constrainNone("variance");
    // variance index 1 should have no transform; lengthscale/inverseWidth still does
    bool varHas=false;
    for(unsigned int i=0; i<rbf.getNumTransforms(); i++)
      if(rbf.getTransformIndex(i)==1) varHas=true;
    expect(!varHas, "constrainNone removes variance transform");
    rbf.constrainPositive("variance");
    varHas=false;
    for(unsigned int i=0; i<rbf.getNumTransforms(); i++)
      if(rbf.getTransformIndex(i)==1) varHas=true;
    expect(varHas, "constrainPositive restores variance transform");
  }

  // --- CIP-0070: RatQuad, MLP and Poly in GPy's conventions ---
  {
    // Streams from before CIP-0070 have no form key; their lengthscale is GPy's over sqrt(alpha).
    CMatrix X(4, 2);
    for(unsigned int i=0; i<4; i++)
    {
      X.setVal(0.3*i*i, i, 0);
      X.setVal(1.0-0.4*i, i, 1);
    }
    CRatQuadKern iso(X);
    CRatQuadardKern ard(X);
    CSdeRatQuadKern sde(1);
    CKern* kerns[] = {&iso, &ard, &sde};
    for(unsigned int n=0; n<3; n++)
    {
      CKern& kern = *kerns[n];
      kern.setByPath("power", 4.0);
      kern.setByPath("lengthscale", 0.8);
      std::ostringstream out;
      kern.toStream(out);
      std::istringstream now(out.str());
      std::unique_ptr<CKern> same(readKernFromStream(now));
      expect(same->equals(kern), kern.getType()+" stream round trip");
      const string key = "lengthScaleForm=gpy\n";
      string text = out.str();
      const size_t pos = text.find(key);
      expect(pos!=string::npos, kern.getType()+" stream names its form");
      string old = text;
      old.erase(pos, key.size());
      std::istringstream before(old);
      std::unique_ptr<CKern> converted(readKernFromStream(before));
      expectNear(converted->getByPath("lengthscale"), 1.6, 1e-12, kern.getType()+" old stream converts");
      expectNear(converted->getByPath("power"), 4.0, 1e-12, kern.getType()+" old stream keeps power");
      text.replace(pos, key.size(), "lengthScaleForm=other\n");
      std::istringstream bad(text);
      bool threw = false;
      try { std::unique_ptr<CKern> k(readKernFromStream(bad)); }
      catch(ndlexceptions::Error&) { threw = true; }
      expect(threw, kern.getType()+" unknown form throws");
    }
    CMatrix K(4, 4);
    iso.compute(K, X);
    expectNear(K.getVal(1, 0), pow(1.0 + 0.5*(0.09+0.16)/0.64, -4.0), 1e-12, "RatQuad covariance is GPy's");

    CCmpndKern sum(2);
    CMlpKern mlp(2);
    CWhiteKern white(2);
    sum.addKern(&white);
    sum.addKern(&mlp);
    sum.setByPath("mlp.variance", 1.0);
    expectNear(sum.getByPath("mlp.variance"), 1.0, tol, "mlp.variance round trip");
    expectNear(sum.getParam(3), 2.0/M_PI, tol, "stored MLP variance is unchanged");
    expect(sum.pathScale(0)==1.0 && sum.pathScale(99)==1.0, "other parameters are not scaled");
    sum.constrainBounded("mlp.variance", 0.5, 2.0);
    expectNear(sum.getByPath("mlp.variance"), 1.0, tol, "bounds on mlp.variance are in GPy units");
    sum.setByPath("mlp.variance", 0.5);
    sum.constrainZeroOne("mlp.variance");
    expectNear(sum.getByPath("mlp.variance"), 0.5, tol, "zero-one on mlp.variance is in GPy units");

    // Wrappers report the units of the kernel they wrap.
    CMlpKern base(1);
    base.setByPath("variance", 1.3);
    CExpKern expBase(1);
    expBase.setByPath("lengthscale", 0.8);
    CBiasKern bias(1);
    CMatrix flip(1, 1, -1.0);
    CMatrix split(1, 1, 1.5);
    const CKern* leaves[] = {&base, &expBase};
    const string leafNames[] = {"variance", "lengthscale"};
    const double leafValues[] = {1.3, 0.8};
    for(unsigned int n=0; n<2; n++)
    {
      const CKern& leaf = *leaves[n];
      const vector<const CKern*> list = {&bias, &leaf};
      const CDiffKern diff(leaf, 0);
      const CSymmetricKern sym(leaf, flip);
      const CSplitKern splitKern(leaf, split);
      const CDeTimeKern deTime(leaf, 1, split);
      const CIndependentOutputsKern indep(list);
      const CHierarchicalKern hier(list);
      const CMultioutputKern multi(list);
      const CMultioutputDerivKern deriv({&leaf, &diff}, {0, 0});
      const CMultioutputDerivKern derivSecond({&bias, &leaf, &diff}, {0, 1, 1});
      // A wrapper of a wrapper finds the innermost kernel.
      const CSymmetricKern nested(sym, flip);
      const CKern* wrappers[] = {&diff, &sym, &splitKern, &deTime, &indep, &hier, &multi, &deriv, &derivSecond, &nested};
      for(const CKern* wrapper : wrappers)
      {
        const string label = wrapper->getType()+" of "+leaf.getType();
        // The bias variance comes first in the lists, so find the leaf's parameter by its owner.
        bool found = false;
        for(unsigned int i=0; i<wrapper->getNumParams(); i++)
        {
          unsigned int local = i;
          const CKern& owner = wrapper->paramOwner(local);
          if(owner.getType()!=leaf.getType() || owner.paramPaths()[local]!=leafNames[n])
            continue;
          found = true;
          expectNear(wrapper->getByPath(wrapper->paramPaths()[i]), leafValues[n], tol, label+" value");
          expect(wrapper->pathScale(i)==leaf.pathScale(local), label+" pathScale");
          expect(wrapper->lengthscalePower(i)==leaf.lengthscalePower(local), label+" lengthscalePower");
        }
        expect(found, label+" owner");
        unsigned int beyond = wrapper->getNumParams();
        if(wrapper==&indep || wrapper==&hier || wrapper==&multi || wrapper==&deriv)
          expect(&wrapper->paramOwner(beyond)==wrapper, label+" owns an index past the end");
      }
    }
    const CSymmetricKern emptySym;
    const CSplitKern emptySplit;
    unsigned int zero = 0;
    expect(&emptySym.paramOwner(zero)==&emptySym && &emptySplit.paramOwner(zero)==&emptySplit,
           "a wrapper without a base owns its parameters");

    // A prior named by path is stated on GPy's variance.
    CMlpKern withPrior(1);
    withPrior.setByPath("variance", 1.3);
    CGammaDist* gammaPrior = new CGammaDist();
    gammaPrior->setParam(3.0, 0);
    gammaPrior->setParam(2.0, 1);
    std::unique_ptr<CDist> attached(withPrior.addPriorInPathUnits(gammaPrior, 2, "variance"));
    expect(attached->getType()=="scaleview", "MLP variance prior is a scaled view");
    expectNear(attached->logProb(withPrior.getParam(2)), gammaPrior->logProb(1.3)+log(M_PI/2.0), 1e-12,
               "MLP variance prior is evaluated at GPy's variance");
    expect(CMlpKern(1).pathScale(0)==1.0, "MLP weight variance is not scaled");

    // Samples are reported in the units of the path.
    SampledParam mlpSample, expSample;
    describeKernParam(mlpSample, withPrior, 2);
    expectNear(mlpSample.reportValue(withPrior.getParam(2)), 1.3, tol, "sampled MLP variance is GPy's");
    describeKernParam(expSample, expBase, 0);
    expectNear(expSample.reportValue(expBase.getParam(0)), 0.8, tol, "sampled lengthscale is GPy's");

    CPolyKern poly(2);
    poly.setByPath("bias", 0.4);
    poly.constrainZeroOne("bias");
    expect(poly.getParamTransform(1)->getType()=="sigmoid", "zero-one on an unscaled parameter");
    poly.setByPath("scale", 0.7);
    expectNear(poly.getByPath("weight_variance"), 0.7, tol, "Poly scale has its stored name as an alias");
    expect(poly.paramPaths()[1]=="bias", "Poly bias path");

    CScaleViewDist view(new CGammaDist(), 2.0);
    view.setParam(3.0, 1);
    std::ostringstream vout;
    view.toStream(vout);
    std::istringstream vin(vout.str());
    std::unique_ptr<CDist> back(readDistFromStream(vin));
    const double x = 0.7, h = 1e-6;
    expectNear(back->logProb(x), view.getInner().logProb(2.0*x)+log(2.0), 1e-12, "scale view density");
    expectNear(back->getGradInput(x), (view.logProb(x+h)-view.logProb(x-h))/(2.0*h), 1e-7, "scale view gradient");
    expectNear(back->getParam(0), 2.0, tol, "scale view stream");
    expectNear(back->getParam(1), 3.0, tol, "scale view inner parameter");
    std::unique_ptr<CDist> copy(view.clone());
    copy->setParam(4.0, 0);
    expectNear(copy->getParam(0), 4.0, tol, "scale view scale can be set");
    expectNear(view.getScale(), 2.0, tol, "a scale view copy is independent");
    copy->setInitParam();
    expectNear(copy->getParam(0), 1.0, tol, "scale view default scale");
    int refused = 0;
    try { CScaleViewDist noInner(0, 2.0); } catch(ndlexceptions::Error&) { refused++; }
    try { CScaleViewDist badScale(new CGammaDist(), 0.0); } catch(ndlexceptions::Error&) { refused++; }
    expect(refused==2, "scale view needs an inner distribution and a positive scale");
  }

  // --- MLP name aliases ---
  {
    CMlpKern mlp(1);
    expect(mlp.paramPaths()[0]=="weight_variance", "mlp weight_variance path");
    mlp.setByPath("weight_variance", 2.0);
    expectNear(mlp.getByPath("weightVariance"), 2.0, tol, "mlp legacy alias get");
  }

  // --- CIP-001E describe / display ---
  {
    CRbfKern rbf(1);
    rbf.setByPath("lengthscale", 2.0);
    rbf.setByPath("variance", 1.5);
    ModelDescription desc = rbf.describe();
    expect(desc.params.size() == 2, "RBF describe has two params");
    expect(desc.params[0].path == "lengthscale", "RBF describe path lengthscale");
    expectNear(desc.params[0].value, 2.0, tol, "RBF describe lengthscale value");
    expect(desc.params[1].path == "variance", "RBF describe path variance");
    expectNear(desc.params[1].value, 1.5, tol, "RBF describe variance value");
    std::ostringstream oss;
    rbf.display(oss);
    const string text = oss.str();
    // CIP-001E Paramz-style table prints bare paths (no "lengthscale:" labels).
    expect(text.find("lengthscale") != string::npos, "RBF display contains lengthscale");
    expect(text.find("variance") != string::npos, "RBF display contains variance");
    expect(text.find("Parameters:") != string::npos, "RBF display has Parameters header");
  }

  // --- CIP-005B Phase 2–3: bulk-native flags + white contiguous param block ---
  {
    CRbfKern rbf(1);
    CMlpKern mlp(1);
    CMlpardKern mlpard(2);
    CWhiteKern white(1);
    expect(rbf.isBulkNative(), "RBF isBulkNative");
    expect(mlp.isBulkNative(), "MLP isBulkNative");
    expect(mlpard.isBulkNative(), "MLPARD isBulkNative");
    expect(!white.isBulkNative(), "White is not bulk-native");

    expect(white.paramBlockActive(), "White param block active after setInitParam");
    expect(white.getParamLeaves().size() == 1, "White has one variance leaf");
    expect(white.getParamLeaves()[0].name == "variance", "White leaf name");
    expect(white.getParamLeaves()[0].offset == 0, "White leaf offset");

    CMatrix p(1, 1);
    white.getParams(p);
    expectNear(p.getVal(0), white.getParam(0), tol, "White getParams uses param block");

    p.setVal(0.42, 0);
    white.setParams(p);
    expectNear(white.getParam(0), 0.42, tol, "White setParams updates variance");
    expectNear(white.getParamBlock().getVal(0), 0.42, tol, "White setParams syncs block");

    white.setParam(0.7, 0);
    expectNear(white.getParamBlock().getVal(0), 0.7, tol, "White setParam updates block");

    white.clearParamLeaves();
    expect(white.getParamLeaves().empty(), "White clearParamLeaves");
  }

  // --- CIP-005B Phase 3: leaf coverage (union of ranges = nParams) ---
  auto leafCoverageOk = [](const CKern& kern) -> bool {
    const unsigned int n = kern.getNumParams();
    vector<bool> hit(n, false);
    const vector<CParamLeaf>& leaves = kern.getParamLeaves();
    if(leaves.empty() || !kern.paramBlockActive())
      return false;
    for(size_t li = 0; li < leaves.size(); li++)
    {
      const CParamLeaf& leaf = leaves[li];
      unsigned int len = leaf.size;
      if(len == 0)
      {
        if(!leaf.shape.empty())
        {
          len = 1;
          for(size_t s = 0; s < leaf.shape.size(); s++)
            len *= leaf.shape[s];
        }
        else if(li + 1 < leaves.size())
          len = leaves[li + 1].offset - leaf.offset;
        else
          len = n - leaf.offset;
      }
      if(leaf.offset + len > n)
        return false;
      for(unsigned int k = 0; k < len; k++)
        hit[leaf.offset + k] = true;
    }
    for(unsigned int i = 0; i < n; i++)
      if(!hit[i])
        return false;
    return true;
  };

  {
    CRbfKern rbf(2);
    CMlpKern mlp(2);
    CMlpardKern mlpard(3);
    CBiasKern bias(1);
    expect(rbf.paramBlockActive() && leafCoverageOk(rbf), "RBF leaf coverage");
    expect(mlp.paramBlockActive() && leafCoverageOk(mlp), "MLP leaf coverage");
    expect(mlpard.paramBlockActive() && leafCoverageOk(mlpard), "MLPARD leaf coverage");
    expect(mlpard.getParamLeaves().size() == 4, "MLPARD has 3 scalars + scales leaf");
    expect(mlpard.getParamLeaves()[3].shape.size() == 1 &&
           mlpard.getParamLeaves()[3].shape[0] == 3, "MLPARD scales leaf shape");
    expect(bias.paramBlockActive() && leafCoverageOk(bias), "Bias leaf coverage");

    CMatrix pr(1, rbf.getNumParams());
    rbf.getParams(pr);
    for(unsigned int i = 0; i < rbf.getNumParams(); i++)
      expectNear(pr.getVal(i), rbf.getParam(i), tol, "RBF getParams matches getParam");

    CCmpndKern cmpnd(2);
    CRbfKern rbfChild(2);
    CWhiteKern whiteChild(2);
    cmpnd.addKern(&rbfChild);
    cmpnd.addKern(&whiteChild);
    expect(cmpnd.paramBlockActive() && leafCoverageOk(cmpnd), "Cmpnd leaf coverage after addKern");
    cmpnd.setParam(0.55, 0);
    expectNear(cmpnd.getParamBlock().getVal(0), 0.55, tol, "Cmpnd setParam syncs block");
  }

  // --- CIP-005F Phase A: richer leaves match transArray / fix / priors ---
  {
    CRbfKern rbf(1);
    expect(rbf.getParamLeaves().size() == 2, "RBF two scalar leaves");
    expect(rbf.getParamLeaves()[0].size == 1 && rbf.getParamLeaves()[1].size == 1,
           "RBF leaf sizes are 1");
    expect(rbf.getParamLeaves()[0].transforms.size() == 1
           && rbf.getParamLeaves()[0].transforms[0].transform != 0
           && rbf.getParamLeaves()[0].transforms[0].transform->getType() == "exp",
           "RBF inverseWidth leaf has exp transform");
    expect(rbf.getParamLeaves()[1].transforms.size() == 1
           && rbf.getParamLeaves()[1].transforms[0].transform->getType() == "exp",
           "RBF variance leaf has exp transform");
    expect(rbf.getParamLeaves()[0].fixed.size() == 1 && rbf.getParamLeaves()[0].fixed[0] == 0,
           "RBF inverseWidth unfixed");
    expect(rbf.getParamLeaves()[0].priors.empty(), "RBF no priors at init");

    rbf.setParamFixed(1, true);
    expect(rbf.getParamLeaves()[1].fixed[0] == 1, "RBF variance leaf fixed after setParamFixed");
    rbf.setParamFixed(1, false);
    expect(rbf.getParamLeaves()[1].fixed[0] == 0, "RBF variance leaf unfixed");

    rbf.constrainNone("variance");
    expect(rbf.getParamLeaves()[1].transforms.empty(),
           "constrainNone clears variance leaf transform");
    rbf.constrainPositive("variance");
    expect(rbf.getParamLeaves()[1].transforms.size() == 1
           && rbf.getParamLeaves()[1].transforms[0].transform->getType() == "exp",
           "constrainPositive restores variance leaf transform");

    CGammaDist gammaPrior;
    rbf.addPrior(&gammaPrior, 1);
    expect(rbf.getParamLeaves()[1].priors.size() == 1
           && rbf.getParamLeaves()[1].priors[0].prior == &gammaPrior
           && rbf.getParamLeaves()[1].priors[0].localIndices.size() == 1
           && rbf.getParamLeaves()[1].priors[0].localIndices[0] == 0,
           "RBF variance leaf records prior");
    expect(rbf.getNumPriors() == 1 && rbf.getPrior(0) == &gammaPrior,
           "transArray/indexed priors still own SCG/HMC attachments");
  }

  {
    CMlpardKern mlpard(3);
    expect(mlpard.getParamLeaves().size() == 4, "MLPARD still 4 leaves");
    const CParamLeaf& scales = mlpard.getParamLeaves()[3];
    expect(scales.size == 3 && scales.shape.size() == 1 && scales.shape[0] == 3,
           "MLPARD inputScale is one leaf of size d");
    expect(scales.transforms.size() == 1
           && scales.transforms[0].transform != 0
           && scales.transforms[0].transform->getType() == "sigmoid"
           && scales.transforms[0].localIndices.size() == 3,
           "MLPARD inputScale one sigmoid across local indices");
    expect(scales.fixed.size() == 3 && scales.fixed[0] == 0 && scales.fixed[2] == 0,
           "MLPARD inputScale fix mask length d");
    expect(mlpard.getNumTransforms() == 6, "MLPARD transArray still per-index");

    CGammaDist scalePrior;
    mlpard.addPrior(&scalePrior, 3);
    mlpard.addPrior(&scalePrior, 5);
    expect(mlpard.getParamLeaves()[3].priors.size() == 1
           && mlpard.getParamLeaves()[3].priors[0].localIndices.size() == 2
           && mlpard.getParamLeaves()[3].priors[0].localIndices[0] == 0
           && mlpard.getParamLeaves()[3].priors[0].localIndices[1] == 2,
           "MLPARD inputScale merges same-type priors on local indices");
  }

  {
    CCmpndKern cmpnd(1);
    CRbfKern rbf(1);
    CWhiteKern white(1);
    cmpnd.addKern(&rbf);
    cmpnd.addKern(&white);
    unsigned int covered = 0;
    for(size_t i = 0; i < cmpnd.getParamLeaves().size(); i++)
      covered += cmpnd.getParamLeaves()[i].size;
    expect(covered == cmpnd.getNumParams()
           && cmpnd.getParamLeaves().size() == cmpnd.getNumParams(),
           "compound leaves still partition the flat block");
    CGammaDist whitePrior;
    cmpnd.addPriorAt(&whitePrior, 2);
    expect(cmpnd.getParamLeaves().back().priors.size() == 1
           && cmpnd.getParamLeaves().back().priors[0].prior == &whitePrior,
           "compound leaf records child prior at flat index");
  }

  // --- CIP-005F Phase B: Node nesting, path → leaf, flatten/unflatten ---
  {
    CRbfKern rbf(1);
    expect(rbf.getParamRoot().name == "rbf", "RBF tree root is rbf");
    expect(rbf.getParamRoot().children.empty() && rbf.getParamRoot().leafIndices.size() == 2,
           "RBF tree is a node of two leaves");
    unsigned int leafIndex = 0;
    unsigned int local = 99;
    rbf.resolveParamTreePath("lengthscale", leafIndex, local);
    expect(leafIndex == 0 && local == 0, "RBF lengthscale resolves to leaf 0 local 0");
    rbf.resolveParamTreePath("variance", leafIndex, local);
    expect(leafIndex == 1 && local == 0, "RBF variance resolves to leaf 1 local 0");

    CMatrix trans(1, rbf.getNumParams());
    rbf.getTransParams(trans);
    CMatrix flat;
    rbf.flattenParamTree(flat);
    expect(flat.getCols() == rbf.getNumParams() && flat.equals(trans, tol),
           "RBF flatten matches getTransParams when nothing is fixed");
    CMatrix bumped(trans);
    bumped.setVal(trans.getVal(0) + 0.25, 0);
    rbf.unflattenParamTree(bumped);
    CMatrix flat2;
    rbf.flattenParamTree(flat2);
    expect(flat2.equals(bumped, tol), "RBF unflatten round-trip");

    rbf.setParamFixed(1, true);
    rbf.flattenParamTree(flat);
    expect(flat.getCols() == 1, "RBF flatten drops a fixed coordinate");
    rbf.setParamFixed(1, false);
  }

  {
    CMlpardKern mlpard(3);
    expect(mlpard.getParamRoot().name == "mlp", "MLPARD tree root uses GPy component name");
    expect(mlpard.getParamRoot().leafIndices.size() == 4, "MLPARD tree has four leaves");
    unsigned int leafIndex = 0;
    unsigned int local = 99;
    mlpard.resolveParamTreePath("inputScale_1", leafIndex, local);
    expect(leafIndex == 3 && local == 1, "MLPARD inputScale_1 is vector leaf local 1");
  }

  {
    CCmpndKern cmpnd(1);
    CRbfKern rbf(1);
    CWhiteKern white(1);
    cmpnd.addKern(&rbf);
    cmpnd.addKern(&white);
    expect(cmpnd.getParamRoot().name == "cmpnd", "compound tree root is cmpnd");
    expect(cmpnd.getParamRoot().children.size() == 2, "compound has two child nodes");
    expect(cmpnd.getParamRoot().children[0].name == "rbf"
           && cmpnd.getParamRoot().children[1].name == "white",
           "compound children are rbf then white");
    expect(cmpnd.getParamRoot().children[0].leafIndices.size() == 2
           && cmpnd.getParamRoot().children[1].leafIndices.size() == 1,
           "compound child nodes hold the component leaves");
    unsigned int leafIndex = 0;
    unsigned int local = 99;
    cmpnd.resolveParamTreePath("rbf.variance", leafIndex, local);
    expect(leafIndex == 1 && local == 0, "compound rbf.variance is leaf 1");
    cmpnd.resolveParamTreePath("white.variance", leafIndex, local);
    expect(leafIndex == 2 && local == 0, "compound white.variance is leaf 2");

    CMatrix trans(1, cmpnd.getNumParams());
    cmpnd.getTransParams(trans);
    CMatrix flat;
    cmpnd.flattenParamTree(flat);
    expect(flat.equals(trans, tol), "compound flatten matches trans params");

    cmpnd.setParamTreeTie(2, 1);
    cmpnd.flattenParamTree(flat);
    expect(flat.getCols() == cmpnd.getNumParams() - 1,
           "compound flatten omits a tied follower (CIP-0050 reduction)");
    CMatrix opt(flat);
    cmpnd.unflattenParamTree(opt);
    expectNear(cmpnd.getTransParam(2), cmpnd.getTransParam(1), tol,
               "unflatten broadcasts the owner value to the follower");
  }

  if(failures)
  {
    cout << failures << " failure(s)." << endl;
    return 1;
  }
  cout << "All param path tests passed." << endl;
  return 0;
}
