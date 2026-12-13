/* CIP-0014 Phase A: GPy-like parameter path façade tests (no matio). */
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "CKern.h"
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
      unsigned int len = 1;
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

  if(failures)
  {
    cout << failures << " failure(s)." << endl;
    return 1;
  }
  cout << "All param path tests passed." << endl;
  return 0;
}
