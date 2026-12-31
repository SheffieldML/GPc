#include "CKern.h"
#ifdef _NDLMATIO
#include <matio.h>
#endif
using namespace std;

int testType(const string kernelType);
int testArdInitTwice(CKern* kern, unsigned int smallerDim);
int testKern(CKern* kern, CKern* kern2, const string fileName);

int main()
{
  int fail=0;
  try
  {
    // CIP-0064: cover CKern::addKern(unique_ptr) refuse path on a leaf kernel
    // (CComponentKern overrides; base stub was uncovered on the PR patch).
    {
      CMatrix Xleaf(2, 1);
      Xleaf.setVal(0.0, 0, 0);
      Xleaf.setVal(1.0, 1, 0);
      CRbfKern leaf(Xleaf);
      const unsigned int n = leaf.addKern(std::unique_ptr<CKern>(new CRbfKern(Xleaf)));
      if(n != 0)
      {
        cout << "FAILURE: leaf addKern(unique_ptr) should refuse (got " << n << ")" << endl;
        fail++;
      }
      else
        cout << "leaf addKern(unique_ptr) refuse path passed." << endl;
    }

    fail += testType("white");
    fail += testType("bias");

    fail += testType("rbf");
    fail += testType("ratquad");
    fail += testType("matern32");
    fail += testType("matern52");
    fail += testType("exp");

    fail += testType("lin");
    fail += testType("poly");
    fail += testType("mlp");

    fail += testType("rbfard");
    fail += testType("linard");
    fail += testType("polyard");
    fail += testType("mlpard");
    fail += testType("matern32ard");
    fail += testType("matern52ard");
    fail += testType("ratquadard");
    fail += testArdInitTwice(new CLinardKern(3), 2);
    fail += testArdInitTwice(new CRbfardKern(3), 2);
    fail += testArdInitTwice(new CMlpardKern(3), 2);
    fail += testArdInitTwice(new CReluardKern(3), 2);
    fail += testArdInitTwice(new CPolyardKern(3), 2);
    fail += testArdInitTwice(new CMatern32ardKern(3), 2);
    fail += testArdInitTwice(new CMatern52ardKern(3), 2);
    fail += testArdInitTwice(new CRatQuadardKern(3), 2);

    fail += testType("stdperiodic");
    fail += testType("cosine");
    fail += testType("sinc");
    fail += testType("expquadcosine");
    fail += testType("brownian");

    fail += testType("cmpnd");
    fail += testType("tensor");
    cout << "Number of failures: " << fail << "." << endl;
    return fail > 0 ? 1 : 0;
  }
  catch(ndlexceptions::FileFormatError err)
  {
    cerr << err.getMessage();
    exit(1);
  }
  catch(ndlexceptions::FileReadError err)
  {
    cerr << err.getMessage();
    exit(1);
  }
  catch(ndlexceptions::FileWriteError err)
  {
    cerr << err.getMessage();
    exit(1);
  }
  catch(ndlexceptions::FileError err)
  {
    cerr << err.getMessage();
    exit(1);
  }
  catch(ndlexceptions::Error err)
  {
    cerr << err.getMessage();
    exit(1);
  }
  catch(std::bad_alloc err)
  {
    cerr << "Out of memory.";
    exit(1);
  }
  catch(std::exception err)
  {
    cerr << "Unhandled exception.";
    exit(1);
  }
}

int testType(const string kernelType)
{
  string fileName = "matfiles" + ndlstrutil::dirSep() + kernelType + "KernTest.mat";

  CMatrix X;
  X.readMatlabFile(fileName, "X");

  CKern* kern;
  CKern* kern2;
 
  if(kernelType=="white")
  {
    kern = new CWhiteKern(X);
    kern2 = new CWhiteKern(X);
  }
  else if(kernelType=="bias")
  {
    kern = new CBiasKern(X);
    kern2 = new CBiasKern(X);
  }
  else if(kernelType=="rbf")
  {
    kern = new CRbfKern(X);
    kern2 = new CRbfKern(X);
  }
  else if(kernelType=="ratquad")
  {
    kern = new CRatQuadKern(X);
    kern2 = new CRatQuadKern(X);
  }
  else if(kernelType=="matern32")
  {
    kern = new CMatern32Kern(X);
    kern2 = new CMatern32Kern(X);
  }
  else if(kernelType=="matern52")
  {
    kern = new CMatern52Kern(X);
    kern2 = new CMatern52Kern(X);
  }
  else if(kernelType=="lin")
  {
    kern = new CLinKern(X);
    kern2 = new CLinKern(X);
  }
  else if(kernelType=="poly")
  {
    kern = new CPolyKern(X);
    kern2 = new CPolyKern(X);
  }
  else if(kernelType=="mlp")
  {
    kern = new CMlpKern(X);
    kern2 = new CMlpKern(X);
  }
  else if(kernelType=="rbfard")
  {
    kern = new CRbfardKern(X);
    kern2 = new CRbfardKern(X);
  }
  else if(kernelType=="linard")
  {
    kern = new CLinardKern(X);
    kern2 = new CLinardKern(X);
  }
  else if(kernelType=="polyard")
  {
    kern = new CPolyardKern(X);
    kern2 = new CPolyardKern(X);
  }
  else if(kernelType=="mlpard")
  {
    kern = new CMlpardKern(X);
    kern2 = new CMlpardKern(X);
  }
  else if(kernelType=="matern32ard")
  {
    kern = new CMatern32ardKern(X);
    kern2 = new CMatern32ardKern(X);
  }
  else if(kernelType=="matern52ard")
  {
    kern = new CMatern52ardKern(X);
    kern2 = new CMatern52ardKern(X);
  }
  else if(kernelType=="ratquadard")
  {
    kern = new CRatQuadardKern(X);
    kern2 = new CRatQuadardKern(X);
  }
  else if(kernelType=="exp")
  {
    kern = new CExpKern(X);
    kern2 = new CExpKern(X);
  }
  else if(kernelType=="stdperiodic")
  {
    kern = new CStdPeriodicKern(X);
    kern2 = new CStdPeriodicKern(X);
  }
  else if(kernelType=="cosine")
  {
    kern = new CCosineKern(X);
    kern2 = new CCosineKern(X);
  }
  else if(kernelType=="sinc")
  {
    kern = new CSincKern(X);
    kern2 = new CSincKern(X);
  }
  else if(kernelType=="expquadcosine")
  {
    kern = new CExpQuadCosineKern(X);
    kern2 = new CExpQuadCosineKern(X);
  }
  else if(kernelType=="brownian")
  {
    kern = new CBrownianKern(X);
    kern2 = new CBrownianKern(X);
  }
  else if(kernelType=="cmpnd")
  {
    kern = new CCmpndKern(X);
    kern2 = new CCmpndKern(X);
    // Duplicate component layout on kern2 for matio (no MATLAB object I/O).
    // CIP-0064: take-ownership overload — addKern(const CKern*) clones and would
    // orphan a `new` temporary (pre-existing leak class from CIP-000A).
    kern->addKern(std::unique_ptr<CKern>(new CRbfardKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CRbfardKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CMlpardKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CMlpardKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CLinardKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CLinardKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CPolyardKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CPolyardKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CMlpKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CRatQuadKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CRatQuadKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CLinKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CLinKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CPolyKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CPolyKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CBiasKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CBiasKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CWhiteKern(X)));
  }
  else if(kernelType=="tensor")
  {
    kern = new CTensorKern(X);
    kern2 = new CTensorKern(X);
    kern->addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CRbfKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CLinKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CLinKern(X)));
    kern->addKern(std::unique_ptr<CKern>(new CPolyKern(X)));
    kern2->addKern(std::unique_ptr<CKern>(new CPolyKern(X)));
  }
  else
  {
    throw ndlexceptions::Error("Unrecognised kernel type requested.");
  }
  int fail = testKern(kern, kern2, fileName);
  delete kern;
  delete kern2;
  return fail;
}
// The fixtures hold GPmat's rational quadratic, whose lengthscale is GPy's over
// sqrt(alpha) (CIP-0070). In the log coordinates of the fixtures the map is linear.
bool isRatQuadPower(const CKern& kern, unsigned int i)
{
  const string name = kern.getParamName(i);
  return name=="alpha" || name=="RatQuad.power";
}
void ratQuadParamsFromGpmat(CMatrix& transParams, const CKern& kern)
{
  for(unsigned int i=0; i<kern.getNumParams(); i++)
    if(isRatQuadPower(kern, i))
      transParams.addVal(0.5*transParams.getVal(0, i), 0, i+1);
}
void ratQuadGradToGpmat(CMatrix& g, const CKern& kern)
{
  for(unsigned int i=0; i<kern.getNumParams(); i++)
    if(isRatQuadPower(kern, i))
      g.addVal(0.5*g.getVal(0, i+1), 0, i);
}
int testKern(CKern* kern, CKern* kern2, const string fileName)
{
  
  int fail = 0;
  CMatrix params;
  params.readMatlabFile(fileName, "params");
  ratQuadParamsFromGpmat(params, *kern);
  CMatrix X;
  X.readMatlabFile(fileName, "X");
  CMatrix X2;
  X2.readMatlabFile(fileName, "X2");
  kern->setTransParams(params);
#ifdef _NDLMATLAB
  kern2->readMatlabFile(fileName, "kern2");
  if(kern2->equals(*kern))
    cout << kern->getName() << " Initial Kernel matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " Initial Kernel." << endl;
    cout << "Matlab kernel" << endl << *kern2 << endl << "C++ Kernel " << endl << *kern << endl;
    fail++;
  }
#else
  // Without MATLAB object I/O, mirror parameters on kern2; numeric checks below
  // still compare against MATLAB-generated arrays in the .mat fixtures.
  kern2->setTransParams(params);
  if(kern2->equals(*kern))
    cout << kern->getName() << " Initial Kernel parameter mirror matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " Initial Kernel parameter mirror." << endl;
    fail++;
  }
#endif
  CMatrix K1(X.getRows(), X.getRows());
  kern->compute(K1, X);
  CMatrix K2;
  K2.readMatlabFile(fileName, "K2");
  if(K1.equals(K2))
    cout << kern->getName() << " full compute matches." << endl;
  else
  { 
    cout << "FAILURE: " << kern->getName() << " full compute." << endl;
    double diff=K1.maxAbsDiff(K2);
    cout << "Maximum absolute difference: " << diff << endl;    
    fail++;
  }
  CMatrix K3(X.getRows(), X2.getRows());
  kern->compute(K3, X, X2);
  CMatrix K4;
  K4.readMatlabFile(fileName, "K4");
  if(K3.equals(K4))
    cout << kern->getName() << " double compute matches." << endl;
  else
  { 
    cout << "FAILURE: " << kern->getName() << " double compute." << endl;
    double diff=K3.maxAbsDiff(K4);
    cout << "Maximum absolute difference: " << diff << endl;    
    fail++;
  }
  CMatrix k1(X.getRows(), 1);
  kern->diagCompute(k1, X);
  CMatrix k2;
  k2.readMatlabFile(fileName, "k2");
  if(k1.equals(k2))
    cout << kern->getName() << " diag compute matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " diag compute." << endl;
    double diff=k1.maxAbsDiff(k2);
    cout << "Maximum absolute difference: " << diff << endl;    
    fail++;
  }
  // Product/compound gradients accumulate more roundoff than MATCHTOL (1e-10).
  const double gradTol = 1e-8;
  CMatrix covGrad;
  covGrad.readMatlabFile(fileName, "covGrad");
  covGrad.setSymmetric(true);
  CMatrix g1(1, kern->getNumParams());
  kern->getGradTransParams(g1, X, covGrad);
  ratQuadGradToGpmat(g1, *kern);
  CMatrix g2;
  g2.readMatlabFile(fileName, "g2");
  if(g1.equals(g2, gradTol))
    cout << kern->getName() << " parameter gradient matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " parameter gradient." << endl;
    double diff=g1.maxAbsDiff(g2);
    cout << "Matlab gradient: " << endl;
    cout << g2 << endl;
    cout << "C++ gradient: " << endl;
    cout << g1 << endl;
    cout << "Maximum absolute difference: " << diff << endl;    
    fail++;
  }
  
  CMatrix covGrad2;
  covGrad2.readMatlabFile(fileName, "covGrad2");
  covGrad.setSymmetric(true);
  CMatrix g3(1, kern->getNumParams());
  kern->getGradTransParams(g3, X, X2, covGrad2);
  ratQuadGradToGpmat(g3, *kern);
  CMatrix g4;
  g4.readMatlabFile(fileName, "g4");
  if(g3.equals(g4, gradTol))
    cout << kern->getName() << " parameter X, X2 gradient matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " parameter X, X2 gradient." << endl;
    double diff=g3.maxAbsDiff(g4);
    cout << "Matlab gradient: " << endl;
    cout << g4 << endl;
    cout << "C++ gradient: " << endl;
    cout << g3 << endl;
    cout << "Maximum absolute difference: " << diff << endl;    
    fail++;
  }
  
  /* Gradient with respect to X (G2 is a cell array of matrices in the fixture) */
#if defined(_NDLMATLAB) || defined(_NDLMATIO)
  vector<CMatrix*> G2;
#ifdef _NDLMATLAB
  MATFile* matFile=matOpen(fileName.c_str(), "r");
  if(matFile==NULL)
    throw ndlexceptions::FileReadError(fileName);
  mxArray* matlabArray = matGetVariable(matFile, "G2");
  if(matlabArray==NULL)
    throw ndlexceptions::MatlabInterfaceReadError("G2");
  if(!mxIsCell(matlabArray))
    throw ndlexceptions::MatlabInterfaceReadError("G2");
  int elems = mxGetNumberOfElements(matlabArray);
  for(int i=0; i<elems; i++)
  {
    mxArray* matlabMatrix = mxGetCell(matlabArray, i);
    G2.push_back(new CMatrix(1, 1));
    G2[i]->fromMxArray(matlabMatrix);
  }
  matClose(matFile);
#else
  mat_t* matFile = Mat_Open(fileName.c_str(), MAT_ACC_RDONLY);
  if(matFile==NULL)
    throw ndlexceptions::FileReadError(fileName);
  matvar_t* cellVar = Mat_VarRead(matFile, "G2");
  if(cellVar==NULL || cellVar->class_type != MAT_C_CELL)
  {
    if(cellVar) Mat_VarFree(cellVar);
    Mat_Close(matFile);
    throw ndlexceptions::MatlabInterfaceReadError("G2");
  }
  size_t elems = cellVar->dims[0] * cellVar->dims[1];
  for(size_t i=0; i<elems; i++)
  {
    matvar_t* el = Mat_VarGetCell(cellVar, (int)i);
    if(el==NULL || el->rank!=2 || el->class_type!=MAT_C_DOUBLE)
      throw ndlexceptions::MatlabInterfaceReadError("G2");
    CMatrix* m = new CMatrix((unsigned int)el->dims[0], (unsigned int)el->dims[1]);
    dcopy_((int)(el->dims[0]*el->dims[1]), (double*)el->data, 1, m->getVals(), 1);
    G2.push_back(m);
  }
  Mat_VarFree(cellVar);
  Mat_Close(matFile);
#endif
  vector<CMatrix*> gX;
  for(int i=0; i<(int)X.getRows(); i++)
    gX.push_back(new CMatrix(X2.getRows(), X2.getCols()));
  kern->getGradX(gX, X, X2);
  double maxDiff=0.0;
  for(int i=0; i<(int)gX.size(); i++)
  {
    double diff=gX[i]->maxAbsDiff(*G2[i]);
    if(diff>maxDiff)
      maxDiff=diff;
  }
  if(maxDiff<ndlutil::MATCHTOL)
    cout << kern->getName() << " X gradient matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " gradient with respect to X does not match." << endl;
    cout << "Maximum absolute difference: " << maxDiff << endl;
    fail++;
  }
  for(size_t i=0; i<G2.size(); i++) delete G2[i];
  for(size_t i=0; i<gX.size(); i++) delete gX[i];
#else
  cout << kern->getName() << " X gradient skipped (needs MATLAB or matio cell support)." << endl;
#endif
  
  /* Gradient with respect to diagonal X */
  CMatrix GD2(X.getRows(), X.getCols());
  GD2.readMatlabFile(fileName, "GD2");
  CMatrix gDX(X.getRows(), X.getCols());
  kern->getDiagGradX(gDX, X);
  if(GD2.equals(gDX))
    cout << kern->getName() << " diagonal X gradient matches." << endl;
  else
  {
    cout << "FAILURE: " << kern->getName() << " gradient of diagonal with respect to X does not match." << endl;
    cout << "Maximum absolute difference: " << GD2.maxAbsDiff(gDX) << endl;
    fail++;
  }
  
  
  
  // Read and write tests
#ifdef _NDLMATLAB
  // Matlab object read/write
  kern->writeMatlabFile("crap.mat", "writtenKern");
  kern2->readMatlabFile("crap.mat", "writtenKern");
  if(kern->equals(*kern2))
    cout << "MATLAB written " << kern->getName() << " matches read in kernel. Read and write to MATLAB passes." << endl;
  else
  {
    cout << "FAILURE: MATLAB read in " << kern->getName() << " does not match written out kernel." << endl;
    cout << "Matlab written:" << endl;
    kern->display(cout); cout << endl;
    cout << "Read back in:" << endl;
    kern2->display(cout); cout << endl;
    fail++;
  }
#endif

  // Stream round-trip via factory: writeParams emits baseType/type; fromFile
  // does not consume them, but readKernFromStream does (and handles cmpnd/tensor).
  kern->toFile("crap_kern");
  {
    ifstream in("crap_kern");
    if(!in.is_open())
      throw ndlexceptions::FileReadError("crap_kern");
    CKern* loaded = readKernFromStream(in);
    if(kern->equals(*loaded))
      cout << "Text written " << kern->getName() << " matches read in kernel. Read and write to stream passes." << endl;
    else
    {
      cout << "FAILURE: Text read in " << kern->getName() << " does not match written kernel." << endl;
      cout << "Text written:" << endl;
      kern->display(cout); cout << endl;
      cout << "Read back in:" << endl;
      loaded->display(cout); cout << endl;
      fail++;
    }
    delete loaded;
  }


  return fail;


}

// Each parameter has at most one transform, and the values survive a round trip.
static bool transformsAreSound(CKern& kern)
{
  std::vector<unsigned int> count(kern.getNumParams(), 0);
  for(unsigned int t=0; t<kern.getNumTransforms(); t++)
  {
    if(kern.getTransformIndex(t)>=kern.getNumParams())
      return false;
    if(++count[kern.getTransformIndex(t)]>1)
      return false;
  }
  CMatrix before(1, kern.getNumParams());
  CMatrix trans(1, kern.getNumParams());
  CMatrix after(1, kern.getNumParams());
  kern.getParams(before);
  kern.getTransParams(trans);
  for(unsigned int i=0; i<kern.getNumParams(); i++)
    if(!std::isfinite(trans.getVal(i)))
      return false;
  kern.setTransParams(trans);
  kern.getParams(after);
  return before.maxAbsDiff(after)<1e-12;
}

// setInitParam() and setInputDim() can be called again on an ARD kernel. Takes
// ownership of kern.
int testArdInitTwice(CKern* kernIn, unsigned int smallerDim)
{
  int fail = 0;
  std::unique_ptr<CKern> kern(kernIn);
  const string type = kern->getType();
  const unsigned int dim = kern->getInputDim();
  const unsigned int numTransforms = kern->getNumTransforms();

  kern->setInitParam();
  if(kern->getNumTransforms()!=numTransforms || !transformsAreSound(*kern))
  {
    cout << "FAILURE: " << type << " after a second setInitParam()." << endl;
    fail++;
  }
  kern->setInputDim(smallerDim);
  if(kern->getNumTransforms()!=numTransforms-(dim-smallerDim) || !transformsAreSound(*kern))
  {
    cout << "FAILURE: " << type << " after reducing the input dimension." << endl;
    fail++;
  }
  kern->setInputDim(dim);
  if(kern->getNumTransforms()!=numTransforms || !transformsAreSound(*kern))
  {
    cout << "FAILURE: " << type << " after restoring the input dimension." << endl;
    fail++;
  }

  // A compound shares its components' transforms.
  CKern* part = kern.get();
  CCmpndKern cmpnd(dim);
  cmpnd.addKern(std::move(kern));
  part->setInitParam();
  if(cmpnd.getNumTransforms()!=numTransforms || !transformsAreSound(cmpnd))
  {
    cout << "FAILURE: " << type << " set again inside a compound." << endl;
    fail++;
  }
  if(fail==0)
    cout << type << " repeated initialisation passed." << endl;
  return fail;
}
