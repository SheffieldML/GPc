#include "svgp.h"
#include "CKern.h"
#include "ndlstrutil.h"
#include "ndlutil.h"
#include <cstdlib>
#include <memory>
#include <sstream>

using namespace std;

int main(int argc, char* argv[])
{
  CClsvgp command(argc, argv);
  command.setFlags(true);
  command.setVerbosity(2);
  command.setMode("svgp");
  try
  {
    while(command.isFlags())
    {
      string argument = command.getCurrentArgument();
      if(argv[command.getCurrentArgumentNo()][0] == '-')
      {
        if(command.isCurrentArg("-?", "--?") || command.isCurrentArg("-h", "--help"))
        {
          command.helpInfo();
          command.exitNormal();
        }
        else if(command.isCurrentArg("-v", "--verbosity"))
        {
          command.incrementArgument();
          command.setVerbosity(command.getIntFromCurrentArgument());
        }
        else if(command.isCurrentArg("-s", "--seed"))
        {
          command.incrementArgument();
          command.setSeed(command.getIntFromCurrentArgument());
        }
        else
          command.unrecognisedFlag();
      }
      else if(argument == "learn")
        command.learn();
      else if(argument == "display")
        command.display();
      else
        command.exitError("Invalid svgp command provided.");
      command.incrementArgument();
    }
    command.exitError("No svgp command provided.");
  }
  catch(ndlexceptions::FileFormatError err)
  {
    command.exitError(err.getMessage());
  }
  catch(ndlexceptions::FileReadError err)
  {
    command.exitError(err.getMessage());
  }
  catch(ndlexceptions::FileWriteError err)
  {
    command.exitError(err.getMessage());
  }
  catch(ndlexceptions::FileError err)
  {
    command.exitError(err.getMessage());
  }
  catch(ndlexceptions::Error err)
  {
    command.exitError(err.getMessage());
  }
  catch(std::bad_alloc)
  {
    command.exitError("Out of memory.");
  }
  catch(std::exception)
  {
    command.exitError("Unhandled exception.");
  }
}

CClsvgp::CClsvgp(int arc, char** arv) : CClctrl(arc, arv)
{
}

namespace {

void centreColumns(CMatrix& Y)
{
  CMatrix mean = meanCol(Y);
  for(unsigned int i = 0; i < Y.getRows(); i++)
    for(unsigned int j = 0; j < Y.getCols(); j++)
      Y.setVal(Y.getVal(i, j) - mean.getVal(j), i, j);
}

CKern* makeKern(const string& type, unsigned int din)
{
  unique_ptr<CCmpndKern> cmpnd(new CCmpndKern(din));
  unique_ptr<CKern> leaf;
  if(type == "rbf")
    leaf.reset(new CRbfKern(din));
  else if(type == "rbfard")
    leaf.reset(new CRbfardKern(din));
  else if(type == "matern32")
    leaf.reset(new CMatern32Kern(din));
  else if(type == "mlp")
    leaf.reset(new CMlpKern(din));
  else
    throw ndlexceptions::Error("Unknown kernel type '" + type + "' (want rbf|rbfard|matern32|mlp)");
  // The constructor has called setInitParam(). A second call would give the
  // ARD scales a second transform, which stays when the kernel is moved.
  cmpnd->addKern(move(leaf));
  unique_ptr<CKern> bias(new CBiasKern(din));
  cmpnd->addKern(move(bias));
  return cmpnd.release();
}

void initInducingFromData(CMatrix& Z, const CMatrix& X, unsigned long seed)
{
  const unsigned int N = X.getRows();
  const unsigned int M = Z.getRows();
  const unsigned int q = X.getCols();
  ndlutil::init_genrand(seed);
  for(unsigned int m = 0; m < M; m++)
  {
    const unsigned int i = static_cast<unsigned int>(ndlutil::rand() * static_cast<double>(N));
    const unsigned int idx = (i >= N) ? (N - 1) : i;
    for(unsigned int d = 0; d < q; d++)
      Z.setVal(X.getVal(idx, d), m, d);
  }
}

}  // namespace

void CClsvgp::learn()
{
  incrementArgument();
  setMode("learn");

  int numInducing = 10;
  int iters = 100;
  int batchSize = -1;
  double natGradGamma = 0.5;
  double natGradFinal = 0.0;  // 0: constant step
  string start = "none";
  int subsetSize = 1000;
  bool fixInducing = false;
  double inducingTol = 0.0;  // 0: random rows of X
  double jitterStart = 1e-6;
  string natGradLinalg = "gram";
  double adamLr = 1e-2;
  double beta = 100.0;
  string kernelType = "rbf";
  string inducingType = "points";
  bool centreData = true;
  string modelFileName = "svgp_model";

  while(isFlags())
  {
    if(isCurrentArgumentFlag())
    {
      if(isCurrentArg("-?", "--?") || isCurrentArg("-h", "--help"))
      {
        helpInfo();
        exitNormal();
      }
      else if(isCurrentArg("-a", "--active-set-size") || isCurrentArg("-M", "--num-inducing"))
      {
        incrementArgument();
        numInducing = getIntFromCurrentArgument();
      }
      else if(isCurrentArg("--batch", "--batch"))
      {
        incrementArgument();
        batchSize = getIntFromCurrentArgument();
      }
      else if(isCurrentArg("--natgrad-gamma", "--natgrad-gamma"))
      {
        incrementArgument();
        natGradGamma = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--natgrad-final", "--natgrad-final"))
      {
        incrementArgument();
        natGradFinal = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--start", "--start"))
      {
        incrementArgument();
        start = getCurrentArgument();
      }
      else if(isCurrentArg("--subset-size", "--subset-size"))
      {
        incrementArgument();
        subsetSize = getIntFromCurrentArgument();
      }
      else if(isCurrentArg("--inducing-tol", "--inducing-tol"))
      {
        incrementArgument();
        inducingTol = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--fix-inducing", "--fix-inducing"))
      {
        incrementArgument();
        fixInducing = getBoolFromCurrentArgument();
      }
      else if(isCurrentArg("--jitter-start", "--jitter-start"))
      {
        incrementArgument();
        jitterStart = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--natgrad-linalg", "--natgrad-linalg"))
      {
        incrementArgument();
        natGradLinalg = getCurrentArgument();
      }
      else if(isCurrentArg("--adam-lr", "--adam-lr"))
      {
        incrementArgument();
        adamLr = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--beta", "--beta"))
      {
        incrementArgument();
        beta = getDoubleFromCurrentArgument();
      }
      else if(isCurrentArg("--inducing", "--inducing"))
      {
        incrementArgument();
        inducingType = getCurrentArgument();
      }
      else if(isCurrentArg("-k", "--kernel"))
      {
        incrementArgument();
        kernelType = getCurrentArgument();
      }
      else if(isCurrentArg("-C", "--Centre-data"))
      {
        incrementArgument();
        centreData = getBoolFromCurrentArgument();
      }
      else if(isCurrentArg("-#", "--#iterations"))
      {
        incrementArgument();
        iters = getIntFromCurrentArgument();
      }
      else
        unrecognisedFlag();
      incrementArgument();
    }
    else
      setFlags(false);
  }

  if(getCurrentArgumentNo() >= argc)
    exitError("There are not enough input parameters.");
  string trainDataFileName = getCurrentArgument();
  if((getCurrentArgumentNo() + 1) < argc)
    modelFileName = argv[getCurrentArgumentNo() + 1];

  if(numInducing < 1)
    exitError("-a / -M must be positive.");
  if(iters < 1)
    exitError("-# must be positive.");
  if(!(beta > 0.0))
    exitError("--beta must be positive.");
  if(natGradGamma < 0.0 || natGradGamma > 1.0)
    exitError("--natgrad-gamma must be in [0,1].");
  if(natGradLinalg != "gram" && natGradLinalg != "lq")
    exitError("Unknown --natgrad-linalg mode (use gram or lq): " + natGradLinalg);
  if(natGradFinal != 0.0 && !(natGradFinal > 0.0 && natGradFinal <= natGradGamma))
    exitError("--natgrad-final must be positive and at most --natgrad-gamma.");
  if(start != "none" && start != "variogram" && start != "subset")
    exitError("Unknown --start (use none, variogram or subset): " + start);
  if(start == "subset" && subsetSize < 2)
    exitError("--subset-size must be at least 2.");
  if(!(inducingTol >= 0.0 && inducingTol < 1.0))
    exitError("--inducing-tol must be in [0,1).");
  if(inducingTol > 0.0 && inducingType != "points")
    exitError("--inducing-tol needs --inducing points.");
  if(!(jitterStart >= 1e-14 && jitterStart <= 1e-2))
    exitError("--jitter-start must be between 1e-14 and 1e-2.");
  if(!(adamLr > 0.0))
    exitError("--adam-lr must be positive.");

  CMatrix X, Y;
  readData(X, Y, trainDataFileName);
  if(centreData)
    centreColumns(Y);
  if(static_cast<unsigned int>(numInducing) > X.getRows())
    exitError("Number of inducing points exceeds N.");

  unique_ptr<CKern> kern(makeKern(kernelType, X.getCols()));
  if(start != "none")
  {
    const double noise = startSvgpKern(*kern, X, Y, start == "subset" ? subsetSize : 0, getSeed());
    beta = 1.0 / noise;
    if(getVerbosity() > 0)
      cout << "Starting lengthscale " << kernLengthscale(*kern) << ", noise variance "
           << noise << "." << endl;
  }

  CMatrix Z(static_cast<unsigned int>(numInducing), X.getCols());
  double chosenAt = 0.0;  // lengthscale used to choose Z
  if(inducingTol > 0.0)
  {
    const vector<unsigned int> rows = selectInducing(*kern, X, numInducing, inducingTol, getSeed());
    Z.resize(rows.size(), X.getCols());
    for(unsigned int m = 0; m < rows.size(); m++)
      Z.copyRowRow(m, X, rows[m]);
    chosenAt = kernLengthscale(*kern);
    if(getVerbosity() > 0)
      cout << "Chose " << rows.size() << " inducing points." << endl;
  }
  else
    initInducingFromData(Z, X, getSeed());

  CSvgp model(kern.get(), &X, &Y, Z, beta, getVerbosity());
  model.setOwnKern(false);
  if(inducingType != "points")
    model.setInducingType(inducingType);
  model.setNatGradGamma(natGradGamma);
  if(natGradFinal > 0.0)
    model.setNatGradDecay(natGradFinal, static_cast<unsigned int>(iters));
  model.setInducingFixed(fixInducing);
  if(jitterStart != 1e-6)
    model.setJitterStart(jitterStart);
  model.setNatGradLinalgMode(natGradLinalg == "lq" ? CSvgp::NatGradLQ : CSvgp::NatGradGram);

  CAdam adam(adamLr);
  adam.setSeed(static_cast<uint64_t>(getSeed()));
  if(batchSize > 0)
  {
    if(static_cast<unsigned int>(batchSize) > X.getRows())
      exitError("--batch must be in 1..N.");
    adam.setBatchSize(static_cast<unsigned int>(batchSize));
  }
  adam.setMaxIters(static_cast<unsigned int>(iters));
  adam.maximise(model);
  if(chosenAt > 0.0 && kernLengthscale(*kern) < 0.5 * chosenAt)
    cout << "Warning: the lengthscale fell from " << chosenAt << " to " << kernLengthscale(*kern)
         << " after the inducing points were chosen. There may be too few; train again from a"
         << " shorter starting lengthscale." << endl;

  if(getVerbosity() > 0)
  {
    cout << "Learned SVGP ELBO=" << model.elbo() << endl;
    model.display(cout);
  }

  // Write while X/Y/kern are still live; the stream embeds copies of data + kernel.
  model.toFile(modelFileName, "Learned by ./svgp from " + trainDataFileName);
  exitNormal();
}

void CClsvgp::display()
{
  incrementArgument();
  setMode("display");
  while(isFlags())
  {
    if(isCurrentArgumentFlag())
    {
      if(isCurrentArg("-?", "--?") || isCurrentArg("-h", "--help"))
      {
        helpInfo();
        exitNormal();
      }
      else
        unrecognisedFlag();
      incrementArgument();
    }
    else
      setFlags(false);
  }
  if(getCurrentArgumentNo() >= argc)
    exitError("There are not enough input parameters.");
  string modelFileName = getCurrentArgument();

  CMatrix Xtmp(1, 1), Ytmp(1, 1), Ztmp(1, 1);
  Xtmp.zeros();
  Ytmp.zeros();
  Ztmp.zeros();
  CRbfKern ktmp(1);
  ktmp.setInitParam();
  CSvgp model(&ktmp, &Xtmp, &Ytmp, Ztmp, 1.0, getVerbosity());
  model.fromFile(modelFileName);
  model.display(cout);
  exitNormal();
}

void CClsvgp::helpHeader()
{
  helpInfo();
}

void CClsvgp::helpInfo()
{
  string fname = "svgp";
  cout << endl;
  cout << fname << ": Stochastic variational GP (CIP-002A Phase 5)." << endl;
  cout << "Usage: " << fname
       << " [global] learn [options] datafile [model]" << endl;
  cout << "       " << fname << " display model" << endl;
  cout << endl;
  cout << "Global: -v/--verbosity, -s/--seed, -h/--help" << endl;
  cout << "Learn:" << endl;
  helpArgument("-a/-M int", "Number of inducing points (default 10).");
  helpArgument("--batch int", "Adam minibatch size (default N = full batch).");
  helpArgument("--natgrad-gamma float", "CVI natural-gradient step in [0,1] after each Adam step (default 0.5).");
  helpArgument("--natgrad-final float", "Decay the natural-gradient step geometrically to this by the last iteration (default: constant step).");
  helpArgument("--start none|variogram|subset", "Starting kernel parameters and noise, estimated from the data (default none). variogram is fast; subset refines it with an exact GP on random rows. Replaces --beta.");
  helpArgument("--subset-size int", "Rows used by --start subset (default 1000).");
  helpArgument("--inducing-tol float", "Choose up to -M inducing points from the data by pivoted Cholesky, stopping at this relative tolerance, e.g. 1e-6 (default: -M random rows).");
  helpArgument("--fix-inducing bool", "Hold the inducing points fixed instead of learning them (default false).");
  helpArgument("--jitter-start float", "First relative jitter added to K_uu if it does not factorise (default 1e-6).");
  helpArgument("--natgrad-linalg gram|lq", "Factorisation for the natural-gradient step (default gram). lq is more accurate at very low noise.");
  helpArgument("--adam-lr float", "Adam learning rate (default 1e-2).");
  helpArgument("--beta float", "Gaussian likelihood precision (default 100).");
  helpArgument("--inducing points|whitenoise|weightspace|greens", "Inducing family (default points).");
  helpArgument("-k rbf|rbfard|matern32|mlp", "Kernel type (default rbf; bias is added).");
  helpArgument("-C bool", "Centre targets column-wise (default true).");
  helpArgument("-# int", "Adam iterations (default 100).");
  cout << endl;
  cout << "Gaussian likelihood only on the CLI; non-Gaussian via C++/Python." << endl;
  cout << "Tutorial: docs/tutorials/svgp.md" << endl;
}
