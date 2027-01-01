#include "wrap_gp.h"

#include <cctype>
#include <cmath>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "CEss.h"
#include "CHmc.h"
#include "CWhitenedJointTarget.h"
#include "CInlaHyperparameters.h"
#include "ndlstrutil.h"
#include "CMean.h"
#include "CSde.h"
#include "CStateSpace.h"
#include "matrix_numpy.h"
#include "param_tree.h"
#include "ndlexceptions.h"

namespace {

bool isEqKernelName(const std::string& kernel)
{
  return kernel == "eq" || kernel == "ExpQuad" || kernel == "expquad";
}

bool isRbfKernelName(const std::string& kernel)
{
  return kernel == "rbf" || kernel == "RBF";
}

bool isMlpKernelName(const std::string& kernel)
{
  return kernel == "mlp" || kernel == "MLP";
}

bool isReluKernelName(const std::string& kernel)
{
  return kernel == "relu" || kernel == "ReLU" || kernel == "RELU";
}

bool isArccosKernelName(const std::string& kernel)
{
  return kernel == "arccos" || kernel == "arccosine" || kernel == "ArcCosine"
      || kernel == "ARCCOS";
}

bool isWhiteKernelName(const std::string& kernel)
{
  return kernel == "white" || kernel == "White" || kernel == "WHITE";
}

// Shared tokens with GPy / CIP-0016: lq | stable | legacy (+ read aliases).
std::string lowerAscii(std::string s)
{
  for(char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

int parseSparseLinalgMode(const std::string& mode)
{
  const std::string t = lowerAscii(mode);
  if(t == "lq")
    return CGp::SparseLinalgLQ;
  if(t == "stable" || t == "stablefactor" || t == "chol")
    return CGp::SparseLinalgStableFactor;
  if(t == "legacy" || t == "gram")
    return CGp::SparseLinalgLegacy;
  throw ndlexceptions::Error(
      "sparse_linalg='" + mode
      + "' is not supported. Use 'stable' (default), 'lq', or 'legacy'.");
}

std::string sparseLinalgModeName(int mode)
{
  if(mode == CGp::SparseLinalgLQ)
    return "lq";
  if(mode == CGp::SparseLinalgStableFactor)
    return "stable";
  if(mode == CGp::SparseLinalgLegacy)
    return "legacy";
  throw ndlexceptions::Error("Unknown sparseLinalgMode");
}

bool isBiasKernelName(const std::string& kernel)
{
  return kernel == "bias" || kernel == "Bias" || kernel == "BIAS";
}

bool nameEq(const std::string& a, const std::string& b)
{
  if(a.size() != b.size())
    return false;
  for(size_t i = 0; i < a.size(); ++i)
  {
    const char ca = static_cast<char>(std::tolower(static_cast<unsigned char>(a[i])));
    const char cb = static_cast<char>(std::tolower(static_cast<unsigned char>(b[i])));
    if(ca != cb)
      return false;
  }
  return true;
}

bool isType(const std::string& type, std::initializer_list<const char*> names)
{
  for(const char* n : names)
  {
    if(nameEq(type, n))
      return true;
  }
  return false;
}

bool dictGetBool(const py::dict& d, const char* key, bool fallback)
{
  if(!d.contains(key))
    return fallback;
  return py::cast<bool>(d[key]);
}

enum class SignalKind
{
  Rbf,
  Eq,
  Mlp,
  ArcCos,
  Relu
};

SignalKind parseSignalKind(const std::string& kernel)
{
  if(isEqKernelName(kernel))
    return SignalKind::Eq;
  if(isRbfKernelName(kernel))
    return SignalKind::Rbf;
  if(isMlpKernelName(kernel))
    return SignalKind::Mlp;
  if(isArccosKernelName(kernel))
    return SignalKind::ArcCos;
  if(isReluKernelName(kernel))
    return SignalKind::Relu;
  throw ndlexceptions::Error(
      "Unknown kernel '" + kernel
      + "'. Use 'rbf', 'eq' / 'ExpQuad', 'mlp', 'relu', or 'arccos' / 'arccosine'.");
}

std::string signalKindLabel(SignalKind kind)
{
  switch(kind)
  {
  case SignalKind::Eq:
    return "eq";
  case SignalKind::Mlp:
    return "mlp";
  case SignalKind::ArcCos:
    return "arccos";
  case SignalKind::Relu:
    return "relu";
  case SignalKind::Rbf:
  default:
    return "rbf";
  }
}

void addOptionalWhite(CCmpndKern& kern, const CMatrix& X)
{
  CWhiteKern white(X);
  kern.addKern(&white);
}

// CIP-0027 Phase B: string-kernel default is signal only (no auto Bias/White).
// Observation noise is likelihood.variance (alias Gaussian_noise.variance) for
// FTC and sparse; sparse algebra still stores β = 1/σ² internally (advanced path).
// MLP defaults match GPy.kern.MLP: variance=1, weight_variance=1, bias_variance=1
// (no data-dependent scaling — callers / notebooks set scale for large |X|).
void addFtcStyleCompound(CCmpndKern& kern,
                         const CMatrix& X,
                         SignalKind kind,
                         unsigned int arccosOrder)
{
  switch(kind)
  {
  case SignalKind::Eq:
  {
    CEqKern eq(X);
    kern.addKern(&eq);
    kern.setByPath("ExpQuad.lengthscale", 1.0);
    kern.setByPath("ExpQuad.variance", 1.0);
    break;
  }
  case SignalKind::Mlp:
  {
    CMlpKern mlp(X);
    kern.addKern(&mlp);
    kern.setByPath("mlp.weightVariance", 1.0);
    kern.setByPath("mlp.biasVariance", 1.0);
    kern.setByPath("mlp.variance", 1.0);
    break;
  }
  case SignalKind::Relu:
  {
    CReluKern relu(X);
    kern.addKern(&relu);
    kern.setByPath("relu.weightVariance", 1.0);
    kern.setByPath("relu.biasVariance", 1.0);
    kern.setByPath("relu.variance", 1.0);
    break;
  }
  case SignalKind::ArcCos:
  {
    CArcCosineKern ac(X);
    ac.setOrder(arccosOrder);
    kern.addKern(&ac);
    kern.setByPath("arccos.variance", 1.0);
    break;
  }
  case SignalKind::Rbf:
  default:
  {
    CRbfKern rbf(X);
    kern.addKern(&rbf);
    kern.setByPath("rbf.lengthscale", 1.0);
    kern.setByPath("rbf.variance", 1.0);
    break;
  }
  }
}

// CIP-0028 weight-space: one mlp|arccos signal + optional white (no Bias).
void addWeightSpaceCompound(CCmpndKern& kern,
                            const CMatrix& X,
                            SignalKind kind,
                            unsigned int arccosOrder)
{
  switch(kind)
  {
  case SignalKind::Mlp:
  {
    CMlpKern mlp(X);
    kern.addKern(&mlp);
    addOptionalWhite(kern, X);
    kern.setByPath("mlp.weightVariance", 1.0);
    kern.setByPath("mlp.biasVariance", 1.0);
    kern.setByPath("mlp.variance", 1.0);
    break;
  }
  case SignalKind::Relu:
  {
    CReluKern relu(X);
    kern.addKern(&relu);
    addOptionalWhite(kern, X);
    kern.setByPath("relu.weightVariance", 1.0);
    kern.setByPath("relu.biasVariance", 1.0);
    kern.setByPath("relu.variance", 1.0);
    break;
  }
  case SignalKind::ArcCos:
  {
    CArcCosineKern ac(X);
    ac.setOrder(arccosOrder);
    kern.addKern(&ac);
    addOptionalWhite(kern, X);
    kern.setByPath("arccos.variance", 1.0);
    break;
  }
  default:
    throw ndlexceptions::Error(
        "inducing='weightspace' requires kernel='mlp', 'relu' or 'arccos' "
        "(CIP-0028; RBF/ExpQuad use point or whitenoise inducing).");
  }
}

double dictGet(const py::dict& d, const char* key, double fallback)
{
  if(!d.contains(key))
    return fallback;
  return py::cast<double>(d[key]);
}

unsigned int dictGetUInt(const py::dict& d, const char* key, unsigned int fallback)
{
  if(!d.contains(key))
    return fallback;
  return static_cast<unsigned int>(py::cast<double>(d[key]));
}

std::string partType(const py::dict& d)
{
  if(!d.contains("type"))
    throw ndlexceptions::Error("kernel part dict missing 'type'");
  return py::cast<std::string>(d["type"]);
}

unsigned int partInputDim(const py::dict& d, const CMatrix& X)
{
  if(d.contains("input_dim"))
    return dictGetUInt(d, "input_dim", X.getCols());
  return X.getCols();
}

// A required or optional flat list of numbers (e.g. variances, start, stop) from a kernel part dict.
// Returns false when the key is absent or None.
bool dictGetDoubleList(const py::dict& d, const char* key, std::vector<double>& out)
{
  out.clear();
  if(!d.contains(key) || d[key].is_none())
    return false;
  py::sequence seq = py::reinterpret_borrow<py::sequence>(d[key]);
  for(py::ssize_t i = 0; i < py::len(seq); ++i)
    out.push_back(py::cast<double>(seq[i]));
  return true;
}

std::vector<double> dictRequireDoubleList(const py::dict& d, const char* key)
{
  std::vector<double> out;
  if(!dictGetDoubleList(d, key, out))
    throw ndlexceptions::Error(std::string("kernel part dict missing list '") + key + "'");
  return out;
}

// Nested list of numbers (rows of a square matrix) to CMatrix; used for the
// Fixed / Precomputed covariance (CIP-004A Phase 1).
CMatrix matrixFromNested(const py::object& obj, const char* what)
{
  if(obj.is_none())
    throw ndlexceptions::Error(std::string(what) + " must be given as a list of rows");
  py::sequence rows = py::reinterpret_borrow<py::sequence>(obj);
  const py::ssize_t nr = py::len(rows);
  if(nr == 0)
    throw ndlexceptions::Error(std::string(what) + " must be non-empty");
  py::sequence first = py::reinterpret_borrow<py::sequence>(rows[0]);
  const py::ssize_t nc = py::len(first);
  CMatrix M(static_cast<unsigned int>(nr), static_cast<unsigned int>(nc));
  for(py::ssize_t r = 0; r < nr; ++r)
  {
    py::sequence row = py::reinterpret_borrow<py::sequence>(rows[r]);
    if(py::len(row) != nc)
      throw ndlexceptions::Error(std::string(what) + " rows must all have the same length");
    for(py::ssize_t c = 0; c < nc; ++c)
      M.setVal(py::cast<double>(row[c]), static_cast<unsigned int>(r), static_cast<unsigned int>(c));
  }
  return M;
}

void applyActiveDims(CKern& k, const py::dict& d)
{
  if(!d.contains("active_dims"))
    return;
  py::sequence dims = py::reinterpret_borrow<py::sequence>(d["active_dims"]);
  std::vector<unsigned int> active;
  active.reserve(static_cast<size_t>(py::len(dims)));
  for(py::handle h : dims)
    active.push_back(static_cast<unsigned int>(py::cast<double>(h)));
  k.setActiveDims(active);
}

// Apply GPy-facing leaf params on an atomic kernel (path names without component prefix).
void applyAtomicParams(CKern& k, const py::dict& d)
{
  const std::string type = partType(d);

  if(isRbfKernelName(type) || isType(type, {"rbfard"}) || isEqKernelName(type)
     || isType(type, {"matern32", "Mat32", "matern32ard", "matern52", "Mat52",
                      "matern52ard", "exp", "Exponential", "OU", "ratquad",
                      "RatQuad", "ratquadard", "cosine", "Cosine", "sinc",
                      "Sinc", "expquadcosine", "ExpQuadCosine",
                      "sde_rbf", "sde_RBF", "sde_exp", "sde_Exponential",
                      "sde_matern32", "sde_Matern32", "sde_matern52", "sde_Matern52",
                      "sde_ratquad", "sde_RatQuad"}))
  {
    k.setByPath("lengthscale", dictGet(d, "lengthscale", 1.0));
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    if(isType(type, {"ratquad", "RatQuad", "ratquadard", "sde_ratquad", "sde_RatQuad"}))
      k.setByPath("power", dictGet(d, "power", 2.0));
    if(isType(type, {"expquadcosine", "ExpQuadCosine"}))
      k.setByPath("period", dictGet(d, "period", 1.0));
    return;
  }
  if(isType(type, {"stdperiodic", "std_periodic", "StdPeriodic",
                   "sde_stdperiodic", "sde_StdPeriodic"}))
  {
    k.setByPath("lengthscale", dictGet(d, "lengthscale", 1.0));
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    k.setByPath("period", dictGet(d, "period", 1.0));
    return;
  }
  if(isType(type, {"periodicexp", "PeriodicExponential", "periodicmatern32", "PeriodicMatern32",
                   "periodicmatern52", "PeriodicMatern52",
                   "aperiodicmatern32", "AperiodicMatern32", "aperiodic_Matern32",
                   "aperiodicmatern52", "AperiodicMatern52", "aperiodic_Matern52"}))
  {
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    k.setByPath("lengthscale", dictGet(d, "lengthscale", 1.0));
    k.setByPath("period", dictGet(d, "period", 2.0 * M_PI));
    return;
  }
  if(isType(type, {"spline", "Spline"}))
  {
    // GPy's variance is v (K scales with v^2) and c is unconstrained; both go through the typed API.
    CSplineKern* sk = dynamic_cast<CSplineKern*>(&k);
    if(!sk)
      throw ndlexceptions::Error("applyAtomicParams: expected a Spline kernel");
    sk->setScale(dictGet(d, "variance", 1.0));
    sk->setC(dictGet(d, "c", 1.0));
    return;
  }
  if(isType(type, {"gridrbf", "GridRBF", "gridRBF"}))
  {
    CGridRbfKern* gk = dynamic_cast<CGridRbfKern*>(&k);
    if(!gk)
      throw ndlexceptions::Error("applyAtomicParams: expected a GridRBF kernel");
    gk->setVariance(dictGet(d, "variance", 1.0));
    std::vector<double> ls;
    if(dictGetDoubleList(d, "lengthscales", ls))
      gk->setLengthscales(ls);
    return;
  }
  if(isType(type, {"integral", "Integral"}))
  {
    CIntegralKern* ik = dynamic_cast<CIntegralKern*>(&k);
    if(!ik)
      throw ndlexceptions::Error("applyAtomicParams: expected an Integral kernel");
    ik->setVariance(dictGet(d, "variance", 1.0));
    ik->setLengthscale(dictGet(d, "lengthscale", 1.0));
    return;
  }
  if(isType(type, {"integrallimits", "Integral_Limits"}))
  {
    CIntegralLimitsKern* ik = dynamic_cast<CIntegralLimitsKern*>(&k);
    if(!ik)
      throw ndlexceptions::Error("applyAtomicParams: expected an Integral_Limits kernel");
    ik->setVariance(dictGet(d, "variance", 1.0));
    ik->setLengthscale(dictGet(d, "lengthscale", 1.0));
    return;
  }
  if(isType(type, {"mdintegrallimits", "Multidimensional_Integral_Limits"}))
  {
    CMultiDimIntegralLimitsKern* ik = dynamic_cast<CMultiDimIntegralLimitsKern*>(&k);
    if(!ik)
      throw ndlexceptions::Error("applyAtomicParams: expected a Multidimensional_Integral_Limits kernel");
    ik->setVariance(dictGet(d, "variance", 1.0));
    std::vector<double> ls;
    if(dictGetDoubleList(d, "lengthscales", ls))
      ik->setLengthscales(ls);
    return;
  }
  if(isType(type, {"ode_uy", "ODE_UY"}))
  {
    k.setParam(dictGet(d, "variance_Y", 1.0), 0);
    k.setParam(dictGet(d, "variance_U", 3.0), 1);
    k.setParam(dictGet(d, "lengthscale_Y", 1.0), 2);
    k.setParam(dictGet(d, "lengthscale_U", 1.0), 3);
    return;
  }
  if(isType(type, {"ode_uyc", "ODE_UYC"}))
  {
    k.setParam(dictGet(d, "variance_Y", 1.0), 0);
    k.setParam(dictGet(d, "variance_U", 3.0), 1);
    k.setParam(dictGet(d, "lengthscale_Y", 1.0), 2);
    k.setParam(dictGet(d, "lengthscale_U", 1.0), 3);
    k.setParam(dictGet(d, "ubias", 1.0), 4);
    return;
  }
  if(isType(type, {"ode_st", "ODE_st"}))
  {
    k.setParam(dictGet(d, "a", 1.0), 0);
    k.setParam(dictGet(d, "b", 1.0), 1);
    k.setParam(dictGet(d, "c", 1.0), 2);
    k.setParam(dictGet(d, "variance_Yt", 1.5), 3);
    k.setParam(dictGet(d, "variance_Yx", 3.0), 4);
    k.setParam(dictGet(d, "lengthscale_Yt", 1.5), 5);
    k.setParam(dictGet(d, "lengthscale_Yx", 1.5), 6);
    return;
  }
  if(isType(type, {"ode_t", "ODE_t"}))
  {
    k.setParam(dictGet(d, "a", 1.0), 0);
    k.setParam(dictGet(d, "c", 1.0), 1);
    k.setParam(dictGet(d, "variance_Yt", 3.0), 2);
    k.setParam(dictGet(d, "lengthscale_Yt", 1.5), 3);
    k.setParam(dictGet(d, "ubias", 1.0), 4);
    return;
  }
  if(isType(type, {"trunclinear", "TruncLinear"}))
  {
    // variances and delta: one entry per input dimension when ARD, otherwise one shared entry.
    CTruncLinearKern* tk = dynamic_cast<CTruncLinearKern*>(&k);
    if(!tk)
      throw ndlexceptions::Error("applyAtomicParams: expected a TruncLinear kernel");
    std::vector<double> vals;
    if(dictGetDoubleList(d, "variances", vals))
      tk->setVariances(vals);
    if(dictGetDoubleList(d, "delta", vals))
      tk->setDelta(vals);
    return;
  }
  if(isType(type, {"trunclinearinf", "TruncLinear_inf"}))
  {
    CTruncLinearInfKern* tk = dynamic_cast<CTruncLinearInfKern*>(&k);
    if(!tk)
      throw ndlexceptions::Error("applyAtomicParams: expected a TruncLinear_inf kernel");
    std::vector<double> vals;
    if(dictGetDoubleList(d, "variances", vals))
      tk->setVariances(vals);
    return;
  }
  if(isType(type, {"polybasis", "PolynomialBasisFuncKernel", "linslopebasis", "LinearSlopeBasisFuncKernel",
                   "domain", "DomainKernel", "changepointbasis", "ChangePointBasisFuncKernel",
                   "logisticbasis", "LogisticBasisFuncKernel"}))
  {
    // Basis-function kernels: variances (one per basis function when ARD, otherwise shared);
    // the logistic kernel also takes its slopes (one per centre when ARD_slope, otherwise shared).
    CBasisFuncKern* bk = dynamic_cast<CBasisFuncKern*>(&k);
    if(!bk)
      throw ndlexceptions::Error("applyAtomicParams: expected a basis-function kernel");
    std::vector<double> vals;
    if(dictGetDoubleList(d, "variances", vals))
      bk->setVariances(vals);
    if(CLogisticBasisFuncKern* lk = dynamic_cast<CLogisticBasisFuncKern*>(&k))
    {
      if(dictGetDoubleList(d, "slopes", vals))
        lk->setSlopes(vals);
    }
    return;
  }
  if(isType(type, {"linfull", "LinearFull", "linear_full"}))
  {
    // W (input_dim x rank) and kappa (input_dim) are set through the typed API; the
    // defaults (all ones) come from setInitParam.
    CLinearFullKern* lf = dynamic_cast<CLinearFullKern*>(&k);
    if(!lf)
      throw ndlexceptions::Error("applyAtomicParams: expected a LinearFull kernel");
    const unsigned int inDim = lf->getInputDim();
    const unsigned int rank = lf->getRank();
    if(d.contains("W") && !d["W"].is_none())
    {
      py::sequence rows = py::reinterpret_borrow<py::sequence>(d["W"]);
      if(static_cast<unsigned int>(py::len(rows)) != inDim)
        throw ndlexceptions::Error("LinearFull W must have input_dim rows");
      CMatrix W(inDim, rank);
      for(py::ssize_t r = 0; r < py::len(rows); ++r)
      {
        py::sequence cols = py::reinterpret_borrow<py::sequence>(rows[r]);
        if(static_cast<unsigned int>(py::len(cols)) != rank)
          throw ndlexceptions::Error("LinearFull W must have rank columns");
        for(py::ssize_t c = 0; c < py::len(cols); ++c)
          W.setVal(py::cast<double>(cols[c]), static_cast<unsigned int>(r), static_cast<unsigned int>(c));
      }
      lf->setW(W);
    }
    if(d.contains("kappa") && !d["kappa"].is_none())
    {
      py::sequence vals = py::reinterpret_borrow<py::sequence>(d["kappa"]);
      if(static_cast<unsigned int>(py::len(vals)) != inDim)
        throw ndlexceptions::Error("LinearFull kappa must have input_dim entries");
      CMatrix kappa(1, inDim);
      for(py::ssize_t j = 0; j < py::len(vals); ++j)
        kappa.setVal(py::cast<double>(vals[j]), 0, static_cast<unsigned int>(j));
      lf->setKappa(kappa);
    }
    return;
  }
  if(isWhiteKernelName(type) || isBiasKernelName(type)
     || isType(type, {"brownian", "Brownian"})
     || isType(type, {"wienervelocity", "WienerVelocity"})
     || isType(type, {"fixed", "Fixed"})
     || isType(type, {"precomputed", "Precomputed"})
     || isType(type, {"sde_white", "sde_White", "sde_bias", "sde_Bias",
                      "sde_brownian", "sde_Brownian", "sde_lin", "sde_linear",
                      "sde_Linear"}))
  {
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    return;
  }
  if(isMlpKernelName(type) || isReluKernelName(type) || isType(type, {"mlpard", "reluard"}))
  {
    k.setByPath("weight_variance", dictGet(d, "weight_variance", 1.0));
    k.setByPath("bias_variance", dictGet(d, "bias_variance", 1.0));
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    return;
  }
  if(isArccosKernelName(type))
  {
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    return;
  }
  if(isType(type, {"lin", "linear", "Linear", "linard"}))
  {
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    return;
  }
  if(isType(type, {"poly", "Poly", "polyard"}))
  {
    k.setByPath("variance", dictGet(d, "variance", 1.0));
    k.setByPath("scale", dictGet(d, "scale", 1.0));
    k.setByPath("bias", dictGet(d, "bias", 1.0));
    return;
  }
  if(isType(type, {"coregionalize", "Coregionalize", "coregion"}))
  {
    // Defaults come from setInitParam (W / kappa); optional overrides via paths.
    return;
  }
  if(isType(type, {"sim", "Sim", "SIM", "eq_ode1", "EQ_ODE1"}))
  {
    auto setVec = [&](const char* key, const std::string& prefix) {
      if(!d.contains(key) || d[key].is_none()) return;
      py::sequence seq = py::reinterpret_borrow<py::sequence>(d[key]);
      for(py::ssize_t i = 0; i < py::len(seq); ++i)
        k.setByPath(prefix + std::to_string(static_cast<long long>(i)), py::cast<double>(seq[i]));
    };
    setVec("lengthscale", "lengthscale_");
    setVec("decay", "decay_");
    setVec("delay", "delay_");
    if(d.contains("W") && !d["W"].is_none())
    {
      py::sequence rows = py::reinterpret_borrow<py::sequence>(d["W"]);
      for(py::ssize_t r = 0; r < py::len(rows); ++r)
      {
        py::sequence cols = py::reinterpret_borrow<py::sequence>(rows[r]);
        for(py::ssize_t c = 0; c < py::len(cols); ++c)
          k.setByPath("W_" + std::to_string(static_cast<long long>(r)) + "_" +
                      std::to_string(static_cast<long long>(c)), py::cast<double>(cols[c]));
      }
    }
    return;
  }
  if(isType(type, {"lfm", "Lfm", "LFM", "eq_ode2", "EQ_ODE2"}))
  {
    auto setVec = [&](const char* key, const std::string& prefix) {
      if(!d.contains(key) || d[key].is_none()) return;
      py::sequence seq = py::reinterpret_borrow<py::sequence>(d[key]);
      for(py::ssize_t i = 0; i < py::len(seq); ++i)
        k.setByPath(prefix + std::to_string(static_cast<long long>(i)), py::cast<double>(seq[i]));
    };
    setVec("lengthscale", "lengthscale_");
    setVec("C", "C_");
    setVec("B", "B_");
    if(d.contains("W") && !d["W"].is_none())
    {
      py::sequence rows = py::reinterpret_borrow<py::sequence>(d["W"]);
      for(py::ssize_t r = 0; r < py::len(rows); ++r)
      {
        py::sequence cols = py::reinterpret_borrow<py::sequence>(rows[r]);
        for(py::ssize_t c = 0; c < py::len(cols); ++c)
          k.setByPath("W_" + std::to_string(static_cast<long long>(r)) + "_" +
                      std::to_string(static_cast<long long>(c)), py::cast<double>(cols[c]));
      }
    }
    return;
  }
  if(isType(type, {"indexwhite", "IndexWhite", "whitehetero", "WhiteHeteroscedastic", "white_hetero"}))
  {
    if(d.contains("variances"))
    {
      py::sequence vars = py::reinterpret_borrow<py::sequence>(d["variances"]);
      for(py::ssize_t i = 0; i < py::len(vars); ++i)
      {
        const std::string path = "variance_" + std::to_string(static_cast<long long>(i));
        k.setByPath(path, py::cast<double>(vars[i]));
      }
    }
    else if(d.contains("variance"))
    {
      // Broadcast a single variance to all outputs.
      const double v = dictGet(d, "variance", 0.1);
      for(unsigned int i = 0; i < k.getNumParams(); ++i)
      {
        const std::string path = "variance_" + std::to_string(i);
        k.setByPath(path, v);
      }
    }
    return;
  }
}

// Build one atomic CKern from a parts dict (no nested compound/tensor).
std::pair<std::unique_ptr<CKern>, std::string>
makeAtomicKernFromPart(const CMatrix& X, const py::dict& d)
{
  const std::string type = partType(d);
  const unsigned int inDim = partInputDim(d, X);
  const bool ard = dictGetBool(d, "ARD", false)
      || isType(type, {"rbfard", "linard", "polyard", "mlpard",
                       "matern32ard", "matern52ard", "ratquadard", "reluard"});
  std::unique_ptr<CKern> k;
  std::string label;

  if(isType(type, {"linfull", "LinearFull", "linear_full"}))
  {
    const unsigned int rank = dictGetUInt(d, "rank", 1);
    if(rank < 1)
      throw ndlexceptions::Error("LinearFull requires rank >= 1");
    k = std::make_unique<CLinearFullKern>(inDim, rank);
    label = "linfull";
  }
  else if(isType(type, {"spline", "Spline"}))
  {
    // CSplineKern itself requires inputDim == 1 (GPy's Spline formula is one-dimensional).
    k = std::make_unique<CSplineKern>(inDim);
    label = "spline";
  }
  else if(isType(type, {"gridrbf", "GridRBF", "gridRBF"}))
  {
    const unsigned int origDims = dictGetUInt(d, "originalDimensions", 1);
    k = std::make_unique<CGridRbfKern>(inDim, origDims, ard);
    label = "gridrbf";
  }
  else if(isType(type, {"integral", "Integral"}))
  {
    k = std::make_unique<CIntegralKern>(inDim);
    label = "integral";
  }
  else if(isType(type, {"integrallimits", "Integral_Limits"}))
  {
    k = std::make_unique<CIntegralLimitsKern>(inDim);
    label = "integrallimits";
  }
  else if(isType(type, {"mdintegrallimits", "Multidimensional_Integral_Limits"}))
  {
    k = std::make_unique<CMultiDimIntegralLimitsKern>(inDim);
    label = "mdintegrallimits";
  }
  else if(isType(type, {"ode_uy", "ODE_UY"}))
  {
    k = std::make_unique<COdeUyKern>(inDim);
    label = "ode_uy";
  }
  else if(isType(type, {"ode_uyc", "ODE_UYC"}))
  {
    k = std::make_unique<COdeUycKern>(inDim);
    label = "ode_uyc";
  }
  else if(isType(type, {"ode_st", "ODE_st"}))
  {
    k = std::make_unique<COdeStKern>(inDim);
    label = "ode_st";
  }
  else if(isType(type, {"ode_t", "ODE_t"}))
  {
    k = std::make_unique<COdeTKern>(inDim);
    label = "ode_t";
  }
  else if(isType(type, {"trunclinear", "TruncLinear"}))
  {
    k = std::make_unique<CTruncLinearKern>(inDim, ard);
    label = "trunclinear";
  }
  else if(isType(type, {"trunclinearinf", "TruncLinear_inf"}))
  {
    if(!d.contains("lower") || !d.contains("upper"))
      throw ndlexceptions::Error("TruncLinear_inf requires 'lower' and 'upper'");
    k = std::make_unique<CTruncLinearInfKern>(inDim, dictGet(d, "lower", 0.0), dictGet(d, "upper", 1.0), ard);
    label = "trunclinearinf";
  }
  else if(isType(type, {"polybasis", "PolynomialBasisFuncKernel"}))
  {
    k = std::make_unique<CPolyBasisFuncKern>(inDim, dictGetUInt(d, "degree", 1), ard);
    label = "polybasis";
  }
  else if(isType(type, {"linslopebasis", "LinearSlopeBasisFuncKernel"}))
  {
    k = std::make_unique<CLinearSlopeBasisFuncKern>(inDim, dictRequireDoubleList(d, "start"),
                                                    dictRequireDoubleList(d, "stop"), ard);
    label = "linslopebasis";
  }
  else if(isType(type, {"domain", "DomainKernel"}))
  {
    k = std::make_unique<CDomainKern>(inDim, dictRequireDoubleList(d, "start"),
                                      dictRequireDoubleList(d, "stop"), ard);
    label = "domain";
  }
  else if(isType(type, {"changepointbasis", "ChangePointBasisFuncKernel"}))
  {
    k = std::make_unique<CChangePointBasisFuncKern>(inDim, dictRequireDoubleList(d, "changepoint"), ard);
    label = "changepointbasis";
  }
  else if(isType(type, {"logisticbasis", "LogisticBasisFuncKernel"}))
  {
    k = std::make_unique<CLogisticBasisFuncKern>(inDim, dictRequireDoubleList(d, "centers"), ard,
                                                 dictGetBool(d, "ARD_slope", true));
    label = "logisticbasis";
  }
  else if(isType(type, {"coregionalize", "Coregionalize", "coregion"}))
  {
    const unsigned int outputDim = dictGetUInt(d, "output_dim", 1);
    const unsigned int rank = dictGetUInt(d, "rank", 1);
    if(outputDim < 1 || rank < 1)
      throw ndlexceptions::Error("Coregionalize requires output_dim >= 1 and rank >= 1");
    k = std::make_unique<CCoregionalizeKern>(outputDim, rank);
    label = "coregionalize";
  }
  else if(isType(type, {"indexwhite", "IndexWhite"}))
  {
    const unsigned int outputDim = dictGetUInt(d, "output_dim", 1);
    if(outputDim < 1)
      throw ndlexceptions::Error("IndexWhite requires output_dim >= 1");
    k = std::make_unique<CIndexWhiteKern>(1, outputDim);
    label = "indexwhite";
  }
  else if(isType(type, {"sim", "Sim", "SIM", "eq_ode1", "EQ_ODE1"}))
  {
    const unsigned int outputDim = dictGetUInt(d, "output_dim", 1);
    const unsigned int rank = dictGetUInt(d, "rank", 1);
    if(outputDim < 1 || rank < 1)
      throw ndlexceptions::Error("Sim requires output_dim >= 1 and rank >= 1");
    k = std::make_unique<CSimKern>(outputDim, rank);
    label = "sim";
  }
  else if(isType(type, {"lfm", "Lfm", "LFM", "eq_ode2", "EQ_ODE2"}))
  {
    const unsigned int outputDim = dictGetUInt(d, "output_dim", 1);
    const unsigned int rank = dictGetUInt(d, "rank", 1);
    if(outputDim < 1 || rank < 1)
      throw ndlexceptions::Error("Lfm requires output_dim >= 1 and rank >= 1");
    k = std::make_unique<CLfmKern>(outputDim, rank);
    label = "lfm";
  }
  else if(isRbfKernelName(type) || isType(type, {"rbfard"}))
  {
    if(ard)
      k = std::make_unique<CRbfardKern>(inDim);
    else
      k = std::make_unique<CRbfKern>(inDim);
    label = ard ? "rbfard" : "rbf";
  }
  else if(isEqKernelName(type))
  {
    if(ard)
      throw ndlexceptions::Error("ExpQuad / eq does not support ARD; use rbfard.");
    k = std::make_unique<CEqKern>(inDim);
    label = "eq";
  }
  else if(isWhiteKernelName(type))
  {
    k = std::make_unique<CWhiteKern>(inDim);
    label = "white";
  }
  else if(isBiasKernelName(type))
  {
    k = std::make_unique<CBiasKern>(inDim);
    label = "bias";
  }
  else if(isMlpKernelName(type) || isType(type, {"mlpard"}))
  {
    if(ard)
      k = std::make_unique<CMlpardKern>(inDim);
    else
      k = std::make_unique<CMlpKern>(inDim);
    label = ard ? "mlpard" : "mlp";
  }
  else if(isReluKernelName(type) || isType(type, {"reluard"}))
  {
    if(ard)
      k = std::make_unique<CReluardKern>(inDim);
    else
      k = std::make_unique<CReluKern>(inDim);
    label = ard ? "reluard" : "relu";
  }
  else if(isArccosKernelName(type))
  {
    auto ac = std::make_unique<CArcCosineKern>(inDim);
    const unsigned int order = dictGetUInt(d, "order", 0);
    if(order > 1)
      throw ndlexceptions::Error("arccos order must be 0 or 1");
    ac->setOrder(order);
    k = std::move(ac);
    label = "arccos";
  }
  else if(isType(type, {"matern32", "Mat32", "matern32ard"}))
  {
    if(ard)
      k = std::make_unique<CMatern32ardKern>(inDim);
    else
      k = std::make_unique<CMatern32Kern>(inDim);
    label = ard ? "matern32ard" : "matern32";
  }
  else if(isType(type, {"matern52", "Mat52", "matern52ard"}))
  {
    if(ard)
      k = std::make_unique<CMatern52ardKern>(inDim);
    else
      k = std::make_unique<CMatern52Kern>(inDim);
    label = ard ? "matern52ard" : "matern52";
  }
  else if(isType(type, {"exp", "Exponential", "OU"}))
  {
    k = std::make_unique<CExpKern>(inDim);
    label = "exp";
  }
  else if(isType(type, {"ratquad", "RatQuad", "ratquadard"}))
  {
    if(ard)
      k = std::make_unique<CRatQuadardKern>(inDim);
    else
      k = std::make_unique<CRatQuadKern>(inDim);
    label = ard ? "ratquadard" : "ratquad";
  }
  else if(isType(type, {"periodicexp", "PeriodicExponential", "periodicmatern32", "PeriodicMatern32",
                        "periodicmatern52", "PeriodicMatern52"}))
  {
    const bool matern32 = isType(type, {"periodicmatern32", "PeriodicMatern32"});
    const bool matern52 = isType(type, {"periodicmatern52", "PeriodicMatern52"});
    const char* family = matern52 ? "PeriodicMatern52"
                       : (matern32 ? "PeriodicMatern32" : "PeriodicExponential");
    if(inDim != 1)
      throw ndlexceptions::Error(std::string(family) + " requires 1-D inputs (input_dim == 1).");
    const unsigned int nFreq = dictGetUInt(d, "n_freq", 10);
    const double lower = dictGet(d, "lower", 0.0);
    const double upper = dictGet(d, "upper", 4.0 * M_PI);
    if(matern52)
    {
      k = std::make_unique<CPeriodicMatern52Kern>(inDim, nFreq, lower, upper);
      label = "periodicmatern52";
    }
    else if(matern32)
    {
      k = std::make_unique<CPeriodicMatern32Kern>(inDim, nFreq, lower, upper);
      label = "periodicmatern32";
    }
    else
    {
      k = std::make_unique<CPeriodicExpKern>(inDim, nFreq, lower, upper);
      label = "periodicexp";
    }
  }
  else if(isType(type, {"aperiodicmatern32", "AperiodicMatern32", "aperiodic_Matern32",
                        "aperiodicmatern52", "AperiodicMatern52", "aperiodic_Matern52"}))
  {
    const bool matern52 = isType(type, {"aperiodicmatern52", "AperiodicMatern52", "aperiodic_Matern52"});
    const char* family = matern52 ? "AperiodicMatern52" : "AperiodicMatern32";
    if(inDim != 1)
      throw ndlexceptions::Error(std::string(family) + " requires 1-D inputs (input_dim == 1).");
    const unsigned int nFreq = dictGetUInt(d, "n_freq", 10);
    const double lower = dictGet(d, "lower", 0.0);
    const double upper = dictGet(d, "upper", 4.0 * M_PI);
    if(matern52)
    {
      k = std::make_unique<CAperiodicMatern52Kern>(inDim, nFreq, lower, upper);
      label = "aperiodicmatern52";
    }
    else
    {
      k = std::make_unique<CAperiodicMatern32Kern>(inDim, nFreq, lower, upper);
      label = "aperiodicmatern32";
    }
  }
  else if(isType(type, {"stdperiodic", "std_periodic", "StdPeriodic"}))
  {
    k = std::make_unique<CStdPeriodicKern>(inDim);
    label = "stdperiodic";
  }
  else if(isType(type, {"cosine", "Cosine"}))
  {
    k = std::make_unique<CCosineKern>(inDim);
    label = "cosine";
  }
  else if(isType(type, {"brownian", "Brownian"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("Brownian requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CBrownianKern>(inDim);
    label = "brownian";
  }
  else if(isType(type, {"wienervelocity", "WienerVelocity"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("WienerVelocity requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CWienerVelocityKern>(inDim);
    label = "wienervelocity";
  }
  else if(isType(type, {"fixed", "Fixed"}))
  {
    if(!d.contains("covariance"))
      throw ndlexceptions::Error("Fixed requires 'covariance' (square list of rows).");
    CMatrix C = matrixFromNested(py::object(d["covariance"]), "Fixed covariance");
    k = std::make_unique<CFixedKern>(inDim, C);
    label = "fixed";
  }
  else if(isType(type, {"precomputed", "Precomputed"}))
  {
    if(!d.contains("covariance"))
      throw ndlexceptions::Error("Precomputed requires 'covariance' (square list of rows).");
    CMatrix C = matrixFromNested(py::object(d["covariance"]), "Precomputed covariance");
    k = std::make_unique<CPrecomputedKern>(inDim, C);
    label = "precomputed";
  }
  else if(isType(type, {"whitehetero", "WhiteHeteroscedastic", "white_hetero"}))
  {
    unsigned int numData = dictGetUInt(d, "num_data", 0);
    if(numData == 0 && d.contains("variances"))
      numData = static_cast<unsigned int>(py::len(d["variances"]));
    if(numData < 1)
      throw ndlexceptions::Error("WhiteHeteroscedastic requires num_data >= 1 (or a 'variances' list).");
    k = std::make_unique<CWhiteHeteroscedasticKern>(inDim, numData);
    label = "whitehetero";
  }
  else if(isType(type, {"lin", "linear", "Linear", "linard"}))
  {
    if(ard)
      k = std::make_unique<CLinardKern>(inDim);
    else
      k = std::make_unique<CLinKern>(inDim);
    label = ard ? "linard" : "lin";
  }
  else if(isType(type, {"poly", "Poly", "polyard"}))
  {
    const double order = dictGet(d, "order", 3.0);
    if(ard)
    {
      auto p = std::make_unique<CPolyardKern>(inDim);
      p->setDegree(order);
      k = std::move(p);
    }
    else
    {
      auto p = std::make_unique<CPolyKern>(inDim);
      p->setDegree(order);
      k = std::move(p);
    }
    label = ard ? "polyard" : "poly";
  }
  else if(isType(type, {"sinc", "Sinc"}))
  {
    k = std::make_unique<CSincKern>(inDim);
    label = "sinc";
  }
  else if(isType(type, {"expquadcosine", "ExpQuadCosine"}))
  {
    k = std::make_unique<CExpQuadCosineKern>(inDim);
    label = "expquadcosine";
  }
  // CIP-004B Phase 4: GPy sde_* state-space kernel wrappers.
  else if(isType(type, {"sde_rbf", "sde_RBF"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_RBF requires 1-D inputs (input_dim == 1).");
    auto sk = std::make_unique<CSdeRbfKern>(inDim);
    sk->setApproxOrder(static_cast<int>(dictGetUInt(d, "approx_order", 6)));
    k = std::move(sk);
    label = "sde_rbf";
  }
  else if(isType(type, {"sde_exp", "sde_Exponential", "sde_OU"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_Exponential requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CSdeExpKern>(inDim);
    label = "sde_exp";
  }
  else if(isType(type, {"sde_matern32", "sde_Matern32"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_Matern32 requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CSdeMatern32Kern>(inDim);
    label = "sde_matern32";
  }
  else if(isType(type, {"sde_matern52", "sde_Matern52"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_Matern52 requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CSdeMatern52Kern>(inDim);
    label = "sde_matern52";
  }
  else if(isType(type, {"sde_ratquad", "sde_RatQuad"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_RatQuad requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CSdeRatQuadKern>(inDim);
    label = "sde_ratquad";
  }
  else if(isType(type, {"sde_stdperiodic", "sde_StdPeriodic"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_StdPeriodic requires 1-D inputs (input_dim == 1).");
    auto sk = std::make_unique<CSdeStdPeriodicKern>(inDim);
    sk->setApproxOrder(static_cast<int>(dictGetUInt(d, "approx_order", 7)));
    k = std::move(sk);
    label = "sde_stdperiodic";
  }
  else if(isType(type, {"sde_white", "sde_White"}))
  {
    k = std::make_unique<CSdeWhiteKern>(inDim);
    label = "sde_white";
  }
  else if(isType(type, {"sde_bias", "sde_Bias"}))
  {
    k = std::make_unique<CSdeBiasKern>(inDim);
    label = "sde_bias";
  }
  else if(isType(type, {"sde_brownian", "sde_Brownian"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_Brownian requires 1-D inputs (input_dim == 1).");
    k = std::make_unique<CSdeBrownianKern>(inDim);
    label = "sde_brownian";
  }
  else if(isType(type, {"sde_lin", "sde_linear", "sde_Linear"}))
  {
    if(inDim != 1)
      throw ndlexceptions::Error("sde_Linear requires 1-D inputs (input_dim == 1).");
    auto sk = std::make_unique<CSdeLinKern>(inDim);
    sk->setT0(dictGet(d, "t0", 0.0));
    k = std::move(sk);
    label = "sde_lin";
  }
  else
  {
    throw ndlexceptions::Error(
        "Unknown kernel part type '" + type
        + "'. See CIP-0038 / gpc.kern for the supported catalogue.");
  }

  applyAtomicParams(*k, d);
  applyActiveDims(*k, d);
  return {std::move(k), label};
}

std::pair<std::unique_ptr<CKern>, std::string>
buildKernFromPart(const CMatrix& X, const py::dict& d);

// Nested sum inside a product (or nested compound): {"type":"cmpnd","parts":[...]}.
std::pair<std::unique_ptr<CKern>, std::string>
makeCmpndFromParts(const CMatrix& X, const py::list& parts, const char* labelPrefix)
{
  if(parts.size() < 1)
    throw ndlexceptions::Error("cmpnd parts list must be non-empty");
  auto cmpnd = std::make_unique<CCmpndKern>(X);
  std::ostringstream label;
  label << labelPrefix << "(";
  bool first = true;
  for(py::handle h : parts)
  {
    py::dict child = py::reinterpret_borrow<py::dict>(h);
    auto built = buildKernFromPart(X, child);
    if(!first)
      label << "+";
    first = false;
    label << built.second;
    cmpnd->addKern(std::move(built.first));
  }
  label << ")";
  return {std::move(cmpnd), label.str()};
}

std::pair<std::unique_ptr<CKern>, std::string>
makeTensorFromParts(const CMatrix& X, const py::list& parts)
{
  if(parts.size() < 2)
    throw ndlexceptions::Error("tensor / Prod requires at least two factors");
  auto tensor = std::make_unique<CTensorKern>(X);
  std::ostringstream label;
  label << "tensor(";
  bool first = true;
  for(py::handle h : parts)
  {
    py::dict child = py::reinterpret_borrow<py::dict>(h);
    auto built = buildKernFromPart(X, child);
    if(!first)
      label << "*";
    first = false;
    label << built.second;
    // CTensorKern rejects white / indexwhite inside the product.
    tensor->addKern(std::move(built.first));
  }
  label << ")";
  return {std::move(tensor), label.str()};
}

std::pair<std::unique_ptr<CKern>, std::string>
buildKernFromPart(const CMatrix& X, const py::dict& d)
{
  const std::string type = partType(d);
  if(isType(type, {"tensor", "prod", "Prod"}))
  {
    if(!d.contains("parts"))
      throw ndlexceptions::Error("tensor part dict missing 'parts'");
    return makeTensorFromParts(X, py::reinterpret_borrow<py::list>(d["parts"]));
  }
  if(isType(type, {"cmpnd", "sum", "Add"}))
  {
    if(!d.contains("parts"))
      throw ndlexceptions::Error("cmpnd part dict missing 'parts'");
    return makeCmpndFromParts(X, py::reinterpret_borrow<py::list>(d["parts"]), "cmpnd");
  }
  if(isType(type, {"symmetric", "Symmetric"}))
  {
    if(!d.contains("base_parts") || !d.contains("transform"))
      throw ndlexceptions::Error("Symmetric part dict missing 'base_parts' or 'transform'");
    py::list bp = py::reinterpret_borrow<py::list>(d["base_parts"]);
    if(bp.size() < 1)
      throw ndlexceptions::Error("Symmetric 'base_parts' must be non-empty");
    std::unique_ptr<CKern> base;
    if(bp.size() == 1)
      base = buildKernFromPart(X, py::reinterpret_borrow<py::dict>(bp[0])).first;
    else
      base = makeCmpndFromParts(X, bp, "cmpnd").first;
    CMatrix T = matrixFromNested(py::object(d["transform"]), "Symmetric transform");
    const bool odd = dictGetBool(d, "odd", false);
    auto k = std::make_unique<CSymmetricKern>(std::move(base), T, odd);
    return {std::move(k), "symmetric"};
  }
  if(isType(type, {"split", "SplitKern", "detime", "DEtime", "DiffGenomeKern"}))
  {
    if(!d.contains("base_parts") || !d.contains("Xp"))
      throw ndlexceptions::Error("SplitKern/DEtime part dict missing 'base_parts' or 'Xp'");
    py::list bp = py::reinterpret_borrow<py::list>(d["base_parts"]);
    if(bp.size() < 1)
      throw ndlexceptions::Error("SplitKern/DEtime 'base_parts' must be non-empty");
    const int indexDim = d.contains("index_dim") ? py::cast<int>(d["index_dim"]) : -1;
    std::vector<double> xpVec = dictRequireDoubleList(d, "Xp");
    CMatrix Xp(1, static_cast<unsigned int>(xpVec.size()));
    for(unsigned int c = 0; c < xpVec.size(); ++c)
      Xp.setVal(xpVec[c], 0, c);
    // Build base kernel with a dummy 1-row matrix of width Xp.getCols()
    std::unique_ptr<CKern> base;
    if(bp.size() == 1)
      base = buildKernFromPart(Xp, py::reinterpret_borrow<py::dict>(bp[0])).first;
    else
      base = makeCmpndFromParts(Xp, bp, "cmpnd").first;
    if(isType(type, {"detime", "DEtime", "DiffGenomeKern"}))
    {
      const unsigned int idxP = dictGetUInt(d, "idx_p", 0);
      auto k = std::make_unique<CDeTimeKern>(std::move(base), idxP, Xp, indexDim);
      return {std::move(k), "detime"};
    }
    auto k = std::make_unique<CSplitKern>(std::move(base), Xp, indexDim);
    return {std::move(k), "split"};
  }
  if(isType(type, {"diff", "DiffKern"}))
  {
    if(!d.contains("base_kern"))
      throw ndlexceptions::Error("DiffKern part dict missing 'base_kern'");
    py::list bp = py::reinterpret_borrow<py::list>(d["base_kern"]);
    std::unique_ptr<CKern> base = (bp.size() == 1)
      ? buildKernFromPart(X, py::reinterpret_borrow<py::dict>(bp[0])).first
      : makeCmpndFromParts(X, bp, "cmpnd").first;
    const unsigned int dim = dictGetUInt(d, "dimension", 0);
    auto k = std::make_unique<CDiffKern>(std::move(base), dim);
    return {std::move(k), "diff"};
  }
  if(isType(type, {"independ", "IndependentOutputs"}))
  {
    if(!d.contains("kernels"))
      throw ndlexceptions::Error("IndependentOutputs part dict missing 'kernels'");
    py::list klist = py::reinterpret_borrow<py::list>(d["kernels"]);
    const bool single = dictGetBool(d, "single_kern", false);
    const int indexDim = d.contains("index_dim") ? py::cast<int>(d["index_dim"]) : -1;
    // Build sub-kernels with dummy matrix matching each sub-kernel's input_dim
    auto buildSub = [&](const py::list& parts) -> std::unique_ptr<CKern> {
      unsigned int subD = X.getCols() > 1 ? (X.getCols() - 1) : 1;
      if(parts.size() >= 1 && py::isinstance<py::dict>(parts[0]))
      {
        py::dict p0 = py::reinterpret_borrow<py::dict>(parts[0]);
        if(p0.contains("input_dim")) subD = py::cast<unsigned int>(p0["input_dim"]);
      }
      CMatrix Xsub(1, subD);
      return (parts.size() == 1)
        ? buildKernFromPart(Xsub, py::reinterpret_borrow<py::dict>(parts[0])).first
        : makeCmpndFromParts(Xsub, parts, "cmpnd").first;
    };
    if(single)
    {
      auto sub = buildSub(py::reinterpret_borrow<py::list>(klist[0]));
      auto k = std::make_unique<CIndependentOutputsKern>(*sub, indexDim);
      return {std::move(k), "independ"};
    }
    std::vector<std::unique_ptr<CKern>> owned;
    std::vector<const CKern*> ptrs;
    for(py::handle h : klist)
    {
      owned.push_back(buildSub(py::reinterpret_borrow<py::list>(h)));
      ptrs.push_back(owned.back().get());
    }
    auto k = std::make_unique<CIndependentOutputsKern>(ptrs, indexDim);
    return {std::move(k), "independ"};
  }
  if(isType(type, {"hierarchy", "Hierarchical"}))
  {
    if(!d.contains("kernels"))
      throw ndlexceptions::Error("Hierarchical part dict missing 'kernels'");
    py::list klist = py::reinterpret_borrow<py::list>(d["kernels"]);
    std::vector<std::unique_ptr<CKern>> owned;
    std::vector<const CKern*> ptrs;
    for(py::handle h : klist)
    {
      py::list parts = py::reinterpret_borrow<py::list>(h);
      unsigned int subD = 1;
      if(parts.size() >= 1 && py::isinstance<py::dict>(parts[0]))
      {
        py::dict p0 = py::reinterpret_borrow<py::dict>(parts[0]);
        if(p0.contains("input_dim")) subD = py::cast<unsigned int>(p0["input_dim"]);
      }
      CMatrix Xsub(1, subD);
      owned.push_back((parts.size() == 1)
        ? buildKernFromPart(Xsub, py::reinterpret_borrow<py::dict>(parts[0])).first
        : makeCmpndFromParts(Xsub, parts, "cmpnd").first);
      ptrs.push_back(owned.back().get());
    }
    auto k = std::make_unique<CHierarchicalKern>(ptrs);
    return {std::move(k), "hierarchy"};
  }
  if(isType(type, {"multioutput", "MultioutputKern"}))
  {
    if(!d.contains("kernels"))
      throw ndlexceptions::Error("MultioutputKern part dict missing 'kernels'");
    py::list klist = py::reinterpret_borrow<py::list>(d["kernels"]);
    const int indexDim = d.contains("index_dim") ? py::cast<int>(d["index_dim"]) : -1;
    auto buildSub = [&](const py::list& parts) -> std::unique_ptr<CKern> {
      unsigned int subD = X.getCols() > 1 ? (X.getCols() - 1) : 1;
      if(parts.size() >= 1 && py::isinstance<py::dict>(parts[0]))
      {
        py::dict p0 = py::reinterpret_borrow<py::dict>(parts[0]);
        if(p0.contains("input_dim")) subD = py::cast<unsigned int>(p0["input_dim"]);
      }
      CMatrix Xsub(1, subD);
      return (parts.size() == 1)
        ? buildKernFromPart(Xsub, py::reinterpret_borrow<py::dict>(parts[0])).first
        : makeCmpndFromParts(Xsub, parts, "cmpnd").first;
    };
    std::vector<std::unique_ptr<CKern>> owned;
    std::vector<const CKern*> ptrs;
    for(py::handle h : klist)
    {
      owned.push_back(buildSub(py::reinterpret_borrow<py::list>(h)));
      ptrs.push_back(owned.back().get());
    }
    std::vector<std::unique_ptr<CKern>> ownedCross;
    std::vector<std::tuple<unsigned int, unsigned int, const CKern*>> cross;
    if(d.contains("cross_covariances"))
    {
      py::list clist = py::reinterpret_borrow<py::list>(d["cross_covariances"]);
      for(py::handle h : clist)
      {
        py::dict ce = py::reinterpret_borrow<py::dict>(h);
        unsigned int ci = py::cast<unsigned int>(ce["i"]);
        unsigned int cj = py::cast<unsigned int>(ce["j"]);
        ownedCross.push_back(buildSub(py::reinterpret_borrow<py::list>(ce["kern"])));
        cross.emplace_back(ci, cj, ownedCross.back().get());
      }
    }
    auto k = std::make_unique<CMultioutputKern>(ptrs, cross, indexDim);
    return {std::move(k), "multioutput"};
  }
  if(isType(type, {"multioutputderiv", "MultioutputDerivativeKern"}))
  {
    if(!d.contains("kernels") || !d.contains("base_owners"))
      throw ndlexceptions::Error("MultioutputDerivativeKern part dict missing 'kernels' or 'base_owners'");
    py::list klist = py::reinterpret_borrow<py::list>(d["kernels"]);
    const int indexDim = d.contains("index_dim") ? py::cast<int>(d["index_dim"]) : -1;
    std::vector<unsigned int> owners;
    for(py::handle h : py::reinterpret_borrow<py::list>(d["base_owners"]))
      owners.push_back(py::cast<unsigned int>(h));
    auto buildSub = [&](const py::list& parts) -> std::unique_ptr<CKern> {
      unsigned int subD = X.getCols() > 1 ? (X.getCols() - 1) : 1;
      if(parts.size() >= 1 && py::isinstance<py::dict>(parts[0]))
      {
        py::dict p0 = py::reinterpret_borrow<py::dict>(parts[0]);
        if(p0.contains("input_dim")) subD = py::cast<unsigned int>(p0["input_dim"]);
      }
      CMatrix Xsub(1, subD);
      return (parts.size() == 1)
        ? buildKernFromPart(Xsub, py::reinterpret_borrow<py::dict>(parts[0])).first
        : makeCmpndFromParts(Xsub, parts, "cmpnd").first;
    };
    std::vector<std::unique_ptr<CKern>> owned;
    std::vector<const CKern*> ptrs;
    for(py::handle h : klist)
    {
      owned.push_back(buildSub(py::reinterpret_borrow<py::list>(h)));
      ptrs.push_back(owned.back().get());
    }
    auto k = std::make_unique<CMultioutputDerivKern>(ptrs, owners, indexDim);
    return {std::move(k), "multioutputderiv"};
  }
  return makeAtomicKernFromPart(X, d);
}

// Build exactly the listed components (GPy-style; no auto Bias/White).
// CIP-0038: full single-output catalogue; nested {"type":"tensor","parts":...} → CTensorKern.
// Path segments follow gpyComponentName() (tensor.rbf.lengthscale, …).
std::string addPartsCompound(CCmpndKern& kern, const CMatrix& X, const py::list& parts)
{
  if(parts.size() < 1)
    throw ndlexceptions::Error("kernel parts list must be non-empty");

  std::ostringstream label;
  bool first = true;
  for(py::handle h : parts)
  {
    if(!py::isinstance<py::dict>(h))
      throw ndlexceptions::Error(
          "each element of a kernel parts list must be a dict (combine gpc.kern objects with '+' or '*')");
    py::dict d = py::reinterpret_borrow<py::dict>(h);
    auto built = buildKernFromPart(X, d);
    if(!first)
      label << "+";
    first = false;
    label << built.second;
    kern.addKern(std::move(built.first));
  }
  return label.str();
}

bool kernelIsPartsList(const py::object& kernel)
{
  return py::isinstance<py::list>(kernel) || py::isinstance<py::tuple>(kernel);
}

void checkXY(const CMatrix& X, const CMatrix& Y)
{
  if(X.getRows() != Y.getRows())
    throw ndlexceptions::Error("X and Y must have the same number of rows");
  if(Y.getCols() < 1)
    throw ndlexceptions::Error("Y must have at least one column");
}

std::pair<py::array_t<double>, py::array_t<double>> predictImpl(
    CGp& model,
    const CMatrix& X,
    const CMatrix& Y,
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest,
    bool includeObservationNoise)
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  if(Xt.getCols() != X.getCols())
    throw ndlexceptions::Error("Xtest input dimension does not match training X");

  CMatrix mu(Xt.getRows(), Y.getCols());
  CMatrix varSigma(Xt.getRows(), Y.getCols());
  // CIP-0031: predictive (y_*) vs latent (f_*).
  if(includeObservationNoise)
    model.predictiveMeanVar(mu, varSigma, Xt);
  else
    model.latentMeanVar(mu, varSigma, Xt);
  return {matrixToNumpy(mu), matrixToNumpy(varSigma)};
}

// Evaluate covariance from a façade parts list without building a GP
// (backlog 2026-11-22_cip001D-kern-K-and-plot / GPy k.K).
// Parameter gradients of sum(covGrad .* K(X, X2)) for a gpc.kern parts list (no priors).
// Returns a 1 x P array in the same parameter order as the compound kernel.
py::array_t<double> kern_grad_params(
    py::object partsObj,
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::object X2in,
    py::array_t<double, py::array::c_style | py::array::forcecast> covIn)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("kern_grad_params expects a parts list from gpc.kern.to_parts()");
  py::list parts = py::reinterpret_borrow<py::list>(partsObj);
  CMatrix X = matrixFromNumpy(Xin);
  if(X.getRows() < 1 || X.getCols() < 1)
    throw ndlexceptions::Error("X must have positive shape");

  CCmpndKern kern(X);
  addPartsCompound(kern, X, parts);
  kern.updateX(X);

  CMatrix X2 = X;
  if(!X2in.is_none())
  {
    X2 = matrixFromNumpy(
        py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(X2in));
    if(X2.getCols() != X.getCols())
      throw ndlexceptions::Error("X2 input dimension does not match X");
  }
  CMatrix cov = matrixFromNumpy(covIn);
  CMatrix g(1, kern.getNumParams());
  kern.getGradParams(g, X, X2, cov, false);
  return matrixToNumpy(g);
}

py::array_t<double> kern_K(
    py::object partsObj,
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::object X2in)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("kern_K expects a parts list from gpc.kern.to_parts()");
  py::list parts = py::reinterpret_borrow<py::list>(partsObj);
  CMatrix X = matrixFromNumpy(Xin);
  if(X.getRows() < 1 || X.getCols() < 1)
    throw ndlexceptions::Error("X must have positive shape");

  CCmpndKern kern(X);
  addPartsCompound(kern, X, parts);
  kern.updateX(X);

  if(X2in.is_none())
  {
    CMatrix K(X.getRows(), X.getRows());
    kern.compute(K, X);
    return matrixToNumpy(K);
  }

  CMatrix X2 = matrixFromNumpy(
      py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(X2in));
  if(X2.getCols() != X.getCols())
    throw ndlexceptions::Error("X2 input dimension does not match X");
  CMatrix K(X.getRows(), X2.getRows());
  kern.compute(K, X, X2);
  return matrixToNumpy(K);
}

// CIP-005F Phase C: snapshot a C++ parameter tree for gpc.core.ParameterTree.
py::array_t<double> matrixRowTo1d(const CMatrix& m)
{
  const unsigned int n = m.getCols();
  py::array_t<double> out(static_cast<py::ssize_t>(n));
  auto r = out.mutable_unchecked<1>();
  for(unsigned int i = 0; i < n; i++)
    r(i) = m.getVal(i);
  return out;
}

// CIP-0069: a leaf for every stored value of a CGp, with the model's fixes.
std::vector<SnapLeaf> gpLeaves(const CGp& model)
{
  const CKern& kern = *model.getKernel();
  std::vector<SnapLeaf> leaves;
  if(model.isSparseApproximation())
    appendInducingLeaves(leaves, *model.getInducing(), model.isInducingFixed());
  if(const CMean* mean = model.getMean())
  {
    std::vector<bool> fixed;
    for(unsigned int i = 0; i < mean->getNumParams(); i++)
      fixed.push_back(model.isMeanParamFixed(i));
    appendMeanLeaves(leaves, *mean, fixed);
  }
  std::vector<bool> fixed;
  for(unsigned int i = 0; i < kern.getNumParams(); i++)
    fixed.push_back(model.isKernParamFixed(i));
  appendKernLeaves(leaves, kern, fixed, true);
  if(model.isOutputScaleLearnt())
    for(unsigned int j = 0; j < model.getOutputDim(); j++)
    {
      SnapLeaf leaf;
      leaf.name = "scale." + std::to_string(j);
      leaf.shape.push_back(1);
      leaf.values.push_back(model.getScaleVal(j));
      leaf.fixed.push_back(model.isFixed(leaf.name));
      leaves.push_back(leaf);
    }
  if(model.isGaussianNoise())
  {
    const bool isFree = model.isSparseApproximation()
        ? !model.isBetaFixed()
        : model.addsLikelihoodVarianceToGram() && !model.isLikelihoodVarianceFixed();
    const double variance =
        model.isSparseApproximation() ? 1.0 / model.getBetaVal() : model.getLikelihoodVariance();
    appendNoiseLeaf(leaves, variance, !isFree, model.getNoise());
  }
  return leaves;
}

// CIP-0069 Phase 3: d log L / d value for every leaf, by leaf name.
py::dict gpNaturalGradients(const CGp& model)
{
  std::vector<SnapLeaf> leaves = gpLeaves(model);
  CGp::NaturalGradients g;
  model.naturalGradients(g);
  // Flat, in the order of gpLeaves.
  std::vector<double> flat;
  if(model.isSparseApproximation() && model.getInducing()->getNumParams() > 0)
  {
    for(unsigned int i = 0; i < g.inducing.getRows(); i++)
      for(unsigned int j = 0; j < g.inducing.getCols(); j++)
        flat.push_back(g.inducing.getVal(i, j));
    flat.insert(flat.end(), g.windowWidths.begin(), g.windowWidths.end());
  }
  flat.insert(flat.end(), g.mean.begin(), g.mean.end());
  flat.insert(flat.end(), g.kern.begin(), g.kern.end());
  flat.insert(flat.end(), g.scale.begin(), g.scale.end());
  if(model.isGaussianNoise())
    flat.push_back(g.likelihoodVariance);

  size_t total = 0;
  for(size_t l = 0; l < leaves.size(); l++)
    total += leaves[l].values.size();
  if(total != flat.size())
    throw ndlexceptions::Error("parameter_gradients: the gradient does not match the parameter tree.");
  py::dict out;
  size_t next = 0;
  for(size_t l = 0; l < leaves.size(); l++)
  {
    py::array_t<double> values(std::vector<py::ssize_t>(leaves[l].shape.begin(), leaves[l].shape.end()));
    std::copy(flat.begin() + next, flat.begin() + next + leaves[l].values.size(), values.mutable_data());
    next += leaves[l].values.size();
    out[py::str(leaves[l].name)] = values;
  }
  return out;
}

// CIP-0069 Phase 1: every stored value of a CGp. Fixes and ties are the model's.
py::dict gpSnapshot(const CGp& model, const std::string& rootName)
{
  const CKern& kern = *model.getKernel();
  const std::vector<SnapLeaf> leaves = gpLeaves(model);
  const std::string prefix =
      dynamic_cast<const CComponentKern*>(&kern) == 0 ? kern.gpyComponentName() + "." : "";
  const std::vector<std::string> names = kern.paramPaths();
  py::dict aliases;
  const std::vector<std::vector<std::string>> groups = model.ties();
  for(size_t g = 0; g < groups.size(); g++)
  {
    std::vector<unsigned int> idx;
    for(size_t m = 0; m < groups[g].size(); m++)
    {
      const std::string& p = groups[g][m];
      idx.push_back(kern.paramIndex(p.compare(0, 5, "kern.") == 0 ? p.substr(5) : p));
    }
    for(size_t m = 1; m < idx.size(); m++)
      aliases[py::str(prefix + names[idx[m]])] = prefix + names[idx[0]];
  }

  CMatrix opt(1, std::max(1u, model.getOptNumParams()));
  model.getOptParams(opt);
  py::array_t<double> flat = model.getOptNumParams() > 0
      ? matrixRowTo1d(opt) : py::array_t<double>(static_cast<py::ssize_t>(0));
  py::dict snap = treeSnapshot(rootName, leaves, flat, aliases);
  snap["opt_params"] = flat;
  return snap;
}

// CIP-0069: d log L / d opt_params as a 1-D array (CMatrix itself is 1 x P).
template <class Model>
py::array_t<double> optGradientTo1d(const Model& model)
{
  const unsigned int n = model.getOptNumParams();
  if(n == 0)
    return py::array_t<double>(static_cast<py::ssize_t>(0));
  CMatrix g(1, n);
  model.logLikelihoodGradient(g);
  return matrixRowTo1d(g);
}

std::unique_ptr<CKern> kernFromPartsList(const py::list& parts, const CMatrix& X)
{
  if(parts.size() < 1)
    throw ndlexceptions::Error("kernel parts list must be non-empty");
  if(parts.size() == 1)
    return buildKernFromPart(X, py::reinterpret_borrow<py::dict>(parts[0])).first;
  auto cmpnd = std::make_unique<CCmpndKern>(X);
  addPartsCompound(*cmpnd, X, parts);
  return std::unique_ptr<CKern>(std::move(cmpnd));
}

py::dict kern_param_tree(
    py::object partsObj,
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("kern_param_tree expects a parts list from gpc.kern.to_parts()");
  py::list parts = py::reinterpret_borrow<py::list>(partsObj);
  CMatrix X = matrixFromNumpy(Xin);
  if(X.getRows() < 1 || X.getCols() < 1)
    throw ndlexceptions::Error("X must have positive shape");
  std::unique_ptr<CKern> kern = kernFromPartsList(parts, X);
  return kernSnapshot(*kern);
}

py::dict kern_unflatten_param_tree(
    py::object partsObj,
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::array_t<double, py::array::c_style | py::array::forcecast> vecIn)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("kern_unflatten_param_tree expects a parts list from gpc.kern.to_parts()");
  py::list parts = py::reinterpret_borrow<py::list>(partsObj);
  CMatrix X = matrixFromNumpy(Xin);
  std::unique_ptr<CKern> kern = kernFromPartsList(parts, X);
  auto r = vecIn.unchecked<1>();
  CMatrix opt(1, static_cast<unsigned int>(r.shape(0)));
  for(unsigned int i = 0; i < opt.getCols(); i++)
    opt.setVal(r(i), i);
  kernUnflatten(*kern, opt);
  return kernSnapshot(*kern);
}

py::list matrixListToNumpy(const std::vector<CMatrix>& mats)
{
  py::list out;
  for(const CMatrix& m : mats)
    out.append(matrixToNumpy(m));
  return out;
}

// CIP-004B: export continuous-time SDE matrices from a gpc.kern parts list.
py::tuple kern_sde(py::object partsObj)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("kern_sde expects a parts list from gpc.kern.to_parts()");
  py::list parts = py::reinterpret_borrow<py::list>(partsObj);
  if(parts.size() < 1)
    throw ndlexceptions::Error("kern_sde parts list must be non-empty");

  unsigned int inDim = 1;
  {
    py::dict d0 = py::reinterpret_borrow<py::dict>(parts[0]);
    if(isType(partType(d0), {"tensor", "prod", "Prod", "cmpnd", "sum", "Add"}))
    {
      if(d0.contains("parts"))
      {
        py::list nested = py::reinterpret_borrow<py::list>(d0["parts"]);
        if(nested.size() >= 1 && py::isinstance<py::dict>(nested[0]))
          inDim = partInputDim(py::reinterpret_borrow<py::dict>(nested[0]), CMatrix(1, 1));
      }
    }
    else
      inDim = partInputDim(d0, CMatrix(1, 1));
  }
  CMatrix X(1, inDim);
  X.zeros();

  std::unique_ptr<CKern> kern;
  if(parts.size() == 1)
    kern = buildKernFromPart(X, py::reinterpret_borrow<py::dict>(parts[0])).first;
  else
  {
    auto cmpnd = std::make_unique<CCmpndKern>(X);
    addPartsCompound(*cmpnd, X, parts);
    kern = std::move(cmpnd);
  }

  if(!kern->hasSdeRepresentation())
    throw ndlexceptions::Error(
        "Kernel has no SDE representation; use gpc.kern.sde_* (or compounds thereof).");

  CSdeState state;
  kern->sdeStateSpace(state);
  return py::make_tuple(
      matrixToNumpy(state.F),
      matrixToNumpy(state.L),
      matrixToNumpy(state.Qc),
      matrixToNumpy(state.H),
      matrixToNumpy(state.Pinf),
      matrixToNumpy(state.P0),
      matrixListToNumpy(state.dF),
      matrixListToNumpy(state.dQc),
      matrixListToNumpy(state.dPinf),
      matrixListToNumpy(state.dP0));
}

} // namespace

std::unique_ptr<CCmpndKern> compoundKernFromParts(const py::object& partsObj, const CMatrix& X)
{
  if(!kernelIsPartsList(partsObj))
    throw ndlexceptions::Error("expected a kernel parts list from gpc.kern to_parts()");
  if(X.getRows() < 1 || X.getCols() < 1)
    throw ndlexceptions::Error("X must have positive shape");
  auto kern = std::make_unique<CCmpndKern>(X);
  addPartsCompound(*kern, X, py::reinterpret_borrow<py::list>(partsObj));
  return kern;
}

namespace {

std::string parseLikelihoodType(py::object likelihood, py::dict& paramsOut)
{
  paramsOut = py::dict();
  if(py::isinstance<py::str>(likelihood))
    return py::cast<std::string>(likelihood);
  if(py::isinstance<py::dict>(likelihood))
  {
    py::dict d = py::reinterpret_borrow<py::dict>(likelihood);
    if(!d.contains("type"))
      throw ndlexceptions::Error("likelihood dict needs a 'type' key");
    for(auto item : d)
    {
      const std::string key = py::cast<std::string>(item.first);
      if(key == "type")
        continue;
      paramsOut[key.c_str()] = item.second;
    }
    return py::cast<std::string>(d["type"]);
  }
  // gpc.likelihoods.Likelihood-like: .type + .params
  if(py::hasattr(likelihood, "type") && py::hasattr(likelihood, "params"))
  {
    paramsOut = py::dict(py::cast<py::dict>(likelihood.attr("params")));
    return py::cast<std::string>(likelihood.attr("type"));
  }
  throw ndlexceptions::Error(
      "likelihood must be a string, dict, or gpc.likelihoods object");
}

std::unique_ptr<CNoise> makeRegressionNoise(CMatrix& Y,
                                            const std::string& typeIn,
                                            const py::dict& params)
{
  std::string type = typeIn;
  for(char& c : type)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if(type == "gaussian")
  {
    auto n = std::make_unique<CGaussianNoise>(&Y);
    for(unsigned int j = 0; j < Y.getCols(); ++j)
      n->setBiasVal(0.0, j);
    if(params.contains("variance"))
      n->setVariance(dictGet(params, "variance", 1.0));
    return n;
  }
  if(type == "softmax")
  {
    unsigned int K = dictGetUInt(params, "num_classes", 0);
    if(K == 0)
      K = Y.getCols();
    if(K < 2)
      throw ndlexceptions::Error("softmax requires num_classes >= 2");
    Y = ndlnoise::oneHotLabels(Y, K);
    const unsigned int samples = dictGetUInt(params, "num_samples",
                                             dictGetUInt(params, "samples", 256));
    const unsigned int seed = dictGetUInt(params, "seed", 12345);
    return std::make_unique<CSoftmaxNoise>(&Y, K, samples, seed);
  }
  if(type == "robustmax")
  {
    unsigned int K = dictGetUInt(params, "num_classes", 0);
    if(K == 0)
      K = Y.getCols();
    if(K < 2)
      throw ndlexceptions::Error("robustmax requires num_classes >= 2");
    Y = ndlnoise::oneHotLabels(Y, K);
    const double eps = dictGet(params, "eps", 1e-3);
    return std::make_unique<CRobustMaxNoise>(&Y, K, eps);
  }
  if(Y.getCols() != 1)
    throw ndlexceptions::Error(
        "non-Gaussian likelihoods currently require a single output");
  if(type == "student_t" || type == "studentt")
  {
    auto n = std::make_unique<CStudentTNoise>(&Y);
    n->setVariance(dictGet(params, "variance", 1.0));
    n->setDegFree(dictGet(params, "deg_free", 5.0));
    return n;
  }
  if(type == "poisson")
    return std::make_unique<CPoissonNoise>(&Y);
  if(type == "binomial")
  {
    auto n = std::make_unique<CBinomialNoise>(
        &Y, static_cast<unsigned int>(dictGet(params, "num_trials", 1.0)));
    return n;
  }
  if(type == "exponential")
    return std::make_unique<CExponentialNoise>(&Y);
  if(type == "gamma")
  {
    auto n = std::make_unique<CGammaNoise>(&Y);
    n->setBeta(dictGet(params, "beta", 1.0));
    return n;
  }
  if(type == "skew_gaussian" || type == "skewgaussian")
  {
    auto n = std::make_unique<CSkewGaussianNoise>(&Y);
    n->setVariance(dictGet(params, "variance", 1.0));
    n->setAlpha(dictGet(params, "alpha", 0.0));
    return n;
  }
  if(type == "skew_exponential" || type == "skewexponential")
  {
    auto n = std::make_unique<CSkewExponentialNoise>(&Y);
    n->setRate(dictGet(params, "rate", 1.0));
    n->setAlpha(dictGet(params, "alpha", 0.0));
    return n;
  }
  if(type == "probit" || type == "bernoulli")
    return std::make_unique<CProbitNoise>(&Y);
  throw ndlexceptions::Error("unknown likelihood type '" + typeIn + "'");
}

}  // namespace


// ---- CIP-0042 Phase 6: mean-function specs (gpc.mappings) -> CMean ----------------
// A spec is the dict produced by gpc.mappings.<Mapping>.spec(): {"type": ..., dims,
// optional "params" (flat, CMean parameter order)}; additive/compound nest "first"
// and "second". Dimensions are validated against the data in attachMeanFunction.
namespace {

double specNum(const py::dict& d, const char* key)
{
  if(!d.contains(key))
    throw py::value_error(std::string("mean function spec is missing '") + key + "'");
  return py::cast<double>(d[key]);
}

unsigned int specDim(const py::dict& d, const char* key)
{
  const double v = specNum(d, key);
  if(v < 1.0 || v != std::floor(v))
    throw py::value_error(std::string("mean function '") + key + "' must be a positive integer");
  return static_cast<unsigned int>(v);
}

std::vector<double> specVec(const py::object& o)
{
  auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(o);
  if(!arr)
    throw py::value_error("mean function spec expects a numeric sequence");
  return std::vector<double>(arr.data(), arr.data() + arr.size());
}

std::unique_ptr<CMean> buildMeanSpec(py::handle h)
{
  py::dict d = py::reinterpret_borrow<py::dict>(h);
  if(!d.contains("type"))
    throw py::value_error("mean function spec needs a 'type'");
  const std::string type = py::cast<std::string>(d["type"]);
  std::unique_ptr<CMean> m;
  if(type == "constant")
  {
    const unsigned int q = specDim(d, "input_dim"), D = specDim(d, "output_dim");
    CMatrix vals(1, D);
    if(d.contains("value"))
    {
      py::object v = d["value"];
      std::vector<double> vv = specVec(v);
      if(vv.size() == 1)
        for(unsigned int j = 0; j < D; j++) vals.setVal(vv[0], 0, j);
      else if(vv.size() == D)
        for(unsigned int j = 0; j < D; j++) vals.setVal(vv[j], 0, j);
      else
        throw py::value_error("Constant mean 'value' must be a scalar or have output_dim entries");
    }
    else
      vals.zeros();
    m.reset(new CConstantMean(q, vals));
  }
  else if(type == "linear")
    m.reset(new CLinearMean(specDim(d, "input_dim"), specDim(d, "output_dim")));
  else if(type == "identity")
    m.reset(new CIdentityMean(specDim(d, "input_dim")));
  else if(type == "mlp")
    m.reset(new CMlpMean(specDim(d, "input_dim"), specDim(d, "output_dim"),
                         d.contains("hidden_dim") ? specDim(d, "hidden_dim") : 3));
  else if(type == "piecewise_linear")
    m.reset(new CPiecewiseLinearMean(specVec(d["values"]), specVec(d["breaks"])));
  else if(type == "kernel")
  {
    CMatrix Z = matrixFromNumpy(py::array_t<double, py::array::c_style | py::array::forcecast>(d["Z"]));
    if(!kernelIsPartsList(py::object(d["kernel"])))
      throw py::value_error("Kernel mean needs a gpc.kern parts list");
    CCmpndKern kk(Z);
    py::list parts = py::reinterpret_borrow<py::list>(d["kernel"]);
    addPartsCompound(kk, Z, parts);
    m.reset(new CKernelMean(kk, Z, specDim(d, "output_dim")));
  }
  else if(type == "additive" || type == "compound")
  {
    std::unique_ptr<CMean> a = buildMeanSpec(d["first"]);
    std::unique_ptr<CMean> b = buildMeanSpec(d["second"]);
    if(type == "additive")
    {
      if(a->getInputDim() != b->getInputDim() || a->getOutputDim() != b->getOutputDim())
        throw py::value_error("Additive mean: operands have shapes " + std::to_string(a->getInputDim())
            + "->" + std::to_string(a->getOutputDim()) + " and " + std::to_string(b->getInputDim())
            + "->" + std::to_string(b->getOutputDim()));
      m.reset(new CAdditiveMean(*a, *b));
    }
    else
    {
      if(a->getOutputDim() != b->getInputDim())
        throw py::value_error("Compound mean: first output dimension " + std::to_string(a->getOutputDim())
            + " does not match second input dimension " + std::to_string(b->getInputDim()));
      m.reset(new CCompoundMean(*a, *b));
    }
    return m;
  }
  else
    throw py::value_error("unknown mean function type '" + type + "'");
  if(d.contains("params"))
  {
    std::vector<double> p = specVec(d["params"]);
    if(p.size() != m->getNumParams())
      throw py::value_error("mean function '" + type + "' expects " + std::to_string(m->getNumParams())
                            + " parameters, got " + std::to_string(p.size()));
    for(unsigned int k = 0; k < p.size(); k++)
      m->setParam(p[k], k);
  }
  return m;
}

// Validate against the data (ValueError naming both dimensions), then install.
void attachMeanFunction(CGp& model, const CMatrix& X, const CMatrix& Y, py::object spec)
{
  if(spec.is_none())
    return;
  std::unique_ptr<CMean> m = buildMeanSpec(spec);
  if(m->getInputDim() != X.getCols() || m->getOutputDim() != Y.getCols())
    throw py::value_error("mean_function maps " + std::to_string(m->getInputDim()) + " -> "
        + std::to_string(m->getOutputDim()) + " but the data have input_dim "
        + std::to_string(X.getCols()) + " and output_dim " + std::to_string(Y.getCols()));
  model.setMean(*m);
}

}  // namespace

PyGPRegression::PyGPRegression(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
    py::object kernel,
    int verbosity,
    unsigned int arccos_order,
    py::object likelihood,
    const std::string& inference,
    py::object mean_function)
    : X(matrixFromNumpy(Xin)), Y(matrixFromNumpy(Yin)), inferenceType(inference)
{
  checkXY(X, Y);
  if(arccos_order > 1)
    throw ndlexceptions::Error("arccos_order must be 0 or 1");

  py::dict likParams;
  likelihoodType = parseLikelihoodType(likelihood, likParams);
  for(char& c : likelihoodType)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if(likelihoodType == "studentt")
    likelihoodType = "student_t";
  if(likelihoodType == "skewgaussian")
    likelihoodType = "skew_gaussian";
  if(likelihoodType == "skewexponential")
    likelihoodType = "skew_exponential";
  if(likelihoodType == "bernoulli")
    likelihoodType = "probit";

  kern = std::make_unique<CCmpndKern>(X);
  if(kernelIsPartsList(kernel))
  {
    py::list parts = py::reinterpret_borrow<py::list>(kernel);
    kernelType = addPartsCompound(*kern, X, parts);
  }
  else
  {
    const std::string kernelName = py::cast<std::string>(kernel);
    const SignalKind kind = parseSignalKind(kernelName);
    kernelType = signalKindLabel(kind);
    addFtcStyleCompound(*kern, X, kind, arccos_order);
  }

  noise = makeRegressionNoise(Y, likelihoodType, likParams);
  model = std::make_unique<CGp>(kern.get(), noise.get(), &X, CGp::FTC, 0, verbosity);

  const bool isGaussian = (likelihoodType == "gaussian");
  std::string inf = inference;
  for(char& c : inf)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if(inf == "ftc")
    inf = "exact";
  inferenceType = inf;

  if(isGaussian)
  {
    if(inf != "exact")
      throw ndlexceptions::Error(
          "Gaussian GPRegression inference must be 'exact' (FTC).");
    model->setLikelihoodVariance(dictGet(likParams, "variance", 1.0));
    // CIP-0027 Phase C: explicit White in a kern object → legacy White-owned
    // observation noise (matches ./gp learn -k white). Likelihood-owned noise
    // is the string-kernel default (no White).
    try
    {
      (void)kern->getByPath("white.variance");
      model->fixLikelihoodVariance(true);
    }
    catch(ndlexceptions::Error&)
    {
    }
    // CIP-000D / CIP-0038 Phase D: per-output noise in indexwhite → freeze spherical
    // likelihood.variance (matches CCoregionalizedRegression).
    try
    {
      (void)kern->getByPath("indexwhite.variance_0");
      model->setLikelihoodVariance(1e-6);
      model->fixLikelihoodVariance(true);
    }
    catch(ndlexceptions::Error&)
    {
    }
  }
  else
  {
    if(inf != "laplace")
      throw ndlexceptions::Error(
          "Non-Gaussian GPRegression requires inference='laplace' "
          "(CIP-003A Phase 5).");
    model->setLaplaceInference(true);
  }
  attachMeanFunction(*model, X, Y, mean_function);
}

// ---- CIP-003B sampling helpers (outside the anonymous namespace so templates see CGp) ----
namespace {

// CIP-003B: restores everything hmc() touches, including when sampling throws.
struct HmcStateGuard
{
  CGp& gp;
  CMatrix start;
  std::vector<std::string> fixedByUs;
  bool jacobian;
  HmcStateGuard(CGp& g) : gp(g), start(1, g.getOptNumParams()), jacobian(g.getIncludeJacobian())
  {
    gp.getOptParams(start);
  }
  ~HmcStateGuard()
  {
    try
    {
      for(size_t i = 0; i < fixedByUs.size(); i++)
        gp.unfix(fixedByUs[i]);
      gp.setIncludeJacobian(jacobian);
      gp.setAllowImproper(false);
      gp.setOptParams(start);
    }
    catch(...)
    {
    }
  }
};

py::dict hmcSampleGp(CGp& gp,
                     unsigned int num_samples,
                     unsigned int burn_in,
                     double step_size,
                     unsigned int num_leapfrog,
                     unsigned long seed,
                     bool include_jacobian,
                     bool allow_improper,
                     const std::vector<std::string>& fix)
{
  HmcStateGuard guard(gp);
  for(size_t i = 0; i < fix.size(); i++)
  {
    if(!gp.isFixed(fix[i]))
    {
      gp.fix(fix[i]);
      guard.fixedByUs.push_back(fix[i]);
    }
  }
  gp.setIncludeJacobian(include_jacobian);
  gp.setAllowImproper(allow_improper);
  CHmc hmc(gp, gp, seed);
  hmc.setStepSize(step_size);
  hmc.setNumLeapfrog(num_leapfrog);
  if(burn_in > 0)
    hmc.adaptStepSize(burn_in);
  CMatrix samples, logPost;
  hmc.sample(num_samples, samples, logPost);
  std::vector<SampledParam> params;
  gp.sampledParams(params);
  CMatrix constrained(samples.getRows(), samples.getCols());
  std::vector<std::string> names;
  for(size_t j = 0; j < params.size(); j++)
    names.push_back(params[j].name);
  for(unsigned int i = 0; i < samples.getRows(); i++)
    for(unsigned int j = 0; j < samples.getCols(); j++)
    {
      double v = samples.getVal(i, j);
      if(params[j].transform != 0)
        v = params[j].transform->atox(v);
      constrained.setVal(params[j].reportValue(v), i, j);
    }
  py::dict out;
  out["names"] = names;
  out["samples"] = matrixToNumpy(constrained);
  out["log_posterior"] = matrixToNumpy(logPost);
  out["accept_rate"] = hmc.acceptRate();
  out["step_size"] = hmc.getStepSize();
  return out;
}

// CIP-0062: control-variable MH of training latents at θ (D=1).
py::dict controlVarSampleGp(CGp& gp, unsigned int num_samples, unsigned int burn_in,
                            unsigned int thin, unsigned long seed,
                            py::object control_inputs, py::object num_control,
                            double trace_threshold, double target_accept,
                            py::object max_control)
{
  CControlPlacementOptions opts;
  opts.traceThreshold = trace_threshold;
  opts.targetAccept = target_accept;
  if(!max_control.is_none())
    opts.maxControl = py::cast<unsigned int>(max_control);
  if(!num_control.is_none())
    opts.m0 = py::cast<unsigned int>(num_control);

  CMatrix XcExplicit;
  const CMatrix* XcPtr = 0;
  if(!control_inputs.is_none())
  {
    XcExplicit = matrixFromNumpy(
        py::array_t<double, py::array::c_style | py::array::forcecast>(control_inputs));
    XcPtr = &XcExplicit;
  }

  CMatrix samples, logLik, XcOut;
  double acceptRate = 0.0;
  double residualFrac = 0.0;
  gp.controlVariableSample(num_samples, burn_in, thin, seed, opts, XcPtr,
                           samples, logLik, XcOut, acceptRate, residualFrac);
  std::vector<std::string> names;
  names.reserve(samples.getCols());
  for(unsigned int j = 0; j < samples.getCols(); j++)
    names.push_back("f[" + ndlstrutil::itoa(j) + "]");
  py::dict out;
  out["names"] = names;
  out["samples"] = matrixToNumpy(samples);
  out["log_likelihood"] = matrixToNumpy(logLik);
  out["control_inputs"] = matrixToNumpy(XcOut);
  out["accept_rate"] = acceptRate;
  out["residual_trace_fraction"] = residualFrac;
  return out;
}

// CIP-0053 / CIP-005A: elliptical slice sampling of training latents at θ.
py::dict essSampleGp(CGp& gp, unsigned int num_samples, unsigned int burn_in,
                     unsigned int thin, unsigned long seed)
{
  CMatrix samples, logLik;
  gp.ellipticalSlice(num_samples, burn_in, thin, seed, samples, logLik);
  const unsigned int N = gp.getNumData();
  const unsigned int D = gp.getOutputDim();
  std::vector<std::string> names;
  if(D <= 1)
  {
    names.reserve(samples.getCols());
    for(unsigned int j = 0; j < samples.getCols(); j++)
      names.push_back("f[" + ndlstrutil::itoa(j) + "]");
  }
  else
  {
    names.reserve(N * D);
    for(unsigned int c = 0; c < D; c++)
      for(unsigned int i = 0; i < N; i++)
        names.push_back("f[" + ndlstrutil::itoa(i) + "," + ndlstrutil::itoa(c) + "]");
  }
  py::dict out;
  out["names"] = names;
  out["log_likelihood"] = matrixToNumpy(logLik);
  // Flat storage is n × (N*D) with column-major flatten: col = i + N*c.
  // When D>1 reshape to (S, N, D) for the Python façade.
  if(D <= 1)
  {
    out["samples"] = matrixToNumpy(samples);
  }
  else
  {
    const unsigned int S = samples.getRows();
    py::array_t<double> shaped({static_cast<py::ssize_t>(S),
                                static_cast<py::ssize_t>(N),
                                static_cast<py::ssize_t>(D)});
    auto buf = shaped.mutable_unchecked<3>();
    for(unsigned int s = 0; s < S; s++)
      for(unsigned int c = 0; c < D; c++)
        for(unsigned int i = 0; i < N; i++)
          buf(s, i, c) = samples.getVal(s, i + N * c);
    out["samples"] = shaped;
  }
  return out;
}

// CIP-0057: whitened joint HMC over (η, θ); recover f = μ + U^T η.
py::dict whitenedJointSampleGp(CGp& gp,
                               unsigned int num_samples,
                               unsigned int burn_in,
                               double step_size,
                               unsigned int num_leapfrog,
                               unsigned long seed,
                               bool include_jacobian,
                               bool allow_improper,
                               const std::vector<std::string>& fix)
{
  HmcStateGuard guard(gp);
  for(size_t i = 0; i < fix.size(); i++)
  {
    if(!gp.isFixed(fix[i]))
    {
      gp.fix(fix[i]);
      guard.fixedByUs.push_back(fix[i]);
    }
  }
  CWhitenedJointTarget target(gp);
  target.setIncludeJacobian(include_jacobian);
  target.setAllowImproper(allow_improper);
  CHmc hmc(target, target, seed);
  hmc.setStepSize(step_size);
  hmc.setNumLeapfrog(num_leapfrog);
  if(burn_in > 0)
    hmc.adaptStepSize(burn_in);
  CMatrix samples, logPost;
  hmc.sample(num_samples, samples, logPost);

  const unsigned int N = target.latentDim();
  const unsigned int nHyper = target.hyperDim();
  std::vector<SampledParam> allParams;
  target.sampledParams(allParams);
  if(allParams.size() != N + nHyper)
    throw ndlexceptions::Error(
        "whitened_joint_hmc: sampledParams size disagrees with N+nHyper.");

  CMatrix eta(samples.getRows(), N);
  CMatrix fMat(samples.getRows(), N);
  CMatrix theta(samples.getRows(), nHyper == 0 ? 1 : nHyper);
  if(nHyper == 0)
    theta.zeros();
  CMatrix row(1, samples.getCols());
  CMatrix fCol(N, 1);
  std::vector<std::string> namesEta, namesF, namesTheta, names;
  namesEta.reserve(N);
  namesF.reserve(N);
  for(unsigned int j = 0; j < N; j++)
  {
    namesEta.push_back("eta[" + ndlstrutil::itoa((int)j) + "]");
    namesF.push_back("f[" + ndlstrutil::itoa((int)j) + "]");
  }
  for(unsigned int j = 0; j < nHyper; j++)
    namesTheta.push_back(allParams[N + j].name);
  names.insert(names.end(), namesEta.begin(), namesEta.end());
  names.insert(names.end(), namesF.begin(), namesF.end());
  names.insert(names.end(), namesTheta.begin(), namesTheta.end());

  for(unsigned int s = 0; s < samples.getRows(); s++)
  {
    for(unsigned int j = 0; j < samples.getCols(); j++)
      row.setVal(samples.getVal(s, j), j);
    target.setOptParams(row);
    target.recoverF(fCol);
    for(unsigned int j = 0; j < N; j++)
    {
      eta.setVal(samples.getVal(s, j), s, j);
      fMat.setVal(fCol.getVal(j), s, j);
    }
    for(unsigned int j = 0; j < nHyper; j++)
    {
      double v = samples.getVal(s, N + j);
      if(allParams[N + j].transform != 0)
        v = allParams[N + j].transform->atox(v);
      theta.setVal(allParams[N + j].reportValue(v), s, j);
    }
  }

  py::dict out;
  out["names"] = names;
  out["names_eta"] = namesEta;
  out["names_f"] = namesF;
  out["names_theta"] = namesTheta;
  out["eta"] = matrixToNumpy(eta);
  out["f"] = matrixToNumpy(fMat);
  if(nHyper == 0)
    out["theta"] = py::none();
  else
    out["theta"] = matrixToNumpy(theta);
  out["log_posterior"] = matrixToNumpy(logPost);
  out["accept_rate"] = hmc.acceptRate();
  out["step_size"] = hmc.getStepSize();
  return out;
}

CInlaHyperparameters::Design parseInlaDesign(const std::string& name)
{
  if(name == "auto" || name == "AUTO")
    return CInlaHyperparameters::AUTO;
  if(name == "grid" || name == "GRID")
    return CInlaHyperparameters::GRID;
  if(name == "ccd" || name == "CCD")
    return CInlaHyperparameters::CCD;
  if(name == "importance" || name == "IMPORTANCE")
    return CInlaHyperparameters::IMPORTANCE;
  throw ndlexceptions::Error(
      "inla design must be 'auto', 'grid', 'ccd' or 'importance' (got '" + name + "')");
}

const char* inlaDesignName(CInlaHyperparameters::Design d)
{
  switch(d)
  {
  case CInlaHyperparameters::GRID: return "grid";
  case CInlaHyperparameters::CCD: return "ccd";
  case CInlaHyperparameters::IMPORTANCE: return "importance";
  default: return "auto";
  }
}

// CIP-0044 Phase 5: INLA-style hyperparameter integration over a Laplace CGp.
py::dict inlaFitGp(CGp& gp,
                   py::array_t<double, py::array::c_style | py::array::forcecast> Xtest,
                   const std::string& design,
                   bool optimise,
                   unsigned int n_samples,
                   unsigned long seed,
                   bool skew,
                   double grid_step,
                   double grid_cutoff)
{
  if(!gp.isLaplaceInference())
    throw ndlexceptions::Error(
        "inla requires Laplace inference (GPClassification(..., inference='laplace') "
        "or GPRegression with a non-Gaussian likelihood and inference='laplace').");
  const bool hadJac = gp.getIncludeJacobian();
  gp.setIncludeJacobian(true);
  try
  {
    CInlaHyperparameters::Options opts;
    opts.design = parseInlaDesign(design);
    opts.nSamples = n_samples;
    opts.seed = seed;
    opts.skew = skew;
    opts.gridStep = grid_step;
    opts.gridCutoff = grid_cutoff;
    CInlaHyperparameters inla(gp, opts);
    inla.fit(optimise);
    CMatrix Xt = matrixFromNumpy(Xtest);
    CMatrix mu, var;
    inla.predictLatent(mu, var, Xt);
    py::dict out;
    out["mean"] = matrixToNumpy(mu);
    out["variance"] = matrixToNumpy(var);
    out["design"] = inlaDesignName(inla.designUsed());
    out["num_points"] = inla.numDesignPoints();
    out["num_hyperparameters"] = inla.numHyperparameters();
    out["effective_sample_size"] = inla.effectiveSampleSize();
    out["num_dropped"] = inla.numDroppedPoints();
    out["weights"] = inla.weights();
    out["log_posterior"] = inla.logPosterior();
    out["mode"] = inla.mode();
    gp.setIncludeJacobian(hadJac);
    return out;
  }
  catch(...)
  {
    gp.setIncludeJacobian(hadJac);
    throw;
  }
}

template <class PyModel>
void defineMeanValues(py::class_<PyModel>& cls)
{
  cls.def("mean_function_values",
          [](PyModel& self, py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) {
            const CMean* m = self.gp().getMean();
            if(m == 0)
              throw ndlexceptions::Error("model has no mean function");
            CMatrix Xt = matrixFromNumpy(Xtest);
            if(Xt.getCols() != m->getInputDim())
              throw py::value_error("Xtest has " + std::to_string(Xt.getCols())
                                    + " columns but the mean function expects "
                                    + std::to_string(m->getInputDim()));
            CMatrix M(Xt.getRows(), m->getOutputDim());
            m->compute(M, Xt);
            return matrixToNumpy(M);
          },
          py::arg("Xtest"),
          "Mean function values mu(Xtest) (rows x output_dim); raises if no mean_function.");
}

template <class PyModel>
void defineSampling(py::class_<PyModel>& cls)
{
  cls.def("set_prior",
          [](PyModel& self, const std::string& path, const std::string& spec) {
            self.gp().addPriorByPath(path, priorFromSpec(spec));
          },
          py::arg("path"),
          py::arg("spec"),
          "Add a prior on a parameter by path, on its natural (constrained) value.\n"
          "spec is 'gamma:shape,rate', 'normal:mu,sigma', 'loggaussian:mu,sigma',\n"
          "'halft:A,nu', 'invgamma:a,b', 'uniform:lo,hi', 'exponential:l',\n"
          "'studentt:mu,sigma,nu', or 'gaussian:precision'. CIP-003B / CIP-004D.")
      .def("constrain_bounded",
           [](PyModel& self, const std::string& path, double lower, double upper) {
             self.gp().constrainBounded(path, lower, upper);
           },
           py::arg("path"),
           py::arg("lower"),
           py::arg("upper"),
           "Constrain the parameter at path to (lower, upper) via logistic transform (CIP-004D).")
      .def("constrain_positive",
           [](PyModel& self, const std::string& path) {
             self.gp().constrainPositive(path);
           },
           py::arg("path"),
           "Constrain the parameter at path to be positive (CIP-004D).")
      .def("unconstrain",
           [](PyModel& self, const std::string& path) {
             self.gp().unconstrain(path);
           },
           py::arg("path"),
           "Remove any parameter transform constraint at path (CIP-004D).")
      .def("fix",
           [](PyModel& self, const std::string& path) {
             self.gp().fix(path);
           },
           py::arg("path"),
           "Fix the parameter at path: drop it from the optimiser vector, keep its value "
           "(CIP-0014 / CIP-001D). Accepts paths such as 'rbf.variance', 'kern.rbf.variance', "
           "or 'likelihood.variance'.")
      .def("unfix",
           [](PyModel& self, const std::string& path) {
             self.gp().unfix(path);
           },
           py::arg("path"),
           "Unfix the parameter at path so it is optimised again (CIP-0014 / CIP-001D).")
      .def("is_fixed",
           [](PyModel& self, const std::string& path) {
             return self.gp().isFixed(path);
           },
           py::arg("path"),
           "Return True if the parameter at path is fixed (CIP-0014 / CIP-001D).")
      .def("tie",
           [](PyModel& self, const std::vector<std::string>& paths) {
             self.gp().tie(paths);
           },
           py::arg("paths"),
           "Tie kernel parameters by path so they share one free optimisation variable (CIP-0050).")
      .def("untie",
           [](PyModel& self, const std::string& path) {
             self.gp().untie(path);
           },
           py::arg("path"),
           "Remove path from its tie group (CIP-0050).")
      .def("clear_ties",
           [](PyModel& self) {
             self.gp().clearTies();
           },
           "Remove all parameter tie groups (CIP-0050).")
      .def("ties",
           [](PyModel& self) {
             return self.gp().ties();
           },
           "Return current tie groups as a list of path lists (CIP-0050).")
      .def("hmc",
           [](PyModel& self, unsigned int num_samples, unsigned int burn_in,
              double step_size, unsigned int num_leapfrog, unsigned long seed,
              bool include_jacobian, bool allow_improper,
              const std::vector<std::string>& fix) {
             return hmcSampleGp(self.gp(), num_samples, burn_in, step_size,
                                num_leapfrog, seed, include_jacobian,
                                allow_improper, fix);
           },
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("step_size") = 0.1,
           py::arg("num_leapfrog") = 10,
           py::arg("seed") = 1,
           py::arg("include_jacobian") = true,
           py::arg("allow_improper") = false,
           py::arg("fix") = std::vector<std::string>(),
           "Hamiltonian Monte Carlo over the unfixed hyperparameters (CIP-003B).\n\n"
           "Returns a dict with names, samples (n x P, natural units), log_posterior,\n"
           "accept_rate and step_size. Refuses a target with no proper posterior\n"
           "(every sampled parameter needs a prior; see set_prior) unless\n"
           "allow_improper=True. include_jacobian=False reproduces GPy, which samples\n"
           "the transformed space without the change-of-variables term. Parameters\n"
           "named in fix are held fixed for the run; the model is restored afterwards.")
      .def("elliptical_slice",
           [](PyModel& self, unsigned int num_samples, unsigned int burn_in,
              unsigned int thin, unsigned long seed) {
             return essSampleGp(self.gp(), num_samples, burn_in, thin, seed);
           },
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("thin") = 1,
           py::arg("seed") = 1,
           "Elliptical slice sampling of training latents f at fixed hyperparameters\n"
           "(CIP-0053 / CIP-005A).\n\n"
           "Requires a dense FTC model. Elementwise likelihoods return samples (n x N);\n"
           "multi-class CapPointDerivs blocks (softmax) return (n x N x C). Prior is\n"
           "I_C ⊗ K with a shared N×N Cholesky. Robust-max (no CapPointDerivs) and sparse\n"
           "/ SVGP paths are refused. This is not joint MCMC over (f, theta).")
      .def("control_variables",
           [](PyModel& self, unsigned int num_samples, unsigned int burn_in,
              unsigned int thin, unsigned long seed, py::object control_inputs,
              py::object num_control, double trace_threshold, double target_accept,
              py::object max_control) {
             return controlVarSampleGp(self.gp(), num_samples, burn_in, thin, seed,
                                       control_inputs, num_control, trace_threshold,
                                       target_accept, max_control);
           },
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("thin") = 1,
           py::arg("seed") = 1,
           py::arg("control_inputs") = py::none(),
           py::arg("num_control") = py::none(),
           py::arg("trace_threshold") = 0.05,
           py::arg("target_accept") = 0.25,
           py::arg("max_control") = py::none(),
           "Control-variable MH sampling of training latents f at fixed θ (CIP-0062).\n\n"
           "Dense FTC, outputDim=1 only. control_inputs=None places/adapts Xc; otherwise\n"
           "uses the given M×d array. Returns samples, log_likelihood, control_inputs,\n"
           "accept_rate and residual_trace_fraction.")
      .def("whitened_joint_hmc",
           [](PyModel& self, unsigned int num_samples, unsigned int burn_in,
              double step_size, unsigned int num_leapfrog, unsigned long seed,
              bool include_jacobian, bool allow_improper,
              const std::vector<std::string>& fix) {
             return whitenedJointSampleGp(self.gp(), num_samples, burn_in, step_size,
                                          num_leapfrog, seed, include_jacobian,
                                          allow_improper, fix);
           },
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("step_size") = 0.1,
           py::arg("num_leapfrog") = 10,
           py::arg("seed") = 1,
           py::arg("include_jacobian") = true,
           py::arg("allow_improper") = false,
           py::arg("fix") = std::vector<std::string>(),
           "Whitened joint HMC over (eta, theta) for dense FTC models (CIP-0057).\n\n"
           "Free state is prior-whitened latents eta then hyperparameters; recovers\n"
           "f = mu + U^T eta. Returns eta, f, theta (natural units), log_posterior,\n"
           "accept_rate and step_size. Sparse / SVGP / DeepGP / block likelihoods refused.\n"
           "Not naive Gibbs (ESS then theta|f).")
      .def("inla",
           [](PyModel& self,
              py::array_t<double, py::array::c_style | py::array::forcecast> Xtest,
              const std::string& design, bool optimise, unsigned int n_samples,
              unsigned long seed, bool skew, double grid_step, double grid_cutoff) {
             return inlaFitGp(self.gp(), Xtest, design, optimise, n_samples, seed, skew,
                              grid_step, grid_cutoff);
           },
           py::arg("Xtest"),
           py::arg("design") = "auto",
           py::arg("optimise") = true,
           py::arg("n_samples") = 500,
           py::arg("seed") = 0,
           py::arg("skew") = true,
           py::arg("grid_step") = 1.5,
           py::arg("grid_cutoff") = 9.0,
           "INLA-style integration over hyperparameters for a Laplace GP (CIP-0044).\n\n"
           "Requires Laplace inference and priors on every free hyperparameter (see set_prior).\n"
           "Returns a dict with latent predictive mean/variance at Xtest plus design diagnostics.\n"
           "design: 'auto', 'grid', 'ccd' or 'importance'. The model is restored to the mode.");
}
}  // namespace

void PyGPRegression::set_by_path(const std::string& path, double val)
{
  model->setByPath(path, val);
}

double PyGPRegression::get_by_path(const std::string& path) const
{
  return model->getByPath(path);
}

std::vector<std::string> PyGPRegression::param_paths() const
{
  return model->paramPaths();
}

py::dict PyGPRegression::param_tree() const
{
  py::dict snap = gpSnapshot(*model, "GP_regression");
  snap["likelihood_type"] = likelihoodType;
  return snap;
}

py::array_t<double> PyGPRegression::opt_params() const
{
  const unsigned int n = model->getOptNumParams();
  CMatrix v(1, n);
  model->getOptParams(v);
  return matrixRowTo1d(v);
}

void PyGPRegression::set_opt_params(
    py::array_t<double, py::array::c_style | py::array::forcecast> values)
{
  const unsigned int n = model->getOptNumParams();
  auto r = values.unchecked<1>();
  if(static_cast<unsigned int>(r.shape(0)) != n)
    throw ndlexceptions::Error("set_opt_params: vector length does not match getOptNumParams().");
  CMatrix p(1, n);
  for(unsigned int i = 0; i < n; i++)
    p.setVal(r(i), i);
  model->setOptParams(p);
}

std::vector<std::string> PyGPRegression::opt_param_names() const
{
  std::vector<std::string> names;
  model->getOptParamNames(names);
  return names;
}

py::dict PyGPRegression::parameter_gradients() const
{
  return gpNaturalGradients(*model);
}

py::array_t<double> PyGPRegression::log_likelihood_gradient() const
{
  return optGradientTo1d(*model);
}

void PyGPRegression::optimize(unsigned int iters, bool messages, py::object callback)
{
  // Python façade owns messaging (paramz-style in-place table). Never enable
  // C++ CLI Iteration lines, Initial model dumps, or checkGradients here.
  (void)messages;
  model->clearOptimiserObservers();
  model->setDefaultTextProgress(false);
  model->setVerbosity(0);

  const bool haveCallback = !(callback.is_none());
  if(haveCallback)
  {
    // Hold a copy for the duration of optimise; clear afterwards.
    py::object cb = callback;
    model->addOptimiserObserver([cb](const OptimiserEvent& e) {
      py::gil_scoped_acquire acquire;
      cb(e);
    });
  }

  {
    py::gil_scoped_release release;
    model->optimise(iters);
  }

  model->clearOptimiserObservers();
  model->setDefaultTextProgress(true);
}

void PyGPRegression::set_allow_white_and_noise(bool val)
{
  model->setAllowWhiteAndLikelihoodNoise(val);
}

bool PyGPRegression::allow_white_and_noise() const
{
  return model->isAllowWhiteAndLikelihoodNoise();
}

double PyGPRegression::objective() const
{
  return model->computeObjectiveVal();
}

std::pair<py::array_t<double>, py::array_t<double>> PyGPRegression::predict(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  // CIP-003A Laplace path: latent predictive is the supported predict surface
  // (observation noise is folded into the likelihood, not added on the Gram).
  if(inferenceType == "laplace")
    return predict_noiseless(Xtest);
  return predictImpl(*model, X, Y, Xtest, true);
}

std::pair<py::array_t<double>, py::array_t<double>> PyGPRegression::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  if(inferenceType == "laplace")
  {
    CMatrix Xt = matrixFromNumpy(Xtest);
    if(Xt.getCols() != X.getCols())
      throw ndlexceptions::Error("Xtest input dimension does not match training X");
    CMatrix mu(Xt.getRows(), 1);
    CMatrix varDiag(Xt.getRows(), 1);
    model->laplaceLatentMeanVar(mu, varDiag, Xt);
    return {matrixToNumpy(mu), matrixToNumpy(varDiag)};
  }
  return predictImpl(*model, X, Y, Xtest, false);
}

PyGPClassification::PyGPClassification(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
    py::object kernel,
    const std::string& inference,
    int verbosity,
    py::object mean_function)
    : X(matrixFromNumpy(Xin)), Y(matrixFromNumpy(Yin)), inferenceType("ep")
{
  checkXY(X, Y);
  if(Y.getCols() != 1)
    throw ndlexceptions::Error("GPClassification requires a single output column.");
  for(unsigned int i = 0; i < Y.getRows(); ++i)
  {
    const double yi = Y.getVal(i, 0);
    if(!(yi == 0.0 || yi == 1.0 || yi == -1.0))
      throw ndlexceptions::Error(
          "GPClassification labels must be in {0,1} or {-1,1}.");
  }

  kern = std::make_unique<CCmpndKern>(X);
  if(kernelIsPartsList(kernel))
  {
    py::list parts = py::reinterpret_borrow<py::list>(kernel);
    kernelType = addPartsCompound(*kern, X, parts);
  }
  else
  {
    const std::string kernelName = py::cast<std::string>(kernel);
    const SignalKind kind = parseSignalKind(kernelName);
    kernelType = signalKindLabel(kind);
    addFtcStyleCompound(*kern, X, kind, 0);
  }

  noise = std::make_unique<CProbitNoise>(&Y);
  model = std::make_unique<CGp>(kern.get(), noise.get(), &X, CGp::FTC, 0, verbosity);
  if(inference == "ep" || inference == "EP")
  {
    inferenceType = "ep";
    model->setEpInference(true);
  }
  else if(inference == "laplace" || inference == "Laplace")
  {
    inferenceType = "laplace";
    model->setLaplaceInference(true);
  }
  else
    throw ndlexceptions::Error(
        "GPClassification inference must be 'ep' or 'laplace' (FTC only).");
  attachMeanFunction(*model, X, Y, mean_function);
}

void PyGPClassification::set_by_path(const std::string& path, double val)
{
  model->setByPath(path, val);
}

double PyGPClassification::get_by_path(const std::string& path) const
{
  return model->getByPath(path);
}

std::vector<std::string> PyGPClassification::param_paths() const
{
  return model->paramPaths();
}

void PyGPClassification::optimize(unsigned int iters, bool messages, py::object callback)
{
  (void)messages;
  model->clearOptimiserObservers();
  model->setDefaultTextProgress(false);
  model->setVerbosity(0);
  const bool haveCallback = !(callback.is_none());
  if(haveCallback)
  {
    py::object cb = callback;
    model->addOptimiserObserver([cb](const OptimiserEvent& e) {
      py::gil_scoped_acquire acquire;
      cb(e);
    });
  }
  {
    py::gil_scoped_release release;
    model->optimise(iters);
  }
  model->clearOptimiserObservers();
  model->setDefaultTextProgress(true);
}

double PyGPClassification::objective() const
{
  return model->computeObjectiveVal();
}

std::pair<py::array_t<double>, py::array_t<double>> PyGPClassification::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  if(Xt.getCols() != X.getCols())
    throw ndlexceptions::Error("Xtest input dimension does not match training X");
  CMatrix mu, varDiag;
  if(inferenceType == "ep")
    model->epLatentMeanVar(mu, varDiag, Xt);
  else if(inferenceType == "laplace")
    model->laplaceLatentMeanVar(mu, varDiag, Xt);
  else
    throw ndlexceptions::Error(
        "predict_noiseless requires inference 'ep' or 'laplace'.");
  return {matrixToNumpy(mu), matrixToNumpy(varDiag)};
}

py::array_t<double> PyGPClassification::predict_proba(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  auto mv = predict_noiseless(Xtest);
  CMatrix mu = matrixFromNumpy(mv.first);
  CMatrix var = matrixFromNumpy(mv.second);
  CMatrix yPos(mu.getRows(), 1);
  yPos.setVals(1.0);
  CMatrix prob(mu.getRows(), 1);
  noise->likelihoods(prob, mu, var, yPos); // P(y=+1)
  return matrixToNumpy(prob);
}

std::string PyGPClassification::to_string() const
{
  std::ostringstream os;
  os << "GPClassification(n=" << n() << ", inference=" << inferenceType
     << ", kernel=" << kernelType << ", approx=ftc)";
  return os.str();
}

ModelDescription PyGPClassification::describe() const
{
  return model->describe();
}

PySparseGPRegression::PySparseGPRegression(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
    py::array_t<double, py::array::c_style | py::array::forcecast> Zin,
    const std::string& approx,
    py::object inducing_fixed,
    int verbosity,
    py::object kernel,
    const std::string& inducing,
    py::object window_width,
    unsigned int arccos_order,
    bool learn_window_width,
    bool learn_window_widths,
    const std::string& sparse_linalg,
    bool odd_parity,
    double alpha,
    py::object mean_function)
    : X(matrixFromNumpy(Xin)),
      Y(matrixFromNumpy(Yin)),
      Z(matrixFromNumpy(Zin)),
      approxType("dtcvar"),
      inducingFixed(false),
      learnWindowWidth(learn_window_width),
      learnWindowWidths(learn_window_widths),
      oddParity(odd_parity)
{
  checkXY(X, Y);
  if(arccos_order > 1)
    throw ndlexceptions::Error("arccos_order must be 0 or 1");

  int approxEnum = CGp::DTCVAR;
  if(approx == "dtcvar" || approx == "DTCVAR")
  {
    approxEnum = CGp::DTCVAR;
    approxType = "dtcvar";
  }
  else if(approx == "fitc" || approx == "FITC")
  {
    approxEnum = CGp::FITC;
    approxType = "fitc";
  }
  else if(approx == "dtc" || approx == "DTC")
  {
    approxEnum = CGp::DTC;
    approxType = "dtc";
  }
  else if(approx == "pep" || approx == "PEP")
  {
    approxEnum = CGp::PEP;
    approxType = "pep";
  }
  else
  {
    throw ndlexceptions::Error(
        "SparseGPRegression approx='" + approx
        + "' is not supported. Use 'dtcvar' (default), 'fitc', 'dtc', or 'pep'.");
  }

  if(Z.getRows() < 1)
    throw ndlexceptions::Error("Z must have at least one inducing row");
  if(Z.getCols() != X.getCols())
    throw ndlexceptions::Error("Z input dimension must match X");
  if(Z.getRows() > X.getRows())
    throw ndlexceptions::Error("Number of inducing points must be <= number of data");

  numActive = Z.getRows();

  bool weightSpace = false;
  if(inducing == "points" || inducing == "point")
  {
    inducingType = "points";
    weightSpace = false;
  }
  else if(inducing == "weightspace" || inducing == "weight_space" || inducing == "ridge")
  {
    inducingType = "weightspace";
    weightSpace = true;
  }
  else if(inducing == "hermite")
  {
    inducingType = "hermite";
  }
  else
  {
    throw ndlexceptions::Error(
        "SparseGPRegression inducing='" + inducing
        + "' is not supported. Use 'points' (default), 'weightspace' or 'hermite'.");
  }
  const bool hermite = (inducingType == "hermite");

  // inducing_fixed: None means "left at default". Hermite windows have no free
  // parameters, so the default resolves to fixed; an explicit False is E4.
  if(inducing_fixed.is_none())
    inducingFixed = hermite;
  else
  {
    inducingFixed = py::cast<bool>(inducing_fixed);
    if(hermite && !inducingFixed)
      throw ndlexceptions::Error(
          "Hermite inducing (E4): windows have no free parameters; inducing_fixed=False "
          "cannot be honoured. Omit inducing_fixed (it resolves to fixed) or pass True.");
  }
  // E3: any width option is a request Hermite cannot deliver.
  if(hermite)
  {
    bool widthRequested = learn_window_width || learn_window_widths;
    if(!window_width.is_none())
    {
      if(py::isinstance<py::float_>(window_width) || py::isinstance<py::int_>(window_width))
        widthRequested = widthRequested || py::cast<double>(window_width) > 0.0;
      else
        widthRequested = true;
    }
    if(widthRequested)
      throw ndlexceptions::Error(
          "Hermite inducing (E3): Hermite windows have no width; window_width and "
          "learn_window_width(s) cannot be used with inducing='hermite'.");
  }

  kern = std::make_unique<CCmpndKern>(X);
  if(kernelIsPartsList(kernel))
  {
    if(hermite)
      throw ndlexceptions::Error(
          "Custom gpc.kern compounds are not supported with inducing='hermite'; "
          "use kernel='mlp' or 'relu'.");
    if(weightSpace)
      throw ndlexceptions::Error(
          "Custom gpc.kern compounds are not supported with inducing='weightspace'; "
          "use kernel='mlp', 'relu' or 'arccos' string names.");
    py::list parts = py::reinterpret_borrow<py::list>(kernel);
    kernelType = addPartsCompound(*kern, X, parts);
  }
  else
  {
    const std::string kernelName = py::cast<std::string>(kernel);
    const SignalKind kind = parseSignalKind(kernelName);
    kernelType = signalKindLabel(kind);
    if(hermite && kind != SignalKind::Mlp && kind != SignalKind::Relu)
      throw ndlexceptions::Error(
          "Hermite inducing (E2): inducing='hermite' requires kernel='mlp' or 'relu', got '" +
          kernelName + "'.");
    if(weightSpace || hermite)
      addWeightSpaceCompound(*kern, X, kind, arccos_order);
    else
      addFtcStyleCompound(*kern, X, kind, arccos_order);
  }

  noise = std::make_unique<CGaussianNoise>(&Y);
  for(unsigned int j = 0; j < Y.getCols(); ++j)
    noise->setBiasVal(0.0, j);

  model = std::make_unique<CGp>(
      kern.get(), noise.get(), &X, approxEnum, numActive, verbosity);
  if(approxEnum == CGp::PEP)
    model->setPepAlpha(alpha);
  model->setSparseLinalgMode(parseSparseLinalgMode(sparse_linalg));
  model->setActiveSet(Z);
  model->setInducingFixed(inducingFixed);
  model->setBetaVal(1.0);

  if(weightSpace)
  {
    model->setInducingType("weightspace");
    CInducing* pInd = model->getInducing();
    if(pInd == 0)
      throw ndlexceptions::Error("weight-space inducing object missing after setInducingType");
    if(oddParity)
    {
      CInducingWeightSpace* pWs = dynamic_cast<CInducingWeightSpace*>(pInd);
      if(pWs == 0)
        throw ndlexceptions::Error("odd_parity requires weight-space inducing.");
      pWs->setOddParity(true);
    }

    // CIP-0032: window_width may be a scalar or length-M vector.
    bool haveVectorS = false;
    if(!window_width.is_none())
    {
      if(py::isinstance<py::float_>(window_width) || py::isinstance<py::int_>(window_width))
      {
        const double s0 = py::cast<double>(window_width);
        if(s0 > 0.0)
          pInd->setWindowWidth(s0);
      }
      else
      {
        auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(window_width);
        if(!arr)
          throw ndlexceptions::Error("window_width must be a float or a 1-D array of length M.");
        if(arr.ndim() != 1 || static_cast<unsigned int>(arr.shape(0)) != numActive)
          throw ndlexceptions::Error("window_width array must have shape (M,) matching Z rows.");
        CMatrix sVec(numActive, 1);
        auto r = arr.unchecked<1>();
        for(unsigned int m = 0; m < numActive; m++)
        {
          if(!(r(m) > 0.0))
            throw ndlexceptions::Error("window_width entries must be positive.");
          sVec.setVal(r(m), m, 0);
        }
        CInducingWeightSpace* pWs = dynamic_cast<CInducingWeightSpace*>(pInd);
        if(pWs == 0)
          throw ndlexceptions::Error("per-unit window_width requires weight-space inducing.");
        pWs->setWindowWidths(sVec);
        haveVectorS = true;
      }
    }

    if(learnWindowWidth && learnWindowWidths)
      throw ndlexceptions::Error(
          "Pass only one of learn_window_width=True (tied) or learn_window_widths=True (untied).");

    if(learnWindowWidths || haveVectorS)
    {
      CInducingWeightSpace* pWs = dynamic_cast<CInducingWeightSpace*>(pInd);
      if(pWs == 0)
        throw ndlexceptions::Error("learn_window_widths requires weight-space inducing.");
      if(!pWs->isWindowWidthUntied())
      {
        // Untie at current scalar (or keep vector already set).
        CMatrix sVec(numActive, 1);
        const double s0 = pWs->getWindowWidth();
        for(unsigned int m = 0; m < numActive; m++)
          sVec.setVal(s0, m, 0);
        pWs->setWindowWidths(sVec);
      }
    }

    if(learnWindowWidth || learnWindowWidths)
    {
      if(inducingFixed)
        throw ndlexceptions::Error(
            "learn_window_width(s)=True requires inducing_fixed=False "
            "(s is packed with free inducing parameters).");
      pInd->setLearnWindowWidth(true);
    }
  }
  else if(hermite)
  {
    model->setInducingType("hermite"); // E1 / E2 / E4 / E5 raised in C++ before any change
  }
  else if(oddParity)
  {
    throw ndlexceptions::Error("odd_parity=True is only supported with inducing='weightspace'.");
  }
  else if(learnWindowWidth || learnWindowWidths)
  {
    throw ndlexceptions::Error(
        "learn_window_width(s) is only supported with inducing='weightspace'.");
  }
  attachMeanFunction(*model, X, Y, mean_function);
}

std::string PySparseGPRegression::sparse_linalg() const
{
  return sparseLinalgModeName(model->getSparseLinalgMode());
}

void PySparseGPRegression::set_sparse_linalg(const std::string& mode)
{
  model->setSparseLinalgMode(parseSparseLinalgMode(mode));
}

void PySparseGPRegression::set_ep_inference(bool ep)
{
  if(ep && approxType != "dtc")
    throw ndlexceptions::Error(
        "set_ep_inference: EP is only supported with approx='dtc'.");
  model->setEpInference(ep);
  epInference = ep;
}

void PySparseGPRegression::set_by_path(const std::string& path, double val)
{
  model->setByPath(path, val);
}

double PySparseGPRegression::get_by_path(const std::string& path) const
{
  return model->getByPath(path);
}

std::vector<std::string> PySparseGPRegression::param_paths() const
{
  return model->paramPaths();
}

void PySparseGPRegression::optimize(unsigned int iters, bool messages, py::object callback)
{
  // Python façade owns messaging; never enable C++ CLI progress here.
  (void)messages;
  model->clearOptimiserObservers();
  model->setDefaultTextProgress(false);
  model->setVerbosity(0);

  const bool haveCallback = !(callback.is_none());
  if(haveCallback)
  {
    py::object cb = callback;
    model->addOptimiserObserver([cb](const OptimiserEvent& e) {
      py::gil_scoped_acquire acquire;
      cb(e);
    });
  }

  {
    py::gil_scoped_release release;
    model->optimise(iters);
  }

  model->clearOptimiserObservers();
  model->setDefaultTextProgress(true);
}

double PySparseGPRegression::objective() const
{
  return model->computeObjectiveVal();
}

std::pair<py::array_t<double>, py::array_t<double>> PySparseGPRegression::predict(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  return predictImpl(*model, X, Y, Xtest, true);
}

std::pair<py::array_t<double>, py::array_t<double>> PySparseGPRegression::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  return predictImpl(*model, X, Y, Xtest, false);
}

py::array_t<double> PySparseGPRegression::inducing_inputs() const
{
  return matrixToNumpy(Z);
}

py::array_t<double> PySparseGPRegression::inducing_windows() const
{
  const CInducingWeightSpace* pWs =
      dynamic_cast<const CInducingWeightSpace*>(model->getInducing());
  if(pWs == 0)
    throw ndlexceptions::Error("inducing_windows() requires inducing='weightspace'.");
  return matrixToNumpy(pWs->centres());
}

py::dict PySparseGPRegression::redundancy_report(unsigned int top_n,
                                                 double overlap_thresh,
                                                 double cond_thresh) const
{
  const CInducingWeightSpace* pWs =
      dynamic_cast<const CInducingWeightSpace*>(model->getInducing());
  if(pWs == 0)
    throw ndlexceptions::Error("redundancy_report() requires inducing='weightspace'.");
  const CInducingWeightSpace::RedundancyReport rep =
      pWs->redundancyReport(top_n, overlap_thresh, cond_thresh);
  py::list pairs;
  for(size_t k = 0; k < rep.topPairs.size(); k++)
  {
    pairs.append(py::make_tuple(rep.topPairs[k].i, rep.topPairs[k].j, rep.topPairs[k].overlap));
  }
  py::dict out;
  out["cond"] = rep.cond;
  out["min_eig"] = rep.minEig;
  out["max_eig"] = rep.maxEig;
  out["max_overlap"] = rep.maxOverlap;
  out["pinned_count"] = rep.pinnedCount;
  out["collapsed"] = rep.collapsed;
  out["top_pairs"] = pairs;
  return out;
}

void PySparseGPRegression::set_optimiser(const std::string& name)
{
  model->setDefaultOptimiserStr(name);
}

unsigned int PySparseGPRegression::opt_num_params() const
{
  return model->getOptNumParams();
}

py::array_t<double> PySparseGPRegression::opt_params() const
{
  const unsigned int n = model->getOptNumParams();
  CMatrix v(1, n);
  model->getOptParams(v);
  py::array_t<double> out(static_cast<py::ssize_t>(n));
  auto r = out.mutable_unchecked<1>();
  for(unsigned int i = 0; i < n; i++)
    r(i) = v.getVal(i);
  return out;
}

void PySparseGPRegression::set_opt_params(
    py::array_t<double, py::array::c_style | py::array::forcecast> v)
{
  const unsigned int n = model->getOptNumParams();
  auto r = v.unchecked<1>();
  if(static_cast<unsigned int>(r.shape(0)) != n)
    throw ndlexceptions::Error("set_opt_params: vector length does not match opt_num_params().");
  CMatrix p(1, n);
  for(unsigned int i = 0; i < n; i++)
    p.setVal(r(i), i);
  model->setOptParams(p);
}

py::dict PySparseGPRegression::param_tree() const
{
  return gpSnapshot(*model, "sparse_gp");
}

std::vector<std::string> PySparseGPRegression::opt_param_names() const
{
  std::vector<std::string> names;
  model->getOptParamNames(names);
  return names;
}

py::dict PySparseGPRegression::parameter_gradients() const
{
  return gpNaturalGradients(*model);
}

py::array_t<double> PySparseGPRegression::log_likelihood_gradient() const
{
  return optGradientTo1d(*model);
}

// CIP-0046: untransformed snapshot. set_raw_opt_params(raw_opt_params()) restores the state
// bit for bit, unlike opt_params/set_opt_params (transforms are not exactly invertible).
py::array_t<double> PySparseGPRegression::raw_opt_params() const
{
  const unsigned int n = model->getOptNumParams();
  CMatrix v(1, n);
  model->getRawOptParams(v);
  py::array_t<double> out(static_cast<py::ssize_t>(n));
  auto r = out.mutable_unchecked<1>();
  for(unsigned int i = 0; i < n; i++)
    r(i) = v.getVal(i);
  return out;
}

void PySparseGPRegression::set_raw_opt_params(
    py::array_t<double, py::array::c_style | py::array::forcecast> v)
{
  const unsigned int n = model->getOptNumParams();
  auto r = v.unchecked<1>();
  if(static_cast<unsigned int>(r.shape(0)) != n)
    throw ndlexceptions::Error("set_raw_opt_params: vector length does not match opt_num_params().");
  CMatrix p(1, n);
  for(unsigned int i = 0; i < n; i++)
    p.setVal(r(i), i);
  model->setRawOptParams(p);
}

void PySparseGPRegression::set_window_unit(
    unsigned int j, py::array_t<double, py::array::c_style | py::array::forcecast> dir,
    double a, double s)
{
  CInducingWeightSpace* pWs =
      dynamic_cast<CInducingWeightSpace*>(model->getInducing());
  if(pWs == 0 || !pWs->isRidge())
    throw ndlexceptions::Error("set_window_unit() requires inducing='weightspace' (ridge).");
  if(!pWs->isWindowWidthUntied())
    throw ndlexceptions::Error("set_window_unit() requires untied window widths.");
  const unsigned int M = pWs->numInducing();
  const unsigned int d1 = pWs->weightDim();
  if(j >= M)
    throw ndlexceptions::Error("set_window_unit: unit index out of range.");
  auto r = dir.unchecked<1>();
  if(static_cast<unsigned int>(r.shape(0)) != d1)
    throw ndlexceptions::Error("set_window_unit: direction must have d+1 entries.");
  // CGp::getOptParams packs [GP-LVM X] [inducing block] [kernel] [scales] [beta]. Without
  // GP-LVM and with inducing optimised, the inducing block starts at 0. Inside it, W is
  // column-major (domainDim = d+2 columns, column c holds unit i at c*M+i), then one
  // untied width per unit. Both assumptions are checked, so a changed layout fails loudly.
  if(model->isOptimiseX() || model->isInducingFixed())
    throw ndlexceptions::Error("set_window_unit requires inducing optimised and no GP-LVM X.");
  const unsigned int n = model->getOptNumParams();
  const unsigned int base = 0;
  if(base + pWs->getNumParams() > n)
    throw ndlexceptions::Error("set_window_unit: inducing block does not fit the optimiser vector.");
  CMatrix v(1, n);
  model->getOptParams(v);
  for(unsigned int c = 0; c < d1; c++)
    v.setVal(r(c), base + c * M + j);
  const double aOpt = pWs->oddParityEnabled() ? CInducingWeightSpace::oddOffsetToUnconstrained(a) : a;
  v.setVal(aOpt, base + d1 * M + j);
  v.setVal(CInducingWeightSpace::windowWidthOptCoord(s), base + (d1 + 1) * M + j);
  model->setOptParams(v);
}

std::string PySparseGPRegression::get_optimiser() const
{
  return model->getDefaultOptimiserStr();
}

double PySparseGPRegression::window_width() const
{
  const CInducing* pInd = model->getInducing();
  if(pInd == 0)
    return 0.0;
  return pInd->getWindowWidth();
}

py::array_t<double> PySparseGPRegression::window_widths() const
{
  const CInducing* pInd = model->getInducing();
  if(pInd == 0 || pInd->numWindowWidths() == 0)
    return py::array_t<double>(0);
  const unsigned int M = pInd->numWindowWidths();
  py::array_t<double> out(static_cast<py::ssize_t>(M));
  auto r = out.mutable_unchecked<1>();
  for(unsigned int m = 0; m < M; m++)
    r(m) = pInd->getWindowWidthAt(m);
  return out;
}

ModelDescription PyGPRegression::describe() const
{
  return model->describe();
}

std::string PyGPRegression::to_string() const
{
  return modelDescriptionToString(model->describe());
}

ModelDescription PySparseGPRegression::describe() const
{
  return model->describe();
}

std::string PySparseGPRegression::to_string() const
{
  return modelDescriptionToString(model->describe());
}

// ---- CIP-004B Phase 4: StateSpace bindings ------------------------------------

PyStateSpace::PyStateSpace(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
    py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
    py::object kernel,
    double noise_variance,
    int verbosity)
{
  X = matrixFromNumpy(Xin);
  Y = matrixFromNumpy(Yin);
  if(X.getRows() != Y.getRows())
    throw ndlexceptions::Error("X and Y must have the same number of rows");
  if(X.getCols() != 1)
    throw ndlexceptions::Error("StateSpace requires 1-D time inputs (X shape N x 1)");
  if(Y.getCols() != 1)
    throw ndlexceptions::Error("StateSpace currently supports a single output (Y shape N x 1)");
  if(!(noise_variance > 0.0))
    throw ndlexceptions::Error("noise_variance must be positive");

  // Ensure times are strictly increasing (Kalman filter assumes chronological order).
  for(unsigned int i = 1; i < X.getRows(); ++i)
  {
    if(!(X.getVal(i, 0) > X.getVal(i - 1, 0)))
      throw ndlexceptions::Error(
          "StateSpace requires strictly increasing time stamps in X");
  }

  if(!kernelIsPartsList(kernel))
    throw ndlexceptions::Error(
        "StateSpace kernel must be a gpc.kern.sde_* parts list "
        "(pass a Kern via gpc.models.StateSpace)");
  py::list parts = py::reinterpret_borrow<py::list>(kernel);
  if(parts.size() < 1)
    throw ndlexceptions::Error("StateSpace kernel parts list must be non-empty");

  if(parts.size() == 1)
  {
    auto built = buildKernFromPart(X, py::reinterpret_borrow<py::dict>(parts[0]));
    kern = std::move(built.first);
    kernelType = built.second;
  }
  else
  {
    auto cmpnd = std::make_unique<CCmpndKern>(X);
    kernelType = addPartsCompound(*cmpnd, X, parts);
    kern = std::move(cmpnd);
  }

  if(!kern->hasSdeRepresentation())
    throw ndlexceptions::Error(
        "StateSpace requires an sde_* kernel (or compound/product of sde_* kernels)");

  model = std::make_unique<CStateSpace>(kern.get(), &X, &Y, noise_variance);
  model->setVerbosity(verbosity);
}

void PyStateSpace::set_by_path(const std::string& path, double val)
{
  if(path == "likelihood.variance" || path == "noise.variance" || path == "Gaussian_noise.variance")
  {
    model->setNoiseVariance(val);
    return;
  }
  kern->setByPath(path, val);
  // Touch optimiser params so the filter cache invalidates via setOptParams.
  CMatrix p(1, model->getOptNumParams());
  model->getOptParams(p);
  model->setOptParams(p);
}

double PyStateSpace::get_by_path(const std::string& path) const
{
  if(path == "likelihood.variance" || path == "noise.variance" || path == "Gaussian_noise.variance")
    return model->getNoiseVariance();
  return kern->getByPath(path);
}

std::vector<std::string> PyStateSpace::param_paths() const
{
  std::vector<std::string> paths = kern->paramPaths();
  paths.push_back("likelihood.variance");
  return paths;
}

py::array_t<double> PyStateSpace::opt_params() const
{
  CMatrix v(1, model->getOptNumParams());
  model->getOptParams(v);
  return matrixRowTo1d(v);
}

void PyStateSpace::set_opt_params(
    py::array_t<double, py::array::c_style | py::array::forcecast> values)
{
  const unsigned int n = model->getOptNumParams();
  auto r = values.unchecked<1>();
  if(static_cast<unsigned int>(r.shape(0)) != n)
    throw ndlexceptions::Error("set_opt_params: vector length does not match getOptNumParams().");
  CMatrix p(1, n);
  for(unsigned int i = 0; i < n; i++)
    p.setVal(r(i), i);
  model->setOptParams(p);
}

std::vector<std::string> PyStateSpace::opt_param_names() const
{
  std::vector<std::string> names;
  for(unsigned int i = 0; i < kern->getNumParams(); i++)
    names.push_back(kern->getSampleParamName(i));
  names.push_back("likelihood.variance");
  return names;
}

void PyStateSpace::optimize(unsigned int iters, bool messages, py::object callback)
{
  // Python façade owns messaging (paramz-style table via OptimiserEvent).
  (void)messages;
  model->clearOptimiserObservers();
  model->setDefaultTextProgress(false);
  model->setVerbosity(0);

  const bool haveCallback = !(callback.is_none());
  if(haveCallback)
  {
    py::object cb = callback;
    model->addOptimiserObserver([cb](const OptimiserEvent& e) {
      py::gil_scoped_acquire acquire;
      cb(e);
    });
  }

  model->setMaxIters(iters);
  {
    py::gil_scoped_release release;
    model->runDefaultOptimiser();
  }

  model->clearOptimiserObservers();
  model->setDefaultTextProgress(true);
}

double PyStateSpace::log_likelihood() const
{
  return model->logLikelihood();
}

double PyStateSpace::objective() const
{
  return model->computeObjectiveVal();
}

py::array_t<double> PyStateSpace::log_likelihood_gradient() const
{
  return optGradientTo1d(*model);
}

double PyStateSpace::get_noise_variance() const
{
  return model->getNoiseVariance();
}

void PyStateSpace::set_noise_variance(double v)
{
  model->setNoiseVariance(v);
}

std::pair<py::array_t<double>, py::array_t<double>> PyStateSpace::predict(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest,
    bool include_observation_noise) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  if(Xt.getCols() != 1)
    throw ndlexceptions::Error("Xtest must be N x 1 for StateSpace");
  CMatrix mu(Xt.getRows(), 1);
  CMatrix varSigma(Xt.getRows(), 1);
  model->predict(Xt, mu, varSigma);
  if(include_observation_noise)
  {
    const double s2 = model->getNoiseVariance();
    for(unsigned int i = 0; i < varSigma.getRows(); ++i)
      varSigma.setVal(varSigma.getVal(i, 0) + s2, i, 0);
  }
  return {matrixToNumpy(mu), matrixToNumpy(varSigma)};
}

std::pair<py::array_t<double>, py::array_t<double>> PyStateSpace::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  return predict(Xtest, false);
}

std::pair<py::array_t<double>, py::array_t<double>> PyStateSpace::posterior_mean_var() const
{
  CMatrix mu(X.getRows(), 1);
  CMatrix varSigma(X.getRows(), 1);
  model->posteriorMeanVar(mu, varSigma);
  return {matrixToNumpy(mu), matrixToNumpy(varSigma)};
}

ModelDescription PyStateSpace::describe() const
{
  ModelDescription desc;
  desc.title = "State space";
  desc.hasLogLikelihood = true;
  desc.logLikelihood = model->logLikelihood();
  desc.optNumParams = static_cast<int>(model->getOptNumParams());

  const std::vector<std::string> kpaths = kern->paramPaths();
  for(size_t i = 0; i < kpaths.size(); ++i)
  {
    ParamRow row(kpaths[i], kern->getByPath(kpaths[i]), "kern");
    // Transforms follow the leaf kernel; mark positive params loosely via name.
    if(kpaths[i].find("variance") != std::string::npos
       || kpaths[i].find("lengthscale") != std::string::npos
       || kpaths[i].find("period") != std::string::npos
       || kpaths[i].find("power") != std::string::npos)
      row.transform = "exp";
    desc.params.push_back(row);
  }
  ParamRow noiseRow("Gaussian_noise.variance", model->getNoiseVariance(), "noise");
  noiseRow.transform = "exp";
  desc.params.push_back(noiseRow);
  return desc;
}

std::string PyStateSpace::to_string() const
{
  return modelDescriptionToString(describe());
}

void bind_gp(py::module_& m)
{
  py::enum_<OptimiserPhase>(m, "OptimiserPhase")
      .value("Start", OptimiserPhase::Start)
      .value("Iter", OptimiserPhase::Iter)
      .value("Converged", OptimiserPhase::Converged)
      .value("MaxIters", OptimiserPhase::MaxIters)
      .value("Failed", OptimiserPhase::Failed);

  py::class_<OptimiserEvent>(m, "OptimiserEvent")
      .def_readonly("phase", &OptimiserEvent::phase)
      .def_readonly("optimiser", &OptimiserEvent::optimiser)
      .def_readonly("iter", &OptimiserEvent::iter)
      .def_readonly("func_eval", &OptimiserEvent::funcEval)
      .def_readonly("objective", &OptimiserEvent::objective)
      .def_readonly("grad_norm", &OptimiserEvent::gradNorm)
      .def_readonly("step_or_scale", &OptimiserEvent::stepOrScale)
      .def_readonly("message", &OptimiserEvent::message);

  py::class_<ParamRow>(m, "ParamRow")
      .def_readonly("path", &ParamRow::path)
      .def_readonly("value", &ParamRow::value)
      .def_readonly("transform", &ParamRow::transform)
      .def_readonly("fixed", &ParamRow::fixed)
      .def_readonly("role", &ParamRow::role);

  py::class_<ModelDescription>(m, "ModelDescription")
      .def_readonly("title", &ModelDescription::title)
      .def_readonly("header_lines", &ModelDescription::headerLines)
      .def_readonly("params", &ModelDescription::params)
      .def_readonly("has_log_likelihood", &ModelDescription::hasLogLikelihood)
      .def_readonly("log_likelihood", &ModelDescription::logLikelihood)
      .def_readonly("opt_num_params", &ModelDescription::optNumParams);

  auto clsGp = py::class_<PyGPRegression>(
      m,
      "GPRegression",
      "Full / FTC Gaussian process regression (CIP-001D / CIP-001E).\n\n"
      "Prefer gpc.models.GPRegression(X, Y, kernel=...) for GPy-shaped construction.\n"
      "Parameters use CIP-0014 GPy-natural units via set_by_path / get_by_path.\n"
      "Does not claim API identity with GPy.")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::object,
                    int,
                    unsigned int,
                    py::object,
                    std::string,
                    py::object>(),
           py::arg("X"),
           py::arg("Y"),
           py::arg("kernel") = py::str("rbf"),
           py::arg("verbosity") = 0,
           py::arg("arccos_order") = 0,
           py::arg("likelihood") = py::str("gaussian"),
           py::arg("inference") = "exact",
           py::arg("mean_function") = py::none(),
           "Construct FTC GP (Gaussian exact, or CIP-003A likelihood + Laplace).\n\n"
           "kernel: string name ('rbf', 'eq'/'ExpQuad', 'mlp', 'relu', 'arccos') builds the\n"
           "CIP-0027 signal-only compound (noise is likelihood.variance), or a parts\n"
           "list from gpc.kern compounds.\n"
           "likelihood: 'gaussian' (default) or a CIP-003A family / gpc.likelihoods object.\n"
           "inference: 'exact' for Gaussian; 'laplace' for non-Gaussian.")
      .def("set_by_path",
           &PyGPRegression::set_by_path,
           py::arg("path"),
           py::arg("value"),
           "Set a parameter by GPy-like path (e.g. 'rbf.lengthscale') in natural units.")
      .def("get_by_path",
           &PyGPRegression::get_by_path,
           py::arg("path"),
           "Get a parameter by GPy-like path in natural units.")
      .def("param_paths",
           &PyGPRegression::param_paths,
           "List trainable parameter paths for this model.")
      .def("param_tree",
           &PyGPRegression::param_tree,
           "Snapshot of every stored parameter in natural units; use parameter_tree() (CIP-005F).")
      .def("opt_params",
           &PyGPRegression::opt_params,
           "Transformed optimiser vector (CGp::getOptParams).")
      .def("set_opt_params",
           &PyGPRegression::set_opt_params,
           py::arg("values"),
           "Set the transformed optimiser vector (CGp::setOptParams).")
      .def("opt_param_names", &PyGPRegression::opt_param_names,
           "Name of each opt_params() entry, in order. Names give the stored coordinate, so an RBF "
           "lengthscale appears as inv_lengthscale and sparse noise as beta (CIP-0069).")
      .def("parameter_gradients", &PyGPRegression::parameter_gradients,
           "Gradient of the log likelihood with respect to each value in parameter_tree(): a dict "
           "of arrays with the names and shapes of its leaves, in their units. Fixed parameters "
           "and each member of a tie group are included, as are prior terms. The gradient is "
           "nan for a value exactly on its bound (CIP-0069).")
      .def("log_likelihood_gradient", &PyGPRegression::log_likelihood_gradient,
           "Gradient of the log likelihood with respect to opt_params(), shape (P,), including any "
           "prior terms in objective(): it is the negated gradient of objective(). Fixed parameters "
           "are left out and a tie group has one entry (CIP-0069).")
      .def("optimize",
           &PyGPRegression::optimize,
           py::arg("iters") = 100,
           py::arg("messages") = false,
           py::arg("callback") = py::none(),
           "Run SCG for iters iterations (minimises -log-likelihood).\n"
           "messages= is handled by gpc.models.GPRegression (in-place table);\n"
           "this binding only installs callback=.")
      .def("set_allow_white_and_noise",
           &PyGPRegression::set_allow_white_and_noise,
           py::arg("allow"),
           "CIP-0016: when True, a White kernel and likelihood.variance both add to the\n"
           "Gram diagonal (K + white + sigma^2 I), matching GPy/GPmat/GPflow/GPJax.\n"
           "Default False keeps CIP-0027 noise ownership.")
      .def("allow_white_and_noise", &PyGPRegression::allow_white_and_noise)
      .def("objective",
           &PyGPRegression::objective,
           "Return the SCG objective (-log-likelihood).")
      .def("predict",
           &PyGPRegression::predict,
           py::arg("Xtest"),
           "Predictive mean/variance of y_* at Xtest (includes observation noise).\n"
           "Returns (mu, var) NumPy arrays. CIP-0031 / GPy predict.")
      .def("predict_noiseless",
           &PyGPRegression::predict_noiseless,
           py::arg("Xtest"),
           "Latent mean/variance of f_* at Xtest (no observation noise).\n"
           "Returns (mu, var) NumPy arrays. CIP-0031 / GPy predict_noiseless.")
      .def("describe", &PyGPRegression::describe, "Structured ModelDescription (CIP-001E).")
      .def("__str__", &PyGPRegression::to_string)
      .def("__repr__", &PyGPRegression::to_string)
      .def_property_readonly("n", &PyGPRegression::n, "Number of training points.")
      .def_property_readonly("input_dim", &PyGPRegression::input_dim, "Input dimension q.")
      .def_property_readonly("output_dim", &PyGPRegression::output_dim, "Output dimension d.")
      .def_property_readonly("kernel_type",
                             &PyGPRegression::kernel_type,
                             "Kernel label (string name or compound part summary).")
      .def_property_readonly("likelihood_type",
                             &PyGPRegression::likelihood_type,
                             "Observation likelihood type string (CIP-003A).")
      .def_property_readonly("inference",
                             &PyGPRegression::inference,
                             "Inference mode: 'exact' or 'laplace'.")
      .def_property_readonly("approx", &PyGPRegression::approx, "Approximation type ('ftc').");
  defineSampling(clsGp);
  defineMeanValues(clsGp);

  auto clsCls = py::class_<PyGPClassification>(
      m,
      "GPClassification",
      "FTC Bernoulli–probit classification with EP or Laplace "
      "(CIP-0033 / CIP-0036; GPy GPClassification reflection).\n\n"
      "Prefer gpc.models.GPClassification(X, Y, kernel=..., inference='ep').\n"
      "predict / predict_noiseless → latent f_*; predict_proba / "
      "predictive_probabilities → P(y=1).\n"
      "Sparse EP/EPDTC is out of scope (FTC-only).")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::object,
                    const std::string&,
                    int,
                    py::object>(),
           py::arg("X"),
           py::arg("Y"),
           py::arg("kernel") = py::str("rbf"),
           py::arg("inference") = "ep",
           py::arg("verbosity") = 0,
           py::arg("mean_function") = py::none(),
           "Construct FTC classification GP.\n\n"
           "Y labels in {0,1} or {-1,1}. inference: 'ep' (default) or 'laplace'.")
      .def("set_by_path", &PyGPClassification::set_by_path, py::arg("path"), py::arg("value"))
      .def("get_by_path", &PyGPClassification::get_by_path, py::arg("path"))
      .def("param_paths", &PyGPClassification::param_paths)
      .def("optimize",
           &PyGPClassification::optimize,
           py::arg("iters") = 100,
           py::arg("messages") = false,
           py::arg("callback") = py::none())
      .def("objective", &PyGPClassification::objective)
      .def("predict_noiseless",
           &PyGPClassification::predict_noiseless,
           py::arg("Xtest"),
           "Latent mean/variance of f_* (EP or Laplace; CIP-0036).")
      .def("predict",
           &PyGPClassification::predict,
           py::arg("Xtest"),
           "Alias of predict_noiseless (GPy GPClassification: latent f_*).")
      .def("predict_proba",
           &PyGPClassification::predict_proba,
           py::arg("Xtest"),
           "P(y=1 | Xtest) via probit on latent predictive.")
      .def("predictive_probabilities",
           &PyGPClassification::predictive_probabilities,
           py::arg("Xnew"),
           "GPy alias of predict_proba.")
      .def("describe", &PyGPClassification::describe)
      .def("__str__", &PyGPClassification::to_string)
      .def("__repr__", &PyGPClassification::to_string)
      .def_property_readonly("n", &PyGPClassification::n)
      .def_property_readonly("input_dim", &PyGPClassification::input_dim)
      .def_property_readonly("output_dim", &PyGPClassification::output_dim)
      .def_property_readonly("kernel_type", &PyGPClassification::kernel_type)
      .def_property_readonly("inference", &PyGPClassification::inference)
      .def_property_readonly("approx", &PyGPClassification::approx)
      // CIP-005C Wave 2: EP power / damping knobs (GPy EP.eta / EP.delta).
      .def_property("ep_eta",
                    &PyGPClassification::ep_eta,
                    &PyGPClassification::set_ep_eta,
                    "EP power-EP exponent η (default 1.0 = standard EP).")
      .def_property("ep_delta",
                    &PyGPClassification::ep_delta,
                    &PyGPClassification::set_ep_delta,
                    "EP damping/step-size δ (default 1.0 = full updates).")
      // CIP-005C Wave 2: Laplace Newton solver knobs.
      .def_property("laplace_tol",
                    &PyGPClassification::laplace_tol,
                    &PyGPClassification::set_laplace_tol,
                    "Laplace Newton mode-search tolerance (default 1e-4).")
      .def_property("laplace_jitter",
                    &PyGPClassification::laplace_jitter,
                    &PyGPClassification::set_laplace_jitter,
                    "Laplace Cholesky jitter for numerical stability (default 1e-6).")
      .def_property("laplace_max_iters",
                    &PyGPClassification::laplace_max_iters,
                    &PyGPClassification::set_laplace_max_iters,
                    "Laplace maximum Newton iterations (default 30).");
  defineMeanValues(clsCls);
  defineSampling(clsCls);  // set_prior / HMC / INLA (CIP-003B / CIP-0044)

  auto clsSparse = py::class_<PySparseGPRegression>(
      m,
      "SparseGPRegression",
      "Sparse Gaussian process regression (DTCVAR / FITC / DTC; CIP-001D / CIP-001E).\n\n"
      "Prefer gpc.models.SparseGPRegression(X, Y, Z, kernel=...) for GPy-shaped construction.\n"
      "Does not claim API identity with GPy.")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    const std::string&,
                    py::object,
                    int,
                    py::object,
                    const std::string&,
                    py::object,
                    unsigned int,
                    bool,
                    bool,
                    const std::string&,
                    bool,
                    double,
                    py::object>(),
           py::arg("X"),
           py::arg("Y"),
           py::arg("Z"),
           py::arg("approx") = "dtcvar",
           py::arg("inducing_fixed") = py::none(),
           py::arg("verbosity") = 0,
           py::arg("kernel") = py::str("rbf"),
           py::arg("inducing") = "points",
           py::arg("window_width") = -1.0,
           py::arg("arccos_order") = 0,
           py::arg("learn_window_width") = false,
           py::arg("learn_window_widths") = false,
           py::arg("sparse_linalg") = "stable",
           py::arg("odd_parity") = false,
           py::arg("alpha") = 0.5,
           py::arg("mean_function") = py::none(),
           "Construct sparse Gaussian GP with inducing inputs Z.\n\n"
           "Observation noise: prefer likelihood.variance (Gaussian_noise.variance);\n"
           "sparse algebra stores beta = 1/sigma^2 internally (advanced alias).\n"
           "approx: 'dtcvar' (default), 'fitc', 'dtc', or 'pep' (CIP-0051).\n"
           "sparse_linalg: 'stable' (default), 'lq', or 'legacy' "
           "(inducing-side factor; orthogonal to approx; CIP-001B / CIP-0016).\n"
           "kernel: string name or gpc.kern parts list (parts list needs inducing='points').\n"
           "inducing: 'points' (default), 'weightspace' (mlp/arccos string kernels) or 'hermite' (mlp only; CIP-003D).\n"
           "inducing_fixed defaults to None: False for points/weightspace (matches CGp), True for hermite\n"
           "(no free parameters; an explicit False raises E4). Pass True to freeze Z/W.\n"
           "window_width: scalar or length-M array (CIP-0032 per-unit s_m).\n"
           "learn_window_width: optimise global tied s; learn_window_widths: untied s_m.")
      .def("set_by_path",
           &PySparseGPRegression::set_by_path,
           py::arg("path"),
           py::arg("value"),
           "Set a parameter by GPy-like path in natural units.")
      .def("get_by_path",
           &PySparseGPRegression::get_by_path,
           py::arg("path"),
           "Get a parameter by GPy-like path in natural units.")
      .def("param_paths",
           &PySparseGPRegression::param_paths,
           "List trainable parameter paths for this model.")
      .def("optimize",
           &PySparseGPRegression::optimize,
           py::arg("iters") = 100,
           py::arg("messages") = false,
           py::arg("callback") = py::none(),
           "Run SCG for iters iterations (minimises -log-likelihood).\n"
           "messages= is handled by gpc.models.SparseGPRegression (in-place table);\n"
           "this binding only installs callback=.")
      .def("objective",
           &PySparseGPRegression::objective,
           "Return the SCG objective (-log-likelihood).")
      .def("predict",
           &PySparseGPRegression::predict,
           py::arg("Xtest"),
           "Predictive mean/variance of y_* at Xtest (includes observation noise).\n"
           "Returns (mu, var) NumPy arrays. CIP-0031 / GPy predict.")
      .def("predict_noiseless",
           &PySparseGPRegression::predict_noiseless,
           py::arg("Xtest"),
           "Latent mean/variance of f_* at Xtest (no observation noise).\n"
           "Returns (mu, var) NumPy arrays. CIP-0031 / GPy predict_noiseless.")
      .def("describe",
           &PySparseGPRegression::describe,
           "Structured ModelDescription (CIP-001E).")
      .def("__str__", &PySparseGPRegression::to_string)
      .def("__repr__", &PySparseGPRegression::to_string)
      .def("inducing_inputs",
           &PySparseGPRegression::inducing_inputs,
           "Return inducing input locations Z as a NumPy array.")
      .def_property_readonly("n", &PySparseGPRegression::n, "Number of training points.")
      .def_property_readonly(
          "input_dim", &PySparseGPRegression::input_dim, "Input dimension q.")
      .def_property_readonly(
          "output_dim", &PySparseGPRegression::output_dim, "Output dimension d.")
      .def_property_readonly(
          "num_inducing", &PySparseGPRegression::num_inducing, "Number of inducing points M.")
      .def_property_readonly("approx", &PySparseGPRegression::approx, "Sparse approximation name.")
      .def_property(
          "pep_alpha",
          &PySparseGPRegression::pep_alpha,
          &PySparseGPRegression::set_pep_alpha,
          "PEP power parameter alpha in (0, 1] (CIP-0051).")
      .def_property(
          "ep_inference",
          &PySparseGPRegression::ep_inference,
          &PySparseGPRegression::set_ep_inference,
          "CIP-005D: use EP inference (requires approx='dtc').")
      .def_property(
          "ep_eta",
          &PySparseGPRegression::ep_eta,
          &PySparseGPRegression::set_ep_eta,
          "EP damping step-size eta (0, 1].")
      .def_property(
          "ep_delta",
          &PySparseGPRegression::ep_delta,
          &PySparseGPRegression::set_ep_delta,
          "EP site-update fraction delta (0, 1].")
      .def_property(
          "sparse_linalg",
          &PySparseGPRegression::sparse_linalg,
          &PySparseGPRegression::set_sparse_linalg,
          "Inducing-side factorisation: 'stable' (default), 'lq', or 'legacy'.")
      .def_property_readonly(
          "kernel_type", &PySparseGPRegression::kernel_type, "Kernel label / compound summary.")
      .def_property_readonly(
          "inducing_type", &PySparseGPRegression::inducing_type, "'points', 'weightspace' or 'hermite'.")
      .def("hermite_warnings", &PySparseGPRegression::hermite_warnings,
           "W1-W3 (CIP-003D) as strings for Hermite inducing; empty otherwise.")
      .def_property_readonly(
          "inducing_fixed",
          &PySparseGPRegression::inducing_fixed,
          "True if inducing inputs are held fixed during optimise.")
      .def_property_readonly(
          "learn_window_width",
          &PySparseGPRegression::learn_window_width,
          "True if global tied weight-space window width s is free.")
      .def_property_readonly(
          "learn_window_widths",
          &PySparseGPRegression::learn_window_widths,
          "True if per-unit weight-space window widths s_m are free (CIP-0032).")
      .def_property_readonly(
          "window_width",
          &PySparseGPRegression::window_width,
          "Weight-space ridge window width (tied scalar / first unit; 0 if unused).")
      .def_property_readonly(
          "window_widths",
          &PySparseGPRegression::window_widths,
          "Per-unit weight-space window widths as a length-M array (CIP-0032).")
      .def_property_readonly(
          "odd_parity",
          &PySparseGPRegression::odd_parity,
          "True if odd-parity weight-space windows are enabled (CIP-0045).")
      .def("inducing_windows",
           &PySparseGPRegression::inducing_windows,
           "Weight-space window centres W (M x (d+2): direction | offset; CIP-0045).")
      .def("param_tree", &PySparseGPRegression::param_tree,
           "Snapshot of every stored parameter in natural units; use parameter_tree() (CIP-0069).")
      .def("opt_num_params", &PySparseGPRegression::opt_num_params,
           "Length of the full optimiser vector (CIP-0046).")
      .def("opt_params", &PySparseGPRegression::opt_params,
           "Full optimiser vector (kernel, noise, beta, windows), a copy. Transformed: "
           "set_opt_params(opt_params()) is not bit-exact; use raw_opt_params to roll back (CIP-0046).")
      .def("set_opt_params", &PySparseGPRegression::set_opt_params, py::arg("values"),
           "Set the transformed optimiser vector; refreshes the model state as optimisation does (CIP-0046).")
      .def("opt_param_names", &PySparseGPRegression::opt_param_names,
           "Name of each opt_params() entry, in order. Names give the stored coordinate, so an RBF "
           "lengthscale appears as inv_lengthscale and sparse noise as beta (CIP-0069).")
      .def("parameter_gradients", &PySparseGPRegression::parameter_gradients,
           "Gradient of the log likelihood with respect to each value in parameter_tree(): a dict "
           "of arrays with the names and shapes of its leaves, in their units. Fixed parameters "
           "and each member of a tie group are included, as are prior terms. The gradient is "
           "nan for a value exactly on its bound (CIP-0069).")
      .def("log_likelihood_gradient", &PySparseGPRegression::log_likelihood_gradient,
           "Gradient of the log likelihood with respect to opt_params(), shape (P,), including any "
           "prior terms in objective(): it is the negated gradient of objective(). Fixed parameters "
           "are left out and a tie group has one entry (CIP-0069).")
      .def("raw_opt_params", &PySparseGPRegression::raw_opt_params,
           "Untransformed optimiser vector, a copy. set_raw_opt_params(raw_opt_params()) is bit-exact (CIP-0046).")
      .def("set_raw_opt_params", &PySparseGPRegression::set_raw_opt_params, py::arg("values"),
           "Set the untransformed optimiser vector bit for bit (CIP-0046).")
      .def("set_window_unit", &PySparseGPRegression::set_window_unit, py::arg("unit"),
           py::arg("direction"), py::arg("offset"), py::arg("width"),
           "Overwrite one weight-space window: raw direction (d+1), raw offset, width (CIP-0046).")
      .def("set_optimiser", &PySparseGPRegression::set_optimiser, py::arg("name"),
           "Select the driver used by optimize(): 'scg' (default), 'lbfgs', 'conjgrad' or 'graddesc' (CIP-0046).")
      .def("get_optimiser", &PySparseGPRegression::get_optimiser,
           "Name of the driver used by optimize() (CIP-0046).")
      .def("redundancy_report",
           &PySparseGPRegression::redundancy_report,
           py::arg("top_n") = 5,
           py::arg("overlap_thresh") = 0.98,
           py::arg("cond_thresh") = 1e5,
           "K_uu redundancy diagnostics: cond, max_overlap, pinned_count, collapsed, top_pairs (CIP-0045).");
  defineSampling(clsSparse);
  defineMeanValues(clsSparse);

  // CIP-004B Phase 4: continuous-discrete Kalman / RTS state-space model.
  py::class_<PyStateSpace>(
      m,
      "StateSpace",
      "Continuous-discrete state-space GP (Kalman filter / RTS; CIP-004B).\n\n"
      "Prefer gpc.models.StateSpace(X, Y, kernel=gpc.kern.sde_*(...)).\n"
      "X must be strictly increasing 1-D times (N x 1); Y is N x 1.")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::object,
                    double,
                    int>(),
           py::arg("X"),
           py::arg("Y"),
           py::arg("kernel"),
           py::arg("noise_variance") = 1.0,
           py::arg("verbosity") = 0,
           "Construct a state-space GP from an sde_* kernel parts list.")
      .def("set_by_path", &PyStateSpace::set_by_path, py::arg("path"), py::arg("value"))
      .def("get_by_path", &PyStateSpace::get_by_path, py::arg("path"))
      .def("param_paths", &PyStateSpace::param_paths)
      .def("optimize",
           &PyStateSpace::optimize,
           py::arg("iters") = 100,
           py::arg("messages") = false,
           py::arg("callback") = py::none(),
           "Run SCG on kernel + observation-noise parameters.\n\n"
           "Optional callback receives OptimiserEvent (CIP-001E); messages are owned by the Python façade.")
      .def("log_likelihood", &PyStateSpace::log_likelihood)
      .def("objective", &PyStateSpace::objective)
      .def("opt_params", &PyStateSpace::opt_params,
           "Transformed optimiser vector: kernel parameters, then the noise variance.")
      .def("set_opt_params", &PyStateSpace::set_opt_params, py::arg("values"),
           "Set the transformed optimiser vector.")
      .def("opt_param_names", &PyStateSpace::opt_param_names,
           "Name of each opt_params() entry, in order. Names give the stored coordinate, so an RBF "
           "lengthscale appears as inv_lengthscale and sparse noise as beta (CIP-0069).")
      .def("log_likelihood_gradient", &PyStateSpace::log_likelihood_gradient,
           "Gradient of the log likelihood with respect to opt_params(), shape (P,), including any "
           "prior terms in objective(): it is the negated gradient of objective(). Fixed parameters "
           "are left out and a tie group has one entry (CIP-0069).")
      .def_property("noise_variance",
                    &PyStateSpace::get_noise_variance,
                    &PyStateSpace::set_noise_variance)
      .def("predict",
           &PyStateSpace::predict,
           py::arg("Xtest"),
           py::arg("include_observation_noise") = true,
           "Predictive mean/variance at Xtest (GPy-aligned: includes observation noise by default).")
      .def("predict_noiseless",
           &PyStateSpace::predict_noiseless,
           py::arg("Xtest"),
           "Latent posterior mean/variance at Xtest (no observation noise).")
      .def("posterior_mean_var",
           &PyStateSpace::posterior_mean_var,
           "Latent posterior mean/variance at training times.")
      .def("describe", &PyStateSpace::describe, "Structured ModelDescription (CIP-001E).")
      .def("__str__", &PyStateSpace::to_string)
      .def("__repr__", &PyStateSpace::to_string)
      .def_property_readonly("n", &PyStateSpace::n)
      .def_property_readonly("input_dim", &PyStateSpace::input_dim)
      .def_property_readonly("output_dim", &PyStateSpace::output_dim)
      .def_property_readonly("kernel_type", &PyStateSpace::kernel_type);

  m.def(
      "kern_K",
      &kern_K,
      py::arg("parts"),
      py::arg("X"),
      py::arg("X2") = py::none(),
      "Evaluate covariance K(X) or K(X, X2) from a gpc.kern parts list.\n\n"
      "Builds a temporary CCmpndKern (no GP / likelihood). Used by Kern.K.");
  m.def(
      "kern_param_tree",
      &kern_param_tree,
      py::arg("parts"),
      py::arg("X"),
      "CIP-005F: snapshot CParamNode / CParamLeaf / flattenParamTree for a parts list.");
  m.def(
      "kern_unflatten_param_tree",
      &kern_unflatten_param_tree,
      py::arg("parts"),
      py::arg("X"),
      py::arg("vector"),
      "CIP-005F: unflattenParamTree on a temporary kernel, then snapshot.");
  m.def(
      "kern_grad_params",
      &kern_grad_params,
      py::arg("parts"),
      py::arg("X"),
      py::arg("X2"),
      py::arg("cov"),
      "Gradient of sum(cov * K(X, X2)) with respect to kernel parameters (1 x P).\n\n"
      "Builds a temporary CCmpndKern from a gpc.kern parts list. Used by Kern._grad_params.");
  m.def(
      "kern_sde",
      &kern_sde,
      py::arg("parts"),
      "Export continuous-time SDE matrices (F, L, Qc, H, Pinf, P0, dF, dQc, dPinf, dP0).\n\n"
      "Builds a temporary CKern from a gpc.kern.sde_* parts list. Used by Kern.sde().");

  // CIP-004D: C++ CDist evaluation helpers for gpc.priors.
  m.def(
      "prior_lnpdf",
      [](const std::string& spec, const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
        std::unique_ptr<CDist> d(priorFromSpec(spec));
        auto buf = x.request();
        py::array_t<double> out(buf.shape);
        auto obuf = out.request();
        const double* src = static_cast<const double*>(buf.ptr);
        double* dst = static_cast<double*>(obuf.ptr);
        for(py::ssize_t i = 0; i < buf.size; i++)
          dst[i] = d->logProb(src[i]);
        return out;
      },
      py::arg("spec"),
      py::arg("x"),
      "Evaluate C++ CDist::logProb elementwise for a prior spec (CIP-004D).");

  m.def(
      "prior_lnpdf_grad",
      [](const std::string& spec, const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
        std::unique_ptr<CDist> d(priorFromSpec(spec));
        auto buf = x.request();
        py::array_t<double> out(buf.shape);
        auto obuf = out.request();
        const double* src = static_cast<const double*>(buf.ptr);
        double* dst = static_cast<double*>(obuf.ptr);
        for(py::ssize_t i = 0; i < buf.size; i++)
          dst[i] = d->getGradInput(src[i]);
        return out;
      },
      py::arg("spec"),
      py::arg("x"),
      "Evaluate C++ CDist::getGradInput elementwise for a prior spec (CIP-004D).");

  m.def(
      "mvgaussian_lnpdf",
      [](const py::array_t<double, py::array::c_style | py::array::forcecast>& mu,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& var,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
        auto mb = mu.request();
        auto vb = var.request();
        auto xb = x.request();
        unsigned int d = static_cast<unsigned int>(mb.size);
        CMatrix M(d, 1), V(d, d), X(d, 1);
        const double* mp = static_cast<const double*>(mb.ptr);
        const double* vp = static_cast<const double*>(vb.ptr);
        const double* xp = static_cast<const double*>(xb.ptr);
        for(unsigned int i = 0; i < d; i++) {
          M.setVal(mp[i], i, 0);
          X.setVal(xp[i], i, 0);
          for(unsigned int j = 0; j < d; j++)
            V.setVal(vp[i * d + j], i, j);
        }
        CMvGaussianDist dist(M, V);
        return dist.logProb(X);
      },
      py::arg("mu"),
      py::arg("var"),
      py::arg("x"),
      "Evaluate C++ CMvGaussianDist::logProb (CIP-004D).");

  m.def(
      "mvgaussian_lnpdf_grad",
      [](const py::array_t<double, py::array::c_style | py::array::forcecast>& mu,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& var,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& x) {
        auto mb = mu.request();
        auto vb = var.request();
        auto xb = x.request();
        unsigned int d = static_cast<unsigned int>(mb.size);
        CMatrix M(d, 1), V(d, d), X(d, 1), G(d, 1);
        const double* mp = static_cast<const double*>(mb.ptr);
        const double* vp = static_cast<const double*>(vb.ptr);
        const double* xp = static_cast<const double*>(xb.ptr);
        for(unsigned int i = 0; i < d; i++) {
          M.setVal(mp[i], i, 0);
          X.setVal(xp[i], i, 0);
          for(unsigned int j = 0; j < d; j++)
            V.setVal(vp[i * d + j], i, j);
        }
        CMvGaussianDist dist(M, V);
        dist.getGradInputs(G, X);
        py::array_t<double> out(d);
        auto ob = out.request();
        double* op = static_cast<double*>(ob.ptr);
        for(unsigned int i = 0; i < d; i++)
          op[i] = G.getVal(i, 0);
        return out;
      },
      py::arg("mu"),
      py::arg("var"),
      py::arg("x"),
      "Evaluate C++ CMvGaussianDist::getGradInputs (CIP-004D).");
}
