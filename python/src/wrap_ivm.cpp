/* CIP-005E: pybind11 implementation for PyIvm (IVM active-set GP classifier). */
// CIvm.h is included here (not in wrap_ivm.h) to avoid the NULOW ODR clash
// with CGplvm.h when both are included in the same translation unit.
#include "CIvm.h"
#include "wrap_ivm.h"

#include <cmath>
#include <stdexcept>

#include <pybind11/stl.h>

#include "CKern.h"
#include "CMatrix.h"
#include "matrix_numpy.h"
#include "ndlexceptions.h"

namespace {

std::unique_ptr<CCmpndKern> makeIvmKern(const std::string& kernel, const CMatrix& X)
{
  auto kern = std::make_unique<CCmpndKern>(X);
  const std::string kl = [&] {
    std::string s = kernel;
    for(char& c : s)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
  }();
  if(kl == "rbf" || kl == "eq" || kl == "expquad")
  {
    CRbfKern rbf(X);
    kern->addKern(&rbf);
  }
  else if(kl == "mlp")
  {
    CMlpKern mlp(X);
    mlp.setByPath("variance", 1.0); // GPy units (CIP-0070)
    kern->addKern(&mlp);
  }
  else if(kl == "linear" || kl == "lin")
  {
    CLinKern lin(X);
    kern->addKern(&lin);
  }
  else
  {
    throw ndlexceptions::Error(
        "PyIvm: unknown kernel '" + kernel + "'. Use 'rbf', 'mlp', or 'linear'.");
  }
  CWhiteKern white(X);
  kern->addKern(&white);
  return kern;
}

int parseCrit(const std::string& crit)
{
  if(crit == "entropy")
    return CIvm::ENTROPY;
  if(crit == "random")
    return CIvm::RANDOM;
  if(crit == "expected")
    return CIvm::EXPECTED;
  throw ndlexceptions::Error(
      "PyIvm: unknown select_crit '" + crit + "'. Use 'entropy', 'random' or 'expected'.");
}

} // namespace

PyIvm::PyIvm(py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
             py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
             const std::string& kernel,
             unsigned int num_active_in,
             const std::string& select_crit,
             int verbosity)
    : X(matrixFromNumpy(Xin))
    , Y(matrixFromNumpy(Yin))
    , numActive(num_active_in)
    , kernelType(kernel)
{
  if(Y.getCols() != 1)
    throw ndlexceptions::Error("PyIvm: Y must be N×1 (binary labels).");
  if(numActive == 0 || numActive > X.getRows())
    numActive = std::min(10u, X.getRows());

  kern = makeIvmKern(kernel, X);
  noise = std::make_unique<CProbitNoise>(&Y);
  noise->setGpyMode(true);

  model = std::make_unique<CIvm>(
      &X, &Y,
      kern.get(), noise.get(),
      parseCrit(select_crit),
      numActive,
      verbosity);
}

// Defined out-of-line so the compiler sees the full CIvm definition here,
// not in module.cpp where CIvm.h is not included.
PyIvm::~PyIvm() = default;

void PyIvm::select_points()
{
  model->selectPoints();
}

void PyIvm::optimize(unsigned int kern_iters, unsigned int noise_iters)
{
  model->optimise(15, kern_iters, noise_iters);
}

py::array_t<double> PyIvm::predict_proba(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  const unsigned int nt = Xt.getRows();
  const unsigned int od = model->getOutputDim();
  CMatrix mu(nt, od);
  CMatrix var(nt, od);
  model->latentMeanVar(mu, var, Xt);
  CMatrix prob(nt, 1);
  for(unsigned int i = 0; i < nt; i++)
  {
    const double m = mu.getVal(i, 0);
    const double v = std::max(var.getVal(i, 0), 0.0);
    // Probit integral: Phi(m / sqrt(1 + v))
    const double z = m / std::sqrt(1.0 + v);
    prob.setVal(0.5 * (1.0 + std::erf(z / std::sqrt(2.0))), i, 0);
  }
  return matrixToNumpy(prob);
}

std::pair<py::array_t<double>, py::array_t<double>> PyIvm::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  const unsigned int nt = Xt.getRows();
  const unsigned int od = model->getOutputDim();
  CMatrix mu(nt, od);
  CMatrix var(nt, od);
  model->latentMeanVar(mu, var, Xt);
  return {matrixToNumpy(mu), matrixToNumpy(var)};
}

void bind_ivm(py::module_& m)
{
  py::class_<PyIvm>(m, "IVM",
      "CIP-005E: Informative Vector Machine (IVM) active-set GP classifier.\n"
      "Wraps CIvm: greedy active-set selection via entropy, expected entropy or random\n"
      "criterion.")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    const std::string&,
                    unsigned int,
                    const std::string&,
                    int>(),
           py::arg("X"),
           py::arg("Y"),
           py::arg("kernel") = "rbf",
           py::arg("num_active") = 10u,
           py::arg("select_crit") = "entropy",
           py::arg("verbosity") = 0,
           "Construct an IVM model.\n\n"
           "Parameters\n----------\n"
           "X : array (N, Q)\n"
           "Y : array (N, 1) with labels in {0,1} or {-1,1}\n"
           "kernel : 'rbf' | 'mlp' | 'linear'\n"
           "num_active : size of the active set (M)\n"
           "select_crit : 'entropy' | 'random' | 'expected'\n"
           "verbosity : 0 = silent")
      .def("select_points", &PyIvm::select_points,
           "Run the greedy active-set selection up to num_active points.")
      .def("optimize", &PyIvm::optimize,
           py::arg("kern_iters") = 100,
           py::arg("noise_iters") = 100,
           "Select active set and optimise kernel + noise parameters.")
      .def("predict_proba", &PyIvm::predict_proba,
           py::arg("Xtest"),
           "Return class probability P(y=1 | X*) via probit squash of latent posterior.")
      .def("predict_noiseless", &PyIvm::predict_noiseless,
           py::arg("Xtest"),
           "Return (mean, var) of the latent posterior at test points.")
      .def_property_readonly("n", &PyIvm::n, "Number of training points.")
      .def_property_readonly("input_dim", &PyIvm::input_dim, "Input dimensionality.")
      .def_property_readonly("num_active", &PyIvm::num_active,
                             "Active set size (M).")
      .def_property_readonly("kernel_type", &PyIvm::kernel_type,
                             "Kernel name string passed at construction.");
}
