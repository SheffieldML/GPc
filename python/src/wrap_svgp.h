/* CIP-002A Phase 5: thin pybind façade for CSvgp (gpc.models.CSvgp).
   Distinct from gpc.models.SVGP (CIP-004C alias of SparseGPRegression). */
#ifndef GPC_PYTHON_WRAP_SVGP_H
#define GPC_PYTHON_WRAP_SVGP_H

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "CAdam.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CSvgp.h"
#include "CSvgpStart.h"

namespace py = pybind11;

class PyCSvgp
{
public:
  PyCSvgp(py::array_t<double, py::array::c_style | py::array::forcecast> X,
          py::array_t<double, py::array::c_style | py::array::forcecast> Y,
          py::array_t<double, py::array::c_style | py::array::forcecast> Z,
          double beta = 100.0,
          const std::string& kernel = "rbf",
          const std::string& inducing = "points",
          int verbosity = 0,
          const std::string& natgrad_linalg = "gram",
          const std::string& start = "none",
          unsigned int subset_size = 1000,
          double inducing_tol = 0.0,
          double jitter_start = 1e-6,
          uint64_t start_seed = 0);

  void optimize(unsigned int iters = 100,
                int batch_size = -1,
                double adam_lr = 1e-2,
                double natgrad_gamma = 0.5,
                uint64_t seed = 0,
                bool messages = false,
                double natgrad_gamma_final = 0.0,
                bool fix_inducing = false);

  py::dict param_tree() const;
  double elbo() const;
  double objective() const { return -elbo(); }

  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;

  void save(const std::string& path) const;
  void load(const std::string& path);

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int output_dim() const { return Y.getCols(); }
  unsigned int num_inducing() const { return Z.getRows(); }
  const std::string& kernel_type() const { return kernelType; }
  double beta() const { return model->getBeta(); }
  py::array_t<double> inducing_points() const;
  double lengthscale() const { return kernLengthscale(*model->getKern()); }
  double jitter_start() const { return model->getJitterStart(); }
  void set_jitter_start(double rel) { model->setJitterStart(rel); }
  std::string natgrad_linalg() const;
  void set_natgrad_linalg(const std::string& mode);

private:
  CMatrix X;
  CMatrix Y;
  CMatrix Z;
  std::string kernelType;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CSvgp> model;
};

void bind_svgp(py::module_& m);

#endif
