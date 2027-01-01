/* CIP-005E: thin pybind11 façade for CIvm (IVM active-set GP classifier). */
#ifndef GPC_PYTHON_WRAP_IVM_H
#define GPC_PYTHON_WRAP_IVM_H

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// CIvm.h and CGplvm.h both define NULOW at file scope; include CIvm.h only in
// wrap_ivm.cpp to avoid a one-definition-rule violation when module.cpp
// includes both wrap_gplvm.h and wrap_ivm.h in the same translation unit.
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"

// CIvm is forward-declared here; its full definition lives in CIvm.h which is
// included only in wrap_ivm.cpp to avoid a NULOW ODR clash with CGplvm.h.
class CIvm;

namespace py = pybind11;

// Python wrapper for CIvm: ADF / IVM greedy active-set GP classifier.
class PyIvm
{
public:
  // kernel: "rbf" (default), "mlp", or "linear".
  // select_crit: "entropy" (default), "random", "expected" (CIP-0072).
  PyIvm(py::array_t<double, py::array::c_style | py::array::forcecast> X,
        py::array_t<double, py::array::c_style | py::array::forcecast> Y,
        const std::string& kernel = "rbf",
        unsigned int num_active = 10,
        const std::string& select_crit = "entropy",
        int verbosity = 0);

  // Destructor is out-of-line so ~unique_ptr<CIvm> resolves in the .cpp where
  // CIvm.h is included (avoiding the NULOW ODR clash with CGplvm.h).
  ~PyIvm();

  void select_points();
  void optimize(unsigned int kern_iters = 100, unsigned int noise_iters = 100);

  // predict_proba: squashed latent; predict_noiseless: latent mean/var.
  py::array_t<double> predict_proba(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int num_active() const { return numActive; }
  const std::string& kernel_type() const { return kernelType; }

private:
  CMatrix X;
  CMatrix Y;
  unsigned int numActive;
  std::string kernelType;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CProbitNoise> noise;
  std::unique_ptr<CIvm> model;
};

void bind_ivm(py::module_& m);

#endif /* GPC_PYTHON_WRAP_IVM_H */
