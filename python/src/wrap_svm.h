/* CIP-0071: pybind11 façade for CSvm. */
#ifndef GPC_PYTHON_WRAP_SVM_H
#define GPC_PYTHON_WRAP_SVM_H

#include <memory>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "CSvm.h"

namespace py = pybind11;

// Arrays cross as N x 1 matrices; gpc.models.SVM gives them their public shapes.
class PySvm
{
public:
  using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
  // kernel: parts list from gpc.kern to_parts().
  PySvm(Array X, Array y, py::object kernel, double C);
  // A saved model: predicts, but cannot be refitted.
  explicit PySvm(const std::string& path);

  void fit(double tol, double cacheMb, bool shrinking);
  py::array_t<double> decision_function(Array Xtest) const;
  py::array_t<double> dual_coef() const;
  py::array_t<double> support_vectors() const;
  void save(const std::string& path) const;
  std::string display() const;
  const CSvm& model() const { return *svm; }

private:
  std::unique_ptr<CSvm> svm;
};

void bind_svm(py::module_& m);

#endif /* GPC_PYTHON_WRAP_SVM_H */
