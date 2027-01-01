/* CIP-0071: pybind11 façade for CSvm. */
#include "wrap_svm.h"

#include <sstream>

#include <pybind11/stl.h>

#include "matrix_numpy.h"
#include "wrap_gp.h"

PySvm::PySvm(Array X, Array y, py::object kernel, double C)
{
  const CMatrix Xm = matrixFromNumpy(X);
  const CMatrix ym = matrixFromNumpy(y);
  const std::unique_ptr<CCmpndKern> kern = compoundKernFromParts(kernel, Xm);
  svm = std::make_unique<CSvm>(Xm, ym, *kern, C);
}

PySvm::PySvm(const std::string& path) : svm(std::make_unique<CSvm>())
{
  svm->fromFile(path);
}

void PySvm::fit(double tol, double cacheMb, bool shrinking)
{
  CSvmOptions options;
  options.tol = tol;
  options.cacheMb = cacheMb;
  options.shrinking = shrinking;
  svm->fit(options);
}

py::array_t<double> PySvm::decision_function(Array Xtest) const
{
  const CMatrix Xt = matrixFromNumpy(Xtest);
  CMatrix f(Xt.getRows(), 1);
  svm->out(f, Xt);
  return matrixToNumpy(f);
}

py::array_t<double> PySvm::dual_coef() const
{
  return matrixToNumpy(svm->getDualCoef());
}

py::array_t<double> PySvm::support_vectors() const
{
  return matrixToNumpy(svm->getSupportVectors());
}

void PySvm::save(const std::string& path) const
{
  svm->toFile(path);
}

std::string PySvm::display() const
{
  std::ostringstream os;
  svm->display(os);
  return os.str();
}

void bind_svm(py::module_& m)
{
  py::class_<PySvm>(m, "SVM", "CIP-0071: support vector machine over CSvm.")
      .def(py::init<PySvm::Array, PySvm::Array, py::object, double>(),
           py::arg("X"), py::arg("y"), py::arg("kernel"), py::arg("C"))
      .def_static("load", [](const std::string& path) { return std::make_unique<PySvm>(path); },
                  py::arg("path"))
      .def("save", &PySvm::save, py::arg("path"))
      .def("fit", &PySvm::fit, py::arg("tol"), py::arg("cache_mb"), py::arg("shrinking"))
      .def("decision_function", &PySvm::decision_function, py::arg("Xtest"))
      .def("display", &PySvm::display)
      .def_property_readonly("support", [](const PySvm& s) { return s.model().getSupportIndices(); })
      .def_property_readonly("support_vectors", &PySvm::support_vectors)
      .def_property_readonly("dual_coef", &PySvm::dual_coef)
      .def_property_readonly("intercept", [](const PySvm& s) { return s.model().getBias(); })
      .def_property_readonly("dual_objective", [](const PySvm& s) { return s.model().getDualObjective(); })
      .def_property_readonly("iterations", [](const PySvm& s) { return s.model().getNumIterations(); })
      .def_property_readonly("fitted", [](const PySvm& s) { return s.model().isFitted(); })
      .def_property_readonly("converged", [](const PySvm& s) { return s.model().isConverged(); })
      .def_property_readonly("C", [](const PySvm& s) { return s.model().getC(); })
      .def_property_readonly("negative_label", [](const PySvm& s) { return s.model().getNegativeLabel(); })
      .def_property_readonly("positive_label", [](const PySvm& s) { return s.model().getPositiveLabel(); })
      .def_property_readonly("n", [](const PySvm& s) { return s.model().getNumData(); })
      .def_property_readonly("input_dim", [](const PySvm& s) { return s.model().getInputDim(); });
}
