#include "wrap_interchange.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <vector>

#include "CInterchange.h"
#include "CJson.h"
#include "matrix_numpy.h"

namespace {

// A model built from a gp-scuderia JSON document by CInterchange. All format
// mappings (ARD split, noise, refusals) live in C++; Python only passes JSON.
class PyInterchangeModel
{
public:
  explicit PyInterchangeModel(const std::string& json)
      : impl(CInterchange::fromJson(CJson::parse(json)))
  {
  }

  double objective() const { return -impl->logLikelihood(); }
  std::string to_json() const { return impl->toJson().dump(); }
  void set_allow_white_and_noise(bool v) { impl->gp().setAllowWhiteAndLikelihoodNoise(v); }
  bool allow_white_and_noise() const { return impl->gp().isAllowWhiteAndLikelihoodNoise(); }
  void set_by_path(const std::string& p, double v) { impl->gp().setByPath(p, v); }
  double get_by_path(const std::string& p) const { return impl->gp().getByPath(p); }
  std::vector<std::string> param_paths() const { return impl->gp().paramPaths(); }

  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xnew) const
  {
    CMatrix Xn = matrixFromNumpy(Xnew);
    std::vector<double> mean, var;
    impl->predict(Xn, mean, var);
    py::array_t<double> m(mean.size()), v(var.size());
    std::copy(mean.begin(), mean.end(), m.mutable_data());
    std::copy(var.begin(), var.end(), v.mutable_data());
    return {m, v};
  }

  std::pair<py::array_t<double>, py::array_t<double>> predict_latent(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xnew) const
  {
    CMatrix Xn = matrixFromNumpy(Xnew);
    std::vector<double> mu, var;
    impl->predictLatent(Xn, mu, var);
    py::array_t<double> m(mu.size()), v(var.size());
    std::copy(mu.begin(), mu.end(), m.mutable_data());
    std::copy(var.begin(), var.end(), v.mutable_data());
    return {m, v};
  }
  bool is_laplace() const { return impl->isLaplace(); }

private:
  std::unique_ptr<CInterchange> impl;
};


// Bayesian GP-LVM (models.bayesian_gplvm) built by CInterchangeLatent.
class PyInterchangeLatentModel
{
public:
  explicit PyInterchangeLatentModel(const std::string& json)
      : impl(CInterchangeLatent::fromJson(CJson::parse(json)))
  {
  }

  std::string to_json() const { return impl->toJson().dump(); }

  py::dict bound() const
  {
    py::dict out;
    out["bound_without_kl"] = impl->boundWithoutKl();
    out["kl"] = impl->kl();
    return out;
  }

  py::dict psi() const
  {
    CMatrix psi0, psi1, psi2;
    impl->psi(psi0, psi1, psi2);
    py::dict out;
    out["psi0"] = matrixToNumpy(psi0);
    out["psi1"] = matrixToNumpy(psi1);
    out["psi2"] = matrixToNumpy(psi2);
    return out;
  }

private:
  std::unique_ptr<CInterchangeLatent> impl;
};

// A CIP-0008 deep GP built from a models.deep_gp document. Exposes the same
// objective/predict surface as the GP model so the Python reference is shared.
class PyInterchangeDeepModel
{
public:
  explicit PyInterchangeDeepModel(const std::string& json)
      : impl(CInterchangeDeep::fromJson(CJson::parse(json)))
  {
  }

  double objective() { return -impl->elbo(); }
  bool is_laplace() const { return false; }

  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xnew)
  {
    CMatrix Xn = matrixFromNumpy(Xnew);
    std::vector<double> mean, var;
    impl->predict(Xn, mean, var, true);
    py::array_t<double> m(mean.size()), v(var.size());
    std::copy(mean.begin(), mean.end(), m.mutable_data());
    std::copy(var.begin(), var.end(), v.mutable_data());
    return {m, v};
  }

  std::vector<double> kernel_params(unsigned int ell) const { return impl->kernelParams(ell); }

  void set_frozen_eps(py::array_t<double, py::array::c_style | py::array::forcecast> eps)
  {
    impl->setFrozenEps(matrixFromNumpy(eps));
  }

private:
  std::unique_ptr<CInterchangeDeep> impl;
};

}  // namespace

void bind_interchange(py::module_& m)
{
  py::class_<PyInterchangeModel>(m, "InterchangeModel",
      "GP model built from an interchange JSON document by the C++ CInterchange.")
      .def(py::init<const std::string&>(), py::arg("json"))
      .def("objective", &PyInterchangeModel::objective)
      .def("to_json", &PyInterchangeModel::to_json)
      .def("predict", &PyInterchangeModel::predict, py::arg("Xnew"))
      .def("predict_latent", &PyInterchangeModel::predict_latent, py::arg("Xnew"))
      .def("is_laplace", &PyInterchangeModel::is_laplace)
      .def("set_allow_white_and_noise", &PyInterchangeModel::set_allow_white_and_noise)
      .def("allow_white_and_noise", &PyInterchangeModel::allow_white_and_noise)
      .def("set_by_path", &PyInterchangeModel::set_by_path)
      .def("get_by_path", &PyInterchangeModel::get_by_path)
      .def("param_paths", &PyInterchangeModel::param_paths);

  py::class_<PyInterchangeLatentModel>(m, "InterchangeLatentModel",
      "Bayesian GP-LVM built from an interchange JSON document by CInterchangeLatent.")
      .def(py::init<const std::string&>(), py::arg("json"))
      .def("to_json", &PyInterchangeLatentModel::to_json)
      .def("bound", &PyInterchangeLatentModel::bound)
      .def("psi", &PyInterchangeLatentModel::psi);

  py::class_<PyInterchangeDeepModel>(m, "InterchangeDeepModel",
      "Deep GP (CIP-0008 models.deep_gp) built from an interchange JSON document by CInterchangeDeep.")
      .def(py::init<const std::string&>(), py::arg("json"))
      .def("objective", &PyInterchangeDeepModel::objective)
      .def("predict", &PyInterchangeDeepModel::predict, py::arg("Xnew"))
      .def("is_laplace", &PyInterchangeDeepModel::is_laplace)
      .def("kernel_params", &PyInterchangeDeepModel::kernel_params, py::arg("layer"))
      .def("set_frozen_eps", &PyInterchangeDeepModel::set_frozen_eps, py::arg("eps"));
}
