#ifndef GPC_PYTHON_WRAP_GP_H
#define GPC_PYTHON_WRAP_GP_H

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CModelDescription.h"
#include "CNoise.h"
#include "COptimisable.h"
#include "CStateSpace.h"

namespace py = pybind11;

// The compound kernel described by a gpc.kern parts list, for inputs like X.
// Does not call updateX, which stores all N x N distances.
std::unique_ptr<CCmpndKern> compoundKernFromParts(const py::object& parts, const CMatrix& X);

// Owns data + kernel + noise + model for FTC regression (CIP-001D / CIP-003A).
class PyGPRegression
{
public:
  PyGPRegression(py::array_t<double, py::array::c_style | py::array::forcecast> X,
                 py::array_t<double, py::array::c_style | py::array::forcecast> Y,
                 py::object kernel = py::str("rbf"),
                 int verbosity = 0,
                 unsigned int arccos_order = 0,
                 py::object likelihood = py::str("gaussian"),
                 const std::string& inference = "exact",
                 py::object mean_function = py::none());

  void set_by_path(const std::string& path, double val);
  double get_by_path(const std::string& path) const;
  std::vector<std::string> param_paths() const;
  // CIP-005F Phase C: GPy ParameterTree snapshot of the live kernel + opt vector.
  py::dict param_tree() const;
  py::array_t<double> opt_params() const;
  void set_opt_params(py::array_t<double, py::array::c_style | py::array::forcecast> values);
  std::vector<std::string> opt_param_names() const;
  py::dict parameter_gradients() const;
  py::array_t<double> log_likelihood_gradient() const;
  // CIP-003B: access for the sampling bindings.
  CGp& gp() { return *model; }

  void optimize(unsigned int iters = 100,
                bool messages = false,
                py::object callback = py::none());
  double objective() const;
  // CIP-0016: opt in to K + white + sigma^2 I (GPy semantics); see CGp.
  void set_allow_white_and_noise(bool val);
  bool allow_white_and_noise() const;

  // CIP-0031: predict → predictiveMeanVar (y_*); predict_noiseless → latent (f_*).
  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;

  std::string to_string() const;
  ModelDescription describe() const;

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int output_dim() const { return Y.getCols(); }
  const std::string& kernel_type() const { return kernelType; }
  const std::string& likelihood_type() const { return likelihoodType; }
  const std::string& inference() const { return inferenceType; }
  std::string approx() const { return "ftc"; }

private:
  CMatrix X;
  CMatrix Y;
  std::string kernelType;
  std::string likelihoodType;
  std::string inferenceType;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CNoise> noise;
  std::unique_ptr<CGp> model;
};

// CIP-0033 Phase D: FTC Bernoulli–probit classification (EP or Laplace).
class PyGPClassification
{
public:
  PyGPClassification(py::array_t<double, py::array::c_style | py::array::forcecast> X,
                     py::array_t<double, py::array::c_style | py::array::forcecast> Y,
                     py::object kernel = py::str("rbf"),
                     const std::string& inference = "ep",
                     int verbosity = 0,
                     py::object mean_function = py::none());

  void set_by_path(const std::string& path, double val);
  double get_by_path(const std::string& path) const;
  std::vector<std::string> param_paths() const;
  CGp& gp() { return *model; }

  void optimize(unsigned int iters = 100,
                bool messages = false,
                py::object callback = py::none());
  double objective() const;

  // CIP-0036 / GPy: predict and predict_noiseless → latent f_* mean/var.
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
  {
    return predict_noiseless(Xtest);
  }
  // Class probability P(y=1); GPy name predictive_probabilities is an alias.
  py::array_t<double> predict_proba(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  py::array_t<double> predictive_probabilities(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
  {
    return predict_proba(Xtest);
  }

  std::string to_string() const;
  ModelDescription describe() const;

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int output_dim() const { return Y.getCols(); }
  const std::string& kernel_type() const { return kernelType; }
  const std::string& inference() const { return inferenceType; }
  std::string approx() const { return "ftc"; }

  // CIP-005C Wave 2: EP knobs (GPy EP eta / delta / power).
  void set_ep_eta(double eta) { if(model) model->setEpEta(eta); }
  void set_ep_delta(double delta) { if(model) model->setEpDelta(delta); }
  double ep_eta() const { return model ? model->getEpEta() : 1.0; }
  double ep_delta() const { return model ? model->getEpDelta() : 1.0; }

  // CIP-005C Wave 2: Laplace Newton solver knobs.
  void set_laplace_tol(double t) { if(model) model->setLaplaceTol(t); }
  void set_laplace_jitter(double j) { if(model) model->setLaplaceJitter(j); }
  void set_laplace_max_iters(unsigned int n) { if(model) model->setLaplaceMaxIters(n); }
  double laplace_tol() const { return model ? model->getLaplaceTol() : 1e-4; }
  double laplace_jitter() const { return model ? model->getLaplaceJitter() : 1e-6; }
  unsigned int laplace_max_iters() const { return model ? model->getLaplaceMaxIters() : 30; }

private:
  CMatrix X;
  CMatrix Y;
  std::string kernelType;
  std::string inferenceType;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CProbitNoise> noise;
  std::unique_ptr<CGp> model;
};

// Sparse DTCVAR / FITC / DTC regression (CIP-001D Phase C / F; CIP-0028 weight-space).
class PySparseGPRegression
{
public:
  PySparseGPRegression(
      py::array_t<double, py::array::c_style | py::array::forcecast> X,
      py::array_t<double, py::array::c_style | py::array::forcecast> Y,
      py::array_t<double, py::array::c_style | py::array::forcecast> Z,
      const std::string& approx = "dtcvar",
      py::object inducing_fixed = py::none(),
      int verbosity = 0,
      py::object kernel = py::str("rbf"),
      const std::string& inducing = "points",
      py::object window_width = py::float_(-1.0),
      unsigned int arccos_order = 0,
      bool learn_window_width = false,
      bool learn_window_widths = false,
      const std::string& sparse_linalg = "stable",
      bool odd_parity = false,
      double alpha = 0.5,
      py::object mean_function = py::none());

  double pep_alpha() const { return model ? model->getPepAlpha() : 0.5; }
  void set_pep_alpha(double a) { if(model) model->setPepAlpha(a); }

  // CIP-005D: enable/disable EP inference (DTC approximation only).
  void set_ep_inference(bool ep);
  bool ep_inference() const { return epInference; }
  void set_ep_eta(double eta) { if(model) model->setEpEta(eta); }
  void set_ep_delta(double delta) { if(model) model->setEpDelta(delta); }
  double ep_eta() const { return model ? model->getEpEta() : 1.0; }
  double ep_delta() const { return model ? model->getEpDelta() : 1.0; }

  std::vector<std::string> hermite_warnings() const
  {
    return model ? model->hermiteWarnings() : std::vector<std::string>();
  }

  void set_by_path(const std::string& path, double val);
  double get_by_path(const std::string& path) const;
  std::vector<std::string> param_paths() const;
  // CIP-003B: access for the sampling bindings.
  CGp& gp() { return *model; }

  void optimize(unsigned int iters = 100,
                bool messages = false,
                py::object callback = py::none());
  double objective() const;

  // CIP-0031: predict → predictiveMeanVar (y_*); predict_noiseless → latent (f_*).
  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;

  std::string to_string() const;
  ModelDescription describe() const;

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int output_dim() const { return Y.getCols(); }
  unsigned int num_inducing() const { return numActive; }
  std::string approx() const { return approxType; }
  std::string sparse_linalg() const;
  void set_sparse_linalg(const std::string& mode);
  const std::string& kernel_type() const { return kernelType; }
  const std::string& inducing_type() const { return inducingType; }
  bool inducing_fixed() const { return inducingFixed; }
  bool learn_window_width() const { return learnWindowWidth && !learnWindowWidths; }
  bool learn_window_widths() const { return learnWindowWidths; }
  bool odd_parity() const { return oddParity; }
  double window_width() const;
  py::array_t<double> window_widths() const;
  py::array_t<double> inducing_inputs() const;
  py::array_t<double> inducing_windows() const;
  py::dict redundancy_report(unsigned int top_n = 5,
                             double overlap_thresh = 0.98,
                             double cond_thresh = 1e5) const;
  // CIP-0046 Phase 1 baseline: select the driver used by optimize() ("scg", "lbfgs", "conjgrad", "graddesc").
  void set_optimiser(const std::string& name);
  std::string get_optimiser() const;
  // CIP-0046 Phase 1/2: full optimiser vector (kernel, noise, beta, windows) for exact snapshots.
  py::dict param_tree() const;
  unsigned int opt_num_params() const;
  py::array_t<double> opt_params() const;
  void set_opt_params(py::array_t<double, py::array::c_style | py::array::forcecast> v);
  std::vector<std::string> opt_param_names() const;
  py::dict parameter_gradients() const;
  py::array_t<double> log_likelihood_gradient() const;
  py::array_t<double> raw_opt_params() const;
  void set_raw_opt_params(py::array_t<double, py::array::c_style | py::array::forcecast> v);
  // CIP-0046 Phase 2: overwrite one weight-space window unit (direction, offset, width) through the
  // optimiser vector, so the K_uu cache is refreshed exactly as in optimisation.
  void set_window_unit(unsigned int j,
                       py::array_t<double, py::array::c_style | py::array::forcecast> dir,
                       double a, double s);

private:
  CMatrix X;
  CMatrix Y;
  CMatrix Z;
  unsigned int numActive = 0;
  std::string approxType;
  std::string kernelType;
  std::string inducingType;
  bool inducingFixed;
  bool learnWindowWidth;
  bool learnWindowWidths;
  bool oddParity;
  bool epInference = false;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CGaussianNoise> noise;
  std::unique_ptr<CGp> model;
};

// CIP-004B Phase 4: continuous-discrete Kalman / RTS state-space GP (GPy StateSpace).
class PyStateSpace
{
public:
  PyStateSpace(py::array_t<double, py::array::c_style | py::array::forcecast> X,
               py::array_t<double, py::array::c_style | py::array::forcecast> Y,
               py::object kernel,
               double noise_variance = 1.0,
               int verbosity = 0);

  void set_by_path(const std::string& path, double val);
  double get_by_path(const std::string& path) const;
  std::vector<std::string> param_paths() const;

  void optimize(unsigned int iters = 100,
                bool messages = false,
                py::object callback = py::none());
  double log_likelihood() const;
  double objective() const;
  py::array_t<double> opt_params() const;
  void set_opt_params(py::array_t<double, py::array::c_style | py::array::forcecast> values);
  std::vector<std::string> opt_param_names() const;
  // Analytic ∂ log p(y|θ) / ∂θ in optimiser (transformed) parameter order.
  py::array_t<double> log_likelihood_gradient() const;

  double get_noise_variance() const;
  void set_noise_variance(double v);

  // GPy StateSpace.predict includes observation noise; predict_noiseless is latent.
  std::pair<py::array_t<double>, py::array_t<double>> predict(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest,
      bool include_observation_noise = true) const;
  std::pair<py::array_t<double>, py::array_t<double>> predict_noiseless(
      py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const;
  std::pair<py::array_t<double>, py::array_t<double>> posterior_mean_var() const;

  ModelDescription describe() const;
  std::string to_string() const;

  unsigned int n() const { return X.getRows(); }
  unsigned int input_dim() const { return X.getCols(); }
  unsigned int output_dim() const { return Y.getCols(); }
  const std::string& kernel_type() const { return kernelType; }

private:
  CMatrix X;
  CMatrix Y;
  std::string kernelType;
  std::unique_ptr<CKern> kern;
  std::unique_ptr<CStateSpace> model;
};

void bind_gp(py::module_& m);

#endif /* GPC_PYTHON_WRAP_GP_H */
