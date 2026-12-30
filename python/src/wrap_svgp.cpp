#include "wrap_svgp.h"

#include <pybind11/stl.h>

#include "matrix_numpy.h"
#include "ndlexceptions.h"
#include "param_tree.h"
#include "ndlutil.h"

namespace {

void checkXY(const CMatrix& X, const CMatrix& Y)
{
  if(X.getRows() < 1 || Y.getRows() < 1)
    throw ndlexceptions::Error("X and Y must be non-empty");
  if(X.getRows() != Y.getRows())
    throw ndlexceptions::Error("X and Y must have the same number of rows");
}

std::unique_ptr<CCmpndKern> makeKern(const std::string& type, unsigned int din)
{
  auto cmpnd = std::make_unique<CCmpndKern>(din);
  std::unique_ptr<CKern> leaf;
  if(type == "rbf" || type == "RBF")
    leaf.reset(new CRbfKern(din));
  else if(type == "rbfard" || type == "RBFARD")
    leaf.reset(new CRbfardKern(din));
  else if(type == "matern32" || type == "Matern32")
    leaf.reset(new CMatern32Kern(din));
  else if(type == "mlp" || type == "MLP")
    leaf.reset(new CMlpKern(din));
  else
    throw ndlexceptions::Error(
        "CSvgp kernel='" + type + "' is not supported. Use rbf, rbfard, matern32, or mlp.");
  // The constructor has called setInitParam(). A second call would give the
  // ARD scales a second transform, which stays when the kernel is moved.
  leaf->setByPath("variance", 1.0); // GPy units (CIP-0070)
  cmpnd->addKern(std::move(leaf));
  std::unique_ptr<CKern> bias(new CBiasKern(din));
  cmpnd->addKern(std::move(bias));
  return cmpnd;
}

}  // namespace

PyCSvgp::PyCSvgp(py::array_t<double, py::array::c_style | py::array::forcecast> Xin,
                 py::array_t<double, py::array::c_style | py::array::forcecast> Yin,
                 py::array_t<double, py::array::c_style | py::array::forcecast> Zin,
                 double beta,
                 const std::string& kernel,
                 const std::string& inducing,
                 int verbosity,
                 const std::string& natgrad_linalg,
                 const std::string& start,
                 unsigned int subset_size,
                 double inducing_tol,
                 double jitter_start,
                 uint64_t start_seed)
  : X(matrixFromNumpy(Xin)),
    Y(matrixFromNumpy(Yin)),
    Z(matrixFromNumpy(Zin)),
    kernelType(kernel)
{
  checkXY(X, Y);
  if(!(beta > 0.0))
    throw ndlexceptions::Error("beta must be positive");
  if(Z.getRows() < 1)
    throw ndlexceptions::Error("Z must have at least one inducing row");
  if(Z.getCols() != X.getCols())
    throw ndlexceptions::Error("Z input dimension must match X");
  if(Z.getRows() > X.getRows())
    throw ndlexceptions::Error("Number of inducing points must be <= number of data");

  if(start != "none" && start != "variogram" && start != "subset")
    throw ndlexceptions::Error("start='" + start + "' is not supported. Use 'none', 'variogram' or 'subset'.");
  if(!(inducing_tol >= 0.0 && inducing_tol < 1.0))
    throw ndlexceptions::Error("inducing_tol must be in [0,1)");
  if(inducing_tol > 0.0 && inducing != "points" && inducing != "point")
    throw ndlexceptions::Error("inducing_tol needs inducing='points'");

  kern = makeKern(kernel, X.getCols());
  if(start != "none")
    beta = 1.0 / startSvgpKern(*kern, X, Y, start == "subset" ? subset_size : 0, start_seed);
  if(inducing_tol > 0.0)
  {
    const std::vector<unsigned int> rows =
        selectInducing(*kern, Z, Z.getRows(), inducing_tol, start_seed);
    CMatrix chosen(rows.size(), Z.getCols());
    for(unsigned int m = 0; m < rows.size(); m++)
      chosen.copyRowRow(m, Z, rows[m]);
    Z = chosen;
  }
  model = std::make_unique<CSvgp>(kern.get(), &X, &Y, Z, beta, verbosity);
  if(inducing != "points" && inducing != "point")
    model->setInducingType(inducing);
  set_natgrad_linalg(natgrad_linalg);
  if(jitter_start != 1e-6)
    set_jitter_start(jitter_start);
}

std::string PyCSvgp::natgrad_linalg() const
{
  return model->getNatGradLinalgMode() == CSvgp::NatGradLQ ? "lq" : "gram";
}

void PyCSvgp::set_natgrad_linalg(const std::string& mode)
{
  if(mode == "gram")
    model->setNatGradLinalgMode(CSvgp::NatGradGram);
  else if(mode == "lq")
    model->setNatGradLinalgMode(CSvgp::NatGradLQ);
  else
    throw ndlexceptions::Error(
        "natgrad_linalg='" + mode + "' is not supported. Use 'gram' (default) or 'lq'.");
}

void PyCSvgp::optimize(unsigned int iters, int batch_size, double adam_lr,
                       double natgrad_gamma, uint64_t seed, bool messages,
                       double natgrad_gamma_final, bool fix_inducing)
{
  if(iters < 1)
    throw ndlexceptions::Error("iters must be positive");
  if(!(adam_lr > 0.0))
    throw ndlexceptions::Error("adam_lr must be positive");
  if(natgrad_gamma < 0.0 || natgrad_gamma > 1.0)
    throw ndlexceptions::Error("natgrad_gamma must be in [0,1]");

  model->setInducingFixed(fix_inducing);
  model->setNatGradGamma(natgrad_gamma);
  model->setNatGradDecay(natgrad_gamma_final, natgrad_gamma_final != 0.0 ? iters : 0);
  CAdam adam(adam_lr);
  if(seed != 0)
    adam.setSeed(seed);
  if(batch_size > 0)
  {
    if(static_cast<unsigned int>(batch_size) > X.getRows())
      throw ndlexceptions::Error("batch_size must be in 1..N");
    adam.setBatchSize(static_cast<unsigned int>(batch_size));
  }
  adam.setMaxIters(iters);
  if(messages)
    model->setVerbosity(2);
  adam.maximise(*model);
}

py::array_t<double> PyCSvgp::inducing_points() const
{
  return matrixToNumpy(model->getInducingCentres());
}

py::dict PyCSvgp::param_tree() const
{
  std::vector<SnapLeaf> leaves;
  appendInducingLeaves(leaves, *model->getInducing(), false);
  if(const CMean* mean = model->getMean())
    appendMeanLeaves(leaves, *mean);
  appendKernLeaves(leaves, *model->getKern(), {}, true);
  appendNoiseLeaf(leaves, 1.0 / model->getBeta(), false);
  CMatrix opt;
  model->getOptParams(opt);
  py::array_t<double> flat(static_cast<py::ssize_t>(opt.getCols()));
  auto f = flat.mutable_unchecked<1>();
  for(unsigned int i = 0; i < opt.getCols(); i++)
    f(i) = opt.getVal(i);
  py::dict snap = treeSnapshot("svgp", leaves, flat);
  snap["opt_params"] = flat;
  return snap;
}

double PyCSvgp::elbo() const
{
  return model->elbo();
}

std::pair<py::array_t<double>, py::array_t<double>> PyCSvgp::predict(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  CMatrix mu, var;
  model->predictiveMeanVar(mu, var, Xt);
  return {matrixToNumpy(mu), matrixToNumpy(var)};
}

std::pair<py::array_t<double>, py::array_t<double>> PyCSvgp::predict_noiseless(
    py::array_t<double, py::array::c_style | py::array::forcecast> Xtest) const
{
  CMatrix Xt = matrixFromNumpy(Xtest);
  CMatrix mu, var;
  model->latentMeanVar(mu, var, Xt);
  return {matrixToNumpy(mu), matrixToNumpy(var)};
}

void PyCSvgp::save(const std::string& path) const
{
  model->toFile(path, "gpc.models.CSvgp");
}

void PyCSvgp::load(const std::string& path)
{
  model->fromFile(path);
  // fromFile owns data + kernel inside the model; sync local mirrors for properties.
  X.deepCopy(model->getX());
  Y.deepCopy(model->getY());
  Z.deepCopy(model->getInducingCentres());
  kern.reset();
}

void bind_svgp(py::module_& m)
{
  py::class_<PyCSvgp>(m, "CSvgp",
                      "Uncollapsed stochastic variational GP (CIP-002A). "
                      "Distinct from models.SVGP (CIP-004C SparseGPRegression alias).")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    double, const std::string&, const std::string&, int, const std::string&,
                    const std::string&, unsigned int, double, double, uint64_t>(),
           py::arg("X"), py::arg("Y"), py::arg("Z"),
           py::arg("beta") = 100.0,
           py::arg("kernel") = "rbf",
           py::arg("inducing") = "points",
           py::arg("verbosity") = 0,
           py::arg("natgrad_linalg") = "gram",
           py::arg("start") = "none",
           py::arg("subset_size") = 1000,
           py::arg("inducing_tol") = 0.0,
           py::arg("jitter_start") = 1e-6,
           py::arg("start_seed") = 0)
      .def("optimize", &PyCSvgp::optimize,
           py::arg("iters") = 100,
           py::arg("batch_size") = -1,
           py::arg("adam_lr") = 1e-2,
           py::arg("natgrad_gamma") = 0.5,
           py::arg("seed") = 0,
           py::arg("messages") = false,
           py::arg("natgrad_gamma_final") = 0.0,
           py::arg("fix_inducing") = false,
           "Adam on hyperparameters / Z / β with interleaved CVI natgrad on q(u).")
      .def("param_tree", &PyCSvgp::param_tree,
           "Snapshot of the hyperparameters in natural units; use parameter_tree() (CIP-0069).")
      .def("elbo", &PyCSvgp::elbo, "Full-batch ELBO.")
      .def("objective", &PyCSvgp::objective, "Negated ELBO (minimisation form).")
      .def("predict", &PyCSvgp::predict, py::arg("Xtest"),
           "Predictive mean/variance of y_* (includes 1/β).")
      .def("predict_noiseless", &PyCSvgp::predict_noiseless, py::arg("Xtest"),
           "Latent mean/variance of f_*.")
      .def("save", &PyCSvgp::save, py::arg("path"), "Write svgp .model stream.")
      .def("load", &PyCSvgp::load, py::arg("path"), "Read svgp .model stream.")
      .def_property_readonly("n", &PyCSvgp::n)
      .def_property_readonly("input_dim", &PyCSvgp::input_dim)
      .def_property_readonly("output_dim", &PyCSvgp::output_dim)
      .def_property_readonly("num_inducing", &PyCSvgp::num_inducing)
      .def_property_readonly("kernel_type", &PyCSvgp::kernel_type)
      .def_property_readonly("beta", &PyCSvgp::beta)
      .def_property_readonly("inducing_points", &PyCSvgp::inducing_points,
                             "Current inducing inputs.")
      .def_property_readonly("lengthscale", &PyCSvgp::lengthscale,
                             "Shortest kernel lengthscale over the inputs (rbf, rbfard, matern32).")
      .def_property("jitter_start", &PyCSvgp::jitter_start, &PyCSvgp::set_jitter_start,
                    "First relative jitter tried when K_uu does not factorise.")
      .def_property("natgrad_linalg", &PyCSvgp::natgrad_linalg, &PyCSvgp::set_natgrad_linalg,
                    "Factorisation for the natural-gradient step: 'gram' (default) or 'lq'.");
}
