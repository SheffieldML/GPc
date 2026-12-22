#include "wrap_transcription.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <pybind11/stl.h>

#include "CEss.h"
#include "CHmc.h"
#include "matrix_numpy.h"
#include "ndlexceptions.h"
#include "ndlstrutil.h"
#include "ndlutil.h"

using namespace std;

namespace {

TranscriptionLink parseLink(const string& link)
{
  if(link == "exp" || link == "Exp")
    return TranscriptionLink::Exp;
  if(link == "identity" || link == "Identity")
    return TranscriptionLink::Identity;
  throw ndlexceptions::Error(
      "TranscriptionRegulation: link must be 'exp' or 'identity'");
}

TranscriptionResponse parseResponse(const string& r)
{
  if(r == "linear" || r == "Linear")
    return TranscriptionResponse::Linear;
  if(r == "activation" || r == "Activation")
    return TranscriptionResponse::Activation;
  if(r == "repression" || r == "Repression")
    return TranscriptionResponse::Repression;
  throw ndlexceptions::Error(
      "TranscriptionRegulation: response must be linear|activation|repression");
}

vector<unsigned int> mapObsToEvenGrid(const CMatrix& tObs, const CMatrix& grid)
{
  const unsigned int P = grid.getRows();
  const unsigned int nObs = tObs.getRows();
  vector<unsigned int> idx(nObs);
  for(unsigned int n = 0; n < nObs; n++)
  {
    const double t = tObs.getVal(n);
    unsigned int best = 0;
    double bestD = fabs(grid.getVal(0) - t);
    for(unsigned int i = 0; i < P; i += 2)
    {
      const double d = fabs(grid.getVal(i) - t);
      if(d < bestD)
      {
        bestD = d;
        best = i;
      }
    }
    if(bestD > 1e-8 * max(1.0, fabs(t)))
      throw ndlexceptions::Error(
          "TranscriptionRegulation: observation time "
          + ndlstrutil::itoa((int)n)
          + " does not lie on an even grid node");
    idx[n] = best;
  }
  return idx;
}

} // namespace

PyTranscriptionRegulation::PyTranscriptionRegulation(
    py::array_t<double, py::array::c_style | py::array::forcecast> t_obs,
    py::array_t<double, py::array::c_style | py::array::forcecast> Y,
    py::object Y_var,
    unsigned int grid_points,
    py::object responses,
    const string& link,
    int pin_reference_gene,
    double kern_variance,
    double kern_inverse_width)
  : hasYvar(false), linkEnum(parseLink(link))
{
  CMatrix tObs = matrixFromNumpy(t_obs);
  if(tObs.getCols() != 1 && tObs.getRows() == 1)
  {
    CMatrix tmp(tObs.getCols(), 1);
    for(unsigned int i = 0; i < tObs.getCols(); i++)
      tmp.setVal(tObs.getVal(0, i), i);
    tObs = tmp;
  }
  if(tObs.getCols() != 1)
    throw ndlexceptions::Error("TranscriptionRegulation: t_obs must be 1-D");
  Ymat = matrixFromNumpy(Y);
  if(Ymat.getRows() != tObs.getRows())
    throw ndlexceptions::Error(
        "TranscriptionRegulation: Y rows must match t_obs length");

  unsigned int P = grid_points;
  if(P < 3)
    throw ndlexceptions::Error("TranscriptionRegulation: grid_points must be >= 3");
  if((P % 2) == 0)
    P += 1;

  double tMin = tObs.getVal(0), tMax = tObs.getVal(0);
  for(unsigned int i = 1; i < tObs.getRows(); i++)
  {
    tMin = min(tMin, tObs.getVal(i));
    tMax = max(tMax, tObs.getVal(i));
  }
  if(!(tMax > tMin))
    throw ndlexceptions::Error("TranscriptionRegulation: t_obs span must be positive");

  gridMat.resize(P, 1);
  for(unsigned int i = 0; i < P; i++)
    gridMat.setVal(tMin + (tMax - tMin) * (double)i / (double)(P - 1), i);

  obsIdx = mapObsToEvenGrid(tObs, gridMat);

  const CMatrix* yvarPtr = 0;
  if(!Y_var.is_none())
  {
    YvarMat = matrixFromNumpy(
        Y_var.cast<py::array_t<double, py::array::c_style | py::array::forcecast> >());
    hasYvar = true;
    yvarPtr = &YvarMat;
  }

  const unsigned int J = Ymat.getCols();
  resp.assign(J, TranscriptionResponse::Activation);
  if(py::isinstance<py::str>(responses))
  {
    const string r = responses.cast<string>();
    fill(resp.begin(), resp.end(), parseResponse(r));
  }
  else
  {
    auto seq = responses.cast<vector<string> >();
    if(seq.size() != J)
      throw ndlexceptions::Error(
          "TranscriptionRegulation: responses length must equal Y cols");
    for(unsigned int j = 0; j < J; j++)
      resp[j] = parseResponse(seq[j]);
  }

  model.reset(new CTranscriptionModel(gridMat, obsIdx, Ymat, yvarPtr, resp, linkEnum,
                                      pin_reference_gene));
  // Under exp link, free γ is unidentifiable with scale(a); pin γ by default
  // (caller may un-fix and add a prior).
  if(linkEnum == TranscriptionLink::Exp)
  {
    for(unsigned int j = 0; j < J; j++)
      if(resp[j] != TranscriptionResponse::Linear)
        model->fixGamma(j, true);
  }
  kern.reset(new CRbfKern(gridMat));
  kern->setVariance(kern_variance);
  kern->setInverseWidth(kern_inverse_width);
}

PyTranscriptionRegulation::~PyTranscriptionRegulation()
{
}

py::array_t<double> PyTranscriptionRegulation::grid() const
{
  return matrixToNumpy(gridMat);
}

void PyTranscriptionRegulation::set_kinetics(unsigned int gene, py::object B,
                                             py::object S, py::object D,
                                             py::object A, py::object gamma,
                                             py::object sigma)
{
  if(!B.is_none()) model->setB(gene, B.cast<double>());
  if(!S.is_none()) model->setS(gene, S.cast<double>());
  if(!D.is_none()) model->setD(gene, D.cast<double>());
  if(!A.is_none()) model->setA(gene, A.cast<double>());
  if(!gamma.is_none()) model->setGamma(gene, gamma.cast<double>());
  if(!sigma.is_none()) model->setSigma(gene, sigma.cast<double>());
}

void PyTranscriptionRegulation::add_prior(unsigned int gene, const string& which,
                                          const string& spec)
{
  CDist* d = priorFromSpec(spec);
  ownedPriors.emplace_back(d);
  model->addKineticPrior(gene, which, d);
}

void PyTranscriptionRegulation::fix_sensitivity(unsigned int gene, bool fix)
{
  model->fixS(gene, fix);
}

void PyTranscriptionRegulation::fix_gamma(unsigned int gene, bool fix)
{
  model->fixGamma(gene, fix);
}

void PyTranscriptionRegulation::fix_sigma(unsigned int gene, bool fix)
{
  model->fixSigma(gene, fix);
}

double PyTranscriptionRegulation::log_lik(
    py::array_t<double, py::array::c_style | py::array::forcecast> f) const
{
  CMatrix fMat = matrixFromNumpy(f);
  if(fMat.getCols() != 1 && fMat.getRows() == 1)
  {
    CMatrix tmp(fMat.getCols(), 1);
    for(unsigned int i = 0; i < fMat.getCols(); i++)
      tmp.setVal(fMat.getVal(0, i), i);
    fMat = tmp;
  }
  return model->logLik(fMat);
}

CMatrix PyTranscriptionRegulation::defaultXc(unsigned int M) const
{
  const unsigned int P = gridMat.getRows();
  if(M == 0)
    M = min(7u, (P / 4) | 1u);
  if(M < 1)
    M = 1;
  CMatrix Xc(M, 1);
  for(unsigned int m = 0; m < M; m++)
  {
    const unsigned int idx = (M == 1)
                                 ? (P / 2)
                                 : (unsigned int)llround((double)m * (double)(P - 1)
                                                         / (double)(M - 1));
    Xc.setVal(gridMat.getVal(idx), m);
  }
  return Xc;
}

py::dict PyTranscriptionRegulation::sample(unsigned int num_samples,
                                           unsigned int burn_in, unsigned int thin,
                                           unsigned long seed, const string& kinetic,
                                           py::object control_inputs,
                                           unsigned int num_leapfrog,
                                           double hmc_step_size)
{
  if(num_samples == 0)
    throw ndlexceptions::Error("sample: num_samples must be positive");
  if(thin == 0)
    throw ndlexceptions::Error("sample: thin must be >= 1");
  model->assertIdentifiability();
  model->assertProper();

  CMatrix Xc;
  if(control_inputs.is_none())
    Xc = defaultXc(7);
  else
    Xc = matrixFromNumpy(
        control_inputs.cast<py::array_t<double, py::array::c_style | py::array::forcecast> >());

  CTranscriptionMcmc mcmc(*model, *kern, gridMat, Xc, 0, 0, seed, 0);
  if(kinetic == "hmc" || kinetic == "Hmc" || kinetic == "HMC")
  {
    mcmc.setKinetic(TranscriptionKinetic::Hmc);
    mcmc.setHmcStepSize(hmc_step_size);
    mcmc.setHmcNumLeapfrog(num_leapfrog);
  }
  else if(!(kinetic == "rw" || kinetic == "random_walk" || kinetic == "RandomWalk"))
    throw ndlexceptions::Error("sample: kinetic must be 'rw' or 'hmc'");

  CMatrix f0(gridMat.getRows(), 1);
  f0.zeros();
  mcmc.setLatent(f0);
  mcmc.adaptKinetic(burn_in, (mcmc.kinetic() == TranscriptionKinetic::Hmc) ? 0.8 : 0.25);

  CMatrix fS, psiS, ll;
  mcmc.sample(num_samples, thin, fS, psiS, ll);

  vector<SampledParam> sp;
  model->sampledParams(sp);
  vector<string> kinNames;
  for(size_t i = 0; i < sp.size(); i++)
    kinNames.push_back(sp[i].name);

  // Constrained kinetic samples for reporting.
  CMatrix psiCons(psiS.getRows(), psiS.getCols());
  CMatrix params(1, model->getOptNumParams());
  for(unsigned int s = 0; s < psiS.getRows(); s++)
  {
    for(unsigned int j = 0; j < params.getCols(); j++)
      params.setVal(psiS.getVal(s, j), j);
    model->setOptParams(params);
    model->getOptParams(params); // still unconstrained in getOptParams
    // Report constrained via SampledParam transforms.
    for(unsigned int j = 0; j < (unsigned int)sp.size(); j++)
    {
      double v = psiS.getVal(s, j);
      if(sp[j].transform != 0)
        v = sp[j].transform->atox(v);
      psiCons.setVal(v, s, j);
    }
  }

  CMatrix aS(fS.getRows(), fS.getCols());
  for(unsigned int s = 0; s < fS.getRows(); s++)
    for(unsigned int i = 0; i < fS.getCols(); i++)
    {
      const double fi = fS.getVal(s, i);
      aS.setVal((linkEnum == TranscriptionLink::Exp) ? exp(fi) : fi, s, i);
    }

  vector<string> fNames;
  for(unsigned int i = 0; i < fS.getCols(); i++)
    fNames.push_back("f[" + ndlstrutil::itoa((int)i) + "]");

  py::dict out;
  out["f_names"] = fNames;
  out["f"] = matrixToNumpy(fS);
  out["a"] = matrixToNumpy(aS);
  out["kinetic_names"] = kinNames;
  out["kinetics"] = matrixToNumpy(psiCons);
  out["kinetics_unconstrained"] = matrixToNumpy(psiS);
  out["log_likelihood"] = matrixToNumpy(ll);
  out["control_inputs"] = matrixToNumpy(Xc);
  out["latent_accept_rate"] = mcmc.latentAcceptRate();
  out["kinetic_accept_rate"] = mcmc.kineticAcceptRate();
  out["kinetic"] = kinetic;
  return out;
}

py::dict PyTranscriptionRegulation::elliptical_slice(unsigned int num_samples,
                                                     unsigned int burn_in,
                                                     unsigned int thin,
                                                     unsigned long seed)
{
  if(num_samples == 0 || thin == 0)
    throw ndlexceptions::Error("elliptical_slice: num_samples/thin must be positive");
  model->assertIdentifiability();
  CMatrix K(gridMat.getRows(), gridMat.getRows());
  kern->compute(K, gridMat);
  CMatrix U(gridMat.getRows(), gridMat.getRows());
  jitChol(U, K, 20);
  CEss ess(U, *model, 0, seed);
  CMatrix f0(gridMat.getRows(), 1);
  f0.zeros();
  ess.setState(f0);
  for(unsigned int i = 0; i < burn_in; i++)
    ess.step();
  CMatrix samples, ll;
  if(thin == 1)
    ess.sample(num_samples, samples, ll);
  else
  {
    CMatrix all, allLl;
    ess.sample(num_samples * thin, all, allLl);
    samples.resize(num_samples, all.getCols());
    ll.resize(num_samples, 1);
    for(unsigned int s = 0; s < num_samples; s++)
    {
      const unsigned int src = (s + 1) * thin - 1;
      for(unsigned int j = 0; j < all.getCols(); j++)
        samples.setVal(all.getVal(src, j), s, j);
      ll.setVal(allLl.getVal(src), s);
    }
  }
  vector<string> names;
  for(unsigned int i = 0; i < samples.getCols(); i++)
    names.push_back("f[" + ndlstrutil::itoa((int)i) + "]");
  py::dict out;
  out["names"] = names;
  out["samples"] = matrixToNumpy(samples);
  out["log_likelihood"] = matrixToNumpy(ll);
  return out;
}

py::dict PyTranscriptionRegulation::control_variables(unsigned int num_samples,
                                                      unsigned int burn_in,
                                                      unsigned int thin,
                                                      unsigned long seed,
                                                      py::object control_inputs)
{
  // CIP-0063 surface: alternating sampler (returns f and kinetics).
  return sample(num_samples, burn_in, thin, seed, "rw", control_inputs, 8, 0.05);
}

void bind_transcription(py::module_& m)
{
  py::class_<PyTranscriptionRegulation>(m, "TranscriptionRegulation",
      "Nonlinear ODE transcriptional-regulation model (CIP-0063).")
      .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::array_t<double, py::array::c_style | py::array::forcecast>,
                    py::object, unsigned int, py::object, const string&, int, double,
                    double>(),
           py::arg("t_obs"),
           py::arg("Y"),
           py::arg("Y_var") = py::none(),
           py::arg("grid_points") = 121,
           py::arg("responses") = "activation",
           py::arg("link") = "exp",
           py::arg("pin_reference_gene") = 0,
           py::arg("kern_variance") = 1.0,
           py::arg("kern_inverse_width") = 1.0)
      .def_property_readonly("num_genes", &PyTranscriptionRegulation::num_genes)
      .def_property_readonly("num_obs", &PyTranscriptionRegulation::num_obs)
      .def_property_readonly("grid_points", &PyTranscriptionRegulation::grid_points)
      .def("grid", &PyTranscriptionRegulation::grid)
      .def("set_kinetics", &PyTranscriptionRegulation::set_kinetics,
           py::arg("gene"),
           py::arg("B") = py::none(),
           py::arg("S") = py::none(),
           py::arg("D") = py::none(),
           py::arg("A") = py::none(),
           py::arg("gamma") = py::none(),
           py::arg("sigma") = py::none())
      .def("add_prior", &PyTranscriptionRegulation::add_prior,
           py::arg("gene"), py::arg("which"), py::arg("spec"))
      .def("fix_sensitivity", &PyTranscriptionRegulation::fix_sensitivity,
           py::arg("gene"), py::arg("fix") = true)
      .def("fix_gamma", &PyTranscriptionRegulation::fix_gamma,
           py::arg("gene"), py::arg("fix") = true)
      .def("fix_sigma", &PyTranscriptionRegulation::fix_sigma,
           py::arg("gene"), py::arg("fix") = true)
      .def("log_lik", &PyTranscriptionRegulation::log_lik, py::arg("f"))
      .def("sample", &PyTranscriptionRegulation::sample,
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("thin") = 1,
           py::arg("seed") = 1,
           py::arg("kinetic") = "rw",
           py::arg("control_inputs") = py::none(),
           py::arg("num_leapfrog") = 8,
           py::arg("hmc_step_size") = 0.05,
           "Alternating control-variable + kinetic MCMC (CIP-0063).\n\n"
           "kinetic: 'rw' (Phase A) or 'hmc' (Phase B). Returns f, a, kinetics, "
           "log_likelihood, control_inputs and accept rates.")
      .def("elliptical_slice", &PyTranscriptionRegulation::elliptical_slice,
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("thin") = 1,
           py::arg("seed") = 1,
           "ESS of f at the current kinetics (fixed ψ).")
      .def("control_variables", &PyTranscriptionRegulation::control_variables,
           py::arg("num_samples") = 1000,
           py::arg("burn_in") = 200,
           py::arg("thin") = 1,
           py::arg("seed") = 1,
           py::arg("control_inputs") = py::none(),
           "CIP-0063 entry: alternating sampler (same as sample(..., kinetic='rw')).");
}
