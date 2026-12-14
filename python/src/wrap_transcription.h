/* CIP-0063 Phase 4: pybind façade for CTranscriptionModel + alternating MCMC. */
#ifndef GPC_PYTHON_WRAP_TRANSCRIPTION_H
#define GPC_PYTHON_WRAP_TRANSCRIPTION_H

#include <memory>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "CDist.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CTranscriptionModel.h"
#include "CTranscriptionMcmc.h"

namespace py = pybind11;

class PyTranscriptionRegulation
{
 public:
  // t_obs: N_obs; Y: N_obs × J. Observation times must match even nodes of a
  // uniform grid spanning [min(t), max(t)] with odd length grid_points.
  PyTranscriptionRegulation(
      py::array_t<double, py::array::c_style | py::array::forcecast> t_obs,
      py::array_t<double, py::array::c_style | py::array::forcecast> Y,
      py::object Y_var,
      unsigned int grid_points,
      py::object responses,
      const std::string& link,
      int pin_reference_gene,
      double kern_variance,
      double kern_inverse_width);

  ~PyTranscriptionRegulation();

  unsigned int num_genes() const { return model->numGenes(); }
  unsigned int num_obs() const { return model->numObs(); }
  unsigned int grid_points() const { return model->latentRows(); }
  py::array_t<double> grid() const;

  void set_kinetics(unsigned int gene, py::object B, py::object S, py::object D,
                    py::object A, py::object gamma, py::object sigma);
  void add_prior(unsigned int gene, const std::string& which,
                 const std::string& spec);
  void fix_sensitivity(unsigned int gene, bool fix = true);
  void fix_gamma(unsigned int gene, bool fix = true);
  void fix_sigma(unsigned int gene, bool fix = true);

  double log_lik(py::array_t<double, py::array::c_style | py::array::forcecast> f) const;

  // Alternating CV + kinetic MCMC (RW or HMC).
  py::dict sample(unsigned int num_samples, unsigned int burn_in, unsigned int thin,
                  unsigned long seed, const std::string& kinetic,
                  py::object control_inputs, unsigned int num_leapfrog,
                  double hmc_step_size);

  // Fixed-ψ ESS / CV cross-checks (CIP-0063 surfaces).
  py::dict elliptical_slice(unsigned int num_samples, unsigned int burn_in,
                            unsigned int thin, unsigned long seed);
  py::dict control_variables(unsigned int num_samples, unsigned int burn_in,
                             unsigned int thin, unsigned long seed,
                             py::object control_inputs);

 private:
  CMatrix defaultXc(unsigned int M) const;

  CMatrix gridMat;
  std::vector<unsigned int> obsIdx;
  CMatrix Ymat;
  CMatrix YvarMat;
  bool hasYvar;
  std::vector<TranscriptionResponse> resp;
  TranscriptionLink linkEnum;
  std::unique_ptr<CRbfKern> kern;
  std::unique_ptr<CTranscriptionModel> model;
  std::vector<std::unique_ptr<CDist> > ownedPriors;
};

void bind_transcription(py::module_& m);

#endif
