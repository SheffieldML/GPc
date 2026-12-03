#ifndef CINTERCHANGE_H
#define CINTERCHANGE_H

// CIP-0016: canonical C++ reader/writer for the gp-scuderia GP model
// interchange format (JSON; YAML is converted to JSON at the boundary).
//
// The reader owns the format-to-GPc mappings (lengthscale <-> inverseWidth, the
// ARD split, beta = 1/variance, kern.linear, mean.linear_basis kernel-form
// rewrite, zero/constant mean, noise = kernel White + likelihood variance) and
// refuses anything it cannot represent exactly. The Python façade and the `gp`
// CLI delegate here.

#include <memory>
#include <string>
#include <vector>

#include "CJson.h"
#include "CGp.h"
#include "CKern.h"
#include "CMatrix.h"
#include "CNoise.h"

#include <cstdint>

class CInterchange
{
 public:
  // Wire-format version this reader accepts.
  static const char* schemaVersion() { return "0.1"; }

  // Build a model from a parsed document. Throws ndlexceptions::Error naming the
  // offending field for unknown types, dimension mismatches, wrong schema
  // version, missing data, truncated parameter lists, or unsupported features.
  static std::unique_ptr<CInterchange> fromJson(const CJson& doc);
  static std::unique_ptr<CInterchange> fromFile(const std::string& path);

  // Document describing the current model: structure and extension (x-*) fields
  // come from the document that was read; parameter values are read back from
  // the model. A stale x-reference block is dropped.
  CJson toJson() const;
  void writeFile(const std::string& path) const;

  // Describe an existing GPc model (e.g. read from a .model file) as a document.
  // Refuses anything the wire format cannot carry exactly: unsupported kernels,
  // White components (their noise semantics differ from the wire format in
  // .model files), centred or scaled targets, multi-output, PITC. The result is
  // verified by rebuilding it and comparing log likelihoods.
  static CJson exportModel(const CGp& model);

  // Write the model as a GPc .model stream. Refuses exact models with a White
  // kernel: the stream does not record the additive-noise opt-in, so reading it
  // back would change the likelihood.
  void writeGpModel(const std::string& path, const std::string& comment = "") const;

  CGp& gp() { return *pgp; }
  const CGp& gp() const { return *pgp; }
  const CMatrix& inputs() const { return X; }
  const CMatrix& targets() const { return Y; }

  // log p(y) of the model as parameterised (the negated GPc objective).
  double logLikelihood() const;

  // Predictive mean and variance of y_* (latent plus likelihood noise), one value
  // per row of Xnew for single-output models.
  void predict(const CMatrix& Xnew, std::vector<double>& mean, std::vector<double>& var) const;

  // Laplace models only: moments of the latent f at Xnew (predict() returns the
  // moments of y derived from these). Throws for Gaussian models.
  void predictLatent(const CMatrix& Xnew, std::vector<double>& mu, std::vector<double>& var) const;
  bool isLaplace() const { return laplace; }

  CInterchange(const CInterchange&) = delete;
  CInterchange& operator=(const CInterchange&) = delete;
  ~CInterchange();

 private:
  CInterchange() {}

  CJson doc;                 // source document (structure + extension fields)
  CMatrix X, Y, Z;
  std::unique_ptr<CCmpndKern> kern;
  std::unique_ptr<CNoise> noise;
  bool hasWhite = false;
  bool laplace = false;      // models.gp with a Bernoulli or Poisson likelihood, inference: laplace
  enum NonGaussian { NoneNG, BernoulliNG, PoissonNG } nonGaussian = NoneNG;
  CIndexWhiteKern* indexWhite = nullptr;  // per-output noise of a mixed_gaussian likelihood (owned by kern)
  double targetJacobian = 0.0;  // -N log s of a normalizer, added to the reported log likelihood
  std::vector<CKern*> leaves;  // atomic kernels in document order (owned by kern)
  std::unique_ptr<CGp> pgp;    // declared last: destroyed first

  void writeKernelParams(CJson& node, size_t& leafIndex) const;
  static CJson exportLaplaceModel(const CGp& model);
};

class CDeepGp;
class CBayesGplvm;

// Bayesian GP-LVM reader (gp-scuderia CIP-0006 / GPc CIP-0016): models.bayesian_gplvm
// with a latent block and data.Y only. Builds a CBayesGplvm at the document's q(X),
// Z, kernel and noise. Point-estimate models.gplvm is refused until its own task.
class CInterchangeLatent
{
 public:
  static std::unique_ptr<CInterchangeLatent> fromJson(const CJson& doc);
  static std::unique_ptr<CInterchangeLatent> fromFile(const std::string& path);
  ~CInterchangeLatent();

  // Document with structure from the source and parameters read back from the model.
  CJson toJson() const;

  // Collapsed VarDTC bound without KL, and KL(q(X)||N(0,I)).
  double boundWithoutKl() const;
  double kl() const;

  // psi0 (n), psi1 (n x m), psi2 (m x m, summed over n).
  void psi(CMatrix& psi0, CMatrix& psi1, CMatrix& psi2) const;

  CBayesGplvm& model() { return *pmodel; }
  const CBayesGplvm& model() const { return *pmodel; }

  CInterchangeLatent(const CInterchangeLatent&) = delete;
  CInterchangeLatent& operator=(const CInterchangeLatent&) = delete;

 private:
  CInterchangeLatent();
  CJson doc;
  std::unique_ptr<CCmpndKern> kern;
  std::vector<CKern*> leaves;
  std::unique_ptr<CBayesGplvm> pmodel;
};

// Deep GP reader (CIP-0008, models.deep_gp, inference: vi). Builds a CDeepGp whose
// layer kernels, inducing points, whitened q(u), fixed mean maps, Gaussian
// likelihood and Monte Carlo settings are those of the document. Refuses what
// the 0.1 wire format allows but GPc does not realise exactly.
class CInterchangeDeep
{
 public:
  static std::unique_ptr<CInterchangeDeep> fromJson(const CJson& doc);
  ~CInterchangeDeep();

  // Positive ELBO at the document's parameters. The sampler is reset to the
  // document seed on each call, so repeated calls agree unless noise is frozen.
  double elbo();
  // Predictive mean and variance (variance includes the observation noise when
  // addNoise). Multi-layer models average over the document's Monte Carlo samples.
  void predict(const CMatrix& Xnew, std::vector<double>& mean, std::vector<double>& var,
               bool addNoise = true);
  // Freeze hidden-layer noise: eps is (batch * K * sum of hidden widths) x 1.
  void setFrozenEps(const CMatrix& eps);

  // Kernel parameters of layer ell as stored in the model (for tests and audits).
  std::vector<double> kernelParams(unsigned int ell) const;
  CDeepGp& deep() { return *pdeep; }
  const CDeepGp& deep() const { return *pdeep; }
  unsigned int numLayers() const { return layersCount; }

  CInterchangeDeep(const CInterchangeDeep&) = delete;
  CInterchangeDeep& operator=(const CInterchangeDeep&) = delete;

 private:
  CInterchangeDeep();  // out of line: members need the complete CDeepGp type
  std::vector<std::unique_ptr<CCmpndKern>> kerns;  // owned per layer; declared before pdeep
  std::unique_ptr<CDeepGp> pdeep;                  // declared last: destroyed first
  unsigned int inputDim = 0;
  unsigned int layersCount = 0;
  unsigned int samples = 1;
  uint64_t seed = 0;
};

#endif
