/* CIP-0016 Phase A1: tests for the C++ interchange reader/writer.
 *
 * Usage: testInterchange [gp-scuderia/examples directory]
 * The default directory is ../gp-scuderia/examples (or $GPSCUDERIA_EXAMPLES). The goldens
 * carry an x-reference block produced by GPy (the numeric oracle). If the directory is
 * absent the golden checks print SKIP, so GPc CI can run the file-free cases alone;
 * gp-scuderia's conformance.sh always passes the directory, so it never skips. */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "CBayesGplvm.h"
#include "CInterchange.h"
#include "CJson.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

int failures = 0;

void expect(bool cond, const string& label)
{
  if(cond)
    cout << "PASS: " << label << endl;
  else
  {
    cout << "FAIL: " << label << endl;
    failures++;
  }
}

void expectNear(double got, double want, double tol, const string& label)
{
  if(std::fabs(got - want) <= tol)
    cout << "PASS: " << label << endl;
  else
  {
    cout << "FAIL: " << label << " (got " << got << ", want " << want << ")" << endl;
    failures++;
  }
}

// Returns true when f throws an ndlexceptions::Error whose message contains frag.
template <class F>
bool throwsWith(F f, const string& frag)
{
  try
  {
    f();
  }
  catch(ndlexceptions::Error& e)
  {
    return e.getMessage().find(frag) != string::npos;
  }
  return false;
}

// The x-reference block to compare against. Goldens keep one block per oracle profile
// (gpy@1.13.2, gpy@1.16.0, ...); GPc's interchange jitter matches gpy@1.16.0. A flat
// block with its own tolerance is the pre-profile layout.
const CJson& referenceProfile(const CJson& doc)
{
  const CJson& ref = doc.at("x-reference");
  if(ref.has("tolerance"))
    return ref;
  if(ref.has("gpy@1.16.0"))
    return ref.at("gpy@1.16.0");
  if(ref.size() == 1)
    return ref.at(ref.keys().front());
  throw ndlexceptions::Error("x-reference has several profiles and no gpy@1.16.0");
}

// Query inputs: x-query in current goldens, inside x-reference in the pre-profile layout.
const CJson& queryBlock(const CJson& doc)
{
  return doc.has("x-query") ? doc.at("x-query") : doc.at("x-reference");
}

const char* kAnalytic = R"({
  "schema_version": "0.1",
  "type": "models.gp_regression",
  "input_dim": 1,
  "output_dim": 1,
  "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0},
  "likelihood": {"type": "likelihoods.gaussian", "variance": 0.5},
  "data": {"X": [[0.0]], "Y": [[1.0]]},
  "x-note": "extension fields must survive a round trip"
})";

void testJson()
{
  CJson j = CJson::parse(R"({"a":[1,2.5,-3e2],"s":"x\n\u00e9","t":true,"n":null,"o":{}})");
  expect(j.at("a").size() == 3 && j.at("a").at(2).asNumber() == -300.0, "json: numbers and arrays");
  expect(j.at("s").asString() == "x\n\xC3\xA9", "json: escapes and utf-8");
  expect(j.at("t").asBool() && j.at("n").isNull() && j.at("o").size() == 0, "json: literals");
  CJson k = CJson::parse(j.dump());
  expect(k.dump(-1) == j.dump(-1), "json: dump/parse round trip");
  const double third = 1.0 / 3.0;
  CJson n = CJson::makeNumber(third);
  expect(CJson::parse(n.dump(-1)).asNumber() == third, "json: double round-trips exactly");
  expect(throwsWith([] { CJson::parse("{\"a\":1,}"); }, "JSON parse error"), "json: trailing comma rejected");
  expect(throwsWith([] { CJson::parse("[1,2"); }, "unterminated"), "json: truncated array rejected");
  expect(throwsWith([] { CJson::parse("{\"a\":1,\"a\":2}"); }, "duplicate key"), "json: duplicate key rejected");
  expect(throwsWith([] { CJson::parse("1 2"); }, "trailing"), "json: trailing garbage rejected");
}

void testAnalytic()
{
  auto m = CInterchange::fromJson(CJson::parse(kAnalytic));
  const double want = -0.5 * (std::log(2.0 * M_PI * 1.5) + 1.0 / 1.5);
  expectNear(m->logLikelihood(), want, 1e-12, "analytic: one-point log likelihood");
  CMatrix Xnew(1, 1);
  Xnew.setVal(0.0, 0, 0);
  vector<double> mean, var;
  m->predict(Xnew, mean, var);
  expectNear(mean[0], 1.0 / 1.5, 1e-12, "analytic: predictive mean");
  expectNear(var[0], 1.0 - 1.0 / 1.5 + 0.5, 1e-12, "analytic: predictive variance includes noise");

  CJson out = m->toJson();
  expect(out.has("x-note"), "round trip: extension field preserved");
  auto m2 = CInterchange::fromJson(out);
  expectNear(m2->logLikelihood(), want, 1e-12, "round trip: same log likelihood");

  // lengthscale <-> inverseWidth must invert exactly.
  CJson d = CJson::parse(kAnalytic);
  d.at("kernel").set("lengthscale", CJson::makeNumber(0.37));
  expectNear(CInterchange::fromJson(d)->toJson().at("kernel").at("lengthscale").asNumber(), 0.37,
             1e-13, "round trip: lengthscale");
}

void testWhiteIsAdditive()
{
  // kern.white 0.2 plus likelihood 0.3 must act as noise 0.5 on the diagonal.
  CJson d = CJson::parse(kAnalytic);
  CJson parts = CJson::makeArray();
  parts.push(d.at("kernel"));
  CJson w = CJson::makeObject();
  w.set("type", CJson::makeString("kern.white"));
  w.set("variance", CJson::makeNumber(0.2));
  parts.push(w);
  CJson sum = CJson::makeObject();
  sum.set("type", CJson::makeString("kern.add"));
  sum.set("parts", parts);
  d.set("kernel", sum);
  d.at("likelihood").set("variance", CJson::makeNumber(0.3));
  auto m = CInterchange::fromJson(d);
  const double want = -0.5 * (std::log(2.0 * M_PI * 1.5) + 1.0 / 1.5);
  expectNear(m->logLikelihood(), want, 1e-12, "white + likelihood both add to the Gram diagonal");
}

void testNegative()
{
  auto mutate = [](const string& key, const CJson& v) {
    CJson d = CJson::parse(kAnalytic);
    d.set(key, v);
    return d;
  };
  expect(throwsWith([&] { CInterchange::fromJson(mutate("schema_version", CJson::makeString("9.9"))); },
                    "schema_version"), "negative: wrong schema version");
  expect(throwsWith([&] { CInterchange::fromJson(mutate("type", CJson::makeString("models.nope"))); },
                    "unknown model type"), "negative: unknown model type");
  expect(throwsWith([&] { CInterchange::fromJson(mutate("input_dim", CJson::makeNumber(2))); },
                    "input_dim"), "negative: input_dim disagrees with data");
  {
    CJson d = CJson::parse(kAnalytic);
    d.erase("data");
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "data"), "negative: missing data");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.at("kernel").set("type", CJson::makeString("kern.mystery"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "unknown kernel type"),
           "negative: unknown kernel type");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.set("mean", CJson::parse("{\"type\": \"mean.constant\", \"value\": 1.0}"));
    d.set("normalizer", CJson::parse("{\"type\": \"normalizer.center\", \"mean\": 1.0}"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "cannot both be present"),
           "negative: mean together with normalizer");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.set("normalizer", CJson::parse("{\"type\": \"normalizer.standardize\", \"mean\": 0.0, \"std\": 0.0}"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "must be positive"),
           "negative: non-positive normalizer std");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.set("mean", CJson::parse("{\"type\": \"mean.nonesuch\", \"input_dim\": 1}"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "not a supported mean function"),
           "negative: unsupported mean type");
  }
  {
    // CIP-0042: a function-form constant mean equals the legacy bias form, and a
    // linear mean with zero weights equals no mean; an incomplete node is refused.
    CJson legacy = CJson::parse(kAnalytic), fn = CJson::parse(kAnalytic), zero = CJson::parse(kAnalytic);
    legacy.set("mean", CJson::parse("{\"type\": \"mean.constant\", \"value\": 0.4}"));
    fn.set("mean", CJson::parse("{\"type\": \"mean.constant\", \"input_dim\": 1, \"output_dim\": 1, \"value\": 0.4}"));
    zero.set("mean", CJson::parse("{\"type\": \"mean.linear\", \"input_dim\": 1, \"output_dim\": 1, \"weights\": [[0.0]]}"));
    expectNear(CInterchange::fromJson(fn)->logLikelihood(), CInterchange::fromJson(legacy)->logLikelihood(),
               1e-12, "mean function: constant mean equals the legacy bias form");
    expectNear(CInterchange::fromJson(zero)->logLikelihood(), CInterchange::fromJson(CJson::parse(kAnalytic))->logLikelihood(),
               1e-12, "mean function: zero linear mean equals no mean");
    CJson bad = CJson::parse(kAnalytic);
    bad.set("mean", CJson::parse("{\"type\": \"mean.linear\", \"input_dim\": 1, \"output_dim\": 1}"));
    expect(throwsWith([&] { CInterchange::fromJson(bad); }, "weights"), "negative: linear mean without weights");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.set("mean", CJson::parse(
        "{\"type\": \"mean.linear_basis\", \"basis\": {\"type\": \"basis.polynomial\", "
        "\"powers\": [[0]]}, \"beta\": {\"mode\": \"profiled\"}}"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "estimated"),
           "negative: mean.linear_basis profiled refused");
  }
  {
    // Direct kern.linear leaf (the form kernel_form emits).
    CJson d = CJson::parse(kAnalytic);
    CJson lin = CJson::makeObject();
    lin.set("type", CJson::makeString("kern.linear"));
    lin.set("variance", CJson::makeNumber(0.7));
    CJson add = CJson::makeObject();
    add.set("type", CJson::makeString("kern.add"));
    CJson parts = CJson::makeArray();
    parts.push(d.at("kernel"));
    parts.push(lin);
    add.set("parts", parts);
    d.set("kernel", add);
    auto m = CInterchange::fromJson(d);
    CJson out = m->toJson();
    expect(out.at("kernel").dump().find("kern.linear") != string::npos,
           "kern.linear survives a write/read round trip");
    CJson exported = CInterchange::exportModel(m->gp());
    expect(exported.at("kernel").dump().find("kern.linear") != string::npos,
           "kern.linear exported from a live model");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.at("kernel").erase("lengthscale");
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "lengthscale"),
           "negative: missing lengthscale (truncated parameters)");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    CJson ls = CJson::makeArray();
    ls.push(CJson::makeNumber(1.0));
    ls.push(CJson::makeNumber(2.0));
    d.at("kernel").set("lengthscale", ls);
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "input_dim"),
           "negative: ARD length disagrees with input_dim");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.at("kernel").set("type", CJson::makeString("kern.prod"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "parts"), "negative: kern.prod without parts");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    CJson prod = CJson::makeObject();
    prod.set("type", CJson::makeString("kern.prod"));
    CJson parts = CJson::makeArray();
    parts.push(d.at("kernel"));
    CJson w = CJson::makeObject();
    w.set("type", CJson::makeString("kern.white"));
    w.set("variance", CJson::makeNumber(0.1));
    parts.push(w);
    prod.set("parts", parts);
    d.set("kernel", prod);
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "kern.white"), "negative: kern.white inside kern.prod");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.at("kernel").set("type", CJson::makeString("kern.matern52"));
    d.at("kernel").set("lengthscale", CJson::parse("[1.0]"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "ARD"), "negative: ARD matern52 refused");
  }
  {
    CJson d = CJson::parse(kAnalytic);
    d.at("likelihood").set("variance", CJson::makeNumber(-1.0));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "positive"), "negative: non-positive variance");
  }
}

void testSparseLinalgDefaultOmit()
{
  // CIP-0056: omitted sparse_linalg on sparse models means StableFactor.
  const char* kSparseOmit = R"({
    "schema_version": "0.1",
    "type": "models.sparse_gp_regression",
    "input_dim": 1,
    "output_dim": 1,
    "approximation": "dtcvar",
    "inducing_inputs": [[0.0], [1.0]],
    "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0},
    "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
    "data": {"X": [[-1.0], [0.0], [1.0], [2.0]], "Y": [[0.1], [0.2], [0.0], [-0.1]]}
  })";
  auto omit = CInterchange::fromJson(CJson::parse(kSparseOmit));
  expect(omit->gp().getSparseLinalgMode() == CGp::SparseLinalgStableFactor,
         "CIP-0056: omitted sparse_linalg defaults to StableFactor");
  expect(omit->toJson().at("sparse_linalg").asString() == "stable",
         "CIP-0056: toJson writes resolved sparse_linalg=stable");

  CJson withLq = CJson::parse(kSparseOmit);
  withLq.set("sparse_linalg", CJson::makeString("lq"));
  auto lq = CInterchange::fromJson(withLq);
  expect(lq->gp().getSparseLinalgMode() == CGp::SparseLinalgLQ,
         "explicit sparse_linalg=lq remains opt-in");

  // The .model stream keeps a non-default mode; the default writes no key.
  const string path = "testInterchange_linalg.model";
  lq->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  expect(g->getSparseLinalgMode() == CGp::SparseLinalgLQ,
         "sparse_linalg=lq survives a .model write and read");
  delete g;
  omit->writeGpModel(path);
  ifstream in(path.c_str());
  const string text((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
  expect(text.find("sparseLinalgMode") == string::npos,
         "default sparse_linalg writes no sparseLinalgMode key");
  g = readGpFromFile(path, 0);
  expect(g->getSparseLinalgMode() == CGp::SparseLinalgStableFactor,
         "stream without sparseLinalgMode reads as StableFactor");
  delete g;
  remove(path.c_str());
}

void testModelStreamRoundTrip()
{
  // A bias variance of exactly 0.5 is written as the hex float 0x1p-1, which the
  // matrix reader once turned into 0 (CIP-0016 A2 finding).
  CJson d = CJson::parse(kAnalytic);
  CJson parts = CJson::makeArray();
  parts.push(d.at("kernel"));
  CJson b = CJson::makeObject();
  b.set("type", CJson::makeString("kern.bias"));
  b.set("variance", CJson::makeNumber(0.5));
  parts.push(b);
  CJson sum = CJson::makeObject();
  sum.set("type", CJson::makeString("kern.add"));
  sum.set("parts", parts);
  d.set("kernel", sum);
  auto m = CInterchange::fromJson(d);
  const string path = "testInterchange_tmp.model";
  m->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  CMatrix Xn = m->inputs(), Yn = m->targets();
  g->setTargetVals(Yn);
  g->updateM();
  g->pX = &Xn;
  expectNear(-g->computeObjectiveVal(), m->logLikelihood(), 1e-12, ".model round trip keeps bias variance 0.5");
  remove(path.c_str());
  delete g;
}

void testProdMatern52ModelStream(const string& golden)
{
  // A product kernel and Matern 5/2 survive a .model write, read and export.
  auto m = CInterchange::fromFile(golden);
  const string path = "testInterchange_prod.model";
  m->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  CMatrix Xn = m->inputs(), Yn = m->targets();
  g->setTargetVals(Yn);
  g->updateM();
  g->pX = &Xn;
  CJson out = CInterchange::exportModel(*g);
  expect(out.at("kernel").dump().find("kern.prod") != string::npos
         && out.at("kernel").dump().find("kern.matern52") != string::npos,
         "prod and matern52 exported from a .model");
  remove(path.c_str());
  delete g;
}

void testCoregionalisation(const string& icm, const string& lcm)
{
  // ICM/LCM with per-output noise: .model round trip keeps active_dims, and bad
  // documents are refused with the offending field named.
  auto m = CInterchange::fromFile(lcm);
  const string path = "testInterchange_lcm.model";
  m->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  CMatrix Xn = m->inputs(), Yn = m->targets();
  g->setTargetVals(Yn);
  g->updateM();
  g->pX = &Xn;
  CJson out = CInterchange::exportModel(*g);  // verifies the log likelihood internally
  const string k = out.at("kernel").dump();
  expect(k.find("kern.coregionalize") != string::npos && k.find("active_dims") != string::npos,
         "coregionalize and active_dims exported from a .model");
  expect(out.at("likelihood").at("type").asString() == "likelihoods.mixed_gaussian",
         "index-white noise exported as likelihoods.mixed_gaussian");
  delete g;
  remove(path.c_str());

  const CJson base = CJson::parseFile(icm);
  {
    CJson d = base;
    d.at("kernel").at("parts").at(1).erase("active_dims");
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "active_dims"),
           "negative: coregionalize without active_dims");
  }
  {
    CJson d = base;
    d.at("kernel").at("parts").at(0).set("active_dims", CJson::parse("[7]"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "outside"), "negative: active_dims column out of range");
  }
  {
    CJson d = base;
    d.at("likelihood").erase("output_index_column");
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "output_index_column"),
           "negative: mixed_gaussian without output_index_column");
  }
  {
    CJson d = base;
    d.at("data").set("X", CJson::parse("[[0,5],[1,0],[2,0],[0.5,1],[1.5,1],[2.5,1]]"));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "output index"),
           "negative: data output index outside the noise vector");
  }
  {
    CJson d = base;
    d.at("likelihood").set("variance", CJson::parse("[0.1]"));
    d.at("data").set("X", CJson::parse("[[0,0],[1,0],[2,0],[0.5,0],[1.5,0],[2.5,0]]"));
    d.at("kernel").at("parts").at(1).set("output_dim", CJson::makeNumber(1));
    expect(throwsWith([&] { CInterchange::fromJson(d); }, "rows"),
           "negative: W rows disagree with output_dim");
  }
}

void testWhiteModelStream(const string& golden, const string& noWhiteGolden)
{
  // CIP-0027 allow-white flag survives a .model write/read, so an exact GP with
  // kern.white round-trips; streams without the key still read as flag = false.
  auto m = CInterchange::fromFile(golden);
  const string path = "testInterchange_white.model";
  m->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  expect(g->isAllowWhiteAndLikelihoodNoise(), "allow-white flag read back from the .model");
  CMatrix Xn = m->inputs(), Yn = m->targets();
  g->setTargetVals(Yn);
  g->updateM();
  g->pX = &Xn;
  CJson out = CInterchange::exportModel(*g);  // verifies the log likelihood internally
  expect(out.at("kernel").dump().find("kern.white") != string::npos, "kern.white exported from a .model");
  g->setAllowWhiteAndLikelihoodNoise(false);
  expect(throwsWith([&] { CInterchange::exportModel(*g); }, "allow-white"),
         "negative: White without the allow-white flag is not exported");
  delete g;
  remove(path.c_str());

  auto n = CInterchange::fromFile(noWhiteGolden);
  n->writeGpModel(path);
  CGp* h = readGpFromFile(path, 0);
  expect(!h->isAllowWhiteAndLikelihoodNoise(), "streams without the key read as flag = false");
  delete h;
  remove(path.c_str());
}

void testLaplaceModelStream(const string& golden)
{
  // A Laplace model survives .model write, read and export: the stream records
  // laplaceInference, and the export reproduces likelihood, inference and kernel.
  auto m = CInterchange::fromFile(golden);
  const string path = "testInterchange_laplace.model";
  m->writeGpModel(path);
  CGp* g = readGpFromFile(path, 0);
  expect(g->isLaplaceInference(), golden + ": laplaceInference read back from the .model");
  CMatrix Xn = m->inputs(), Yn = m->targets();
  g->setTargetVals(Yn);
  g->updateM();
  g->pX = &Xn;
  expectNear(-g->computeObjectiveVal(), m->logLikelihood(), 1e-9, golden + ": .model reloads to the same log likelihood");
  CJson out = CInterchange::exportModel(*g);  // verifies the log likelihood internally
  const CJson& src = CJson::parseFile(golden);
  expect(out.at("type").asString() == "models.gp" && out.at("inference").asString() == "laplace"
         && out.at("likelihood").dump() == src.at("likelihood").dump(),
         golden + ": exported as models.gp with the same likelihood and inference");
  // GPc keeps the top level as a compound kernel, so a single leaf exports as a one-part kern.add.
  const CJson &ko0 = out.at("kernel"), &ks = src.at("kernel");
  const CJson& ko = (ko0.at("type").asString() == "kern.add" && ko0.at("parts").size() == 1)
      ? ko0.at("parts").at(0) : ko0;
  expect(ko.at("type").asString() == ks.at("type").asString()
         && std::fabs(ko.at("variance").asNumber() - ks.at("variance").asNumber()) < 1e-12
         && std::fabs(ko.at("lengthscale").asNumber() - ks.at("lengthscale").asNumber()) < 1e-12,
         golden + ": exported kernel matches");
  // A Gaussian stream carries no laplaceInference key.
  remove(path.c_str());
  delete g;
}

void checkGolden(const string& path)
{
  auto m = CInterchange::fromFile(path);
  const CJson& doc = CJson::parseFile(path);
  const CJson& ref = referenceProfile(doc);
  const CJson& tol = ref.at("tolerance");
  expectNear(m->logLikelihood(), ref.at("log_likelihood").asNumber(),
             tol.at("log_likelihood").asNumber(), path + ": log likelihood vs oracle");
  const CJson& xn = queryBlock(doc).at("Xnew");
  CMatrix Xnew(static_cast<unsigned int>(xn.size()), static_cast<unsigned int>(xn.at(0).size()));
  for(size_t i = 0; i < xn.size(); ++i)
    for(size_t j = 0; j < xn.at(0).size(); ++j)
      Xnew.setVal(xn.at(i).at(j).asNumber(), static_cast<unsigned int>(i), static_cast<unsigned int>(j));
  vector<double> mean, var;
  m->predict(Xnew, mean, var);
  // Regression: FITC predict once overwrote scaledM and changed the objective.
  expectNear(m->logLikelihood(), ref.at("log_likelihood").asNumber(),
             tol.at("log_likelihood").asNumber(), path + ": log likelihood unchanged by predict");
  const CJson& rm = ref.at("mean");
  const CJson& rv = ref.at("var");
  bool okMean = mean.size() == rm.size(), okVar = var.size() == rv.size();
  for(size_t i = 0; okMean && okVar && i < mean.size(); ++i)
  {
    okMean = okMean && std::fabs(mean[i] - rm.at(i).asNumber()) <= tol.at("mean").asNumber();
    okVar = okVar && std::fabs(var[i] - rv.at(i).asNumber()) <= tol.at("var").asNumber();
  }
  if(ref.has("latent_mean"))
  {
    vector<double> mu, s2;
    m->predictLatent(Xnew, mu, s2);
    bool okMu = mu.size() == ref.at("latent_mean").size(), okS2 = okMu;
    for(size_t i = 0; okMu && i < mu.size(); ++i)
    {
      okMu = okMu && std::fabs(mu[i] - ref.at("latent_mean").at(i).asNumber()) <= tol.at("mean").asNumber();
      okS2 = okS2 && std::fabs(s2[i] - ref.at("latent_var").at(i).asNumber()) <= tol.at("var").asNumber();
    }
    expect(okMu, path + ": latent predictive mean vs oracle");
    expect(okS2, path + ": latent predictive variance vs oracle");
  }
  expect(okMean, path + ": predictive mean vs oracle");
  expect(okVar, path + ": predictive variance vs oracle");

  // Writing back and re-reading must preserve the numbers.
  auto m2 = CInterchange::fromJson(m->toJson());
  expectNear(m2->logLikelihood(), m->logLikelihood(), 1e-12, path + ": write/read round trip");
}

}  // namespace

void checkMatrixNear(const CMatrix& got, const CJson& want, double tol, const string& label)
{
  if(!want.isArray() || want.size() != got.getRows())
  {
    expect(false, label + " (row count)");
    return;
  }
  bool ok = true;
  for(unsigned int i = 0; i < got.getRows() && ok; ++i)
  {
    const CJson& row = want.at(i);
    if(row.isArray())
    {
      if(row.size() != got.getCols())
        ok = false;
      else
        for(unsigned int j = 0; j < got.getCols() && ok; ++j)
          ok = std::fabs(got.getVal(i, j) - row.at(j).asNumber()) <= tol;
    }
    else
      ok = (got.getCols() == 1)
           && std::fabs(got.getVal(i, 0) - row.asNumber()) <= tol;
  }
  expect(ok, label);
}

void testBayesianGplvm(const string& path)
{
  auto m = CInterchangeLatent::fromJson(CJson::parseFile(path));
  const CJson doc = CJson::parseFile(path);
  const CJson& ref = referenceProfile(doc);
  const CJson& tol = ref.at("tolerance");
  expectNear(m->boundWithoutKl(), ref.at("bound_without_kl").asNumber(),
             tol.at("bound_without_kl").asNumber(), path + ": bound_without_kl");
  expectNear(m->kl(), ref.at("kl").asNumber(), tol.at("kl").asNumber(), path + ": kl");
  // Analytic KL(q||N(0,I)) from the document, independent of the bound.
  {
    const CJson& mu = doc.at("latent").at("mean");
    const CJson& S = doc.at("latent").at("variance");
    double kl = 0.0;
    for(size_t i = 0; i < mu.size(); ++i)
      for(size_t j = 0; j < mu.at(i).size(); ++j)
      {
        const double m_ij = mu.at(i).at(j).asNumber();
        const double s_ij = S.at(i).at(j).asNumber();
        kl += m_ij * m_ij + s_ij - std::log(s_ij) - 1.0;
      }
    expectNear(m->kl(), 0.5 * kl, 1e-12, path + ": kl matches 0.5 sum(mu^2+S-log S-1)");
  }
  CMatrix psi0, psi1, psi2;
  m->psi(psi0, psi1, psi2);
  checkMatrixNear(psi0, ref.at("psi0"), tol.at("psi").asNumber(), path + ": psi0");
  checkMatrixNear(psi1, ref.at("psi1"), tol.at("psi").asNumber(), path + ": psi1");
  checkMatrixNear(psi2, ref.at("psi2"), tol.at("psi").asNumber(), path + ": psi2");

  // As S -> 0, q(X) is a point mass at mu and the bound is the dtcvar bound at X = mu.
  {
    const CJson& mean = doc.at("latent").at("mean");
    CJson collapsed = doc;
    CJson tiny = CJson::makeArray();
    for(size_t i = 0; i < mean.size(); ++i)
    {
      CJson row = CJson::makeArray();
      for(size_t j = 0; j < mean.at(i).size(); ++j)
        row.push(CJson::makeNumber(1e-12));
      tiny.push(row);
    }
    collapsed.at("latent").set("variance", tiny);
    // The sparse reader is single-output; with shared kernel, Z and noise the
    // multi-output dtcvar bound is the sum of the per-column bounds.
    const CJson& Y = doc.at("data").at("Y");
    double sparseBound = 0.0;
    for(size_t col = 0; col < Y.at(0).size(); ++col)
    {
      CJson sparse = doc;
      sparse.set("type", CJson::makeString("models.sparse_gp_regression"));
      sparse.set("input_dim", CJson::makeNumber(static_cast<double>(mean.at(0).size())));
      sparse.set("output_dim", CJson::makeNumber(1.0));
      CJson y = CJson::makeArray();
      for(size_t i = 0; i < Y.size(); ++i)
      {
        CJson row = CJson::makeArray();
        row.push(Y.at(i).at(col));
        y.push(row);
      }
      sparse.at("data").set("X", mean);
      sparse.at("data").set("Y", y);
      sparse.erase("latent");
      sparse.erase("x-reference");
      sparse.erase("x-query");
      sparseBound += CInterchange::fromJson(sparse)->logLikelihood();
    }
    // CGp's dtcvar adds Kuu jitter only when the factorisation fails; the latent reader
    // always adds 1e-6 to match GPy VarDTC, which alone moves this bound by ~2e-3.
    auto c = CInterchangeLatent::fromJson(collapsed);
    c->model().setKuuJitter(0.0);
    expectNear(c->boundWithoutKl(), sparseBound, 1e-8,
               path + ": S -> 0 bound equals the summed dtcvar sparse bounds at X = mu");
  }

  // Monte Carlo psi statistics under X_n ~ N(mu_n, diag S_n) agree with the analytic ones.
  {
    const CBayesGplvm& bm = m->model();
    const CKern* kern = bm.getKern();
    const CMatrix& mu = bm.getMu();
    const CMatrix& S = bm.getS();
    const CMatrix& Z = bm.getZ();
    const unsigned int n = mu.getRows(), q = mu.getCols(), nz = Z.getRows();
    const unsigned int T = 20000;
    std::mt19937 rng(1234);
    std::normal_distribution<double> gauss(0.0, 1.0);
    CMatrix Xs(T, q), K(T, nz), d(T, 1);
    vector<double> psi2Mean(nz * nz, 0.0), psi2Var(nz * nz, 0.0);
    bool ok0 = true, ok1 = true, ok2 = true;
    double worst = 0.0;
    for(unsigned int i = 0; i < n; ++i)
    {
      for(unsigned int t = 0; t < T; ++t)
        for(unsigned int j = 0; j < q; ++j)
          Xs.setVal(mu.getVal(i, j) + std::sqrt(S.getVal(i, j)) * gauss(rng), t, j);
      kern->compute(K, Xs, Z);
      kern->diagCompute(d, Xs);
      double s0 = 0.0, ss0 = 0.0;
      for(unsigned int t = 0; t < T; ++t)
      {
        s0 += d.getVal(t, 0);
        ss0 += d.getVal(t, 0) * d.getVal(t, 0);
      }
      const double m0 = s0 / T, se0 = std::sqrt(std::max(ss0 / T - m0 * m0, 0.0) / T);
      ok0 = ok0 && std::fabs(m0 - psi0.getVal(i, 0)) <= 5.0 * se0 + 1e-10;
      for(unsigned int a = 0; a < nz; ++a)
      {
        double s1 = 0.0, ss1 = 0.0;
        for(unsigned int t = 0; t < T; ++t)
        {
          s1 += K.getVal(t, a);
          ss1 += K.getVal(t, a) * K.getVal(t, a);
        }
        const double m1 = s1 / T, se1 = std::sqrt(std::max(ss1 / T - m1 * m1, 0.0) / T);
        worst = std::max(worst, std::fabs(m1 - psi1.getVal(i, a)) / (se1 + 1e-300));
        ok1 = ok1 && std::fabs(m1 - psi1.getVal(i, a)) <= 5.0 * se1 + 1e-10;
        for(unsigned int b = 0; b < nz; ++b)
        {
          double s2 = 0.0, ss2 = 0.0;
          for(unsigned int t = 0; t < T; ++t)
          {
            const double v = K.getVal(t, a) * K.getVal(t, b);
            s2 += v;
            ss2 += v * v;
          }
          const double m2 = s2 / T;
          psi2Mean[a * nz + b] += m2;
          psi2Var[a * nz + b] += std::max(ss2 / T - m2 * m2, 0.0) / T;
        }
      }
    }
    for(unsigned int a = 0; a < nz; ++a)
      for(unsigned int b = 0; b < nz; ++b)
        ok2 = ok2 && std::fabs(psi2Mean[a * nz + b] - psi2.getVal(a, b))
                       <= 5.0 * std::sqrt(psi2Var[a * nz + b]) + 1e-10;
    expect(ok0, path + ": Monte Carlo psi0 within 5 standard errors");
    expect(ok1, path + ": Monte Carlo psi1 within 5 standard errors (worst "
                + std::to_string(worst) + ")");
    expect(ok2, path + ": Monte Carlo psi2 within 5 standard errors");
  }

  // Central differences on the bound over every optimised parameter (kernel, noise, Z, mu, S).
  {
    CBayesGplvm& bm = m->model();
    const unsigned int np = bm.getOptNumParams();
    CMatrix p(1, np), g(1, np);
    bm.getOptParams(p);
    bm.logLikelihoodGradient(g);
    const double h = 1e-6;
    double worst = 0.0;
    for(unsigned int k = 0; k < np; ++k)
    {
      const double p0 = p.getVal(k);
      p.setVal(p0 + h, k);
      bm.setOptParams(p);
      const double up = bm.logLikelihood();
      p.setVal(p0 - h, k);
      bm.setOptParams(p);
      const double down = bm.logLikelihood();
      p.setVal(p0, k);
      const double fd = (up - down) / (2.0 * h);
      const double an = g.getVal(k);
      worst = std::max(worst, std::fabs(fd - an) / std::max(1.0, std::max(std::fabs(fd), std::fabs(an))));
    }
    bm.setOptParams(p);
    expect(worst <= 1e-5, path + ": analytic gradient matches central differences on "
                          + std::to_string(np) + " parameters (worst relative error "
                          + std::to_string(worst) + ")");
  }

  auto m2 = CInterchangeLatent::fromJson(m->toJson());
  // ARD lengthscale <-> inverseWidth/inputScale is exact in theory but the
  // round trip through natural units can move the bound by a few ulps.
  expectNear(m2->boundWithoutKl(), m->boundWithoutKl(), 1e-9, path + ": toJson round trip bound");
  expectNear(m2->kl(), m->kl(), 1e-12, path + ": toJson round trip kl");

  // Refusals.
  expect(throwsWith([&] {
    CJson d = doc; d.set("type", CJson::makeString("models.gplvm"));
    CInterchangeLatent::fromJson(d);
  }, "not supported yet"), "negative: models.gplvm refused");
  expect(throwsWith([&] {
    CJson d = doc; d.at("data").set("X", CJson::parse("[[0,0]]"));
    CInterchangeLatent::fromJson(d);
  }, "data.X"), "negative: Bayesian GP-LVM refuses data.X");
  expect(throwsWith([&] {
    CJson d = doc; d.set("approximation", CJson::makeString("fitc"));
    CInterchangeLatent::fromJson(d);
  }, "dtcvar"), "negative: Bayesian GP-LVM requires dtcvar");
  expect(throwsWith([&] {
    CJson d = doc;
    CJson badRow = CJson::makeArray();
    badRow.push(CJson::makeNumber(-0.1));
    badRow.push(CJson::makeNumber(0.3));
    CJson bad = CJson::makeArray();
    bad.push(badRow);
    const CJson& var = doc.at("latent").at("variance");
    for(size_t i = 1; i < var.size(); ++i)
      bad.push(var.at(i));
    d.at("latent").set("variance", bad);
    CInterchangeLatent::fromJson(d);
  }, "positive"), "negative: non-positive latent.variance");
  expect(throwsWith([&] {
    CInterchange::fromJson(doc);
  }, "CInterchangeLatent"), "negative: GP reader refuses bayesian_gplvm");
}

void testYamlReading(const string& dir)
{
  const char* names[] = {"ftc_rbf_white", "dtcvar_ard_data", "ftc_prod_matern52", "fitc_matern52",
                         "ftc_icm", "ftc_lcm", "ftc_standardize", "laplace_bernoulli", "laplace_poisson"};
  for(const char* n : names)
  {
    const string y = dir + "/" + n + ".yaml", j = dir + "/" + n + ".json";
#ifdef GPC_YAML
    expect(CJson::parseFile(y).dump(-1) == CJson::parseFile(j).dump(-1), string(n) + ": YAML parses to the same document as its JSON twin");
    auto a = CInterchange::fromFile(y), b = CInterchange::fromFile(j);
    expectNear(a->logLikelihood(), b->logLikelihood(), 1e-12, string(n) + ": YAML and JSON models agree");
#else
    bool refused = false;
    try { CJson::parseFile(y); } catch(ndlexceptions::Error& e) {
      refused = string(e.getMessage()).find("YAML=1") != string::npos;
    }
    expect(refused, string(n) + ": YAML refused with a rebuild hint when built without GPC_YAML");
#endif
  }
}

int main(int argc, char** argv)
{
  // Goldens live in gp-scuderia; GPc CI does not check it out, so the golden checks are skipped
  // (loudly) when the directory is absent. Pass it as argv[1] or set GPSCUDERIA_EXAMPLES.
  const char* envDir = getenv("GPSCUDERIA_EXAMPLES");
  const string dir = argc > 1 ? argv[1] : (envDir ? envDir : "../gp-scuderia/examples");
  const bool haveGoldens = ifstream((dir + "/ftc_rbf_white.json").c_str()).good();
  try
  {
    testJson();
    testAnalytic();
    testWhiteIsAdditive();
    testNegative();
    testSparseLinalgDefaultOmit();
    testModelStreamRoundTrip();
    if(!haveGoldens)
      cout << "SKIP: golden checks (no examples under " << dir << "; set GPSCUDERIA_EXAMPLES)" << endl;
    else {
    checkGolden(dir + "/ftc_rbf_white.json");
    checkGolden(dir + "/dtcvar_ard_data.json");
    checkGolden(dir + "/ftc_prod_matern52.json");
    checkGolden(dir + "/fitc_matern52.json");
    testProdMatern52ModelStream(dir + "/ftc_prod_matern52.json");
    testWhiteModelStream(dir + "/ftc_rbf_white.json", dir + "/ftc_standardize.json");
    checkGolden(dir + "/ftc_icm.json");
    checkGolden(dir + "/ftc_lcm.json");
    testCoregionalisation(dir + "/ftc_icm.json", dir + "/ftc_lcm.json");
    checkGolden(dir + "/laplace_bernoulli.json");
    checkGolden(dir + "/laplace_poisson.json");
    testLaplaceModelStream(dir + "/laplace_bernoulli.json");
    testLaplaceModelStream(dir + "/laplace_poisson.json");
    // CIP-0009: mean.linear_basis rewritten to bias/linear (+ constant mean).
    checkGolden(dir + "/ftc_linear_gaussian_prior_diag.json");
    checkGolden(dir + "/ftc_linear_intercept_fixed.json");
    // gp-scuderia CIP-0006 / GPc CIP-0016: Bayesian GP-LVM.
    {
      const string latent = dir + "/latent/bgplvm_rbf_ard.json";
      if(ifstream(latent.c_str()).good())
        testBayesianGplvm(latent);
      else
        cout << "SKIP: " << latent << " (latent golden absent)" << endl;
    }
    testYamlReading(dir);
    }
  }
  catch(ndlexceptions::Error& e)
  {
    cout << "FAIL: unexpected exception: " << e.getMessage() << endl;
    failures++;
  }
  cout << (failures ? "FAILED" : "ALL PASSED") << " (" << failures << " failures)" << endl;
  return failures ? 1 : 0;
}
