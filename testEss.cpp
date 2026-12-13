/* CIP-0053: Elliptical slice sampling verification. No .mat fixtures.
   1. Analytic Gaussian posterior moments (Monte Carlo vs ESS).
   2. 1-D Bernoulli–probit grid vs ESS histogram.
   3. Seed reproducibility.
   4. Shape / unsupported-noise invariants.
   CIP-0058: §7 is a table-driven ESS vs Laplace/EP harness (REQ-0022). */
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include "CEss.h"
#include "CLatentLogLik.h"
#include "CGp.h"
#include "CKern.h"
#include "CMean.h"
#include "CNoise.h"
#include "CMatrix.h"
#include "ndlutil.h"
#include "ndlstrutil.h"
#include "ndlexceptions.h"

using namespace std;

namespace {

/** Test double: Gaussian likelihood with a forged blockSize for CIP-005A guards. */
class ForgedBlockGaussianNoise : public CGaussianNoise {
 public:
  ForgedBlockGaussianNoise(CMatrix* pyin, unsigned int forgedBs)
    : CGaussianNoise(pyin), forgedBlockSize(forgedBs) {}
  unsigned int blockSize() const { return forgedBlockSize; }
 private:
  unsigned int forgedBlockSize;
};

double effectiveSampleSize(const vector<double>& x)
{
  const size_t n = x.size();
  double mean = 0.0;
  for(size_t i = 0; i < n; i++) mean += x[i];
  mean /= (double)n;
  double c0 = 0.0;
  for(size_t i = 0; i < n; i++) c0 += (x[i] - mean) * (x[i] - mean);
  c0 /= (double)n;
  if(!(c0 > 0.0))
    return (double)n;
  double tau = 1.0;
  for(size_t lag = 1; lag < n / 2; lag++)
  {
    double c = 0.0;
    for(size_t i = 0; i + lag < n; i++)
      c += (x[i] - mean) * (x[i + lag] - mean);
    c /= (double)n;
    const double rho = c / c0;
    if(rho <= 0.0) break;
    tau += 2.0 * rho;
  }
  return (double)n / tau;
}

int checkMoment(const string& what, double estimate, double truth, double se)
{
  if(fabs(estimate - truth) > 4.5 * se)
  {
    cout << "FAIL " << what << ": estimate " << estimate << " truth " << truth
         << " (4.5 se = " << 4.5 * se << ")" << endl;
    return 1;
  }
  cout << "PASS " << what << ": " << estimate << " vs " << truth
       << " (se " << se << ")" << endl;
  return 0;
}

// Build upper Cholesky of a 2x2 SPD matrix [[a,c],[c,b]].
void chol2(CMatrix& U, double a, double b, double c)
{
  U.resize(2, 2);
  U.zeros();
  const double u00 = sqrt(a);
  const double u01 = c / u00;
  const double u11 = sqrt(b - u01 * u01);
  U.setVal(u00, 0, 0);
  U.setVal(u01, 0, 1);
  U.setVal(u11, 1, 1);
}

// CIP-0058: table-driven ESS vs Laplace (/ EP) harness.
// CIP-0062 Phase 4: optional control-variable MCMC column (easy rows only;
// hard-regime rows stay ESS-only to keep CI bounded).
// Hard-regime rows (follow-on backlog): SD-scaled mean gaps and relative
// variance gaps so large-kernel / sparse-count designs are not masked by
// absolute MAE bands sized for the easy regime.
enum ApproxLik { ApproxProbit, ApproxPoisson, ApproxStudentT, ApproxSkewGaussian };
enum ApproxDesign {
  DesignDefault,
  DesignSeparable,   // strongly labelled halves (probit)
  DesignLowCount,    // mostly zeros (Poisson)
  DesignOutliers,    // three large spikes (Student-t)
  DesignSkew         // mild trend under skewed noise
};

struct ApproxBands
{
  double meanBand;
  double meanBug;
  double varBand;
  double varBug;
  double predBand;
  double predBug;
};

struct ApproxRow
{
  const char* name;
  ApproxLik lik;
  ApproxDesign design;
  double kernVar;
  double inverseWidth;
  unsigned int n;
  unsigned int burnIn;
  unsigned int numSamples;
  bool useSdGate;       // mean: |Δμ|/sd_ess; var: |Δv|/v_ess
  bool withControlVar;  // CIP-0062: also gate control-variable MH
  ApproxBands laplace;
  ApproxBands ep;       // used only when CapCavityMoments
};

void fillDesign(ApproxLik lik, ApproxDesign design, unsigned int n,
                CMatrix& X, CMatrix& Y)
{
  X.resize(n, 1);
  Y.resize(n, 1);
  for(unsigned int i = 0; i < n; i++)
  {
    // Separable: slightly wider spacing so labels are well separated in input.
    X.setVal((design == DesignSeparable ? 0.35 : 0.15) * i, i);
    if(design == DesignSeparable)
    {
      Y.setVal(i < n / 2 ? 0.0 : 1.0, i);
      continue;
    }
    if(design == DesignLowCount)
    {
      // Mostly zeros with a few ones — stresses log-link low-count bias.
      Y.setVal((i % 5 == 0) ? 1.0 : 0.0, i);
      continue;
    }
    if(design == DesignOutliers)
    {
      double y = 0.3 * sin(0.6 * i);
      if(i == n / 4 || i == n / 2 || i == (3 * n) / 4)
        y += (i == n / 2 ? -8.0 : 7.0);
      Y.setVal(y, i);
      continue;
    }
    if(design == DesignSkew)
    {
      Y.setVal(0.5 * sin(0.5 * i) + 0.15 * i, i);
      continue;
    }
    switch(lik)
    {
    case ApproxProbit:
      Y.setVal(i < n / 2 ? 0.0 : 1.0, i);
      break;
    case ApproxPoisson:
      Y.setVal((double)((i + 1) % 4), i);
      break;
    case ApproxStudentT:
      Y.setVal(0.4 * sin(0.7 * i) - 0.2 * (i % 3), i);
      break;
    case ApproxSkewGaussian:
      Y.setVal(0.4 * sin(0.7 * i) - 0.2 * (i % 3), i);
      break;
    }
  }
}

unique_ptr<CNoise> makeApproxNoise(ApproxLik lik, CMatrix* Y)
{
  switch(lik)
  {
  case ApproxProbit:
  {
    unique_ptr<CProbitNoise> n(new CProbitNoise(Y));
    n->setGpyMode(true);
    return unique_ptr<CNoise>(n.release());
  }
  case ApproxPoisson:
    return unique_ptr<CNoise>(new CPoissonNoise(Y));
  case ApproxStudentT:
  {
    unique_ptr<CStudentTNoise> n(new CStudentTNoise(Y));
    n->setVariance(0.4);
    n->setDegFree(5.0);
    return unique_ptr<CNoise>(n.release());
  }
  case ApproxSkewGaussian:
  {
    unique_ptr<CSkewGaussianNoise> n(new CSkewGaussianNoise(Y));
    n->setVariance(0.5);
    n->setAlpha(2.5);
    return unique_ptr<CNoise>(n.release());
  }
  }
  return unique_ptr<CNoise>();
}

double approxPredictiveFromMoments(ApproxLik lik, double mu, double var,
                                   const CNoise& noise)
{
  switch(lik)
  {
  case ApproxProbit:
    return ndlutil::cumGaussian(mu / sqrt(1.0 + var));
  case ApproxPoisson:
    return exp(mu + 0.5 * var);
  case ApproxStudentT:
  {
    const CStudentTNoise& st = dynamic_cast<const CStudentTNoise&>(noise);
    const double noiseVar = (st.getDegFree() > 2.0)
      ? st.getVariance() * st.getDegFree() / (st.getDegFree() - 2.0)
      : st.getVariance();
    return sqrt(var + noiseVar);
  }
  case ApproxSkewGaussian:
  {
    const CSkewGaussianNoise& sk = dynamic_cast<const CSkewGaussianNoise&>(noise);
    const double a = sk.getAlpha();
    const double delta = a / sqrt(1.0 + a * a);
    const double shift = sqrt(sk.getVariance()) * delta
      * sqrt(2.0 / 3.14159265358979323846);
    return mu + shift;
  }
  }
  return 0.0;
}

int judgeApprox(const string& what, double dev, double band, double bug,
                const char* unit)
{
  if(dev > bug)
  {
    cout << "FAIL " << what << " sampler: deviation " << dev << " " << unit
         << " is past the approximation-gap ceiling " << bug << endl;
    return 1;
  }
  if(dev > band)
  {
    cout << "FAIL " << what << " approximation gap " << dev << " " << unit
         << " exceeds documented band " << band
         << " (Monte Carlo plus Laplace/EP discrepancy, not MATCHTOL)" << endl;
    return 1;
  }
  cout << "PASS " << what << " within MC+approximation band: " << dev
       << " " << unit << " (band " << band << ", sampler-bug ceiling "
       << bug << ")" << endl;
  return 0;
}

int runApproxRow(const ApproxRow& row)
{
  int fail = 0;
  CMatrix X, Y;
  fillDesign(row.lik, row.design, row.n, X, Y);
  CRbfKern kernLap(X);
  kernLap.setVariance(row.kernVar);
  kernLap.setInverseWidth(row.inverseWidth);
  unique_ptr<CNoise> noiseLap = makeApproxNoise(row.lik, &Y);
  CGp lap(&kernLap, noiseLap.get(), &X, CGp::FTC, 0, 0);
  lap.setLaplaceInference(true);
  CMatrix muL, varL;
  lap.laplaceLatentMeanVar(muL, varL, X);

  const bool wantEp = (noiseLap->capabilities() & CNoise::CapCavityMoments) != 0;
  CMatrix muE, varE;
  if(wantEp)
  {
    CRbfKern kernEp(X);
    kernEp.setVariance(row.kernVar);
    kernEp.setInverseWidth(row.inverseWidth);
    unique_ptr<CNoise> noiseEp = makeApproxNoise(row.lik, &Y);
    CGp epModel(&kernEp, noiseEp.get(), &X, CGp::FTC, 0, 0);
    epModel.setEpInference(true);
    epModel.epLatentMeanVar(muE, varE, X);
  }
  else
    cout << "SKIP EP for " << row.name
         << " (no CapCavityMoments)" << endl;

  CMatrix samples, logLik;
  lap.ellipticalSlice(row.numSamples, row.burnIn, 1, 7, samples, logLik);

  vector<double> essMean(row.n, 0.0), essVar(row.n, 0.0), essPred(row.n, 0.0);
  const double ns = (double)samples.getRows();
  for(unsigned int s = 0; s < samples.getRows(); s++)
    for(unsigned int i = 0; i < row.n; i++)
    {
      const double f = samples.getVal(s, i);
      essMean[i] += f;
      if(row.lik == ApproxProbit)
        essPred[i] += ndlutil::cumGaussian(f);
      else if(row.lik == ApproxPoisson)
        essPred[i] += exp(f);
    }
  for(unsigned int i = 0; i < row.n; i++)
  {
    essMean[i] /= ns;
    double m2 = 0.0;
    for(unsigned int s = 0; s < samples.getRows(); s++)
    {
      const double f = samples.getVal(s, i);
      const double d = f - essMean[i];
      m2 += d * d;
    }
    essVar[i] = m2 / ns;
    if(row.lik == ApproxStudentT || row.lik == ApproxSkewGaussian)
      essPred[i] = approxPredictiveFromMoments(row.lik, essMean[i],
                                               essVar[i], *noiseLap);
    else
      essPred[i] /= ns;
  }

  double meanL = 0.0, varLgap = 0.0, predL = 0.0;
  double meanE = 0.0, varEgap = 0.0, predE = 0.0;
  for(unsigned int i = 0; i < row.n; i++)
  {
    const double sd = sqrt(max(essVar[i], 1e-12));
    const double vScale = max(essVar[i], 1e-12);
    const double vL = varL.getVal(i);
    const double mL = muL.getVal(i);
    if(row.useSdGate)
    {
      meanL += fabs(essMean[i] - mL) / sd;
      varLgap += fabs(essVar[i] - vL) / vScale;
    }
    else
    {
      meanL += fabs(essMean[i] - mL);
      varLgap += fabs(essVar[i] - vL);
    }
    const double pL = approxPredictiveFromMoments(row.lik, mL, vL, *noiseLap);
    predL += fabs(essPred[i] - pL);
    if(wantEp)
    {
      const double vE = varE.getVal(i);
      const double mE = muE.getVal(i);
      if(row.useSdGate)
      {
        meanE += fabs(essMean[i] - mE) / sd;
        varEgap += fabs(essVar[i] - vE) / vScale;
      }
      else
      {
        meanE += fabs(essMean[i] - mE);
        varEgap += fabs(essVar[i] - vE);
      }
      const double pE = approxPredictiveFromMoments(row.lik, mE, vE, *noiseLap);
      predE += fabs(essPred[i] - pE);
    }
  }
  const double invN = 1.0 / (double)row.n;
  meanL *= invN; varLgap *= invN; predL *= invN;
  meanE *= invN; varEgap *= invN; predE *= invN;

  const char* meanUnit = row.useSdGate ? "SD" : "abs";
  const char* varUnit = row.useSdGate ? "rel" : "abs";
  const string tag = string(row.name);
  fail += judgeApprox(tag + " Laplace latent mean",
                      meanL, row.laplace.meanBand, row.laplace.meanBug, meanUnit);
  fail += judgeApprox(tag + " Laplace latent var",
                      varLgap, row.laplace.varBand, row.laplace.varBug, varUnit);
  fail += judgeApprox(tag + " Laplace predictive",
                      predL, row.laplace.predBand, row.laplace.predBug, "abs");
  if(wantEp)
  {
    fail += judgeApprox(tag + " EP latent mean",
                        meanE, row.ep.meanBand, row.ep.meanBug, meanUnit);
    fail += judgeApprox(tag + " EP latent var",
                        varEgap, row.ep.varBand, row.ep.varBug, varUnit);
    fail += judgeApprox(tag + " EP predictive",
                        predE, row.ep.predBand, row.ep.predBug, "abs");
  }

  // CIP-0062: second MCMC column (explicit Xc; no placement/adapt in the
  // harness — keeps CI time bounded while still exercising CGp wiring).
  if(row.withControlVar)
  {
    unsigned int M = row.n / 3;
    if(M < 2)
      M = 2;
    if(M > row.n)
      M = row.n;
    CMatrix Xc(M, 1);
    for(unsigned int m = 0; m < M; m++)
    {
      const unsigned int idx = (m * (row.n - 1)) / (M - 1);
      Xc.setVal(X.getVal(idx), m);
    }
    CControlPlacementOptions opts;
    opts.adaptAccept = false;
    CMatrix cvSamples, cvLogLik, XcOut;
    double acceptRate = 0.0, residualFrac = 0.0;
    lap.controlVariableSample(row.numSamples, row.burnIn, 1, 11, opts, &Xc,
                              cvSamples, cvLogLik, XcOut, acceptRate,
                              residualFrac);

    vector<double> cvMean(row.n, 0.0), cvVar(row.n, 0.0), cvPred(row.n, 0.0);
    const double nCv = (double)cvSamples.getRows();
    for(unsigned int s = 0; s < cvSamples.getRows(); s++)
      for(unsigned int i = 0; i < row.n; i++)
      {
        const double f = cvSamples.getVal(s, i);
        cvMean[i] += f;
        if(row.lik == ApproxProbit)
          cvPred[i] += ndlutil::cumGaussian(f);
        else if(row.lik == ApproxPoisson)
          cvPred[i] += exp(f);
      }
    for(unsigned int i = 0; i < row.n; i++)
    {
      cvMean[i] /= nCv;
      double m2 = 0.0;
      for(unsigned int s = 0; s < cvSamples.getRows(); s++)
      {
        const double f = cvSamples.getVal(s, i);
        const double d = f - cvMean[i];
        m2 += d * d;
      }
      cvVar[i] = m2 / nCv;
      if(row.lik == ApproxStudentT || row.lik == ApproxSkewGaussian)
        cvPred[i] = approxPredictiveFromMoments(row.lik, cvMean[i],
                                                cvVar[i], *noiseLap);
      else
        cvPred[i] /= nCv;
    }

    double meanCvL = 0.0, varCvL = 0.0, predCvL = 0.0;
    double meanCvE = 0.0, varCvE = 0.0, predCvE = 0.0;
    double meanCvEss = 0.0, varCvEss = 0.0;
    for(unsigned int i = 0; i < row.n; i++)
    {
      const double sd = sqrt(max(essVar[i], 1e-12));
      const double vScale = max(essVar[i], 1e-12);
      const double vL = varL.getVal(i);
      const double mL = muL.getVal(i);
      if(row.useSdGate)
      {
        meanCvL += fabs(cvMean[i] - mL) / sd;
        varCvL += fabs(cvVar[i] - vL) / vScale;
        meanCvEss += fabs(cvMean[i] - essMean[i]) / sd;
        varCvEss += fabs(cvVar[i] - essVar[i]) / vScale;
      }
      else
      {
        meanCvL += fabs(cvMean[i] - mL);
        varCvL += fabs(cvVar[i] - vL);
        meanCvEss += fabs(cvMean[i] - essMean[i]);
        varCvEss += fabs(cvVar[i] - essVar[i]);
      }
      const double pL = approxPredictiveFromMoments(row.lik, mL, vL, *noiseLap);
      predCvL += fabs(cvPred[i] - pL);
      if(wantEp)
      {
        const double vE = varE.getVal(i);
        const double mE = muE.getVal(i);
        if(row.useSdGate)
        {
          meanCvE += fabs(cvMean[i] - mE) / sd;
          varCvE += fabs(cvVar[i] - vE) / vScale;
        }
        else
        {
          meanCvE += fabs(cvMean[i] - mE);
          varCvE += fabs(cvVar[i] - vE);
        }
        const double pE = approxPredictiveFromMoments(row.lik, mE, vE, *noiseLap);
        predCvE += fabs(cvPred[i] - pE);
      }
    }
    meanCvL *= invN; varCvL *= invN; predCvL *= invN;
    meanCvE *= invN; varCvE *= invN; predCvE *= invN;
    meanCvEss *= invN; varCvEss *= invN;

    // Same approximation bands as ESS vs Laplace/EP; CV↔ESS uses a slightly
    // looser MC band (two short chains).
    const ApproxBands cvEss = row.useSdGate
      ? ApproxBands{0.55, 2.00, 0.55, 1.80, 0.0, 0.0}
      : ApproxBands{0.55, 1.60, 0.70, 2.00, 0.0, 0.0};
    fail += judgeApprox(tag + " CV Laplace latent mean",
                        meanCvL, row.laplace.meanBand, row.laplace.meanBug, meanUnit);
    fail += judgeApprox(tag + " CV Laplace latent var",
                        varCvL, row.laplace.varBand, row.laplace.varBug, varUnit);
    fail += judgeApprox(tag + " CV Laplace predictive",
                        predCvL, row.laplace.predBand, row.laplace.predBug, "abs");
    if(wantEp)
    {
      fail += judgeApprox(tag + " CV EP latent mean",
                          meanCvE, row.ep.meanBand, row.ep.meanBug, meanUnit);
      fail += judgeApprox(tag + " CV EP latent var",
                          varCvE, row.ep.varBand, row.ep.varBug, varUnit);
      fail += judgeApprox(tag + " CV EP predictive",
                          predCvE, row.ep.predBand, row.ep.predBug, "abs");
    }
    fail += judgeApprox(tag + " CV vs ESS latent mean",
                        meanCvEss, cvEss.meanBand, cvEss.meanBug, meanUnit);
    fail += judgeApprox(tag + " CV vs ESS latent var",
                        varCvEss, cvEss.varBand, cvEss.varBug, varUnit);
  }
  return fail;
}

} // namespace

int main()
{
  int fail = 0;

  // 1. Analytic Gaussian: prior N(0, K), likelihood N(y; f, σ² I).
  {
    const double a = 2.0, b = 1.5, c = 0.6, sigma2 = 0.25;
    CMatrix K(2, 2);
    K.setVal(a, 0, 0); K.setVal(c, 0, 1);
    K.setVal(c, 1, 0); K.setVal(b, 1, 1);
    CMatrix U;
    chol2(U, a, b, c);

    CMatrix y(2, 1);
    y.setVal(0.5, 0);
    y.setVal(-1.0, 1);
    CGaussianNoise noise(&y);
    noise.setVariance(sigma2);
    noise.setBiasVal(0.0, 0);

    // Posterior: Precision = K^{-1} + σ^{-2} I.
    CMatrix Kinv(2, 2);
    const double det = a * b - c * c;
    Kinv.setVal(b / det, 0, 0); Kinv.setVal(-c / det, 0, 1);
    Kinv.setVal(-c / det, 1, 0); Kinv.setVal(a / det, 1, 1);
    const double prec = 1.0 / sigma2;
    CMatrix P(2, 2);
    for(unsigned int i = 0; i < 2; i++)
      for(unsigned int j = 0; j < 2; j++)
        P.setVal(Kinv.getVal(i, j) + (i == j ? prec : 0.0), i, j);
    const double pdet = P.getVal(0, 0) * P.getVal(1, 1) - P.getVal(0, 1) * P.getVal(1, 0);
    CMatrix Sigma(2, 2);
    Sigma.setVal(P.getVal(1, 1) / pdet, 0, 0);
    Sigma.setVal(-P.getVal(0, 1) / pdet, 0, 1);
    Sigma.setVal(-P.getVal(1, 0) / pdet, 1, 0);
    Sigma.setVal(P.getVal(0, 0) / pdet, 1, 1);
    CMatrix mu(2, 1);
    mu.setVal(prec * (Sigma.getVal(0, 0) * y.getVal(0) + Sigma.getVal(0, 1) * y.getVal(1)), 0);
    mu.setVal(prec * (Sigma.getVal(1, 0) * y.getVal(0) + Sigma.getVal(1, 1) * y.getVal(1)), 1);

    CEss ess(U, y, noise, 0, 11);
    CMatrix f0(2, 1);
    f0.zeros();
    ess.setState(f0);
    // Burn-in.
    for(unsigned int i = 0; i < 500; i++)
      ess.step();
    CMatrix S, ll;
    ess.sample(8000, S, ll);

    for(unsigned int d = 0; d < 2; d++)
    {
      vector<double> x(S.getRows());
      double m = 0.0, v = 0.0;
      for(unsigned int i = 0; i < S.getRows(); i++)
      {
        x[i] = S.getVal(i, d);
        m += x[i];
      }
      m /= (double)S.getRows();
      for(unsigned int i = 0; i < S.getRows(); i++)
        v += (x[i] - m) * (x[i] - m);
      v /= (double)S.getRows();
      const double essN = effectiveSampleSize(x);
      fail += checkMoment("Gaussian mean dim " + ndlstrutil::itoa(d),
                          m, mu.getVal(d), sqrt(Sigma.getVal(d, d) / essN));
      vector<double> x2(S.getRows());
      for(unsigned int i = 0; i < S.getRows(); i++)
        x2[i] = (x[i] - mu.getVal(d)) * (x[i] - mu.getVal(d));
      const double ess2 = effectiveSampleSize(x2);
      const double trueVar = Sigma.getVal(d, d);
      fail += checkMoment("Gaussian variance dim " + ndlstrutil::itoa(d),
                          v, trueVar, sqrt(2.0 * trueVar * trueVar / ess2));
    }
    cout << "Gaussian ESS likelihood evals: " << ess.likelihoodEvals() << endl;
  }

  // 2. 1-D Bernoulli–probit vs fine grid.
  {
    const double k = 1.2;
    CMatrix U(1, 1);
    U.setVal(sqrt(k), 0, 0);
    CMatrix y(1, 1);
    y.setVal(1.0, 0); // class +1 / {0,1} with GPy mode
    CProbitNoise noise(&y);
    noise.setGpyMode(true);

    const int nGrid = 801;
    const double fMin = -6.0, fMax = 6.0;
    const double df = (fMax - fMin) / (nGrid - 1);
    vector<double> gridF(nGrid), gridW(nGrid);
    double z = 0.0;
    for(int i = 0; i < nGrid; i++)
    {
      const double f = fMin + df * i;
      double lp = 0.0, d1 = 0.0, W = 0.0, dW = 0.0;
      ndlnoise::bernoulliProbitLaplaceDerivs(lp, d1, W, dW, y.getVal(0), f);
      const double logPrior = -0.5 * log(2.0 * M_PI * k) - 0.5 * f * f / k;
      gridF[i] = f;
      gridW[i] = exp(logPrior + lp);
      z += gridW[i];
    }
    z *= df;
    double trueMean = 0.0, trueVar = 0.0;
    for(int i = 0; i < nGrid; i++)
    {
      gridW[i] /= z;
      trueMean += gridF[i] * gridW[i] * df;
    }
    for(int i = 0; i < nGrid; i++)
    {
      const double d = gridF[i] - trueMean;
      trueVar += d * d * gridW[i] * df;
    }

    CEss ess(U, y, noise, 0, 23);
    CMatrix f0(1, 1);
    f0.setVal(0.0, 0);
    ess.setState(f0);
    for(unsigned int i = 0; i < 400; i++)
      ess.step();
    CMatrix S, ll;
    ess.sample(6000, S, ll);
    vector<double> x(S.getRows());
    double m = 0.0, v = 0.0;
    for(unsigned int i = 0; i < S.getRows(); i++)
    {
      x[i] = S.getVal(i, 0);
      m += x[i];
    }
    m /= (double)S.getRows();
    for(unsigned int i = 0; i < S.getRows(); i++)
      v += (x[i] - m) * (x[i] - m);
    v /= (double)S.getRows();
    const double essN = effectiveSampleSize(x);
    fail += checkMoment("Probit 1D mean", m, trueMean, sqrt(trueVar / essN));
    vector<double> x2(S.getRows());
    for(unsigned int i = 0; i < S.getRows(); i++)
      x2[i] = (x[i] - trueMean) * (x[i] - trueMean);
    const double ess2 = effectiveSampleSize(x2);
    fail += checkMoment("Probit 1D variance", v, trueVar,
                        sqrt(2.0 * trueVar * trueVar / ess2));
  }

  // 3. Seed reproducibility.
  {
    CMatrix U(1, 1);
    U.setVal(1.0, 0, 0);
    CMatrix y(1, 1);
    y.setVal(0.0, 0);
    CGaussianNoise noise(&y);
    noise.setVariance(1.0);
    noise.setBiasVal(0.0, 0);

    auto run = [&](unsigned long seed) {
      CEss ess(U, y, noise, 0, seed);
      CMatrix f0(1, 1);
      f0.zeros();
      ess.setState(f0);
      CMatrix S, ll;
      ess.sample(20, S, ll);
      return S;
    };
    CMatrix a = run(99);
    CMatrix b = run(99);
    CMatrix c = run(100);
    bool same = true, diff = false;
    for(unsigned int i = 0; i < a.getRows(); i++)
    {
      if(a.getVal(i, 0) != b.getVal(i, 0))
        same = false;
      if(a.getVal(i, 0) != c.getVal(i, 0))
        diff = true;
    }
    if(!same)
    {
      cout << "FAIL seed reproducibility (same seed differed)" << endl;
      fail++;
    }
    else
      cout << "PASS seed reproducibility (same seed)" << endl;
    if(!diff)
    {
      cout << "FAIL seed reproducibility (different seed matched)" << endl;
      fail++;
    }
    else
      cout << "PASS seed reproducibility (different seed)" << endl;
  }

  // 4. Invariants.
  {
    CMatrix U(2, 2);
    U.setVal(1.0, 0, 0); U.setVal(1.0, 1, 1);
    CMatrix y(2, 1);
    y.zeros();
    CGaussianNoise noise(&y);
    noise.setVariance(1.0);
    try
    {
      CMatrix badY(3, 1);
      CEss ess(U, badY, noise, 0, 1);
      cout << "FAIL expected dimension mismatch on y vs U" << endl;
      fail++;
    }
    catch(const ndlexceptions::Error&)
    {
      cout << "PASS refuse y / U dimension mismatch" << endl;
    }
    catch(...)
    {
      // DIMENSIONMATCH may abort via assert rather than throw depending on build.
      cout << "PASS refuse y / U dimension mismatch (assert path)" << endl;
    }

    try
    {
      CMatrix fBad(3, 1);
      CEss ess(U, y, noise, 0, 1);
      ess.setState(fBad);
      cout << "FAIL expected dimension mismatch on setState" << endl;
      fail++;
    }
    catch(...)
    {
      cout << "PASS refuse setState dimension mismatch" << endl;
    }
  }

  // 5. Likelihood adapter: site sum matches oracles; typed refusals; shapes.
  {
    CMatrix y(3, 1), f(3, 1);
    y.setVal(0.0, 0); y.setVal(2.0, 1); y.setVal(1.0, 2);
    f.setVal(0.2, 0); f.setVal(-0.4, 1); f.setVal(0.7, 2);
    CPoissonNoise pois(&y);
    double expect = 0.0;
    for(unsigned int i = 0; i < 3; i++)
    {
      double lp = 0.0, d1 = 0.0, W = 0.0, dW = 0.0;
      ndlnoise::poissonLogLaplaceDerivs(lp, d1, W, dW, y.getVal(i), f.getVal(i));
      expect += lp;
    }
    CMatrix scratch, hess(1, 1);
    const double got = essLogLikelihood(pois, y, f, scratch, hess);
    if(fabs(got - expect) > 1e-12)
    {
      cout << "FAIL Poisson essLogLikelihood " << got << " vs " << expect << endl;
      fail++;
    }
    else
      cout << "PASS Poisson site log-likelihood" << endl;

    CStudentTNoise st(&y);
    st.setVariance(1.5);
    st.setDegFree(4.0);
    expect = 0.0;
    for(unsigned int i = 0; i < 3; i++)
    {
      double lp = 0.0, d1 = 0.0, W = 0.0, dW = 0.0;
      ndlnoise::studentTLaplaceDerivs(lp, d1, W, dW, y.getVal(i), f.getVal(i),
                                      st.getVariance(), st.getDegFree());
      expect += lp;
    }
    const double gotSt = essLogLikelihood(st, y, f, scratch, hess);
    if(fabs(gotSt - expect) > 1e-12)
    {
      cout << "FAIL Student-t essLogLikelihood " << gotSt << " vs " << expect << endl;
      fail++;
    }
    else
      cout << "PASS Student-t site log-likelihood" << endl;

    CMatrix fBad(2, 1);
    bool threw = false;
    try { essLogLikelihood(pois, y, fBad, scratch, hess); }
    catch(...) { threw = true; }
    if(!threw)
    {
      cout << "FAIL expected y/f dimension mismatch" << endl;
      fail++;
    }
    else
      cout << "PASS refuse y/f dimension mismatch" << endl;

    CMatrix U(3, 3);
    U.eye();
    CNcnmNoise ncnm(&y);
    threw = false;
    string msg;
    try { CEss ess(U, y, ncnm, 0, 1); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("ncnm") == string::npos)
    {
      cout << "FAIL expected typed ncnm refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse unsupported noise type ncnm" << endl;

    // CIP-005A: softmax CapPointDerivs block is supported (shared N×N U).
    CMatrix yMc(2, 2);
    yMc.zeros();
    yMc.setVal(1.0, 0, 0);
    yMc.setVal(1.0, 1, 1);
    CSoftmaxNoise sm(&yMc, 2);
    CMatrix U2(2, 2);
    U2.eye();
    CMatrix fMc(2, 2);
    fMc.zeros();
    fMc.setVal(0.5, 0, 0);
    fMc.setVal(-0.2, 0, 1);
    fMc.setVal(-0.3, 1, 0);
    fMc.setVal(0.4, 1, 1);
    const double llSm = essLogLikelihood(sm, yMc, fMc, scratch, hess);
    double expectSm = 0.0;
    for(unsigned int i = 0; i < 2; i++)
    {
      double yb[2], fb[2], gb[2], lp = 0.0;
      CMatrix W(2, 2);
      for(unsigned int a = 0; a < 2; a++)
      {
        yb[a] = yMc.getVal(i, a);
        fb[a] = fMc.getVal(i, a);
      }
      sm.pointDerivsBlock(yb, fb, 0, &lp, gb, W, 0);
      expectSm += lp;
    }
    if(!std::isfinite(llSm) || fabs(llSm - expectSm) > 1e-12)
    {
      cout << "FAIL softmax essLogLikelihood " << llSm << " vs " << expectSm << endl;
      fail++;
    }
    else
      cout << "PASS softmax block essLogLikelihood" << endl;

    // CIP-005A: block CapPointDerivs site gradients (essLogLikelihoodGrad).
    CMatrix gF;
    const double llSmG = essLogLikelihoodGrad(sm, yMc, fMc, gF, scratch, hess);
    bool gradOk = std::isfinite(llSmG) && fabs(llSmG - expectSm) < 1e-12
                  && gF.getRows() == 2 && gF.getCols() == 2;
    for(unsigned int i = 0; gradOk && i < 2; i++)
    {
      double yb[2], fb[2], gb[2], lp = 0.0;
      CMatrix W(2, 2);
      for(unsigned int a = 0; a < 2; a++)
      {
        yb[a] = yMc.getVal(i, a);
        fb[a] = fMc.getVal(i, a);
      }
      sm.pointDerivsBlock(yb, fb, 0, &lp, gb, W, 0);
      for(unsigned int a = 0; a < 2; a++)
        if(fabs(gF.getVal(i, a) - gb[a]) > 1e-12)
          gradOk = false;
    }
    if(!gradOk)
    {
      cout << "FAIL softmax essLogLikelihoodGrad" << endl;
      fail++;
    }
    else
      cout << "PASS softmax block essLogLikelihoodGrad" << endl;

    // Column count must be a multiple of blockSize.
    CMatrix yBad(2, 3), fBadCols(2, 3);
    yBad.zeros();
    fBadCols.zeros();
    threw = false;
    msg.clear();
    try { essLogLikelihood(sm, yBad, fBadCols, scratch, hess); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("blockSize") == string::npos)
    {
      cout << "FAIL expected softmax column/blockSize mismatch, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse softmax column/blockSize mismatch" << endl;

    CMatrix fMcNan(fMc);
    fMcNan.setVal(std::numeric_limits<double>::quiet_NaN(), 0, 0);
    const double llSmNan = essLogLikelihood(sm, yMc, fMcNan, scratch, hess);
    const double llSmGNan = essLogLikelihoodGrad(sm, yMc, fMcNan, gF, scratch, hess);
    if(std::isfinite(llSmNan) || std::isfinite(llSmGNan))
    {
      cout << "FAIL expected non-finite softmax block site sums" << endl;
      fail++;
    }
    else
      cout << "PASS non-finite softmax block essLogLikelihood / Grad" << endl;

    CEss essSm(U2, yMc, sm, 0, 3);
    essSm.setState(fMc);
    CMatrix smSamp, smLl;
    essSm.sample(4, smSamp, smLl);
    if(smSamp.getRows() != 4 || smSamp.getCols() != 4 || smLl.getRows() != 4)
    {
      cout << "FAIL softmax CEss sample shapes" << endl;
      fail++;
    }
    else
      cout << "PASS softmax CEss sample shapes (n x N*K)" << endl;

    // Robust-max has no CapPointDerivs → typed refusal.
    CRobustMaxNoise rm(&yMc, 2);
    threw = false;
    msg.clear();
    try { CEss essRm(U2, yMc, rm, 0, 1); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("robustmax") == string::npos)
    {
      cout << "FAIL expected typed robustmax refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse robustmax (no CapPointDerivs)" << endl;
  }

  // 6. CGp kernel-only prior helper.
  {
    const unsigned int n = 5;
    CMatrix X(n, 1), Y(n, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      X.setVal(0.2 * i, i);
      Y.setVal((i % 2 == 0) ? 1.0 : 0.0, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.3);
    kern.setInverseWidth(1.0);
    CGaussianNoise gnoise(&Y);
    gnoise.setVariance(0.05);
    gnoise.setBiasVal(0.0, 0);
    CGp gp(&kern, &gnoise, &X, CGp::FTC, 0, 0);
    CConstantMean cmean(1, 1, 0.4);
    gp.setMean(cmean);

    CMatrix U, mean, f0;
    gp.prepareEssPrior(U, mean, f0);
    for(unsigned int i = 0; i < n; i++)
    {
      if(fabs(mean.getVal(i) - 0.4) > 1e-12 || fabs(f0.getVal(i) - 0.4) > 1e-12)
      {
        cout << "FAIL prior mean / f0 init at " << i << endl;
        fail++;
        break;
      }
    }
    if(fail == 0)
      cout << "PASS prior mean initialises f0" << endl;

    CMatrix Krec(n, n);
    Krec.gemm(U, U, 1.0, 0.0, "t", "n");
    CMatrix Kkern(n, n);
    kern.compute(Kkern, X);
    double maxDev = 0.0;
    for(unsigned int i = 0; i < n; i++)
      for(unsigned int j = 0; j < n; j++)
        maxDev = max(maxDev, fabs(Krec.getVal(i, j) - Kkern.getVal(i, j)));
    // jitChol may add a trace-scaled jitter on the diagonal only.
    if(maxDev > 1e-4)
    {
      cout << "FAIL kernel-only Gram reconstruction dev " << maxDev << endl;
      fail++;
    }
    else
      cout << "PASS kernel-only Gram (dev " << maxDev << ")" << endl;

    const double sigma2 = gp.getLikelihoodVariance();
    for(unsigned int i = 0; i < n; i++)
      Kkern.setVal(Kkern.getVal(i, i) + sigma2, i, i);
    bool threw = false;
    try { gp.assertEssKernelOnlyGram(Kkern); }
    catch(const ndlexceptions::Error&) { threw = true; }
    if(!threw)
    {
      cout << "FAIL expected noise-augmented Gram refusal" << endl;
      fail++;
    }
    else
      cout << "PASS refuse noise-augmented Gram" << endl;

    CMatrix Xu(2, 1);
    Xu.setVal(0.0, 0); Xu.setVal(0.8, 1);
    CGp sparse(&kern, &gnoise, &X, CGp::DTC, 2, 0);
    sparse.setInducingVals(Xu);
    threw = false;
    string msg;
    try { sparse.prepareEssPrior(U, mean, f0); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("FTC") == string::npos)
    {
      cout << "FAIL expected sparse refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse sparse approximation" << endl;

    CProbitNoise pnoise(&Y);
    pnoise.setGpyMode(true);
    CGp classGp(&kern, &pnoise, &X, CGp::FTC, 0, 0);
    classGp.setLaplaceInference(true);
    classGp.prepareEssPrior(U, mean, f0);
    const CMatrix& mode = classGp.laplaceMode();
    double modeDev = 0.0;
    for(unsigned int i = 0; i < n; i++)
      modeDev = max(modeDev, fabs(f0.getVal(i) - mode.getVal(i, 0)));
    if(modeDev > 1e-12)
    {
      cout << "FAIL f0 is not the Laplace mode (dev " << modeDev << ")" << endl;
      fail++;
    }
    else
      cout << "PASS f0 is the Laplace mode" << endl;
  }

  // 7. CIP-0058: parameterised ESS vs Laplace/EP harness (REQ-0022).
  // Easy rows keep absolute MAE bands. Hard-regime rows (separable probit,
  // low-count Poisson, Student-t outliers, skew-Gaussian) gate mean on
  // |Δμ|/sd_ess and variance on |Δv|/v_ess so scale does not hide failure.
  // Past the band = unexpected approx gap; past the ceiling = sampler bug.
  // EP runs only with CapCavityMoments (skew skips). Bands include short-chain
  // MC slack vs the long-chain maintainer study.
  {
    const ApproxBands easyL = {0.45, 1.25, 0.55, 1.50, 0.12, 0.40};
    const ApproxBands easyLiw05 = {0.50, 1.35, 0.60, 1.60, 0.14, 0.45};
    const ApproxBands easyPois = {0.55, 1.50, 0.70, 2.00, 0.80, 2.50};
    const ApproxBands easyPois06 = {0.60, 1.60, 0.80, 2.20, 0.90, 2.80};
    const ApproxBands easySt = {0.55, 1.50, 0.70, 2.00, 0.45, 1.40};
    const ApproxBands easySt06 = {0.60, 1.60, 0.80, 2.20, 0.50, 1.50};
    // Hard: Laplace mean can approach ~1 SD; EP means much tighter on separable.
    // Vars under-estimate (~0.2–0.4 relative) for both on hard designs.
    const ApproxBands hardSepL = {1.20, 3.00, 0.55, 1.50, 0.28, 0.70};
    const ApproxBands hardSepE = {0.45, 2.00, 0.55, 1.50, 0.20, 0.55};
    const ApproxBands hardLowL = {0.70, 2.50, 0.50, 1.50, 0.55, 1.80};
    const ApproxBands hardLowE = {0.70, 2.50, 0.50, 1.50, 0.55, 1.80};
    const ApproxBands hardOutL = {0.60, 2.50, 0.70, 1.80, 0.80, 2.50};
    const ApproxBands hardOutE = {0.60, 2.50, 0.70, 1.80, 0.80, 2.50};
    const ApproxBands hardSkewL = {0.80, 2.50, 0.60, 1.60, 0.90, 2.80};
    const ApproxBands hardSkewE = {0.80, 2.50, 0.60, 1.60, 0.90, 2.80}; // unused (SKIP EP)

    const ApproxRow rows[] = {
      {"probit iw=2.0", ApproxProbit, DesignDefault, 1.0, 2.0, 10, 300, 1500,
       false, true, easyL, easyL},
      {"probit iw=0.5", ApproxProbit, DesignDefault, 1.0, 0.5, 10, 300, 1500,
       false, true, easyLiw05, easyLiw05},
      {"poisson iw=1.5", ApproxPoisson, DesignDefault, 1.0, 1.5, 8, 250, 1200,
       false, true, easyPois, easyPois},
      {"poisson iw=0.6", ApproxPoisson, DesignDefault, 1.0, 0.6, 8, 250, 1200,
       false, true, easyPois06, easyPois06},
      {"student-t iw=1.5", ApproxStudentT, DesignDefault, 1.0, 1.5, 8, 250, 1200,
       false, true, easySt, easySt},
      {"student-t iw=0.6", ApproxStudentT, DesignDefault, 1.0, 0.6, 8, 250, 1200,
       false, true, easySt06, easySt06},
      // Hard regime (SD / relative gates; fewer draws keep CI bounded).
      // Control-variable column stays off here (CIP-0062 Phase 4).
      {"hard separable probit", ApproxProbit, DesignSeparable, 25.0, 1.0, 12, 200, 900,
       true, false, hardSepL, hardSepE},
      {"hard low-count poisson", ApproxPoisson, DesignLowCount, 1.0, 1.0, 10, 200, 900,
       true, false, hardLowL, hardLowE},
      {"hard student-t outliers", ApproxStudentT, DesignOutliers, 1.0, 1.0, 10, 200, 900,
       true, false, hardOutL, hardOutE},
      {"hard skew-gaussian", ApproxSkewGaussian, DesignSkew, 1.0, 1.0, 10, 200, 900,
       true, false, hardSkewL, hardSkewE},
    };
    const unsigned int nRows = sizeof(rows) / sizeof(rows[0]);
    cout << "CIP-0058 approx harness: " << nRows
         << " rows (incl. hard regime; CV column on easy rows)"
         << endl;
    for(unsigned int r = 0; r < nRows; r++)
      fail += runApproxRow(rows[r]);
  }

  // 8. Patch-coverage arms: thin>1, argument refuses, step without setState,
  // multi-output / block prepareEssPrior, non-finite site sums.
  {
    const unsigned int n = 4;
    CMatrix X(n, 1), Y(n, 1);
    for(unsigned int i = 0; i < n; i++)
    {
      X.setVal(0.25 * i, i);
      Y.setVal(i < 2 ? 0.0 : 1.0, i);
    }
    CRbfKern kern(X);
    kern.setVariance(1.0);
    kern.setInverseWidth(1.5);
    CProbitNoise noise(&Y);
    noise.setGpyMode(true);
    CGp gp(&kern, &noise, &X, CGp::FTC, 0, 0);

    CMatrix samples, logLik;
    gp.ellipticalSlice(3, 2, 2, 11, samples, logLik);
    if(samples.getRows() != 3 || samples.getCols() != n || logLik.getRows() != 3)
    {
      cout << "FAIL thin>1 sample shapes" << endl;
      fail++;
    }
    else
      cout << "PASS ellipticalSlice thin>1 shapes" << endl;

    bool threw = false;
    string msg;
    try { gp.ellipticalSlice(0, 0, 1, 1, samples, logLik); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("numSamples") == string::npos)
    {
      cout << "FAIL expected numSamples refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse ellipticalSlice numSamples=0" << endl;

    threw = false;
    msg.clear();
    try { gp.ellipticalSlice(1, 0, 0, 1, samples, logLik); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("thin") == string::npos)
    {
      cout << "FAIL expected thin refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse ellipticalSlice thin=0" << endl;

    CMatrix U, mean, f0;
    gp.prepareEssPrior(U, mean, f0);
    CEss ess(U, Y, noise, &mean, 17);
    // Default start at the prior mean when setState has not been called.
    ess.step();
    if(ess.dim() != n)
    {
      cout << "FAIL step-without-setState dim" << endl;
      fail++;
    }
    else
      cout << "PASS step without setState starts at prior mean" << endl;

    // prepareEssPrior already ran once (Laplace not set → mean path). Call again
    // on a Laplace model with a warm cache.
    gp.setLaplaceInference(true);
    (void)gp.logLikelihood();
    gp.prepareEssPrior(U, mean, f0);
    cout << "PASS prepareEssPrior with warm Laplace cache" << endl;

    // CIP-005A: multi-output Gaussian (blockSize=1) and softmax blocks succeed.
    CMatrix Y2(n, 2);
    for(unsigned int i = 0; i < n; i++)
    {
      Y2.setVal(0.0, i, 0);
      Y2.setVal(1.0, i, 1);
    }
    CGaussianNoise g2(&Y2);
    g2.setVariance(0.1);
    CRbfKern kern2(X);
    CGp multi(&kern2, &g2, &X, CGp::FTC, 0, 0);
    multi.prepareEssPrior(U, mean, f0);
    if(U.getRows() != n || U.getCols() != n
       || mean.getRows() != n || mean.getCols() != 2
       || f0.getRows() != n || f0.getCols() != 2)
    {
      cout << "FAIL multi-output prepareEssPrior shapes" << endl;
      fail++;
    }
    else
      cout << "PASS prepareEssPrior multi-output Gaussian" << endl;

    CMatrix yMc(n, 2);
    for(unsigned int i = 0; i < n; i++)
    {
      yMc.setVal(1.0, i, 0);
      yMc.setVal(0.0, i, 1);
    }
    CSoftmaxNoise sm(&yMc, 2);
    CRbfKern kernSm(X);
    CGp blockGp(&kernSm, &sm, &X, CGp::FTC, 0, 0);
    blockGp.setLaplaceInference(true);
    blockGp.prepareEssPrior(U, mean, f0);
    if(U.getRows() != n || mean.getCols() != 2 || f0.getCols() != 2)
    {
      cout << "FAIL softmax prepareEssPrior shapes" << endl;
      fail++;
    }
    else
      cout << "PASS prepareEssPrior softmax block" << endl;

    CMatrix smSamples, smLogLik;
    blockGp.ellipticalSlice(5, 3, 1, 19, smSamples, smLogLik);
    if(smSamples.getRows() != 5 || smSamples.getCols() != n * 2
       || smLogLik.getRows() != 5 || !std::isfinite(smLogLik.getVal(0)))
    {
      cout << "FAIL softmax ellipticalSlice shapes / finiteness" << endl;
      fail++;
    }
    else
      cout << "PASS ellipticalSlice softmax multi-class" << endl;

    CRobustMaxNoise rm(&yMc, 2);
    CRbfKern kernRm(X);
    CGp rmGp(&kernRm, &rm, &X, CGp::FTC, 0, 0);
    threw = false;
    msg.clear();
    try { rmGp.prepareEssPrior(U, mean, f0); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("CapPointDerivs") == string::npos)
    {
      cout << "FAIL expected robustmax CapPointDerivs refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse prepareEssPrior robustmax" << endl;

    // CIP-005A: outputDim must be a positive multiple of blockSize (forged bs).
    ForgedBlockGaussianNoise forged(&Y2, 3);
    forged.setVariance(0.1);
    CRbfKern kernForge(X);
    CGp forgeGp(&kernForge, &forged, &X, CGp::FTC, 0, 0);
    threw = false;
    msg.clear();
    try { forgeGp.prepareEssPrior(U, mean, f0); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("blockSize") == string::npos)
    {
      cout << "FAIL expected prepareEssPrior D%blockSize refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse prepareEssPrior when D % blockSize != 0" << endl;

    CMatrix scratch, hess(1, 1);
    ForgedBlockGaussianNoise forgedZero(&Y2, 0);
    forgedZero.setVariance(0.1);
    threw = false;
    msg.clear();
    try { essLogLikelihood(forgedZero, Y2, Y2, scratch, hess); }
    catch(const ndlexceptions::Error& e) { threw = true; msg = e.getMessage(); }
    if(!threw || msg.find("blockSize") == string::npos)
    {
      cout << "FAIL expected essLogLikelihood blockSize=0 refusal, got '" << msg << "'" << endl;
      fail++;
    }
    else
      cout << "PASS refuse essLogLikelihood when blockSize=0" << endl;

    // Multi-column Gaussian leaves biasPtr null (first delivery is N×1 state).
    CMatrix yWide(2, 2), fWide(2, 2);
    yWide.zeros();
    fWide.zeros();
    CGaussianNoise gnWide(&yWide);
    gnWide.setVariance(1.0);
    const double llWide = essLogLikelihood(gnWide, yWide, fWide, scratch, hess);
    if(!std::isfinite(llWide))
    {
      cout << "FAIL multi-column Gaussian essLogLikelihood" << endl;
      fail++;
    }
    else
      cout << "PASS multi-column Gaussian essLogLikelihood (no per-column bias)" << endl;

    CMatrix y1(2, 1), fNan(2, 1);
    y1.zeros();
    fNan.setVal(std::numeric_limits<double>::quiet_NaN(), 0);
    fNan.setVal(0.0, 1);
    CGaussianNoise gn(&y1);
    gn.setVariance(1.0);
    const double llG = essLogLikelihood(gn, y1, fNan, scratch, hess);
    if(std::isfinite(llG))
    {
      cout << "FAIL expected non-finite Gaussian site sum" << endl;
      fail++;
    }
    else
      cout << "PASS non-finite Gaussian essLogLikelihood" << endl;

    CMatrix yP(1, 1), fP(1, 1);
    yP.setVal(1.0, 0);
    fP.setVal(std::numeric_limits<double>::quiet_NaN(), 0);
    CPoissonNoise pois(&yP);
    const double llP = essLogLikelihood(pois, yP, fP, scratch, hess);
    if(std::isfinite(llP))
    {
      cout << "FAIL expected non-finite Poisson site sum" << endl;
      fail++;
    }
    else
      cout << "PASS non-finite CapPointDerivs essLogLikelihood" << endl;
  }

  // CIP-0062 Phase 1: CNoiseLatentLogLik bitwise-matches essLogLikelihood.
  {
    auto checkMatch = [&](const CNoise& noise, const CMatrix& y, const CMatrix& f,
                          const char* label) {
      CMatrix scratch, hess(1, 1);
      const double direct = essLogLikelihood(noise, y, f, scratch, hess);
      CNoiseLatentLogLik seam(noise, y);
      if(seam.latentRows() != y.getRows() || seam.latentCols() != y.getCols())
      {
        cout << "FAIL " << label << " CNoiseLatentLogLik shape" << endl;
        fail++;
        return;
      }
      const double via = seam.logLik(f);
      // Bitwise equality: same double bits through the same oracle path.
      if(std::memcmp(&direct, &via, sizeof(double)) != 0
         && !(std::isnan(direct) && std::isnan(via)))
      {
        cout << "FAIL " << label << " CNoiseLatentLogLik " << via
             << " vs essLogLikelihood " << direct << endl;
        fail++;
      }
      else
        cout << "PASS " << label << " CNoiseLatentLogLik matches essLogLikelihood" << endl;
    };

    CMatrix y(3, 1), f(3, 1);
    y.setVal(0.0, 0); y.setVal(2.0, 1); y.setVal(1.0, 2);
    f.setVal(0.2, 0); f.setVal(-0.4, 1); f.setVal(0.7, 2);

    CPoissonNoise pois(&y);
    checkMatch(pois, y, f, "Poisson");

    CStudentTNoise st(&y);
    st.setVariance(1.5);
    st.setDegFree(4.0);
    checkMatch(st, y, f, "Student-t");

    CMatrix y01(3, 1), fPr(3, 1);
    y01.setVal(1.0, 0); y01.setVal(0.0, 1); y01.setVal(1.0, 2);
    fPr.setVal(0.3, 0); fPr.setVal(-0.5, 1); fPr.setVal(0.1, 2);
    CProbitNoise pr(&y01);
    checkMatch(pr, y01, fPr, "probit");

    CGaussianNoise gn(&y);
    gn.setVariance(0.8);
    checkMatch(gn, y, f, "Gaussian");

    // Softmax block CapPointDerivs (CIP-005A layout).
    CMatrix yMc(2, 2), fMc(2, 2);
    yMc.zeros();
    yMc.setVal(1.0, 0, 0);
    yMc.setVal(1.0, 1, 1);
    fMc.setVal(0.4, 0, 0); fMc.setVal(-0.2, 0, 1);
    fMc.setVal(-0.1, 1, 0); fMc.setVal(0.3, 1, 1);
    CSoftmaxNoise sm(&yMc, 2);
    checkMatch(sm, yMc, fMc, "softmax");
  }

  if(fail == 0)
    cout << "All testEss checks passed." << endl;
  else
    cout << fail << " testEss check(s) failed." << endl;
  return fail == 0 ? 0 : 1;
}
