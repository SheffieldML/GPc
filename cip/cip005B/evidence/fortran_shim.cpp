// Measurement-only C replacements for ndlfortran.f (no gfortran in this sandbox).
// Not part of GPc: used only by build_O0.sh when gfortran is missing, to build an
// instrumented benchGPc for counting. Never link into a real build.
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
static std::mt19937_64 rng(1);
extern "C" void srand_(const int& m) { rng.seed((unsigned)m); }
extern "C" double dgrand_(const int&) { return std::normal_distribution<double>(0, 1)(rng); }
extern "C" void psi_(const double& x0, double& y)
{
  double x = x0, r = 0;
  while(x < 6) { r -= 1 / x; x += 1; }
  double f = 1 / (x * x);
  y = r + std::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}
extern "C" void lgama_(const int& type, const double& x, double& y) { y = type == 1 ? std::tgamma(x) : std::lgamma(x); }
extern "C" double derfcx_(const double& x)
{
  if(x < 25) return std::exp(x * x) * std::erfc(x);
  double s = 1, t = 1;
  for(int k = 1; k < 6; k++) { t *= -(2 * k - 1) / (2 * x * x); s += t; }
  return s / (x * std::sqrt(M_PI));
}
extern "C" void dtransr_(double*, const int&, const int&, const int&, int*, const int&, int&)
{
  throw std::runtime_error("dtransr_ shim not implemented");
}
extern "C" void lbfgs_(...) { throw std::runtime_error("lbfgs_ shim not implemented"); }
