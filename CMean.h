#ifndef CMEAN_H
#define CMEAN_H
/* CIP-0042: parametric prior mean functions mu(x), after GPy.mappings.

   A CMean maps an N x q input matrix to an N x D matrix of prior means. It is
   a model-agnostic contract: CGp (and later CSvgp) hold one and never ask which
   concrete mean it is. Evaluation is whole-matrix so a linear mean is a single
   GEMM; there is no per-element virtual call.

   Parameters are unconstrained reals stored in the order GPy uses (row-major for
   matrices), so a mean has no transforms and no priors. Gradients follow GPy:
   gradParams takes dL/dM (N x D) and returns dL/dtheta; gradX returns dL/dX.

   Header-only on purpose: CGp and its tests link against many object lists, and
   a header avoids touching every one of them.
*/
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include "CKern.h"
#include "CMatrix.h"
#include "CNdlInterfaces.h"
#include "ndlassert.h"
#include "ndlexceptions.h"
#include "ndlstrutil.h"

class CMean : public CStreamInterface
{
 public:
  virtual ~CMean() {}

  virtual unsigned int getInputDim() const = 0;
  virtual unsigned int getOutputDim() const = 0;
  virtual unsigned int getNumParams() const = 0;
  virtual double getParam(unsigned int paramNo) const = 0;
  virtual void setParam(double val, unsigned int paramNo) = 0;

  // M(n, d) = mu_d(X(n, :)).  M must already be N x D.
  virtual void compute(CMatrix& M, const CMatrix& X) const = 0;
  // g (1 x numParams) := dL/dtheta given dLdM (N x D) = dL/dmu evaluated at X.
  virtual void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const = 0;
  // gX (N x q) := sum_d dLdM(n, d) dmu_d / dx_q(n).
  virtual void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const = 0;
  // GPy parameter names relative to the model, e.g. "linmap.A[0,1]". prefix is
  // prepended (with a dot) when non-empty; used by composite means.
  virtual void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const = 0;
  virtual CMean* clone() const = 0;
  virtual bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const = 0;
  // GPy's default instance name ("constmap", "linmap", ...); the first path segment.
  virtual std::string getName() const = 0;

  std::string getBaseType() const { return "mean"; }
  virtual std::string getType() const = 0;

  void getParams(CMatrix& p) const
  {
    DIMENSIONMATCH(p.getCols() == getNumParams());
    for(unsigned int i = 0; i < getNumParams(); i++)
      p.setVal(getParam(i), i);
  }
  void setParams(const CMatrix& p)
  {
    DIMENSIONMATCH(p.getCols() == getNumParams());
    for(unsigned int i = 0; i < getNumParams(); i++)
      setParam(p.getVal(i), i);
  }

  // Resolve a path relative to the mean ("linmap.A[0,1]") to a parameter index.
  unsigned int paramIndex(const std::string& path) const
  {
    std::vector<std::string> names;
    paramNames(names);
    for(unsigned int i = 0; i < names.size(); i++)
      if(names[i] == path)
        return i;
    throw ndlexceptions::Error("Unknown mean function parameter path '" + path + "'.");
  }


 protected:
  static std::string elem(const std::string& name, unsigned int i)
  {
    return name + "[" + ndlstrutil::itoa(i) + "]";
  }
  static std::string elem(const std::string& name, unsigned int i, unsigned int j)
  {
    return name + "[" + ndlstrutil::itoa(i) + "," + ndlstrutil::itoa(j) + "]";
  }
  static std::string join(const std::string& prefix, const std::string& name)
  {
    return prefix.empty() ? name : prefix + "." + name;
  }
  // paramz prints a parameter of size one without an index.
  static void matrixNames(std::vector<std::string>& names, const std::string& prefix,
                          const std::string& name, unsigned int rows, unsigned int cols)
  {
    if(rows * cols == 1)
      names.push_back(join(prefix, name));
    else
      for(unsigned int i = 0; i < rows; i++)
        for(unsigned int j = 0; j < cols; j++)
          names.push_back(join(prefix, elem(name, i, j)));
  }
  static void vectorNames(std::vector<std::string>& names, const std::string& prefix,
                          const std::string& name, unsigned int n)
  {
    if(n == 1)
      names.push_back(join(prefix, name));
    else
      for(unsigned int i = 0; i < n; i++)
        names.push_back(join(prefix, elem(name, i)));
  }
  // Names of a composite of two children under the instance name "mapping"; paramz numbers
  // duplicate siblings: name, name_1.
  static void childNames(std::vector<std::string>& names, const std::string& prefix, const std::string& self,
                         const CMean& m1, const CMean& m2)
  {
    const std::string base = join(prefix, self);
    std::vector<std::string> a, b;
    m1.paramNames(a, base);
    m2.paramNames(b, base);
    if(m1.getName() == m2.getName())
    {
      const std::string from = base + "." + m2.getName() + ".";
      const std::string to = base + "." + m2.getName() + "_1.";
      for(size_t i = 0; i < b.size(); i++)
        if(b[i].compare(0, from.size(), from) == 0)
          b[i] = to + b[i].substr(from.size());
    }
    names.insert(names.end(), a.begin(), a.end());
    names.insert(names.end(), b.begin(), b.end());
  }
};

// Constant mean, one value per output (GPy Constant, parameter C).
class CConstantMean : public CMean
{
 public:
  CConstantMean() : q(0), D(0) {}
  CConstantMean(unsigned int inDim, unsigned int outDim, double value = 0.0)
    : q(inDim), D(outDim), C(1, outDim, value) {}
  CConstantMean(unsigned int inDim, const CMatrix& values)
    : q(inDim), D(values.getCols()), C(values)
  {
    DIMENSIONMATCH(values.getRows() == 1);
  }

  unsigned int getInputDim() const { return q; }
  unsigned int getOutputDim() const { return D; }
  unsigned int getNumParams() const { return D; }
  double getParam(unsigned int i) const { BOUNDCHECK(i < D); return C.getVal(i); }
  void setParam(double val, unsigned int i) { BOUNDCHECK(i < D); C.setVal(val, i); }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == D);
    for(unsigned int d = 0; d < D; d++)
    {
      const double c = C.getVal(d);
      for(unsigned int n = 0; n < M.getRows(); n++)
        M.setVal(c, n, d);
    }
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(dLdM.getCols() == D && dLdM.getRows() == X.getRows());
    DIMENSIONMATCH(g.getCols() == D);
    for(unsigned int d = 0; d < D; d++)
    {
      double s = 0.0;
      for(unsigned int n = 0; n < dLdM.getRows(); n++)
        s += dLdM.getVal(n, d);
      g.setVal(s, d);
    }
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == X.getCols());
    gX.zeros();
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    // paramz prints a single-element parameter without an index.
    if(D == 1)
      names.push_back(join(prefix, getName() + ".C"));
    else
      for(unsigned int d = 0; d < D; d++)
        names.push_back(join(prefix, elem(getName() + ".C", d)));
  }
  CMean* clone() const { return new CConstantMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CConstantMean* o = dynamic_cast<const CConstantMean*>(&other);
    return o != 0 && o->q == q && o->D == D && C.equals(o->C, tol);
  }
  std::string getName() const { return "constmap"; }
  std::string getType() const { return "constant"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    writeToStream(out, "inputDim", q);
    writeToStream(out, "outputDim", D);
    C.toStream(out);
  }
  void readParamsFromStream(std::istream& in)
  {
    q = readIntFromStream(in, "inputDim");
    D = readIntFromStream(in, "outputDim");
    C.fromStream(in);
    if(C.getRows() != 1 || C.getCols() != D)
      throw ndlexceptions::StreamFormatError("C", "Constant mean values do not match outputDim.");
  }

 private:
  unsigned int q, D;
  CMatrix C; // 1 x D
};

// Linear mean mu(x) = x A, A is q x D, no intercept (GPy Linear, parameter A).
class CLinearMean : public CMean
{
 public:
  CLinearMean() : q(0), D(0) {}
  CLinearMean(unsigned int inDim, unsigned int outDim)
    : q(inDim), D(outDim), A(inDim, outDim) { A.zeros(); }
  CLinearMean(const CMatrix& weights)
    : q(weights.getRows()), D(weights.getCols()), A(weights) {}

  unsigned int getInputDim() const { return q; }
  unsigned int getOutputDim() const { return D; }
  unsigned int getNumParams() const { return q * D; }
  const CMatrix& weights() const { return A; }
  void setWeights(const CMatrix& W) { q = W.getRows(); D = W.getCols(); A.deepCopy(W); }
  // GPy flattens A row-major: index = i * D + j.
  double getParam(unsigned int k) const { BOUNDCHECK(k < q * D); return A.getVal(k / D, k % D); }
  void setParam(double val, unsigned int k) { BOUNDCHECK(k < q * D); A.setVal(val, k / D, k % D); }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == q);
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == D);
    M.gemm(X, A, 1.0, 0.0, "n", "n");
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == q && dLdM.getCols() == D && dLdM.getRows() == X.getRows());
    DIMENSIONMATCH(g.getCols() == q * D);
    CMatrix dA(q, D);
    dA.gemm(X, dLdM, 1.0, 0.0, "t", "n");
    for(unsigned int i = 0; i < q; i++)
      for(unsigned int j = 0; j < D; j++)
        g.setVal(dA.getVal(i, j), i * D + j);
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == q);
    gX.gemm(dLdM, A, 1.0, 0.0, "n", "t");
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    if(q * D == 1)
      names.push_back(join(prefix, getName() + ".A"));
    else
      for(unsigned int i = 0; i < q; i++)
        for(unsigned int j = 0; j < D; j++)
          names.push_back(join(prefix, elem(getName() + ".A", i, j)));
  }
  CMean* clone() const { return new CLinearMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CLinearMean* o = dynamic_cast<const CLinearMean*>(&other);
    return o != 0 && o->q == q && o->D == D && A.equals(o->A, tol);
  }
  std::string getName() const { return "linmap"; }
  std::string getType() const { return "linear"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    writeToStream(out, "inputDim", q);
    writeToStream(out, "outputDim", D);
    A.toStream(out);
  }
  void readParamsFromStream(std::istream& in)
  {
    q = readIntFromStream(in, "inputDim");
    D = readIntFromStream(in, "outputDim");
    A.fromStream(in);
    if(A.getRows() != q || A.getCols() != D)
      throw ndlexceptions::StreamFormatError("A", "Linear mean weights do not match inputDim x outputDim.");
  }

 private:
  unsigned int q, D;
  CMatrix A; // q x D
};

// Identity mean mu(x) = x; needs q == D (GPy Identity). No parameters.
class CIdentityMean : public CMean
{
 public:
  CIdentityMean() : n(0) {}
  explicit CIdentityMean(unsigned int dim) : n(dim) {}

  unsigned int getInputDim() const { return n; }
  unsigned int getOutputDim() const { return n; }
  unsigned int getNumParams() const { return 0; }
  double getParam(unsigned int) const { throw ndlexceptions::Error("Identity mean has no parameters."); }
  void setParam(double, unsigned int) { throw ndlexceptions::Error("Identity mean has no parameters."); }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == n);
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == n);
    M.deepCopy(X);
  }
  void gradParams(CMatrix&, const CMatrix&, const CMatrix&) const {}
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == n);
    gX.deepCopy(dLdM);
  }
  void paramNames(std::vector<std::string>&, const std::string& = "") const {}
  CMean* clone() const { return new CIdentityMean(*this); }
  bool equals(const CMean& other, double = ndlutil::MATCHTOL) const
  {
    const CIdentityMean* o = dynamic_cast<const CIdentityMean*>(&other);
    return o != 0 && o->n == n;
  }
  std::string getName() const { return "identity"; }
  std::string getType() const { return "identity"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    writeToStream(out, "inputDim", n);
  }
  void readParamsFromStream(std::istream& in)
  {
    n = readIntFromStream(in, "inputDim");
  }

 private:
  unsigned int n;
};

// Sum of two means (GPy Additive); the GPy instance name is "mapping".
class CAdditiveMean : public CMean
{
 public:
  CAdditiveMean() {}
  CAdditiveMean(const CMean& first, const CMean& second)
    : m1(first.clone()), m2(second.clone())
  {
    check();
  }
  const CMean& first() const { return *m1; }
  const CMean& second() const { return *m2; }
  CAdditiveMean(const CAdditiveMean& o)
    : CMean(o), m1(o.m1 ? o.m1->clone() : 0), m2(o.m2 ? o.m2->clone() : 0) {}
  CAdditiveMean& operator=(const CAdditiveMean& o)
  {
    if(this != &o)
    {
      m1.reset(o.m1 ? o.m1->clone() : 0);
      m2.reset(o.m2 ? o.m2->clone() : 0);
    }
    return *this;
  }

  unsigned int getInputDim() const { return m1->getInputDim(); }
  unsigned int getOutputDim() const { return m1->getOutputDim(); }
  unsigned int getNumParams() const { return m1->getNumParams() + m2->getNumParams(); }
  double getParam(unsigned int i) const
  {
    BOUNDCHECK(i < getNumParams());
    const unsigned int n1 = m1->getNumParams();
    return i < n1 ? m1->getParam(i) : m2->getParam(i - n1);
  }
  void setParam(double val, unsigned int i)
  {
    BOUNDCHECK(i < getNumParams());
    const unsigned int n1 = m1->getNumParams();
    if(i < n1)
      m1->setParam(val, i);
    else
      m2->setParam(val, i - n1);
  }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    m1->compute(M, X);
    CMatrix T(M.getRows(), M.getCols());
    m2->compute(T, X);
    M.axpy(T, 1.0);
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    const unsigned int n1 = m1->getNumParams(), n2 = m2->getNumParams();
    DIMENSIONMATCH(g.getCols() == n1 + n2);
    CMatrix g1(1, n1), g2(1, n2);
    m1->gradParams(g1, dLdM, X);
    m2->gradParams(g2, dLdM, X);
    for(unsigned int i = 0; i < n1; i++) g.setVal(g1.getVal(i), i);
    for(unsigned int i = 0; i < n2; i++) g.setVal(g2.getVal(i), n1 + i);
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    m1->gradX(gX, dLdM, X);
    CMatrix t(gX.getRows(), gX.getCols());
    m2->gradX(t, dLdM, X);
    gX.axpy(t, 1.0);
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    childNames(names, prefix, getName(), *m1, *m2);
  }
  CMean* clone() const { return new CAdditiveMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CAdditiveMean* o = dynamic_cast<const CAdditiveMean*>(&other);
    return o != 0 && m1->equals(*o->m1, tol) && m2->equals(*o->m2, tol);
  }
  std::string getName() const { return "mapping"; }
  std::string getType() const { return "additive"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    m1->toStream(out);
    m2->toStream(out);
  }
  void readParamsFromStream(std::istream& in);

 private:
  void check() const
  {
    DIMENSIONMATCH(m1->getInputDim() == m2->getInputDim());
    DIMENSIONMATCH(m1->getOutputDim() == m2->getOutputDim());
  }
  std::unique_ptr<CMean> m1, m2;
};

// Composition mu(x) = m2(m1(x)) (GPy Compound); the GPy instance name is "mapping".
class CCompoundMean : public CMean
{
 public:
  CCompoundMean() {}
  CCompoundMean(const CMean& first, const CMean& second)
    : m1(first.clone()), m2(second.clone())
  {
    check();
  }
  const CMean& first() const { return *m1; }
  const CMean& second() const { return *m2; }
  CCompoundMean(const CCompoundMean& o)
    : CMean(o), m1(o.m1 ? o.m1->clone() : 0), m2(o.m2 ? o.m2->clone() : 0) {}
  CCompoundMean& operator=(const CCompoundMean& o)
  {
    if(this != &o)
    {
      m1.reset(o.m1 ? o.m1->clone() : 0);
      m2.reset(o.m2 ? o.m2->clone() : 0);
    }
    return *this;
  }

  unsigned int getInputDim() const { return m1->getInputDim(); }
  unsigned int getOutputDim() const { return m2->getOutputDim(); }
  unsigned int getNumParams() const { return m1->getNumParams() + m2->getNumParams(); }
  double getParam(unsigned int i) const
  {
    BOUNDCHECK(i < getNumParams());
    const unsigned int n1 = m1->getNumParams();
    return i < n1 ? m1->getParam(i) : m2->getParam(i - n1);
  }
  void setParam(double val, unsigned int i)
  {
    BOUNDCHECK(i < getNumParams());
    const unsigned int n1 = m1->getNumParams();
    if(i < n1)
      m1->setParam(val, i);
    else
      m2->setParam(val, i - n1);
  }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == getOutputDim());
    CMatrix H(X.getRows(), m1->getOutputDim());
    m1->compute(H, X);
    m2->compute(M, H);
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    const unsigned int n1 = m1->getNumParams(), n2 = m2->getNumParams();
    DIMENSIONMATCH(g.getCols() == n1 + n2);
    CMatrix H(X.getRows(), m1->getOutputDim());
    m1->compute(H, X);
    CMatrix g1(1, n1), g2(1, n2), dH(X.getRows(), m1->getOutputDim());
    m2->gradParams(g2, dLdM, H);
    m2->gradX(dH, dLdM, H);
    m1->gradParams(g1, dH, X);
    for(unsigned int i = 0; i < n1; i++) g.setVal(g1.getVal(i), i);
    for(unsigned int i = 0; i < n2; i++) g.setVal(g2.getVal(i), n1 + i);
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    CMatrix H(X.getRows(), m1->getOutputDim());
    m1->compute(H, X);
    CMatrix dH(X.getRows(), m1->getOutputDim());
    m2->gradX(dH, dLdM, H);
    m1->gradX(gX, dH, X);
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    childNames(names, prefix, getName(), *m1, *m2);
  }
  CMean* clone() const { return new CCompoundMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CCompoundMean* o = dynamic_cast<const CCompoundMean*>(&other);
    return o != 0 && m1->equals(*o->m1, tol) && m2->equals(*o->m2, tol);
  }
  std::string getName() const { return "mapping"; }
  std::string getType() const { return "compound"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    m1->toStream(out);
    m2->toStream(out);
  }
  void readParamsFromStream(std::istream& in);

 private:
  void check() const { DIMENSIONMATCH(m1->getOutputDim() == m2->getInputDim()); }
  std::unique_ptr<CMean> m1, m2;
};

// Kernel expansion mu_d(x) = sum_m k(x, z_m) A(m, d) (GPy Kernel, parameter A). The basis
// points Z and the kernel's own hyperparameters are fixed: as in GPy, only A is a parameter.
class CKernelMean : public CMean
{
 public:
  CKernelMean() : q(0), D(0) {}
  CKernelMean(const CKern& kernel, const CMatrix& basis, unsigned int outDim)
    : q(basis.getCols()), D(outDim), kern(kernel.clone()), Z(basis), A(basis.getRows(), outDim)
  {
    A.zeros();
  }
  CKernelMean(const CKernelMean& o)
    : CMean(o), q(o.q), D(o.D), kern(o.kern ? o.kern->clone() : 0), Z(o.Z), A(o.A) {}
  CKernelMean& operator=(const CKernelMean& o)
  {
    if(this != &o)
    {
      q = o.q; D = o.D; Z = o.Z; A = o.A;
      kern.reset(o.kern ? o.kern->clone() : 0);
    }
    return *this;
  }

  unsigned int getInputDim() const { return q; }
  unsigned int getOutputDim() const { return D; }
  unsigned int getNumParams() const { return Z.getRows() * D; }
  double getParam(unsigned int k) const { BOUNDCHECK(k < getNumParams()); return A.getVal(k / D, k % D); }
  void setParam(double val, unsigned int k) { BOUNDCHECK(k < getNumParams()); A.setVal(val, k / D, k % D); }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == q);
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == D);
    CMatrix K(X.getRows(), Z.getRows());
    kern->compute(K, X, Z);
    M.gemm(K, A, 1.0, 0.0, "n", "n");
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(dLdM.getCols() == D && dLdM.getRows() == X.getRows());
    DIMENSIONMATCH(g.getCols() == getNumParams());
    CMatrix K(X.getRows(), Z.getRows());
    kern->compute(K, X, Z);
    CMatrix dA(Z.getRows(), D);
    dA.gemm(K, dLdM, 1.0, 0.0, "t", "n");
    for(unsigned int i = 0; i < Z.getRows(); i++)
      for(unsigned int j = 0; j < D; j++)
        g.setVal(dA.getVal(i, j), i * D + j);
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == q);
    // dL/dK(n, m) = sum_d dLdM(n, d) A(m, d); inducingGradX wants it as M x N.
    CMatrix gKuf(Z.getRows(), X.getRows());
    gKuf.gemm(A, dLdM, 1.0, 0.0, "n", "t");
    gX.zeros();
    kern->inducingGradX(gX, Z, X, gKuf);
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    matrixNames(names, prefix, getName() + ".A", Z.getRows(), D);
  }
  CMean* clone() const { return new CKernelMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CKernelMean* o = dynamic_cast<const CKernelMean*>(&other);
    return o != 0 && o->q == q && o->D == D && Z.equals(o->Z, tol) && A.equals(o->A, tol) && kern->equals(*o->kern, tol);
  }
  std::string getName() const { return "kernmap"; }
  std::string getType() const { return "kernel"; }
  const CMatrix& getBasis() const { return Z; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    writeToStream(out, "inputDim", q);
    writeToStream(out, "outputDim", D);
    Z.toStream(out);
    A.toStream(out);
    kern->toStream(out);
  }
  void readParamsFromStream(std::istream& in)
  {
    q = readIntFromStream(in, "inputDim");
    D = readIntFromStream(in, "outputDim");
    Z.fromStream(in);
    A.fromStream(in);
    kern.reset(readKernFromStream(in));
    if(Z.getCols() != q || A.getRows() != Z.getRows() || A.getCols() != D)
      throw ndlexceptions::StreamFormatError("A", "Kernel mean sizes do not match inputDim, outputDim and the basis.");
  }

 private:
  unsigned int q, D;
  std::unique_ptr<CKern> kern;
  CMatrix Z; // M x q basis points
  CMatrix A; // M x D
};

// One-hidden-layer tanh network (GPy MLP): mu(x) = tanh(x W1 + b1) W2 + b2.
// Parameters W1 (q x H, row-major), b1 (H), W2 (H x D, row-major), b2 (D).
class CMlpMean : public CMean
{
 public:
  CMlpMean() : q(0), H(0), D(0) {}
  CMlpMean(unsigned int inDim, unsigned int outDim, unsigned int hidden = 3)
    : q(inDim), H(hidden), D(outDim), W1(inDim, hidden), b1(1, hidden), W2(hidden, outDim), b2(1, outDim)
  {
    W1.zeros(); b1.zeros(); W2.zeros(); b2.zeros();
  }

  unsigned int getInputDim() const { return q; }
  unsigned int getOutputDim() const { return D; }
  unsigned int getHiddenDim() const { return H; }
  unsigned int getNumParams() const { return q * H + H + H * D + D; }
  double getParam(unsigned int k) const
  {
    BOUNDCHECK(k < getNumParams());
    if(k < q * H) return W1.getVal(k / H, k % H);
    k -= q * H;
    if(k < H) return b1.getVal(k);
    k -= H;
    if(k < H * D) return W2.getVal(k / D, k % D);
    return b2.getVal(k - H * D);
  }
  void setParam(double val, unsigned int k)
  {
    BOUNDCHECK(k < getNumParams());
    if(k < q * H) { W1.setVal(val, k / H, k % H); return; }
    k -= q * H;
    if(k < H) { b1.setVal(val, k); return; }
    k -= H;
    if(k < H * D) { W2.setVal(val, k / D, k % D); return; }
    b2.setVal(val, k - H * D);
  }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == q);
    DIMENSIONMATCH(M.getRows() == X.getRows() && M.getCols() == D);
    CMatrix act(X.getRows(), H);
    hidden(act, X);
    M.gemm(act, W2, 1.0, 0.0, "n", "n");
    for(unsigned int n = 0; n < M.getRows(); n++)
      for(unsigned int d = 0; d < D; d++)
        M.addVal(b2.getVal(d), n, d);
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(dLdM.getCols() == D && dLdM.getRows() == X.getRows());
    DIMENSIONMATCH(g.getCols() == getNumParams());
    const unsigned int N = X.getRows();
    CMatrix act(N, H), dLdL1(N, H);
    hidden(act, X);
    backHidden(dLdL1, dLdM, act);
    CMatrix dW1(q, H), dW2(H, D);
    dW1.gemm(X, dLdL1, 1.0, 0.0, "t", "n");
    dW2.gemm(act, dLdM, 1.0, 0.0, "t", "n");
    unsigned int k = 0;
    for(unsigned int i = 0; i < q; i++)
      for(unsigned int j = 0; j < H; j++)
        g.setVal(dW1.getVal(i, j), k++);
    for(unsigned int j = 0; j < H; j++)
    {
      double s = 0.0;
      for(unsigned int n = 0; n < N; n++)
        s += dLdL1.getVal(n, j);
      g.setVal(s, k++);
    }
    for(unsigned int i = 0; i < H; i++)
      for(unsigned int j = 0; j < D; j++)
        g.setVal(dW2.getVal(i, j), k++);
    for(unsigned int d = 0; d < D; d++)
    {
      double s = 0.0;
      for(unsigned int n = 0; n < N; n++)
        s += dLdM.getVal(n, d);
      g.setVal(s, k++);
    }
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == q);
    CMatrix act(X.getRows(), H), dLdL1(X.getRows(), H);
    hidden(act, X);
    backHidden(dLdL1, dLdM, act);
    gX.gemm(dLdL1, W1, 1.0, 0.0, "n", "t");
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    const std::string base = join(prefix, getName());
    matrixNames(names, base, "W1", q, H);
    vectorNames(names, base, "b1", H);
    matrixNames(names, base, "W2", H, D);
    vectorNames(names, base, "b2", D);
  }
  CMean* clone() const { return new CMlpMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CMlpMean* o = dynamic_cast<const CMlpMean*>(&other);
    return o != 0 && o->q == q && o->H == H && o->D == D && W1.equals(o->W1, tol) && b1.equals(o->b1, tol)
      && W2.equals(o->W2, tol) && b2.equals(o->b2, tol);
  }
  std::string getName() const { return "mlpmap"; }
  std::string getType() const { return "mlp"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    writeToStream(out, "inputDim", q);
    writeToStream(out, "hiddenDim", H);
    writeToStream(out, "outputDim", D);
    W1.toStream(out);
    b1.toStream(out);
    W2.toStream(out);
    b2.toStream(out);
  }
  void readParamsFromStream(std::istream& in)
  {
    q = readIntFromStream(in, "inputDim");
    H = readIntFromStream(in, "hiddenDim");
    D = readIntFromStream(in, "outputDim");
    W1.fromStream(in);
    b1.fromStream(in);
    W2.fromStream(in);
    b2.fromStream(in);
    if(W1.getRows() != q || W1.getCols() != H || b1.getCols() != H || W2.getRows() != H
       || W2.getCols() != D || b2.getCols() != D)
      throw ndlexceptions::StreamFormatError("W1", "MLP mean sizes do not match inputDim, hiddenDim and outputDim.");
  }

 private:
  // act = tanh(X W1 + b1)
  void hidden(CMatrix& act, const CMatrix& X) const
  {
    act.gemm(X, W1, 1.0, 0.0, "n", "n");
    for(unsigned int n = 0; n < act.getRows(); n++)
      for(unsigned int j = 0; j < H; j++)
        act.setVal(std::tanh(act.getVal(n, j) + b1.getVal(j)), n, j);
  }
  // dLdL1 = (dLdM W2^T) .* (1 - act.^2)
  void backHidden(CMatrix& dLdL1, const CMatrix& dLdM, const CMatrix& act) const
  {
    dLdL1.gemm(dLdM, W2, 1.0, 0.0, "n", "t");
    for(unsigned int n = 0; n < dLdL1.getRows(); n++)
      for(unsigned int j = 0; j < H; j++)
      {
        const double a = act.getVal(n, j);
        dLdL1.setVal(dLdL1.getVal(n, j) * (1.0 - a * a), n, j);
      }
  }
  unsigned int q, H, D;
  CMatrix W1, b1, W2, b2;
};

// Scalar piecewise-linear map (GPy PiecewiseLinear). Parameters: values (K) then breaks (K), in
// the order given; the function is sorted by break internally. Outside the breaks the slope
// is 1: mu(x) = x + v - b beyond the first or last break. Breaks must be distinct.
class CPiecewiseLinearMean : public CMean
{
 public:
  CPiecewiseLinearMean() {}
  CPiecewiseLinearMean(const std::vector<double>& valuesIn, const std::vector<double>& breaksIn)
    : values(valuesIn), breaks(breaksIn)
  {
    DIMENSIONMATCH(values.size() == breaks.size() && !values.empty());
  }

  unsigned int getInputDim() const { return 1; }
  unsigned int getOutputDim() const { return 1; }
  unsigned int getNumParams() const { return 2 * (unsigned int)values.size(); }
  double getParam(unsigned int k) const
  {
    BOUNDCHECK(k < getNumParams());
    return k < values.size() ? values[k] : breaks[k - values.size()];
  }
  void setParam(double val, unsigned int k)
  {
    BOUNDCHECK(k < getNumParams());
    if(k < values.size()) values[k] = val; else breaks[k - values.size()] = val;
  }

  void compute(CMatrix& M, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == 1 && M.getRows() == X.getRows() && M.getCols() == 1);
    std::vector<unsigned int> order;
    sortOrder(order);
    const size_t K = order.size();
    for(unsigned int n = 0; n < X.getRows(); n++)
    {
      const double x = X.getVal(n, 0);
      const size_t seg = segment(order, x);
      double y;
      if(seg == 0)
        y = x + values[order[0]] - breaks[order[0]];
      else if(seg == K)
        y = x + values[order[K - 1]] - breaks[order[K - 1]];
      else
      {
        const double lo = breaks[order[seg - 1]], up = breaks[order[seg]];
        const double vlo = values[order[seg - 1]], vup = values[order[seg]];
        y = vlo + (x - lo) * (vup - vlo) / (up - lo);
      }
      M.setVal(y, n, 0);
    }
  }
  void gradParams(CMatrix& g, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(X.getCols() == 1 && dLdM.getCols() == 1 && dLdM.getRows() == X.getRows());
    DIMENSIONMATCH(g.getCols() == getNumParams());
    std::vector<unsigned int> order;
    sortOrder(order);
    const size_t K = order.size();
    g.zeros();
    for(unsigned int n = 0; n < X.getRows(); n++)
    {
      const double x = X.getVal(n, 0), dl = dLdM.getVal(n, 0);
      const size_t seg = segment(order, x);
      if(seg == 0 || seg == K)
      {
        const unsigned int p = order[seg == 0 ? 0 : K - 1];
        g.addVal(dl, p);                  // dL/dvalue
        g.addVal(-dl, K + p);             // dL/dbreak (mu = x + v - b)
      }
      else
      {
        const unsigned int pl = order[seg - 1], pu = order[seg];
        const double lo = breaks[pl], up = breaks[pu];
        const double span = up - lo;
        const double slope = (values[pu] - values[pl]) / span;
        g.addVal(dl * ((lo - x) / span + 1.0), pl);
        g.addVal(dl * (x - lo) / span, pu);
        g.addVal(dl * slope * (x - up) / span, K + pl);
        g.addVal(dl * slope * (lo - x) / span, K + pu);
      }
    }
  }
  void gradX(CMatrix& gX, const CMatrix& dLdM, const CMatrix& X) const
  {
    DIMENSIONMATCH(gX.getRows() == X.getRows() && gX.getCols() == 1 && X.getCols() == 1);
    std::vector<unsigned int> order;
    sortOrder(order);
    const size_t K = order.size();
    for(unsigned int n = 0; n < X.getRows(); n++)
    {
      const size_t seg = segment(order, X.getVal(n, 0));
      double slope = 1.0;
      if(seg != 0 && seg != K)
      {
        const unsigned int pl = order[seg - 1], pu = order[seg];
        slope = (values[pu] - values[pl]) / (breaks[pu] - breaks[pl]);
      }
      gX.setVal(dLdM.getVal(n, 0) * slope, n, 0);
    }
  }
  void paramNames(std::vector<std::string>& names, const std::string& prefix = "") const
  {
    const std::string base = join(prefix, getName());
    vectorNames(names, base, "values", (unsigned int)values.size());
    vectorNames(names, base, "breaks", (unsigned int)breaks.size());
  }
  CMean* clone() const { return new CPiecewiseLinearMean(*this); }
  bool equals(const CMean& other, double tol = ndlutil::MATCHTOL) const
  {
    const CPiecewiseLinearMean* o = dynamic_cast<const CPiecewiseLinearMean*>(&other);
    if(o == 0 || o->values.size() != values.size())
      return false;
    for(size_t i = 0; i < values.size(); i++)
      if(fabs(values[i] - o->values[i]) > tol || fabs(breaks[i] - o->breaks[i]) > tol)
        return false;
    return true;
  }
  std::string getName() const { return "piecewise_linear"; }
  std::string getType() const { return "piecewise_linear"; }

  void writeParamsToStream(std::ostream& out) const
  {
    writeToStream(out, "baseType", getBaseType());
    writeToStream(out, "type", getType());
    CMatrix v(1, (unsigned int)values.size()), b(1, (unsigned int)breaks.size());
    for(size_t i = 0; i < values.size(); i++)
    {
      v.setVal(values[i], i);
      b.setVal(breaks[i], i);
    }
    v.toStream(out);
    b.toStream(out);
  }
  void readParamsFromStream(std::istream& in)
  {
    CMatrix v, b;
    v.fromStream(in);
    b.fromStream(in);
    if(v.getRows() != 1 || b.getRows() != 1 || v.getCols() != b.getCols() || v.getCols() == 0)
      throw ndlexceptions::StreamFormatError("values", "Piecewise-linear mean needs equal-length values and breaks.");
    values.assign(v.getCols(), 0.0);
    breaks.assign(b.getCols(), 0.0);
    for(unsigned int i = 0; i < v.getCols(); i++)
    {
      values[i] = v.getVal(i);
      breaks[i] = b.getVal(i);
    }
  }

 private:
  // Indices of the breaks in ascending order; refuses tied breaks (zero-width segments).
  void sortOrder(std::vector<unsigned int>& order) const
  {
    order.resize(breaks.size());
    for(unsigned int i = 0; i < order.size(); i++)
      order[i] = i;
    std::sort(order.begin(), order.end(), [this](unsigned int a, unsigned int b) { return breaks[a] < breaks[b]; });
    for(size_t i = 1; i < order.size(); i++)
      if(breaks[order[i]] == breaks[order[i - 1]])
        throw ndlexceptions::Error("Piecewise-linear mean needs distinct breaks.");
  }
  // 0: below the first break; K: at or above the last; s in 1..K-1: breaks[s-1] <= x < breaks[s].
  size_t segment(const std::vector<unsigned int>& order, double x) const
  {
    size_t lo = 0, hi = order.size();
    while(lo < hi) // first index with breaks > x
    {
      const size_t mid = (lo + hi) / 2;
      if(breaks[order[mid]] > x) hi = mid; else lo = mid + 1;
    }
    return lo;
  }
  std::vector<double> values, breaks;
};

// Reads "version", "baseType=mean", "type=..." and the body, as readKernFromStream does.
inline CMean* readMeanFromStream(std::istream& in)
{
  CStreamInterface::readVersionFromStream(in);
  const std::string tbase = CStreamInterface::getBaseTypeStream(in);
  if(tbase != "mean")
    throw ndlexceptions::StreamFormatError("baseType", "Error mismatch between saved base type, " + tbase + ", and Class base type, mean.");
  const std::string type = CStreamInterface::getTypeStream(in);
  std::unique_ptr<CMean> p;
  if(type == "constant")
    p.reset(new CConstantMean());
  else if(type == "linear")
    p.reset(new CLinearMean());
  else if(type == "identity")
    p.reset(new CIdentityMean());
  else if(type == "additive")
    p.reset(new CAdditiveMean());
  else if(type == "compound")
    p.reset(new CCompoundMean());
  else if(type == "kernel")
    p.reset(new CKernelMean());
  else if(type == "mlp")
    p.reset(new CMlpMean());
  else if(type == "piecewise_linear")
    p.reset(new CPiecewiseLinearMean());
  else
    throw ndlexceptions::StreamFormatError("type", "Unknown mean function type " + type);
  p->readParamsFromStream(in);
  return p.release();
}

inline void CAdditiveMean::readParamsFromStream(std::istream& in)
{
  m1.reset(readMeanFromStream(in));
  m2.reset(readMeanFromStream(in));
  check();
}

inline void CCompoundMean::readParamsFromStream(std::istream& in)
{
  m1.reset(readMeanFromStream(in));
  m2.reset(readMeanFromStream(in));
  check();
}

#endif
