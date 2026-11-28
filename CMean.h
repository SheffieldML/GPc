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
    const std::string base = join(prefix, getName());
    // paramz numbers duplicate siblings: name, name_1.
    std::vector<std::string> a, b;
    m1->paramNames(a, base);
    m2->paramNames(b, base);
    if(m1->getName() == m2->getName())
    {
      const std::string from = base + "." + m2->getName() + ".";
      const std::string to = base + "." + m2->getName() + "_1.";
      for(size_t i = 0; i < b.size(); i++)
        if(b[i].compare(0, from.size(), from) == 0)
          b[i] = to + b[i].substr(from.size());
    }
    names.insert(names.end(), a.begin(), a.end());
    names.insert(names.end(), b.begin(), b.end());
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

#endif
