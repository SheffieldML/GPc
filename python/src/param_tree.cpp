#include "param_tree.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>

#include <pybind11/stl.h>

#include "CDist.h"
#include "CTransform.h"
#include "ndlexceptions.h"

namespace {

// stored = lengthscale^(-1/c), from CKern::lengthscalePower; c is 0 for a
// other parameters, whose value is scale*stored (CKern::pathScale).
double storedToNatural(double stored, double c, double scale)
{
  if(!(c > 0.0))
    return scale * stored;
  return c == 0.5 ? 1.0 / std::sqrt(stored) : std::pow(stored, -c);
}

std::string transformLabel(const CTransform* transform, double c, double scale)
{
  const CBoundedTransform* bounded = dynamic_cast<const CBoundedTransform*>(transform);
  if(bounded == 0 || (!(c > 0.0) && scale == 1.0))
    return transform->getType();
  // The lengthscale map is decreasing, so its bounds swap.
  const double a = storedToNatural(bounded->getLower(), c, scale);
  const double b = storedToNatural(bounded->getUpper(), c, scale);
  std::ostringstream label;
  label.precision(17);
  label << "bounded:" << std::min(a, b) << "," << std::max(a, b);
  return label.str();
}

std::string priorLabel(const CDist* prior, double c, double scale)
{
  // A prior given in natural units is held as a view of the stored value.
  if(const CPowerViewDist* view = dynamic_cast<const CPowerViewDist*>(prior))
    return view->getInner().getType();
  if(const CScaleViewDist* view = dynamic_cast<const CScaleViewDist*>(prior))
    return view->getInner().getType();
  if(scale != 1.0)
    return prior->getType() + "(stored value)";
  return c > 0.0 ? prior->getType() + "(inv_lengthscale)" : prior->getType();
}

SnapLeaf scalarLeaf(const std::string& name, double value, bool fixed)
{
  SnapLeaf leaf;
  leaf.name = name;
  leaf.shape.push_back(1);
  leaf.values.push_back(value);
  leaf.fixed.push_back(fixed);
  return leaf;
}

// Split "path[i,j]" into the path and its indices.
bool parseElement(const std::string& name, std::string& base, std::vector<unsigned int>& idx)
{
  const size_t open = name.rfind('[');
  if(open == std::string::npos || name[name.size() - 1] != ']')
    return false;
  base = name.substr(0, open);
  idx.clear();
  std::istringstream in(name.substr(open + 1, name.size() - open - 2));
  std::string item;
  while(std::getline(in, item, ','))
    idx.push_back(static_cast<unsigned int>(std::strtoul(item.c_str(), 0, 10)));
  return !idx.empty();
}

py::tuple attachToPy(const std::vector<std::pair<std::string, std::vector<unsigned int>>>& items)
{
  py::list out;
  for(size_t i = 0; i < items.size(); i++)
    out.append(py::make_tuple(items[i].first, py::tuple(py::cast(items[i].second))));
  return py::tuple(out);
}

py::dict leafToPy(const SnapLeaf& leaf)
{
  py::dict d;
  d["kind"] = "leaf";
  d["name"] = leaf.name;
  d["shape"] = py::tuple(py::cast(leaf.shape));
  d["values"] = py::array_t<double>(static_cast<py::ssize_t>(leaf.values.size()), leaf.values.data());
  py::array_t<bool> fixed(static_cast<py::ssize_t>(leaf.fixed.size()));
  auto f = fixed.mutable_unchecked<1>();
  for(size_t i = 0; i < leaf.fixed.size(); i++)
    f(i) = leaf.fixed[i];
  d["fixed"] = fixed;
  d["transforms"] = attachToPy(leaf.transforms);
  d["priors"] = attachToPy(leaf.priors);
  return d;
}

struct TreeNode
{
  std::string name;
  // Children in order of first appearance: leaf index, or -1 - (node index).
  std::vector<int> order;
  std::vector<TreeNode> nodes;
};

void insertLeaf(TreeNode& node, const std::string& path, int leafIndex)
{
  const size_t dot = path.find('.');
  if(dot == std::string::npos)
  {
    node.order.push_back(leafIndex);
    return;
  }
  const std::string head = path.substr(0, dot);
  for(size_t i = 0; i < node.nodes.size(); i++)
    if(node.nodes[i].name == head)
    {
      insertLeaf(node.nodes[i], path.substr(dot + 1), leafIndex);
      return;
    }
  node.nodes.push_back(TreeNode());
  node.nodes.back().name = head;
  node.order.push_back(-static_cast<int>(node.nodes.size()));
  insertLeaf(node.nodes.back(), path.substr(dot + 1), leafIndex);
}

py::dict nodeToPy(const TreeNode& node, const std::vector<py::dict>& leaves)
{
  py::list children;
  for(size_t i = 0; i < node.order.size(); i++)
  {
    const int k = node.order[i];
    if(k >= 0)
      children.append(leaves[k]);
    else
      children.append(nodeToPy(node.nodes[-k - 1], leaves));
  }
  py::dict d;
  d["kind"] = "node";
  d["name"] = node.name;
  d["children"] = py::tuple(children);
  return d;
}

} // namespace

void appendKernLeaves(std::vector<SnapLeaf>& out, const CKern& kern,
                      const std::vector<bool>& fixed, bool prefixAtomic)
{
  const std::vector<std::string> names = kern.paramPaths();
  const bool atomic = dynamic_cast<const CComponentKern*>(&kern) == 0;
  const std::string prefix = prefixAtomic && atomic ? kern.gpyComponentName() + "." : "";
  std::vector<std::pair<unsigned int, CDist*>> priors;
  kern.collectPriors(0, priors);
  for(unsigned int i = 0; i < kern.getNumParams(); i++)
  {
    const double c = kern.lengthscalePower(i);
    const double scale = kern.pathScale(i);
    SnapLeaf leaf = scalarLeaf(prefix + names[i], storedToNatural(kern.getParam(i), c, scale),
                               i < fixed.size() && fixed[i]);
    if(const CTransform* transform = kern.getParamTransform(i))
      leaf.transforms.push_back({transformLabel(transform, c, scale), {0}});
    for(size_t p = 0; p < priors.size(); p++)
      if(priors[p].first == i && priors[p].second != 0)
        leaf.priors.push_back({priorLabel(priors[p].second, c, scale), {0}});
    out.push_back(leaf);
  }
}

void appendInducingLeaves(std::vector<SnapLeaf>& out, const CInducing& inducing, bool fixed)
{
  if(inducing.getNumParams() == 0)
    return;
  const CMatrix& Z = inducing.centres();
  SnapLeaf leaf;
  leaf.name = "inducing_inputs";
  leaf.shape = {Z.getRows(), Z.getCols()};
  for(unsigned int i = 0; i < Z.getRows(); i++)
    for(unsigned int j = 0; j < Z.getCols(); j++)
      leaf.values.push_back(Z.getVal(i, j));
  leaf.fixed.assign(leaf.values.size(), fixed);
  out.push_back(leaf);
  if(inducing.getWindowWidth() <= 0.0)
    return; // no windows
  SnapLeaf width;
  width.name = "inducing.window_width";
  if(inducing.isWindowWidthUntied())
    for(unsigned int m = 0; m < inducing.numWindowWidths(); m++)
      width.values.push_back(inducing.getWindowWidthAt(m));
  else
    width.values.push_back(inducing.getWindowWidth());
  width.shape.push_back(static_cast<unsigned int>(width.values.size()));
  width.fixed.assign(width.values.size(), fixed || !inducing.learnsWindowWidth());
  if(dynamic_cast<const CInducingWeightSpace*>(&inducing) != 0)
  {
    std::ostringstream label;
    label << "bounded:" << CInducingWeightSpace::windowWidthMin() << ","
          << CInducingWeightSpace::windowWidthMax();
    std::vector<unsigned int> all;
    for(unsigned int i = 0; i < width.values.size(); i++)
      all.push_back(i);
    width.transforms.push_back({label.str(), all});
  }
  out.push_back(width);
}

void appendMeanLeaves(std::vector<SnapLeaf>& out, const CMean& mean, const std::vector<bool>& fixed)
{
  std::vector<std::string> names;
  mean.paramNames(names);
  std::string openArray; // base name of the array being collected
  std::vector<unsigned int> last;
  for(unsigned int i = 0; i < mean.getNumParams(); i++)
  {
    const bool isFixed = i < fixed.size() && fixed[i];
    std::string base;
    std::vector<unsigned int> idx;
    if(!parseElement(names[i], base, idx))
    {
      out.push_back(scalarLeaf("mean_function." + names[i], mean.getParam(i), isFixed));
      openArray.clear();
      continue;
    }
    if(base != openArray)
    {
      SnapLeaf leaf;
      leaf.name = "mean_function." + base;
      out.push_back(leaf);
      openArray = base;
    }
    SnapLeaf& leaf = out.back();
    leaf.values.push_back(mean.getParam(i));
    leaf.fixed.push_back(isFixed);
    // Elements arrive in C order, so the last one gives the shape.
    leaf.shape = idx;
    for(size_t d = 0; d < leaf.shape.size(); d++)
      leaf.shape[d]++;
  }
}

void appendNoiseLeaf(std::vector<SnapLeaf>& out, double variance, bool fixed, const CNoise* noise)
{
  SnapLeaf leaf = scalarLeaf("likelihood.variance", variance, fixed);
  leaf.transforms.push_back({"exp", {0}});
  if(noise != 0 && noise->getNumParams() > 0)
    for(unsigned int p = 0; p < noise->getNumPriors(); p++)
      if(noise->getPriorIndex(p) == noise->getNumParams() - 1)
        leaf.priors.push_back({noise->getPrior(p)->getType(), {0}});
  out.push_back(leaf);
}

py::dict treeSnapshot(const std::string& rootName, const std::vector<SnapLeaf>& leaves,
                      py::array_t<double> flatten, py::dict aliases)
{
  TreeNode root;
  root.name = rootName;
  std::vector<py::dict> pyLeaves;
  py::list leafList;
  for(size_t i = 0; i < leaves.size(); i++)
  {
    pyLeaves.push_back(leafToPy(leaves[i]));
    leafList.append(pyLeaves.back());
    insertLeaf(root, leaves[i].name, static_cast<int>(i));
  }
  py::dict out;
  out["root"] = nodeToPy(root, pyLeaves);
  out["leaves"] = py::tuple(leafList);
  out["flatten"] = flatten;
  out["aliases"] = aliases;
  return out;
}

py::dict kernSnapshot(const CKern& kern)
{
  std::vector<SnapLeaf> leaves;
  appendKernLeaves(leaves, kern);
  py::array_t<double> flat(static_cast<py::ssize_t>(kern.getNumParams()));
  auto f = flat.mutable_unchecked<1>();
  for(unsigned int i = 0; i < kern.getNumParams(); i++)
    f(i) = kern.getTransParam(i);
  return treeSnapshot(kern.gpyComponentName(), leaves, flat);
}

void kernUnflatten(CKern& kern, const CMatrix& vec)
{
  if(vec.getCols() != kern.getNumParams())
    throw ndlexceptions::Error("unflatten: the vector does not have one entry per kernel parameter.");
  for(unsigned int i = 0; i < kern.getNumParams(); i++)
    kern.setTransParam(vec.getVal(i), i);
}
