// Python snapshots of kernel and model parameters for gpc.core.ParameterTree
// (CIP-005F Phase C, CIP-0069 Phase 1).
#ifndef GPC_PARAM_TREE_H
#define GPC_PARAM_TREE_H

#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "CInducing.h"
#include "CKern.h"
#include "CMean.h"
#include "CNoise.h"

namespace py = pybind11;

// One GPy-shaped leaf. Values are flat in C order and in the units the name
// states: a leaf called lengthscale holds the lengthscale, although RBF kernels
// store its inverse square. Bounds are converted to the same units.
struct SnapLeaf
{
  std::string name; // dotted path; the parts before the last become nodes
  std::vector<unsigned int> shape;
  std::vector<double> values;
  std::vector<bool> fixed;
  std::vector<std::pair<std::string, std::vector<unsigned int>>> transforms;
  std::vector<std::pair<std::string, std::vector<unsigned int>>> priors;
};

// Leaves of kern in stored order, named as in CKern::paramPaths. fixed has one
// entry per parameter, or is empty when nothing is fixed. An atomic kernel's
// names are prefixed when prefixAtomic is set, as they are inside a compound.
void appendKernLeaves(std::vector<SnapLeaf>& out, const CKern& kern,
                      const std::vector<bool>& fixed = {}, bool prefixAtomic = false);
// Centres (M x domainDim) and learnable window widths. Hermite windows are fixed
// by construction and have no leaf.
void appendInducingLeaves(std::vector<SnapLeaf>& out, const CInducing& inducing, bool fixed);
// The elements of one array, "linmap.A[0,1]" and so on, become one leaf.
void appendMeanLeaves(std::vector<SnapLeaf>& out, const CMean& mean,
                      const std::vector<bool>& fixed = {});
// likelihood.variance, whatever the model stores (sparse models store beta).
void appendNoiseLeaf(std::vector<SnapLeaf>& out, double variance, bool fixed,
                     const CNoise* noise = 0);

// aliases maps a tied follower's leaf name to that of the member it follows.
py::dict treeSnapshot(const std::string& rootName, const std::vector<SnapLeaf>& leaves,
                      py::array_t<double> flatten, py::dict aliases = py::dict());

// Snapshot of a kernel on its own; also gives the optimiser vector.
py::dict kernSnapshot(const CKern& kern);
// Inverse of the kernel's optimiser vector: writes vec into kern.
void kernUnflatten(CKern& kern, const CMatrix& vec);

#endif
