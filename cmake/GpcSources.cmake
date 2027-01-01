# Shared source lists for libgp (CIP-0020). Keep in sync with makefile libgp objects.
# Fortran entry is ndlfortran.f (not the archived f2c ndlfortran.c).
# Paths are relative to GPC_ROOT when set, else CMAKE_SOURCE_DIR.

if(NOT DEFINED GPC_ROOT)
  set(GPC_ROOT ${CMAKE_SOURCE_DIR})
endif()

set(GPC_LIBGP_CXX_SOURCES
  ${GPC_ROOT}/CClctrl.cpp
  ${GPC_ROOT}/CGp.cpp
  ${GPC_ROOT}/CInducing.cpp
  ${GPC_ROOT}/CCholAdjoint.cpp
  ${GPC_ROOT}/CLQAdjoint.cpp
  ${GPC_ROOT}/CMatrix.cpp
  ${GPC_ROOT}/CNoise.cpp
  ${GPC_ROOT}/CEpInference.cpp
  ${GPC_ROOT}/CLaplaceInference.cpp
  ${GPC_ROOT}/CInlaHyperparameters.cpp
  ${GPC_ROOT}/ndlutil.cpp
  ${GPC_ROOT}/ndlstrutil.cpp
  ${GPC_ROOT}/CTransform.cpp
  ${GPC_ROOT}/COptimisable.cpp
  ${GPC_ROOT}/CKern.cpp
  # CIP-004B: continuous-time SDE kernels + Kalman/RTS state-space model.
  ${GPC_ROOT}/CSde.cpp
  ${GPC_ROOT}/CStateSpace.cpp
  ${GPC_ROOT}/CMultioutput.cpp
  ${GPC_ROOT}/CDist.cpp
  ${GPC_ROOT}/ndlassert.cpp
  # CIP-001D follow-on: MAP / collapsed Bayesian GPLVM / MRD for the Python façade.
  ${GPC_ROOT}/CMltools.cpp
  ${GPC_ROOT}/CGplvm.cpp
  ${GPC_ROOT}/CBayesGplvm.cpp
  ${GPC_ROOT}/CMrd.cpp
  # CIP-0065: collapsed deep GP-LVM (needed by gpc.models.DeepGPLVM).
  ${GPC_ROOT}/CDeepGplvm.cpp
  # CIP-0035 / CIP-002A: SVGP stack + Adam (needed by gpc.models.DeepGP).
  ${GPC_ROOT}/CSvgp.cpp
  ${GPC_ROOT}/CSvgpStart.cpp
  ${GPC_ROOT}/CAdam.cpp
  ${GPC_ROOT}/CStochasticOptimisable.cpp
  ${GPC_ROOT}/CDeepGp.cpp
  ${GPC_ROOT}/CHmc.cpp
  ${GPC_ROOT}/CEss.cpp
  ${GPC_ROOT}/CLatentLogLik.cpp
  ${GPC_ROOT}/CControlVar.cpp
  ${GPC_ROOT}/CControlPlacement.cpp
  ${GPC_ROOT}/COde.cpp
  ${GPC_ROOT}/CTranscriptionModel.cpp
  ${GPC_ROOT}/CTranscriptionMcmc.cpp
  ${GPC_ROOT}/CWhitenedJointTarget.cpp
  ${GPC_ROOT}/CVariationalTarget.cpp
  # CIP-0016: interchange format reader/writer (gp import/export, gpc.interchange).
  ${GPC_ROOT}/CJson.cpp
  ${GPC_ROOT}/CInterchange.cpp
  # CIP-005E: IVM active-set GP classifier (needed by python gpc.models.IVM).
  ${GPC_ROOT}/CIvm.cpp
  # CIP-0071: support vector machine (needed by gpc.models.SVM).
  ${GPC_ROOT}/CSvm.cpp
  # CIP-005C Wave 2 / CIP-0030 Phase 4b: SVI Bayesian GPLVM Python façade.
  ${GPC_ROOT}/CSviBayesGplvm.cpp
)

set(GPC_LIBGP_FORTRAN_SOURCES
  ${GPC_ROOT}/ndlfortran.f
)

set(GPC_IVM_EXTRA_SOURCES)
# CGplvm / CBayesGplvm / CMrd / CDeepGplvm / CMltools / SVGP / Adam / CDeepGp live in gpc_lib.
set(GPC_GPLVM_EXTRA_SOURCES)
# SVI Bayesian GPLVM only — collapsed Bayes GPLVM and SVGP/Adam are in gpc_lib.
set(GPC_BGPLVM_EXTRA_SOURCES
  ${GPC_ROOT}/CSviBayesGplvm.cpp
)
# Match makefile ppa link line: CPpa + CSparsePpa (CMltools is in gpc_lib).
set(GPC_PPA_EXTRA_SOURCES
  ${GPC_ROOT}/CPpa.cpp
  ${GPC_ROOT}/CSparsePpa.cpp
)
