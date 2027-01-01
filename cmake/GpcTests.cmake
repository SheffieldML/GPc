# CIP-0020 Phase C: optional CMake/CTest mirrors of makefile unit / matio-gate binaries.
# Does not replace make run-matio-tests as the CI hard gate.

include(CTest)
if(NOT BUILD_TESTING)
  return()
endif()

function(gpc_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE gpc_lib)
  if(APPLE)
    set_target_properties(${name} PROPERTIES
      BUILD_RPATH "/opt/homebrew/opt/openblas/lib;/opt/homebrew/opt/gcc/lib/gcc/current")
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY ${GPC_ROOT})
endfunction()

# Units that do not require libmatio at link time (still part of the make matio-tests gate).
gpc_add_test(testNdlutil ${GPC_ROOT}/testNdlutil.cpp)
gpc_add_test(testTransform ${GPC_ROOT}/testTransform.cpp)
gpc_add_test(testOptimisable ${GPC_ROOT}/testOptimisable.cpp)
gpc_add_test(testParamPaths ${GPC_ROOT}/testParamPaths.cpp)
gpc_add_test(testNoisePrior ${GPC_ROOT}/testNoisePrior.cpp)
gpc_add_test(testLaplaceGrad ${GPC_ROOT}/testLaplaceGrad.cpp)
gpc_add_test(testInlaHyperparameters ${GPC_ROOT}/testInlaHyperparameters.cpp)
gpc_add_test(testHmc ${GPC_ROOT}/testHmc.cpp)
gpc_add_test(testEss ${GPC_ROOT}/testEss.cpp)
gpc_add_test(testKernRow ${GPC_ROOT}/testKernRow.cpp)
gpc_add_test(testSvm ${GPC_ROOT}/testSvm.cpp)
gpc_add_test(testIvmSelection ${GPC_ROOT}/testIvmSelection.cpp)
gpc_add_test(testControlVar ${GPC_ROOT}/testControlVar.cpp)
gpc_add_test(testOdeLik ${GPC_ROOT}/testOdeLik.cpp)
gpc_add_test(testWhitenedJoint ${GPC_ROOT}/testWhitenedJoint.cpp)
# makefile links CPpa.o for variational HMC over PPA; CPpa is not in gpc_lib.
gpc_add_test(testVariationalHmc ${GPC_ROOT}/testVariationalHmc.cpp ${GPC_ROOT}/CPpa.cpp)
gpc_add_test(testCholAdjoint ${GPC_ROOT}/testCholAdjoint.cpp)
gpc_add_test(testLQAdjoint ${GPC_ROOT}/testLQAdjoint.cpp)
gpc_add_test(testDist ${GPC_ROOT}/testDist.cpp)
gpc_add_test(testKern ${GPC_ROOT}/testKern.cpp)
gpc_add_test(testDiagGradParams ${GPC_ROOT}/testDiagGradParams.cpp)
gpc_add_test(testInducingGradZ ${GPC_ROOT}/testInducingGradZ.cpp)
gpc_add_test(testInducingHermite ${GPC_ROOT}/testInducingHermite.cpp)
gpc_add_test(testNoise ${GPC_ROOT}/testNoise.cpp)
gpc_add_test(testMatrix ${GPC_ROOT}/testMatrix.cpp)
gpc_add_test(testCoregionalize ${GPC_ROOT}/testCoregionalize.cpp)
gpc_add_test(testPsi ${GPC_ROOT}/testPsi.cpp)

# CMltools is in gpc_lib; keep an alias for older test link lines.
add_library(gpc_mltools INTERFACE)
target_link_libraries(gpc_mltools INTERFACE gpc_lib)

gpc_add_test(testGp ${GPC_ROOT}/testGp.cpp)
target_link_libraries(testGp PRIVATE gpc_lib)

gpc_add_test(testCGp ${GPC_ROOT}/testCGp.cpp)
target_link_libraries(testCGp PRIVATE gpc_lib)

# CBayesGplvm is in gpc_lib; keep an alias target for MRD / test link lines.
add_library(gpc_bayes_gplvm INTERFACE)
target_link_libraries(gpc_bayes_gplvm INTERFACE gpc_lib)

gpc_add_test(testBayesGplvm ${GPC_ROOT}/testBayesGplvm.cpp)
target_link_libraries(testBayesGplvm PRIVATE gpc_lib)

add_library(gpc_mrd STATIC ${GPC_ROOT}/CMrd.cpp)
target_link_libraries(gpc_mrd PUBLIC gpc_lib)

gpc_add_test(testMrd ${GPC_ROOT}/testMrd.cpp)
target_link_libraries(testMrd PRIVATE gpc_mrd)

# CIP-0065: CDeepGplvm is in gpc_lib (with CMrd / CBayesGplvm).
gpc_add_test(testDeepGplvm ${GPC_ROOT}/testDeepGplvm.cpp)
target_link_libraries(testDeepGplvm PRIVATE gpc_lib)

# Fixture-backed suites need _NDLMATIO for numeric .mat loads (same as make USE_MATIO=1).
if(NOT GPC_USE_MATIO)
  set_tests_properties(
    testDist testKern testNoise testMatrix testGp testCGp testPsi testBayesGplvm testMrd testDeepGplvm
    PROPERTIES DISABLED TRUE)
endif()
