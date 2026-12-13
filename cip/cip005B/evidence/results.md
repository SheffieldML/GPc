# CIP-005B evidence results

Measured 2026-12-08 on `main` at 13a1c7a, Linux x86_64, g++ 13, valgrind 3.22.0, reference BLAS/LAPACK, Fortran shim (no gfortran on the measuring machine; the shim only replaces special functions and L-BFGS, none of which sit on the measured paths). Reproduce with `make elemcount` (or `build_O0.sh` then `run_cases.sh`) from the repo root.

**2026-12-13:** Phase 0 convenience target `make elemcount` landed. Full callgrind re-baseline after Phase 1–2 code lands should be captured on Linux CI (`.github/workflows/elemcount.yml`); macOS agents without valgrind skip local reconfirm.

**2026-12-13 (CI slim):** PR `Elemcount` runs `make elemcount-ci` against [`cases-ci.txt`](./cases-ci.txt) then [`gate_pairs.py`](./gate_pairs.py), with `OPENBLAS_NUM_THREADS=1` and `benchGPc --warm 0`. Full [`cases.txt`](./cases.txt) remains `make elemcount` / `workflow_dispatch`.

**2026-12-13 (Phase 3):** `cases-ci.txt` also includes `deepgp_rbf_B64_M20` / `M40` for the packing gate. Variational pack paths use `CMatrix::packLowerTri` / `dcopy_` so outside-`CMatrix` M² terms in `packQGradsFromMS` / `packOptIntoStochastic` should drop on the next Linux callgrind run.

**2026-12-13 (Phase 5 hard gate):** PR `Elemcount` runs `make elemcount-ci` then `gate_pairs.py` on [`pairs-ci.txt`](./pairs-ci.txt) (DTCVAR/FITC/SVGP \(N\) pairs; deep-GP \(M\) pair). A mismatch fails the job. Dense RBF/MLP and likelihood-zoo remain full `cases.txt` only.

## Per-step element access by caller (`run_cases.sh`)

```
# /tmp/cip005B/cg/ftc_rbf_N400_r3.out: element accesses per step: 2,033; outside CMatrix: 1,633
       1,200  CStationaryKern::fillSymWorkspace
         400  [CMatrix] logDet
         400  CWhiteKern::compute
           6  CGp::logLikelihoodGradient
           6  CGp::updateG
           6  CKern::getGradTransParams
           6  perturbFromBase
           3  CGp::setOptParams
           2  CRbfKern::getGradParams
           2  CGp::updateM
           1  CGp::updateAD
           1  CKern::getGradParams

# /tmp/cip005B/cg/ftc_mlp_N200_r3.out: element accesses per step: 241,643; outside CMatrix: 241,443
     160,603  CMlpKern::getGradParams
      80,600  CMlpKern::compute
         200  [CMatrix] logDet
         200  CWhiteKern::compute
           8  CKern::getGradTransParams
           8  CGp::logLikelihoodGradient
           8  CGp::updateG
           8  perturbFromBase
           4  CGp::setOptParams
           2  CGp::updateM
           1  CGp::updateAD
           1  CKern::getGradParams

# /tmp/cip005B/cg/ftc_mlp_N400_r3.out: element accesses per step: 963,243; outside CMatrix: 962,843
     641,203  CMlpKern::getGradParams
     321,200  CMlpKern::compute
         400  [CMatrix] logDet
         400  CWhiteKern::compute
           8  perturbFromBase
           8  CKern::getGradTransParams
           8  CGp::logLikelihoodGradient
           8  CGp::updateG
           4  CGp::setOptParams
           2  CGp::updateM
           1  CKern::getGradParams
           1  CGp::updateAD

# /tmp/cip005B/cg/dtcvar_rbf_N1000_M50_r3.out: element accesses per step: 423,375; outside CMatrix: 318,125
     105,050  lqFormQ
     100,050  lqBuildStackedIA
      52,700  [CMatrix] CMatrix::sumRow
      52,500  [CMatrix] CMatrix::dotMultiply
      52,001  CGp::updateAD
      12,650  cholSymbolicRevLower
      11,476  CGp::gpCovGrads
       5,150  lqFactorWide
       5,100  upperToLower
       5,100  phiTrilHalfDiag
       4,200  CStationaryKern::fillRectWorkspace
       3,775  lowerToSymmetric

# /tmp/cip005B/cg/dtcvar_rbf_N2000_M50_r3.out: element accesses per step: 783,375; outside CMatrix: 578,125
     205,050  lqFormQ
     200,050  lqBuildStackedIA
     104,001  CGp::updateAD
     102,700  [CMatrix] CMatrix::sumRow
     102,500  [CMatrix] CMatrix::dotMultiply
      12,650  cholSymbolicRevLower
      11,476  CGp::gpCovGrads
       8,200  CStationaryKern::fillRectWorkspace
       5,150  lqFactorWide
       5,100  upperToLower
       5,100  phiTrilHalfDiag
       4,002  CKern::getDiagGradParams

# /tmp/cip005B/cg/dtcvar_rbf_N1000_M100_r3.out: element accesses per step: 956,675; outside CMatrix: 736,175
     220,100  lqFormQ
     200,100  lqBuildStackedIA
     110,400  [CMatrix] CMatrix::sumRow
     110,000  [CMatrix] CMatrix::dotMultiply
     102,001  CGp::updateAD
      50,300  cholSymbolicRevLower
      45,451  CGp::gpCovGrads
      20,300  lqFactorWide
      20,200  phiTrilHalfDiag
      20,200  upperToLower
      15,050  lqAdjoint
      15,050  lowerToSymmetric

# /tmp/cip005B/cg/dtcvar_mlp_N1000_M50_r3.out: element accesses per step: 1,048,993; outside CMatrix: 1,048,943
     421,206  CMlpKern::getGradParams
     158,100  mlpFirstArgGrad
     157,200  CMlpKern::compute
     105,050  lqFormQ
     100,050  lqBuildStackedIA
      52,001  CGp::updateAD
      12,650  cholSymbolicRevLower
      11,476  CGp::gpCovGrads
       5,150  lqFactorWide
       5,100  phiTrilHalfDiag
       5,100  upperToLower
       3,775  lqAdjoint

# /tmp/cip005B/cg/dtcvar_mlp_N2000_M50_r3.out: element accesses per step: 2,016,993; outside CMatrix: 2,016,943
     832,206  CMlpKern::getGradParams
     309,200  CMlpKern::compute
     308,100  mlpFirstArgGrad
     205,050  lqFormQ
     200,050  lqBuildStackedIA
     104,001  CGp::updateAD
      12,650  cholSymbolicRevLower
      11,476  CGp::gpCovGrads
       5,150  lqFactorWide
       5,100  upperToLower
       5,100  phiTrilHalfDiag
       3,775  lqAdjoint

# /tmp/cip005B/cg/dtcvar_mlp_N1000_M100_r3.out: element accesses per step: 2,234,893; outside CMatrix: 2,234,793
     851,406  CMlpKern::getGradParams
     331,200  mlpFirstArgGrad
     322,400  CMlpKern::compute
     220,100  lqFormQ
     200,100  lqBuildStackedIA
     102,001  CGp::updateAD
      50,300  cholSymbolicRevLower
      45,451  CGp::gpCovGrads
      20,300  lqFactorWide
      20,200  phiTrilHalfDiag
      20,200  upperToLower
      15,050  lqAdjoint

# /tmp/cip005B/cg/fitc_rbf_N1000_M50_r3.out: element accesses per step: 450,625; outside CMatrix: 345,375
     105,050  lqFormQ
     100,050  lqBuildStackedIA
      54,001  CGp::updateAD
      52,700  [CMatrix] CMatrix::sumRow
      52,500  [CMatrix] CMatrix::dotMultiply
      36,676  CGp::gpCovGrads
      12,650  cholSymbolicRevLower
       5,150  lqFactorWide
       5,100  upperToLower
       5,100  phiTrilHalfDiag
       4,200  CStationaryKern::fillRectWorkspace
       3,775  lowerToSymmetric

# /tmp/cip005B/cg/fitc_rbf_N2000_M50_r3.out: element accesses per step: 835,625; outside CMatrix: 630,375
     205,050  lqFormQ
     200,050  lqBuildStackedIA
     108,001  CGp::updateAD
     102,700  [CMatrix] CMatrix::sumRow
     102,500  [CMatrix] CMatrix::dotMultiply
      59,676  CGp::gpCovGrads
      12,650  cholSymbolicRevLower
       8,200  CStationaryKern::fillRectWorkspace
       5,150  lqFactorWide
       5,100  phiTrilHalfDiag
       5,100  upperToLower
       4,002  CKern::getDiagGradParams

# /tmp/cip005B/cg/svgp_rbf_N1000_M50_r3.out: element accesses per step: 420,731; outside CMatrix: 315,481
     259,681  CSvgp::elboGrad
      52,700  [CMatrix] CMatrix::sumRow
      52,500  [CMatrix] CMatrix::dotMultiply
      12,650  cholSymbolicRevLower
      10,000  CSvgp::expectedLogLikBatch
       8,000  CSvgp::fillMarginals
       5,100  phiTrilHalfDiag
       5,100  upperToLower
       4,200  CStationaryKern::fillRectWorkspace
       3,775  lowerToSymmetric
       2,002  CKern::getDiagGradParams
       2,000  CSvgp::ensureFullData

# /tmp/cip005B/cg/svgp_rbf_N2000_M50_r3.out: element accesses per step: 802,731; outside CMatrix: 597,481
     515,681  CSvgp::elboGrad
     102,700  [CMatrix] CMatrix::sumRow
     102,500  [CMatrix] CMatrix::dotMultiply
      20,000  CSvgp::expectedLogLikBatch
      16,000  CSvgp::fillMarginals
      12,650  cholSymbolicRevLower
       8,200  CStationaryKern::fillRectWorkspace
       5,100  phiTrilHalfDiag
       5,100  upperToLower
       4,002  CKern::getDiagGradParams
       4,000  CSvgp::ensureFullData
       3,775  lowerToSymmetric

# /tmp/cip005B/cg/svgp_rbf_N1000_M100_r3.out: element accesses per step: 881,906; outside CMatrix: 661,406
     520,856  CSvgp::elboGrad
     110,400  [CMatrix] CMatrix::sumRow
     110,000  [CMatrix] CMatrix::dotMultiply
      50,300  cholSymbolicRevLower
      20,200  phiTrilHalfDiag
      20,200  upperToLower
      15,050  lowerToSymmetric
      10,000  CSvgp::expectedLogLikBatch
       8,000  CSvgp::fillMarginals
       4,950  trsmAdjointUT
       4,400  CStationaryKern::fillRectWorkspace
       2,002  CKern::getDiagGradParams

# /tmp/cip005B/cg/deepgp_rbf_B64_M20_r3.out: element accesses per step: 210,954; outside CMatrix: 202,294
      65,854  CSvgp::marginalsGradAt
      32,426  CDeepGp::objectiveGradBatch
      25,200  CSvgp::packQGradsFromMS
      12,800  CSvgp::expectedLogLikBatch
      11,520  CSvgp::fillMarginalsFromX
      10,500  CSvgp::upperCholOfS
       7,190  packOptIntoStochastic
       6,900  CSvgp::klGradPackedQ
       6,014  CSvgp::elboGradAt
       5,720  CSvgp::accumulateDataTermQGrads
       4,640  [CMatrix] CMatrix::dotMultiply
       4,120  cholSymbolicRevLower

# /tmp/cip005B/cg/deepgp_rbf_B128_M20_r3.out: element accesses per step: 324,170; outside CMatrix: 309,110
     131,134  CSvgp::marginalsGradAt
      36,522  CDeepGp::objectiveGradBatch
      25,600  CSvgp::expectedLogLikBatch
      25,200  CSvgp::packQGradsFromMS
      23,040  CSvgp::fillMarginalsFromX
      11,454  CSvgp::elboGradAt
      10,500  CSvgp::upperCholOfS
       8,480  [CMatrix] CMatrix::dotMultiply
       7,640  CSvgp::accumulateDataTermQGrads
       7,190  packOptIntoStochastic
       6,900  CSvgp::klGradPackedQ
       6,080  [CMatrix] CMatrix::sumRow

# /tmp/cip005B/cg/deepgp_rbf_B64_M40_r3.out: element accesses per step: 548,634; outside CMatrix: 528,114
     131,624  CSvgp::marginalsGradAt
     108,726  CDeepGp::objectiveGradBatch
      98,400  CSvgp::packQGradsFromMS
      41,000  CSvgp::upperCholOfS
      26,370  packOptIntoStochastic
      25,800  CSvgp::klGradPackedQ
      17,520  CSvgp::accumulateDataTermQGrads
      16,240  cholSymbolicRevLower
      12,800  CSvgp::expectedLogLikBatch
      11,520  CSvgp::fillMarginalsFromX
      10,880  [CMatrix] CMatrix::dotMultiply
       8,640  [CMatrix] CMatrix::sumRow

# /tmp/cip005B/cg/deepgp_mlp_B64_M20_r3.out: element accesses per step: 263,718; outside CMatrix: 263,218
      65,856  CSvgp::marginalsGradAt
      32,436  CDeepGp::objectiveGradBatch
      25,260  CMlpKern::getGradParams
      25,200  CSvgp::packQGradsFromMS
      23,928  CMlpKern::compute
      15,720  mlpFirstArgGrad
      12,800  CSvgp::expectedLogLikBatch
      11,520  CSvgp::fillMarginalsFromX
      10,500  CSvgp::upperCholOfS
       7,194  packOptIntoStochastic
       6,900  CSvgp::klGradPackedQ
       6,016  CSvgp::elboGradAt

# /tmp/cip005B/cg/deepgp_mlp_B128_M20_r3.out: element accesses per step: 427,238; outside CMatrix: 426,738
     131,136  CSvgp::marginalsGradAt
      47,736  CMlpKern::compute
      47,148  CMlpKern::getGradParams
      36,532  CDeepGp::objectiveGradBatch
      28,200  mlpFirstArgGrad
      25,600  CSvgp::expectedLogLikBatch
      25,200  CSvgp::packQGradsFromMS
      23,040  CSvgp::fillMarginalsFromX
      11,456  CSvgp::elboGradAt
      10,500  CSvgp::upperCholOfS
       7,640  CSvgp::accumulateDataTermQGrads
       7,194  packOptIntoStochastic

# /tmp/cip005B/cg/deepgp_mlp_B64_M40_r3.out: element accesses per step: 664,578; outside CMatrix: 663,578
     131,626  CSvgp::marginalsGradAt
     108,736  CDeepGp::objectiveGradBatch
      98,400  CSvgp::packQGradsFromMS
      55,500  CMlpKern::getGradParams
      47,088  CMlpKern::compute
      41,000  CSvgp::upperCholOfS
      35,280  mlpFirstArgGrad
      26,374  packOptIntoStochastic
      25,800  CSvgp::klGradPackedQ
      17,520  CSvgp::accumulateDataTermQGrads
      16,240  cholSymbolicRevLower
      12,800  CSvgp::expectedLogLikBatch

# /tmp/cip005B/cg/ftc_rbf_N200_r3.out: element accesses per step: 1,033; outside CMatrix: 833
         600  CStationaryKern::fillSymWorkspace
         200  [CMatrix] logDet
         200  CWhiteKern::compute
           6  CGp::updateG
           6  perturbFromBase
           6  CKern::getGradTransParams
           6  CGp::logLikelihoodGradient
           3  CGp::setOptParams
           2  CGp::updateM
           2  CRbfKern::getGradParams
           1  CKern::getGradParams
           1  CGp::updateAD

```

## Kernel bulk-method coverage (`kern_coverage.py CKern.h`)

"yes" means the class or an ancestor below `CKern` declares the method; it does not mean the body is free of element loops (next section).

```
72 CKern subclasses in CKern.h
kernel                      K(X,X2)          K(X)             diag             dθ(X,X2)         dθ(X)            dθ diag          dX bulk          dX via cotangent dZ via cotangent
CArcCosineKern              -                -                -                yes              yes              -                -                -                -               
CArdKern                    -                -                -                -                -                -                -                -                -               
CBasisFuncKern              yes              yes              -                yes              yes              -                -                -                -               
CBiasKern                   yes              yes              yes              -                -                -                -                -                -               
CBrownianKern               -                -                -                yes              yes              -                -                -                -               
CChangePointBasisFuncKern   yes              yes              -                yes              yes              -                -                -                -               
CCmpndKern                  yes              yes              yes              yes              yes              yes              -                yes              yes             
CComponentKern              -                -                -                -                -                -                -                -                -               
CConvKern                   yes              yes              yes              yes              yes              yes              -                -                -               
CCoregionalizeKern          -                -                -                yes              yes              -                -                -                -               
CCosineKern                 yes              yes              yes              yes              yes              -                -                -                -               
CDeTimeKern                 yes              yes              -                yes              yes              -                -                -                -               
CDiffKern                   yes              yes              -                yes              yes              -                -                -                -               
CDomainKern                 yes              yes              -                yes              yes              -                -                -                -               
CEqKern                     yes              yes              yes              yes              yes              -                -                yes              yes             
CExpKern                    yes              yes              yes              yes              yes              -                -                -                -               
CExpQuadCosineKern          yes              yes              yes              yes              yes              -                -                -                -               
CFixedKern                  yes              yes              -                -                -                -                -                -                -               
CGridRbfKern                yes              yes              -                yes              yes              -                -                -                -               
CHierarchicalKern           yes              yes              -                yes              yes              -                -                -                -               
CIndependentOutputsKern     yes              yes              -                yes              yes              -                -                -                -               
CIndexWhiteKern             -                -                -                -                -                -                -                -                -               
CIntegralKern               yes              yes              -                yes              yes              -                -                -                -               
CIntegralLimitsKern         yes              yes              -                yes              yes              -                -                -                -               
CIntegratedBrownianKern     -                -                -                yes              yes              -                -                -                -               
CLfmKern                    -                -                -                yes              yes              yes              -                -                -               
CLinKern                    yes              yes              -                -                -                yes              -                yes              yes             
CLinardKern                 -                -                -                yes              yes              -                -                -                -               
CLinearFullKern             yes              yes              -                yes              yes              -                -                -                -               
CLinearSlopeBasisFuncKern   yes              yes              -                yes              yes              -                -                -                -               
CLogisticBasisFuncKern      yes              yes              -                yes              yes              -                -                -                -               
CMatern32Kern               yes              yes              yes              yes              yes              -                -                -                -               
CMatern32ardKern            -                -                -                yes              yes              -                -                -                -               
CMatern52Kern               yes              yes              yes              yes              yes              -                -                -                -               
CMatern52ardKern            -                -                -                yes              yes              -                -                -                -               
CMlpKern                    yes              yes              -                yes              yes              -                -                yes              yes             
CMlpardKern                 -                -                -                yes              yes              -                -                yes              yes             
CMultiDimIntegralLimitsKern yes              yes              -                yes              yes              -                -                -                -               
CMultioutputDerivKern       yes              yes              -                yes              yes              -                -                -                -               
CMultioutputKern            yes              yes              -                yes              yes              -                -                -                -               
COdeStKern                  yes              yes              -                yes              yes              -                -                -                -               
COdeTKern                   yes              yes              -                yes              yes              -                -                -                -               
COdeUyKern                  yes              yes              -                yes              yes              -                -                -                -               
COdeUycKern                 yes              yes              -                yes              yes              -                -                -                -               
CPeriodicExpKern            yes              yes              -                -                -                -                -                -                -               
CPeriodicMatern32Kern       yes              yes              -                -                -                -                -                -                -               
CPeriodicMatern52Kern       yes              yes              -                -                -                -                -                -                -               
CPeriodicSpectralKern       yes              yes              -                -                -                -                -                -                -               
CPolyBasisFuncKern          yes              yes              -                yes              yes              -                -                -                -               
CPolyKern                   -                -                -                yes              yes              -                -                -                -               
CPolyardKern                -                -                -                yes              yes              -                -                -                -               
CPrecomputedKern            -                -                -                -                -                -                -                -                -               
CRatQuadKern                yes              yes              yes              yes              yes              -                -                -                -               
CRatQuadardKern             -                -                -                yes              yes              -                -                -                -               
CRbfKern                    yes              yes              yes              yes              yes              -                -                yes              yes             
CRbfardKern                 -                -                -                yes              yes              -                -                yes              -               
CReluKern                   yes              yes              -                yes              yes              -                -                yes              yes             
CReluardKern                yes              yes              -                yes              yes              -                -                yes              yes             
CSimKern                    -                -                -                yes              yes              yes              -                -                -               
CSincKern                   yes              yes              yes              yes              yes              -                -                -                -               
CSplineKern                 yes              yes              -                yes              yes              -                -                -                -               
CSplitKern                  yes              yes              -                yes              yes              -                -                -                -               
CStationaryKern             yes              yes              -                -                -                -                -                -                -               
CStdPeriodicKern            -                -                yes              yes              yes              -                -                -                -               
CSymmetricKern              yes              yes              -                yes              yes              -                -                -                -               
CTensorKern                 yes              yes              yes              yes              yes              yes              -                -                -               
CTruncLinearInfKern         yes              yes              -                yes              yes              -                -                -                -               
CTruncLinearKern            yes              yes              -                yes              yes              -                -                -                -               
CWhiteHeteroscedasticKern   -                -                -                -                -                -                -                -                -               
CWhiteKern                  yes              yes              yes              -                -                -                -                -                -               
CWhitefixedKern             yes              yes              yes              -                -                -                -                -                -               
CWienerVelocityKern         -                -                -                yes              yes              -                -                -                -               
TOTAL                       51/72            51/72            16/72            57/72            57/72            6/72             0/72             9/72             8/72            
```

## Overrides that still loop element-wise (`bulk_bodies.py CKern.cpp`, heuristic)

Counts definitions in `CKern.cpp` only (inline header bodies are not scanned).

```
diagCompute        defined in  15 kernel classes; element-wise inside: 0
getGradX(point)    defined in  59 kernel classes; element-wise inside: 36
compute            defined in  33 kernel classes; element-wise inside: 24
getGradParams      defined in  50 kernel classes; element-wise inside: 37
inducingGradZ      defined in   7 kernel classes; element-wise inside: 0
inducingGradX      defined in   8 kernel classes; element-wise inside: 2
```
