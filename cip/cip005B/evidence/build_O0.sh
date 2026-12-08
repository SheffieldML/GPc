#!/bin/sh
# CIP-005B evidence: build an unoptimised, uninlined benchGPc so callgrind sees
# every CMatrix::getVal/setVal/addVal call with its caller.
# usage: cip/cip005B/evidence/build_O0.sh [OUTDIR]   (run from the repo root)
# BLAS/LAPACK: LAPACKLIBS (default -lopenblas). Speed is irrelevant: only counts.
set -e
OUT=${1:-/tmp/cip005B}
mkdir -p "$OUT/obj"
FL="-std=c++17 -O0 -g -DNDEBUG -DGPC_CHECKS=0 -I. -D_LINUX"
SRCS="bench/benchGPc CDeepGp CAdam CStochasticOptimisable CMltools CGp CSvgp CInducing \
CCholAdjoint CLQAdjoint CMatrix CNoise CEpInference CLaplaceInference ndlutil ndlstrutil \
CTransform COptimisable CKern CSde CDist CClctrl ndlassert"
for s in $SRCS; do g++ -c "$s.cpp" -o "$OUT/obj/$(basename "$s").o" $FL; done
if command -v gfortran >/dev/null 2>&1; then
  gfortran -c ndlfortran.f -o "$OUT/obj/ndlfortran.o" -O2 -fPIC
  EXTRA="-lgfortran"
else
  echo "build_O0.sh: no gfortran; using the measurement-only fortran_shim.cpp" >&2
  g++ -c cip/cip005B/evidence/fortran_shim.cpp -o "$OUT/obj/ndlfortran.o" -O2
  EXTRA=""
fi
g++ -o "$OUT/benchGPc_O0" "$OUT"/obj/*.o ${LAPACKLIBS:--lopenblas} $EXTRA
echo "$OUT/benchGPc_O0"
