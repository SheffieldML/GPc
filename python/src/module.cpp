#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "CMatrix.h"
#include "matrix_numpy.h"
#include "ndlexceptions.h"
#include "wrap_deepgp.h"
#include "wrap_gp.h"
#include "wrap_gplvm.h"
#include "wrap_interchange.h"
#include "wrap_ivm.h"
#include "wrap_svm.h"
#include "wrap_likelihood.h"
#include "wrap_svgp.h"
#include "wrap_transcription.h"

namespace py = pybind11;

namespace {

void registerExceptions(py::module_& m)
{
  // Deliberately leaked: a function-local static would be destroyed after
  // interpreter finalisation and call dec_ref without the GIL (abort on exit).
  static py::exception<ndlexceptions::Error>& exc =
      *new py::exception<ndlexceptions::Error>(m, "GpcError");
  py::register_exception_translator([](std::exception_ptr p) {
    try
    {
      if(p)
        std::rethrow_exception(p);
    }
    catch(const ndlexceptions::Error& e)
    {
      const std::string msg = e.getMessage().empty() ? e.what() : e.getMessage();
      PyErr_SetString(exc.ptr(), msg.c_str());
    }
  });
}

// CIP-0041 B5 / CIP-0055: resolve OpenBLAS thread control at run time so builds
// against a BLAS without those symbols (Accelerate, reference BLAS) still load.
// Windows has no dlsym(RTLD_DEFAULT); search already-loaded OpenBLAS DLLs.
void* lookupOpenBlasSymbol(const char* name)
{
#ifdef _WIN32
  static const char* const kModules[] = {
      "libopenblas.dll",
      "openblas.dll",
      "libopenblas",
      nullptr,
  };
  for(const char* const* mod = kModules; *mod != nullptr; ++mod)
  {
    HMODULE h = GetModuleHandleA(*mod);
    if(h == nullptr)
      continue;
    if(FARPROC p = GetProcAddress(h, name))
      return reinterpret_cast<void*>(p);
  }
  return nullptr;
#else
  return dlsym(RTLD_DEFAULT, name);
#endif
}

}  // namespace

PYBIND11_MODULE(_gpc, m)
{
  m.doc() =
      "GPc Python extension (_gpc): NumPy ↔ CMatrix and CGp model bindings "
      "(CIP-001D / CIP-002F). Prefer import gpc for the public façade.";

  registerExceptions(m);

  py::class_<CMatrix>(m, "Matrix", "Column-major dense matrix wrapping GPc CMatrix.")
      .def(py::init<>(), "Empty matrix.")
      .def(py::init<unsigned int, unsigned int>(),
           py::arg("rows"),
           py::arg("cols"),
           "Allocate rows×cols (uninitialized storage per CMatrix).")
      .def_static("from_numpy", &matrixFromNumpy, py::arg("array"),
                  "Copy a NumPy array (C-order) into a column-major CMatrix.")
      .def("to_numpy", &matrixToNumpy,
           "Copy to a new NumPy array in C-order (row-major).")
      .def_property_readonly("rows", &CMatrix::getRows, "Number of rows.")
      .def_property_readonly("cols", &CMatrix::getCols, "Number of columns.")
      .def("get",
           [](const CMatrix& self, unsigned int i, unsigned int j) {
             return self.getVal(i, j);
           },
           py::arg("i"),
           py::arg("j"),
           "Return entry (i, j).")
      .def("set",
           [](CMatrix& self, unsigned int i, unsigned int j, double val) {
             self.setVal(val, i, j);
           },
           py::arg("i"),
           py::arg("j"),
           py::arg("val"),
           "Set entry (i, j) to val.");

  m.def("matrix_from_numpy",
        &matrixFromNumpy,
        py::arg("array"),
        "Copy NumPy array into a CMatrix.");
  m.def("matrix_to_numpy",
        &matrixToNumpy,
        py::arg("matrix"),
        "Copy CMatrix to a NumPy array.");

  m.def("set_num_threads",
        [](int n) {
          if(n < 1)
            throw ndlexceptions::Error("set_num_threads: n must be >= 1");
          typedef void (*set_fn)(int);
          set_fn f = reinterpret_cast<set_fn>(
              lookupOpenBlasSymbol("openblas_set_num_threads"));
          if(f == nullptr)
            return false;
          f(n);
          return true;
        },
        py::arg("n"),
        "Set the BLAS thread count; returns False (and does nothing) when the linked BLAS "
        "has no thread control.");
  m.def("get_num_threads",
        []() {
          typedef int (*get_fn)(void);
          get_fn f = reinterpret_cast<get_fn>(
              lookupOpenBlasSymbol("openblas_get_num_threads"));
          const int n = (f == nullptr) ? 1 : f();
          return n < 1 ? 1 : n;  // OpenBLAS can report 0 before its pool starts
        },
        "BLAS thread count, or 1 when the linked BLAS has no thread control.");

  bind_gp(m);
  bind_gplvm(m);
  bind_deepgp(m);
  bind_svgp(m);
  bind_ivm(m);
  bind_svm(m);
  bind_likelihood(m);
  bind_interchange(m);
  bind_transcription(m);
}
