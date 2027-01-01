#include "CMatrix.h"
using namespace std;

unsigned int CMatrix::totalAlloc = 0;

void CMatrix::copyRowRow(unsigned int i, const CMatrix& X, unsigned int k)
{
  DIMENSIONMATCH(X.ncols==ncols);
  BOUNDCHECK(i<nrows);
  BOUNDCHECK(k<X.nrows);
  dcopy_(ncols, X.vals+k, X.nrows, vals+i, nrows);
}
void CMatrix::copyColCol(unsigned int j, const CMatrix& X, unsigned int k)
{
  DIMENSIONMATCH(X.nrows==nrows);
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(k<X.ncols);
  dcopy_(nrows, X.vals+k*X.nrows, 1, vals+j*X.nrows, 1);
}

// CIP-005B Phase 1: triangle / column primitives.
void CMatrix::copyUpperToLower(const CMatrix& U)
{
  DIMENSIONMATCH(U.isSquare());
  const unsigned int n = U.nrows;
  resize(n, n);
  zeros();
  for(unsigned int i = 0; i < n; i++)
  {
    for(unsigned int j = 0; j <= i; j++)
      vals[i + j * nrows] = U.vals[j + i * U.nrows]; // L = U^T
  }
  setTriangular(true);
}

void CMatrix::copyLowerTriangle(const CMatrix& A)
{
  DIMENSIONMATCH(A.nrows <= A.ncols || A.isSquare());
  const unsigned int n = A.nrows;
  resize(n, n);
  zeros();
  for(unsigned int j = 0; j < n; j++)
    for(unsigned int i = j; i < n; i++)
      vals[i + j * nrows] = A.vals[i + j * A.nrows];
  setTriangular(true);
}

void CMatrix::transposeLowerToUpper(const CMatrix& L)
{
  DIMENSIONMATCH(L.isSquare());
  const unsigned int n = L.nrows;
  resize(n, n);
  zeros();
  for(unsigned int i = 0; i < n; i++)
    for(unsigned int j = 0; j <= i; j++)
      vals[j + i * nrows] = L.vals[i + j * L.nrows];
  setTriangular(true);
}

void CMatrix::symmetriseFromLower(const CMatrix& tril)
{
  DIMENSIONMATCH(tril.isSquare());
  const unsigned int n = tril.nrows;
  resize(n, n);
  for(unsigned int i = 0; i < n; i++)
  {
    vals[i + i * nrows] = tril.vals[i + i * tril.nrows];
    for(unsigned int j = 0; j < i; j++)
    {
      const double v = tril.vals[i + j * tril.nrows];
      vals[i + j * nrows] = v;
      vals[j + i * nrows] = v;
    }
  }
  setSymmetric(true);
}

void CMatrix::phiTrilHalfDiagFrom(const CMatrix& A)
{
  DIMENSIONMATCH(A.isSquare());
  const unsigned int n = A.nrows;
  resize(n, n);
  zeros();
  for(unsigned int i = 0; i < n; i++)
  {
    vals[i + i * nrows] = 0.5 * A.vals[i + i * A.nrows];
    for(unsigned int j = 0; j < i; j++)
      vals[i + j * nrows] = A.vals[i + j * A.nrows];
  }
  setTriangular(true);
}

void CMatrix::halveStrictLower()
{
  DIMENSIONMATCH(isSquare());
  for(unsigned int i = 0; i < nrows; i++)
    for(unsigned int j = 0; j < i; j++)
    {
      vals[i + j * nrows] *= 0.5;
      vals[j + i * nrows] *= 0.5;
    }
}

void CMatrix::columnNormsSquared(CMatrix& out) const
{
  out.resize(ncols, 1);
  for(unsigned int j = 0; j < ncols; j++)
    out.vals[j] = ddot_(nrows, vals + j * nrows, 1, vals + j * nrows, 1);
}

void CMatrix::packLowerTri(CMatrix& out, unsigned int offset) const
{
  DIMENSIONMATCH(isSquare());
  const unsigned int n = nrows;
  const unsigned int nPacked = n * (n + 1) / 2;
  DIMENSIONMATCH(out.getRows() == 1);
  DIMENSIONMATCH(offset + nPacked <= out.getCols());
  unsigned int k = offset;
  for(unsigned int c = 0; c < n; c++)
    for(unsigned int r = c; r < n; r++)
      out.vals[k++] = vals[r + c * nrows];
}

void CMatrix::unpackLowerTri(const CMatrix& packed, unsigned int offset)
{
  DIMENSIONMATCH(isSquare());
  const unsigned int n = nrows;
  const unsigned int nPacked = n * (n + 1) / 2;
  DIMENSIONMATCH(packed.getRows() == 1);
  DIMENSIONMATCH(offset + nPacked <= packed.getCols());
  zeros();
  unsigned int k = offset;
  for(unsigned int c = 0; c < n; c++)
    for(unsigned int r = c; r < n; r++)
      vals[r + c * nrows] = packed.vals[k++];
  setTriangular(true);
}

void CMatrix::copyColToRowSegment(CMatrix& out, unsigned int j, unsigned int offset) const
{
  BOUNDCHECK(j < ncols);
  DIMENSIONMATCH(out.getRows() == 1);
  DIMENSIONMATCH(offset + nrows <= out.getCols());
  dcopy_(nrows, vals + j * nrows, 1, out.vals + offset, 1);
}

void CMatrix::copyRowSegmentToCol(const CMatrix& in, unsigned int offset, unsigned int j)
{
  BOUNDCHECK(j < ncols);
  DIMENSIONMATCH(in.getRows() == 1);
  DIMENSIONMATCH(offset + nrows <= in.getCols());
  dcopy_(nrows, in.vals + offset, 1, vals + j * nrows, 1);
}

void CMatrix::columnDotPairs(const CMatrix& B, CMatrix& out) const
{
  DIMENSIONMATCH(B.nrows == nrows && B.ncols == ncols);
  out.resize(ncols, 1);
  for(unsigned int j = 0; j < ncols; j++)
    out.vals[j] = ddot_(nrows, vals + j * nrows, 1, B.vals + j * B.nrows, 1);
}

void CMatrix::scaleColsFrom(const CMatrix& s)
{
  DIMENSIONMATCH((s.nrows == ncols && s.ncols == 1) || (s.nrows == 1 && s.ncols == ncols));
  for(unsigned int j = 0; j < ncols; j++)
    dscal_(nrows, s.vals[j], vals + j * nrows, 1);
}

void CMatrix::scaleRowsFrom(const CMatrix& s)
{
  DIMENSIONMATCH(s.nrows == nrows && s.ncols == 1);
  for(unsigned int i = 0; i < nrows; i++)
    dscal_(ncols, s.vals[i], vals + i, nrows);
}

void CMatrix::gatherRowsFrom(const CMatrix& X, const std::vector<unsigned int>& idx)
{
  resize((unsigned int)idx.size(), X.ncols);
  for(unsigned int i = 0; i < idx.size(); i++)
    copyRowRow(i, X, idx[i]);
}

void CMatrix::gatherColsFrom(const CMatrix& src, const std::vector<unsigned int>& idx)
{
  resize(src.nrows, (unsigned int)idx.size());
  for(unsigned int j = 0; j < idx.size(); j++)
    copyColCol(j, src, idx[j]);
}

void CMatrix::gatherCol0From(const CMatrix& src, const std::vector<unsigned int>& idx)
{
  DIMENSIONMATCH(src.ncols == 1);
  resize((unsigned int)idx.size(), 1);
  for(unsigned int i = 0; i < idx.size(); i++)
  {
    BOUNDCHECK(idx[i] < src.nrows);
    vals[i] = src.vals[idx[i]];
  }
}

void CMatrix::gatherColFromRows(const CMatrix& src, unsigned int srcCol,
                                const std::vector<unsigned int>& idx)
{
  BOUNDCHECK(srcCol < src.ncols);
  resize((unsigned int)idx.size(), 1);
  for(unsigned int i = 0; i < idx.size(); i++)
  {
    BOUNDCHECK(idx[i] < src.nrows);
    vals[i] = src.vals[idx[i] + srcCol * src.nrows];
  }
}

void CMatrix::copyStridedFromCol0(const CMatrix& src, unsigned int nRows, unsigned int nCols,
                                  unsigned int base, unsigned int rowStride, unsigned int colStride)
{
  DIMENSIONMATCH(src.ncols == 1);
  resize(nRows, nCols);
  for(unsigned int j = 0; j < nCols; j++)
    for(unsigned int i = 0; i < nRows; i++)
    {
      const unsigned int srcIdx = base + i * rowStride + j * colStride;
      BOUNDCHECK(srcIdx < src.nrows);
      vals[i + nRows * j] = src.vals[srcIdx];
    }
}

void CMatrix::scaleStrictLower(double alpha)
{
  MATRIXPROPERTIES(isSquare());
  for(unsigned int i = 0; i < nrows; i++)
    for(unsigned int j = 0; j < i; j++)
      vals[i + j * nrows] *= alpha;
}

void CMatrix::clampLatentDiag(const CMatrix& kxx)
{
  DIMENSIONMATCH(ncols == 1);
  DIMENSIONMATCH(kxx.nrows == nrows && kxx.ncols == 1);
  for(unsigned int i = 0; i < nrows; i++)
  {
    if(vals[i] < 0.0)
    {
      const double scale = (kxx.vals[i] > 0.0) ? kxx.vals[i] : 1.0;
      SANITYCHECK(vals[i] >= -1e-10 * scale);
      vals[i] = 0.0;
    }
  }
}

void CMatrix::copyRowSegmentFrom(const CMatrix& src, unsigned int destOffset)
{
  DIMENSIONMATCH(nrows == 1 && src.nrows == 1);
  DIMENSIONMATCH(destOffset + src.ncols <= ncols);
  dcopy_(src.ncols, src.vals, 1, vals + destOffset, 1);
}

void CMatrix::axpyRowSegment(const CMatrix& src, unsigned int destOffset, double alpha)
{
  DIMENSIONMATCH(nrows == 1 && src.nrows == 1);
  DIMENSIONMATCH(destOffset + src.ncols <= ncols);
  daxpy_(src.ncols, alpha, src.vals, 1, vals + destOffset, 1);
}

void CMatrix::rowNormsSquared(CMatrix& out) const
{
  out.resize(nrows, 1);
  for(unsigned int i = 0; i < nrows; i++)
    out.vals[i] = ddot_(ncols, vals + i, nrows, vals + i, nrows);
}

void CMatrix::addOuterSum(const CMatrix& a, const CMatrix& b)
{
  DIMENSIONMATCH(a.nrows == nrows && a.ncols == 1);
  DIMENSIONMATCH(b.nrows == ncols && b.ncols == 1);
  for(unsigned int j = 0; j < ncols; j++)
  {
    const double bj = b.vals[j];
    for(unsigned int i = 0; i < nrows; i++)
      vals[i + j * nrows] += a.vals[i] + bj;
  }
}

void CMatrix::dotRowRange(double* out, unsigned int i, unsigned int start, unsigned int end,
                          double alpha) const
{
  BOUNDCHECK(i < nrows);
  BOUNDCHECK(start <= end && end <= nrows);
  if(start == end)
    return;
  dgemv_("n", end - start, ncols, alpha, vals + start, nrows, vals + i, nrows, 0.0, out, 1);
}

void CMatrix::clampNonneg()
{
  for(unsigned int i = 0; i < nrows * ncols; i++)
    if(vals[i] < 0.0)
      vals[i] = 0.0;
}

void CMatrix::zeroDiag()
{
  MATRIXPROPERTIES(isSquare());
  for(unsigned int i = 0; i < nrows; i++)
    vals[i + i * nrows] = 0.0;
}

void CMatrix::setDiagFromCol(const CMatrix& d)
{
  MATRIXPROPERTIES(isSquare());
  DIMENSIONMATCH(d.nrows == nrows && d.ncols == 1);
  for(unsigned int i = 0; i < nrows; i++)
    vals[i + i * nrows] = d.vals[i];
}

void CMatrix::copyDiagToCol(CMatrix& out) const
{
  MATRIXPROPERTIES(isSquare());
  out.resize(nrows, 1);
  for(unsigned int i = 0; i < nrows; i++)
    out.vals[i] = vals[i + i * nrows];
}

void CMatrix::scaleDiagFromCol(const CMatrix& d)
{
  MATRIXPROPERTIES(isSquare());
  DIMENSIONMATCH(d.nrows == nrows && d.ncols == 1);
  for(unsigned int i = 0; i < nrows; i++)
    vals[i + i * nrows] *= d.vals[i];
}

void CMatrix::addScatteredCols(const CMatrix& src, const std::vector<unsigned int>& idx)
{
  DIMENSIONMATCH(src.nrows == nrows);
  DIMENSIONMATCH(src.ncols == (unsigned int)idx.size());
  for(unsigned int j = 0; j < src.ncols; j++)
  {
    BOUNDCHECK(idx[j] < ncols);
    daxpy_(nrows, 1.0, src.vals + j * src.nrows, 1, vals + idx[j] * nrows, 1);
  }
}

void CMatrix::addScatteredCol0(const CMatrix& src, const std::vector<unsigned int>& idx, double alpha)
{
  DIMENSIONMATCH(src.ncols == 1);
  DIMENSIONMATCH(src.nrows == (unsigned int)idx.size());
  for(unsigned int i = 0; i < src.nrows; i++)
  {
    BOUNDCHECK(idx[i] < nrows);
    vals[idx[i]] += alpha * src.vals[i];
  }
}

void CMatrix::copy(const CMatrix& x)
{
  // Level 1 Blas operation y <- x
  DIMENSIONMATCH(x.ncols == ncols);
  DIMENSIONMATCH(x.nrows == nrows);
  dcopy_(ncols*nrows, x.vals, 1, vals, 1);
  symmetric = x.symmetric;
  triangular = x.triangular;

}
void CMatrix::gemv(const CMatrix& A, const CMatrix& x, double alpha, double beta, const char* trans)
{
  // Level 2 Blas operation y <- alpha op(A)*x + beta*y
  DIMENSIONMATCH(ncols==1);
  DIMENSIONMATCH(((trans[0]=='n' || trans[0]=='N') && A.ncols==x.nrows && A.nrows == nrows)
	 ||
	 ((trans[0]=='t' || trans[0]=='T') && A.nrows==x.nrows && A.ncols == nrows));
  dgemv_(trans, A.nrows, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals, 1, beta, vals, 1);
}
void CMatrix::gemvLeadingRows(const CMatrix& A, unsigned int rows, const CMatrix& x, double alpha, double beta)
{
  DIMENSIONMATCH(ncols==1 && x.ncols==1);
  DIMENSIONMATCH(A.ncols==nrows && A.nrows==x.nrows);
  BOUNDCHECK(rows<=A.nrows);
  if(rows==0)
  {
    // dgemv would return without applying beta.
    scale(beta);
    return;
  }
  dgemv_("t", rows, A.ncols, alpha, A.vals, A.nrows, x.vals, 1, beta, vals, 1);
}
void CMatrix::gemvRowRow(unsigned int i, const CMatrix& A, const CMatrix& x, unsigned int k, double alpha, double beta, const char* trans)
{
  // Level 2 Blas operation y(i, :)' <- alpha op(A)*x(k, :)' + beta*y(i, :)';
  BOUNDCHECK(i<nrows);
  BOUNDCHECK(k<x.nrows);
  DIMENSIONMATCH(((trans[0]=='n' || trans[0]=='N') && A.ncols==x.ncols && A.nrows == ncols)
	 ||
	 ((trans[0]=='t' || trans[0]=='T') && A.nrows==x.ncols && A.ncols == ncols));
  dgemv_(trans, A.nrows, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+k, x.nrows, beta, vals+i, nrows);
}
void CMatrix::gemvRowCol(unsigned int i, const CMatrix& A, const CMatrix& x, unsigned int j, double alpha, double beta, const char* trans)
{
  // Level 2 Blas operation y(i, :)' <- alpha op(A)*x(:, j) + beta*y(i, :)';
  BOUNDCHECK(i<nrows);
  BOUNDCHECK(j<x.ncols);
  DIMENSIONMATCH(((trans[0]=='n' || trans[0]=='N') && A.ncols==x.nrows && A.nrows == ncols)
	 ||
	 ((trans[0]=='t' || trans[0]=='T') && A.nrows==x.nrows && A.ncols == ncols));
  dgemv_(trans, A.nrows, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+j*x.nrows, 1, beta, vals+i, nrows);
}
void CMatrix::gemvColCol(unsigned int j, const CMatrix& A, const CMatrix& x, unsigned int k, double alpha, double beta, const char* trans)
{
  // Level 2 Blas operation y(:, j) <- alpha op(A)*x(:, k) + beta*y(:, j);
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(k<x.ncols);
  DIMENSIONMATCH(((trans[0]=='n' || trans[0]=='N') && A.ncols==x.nrows && A.nrows == nrows)
	 ||
	 ((trans[0]=='t' || trans[0]=='T') && A.nrows==x.nrows && A.ncols == nrows));
  dgemv_(trans, A.nrows, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+k*x.nrows, 1, beta, vals+j*nrows, 1);
}
void CMatrix::gemvColRow(unsigned int j, const CMatrix& A, const CMatrix& x, unsigned  int i, double alpha, double beta, const char* trans)
{
  // Level 2 Blas operation y(:, j) <- alpha op(A)*x(i, :)' + beta*y(:, j);
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(i<x.nrows);
  DIMENSIONMATCH(((trans[0]=='n' || trans[0]=='N') && A.ncols==x.ncols && A.nrows == nrows)
	 ||
	 ((trans[0]=='t' || trans[0]=='T') && A.nrows==x.ncols && A.ncols == nrows));
  dgemv_(trans, A.nrows, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+i, x.nrows, beta, vals+j*nrows, 1);
}  
// "l" is A*B and "r" is B*A;
void CMatrix::symm(const CMatrix& A, const CMatrix& B, double alpha, double beta, const char* type, const char* side)
{
  MATRIXPROPERTIES(A.isSymmetric());
  CHARARGUMENTS(side[0]=='L' || side[0]=='l' || side[0]=='R' || side[0]=='r');
  CHARARGUMENTS(type[0]=='L' || type[0]=='l' || type[0]=='U' || type[0]=='u');
  switch(side[0])
    {
    case 'L':
    case 'l':
      DIMENSIONMATCH(A.nrows==nrows);
      DIMENSIONMATCH(B.nrows==nrows);
      DIMENSIONMATCH(B.ncols==ncols);
      break;
    case 'R':
    case 'r':
      DIMENSIONMATCH(A.ncols==ncols);
      DIMENSIONMATCH(B.ncols==A.nrows);
      DIMENSIONMATCH(B.nrows==nrows);
      break;
    default:
      throw ndlexceptions::MatrixError("No such value for side.");
    }
  dsymm_(side, type, nrows, ncols, alpha, A.vals, A.nrows, B.vals, B.nrows, beta, vals, nrows);
}
int CMatrix::sysv(const CMatrix& A, const char* uplo, int lwork)
{
  MATRIXPROPERTIES(A.isSymmetric());
  CHARARGUMENTS(uplo[0]=='L' || uplo[0]=='l' || uplo[0]=='U' || uplo[0]=='u');
  DIMENSIONMATCH(nrows==A.nrows);
  // Default/header lwork=0 must allocate a real workspace (LAPACK query uses -1).
  if(lwork <= 0)
    lwork = 3*(int)nrows;
  int info;
  std::vector<int> ipivv(nrows);
  int *ipiv = &ipivv[0];
  // dsysv overwrites A; copy so const callers and reuse stay valid.
  CMatrix Afac(A);
  Afac.setSymmetric(true);
  CMatrix work(1, lwork);

  dsysv_(uplo, nrows, ncols, Afac.vals, Afac.nrows, ipiv, vals, nrows, work.vals, lwork, info);
  if(info>0) throw ndlexceptions::MatrixSingular();
  if(info<0) throw ndlexceptions::Error("Incorrect argument in SYSV.");
  return (int)work.getVal(0); // optimal value for lwork
}

void CMatrix::symv(const CMatrix& A, const CMatrix& x, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A,  y <- alpha A*x + beta*y
  MATRIXPROPERTIES(A.isSymmetric());
  DIMENSIONMATCH(ncols==1);
  DIMENSIONMATCH(x.ncols==1);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  DIMENSIONMATCH(nrows==A.nrows);
  DIMENSIONMATCH(nrows==x.nrows);

  
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals, 1, beta, vals, 1);
}
void CMatrix::symvRowRow(unsigned int i, const CMatrix& A, const CMatrix& x, unsigned int k, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A,  y(i, :)' <- alpha A*x(k, :)' + beta*y(i, :)';
  MATRIXPROPERTIES(A.isSymmetric());
  BOUNDCHECK(i<nrows);
  BOUNDCHECK(k<x.nrows);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  DIMENSIONMATCH(ncols==A.nrows);
  DIMENSIONMATCH(ncols==x.ncols);
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+k, x.nrows, beta, vals+i, nrows);
}
void CMatrix::symvRowCol(unsigned int i, const CMatrix& A, const CMatrix& x, unsigned int j, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A,  y(i, :)' <- alpha A*x(:, j) + beta*y(i, :)';
  MATRIXPROPERTIES(A.isSymmetric());
  BOUNDCHECK(i<nrows);
  BOUNDCHECK(j<x.ncols);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  DIMENSIONMATCH(ncols==A.nrows);
  DIMENSIONMATCH(ncols==x.nrows);
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+j*x.nrows, 1, beta, vals+i, nrows);
}
void CMatrix::symvColCol(unsigned int j, const CMatrix& A, const CMatrix& x, unsigned int k, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A,  y(:, j) <- alpha A*x(:, k) + beta*y(:, j);
  DIMENSIONMATCH(A.isSymmetric());
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(k<x.ncols);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  DIMENSIONMATCH(nrows==A.nrows);
  DIMENSIONMATCH(A.ncols==A.nrows);
  DIMENSIONMATCH(nrows==x.nrows);
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+k*x.nrows, 1, beta, vals+j*nrows, 1);
}
void CMatrix::symvColColOff(unsigned int j, int yr1, const CMatrix& A, const CMatrix& x, unsigned int k, int xr1, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A of NxN,  y(yr1:yr1+N, j) <- alpha A*x(xr1:xr1+N, k) + beta*y(yr1:yr1+N, j);
  // This version allows offsets into the x and y vectors.
  MATRIXPROPERTIES(A.isSymmetric());
  DIMENSIONMATCH(A.ncols==A.nrows);
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(k<x.ncols);
  BOUNDCHECK(yr1+A.nrows<=nrows);
  BOUNDCHECK(xr1+A.nrows<=x.nrows);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
    x.vals+k*x.nrows+xr1, 1, beta, vals+j*nrows+yr1, 1);
}
void CMatrix::symvColRow(unsigned int j, const CMatrix& A, const CMatrix& x, unsigned int i, double alpha, double beta, const char* upperLower)
{
  // Level 2 Blas operation, symmetric A,  y(:, j) <- alpha A*x(i, :)' + beta*y(:, j);
  MATRIXPROPERTIES(A.isSymmetric());
  BOUNDCHECK(j<ncols);
  BOUNDCHECK(i<x.nrows);
  CHARARGUMENTS(upperLower[0]=='u' || upperLower[0]=='U' || upperLower[0]=='l' || upperLower[0]=='L');
  DIMENSIONMATCH(nrows==A.nrows);
  DIMENSIONMATCH(nrows==x.ncols);
  dsymv_(upperLower, A.ncols, alpha, A.vals, A.nrows, 
	 x.vals+i, x.nrows, beta, vals+j*nrows, 1);
}  
  
void CMatrix::gemm(const CMatrix& A, const CMatrix& B, double alpha, double beta, const char* transa, const char* transb)
{
  // Level 3 Blas operation C <- alpha op(A)*op(B) + beta*C
  setSymmetric(false);
  unsigned int m = 0;
  unsigned int n = 0;
  unsigned int k = 0;
  switch(transa[0])
    {
    case 'n':
    case 'N':
      m = A.nrows;
      k = A.ncols;
      break;
    case 't':
    case 'T':
      m=A.ncols;
      k=A.nrows;
      break;
    default:
      CHARARGUMENTS(0);
    }
  switch(transb[0])
    {
    case 'n':
    case 'N':
      n = B.ncols;
      DIMENSIONMATCH(k==B.nrows);
      break;
    case 't':
    case 'T':
      n = B.nrows;
      DIMENSIONMATCH(k==B.ncols);
      break;
    default:
      CHARARGUMENTS(0);
    }	
  DIMENSIONMATCH(n==ncols);
  DIMENSIONMATCH(m==nrows);
  dgemm_(transa, transb, m, n, k, alpha, A.vals, A.nrows, 
	 B.vals, B.nrows, beta, vals, nrows);
  
}
void CMatrix::trmm(const CMatrix& A, double alpha, const char* side, const char* type, const char* trans, const char* diag)
{
  CHARARGUMENTS(side[0]=='L' || side[0]=='l' || side[0]=='R' || side[0]=='r');
  CHARARGUMENTS(type[0]=='L' || type[0]=='l' || type[0]=='U' || type[0]=='u');
  CHARARGUMENTS(trans[0]=='N' || trans[0]=='n' || trans[0]=='T' || trans[0]=='t');
  CHARARGUMENTS(diag[0]=='N' || diag[0]=='n' || diag[0]=='U' || diag[0]=='u');
  
  MATRIXPROPERTIES(A.isTriangular());
  switch(side[0])
    {
    case 'L':
    case 'l':
      DIMENSIONMATCH(A.nrows==nrows);
      break;
    case 'R':
    case 'r':
      DIMENSIONMATCH(A.nrows==ncols);
      break;
    default:
      throw ndlexceptions::MatrixError("No such value for side.");
    }
  
  dtrmm_(side, type, trans, diag, nrows, ncols, alpha, A.vals, A.nrows, vals, nrows);
}
void CMatrix::trsm(const CMatrix& A, double alpha, const char* side, const char* type, const char* trans, const char* diag)
{
  CHARARGUMENTS(side[0]=='L' || side[0]=='l' || side[0]=='R' || side[0]=='r');
  CHARARGUMENTS(type[0]=='L' || type[0]=='l' || type[0]=='U' || type[0]=='u');
  CHARARGUMENTS(trans[0]=='N' || trans[0]=='n' || trans[0]=='T' || trans[0]=='t');
  CHARARGUMENTS(diag[0]=='N' || diag[0]=='n' || diag[0]=='U' || diag[0]=='u');
  
  MATRIXPROPERTIES(A.isTriangular());
  switch(side[0])
    {
    case 'L':
    case 'l':
      DIMENSIONMATCH(A.nrows==nrows);
      break;
    case 'R':
    case 'r':
      DIMENSIONMATCH(A.nrows==ncols);
      break;
    default:
      throw ndlexceptions::MatrixError("No such value for side.");
    }
  
  dtrsm_(side, type, trans, diag, nrows, ncols, alpha, A.vals, A.nrows, vals, nrows);
}

void CMatrix::syrk(const CMatrix& A, double alpha, double beta, const char* type, const char* trans)
{
  //  C:=alpha*op(A)*op(A)' + beta*C.
  MATRIXPROPERTIES(isSymmetric() || beta==0.0);  
  unsigned int n = 0;
  unsigned int k = 0;
  switch(trans[0])
  {
  case 'n':
  case 'N':
    n = ncols;
    k = A.ncols;
    DIMENSIONMATCH(n==A.nrows);
    break;
  case 't':
  case 'T':
    n = nrows;
    k = A.nrows;
    DIMENSIONMATCH(n==A.ncols);
    break;
  default:
    CHARARGUMENTS(0);
  }
  dsyrk_(type, trans, n, k, alpha, A.vals, A.nrows, beta, vals, nrows);
  copySymmetric(type);
}
void CMatrix::sumRow(const CMatrix& A, double alpha, double beta)
{
  DIMENSIONMATCH(rowsMatch(A) && ncols==1 || ncols==A.nrows && nrows==1);
  for(unsigned int i=0; i<A.getRows(); i++)
  {
    double s = 0.0;
    for(unsigned int j=0; j<A.getCols(); j++)
    {
      s += A.getVal(i, j);
    }
    setVal(beta*getVal(i)+alpha*s, i);
  }
} 
void CMatrix::sumCol(const CMatrix& A, double alpha, double beta)
{
  DIMENSIONMATCH(colsMatch(A) && nrows==1 || nrows==A.ncols && ncols==1);
  for(unsigned int j=0; j<A.getCols(); j++)
  {
    double s = 0.0;
    for(unsigned int i=0; i<A.getRows(); i++)
    {
      s += A.getVal(i, j);
    }
    setVal(beta*getVal(j)+alpha*s, j);
  }
}

void CMatrix::copySymmetric(const char* type)
{
  switch(type[0]) 
    {
    case 'U':
    case 'u':
      for(unsigned int i=0; i<nrows; i++)
	for(unsigned int j=0; j<i; j++)
	  vals[i + nrows*j] = vals[j + ncols*i];
      break;
    case 'L':
    case 'l':
      for(unsigned int j=0; j<ncols; j++)
	for(unsigned int i=0; i<j; i++)
	  vals[i + nrows*j] = vals[j + ncols*i];
      break;
    default:
      CHARARGUMENTS(0);
    }
}

void CMatrix::potrf(const char* type)
{
  MATRIXPROPERTIES(isSymmetric());
  int info;
  dpotrf_(type, nrows, vals, ncols, info);
  setSymmetric(false);
  setTriangular(true);
  if(info!=0) throw ndlexceptions::MatrixNonPosDef();
}
void CMatrix::chol(const char* type)
{
  // type is either U or L for upper or lower triangular.
  MATRIXPROPERTIES(isSymmetric()); // matrix should be symmetric.
  potrf(type);
  switch((int)type[0]) {
  case 'L':
      for(unsigned int j=0; j<ncols; j++)
	for(unsigned int i=0; i<j; i++)
	  vals[i + nrows*j] = 0.0;
    break;
  case 'U':
      for(unsigned int i=0; i<nrows; i++)
	for(unsigned int j=0; j<i; j++)
	  vals[i + nrows*j] = 0.0;
    break;
  }
  setTriangular(true);    
}
void CMatrix::chol()
{
  MATRIXPROPERTIES(isSymmetric()); // matrix should be symmetric.
  chol("U");
}
double logDet(const CMatrix& U)
{
  MATRIXPROPERTIES(U.isTriangular()); // should be chol decomp
  double logDet = 0.0;
  for(unsigned int i=0; i<U.getRows(); i++)
    logDet+=std::log(U.getVal(i, i));
  logDet *= 2;
  return logDet;
}

void CMatrix::potri(const char* type)
{
  MATRIXPROPERTIES(isSquare());
  int info;
  dpotri_(type, nrows, vals, ncols, info);
  if(info!=0) throw ndlexceptions::MatrixNonPosDef();
}
void CMatrix::pdinv(const CMatrix& U)
{
  MATRIXPROPERTIES(U.isTriangular()); // U should be cholesky decomposition.
  MATRIXPROPERTIES(isSymmetric()); // matrix should be symmetric.
  deepCopy(U);
  potri("U");
  // make matrix symmetric.
  for(unsigned int i=0; i<nrows; i++)
    for(unsigned int j=0; j<i; j++)
      vals[i + nrows*j] = vals[j + ncols*i];
  setSymmetric(true);
}
void CMatrix::pdinv()
{
  MATRIXPROPERTIES(isSymmetric()); // matrix should be symmetric.
  potrf("U");
  potri("U");
  for(unsigned int i=0; i<nrows; i++)
    for(unsigned int j=0; j<i; j++)
      vals[i + nrows*j] = vals[j + ncols*i];
  setSymmetric(true);
}
int CMatrix::syev(CMatrix& eigVals, const char* jobz, const char* uplo, int lwork)
{
  CHARARGUMENTS(jobz[0]=='v' || jobz[0]=='V' || jobz[0]=='n' || jobz[0]=='N');
  CHARARGUMENTS(uplo[0]=='l' || uplo[0]=='L' || uplo[0]=='u' || uplo[0]=='U');
  MATRIXPROPERTIES(isSymmetric());
  DIMENSIONMATCH(eigVals.getNumElements()==nrows);
  if(lwork<3*ncols-1)
    lwork = 3*ncols-1;
  CMatrix work(1, lwork);
  int info=0;
#ifndef _NOSYSEV
  dsyev_(jobz, uplo, ncols,  vals,  nrows, eigVals.vals, work.vals, lwork, info);
  if(jobz[0]=='V' || jobz[0]=='v')
    setSymmetric(false);
  if(info>0)
    throw ndlexceptions::MatrixError("Eigendecomposition failed to converge.");
  else if(info<0)
  {
      string msg = "Argument: ";
      msg+=-info;
      msg+=" error in eigendecomposition.";
      throw ndlexceptions::Error(msg);
  }
#else // _NOSYSEV is defined
  throw ndlexceptions::Error("Not able to access lapack DSYEV routine on this machine.");
#endif
  return (int)work.getVal(0);
}

void CMatrix::lu()
{
  // TODO this isn't really properly implemented yet ... need to return ipiv somehow.
  MATRIXPROPERTIES(isSquare());
  int info;
  std::vector<int> ipiv(nrows);
  // TODO should really check for errors here.
  dgetrf_(nrows, ncols, vals, ncols, &ipiv[0], info);
  if(info!=0) throw ndlexceptions::MatrixConditionError();
}

void CMatrix::inv()
{
  MATRIXPROPERTIES(isSquare());
  // create output matrix by lu decomposition of input
    
  int length = nrows;
  std::vector<int> ipiv(length);
  int info = 0;
    
  dgetrf_(nrows, ncols, 
	  vals, ncols, &ipiv[0], info);
  if(info!=0) throw ndlexceptions::MatrixConditionError();
  int order = nrows;
  int lwork = order*16;
  std::vector<double> work(lwork);
  info = 0;
  dgetri_(order, vals, ncols, 
	  &ipiv[0], &work[0], lwork, info);
  // check for successful inverse
  if(info!=0) throw ndlexceptions::MatrixConditionError();
}
void CMatrix::rand(double a, double b) {
  double val;
  double span = b-a;
  for(unsigned int i=0; i<nrows*ncols; i++) {
    val = ndlutil::rand();
    vals[i]=val*span + a;
  }
}
void CMatrix::rand() {
  for(unsigned int i=0; i<nrows*ncols; i++) {
    vals[i] = ndlutil::rand();
  }
}
void CMatrix::randn(double var, double mean)
{
  double sd = sqrt(var);
  double val;
  for(unsigned int i=0; i<nrows*ncols; i++)
    {
      val = ndlutil::randn();
      vals[i]=val*sd+mean;
    }
}
double CMatrix::sum() const
{
  // matrix should be square
  double sum = 0.0;
  for(unsigned int i=0; i<nrows*ncols; i++)
    sum += vals[i];
  return sum; 
}
double CMatrix::trace() const
{
  // matrix should be square
  MATRIXPROPERTIES(isSquare());
  double tr = 0;
  for(unsigned int i=0; i<nrows; i++)
    tr += vals[i*nrows + i];
  return tr;
}
bool CMatrix::equals(const CMatrix& A, double tol) const
{
  if(nrows != A.nrows)
    return false;
  if(ncols != A.ncols)
    return false;
  if(maxAbsDiff(A)>tol)
    return false;
  return true;
}
double CMatrix::maxAbsDiff(const CMatrix& X) const
{
  DIMENSIONMATCH(dimensionsMatch(X));
  double max=0.0;
  double diff=0.0;
  for(unsigned int i=0; i<nrows*ncols; i++)
    {
      diff = abs(vals[i]-X.vals[i]);
      if(diff>max)
	max = diff;
    }
  return max;
} 

double CMatrix::max() const
{
  double max = vals[0];
  double val = 0.0;
  for(unsigned int i=1; i<nrows*ncols; i++)
    val = vals[i];
    if(val > max)
      max = val;
  return max;
}
void CMatrix::randn()
{
  randn(1.0, 0.0);
}
void CMatrix::negate()
{
  scale(-1.0);
}
void CMatrix::ones()
{
  for(unsigned int i=0; i<nrows*ncols; i++)
    {
      vals[i]=1.0;
    }
}
void CMatrix::diag(const CMatrix& d) 
{
  MATRIXPROPERTIES(isSquare());
  for(unsigned int i=0; i<nrows; i++)
    {
      for(unsigned int j=0; j<i; j++)
	{
	  vals[i + nrows*j] = 0.0;
	  vals[j + nrows*i] = 0.0;
	}
      vals[i + nrows*i] = d.getVal(i);
    }
  setSymmetric(true);
}
void CMatrix::diag(double d) 
{
  MATRIXPROPERTIES(isSquare());
  for(unsigned int i=0; i<nrows; i++)
    {
      for(unsigned int j=0; j<i; j++)
	{
	  vals[i + nrows*j] = 0.0;
	  vals[j + nrows*i] = 0.0;
	}
      vals[i + nrows*i] = d;
    }
  setSymmetric(true);
}
void CMatrix::eye() 
{
  MATRIXPROPERTIES(isSquare());
  for(unsigned int i=0; i<nrows; i++)
    {
      for(unsigned int j=0; j<i; j++)
	{
	  vals[i + nrows*j] = 0.0;
	  vals[j + nrows*i] = 0.0;
	}
      vals[i + nrows*i] = 1.0;
    }
  setSymmetric(true);
}
      

void CMatrix::zeros()
{
  for(unsigned int i=0; i<nrows*ncols; i++)
    {
      vals[i]=0.0;
    }
}
void CMatrix::memAllocate()
{
  // CIP-002D QW7: count allocation events (not element count).
  ++totalAlloc;
  BOUNDCHECK(nrows>0);
  BOUNDCHECK(ncols>0);
  switch(allocation)
  {
  case NEW:
    vals = new double[nrows*ncols];
    if(vals==NULL)
      throw std::bad_alloc();
    break;
  case MALLOC:
    vals = (double *)malloc(sizeof(double)*nrows*ncols);
    if(vals==NULL)
      throw std::bad_alloc();
    break;
  default:
    throw ndlexceptions::NotImplementedError("Memory allocation method not known.");
  }
}
void CMatrix::memDeAllocate()
{
  // totalAlloc -= nrows*ncols;
//   if (nrows*ncols > 10)
//     cout << "Deallocating " << nrows*ncols << " memory. Total " << totalAlloc << endl;

  // NULL is a valid empty / moved-from state (CIP-0008).
  if(vals==NULL)
    return;
  switch(allocation)
  {
  case NEW:
    delete[] vals;
    break;
  case MALLOC:
    free(vals);
    break;
  case MATLAB:
    // do nothing MATLAB should handle it.
    break;
  default:
    throw ndlexceptions::NotImplementedError("Memory allocation method not known.");
  }
  vals = NULL;
}
void CMatrix::memReAllocate(int rowIncrease, int colIncrease)
{
  SANITYCHECK(-rowIncrease<nrows);
  SANITYCHECK(-colIncrease<ncols);
  unsigned int newRows = nrows+rowIncrease;
  unsigned int newCols = ncols+colIncrease;
  unsigned int minRows = newRows;
  unsigned int minCols = newCols;
  double* newVals;
  
  if(nrows<minRows) minRows = nrows;
  if(ncols<minCols) minCols = ncols;
  SANITYCHECK(newRows>0);
  SANITYCHECK(newCols>0);
  switch(allocation)
  {
  case NEW:
    newVals = new double[newRows*newCols];
    if(newVals==NULL)
      throw std::bad_alloc();
    for(unsigned int i=0; i<minRows; i++)
      for(unsigned int j=0; j<minCols; j++)
	newVals[i + newRows*j] = vals[i + nrows*j];
    // set remaining elements to zero.
    for(unsigned int i=minRows; i<newRows; i++)
      for(unsigned int j=0; j<newCols; j++)
	newVals[i+newRows*j] = 0.0;
    for(unsigned int j=minCols; j<newCols; j++)
      for(unsigned int i=0; i<newRows; i++)
	newVals[i+newRows*j] = 0.0;
    delete []vals;
    vals = newVals;
    nrows=newRows;
    ncols=newCols;
    break;
  case MALLOC:
    break;
  case MATLAB:
    break;
  default:
    throw ndlexceptions::NotImplementedError("Memory allocation method not known.");
  }
}
void CMatrix::maxRow(CMatrix& m) const
{
  DIMENSIONMATCH(m.getRows()==1);
  DIMENSIONMATCH(m.getCols()==getCols());
  for(unsigned int j=0; j<getCols(); j++)
    {
      m.setVal(getVal(0, j), j);
      for(unsigned int i=1; i<getRows(); i++)
	{
	  double val=getVal(i, j);
	  if(val<m.getVal(0, j))
	    m.setVal(val, 0, j);
	}
    }
} 
void CMatrix::minRow(CMatrix& m) const
{
  DIMENSIONMATCH(m.getRows()==1);
  DIMENSIONMATCH(m.getCols()==getCols());
  for(unsigned int j=0; j<getCols(); j++)
    {
      m.setVal(getVal(0, j), j); 
      for(unsigned int i=1; i<getRows(); i++)
	{
	  double val=getVal(i, j);
	  if(val>m.getVal(0, j))
	    m.setVal(val, 0, j);
	}
    }
} 


unsigned int CMatrix::pivotedChol(CMatrix& R, double& discardedTrace, double relativeTol)
{
  std::vector<unsigned int> pivots;
  return pivotedChol(R, discardedTrace, pivots, relativeTol);
}

unsigned int CMatrix::pivotedChol(CMatrix& R, double& discardedTrace,
                                  std::vector<unsigned int>& pivots, double relativeTol)
{
  // CIP-0062 Phase 0: LAPACK dpstrf wrapper. lapack-owns-linear-algebra.
  MATRIXPROPERTIES(isSquare());
  MATRIXPROPERTIES(isSymmetric());
  pivots.clear();
  const int n = static_cast<int>(nrows);
  if(n == 0)
  {
    R.resize(0, 0);
    discardedTrace = 0.0;
    return 0;
  }

  double trA = 0.0;
  for(unsigned int i = 0; i < nrows; i++)
    trA += getVal(i, i);

  double tol = -1.0;
  if(relativeTol >= 0.0)
    tol = relativeTol * (trA / static_cast<double>(n));

  std::vector<int> piv(static_cast<size_t>(n), 0);
  std::vector<double> work(static_cast<size_t>(2 * n), 0.0);
  int rank = 0;
  int info = 0;
  const char uplo = 'U';
  const int lda = n;
  dpstrf_(&uplo, n, vals, lda, piv.data(), rank, tol, work.data(), info);
  if(info < 0)
    throw ndlexceptions::Error("dpstrf: illegal argument " + ndlstrutil::itoa(-info));
  for(size_t i = 0; i < piv.size(); i++)
    pivots.push_back(static_cast<unsigned int>(piv[i]) - 1u);
  // info > 0: rank-deficient or algorithm stopped early — RANK still valid.
  setSymmetric(false);

  const unsigned int r = static_cast<unsigned int>(rank);
  // Rank 0 (e.g. exact zero PSD): empty r×N factor; resize(0, N) is valid.
  R.resize(r, nrows);
  if(r == 0)
  {
    discardedTrace = trA;
    return 0;
  }
  R.zeros();
  // Build R = Ũ Pᵀ so A ≈ Rᵀ R, with Ũ the leading r rows of the upper factor.
  for(unsigned int k = 0; k < nrows; k++)
  {
    const unsigned int orig = static_cast<unsigned int>(piv[k]) - 1u;
    if(orig >= nrows)
      throw ndlexceptions::Error("dpstrf: pivot index out of range");
    if(k < r)
    {
      for(unsigned int i = 0; i <= k && i < r; i++)
        R.setVal(getVal(i, k), i, orig);
    }
    else
    {
      for(unsigned int i = 0; i < r; i++)
        R.setVal(getVal(i, k), i, orig);
    }
  }

  double captured = 0.0;
  for(unsigned int i = 0; i < r; i++)
    for(unsigned int j = 0; j < nrows; j++)
    {
      const double v = R.getVal(i, j);
      captured += v * v;
    }
  discardedTrace = trA - captured;
  // Tiny negative from roundoff → clamp to zero.
  if(discardedTrace < 0.0 && discardedTrace > -1e-12 * std::max(1.0, std::fabs(trA)))
    discardedTrace = 0.0;
  return r;
}

double CMatrix::jitChol(CMatrix& A, unsigned int maxTries, double relStart) 
{
  // this is an upper cholesky

  // the jitter starts at relStart (default 1e-6) times the mean of diagonal.
  MATRIXPROPERTIES(A.isSquare());
  MATRIXPROPERTIES(A.isSymmetric());
  
  double jitter = relStart*A.trace()/(double)A.getRows();
  bool success = false;
  unsigned int tries = 0;
  while(!success && tries<maxTries)
  {
    try{
      deepCopy(A);
      chol();
      success = true;
    }
    catch(ndlexceptions::MatrixNonPosDef& e)
    {
      A.addDiag(jitter);
      jitter*=10;
      tries++;
      if(jitter>10)
	throw ndlexceptions::MatrixNonPosDef();
    }
    catch(...)
    {
      throw;
    }
  }
  if(tries>=maxTries)
  {
    cout << "Adding jitter failed after " << tries << " tries." << endl;
    throw ndlexceptions::MatrixNonPosDef();
  }
  return jitter;
}




ostream& operator<<(ostream& out, const CMatrix& A)
{
  for(unsigned int i = 0; i < A.getRows(); i++){
    for(unsigned int j = 0; j < A.getCols(); j++){
      if (A.getVal(i, j) > ndlutil::DISPEPS || A.getVal(i, j) < -ndlutil::DISPEPS)
        out << A.getVal(i, j) << " ";
      else
        out << 0 << " ";
    }
    out << endl;
  }
  return out;
}

CMatrix lu(const CMatrix& inMatrix) 
{
  
  CMatrix outMatrix(inMatrix);
  outMatrix.lu();
  return outMatrix;
}

CMatrix chol(const CMatrix& inMatrix) 
{
  
  CMatrix outMatrix(inMatrix);
  chol(outMatrix, inMatrix);
  return outMatrix;
}
void chol(CMatrix& outMatrix, const CMatrix& inMatrix) 
{
  
  DIMENSIONMATCH(outMatrix.dimensionsMatch(inMatrix));
  outMatrix.copy(inMatrix);
  outMatrix.chol("U");
}
CMatrix jitChol(const CMatrix& inMatrix, unsigned int maxTries = 10) 
{
  CMatrix outMatrix(inMatrix);
  jitChol(outMatrix, inMatrix, maxTries);
  return outMatrix;

}

double jitChol(CMatrix& outMatrix, const CMatrix& inMatrix, unsigned int maxTries = 10) 
{
  // Free-function twin of CMatrix::jitChol. A failed potrf overwrites the
  // buffer and clears the symmetric flag — always copy before each attempt.
  // Null matrices keep a zero jitter seed (addDiag is a no-op); after maxTries
  // throw, matching the member and numerical_stability jitChol_zero_raises.
  // (The old fall-through `return jitter` made -O2 default builds look like
  // success on zeros when a partial factor was reused — CIP-002D QW1.)
  DIMENSIONMATCH(outMatrix.dimensionsMatch(inMatrix));
  double jitter = 0.0;
  for(unsigned int i = 0; i < maxTries; i++)
  {
    try
    {
      outMatrix.copy(inMatrix);
      if(jitter == 0.0)
      {
        jitter = 1e-6 * std::abs(inMatrix.trace() / (double)inMatrix.getRows());
        outMatrix.chol("U");
        return jitter;
      }
      cout << "Warning, matrix is not positive definite in jitChol, adding " << jitter << " jitter";
      outMatrix.addDiag(jitter);
      outMatrix.chol("U");
      return jitter;
    }
    catch(ndlexceptions::MatrixNonPosDef&)
    {
      jitter *= 10.0;
    }
  }
  throw ndlexceptions::MatrixNonPosDef();
}


CMatrix inv(const CMatrix& inMatrix)
{
  CMatrix outMatrix(inMatrix);
  outMatrix.inv();
  return outMatrix;
}

CMatrix multiply(const CMatrix& A, const CMatrix& B)
{
  CMatrix C(A.getRows(), B.getCols());
  C.gemm(A, B, 1.0, 0.0, "n", "n");
  return C;
}

CMatrix multiply(const CMatrix& A, const char* transa, const CMatrix& B, const char* transb)
{
  int n=0;
  switch(transa[0])
    {
    case 'n':
    case 'N':
      n = A.getRows();
      break;
    case 't':
    case 'T':
      n = A.getCols();
      break;
    default:
      CHARARGUMENTS(0);
    }
  int m = 0;
  switch(transb[0])
    {
    case 'n':
    case 'N':
      m = B.getCols();
      break;
    case 't':
    case 'T':
      m = B.getRows();
      break;
    default:
      CHARARGUMENTS(0);
    }
  CMatrix C(n, m);
  C.gemm(A, B, 1.0, 0.0, transa, transb);
  return C;
}
double trace(const CMatrix& A)
{
  return A.trace();
}
double sum(const CMatrix& A)
{
  return A.sum();
}
double max(const CMatrix& A)
{
  // matrix should be square
  return A.max();
}
CMatrix pdinv(const CMatrix& A)
{
  CMatrix B(A);
  B.pdinv();
  return B;
}

CMatrix sumRow(const CMatrix& A)
{
  CMatrix S(A.getRows(), 1);
  for(unsigned int i=0; i<A.getRows(); i++)
  {
    double s = 0.0;
    for(unsigned int j=0; j<A.getCols(); j++)
    {
      s += A.getVal(i, j);
    }
    S.setVal(s, i);
  }
  return S;
} 
CMatrix meanRow(const CMatrix& A)
{
  CMatrix M = sumRow(A);
  double numColsInv = 1.0/(double)A.getCols();
  for(unsigned int i=0; i<A.getRows(); i++)
    M.setVal(M.getVal(i, 0)*numColsInv, i, 0);
  return M;
}
CMatrix varRow(const CMatrix& A)
{
  CMatrix M = meanRow(A);
  double numColsInv = 1.0/(double)A.getCols();
  for(unsigned int i=0; i<A.getRows(); i++)
    M.setVal(A.norm2Row(i)*numColsInv - M.getVal(i, 0)*M.getVal(i, 0), i, 0);   
  return M;
}
CMatrix stdRow(const CMatrix& A)
{
  CMatrix v = varRow(A);
  for(unsigned int i=0; i<A.getRows(); i++)
    v.setVal(sqrt(v.getVal(i)), i);
  return v;
}
CMatrix sumCol(const CMatrix& A)
{
  CMatrix S(1, A.getCols());
  for(unsigned int j=0; j<A.getCols(); j++)
  {
    double s = 0;
    for(unsigned int i=0; i<A.getRows(); i++)
    {
      s += A.getVal(i,j);
    }
    S.setVal(s, j);
  }
  return S;
} 
CMatrix meanCol(const CMatrix& A)
{
  CMatrix M = sumCol(A);
  double numRowsInv = 1.0/(double)A.getRows();
  for(unsigned int j=0; j<A.getCols(); j++)
    M.setVal(M.getVal(0, j)*numRowsInv, 0, j);
  return M;
}
CMatrix varCol(const CMatrix& A)
{
  CMatrix M = meanCol(A);
  double numRowsInv = 1.0/(double)A.getRows();
  for(unsigned int j=0; j<A.getCols(); j++)
    M.setVal(A.norm2Col(j)*numRowsInv - M.getVal(0, j)*M.getVal(0, j), 0, j);   
  return M;
}
CMatrix stdCol(const CMatrix& A)
{
  CMatrix v = varCol(A);
  for(unsigned int i=0; i<A.getCols(); i++)
    v.setVal(sqrt(v.getVal(i)), i);
  return v;
}
CMatrix zeros(const int rows, const int cols) {
  CMatrix z(rows, cols);
  z.zeros();
  return z;
}
double randn(double mean, double var) {
  double sd = sqrt(var);
  double val = ndlutil::randn();
  val*=sd;
  val+=mean;
  return val;
}
double randn() {
  return ndlutil::randn();
}
// void swap(CMatrix& x, CMatrix& y) {
//   // Level 1 Blas operation y <-> x
//   DIMENSIONMATCH(y.ncols==x.ncols);
//   DIMENSIONMATCH(y.nrows==x.nrows);   
//   dswap_(x.ncols*x.nrows, x.vals, 1, y.vals, 1);
// }
void CMatrix::readParamsFromStream(istream& in) 
{
  string line;
  
  if(getBaseTypeStream(in)!="matrix")
    throw ndlexceptions::StreamFormatError("matrix", "Unexpected base type");
  if(getTypeStream(in)!="doubleMatrix")
    throw ndlexceptions::StreamFormatError("matrix", "Unexpected matrix type");
  int nrs = readIntFromStream(in, "numRows");
  int ncls = readIntFromStream(in, "numCols");
  resize(nrs, ncls);
  vector<string> tokens;
  for(unsigned int i = 0; i<getRows(); i++)
  {
    if(!ndlstrutil::getline(in, line))
      throw ndlexceptions::StreamFormatError("matrix", "Incorrect number of rows in matrix.");
    if(line[line.size()-1]=='\r')
      line.erase(line.size()-1);
    tokens.clear();
    ndlstrutil::tokenise(tokens, line);
    if(getCols()!=tokens.size())
      throw ndlexceptions::StreamFormatError("matrix", "Incorrect number of columns in row " + ndlstrutil::itoa(i) + " of matrix.");
    for(unsigned int j=0; j<tokens.size(); j++) 
    {
      // strtod reads decimal integers, decimals and hex floats alike. The earlier
      // atoi branch for tokens without '.' turned hex floats such as 0x1p-1 (0.5)
      // into 0, silently corrupting saved models (found by CIP-0016 A2).
      setVal(strtod(tokens[j].c_str(), 0), i, j);
    }
  }
}
void CMatrix::writeParamsToStream(ostream& out) const
{

  writeToStream(out, "baseType", "matrix");
  writeToStream(out, "type", "doubleMatrix");
  writeToStream(out, "numRows", getRows());
  writeToStream(out, "numCols", getCols());
  toUnheadedStream(out);
}
void CMatrix::fromUnheadedFile(const string fileName) {
  ifstream in(fileName.c_str());
  if(!in) throw ndlexceptions::FileReadError(fileName);
  try 
  {
      fromUnheadedStream(in);
  }
  catch(ndlexceptions::StreamFormatError err) 
  {
    throw ndlexceptions::FileFormatError(fileName, err);
  }
  in.close();
}
void CMatrix::fromUnheadedStream(istream& in) 
{
  string line;
  vector<string> tokens;
  unsigned int rowNo = 0;
  unsigned int allocateRows = ndlstrutil::ALLOCATECHUNK/getCols();
  while(getline(in, line)) 
  {
    if(line[line.size()-1]=='\r')
      line.erase(line.size()-1);
    if(line[0]=='#')
      continue;
    tokens.clear();
    ndlstrutil::tokenise(tokens, line);
    
    if(rowNo==0) 
    {
      int cols = tokens.size();
      if(getRows()==0)
	resize(allocateRows, cols);	  
    }
    
    if(rowNo>=getRows())
      resize(getRows()+allocateRows, getCols());
    if(tokens.size()!=getCols())
      throw ndlexceptions::StreamFormatError("numCols");
    for(unsigned int j=0; j<tokens.size(); j++) 
    {
      setVal(strtod(tokens[j].c_str(), 0), rowNo, j); // see fromStream: atoi dropped hex floats
    }
    rowNo++;
  }
  resize(rowNo+1, getCols());
}

void CMatrix::toUnheadedFile(const string fileName, const string comment) const {
  ofstream out(fileName.c_str());
  if(!out) throw ndlexceptions::FileWriteError(fileName);
  if(comment.length()>0)
    out << "#" << comment << endl;
  toUnheadedStream(out);
  out.close();
}
void CMatrix::toUnheadedStream(ostream& out) const 
{
  for(unsigned int i = 0; i < getRows(); i++) 
  {
    for(unsigned int j = 0; j < getCols(); j++) 
    {
      double val = getVal(i, j);
      if((val - (int)val)==0.0)
	out << (int)val << " ";
      else
	out << val << " ";
    }
    out << endl;
  }
}
#ifdef _NDLMATIO
#include <cstdint>
#include <matio.h>

void CMatrix::readMatlabFile(const std::string& fileName, const std::string& variableName)
{
  mat_t* matFile = Mat_Open(fileName.c_str(), MAT_ACC_RDONLY);
  if(matFile == NULL)
    throw ndlexceptions::FileReadError(fileName);

  matvar_t* var = Mat_VarRead(matFile, variableName.c_str());
  if(var == NULL)
  {
    Mat_Close(matFile);
    ndlexceptions::MatlabInterfaceReadError matError(variableName);
    throw ndlexceptions::FileFormatError(fileName, matError);
  }

  try
  {
    if(var->rank != 2)
      throw ndlexceptions::Error("matio variable does not have 2 dimensions.");
    if(var->isComplex)
      throw ndlexceptions::Error("matio variable is complex; only real doubles are supported.");

    const size_t rows = var->dims[0];
    const size_t cols = var->dims[1];
    resize((unsigned int)rows, (unsigned int)cols);

    // Sparse fixtures (e.g. whiteKern K2/K4): densify like fromSparseMxArray.
    if(var->class_type == MAT_C_SPARSE)
    {
      mat_sparse_t* sp = (mat_sparse_t*)var->data;
      if(sp == NULL)
        throw ndlexceptions::Error("matio sparse variable has null data.");
      if(var->data_type != MAT_T_DOUBLE)
        throw ndlexceptions::Error("matio sparse variable is not double.");
      setVals(0.0);
      double* data = (double*)sp->data;
      for(size_t j=0; j<cols; j++)
      {
        for(mat_uint32_t k=sp->jc[j]; k<sp->jc[j+1]; k++)
          setVal(data[k], (unsigned int)sp->ir[k], (unsigned int)j);
      }
    }
    else if(var->class_type != MAT_C_DOUBLE && var->class_type != MAT_C_SINGLE
       && var->class_type != MAT_C_INT8 && var->class_type != MAT_C_UINT8
       && var->class_type != MAT_C_INT16 && var->class_type != MAT_C_UINT16
       && var->class_type != MAT_C_INT32 && var->class_type != MAT_C_UINT32
       && var->class_type != MAT_C_INT64 && var->class_type != MAT_C_UINT64)
    {
      throw ndlexceptions::Error("matio variable is not a numeric matrix.");
    }
    // MATLAB/matio store column-major, matching CMatrix/LAPACK layout.
    else if(var->class_type == MAT_C_DOUBLE && var->data_type == MAT_T_DOUBLE)
    {
      dcopy_((int)(rows*cols), (double*)var->data, 1, vals, 1);
    }
    else
    {
      // Promote other numeric classes element-wise (fixtures sometimes store integers).
      for(size_t j=0; j<cols; j++)
      {
        for(size_t i=0; i<rows; i++)
        {
          const size_t idx = i + j*rows;
          double v = 0.0;
          switch(var->data_type)
          {
          case MAT_T_SINGLE: v = (double)((float*)var->data)[idx]; break;
          case MAT_T_DOUBLE: v = ((double*)var->data)[idx]; break;
          case MAT_T_INT8:   v = (double)((int8_t*)var->data)[idx]; break;
          case MAT_T_UINT8:  v = (double)((uint8_t*)var->data)[idx]; break;
          case MAT_T_INT16:  v = (double)((int16_t*)var->data)[idx]; break;
          case MAT_T_UINT16: v = (double)((uint16_t*)var->data)[idx]; break;
          case MAT_T_INT32:  v = (double)((int32_t*)var->data)[idx]; break;
          case MAT_T_UINT32: v = (double)((uint32_t*)var->data)[idx]; break;
          case MAT_T_INT64:  v = (double)((int64_t*)var->data)[idx]; break;
          case MAT_T_UINT64: v = (double)((uint64_t*)var->data)[idx]; break;
          default:
            throw ndlexceptions::Error("Unsupported matio data type for matrix load.");
          }
          setVal(v, (unsigned int)i, (unsigned int)j);
        }
      }
    }
  }
  catch(...)
  {
    Mat_VarFree(var);
    Mat_Close(matFile);
    throw;
  }

  Mat_VarFree(var);
  if(Mat_Close(matFile) != 0)
    throw ndlexceptions::FileReadError(fileName);
}

void CMatrix::writeMatlabFile(const std::string& fileName, const std::string& variableName) const
{
  mat_t* matFile = Mat_CreateVer(fileName.c_str(), NULL, MAT_FT_MAT5);
  if(matFile == NULL)
    throw ndlexceptions::FileWriteError(fileName);

  size_t dims[2];
  dims[0] = nrows;
  dims[1] = ncols;
  matvar_t* var = Mat_VarCreate(variableName.c_str(), MAT_C_DOUBLE, MAT_T_DOUBLE,
                                2, dims, (void*)vals, 0);
  if(var == NULL)
  {
    Mat_Close(matFile);
    throw ndlexceptions::FileWriteError(fileName);
  }
  if(Mat_VarWrite(matFile, var, MAT_COMPRESSION_NONE) != 0)
  {
    Mat_VarFree(var);
    Mat_Close(matFile);
    throw ndlexceptions::FileWriteError(fileName);
  }
  Mat_VarFree(var);
  if(Mat_Close(matFile) != 0)
    throw ndlexceptions::FileWriteError(fileName);
}
#endif /* _NDLMATIO */

#ifdef _NDLMATLAB
mxArray* CMatrix::toMxArray() const 
{
  size_t dims[2];
  dims[0] = nrows;
  dims[1] = ncols;
  mxArray* matlabArray = mxCreateNumericArray(2, dims, mxDOUBLE_CLASS, mxREAL);
  double* matlabVals = mxGetPr(matlabArray);
  dcopy_(ncols*nrows, vals, 1, matlabVals, 1);
  return matlabArray;
}
void CMatrix::fromMxArray(const mxArray* matlabArray) 
{
  // TODO implement true sparse matrices to handle this.
  if(mxIsSparse(matlabArray)) 
  {
    fromSparseMxArray(matlabArray);
  }
  else 
  {
    fromFullMxArray(matlabArray);
  }
}
void CMatrix::fromFullMxArray(const mxArray* matlabArray) 
{
  SANITYCHECK(!mxIsSparse(matlabArray));
  if(mxGetClassID(matlabArray) != mxDOUBLE_CLASS) 
  {
    throw ndlexceptions::Error("mxArray is not a double matrix.");
  }
  if(mxGetNumberOfDimensions(matlabArray) != 2) 
  {
    throw ndlexceptions::Error("mxArray does not have 2 dimensions.");
  }
  const size_t* dims = mxGetDimensions(matlabArray);
  resize(dims[0], dims[1]);
  double* matlabVals = mxGetPr(matlabArray);
  dcopy_(ncols*nrows, matlabVals, 1, vals, 1);
}
void CMatrix::fromSparseMxArray(const mxArray* matlabArray) 
{
  SANITYCHECK(mxIsSparse(matlabArray));
  if(mxGetClassID(matlabArray) != mxDOUBLE_CLASS) 
  {
    throw ndlexceptions::Error("mxArray is not a double matrix.");
  }
  if(mxGetNumberOfDimensions(matlabArray) != 2) 
  {
    throw ndlexceptions::Error("mxArray does not have 2 dimensions.");
  }
  const size_t* dims = mxGetDimensions(matlabArray);
  resize(dims[0], dims[1]);
  double* matlabVals = mxGetPr(matlabArray);
  setVals(0.0);
  size_t* matlabIr = mxGetIr(matlabArray);
  size_t* matlabJc = mxGetJc(matlabArray);
  int nnz = matlabJc[getCols()];
  for(int j=0; j<getCols(); j++) 
  {
    for(int i=matlabJc[j]; i<matlabJc[j+1]; i++) 
    {
      setVal(matlabVals[i], matlabIr[i], j);
    } 
  }
} 
#endif   

#ifdef _HDF5
    void CMatrix::writeToHdf5( const std::string& filename, const std::string& path_to_dataset ) const
    {
        hid_t file_id = open_hdf5_file( filename );
        try
        {
            hid_t group_id = get_parent_h5_obj( file_id, path_to_dataset );
            std::vector<std::string> path_comp = split_path( path_to_dataset );
            
            std::vector<size_t> shape(2);
            shape[0] = nrows; shape[1] = ncols;

            array_to_hdf5( group_id, path_comp.back().c_str(), vals, shape, "CMatrix", COLUMN_MAJOR );
        }
        catch( ... )
        {
            close_hdf5_file( file_id );
        }        
    }

    void CMatrix::readFromHdf5( const std::string& filename, const std::string& path_to_dataset, bool transpose_ )
    {
        hid_t file_id = open_hdf5_file( filename );
        try
        {
            hid_t group_id = get_parent_h5_obj( file_id, path_to_dataset );
            std::vector<std::string> path_comp = split_path( path_to_dataset );
            
            std::vector<size_t> shape = get_dataset_shape( group_id, path_comp.back().c_str() );
            resize( shape[1], shape[0] );
            array_from_hdf5( group_id, path_comp.back().c_str(), vals );
            
            //required when reading dataset stored from a row-major matrix
            if( transpose_ )
                trans();
        }
        catch( ... )
        {
            close_hdf5_file( file_id );
        }       
    }
#endif

