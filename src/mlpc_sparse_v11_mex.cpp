// Sparse products with either a dense result or exact top-k per column.
// Inputs are CSC. Features are visited in increasing order in each query.
// No dense query-by-training matrix. Build without fast-math or FMA.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
void require(bool ok,const char *message) {
    if (!ok) mexErrMsgIdAndTxt("MLPC:sparseKernel","%s",message);
}

void check(const mxArray *a) {
    require(mxIsDouble(a) && mxIsSparse(a) && !mxIsComplex(a) &&
            mxGetNumberOfDimensions(a)==2,"Expected a real sparse double matrix.");
}
}

void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]) {
    require(nrhs==3,"Use P=kernel(A,X,0) or [I,W]=kernel(A,X,k).");
    const mxArray *A=prhs[0], *X=prhs[1], *K=prhs[2];
    check(A);check(X);
    const mwSize m=mxGetM(A), n=mxGetN(X);
    require(mxGetN(A)==mxGetM(X) && m>0,"Invalid product dimensions.");
    require(mxIsDouble(K) && !mxIsComplex(K) && !mxIsSparse(K) &&
            mxGetNumberOfElements(K)==1,"k must be a real scalar.");
    const double rank=mxGetScalar(K);
    require(std::isfinite(rank) && rank>=0 && rank<=m && rank==std::floor(rank)
            && rank<=32,"k must be integral in [0,min(32,rows)].");
    const mwSize k=static_cast<mwSize>(rank);
    require(nlhs==(k ? 2 : 1),"Unexpected number of outputs.");
    const mwIndex *ac=mxGetJc(A), *ar=mxGetIr(A), *xc=mxGetJc(X), *xr=mxGetIr(X);
    const double *av=mxGetPr(A), *xv=mxGetPr(X);
    plhs[0]=mxCreateDoubleMatrix(k ? n : m,k ? k : n,mxREAL);
    double *out=mxGetPr(plhs[0]), *weights=nullptr, *tmp=nullptr;
    if (k) {
        plhs[1]=mxCreateDoubleMatrix(n,k,mxREAL);
        weights=mxGetPr(plhs[1]);
        tmp=static_cast<double*>(mxCalloc(m,sizeof(double)));
    }
    for (mwIndex j=0;j<n;++j) {
        double *y=k ? tmp : out+j*m;
        if (k) std::fill(y,y+m,0.);
        for (mwIndex t=xc[j];t<xc[j+1];++t) {
            const mwIndex f=xr[t];
            const double v=xv[t];
            for (mwIndex p=ac[f];p<ac[f+1];++p) y[ar[p]]+=av[p]*v;
        }
        if (!k) continue;
        // Stable descending insertion retains the first row on ties.
        // Clip weights only after selecting indices, including negatives.
        double best[32]; mwIndex ids[32];
        std::fill(best,best+k,-std::numeric_limits<double>::infinity());
        std::fill(ids,ids+k,0);
        for (mwIndex i=0;i<m;++i) {
            const double v=y[i];
            require(std::isfinite(v),"Nonfinite dot product.");
            if (v<=best[k-1]) continue;
            mwIndex a=k-1;
            while (a>0 && v>best[a-1]) {
                best[a]=best[a-1]; ids[a]=ids[a-1]; --a;
            }
            best[a]=v; ids[a]=i;
        }
        for (mwIndex a=0;a<k;++a) {
            out[j+a*n]=static_cast<double>(ids[a]+1);
            weights[j+a*n]=std::max(0.,best[a]);
        }
    }
    if (k) mxFree(tmp);
}
