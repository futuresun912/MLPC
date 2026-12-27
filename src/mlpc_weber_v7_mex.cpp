// Optional small-batch Weiszfeld loop. The MATLAB path chooses neighbors,
// normalizes weights and computes the distance cutoff for both backends.
// Use the host matrix product to keep the same Gram geometry and BLAS.
// Do not compile with fast-math.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {
void check(bool ok, const char *message) {
    if (!ok) mexErrMsgIdAndTxt("MLPC:weberV7", "%s", message);
}

void checkDense(const mxArray *a) {
    check(mxIsDouble(a) && !mxIsComplex(a) && !mxIsSparse(a) &&
          mxGetNumberOfDimensions(a) == 2, "Expected dense real double matrices.");
}

void checkFinite(const mxArray *a) {
    const double *x = mxGetPr(a);
    for (std::size_t i=0; i<mxGetNumberOfElements(a); ++i)
        check(std::isfinite(x[i]), "Non-finite input.");
}

// For rows of D, compute sqrt(max(0, sum((D*G).*D,2))).
void distances(mxArray *D, const mxArray *G, double *out) {
    mxArray *args[] = {D, const_cast<mxArray*>(G)};
    mxArray *product = nullptr;
    check(!mexCallMATLAB(1, &product, 2, args, "mtimes") && product,
          "Gram multiplication failed.");
    const std::size_t n=mxGetM(D), s=mxGetN(D);
    checkDense(product);
    check(mxGetM(product)==n && mxGetN(product)==s, "Invalid Gram product.");
    const double *a=mxGetPr(D), *b=mxGetPr(product);
    std::fill(out, out+n, 0.);
    for (std::size_t j=0; j<s; ++j) {
        for (std::size_t i=0; i<n; ++i) {
            const std::size_t p=i+j*n;
            out[i]+=a[p]*b[p];
        }
    }
    mxDestroyArray(product);
    for (std::size_t i=0; i<n; ++i) {
        check(std::isfinite(out[i]), "Non-finite squared distance.");
        out[i]=std::sqrt(std::max(0.,out[i]));
    }
}
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    check(nrhs==5 && nlhs==1, "Expected M = mlpc_weber_v7_mex(P,w,G,cutoff,fixed).");
    for (int j=0; j<4; ++j) checkDense(prhs[j]);
    const std::size_t n=mxGetM(prhs[1]), k=mxGetN(prhs[1]), s=mxGetN(prhs[0]);
    check(n>0 && n<=128 && k>0 && k<=16 && s>0 && s<=128, "Unsupported batch, k or rank.");
    const std::size_t nk=n*k;
    check(mxGetM(prhs[0])==nk && mxGetM(prhs[2])==s && mxGetN(prhs[2])==s,
          "Expected P of size (n*k)-by-s and G of size s-by-s.");
    check(mxGetNumberOfElements(prhs[3])==1 && mxGetScalar(prhs[3])>0,
          "Expected a positive distance cutoff.");
    check(mxIsLogical(prhs[4]) && !mxIsSparse(prhs[4]) && mxGetNumberOfElements(prhs[4])==1,
          "Expected a logical scalar fixed flag.");
    for (int j=0; j<4; ++j) checkFinite(prhs[j]);
    const double *P=mxGetPr(prhs[0]), *w=mxGetPr(prhs[1]);
    const double cutoff=mxGetScalar(prhs[3]), eps=std::numeric_limits<double>::epsilon();
    const bool fixed=mxIsLogicalScalarTrue(prhs[4]);
    for (std::size_t i=0; i<nk; ++i)
        check(w[i]>=0. && w[i]<=1., "Weights must be nonnegative and normalized.");

    plhs[0]=mxCreateDoubleMatrix(n,s,mxREAL);
    double *M=mxGetPr(plhs[0]);
    mxArray *E=mxCreateDoubleMatrix(nk,s,mxREAL);
    double *e=mxGetPr(E);
    double *dist=static_cast<double*>(mxCalloc(nk,sizeof(double)));
    double *step=static_cast<double*>(mxCalloc(n*s,sizeof(double)));
    double den[128], mass[128], g[128];
    std::size_t index[128];

    for (std::size_t h=0; h<s; ++h)
        for (std::size_t j=0; j<k; ++j)
            for (std::size_t i=0; i<n; ++i)
                M[h*n+i]+=P[h*nk+j*n+i]*w[j*n+i];

    for (int iter=0; iter<64; ++iter) {
        for (std::size_t h=0; h<s; ++h)
            for (std::size_t j=0; j<k; ++j)
                for (std::size_t i=0; i<n; ++i) {
                    const std::size_t p=h*nk+j*n+i;
                    e[p]=P[p]-M[h*n+i];
                }
        distances(E,prhs[2],dist);
        std::fill(den,den+n,0.);
        std::fill(mass,mass+n,0.);
        for (std::size_t j=0; j<k; ++j) {
            for (std::size_t i=0; i<n; ++i) {
                const std::size_t p=j*n+i;
                if (dist[p]<=cutoff) {
                    dist[p]=0.;
                    mass[i]+=w[p];
                } else {
                    dist[p]=w[p]/std::max(dist[p],std::numeric_limits<double>::min());
                    den[i]+=dist[p];
                }
            }
        }
        std::fill(step,step+n*s,0.);
        for (std::size_t h=0; h<s; ++h) {
            for (std::size_t j=0; j<k; ++j)
                for (std::size_t i=0; i<n; ++i)
                    step[h*n+i]+=P[h*nk+j*n+i]*dist[j*n+i];
            for (std::size_t i=0; i<n; ++i) {
                const std::size_t p=h*n+i;
                step[p]=den[i]==0. ? 0. : step[p]/std::max(den[i],eps)-M[p];
            }
        }
        std::size_t count=0;
        for (std::size_t i=0; i<n; ++i)
            if (mass[i]>0. && den[i]>0.) index[count++]=i;
        if (count) {
            mxArray *D=mxCreateDoubleMatrix(count,s,mxREAL);
            double *d=mxGetPr(D);
            for (std::size_t h=0; h<s; ++h)
                for (std::size_t i=0; i<count; ++i)
                    d[h*count+i]=step[h*n+index[i]];
            distances(D,prhs[2],g);
            mxDestroyArray(D);
            for (std::size_t t=0; t<count; ++t) {
                const std::size_t i=index[t];
                const double f=std::max(0.,1.-mass[i]/std::max(den[i]*g[t],eps));
                for (std::size_t h=0; h<s; ++h) step[h*n+i]*=f;
            }
        }
        double largest=0., scale=1.;
        for (std::size_t i=0; i<n*s; ++i) {
            M[i]+=step[i];
            check(std::isfinite(M[i]), "Non-finite Weber iterate.");
            largest=std::max(largest,std::abs(step[i]));
            scale=std::max(scale,std::abs(M[i]));
        }
        if (!fixed && largest<=1e-8*scale) break;
    }
    mxDestroyArray(E);
    mxFree(dist);
    mxFree(step);
}
