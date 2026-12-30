// Cartesian derivatives of the Coulomb interaction between Hermite Gaussians.
// Each primitive pair contributes exp(-ab*AB^2/p)/p in centres[4].
extern "C" __global__ void boys(const double* centres, const int *bra,
        const int *ket, int nb, int nk, int order, double *out) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (k >= nk || b >= nb) return;
    const double *p = centres + 5*bra[b], *q = centres + 5*ket[k];
    double x=p[0]-q[0], y=p[1]-q[1], z=p[2]-q[2];
    double rho=p[3]*q[3]/(p[3]+q[3]);
    double t=rho*(x*x+y*y+z*z);
    double pref=34.986836655249725*p[4]*q[4]/sqrt(p[3]+q[3]);
    double decay=exp(-t);
    long long stride=(long long)nb*nk;
    out += (long long)b*nk+k;
    if (t < 45.) {
        // Positive series for F_order followed by stable downward recursion.
        double term=1., sum=1.;
        for (int i=1; i<=160; ++i) {
            term *= t/(order+i+.5);
            sum += term;
            if (term < 1.e-17*sum) break;
        }
        double f=decay*sum/(2*order+1);
        for (int m=order; m>=0; --m) {
            out[m*stride]=pref*f;
            f=(2*t*f+decay)/(2*m-1);
        }
    } else {
        double f=.88622692545275801365/sqrt(t);
        for (int m=0; m<=order; ++m) {
            out[m*stride]=pref*f;
            f=((2*m+1)*f-decay)/(2*t);
        }
    }
    double scale=-2*rho;
    for (int m=1; m<=order; ++m) {
        out[m*stride] *= scale;
        scale *= -2*rho;
    }
}

// d^n/dx^n F0 = sum_j C(n,j) x^(n-2j) (-2 rho)^(n-j) F_(n-j)
__device__ inline void hermite(double *v, int n, double x) {
    double coeff=1.;
    for (int j=0; j<=n/2; ++j) {
        double a=coeff;
        for (int k=0; k<n-2*j; ++k) a*=x;
        v[j]=a;
        coeff *= (n-2*j)*(n-2*j-1)*.5/(j+1);
    }
}
extern "C" __global__ void coulomb(const double *centres, const int *bh,
        const int *kh, const double *f, int nb, int nk, int offset, int ket_base, int width,
        int height, double *out) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if (col>=width || row>=height) return;
    bh+=4*row;
    kh+=4*col;
    const double *p=centres+5*bh[0], *q=centres+5*kh[0];
    int x=bh[1]+kh[1], y=bh[2]+kh[2], z=bh[3]+kh[3];
    double a[10],b[10],c[10];
    hermite(a,x,p[0]-q[0]);
    hermite(b,y,p[1]-q[1]);
    hermite(c,z,p[2]-q[2]);
    long long stride=(long long)nb*nk;
    f+=(long long)(bh[0]-offset)*nk+(kh[0]-ket_base);
    double value=0.;
    for(int i=0;i<=x/2;i++)
    for(int j=0;j<=y/2;j++)
    for(int k=0;k<=z/2;k++)
        value+=a[i]*b[j]*c[k]*f[(x+y+z-i-j-k)*stride];
    out[(long long)row*width+col]=((kh[1]+kh[2]+kh[3])&1) ? -value:value;
}

extern "C" __global__ void contract_left(const int *ptr, const int *idx,
        const double *coef, const double *tmp, int cols, const int *rows, double *panel) {
    int row = blockIdx.y;
    int col = blockIdx.x*128 + threadIdx.x;
    if (col >= cols) return;
    double s = 0.;
    for (int pos=ptr[row]; pos<ptr[row+1]; ++pos)
        s += coef[pos]*tmp[(long long)idx[pos]*cols+col];
    panel[(long long)rows[row]*cols+col] += s;
}

extern "C" __global__ void contract_k(const int *pairs, const int *lookup,
        const double *packed, const double *dm, int n, int cols, double *out) {
    int k = blockIdx.x*8 + threadIdx.y;
    if (k >= n) return;
    int pair = blockIdx.y;
    int i = pairs[2*pair], j = pairs[2*pair+1];
    int axis = blockIdx.z;
    const double *row = packed + (3LL*pair+axis)*cols;
    double a = 0., b = 0.;
    for (int l=threadIdx.x;l<n;l+=32) {
        double v = row[lookup[k*n+l]];
        a += v*dm[j*n+l];
        b += v*dm[i*n+l];
    }
    for (int shift=16;shift;shift>>=1) {
        a += __shfl_down_sync(0xffffffff,a,shift);
        b += __shfl_down_sync(0xffffffff,b,shift);
    }
    if (!threadIdx.x) {
        atomicAdd(out+(axis*n+i)*n+k,a);
        atomicAdd(out+(axis*n+j)*n+k,-b);
    }
}
