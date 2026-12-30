/* Stream the independent (i>j,k>=l) SOC integrals from PySCF's libcint.
 * The caller owns the optimizer and the bounded output buffer. */
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef int (*Integral)(double *, int *, int *, int *, int, int *, int,
                        double *, void *, double *);

int soc_fill(Integral integral, void *opt, int *atm, int natm, int *bas,
             int nbas, double *env, int *loc, int *pairs, int count,
             int rows, double *out, int threads)
{
    int maxdim = 0;
    size_t cache = 0;
    for (int s = 0; s < nbas; ++s) {
        int sh[4] = {s,s,s,s};
        int dim = loc[s+1] - loc[s];
        if (dim > maxdim) maxdim = dim;
        int need = integral(NULL, NULL, sh, atm, natm, bas, nbas, env, NULL, NULL);
        if (need < 0) return -1;
        if ((size_t)need > cache) cache = need;
    }
    size_t square = (size_t)maxdim * maxdim;
    size_t npair = (size_t)loc[nbas] * (loc[nbas]+1) / 2;
    int failed = 0;
    #pragma omp parallel num_threads(threads) reduction(|:failed)
    {
        double *buf = malloc((3*square*square + cache) * sizeof(double));
        if (!buf) failed = 1;
        #pragma omp for schedule(dynamic, 1)
        for (long task = 0; task < (long)count*nbas*nbas; ++task) {
            int l = task % nbas, k = task / nbas % nbas;
            if (l > k || !buf) continue;
            int *pair = pairs + 3*(task / nbas / nbas);
            int i = pair[0], j = pair[1];
            int sh[4] = {i,j,k,l};
            int di = loc[i+1]-loc[i], dj = loc[j+1]-loc[j];
            int dk = loc[k+1]-loc[k], dl = loc[l+1]-loc[l];
            size_t volume = (size_t)di*dj*dk*dl;
            int valid = integral(buf, NULL, sh, atm, natm, bas, nbas, env,
                                 opt, buf + 3*volume);
            for (int xyz = 0; xyz < 3; ++xyz) {
                int row = pair[2];
                for (int a = 0; a < di; ++a)
                for (int b = 0; b < (i == j ? a : dj); ++b, ++row) {
                    double *dest = out + ((size_t)xyz*rows + row)*npair;
                    for (int u = 0; u < dk; ++u) {
                        size_t ao = loc[k]+u;
                        double *dst = dest + ao*(ao+1)/2 + loc[l];
                        int width = k == l ? u+1 : dl;
                        if (!valid) {
                            memset(dst, 0, width*sizeof(double));
                            continue;
                        }
                        size_t offset = xyz*volume + a + di*(b + dj*u);
                        for (int v = 0; v < width; ++v)
                            dst[v] = buf[offset + (size_t)v*di*dj*dk];
                    }
                }
            }
        }
        free(buf);
    }
    return failed;
}
