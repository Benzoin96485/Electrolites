// A rectangular link acts on the leading axis and moves it to the end.
// For X[a,r], Y[r,i] = sum_a S[i,a] X[a,r]. Three such steps restore
// the original axis order. Independent links may share all destinations.
using index_t = long long;

template<bool accumulate>
__device__ void project(int n, int m, int rest, const double *s,
                        const double *x, double *y, double scale = 1.) {
    for (int p = threadIdx.x; p < m*rest; p += blockDim.x) {
        const int i = p / rest, r = p % rest;
        double sum = 0.;
        for (int a = 0; a < n; ++a)
            sum += s[i*n+a]*x[a*rest+r];
        if (accumulate) atomicAdd(y+r*m+i, scale*sum);
        else y[r*m+i] = sum;
    }
}

template<bool accumulate>
__device__ void adjoint(int n, int m, int rest, const double *s,
                        const double *z, double *bar, double scale = 1.) {
    for (int p = threadIdx.x; p < n*rest; p += blockDim.x) {
        const int a = p / rest, r = p % rest;
        double sum = 0.;
        for (int i = 0; i < m; ++i)
            sum += s[i*n+a]*z[r*m+i];
        if (accumulate) atomicAdd(bar+p, scale*sum);
        else bar[p] = sum;
    }
}

__device__ void matrix_bar(int n, int m, int rest, const double *x,
                           const double *z, double *ds, double weight,
                           const double *s = nullptr, double *df = nullptr, int sign = 0) {
    double scalar = 0.;
    for (int p = threadIdx.x; p < m*n; p += blockDim.x) {
        const int i = p / n, a = p % n;
        double sum = 0.;
        for (int r = 0; r < rest; ++r)
            sum += z[r*m+i]*x[a*rest+r];
        atomicAdd(ds+p, weight*sum);
        if (df) scalar += sum*s[p];
    }
    // Differentiate the scalar even when its primal is zero.
    if (df) {
        for (int j = 16; j; j >>= 1)
            scalar += __shfl_down_sync(0xffffffff, scalar, j);
        if (!(threadIdx.x % 32)) atomicAdd(df, sign*scalar);
    }
}

extern "C" __global__
void spin_links(const index_t *edges, const double *s, const double *f,
                const double *x, double *y, const double *z, double *df,
                double *scratch, index_t stride, int mode) {
    extern __shared__ double tmp[];
    const index_t *e = edges + 13LL*blockIdx.x;
    const double *a = s+e[2], *b = s+e[3], *c = s+e[4];
    const int i = e[5], j = e[6], k = e[7], l = e[8], m = e[9], n = e[10];
    const double w = e[12]*f[e[11]];
    double *u = stride ? scratch + stride*blockIdx.x : tmp;
    double *v = u + i*m*n;
    if (mode == 1) {
        adjoint<false>(n,k,i*j,c,x+e[0],v);
        __syncthreads();
        adjoint<false>(m,j,n*i,b,v,u);
        __syncthreads();
        adjoint<true>(l,i,m*n,a,u,y+e[1],w);
        return;
    }
    project<false>(l,i,m*n,a,x+e[1],u);
    __syncthreads();
    project<false>(m,j,n*i,b,u,v);
    __syncthreads();
    if (mode == 0) {
        project<true>(n,k,i*j,c,v,y+e[0],w);
        return;
    }
    // Source VJP. Reuse each intermediate only after its last reader.
    matrix_bar(n,k,i*j,v,z+e[0],y+e[4],w,c,df+e[11],e[12]);
    __syncthreads();
    adjoint<false>(n,k,i*j,c,z+e[0],v);
    __syncthreads();
    matrix_bar(m,j,n*i,u,v,y+e[3],w);
    __syncthreads();
    adjoint<false>(m,j,n*i,b,v,u);
    __syncthreads();
    matrix_bar(l,i,m*n,x+e[1],u,y+e[2],w);
}

extern "C" __global__
void block_norms(const index_t *rows, const double *x, double *norms) {
    const index_t *r = rows + 3LL*blockIdx.x;
    double sum = 0.;
    for (index_t p = r[0]+threadIdx.x; p < r[1]; p += blockDim.x)
        sum += x[p]*x[p];
    for (int j = 16; j; j >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, j);
    if (!(threadIdx.x % 32)) atomicAdd(norms+r[2], sum);
}
