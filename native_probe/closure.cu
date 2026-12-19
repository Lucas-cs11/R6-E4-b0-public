// One block per independent matrix. Keep pivot row and column read-only.
extern "C" __global__ void close_batch(long long* matrices, int n, int* rejected) {
    const long long inf = 9223372036854775807LL;
    long long* d = matrices + (long long)blockIdx.x * n * n;
    __shared__ int invalid;
    if (threadIdx.x == 0) invalid = 0;
    __syncthreads();
    for (int k = 0; k < n; ++k) {
        if (d[k*n+k] < 0) {
            if (threadIdx.x == 0) rejected[blockIdx.x] = 1;
            return;
        }
        for (int pos = threadIdx.x; pos < n*n; pos += blockDim.x) {
            int i = pos/n, j = pos%n;
            if (i == k || j == k) continue;
            long long a = d[i*n+k], b = d[k*n+j];
            if (a != inf && b != inf && a + b < d[pos]) d[pos] = a + b;
            if (i == j && d[pos] < 0) atomicExch(&invalid, 1);
        }
        __syncthreads();
        if (invalid) {
            if (threadIdx.x == 0) rejected[blockIdx.x] = 1;
            return;
        }
    }
}
