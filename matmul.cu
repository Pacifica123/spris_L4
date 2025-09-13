extern "C" __global__ void matmul(const float* a, const float* b, float* c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float tmp = 0;
        for (int k = 0; k < n; k++) {
            tmp += a[row * n + k] * b[k * n + col];
        }
        c[row * n + col] = tmp;
    }
}
