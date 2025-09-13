extern "C" {

__global__ void normalize_row(double* mat, int n, int k) {
    // делим строку k на мат[k][k]
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int width = n + 1;
    if (col < width) {
        double pivot = mat[k * width + k];
        // no pivoting check here — caller must ensure pivot != 0
        mat[k * width + col] = mat[k * width + col] / pivot;
    }
}

__global__ void eliminate_rows(double* mat, int n, int k) {
    // блок по Y = строка, по X = столбец
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int width = n + 1;
    if (row >= n) return;
    if (row == k) return;

    // используем shared для фактора (на одну строку)
    extern __shared__ double sh[]; // size 1 double
    if (threadIdx.x == 0) {
        sh[0] = mat[row * width + k];
    }
    __syncthreads();

    if (col < width) {
        double pivot_val = mat[k * width + col]; // нормализованная pivot-строка должна быть уже
        double factor = sh[0];
        mat[row * width + col] -= factor * pivot_val;
    }
}

} // extern "C"
