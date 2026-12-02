#include "cuda_ops.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
constexpr int threads = 256;
constexpr int bias_rows = 512;

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasGetStatusString(status));
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

int blocks(int size, int block_size = threads) {
    return (size - 1) / block_size + 1;
}

bool supports_memory_pool() {
    static const bool supported = [] {
        int device = 0;
        int enabled = 0;
        check_cuda(cudaGetDevice(&device));
        check_cuda(cudaDeviceGetAttribute(&enabled, cudaDevAttrMemoryPoolsSupported, device));
        if (enabled) {
            cudaMemPool_t pool;
            check_cuda(cudaDeviceGetDefaultMemPool(&pool, device));
            std::uint64_t threshold = 256ull * 1024 * 1024;
            check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
        }
        return enabled != 0;
    }();
    return supported;
}

struct Blas {
    cublasHandle_t handle{};
    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;

    Blas() {
        int device = 0;
        int major = 0;
        check_cuda(cudaGetDevice(&device));
        check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        if (major >= 8) compute = CUBLAS_COMPUTE_32F_FAST_TF32;
        check_blas(cublasCreate(&handle));
    }
    ~Blas() { cublasDestroy(handle); }
};

// C holds the row-major product op(A) * op(B). cuBLAS reads C as its transpose.
void gemm(const float* a, const float* b, float* c, int m, int n, int k,
          bool trans_a = false, bool trans_b = false) {
    static Blas blas;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_blas(cublasGemmEx(
        blas.handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
        trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k, &alpha, b, CUDA_R_32F, trans_b ? k : n,
        a, CUDA_R_32F, trans_a ? m : k, &beta, c, CUDA_R_32F, n,
        blas.compute, CUBLAS_GEMM_DEFAULT));
}

struct NormalizeRgb {
    float mean[3];
    float stddev[3];
};

__device__ int reflect_image_coordinate(int position) {
    if (position < 0) return -position;
    if (position >= 32) return 62 - position;
    return position;
}

__global__ void gather_augmentation(const unsigned char* images, const float* selections,
                                    float* output, int size, int cutout, NormalizeRgb norm) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;
    int channel = index % 3;
    int col = (index / 3) % 32;
    int row = (index / (32 * 3)) % 32;
    const float* choice = selections + (index / (32 * 32 * 3)) * 6;
    int cut_y = static_cast<int>(choice[4]);
    int cut_x = static_cast<int>(choice[5]);
    if (row >= cut_y && row < cut_y + cutout && col >= cut_x && col < cut_x + cutout) {
        output[index] = 0.0f;
        return;
    }
    int source_y = reflect_image_coordinate(row + static_cast<int>(choice[1]) - 4);
    int source_x = reflect_image_coordinate((choice[3] ? 31 - col : col) +
                                            static_cast<int>(choice[2]) - 4);
    int image_index = static_cast<int>(choice[0]);
    unsigned char value = images[((image_index * 32 + source_y) * 32 + source_x) * 3 + channel];
    // Keep each rounding step the same as the NumPy reference.
    float scaled = __fmul_rn(static_cast<float>(value), 1.0f / 255.0f);
    output[index] = __fdiv_rn(__fsub_rn(scaled, norm.mean[channel]), norm.stddev[channel]);
}

struct PatchGrid {
    int h, w, ci, oh, ow, kernel, stride, pad;
};

// Each row describes one output pixel. Column order is (ky, kx, cin).
__global__ void im2col(const float* x, float* col, int count, PatchGrid grid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    auto [h, w, ci, oh, ow, kernel, stride, pad] = grid;
    int width = kernel * kernel * ci;
    int k = idx % width;
    int row = idx / width;
    int input_y = (row / ow % oh) * stride + k / (kernel * ci) - pad;
    int input_x = (row % ow) * stride + k / ci % kernel - pad;
    int sample = row / (oh * ow);
    bool inside = input_y >= 0 && input_y < h && input_x >= 0 && input_x < w;
    col[idx] = inside ? x[((sample * h + input_y) * w + input_x) * ci + k % ci] : 0.0f;
}

// One thread owns each input pixel/channel and gathers all overlapping patch gradients.
__global__ void col2im(const float* col, float* dx, int count, PatchGrid grid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    auto [h, w, ci, oh, ow, kernel, stride, pad] = grid;
    int channel = idx % ci;
    int x = idx / ci % w;
    int y = idx / (ci * w) % h;
    int sample = idx / (ci * w * h);
    float sum = 0.0f;
    for (int ky = (y + pad) % stride; ky < kernel; ky += stride) {
        for (int kx = (x + pad) % stride; kx < kernel; kx += stride) {
            int output_y = (y + pad - ky) / stride;
            int output_x = (x + pad - kx) / stride;
            if (output_y >= 0 && output_y < oh && output_x >= 0 && output_x < ow) {
                int row = (sample * oh + output_y) * ow + output_x;
                int k = (ky * kernel + kx) * ci + channel;
                sum += col[row * kernel * kernel * ci + k];
            }
        }
    }
    dx[idx] = sum;
}

__global__ void add_bias(float* y, const float* bias, int count, int co) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) y[idx] += bias[idx % co];
}

// Split the reduction over rows so that neighboring lanes load neighboring channels.
__global__ void bias_partial(const float* dy, float* partial, int rows, int co) {
    __shared__ float tile[8][32];
    int channel = blockIdx.x * 32 + threadIdx.x;
    int base = blockIdx.y * bias_rows;
    int limit = min(base + bias_rows, rows);
    float sum = 0.0f;
    if (channel < co) {
        for (int row = base + threadIdx.y; row < limit; row += 8) {
            sum += dy[row * co + channel];
        }
    }
    tile[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y == 0 && channel < co) {
        for (int row = 1; row < 8; ++row) sum += tile[row][threadIdx.x];
        partial[blockIdx.y * co + channel] = sum;
    }
}

__global__ void bias_finish(const float* partial, float* db, int chunks, int co) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= co) return;
    float sum = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) sum += partial[chunk * co + channel];
    db[channel] = sum;
}

__global__ void max_relu_forward(const float* x, float* y, float* mask, int count,
                                 int h, int w, int c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int out_w = w / 2;
    int out_h = h / 2;
    int channel = idx % c;
    int x0 = (idx / c % out_w) * 2;
    int y0 = (idx / (c * out_w) % out_h) * 2;
    int sample = idx / (c * out_w * out_h);
    int base = ((sample * h + y0) * w + x0) * c + channel;
    float maximum = 0.0f;
    int winner = -1;
    for (int i = 0; i < 4; ++i) {
        float value = x[base + (i / 2 * w + i % 2) * c];
        if (value > maximum) {
            maximum = value;
            winner = i;
        }
    }
    y[idx] = maximum;
    mask[idx] = static_cast<float>(winner);
}

__global__ void max_relu_gradient(const float* mask, const float* dy, float* dx, int count,
                                  int h, int w, int c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int out_w = w / 2;
    int out_h = h / 2;
    int channel = idx % c;
    int x0 = (idx / c % out_w) * 2;
    int y0 = (idx / (c * out_w) % out_h) * 2;
    int sample = idx / (c * out_w * out_h);
    int base = ((sample * h + y0) * w + x0) * c + channel;
    int selected = static_cast<int>(mask[idx]);
    for (int i = 0; i < 4; ++i) {
        dx[base + (i / 2 * w + i % 2) * c] = i == selected ? dy[idx] : 0.0f;
    }
}

__global__ void add_arrays(const float* left, const float* right, float* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = left[idx] + right[idx];
}

__device__ float gelu_value(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * x * (1.0f + 0.044715f * x * x)));
}

__device__ float gelu_derivative(float x) {
    float t = tanhf(0.79788456f * x * (1.0f + 0.044715f * x * x));
    return 0.5f * (1.0f + t) +
           0.39894228f * x * (1.0f - t * t) * (1.0f + 0.134145f * x * x);
}

__global__ void gelu_forward(const float* input, float* output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) output[idx] = gelu_value(input[idx]);
}

template <bool backward>
__global__ void norm_partial(const float* x, const float* dy, const float* scale,
                             const float* offset, float* local_dz, float* partial1,
                             float* partial2, int rows, int channels) {
    __shared__ float tile1[8][32];
    __shared__ float tile2[8][32];
    int channel = blockIdx.x * 32 + threadIdx.x;
    int first = blockIdx.y * bias_rows + threadIdx.y;
    int end = min((blockIdx.y + 1) * bias_rows, rows);
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    if (channel < channels) {
        for (int row = first; row < end; row += 8) {
            int idx = row * channels + channel;
            float value = x[idx];
            if constexpr (backward) {
                float dz = dy[idx] * gelu_derivative(value * scale[channel] + offset[channel]);
                local_dz[idx] = dz;
                sum1 += dz;
                sum2 += dz * value;
            } else {
                sum1 += value;
                sum2 += value * value;
            }
        }
    }
    tile1[threadIdx.y][threadIdx.x] = sum1;
    tile2[threadIdx.y][threadIdx.x] = sum2;
    __syncthreads();
    if (threadIdx.y == 0 && channel < channels) {
        for (int row = 1; row < 8; ++row) {
            sum1 += tile1[row][threadIdx.x];
            sum2 += tile2[row][threadIdx.x];
        }
        int idx = blockIdx.y * channels + channel;
        partial1[idx] = sum1;
        partial2[idx] = sum2;
    }
}

__global__ void batch_stats(const float* sums, const float* squares, float* mean, float* inv,
                            float* running_mean, float* running_var, int rows,
                            int chunks, int channels) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float sum = 0.0f;
    float square = 0.0f;
    for (int i = 0; i < chunks; ++i) {
        sum += sums[i * channels + c];
        square += squares[i * channels + c];
    }
    float mu = sum / rows;
    float variance = fmaxf(square / rows - mu * mu, 0.0f);
    mean[c] = mu;
    inv[c] = rsqrtf(variance + 1e-5f);
    running_mean[c] = 0.9f * running_mean[c] + 0.1f * mu;
    running_var[c] = 0.9f * running_var[c] + 0.1f * variance;
}

__global__ void norm_forward(const float* x, const float* scale, const float* offset,
                             const float* mean, const float* spread, bool training,
                             float* xhat, float* y, int count, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int c = idx % channels;
    float inv = training ? spread[c] : rsqrtf(spread[c] + 1e-5f);
    float z = (x[idx] - mean[c]) * inv;
    if (training) xhat[idx] = z;
    y[idx] = gelu_value(z * scale[c] + offset[c]);
}

__global__ void norm_backward(const float* dz, const float* xhat, const float* inv,
                              const float* scale, const float* dscale,
                              const float* doffset, float* dx, int size,
                              int rows, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    int c = idx % channels;
    dx[idx] = scale[c] * inv[c] * (dz[idx] - (doffset[c] + xhat[idx] * dscale[c]) / rows);
}

__global__ void adamw_kernel(float* w, float* first, float* second, const float* grad,
                            int count, float lr, float corr1, float corr2, float decay) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float g = grad[idx];
    float m = 0.9f * first[idx] + 0.1f * g;
    float v = 0.999f * second[idx] + 0.001f * g * g;
    first[idx] = m;
    second[idx] = v;
    w[idx] = w[idx] * (1.0f - lr * decay) - lr * (m / corr1) / (sqrtf(v / corr2) + 1e-8f);
}

__global__ void ema_kernel(float* average, const float* value, int size, float decay) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) average[idx] = decay * average[idx] + (1.0f - decay) * value[idx];
}
}  // namespace

DeviceArray::DeviceArray(std::vector<int> shape) : shape_(std::move(shape)) {
    require(!shape_.empty(), "shape cannot be empty");
    for (int dim : shape_) {
        require(dim > 0 && size_ <= INT_MAX / dim, "invalid array dimensions");
        size_ *= dim;
    }
    float* pointer = nullptr;
    const size_t bytes = size_t(size_) * sizeof(float);
    if (supports_memory_pool()) {
        check_cuda(cudaMallocAsync(&pointer, bytes, nullptr));
        data_ = std::shared_ptr<float>(pointer, [](float* p) { cudaFreeAsync(p, nullptr); });
    } else {
        check_cuda(cudaMalloc(&pointer, bytes));
        data_ = std::shared_ptr<float>(pointer, [](float* p) { cudaFree(p); });
    }
}

void DeviceArray::upload(const float* source) {
    // Wait for the default stream before NumPy can reuse this host buffer.
    check_cuda(cudaMemcpyAsync(data(), source, size_t(size_) * sizeof(float),
                               cudaMemcpyHostToDevice, nullptr));
    check_cuda(cudaStreamSynchronize(nullptr));
}

void DeviceArray::download(float* destination) const {
    check_cuda(cudaMemcpyAsync(destination, data(), size_t(size_) * sizeof(float),
                               cudaMemcpyDeviceToHost, nullptr));
    check_cuda(cudaStreamSynchronize(nullptr));
}

CifarImages::CifarImages(const unsigned char* source, int count,
                         std::array<float, 3> mean, std::array<float, 3> stddev)
    : count_(count), mean_(mean), stddev_(stddev) {
    require(count >= 1 && count <= INT_MAX / (32 * 32 * 3), "invalid CIFAR-10 dataset size");
    for (int c = 0; c < 3; ++c) {
        require(std::isfinite(mean[c]) && std::isfinite(stddev[c]) && stddev[c] > 0,
                "invalid normalization statistics");
    }
    unsigned char* pointer = nullptr;
    size_t bytes = size_t(count) * 32 * 32 * 3;
    check_cuda(cudaMalloc(&pointer, bytes));
    images_ = std::shared_ptr<unsigned char>(pointer, [](unsigned char* p) { cudaFree(p); });
    check_cuda(cudaMemcpy(pointer, source, bytes, cudaMemcpyHostToDevice));
}

DeviceArray CifarImages::batch(const float* selections, int batch_size, int cutout) const {
    require(cutout >= 0 && cutout <= 32, "invalid cutout size");
    DeviceArray result({batch_size, 32, 32, 3});
    // Each row has image index, two crop offsets, flip, and the two cutout coordinates.
    const int limits[] = {count_ - 1, 8, 8, 1, 32 - cutout, 32 - cutout};
    for (int sample = 0; sample < batch_size; ++sample) {
        for (int field = 0; field < 6; ++field) {
            float value = selections[sample * 6 + field];
            require(value >= 0 && value <= limits[field] && value == std::floor(value),
                    "invalid CIFAR-10 augmentation parameters");
        }
    }
    DeviceArray choices({batch_size, 6});
    choices.upload(selections);
    NormalizeRgb norm{{mean_[0], mean_[1], mean_[2]}, {stddev_[0], stddev_[1], stddev_[2]}};
    gather_augmentation<<<blocks(result.size()), threads>>>(
        images_.get(), choices.data(), result.data(), result.size(), cutout, norm);
    check_cuda(cudaGetLastError());
    return result;
}

Conv2D::Conv2D(int in_channels, int out_channels, int kernel, int stride)
    : in_channels_(in_channels), out_channels_(out_channels), kernel_(kernel),
      stride_(stride), pad_(kernel == 3 ? 1 : 0) {
    require((kernel == 2 || kernel == 3) && (stride == 1 || stride == 2),
            "supported kernels are 2x2 and 3x3 with stride 1 or 2");
    require(in_channels > 0 && in_channels <= INT_MAX / 9 && out_channels > 0,
            "invalid channel count");
}

int Conv2D::output_dim(int input) const {
    require(input >= kernel_ - 2 * pad_ && input <= INT_MAX - 2 * pad_,
            "invalid convolution spatial dimension");
    return (input + 2 * pad_ - kernel_) / stride_ + 1;
}

void Conv2D::validate(const DeviceArray& x, const DeviceArray& weight) const {
    require(x.shape().size() == 4 && x.shape()[3] == in_channels_, "expected NHWC input");
    require(weight.shape() == std::vector<int>{kernel_ * kernel_ * in_channels_, out_channels_},
            "invalid weight shape");
}

DeviceArray Conv2D::forward(const DeviceArray& x, const DeviceArray& weight,
                            const DeviceArray& bias) const {
    validate(x, weight);
    require(bias.shape() == std::vector<int>{out_channels_}, "invalid bias shape");
    const auto& s = x.shape();
    const PatchGrid grid{s[1], s[2], in_channels_, output_dim(s[1]), output_dim(s[2]),
                         kernel_, stride_, pad_};
    DeviceArray y({s[0], grid.oh, grid.ow, out_channels_});
    int rows = y.size() / out_channels_;
    int k = kernel_ * kernel_ * in_channels_;
    DeviceArray col({rows, k});
    im2col<<<blocks(col.size()), threads>>>(x.data(), col.data(), col.size(), grid);
    check_cuda(cudaGetLastError());
    gemm(col.data(), weight.data(), y.data(), rows, out_channels_, k);
    add_bias<<<blocks(y.size()), threads>>>(y.data(), bias.data(), y.size(), out_channels_);
    check_cuda(cudaGetLastError());
    return y;
}

std::vector<DeviceArray> Conv2D::backward(const DeviceArray& x, const DeviceArray& weight,
                                         const DeviceArray& dy, bool need_dx) const {
    validate(x, weight);
    const auto& s = x.shape();
    const PatchGrid grid{s[1], s[2], in_channels_, output_dim(s[1]), output_dim(s[2]),
                         kernel_, stride_, pad_};
    require(dy.shape() == std::vector<int>{s[0], grid.oh, grid.ow, out_channels_},
            "invalid output gradient shape");
    int rows = dy.size() / out_channels_;
    int k = kernel_ * kernel_ * in_channels_;
    int chunks = blocks(rows, bias_rows);
    DeviceArray col({rows, k});
    DeviceArray dw(weight.shape());
    DeviceArray db({out_channels_});
    DeviceArray partial({chunks, out_channels_});
    im2col<<<blocks(col.size()), threads>>>(x.data(), col.data(), col.size(), grid);
    check_cuda(cudaGetLastError());
    gemm(col.data(), dy.data(), dw.data(), k, out_channels_, rows, true);
    bias_partial<<<dim3(blocks(out_channels_, 32), chunks), dim3(32, 8)>>>(
        dy.data(), partial.data(), rows, out_channels_);
    check_cuda(cudaGetLastError());
    bias_finish<<<blocks(out_channels_), threads>>>(partial.data(), db.data(), chunks,
                                                     out_channels_);
    check_cuda(cudaGetLastError());
    if (need_dx) {
        DeviceArray dx(s);
        gemm(dy.data(), weight.data(), col.data(), rows, k, out_channels_, false, true);
        col2im<<<blocks(dx.size()), threads>>>(col.data(), dx.data(), dx.size(), grid);
        check_cuda(cudaGetLastError());
        return {dw, db, dx};
    }
    return {dw, db};
}

std::pair<DeviceArray, DeviceArray> pool_relu(const DeviceArray& x) {
    const auto& s = x.shape();
    require(s.size() == 4 && s[1] % 2 == 0 && s[2] % 2 == 0,
            "pool requires NHWC with even spatial dimensions");
    DeviceArray y({s[0], s[1] / 2, s[2] / 2, s[3]});
    DeviceArray mask(y.shape());
    max_relu_forward<<<blocks(y.size()), threads>>>(x.data(), y.data(), mask.data(), y.size(),
                                                     s[1], s[2], s[3]);
    check_cuda(cudaGetLastError());
    return {y, mask};
}

DeviceArray pool_relu_backward(const DeviceArray& mask, const DeviceArray& dy) {
    const auto& s = mask.shape();
    require(s.size() == 4 && s == dy.shape(), "pool gradient and mask shapes must match");
    DeviceArray dx({s[0], s[1] * 2, s[2] * 2, s[3]});
    max_relu_gradient<<<blocks(dy.size()), threads>>>(mask.data(), dy.data(), dx.data(),
                                                      dy.size(), s[1] * 2, s[2] * 2, s[3]);
    check_cuda(cudaGetLastError());
    return dx;
}

DeviceArray add(const DeviceArray& left, const DeviceArray& right) {
    require(left.shape() == right.shape(), "gradient shapes must match");
    DeviceArray result(left.shape());
    add_arrays<<<blocks(result.size()), threads>>>(left.data(), right.data(), result.data(),
                                                   result.size());
    check_cuda(cudaGetLastError());
    return result;
}

DeviceArray gelu(const DeviceArray& input) {
    DeviceArray result(input.shape());
    gelu_forward<<<blocks(input.size()), threads>>>(input.data(), result.data(), input.size());
    check_cuda(cudaGetLastError());
    return result;
}

DeviceArray zeros(std::vector<int> shape) {
    DeviceArray result(std::move(shape));
    check_cuda(cudaMemsetAsync(result.data(), 0, size_t(result.size()) * sizeof(float)));
    return result;
}

std::vector<DeviceArray> norm_gelu(const DeviceArray& x, const DeviceArray& scale,
                                   const DeviceArray& offset, DeviceArray& running_mean,
                                   DeviceArray& running_var, bool training) {
    require(x.shape().size() == 4, "batch norm requires NHWC");
    int c = x.shape()[3];
    std::vector<int> channel_shape{c};
    require(scale.shape() == channel_shape && offset.shape() == channel_shape &&
            running_mean.shape() == channel_shape && running_var.shape() == channel_shape,
            "batch norm channel mismatch");
    DeviceArray y(x.shape());
    if (!training) {
        norm_forward<<<blocks(x.size()), threads>>>(
            x.data(), scale.data(), offset.data(), running_mean.data(), running_var.data(),
            false, nullptr, y.data(), x.size(), c);
        check_cuda(cudaGetLastError());
        return {y};
    }
    int rows = x.size() / c;
    int chunks = blocks(rows, bias_rows);
    DeviceArray sums({chunks, c});
    DeviceArray squares({chunks, c});
    DeviceArray mean(channel_shape);
    DeviceArray inv(channel_shape);
    DeviceArray xhat(x.shape());
    norm_partial<false><<<dim3(blocks(c, 32), chunks), dim3(32, 8)>>>(
        x.data(), nullptr, nullptr, nullptr, nullptr, sums.data(), squares.data(), rows, c);
    check_cuda(cudaGetLastError());
    batch_stats<<<blocks(c), threads>>>(
        sums.data(), squares.data(), mean.data(), inv.data(),
        running_mean.data(), running_var.data(), rows, chunks, c);
    check_cuda(cudaGetLastError());
    norm_forward<<<blocks(x.size()), threads>>>(
        x.data(), scale.data(), offset.data(), mean.data(), inv.data(),
        true, xhat.data(), y.data(), x.size(), c);
    check_cuda(cudaGetLastError());
    return {y, xhat, inv};
}

std::vector<DeviceArray> norm_gelu_backward(const DeviceArray& dy, const DeviceArray& xhat,
                                            const DeviceArray& inv, const DeviceArray& scale,
                                            const DeviceArray& offset) {
    require(xhat.shape().size() == 4 && dy.shape() == xhat.shape(), "invalid norm gradient");
    int c = xhat.shape()[3];
    std::vector<int> channel_shape{c};
    require(inv.shape() == channel_shape && scale.shape() == channel_shape &&
            offset.shape() == channel_shape, "norm gradient channel mismatch");
    int rows = xhat.size() / c;
    int chunks = blocks(rows, bias_rows);
    DeviceArray part_offset({chunks, c});
    DeviceArray part_scale({chunks, c});
    DeviceArray dz(xhat.shape());
    DeviceArray dx(xhat.shape());
    DeviceArray dscale(channel_shape);
    DeviceArray doffset(channel_shape);
    norm_partial<true><<<dim3(blocks(c, 32), chunks), dim3(32, 8)>>>(
        xhat.data(), dy.data(), scale.data(), offset.data(), dz.data(),
        part_offset.data(), part_scale.data(), rows, c);
    check_cuda(cudaGetLastError());
    bias_finish<<<blocks(c), threads>>>(part_offset.data(), doffset.data(), chunks, c);
    check_cuda(cudaGetLastError());
    bias_finish<<<blocks(c), threads>>>(part_scale.data(), dscale.data(), chunks, c);
    check_cuda(cudaGetLastError());
    norm_backward<<<blocks(dy.size()), threads>>>(
        dz.data(), xhat.data(), inv.data(), scale.data(), dscale.data(), doffset.data(),
        dx.data(), dy.size(), rows, c);
    check_cuda(cudaGetLastError());
    return {dx, dscale, doffset};
}

void adamw_update(DeviceArray& weight, DeviceArray& first, DeviceArray& second,
                  const DeviceArray& gradient, float lr, float first_correction,
                  float second_correction, float decay) {
    require(weight.shape() == gradient.shape() && weight.shape() == first.shape() &&
            weight.shape() == second.shape(), "AdamW state shape mismatch");
    adamw_kernel<<<blocks(weight.size()), threads>>>(
        weight.data(), first.data(), second.data(), gradient.data(), weight.size(),
        lr, first_correction, second_correction, decay);
    check_cuda(cudaGetLastError());
}

void ema_update(DeviceArray& average, const DeviceArray& value, float decay) {
    require(average.shape() == value.shape(), "EMA state shape mismatch");
    ema_kernel<<<blocks(value.size()), threads>>>(average.data(), value.data(), value.size(), decay);
    check_cuda(cudaGetLastError());
}

void synchronize() {
    check_cuda(cudaStreamSynchronize(nullptr));
}

std::string device_name() {
    cudaDeviceProp properties;
    int device = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaGetDeviceProperties(&properties, device));
    return properties.name;
}
