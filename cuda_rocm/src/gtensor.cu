#include "gtensor.cuh"

// voodoo magic right under ts
#define CUBLAS_CHECK(call) do { cublasStatus_t s_ = (call); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    printf("%s:%d cuBLAS error %d\n", __FILE__, __LINE__, (int) s_); exit(EXIT_FAILURE); } } while (0)

namespace gnn
{
    // non-Tensor functions
    void cuda_check(cudaError_t err, const char* file, int line)
    {
        if (err != cudaSuccess)
        {
            printf("%s:%d CUDA Error: %s\n", file, line, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
    }

    void set_seed(std::uint64_t seed)
    {
        tensor_rand_seed = seed;
    }

    static cublasHandle_t cublas_handle()
    {
        static cublasHandle_t h {};
        if (!h)
        {
            CUBLAS_CHECK(cublasCreate(&h));
            atexit([] { cublasDestroy(cublas_handle()); });
        }
        return h;
    }

    static float* scratch(int slot, size_t n)
    {
        static float* buf[3] {};
        static size_t cap[3] {};
        if (cap[slot] < n)
        {
            if (buf[slot]) cudaFree(buf[slot]);
            CUDA_CHECK(cudaMalloc((void**)&buf[slot], n * sizeof(float)));
            cap[slot] = n;
        }
        return buf[slot];
    }

    namespace kernels
    {
        __global__ void copy_from(float* es, float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx {}, s_idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];
                d_idx += c * kti.strides_[j];
                s_idx += c * src_kti.strides_[j];
            }
            es[d_idx] = src_es[s_idx];
        }

        __global__ void fill(float* es, KernelTensorInfo kti, size_t count, float n)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = n;
        }

        __global__ void rand(float* es, KernelTensorInfo kti,
                size_t count, std::uint64_t seed, float low, float high)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            size_t i2 {i};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = rand_float(seed, i2) * (high - low) + low;
        }

        __global__ void pad(float* es, float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti,
                size_t count, unsigned int p_size, float p_num)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx {}, src_idx {};
            bool inside {true};

            for (size_t j {}; j < kti.dims_; ++j)
            {
                unsigned int c {(unsigned int) (i % kti.shape_[j])};
                i /= kti.shape_[j];

                d_idx += (size_t) c * kti.strides_[j];

                unsigned int p_append {j < 2 ? p_size : 0};
                if (c < p_append || c >= p_append + src_kti.shape_[j])
                    inside = false;
                else
                    src_idx += (size_t) (c - p_append) * src_kti.strides_[j];
            }

            es[d_idx] = inside ? src_es[src_idx] : p_num;
        }

        __global__ void random_shift(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo s_kti,
                size_t count, unsigned int p, std::uint64_t seed)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx {}, x {}, y {}, c {}, n {};
            for (size_t j {}; j < 4; ++j)
            {
                size_t v {i % kti.shape_[j]};
                i /= kti.shape_[j];
                d_idx += v * kti.strides_[j];
                if (j == 0) x = v; else if (j == 1) y = v; else if (j == 2) c = v; else n = v;
            }

            int dx {(int) (rand_float(seed ^ 0x9e3779b97f4a7c15ULL, 2 * n) * (2 * p + 1)) - (int) p};
            int dy {(int) (rand_float(seed ^ 0x9e3779b97f4a7c15ULL, 2 * n + 1) * (2 * p + 1)) - (int) p};

            int sx {(int) x + dx}, sy {(int) y + dy};
            bool inside {sx >= 0 && sy >= 0 && sx < (int) kti.shape_[0] && sy < (int) kti.shape_[1]};

            es[d_idx] = inside ? src_es[sx * s_kti.strides_[0] + sy * s_kti.strides_[1]
                                    + c * s_kti.strides_[2] + n * s_kti.strides_[3]] : 0.0f;
        }

        __global__ void cutout(float* es, KernelTensorInfo kti, size_t count,
                unsigned int len, std::uint64_t seed)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {}, x {}, y {}, n {};
            for (size_t j {}; j < 4; ++j)
            {
                size_t v {i % kti.shape_[j]};
                i /= kti.shape_[j];
                idx += v * kti.strides_[j];
                if (j == 0) x = v; else if (j == 1) y = v; else if (j == 3) n = v;
            }

            int cx {(int) (rand_float(seed ^ 0xbf58476d1ce4e5b9ULL, 2 * n) * kti.shape_[0])};
            int cy {(int) (rand_float(seed ^ 0xbf58476d1ce4e5b9ULL, 2 * n + 1) * kti.shape_[1])};
            int x0 {cx - (int) len / 2}, y0 {cy - (int) len / 2};

            if ((int) x >= x0 && (int) x < x0 + (int) len && (int) y >= y0 && (int) y < y0 + (int) len)
                es[idx] = 0.0f;
        }

        __global__ void sgd(float* es, float* g_es, KernelTensorInfo kti,
                size_t count, float rate, float wd)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] -= rate * (g_es[idx] + wd * es[idx]);
        }

        __global__ void momentum(float* es, float* g_es, float* v_es,
                KernelTensorInfo kti, size_t count, float rate, float wd)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            float v {0.9f * v_es[idx] + g_es[idx] + wd * es[idx]};
            v_es[idx] = v;
            es[idx] -= rate * v;
        }

        __global__ void adam(float* es, float* g_es, float* m1_es, float* m2_es,
                KernelTensorInfo kti, size_t count, float b1, float b2, float c1, float c2,
                float rate, float eps, float wd)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            float grad {g_es[idx]};
            float a {b1 * m1_es[idx] + (1.0f - b1) * grad};
            float b {b2 * m2_es[idx] + (1.0f - b2) * grad * grad};
            m1_es[idx] = a; m2_es[idx] = b;
            es[idx] *= (1.0f - rate * wd);
            es[idx] -= rate * ((a / c1) / (sqrtf(b / c2) + eps));
        }

        __device__ __forceinline__ void group_pool(size_t i, const KernelTensorInfo& kti,
                const KernelTensorInfo& src_kti, size_t sx, size_t sy, size_t& d_idx, size_t& sbase)
        {
            d_idx = 0; sbase = 0;
            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];
                d_idx += c * kti.strides_[j];

                size_t step {j == 0 ? sx : (j == 1 ? sy : 1)};
                sbase += c * step * src_kti.strides_[j];
            }
        }

        __global__ void max_pool(float* es, float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx, sbase;
            group_pool(i, kti, src_kti, sx, sy, d_idx, sbase);

            float b {src_es[sbase]};
            for (unsigned int y {}; y < fy; ++y)
                for(unsigned int x {}; x < fx; ++x)
                    b = fmaxf(b, src_es[sbase + y * src_kti.strides_[1] + x * src_kti.strides_[0]]);

            es[d_idx] = b;
        }

        __global__ void avg_pool(float* es, float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx, sbase;
            group_pool(i, kti, src_kti, sx, sy, d_idx, sbase);

            float s {};
            for (unsigned int y {}; y < fy; ++y)
                for(unsigned int x {}; x < fx; ++x)
                    s += src_es[sbase + y * src_kti.strides_[1] + x * src_kti.strides_[0]];

            es[d_idx] = s / (float) (fx * fy);
        }

        __global__ void sum_bias(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t c {i % kti.shape_[0]};
            size_t r {i / kti.shape_[0]};

            es[c * kti.strides_[0] + r * kti.strides_[1]] += other_es[c * other_kti.strides_[0]];
        }

        __global__ void sum_collapse(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= other_kti.shape_[0]) return;

            float s {};
            for (size_t j {}; j < other_kti.shape_[1]; ++j)
                s += other_es[i * other_kti.strides_[0] + j * other_kti.strides_[1]];

            es[i * kti.strides_[0]] = s;
        }

        __global__ void sum(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx {}, o_idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];
                d_idx += c * kti.strides_[j];
                o_idx += c * other_kti.strides_[j];
            }
            es[d_idx] += other_es[o_idx];
        }

        // 1024 is the max for a thread per block and 32^2 = 1024
        constexpr unsigned int TILE {32};

        __global__ void dot_naive(float* c_es, float* a_es, const float* b_es,
                unsigned int m, unsigned int n, unsigned int k,
                unsigned int ci, unsigned int cj,
                unsigned int ai, unsigned int ak,
                unsigned int bj, unsigned int bk)
        {
            __shared__ float As[TILE][TILE];
            __shared__ float Bs[TILE][TILE];

            unsigned int i {blockIdx.x * TILE + threadIdx.x};
            unsigned int j {blockIdx.y * TILE + threadIdx.y};
            float res {};

            for (unsigned int t {}; t < k; t += TILE)
            {
                unsigned int ka {t + threadIdx.y};
                unsigned int kb {t + threadIdx.x};

                As[threadIdx.y][threadIdx.x] = (i < m && ka < k) ? a_es[i * ai + ka * ak] : 0.f;
                Bs[threadIdx.y][threadIdx.x] = (kb < k && j < n) ? b_es[kb * bk + j * bj] : 0.f;
                __syncthreads();

                for (unsigned int u {}; u < TILE; ++u)
                    res += As[u][threadIdx.x] * Bs[threadIdx.y][u];
                __syncthreads();
            }

            if (i < m && j < n)
                c_es[i * ci + j * cj] = res;
        }

        __global__ void sig(float* es, KernelTensorInfo kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = 1.f / (1.f + expf(-es[idx]));
        }

        __global__ void tanh(float* es, KernelTensorInfo kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = tanhf(es[idx]);
        }

        __global__ void relu(float* es, KernelTensorInfo kti, size_t count)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = fmaxf(es[idx], 0.f);
        }

        __global__ void leaky_relu(float* es, KernelTensorInfo kti, size_t count, float slope)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = fmaxf(es[idx], slope * es[idx]);
        }

        __global__ void elu(float* es, KernelTensorInfo kti, size_t count, float alpha)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                idx += (i % kti.shape_[j]) * kti.strides_[j];
                i /= kti.shape_[j];
            }
            es[idx] = es[idx] > 0.f ? es[idx] : alpha * (expf(es[idx]) - 1.f);
        }

        __global__ void softmax(float* es, KernelTensorInfo kti)
        {
            size_t s {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (s >= kti.shape_[1]) return;

            float* col {es + s * kti.strides_[1]};
            size_t n {kti.shape_[0]};
            size_t st {kti.strides_[0]};

            float mx {col[0]};
            for (size_t j {1}; j < n; ++j)
                mx = fmaxf(mx, col[j * st]);

            float sum {};
            for (size_t j {}; j < n; ++j)
            {
                col[j * st] = expf(col[j * st] - mx);
                sum += col[j * st];
            }

            for (size_t j {}; j < n; ++j)
                col[j * st] /= sum;
        }
        __global__ void im2col(const float* in, float* col,
                unsigned KX, unsigned KY, unsigned CI, unsigned IW, unsigned IH,
                unsigned OW, unsigned OH, unsigned stride, unsigned total)
        {
            unsigned i {blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= total) return;

            unsigned K {KX * KY * CI};
            unsigned k {i % K}, p {i / K};
            unsigned kx {k % KX}; k /= KX;
            unsigned ky {k % KY}; unsigned ci {k / KY};
            unsigned ox {p % OW}; p /= OW;
            unsigned oy {p % OH}; unsigned n {p / OH};

            col[i] = in[((n * CI + ci) * IH + oy * stride + ky) * IW + ox * stride + kx];
        }

        __global__ void col2im(const float* dcol, float* gin,
                unsigned KX, unsigned KY, unsigned CI, unsigned IW, unsigned IH,
                unsigned OW, unsigned OH, unsigned stride, unsigned total)
        {
            unsigned i {blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= total) return;

            unsigned K {KX * KY * CI};
            unsigned k {i % K}, p {i / K};
            unsigned kx {k % KX}; k /= KX;
            unsigned ky {k % KY}; unsigned ci {k / KY};
            unsigned ox {p % OW}; p /= OW;
            unsigned oy {p % OH}; unsigned n {p / OH};

            atomicAdd(&gin[((n * CI + ci) * IH + oy * stride + ky) * IW + ox * stride + kx], dcol[i]);
        }

        __global__ void conv_permute(const float* delta, float* dperm,
                unsigned OHW, unsigned CO, unsigned P)
        {
            unsigned i {blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= P * CO) return;

            unsigned pall {i % P}, co {i / P};
            unsigned n {pall / OHW}, pn {pall % OHW};
            dperm[i] = delta[pn + OHW * (co + CO * n)];
        }

        __global__ void conv_unpermute_bias(const float* tmp, const float* b, float* out,
                unsigned OHW, unsigned CO, unsigned P)
        {
            unsigned i {blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= P * CO) return;

            unsigned pall {i % P}, co {i / P};
            unsigned n {pall / OHW}, pn {pall % OHW};
            out[pn + OHW * (co + CO * n)] = tmp[i] + b[co];
        }

        __global__ void conv_naive(float* es, const float* in_es, const float* w_es, const float* b_es,
                KernelTensorInfo kti, KernelTensorInfo in_kti,
                KernelTensorInfo w_kti, KernelTensorInfo b_kti,
                size_t count, unsigned int stride)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t ox {i % kti.shape_[0]}; i /= kti.shape_[0];
            size_t oy {i % kti.shape_[1]}; i /= kti.shape_[1];
            size_t co {i % kti.shape_[2]}; i /= kti.shape_[2];
            size_t n {i};

            float s {b_es[co * b_kti.strides_[0]]};
            for (size_t ci {}; ci < w_kti.shape_[2]; ++ci)
                for (size_t ky {}; ky < w_kti.shape_[1]; ++ky)
                    for (size_t kx {}; kx < w_kti.shape_[0]; ++kx)
                    {
                        size_t in_idx {(ox * stride + kx) * in_kti.strides_[0] + (oy * stride + ky) * in_kti.strides_[1]
                                    + ci * in_kti.strides_[2] + n  * in_kti.strides_[3]};
                        size_t w_idx {kx * w_kti.strides_[0] + ky * w_kti.strides_[1]
                                    + ci * w_kti.strides_[2] + co * w_kti.strides_[3]};
                        s += in_es[in_idx] * w_es[w_idx];
                    }

            es[ox * kti.strides_[0] + oy * kti.strides_[1] + co * kti.strides_[2] + n * kti.strides_[3]] = s;
        }

        //lil note that this isn't changing cus of what nsys said
        __global__ void conv_grad_b(float* gb_es, const float* d_es,
                KernelTensorInfo gb_kti, KernelTensorInfo d_kti)
        {
            __shared__ float sd[256];

            size_t co {blockIdx.x};
            size_t ow {d_kti.shape_[0]}, oh {d_kti.shape_[1]};
            size_t total {ow * oh * d_kti.shape_[3]};

            float s {};
            size_t stride_t {(size_t) blockDim.x * gridDim.y};
            for (size_t t {(size_t) blockIdx.y * blockDim.x + threadIdx.x}; t < total; t += stride_t)
            {
                size_t ox {t % ow};
                size_t r {t / ow};
                size_t oy {r % oh};
                size_t n {r / oh};
                s += d_es[ox * d_kti.strides_[0] + oy * d_kti.strides_[1]
                        + co * d_kti.strides_[2] + n * d_kti.strides_[3]];
            }

            sd[threadIdx.x] = s;
            __syncthreads();
            for (size_t k {blockDim.x / 2}; k > 0; k >>= 1)
            {
                if (threadIdx.x < k) sd[threadIdx.x] += sd[threadIdx.x + k];
                __syncthreads();
            }

            if (threadIdx.x == 0)
                atomicAdd(&gb_es[co * gb_kti.strides_[0]], sd[0]);
        }

        __global__ void conv_grad_w_naive(float* gw_es, const float* in_es, const float* d_es,
                KernelTensorInfo kti, KernelTensorInfo in_kti, KernelTensorInfo d_kti,
                size_t count, unsigned int stride)
        {
            __shared__ float sd[256];

            size_t w {blockIdx.x};
            size_t kx {w % kti.shape_[0]}; w /= kti.shape_[0];
            size_t ky {w % kti.shape_[1]}; w /= kti.shape_[1];
            size_t ci {w % kti.shape_[2]}; w /= kti.shape_[2];
            size_t co {w};

            size_t ow {d_kti.shape_[0]}, oh {d_kti.shape_[1]};
            size_t total {ow * oh * d_kti.shape_[3]};

            float s {};
            size_t stride_t {(size_t) blockDim.x * gridDim.y};
            for (size_t t {(size_t) blockIdx.y * blockDim.x + threadIdx.x}; t < total; t += stride_t)
            {
                size_t ox {t % ow};
                size_t r {t / ow};
                size_t oy {r % oh};
                size_t n {r / oh};

                float d {d_es[ox * d_kti.strides_[0] + oy * d_kti.strides_[1]
                            + co * d_kti.strides_[2] + n * d_kti.strides_[3]]};
                float x {in_es[(ox * stride + kx) * in_kti.strides_[0]
                            + (oy * stride + ky) * in_kti.strides_[1]
                            + ci * in_kti.strides_[2] + n * in_kti.strides_[3]]};
                s += d * x;
            }

            sd[threadIdx.x] = s;
            __syncthreads();
            for (size_t k {blockDim.x / 2}; k > 0; k >>= 1)
            {
                if (threadIdx.x < k) sd[threadIdx.x] += sd[threadIdx.x + k];
                __syncthreads();
            }

            if (threadIdx.x == 0)
                atomicAdd(&gw_es[kx * kti.strides_[0] + ky * kti.strides_[1]
                        + ci * kti.strides_[2] + co * kti.strides_[3]], sd[0]);
        }

        __global__ void conv_grad_in_naive(float* gin_es, const float* d_es, const float* w_es,
                KernelTensorInfo kti, KernelTensorInfo d_kti, KernelTensorInfo w_kti,
                size_t count, unsigned int stride)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t x  {i % kti.shape_[0]}; i /= kti.shape_[0];
            size_t y  {i % kti.shape_[1]}; i /= kti.shape_[1];
            size_t ci {i % kti.shape_[2]}; i /= kti.shape_[2];
            size_t n  {i};

            float s {};
            for (size_t co {}; co < w_kti.shape_[3]; ++co)
                for (size_t ky {}; ky < w_kti.shape_[1]; ++ky)
                    for (size_t kx {}; kx < w_kti.shape_[0]; ++kx)
                    {
                        if (x < kx || y < ky) continue;
                        size_t tx {x - kx}, ty {y - ky};
                        if (tx % stride != 0 || ty % stride != 0) continue;

                        size_t ox {tx / stride}, oy {ty / stride};
                        if (ox >= d_kti.shape_[0] || oy >= d_kti.shape_[1]) continue;

                        s += d_es[ox * d_kti.strides_[0] + oy * d_kti.strides_[1]
                                + co * d_kti.strides_[2] + n * d_kti.strides_[3]]
                        * w_es[kx * w_kti.strides_[0] + ky * w_kti.strides_[1]
                                + ci * w_kti.strides_[2] + co * w_kti.strides_[3]];
                    }

            gin_es[x * kti.strides_[0] + y * kti.strides_[1]
                + ci * kti.strides_[2] + n * kti.strides_[3]] = s;
        }

        __global__ void max_pool_grad(float* gin_es, const float* src_es, const float* d_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, KernelTensorInfo d_kti,
                size_t count, size_t fx, size_t fy, size_t sx, size_t sy)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t d_idx {}, s_base {}, g_base {};
            for (size_t j {}; j < d_kti.dims_; ++j)
            {
                size_t c {i % d_kti.shape_[j]};
                i /= d_kti.shape_[j];
                d_idx += c * d_kti.strides_[j];
                size_t step {j == 0 ? sx : (j == 1 ? sy : 1)};
                s_base += c * step * src_kti.strides_[j];
                g_base += c * step * kti.strides_[j];
            }

            size_t bx {}, by {};
            float best {src_es[s_base]};
            for (size_t wy {}; wy < fy; ++wy)
                for (size_t wx {}; wx < fx; ++wx)
                {
                    float v {src_es[s_base + wy * src_kti.strides_[1] + wx * src_kti.strides_[0]]};
                    if (v > best) { best = v; bx = wx; by = wy; }
                }

            atomicAdd(&gin_es[g_base + by * kti.strides_[1] + bx * kti.strides_[0]], d_es[d_idx]);
        }

        __global__ void avg_pool_grad(float* gin_es, const float* d_es,
                KernelTensorInfo kti, KernelTensorInfo d_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t x {}, y {}, gidx {}, extra {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];
                gidx += c * kti.strides_[j];
                if (j == 0) x = c;
                else if (j == 1) y = c;
                else extra += c * d_kti.strides_[j];
            }

            float s {};
            for (size_t ky {}; ky < fy; ++ky)
                for (size_t kx {}; kx < fx; ++kx)
                {
                    if (x < kx || y < ky) continue;
                    size_t tx {x - kx}, ty {y - ky};
                    if (tx % sx != 0 || ty % sy != 0) continue;

                    size_t ox {tx / sx}, oy {ty / sy};
                    if (ox >= d_kti.shape_[0] || oy >= d_kti.shape_[1]) continue;

                    s += d_es[ox * d_kti.strides_[0] + oy * d_kti.strides_[1] + extra];
                }

            gin_es[gidx] = s / (float) (fx * fy);
        }

        __global__ void dropout(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti,
                size_t count, float p, std::uint64_t seed)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t li {i}, d_idx {}, s_idx {};
            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];
                d_idx += c * kti.strides_[j];
                s_idx += c * src_kti.strides_[j];
            }
            es[d_idx] = rand_float(seed, li) < p ? 0.0f : src_es[s_idx] / (1.0f - p);
        }

        __global__ void bn_apply(float* y, const float* x, const float* gamma, const float* beta,
                const float* mean, const float* var, unsigned int C, unsigned int S,
                size_t count, float eps)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            unsigned int c {(unsigned int) ((i / S) % C)};
            y[i] = gamma[c] * (x[i] - mean[c]) * rsqrtf(var[c] + eps) + beta[c];
        }

        __device__ __forceinline__ float block_sum(float v, float* sd)
        {
            sd[threadIdx.x] = v;
            __syncthreads();
            for (unsigned int s {blockDim.x / 2}; s > 0; s >>= 1)
            {
                if (threadIdx.x < s) sd[threadIdx.x] += sd[threadIdx.x + s];
                __syncthreads();
            }
            float r {sd[0]};
            __syncthreads();
            return r;
        }

        __global__ void bn_stats(const float* x, float* mean, float* var, float* rmean, float* rvar,
                unsigned int C, unsigned int S, unsigned int N, float momentum)
        {
            __shared__ float sd[256];
            unsigned int c {blockIdx.x};
            unsigned int M {S * N};

            float s {};
            for (unsigned int m {threadIdx.x}; m < M; m += blockDim.x)
                s += x[(m % S) + S * (c + C * (m / S))];
            float mu {block_sum(s, sd) / (float) M};

            float q {};
            for (unsigned int m {threadIdx.x}; m < M; m += blockDim.x)
            {
                float d {x[(m % S) + S * (c + C * (m / S))] - mu};
                q += d * d;
            }
            float v {block_sum(q, sd) / (float) M};

            if (threadIdx.x == 0)
            {
                mean[c] = mu;
                var[c] = v;
                rmean[c] = (1.0f - momentum) * rmean[c] + momentum * mu;
                rvar[c] = (1.0f - momentum) * rvar[c] + momentum * v;
            }
        }

        __global__ void bn_grad_params(float* ggamma, float* gbeta, const float* x, const float* dy,
                const float* mean, const float* var, unsigned int C, unsigned int S, unsigned int N, float eps)
        {
            __shared__ float sd[256];
            unsigned int c {blockIdx.x};
            unsigned int M {S * N};
            float mu {mean[c]}, istd {rsqrtf(var[c] + eps)};

            float sg {}, sb {};
            for (unsigned int m {threadIdx.x}; m < M; m += blockDim.x)
            {
                unsigned int idx {(m % S) + S * (c + C * (m / S))};
                sg += dy[idx] * (x[idx] - mu) * istd;
                sb += dy[idx];
            }
            float dg {block_sum(sg, sd)};
            float db {block_sum(sb, sd)};

            if (threadIdx.x == 0) { ggamma[c] = dg; gbeta[c] = db; }
        }

        __global__ void bn_grad_in(float* dx, const float* dy, const float* x, const float* gamma,
                const float* ggamma, const float* gbeta, const float* mean, const float* var,
                unsigned int C, unsigned int S, size_t count, float M, float eps)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            unsigned int c {(unsigned int) ((i / S) % C)};
            float istd {rsqrtf(var[c] + eps)};
            float xh {(x[i] - mean[c]) * istd};
            dx[i] = gamma[c] * istd / M * (M * dy[i] - gbeta[c] - xh * ggamma[c]);
        }

        __global__ void flip_h(float* es, KernelTensorInfo kti, size_t count, std::uint64_t seed)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t w {kti.shape_[0]};
            size_t x {i % (w / 2)}; i /= (w / 2);
            size_t y {i % kti.shape_[1]}; i /= kti.shape_[1];
            size_t c {i % kti.shape_[2]};
            size_t n {i / kti.shape_[2]};

            //doesn't flip vvv
            if (rand_float(seed, n) < 0.5f) return;

            size_t base {y * kti.strides_[1] + c * kti.strides_[2] + n * kti.strides_[3]};
            size_t l {base + x * kti.strides_[0]};
            size_t r {base + (w - 1 - x) * kti.strides_[0]};

            float t {es[l]};
            es[l] = es[r];
            es[r] = t;
        }
    } // namespace kernels

    // constructors + ro5

    Tensor::~Tensor()
    {
        if (owns_) cudaFree(es_);
    }

    Tensor::Tensor(const Tensor& other) :
        dims_(other.dims_), count_(other.count_), es_(nullptr)
    {
        if (count_ == 0) return;

        for (size_t i {}; i < dims_; ++i)
            shape_[i] = other.shape_[i];

        strides_[0] = 1;
        for (size_t i {}; ++i < dims_;)
            strides_[i] = strides_[i - 1] * shape_[i - 1];

        CUDA_CHECK(cudaMalloc((void**)&es_, count_ * sizeof(float)));
        copy_from(other);
    }

    Tensor::Tensor(Tensor&& other) noexcept :
        owns_(other.owns_), dims_(other.dims_), count_(other.count_), es_(other.es_)
    {
        for (size_t i {}; i < max_dims; ++i)
        {
            shape_[i] = other.shape_[i];
            strides_[i] = other.strides_[i];
        }
        other.es_ = nullptr; other.dims_ = 0; other.count_ = 0; other.owns_ = true;
    }

    Tensor& Tensor::operator=(const Tensor& other)
    {
        if (this != &other) *this = Tensor(other);
        return *this;
    }

    Tensor& Tensor::operator=(Tensor&& other) noexcept
    {
        if (this != &other)
        {
            if (owns_) cudaFree(es_);

            dims_ = other.dims_;
            count_ = other.count_;
            es_ = other.es_;
            owns_ = other.owns_;

            for (size_t i {}; i < max_dims; ++i)
            {
                shape_[i] = other.shape_[i];
                strides_[i] = other.strides_[i];
            }

            other.es_ = nullptr; other.dims_ = 0; other.count_ = 0; other.owns_ = true;
        }

        return *this;
    }

    Tensor::Tensor(const unsigned int* shape, size_t n_dims) :
        dims_(n_dims), count_(1), es_(nullptr)
    {
        GNN_ASSERT(n_dims > 0 && n_dims <= max_dims);

        for (size_t i {}; i < n_dims; ++i)
        {
            shape_[i] = shape[i];
            count_ *= shape[i];
        }

        strides_[0] = 1;
        for (size_t j {}; ++j < n_dims;)
            strides_[j] = strides_[j - 1] * shape_[j - 1];

        CUDA_CHECK(cudaMalloc((void**)&es_, count_ * sizeof(float)));
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims) :
        Tensor(dims.begin(), dims.size()) {}

    Tensor::Tensor(std::initializer_list<unsigned int> dims, std::initializer_list<float> data) :
        Tensor(dims)
    {
        GNN_ASSERT(data.size() == count_);
        CUDA_CHECK(cudaMemcpy(es_, data.begin(), count_ * sizeof(float), cudaMemcpyHostToDevice));
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims, const float* host_data) :
        Tensor(dims)
    {
        CUDA_CHECK(cudaMemcpy(es_, host_data, count_ * sizeof(float), cudaMemcpyHostToDevice));
    }

    // public impl

    bool Tensor::is_contiguous() const
    {
        size_t expected {1};
        for (size_t i {}; i < dims_; ++i)
        {
            if (shape_[i] > 1 && strides_[i] != expected) return false;
            expected *= shape_[i];
        }
        return true;
    }

    void Tensor::same_structure(const Tensor& other) const
    {
        GNN_ASSERT(dims_ == other.dims_);
        for (size_t i {}; i < dims_; ++i)
        {
            GNN_ASSERT(shape_[i] == other.shape_[i]);
            GNN_ASSERT(strides_[i] == other.strides_[i]);
        }
    }

    Tensor Tensor::reshape(std::initializer_list<unsigned int> dims) const
    {
        GNN_ASSERT(is_contiguous());
        GNN_ASSERT(dims.size() > 0 && dims.size() <= max_dims);

        Tensor t;
        t.owns_ = false;
        t.es_ = es_;
        t.dims_ = dims.size();
        t.count_ = 1;

        size_t i {};
        for (unsigned int d : dims)
        {
            t.shape_[i++] = d;
            t.count_ *= d;
        }
        GNN_ASSERT(t.count_ == count_);

        t.strides_[0] = 1;
        for (size_t j {}; ++j < t.dims_;)
            t.strides_[j] = t.strides_[j - 1] * t.shape_[j - 1];
        return t;
    }

    Tensor Tensor::slice(unsigned int dim, unsigned int start, unsigned int len) const
    {
        GNN_ASSERT(dim < dims_ && len > 0 && start + len <= shape_[dim]);

        Tensor t;
        t.owns_ = false;
        t.dims_ = dims_;
        t.es_ = es_ + start * strides_[dim];
        t.count_ = count_ / shape_[dim] * len;

        for (size_t i {}; i < dims_; ++i)
        {
            t.shape_[i] = shape_[i];
            t.strides_[i] = strides_[i];
        }

        t.shape_[dim] = len;
        return t;
    }
    Tensor& Tensor::copy_from(const Tensor& src)
    {
        GNN_ASSERT(dims_ == src.dims_);
        for (size_t i {}; i < dims_; ++i)
            GNN_ASSERT(shape_[i] == src.shape_[i]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::copy_from<<<blocks, threads>>>(es_, src.es_, kernel_info(),
                src.kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::fill(float n)
    {
        KernelTensorInfo kti {kernel_info()};

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::fill<<<blocks, threads>>>(es_, kti, count_, n);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::rand(float low, float high)
    {
        KernelTensorInfo kti {kernel_info()};

        std::uint64_t seed {++tensor_rand_seed};
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::rand<<<blocks, threads>>>(es_, kti, count_, seed, low, high);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::pad(const Tensor& src, float p_num, unsigned int p_size)
    {
        GNN_ASSERT(dims_ == src.dims_ && dims_ >= 2);
        for (size_t j {}; j < dims_; ++j)
            GNN_ASSERT(shape_[j] == src.shape_[j] + (j < 2 ? 2 * p_size : 0));

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::pad<<<blocks, threads>>>(es_, src.es_, kernel_info(), src.kernel_info(), count_, p_size, p_num);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::random_shift(const Tensor& src, unsigned int p)
    {
        GNN_ASSERT(dims_ == 4 && src.dims_ == 4);
        for (size_t i {}; i < 4; ++i)
            GNN_ASSERT(shape_[i] == src.shape_[i]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::random_shift<<<blocks, threads>>>(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, p, ++tensor_rand_seed);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::cutout(unsigned int len)
    {
        GNN_ASSERT(dims_ == 4);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::cutout<<<blocks, threads>>>(es_, kernel_info(), count_, len, ++tensor_rand_seed);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::sgd(const Tensor& g, float rate, float wd)
    {
        same_structure(g);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::sgd<<<blocks, threads>>>(es_, g.es_, kernel_info(), count_, rate, wd);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::momentum(const Tensor& g, Tensor& v, float rate, float wd)
    {
        same_structure(g);
        same_structure(v);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::momentum<<<blocks, threads>>>(es_, g.es_, v.es_, kernel_info(), count_, rate, wd);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::adam(const Tensor& g, Tensor& m1, Tensor& m2,
            size_t t, float b1, float b2, float rate, float eps, float wd)
    {
        GNN_ASSERT(t > 0);
        same_structure(g);
        same_structure(m1);
        same_structure(m2);

        float c1 {1.0f - powf(b1, (float) t)};
        float c2 {1.0f - powf(b2, (float) t)};

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::adam<<<blocks, threads>>>(es_, g.es_, m1.es_, m2.es_, kernel_info(),
                count_, b1, b2, c1, c2, rate, eps, wd);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::max_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_ASSERT(dims_ == src.dims_ && dims_ >= 2);
        GNN_ASSERT(sx > 0 && sy > 0 && fx > 0 && fy > 0);
        GNN_ASSERT(src.shape_[0] >= fx && src.shape_[1] >= fy);
        GNN_ASSERT(shape_[0] == (src.shape_[0] - fx) / sx + 1);
        GNN_ASSERT(shape_[1] == (src.shape_[1] - fy) / sy + 1);
        for (size_t k {2}; k < dims_; ++k)
            GNN_ASSERT(shape_[k] == src.shape_[k]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::max_pool<<<blocks, threads>>>(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, fx, fy, sx, sy);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::avg_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_ASSERT(dims_ == src.dims_ && dims_ >= 2);
        GNN_ASSERT(sx > 0 && sy > 0 && fx > 0 && fy > 0);
        GNN_ASSERT(src.shape_[0] >= fx && src.shape_[1] >= fy);
        GNN_ASSERT(shape_[0] == (src.shape_[0] - fx) / sx + 1);
        GNN_ASSERT(shape_[1] == (src.shape_[1] - fy) / sy + 1);
        for (size_t k {2}; k < dims_; ++k)
            GNN_ASSERT(shape_[k] == src.shape_[k]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::avg_pool<<<blocks, threads>>>(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, fx, fy, sx, sy);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::sum_bias(const Tensor& other)
    {
        GNN_ASSERT(dims_ == 2 && other.dims_ == 2);
        GNN_ASSERT(other.shape_[0] == shape_[0] && other.shape_[1] == 1);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::sum_bias<<<blocks, threads>>>(es_, other.es_, kernel_info(), other.kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::sum_collapse(const Tensor& other)
    {
        GNN_ASSERT(dims_ == 2 && other.dims_ == 2);
        GNN_ASSERT(other.shape_[0] == shape_[0] && shape_[1] == 1);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (other.shape_[0] + threads - 1) / threads};
        kernels::sum_collapse<<<blocks, threads>>>(es_, other.es_, kernel_info(), other.kernel_info());
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::sum(const Tensor& other)
    {
        GNN_ASSERT(dims_ == other.dims_);
        for (size_t i {}; i < dims_; ++i)
            GNN_ASSERT(shape_[i] == other.shape_[i]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::sum<<<blocks, threads>>>(es_, other.es_, kernel_info(), other.kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor Tensor::operator+(const Tensor& other) const
    {
        Tensor o(*this);
        o += other;
        return o;
    }

    Tensor& Tensor::dot(const Tensor& a, const Tensor& b, bool aT, bool bT, bool naive)
    {
        GNN_ASSERT(dims_ == 2 && a.dims_ == 2 && b.dims_ == 2);

        unsigned int m {aT ? a.shape_[1] : a.shape_[0]};
        unsigned int k {aT ? a.shape_[0] : a.shape_[1]};
        unsigned int n {bT ? b.shape_[0] : b.shape_[1]};

        //kb is in here just to avoid stupid warnings vvv
        GNN_ASSERT(k == (bT ? b.shape_[1] : b.shape_[0]));
        GNN_ASSERT(shape_[0] == m && shape_[1] == n);
        GNN_ASSERT(es_ != a.es_ && es_ != b.es_);

        if (!naive)
        {
            GNN_ASSERT(strides_[0] == 1 && a.strides_[0] == 1 && b.strides_[0] == 1);
            const float alpha {1.0f}, beta {0.0f};
            CUBLAS_CHECK(cublasSgemm(cublas_handle(),
                        aT ? CUBLAS_OP_T : CUBLAS_OP_N,
                        bT ? CUBLAS_OP_T : CUBLAS_OP_N,
                        m, n, k, &alpha,
                        a.es_, a.strides_[1],
                        b.es_, b.strides_[1],
                        &beta,
                        es_, strides_[1]));
            return *this;
        }

        unsigned int ai {aT ? a.strides_[1] : a.strides_[0]};
        unsigned int ak {aT ? a.strides_[0] : a.strides_[1]};
        unsigned int bj {bT ? b.strides_[0] : b.strides_[1]};
        unsigned int bk {bT ? b.strides_[1] : b.strides_[0]};

        dim3 threads {kernels::TILE, kernels::TILE};
        dim3 blocks
        {
            (unsigned int) (m + kernels::TILE - 1) / kernels::TILE,
            (unsigned int) (n + kernels::TILE - 1) / kernels::TILE,
        };
        kernels::dot_naive<<<blocks, threads>>>(es_, a.es_, b.es_, m, n, k,
                strides_[0], strides_[1], ai, ak, bj, bk);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::sig()
    {
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::sig<<<blocks, threads>>>(es_, kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::tanh()
    {
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::tanh<<<blocks, threads>>>(es_, kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::relu()
    {
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::relu<<<blocks, threads>>>(es_, kernel_info(), count_);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::leaky_relu(float slope)
    {
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::leaky_relu<<<blocks, threads>>>(es_, kernel_info(), count_, slope);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::elu(float alpha)
    {
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (count_ + threads - 1) / threads};
        kernels::elu<<<blocks, threads>>>(es_, kernel_info(), count_, alpha);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::softmax()
    {
        GNN_ASSERT(dims_ == 2);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (shape_[1] + threads - 1) / threads};
        kernels::softmax<<<blocks, threads>>>(es_, kernel_info());
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv_naive(const Tensor& in, const Tensor& w, const Tensor& b, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && in.dims_ == 4 && w.dims_ == 4);
        GNN_ASSERT(w.shape_[2] == in.shape_[2]);
        GNN_ASSERT(shape_[2] == w.shape_[3] && b.shape_[0] == w.shape_[3]);
        GNN_ASSERT(shape_[3] == in.shape_[3]);
        GNN_ASSERT(shape_[0] == (in.shape_[0] - w.shape_[0]) / stride + 1);
        GNN_ASSERT(shape_[1] == (in.shape_[1] - w.shape_[1]) / stride + 1);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::conv_naive<<<blocks, threads>>>(es_, in.es_, w.es_, b.es_,
                kernel_info(), in.kernel_info(), w.kernel_info(), b.kernel_info(),
                count_, stride);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv(const Tensor& in, const Tensor& w, const Tensor& b, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && in.dims_ == 4 && w.dims_ == 4);
        GNN_ASSERT(w.shape_[2] == in.shape_[2] && shape_[2] == w.shape_[3]);
        GNN_ASSERT(shape_[3] == in.shape_[3]);
        GNN_ASSERT(in.is_contiguous() && is_contiguous() && w.is_contiguous());

        unsigned KX {w.shape_[0]}, KY {w.shape_[1]}, CI {w.shape_[2]}, CO {w.shape_[3]};
        unsigned K {KX * KY * CI}, OW {shape_[0]}, OH {shape_[1]};
        unsigned P {OW * OH * shape_[3]};

        float* col {scratch(0, (size_t) K * P)};
        float* tmp {scratch(1, (size_t) P * CO)};

        kernels::im2col<<<BLK(K * P)>>>(in.es_, col, KX, KY, CI,
                in.shape_[0], in.shape_[1], OW, OH, stride, K * P);

        const float alpha {1.0f}, beta {0.0f};
        CUBLAS_CHECK(cublasSgemm(cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                P, CO, K, &alpha, col, K, w.es_, K, &beta, tmp, P));

        kernels::conv_unpermute_bias<<<BLK(P * CO)>>>(tmp, b.es_, es_, OW * OH, CO, P);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    //no changes to this cus it isn't slow (relatively)
    Tensor& Tensor::conv_grad_b(const Tensor& delta)
    {
        GNN_ASSERT(delta.dims_ == 4 && shape_[0] == delta.shape_[2]);

        fill(0.0f);
        kernels::conv_grad_b<<<shape_[0], 256>>>(es_, delta.es_, kernel_info(), delta.kernel_info());
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv_grad_w_naive(const Tensor& in, const Tensor& delta, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && in.dims_ == 4 && delta.dims_ == 4);
        GNN_ASSERT(shape_[2] == in.shape_[2] && shape_[3] == delta.shape_[2]);

        fill(0.0f);
        kernels::conv_grad_w_naive<<<dim3(count_, 16), 256>>>(es_, in.es_, delta.es_,
            kernel_info(), in.kernel_info(), delta.kernel_info(), count_, stride);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv_grad_w(const Tensor& in, const Tensor& delta, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && in.is_contiguous() && delta.is_contiguous() && is_contiguous());

        unsigned KX {shape_[0]}, KY {shape_[1]}, CI {shape_[2]}, CO {shape_[3]};
        unsigned K {KX * KY * CI}, OW {delta.shape_[0]}, OH {delta.shape_[1]};
        unsigned P {OW * OH * delta.shape_[3]};

        float* col {scratch(0, (size_t) K * P)};
        float* dperm {scratch(1, (size_t) P * CO)};

        kernels::im2col<<<BLK(K * P)>>>(in.es_, col, KX, KY, CI,
                in.shape_[0], in.shape_[1], OW, OH, stride, K * P);
        kernels::conv_permute<<<BLK(P * CO)>>>(delta.es_, dperm, OW * OH, CO, P);

        const float alpha {1.0f}, beta {0.0f};
        CUBLAS_CHECK(cublasSgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                K, CO, P, &alpha, col, K, dperm, P, &beta, es_, K));
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv_grad_in_naive(const Tensor& delta, const Tensor& w, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && delta.dims_ == 4 && w.dims_ == 4);
        GNN_ASSERT(shape_[2] == w.shape_[2] && delta.shape_[2] == w.shape_[3]);
        GNN_ASSERT(shape_[3] == delta.shape_[3]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::conv_grad_in_naive<<<blocks, threads>>>(es_, delta.es_, w.es_,
                kernel_info(), delta.kernel_info(), w.kernel_info(), count_, stride);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::conv_grad_in(const Tensor& delta, const Tensor& w, unsigned int stride)
    {
        GNN_ASSERT(dims_ == 4 && delta.is_contiguous() && w.is_contiguous() && is_contiguous());

        unsigned KX {w.shape_[0]}, KY {w.shape_[1]}, CI {w.shape_[2]}, CO {w.shape_[3]};
        unsigned K {KX * KY * CI}, OW {delta.shape_[0]}, OH {delta.shape_[1]};
        unsigned P {OW * OH * delta.shape_[3]};

        float* dcol {scratch(0, (size_t) K * P)};
        float* dperm {scratch(1, (size_t) P * CO)};

        kernels::conv_permute<<<BLK(P * CO)>>>(delta.es_, dperm, OW * OH, CO, P);

        const float alpha {1.0f}, beta {0.0f};
        CUBLAS_CHECK(cublasSgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_T,
                K, P, CO, &alpha, w.es_, K, dperm, P, &beta, dcol, K));

        fill(0.0f);
        kernels::col2im<<<BLK(K * P)>>>(dcol, es_, KX, KY, CI,
                shape_[0], shape_[1], OW, OH, stride, K * P);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::max_pool_grad(const Tensor& src, const Tensor& delta,
        size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_ASSERT(dims_ == src.dims_ && dims_ == delta.dims_ && dims_ >= 2);
        for (size_t k {}; k < dims_; ++k)
            GNN_ASSERT(shape_[k] == src.shape_[k]);

        fill(0.0f);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((delta.count_ + threads - 1) / threads)};
        kernels::max_pool_grad<<<blocks, threads>>>(es_, src.es_, delta.es_,
                kernel_info(), src.kernel_info(), delta.kernel_info(),
                delta.count_, fx, fy, sx, sy);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::avg_pool_grad(const Tensor& delta, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_ASSERT(dims_ == delta.dims_ && dims_ >= 2);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::avg_pool_grad<<<blocks, threads>>>(es_, delta.es_,
                kernel_info(), delta.kernel_info(), count_, fx, fy, sx, sy);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::dropout(const Tensor& src, float p, std::uint64_t seed)
    {
        GNN_ASSERT(dims_ == src.dims_ && p >= 0.0f && p < 1.0f);
        for (size_t i {}; i < dims_; ++i)
            GNN_ASSERT(shape_[i] == src.shape_[i]);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::dropout<<<blocks, threads>>>(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, p, seed);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    static void bn_dims(const Tensor& t, unsigned int& C, unsigned int& S, unsigned int& N)
    {
        GNN_ASSERT((t.dims_ == 2 || t.dims_ == 4) && t.is_contiguous());
        C = t.dims_ == 4 ? t.shape_[2] : t.shape_[0];
        N = t.shape_[t.dims_ - 1];
        S = (unsigned int) (t.count_ / ((size_t) C * N));
    }

    static void bn_apply(Tensor& out, const Tensor& in, const Tensor& gamma, const Tensor& beta,
            const Tensor& mean, const Tensor& var, float eps)
    {
        unsigned int C, S, N;
        bn_dims(in, C, S, N);
        GNN_ASSERT(out.is_contiguous() && out.count_ == in.count_);
        GNN_ASSERT(gamma.count_ == C && beta.count_ == C && mean.count_ == C && var.count_ == C);

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((out.count_ + threads - 1) / threads)};
        kernels::bn_apply<<<blocks, threads>>>(out.es_, in.es_, gamma.es_, beta.es_,
                mean.es_, var.es_, C, S, out.count_, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    Tensor& Tensor::batchnorm_train(const Tensor& in, const Tensor& gamma, const Tensor& beta,
            Tensor& mean, Tensor& var, Tensor& rmean, Tensor& rvar, float momentum, float eps)
    {
        unsigned int C, S, N;
        bn_dims(in, C, S, N);
        GNN_ASSERT(mean.count_ == C && var.count_ == C && rmean.count_ == C && rvar.count_ == C);

        kernels::bn_stats<<<C, 256>>>(in.es_, mean.es_, var.es_, rmean.es_, rvar.es_,
                C, S, N, momentum);
        CUDA_CHECK(cudaGetLastError());

        bn_apply(*this, in, gamma, beta, mean, var, eps);
        return *this;
    }

    Tensor& Tensor::batchnorm_eval(const Tensor& in, const Tensor& gamma, const Tensor& beta,
            const Tensor& rmean, const Tensor& rvar, float eps)
    {
        bn_apply(*this, in, gamma, beta, rmean, rvar, eps);
        return *this;
    }

    Tensor& Tensor::batchnorm_grad_params(Tensor& gbeta, const Tensor& x, const Tensor& dy,
        const Tensor& mean, const Tensor& var, float eps)
    {
        unsigned int C, S, N;
        bn_dims(x, C, S, N);
        GNN_ASSERT(dy.is_contiguous() && dy.count_ == x.count_ && count_ == C && gbeta.count_ == C);

        kernels::bn_grad_params<<<C, 256>>>(es_, gbeta.es_, x.es_, dy.es_,
                mean.es_, var.es_, C, S, N, eps);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::batchnorm_grad_in(const Tensor& dy, const Tensor& x, const Tensor& gamma,
        const Tensor& ggamma, const Tensor& gbeta, const Tensor& mean, const Tensor& var, float eps)
    {
        unsigned int C, S, N;
        bn_dims(x, C, S, N);
        GNN_ASSERT(is_contiguous() && count_ == x.count_ && dy.is_contiguous());

        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count_ + threads - 1) / threads)};
        kernels::bn_grad_in<<<blocks, threads>>>(es_, dy.es_, x.es_, gamma.es_,
                ggamma.es_, gbeta.es_, mean.es_, var.es_, C, S, count_, (float) S * N, eps);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    Tensor& Tensor::flip_h()
    {
        GNN_ASSERT(dims_ == 4 && shape_[0] >= 2);

        size_t count {(size_t) (shape_[0] / 2) * shape_[1] * shape_[2] * shape_[3]};
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) ((count + threads - 1) / threads)};
        kernels::flip_h<<<blocks, threads>>>(es_, kernel_info(), count, ++tensor_rand_seed);
        CUDA_CHECK(cudaGetLastError());
        return *this;
    }

    KernelTensorInfo Tensor::kernel_info() const
    {
        KernelTensorInfo kti {};
        kti.dims_ = dims_;
        for (size_t i {}; i < dims_; ++i)
        {
            kti.shape_[i] = shape_[i];
            kti.strides_[i] = strides_[i];
        }
        return kti;
    }

    void Tensor::info(const char* name) const
    {
        printf("%s\n", name);
        printf(" owns: %s\n", owns_ ? "true" : "false");
        printf(" dims: %u\n", dims_);
        printf(" count: %zu\n", count_);

        printf(" shape: { ");
        for (size_t i {}; i < dims_; ++i)
            printf("%u ", shape_[i]);
        printf("}\n");

        printf(" strides: { ");
        for (size_t i {}; i < dims_; ++i)
            printf("%u ", strides_[i]);
        printf("}\n");
    }

    void Tensor::print(const char* name) const
    {
        if (count_ == 0)
        {
            printf("%s: empty\n", name);
            return;
        }

        size_t extent {1};
        for (size_t i {}; i < dims_; ++i)
            extent += (size_t) (shape_[i] - 1) * strides_[i];

        float* h_es {(float*) malloc(extent * sizeof(float))};
        CUDA_CHECK(cudaMemcpy(h_es, es_, extent * sizeof(float), cudaMemcpyDeviceToHost));

        printf("%s: (", name);
        for (size_t i {}; i < dims_ - 1; ++i)
            printf("%u x ", shape_[i]);
        printf("%u)\n\n", shape_[dims_ - 1]);

        for (size_t i {}; i < count_; ++i)
        {
            size_t idx {}, remainder {i};
            for (size_t j {}; j < dims_; ++j)
            {
                idx += (remainder % shape_[j]) * strides_[j];
                remainder /= shape_[j];
            }
            printf("%0.6f ", h_es[idx]);

            size_t block {1};
            for (size_t j {}; j < dims_; ++j)
            {
                block *= shape_[j];
                if ((i + 1) % block != 0) break;
                printf("\n");
            }
        }

        free(h_es);
    }
} // namespace gnn
