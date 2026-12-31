#include "gtensor.h"
#include <oneapi/mkl.hpp>

namespace gnn
{
    //non-Tensor functions
    void set_seed(std::uint64_t seed)
    {
        tensor_rand_seed = seed;
    }

    static float* scratch(int slot, size_t n)
    {
        static float* buf[3] {};
        static size_t cap[3] {};
        if (cap[slot] < n)
        {
            q.wait();
            if (buf[slot]) sycl::free(buf[slot], q);
            buf[slot] = sycl::malloc_device<float>(n, q);
            GNN_CHECK(buf[slot]);
            cap[slot] = n;
        }
        return buf[slot];
    }

    namespace kernels
    {
        void copy_from(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, d_idx {}, s_idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    size_t c {i % kti.shape_[j]};
                    i /= kti.shape_[j];
                    d_idx += c * kti.strides_[j];
                    s_idx += c * src_kti.strides_[j];
                }
                es[d_idx] = src_es[s_idx];
            });
        }

        void fill(float* es, KernelTensorInfo kti, size_t count, float n)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = n;
            });
        }

        void rand(float* es, KernelTensorInfo kti,
                size_t count, std::uint64_t seed, float low, float high)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, i2 {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = rand_float(seed, i2) * (high - low) + low;
            });
        }

        void pad(float* es, float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti,
                size_t count, unsigned int p_size, float p_num)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, d_idx {}, src_idx {};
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
            });
        }

        void random_shift(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo s_kti,
                size_t count, unsigned int p, std::uint64_t seed)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, d_idx {}, x {}, y {}, c {}, n {};
                for (size_t j {}; j < 4; ++j)
                {
                    size_t v {i % kti.shape_[j]};
                    i /= kti.shape_[j];
                    d_idx += v * kti.strides_[j];
                    if (j == 0) x = v; else if (j == 1) y = v; else if (j == 2) c = v; else n = v;
                }

                std::uint64_t s {seed ^ 0x9e3779b97f4a7c15ULL};
                int dx {(int) (rand_float(s, 2 * n) * (2 * p + 1)) - (int) p};
                int dy {(int) (rand_float(s, 2 * n + 1) * (2 * p + 1)) - (int) p};

                int sx {(int) x + dx}, sy {(int) y + dy};
                bool inside {sx >= 0 && sy >= 0 && sx < (int) kti.shape_[0] && sy < (int) kti.shape_[1]};

                es[d_idx] = inside
                    ? src_es[sx * s_kti.strides_[0] + sy * s_kti.strides_[1] +
                            c * s_kti.strides_[2] + n * s_kti.strides_[3]]
                    : 0.0f;
            });
        }

        void cutout(float* es, KernelTensorInfo kti, size_t count,
                unsigned int len, std::uint64_t seed)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {}, x {}, y {}, n {};
                for (size_t j {}; j < 4; ++j)
                {
                    size_t v {i % kti.shape_[j]};
                    i /= kti.shape_[j];
                    idx += v * kti.strides_[j];
                    if (j == 0) x = v; else if (j == 1) y = v; else if (j == 3) n = v;
                }

                std::uint64_t s {seed ^ 0xbf58476d1ce4e5b9ULL};
                int cx {(int) (rand_float(s, 2 * n)     * kti.shape_[0])};
                int cy {(int) (rand_float(s, 2 * n + 1) * kti.shape_[1])};
                int x0 {cx - (int) len / 2}, y0 {cy - (int) len / 2};

                if ((int) x >= x0 && (int) x < x0 + (int) len && (int) y >= y0 && (int) y < y0 + (int) len)
                    es[idx] = 0.0f;
            });
        }

        void sgd(float* es, float* g_es, KernelTensorInfo kti,
                size_t count, float rate, float wd)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] -= rate * (g_es[idx] + wd * es[idx]);
            });
        }

        void momentum(float* es, float* g_es, float* v_es,
                KernelTensorInfo kti, size_t count, float rate, float wd)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                float v {0.9f * v_es[idx] + g_es[idx] + wd * es[idx]};
                v_es[idx] = v;
                es[idx] -= rate * v;
            });
        }

        void adam(float* es, float* g_es, float* m1_es, float* m2_es,
                KernelTensorInfo kti, size_t count, float b1, float b2, float c1, float c2,
                float rate, float eps, float wd)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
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
                es[idx] -= rate * ((a / c1) / (sycl::sqrt(b / c2) + eps));
            });
        }

        void dropout(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti,
                size_t count, float p, std::uint64_t seed)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, li {i}, d_idx {}, s_idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    size_t c {i % kti.shape_[j]};
                    i /= kti.shape_[j];
                    d_idx += c * kti.strides_[j];
                    s_idx += c * src_kti.strides_[j];
                }
                es[d_idx] = rand_float(seed, li) < p ? 0.0f : src_es[s_idx] / (1.0f - p);
            });
        }

        float group_sum(sycl::nd_item<1> it, sycl::local_accessor<float, 1> sd, float v)
        {
            size_t tx {it.get_local_id(0)};
            size_t wg {it.get_local_range(0)};
            sd[tx] = v;
            sycl::group_barrier(it.get_group());
            for (size_t s {wg / 2}; s > 0; s >>= 1)
            {
                if (tx < s) sd[tx] += sd[tx + s];
                sycl::group_barrier(it.get_group());
            }
            float r {sd[0]};
            sycl::group_barrier(it.get_group());
            return r;
        }

        void bn_stats(const float* x, float* mean, float* var, float* rmean, float* rvar,
                unsigned int C, unsigned int S, unsigned int N, float momentum)
        {
            constexpr size_t wg {256};
            unsigned int M {S * N};
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sd {sycl::range<1>(wg), h};
                h.parallel_for(sycl::nd_range<1>(C * wg, wg), [=](sycl::nd_item<1> it) {
                    unsigned int c {(unsigned int) it.get_group(0)};
                    size_t tx {it.get_local_id(0)};

                    float s {};
                    for (unsigned int m {(unsigned int) tx}; m < M; m += wg)
                        s += x[(m % S) + S * (c + C * (m / S))];
                    float mu {group_sum(it, sd, s) / (float) M};

                    float qv {};
                    for (unsigned int m {(unsigned int) tx}; m < M; m += wg)
                    {
                        float d {x[(m % S) + S * (c + C * (m / S))] - mu};
                        qv += d * d;
                    }
                    float v {group_sum(it, sd, qv) / (float) M};

                    if (tx == 0)
                    {
                        mean[c] = mu;
                        var[c] = v;
                        rmean[c] = (1.0f - momentum) * rmean[c] + momentum * mu;
                        rvar[c] = (1.0f - momentum) * rvar[c] + momentum * v;
                    }
                });
            });
        }

        void bn_apply(float* y, const float* x, const float* gamma, const float* beta,
                const float* mean, const float* var, unsigned int C, unsigned int S,
                size_t count, float eps)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};
                unsigned int c {(unsigned int) ((i / S) % C)};
                y[i] = gamma[c] * (x[i] - mean[c]) * sycl::rsqrt(var[c] + eps) + beta[c];
            });
        }

        void bn_grad_params(float* ggamma, float* gbeta, const float* x, const float* dy,
                const float* mean, const float* var, unsigned int C, unsigned int S, unsigned int N, float eps)
        {
            constexpr size_t wg {256};
            unsigned int M {S * N};
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sd {sycl::range<1>(wg), h};
                h.parallel_for(sycl::nd_range<1>(C * wg, wg), [=](sycl::nd_item<1> it) {
                    unsigned int c {(unsigned int) it.get_group(0)};
                    size_t tx {it.get_local_id(0)};
                    float mu {mean[c]}, istd {sycl::rsqrt(var[c] + eps)};

                    float sg {}, sb {};
                    for (unsigned int m {(unsigned int) tx}; m < M; m += wg)
                    {
                        unsigned int idx {(m % S) + S * (c + C * (m / S))};
                        sg += dy[idx] * (x[idx] - mu) * istd;
                        sb += dy[idx];
                    }
                    float dg {group_sum(it, sd, sg)};
                    float db {group_sum(it, sd, sb)};
                    if (tx == 0) { ggamma[c] = dg; gbeta[c] = db; }
                });
            });
        }

        void bn_grad_in(float* dx, const float* dy, const float* x, const float* gamma,
                const float* ggamma, const float* gbeta, const float* mean, const float* var,
                unsigned int C, unsigned int S, size_t count, float M, float eps)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};
                unsigned int c {(unsigned int) ((i / S) % C)};
                float istd {sycl::rsqrt(var[c] + eps)};
                float xh {(x[i] - mean[c]) * istd};
                dx[i] = gamma[c] * istd / M * (M * dy[i] - gbeta[c] - xh * ggamma[c]);
            });
        }

        inline void group_pool(size_t i, const KernelTensorInfo& kti,
                const KernelTensorInfo& src_kti, size_t sx, size_t sy,
                size_t& d_idx, size_t& sbase)
        {
            d_idx = 0;
            sbase = 0;

            for (size_t j {}; j < kti.dims_; ++j)
            {
                size_t c {i % kti.shape_[j]};
                i /= kti.shape_[j];

                d_idx += c * kti.strides_[j];

                size_t step {j == 0 ? sx : (j == 1 ? sy : 1)};
                sbase += c * step * src_kti.strides_[j];
            }
        }

        void max_pool(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};
                size_t d_idx, sbase;

                group_pool(i, kti, src_kti, sx, sy, d_idx, sbase);

                float b {src_es[sbase]};

                for (size_t y {}; y < fy; ++y)
                    for (size_t x {}; x < fx; ++x)
                        b = sycl::fmax(b,
                            src_es[sbase +
                                y * src_kti.strides_[1] +
                                x * src_kti.strides_[0]]);

                es[d_idx] = b;
            });
        }

        void avg_pool(float* es, const float* src_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};
                size_t d_idx, sbase;

                group_pool(i, kti, src_kti, sx, sy, d_idx, sbase);

                float s {};

                for (size_t y {}; y < fy; ++y)
                    for (size_t x {}; x < fx; ++x)
                        s += src_es[sbase +
                            y * src_kti.strides_[1] +
                            x * src_kti.strides_[0]];

                es[d_idx] = s / (float) (fx * fy);
            });
        }

        void sum_bias(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};
                size_t c {i % kti.shape_[0]};
                size_t r {i / kti.shape_[0]};

                es[c * kti.strides_[0] + r * kti.strides_[1]] += other_es[c * other_kti.strides_[0]];
            });
        }

        void sum_collapse(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti)
        {
            q.parallel_for(sycl::range<1>(other_kti.shape_[0]), [=](sycl::id<1> id) {
                size_t i {id[0]};

                float s {};
                for (size_t j {}; j < other_kti.shape_[1]; ++j)
                    s += other_es[i * other_kti.strides_[0] + j * other_kti.strides_[1]];

                es[i * kti.strides_[0]] = s;
            });
        }

        void sum(float* es, const float* other_es,
                KernelTensorInfo kti, KernelTensorInfo other_kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, d_idx {}, o_idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    size_t c {i % kti.shape_[j]};
                    i /= kti.shape_[j];
                    d_idx += c * kti.strides_[j];
                    o_idx += c * other_kti.strides_[j];
                }
                es[d_idx] += other_es[o_idx];
            });
        }

        //32^2 = 1024 = max threads
        constexpr unsigned int TILE {32};

        void dot_naive(float* c_es, const float* a_es, const float* b_es,
                unsigned int m, unsigned int n, unsigned int k,
                unsigned int ci, unsigned int cj,
                unsigned int ai, unsigned int ak,
                unsigned int bj, unsigned int bk)
        {
            size_t gx {(m + TILE - 1) / TILE * TILE};
            size_t gy {(n + TILE - 1) / TILE * TILE};

            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> As{sycl::range<1>(TILE * TILE), h};
                sycl::local_accessor<float, 1> Bs{sycl::range<1>(TILE * TILE), h};

                h.parallel_for(
                    sycl::nd_range<2>(
                        sycl::range<2>(gx, gy),
                        sycl::range<2>(TILE, TILE)
                    ),
                    [=](sycl::nd_item<2> item) {
                        size_t i {item.get_global_id(0)};
                        size_t j {item.get_global_id(1)};

                        size_t tx {item.get_local_id(0)};
                        size_t ty {item.get_local_id(1)};

                        float res {};

                        for (unsigned int t {}; t < k; t += TILE)
                        {
                            size_t ka {t + ty};
                            size_t kb {t + tx};

                            As[ty * TILE + tx] =
                                (i < m && ka < k)
                                ? a_es[i * ai + ka * ak]
                                : 0.0f;

                            Bs[ty * TILE + tx] =
                                (kb < k && j < n)
                                ? b_es[kb * bk + j * bj]
                                : 0.0f;

                            sycl::group_barrier(item.get_group());

                            for (unsigned int u {}; u < TILE; ++u)
                                res += As[u * TILE + tx] * Bs[ty * TILE + u];

                            sycl::group_barrier(item.get_group());
                        }

                        if (i < m && j < n)
                            c_es[i * ci + j * cj] = res;
                    }
                );
            });
        }

        void sig(float* es, KernelTensorInfo kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = 1.f / (1.f + sycl::exp(-es[idx]));
            });
        }

        void tanh(float* es, KernelTensorInfo kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = sycl::tanh(es[idx]);
            });
        }

        void relu(float* es, KernelTensorInfo kti, size_t count)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = sycl::fmax(es[idx], 0.f);
            });
        }

        void leaky_relu(float* es, KernelTensorInfo kti, size_t count, float slope)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = sycl::fmax(es[idx], slope * es[idx]);
            });
        }

        void elu(float* es, KernelTensorInfo kti, size_t count, float alpha)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]}, idx {};
                for (size_t j {}; j < kti.dims_; ++j)
                {
                    idx += (i % kti.shape_[j]) * kti.strides_[j];
                    i /= kti.shape_[j];
                }
                es[idx] = es[idx] > 0.f ? es[idx] : alpha * (sycl::exp(es[idx]) - 1.f);
            });
        }

        void softmax(float* es, KernelTensorInfo kti)
        {
            q.parallel_for(sycl::range<1>(kti.shape_[1]), [=](sycl::id<1> id) {
                float* col {es + id[0] * kti.strides_[1]};
                size_t n {kti.shape_[0]};
                size_t st {kti.strides_[0]};

                float mx {col[0]};
                for (size_t j {1}; j < n; ++j)
                    mx = sycl::fmax(mx, col[j * st]);

                float sum {};
                for (size_t j {}; j < n; ++j)
                {
                    col[j * st] = sycl::exp(col[j * st] - mx);
                    sum += col[j * st];
                }

                for (size_t j {}; j < n; ++j)
                    col[j * st] /= sum;
            });
        }

        void im2col(const float* in, float* col,
                unsigned KX, unsigned KY, unsigned CI, unsigned IW, unsigned IH,
                unsigned OW, unsigned OH, unsigned stride, unsigned total)
        {
            q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                unsigned i {(unsigned) id[0]};

                unsigned K {KX * KY * CI};
                unsigned k {i % K}, p {i / K};
                unsigned kx {k % KX}; k /= KX;
                unsigned ky {k % KY}; unsigned ci {k / KY};
                unsigned ox {p % OW}; p /= OW;
                unsigned oy {p % OH}; unsigned n {p / OH};

                col[i] = in[((n * CI + ci) * IH + oy * stride + ky) * IW + ox * stride + kx];
            });
        }

        void col2im(const float* dcol, float* gin,
                unsigned KX, unsigned KY, unsigned CI, unsigned IW, unsigned IH,
                unsigned OW, unsigned OH, unsigned stride, unsigned total)
        {
            q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
                unsigned i {(unsigned) id[0]};

                unsigned K {KX * KY * CI};
                unsigned k {i % K}, p {i / K};
                unsigned kx {k % KX}; k /= KX;
                unsigned ky {k % KY}; unsigned ci {k / KY};
                unsigned ox {p % OW}; p /= OW;
                unsigned oy {p % OH}; unsigned n {p / OH};

                atomic_add(&gin[((n * CI + ci) * IH + oy * stride + ky) * IW + ox * stride + kx], dcol[i]);
            });
        }

        void conv_permute(const float* delta, float* dperm,
                unsigned OHW, unsigned CO, unsigned P)
        {
            q.parallel_for(sycl::range<1>((size_t) P * CO), [=](sycl::id<1> id) {
                unsigned i {(unsigned) id[0]};

                unsigned pall {i % P}, co {i / P};
                unsigned n {pall / OHW}, pn {pall % OHW};
                dperm[i] = delta[pn + OHW * (co + CO * n)];
            });
        }

        void conv_unpermute_bias(const float* tmp, const float* b, float* out,
                unsigned OHW, unsigned CO, unsigned P)
        {
            q.parallel_for(sycl::range<1>((size_t) P * CO), [=](sycl::id<1> id) {
                unsigned i {(unsigned) id[0]};

                unsigned pall {i % P}, co {i / P};
                unsigned n {pall / OHW}, pn {pall % OHW};
                out[pn + OHW * (co + CO * n)] = tmp[i] + b[co];
            });
        }

        void conv_grad_b(float* gb_es, const float* d_es,
                KernelTensorInfo gb_kti, KernelTensorInfo d_kti)
        {
            constexpr size_t threads {256}, splits {16};
            const size_t CO {d_kti.shape_[2]};

            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sd {sycl::range<1>(threads), h};

                h.parallel_for(sycl::nd_range<2>(sycl::range<2>(CO, splits * threads), sycl::range<2>(1, threads)),
                        [=](sycl::nd_item<2> it) {
                    size_t co {it.get_group(0)};
                    size_t by {it.get_group(1)};
                    size_t tx {it.get_local_id(1)};

                    size_t ow {d_kti.shape_[0]}, oh {d_kti.shape_[1]};
                    size_t total {ow * oh * d_kti.shape_[3]};

                    float s {};
                    for (size_t t {by * threads + tx}; t < total; t += threads * splits)
                    {
                        size_t ox {t % ow};
                        size_t r {t / ow};
                        size_t oy {r % oh};
                        size_t n {r / oh};
                        s += d_es[ox * d_kti.strides_[0] + oy * d_kti.strides_[1]
                                + co * d_kti.strides_[2] + n * d_kti.strides_[3]];
                    }

                    sd[tx] = s;
                    sycl::group_barrier(it.get_group());
                    for (size_t k {threads / 2}; k > 0; k >>= 1)
                    {
                        if (tx < k) sd[tx] += sd[tx + k];
                        sycl::group_barrier(it.get_group());
                    }

                    if (tx == 0) atomic_add(&gb_es[co * gb_kti.strides_[0]], sd[0]);
                });
            });
        }

        void max_pool_grad(float* gin_es, const float* src_es, const float* d_es,
                KernelTensorInfo kti, KernelTensorInfo src_kti, KernelTensorInfo d_kti,
                size_t count, size_t fx, size_t fy, size_t sx, size_t sy)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};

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

                atomic_add(&gin_es[g_base + by * kti.strides_[1] + bx * kti.strides_[0]], d_es[d_idx]);
            });
        }

        void avg_pool_grad(float* gin_es, const float* d_es,
                KernelTensorInfo kti, KernelTensorInfo d_kti, size_t count,
                size_t fx, size_t fy, size_t sx, size_t sy)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};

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
            });
        }

        void flip_h(float* es, KernelTensorInfo kti, size_t count, std::uint64_t seed)
        {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                size_t i {id[0]};

                size_t w {kti.shape_[0]};
                size_t x {i % (w / 2)}; i /= (w / 2);
                size_t y {i % kti.shape_[1]}; i /= kti.shape_[1];
                size_t c {i % kti.shape_[2]};
                size_t n {i / kti.shape_[2]};

                if (rand_float(seed, n) < 0.5f) return;

                size_t base {y * kti.strides_[1] + c * kti.strides_[2] + n * kti.strides_[3]};
                size_t l {base + x * kti.strides_[0]};
                size_t r {base + (w - 1 - x) * kti.strides_[0]};

                float t {es[l]};
                es[l] = es[r];
                es[r] = t;
            });
        }
    } //namespace kernels

    //constructors + ro5
    Tensor::~Tensor()
    {
        if (owns_ && es_)
        {
            q.wait();
            sycl::free(es_, q);
        }
    }

    Tensor::Tensor(const Tensor& other) :
        dims_(other.dims_), count_(other.count_), es_(nullptr)
    {
        if (count_ == 0) return;

        for (size_t i {}; i < dims_; ++i)
            shape_[i] = other.shape_[i];

        strides_[0] = 1;
        for (size_t j {}; ++j < dims_;)
            strides_[j] = strides_[j - 1] * shape_[j - 1];

        es_ = sycl::malloc_device<float>(count_, q);
        GNN_CHECK(es_);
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
            if (owns_ && es_)
            {
                q.wait();
                sycl::free(es_, q);
            }

            owns_ = other.owns_;
            dims_ = other.dims_;
            count_ = other.count_;
            es_ = other.es_;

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
        GNN_CHECK(n_dims > 0 && n_dims <= max_dims);

        for (size_t i {}; i < n_dims; ++i)
        {
            shape_[i] = shape[i];
            count_ *= shape[i];
        }

        strides_[0] = 1;
        for (size_t j {}; ++j < n_dims;)
            strides_[j] = strides_[j - 1] * shape_[j - 1];

        es_ = sycl::malloc_device<float>(count_, q);
        GNN_CHECK(es_);
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims) :
        Tensor(dims.begin(), dims.size()) {}

    Tensor::Tensor(std::initializer_list<unsigned int> dims, std::initializer_list<float> data) :
        Tensor(dims)
    {
        GNN_CHECK(data.size() == count_);
        q.memcpy(es_, data.begin(), count_ * sizeof(float)).wait();
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims, const float* host_data) :
        Tensor(dims)
    {
        q.memcpy(es_, host_data, count_ * sizeof(float)).wait();
    }

    //public impl

    Tensor Tensor::reshape(std::initializer_list<unsigned int> dims) const
    {
        GNN_CHECK(is_contiguous());
        GNN_CHECK(dims.size() > 0 && dims.size() <= max_dims);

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
        GNN_CHECK(t.count_ == count_);

        t.strides_[0] = 1;
        for (size_t j {}; ++j < t.dims_;)
            t.strides_[j] = t.strides_[j - 1] * t.shape_[j - 1];
        return t;
    }

    Tensor Tensor::slice(unsigned int dim, unsigned int start, unsigned int len) const
    {
        GNN_CHECK(dim < dims_ && len > 0 && start + len <= shape_[dim]);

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
        GNN_CHECK(dims_ == src.dims_);
        for (size_t i {}; i < dims_; ++i)
            GNN_CHECK(shape_[i] == src.shape_[i]);

        kernels::copy_from(es_, src.es_, kernel_info(), src.kernel_info(), count_);
        return *this;
    }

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
        GNN_CHECK(dims_ == other.dims_);
        for (size_t i {}; i < dims_; ++i)
        {
            GNN_CHECK(shape_[i] == other.shape_[i]);
            GNN_CHECK(strides_[i] == other.strides_[i]);
        }
    }

    Tensor& Tensor::fill(float n)
    {
        kernels::fill(es_, kernel_info(), count_, n);
        return *this;
    }

    Tensor& Tensor::rand(float low, float high)
    {
        std::uint64_t seed {++tensor_rand_seed};
        kernels::rand(es_, kernel_info(), count_, seed, low, high);
        return *this;
    }

    Tensor& Tensor::pad(const Tensor& src, float p_num, unsigned int p_size)
    {
        GNN_CHECK(dims_ == src.dims_ && dims_ >= 2);
        for (size_t j {}; j < dims_; ++j)
            GNN_CHECK(shape_[j] == src.shape_[j] + (j < 2 ? 2 * p_size : 0));

        kernels::pad(es_, src.es_, kernel_info(), src.kernel_info(), count_, p_size, p_num);
        return *this;
    }

    Tensor& Tensor::random_shift(const Tensor& src, unsigned int p)
    {
        GNN_CHECK(dims_ == 4 && src.dims_ == 4);

        for (size_t i {}; i < 4; ++i)
            GNN_CHECK(shape_[i] == src.shape_[i]);

        kernels::random_shift(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, p, ++tensor_rand_seed);

        return *this;
    }

    Tensor& Tensor::sgd(const Tensor& g, float rate, float wd)
    {
        same_structure(g);
        kernels::sgd(es_, g.es_, kernel_info(), count_, rate, wd);
        return *this;
    }

    Tensor& Tensor::cutout(unsigned int len)
    {
        GNN_CHECK(dims_ == 4);
        kernels::cutout(es_, kernel_info(), count_, len, ++tensor_rand_seed);
        return *this;
    }

    Tensor& Tensor::momentum(const Tensor& g, Tensor& v, float rate, float wd)
    {
        same_structure(g);
        same_structure(v);
        kernels::momentum(es_, g.es_, v.es_, kernel_info(), count_, rate, wd);
        return *this;
    }

    Tensor& Tensor::adam(const Tensor& g, Tensor& m1, Tensor& m2, size_t t,
            float b1, float b2, float rate, float eps, float wd)
    {
        GNN_CHECK(t > 0);
        same_structure(g);
        same_structure(m1);
        same_structure(m2);

        float c1 {1.0f - sycl::pow(b1, (float) t)};
        float c2 {1.0f - sycl::pow(b2, (float) t)};

        kernels::adam(es_, g.es_, m1.es_, m2.es_, kernel_info(),
                count_, b1, b2, c1, c2, rate, eps, wd);
        return *this;
    }

    Tensor& Tensor::max_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_CHECK(dims_ == src.dims_ && dims_ >= 2);
        GNN_CHECK(sx > 0 && sy > 0 && fx > 0 && fy > 0);
        GNN_CHECK(src.shape_[0] >= fx && src.shape_[1] >= fy);
        GNN_CHECK(shape_[0] == (src.shape_[0] - fx) / sx + 1);
        GNN_CHECK(shape_[1] == (src.shape_[1] - fy) / sy + 1);

        for (size_t k {2}; k < dims_; ++k)
            GNN_CHECK(shape_[k] == src.shape_[k]);

        kernels::max_pool(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, fx, fy, sx, sy);

        return *this;
    }

    Tensor& Tensor::avg_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_CHECK(dims_ == src.dims_ && dims_ >= 2);
        GNN_CHECK(sx > 0 && sy > 0 && fx > 0 && fy > 0);
        GNN_CHECK(src.shape_[0] >= fx && src.shape_[1] >= fy);
        GNN_CHECK(shape_[0] == (src.shape_[0] - fx) / sx + 1);
        GNN_CHECK(shape_[1] == (src.shape_[1] - fy) / sy + 1);

        for (size_t k {2}; k < dims_; ++k)
            GNN_CHECK(shape_[k] == src.shape_[k]);

        kernels::avg_pool(es_, src.es_, kernel_info(), src.kernel_info(),
                count_, fx, fy, sx, sy);

        return *this;
    }

    Tensor& Tensor::sum_bias(const Tensor& other)
    {
        GNN_CHECK(dims_ == 2 && other.dims_ == 2);
        GNN_CHECK(other.shape_[0] == shape_[0] && other.shape_[1] == 1);

        kernels::sum_bias(es_, other.es_, kernel_info(), other.kernel_info(), count_);
        return *this;
    }

    Tensor& Tensor::sum_collapse(const Tensor& other)
    {
        GNN_CHECK(dims_ == 2 && other.dims_ == 2);
        GNN_CHECK(other.shape_[0] == shape_[0] && shape_[1] == 1);

        kernels::sum_collapse(es_, other.es_, kernel_info(), other.kernel_info());
        return *this;
    }

    Tensor& Tensor::sum(const Tensor& other)
    {
        GNN_CHECK(dims_ == other.dims_);
        for (size_t i {}; i < dims_; ++i)
            GNN_CHECK(shape_[i] == other.shape_[i]);

        kernels::sum(es_, other.es_, kernel_info(), other.kernel_info(), count_);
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
        GNN_CHECK(dims_ == 2 && a.dims_ == 2 && b.dims_ == 2);

        unsigned int m {aT ? a.shape_[1] : a.shape_[0]};
        unsigned int k {aT ? a.shape_[0] : a.shape_[1]};
        unsigned int n {bT ? b.shape_[0] : b.shape_[1]};

        GNN_CHECK(k == (bT ? b.shape_[1] : b.shape_[0]));
        GNN_CHECK(shape_[0] == m && shape_[1] == n);
        GNN_CHECK(es_ != a.es_ && es_ != b.es_);

        if (!naive)
        {
            GNN_CHECK(strides_[0] == 1 && a.strides_[0] == 1 && b.strides_[0] == 1);

            float alpha {1.0f};
            float beta {0.0f};

            oneapi::mkl::blas::column_major::gemm(
                q,
                aT ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans,
                bT ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans,
                m, n, k,
                alpha,
                a.es_, a.strides_[1],
                b.es_, b.strides_[1],
                beta,
                es_, strides_[1]
            );

            return *this;
        }

        unsigned int ai {aT ? a.strides_[1] : a.strides_[0]};
        unsigned int ak {aT ? a.strides_[0] : a.strides_[1]};
        unsigned int bj {bT ? b.strides_[0] : b.strides_[1]};
        unsigned int bk {bT ? b.strides_[1] : b.strides_[0]};

        kernels::dot_naive(es_, a.es_, b.es_, m, n, k,
                strides_[0], strides_[1], ai, ak, bj, bk);

        return *this;
    }

    Tensor& Tensor::sig()
    {
        kernels::sig(es_, kernel_info(), count_);
        return *this;
    }

    Tensor& Tensor::tanh()
    {
        kernels::tanh(es_, kernel_info(), count_);
        return *this;
    }

    Tensor& Tensor::relu()
    {
        kernels::relu(es_, kernel_info(), count_);
        return *this;
    }

    Tensor& Tensor::leaky_relu(float slope)
    {
        kernels::leaky_relu(es_, kernel_info(), count_, slope);
        return *this;
    }

    Tensor& Tensor::elu(float alpha)
    {
        kernels::elu(es_, kernel_info(), count_, alpha);
        return *this;
    }

    Tensor& Tensor::softmax()
    {
        GNN_CHECK(dims_ == 2);
        kernels::softmax(es_, kernel_info());
        return *this;
    }

    Tensor& Tensor::conv(const Tensor& in, const Tensor& w, const Tensor& b, unsigned int stride)
    {
        GNN_CHECK(dims_ == 4 && in.dims_ == 4 && w.dims_ == 4);
        GNN_CHECK(w.shape_[2] == in.shape_[2] && shape_[2] == w.shape_[3]);
        GNN_CHECK(shape_[3] == in.shape_[3]);
        GNN_CHECK(in.is_contiguous() && is_contiguous() && w.is_contiguous());

        unsigned KX {w.shape_[0]}, KY {w.shape_[1]}, CI {w.shape_[2]}, CO {w.shape_[3]};
        unsigned K {KX * KY * CI}, OW {shape_[0]}, OH {shape_[1]};
        unsigned P {OW * OH * shape_[3]};

        float* col {scratch(0, (size_t) K * P)};
        float* tmp {scratch(1, (size_t) P * CO)};

        kernels::im2col(in.es_, col, KX, KY, CI, in.shape_[0], in.shape_[1], OW, OH, stride, K * P);

        oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                (std::int64_t) P, (std::int64_t) CO, (std::int64_t) K,
                1.0f, col, (std::int64_t) K, w.es_, (std::int64_t) K,
                0.0f, tmp, (std::int64_t) P);

        kernels::conv_unpermute_bias(tmp, b.es_, es_, OW * OH, CO, P);
        return *this;
    }

    Tensor& Tensor::conv_grad_b(const Tensor& delta)
    {
        GNN_CHECK(delta.dims_ == 4 && shape_[0] == delta.shape_[2]);

        fill(0.0f);
        kernels::conv_grad_b(es_, delta.es_, kernel_info(), delta.kernel_info());
        return *this;
    }

    Tensor& Tensor::conv_grad_w(const Tensor& in, const Tensor& delta, unsigned int stride)
    {
        GNN_CHECK(dims_ == 4 && in.is_contiguous() && delta.is_contiguous() && is_contiguous());

        unsigned KX {shape_[0]}, KY {shape_[1]}, CI {shape_[2]}, CO {shape_[3]};
        unsigned K {KX * KY * CI}, OW {delta.shape_[0]}, OH {delta.shape_[1]};
        unsigned P {OW * OH * delta.shape_[3]};

        float* col {scratch(0, (size_t) K * P)};
        float* dperm {scratch(1, (size_t) P * CO)};

        kernels::im2col(in.es_, col, KX, KY, CI, in.shape_[0], in.shape_[1], OW, OH, stride, K * P);
        kernels::conv_permute(delta.es_, dperm, OW * OH, CO, P);

        oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
                (std::int64_t) K, (std::int64_t) CO, (std::int64_t) P,
                1.0f, col, (std::int64_t) K, dperm, (std::int64_t) P,
                0.0f, es_, (std::int64_t) K);
        return *this;
    }

    Tensor& Tensor::conv_grad_in(const Tensor& delta, const Tensor& w, unsigned int stride)
    {
        GNN_CHECK(dims_ == 4 && delta.is_contiguous() && w.is_contiguous() && is_contiguous());

        unsigned KX {w.shape_[0]}, KY {w.shape_[1]}, CI {w.shape_[2]}, CO {w.shape_[3]};
        unsigned K {KX * KY * CI}, OW {delta.shape_[0]}, OH {delta.shape_[1]};
        unsigned P {OW * OH * delta.shape_[3]};

        float* dcol {scratch(0, (size_t) K * P)};
        float* dperm {scratch(1, (size_t) P * CO)};

        kernels::conv_permute(delta.es_, dperm, OW * OH, CO, P);

        oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                (std::int64_t) K, (std::int64_t) P, (std::int64_t) CO,
                1.0f, w.es_, (std::int64_t) K, dperm, (std::int64_t) P,
                0.0f, dcol, (std::int64_t) K);

        fill(0.0f);
        kernels::col2im(dcol, es_, KX, KY, CI, shape_[0], shape_[1], OW, OH, stride, K * P);
        return *this;
    }

    Tensor& Tensor::max_pool_grad(const Tensor& src, const Tensor& delta,
        size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_CHECK(dims_ == src.dims_ && dims_ == delta.dims_ && dims_ >= 2);
        for (size_t k {}; k < dims_; ++k)
            GNN_CHECK(shape_[k] == src.shape_[k]);

        fill(0.0f);
        kernels::max_pool_grad(es_, src.es_, delta.es_,
                kernel_info(), src.kernel_info(), delta.kernel_info(),
                delta.count_, fx, fy, sx, sy);
        return *this;
    }

    Tensor& Tensor::avg_pool_grad(const Tensor& delta, size_t fx, size_t fy, size_t sx, size_t sy)
    {
        GNN_CHECK(dims_ == delta.dims_ && dims_ >= 2);

        kernels::avg_pool_grad(es_, delta.es_, kernel_info(), delta.kernel_info(),
                count_, fx, fy, sx, sy);
        return *this;
    }

    Tensor& Tensor::dropout(const Tensor& src, float p, std::uint64_t seed)
    {
        GNN_CHECK(dims_ == src.dims_ && p >= 0.0f && p < 1.0f);
        for (size_t i {}; i < dims_; ++i)
            GNN_CHECK(shape_[i] == src.shape_[i]);
        kernels::dropout(es_, src.es_, kernel_info(), src.kernel_info(), count_, p, seed);
        return *this;
    }

    static void bn_dims(const Tensor& t, unsigned int& C, unsigned int& S, unsigned int& N)
    {
        GNN_CHECK((t.dims_ == 2 || t.dims_ == 4) && t.is_contiguous());
        C = t.dims_ == 4 ? t.shape_[2] : t.shape_[0];
        N = t.shape_[t.dims_ - 1];
        S = (unsigned int) (t.count_ / ((size_t) C * N));
    }

    Tensor& Tensor::batchnorm_train(const Tensor& in, const Tensor& gamma, const Tensor& beta,
            Tensor& mean, Tensor& var, Tensor& rmean, Tensor& rvar, float momentum, float eps)
    {
        unsigned int C, S, N;
        bn_dims(in, C, S, N);
        GNN_CHECK(mean.count_ == C && var.count_ == C && rmean.count_ == C && rvar.count_ == C);
        kernels::bn_stats(in.es_, mean.es_, var.es_, rmean.es_, rvar.es_, C, S, N, momentum);
        kernels::bn_apply(es_, in.es_, gamma.es_, beta.es_, mean.es_, var.es_, C, S, count_, eps);
        return *this;
    }

    Tensor& Tensor::batchnorm_eval(const Tensor& in, const Tensor& gamma, const Tensor& beta,
            const Tensor& rmean, const Tensor& rvar, float eps)
    {
        unsigned int C, S, N;
        bn_dims(in, C, S, N);
        GNN_CHECK(gamma.count_ == C && beta.count_ == C && rmean.count_ == C && rvar.count_ == C);
        kernels::bn_apply(es_, in.es_, gamma.es_, beta.es_, rmean.es_, rvar.es_, C, S, count_, eps);
        return *this;
    }

    Tensor& Tensor::batchnorm_grad_params(Tensor& gbeta, const Tensor& x, const Tensor& dy,
            const Tensor& mean, const Tensor& var, float eps)
    {
        unsigned int C, S, N;
        bn_dims(x, C, S, N);
        GNN_CHECK(dy.is_contiguous() && dy.count_ == x.count_ && count_ == C && gbeta.count_ == C);
        kernels::bn_grad_params(es_, gbeta.es_, x.es_, dy.es_, mean.es_, var.es_, C, S, N, eps);
        return *this;
    }

    Tensor& Tensor::batchnorm_grad_in(const Tensor& dy, const Tensor& x, const Tensor& gamma,
            const Tensor& ggamma, const Tensor& gbeta, const Tensor& mean, const Tensor& var, float eps)
    {
        unsigned int C, S, N;
        bn_dims(x, C, S, N);
        GNN_CHECK(is_contiguous() && count_ == x.count_ && dy.is_contiguous());
        kernels::bn_grad_in(es_, dy.es_, x.es_, gamma.es_, ggamma.es_, gbeta.es_,
                mean.es_, var.es_, C, S, count_, (float) S * N, eps);
        return *this;
    }

    Tensor& Tensor::flip_h()
    {
        GNN_CHECK(dims_ == 4 && shape_[0] >= 2);

        size_t count {(size_t) (shape_[0] / 2) * shape_[1] * shape_[2] * shape_[3]};
        kernels::flip_h(es_, kernel_info(), count, ++tensor_rand_seed);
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
        q.memcpy(h_es, es_, extent * sizeof(float)).wait();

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
