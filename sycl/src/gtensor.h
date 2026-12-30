#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <sycl/sycl.hpp>
#include <stdexcept>
#include <string>

#ifndef GNN_ASSERT
#include <cassert>
#define GNN_ASSERT assert
#endif //GNN_ASSERT

#define GNN_CHECK(cond) \
    do { if (!(cond)) throw std::runtime_error( \
        std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": check failed: " #cond); } while (0)

namespace gnn
{
    inline std::uint64_t tensor_rand_seed {0x72107ULL};
    constexpr size_t max_dims {5};

    inline sycl::queue q {sycl::property::queue::in_order()};

    void set_seed(std::uint64_t seed);

    inline std::uint64_t splitmix64(std::uint64_t x)
    {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return (x ^ (x >> 31));
    }

    inline float rand_float(std::uint64_t seed, std::uint64_t i)
    {
        std::uint64_t r {splitmix64(splitmix64(seed) ^ i)};
        return (float) ((r >> 40) * (1.f / 16777216.f));
    }

    inline void atomic_add(float* p, float v)
    {
        sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> a {*p};
        a.fetch_add(v);
    }

    #define TENSOR_PRINT(t) (t).print(#t)
    #define TENSOR_INFO(t) (t).info(#t)

    struct KernelTensorInfo
    {
        unsigned int dims_;
        unsigned int shape_[max_dims];
        unsigned int strides_[max_dims];
    };

    struct Tensor
    {
        bool owns_ {true};
        unsigned int dims_ {};
        size_t count_ {};
        unsigned int shape_[max_dims] {};
        unsigned int strides_[max_dims] {};
        float* es_ {};

        Tensor(const Tensor& other);
        Tensor(Tensor&& other) noexcept;
        Tensor& operator=(const Tensor& other);
        Tensor& operator=(Tensor&& other) noexcept;
        ~Tensor();

        Tensor() = default;
        Tensor(const unsigned int* shape, size_t n_dims);
        Tensor(std::initializer_list<unsigned int> dims);
        Tensor(std::initializer_list<unsigned int> dims, std::initializer_list<float> data);
        Tensor(std::initializer_list<unsigned int> dims, const float* data);

        Tensor reshape(std::initializer_list<unsigned int> dims) const;
        Tensor slice(unsigned int dim, unsigned int start, unsigned int len) const;
        Tensor& copy_from(const Tensor& src);
        bool is_contiguous() const;
        void same_structure(const Tensor& other) const;
        Tensor& fill(float n);
        Tensor& rand(float low = 0.0f, float high = 1.0f);
        Tensor& pad(const Tensor& src, float p_num = 0.0f, unsigned int p_size = 1);
        Tensor& random_shift(const Tensor& src, unsigned int p);
        Tensor& cutout(unsigned int len);
        Tensor& sgd(const Tensor& g, float rate, float wd = 0.0f);
        Tensor& momentum(const Tensor& g, Tensor& v, float rate, float wd = 0.0f);
        Tensor& adam(const Tensor& g, Tensor& m1, Tensor& m2, size_t t, float b1 = 0.9f,
                    float b2 = 0.999f, float rate = 1e-3f, float eps = 1e-8f, float wd = 0.0f);
        Tensor& max_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy);
        Tensor& avg_pool(const Tensor& src, size_t fx, size_t fy, size_t sx, size_t sy);
        Tensor& sum_bias(const Tensor& other);
        Tensor& sum_collapse(const Tensor& other);
        Tensor& sum(const Tensor& other);
        Tensor& operator+=(const Tensor& other) { return sum(other); }
        Tensor operator+(const Tensor& other) const;
        Tensor& dot(const Tensor& a, const Tensor& b, bool aT = false, bool bT = false, bool naive = false);
        Tensor& sig();
        Tensor& tanh();
        Tensor& relu();
        Tensor& leaky_relu(float slope = 1e-2f);
        Tensor& elu(float alpha = 1.0f);
        Tensor& softmax();
        KernelTensorInfo kernel_info() const;
        Tensor& conv(const Tensor& in, const Tensor& w, const Tensor& b, unsigned int stride = 1);
        Tensor& conv_grad_b(const Tensor& delta);
        Tensor& conv_grad_w(const Tensor& in, const Tensor& delta, unsigned int stride = 1);
        Tensor& conv_grad_in(const Tensor& delta, const Tensor& w, unsigned int stride = 1);
        Tensor& max_pool_grad(const Tensor& src, const Tensor& delta, size_t fx, size_t fy, size_t sx, size_t sy);
        Tensor& avg_pool_grad(const Tensor& delta, size_t fx, size_t fy, size_t sx, size_t sy);
        Tensor& dropout(const Tensor& src, float p, std::uint64_t seed);
        Tensor& batchnorm_train(const Tensor& in, const Tensor& gamma, const Tensor& beta,
                Tensor& mean, Tensor& var, Tensor& rmean, Tensor& rvar,
                float momentum, float eps);
        Tensor& batchnorm_eval(const Tensor& in, const Tensor& gamma, const Tensor& beta,
                const Tensor& rmean, const Tensor& rvar, float eps);
        Tensor& batchnorm_grad_params(Tensor& gbeta, const Tensor& x, const Tensor& dy,
                const Tensor& mean, const Tensor& var, float eps);
        Tensor& batchnorm_grad_in(const Tensor& dy, const Tensor& x, const Tensor& gamma,
                const Tensor& ggamma, const Tensor& gbeta,
                const Tensor& mean, const Tensor& var, float eps);
        Tensor& flip_h();
        void info(const char* name) const;
        void print(const char* name) const;
    };
} //namespace gnn
