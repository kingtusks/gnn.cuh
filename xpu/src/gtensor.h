#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <sycl/sycl.hpp>
#ifndef GNN_ASSERT
#include <cassert>
#define GNN_ASSERT assert
#endif //GNN_ASSERT

namespace gnn
{
    inline std::uint64_t tensor_rand_seed {0x457ULL};
    constexpr size_t max_dims {5};

    //in_order is to help replicate cuda
    inline sycl::queue q {sycl::property::queue::in_order()};

    #define TENSOR_PRINT(t) (t).print(#t)
    #define TENSOR_INFO(t) (t).info(#t)

    struct KernelTensorInfo
    {
        unsigned int dims_;
        unsigned int shape_[max_dims];
        unsigned int strides_[max_dims];
    }; //struct KernelTensorInfo

    struct Tensor
    {
        bool owns_ {true};
        unsigned int dims_ {};
        size_t count_ {};
        unsigned int shape_[max_dims] {};
        unsigned int strides_[max_dims] {};
        float* es_ {};

        //cc, mc, ca, ma, d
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
        KernelTensorInfo kernel_info() const;
        void info(const char* name) const;
        void print(const char* name) const;
    }; //struct Tensor
} //namespace gnn
