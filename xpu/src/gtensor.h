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

    inline sycl::queue q {sycl::property::queue::in_order()};

    struct Tensor
    {
        bool owns_ {true};
        unsigned int dims_ {};
        size_t count_ {};
        unsigned int shape_[max_dims] {};
        unsigned int strides_[max_dims] {};
        float* es_ {};

        // TODO: ro5
        ~Tensor();

        // TODO: other constructors
        Tensor() = default;
        Tensor(std::initializer_list<unsigned int> dims);

        void print(const char* name);
    };
}
