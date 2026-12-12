#include "gtensor.h"

namespace gnn
{
    //constructors + ro5
    Tensor::~Tensor()
    {
        if (owns_ && es_) sycl::free(es_, q);
    }

    // TODO: switch once we port stride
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
        GNN_ASSERT(es_);
        q.memcpy(es_, other.es_, count_ * sizeof(float)).wait();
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
            if (owns_ && es_) sycl::free(es_, q);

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
        GNN_ASSERT(n_dims > 0 && n_dims <= max_dims);

        for (size_t i {}; i < n_dims; ++i)
        {
            shape_[i] = shape[i];
            count_ *= shape[i];
        }

        strides_[0] = 1;
        for (size_t j {}; ++j < n_dims;)
            strides_[j] = strides_[j - 1] * shape_[j - 1];

        es_ = sycl::malloc_device<float>(count_, q);
        GNN_ASSERT(es_);
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims) :
        Tensor(dims.begin(), dims.size()) {}

    Tensor::Tensor(std::initializer_list<unsigned int> dims, std::initializer_list<float> data) :
        Tensor(dims)
    {
        GNN_ASSERT(data.size() == count_);
        q.memcpy(es_, data.begin(), count_ * sizeof(float)).wait();
    }

    Tensor::Tensor(std::initializer_list<unsigned int> dims, const float* host_data) :
        Tensor(dims)
    {
        q.memcpy(es_, host_data, count_ * sizeof(float)).wait();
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
