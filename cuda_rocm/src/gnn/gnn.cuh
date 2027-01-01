#pragma once
#include <utility>
#include <vector>
#include "gtensor.cuh"

namespace gnn
{
    #define NN_PRINT(nn) (nn).nn_print(#nn)

    enum class Optimizer
    {
        SGD,
        SGDMomentum,
        Adam
    }; //enum optimizer

    enum class LayerType
    {
        Dense,
        Conv,
        MaxPool,
        AvgPool,
        Flatten,
        Pad,
        BatchNorm,
        Dropout,
        Add,
        Project
    }; //enum layertype

    enum class Loss
    {
        CrossEntropy,
        MSE
    };

    struct Layer
    {
        LayerType type_ {};
        unsigned int out_ {};
        unsigned int kx_ {}, ky_ {}, stride_ {1};
        unsigned int fx_ {}, fy_ {}, sx_ {}, sy_ {};
        unsigned int pad_ {};
        unsigned int back_ {};
        size_t from_ {};
        float p_ {0.5f};
        std::uint64_t seed_ {};
        bool activate_ {true};
        Tensor w_, b_;
        Tensor rm_, rv_;
        Tensor bm_, bv_;

        bool has_params() const
        { 
            return type_ == LayerType::Dense || type_ == LayerType::Conv ||
                type_ == LayerType::BatchNorm || type_ == LayerType::Project;
        }
    }; //struct layer

    Layer dense_layer(unsigned int out, bool activate = {true});
    Layer conv_layer(unsigned int out, unsigned int kx, unsigned int ky, unsigned int stride = {1}, bool activate = {true});
    Layer max_pool_layer(unsigned int f, unsigned int s);
    Layer avg_pool_layer(unsigned int f, unsigned int s);
    Layer flatten_layer();
    Layer pad_layer(unsigned int p);
    Layer batchnorm_layer(bool activate = {true});
    Layer dropout_layer(float p);
    Layer residual_layer(unsigned int back, bool activate = {true});
    Layer projection_layer(unsigned int back, unsigned int stride, bool activate = {true});

    // TODO: may make more specific constructors for pool with diff x and y

    struct NN
    {
        size_t count_ {};
        unsigned int batch_ {};
        std::vector<unsigned int> in_shape_;
        std::vector<Layer> layers_;
        std::vector<Tensor> a_;
        Tensor dc_ {1};
        Tensor stage_ {};
        bool flip_ {false};
        Tensor fl_;
        unsigned int shift_ {0};
        float wd_ {0.0f};
        bool training_ {false};
        bool grad_check_ {false};
        bool initialized_ {false};
        bool verbose_ {true};
        unsigned int cutout_ {};
        float smooth_ {0.0f};
        float slope_ {1e-2f};
        Loss loss_ {Loss::CrossEntropy};
        std::vector<NN> state_;
        size_t t_ {};

        NN(const std::vector<unsigned int>& in_shape, std::vector<Layer> layers, unsigned int batch);

        Tensor& input() { return a_.front(); };
        Tensor& output() { return a_.back(); };

        void nn_load_batch(const Tensor& src);
        void nn_rand(float low = {0.0f}, float high = {1.0f});
        void nn_rand_he();
        void nn_fill(float n);
        void nn_forward();
        float nn_cost(const Tensor& ti, const Tensor& to);
        void finite_diff(NN& g, const Tensor& ti, const Tensor& to, float eps = {1e-3f});
        void backprop(NN& g, const Tensor& ti, const Tensor& to);
        void nn_sgd(const NN& g, float rate);
        void nn_momentum(const NN& g, NN& v, float rate);
        void nn_adam(const NN& g, NN& m1, NN& m2, size_t t, float rate = {1e-3f});
        float wd_for(const Layer& l) const { return l.type_ == LayerType::BatchNorm ? 0.0f : wd_; }
        void nn_train(const Tensor& ti, const Tensor& to, size_t epochs, float rate, Optimizer opt,
                const Tensor* vi = nullptr, const Tensor* vo = nullptr, size_t e_print = {10});
        float nn_test(const Tensor& ti, const Tensor& to);
        void nn_infer(const Tensor& ti);
        Tensor nn_predict(const Tensor& ti);
        void nn_print(const char* name);
        void nn_init_state();
        void nn_save(const char* path, bool with_state = {false}) const;
        static NN nn_load(const char* path, unsigned int batch = {0});
    }; //struct nn
} //namespace gnn
