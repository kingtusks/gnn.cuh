#include "tests.cuh"
#include "../gnn.cuh"

#include <string>
#include <vector>
#include "../../../datasets/mnist/mnist.h"
#include "../../../datasets/cifar_x/cifar_x.h"

namespace tests
{
    void test_xor()
    {
        gnn::Tensor ti({2, 4}, {0,0,  0,1,  1,0,  1,1});
        gnn::Tensor to({2, 4}, {1,0,  0,1,  0,1,  1,0});

        gnn::NN nn({2}, {gnn::dense_layer(8), gnn::dense_layer(2)}, 4);
        nn.nn_train(ti, to, 2000, 1e-2f, gnn::Optimizer::Adam);
        nn.nn_test(ti, to);
    }

    void test_dense_mnist()
    {
        const unsigned int n_train {60000}, n_test {10000};

        std::vector<float> tr {MNIST::mnist_load_td(
            "../datasets/mnist/data/train-images.idx3-ubyte",
            "../datasets/mnist/data/train-labels.idx1-ubyte", n_train)};
        std::vector<float> te {MNIST::mnist_load_td(
            "../datasets/mnist/data/t10k-images.idx3-ubyte",
            "../datasets/mnist/data/t10k-labels.idx1-ubyte", n_test)};

        gnn::Tensor train({794, n_train}, tr.data());
        gnn::Tensor test({794, n_test}, te.data());

        gnn::Tensor ti = train.slice(0, 0, 784);
        gnn::Tensor to = train.slice(0, 784, 10);
        gnn::Tensor vi = test.slice(0, 0, 784);
        gnn::Tensor vo = test.slice(0, 784, 10);

        gnn::NN nn({784}, {gnn::dense_layer(128), gnn::dense_layer(64), gnn::dense_layer(10)}, 256);
        nn.nn_train(ti, to, 100, 1e-1f, gnn::Optimizer::SGDMomentum);
        nn.nn_test(vi, vo);
    }

    void test_conv_mnist()
    {
        const unsigned int n_train {60000}, n_test {10000};

        std::vector<float> tr {MNIST::mnist_load_td(
            "../datasets/mnist/data/train-images.idx3-ubyte",
            "../datasets/mnist/data/train-labels.idx1-ubyte", n_train)};
        std::vector<float> te {MNIST::mnist_load_td(
            "../datasets/mnist/data/t10k-images.idx3-ubyte",
            "../datasets/mnist/data/t10k-labels.idx1-ubyte", n_test)};

        gnn::Tensor train({794, n_train}, tr.data());
        gnn::Tensor test({794, n_test}, te.data());

        gnn::Tensor ti = train.slice(0, 0, 784);
        gnn::Tensor to = train.slice(0, 784, 10);
        gnn::Tensor vi = test.slice(0, 0, 784);
        gnn::Tensor vo = test.slice(0, 784, 10);

        const unsigned int batch {128};
        const size_t epochs {30};

        gnn::NN nn({28, 28, 1},
                {gnn::conv_layer(16, 3, 3), gnn::max_pool_layer(2, 2),
                    gnn::conv_layer(32, 3, 3), gnn::max_pool_layer(2, 2),
                    gnn::flatten_layer(), gnn::dense_layer(10)}, batch);

        nn.nn_train(ti, to, epochs, 1e-3f, gnn::Optimizer::Adam);
        nn.nn_test(vi, vo);
    }

    void test_cifar_10()
    {
        const unsigned int n_train {50000}, n_test {10000};
        const unsigned int classes {10};
        const std::string d {"../datasets/cifar_x/data/cifar_10/"};

        std::vector<uint8_t> tl, tr, vl, vr;
        for (int b {1}; b <= 5; ++b)
            Cifar::load_cifar((d + "data_batch_" + std::to_string(b) + ".bin").c_str(), 1, tl, tr);
        Cifar::load_cifar((d + "test_batch.bin").c_str(), 1, vl, vr);

        if (tl.size() != n_train || vl.size() != n_test) { printf("failed to load cifar-10\n"); return; }

        std::vector<float> trd {Cifar::cifar_build_td(tl, tr, classes)};
        std::vector<float> ted {Cifar::cifar_build_td(vl, vr, classes)};

        const unsigned int stride {3072 + classes};
        gnn::Tensor train({stride, n_train}, trd.data());
        gnn::Tensor test({stride, n_test}, ted.data());

        gnn::Tensor ti = train.slice(0, 0, 3072);
        gnn::Tensor to = train.slice(0, 3072, classes);
        gnn::Tensor vi = test.slice(0, 0, 3072);
        gnn::Tensor vo = test.slice(0, 3072, classes);

        const unsigned int batch {64};
        const size_t epochs {60};

        gnn::NN nn({32, 32, 3},
            {gnn::pad_layer(1), gnn::conv_layer(32, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(32, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2), gnn::dropout_layer(0.2f),
            gnn::pad_layer(1), gnn::conv_layer(64, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(64, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2), gnn::dropout_layer(0.3f),
            gnn::pad_layer(1), gnn::conv_layer(128, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(128, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2), gnn::dropout_layer(0.4f),
            gnn::flatten_layer(), gnn::dense_layer(256), gnn::dropout_layer(0.5f),
            gnn::dense_layer(classes)}, batch);

        nn.flip_ = true;
        nn.shift_ = 4;
        nn.wd_ = 1e-2f;
        nn.nn_train(ti, to, epochs, 1e-3f, gnn::Optimizer::Adam);
        nn.flip_ = false;
        nn.shift_ = 0;

        nn.nn_test(vi, vo);
    }

    void test_cifar_100()
    {
        const unsigned int n_train {50000}, n_test {10000};
        const unsigned int classes {100};
        const std::string d {"../datasets/cifar_x/data/cifar_100/"};

        std::vector<uint8_t> tl, tr, vl, vr;
        Cifar::load_cifar((d + "train.bin").c_str(), 2, tl, tr);
        Cifar::load_cifar((d + "test.bin").c_str(), 2, vl, vr);

        if (tl.size() != n_train || vl.size() != n_test) { printf("failed to load cifar-100\n"); return; }

        std::vector<float> trd {Cifar::cifar_build_td(tl, tr, classes)};
        std::vector<float> ted {Cifar::cifar_build_td(vl, vr, classes)};

        const unsigned int stride {3072 + classes};
        gnn::Tensor train({stride, n_train}, trd.data());
        gnn::Tensor test({stride, n_test}, ted.data());

        gnn::Tensor ti = train.slice(0, 0, 3072);
        gnn::Tensor to = train.slice(0, 3072, classes);
        gnn::Tensor vi = test.slice(0, 0, 3072);
        gnn::Tensor vo = test.slice(0, 3072, classes);

        const unsigned int batch {128};
        const size_t epochs {40};

        gnn::NN nn({32, 32, 3},
            {gnn::pad_layer(1), gnn::conv_layer(32, 3, 3), gnn::pad_layer(1), gnn::conv_layer(32, 3, 3),
            gnn::max_pool_layer(2, 2),
            gnn::pad_layer(1), gnn::conv_layer(64, 3, 3), gnn::pad_layer(1), gnn::conv_layer(64, 3, 3),
            gnn::max_pool_layer(2, 2),
            gnn::pad_layer(1), gnn::conv_layer(128, 3, 3), gnn::pad_layer(1), gnn::conv_layer(128, 3, 3),
            gnn::max_pool_layer(2, 2),
            gnn::flatten_layer(), gnn::dense_layer(256), gnn::dense_layer(classes)}, batch);

        nn.flip_ = true;
        nn.shift_ = 4;
        nn.wd_ = 1e-2f;
        nn.nn_train(ti, to, epochs, 1e-3f, gnn::Optimizer::Adam);
        nn.flip_ = false;
        nn.shift_ = 0;
    }

    static float max_diff(const gnn::Tensor& a, const gnn::Tensor& b)
    {
        std::vector<float> ha(a.count_), hb(b.count_);
        CUDA_CHECK(cudaMemcpy(ha.data(), a.es_, a.count_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), b.es_, b.count_ * sizeof(float), cudaMemcpyDeviceToHost));
        float m {};
        for (size_t i {}; i < ha.size(); ++i) m = fmaxf(m, fabsf(ha[i] - hb[i]));
        return m;
    }

    void test_grad_bn()
    {
        const unsigned int B {4};
        gnn::Tensor ti({64, B});
        ti.rand(0.0f, 1.0f);
        float lbl[] {1,0,0, 0,1,0, 0,0,1, 1,0,0};
        gnn::Tensor to({3, B}, lbl);

        gnn::NN nn({8, 8, 1},
            {gnn::conv_layer(2, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2), gnn::flatten_layer(), gnn::dense_layer(3)}, B);
        nn.nn_rand_he();

        gnn::NN g1 {nn}, g2 {nn};
        nn.finite_diff(g1, ti, to, 1e-2f);
        nn.backprop(g2, ti, to);

        for (size_t i {}; i < nn.count_; ++i)
            if (nn.layers_[i].has_params())
                printf("layer %zu  w diff: %g  b diff: %g\n", i,
                    max_diff(g1.layers_[i].w_, g2.layers_[i].w_),
                    max_diff(g1.layers_[i].b_, g2.layers_[i].b_));
    }
}
