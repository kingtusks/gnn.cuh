#include "tests.h"
#include <gnn/gnn.h>
#include "blocks.cuh"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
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

        gnn::Tensor ti_tr = ti.slice(1, 0, 45000);
        gnn::Tensor to_tr = to.slice(1, 0, 45000);
        gnn::Tensor ti_va = ti.slice(1, 45000, 5000);
        gnn::Tensor to_va = to.slice(1, 45000, 5000);

        const unsigned int batch {64};
        const size_t epochs {60};

        gnn::NN nn({32, 32, 3},
            {gnn::pad_layer(1), gnn::conv_layer(32, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(32, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2),
            gnn::pad_layer(1), gnn::conv_layer(64, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(64, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2),
            gnn::pad_layer(1), gnn::conv_layer(128, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::pad_layer(1), gnn::conv_layer(128, 3, 3, 1, false), gnn::batchnorm_layer(),
            gnn::max_pool_layer(2, 2),
            gnn::flatten_layer(), gnn::dense_layer(256), gnn::dropout_layer(0.5f),
            gnn::dense_layer(classes)}, batch);

        nn.flip_ = true;
        nn.shift_ = 4;
        nn.wd_ = 1e-2f;
        nn.nn_train(ti_tr, to_tr, epochs, 1e-3f, gnn::Optimizer::Adam, &ti_va, &to_va);
        nn.flip_ = false;
        nn.shift_ = 0;

        nn.nn_test(vi, vo);
        nn.nn_save("cifar10_bn.gnn");
        gnn::NN loaded {gnn::NN::nn_load("cifar10_bn.gnn")};
        nn.nn_test(vi, vo);
        loaded.nn_test(vi, vo);
    }

    void test_cifar_10_res()
    {
        const bool final_run {false};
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

        gnn::Tensor ti_tr = ti.slice(1, 0, 45000);
        gnn::Tensor to_tr = to.slice(1, 0, 45000);
        gnn::Tensor ti_va = ti.slice(1, 45000, 5000);
        gnn::Tensor to_va = to.slice(1, 45000, 5000);

        const unsigned int batch {64};
        const size_t epochs {150};

        std::vector<gnn::Layer> v;
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(32, 3, 3, 1, false));
        v.push_back(gnn::batchnorm_layer());
        res_block(v, 32);
        v.push_back(gnn::max_pool_layer(2, 2));
        stage(v, 64);
        stage(v, 128);
        v.push_back(gnn::avg_pool_layer(4, 4));
        v.push_back(gnn::flatten_layer());
        v.push_back(gnn::dense_layer(classes));

        gnn::NN nn({32, 32, 3}, std::move(v), batch);

        nn.flip_ = true;
        nn.shift_ = 4;
        nn.wd_ = 1e-2f;
        nn.cutout_ = 8;
        nn.smooth_ = 0.1f;

        if (!final_run)
        {
            nn.nn_train(ti_tr, to_tr, epochs, 1e-3f, gnn::Optimizer::Adam, &ti_va, &to_va, 3);
        }
        else
        {
            nn.nn_train(ti, to, epochs, 1e-3f, gnn::Optimizer::Adam);
            nn.flip_ = false; nn.shift_ = 0; nn.cutout_ = 0; nn.smooth_ = 0;
            nn.nn_test(vi, vo);
            nn.nn_save("cifar10_res.gnn");
        }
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
}
