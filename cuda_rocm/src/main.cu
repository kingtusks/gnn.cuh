#include "gnn.cuh"
#include "../../datasets/mnist/mnist.h"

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

int main()
{
#if 1
    test_conv_mnist();
#else
    test_dense_mnist();
#endif
    return 0;
}
