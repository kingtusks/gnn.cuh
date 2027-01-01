# gnn

A neural network library written from scratch in CUDA C++ (with a matching SYCL port). It has a strided GPU tensor type, dense and convolutional layers, batch normalization, dropout, residual connections with projection shortcuts, cross-entropy and mean squared error losses, three optimizers, data augmentation, and resumable model save/load. It trains MNIST, CIFAR-10 and CIFAR-100 classifiers end to end.

The only dependencies are the CUDA toolkit with cuBLAS (CUDA build) or Intel oneAPI with oneMKL (SYCL build). There is no autograd: every layer has a hand-written forward and backward pass, checked against finite differences.

## Contents

- [Features](#features)
- [Results](#results)
- [Using gnn in your project](#using-gnn-in-your-project)
- [Project layout](#project-layout)
- [Build and run](#build-and-run)
- [Quick start](#quick-start)
- [API overview](#api-overview)
- [Error handling](#error-handling)
- [How it works](#how-it-works)
- [Model files](#model-files)
- [Testing](#testing)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

## Features

**Tensor**
- Up to 5 dimensions, `float` only, device memory only.
- Dimension 0 varies fastest in memory. A batch of vectors is $\{\text{features}, N\}$, and an image batch is $\{W, H, C, N\}$.
- Strided, non-owning views: `slice` and `reshape` share the parent's buffer, so cutting a dataset into batches or splitting inputs from labels copies nothing.
- Full rule of five. Copying always produces a contiguous owner, even when the source is a view.

**Layers**

| Layer | Constructor | Notes |
|---|---|---|
| Dense | `dense_layer(out)` | cuBLAS matrix multiply |
| Convolution | `conv_layer(out, kx, ky, stride)` | im2col plus cuBLAS, "valid" padding |
| Max pooling | `max_pool_layer(f, s)` | |
| Average pooling | `avg_pool_layer(f, s)` | `avg_pool_layer(4, 4)` on a $4\times4$ map is global average pooling |
| Flatten | `flatten_layer()` | $\{W,H,C,N\} \to \{WHC, N\}$ |
| Pad | `pad_layer(p)` | zero padding on the first two dimensions, for "same" convolutions |
| Batch norm | `batchnorm_layer()` | running statistics for eval mode, saved with the model |
| Dropout | `dropout_layer(p)` | inverted dropout, no mask is stored |
| Residual add | `residual_layer(back)` | adds the activation `back` layers earlier, then optionally activates |
| Projection shortcut | `projection_layer(back, stride)` | like residual add, but passes the skip through a strided $1\times1$ convolution |

With the default cross-entropy loss, the final layer is followed by softmax. With `Loss::MSE`, its raw values are the output. Hidden layers use leaky ReLU when their `activate` flag is set.

**Training**
- Losses: cross-entropy (classification) and mean squared error (regression).
- Optimizers: SGD, SGD with momentum, Adam. Weight decay is decoupled (AdamW style for Adam) and is not applied to biases or batch norm parameters.
- Cosine learning-rate decay.
- Augmentation (training only): random horizontal flip, random shift (pad-and-crop), cutout.
- Label smoothing.
- Optional validation accuracy during training.
- `nn_save` / `nn_load` store the architecture along with the weights, so a loaded model rebuilds itself. Optimizer state can be saved too, so training can resume.

**Backends**
- `cuda_rocm/`: CUDA with cuBLAS.
- `sycl/`: SYCL with oneMKL, same file structure and function names, and the same model file format.

## Results

Numbers from my runs. "Test" means the 10,000-image test set, "val" means 5,000 training images held out for validation. Evaluation skips the last partial batch, so the sample count is slightly under the full set.

| Task | Network | Accuracy |
|---|---|---|
| MNIST | dense 784-128-64-10, SGD | about 98.0% (test) |
| MNIST | conv 16, pool, conv 32, pool, dense, Adam | about 98.7 to 98.9% (test) |
| CIFAR-10 | conv stack with batch norm and dropout, flip and shift, weight decay | 90.0% (test, measured while tuning on it) |
| CIFAR-10 | residual net, batch norm, global average pooling, flip, shift, cutout, label smoothing, Adam, 150 epochs | 91.5% (val) |

The 91.5% figure is a validation number, so it should not be compared directly with the test-set rows. The 90.0% row was also chosen while watching the test set, which makes it slightly optimistic.

## Using gnn in your project

These steps are for the CUDA build. Your sources that include gnn must be `.cu` files, and your project must enable the `CUDA` language. CMake 3.24 or newer is required.

### FetchContent

CMake downloads the tagged source and builds it with your project:

```cmake
cmake_minimum_required(VERSION 3.24)
project(myapp LANGUAGES CXX CUDA)

include(FetchContent)
FetchContent_Declare(gnn
    GIT_REPOSITORY https://github.com/kingtusks/gnn.cuh
    GIT_TAG v0.1.0
    SOURCE_SUBDIR cuda_rocm)
FetchContent_MakeAvailable(gnn)

add_executable(myapp main.cu)
target_link_libraries(myapp PRIVATE gnn::gnn)
```

### find_package

Install gnn once:

```bash
cd cuda_rocm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix /path/to/gnn-install
```

Then in your project, and configure it with `-DCMAKE_PREFIX_PATH=/path/to/gnn-install`:

```cmake
find_package(gnn 0.1 REQUIRED)
target_link_libraries(myapp PRIVATE gnn::gnn)
```

In both cases the header is `#include <gnn/gnn.cuh>`.

## Project layout

```
gnn/
  cuda_rocm/
    CMakeLists.txt
    run.sh  test.sh
    cmake/gnnConfig.cmake        used by find_package
    src/
      gnn/                       the library
        gtensor.cuh  gtensor.cu  Tensor, GPU kernels, cuBLAS calls
        gnn.cuh      gnn.cu      Layer, NN, training, save/load
        helpers/gerror.h         error types and checks
      main.cu                    picks which experiment to run
      tests/
        tests.cuh    tests.cu    training experiments
        checks.cu                automated checks run by ctest
        blocks.cuh               residual block helpers
  sycl/                          same layout with .h and .cpp extensions
  datasets/
    mnist/    mnist.h    mnist.cpp    data/
    cifar_x/  cifar_x.h  cifar_x.cpp  data/cifar_10  data/cifar_100
  LICENSE
  CHANGELOG.md
```

## Build and run

### CUDA

Requirements: CUDA toolkit (12.x tested) with cuBLAS, CMake 3.24 or newer, a C++17 compiler.

```bash
cd cuda_rocm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/gnn
```

or `./run.sh`. This builds the library, the experiment program `gnn` (edit `src/main.cu` to choose an experiment) and the checks. The last two are only built when this repository is the top-level project.

The GPU architecture defaults to `native`. To target a specific card, pass its compute capability:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=61   # 61 = Pascal (GTX 1060)
```

### SYCL

Requirements: Intel oneAPI DPC++ compiler (`icpx`) and oneMKL.

```bash
cd sycl
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build/gnn
```

The queue is in-order, which matches CUDA's default stream. `sycl-ls` lists the devices SYCL can see, and `ONEAPI_DEVICE_SELECTOR` picks one.

### Datasets

Download and unpack into `datasets/`:

- MNIST: `train-images.idx3-ubyte`, `train-labels.idx1-ubyte`, `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte` in `datasets/mnist/data/`.
- CIFAR-10 (binary version): `data_batch_1.bin` to `data_batch_5.bin` and `test_batch.bin` in `datasets/cifar_x/data/cifar_10/`.
- CIFAR-100 (binary version): `train.bin` and `test.bin` in `datasets/cifar_x/data/cifar_100/`.

Paths in the code are relative to the directory the binary runs from, which is `cuda_rocm/` or `sycl/`. See [References](#references) for download links.

## Quick start

```cpp
#include <gnn/gnn.cuh>

int main()
{
    // 2 inputs per sample, 4 samples, one column per sample
    gnn::Tensor ti({2, 4}, {0,0,  0,1,  1,0,  1,1});
    gnn::Tensor to({2, 4}, {1,0,  0,1,  0,1,  1,0});     // one-hot labels for XOR

    gnn::NN nn({2}, {gnn::dense_layer(8), gnn::dense_layer(2)}, 4);   // input shape, layers, batch
    nn.nn_train(ti, to, 2000, 1e-2f, gnn::Optimizer::Adam);
    nn.nn_test(ti, to);
}
```

A convolutional network on 28x28 images:

```cpp
gnn::NN nn({28, 28, 1},
           {gnn::conv_layer(16, 3, 3), gnn::max_pool_layer(2, 2),
            gnn::conv_layer(32, 3, 3), gnn::max_pool_layer(2, 2),
            gnn::flatten_layer(), gnn::dense_layer(10)}, 128);

nn.nn_train(ti, to, 30, 1e-3f, gnn::Optimizer::Adam);
nn.nn_test(vi, vo);
```

`ti` and `vi` are $\{784, N\}$ inputs. The network reshapes each batch to $\{28, 28, 1, \text{batch}\}$ itself.

A residual block is a few layers followed by an `Add` that points back at the block's input:

```cpp
void res_block(std::vector<gnn::Layer>& v, unsigned int ch)
{
    v.push_back(gnn::pad_layer(1));
    v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));   // no activation, the norm comes next
    v.push_back(gnn::batchnorm_layer());
    v.push_back(gnn::pad_layer(1));
    v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
    v.push_back(gnn::batchnorm_layer(false));           // no activation before the add
    v.push_back(gnn::residual_layer(6));                // adds the block input, then leaky ReLU
}
```

The 6 counts the layers inside the block. If you add or remove a layer there, change it.

To change the channel count or resolution inside a residual block, end it with a projection shortcut:

```cpp
void down_block(std::vector<gnn::Layer>& v, unsigned int ch)
{
    v.push_back(gnn::pad_layer(1));
    v.push_back(gnn::conv_layer(ch, 3, 3, 2, false));   // stride 2 halves width and height
    v.push_back(gnn::batchnorm_layer());
    v.push_back(gnn::pad_layer(1));
    v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
    v.push_back(gnn::batchnorm_layer(false));
    v.push_back(gnn::projection_layer(6, 2));           // same stride on the skip path
}
```

Training with augmentation and regularization:

```cpp
nn.flip_ = true;         // random horizontal flips
nn.shift_ = 4;           // random shifts of up to 4 pixels
nn.cutout_ = 8;          // zero a random 8x8 square
nn.wd_ = 1e-2f;          // weight decay
nn.smooth_ = 0.1f;       // label smoothing
nn.nn_train(ti, to, 150, 1e-3f, gnn::Optimizer::Adam, &vi, &vo);
```

Turn the augmentation flags off again before calling `nn_test`.

Saving and loading:

```cpp
nn.nn_save("model.gnn");
gnn::NN loaded {gnn::NN::nn_load("model.gnn")};          // same architecture and weights
gnn::NN single {gnn::NN::nn_load("model.gnn", 1)};       // same weights, batch size 1
```

Getting predictions:

```cpp
gnn::Tensor probs {loaded.nn_predict(vi)};              // {classes, N}
```

Resuming training. Pass `true` to `nn_save` to also store the optimizer's buffers:

```cpp
nn.nn_save("checkpoint.gnn", true);
gnn::NN resumed {gnn::NN::nn_load("checkpoint.gnn")};
resumed.nn_train(ti, to, 5, 1e-4f, gnn::Optimizer::Adam);   // use the same optimizer as before
```

With Adam, a checkpoint is about three times the size of a plain model file.

Regression. Set the loss before training, and `nn_predict` then returns raw values:

```cpp
gnn::NN reg({1}, {gnn::dense_layer(16), gnn::dense_layer(1)}, 32);
reg.loss_ = gnn::Loss::MSE;
reg.nn_train(ti, to, 500, 1e-3f, gnn::Optimizer::Adam);   // ti, to: {1, N}
gnn::Tensor out {reg.nn_predict(ti)};
```

## API overview

**`Tensor`** (`gtensor.cuh`)

| Group | Members |
|---|---|
| Construction | `Tensor({dims})`, `Tensor({dims}, {values})`, `Tensor({dims}, host_ptr)` |
| Views | `slice(dim, start, len)`, `reshape({dims})` |
| Copy and fill | `copy_from`, `fill`, `rand`, `pad` |
| Linear algebra | `dot(a, b, aT, bT)`, `sum`, `sum_bias`, `sum_collapse` |
| Activations | `sig`, `tanh`, `relu`, `leaky_relu`, `elu`, `softmax` |
| Convolution | `conv`, `conv_grad_w`, `conv_grad_b`, `conv_grad_in` |
| Pooling | `max_pool`, `avg_pool`, `max_pool_grad`, `avg_pool_grad` |
| Normalization and dropout | `batchnorm_train`, `batchnorm_eval`, `batchnorm_grad_params`, `batchnorm_grad_in`, `dropout` |
| Augmentation | `flip_h`, `random_shift`, `cutout` |
| Optimizer steps | `sgd`, `momentum`, `adam` |
| Debugging | `print`, `info`, `TENSOR_PRINT(t)` |

Most operations return `Tensor&` so they chain, and write into the tensor they are called on.

**`NN`** (`gnn.cuh`)

| Member | Purpose |
|---|---|
| `NN(in_shape, layers, batch)` | builds the network and allocates every activation |
| `nn_train(ti, to, epochs, rate, optimizer, ...)` | trains; initializes the weights only if the network has none yet |
| `nn_rand_he()` | resets the weights to a fresh random initialization |
| `nn_predict(ti)` | takes `{features, N}` and returns `{outputs, N}`: probabilities, or raw values with MSE |
| `nn_test(ti, to)` | prints and returns classification accuracy in percent |
| `nn_cost(ti, to)` | mean loss over the set |
| `nn_infer(ti)` | prints the output probabilities per batch |
| `backprop`, `finite_diff` | one gradient step's worth of gradients, and a numerical check of them |
| `nn_save(path, with_state)`, `NN::nn_load(path, batch)` | model files, optionally with optimizer state |
| `loss_` | `Loss::CrossEntropy` (default) or `Loss::MSE` |
| `flip_`, `shift_`, `cutout_`, `smooth_`, `wd_` | training options |
| `verbose_` | set to `false` to silence training progress and `nn_test` output |

## Error handling

Failures throw exceptions derived from `std::runtime_error` instead of ending the process. This covers CUDA and cuBLAS errors, unreadable or mismatched model files, and shape checks on the host. The checks stay on in Release builds.

```cpp
try
{
    gnn::NN nn {gnn::NN::nn_load("model.gnn")};
    nn.nn_test(vi, vo);
}
catch (const std::exception& e)
{
    printf("%s\n", e.what());
}
```

## How it works

### Memory layout

A tensor stores `shape_` and `strides_`, measured in elements. A fresh tensor has

$$\text{stride}_0 = 1, \qquad \text{stride}_j = \text{stride}_{j-1}\,\text{shape}_{j-1}$$

and the memory index of coordinate $(c_0, c_1, \dots)$ is $\sum_j c_j\,\text{stride}_j$. Every elementwise kernel launches one thread per logical element, splits the thread index into coordinates with repeated `%` and `/`, and converts them to a memory offset through the strides. A slice just changes the pointer, one shape entry, and nothing else, so every kernel already works on it.

This layout is column-major, which is what cuBLAS expects, so matrix multiplies need no transposes or copies.

### Convolution

With $K = k_x k_y C_{in}$ and $P = O_W O_H N$, im2col builds a matrix $\text{col}$ of shape $\{K, P\}$ whose columns are receptive fields. The filter tensor is already a $\{K, C_{out}\}$ column-major matrix in memory. Forward and backward are three matrix multiplies, with $\delta$ rearranged to a $\{P, C_{out}\}$ matrix $\text{dperm}$:

$$\text{out} = \text{col}^{T} W + b, \qquad \frac{\partial L}{\partial W} = \text{col}\ \text{dperm}, \qquad \text{dcol} = W\ \text{dperm}^{T}$$

The input gradient is $\text{col2im}(\text{dcol})$, which scatter-adds each column back into the positions it was copied from. The output size is

$$O_W = \left\lfloor \frac{W_{in} - k_x}{s} \right\rfloor + 1$$

### Loss

Softmax followed by cross-entropy gives a simple output gradient:

$$L = -\frac{1}{B}\sum_{n}\sum_{c} y_{c}\,\ln(a_{c} + \epsilon), \qquad \frac{\partial L}{\partial z} = \frac{1}{B}\,(a - y)$$

With label smoothing the targets become $y' = (1 - \varepsilon)\,y + \varepsilon / K$ for $K$ classes.

Mean squared error skips softmax, so $a = z$:

$$L = \frac{1}{B}\sum_{n}\sum_{c} \tfrac{1}{2}\,(a_{c} - y_{c})^2, \qquad \frac{\partial L}{\partial z} = \frac{1}{B}\,(a - y)$$

Both losses have the same output gradient. Label smoothing is ignored with MSE.

### Batch normalization

For each channel, over all $M$ values that belong to it (batch times spatial positions):

$$\hat x = \frac{x - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \qquad y = \gamma_c \hat x + \beta_c$$

Training uses the batch statistics and updates running averages. Evaluation uses the running averages. The backward pass is

$$\frac{\partial L}{\partial x} = \frac{\gamma_c}{M\sqrt{\sigma_c^2+\epsilon}}\left(M\,\frac{\partial L}{\partial y} - \frac{\partial L}{\partial \beta_c} - \hat x\,\frac{\partial L}{\partial \gamma_c}\right)$$

### Residual connections

$y = f(x) + x$, and the gradient takes both paths:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\,\frac{\partial f}{\partial x} + \frac{\partial L}{\partial y}$$

When the shapes differ, a projection shortcut computes $y = f(x) + W_s * x + b_s$, where $W_s$ is a $1\times1$ convolution with stride $s$. The skip term of the gradient then goes through that convolution's input gradient. No batch normalization is applied on the skip path.

The network walks its layers in reverse, and the skip gradient is added into the earlier layer's gradient only after that layer's own backward pass has written it.

### Optimizers

With gradient $g$, learning rate $\eta$, and weight decay $\lambda$:

$$\text{SGD: } w \leftarrow w - \eta\,(g + \lambda w), \qquad \text{momentum: } v \leftarrow 0.9\,v + g + \lambda w,\ \ w \leftarrow w - \eta\,v$$

$$\text{Adam: } m \leftarrow \beta_1 m + (1-\beta_1) g, \quad v \leftarrow \beta_2 v + (1-\beta_2) g^2, \quad w \leftarrow w - \eta\left(\frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \epsilon} + \lambda w\right)$$

The learning rate follows cosine decay over the epochs:

$$\eta_e = \tfrac{1}{2}\,\eta_0\left(1 + \cos\frac{\pi (e-1)}{E}\right)$$

## Model files

The current format is version 4. Files from versions 2 and 3 still load. They carry no optimizer state, and version 2 files use cross-entropy.

## Testing

```bash
cd cuda_rocm     # or sycl
./test.sh
```

This builds and runs `gnn_checks` through `ctest`. The checks use random inputs, so they need no datasets:

- **Gradient checks** for residual, batch norm and plain convolutional networks, comparing `backprop` with `finite_diff`, including one with the MSE loss and one with a projection shortcut. Each parameter tensor's mean error is divided by the mean gradient size across the whole network, because some gradients are exactly zero (a convolution bias followed by batch norm, for example).
- **Save/load round trip:** a loaded model must give the same cost.
- **Error handling:** a missing model file and a shape mismatch must throw.

Leaky ReLU and max pooling have kinks, where finite differences stop matching the true gradient. The networks that combine them with a residual connection therefore use a smaller step ($10^{-4}$ instead of $10^{-2}$). Dropout is not gradient-checked, because its mask changes on every forward pass.

`src/tests/tests.cu` holds the longer experiments: XOR, MNIST, CIFAR-10 and CIFAR-100.

## Limitations

- Two losses only: cross-entropy and mean squared error.
- Float32 only, at most 5 tensor dimensions, and single GPU.
- Checks inside device code are still `assert`s.
- `find_package` and `FetchContent` are set up for the CUDA build only.
- Single-threaded use only: the cuBLAS handle, scratch buffers and random seed are global.
- The cosine schedule restarts on each `nn_train` call. The optimizer choice and training options (augmentation, weight decay, smoothing) are not saved in model files.
- `nn_train`, `nn_test` and `nn_cost` skip the last partial batch. `nn_predict` does not.
- Training holds a full copy of the network for gradients, plus three parameter-sized copies for optimizer state that stay allocated afterwards, whichever optimizer is used.
- Convolution requires contiguous tensors and "valid" padding. For "same" convolutions, add a `pad_layer` before it.
- Some backward kernels use float `atomicAdd`, so gradients differ in the last bits between runs.
- The residual `Add` layer needs matching shapes. Use `projection_layer` when the channel count or resolution changes.

## References

### Data

- MNIST Data: https://kdd.ics.uci.edu/databases/mnist/
- CIFAR_10/100 Data: https://cave.cs.toronto.edu/kriz/cifar.html

### Papers

- Y. LeCun, C. Cortes, C. J. C. Burges. [*The MNIST database of handwritten digits.*](http://yann.lecun.com/exdb/mnist/)
- A. Krizhevsky. [*Learning Multiple Layers of Features from Tiny Images.*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf) Technical report, 2009 (CIFAR-10 and CIFAR-100).
- S. Ioffe, C. Szegedy. [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.*](https://arxiv.org/abs/1502.03167) 2015.
- K. He, X. Zhang, S. Ren, J. Sun. [*Deep Residual Learning for Image Recognition.*](https://arxiv.org/abs/1512.03385) CVPR 2016.
- N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting.*](https://jmlr.org/papers/v15/srivastava14a.html) JMLR 15, 2014.
- D. P. Kingma, J. Ba. [*Adam: A Method for Stochastic Optimization.*](https://arxiv.org/abs/1412.6980) ICLR 2015.
- I. Loshchilov, F. Hutter. [*Decoupled Weight Decay Regularization.*](https://arxiv.org/abs/1711.05101) ICLR 2019.
- I. Loshchilov, F. Hutter. [*SGDR: Stochastic Gradient Descent with Warm Restarts.*](https://arxiv.org/abs/1608.03983) ICLR 2017.
- T. DeVries, G. W. Taylor. [*Improved Regularization of Convolutional Neural Networks with Cutout.*](https://arxiv.org/abs/1708.04552) 2017.
- R. Müller, S. Kornblith, G. Hinton. [*When Does Label Smoothing Help?*](https://arxiv.org/abs/1906.02629) NeurIPS 2019.
- K. Chellapilla, S. Puri, P. Simard. [*High Performance Convolutional Neural Networks for Document Processing.*](https://hal.archives-ouvertes.fr/inria-00112631) IWFHR 2006 (the original im2col formulation).
- Y. Zhou, M. Yang, C. Guo, J. Leng, Y. Liang, Q. Chen, M. Guo, Y. Zhu. [*Characterizing and Demystifying the Implicit Convolution Algorithm on Commercial Matrix-Multiplication Accelerators.*](https://arxiv.org/abs/2110.03901) 2021 (explicit versus implicit im2col).

## License

MIT. See [LICENSE](LICENSE).
