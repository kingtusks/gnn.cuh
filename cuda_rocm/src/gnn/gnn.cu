#include "gnn.cuh"
#include <cstring>

namespace gnn
{
    constexpr float bn_eps {1e-5f};
    constexpr float bn_mom {0.1f};

    namespace kernels
    {
        __global__ void cost(const float* o_es, const float* y_es, float* dc_es,
                KernelTensorInfo o_kti, KernelTensorInfo y_kti, size_t count, bool mse)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            extern __shared__ float sd[];
            size_t tx {threadIdx.x};

            float v {};
            if (i < count)
            {
                size_t c {i % o_kti.shape_[0]};
                size_t r {i / o_kti.shape_[0]};
                float a {o_es[c * o_kti.strides_[0] + r * o_kti.strides_[1]]};
                float y {y_es[c * y_kti.strides_[0] + r * y_kti.strides_[1]]};
                v = mse ? 0.5f * (a - y) * (a - y) : -y * logf(a + 1e-7f);
            }
            sd[tx] = v;
            __syncthreads();

            for (size_t s {blockDim.x / 2}; s > 0; s >>= 1)
            {
                if (tx < s) sd[tx] += sd[tx + s];
                __syncthreads();
            }
            if (tx == 0) atomicAdd(dc_es, sd[0]);
        }

        __global__ void out_grad(const float* a_es, float* ga_es, const float* y_es,
                KernelTensorInfo a_kti, KernelTensorInfo ga_kti, KernelTensorInfo y_kti,
                size_t count, float scale, float smooth)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t c {i % ga_kti.shape_[0]};
            size_t r {i / ga_kti.shape_[0]};

            float y {y_es[c * y_kti.strides_[0] + r * y_kti.strides_[1]]};
            y = (1.0f - smooth) * y + smooth / (float) ga_kti.shape_[0];

            ga_es[c * ga_kti.strides_[0] + r * ga_kti.strides_[1]] =
                scale * (a_es[c * a_kti.strides_[0] + r * a_kti.strides_[1]] - y);
        }

        __global__ void activation_grad(const float* a_es, float* ga_es,
                KernelTensorInfo a_kti, KernelTensorInfo ga_kti,
                size_t count, float slope)
        {
            size_t i {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (i >= count) return;

            size_t a_idx {}, g_idx {};
            for (size_t j {}; j < ga_kti.dims_; ++j)
            {
                size_t c {i % ga_kti.shape_[j]};
                i /= ga_kti.shape_[j];
                a_idx += c * a_kti.strides_[j];
                g_idx += c * ga_kti.strides_[j];
            }
            if (a_es[a_idx] <= 0.f) ga_es[g_idx] *= slope;
        }

        __global__ void test(const float* o_es, const float* y_es, float* dc_es,
                KernelTensorInfo o_kti, KernelTensorInfo y_kti)
        {
            size_t r {(size_t) blockIdx.x * blockDim.x + threadIdx.x};
            if (r >= o_kti.shape_[1]) return;

            size_t po {}, py {};
            for (size_t c {1}; c < o_kti.shape_[0]; ++c)
            {
                if (o_es[c * o_kti.strides_[0] + r * o_kti.strides_[1]] > o_es[po * o_kti.strides_[0] + r * o_kti.strides_[1]]) po = c;
                if (y_es[c * y_kti.strides_[0] + r * y_kti.strides_[1]] > y_es[py * y_kti.strides_[0] + r * y_kti.strides_[1]]) py = c;
            }
            if (po == py) atomicAdd(dc_es, 1.0f);
        }
    } //namespace kernels

    Layer dense_layer(unsigned int out, bool activate)
    {
        Layer l;
        l.type_ = LayerType::Dense;
        l.out_ = out;
        l.activate_ = activate;
        return l;
    }

    Layer conv_layer(unsigned int out, unsigned int kx, unsigned int ky, unsigned int stride, bool activate)
    {
        Layer l;
        l.type_ = LayerType::Conv;
        l.out_ = out; l.kx_ = kx; l.ky_ = ky; l.stride_ = stride;
        l.activate_ = activate;
        return l;
    }

    Layer max_pool_layer(unsigned int f, unsigned int s)
    {
        Layer l;
        l.type_ = LayerType::MaxPool;
        l.fx_ = f; l.fy_ = f; l.sx_ = s; l.sy_ = s;
        l.activate_ = false;
        return l;
    }

    Layer avg_pool_layer(unsigned int f, unsigned int s)
    {
        Layer l;
        l.type_ = LayerType::AvgPool;
        l.fx_ = f; l.fy_ = f; l.sx_ = s; l.sy_ = s;
        l.activate_ = false;
        return l;
    }

    Layer flatten_layer()
    {
        Layer l;
        l.type_ = LayerType::Flatten;
        l.activate_ = false;
        return l;
    }

    Layer pad_layer(unsigned int p)
    {
        Layer l;
        l.type_ = LayerType::Pad;
        l.pad_ = p;
        l.activate_ = false;
        return l;
    }

    Layer batchnorm_layer(bool activate)
    {
        Layer l;
        l.type_ = LayerType::BatchNorm;
        l.activate_ = activate;
        return l;
    }

    Layer dropout_layer(float p)
    {
        Layer l;
        l.type_ = LayerType::Dropout;
        l.p_ = p;
        l.activate_ = false;
        return l;
    }

    Layer residual_layer(unsigned int back, bool activate)
    {
        Layer l;
        l.type_ = LayerType::Add;
        l.back_ = back;
        l.activate_ = activate;
        return l;
    }

    Layer projection_layer(unsigned int back, unsigned int stride, bool activate)
    {
        Layer l;
        l.type_ = LayerType::Project;
        l.back_ = back;
        l.stride_ = stride;
        l.activate_ = activate;
        return l;
    }

    NN::NN(const std::vector<unsigned int>& in_shape, std::vector<Layer> layers, unsigned int batch) :
        count_(layers.size()), batch_(batch), in_shape_(in_shape), layers_(std::move(layers))
    {
        std::vector<unsigned int> cur {in_shape};
        cur.push_back(batch);

        a_.reserve(count_ + 1);
        a_.push_back(Tensor(cur.data(), cur.size()));
        if (cur.size() == 4) fl_ = Tensor(cur.data(), cur.size());

        size_t li {};
        for (Layer& l : layers_)
        {
            switch (l.type_)
            {
                case LayerType::Dense:
                    GNN_CHECK(cur.size() == 2);
                    l.w_ = Tensor({l.out_, cur[0]});
                    l.b_ = Tensor({l.out_, 1});
                    cur = {l.out_, batch};
                    break;
                case LayerType::Conv:
                    GNN_CHECK(cur.size() == 4);
                    l.w_ = Tensor({l.kx_, l.ky_, cur[2], l.out_});
                    l.b_ = Tensor({l.out_, 1});
                    cur = {(cur[0] - l.kx_) / l.stride_ + 1, (cur[1] - l.ky_) / l.stride_ + 1, l.out_, batch};
                    break;
                case LayerType::MaxPool:
                case LayerType::AvgPool:
                    GNN_CHECK(cur.size() == 4);
                    cur = {(cur[0] - l.fx_) / l.sx_ + 1, (cur[1] - l.fy_) / l.sy_ + 1, cur[2], batch};
                    break;
                case LayerType::Flatten:
                    GNN_CHECK(cur.size() == 4);
                    cur = {cur[0] * cur[1] * cur[2], batch};
                    break;
                case LayerType::Pad:
                    GNN_CHECK(cur.size() == 4);
                    cur = {cur[0] + 2 * l.pad_, cur[1] + 2 * l.pad_, cur[2], batch};
                    break;
                case LayerType::BatchNorm:
                {
                    GNN_CHECK(cur.size() == 2 || cur.size() == 4);
                    unsigned int c {cur.size() == 4 ? cur[2] : cur[0]};
                    l.w_ = Tensor({c, 1}); l.b_ = Tensor({c, 1});
                    l.rm_ = Tensor({c, 1}); l.rv_ = Tensor({c, 1});
                    l.bm_ = Tensor({c, 1}); l.bv_ = Tensor({c, 1});
                    break;
                }
                case LayerType::Dropout:
                    break;
                case LayerType::Add:
                {
                    GNN_CHECK(l.back_ >= 1 && l.back_ <= li);
                    l.from_ = li - l.back_;
                    const Tensor& s {a_[l.from_]};
                    GNN_CHECK(s.dims_ == cur.size());
                    for (size_t d {}; d < cur.size(); ++d)
                        GNN_CHECK(s.shape_[d] == cur[d]);
                    break;
                }
                case LayerType::Project:
                {
                    GNN_CHECK(cur.size() == 4 && l.back_ >= 1 && l.back_ <= li && l.stride_ >= 1);
                    l.from_ = li - l.back_;
                    const Tensor& s {a_[l.from_]};
                    GNN_CHECK(s.dims_ == 4);
                    GNN_CHECK((s.shape_[0] - 1) / l.stride_ + 1 == cur[0]);
                    GNN_CHECK((s.shape_[1] - 1) / l.stride_ + 1 == cur[1]);
                    l.w_ = Tensor({1, 1, s.shape_[2], cur[2]});
                    l.b_ = Tensor({cur[2], 1});
                    break;
                }
            }
            a_.push_back(Tensor(cur.data(), cur.size()));
            ++li;
        }

        if (in_shape.size() > 1)
        {
            unsigned int f {1};
            for (unsigned int d : in_shape) f *= d;
            stage_ = Tensor({f, batch});
        }
    }

    void NN::nn_load_batch(const Tensor& src)
    {
        if (input().dims_ == src.dims_)
        {
            input().copy_from(src);
            return;
        }

        //4d for now cs yea
        stage_.copy_from(src);
        Tensor& i {input()};
        i.copy_from(stage_.reshape({i.shape_[0], i.shape_[1],
                    i.shape_[2], i.shape_[3]}));
    }

    void NN::nn_rand(float low, float high)
    {
        for (Layer& l : layers_)
        {
            if (l.has_params() && l.type_ != LayerType::BatchNorm)
            {
                l.w_.rand(low, high);
                l.b_.rand(low, high);
            }
        }
    }

    void NN::nn_rand_he()
    {
        for (Layer& l : layers_)
        {
            if (l.type_ == LayerType::BatchNorm)
            {
                l.w_.fill(1.0f); l.b_.fill(0.0f);
                l.rm_.fill(0.0f); l.rv_.fill(1.0f);
                continue;
            }
            if (!l.has_params()) continue;
            float fan_in {l.type_ == LayerType::Dense ? (float) l.w_.shape_[1] :
                (float) (l.w_.count_ / l.w_.shape_[3])};

            float lim {sqrtf(6.0f / fan_in)};
            l.w_.rand(-lim, lim);
            l.b_.fill(0.0f);
        }
        initialized_ = true;
        state_.clear();
        t_ = 0;
    }

    void NN::nn_fill(float n)
    {
        for (Layer& l : layers_)
            if (l.has_params()) { l.w_.fill(n); l.b_.fill(n); }
        for (Tensor& t : a_)
            t.fill(n);
    }

    void NN::nn_forward()
    {
        for (size_t i {}; i < count_; ++i)
        {
            Layer& l {layers_[i]};
            Tensor& in {a_[i]};
            Tensor& out {a_[i + 1]};

            switch (l.type_)
            {
                case LayerType::Dense:
                    out.dot(l.w_, in); out.sum_bias(l.b_); break;
                case LayerType::Conv:
                    out.conv(in, l.w_, l.b_, l.stride_); break;
                case LayerType::MaxPool:
                    out.max_pool(in, l.fx_, l.fy_, l.sx_, l.sy_); break;
                case LayerType::AvgPool:
                    out.avg_pool(in, l.fx_, l.fy_, l.sx_, l.sy_); break;
                case LayerType::Flatten:
                    out.copy_from(in.reshape({out.shape_[0], batch_})); break;
                case LayerType::Pad:
                    out.pad(in, 0.0f, l.pad_); break;
                case LayerType::BatchNorm:
                    if (training_) out.batchnorm_train(in, l.w_, l.b_, l.bm_, l.bv_, l.rm_, l.rv_, bn_mom, bn_eps);
                    else out.batchnorm_eval(in, l.w_, l.b_, l.rm_, l.rv_, bn_eps);
                    break;
                case LayerType::Dropout:
                    if (training_) { l.seed_ = ++tensor_rand_seed; out.dropout(in, l.p_, l.seed_); }
                    else out.copy_from(in);
                    break;
                case LayerType::Add:
                    out.copy_from(in);
                    out.sum(a_[l.from_]);
                    break;
                case LayerType::Project:
                    out.conv(a_[l.from_], l.w_, l.b_, l.stride_);
                    out.sum(in);
                    break;
            }

            if (i + 1 == count_) { if (loss_ == Loss::CrossEntropy) out.softmax(); }
            else if (l.activate_) out.leaky_relu(slope_);
        }
    }

    float NN::nn_cost(const Tensor& ti, const Tensor& to)
    {
        GNN_CHECK(ti.shape_[1] == to.shape_[1]);
        GNN_CHECK(to.shape_[0] == output().shape_[0]);

        dc_.fill(0.0f);
        training_ = grad_check_;
        unsigned int threads {256};
        unsigned int blocks {(unsigned int) (output().count_ + threads - 1) / threads};

        size_t nb {};
        for (unsigned int i {}; i + batch_ <= ti.shape_[1]; i += batch_, ++nb)
        {
            nn_load_batch(ti.slice(1, i, batch_));
            nn_forward();
            Tensor y = to.slice(1, i, batch_);
            kernels::cost<<<blocks, threads, threads * sizeof(float)>>>(
                    output().es_, y.es_, dc_.es_,
                    output().kernel_info(), y.kernel_info(),
                    output().count_, loss_ == Loss::MSE);
            CUDA_CHECK(cudaGetLastError());
        }
        GNN_CHECK(nb > 0);
        training_ = false;

        float c;
        CUDA_CHECK(cudaMemcpy(&c, dc_.es_, sizeof(float), cudaMemcpyDeviceToHost));
        return c / (float) (nb * batch_);
    }

    static void fdnudge(NN& nn, Tensor& t, Tensor& gt,
            const Tensor& ti, const Tensor& to, float eps)
    {
        for (size_t i {}; i < t.count_; ++i)
        {
            float saved;
            CUDA_CHECK(cudaMemcpy(&saved, t.es_ + i, sizeof(float), cudaMemcpyDeviceToHost));

            float up {saved + eps};
            CUDA_CHECK(cudaMemcpy(t.es_ + i, &up, sizeof(float), cudaMemcpyHostToDevice));
            float c_up {nn.nn_cost(ti, to)};

            float down {saved - eps};
            CUDA_CHECK(cudaMemcpy(t.es_ + i, &down, sizeof(float), cudaMemcpyHostToDevice));
            float c_down {nn.nn_cost(ti, to)};

            CUDA_CHECK(cudaMemcpy(t.es_ + i, &saved, sizeof(float), cudaMemcpyHostToDevice));

            float grad {(c_up - c_down) / (2.0f * eps)};
            CUDA_CHECK(cudaMemcpy(gt.es_ + i, &grad, sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void NN::finite_diff(NN& g, const Tensor& ti, const Tensor& to, float eps)
    {
        grad_check_ = true;
        for (size_t i {}; i < count_; ++i)
        {
            if (!layers_[i].has_params()) continue;
            fdnudge(*this, layers_[i].w_, g.layers_[i].w_, ti, to, eps);
            fdnudge(*this, layers_[i].b_, g.layers_[i].b_, ti, to, eps);
        }
        grad_check_ = false;
    }

    void NN::backprop(NN& g, const Tensor& ti, const Tensor& to)
    {
        GNN_CHECK(ti.shape_[1] == batch_ && to.shape_[1] == batch_);
        nn_load_batch(ti);

        if (shift_ > 0)
        {
            fl_.copy_from(input());
            input().random_shift(fl_, shift_);
        }
        if (flip_) input().flip_h();
        if (cutout_ > 0) input().cutout(cutout_);

        training_ = true;
        nn_forward();
        training_ = false;

        unsigned int threads {256};
        Tensor& out {output()};
        Tensor& gout {g.output()};
        unsigned int o_blocks {(unsigned int) (out.count_ + threads - 1) / threads};
        kernels::out_grad<<<o_blocks, threads>>>(out.es_, gout.es_, to.es_,
                out.kernel_info(), gout.kernel_info(), to.kernel_info(),
                out.count_, 1.0f / (float) batch_, loss_ == Loss::MSE ? 0.0f : smooth_);
        CUDA_CHECK(cudaGetLastError());

        for (size_t i {count_}; i > 0; --i)
        {
            Layer& l {layers_[i - 1]};
            Layer& gl {g.layers_[i - 1]};
            Tensor& g_ai {g.a_[i]};
            const Tensor& ai {a_[i]};

            if (i < count_ && l.activate_)
            {
                unsigned int a_blocks {(unsigned int) ((ai.count_ + threads - 1) / threads)};
                kernels::activation_grad<<<a_blocks, threads>>>(ai.es_, g_ai.es_,
                        ai.kernel_info(), g_ai.kernel_info(), ai.count_, slope_);
                CUDA_CHECK(cudaGetLastError());
            }

            switch (l.type_)
            {
                case LayerType::Dense:
                    gl.w_.dot(g_ai, a_[i - 1], false, true);
                    gl.b_.sum_collapse(g_ai);
                    if (i > 1) g.a_[i - 1].dot(l.w_, g_ai, true, false);
                    break;
                case LayerType::Conv:
                    gl.w_.conv_grad_w(a_[i - 1], g_ai, l.stride_);
                    gl.b_.conv_grad_b(g_ai);
                    if (i > 1) g.a_[i - 1].conv_grad_in(g_ai, l.w_, l.stride_);
                    break;
                case LayerType::MaxPool:
                    if (i > 1) g.a_[i - 1].max_pool_grad(a_[i - 1], g_ai, l.fx_, l.fy_, l.sx_, l.sy_);
                    break;
                case LayerType::AvgPool:
                    if (i > 1) g.a_[i - 1].avg_pool_grad(g_ai, l.fx_, l.fy_, l.sx_, l.sy_);
                    break;
                case LayerType::Flatten:
                {
                    const Tensor& p {a_[i - 1]};
                    g.a_[i - 1].copy_from(g_ai.reshape({p.shape_[0], p.shape_[1], p.shape_[2], p.shape_[3]}));
                    break;
                }
                case LayerType::Pad:
                    if (i > 1)
                    {
                        const Tensor& p {a_[i - 1]};
                        Tensor crop = g_ai.slice(0, l.pad_, p.shape_[0]).slice(1, l.pad_, p.shape_[1]);
                        g.a_[i - 1].copy_from(crop);
                    }
                    break;
                case LayerType::BatchNorm:
                    gl.w_.batchnorm_grad_params(gl.b_, a_[i - 1], g_ai, l.bm_, l.bv_, bn_eps);
                    if (i > 1)
                        g.a_[i - 1].batchnorm_grad_in(g_ai, a_[i - 1], l.w_, gl.w_, gl.b_, l.bm_, l.bv_, bn_eps);
                    break;
                case LayerType::Dropout:
                    if (i > 1) g.a_[i - 1].dropout(g_ai, l.p_, l.seed_);
                    break;
                case LayerType::Add:
                    if (i > 1) g.a_[i - 1].copy_from(g_ai);
                    break;
                case LayerType::Project:
                    gl.w_.conv_grad_w(a_[l.from_], g_ai, l.stride_);
                    gl.b_.conv_grad_b(g_ai);
                    if (i > 1) g.a_[i - 1].copy_from(g_ai);
                    break;
            }

            if (i > 1)
            {
                for (size_t k {i}; k < count_; ++k)
                {
                    const Layer& s {layers_[k]};
                    if (s.from_ != i - 1) continue;
                    if (s.type_ == LayerType::Add) g.a_[i - 1] += g.a_[k + 1];
                    else if (s.type_ == LayerType::Project)
                    {
                        Tensor skip(g.a_[i - 1].shape_, g.a_[i - 1].dims_);
                        skip.conv_grad_in(g.a_[k + 1], s.w_, s.stride_);
                        g.a_[i - 1] += skip;
                    }
                }
            }
        }
    }

    void NN::nn_sgd(const NN& g, float rate)
    {
        for (size_t i {}; i < count_; ++i)
        {
            if (!layers_[i].has_params()) continue;
            layers_[i].w_.sgd(g.layers_[i].w_, rate, wd_for(layers_[i]));
            layers_[i].b_.sgd(g.layers_[i].b_, rate);
        }
    }

    void NN::nn_momentum(const NN& g, NN& v, float rate)
    {
        for (size_t i {}; i < count_; ++i)
        {
            if (!layers_[i].has_params()) continue;
            layers_[i].w_.momentum(g.layers_[i].w_, v.layers_[i].w_, rate, wd_for(layers_[i]));
            layers_[i].b_.momentum(g.layers_[i].b_, v.layers_[i].b_, rate);
        }
    }

    void NN::nn_adam(const NN& g, NN& m1, NN& m2, size_t t, float rate)
    {
        for (size_t i {}; i < count_; ++i)
        {
            if (!layers_[i].has_params()) continue;
            layers_[i].w_.adam(g.layers_[i].w_, m1.layers_[i].w_, m2.layers_[i].w_, t,
                    0.9f, 0.999f, rate, 1e-8f, wd_for(layers_[i]));
            layers_[i].b_.adam(g.layers_[i].b_, m1.layers_[i].b_, m2.layers_[i].b_, t,
                    0.9f, 0.999f, rate);
        }
    }

    void NN::nn_train(const Tensor& ti, const Tensor& to, size_t epochs, float rate, Optimizer opt,
              const Tensor* vi, const Tensor* vo, size_t e_print)
    {
        if (!initialized_) nn_rand_he();

        if (state_.empty()) nn_init_state();
        std::vector<NN> s {std::move(state_)};
        state_.clear();

        NN g {*this};
        NN& v {s[0]};
        NN& m1 {s[1]};
        NN& m2 {s[2]};

        for (size_t e {1}; e <= epochs; ++e)
        {
            float r {0.5f * rate * (1.0f + cosf(3.14159265f * (float) (e - 1) / (float) epochs))};
            for (unsigned int j {}; j + batch_ <= ti.shape_[1]; j += batch_)
            {
                backprop(g, ti.slice(1, j, batch_), to.slice(1, j, batch_));
                switch (opt)
                {
                    case Optimizer::SGD:
                        nn_sgd(g, r); break;
                    case Optimizer::SGDMomentum:
                        nn_momentum(g, v, r); break;
                    case Optimizer::Adam:
                        nn_adam(g, m1, m2, ++t_, r); break;
                }
            }
            if (verbose_ && e % e_print == 0)
            {
                printf("%zu: cost: %f\n", e, nn_cost(ti, to));
                if (vi) nn_test(*vi, *vo);
            }
        }
        state_ = std::move(s);
    }

    float NN::nn_test(const Tensor& ti, const Tensor& to)
    {
        GNN_CHECK(ti.shape_[1] == to.shape_[1]);
        GNN_CHECK(to.shape_[0] == output().shape_[0]);

        dc_.fill(0.0f);
        unsigned int threads {256};
        unsigned int blocks {(batch_ + threads - 1) / threads};

        size_t nb {};
        for (unsigned int i {}; i + batch_ <= ti.shape_[1]; i += batch_, ++nb)
        {
            nn_load_batch(ti.slice(1, i, batch_));
            nn_forward();
            Tensor y = to.slice(1, i, batch_);
            kernels::test<<<blocks, threads>>>(output().es_, y.es_, dc_.es_,
                    output().kernel_info(), y.kernel_info());
            CUDA_CHECK(cudaGetLastError());
        }
        GNN_CHECK(nb > 0);

        float ok;
        CUDA_CHECK(cudaMemcpy(&ok, dc_.es_, sizeof(float), cudaMemcpyDeviceToHost));
        size_t total {nb * batch_};
        float acc {100.0f * ok / (float) total};
        if (verbose_) printf("accuracy: %.2f%% (%d / %zu)\n", acc, (int) ok, total);
        return acc;
    }

    void NN::nn_infer(const Tensor& ti)
    {
        for (unsigned int i {}; i + batch_ <= ti.shape_[1]; i += batch_)
        {
            nn_load_batch(ti.slice(1, i, batch_));
            nn_forward();
            output().print("output");
        }
    }

    Tensor NN::nn_predict(const Tensor& ti)
    {
        GNN_CHECK(ti.dims_ == 2 && ti.shape_[1] > 0);
        const unsigned int total {ti.shape_[1]};
        Tensor out({output().shape_[0], total});

        for (unsigned int i {}; i < total; i += batch_)
        {
            const unsigned int n {total - i < batch_ ? total - i : batch_};
            if (n == batch_)
            {
                nn_load_batch(ti.slice(1, i, batch_));
            }
            else
            {
                Tensor tail({ti.shape_[0], batch_});
                tail.fill(0.0f);
                tail.slice(1, 0, n).copy_from(ti.slice(1, i, n));
                nn_load_batch(tail);
            }
            nn_forward();
            out.slice(1, i, n).copy_from(output().slice(1, 0, n));
        }
        return out;
    }

    void NN::nn_print(const char* name)
    {
        printf("%s\n", name);
        for (size_t i {}; i < count_; ++i)
        {
            if (!layers_[i].has_params()) continue;
            layers_[i].w_.print("w");
            layers_[i].b_.print("b");
        }
    }

    namespace
    {
        constexpr char kMagic[8] {'G','N','N','M','O','D','E','L'};
        constexpr std::uint64_t kVersion {4};

        [[noreturn]] void io_fail(const char* what)
        {
            throw Error(std::string("gnn model file: ") + what);
        }

        void put_u64(FILE* f, std::uint64_t v)
        { if (fwrite(&v, sizeof v, 1, f) != 1) io_fail("write failed"); }

        std::uint64_t get_u64(FILE* f)
        {
            std::uint64_t v {};
            if (fread(&v, sizeof v, 1, f) != 1) io_fail("unexpected end of file");
            return v;
        }

        void put_f32(FILE* f, float v)
        { if (fwrite(&v, sizeof v, 1, f) != 1) io_fail("write failed"); }

        float get_f32(FILE* f)
        {
            float v {};
            if (fread(&v, sizeof v, 1, f) != 1) io_fail("unexpected end of file");
            return v;
        }

        void put_tensor(FILE* f, const Tensor& t)
        {
            put_u64(f, t.count_);
            std::vector<float> h(t.count_);
            CUDA_CHECK(cudaMemcpy(h.data(), t.es_, t.count_ * sizeof(float), cudaMemcpyDeviceToHost));
            if (fwrite(h.data(), sizeof(float), h.size(), f) != h.size()) io_fail("write failed");
        }

        void get_tensor(FILE* f, Tensor& t)
        {
            if (get_u64(f) != t.count_) io_fail("tensor size does not match the architecture");
            std::vector<float> h(t.count_);
            if (fread(h.data(), sizeof(float), h.size(), f) != h.size()) io_fail("unexpected end of file");
            CUDA_CHECK(cudaMemcpy(t.es_, h.data(), t.count_ * sizeof(float), cudaMemcpyHostToDevice));
        }
    } //anonymous namespace

    void NN::nn_init_state()
    {
        state_.clear();
        auto slim = [](NN& n) { n.a_.clear(); n.stage_ = Tensor(); n.fl_ = Tensor(); };

        std::vector<NN> s;
        s.reserve(3);
        for (int i {}; i < 3; ++i)
        {
            NN z {*this};
            slim(z);
            z.nn_fill(0.0f);
            s.push_back(std::move(z));
        }
        state_ = std::move(s);
        t_ = 0;
    }

    void NN::nn_save(const char* path, bool with_state) const
    {
        File file {path, "wb"};
        FILE* f {file.get()};

        fwrite(kMagic, 1, sizeof kMagic, f);
        put_u64(f, kVersion);
        put_u64(f, (std::uint64_t) loss_);
        put_u64(f, batch_);
        put_u64(f, in_shape_.size());
        for (unsigned int d : in_shape_) put_u64(f, d);
        put_u64(f, count_);

        for (const Layer& l : layers_)
        {
            put_u64(f, (std::uint64_t) l.type_);
            put_u64(f, l.out_);
            put_u64(f, l.kx_);  put_u64(f, l.ky_);  put_u64(f, l.stride_);
            put_u64(f, l.fx_);  put_u64(f, l.fy_);  put_u64(f, l.sx_);  put_u64(f, l.sy_);
            put_u64(f, l.pad_);
            put_u64(f, l.back_);
            put_u64(f, l.activate_ ? 1 : 0);
            put_f32(f, l.p_);
        }

        for (const Layer& l : layers_)
        {
            if (l.has_params()) { put_tensor(f, l.w_); put_tensor(f, l.b_); }
            if (l.type_ == LayerType::BatchNorm) { put_tensor(f, l.rm_); put_tensor(f, l.rv_); }
        }

        const bool has_state {with_state && !state_.empty()};
        put_u64(f, has_state ? 1 : 0);
        if (has_state)
        {
            put_u64(f, t_);
            for (const NN& s : state_)
                for (const Layer& l : s.layers_)
                    if (l.has_params()) { put_tensor(f, l.w_); put_tensor(f, l.b_); }
        }

        file.close();
    }

    NN NN::nn_load(const char* path, unsigned int batch)
    {
        File file {path, "rb"};
        FILE* f {file.get()};

        char magic[8];
        if (fread(magic, 1, sizeof magic, f) != sizeof magic || memcmp(magic, kMagic, sizeof magic) != 0)
            io_fail("not a gnn model file");
        std::uint64_t version {get_u64(f)};
        if (version < 2 || version > kVersion)
            io_fail("unsupported file version");
        std::uint64_t loss {version >= 3 ? get_u64(f) : 0};
        if (loss > (std::uint64_t) Loss::MSE)
            io_fail("unknown loss type");

        unsigned int stored_batch {(unsigned int) get_u64(f)};

        std::vector<unsigned int> in_shape(get_u64(f));
        for (unsigned int& d : in_shape) d = (unsigned int) get_u64(f);

        std::uint64_t n {get_u64(f)};
        if (n == 0 || n > 4096) io_fail("implausible layer count");

        std::vector<Layer> layers(n);
        for (Layer& l : layers)
        {
            std::uint64_t type {get_u64(f)};
            if (type > (std::uint64_t) LayerType::Project) io_fail("unknown layer type");
            l.type_ = (LayerType) type;
            l.out_ = (unsigned int) get_u64(f);
            l.kx_ = (unsigned int) get_u64(f); l.ky_ = (unsigned int) get_u64(f); l.stride_ = (unsigned int) get_u64(f);
            l.fx_ = (unsigned int) get_u64(f); l.fy_ = (unsigned int) get_u64(f);
            l.sx_ = (unsigned int) get_u64(f); l.sy_ = (unsigned int) get_u64(f);
            l.pad_ = (unsigned int) get_u64(f);
            l.back_ = (unsigned int) get_u64(f);
            l.activate_ = get_u64(f) != 0;
            l.p_ = get_f32(f);
        }

        NN nn(in_shape, std::move(layers), batch ? batch : stored_batch);

        for (Layer& l : nn.layers_)
        {
            if (l.has_params()) { get_tensor(f, l.w_); get_tensor(f, l.b_); }
            if (l.type_ == LayerType::BatchNorm) { get_tensor(f, l.rm_); get_tensor(f, l.rv_); }
        }

        if (version >= 4 && get_u64(f) != 0)
        {
            nn.nn_init_state();
            nn.t_ = get_u64(f);
            for (NN& s : nn.state_)
                for (Layer& l : s.layers_)
                    if (l.has_params()) { get_tensor(f, l.w_); get_tensor(f, l.b_); }
        }

        file.close();
        nn.initialized_ = true; nn.loss_ = (Loss) loss;
        return nn;
    }
} //namespace gnn
