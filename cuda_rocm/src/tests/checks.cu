#include <gnn/gnn.cuh>
#include "blocks.cuh"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <utility>
#include <vector>

namespace
{
    int failures {};

    void report(const char* name, bool ok, const char* detail = "")
    {
        printf("%-36s %s  %s\n", name, ok ? "pass" : "FAIL", detail);
        if (!ok) ++failures;
    }

    struct Stat
    {
        double diff {}, scale {};
        size_t n {};
    };

    Stat compare(const gnn::Tensor& fd, const gnn::Tensor& bp)
    {
        std::vector<float> a(fd.count_), b(bp.count_);
        CUDA_CHECK(cudaMemcpy(a.data(), fd.es_, fd.count_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), bp.es_, bp.count_ * sizeof(float), cudaMemcpyDeviceToHost));

        Stat s {};
        s.n = a.size();
        for (size_t i {}; i < a.size(); ++i)
        {
            s.diff += std::fabs(a[i] - b[i]);
            s.scale += std::fabs(b[i]);
        }
        return s;
    }

    float grad_check(std::vector<gnn::Layer> layers, float eps, std::uint64_t seed,
        float slope = 1e-2f, gnn::Loss loss = gnn::Loss::CrossEntropy)
    {
        const unsigned int B {4};
        gnn::set_seed(seed);

        gnn::Tensor ti({64, B});
        ti.rand(0.0f, 1.0f);
        float lbl[] {1,0,0, 0,1,0, 0,0,1, 1,0,0};
        gnn::Tensor to({3, B}, lbl);

        gnn::NN nn({8, 8, 1}, std::move(layers), B);
        nn.slope_ = slope;
        nn.loss_ = loss;
        nn.nn_rand_he();

        gnn::NN g1 {nn}, g2 {nn};
        nn.finite_diff(g1, ti, to, eps);
        nn.backprop(g2, ti, to);

        struct Row { size_t layer; const char* what; Stat s; };
        std::vector<Row> rows;
        double total_scale {};
        size_t total_n {};
        for (size_t i {}; i < nn.count_; ++i)
        {
            if (!nn.layers_[i].has_params()) continue;
            rows.push_back({i, "w", compare(g1.layers_[i].w_, g2.layers_[i].w_)});
            rows.push_back({i, "b", compare(g1.layers_[i].b_, g2.layers_[i].b_)});
        }
        for (const Row& r : rows) { total_scale += r.s.scale; total_n += r.s.n; }
        double typical {total_n ? total_scale / total_n : 0.0};

        float worst {};
        for (const Row& r : rows)
        {
            double mean_diff {r.s.diff / r.s.n};
            float err {(float) (typical > 0 ? mean_diff / typical : mean_diff)};
            printf("   layer %zu %s  mean diff %.3g   mean |grad| %.3g   err %.3g\n",
                   r.layer, r.what, mean_diff, r.s.scale / r.s.n, err);
            worst = std::fmax(worst, err);
        }
        return worst;
    }

    void expect_grad(const char* name, float err, float tol)
    {
        char buf[64];
        snprintf(buf, sizeof buf, "rel err %.3g (tol %.3g)", err, tol);
        report(name, err <= tol, buf);
    }

    std::vector<gnn::Layer> proj_net()
    {
        std::vector<gnn::Layer> v {gnn::pad_layer(1), gnn::conv_layer(4, 3, 3)};
        down_block(v, 8);
        v.push_back(gnn::flatten_layer());
        v.push_back(gnn::dense_layer(3));
        return v;
    }

    std::vector<gnn::Layer> res_net(bool pool)
    {
        std::vector<gnn::Layer> v;
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(2, 3, 3));
        tests::res_block(v, 2);
        if (pool) v.push_back(gnn::max_pool_layer(2, 2));
        v.push_back(gnn::flatten_layer());
        v.push_back(gnn::dense_layer(3));
        return v;
    }

    std::vector<gnn::Layer> bn_net()
    {
        return {gnn::conv_layer(2, 3, 3, 1, false), gnn::batchnorm_layer(),
                gnn::max_pool_layer(2, 2), gnn::flatten_layer(), gnn::dense_layer(3)};
    }

    std::vector<gnn::Layer> plain_net()
    {
        return {gnn::conv_layer(2, 3, 3), gnn::max_pool_layer(2, 2),
                gnn::flatten_layer(), gnn::dense_layer(3)};
    }

    void check_gradients()
    {
        expect_grad("grad: projection", grad_check(proj_net(), 1e-2f, 1, 1.0f), 1e-3f);
        expect_grad("grad: residual, smooth", grad_check(res_net(false), 1e-2f, 1, 1.0f), 1e-3f);
        expect_grad("grad: residual, max pool 1", grad_check(res_net(true), 1e-4f, 1), 2e-2f);
        expect_grad("grad: residual, max pool 2", grad_check(res_net(true), 1e-4f, 2), 2e-2f);
        expect_grad("grad: batchnorm", grad_check(bn_net(), 1e-2f, 1), 1e-3f);
        expect_grad("grad: control, no batchnorm", grad_check(plain_net(), 1e-2f, 1), 1e-3f);
        expect_grad("grad: mse", grad_check(plain_net(), 1e-2f, 1, 1e-2f, gnn::Loss::MSE), 1e-3f);
    }

    void check_save_load()
    {
        const unsigned int B {4};
        gnn::set_seed(7);
        gnn::Tensor ti({64, B});
        ti.rand(0.0f, 1.0f);
        float lbl[] {1,0,0, 0,1,0, 0,0,1, 1,0,0};
        gnn::Tensor to({3, B}, lbl);

        gnn::NN nn({8, 8, 1}, bn_net(), B);
        nn.nn_rand_he();
        float before {nn.nn_cost(ti, to)};

        nn.nn_save("gnn_roundtrip.gnn");
        gnn::NN loaded {gnn::NN::nn_load("gnn_roundtrip.gnn")};
        float after {loaded.nn_cost(ti, to)};
        std::remove("gnn_roundtrip.gnn");

        char buf[64];
        snprintf(buf, sizeof buf, "cost %.7g vs %.7g", before, after);
        report("save/load round trip", std::fabs(before - after) <= 1e-6f * std::fmax(1.0f, std::fabs(before)), buf);
    }

    template <class F>
    bool throws(F f)
    {
        try { f(); } catch (const std::exception&) { return true; }
        return false;
    }

    void check_errors()
    {
        report("error: missing model file throws",
               throws([] { gnn::NN::nn_load("does_not_exist.gnn"); }));
        report("error: shape mismatch throws",
               throws([] { gnn::Tensor a({2, 3}), b({3, 2}); a.copy_from(b); }));
    }
}

int main()
{
    try
    {
        check_gradients();
        check_save_load();
        check_errors();
    }
    catch (const std::exception& e)
    {
        printf("unexpected exception: %s\n", e.what());
        return 1;
    }

    printf("\n%s (%d failed)\n", failures ? "FAILED" : "all passed", failures);
    return failures ? 1 : 0;
}
