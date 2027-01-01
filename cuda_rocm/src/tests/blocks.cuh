#pragma once
#include <gnn/gnn.cuh>
#include <vector>

namespace tests
{
    inline void res_block(std::vector<gnn::Layer>& v, unsigned int ch)
    {
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
        v.push_back(gnn::batchnorm_layer());
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
        v.push_back(gnn::batchnorm_layer(false));
        v.push_back(gnn::residual_layer(6));
    }

    inline void down_block(std::vector<gnn::Layer>& v, unsigned int ch)
    {
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(ch, 3, 3, 2, false));
        v.push_back(gnn::batchnorm_layer());
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
        v.push_back(gnn::batchnorm_layer(false));
        v.push_back(gnn::projection_layer(6, 2));
    }

    inline void stage(std::vector<gnn::Layer>& v, unsigned int ch)
    {
        v.push_back(gnn::pad_layer(1));
        v.push_back(gnn::conv_layer(ch, 3, 3, 1, false));
        v.push_back(gnn::batchnorm_layer());
        res_block(v, ch);
        v.push_back(gnn::max_pool_layer(2, 2));
    }
}
