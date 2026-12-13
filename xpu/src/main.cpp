#include "gnn.h"

int main()
{
    printf("device: %s\n", gnn::q.get_device().get_info<sycl::info::device::name>().c_str());
    gnn::Tensor in({4, 4, 1, 1}, {1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16});
    gnn::Tensor out({2, 2, 1, 1});

    out.max_pool(in, 2, 2, 2, 2);
    TENSOR_PRINT(out);          // 6 8 / 14 16
    out.avg_pool(in, 2, 2, 2, 2);
    TENSOR_PRINT(out);          // 3.5 5.5 / 11.5 13.5

    gnn::Tensor delta({2, 2, 1, 1});  delta.fill(1.0f);
    gnn::Tensor gmax({4, 4, 1, 1}), gavg({4, 4, 1, 1});
    gmax.max_pool_grad(in, delta, 2, 2, 2, 2);
    gavg.avg_pool_grad(delta, 2, 2, 2, 2);
    TENSOR_PRINT(gmax);         // 1 at positions of 6, 8, 14, 16, zeros elsewhere
    TENSOR_PRINT(gavg);         // 0.25 everywhere

    gnn::Tensor f({4, 1, 1, 2}, {1,2,3,4, 5,6,7,8});
    f.flip_h();
    TENSOR_PRINT(f);            // each sample either unchanged or reversed
    return 0;
}
