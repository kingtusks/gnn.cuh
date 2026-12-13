#include "gnn.h"

int main()
{
    // printf("device: %s\n", gnn::q.get_device().get_info<sycl::info::device::name>().c_str());
    gnn::Tensor a({3, 2}, {1, 2, 3, 4, 5, 6});
    a.rand();
    TENSOR_PRINT(a);
    return 0;
}
