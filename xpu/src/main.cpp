#include "gnn.h"

int main()
{
    printf("device: %s\n", gnn::q.get_device().get_info<sycl::info::device::name>().c_str());

    return 0;
}
