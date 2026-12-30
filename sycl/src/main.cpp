#include <gnn/gnn.h>
#include "tests/tests.h"

int main()
{
    printf("device: %s\n", gnn::q.get_device().get_info<sycl::info::device::name>().c_str());
    tests::test_cifar_10_res();
    return 0;
}
