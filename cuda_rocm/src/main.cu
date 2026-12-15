#include "gnn.cuh"
#include "tests/tests.cuh"

int main()
{
    tests::test_grad_res();
    return 0;
}
