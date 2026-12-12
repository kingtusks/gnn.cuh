#include "gnn.h"

int main()
{
    gnn::Tensor a({3, 2}, {1, 2, 3, 4, 5, 6});
    TENSOR_PRINT(a);
    return 0;
}
