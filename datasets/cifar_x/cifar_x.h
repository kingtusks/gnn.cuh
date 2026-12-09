#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Cifar {
    //32 * 32 * 3 vvv
    inline constexpr size_t CIFAR_IMG_SIZE{3072};
    bool load_cifar(const char* path, int lb, std::vector<uint8_t>& labels, std::vector<uint8_t>& img);
    std::vector<float> cifar_build_td(const std::vector<uint8_t>& labels,
                                      const std::vector<uint8_t>& img, size_t classes);
}
