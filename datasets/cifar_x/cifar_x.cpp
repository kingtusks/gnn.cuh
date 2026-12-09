#include "cifar_x.h"
#include <algorithm>
#include <cstdio>
#include <fstream>

namespace Cifar {
    bool load_cifar(const char* path, int lb, std::vector<uint8_t>& labels, std::vector<uint8_t>& img)
    {
        const size_t rec {static_cast<size_t>(lb) + CIFAR_IMG_SIZE};

        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            fprintf(stderr, "cifar: could not open %s\n", path);
            return false;
        }

        const size_t bytes {static_cast<size_t>(f.tellg())};
        if (bytes == 0 || bytes % rec != 0)
        {
            fprintf(stderr, "cifar: %s has %zu bytes, not a multiple of %zu\n", path, bytes, rec);
            return false;
        }

        const size_t n {bytes / rec};
        f.seekg(0);

        const size_t old_n {labels.size()};
        labels.resize(old_n + n);
        img.resize((old_n + n) * CIFAR_IMG_SIZE);

        std::vector<uint8_t> buf(rec);
        for (size_t i {}; i < n; ++i)
        {
            f.read(reinterpret_cast<char*>(buf.data()), rec);
            labels[old_n + i] = buf[lb - 1];
            std::copy(buf.begin() + lb, buf.end(), img.begin() + (old_n + i) * CIFAR_IMG_SIZE);
        }
        return true;
    }

    std::vector<float> cifar_build_td(const std::vector<uint8_t>& labels,
                                      const std::vector<uint8_t>& img, size_t classes)
    {
        static const float mean[3] {0.4914f, 0.4822f, 0.4465f};
        static const float stdv[3] {0.2470f, 0.2435f, 0.2616f};

        const size_t n {labels.size()};
        const size_t stride {CIFAR_IMG_SIZE + classes};
        std::vector<float> td(n * stride, 0.f);

        for (size_t i {}; i < n; ++i)
        {
            float* row {&td[i * stride]};
            for (size_t j {}; j < CIFAR_IMG_SIZE; ++j)
            {
                size_t c {j / 1024};
                row[j] = (img[i * CIFAR_IMG_SIZE + j] / 255.f - mean[c]) / stdv[c];
            }
            row[CIFAR_IMG_SIZE + labels[i]] = 1.f;
        }
        return td;
    }
}
