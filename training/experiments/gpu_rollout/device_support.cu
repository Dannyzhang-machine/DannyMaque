#include <cmath>
#include <cstddef>

extern "C" __device__ float mj_device_exp(float value) { return expf(value); }
extern "C" __device__ int mj_memcmp(const void* x, const void* y, size_t n) {
    auto a = static_cast<const unsigned char*>(x);
    auto b = static_cast<const unsigned char*>(y);
    for (size_t i=0; i<n; ++i) if (a[i] != b[i]) return int(a[i])-int(b[i]);
    return 0;
}
