#include <cuda_runtime.h>
#include <cstdint>

#include "hand_shanten.cuh"
// One thread evaluates one of the 34 neighbors of a hand.
__global__ void neighbors(const byte* rows, int count, const byte* suits,
                          const byte* honors, int8_t* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * 34) return;
    const byte* hand = rows + (idx / 34) * 36;
    int tile = idx % 34, m = hand[34], change = hand[35] ? -1 : 1;
    if (change < 0 && hand[tile] == 0) { output[idx] = 127; return; }

    output[idx] = adjusted_shanten(hand, m, change < 0 ? tile : -1,
                                   change > 0 ? tile : -1, suits, honors);
}

// Python owns all device allocations and synchronizes the stream before reading.
extern "C" __declspec(dllexport) int launch(const byte* rows, int count,
        const byte* suits, const byte* honors, int8_t* output, cudaStream_t stream) {
    neighbors<<<(count * 34 + 127) / 128, 128, 0, stream>>>
        (rows, count, suits, honors, output);
    return cudaGetLastError();
}
