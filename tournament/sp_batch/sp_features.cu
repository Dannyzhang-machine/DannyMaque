#include "hand_shanten.cuh"
#include <cuda_bf16.h>

namespace {
constexpr int cols = 34, rows = 1012;
constexpr int required = rows - 17 * 3 - 2 - 2 * cols;
constexpr int best = required + 2 * cols;

__global__ void candidates(__nv_bfloat16* batch, int* ranks, const byte* suits, const byte* honors) {
    const int sample = blockIdx.y, discard = blockIdx.x, lane = threadIdx.x;
    auto* obs = batch + sample * rows * cols;
    if (float(obs[1011*cols]) != -1) return;
    bool can_discard = float(obs[1011*cols + 3]) != 0;
    if (!can_discard && discard != 0) return;
    if (can_discard && float(obs[1009*cols + discard]) == 0) {
        if (!lane) ranks[sample*cols+discard] = -1;
        return;
    }
    __shared__ byte hand[cols];
    __shared__ int after, total;
    if (lane < cols) hand[lane] = int(float(obs[1009*cols + lane]));
    __syncthreads();
    int m = int(float(obs[1011*cols + 1]));
    int removed = can_discard ? discard : -1;
    if (!lane) {
        total = 0;
        after = adjusted_shanten(hand, m, removed, -1, suits, honors);
    }
    __syncthreads();
    bool down = after == int(float(obs[1011*cols+2])) + 1;
    if (lane < cols) {
        int left = int(float(obs[1010*cols+lane]));
        if (left && adjusted_shanten(hand, m, removed, lane, suits, honors) < after) {
            int row = can_discard ? required + discard + (down ? cols : 0) : best + 1;
            obs[row*cols + lane] = 1.f;
            atomicAdd(&total, left);
        }
    }
    __syncthreads();
    if (can_discard && !lane) {
        bool aka = discard < 27 && discard % 9 == 4 && hand[discard] == 1 &&
                   float(obs[(4 + discard/9)*cols]) != 0;
        int priority = aka ? 1 : discard >= 27 ? 7 : 2 + abs(discard % 9 - 4);
        int tile = aka ? 34 + discard / 9 : discard;
        ranks[sample*cols + discard] = (((!down)*256 + total)*8 + priority)*64 + (37-tile);
    }
}

__global__ void finish(__nv_bfloat16* batch, const int* ranks) {
    int sample = blockIdx.x, lane = threadIdx.x;
    auto* obs = batch + sample*rows*cols;
    __shared__ bool staged;
    if (!lane) staged = float(obs[1011*cols]) == -1;
    __syncthreads();
    if (!staged) return;
    if (!lane && float(obs[1011*cols+3]) != 0) {
        int chosen = 0;
        for (int i=1; i<cols; ++i)
            if (ranks[sample*cols+i] > ranks[sample*cols+chosen]) chosen = i;
        obs[best*cols+chosen] = 1.f;
    }
    __syncthreads();
    if (lane < cols) {
        obs[1009*cols+lane] = 0.f;
        obs[1010*cols+lane] = 0.f;
        obs[1011*cols+lane] = 0.f;
    }
}
}

extern "C" int encode_sp(__nv_bfloat16* obs, int size, int* ranks,
                         const byte* suits, const byte* honors, cudaStream_t stream) {
    candidates<<<dim3(cols,size),64,0,stream>>>(obs,ranks,suits,honors);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    finish<<<size,64,0,stream>>>(obs,ranks);
    return cudaGetLastError();
}
