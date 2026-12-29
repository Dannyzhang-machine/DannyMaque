#pragma once
#include <cuda_runtime.h>
#include <cstdint>
using byte = uint8_t;
__device__ inline int adjusted_shanten(const byte* hand, int m, int discard, int draw,
                                       const byte* suits, const byte* honors) {
    int keys[4] = {}, kinds = 0, pairs = 0, terminals = 0, paired_terminal = 0;
    for (int i = 0; i < 34; ++i) {
        int v = hand[i] - (i == discard) + (i == draw);
        keys[i / 9] = 5 * keys[i / 9] + v;
        kinds += v > 0;
        pairs += v >= 2;
        if (i >= 27 || i % 9 == 0 || i % 9 == 8) {
            terminals += v > 0;
            paired_terminal |= v >= 2;
        }
    }
    int a[10] = {};
    for (int suit = 0; suit < 4; ++suit) {
        int b[10] = {};
        int key = keys[suit];
        if (key < (suit == 3 ? 78032 : 1940777)) {
            const byte* table = (suit == 3 ? honors : suits) + key * 10;
            for (int j = 0; j < 10; ++j) b[j] = table[j];
        }
        if (suit == 0) {
            for (int j = 0; j < 10; ++j) a[j] = b[j];
            continue;
        }
        for (int j = 5 + m; j >= (suit == 3 ? 5 + m : 5); --j) {
            int s = min(a[j] + b[0], a[0] + b[j]);
            for (int k = 5; k < j; ++k)
                s = min(s, min(a[k] + b[j-k], a[j-k] + b[k]));
            a[j] = s;
        }
        if (suit < 3) for (int j = m; j >= 0; --j) {
            int s = a[j] + b[0];
            for (int k = 0; k < j; ++k) s = min(s, a[k] + b[j-k]);
            a[j] = s;
        }
    }
    int result = a[5+m] - 1;
    if (m == 4 && result > 0) {
        result = min(result, 6 - pairs + max(0, 7 - kinds));
        if (result > 0) result = min(result, 13 - terminals - paired_terminal);
    }
    return result;
}
