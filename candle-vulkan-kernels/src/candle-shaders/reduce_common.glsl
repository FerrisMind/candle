// Shared dtype load/decode/store helpers for the native Candle extrema
// reduction shaders. Each variant stores the reduced value as a 32-bit raw
// bit pattern so the workgroup reduction can compare in fp32 and still emit
// the original storage bits (exact NaN payloads and signed zeros).
#if defined(REDUCE_BF16)
#define REDUCE_STORAGE uint16_t
#define REDUCE_LOAD_U32(addr) (uint(data_a[addr]))
#define REDUCE_STORE_U32(addr, bits) (data_d[addr] = uint16_t(bits))
float reduce_decode(uint bits) {
    return uintBitsToFloat(bits << 16);
}
#elif defined(REDUCE_F16)
#define REDUCE_STORAGE uint16_t
#define REDUCE_LOAD_U32(addr) (uint(data_a[addr]))
#define REDUCE_STORE_U32(addr, bits) (data_d[addr] = uint16_t(bits))
// Bit-exact IEEE-754 binary16 -> binary32 decode (subnormals, Inf, NaN,
// signed zeros). Uses integer bit operations so no shaderFloat16 feature is
// required on the device.
float reduce_decode(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp = (h >> 10) & 0x1Fu;
    const uint man = h & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) {
            return uintBitsToFloat(sign);
        }
        uint m = man;
        int e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FFu;
        return uintBitsToFloat(sign | (uint(e + 127) << 23) | (m << 13));
    }
    if (exp == 0x1Fu) {
        return uintBitsToFloat(sign | 0x7F800000u | (man << 13));
    }
    return uintBitsToFloat(sign | ((exp + 112u) << 23) | (man << 13));
}
#else
#define REDUCE_STORAGE float
#define REDUCE_LOAD_U32(addr) floatBitsToUint(data_a[addr])
#define REDUCE_STORE_U32(addr, bits) (data_d[addr] = uintBitsToFloat(bits))
float reduce_decode(uint bits) {
    return uintBitsToFloat(bits);
}
#endif

// CPU ReduceIndex fold comparator: mode 0 = max, mode 1 = min. Returns true
// when candidate (cand_v, cand_idx) replaces current (cur_v, cur_idx).
// NaN semantics match the CPU sequential scan: a NaN at index 0 wins, while
// any other NaN is ignored unless every element is NaN (then index 0 is NaN
// too). Ties resolve to the lower index so signed zeros and duplicate extrema
// select the same element as the CPU scan regardless of lane grouping.
bool reduce_better(float cand_v, uint cand_idx, float cur_v, uint cur_idx, uint mode) {
    const bool cand_nan = isnan(cand_v);
    const bool cur_nan = isnan(cur_v);
    if (cand_nan || cur_nan) {
        if (cur_nan && cur_idx == 0u) {
            return false;
        }
        if (cand_nan && cand_idx == 0u) {
            return true;
        }
        if (cur_nan != cand_nan) {
            return cur_nan;
        }
        return cand_idx < cur_idx;
    }
    if (mode == 0u ? (cand_v > cur_v) : (cand_v < cur_v)) {
        return true;
    }
    return cand_v == cur_v && cand_idx < cur_idx;
}
