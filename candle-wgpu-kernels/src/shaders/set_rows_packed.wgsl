// Packed-word scatter_set / scatter_add for dtypes WGSL cannot address as
// scalars without extra extensions:
//   MODE_BF16   : bf16 elements packed two per u32 word (no `enable f16`).
//   MODE_F16_EMU: f16 elements packed two per u32 word, emulated without
//                 `enable f16` (adapters without SHADER_F16).
//   MODE_U8     : u8 elements packed four per u32 word.
//   MODE_I64    : i64 elements as lo/hi u32 word pairs.
// Every destination update is a word-level atomic RMW so two invocations that
// target different lanes of the same word (or duplicate ids on the same
// element) never clobber each other.
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;

struct Params {
    offset_src: u32, // in elements
    offset_idx: u32, // in elements
    offset_dst: u32, // in elements

    // Strides (in elements)
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,

    stride_idx0: u32,
    stride_idx1: u32,
    stride_idx2: u32,

    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,

    // Shape of src
    ne0: u32,
    n_rows: u32,
    ne2: u32,
    ne3: u32,

    // Shape of idx
    idx1: u32,
    idx2: u32,
};

@group(0) @binding(3) var<uniform> params: Params;

#ifdef MODE_BF16
fn bf16_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (bits >> 16u) | 0x0040u;
    }
    return ((bits + (0x7fffu + ((bits >> 16u) & 1u))) >> 16u) & 0xffffu;
}
fn bf16_to_f32(word: u32, half: u32) -> f32 {
    let shift = half * 16u;
    return bitcast<f32>(((word >> shift) & 0xffffu) << 16u);
}
fn half_to_f32(word: u32, half: u32) -> f32 {
    return bf16_to_f32(word, half);
}
fn f32_to_half(v: f32) -> u32 {
    return bf16_bits(v);
}
#endif

#ifdef MODE_F16_EMU
// Bit-exact IEEE-754 round-to-nearest-even f32 -> f16 (same helper as
// cumsum_f16_emulated.wgsl / W11b).
fn f32_to_f16_bits(x: u32) -> u32 {
    let sign = (x >> 16u) & 0x8000u;
    let abs = x & 0x7fffffffu;

    if (abs >= 0x7f800000u) {
        if (abs > 0x7f800000u) {
            let payload = (abs >> 13u) & 0x3ffu;
            return sign | 0x7e00u | payload;
        }
        return sign | 0x7c00u;
    }

    let exp = abs >> 23u;
    let mant = abs & 0x7fffffu;

    if (exp >= 143u) {
        return sign | 0x7c00u;
    }

    if (exp >= 113u) {
        var bits = ((exp - 112u) << 10u) | (mant >> 13u);
        let rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (bits & 1u) != 0u)) {
            bits = bits + 1u;
        }
        return sign | bits;
    }

    if (exp < 102u) {
        return sign;
    }
    if (exp == 102u) {
        if (mant == 0u) {
            return sign;
        }
        return sign | 1u;
    }

    let m = 0x800000u | mant;
    let shift = 126u - exp;
    var q = m >> shift;
    let mask = (1u << shift) - 1u;
    let rem = m & mask;
    let half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        q = q + 1u;
    }
    return sign | q;
}
fn f16_to_f32(word: u32, half: u32) -> f32 {
    let p = unpack2x16float(word);
    return select(p.x, p.y, half != 0u);
}
fn half_to_f32(word: u32, half: u32) -> f32 {
    return f16_to_f32(word, half);
}
fn f32_to_half(v: f32) -> u32 {
    return f32_to_f16_bits(bitcast<u32>(v));
}
#endif

#ifdef MODE_BF16
fn atomic_set_half(elem_idx: u32, value_bits: u32) {
    let word_idx = elem_idx / 2u;
    let shift = (elem_idx % 2u) * 16u;
    let mask = 0xFFFFu << shift;
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let desired = (old & ~mask) | ((value_bits & 0xFFFFu) << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
fn atomic_add_half(elem_idx: u32, add_bits: u32) {
    let word_idx = elem_idx / 2u;
    let shift = (elem_idx % 2u) * 16u;
    let mask = 0xFFFFu << shift;
    let add_val = half_to_f32(add_bits, 0u);
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let old_bits = (old >> shift) & 0xFFFFu;
        let sum = half_to_f32(old_bits, 0u) + add_val;
        let new_bits = f32_to_half(sum) & 0xFFFFu;
        let desired = (old & ~mask) | (new_bits << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
#endif

#ifdef MODE_F16_EMU
fn atomic_set_half(elem_idx: u32, value_bits: u32) {
    let word_idx = elem_idx / 2u;
    let shift = (elem_idx % 2u) * 16u;
    let mask = 0xFFFFu << shift;
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let desired = (old & ~mask) | ((value_bits & 0xFFFFu) << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
fn atomic_add_half(elem_idx: u32, add_bits: u32) {
    let word_idx = elem_idx / 2u;
    let shift = (elem_idx % 2u) * 16u;
    let mask = 0xFFFFu << shift;
    let add_val = half_to_f32(add_bits, 0u);
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let old_bits = (old >> shift) & 0xFFFFu;
        let sum = half_to_f32(old_bits, 0u) + add_val;
        let new_bits = f32_to_half(sum) & 0xFFFFu;
        let desired = (old & ~mask) | (new_bits << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
#endif

#ifdef MODE_U8
fn atomic_set_u8(elem_idx: u32, value: u32) {
    let word_idx = elem_idx / 4u;
    let shift = (elem_idx % 4u) * 8u;
    let mask = 0xFFu << shift;
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let desired = (old & ~mask) | ((value & 0xFFu) << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
// u8 add wraps modulo 256 like the CPU `u8 += u8` (no saturation).
fn atomic_add_u8(elem_idx: u32, value: u32) {
    let word_idx = elem_idx / 4u;
    let shift = (elem_idx % 4u) * 8u;
    let mask = 0xFFu << shift;
    loop {
        let old = atomicLoad(&dst[word_idx]);
        let old_b = (old >> shift) & 0xFFu;
        let new_b = (old_b + value) & 0xFFu;
        let desired = (old & ~mask) | (new_b << shift);
        let r = atomicCompareExchangeWeak(&dst[word_idx], old, desired);
        if (r.exchanged) { return; }
    }
}
#endif

#ifdef MODE_I64
// Two-word lo/hi store protocol: load both words, CAS the high word, then CAS
// the low word; a failed CAS retries from fresh loads. Concurrent duplicate-id
// writers can observe a transient torn pair mid-store (same caveat as the
// two-word CAS add, W13). At quiescence the pair is one writer's value except
// when a writer's low word equals the previous low word (then the second CAS is
// value-wise a no-op and can interleave with another writer's high-word store);
// 64-bit atomicity cannot be built from 32-bit atomics without an extra word.
fn atomic_set_i64(elem_idx: u32, new_lo: u32, new_hi: u32) {
    let w0 = elem_idx * 2u;
    let w1 = w0 + 1u;
    loop {
        let old_lo = atomicLoad(&dst[w0]);
        let old_hi = atomicLoad(&dst[w1]);
        if (old_lo == new_lo && old_hi == new_hi) {
            return;
        }
        let r_hi = atomicCompareExchangeWeak(&dst[w1], old_hi, new_hi);
        if (!r_hi.exchanged) {
            continue;
        }
        let r_lo = atomicCompareExchangeWeak(&dst[w0], old_lo, new_lo);
        if (!r_lo.exchanged) {
            continue;
        }
        return;
    }
}
// Two independent wrapping 32-bit atomic adds: the carry is derived from the
// old low word returned by atomicAdd, so concurrent duplicate-id adds never
// lose a carry and the final 64-bit sum matches CPU wrapping addition exactly.
// The pair is only transiently torn between the two atomicAdds (no other
// invocation reads the pair during the dispatch).
fn atomic_add_i64(elem_idx: u32, add_lo: u32, add_hi: u32) {
    let w0 = elem_idx * 2u;
    let w1 = w0 + 1u;
    let old_lo = atomicAdd(&dst[w0], add_lo);
    let carry = select(0u, 1u, (old_lo + add_lo) < old_lo);
    atomicAdd(&dst[w1], add_hi + carry);
}
#endif

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    if (linear >= params.ne3 * params.ne2 * params.n_rows * params.ne0) {
        return;
    }

    let i_src3 = linear / (params.ne2 * params.n_rows);
    let rem = linear % (params.ne2 * params.n_rows);
    let i_src2 = rem / params.n_rows;
    let i_src1 = rem % params.n_rows;

    let i_idx2 = i_src3 % params.idx2;
    let i_idx1 = i_src2 % params.idx1;

    let idx_pos = params.offset_idx + i_src1 * params.stride_idx0
        + i_idx1 * params.stride_idx1 + i_idx2 * params.stride_idx2;
    let idx_val = idx[idx_pos];

    let dst_pos = params.offset_dst + idx_val * params.stride_dst1
        + i_src2 * params.stride_dst2 + i_src3 * params.stride_dst3;
    let src_pos = params.offset_src + i_src1 * params.stride_src1
        + i_src2 * params.stride_src2 + i_src3 * params.stride_src3;

#ifdef MODE_I64
    let s_lo = src[src_pos * 2u];
    let s_hi = src[src_pos * 2u + 1u];
#ifdef ADD
    atomic_add_i64(dst_pos, s_lo, s_hi);
#else
    atomic_set_i64(dst_pos, s_lo, s_hi);
#endif
#else
#ifdef MODE_U8
    let s_byte = (src[src_pos / 4u] >> ((src_pos % 4u) * 8u)) & 0xFFu;
#ifdef ADD
    atomic_add_u8(dst_pos, s_byte);
#else
    atomic_set_u8(dst_pos, s_byte);
#endif
#else
    let s_half = (src[src_pos / 2u] >> ((src_pos % 2u) * 16u)) & 0xFFFFu;
#ifdef ADD
    atomic_add_half(dst_pos, s_half);
#else
    atomic_set_half(dst_pos, s_half);
#endif
#endif
#endif
}
