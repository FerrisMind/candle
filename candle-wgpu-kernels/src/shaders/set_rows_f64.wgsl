// Native f64 scatter_set / scatter_add (last dim).
//
// SET (no ADD define): dst is `array<f64>` and each invocation stores the
// source f64 directly. Requires the adapter SHADER_F64 feature.
//
// ADD: dst is an `array<atomic<u32>>` lo/hi word pair (WGSL/naga has no
// f64 <-> u32-pair bitcast, so a f64 CAS cannot be built from native f64
// arithmetic). The new value is computed by a bit-exact software IEEE-754
// binary64 addition on the two u32 words and committed with the lo/hi CAS
// pair protocol (same torn-pair caveat as the i64 scatter-add path, W13).
// The software path matches CPU f64 rounding (RNE), subnormals, Inf and NaN
// quieting, and needs no SHADER_F64 feature; the host still gates the whole
// F64 scatter path on SHADER_F64 and falls back to the F32 hub otherwise.
@group(0) @binding(1) var<storage, read_write> idx: array<u32>;

#ifdef ADD
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;
#else
@group(0) @binding(0) var<storage, read_write> src: array<f64>;
@group(0) @binding(2) var<storage, read_write> dst: array<f64>;
#endif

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

#ifdef ADD
struct U64 {
    lo: u32,
    hi: u32,
};

struct Shifted {
    v: U64,
    lost: bool,
};

fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return U64(lo, a.hi + b.hi + carry);
}

fn u64_sub(a: U64, b: U64) -> U64 {
    let borrow = select(0u, 1u, a.lo < b.lo);
    return U64(a.lo - b.lo, a.hi - b.hi - borrow);
}

fn u64_lt(a: U64, b: U64) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo < b.lo;
}

fn u64_is_zero(a: U64) -> bool {
    return a.hi == 0u && a.lo == 0u;
}

fn u64_shl(a: U64, n: u32) -> U64 {
    if (n >= 64u) {
        return U64(0u, 0u);
    }
    if (n >= 32u) {
        return U64(0u, a.lo << (n - 32u));
    }
    if (n == 0u) {
        return a;
    }
    return U64(a.lo << n, (a.hi << n) | (a.lo >> (32u - n)));
}

fn u64_shr_sticky(a: U64, n: u32, in_lost: bool) -> Shifted {
    if (n == 0u) {
        return Shifted(a, in_lost);
    }
    if (n >= 64u) {
        return Shifted(U64(0u, 0u), in_lost || a.lo != 0u || a.hi != 0u);
    }
    var lost = in_lost;
    var hi = a.hi;
    var lo = a.lo;
    if (n >= 32u) {
        let r = n - 32u;
        lost = lost || (lo != 0u);
        if (r > 0u) {
            lost = lost || ((hi & ((1u << r) - 1u)) != 0u);
        }
        lo = hi >> r;
        hi = 0u;
    } else {
        lost = lost || ((lo & ((1u << n) - 1u)) != 0u);
        lo = (lo >> n) | (hi << (32u - n));
        hi = hi >> n;
    }
    return Shifted(U64(lo, hi), lost);
}

fn u64_shr1(a: U64) -> U64 {
    return U64((a.lo >> 1u) | (a.hi << 31u), a.hi >> 1u);
}

fn clz32(x: u32) -> u32 {
    var v = x;
    var n = 0u;
    if (v == 0u) {
        return 32u;
    }
    while (v < 0x80000000u) {
        v = v << 1u;
        n = n + 1u;
    }
    return n;
}

fn u64_msb(a: U64) -> u32 {
    if (a.hi != 0u) {
        return 32u + (31u - clz32(a.hi));
    }
    return 31u - clz32(a.lo);
}

// IEEE-754 binary64 addition (round-to-nearest-even) on raw lo/hi words.
// Returns the sum's {lo, hi} bit pattern.
fn f64_add_bits(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> U64 {
    let sign_a = (a_hi >> 31u) & 1u;
    let sign_b = (b_hi >> 31u) & 1u;
    let exp_a = (a_hi >> 20u) & 0x7ffu;
    let exp_b = (b_hi >> 20u) & 0x7ffu;
    let frac_a_lo = a_lo;
    let frac_a_hi = a_hi & 0xfffffu;
    let frac_b_lo = b_lo;
    let frac_b_hi = b_hi & 0xfffffu;

    // NaN: quiet the first NaN operand (matches x86 addsd destination-first).
    let a_nan = exp_a == 0x7ffu && (frac_a_hi != 0u || frac_a_lo != 0u);
    let b_nan = exp_b == 0x7ffu && (frac_b_hi != 0u || frac_b_lo != 0u);
    if (a_nan) {
        return U64(a_lo, a_hi | 0x00080000u);
    }
    if (b_nan) {
        return U64(b_lo, b_hi | 0x00080000u);
    }
    let a_inf = exp_a == 0x7ffu;
    let b_inf = exp_b == 0x7ffu;
    if (a_inf && b_inf) {
        if (sign_a == sign_b) {
            return U64(a_lo, a_hi);
        }
        // inf + -inf: x86 real indefinite NaN.
        return U64(0u, 0xfff80000u);
    }
    if (a_inf) {
        return U64(a_lo, a_hi);
    }
    if (b_inf) {
        return U64(b_lo, b_hi);
    }

    let a_zero = exp_a == 0u && frac_a_hi == 0u && frac_a_lo == 0u;
    let b_zero = exp_b == 0u && frac_b_hi == 0u && frac_b_lo == 0u;
    if (a_zero && b_zero) {
        // RNE: only -0 + -0 yields -0.
        return U64(0u, (sign_a & sign_b) << 31u);
    }
    if (a_zero) {
        return U64(b_lo, b_hi);
    }
    if (b_zero) {
        return U64(a_lo, a_hi);
    }

    // 53-bit significands (implicit bit for normals); value = sig * 2^p.
    var sig_a = U64(frac_a_lo, frac_a_hi);
    if (exp_a != 0u) {
        sig_a = U64(sig_a.lo, sig_a.hi | 0x100000u);
    }
    var sig_b = U64(frac_b_lo, frac_b_hi);
    if (exp_b != 0u) {
        sig_b = U64(sig_b.lo, sig_b.hi | 0x100000u);
    }
    var p_a: i32 = -1074;
    if (exp_a != 0u) {
        p_a = i32(exp_a) - 1075;
    }
    var p_b: i32 = -1074;
    if (exp_b != 0u) {
        p_b = i32(exp_b) - 1075;
    }
    var s_a = sign_a;
    var s_b = sign_b;
    if (p_a < p_b) {
        let tsig = sig_a;
        sig_a = sig_b;
        sig_b = tsig;
        let tp = p_a;
        p_a = p_b;
        p_b = tp;
        let tsign = s_a;
        s_a = s_b;
        s_b = tsign;
    }

    // Scale both significands by 8 (3 extra bits: guard, round, sticky slot)
    // and align the smaller exponent to the larger (p_a >= p_b).
    let sa3 = u64_shl(sig_a, 3u);
    let aligned = u64_shr_sticky(u64_shl(sig_b, 3u), u32(p_a - p_b), false);
    let sb3 = aligned.v;
    var lost = aligned.lost;

    var res_sign = s_a;
    var m = U64(0u, 0u);
    if (s_a == s_b) {
        m = u64_add(sa3, sb3);
    } else if (u64_lt(sa3, sb3)) {
        res_sign = s_b;
        m = u64_sub(sb3, sa3);
    } else if (u64_lt(sb3, sa3)) {
        res_sign = s_a;
        m = u64_sub(sa3, sb3);
        if (lost) {
            // Aligning sb3 discarded eps in (0, 1) of bit 0, so the exact
            // difference is (sa3 - sb3_trunc - eps): borrow one unit and keep
            // the positive residual (1 - eps) as the sticky bit. Without this
            // borrow, rounding can round up when the exact value is below the
            // halfway point.
            m = u64_sub(m, U64(1u, 0u));
        }
    } else {
        if (lost) {
            // Unreachable for normal/subnormal operands (losing bits requires
            // an exponent gap >= 4, where the aligned operand is < 1/16 of the
            // other, so cancellation cannot reach exact equality).
            return U64(0u, res_sign << 31u);
        }
        // Exact cancellation: RNE gives +0.
        return U64(0u, 0u);
    }

    if (u64_is_zero(m)) {
        if (lost) {
            return U64(0u, res_sign << 31u);
        }
        return U64(0u, 0u);
    }

    // Normalize so the MSB sits at bit 55 (hidden bit + 52 mantissa + 3 extra).
    let k = u64_msb(m);
    var n = m;
    var shift_amt: i32 = 0;
    if (k > 55u) {
        let sh = u64_shr_sticky(m, k - 55u, lost);
        n = sh.v;
        lost = sh.lost;
        shift_amt = i32(k - 55u);
    } else if (k < 55u) {
        n = u64_shl(m, 55u - k);
        shift_amt = -i32(55u - k);
    }
    // Value ~= n * 2^(p_a - 3 + shift_amt); the 53-bit significand (n >> 3)
    // has LSB exponent elsb.
    let elsb: i32 = p_a + shift_amt;

    if (elsb < -1074) {
        // Subnormal result: round to the fixed LSB weight 2^-1074. Shift by
        // s + 2 so bit 0 is the guard bit and the remaining lost bits are
        // sticky.
        let s = u32(-1074 - elsb);
        let sh = u64_shr_sticky(n, s + 2u, lost);
        let w = sh.v;
        let guard = w.lo & 1u;
        let s_sub = u64_shr1(w);
        let inc = select(0u, 1u, guard != 0u && (sh.lost || (s_sub.lo & 1u) != 0u));
        let r = u64_add(s_sub, U64(inc, 0u));
        if (r.hi >= 0x100000u) {
            // Rounded up to the smallest normal.
            return U64(0u, (res_sign << 31u) | 0x00100000u);
        }
        return U64(r.lo, (res_sign << 31u) | (r.hi & 0xfffffu));
    }

    let biased: i32 = elsb + 1075;
    if (biased >= 2047) {
        return U64(0u, (res_sign << 31u) | 0x7ff00000u);
    }
    let s53 = u64_shr_sticky(n, 3u, false).v;
    let g = (n.lo >> 2u) & 1u;
    let rbit = (n.lo >> 1u) & 1u;
    let sbit = (n.lo & 1u) | select(0u, 1u, lost);
    let inc = select(0u, 1u, g != 0u && (rbit != 0u || sbit != 0u || (s53.lo & 1u) != 0u));
    var s_fin = u64_add(s53, U64(inc, 0u));
    var biased_fin = u32(biased);
    if (s_fin.hi >= 0x200000u) {
        // Rounding carried out of the 53-bit significand.
        s_fin = U64((s_fin.lo >> 1u) | ((s_fin.hi & 1u) << 31u), s_fin.hi >> 1u);
        biased_fin = biased_fin + 1u;
        if (biased_fin >= 0x7ffu) {
            return U64(0u, (res_sign << 31u) | 0x7ff00000u);
        }
    }
    let hi = (res_sign << 31u) | (biased_fin << 20u) | (s_fin.hi & 0xfffffu);
    return U64(s_fin.lo, hi);
}

// Two-word lo/hi CAS pair for f64 scatter-add. Same torn-read caveat as the
// i64 pair protocol (W13): the pair is not updated atomically across both
// words; a concurrent duplicate-id writer can observe an intermediate pair.
fn atomic_add_f64(elem_idx: u32, add_lo: u32, add_hi: u32) {
    let w0 = elem_idx * 2u;
    let w1 = w0 + 1u;
    loop {
        let old_lo = atomicLoad(&dst[w0]);
        let old_hi = atomicLoad(&dst[w1]);
        let new_v = f64_add_bits(old_lo, old_hi, add_lo, add_hi);
        let r_hi = atomicCompareExchangeWeak(&dst[w1], old_hi, new_v.hi);
        if (!r_hi.exchanged) {
            continue;
        }
        let r_lo = atomicCompareExchangeWeak(&dst[w0], old_lo, new_v.lo);
        if (!r_lo.exchanged) {
            // Roll the hi word back to old_hi if no other writer replaced it.
            loop {
                let cur_hi = atomicLoad(&dst[w1]);
                if (cur_hi != new_v.hi) {
                    break;
                }
                let r2 = atomicCompareExchangeWeak(&dst[w1], cur_hi, old_hi);
                if (r2.exchanged) {
                    break;
                }
            }
            continue;
        }
        return;
    }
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

#ifdef ADD
    let add_lo = src[src_pos * 2u];
    let add_hi = src[src_pos * 2u + 1u];
    atomic_add_f64(dst_pos, add_lo, add_hi);
#else
    dst[dst_pos] = src[src_pos];
#endif
}
