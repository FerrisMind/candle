enable f16;

#ifdef SRC_F32
#define SRC_TYPE f32
#elif defined(SRC_F16)
#define SRC_TYPE f16
#elif defined(SRC_U32)
#define SRC_TYPE u32
#elif defined(SRC_I32)
#define SRC_TYPE i32
#endif

#ifdef DST_F32
#define DST_TYPE f32
#elif defined(DST_F16)
#define DST_TYPE f16
#elif defined(DST_I32)
#define DST_TYPE i32
#elif defined(DST_U32)
#define DST_TYPE u32
#endif

#ifdef F32_TO_F16_EXACT
// Bit-exact IEEE-754 round-to-nearest-even f32 -> f16. Some drivers (e.g.
// Polaris/RX 570) mis-round the native f32 -> f16 conversion by 1 ulp, so
// compute the half bits manually and store the exact half value.
fn f32_to_f16_bits(x: u32) -> u32 {
    let sign = (x >> 16u) & 0x8000u;
    let abs = x & 0x7fffffffu;

    // Inf / NaN.
    if (abs >= 0x7f800000u) {
        if (abs > 0x7f800000u) {
            let payload = (abs >> 13u) & 0x3ffu;
            return sign | 0x7e00u | payload;
        }
        return sign | 0x7c00u;
    }

    let exp = abs >> 23u;
    let mant = abs & 0x7fffffu;

    // Overflow: exponent >= 143 (>= 2^16) always rounds to Inf.
    if (exp >= 143u) {
        return sign | 0x7c00u;
    }

    // Normal half: f32 exponent 113..=142 -> half exponent 1..=30.
    if (exp >= 113u) {
        var bits = ((exp - 112u) << 10u) | (mant >> 13u);
        let rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (bits & 1u) != 0u)) {
            bits = bits + 1u;
        }
        return sign | bits;
    }

    // Subnormal / zero half.
    if (exp < 102u) {
        return sign;
    }
    if (exp == 102u) {
        if (mant == 0u) {
            return sign;
        }
        return sign | 1u;
    }

    // 103 <= exp <= 112: shift the 24-bit significand into half subnormal units.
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
#endif

// Rust `as` float -> integer: truncate toward zero, saturate at destination
// bounds, NaN -> 0. Driver conversion built-ins clamp to the largest
// f32-representable integer / return MIN on NaN, so use explicit helpers.
// NaN is detected from the bits: `v != v` is lowered as an ordered comparison
// by some drivers (returns false on NaN).
fn f32_is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn f32_to_i32_sat(v: f32) -> i32 {
    if (f32_is_nan(v)) { return 0; }
    if (v >= 2147483648.0) { return 2147483647; }
    if (v <= -2147483648.0) { return -2147483648; }
    return i32(trunc(v));
}

fn f32_to_u32_sat(v: f32) -> u32 {
    if (f32_is_nan(v)) { return 0u; }
    if (v <= 0.0) { return 0u; }
    if (v >= 4294967296.0) { return 4294967295u; }
    return u32(trunc(v));
}

@group(0) @binding(0)
var<storage, read_write> src: array<SRC_TYPE>;

@group(0) @binding(1)
var<storage, read_write> dst: array<DST_TYPE>;

struct Params{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,

    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,


    stride_dst0: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,

    src_ne0: u32,
    src_ne1: u32,
    src_ne2: u32,

    dst_ne0: u32,
    dst_ne1: u32,
    dst_ne2: u32,

    elem_base: u32,
};

@group(0) @binding(2)
var<uniform> params: Params;

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let linear = (wid.x + wid.y * num_wg.x) * WG_SIZE + lid.x;
    if (linear >= params.ne) {
        return;
    }

    var i = linear + params.elem_base;
    let i3 = i / (params.src_ne2 * params.src_ne1 * params.src_ne0);
    i = i % (params.src_ne2 * params.src_ne1 * params.src_ne0);
    let i2 = i / (params.src_ne1 * params.src_ne0);
    i = i % (params.src_ne1 * params.src_ne0);
    let i1 = i / params.src_ne0;
    let i0 = i % params.src_ne0;

    var j = linear + params.elem_base;
    let j3 = j / (params.dst_ne2 * params.dst_ne1 * params.dst_ne0);
    j = j % (params.dst_ne2 * params.dst_ne1 * params.dst_ne0);
    let j2 = j / (params.dst_ne1 * params.dst_ne0);
    j = j % (params.dst_ne1 * params.dst_ne0);
    let j1 = j / params.dst_ne0;
    let j0 = j % params.dst_ne0;

    let src_idx = i0 * params.stride_src0 + i1 * params.stride_src1 +
                  i2 * params.stride_src2 + i3 * params.stride_src3;

    let dst_idx = j0 * params.stride_dst0 + j1 * params.stride_dst1 +
                  j2 * params.stride_dst2 + j3 * params.stride_dst3;

#ifdef F32_TO_F16_EXACT
    let f16_bits = f32_to_f16_bits(bitcast<u32>(src[params.offset_src + src_idx]));
    // `unpack2x16float` yields the exact f32 value of the encoded half; the
    // f32->f16 conversion back is exact for every finite/inf/zero value because
    // it is already representable. WGSL has no u16 scalar type, so there is no
    // `bitcast<f16>(u16)` way to store the NaN bit pattern directly: NaN
    // payloads round-trip through f32 and a driver may quiet/canonicalize them.
    // Tested payloads are bit-identical on RTX 3060 (Vulkan) and RX 570 uses
    // the packed-u32 emulated cast path; treat NaN payload equality on other
    // shader-f16 drivers as a minor limitation.
    let f16_val = unpack2x16float(f16_bits)[0];
    dst[params.offset_dst + dst_idx] = f16(f16_val);
#elif defined(FLOAT_TO_INT_SAT_I32)
    dst[params.offset_dst + dst_idx] =
        f32_to_i32_sat(f32(src[params.offset_src + src_idx]));
#elif defined(FLOAT_TO_INT_SAT_U32)
    dst[params.offset_dst + dst_idx] =
        f32_to_u32_sat(f32(src[params.offset_src + src_idx]));
#else
    dst[params.offset_dst + dst_idx] = DST_TYPE((src[params.offset_src + src_idx]));
#endif
}

