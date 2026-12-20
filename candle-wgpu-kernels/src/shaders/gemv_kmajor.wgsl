// Dense m == 1 K-major matrix-vector product (GEMV): out[row] = sum_k x[k] * W[row, k].
//
// This is the decode-time layout of every `candle-nn` `Linear` weight: stored as
// (n, k) and used transposed as (k, n), so the transposed view has stride_k == 1
// (contiguous along K, one row per output column). A one-thread-per-output-column
// kernel would read W with a stride of k elements between adjacent lanes (fully
// uncoalesced); instead this kernel assigns ONE 64-LANE GROUP to each output row
// and reduces over K cooperatively:
//   - 64 lanes read consecutive K elements of the same row (coalesced 256B
//     transactions for F32; packed variants read 16-bit halves of u32 words),
//   - each lane accumulates its partial dot product in f32,
//   - a shared-memory tree reduction combines the 64 lane partials,
//   - lane 0 writes the row's output element.
// 4 groups (256 threads) per workgroup -> 4 output rows per workgroup. The 64-lane
// group matches a GCN wavefront on Polaris (RX 570) and spans two warps on NVIDIA.
//
// Layout assumptions (guaranteed by the dispatch guard):
//   x : (1, k)        -> x[offset_x + kk]
//   W : (k, n) K-major -> W[offset_w + row * stride_n + kk]   (stride_k == 1)
//   dst : (1, n)      -> dst[offset_d + row]
//
// Variants (selected by the preprocessor in candle-wgpu-kernels):
//   default            : F32 or native F16 (`SRC_TYPE`/`DST_TYPE`, `enable f16;`)
//   DST_F16            : native F16 with direct exact f16 output (common_decls)
//   GEMV_PACKED_F16    : packed-u16 F16 emulation (no `enable f16`)
//   GEMV_PACKED_BF16   : packed-u16 BF16 (no `enable f16`)

enable f16;

#include "common_decls.tmpl"

struct GemvKmajParams {
    k: u32,
    n: u32,
    offset_x: u32,
    offset_w: u32,
    stride_n: u32,
    offset_d: u32,
    _pad0: u32,
    _pad1: u32,
};

#ifdef GEMV_PACKED_F16
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;
#else
#ifdef GEMV_PACKED_BF16
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;
#else
@group(0) @binding(0) var<storage, read> x: array<SRC_TYPE>;
@group(0) @binding(1) var<storage, read> w: array<SRC_TYPE>;
@group(0) @binding(2) var<storage, read_write> dst: array<DST_TYPE>;
#endif
#endif

@group(0) @binding(3) var<uniform> params: GemvKmajParams;

const LANES: u32 = 64u;
const WARPS: u32 = 4u;
const WG_SIZE: u32 = 256u;
const ROWS_PER_WG: u32 = 4u;

// Per-thread partial sums for the workgroup-wide warp reduction.
var<workgroup> red: array<f32, 256>;

#ifdef GEMV_PACKED_F16
// Exact IEEE-754 round-to-nearest-even f32 -> f16 bits (same helper as
// common_decls `DST_F16` / cpy.wgsl) so packed output is bit-identical to the
// f32-dst + exact conversion path.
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
#endif

#ifdef GEMV_PACKED_BF16
fn bf16_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (bits >> 16u) | 0x0040u;
    }
    return ((bits + (0x7fffu + ((bits >> 16u) & 1u))) >> 16u) & 0xffffu;
}
#endif

fn load_x(idx: u32) -> f32 {
#ifdef GEMV_PACKED_F16
    let p = unpack2x16float(x[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
#else
#ifdef GEMV_PACKED_BF16
    let word = x[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return bitcast<f32>(((word >> shift) & 0xffffu) << 16u);
#else
    return f32(x[idx]);
#endif
#endif
}

fn load_w(idx: u32) -> f32 {
#ifdef GEMV_PACKED_F16
    let p = unpack2x16float(w[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
#else
#ifdef GEMV_PACKED_BF16
    let word = w[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return bitcast<f32>(((word >> shift) & 0xffffu) << 16u);
#else
    return f32(w[idx]);
#endif
#endif
}

fn store_dst(idx: u32, v: f32) {
#ifdef GEMV_PACKED_F16
    let bits = f32_to_f16_bits(bitcast<u32>(v));
    let wi = idx >> 1u;
    let half = idx & 1u;
    let shift = half * 16u;
    let keep = select(0x0000ffffu, 0xffff0000u, half == 0u);
    loop {
        let old = atomicLoad(&dst[wi]);
        let desired = (old & keep) | (bits << shift);
        let res = atomicCompareExchangeWeak(&dst[wi], old, desired);
        if (res.exchanged) {
            break;
        }
    }
#else
#ifdef GEMV_PACKED_BF16
    let bits = bf16_bits(v);
    let wi = idx >> 1u;
    let half = idx & 1u;
    let shift = half * 16u;
    let keep = select(0x0000ffffu, 0xffff0000u, half == 0u);
    loop {
        let old = atomicLoad(&dst[wi]);
        let desired = (old & keep) | (bits << shift);
        let res = atomicCompareExchangeWeak(&dst[wi], old, desired);
        if (res.exchanged) {
            break;
        }
    }
#else
    dst[idx] = dst_value(v);
#endif
#endif
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid / LANES;
    let lane = tid % LANES;
    // Flatten the 2D grid (x capped per dimension by the host dispatcher) so the
    // dispatch can split total workgroups under the workgroup-per-dimension cap.
    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let row = wg_linear * ROWS_PER_WG + warp;

    var acc = 0.0f;
    if (row < params.n) {
        let w_row = params.offset_w + row * params.stride_n;
        let x_base = params.offset_x;
        let k = params.k;
        var kk = lane;
        // Unroll 4 in-flight coalesced loads per lane (stride 64 along K).
        while (kk < k) {
            let rem = k - kk;
            if (rem > 192u) {
                let x0 = load_x(x_base + kk);
                let w0 = load_w(w_row + kk);
                let x1 = load_x(x_base + kk + 64u);
                let w1 = load_w(w_row + kk + 64u);
                let x2 = load_x(x_base + kk + 128u);
                let w2 = load_w(w_row + kk + 128u);
                let x3 = load_x(x_base + kk + 192u);
                let w3 = load_w(w_row + kk + 192u);
                acc = fma(x0, w0, acc);
                acc = fma(x1, w1, acc);
                acc = fma(x2, w2, acc);
                acc = fma(x3, w3, acc);
                kk = kk + 256u;
            } else {
                acc = fma(load_x(x_base + kk), load_w(w_row + kk), acc);
                kk = kk + 64u;
            }
        }
    }

    red[tid] = acc;
    workgroupBarrier();

    // Per-row tree reduction over the 64 lanes (shared-memory, no subgroup
    // extension dependency so this runs on every adapter).
    var off = 32u;
    loop {
        if (lane < off) {
            red[tid] = red[tid] + red[tid + off];
        }
        workgroupBarrier();
        if (off == 1u) {
            break;
        }
        off = off >> 1u;
    }

    if (lane == 0u && row < params.n) {
        store_dst(params.offset_d + row, red[tid]);
    }
}
