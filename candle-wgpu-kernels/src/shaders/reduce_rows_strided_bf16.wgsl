// Last-dim reduce over a possibly strided packed-bf16 source: one workgroup
// per row, reduced-dim stride taken from params. Each element is decoded from
// its u32 word to f32, accumulated in f32 (same numerics as the former f32
// hub), and the result is encoded back to bf16 with an atomic half-word store
// so odd row lengths cannot race with the neighbouring row's half-word.
// mode: 0 = sum, 1 = max, 2 = min.
@group(0) @binding(0)
var<storage, read_write> src: array<u32>;

@group(0) @binding(1)
var<storage, read_write> dst: array<atomic<u32>>;

struct Params {
    offset_src: u32, // in elements
    offset_dst: u32, // in elements

    stride_src0: u32, // reduced dim
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,

    ne0: u32, // reduced dim len
    ne1: u32,
    ne2: u32,

    row_begin: u32,
    mode: u32,
    _pad0: u32,
};

@group(0) @binding(2)
var<uniform> params: Params;

const FLOAT_MIN: f32 = -3.4028235e38;
const FLOAT_MAX: f32 = 3.4028235e38;

var<workgroup> shared_val: array<f32, WG_SIZE>;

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
fn store_bf16(idx: u32, v: f32) {
    let wi = idx / 2u;
    let half = idx % 2u;
    let p = bf16_bits(v);
    let shift = half * 16u;
    let keep = select(0x0000ffffu, 0xffff0000u, half == 0u);
    loop {
        let old = atomicLoad(&dst[wi]);
        let desired = (old & keep) | (p << shift);
        let res = atomicCompareExchangeWeak(&dst[wi], old, desired);
        if (res.exchanged) { break; }
    }
}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {

    var i = params.row_begin + wid.x;
    let i3 = i / (params.ne2 * params.ne1);
    i = i % (params.ne2 * params.ne1);
    let i2 = i / params.ne1;
    let i1 = i % params.ne1;
    let row = params.offset_src + i3 * params.stride_src3 + i2 * params.stride_src2 + i1 * params.stride_src1;

    var acc: f32 = 0.0;
    if (params.mode == 1u) {
        acc = FLOAT_MIN;
    } else if (params.mode == 2u) {
        acc = FLOAT_MAX;
    }
    for (var col = lid.x; col < params.ne0; col += WG_SIZE) {
        let e = row + col * params.stride_src0;
        let val = bf16_to_f32(src[e / 2u], e % 2u);
        if (params.mode == 0u) {
            acc += val;
        } else if (params.mode == 1u) {
            acc = max(acc, val);
        } else {
            acc = min(acc, val);
        }
    }
    shared_val[lid.x] = acc;
    workgroupBarrier();

    var offset: u32 = WG_SIZE >> 1;
    while (offset > 0u) {
        if (lid.x < offset) {
            let other = shared_val[lid.x + offset];
            if (params.mode == 0u) {
                shared_val[lid.x] = shared_val[lid.x] + other;
            } else if (params.mode == 1u) {
                shared_val[lid.x] = max(shared_val[lid.x], other);
            } else {
                shared_val[lid.x] = min(shared_val[lid.x], other);
            }
        }
        workgroupBarrier();
        offset >>= 1;
    }

    if (lid.x == 0u) {
        store_bf16(params.offset_dst + params.row_begin + wid.x, shared_val[0]);
    }
}
