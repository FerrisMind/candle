// Last-dim cumsum over packed f16 (no `enable f16`). Accumulates in f32 (same
// numerics as the former f32 hub) and writes each result back to its u32
// half-word with an atomic CAS so odd row lengths / thread-chunk boundaries
// cannot race on the shared word.
@group(0) @binding(0)
var<storage, read_write> src: array<u32>;

@group(0) @binding(1)
var<storage, read_write> dst: array<atomic<u32>>;

struct Params {
    offset_src: u32, // in elements
    offset_dst: u32, // in elements
    ne0: u32,
    _pad0: u32,
};

@group(0) @binding(2)
var<uniform> params: Params;

var<workgroup> shared_sum: array<f32, WG_SIZE>;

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
fn load_f16(idx: u32) -> f32 {
    return f16_to_f32(src[idx / 2u], idx % 2u);
}
fn store_f16(idx: u32, v: f32) {
    let wi = idx / 2u;
    let half = idx % 2u;
    let p = f32_to_f16_bits(bitcast<u32>(v));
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
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * num_wg.x;
    let row_idx = params.offset_src + row * params.ne0;
    let elems = (params.ne0 + WG_SIZE - 1) / WG_SIZE;
    var local_sum: f32 = 0.0;
    for (var col = lid.x * elems; col < (lid.x + 1) * elems && col < params.ne0; col ++) {
        local_sum += load_f16(row_idx + col);
    }
    shared_sum[lid.x] = local_sum;
    workgroupBarrier();

    // upsweep
    var offset = 1u;
    while (offset < WG_SIZE) {
        let idx = (lid.x + 1) * offset * 2 - 1;
        if (idx < WG_SIZE) {
            shared_sum[idx] = shared_sum[idx] + shared_sum[idx - offset];
        }
        workgroupBarrier();
        offset <<= 1;
    }

    // set last to 0 for exclusive sum
    if (lid.x == 0) {
        shared_sum[WG_SIZE - 1] = 0.0;
    }
    workgroupBarrier();

    // downsweep
    offset = WG_SIZE >> 1;
    while (offset > 0) {
        let idx = (lid.x + 1) * offset * 2 - 1;
        if (idx < WG_SIZE) {
            let t = shared_sum[idx - offset];
            shared_sum[idx - offset] = shared_sum[idx];
            shared_sum[idx] = shared_sum[idx] + t;
        }
        workgroupBarrier();
        offset = offset >> 1;
    }

    // shared_sum[lid] is exclusive prefix sum up to this thread.
    var running_sum = shared_sum[lid.x];
    for (var col = lid.x * elems; col < (lid.x + 1) * elems && col < params.ne0; col ++) {
        running_sum += load_f16(row_idx + col);
        store_f16(params.offset_dst + row * params.ne0 + col, running_sum);
    }
}
