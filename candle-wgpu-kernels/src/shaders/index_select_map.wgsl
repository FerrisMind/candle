// Segmented index-select (gather) used when the source table is too large to bind
// in one storage binding (> max_storage_buffer_binding_size). The source is split
// into contiguous row segments; each dispatch binds one segment and reads the
// ORIGINAL ids directly, skipping ids outside [row_start, row_end). This avoids
// a host readback of the ids on every call (no sync, no per-segment host scan).
//
// Bindings:
//   0 src    : array<SRC_TYPE>  — the bound segment (index 0 == segment base row)
//   1 ids    : array<u32>       — original flat id tensor
//   2 dst    : array<f32>       — the full destination (row i lands at i*right_size)
//   3 params : uniform
//
// One thread per output row; each copies `right_size` contiguous elements.

enable f16;

struct MapParams {
    right_size: u32,
    count: u32,
    row_start: u32,
    row_end: u32,
    offset_ids: u32,
    offset_src: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<SRC_TYPE>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: MapParams;

const WG_SIZE: u32 = 256u;

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let i = gid.x + gid.y * num_wg.x * WG_SIZE;
    if (i >= params.count) {
        return;
    }
    let id = ids[params.offset_ids + i];
    if (id < params.row_start || id >= params.row_end) {
        return;
    }
    let row = id - params.row_start;
    let dst_off = i * params.right_size;
    let src_base = params.offset_src + row * params.right_size;
    for (var c: u32 = 0u; c < params.right_size; c++) {
        dst[dst_off + c] = f32(src[src_base + c]);
    }
}
