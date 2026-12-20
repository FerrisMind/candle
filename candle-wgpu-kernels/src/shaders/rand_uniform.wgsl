#include "rand_common.wgsl"

struct Params {
    seed_lo: u32,
    seed_hi: u32,
    min_val: f32,
    max_val: f32,
    ne: u32,
}

@group(0) @binding(0)
var<storage, read_write> dst: array<DataType>;

@group(0) @binding(1)
var<uniform> params: Params;

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    if (linear >= params.ne) {
        return;
    }
    let u = rand01_from_seed(params.seed_lo, params.seed_hi, linear);
    let span = params.max_val - params.min_val;
    dst[linear] = DataType(params.min_val + u * span);
}
