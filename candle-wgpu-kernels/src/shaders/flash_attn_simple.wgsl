// Fused Flash Attention with GQA support for wgpu.
// Computes: O = softmax(Q * K^T * scale + causal_mask) * V
// Uses online softmax to avoid materializing the full attention matrix.
// Handles GQA: num_heads may differ from num_kv_heads.
// Supports different QK and V head dimensions.
//
// Generic fallback for head_dim/head_dim_v > 128 (tiled kernel covers <= 128)
// or adapters without enough workgroup storage for the shared K/V tiles.
//
// One 64-lane workgroup owns one (batch, head, q_row):
//   - the QK dot product is split across lanes (d = lane + j * 64) and
//     reduced through a 64-entry workgroup buffer; K loads are coalesced;
//   - Q is cached in 8 per-lane registers (d < 512), with a global-read
//     loop for the rare head_dim > 512 case;
//   - the V/output dimension is split across lanes too: each lane keeps
//     only 8 f32 accumulators in private registers (32 B) instead of a
//     512-entry private array (2 KiB/thread), so occupancy is no longer
//     scratch-bound. head_dim_v > 512 loops over 512-wide d_v tiles.
enable f16;

#include "flash_attn_io.tmpl"

struct Params {
    seq_q: u32,
    seq_kv: u32,
    head_dim: u32,
    head_dim_v: u32,
    num_heads: u32,
    num_kv_heads: u32,
    batch_size: u32,
    scale: f32,
    causal: u32,
    window_size_left: u32,
    window_size_right: u32,
    softcap: f32,
    has_alibi: u32,
};

@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read> alibi_slopes: array<f32>;

const WG: u32 = 64u;
const DV_REG: u32 = 8u;
const DV_TILE: u32 = WG * DV_REG;

var<workgroup> red: array<f32, WG>;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let row = wid.x + wid.y * num_wg.x;
    let total_q_rows = params.batch_size * params.num_heads * params.seq_q;
    if (row >= total_q_rows) { return; }

    let lane = lid.x;
    let D = params.head_dim;
    let Dv = params.head_dim_v;
    let bh = row / params.seq_q;
    let s = row % params.seq_q;
    let b = bh / params.num_heads;
    let h_q = bh % params.num_heads;

    // GQA: map Q head to KV head
    let gqa_factor = max(1u, params.num_heads / params.num_kv_heads);
    let h_kv = h_q / gqa_factor;

    let q_base = (b * params.num_heads + h_q) * params.seq_q * D;
    let k_base = (b * params.num_kv_heads + h_kv) * params.seq_kv * D;
    let v_base = (b * params.num_kv_heads + h_kv) * params.seq_kv * Dv;
    let o_base = (b * params.num_heads + h_q) * params.seq_q * Dv;
    let q_pos = i32(s + (params.seq_kv - params.seq_q));

    // Cache Q in per-lane registers: lane owns d = lane + j * WG.
    let qd0 = lane;
    let qd1 = lane + 64u;
    let qd2 = lane + 128u;
    let qd3 = lane + 192u;
    let qd4 = lane + 256u;
    let qd5 = lane + 320u;
    let qd6 = lane + 384u;
    let qd7 = lane + 448u;
    var q_reg = array<f32, 8>();
    if (qd0 < D) { q_reg[0] = fa_q(q_base + s * D + qd0); } else { q_reg[0] = 0.0; }
    if (qd1 < D) { q_reg[1] = fa_q(q_base + s * D + qd1); } else { q_reg[1] = 0.0; }
    if (qd2 < D) { q_reg[2] = fa_q(q_base + s * D + qd2); } else { q_reg[2] = 0.0; }
    if (qd3 < D) { q_reg[3] = fa_q(q_base + s * D + qd3); } else { q_reg[3] = 0.0; }
    if (qd4 < D) { q_reg[4] = fa_q(q_base + s * D + qd4); } else { q_reg[4] = 0.0; }
    if (qd5 < D) { q_reg[5] = fa_q(q_base + s * D + qd5); } else { q_reg[5] = 0.0; }
    if (qd6 < D) { q_reg[6] = fa_q(q_base + s * D + qd6); } else { q_reg[6] = 0.0; }
    if (qd7 < D) { q_reg[7] = fa_q(q_base + s * D + qd7); } else { q_reg[7] = 0.0; }

    // head_dim_v is processed in 512-wide tiles (one tile for all Dv <= 512).
    let dv_tiles = (Dv + DV_TILE - 1u) / DV_TILE;
    for (var dv_tile: u32 = 0u; dv_tile < dv_tiles; dv_tile++) {
        let dv_base = dv_tile * DV_TILE;
        let dv0 = dv_base + lane;
        let dv1 = dv0 + 64u;
        let dv2 = dv0 + 128u;
        let dv3 = dv0 + 192u;
        let dv4 = dv0 + 256u;
        let dv5 = dv0 + 320u;
        let dv6 = dv0 + 384u;
        let dv7 = dv0 + 448u;

        // Online softmax state (identical in every lane of the workgroup).
        var m: f32 = -1e30;
        var l: f32 = 0.0;

        // Per-lane output accumulator (8 registers, constant-indexed).
        var o_acc = array<f32, 8>();
        o_acc[0] = 0.0;
        o_acc[1] = 0.0;
        o_acc[2] = 0.0;
        o_acc[3] = 0.0;
        o_acc[4] = 0.0;
        o_acc[5] = 0.0;
        o_acc[6] = 0.0;
        o_acc[7] = 0.0;

        // Iterate over KV positions (mask is uniform across the workgroup).
        for (var kv: u32 = 0u; kv < params.seq_kv; kv++) {
            let k_pos = i32(kv);
            if (params.causal != 0u && k_pos > q_pos) { continue; }
            if (params.window_size_left != 0u && k_pos < q_pos - i32(params.window_size_left)) { continue; }
            if (params.window_size_right != 0u && k_pos > q_pos + i32(params.window_size_right)) { continue; }

            // Partial dot(Q[s], K[kv]) over this lane's d elements.
            let k_row = k_base + kv * D;
            var partial: f32 = 0.0;
            if (qd0 < D) { partial += q_reg[0] * fa_k(k_row + qd0); }
            if (qd1 < D) { partial += q_reg[1] * fa_k(k_row + qd1); }
            if (qd2 < D) { partial += q_reg[2] * fa_k(k_row + qd2); }
            if (qd3 < D) { partial += q_reg[3] * fa_k(k_row + qd3); }
            if (qd4 < D) { partial += q_reg[4] * fa_k(k_row + qd4); }
            if (qd5 < D) { partial += q_reg[5] * fa_k(k_row + qd5); }
            if (qd6 < D) { partial += q_reg[6] * fa_k(k_row + qd6); }
            if (qd7 < D) { partial += q_reg[7] * fa_k(k_row + qd7); }
            // head_dim > 512: read the tail directly from global memory.
            for (var d: u32 = lane + 512u; d < D; d += WG) {
                partial += fa_q(q_base + s * D + d) * fa_k(k_row + d);
            }

            // Workgroup reduction of the partial dot product.
            red[lane] = partial;
            workgroupBarrier();
            var off: u32 = 32u;
            for (var step: u32 = 0u; step < 6u; step++) {
                if (lane < off) {
                    red[lane] = red[lane] + red[lane + off];
                }
                workgroupBarrier();
                off = off >> 1u;
            }
            let dot_sum = red[0];
            workgroupBarrier();

            // Compute score = dot(Q[s], K[kv]) * scale
            var score = dot_sum * params.scale;

            // ALiBi bias
            if (params.has_alibi != 0u) {
                let slope = alibi_slopes[h_q];
                score += slope * f32(k_pos - q_pos);
            }

            // Logit softcapping
            if (params.softcap > 0.0) {
                score = params.softcap * tanh(score / params.softcap);
            }

            // Online softmax update
            let m_new = max(m, score);
            let exp_diff = select(0.0, exp(m - m_new), m_new - m < 80.0);
            let w = exp(score - m_new);

            // Rescale this lane's accumulator and add V contribution.
            let v_row = v_base + kv * Dv;
            if (dv0 < Dv) { o_acc[0] = o_acc[0] * exp_diff + w * fa_v(v_row + dv0); }
            if (dv1 < Dv) { o_acc[1] = o_acc[1] * exp_diff + w * fa_v(v_row + dv1); }
            if (dv2 < Dv) { o_acc[2] = o_acc[2] * exp_diff + w * fa_v(v_row + dv2); }
            if (dv3 < Dv) { o_acc[3] = o_acc[3] * exp_diff + w * fa_v(v_row + dv3); }
            if (dv4 < Dv) { o_acc[4] = o_acc[4] * exp_diff + w * fa_v(v_row + dv4); }
            if (dv5 < Dv) { o_acc[5] = o_acc[5] * exp_diff + w * fa_v(v_row + dv5); }
            if (dv6 < Dv) { o_acc[6] = o_acc[6] * exp_diff + w * fa_v(v_row + dv6); }
            if (dv7 < Dv) { o_acc[7] = o_acc[7] * exp_diff + w * fa_v(v_row + dv7); }

            l = l * exp_diff + w;
            m = m_new;
        }

        // Normalize and write output
        let inv_l = select(0.0, 1.0 / l, l > 0.0);
        let o_row = o_base + s * Dv;
        if (dv0 < Dv) { fa_store_o(o_row + dv0, o_acc[0] * inv_l); }
        if (dv1 < Dv) { fa_store_o(o_row + dv1, o_acc[1] * inv_l); }
        if (dv2 < Dv) { fa_store_o(o_row + dv2, o_acc[2] * inv_l); }
        if (dv3 < Dv) { fa_store_o(o_row + dv3, o_acc[3] * inv_l); }
        if (dv4 < Dv) { fa_store_o(o_row + dv4, o_acc[4] * inv_l); }
        if (dv5 < Dv) { fa_store_o(o_row + dv5, o_acc[5] * inv_l); }
        if (dv6 < Dv) { fa_store_o(o_row + dv6, o_acc[6] * inv_l); }
        if (dv7 < Dv) { fa_store_o(o_row + dv7, o_acc[7] * inv_l); }
    }
}
