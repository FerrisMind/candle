// Tiled Flash Attention 2 for wgpu — drop-in replacement for
// flash_attn_simple.wgsl with identical Params/bindings.
// Reference: born flashAttentionShader (Flash Attention 2, Dao et al. 2023).
//
// One workgroup (64 lanes) owns a 64-row Q block of one (batch, head); K and
// V stream through 32-position workgroup-shared tiles, so each K/V element is
// read from global memory once per 64 Q rows instead of once per row — the
// naive kernel re-reads the whole K and V per row (for pi3x decode that is
// ~556 GB of traffic per odd block vs ~4.3 GB here). Online softmax is
// row-local (each lane owns one row), two-phase per tile: scores into
// per-lane registers, per-row block max, single accumulator rescale, then
// accumulate against the shared V tile.
//
// Host must dispatch (ceil(seq_q/64), num_heads, batch_size) workgroups and
// only select this shader when head_dim <= DIM_MAX && head_dim_v <= DIM_MAX
// and the adapter allows the shared-tile storage (2 x 32 x DIM_MAX f32:
// 16 KiB for DIM_MAX=64, 32 KiB for DIM_MAX=128). Private arrays are fixed
// to DIM_MAX and the d loops use a compile-time bound so the per-lane
// registers stay bounded/unrollable (no runtime-indexed 2 KiB o_acc[512]).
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

const Q_WG: u32 = 64u;
const KV_TILE: u32 = 32u;
const DIM_MAX: u32 = DIM_MAX_VAL;
const NEG_BIG: f32 = -3.0e38;

var<workgroup> k_tile: array<f32, KV_TILE * DIM_MAX>;
var<workgroup> v_tile: array<f32, KV_TILE * DIM_MAX>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let b = wid.z;
    let h_q = wid.y;
    let s = wid.x * Q_WG + lid.x;
    let D = params.head_dim;
    let Dv = params.head_dim_v;

    // All lanes reach every workgroupBarrier; rows past seq_q stay idle but
    // must not diverge around the barriers.
    let tile_active = s < params.seq_q && b < params.batch_size && h_q < params.num_heads;

    let gqa_factor = max(1u, params.num_heads / params.num_kv_heads);
    let h_kv = h_q / gqa_factor;
    let q_base = (b * params.num_heads + h_q) * params.seq_q * D;
    let k_base = (b * params.num_kv_heads + h_kv) * params.seq_kv * D;
    let v_base = (b * params.num_kv_heads + h_kv) * params.seq_kv * Dv;
    let o_base = (b * params.num_heads + h_q) * params.seq_q * Dv;
    let q_pos = i32(s + (params.seq_kv - params.seq_q));

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    var q_reg = array<f32, DIM_MAX>();
    var o_acc = array<f32, DIM_MAX>();
    if (tile_active) {
        for (var d: u32 = 0u; d < DIM_MAX; d++) {
            if (d < D) {
                q_reg[d] = fa_q(q_base + s * D + d);
            } else {
                q_reg[d] = 0.0;
            }
            o_acc[d] = 0.0;
        }
    }

    let kv_tiles = (params.seq_kv + KV_TILE - 1u) / KV_TILE;
    for (var tile: u32 = 0u; tile < kv_tiles; tile++) {
        let tile_start = tile * KV_TILE;
        let kv_count = min(KV_TILE, params.seq_kv - tile_start);

        // Cooperative K/V tile load into shared memory. K and V may have
        // different head dims (head_dim vs head_dim_v), so load them
        // separately with their own row stride.
        for (var off: u32 = lid.x; off < kv_count * D; off += Q_WG) {
            let kv_i = off / D;
            let d_i = off - kv_i * D;
            k_tile[kv_i * DIM_MAX + d_i] = fa_k(k_base + (tile_start + kv_i) * D + d_i);
        }
        for (var off: u32 = lid.x; off < kv_count * Dv; off += Q_WG) {
            let kv_i = off / Dv;
            let d_i = off - kv_i * Dv;
            v_tile[kv_i * DIM_MAX + d_i] = fa_v(v_base + (tile_start + kv_i) * Dv + d_i);
        }
        workgroupBarrier();

        if (tile_active) {
            // Phase 1: scores for this tile, per-row block max.
            var scores = array<f32, KV_TILE>();
            var block_max: f32 = NEG_BIG;
            for (var j: u32 = 0u; j < kv_count; j++) {
                let k_pos = i32(tile_start + j);
                var masked = params.causal != 0u && k_pos > q_pos;
                masked = masked
                    || (params.window_size_left != 0u
                        && k_pos < q_pos - i32(params.window_size_left));
                masked = masked
                    || (params.window_size_right != 0u
                        && k_pos > q_pos + i32(params.window_size_right));
                var score: f32 = NEG_BIG;
                if (!masked) {
                    var dot: f32 = 0.0;
                    for (var d: u32 = 0u; d < DIM_MAX; d++) {
                        if (d < D) {
                            dot += q_reg[d] * k_tile[j * DIM_MAX + d];
                        }
                    }
                    score = dot * params.scale;
                    if (params.has_alibi != 0u) {
                        score += alibi_slopes[h_q] * f32(k_pos - q_pos);
                    }
                    if (params.softcap > 0.0) {
                        score = params.softcap * tanh(score / params.softcap);
                    }
                }
                scores[j] = score;
                block_max = max(block_max, score);
            }

            // Online softmax state update: single rescale per tile.
            let m_new = max(m, block_max);
            let correction = exp(m - m_new);
            l *= correction;
            for (var d: u32 = 0u; d < DIM_MAX; d++) {
                o_acc[d] *= correction;
            }
            m = m_new;

            // Phase 2: accumulate against the shared V tile. Fully masked
            // scores are NEG_BIG, so exp(score - m_new) is exactly 0 and the
            // contribution vanishes without a branch.
            for (var j: u32 = 0u; j < kv_count; j++) {
                let w = exp(scores[j] - m_new);
                // Masked scores are NEG_BIG; when every score in the tile is
                // masked m_new also stays at the -1e30 floor, so w would be
                // exp(0) = 1. Guard on the score itself so fully masked rows
                // keep l == 0 and emit zeros instead of averaging V.
                if (scores[j] > NEG_BIG && w > 0.0) {
                    for (var d: u32 = 0u; d < DIM_MAX; d++) {
                        if (d < Dv) {
                            o_acc[d] += w * v_tile[j * DIM_MAX + d];
                        }
                    }
                    l += w;
                }
            }
        }
        workgroupBarrier();
    }

    if (tile_active) {
        for (var d: u32 = 0u; d < DIM_MAX; d++) {
            if (d < Dv) {
                let norm = select(0.0, o_acc[d] / l, l > 0.0);
                fa_store_o(o_base + s * Dv + d, norm);
            }
        }
    }
}
