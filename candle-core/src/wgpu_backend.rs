use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, Mul, ReduceOp, UnaryOpT};
use crate::quantized::GgmlDType;
use crate::{CpuStorage, DType, Error, Layout, Result, Shape, WithDType};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

const WG_SIZE: u32 = 256;
/// wgpu validates dispatch dims <= 65535 even when the adapter reports 65536.
const WGPU_DISPATCH_WG_CAP: u32 = 65535;

const WGPU_MIB: u64 = 1024 * 1024;
const WGPU_GIB: u64 = 1024 * WGPU_MIB;

fn wgpu_env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok())
}

/// Heuristic VRAM estimate from wgpu adapter limits.
///
/// wgpu exposes no direct VRAM size (`AdapterInfo` has no memory field).
/// `max_buffer_size` is a driver capability that tracks the GPU class in
/// practice: Vulkan AMD reports `maxMemoryAllocationSize` (RX 570: 2 GiB ->
/// 8 GiB estimate) while NVIDIA reports a huge cap (RTX 3060: 1 TiB -> 12 GiB
/// cap); WebGPU/D3D12 report smaller values -> 2 GiB floor (conservative
/// small-device budgets). Override with `CANDLE_WGPU_VRAM_HINT_BYTES`.
fn wgpu_vram_hint_bytes(limits: &wgpu::Limits) -> u64 {
    if let Some(v) = wgpu_env_u64("CANDLE_WGPU_VRAM_HINT_BYTES") {
        return v.max(1);
    }
    limits
        .max_buffer_size
        .saturating_mul(4)
        .clamp(2 * WGPU_GIB, 12 * WGPU_GIB)
}

/// Retention budgets scaled to the adapter's VRAM class.
///
/// The old fixed caps (512 MiB in-flight + 512 MiB recycle pool + 512 MiB
/// recycle backlog + 32-entry hot rings = ~1.7 GiB) were sized for a 12 GiB
/// card and are too much idle retention on an 8 GiB card or an iGPU. Defaults
/// for a VRAM hint V (each overridable by env; overrides win):
/// - in-flight retained buffers: `min(512 MiB, V / 20)` — `CANDLE_WGPU_INFLIGHT_MAX_BYTES`
/// - free size-class recycle pool: `min(512 MiB, V / 20)` — `CANDLE_WGPU_POOL_MAX_BYTES`
/// - pending recycle backlog: `min(512 MiB, V / 20)` — `CANDLE_WGPU_BACKLOG_MAX_BYTES`
/// - hot-ring entries per size class: `clamp(32 * V / 12 GiB, 8, 32)` — `CANDLE_WGPU_HOT_RING_MAX`
///
/// Large-GPU defaults (V >= 12 GiB) are unchanged from the fixed values. wasm32
/// keeps the fixed 512 MiB / 512 MiB / 512 MiB / 32 defaults (WebGPU reports no
/// useful `max_buffer_size`).
#[derive(Clone, Copy, Debug)]
struct WgpuMemoryBudgets {
    vram_hint_bytes: u64,
    inflight_max_bytes: u64,
    pool_max_bytes: usize,
    backlog_max_bytes: usize,
    hot_ring_max: usize,
}

impl WgpuMemoryBudgets {
    fn for_limits(limits: &wgpu::Limits) -> Self {
        let vram_hint_bytes = wgpu_vram_hint_bytes(limits);
        #[cfg(target_arch = "wasm32")]
        let (def_inflight, def_pool, def_backlog, def_hot) =
            (512 * WGPU_MIB, 512 * WGPU_MIB, 512 * WGPU_MIB, 32usize);
        #[cfg(not(target_arch = "wasm32"))]
        let (def_inflight, def_pool, def_backlog, def_hot) = (
            (vram_hint_bytes / 20).min(512 * WGPU_MIB),
            (vram_hint_bytes / 20).min(512 * WGPU_MIB),
            (vram_hint_bytes / 20).min(512 * WGPU_MIB),
            (((32 * vram_hint_bytes) / (12 * WGPU_GIB)).clamp(8, 32)) as usize,
        );
        let inflight_max_bytes =
            wgpu_env_u64("CANDLE_WGPU_INFLIGHT_MAX_BYTES").unwrap_or(def_inflight);
        let pool_max_bytes =
            wgpu_env_u64("CANDLE_WGPU_POOL_MAX_BYTES").unwrap_or(def_pool) as usize;
        let backlog_max_bytes =
            wgpu_env_u64("CANDLE_WGPU_BACKLOG_MAX_BYTES").unwrap_or(def_backlog) as usize;
        let hot_ring_max =
            wgpu_env_u64("CANDLE_WGPU_HOT_RING_MAX").unwrap_or(def_hot as u64) as usize;
        Self {
            vram_hint_bytes,
            inflight_max_bytes,
            pool_max_bytes,
            backlog_max_bytes,
            hot_ring_max,
        }
    }

    fn summary(&self) -> String {
        let mib = |bytes: u64| bytes as f64 / WGPU_MIB as f64;
        format!(
            "vram_hint={:.0}MiB inflight_max={:.1}MiB pool_max={:.1}MiB backlog_max={:.1}MiB hot_ring_max={}",
            mib(self.vram_hint_bytes),
            mib(self.inflight_max_bytes),
            mib(self.pool_max_bytes as u64),
            mib(self.backlog_max_bytes as u64),
            self.hot_ring_max,
        )
    }
}

fn wgpu_no_pressure() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CANDLE_WGPU_NO_PRESSURE").is_ok())
}

fn wgpu_pass_folding_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CANDLE_WGPU_PASS_FOLDING").as_deref() != Ok("0"))
}

fn wgpu_bg_cache_max_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_WGPU_BG_CACHE_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(16 * 1024 * 1024)
    })
}

/// Allocation size that forces the active batch to submit.
///
/// The old hardcoded 16 MiB threshold flushed on nearly every TRELLIS.2
/// intermediate (a single 4096x8192 f32 activation is 128 MiB), so the
/// intended 32-dispatch batching never formed and the pipeline degenerated
/// into one submit+poll per op. Keep a flush for truly huge lone buffers, but
/// let the normal intermediates batch; the in-flight budget remains the
/// memory backstop. Override via `CANDLE_WGPU_LARGE_ALLOC_FLUSH_BYTES`
/// (`0` disables the allocation-triggered flush entirely).
fn wgpu_large_alloc_flush_bytes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_WGPU_LARGE_ALLOC_FLUSH_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256 * 1024 * 1024)
    })
}

fn wgpu_dispatch_wg_cap(device: &WgpuDevice) -> u32 {
    device
        .inner
        .limits
        .max_compute_workgroups_per_dimension
        .clamp(1, WGPU_DISPATCH_WG_CAP)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UnaryParams {
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FillParams {
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    fill_val: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawFillParams {
    ne: u32,
    offset_dst: u32,
    stride_dst0: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    dst_ne0: u32,
    dst_ne1: u32,
    dst_ne2: u32,
    value0: u32,
    value1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClampParams {
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    clamp_min: f32,
    clamp_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BinaryParams {
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WhereParams {
    ne: u32,
    offset_cond: u32,
    offset_true: u32,
    offset_false: u32,
    offset_dst: u32,
    stride_cond0: u32,
    stride_cond1: u32,
    stride_cond2: u32,
    stride_cond3: u32,
    stride_true0: u32,
    stride_true1: u32,
    stride_true2: u32,
    stride_true3: u32,
    stride_false0: u32,
    stride_false1: u32,
    stride_false2: u32,
    stride_false3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SumRowsParams {
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
}
const _: () = assert!(size_of::<SumRowsParams>() <= 256);

/// Params for `reduce_rows_strided.wgsl` / `arg_reduce_rows_strided.wgsl`:
/// last-dim reduce where the reduced dim may carry a non-unit stride.
/// Outer dims are stored innermost-first (ne1 = nearest to the reduced dim).
#[repr(C)]
#[derive(Clone, Copy)]
struct StridedReduceParams {
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    row_begin: u32,
    mode: u32,
    _pad0: u32,
}
const _: () = assert!(size_of::<StridedReduceParams>() <= 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgMaxParams {
    offset_src: u32,
    offset_dst: u32,
    ne0: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvTransposeParams {
    ne: u32,         // total output elements (b * c_out * out_h * out_w)
    offset_src: u32, // in elements
    offset_w: u32,   // in elements
    offset_dst: u32, // in elements
    // Input strides (in elements), innermost-first from dims4: [w, h, c, b].
    st_in_b: u32,
    st_in_c: u32,
    st_in_h: u32,
    st_in_w: u32,
    // Kernel strides (in elements), innermost-first: [kw, kh, c_out, c_in].
    st_k_ci: u32,
    st_k_co: u32,
    st_k_h: u32,
    st_k_w: u32,
    out_h: u32,
    out_w: u32,
    c_out: u32,
    c_in: u32,
    i_h: u32,
    i_w: u32,
    k_h: u32,
    k_w: u32,
    stride: u32,
    dilation: u32,
    padding: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PoolParams {
    offset_src: u32, // in elements
    offset_dst: u32, // in elements
    // Strides (in elements): [0]=batch, [1]=channel, [2]=h, [3]=w.
    stride0: u32,
    stride1: u32,
    stride2: u32,
    stride3: u32,
    ne: u32, // total output elements (b*c*out_h*out_w)
    bc: u32,
    c: u32,
    out_h: u32,
    out_w: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgsortParams {
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    src_ne0: u32,
    ne1: u32,
    ne2: u32,
    ne0: u32,
    top_k: u32,
    npr: u32,
    nrows: u32,
}
const _: () = assert!(size_of::<ArgsortParams>() <= 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgsortMergeParams {
    offset_src: u32,
    offset_in: u32,
    offset_out: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_idx3: u32,
    stride_out1: u32,
    stride_out2: u32,
    stride_out3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    top_k: u32,
    len: u32,
    nm: u32,
    nrows: u32,
    _pad0: u32,
}
const _: () = assert!(size_of::<ArgsortMergeParams>() <= 256);

#[derive(Clone, Copy, PartialEq, Eq)]
enum WgpuArgsortDType {
    F32,
    U32,
    I64,
    F64,
    /// i16/i32 keys: widened to i32 words; orderable-key (sign flip) in shader.
    I32,
    /// u8 keys: widened to u32 words (identity orderable).
    U8,
    /// f8e4m3 keys: raw bytes as u32 words, decoded to f32 keys in shader.
    F8E4M3,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CumsumParams {
    offset_src: u32,
    offset_dst: u32,
    ne0: u32,
    _pad0: u32,
}
const _: () = assert!(size_of::<CumsumParams>() <= 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct SoftmaxParams {
    offset_src0: u32,
    offset_src1: u32,
    offset_sinks: u32,
    offset_dst: u32,
    stride_src01: u32,
    stride_src02: u32,
    stride_src03: u32,
    stride_src11: u32,
    stride_src12: u32,
    stride_src13: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne12: u32,
    ne13: u32,
    scale: f32,
    max_bias: f32,
    n_head_log2: f32,
    m0: f32,
    m1: f32,
    row_base: u32,
    /// WebGPU uniform bindings require size multiple of 16.
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WgpuRopeParams {
    offset_src0: u32,
    offset_src1: u32,
    offset_src2: u32,
    offset_dst: u32,
    stride_src01: u32,
    stride_src02: u32,
    stride_src03: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    n_threads: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    n_dims: u32,
    mode: u32,
    theta_scale: f32,
    attn_factor: f32,
    freq_scale: f32,
    ext_factor: f32,
    corr_dim0: f32,
    corr_dim1: f32,
    sections0: u32,
    sections1: u32,
    sections2: u32,
    sections3: u32,
}

#[repr(C)]
struct WgpuRopeCsParams {
    offset_src: u32,
    offset_dst: u32,
    offset_cos: u32,
    offset_sin: u32,
    n_threads: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    cs_batched: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormMulParams {
    offset_rn_src: u32,
    offset_mul_src: u32,
    offset_dst: u32,
    stride_rn_src1: u32,
    stride_rn_src2: u32,
    stride_rn_src3: u32,
    stride_mul_src1: u32,
    stride_mul_src2: u32,
    stride_mul_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    mul_src_ne0: u32,
    mul_src_ne1: u32,
    mul_src_ne2: u32,
    mul_src_ne3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GetRowsParams {
    offset_src: u32,
    offset_idx: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx0: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne0: u32,
    n_rows: u32,
    ne2: u32,
    ne3: u32,
    idx1: u32,
    idx2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleParams {
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    scale: f32,
    bias: f32,
}

// Native-dtype upsample gather: one partition per axis (nearest index tables /
// bilinear (idx0, idx1, weight) tables are precomputed on the host in f64 so
// selection is bit-exact against the CPU reference).
#[derive(Clone, Copy)]
enum UpsampleMode {
    Nearest1D,
    Nearest2D,
    Bilinear2D,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UpsampleParams {
    ne: u32, // total output elements
    bc: u32, // rows (b*c); unused by NEAREST1D's flat row indexing
    src_h: u32,
    src_w: u32,
    out_h: u32,
    out_w: u32,
    offset_src: u32, // in elements (always 0 after materialization)
    offset_dst: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RandParams {
    seed_lo: u32,
    seed_hi: u32,
    min_val: f32,
    max_val: f32,
    ne: u32,
}
const _: () = assert!(size_of::<RandParams>() <= 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct RandNormalParams {
    seed_lo: u32,
    seed_hi: u32,
    mean: f32,
    std: f32,
    ne: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyParams {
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
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmulatedStridedCopyParams {
    ne: u32,
    ne_total: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    elem_base: u32,
    src_ne0: u32,
    src_ne1: u32,
    src_ne2: u32,
}
const _: () = assert!(size_of::<EmulatedStridedCopyParams>() <= 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct F64CastParams {
    ne: u32,
    wg_base: u32,
    chunk_wi: u32,
    offset_src: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MulMatParams {
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    m: u32,
    n: u32,
    k: u32,
    stride_01: u32,
    stride_11: u32,
    stride_02: u32,
    stride_12: u32,
    stride_03: u32,
    stride_13: u32,
    bs02: u32,
    bs03: u32,
    broadcast2: u32,
    broadcast3: u32,
    /// Inner K stride for src0 (1 = contiguous K). Used by reg-tile GEMM.
    stride_0k: u32,
    /// Inner K stride for src1 (1 = contiguous K). Used by reg-tile GEMM.
    stride_1k: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Batched m == 1 GEMV (attention score/ctx shapes): C[b,i] = sum_k A[b,k]*B[b,i,k].
/// Layout is contiguous (batch,k) A, contiguous (batch,n,k) B, contiguous (batch,n) D.
/// Mirrors the Vulkan `BatchedGemvParams` (9 u32), padded to 16 u32 (64 B, 16-aligned).
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchedGemvParams {
    k_dim: u32,
    n_dim: u32,
    batch: u32,
    offset_a: u32,
    offset_b: u32,
    offset_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
    _pad6: u32,
}

/// Uniform params for the compacted index-select map shader (index_select_map.wgsl).
/// Field order must match the WGSL `MapParams` struct exactly.
#[repr(C)]
#[derive(Clone, Copy)]
struct IndexSelectMapParams {
    right_size: u32,
    count: u32,
    row_start: u32,
    row_end: u32,
    offset_ids: u32,
    offset_src: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Uniform params for the dense m == 1 GEMV kernel (gemv.wgsl). Field order must
/// match the WGSL `GemvParams` struct exactly.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    k: u32,
    n: u32,
    offset_x: u32,
    offset_w: u32,
    stride_k: u32,
    stride_n: u32,
    offset_d: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
}

/// Uniform params for the dense m == 1 K-major GEMV kernel (gemv_kmajor.wgsl).
/// Field order must match the WGSL `GemvKmajParams` struct exactly.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvKmajParams {
    k: u32,
    n: u32,
    offset_x: u32,
    offset_w: u32,
    stride_n: u32,
    offset_d: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv2dParams {
    offset_w: u32,
    offset_i: u32,
    offset_o: u32,
    sw0: u32,
    sw1: u32,
    sw2: u32,
    sw3: u32,
    si0: u32,
    si1: u32,
    si2: u32,
    si3: u32,
    so0: u32,
    so1: u32,
    so2: u32,
    so3: u32,
    kw: u32,
    kh: u32,
    ic: u32,
    iw: u32,
    ih: u32,
    ow: u32,
    oh: u32,
    oc_out: u32,
    n_out: u32,
    s0: u32,
    s1: u32,
    p0: u32,
    p1: u32,
    d0: u32,
    d1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Im2ColParams {
    offset_i: u32,
    offset_o: u32,
    si0: u32,
    si1: u32,
    si2: u32,
    si3: u32,
    so0: u32,
    so1: u32,
    so2: u32,
    so3: u32,
    kw: u32,
    kh: u32,
    ic: u32,
    iw: u32,
    ih: u32,
    n: u32,
    ow: u32,
    oh: u32,
    s0: u32,
    s1: u32,
    p0: u32,
    p1: u32,
    d0: u32,
    d1: u32,
}
const _: () = assert!(size_of::<Im2ColParams>() <= 256);

#[derive(thiserror::Error, Debug)]
pub enum WgpuError {
    #[error("{0}")]
    Message(String),
}

impl From<String> for WgpuError {
    fn from(e: String) -> Self {
        Self::Message(e)
    }
}

#[derive(Debug, Clone)]
pub struct WgpuDevice {
    inner: Arc<WgpuInner>,
}

// wgpu-core's recursive type graph (OnceLock<Weak<..>>, Vec<Weak<..>>) makes the
// Send/Sync auto-trait solver recurse and overflow (E0275), even though every
// field is genuinely `Send + Sync` (wgpu::Device/Queue/Buffer are Send+Sync by
// design). Short-circuit the solver with explicit impls.
//
// SAFETY: `WgpuDevice` is `Arc<WgpuInner>`. All mutable host state in
// `WgpuInner` is behind `Mutex`/`RwLock`/atomics (`pipeline_cache`,
// `buffer_registry`, buffer pools, `pending_submissions`, `active_batch`,
// uniform/readback rings, bind-group caches, profile/error counters,
// `seed_value`), and the remaining fields are immutable after construction
// (`ordinal`, adapter strings, `device`, `queue`, `features`, `limits`,
// `mem_budgets`, `coop_matmul_enabled`). `wgpu::Device`, `wgpu::Queue` and
// `wgpu::Buffer` are `Send + Sync`; wgpu serializes submission/recording
// internally. No `Cell`/`RefCell`/raw pointers are stored in `WgpuInner`.
// Concurrent calls from multiple threads are therefore sound; ordering of
// unrelated dispatches may interleave (same as any multi-threaded wgpu user).
unsafe impl Send for WgpuDevice {}
unsafe impl Sync for WgpuDevice {}

#[derive(Debug)]
struct WgpuInner {
    ordinal: usize,
    adapter_name: String,
    adapter_backend: String,
    adapter_driver: String,
    adapter_driver_info: String,
    adapter_pci_bus_id: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    features: wgpu::Features,
    limits: wgpu::Limits,
    /// Cached `CANDLE_WGPU_COOP_MATMUL` (default false — f16 MMA breaks the
    /// DType::F32 accuracy contract; opt in explicitly).
    coop_matmul_enabled: bool,
    /// VRAM-scaled retention budgets (computed once from adapter limits).
    mem_budgets: WgpuMemoryBudgets,
    gpu_profile: std::sync::Mutex<Option<std::sync::Arc<WgpuGpuProfile>>>,
    /// Last uncaptured / device-lost error message (worker-safe; no panic).
    runtime_error: Arc<Mutex<Option<String>>>,
    /// Set by `set_device_lost_callback` when the GPU device is lost.
    device_lost: Arc<AtomicBool>,
    seed_value: RwLock<u64>,
    pipeline_cache: Mutex<HashMap<WgpuPipelineCacheKey, Arc<WgpuCachedPipeline>>>,
    buffer_registry: Mutex<HashMap<usize, (Weak<wgpu::Buffer>, u64)>>,
    /// Prune cadence for `buffer_registry` (every 256 inserts past 4096).
    buffer_registry_prune_tick: std::sync::atomic::AtomicU64,
    /// Monotonic per-buffer object id. Survives pool reuse (same live Arc keeps
    /// its id) but changes when an Arc dies and a DIFFERENT wgpu buffer is
    /// allocated at the same address — so address-reuse can never alias a stale
    /// bind-group cache entry to a new object.
    buffer_oid_next: std::sync::atomic::AtomicU64,
    /// Free storage buffers by size (wgpu_copy_size key). Only populated after
    /// GPU drain (`synchronize` / pending cleanup) so recycled buffers are never
    /// still referenced by in-flight dispatches.
    storage_buffer_pool: Mutex<HashMap<u64, Vec<Arc<wgpu::Buffer>>>>,
    /// Cached total bytes of `storage_buffer_pool` (avoid per-flush O(pool) sum).
    storage_buffer_pool_bytes: std::sync::atomic::AtomicU64,
    /// Dropped storage buffers waiting for GPU drain before pool reuse.
    /// Immediate pool push was unsafe with elementwise `skip_retain` batches.
    storage_pool_pending: Mutex<Vec<Arc<wgpu::Buffer>>>,
    /// Cached total bytes of `storage_pool_pending` (avoid O(n) sum per drop).
    storage_pool_pending_bytes: std::sync::atomic::AtomicU64,
    pending_submissions: Mutex<Vec<WgpuPendingSubmission>>,
    /// Cached sum of `WgpuPendingSubmission::retained_bytes`.
    pending_submissions_bytes: std::sync::atomic::AtomicU64,
    active_batch: Mutex<Option<WgpuActiveBatch>>,
    /// Ring of reusable uniform buffers (avoids per-dispatch create_buffer).
    /// Used by non-dynamic uniform bindings (`as_entire_binding`).
    uniform_ring: Mutex<(Vec<wgpu::Buffer>, usize)>,
    /// Content-addressed uniform params cache. Decode calls `mul_mat_vec` etc.
    /// with byte-identical param structs every token; writing the same bytes
    /// through the ring each time wastes a `queue.write_buffer` + ring lock.
    /// Hash-bucketed (O(1) lookup); bytes retained for collision check.
    uniform_params_cache: Mutex<WgpuUniformParamsCache>,
    /// Single large uniform buffer for dynamic-offset slots (elementwise host path).
    /// Slot size is `uniform_dyn_slot` (aligned to min_uniform_buffer_offset_alignment).
    /// Cursor is atomic so reserve_uniform_slot avoids a Mutex on the hot path.
    uniform_dyn: Mutex<Option<wgpu::Buffer>>,
    uniform_dyn_cursor: AtomicUsize,
    uniform_dyn_slot: u64,
    /// Permanent size-class rings for latency-sensitive elementwise outputs.
    /// Buffers are never destroyed; cursor resets on synchronize when safe so
    /// bind-group cache hits across microbench samples.
    hot_rings: Mutex<WgpuHotRings>,
    /// Small ring of reusable MAP_READ staging buffers for readback.
    readback_staging: Mutex<Vec<wgpu::Buffer>>,
    /// Reusable dedup set for retain_from_bindings (hot dispatch path).
    retain_seen: Mutex<HashSet<usize>>,
    /// Bind groups for elementwise dyn-uniform path (src+dst+params permanent).
    elem_bg_cache: Mutex<HashMap<WgpuElemBgKey, (wgpu::BindGroup, u64)>>,
    /// Monotonic clock for LRU ticks in elem_bg_cache.
    elem_bg_tick: std::sync::atomic::AtomicU64,
    elem_bg_hits: std::sync::atomic::AtomicU64,
    elem_bg_misses: std::sync::atomic::AtomicU64,
}

/// Drop impl: destroy the underlying `wgpu::Device` when the last
/// `Arc<WgpuInner>` (the whole wgpu backend device) is dropped. `WgpuInner` is
/// only ever held behind an `Arc`, so `Drop` runs exactly once, at true device
/// teardown — never while a `WgpuStorage`/`WgpuDevice` handle is still alive
/// (every one of those holds a clone of the `Arc`, keeping the count > 0).
/// On WebGPU `device.destroy()` is the documented way to tell the browser to
/// release the `GPUDevice`, its storage-buffer pool (up to `MAX_BYTES`) and its
/// gpu-allocator blocks *immediately*, instead of leaking them until JS GC.
/// Without this a browser device-switch / re-load leaks the prior device's
/// buffers and the per-load VRAM climbs (D7). `wgpu::Device::destroy(&self)`
/// takes a shared ref and is legal on an already-lost device.
impl Drop for WgpuInner {
    fn drop(&mut self) {
        self.device.destroy();
    }
}

/// Permanent buffer ring for one size class (e.g. 4MiB for 1024² f32).
#[derive(Debug)]
struct WgpuHotRing {
    buffers: Vec<Arc<wgpu::Buffer>>,
    /// Ready to hand out (GPU-idle, may still be pinned by bind-group cache).
    free: Vec<Arc<wgpu::Buffer>>,
    /// Dropped since last synchronize; moved to `free` after GPU drain.
    pending_free: Vec<Arc<wgpu::Buffer>>,
}

/// Hot-ring state with an O(1) buffer-key -> size-class index so
/// `recycle_storage_buffer` / `release_hot_ring_buffer` (called on every
/// `WgpuStorage::drop`) do not scan every ring.
#[derive(Debug, Default)]
struct WgpuHotRings {
    rings: HashMap<u64, WgpuHotRing>,
    by_buffer: HashMap<usize, u64>,
}

/// Bounded content-addressed uniform params cache. Buckets by 64-bit content
/// hash; each bucket stores the exact bytes for collision checking. Replaces
/// the old linear reverse scan over up to 1024 entries.
#[derive(Debug, Default)]
struct WgpuUniformParamsCache {
    buckets: HashMap<u64, Vec<(Vec<u8>, wgpu::Buffer)>>,
    entries: usize,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct WgpuElemBgKey {
    shader_hash: u64,
    shader_len: usize,
    /// All storage buffer object ids (excludes trailing uniform).
    storage_ptrs: Vec<usize>,
    /// Logical binding range size (bytes) of each storage buffer, aligned with
    /// `storage_ptrs`. A buffer reused for a DIFFERENT logical size (best-fit
    /// pool reuse) must produce a FRESH bind group, since the cached bind group
    /// carries the binding range of its first use. Keying by the binding size
    /// makes the cache correct across cross-size reuse.
    storage_sizes: Vec<u64>,
    /// Static binding offset (bytes) of each storage buffer, aligned with
    /// `storage_ptrs`. Offset views bind an aligned sub-range of the same
    /// backing buffer; without the offset in the key, a cached bind group for
    /// one view offset is reused for another view of the same buffer/size and
    /// reads the wrong elements.
    storage_offsets: Vec<u64>,
}

/// GPU-timestamp profiler (CANDLE_WGPU_GPU_PROFILE=1): every batched
/// dispatch runs in its own compute pass, so a per-pass begin/end timestamp
/// pair gives exact per-kernel GPU time. Resolved asynchronously after each
/// submission completes and aggregated by kernel label.
const WGPU_GPU_PROFILE_QUERY_COUNT: u32 = 4096;
/// Drain the pool once this many queries are handed out.
const WGPU_GPU_PROFILE_DRAIN_AT: u32 = 2048;
const WGPU_GPU_PROFILE_READ_SLOTS: usize = 32;

struct WgpuGpuProfile {
    // (uses fully-qualified atomics)
    query_set: wgpu::QuerySet,
    resolve: Vec<Arc<wgpu::Buffer>>,
    readback: Vec<Arc<wgpu::Buffer>>,
    cursor: std::sync::atomic::AtomicU32,
    read_slot: std::sync::atomic::AtomicU32,
    timestamp_period_ns: f64,
    agg: std::sync::Mutex<HashMap<&'static str, (u64, u64)>>,
    /// Pass ranges handed out since the last drain.
    pending: std::sync::Mutex<Vec<(u32, u32, &'static str)>>,
}

impl std::fmt::Debug for WgpuGpuProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WgpuGpuProfile")
    }
}

impl WgpuGpuProfile {
    fn next_indices(&self) -> Option<(u32, u32)> {
        let q0 = self
            .cursor
            .fetch_add(2, std::sync::atomic::Ordering::AcqRel);
        if q0 + 1 >= WGPU_GPU_PROFILE_QUERY_COUNT {
            return None; // pool exhausted; remaining passes run unprofiled
        }
        Some((q0, q0 + 1))
    }

    fn drain(&self, device: &wgpu::Device, queue: &wgpu::Queue, cursor: u32) {
        let ranges = match self.pending.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(e) => std::mem::take(&mut *e.into_inner()),
        };
        // `cursor` is the exclusive high-water of issued query indices. Keep
        // any ranges that have not been written yet (should be empty in the
        // current allocator, but the cutoff is what makes drain correct).
        let (mut ranges, leftover): (Vec<_>, Vec<_>) = ranges
            .into_iter()
            .partition(|(q0, q1, _)| *q0 < cursor && *q1 < cursor);
        if !leftover.is_empty() {
            match self.pending.lock() {
                Ok(mut pending) => pending.extend(leftover),
                Err(poisoned) => poisoned.into_inner().extend(leftover),
            }
        }
        if ranges.is_empty() {
            return;
        }
        ranges.sort_by_key(|(q0, _, _)| *q0);
        let first = ranges.first().unwrap().0;
        let last = ranges.last().unwrap().1;
        let count = last - first + 1;
        self.cursor.store(0, std::sync::atomic::Ordering::Release);
        let slot = (self
            .read_slot
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            % WGPU_GPU_PROFILE_READ_SLOTS as u32) as usize;
        let resolve = self.resolve[slot].clone();
        let readback = self.readback[slot].clone();
        let labels: Vec<(u32, u32, &'static str)> = ranges.to_vec();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("candle-wgpu-gpu-profile-readout"),
        });
        encoder.resolve_query_set(&self.query_set, first..(first + count), &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, count as u64 * 8);
        queue.submit([encoder.finish()]);
        let period = self.timestamp_period_ns;
        let byte_len = count as u64 * 8;
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        readback
            .slice(0..byte_len)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = result;
                let _ = tx.send(());
            });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv_timeout(std::time::Duration::from_secs(10));
        {
            let data = readback.get_mapped_range(0..byte_len);
            let mut agg = match self.agg.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            for (q0, _q1, label) in &labels {
                let i0 = (*q0 - first) as usize;
                let begin =
                    u64::from_le_bytes(data[i0 * 8..i0 * 8 + 8].try_into().unwrap_or([0; 8]));
                let end = u64::from_le_bytes(
                    data[(i0 + 1) * 8..(i0 + 1) * 8 + 8]
                        .try_into()
                        .unwrap_or([0; 8]),
                );
                let ticks = end.saturating_sub(begin);
                let entry = agg.entry(label).or_insert((0u64, 0u64));
                entry.0 += 1;
                entry.1 += (ticks as f64 * period) as u64;
            }
        }
        readback.unmap();
        // Mirror into the thread-local report table (same thread: all wgpu
        // calls run on the dispatching thread).
        WGPU_GPU_PROFILE_AGG.with(|tl| {
            let mut tl = match tl.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            let mut agg = match self.agg.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            for (name, (count, nanos)) in agg.iter_mut() {
                let e = tl.entry(*name).or_insert((0u64, 0u64));
                e.0 += *count;
                e.1 += *nanos;
                *count = 0;
                *nanos = 0;
            }
        });
    }
}

/// Aggregated GPU kernel report (label, dispatch count, total ms), hottest
/// first. None unless CANDLE_WGPU_GPU_PROFILE=1 and the adapter supports
/// timestamp queries.
pub fn wgpu_gpu_profile_report() -> Option<Vec<(&'static str, u64, f64)>> {
    WGPU_GPU_PROFILE_ENABLED
        .load(std::sync::atomic::Ordering::Relaxed)
        .then_some(())?;
    WGPU_GPU_PROFILE_AGG.with(|agg| {
        let agg = agg.lock().ok()?;
        let mut rows: Vec<(&'static str, u64, f64)> = agg
            .iter()
            .map(|(name, (count, nanos))| (*name, *count, *nanos as f64 / 1e6))
            .collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        Some(rows)
    })
}

static WGPU_GPU_PROFILE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
thread_local! {
    static WGPU_GPU_PROFILE_AGG: std::sync::Mutex<HashMap<&'static str, (u64, u64)>> =
        std::sync::Mutex::new(HashMap::new());
}

/// Optional lightweight host-side counters (`wgpu_cpu_profile_*`) used by
/// scratch probes to prove a path's allocation/copy/dispatch counts (e.g. no
/// full-size F32 materialization for native F16/BF16 ops). Off by default: a
/// single relaxed load guards each increment.
static WGPU_CPU_PROFILE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static WGPU_CPU_PROFILE_ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WGPU_CPU_PROFILE_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static WGPU_CPU_PROFILE_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn wgpu_cpu_profile_bump(counter: &std::sync::atomic::AtomicU64) {
    if WGPU_CPU_PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Turn on the host-side allocation/dispatch/copy counters.
pub fn wgpu_cpu_profile_enable() {
    WGPU_CPU_PROFILE_ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Reset the host-side counters to zero.
pub fn wgpu_cpu_profile_reset() {
    WGPU_CPU_PROFILE_ALLOCS.store(0, std::sync::atomic::Ordering::Relaxed);
    WGPU_CPU_PROFILE_DISPATCHES.store(0, std::sync::atomic::Ordering::Relaxed);
    WGPU_CPU_PROFILE_COPIES.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Host-side counters since the last reset: (alloc_uninit, dispatch, copy).
///
/// Best-effort snapshot: the three counters are independent relaxed atomics,
/// so concurrent dispatches on another thread can make the triple slightly
/// inconsistent (each individual value is still monotonic). Profiling is off
/// by default (`WGPU_CPU_PROFILE_ENABLED`), so the hot path pays only one
/// relaxed load per event; diagnostics-only, not a synchronization point.
pub fn wgpu_cpu_profile_report() -> [(&'static str, u64); 3] {
    [
        (
            "alloc_uninit",
            WGPU_CPU_PROFILE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
        ),
        (
            "dispatch",
            WGPU_CPU_PROFILE_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed),
        ),
        (
            "copy",
            WGPU_CPU_PROFILE_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        ),
    ]
}

struct WgpuPendingDispatch {
    pipeline: Arc<WgpuCachedPipeline>,
    label: &'static str,
    /// wgpu_buffer_key of every STORAGE buffer bound by this dispatch —
    /// the dependency set for pass folding (uniform params excluded: they
    /// are written before submission, never by dispatches).
    buffer_keys: smallvec::SmallVec<[usize; 8]>,
    bind_group: wgpu::BindGroup,
    workgroups: (u32, u32, u32),
    /// Pre-resolved dynamic offsets (storage + uniform). Empty when using
    /// immediates (`use_immediates`).
    dynamic_offsets: smallvec::SmallVec<[u32; 4]>,
    /// Stack-friendly deferred uniform/immediate payload (≤ 256). len=0 = none.
    deferred_uniform: [u8; 256],
    deferred_uniform_len: u16,
    /// When true, write payload via `set_immediates` instead of dyn uniform.
    use_immediates: bool,
}

struct WgpuActiveBatch {
    /// (begin_ts_index, end_ts_index, kernel label) per encoded pass —
    /// filled only when the GPU-timestamp profiler is active, then merged
    /// into the profiler pending list on flush.
    profile_ranges: Vec<(u32, u32, &'static str)>,
    encoder: wgpu::CommandEncoder,
    retained_buffers: Vec<Arc<wgpu::Buffer>>,
    /// Compute dispatches held until encode_pending_dispatches (one pass).
    pending_dispatches: Vec<WgpuPendingDispatch>,
    dispatch_count: u32,
    /// `copy_buffer_to_buffer` ops recorded directly onto `encoder`. Tracked so
    /// `flush_active_batch` knows a batch holding only copies is non-empty.
    copy_count: u32,
}

impl std::fmt::Debug for WgpuActiveBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuActiveBatch")
            .field("retained_buffers", &self.retained_buffers.len())
            .field("pending_dispatches", &self.pending_dispatches.len())
            .field("dispatch_count", &self.dispatch_count)
            .field("copy_count", &self.copy_count)
            .finish_non_exhaustive()
    }
}

struct WgpuPendingSubmission {
    retained_buffers: Vec<Arc<wgpu::Buffer>>,
    /// Total device bytes of `retained_buffers`, used to bound in-flight VRAM
    /// by bytes (the 32-submission cap alone permits 10+ GiB of chunky
    /// attention-score buffers to pile up and exhaust the card).
    retained_bytes: u64,
    completed: Arc<AtomicBool>,
}

impl std::fmt::Debug for WgpuPendingSubmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuPendingSubmission")
            .field("retained_buffers", &self.retained_buffers.len())
            .field("completed", &self.completed.load(Ordering::Relaxed))
            .finish()
    }
}

fn wgpu_buffer_key(buffer: &wgpu::Buffer) -> usize {
    std::ptr::from_ref(buffer) as usize
}

/// Bytes this submission keeps alive that no other owner holds.
///
/// A dispatch retains every binding, including long-lived weights and
/// intermediates that a live `WgpuStorage` still owns. Summing all retained
/// sizes therefore overstates the in-flight footprint by an order of magnitude
/// and makes the byte budget drain the whole queue on nearly every batch. Count
/// a buffer only when this submission holds the last reference
/// (`Arc::strong_count == 1`), i.e. when retiring this submission can actually
/// release the memory.
///
/// `retained` is deduplicated by `retain_buffers_into`, so no occurrence map /
/// set allocation is needed per flush (duplicates, if any, have count > 1 and
/// are conservatively skipped).
fn wgpu_reclaimable_retained_bytes(retained: &[Arc<wgpu::Buffer>]) -> u64 {
    retained
        .iter()
        .filter(|buffer| Arc::strong_count(buffer) == 1)
        .map(|buffer| buffer.size())
        .sum()
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
enum WgpuBindingKindKey {
    Storage {
        read_only: bool,
    },
    Uniform,
    /// Uniform with `has_dynamic_offset` (offset applied at set_bind_group).
    UniformDynamic,
}

/// Pipeline cache key — hash the WGSL source instead of cloning it on every
/// dispatch (coopmat shaders are multi-KB; string clone dominated host path).
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct WgpuPipelineCacheKey {
    shader_hash: u64,
    shader_len: usize,
    entries: Vec<(u32, WgpuBindingKindKey)>,
    immediate_size: u32,
}

fn wgpu_shader_cache_key(shader: &str) -> (u64, usize) {
    // Hash the FULL shader content (see candle_wgpu_kernels::shader_cache_key).
    // Hot-path callers pass a ShaderRef carrying a precomputed key so the WGSL
    // text is hashed once at source creation, never per dispatch.
    candle_wgpu_kernels::shader_cache_key(shader)
}

/// A WGSL source plus its full-content cache key. Constructed from an interned
/// `ShaderSource` (precomputed key) or converted from `&str` (cold-path
/// fallback that hashes on demand).
#[derive(Clone, Copy)]
struct ShaderRef<'a> {
    source: &'a str,
    hash: u64,
    len: usize,
}

impl<'a> ShaderRef<'a> {
    fn from_str(source: &'a str) -> Self {
        let (hash, len) = wgpu_shader_cache_key(source);
        Self { source, hash, len }
    }
}

impl<'a> From<&'a str> for ShaderRef<'a> {
    fn from(source: &'a str) -> Self {
        Self::from_str(source)
    }
}

impl<'a, 'b: 'a> From<&'a &'b str> for ShaderRef<'a> {
    fn from(source: &'a &'b str) -> Self {
        Self::from_str(source)
    }
}

impl<'a> From<&'a String> for ShaderRef<'a> {
    fn from(source: &'a String) -> Self {
        Self::from_str(source.as_str())
    }
}

impl<'a> From<&'a Arc<str>> for ShaderRef<'a> {
    fn from(source: &'a Arc<str>) -> Self {
        Self::from_str(source)
    }
}

impl<'a> From<&'a candle_wgpu_kernels::ShaderSource> for ShaderRef<'a> {
    fn from(source: &'a candle_wgpu_kernels::ShaderSource) -> Self {
        let (hash, len) = source.cache_key();
        Self {
            source: source.as_str(),
            hash,
            len,
        }
    }
}

impl<'a> From<&'a Arc<candle_wgpu_kernels::ShaderSource>> for ShaderRef<'a> {
    fn from(source: &'a Arc<candle_wgpu_kernels::ShaderSource>) -> Self {
        let (hash, len) = source.cache_key();
        Self {
            source: source.as_str(),
            hash,
            len,
        }
    }
}

#[derive(Debug)]
struct WgpuCachedPipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Kernel name for the GPU-timestamp profiler.
    label: &'static str,
}

#[derive(Debug, Clone)]
pub struct WgpuStorage {
    buffer: Arc<wgpu::Buffer>,
    device: WgpuDevice,
    count: usize,
    dtype: DType,
    /// Shared by every handle over the same logical allocation (owning clones
    /// and zero-copy views). Only the handle that drops last returns a
    /// hot-ring buffer to its ring; a cloned owner therefore cannot release
    /// twice, and a zero-copy handle that outlives its owner still releases
    /// when it is dropped last.
    lifecycle: Arc<()>,
}

// Fields are genuinely Send+Sync (Arc<wgpu::Buffer> + WgpuDevice). See the note
// on `unsafe impl Send/Sync for WgpuDevice` for the wgpu-core recursion reason.
//
// SAFETY: `WgpuStorage` holds only an `Arc<wgpu::Buffer>` (`Send + Sync`),
// a `WgpuDevice` (`Send + Sync` as documented above), `count`, `dtype`, and
// an `Arc<()>` lifecycle marker. All mutation of shared buffers goes through
// `WgpuDevice`'s mutex-protected dispatch/pool machinery; the only `&mut self`
// methods on storage replace `self` fields or write through wgpu's thread-safe
// queue. No interior unsynchronized mutable state is stored here.
unsafe impl Send for WgpuStorage {}
unsafe impl Sync for WgpuStorage {}

impl Drop for WgpuStorage {
    fn drop(&mut self) {
        // Hot-ring: schedule for reuse after next synchronize (GPU may still
        // hold the buffer via retained batch / bind-group cache). Only the
        // last storage handle over this allocation releases; non-ring buffers
        // are a no-op inside release_hot_ring_buffer.
        if Arc::strong_count(&self.lifecycle) == 1 {
            self.device.release_hot_ring_buffer(&self.buffer);
        }
        // Recycle only when this is the last owner (not retained by a batch).
        if Arc::strong_count(&self.buffer) == 1 {
            self.device.recycle_storage_buffer(&self.buffer);
        }
    }
}

impl WgpuDevice {
    /// gpu-allocator report for the device (allocated vs reserved block bytes).
    pub fn allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        self.inner.device.generate_allocator_report()
    }

    /// Human-readable VRAM-scaled retention budgets plus current retained
    /// pool/backlog/in-flight byte counters (diagnostics/probes).
    pub fn memory_budget_summary(&self) -> String {
        let mib = |bytes: u64| bytes as f64 / WGPU_MIB as f64;
        format!(
            "{} | retained: pool={:.1}MiB backlog={:.1}MiB inflight={:.1}MiB",
            self.inner.mem_budgets.summary(),
            mib(self.inner.storage_buffer_pool_bytes.load(Ordering::Relaxed)),
            mib(self
                .inner
                .storage_pool_pending_bytes
                .load(Ordering::Relaxed)),
            mib(self.inner.pending_submissions_bytes.load(Ordering::Relaxed)),
        )
    }

    pub fn adapter_name(&self) -> &str {
        &self.inner.adapter_name
    }

    pub fn adapter_backend(&self) -> &str {
        &self.inner.adapter_backend
    }

    pub fn adapter_driver(&self) -> &str {
        &self.inner.adapter_driver
    }

    pub fn adapter_driver_info(&self) -> &str {
        &self.inner.adapter_driver_info
    }

    pub fn adapter_pci_bus_id(&self) -> &str {
        &self.inner.adapter_pci_bus_id
    }

    pub fn shader_f64_enabled(&self) -> bool {
        wgpu_shader_f64_enabled(self)
    }

    /// Take the last uncaptured / device-lost error, if any.
    ///
    /// Full async `pop_error_scope` around every dispatch is a follow-up; at
    /// minimum uncaptured + lost must not panic the WASM worker.
    pub fn take_runtime_error(&self) -> Option<String> {
        self.inner
            .runtime_error
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }

    /// Peek (without draining) the pending runtime error message, if any.
    ///
    /// Used by `flush_active_batch`: the error must stay visible for the next
    /// propagating path (readback / synchronize) even when the immediate caller
    /// of the flush discards its `Result` (the large-alloc and zeroed-buffer
    /// paths return buffers, not `Result`s, so they `let _` the flush error —
    /// draining there would silently swallow the failure again, which is
    /// exactly the L6.0 §2 corruption mechanism this check exists to break).
    pub fn pending_runtime_error_msg(&self) -> Option<String> {
        self.inner
            .runtime_error
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|msg| msg.clone()))
    }

    /// Drain a wgpu uncaptured / device-lost error (if any) that
    /// `on_uncaptured_error` captured into `runtime_error`, returning its
    /// message. Runs one non-blocking poll first so the handler has delivered
    /// the error (wgpu reports validation failures asynchronously). A burned
    /// submission index almost always has such an error behind it; surfacing
    /// it here is what makes the real root cause visible instead of a bare
    /// `WrongSubmissionIndex` failure.
    fn surface_runtime_error(&self) -> Option<String> {
        let _ = self.inner.device.poll(wgpu::PollType::Poll);
        self.take_runtime_error().inspect(|msg| {
            // Also log at error level: eprintln alone is easy to lose in CLI
            // output, and a drained validation error here means earlier commands
            // were DROPPED — the caller must never treat subsequent data as valid.
            tracing::error!("[candle-wgpu] validation error: {msg}");
            eprintln!("[candle-wgpu] validation error: {msg}");
        })
    }

    /// Whether the underlying `wgpu::Device` has reported a device-lost event.
    pub fn is_lost(&self) -> bool {
        self.inner.device_lost.load(Ordering::SeqCst)
    }

    /// Async device creation. On `wasm32` this is the only supported path
    /// (`BROWSER_WEBGPU`, no `pollster::block_on`). On native this wraps sync
    /// [`BackendDevice::new`](crate::backend::BackendDevice::new).
    pub async fn new_async(ordinal: usize) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        {
            wgpu_new_async_wasm(ordinal).await
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Native: reuse the pollster-based create path.
            <Self as BackendDevice>::new(ordinal)
        }
    }

    fn advance_rand_seed(&self, count: usize) -> Result<u64> {
        let mut guard = self
            .inner
            .seed_value
            .write()
            .map_err(|_| Error::msg("wgpu seed lock poisoned"))?;
        let seed_at_call = *guard;
        *guard = seed_at_call.wrapping_add(count as u64);
        Ok(seed_at_call)
    }

    fn run_rand_kernel(
        &self,
        shape: &Shape,
        kernel_dtype: DType,
        shader: candle_wgpu_kernels::ShaderSource,
        params_bytes: &[u8],
        label: &'static str,
    ) -> Result<WgpuStorage> {
        let count = shape.elem_count();
        let storage = unsafe { self.alloc_uninit(shape, kernel_dtype)? };
        let param_buffer = self.write_uniform_params(params_bytes)?;
        let entries = [storage_entry(0, false), uniform_entry(1)];
        let bindings = [
            buffer_binding(0, &storage.buffer),
            buffer_binding(1, &param_buffer),
        ];
        let count_u32: u32 = count.try_into()?;
        let workgroups = count_u32.div_ceil(WG_SIZE);
        self.run_compute(&shader, &entries, &bindings, workgroups, label)?;
        Ok(storage)
    }

    fn rand_uniform_gpu(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<WgpuStorage> {
        let count = shape.elem_count();
        if count == 0 {
            return self.zeros_impl(shape, dtype);
        }
        let seed = self.advance_rand_seed(count)?;
        let kernel_dtype = match dtype {
            DType::F32 => DType::F32,
            DType::F16 if self.inner.features.contains(wgpu::Features::SHADER_F16) => DType::F16,
            DType::F16 | DType::BF16 | DType::F64 => DType::F32,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "rand_uniform").bt()),
        };
        let params = RandParams {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            min_val: min as f32,
            max_val: max as f32,
            ne: count.try_into()?,
        };
        let shader =
            candle_wgpu_kernels::rand_uniform_shader(wgpu_kernel_dtype(kernel_dtype)?, WG_SIZE)
                .ok_or_else(|| {
                    Error::Msg("wgpu shader rand_uniform.wgsl not embedded".into()).bt()
                })?;
        let storage = self.run_rand_kernel(
            shape,
            kernel_dtype,
            shader,
            any_as_bytes(&params),
            "candle-wgpu-rand-uniform",
        )?;
        if kernel_dtype == dtype {
            Ok(storage)
        } else {
            storage.to_dtype(&Layout::contiguous(shape), dtype)
        }
    }

    fn rand_normal_gpu(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<WgpuStorage> {
        let count = shape.elem_count();
        if count == 0 {
            return self.zeros_impl(shape, dtype);
        }
        let seed = self.advance_rand_seed(count)?;
        let kernel_dtype = match dtype {
            DType::F32 => DType::F32,
            DType::F16 if self.inner.features.contains(wgpu::Features::SHADER_F16) => DType::F16,
            DType::F16 | DType::BF16 | DType::F64 => DType::F32,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "rand_normal").bt()),
        };
        let params = RandNormalParams {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            mean: mean as f32,
            std: std as f32,
            ne: count.try_into()?,
        };
        let shader =
            candle_wgpu_kernels::rand_normal_shader(wgpu_kernel_dtype(kernel_dtype)?, WG_SIZE)
                .ok_or_else(|| {
                    Error::Msg("wgpu shader rand_normal.wgsl not embedded".into()).bt()
                })?;
        let storage = self.run_rand_kernel(
            shape,
            kernel_dtype,
            shader,
            any_as_bytes(&params),
            "candle-wgpu-rand-normal",
        )?;
        if kernel_dtype == dtype {
            Ok(storage)
        } else {
            storage.to_dtype(&Layout::contiguous(shape), dtype)
        }
    }
}

fn wgpu_shader_f16_enabled(device: &WgpuDevice) -> bool {
    device.inner.features.contains(wgpu::Features::SHADER_F16)
}

fn wgpu_shader_f64_enabled(device: &WgpuDevice) -> bool {
    device.inner.features.contains(wgpu::Features::SHADER_F64)
}

fn wgpu_f16_emulates_f32(device: &WgpuDevice, dtype: DType) -> bool {
    dtype == DType::F16 && !wgpu_shader_f16_enabled(device)
}

/// Select the flash-attention shader family for `dtype`: native `array<f16>`
/// only when the adapter exposes `SHADER_F16`; otherwise F16 uses the packed
/// u16 emulation (no `enable f16`). BF16 is always packed u16.
fn wgpu_flash_attn_dtype(
    dtype: DType,
    device: &WgpuDevice,
) -> Result<candle_wgpu_kernels::FlashAttnDType> {
    use candle_wgpu_kernels::FlashAttnDType;
    match dtype {
        DType::F32 => Ok(FlashAttnDType::F32),
        DType::F16 if wgpu_shader_f16_enabled(device) => Ok(FlashAttnDType::F16),
        DType::F16 => Ok(FlashAttnDType::F16Emulated),
        DType::BF16 => Ok(FlashAttnDType::BF16),
        _ => Err(Error::UnsupportedDTypeForOp(dtype, "wgpu flash_attn").bt()),
    }
}

fn unsupported(op: &'static str) -> Error {
    Error::Msg(format!("wgpu backend op {op} not implemented")).bt()
}

fn byte_len(dtype: DType, count: usize, op: &'static str) -> Result<usize> {
    let size = dtype.size_in_bytes();
    if size == 0 {
        Err(Error::UnsupportedDTypeForOp(dtype, op).bt())
    } else {
        Ok(size * count)
    }
}

fn wgpu_copy_size(size: usize) -> usize {
    size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
}

/// Storage-binding sizes must be a multiple of 4 bytes. A chunk split at an
/// odd F16/BF16 element boundary leaves a raw byte length of 2 mod 4; the
/// backing buffer is already 4-byte padded, so round the binding range up
/// (the shader still only touches the chunk's element count).
fn wgpu_binding_size_bytes(raw_bytes: usize) -> usize {
    raw_bytes.next_multiple_of(4)
}

fn typed_as_bytes<T>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

fn any_as_bytes<T>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

/// Params for the fused LayerNorm->RoPE kernel (rope_layernorm.wgsl). All
/// scalars, so the WGSL struct layout matches the C repr with no padding.
#[repr(C)]
struct RopeLayerNormParams {
    offset_src: u32,
    stride_s0: u32,
    stride_s1: u32,
    stride_s2: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    quarter: u32,
    apply_norm: u32,
    eps: f32,
    _pad: u32,
}

fn bytes_to_vec<T: Copy>(bytes: &[u8], count: usize) -> Result<Vec<T>> {
    let byte_len = count * std::mem::size_of::<T>();
    if bytes.len() != byte_len {
        crate::bail!("invalid byte length {}, expected {byte_len}", bytes.len())
    }
    let mut out = Vec::<T>::with_capacity(count);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), byte_len);
        out.set_len(count);
    }
    Ok(out)
}

fn cpu_storage_to_bytes(storage: &CpuStorage) -> Result<(DType, usize, &[u8])> {
    macro_rules! typed {
        ($storage:expr, $dtype:expr) => {{
            // Borrowed reinterpret: queue.write_buffer copies the bytes into
            // wgpu's internal staging anyway, so an owned copy here (an extra
            // allocation plus full-size memcpy per upload) is unnecessary.
            let bytes = typed_as_bytes($storage);
            Ok(($dtype, $storage.len(), bytes))
        }};
    }
    match storage {
        CpuStorage::U8(v) => typed!(v, DType::U8),
        CpuStorage::U32(v) => typed!(v, DType::U32),
        CpuStorage::I16(v) => typed!(v, DType::I16),
        CpuStorage::I32(v) => typed!(v, DType::I32),
        CpuStorage::I64(v) => typed!(v, DType::I64),
        CpuStorage::BF16(v) => typed!(v, DType::BF16),
        CpuStorage::F16(v) => typed!(v, DType::F16),
        CpuStorage::F32(v) => typed!(v, DType::F32),
        CpuStorage::F64(v) => typed!(v, DType::F64),
        CpuStorage::F8E4M3(v) => typed!(v, DType::F8E4M3),
        CpuStorage::F6E2M3(_) => {
            Err(Error::UnsupportedDTypeForOp(DType::F6E2M3, "wgpu upload").bt())
        }
        CpuStorage::F6E3M2(_) => {
            Err(Error::UnsupportedDTypeForOp(DType::F6E3M2, "wgpu upload").bt())
        }
        CpuStorage::F4(_) => Err(Error::UnsupportedDTypeForOp(DType::F4, "wgpu upload").bt()),
        CpuStorage::F8E8M0(v) => typed!(v, DType::F8E8M0),
    }
}

fn bytes_to_cpu_storage(dtype: DType, count: usize, bytes: &[u8]) -> Result<CpuStorage> {
    match dtype {
        DType::U8 => Ok(CpuStorage::U8(bytes_to_vec(bytes, count)?)),
        DType::U32 => Ok(CpuStorage::U32(bytes_to_vec(bytes, count)?)),
        DType::I16 => Ok(CpuStorage::I16(bytes_to_vec(bytes, count)?)),
        DType::I32 => Ok(CpuStorage::I32(bytes_to_vec(bytes, count)?)),
        DType::I64 => Ok(CpuStorage::I64(bytes_to_vec(bytes, count)?)),
        DType::BF16 => Ok(CpuStorage::BF16(bytes_to_vec(bytes, count)?)),
        DType::F16 => Ok(CpuStorage::F16(bytes_to_vec(bytes, count)?)),
        DType::F32 => Ok(CpuStorage::F32(bytes_to_vec(bytes, count)?)),
        DType::F64 => Ok(CpuStorage::F64(bytes_to_vec(bytes, count)?)),
        DType::F8E4M3 => Ok(CpuStorage::F8E4M3(bytes_to_vec(bytes, count)?)),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 => {
            Err(Error::UnsupportedDTypeForOp(dtype, "wgpu download").bt())
        }
        DType::F8E8M0 => Ok(CpuStorage::F8E8M0(bytes_to_vec(bytes, count)?)),
    }
}

fn scalar_bytes(scalar: crate::scalar::Scalar, dtype: DType, op: &'static str) -> Result<Vec<u8>> {
    if scalar.dtype() != dtype {
        crate::bail!(
            "scalar dtype {:?} does not match storage dtype {:?}",
            scalar.dtype(),
            dtype
        )
    }
    let bytes = match scalar {
        crate::scalar::Scalar::U8(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::U32(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::I16(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::I32(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::I64(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::BF16(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::F16(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::F32(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::F64(v) => any_as_bytes(&v).to_vec(),
        crate::scalar::Scalar::F8E4M3(v) => any_as_bytes(&v).to_vec(),
    };
    if bytes.is_empty() {
        Err(Error::UnsupportedDTypeForOp(dtype, op).bt())
    } else {
        Ok(bytes)
    }
}

fn scalar_raw_words(
    scalar: crate::scalar::Scalar,
    dtype: DType,
    op: &'static str,
) -> Result<[u32; 2]> {
    let bytes = scalar_bytes(scalar, dtype, op)?;
    if bytes.len() > 8 {
        return Err(Error::UnsupportedDTypeForOp(dtype, op).bt());
    }
    let mut words = [0u32; 2];
    for (idx, byte) in bytes.into_iter().enumerate() {
        words[idx / 4] |= (byte as u32) << (8 * (idx % 4));
    }
    Ok(words)
}

fn wgpu_padded_write_bytes(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let padded_len = wgpu_copy_size(bytes.len());
    if padded_len == bytes.len() {
        // Common case: already 4-byte aligned, no padding allocation.
        std::borrow::Cow::Borrowed(bytes)
    } else {
        let mut padded = bytes.to_vec();
        padded.resize(padded_len, 0);
        std::borrow::Cow::Owned(padded)
    }
}

impl WgpuDevice {
    pub fn transfer_to_device(&self, storage: &WgpuStorage) -> Result<WgpuStorage> {
        let cpu = storage.to_cpu_storage()?;
        self.storage_from_cpu_storage(&cpu)
    }

    fn prune_buffer_registry(&self) {
        if let Ok(mut registry) = self.inner.buffer_registry.lock() {
            registry.retain(|_, (weak, _)| weak.strong_count() > 0);
        }
    }

    /// Encode deferred computes then submit the active batch before any
    /// standalone `queue.submit`. Without this, copies race unsubmitted work.
    fn flush_before_standalone_submit(&self) -> Result<()> {
        // Encode any deferred dispatches onto the encoder first, then submit.
        {
            let mut slot = self
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if let Some(batch) = slot.as_mut() {
                Self::encode_pending_dispatches(self, batch);
            }
        }
        let _ = self.flush_active_batch("standalone_submit")?;
        Ok(())
    }

    fn create_storage_buffer(&self, size: usize, label: &'static str) -> wgpu::Buffer {
        self.create_storage_buffer_arc(size, label).as_ref().clone()
    }

    /// Allocate (or recycle) a storage buffer, preserving the same `Arc` identity
    /// when recycled so bind-group cache keys stay stable across pool reuse.
    fn create_storage_buffer_arc(&self, size: usize, label: &'static str) -> Arc<wgpu::Buffer> {
        // Do not flush the active batch on every small alloc — that forced one
        // submit per output tensor. Only truly large lone buffers still flush
        // to bound memory (`CANDLE_WGPU_LARGE_ALLOC_FLUSH_BYTES`).
        // Standalone copy/readback paths must call flush_before_standalone_submit.
        let large_alloc = wgpu_large_alloc_flush_bytes();
        // Hot rings for latency-sensitive sizes (stable Arc → BG cache hits).
        // 1MiB: tall matmul C/A (64×4096 f32). 4MiB: 1024² elementwise / GEMM C.
        let hot_ring_max = self.inner.mem_budgets.hot_ring_max;
        // wgpu rejects 0-byte buffers; empty tensors get a 1-byte dummy.
        let key = wgpu_copy_size(size.max(1)) as u64;
        const HOT_1M: u64 = 1024 * 1024;
        const HOT_4M: u64 = 4 * 1024 * 1024;
        let hot = key == HOT_1M
            || key == HOT_4M
            || key == wgpu_copy_size(HOT_1M as usize) as u64
            || key == wgpu_copy_size(HOT_4M as usize) as u64;
        if hot {
            if let Ok(mut rings) = self.inner.hot_rings.lock() {
                let created = {
                    let ring = rings.rings.entry(key).or_insert_with(|| WgpuHotRing {
                        buffers: Vec::new(),
                        free: Vec::new(),
                        pending_free: Vec::new(),
                    });
                    if let Some(arc) = ring.free.pop() {
                        return arc;
                    }
                    if ring.buffers.len() < hot_ring_max {
                        let buffer = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("candle-wgpu-hot-ring"),
                            size: key,
                            usage: wgpu::BufferUsages::COPY_SRC
                                | wgpu::BufferUsages::COPY_DST
                                | wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        let arc = Arc::new(buffer);
                        ring.buffers.push(Arc::clone(&arc));
                        Some(arc)
                    } else {
                        None
                    }
                };
                if let Some(arc) = created {
                    rings.by_buffer.insert(wgpu_buffer_key(arc.as_ref()), key);
                    return arc;
                }
            }
        }
        if large_alloc > 0 && key >= large_alloc as u64 {
            let has_work = self
                .inner
                .active_batch
                .lock()
                .ok()
                .and_then(|slot| slot.as_ref().map(|b| b.dispatch_count > 0))
                .unwrap_or(false);
            if has_work {
                let _ = self.flush_active_batch("large_alloc");
            }
            let _ = self.cleanup_pending_submissions(false);
            self.prune_buffer_registry();
        }
        // Recycle dropped storage buffers back into the free pool without
        // waiting for `synchronize()`. The prefill / KV-cat loop allocates
        // ~112 fresh buffers per token and never calls `synchronize()` inside
        // the loop, so without an opportunistic flush the free size-class pool
        // stays empty and `create_buffer` keeps asking gpu-allocator for a fresh
        // device block per alloc (256 MiB default) → Out-Of-Memory while only
        // ~1 GiB VRAM is used. Poll-only (never `wait_indefinitely`) so we do
        // not serialize the pipeline.
        self.maybe_flush_storage_pool_pending();
        // F6: best-fit size-class reuse. The prior exact-size-only lookup made
        // the free pool thrash under SD-512: the ~1 GiB byte cap evicted the
        // reusable 2.5MiB/10MiB conv/attention intermediates, which were then
        // immediately re-carved fresh, so gpu-allocator kept claiming new device
        // blocks and OOM'd near 12 GiB. Reuse the SMALLEST pooled buffer with
        // size >= requested. Storage bindings use the logical tensor range
        // (buffer_binding_range size_bytes from num_elems*dtype), so a larger
        // buffer is safe. Collapses similar SD scratch sizes onto fewer classes
        // -> far fewer fresh carves. Correctness is preserved because the
        // elementwise bind-group cache key now includes per-storage-buffer
        // binding sizes (see WgpuElemBgKey.storage_sizes), so reusing a buffer
        // for a different logical size can never hit a stale bind group.
        if let Some(arc) = self.take_reusable_from_pool(key) {
            return arc;
        }
        // F6 pressure-reclaim: we are about to carve a fresh device block. Before
        // doing so, poll completed submissions (recycling their now-sole-owner
        // buffers into `pending`) and promote pending -> free pool, then retry
        // best-fit. This releases in-flight intermediate buffers immediately
        // instead of holding them until a (rare) >=16MiB alloc / synchronize, so
        // SD-512's mostly-small scratch buffers get reused within the forward.
        // Poll-only: never `wait_indefinitely` here (the 32-in-flight cap in
        // flush_active_batch already does the blocking wait). Env-gated so the
        // pre-fix behavior is reproducible (CANDLE_WGPU_NO_PRESSURE=1).
        if !wgpu_no_pressure() {
            let _ = self.cleanup_pending_submissions(false);
            // On wasm32, PollType::Poll cannot confirm completion, so a dropped
            // buffer may still be in flight. Only promote pending -> free pool
            // at a confirmed-drain point (`synchronize_async` / async readback
            // tail). Native keeps the opportunistic recycle (blocking drain).
            #[cfg(not(target_arch = "wasm32"))]
            self.flush_storage_pool_pending();
            // wasm32 (DD-3a): drop the oldest excess pending buffers (safe — wgpu
            // defers their destruction until in-flight work completes) to bound
            // peak VRAM under a synchronous forward, without reusing an
            // in-flight buffer.
            #[cfg(target_arch = "wasm32")]
            self.trim_storage_pool_pending_wasm();
            if let Some(arc) = self.take_reusable_from_pool(key) {
                return arc;
            }
        }
        let buffer = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: key,
            usage: wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Arc::new(buffer)
    }

    /// Best-fit storage reuse: pop the SMALLEST pooled buffer that is at least
    /// the requested `key` bytes. Bounding the search to buffers that fit the
    /// request keeps a large buffer from being consumed by a small tensor when
    /// a smaller pooled buffer is available (fair reuse of scarce VRAM).
    fn take_reusable_from_pool(&self, key: u64) -> Option<Arc<wgpu::Buffer>> {
        let mut pool = self.inner.storage_buffer_pool.lock().ok()?;
        // A buffer larger than max_storage_buffer_binding_size can never be bound
        // as a whole storage buffer, and most kernels bind their storage operands
        // with `buffer_binding` (`as_entire_binding`). Handing such a buffer to a
        // request that is itself at-or-under the limit makes the NEXT storage op
        // that binds it whole exceed the limit and hit a wgpu validation panic
        // (see the recurrent-gemma-2b q4k >2GiB binding crash). Only reuse an
        // oversized buffer for a request that itself exceeds the limit (those take
        // the split / chunk dispatch paths). Requests under the limit always get a
        // buffer that is safe to bind whole.
        let max_binding = self.inner.limits.max_storage_buffer_binding_size;
        let oversized_ok = key >= max_binding;
        // Fast path: exact size-class present and non-empty.
        if let Some(bucket) = pool.get_mut(&key) {
            if let Some(arc) = bucket.pop() {
                self.sub_storage_pool_bytes(arc.size());
                return Some(arc);
            }
        }
        // Slow path: smallest existing size-class with size >= key.
        let mut best_key: Option<u64> = None;
        for (k, bucket) in pool.iter_mut() {
            if *k >= key
                && !bucket.is_empty()
                && (oversized_ok || *k <= max_binding)
                && best_key.map(|bk| *k < bk).unwrap_or(true)
            {
                best_key = Some(*k);
            }
        }
        let popped = best_key.and_then(|bk| pool.get_mut(&bk).and_then(|b| b.pop()));
        if let Some(ref arc) = popped {
            self.sub_storage_pool_bytes(arc.size());
        }
        popped
    }

    /// Opportunistically recycle dropped storage buffers back into the free
    /// size-class pool while the loop is running. The prefill / KV-cat bench
    /// loop creates ~112 fresh storage buffers per token and only calls
    /// [`Self::synchronize`] once after the whole run, so the deferred
    /// `storage_pool_pending` backlog (which normally requires a GPU drain to be
    /// promoted) would sit uncapped at 512 while `create_storage_buffer_arc`
    /// keeps requesting fresh gpu-allocator device blocks → OOM at low VRAM.
    ///
    /// Once the pending backlog reaches a threshold we poll (`PollType::Poll`,
    /// never `wait_indefinitely`), recycle completed submissions (their
    /// sole-owner buffers land in `storage_pool_pending`), then promote pending
    /// → free pool. Subsequent allocs in the same iteration can reuse those
    /// buffers instead of carving new device blocks.
    ///
    /// Threshold is overridable with `CANDLE_WGPU_POOL_FLUSH_PENDING` (parsed
    /// once and cached); `0` disables the opportunistic flush for diagnosis.
    fn maybe_flush_storage_pool_pending(&self) {
        const DEFAULT_THRESHOLD: usize = 64;
        static THRESHOLD: OnceLock<usize> = OnceLock::new();
        let threshold = *THRESHOLD.get_or_init(|| {
            std::env::var("CANDLE_WGPU_POOL_FLUSH_PENDING")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(DEFAULT_THRESHOLD)
        });
        if threshold == 0 {
            return;
        }
        let backlog = match self.inner.storage_pool_pending.lock() {
            Ok(g) => g.len(),
            Err(_) => return,
        };
        if backlog < threshold {
            return;
        }
        // Poll-only: recycle completed submissions, then promote pending → free.
        let _ = self.cleanup_pending_submissions(false);
        // On wasm32, PollType::Poll cannot confirm completion; deferred
        // `storage_pool_pending` buffers are only promoted to the free pool at a
        // confirmed-drain point (`synchronize_async` / async readback tail).
        #[cfg(not(target_arch = "wasm32"))]
        self.flush_storage_pool_pending();
        // wasm32 (DD-3a): we can never PUSH pending → free here (reuse of a
        // possibly in-flight buffer corrupts). But leaving the backlog uncapped
        // lets a synchronous forward (whisper encoder) carve a fresh device block
        // per alloc while old buffers sit unflushed → VRAM balloons toward 12GB.
        // wgpu defers destruction of a dropped sole-owner Buffer until its
        // in-flight submissions finish, so DROPPING excess is safe (frees VRAM
        // back to gpu-allocator) whereas REUSING is not. Trim the backlog to a
        // small working set by dropping the oldest excess buffers.
        #[cfg(target_arch = "wasm32")]
        self.trim_storage_pool_pending_wasm();
    }

    /// wasm32 (DD-3a): bound the `storage_pool_pending` backlog to a small working
    /// set by DROPPING the oldest excess Arc clones. On wasm32 `PollType::Poll`
    /// cannot confirm completion, so a dropped buffer may still be in flight; we
    /// therefore never promote pending → free here (reuse before a confirmed
    /// drain is the garbage-output bug). Only *promotion* is forbidden. Dropping
    /// is safe because wgpu defers destroying a dropped sole-owner Buffer until
    /// after every submission that referenced it completes, then returns the block
    /// to gpu-allocator — so this bounds wasm peak VRAM without aliasing a live
    /// dispatch. Reuse-eligible buffers are promoted at the confirmed-drain points
    /// (`synchronize_async`). Exceeding the cap, the NEWEST buffers are kept (the
    /// likely live working set) and the oldest excess are dropped.
    #[cfg(target_arch = "wasm32")]
    fn trim_storage_pool_pending_wasm(&self) {
        const WORKING_SET: usize = 32;
        let mut pending = match self.inner.storage_pool_pending.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if pending.len() <= WORKING_SET {
            return;
        }
        let excess = pending.len() - WORKING_SET;
        // Drain from the front (oldest) so the most recently dropped buffers stay.
        let drained_bytes: u64 = pending[..excess].iter().map(|b| b.size()).sum();
        pending.drain(..excess);
        self.sub_storage_pool_pending_bytes(drained_bytes);
    }

    /// After GPU drain, promote pending_free → free for hot-ring reuse.
    /// Reverse pending so LIFO matches first-alloc order (better BG-cache hits
    /// when sample N reuses the same dst sequence as sample 1).
    fn reset_hot_rings_if_idle(&self) {
        if let Ok(mut rings) = self.inner.hot_rings.lock() {
            for ring in rings.rings.values_mut() {
                while let Some(b) = ring.pending_free.pop() {
                    ring.free.push(b);
                }
            }
        }
    }

    fn release_hot_ring_buffer(&self, buffer: &Arc<wgpu::Buffer>) {
        let key = wgpu_buffer_key(buffer.as_ref());
        if let Ok(mut rings) = self.inner.hot_rings.lock() {
            if let Some(&ring_key) = rings.by_buffer.get(&key) {
                if let Some(ring) = rings.rings.get_mut(&ring_key) {
                    ring.pending_free.push(Arc::clone(buffer));
                }
            }
        }
    }

    fn add_storage_pool_bytes(&self, bytes: u64) {
        self.inner
            .storage_buffer_pool_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }

    fn sub_storage_pool_bytes(&self, bytes: u64) {
        let _ = self.inner.storage_buffer_pool_bytes.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |v| Some(v.saturating_sub(bytes)),
        );
    }

    fn sub_storage_pool_pending_bytes(&self, bytes: u64) {
        let _ = self.inner.storage_pool_pending_bytes.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |v| Some(v.saturating_sub(bytes)),
        );
    }

    fn sub_pending_submissions_bytes(&self, bytes: u64) {
        let _ = self.inner.pending_submissions_bytes.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |v| Some(v.saturating_sub(bytes)),
        );
    }

    /// Schedule a free storage buffer for pool reuse after the next GPU drain.
    ///
    /// Must not push into `storage_buffer_pool` immediately: elementwise hot
    /// paths may leave in-flight dispatches holding the wgpu buffer without an
    /// Arc retain (`skip_retain`). Immediate reuse rewrites data under those
    /// dispatches and corrupts multi-layer graphs (e.g. ConvMixer batch-norm).
    fn recycle_storage_buffer(&self, buffer: &Arc<wgpu::Buffer>) {
        // Hot-ring buffers are permanent; never put them in the free pool.
        let key = wgpu_buffer_key(buffer.as_ref());
        if let Ok(rings) = self.inner.hot_rings.lock() {
            if rings.by_buffer.contains_key(&key) {
                return;
            }
        }
        let max_bytes = self.inner.mem_budgets.backlog_max_bytes as u64;
        if let Ok(mut pending) = self.inner.storage_pool_pending.lock() {
            // Byte-cap the backlog: between pool flushes a dense forward can
            // recycle hundreds of chunky intermediates, and count-only entries
            // of 300-700 MB attention-score buffers hold multiple GiB of VRAM
            // invisibly. Mirror the free-pool ceiling (scaled by adapter VRAM).
            let bytes = self
                .inner
                .storage_pool_pending_bytes
                .load(Ordering::Relaxed);
            let size = buffer.size();
            if pending.len() < 512 && bytes.saturating_add(size) <= max_bytes {
                pending.push(Arc::clone(buffer));
                self.inner
                    .storage_pool_pending_bytes
                    .fetch_add(size, Ordering::Relaxed);
            }
        }
    }

    /// Promote deferred pool recycles into the free size-class pool (GPU idle).
    fn flush_storage_pool_pending(&self) {
        // D2.3: bound the free pool by TOTAL bytes, not just per-bucket count.
        // The prefill loop allocates monotonically-growing KV-cat/repeat_kv
        // buffers (a fresh size-class per sequence length L) that are never
        // requested again; without a hard byte cap the free pool accumulated
        // ~22k buffers (~11 GiB, one gpu-allocator block per forward) and
        // OOM'd at ~456 MiB reason regardless of reuse. Once the byte cap is
        // exceeded we DROP the Arc so the wgpu buffer is destroyed and its
        // sub-allocation returns to gpu-allocator, instead of recycling it.
        // BUCKET_CAP 4 / MAX_BYTES 512 MiB (native): dense vision models
        // (pi3/pi3x) allocate thousands of distinct intermediate sizes per
        // forward, so a bigger pool mostly hoards one-shot sizes — the D2.3
        // comment below is the extreme case. The cap must stay well under the
        // card budget because pool residency is invisible to the inflight
        // byte budget (which now counts it — see flush_active_batch). The F6
        // SD-512 re-carve compounding applies to single ~1 GiB intermediates;
        // those exceed the cap by design and get destroyed + re-carved, which
        // is bounded because the inflight budget drains them each step.
        // Scaled default: min(512 MiB, VRAM hint / 20); override via
        // CANDLE_WGPU_POOL_MAX_BYTES.
        #[cfg(not(target_arch = "wasm32"))]
        const BUCKET_CAP: usize = 4;
        #[cfg(target_arch = "wasm32")]
        const BUCKET_CAP: usize = 8;
        let max_bytes = self.inner.mem_budgets.pool_max_bytes;
        let pending = match self.inner.storage_pool_pending.lock() {
            Ok(mut g) => {
                let taken = std::mem::take(&mut *g);
                if !taken.is_empty() {
                    let bytes: u64 = taken.iter().map(|b| b.size()).sum();
                    self.sub_storage_pool_pending_bytes(bytes);
                }
                taken
            }
            Err(_) => return,
        };
        if pending.is_empty() {
            return;
        }
        if let Ok(mut pool) = self.inner.storage_buffer_pool.lock() {
            let mut total_bytes =
                self.inner.storage_buffer_pool_bytes.load(Ordering::Relaxed) as usize;
            for buffer in pending {
                let size = buffer.size() as usize;
                let bucket = pool.entry(size as u64).or_default();
                if bucket.len() < BUCKET_CAP && total_bytes + size <= max_bytes {
                    total_bytes += size;
                    bucket.push(buffer);
                    self.add_storage_pool_bytes(size as u64);
                }
                // else: drop `buffer` → wgpu Buffer destroyed → block freed.
            }
        }
    }

    /// Write params into a ring-buffered uniform and return the buffer handle.
    /// Ring size is large enough for several in-flight batches before reuse.
    /// Prefer [`Self::write_uniform_slot`] + dynamic offsets for elementwise
    /// batches (bind-group reuse).
    fn write_uniform_params(&self, bytes: &[u8]) -> Result<wgpu::Buffer> {
        // Large enough for elementwise batch20 × several in-flight submits
        // before GPU completion reclaims a slot's contents.
        const RING: usize = 128;
        const SLOT: u64 = 256;
        // Content cache: decode/refill dispatches feed byte-identical param
        // structs token after token. Reusing the buffer avoids a per-dispatch
        // `queue.write_buffer` + ring lock (measured ~5µs/op for 452 ops).
        // Hash-bucketed O(1) lookup; bounded to 1024 entries then cleared.
        {
            let mut cache = self
                .inner
                .uniform_params_cache
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if bytes.len() as u64 <= SLOT {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                bytes.hash(&mut hasher);
                let key = hasher.finish();
                if let Some(bucket) = cache.buckets.get(&key) {
                    if let Some((_, buf)) = bucket.iter().find(|(b, _)| b.as_slice() == bytes) {
                        return Ok(buf.clone());
                    }
                }
                if cache.entries >= 1024 {
                    cache.buckets.clear();
                    cache.entries = 0;
                }
                let buf = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("candle-wgpu-uniform-cache"),
                    size: SLOT,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.inner.queue.write_buffer(&buf, 0, bytes);
                cache
                    .buckets
                    .entry(key)
                    .or_default()
                    .push((bytes.to_vec(), buf.clone()));
                cache.entries += 1;
                return Ok(buf);
            }
        }
        if bytes.len() as u64 > SLOT {
            // Oversized uniforms: allocate once (rare).
            let buf = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("candle-wgpu-uniform-large"),
                size: wgpu_copy_size(bytes.len()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.inner.queue.write_buffer(&buf, 0, bytes);
            return Ok(buf);
        }
        let mut ring = self
            .inner
            .uniform_ring
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        if ring.0.is_empty() {
            ring.0 = (0..RING)
                .map(|_| {
                    self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("candle-wgpu-uniform-ring"),
                        size: SLOT,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
                .collect();
            ring.1 = 0;
        }
        let idx = ring.1 % ring.0.len();
        ring.1 = idx + 1;
        let buf = ring.0[idx].clone();
        self.inner.queue.write_buffer(&buf, 0, bytes);
        Ok(buf)
    }

    /// Ensure the dyn uniform ring exists and return a clone of the buffer.
    fn uniform_dyn_buffer(&self) -> Result<wgpu::Buffer> {
        const RING_SLOTS: usize = 256;
        let slot = self.inner.uniform_dyn_slot;
        let mut guard = self
            .inner
            .uniform_dyn
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        if guard.is_none() {
            let buf = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("candle-wgpu-uniform-dyn"),
                size: slot * RING_SLOTS as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            *guard = Some(buf);
        }
        Ok(guard.as_ref().unwrap().clone())
    }

    /// Reserve the next dyn-uniform slot without writing (fill at encode time).
    /// Uses an atomic cursor so elementwise batch20 avoids Mutex on every op.
    fn reserve_uniform_slot(&self) -> Result<u32> {
        const RING_SLOTS: usize = 256;
        // Ensure buffer exists once (rare after warm-up).
        {
            let guard = self
                .inner
                .uniform_dyn
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if guard.is_none() {
                drop(guard);
                let _ = self.uniform_dyn_buffer()?;
            }
        }
        let slot = self.inner.uniform_dyn_slot;
        let idx = self
            .inner
            .uniform_dyn_cursor
            .fetch_add(1, Ordering::Relaxed)
            % RING_SLOTS;
        Ok((idx as u64 * slot) as u32)
    }

    /// Write params into a single large uniform buffer at a rotating slot.
    /// Returns `(buffer, dynamic_offset)` for use with `uniform_entry_dyn` /
    /// `uniform_binding_dyn` and `set_bind_group(..., &[offset])`.
    fn write_uniform_slot(&self, bytes: &[u8]) -> Result<(wgpu::Buffer, u32)> {
        let slot = self.inner.uniform_dyn_slot;
        if bytes.len() as u64 > slot {
            // Oversized: fall back to a dedicated buffer (no dynamic offset).
            let buf = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("candle-wgpu-uniform-large"),
                size: wgpu_copy_size(bytes.len()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.inner.queue.write_buffer(&buf, 0, bytes);
            return Ok((buf, 0));
        }
        let offset = self.reserve_uniform_slot()?;
        let buf = self.uniform_dyn_buffer()?;
        // Bind group covers the full slot; pad so the entire range is defined.
        if (bytes.len() as u64) < slot {
            let mut padded = vec![0u8; slot as usize];
            padded[..bytes.len()].copy_from_slice(bytes);
            self.inner.queue.write_buffer(&buf, offset as u64, &padded);
        } else {
            self.inner.queue.write_buffer(&buf, offset as u64, bytes);
        }
        Ok((buf, offset))
    }

    fn create_zeroed_storage_buffer(&self, size: usize, label: &'static str) -> wgpu::Buffer {
        let copy_size = wgpu_copy_size(size);
        let buffer = self.create_storage_buffer(size, label);
        // GPU-side clear instead of host memset + 1 MiB `write_buffer` chunks:
        // the old path staged the whole tensor through the queue's host
        // write-buffer (plus a trailing empty submit) for every zeroed tensor.
        // Flush prior work first so this standalone clear submit is ordered
        // after any pending host writes / active batch and before later
        // uploads and dispatches (same ordering the old path established).
        let _ = self.flush_before_standalone_submit();
        let mut encoder =
            self.inner
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("candle-wgpu-clear"),
                });
        encoder.clear_buffer(&buffer, 0, Some(copy_size as u64));
        self.inner.queue.submit([encoder.finish()]);
        buffer
    }

    /// Upload host bytes into a GPU storage buffer (COPY_BUFFER_ALIGNMENT padded).
    /// Chunked to avoid oversized single `queue.write_buffer` calls on browsers.
    fn write_storage_bytes(&self, buffer: &wgpu::Buffer, bytes: &[u8]) -> Result<()> {
        const UPLOAD_CHUNK: usize = 1024 * 1024;
        let padded: std::borrow::Cow<'_, [u8]> = wgpu_padded_write_bytes(bytes);
        let mut off = 0usize;
        while off < padded.len() {
            let end = (off + UPLOAD_CHUNK).min(padded.len());
            // Keep each write 4-byte aligned (WebGPU writeBuffer requirement).
            let end = if end < padded.len() { end & !3 } else { end };
            if end <= off {
                break;
            }
            self.inner
                .queue
                .write_buffer(buffer, off as u64, &padded[off..end]);
            off = end;
        }
        Ok(())
    }

    fn trim_pipeline_cache(&self) -> Result<()> {
        let mut cache = self
            .inner
            .pipeline_cache
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        cache.clear();
        Ok(())
    }

    fn register_buffer(&self, buffer: wgpu::Buffer) -> Arc<wgpu::Buffer> {
        self.register_buffer_arc(Arc::new(buffer))
    }

    fn register_buffer_arc(&self, arc: Arc<wgpu::Buffer>) -> Arc<wgpu::Buffer> {
        let key = wgpu_buffer_key(arc.as_ref());
        let oid = match self.inner.buffer_registry.lock() {
            Ok(mut registry) => {
                // Reuse the id while the SAME object is still alive at this
                // address (pool reuse / re-registration). Dead or absent →
                // fresh id so a new object can never alias old cache entries.
                let oid = registry
                    .get(&key)
                    .filter(|(weak, _)| weak.strong_count() > 0)
                    .map(|(_, oid)| *oid)
                    .unwrap_or_else(|| {
                        self.inner
                            .buffer_oid_next
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    });
                registry.insert(key, (Arc::downgrade(&arc), oid));
                // Bound registry growth between explicit prunes: once it
                // accumulates many dead Weak entries, drop them every 256
                // inserts (live entries are kept).
                if registry.len() >= 4096 {
                    let tick = self
                        .inner
                        .buffer_registry_prune_tick
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if tick % 256 == 0 {
                        registry.retain(|_, (weak, _)| weak.strong_count() > 0);
                    }
                }
                oid
            }
            Err(_) => self
                .inner
                .buffer_oid_next
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        let _ = oid;
        arc
    }

    /// Stable per-buffer object id for bind-group caching. Unregistered/dead
    /// bindings (e.g. permanent uniform ring buffers, which are excluded from
    /// cache keys anyway) map to a sentinel that never collides with a real id.
    fn buffer_oid(&self, buffer: &wgpu::Buffer) -> u64 {
        let key = wgpu_buffer_key(buffer);
        match self.inner.buffer_registry.lock() {
            Ok(registry) => registry
                .get(&key)
                .filter(|(weak, _)| weak.strong_count() > 0)
                .map(|(_, oid)| *oid)
                .unwrap_or(u64::MAX),
            Err(_) => u64::MAX,
        }
    }

    fn upgrade_registered_buffer(&self, buffer: &wgpu::Buffer) -> Option<Arc<wgpu::Buffer>> {
        let key = wgpu_buffer_key(buffer);
        let registry = self.inner.buffer_registry.lock().ok()?;
        registry.get(&key).and_then(|(weak, _)| weak.upgrade())
    }

    fn retain_from_bindings(
        &self,
        bindings: &[wgpu::BindGroupEntry<'_>],
    ) -> Vec<Arc<wgpu::Buffer>> {
        // perf-book mem-reuse-collections: the dedup set is hot-path state,
        // kept on the device inner to avoid a fresh HashSet per dispatch.
        let mut seen = match self.inner.retain_seen.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(_) => HashSet::new(),
        };
        seen.clear();
        let mut retained = Vec::new();
        for entry in bindings {
            let wgpu::BindingResource::Buffer(buf) = &entry.resource else {
                continue;
            };
            let key = wgpu_buffer_key(buf.buffer);
            if seen.insert(key) {
                if let Some(arc) = self.upgrade_registered_buffer(buf.buffer) {
                    retained.push(arc);
                }
            }
        }
        if let Ok(mut g) = self.inner.retain_seen.lock() {
            *g = seen;
        }
        retained
    }

    fn cleanup_pending_submissions(&self, wait: bool) -> Result<()> {
        // Poll-only cleanup with nothing pending is a no-op (avoid a driver
        // poll + Vec allocation on every allocation/flush hot path). A
        // blocking wait must still poll to drain all queued work.
        if !wait {
            let has_pending = match self.inner.pending_submissions.lock() {
                Ok(pending) => !pending.is_empty(),
                Err(e) => !e.into_inner().is_empty(),
            };
            if !has_pending {
                return Ok(());
            }
        }
        if wait {
            self.inner
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(Error::wrap)?;
        } else {
            let _ = self.inner.device.poll(wgpu::PollType::Poll);
        }
        let mut pending = self
            .inner
            .pending_submissions
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let mut removed_bytes = 0u64;
        // In-place compaction (no per-call Vec allocation).
        pending.retain_mut(|submission| {
            if submission.completed.load(Ordering::Acquire) {
                removed_bytes = removed_bytes.saturating_add(submission.retained_bytes);
                // GPU finished — recycle sole-owner storage buffers.
                for buf in &submission.retained_buffers {
                    if Arc::strong_count(buf) == 1 {
                        self.recycle_storage_buffer(buf);
                    }
                }
                false
            } else {
                true
            }
        });
        if removed_bytes > 0 {
            self.sub_pending_submissions_bytes(removed_bytes);
        }
        drop(pending);
        if wait {
            self.prune_buffer_registry();
        }
        Ok(())
    }

    /// Dispatches per command batch. 32 (the old fixed cap) split pi3x into
    /// ~300+ submissions; on Windows WDDM/DX12 every flush that triggers a
    /// blocking drain costs ~10+ ms of fence-signal latency, so fewer, bigger
    /// batches directly cut wall time. Override via
    /// `CANDLE_WGPU_MAX_BATCH_DISPATCHES`.
    fn max_batch_dispatches() -> u32 {
        static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_WGPU_MAX_BATCH_DISPATCHES")
                .ok()
                .and_then(|v| v.parse().ok())
                // 64 measured 6x WORSE than 32 on pi3 (430 s vs 75 s): the
                // uniform ring is sized for a few in-flight batches, and
                // bigger batches wrap it into reuse-waits. Keep 32.
                .unwrap_or(32)
        })
    }

    fn begin_active_batch(&self) -> Result<WgpuActiveBatch> {
        let encoder = self
            .inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("candle-wgpu-batch"),
            });
        Ok(WgpuActiveBatch {
            encoder,
            profile_ranges: Vec::new(),
            retained_buffers: Vec::new(),
            pending_dispatches: Vec::new(),
            dispatch_count: 0,
            copy_count: 0,
        })
    }

    /// Fold deferred computes into one compute pass on the batch encoder.
    fn encode_pending_dispatches(device: &WgpuDevice, batch: &mut WgpuActiveBatch) {
        if batch.pending_dispatches.is_empty() {
            return;
        }
        // Bulk-write deferred uniforms (non-immediate): coalesce consecutive
        // ring slots. Ring cursor is monotonic → already offset-ordered.
        let slot = device.inner.uniform_dyn_slot as usize;
        if let Ok(guard) = device.inner.uniform_dyn.lock() {
            if let Some(ref ubuf) = *guard {
                let mut i = 0;
                let n = batch.pending_dispatches.len();
                while i < n {
                    let d0 = &batch.pending_dispatches[i];
                    if d0.deferred_uniform_len == 0 || d0.use_immediates {
                        i += 1;
                        continue;
                    }
                    let start_off = *d0.dynamic_offsets.last().unwrap_or(&0) as u64;
                    let mut blob = vec![0u8; slot];
                    let n0 = (d0.deferred_uniform_len as usize).min(slot);
                    blob[..n0].copy_from_slice(&d0.deferred_uniform[..n0]);
                    let mut j = i + 1;
                    while j < n {
                        let dj = &batch.pending_dispatches[j];
                        if dj.deferred_uniform_len == 0 || dj.use_immediates {
                            break;
                        }
                        let off = *dj.dynamic_offsets.last().unwrap_or(&0) as u64;
                        if off != start_off + (j - i) as u64 * slot as u64 {
                            break;
                        }
                        let mut pad = vec![0u8; slot];
                        let nj = (dj.deferred_uniform_len as usize).min(slot);
                        pad[..nj].copy_from_slice(&dj.deferred_uniform[..nj]);
                        blob.extend_from_slice(&pad);
                        j += 1;
                    }
                    device.inner.queue.write_buffer(ubuf, start_off, &blob);
                    i = j;
                }
            }
        }
        // One compute pass per dispatch. Folding dependent elementwise ops into
        // a single pass races when dst of op N is src of op N+1 (no implicit
        // buffer barrier inside a WebGPU compute pass). Separate passes restore
        // write→read ordering required by BatchNorm-style broadcast chains and
        // multi-layer models (ConvMixer). Independent microbench batches still
        // share one encoder/submit.
        // Lazily create the GPU-timestamp profiler on first batch encode.
        let profiler: Option<std::sync::Arc<WgpuGpuProfile>> = if WGPU_GPU_PROFILE_ENABLED
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            let mut guard = match device.inner.gpu_profile.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            if guard.is_none()
                && !device
                    .inner
                    .features
                    .contains(wgpu::Features::TIMESTAMP_QUERY)
            {
                eprintln!(
                    "[candle-wgpu] gpu-profile: TIMESTAMP_QUERY feature missing (features={:?})",
                    device.inner.features
                );
            }
            if guard.is_none()
                && device
                    .inner
                    .features
                    .contains(wgpu::Features::TIMESTAMP_QUERY)
            {
                let query_set = device
                    .inner
                    .device
                    .create_query_set(&wgpu::QuerySetDescriptor {
                        ty: wgpu::QueryType::Timestamp,
                        count: WGPU_GPU_PROFILE_QUERY_COUNT,
                        label: Some("candle-wgpu-gpu-profile"),
                    });
                let mk = |label: String, usage: wgpu::BufferUsages| {
                    std::sync::Arc::new(device.inner.device.create_buffer(
                        &wgpu::BufferDescriptor {
                            label: Some(&label),
                            size: WGPU_GPU_PROFILE_QUERY_COUNT as u64 * 8,
                            usage,
                            mapped_at_creation: false,
                        },
                    ))
                };
                let resolve = (0..WGPU_GPU_PROFILE_READ_SLOTS)
                    .map(|i| {
                        mk(
                            format!("candle-wgpu-gpu-profile-resolve-{i}"),
                            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        )
                    })
                    .collect();
                let readback = (0..WGPU_GPU_PROFILE_READ_SLOTS)
                    .map(|i| {
                        mk(
                            format!("candle-wgpu-gpu-profile-readback-{i}"),
                            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        )
                    })
                    .collect();
                *guard = Some(std::sync::Arc::new(WgpuGpuProfile {
                    query_set,
                    resolve,
                    readback,
                    cursor: std::sync::atomic::AtomicU32::new(0),
                    read_slot: std::sync::atomic::AtomicU32::new(0),
                    timestamp_period_ns: f64::from(device.inner.queue.get_timestamp_period()),
                    agg: std::sync::Mutex::new(HashMap::new()),
                    pending: std::sync::Mutex::new(Vec::new()),
                }));
            }
            guard.as_ref().map(std::sync::Arc::clone)
        } else {
            None
        };
        // Pass folding: consecutive dispatches whose storage-buffer sets are
        // pairwise disjoint run in ONE compute pass — WebGPU provides no
        // barriers inside a pass, but disjoint buffer sets make the order
        // irrelevant, and one pass instead of N removes N-1 WDDM pass
        // boundaries. Dependent dispatches (dst of N is src of N+1) start a
        // new group exactly as before. Disabled while the timestamp profiler
        // is active (it keys on per-dispatch passes) and by
        // CANDLE_WGPU_PASS_FOLDING=0.
        let folding = profiler.is_none() && wgpu_pass_folding_enabled();
        if !folding {
            for i in 0..batch.pending_dispatches.len() {
                let label = batch.pending_dispatches[i].label;
                let ts_idx = profiler.as_ref().and_then(|p| p.next_indices());
                if let Some((b, e)) = ts_idx {
                    batch.profile_ranges.push((b, e, label));
                }
                let ts_write = match (profiler.as_ref(), ts_idx) {
                    (Some(p), Some((b, e))) => Some(wgpu::ComputePassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                    _ => None,
                };
                let d = &batch.pending_dispatches[i];
                let mut pass = batch
                    .encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("candle-wgpu-batch-pass"),
                        timestamp_writes: ts_write,
                    });
                pass.set_pipeline(&d.pipeline.pipeline);
                if d.use_immediates && d.deferred_uniform_len > 0 {
                    let n = d.deferred_uniform_len as usize;
                    pass.set_immediates(0, &d.deferred_uniform[..n]);
                    pass.set_bind_group(0, &d.bind_group, &[]);
                } else {
                    pass.set_bind_group(0, &d.bind_group, &d.dynamic_offsets);
                }
                pass.dispatch_workgroups(d.workgroups.0, d.workgroups.1, d.workgroups.2);
            }
        } else {
            const PASS_DESC: fn() -> wgpu::ComputePassDescriptor<'static> =
                || wgpu::ComputePassDescriptor {
                    label: Some("candle-wgpu-batch-pass"),
                    timestamp_writes: None,
                };
            let dispatches = std::mem::take(&mut batch.pending_dispatches);
            let mut group_start = 0usize;
            let mut group_buffers: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let emit_group = |batch: &mut WgpuActiveBatch,
                              dispatches: &[WgpuPendingDispatch],
                              range: std::ops::Range<usize>| {
                if range.start >= range.end {
                    return;
                }
                let mut pass = batch.encoder.begin_compute_pass(&PASS_DESC());
                for d in &dispatches[range.clone()] {
                    pass.set_pipeline(&d.pipeline.pipeline);
                    if d.use_immediates && d.deferred_uniform_len > 0 {
                        let n = d.deferred_uniform_len as usize;
                        pass.set_immediates(0, &d.deferred_uniform[..n]);
                        pass.set_bind_group(0, &d.bind_group, &[]);
                    } else {
                        pass.set_bind_group(0, &d.bind_group, &d.dynamic_offsets);
                    }
                    pass.dispatch_workgroups(d.workgroups.0, d.workgroups.1, d.workgroups.2);
                }
            };
            for (idx, d) in dispatches.iter().enumerate() {
                let conflict = d.buffer_keys.iter().any(|k| group_buffers.contains(k));
                if conflict && idx > group_start {
                    emit_group(batch, &dispatches, group_start..idx);
                    group_buffers.clear();
                    group_start = idx;
                }
                group_buffers.extend(d.buffer_keys.iter().copied());
            }
            emit_group(batch, &dispatches, group_start..dispatches.len());
            batch.pending_dispatches = dispatches;
        }
        batch.pending_dispatches.clear();
    }

    fn retain_buffers_into(batch: &mut WgpuActiveBatch, buffers: Vec<Arc<wgpu::Buffer>>) {
        let mut seen: HashSet<usize> = batch
            .retained_buffers
            .iter()
            .map(|buffer| wgpu_buffer_key(buffer.as_ref()))
            .collect();
        for buffer in buffers {
            let key = wgpu_buffer_key(buffer.as_ref());
            if seen.insert(key) {
                batch.retained_buffers.push(buffer);
            }
        }
    }

    fn flush_active_batch(&self, reason: &'static str) -> Result<bool> {
        let batch = {
            let mut slot = self
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            slot.take()
        };
        let Some(batch) = batch else {
            return Ok(false);
        };
        if batch.dispatch_count == 0 && batch.pending_dispatches.is_empty() && batch.copy_count == 0
        {
            let mut slot = self
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if slot.is_none() {
                *slot = Some(batch);
            }
            return Ok(false);
        }
        let mut batch = batch;
        Self::encode_pending_dispatches(self, &mut batch);
        let completed = Arc::new(AtomicBool::new(false));
        let done = completed.clone();
        // WebGPU `onSubmittedWorkDone` covers only work already submitted
        // (wgpu webgpu backend / llama.cpp WaitAny pattern). Registering the
        // callback *before* submit resolves against prior work (or immediately
        // on an empty queue) and lets us recycle buffers still in use by this
        // submit — silent numeric corruption on wasm, masked on native by
        // blocking `PollType::Wait`.
        self.inner.queue.submit([batch.encoder.finish()]);
        self.inner
            .queue
            .on_submitted_work_done(move || done.store(true, Ordering::Release));
        // Surface any validation error this submission produced NOW. The
        // `on_uncaptured_error` handler only eprintlns, and the readback path
        // drains this slot and retries — a retry that succeeds on STALE recycled
        // buffer bytes when commands were dropped by validation (L6.0 §2: the
        // unaligned copy2d failures were silently returning wrong cat/slice_assign
        // data). Failing the flush turns every silently-dropped command into a
        // hard error at the op that caused it. The error is PEEKED, not drained:
        // some flush callers (large-alloc / zeroed-buffer paths) discard this
        // `Result`, and keeping the slot set lets the next propagating flush or
        // the readback surface it instead of losing it.
        let _ = self.inner.device.poll(wgpu::PollType::Poll);
        if let Some(msg) = self.pending_runtime_error_msg() {
            return Err(Error::Msg(format!("wgpu batch failed validation: {msg}")).bt());
        }
        if let Ok(profiler) = self.inner.gpu_profile.lock() {
            if let Some(profiler) = profiler.as_ref() {
                if !batch.profile_ranges.is_empty() {
                    match profiler.pending.lock() {
                        Ok(mut pending) => pending.append(&mut batch.profile_ranges),
                        Err(poisoned) => poisoned.into_inner().append(&mut batch.profile_ranges),
                    }
                }
                let cursor = profiler.cursor.load(std::sync::atomic::Ordering::Acquire);
                if cursor >= WGPU_GPU_PROFILE_DRAIN_AT {
                    profiler.drain(&self.inner.device, &self.inner.queue, cursor);
                }
            }
        }
        const MAX_IN_FLIGHT_SUBMISSIONS: usize = 32;
        // Retained device bytes of this submission (before the move below).
        let retained_bytes = wgpu_reclaimable_retained_bytes(&batch.retained_buffers);
        let mut pending = self
            .inner
            .pending_submissions
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        if pending.len() >= MAX_IN_FLIGHT_SUBMISSIONS {
            drop(pending);
            // On wasm `PollType::Wait` is a no-op; poll-only cleanup still drops
            // submissions whose on_submitted_work_done already fired via the
            // event loop. A synchronous decode cannot yield here, so the in-flight
            // cap is only a real bound when the caller awaits
            // `synchronize_async()` at step boundaries — that await drains
            // `pending_submissions` back to zero, capping retained-buffer VRAM.
            // Dropping the retained buffers instead would free a buffer the GPU
            // may still be reading, so the submissions must be kept alive.
            #[cfg(target_arch = "wasm32")]
            self.cleanup_pending_submissions(false)?;
            #[cfg(not(target_arch = "wasm32"))]
            self.cleanup_pending_submissions(true)?;
            pending = self
                .inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
        }
        pending.push(WgpuPendingSubmission {
            retained_buffers: batch.retained_buffers,
            retained_bytes,
            completed,
        });
        self.inner
            .pending_submissions_bytes
            .fetch_add(retained_bytes, Ordering::Relaxed);
        // Byte-budget drain: the 32-submission cap above only bounds the
        // COUNT, but a naive multi-head attention holds one or two 325-604 MB
        // score matrices per submission, so 32 in flight is 10+ GiB — enough
        // to exhaust a 12 GiB card before the count cap ever trips (observed
        // OOM on pi3x/triposr decode). When the retained bytes exceed the
        // budget, drain (wait for completion) so chunky buffers return to the
        // pool / driver instead of piling up. Overridable for tuning.
        //
        // The pool and recycle backlog are each already byte-capped at
        // 512 MiB, so total deliberate retention is bounded; when in-flight
        // alone is under budget but the total is over, a pool flush
        // (promotes backlog → pool, drops over-cap Arcs to the allocator)
        // brings the total down without any GPU wait.
        let in_flight_bytes = self.inner.pending_submissions_bytes.load(Ordering::Relaxed);
        let pool_bytes = self.inner.storage_buffer_pool_bytes.load(Ordering::Relaxed);
        let backlog_bytes = self
            .inner
            .storage_pool_pending_bytes
            .load(Ordering::Relaxed);
        // Grace band (ported from the vulkan backend): blocking drains cost
        // ~10+ ms of WDDM fence-signal latency each, so only drain when
        // in-flight bytes exceed budget x grace; inside the band the
        // submission-completed poll (run by the next cleanup) retires work
        // without waiting. Override via `CANDLE_WGPU_INFLIGHT_GRACE`.
        fn wgpu_inflight_grace_multiplier() -> f64 {
            static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
            *V.get_or_init(|| {
                std::env::var("CANDLE_WGPU_INFLIGHT_GRACE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    // 1.0 = always drain at the budget (the measured-best
                    // wgpu behavior): unlike vulkan, wgpu's non-blocking
                    // retirement only advances inside device.poll, so a grace
                    // band lets in-flight pile up and made pi3 75 s -> 112 s.
                    // Override via CANDLE_WGPU_INFLIGHT_GRACE.
                    .unwrap_or(1.0)
            })
        }
        let budget = self.inner.mem_budgets.inflight_max_bytes;
        let blocking_threshold = (budget as f64 * wgpu_inflight_grace_multiplier()) as u64;
        if in_flight_bytes > blocking_threshold {
            drop(pending);
            // wasm: poll-only (blocking Wait is a no-op); native: blocking drain.
            #[cfg(target_arch = "wasm32")]
            self.cleanup_pending_submissions(false)?;
            #[cfg(not(target_arch = "wasm32"))]
            self.cleanup_pending_submissions(true)?;
        } else if in_flight_bytes + pool_bytes + backlog_bytes > budget {
            drop(pending);
            #[cfg(target_arch = "wasm32")]
            self.flush_storage_pool_pending();
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.cleanup_pending_submissions(false)?;
                self.flush_storage_pool_pending();
            }
        }
        let _ = reason;
        Ok(true)
    }

    fn ensure_active_batch(&self) -> Result<()> {
        let mut slot = self
            .inner
            .active_batch
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        if slot.is_none() {
            *slot = Some(self.begin_active_batch()?);
        }
        Ok(())
    }

    /// Record a device-to-device copy onto the active batch instead of issuing a
    /// standalone `queue.submit` per copy. Mirrors the vulkan backend, which
    /// records every copy onto one command buffer. Commands within a single
    /// wgpu encoder execute in program order, so first encoding any pending
    /// deferred computes (which may have produced `src`) keeps copy-after-write
    /// ordering correct, and later dispatches encoded after this copy observe
    /// its output. Both source and destination buffers are retained until the
    /// batch submission completes (via `WgpuPendingSubmission.retained_buffers`)
    /// so a recycled/reused buffer can never be read while in flight.
    fn record_buffer_copy(
        &self,
        src: &Arc<wgpu::Buffer>,
        src_offset: u64,
        dst: &Arc<wgpu::Buffer>,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        self.ensure_active_batch()?;
        let mut slot = self
            .inner
            .active_batch
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let batch = slot
            .as_mut()
            .ok_or_else(|| Error::msg("wgpu active batch missing after ensure"))?;
        // Encode any pending computes first: a copy must observe the output of
        // dispatches recorded earlier (same-encoder program order).
        WgpuDevice::encode_pending_dispatches(self, batch);
        batch
            .encoder
            .copy_buffer_to_buffer(src, src_offset, dst, dst_offset, size);
        WgpuDevice::retain_buffers_into(batch, vec![src.clone(), dst.clone()]);
        batch.copy_count += 1;
        Ok(())
    }

    /// Take a reusable MAP_READ staging buffer >= `copy_size`, or create one.
    /// Reuses small staging buffers (decode logits/argmax readbacks) instead of
    /// allocating a fresh device buffer per readback; large readbacks are not
    /// retained (see `return_readback_staging`).
    fn take_readback_staging(&self, copy_size: u64) -> wgpu::Buffer {
        if let Ok(mut ring) = self.inner.readback_staging.lock() {
            let mut best: Option<(usize, u64)> = None;
            for (i, buf) in ring.iter().enumerate() {
                let size = buf.size();
                if size >= copy_size && best.map(|(_, bs)| size < bs).unwrap_or(true) {
                    best = Some((i, size));
                }
            }
            if let Some((i, _)) = best {
                return ring.swap_remove(i);
            }
        }
        self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("candle-wgpu-readback"),
            size: copy_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// Return an unmapped staging buffer to the small reuse ring. Buffers
    /// larger than 16 MiB are dropped so a one-off large readback does not pin
    /// VRAM for the lifetime of the device.
    fn return_readback_staging(&self, buffer: wgpu::Buffer) {
        const READBACK_STAGING_RING: usize = 4;
        const READBACK_STAGING_MAX_KEEP_BYTES: u64 = 16 * 1024 * 1024;
        if buffer.size() > READBACK_STAGING_MAX_KEEP_BYTES {
            return;
        }
        if let Ok(mut ring) = self.inner.readback_staging.lock() {
            if ring.len() < READBACK_STAGING_RING {
                ring.push(buffer);
            }
        }
    }

    fn read_buffer(&self, buffer: &wgpu::Buffer, size: usize) -> Result<Vec<u8>> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (buffer, size);
            // WebGPU treats `PollType::Wait` as a no-op; a blocking `mpsc::recv` after
            // `map_async` freezes the worker event loop so the map callback never runs.
            // Use `read_buffer_async` (awaited from async wasm-bindgen entry points).
            return Err(Error::msg(
                "sync wgpu readback is unsupported on wasm32; use async GPU→CPU APIs",
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.read_buffer_sync_native(buffer, size)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_buffer_sync_native(&self, buffer: &wgpu::Buffer, size: usize) -> Result<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let copy_size = wgpu_copy_size(size);
        // Submit any pending compute first. The single queue is FIFO, so the
        // readback copy below (submitted after this batch) observes it, and
        // waiting only for the copy submission implies every earlier dispatch
        // has completed — no full device drain needed on the hot path.
        // Pipeline cache is kept warm (re-creating ~11 pipelines per token
        // cost ~8.3ms; the retry path below re-trims on the rare map failure).
        self.flush_active_batch("readback")?;
        let try_read = || -> Result<Vec<u8>> {
            let staging = self.take_readback_staging(copy_size as u64);
            let mut encoder =
                self.inner
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("candle-wgpu-readback"),
                    });
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, copy_size as u64);
            let sub_idx = self.inner.queue.submit([encoder.finish()]);

            // Map only the used range: a reused staging buffer may be larger
            // than this readback (copying the whole buffer would waste host work).
            let slice = staging.slice(0..copy_size as u64);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            // Wait only for this (last) submission; all earlier queue work is
            // already complete by FIFO. Map callbacks fire on completion.
            //
            // wgpu-core consumes a submission index BEFORE encoder validation
            // (device/queue.rs: active_submission_index += 1; a failed submit
            // never advances `last_successful_submission_index`), so if any
            // earlier encoder failed validation, the indexes in between are
            // burned and `Wait { Some(sub_idx) }` fails with
            // WrongSubmissionIndex even though the queue is otherwise fine.
            // Fall back to waiting on the most recent submission — always
            // valid — and let the surfaced validation error below gate the
            // read.
            if let Err(poll_err) = self.inner.device.poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            }) {
                if let wgpu::PollError::WrongSubmissionIndex(requested, successful) = poll_err {
                    eprintln!(
                        "[candle-wgpu] readback wait burned submission index (requested={requested}, last successful={successful}); waiting on last successful submission"
                    );
                    self.inner
                        .device
                        .poll(wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: None,
                        })
                        .map_err(|e| {
                            Error::Msg(format!("wgpu readback fallback wait failed: {e}")).bt()
                        })?;
                } else {
                    let runtime = self.surface_runtime_error();
                    return Err(Error::Msg(format!(
                        "wgpu readback poll failed: {poll_err}{}",
                        runtime
                            .as_deref()
                            .map(|m| format!("; validation error: {m}"))
                            .unwrap_or_default()
                    ))
                    .bt());
                }
            }
            let runtime_msg = self.surface_runtime_error();
            if let Some(msg) = &runtime_msg {
                // The copy submit's index was burned, so its data cannot be
                // trusted (a map callback on an idle staging buffer would fire
                // with Ok and yield garbage). Surface the real validation error
                // and let the caller's retry path re-run the readback.
                return Err(Error::Msg(format!("wgpu readback aborted: {msg}")).bt());
            }
            rx.recv()
                .map_err(Error::wrap)?
                .map_err(Error::wrap)
                .map_err(|e| {
                    Error::Msg(format!(
                        "wgpu readback map_async failed (size={size}): {e}{}",
                        runtime_msg
                            .as_deref()
                            .map(|m| format!("; validation error: {m}"))
                            .unwrap_or_default()
                    ))
                    .bt()
                })?;
            let mut data = slice.get_mapped_range().to_vec();
            data.truncate(size);
            staging.unmap();
            self.return_readback_staging(staging);
            Ok(data)
        };
        match try_read() {
            Ok(data) => {
                // GPU is drained (readback submission was last). Run the
                // recycling steps `synchronize()` would have done without
                // another blocking poll.
                self.cleanup_pending_submissions(false)?;
                self.reset_hot_rings_if_idle();
                self.flush_storage_pool_pending();
                self.prune_buffer_registry();
                Ok(data)
            }
            Err(first_err) => {
                let first_msg = first_err.to_string();
                if first_msg.contains("wgpu readback aborted") {
                    // The first read aborted because a DRAINED validation error
                    // was pending: earlier dropped commands leave STALE bytes,
                    // and a successful retry would silently return that garbage
                    // (L6.0 §2 — the single mechanism by which dropped copies
                    // became silent corruption). Propagate the real error
                    // instead of retrying; retry only transient failures
                    // (burned submission index, map hiccups) with no pending
                    // validation error.
                    return Err(first_err);
                }
                self.synchronize()?;
                let _ = self.trim_pipeline_cache();
                try_read()
            }
        }
    }

    /// Async GPU→CPU readback. Required on `wasm32` where blocking poll + `recv`
    /// deadlocks the browser/worker event loop.
    pub async fn read_buffer_async(&self, buffer: &wgpu::Buffer, size: usize) -> Result<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let copy_size = wgpu_copy_size(size);
        self.flush_active_batch("readback")?;

        let staging = self.take_readback_staging(copy_size as u64);
        let mut encoder =
            self.inner
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("candle-wgpu-readback"),
                });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, copy_size as u64);
        let sub_idx = self.inner.queue.submit([encoder.finish()]);

        // Map only the used range: a reused staging buffer may be larger than
        // this readback (copying the whole buffer would waste host work).
        let slice = staging.slice(0..copy_size as u64);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Same burned-index fallback as the sync path: wait for this copy
            // submission, but if an earlier submit failed validation, its index
            // is burned and the wait fails with WrongSubmissionIndex — fall back
            // to the most recent submission (always valid). The surfaced
            // validation error below then gates the read.
            if let Err(poll_err) = self.inner.device.poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            }) {
                if let wgpu::PollError::WrongSubmissionIndex(requested, successful) = poll_err {
                    eprintln!(
                        "[candle-wgpu] async readback wait burned submission index (requested={requested}, last successful={successful}); waiting on last successful submission"
                    );
                    self.inner
                        .device
                        .poll(wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: None,
                        })
                        .map_err(|e| {
                            Error::Msg(format!("wgpu readback fallback wait failed: {e}")).bt()
                        })?;
                } else {
                    let runtime = self.surface_runtime_error();
                    return Err(Error::Msg(format!(
                        "wgpu readback poll failed: {poll_err}{}",
                        runtime
                            .as_deref()
                            .map(|m| format!("; validation error: {m}"))
                            .unwrap_or_default()
                    ))
                    .bt());
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Wait is a no-op on WebGPU; yield to the event loop via `.await` below.
            let _ = sub_idx;
            let _ = self.inner.device.poll(wgpu::PollType::Poll);
        }
        let runtime_msg = self.surface_runtime_error();
        if let Some(msg) = &runtime_msg {
            return Err(Error::Msg(format!("wgpu readback aborted: {msg}")).bt());
        }
        rx.await
            .map_err(|_| Error::msg("wgpu readback oneshot canceled"))?
            .map_err(Error::wrap)
            .map_err(|e| {
                Error::Msg(format!(
                    "wgpu readback map_async failed (size={size}): {e}{}",
                    runtime_msg
                        .as_deref()
                        .map(|m| format!("; validation error: {m}"))
                        .unwrap_or_default()
                ))
                .bt()
            })?;
        let mut data = slice.get_mapped_range().to_vec();
        data.truncate(size);
        staging.unmap();
        self.return_readback_staging(staging);

        self.cleanup_pending_submissions(false)?;
        self.reset_hot_rings_if_idle();
        self.flush_storage_pool_pending();
        self.prune_buffer_registry();
        Ok(data)
    }

    /// Async host/GPU synchronization for WebGPU. On `wasm32` the blocking
    /// `PollType::Wait` / `wait_indefinitely` are effectively no-ops: GPU
    /// completion is only observable when the JS event loop yields so that
    /// queued `onSubmittedWorkDone` callbacks fire. Awaiting this future (from
    /// the wasm-bindgen async runtime used by the examples) yields to the
    /// event loop, which lets every in-flight submission's own
    /// `onSubmittedWorkDone` callback resolve, then drains them and only then
    /// promotes recycled buffers back into the free pool. This is what prevents
    /// both the unbounded `pending_submissions` growth (VRAM balloon) and the
    /// reuse of a still-in-flight buffer (garbage output).
    ///
    /// On native (`not(wasm32)`) this behaves exactly like [`Self::synchronize`]
    /// (blocking `wait_indefinitely`, then recycle). Callers must await this at
    /// GPU step boundaries during a wasm32 decode — a long synchronous compute
    /// chain never yields, so `onSubmittedWorkDone` never fires and buffers are
    /// neither drained nor safely recycled.
    pub async fn synchronize_async(&self) -> Result<()> {
        self.flush_active_batch("synchronize_async")?;
        #[cfg(target_arch = "wasm32")]
        {
            // Register a completion signal for ALL work submitted so far. The
            // wgpu WebGPU queue is FIFO, so an `onSubmittedWorkDone` callback
            // scheduled *now* resolves only after every prior submission
            // finishes. Awaiting the oneshot yields control back to the JS
            // event loop — without that yield the callback would never run.
            let _ = self.inner.device.poll(wgpu::PollType::Poll);
            let (tx, rx) = futures_channel::oneshot::channel();
            self.inner.queue.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            rx.await
                .map_err(|_| Error::msg("wgpu synchronize_async oneshot canceled"))?;
            // Every pending submission has now completed (FIFO). Drain them and
            // recycle their sole-owner buffers into `storage_pool_pending`.
            self.cleanup_pending_submissions(false)?;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cleanup_pending_submissions(true)?;
        }
        // Only promote recycled / dropped buffers back into the free pool after
        // completion is actually observed (safe on native via the blocking
        // drain; on wasm32 via the event-loop yield above).
        self.reset_hot_rings_if_idle();
        self.flush_storage_pool_pending();
        self.prune_buffer_registry();
        Ok(())
    }

    fn run_compute<'s>(
        &self,
        shader: impl Into<ShaderRef<'s>>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        workgroups: u32,
        label: &'static str,
    ) -> Result<()> {
        let max_per_dim = wgpu_dispatch_wg_cap(self);
        let (wg_x, wg_y) = compute_2d_workgroups(workgroups, max_per_dim);
        self.run_compute_xyz(shader, entries, bindings, (wg_x, wg_y, 1), &[], None, label)
    }

    fn run_compute_linear<'s>(
        &self,
        shader: impl Into<ShaderRef<'s>>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        total_items: u32,
        label: &'static str,
    ) -> Result<()> {
        let (wg_x, wg_y) = linear_dispatch_workgroups(self, total_items);
        self.run_compute_xyz(shader, entries, bindings, (wg_x, wg_y, 1), &[], None, label)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compute_xyz<'s>(
        &self,
        shader: impl Into<ShaderRef<'s>>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        workgroups: (u32, u32, u32),
        dynamic_offsets: &[u32],
        deferred_uniform_bytes: Option<&[u8]>,
        label: &'static str,
    ) -> Result<()> {
        self.run_compute_xyz_ex(
            shader.into(),
            entries,
            bindings,
            workgroups,
            dynamic_offsets,
            deferred_uniform_bytes,
            0,
            false,
            label,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compute_xyz_ex(
        &self,
        shader: ShaderRef<'_>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        workgroups: (u32, u32, u32),
        dynamic_offsets: &[u32],
        deferred_uniform_bytes: Option<&[u8]>,
        immediate_size: u32,
        use_immediates: bool,
        label: &'static str,
    ) -> Result<()> {
        let ShaderRef {
            source: shader,
            hash: shader_hash,
            len: shader_len,
        } = shader;
        wgpu_cpu_profile_bump(&WGPU_CPU_PROFILE_DISPATCHES);
        let entry_keys: Vec<(u32, WgpuBindingKindKey)> = entries
            .iter()
            .map(|entry| {
                let kind = match entry.ty {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset,
                        ..
                    } => {
                        let _ = has_dynamic_offset;
                        WgpuBindingKindKey::Storage { read_only }
                    }
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        ..
                    } => WgpuBindingKindKey::UniformDynamic,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        ..
                    } => WgpuBindingKindKey::Uniform,
                    _ => unreachable!("unsupported wgpu binding type for compute cache"),
                };
                (entry.binding, kind)
            })
            .collect();
        let cache_key = WgpuPipelineCacheKey {
            shader_hash,
            shader_len,
            entries: entry_keys,
            immediate_size,
        };
        let cached =
            {
                let mut cache = self
                    .inner
                    .pipeline_cache
                    .lock()
                    .map_err(|e| Error::wrap(e.to_string()))?;
                if let Some(cached) = cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let module =
                        self.inner
                            .device
                            .create_shader_module(wgpu::ShaderModuleDescriptor {
                                label: Some(label),
                                source: wgpu::ShaderSource::Wgsl(shader.into()),
                            });
                    let bind_group_layout = self.inner.device.create_bind_group_layout(
                        &wgpu::BindGroupLayoutDescriptor {
                            label: Some(label),
                            entries,
                        },
                    );
                    let pipeline_layout =
                        self.inner
                            .device
                            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                                label: Some(label),
                                bind_group_layouts: &[Some(&bind_group_layout)],
                                immediate_size,
                            });
                    let pipeline = self.inner.device.create_compute_pipeline(
                        &wgpu::ComputePipelineDescriptor {
                            label: Some(label),
                            layout: Some(&pipeline_layout),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        },
                    );
                    let cached = Arc::new(WgpuCachedPipeline {
                        bind_group_layout,
                        pipeline,
                        label,
                    });
                    cache.insert(cache_key, cached.clone());
                    cached
                }
            };
        // Elementwise path: cache bind groups by (shader, storage OIDs).
        // Dyn-uniform: storage + trailing uniform. Immediates: storage only.
        // Storage buffers are keyed by STABLE object ids, NOT addresses: a
        // freed candle Arc slot can be reused by a DIFFERENT wgpu buffer, and
        // an address-keyed stale cache hit would make the dispatch read/write
        // the WRONG buffer (observed wrong argmax/argmin indices in the wgpu
        // smoke suite under allocation churn).
        //
        // Bounded by bytes, not just entries: wgpu-core bind groups hold strong
        // references to their storage buffers, and the LRU eviction below only
        // fires at 256 entries. A naive multi-head attention pins one or two
        // multi-hundred-MB score matrices per op (triposr 604MB scores at
        // seq=3072, pi3 325MB at 1301 tokens), and a mere handful of such
        // entries exhausts a 12 GiB card before any eviction runs — the device
        // then OOMs, buffers become invalid, submit validation burns indexes
        // and the readback aborts. Keep the small hot elementwise bind groups
        // cached (that is where reuse pays) and allocate large ones per
        // dispatch instead: their buffers then release once the submission
        // completes. Threshold is the total referenced storage bytes.
        let cacheable = (use_immediates || (!dynamic_offsets.is_empty() && bindings.len() >= 3))
            && !bindings_exceed_cache_bytes(bindings);
        let bind_group = if cacheable {
            let ptrs: Vec<(usize, u64, u64)> = bindings
                .iter()
                .filter_map(|e| match &e.resource {
                    wgpu::BindingResource::Buffer(bb) => {
                        // Binding size: the logical range for storage_buffer_binding /
                        // buffer_binding_range, or the whole-buffer size for
                        // as_entire_binding (size=None). Included in the cache key so
                        // cross-size reuse never aliases a stale bind-group range.
                        let size = bb.size.map(|s| s.get()).unwrap_or_else(|| bb.buffer.size());
                        Some((self.buffer_oid(bb.buffer) as usize, bb.offset, size))
                    }
                    other => {
                        let _ = other;
                        None
                    }
                })
                .collect();
            let storage_ptrs = if use_immediates {
                ptrs.iter().map(|(o, _, _)| *o).collect::<Vec<_>>()
            } else if ptrs.len() >= 3 {
                // Last ptr is the uniform params buffer; rest are storage.
                ptrs[..ptrs.len() - 1]
                    .iter()
                    .map(|(o, _, _)| *o)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let storage_sizes = if use_immediates {
                ptrs.iter().map(|(_, _, s)| *s).collect::<Vec<_>>()
            } else if ptrs.len() >= 3 {
                ptrs[..ptrs.len() - 1]
                    .iter()
                    .map(|(_, _, s)| *s)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let storage_offsets = if use_immediates {
                ptrs.iter().map(|(_, off, _)| *off).collect::<Vec<_>>()
            } else if ptrs.len() >= 3 {
                ptrs[..ptrs.len() - 1]
                    .iter()
                    .map(|(_, off, _)| *off)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            if !storage_ptrs.is_empty() {
                let key = WgpuElemBgKey {
                    shader_hash,
                    shader_len,
                    storage_ptrs,
                    storage_sizes,
                    storage_offsets,
                };
                let mut cache = self
                    .inner
                    .elem_bg_cache
                    .lock()
                    .map_err(|e| Error::wrap(e.to_string()))?;
                let tick = self
                    .inner
                    .elem_bg_tick
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Some((bg, t)) = cache.get_mut(&key) {
                    *t = tick;
                    self.inner
                        .elem_bg_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    bg.clone()
                } else {
                    self.inner
                        .elem_bg_misses
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let bg = self
                        .inner
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some(label),
                            layout: &cached.bind_group_layout,
                            entries: bindings,
                        });
                    if cache.len() >= 256 {
                        // LRU eviction: drop the oldest quarter by tick.
                        // Collect only the u64 ticks (no key clones/sort) and
                        // retain entries newer than the cutoff.
                        let drop_n = cache.len() / 4;
                        if drop_n > 0 {
                            let mut ticks: Vec<u64> = cache.values().map(|(_, t)| *t).collect();
                            ticks.select_nth_unstable(drop_n - 1);
                            let cutoff = ticks[drop_n - 1];
                            cache.retain(|_, (_, t)| *t > cutoff);
                        }
                    }
                    cache.insert(key, (bg.clone(), tick));
                    bg
                }
            } else {
                self.inner
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &cached.bind_group_layout,
                        entries: bindings,
                    })
            }
        } else {
            self.inner
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &cached.bind_group_layout,
                    entries: bindings,
                })
        };
        let batch_limit = {
            let slot = self
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            slot.as_ref()
                .map(|batch| batch.dispatch_count + 1 > Self::max_batch_dispatches())
                .unwrap_or(false)
        };
        if batch_limit {
            self.flush_active_batch("batch_limit")?;
        }
        self.ensure_active_batch()?;
        // Always retain storage Arcs for the lifetime of the submission.
        // Skipping retain (warm path) dropped BindGroups at encode time and left
        // intermediate chain results without an Arc while GPU work was still
        // in-flight when tensors dropped early — corrupting BN broadcast chains.
        let retained_buffers = self.retain_from_bindings(bindings);
        let mut deferred_uniform = [0u8; 256];
        let deferred_uniform_len = if let Some(bytes) = deferred_uniform_bytes {
            let n = bytes.len().min(256);
            deferred_uniform[..n].copy_from_slice(&bytes[..n]);
            n as u16
        } else {
            0
        };
        {
            let mut slot = self
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let batch = slot
                .as_mut()
                .ok_or_else(|| Error::msg("wgpu active batch missing after ensure"))?;
            if !retained_buffers.is_empty() {
                Self::retain_buffers_into(batch, retained_buffers);
            }
            // BindGroup holds buffer refs until encode; CommandBuffer after.
            // Defer into one compute pass at encode/flush time — fewer
            // begin_compute_pass calls on elementwise batches.
            let buffer_keys: smallvec::SmallVec<[usize; 8]> = bindings
                .iter()
                .enumerate()
                .filter_map(
                    |(i, be)| match (&be.resource, entries.get(i).map(|e| &e.ty)) {
                        (
                            wgpu::BindingResource::Buffer(bb),
                            Some(wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { .. },
                                ..
                            }),
                        ) => Some(wgpu_buffer_key(bb.buffer)),
                        _ => None,
                    },
                )
                .collect();
            batch.pending_dispatches.push(WgpuPendingDispatch {
                pipeline: cached.clone(),
                label: cached.label,
                buffer_keys,
                bind_group,
                workgroups,
                dynamic_offsets: dynamic_offsets.iter().copied().collect(),
                deferred_uniform,
                deferred_uniform_len,
                use_immediates,
            });
            batch.dispatch_count += 1;
        }
        Ok(())
    }

    /// Elementwise hot path with `var<immediate>` params (no uniform buffer).
    #[allow(clippy::too_many_arguments)]
    fn run_compute_linear_immediates<'s>(
        &self,
        shader: impl Into<ShaderRef<'s>>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        total_items: u32,
        immediate_bytes: &[u8],
        immediate_size: u32,
        label: &'static str,
    ) -> Result<()> {
        let (wg_x, wg_y) = linear_dispatch_workgroups(self, total_items);
        self.run_compute_xyz_ex(
            shader.into(),
            entries,
            bindings,
            (wg_x, wg_y, 1),
            &[],
            Some(immediate_bytes),
            immediate_size,
            true,
            label,
        )
    }

    /// Elementwise hot path: reserve uniform slot, defer the write until encode.
    fn run_compute_linear_deferred_uniform<'s>(
        &self,
        shader: impl Into<ShaderRef<'s>>,
        entries: &[wgpu::BindGroupLayoutEntry],
        bindings: &[wgpu::BindGroupEntry<'_>],
        total_items: u32,
        uniform_bytes: &[u8],
        label: &'static str,
    ) -> Result<()> {
        let shader = shader.into();
        let slot_size = self.inner.uniform_dyn_slot;
        if uniform_bytes.len() as u64 > slot_size {
            let (buf, off) = self.write_uniform_slot(uniform_bytes)?;
            let _ = buf;
            let (wg_x, wg_y) = linear_dispatch_workgroups(self, total_items);
            return self.run_compute_xyz(
                shader,
                entries,
                bindings,
                (wg_x, wg_y, 1),
                &[off],
                None,
                label,
            );
        }
        let off = self.reserve_uniform_slot()?;
        let (wg_x, wg_y) = linear_dispatch_workgroups(self, total_items);
        self.run_compute_xyz(
            shader,
            entries,
            bindings,
            (wg_x, wg_y, 1),
            &[off],
            Some(uniform_bytes),
            label,
        )
    }
}

fn dims4(layout: &Layout) -> Result<([u32; 4], [u32; 4])> {
    if layout.dims().len() > 4 {
        crate::bail!("wgpu backend supports up to rank-4 tensors for this op")
    }
    let mut dims = [1u32; 4];
    let mut strides = [0u32; 4];
    for (idx, dim) in layout.dims().iter().rev().enumerate() {
        dims[idx] = (*dim).try_into()?;
    }
    for (idx, stride) in layout.stride().iter().rev().enumerate() {
        strides[idx] = (*stride).try_into()?;
    }
    Ok((dims, strides))
}

fn contiguous_strides(dims: [u32; 4]) -> [u32; 4] {
    [1, dims[0], dims[0] * dims[1], dims[0] * dims[1] * dims[2]]
}

fn next_power_of_two_u32(value: usize, op: &'static str) -> Result<u32> {
    value
        .checked_next_power_of_two()
        .ok_or_else(|| Error::Msg(format!("wgpu backend op {op} dimension overflow")).bt())?
        .try_into()
        .map_err(Error::wrap)
}

fn compute_2d_workgroups(total_wg: u32, max_per_dim: u32) -> (u32, u32) {
    if total_wg == 0 {
        return (1, 1);
    }
    let max = max_per_dim.clamp(1, WGPU_DISPATCH_WG_CAP);
    let mut wg_x = total_wg.min(max);
    let mut wg_y = total_wg.div_ceil(wg_x);
    if wg_y > max {
        wg_y = max;
        wg_x = total_wg.div_ceil(wg_y);
    }
    (wg_x.max(1), wg_y.max(1))
}

fn linear_dispatch_workgroups(device: &WgpuDevice, total_items: u32) -> (u32, u32) {
    let total_wg = total_items.div_ceil(WG_SIZE);
    let max_per_dim = wgpu_dispatch_wg_cap(device);
    compute_2d_workgroups(total_wg, max_per_dim)
}

fn nearest_interp_weights(in_size: usize, out_size: usize) -> Vec<f32> {
    let mut weights = vec![0f32; in_size * out_size];
    let scale = in_size as f64 / out_size as f64;
    for out_idx in 0..out_size {
        let src_idx = usize::min(in_size - 1, (out_idx as f64 * scale) as usize);
        weights[src_idx * out_size + out_idx] = 1.0;
    }
    weights
}

/// CPU-parity nearest source-index table: identical f64 math to
/// `cpu_backend::UpsampleNearest1D`/`UpsampleNearest2D`, so index selection is
/// bit-exact against the CPU reference (integer division in WGSL can diverge
/// from `(idx * scale) as usize` at exact rational boundaries, e.g. 3/2).
fn nearest_src_indices(in_size: usize, out_size: usize) -> Vec<f32> {
    let scale = in_size as f64 / out_size as f64;
    (0..out_size)
        .map(|i| usize::min(in_size - 1, (i as f64 * scale) as usize) as f32)
        .collect()
}

/// CPU-parity bilinear (idx0, idx1, weight) axis table. f64 math mirrors
/// `cpu_backend::UpsampleBilinear2D`; the weight is clamped in f64 then rounded
/// to f32 exactly as in the existing F32 hub path (`bilinear_interp_weights`).
fn bilinear_axis_table(
    in_size: usize,
    out_size: usize,
    align_corners: bool,
    scale_factor: Option<f64>,
) -> Vec<f32> {
    let scale = if align_corners {
        if out_size > 1 {
            (in_size - 1) as f64 / (out_size - 1) as f64
        } else {
            0.0
        }
    } else if let Some(scale_factor) = scale_factor {
        1.0 / scale_factor
    } else {
        in_size as f64 / out_size as f64
    };
    let mut out = Vec::with_capacity(out_size * 3);
    for o in 0..out_size {
        let src = if align_corners {
            scale * o as f64
        } else {
            scale * (o as f64 + 0.5) - 0.5
        };
        let src = src.max(0.0);
        let idx0 = src.floor() as usize;
        let idx1 = (idx0 + 1).min(in_size - 1);
        let weight = (src - idx0 as f64).clamp(0.0, 1.0) as f32;
        out.push(idx0 as f32);
        out.push(idx1 as f32);
        out.push(weight);
    }
    out
}

fn bilinear_interp_weights(
    in_size: usize,
    out_size: usize,
    align_corners: bool,
    scale_factor: Option<f64>,
) -> Vec<f32> {
    let scale = if align_corners {
        if out_size > 1 {
            (in_size - 1) as f64 / (out_size - 1) as f64
        } else {
            0.0
        }
    } else if let Some(scale_factor) = scale_factor {
        1.0 / scale_factor
    } else {
        in_size as f64 / out_size as f64
    };
    let mut weights = vec![0f32; in_size * out_size];
    for out_idx in 0..out_size {
        let src = if align_corners {
            scale * out_idx as f64
        } else {
            scale * (out_idx as f64 + 0.5) - 0.5
        };
        let src = src.max(0.0);
        let idx0 = src.floor() as usize;
        let idx1 = (idx0 + 1).min(in_size - 1);
        let weight = (src - idx0 as f64).clamp(0.0, 1.0) as f32;
        weights[idx0 * out_size + out_idx] += 1.0 - weight;
        weights[idx1 * out_size + out_idx] += weight;
    }
    weights
}

fn wgpu_kernel_dtype(dtype: DType) -> Result<candle_wgpu_kernels::DType> {
    match dtype {
        DType::F32 => Ok(candle_wgpu_kernels::DType::F32),
        DType::F16 => Ok(candle_wgpu_kernels::DType::F16),
        _ => Err(Error::UnsupportedDTypeForOp(dtype, "wgpu shader").bt()),
    }
}

/// Debug escape hatch: `CANDLE_WGPU_QUANT_NO_FOLD=1` restores the old
/// quantize->dequantize A-side round-trip passes for parity/timing probes.
fn wgpu_quant_fold_disabled() -> bool {
    std::env::var_os("CANDLE_WGPU_QUANT_NO_FOLD").is_some()
}

fn wgpu_quantized_dtype(dtype: GgmlDType) -> Result<candle_wgpu_kernels::QuantizedDType> {
    match dtype {
        GgmlDType::Q4_0 => Ok(candle_wgpu_kernels::QuantizedDType::Q4_0),
        GgmlDType::Q4_1 => Ok(candle_wgpu_kernels::QuantizedDType::Q4_1),
        GgmlDType::Q5_0 => Ok(candle_wgpu_kernels::QuantizedDType::Q5_0),
        GgmlDType::Q5_1 => Ok(candle_wgpu_kernels::QuantizedDType::Q5_1),
        GgmlDType::Q8_0 => Ok(candle_wgpu_kernels::QuantizedDType::Q8_0),
        GgmlDType::Q8_1 => Ok(candle_wgpu_kernels::QuantizedDType::Q8_1),
        GgmlDType::Q2K => Ok(candle_wgpu_kernels::QuantizedDType::Q2_K),
        GgmlDType::Q3K => Ok(candle_wgpu_kernels::QuantizedDType::Q3_K),
        GgmlDType::Q4K => Ok(candle_wgpu_kernels::QuantizedDType::Q4_K),
        GgmlDType::Q5K => Ok(candle_wgpu_kernels::QuantizedDType::Q5_K),
        GgmlDType::Q6K => Ok(candle_wgpu_kernels::QuantizedDType::Q6_K),
        GgmlDType::Q8K => Ok(candle_wgpu_kernels::QuantizedDType::Q8_K),
        other => crate::bail!("wgpu backend quantized dtype {other:?} is not supported"),
    }
}

fn dtype_cache_tag(dtype: DType) -> u8 {
    match dtype {
        DType::U8 => 0,
        DType::U32 => 1,
        DType::I16 => 2,
        DType::I32 => 3,
        DType::I64 => 4,
        DType::BF16 => 5,
        DType::F16 => 6,
        DType::F32 => 7,
        DType::F64 => 8,
        DType::F8E4M3 => 9,
        DType::F6E2M3 => 10,
        DType::F6E3M2 => 11,
        DType::F4 => 12,
        DType::F8E8M0 => 13,
    }
}

/// Cache preprocessed WGSL so elementwise batch20 does not rebuild/preprocess
/// the shader string on every dispatch (was a dominant host-path cost).
fn cached_shader_source(
    kind: u8,
    op: &str,
    dtype: DType,
    build: impl FnOnce() -> Result<String>,
) -> Result<candle_wgpu_kernels::ShaderSource> {
    use std::hash::{Hash, Hasher};
    type ShaderCacheKey = (u8, u64, u8);
    type ShaderCache = Mutex<HashMap<ShaderCacheKey, candle_wgpu_kernels::ShaderSource>>;
    static CACHE: OnceLock<ShaderCache> = OnceLock::new();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    op.hash(&mut hasher);
    let key = (kind, hasher.finish(), dtype_cache_tag(dtype));
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(s) = guard.get(&key) {
            return Ok(s.clone());
        }
    }
    let s = candle_wgpu_kernels::ShaderSource::new(build()?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, s.clone());
    }
    Ok(s)
}

/// Cache a generated WGSL source string. `cached_shader_source` already
/// keys on `(kind, op-hash, dtype)`; this wrapper just returns an owned
/// String copy for callers that pass text to preprocess/format helpers.
fn cached_wgsl_string(
    kind: u8,
    key: &str,
    dtype: DType,
    build: impl FnOnce() -> Result<String>,
) -> Result<String> {
    cached_shader_source(kind, key, dtype, build).map(|s| s.source().to_string())
}

/// Return the `var<immediate>` variant of a shader, cached per interned
/// `ShaderSource` identity (unique id) so per-dispatch rewrites/clones vanish.
fn immediate_shader_variant(
    shader: &candle_wgpu_kernels::ShaderSource,
) -> candle_wgpu_kernels::ShaderSource {
    if !shader.contains("var<uniform> params") {
        return shader.clone();
    }
    type RewriteCache = Mutex<HashMap<u64, candle_wgpu_kernels::ShaderSource>>;
    static CACHE: OnceLock<RewriteCache> = OnceLock::new();
    let key = shader.id();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(imm) = guard.get(&key) {
            return imm.clone();
        }
    }
    let imm = candle_wgpu_kernels::ShaderSource::new(rewrite_params_to_immediate(shader.as_str()));
    if let Ok(mut guard) = cache.lock() {
        guard.entry(key).or_insert_with(|| imm.clone());
    }
    imm
}

fn rewrite_params_to_immediate(source: &str) -> String {
    // Stock unary/binary templates bind params as a uniform. When IMMEDIATES is
    // available, drop group/binding and use var<immediate> (push-constant style).
    let mut out = source.to_string();
    // Match multi-line `@group(0) @binding(N)\nvar<uniform> params: Params;`
    // or single-line variants. Be careful not to leave a stray `@group(0)`.
    for binding in 0..8u32 {
        for sep in ["\n", "\r\n", " "] {
            let pattern = format!("@group(0) @binding({binding}){sep}var<uniform> params: Params;");
            if out.contains(&pattern) {
                return out.replace(&pattern, "var<immediate> params: Params;");
            }
        }
    }
    // Fallback: strip any @group/@binding lines immediately before the uniform.
    if let Some(start) = out.find("var<uniform> params: Params;") {
        let before = &out[..start];
        let line_start = before
            .rfind("@group(0)")
            .or_else(|| before.rfind("@binding"))
            .unwrap_or(start);
        out.replace_range(
            line_start..start + "var<uniform> params: Params;".len(),
            "var<immediate> params: Params;",
        );
    }
    out
}

fn unary_shader(op: &str, dtype: DType) -> Result<candle_wgpu_kernels::ShaderSource> {
    cached_shader_source(0, op, dtype, || {
        if op == "recip" {
            return Ok(custom_unary_wgsl("1.0 / x"));
        }
        if op == "erf" {
            return Ok(erf_unary_wgsl());
        }
        let op = match op {
            "abs" => candle_wgpu_kernels::UnaryOp::Abs,
            "ceil" => candle_wgpu_kernels::UnaryOp::Ceil,
            "clamp" => candle_wgpu_kernels::UnaryOp::Clamp,
            "cos" => candle_wgpu_kernels::UnaryOp::Cos,
            "elu" => candle_wgpu_kernels::UnaryOp::Elu,
            "exp" => candle_wgpu_kernels::UnaryOp::Exp,
            "floor" => candle_wgpu_kernels::UnaryOp::Floor,
            "gelu" => candle_wgpu_kernels::UnaryOp::Gelu,
            "gelu_erf" => candle_wgpu_kernels::UnaryOp::GeluErf,
            "log" => candle_wgpu_kernels::UnaryOp::Log,
            "neg" => candle_wgpu_kernels::UnaryOp::Neg,
            "relu" => candle_wgpu_kernels::UnaryOp::Relu,
            "round" => candle_wgpu_kernels::UnaryOp::Round,
            "sign" => candle_wgpu_kernels::UnaryOp::Sgn,
            "sigmoid" => candle_wgpu_kernels::UnaryOp::Sigmoid,
            "silu" => candle_wgpu_kernels::UnaryOp::Silu,
            "sin" => candle_wgpu_kernels::UnaryOp::Sin,
            "sqr" => candle_wgpu_kernels::UnaryOp::Square,
            "sqrt" => candle_wgpu_kernels::UnaryOp::Sqrt,
            "tanh" => candle_wgpu_kernels::UnaryOp::Tanh,
            _ => return Err(Error::Msg(format!("wgpu backend op {op} not implemented")).bt()),
        };
        Ok(candle_wgpu_kernels::shader(
            candle_wgpu_kernels::ShaderOp::Unary(op),
            wgpu_kernel_dtype(dtype)?,
            WG_SIZE,
        ))
    })
}

fn unary_shader_immediate(op: &str, dtype: DType) -> Result<candle_wgpu_kernels::ShaderSource> {
    cached_shader_source(2, op, dtype, || {
        let base = unary_shader(op, dtype)?;
        Ok(rewrite_params_to_immediate(base.as_str()))
    })
}

/// Native f64 elementwise binary kernel (requires SHADER_F64). Uses the same
/// BinaryParams layout as binary.wgsl so the immediate/dyn-uniform dispatch
/// paths work unchanged.
fn f64_binary_wgsl(op: &str, contig: bool) -> Result<String> {
    let expr = match op {
        "add" => "a + b",
        "sub" => "a - b",
        "mul" => "a * b",
        "div" => "a / b",
        _ => return Err(Error::Msg(format!("wgpu f64 binary op {op} not implemented")).bt()),
    };
    let index_code = if contig {
        r#"    let a = src0[params.offset_src0 + linear];
    let b = src1[params.offset_src1 + linear];"#
            .to_string()
    } else {
        r#"    var i = linear;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let a_idx = a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
                a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    let b_idx = b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
                b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
    let a = src0[params.offset_src0 + a_idx];
    let b = src1[params.offset_src1 + b_idx];"#
            .to_string()
    };
    Ok(inject_wg_size(format!(
        r#"
struct Params {{
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}};
@group(0) @binding(0) var<storage, read_write> src0: array<f64>;
@group(0) @binding(1) var<storage, read_write> src1: array<f64>;
@group(0) @binding(2) var<storage, read_write> dst: array<f64>;
@group(0) @binding(3)
var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let linear = (wid.x + wid.y * num_wg.x) * WG_SIZE + lid.x;
    if (linear >= params.ne) {{ return; }}
{index_code}
    dst[params.offset_dst + linear] = {expr};
}}
"#
    )))
}

fn binary_shader_ex(
    op: &str,
    dtype: DType,
    contig: bool,
) -> Result<candle_wgpu_kernels::ShaderSource> {
    let kind = if contig { 6u8 } else { 1u8 };
    cached_shader_source(kind, op, dtype, || {
        if dtype == DType::BF16 {
            return bf16_binary_wgsl(op);
        }
        if matches!(
            dtype,
            DType::U8 | DType::U32 | DType::I16 | DType::I32 | DType::I64
        ) {
            return custom_int_binary_wgsl(op, dtype);
        }
        if op == "maximum" || op == "minimum" {
            return match dtype {
                DType::F32 => Ok(f32_minmax_wgsl(op)),
                DType::F16 => Ok(f16_binary_wgsl(op)?.into()),
                _ => {
                    let name = if op == "maximum" {
                        "wgpu maximum"
                    } else {
                        "wgpu minimum"
                    };
                    Err(Error::UnsupportedDTypeForOp(dtype, name).bt())
                }
            };
        }
        let op = match op {
            "add" => candle_wgpu_kernels::BinaryOp::Add,
            "div" => candle_wgpu_kernels::BinaryOp::Div,
            "mul" => candle_wgpu_kernels::BinaryOp::Mul,
            "sub" => candle_wgpu_kernels::BinaryOp::Sub,
            _ => return Err(Error::Msg(format!("wgpu backend op {op} not implemented")).bt()),
        };
        Ok(candle_wgpu_kernels::shader_ex(
            candle_wgpu_kernels::ShaderOp::Binary(op),
            wgpu_kernel_dtype(dtype)?,
            WG_SIZE,
            contig,
        ))
    })
}

fn binary_shader_ex_immediate(
    op: &str,
    dtype: DType,
    contig: bool,
) -> Result<candle_wgpu_kernels::ShaderSource> {
    let kind = if contig { 7u8 } else { 3u8 };
    cached_shader_source(kind, op, dtype, || {
        let base = binary_shader_ex(op, dtype, contig)?;
        Ok(rewrite_params_to_immediate(base.as_str()))
    })
}

// Integer binary ops for the dtypes the stock binary.wgsl cannot express.
// U32 is native; U8 packs four bytes per u32 word (one thread per output
// word); I64 is emulated with lo/hi u32 word pairs and carry arithmetic.
// Generated last-dim integer reduction kernel, one invocation per output row.
// U32 is native; U8 elements are unpacked from packed bytes and the result is
// repacked four-per-word; I64 elements are lo/hi u32 word pairs with carry
// arithmetic for sum and signed compares for extrema. Argmax/argmin return a
// contiguous u32 index buffer (first index on ties, matching CPU/CUDA).
fn int_reduce_wgsl(op: ReduceOp, dtype: DType) -> Result<String> {
    let key = format!("{:?}_{}", op, dtype_cache_tag(dtype));
    cached_wgsl_string(27, &key, dtype, || int_reduce_wgsl_uncached(op, dtype))
}

fn int_reduce_wgsl_uncached(op: ReduceOp, dtype: DType) -> Result<String> {
    let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
    let want_max = matches!(op, ReduceOp::Max | ReduceOp::ArgMax);

    // All integer buffers are addressed as u32 words (U8 packed, I64 lo/hi).
    let src_decl = "@group(0) @binding(0) var<storage, read> src: array<u32>;";
    let dst_decl = "@group(0) @binding(1) var<storage, read_write> dst: array<u32>;";

    // Body computes one output element for row `r` over columns [0, kx).
    let body = match dtype {
        DType::U32 => {
            if is_arg {
                let cmp = if want_max { ">" } else { "<" };
                format!(
                    r#"
    var best = src[r * params.kx];
    var bidx: u32 = 0u;
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = src[r * params.kx + c];
        if (v {cmp} best) {{ best = v; bidx = c; }}
    }}
    dst[r] = bidx;
"#
                )
            } else {
                match op {
                    ReduceOp::Sum => r#"
    var acc: u32 = 0u;
    for (var c: u32 = 0u; c < params.kx; c = c + 1u) {
        acc = acc + src[r * params.kx + c];
    }
    dst[r] = acc;
"#
                    .to_string(),
                    _ => {
                        let cmp = if want_max { ">" } else { "<" };
                        format!(
                            r#"
    var acc = src[r * params.kx];
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = src[r * params.kx + c];
        if (v {cmp} acc) {{ acc = v; }}
    }}
    dst[r] = acc;
"#
                        )
                    }
                }
            }
        }
        DType::U8 => {
            if is_arg {
                // Source byte at logical index i: src[i/4] >> (8*(i%4)) & 0xff.
                let cmp = if want_max { ">" } else { "<" };
                format!(
                    r#"
    let bi0 = r * params.kx; var best = (src[bi0 / 4u] >> (8u * (bi0 % 4u))) & 0xffu;
    var bidx: u32 = 0u;
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let bi = r * params.kx + c; let bv = (src[bi / 4u] >> (8u * (bi % 4u))) & 0xffu;
        if (bv {cmp} best) {{ best = bv; bidx = c; }}
    }}
    dst[r] = bidx;
"#
                )
            } else {
                // Value result is one byte per row; pack four rows per output
                // word so concurrent invocations never share a destination word.
                return Ok(int_reduce_u8_packed_wgsl(want_max, op));
            }
        }
        DType::I64 => {
            if is_arg {
                let take = if want_max {
                    "(hi_v > bitcast<i32>(best_hi)) || (hi_v == bitcast<i32>(best_hi) && lo_v > best_lo)"
                } else {
                    "(hi_v < bitcast<i32>(best_hi)) || (hi_v == bitcast<i32>(best_hi) && lo_v < best_lo)"
                };
                format!(
                    r#"
    var best_lo = src[2u * (r * params.kx)];
    var best_hi = src[2u * (r * params.kx) + 1u];
    var bidx: u32 = 0u;
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let e = r * params.kx + c;
        let lo_v = src[2u * e]; let hi_v = bitcast<i32>(src[2u * e + 1u]);
        if ({take}) {{ best_lo = lo_v; best_hi = src[2u * e + 1u]; bidx = c; }}
    }}
    dst[r] = bidx;
"#
                )
            } else {
                match op {
                    ReduceOp::Sum => r#"
    var lo: u32 = 0u; var hi: u32 = 0u;
    for (var c: u32 = 0u; c < params.kx; c = c + 1u) {
        let e = r * params.kx + c;
        let a_lo = src[2u * e]; let a_hi = src[2u * e + 1u];
        let nlo = lo + a_lo;
        let carry = select(0u, 1u, nlo < lo);
        lo = nlo; hi = hi + a_hi + carry;
    }
    dst[2u * r] = lo; dst[2u * r + 1u] = hi;
"#
                    .to_string(),
                    _ => {
                        let take = if want_max {
                            "(hi_v > bitcast<i32>(acc_hi)) || (hi_v == bitcast<i32>(acc_hi) && lo_v > acc_lo)"
                        } else {
                            "(hi_v < bitcast<i32>(acc_hi)) || (hi_v == bitcast<i32>(acc_hi) && lo_v < acc_lo)"
                        };
                        format!(
                            r#"
    var acc_lo = src[2u * (r * params.kx)];
    var acc_hi = src[2u * (r * params.kx) + 1u];
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let e = r * params.kx + c;
        let lo_v = src[2u * e]; let hi_v = bitcast<i32>(src[2u * e + 1u]);
        if ({take}) {{ acc_lo = lo_v; acc_hi = src[2u * e + 1u]; }}
    }}
    dst[2u * r] = acc_lo; dst[2u * r + 1u] = acc_hi;
"#
                        )
                    }
                }
            }
        }
        DType::I32 => {
            if is_arg {
                let cmp = if want_max { ">" } else { "<" };
                format!(
                    r#"
    var best = bitcast<i32>(src[r * params.kx]);
    var bidx: u32 = 0u;
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = bitcast<i32>(src[r * params.kx + c]);
        if (v {cmp} best) {{ best = v; bidx = c; }}
    }}
    dst[r] = bidx;
"#
                )
            } else {
                match op {
                    ReduceOp::Sum => r#"
    var acc: i32 = 0;
    for (var c: u32 = 0u; c < params.kx; c = c + 1u) {
        acc = acc + bitcast<i32>(src[r * params.kx + c]);
    }
    dst[r] = bitcast<u32>(acc);
"#
                    .to_string(),
                    _ => {
                        let cmp = if want_max { ">" } else { "<" };
                        format!(
                            r#"
    var acc = bitcast<i32>(src[r * params.kx]);
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = bitcast<i32>(src[r * params.kx + c]);
        if (v {cmp} acc) {{ acc = v; }}
    }}
    dst[r] = bitcast<u32>(acc);
"#
                        )
                    }
                }
            }
        }
        other => return Err(Error::UnsupportedDTypeForOp(other, "wgpu int reduce").bt()),
    };

    Ok(format!(
        r#"
struct Params {{ rows: u32, kx: u32, }};
{src_decl}
{dst_decl}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let r = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (r >= params.rows) {{ return; }}
{body}
}}
"#
    ))
}

fn f64_reduce_wgsl(op: ReduceOp) -> Result<String> {
    let key = format!("{op:?}");
    cached_wgsl_string(28, &key, DType::F64, || f64_reduce_wgsl_uncached(op))
}

fn f64_reduce_wgsl_uncached(op: ReduceOp) -> Result<String> {
    let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
    let want_max = matches!(op, ReduceOp::Max | ReduceOp::ArgMax);

    let src_decl = "@group(0) @binding(0) var<storage, read> src: array<f64>;";

    let (dst_decl, body) = if is_arg {
        let cmp = if want_max { ">" } else { "<" };
        let dst_decl = "@group(0) @binding(1) var<storage, read_write> dst: array<u32>;";
        let body = format!(
            r#"
    var best = src[r * params.kx];
    var bidx: u32 = 0u;
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = src[r * params.kx + c];
        if (v {cmp} best) {{ best = v; bidx = c; }}
    }}
    dst[r] = bidx;
"#
        );
        (dst_decl, body)
    } else {
        let dst_decl = "@group(0) @binding(1) var<storage, read_write> dst: array<f64>;";
        let body = match op {
            ReduceOp::Sum => r#"
    var acc: f64 = 0.0;
    for (var c: u32 = 0u; c < params.kx; c = c + 1u) {
        acc = acc + src[r * params.kx + c];
    }
    dst[r] = acc;
"#
            .to_string(),
            _ => {
                let cmp = if want_max { ">" } else { "<" };
                format!(
                    r#"
    var acc = src[r * params.kx];
    for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
        let v = src[r * params.kx + c];
        if (v {cmp} acc) {{ acc = v; }}
    }}
    dst[r] = acc;
"#
                )
            }
        };
        (dst_decl, body)
    };

    Ok(format!(
        r#"
struct Params {{ rows: u32, kx: u32, }};
{src_decl}
{dst_decl}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let r = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (r >= params.rows) {{ return; }}
{body}
}}
"#
    ))
}

// U8 sum/extrema: one invocation per output WORD (four rows) so packed byte
// writes never race on a shared destination word.
fn int_reduce_u8_packed_wgsl(want_max: bool, op: ReduceOp) -> String {
    let per_row = match op {
        ReduceOp::Sum => r#"
        var acc: u32 = 0u;
        for (var c: u32 = 0u; c < params.kx; c = c + 1u) {
            let bi = rr * params.kx + c; let bv = (src[bi / 4u] >> (8u * (bi % 4u))) & 0xffu;
            acc = (acc + bv) & 0xffu;
        }
"#
        .to_string(),
        _ => {
            let cmp = if want_max { ">" } else { "<" };
            format!(
                r#"
        let bi0 = rr * params.kx; var acc = (src[bi0 / 4u] >> (8u * (bi0 % 4u))) & 0xffu;
        for (var c: u32 = 1u; c < params.kx; c = c + 1u) {{
            let bi = rr * params.kx + c; let bv = (src[bi / 4u] >> (8u * (bi % 4u))) & 0xffu;
            if (bv {cmp} acc) {{ acc = bv; }}
        }}
"#
            )
        }
    };
    format!(
        r#"
struct Params {{ rows: u32, kx: u32, }};
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let word = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = word * 4u;
    if (base >= params.rows) {{ return; }}
    var out: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {{
        let rr = base + lane;
        if (rr >= params.rows) {{ break; }}
        {per_row}
        out = out | ((acc & 0xffu) << (8u * lane));
    }}
    dst[word] = out;
}}
"#
    )
}

fn u8_gather_last_dim_wgsl() -> String {
    cached_wgsl_string(23, "gather", DType::U8, || {
        Ok(u8_gather_last_dim_wgsl_uncached())
    })
    .unwrap_or_else(|_| u8_gather_last_dim_wgsl_uncached())
}

fn u8_gather_last_dim_wgsl_uncached() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

struct Params {{
    offset_src: u32,
    offset_idx: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx0: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne0: u32,
    n_rows: u32,
    ne2: u32,
    ne3: u32,
    idx1: u32,
    idx2: u32,
}};

@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = linear * 4u;
    let ne = params.n_rows * params.ne2;
    if (base >= ne) {{
        return;
    }}

    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {{
        let logical = base + lane;
        var b = 0u;
        if (logical < ne) {{
            let left = logical / params.n_rows;
            let pos = logical - left * params.n_rows;
            let idx_pos = params.offset_idx + pos * params.stride_idx0 + left * params.stride_idx1;
            let src_col = idx[idx_pos];
            let src_pos = params.offset_src + src_col * params.stride_src1 + left * params.stride_src2;
            b = (src[src_pos / 4u] >> (8u * (src_pos % 4u))) & 0xffu;
        }}
        w = w | (b << (8u * lane));
    }}
    dst[params.offset_dst / 4u + linear] = w;
}}
"#
    )
}

/// Params for the unaligned U8 `copy2d` byte-copy shader. All scalars, so the
/// WGSL struct layout matches the C repr with no padding.
#[repr(C)]
#[derive(Clone, Copy)]
struct U8UnalignedCopy2dParams {
    elem_base: u32,
    n_bytes: u32,
    src_offset: u32,
    dst_offset: u32,
    d1: u32,
    d2: u32,
    src_stride1: u32,
    dst_stride1: u32,
}
const _: () = assert!(size_of::<U8UnalignedCopy2dParams>() <= 256);

fn u8_unaligned_copy2d_wgsl() -> String {
    format!(
        r#"
// Byte-exact U8 copy2d for regions whose offsets/size are not multiples of
// COPY_BUFFER_ALIGNMENT (4): one invocation per byte, reading the source byte
// through the u32 view and updating the destination word with atomics so
// invocations that share a destination word never clobber each other. Used by
// `copy2d`'s unaligned fallback (cat/slice_assign of U8 masks with odd piece
// lengths), where the encoder copy violates COPY_BUFFER_ALIGNMENT (silently
// dropped by wgpu validation) and the word-aligned emulated copy cannot place
// sub-word destination offsets.
struct Params {{
    elem_base: u32,
    n_bytes: u32,
    src_offset: u32,
    dst_offset: u32,
    d1: u32,
    d2: u32,
    src_stride1: u32,
    dst_stride1: u32,
}};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let j = params.elem_base + gid.x;
    if (j >= params.n_bytes) {{
        return;
    }}
    let row = j / params.d2;
    let col = j % params.d2;
    let src_byte = params.src_offset + row * params.src_stride1 + col;
    let dst_byte = params.dst_offset + row * params.dst_stride1 + col;
    let b = (src[src_byte / 4u] >> (8u * (src_byte % 4u))) & 0xffu;
    let w = dst_byte / 4u;
    let sh = 8u * (dst_byte % 4u);
    atomicAnd(&dst[w], ~(0xffu << sh));
    atomicOr(&dst[w], b << sh);
}}
"#
    )
}

fn bf16_gather_last_dim_wgsl() -> String {
    cached_wgsl_string(24, "gather", DType::BF16, || {
        Ok(bf16_gather_last_dim_wgsl_uncached())
    })
    .unwrap_or_else(|_| bf16_gather_last_dim_wgsl_uncached())
}

fn bf16_gather_last_dim_wgsl_uncached() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

struct Params {{
    offset_src: u32,
    offset_idx: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx0: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne0: u32,
    n_rows: u32,
    ne2: u32,
    ne3: u32,
    idx1: u32,
    idx2: u32,
}};

@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = linear * 2u;
    let ne = params.n_rows * params.ne2;
    if (base >= ne) {{
        return;
    }}

    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {{
        let logical = base + lane;
        var h = 0u;
        if (logical < ne) {{
            let left = logical / params.n_rows;
            let pos = logical - left * params.n_rows;
            let idx_pos = params.offset_idx + pos * params.stride_idx0 + left * params.stride_idx1;
            let src_col = idx[idx_pos];
            let src_pos = params.offset_src + src_col * params.stride_src1 + left * params.stride_src2;
            h = (src[src_pos / 2u] >> (16u * (src_pos % 2u))) & 0xffffu;
        }}
        w = w | (h << (16u * lane));
    }}
    dst[params.offset_dst / 2u + linear] = w;
}}
"#
    )
}

fn i64_gather_last_dim_wgsl() -> String {
    cached_wgsl_string(25, "gather", DType::I64, || {
        Ok(i64_gather_last_dim_wgsl_uncached())
    })
    .unwrap_or_else(|_| i64_gather_last_dim_wgsl_uncached())
}

fn i64_gather_last_dim_wgsl_uncached() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

struct Params {{
    offset_src: u32,
    offset_idx: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx0: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne0: u32,
    n_rows: u32,
    ne2: u32,
    ne3: u32,
    idx1: u32,
    idx2: u32,
}};

@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let logical = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let ne = params.n_rows * params.ne2;
    if (logical >= ne) {{
        return;
    }}

    let left = logical / params.n_rows;
    let pos = logical - left * params.n_rows;
    let idx_pos = params.offset_idx + pos * params.stride_idx0 + left * params.stride_idx1;
    let src_col = idx[idx_pos];
    let src_pos = params.offset_src + src_col * params.stride_src1 + left * params.stride_src2;
    let dst_pos = params.offset_dst + pos * params.stride_dst1 + left * params.stride_dst2;
    dst[2u * dst_pos] = src[2u * src_pos];
    dst[2u * dst_pos + 1u] = src[2u * src_pos + 1u];
}}
"#
    )
}

fn f64_gather_last_dim_wgsl() -> String {
    cached_wgsl_string(26, "gather", DType::F64, || {
        Ok(f64_gather_last_dim_wgsl_uncached())
    })
    .unwrap_or_else(|_| f64_gather_last_dim_wgsl_uncached())
}

fn f64_gather_last_dim_wgsl_uncached() -> String {
    i64_gather_last_dim_wgsl()
}

fn f64_cmp_helpers_wgsl() -> &'static str {
    r#"
fn f64_lt(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    let a_neg = (a_hi & 0x80000000u) != 0u;
    let b_neg = (b_hi & 0x80000000u) != 0u;
    if (a_neg != b_neg) {
        return a_neg;
    }
    if (a_hi == b_hi) {
        if (a_lo == b_lo) {
            return false;
        }
        return select((a_lo < b_lo), (a_lo > b_lo), a_neg);
    }
    return select((a_hi < b_hi), (a_hi > b_hi), a_neg);
}

fn f64_gt(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    return f64_lt(b_lo, b_hi, a_lo, a_hi);
}

fn f64_le(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    return !f64_lt(b_lo, b_hi, a_lo, a_hi);
}

fn f64_ge(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    return !f64_lt(a_lo, a_hi, b_lo, b_hi);
}
"#
}

fn i64_argsort_wgsl(workgroup_size: u32, asc: bool) -> String {
    let swap_compare_up = if asc { "i64_gt" } else { "i64_lt" };
    let swap_compare_down = if asc { "i64_lt" } else { "i64_gt" };
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

struct Params {{
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    src_ne0: u32,
    ne1: u32,
    ne2: u32,
    ne0: u32,
    top_k: u32,
    npr: u32,
    nrows: u32
}};

@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> shmem_idx: array<u32, {workgroup_size}>;

fn i64_lt(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {{
    let ahi = bitcast<i32>(a_hi);
    let bhi = bitcast<i32>(b_hi);
    return (ahi < bhi) || ((ahi == bhi) && (a_lo < b_lo));
}}

fn i64_gt(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {{
    let ahi = bitcast<i32>(a_hi);
    let bhi = bitcast<i32>(b_hi);
    return (ahi > bhi) || ((ahi == bhi) && (a_lo > b_lo));
}}

fn should_swap_up(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_oob = a_idx >= params.src_ne0;
    let b_oob = b_idx >= params.src_ne0;
    if (a_oob) {{
        return !b_oob;
    }}
    if (b_oob) {{
        return false;
    }}
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        // CPU sort_by stability: smaller original index first (ties do not
        // flip with ORDER).
        return a_idx > b_idx;
    }}
    return {swap_compare_up}(a_lo, a_hi, b_lo, b_hi);
}}

fn should_swap_down(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_oob = a_idx >= params.src_ne0;
    let b_oob = b_idx >= params.src_ne0;
    if (a_oob) {{
        return false;
    }}
    if (b_oob) {{
        return true;
    }}
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        return a_idx < b_idx;
    }}
    return {swap_compare_down}(a_lo, a_hi, b_lo, b_hi);
}}

@compute @workgroup_size({workgroup_size})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let linear = wid.x + wid.y * num_wg.x;
    if (linear >= params.npr * params.nrows) {{
        return;
    }}
    let tile = linear % params.npr;
    var row = linear / params.npr;
    let i3 = row / (params.ne2 * params.ne1);
    row = row % (params.ne2 * params.ne1);
    let i2 = row / params.ne1;
    let i1 = row % params.ne1;

    let row_base = params.offset_src +
        i1 * params.stride_src1 +
        i2 * params.stride_src2 +
        i3 * params.stride_src3;

    let tile_base = tile * {workgroup_size}u;
    let idx = tile_base + lid.x;
    shmem_idx[lid.x] = select(params.src_ne0, idx, idx < params.src_ne0);
    workgroupBarrier();

    var k = 2u;
    while (k <= {workgroup_size}u) {{
        var j = k >> 1;
        while (j > 0) {{
            let ixj = lid.x ^ j;
            if (ixj > lid.x) {{
                let dir_up = (lid.x & k) == 0;
                let a_idx = shmem_idx[lid.x];
                let b_idx = shmem_idx[ixj];
                let should_swap = select(
                    should_swap_down(a_idx, b_idx, row_base),
                    should_swap_up(a_idx, b_idx, row_base),
                    dir_up);
                if (should_swap) {{
                    shmem_idx[lid.x] = b_idx;
                    shmem_idx[ixj] = a_idx;
                }}
            }}
            workgroupBarrier();
            j >>= 1;
        }}
        k <<= 1;
    }}

    let out_idx = tile * params.top_k + lid.x;
    if (out_idx < params.ne0 && lid.x < params.top_k) {{
        let row_dst = params.offset_dst +
            i1 * params.stride_dst1 +
            i2 * params.stride_dst2 +
            i3 * params.stride_dst3;
        dst[row_dst + out_idx] = shmem_idx[lid.x];
    }}
}}
"#
    )
}

fn f64_argsort_wgsl(workgroup_size: u32, asc: bool) -> String {
    let swap_compare_up = if asc { "f64_gt" } else { "f64_lt" };
    let swap_compare_down = if asc { "f64_lt" } else { "f64_gt" };
    let cmp_helpers = f64_cmp_helpers_wgsl();
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

struct Params {{
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    src_ne0: u32,
    ne1: u32,
    ne2: u32,
    ne0: u32,
    top_k: u32,
    npr: u32,
    nrows: u32
}};

@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> shmem_idx: array<u32, {workgroup_size}>;

{cmp_helpers}

fn should_swap_up(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_oob = a_idx >= params.src_ne0;
    let b_oob = b_idx >= params.src_ne0;
    if (a_oob) {{
        return !b_oob;
    }}
    if (b_oob) {{
        return false;
    }}
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        // CPU sort_by stability: smaller original index first (ties do not
        // flip with ORDER).
        return a_idx > b_idx;
    }}
    return {swap_compare_up}(a_lo, a_hi, b_lo, b_hi);
}}

fn should_swap_down(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_oob = a_idx >= params.src_ne0;
    let b_oob = b_idx >= params.src_ne0;
    if (a_oob) {{
        return false;
    }}
    if (b_oob) {{
        return true;
    }}
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        return a_idx < b_idx;
    }}
    return {swap_compare_down}(a_lo, a_hi, b_lo, b_hi);
}}

@compute @workgroup_size({workgroup_size})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let linear = wid.x + wid.y * num_wg.x;
    if (linear >= params.npr * params.nrows) {{
        return;
    }}
    let tile = linear % params.npr;
    var row = linear / params.npr;
    let i3 = row / (params.ne2 * params.ne1);
    row = row % (params.ne2 * params.ne1);
    let i2 = row / params.ne1;
    let i1 = row % params.ne1;

    let row_base = params.offset_src +
        i1 * params.stride_src1 +
        i2 * params.stride_src2 +
        i3 * params.stride_src3;

    let tile_base = tile * {workgroup_size}u;
    let idx = tile_base + lid.x;
    shmem_idx[lid.x] = select(params.src_ne0, idx, idx < params.src_ne0);
    workgroupBarrier();

    var k = 2u;
    while (k <= {workgroup_size}u) {{
        var j = k >> 1;
        while (j > 0) {{
            let ixj = lid.x ^ j;
            if (ixj > lid.x) {{
                let dir_up = (lid.x & k) == 0;
                let a_idx = shmem_idx[lid.x];
                let b_idx = shmem_idx[ixj];
                let should_swap = select(
                    should_swap_down(a_idx, b_idx, row_base),
                    should_swap_up(a_idx, b_idx, row_base),
                    dir_up);
                if (should_swap) {{
                    shmem_idx[lid.x] = b_idx;
                    shmem_idx[ixj] = a_idx;
                }}
            }}
            workgroupBarrier();
            j >>= 1;
        }}
        k <<= 1;
    }}

    let out_idx = tile * params.top_k + lid.x;
    if (out_idx < params.ne0 && lid.x < params.top_k) {{
        let row_dst = params.offset_dst +
            i1 * params.stride_dst1 +
            i2 * params.stride_dst2 +
            i3 * params.stride_dst3;
        dst[row_dst + out_idx] = shmem_idx[lid.x];
    }}
}}
"#
    )
}

fn i64_argsort_merge_wgsl(asc: bool) -> String {
    let cmp = if asc { "i64_le" } else { "i64_ge" };
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> idx_out: array<u32>;

struct Params {{
    offset_src: u32,
    offset_in: u32,
    offset_out: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_idx3: u32,
    stride_out1: u32,
    stride_out2: u32,
    stride_out3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    top_k: u32,
    len: u32,
    nm: u32,
    nrows: u32
}};

@group(0) @binding(3) var<uniform> params: Params;

fn i64_lt(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {{
    let ahi = bitcast<i32>(a_hi);
    let bhi = bitcast<i32>(b_hi);
    return (ahi < bhi) || ((ahi == bhi) && (a_lo < b_lo));
}}

fn i64_le(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {{
    return i64_lt(a_lo, a_hi, b_lo, b_hi) || ((a_lo == b_lo) && (a_hi == b_hi));
}}

fn i64_ge(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {{
    return !i64_lt(a_lo, a_hi, b_lo, b_hi);
}}

fn take_left(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        // Tie comparator does not flip with ORDER: smaller original index
        // ends first in both directions (CPU sort_by stability).
        return a_idx <= b_idx;
    }}
    return {cmp}(a_lo, a_hi, b_lo, b_hi);
}}

@compute @workgroup_size({WG_SIZE})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let linear = wid.x + wid.y * num_wg.x;
    if (linear >= params.nm * params.nrows) {{
        return;
    }}

    let start = (linear % params.nm) * params.len * 2u;
    let len0 = min(params.len, params.ne0 - start);
    let rem1 = select(0u, params.ne0 - (start + params.len), params.ne0 > (start + params.len));
    let len1 = min(params.len, rem1);
    let total = len0 + len1;
    let chunk = (total + {WG_SIZE}u - 1u) / {WG_SIZE}u;
    let k0 = lid.x * chunk;
    let k1 = min(min(k0 + chunk, total), params.top_k);
    if (k0 >= params.top_k || k0 >= total) {{
        return;
    }}

    var row = linear / params.nm;
    let i3 = row / (params.ne2 * params.ne1);
    row = row % (params.ne2 * params.ne1);
    let i2 = row / params.ne1;
    let i1 = row % params.ne1;

    let row_src = params.offset_src +
        i1 * params.stride_src1 +
        i2 * params.stride_src2 +
        i3 * params.stride_src3;

    let row_in = params.offset_in +
        i1 * params.stride_idx1 +
        i2 * params.stride_idx2 +
        i3 * params.stride_idx3;

    let row_out = params.offset_out +
        i1 * params.stride_out1 +
        i2 * params.stride_out2 +
        i3 * params.stride_out3;

    var low: u32 = select(0u, k0 - len1, k0 > len1);
    var high: u32 = min(k0, len0);

    while (low < high) {{
        let mid = (low + high) >> 1u;
        let idx0 = idx_in[row_in + start + mid];
        let idx1 = idx_in[row_in + start + params.len + (k0 - mid - 1u)];
        if (take_left(idx0, idx1, row_src)) {{
            low = mid + 1u;
        }} else {{
            high = mid;
        }}
    }}

    var i = low;
    var j = k0 - i;
    var k = k0;
    while (k < k1) {{
        var take_l = false;
        if (i >= len0) {{
            take_l = false;
        }} else if (j >= len1) {{
            take_l = true;
        }} else {{
            let idx0 = idx_in[row_in + start + i];
            let idx1 = idx_in[row_in + start + params.len + j];
            take_l = take_left(idx0, idx1, row_src);
        }}

        let out_idx = select(
            idx_in[row_in + start + params.len + j],
            idx_in[row_in + start + i],
            take_l);
        idx_out[row_out + start + k] = out_idx;
        i = select(i, i + 1u, take_l);
        j = select(j + 1u, j, take_l);
        k += 1u;
    }}
}}
"#
    )
}

fn f64_argsort_merge_wgsl(asc: bool) -> String {
    let cmp = if asc { "f64_le" } else { "f64_ge" };
    let cmp_helpers = f64_cmp_helpers_wgsl();
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> idx_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> idx_out: array<u32>;

struct Params {{
    offset_src: u32,
    offset_in: u32,
    offset_out: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_idx1: u32,
    stride_idx2: u32,
    stride_idx3: u32,
    stride_out1: u32,
    stride_out2: u32,
    stride_out3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    top_k: u32,
    len: u32,
    nm: u32,
    nrows: u32
}};

@group(0) @binding(3) var<uniform> params: Params;

{cmp_helpers}

fn take_left(a_idx: u32, b_idx: u32, row_base: u32) -> bool {{
    let a_pos = row_base + a_idx;
    let b_pos = row_base + b_idx;
    let a_lo = src[2u * a_pos];
    let a_hi = src[2u * a_pos + 1u];
    let b_lo = src[2u * b_pos];
    let b_hi = src[2u * b_pos + 1u];
    if (a_lo == b_lo && a_hi == b_hi) {{
        // Tie comparator does not flip with ORDER: smaller original index
        // ends first in both directions (CPU sort_by stability).
        return a_idx <= b_idx;
    }}
    return {cmp}(a_lo, a_hi, b_lo, b_hi);
}}

@compute @workgroup_size({WG_SIZE})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let linear = wid.x + wid.y * num_wg.x;
    if (linear >= params.nm * params.nrows) {{
        return;
    }}

    let start = (linear % params.nm) * params.len * 2u;
    let len0 = min(params.len, params.ne0 - start);
    let rem1 = select(0u, params.ne0 - (start + params.len), params.ne0 > (start + params.len));
    let len1 = min(params.len, rem1);
    let total = len0 + len1;
    let chunk = (total + {WG_SIZE}u - 1u) / {WG_SIZE}u;
    let k0 = lid.x * chunk;
    let k1 = min(min(k0 + chunk, total), params.top_k);
    if (k0 >= params.top_k || k0 >= total) {{
        return;
    }}

    var row = linear / params.nm;
    let i3 = row / (params.ne2 * params.ne1);
    row = row % (params.ne2 * params.ne1);
    let i2 = row / params.ne1;
    let i1 = row % params.ne1;

    let row_src = params.offset_src +
        i1 * params.stride_src1 +
        i2 * params.stride_src2 +
        i3 * params.stride_src3;

    let row_in = params.offset_in +
        i1 * params.stride_idx1 +
        i2 * params.stride_idx2 +
        i3 * params.stride_idx3;

    let row_out = params.offset_out +
        i1 * params.stride_out1 +
        i2 * params.stride_out2 +
        i3 * params.stride_out3;

    var low: u32 = select(0u, k0 - len1, k0 > len1);
    var high: u32 = min(k0, len0);

    while (low < high) {{
        let mid = (low + high) >> 1u;
        let idx0 = idx_in[row_in + start + mid];
        let idx1 = idx_in[row_in + start + params.len + (k0 - mid - 1u)];
        if (take_left(idx0, idx1, row_src)) {{
            low = mid + 1u;
        }} else {{
            high = mid;
        }}
    }}

    var i = low;
    var j = k0 - i;
    var k = k0;
    while (k < k1) {{
        var take_l = false;
        if (i >= len0) {{
            take_l = false;
        }} else if (j >= len1) {{
            take_l = true;
        }} else {{
            let idx0 = idx_in[row_in + start + i];
            let idx1 = idx_in[row_in + start + params.len + j];
            take_l = take_left(idx0, idx1, row_src);
        }}

        let out_idx = select(
            idx_in[row_in + start + params.len + j],
            idx_in[row_in + start + i],
            take_l);
        idx_out[row_out + start + k] = out_idx;
        i = select(i, i + 1u, take_l);
        j = select(j + 1u, j, take_l);
        k += 1u;
    }}
}}
"#
    )
}

fn custom_int_binary_wgsl(op: &str, dtype: DType) -> Result<String> {
    const I64_WGSL_HELPERS: &str = r#"
fn u64_shl1_or(lo: u32, hi: u32, bit: u32) -> vec2<u32> {
    return vec2((lo << 1u) | bit, (hi << 1u) | (lo >> 31u));
}
fn u64_sub(lo_a: u32, hi_a: u32, lo_b: u32, hi_b: u32) -> vec2<u32> {
    let lo = lo_a - lo_b;
    let borrow = select(0u, 1u, lo_a < lo_b);
    let hi = hi_a - hi_b - borrow;
    return vec2(lo, hi);
}
fn u64_ge(lo_a: u32, hi_a: u32, lo_b: u32, hi_b: u32) -> bool {
    if (hi_a != hi_b) { return hi_a > hi_b; }
    return lo_a >= lo_b;
}
fn u64_neg(lo: u32, hi: u32) -> vec2<u32> {
    let lo_n = 0u - lo;
    let borrow = select(0u, 1u, lo != 0u);
    let hi_n = 0u - hi - borrow;
    return vec2(lo_n, hi_n);
}
fn u64_abs(lo: u32, hi: u32) -> vec2<u32> {
    if (bitcast<i32>(hi) < 0) { return u64_neg(lo, hi); }
    return vec2(lo, hi);
}
fn u64_div_unsigned(n_lo: u32, n_hi: u32, d_lo: u32, d_hi: u32) -> vec2<u32> {
    if (d_lo == 0u && d_hi == 0u) { return vec2(0u, 0u); }
    var r_lo = 0u;
    var r_hi = 0u;
    var q_lo = 0u;
    var q_hi = 0u;
    for (var i: i32 = 63; i >= 0; i = i - 1) {
        let bit = select((n_lo >> u32(i)) & 1u, (n_hi >> u32(i - 32)) & 1u, i >= 32);
        let shifted = u64_shl1_or(r_lo, r_hi, bit);
        r_lo = shifted.x;
        r_hi = shifted.y;
        if (u64_ge(r_lo, r_hi, d_lo, d_hi)) {
            let sub = u64_sub(r_lo, r_hi, d_lo, d_hi);
            r_lo = sub.x;
            r_hi = sub.y;
            if (i < 32) {
                q_lo = q_lo | (1u << u32(i));
            } else {
                q_hi = q_hi | (1u << u32(i - 32));
            }
        }
    }
    return vec2(q_lo, q_hi);
}
fn i64_div_trunc(lo_a: u32, hi_a: u32, lo_b: u32, hi_b: u32) -> vec2<u32> {
    if (lo_b == 0u && hi_b == 0u) { return vec2(0u, 0u); }
    let neg_a = bitcast<i32>(hi_a) < 0;
    let neg_b = bitcast<i32>(hi_b) < 0;
    let aa = u64_abs(lo_a, hi_a);
    let bb = u64_abs(lo_b, hi_b);
    var q = u64_div_unsigned(aa.x, aa.y, bb.x, bb.y);
    if (neg_a != neg_b) { q = u64_neg(q.x, q.y); }
    return q;
}
"#;
    let indexing = r#"
fn src0_index(_i: u32) -> u32 {
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    return a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
           a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
}

fn src1_index(_i: u32) -> u32 {
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    return b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
           b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
}
"#;
    let params_struct = r#"
struct Params {
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
@group(0) @binding(1) var<storage, read_write> src1: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
"#;
    let main = match dtype {
        DType::U32 => {
            let expr = match op {
                "add" => "a + b",
                "sub" => "a - b",
                "mul" => "a * b",
                "div" => "select(a / max(b, 1u), 0u, b == 0u)",
                "maximum" => "max(a, b)",
                "minimum" => "min(a, b)",
                _ => return Err(unsupported("binary int op")),
            };
            format!(
                r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let a = src0[params.offset_src0 + src0_index(linear)];
    let b = src1[params.offset_src1 + src1_index(linear)];
    dst[params.offset_dst + linear] = {expr};
}}"#
            )
        }
        DType::U8 => {
            let expr = match op {
                "add" => "(a + b) & 0xffu",
                "sub" => "(a - b) & 0xffu",
                "mul" => "(a * b) & 0xffu",
                "div" => "select(a / max(b, 1u), 0u, b == 0u)",
                "maximum" => "max(a, b)",
                "minimum" => "min(a, b)",
                _ => return Err(unsupported("binary int op")),
            };
            format!(
                r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = linear * 4u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.ne) {{ break; }}
        let ea = params.offset_src0 + src0_index(idx);
        let a = (src0[ea / 4u] >> (8u * (ea % 4u))) & 0xffu;
        let eb = params.offset_src1 + src1_index(idx);
        let b = (src1[eb / 4u] >> (8u * (eb % 4u))) & 0xffu;
        let r = ({expr}) & 0xffu;
        w = w | (r << (8u * lane));
    }}
    dst[params.offset_dst / 4u + linear] = w;
}}"#
            )
        }
        DType::I16 => {
            let expr = match op {
                "add" => "a + b",
                "sub" => "a - b",
                "mul" => "a * b",
                "div" => "select(a / select(b, 1, b == 0), 0, b == 0)",
                "maximum" => "max(a, b)",
                "minimum" => "min(a, b)",
                _ => return Err(unsupported("binary int op")),
            };
            format!(
                r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = linear * 2u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.ne) {{ break; }}
        let ea = params.offset_src0 + src0_index(idx);
        let ua = (src0[ea / 2u] >> (16u * (ea % 2u))) & 0xffffu;
        let a = select(i32(ua), i32(ua) - 65536, (ua & 0x8000u) != 0u);
        let eb = params.offset_src1 + src1_index(idx);
        let ub = (src1[eb / 2u] >> (16u * (eb % 2u))) & 0xffffu;
        let b = select(i32(ub), i32(ub) - 65536, (ub & 0x8000u) != 0u);
        let r = {expr};
        w = w | ((u32(r) & 0xffffu) << (16u * lane));
    }}
    dst[params.offset_dst / 2u + linear] = w;
}}"#
            )
        }
        DType::I64 => {
            let compute = match op {
                "add" => {
                    r#"
    let lo = a_lo + b_lo;
    let carry = select(0u, 1u, lo < a_lo);
    let hi = a_hi + b_hi + carry;
"#
                }
                "sub" => {
                    r#"
    let lo = a_lo - b_lo;
    let borrow = select(0u, 1u, a_lo < b_lo);
    let hi = a_hi - b_hi - borrow;
"#
                }
                "mul" => {
                    // 64-bit low product from 32-bit limbs: hi limb cross
                    // products only contribute to the high word.
                    r#"
    let a0 = a_lo & 0xffffu; let a1 = a_lo >> 16u;
    let b0 = b_lo & 0xffffu; let b1 = b_lo >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + p10;
    let mid_carry = select(0u, 0x10000u, mid < p01);
    let lo = p00 + (mid << 16u);
    let lo_carry = select(0u, 1u, lo < p00);
    let hi = p11 + (mid >> 16u) + mid_carry + lo_carry + a_lo * b_hi + a_hi * b_lo;
"#
                }
                "div" => {
                    r#"
    let q = i64_div_trunc(a_lo, a_hi, b_lo, b_hi);
    let lo = q.x;
    let hi = q.y;
"#
                }
                "maximum" | "minimum" => {
                    let pick_a = if op == "maximum" { "a_gt_b" } else { "!a_gt_b" };
                    return Ok(format!(
                        r#"{params_struct}
{indexing}
@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let ea = params.offset_src0 + src0_index(linear);
    let a_lo = src0[2u * ea]; let a_hi = src0[2u * ea + 1u];
    let eb = params.offset_src1 + src1_index(linear);
    let b_lo = src1[2u * eb]; let b_hi = src1[2u * eb + 1u];
    let a_gt_b = (bitcast<i32>(a_hi) > bitcast<i32>(b_hi)) || ((a_hi == b_hi) && (a_lo > b_lo));
    let lo = select(b_lo, a_lo, {pick_a});
    let hi = select(b_hi, a_hi, {pick_a});
    let d = params.offset_dst + linear;
    dst[2u * d] = lo;
    dst[2u * d + 1u] = hi;
}}
"#
                    ));
                }
                _ => return Err(unsupported("binary int op")),
            };
            format!(
                r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let ea = params.offset_src0 + src0_index(linear);
    let a_lo = src0[2u * ea]; let a_hi = src0[2u * ea + 1u];
    let eb = params.offset_src1 + src1_index(linear);
    let b_lo = src1[2u * eb]; let b_hi = src1[2u * eb + 1u];
    {compute}
    let d = params.offset_dst + linear;
    dst[2u * d] = lo;
    dst[2u * d + 1u] = hi;
}}"#
            )
        }
        DType::I32 => {
            let expr = match op {
                "add" => "a + b",
                "sub" => "a - b",
                "mul" => "a * b",
                "div" => "select(a / select(b, 1, b == 0), 0, b == 0)",
                "maximum" => "max(a, b)",
                "minimum" => "min(a, b)",
                _ => return Err(unsupported("binary int op")),
            };
            format!(
                r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let a = bitcast<i32>(src0[params.offset_src0 + src0_index(linear)]);
    let b = bitcast<i32>(src1[params.offset_src1 + src1_index(linear)]);
    dst[params.offset_dst + linear] = bitcast<u32>({expr});
}}"#
            )
        }
        other => return Err(Error::UnsupportedDTypeForOp(other, "wgpu binary int").bt()),
    };
    let helpers = if dtype == DType::I64 {
        I64_WGSL_HELPERS
    } else {
        ""
    };
    Ok(format!("{params_struct}\n{helpers}\n{indexing}\n{main}\n"))
}

fn copy_shader(src: DType, dst: DType) -> Result<String> {
    let key = format!("{}->{}", dtype_cache_tag(src), dtype_cache_tag(dst));
    cached_wgsl_string(20, &key, dst, || copy_shader_uncached(src, dst))
}

fn copy_shader_uncached(src: DType, dst: DType) -> Result<String> {
    let defines: &[&str] = match (src, dst) {
        (DType::F32, DType::F32) => &["SRC_F32", "DST_F32"],
        (DType::F32, DType::F16) => &["SRC_F32", "DST_F16", "F32_TO_F16_EXACT"],
        (DType::F32, DType::I32) => &["SRC_F32", "DST_I32", "FLOAT_TO_INT_SAT_I32"],
        (DType::F32, DType::U32) => &["SRC_F32", "DST_U32", "FLOAT_TO_INT_SAT_U32"],
        (DType::F16, DType::F32) => &["SRC_F16", "DST_F32"],
        (DType::F16, DType::F16) => &["SRC_F16", "DST_F16"],
        (DType::F16, DType::I32) => &["SRC_F16", "DST_I32", "FLOAT_TO_INT_SAT_I32"],
        (DType::F16, DType::U32) => &["SRC_F16", "DST_U32", "FLOAT_TO_INT_SAT_U32"],
        (DType::U32, DType::F32) => &["SRC_U32", "DST_F32"],
        (DType::U32, DType::F16) => &["SRC_U32", "DST_F16"],
        (DType::U32, DType::I32) => &["SRC_U32", "DST_I32"],
        (DType::U32, DType::U32) => &["SRC_U32", "DST_U32"],
        (DType::I32, DType::F32) => &["SRC_I32", "DST_F32"],
        (DType::I32, DType::F16) => &["SRC_I32", "DST_F16"],
        (DType::I32, DType::I32) => &["SRC_I32", "DST_I32"],
        (DType::I32, DType::U32) => &["SRC_I32", "DST_U32"],
        _ => return Err(unsupported("to_dtype")),
    };
    let source = candle_wgpu_kernels::get("cpy.wgsl")
        .ok_or_else(|| Error::Msg("wgpu shader cpy.wgsl not embedded".into()).bt())?
        .source()
        .replace("WG_SIZE", &WG_SIZE.to_string());
    let mut out = String::new();
    let mut active = true;
    let mut branch_taken = false;
    let mut replacements: Vec<(&str, &str)> = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed == "enable f16;" {
            if defines.iter().any(|d| d.ends_with("F16")) {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if let Some(name) = trimmed.strip_prefix("#ifdef ") {
            active = defines.iter().any(|d| d == &name.trim());
            branch_taken = active;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#elif defined(") {
            let name = rest.trim_end_matches(')').trim();
            active = !branch_taken && defines.iter().any(|d| d == &name);
            branch_taken |= active;
            continue;
        }
        if trimmed == "#else" {
            active = !branch_taken;
            branch_taken = true;
            continue;
        }
        if trimmed == "#endif" {
            active = true;
            branch_taken = false;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#define ") {
            if active {
                let mut parts = rest.split_whitespace();
                if let (Some(name), Some(value)) = (parts.next(), parts.next()) {
                    replacements.push((name, value));
                }
            }
            continue;
        }
        if active {
            let mut expanded = line.to_string();
            for (name, value) in &replacements {
                expanded = expanded.replace(name, value);
            }
            out.push_str(&expanded);
            out.push('\n');
        }
    }
    Ok(out)
}

#[allow(clippy::manual_contains, clippy::op_ref)]
fn f8e4m3_cast_shader(decode: bool) -> Result<String> {
    let key = if decode { "decode" } else { "encode" };
    cached_wgsl_string(29, key, DType::F8E4M3, || {
        f8e4m3_cast_shader_uncached(decode)
    })
}

fn f8e4m3_cast_shader_uncached(decode: bool) -> Result<String> {
    let source = candle_wgpu_kernels::get("f8e4m3.wgsl")
        .ok_or_else(|| Error::Msg("wgpu shader f8e4m3.wgsl not embedded".into()).bt())?
        .source()
        .replace("WG_SIZE", &WG_SIZE.to_string());
    let defines = if decode {
        vec!["DECODE".to_string()]
    } else {
        vec!["ENCODE".to_string()]
    };
    let mut out = String::new();
    let mut active = true;
    let mut branch_taken = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed.strip_prefix("#ifdef ") {
            active = defines.iter().any(|d| d == &name.trim());
            branch_taken = active;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#elif defined(") {
            let name = rest.trim_end_matches(')').trim();
            active = !branch_taken && defines.iter().any(|d| d == &name);
            branch_taken |= active;
            continue;
        }
        if trimmed == "#endif" {
            active = true;
            branch_taken = false;
            continue;
        }
        if active {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

// CPU `Minimum`/`Maximum` use `if v1 > v2 { v2 } else { v1 }` (and `<` for
// max): the first operand wins on NaN or equality (including signed zeros),
// and the selected operand's raw bits are returned unchanged. A bare
// `select(a, b, a < b)` is pattern-matched to a hardware min/max by some
// drivers (observed on the RTX 3060 Vulkan driver), which returns the non-NaN
// operand instead. FP comparisons also flush subnormal operands to zero on
// both test adapters (Vulkan DAZ/FTZ), and on the RTX 3060 even a subnormal
// f32 bitcast compares as zero, so min/max operate on raw `u32` storage words
// and compare via an order-preserving sign-magnitude -> unsigned key map,
// detecting NaN from the bits (ordered `v != v` is unreliable too).
const NAN_FIRST_F32_BITS_WGSL_HELPERS: &str = r#"
fn nan_first_f32_bits_is_nan(bits: u32) -> bool {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}
fn nan_first_f32_bits_order_key(bits: u32) -> u32 {
    if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
    if ((bits & 0x80000000u) != 0u) { return ~bits; }
    return bits ^ 0x80000000u;
}
fn nan_first_f32_bits_max(a: u32, b: u32) -> u32 {
    if (nan_first_f32_bits_is_nan(a) || nan_first_f32_bits_is_nan(b)) { return a; }
    if (nan_first_f32_bits_order_key(a) < nan_first_f32_bits_order_key(b)) { return b; }
    return a;
}
fn nan_first_f32_bits_min(a: u32, b: u32) -> u32 {
    if (nan_first_f32_bits_is_nan(a) || nan_first_f32_bits_is_nan(b)) { return a; }
    if (nan_first_f32_bits_order_key(a) > nan_first_f32_bits_order_key(b)) { return b; }
    return a;
}
"#;

// Raw 16-bit float min/max helpers for packed u16 BF16/F16 lanes. Operate on
// the lane bits directly so subnormals compare exactly and the selected
// operand's raw pattern (including signaling-NaN payloads) is stored without
// round-trip quieting through the shared f32 -> f16/bf16 encoders.
const NAN_FIRST_BF16_BITS_WGSL_HELPERS: &str = r#"
fn nan_first_bf16_bits_is_nan(bits: u32) -> bool {
    return (bits & 0x7fffu) > 0x7f80u;
}
fn nan_first_bf16_bits_order_key(bits: u32) -> u32 {
    if ((bits & 0x7fffu) == 0u) { return 0x8000u; }
    if ((bits & 0x8000u) != 0u) { return (~bits) & 0xffffu; }
    return (bits ^ 0x8000u) & 0xffffu;
}
fn nan_first_bf16_bits_max(a: u32, b: u32) -> u32 {
    if (nan_first_bf16_bits_is_nan(a) || nan_first_bf16_bits_is_nan(b)) { return a & 0xffffu; }
    if (nan_first_bf16_bits_order_key(a) < nan_first_bf16_bits_order_key(b)) { return b & 0xffffu; }
    return a & 0xffffu;
}
fn nan_first_bf16_bits_min(a: u32, b: u32) -> u32 {
    if (nan_first_bf16_bits_is_nan(a) || nan_first_bf16_bits_is_nan(b)) { return a & 0xffffu; }
    if (nan_first_bf16_bits_order_key(a) > nan_first_bf16_bits_order_key(b)) { return b & 0xffffu; }
    return a & 0xffffu;
}
"#;

const NAN_FIRST_F16_BITS_WGSL_HELPERS: &str = r#"
fn nan_first_f16_bits_is_nan(bits: u32) -> bool {
    return (bits & 0x7fffu) > 0x7c00u;
}
fn nan_first_f16_bits_order_key(bits: u32) -> u32 {
    if ((bits & 0x7fffu) == 0u) { return 0x8000u; }
    if ((bits & 0x8000u) != 0u) { return (~bits) & 0xffffu; }
    return (bits ^ 0x8000u) & 0xffffu;
}
fn nan_first_f16_bits_max(a: u32, b: u32) -> u32 {
    if (nan_first_f16_bits_is_nan(a) || nan_first_f16_bits_is_nan(b)) { return a & 0xffffu; }
    if (nan_first_f16_bits_order_key(a) < nan_first_f16_bits_order_key(b)) { return b & 0xffffu; }
    return a & 0xffffu;
}
fn nan_first_f16_bits_min(a: u32, b: u32) -> u32 {
    if (nan_first_f16_bits_is_nan(a) || nan_first_f16_bits_is_nan(b)) { return a & 0xffffu; }
    if (nan_first_f16_bits_order_key(a) > nan_first_f16_bits_order_key(b)) { return b & 0xffffu; }
    return a & 0xffffu;
}
"#;

fn bf16_binary_wgsl(op: &str) -> Result<String> {
    let minmax = match op {
        "maximum" => Some("nan_first_bf16_bits_max"),
        "minimum" => Some("nan_first_bf16_bits_min"),
        _ => None,
    };
    let (ea, eb) = match op {
        "add" => ("a0 + b0", "a1 + b1"),
        "sub" => ("a0 - b0", "a1 - b1"),
        "mul" => ("a0 * b0", "a1 * b1"),
        "div" => ("a0 / b0", "a1 / b1"),
        "maximum" | "minimum" => ("a0", "a1"),
        other => return Err(Error::Msg(format!("bf16_binary_wgsl: unsupported op {other}")).bt()),
    };
    let expr0 = ea;
    let expr1 = eb;
    let extra_helpers = if minmax.is_some() {
        NAN_FIRST_BF16_BITS_WGSL_HELPERS
    } else {
        ""
    };
    let body = if let Some(sel) = minmax {
        format!(
            r#"
    let i0s = params.offset_src0 + src0_index(linear);
    let i1s = params.offset_src1 + src1_index(linear);
    let a0 = (src0[i0s / 2u] >> (16u * (i0s % 2u))) & 0xffffu;
    let b0 = (src1[i1s / 2u] >> (16u * (i1s % 2u))) & 0xffffu;
    let out0 = {sel}(a0, b0);
    let out_i0 = params.offset_dst + linear;
    var word = out0 << (16u * (out_i0 % 2u));
    if (linear + 1u < params.ne) {{
        let i0s1 = params.offset_src0 + src0_index(linear + 1u);
        let i1s1 = params.offset_src1 + src1_index(linear + 1u);
        let a1 = (src0[i0s1 / 2u] >> (16u * (i0s1 % 2u))) & 0xffffu;
        let b1 = (src1[i1s1 / 2u] >> (16u * (i1s1 % 2u))) & 0xffffu;
        let out1 = {sel}(a1, b1);
        word = (word & 0xffffu) | (out1 << 16u);
    }}
    dst[out_i0 / 2u] = word;
"#
        )
    } else {
        format!(
            r#"
    let i0s = params.offset_src0 + src0_index(linear);
    let i1s = params.offset_src1 + src1_index(linear);
    let a0 = bf16_to_f32(src0[i0s / 2u], i0s % 2u);
    let b0 = bf16_to_f32(src1[i1s / 2u], i1s % 2u);
    let out0 = {expr0};
    let out_i0 = params.offset_dst + linear;
    var word = bf16_store(0u, out_i0 % 2u, out0);
    if (linear + 1u < params.ne) {{
        let i0s1 = params.offset_src0 + src0_index(linear + 1u);
        let i1s1 = params.offset_src1 + src1_index(linear + 1u);
        let a1 = bf16_to_f32(src0[i0s1 / 2u], i0s1 % 2u);
        let b1 = bf16_to_f32(src1[i1s1 / 2u], i1s1 % 2u);
        let out1 = {expr1};
        word = bf16_store(word, 1u, out1);
    }}
    dst[out_i0 / 2u] = word;
"#
        )
    };
    Ok(format!(
        r#"
{extra_helpers}
fn bf16_bits(v: f32) -> u32 {{
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {{
        return (bits >> 16u) | 0x0040u;
    }}
    return ((bits + (0x7fffu + ((bits >> 16u) & 1u))) >> 16u) & 0xffffu;
}}
fn bf16_to_f32(word: u32, half: u32) -> f32 {{
    let shift = half * 16u;
    return bitcast<f32>(((word >> shift) & 0xffffu) << 16u);
}}
fn bf16_store(word: u32, half: u32, v: f32) -> u32 {{
    let p = bf16_bits(v);
    let shift = half * 16u;
    let mask = select(0x0000ffffu, 0xffff0000u, half == 0u);
    return (word & mask) | (p << shift);
}}

struct Params {{
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
@group(0) @binding(1) var<storage, read_write> src1: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn src0_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    return a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
           a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
}}

fn src1_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    return b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
           b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let pair = (wid.x + wid.y * num_wg.x) * {WG_SIZE}u + lid.x;
    let linear = pair * 2u;
    if (linear >= params.ne) {{ return; }}{body}}}
"#
    ))
}

const BF16_WGSL_HELPERS: &str = r#"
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
fn bf16_store_half(word: u32, half: u32, v: f32) -> u32 {
    let p = bf16_bits(v);
    let shift = half * 16u;
    let mask = select(0x0000ffffu, 0xffff0000u, half == 0u);
    return (word & mask) | (p << shift);
}
"#;

/// Packed-u16 F16 decode helper (core WGSL `unpack2x16float`, no `enable f16`).
const F16_DECODE_WGSL_HELPER: &str = r#"
fn f16_to_f32(word: u32, half: u32) -> f32 {
    let p = unpack2x16float(word);
    return select(p.x, p.y, half != 0u);
}
"#;

/// Packed-u16 F16 helpers: decode with `unpack2x16float` and encode with the
/// bit-exact RNE conversion (some drivers, e.g. Polaris, mis-round
/// `pack2x16float` by 1 ulp). Mirrors the former f32-hub cast exactly.
fn f16_wgsl_helpers() -> String {
    format!(
        r#"{F32_TO_F16_WGSL_HELPER}
{F16_DECODE_WGSL_HELPER}
fn f16_bits(v: f32) -> u32 {{
    return f32_to_f16_bits(bitcast<u32>(v));
}}
fn f16_store_half(word: u32, half: u32, v: f32) -> u32 {{
    let p = f16_bits(v);
    let shift = half * 16u;
    let mask = select(0x0000ffffu, 0xffff0000u, half == 0u);
    return (word & mask) | (p << shift);
}}
"#
    )
}

/// Port of libm::erff (musl / FreeBSD s_erff.c) for packed F16 GELU_ERF.
const ERF_WGSL_HELPERS: &str = r#"
const ERX: f32 = 8.4506291151e-01;
const EFX8: f32 = 1.0270333290e+00;
const PP0: f32 = 1.2837916613e-01;
const PP1: f32 = -3.2504209876e-01;
const PP2: f32 = -2.8481749818e-02;
const PP3: f32 = -5.7702702470e-03;
const PP4: f32 = -2.3763017452e-05;
const QQ1: f32 = 3.9791721106e-01;
const QQ2: f32 = 6.5022252500e-02;
const QQ3: f32 = 5.0813062117e-03;
const QQ4: f32 = 1.3249473704e-04;
const QQ5: f32 = -3.9602282413e-06;
const PA0: f32 = -2.3621185683e-03;
const PA1: f32 = 4.1485610604e-01;
const PA2: f32 = -3.7220788002e-01;
const PA3: f32 = 3.1834661961e-01;
const PA4: f32 = -1.1089469492e-01;
const PA5: f32 = 3.5478305072e-02;
const PA6: f32 = -2.1663755178e-03;
const QA1: f32 = 1.0642088205e-01;
const QA2: f32 = 5.4039794207e-01;
const QA3: f32 = 7.1828655899e-02;
const QA4: f32 = 1.2617121637e-01;
const QA5: f32 = 1.3637083583e-02;
const QA6: f32 = 1.1984500103e-02;
const RA0: f32 = -9.8649440333e-03;
const RA1: f32 = -6.9385856390e-01;
const RA2: f32 = -1.0558626175e+01;
const RA3: f32 = -6.2375331879e+01;
const RA4: f32 = -1.6239666748e+02;
const RA5: f32 = -1.8460508728e+02;
const RA6: f32 = -8.1287437439e+01;
const RA7: f32 = -9.8143291473e+00;
const SA1: f32 = 1.9651271820e+01;
const SA2: f32 = 1.3765776062e+02;
const SA3: f32 = 4.3456588745e+02;
const SA4: f32 = 6.4538726807e+02;
const SA5: f32 = 4.2900814819e+02;
const SA6: f32 = 1.0863500214e+02;
const SA7: f32 = 6.5702495575e+00;
const SA8: f32 = -6.0424413532e-02;
const RB0: f32 = -9.8649431020e-03;
const RB1: f32 = -7.9928326607e-01;
const RB2: f32 = -1.7757955551e+01;
const RB3: f32 = -1.6063638306e+02;
const RB4: f32 = -6.3756646729e+02;
const RB5: f32 = -1.0250950928e+03;
const RB6: f32 = -4.8351919556e+02;
const SB1: f32 = 3.0338060379e+01;
const SB2: f32 = 3.2579251099e+02;
const SB3: f32 = 1.5367296143e+03;
const SB4: f32 = 3.1998581543e+03;
const SB5: f32 = 2.5530502930e+03;
const SB6: f32 = 4.7452853394e+02;
const SB7: f32 = -2.2440952301e+01;

fn erfc1(x: f32) -> f32 {
    let s = abs(x) - 1.0;
    let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
    let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
    return 1.0 - ERX - p / q;
}

fn erfc2(ix_abs: u32, x: f32) -> f32 {
    if ix_abs < 0x3fa00000u {
        return erfc1(x);
    }
    let xa = abs(x);
    let s = 1.0 / (xa * xa);
    var r: f32;
    var big_s: f32;
    if ix_abs < 0x4036db6du {
        r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        big_s = 1.0 + s * (SA1 + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
    } else {
        r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        big_s = 1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
    }
    let z = bitcast<f32>(ix_abs & 0xffffe000u);
    return exp(-z * z - 0.5625) * exp((z - xa) * (z + xa) + r / big_s) / xa;
}

fn erf(x: f32) -> f32 {
    let ix = bitcast<u32>(x);
    let neg = (ix >> 31u) != 0u;
    let ix_abs = ix & 0x7fffffffu;
    if ix_abs >= 0x7f800000u {
        if neg {
            return -1.0 + 1.0 / x;
        }
        return 1.0 + 1.0 / x;
    }
    if ix_abs < 0x3f580000u {
        if ix_abs < 0x31800000u {
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        let y = r / s;
        return x + x * y;
    }
    var y: f32;
    if ix_abs < 0x40c00000u {
        y = 1.0 - erfc2(ix_abs, x);
    } else {
        y = 1.0 - bitcast<f32>(0x03800000u);
    }
    if neg {
        return -y;
    }
    return y;
}
"#;

fn f16_binary_wgsl(op: &str) -> Result<String> {
    let minmax = match op {
        "maximum" => Some("nan_first_f16_bits_max"),
        "minimum" => Some("nan_first_f16_bits_min"),
        _ => None,
    };
    let (expr0, expr1) = match op {
        "add" => ("a0 + b0", "a1 + b1"),
        "sub" => ("a0 - b0", "a1 - b1"),
        "mul" => ("a0 * b0", "a1 * b1"),
        "div" => ("a0 / b0", "a1 / b1"),
        "maximum" | "minimum" => ("a0", "a1"),
        other => {
            return Err(Error::Msg(format!("wgpu f16 binary op {other} not implemented")).bt())
        }
    };
    let helpers = f16_wgsl_helpers();
    let extra_helpers = if minmax.is_some() {
        NAN_FIRST_F16_BITS_WGSL_HELPERS
    } else {
        ""
    };
    let body = if let Some(sel) = minmax {
        format!(
            r#"
    let i0s = params.offset_src0 + src0_index(linear);
    let i1s = params.offset_src1 + src1_index(linear);
    let a0 = (src0[i0s / 2u] >> (16u * (i0s % 2u))) & 0xffffu;
    let b0 = (src1[i1s / 2u] >> (16u * (i1s % 2u))) & 0xffffu;
    let out0 = {sel}(a0, b0);
    let out_i0 = params.offset_dst + linear;
    var word = out0 << (16u * (out_i0 % 2u));
    if (linear + 1u < params.ne) {{
        let i0s1 = params.offset_src0 + src0_index(linear + 1u);
        let i1s1 = params.offset_src1 + src1_index(linear + 1u);
        let a1 = (src0[i0s1 / 2u] >> (16u * (i0s1 % 2u))) & 0xffffu;
        let b1 = (src1[i1s1 / 2u] >> (16u * (i1s1 % 2u))) & 0xffffu;
        let out1 = {sel}(a1, b1);
        word = (word & 0xffffu) | (out1 << 16u);
    }}
    dst[out_i0 / 2u] = word;
"#
        )
    } else {
        format!(
            r#"
    let i0s = params.offset_src0 + src0_index(linear);
    let i1s = params.offset_src1 + src1_index(linear);
    let a0 = f16_to_f32(src0[i0s / 2u], i0s % 2u);
    let b0 = f16_to_f32(src1[i1s / 2u], i1s % 2u);
    let out0 = {expr0};
    let out_i0 = params.offset_dst + linear;
    var word = f16_store_half(0u, out_i0 % 2u, out0);
    if (linear + 1u < params.ne) {{
        let i0s1 = params.offset_src0 + src0_index(linear + 1u);
        let i1s1 = params.offset_src1 + src1_index(linear + 1u);
        let a1 = f16_to_f32(src0[i0s1 / 2u], i0s1 % 2u);
        let b1 = f16_to_f32(src1[i1s1 / 2u], i1s1 % 2u);
        let out1 = {expr1};
        word = f16_store_half(word, 1u, out1);
    }}
    dst[out_i0 / 2u] = word;
"#
        )
    };
    Ok(format!(
        r#"{helpers}
{extra_helpers}
struct Params {{
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
@group(0) @binding(1) var<storage, read_write> src1: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn src0_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    return a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
           a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
}}

fn src1_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    return b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
           b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let pair = (wid.x + wid.y * num_wg.x) * {WG_SIZE}u + lid.x;
    let linear = pair * 2u;
    if (linear >= params.ne) {{ return; }}{body}}}
"#
    ))
}

fn f16_scale_shader() -> String {
    let helpers = f16_wgsl_helpers();
    inject_wg_size(format!(
        r#"{helpers}
struct Params {{
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    scale: f32,
    bias: f32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let pair = (wid.x + wid.y * num_wg.x) * WG_SIZE + lid.x;
    let i0 = pair * 2u;
    if (i0 >= params.ne) {{ return; }}
    let si0 = params.offset_src + i0;
    let si1 = si0 + 1u;
    let dst_wi = (params.offset_dst + i0) / 2u;
    var word = 0u;
    let v0 = f16_to_f32(src[si0 / 2u], si0 % 2u) * params.scale + params.bias;
    // Destination elements i0/i0+1 are a fresh contiguous pair; the source
    // offset may be odd (offset view), so only the *load* uses si0 % 2.
    word = f16_store_half(word, (params.offset_dst + i0) % 2u, v0);
    if (i0 + 1u < params.ne) {{
        let v1 = f16_to_f32(src[si1 / 2u], si1 % 2u) * params.scale + params.bias;
        word = f16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, v1);
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

fn f16_unary_wgsl_with(prelude: &str, body: &str) -> String {
    let helpers = f16_wgsl_helpers();
    inject_wg_size(format!(
        r#"{helpers}
{prelude}
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn src_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}}

fn apply(x: f32) -> f32 {{
    {body}
}}

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    let i0 = linear * 2u;
    if (i0 >= params.ne) {{ return; }}
    let e0 = params.offset_src + src_index(i0);
    let x0 = f16_to_f32(src[e0 / 2u], e0 % 2u);
    var word = f16_store_half(0u, (params.offset_dst + i0) % 2u, apply(x0));
    if (i0 + 1u < params.ne) {{
        let e1 = params.offset_src + src_index(i0 + 1u);
        let x1 = f16_to_f32(src[e1 / 2u], e1 % 2u);
        word = f16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, apply(x1));
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

fn f16_unary_wgsl(body: &str) -> String {
    f16_unary_wgsl_with("", body)
}

/// WGSL `apply(x)` body for each f32 unary op; mirrors `unary.wgsl` so the
/// packed-F16 result matches the former f32-hub chain.
fn f16_unary_body(op: &str) -> Result<String> {
    let body = match op {
        "abs" => "return abs(x);",
        "ceil" => "return ceil(x);",
        "floor" => "return floor(x);",
        "round" => "return select(ceil(x - 0.5), floor(x + 0.5), x >= 0.0);",
        "neg" => "return -x;",
        "relu" => "return select(0.0, x, x > 0.0);",
        "sign" => "return select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0);",
        "tanh" => "return tanh(clamp(x, -9.010913, 9.010913));",
        "exp" => "return exp(x);",
        "log" => "return log(x);",
        "sin" => "return sin(x);",
        "cos" => "return cos(x);",
        "sqrt" => "return sqrt(x);",
        "sqr" => "return x * x;",
        "recip" => "return 1.0 / x;",
        "gelu" => {
            "return 0.5 * x * (1.0 + tanh(clamp(sqrt(2.0 / 3.14159265) * \
             (x + 0.044715 * x * x * x), -9.010913, 9.010913)));"
        }
        "gelu_erf" => {
            "let erf_x = erf(x * 0.7071067811865476);\n    return 0.5 * x * (1.0 + erf_x);"
        }
        "silu" => "return x / (1.0 + exp(-x));",
        "erf" => "return erf(x);",
        other => return Err(Error::Msg(format!("wgpu f16 unary op {other} not implemented")).bt()),
    };
    Ok(body.to_string())
}

fn f16_clamp_wgsl() -> String {
    let helpers = f16_wgsl_helpers();
    inject_wg_size(format!(
        r#"{helpers}
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    clamp_min: f32,
    clamp_max: f32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn src_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}}

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    let i0 = linear * 2u;
    if (i0 >= params.ne) {{ return; }}
    let e0 = params.offset_src + src_index(i0);
    let v0 = clamp(f16_to_f32(src[e0 / 2u], e0 % 2u), params.clamp_min, params.clamp_max);
    var word = f16_store_half(0u, (params.offset_dst + i0) % 2u, v0);
    if (i0 + 1u < params.ne) {{
        let e1 = params.offset_src + src_index(i0 + 1u);
        let v1 = clamp(f16_to_f32(src[e1 / 2u], e1 % 2u), params.clamp_min, params.clamp_max);
        word = f16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, v1);
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

fn f16_binary_shader(op: &str, immediate: bool) -> Result<candle_wgpu_kernels::ShaderSource> {
    let kind = if immediate { 15u8 } else { 14u8 };
    cached_shader_source(kind, op, DType::F16, || {
        let base = f16_binary_wgsl(op)?;
        if immediate {
            Ok(rewrite_params_to_immediate(&base))
        } else {
            Ok(base)
        }
    })
}

fn inject_wg_size(shader: String) -> String {
    shader.replace("WG_SIZE", &WG_SIZE.to_string())
}

fn bf16_softmax_shader() -> String {
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    offset_src0: u32,
    offset_src1: u32,
    offset_sinks: u32,
    offset_dst: u32,
    stride_src01: u32,
    stride_src02: u32,
    stride_src03: u32,
    stride_src11: u32,
    stride_src12: u32,
    stride_src13: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne12: u32,
    ne13: u32,
    scale: f32,
    max_bias: f32,
    n_head_log2: f32,
    m0: f32,
    m1: f32,
    row_base: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;
fn load_elem(i: u32) -> f32 {{
    return bf16_to_f32(atomicLoad(&src[i / 2u]), i % 2u);
}}
fn load_dst_elem(i: u32) -> f32 {{
    return bf16_to_f32(atomicLoad(&dst[i / 2u]), i % 2u);
}}
// Elements are packed two-per-u32. For ODD row length the last element of a row
// shares its u32 word with the FIRST element of the next row, and those rows are
// independent workgroups that run concurrently. A plain read-modify-write
// (src[wi] = word) either lost the sibling half (word started at 0) or raced
// with the neighbor row, so the softmax output was nondeterministic at the odd
// last column. Write ONE element (one half) at a time with an atomic CAS that
// preserves the concurrently-written sibling half. Correct for even i0 (both
// halves in one word) and odd i0 (pair spans two words).
fn store_pair(i0: u32, v0: f32, v1: f32, has_v1: bool) {{
    let wi = i0 / 2u;
    let h0 = i0 % 2u;
    let p0 = bf16_bits(v0);
    let sh0 = h0 * 16u;
    // keep the SIBLING half: half==0 owns the low bits -> keep high (0xffff0000).
    let keep0 = select(0x0000ffffu, 0xffff0000u, h0 == 0u);
    var w = atomicLoad(&dst[wi]);
    loop {{
        let old = w;
        let desired = (old & keep0) | (p0 << sh0);
        let res = atomicCompareExchangeWeak(&dst[wi], old, desired);
        if res.exchanged {{ break; }}
        w = res.old_value;
    }}
    if (has_v1) {{
        let wi1 = (i0 + 1u) / 2u;
        let h1 = (i0 + 1u) % 2u;
        let p1 = bf16_bits(v1);
        let sh1 = h1 * 16u;
        let keep1 = select(0x0000ffffu, 0xffff0000u, h1 == 0u);
        var w1 = atomicLoad(&dst[wi1]);
        loop {{
            let old = w1;
            let desired = (old & keep1) | (p1 << sh1);
            let res = atomicCompareExchangeWeak(&dst[wi1], old, desired);
            if res.exchanged {{ break; }}
            w1 = res.old_value;
        }}
    }}
}}
const CACHE_SIZE: u32 = 16;
var<workgroup> scratch: array<f32, WG_SIZE>;
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    var i = wid.x + wid.y * num_wg.x + params.row_base;
    let i3 = i / (params.ne2 * params.ne1);
    i = i % (params.ne2 * params.ne1);
    let i2 = i / params.ne1;
    let i1 = i % params.ne1;
    let i_row = params.offset_src0 + i3 * params.stride_src03 + i2 * params.stride_src02 + i1 * params.stride_src01;
    let i_dst_row = params.offset_dst + i3 * params.stride_dst3 + i2 * params.stride_dst2 + i1 * params.stride_dst1;
    let elems = (params.ne0 + WG_SIZE * 2u - 1u) / (WG_SIZE * 2u);
    var cache: array<f32, CACHE_SIZE>;
    var max_val = -1e30f;
    var col = lid.x * 2u;
    for (var j: u32 = 0u; j < elems; j++) {{
        if (col >= params.ne0) {{ break; }}
        let i0 = i_row + col;
        let v0 = load_elem(i0) * params.scale;
        max_val = max(max_val, v0);
        if (col + 1u < params.ne0) {{ max_val = max(max_val, load_elem(i0 + 1u) * params.scale); }}
        if (col < CACHE_SIZE) {{ cache[col] = v0; }}
        if (col + 1u < params.ne0 && col + 1u < CACHE_SIZE) {{ cache[col + 1u] = load_elem(i0 + 1u) * params.scale; }}
        col += WG_SIZE * 2u;
    }}
    scratch[lid.x] = max_val;
    workgroupBarrier();
    var offset: u32 = WG_SIZE / 2u;
    while (offset > 0u) {{
        if (lid.x < offset) {{ scratch[lid.x] = max(scratch[lid.x], scratch[lid.x + offset]); }}
        offset = offset / 2u;
        workgroupBarrier();
    }}
    let row_max = scratch[0];
    workgroupBarrier();
    var sum = 0.0f;
    col = lid.x * 2u;
    for (var j: u32 = 0u; j < elems; j++) {{
        if (col >= params.ne0) {{ break; }}
        let i0 = i_row + col;
        let has_v1 = col + 1u < params.ne0;
        let v0 = select(load_elem(i0) * params.scale, cache[col], col < CACHE_SIZE);
        let ex0 = exp(v0 - row_max);
        sum += ex0;
        var ex1 = 0.0f;
        if (has_v1) {{
            let v1 = select(load_elem(i0 + 1u) * params.scale, cache[col + 1u], col + 1u < CACHE_SIZE);
            ex1 = exp(v1 - row_max);
            sum += ex1;
        }}
        if (col < CACHE_SIZE) {{
            cache[col] = ex0;
            if (has_v1) {{ cache[col + 1u] = ex1; }}
        }} else {{
            store_pair(i_dst_row + col, ex0, ex1, has_v1);
        }}
        col += WG_SIZE * 2u;
    }}
    scratch[lid.x] = sum;
    workgroupBarrier();
    offset = WG_SIZE / 2u;
    while (offset > 0u) {{
        if (lid.x < offset) {{ scratch[lid.x] += scratch[lid.x + offset]; }}
        offset = offset / 2u;
        workgroupBarrier();
    }}
    let sum_recip = 1.0f / scratch[0];
    col = lid.x * 2u;
    for (var j: u32 = 0u; j < elems; j++) {{
        if (col >= params.ne0) {{ break; }}
        let id0 = i_dst_row + col;
        let has_v1 = col + 1u < params.ne0;
        let out0 = select(load_dst_elem(id0), cache[col], col < CACHE_SIZE) * sum_recip;
        var out1 = 0.0f;
        if (has_v1) {{
            out1 = select(load_dst_elem(id0 + 1u), cache[col + 1u], col + 1u < CACHE_SIZE) * sum_recip;
        }}
        store_pair(id0, out0, out1, has_v1);
        col += WG_SIZE * 2u;
    }}
}}
"#
    ))
}

fn bf16_rms_norm_shader() -> String {
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    offset_rn_src: u32,
    offset_mul_src: u32,
    offset_dst: u32,
    stride_rn_src1: u32,
    stride_rn_src2: u32,
    stride_rn_src3: u32,
    stride_mul_src1: u32,
    stride_mul_src2: u32,
    stride_mul_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    mul_src_ne0: u32,
    mul_src_ne1: u32,
    mul_src_ne2: u32,
    mul_src_ne3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    eps: f32,
}};
@group(0) @binding(0) var<storage, read_write> rn_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> mul_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> scratch: array<f32, WG_SIZE>;
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    var i = wid.x + wid.y * num_wg.x;
    let i3 = i / (params.ne2 * params.ne1);
    i = i % (params.ne2 * params.ne1);
    let i2 = i / params.ne1;
    let i1 = i % params.ne1;
    let i_rn_src_row = params.offset_rn_src + i3 * params.stride_rn_src3 + i2 * params.stride_rn_src2 + i1 * params.stride_rn_src1;
    let i_mul_src_row = params.offset_mul_src + (i3 % params.mul_src_ne3) * params.stride_mul_src3 + (i2 % params.mul_src_ne2) * params.stride_mul_src2 + (i1 % params.mul_src_ne1) * params.stride_mul_src1;
    let i_dst_row = params.offset_dst + i3 * params.stride_dst3 + i2 * params.stride_dst2 + i1 * params.stride_dst1;
    let elems = (params.ne0 + WG_SIZE * 2u - 1u) / (WG_SIZE * 2u);
    var sum = 0.0f;
    var col = lid.x * 2u;
    for (var j: u32 = 0u; j < elems; j++) {{
        if (col >= params.ne0) {{ break; }}
        let idx0 = i_rn_src_row + col;
        let v0 = bf16_to_f32(rn_src[idx0 / 2u], idx0 % 2u);
        sum += v0 * v0;
        if (col + 1u < params.ne0) {{
            let idx1 = i_rn_src_row + col + 1u;
            let v1 = bf16_to_f32(rn_src[idx1 / 2u], idx1 % 2u);
            sum += v1 * v1;
        }}
        col += WG_SIZE * 2u;
    }}
    scratch[lid.x] = sum;
    workgroupBarrier();
    var offset: u32 = WG_SIZE / 2u;
    while (offset > 0u) {{
        if (lid.x < offset) {{ scratch[lid.x] += scratch[lid.x + offset]; }}
        offset = offset / 2u;
        workgroupBarrier();
    }}
    let scale = 1.0f / sqrt(scratch[0] / f32(params.ne0) + params.eps);
    col = lid.x * 2u;
    for (var j: u32 = 0u; j < elems; j++) {{
        if (col >= params.ne0) {{ break; }}
        let idx0 = i_rn_src_row + col;
        let idx1 = i_mul_src_row + col % params.mul_src_ne0;
        let out0 = scale * bf16_to_f32(rn_src[idx0 / 2u], idx0 % 2u) * bf16_to_f32(mul_src[idx1 / 2u], idx1 % 2u);
        let out_i0 = i_dst_row + col;
        var word = bf16_store_half(0u, out_i0 % 2u, out0);
        if (col + 1u < params.ne0) {{
            let idx0b = i_rn_src_row + col + 1u;
            let idx1b = i_mul_src_row + (col + 1u) % params.mul_src_ne0;
            let out1 = scale * bf16_to_f32(rn_src[idx0b / 2u], idx0b % 2u) * bf16_to_f32(mul_src[idx1b / 2u], idx1b % 2u);
            word = bf16_store_half(word, 1u, out1);
        }}
        dst[out_i0 / 2u] = word;
        col += WG_SIZE * 2u;
    }}
}}
"#
    ))
}

fn bf16_scale_shader() -> String {
    // Params MUST mirror ScaleParams exactly: the dispatch uploads ScaleParams
    // bytes, so a shorter struct would misread `ne` from `stride_src1` and the
    // kernel would silently write nothing (WebGPU buffers are zero-initialised).
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    offset_src: u32,
    offset_dst: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    scale: f32,
    bias: f32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let pair = (wid.x + wid.y * num_wg.x) * WG_SIZE + lid.x;
    let i0 = pair * 2u;
    if (i0 >= params.ne) {{ return; }}
    let si0 = params.offset_src + i0;
    let si1 = si0 + 1u;
    let dst_wi = (params.offset_dst + i0) / 2u;
    var word = 0u;
    let v0 = bf16_to_f32(src[si0 / 2u], si0 % 2u) * params.scale + params.bias;
    // See f16_scale_shader: destination pair is contiguous, source may be odd.
    word = bf16_store_half(word, (params.offset_dst + i0) % 2u, v0);
    if (i0 + 1u < params.ne) {{
        let v1 = bf16_to_f32(src[si1 / 2u], si1 % 2u) * params.scale + params.bias;
        word = bf16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, v1);
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

fn bf16_rope_shader() -> String {
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    offset_src0: u32,
    offset_src1: u32,
    offset_src2: u32,
    offset_dst: u32,
    stride_src01: u32,
    stride_src02: u32,
    stride_src03: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    n_threads: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    n_dims: u32,
    mode: u32,
    theta_scale: f32,
    attn_factor: f32,
    freq_scale: f32,
    ext_factor: f32,
    corr_dim0: f32,
    corr_dim1: f32,
    sections0: u32,
    sections1: u32,
    sections2: u32,
    sections3: u32,
}};
@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
@group(0) @binding(1) var<storage, read_write> src1: array<i32>;
@group(0) @binding(2) var<storage, read_write> dst: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;
fn freq_factor(i: u32) -> f32 {{ return 1.0f; }}
fn rotate(i_dst0: u32, i_dst1: u32, out0: f32, out1: f32) {{
    let wi0 = i_dst0 / 2u;
    let half0 = i_dst0 % 2u;
    let p0 = bf16_bits(out0);
    let mask0 = select(0x0000ffffu, 0xffff0000u, half0 == 0u);
    loop {{
        let old = atomicLoad(&dst[wi0]);
        let desired = (old & mask0) | (p0 << (half0 * 16u));
        let res = atomicCompareExchangeWeak(&dst[wi0], old, desired);
        if (res.exchanged) {{ break; }}
    }}
    let wi1 = i_dst1 / 2u;
    let half1 = i_dst1 % 2u;
    let p1 = bf16_bits(out1);
    let mask1 = select(0x0000ffffu, 0xffff0000u, half1 == 0u);
    loop {{
        let old = atomicLoad(&dst[wi1]);
        let desired = (old & mask1) | (p1 << (half1 * 16u));
        let res = atomicCompareExchangeWeak(&dst[wi1], old, desired);
        if (res.exchanged) {{ break; }}
    }}
}}
fn rope_yarn_ramp(low: f32, high: f32, i: u32) -> f32 {{
    let y = (f32(i / 2u) - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}}
fn rope_yarn(theta_extrap: f32, i: u32) -> vec2<f32> {{
    var mscale = params.attn_factor;
    var theta = params.freq_scale * theta_extrap;
    if (params.ext_factor != 0.0f) {{
        let ramp_mix = rope_yarn_ramp(params.corr_dim0, params.corr_dim1, i) * params.ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * log(1.0f / params.freq_scale);
    }}
    return vec2<f32>(cos(theta) * mscale, sin(theta) * mscale);
}}
fn pair_base(i0: u32, div_2: bool) -> u32 {{ if (div_2) {{ return i0 / 2u; }} else {{ return i0; }} }}
fn pair_offset(is_neox: bool, is_mrope: bool, is_vision: bool) -> u32 {{
    if (is_vision) {{ return params.n_dims; }}
    else if (is_neox || is_mrope) {{ return params.n_dims / 2u; }}
    else {{ return 1u; }}
}}
@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let linear = (wid.x + wid.y * num_wg.x) * WG_SIZE + lid.x;
    if (linear >= params.n_threads) {{ return; }}
    let is_neox = (params.mode & 2u) != 0u;
    let is_mrope = (params.mode & 8u) != 0u;
    let is_imrope = params.mode == 40u;
    let is_vision = params.mode == 24u;
    var i = linear * 2u;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    let i_src_row = params.offset_src0 + i3 * params.stride_src03 + i2 * params.stride_src02 + i1 * params.stride_src01;
    let i_dst_row = params.offset_dst + i3 * params.stride_dst3 + i2 * params.stride_dst2 + i1 * params.stride_dst1;
    if (i0 >= params.n_dims && !is_vision) {{
        let i_src = i_src_row + i0;
        let i_dst = i_dst_row + i0;
        rotate(i_dst, i_dst + 1u, bf16_to_f32(src0[i_src / 2u], i_src % 2u), bf16_to_f32(src0[(i_src + 1u) / 2u], (i_src + 1u) % 2u));
        return;
    }}
    var theta_base_mult: u32 = 0u;
    var theta_scale_pwr: u32 = i0 / 2u;
    if (is_mrope) {{
        let sect_dims = params.sections0 + params.sections1 + params.sections2 + params.sections3;
        let sec_w = params.sections1 + params.sections0;
        let sec_e = params.sections2 + sec_w;
        let sector = (i0 / 2u) % sect_dims;
        if (sector >= params.sections0 && sector < sec_w) {{ theta_base_mult = 1u; }}
        else if (sector >= sec_w && sector < sec_e) {{ theta_base_mult = 2u; }}
        else if (sector >= sec_e) {{ theta_base_mult = 3u; }}
    }}
    let theta_base = f32(src1[params.offset_src1 + i2 + params.ne2 * theta_base_mult]) * pow(params.theta_scale, f32(theta_scale_pwr));
    let thetas = rope_yarn(theta_base / freq_factor(i0), i0);
    let po = pair_offset(is_neox, is_mrope, is_vision);
    let i_src = i_src_row + pair_base(i0, is_neox || is_mrope || is_vision);
    let i_dst = i_dst_row + pair_base(i0, is_neox || is_mrope || is_vision);
    let x0 = bf16_to_f32(src0[i_src / 2u], i_src % 2u);
    let x1 = bf16_to_f32(src0[(i_src + po) / 2u], (i_src + po) % 2u);
    rotate(i_dst, i_dst + po, x0 * thetas.x - x1 * thetas.y, x0 * thetas.y + x1 * thetas.x);
}}
"#
    ))
}

// F32 min/max reads raw u32 words and never touches f32 registers, so
// subnormal operands compare and select bit-exactly on every driver.
fn f32_minmax_wgsl(op: &str) -> String {
    let sel = if op == "maximum" {
        "nan_first_f32_bits_max"
    } else {
        "nan_first_f32_bits_min"
    };
    format!(
        r#"
{NAN_FIRST_F32_BITS_WGSL_HELPERS}
struct Params {{
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
@group(0) @binding(1) var<storage, read_write> src1: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn src0_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    return a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
           a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
}}

fn src1_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    return b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
           b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let a = src0[params.offset_src0 + src0_index(linear)];
    let b = src1[params.offset_src1 + src1_index(linear)];
    dst[params.offset_dst + linear] = {sel}(a, b);
}}
"#
    )
}

fn wgpu_scalar_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::U32 => Ok("u32"),
        DType::I32 => Ok("i32"),
        _ => Err(Error::UnsupportedDTypeForOp(dtype, "wgpu shader").bt()),
    }
}

fn custom_cmp_wgsl(op: CmpOp, dtype: DType, f16_packed: bool) -> Result<String> {
    let key = format!("{}_{}_{}", op as u8, dtype_cache_tag(dtype), f16_packed);
    cached_wgsl_string(21, &key, dtype, || {
        custom_cmp_wgsl_uncached(op, dtype, f16_packed)
    })
}

fn custom_cmp_wgsl_uncached(op: CmpOp, dtype: DType, f16_packed: bool) -> Result<String> {
    // U8 and I64 have no native WGSL scalar: U8 elements live as packed bytes
    // in u32 words, I64 elements as lo/hi u32 word pairs (two's complement).
    let (ty, load) = match dtype {
        DType::U8 => (
            "u32",
            r#"let ea = params.offset_src0 + src0_index(idx);
        let a = (src0[ea / 4u] >> (8u * (ea % 4u))) & 0xffu;
        let eb = params.offset_src1 + src1_index(idx);
        let b = (src1[eb / 4u] >> (8u * (eb % 4u))) & 0xffu;"#,
        ),
        DType::I16 => (
            "u32",
            r#"let ea = params.offset_src0 + src0_index(idx);
        let ua = (src0[ea / 2u] >> (16u * (ea % 2u))) & 0xffffu;
        let a = select(i32(ua), i32(ua) - 65536, (ua & 0x8000u) != 0u);
        let eb = params.offset_src1 + src1_index(idx);
        let ub = (src1[eb / 2u] >> (16u * (eb % 2u))) & 0xffffu;
        let b = select(i32(ub), i32(ub) - 65536, (ub & 0x8000u) != 0u);"#,
        ),
        DType::BF16 => (
            "u32",
            r#"let ea = params.offset_src0 + src0_index(idx);
        let a = bf16_to_f32(src0[ea / 2u], ea % 2u);
        let eb = params.offset_src1 + src1_index(idx);
        let b = bf16_to_f32(src1[eb / 2u], eb % 2u);"#,
        ),
        DType::F16 if f16_packed => (
            "u32",
            r#"let ea = params.offset_src0 + src0_index(idx);
        let a = f16_to_f32(src0[ea / 2u], ea % 2u);
        let eb = params.offset_src1 + src1_index(idx);
        let b = f16_to_f32(src1[eb / 2u], eb % 2u);"#,
        ),
        DType::I64 => (
            "u32",
            r#"let ea = params.offset_src0 + src0_index(idx);
        let a_lo = src0[2u * ea]; let a_hi = src0[2u * ea + 1u];
        let eb = params.offset_src1 + src1_index(idx);
        let b_lo = src1[2u * eb]; let b_hi = src1[2u * eb + 1u];
        let i64_eq = (a_lo == b_lo) && (a_hi == b_hi);
        let i64_lt = (bitcast<i32>(a_hi) < bitcast<i32>(b_hi)) || ((a_hi == b_hi) && (a_lo < b_lo));"#,
        ),
        _ => (
            wgpu_scalar_type(dtype)?,
            r#"let a = src0[params.offset_src0 + src0_index(idx)];
        let b = src1[params.offset_src1 + src1_index(idx)];"#,
        ),
    };
    let prelude = match dtype {
        DType::F16 if !f16_packed => "enable f16;\n",
        DType::F16 => F16_DECODE_WGSL_HELPER,
        DType::BF16 => BF16_WGSL_HELPERS,
        _ => "",
    };
    let pred = if dtype == DType::I64 {
        match op {
            CmpOp::Eq => "i64_eq",
            CmpOp::Ne => "!i64_eq",
            CmpOp::Lt => "i64_lt",
            CmpOp::Le => "i64_lt || i64_eq",
            CmpOp::Gt => "!(i64_lt || i64_eq)",
            CmpOp::Ge => "!i64_lt",
        }
    } else {
        match op {
            CmpOp::Eq => "a == b",
            CmpOp::Ne => "a != b",
            CmpOp::Lt => "a < b",
            CmpOp::Le => "a <= b",
            CmpOp::Gt => "a > b",
            CmpOp::Ge => "a >= b",
        }
    };
    Ok(format!(
        r#"{prelude}
struct Params {{
    ne: u32,
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,
    stride_src0_0: u32,
    stride_src0_1: u32,
    stride_src0_2: u32,
    stride_src0_3: u32,
    stride_src1_0: u32,
    stride_src1_1: u32,
    stride_src1_2: u32,
    stride_src1_3: u32,
    a_ne0: u32,
    a_ne1: u32,
    a_ne2: u32,
    b_ne0: u32,
    b_ne1: u32,
    b_ne2: u32,
    b_ne3: u32,
    _pad0: u32,
}};

@group(0) @binding(0) var<storage, read> src0: array<{ty}>;
@group(0) @binding(1) var<storage, read> src1: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn src0_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    return a_i0 * params.stride_src0_0 + a_i1 * params.stride_src0_1 +
           a_i2 * params.stride_src0_2 + a_i3 * params.stride_src0_3;
}}

fn src1_index(_i: u32) -> u32 {{
    var i = _i;
    let a_i3 = i / (params.a_ne2 * params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne2 * params.a_ne1 * params.a_ne0);
    let a_i2 = i / (params.a_ne1 * params.a_ne0);
    i = i % (params.a_ne1 * params.a_ne0);
    let a_i1 = i / params.a_ne0;
    let a_i0 = i % params.a_ne0;
    let b_i0 = a_i0 % params.b_ne0;
    let b_i1 = a_i1 % params.b_ne1;
    let b_i2 = a_i2 % params.b_ne2;
    let b_i3 = a_i3 % params.b_ne3;
    return b_i0 * params.stride_src1_0 + b_i1 * params.stride_src1_1 +
           b_i2 * params.stride_src1_2 + b_i3 * params.stride_src1_3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let packed_words = (params.ne + 3u) / 4u;
    if (linear >= packed_words) {{ return; }}
    let base = linear * 4u;
    var out_word: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.ne) {{ break; }}
        {load}
        let value = select(0u, 1u, {pred});
        out_word = out_word | (value << (lane * 8u));
    }}
    dst[params.offset_dst + linear] = out_word;
}}
"#
    ))
}

fn custom_where_u8_wgsl(dtype: DType, f16_packed: bool) -> Result<String> {
    let key = format!("{}_{}", dtype_cache_tag(dtype), f16_packed);
    cached_wgsl_string(22, &key, dtype, || {
        custom_where_u8_wgsl_uncached(dtype, f16_packed)
    })
}

fn custom_where_u8_wgsl_uncached(dtype: DType, f16_packed: bool) -> Result<String> {
    // U8 and I64 values have no native WGSL scalar; the value buffers are
    // u32 words (U8: four packed bytes per word, I64: lo/hi pair per element)
    // so element selection must address sub-word lanes explicitly.
    let standard_main = format!(
        r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let logical_idx = params.base + linear;
    let coords = decompose_idx(logical_idx);
    let pred = cond_is_true(params.offset_cond + cond_index(coords));
    let t = on_true[params.offset_true + true_index(coords)];
    let f = on_false[params.offset_false + false_index(coords) - params.base];
    dst[params.offset_dst + logical_idx - params.base] = select(f, t, pred);
}}"#
    );
    let u8_main = format!(
        r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let lane0 = params.base + linear * 4u;
    if (linear * 4u >= params.ne) {{ return; }}
    var out_word: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {{
        let logical_idx = lane0 + lane;
        if (logical_idx >= params.base + params.ne) {{ break; }}
        let coords = decompose_idx(logical_idx);
        let pred = cond_is_true(params.offset_cond + cond_index(coords));
        let t_idx = params.offset_true + true_index(coords);
        let f_idx = params.offset_false + false_index(coords) - params.base;
        let t_b = (on_true[t_idx / 4u] >> (8u * (t_idx % 4u))) & 0xffu;
        let f_b = (on_false[f_idx / 4u] >> (8u * (f_idx % 4u))) & 0xffu;
        let b = select(f_b, t_b, pred);
        out_word = out_word | (b << (8u * lane));
    }}
    dst[params.offset_dst / 4u + linear] = out_word;
}}"#
    );
    let i64_main = format!(
        r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let logical_idx = params.base + linear;
    let coords = decompose_idx(logical_idx);
    let pred = cond_is_true(params.offset_cond + cond_index(coords));
    let t_idx = params.offset_true + true_index(coords);
    let f_idx = params.offset_false + false_index(coords) - params.base;
    let lo = select(on_false[2u * f_idx], on_true[2u * t_idx], pred);
    let hi = select(on_false[2u * f_idx + 1u], on_true[2u * t_idx + 1u], pred);
    let dst_idx = params.offset_dst + logical_idx - params.base;
    dst[2u * dst_idx] = lo;
    dst[2u * dst_idx + 1u] = hi;
}}"#
    );
    let i16_main = format!(
        r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let lane0 = params.base + linear * 2u;
    if (linear * 2u >= params.ne) {{ return; }}
    var out_word: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {{
        let logical_idx = lane0 + lane;
        if (logical_idx >= params.base + params.ne) {{ break; }}
        let coords = decompose_idx(logical_idx);
        let pred = cond_is_true(params.offset_cond + cond_index(coords));
        let t_idx = params.offset_true + true_index(coords);
        let f_idx = params.offset_false + false_index(coords) - params.base;
        let t_b = (on_true[t_idx / 2u] >> (16u * (t_idx % 2u))) & 0xffffu;
        let f_b = (on_false[f_idx / 2u] >> (16u * (f_idx % 2u))) & 0xffffu;
        let b = select(f_b, t_b, pred);
        out_word = out_word | (b << (16u * lane));
    }}
    dst[params.offset_dst / 2u + linear] = out_word;
}}"#
    );
    let (ty, main) = match dtype {
        DType::U8 => ("u32", u8_main),
        // BF16 has the same 16-bit layout as I16: the selection is done on
        // raw bit patterns (u32 pairs), so no decode/encode pass is needed.
        // Packed-emulated F16 (no SHADER_F16) uses the same raw-bit select.
        DType::I16 | DType::BF16 => ("u32", i16_main),
        DType::F16 if f16_packed => ("u32", i16_main),
        DType::I64 => ("u32", i64_main),
        _ => (wgpu_scalar_type(dtype)?, standard_main),
    };
    let prelude = if dtype == DType::F16 && !f16_packed {
        "enable f16;\n"
    } else {
        ""
    };
    Ok(format!(
        r#"{prelude}
struct Params {{
    ne: u32,
    offset_cond: u32,
    offset_true: u32,
    offset_false: u32,
    offset_dst: u32,
    stride_cond0: u32,
    stride_cond1: u32,
    stride_cond2: u32,
    stride_cond3: u32,
    stride_true0: u32,
    stride_true1: u32,
    stride_true2: u32,
    stride_true3: u32,
    stride_false0: u32,
    stride_false1: u32,
    stride_false2: u32,
    stride_false3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    base: u32,
}};

@group(0) @binding(0) var<storage, read> cond_words: array<u32>;
@group(0) @binding(1) var<storage, read> on_true: array<{ty}>;
@group(0) @binding(2) var<storage, read> on_false: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> dst: array<{ty}>;
@group(0) @binding(4) var<uniform> params: Params;

fn decompose_idx(_i: u32) -> vec4<u32> {{
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return vec4<u32>(i0, i1, i2, i3);
}}

fn cond_index(idx: vec4<u32>) -> u32 {{
    return idx.x * params.stride_cond0 + idx.y * params.stride_cond1 +
           idx.z * params.stride_cond2 + idx.w * params.stride_cond3;
}}

fn true_index(idx: vec4<u32>) -> u32 {{
    return idx.x * params.stride_true0 + idx.y * params.stride_true1 +
           idx.z * params.stride_true2 + idx.w * params.stride_true3;
}}

fn false_index(idx: vec4<u32>) -> u32 {{
    return idx.x * params.stride_false0 + idx.y * params.stride_false1 +
           idx.z * params.stride_false2 + idx.w * params.stride_false3;
}}

fn cond_is_true(idx: u32) -> bool {{
    let word = cond_words[idx / 4u];
    let shift = (idx % 4u) * 8u;
    return ((word >> shift) & 0xffu) != 0u;
}}

{main}
"#
    ))
}

fn custom_unary_wgsl(expr: &str) -> String {
    custom_unary_wgsl_body(&format!("dst[params.offset_dst + linear] = {expr};"))
}

/// Format an f32 as a WGSL literal. Finite values use Rust's shortest
/// round-trip decimal; non-finite values use a bitcast so `inf`/`NaN` never
/// leak into WGSL source text.
fn wgsl_f32_const(v: f32) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        format!("bitcast<f32>(0x{:08x}u)", v.to_bits())
    }
}

/// True when `powf` can use the sign-preserving negative-base branch
/// `sign(x) * pow(abs(x), y)` (exponent is a non-zero finite integer). Plain
/// WGSL `pow(x, y)` is `exp2(y * log2(x))` and undefined for x < 0 (A25),
/// whereas CPU `powf(-2, 3) == -8`. Fractional exponents keep `pow` so
/// negative bases still produce NaN as on CPU; exponent 0 must not multiply
/// by the sign because `x^0 == 1` for every x including negative/NaN.
fn powf_integer_f32(e: f32) -> Option<bool> {
    if !e.is_finite() || e.fract() != 0.0 {
        return None;
    }
    // Some(even) for even integer exponents (including 0), Some(odd) otherwise.
    let abs = e.abs();
    Some((abs % 2.0) == 0.0)
}

/// Exponent rounded to the tensor dtype's precision before the WGSL `powf`
/// expression, mirroring the CPU backend (`bf16::from_f64(e)` / `f16::from_f64(e)`
/// then `powf`). F32 uses `e as f32`; F8/other float paths keep the f32 hub.
fn powf_effective_exponent_f32(dtype: DType, e: f64) -> f32 {
    match dtype {
        DType::BF16 => half::bf16::from_f64(e).to_f32(),
        DType::F16 => half::f16::from_f64(e).to_f32(),
        _ => e as f32,
    }
}

/// True when the effective exponent is non-finite (NaN, ±inf, or a finite `e`
/// that rounds to ±inf in F16/BF16). The WGSL expression only covers finite
/// exponents, so these cases take the exact CPU fallback (matching CPU
/// `powf` special cases: `1^NaN == 1`, `(-1)^±inf == 1`, etc.).
fn powf_needs_cpu_fallback(dtype: DType, e: f64) -> bool {
    match dtype {
        DType::F64 => !e.is_finite(),
        _ => !powf_effective_exponent_f32(dtype, e).is_finite(),
    }
}

fn powf_f32_expr(e: f32) -> String {
    debug_assert!(e.is_finite(), "non-finite powf exponents use CPU fallback");
    let y = wgsl_f32_const(e);
    match powf_integer_f32(e) {
        // Even integer exponent: sign is always +, including (-0.0)^-2 and
        // negative bases; abs(x)^e is exact for the sign.
        Some(true) => format!("pow(abs(x), {y})"),
        // Odd integer exponent: sign(x)^e == sign(x); preserve signed zero.
        Some(false) => format!(
            "(select(1.0, -1.0, x < 0.0 || (x == 0.0 && (1.0 / x) < 0.0)) * pow(abs(x), {y}))"
        ),
        // Non-integer exponent: WGSL `pow` leaves negative-base edge cases
        // implementation-defined (AMD returns NaN for -inf, wrong signed inf
        // for -0.0), so spell out the IEEE/CPU results explicitly:
        //   finite x < 0 -> NaN; -0.0 -> +0 (e>0) / +inf (e<0);
        //   -inf -> +inf (e>0) / +0 (e<0).
        None => {
            let inf = "bitcast<f32>(0x7f800000u)";
            let nan = "bitcast<f32>(0x7fc00000u)";
            let neg_zero = "(x == 0.0 && (1.0 / x) < 0.0)";
            let neg_inf = "(x == bitcast<f32>(0xff800000u))";
            let special = if e > 0.0 {
                format!("select(select({nan}, {inf}, {neg_inf}), 0.0, {neg_zero})")
            } else {
                format!("select(select({nan}, 0.0, {neg_inf}), {inf}, {neg_zero})")
            };
            format!("select(pow(x, {y}), {special}, x < 0.0 || {neg_zero})")
        }
    }
}

/// F16 variant of the custom unary shader: storage is `array<f16>` and the
/// expression is evaluated in f32 (same numerics as the former f32 hub), then
/// converted back to f16 on store.
fn custom_unary_f16_wgsl(expr: &str) -> String {
    format!(
        r#"enable f16;
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<f16>;
@group(0) @binding(1) var<storage, read_write> dst: array<f16>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    var i = linear;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    let src_idx = i0 * params.stride_src0 + i1 * params.stride_src1 +
                  i2 * params.stride_src2 + i3 * params.stride_src3;
    let x = f32(src[params.offset_src + src_idx]);
    dst[params.offset_dst + linear] = f16({expr});
}}
"#
    )
}

/// Packed-u32 BF16 unary op. One thread per pair of elements: decode each
/// half to f32, evaluate `expr` in f32 (identical to the former f32 hub), and
/// RNE-encode back to bf16. Params mirror `UnaryParams` exactly; `offset_dst`
/// must be even (always 0 from `run_unary_like_work`).
fn bf16_unary_wgsl(expr: &str) -> String {
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn src_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}}

fn apply(x: f32) -> f32 {{
    return {expr};
}}

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    let i0 = linear * 2u;
    if (i0 >= params.ne) {{ return; }}
    let e0 = params.offset_src + src_index(i0);
    let x0 = bf16_to_f32(src[e0 / 2u], e0 % 2u);
    var word = bf16_store_half(0u, (params.offset_dst + i0) % 2u, apply(x0));
    if (i0 + 1u < params.ne) {{
        let e1 = params.offset_src + src_index(i0 + 1u);
        let x1 = bf16_to_f32(src[e1 / 2u], e1 % 2u);
        word = bf16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, apply(x1));
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

/// Packed-u32 BF16 clamp. Params mirror `ClampParams` exactly; `offset_dst`
/// must be even (always 0 from `run_clamp`).
fn bf16_clamp_wgsl() -> String {
    inject_wg_size(format!(
        r#"{BF16_WGSL_HELPERS}
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    clamp_min: f32,
    clamp_max: f32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn src_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}}

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * WG_SIZE;
    let i0 = linear * 2u;
    if (i0 >= params.ne) {{ return; }}
    let e0 = params.offset_src + src_index(i0);
    let v0 = clamp(bf16_to_f32(src[e0 / 2u], e0 % 2u), params.clamp_min, params.clamp_max);
    var word = bf16_store_half(0u, (params.offset_dst + i0) % 2u, v0);
    if (i0 + 1u < params.ne) {{
        let e1 = params.offset_src + src_index(i0 + 1u);
        let v1 = clamp(bf16_to_f32(src[e1 / 2u], e1 % 2u), params.clamp_min, params.clamp_max);
        word = bf16_store_half(word, (params.offset_dst + i0 + 1u) % 2u, v1);
    }}
    dst[(params.offset_dst + i0) / 2u] = word;
}}
"#
    ))
}

fn custom_unary_wgsl_body(body: &str) -> String {
    format!(
        r#"
struct Params {{
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    var i = linear;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    let src_idx = i0 * params.stride_src0 + i1 * params.stride_src1 +
                  i2 * params.stride_src2 + i3 * params.stride_src3;
    let x = src[params.offset_src + src_idx];
    {body}
}}
"#
    )
}

/// Generate a WGSL compute shader for integer unary ops on I16 and I32.
/// I16 is packed as 2×i16 per u32 word; I32 is native i32 bitcast through u32.
fn custom_int_unary_wgsl(op: &str, dtype: DType) -> Result<String> {
    let expr: &str = match op {
        // Ops with real integer semantics (matching op.rs CPU impls).
        "abs" => "abs(x)",
        "neg" => "-x",
        "relu" => "max(x, 0)",
        "sign" => "select(select(0, 1, x > 0), -1, x < 0)",
        // Identity ops (ceil/floor/round are no-ops on integers).
        "ceil" | "floor" | "round" => "x",
        // Activation ops that return 0 for integers in CPU trait impls.
        "gelu" | "erf" | "silu" | "gelu_erf" => "0",
        // Float-only ops that are `todo!()` for integers in CPU; reject.
        "exp" | "log" | "sin" | "cos" | "tanh" | "recip" | "sqr" | "sqrt" | "sigmoid" | "elu"
        | "clamp" => return Err(Error::UnsupportedDTypeForOp(dtype, "wgpu int unary").bt()),
        _ => return Err(Error::Msg(format!("wgpu int unary op {op} not implemented")).bt()),
    };
    let indexing = r#"
fn src_index(_i: u32) -> u32 {
    var i = _i;
    let i3 = i / (params.ne2 * params.ne1 * params.ne0);
    i = i % (params.ne2 * params.ne1 * params.ne0);
    let i2 = i / (params.ne1 * params.ne0);
    i = i % (params.ne1 * params.ne0);
    let i1 = i / params.ne0;
    let i0 = i % params.ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}
"#;
    let params_struct = r#"
struct Params {
    ne: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
"#;
    let main = match dtype {
        DType::I32 => format!(
            r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
    let e = params.offset_src + src_index(linear);
    let x = bitcast<i32>(src[e]);
    let r = {expr};
    dst[params.offset_dst + linear] = bitcast<u32>(r);
}}"#
        ),
        DType::I16 => format!(
            r#"@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    let base = linear * 2u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {{
        let idx = base + lane;
        if (idx >= params.ne) {{ break; }}
        let e = params.offset_src + src_index(idx);
        let u = (src[e / 2u] >> (16u * (e % 2u))) & 0xffffu;
        let x = select(i32(u), i32(u) - 65536, (u & 0x8000u) != 0u);
        let r = {expr};
        w = w | ((u32(r) & 0xffffu) << (16u * lane));
    }}
    dst[params.offset_dst / 2u + linear] = w;
}}"#
        ),
        _ => return Err(Error::UnsupportedDTypeForOp(dtype, "wgpu int unary").bt()),
    };
    Ok(format!("{params_struct}\n{indexing}\n{main}\n"))
}

fn erf_unary_wgsl() -> String {
    // Exact libm erff port shared with gelu_erf (ERF_WGSL_HELPERS) so `x.erf()`
    // and `gelu_erf(x)` agree; the former Abramowitz-Stegun 7.1.26 approximation
    // had ~1.5e-7 abs error and diverged from gelu_erf within the same backend.
    format!(
        "{ERF_WGSL_HELPERS}
{}",
        custom_unary_wgsl_body("dst[params.offset_dst + linear] = erf(x);")
    )
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Dynamic-offset uniform binding. Slot size must match `WgpuDevice::uniform_dyn_slot`.
fn uniform_entry_dyn(binding: u32, slot_size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(slot_size),
        },
        count: None,
    }
}

fn buffer_binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Bind a dynamic-offset uniform slot (base offset 0, size = slot_size).
fn uniform_binding_dyn<'a>(
    binding: u32,
    buffer: &'a wgpu::Buffer,
    slot_size: u64,
) -> Result<wgpu::BindGroupEntry<'a>> {
    let size = NonZeroU64::new(slot_size)
        .ok_or_else(|| Error::Msg("wgpu dynamic uniform slot size must be non-zero".into()).bt())?;
    Ok(wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: Some(size),
        }),
    })
}

/// Whether a dispatch's bindings reference more storage bytes than the bind
/// group cache should pin. Cached bind groups keep their buffers alive (wgpu
/// holds strong refs) until LRU eviction, so huge attention-score matrices
/// must NOT be cached — allocate those bind groups per dispatch instead.
fn bindings_exceed_cache_bytes(bindings: &[wgpu::BindGroupEntry<'_>]) -> bool {
    let max = wgpu_bg_cache_max_bytes();
    let total: u64 = bindings
        .iter()
        .filter_map(|e| match &e.resource {
            wgpu::BindingResource::Buffer(bb) => {
                Some(bb.size.map(|s| s.get()).unwrap_or_else(|| bb.buffer.size()))
            }
            _ => None,
        })
        .sum();
    total > max
}

fn buffer_binding_range<'a>(
    binding: u32,
    buffer: &'a wgpu::Buffer,
    offset_bytes: u64,
    size_bytes: u64,
) -> Result<wgpu::BindGroupEntry<'a>> {
    let size = NonZeroU64::new(size_bytes)
        .ok_or_else(|| Error::Msg("wgpu binding range size must be non-zero".into()).bt())?;
    Ok(wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: offset_bytes,
            size: Some(size),
        }),
    })
}

fn storage_buffer_binding<'a>(
    device: &WgpuDevice,
    binding: u32,
    buffer: &'a wgpu::Buffer,
    dtype: DType,
    start_elem: usize,
    num_elems: usize,
) -> Result<wgpu::BindGroupEntry<'a>> {
    let elem_size = dtype.size_in_bytes();
    let offset_bytes = (start_elem * elem_size) as u64;
    let size_bytes = (num_elems * elem_size).next_multiple_of(4) as u64;
    if size_bytes == 0 {
        // Empty tensors use a 1-byte dummy buffer; wgpu requires non-zero bindings.
        return buffer_binding_range(binding, buffer, 0, buffer.size().max(1));
    }
    let align = device.inner.limits.min_storage_buffer_offset_alignment as u64;
    if !offset_bytes.is_multiple_of(align) {
        if std::env::var_os("CANDLE_DEBUG_GPU_ALIGN").is_some() {
            eprintln!(
                "[candle][wgpu] misaligned storage bind: offset_bytes={offset_bytes} start_elem={start_elem} dtype={dtype:?} num_elems={num_elems} size_bytes={size_bytes}"
            );
            let bt = std::backtrace::Backtrace::force_capture();
            eprintln!("{bt}");
        }
        return Err(Error::Msg(format!(
            "wgpu buffer binding offset {offset_bytes} not aligned to {align}"
        ))
        .bt());
    }
    let max = device.inner.limits.max_storage_buffer_binding_size;
    if size_bytes > max {
        return Err(Error::Msg(format!(
            "wgpu storage buffer binding size {size_bytes} exceeds max {max}"
        ))
        .bt());
    }
    buffer_binding_range(binding, buffer, offset_bytes, size_bytes)
}

fn layout_storage_binding<'a>(
    device: &WgpuDevice,
    binding: u32,
    buffer: &'a wgpu::Buffer,
    layout: &Layout,
    dtype: DType,
    storage_count: usize,
) -> Result<wgpu::BindGroupEntry<'a>> {
    let start = layout.start_offset();
    let num_elems = if layout.is_contiguous() {
        layout.shape().elem_count()
    } else {
        storage_count.saturating_sub(start)
    };
    storage_buffer_binding(device, binding, buffer, dtype, start, num_elems)
}

fn storage_layout_binding<'a>(
    storage: &'a WgpuStorage,
    layout: &Layout,
    binding: u32,
) -> Result<wgpu::BindGroupEntry<'a>> {
    layout_storage_binding(
        &storage.device,
        binding,
        &storage.buffer,
        layout,
        storage.dtype,
        storage.count,
    )
}

/// Split an element start offset into the largest storage-binding-aligned byte
/// base at or below it and the element residual the shader must add to its
/// element index. Lets an offset view bind a range starting at an aligned byte
/// offset instead of materializing a copy; the residual is smaller than
/// `min_storage_buffer_offset_alignment / elem_size`.
fn storage_view_aligned_offset(
    device: &WgpuDevice,
    dtype: DType,
    start_elem: usize,
) -> Result<(u64, u32)> {
    let elem_size = dtype.size_in_bytes().max(1);
    let align = device.inner.limits.min_storage_buffer_offset_alignment as usize;
    let offset_bytes = start_elem
        .checked_mul(elem_size)
        .ok_or_else(|| Error::Msg("wgpu storage view byte offset overflow".into()).bt())?;
    if align == 0 || !align.is_multiple_of(elem_size) {
        return Err(Error::Msg(format!(
            "wgpu storage view alignment {align} is not a multiple of dtype element size {elem_size}"
        ))
        .bt());
    }
    let base_bytes = (offset_bytes / align) * align;
    let residual_elems = (offset_bytes - base_bytes) / elem_size;
    Ok((base_bytes as u64, residual_elems.try_into()?))
}

/// Bind a contiguous view `[start_elem, start_elem + num_elems)` with an
/// aligned storage-binding base and return the element residual for the
/// shader's existing offset uniform. Avoids materializing offset views while
/// keeping wgpu's static binding-offset alignment rule satisfied.
fn storage_view_binding_with_offset<'a>(
    device: &WgpuDevice,
    binding: u32,
    buffer: &'a wgpu::Buffer,
    dtype: DType,
    start_elem: usize,
    num_elems: usize,
) -> Result<(wgpu::BindGroupEntry<'a>, u32)> {
    if num_elems == 0 {
        return Ok((
            buffer_binding_range(binding, buffer, 0, buffer.size().max(1))?,
            0,
        ));
    }
    let elem_size = dtype.size_in_bytes().max(1);
    let (base_bytes, residual_elems) = storage_view_aligned_offset(device, dtype, start_elem)?;
    let span_elems = (residual_elems as usize)
        .checked_add(num_elems)
        .ok_or_else(|| Error::Msg("wgpu storage view element span overflow".into()).bt())?;
    let span_bytes = span_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::Msg("wgpu storage view byte span overflow".into()).bt())?;
    let align_bytes = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let mut size_bytes = span_bytes.next_multiple_of(align_bytes);
    let available = buffer.size().saturating_sub(base_bytes) as usize;
    if size_bytes > available {
        let aligned_available = available - (available % align_bytes);
        if aligned_available < span_bytes {
            return Err(Error::Msg(format!(
                "wgpu storage view binding exceeds buffer (base={base_bytes}, need={span_bytes}, available={available})"
            ))
            .bt());
        }
        size_bytes = aligned_available;
    }
    let max = device.inner.limits.max_storage_buffer_binding_size as usize;
    if size_bytes > max {
        return Err(Error::Msg(format!(
            "wgpu storage view binding size {size_bytes} exceeds max {max}"
        ))
        .bt());
    }
    let entry = buffer_binding_range(binding, buffer, base_bytes, size_bytes as u64)?;
    Ok((entry, residual_elems))
}

fn layout_binding_bytes(storage: &WgpuStorage, layout: &Layout) -> usize {
    let elem_size = storage.dtype.size_in_bytes().max(1);
    let start = layout.start_offset();
    let num_elems = if layout.is_contiguous() {
        layout.shape().elem_count()
    } else {
        storage.count.saturating_sub(start)
    };
    let raw = num_elems.saturating_mul(elem_size);
    raw.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
}

/// Number of source row segments to dispatch in the big-source `index_select`
/// path. Empty destinations (`ids_len == 0`, so `dst_el == 0`) skip every
/// segment: a zero-sized storage binding range is invalid in wgpu, and the
/// empty output must still flow through the post-branch F16 conversion.
fn index_select_segment_count(src_dim: usize, rows_per_seg: usize, dst_el: usize) -> usize {
    if dst_el == 0 {
        0
    } else {
        src_dim.div_ceil(rows_per_seg.max(1))
    }
}

/// Guard for the packed BF16/F16 scale kernels, which write u32 pairs at an
/// even destination element offset. Called with the actual computed residual.
fn check_packed_scale_dst_offset(packed: bool, dst_residual: u32) -> Result<()> {
    if packed && dst_residual % 2 != 0 {
        return Err(Error::Msg(format!(
            "wgpu packed scale requires an even destination offset (got {dst_residual})"
        ))
        .bt());
    }
    Ok(())
}

/// Worst-case per-batch storage-binding spans for chunked matmul: each span is
/// the batch matrix plus the aligned-base residual (bounded by
/// `align / elem_size - 1` elements), rounded up to COPY_BUFFER_ALIGNMENT.
/// Returns `(dst, lhs, rhs)` in bytes.
fn matmul_batch_binding_bytes(
    (m, n, k): (usize, usize, usize),
    input_elem_size: usize,
    dst_elem_size: usize,
    align: usize,
) -> (usize, usize, usize) {
    let align_bytes = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let input_elem_size = input_elem_size.max(1);
    let dst_elem_size = dst_elem_size.max(1);
    let input_residual = (align / input_elem_size).max(1).saturating_sub(1);
    let dst_residual = (align / dst_elem_size).max(1).saturating_sub(1);
    let lhs = input_residual
        .saturating_add(m.saturating_mul(k))
        .saturating_mul(input_elem_size)
        .next_multiple_of(align_bytes);
    let rhs = input_residual
        .saturating_add(n.saturating_mul(k))
        .saturating_mul(input_elem_size)
        .next_multiple_of(align_bytes);
    let dst = dst_residual
        .saturating_add(m.saturating_mul(n))
        .saturating_mul(dst_elem_size)
        .next_multiple_of(align_bytes);
    (dst, lhs, rhs)
}

/// Bit-exact IEEE-754 round-to-nearest-even f32 -> f16 bits (u16 in low bits).
/// Some drivers (e.g. Polaris/RX 570) mis-round the native f32 -> f16
/// conversion and `pack2x16float` by 1 ulp (truncation), so compute the half
/// bit pattern manually. Mirrors `F32_TO_F16_EXACT` in `cpy.wgsl`.
const F32_TO_F16_WGSL_HELPER: &str = r#"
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
"#;

/// Exact round-to-nearest-even `i64 -> f32` from the lo/hi `u32` word pair.
/// Mirrors Rust's `i64 as f32` for every input, including `i64::MIN/MAX`.
const I64_TO_F32_WGSL_HELPER: &str = r#"
fn i64_highest_bit(v: u32) -> u32 {
    var x = v;
    var r = 0u;
    if ((x & 0xffff0000u) != 0u) { r += 16u; x = x >> 16u; }
    if ((x & 0x0000ff00u) != 0u) { r += 8u; x = x >> 8u; }
    if ((x & 0x000000f0u) != 0u) { r += 4u; x = x >> 4u; }
    if ((x & 0x0000000cu) != 0u) { r += 2u; x = x >> 2u; }
    if ((x & 0x00000002u) != 0u) { r += 1u; }
    return r;
}
fn i64_to_f32(lo: u32, hi: u32) -> f32 {
    let neg = (hi & 0x80000000u) != 0u;
    var mlo = lo;
    var mhi = hi;
    if (neg) {
        mlo = ~mlo + 1u;
        mhi = ~mhi + select(0u, 1u, mlo == 0u);
    }
    if (mhi == 0u && mlo == 0u) {
        return 0.0;
    }
    var p: u32;
    if (mhi != 0u) {
        p = 32u + i64_highest_bit(mhi);
    } else {
        p = i64_highest_bit(mlo);
    }
    var sig: u32;
    var round_bit = false;
    var sticky = false;
    if (p <= 23u) {
        sig = mlo << (23u - p);
    } else {
        let shift = p - 23u;
        if (shift < 32u) {
            sig = (mhi << (32u - shift)) | (mlo >> shift);
            round_bit = ((mlo >> (shift - 1u)) & 1u) != 0u;
            sticky = (mlo & ((1u << (shift - 1u)) - 1u)) != 0u;
        } else {
            let s = shift - 32u;
            sig = mhi >> s;
            if (s == 0u) {
                round_bit = (mlo & 0x80000000u) != 0u;
                sticky = (mlo & 0x7fffffffu) != 0u;
            } else {
                round_bit = ((mhi >> (s - 1u)) & 1u) != 0u;
                sticky = ((mhi & ((1u << (s - 1u)) - 1u)) != 0u) || (mlo != 0u);
            }
        }
    }
    var e = p;
    if (round_bit && (sticky || ((sig & 1u) != 0u))) {
        sig = sig + 1u;
        if (sig == (1u << 24u)) {
            sig = 1u << 23u;
            e = e + 1u;
        }
    }
    let bits = select(0u, 0x80000000u, neg) | ((e + 127u) << 23u) | (sig & 0x7fffffu);
    return bitcast<f32>(bits);
}
"#;

/// Rust `as` float -> integer conversions: truncate toward zero, saturate at
/// the destination bounds, NaN -> 0. WGSL/driver built-in conversions do not
/// guarantee the saturating bound (they clamp to the largest f32-representable
/// integer or produce the minimum on NaN), so all float -> int cast paths use
/// these helpers.
const FLOAT_TO_INT_SAT_WGSL_HELPERS: &str = r#"
fn f32_is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
fn f32_to_u8_sat(v: f32) -> u32 {
    if (f32_is_nan(v)) { return 0u; }
    if (v <= 0.0) { return 0u; }
    if (v >= 255.0) { return 255u; }
    return u32(trunc(v));
}
fn f32_to_i16_sat(v: f32) -> i32 {
    if (f32_is_nan(v)) { return 0; }
    if (v >= 32767.0) { return 32767; }
    if (v <= -32768.0) { return -32768; }
    return i32(trunc(v));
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
fn f32_to_i64_words(v: f32) -> vec2<u32> {
    if (f32_is_nan(v)) { return vec2<u32>(0u, 0u); }
    if (v >= 9223372036854775808.0) { return vec2<u32>(0xffffffffu, 0x7fffffffu); }
    if (v <= -9223372036854775808.0) { return vec2<u32>(0u, 0x80000000u); }
    let neg = v < 0.0;
    let a = abs(trunc(v));
    let hi_f = floor(a / 4294967296.0);
    let lo_f = a - hi_f * 4294967296.0;
    var out_hi = u32(hi_f);
    var out_lo = u32(lo_f);
    if (neg) {
        out_lo = ~out_lo;
        out_hi = ~out_hi;
        if (out_lo == 0xffffffffu) {
            out_lo = 0u;
            out_hi = out_hi + 1u;
        } else {
            out_lo = out_lo + 1u;
        }
    }
    return vec2<u32>(out_lo, out_hi);
}
"#;

/// Build the WGSL for `run_emulated_cast` (dtypes WGSL cannot express
/// directly: `U8` packed 4-per-word, `I16`/`BF16`/`F16` packed 2-per-word,
/// `I64` as a lo/hi word pair). Kept free of device state so the generated
/// source can be unit-tested.
fn emulated_cast_wgsl(src: DType, dst: DType) -> Result<String> {
    let src_is_float = matches!(src, DType::F32 | DType::F16 | DType::BF16);
    let dst_is_float = matches!(dst, DType::F32 | DType::F16 | DType::BF16);
    // `v` is only consumed by float destinations and by float-source -> int
    // destinations; skip the exact i64 -> f32 conversion for integer targets.
    let need_v = dst_is_float || src_is_float;
    let load = match src {
        DType::F32 => {
            "let sidx = params.offset_src + i; let v = bitcast<f32>(src[sidx]); let lo = 0u; let hi = 0u;"
        }
        DType::F16 => {
            "let sidx = params.offset_src + i; let v = unpack2x16float(src[sidx / 2u])[sidx % 2u]; let lo = 0u; let hi = 0u;"
        }
        DType::BF16 => {
            "let sidx = params.offset_src + i; let v = bitcast<f32>(((src[sidx / 2u] >> (16u * (sidx % 2u))) & 0xffffu) << 16u); let lo = 0u; let hi = 0u;"
        }
        DType::U8 => {
            "let sidx = params.offset_src + i; let b = (src[sidx / 4u] >> (8u * (sidx % 4u))) & 0xffu; let v = f32(b); let lo = b; let hi = 0u;"
        }
        DType::U32 => {
            "let sidx = params.offset_src + i; let sw = src[sidx]; let v = f32(sw); let lo = sw; let hi = 0u;"
        }
        DType::I32 => {
            "let sidx = params.offset_src + i; let sw = bitcast<i32>(src[sidx]); let v = f32(sw); let lo = src[sidx]; let hi = select(0u, 0xffffffffu, sw < 0);"
        }
        DType::I64 => {
            if need_v {
                "let sidx = params.offset_src + i; let lo = src[2u * sidx]; let hi = src[2u * sidx + 1u]; let v = i64_to_f32(lo, hi);"
            } else {
                "let sidx = params.offset_src + i; let lo = src[2u * sidx]; let hi = src[2u * sidx + 1u]; let v = 0.0;"
            }
        }
        DType::I16 => {
            // Sign-extend the lane into a 32-bit word: `lo`/`hi` then carry the
            // Rust `as` results for U32/I64/U8/I16 and the exact f32 value.
            "let sidx = params.offset_src + i; let u = (src[sidx / 2u] >> (16u * (sidx % 2u))) & 0xffffu; let sw = select(i32(u), i32(u) - 65536, (u & 0x8000u) != 0u); let v = f32(sw); let lo = bitcast<u32>(sw); let hi = select(0u, 0xffffffffu, sw < 0);"
        }
        other => return Err(Error::UnsupportedDTypeForOp(other, "wgpu emulated cast").bt()),
    };
    // Destination conversion snippets. Integer targets take direct low-word
    // paths for integer sources and saturating helpers for float sources.
    let conv_u8 = if src_is_float {
        "f32_to_u8_sat(v)"
    } else {
        "lo & 0xffu"
    };
    let conv_u32 = if src_is_float {
        "f32_to_u32_sat(v)"
    } else {
        "lo"
    };
    let conv_i32 = if src_is_float {
        "f32_to_i32_sat(v)"
    } else {
        "bitcast<i32>(lo)"
    };
    let conv_i16 = if src_is_float {
        "bitcast<u32>(f32_to_i16_sat(v))"
    } else {
        "lo"
    };
    let body = match dst {
        DType::U8 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let wi = params.wg_base + gid.x;
    let base = wi * 4u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k++) {{
        let i = base + k;
        if (i < params.ne) {{
            {load}
            let out_b = {conv_u8};
            w |= (out_b & 0xffu) << (8u * k);
        }}
    }}
    dst[wi] = w;
"#
        ),
        DType::F16 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let wi = params.wg_base + gid.x;
    let base = wi * 2u;
    if (base >= params.ne) {{ return; }}
    var v0: f32 = 0.0;
    var v1: f32 = 0.0;
    {{
        let i = base;
        {load}
        v0 = v;
    }}
    if (base + 1u < params.ne) {{
        let i = base + 1u;
        {load}
        v1 = v;
    }}
    let b0 = f32_to_f16_bits(bitcast<u32>(v0));
    let b1 = f32_to_f16_bits(bitcast<u32>(v1));
    dst[wi] = b0 | (b1 << 16u);
"#
        ),
        DType::BF16 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let wi = params.wg_base + gid.x;
    let base = wi * 2u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    {{
        let i = base;
        {load}
        let bf = bf16_bits(v);
        w = w | bf;
    }}
    if (base + 1u < params.ne) {{
        let i = base + 1u;
        {load}
        let bf = bf16_bits(v);
        w = w | (bf << 16u);
    }}
    dst[wi] = w;
"#
        ),
        DType::F32 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let i = params.wg_base + gid.x;
    if (i >= params.ne) {{ return; }}
    {load}
    dst[i] = bitcast<u32>(v);
"#
        ),
        DType::U32 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let i = params.wg_base + gid.x;
    if (i >= params.ne) {{ return; }}
    {load}
    dst[i] = {conv_u32};
"#
        ),
        DType::I64 => {
            let split = if src_is_float {
                r#"
    let iw = f32_to_i64_words(v);
    dst[2u * i] = iw.x;
    dst[2u * i + 1u] = iw.y;
"#
            } else {
                r#"
    dst[2u * i] = lo;
    dst[2u * i + 1u] = hi;
"#
            };
            format!(
                r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let i = params.wg_base + gid.x;
    if (i >= params.ne) {{ return; }}
    {load}
    {split}
"#
            )
        }
        DType::I16 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let wi = params.wg_base + gid.x;
    let base = wi * 2u;
    if (base >= params.ne) {{ return; }}
    var w: u32 = 0u;
    {{
        let i = base;
        {load}
        let lane = {conv_i16};
        w = w | (lane & 0xffffu);
    }}
    if (base + 1u < params.ne) {{
        let i = base + 1u;
        {load}
        let lane = {conv_i16};
        w = w | ((lane & 0xffffu) << 16u);
    }}
    dst[wi] = w;
"#
        ),
        DType::I32 => format!(
            r#"
    if (gid.x >= params.chunk_wi) {{ return; }}
    let i = params.wg_base + gid.x;
    if (i >= params.ne) {{ return; }}
    {load}
    let si = {conv_i32};
    dst[i] = bitcast<u32>(si);
"#
        ),
        other => return Err(Error::UnsupportedDTypeForOp(other, "wgpu emulated cast dst").bt()),
    };
    let mut dtype_helper = String::new();
    match dst {
        DType::F16 => dtype_helper.push_str(F32_TO_F16_WGSL_HELPER),
        DType::BF16 => dtype_helper.push_str(BF16_WGSL_HELPERS),
        _ => {}
    }
    if src == DType::I64 && need_v {
        dtype_helper.push_str(I64_TO_F32_WGSL_HELPER);
    }
    if src_is_float && !dst_is_float {
        dtype_helper.push_str(FLOAT_TO_INT_SAT_WGSL_HELPERS);
    }
    Ok(format!(
        r#"
struct Params {{
    ne: u32,
    wg_base: u32,
    chunk_wi: u32,
    offset_src: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
{dtype_helper}
@compute @workgroup_size({WG_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
{body}
}}
"#
    ))
}

impl WgpuStorage {
    /// Number of elements stored in this buffer (elements, not bytes).
    pub fn count(&self) -> usize {
        self.count
    }

    /// True when the device exposes `Features::SHADER_F16`, i.e. shaders that
    /// declare `enable f16` (quantize/gather/matmul families) can run.
    pub(crate) fn shader_f16_enabled(&self) -> bool {
        wgpu_shader_f16_enabled(&self.device)
    }

    /// Zero-copy storage handle for a contiguous, offset-0 view over the same
    /// GPU buffer. Returns `None` unless the view covers the whole logical
    /// storage (`layout.shape().elem_count() == self.count`): a contiguous
    /// prefix view (`narrow(0, 0, k)` on a larger table) shares the backing
    /// buffer and would make whole-buffer bindings bind the full table, which
    /// can exceed `max_storage_buffer_binding_size`. Callers fall back to a
    /// copy producing an exact-size buffer.
    ///
    /// The returned handle shares the lifecycle token and is marked
    /// non-owning for hot-ring release; whichever handle drops last returns a
    /// hot-ring buffer to its ring.
    fn share_contiguous(&self, layout: &Layout) -> Option<Self> {
        debug_assert!(layout.is_contiguous() && layout.start_offset() == 0);
        let count = layout.shape().elem_count();
        if count != self.count {
            return None;
        }
        Some(WgpuStorage {
            buffer: self.buffer.clone(),
            device: self.device.clone(),
            count,
            dtype: self.dtype,
            lifecycle: Arc::clone(&self.lifecycle),
        })
    }

    /// Async GPU→CPU download (required on `wasm32` / portable WebGPU).
    pub async fn to_cpu_storage_async(&self) -> Result<CpuStorage> {
        let size = byte_len(self.dtype, self.count, "wgpu download")?;
        let bytes = self.device.read_buffer_async(&self.buffer, size).await?;
        bytes_to_cpu_storage(self.dtype, self.count, &bytes)
    }

    fn run_unary_like(
        &self,
        layout: &Layout,
        shader: &candle_wgpu_kernels::ShaderSource,
        label: &'static str,
    ) -> Result<Self> {
        let count = layout.shape().elem_count();
        let count_u32: u32 = count.try_into()?;
        self.run_unary_like_work(layout, shader, count_u32, label)
    }

    fn run_unary_like_work(
        &self,
        layout: &Layout,
        shader: &candle_wgpu_kernels::ShaderSource,
        work_items: u32,
        label: &'static str,
    ) -> Result<Self> {
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = UnaryParams {
            ne: count.try_into()?,
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0: strides[0],
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            _pad0: 0,
            _pad1: 0,
        };
        let param_bytes = any_as_bytes(&params);
        let use_imm = self
            .device
            .inner
            .features
            .contains(wgpu::Features::IMMEDIATES)
            && (param_bytes.len() as u32) <= self.device.inner.limits.max_immediate_size
            && !label.contains("clamp")
            && !label.contains("fill");
        if use_imm {
            // Immediate path: storage-only bind group + set_immediates.
            let imm_shader = immediate_shader_variant(shader);
            let imm_size = (param_bytes.len() as u32).next_multiple_of(4).max(16);
            let entries = [storage_entry(0, false), storage_entry(1, false)];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
            ];
            self.device.run_compute_linear_immediates(
                &imm_shader,
                &entries,
                &bindings,
                work_items,
                param_bytes,
                imm_size,
                label,
            )?;
        } else {
            let slot = self.device.inner.uniform_dyn_slot;
            let param_buffer = self.device.uniform_dyn_buffer()?;
            let entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                uniform_entry_dyn(2, slot),
            ];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                uniform_binding_dyn(2, &param_buffer, slot)?,
            ];
            self.device.run_compute_linear_deferred_uniform(
                shader,
                &entries,
                &bindings,
                work_items,
                param_bytes,
                label,
            )?;
        }
        Ok(dst)
    }

    fn run_int_unary(&self, layout: &Layout, op: &str, label: &'static str) -> Result<Self> {
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = UnaryParams {
            ne: count.try_into()?,
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0: strides[0],
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            _pad0: 0,
            _pad1: 0,
        };
        let work_items: u32 = match self.dtype {
            DType::I16 => (count.div_ceil(2)).try_into()?,
            _ => count.try_into()?,
        };
        let shader =
            cached_shader_source(4, op, self.dtype, || custom_int_unary_wgsl(op, self.dtype))?;
        let param_bytes = any_as_bytes(&params);
        let use_imm = self
            .device
            .inner
            .features
            .contains(wgpu::Features::IMMEDIATES)
            && (param_bytes.len() as u32) <= self.device.inner.limits.max_immediate_size;
        if use_imm {
            let imm_shader = immediate_shader_variant(&shader);
            let imm_size = (param_bytes.len() as u32).next_multiple_of(4).max(16);
            let entries = [storage_entry(0, false), storage_entry(1, false)];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
            ];
            self.device.run_compute_linear_immediates(
                &imm_shader,
                &entries,
                &bindings,
                work_items,
                param_bytes,
                imm_size,
                label,
            )?;
        } else {
            let slot = self.device.inner.uniform_dyn_slot;
            let param_buffer = self.device.uniform_dyn_buffer()?;
            let entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                uniform_entry_dyn(2, slot),
            ];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                uniform_binding_dyn(2, &param_buffer, slot)?,
            ];
            self.device.run_compute_linear_deferred_uniform(
                &shader,
                &entries,
                &bindings,
                work_items,
                param_bytes,
                label,
            )?;
        }
        Ok(dst)
    }

    fn run_scale(&self, layout: &Layout, scale: f32, bias: f32) -> Result<Self> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu scale").bt());
        }
        // The scale/bias shader indexes a fixed 4D grid (`ne0/ne1/ne2` + 3
        // strides), so rank>4 inputs (video latents are [B,C,T,H,W]) cannot be
        // described directly. Scale is a flat elementwise op, so compact rank-5+
        // into a contiguous rank-4 tensor first. `materialize_rank_gt4_compact`
        // anchors the result at offset 0 (always aligned), which also covers the
        // strided/offset views handled below for rank<=4.
        if layout.dims().len() > 4 {
            let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            return materialized.run_scale(&compact_l, scale, bias);
        }
        // Contiguous offset views are addressed by the shader's offset_src
        // uniform: the source binding is based at the aligned byte offset below
        // the view start and the residual element offset goes into the params.
        // Only genuinely strided layouts need materializing.
        let needs_materialize = !layout.is_contiguous();
        if needs_materialize {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            let mat_layout = Layout::contiguous(layout.shape());
            return materialized.run_scale(&mat_layout, scale, bias);
        }
        let count = layout.shape().elem_count();
        let params = ScaleParams {
            offset_src: 0,
            offset_dst: 0,
            stride_src1: 0,
            stride_src2: 0,
            stride_src3: 0,
            stride_dst1: 0,
            stride_dst2: 0,
            stride_dst3: 0,
            ne: count.try_into()?,
            ne0: 0,
            ne1: 0,
            ne2: 0,
            scale,
            bias,
        };
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let packed_f16 = self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device);
        let packed_scale = self.dtype == DType::BF16 || packed_f16;
        let dst = if self.dtype == DType::BF16 || packed_f16 {
            // Packed u32-pair bf16/f16 scale (decode -> f32 math -> RNE encode):
            // one pass. The earlier in-place variant here mutated the input
            // storage and returned it, which is invalid for general callers
            // (affine must not alias its input).
            unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? }
        } else {
            let (dims, strides) = dims4(layout)?;
            let _ = (dims, strides);
            unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? }
        };
        let mut dispatch_params = params;
        dispatch_params.offset_src = 0;
        dispatch_params.offset_dst = 0;
        let shader = if self.dtype == DType::BF16 {
            cached_shader_source(5, "bf16_scale", DType::BF16, || Ok(bf16_scale_shader()))?
        } else if packed_f16 {
            cached_shader_source(12, "f16_scale", DType::F16, || Ok(f16_scale_shader()))?
        } else {
            let (dims, strides) = dims4(layout)?;
            dispatch_params.stride_src1 = strides[1];
            dispatch_params.stride_src2 = strides[2];
            dispatch_params.stride_src3 = strides[3];
            dispatch_params.stride_dst1 = dims[0];
            dispatch_params.stride_dst2 = dims[0] * dims[1];
            dispatch_params.stride_dst3 = dims[0] * dims[1] * dims[2];
            dispatch_params.ne0 = dims[0];
            dispatch_params.ne1 = dims[1];
            dispatch_params.ne2 = dims[2];
            candle_wgpu_kernels::scale_shader_dtype(wgpu_kernel_dtype(self.dtype)?, WG_SIZE)
                .ok_or_else(|| Error::Msg("wgpu shader scale.wgsl not embedded".into()).bt())?
        };
        let elem_size = self.dtype.size_in_bytes().max(1);
        let total_bytes = count * elem_size;
        let align = self.device.inner.limits.min_storage_buffer_offset_alignment as usize;
        let max_binding_bytes = self.device.inner.limits.max_storage_buffer_binding_size as usize;
        if layout.is_contiguous() && total_bytes.saturating_add(align) > max_binding_bytes {
            let mut chunk_bytes_cap = max_binding_bytes;
            if chunk_bytes_cap > align {
                chunk_bytes_cap = (chunk_bytes_cap / align) * align;
            }
            if chunk_bytes_cap == 0 {
                return Err(Error::Msg("wgpu scale chunk size is zero".into()).bt());
            }
            let align_elems = (align / elem_size).max(1);
            let mut chunk_elems_cap = (chunk_bytes_cap / elem_size).saturating_sub(align_elems);
            if self.dtype == DType::BF16 || packed_f16 {
                // Packed kernels write u32 pairs at an even destination element
                // offset; keep chunk starts even so the residual stays even too.
                chunk_elems_cap &= !1usize;
            }
            let chunk_elems_cap = chunk_elems_cap.max(1);
            let mut base_elems = 0usize;
            while base_elems < count {
                let chunk_elems = (count - base_elems).min(chunk_elems_cap);
                let (src_binding, src_residual) = storage_view_binding_with_offset(
                    &self.device,
                    0,
                    &self.buffer,
                    self.dtype,
                    layout.start_offset() + base_elems,
                    chunk_elems,
                )?;
                let (dst_binding, dst_residual) = storage_view_binding_with_offset(
                    &self.device,
                    1,
                    &dst.buffer,
                    self.dtype,
                    base_elems,
                    chunk_elems,
                )?;
                let mut chunk_params = dispatch_params;
                chunk_params.offset_src = src_residual;
                chunk_params.offset_dst = dst_residual;
                check_packed_scale_dst_offset(packed_scale, dst_residual)?;
                chunk_params.ne = chunk_elems.try_into()?;
                if self.dtype != DType::BF16 && !packed_f16 {
                    chunk_params.stride_src1 = 0;
                    chunk_params.stride_src2 = 0;
                    chunk_params.stride_src3 = 0;
                    chunk_params.stride_dst1 = 0;
                    chunk_params.stride_dst2 = 0;
                    chunk_params.stride_dst3 = 0;
                    chunk_params.ne0 = chunk_elems.try_into()?;
                    chunk_params.ne1 = 1;
                    chunk_params.ne2 = 1;
                }
                // Distinct ring slot per chunk so deferred multi-dispatch
                // does not share one uniform's last write.
                let param_buffer = self
                    .device
                    .write_uniform_params(any_as_bytes(&chunk_params))?;
                let chunk_bindings = [src_binding, dst_binding, buffer_binding(2, &param_buffer)];
                let work = if self.dtype == DType::BF16 || packed_f16 {
                    chunk_elems.div_ceil(2) as u32
                } else {
                    chunk_elems as u32
                };
                self.device.run_compute_linear(
                    &shader,
                    &entries,
                    &chunk_bindings,
                    work,
                    "candle-wgpu-scale",
                )?;
                base_elems += chunk_elems;
            }
            return Ok(dst);
        }
        let (src_binding, src_residual) = storage_view_binding_with_offset(
            &self.device,
            0,
            &self.buffer,
            self.dtype,
            layout.start_offset(),
            count,
        )?;
        let (dst_binding, dst_residual) =
            storage_view_binding_with_offset(&self.device, 1, &dst.buffer, self.dtype, 0, count)?;
        dispatch_params.offset_src = src_residual;
        dispatch_params.offset_dst = dst_residual;
        check_packed_scale_dst_offset(packed_scale, dst_residual)?;
        let param_buffer = self
            .device
            .write_uniform_params(any_as_bytes(&dispatch_params))?;
        let bindings = [src_binding, dst_binding, buffer_binding(2, &param_buffer)];
        let work = if self.dtype == DType::BF16 || packed_f16 {
            count.div_ceil(2) as u32
        } else {
            count as u32
        };
        self.device
            .run_compute_linear(&shader, &entries, &bindings, work, "candle-wgpu-scale")?;
        Ok(dst)
    }

    fn run_clamp(&self, layout: &Layout, min: f32, max: f32) -> Result<Self> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu clamp").bt());
        }
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = ClampParams {
            ne: count.try_into()?,
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0: strides[0],
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            clamp_min: min,
            clamp_max: max,
        };
        const _: () = assert!(size_of::<ClampParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let (shader, work_items) = if self.dtype == DType::BF16 {
            let shader = cached_shader_source(11, "clamp", DType::BF16, || Ok(bf16_clamp_wgsl()))?;
            (shader, count.div_ceil(2))
        } else if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
            let shader =
                cached_shader_source(11, "f16_clamp_packed", DType::F16, || Ok(f16_clamp_wgsl()))?;
            (shader, count.div_ceil(2))
        } else {
            (unary_shader("clamp", self.dtype)?, count)
        };
        let workgroups = (work_items as u32).div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-clamp",
        )?;
        Ok(dst)
    }

    fn run_cmp_u8(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        if !matches!(
            self.dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I16
                | DType::I32
                | DType::I64
        ) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu cmp").bt());
        }
        if rhs.dtype != self.dtype {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "wgpu cmp").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op: "cmp",
                }
                .bt()
            })?;
        if lhs_layout.dims().len() > 4 || rhs_layout.dims().len() > 4 {
            let (lhs, lhs_l) = if lhs_layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(lhs_layout)?
            } else {
                self.materialize_contiguous(lhs_layout)?
            };
            let (rhs, rhs_l) = if rhs_layout.dims().len() > 4 {
                rhs.materialize_rank_gt4_compact(rhs_layout)?
            } else {
                rhs.materialize_contiguous(rhs_layout)?
            };
            return lhs.run_cmp_u8(&rhs, &lhs_l, &rhs_l, op);
        }
        let (lhs_dims, lhs_strides) = dims4(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::U8)? };
        let params = BinaryParams {
            ne: count.try_into()?,
            offset_src0: lhs_layout.start_offset().try_into()?,
            offset_src1: rhs_layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0_0: lhs_strides[0],
            stride_src0_1: lhs_strides[1],
            stride_src0_2: lhs_strides[2],
            stride_src0_3: lhs_strides[3],
            stride_src1_0: rhs_strides[0],
            stride_src1_1: rhs_strides[1],
            stride_src1_2: rhs_strides[2],
            stride_src1_3: rhs_strides[3],
            a_ne0: lhs_dims[0],
            a_ne1: lhs_dims[1],
            a_ne2: lhs_dims[2],
            b_ne0: rhs_dims[0],
            b_ne1: rhs_dims[1],
            b_ne2: rhs_dims[2],
            b_ne3: rhs_dims[3],
            _pad0: 0,
        };
        const _: () = assert!(size_of::<BinaryParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let packed_words = count.div_ceil(4);
        let workgroups: u32 = packed_words.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        let f16_packed = self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device);
        self.device.run_compute(
            &custom_cmp_wgsl(op, self.dtype, f16_packed)?,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-cmp",
        )?;
        Ok(dst)
    }

    fn run_where_u8_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        if self.dtype != DType::U8 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu where_cond").bt());
        }
        if !matches!(
            t.dtype,
            DType::F32
                | DType::F16
                | DType::U8
                | DType::U32
                | DType::I16
                | DType::I32
                | DType::I64
                | DType::BF16
        ) {
            return Err(Error::UnsupportedDTypeForOp(t.dtype, "wgpu where_cond").bt());
        }
        if f.dtype != t.dtype {
            return Err(Error::UnsupportedDTypeForOp(f.dtype, "wgpu where_cond").bt());
        }
        self.device
            .same_device(&t.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: t.device.location(),
                    op: "where_cond",
                }
                .bt()
            })?;
        self.device
            .same_device(&f.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: f.device.location(),
                    op: "where_cond",
                }
                .bt()
            })?;
        if layout.dims().len() > 4 || t_l.dims().len() > 4 || f_l.dims().len() > 4 {
            let (cond, cond_l) = if layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(layout)?
            } else {
                self.materialize_contiguous(layout)?
            };
            let (t, t_l) = if t_l.dims().len() > 4 {
                t.materialize_rank_gt4_compact(t_l)?
            } else {
                t.materialize_contiguous(t_l)?
            };
            let (f, f_l) = if f_l.dims().len() > 4 {
                f.materialize_rank_gt4_compact(f_l)?
            } else {
                f.materialize_contiguous(f_l)?
            };
            return cond.run_where_u8_cond(&cond_l, &t, &t_l, &f, &f_l);
        }
        // The non-chunked bindings below use `storage_layout_binding`, which
        // encodes each operand's start offset as the storage-binding offset.
        // wgpu requires that byte offset to be a multiple of
        // min_storage_buffer_offset_alignment (32); e.g. a narrow() view of an
        // F16 tensor starting at element 1 has a 2-byte offset. Materialize any
        // misaligned operand to a contiguous offset-0 buffer first.
        let align = self.device.inner.limits.min_storage_buffer_offset_alignment as usize;
        let misaligned = |l: &Layout, dt: DType| {
            !(l.start_offset().saturating_mul(dt.size_in_bytes().max(1))).is_multiple_of(align)
        };
        if misaligned(layout, self.dtype) || misaligned(t_l, t.dtype) || misaligned(f_l, f.dtype) {
            let (cond, cond_l) = self.materialize_contiguous(layout)?;
            let (t, t_l) = t.materialize_contiguous(t_l)?;
            let (f, f_l) = f.materialize_contiguous(f_l)?;
            return cond.run_where_u8_cond(&cond_l, &t, &t_l, &f, &f_l);
        }
        let (dims, cond_strides) = dims4(layout)?;
        let (_, true_strides) = dims4(t_l)?;
        let (_, false_strides) = dims4(f_l)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { t.device.alloc_uninit(layout.shape(), t.dtype)? };
        let params = WhereParams {
            ne: count.try_into()?,
            offset_cond: 0,
            offset_true: 0,
            offset_false: 0,
            offset_dst: 0,
            stride_cond0: cond_strides[0],
            stride_cond1: cond_strides[1],
            stride_cond2: cond_strides[2],
            stride_cond3: cond_strides[3],
            stride_true0: true_strides[0],
            stride_true1: true_strides[1],
            stride_true2: true_strides[2],
            stride_true3: true_strides[3],
            stride_false0: false_strides[0],
            stride_false1: false_strides[1],
            stride_false2: false_strides[2],
            stride_false3: false_strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            base: 0,
        };
        const _: () = assert!(size_of::<WhereParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
        ];
        let max_binding_bytes = self.device.inner.limits.max_storage_buffer_binding_size as usize;
        let dst_layout = Layout::contiguous(layout.shape());
        let needs_chunk = layout_binding_bytes(self, layout) > max_binding_bytes
            || layout_binding_bytes(t, t_l) > max_binding_bytes
            || layout_binding_bytes(f, f_l) > max_binding_bytes
            || layout_binding_bytes(&dst, &dst_layout) > max_binding_bytes;
        if needs_chunk {
            if !f_l.is_contiguous() {
                return Err(Error::Msg(
                    "wgpu where chunking requires a contiguous on_false operand".into(),
                )
                .bt());
            }
            let value_elem_size = t.dtype.size_in_bytes();
            let align = self.device.inner.limits.min_storage_buffer_offset_alignment as usize;
            let mut chunk_bytes_cap = max_binding_bytes;
            if chunk_bytes_cap > align {
                chunk_bytes_cap = (chunk_bytes_cap / align) * align;
            }
            if chunk_bytes_cap == 0 {
                return Err(Error::Msg("wgpu where chunk size is zero".into()).bt());
            }
            let chunk_elems_cap = chunk_bytes_cap / value_elem_size.max(1);
            if chunk_elems_cap == 0 {
                return Err(Error::Msg("wgpu where chunk elems is zero".into()).bt());
            }
            let mut base = 0usize;
            while base < count {
                let chunk_elems = (count - base).min(chunk_elems_cap);
                let chunk_shape = Shape::from(chunk_elems);
                let false_chunk_l =
                    Layout::contiguous_with_offset(chunk_shape.clone(), f_l.start_offset() + base);
                let dst_chunk_l = Layout::contiguous_with_offset(chunk_shape, base);
                let mut chunk_params = params;
                chunk_params.ne = chunk_elems.try_into()?;
                chunk_params.base = base.try_into()?;
                chunk_params.offset_false = 0;
                chunk_params.offset_dst = 0;
                // Per-chunk ring slot so in-flight dispatches never share a
                // slot's last write (same-queue ordering alone is not enough
                // under deferred batched dispatch).
                let chunk_param_buffer = self
                    .device
                    .write_uniform_params(any_as_bytes(&chunk_params))?;
                let chunk_bindings = [
                    storage_layout_binding(self, layout, 0)?,
                    storage_layout_binding(t, t_l, 1)?,
                    storage_layout_binding(f, &false_chunk_l, 2)?,
                    storage_layout_binding(&dst, &dst_chunk_l, 3)?,
                    buffer_binding(4, &chunk_param_buffer),
                ];
                let workgroups = (chunk_elems as u32).div_ceil(WG_SIZE);
                let f16_packed = t.dtype == DType::F16 && !wgpu_shader_f16_enabled(&t.device);
                t.device.run_compute(
                    &custom_where_u8_wgsl(t.dtype, f16_packed)?,
                    &entries,
                    &chunk_bindings,
                    workgroups,
                    "candle-wgpu-where",
                )?;
                base += chunk_elems;
            }
            return Ok(dst);
        }
        let bindings = [
            storage_layout_binding(self, layout, 0)?,
            storage_layout_binding(t, t_l, 1)?,
            storage_layout_binding(f, f_l, 2)?,
            storage_layout_binding(&dst, &dst_layout, 3)?,
            buffer_binding(4, &param_buffer),
        ];
        let count_u32: u32 = count.try_into()?;
        let workgroups = count_u32.div_ceil(WG_SIZE);
        let f16_packed = t.dtype == DType::F16 && !wgpu_shader_f16_enabled(&t.device);
        t.device.run_compute(
            &custom_where_u8_wgsl(t.dtype, f16_packed)?,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-where",
        )?;
        Ok(dst)
    }

    fn run_fill_inplace(&self, layout: &Layout, value: f32) -> Result<()> {
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        if count == 0 {
            return Ok(());
        }
        let params = FillParams {
            ne: count.try_into()?,
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0: strides[0],
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            fill_val: value,
        };
        const _: () = assert!(size_of::<FillParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [storage_entry(0, false), uniform_entry(1)];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &param_buffer),
        ];
        let shader =
            candle_wgpu_kernels::fill_inplace_shader(wgpu_kernel_dtype(self.dtype)?, WG_SIZE)
                .ok_or_else(|| Error::Msg("wgpu shader fill_inplace not embedded".into()).bt())?;
        let count_u32: u32 = count.try_into()?;
        let workgroups = count_u32.div_ceil(WG_SIZE);
        self.device
            .run_compute(&shader, &entries, &bindings, workgroups, "candle-wgpu-fill")
    }

    fn run_raw_fill_inplace(&self, layout: &Layout, value: [u32; 2]) -> Result<()> {
        let packed_dtype = matches!(
            self.dtype,
            DType::U8 | DType::F8E4M3 | DType::F8E8M0 | DType::I16 | DType::BF16 | DType::F16
        );
        if layout.dims().len() > 4 || (packed_dtype && !layout.is_contiguous()) {
            match layout.strided_blocks() {
                crate::StridedBlocks::SingleBlock { start_offset, len } => {
                    let block_layout =
                        Layout::contiguous_with_offset(Shape::from(len), start_offset);
                    return self.run_raw_fill_inplace(&block_layout, value);
                }
                crate::StridedBlocks::UniformBlocks {
                    start_offset,
                    block_len,
                    count,
                    src_stride,
                } => {
                    for i in 0..count {
                        let off = start_offset
                            .checked_add(i * src_stride)
                            .ok_or_else(|| Error::msg("wgpu fill uniform offset overflow"))?;
                        let block_layout =
                            Layout::contiguous_with_offset(Shape::from(block_len), off);
                        self.run_raw_fill_inplace(&block_layout, value)?;
                    }
                    return Ok(());
                }
                crate::StridedBlocks::MultipleBlocks {
                    block_start_index,
                    block_len,
                } => {
                    if block_len == 0 {
                        return Ok(());
                    }
                    for start_offset in block_start_index {
                        let block_layout =
                            Layout::contiguous_with_offset(Shape::from(block_len), start_offset);
                        self.run_raw_fill_inplace(&block_layout, value)?;
                    }
                    return Ok(());
                }
            }
        }
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        if count == 0 {
            return Ok(());
        }
        let params = RawFillParams {
            ne: count.try_into()?,
            offset_dst: layout.start_offset().try_into()?,
            stride_dst0: strides[0],
            stride_dst1: strides[1],
            stride_dst2: strides[2],
            stride_dst3: strides[3],
            dst_ne0: dims[0],
            dst_ne1: dims[1],
            dst_ne2: dims[2],
            value0: value[0],
            value1: value[1],
        };
        let body = match self.dtype {
            DType::U8 | DType::F8E4M3 | DType::F8E8M0 => {
                r#"
    let word_idx = params.offset_dst / 4u + linear;
    let word_base = word_idx * 4u;
    if (word_base >= params.offset_dst + params.ne) { return; }
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let elem_idx = word_base + lane;
        var bits: u32;
        if (elem_idx >= params.offset_dst && elem_idx < params.offset_dst + params.ne) {
            bits = params.value0 & 0xffu;
        } else {
            bits = (dst[word_idx] >> (8u * lane)) & 0xffu;
        }
        w = w | (bits << (8u * lane));
    }
    dst[word_idx] = w;
"#
            }
            DType::I16 | DType::BF16 | DType::F16 => {
                r#"
    let word_idx = params.offset_dst / 2u + linear;
    let word_base = word_idx * 2u;
    if (word_base >= params.offset_dst + params.ne) { return; }
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {
        let elem_idx = word_base + lane;
        var bits: u32;
        if (elem_idx >= params.offset_dst && elem_idx < params.offset_dst + params.ne) {
            bits = params.value0 & 0xffffu;
        } else {
            bits = (dst[word_idx] >> (16u * lane)) & 0xffffu;
        }
        w = w | (bits << (16u * lane));
    }
    dst[word_idx] = w;
"#
            }
            DType::U32 | DType::I32 | DType::F32 => {
                r#"
    let e = params.offset_dst + dst_index(linear);
    dst[e] = params.value0;
"#
            }
            DType::I64 | DType::F64 => {
                r#"
    let e = params.offset_dst + dst_index(linear);
    dst[2u * e] = params.value0;
    dst[2u * e + 1u] = params.value1;
"#
            }
            dtype => return Err(Error::UnsupportedDTypeForOp(dtype, "wgpu const_set").bt()),
        };
        let dst_decl = "@group(0) @binding(0) var<storage, read_write> dst: array<u32>;";
        let shader = format!(
            r#"
struct Params {{
    ne: u32,
    offset_dst: u32,
    stride_dst0: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,
    dst_ne0: u32,
    dst_ne1: u32,
    dst_ne2: u32,
    value0: u32,
    value1: u32,
}};

{dst_decl}
@group(0) @binding(1) var<uniform> params: Params;

fn dst_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.dst_ne2 * params.dst_ne1 * params.dst_ne0);
    i = i % (params.dst_ne2 * params.dst_ne1 * params.dst_ne0);
    let i2 = i / (params.dst_ne1 * params.dst_ne0);
    i = i % (params.dst_ne1 * params.dst_ne0);
    let i1 = i / params.dst_ne0;
    let i0 = i % params.dst_ne0;
    return i0 * params.stride_dst0 + i1 * params.stride_dst1 +
           i2 * params.stride_dst2 + i3 * params.stride_dst3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
    if (linear >= params.ne) {{ return; }}
{body}
}}
"#
        );
        const _: () = assert!(size_of::<RawFillParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [storage_entry(0, false), uniform_entry(1)];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &param_buffer),
        ];
        let work_items = match self.dtype {
            DType::U8 | DType::F8E4M3 | DType::F8E8M0 => {
                (layout.start_offset() % 4 + count).div_ceil(4)
            }
            DType::I16 | DType::BF16 | DType::F16 => {
                (layout.start_offset() % 2 + count).div_ceil(2)
            }
            _ => count,
        };
        let workgroups: u32 = work_items.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-raw-fill",
        )
    }

    /// Emulated casts for dtypes WGSL cannot express directly: `U8` lives as
    /// four packed bytes per `u32` word and `I64` as a lo/hi `u32` pair.
    /// Float -> integer conversions follow Rust `as` semantics (saturating,
    /// NaN -> 0); integer -> integer conversions truncate like Rust `as`.
    fn run_emulated_cast(&self, layout: &Layout, dst_dtype: DType) -> Result<Self> {
        if !layout.is_contiguous() {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous = Layout::contiguous(layout.shape());
            return materialized.run_emulated_cast(&contiguous, dst_dtype);
        }
        let ne = layout.shape().elem_count();
        let shader = emulated_cast_wgsl(self.dtype, dst_dtype)?;
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), dst_dtype)? };
        let groups_of = match dst_dtype {
            DType::U8 => 4,
            DType::F16 | DType::BF16 | DType::I16 => 2,
            _ => 1,
        };
        let work_items = ne.div_ceil(groups_of);
        let max_workgroups = wgpu_dispatch_wg_cap(&self.device) as usize;
        let max_work_items = max_workgroups * WG_SIZE as usize;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let ne_u32: u32 = ne.try_into()?;
        let mut wg_base = 0usize;
        while wg_base < work_items {
            let chunk_wi = (work_items - wg_base).min(max_work_items);
            let params = F64CastParams {
                ne: ne_u32,
                wg_base: wg_base.try_into()?,
                chunk_wi: chunk_wi.try_into()?,
                offset_src: layout.start_offset().try_into()?,
            };
            // Per-chunk ring slot so in-flight dispatches never share a slot's last write.
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                buffer_binding(2, &param_buffer),
            ];
            let workgroups: u32 = chunk_wi.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
            self.device.run_compute(
                &shader,
                &entries,
                &bindings,
                workgroups,
                "candle-wgpu-emulated-cast",
            )?;
            wg_base += chunk_wi;
        }
        Ok(dst)
    }

    fn run_copy_to_dtype(&self, layout: &Layout, dtype: DType, shader: &str) -> Result<Self> {
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), dtype)? };
        self.run_copy_into(layout, &dst, 0, shader)?;
        Ok(dst)
    }

    fn materialize_to_f32(&self, layout: &Layout) -> Result<Self> {
        // Guard against cycles through `copy_strided_src` (e.g. an F16 copy
        // that materializes to F32 and calls back into `copy_strided_src`).
        // A bounded depth turns a future cycle into an Err instead of unbounded
        // buffer allocation and a host stack overflow.
        const MAX_MATERIALIZE_TO_F32_DEPTH: usize = 8;
        thread_local! {
            static MATERIALIZE_TO_F32_DEPTH: Cell<usize> = const { Cell::new(0) };
        }
        let depth = MATERIALIZE_TO_F32_DEPTH.with(|d| {
            let next = d.get() + 1;
            d.set(next);
            next
        });
        if depth > MAX_MATERIALIZE_TO_F32_DEPTH {
            MATERIALIZE_TO_F32_DEPTH.with(|d| d.set(depth - 1));
            return Err(Error::Msg(format!(
                "wgpu: materialize_to_f32 recursion depth exceeded ({MAX_MATERIALIZE_TO_F32_DEPTH}); \
                 recursive non-contiguous copy of dtype {:?}",
                self.dtype
            ))
            .bt());
        }
        struct MaterializeToF32DepthGuard;
        impl Drop for MaterializeToF32DepthGuard {
            fn drop(&mut self) {
                MATERIALIZE_TO_F32_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            }
        }
        let _depth_guard = MaterializeToF32DepthGuard;
        if self.dtype == DType::F32 {
            if layout.is_contiguous() && layout.start_offset() == 0 {
                self.try_clone(layout)
            } else if layout.dims().len() > 4 {
                let (materialized, _) = self.materialize_rank_gt4_compact(layout)?;
                Ok(materialized)
            } else {
                let mut materialized =
                    unsafe { self.device.alloc_uninit(layout.shape(), DType::F32)? };
                self.copy_strided_src(&mut materialized, 0, layout)?;
                Ok(materialized)
            }
        } else if layout.dims().len() > 4 {
            let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            materialized.to_dtype(&compact_l, DType::F32)
        } else {
            // Cast directly from the view (the cast kernels honor offset views)
            // instead of copying the raw dtype first and converting the copy.
            self.to_dtype(layout, DType::F32)
        }
    }

    fn materialize_to_i32(&self, layout: &Layout) -> Result<Self> {
        if self.dtype == DType::I32 {
            if layout.is_contiguous() && layout.start_offset() == 0 {
                self.try_clone(layout)
            } else if layout.dims().len() > 4 {
                let (materialized, _) = self.materialize_rank_gt4_compact(layout)?;
                Ok(materialized)
            } else {
                let mut materialized =
                    unsafe { self.device.alloc_uninit(layout.shape(), DType::I32)? };
                self.copy_strided_src(&mut materialized, 0, layout)?;
                Ok(materialized)
            }
        } else if layout.dims().len() > 4 {
            let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            materialized.to_dtype(&compact_l, DType::I32)
        } else {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous = Layout::contiguous(layout.shape());
            materialized.to_dtype(&contiguous, DType::I32)
        }
    }

    fn rank_gt4_batch_start_offset(layout: &Layout, mut batch_idx: usize) -> usize {
        let rank = layout.dims().len();
        let mut offset = layout.start_offset();
        for dim in (0..rank - 2).rev() {
            let idx = batch_idx % layout.dims()[dim];
            batch_idx /= layout.dims()[dim];
            offset += idx * layout.stride()[dim];
        }
        offset
    }

    fn compact_rank_gt4_shape(layout: &Layout) -> Shape {
        let rank = layout.dims().len();
        let prefix = layout.dims()[..rank - 3].iter().product::<usize>();
        Shape::from(vec![
            prefix,
            layout.dims()[rank - 3],
            layout.dims()[rank - 2],
            layout.dims()[rank - 1],
        ])
    }

    fn compact_rank_gt4_start_offset(layout: &Layout, mut prefix_idx: usize) -> usize {
        let rank = layout.dims().len();
        let mut offset = layout.start_offset();
        for dim in (0..rank - 3).rev() {
            let idx = prefix_idx % layout.dims()[dim];
            prefix_idx /= layout.dims()[dim];
            offset += idx * layout.stride()[dim];
        }
        offset
    }

    fn materialize_rank_gt4_compact(&self, layout: &Layout) -> Result<(Self, Layout)> {
        let compact_shape = Self::compact_rank_gt4_shape(layout);
        let compact_layout = Layout::contiguous(compact_shape.clone());
        // A contiguous rank>4 tensor is already in compact order: one bulk
        // copy is enough. The per-prefix loop below would otherwise record one
        // tiny copy (or dispatch, for unaligned F16 slices) per leading index;
        // casting a stored F16 3x3x3 conv weight issued O*I copies of 54 bytes.
        if layout.is_contiguous() && layout.start_offset() == 0 {
            // Zero-copy: contiguous rank>4 input covering the whole storage is
            // already in compact order. Prefix views take the copy path below.
            if let Some(shared) = self.share_contiguous(&compact_layout) {
                return Ok((shared, compact_layout));
            }
        }
        let mut out = unsafe { self.device.alloc_uninit(&compact_shape, self.dtype)? };
        let rank = layout.dims().len();
        let slice_shape = Shape::from(vec![
            layout.dims()[rank - 3],
            layout.dims()[rank - 2],
            layout.dims()[rank - 1],
        ]);
        let slice_stride = vec![
            layout.stride()[rank - 3],
            layout.stride()[rank - 2],
            layout.stride()[rank - 1],
        ];
        let slice_len = slice_shape.elem_count();
        let prefix = compact_shape.dims()[0];
        for prefix_idx in 0..prefix {
            let slice_layout = Layout::new(
                slice_shape.clone(),
                slice_stride.clone(),
                Self::compact_rank_gt4_start_offset(layout, prefix_idx),
            );
            self.copy_strided_src(&mut out, prefix_idx * slice_len, &slice_layout)?;
        }
        Ok((out, compact_layout))
    }

    fn materialize_rank_gt4_matmul_operand(
        &self,
        layout: &Layout,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let out_shape = Shape::from(vec![batch, rows, cols]);
        let mut out = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let matrix_shape = Shape::from(vec![rows, cols]);
        let rank = layout.dims().len();
        let matrix_stride = vec![layout.stride()[rank - 2], layout.stride()[rank - 1]];
        for batch_idx in 0..batch {
            let matrix_layout = Layout::new(
                matrix_shape.clone(),
                matrix_stride.clone(),
                Self::rank_gt4_batch_start_offset(layout, batch_idx),
            );
            self.copy_strided_src(&mut out, batch_idx * rows * cols, &matrix_layout)?;
        }
        Ok(out)
    }

    fn materialize_rank_gt4_matmul_operand_to_f32(
        &self,
        layout: &Layout,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if self.dtype == DType::F32 {
            return self.materialize_rank_gt4_matmul_operand(layout, batch, rows, cols);
        }
        let out_shape = Shape::from(vec![batch, rows, cols]);
        let mut out = unsafe { self.device.alloc_uninit(&out_shape, DType::F32)? };
        let matrix_shape = Shape::from(vec![rows, cols]);
        let matrix_contiguous = Layout::contiguous(matrix_shape.clone());
        let rank = layout.dims().len();
        let matrix_stride = vec![layout.stride()[rank - 2], layout.stride()[rank - 1]];
        for batch_idx in 0..batch {
            let matrix_layout = Layout::new(
                matrix_shape.clone(),
                matrix_stride.clone(),
                Self::rank_gt4_batch_start_offset(layout, batch_idx),
            );
            let mut matrix = unsafe { self.device.alloc_uninit(&matrix_shape, self.dtype)? };
            self.copy_strided_src(&mut matrix, 0, &matrix_layout)?;
            let matrix_f32 = matrix.to_dtype(&matrix_contiguous, DType::F32)?;
            matrix_f32.copy_strided_src(&mut out, batch_idx * rows * cols, &matrix_contiguous)?;
        }
        Ok(out)
    }

    /// F32 hub fallback for F16/BF16 reduce on adapters/shapes where the
    /// native kernels cannot run (F16 without shader-f16, or strided-kernel
    /// shape limits). ArgMax/ArgMin already return U32 indices, so the result
    /// is not converted back.
    fn reduce_via_f32(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let src_f32 = self.materialize_to_f32(layout)?;
        let contiguous = Layout::contiguous(layout.shape());
        let reduced = src_f32.reduce_op(op, &contiguous, reduce_dims)?;
        if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            return Ok(reduced);
        }
        let mut out_dims = layout.dims().to_vec();
        for &dim in reduce_dims {
            out_dims[dim] = 1;
        }
        let out_layout = Layout::contiguous(Shape::from(out_dims));
        reduced.to_dtype(&out_layout, self.dtype)
    }

    fn bf16_unary_via_f32(
        &self,
        layout: &Layout,
        f: impl FnOnce(&Self, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        let f32_storage = self.materialize_to_f32(layout)?;
        let contiguous = if layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(layout))
        } else {
            Layout::contiguous(layout.shape())
        };
        let out_f32 = f(&f32_storage, &contiguous)?;
        out_f32.to_dtype(&contiguous, DType::BF16)
    }

    fn bf16_binary_via_f32(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        f: impl FnOnce(&Self, &Self, &Layout, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        if rhs.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "wgpu bf16 binary").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op: "bf16 binary",
                }
                .bt()
            })?;
        let lhs_f32 = self.materialize_to_f32(lhs_layout)?;
        let rhs_f32 = rhs.materialize_to_f32(rhs_layout)?;
        let lhs_contiguous = if lhs_layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(lhs_layout))
        } else {
            Layout::contiguous(lhs_layout.shape())
        };
        let rhs_contiguous = if rhs_layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(rhs_layout))
        } else {
            Layout::contiguous(rhs_layout.shape())
        };
        let out_f32 = f(&lhs_f32, &rhs_f32, &lhs_contiguous, &rhs_contiguous)?;
        out_f32.to_dtype(&lhs_contiguous, DType::BF16)
    }

    fn f8e4m3_unary_via_f32(
        &self,
        layout: &Layout,
        f: impl FnOnce(&Self, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        // f8 casts go through the decode shader, not copy_strided_src (no
        // f8 support there, and 1-byte elements break COPY_BUFFER alignment).
        let f32_storage = self.to_dtype(layout, DType::F32)?;
        let contiguous = if layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(layout))
        } else {
            Layout::contiguous(layout.shape())
        };
        let out_f32 = f(&f32_storage, &contiguous)?;
        out_f32.to_dtype(&contiguous, DType::F8E4M3)
    }

    fn f8e4m3_binary_via_f32(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        f: impl FnOnce(&Self, &Self, &Layout, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        if rhs.dtype != DType::F8E4M3 {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "wgpu f8e4m3 binary").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op: "f8e4m3 binary",
                }
                .bt()
            })?;
        let lhs_f32 = self.to_dtype(lhs_layout, DType::F32)?;
        let rhs_f32 = rhs.to_dtype(rhs_layout, DType::F32)?;
        let lhs_contiguous = if lhs_layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(lhs_layout))
        } else {
            Layout::contiguous(lhs_layout.shape())
        };
        let rhs_contiguous = if rhs_layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(rhs_layout))
        } else {
            Layout::contiguous(rhs_layout.shape())
        };
        let out_f32 = f(&lhs_f32, &rhs_f32, &lhs_contiguous, &rhs_contiguous)?;
        out_f32.to_dtype(&lhs_contiguous, DType::F8E4M3)
    }

    fn gpu_resident_via_f32(
        &self,
        layout: &Layout,
        out_shape: &Shape,
        op_name: &'static str,
        f: impl FnOnce(&Self, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        let src_dtype = self.dtype;
        match src_dtype {
            DType::F32 => f(self, layout),
            DType::F16 | DType::BF16 => {
                let src_f32 = self.materialize_to_f32(layout)?;
                let src_f32_l = Layout::contiguous(layout.shape());
                let out_f32 = f(&src_f32, &src_f32_l)?;
                let out_l = Layout::contiguous(out_shape);
                out_f32.to_dtype(&out_l, src_dtype)
            }
            _ => Err(Error::UnsupportedDTypeForOp(src_dtype, op_name).bt()),
        }
    }

    /// f32 hub for conv ops that lack a native-dtype shader. As of the
    /// native F16/BF16 conv work (2687d26a / 187b3cd2), conv1d/conv2d and
    /// conv_transpose1d/2d run native kernels for F32/F16(SHADER_F16)/BF16, so
    /// this hub is only reached for F16 on adapters without SHADER_F16
    /// (GPUEmulated: f32 round-trip) and for non-native dtypes (typed error).
    fn cuda_parity_conv_via_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        out_shape: &Shape,
        op_name: &'static str,
        f: impl FnOnce(&Self, &Layout, &Self, &Layout) -> Result<Self>,
    ) -> Result<Self> {
        let src_dtype = self.dtype;
        if kernel.dtype != src_dtype {
            return Err(Error::UnsupportedDTypeForOp(kernel.dtype, op_name).bt());
        }
        match src_dtype {
            DType::F32 => f(self, layout, kernel, kernel_l),
            DType::F16 | DType::BF16 => {
                let input_f32 = self.materialize_to_f32(layout)?;
                let kernel_f32 = kernel.materialize_to_f32(kernel_l)?;
                let input_l = Layout::contiguous(layout.shape());
                let kernel_l = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
                    kernel_l.clone()
                } else {
                    Layout::contiguous(kernel_l.shape())
                };
                let out_f32 = f(&input_f32, &input_l, &kernel_f32, &kernel_l)?;
                let out_l = Layout::contiguous(out_shape);
                out_f32.to_dtype(&out_l, src_dtype)
            }
            _ => Err(Error::UnsupportedDTypeForOp(src_dtype, op_name).bt()),
        }
    }

    // Strided same-dtype copy for dtypes WGSL cannot address as scalars:
    // U8 elements are packed four-per-u32-word, F16/BF16/I16 two-per-u32-word,
    // and I64/F64 elements are lo/hi word pairs. F16 is handled here as raw
    // bits so it works on adapters without `SHADER_F16`. The destination is
    // written contiguously starting at dst_offset.
    fn run_emulated_strided_copy_into(
        &self,
        layout: &Layout,
        dst: &Self,
        dst_offset: usize,
    ) -> Result<()> {
        let count = layout.shape().elem_count();
        if count == 0 {
            return Ok(());
        }
        let (src_dims, src_strides) = dims4(layout)?;
        let body = match self.dtype {
            DType::F16 | DType::BF16 | DType::I16 => {
                // One thread per packed 16-bit output word: gathers two strided
                // source halfwords, so concurrent threads never share a word.
                r#"
    if (gid.x >= params.ne) { return; }
    let wi = params.elem_base + gid.x;
    let word_idx = params.offset_dst / 2u + wi;
    let word_base = word_idx * 2u;
    if (word_base >= params.offset_dst + params.ne_total) { return; }
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 2u; lane = lane + 1u) {
        let elem_idx = word_base + lane;
        var bits: u32;
        if (elem_idx >= params.offset_dst && elem_idx < params.offset_dst + params.ne_total) {
            let logical_idx = elem_idx - params.offset_dst;
            let e = params.offset_src + src_index(logical_idx);
            bits = (src[e / 2u] >> (16u * (e % 2u))) & 0xffffu;
        } else {
            bits = (dst[word_idx] >> (16u * lane)) & 0xffffu;
        }
        w = w | (bits << (16u * lane));
    }
    dst[word_idx] = w;
"#
            }
            DType::U8 => {
                // One thread per packed output word: gathers four strided
                // source bytes, so concurrent threads never share a word.
                // Bytes past ne_total in the final word are merged from the
                // existing destination so neighbors in dst are not clobbered.
                r#"
    if (gid.x >= params.ne) { return; }
    let wi = params.elem_base + gid.x;
    let base = wi * 4u;
    if (base >= params.ne_total) { return; }
    let word_idx = params.offset_dst / 4u + wi;
    var w: u32 = 0u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let logical_idx = base + lane;
        var b: u32;
        if (logical_idx < params.ne_total) {
            let e = params.offset_src + src_index(logical_idx);
            b = (src[e / 4u] >> (8u * (e % 4u))) & 0xffu;
        } else {
            b = (dst[word_idx] >> (8u * lane)) & 0xffu;
        }
        w = w | (b << (8u * lane));
    }
    dst[word_idx] = w;
"#
            }
            DType::I64 | DType::F64 => {
                r#"
    if (gid.x >= params.ne) { return; }
    let i = params.elem_base + gid.x;
    if (i >= params.ne_total) { return; }
    let e = params.offset_src + src_index(i);
    let d = params.offset_dst + i;
    dst[2u * d] = src[2u * e];
    dst[2u * d + 1u] = src[2u * e + 1u];
"#
            }
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "wgpu emulated strided copy").bt())
            }
        };
        let shader = cached_shader_source(32, "emulated_strided_copy", self.dtype, || {
            Ok(format!(
                r#"
struct Params {{
    ne: u32,
    ne_total: u32,
    offset_src: u32,
    offset_dst: u32,
    stride_src0: u32,
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    elem_base: u32,
    src_ne0: u32,
    src_ne1: u32,
    src_ne2: u32,
}};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn src_index(_i: u32) -> u32 {{
    var i = _i;
    let i3 = i / (params.src_ne2 * params.src_ne1 * params.src_ne0);
    i = i % (params.src_ne2 * params.src_ne1 * params.src_ne0);
    let i2 = i / (params.src_ne1 * params.src_ne0);
    i = i % (params.src_ne1 * params.src_ne0);
    let i1 = i / params.src_ne0;
    let i0 = i % params.src_ne0;
    return i0 * params.stride_src0 + i1 * params.stride_src1 +
           i2 * params.stride_src2 + i3 * params.stride_src3;
}}

@compute @workgroup_size({WG_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{{body}}}
"#
            ))
        })?;
        if self.dtype == DType::U8
            && (!layout.start_offset().is_multiple_of(4) || !dst_offset.is_multiple_of(4))
        {
            // Byte-level sub-word offsets would force read-modify-write on
            // shared destination words; keep that case on the safe path.
            return Err(unsupported("emulated u8 copy with sub-word offset"));
        }
        let work_items = match self.dtype {
            DType::F16 | DType::BF16 | DType::I16 => (dst_offset % 2 + count).div_ceil(2),
            DType::U8 => count.div_ceil(4),
            _ => count,
        };
        let max_workgroups = wgpu_dispatch_wg_cap(&self.device) as usize;
        let max_work_items = max_workgroups * WG_SIZE as usize;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let count_u32: u32 = count.try_into()?;
        let mut wi_base = 0usize;
        while wi_base < work_items {
            let chunk_wi = (work_items - wi_base).min(max_work_items);
            let params = EmulatedStridedCopyParams {
                ne: chunk_wi.try_into()?,
                ne_total: count_u32,
                offset_src: layout.start_offset().try_into()?,
                offset_dst: dst_offset.try_into()?,
                stride_src0: src_strides[0],
                stride_src1: src_strides[1],
                stride_src2: src_strides[2],
                stride_src3: src_strides[3],
                elem_base: wi_base.try_into()?,
                src_ne0: src_dims[0],
                src_ne1: src_dims[1],
                src_ne2: src_dims[2],
            };
            // Per-chunk ring slot so in-flight dispatches never share a slot's last write.
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                buffer_binding(2, &param_buffer),
            ];
            let workgroups: u32 = chunk_wi.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
            self.device.run_compute(
                &shader,
                &entries,
                &bindings,
                workgroups,
                "candle-wgpu-emulated-copy",
            )?;
            wi_base += chunk_wi;
        }
        Ok(())
    }

    /// Byte-exact copy2d for U8 regions whose byte offsets/size are not
    /// multiples of `COPY_BUFFER_ALIGNMENT` (4). One dispatch per byte with
    /// atomic word updates (see `u8_unaligned_copy2d_wgsl`): every destination
    /// byte is written exactly once, and disjoint-byte atomics keep invocations
    /// sharing a u32 destination word from clobbering each other. Dispatches go
    /// through the active batch as computes, so program order with the pending
    /// dispatches queued before this call is preserved.
    #[allow(clippy::too_many_arguments)]
    fn run_u8_unaligned_copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        let total_bytes = d1 * d2;
        if total_bytes == 0 {
            return Ok(());
        }
        let shader = u8_unaligned_copy2d_wgsl();
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let max_workgroups = wgpu_dispatch_wg_cap(&self.device) as usize;
        let max_work_items = max_workgroups * WG_SIZE as usize;
        let n_bytes_u32: u32 = total_bytes.try_into()?;
        let mut wi_base = 0usize;
        while wi_base < total_bytes {
            let chunk_wi = (total_bytes - wi_base).min(max_work_items);
            let params = U8UnalignedCopy2dParams {
                elem_base: wi_base.try_into()?,
                n_bytes: n_bytes_u32,
                src_offset: src_offset.try_into()?,
                dst_offset: dst_offset.try_into()?,
                d1: d1.try_into()?,
                d2: d2.try_into()?,
                src_stride1: src_stride1.try_into()?,
                dst_stride1: dst_stride1.try_into()?,
            };
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                buffer_binding(2, &param_buffer),
            ];
            let workgroups: u32 = chunk_wi.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
            self.device.run_compute(
                &shader,
                &entries,
                &bindings,
                workgroups,
                "candle-wgpu-u8-copy2d",
            )?;
            wi_base += chunk_wi;
        }
        Ok(())
    }

    fn run_f64_f32_cast(&self, layout: &Layout, dst_dtype: DType) -> Result<Self> {
        if !matches!(
            (self.dtype, dst_dtype),
            (DType::F32, DType::F64) | (DType::F64, DType::F32) | (DType::F64, DType::F64)
        ) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu f64 cast").bt());
        }
        if !layout.is_contiguous() {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous = Layout::contiguous(layout.shape());
            return materialized.run_f64_f32_cast(&contiguous, dst_dtype);
        }
        let ne = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), dst_dtype)? };
        let body = match (self.dtype, dst_dtype) {
            (DType::F32, DType::F64) => {
                r#"
    if (linear >= params.ne) { return; }
    let sidx = params.offset_src + linear;
    let words = f32_to_f64_words(src[sidx]);
    dst[2u * linear] = words.x;
    dst[2u * linear + 1u] = words.y;
"#
            }
            (DType::F64, DType::F32) => {
                r#"
    if (linear >= params.ne) { return; }
    let sidx = params.offset_src + linear;
    dst[linear] = f64_to_f32_bits(src[2u * sidx], src[2u * sidx + 1u]);
"#
            }
            (DType::F64, DType::F64) => {
                r#"
    if (linear >= params.ne) { return; }
    let sidx = params.offset_src + linear;
    dst[2u * linear] = src[2u * sidx];
    dst[2u * linear + 1u] = src[2u * sidx + 1u];
"#
            }
            _ => unreachable!(),
        };
        let shader = format!(
            r#"
struct Params {{
    ne: u32,
    wg_base: u32,
    chunk_wi: u32,
    offset_src: u32,
}};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn highest_bit(v: u32) -> u32 {{
    var out = 0u;
    for (var bit = 0u; bit < 23u; bit = bit + 1u) {{
        if ((v & (1u << bit)) != 0u) {{
            out = bit;
        }}
    }}
    return out;
}}

fn shift_left_words(v: u32, shift: u32) -> vec2<u32> {{
    if (shift >= 32u) {{
        return vec2<u32>(0u, v << (shift - 32u));
    }}
    return vec2<u32>(v << shift, v >> (32u - shift));
}}

fn f32_to_f64_words(bits: u32) -> vec2<u32> {{
    let sign = bits >> 31u;
    let exp = (bits >> 23u) & 0xffu;
    let frac = bits & 0x7fffffu;
    if (exp == 0xffu) {{
        let nan_hi = select(0u, 0x80000u | (frac >> 3u), frac != 0u);
        return vec2<u32>(frac << 29u, (sign << 31u) | (0x7ffu << 20u) | nan_hi);
    }}
    if (exp == 0u) {{
        if (frac == 0u) {{
            return vec2<u32>(0u, sign << 31u);
        }}
        let h = highest_bit(frac);
        let exp64 = h + 874u;
        let rem = frac ^ (1u << h);
        let words = shift_left_words(rem, 52u - h);
        return vec2<u32>(words.x, (sign << 31u) | (exp64 << 20u) | (words.y & 0xfffffu));
    }}
    let exp64 = exp + 896u;
    return vec2<u32>(frac << 29u, (sign << 31u) | (exp64 << 20u) | (frac >> 3u));
}}

fn round_shift_right_words(hi: u32, lo: u32, shift: u32) -> u32 {{
    var base = 0u;
    var guard = false;
    var sticky = false;
    if (shift < 32u) {{
        base = (hi << (32u - shift)) | (lo >> shift);
        guard = ((lo >> (shift - 1u)) & 1u) != 0u;
        sticky = (lo & ((1u << (shift - 1u)) - 1u)) != 0u;
    }} else if (shift == 32u) {{
        base = hi;
        guard = (lo & 0x80000000u) != 0u;
        sticky = (lo & 0x7fffffffu) != 0u;
    }} else {{
        let s = shift - 32u;
        base = hi >> s;
        guard = ((hi >> (s - 1u)) & 1u) != 0u;
        sticky = ((hi & ((1u << (s - 1u)) - 1u)) != 0u) || (lo != 0u);
    }}
    if (guard && (sticky || ((base & 1u) != 0u))) {{
        base = base + 1u;
    }}
    return base;
}}

fn f64_to_f32_bits(lo: u32, hi: u32) -> u32 {{
    let sign = hi >> 31u;
    let exp = (hi >> 20u) & 0x7ffu;
    let frac_hi = hi & 0xfffffu;
    if (exp == 0x7ffu) {{
        let is_nan = (frac_hi != 0u) || (lo != 0u);
        let payload = select(0u, 0x400000u | ((frac_hi << 3u) | (lo >> 29u)), is_nan);
        return (sign << 31u) | 0x7f800000u | payload;
    }}
    if (exp == 0u) {{
        return sign << 31u;
    }}
    let exp32_signed = i32(exp) - 1023 + 127;
    let sig_hi = (1u << 20u) | frac_hi;
    if (exp32_signed >= 255) {{
        return (sign << 31u) | 0x7f800000u;
    }}
    if (exp32_signed <= 0) {{
        if (exp32_signed < -23) {{
            return sign << 31u;
        }}
        let shift = u32(30 - exp32_signed);
        let mant = round_shift_right_words(sig_hi, lo, shift);
        if (mant >= (1u << 23u)) {{
            return (sign << 31u) | (1u << 23u);
        }}
        return (sign << 31u) | mant;
    }}
    var mant24 = (1u << 23u) | (frac_hi << 3u) | (lo >> 29u);
    let rem = lo & 0x1fffffffu;
    if ((rem > 0x10000000u) || (rem == 0x10000000u && ((mant24 & 1u) != 0u))) {{
        mant24 = mant24 + 1u;
    }}
    var exp32 = u32(exp32_signed);
    if (mant24 == (1u << 24u)) {{
        mant24 = 1u << 23u;
        exp32 = exp32 + 1u;
        if (exp32 >= 255u) {{
            return (sign << 31u) | 0x7f800000u;
        }}
    }}
    return (sign << 31u) | (exp32 << 23u) | (mant24 & 0x7fffffu);
}}

@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let linear = gid.x + gid.y * num_wg.x * {WG_SIZE};
{body}
}}
"#
        );
        let params = F64CastParams {
            ne: ne.try_into()?,
            wg_base: 0,
            chunk_wi: 0,
            offset_src: layout.start_offset().try_into()?,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let workgroups: u32 = ne.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-f64-cast",
        )?;
        Ok(dst)
    }

    fn run_copy_into(
        &self,
        layout: &Layout,
        dst: &Self,
        dst_offset: usize,
        shader: &str,
    ) -> Result<()> {
        self.run_copy_into_with_dst_strides(layout, dst, dst_offset, None, shader)
    }

    /// Like `run_copy_into` but allows a non-contiguous destination: the copy
    /// shader reads `stride_dst*` from the params, so a strided destination
    /// (e.g. `copy2d` rows landing inside a wider cat output) is expressed as
    /// innermost-first strides instead of `d1 * d1` separate
    /// `copy_buffer_to_buffer` commands.
    fn run_copy_into_with_dst_strides(
        &self,
        layout: &Layout,
        dst: &Self,
        dst_offset: usize,
        dst_strides_override: Option<[u32; 4]>,
        shader: &str,
    ) -> Result<()> {
        let count = layout.shape().elem_count();
        if count == 0 {
            return Ok(());
        }

        let max_workgroups = wgpu_dispatch_wg_cap(&self.device) as usize;
        let max_elems_per_dispatch = max_workgroups * WG_SIZE as usize;
        // Linear chunking assumes a flat contiguous destination; a strided
        // destination override must take the decomposed-strides path.
        let chunk_linear = dst_strides_override.is_none()
            && count > max_elems_per_dispatch
            && layout.is_contiguous();

        let (src_dims, src_strides) = dims4(layout)?;
        let dst_strides = dst_strides_override.unwrap_or_else(|| contiguous_strides(src_dims));
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];

        let mut processed = 0usize;
        while processed < count {
            let chunk = (count - processed).min(max_elems_per_dispatch);
            let params = if chunk_linear {
                CopyParams {
                    ne: chunk.try_into()?,
                    offset_src: (layout.start_offset() + processed).try_into()?,
                    offset_dst: (dst_offset + processed).try_into()?,
                    stride_src0: 1,
                    stride_src1: 0,
                    stride_src2: 0,
                    stride_src3: 0,
                    stride_dst0: 1,
                    stride_dst1: 0,
                    stride_dst2: 0,
                    stride_dst3: 0,
                    src_ne0: chunk.try_into()?,
                    src_ne1: 1,
                    src_ne2: 1,
                    dst_ne0: chunk.try_into()?,
                    dst_ne1: 1,
                    dst_ne2: 1,
                    elem_base: 0,
                }
            } else {
                CopyParams {
                    ne: chunk.try_into()?,
                    offset_src: layout.start_offset().try_into()?,
                    offset_dst: dst_offset.try_into()?,
                    stride_src0: src_strides[0],
                    stride_src1: src_strides[1],
                    stride_src2: src_strides[2],
                    stride_src3: src_strides[3],
                    stride_dst0: dst_strides[0],
                    stride_dst1: dst_strides[1],
                    stride_dst2: dst_strides[2],
                    stride_dst3: dst_strides[3],
                    src_ne0: src_dims[0],
                    src_ne1: src_dims[1],
                    src_ne2: src_dims[2],
                    dst_ne0: src_dims[0],
                    dst_ne1: src_dims[1],
                    dst_ne2: src_dims[2],
                    elem_base: processed.try_into()?,
                }
            };
            // Fresh ring slot per chunk so deferred multi-dispatch never
            // shares one uniform's last write.
            const _: () = assert!(size_of::<CopyParams>() <= 256);
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                buffer_binding(2, &param_buffer),
            ];
            let workgroups: u32 = chunk.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
            self.device
                .run_compute(shader, &entries, &bindings, workgroups, "candle-wgpu-copy")?;
            processed += chunk;
        }
        Ok(())
    }

    fn run_argmax_last_dim(&self, layout: &Layout) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return Ok(unsafe {
                self.device
                    .alloc_uninit(&Shape::from(&[] as &[usize]), DType::U32)?
            });
        }
        let ne0 = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::U32)? };
        let params = ArgMaxParams {
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            ne0: ne0.try_into()?,
            _pad0: 0,
        };
        const _: () = assert!(size_of::<ArgMaxParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::argmax_shader(WG_SIZE)
            .ok_or_else(|| Error::Msg("wgpu shader argmax.wgsl not embedded".into()).bt())?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.try_into()?,
            "candle-wgpu-argmax",
        )?;
        Ok(dst)
    }

    /// Rank>4 reduce: see the comment at the dispatch site in `reduce_op`.
    /// Strided views are materialized first (`copy_strided_src`'s rank>4
    /// branch compact-collapses, which preserves row-major element order);
    /// each requested dim is then reduced through an equivalent contiguous
    /// [outer, span, inner] rank-3 view, one dim at a time.
    fn run_reduce_rank_gt4(
        &self,
        op: ReduceOp,
        layout: &Layout,
        reduce_dims: &[usize],
    ) -> Result<Self> {
        let rank = layout.dims().len();
        if reduce_dims.is_empty() {
            return self.try_clone(layout);
        }
        for &dim in reduce_dims {
            if dim >= rank {
                crate::bail!("wgpu backend op reduce got out-of-range dim {dim} for rank {rank}")
            }
        }
        let mut materialized;
        let src: &Self = if layout.is_contiguous() && layout.start_offset() == 0 {
            self
        } else {
            materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            &materialized
        };
        let mut cur_dims = layout.dims().to_vec();
        let mut sorted: Vec<usize> = reduce_dims.to_vec();
        sorted.sort_unstable();
        let mut current: Option<Self> = None;
        for &dim in &sorted {
            if cur_dims[dim] == 1 {
                continue;
            }
            let outer: usize = cur_dims[..dim].iter().product();
            let span = cur_dims[dim];
            let inner: usize = cur_dims[dim + 1..].iter().product();
            let flat = Layout::contiguous(Shape::from(vec![outer, span, inner]));
            let reduced = <Self as BackendStorage>::reduce_op(
                current.as_ref().unwrap_or(src),
                op,
                &flat,
                &[1],
            )?;
            cur_dims[dim] = 1;
            current = Some(reduced);
        }
        match current {
            Some(v) => Ok(v),
            // Every reduced dim already had length 1: the values are unchanged.
            None => src.try_clone(&Layout::contiguous(Shape::from(cur_dims))),
        }
    }
    fn run_reduce_extrema_last_dim(&self, layout: &Layout, op: ReduceOp) -> Result<Self> {
        let mut materialized_storage;
        let materialized_layout;
        let src;
        let src_layout;
        if layout.is_contiguous() && layout.start_offset() == 0 {
            src = self;
            src_layout = layout;
        } else {
            materialized_storage = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized_storage, 0, layout)?;
            materialized_layout = Layout::contiguous(layout.shape());
            src = &materialized_storage;
            src_layout = &materialized_layout;
        }

        let rank = src_layout.dims().len();
        let mut ids_dims = src_layout.dims().to_vec();
        ids_dims[rank - 1] = 1;
        let ids_layout = Layout::contiguous(Shape::from(ids_dims));

        match op {
            ReduceOp::ArgMax => src.run_argmax_last_dim(src_layout),
            ReduceOp::Max => {
                let ids = src.run_argmax_last_dim(src_layout)?;
                <Self as BackendStorage>::gather(src, src_layout, &ids, &ids_layout, rank - 1)
            }
            ReduceOp::ArgMin | ReduceOp::Min => {
                let shader = unary_shader("neg", DType::F32)?;
                let neg = src.run_unary_like(src_layout, &shader, "candle-wgpu-reduce-neg")?;
                let neg_layout = Layout::contiguous(src_layout.shape());
                let ids = neg.run_argmax_last_dim(&neg_layout)?;
                if op == ReduceOp::ArgMin {
                    Ok(ids)
                } else {
                    <Self as BackendStorage>::gather(src, src_layout, &ids, &ids_layout, rank - 1)
                }
            }
            ReduceOp::Sum => {
                let rank = layout.dims().len();
                let perm = (0..rank)
                    .filter(|&i| i != rank - 1)
                    .chain(std::iter::once(rank - 1));
                let perm = perm.collect::<Vec<_>>();
                let perm_shape = perm.iter().map(|&i| layout.dims()[i]).collect::<Vec<_>>();
                let perm_stride = perm.iter().map(|&i| layout.stride()[i]).collect::<Vec<_>>();
                let perm_layout = Layout::new(
                    Shape::from(perm_shape.clone()),
                    perm_stride,
                    layout.start_offset(),
                );
                let mut permuted = unsafe {
                    self.device
                        .alloc_uninit(&Shape::from(perm_shape.clone()), self.dtype)?
                };
                <Self as BackendStorage>::copy_strided_src(self, &mut permuted, 0, &perm_layout)?;
                let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
                <Self as BackendStorage>::reduce_op(&permuted, op, &permuted_layout, &[rank - 1])
            }
        }
    }

    /// Strided last-dim reduce for f32 without a materialize pass: the reduce
    /// kernels read the reduced-dim stride from the params, so a transposed or
    /// sliced view is reduced in one dispatch instead of copy-then-reduce.
    /// Returns `None` when the shape does not fit the kernel (rank > 4, dims
    /// outside u32, empty rows) and the caller must use the general path.
    fn try_reduce_rows_strided(
        &self,
        op: ReduceOp,
        layout: &Layout,
        dim: usize,
    ) -> Result<Option<Self>> {
        let rank = layout.dims().len();
        if rank == 0 || rank > 4 || dim >= rank {
            return Ok(None);
        }
        let ne0: u32 = match layout.dims()[dim].try_into() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        let stride_src0: u32 = match layout.stride()[dim].try_into() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if ne0 == 0 || ne0 < 2 {
            // ne0 == 1 is handled by the identity path in reduce_op; a
            // workgroup-per-row kernel would spend more on launches than on
            // the reduction itself.
            return Ok(None);
        }
        // Outer dims innermost-first, padded to the kernel's 3-slot layout.
        // A padded slot keeps len 1 / stride 0: its index is always 0, so the
        // stride never contributes.
        let mut outer_dims = [1u32; 3];
        let mut outer_strides = [0u32; 3];
        let mut rows: u64 = 1;
        let mut slots = 0;
        for i in (0..rank).rev() {
            if i == dim {
                continue;
            }
            if slots >= 3 {
                return Ok(None);
            }
            let d: u32 = match layout.dims()[i].try_into() {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            let s: u32 = match layout.stride()[i].try_into() {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            outer_dims[slots] = d;
            outer_strides[slots] = s;
            rows *= d as u64;
            slots += 1;
        }
        if rows == 0 || rows > u32::MAX as u64 {
            return Ok(None);
        }
        let offset_src: u32 = match layout.start_offset().try_into() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        let (is_arg, mode) = match op {
            ReduceOp::Sum => (false, 0u32),
            ReduceOp::Max => (false, 1u32),
            ReduceOp::Min => (false, 2u32),
            ReduceOp::ArgMax => (true, 0u32),
            ReduceOp::ArgMin => (true, 1u32),
        };
        let f16_native = wgpu_shader_f16_enabled(&self.device);
        let shader = if is_arg {
            match self.dtype {
                DType::F32 => candle_wgpu_kernels::arg_reduce_rows_strided_shader(WG_SIZE),
                DType::F16 if f16_native => {
                    candle_wgpu_kernels::arg_reduce_rows_strided_shader_dtype(
                        candle_wgpu_kernels::DType::F16,
                        WG_SIZE,
                    )
                }
                DType::F16 => {
                    candle_wgpu_kernels::arg_reduce_rows_strided_f16_emulated_shader(WG_SIZE)
                }
                DType::BF16 => candle_wgpu_kernels::arg_reduce_rows_strided_bf16_shader(WG_SIZE),
                _ => None,
            }
        } else {
            match self.dtype {
                DType::F32 => candle_wgpu_kernels::reduce_rows_strided_shader(WG_SIZE),
                DType::F16 if f16_native => candle_wgpu_kernels::reduce_rows_strided_shader_dtype(
                    candle_wgpu_kernels::DType::F16,
                    WG_SIZE,
                ),
                DType::F16 => candle_wgpu_kernels::reduce_rows_strided_f16_emulated_shader(WG_SIZE),
                DType::BF16 => candle_wgpu_kernels::reduce_rows_strided_bf16_shader(WG_SIZE),
                _ => None,
            }
        }
        .ok_or_else(|| {
            Error::Msg("wgpu shader reduce_rows_strided.wgsl not embedded".into()).bt()
        })?;
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[dim] = 1;
        let dst = unsafe {
            self.device.alloc_uninit(
                &Shape::from(dst_dims),
                if is_arg { DType::U32 } else { self.dtype },
            )?
        };
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let max_workgroups = wgpu_dispatch_wg_cap(&self.device);
        let mut row_begin: u32 = 0;
        while row_begin < rows as u32 {
            let chunk_rows = ((rows as u32) - row_begin).min(max_workgroups);
            let params = StridedReduceParams {
                offset_src,
                offset_dst: 0,
                stride_src0,
                stride_src1: outer_strides[0],
                stride_src2: outer_strides[1],
                stride_src3: outer_strides[2],
                ne0,
                ne1: outer_dims[0],
                ne2: outer_dims[1],
                row_begin,
                mode,
                _pad0: 0,
            };
            const _: () = assert!(size_of::<StridedReduceParams>() <= 256);
            // Fresh uniform ring slot per chunk so deferred multi-dispatch
            // never shares one uniform's last write.
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &dst.buffer),
                buffer_binding(2, &param_buffer),
            ];
            self.device.run_compute(
                &shader,
                &entries,
                &bindings,
                chunk_rows,
                "candle-wgpu-reduce-strided",
            )?;
            row_begin += chunk_rows;
        }
        Ok(Some(dst))
    }

    fn run_reduce_non_last_dim(&self, op: ReduceOp, layout: &Layout, dim: usize) -> Result<Self> {
        let rank = layout.dims().len();
        let perm = (0..rank).filter(|&i| i != dim).chain(std::iter::once(dim));
        let perm = perm.collect::<Vec<_>>();
        let perm_shape = perm.iter().map(|&i| layout.dims()[i]).collect::<Vec<_>>();
        let perm_stride = perm.iter().map(|&i| layout.stride()[i]).collect::<Vec<_>>();
        let perm_layout = Layout::new(
            Shape::from(perm_shape.clone()),
            perm_stride,
            layout.start_offset(),
        );
        let mut permuted = unsafe {
            self.device
                .alloc_uninit(&Shape::from(perm_shape.clone()), self.dtype)?
        };
        <Self as BackendStorage>::copy_strided_src(self, &mut permuted, 0, &perm_layout)?;
        let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
        <Self as BackendStorage>::reduce_op(&permuted, op, &permuted_layout, &[rank - 1])
    }

    fn run_reduce_multi_dim(
        &self,
        op: ReduceOp,
        layout: &Layout,
        reduce_dims: &[usize],
    ) -> Result<Self> {
        let mut current_shape = layout.dims().to_vec();
        let mut current_layout = layout.clone();
        let mut current_storage = None;
        for &dim in reduce_dims {
            let src = current_storage.as_ref().unwrap_or(self);
            let reduced = <Self as BackendStorage>::reduce_op(src, op, &current_layout, &[dim])?;
            current_shape[dim] = 1;
            current_layout = Layout::contiguous(Shape::from(current_shape.clone()));
            current_storage = Some(reduced);
        }
        match current_storage {
            Some(v) => Ok(v),
            None => self.try_clone(layout),
        }
    }

    pub(crate) fn argsort_last_dim(
        &self,
        layout: &Layout,
        asc: bool,
        last_dim: usize,
    ) -> Result<Self> {
        // Widened keyed paths (GPU-resident, order preserving):
        // - U8/I16/I32 -> u32/i32 words; orderable-key comparison in shader.
        // - F16/BF16 -> decode to f32 (order preserving; NaN > +Inf kept).
        // - F8E4M3 -> raw bytes; decoded to f32 keys in shader.
        match self.dtype {
            DType::U8 => {
                let words = self.to_dtype(layout, DType::U32)?;
                return words.argsort_last_dim_typed(
                    &Layout::contiguous(layout.shape()),
                    asc,
                    last_dim,
                    WgpuArgsortDType::U8,
                );
            }
            DType::I16 | DType::I32 => {
                let words = self.to_dtype(layout, DType::I32)?;
                return words.argsort_last_dim_typed(
                    &Layout::contiguous(layout.shape()),
                    asc,
                    last_dim,
                    WgpuArgsortDType::I32,
                );
            }
            DType::F8E4M3 => {
                // Widen raw fp8 bytes to u32 words (GPU-resident), then sort
                // with in-shader fp8 decode to orderable f32 keys.
                let bytes = self.to_dtype(layout, DType::U8)?;
                let words = bytes.to_dtype(layout, DType::U32)?;
                return words.argsort_last_dim_typed(
                    &Layout::contiguous(layout.shape()),
                    asc,
                    last_dim,
                    WgpuArgsortDType::F8E4M3,
                );
            }
            DType::F16 | DType::BF16 => {
                let src_f32 = self.to_dtype(layout, DType::F32)?;
                let src_f32_layout = Layout::contiguous(layout.shape());
                return src_f32.argsort_last_dim_f32(&src_f32_layout, asc, last_dim);
            }
            _ => {}
        }
        match self.dtype {
            DType::F32 => self.argsort_last_dim_typed(layout, asc, last_dim, WgpuArgsortDType::F32),
            DType::U32 => self.argsort_last_dim_typed(layout, asc, last_dim, WgpuArgsortDType::U32),
            DType::I64 => self.argsort_last_dim_typed(layout, asc, last_dim, WgpuArgsortDType::I64),
            DType::F64 => self.argsort_last_dim_typed(layout, asc, last_dim, WgpuArgsortDType::F64),
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu argsort").bt()),
        }
    }

    fn argsort_last_dim_f32(&self, layout: &Layout, asc: bool, last_dim: usize) -> Result<Self> {
        self.argsort_last_dim_typed(layout, asc, last_dim, WgpuArgsortDType::F32)
    }

    fn argsort_last_dim_typed(
        &self,
        layout: &Layout,
        asc: bool,
        last_dim: usize,
        sort_dtype: WgpuArgsortDType,
    ) -> Result<Self> {
        let expected = match sort_dtype {
            WgpuArgsortDType::F32 => DType::F32,
            WgpuArgsortDType::U32 => DType::U32,
            WgpuArgsortDType::I64 => DType::I64,
            WgpuArgsortDType::F64 => DType::F64,
            WgpuArgsortDType::I32 => DType::I32,
            WgpuArgsortDType::U8 => DType::U32,
            WgpuArgsortDType::F8E4M3 => DType::U32,
        };
        if self.dtype != expected {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu argsort").bt());
        }
        if !(layout.is_contiguous() && layout.start_offset() == 0) {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized.argsort_last_dim_typed(
                &Layout::contiguous(layout.shape()),
                asc,
                last_dim,
                sort_dtype,
            );
        }
        let argsort_layout = layout;
        if last_dim == 0 {
            return Ok(unsafe { self.device.alloc_uninit(layout.shape(), DType::U32)? });
        }
        let workgroup_size = next_power_of_two_u32(last_dim.min(WG_SIZE as usize), "argsort")?;
        let (dims, strides) = dims4(argsort_layout)?;
        let count = argsort_layout.shape().elem_count();
        let nrows = count / last_dim;
        let dst = unsafe {
            self.device
                .alloc_uninit(argsort_layout.shape(), DType::U32)?
        };
        let dst_strides = contiguous_strides(dims);
        let npr = last_dim.div_ceil(workgroup_size as usize);
        let top_k = if npr == 1 {
            last_dim.try_into()?
        } else {
            workgroup_size
        };
        let params = ArgsortParams {
            offset_src: argsort_layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            stride_dst1: dst_strides[1],
            stride_dst2: dst_strides[2],
            stride_dst3: dst_strides[3],
            src_ne0: last_dim.try_into()?,
            ne1: dims[1],
            ne2: dims[2],
            ne0: last_dim.try_into()?,
            top_k,
            npr: npr.try_into()?,
            nrows: nrows.try_into()?,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = match sort_dtype {
            WgpuArgsortDType::F32 => candle_wgpu_kernels::argsort_shader(workgroup_size, asc)
                .ok_or_else(|| Error::Msg("wgpu shader argsort.wgsl not embedded".into()).bt())?,
            WgpuArgsortDType::U32 => candle_wgpu_kernels::argsort_u32_shader(workgroup_size, asc)
                .ok_or_else(|| {
                Error::Msg("wgpu shader argsort.wgsl not embedded".into()).bt()
            })?,
            WgpuArgsortDType::I64 => {
                candle_wgpu_kernels::ShaderSource::new(i64_argsort_wgsl(workgroup_size, asc))
            }
            WgpuArgsortDType::F64 => {
                candle_wgpu_kernels::ShaderSource::new(f64_argsort_wgsl(workgroup_size, asc))
            }
            WgpuArgsortDType::I32 => candle_wgpu_kernels::argsort_i32_shader(workgroup_size, asc)
                .ok_or_else(|| {
                Error::Msg("wgpu shader argsort.wgsl not embedded".into()).bt()
            })?,
            WgpuArgsortDType::U8 => candle_wgpu_kernels::argsort_u8_shader(workgroup_size, asc)
                .ok_or_else(|| Error::Msg("wgpu shader argsort.wgsl not embedded".into()).bt())?,
            WgpuArgsortDType::F8E4M3 => {
                candle_wgpu_kernels::argsort_f8e4m3_shader(workgroup_size, asc).ok_or_else(
                    || Error::Msg("wgpu shader argsort.wgsl not embedded".into()).bt(),
                )?
            }
        };
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            (npr * nrows).try_into()?,
            "candle-wgpu-argsort",
        )?;
        if npr == 1 {
            return Ok(dst);
        }

        let mut current = dst;
        let mut scratch = unsafe { self.device.alloc_uninit(layout.shape(), DType::U32)? };
        let idx_layout = Layout::contiguous(layout.shape());
        let mut len = workgroup_size as usize;
        while len < last_dim {
            let nm = last_dim.div_ceil(2 * len);
            self.run_argsort_merge_pass(
                &current,
                &scratch,
                layout,
                &idx_layout,
                asc,
                len,
                nm,
                nrows,
                sort_dtype,
            )?;
            std::mem::swap(&mut current, &mut scratch);
            len *= 2;
        }
        Ok(current)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_argsort_merge_pass(
        &self,
        idx_in: &Self,
        idx_out: &Self,
        layout: &Layout,
        idx_layout: &Layout,
        asc: bool,
        len: usize,
        nm: usize,
        nrows: usize,
        sort_dtype: WgpuArgsortDType,
    ) -> Result<()> {
        let (dims, strides) = dims4(layout)?;
        let (_, idx_strides) = dims4(idx_layout)?;
        let params = ArgsortMergeParams {
            offset_src: layout.start_offset().try_into()?,
            offset_in: 0,
            offset_out: 0,
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            stride_idx1: idx_strides[1],
            stride_idx2: idx_strides[2],
            stride_idx3: idx_strides[3],
            stride_out1: idx_strides[1],
            stride_out2: idx_strides[2],
            stride_out3: idx_strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            top_k: dims[0],
            len: len.try_into()?,
            nm: nm.try_into()?,
            nrows: nrows.try_into()?,
            _pad0: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &idx_in.buffer),
            buffer_binding(2, &idx_out.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = match (self.dtype, sort_dtype) {
            // F8E4M3 keys live in u32 words (one byte each) and need the
            // decode+orderable transform; plain U32/U8 keys are identity.
            (DType::U32, WgpuArgsortDType::F8E4M3) => {
                candle_wgpu_kernels::argsort_f8e4m3_merge_shader(WG_SIZE, asc).ok_or_else(|| {
                    Error::Msg("wgpu shader argsort_merge.wgsl not embedded".into()).bt()
                })?
            }
            (DType::U32, _) => candle_wgpu_kernels::argsort_u32_merge_shader(WG_SIZE, asc)
                .ok_or_else(|| {
                    Error::Msg("wgpu shader argsort_merge.wgsl not embedded".into()).bt()
                })?,
            (DType::I64, _) => candle_wgpu_kernels::ShaderSource::new(i64_argsort_merge_wgsl(asc)),
            (DType::F64, _) => candle_wgpu_kernels::ShaderSource::new(f64_argsort_merge_wgsl(asc)),
            (DType::I32, _) => candle_wgpu_kernels::argsort_i32_merge_shader(WG_SIZE, asc)
                .ok_or_else(|| {
                    Error::Msg("wgpu shader argsort_merge.wgsl not embedded".into()).bt()
                })?,
            _ => candle_wgpu_kernels::argsort_merge_shader(WG_SIZE, asc).ok_or_else(|| {
                Error::Msg("wgpu shader argsort_merge.wgsl not embedded".into()).bt()
            })?,
        };
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            (nm * nrows).try_into()?,
            "candle-wgpu-argsort-merge",
        )?;
        Ok(())
    }

    fn run_cumsum_last_dim(&self, layout: &Layout) -> Result<Self> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu cumsum").bt());
        }
        if !layout.is_contiguous() {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized.run_cumsum_last_dim(&Layout::contiguous(layout.shape()));
        }
        let cumsum_layout = layout;
        let ne0 = *cumsum_layout
            .dims()
            .last()
            .ok_or_else(|| Error::Msg("cumsum scalar".into()))?;
        // Empty tensors (including a zero-length last dim) have no rows to
        // scan; dividing elem_count by ne0 would divide by zero. Match CPU:
        // return an empty tensor of the same shape without dispatching.
        if cumsum_layout.shape().elem_count() == 0 || ne0 == 0 {
            return unsafe { self.device.alloc_uninit(cumsum_layout.shape(), self.dtype) };
        }
        let rows = cumsum_layout.shape().elem_count() / ne0;
        let dst = unsafe {
            self.device
                .alloc_uninit(cumsum_layout.shape(), self.dtype)?
        };
        let params = CumsumParams {
            offset_src: cumsum_layout.start_offset().try_into()?,
            offset_dst: 0,
            ne0: ne0.try_into()?,
            _pad0: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = match self.dtype {
            DType::F32 => candle_wgpu_kernels::cumsum_shader(WG_SIZE),
            DType::F16 if wgpu_shader_f16_enabled(&self.device) => {
                candle_wgpu_kernels::cumsum_shader_dtype(candle_wgpu_kernels::DType::F16, WG_SIZE)
            }
            DType::F16 => candle_wgpu_kernels::cumsum_f16_emulated_shader(WG_SIZE),
            DType::BF16 => candle_wgpu_kernels::cumsum_bf16_shader(WG_SIZE),
            _ => None,
        }
        .ok_or_else(|| Error::Msg("wgpu shader cumsum.wgsl not embedded".into()).bt())?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.try_into()?,
            "candle-wgpu-cumsum",
        )?;
        Ok(dst)
    }

    pub fn softmax_last_dim(&self, layout: &Layout) -> Result<Self> {
        // Softmax spans only the last dim; flattening any rank>4 leading dims
        // into [rows, last_dim] preserves CPU semantics (W12 rank>4 consistency
        // with rms_norm/layer_norm/reduce).
        if layout.dims().len() > 4 {
            let mut materialized;
            let (src, flat_offset): (&Self, usize) = if layout.is_contiguous() {
                (self, layout.start_offset())
            } else {
                materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                (&materialized, 0)
            };
            let last = layout.dims()[layout.dims().len() - 1];
            let rows = layout.shape().elem_count() / last;
            let flat = Layout::contiguous_with_offset(Shape::from(vec![rows, last]), flat_offset);
            return src.softmax_last_dim(&flat);
        }
        if !layout.is_contiguous() {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            let mat_layout = Layout::contiguous(layout.shape());
            return materialized.softmax_last_dim(&mat_layout);
        }
        if self.dtype == DType::F16 {
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape().clone());
            let out_f32 = src_f32.softmax_last_dim(&src_f32_layout)?;
            return out_f32.to_dtype(&src_f32_layout, self.dtype);
        }
        if self.dtype == DType::BF16 {
            let (dims, strides) = dims4(layout)?;
            let count = layout.shape().elem_count();
            let dst_strides = contiguous_strides(dims);
            let offset = layout.start_offset().try_into()?;
            let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            let params = SoftmaxParams {
                offset_src0: offset,
                offset_src1: 0,
                offset_sinks: 0,
                offset_dst: 0,
                stride_src01: strides[1],
                stride_src02: strides[2],
                stride_src03: strides[3],
                stride_src11: 0,
                stride_src12: 0,
                stride_src13: 0,
                stride_dst1: dst_strides[1],
                stride_dst2: dst_strides[2],
                stride_dst3: dst_strides[3],
                ne: count.try_into()?,
                ne0: dims[0],
                ne1: dims[1],
                ne2: dims[2],
                ne12: 1,
                ne13: 1,
                scale: 1.0,
                max_bias: 0.0,
                n_head_log2: 0.0,
                m0: 0.0,
                m1: 0.0,
                row_base: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            const _: () = assert!(size_of::<SoftmaxParams>() <= 256);
            let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
            let entries = [
                storage_entry(0, false),
                uniform_entry(1),
                storage_entry(2, false),
            ];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &param_buffer),
                buffer_binding(2, &dst.buffer),
            ];
            let rows = count / layout.dims()[layout.dims().len() - 1];
            self.device.run_compute(
                &bf16_softmax_shader(),
                &entries,
                &bindings,
                rows.try_into()?,
                "candle-wgpu-softmax-bf16",
            )?;
            return Ok(dst);
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu softmax").bt());
        }
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        let row_elems = layout.dims()[layout.dims().len() - 1];
        // Softmax of a length-1 row is identically 1 for finite inputs. The
        // workgroup soft_max shader with WG_SIZE=256 and ne0=1 left inactive
        // lanes at -1e30 and produced all-zeros on some Windows/NVIDIA drivers
        // (breaks decode seq_len=1). Fill ones matches CPU for finite values.
        if row_elems == 1 {
            let zeros = self.device.zeros_impl(layout.shape(), self.dtype)?;
            return zeros.run_scale(&Layout::contiguous(layout.shape()), 0.0, 1.0);
        }
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let dst_strides = contiguous_strides(dims);
        let params = SoftmaxParams {
            offset_src0: 0,
            offset_src1: 0,
            offset_sinks: 0,
            offset_dst: 0,
            stride_src01: strides[1],
            stride_src02: strides[2],
            stride_src03: strides[3],
            stride_src11: 0,
            stride_src12: 0,
            stride_src13: 0,
            stride_dst1: dst_strides[1],
            stride_dst2: dst_strides[2],
            stride_dst3: dst_strides[3],
            ne: count.try_into()?,
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            ne12: 1,
            ne13: 1,
            scale: 1.0,
            max_bias: 0.0,
            n_head_log2: 0.0,
            m0: 0.0,
            m1: 0.0,
            row_base: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        const _: () = assert!(size_of::<SoftmaxParams>() <= 256);
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let rows = count / layout.dims()[layout.dims().len() - 1];
        let shader = candle_wgpu_kernels::softmax_shader(WG_SIZE)
            .ok_or_else(|| Error::Msg("wgpu shader soft_max.wgsl not embedded".into()).bt())?;
        let elem_size = self.dtype.size_in_bytes();
        let row_bytes = row_elems * elem_size;
        let total_bytes = count * elem_size;
        let align = self.device.inner.limits.min_storage_buffer_offset_alignment as usize;
        let max_binding_bytes = self.device.inner.limits.max_storage_buffer_binding_size as usize;
        if total_bytes.saturating_add(align) > max_binding_bytes {
            let mut row_bytes_cap = max_binding_bytes.saturating_sub(align);
            if row_bytes_cap > align {
                row_bytes_cap = (row_bytes_cap / align) * align;
            }
            let rows_per_chunk = (row_bytes_cap / row_bytes.max(1)).max(1);
            let mut row_base = 0usize;
            while row_base < rows {
                let chunk_rows = (rows - row_base).min(rows_per_chunk);
                let chunk_elems = chunk_rows * row_elems;
                let src_start = layout.start_offset() + row_base * row_elems;
                let dst_start = row_base * row_elems;
                let (src_binding, src_residual) = storage_view_binding_with_offset(
                    &self.device,
                    0,
                    &self.buffer,
                    self.dtype,
                    src_start,
                    chunk_elems,
                )?;
                let (dst_binding, dst_residual) = storage_view_binding_with_offset(
                    &self.device,
                    1,
                    &dst.buffer,
                    dst.dtype,
                    dst_start,
                    chunk_elems,
                )?;
                let mut chunk_params = params;
                chunk_params.offset_src0 = src_residual;
                chunk_params.offset_dst = dst_residual;
                chunk_params.row_base = 0;
                // Fresh ring slot per chunk so deferred multi-dispatch never
                // shares one uniform's last write.
                let param_buffer = self
                    .device
                    .write_uniform_params(any_as_bytes(&chunk_params))?;
                let chunk_bindings = [src_binding, dst_binding, buffer_binding(2, &param_buffer)];
                self.device.run_compute(
                    &shader,
                    &entries,
                    &chunk_bindings,
                    chunk_rows.try_into()?,
                    "candle-wgpu-softmax",
                )?;
                row_base += chunk_rows;
            }
            return Ok(dst);
        }
        let (src_binding, src_residual) = storage_view_binding_with_offset(
            &self.device,
            0,
            &self.buffer,
            self.dtype,
            layout.start_offset(),
            count,
        )?;
        let (dst_binding, dst_residual) =
            storage_view_binding_with_offset(&self.device, 1, &dst.buffer, dst.dtype, 0, count)?;
        let mut ranged_params = params;
        ranged_params.offset_src0 = src_residual;
        ranged_params.offset_dst = dst_residual;
        let param_buffer = self
            .device
            .write_uniform_params(any_as_bytes(&ranged_params))?;
        let bindings = [src_binding, dst_binding, buffer_binding(2, &param_buffer)];
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.try_into()?,
            "candle-wgpu-softmax",
        )?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn(
        q: &WgpuStorage,
        q_layout: &Layout,
        k: &WgpuStorage,
        k_layout: &Layout,
        v: &WgpuStorage,
        v_layout: &Layout,
        scale: f32,
        causal: bool,
    ) -> Result<WgpuStorage> {
        Self::flash_attn_ext(
            q, q_layout, k, k_layout, v, v_layout, None, None, None, None, scale, causal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_ext(
        q: &WgpuStorage,
        q_layout: &Layout,
        k: &WgpuStorage,
        k_layout: &Layout,
        v: &WgpuStorage,
        v_layout: &Layout,
        alibi_slopes: Option<&WgpuStorage>,
        window_size_left: Option<usize>,
        window_size_right: Option<usize>,
        softcap: Option<f32>,
        scale: f32,
        causal: bool,
    ) -> Result<WgpuStorage> {
        use crate::DType;

        let ensure_contiguous = |src: &WgpuStorage, l: &Layout| -> Result<(WgpuStorage, Layout)> {
            if l.is_contiguous() && l.start_offset() == 0 {
                if let Some(shared) = src.share_contiguous(l) {
                    return Ok((shared, l.clone()));
                }
            }
            let shape_ref = l.shape();
            let mut tmp = unsafe { src.device.alloc_uninit(shape_ref, src.dtype)? };
            src.copy_strided_src(&mut tmp, 0, l)?;
            Ok((tmp, Layout::contiguous(shape_ref.clone())))
        };

        let (q_buf, q_l) = ensure_contiguous(q, q_layout)?;
        let (k_buf, k_l) = ensure_contiguous(k, k_layout)?;
        let (v_buf, v_l) = ensure_contiguous(v, v_layout)?;

        // Native-dtype kernels: Q/K/V are read in their own dtype (native f16
        // on SHADER_F16 adapters, packed-u16 emulation for F16/BF16 otherwise)
        // and O is written directly in the input dtype. Scores/softmax stay
        // F32 in-kernel, so no full-size F32 materialization or output cast is
        // needed. F32 keeps the exact previous shader path.
        if q.dtype != k.dtype || q.dtype != v.dtype {
            return Err(Error::Msg(format!(
                "flash_attn_ext: q/k/v dtype mismatch ({:?}/{:?}/{:?})",
                q.dtype, k.dtype, v.dtype
            ))
            .bt());
        }
        let fa_dtype = wgpu_flash_attn_dtype(q.dtype, &q.device)?;

        let dims_q = q_l.dims();
        let (b, h, seq_q, head_dim) = if dims_q.len() == 4 {
            (dims_q[0], dims_q[1], dims_q[2], dims_q[3])
        } else {
            return Err(Error::Msg("flash_attn expects 4D Q tensor [B,H,S,D]".into()).bt());
        };
        if k_l.dims().len() != 4 || v_l.dims().len() != 4 {
            return Err(Error::Msg(format!(
                "flash_attn expects 4D K/V tensors [B,H,S,D], got {:?}/{:?}",
                k_l.dims(),
                v_l.dims()
            ))
            .bt());
        }
        let seq_kv = k_l.dims()[2];
        let head_dim_v = v_l.dims()[3];

        let out_shape = Shape::from_dims(&[b, h, seq_q, head_dim_v]);
        let dst = unsafe { q.device.alloc_uninit(&out_shape, q.dtype)? };

        let alibi_storage = if let Some(alibi) = alibi_slopes {
            if alibi.dtype != DType::F32 {
                Some(alibi.to_dtype(&Layout::contiguous(alibi.count), DType::F32)?)
            } else {
                None
            }
        } else {
            None
        };
        let alibi_ref = alibi_storage.as_ref().or(alibi_slopes).unwrap_or(&q_buf);
        let has_alibi = alibi_slopes.is_some();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FlashAttnParams {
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
        }

        let params = FlashAttnParams {
            seq_q: seq_q as u32,
            seq_kv: seq_kv as u32,
            head_dim: head_dim as u32,
            head_dim_v: head_dim_v as u32,
            num_heads: h as u32,
            num_kv_heads: k_l.dims()[1] as u32,
            batch_size: b as u32,
            scale,
            causal: if causal { 1 } else { 0 },
            window_size_left: window_size_left.unwrap_or(0) as u32,
            window_size_right: window_size_right.unwrap_or(0) as u32,
            softcap: softcap.unwrap_or(0.0),
            has_alibi: if has_alibi { 1 } else { 0 },
        };

        const _: () = assert!(size_of::<FlashAttnParams>() <= 256);
        let param_buffer = q.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
            storage_entry(5, true),
        ];
        let bindings = [
            buffer_binding(0, &q_buf.buffer),
            buffer_binding(1, &k_buf.buffer),
            buffer_binding(2, &v_buf.buffer),
            buffer_binding(3, &dst.buffer),
            buffer_binding(4, &param_buffer),
            buffer_binding(5, &alibi_ref.buffer),
        ];

        // Tiled FA2 (flash_attn_tiled.wgsl): one 64-lane workgroup per
        // 64-row Q block, K/V streamed through shared tiles — reads each
        // K/V element once per 64 rows instead of once per row. The naive
        // kernel re-reads all of K/V per row, which dominated pi3x decode.
        // DIM_MAX=64 (16 KiB shared tiles) covers head_dim/head_dim_v <= 64;
        // DIM_MAX=128 (32 KiB shared tiles) extends the same tiled path to
        // Llama/Qwen/SD3 head_dim 128. Fallbacks: head dims over 128 or
        // adapters without the shared-tile workgroup storage use the simple
        // kernel.
        let dim_max = if head_dim <= 64 && head_dim_v <= 64 {
            64u32
        } else if head_dim <= 128 && head_dim_v <= 128 {
            128u32
        } else {
            0u32
        };
        let required_wg_storage = if dim_max == 64 { 16384 } else { 32768 };
        let tiled_ok = dim_max != 0
            && q.device.inner.limits.max_compute_workgroup_storage_size >= required_wg_storage;
        let total_q_rows: u32 = (b * h * seq_q).try_into()?;
        if tiled_ok {
            let shader_source = candle_wgpu_kernels::flash_attn_tiled_shader(fa_dtype, dim_max)
                .ok_or_else(|| Error::Msg("wgpu flash_attn_tiled shader not found".into()).bt())?;
            let q_tiles = (seq_q as u32).div_ceil(64);
            q.device.run_compute_xyz(
                &shader_source,
                &entries,
                &bindings,
                (q_tiles, h as u32, b as u32),
                &[],
                None,
                "candle-wgpu-flash-attn-tiled",
            )?;
        } else {
            let shader_source = candle_wgpu_kernels::flash_attn_simple_shader(fa_dtype)
                .ok_or_else(|| Error::Msg("wgpu flash_attn_simple shader not found".into()).bt())?;
            // Simple fallback: one 64-lane workgroup per (batch, head, q_row)
            // cooperates on the QK dot and splits the V/output dim across
            // lanes (8 private f32 accumulators per lane instead of a 2 KiB
            // array). run_compute splits the workgroup count across 2D when
            // it exceeds the per-dimension dispatch limit.
            q.device.run_compute(
                &shader_source,
                &entries,
                &bindings,
                total_q_rows,
                "candle-wgpu-flash-attn",
            )?;
        }

        Ok(dst)
    }

    /// Fused LayerNorm(+affine) -> RoPE kernel (rope_layernorm.wgsl): one
    /// 64-lane workgroup per row of the (b, heads, n, head_dim) view. `self`
    /// may be a strided qkv-projection view as long as the last dim is
    /// contiguous; `gamma_beta` is [gamma, beta] contiguous F32 (head_dim
    /// elements each); `cos`/`sin` are contiguous (b, 1, n, head_dim) tables
    /// with the rotate-half negation already folded into sin. Returns a
    /// contiguous F32 (b, heads, n, head_dim) storage, so the caller needs no
    /// follow-up .contiguous() copy.
    pub fn rope_layernorm(
        &self,
        layout: &Layout,
        gamma_beta: &Self,
        cos: &Self,
        sin: &Self,
        apply_norm: bool,
        eps: f32,
    ) -> Result<Self> {
        if self.dtype != DType::F32
            || gamma_beta.dtype != DType::F32
            || cos.dtype != DType::F32
            || sin.dtype != DType::F32
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu rope_layernorm").bt());
        }
        if layout.dims().len() != 4 {
            return Err(Error::Msg("wgpu rope_layernorm expects rank-4 input".into()).bt());
        }
        let dims = layout.dims();
        let strides = layout.stride();
        let (b, heads, n, ne0) = (dims[0], dims[1], dims[2], dims[3]);
        if ne0 != 64 || strides[3] != 1 {
            return Err(Error::Msg(format!(
                "wgpu rope_layernorm requires contiguous head_dim==64 rows, got ne0={ne0} stride={}",
                strides[3]
            ))
            .bt());
        }
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = RopeLayerNormParams {
            offset_src: layout.start_offset().try_into()?,
            stride_s0: strides[0].try_into()?,
            stride_s1: strides[1].try_into()?,
            stride_s2: strides[2].try_into()?,
            ne0: ne0.try_into()?,
            ne1: heads.try_into()?,
            ne2: n.try_into()?,
            ne3: b.try_into()?,
            quarter: (ne0 / 4).try_into()?,
            apply_norm: u32::from(apply_norm),
            eps,
            _pad: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            uniform_entry(5),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &gamma_beta.buffer),
            buffer_binding(2, &cos.buffer),
            buffer_binding(3, &sin.buffer),
            buffer_binding(4, &dst.buffer),
            buffer_binding(5, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::get_shader("rope_layernorm.wgsl")
            .ok_or_else(|| Error::Msg("wgpu rope_layernorm shader not found".into()).bt())?;
        let rows = b * heads * n;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.try_into()?,
            "candle-wgpu-rope-layernorm",
        )?;
        Ok(dst)
    }

    /// Fused DECODE attention for a single query token per head (l == 1):
    ///   out[h, d] = softmax(scale * q @ k^T)_p · V[kv_h, p, d]
    /// One dispatch replaces repeat_kv × 2, the score GEMV, the softmax, and the
    /// ctx matmul (6-7 model ops -> 1). GQA is handled in-kernel
    /// (kv_head = h / (n_q_heads / n_kv_heads)); K/V are read via STRIDES from the
    /// layouts, so a `narrow`ed prefix of a grown KV-cache backing (capacity >
    /// live length) routes here without materializing V^T (see `ctx_gemv_f32`).
    ///
    /// q/k/v must be F32. `q` layout is (1, n_q_heads, 1, head_dim) (decode token),
    /// k/v layouts are (1, n_kv_heads, kv_len, head_dim) — the live cache views.
    /// Returns a storage of (n_q_heads, head_dim) contiguous.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fused_decode_attn_f32(
        &self,
        k: &Self,
        v: &Self,
        q_layout: &Layout,
        k_layout: &Layout,
        v_layout: &Layout,
        scale: f32,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || k.dtype != DType::F32 || v.dtype != DType::F32 {
            return Err(Error::Msg("fused_decode_attn requires F32 q/k/v".into()).bt());
        }
        let q_dims = q_layout.dims();
        let k_dims = k_layout.dims();
        let v_dims = v_layout.dims();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return Err(Error::Msg("fused_decode_attn expects 4D q/k/v".into()).bt());
        }
        if q_dims[0] != 1 || q_dims[2] != 1 {
            return Err(Error::Msg(
                "fused_decode_attn expects batch 1 and seq_len 1 (decode)".into(),
            )
            .bt());
        }
        let n_q_heads = q_dims[1];
        let n_kv_heads = k_dims[1];
        let head_dim = q_dims[3];
        if k_dims[0] != 1 || k_dims[3] != head_dim || v_dims != k_dims {
            return Err(Error::Msg("fused_decode_attn q/k/v shape mismatch".into()).bt());
        }
        let kv_len = k_dims[2];
        if head_dim > candle_wgpu_kernels::FUSED_DECODE_ATTN_WG_SIZE as usize {
            return Err(Error::Msg(
                "fused_decode_attn head_dim exceeds 128-thread workgroup".into(),
            )
            .bt());
        }
        let q_stride = q_layout.stride();
        let k_stride = k_layout.stride();
        let v_stride = v_layout.stride();
        if q_stride[3] != 1 || k_stride[3] != 1 || v_stride[3] != 1 {
            return Err(Error::Msg("fused_decode_attn requires unit d-stride".into()).bt());
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FusedDecodeAttnParams {
            kv_len: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            scale: f32,
            offset_q: u32,
            offset_k: u32,
            offset_v: u32,
            offset_o: u32,
            q_head_stride: u32,
            q_d_stride: u32,
            k_head_stride: u32,
            k_pos_stride: u32,
            k_d_stride: u32,
            v_head_stride: u32,
            v_pos_stride: u32,
            v_d_stride: u32,
            o_head_stride: u32,
            o_d_stride: u32,
            _pad0: u32,
        }

        let dst_shape = Shape::from(vec![n_q_heads, head_dim]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = FusedDecodeAttnParams {
            kv_len: kv_len.try_into()?,
            n_q_heads: n_q_heads.try_into()?,
            n_kv_heads: n_kv_heads.try_into()?,
            head_dim: head_dim.try_into()?,
            scale,
            offset_q: q_layout.start_offset().try_into()?,
            offset_k: k_layout.start_offset().try_into()?,
            offset_v: v_layout.start_offset().try_into()?,
            offset_o: 0,
            q_head_stride: q_stride[1].try_into()?,
            q_d_stride: q_stride[3].try_into()?,
            k_head_stride: k_stride[1].try_into()?,
            k_pos_stride: k_stride[2].try_into()?,
            k_d_stride: k_stride[3].try_into()?,
            v_head_stride: v_stride[1].try_into()?,
            v_pos_stride: v_stride[2].try_into()?,
            v_d_stride: v_stride[3].try_into()?,
            o_head_stride: head_dim.try_into()?,
            o_d_stride: 1,
            _pad0: 0,
        };
        if size_of::<FusedDecodeAttnParams>() != 80 {
            return Err(Error::Msg("fused_decode_attn params size mismatch".into()).bt());
        }
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &k.buffer),
            buffer_binding(2, &v.buffer),
            buffer_binding(3, &dst.buffer),
            buffer_binding(4, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::fused_decode_attn_f32_shader().ok_or_else(|| {
            Error::Msg("wgpu shader fused_decode_attn_f32.wgsl not embedded".into()).bt()
        })?;
        // ONE workgroup per query head; grid.x == n_q_heads (16 for qwen3).
        let wg_x = n_q_heads.try_into()?;
        let (wg_x, wg_y) = compute_2d_workgroups(wg_x, wgpu_dispatch_wg_cap(&self.device));
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-fused-decode-attn",
        )?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_varlen(
        &self,
        layout: &Layout,
        k: &Self,
        k_l: &Layout,
        v: &Self,
        v_l: &Layout,
        cu_seqlens_q: &Self,
        cu_seqlens_k: &Self,
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        softmax_scale: f32,
        causal: bool,
    ) -> Result<Self> {
        use crate::DType;

        if self.dtype != k.dtype || self.dtype != v.dtype {
            return Err(Error::Msg("flash_attn_varlen: q/k/v dtype mismatch".into()).bt());
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu flash_attn_varlen").bt());
        }
        if cu_seqlens_q.dtype != DType::I32 || cu_seqlens_k.dtype != DType::I32 {
            return Err(Error::Msg("flash_attn_varlen: cu_seqlens_q/k must be I32".into()).bt());
        }
        if cu_seqlens_q.count < 2 || cu_seqlens_k.count < 2 {
            return Err(Error::Msg(
                "flash_attn_varlen: cu_seqlens need at least 2 elements".into(),
            )
            .bt());
        }
        let batch_q = cu_seqlens_q.count - 1;
        let batch_k = cu_seqlens_k.count - 1;
        if batch_q != batch_k {
            return Err(Error::Msg("flash_attn_varlen: cu_seqlens_q/k batch mismatch".into()).bt());
        }

        // CUDA_reference invariants: layouts are contiguous. Copy strided or
        // offset views to contiguous buffers so the kernel can index densely.
        let ensure_contiguous = |src: &WgpuStorage, l: &Layout| -> Result<(WgpuStorage, Layout)> {
            if l.is_contiguous() && l.start_offset() == 0 {
                if let Some(shared) = src.share_contiguous(l) {
                    return Ok((shared, l.clone()));
                }
            }
            let shape_ref = l.shape();
            let mut tmp = unsafe { src.device.alloc_uninit(shape_ref, src.dtype)? };
            src.copy_strided_src(&mut tmp, 0, l)?;
            Ok((tmp, Layout::contiguous(shape_ref.clone())))
        };
        let (q_buf, q_l) = ensure_contiguous(self, layout)?;
        let (k_buf, k_l) = ensure_contiguous(k, k_l)?;
        let (v_buf, v_l) = ensure_contiguous(v, v_l)?;

        // Native-dtype kernel: Q/K/V loads and O stores use the input dtype
        // (native f16 / packed-u16 F16 emulation / packed-u16 BF16); the
        // accumulator and softmax stay F32 in-kernel. No F32 materialization
        // or output cast pass.
        let fa_dtype = wgpu_flash_attn_dtype(self.dtype, &self.device)?;

        let q_dims = q_l.dims();
        let k_dims = k_l.dims();
        let v_dims = v_l.dims();
        let (total_q, num_heads, head_dim) = if q_dims.len() == 3 && q_dims[2] > 0 {
            (q_dims[0], q_dims[1], q_dims[2])
        } else {
            return Err(Error::Msg(
                "flash_attn_varlen expects 3D Q tensor [total_q, h_q, d]".into(),
            )
            .bt());
        };
        let (total_kv, num_kv_heads, head_dim_kv) = if k_dims.len() == 3 && k_dims[0] > 0 {
            (k_dims[0], k_dims[1], k_dims[2])
        } else {
            return Err(Error::Msg(
                "flash_attn_varlen expects 3D K tensor [total_kv, h_kv, d]".into(),
            )
            .bt());
        };
        let head_dim_v = if v_dims.len() == 3 {
            v_dims[2]
        } else {
            return Err(Error::Msg(
                "flash_attn_varlen expects 3D V tensor [total_kv, h_kv, dv]".into(),
            )
            .bt());
        };
        if head_dim_kv != head_dim {
            return Err(Error::Msg(format!(
                "flash_attn_varlen: QK head dim {head_dim} != K head dim {head_dim_kv}"
            ))
            .bt());
        }
        if num_heads % num_kv_heads != 0 || num_heads < num_kv_heads {
            return Err(Error::Msg(format!(
                "flash_attn_varlen: GQA q heads {num_heads} not divisible by kv heads {num_kv_heads}"
            ))
            .bt());
        }
        if v_dims[0] != total_kv || v_dims[1] != num_kv_heads {
            return Err(Error::Msg(
                "flash_attn_varlen: K/V shapes must match (total_kv, num_kv_heads, d)".into(),
            )
            .bt());
        }
        if head_dim_v == 0 || head_dim_v > 512 {
            return Err(Error::Msg(format!(
                "flash_attn_varlen: head_dim_v {head_dim_v} out of supported range (1..=512)"
            ))
            .bt());
        }

        let out_shape = Shape::from_dims(&[total_q, num_heads, head_dim_v]);
        let dst = unsafe { q_buf.device.alloc_uninit(&out_shape, self.dtype)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FlashAttnVarlenParams {
            total_q: u32,
            total_kv: u32,
            head_dim: u32,
            head_dim_v: u32,
            num_heads: u32,
            num_kv_heads: u32,
            batch_size: u32,
            max_seqlen_q: u32,
            max_seqlen_k: u32,
            offset_q: u32,
            scale: f32,
            causal: u32,
        }
        const _: () = assert!(size_of::<FlashAttnVarlenParams>() <= 256);

        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, false),
            uniform_entry(6),
        ];

        let shader_source = candle_wgpu_kernels::flash_attn_varlen_shader(fa_dtype)
            .ok_or_else(|| Error::Msg("wgpu flash_attn_varlen shader not found".into()).bt())?;

        // Dispatched as a 2D grid: x = q rows (one thread per row in chunks to
        // respect the per-dimension workgroup cap), y = q heads.
        let cap = wgpu_dispatch_wg_cap(&q_buf.device);
        let rows_per_dispatch = cap * WG_SIZE;
        let mut row_base = 0u32;
        while row_base < total_q as u32 {
            let chunk_rows = (total_q as u32 - row_base).min(rows_per_dispatch);
            let wg_x = chunk_rows.div_ceil(WG_SIZE);
            let params = FlashAttnVarlenParams {
                total_q: total_q as u32,
                total_kv: total_kv as u32,
                head_dim: head_dim as u32,
                head_dim_v: head_dim_v as u32,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                batch_size: batch_q as u32,
                max_seqlen_q: max_seqlen_q as u32,
                max_seqlen_k: max_seqlen_k as u32,
                offset_q: row_base,
                scale: softmax_scale,
                causal: if causal { 1 } else { 0 },
            };
            // Per-chunk ring slot so in-flight dispatches never share a slot's last write.
            let param_buffer = q_buf.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &q_buf.buffer),
                buffer_binding(1, &k_buf.buffer),
                buffer_binding(2, &v_buf.buffer),
                buffer_binding(3, &cu_seqlens_q.buffer),
                buffer_binding(4, &cu_seqlens_k.buffer),
                buffer_binding(5, &dst.buffer),
                buffer_binding(6, &param_buffer),
            ];
            q_buf.device.run_compute_xyz(
                &shader_source,
                &entries,
                &bindings,
                (wg_x, num_heads as u32, 1),
                &[],
                None,
                "candle-wgpu-flash-attn-varlen",
            )?;
            row_base += chunk_rows;
        }

        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged(
        &self,
        layout: &Layout,
        k: &Self,
        k_l: &Layout,
        v: &Self,
        v_l: &Layout,
        cu_seqlens_q: &Self,
        cu_seqlens_k: &Self,
        block_table: &Self,
        block_table_layout: &Layout,
        page_block_size: usize,
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        softmax_scale: f32,
        causal: bool,
    ) -> Result<Self> {
        use crate::DType;

        if self.dtype != k.dtype || self.dtype != v.dtype {
            return Err(Error::Msg("flash_attn_paged: q/k/v dtype mismatch".into()).bt());
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu flash_attn_paged").bt());
        }
        if cu_seqlens_q.dtype != DType::I32 || cu_seqlens_k.dtype != DType::I32 {
            return Err(Error::Msg("flash_attn_paged: cu_seqlens_q/k must be I32".into()).bt());
        }
        if block_table.dtype != DType::I32 {
            return Err(Error::Msg("flash_attn_paged: block_table must be I32".into()).bt());
        }
        if cu_seqlens_q.count < 2 || cu_seqlens_k.count < 2 {
            return Err(
                Error::Msg("flash_attn_paged: cu_seqlens need at least 2 elements".into()).bt(),
            );
        }
        let batch_q = cu_seqlens_q.count - 1;
        let batch_k = cu_seqlens_k.count - 1;
        if batch_q != batch_k {
            return Err(Error::Msg("flash_attn_paged: cu_seqlens_q/k batch mismatch".into()).bt());
        }

        // CUDA_reference invariants: layouts are contiguous. Copy strided or
        // offset views to contiguous buffers so the kernel can index densely.
        let ensure_contiguous = |src: &WgpuStorage, l: &Layout| -> Result<(WgpuStorage, Layout)> {
            if l.is_contiguous() && l.start_offset() == 0 {
                if let Some(shared) = src.share_contiguous(l) {
                    return Ok((shared, l.clone()));
                }
            }
            let shape_ref = l.shape();
            let mut tmp = unsafe { src.device.alloc_uninit(shape_ref, src.dtype)? };
            src.copy_strided_src(&mut tmp, 0, l)?;
            Ok((tmp, Layout::contiguous(shape_ref.clone())))
        };
        let (q_buf, q_l) = ensure_contiguous(self, layout)?;
        let (k_buf, k_l) = ensure_contiguous(k, k_l)?;
        let (v_buf, v_l) = ensure_contiguous(v, v_l)?;
        let (bt_buf, bt_l) = ensure_contiguous(block_table, block_table_layout)?;

        // Native-dtype kernel: Q/K/V loads and O stores use the input dtype
        // (native f16 / packed-u16 F16 emulation / packed-u16 BF16); the
        // accumulator and softmax stay F32 in-kernel. No F32 materialization
        // or output cast pass.
        let fa_dtype = wgpu_flash_attn_dtype(self.dtype, &self.device)?;

        let q_dims = q_l.dims();
        let k_dims = k_l.dims();
        let v_dims = v_l.dims();
        let (total_q, num_heads, head_dim) = if q_dims.len() == 3 && q_dims[2] > 0 {
            (q_dims[0], q_dims[1], q_dims[2])
        } else {
            return Err(Error::Msg(
                "flash_attn_paged expects 3D Q tensor [total_q, h_q, d]".into(),
            )
            .bt());
        };
        let (num_blocks, pbs, num_kv_heads, head_dim_kv) = if k_dims.len() == 4 && k_dims[0] > 0 {
            (k_dims[0], k_dims[1], k_dims[2], k_dims[3])
        } else {
            return Err(Error::Msg(
                "flash_attn_paged expects 4D K tensor [num_blocks, page_block_size, h_kv, d]"
                    .into(),
            )
            .bt());
        };
        if !page_block_size.is_multiple_of(32) {
            return Err(Error::Msg(format!(
                "flash_attn_paged: page_block_size must be a multiple of 32 (got {page_block_size})"
            ))
            .bt());
        }
        if pbs != page_block_size {
            return Err(Error::Msg(format!(
                "flash_attn_paged: page_block_size {page_block_size} does not match K shape {k_dims:?}"
            ))
            .bt());
        }
        let head_dim_v = if v_dims.len() == 4 {
            v_dims[3]
        } else {
            return Err(Error::Msg(
                "flash_attn_paged expects 4D V tensor [num_blocks, page_block_size, h_kv, dv]"
                    .into(),
            )
            .bt());
        };
        if head_dim_kv != head_dim {
            return Err(Error::Msg(format!(
                "flash_attn_paged: QK head dim {head_dim} != K head dim {head_dim_kv}"
            ))
            .bt());
        }
        if num_heads % num_kv_heads != 0 || num_heads < num_kv_heads {
            return Err(Error::Msg(format!(
                "flash_attn_paged: GQA q heads {num_heads} not divisible by kv heads {num_kv_heads}"
            ))
            .bt());
        }
        if v_dims[0] != num_blocks || v_dims[1] != pbs || v_dims[2] != num_kv_heads {
            return Err(Error::Msg(
                "flash_attn_paged: K/V shapes must match (num_blocks, page_block_size, h_kv, d)"
                    .into(),
            )
            .bt());
        }
        if head_dim_v == 0 || head_dim_v > 512 {
            return Err(Error::Msg(format!(
                "flash_attn_paged: head_dim_v {head_dim_v} out of supported range (1..=512)"
            ))
            .bt());
        }
        let bt_dims = bt_l.dims();
        if bt_dims.len() != 2 || bt_dims[0] != batch_q {
            return Err(Error::Msg(format!(
                "flash_attn_paged: block_table must be I32 ({batch_q}, max_blocks_per_seq), got {bt_dims:?}"
            ))
            .bt());
        }
        let max_blocks = bt_dims[1];
        if max_blocks == 0 {
            return Err(Error::Msg(
                "flash_attn_paged: block_table must have at least one column".into(),
            )
            .bt());
        }

        let out_shape = Shape::from_dims(&[total_q, num_heads, head_dim_v]);
        let dst = unsafe { q_buf.device.alloc_uninit(&out_shape, self.dtype)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FlashAttnPagedParams {
            total_q: u32,
            num_blocks: u32,
            head_dim: u32,
            head_dim_v: u32,
            num_heads: u32,
            num_kv_heads: u32,
            batch_size: u32,
            max_seqlen_q: u32,
            max_seqlen_k: u32,
            offset_q: u32,
            page_block_size: u32,
            max_blocks: u32,
            causal: u32,
            scale: f32,
            _pad0: u32,
            _pad1: u32,
        }

        const _: () = assert!(size_of::<FlashAttnPagedParams>() <= 256);

        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, false),
            uniform_entry(7),
        ];

        let shader_source = candle_wgpu_kernels::flash_attn_paged_shader(fa_dtype)
            .ok_or_else(|| Error::Msg("wgpu flash_attn_paged shader not found".into()).bt())?;

        // Dispatched as a 2D grid: x = q rows (one thread per row in chunks to
        // respect the per-dimension workgroup cap), y = q heads.
        let cap = wgpu_dispatch_wg_cap(&q_buf.device);
        let rows_per_dispatch = cap * WG_SIZE;
        let mut row_base = 0u32;
        while row_base < total_q as u32 {
            let chunk_rows = (total_q as u32 - row_base).min(rows_per_dispatch);
            let wg_x = chunk_rows.div_ceil(WG_SIZE);
            let params = FlashAttnPagedParams {
                total_q: total_q as u32,
                num_blocks: num_blocks as u32,
                head_dim: head_dim as u32,
                head_dim_v: head_dim_v as u32,
                num_heads: num_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                batch_size: batch_q as u32,
                max_seqlen_q: max_seqlen_q as u32,
                max_seqlen_k: max_seqlen_k as u32,
                offset_q: row_base,
                page_block_size: page_block_size as u32,
                max_blocks: max_blocks as u32,
                causal: if causal { 1 } else { 0 },
                scale: softmax_scale,
                _pad0: 0,
                _pad1: 0,
            };
            // Fresh ring slot per chunk: the old code rewrote one fixed buffer
            // inside this loop, so under deferred dispatch every queued pass
            // could read the last chunk's params (latent overwrite hazard).
            // Eager write_buffer into a distinct slot keeps each dispatch's
            // params stable without per-call allocations.
            let param_buffer = q_buf.device.write_uniform_params(any_as_bytes(&params))?;
            let bindings = [
                buffer_binding(0, &q_buf.buffer),
                buffer_binding(1, &k_buf.buffer),
                buffer_binding(2, &v_buf.buffer),
                buffer_binding(3, &cu_seqlens_q.buffer),
                buffer_binding(4, &cu_seqlens_k.buffer),
                buffer_binding(5, &bt_buf.buffer),
                buffer_binding(6, &dst.buffer),
                buffer_binding(7, &param_buffer),
            ];
            q_buf.device.run_compute_xyz(
                &shader_source,
                &entries,
                &bindings,
                (wg_x, num_heads as u32, 1),
                &[],
                None,
                "candle-wgpu-flash-attn-paged",
            )?;
            row_base += chunk_rows;
        }

        Ok(dst)
    }

    pub fn ggml_rope(
        &self,
        layout: &Layout,
        pos: &Self,
        pos_layout: &Layout,
        n_dims: usize,
        freq_base: f32,
        mode: u32,
    ) -> Result<Self> {
        if self.dtype != DType::F32 && self.dtype != DType::F16 && self.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu rope").bt());
        }
        if wgpu_f16_emulates_f32(&self.device, self.dtype) {
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let src_l = Layout::contiguous(layout.shape().clone());
            let out_f32 = src_f32.ggml_rope(&src_l, pos, pos_layout, n_dims, freq_base, mode)?;
            return out_f32.to_dtype(&src_l, DType::F16);
        }
        if pos.dtype != DType::I32 {
            return Err(Error::UnsupportedDTypeForOp(pos.dtype, "wgpu rope positions").bt());
        }
        if !pos_layout.is_contiguous() || pos_layout.start_offset() != 0 {
            let mut pos_buf = unsafe { pos.device.alloc_uninit(pos_layout.shape(), pos.dtype)? };
            <Self as BackendStorage>::copy_strided_src(pos, &mut pos_buf, 0, pos_layout)?;
            let pos_contig_l = Layout::contiguous(pos_layout.shape());
            return self.ggml_rope(layout, &pos_buf, &pos_contig_l, n_dims, freq_base, mode);
        }
        let (dims, strides) = dims4(layout)?;
        let count = layout.shape().elem_count();
        // The rope kernels process element pairs (one pair per thread), so an
        // odd element count would leave the final dst element uninitialized.
        if count % 2 != 0 {
            return Err(Error::Msg(format!(
                "wgpu rope requires an even element count, got {count} for shape {:?}",
                layout.shape()
            ))
            .bt());
        }
        // Always out-of-place: candle ops never mutate their inputs, and even a
        // contiguous offset-0 tensor may be a view whose buffer is shared with
        // other tensors (fused qkv, residual, caller reuse). Vulkan's B15 fix
        // only guarded non-zero offsets; writing to a fresh dst is the safe
        // invariant on both backends.
        let offset_src0: u32 = layout.start_offset().try_into()?;
        let dst_strides = contiguous_strides(dims);
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let offset_dst = 0u32;
        let theta_scale = freq_base.powf(-2.0 / n_dims as f32);
        let params = WgpuRopeParams {
            offset_src0,
            offset_src1: pos_layout.start_offset().try_into()?,
            offset_src2: 0,
            offset_dst,
            stride_src01: strides[1],
            stride_src02: strides[2],
            stride_src03: strides[3],
            stride_dst1: dst_strides[1],
            stride_dst2: dst_strides[2],
            stride_dst3: dst_strides[3],
            n_threads: (count / 2).try_into()?,
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            n_dims: n_dims.try_into()?,
            mode,
            theta_scale,
            attn_factor: 1.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            corr_dim0: 0.0,
            corr_dim1: 0.0,
            sections0: 0,
            sections1: 0,
            sections2: 0,
            sections3: 0,
        };
        const _: () = assert!(size_of::<WgpuRopeParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &pos.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = if self.dtype == DType::BF16 {
            cached_shader_source(8, "bf16_rope", DType::BF16, || Ok(bf16_rope_shader()))?
        } else {
            candle_wgpu_kernels::rope_shader(wgpu_kernel_dtype(self.dtype)?, WG_SIZE)
                .ok_or_else(|| Error::Msg("wgpu shader rope.wgsl not embedded".into()).bt())?
        };
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            ((count / 2) as u32).div_ceil(WG_SIZE),
            "candle-wgpu-rope",
        )?;
        Ok(dst)
    }

    pub fn cos_sin_rope(
        &self,
        layout: &Layout,
        cos: &Self,
        cos_layout: &Layout,
        sin: &Self,
        sin_layout: &Layout,
    ) -> Result<Self> {
        if self.dtype != cos.dtype || self.dtype != sin.dtype {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu rope cos/sin").bt());
        }
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu rope cos/sin").bt());
        }
        if !layout.is_contiguous() {
            return Err(Error::Msg("wgpu rope cos/sin requires contiguous src".into()).bt());
        }
        if !cos_layout.is_contiguous() || !sin_layout.is_contiguous() {
            return Err(Error::Msg("wgpu rope cos/sin requires contiguous cos/sin".into()).bt());
        }
        let (b, h, t, d) = layout.shape().dims4()?;
        let cs_len = cos_layout.shape().dims().len();
        if cs_len != 2 && cs_len != 3 {
            return Err(Error::Msg("wgpu rope cos/sin requires 2D or 3D cos/sin".into()).bt());
        }
        if sin_layout.shape() != cos_layout.shape() {
            return Err(Error::Msg("wgpu rope cos/sin cos/sin shape mismatch".into()).bt());
        }
        if wgpu_f16_emulates_f32(&self.device, self.dtype) {
            // Adapters without SHADER_F16 (e.g. Polaris/RX 570) cannot compile
            // the native f16 rope kernel. Run the F32 kernel on offset-aware
            // F32 casts and round the result back to F16.
            let x_f32 = self.to_dtype(layout, DType::F32)?;
            let cos_f32 = cos.to_dtype(cos_layout, DType::F32)?;
            let sin_f32 = sin.to_dtype(sin_layout, DType::F32)?;
            let x_l = Layout::contiguous(layout.shape().clone());
            let cos_l = Layout::contiguous(cos_layout.shape().clone());
            let sin_l = Layout::contiguous(sin_layout.shape().clone());
            let out_f32 = x_f32.cos_sin_rope(&x_l, &cos_f32, &cos_l, &sin_f32, &sin_l)?;
            let out_l = Layout::contiguous(layout.shape().clone());
            return out_f32.to_dtype(&out_l, DType::F16);
        }
        let half = d / 2;
        let n_threads = b * h * t * half;
        let cs_batched: u32 = if cs_len == 3 { 1 } else { 0 };
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = WgpuRopeCsParams {
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            offset_cos: cos_layout.start_offset().try_into()?,
            offset_sin: sin_layout.start_offset().try_into()?,
            n_threads: n_threads.try_into()?,
            ne0: d.try_into()?,
            ne1: t.try_into()?,
            ne2: h.try_into()?,
            ne3: b.try_into()?,
            cs_batched,
        };
        const _: () = assert!(size_of::<WgpuRopeCsParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &cos.buffer),
            buffer_binding(2, &sin.buffer),
            buffer_binding(3, &dst.buffer),
            buffer_binding(4, &param_buffer),
        ];
        let shader =
            candle_wgpu_kernels::rope_cs_shader(wgpu_kernel_dtype(self.dtype)?, WG_SIZE)
                .ok_or_else(|| Error::Msg("wgpu shader rope_cs.wgsl not embedded".into()).bt())?;
        let total_wg = (n_threads as u32).div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            total_wg,
            "candle-wgpu-rope-cs",
        )?;
        Ok(dst)
    }

    pub fn rms_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_layout: &Layout,
        eps: f32,
    ) -> Result<Self> {
        // Rank>4 inputs (video latents [B,C,T,H,W] reach this fused kernel
        // through candle-nn RmsNorm on contiguous tensors): the rms-norm WGSL
        // is rank-4, but the norm spans the last dim, so a contiguous flat
        // view [rows, hidden] computes the identical result. Re-enter with it.
        if layout.dims().len() > 4 {
            let mut materialized;
            let (src, flat_offset): (&Self, usize) = if layout.is_contiguous() {
                (self, layout.start_offset())
            } else {
                materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                (&materialized, 0)
            };
            let hidden = layout.dims()[layout.dims().len() - 1];
            let rows = layout.shape().elem_count() / hidden;
            let flat = Layout::contiguous_with_offset(Shape::from(vec![rows, hidden]), flat_offset);
            return src.rms_norm(&flat, alpha, alpha_layout, eps);
        }
        // The packed BF16 kernel writes two halves per word and assumes an even
        // row/hidden layout. Odd hidden sizes or odd view offsets break the
        // half-word pairing; route those through the exact F32 hub instead.
        if self.dtype == DType::BF16 {
            let hidden = layout.dims().last().copied().unwrap_or(1);
            let alpha_hidden = alpha_layout.dims().last().copied().unwrap_or(1);
            if hidden % 2 != 0
                || alpha_hidden % 2 != 0
                || layout.start_offset() % 2 != 0
                || alpha_layout.start_offset() % 2 != 0
            {
                let src_f32 = self.to_dtype(layout, DType::F32)?;
                let alpha_f32 = alpha.to_dtype(alpha_layout, DType::F32)?;
                let src_l = Layout::contiguous(layout.shape().clone());
                let alpha_l = Layout::contiguous(alpha_layout.shape().clone());
                let out_f32 = src_f32.rms_norm(&src_l, &alpha_f32, &alpha_l, eps)?;
                return out_f32.to_dtype(&src_l, DType::BF16);
            }
        }
        // CUDA parity: mixed dtypes and F16 use a GPU-resident F32 hub.
        // rms_norm WGSL only supports f32/bf16 — always upconvert F16.
        if self.dtype != alpha.dtype || self.dtype == DType::F16 || alpha.dtype == DType::F16 {
            let out_dtype = self.dtype;
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let alpha_f32 = alpha.to_dtype(alpha_layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape().clone());
            let alpha_f32_layout = Layout::contiguous(alpha_layout.shape().clone());
            let out_f32 = src_f32.rms_norm(&src_f32_layout, &alpha_f32, &alpha_f32_layout, eps)?;
            return out_f32.to_dtype(&src_f32_layout, out_dtype);
        }
        if self.dtype != DType::F32 && self.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu rms_norm").bt());
        }
        if self.dtype == DType::BF16 && alpha.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(alpha.dtype, "wgpu rms_norm").bt());
        }
        if !layout.is_contiguous() || !alpha_layout.is_contiguous() {
            let src_shape = layout.shape().clone();
            let alpha_shape = alpha_layout.shape().clone();
            let mut src = unsafe { self.device.alloc_uninit(&src_shape, self.dtype)? };
            let mut alpha_tmp = unsafe { alpha.device.alloc_uninit(&alpha_shape, alpha.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut src, 0, layout)?;
            <Self as BackendStorage>::copy_strided_src(alpha, &mut alpha_tmp, 0, alpha_layout)?;
            let src_layout = Layout::contiguous(src_shape);
            let alpha_layout = Layout::contiguous(alpha_shape);
            return src.rms_norm(&src_layout, &alpha_tmp, &alpha_layout, eps);
        }
        let (dims, strides) = dims4(layout)?;
        let (alpha_dims, alpha_strides) = dims4(alpha_layout)?;
        let count = layout.shape().elem_count();
        let dst_strides = contiguous_strides(dims);
        let offset_rn = layout.start_offset().try_into()?;
        let params = RmsNormMulParams {
            offset_rn_src: offset_rn,
            offset_mul_src: alpha_layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_rn_src1: strides[1],
            stride_rn_src2: strides[2],
            stride_rn_src3: strides[3],
            stride_mul_src1: alpha_strides[1],
            stride_mul_src2: alpha_strides[2],
            stride_mul_src3: alpha_strides[3],
            stride_dst1: dst_strides[1],
            stride_dst2: dst_strides[2],
            stride_dst3: dst_strides[3],
            mul_src_ne0: alpha_dims[0],
            mul_src_ne1: alpha_dims[1],
            mul_src_ne2: alpha_dims[2],
            mul_src_ne3: alpha_dims[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            ne3: dims[3],
            eps,
        };
        const _: () = assert!(size_of::<RmsNormMulParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        if self.dtype == DType::BF16 {
            // Write to a fresh dst buffer. Binding `self.buffer` as dst (in-place)
            // corrupted the INPUT tensor: rms_norm must stay functional — candle
            // ops never mutate their inputs, and the caller is free to reuse x
            // afterwards (residual adds, a later LayerNorm on the same x, ...).
            // The WGSL already supports a separate dst via offset_dst/stride_dst
            // (same shape the f32 branch uses below).
            let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &alpha.buffer),
                buffer_binding(2, &dst.buffer),
                buffer_binding(3, &param_buffer),
            ];
            let rows = count / layout.dims()[layout.dims().len() - 1];
            let rows_u32: u32 = rows.try_into()?;
            let max_per_dim = wgpu_dispatch_wg_cap(&self.device);
            let (wg_x, wg_y) = compute_2d_workgroups(rows_u32, max_per_dim);
            self.device.run_compute_xyz(
                &bf16_rms_norm_shader(),
                &entries,
                &bindings,
                (wg_x, wg_y, 1),
                &[],
                None,
                "candle-wgpu-rms-norm-bf16",
            )?;
            return Ok(dst);
        }
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &alpha.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::rms_norm_mul_shader(WG_SIZE)
            .ok_or_else(|| Error::Msg("wgpu shader rms_norm_mul.wgsl not embedded".into()).bt())?;
        let rows = count / layout.dims()[layout.dims().len() - 1];
        let rows_u32: u32 = rows.try_into()?;
        let max_per_dim = wgpu_dispatch_wg_cap(&self.device);
        let (wg_x, wg_y) = compute_2d_workgroups(rows_u32, max_per_dim);
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-rms-norm",
        )?;
        Ok(dst)
    }

    pub fn layer_norm(
        &self,
        layout: &Layout,
        alpha: &Self,
        alpha_layout: &Layout,
        beta: &Self,
        beta_layout: &Layout,
        eps: f32,
    ) -> Result<Self> {
        // Rank>4 inputs: same flat [rows, hidden] collapse as `rms_norm` —
        // the norm spans the last dim and element order is preserved.
        if layout.dims().len() > 4 {
            let mut materialized;
            let (src, flat_offset): (&Self, usize) = if layout.is_contiguous() {
                (self, layout.start_offset())
            } else {
                materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                (&materialized, 0)
            };
            let hidden = layout.dims()[layout.dims().len() - 1];
            let rows = layout.shape().elem_count() / hidden;
            let flat = Layout::contiguous_with_offset(Shape::from(vec![rows, hidden]), flat_offset);
            return src.layer_norm(&flat, alpha, alpha_layout, beta, beta_layout, eps);
        }
        if self.dtype != DType::F32 || alpha.dtype != DType::F32 || beta.dtype != DType::F32 {
            let out_dtype = self.dtype;
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let alpha_f32 = alpha.to_dtype(alpha_layout, DType::F32)?;
            let beta_f32 = beta.to_dtype(beta_layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape().clone());
            let alpha_f32_layout = Layout::contiguous(alpha_layout.shape().clone());
            let beta_f32_layout = Layout::contiguous(beta_layout.shape().clone());
            let out_f32 = src_f32.layer_norm(
                &src_f32_layout,
                &alpha_f32,
                &alpha_f32_layout,
                &beta_f32,
                &beta_f32_layout,
                eps,
            )?;
            if out_dtype == DType::F32 {
                return Ok(out_f32);
            }
            return out_f32.to_dtype(&src_f32_layout, out_dtype);
        }
        if !layout.is_contiguous() || !alpha_layout.is_contiguous() || !beta_layout.is_contiguous()
        {
            let src_shape = layout.shape().clone();
            let alpha_shape = alpha_layout.shape().clone();
            let beta_shape = beta_layout.shape().clone();
            let mut src = unsafe { self.device.alloc_uninit(&src_shape, self.dtype)? };
            let mut alpha_tmp = unsafe { alpha.device.alloc_uninit(&alpha_shape, alpha.dtype)? };
            let mut beta_tmp = unsafe { beta.device.alloc_uninit(&beta_shape, beta.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut src, 0, layout)?;
            <Self as BackendStorage>::copy_strided_src(alpha, &mut alpha_tmp, 0, alpha_layout)?;
            <Self as BackendStorage>::copy_strided_src(beta, &mut beta_tmp, 0, beta_layout)?;
            let src_layout = Layout::contiguous(src_shape);
            let alpha_layout = Layout::contiguous(alpha_shape);
            let beta_layout = Layout::contiguous(beta_shape);
            return src.layer_norm(
                &src_layout,
                &alpha_tmp,
                &alpha_layout,
                &beta_tmp,
                &beta_layout,
                eps,
            );
        }
        let (dims, strides) = dims4(layout)?;
        let (alpha_dims, alpha_strides) = dims4(alpha_layout)?;
        let (_beta_dims, beta_strides) = dims4(beta_layout)?;
        let count = layout.shape().elem_count();
        let dst_strides = contiguous_strides(dims);

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LayerNormParams {
            offset_src: u32,
            offset_alpha: u32,
            offset_beta: u32,
            offset_dst: u32,
            stride_src1: u32,
            stride_src2: u32,
            stride_src3: u32,
            stride_alpha1: u32,
            stride_alpha2: u32,
            stride_alpha3: u32,
            stride_beta1: u32,
            stride_beta2: u32,
            stride_beta3: u32,
            stride_dst1: u32,
            stride_dst2: u32,
            stride_dst3: u32,
            alpha_ne0: u32,
            alpha_ne1: u32,
            alpha_ne2: u32,
            alpha_ne3: u32,
            ne0: u32,
            ne1: u32,
            ne2: u32,
            ne3: u32,
            eps: f32,
        }

        let params = LayerNormParams {
            offset_src: layout.start_offset().try_into()?,
            offset_alpha: alpha_layout.start_offset().try_into()?,
            offset_beta: beta_layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            stride_alpha1: alpha_strides[1],
            stride_alpha2: alpha_strides[2],
            stride_alpha3: alpha_strides[3],
            stride_beta1: beta_strides[1],
            stride_beta2: beta_strides[2],
            stride_beta3: beta_strides[3],
            stride_dst1: dst_strides[1],
            stride_dst2: dst_strides[2],
            stride_dst3: dst_strides[3],
            alpha_ne0: alpha_dims[0],
            alpha_ne1: alpha_dims[1],
            alpha_ne2: alpha_dims[2],
            alpha_ne3: alpha_dims[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            ne3: dims[3],
            eps,
        };

        const _: () = assert!(size_of::<LayerNormParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &alpha.buffer),
            buffer_binding(2, &beta.buffer),
            buffer_binding(3, &dst.buffer),
            buffer_binding(4, &param_buffer),
        ];
        let shader = cached_shader_source(30, "layernorm", DType::F32, || {
            Ok(candle_wgpu_kernels::LAYERNORM_WGSL
                .source()
                .replace("WG_SIZE", &WG_SIZE.to_string()))
        })?;
        let rows = count / dims[0] as usize;
        let rows_u32: u32 = rows.try_into()?;
        let max_per_dim = wgpu_dispatch_wg_cap(&self.device);
        let (wg_x, wg_y) = compute_2d_workgroups(rows_u32, max_per_dim);
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-layernorm",
        )?;
        Ok(dst)
    }

    pub fn sigmoid(&self, layout: &Layout) -> Result<Self> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu sigmoid").bt());
        }
        if layout.dims().len() > 4 {
            let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
            return src.sigmoid(&src_l);
        }
        if self.dtype == DType::BF16 {
            // Packed bf16 sigmoid: decode -> f32 sigmoid -> RNE encode, one pass.
            let shader = cached_shader_source(10, "sigmoid", DType::BF16, || {
                Ok(bf16_unary_wgsl("1.0 / (1.0 + exp(-x))"))
            })?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-sigmoid-bf16",
            );
        }
        if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
            // Packed-u16 f16 sigmoid (decode -> f32 sigmoid -> exact RNE
            // encode), one pass, no f32 hub.
            let shader = cached_shader_source(13, "sigmoid", DType::F16, || {
                Ok(f16_unary_wgsl("return 1.0 / (1.0 + exp(-x));"))
            })?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-sigmoid-f16",
            );
        }
        let shader = unary_shader("sigmoid", self.dtype)?;
        self.run_unary_like(layout, &shader, "candle-wgpu-sigmoid")
    }

    fn materialize_contiguous(&self, layout: &Layout) -> Result<(Self, Layout)> {
        if layout.is_contiguous() && layout.start_offset() == 0 {
            // Zero-copy: a contiguous offset-0 view covering the whole storage
            // already has the dense layout the kernels expect. Cloning the Arc
            // buffer avoids a full GPU copy plus standalone submit per call
            // (index_select/gather/scatter/flash-attn/quantized-moe). Prefix
            // views fall through to the exact-size copy path.
            if let Some(shared) = self.share_contiguous(layout) {
                return Ok((shared, layout.clone()));
            }
        }
        let mut compact = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        self.copy_strided_src(&mut compact, 0, layout)?;
        Ok((compact, Layout::contiguous(layout.shape())))
    }

    fn normalize_index_ids(&self, ids_l: &Layout) -> Result<(Self, Layout)> {
        let (ids, ids_l) = self.materialize_contiguous(ids_l)?;
        let normalized = match ids.dtype {
            DType::U32 => ids,
            DType::U8 | DType::I64 => ids.run_emulated_cast(&ids_l, DType::U32)?,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "wgpu index ids").bt()),
        };
        Ok((normalized, ids_l))
    }

    fn run_index_select_f32(
        &self,
        ids: &Self,
        src_l: &Layout,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let (src, src_l) = self.materialize_contiguous(src_l)?;
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        if !matches!(
            src.dtype,
            DType::F32
                | DType::F16
                | DType::U8
                | DType::U32
                | DType::I64
                | DType::F64
                | DType::BF16
        ) {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "wgpu index_select").bt());
        }
        let use_f32_hub = match src.dtype {
            DType::F32 => false,
            DType::F16 => wgpu_f16_emulates_f32(&src.device, src.dtype),
            _ => true,
        };
        if use_f32_hub {
            let src_f32 = src.to_dtype(&src_l, DType::F32)?;
            let src_f32_l = Layout::contiguous(src_l.shape());
            let out_f32 = src_f32.run_index_select_f32(&ids, &src_f32_l, &ids_l, dim)?;
            if src.dtype == src_f32.dtype {
                return Ok(out_f32);
            }
            let ids_total: usize = ids_l.dims().iter().product();
            let mut dst_dims = src_l.dims().to_vec();
            dst_dims[dim] = ids_total;
            return out_f32.to_dtype(&Layout::contiguous(Shape::from(dst_dims)), src.dtype);
        }
        // Flatten multi-dim ids to 1D
        let ids_len: usize = ids_l.dims().iter().product();
        let left_size: usize = src_l.dims()[..dim].iter().product();
        let right_size: usize = src_l.dims()[dim + 1..].iter().product();
        let src_dim = src_l.dims()[dim];
        let dst_el = left_size * ids_len * right_size;
        let mut dst_dims = src_l.dims().to_vec();
        dst_dims[dim] = ids_len;
        let dst_shape = Shape::from(dst_dims);
        let dst_layout = Layout::contiguous(dst_shape.clone());
        let tmp_dtype = if src.dtype == DType::F16 {
            DType::F32
        } else {
            src.dtype
        };
        let dst = unsafe { src.device.alloc_uninit(&dst_shape, tmp_dtype)? };
        let params = GetRowsParams {
            offset_src: src_l.start_offset().try_into()?,
            offset_idx: ids_l.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: right_size.try_into()?,
            stride_src2: (src_dim * right_size).try_into()?,
            stride_src3: (src_dim * right_size * left_size).try_into()?,
            stride_idx0: ids_l.stride()[0].try_into()?,
            stride_idx1: 0,
            stride_idx2: 0,
            stride_dst1: right_size.try_into()?,
            stride_dst2: (ids_len * right_size).try_into()?,
            stride_dst3: (left_size * ids_len * right_size).try_into()?,
            ne0: right_size.try_into()?,
            n_rows: ids_len.try_into()?,
            ne2: left_size.try_into()?,
            ne3: 1,
            idx1: 1,
            idx2: 1,
        };
        const _: () = assert!(size_of::<GetRowsParams>() <= 256);
        let param_buffer = src.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let shader = match src.dtype {
            DType::F32 => candle_wgpu_kernels::get_rows_f32_shader(WG_SIZE),
            DType::F16 => candle_wgpu_kernels::get_rows_f16_shader(WG_SIZE),
            DType::BF16 => Some(candle_wgpu_kernels::ShaderSource::new(
                bf16_gather_last_dim_wgsl(),
            )),
            DType::U8 => Some(candle_wgpu_kernels::ShaderSource::new(
                u8_gather_last_dim_wgsl(),
            )),
            DType::U32 => candle_wgpu_kernels::get_rows_u32_shader(WG_SIZE),
            DType::I64 => Some(candle_wgpu_kernels::ShaderSource::new(
                i64_gather_last_dim_wgsl(),
            )),
            DType::F64 => Some(candle_wgpu_kernels::ShaderSource::new(
                f64_gather_last_dim_wgsl(),
            )),
            _ => None,
        }
        .ok_or_else(|| Error::Msg("wgpu shader get_rows.wgsl not embedded".into()).bt())?;
        // A dense F32/F16 table (e.g. a dequantized vocab embedding, 2.6GB) can exceed
        // `max_storage_buffer_binding_size`; wgpu refuses a whole-buffer storage
        // binding. Split the source into contiguous row segments and gather via the
        // compacted map shader (buckets ids by row on the host). left_size == 1 is
        // the supported case (table select/embed); a strided multi-left source falls
        // back to a clean error rather than an incorrect binding.
        let max_binding = src.device.inner.limits.max_storage_buffer_binding_size as usize;
        let src_bytes = byte_len(src.dtype, src.count, "wgpu index_select src")?;
        if src_bytes > max_binding {
            if left_size != 1 {
                return Err(Error::Msg(format!(
                    "wgpu index_select src exceeds max_storage_buffer_binding_size and \
                     left_size ({left_size}) > 1 (split unsupported)"
                ))
                .bt());
            }
            let elems_per_row = right_size;
            let src_elem_bytes = src.dtype.size_in_bytes();
            let row_bytes = elems_per_row * src_elem_bytes;
            let binding_align = (src.device.inner.limits.min_storage_buffer_offset_alignment
                as usize)
                .max(wgpu::COPY_BUFFER_ALIGNMENT as usize);
            if row_bytes > max_binding.saturating_sub(binding_align) {
                return Err(Error::Msg(format!(
                    "wgpu index_select row ({row_bytes} bytes) too large for storage binding                      ({max_binding} bytes)"
                ))
                .bt());
            }
            // Leave room for the aligned base residual so a segment never exceeds
            // max_storage_buffer_binding_size.
            let rows_per_seg = ((max_binding - binding_align) / row_bytes).max(1);
            let map_shader =
                candle_wgpu_kernels::index_select_map_shader(wgpu_kernel_dtype(src.dtype)?)
                    .ok_or_else(|| {
                        Error::Msg("wgpu shader index_select_map.wgsl not embedded".into()).bt()
                    })?;
            let map_entries = [
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ];
            let dst_bytes = byte_len(DType::F32, dst.count, "wgpu index_select dst")?;
            let ids_count: u32 = ids_len.try_into()?;
            let seg_count = index_select_segment_count(src_dim, rows_per_seg, dst_el);
            for seg in 0..seg_count {
                let r0 = seg * rows_per_seg;
                let r1 = (r0 + rows_per_seg).min(src_dim);
                let (src_entry, src_residual) = storage_view_binding_with_offset(
                    &src.device,
                    0,
                    &src.buffer,
                    src.dtype,
                    r0 * elems_per_row,
                    (r1 - r0) * elems_per_row,
                )?;
                let map_params = IndexSelectMapParams {
                    right_size: elems_per_row.try_into()?,
                    count: ids_count,
                    row_start: r0.try_into()?,
                    row_end: r1.try_into()?,
                    offset_ids: 0,
                    offset_src: src_residual,
                    _pad0: 0,
                    _pad1: 0,
                };
                let map_param_buffer =
                    src.device.write_uniform_params(any_as_bytes(&map_params))?;
                let map_bindings = [
                    src_entry,
                    buffer_binding(1, &ids.buffer),
                    buffer_binding_range(2, &dst.buffer, 0, dst_bytes as u64)?,
                    buffer_binding(3, &map_param_buffer),
                ];
                let workgroups = ids_count.div_ceil(WG_SIZE);
                src.device.run_compute(
                    &map_shader,
                    &map_entries,
                    &map_bindings,
                    workgroups,
                    "candle-wgpu-get-rows",
                )?;
            }
        } else {
            let bindings = [
                buffer_binding(0, &src.buffer),
                buffer_binding(1, &ids.buffer),
                buffer_binding(2, &dst.buffer),
                buffer_binding(3, &param_buffer),
            ];
            let rows: u32 = (left_size * ids_len).try_into()?;
            let work_items = match src.dtype {
                DType::U8 => rows.div_ceil(4),
                DType::BF16 => rows.div_ceil(2),
                _ => rows,
            };
            src.device.run_compute(
                &shader,
                &entries,
                &bindings,
                work_items.div_ceil(WG_SIZE),
                "candle-wgpu-get-rows",
            )?;
        }
        debug_assert_eq!(dst.count, dst_el);
        if src.dtype == DType::F16 {
            let copy = copy_shader(DType::F32, DType::F16)?;
            dst.run_copy_to_dtype(&dst_layout, DType::F16, &copy)
        } else {
            Ok(dst)
        }
    }

    fn run_gather_last_dim_f32(&self, ids: &Self, src_l: &Layout, ids_l: &Layout) -> Result<Self> {
        let (src, src_l) = self.materialize_contiguous(src_l)?;
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        if !matches!(
            src.dtype,
            DType::F32
                | DType::F16
                | DType::U8
                | DType::U32
                | DType::I64
                | DType::F64
                | DType::BF16
        ) {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "wgpu gather").bt());
        }
        if wgpu_f16_emulates_f32(&src.device, src.dtype) {
            let src_f32 = src.to_dtype(&src_l, DType::F32)?;
            let src_f32_l = Layout::contiguous(src_l.shape());
            return src_f32.run_gather_last_dim_f32(&ids, &src_f32_l, &ids_l);
        }
        let rank = src_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "wgpu gather rank-0").bt());
        }
        // Flatten mismatched-rank ids to 1D
        let ids_dim = if ids_l.dims().len() == rank {
            ids_l.dims()[rank - 1]
        } else {
            ids_l.dims().iter().product()
        };
        let left_size: usize = if ids_l.dims().len() == rank {
            ids_l.dims()[..rank - 1].iter().product()
        } else {
            1
        };
        let src_dim = src_l.dims()[rank - 1];
        let dst_shape = ids_l.shape().clone();
        let tmp_dtype = if src.dtype == DType::F16 {
            DType::F32
        } else {
            src.dtype
        };
        let dst = unsafe { src.device.alloc_uninit(&dst_shape, tmp_dtype)? };
        let params = GetRowsParams {
            offset_src: src_l.start_offset().try_into()?,
            offset_idx: ids_l.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: 1,
            stride_src2: src_dim.try_into()?,
            stride_src3: (src_dim * left_size).try_into()?,
            stride_idx0: 1,
            stride_idx1: ids_dim.try_into()?,
            stride_idx2: 0,
            stride_dst1: 1,
            stride_dst2: ids_dim.try_into()?,
            stride_dst3: (ids_dim * left_size).try_into()?,
            ne0: 1,
            n_rows: ids_dim.try_into()?,
            ne2: left_size.try_into()?,
            ne3: 1,
            idx1: left_size.try_into()?,
            idx2: 1,
        };
        const _: () = assert!(size_of::<GetRowsParams>() <= 256);
        let param_buffer = src.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &src.buffer),
            buffer_binding(1, &ids.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = match src.dtype {
            DType::F32 => candle_wgpu_kernels::get_rows_f32_shader(WG_SIZE),
            DType::F16 => candle_wgpu_kernels::get_rows_f16_shader(WG_SIZE),
            DType::BF16 => Some(candle_wgpu_kernels::ShaderSource::new(
                bf16_gather_last_dim_wgsl(),
            )),
            DType::U8 => Some(candle_wgpu_kernels::ShaderSource::new(
                u8_gather_last_dim_wgsl(),
            )),
            DType::U32 => candle_wgpu_kernels::get_rows_u32_shader(WG_SIZE),
            DType::I64 => Some(candle_wgpu_kernels::ShaderSource::new(
                i64_gather_last_dim_wgsl(),
            )),
            DType::F64 => Some(candle_wgpu_kernels::ShaderSource::new(
                f64_gather_last_dim_wgsl(),
            )),
            _ => None,
        }
        .ok_or_else(|| Error::Msg("wgpu shader get_rows.wgsl not embedded".into()).bt())?;
        let rows: u32 = (left_size * ids_dim).try_into()?;
        let work_items = match src.dtype {
            DType::U8 => rows.div_ceil(4),
            DType::BF16 => rows.div_ceil(2),
            _ => rows,
        };
        src.device.run_compute(
            &shader,
            &entries,
            &bindings,
            work_items.div_ceil(WG_SIZE),
            "candle-wgpu-gather",
        )?;
        if src.dtype == DType::F16 {
            let dst_layout = Layout::contiguous(dst_shape.clone());
            let copy = copy_shader(DType::F32, DType::F16)?;
            dst.run_copy_to_dtype(&dst_layout, DType::F16, &copy)
        } else {
            Ok(dst)
        }
    }

    /// Write a compact (contiguous, offset 0) tensor back into `self` at the
    /// positions described by `dst_l`. A contiguous view (including non-zero
    /// `start_offset`) is a single raw copy; a genuinely strided view uses the
    /// copy shader's destination-stride support where the dtype has a native
    /// copy kernel (F32/F16-with-SHADER_F16/U32/I32). Other strided destinations
    /// return an explicit error rather than silently corrupting the view.
    fn copy_compact_back_into_layout(&mut self, compact: &Self, dst_l: &Layout) -> Result<()> {
        let compact_l = Layout::contiguous(dst_l.shape().clone());
        if dst_l.is_contiguous() {
            return compact.copy_strided_src(self, dst_l.start_offset(), &compact_l);
        }
        let native_copy = matches!(self.dtype, DType::F32 | DType::U32 | DType::I32)
            || (self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device));
        if !native_copy {
            return Err(
                Error::UnsupportedDTypeForOp(self.dtype, "wgpu strided destination copy").bt(),
            );
        }
        let (_dims, dst_strides) = dims4(dst_l)?;
        let shader = copy_shader(self.dtype, self.dtype)?;
        compact.run_copy_into_with_dst_strides(
            &compact_l,
            self,
            dst_l.start_offset(),
            Some(dst_strides),
            &shader,
        )
    }

    fn run_scatter_set_last_dim_f32(
        &mut self,
        dst_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
    ) -> Result<()> {
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        let (src, src_l) = src.materialize_contiguous(src_l)?;
        // Zero-copy materialization shares the source Arc. If ids/src alias the
        // destination buffer (in-place scatter from a view of itself), take a
        // real copy so the kernel does not read the values it overwrites.
        let ids = if Arc::ptr_eq(&ids.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            ids.copy_strided_src(&mut copy, 0, &ids_l)?;
            copy
        } else {
            ids
        };
        let src = if Arc::ptr_eq(&src.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(src_l.shape(), src.dtype)? };
            src.copy_strided_src(&mut copy, 0, &src_l)?;
            copy
        } else {
            src
        };
        if !dst_l.is_contiguous() || dst_l.start_offset() != 0 {
            let mut compact = unsafe { self.device.alloc_uninit(dst_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut compact, 0, dst_l)?;
            let dst_cl = Layout::contiguous(dst_l.shape());
            compact.run_scatter_set_last_dim_f32(&dst_cl, &ids, &ids_l, &src, &src_l)?;
            self.copy_compact_back_into_layout(&compact, dst_l)?;
            return Ok(());
        }
        // Keep dtype coverage aligned with the Vulkan scatter_set path so token
        // I64 tensors (OmniVoice stage0) and other integer buffers work on wgpu.
        // BF16/U8/I64/F16 run native packed-word kernels; F64 uses a native
        // array<f64> store when the adapter has SHADER_F64. Only F64 on an
        // adapter without SHADER_F64 falls back to the exact F32 hub below.
        if !matches!(
            self.dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I32
                | DType::I64
                | DType::F64
        ) || self.dtype != src.dtype
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_set").bt());
        }
        // Zero-size inputs: no invocation can write anything. Skip the dispatch
        // (wgpu rejects zero-sized storage bindings) and match CPU's no-op.
        if src_l.shape().elem_count() == 0 || ids_l.shape().elem_count() == 0 {
            return Ok(());
        }
        if self.dtype == DType::F64 && !wgpu_shader_f64_enabled(&self.device) {
            // Exact CPU fallback (no SHADER_F64): avoids the former F32 hub's
            // silent precision loss. Both tested adapters expose SHADER_F64.
            let rank = dst_l.dims().len();
            if rank == 0 {
                return Err(
                    Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_set rank-0").bt(),
                );
            }
            let mut cpu = self.to_cpu_storage()?;
            let ids_cpu = ids.to_cpu_storage()?;
            let src_cpu = src.to_cpu_storage()?;
            cpu.scatter_set(dst_l, &ids_cpu, &ids_l, &src_cpu, &src_l, rank - 1)?;
            let new_self = self.device.storage_from_cpu_storage(&cpu)?;
            *self = new_self;
            return Ok(());
        }
        let rank = dst_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_set rank-0").bt());
        }
        let ids_dim = if ids_l.dims().len() == rank {
            ids_l.dims()[rank - 1]
        } else {
            ids_l.dims().iter().product()
        };
        let left_size: usize = if ids_l.dims().len() == rank {
            ids_l.dims()[..rank - 1].iter().product()
        } else {
            1
        };
        let dst_dim = dst_l.dims()[rank - 1];
        let params = GetRowsParams {
            offset_src: src_l.start_offset().try_into()?,
            offset_idx: ids_l.start_offset().try_into()?,
            offset_dst: dst_l.start_offset().try_into()?,
            stride_src1: 1,
            stride_src2: ids_dim.try_into()?,
            stride_src3: (ids_dim * left_size).try_into()?,
            stride_idx0: 1,
            stride_idx1: ids_dim.try_into()?,
            stride_idx2: 0,
            stride_dst1: 1,
            stride_dst2: dst_dim.try_into()?,
            stride_dst3: (dst_dim * left_size).try_into()?,
            ne0: 1,
            n_rows: ids_dim.try_into()?,
            ne2: left_size.try_into()?,
            ne3: 1,
            idx1: left_size.try_into()?,
            idx2: 1,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &src.buffer),
            buffer_binding(1, &ids.buffer),
            buffer_binding(2, &self.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = match self.dtype {
            DType::F32 => candle_wgpu_kernels::set_rows_f32_shader(WG_SIZE),
            DType::F16 if wgpu_shader_f16_enabled(&self.device) => {
                candle_wgpu_kernels::set_rows_f16_shader(WG_SIZE)
            }
            DType::F16 => candle_wgpu_kernels::set_rows_set_f16_emulated_shader(WG_SIZE),
            DType::BF16 => candle_wgpu_kernels::set_rows_set_bf16_shader(WG_SIZE),
            DType::U8 => candle_wgpu_kernels::set_rows_set_u8_shader(WG_SIZE),
            DType::U32 | DType::I32 => candle_wgpu_kernels::set_rows_u32_shader(WG_SIZE),
            DType::I64 => candle_wgpu_kernels::set_rows_set_i64_shader(WG_SIZE),
            DType::F64 => candle_wgpu_kernels::set_rows_set_f64_shader(WG_SIZE),
            _ => None,
        }
        .ok_or_else(|| Error::Msg("wgpu shader set_rows.wgsl not embedded".into()).bt())?;
        let rows: u32 = (left_size * ids_dim).try_into()?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.div_ceil(WG_SIZE),
            "candle-wgpu-scatter-set",
        )?;
        Ok(())
    }

    fn run_scatter_add_last_dim_f32(
        &mut self,
        dst_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
    ) -> Result<()> {
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        let (src, src_l) = src.materialize_contiguous(src_l)?;
        // Same aliasing guard as scatter_set: shared zero-copy inputs must not
        // overlap the destination buffer the kernel updates in place.
        let ids = if Arc::ptr_eq(&ids.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            ids.copy_strided_src(&mut copy, 0, &ids_l)?;
            copy
        } else {
            ids
        };
        let src = if Arc::ptr_eq(&src.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(src_l.shape(), src.dtype)? };
            src.copy_strided_src(&mut copy, 0, &src_l)?;
            copy
        } else {
            src
        };
        if !dst_l.is_contiguous() || dst_l.start_offset() != 0 {
            let mut compact = unsafe { self.device.alloc_uninit(dst_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut compact, 0, dst_l)?;
            let dst_cl = Layout::contiguous(dst_l.shape());
            compact.run_scatter_add_last_dim_f32(&dst_cl, &ids, &ids_l, &src, &src_l)?;
            self.copy_compact_back_into_layout(&compact, dst_l)?;
            return Ok(());
        }
        // Native: F32 (f32 CAS), F16 (native packed-half CAS when SHADER_F16,
        // else packed-u16 emulation), BF16 (packed-u16 CAS), U32 (atomicAdd),
        // U8 (byte-lane CAS, wrapping), I64 (lo/hi atomicAdd pair), F64
        // (software binary64 add on lo/hi CAS pair when SHADER_F64). Only F64
        // on an adapter without SHADER_F64 falls back to the F32 hub below.
        if self.dtype != src.dtype
            || !matches!(
                self.dtype,
                DType::F32
                    | DType::F16
                    | DType::BF16
                    | DType::U32
                    | DType::U8
                    | DType::I64
                    | DType::F64
            )
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_add").bt());
        }
        // Zero-size inputs: no invocation can write anything. Skip the dispatch
        // (wgpu rejects zero-sized storage bindings) and match CPU's no-op.
        if src_l.shape().elem_count() == 0 || ids_l.shape().elem_count() == 0 {
            return Ok(());
        }
        if self.dtype == DType::F64 && !wgpu_shader_f64_enabled(&self.device) {
            // Exact CPU fallback (no SHADER_F64): avoids the former F32 hub's
            // silent precision loss. Both tested adapters expose SHADER_F64.
            let rank = dst_l.dims().len();
            if rank == 0 {
                return Err(
                    Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_add rank-0").bt(),
                );
            }
            let mut cpu = self.to_cpu_storage()?;
            let ids_cpu = ids.to_cpu_storage()?;
            let src_cpu = src.to_cpu_storage()?;
            cpu.scatter_add_set(dst_l, &ids_cpu, &ids_l, &src_cpu, &src_l, rank - 1)?;
            let new_self = self.device.storage_from_cpu_storage(&cpu)?;
            *self = new_self;
            return Ok(());
        }
        let rank = dst_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu scatter_add rank-0").bt());
        }
        let ids_dim = if src_l.dims().len() == rank {
            src_l.dims()[rank - 1]
        } else {
            src_l.dims().iter().product()
        };
        let left_size: usize = if src_l.dims().len() == rank {
            src_l.dims()[..rank - 1].iter().product()
        } else {
            1
        };
        // `scatter_add` passes ids shaped like `src`; `index_add` passes one
        // rank-1 id row shared by every leading row, which maps to a zero ids
        // row stride in the shader.
        let ids_row_stride: usize = if ids_l.dims().len() == rank {
            ids_dim
        } else if ids_l.dims() == [ids_dim] || ids_l.dims().len() == 1 {
            0
        } else {
            return Err(Error::UnsupportedDTypeForOp(
                self.dtype,
                "wgpu scatter_add ids shape mismatch",
            )
            .bt());
        };
        let dst_dim = dst_l.dims()[rank - 1];
        let params = GetRowsParams {
            offset_src: src_l.start_offset().try_into()?,
            offset_idx: ids_l.start_offset().try_into()?,
            offset_dst: dst_l.start_offset().try_into()?,
            stride_src1: 1,
            stride_src2: ids_dim.try_into()?,
            stride_src3: (ids_dim * left_size).try_into()?,
            stride_idx0: 1,
            stride_idx1: ids_row_stride.try_into()?,
            stride_idx2: 0,
            stride_dst1: 1,
            stride_dst2: dst_dim.try_into()?,
            stride_dst3: (dst_dim * left_size).try_into()?,
            ne0: 1,
            n_rows: ids_dim.try_into()?,
            ne2: left_size.try_into()?,
            ne3: 1,
            idx1: left_size.try_into()?,
            idx2: 1,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &src.buffer),
            buffer_binding(1, &ids.buffer),
            buffer_binding(2, &self.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = match self.dtype {
            DType::F16 if wgpu_shader_f16_enabled(&self.device) => {
                candle_wgpu_kernels::set_rows_add_f16_shader(WG_SIZE)
            }
            DType::F16 => candle_wgpu_kernels::set_rows_add_f16_emulated_shader(WG_SIZE),
            DType::BF16 => candle_wgpu_kernels::set_rows_add_bf16_shader(WG_SIZE),
            DType::U32 => candle_wgpu_kernels::set_rows_add_u32_shader(WG_SIZE),
            DType::U8 => candle_wgpu_kernels::set_rows_add_u8_shader(WG_SIZE),
            DType::I64 => candle_wgpu_kernels::set_rows_add_i64_shader(WG_SIZE),
            DType::F64 => candle_wgpu_kernels::set_rows_add_f64_shader(WG_SIZE),
            _ => candle_wgpu_kernels::set_rows_add_f32_shader(WG_SIZE),
        }
        .ok_or_else(|| Error::Msg("wgpu shader set_rows.wgsl not embedded".into()).bt())?;
        let rows: u32 = (left_size * ids_dim).try_into()?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows.div_ceil(WG_SIZE),
            "candle-wgpu-scatter-add",
        )?;
        Ok(())
    }

    /// True when a rank >= 3 layout can be treated as a SINGLE flat batch dimension
    /// of arbitrary (possibly non-compact) `batch_stride` for the m == 1 batched
    /// GEMV kernels (`batched_gemv_f32` / `ctx_gemv_f32`). Exact port of the
    /// Vulkan helper (eaab92cc).
    ///
    /// Two requirements:
    ///   * every batch dim before the innermost one (`dims[..rank-3]`) is size 1, so
    ///     flattening `batch = product(dims[..rank-2])` has a UNIFORM stride
    ///     (`stride[rank-3]`) — one batch index maps linearly to one row of matrices;
    ///   * the trailing two dims `(rows, cols)` (the per-batch block the kernel
    ///     reduces/maps over) are contiguous (`stride[rank-2] == cols` and
    ///     `stride[rank-1] == 1`), so the kernel's `row*cols + col` addressing holds.
    ///
    /// This is exactly the shape produced by a `narrow`ed prefix of a grown KV-cache
    /// backing buffer (capacity > live length): the batch stride is the capacity
    /// stride instead of the compact `rows*cols`. A fully contiguous layout also
    /// passes; a genuinely strided-within-batch view fails and falls back to the
    /// generic per-batch path (correct, slower).
    fn batched_gemv_inner_contiguous(l: &Layout) -> bool {
        let rank = l.dims().len();
        if rank < 3 || l.dims()[..rank - 3].iter().any(|&d| d != 1) {
            return false;
        }
        l.stride()[rank - 2] == l.dims()[rank - 1] && l.stride()[rank - 1] == 1
    }

    /// m == 1 batched GEMV in a SINGLE dispatch over all `batch` matrices.
    ///
    /// This is the shape of the attention score/ctx matmuls during autoregressive
    /// decode (and any generic batched A@B with m == 1): lhs is a (batch, k) vector
    /// set, B is a contiguous (batch, n, k) matrix. Previously this routed to the
    /// generic GEMM dispatch, which is catastrophic for m == 1 (one workgroup per
    /// output element). The kernel reads B once per element, coalesced along K, and
    /// covers all batches in one dispatch. Requires contiguous lhs (batch, 1, k) and
    /// a contiguous (batch, n, k) B; the routing guard enforces that and any
    /// non-contiguous case falls back to the generic path.
    ///
    /// `rhs_t` is the already-transposed RHS: for a math RHS of (batch, k, n) this is
    /// the contiguous (batch, n, k) view/V such that B[b, i, k] = rhs_t[b, i, k].
    /// `lhs` (self) is (batch, m, k) with m == 1, so A[b, k] = self[b, 0, k].
    #[allow(clippy::too_many_arguments)]
    fn run_m1_gemv(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        debug_assert_eq!(m, 1);
        let dst_shape = Shape::from(vec![b, m, n]);
        // With SHADER_F16 the native f16 GEMV stores the exact f16 rounding of
        // its f32 accumulator directly (no f32 dst temp + conversion dispatch).
        // Without SHADER_F16 keep the historical f32 dst + cast-back path.
        let native_f16_out = self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device);
        let native_dst_dtype = if self.dtype == DType::F16 && !native_f16_out {
            DType::F32
        } else {
            self.dtype
        };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, native_dst_dtype)? };
        // Column-contiguous [k, n] RHS: stride_n == 1 is guaranteed by the dispatch
        // guard so a warp's 32 consecutive output columns read contiguous addresses.
        let params = GemvParams {
            k: k.try_into()?,
            n: n.try_into()?,
            offset_x: lhs_layout.start_offset().try_into()?,
            offset_w: rhs_layout.start_offset().try_into()?,
            stride_k: rhs_layout.stride()[0].try_into()?,
            stride_n: rhs_layout.stride()[1].try_into()?,
            offset_d: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            _pad3: 0,
            _pad4: 0,
            _pad5: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader_storage = if native_f16_out {
            candle_wgpu_kernels::gemv_shader_out(
                wgpu_kernel_dtype(self.dtype)?,
                candle_wgpu_kernels::DType::F16,
            )
        } else {
            candle_wgpu_kernels::gemv_shader(wgpu_kernel_dtype(self.dtype)?)
        }
        .ok_or_else(|| Error::Msg("wgpu shader gemv.wgsl not embedded".into()).bt())?;
        let shader = shader_storage.as_str();
        // One thread per output column: grid.x = ceil(n / WG_SIZE).
        let total_wg = n.div_ceil(WG_SIZE as usize);
        let (wg_x, wg_y) =
            compute_2d_workgroups(total_wg.try_into()?, wgpu_dispatch_wg_cap(&self.device));
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-gemv",
        )?;
        Ok(dst)
    }

    /// Fast m == 1 GEMV for a K-major RHS (`stride()[0] == 1`): W is a
    /// (k, n) view whose columns are contiguous along K, e.g. `weight.t()` of
    /// the (n, k) weight every `candle-nn` `Linear` stores. One warp reduces
    /// one output row over K with coalesced loads along K (see
    /// `gemv_kmajor.wgsl`), instead of the strided per-column reads of
    /// `gemv.wgsl`.
    ///
    /// Handles F32, native F16 (`SHADER_F16`, exact f16 dst), packed-u16 F16
    /// emulation (no `SHADER_F16`, exact f16 dst) and packed-u16 BF16. All
    /// variants write the final `self.dtype` directly.
    #[allow(clippy::too_many_arguments)]
    fn run_m1_gemv_kmajor(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        debug_assert_eq!(m, 1);
        let dst_shape = Shape::from(vec![b, m, n]);
        let kind = match self.dtype {
            DType::F32 => candle_wgpu_kernels::GemvKMajorDType::F32,
            DType::F16 if wgpu_shader_f16_enabled(&self.device) => {
                candle_wgpu_kernels::GemvKMajorDType::F16
            }
            DType::F16 => candle_wgpu_kernels::GemvKMajorDType::F16Emulated,
            DType::BF16 => candle_wgpu_kernels::GemvKMajorDType::BF16,
            other => return Err(Error::UnsupportedDTypeForOp(other, "wgpu kmajor gemv").bt()),
        };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, self.dtype)? };
        let params = GemvKmajParams {
            k: k.try_into()?,
            n: n.try_into()?,
            offset_x: lhs_layout.start_offset().try_into()?,
            offset_w: rhs_layout.start_offset().try_into()?,
            stride_n: rhs_layout.stride()[1].try_into()?,
            offset_d: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader_storage = candle_wgpu_kernels::gemv_kmajor_shader(kind)
            .ok_or_else(|| Error::Msg("wgpu shader gemv_kmajor.wgsl not embedded".into()).bt())?;
        let shader = shader_storage.as_str();
        // One 64-lane group per output row; 4 rows per 256-thread workgroup.
        let total_wg = n.div_ceil(candle_wgpu_kernels::GEMV_KMAJOR_ROWS_PER_WG as usize);
        let (wg_x, wg_y) =
            compute_2d_workgroups(total_wg.try_into()?, wgpu_dispatch_wg_cap(&self.device));
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-gemv-kmajor",
        )?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batched_gemv_f32(
        &self,
        rhs_t: &Self,
        lhs_layout: &Layout,
        rhs_t_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        debug_assert_eq!(m, 1);
        let dst_shape = Shape::from(vec![b, 1, n]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        // Batch strides come from the layouts so a `narrow`ed prefix of a grown
        // KV-cache backing buffer (capacity > live length, batch stride == capacity
        // stride) routes correctly; a compact batch preserves stride == n*k/m*k.
        let rank = rhs_t_layout.dims().len();
        let batch_stride_a = if lhs_layout.dims().len() >= 3 {
            lhs_layout.stride()[lhs_layout.dims().len() - 3]
        } else {
            m * k
        };
        let batch_stride_b = if rank >= 3 {
            rhs_t_layout.stride()[rank - 3]
        } else {
            n * k
        };
        let params = BatchedGemvParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            batch: b.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_t_layout.start_offset().try_into()?,
            offset_d: 0,
            batch_stride_a: batch_stride_a.try_into()?,
            batch_stride_b: batch_stride_b.try_into()?,
            batch_stride_d: n.try_into()?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            _pad3: 0,
            _pad4: 0,
            _pad5: 0,
            _pad6: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs_t.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::batched_gemv_f32_shader().ok_or_else(|| {
            Error::Msg("wgpu shader batched_gemv_f32.wgsl not embedded".into()).bt()
        })?;
        // grid.x = ceil(n / 4) output-column tiles, grid.y = batch, 128 threads/group.
        let wg_x = n.div_ceil(candle_wgpu_kernels::BATCHED_GEMV_F32_OUTPUTS_PER_WG as usize);
        let (wg_x, wg_y) = compute_2d_workgroups(
            (wg_x as u32).checked_mul(b.try_into()?).ok_or_else(|| {
                Error::Msg("wgpu backend op batched gemv workgroup overflow".into()).bt()
            })?,
            wgpu_dispatch_wg_cap(&self.device),
        );
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-gemv",
        )?;
        Ok(dst)
    }

    /// m == 1 batched CONTEXT GEMV reading V in its NATURAL layout:
    ///   out[b, i] = sum_l A[b, l] * V[b, l, i]
    /// where V is the (batch, l, head_dim) cache (head_dim contiguous inner).
    /// Port of the Vulkan `ctx_gemv_f32.comp` (eaab92cc); the score matmul uses
    /// `run_batched_gemv_f32`, the CONTEXT matmul reduces over the strided kv length
    /// instead, so this reads V natively — no per-step V^T materialization.
    ///
    /// `rhs` is the natural-layout V. `lhs` (self) is (batch, m, k) with m == 1, so
    /// A[b, l] = self[b, 0, l]. Both batches use stride-aware `batch_stride`
    /// params (a `narrow`ed grown-cache prefix with capacity stride routes here).
    #[allow(clippy::too_many_arguments)]
    fn run_ctx_gemv_f32(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        debug_assert_eq!(m, 1);
        let dst_shape = Shape::from(vec![b, 1, n]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        // Stride-aware (see `run_batched_gemv_f32`): read V's actual batch stride so a
        // `narrow`ed grown expanded-KV-cache view (capacity > live length) routes here.
        let rhs_rank = rhs_layout.dims().len();
        let batch_stride_a = if lhs_layout.dims().len() >= 3 {
            lhs_layout.stride()[lhs_layout.dims().len() - 3]
        } else {
            m * k
        };
        let batch_stride_b = if rhs_rank >= 3 {
            rhs_layout.stride()[rhs_rank - 3]
        } else {
            k * n
        };
        let params = BatchedGemvParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            batch: b.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_layout.start_offset().try_into()?,
            offset_d: 0,
            batch_stride_a: batch_stride_a.try_into()?,
            batch_stride_b: batch_stride_b.try_into()?,
            batch_stride_d: n.try_into()?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            _pad3: 0,
            _pad4: 0,
            _pad5: 0,
            _pad6: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let shader = candle_wgpu_kernels::ctx_gemv_f32_shader()
            .ok_or_else(|| Error::Msg("wgpu shader ctx_gemv_f32.wgsl not embedded".into()).bt())?;
        // grid.x = ceil(n / 32) head_dim tiles (32 columns/warp), grid.y = batch.
        let wg_x = n.div_ceil(candle_wgpu_kernels::CTX_GEMV_F32_I_GROUP as usize);
        let (wg_x, wg_y) = compute_2d_workgroups(
            (wg_x as u32).checked_mul(b.try_into()?).ok_or_else(|| {
                Error::Msg("wgpu backend op ctx gemv workgroup overflow".into()).bt()
            })?,
            wgpu_dispatch_wg_cap(&self.device),
        );
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-ctx-gemv",
        )?;
        Ok(dst)
    }

    fn run_matmul_f32(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if self.dtype != rhs.dtype {
            let promote_to = if self.dtype == DType::F64 || rhs.dtype == DType::F64 {
                DType::F64
            } else if self.dtype == DType::F32 || rhs.dtype == DType::F32 {
                DType::F32
            } else if self.dtype == DType::BF16 || rhs.dtype == DType::BF16 {
                DType::BF16
            } else {
                DType::F16
            };
            let lhs = if self.dtype != promote_to {
                self.to_dtype(lhs_l, promote_to)?
            } else {
                self.materialize_contiguous(lhs_l)?.0
            };
            let rhs = if rhs.dtype != promote_to {
                rhs.to_dtype(rhs_l, promote_to)?
            } else {
                rhs.materialize_contiguous(rhs_l)?.0
            };
            let flat_lhs = Layout::contiguous(lhs_l.shape().clone());
            let flat_rhs = Layout::contiguous(rhs_l.shape().clone());
            return lhs.run_matmul_f32(&rhs, (b, m, n, k), &flat_lhs, &flat_rhs);
        }
        if self.dtype != DType::F32
            && self.dtype != DType::F16
            && self.dtype != DType::BF16
            && self.dtype != DType::F64
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu matmul").bt());
        }
        let rank = lhs_l.dims().len();
        if rank == rhs_l.dims().len() && rank > 4 {
            if b != lhs_l.dims()[..rank - 2].iter().product::<usize>()
                || b != rhs_l.dims()[..rank - 2].iter().product::<usize>()
            {
                return Err(unsupported("matmul batch"));
            }
            if lhs_l.is_contiguous() && rhs_l.is_contiguous() {
                let lhs_flat_l = Layout::contiguous_with_offset((b, m, k), lhs_l.start_offset());
                let rhs_flat_l = Layout::contiguous_with_offset((b, k, n), rhs_l.start_offset());
                return self.run_matmul_f32(rhs, (b, m, n, k), &lhs_flat_l, &rhs_flat_l);
            }
            let lhs_l = if wgpu_f16_emulates_f32(&self.device, self.dtype) {
                let lhs = self.materialize_rank_gt4_matmul_operand_to_f32(lhs_l, b, m, k)?;
                let rhs = rhs.materialize_rank_gt4_matmul_operand_to_f32(rhs_l, b, k, n)?;
                let lhs_l = Layout::contiguous(Shape::from(vec![b, m, k]));
                let rhs_l = Layout::contiguous(Shape::from(vec![b, k, n]));
                let out = lhs.run_matmul_f32(&rhs, (b, m, n, k), &lhs_l, &rhs_l)?;
                let out_l = Layout::contiguous(Shape::from(vec![b, m, n]));
                return out.to_dtype(&out_l, self.dtype);
            } else {
                self.materialize_rank_gt4_matmul_operand(lhs_l, b, m, k)?
            };
            let rhs = rhs.materialize_rank_gt4_matmul_operand(rhs_l, b, k, n)?;
            let lhs_flat_l = Layout::contiguous(Shape::from(vec![b, m, k]));
            let rhs_flat_l = Layout::contiguous(Shape::from(vec![b, k, n]));
            return lhs_l.run_matmul_f32(&rhs, (b, m, n, k), &lhs_flat_l, &rhs_flat_l);
        }
        if rank != rhs_l.dims().len() || rank < 2 {
            return Err(unsupported("matmul rank"));
        }
        if b != lhs_l.dims()[..rank - 2].iter().product::<usize>() {
            return Err(unsupported("matmul batch"));
        }
        // m == 1 rank-2 K-major GEMV for F16 on adapters without SHADER_F16:
        // the packed-u16 kernel writes the F16 result directly, avoiding the
        // F32 materialization hub (which would transpose+cast the whole
        // weight). N-major layouts keep the existing hub/legacy path.
        if b == 1
            && m == 1
            && rank == 2
            && rank == rhs_l.dims().len()
            && self.dtype == DType::F16
            && !wgpu_shader_f16_enabled(&self.device)
            && lhs_l.is_contiguous()
            && rhs_l.stride()[0] == 1
            && !(rhs_l.is_contiguous() && rhs_l.stride()[1] == 1)
        {
            return self.run_m1_gemv_kmajor(rhs, lhs_l, rhs_l, b, m, n, k);
        }
        if wgpu_f16_emulates_f32(&self.device, self.dtype) {
            let lhs_f32 = self.materialize_to_f32(lhs_l)?;
            let rhs_f32 = rhs.materialize_to_f32(rhs_l)?;
            let lhs_f32_l = Layout::contiguous(lhs_l.shape().clone());
            let rhs_f32_l = Layout::contiguous(rhs_l.shape().clone());
            let out_f32 = lhs_f32.run_matmul_f32(&rhs_f32, (b, m, n, k), &lhs_f32_l, &rhs_f32_l)?;
            let out_l = Layout::contiguous(Shape::from(vec![b, m, n]));
            return out_f32.to_dtype(&out_l, self.dtype);
        }

        // m == 1 batched (attention score shapes: q @ k^T, RHS is a transposed view
        // whose transpose-complement is a contiguous (batch, n, k) matrix): run every
        // batch in ONE GEMV dispatch instead of the generic GEMM (pathological for
        // m == 1). A GEMV reads B once, coalesced over K. Only fires when the
        // contiguous B view is available with no per-batch copy; any non-contiguous
        // or strided shape falls back to the generic dispatches below (still correct).
        // This is the wgpu mirror of the Vulkan `run_batched_gemv_f32` guard (B10),
        // relaxed to `batched_gemv_inner_contiguous` (eaab92cc) so a `narrow`ed
        // prefix of a grown KV-cache backing (batch stride == capacity stride)
        // routes to the single-dispatch GEMV without materializing B^T.
        if rank > 2 && self.dtype == DType::F32 && m == 1 {
            let rhs_t_src = rhs_l.transpose(rank - 2, rank - 1)?;
            if lhs_l.dims()[..rank - 2] == rhs_l.dims()[..rank - 2]
                && lhs_l.is_contiguous()
                && Self::batched_gemv_inner_contiguous(&rhs_t_src)
            {
                let dst = self.run_batched_gemv_f32(rhs, lhs_l, &rhs_t_src, b, m, n, k)?;
                return Ok(dst);
            }
        }
        // m == 1 batched CONTEXT shape (probs @ V): V is the NATURAL-layout
        // (batch, kv, head_dim) cache with head_dim contiguous inner and a possibly
        // non-compact batch stride (a `narrow`ed grown-cache prefix). Reading V
        // natively skips the per-token V^T materialization (the pp4096 residual on
        // Vulkan). The score path's k^T view has a strided inner dim and never
        // matches `batched_gemv_inner_contiguous`, so it keeps its own dispatch.
        if rank > 2
            && self.dtype == DType::F32
            && m == 1
            && lhs_l.dims()[..rank - 2] == rhs_l.dims()[..rank - 2]
            && lhs_l.is_contiguous()
            && Self::batched_gemv_inner_contiguous(rhs_l)
        {
            let dst = self.run_ctx_gemv_f32(rhs, lhs_l, rhs_l, b, m, n, k)?;
            return Ok(dst);
        }

        // m == 1 rank-2 dense matmul (decode-time weight projections: qkv/o_proj/
        // gate_up/down/lm_head): route to a purpose-built GEMV instead of the generic
        // tiled GEMM, which is catastrophic for m == 1 (one thread per output element
        // with strided transposed-RHS reads; measured ~5-12 GFLOP/s).
        //   * N-major RHS (contiguous (k, n), unit column stride): `gemv.wgsl`
        //     one thread per output column with coalesced reads across columns.
        //   * K-major RHS (stride[0] == 1, e.g. a (n, k) weight viewed transposed
        //     as (k, n), the layout every `Linear` stores): `gemv_kmajor.wgsl`
        //     one warp per output row reducing over K with coalesced K loads.
        //     BF16 uses the same K-major kernel (packed-u16 output).
        // Anything else keeps the generic dispatch.
        if b == 1
            && m == 1
            && rank == 2
            && (self.dtype == DType::F16 || self.dtype == DType::F32)
            && lhs_l.is_contiguous()
            && rhs_l.is_contiguous()
            && rhs_l.stride()[1] == 1
        {
            let dst = self.run_m1_gemv(rhs, lhs_l, rhs_l, b, m, n, k)?;
            // F32 and native-F16 (SHADER_F16) GEMV already write the final dst
            // dtype. Only the legacy F16-without-SHADER_F16 path produced an f32
            // dst that still needs rounding back to F16.
            if dst.dtype != self.dtype {
                let out_l = Layout::contiguous(Shape::from(vec![b, m, n]));
                return dst.to_dtype(&out_l, self.dtype);
            }
            return Ok(dst);
        }
        if b == 1
            && m == 1
            && rank == 2
            && (self.dtype == DType::F16 || self.dtype == DType::F32 || self.dtype == DType::BF16)
            && lhs_l.is_contiguous()
            && rhs_l.stride()[0] == 1
        {
            return self.run_m1_gemv_kmajor(rhs, lhs_l, rhs_l, b, m, n, k);
        }

        let mut lhs_contiguous = None;
        let (lhs, lhs_layout) = if lhs_l.is_contiguous() {
            (self, lhs_l.clone())
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(lhs_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, lhs_l)?;
            lhs_contiguous = Some(tmp);
            (
                lhs_contiguous.as_ref().unwrap(),
                Layout::contiguous(lhs_l.shape().clone()),
            )
        };
        let (_, lhs_offset_residual) =
            storage_view_aligned_offset(&self.device, self.dtype, lhs_layout.start_offset())?;

        // Large F32 GEMM binds contiguous (K,N) RHS as a virtual B^T via
        // stride_0k — measured faster than materializing on RTX 3060 (including
        // tall 64×4096: materialize regressed ~6× batch20). Keep virtual.
        // F16 reg-tile takes the same virtual-B^T path when eligible (no VEC:
        // stride_0k != 1 rules the vectorized variant out below).
        #[cfg(target_arch = "wasm32")]
        let will_use_warptile = false;
        #[cfg(not(target_arch = "wasm32"))]
        let will_use_warptile = (self.dtype == DType::F32 && m >= 64 && n >= 64 && k >= 64)
            || (self.dtype == DType::F16
                && self
                    .device
                    .inner
                    .features
                    .contains(wgpu::Features::SHADER_F16)
                && m.max(n) >= 32
                && k >= 32);
        let rhs_skip_transpose = will_use_warptile
            && rhs_l.is_contiguous()
            && rhs_l.start_offset() == 0
            && rhs_l.dims().len() == rank
            && rhs_l.dims()[rank - 2] == k
            && rhs_l.dims()[rank - 1] == n;

        let rhs_t_src_layout = rhs_l.transpose(rank - 2, rank - 1)?;
        let rhs_t_materialized = if rhs_skip_transpose
            || (rhs_t_src_layout.is_contiguous() && rhs_t_src_layout.start_offset() == 0)
        {
            None
        } else {
            let rhs_t_shape = rhs_t_src_layout.shape().clone();
            let mut tmp = unsafe { rhs.device.alloc_uninit(&rhs_t_shape, rhs.dtype)? };
            rhs.copy_strided_src(&mut tmp, 0, &rhs_t_src_layout)?;
            Some(tmp)
        };
        // Physical (...,K,N): B^T[n_i,k_i] @ k_i*N + n_i → stride_01=1, stride_0k=N.
        // Contiguous B^T (...,N,K): stride_01=K, stride_0k=1.
        let (rhs_t, rhs_t_layout, stride_0k, stride_01_rhs) =
            if let Some(ref tmp) = rhs_t_materialized {
                (
                    tmp,
                    Layout::contiguous(rhs_t_src_layout.shape().clone()),
                    1,
                    k,
                )
            } else if rhs_skip_transpose {
                (rhs, rhs_l.clone(), n, 1)
            } else {
                (rhs, rhs_t_src_layout.clone(), 1, k)
            };

        let lhs_stride = lhs_layout.stride();
        let rhs_view_stride = rhs_t_layout.stride();
        let bs02 = if rank >= 3 {
            lhs_layout.dims()[rank - 3]
        } else {
            1
        };
        let bs03 = if rank >= 4 {
            lhs_layout.dims()[rank - 4]
        } else {
            1
        };
        let lhs_stride_batch_inner = if rank >= 3 {
            lhs_stride[rank - 3]
        } else {
            m * k
        };
        let lhs_stride_batch_outer = if rank >= 4 {
            lhs_stride[rank - 4]
        } else {
            b * m * k
        };
        // Batch strides from the bound RHS view (physical K,N or B^T).
        // Rank-2 batch stride is always k*n elements (same for either layout).
        let rhs_stride_batch_inner = if rank >= 3 {
            rhs_view_stride[rank - 3]
        } else {
            k * n
        };
        let rhs_stride_batch_outer = if rank >= 4 {
            rhs_view_stride[rank - 4]
        } else {
            b * n * k
        };

        let dst_shape = Shape::from(vec![b, m, n]);
        // With SHADER_F16 the native F16 GEMM kernels store the exact f16
        // rounding of their f32 accumulators directly into an F16 dst buffer
        // (mul_mat.wgsl / mul_mat_reg_tile.wgsl with DST_F16), avoiding the
        // full-size f32 temp and conversion dispatch. Without SHADER_F16 (the
        // RX 570 path) keep the historical f32 dst + cast-back behaviour.
        // BF16's shader already writes packed-bf16 directly (same byte count).
        let native_f16_out = self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device);
        let native_dst_dtype = if self.dtype == DType::F16 && !native_f16_out {
            DType::F32
        } else {
            self.dtype
        };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, native_dst_dtype)? };
        let dst_layout = Layout::contiguous(dst_shape);
        // Contiguous LHS (..., M, K) has unit K stride.
        let lhs_k_stride = 1usize;
        let params = MulMatParams {
            offset_src0: 0,
            offset_src1: lhs_offset_residual,
            offset_dst: 0,
            m: n.try_into()?,
            n: m.try_into()?,
            k: k.try_into()?,
            stride_01: stride_01_rhs.try_into()?,
            stride_11: lhs_stride[rank - 2].try_into()?,
            stride_02: rhs_stride_batch_inner.try_into()?,
            stride_12: lhs_stride_batch_inner.try_into()?,
            stride_03: rhs_stride_batch_outer.try_into()?,
            stride_13: lhs_stride_batch_outer.try_into()?,
            bs02: bs02.try_into()?,
            bs03: bs03.try_into()?,
            broadcast2: 1,
            broadcast3: 1,
            stride_0k: stride_0k.try_into()?,
            stride_1k: lhs_k_stride.try_into()?,
            _pad0: 0,
            _pad1: 0,
        };
        let slot = self.device.inner.uniform_dyn_slot;
        let param_buffer = self.device.uniform_dyn_buffer()?;
        let param_bytes = any_as_bytes(&params);
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry_dyn(3, slot),
        ];
        // Register-tiled GEMM (mul_mat_reg_tile) is dramatically faster than the
        // naive mul_mat.wgsl path for large dense F32/F16 problems. It reuses the
        // f16 workgroup cache path and therefore requires SHADER_F16.
        let shader_storage;
        let matmul_label: &'static str;
        let mut use_reg_tile = false;
        let mut use_warptile = false;
        let shader: &candle_wgpu_kernels::ShaderSource = match self.dtype {
            DType::F32 => {
                // Portable WebGPU (wasm32): use the generic dense GEMM only.
                // Warptile / reg-tile / coop paths are tuned and validated on
                // native Vulkan-via-wgpu; on browsers they have produced silent
                // wrong Whisper decode (CPU and desktop wgpu remain correct).
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (m, n, k);
                    matmul_label = "candle-wgpu-matmul";
                    shader_storage = candle_wgpu_kernels::matmul_f32_shader().ok_or_else(|| {
                        Error::Msg("wgpu shader mul_mat.wgsl not embedded".into()).bt()
                    })?;
                    &shader_storage
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    // Cooperative matrix: Ampere+ Vulkan exposes 16×16 f16 A/B → f32 C.
                    // Mixed-precision for large GEMMs; small squares stay full-f32 warptile.
                    let coop_ok = self.device.inner.coop_matmul_enabled
                    && self
                        .device
                        .inner
                        .features
                        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
                    && self
                        .device
                        .inner
                        .features
                        .contains(wgpu::Features::SHADER_F16)
                    && m >= 64
                    && n >= 64
                    && k >= 64
                    // Exclude small square smokes (64³) where f16 error exceeds
                    // tight abs tols; allow tall/wide (e.g. 64×4096) and ≥128².
                    // The 16-alignment checks were REMOVED: mul_mat_coop_64.wgsl
                    // already zero-fills out-of-range shared-tile loads and
                    // clips stores (kernel handles ragged m/n/k), and pi3x
                    // linears are m=3903/1301 — unaligned m forced ~515 GEMMs
                    // per model onto the scalar warptile at 40ms/ea (20.8s GPU
                    // of the 87s wall).
                    && (m >= 128 || n >= 128)
                    && params.stride_1k == 1;
                    if coop_ok {
                        use_warptile = true;
                        // coop64 (64×64, 512 thr) measured faster than the 128×64
                        // dual-MMA on BOTH squares and tall GEMMs (RTX 3060):
                        // 1024³ 0.53 vs 0.55 sync / 0.426 vs 0.446 batch20;
                        // 64×4096 0.545 vs 0.685 sync / 0.448 vs 0.585 batch20.
                        matmul_label = "candle-wgpu-matmul-coop64";
                        shader_storage =
                            candle_wgpu_kernels::matmul_coop_64_shader().ok_or_else(|| {
                                Error::Msg("wgpu shader mul_mat_coop_64.wgsl not embedded".into())
                                    .bt()
                            })?;
                        &shader_storage
                    } else if m >= 64 && n >= 64 && k >= 64 && params.stride_1k == 1 {
                        matmul_label = "candle-wgpu-matmul-warptile";
                        use_warptile = true;
                        shader_storage =
                            candle_wgpu_kernels::matmul_warptile_shader().ok_or_else(|| {
                                Error::Msg("wgpu shader mul_mat_warptile.wgsl not embedded".into())
                                    .bt()
                            })?;
                        &shader_storage
                    } else if m.max(n) >= 32 && k >= 32 {
                        matmul_label = "candle-wgpu-matmul-fast";
                        use_reg_tile = true;
                        // VEC loads assume contiguous K (unit stride_0k / stride_1k)
                        // AND a VEC_SIZE-aligned row base: init_shmem_src0/src1 read
                        // `src[src_idx / VEC_SIZE]` and store 4 consecutive shmem
                        // slots, which is only the elements src_idx..src_idx+3 when
                        // every row base (global_row * stride_01 / stride_11) is
                        // 4-aligned. Row strides here equal K, so an odd K (e.g. 77,
                        // the SD1.5 cross-attention context width) rotates every
                        // row's vec4 lanes and silently corrupts the dot products.
                        // K%4!=0 must take the SCALAR reg-tile path. The same holds
                        // for every other term entering src_idx (batch strides,
                        // storage offsets) and for the vectorized dst store.
                        let vectorized = m.is_multiple_of(4)
                            && n.is_multiple_of(4)
                            && params.stride_0k == 1
                            && params.stride_1k == 1
                            && params.stride_01.is_multiple_of(4)
                            && params.stride_11.is_multiple_of(4)
                            && params.stride_02.is_multiple_of(4)
                            && params.stride_03.is_multiple_of(4)
                            && params.stride_12.is_multiple_of(4)
                            && params.stride_13.is_multiple_of(4)
                            && params.offset_src0.is_multiple_of(4)
                            && params.offset_src1.is_multiple_of(4)
                            && params.offset_dst.is_multiple_of(4);
                        shader_storage = candle_wgpu_kernels::matmul_fast_shader(
                            wgpu_kernel_dtype(DType::F32)?,
                            vectorized,
                        )
                        .ok_or_else(|| {
                            Error::Msg("wgpu shader mul_mat_reg_tile.wgsl not embedded".into()).bt()
                        })?;
                        &shader_storage
                    } else {
                        matmul_label = "candle-wgpu-matmul";
                        shader_storage =
                            candle_wgpu_kernels::matmul_f32_shader().ok_or_else(|| {
                                Error::Msg("wgpu shader mul_mat.wgsl not embedded".into()).bt()
                            })?;
                        &shader_storage
                    }
                } // not(wasm32)
            }
            DType::F16 => {
                // f16 reg-tile is valid (shmem is f16). The shader zero-fills
                // out-of-range shared-memory loads and clips its stores, so
                // ragged M/N/K are safe; only the VEC variant needs aligned
                // dims/strides (a partial trailing vec4 would be dropped).
                // Odd voxel counts are the norm in the sparse VAE, so the old
                // tile-aligned-only gate routed every sparse-conv GEMM to the
                // naive one-thread-per-output kernel (measured 158 ms/GEMM on
                // TRELLIS.2 vs 1.8 ms through reg-tile).
                if self
                    .device
                    .inner
                    .features
                    .contains(wgpu::Features::SHADER_F16)
                    && m.max(n) >= 32
                    && k >= 32
                {
                    matmul_label = "candle-wgpu-matmul-fast";
                    use_reg_tile = true;
                    // VEC loads assume contiguous K (unit stride_0k / stride_1k),
                    // mirroring the F32 reg-tile selection. The native inputs are
                    // materialized contiguous here (or the RHS virtual B^T).
                    // Same VEC_SIZE-alignment requirement as the F32 branch:
                    // batch strides / storage offsets are layout-dependent.
                    let vectorized = params.stride_0k == 1
                        && params.stride_1k == 1
                        && m.is_multiple_of(4)
                        && n.is_multiple_of(4)
                        && params.stride_01.is_multiple_of(4)
                        && params.stride_11.is_multiple_of(4)
                        && params.stride_02.is_multiple_of(4)
                        && params.stride_03.is_multiple_of(4)
                        && params.stride_12.is_multiple_of(4)
                        && params.stride_13.is_multiple_of(4)
                        && params.offset_src0.is_multiple_of(4)
                        && params.offset_src1.is_multiple_of(4)
                        && params.offset_dst.is_multiple_of(4);
                    shader_storage = if native_f16_out {
                        candle_wgpu_kernels::matmul_fast_shader_out(
                            wgpu_kernel_dtype(DType::F16)?,
                            vectorized,
                            candle_wgpu_kernels::DType::F16,
                        )
                    } else {
                        candle_wgpu_kernels::matmul_fast_shader(
                            wgpu_kernel_dtype(DType::F16)?,
                            vectorized,
                        )
                    }
                    .ok_or_else(|| {
                        Error::Msg("wgpu shader mul_mat_reg_tile.wgsl not embedded".into()).bt()
                    })?;
                    &shader_storage
                } else {
                    matmul_label = "candle-wgpu-matmul";
                    shader_storage = if native_f16_out {
                        candle_wgpu_kernels::matmul_f16_shader_out(candle_wgpu_kernels::DType::F16)
                    } else {
                        candle_wgpu_kernels::matmul_f16_shader()
                    }
                    .ok_or_else(|| {
                        Error::Msg("wgpu shader mul_mat.wgsl not embedded".into()).bt()
                    })?;
                    &shader_storage
                }
            }
            DType::BF16 => {
                matmul_label = "candle-wgpu-matmul-bf16";
                shader_storage = candle_wgpu_kernels::matmul_bf16_shader().ok_or_else(|| {
                    Error::Msg("wgpu shader mul_mat_bf16.wgsl not embedded".into()).bt()
                })?;
                &shader_storage
            }
            DType::F64 => {
                matmul_label = "candle-wgpu-matmul-f64";
                shader_storage = candle_wgpu_kernels::matmul_f64_shader().ok_or_else(|| {
                    Error::Msg("wgpu shader mul_mat_f64.wgsl not embedded".into()).bt()
                })?;
                &shader_storage
            }
            _ => {
                return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu matmul").bt());
            }
        };
        let max_binding_bytes = self.device.inner.limits.max_storage_buffer_binding_size as usize;
        let align = self.device.inner.limits.min_storage_buffer_offset_alignment as usize;
        let dst_bytes = byte_len(native_dst_dtype, b * m * n, "wgpu matmul dst")?;
        let input_elem_size = self.dtype.size_in_bytes().max(1);
        let dst_elem_size = native_dst_dtype.size_in_bytes().max(1);
        // Actual aligned-base span = residual bytes + view bytes (not + align).
        let lhs_span_elems =
            (lhs_offset_residual as usize).saturating_add(lhs_layout.shape().elem_count());
        let lhs_bytes = lhs_span_elems
            .saturating_mul(input_elem_size)
            .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize);
        let rhs_bytes = layout_binding_bytes(rhs_t, &rhs_t_layout);
        let needs_batch_chunk = dst_bytes > max_binding_bytes
            || lhs_bytes > max_binding_bytes
            || rhs_bytes > max_binding_bytes;
        if needs_batch_chunk {
            if b <= 1 {
                let mut msg = format!(
                    "wgpu matmul binding exceeds max_storage_buffer_binding_size (dst={dst_bytes}, lhs={lhs_bytes}, rhs={rhs_bytes}, max={max_binding_bytes}, shape=({b},{m},{n},{k}), lhs_dims={:?}, rhs_dims={:?}, lhs_contig={}, rhs_contig={})",
                    lhs_layout.dims(),
                    rhs_t_layout.dims(),
                    lhs_layout.is_contiguous(),
                    rhs_t_layout.is_contiguous(),
                );
                if std::env::var_os("CANDLE_DEBUG_MATMUL_SHAPE").is_some() {
                    msg.push('\n');
                    msg.push_str(&std::backtrace::Backtrace::force_capture().to_string());
                }
                return Err(Error::Msg(msg).bt());
            }
            // Worst-case per-batch binding spans: residual bounded by the
            // aligned base of each batch's start element (not a full `align`),
            // including destination and rhs residuals so a matrix that fits
            // alone but not with its residual fails here with a clear error.
            let (max_dst_batch_bytes, max_lhs_batch_bytes, max_rhs_batch_bytes) =
                matmul_batch_binding_bytes((m, n, k), input_elem_size, dst_elem_size, align);
            if max_dst_batch_bytes > max_binding_bytes
                || max_lhs_batch_bytes > max_binding_bytes
                || max_rhs_batch_bytes > max_binding_bytes
            {
                return Err(Error::Msg(format!(
                    "wgpu matmul per-batch binding exceeds max_storage_buffer_binding_size (dst={max_dst_batch_bytes}, lhs={max_lhs_batch_bytes}, rhs={max_rhs_batch_bytes}, max={max_binding_bytes})"
                ))
                .bt());
            }
            let max_per_dim = wgpu_dispatch_wg_cap(&self.device);
            let total_wg = if use_warptile {
                let (bm, bn, _) = if matmul_label.contains("coop64") {
                    candle_wgpu_kernels::matmul_coop_64_tile_shape()
                } else {
                    candle_wgpu_kernels::matmul_warptile_tile_shape()
                };
                n.div_ceil(bm as usize)
                    .checked_mul(m.div_ceil(bn as usize))
                    .ok_or_else(|| {
                        Error::Msg("wgpu backend op matmul workgroup overflow".into()).bt()
                    })?
                    .try_into()?
            } else if use_reg_tile {
                let (tile_m, tile_n, wg_size_m, wg_size_n, _) =
                    candle_wgpu_kernels::matmul_fast_tile_shape();
                let tile_m_s = (tile_m * wg_size_m) as usize;
                let tile_n_s = (tile_n * wg_size_n) as usize;
                m.div_ceil(tile_n_s)
                    .checked_mul(n.div_ceil(tile_m_s))
                    .ok_or_else(|| {
                        Error::Msg("wgpu backend op matmul workgroup overflow".into()).bt()
                    })?
                    .try_into()?
            } else {
                (m * n).try_into().map(|v: u32| v.div_ceil(WG_SIZE))?
            };
            let (wg_x, wg_y) = compute_2d_workgroups(total_wg, max_per_dim);
            let mut chunk_params = params;
            chunk_params.bs02 = 1;
            chunk_params.bs03 = 1;
            chunk_params.broadcast2 = 1;
            chunk_params.broadcast3 = 1;
            let matrix_elems = m * n;
            for batch_idx in 0..b {
                let dst2_idx = batch_idx % bs02;
                let dst3_idx = batch_idx / bs02;
                let src02_idx = dst2_idx;
                let src03_idx = dst3_idx;
                let src12_idx = dst2_idx;
                let src13_idx = dst3_idx;
                let rhs_elem_off = rhs_t_layout.start_offset()
                    + src03_idx * rhs_stride_batch_outer
                    + src02_idx * rhs_stride_batch_inner;
                let lhs_elem_off = lhs_layout.start_offset()
                    + src13_idx * lhs_stride_batch_outer
                    + src12_idx * lhs_stride_batch_inner;
                let dst_elem_off = batch_idx * matrix_elems;
                let (rhs_binding, rhs_residual) = storage_view_binding_with_offset(
                    &self.device,
                    0,
                    &rhs_t.buffer,
                    rhs_t.dtype,
                    rhs_elem_off,
                    n * k,
                )?;
                let (lhs_binding, lhs_residual) = storage_view_binding_with_offset(
                    &self.device,
                    1,
                    &lhs.buffer,
                    lhs.dtype,
                    lhs_elem_off,
                    m * k,
                )?;
                let (dst_binding, dst_residual) = storage_view_binding_with_offset(
                    &self.device,
                    2,
                    &dst.buffer,
                    dst.dtype,
                    dst_elem_off,
                    m * n,
                )?;
                let mut dispatch_params = chunk_params;
                dispatch_params.offset_src0 = rhs_residual;
                dispatch_params.offset_src1 = lhs_residual;
                dispatch_params.offset_dst = dst_residual;
                let batch_bindings = [
                    rhs_binding,
                    lhs_binding,
                    dst_binding,
                    uniform_binding_dyn(3, &param_buffer, slot)?,
                ];
                let off = self.device.reserve_uniform_slot()?;
                self.device.run_compute_xyz(
                    shader,
                    &entries,
                    &batch_bindings,
                    (wg_x, wg_y, 1),
                    &[off],
                    Some(any_as_bytes(&dispatch_params)),
                    matmul_label,
                )?;
            }
        } else {
            let rhs_bind = storage_layout_binding(rhs_t, &rhs_t_layout, 0)?;
            let (lhs_bind, lhs_bind_residual) = storage_view_binding_with_offset(
                &self.device,
                1,
                &lhs.buffer,
                lhs.dtype,
                lhs_layout.start_offset(),
                lhs_layout.shape().elem_count(),
            )?;
            debug_assert_eq!(lhs_bind_residual, lhs_offset_residual);
            let dst_bind = storage_layout_binding(&dst, &dst_layout, 2)?;
            let bindings = [
                rhs_bind,
                lhs_bind,
                dst_bind,
                uniform_binding_dyn(3, &param_buffer, slot)?,
            ];
            let total_wg = if use_warptile {
                // coop 64×64 / warptile 64×64 — pick by label.
                let (bm, bn, _) = if matmul_label.contains("coop64") {
                    candle_wgpu_kernels::matmul_coop_64_tile_shape()
                } else {
                    candle_wgpu_kernels::matmul_warptile_tile_shape()
                };
                // BM along candle N (params.m), BN along candle M (params.n).
                n.div_ceil(bm as usize)
                    .checked_mul(m.div_ceil(bn as usize))
                    .and_then(|v| v.checked_mul(b))
                    .ok_or_else(|| {
                        Error::Msg("wgpu backend op matmul warptile workgroup overflow".into()).bt()
                    })?
                    .try_into()?
            } else if use_reg_tile {
                // params.m/n are swapped relative to candle (m,n): see MulMatParams above.
                let (tile_m, tile_n, wg_size_m, wg_size_n, _) =
                    candle_wgpu_kernels::matmul_fast_tile_shape();
                let tile_m_s = (tile_m * wg_size_m) as usize;
                let tile_n_s = (tile_n * wg_size_n) as usize;
                // params.m == n (cols), params.n == m (rows)
                m.div_ceil(tile_n_s)
                    .checked_mul(n.div_ceil(tile_m_s))
                    .and_then(|v| v.checked_mul(b))
                    .ok_or_else(|| {
                        Error::Msg("wgpu backend op matmul workgroup overflow".into()).bt()
                    })?
                    .try_into()?
            } else {
                (b * m * n).try_into().map(|v: u32| v.div_ceil(WG_SIZE))?
            };
            let max_per_dim = wgpu_dispatch_wg_cap(&self.device);
            let (wg_x, wg_y) = compute_2d_workgroups(total_wg, max_per_dim);
            let off = self.device.reserve_uniform_slot()?;
            self.device.run_compute_xyz(
                shader,
                &entries,
                &bindings,
                (wg_x, wg_y, 1),
                &[off],
                Some(param_bytes),
                matmul_label,
            )?;
        }
        drop(lhs_contiguous);
        if native_dst_dtype != self.dtype {
            // Legacy F16-without-SHADER_F16 path produced an f32 dst; round it
            // back to F16. Native SHADER_F16 F16 kernels write F16 directly.
            let out_l = Layout::contiguous(Shape::from(vec![b, m, n]));
            return dst.to_dtype(&out_l, self.dtype);
        }
        Ok(dst)
    }

    fn run_conv1d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || kernel.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu conv1d").bt());
        }
        let src_stride = layout.stride();
        let kernel_stride = kernel_l.stride();
        let input_l = Layout::new(
            Shape::from(vec![params.b_size, params.c_in, 1, params.l_in]),
            vec![
                src_stride[0],
                src_stride[1],
                src_stride[2] * params.l_in,
                src_stride[2],
            ],
            layout.start_offset(),
        );
        let kernel_2d_l = Layout::new(
            Shape::from(vec![params.c_out, params.c_in, 1, params.k_size]),
            vec![
                kernel_stride[0],
                kernel_stride[1],
                kernel_stride[2] * params.k_size,
                kernel_stride[2],
            ],
            kernel_l.start_offset(),
        );
        let (input_dims, input_strides) = dims4(&input_l)?;
        let (kernel_dims, kernel_strides) = dims4(&kernel_2d_l)?;
        let out_shape = Shape::from(params.out_dims());
        let out_shader_shape = Shape::from(vec![params.b_size, params.c_out, 1, params.l_out()]);
        let out_shader_layout = Layout::contiguous(out_shader_shape);
        let (out_dims, out_strides) = dims4(&out_shader_layout)?;
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let shader = candle_wgpu_kernels::conv2d_f32_shader(WG_SIZE)
            .ok_or_else(|| Error::Msg("wgpu shader conv2d.wgsl not embedded".into()).bt())?;
        let params = Conv2dParams {
            offset_w: kernel_l.start_offset().try_into()?,
            offset_i: layout.start_offset().try_into()?,
            offset_o: 0,
            sw0: kernel_strides[0],
            sw1: kernel_strides[1],
            sw2: kernel_strides[2],
            sw3: kernel_strides[3],
            si0: input_strides[0],
            si1: input_strides[1],
            si2: input_strides[2],
            si3: input_strides[3],
            so0: out_strides[0],
            so1: out_strides[1],
            so2: out_strides[2],
            so3: out_strides[3],
            kw: kernel_dims[0],
            kh: kernel_dims[1],
            ic: kernel_dims[2],
            iw: input_dims[0],
            ih: input_dims[1],
            ow: out_dims[0],
            oh: out_dims[1],
            oc_out: out_dims[2],
            n_out: out_dims[3],
            s0: params.stride.try_into()?,
            s1: 1,
            p0: params.padding.try_into()?,
            p1: 0,
            d0: params.dilation.try_into()?,
            d1: 1,
        };
        const _: () = assert!(size_of::<Conv2dParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        // `dst` is freshly allocated via alloc_uninit, so its logical byte range is
        // [0, count * elem_size). The backing wgpu buffer may come from the best-fit
        // size-class pool and be far larger (e.g. a reused multi-GB block), so binding
        // the whole buffer would exceed max_storage_buffer_binding_size. Bind only the
        // logical tensor range (same convention as the get-rows fix in b75ee967).
        let bindings = [
            buffer_binding(0, &kernel.buffer),
            buffer_binding(1, &self.buffer),
            storage_layout_binding(&dst, &out_shader_layout, 2)?,
            buffer_binding(3, &param_buffer),
        ];
        let out_count: u32 = out_shape.elem_count().try_into()?;
        let workgroups = out_count.div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-conv1d",
        )?;
        Ok(dst)
    }

    /// Native conv2d direct shader (CUDA parity). F32 and F16 read native
    /// scalars and accumulate in f32; BF16 reads packed two-per-u32 words,
    /// accumulates in f32 and writes back via atomic half-word CAS. The caller
    /// (conv2d) routes dtypes the local shader cannot express (F16 without
    /// SHADER_F16) through the f32 hub instead.
    fn run_conv2d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        let shader = match self.dtype {
            DType::F32 => candle_wgpu_kernels::conv2d_f32_shader(WG_SIZE),
            DType::F16 if wgpu_shader_f16_enabled(&self.device) => {
                candle_wgpu_kernels::conv2d_f16_shader(WG_SIZE)
            }
            DType::BF16 => candle_wgpu_kernels::conv2d_bf16_shader(WG_SIZE),
            _ => None,
        };
        let shader =
            shader.ok_or_else(|| Error::UnsupportedDTypeForOp(self.dtype, "wgpu conv2d").bt())?;
        let (input_dims, input_strides) = dims4(layout)?;
        let (kernel_dims, kernel_strides) = dims4(kernel_l)?;
        let out_shape = Shape::from(params.out_dims());
        let out_layout = Layout::contiguous(out_shape.clone());
        let (out_dims, out_strides) = dims4(&out_layout)?;
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let params = Conv2dParams {
            offset_w: kernel_l.start_offset().try_into()?,
            offset_i: layout.start_offset().try_into()?,
            offset_o: 0,
            sw0: kernel_strides[0],
            sw1: kernel_strides[1],
            sw2: kernel_strides[2],
            sw3: kernel_strides[3],
            si0: input_strides[0],
            si1: input_strides[1],
            si2: input_strides[2],
            si3: input_strides[3],
            so0: out_strides[0],
            so1: out_strides[1],
            so2: out_strides[2],
            so3: out_strides[3],
            kw: kernel_dims[0],
            kh: kernel_dims[1],
            ic: kernel_dims[2],
            iw: input_dims[0],
            ih: input_dims[1],
            ow: out_dims[0],
            oh: out_dims[1],
            oc_out: out_dims[2],
            n_out: out_dims[3],
            s0: params.stride.try_into()?,
            s1: params.stride.try_into()?,
            p0: params.padding.try_into()?,
            p1: params.padding.try_into()?,
            d0: params.dilation.try_into()?,
            d1: params.dilation.try_into()?,
        };
        const _: () = assert!(size_of::<Conv2dParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        // `dst` is freshly allocated via alloc_uninit; its logical byte range is
        // [0, count * elem_size). The backing wgpu buffer may come from the best-fit
        // size-class pool and be far larger, so bind only the logical tensor range
        // (same convention as the conv1d/get-rows fixes).
        let bindings = [
            buffer_binding(0, &kernel.buffer),
            buffer_binding(1, &self.buffer),
            storage_layout_binding(&dst, &out_layout, 2)?,
            buffer_binding(3, &param_buffer),
        ];
        let out_count: u32 = out_shape.elem_count().try_into()?;
        let workgroups = out_count.div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-conv2d",
        )?;
        Ok(dst)
    }

    /// Native conv_transpose1d (CUDA parity: f16/bf16 in, f32 accumulate via
    /// native sub-ops, native dtype out). The im2col-free scatter chain —
    /// matmul, mask-mul, index_add, zeros — keeps the source dtype end to end
    /// instead of materializing to f32 at the boundary and converting back.
    /// F64/U8 still route through an internal f32 materialization (see below).
    fn run_conv_transpose1d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let src_dtype = self.dtype;
        if src_dtype != kernel.dtype {
            return Err(Error::UnsupportedDTypeForOp(src_dtype, "wgpu conv_transpose1d").bt());
        }
        if !matches!(
            src_dtype,
            DType::F32 | DType::F16 | DType::BF16 | DType::F64 | DType::U8
        ) {
            return Err(Error::UnsupportedDTypeForOp(src_dtype, "wgpu conv_transpose1d").bt());
        }
        let src_len = params
            .l_in
            .checked_mul(params.k_size)
            .ok_or_else(|| Error::Msg("wgpu conv_transpose1d src_len overflow".into()).bt())?;
        let l_out = params.l_out();
        if l_out > u32::MAX as usize {
            return Err(Error::Msg("wgpu conv_transpose1d output too large".into()).bt());
        }
        // The scatter chain supports F16/BF16/F32 natively, but F64/U8 matmul
        // & index_add are f32-mediated: keep those two on the f32 hub.
        let native_dtype = matches!(src_dtype, DType::F32 | DType::F16 | DType::BF16);
        let (input_native, input_l) = if native_dtype {
            self.materialize_contiguous(layout)?
        } else {
            (
                self.materialize_to_f32(layout)?,
                Layout::contiguous(layout.shape()),
            )
        };
        let (kernel_native, _kernel_native_l) = if native_dtype {
            kernel.materialize_contiguous(kernel_l)?
        } else {
            (
                kernel.materialize_to_f32(kernel_l)?,
                Layout::contiguous(kernel_l.shape()),
            )
        };
        let work_dtype = if native_dtype { src_dtype } else { DType::F32 };
        let kernel_mm_l = Layout::contiguous((params.c_in, params.c_out * params.k_size));

        let input_t_view_l = input_l.transpose(1, 2)?;
        let mut input_t_owned = None;
        let (input_t, input_mm_l) =
            if input_t_view_l.is_contiguous() && input_t_view_l.start_offset() == 0 {
                (
                    &input_native,
                    Layout::contiguous((params.b_size * params.l_in, params.c_in)),
                )
            } else {
                let mut tmp = unsafe {
                    self.device
                        .alloc_uninit(input_t_view_l.shape(), work_dtype)?
                };
                input_native.copy_strided_src(&mut tmp, 0, &input_t_view_l)?;
                input_t_owned = Some(tmp);
                (
                    input_t_owned.as_ref().unwrap(),
                    Layout::contiguous((params.b_size * params.l_in, params.c_in)),
                )
            };

        let cols = input_t.matmul(
            &kernel_native,
            (
                1,
                params.b_size * params.l_in,
                params.c_out * params.k_size,
                params.c_in,
            ),
            &input_mm_l,
            &kernel_mm_l,
        )?;
        let cols_l = Layout::contiguous((params.b_size, params.l_in, params.c_out, params.k_size));
        let src_perm_l = cols_l.permute(&[0, 2, 1, 3])?;
        let mut src_owned = None;
        let (src, src_l) = if src_perm_l.is_contiguous() && src_perm_l.start_offset() == 0 {
            (
                &cols,
                Layout::contiguous((params.b_size * params.c_out, src_len)),
            )
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(src_perm_l.shape(), work_dtype)? };
            cols.copy_strided_src(&mut tmp, 0, &src_perm_l)?;
            src_owned = Some(tmp);
            (
                src_owned.as_ref().unwrap(),
                Layout::contiguous((params.b_size * params.c_out, src_len)),
            )
        };

        let mut ids = Vec::with_capacity(src_len);
        let mut mask = Vec::with_capacity(src_len);
        for t_in in 0..params.l_in {
            let base = t_in * params.stride;
            for k in 0..params.k_size {
                let pos = base + k * params.dilation;
                if pos >= params.padding {
                    let out_idx = pos - params.padding;
                    if out_idx < l_out {
                        ids.push(out_idx as u32);
                        mask.push(1f32);
                        continue;
                    }
                }
                ids.push(0);
                mask.push(0f32);
            }
        }

        let ids_storage = self.device.storage_from_slice(&ids)?;
        let ids_l = Layout::contiguous(src_len);
        let mask_f32 = self.device.storage_from_slice(&mask)?;
        let mask_l = Layout::contiguous((1, src_len))
            .broadcast_as((params.b_size * params.c_out, src_len))?;
        // Keep the mask in the working dtype so binary Mul stays native.
        let mask_storage = mask_f32.to_dtype(&mask_l, work_dtype)?;
        let src_masked = src.binary_impl::<Mul>(&mask_storage, &src_l, &mask_l)?;

        let out_shape = Shape::from(vec![params.b_size * params.c_out, l_out]);
        let out_l = Layout::contiguous(out_shape.clone());
        let zeros = self.device.zeros_impl(&out_shape, work_dtype)?;
        let out = zeros.index_add(&out_l, &ids_storage, &ids_l, &src_masked, &src_l, 1)?;

        let final_shape = Shape::from(params.out_dims());
        let final_l = Layout::contiguous(final_shape.clone());
        let mut result = unsafe { self.device.alloc_uninit(&final_shape, work_dtype)? };
        out.copy_strided_src(&mut result, 0, &final_l)?;
        drop(input_t_owned);
        drop(src_owned);
        if native_dtype {
            Ok(result)
        } else {
            result.to_dtype(&final_l, src_dtype)
        }
    }

    /// Direct gather conv_transpose2d: one thread per output element reads
    /// the input taps straight out of the (strided) source and kernel and
    /// accumulates in f32 — no host-built ids/mask, no scatter chain. Runs as
    /// a single dispatch for F32/F16/BF16; returns None to fall back to the
    /// im2col-scatter path when a dimension or stride overflows u32.
    fn run_conv_transpose2d_gather(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Option<Self>> {
        if self.dtype != kernel.dtype
            || !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16)
            || (self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device))
            || params.stride == 0
        {
            return Ok(None);
        }
        let (_, src_strides) = dims4(layout)?;
        let (_, k_strides) = dims4(kernel_l)?;
        let out_h = params.out_h();
        let out_w = params.out_w();
        let ne = params
            .b_size
            .checked_mul(params.c_out)
            .and_then(|v| v.checked_mul(out_h))
            .and_then(|v| v.checked_mul(out_w));
        let fits = |v: usize| v <= u32::MAX as usize;
        // dims4 strides are already u32; only dims/strides beyond u32 (offsets
        // are usize) need the fallback path.
        if ne.map(|v| v > u32::MAX as usize).unwrap_or(true)
            || !fits(out_h)
            || !fits(out_w)
            || !fits(params.i_h)
            || !fits(params.i_w)
            || !fits(params.k_h)
            || !fits(params.k_w)
            || !fits(params.stride)
            || !fits(params.dilation)
            || !fits(params.padding)
        {
            return Ok(None);
        }
        let src_strides: [u32; 4] = src_strides;
        let k_strides: [u32; 4] = k_strides;
        let wg_params = ConvTransposeParams {
            ne: ne.unwrap() as u32,
            offset_src: layout.start_offset().try_into()?,
            offset_w: kernel_l.start_offset().try_into()?,
            offset_dst: 0,
            st_in_b: src_strides[3],
            st_in_c: src_strides[2],
            st_in_h: src_strides[1],
            st_in_w: src_strides[0],
            st_k_ci: k_strides[3],
            st_k_co: k_strides[2],
            st_k_h: k_strides[1],
            st_k_w: k_strides[0],
            out_h: out_h as u32,
            out_w: out_w as u32,
            c_out: params.c_out as u32,
            c_in: params.c_in as u32,
            i_h: params.i_h as u32,
            i_w: params.i_w as u32,
            k_h: params.k_h as u32,
            k_w: params.k_w as u32,
            stride: params.stride as u32,
            dilation: params.dilation as u32,
            padding: params.padding as u32,
            _pad0: 0,
        };
        const _: () = assert!(size_of::<ConvTransposeParams>() <= 256);
        let shader = match self.dtype {
            DType::F32 => candle_wgpu_kernels::conv_transpose2d_f32_shader(WG_SIZE),
            DType::F16 => candle_wgpu_kernels::conv_transpose2d_f16_shader(WG_SIZE),
            DType::BF16 => candle_wgpu_kernels::conv_transpose2d_bf16_shader(WG_SIZE),
            _ => unreachable!(),
        }
        .ok_or_else(|| Error::Msg("wgpu shader conv_transpose2d.wgsl not embedded".into()).bt())?;
        let final_shape = Shape::from(params.out_dims());
        let dst = unsafe { self.device.alloc_uninit(&final_shape, self.dtype)? };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&wg_params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &kernel.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let workgroups = (ne.unwrap() as u32).div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-conv-transpose2d",
        )?;
        Ok(Some(dst))
    }

    /// Native conv_transpose2d (CUDA parity: f16/bf16 in, f32 accumulate via
    /// native sub-ops, native dtype out). The im2col-free scatter chain —
    /// matmul, mask-mul, index_add, zeros — keeps the source dtype end to end
    /// instead of materializing to f32 at the boundary and converting back.
    /// F64/U8 still route through an internal f32 materialization (see below).
    fn run_conv_transpose2d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        let src_dtype = self.dtype;
        if src_dtype != kernel.dtype {
            return Err(Error::UnsupportedDTypeForOp(src_dtype, "wgpu conv_transpose2d").bt());
        }
        if params.stride == 0 {
            return Err(Error::Msg("wgpu conv_transpose2d stride must be > 0".into()).bt());
        }
        // The gather kernel handles F32/F16/BF16 directly whenever every
        // dimension fits u32. For F64/U8 run the same GPU kernel through an F32
        // hub (no host ids/mask tables: the old fallback built O(input*kernel)
        // vectors on the host and could OOM on large VAE decoders). Dimensions
        // beyond u32 are rejected with a checked error.
        if matches!(src_dtype, DType::F64 | DType::U8) {
            let input_f32 = self.materialize_to_f32(layout)?;
            let kernel_f32 = kernel.materialize_to_f32(kernel_l)?;
            let input_l = Layout::contiguous(layout.shape().clone());
            let kernel_l = Layout::contiguous(kernel_l.shape().clone());
            if let Some(out_f32) =
                input_f32.run_conv_transpose2d_gather(&input_l, &kernel_f32, &kernel_l, params)?
            {
                let out_shape = Shape::from(params.out_dims());
                let out_l = Layout::contiguous(out_shape);
                return out_f32.to_dtype(&out_l, src_dtype);
            }
        }
        let dims_fit_u32 = [
            params.b_size,
            params.c_in,
            params.c_out,
            params.i_h,
            params.i_w,
            params.k_h,
            params.k_w,
            params.stride,
            params.dilation,
            params.padding,
            params.out_h(),
            params.out_w(),
        ]
        .iter()
        .all(|&d| d <= u32::MAX as usize);
        if !dims_fit_u32 {
            return Err(Error::Msg(format!(
                "wgpu conv_transpose2d dimensions exceed u32 (in={}x{}x{}x{}, k={}x{}x{}x{}, out={}x{}x{}x{})",
                params.b_size,
                params.c_in,
                params.i_h,
                params.i_w,
                params.c_out,
                params.c_in,
                params.k_h,
                params.k_w,
                params.b_size,
                params.c_out,
                params.out_h(),
                params.out_w()
            ))
            .bt());
        }
        Err(Error::Msg(format!(
            "wgpu conv_transpose2d unsupported dtype {src_dtype:?} or parameters"
        ))
        .bt())
    }

    fn run_pool2d_native(
        &self,
        layout: &Layout,
        out_shape: &Shape,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        max_pool: bool,
        op_name: &'static str,
    ) -> Result<Self> {
        match self.dtype {
            DType::F32 | DType::F16 | DType::BF16 => {}
            other => return Err(Error::UnsupportedDTypeForOp(other, op_name).bt()),
        }
        if self.dtype == DType::F16
            && !self
                .device
                .inner
                .features
                .contains(wgpu::Features::SHADER_F16)
        {
            return Err(Error::Msg(format!("{op_name} f16 requires shader-f16")).bt());
        }
        let (_, src_strides) = dims4(layout)?;
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_h = (h - kernel_size.0) / stride.0 + 1;
        let out_w = (w - kernel_size.1) / stride.1 + 1;
        let shader = match (self.dtype, max_pool) {
            (DType::F32, true) => candle_wgpu_kernels::pool_max_f32_shader(WG_SIZE),
            (DType::F32, false) => candle_wgpu_kernels::pool_avg_f32_shader(WG_SIZE),
            (DType::F16, true) => candle_wgpu_kernels::pool_max_f16_shader(WG_SIZE),
            (DType::F16, false) => candle_wgpu_kernels::pool_avg_f16_shader(WG_SIZE),
            (DType::BF16, true) => candle_wgpu_kernels::pool_max_bf16_shader(WG_SIZE),
            (DType::BF16, false) => candle_wgpu_kernels::pool_avg_bf16_shader(WG_SIZE),
            _ => unreachable!(),
        }
        .ok_or_else(|| Error::Msg("wgpu shader pool.wgsl not embedded".into()).bt())?;

        let dst = unsafe { self.device.alloc_uninit(out_shape, self.dtype)? };
        let params = PoolParams {
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            // src_strides from dims4 are reversed: [0]=w, [1]=h, [2]=c, [3]=b.
            stride0: src_strides[3],
            stride1: src_strides[2],
            stride2: src_strides[1],
            stride3: src_strides[0],
            ne: out_shape.elem_count().try_into()?,
            bc: (b * c).try_into()?,
            c: c.try_into()?,
            out_h: out_h.try_into()?,
            out_w: out_w.try_into()?,
            kh: kernel_size.0.try_into()?,
            kw: kernel_size.1.try_into()?,
            sh: stride.0.try_into()?,
            sw: stride.1.try_into()?,
            _pad0: 0,
        };
        const _: () = assert!(size_of::<PoolParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let out_count: u32 = out_shape.elem_count().try_into()?;
        let workgroups = out_count.div_ceil(WG_SIZE);
        let label = match (max_pool, self.dtype) {
            (true, DType::F32) => "candle-wgpu-maxpool2d-f32",
            (true, DType::F16) => "candle-wgpu-maxpool2d-f16",
            (true, DType::BF16) => "candle-wgpu-maxpool2d-bf16",
            (false, DType::F32) => "candle-wgpu-avgpool2d-f32",
            (false, DType::F16) => "candle-wgpu-avgpool2d-f16",
            (false, DType::BF16) => "candle-wgpu-avgpool2d-bf16",
            _ => unreachable!(),
        };
        self.device
            .run_compute(&shader, &entries, &bindings, workgroups, label)?;
        Ok(dst)
    }

    fn run_upsample_nearest1d_f32(&self, layout: &Layout, out_l: usize) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu upsample_nearest1d").bt());
        }
        let (b, c, l) = layout.shape().dims3()?;
        let rows = b * c;
        let mut src_contiguous = None;
        let (src, src_l) = if layout.is_contiguous() && layout.start_offset() == 0 {
            (self, Layout::contiguous((rows, l)))
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            (
                src_contiguous.as_ref().unwrap(),
                Layout::contiguous((rows, l)),
            )
        };
        let weights = nearest_interp_weights(l, out_l);
        let weight_storage = self.device.storage_from_slice(&weights)?;
        let weight_l = Layout::contiguous((l, out_l));
        let out = src.matmul(&weight_storage, (1, rows, out_l, l), &src_l, &weight_l)?;
        drop(src_contiguous);
        Ok(out)
    }

    fn run_upsample2d_f32(
        &self,
        layout: &Layout,
        out_h: usize,
        out_w: usize,
        h_weights: Vec<f32>,
        w_weights: Vec<f32>,
    ) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu upsample2d").bt());
        }
        let (b, c, h, w) = layout.shape().dims4()?;
        let bc = b * c;
        let mut src_contiguous = None;
        let (src, src_l) = if layout.is_contiguous() && layout.start_offset() == 0 {
            (self, Layout::contiguous((bc * h, w)))
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            (
                src_contiguous.as_ref().unwrap(),
                Layout::contiguous((bc * h, w)),
            )
        };

        let w_storage = self.device.storage_from_slice(&w_weights)?;
        let w_l = Layout::contiguous((w, out_w));
        let width = src.matmul(&w_storage, (1, bc * h, out_w, w), &src_l, &w_l)?;

        let width_l = Layout::new(
            Shape::from(vec![bc, out_w, h]),
            vec![h * out_w, 1, out_w],
            0,
        );
        let h_storage = self.device.storage_from_slice(&h_weights)?;
        let h_l = Layout::new(Shape::from(vec![bc, h, out_h]), vec![0, out_h, 1], 0);
        let height = width.matmul(&h_storage, (bc, out_w, out_h, h), &width_l, &h_l)?;

        let height_l = Layout::contiguous((bc, out_w, out_h)).transpose(1, 2)?;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let mut out = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        height.copy_strided_src(&mut out, 0, &height_l)?;
        drop(src_contiguous);
        Ok(out)
    }

    /// Native-dtype gather upsample (nearest1d / nearest2d / bilinear2d).
    ///
    /// The source buffer is read in its stored dtype — F32 and F16 natively,
    /// BF16 as packed u32 half-words — with no F32-hub round trip. Bilinear
    /// interpolation accumulates in f32 and is rounded to the source dtype
    /// exactly once on store. Axis coordinate tables (`tab_a`/`tab_b`) are
    /// precomputed on the host in f64 so index/weight selection is bit-exact
    /// with the CPU reference. Callers route F16 here only when the device
    /// advertises u32-module `SHADER_F16` (see `wgpu_f16_emulates_f32`).
    #[allow(clippy::too_many_arguments)]
    fn run_upsample_gather_native(
        &self,
        layout: &Layout,
        mode: UpsampleMode,
        bc_rows: usize,
        src_h: usize,
        src_w: usize,
        out_h: usize,
        out_w: usize,
        out_shape: &Shape,
        tab_a: &[f32],
        tab_b: &[f32],
    ) -> Result<Self> {
        let dtype = self.dtype;
        let src_type = match dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "u32", // two bf16 half-words per u32 word
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "wgpu upsample gather").bt());
            }
        };
        let shader = match mode {
            UpsampleMode::Nearest1D => {
                candle_wgpu_kernels::upsample_nearest1d_shader(WG_SIZE, src_type)
            }
            UpsampleMode::Nearest2D => {
                candle_wgpu_kernels::upsample_nearest2d_shader(WG_SIZE, src_type)
            }
            UpsampleMode::Bilinear2D => {
                candle_wgpu_kernels::upsample_bilinear2d_shader(WG_SIZE, src_type)
            }
        }
        .ok_or_else(|| Error::Msg("wgpu shader upsample.wgsl not embedded".into()).bt())?;

        let ne = out_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(out_shape, dtype)? };

        // Materialize strided/offset inputs to a contiguous buffer so the shader
        // can index [bc, src_h, src_w] row-major (same policy as the F32 path).
        // `src_buf` keeps an Arc<Buffer> clone alive for the whole dispatch, so
        // the (optional) materialization temp can be dropped safely — Drop only
        // recycles when refcount would reach zero.
        let src_buf = if layout.is_contiguous() && layout.start_offset() == 0 {
            self.buffer.clone()
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            tmp.buffer.clone()
        };

        if ne == 0 {
            return Ok(dst);
        }

        let ne_u32: u32 = ne.try_into()?;
        let params = UpsampleParams {
            ne: ne_u32,
            bc: bc_rows.try_into()?,
            src_h: src_h.try_into()?,
            src_w: src_w.try_into()?,
            out_h: out_h.try_into()?,
            out_w: out_w.try_into()?,
            offset_src: 0,
            offset_dst: 0,
        };
        const _: () = assert!(size_of::<UpsampleParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let tab_a_storage = self.device.storage_from_slice(tab_a)?;
        let tab_b_storage = self.device.storage_from_slice(tab_b)?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
        ];
        let bindings = [
            buffer_binding(0, &src_buf),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &tab_a_storage.buffer),
            buffer_binding(3, &tab_b_storage.buffer),
            buffer_binding(4, &param_buffer),
        ];
        let workgroups = ne_u32.div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-upsample",
        )?;
        Ok(dst)
    }

    fn run_upsample_nearest1d_native(&self, layout: &Layout, out_l: usize) -> Result<Self> {
        let (b, c, l) = layout.shape().dims3()?;
        let rows = b * c;
        let out_shape = Shape::from(vec![b, c, out_l]);
        let tab_a = nearest_src_indices(l, out_l);
        self.run_upsample_gather_native(
            layout,
            UpsampleMode::Nearest1D,
            rows,
            1,
            l,
            1,
            out_l,
            &out_shape,
            &tab_a,
            &[0.0],
        )
    }

    fn run_upsample_nearest2d_native(
        &self,
        layout: &Layout,
        out_h: usize,
        out_w: usize,
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let bc = b * c;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let tab_a = nearest_src_indices(h, out_h);
        let tab_b = nearest_src_indices(w, out_w);
        self.run_upsample_gather_native(
            layout,
            UpsampleMode::Nearest2D,
            bc,
            h,
            w,
            out_h,
            out_w,
            &out_shape,
            &tab_a,
            &tab_b,
        )
    }

    fn run_upsample_bilinear2d_native(
        &self,
        layout: &Layout,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let bc = b * c;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let tab_a = bilinear_axis_table(h, out_h, align_corners, scale_h);
        let tab_b = bilinear_axis_table(w, out_w, align_corners, scale_w);
        self.run_upsample_gather_native(
            layout,
            UpsampleMode::Bilinear2D,
            bc,
            h,
            w,
            out_h,
            out_w,
            &out_shape,
            &tab_a,
            &tab_b,
        )
    }

    fn run_pool2d_im2col_f32(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        max_pool: bool,
    ) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu pool2d").bt());
        }
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_h = (h - kernel_size.0) / stride.0 + 1;
        let out_w = (w - kernel_size.1) / stride.1 + 1;
        let bc = b * c;
        let k = kernel_size.0 * kernel_size.1;

        let mut src_contiguous = None;
        let (input, input_l) = if layout.is_contiguous() && layout.start_offset() == 0 {
            (self, Layout::contiguous((bc, 1, h, w)))
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            (
                src_contiguous.as_ref().unwrap(),
                Layout::contiguous((bc, 1, h, w)),
            )
        };

        let col_shape = Shape::from(vec![bc, out_h, out_w, k]);
        let col_l = Layout::contiguous(col_shape.clone());
        let col = unsafe { self.device.alloc_uninit(&col_shape, self.dtype)? };
        let (input_dims, input_strides) = dims4(&input_l)?;
        let (col_dims, col_strides) = dims4(&col_l)?;
        let shader = candle_wgpu_kernels::im2col_f32_shader(WG_SIZE)
            .ok_or_else(|| Error::Msg("wgpu shader im2col.wgsl not embedded".into()).bt())?;
        let params = Im2ColParams {
            offset_i: 0,
            offset_o: 0,
            si0: input_strides[0],
            si1: input_strides[1],
            si2: input_strides[2],
            si3: input_strides[3],
            so0: col_strides[0],
            so1: col_strides[1],
            so2: col_strides[2],
            so3: col_strides[3],
            kw: kernel_size.1.try_into()?,
            kh: kernel_size.0.try_into()?,
            ic: 1,
            iw: input_dims[0],
            ih: input_dims[1],
            n: input_dims[3],
            ow: col_dims[2],
            oh: col_dims[1],
            s0: stride.1.try_into()?,
            s1: stride.0.try_into()?,
            p0: 0,
            p1: 0,
            d0: 1,
            d1: 1,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &input.buffer),
            buffer_binding(1, &col.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let col_count: u32 = col_shape.elem_count().try_into()?;
        let workgroups = col_count.div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-pool2d-im2col",
        )?;
        drop(src_contiguous);

        let out_col_shape = Shape::from(vec![bc, out_h, out_w, 1]);
        let out_col_l = Layout::contiguous(out_col_shape.clone());
        if !max_pool {
            let sum = <Self as BackendStorage>::reduce_op(&col, ReduceOp::Sum, &col_l, &[3])?;
            return <Self as BackendStorage>::affine(&sum, &out_col_l, 1.0 / k as f64, 0.0);
        }

        let col_strides = col_l.stride();
        let mut acc = None;
        for k_idx in 0..k {
            let col_k_l = Layout::new(
                out_col_shape.clone(),
                vec![
                    col_strides[0],
                    col_strides[1],
                    col_strides[2],
                    col_strides[3],
                ],
                k_idx,
            );
            let mut col_k = unsafe { self.device.alloc_uninit(&out_col_shape, self.dtype)? };
            col.copy_strided_src(&mut col_k, 0, &col_k_l)?;
            acc = Some(if let Some(prev) = acc.take() {
                <Self as BackendStorage>::binary_impl::<crate::op::Maximum>(
                    &prev, &col_k, &out_col_l, &out_col_l,
                )?
            } else {
                col_k
            });
        }
        acc.ok_or_else(|| Error::Msg("pool2d empty kernel".into()).bt())
    }

    pub(crate) fn quantized_index_select_f32(
        &self,
        qdtype: GgmlDType,
        src_shape: &Shape,
        ids: &Self,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if ids.dtype != DType::U32 {
            return Err(
                Error::UnsupportedDTypeForOp(ids.dtype, "wgpu quantized index_select ids").bt(),
            );
        }
        let (ids_data, ids_l) = if !ids_l.is_contiguous() || ids_l.start_offset() != 0 {
            let mut tmp = unsafe { ids.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            <Self as BackendStorage>::copy_strided_src(ids, &mut tmp, 0, ids_l)?;
            (tmp, Layout::contiguous(ids_l.shape().clone()))
        } else {
            (ids.clone(), ids_l.clone())
        };
        let ids_len = match ids_l.dims() {
            [ids_len] => *ids_len,
            _ => {
                // Flatten multi-dim ids to 1D
                ids_l.shape().elem_count()
            }
        };
        let dims = src_shape.dims();
        if dim >= dims.len() {
            crate::bail!("index_select dim {dim} out of range for {src_shape:?}")
        }
        let block_size = qdtype.block_size();
        let right_size: usize = dims[dim + 1..].iter().product();
        if !right_size.is_multiple_of(block_size) {
            crate::bail!(
                "wgpu quantized index_select requires block-aligned rows, got right_size={right_size}, block_size={block_size}"
            )
        }
        let left_size: usize = dims[..dim].iter().product();
        let src_dim = dims[dim];
        // Empty source dim with non-empty ids is out of range on CPU. Without
        // this guard Q4_0's get_rows kernel read robust-zero memory and returned
        // bogus values, while Q4_1/Q2_K hit bind-group validation and poisoned
        // the batch (W11a-fix1 residual).
        if src_dim == 0 && ids_len > 0 {
            crate::bail!(
                "wgpu quantized index_select index out of range: source dim {dim} has size 0 but ids has {ids_len} entries"
            )
        }
        let mut dst_dims = dims.to_vec();
        dst_dims[dim] = ids_len;
        let dst_shape = Shape::from(dst_dims);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let shader = candle_wgpu_kernels::quantized_get_rows_f32_shader(
            wgpu_quantized_dtype(qdtype)?,
            WG_SIZE,
        )
        .ok_or_else(|| Error::Msg("wgpu quantized get_rows shader not embedded".into()).bt())?;
        if dst_shape.elem_count() == 0 {
            // Empty output: skip building bindings/dispatching. The src may be
            // a 4-byte dummy buffer that struct-typed shaders reject at bind
            // group validation (min binding size).
            return Ok(dst);
        }
        let params = GetRowsParams {
            offset_src: 0,
            offset_idx: ids_l.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: (right_size / block_size).try_into()?,
            stride_src2: (src_dim * right_size / block_size).try_into()?,
            stride_src3: (src_dim * right_size * left_size / block_size).try_into()?,
            stride_idx0: ids_l.stride()[0].try_into()?,
            stride_idx1: 0,
            stride_idx2: 0,
            stride_dst1: right_size.try_into()?,
            stride_dst2: (ids_len * right_size).try_into()?,
            stride_dst3: (left_size * ids_len * right_size).try_into()?,
            ne0: right_size.try_into()?,
            n_rows: ids_len.try_into()?,
            ne2: left_size.try_into()?,
            ne3: 1,
            idx1: 1,
            idx2: 1,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        // The get-rows destination can be very large (e.g. an embedding/selection
        // over the whole vocab, [left, ids_len, right] f32), and wgpu caps a single
        // storage binding at `max_storage_buffer_binding_size`. The src (weight) and
        // ids usually fit; the dst often does not. Split the dispatch along the id
        // positions so each piece binds a contiguous dst range under the cap.
        // (P1 fix for the recurrent-gemma-2b q4k >2GB dst binding panic.)
        let max_binding = self.device.inner.limits.max_storage_buffer_binding_size as usize;
        let dst_bytes = byte_len(
            DType::F32,
            left_size * ids_len * right_size,
            "wgpu quantized index_select dst",
        )?;
        let dispatch = |entries: &[wgpu::BindGroupLayoutEntry],
                        shader: &str,
                        param_buffer: &wgpu::Buffer,
                        dst_byte_off: u64,
                        dst_byte_len: u64,
                        rows: u32| {
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &ids_data.buffer),
                buffer_binding_range(2, &dst.buffer, dst_byte_off, dst_byte_len)?,
                buffer_binding(3, param_buffer),
            ];
            self.device.run_compute(
                shader,
                entries,
                &bindings,
                rows.div_ceil(WG_SIZE),
                "candle-wgpu-quant-get-rows",
            )
        };
        if dst_bytes <= max_binding {
            let rows: u32 = (left_size * ids_len).try_into()?;
            dispatch(&entries, &shader, &param_buffer, 0, dst_bytes as u64, rows)?;
        } else if left_size == 1 {
            // Split along id positions: each chunk binds a contiguous dst range.
            // (Covers the vocab-embedding/selection case; left>1 would need a
            // strided dst range and is left as a clean error below.)
            let elem_per_pos = right_size; // == stride_dst1
            let bytes_per_id = right_size * 4;
            let id_chunk = (max_binding / bytes_per_id).max(1);
            let mut p0 = 0usize;
            while p0 < ids_len {
                let p1 = (p0 + id_chunk).min(ids_len);
                let mut chunk_params = params;
                chunk_params.offset_dst =
                    (params.offset_dst as usize + p0 * elem_per_pos).try_into()?;
                chunk_params.offset_idx =
                    (params.offset_idx as usize + p0 * params.stride_idx0 as usize).try_into()?;
                chunk_params.n_rows = (p1 - p0).try_into()?;
                let chunk_param_buffer = self
                    .device
                    .write_uniform_params(any_as_bytes(&chunk_params))?;
                let chunk_len = p1 - p0;
                let dst_byte_off = (p0 * elem_per_pos * 4) as u64;
                let dst_byte_len = (chunk_len * elem_per_pos * 4) as u64;
                let rows: u32 = chunk_len.try_into()?;
                dispatch(
                    &entries,
                    &shader,
                    &chunk_param_buffer,
                    dst_byte_off,
                    dst_byte_len,
                    rows,
                )?;
                p0 = p1;
            }
        } else {
            return Err(Error::Msg(format!(
                "wgpu quantized index_select dst exceeds max_storage_buffer_binding_size and \
                 left_size ({left_size}) > 1 (tiled dst splitting unsupported)"
            ))
            .bt());
        }
        Ok(dst)
    }

    /// Dequantize GGUF raw-float payloads (`F32`/`F16`/`BF16` stored under the
    /// GGML dtype enum) without leaving the GPU. `F32` is a plain device copy;
    /// `F16`/`BF16` decode the packed 16-bit halves in WGSL via
    /// `unpack2x16float` / exponent-shift, so no `SHADER_F16` feature or CPU
    /// round-trip is required.
    pub(crate) fn quantized_raw_float_dequantize_f32(
        &self,
        qdtype: GgmlDType,
        elem_count: usize,
    ) -> Result<Self> {
        if self.dtype != DType::U8 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu raw-float dequantize").bt());
        }
        let dst_shape = Shape::from(elem_count);
        if qdtype == GgmlDType::F32 {
            let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
            if elem_count == 0 {
                return Ok(dst);
            }
            let size = byte_len(DType::F32, elem_count, "wgpu raw-float dequantize")?;
            let mut encoder =
                self.device
                    .inner
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("candle-wgpu-quant-f32-copy"),
                    });
            encoder.copy_buffer_to_buffer(
                &self.buffer,
                0,
                &dst.buffer,
                0,
                wgpu_copy_size(size) as u64,
            );
            self.device.flush_before_standalone_submit()?;
            self.device.inner.queue.submit([encoder.finish()]);
            return Ok(dst);
        }
        let decode = match qdtype {
            GgmlDType::F16 => "unpack2x16float(word)[half_idx]",
            // bf16 -> f32: the 16-bit payload is the top half of the f32 bits.
            GgmlDType::BF16 => "bitcast<f32>(half_bits << 16u)",
            _ => {
                return Err(Error::Msg(format!(
                    "wgpu raw-float dequantize expects F32/F16/BF16, got {qdtype:?}"
                ))
                .bt())
            }
        };
        let shader = format!(
            r#"
struct Params {{
    ne: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};
@group(0) @binding(0) var<storage, read_write> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size({WG_SIZE})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    // Fold the 2D dispatch back to a linear thread index: `run_compute` splits
    // workgroup counts above `max_compute_workgroups_per_dimension` (65535) into
    // (wg_x, wg_y). Indexing by `global_invocation_id.x` alone re-decodes the
    // first wg_x*WG_SIZE elements for every wg_y row and leaves the rest of dst
    // as uninitialized bytes (silent corruption for GGUF float blobs with more
    // than 65535*256 elements, e.g. a 151676x1024 BF16 embed_tokens weight).
    let linear = (wid.x + wid.y * num_wg.x) * {WG_SIZE}u + lid.x;
    if (linear >= params.ne) {{ return; }}
    let word = src[linear / 2u];
    let half_idx = linear % 2u;
    let half_bits = (word >> (16u * half_idx)) & 0xffffu;
    dst[linear] = {decode};
}}
"#
        );
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        if elem_count == 0 {
            return Ok(dst);
        }
        // Reuse the 4-u32 uniform block layout; the shader only reads the
        // first field (`ne`), which maps onto `offset_src` here.
        let params = ArgMaxParams {
            offset_src: elem_count.try_into()?,
            offset_dst: 0,
            ne0: 0,
            _pad0: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let workgroups: u32 = elem_count.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-quant-raw-float",
        )?;
        Ok(dst)
    }

    /// Dequantize a quantized weight buffer directly into a flat f32 storage
    /// with a no-ids block kernel (one invocation per quantized block). Scales
    /// are decoded with core WGSL `unpack2x16float`, so this needs neither
    /// `SHADER_F16` nor a CPU round-trip.
    pub(crate) fn quantized_dequantize_f32(
        &self,
        qdtype: GgmlDType,
        elem_count: usize,
    ) -> Result<Self> {
        if matches!(qdtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) {
            return self.quantized_raw_float_dequantize_f32(qdtype, elem_count);
        }
        if self.dtype != DType::U8 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantized dequantize").bt());
        }
        let block_size = qdtype.block_size();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "wgpu quantized dequantize expects element count divisible by block size {block_size}, got {elem_count}"
            )
        }
        let num_blocks = elem_count / block_size;
        let dst_shape = Shape::from(elem_count);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        // Resolve the shader before the empty fast path so unsupported dtypes
        // keep their error/fallback behavior.
        let shader = candle_wgpu_kernels::quantized_dequantize_f32_shader(
            wgpu_quantized_dtype(qdtype)?,
            WG_SIZE,
        )
        .ok_or_else(|| Error::Msg("wgpu quantized dequantize shader not embedded".into()).bt())?;
        if num_blocks == 0 {
            // Empty tensors bind a 4-byte dummy src buffer, but struct-typed
            // shaders require a larger min binding size and fail wgpu
            // validation (poisoning the batch). Skip the submit entirely.
            return Ok(dst);
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DequantParams {
            ne: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        const _: () = assert!(size_of::<DequantParams>() <= 256);

        let params = DequantParams {
            ne: num_blocks.try_into()?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let total_wg = params.ne.div_ceil(WG_SIZE);
        let (wg_x, wg_y) = compute_2d_workgroups(total_wg, wgpu_dispatch_wg_cap(&self.device));
        self.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quant-dequantize",
        )?;
        Ok(dst)
    }

    pub fn quantize_f32_to_q8_1(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q8_1").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let dst_len_bytes = num_blocks * 36;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            num_wg_x: u32,
            _pad0: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        // 33.5M-element activations need 131072 workgroups, above the
        // 65535-per-dimension wgpu limit; the shader linearizes the 2D grid.
        let num_wgs = (num_blocks as u32).div_ceil(8);
        let (wg_x, wg_y) = compute_2d_workgroups(num_wgs, wgpu_dispatch_wg_cap(&self.device));

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            num_wg_x: wg_x,
            _pad0: 0,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q8_1_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q8_1 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quantize-q8-1",
        )?;

        Ok(dst)
    }

    /// Reproduce the CPU QMatMul A-side (LHS/activation) quantization contract
    /// for Q8_1 weights: quantize the f32/f16 activation to q8_1 and dequantize
    /// back to f32 in a single pass. The reconstructed f32 (rounded to q8_1
    /// precision) is what the CPU `vec_dot_q8_1_q8_1` would use for the LHS, so
    /// feeding it to the fused q8_1 kernel yields
    /// `sum(qs_lhs[i]*qs_rhs[i]) * d_lhs * d_rhs` — i.e. the same result as the
    /// CPU `QMatMul` contract (which quantizes the activation before the dot).
    /// The round-trip is applied only when `qdtype == Q8_1`; all other quant
    /// dtypes feed the raw activation as before.
    pub(crate) fn quantize_q8_1_lhs_roundtrip(
        &self,
        elem_count: usize,
        offset_src: usize,
    ) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(
                self.dtype,
                "wgpu quantize_q8_1_lhs_roundtrip",
            )
            .bt());
        }
        let src_is_f16 = if self.dtype == DType::F16 { 1u32 } else { 0u32 };
        let num_blocks = elem_count.div_ceil(32);
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(elem_count), DType::F32)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            src_is_f16: u32,
            offset_src: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            src_is_f16,
            offset_src: offset_src.try_into()?,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source =
            candle_wgpu_kernels::quantize_q8_1_roundtrip_shader().ok_or_else(|| {
                Error::Msg("wgpu quantize_q8_1_roundtrip shader not found".into()).bt()
            })?;

        let num_wgs = (num_blocks as u32).div_ceil(64);
        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-quantize-q8-1-roundtrip",
        )?;

        Ok(dst)
    }

    /// k-quant counterpart of [`Self::quantize_q8_1_lhs_roundtrip`]: the CPU
    /// `VecDotType` of Q2_K..Q6_K is `BlockQ8K`, whose grid is a per-**256**
    /// element block keyed on the *signed* extreme with an f32 scale — not the
    /// per-32 f16-scaled Q8_1 grid. Rounding the activation to the wrong grid
    /// leaves a deterministic ~1e-5 nmse per-layer deviation from the CPU
    /// reference that compounds to ~1e-2 in whole-model logits.
    pub(crate) fn quantize_q8_k_lhs_roundtrip(
        &self,
        elem_count: usize,
        offset_src: usize,
    ) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(
                self.dtype,
                "wgpu quantize_q8_k_lhs_roundtrip",
            )
            .bt());
        }
        if !elem_count.is_multiple_of(256) {
            crate::bail!(
                "wgpu quantize_q8_k_lhs_roundtrip expects element count divisible by 256, got {elem_count}"
            )
        }
        let src_is_f16 = if self.dtype == DType::F16 { 1u32 } else { 0u32 };
        let num_blocks = elem_count.div_ceil(256);
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(elem_count), DType::F32)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            src_is_f16: u32,
            num_wg_x: u32,
            offset_src: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        // 33.5M-element activations need 131072 blocks, above the wgpu
        // 65535-per-dimension dispatch limit; grid.y is folded back in-shader.
        let (wg_x, wg_y) =
            compute_2d_workgroups(num_blocks as u32, wgpu_dispatch_wg_cap(&self.device));

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            src_is_f16,
            num_wg_x: wg_x,
            offset_src: offset_src.try_into()?,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source =
            candle_wgpu_kernels::quantize_q8_k_roundtrip_shader().ok_or_else(|| {
                Error::Msg("wgpu quantize_q8_k_roundtrip shader not found".into()).bt()
            })?;

        // One workgroup per 256-element block.
        // One workgroup per 256-element block; oversized grids go onto grid.y.
        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quantize-q8-k-roundtrip",
        )?;

        Ok(dst)
    }

    /// A-side (activation) roundtrip matching the CPU `VecDotType` grid of
    /// `qdtype`: Q8K for the k-quants, Q8_1 otherwise (identical rounding to
    /// the Q8_0 grid used by Q4_0/Q5_0/Q8_0).
    pub(crate) fn quantize_lhs_roundtrip_for(
        &self,
        qdtype: GgmlDType,
        elem_count: usize,
        offset_src: usize,
    ) -> Result<WgpuStorage> {
        match qdtype {
            GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => {
                self.quantize_q8_k_lhs_roundtrip(elem_count, offset_src)
            }
            _ => self.quantize_q8_1_lhs_roundtrip(elem_count, offset_src),
        }
    }

    pub fn quantize_f32_to_q8_0(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q8_0").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let num_wgs = (num_blocks as u32).div_ceil(8);
        // Each workgroup writes a self-contained 8-block span (8*34 = 272
        // bytes); the tail of the final partial workgroup is slack that the
        // consumer never reads (len_bytes truncates to num_blocks * 34).
        let dst_len_bytes = (num_wgs as usize) * 272;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            num_wg_x: u32,
            _pad0: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        // Workgroups above 65535 per dimension are spilled onto grid.y; the
        // shader linearizes it back through num_wg_x for block and dst indices.
        let (wg_x, wg_y) = compute_2d_workgroups(num_wgs, wgpu_dispatch_wg_cap(&self.device));

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            num_wg_x: wg_x,
            _pad0: 0,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q8_0_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q8_0 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quantize-q8-0",
        )?;

        Ok(dst)
    }

    pub fn quantize_f32_to_q4_0(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q4_0").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let num_wgs = (num_blocks as u32).div_ceil(8);
        // Each workgroup writes a self-contained 8-block span (8*18 = 144
        // bytes); the final partial workgroup's slack tail is never read.
        let dst_len_bytes = (num_wgs as usize) * 144;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q4_0_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q4_0 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-quantize-q4-0",
        )?;

        Ok(dst)
    }

    pub fn quantize_f32_to_q4_1(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q4_1").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let num_wgs = (num_blocks as u32).div_ceil(8);
        // Each workgroup writes a self-contained 8-block span (8*20 = 160
        // bytes); the final partial workgroup's slack tail is never read.
        let dst_len_bytes = (num_wgs as usize) * 160;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            // Scale divisor as a runtime uniform: with a compile-time divisor
            // in the shader, wgpu/driver constant-folding defeats div_ieee and
            // flips nibbles at rounding boundaries (probe-verified).
            scale_bits: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            scale_bits: 15.0f32.to_bits(),
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q4_1_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q4_1 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-quantize-q4-1",
        )?;

        Ok(dst)
    }

    pub fn quantize_f32_to_q5_0(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q5_0").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let num_wgs = (num_blocks as u32).div_ceil(8);
        // Each workgroup writes a self-contained 8-block span (8*22 = 176
        // bytes); the final partial workgroup's slack tail is never read.
        let dst_len_bytes = (num_wgs as usize) * 176;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q5_0_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q5_0 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-quantize-q5-0",
        )?;

        Ok(dst)
    }

    pub fn quantize_f32_to_q5_1(&self, elem_count: usize) -> Result<WgpuStorage> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu quantize_q5_1").bt());
        }
        let num_blocks = elem_count.div_ceil(32);
        let num_wgs = (num_blocks as u32).div_ceil(8);
        // Each workgroup writes a self-contained 8-block span (8*24 = 192
        // bytes); the final partial workgroup's slack tail is never read.
        let dst_len_bytes = (num_wgs as usize) * 192;
        let dst = unsafe {
            self.device
                .alloc_uninit(&Shape::from(dst_len_bytes), DType::U8)?
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantizeParams {
            ne: u32,
            num_blocks: u32,
            // Scale divisor as a runtime uniform (see quantize_f32_to_q4_1).
            scale_bits: u32,
        }
        const _: () = assert!(size_of::<QuantizeParams>() <= 256);

        let params = QuantizeParams {
            ne: elem_count as u32,
            num_blocks: num_blocks as u32,
            scale_bits: 31.0f32.to_bits(),
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::quantize_q5_1_shader()
            .ok_or_else(|| Error::Msg("wgpu quantize_q5_1 shader not found".into()).bt())?;

        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-quantize-q5-1",
        )?;

        Ok(dst)
    }

    pub fn dequantize_nvfp4(&self, elem_count: usize) -> Result<WgpuStorage> {
        let dst_shape = Shape::from(elem_count);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DequantParams {
            nel: u32,
        }
        const _: () = assert!(size_of::<DequantParams>() <= 256);

        let params = DequantParams {
            nel: elem_count as u32,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::dequant_nvfp4_shader()
            .ok_or_else(|| Error::Msg("wgpu dequant_nvfp4 shader not found".into()).bt())?;

        let total_subs = (elem_count as u32).div_ceil(16);
        let num_wgs = total_subs.div_ceil(64);
        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-dequant-nvfp4",
        )?;

        Ok(dst)
    }

    pub fn dequantize_mxfp4(&self, elem_count: usize) -> Result<WgpuStorage> {
        let dst_shape = Shape::from(elem_count);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DequantParams {
            nel: u32,
        }
        const _: () = assert!(size_of::<DequantParams>() <= 256);

        let params = DequantParams {
            nel: elem_count as u32,
        };

        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;

        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];

        let shader_source = candle_wgpu_kernels::dequant_mxfp4_shader()
            .ok_or_else(|| Error::Msg("wgpu dequant_mxfp4 shader not found".into()).bt())?;

        let total_blocks = (elem_count as u32).div_ceil(32);
        let num_wgs = total_blocks.div_ceil(64);
        self.device.run_compute_xyz(
            &shader_source,
            &entries,
            &bindings,
            (num_wgs, 1, 1),
            &[],
            None,
            "candle-wgpu-dequant-mxfp4",
        )?;

        Ok(dst)
    }

    pub(crate) fn quantized_matmul(
        &self,
        qdtype: GgmlDType,
        qshape: &Shape,
        storage: &Self,
        layout: &Layout,
    ) -> Result<(Self, Shape)> {
        if storage.dtype != DType::F32 && storage.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(storage.dtype, "wgpu quantized matmul").bt());
        }
        if storage.dtype == DType::F16
            && !storage
                .device
                .inner
                .features
                .contains(wgpu::Features::SHADER_F16)
        {
            return Err(unsupported("quantized matmul f16"));
        }
        let rank = layout.dims().len();
        if rank < 2 {
            return Err(unsupported("quantized matmul rank"));
        }
        let (n, k) = qshape.dims2()?;
        let input_m = layout.dims()[rank - 2];
        let last_k = layout.dims()[rank - 1];
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with quantized weights {qshape:?}")
        }
        let mut dst_dims = layout.dims().to_vec();
        dst_dims.pop();
        dst_dims.push(n);
        let dst_shape = Shape::from(dst_dims);
        if rank > 2 {
            let mut src_contiguous = None;
            let (src, src_layout) = if layout.is_contiguous() {
                (storage, layout.clone())
            } else {
                let mut tmp =
                    unsafe { storage.device.alloc_uninit(layout.shape(), storage.dtype)? };
                storage.copy_strided_src(&mut tmp, 0, layout)?;
                src_contiguous = Some(tmp);
                (
                    src_contiguous.as_ref().unwrap(),
                    Layout::contiguous(layout.shape().clone()),
                )
            };
            let flat_m = layout.shape().elem_count() / k;
            let flat_layout =
                Layout::contiguous_with_offset(Shape::from((flat_m, k)), src_layout.start_offset());
            let (dst, _) = self.quantized_matmul(qdtype, qshape, src, &flat_layout)?;
            drop(src_contiguous);
            return Ok((dst, dst_shape));
        }
        if input_m == 1 {
            return self.quantized_matvec(qdtype, qshape, storage, layout);
        }

        let mut src_contiguous = None;
        let (src, src_layout) = if layout.is_contiguous() {
            (storage, layout.clone())
        } else {
            let mut tmp = unsafe { storage.device.alloc_uninit(layout.shape(), storage.dtype)? };
            storage.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            (
                src_contiguous.as_ref().unwrap(),
                Layout::contiguous(layout.shape().clone()),
            )
        };

        // A-side (activation) quantization: the CPU QMatMul contract quantizes
        // the f32 LHS to its `VecDotType` before the dot — Q8K for the k-quants
        // (`VecDotType = BlockQ8K`), Q8_1/Q8_0 for the rest — and the cuda
        // fast-mmq kernels do the same. The rounding is folded into the GEMM
        // A-side load (`mul_mat_reg_tile.wgsl` / `init_shmem_src1`): each
        // activation element is rounded inline on its block grid instead of
        // materializing a quantize->dequantize f32 temp and launching two extra
        // passes. That requires each row (and batch row) to start on a block
        // boundary, i.e. k divisible by the grid block size; the k-quant Q8K
        // grid is also capped at 56 blocks/row by the per-workgroup scale cache.
        // Unsupported shapes keep the old round-trip fallback.
        let q8k_grid = matches!(
            qdtype,
            GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
        );
        let act_block = if q8k_grid { 256 } else { 32 };
        let pre_stride = src_layout.stride();
        let fold_ok = k != 0
            && k % act_block == 0
            && (!q8k_grid || k / 256 <= 56)
            && src_layout.is_contiguous()
            && pre_stride[rank - 2] == k
            && pre_stride[rank - 1] == 1
            && !wgpu_quant_fold_disabled();
        let fold_grid = if fold_ok { Some(q8k_grid) } else { None };
        let q8_1_owned: Option<WgpuStorage> = if fold_ok {
            None
        } else {
            Some(src.quantize_lhs_roundtrip_for(
                qdtype,
                src_layout.shape().elem_count(),
                src_layout.start_offset(),
            )?)
        };
        let (src, src_layout) = match &q8_1_owned {
            Some(rc) => (rc, Layout::contiguous(src_layout.shape().clone())),
            None => (src, src_layout),
        };

        let src_stride = src_layout.stride();
        let batch_inner = if rank >= 3 {
            src_layout.dims()[rank - 3]
        } else {
            1
        };
        let batch_outer = if rank >= 4 {
            src_layout.dims()[rank - 4]
        } else {
            1
        };
        let batch_count = batch_inner * batch_outer;
        let src_stride_batch_inner = if rank >= 3 {
            src_stride[rank - 3]
        } else {
            input_m * k
        };
        let src_stride_batch_outer = if rank >= 4 {
            src_stride[rank - 4]
        } else {
            batch_inner * input_m * k
        };

        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = MulMatParams {
            offset_src0: 0,
            offset_src1: src_layout.start_offset().try_into()?,
            offset_dst: 0,
            m: n.try_into()?,
            n: input_m.try_into()?,
            k: k.try_into()?,
            stride_01: (k / qdtype.block_size()).try_into()?,
            stride_11: src_stride[rank - 2].try_into()?,
            stride_02: 0,
            stride_12: src_stride_batch_inner.try_into()?,
            stride_03: 0,
            stride_13: src_stride_batch_outer.try_into()?,
            bs02: 1,
            bs03: 1,
            broadcast2: batch_inner.try_into()?,
            broadcast3: batch_outer.try_into()?,
            stride_0k: 1,
            stride_1k: 1,
            _pad0: 0,
            _pad1: 0,
        };
        let param_buffer = storage.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &src.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let qdtype_wgpu = wgpu_quantized_dtype(qdtype)?;
        let rhs_dtype = wgpu_kernel_dtype(src.dtype)?;
        let shader = match fold_grid {
            Some(is_q8k) => candle_wgpu_kernels::quantized_matmul_fast_shader_folded(
                qdtype_wgpu,
                rhs_dtype,
                is_q8k,
            ),
            None => candle_wgpu_kernels::quantized_matmul_fast_shader(qdtype_wgpu, rhs_dtype),
        }
        .ok_or_else(|| {
            Error::Msg("wgpu quantized mul_mat_reg_tile shader not embedded".into()).bt()
        })?;
        let (_, _, wg_size_m, wg_size_n, _) =
            candle_wgpu_kernels::quantized_matmul_fast_tile_shape();
        let tile_m_s = 4usize * wg_size_m as usize;
        let tile_n_s = 4usize * wg_size_n as usize;
        let total_wg = input_m
            .div_ceil(tile_n_s)
            .checked_mul(n.div_ceil(tile_m_s))
            .and_then(|v| v.checked_mul(batch_count))
            .ok_or_else(|| {
                Error::Msg("wgpu backend op quantized matmul workgroup overflow".into()).bt()
            })?;
        let total_wg: u32 = total_wg.try_into()?;
        let (wg_x, wg_y) = compute_2d_workgroups(total_wg, wgpu_dispatch_wg_cap(&storage.device));
        storage.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quant-matmul",
        )?;
        drop(src_contiguous);
        Ok((dst, dst_shape))
    }

    fn quantized_matvec(
        &self,
        qdtype: GgmlDType,
        qshape: &Shape,
        storage: &Self,
        layout: &Layout,
    ) -> Result<(Self, Shape)> {
        if storage.dtype != DType::F32 && storage.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(storage.dtype, "wgpu quantized matvec").bt());
        }
        if storage.dtype == DType::F16
            && !storage
                .device
                .inner
                .features
                .contains(wgpu::Features::SHADER_F16)
        {
            return Err(unsupported("quantized matvec f16"));
        }
        let rank = layout.dims().len();
        let (n, k) = qshape.dims2()?;
        let input_m = layout.dims()[rank - 2];
        if input_m != 1 {
            crate::bail!("wgpu quantized matvec expects input_m == 1, got {input_m}");
        }
        let last_k = layout.dims()[rank - 1];
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with quantized weights {qshape:?}")
        }

        let mut src_contiguous = None;
        let (src, src_layout) = if layout.is_contiguous() {
            (storage, layout.clone())
        } else {
            let mut tmp = unsafe { storage.device.alloc_uninit(layout.shape(), storage.dtype)? };
            storage.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            (
                src_contiguous.as_ref().unwrap(),
                Layout::contiguous(layout.shape().clone()),
            )
        };

        // A-side (activation) quantization: the CPU QMatMul contract quantizes
        // the f32 LHS to its `VecDotType` before the dot. The rounding is folded
        // into the matvec A-side load (`mul_mat_vec.wgsl`): each 32/256-element
        // activation block's scale is reduced across the threads that load it
        // and applied inline, so no quantize->dequantize f32 temp or extra pass
        // is needed. Q8_1 uses the per-32 Q8_1 grid; the k-quants use BlockQ8K
        // (per-256, signed extreme). Shapes whose k is not a multiple of the
        // grid block size keep the old round-trip fallback.
        let q8k_grid = matches!(
            qdtype,
            GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
        );
        let pre_stride = src_layout.stride();
        let row_contiguous =
            src_layout.is_contiguous() && pre_stride[rank - 2] == k && pre_stride[rank - 1] == 1;
        let fold_grid = if wgpu_quant_fold_disabled() {
            None
        } else if q8k_grid && k != 0 && k % 256 == 0 && row_contiguous {
            Some(true)
        } else if qdtype == GgmlDType::Q8_1 && k != 0 && k % 32 == 0 && row_contiguous {
            Some(false)
        } else {
            None
        };
        let q8_1_owned: Option<WgpuStorage> = match fold_grid {
            Some(_) => None,
            None => match qdtype {
                GgmlDType::Q8_1 => Some(src.quantize_q8_1_lhs_roundtrip(
                    src_layout.shape().elem_count(),
                    src_layout.start_offset(),
                )?),
                GgmlDType::Q2K
                | GgmlDType::Q3K
                | GgmlDType::Q4K
                | GgmlDType::Q5K
                | GgmlDType::Q6K => Some(src.quantize_q8_k_lhs_roundtrip(
                    src_layout.shape().elem_count(),
                    src_layout.start_offset(),
                )?),
                _ => None,
            },
        };
        let (src, src_layout) = match &q8_1_owned {
            Some(rc) => (rc, Layout::contiguous(src_layout.shape().clone())),
            None => (src, src_layout),
        };

        let src_stride = src_layout.stride();
        let batch_inner = if rank >= 3 {
            src_layout.dims()[rank - 3]
        } else {
            1
        };
        let batch_outer = if rank >= 4 {
            src_layout.dims()[rank - 4]
        } else {
            1
        };
        let batch_count = batch_inner * batch_outer;
        let src_stride_batch_inner = if rank >= 3 {
            src_stride[rank - 3]
        } else {
            input_m * k
        };
        let src_stride_batch_outer = if rank >= 4 {
            src_stride[rank - 4]
        } else {
            batch_inner * input_m * k
        };

        let mut dst_dims = src_layout.dims().to_vec();
        dst_dims.pop();
        dst_dims.push(n);
        let dst_shape = Shape::from(dst_dims);
        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = MulMatParams {
            offset_src0: 0,
            offset_src1: src_layout.start_offset().try_into()?,
            offset_dst: 0,
            m: n.try_into()?,
            n: input_m.try_into()?,
            k: k.try_into()?,
            stride_01: (k / qdtype.block_size()).try_into()?,
            stride_11: src_stride[rank - 2].try_into()?,
            stride_02: 0,
            stride_12: src_stride_batch_inner.try_into()?,
            stride_03: 0,
            stride_13: src_stride_batch_outer.try_into()?,
            bs02: 1,
            bs03: 1,
            broadcast2: batch_inner.try_into()?,
            broadcast3: batch_outer.try_into()?,
            stride_0k: 1,
            stride_1k: 1,
            _pad0: 0,
            _pad1: 0,
        };
        const _: () = assert!(size_of::<MulMatParams>() <= 256);
        let param_buffer = storage.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry(3),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &src.buffer),
            buffer_binding(2, &dst.buffer),
            buffer_binding(3, &param_buffer),
        ];
        let qdtype = wgpu_quantized_dtype(qdtype)?;
        let rhs_dtype = wgpu_kernel_dtype(src.dtype)?;
        let shader = match fold_grid {
            Some(is_q8k) => {
                candle_wgpu_kernels::quantized_matvec_shader_folded(qdtype, rhs_dtype, is_q8k)
            }
            None => candle_wgpu_kernels::quantized_matvec_shader(qdtype, rhs_dtype),
        }
        .ok_or_else(|| Error::Msg("wgpu quantized mul_mat_vec shader not embedded".into()).bt())?;
        let outputs_per_wg = candle_wgpu_kernels::quantized_matvec_outputs_per_wg(qdtype) as usize;
        let total_wg = n
            .div_ceil(outputs_per_wg)
            .checked_mul(batch_count)
            .ok_or_else(|| {
                Error::Msg("wgpu backend op quantized matvec workgroup overflow".into()).bt()
            })?;
        let total_wg: u32 = total_wg.try_into()?;
        let (wg_x, wg_y) = compute_2d_workgroups(total_wg, wgpu_dispatch_wg_cap(&storage.device));
        storage.device.run_compute_xyz(
            &shader,
            &entries,
            &bindings,
            (wg_x, wg_y, 1),
            &[],
            None,
            "candle-wgpu-quant-matvec",
        )?;
        drop(src_contiguous);
        Ok((dst, dst_shape))
    }

    pub(crate) fn quantized_indexed_moe_f32(
        &self,
        qdtype: GgmlDType,
        qshape: &Shape,
        storage: &Self,
        layout: &Layout,
        ids: &Self,
        ids_l: &Layout,
    ) -> Result<(Self, Shape)> {
        if storage.dtype != DType::F32 {
            return Err(
                Error::UnsupportedDTypeForOp(storage.dtype, "wgpu quantized indexed_moe").bt(),
            );
        }
        if ids.dtype != DType::U32 && ids.dtype != DType::I32 {
            return Err(
                Error::UnsupportedDTypeForOp(ids.dtype, "wgpu quantized indexed_moe ids").bt(),
            );
        }
        let (num_experts, n, k) = qshape.dims3()?;
        let rank = layout.dims().len();
        if rank != 3 {
            return Err(Error::Msg("wgpu quantized indexed_moe expects rank 3 input".into()).bt());
        }
        let (batch, input_dim1, input_k) = layout.shape().dims3()?;
        let (ids_batch, topk) = ids_l.shape().dims2()?;
        if batch != ids_batch {
            crate::bail!("indexed_moe_forward batch mismatch: input={batch}, ids={ids_batch}");
        }
        if input_k != k {
            crate::bail!("indexed_moe_forward last dim mismatch: input={input_k}, weight={k}");
        }
        if input_dim1 != 1 && input_dim1 != topk {
            crate::bail!(
                "indexed_moe_forward expects input dim-1 to be 1 or topk ({topk}), got {input_dim1}"
            );
        }

        let ensure_contiguous = |src: &WgpuStorage, l: &Layout| -> Result<(WgpuStorage, Layout)> {
            if l.is_contiguous() && l.start_offset() == 0 {
                if let Some(shared) = src.share_contiguous(l) {
                    return Ok((shared, l.clone()));
                }
            }
            let shape_ref = l.shape();
            let mut tmp = unsafe { src.device.alloc_uninit(shape_ref, src.dtype)? };
            src.copy_strided_src(&mut tmp, 0, l)?;
            Ok((tmp, Layout::contiguous(shape_ref.clone())))
        };

        let (src, _) = ensure_contiguous(storage, layout)?;
        let (ids_src, ids_layout) = ensure_contiguous(ids, ids_l)?;

        let dst_shape = Shape::from((batch, topk, n));
        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };

        let wgpu_qdtype = wgpu_quantized_dtype(qdtype)?;
        let kernel_rhs_dtype = wgpu_kernel_dtype(src.dtype)?;

        let id_shader =
            candle_wgpu_kernels::quantized_mul_mat_id_shader(wgpu_qdtype, kernel_rhs_dtype);
        let gather_shader = candle_wgpu_kernels::quantized_mul_mat_id_gather_shader(64);

        if let (Some(id_shader), Some(gather_shader)) = (id_shader, gather_shader) {
            let gather_count = (num_experts * batch).max(1) as u64;
            let global_gathered_expert_used =
                storage
                    .device
                    .inner
                    .device
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("candle-wgpu-moe-gather-expert-used"),
                        size: (gather_count * 4).max(16),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
            let global_gathered_tokens =
                storage
                    .device
                    .inner
                    .device
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("candle-wgpu-moe-gather-tokens"),
                        size: (gather_count * 4).max(16),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
            let gathered_count_ids =
                storage
                    .device
                    .inner
                    .device
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("candle-wgpu-moe-gather-count-ids"),
                        size: ((num_experts as u64) * 4).max(16),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MulMatIdGatherParams {
                offset_ids: u32,
                n_expert: u32,
                n_expert_used: u32,
                n_tokens: u32,
                stride_ids_1: u32,
            }
            const _: () = assert!(size_of::<MulMatIdGatherParams>() <= 256);

            let gather_params = MulMatIdGatherParams {
                offset_ids: 0,
                n_expert: num_experts as u32,
                n_expert_used: topk as u32,
                n_tokens: batch as u32,
                stride_ids_1: ids_layout.dims()[1] as u32,
            };

            let gather_param_buf = storage
                .device
                .write_uniform_params(any_as_bytes(&gather_params))?;

            let gather_entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
            ];
            let gather_bindings = [
                buffer_binding(0, &ids_src.buffer),
                buffer_binding(1, &global_gathered_expert_used),
                buffer_binding(2, &global_gathered_tokens),
                buffer_binding(3, &gathered_count_ids),
                buffer_binding(4, &gather_param_buf),
            ];

            storage.device.run_compute_xyz(
                &gather_shader,
                &gather_entries,
                &gather_bindings,
                (num_experts as u32, 1, 1),
                &[],
                None,
                "candle-wgpu-moe-gather",
            )?;

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MulMatIdParams {
                offset_src0: u32,
                offset_src1: u32,
                offset_dst: u32,
                k: u32,
                m: u32,
                n_expert: u32,
                n_expert_used: u32,
                n_tokens: u32,
                b_ne1: u32,
                stride_01: u32,
                stride_11: u32,
                stride_02: u32,
                stride_12: u32,
            }
            const _: () = assert!(size_of::<MulMatIdParams>() <= 256);

            let block_size = qdtype.block_size();
            let moe_params = MulMatIdParams {
                offset_src0: 0,
                offset_src1: 0,
                offset_dst: 0,
                k: k as u32,
                m: n as u32,
                n_expert: num_experts as u32,
                n_expert_used: topk as u32,
                n_tokens: batch as u32,
                b_ne1: input_dim1 as u32,
                stride_01: (k / block_size) as u32,
                stride_11: k as u32,
                stride_02: ((n * k) / block_size) as u32,
                stride_12: (input_dim1 * k) as u32,
            };

            let moe_param_buf = storage
                .device
                .write_uniform_params(any_as_bytes(&moe_params))?;

            let moe_entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                uniform_entry(6),
            ];
            let moe_bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &src.buffer),
                buffer_binding(2, &dst.buffer),
                buffer_binding(3, &global_gathered_expert_used),
                buffer_binding(4, &global_gathered_tokens),
                buffer_binding(5, &gathered_count_ids),
                buffer_binding(6, &moe_param_buf),
            ];

            let wg_m_count = (n as u32).div_ceil(32);
            let wg_n_count = ((batch * topk) as u32).div_ceil(32);
            let total_moe_wg = wg_m_count * wg_n_count * (num_experts as u32);
            let (wg_x, wg_y) =
                compute_2d_workgroups(total_moe_wg.max(1), wgpu_dispatch_wg_cap(&storage.device));

            storage.device.run_compute_xyz(
                &id_shader,
                &moe_entries,
                &moe_bindings,
                (wg_x, wg_y, 1),
                &[],
                None,
                "candle-wgpu-moe-matmul",
            )?;

            Ok((dst, dst_shape))
        } else {
            Err(Error::Msg("wgpu quantized mul_mat_id shader not available".into()).bt())
        }
    }

    // Integer reductions (u8/u32/i64), fully GPU-resident. Mirrors the float
    // structure: multi-dim folds one dim at a time, non-last-dim permutes via
    // the GPU strided copy, last-dim runs a generated per-dtype WGSL kernel.
    fn run_int_reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if reduce_dims.is_empty() {
            return self.try_clone(layout);
        }
        for &dim in reduce_dims {
            if dim >= rank {
                crate::bail!("wgpu backend int reduce got out-of-range dim {dim} for rank {rank}")
            }
        }
        if reduce_dims.len() > 1 {
            let mut current_layout = layout.clone();
            let mut current_shape = layout.dims().to_vec();
            let mut current: Option<Self> = None;
            for &dim in reduce_dims {
                let src = current.as_ref().map_or(self, |s| s);
                let reduced = src.run_int_reduce(op, &current_layout, &[dim])?;
                current_shape[dim] = 1;
                current_layout = Layout::contiguous(Shape::from(current_shape.clone()));
                current = Some(reduced);
            }
            return match current {
                Some(v) => Ok(v),
                None => self.try_clone(layout),
            };
        }
        let dim = reduce_dims[0];
        if dim != rank - 1 {
            let perm = (0..rank)
                .filter(|&i| i != dim)
                .chain(std::iter::once(dim))
                .collect::<Vec<_>>();
            let perm_shape = perm.iter().map(|&i| layout.dims()[i]).collect::<Vec<_>>();
            let perm_stride = perm.iter().map(|&i| layout.stride()[i]).collect::<Vec<_>>();
            let perm_layout = Layout::new(
                Shape::from(perm_shape.clone()),
                perm_stride,
                layout.start_offset(),
            );
            let mut permuted = unsafe {
                self.device
                    .alloc_uninit(&Shape::from(perm_shape.clone()), self.dtype)?
            };
            self.copy_strided_src(&mut permuted, 0, &perm_layout)?;
            let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
            return permuted.run_int_reduce(op, &permuted_layout, &[rank - 1]);
        }
        // Last-dim reduction: materialize contiguous, then dispatch.
        let mut materialized;
        let src;
        let src_layout;
        let contiguous_layout;
        if layout.is_contiguous() && layout.start_offset() == 0 {
            src = self;
            src_layout = layout;
        } else {
            materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            contiguous_layout = Layout::contiguous(layout.shape());
            src = &materialized;
            src_layout = &contiguous_layout;
        }
        src.run_int_reduce_last_dim(op, src_layout)
    }

    fn run_int_reduce_last_dim(&self, op: ReduceOp, layout: &Layout) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                return Ok(unsafe {
                    self.device
                        .alloc_uninit(&Shape::from(&[] as &[usize]), DType::U32)?
                });
            }
            return self.try_clone(layout);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        let dst_dtype = if is_arg { DType::U32 } else { self.dtype };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, dst_dtype)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct IntReduceParams {
            rows: u32,
            kx: u32,
        }
        let params = IntReduceParams {
            rows: rows.try_into()?,
            kx: kx.try_into()?,
        };
        const _: () = assert!(size_of::<IntReduceParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = int_reduce_wgsl(op, self.dtype)?;
        // The U8 value-reduce kernel runs one invocation per packed output
        // word (four rows); everything else runs one invocation per row.
        let work_items = if self.dtype == DType::U8 && !is_arg {
            (rows as u32).div_ceil(4)
        } else {
            rows as u32
        };
        let workgroups = work_items.div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-int-reduce",
        )?;
        Ok(dst)
    }

    fn run_f8e4m3_cast(&self, layout: &Layout, dst_dtype: DType) -> Result<Self> {
        // Validate the pair against the CUDA cast matrix (cast.cu lines 159-170).
        match (self.dtype, dst_dtype) {
            // F8E4M3 -> {f32, u8, f16, f64, i32, bf16}
            (DType::F8E4M3, DType::F32)
            | (DType::F8E4M3, DType::U8)
            | (DType::F8E4M3, DType::F16)
            | (DType::F8E4M3, DType::F64)
            | (DType::F8E4M3, DType::I32)
            | (DType::F8E4M3, DType::BF16) => {
                let f32_storage = self.decode_f8e4m3_to_f32(layout)?;
                let f32_layout = Layout::contiguous(layout.shape());
                f32_storage.to_dtype(&f32_layout, dst_dtype)
            }
            // {f32, u8, f16, f64, i32, bf16} -> F8E4M3
            (DType::F32, DType::F8E4M3)
            | (DType::U8, DType::F8E4M3)
            | (DType::F16, DType::F8E4M3)
            | (DType::F64, DType::F8E4M3)
            | (DType::I32, DType::F8E4M3)
            | (DType::BF16, DType::F8E4M3) => {
                let f32_storage = self.to_dtype(layout, DType::F32)?;
                let f32_layout = Layout::contiguous(layout.shape());
                f32_storage.encode_f32_to_f8e4m3(&f32_layout)
            }
            // F8E4M3 -> F8E4M3 (copy)
            (DType::F8E4M3, DType::F8E4M3) => {
                let mut dst = unsafe { self.device.alloc_uninit(layout.shape(), DType::F8E4M3)? };
                self.copy_strided_src(&mut dst, 0, layout)?;
                Ok(dst)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu to_dtype f8e4m3").bt()),
        }
    }

    fn decode_f8e4m3_to_f32(&self, layout: &Layout) -> Result<Self> {
        if !layout.is_contiguous() {
            // Non-contiguous F8E4M3 views are materialized on the CPU: the
            // generic GPU copy path does not handle 1-byte dtypes.
            let cpu = self.to_cpu_storage()?;
            let cpu_contig = cpu.to_dtype(layout, DType::F8E4M3)?;
            let wgpu_contig = self.device.storage_from_cpu_storage(&cpu_contig)?;
            let contiguous = Layout::contiguous(layout.shape());
            return wgpu_contig.decode_f8e4m3_to_f32(&contiguous);
        }
        let ne = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), DType::F32)? };
        let params = F64CastParams {
            ne: ne.try_into()?,
            wg_base: 0,
            chunk_wi: 0,
            offset_src: layout.start_offset().try_into()?,
        };
        const _: () = assert!(size_of::<F64CastParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let shader = f8e4m3_cast_shader(true)?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let ne_words = ne.div_ceil(4);
        let workgroups: u32 = ne_words.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-f8e4m3-decode",
        )?;
        Ok(dst)
    }

    fn run_f64_reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if reduce_dims.is_empty() {
            return self.try_clone(layout);
        }
        for &dim in reduce_dims {
            if dim >= rank {
                crate::bail!("wgpu backend f64 reduce got out-of-range dim {dim} for rank {rank}")
            }
        }
        if reduce_dims.len() > 1 {
            let mut current_layout = layout.clone();
            let mut current_shape = layout.dims().to_vec();
            let mut current: Option<Self> = None;
            for &dim in reduce_dims {
                let src = current.as_ref().map_or(self, |s| s);
                let reduced = src.run_f64_reduce(op, &current_layout, &[dim])?;
                current_shape[dim] = 1;
                current_layout = Layout::contiguous(Shape::from(current_shape.clone()));
                current = Some(reduced);
            }
            return match current {
                Some(v) => Ok(v),
                None => self.try_clone(layout),
            };
        }
        let dim = reduce_dims[0];
        if dim != rank - 1 {
            let perm = (0..rank)
                .filter(|&i| i != dim)
                .chain(std::iter::once(dim))
                .collect::<Vec<_>>();
            let perm_shape = perm.iter().map(|&i| layout.dims()[i]).collect::<Vec<_>>();
            let perm_stride = perm.iter().map(|&i| layout.stride()[i]).collect::<Vec<_>>();
            let perm_layout = Layout::new(
                Shape::from(perm_shape.clone()),
                perm_stride,
                layout.start_offset(),
            );
            let mut permuted = unsafe {
                self.device
                    .alloc_uninit(&Shape::from(perm_shape.clone()), self.dtype)?
            };
            self.copy_strided_src(&mut permuted, 0, &perm_layout)?;
            let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
            return permuted.run_f64_reduce(op, &permuted_layout, &[rank - 1]);
        }
        // Last-dim reduction: materialize contiguous, then dispatch.
        let mut materialized;
        let src;
        let src_layout;
        let contiguous_layout;
        if layout.is_contiguous() && layout.start_offset() == 0 {
            src = self;
            src_layout = layout;
        } else {
            materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            contiguous_layout = Layout::contiguous(layout.shape());
            src = &materialized;
            src_layout = &contiguous_layout;
        }
        src.run_f64_reduce_last_dim(op, src_layout)
    }

    fn run_f64_reduce_last_dim(&self, op: ReduceOp, layout: &Layout) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                return Ok(unsafe {
                    self.device
                        .alloc_uninit(&Shape::from(&[] as &[usize]), DType::U32)?
                });
            }
            return self.try_clone(layout);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        let dst_dtype = if is_arg { DType::U32 } else { self.dtype };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, dst_dtype)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct F64ReduceParams {
            rows: u32,
            kx: u32,
        }
        const _: () = assert!(size_of::<F64ReduceParams>() <= 256);
        let params = F64ReduceParams {
            rows: rows.try_into()?,
            kx: kx.try_into()?,
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = f64_reduce_wgsl(op)?;
        let workgroups = (rows as u32).div_ceil(WG_SIZE);
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-f64-reduce",
        )?;
        Ok(dst)
    }

    fn encode_f32_to_f8e4m3(&self, layout: &Layout) -> Result<Self> {
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous = Layout::contiguous(layout.shape());
            return materialized.encode_f32_to_f8e4m3(&contiguous);
        }
        let ne = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), DType::F8E4M3)? };
        let params = F64CastParams {
            ne: ne.try_into()?,
            wg_base: 0,
            chunk_wi: 0,
            offset_src: 0,
        };
        const _: () = assert!(size_of::<F64CastParams>() <= 256);
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let shader = f8e4m3_cast_shader(false)?;
        let entries = [
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let ne_words = ne.div_ceil(4);
        let workgroups: u32 = ne_words.try_into().map(|v: u32| v.div_ceil(WG_SIZE))?;
        self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            workgroups,
            "candle-wgpu-f8e4m3-encode",
        )?;
        Ok(dst)
    }
}

impl BackendStorage for WgpuStorage {
    type Device = WgpuDevice;

    fn try_clone(&self, layout: &Layout) -> Result<Self> {
        if layout.is_contiguous()
            && layout.start_offset() == 0
            && layout.shape().elem_count() == self.count
        {
            let size = byte_len(self.dtype, self.count, "wgpu clone")?;
            let buffer = self
                .device
                .register_buffer(self.device.create_storage_buffer(size, "candle-wgpu-clone"));
            let mut encoder =
                self.device
                    .inner
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("candle-wgpu-clone"),
                    });
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &buffer, 0, wgpu_copy_size(size) as u64);
            let completed = Arc::new(AtomicBool::new(false));
            let done = completed.clone();
            self.device.flush_before_standalone_submit()?;
            // Submit first: WebGPU onSubmittedWorkDone is "work already queued".
            self.device.inner.queue.submit([encoder.finish()]);
            self.device
                .inner
                .queue
                .on_submitted_work_done(move || done.store(true, Ordering::Release));
            if let Ok(mut pending) = self.device.inner.pending_submissions.lock() {
                let retained = vec![self.buffer.clone(), buffer.clone()];
                let retained_bytes: u64 = retained.iter().map(|b| b.size()).sum();
                pending.push(WgpuPendingSubmission {
                    retained_buffers: retained,
                    retained_bytes,
                    completed,
                });
                self.device
                    .inner
                    .pending_submissions_bytes
                    .fetch_add(retained_bytes, Ordering::Relaxed);
            }
            return Ok(Self {
                buffer,
                device: self.device.clone(),
                count: self.count,
                dtype: self.dtype,
                lifecycle: Arc::new(()),
            });
        }
        let mut out = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        Self::copy_strided_src(self, &mut out, 0, layout)?;
        Ok(out)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let size = byte_len(self.dtype, self.count, "wgpu download")?;
        let bytes = self.device.read_buffer(&self.buffer, size)?;
        bytes_to_cpu_storage(self.dtype, self.count, &bytes)
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let gpu = match self.dtype {
            DType::F32 => self.run_scale(layout, mul as f32, add as f32),
            DType::F16 => {
                // SHADER_F16: native single-pass f16 scale (f16 multiply-add,
                // matching the CPU `Affine` op). No SHADER_F16: packed-u16
                // f16 kernel (f32 math, exact RNE encode) — one pass, no hub.
                self.run_scale(layout, mul as f32, add as f32)
            }
            DType::BF16 => {
                // Packed bf16 scale kernel (u32 pairs, decode -> f32 math ->
                // RNE encode): one pass instead of the f32 hub's three
                // (bf16->f32 materialize, f32 scale, f32->bf16 convert).
                self.run_scale(layout, mul as f32, add as f32)
            }
            DType::F8E4M3 => self.f8e4m3_unary_via_f32(layout, |src, src_l| {
                src.run_scale(src_l, mul as f32, add as f32)
            }),
            DType::F64 => {
                // Exact CPU affine (native WGSL f64 scale shader not required;
                // avoids silent F32 precision loss).
                let cpu = self.to_cpu_storage()?;
                let out_cpu = cpu.affine(layout, mul, add)?;
                self.device.storage_from_cpu_storage(&out_cpu)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu affine").bt()),
        };
        match gpu {
            Ok(out) => Ok(out),
            Err(err) => Err(err),
        }
    }
    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        // Non-finite effective exponents (NaN, ±inf, or a finite e that rounds
        // to ±inf in F16/BF16) have IEEE/CPU `pow` special cases the finite
        // WGSL expression cannot express (`1^NaN == 1`, `(-1)^±inf == 1`,
        // `(-2)^inf == +inf`). One-time scalar decision: route to exact CPU.
        if powf_needs_cpu_fallback(self.dtype, e) {
            let cpu = self.to_cpu_storage()?;
            let out_cpu = cpu.powf(layout, e)?;
            return self.device.storage_from_cpu_storage(&out_cpu);
        }
        let effective_e = powf_effective_exponent_f32(self.dtype, e);
        if self.dtype == DType::BF16 {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.powf(&src_l, e);
            }
            // Packed bf16 powf: decode -> f32 pow -> RNE encode, one pass.
            let expr = powf_f32_expr(effective_e);
            let shader =
                cached_shader_source(10, &expr, DType::BF16, || Ok(bf16_unary_wgsl(&expr)))?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-powf-bf16",
            );
        }
        // `custom_unary_wgsl` emits `array<f32>` storages; F16 gets a typed
        // `array<f16>` variant (f32 internal math) when shader-f16 is present.
        // F8E4M3 goes through the f8 hub: the f8 decode shader casts to f32
        // (materialize_to_f32 can't copy 1-byte elements for non-4-aligned
        // element counts).
        if self.dtype == DType::F64 {
            // Exact CPU powf (negative bases, integer exponents, no F32 hub).
            let cpu = self.to_cpu_storage()?;
            let out_cpu = cpu.powf(layout, e)?;
            return self.device.storage_from_cpu_storage(&out_cpu);
        }
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.powf(src_l, e));
        }
        if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.powf(&src_l, e);
            }
            // Packed-u16 f16 powf (decode -> f32 pow -> exact RNE encode), one
            // pass, no f32 hub.
            let expr = powf_f32_expr(effective_e);
            let body = format!("return {expr};");
            let shader = cached_shader_source(13, &expr, DType::F16, || Ok(f16_unary_wgsl(&body)))?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-powf-f16",
            );
        }
        if self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device) {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.powf(&src_l, e);
            }
            let expr = powf_f32_expr(effective_e);
            let shader =
                cached_shader_source(9, &expr, DType::F16, || Ok(custom_unary_f16_wgsl(&expr)))?;
            return self.run_unary_like(layout, &shader, "candle-wgpu-powf-f16");
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu powf").bt());
        }
        let expr = powf_f32_expr(effective_e);
        let shader = cached_shader_source(9, &expr, DType::F32, || Ok(custom_unary_wgsl(&expr)))?;
        self.run_unary_like(layout, &shader, "candle-wgpu-powf")
    }
    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        if layout.dims().len() > 4 {
            let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
            return src.elu(&src_l, alpha);
        }
        if self.dtype == DType::BF16 {
            let expr = if alpha != 1.0 {
                let a = wgsl_f32_const(alpha as f32);
                format!("select({a} * (exp(x) - 1.0), x, x > 0.0)")
            } else {
                "select(exp(x) - 1.0, x, x > 0.0)".to_string()
            };
            let shader =
                cached_shader_source(10, &expr, DType::BF16, || Ok(bf16_unary_wgsl(&expr)))?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-elu-bf16",
            );
        }
        // F16 without shader-f16: packed-u16 kernel (decode -> f32 -> exact
        // RNE encode), one pass, no f32 hub.
        if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
            let expr = if alpha != 1.0 {
                let a = wgsl_f32_const(alpha as f32);
                format!("select({a} * (exp(x) - 1.0), x, x > 0.0)")
            } else {
                "select(exp(x) - 1.0, x, x > 0.0)".to_string()
            };
            let body = format!("return {expr};");
            let shader = cached_shader_source(13, &expr, DType::F16, || Ok(f16_unary_wgsl(&body)))?;
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-elu-f16",
            );
        }
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.elu(src_l, alpha));
        }
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu elu").bt());
        }
        if alpha != 1.0 {
            let a = alpha as f32;
            let a_lit = if self.dtype == DType::F16 {
                wgsl_f32_const(a)
            } else {
                format!("{a}")
            };
            let expr = format!("select({a_lit} * (exp(x) - 1.0), x, x > 0.0)");
            let shader = if self.dtype == DType::F16 {
                cached_shader_source(9, &expr, DType::F16, || Ok(custom_unary_f16_wgsl(&expr)))?
            } else {
                cached_shader_source(9, &expr, DType::F32, || Ok(custom_unary_wgsl(&expr)))?
            };
            return self.run_unary_like(layout, &shader, "candle-wgpu-elu-alpha");
        }
        let shader = unary_shader("elu", self.dtype)?;
        self.run_unary_like(layout, &shader, "candle-wgpu-elu")
    }
    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        // Video latents are rank-5 [B,C,T,H,W] and the reduce kernels are
        // rank-4. A single reduction over a row-major tensor is equivalent to a
        // reduction over the middle dim of a contiguous [outer, span, inner]
        // 3-D view, so reduce one dim at a time through that flat view
        // (element order is preserved and every kernel dispatch sees rank<=3).
        if layout.dims().len() > 4 {
            return self.run_reduce_rank_gt4(op, layout, reduce_dims);
        }
        if matches!(self.dtype, DType::U8 | DType::U32 | DType::I64 | DType::I32) {
            return self.run_int_reduce(op, layout, reduce_dims);
        }
        if self.dtype == DType::I16 {
            // No native packed I16 reduce kernel: hub through I32 (exact
            // integer values). Sum/min/max keep I16; argmin/argmax emit U32
            // indices which must NOT be converted back.
            return self.materialize_to_i32(layout).and_then(|src_i32| {
                let contiguous = Layout::contiguous(layout.shape());
                let reduced = src_i32.reduce_op(op, &contiguous, reduce_dims)?;
                if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                    return Ok(reduced);
                }
                let mut out_dims = layout.dims().to_vec();
                for &dim in reduce_dims {
                    out_dims[dim] = 1;
                }
                let out_layout = Layout::contiguous(Shape::from(out_dims));
                reduced.to_dtype(&out_layout, DType::I16)
            });
        }
        if self.dtype == DType::F64 {
            return self.run_f64_reduce(op, layout, reduce_dims);
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu reduce").bt());
        }
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if reduce_dims.is_empty() {
            return self.try_clone(layout);
        }
        for &dim in reduce_dims {
            if dim >= rank {
                crate::bail!("wgpu backend op reduce got out-of-range dim {dim} for rank {rank}")
            }
        }
        if reduce_dims.len() > 1 {
            return self.run_reduce_multi_dim(op, layout, reduce_dims);
        }
        let dim = reduce_dims[0];
        // Reducing a length-1 dim is an identity on the values (sum/max/min
        // return the elements; argmax/argmin are all-zero indices) — a naive
        // per-row reduce kernel would launch one near-empty workgroup per
        // outer element and spend milliseconds on launch overhead.
        if layout.dims()[dim] == 1 && layout.dims().iter().product::<usize>() > 0 {
            match op {
                ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min => return self.try_clone(layout),
                ReduceOp::ArgMax | ReduceOp::ArgMin => {
                    let mut dst_dims = layout.dims().to_vec();
                    dst_dims[dim] = 1;
                    let dst_shape = Shape::from(dst_dims);
                    let mut dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::U32)? };
                    dst.const_set(
                        crate::scalar::Scalar::U32(0),
                        &Layout::contiguous(dst_shape),
                    )?;
                    return Ok(dst);
                }
            }
        }
        // Strided-aware single-dispatch reduce (no materialize pass) for the
        // common value/arg reductions; falls back to the copy-based paths when
        // the shape does not fit the strided kernels.
        match op {
            ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min | ReduceOp::ArgMax | ReduceOp::ArgMin => {
                if let Some(reduced) = self.try_reduce_rows_strided(op, layout, dim)? {
                    return Ok(reduced);
                }
            }
        }
        if matches!(self.dtype, DType::F16 | DType::BF16) {
            // Exotic shapes the strided kernel cannot encode (u32 dim
            // overflow / too many outer dims) still use the f32 hub.
            return self.reduce_via_f32(op, layout, reduce_dims);
        }
        // The last-dim kernels (sum_rows / extrema) index src assuming UNIT stride
        // along the reduced dim. A non-contiguous view (reduced-dim stride != 1,
        // e.g. reshape((b,c,l))->transpose(1,2) feeds layer_norm) would read
        // consecutive memory instead of strided elements -> silently wrong on GPU.
        // Materialize via run_reduce_non_last_dim (strides-aware copy) instead.
        if layout.stride()[rank - 1] != 1 {
            return self.run_reduce_non_last_dim(op, layout, dim);
        }
        if dim != rank - 1 {
            return self.run_reduce_non_last_dim(op, layout, dim);
        }
        match op {
            ReduceOp::ArgMax | ReduceOp::ArgMin | ReduceOp::Max | ReduceOp::Min => {
                return self.run_reduce_extrema_last_dim(layout, op);
            }
            ReduceOp::Sum => {}
        }
        let (dims, strides) = dims4(layout)?;
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, self.dtype)? };
        let params = SumRowsParams {
            offset_src: layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src1: strides[1],
            stride_src2: strides[2],
            stride_src3: strides[3],
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
        };
        let param_buffer = self.device.write_uniform_params(any_as_bytes(&params))?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            uniform_entry(2),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &dst.buffer),
            buffer_binding(2, &param_buffer),
        ];
        let shader = cached_shader_source(31, "sum_rows", self.dtype, || {
            Ok(candle_wgpu_kernels::get("sum_rows.wgsl")
                .ok_or_else(|| Error::Msg("wgpu shader sum_rows.wgsl not embedded".into()).bt())?
                .source()
                .replace("WG_SIZE", &WG_SIZE.to_string()))
        })?;
        match self.device.run_compute(
            &shader,
            &entries,
            &bindings,
            rows as u32,
            "candle-wgpu-sum-rows",
        ) {
            Ok(()) => Ok(dst),
            Err(err) => Err(err),
        }
    }
    fn cumsum_last_dim(&self, layout: &Layout) -> Result<Self> {
        if self.dtype == DType::F32 && !layout.is_contiguous() {
            let src_f32 = self.materialize_to_f32(layout)?;
            let src_f32_layout = if layout.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(layout))
            } else {
                Layout::contiguous(layout.shape())
            };
            return src_f32.run_cumsum_last_dim(&src_f32_layout);
        }
        self.run_cumsum_last_dim(layout)
    }
    fn clamp(&self, layout: &Layout, min: f32, max: f32) -> Result<Self> {
        if self.dtype == DType::BF16 {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.clamp(&src_l, min, max);
            }
            return self.run_clamp(layout, min, max);
        }
        if self.dtype == DType::F16 {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.clamp(&src_l, min, max);
            }
            // SHADER_F16: native f16 clamp; otherwise packed-u16 f16 clamp
            // (f32 clamp + exact RNE encode), no f32 hub.
            return self.run_clamp(layout, min, max);
        }
        self.run_clamp(layout, min, max)
    }
    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if self.dtype == DType::BF16 {
            return self.run_cmp_u8(rhs, lhs_l, rhs_l, op);
        }
        if self.dtype == DType::F8E4M3 {
            if rhs.dtype != DType::F8E4M3 {
                return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "wgpu f8e4m3 cmp").bt());
            }
            self.device
                .same_device(&rhs.device)
                .then_some(())
                .ok_or_else(|| {
                    Error::DeviceMismatchBinaryOp {
                        lhs: self.device.location(),
                        rhs: rhs.device.location(),
                        op: "f8e4m3 cmp",
                    }
                    .bt()
                })?;
            let lhs_f32 = self.to_dtype(lhs_l, DType::F32)?;
            let rhs_f32 = rhs.to_dtype(rhs_l, DType::F32)?;
            let lhs_c = if lhs_l.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(lhs_l))
            } else {
                Layout::contiguous(lhs_l.shape())
            };
            let rhs_c = if rhs_l.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(rhs_l))
            } else {
                Layout::contiguous(rhs_l.shape())
            };
            return lhs_f32.run_cmp_u8(&rhs_f32, &lhs_c, &rhs_c, op);
        }
        self.run_cmp_u8(rhs, lhs_l, rhs_l, op)
    }
    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        if layout.dims().len() > 4 {
            let (materialized, compact_layout) = self.materialize_rank_gt4_compact(layout)?;
            return materialized.to_dtype(&compact_layout, dtype);
        }
        let f16_involved = self.dtype == DType::F16 || dtype == DType::F16;
        let f8e4m3_involved = self.dtype == DType::F8E4M3 || dtype == DType::F8E4M3;
        let gpu = if f8e4m3_involved {
            self.run_f8e4m3_cast(layout, dtype)
        } else if f16_involved && !wgpu_shader_f16_enabled(&self.device) {
            if matches!(
                (self.dtype, dtype),
                (DType::F32, DType::F64) | (DType::F64, DType::F32) | (DType::F64, DType::F64)
            ) {
                self.run_f64_f32_cast(layout, dtype)
            } else if dtype == DType::F64 || self.dtype == DType::F64 {
                let f32 = self.materialize_to_f32(layout)?;
                f32.to_dtype(&Layout::contiguous(layout.shape()), dtype)
            } else {
                self.run_emulated_cast(layout, dtype)
            }
        } else if matches!(
            (self.dtype, dtype),
            (DType::F32, DType::F64) | (DType::F64, DType::F32) | (DType::F64, DType::F64)
        ) {
            self.run_f64_f32_cast(layout, dtype)
        } else if self.dtype == DType::F8E4M3 || dtype == DType::F8E4M3 {
            self.run_f8e4m3_cast(layout, dtype)
        } else {
            match copy_shader(self.dtype, dtype) {
                Ok(shader) => self.run_copy_to_dtype(layout, dtype, &shader),
                Err(_) => {
                    if self.dtype == DType::F64 || dtype == DType::F64 {
                        let layout_c = Layout::contiguous(layout.shape());
                        let f32 = if self.dtype == DType::F32 {
                            if layout.is_contiguous() && layout.start_offset() == 0 {
                                self.try_clone(layout)?
                            } else {
                                self.materialize_to_f32(layout)?
                            }
                        } else if self.dtype == DType::F64 {
                            // F64 -> F32 cast honors offset views directly; no
                            // raw F64 materialization copy first.
                            self.to_dtype(layout, DType::F32)?
                        } else {
                            self.materialize_to_f32(layout)?
                        };
                        f32.to_dtype(&layout_c, dtype)
                    } else {
                        self.run_emulated_cast(layout, dtype)
                    }
                }
            }
        };
        match gpu {
            Ok(out) => Ok(out),
            Err(err) => Err(err),
        }
    }
    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
            if layout.dims().len() > 4 {
                let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                return src.unary_impl::<B>(&src_l);
            }
            // Packed-u16 f16 unary (decode -> f32 op -> exact RNE encode), one
            // pass, no f32 hub.
            let body = f16_unary_body(B::NAME)?;
            let shader = if matches!(B::NAME, "gelu_erf" | "erf") {
                cached_shader_source(13, B::NAME, DType::F16, || {
                    Ok(f16_unary_wgsl_with(ERF_WGSL_HELPERS, &body))
                })?
            } else {
                cached_shader_source(13, B::NAME, DType::F16, || Ok(f16_unary_wgsl(&body)))?
            };
            let count = layout.shape().elem_count();
            return self.run_unary_like_work(
                layout,
                &shader,
                count.div_ceil(2) as u32,
                "candle-wgpu-unary-f16",
            );
        }
        if self.dtype == DType::F16 && matches!(B::NAME, "erf" | "recip") {
            let src_f32 = self.materialize_to_f32(layout)?;
            let src_l = if layout.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(layout))
            } else {
                Layout::contiguous(layout.shape())
            };
            let out_f32 = src_f32.unary_impl::<B>(&src_l)?;
            return out_f32.to_dtype(&src_l, DType::F16);
        }
        if self.dtype == DType::F64 {
            // Exact CPU fallback: WGSL f64 transcendentals/erf are not portable
            // across SPIR-V drivers, and an F32 hub silently loses precision.
            let cpu = self.to_cpu_storage()?;
            let out_cpu = cpu.unary_impl::<B>(layout)?;
            return self.device.storage_from_cpu_storage(&out_cpu);
        }
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            if self.dtype == DType::BF16 {
                return match self
                    .bf16_unary_via_f32(layout, |src, src_l| src.unary_impl::<B>(src_l))
                {
                    Ok(out) => Ok(out),
                    Err(err) => Err(err),
                };
            }
            if self.dtype == DType::F8E4M3 {
                return match self
                    .f8e4m3_unary_via_f32(layout, |src, src_l| src.unary_impl::<B>(src_l))
                {
                    Ok(out) => Ok(out),
                    Err(err) => Err(err),
                };
            }
            if matches!(self.dtype, DType::I16 | DType::I32) {
                if layout.dims().len() > 4 {
                    let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
                    return src.run_int_unary(&src_l, B::NAME, "candle-wgpu-int-unary");
                }
                return self.run_int_unary(layout, B::NAME, "candle-wgpu-int-unary");
            }
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "op").bt());
        }
        if layout.dims().len() > 4 {
            let (src, src_l) = self.materialize_rank_gt4_compact(layout)?;
            return src.unary_impl::<B>(&src_l);
        }
        let use_imm = self
            .device
            .inner
            .features
            .contains(wgpu::Features::IMMEDIATES);
        let shader = if use_imm {
            unary_shader_immediate(B::NAME, self.dtype)?
        } else {
            unary_shader(B::NAME, self.dtype)?
        };
        self.run_unary_like(layout, &shader, "candle-wgpu-unary")
    }
    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        if self.dtype == DType::F64 {
            if rhs.dtype != DType::F64 {
                return Err(Error::UnsupportedDTypeForOp(self.dtype, "op").bt());
            }
            self.device
                .same_device(&rhs.device)
                .then_some(())
                .ok_or_else(|| {
                    Error::DeviceMismatchBinaryOp {
                        lhs: self.device.location(),
                        rhs: rhs.device.location(),
                        op: B::NAME,
                    }
                    .bt()
                })?;
            if lhs_layout.dims().len() > 4 || rhs_layout.dims().len() > 4 {
                let (lhs, lhs_l) = if lhs_layout.dims().len() > 4 {
                    self.materialize_rank_gt4_compact(lhs_layout)?
                } else {
                    self.materialize_contiguous(lhs_layout)?
                };
                let (rhs, rhs_l) = if rhs_layout.dims().len() > 4 {
                    rhs.materialize_rank_gt4_compact(rhs_layout)?
                } else {
                    rhs.materialize_contiguous(rhs_layout)?
                };
                return lhs.binary_impl::<B>(&rhs, &lhs_l, &rhs_l);
            }
            let native_ok = wgpu_shader_f64_enabled(&self.device)
                && matches!(B::NAME, "add" | "sub" | "mul" | "div");
            if !native_ok {
                // Native f64 transcendentals/min-max are not portable across
                // SPIR-V drivers; run the exact CPU op on the full backing
                // storage (layout-aware, no F32 precision loss).
                let lhs_cpu = self.to_cpu_storage()?;
                let rhs_cpu = rhs.to_cpu_storage()?;
                let out_cpu = lhs_cpu.binary_impl::<B>(&rhs_cpu, lhs_layout, rhs_layout)?;
                return self.device.storage_from_cpu_storage(&out_cpu);
            }
            let (lhs_dims, lhs_strides) = dims4(lhs_layout)?;
            let (rhs_dims, rhs_strides) = dims4(rhs_layout)?;
            let count = lhs_layout.shape().elem_count();
            let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
            let params = BinaryParams {
                ne: count.try_into()?,
                offset_src0: lhs_layout.start_offset().try_into()?,
                offset_src1: rhs_layout.start_offset().try_into()?,
                offset_dst: 0,
                stride_src0_0: lhs_strides[0],
                stride_src0_1: lhs_strides[1],
                stride_src0_2: lhs_strides[2],
                stride_src0_3: lhs_strides[3],
                stride_src1_0: rhs_strides[0],
                stride_src1_1: rhs_strides[1],
                stride_src1_2: rhs_strides[2],
                stride_src1_3: rhs_strides[3],
                a_ne0: lhs_dims[0],
                a_ne1: lhs_dims[1],
                a_ne2: lhs_dims[2],
                b_ne0: rhs_dims[0],
                b_ne1: rhs_dims[1],
                b_ne2: rhs_dims[2],
                b_ne3: rhs_dims[3],
                _pad0: 0,
            };
            let param_bytes = any_as_bytes(&params);
            let contig = lhs_layout.is_contiguous()
                && rhs_layout.is_contiguous()
                && lhs_layout.dims() == rhs_layout.dims();
            let use_imm = self
                .device
                .inner
                .features
                .contains(wgpu::Features::IMMEDIATES)
                && (param_bytes.len() as u32) <= self.device.inner.limits.max_immediate_size;
            let cache_key = format!("{}_{}_{}", B::NAME, contig, use_imm);
            let base_shader = cached_shader_source(14, &cache_key, DType::F64, || {
                let base = f64_binary_wgsl(B::NAME, contig)?;
                if use_imm {
                    Ok(rewrite_params_to_immediate(&base))
                } else {
                    Ok(base)
                }
            })?;
            let work_items: u32 = count.try_into()?;
            let label = "candle-wgpu-binary-f64";
            if use_imm {
                let imm_size = (param_bytes.len() as u32).next_multiple_of(4).max(16);
                let entries = [
                    storage_entry(0, false),
                    storage_entry(1, false),
                    storage_entry(2, false),
                ];
                let bindings = [
                    buffer_binding(0, &self.buffer),
                    buffer_binding(1, &rhs.buffer),
                    buffer_binding(2, &dst.buffer),
                ];
                self.device.run_compute_linear_immediates(
                    &base_shader,
                    &entries,
                    &bindings,
                    work_items,
                    param_bytes,
                    imm_size,
                    label,
                )?;
                return Ok(dst);
            }
            let slot = self.device.inner.uniform_dyn_slot;
            let param_buffer = self.device.uniform_dyn_buffer()?;
            let entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
                uniform_entry_dyn(3, slot),
            ];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &rhs.buffer),
                buffer_binding(2, &dst.buffer),
                uniform_binding_dyn(3, &param_buffer, slot)?,
            ];
            self.device.run_compute_linear_deferred_uniform(
                &base_shader,
                &entries,
                &bindings,
                work_items,
                param_bytes,
                label,
            )?;
            return Ok(dst);
        }
        if self.dtype == DType::F8E4M3 {
            return match self.f8e4m3_binary_via_f32(
                rhs,
                lhs_layout,
                rhs_layout,
                |lhs, rhs, lhs_l, rhs_l| lhs.binary_impl::<B>(rhs, lhs_l, rhs_l),
            ) {
                Ok(out) => Ok(out),
                Err(err) => Err(err),
            };
        }
        if !matches!(
            self.dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I16
                | DType::I32
                | DType::I64
        ) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "op").bt());
        }
        if self.dtype == DType::BF16 && rhs.dtype != DType::BF16 {
            return match self.bf16_binary_via_f32(
                rhs,
                lhs_layout,
                rhs_layout,
                |lhs, rhs, lhs_l, rhs_l| lhs.binary_impl::<B>(rhs, lhs_l, rhs_l),
            ) {
                Ok(out) => Ok(out),
                Err(err) => Err(err),
            };
        }
        if rhs.dtype != self.dtype {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "op").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op: B::NAME,
                }
                .bt()
            })?;
        if lhs_layout.dims().len() > 4 || rhs_layout.dims().len() > 4 {
            let (lhs, lhs_l) = if lhs_layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(lhs_layout)?
            } else {
                self.materialize_contiguous(lhs_layout)?
            };
            let (rhs, rhs_l) = if rhs_layout.dims().len() > 4 {
                rhs.materialize_rank_gt4_compact(rhs_layout)?
            } else {
                rhs.materialize_contiguous(rhs_layout)?
            };
            return lhs.binary_impl::<B>(&rhs, &lhs_l, &rhs_l);
        }
        let (lhs_dims, lhs_strides) = dims4(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();

        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
        let params = BinaryParams {
            ne: count.try_into()?,
            offset_src0: lhs_layout.start_offset().try_into()?,
            offset_src1: rhs_layout.start_offset().try_into()?,
            offset_dst: 0,
            stride_src0_0: lhs_strides[0],
            stride_src0_1: lhs_strides[1],
            stride_src0_2: lhs_strides[2],
            stride_src0_3: lhs_strides[3],
            stride_src1_0: rhs_strides[0],
            stride_src1_1: rhs_strides[1],
            stride_src1_2: rhs_strides[2],
            stride_src1_3: rhs_strides[3],
            a_ne0: lhs_dims[0],
            a_ne1: lhs_dims[1],
            a_ne2: lhs_dims[2],
            b_ne0: rhs_dims[0],
            b_ne1: rhs_dims[1],
            b_ne2: rhs_dims[2],
            b_ne3: rhs_dims[3],
            _pad0: 0,
        };
        let f16_packed = self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device);
        let work_items = match self.dtype {
            DType::U8 => count.div_ceil(4),
            DType::BF16 | DType::I16 => count.div_ceil(2),
            DType::F16 if f16_packed => count.div_ceil(2),
            _ => count,
        };
        let param_bytes = any_as_bytes(&params);
        // Contiguous same-shape: CONTIG shader skips broadcast index math.
        let contig = !f16_packed
            && matches!(self.dtype, DType::F32 | DType::F16)
            && matches!(B::NAME, "add" | "sub" | "mul" | "div")
            && lhs_layout.is_contiguous()
            && rhs_layout.is_contiguous()
            && lhs_layout.dims() == rhs_layout.dims();
        // Prefer IMMEDIATES for binary params when available. Dyn-uniform ring
        // reuse previously required a host readback fence after every binary
        // (18× CUDA on mul_1024 batch). Immediates carry params per-dispatch
        // and avoid that ring race without GPU→CPU compute readback.
        let use_imm = self
            .device
            .inner
            .features
            .contains(wgpu::Features::IMMEDIATES)
            && (param_bytes.len() as u32) <= self.device.inner.limits.max_immediate_size;
        let base_shader = if f16_packed {
            f16_binary_shader(B::NAME, use_imm)?
        } else if use_imm {
            binary_shader_ex_immediate(B::NAME, self.dtype, contig)?
        } else {
            binary_shader_ex(B::NAME, self.dtype, contig)?
        };
        let label = if contig {
            "candle-wgpu-binary-contig"
        } else {
            "candle-wgpu-binary"
        };
        if use_imm {
            let imm_shader = &base_shader;
            let imm_size = (param_bytes.len() as u32).next_multiple_of(4).max(16);
            let entries = [
                storage_entry(0, false),
                storage_entry(1, false),
                storage_entry(2, false),
            ];
            let bindings = [
                buffer_binding(0, &self.buffer),
                buffer_binding(1, &rhs.buffer),
                buffer_binding(2, &dst.buffer),
            ];
            self.device.run_compute_linear_immediates(
                imm_shader,
                &entries,
                &bindings,
                work_items as u32,
                param_bytes,
                imm_size,
                label,
            )?;
            return Ok(dst);
        }
        // Fallback: dyn-uniform ring. Must not overwrite the slot before the GPU
        // finishes — use deferred write path (same as unary) instead of eager
        // write + host readback fence.
        let slot = self.device.inner.uniform_dyn_slot;
        let param_buffer = self.device.uniform_dyn_buffer()?;
        let entries = [
            storage_entry(0, false),
            storage_entry(1, false),
            storage_entry(2, false),
            uniform_entry_dyn(3, slot),
        ];
        let bindings = [
            buffer_binding(0, &self.buffer),
            buffer_binding(1, &rhs.buffer),
            buffer_binding(2, &dst.buffer),
            uniform_binding_dyn(3, &param_buffer, slot)?,
        ];
        self.device.run_compute_linear_deferred_uniform(
            &base_shader,
            &entries,
            &bindings,
            work_items as u32,
            param_bytes,
            label,
        )?;
        Ok(dst)
    }
    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        // F16 without shader-f16 uses the packed-u16 kernel (raw half-word
        // select); no f32 hub.
        self.run_where_u8_cond(layout, t, t_l, f, f_l)
    }
    fn conv1d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "wgpu conv1d",
            |input, input_l, kernel, kernel_l| {
                input.run_conv1d_f32(input_l, kernel, kernel_l, params)
            },
        )
    }
    fn conv_transpose1d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        self.run_conv_transpose1d_f32(layout, kernel, kernel_l, params)
    }
    fn conv2d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        // Native conv2d shader: F32 always; F16 with SHADER_F16; BF16 via
        // packed-u32 bit-twiddling (no f16 dependency). Everything else
        // (incl. F16 on adapters without SHADER_F16) falls back to the f32
        // hub below (GPUEmulated).
        let native = matches!(self.dtype, DType::F32 | DType::BF16)
            || (self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device));
        if native && kernel.dtype == self.dtype {
            return self.run_conv2d_f32(layout, kernel, kernel_l, params);
        }
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "wgpu conv2d",
            |input, input_l, kernel, kernel_l| {
                input.run_conv2d_f32(input_l, kernel, kernel_l, params)
            },
        )
    }
    fn conv_transpose2d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        let native_f16 = self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device);
        if self.dtype == DType::F16 && !native_f16 {
            // Adapter lacks SHADER_F16: run the same gather kernel through the
            // f32 hub (no host ids/mask tables, no f16 shader dependency).
            let out_shape = Shape::from(params.out_dims());
            return self.cuda_parity_conv_via_f32(
                layout,
                kernel,
                kernel_l,
                &out_shape,
                "wgpu conv_transpose2d",
                |input, input_l, kernel, kernel_l| {
                    input
                        .run_conv_transpose2d_gather(input_l, kernel, kernel_l, params)?
                        .ok_or_else(|| {
                            Error::Msg("wgpu conv_transpose2d gather unsupported".into()).bt()
                        })
                },
            );
        }
        if let Some(out) = self.run_conv_transpose2d_gather(layout, kernel, kernel_l, params)? {
            return Ok(out);
        }
        self.run_conv_transpose2d_f32(layout, kernel, kernel_l, params)
    }
    fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![
            b,
            c,
            (h - kernel_size.0) / stride.0 + 1,
            (w - kernel_size.1) / stride.1 + 1,
        ]);
        // Native F16/BF16 avg-pool avoids the F32 hub round-trip
        // (double dtype conversion + extra allocations). F16 without
        // shader-f16 falls back to the F32 hub, matching the other f16 ops.
        let f16_native = self.dtype == DType::F16
            && self
                .device
                .inner
                .features
                .contains(wgpu::Features::SHADER_F16);
        if self.dtype == DType::BF16 || f16_native {
            return self.run_pool2d_native(
                layout,
                &out_shape,
                kernel_size,
                stride,
                false,
                "wgpu avg_pool2d",
            );
        }
        if self.dtype == DType::F32 {
            // F32 uses the native pool shader too. The im2col-based F32 path
            // (run_pool2d_im2col_f32) builds a col workspace whose size is
            // (b*c)*out_h*out_w*k but lets the im2col shader fill only
            // K*out_h*out_w*width elements, so when b*c > width (yolo SPPF
            // [1,256,h,w]) the workspace is mostly UNINITIALIZED and the
            // reduction reads garbage -> corrupted + nondeterministic pooling.
            // run_pool2d_native strides the input directly (offset_src +
            // explicit dims4 strides) and never depends on width vs b*c.
            return self.run_pool2d_native(
                layout,
                &out_shape,
                kernel_size,
                stride,
                false,
                "wgpu avg_pool2d",
            );
        }
        self.gpu_resident_via_f32(layout, &out_shape, "wgpu avg_pool2d", |src, src_l| {
            src.run_pool2d_im2col_f32(src_l, kernel_size, stride, false)
        })
    }
    fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![
            b,
            c,
            (h - kernel_size.0) / stride.0 + 1,
            (w - kernel_size.1) / stride.1 + 1,
        ]);
        // Native F16/BF16 max-pool avoids the F32 hub round-trip. F16 without
        // shader-f16 falls back to the F32 hub.
        let f16_native = self.dtype == DType::F16
            && self
                .device
                .inner
                .features
                .contains(wgpu::Features::SHADER_F16);
        if self.dtype == DType::BF16 || f16_native {
            return self.run_pool2d_native(
                layout,
                &out_shape,
                kernel_size,
                stride,
                true,
                "wgpu max_pool2d",
            );
        }
        if self.dtype == DType::F32 {
            // F32 uses the native pool shader: the im2col path corrupts when
            // b*c > width (see the avg_pool2d comment). Direct windowed
            // pooling via offset_src + dims4 strides is correct for all shapes.
            return self.run_pool2d_native(
                layout,
                &out_shape,
                kernel_size,
                stride,
                true,
                "wgpu max_pool2d",
            );
        }
        self.gpu_resident_via_f32(layout, &out_shape, "wgpu max_pool2d", |src, src_l| {
            src.run_pool2d_im2col_f32(src_l, kernel_size, stride, true)
        })
    }
    fn upsample_nearest1d(&self, layout: &Layout, out_l: usize) -> Result<Self> {
        match self.dtype {
            // F32 keeps the exact matmul path.
            DType::F32 => self.run_upsample_nearest1d_f32(layout, out_l),
            // Native F16/BF16 gather; F16 on devices without shader-f16 falls
            // back to the F32 hub so parity is preserved everywhere.
            DType::F16 if !wgpu_shader_f16_enabled(&self.device) => {
                let (b, c, _l) = layout.shape().dims3()?;
                let out_shape = Shape::from(vec![b, c, out_l]);
                self.gpu_resident_via_f32(
                    layout,
                    &out_shape,
                    "wgpu upsample_nearest1d",
                    |src, src_l| src.run_upsample_nearest1d_f32(src_l, out_l),
                )
            }
            DType::F16 | DType::BF16 => self.run_upsample_nearest1d_native(layout, out_l),
            other => Err(Error::UnsupportedDTypeForOp(other, "wgpu upsample_nearest1d").bt()),
        }
    }
    fn upsample_nearest2d(&self, layout: &Layout, out_h: usize, out_w: usize) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        match self.dtype {
            // F32 always keeps the exact matmul path; F16 without shader-f16 also
            // routes through the F32 hub so parity is preserved everywhere.
            DType::F32 | DType::F16 => {
                if self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device) {
                    self.run_upsample_nearest2d_native(layout, out_h, out_w)
                } else {
                    self.gpu_resident_via_f32(
                        layout,
                        &out_shape,
                        "wgpu upsample_nearest2d",
                        |src, src_l| {
                            src.run_upsample2d_f32(
                                src_l,
                                out_h,
                                out_w,
                                nearest_interp_weights(h, out_h),
                                nearest_interp_weights(w, out_w),
                            )
                        },
                    )
                }
            }
            DType::BF16 => self.run_upsample_nearest2d_native(layout, out_h, out_w),
            other => Err(Error::UnsupportedDTypeForOp(other, "wgpu upsample_nearest2d").bt()),
        }
    }
    fn upsample_bilinear2d(
        &self,
        layout: &Layout,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        match self.dtype {
            // F32 always keeps the exact matmul path; F16 without shader-f16 also
            // routes through the F32 hub so parity is preserved everywhere.
            DType::F32 | DType::F16 => {
                if self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device) {
                    self.run_upsample_bilinear2d_native(
                        layout,
                        out_h,
                        out_w,
                        align_corners,
                        scale_h,
                        scale_w,
                    )
                } else {
                    self.gpu_resident_via_f32(
                        layout,
                        &out_shape,
                        "wgpu upsample_bilinear2d",
                        |src, src_l| {
                            src.run_upsample2d_f32(
                                src_l,
                                out_h,
                                out_w,
                                bilinear_interp_weights(h, out_h, align_corners, scale_h),
                                bilinear_interp_weights(w, out_w, align_corners, scale_w),
                            )
                        },
                    )
                }
            }
            DType::BF16 => self.run_upsample_bilinear2d_native(
                layout,
                out_h,
                out_w,
                align_corners,
                scale_h,
                scale_w,
            ),
            other => Err(Error::UnsupportedDTypeForOp(other, "wgpu upsample_bilinear2d").bt()),
        }
    }
    fn gather(&self, src_l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let rank = src_l.dims().len();
        if dim + 1 == rank {
            return self.run_gather_last_dim_f32(ids, src_l, ids_l);
        }
        if rank == 0 {
            crate::bail!("wgpu gather requires rank >= 1");
        }
        let mut perm: Vec<usize> = (0..rank).filter(|&d| d != dim).collect();
        perm.push(dim);
        let mut inv_perm = vec![0usize; rank];
        for (idx, &src_dim) in perm.iter().enumerate() {
            inv_perm[src_dim] = idx;
        }
        let permute_and_gather = |storage: &Self, layout: &Layout| -> Result<(Self, Layout)> {
            let permuted_l = layout.permute(&perm)?;
            let mut compact = unsafe {
                storage
                    .device
                    .alloc_uninit(permuted_l.shape(), storage.dtype)?
            };
            storage.copy_strided_src(&mut compact, 0, &permuted_l)?;
            Ok((compact, Layout::contiguous(permuted_l.shape())))
        };
        let (self_p, self_pl) = permute_and_gather(self, src_l)?;
        let (ids_p, ids_pl) = permute_and_gather(ids, ids_l)?;
        let out = self_p.run_gather_last_dim_f32(&ids_p, &self_pl, &ids_pl)?;
        let out_l = Layout::contiguous(ids_pl.shape()).permute(&inv_perm)?;
        let mut result = unsafe { self.device.alloc_uninit(out_l.shape(), out.dtype)? };
        out.copy_strided_src(&mut result, 0, &out_l)?;
        Ok(result)
    }
    fn scatter_set(
        &mut self,
        dst_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let rank = dst_l.dims().len();
        if dim + 1 == rank {
            return self.run_scatter_set_last_dim_f32(dst_l, ids, ids_l, src, src_l);
        }
        let mut perm: Vec<usize> = (0..rank).filter(|&d| d != dim).collect();
        perm.push(dim);
        let mut inv_perm = vec![0usize; rank];
        for (idx, &src_dim) in perm.iter().enumerate() {
            inv_perm[src_dim] = idx;
        }
        let permute_contiguous = |storage: &Self, layout: &Layout| -> Result<(Self, Layout)> {
            let permuted_l = layout.permute(&perm)?;
            let mut compact = unsafe {
                storage
                    .device
                    .alloc_uninit(permuted_l.shape(), storage.dtype)?
            };
            storage.copy_strided_src(&mut compact, 0, &permuted_l)?;
            Ok((compact, Layout::contiguous(permuted_l.shape())))
        };
        let dst_perm_l = dst_l.permute(&perm)?;
        let mut dst_p = unsafe { self.device.alloc_uninit(dst_perm_l.shape(), self.dtype)? };
        self.copy_strided_src(&mut dst_p, 0, &dst_perm_l)?;
        let (ids_p, ids_pl) = permute_contiguous(ids, ids_l)?;
        let (src_p, src_pl) = permute_contiguous(src, src_l)?;
        let dst_pl = Layout::contiguous(dst_perm_l.shape());
        dst_p.run_scatter_set_last_dim_f32(&dst_pl, &ids_p, &ids_pl, &src_p, &src_pl)?;
        let inv_l = dst_pl.permute(&inv_perm)?;
        dst_p.copy_strided_src(self, dst_l.start_offset(), &inv_l)?;
        Ok(())
    }
    fn scatter_add_set(
        &mut self,
        dst_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        let rank = dst_l.dims().len();
        if dim + 1 == rank {
            return self.run_scatter_add_last_dim_f32(dst_l, ids, ids_l, src, src_l);
        }
        let mut perm: Vec<usize> = (0..rank).filter(|&d| d != dim).collect();
        perm.push(dim);
        let mut inv_perm = vec![0usize; rank];
        for (idx, &src_dim) in perm.iter().enumerate() {
            inv_perm[src_dim] = idx;
        }
        let permute_contiguous = |storage: &Self, layout: &Layout| -> Result<(Self, Layout)> {
            let permuted_l = layout.permute(&perm)?;
            let mut compact = unsafe {
                storage
                    .device
                    .alloc_uninit(permuted_l.shape(), storage.dtype)?
            };
            storage.copy_strided_src(&mut compact, 0, &permuted_l)?;
            Ok((compact, Layout::contiguous(permuted_l.shape())))
        };
        let dst_perm_l = dst_l.permute(&perm)?;
        let mut dst_p = unsafe { self.device.alloc_uninit(dst_perm_l.shape(), self.dtype)? };
        self.copy_strided_src(&mut dst_p, 0, &dst_perm_l)?;
        let (ids_p, ids_pl) = permute_contiguous(ids, ids_l)?;
        let (src_p, src_pl) = permute_contiguous(src, src_l)?;
        let dst_pl = Layout::contiguous(dst_perm_l.shape());
        dst_p.run_scatter_add_last_dim_f32(&dst_pl, &ids_p, &ids_pl, &src_p, &src_pl)?;
        let inv_l = dst_pl.permute(&inv_perm)?;
        dst_p.copy_strided_src(self, dst_l.start_offset(), &inv_l)?;
        Ok(())
    }
    fn index_select(&self, ids: &Self, src_l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        self.run_index_select_f32(ids, src_l, ids_l, dim)
    }
    fn index_add(
        &self,
        dst_l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        if dim + 1 == dst_l.dims().len() {
            // `try_clone(dst_l)` materialises a compact (offset 0, contiguous)
            // buffer holding the view's values. The scatter must therefore use
            // that compact layout, not the original view layout (A24: an
            // offset/non-contiguous dst view previously read past the clone and
            // wrote outside its bounds).
            let out_l = Layout::contiguous(dst_l.shape().clone());
            let mut out = self.try_clone(dst_l)?;
            out.run_scatter_add_last_dim_f32(&out_l, ids, ids_l, src, src_l)?;
            return Ok(out);
        }
        let rank = dst_l.dims().len();
        let mut perm: Vec<usize> = (0..rank).filter(|&d| d != dim).collect();
        perm.push(dim);
        let mut inv_perm = vec![0usize; rank];
        for (idx, &src_dim) in perm.iter().enumerate() {
            inv_perm[src_dim] = idx;
        }
        let permute_contiguous = |storage: &Self, layout: &Layout| -> Result<(Self, Layout)> {
            let permuted_l = layout.permute(&perm)?;
            let mut compact = unsafe {
                storage
                    .device
                    .alloc_uninit(permuted_l.shape(), storage.dtype)?
            };
            storage.copy_strided_src(&mut compact, 0, &permuted_l)?;
            Ok((compact, Layout::contiguous(permuted_l.shape())))
        };
        let dst_perm_l = dst_l.permute(&perm)?;
        let mut dst_p = unsafe { self.device.alloc_uninit(dst_perm_l.shape(), self.dtype)? };
        self.copy_strided_src(&mut dst_p, 0, &dst_perm_l)?;
        // 1-D index tensors index the moved dim; do not apply rank-N permute to ids.
        let (ids_p, ids_pl) = if ids_l.dims().len() == 1 {
            ids.materialize_contiguous(ids_l)?
        } else {
            permute_contiguous(ids, ids_l)?
        };
        let (src_p, src_pl) = permute_contiguous(src, src_l)?;
        let dst_pl = Layout::contiguous(dst_perm_l.shape());
        dst_p.run_scatter_add_last_dim_f32(&dst_pl, &ids_p, &ids_pl, &src_p, &src_pl)?;
        let inv_l = dst_pl.permute(&inv_perm)?;
        // `try_clone(dst_l)` returns a compact buffer; write the permuted-back
        // result at offset 0 of that compact buffer (not at the view's original
        // start_offset, which would overrun the clone for offset views).
        let mut out = self.try_clone(dst_l)?;
        dst_p.copy_strided_src(&mut out, 0, &inv_l)?;
        Ok(out)
    }
    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.run_matmul_f32(rhs, bmnk, lhs_l, rhs_l)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        wgpu_cpu_profile_bump(&WGPU_CPU_PROFILE_COPIES);
        if self.dtype != dst.dtype {
            crate::bail!(
                "copy with inconsistent dtypes {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        if !src_l.is_contiguous() {
            if src_l.dims().len() > 4 {
                // wgpu copy/compute shaders index a fixed 4D grid (see dims4), so a
                // rank-5+ strided/offset source (video VAE latents [B,C,T,H,W], cat
                // along a non-zeroth dim) cannot be copied in one dispatch. Decompose
                // the leading dims into a batch of rank-3 slices: each slice keeps the
                // trailing 3 dims' strides and start offset, and lands in the
                // flat-contiguous destination region at dst_offset + p*tail_len.
                let rank = src_l.dims().len();
                let tail_shape = Shape::from(&src_l.dims()[rank - 3..]);
                let tail_len = tail_shape.elem_count();
                let tail_stride = src_l.stride()[rank - 3..].to_vec();
                let prefix: usize = src_l.dims()[..rank - 3].iter().product();
                for p in 0..prefix {
                    let off = Self::compact_rank_gt4_start_offset(src_l, p);
                    let slice_layout = Layout::new(tail_shape.clone(), tail_stride.clone(), off);
                    self.copy_strided_src(dst, dst_offset + p * tail_len, &slice_layout)?;
                }
                return Ok(());
            }
            if src_l.dims().len() > 4
                && dst_offset == 0
                && dst.count == src_l.shape().elem_count()
                && matches!(
                    self.dtype,
                    DType::F32
                        | DType::F16
                        | DType::BF16
                        | DType::U8
                        | DType::U32
                        | DType::I16
                        | DType::I64
                )
            {
                let (materialized, _) = self.materialize_rank_gt4_compact(src_l)?;
                *dst = materialized;
                return Ok(());
            }
            if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
                // Raw-bit strided copy into the same-dtype destination: no
                // `enable f16` shader and no F32 round-trip. Calling
                // `materialize_to_f32` here recursed through
                // `copy_strided_src` with the same non-contiguous layout
                // until the stack overflowed (W15).
                return self.run_emulated_strided_copy_into(src_l, dst, dst_offset);
            }
            match self.dtype {
                DType::F32 | DType::F16 | DType::U32 | DType::I32 => {
                    let shader = copy_shader(self.dtype, self.dtype)?;
                    match self.run_copy_into(src_l, dst, dst_offset, &shader) {
                        Ok(()) => return Ok(()),
                        Err(err) => return Err(err),
                    }
                }
                DType::BF16 | DType::U8 | DType::I16 | DType::I64 | DType::F64 => {
                    match self.run_emulated_strided_copy_into(src_l, dst, dst_offset) {
                        Ok(()) => return Ok(()),
                        Err(err) => return Err(err),
                    }
                }
                _ => {
                    return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu copy_strided").bt());
                }
            }
        }
        let elem_size = self.dtype.size_in_bytes();
        if elem_size == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu copy").bt());
        }
        let src_offset = src_l.start_offset() * elem_size;
        let size = src_l.shape().elem_count() * elem_size;
        let dst_byte_offset = dst_offset * elem_size;
        if !src_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            || !dst_byte_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
        {
            if self.dtype == DType::F16 && !wgpu_shader_f16_enabled(&self.device) {
                return self.run_emulated_strided_copy_into(src_l, dst, dst_offset);
            }
            return match self.dtype {
                DType::F32 | DType::F16 | DType::U32 | DType::I32 => {
                    let shader = copy_shader(self.dtype, self.dtype)?;
                    self.run_copy_into(src_l, dst, dst_offset, &shader)
                }
                DType::BF16 | DType::U8 | DType::I16 | DType::I64 | DType::F64 => {
                    self.run_emulated_strided_copy_into(src_l, dst, dst_offset)
                }
                _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu copy_strided").bt()),
            };
        }
        self.device.record_buffer_copy(
            &self.buffer,
            src_offset as u64,
            &dst.buffer,
            dst_byte_offset as u64,
            size as u64,
        )?;
        Ok(())
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if self.dtype != dst.dtype {
            crate::bail!(
                "copy2d with inconsistent dtypes {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        let elem_size = self.dtype.size_in_bytes();
        if elem_size == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "wgpu copy2d").bt());
        }
        // Fast path: one strided gather dispatch instead of `d1` separate
        // `copy_buffer_to_buffer` commands. wgpu command recording/validation
        // costs ~2us per command, which dominates `cat` along a non-zeroth dim
        // (a 256-row cat was paying 512 recorded copies per call). The copy
        // shader takes the row strides from the params, so the same gather
        // covers both contiguous and row-strided sources.
        let d1_gather = d1 >= 8
            && d2 > 0
            && (matches!(self.dtype, DType::F32 | DType::U32 | DType::I32)
                || (self.dtype == DType::F16 && wgpu_shader_f16_enabled(&self.device)));
        if d1_gather {
            let src_layout = Layout::new(Shape::from((d1, d2)), vec![src_stride1, 1], src_offset);
            let dst_strides = [1u32, dst_stride1.try_into()?, 0, 0];
            let shader = copy_shader(self.dtype, self.dtype)?;
            match self.run_copy_into_with_dst_strides(
                &src_layout,
                dst,
                dst_offset,
                Some(dst_strides),
                &shader,
            ) {
                Ok(()) => return Ok(()),
                Err(err) => {
                    // Unsupported shapes (u32 overflow on huge dims) fall back
                    // to the command path below.
                    tracing::debug!("wgpu copy2d gather fallback: {err}");
                }
            }
        }
        self.device.ensure_active_batch()?;
        // copy_buffer_to_buffer requires the src/dst offsets and the size to be
        // multiples of COPY_BUFFER_ALIGNMENT (4). The byte size is d2 * elem_size:
        // for 1-byte dtypes (U8 masks padded by slice_assign/pad_with_zeros cats)
        // this is the raw element count, so odd mask lengths (e.g. 94/114 bytes)
        // emit unaligned commands that wgpu VALIDATES AND DROPS, silently
        // corrupting cat/slice_assign results with stale recycled buffer bytes.
        // Row i1 lands at (offset + i1*stride) * elem_size, so the row STRIDES
        // must be checked too: a dim-1 cat of U8 (16,20)+(16,94) has 4-aligned
        // row bytes (20) but an unaligned destination row stride (114), so row
        // 1 landed at byte offset 114 (OmniVoice stage0 slice_assign pad).
        // Mirror the guard copy_strided_src already has: route the whole call
        // through per-row copy_strided_src, which keeps aligned rows on the fast
        // record_buffer_copy path and sends unaligned rows through the existing
        // copy/emulated shader fallback for every dtype.
        let row_bytes = d2 * elem_size;
        let aligned = row_bytes.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            && (src_offset * elem_size).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            && (dst_offset * elem_size).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            && (src_stride1 * elem_size).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
            && (dst_stride1 * elem_size).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize);
        if !aligned {
            if self.dtype == DType::U8 {
                // 1-byte dtypes cannot use the per-row copy_strided_src fallback:
                // its emulated u8 copy is word-granular and rejects sub-word
                // offsets. Use the dedicated byte-exact shader instead.
                return self.run_u8_unaligned_copy2d(
                    dst,
                    d1,
                    d2,
                    src_stride1,
                    dst_stride1,
                    src_offset,
                    dst_offset,
                );
            }
            let row_shape = Shape::from(d2);
            for i1 in 0..d1 {
                let src_l = Layout::new(row_shape.clone(), vec![1], src_offset + i1 * src_stride1);
                self.copy_strided_src(dst, dst_offset + i1 * dst_stride1, &src_l)?;
            }
            return Ok(());
        }
        {
            let mut slot = self
                .device
                .inner
                .active_batch
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let batch = slot
                .as_mut()
                .ok_or_else(|| Error::msg("wgpu active batch missing after ensure"))?;
            // Encode any pending computes first so these copies observe them.
            WgpuDevice::encode_pending_dispatches(&self.device, batch);
            for i1 in 0..d1 {
                let src = (i1 * src_stride1 + src_offset) * elem_size;
                let dst_off = (i1 * dst_stride1 + dst_offset) * elem_size;
                batch.encoder.copy_buffer_to_buffer(
                    &self.buffer,
                    src as u64,
                    &dst.buffer,
                    dst_off as u64,
                    (d2 * elem_size) as u64,
                );
            }
            WgpuDevice::retain_buffers_into(batch, vec![self.buffer.clone(), dst.buffer.clone()]);
            batch.copy_count += 1;
        }
        Ok(())
    }

    fn const_set(&mut self, scalar: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        match (self.dtype, scalar) {
            (DType::F32, crate::scalar::Scalar::F32(value)) if layout.dims().len() <= 4 => {
                return self.run_fill_inplace(layout, value);
            }
            (DType::F16, crate::scalar::Scalar::F16(value)) if layout.dims().len() <= 4 => {
                if !self
                    .device
                    .inner
                    .features
                    .contains(wgpu::Features::SHADER_F16)
                {
                    let value = scalar_raw_words(scalar, self.dtype, "wgpu const_set")?;
                    return self.run_raw_fill_inplace(layout, value);
                }
                return self.run_fill_inplace(layout, value.to_f32());
            }
            _ => {}
        }
        let scalar = scalar_raw_words(scalar, self.dtype, "wgpu const_set")?;
        self.run_raw_fill_inplace(layout, scalar)
    }
}

/// Optional wgpu features enabled when the adapter exposes them.
/// Never force `SHADER_F64` — browsers often lack it and wgpu panics if a
/// required feature is missing from the adapter.
fn wgpu_required_features(adapter_features: wgpu::Features) -> wgpu::Features {
    #[cfg(target_arch = "wasm32")]
    {
        // Portable WebGPU (browser): only advertise features that generic WGSL
        // paths need. Native-oriented bits (SUBGROUP / IMMEDIATES / cooperative
        // matrix) are validated on Vulkan/DX12/Metal desktop; enabling them in
        // Chrome/Firefox has selected incorrect fast paths and produced wrong
        // Whisper logits (CPU OK, desktop wgpu OK, wasm wgpu garbage).
        // `SHADER_F16` stays — several embedded shaders declare `enable f16`.
        let _ = adapter_features;
        return adapter_features & wgpu::Features::SHADER_F16;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let optional = wgpu::Features::SHADER_F16
            | wgpu::Features::SUBGROUP
            | wgpu::Features::SUBGROUP_BARRIER
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
            | wgpu::Features::IMMEDIATES
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::SHADER_F64;
        adapter_features & optional
    }
}

/// wgpu-hal's sub-allocation block range for device buffers.
///
/// The old fixed 2 MiB hint (wgpu-hal clamps it to 4 MiB..4 MiB) made every
/// buffer above 4 MiB take a dedicated `vkAllocateMemory`; a multi-GiB
/// checkpoint is thousands of device-memory objects (`maxMemoryAllocationCount`
/// is 4096 on several drivers). Use a VRAM-scaled growing block range instead:
/// `min_block = clamp(vram_hint / 512, 4 MiB, 32 MiB)` (RX 570 8 GiB -> 16 MiB,
/// RTX 3060 12 GiB -> 24 MiB) so small/medium tensors suballocate from the
/// first block, and `max_block = clamp(vram_hint / 128, 64 MiB, 256 MiB)`
/// (RX 570 -> 64 MiB, RTX 3060 -> 96 MiB) for the doubling growth cap.
/// Buffers up to the current block size share a block; only larger ones get
/// dedicated allocations. `CANDLE_WGPU_BLOCK_BYTES=N` overrides with a fixed
/// block size; `CANDLE_WGPU_BLOCK_BYTES=0` restores the old `MemoryUsage`
/// policy.
fn wgpu_memory_hints(limits: &wgpu::Limits) -> wgpu::MemoryHints {
    if let Ok(raw) = std::env::var("CANDLE_WGPU_BLOCK_BYTES") {
        if let Ok(bytes) = raw.parse::<u64>() {
            if bytes > 0 {
                return wgpu::MemoryHints::Manual {
                    suballocated_device_memory_block_size: bytes..bytes.saturating_add(1),
                };
            }
            return wgpu::MemoryHints::MemoryUsage;
        }
    }
    let vram = wgpu_vram_hint_bytes(limits);
    let align = |bytes: u64| bytes & !(4 * WGPU_MIB - 1);
    let min_block = align((vram / 512).clamp(4 * WGPU_MIB, 32 * WGPU_MIB));
    let max_block = align((vram / 128).clamp(64 * WGPU_MIB, 256 * WGPU_MIB)).max(min_block);
    wgpu::MemoryHints::Manual {
        suballocated_device_memory_block_size: min_block..max_block,
    }
}

/// Percent-of-budget thresholds for wgpu's D3D12/Vulkan memory-budget checks
/// (VK_EXT_memory_budget / DXGI budget). Both checks are disabled by default:
/// on RX 570 the driver reports a budget well below the usable 8 GiB heap
/// (shared with the desktop) so a 95-99% creation threshold caused premature
/// OOM, and on RTX 3060 the 98% device-loss check falsely invalidated the
/// device during a ~200 MiB linear forward. Opt in with
/// `CANDLE_WGPU_BUDGET_CREATE_PCT` / `CANDLE_WGPU_BUDGET_LOSS_PCT`
/// (1..=100; `0` or unset disables that check).
fn wgpu_memory_budget_thresholds() -> wgpu::MemoryBudgetThresholds {
    fn pct(name: &str) -> Option<u8> {
        match wgpu_env_u64(name) {
            Some(0) | None => None,
            Some(v) => Some(v.min(100) as u8),
        }
    }
    wgpu::MemoryBudgetThresholds {
        for_resource_creation: pct("CANDLE_WGPU_BUDGET_CREATE_PCT"),
        for_device_loss: pct("CANDLE_WGPU_BUDGET_LOSS_PCT"),
    }
}

#[cfg(test)]
mod wgpu_required_features_tests {
    use super::wgpu_required_features;

    #[test]
    fn wgpu_required_features_never_adds_unsupported_f64() {
        let without_f64 = wgpu::Features::SHADER_F16;
        let req = wgpu_required_features(without_f64);
        assert!(!req.contains(wgpu::Features::SHADER_F64));
        assert!(req.contains(wgpu::Features::SHADER_F16));
    }
}

fn wgpu_install_runtime_handlers(
    device: &wgpu::Device,
    runtime_error: &Arc<Mutex<Option<String>>>,
    device_lost: &Arc<AtomicBool>,
) {
    let err_slot = Arc::clone(runtime_error);
    // Bound stderr output: a runaway loop (W15) otherwise prints tens of
    // thousands of identical lines. Keep the first N and report the suppressed
    // count on device loss (and once when the cap is reached).
    const MAX_UNCAPTURED_ERROR_PRINTS: usize = 20;
    let printed_errors = Arc::new(AtomicUsize::new(0));
    let printed_errors_cb = Arc::clone(&printed_errors);
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        let msg = format!("wgpu uncaptured error: {error}");
        // Keep the FIRST error: later uncaptured errors are almost always
        // symptoms of the first one (e.g. a bind group created against an
        // invalid buffer), and the tail overwrite made the root cause
        // invisible. Log the first occurrences immediately so the root cause
        // is on record even if it is never drained.
        let count = printed_errors_cb.fetch_add(1, Ordering::Relaxed);
        if count < MAX_UNCAPTURED_ERROR_PRINTS {
            eprintln!("[candle-wgpu] uncaptured error: {msg}");
        } else if count == MAX_UNCAPTURED_ERROR_PRINTS {
            eprintln!(
                "[candle-wgpu] uncaptured error limit ({MAX_UNCAPTURED_ERROR_PRINTS}) reached; suppressing further messages"
            );
        }
        if let Ok(mut guard) = err_slot.lock() {
            if guard.is_none() {
                *guard = Some(msg);
            }
        }
    }));
    let err_slot = Arc::clone(runtime_error);
    let lost_flag = Arc::clone(device_lost);
    device.set_device_lost_callback(move |reason, message| {
        lost_flag.store(true, Ordering::SeqCst);
        let total = printed_errors.load(Ordering::Relaxed);
        if total > MAX_UNCAPTURED_ERROR_PRINTS {
            eprintln!(
                "[candle-wgpu] {} uncaptured errors suppressed",
                total - MAX_UNCAPTURED_ERROR_PRINTS
            );
        }
        let msg = format!("wgpu device lost ({reason:?}): {message}");
        if let Ok(mut guard) = err_slot.lock() {
            *guard = Some(msg);
        }
    });
}

fn wgpu_finish_device(
    ordinal: usize,
    adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    required_features: wgpu::Features,
    adapter_limits: wgpu::Limits,
) -> WgpuDevice {
    let runtime_error = Arc::new(Mutex::new(None));
    let device_lost = Arc::new(AtomicBool::new(false));
    wgpu_install_runtime_handlers(&device, &runtime_error, &device_lost);
    // Cache env once — env::var on every matmul was measurable host cost.
    // OPT-IN: the coop GEMM executes f16 tensor-core MMA (10-bit mantissa on
    // f32 inputs) — ~1e-3 relative error, far above the fp32-accumulation
    // tolerance of plain DType::F32 matmul (backend_smoke shape sweep).
    // Default off so DType::F32 keeps exact-fp32 semantics; callers that
    // accept the tradeoff set CANDLE_WGPU_COOP_MATMUL=1 (measured 1.9–2.5×
    // on attention/linear shapes). Mirrors the vulkan
    // CANDLE_VULKAN_F32_UNALIGNED_COOPMAT opt-in.
    let coop_matmul_enabled = std::env::var("CANDLE_WGPU_COOP_MATMUL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    WGPU_GPU_PROFILE_ENABLED.store(
        std::env::var("CANDLE_WGPU_GPU_PROFILE")
            .map(|v| v != "0")
            .unwrap_or(false),
        std::sync::atomic::Ordering::Relaxed,
    );
    // WebGPU requires dynamic uniform offsets multiple of this alignment.
    let uniform_dyn_slot = u64::from(adapter_limits.min_uniform_buffer_offset_alignment).max(256);
    let mem_budgets = WgpuMemoryBudgets::for_limits(&adapter_limits);
    if std::env::var_os("CANDLE_WGPU_MEMORY_TRACE").is_some() {
        eprintln!("[candle-wgpu] memory budgets: {}", mem_budgets.summary());
    }
    WgpuDevice {
        inner: Arc::new(WgpuInner {
            ordinal,
            adapter_name: adapter_info.name,
            adapter_backend: format!("{:?}", adapter_info.backend),
            adapter_driver: adapter_info.driver,
            adapter_driver_info: adapter_info.driver_info,
            adapter_pci_bus_id: adapter_info.device_pci_bus_id,
            device,
            queue,
            features: required_features,
            limits: adapter_limits,
            coop_matmul_enabled,
            mem_budgets,
            gpu_profile: std::sync::Mutex::new(None),
            runtime_error,
            device_lost,
            seed_value: RwLock::new(299_792_458),
            pipeline_cache: Mutex::new(HashMap::new()),
            buffer_registry: Mutex::new(HashMap::new()),
            buffer_registry_prune_tick: std::sync::atomic::AtomicU64::new(0),
            buffer_oid_next: std::sync::atomic::AtomicU64::new(1),
            storage_buffer_pool: Mutex::new(HashMap::new()),
            storage_buffer_pool_bytes: std::sync::atomic::AtomicU64::new(0),
            storage_pool_pending: Mutex::new(Vec::new()),
            storage_pool_pending_bytes: std::sync::atomic::AtomicU64::new(0),
            pending_submissions: Mutex::new(Vec::new()),
            pending_submissions_bytes: std::sync::atomic::AtomicU64::new(0),
            active_batch: Mutex::new(None),
            uniform_ring: Mutex::new((Vec::new(), 0)),
            uniform_params_cache: Mutex::new(WgpuUniformParamsCache::default()),
            uniform_dyn: Mutex::new(None),
            uniform_dyn_cursor: AtomicUsize::new(0),
            uniform_dyn_slot,
            hot_rings: Mutex::new(WgpuHotRings::default()),
            readback_staging: Mutex::new(Vec::new()),
            retain_seen: Mutex::new(HashSet::new()),
            elem_bg_cache: Mutex::new(HashMap::new()),
            elem_bg_tick: std::sync::atomic::AtomicU64::new(0),
            elem_bg_hits: std::sync::atomic::AtomicU64::new(0),
            elem_bg_misses: std::sync::atomic::AtomicU64::new(0),
        }),
    }
}

async fn wgpu_device_from_adapter(ordinal: usize, adapter: wgpu::Adapter) -> Result<WgpuDevice> {
    let adapter_info = adapter.get_info();
    let adapter_features = adapter.features();
    let adapter_limits = adapter.limits();
    // Request optional accelerate features when the adapter exposes them.
    // EXPERIMENTAL_COOPERATIVE_MATRIX enables tensor-core 8x8 f32 MMA on
    // Vulkan (NVIDIA/AMD) for dense GEMM warptile paths. SHADER_F64 is
    // capability-gated (never forced).
    let mut required_features = wgpu_required_features(adapter_features);
    // SAFETY: cooperative matrix is experimental; we only enable it when
    // the adapter advertises EXPERIMENTAL_COOPERATIVE_MATRIX and fall back
    // to software warptile otherwise. Report bugs to gfx-rs/wgpu if hit.
    let experimental_features =
        if required_features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
    // IMMEDIATES (push constants): BinaryContigParams=16 B, UnaryParams=48 B.
    // Adapter may report max_immediate_size=0 until we request a non-zero
    // limit with the feature bit — try 128, fall back without immediates.
    let mut required_limits = adapter_limits.clone();
    let want_immediates = required_features.contains(wgpu::Features::IMMEDIATES);
    if want_immediates {
        let cap = if adapter_limits.max_immediate_size > 0 {
            adapter_limits.max_immediate_size.min(256)
        } else {
            128
        };
        required_limits.max_immediate_size = cap.max(16);
    }
    let (device, queue) = match adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("candle-wgpu"),
            required_features,
            required_limits: required_limits.clone(),
            experimental_features,
            // Favor smaller gpu-allocator device blocks (MemoryUsage => 8-64
            // MiB vs Performance => 128-256 MiB), with a VRAM-scaled growth
            // cap so medium tensors share blocks instead of each taking a
            // dedicated allocation. See `wgpu_memory_hints`.
            memory_hints: wgpu_memory_hints(&adapter_limits),
            ..Default::default()
        })
        .await
    {
        Ok(dq) => dq,
        Err(e) if want_immediates => {
            // Retry without IMMEDIATES (some drivers reject the limit).
            required_features.remove(wgpu::Features::IMMEDIATES);
            required_limits.max_immediate_size = 0;
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("candle-wgpu"),
                    required_features,
                    required_limits: required_limits.clone(),
                    experimental_features,
                    memory_hints: wgpu_memory_hints(&adapter_limits),
                    ..Default::default()
                })
                .await
                .map_err(|e2| {
                    Error::wrap(format!(
                        "wgpu request_device failed (immediates retry also failed): {e}; {e2}"
                    ))
                })?
        }
        Err(e) => return Err(Error::wrap(e)),
    };
    Ok(wgpu_finish_device(
        ordinal,
        adapter_info,
        device,
        queue,
        required_features,
        required_limits,
    ))
}

#[cfg(target_arch = "wasm32")]
async fn wgpu_new_async_wasm(ordinal: usize) -> Result<WgpuDevice> {
    if ordinal != 0 {
        crate::bail!("wasm WebGPU exposes a single adapter; ordinal must be 0, got {ordinal}");
    }
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::BROWSER_WEBGPU;
    instance_desc.memory_budget_thresholds = wgpu_memory_budget_thresholds();
    let instance = wgpu::Instance::new(instance_desc);
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })
        .await
        .map_err(|e| Error::wrap(format!("wgpu request_adapter failed: {e}")))?;
    wgpu_device_from_adapter(ordinal, adapter).await
}

#[cfg(not(target_arch = "wasm32"))]
fn wgpu_select_native_adapter(ordinal: usize) -> Result<wgpu::Adapter> {
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.memory_budget_thresholds = wgpu_memory_budget_thresholds();
    // Prefer native Vulkan under wgpu when available — DX12 compute has
    // historically shown higher dispatch/overhead for our GEMM kernels on
    // NVIDIA Windows. Fall back to all backends if Vulkan is unavailable.
    let backend_pref = std::env::var("CANDLE_WGPU_BACKENDS")
        .ok()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "vulkan,primary".into());
    instance_desc.backends = if backend_pref.contains("all") {
        wgpu::Backends::all()
    } else if backend_pref.contains("dx12") && !backend_pref.contains("vulkan") {
        wgpu::Backends::DX12
    } else if backend_pref.contains("vulkan") && !backend_pref.contains("dx12") {
        wgpu::Backends::VULKAN
    } else {
        // Default: try Vulkan first by restricting enumeration order later;
        // keep all backends so we can fall back.
        wgpu::Backends::all()
    };
    let backends = instance_desc.backends;
    let instance = wgpu::Instance::new(instance_desc);
    let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() && backends != wgpu::Backends::all() {
        // Fallback if preferred backend had no adapters.
        let mut fallback = wgpu::InstanceDescriptor::new_without_display_handle();
        fallback.backends = wgpu::Backends::all();
        fallback.memory_budget_thresholds = wgpu_memory_budget_thresholds();
        let fb_backends = fallback.backends;
        let fb_instance = wgpu::Instance::new(fallback);
        adapters = pollster::block_on(fb_instance.enumerate_adapters(fb_backends));
    }
    if adapters.is_empty() {
        crate::bail!("no wgpu adapters found")
    }
    // Stable rank: discrete GPUs first, then integrated, then virtual/other,
    // CPU last; within a class prefer Vulkan over DX12/GL (A28). Rust's
    // `sort_by_key` is stable, so two discrete Vulkan adapters (e.g. RX 570 +
    // RTX 3060 on the review machine) keep their enumeration order and
    // ordinal 0 is unchanged there, while a hybrid laptop no longer selects
    // an integrated GPU merely because it enumerated first.
    let device_rank = |t: wgpu::DeviceType| -> u8 {
        match t {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Cpu => 4,
            wgpu::DeviceType::Other => 3,
        }
    };
    adapters.sort_by_key(|a| {
        let info = a.get_info();
        let backend_rank = match info.backend {
            wgpu::Backend::Vulkan => 0u8,
            wgpu::Backend::Metal => 1,
            wgpu::Backend::Dx12 => 2,
            wgpu::Backend::Gl => 3,
            _ => 4,
        };
        (device_rank(info.device_type), backend_rank)
    });
    let requested_name = std::env::var("CANDLE_WGPU_ADAPTER_NAME")
        .ok()
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty());
    let selected_index = if let Some(requested_name) = requested_name {
        let requested_name = requested_name.to_ascii_lowercase();
        adapters
            .iter()
            .position(|adapter| {
                adapter
                    .get_info()
                    .name
                    .to_ascii_lowercase()
                    .contains(&requested_name)
            })
            .ok_or_else(|| {
                Error::msg(format!(
                    "no wgpu adapter matching CANDLE_WGPU_ADAPTER_NAME={requested_name:?}"
                ))
            })?
    } else {
        let mut preferred = adapters
            .iter()
            .enumerate()
            .filter(|(_, adapter)| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
            .map(|(index, _)| index);
        preferred
            .nth(ordinal)
            .or_else(|| {
                adapters
                    .iter()
                    .position(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
            })
            .unwrap_or(ordinal.min(adapters.len() - 1))
    };
    Ok(adapters.swap_remove(selected_index))
}

/// Same rationale as the vulkan test serial slot: all tests share the cached
/// adapter/device and the submission pipeline assumes single-threaded
/// driving; serialize whole tests via the thread-local lock (each libtest
/// test owns one thread).
#[cfg(test)]
fn wgpu_acquire_test_serial_slot() {
    use std::cell::RefCell;
    use std::sync::{Mutex, MutexGuard, OnceLock};
    static SERIAL: OnceLock<Mutex<()>> = OnceLock::new();
    thread_local! {
        static HELD: RefCell<Option<MutexGuard<'static, ()>>> =
            const { RefCell::new(None) };
    }
    HELD.with(|held| {
        if held.borrow().is_none() {
            let guard = SERIAL
                .get_or_init(|| Mutex::new(()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *held.borrow_mut() = Some(guard);
        }
    });
}

impl BackendDevice for WgpuDevice {
    type Storage = WgpuStorage;

    fn new(ordinal: usize) -> Result<Self> {
        #[cfg(test)]
        wgpu_acquire_test_serial_slot();
        #[cfg(target_arch = "wasm32")]
        {
            let _ = ordinal;
            crate::bail!(
                "WgpuDevice::new is unavailable on wasm32; use WgpuDevice::new_async / Device::new_wgpu_async"
            )
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let adapter = wgpu_select_native_adapter(ordinal)?;
            pollster::block_on(wgpu_device_from_adapter(ordinal, adapter))
        }
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Wgpu {
            gpu_id: self.inner.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.elem_count();
        let size = byte_len(dtype, count, "wgpu zeros")?;
        // wgpu can't allocate 0-byte buffers; use a 1-byte dummy for empty shapes.
        let alloc_size = size.max(1);
        let buffer = self
            .register_buffer(self.create_zeroed_storage_buffer(alloc_size, "candle-wgpu-zeros"));
        Ok(WgpuStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
            lifecycle: Arc::new(()),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        wgpu_cpu_profile_bump(&WGPU_CPU_PROFILE_ALLOCS);
        let count = shape.elem_count();
        let size = byte_len(dtype, count, "wgpu alloc_uninit")?;
        // wgpu can't allocate 0-byte buffers; use a 1-byte dummy for empty shapes.
        let alloc_size = size.max(1);
        if alloc_size >= 256 * 1024 * 1024 && std::env::var_os("CANDLE_DEBUG_LARGE_ALLOC").is_some()
        {
            eprintln!(
                "[candle-wgpu] large alloc_uninit: shape={shape:?} dtype={dtype:?} count={count} bytes={alloc_size}"
            );
            let bt = std::backtrace::Backtrace::force_capture();
            eprintln!("{bt}");
        }
        // 1024² f32 = 4 MiB — common matmul dst size. Waiting here forced a
        // full GPU stall on every GEMM. Only submit for truly large buffers
        // (see `wgpu_large_alloc_flush_bytes`), and only if there is work.
        let large_alloc = wgpu_large_alloc_flush_bytes();
        if large_alloc > 0 && alloc_size >= large_alloc {
            let flushed = self.flush_active_batch("large_alloc")?;
            // Poll-only, never `wait_indefinitely` here. A blocking drain on every
            // >=16MiB alloc serializes decode: llama allocates ~80 such buffers per
            // token (32MiB KV/scratch), each forcing a full CPU-GPU round-trip.
            // Backpressure instead comes from the 32-in-flight cap inside
            // `flush_active_batch`; recycling is lazy via the pool.
            let _ = flushed;
            self.cleanup_pending_submissions(false)?;
            self.prune_buffer_registry();
            // Promote buffers reclaimed from the completed submissions above
            // into the free size-class pool so the large allocation we are
            // about to make (and the rest of this forward pass) reuses them
            // instead of carving a fresh device block. Without this, a single
            // SD-512 f32 UNet forward that never calls `synchronize()` keeps
            // asking gpu-allocator for a new block per conv/groupnorm/attention
            // scratch buffer and OOMs at ~8.6 GB even though the computation
            // only needs ~1-2 GB of scratch.
            // On wasm32, none of the submissions above may actually have
            // completed (PollType::Poll can't confirm on WebGPU), so do NOT
            // promote possibly in-flight buffers into the free pool here — that
            // reuse is what causes garbage output. Only `synchronize_async` /
            // async readback (confirmed-drain points) promote on wasm32.
            #[cfg(not(target_arch = "wasm32"))]
            self.flush_storage_pool_pending();
        }
        let buffer = self.register_buffer_arc(
            self.create_storage_buffer_arc(alloc_size, "candle-wgpu-alloc-uninit"),
        );
        Ok(WgpuStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
            lifecycle: Arc::new(()),
        })
    }

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        if data.is_empty() {
            return self.storage_from_cpu_storage(&T::to_cpu_storage(data));
        }
        // Upload straight from the caller's slice: building an owned CpuStorage
        // first would add a full-size host copy of the data per upload.
        let bytes = typed_as_bytes(data);
        let buffer = self
            .register_buffer_arc(self.create_storage_buffer_arc(bytes.len(), "candle-wgpu-upload"));
        self.write_storage_bytes(&buffer, bytes)?;
        Ok(WgpuStorage {
            buffer,
            device: self.clone(),
            count: data.len(),
            dtype: T::DTYPE,
            lifecycle: Arc::new(()),
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        let (dtype, count, bytes) = cpu_storage_to_bytes(storage)?;
        let buffer = self
            .register_buffer_arc(self.create_storage_buffer_arc(bytes.len(), "candle-wgpu-upload"));
        // Chunk large uploads (same 1 MiB cadence as create_zeroed_storage_buffer /
        // llama.cpp WebGPU WriteBuffer care). Browsers can mishandle a single
        // multi‑100MB writeBuffer from wasm.
        self.write_storage_bytes(&buffer, bytes)?;
        Ok(WgpuStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
            lifecycle: Arc::new(()),
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        // `queue.write_buffer` always copies host bytes into wgpu's staging
        // allocation, so consuming the owned Vec cannot avoid that mandatory
        // upload copy; `storage_from_cpu_storage` already reads it in place
        // (no intermediate clone or `CpuStorage` reconstruction). Keep the
        // owned variant as a thin forwarding call.
        self.storage_from_cpu_storage(&storage)
    }

    fn rand_uniform(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<Self::Storage> {
        self.rand_uniform_gpu(shape, dtype, min, max)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        self.rand_normal_gpu(shape, dtype, mean, std)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        let mut guard = self
            .inner
            .seed_value
            .write()
            .map_err(|_| Error::msg("wgpu seed lock poisoned"))?;
        *guard = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        let guard = self
            .inner
            .seed_value
            .read()
            .map_err(|_| Error::msg("wgpu seed lock poisoned"))?;
        Ok(*guard)
    }

    fn synchronize(&self) -> Result<()> {
        self.flush_active_batch("synchronize")?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            // `Queue::write_buffer` keeps bytes in wgpu's pending-write staging
            // until the next real submit. A caller that synchronizes after a
            // long weight upload (with no dispatches queued) would otherwise
            // leave the whole checkpoint in host staging and poll a queue that
            // never retires it. An empty submit flushes those pending writes.
            self.inner.queue.submit(std::iter::empty());
        }
        #[cfg(target_arch = "wasm32")]
        {
            // `PollType::Wait` / `wait_indefinitely` are no-ops or deadlock-prone on
            // WebGPU. Non-blocking poll only; callers that need a host-visible
            // completion must use async readback (`read_buffer_async`).
            self.cleanup_pending_submissions(false)?;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cleanup_pending_submissions(true)?;
            // Rewind hot rings; keep elem_bg_cache so (src, dst_i) pairs hit.
            self.reset_hot_rings_if_idle();
            // Safe to reuse non-hot recycled buffers only after GPU drain.
            self.flush_storage_pool_pending();
        }
        #[cfg(target_arch = "wasm32")]
        {
            // On WebGPU, blocking `poll(PollType::Wait)` is a no-op, so the
            // non-blocking poll above cannot confirm completion. Do NOT rewind
            // hot rings or promote `storage_pool_pending` here: those buffers
            // may still be referenced by in-flight dispatches, and reusing them
            // is the garbage-output/VRAM-balloon bug. Callers that need a
            // host-visible drain must await [`Self::synchronize_async`].
        }
        if std::env::var_os("CANDLE_DEBUG_ELEM_BG").is_some() {
            let h = self
                .inner
                .elem_bg_hits
                .load(std::sync::atomic::Ordering::Relaxed);
            let m = self
                .inner
                .elem_bg_misses
                .load(std::sync::atomic::Ordering::Relaxed);
            eprintln!("candle-wgpu elem_bg hits={h} misses={m}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod compute_2d_self_check {
    use super::{compute_2d_workgroups, wgpu_shader_cache_key, WGPU_DISPATCH_WG_CAP};

    #[test]
    fn both_axes_within_limit() {
        for (total, reported_max) in [
            (1u32, 65535),
            (65535, 65535),
            (65536, 65535),
            (65536, 65536),
            (262_144, 65535),
            (1_048_576, 65536),
        ] {
            let (x, y) = compute_2d_workgroups(total, reported_max);
            assert!(
                x <= WGPU_DISPATCH_WG_CAP && y <= WGPU_DISPATCH_WG_CAP,
                "total={total} reported_max={reported_max} -> ({x},{y})"
            );
            assert!(
                x.saturating_mul(y) >= total.max(1),
                "total={total} reported_max={reported_max} -> ({x},{y})"
            );
        }
    }

    /// Shaders that DIFFER only in their interior must not collide on the
    /// pipeline-cache key. The previous implementation hashed only a 128-byte
    /// head/mid/tail sample for shaders > 512 bytes, so two length-identical
    /// shaders with identical samples shared one key and a dispatch could reuse
    /// a pipeline compiled for a DIFFERENT shader (mis-compiled quantized
    /// matmuls on wgpu — the whole-model divergence fixed by full-content hash).
    #[test]
    fn shader_cache_key_full_content() {
        // Same length, same sampled regions by construction: only the marker byte
        // in shader B differs from shader A (see below).
        let a: String = format!(
            "{:064}\nconst distinct = 0u; // {}\n{:>04096}",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        );
        let b: String = format!(
            "{:064}\nconst distinct = 1u; // {}\n{:>04096}",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        );
        assert_eq!(a.len(), b.len());
        let (ha, la) = wgpu_shader_cache_key(&a);
        let (hb, lb) = wgpu_shader_cache_key(&b);
        assert_eq!(la, lb);
        assert_ne!(
            ha, hb,
            "distinct shader contents must not collide on cache key"
        );
    }
}

#[cfg(test)]
mod wgpu_matmul_tests {
    use crate::test_utils::{compare_f32_slices, diff_tolerance};
    use crate::{DType, Device, Tensor};

    fn wgpu_device() -> Device {
        Device::new_wgpu(0).expect("wgpu device")
    }

    fn gen_f32(shape: &[usize], seed: u64) -> Vec<f32> {
        let n: usize = shape.iter().product();
        (0..n)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed);
                let v = ((x >> 33) as i32 as f32) / 1.0e9;
                v * 3.0 - 1.5
            })
            .collect()
    }

    /// Differential matmul check vs a CPU reference that matches the native
    /// kernel semantics: inputs rounded through the target dtype, f32
    /// accumulation, output rounded back to the target dtype.
    fn check_matmul(dtype: DType, m: usize, k: usize, n: usize, non_contig: bool) {
        let dev = wgpu_device();
        let a32 = gen_f32(&[m, k], 42);
        let b32 = gen_f32(&[k, n], 137);

        // CPU reference: round inputs through target dtype, f32 matmul, round out.
        let a_cpu = Tensor::from_vec(a32.clone(), (m, k), &Device::Cpu).unwrap();
        let b_cpu = Tensor::from_vec(b32.clone(), (k, n), &Device::Cpu).unwrap();
        let a_ref = a_cpu.to_dtype(dtype).unwrap().to_dtype(DType::F32).unwrap();
        let b_ref = b_cpu.to_dtype(dtype).unwrap().to_dtype(DType::F32).unwrap();
        let ref_t = a_ref.matmul(&b_ref).unwrap();
        let ref_t = ref_t.to_dtype(dtype).unwrap().to_dtype(DType::F32).unwrap();
        let ref_v: Vec<f32> = ref_t.flatten_all().unwrap().to_vec1().unwrap();

        // GPU: native-dtype inputs into matmul.
        let a = Tensor::from_vec(a32.clone(), (m, k), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let b = Tensor::from_vec(b32.clone(), (k, n), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let (a, b) = if non_contig {
            // non-contiguous strided views with original dims (mirrors matmul_tests).
            let a = a.t().unwrap().contiguous().unwrap().t().unwrap();
            let b = b.t().unwrap().contiguous().unwrap().t().unwrap();
            assert!(!a.is_contiguous() && !b.is_contiguous());
            (a, b)
        } else {
            (a, b)
        };
        let c = a.matmul(&b).expect("wgpu matmul");
        assert_eq!(c.dtype(), dtype, "output dtype must stay {dtype:?}");
        let c_v: Vec<f32> = c
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let (max_abs, max_rel, _ulp, first_bad) = compare_f32_slices(&c_v, &ref_v);
        let (atol, rtol) = diff_tolerance(dtype);
        assert!(
            max_abs <= atol || max_rel <= rtol,
            "matmul {dtype:?} {m}x{k}x{n} non_contig={non_contig} out of tol: \
             abs={max_abs:.2e} rel={max_rel:.2e} tol_abs={atol:.2e} tol_rel={rtol:.2e}\
             first={:?} gpu={} cpu={}",
            first_bad.map(|i| (c_v.get(i), ref_v.get(i))),
            first_bad.map(|i| c_v[i]).unwrap_or(f32::NAN),
            first_bad.map(|i| ref_v[i]).unwrap_or(f32::NAN),
        );
    }

    #[test]
    fn wgpu_matmul_f16_native_square() {
        check_matmul(DType::F16, 64, 64, 64, false);
    }

    #[test]
    fn wgpu_matmul_bf16_native_square() {
        check_matmul(DType::BF16, 64, 64, 64, false);
    }

    #[test]
    fn wgpu_matmul_f16_native_rect() {
        check_matmul(DType::F16, 128, 256, 96, false);
    }

    #[test]
    fn wgpu_matmul_bf16_native_rect() {
        check_matmul(DType::BF16, 128, 256, 96, false);
    }

    #[test]
    fn wgpu_matmul_f16_native_noncontig() {
        check_matmul(DType::F16, 64, 64, 64, true);
    }

    #[test]
    fn wgpu_matmul_bf16_native_noncontig() {
        check_matmul(DType::BF16, 64, 64, 64, true);
    }

    /// m == 1 rank-2 F32 decode projections (whisper lm_head [1,k]@[k,n] and
    /// per-token qkv): these MUST route to the dedicated `run_m1_gemv` kernel
    /// rather than the naive tiled generic GEMM. A correct result on the exact
    /// m==1, rank==2, contiguous shape proves the broadened guard neither
    /// mis-routes nor corrupts; the shape is what the old F16-only guard dropped
    /// into the generic GEMM. Differential vs CPU (round inputs through F32).
    #[test]
    fn wgpu_matmul_f32_m1_rank2_gemv() {
        check_matmul(DType::F32, 1, 256, 128, false);
        check_matmul(DType::F32, 1, 384, 51864, false);
    }

    /// Perf probe: median wall time for F16/BF16 1024³ matmul over N iters.
    /// Forces a GPU sync each iter by reading the dst back to CPU.
    /// Not meant to assert; prints a timing line for the swarm perf report.
    #[test]
    fn wgpu_matmul_native_timing_probe() {
        let dev = wgpu_device();
        let n = 1024usize;
        let iters = 20usize;
        let warmup = 5usize;
        let a32 = gen_f32(&[n, n], 1);
        let b32 = gen_f32(&[n, n], 2);
        for dtype in [DType::F16, DType::BF16] {
            let a = Tensor::from_vec(a32.clone(), (n, n), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let b = Tensor::from_vec(b32.clone(), (n, n), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            for _ in 0..warmup {
                let _c = a.matmul(&b).unwrap();
                let _ = _c
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                let c = a.matmul(&b).unwrap();
                let _ = c
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let median = times[iters / 2];
            eprintln!("[perf] wgpu matmul {dtype:?} {n}x{n}x{n} native median={median:.3} ms (all={times:?})");
        }
    }
}

#[cfg(test)]
mod wgpu_f8e4m3_tests {
    use super::*;
    use crate::backend::{BackendDevice, BackendStorage};
    use crate::{CpuStorage, DType, Error, Layout, Result, Shape};
    use float8::F8E4M3 as f8e4m3;

    fn wgpu_device() -> Option<WgpuDevice> {
        match crate::Device::new_wgpu(0) {
            Ok(crate::Device::Wgpu(dev)) => Some(dev),
            Ok(_) => {
                eprintln!("skipping wgpu_f8e4m3: unexpected device variant");
                None
            }
            Err(e) => {
                eprintln!("skipping wgpu_f8e4m3: {e}");
                None
            }
        }
    }

    fn upload_f8e4m3(dev: &WgpuDevice, bits: &[u8]) -> Result<WgpuStorage> {
        let v: Vec<f8e4m3> = bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        dev.storage_from_cpu_storage(&CpuStorage::F8E4M3(v))
    }

    fn download_f32(storage: &WgpuStorage) -> Result<Vec<f32>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F32(v) => Ok(v),
            other => Err(Error::Msg(format!("expected F32, got {:?}", other)).bt()),
        }
    }

    fn download_u8(storage: &WgpuStorage) -> Result<Vec<u8>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::U8(v) => Ok(v),
            other => Err(Error::Msg(format!("expected U8, got {:?}", other)).bt()),
        }
    }

    fn download_i32(storage: &WgpuStorage) -> Result<Vec<i32>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::I32(v) => Ok(v),
            other => Err(Error::Msg(format!("expected I32, got {:?}", other)).bt()),
        }
    }

    fn download_f64(storage: &WgpuStorage) -> Result<Vec<f64>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F64(v) => Ok(v),
            other => Err(Error::Msg(format!("expected F64, got {:?}", other)).bt()),
        }
    }

    fn download_f8(storage: &WgpuStorage) -> Result<Vec<u8>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F8E4M3(v) => Ok(v.iter().map(|f| f.to_bits()).collect()),
            other => Err(Error::Msg(format!("expected F8E4M3, got {:?}", other)).bt()),
        }
    }

    /// Round-trip f32 -> f8e4m3 -> f32 via GPU vs CPU float8 reference.
    #[test]
    fn wgpu_f8e4m3_convert_roundtrip_f32() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let n = 256usize;
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = (i as f32) * 0.7 - 5.0;
                x * x * 0.1
            })
            .collect();
        let shape = Shape::from(n);
        let src = dev.storage_from_slice(&data).unwrap();
        let layout = Layout::contiguous(shape);
        let f8 = src.to_dtype(&layout, DType::F8E4M3).unwrap();
        let round = f8.to_dtype(&layout, DType::F32).unwrap();
        let round_data = download_f32(&round).unwrap();
        assert_eq!(round_data.len(), n);
        for i in 0..n {
            let cpu_f8 = f8e4m3::from_f32(data[i]);
            let cpu_round = cpu_f8.to_f32();
            if cpu_round.is_nan() {
                assert!(round_data[i].is_nan(), "expected NaN at {i}");
            } else {
                assert_eq!(
                    round_data[i].to_bits(),
                    cpu_round.to_bits(),
                    "roundtrip at {i}"
                );
            }
        }
    }

    /// f8e4m3 -> f32 on crafted bit patterns: NaN, subnormal, +/-0, inf-max.
    #[test]
    fn wgpu_f8e4m3_convert_decode_special() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![
            0x00, 0x80, 0x7E, 0xFE, 0x7F, 0xFF, 0x01, 0x07, 0x38, 0x48, 0x7D,
        ];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let f32_storage = src.to_dtype(&layout, DType::F32).unwrap();
        let f32_data = download_f32(&f32_storage).unwrap();
        assert_eq!(f32_data.len(), bits.len());
        for i in 0..bits.len() {
            let cpu = f8e4m3::from_bits(bits[i]).to_f32();
            if cpu.is_nan() {
                assert!(f32_data[i].is_nan(), "expected NaN at {i}");
            } else {
                assert_eq!(f32_data[i].to_bits(), cpu.to_bits(), "decode at {i}");
            }
        }
    }

    /// f8e4m3 -> f16 via GPU vs CPU reference.
    #[test]
    fn wgpu_f8e4m3_convert_to_f16() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x00, 0x80, 0x38, 0x48, 0x7D, 0x01, 0x7F];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let f16_storage = src.to_dtype(&layout, DType::F16).unwrap();
        let f32_via_f16 = f16_storage.to_dtype(&layout, DType::F32).unwrap();
        let got = download_f32(&f32_via_f16).unwrap();
        for i in 0..bits.len() {
            let cpu: f32 = f8e4m3::from_bits(bits[i]).to_f16().to_f32_const();
            if cpu.is_nan() {
                assert!(got[i].is_nan(), "expected NaN at {i}");
            } else {
                assert_eq!(got[i].to_bits(), cpu.to_bits(), "f8->f16 at {i}");
            }
        }
    }

    /// f8e4m3 -> bf16 via GPU vs CPU reference.
    #[test]
    fn wgpu_f8e4m3_convert_to_bf16() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x00, 0x80, 0x38, 0x48, 0x7D, 0x01];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let bf16_storage = src.to_dtype(&layout, DType::BF16).unwrap();
        let f32_via_bf16 = bf16_storage.to_dtype(&layout, DType::F32).unwrap();
        let got = download_f32(&f32_via_bf16).unwrap();
        for i in 0..bits.len() {
            let cpu_f32 = f8e4m3::from_bits(bits[i]).to_f32();
            let cpu_bf16_bits = (cpu_f32.to_bits() >> 16) as u16;
            let cpu_rt = f32::from_bits((cpu_bf16_bits as u32) << 16);
            assert_eq!(
                got[i].to_bits(),
                cpu_rt.to_bits(),
                "f8->bf16 mismatch at {i}: bits=0x{:02X}",
                bits[i]
            );
        }
    }

    /// f8e4m3 -> u8 via GPU vs CPU.
    #[test]
    fn wgpu_f8e4m3_convert_to_u8() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x48, 0x00, 0x80, 0x3C];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let u8_storage = src.to_dtype(&layout, DType::U8).unwrap();
        let got = download_u8(&u8_storage).unwrap();
        for i in 0..bits.len() {
            let cpu_f32 = f8e4m3::from_bits(bits[i]).to_f32();
            let cpu_u8 = if cpu_f32.is_nan() || cpu_f32 <= 0.0 {
                0u8
            } else if cpu_f32 >= 255.0 {
                255u8
            } else {
                cpu_f32 as u8
            };
            assert_eq!(
                got[i], cpu_u8,
                "f8->u8 mismatch at {i}: bits=0x{:02X} gpu={} cpu={}",
                bits[i], got[i], cpu_u8
            );
        }
    }

    /// f8e4m3 -> i32 via GPU vs CPU.
    #[test]
    fn wgpu_f8e4m3_convert_to_i32() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x48, 0x00, 0xB8, 0x3C];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let i32_storage = src.to_dtype(&layout, DType::I32).unwrap();
        let got = download_i32(&i32_storage).unwrap();
        for i in 0..bits.len() {
            let cpu_f32 = f8e4m3::from_bits(bits[i]).to_f32();
            let cpu_i32 = if cpu_f32.is_nan() {
                0i32
            } else {
                cpu_f32 as i32
            };
            assert_eq!(
                got[i], cpu_i32,
                "f8->i32 mismatch at {i}: bits=0x{:02X}",
                bits[i]
            );
        }
    }

    /// f8e4m3 -> f64 via GPU vs CPU.
    #[test]
    fn wgpu_f8e4m3_convert_to_f64() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x48, 0x00, 0x80, 0x7F, 0x01, 0x7D];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let f64_storage = src.to_dtype(&layout, DType::F64).unwrap();
        let got = download_f64(&f64_storage).unwrap();
        // NaN policy: GPU decode yields canonical f32 NaN (like CUDA);
        // CPU reference preserves f16 payload bits — compare via is_nan.
        // Reference via to_f32().into(): float8::to_f64() (half const path)
        // overflows the stack in this test binary on Windows debug builds;
        // for all non-NaN fp8 values both paths are bit-identical.
        for i in 0..bits.len() {
            let cpu: f64 = f8e4m3::from_bits(bits[i]).to_f32().into();
            if cpu.is_nan() {
                assert!(got[i].is_nan(), "expected NaN at {i}");
            } else {
                assert_eq!(got[i].to_bits(), cpu.to_bits(), "mismatch at {i}");
            }
        }
    }

    /// f16 -> f8e4m3 -> f32 round-trip via GPU vs CPU.
    #[test]
    fn wgpu_f8e4m3_convert_from_f16() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let n = 128usize;
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x = (i as f32) * 0.5 - 16.0;
                x * 0.7
            })
            .collect();
        let shape = Shape::from(n);
        let src_f32 = dev.storage_from_slice(&data).unwrap();
        let layout = Layout::contiguous(shape.clone());
        let src_f16 = src_f32.to_dtype(&layout, DType::F16).unwrap();
        let f8 = src_f16.to_dtype(&layout, DType::F8E4M3).unwrap();
        let round = f8.to_dtype(&layout, DType::F32).unwrap();
        let round_data = download_f32(&round).unwrap();
        for i in 0..n {
            let cpu_f16 = half::f16::from_f32(data[i]);
            let cpu_f8 = f8e4m3::from_f32(cpu_f16.to_f32());
            let cpu_round = cpu_f8.to_f32();
            assert_eq!(
                round_data[i].to_bits(),
                cpu_round.to_bits(),
                "f16->f8->f32 mismatch at {i}"
            );
        }
    }

    /// u8 -> f8e4m3 -> f32 round-trip via GPU vs CPU.
    #[test]
    fn wgpu_f8e4m3_convert_from_u8() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let data: Vec<u8> = vec![0, 1, 5, 10, 100, 200, 255];
        let shape = Shape::from(data.len());
        let src = dev.storage_from_slice(&data).unwrap();
        let layout = Layout::contiguous(shape);
        let f8 = src.to_dtype(&layout, DType::F8E4M3).unwrap();
        let round = f8.to_dtype(&layout, DType::F32).unwrap();
        let round_data = download_f32(&round).unwrap();
        for i in 0..data.len() {
            let cpu_f8 = f8e4m3::from_f32(data[i] as f32);
            let cpu_round = cpu_f8.to_f32();
            assert_eq!(
                round_data[i].to_bits(),
                cpu_round.to_bits(),
                "u8->f8->f32 mismatch at {i}: u8={}",
                data[i]
            );
        }
    }

    /// f8e4m3 -> f8e4m3 copy (identity).
    #[test]
    fn wgpu_f8e4m3_convert_identity() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x00, 0x80, 0x38, 0x48, 0x7D, 0x7F, 0x01, 0x07];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let copy = src.to_dtype(&layout, DType::F8E4M3).unwrap();
        let got = download_f8(&copy).unwrap();
        assert_eq!(got, bits);
    }

    /// Unsupported pairs should error.
    #[test]
    fn wgpu_f8e4m3_convert_unsupported_u32() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x48, 0x00, 0x80];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let result = src.to_dtype(&layout, DType::U32);
        assert!(result.is_err(), "f8->u32 should be unsupported");
    }

    #[test]
    fn wgpu_f8e4m3_convert_unsupported_i64() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x48, 0x00, 0x80];
        let shape = Shape::from(bits.len());
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let layout = Layout::contiguous(shape);
        let result = src.to_dtype(&layout, DType::I64);
        assert!(result.is_err(), "f8->i64 should be unsupported");
    }

    /// Compare GPU f8 output (decoded to f32) against an f32 CPU reference,
    /// with a single f8 re-quantization of the reference. The 15%+1e-3 bound
    /// absorbs rounding differences at the f8 quantization boundary between
    /// the GPU f32 kernel and the CPU reference (~2 ULP of f8e4m3).
    fn assert_f8_close(got: &[f32], expect: &[f32], ctx: &str) {
        assert_eq!(got.len(), expect.len(), "{ctx}: length mismatch");
        for (i, &e) in expect.iter().enumerate() {
            let eq = f8e4m3::from_f32(e).to_f32();
            let tol = eq.abs() * 0.15 + 1e-3;
            assert!(
                (got[i] - eq).abs() <= tol,
                "{ctx}[{i}]: got {}, want {} (±{tol})",
                got[i],
                eq
            );
        }
    }

    /// F8E4M3 relu routed through the f32 hub.
    #[test]
    fn wgpu_f8e4m3_unary_relu() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x00, 0x80, 0x7D, 0xB0];
        let layout = Layout::contiguous((2usize, 3usize));
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let out = src.unary_impl::<crate::op::Relu>(&layout).unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "relu must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = bits
            .iter()
            .map(|&b| f8e4m3::from_bits(b).to_f32().max(0.0))
            .collect();
        assert_f8_close(&got, &expect, "relu");
    }

    /// F8E4M3 gelu (tanh approximation, matches the wgpu GELU shader).
    #[test]
    fn wgpu_f8e4m3_unary_gelu() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x40, 0x00, 0xC0, 0xB0, 0x30];
        let layout = Layout::contiguous((2usize, 3usize));
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let out = src.unary_impl::<crate::op::Gelu>(&layout).unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "gelu must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = bits
            .iter()
            .map(|&b| {
                let v = f8e4m3::from_bits(b).to_f32();
                let arg =
                    (0.797_884_6_f32 * v * (1.0 + 0.044715 * v * v)).clamp(-9.010913, 9.010913);
                0.5 * v * (1.0 + arg.tanh())
            })
            .collect();
        assert_f8_close(&got, &expect, "gelu");
    }

    /// F8E4M3 binary add through the f32 hub.
    #[test]
    fn wgpu_f8e4m3_binary_add() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let a_bits: Vec<u8> = vec![0x38, 0x40, 0x30];
        let b_bits: Vec<u8> = vec![0x38, 0x38, 0x28];
        let lhs = upload_f8e4m3(&dev, &a_bits).unwrap();
        let rhs = upload_f8e4m3(&dev, &b_bits).unwrap();
        let layout = Layout::contiguous((3usize,));
        let out = lhs
            .binary_impl::<crate::op::Add>(&rhs, &layout, &layout)
            .unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "add must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = (0..3)
            .map(|i| f8e4m3::from_bits(a_bits[i]).to_f32() + f8e4m3::from_bits(b_bits[i]).to_f32())
            .collect();
        assert_f8_close(&got, &expect, "add");
    }

    /// F8E4M3 binary mul through the f32 hub (negative products included).
    #[test]
    fn wgpu_f8e4m3_binary_mul() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let a_bits: Vec<u8> = vec![0x40, 0x30, 0x38];
        let b_bits: Vec<u8> = vec![0x28, 0x38, 0xC0];
        let lhs = upload_f8e4m3(&dev, &a_bits).unwrap();
        let rhs = upload_f8e4m3(&dev, &b_bits).unwrap();
        let layout = Layout::contiguous((3usize,));
        let out = lhs
            .binary_impl::<crate::op::Mul>(&rhs, &layout, &layout)
            .unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "mul must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = (0..3)
            .map(|i| f8e4m3::from_bits(a_bits[i]).to_f32() * f8e4m3::from_bits(b_bits[i]).to_f32())
            .collect();
        assert_f8_close(&got, &expect, "mul");
    }

    /// F8E4M3 cmp produces a U8 result, comparing the f32-decoded operands.
    #[test]
    fn wgpu_f8e4m3_cmp_lt() {
        use crate::op::CmpOp;
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let a_bits: Vec<u8> = vec![0x30, 0x50, 0x10];
        let b_bits: Vec<u8> = vec![0x38, 0x48, 0x18];
        let lhs = upload_f8e4m3(&dev, &a_bits).unwrap();
        let rhs = upload_f8e4m3(&dev, &b_bits).unwrap();
        let layout = Layout::contiguous((3usize,));
        let out = lhs.cmp(CmpOp::Lt, &rhs, &layout, &layout).unwrap();
        assert_eq!(out.dtype, DType::U8, "cmp must produce U8");
        let got = download_u8(&out).unwrap();
        for i in 0..3 {
            let av = f8e4m3::from_bits(a_bits[i]).to_f32();
            let bv = f8e4m3::from_bits(b_bits[i]).to_f32();
            assert_eq!(got[i], u8::from(av < bv), "cmp_lt at {i}");
        }
    }

    /// F8E4M3 affine (mul/add in f64 applied on the f32 hub).
    #[test]
    fn wgpu_f8e4m3_affine() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0x80, 0xC0, 0x48];
        let layout = Layout::contiguous((4usize,));
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let out = src.affine(&layout, 0.5, 2.0).unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "affine must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = bits
            .iter()
            .map(|&b| f8e4m3::from_bits(b).to_f32() * 0.5 + 2.0)
            .collect();
        assert_f8_close(&got, &expect, "affine");
    }

    /// F8E4M3 powf through the f32 hub.
    #[test]
    fn wgpu_f8e4m3_powf() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x28, 0x40];
        let layout = Layout::contiguous((4usize,));
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let out = src.powf(&layout, 2.0).unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "powf must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = bits
            .iter()
            .map(|&b| f8e4m3::from_bits(b).to_f32().powf(2.0))
            .collect();
        assert_f8_close(&got, &expect, "powf");
    }

    /// F8E4M3 elu through the f32 hub (alpha semantics on f32, cast back).
    #[test]
    fn wgpu_f8e4m3_elu() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x00, 0xB0];
        let layout = Layout::contiguous((4usize,));
        let src = upload_f8e4m3(&dev, &bits).unwrap();
        let out = src.elu(&layout, 1.0).unwrap();
        assert_eq!(out.dtype, DType::F8E4M3, "elu must stay f8e4m3");
        let got = download_f32(&out.to_dtype(&layout, DType::F32).unwrap()).unwrap();
        let expect: Vec<f32> = bits
            .iter()
            .map(|&b| {
                let v = f8e4m3::from_bits(b).to_f32();
                if v > 0.0 {
                    v
                } else {
                    v.exp() - 1.0
                }
            })
            .collect();
        assert_f8_close(&got, &expect, "elu");
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_int_tests {
    use crate::{Device, Tensor};

    fn wgpu_device() -> Device {
        // Use ordinal 0 with Vulkan/primary preference for RTX 3060.
        Device::new_wgpu(0).expect("wgpu device")
    }

    #[test]
    fn wgpu_scatter_add_u32() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let dst: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
        let ids: Vec<u32> = vec![2, 2, 0];
        let src: Vec<u32> = vec![1, 7, 100];
        let gd = Tensor::from_slice(&dst, (6,), &device).unwrap();
        let gi = Tensor::from_slice(&ids, (3,), &device).unwrap();
        let gs = Tensor::from_slice(&src, (3,), &device).unwrap();
        let cd = Tensor::from_slice(&dst, (6,), &cpu).unwrap();
        let ci = Tensor::from_slice(&ids, (3,), &cpu).unwrap();
        let cs = Tensor::from_slice(&src, (3,), &cpu).unwrap();
        let g = gd
            .scatter_add(&gi, &gs, 0)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = cd
            .scatter_add(&ci, &cs, 0)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_scatter_add_u8() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let dst: Vec<u8> = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let ids: Vec<u32> = vec![3, 3, 1];
        let src: Vec<u8> = vec![1, 2, 5];
        let gd = Tensor::from_slice(&dst, (8,), &device).unwrap();
        let gi = Tensor::from_slice(&ids, (3,), &device).unwrap();
        let gs = Tensor::from_slice(&src, (3,), &device).unwrap();
        let cd = Tensor::from_slice(&dst, (8,), &cpu).unwrap();
        let ci = Tensor::from_slice(&ids, (3,), &cpu).unwrap();
        let cs = Tensor::from_slice(&src, (3,), &cpu).unwrap();
        let g = gd
            .scatter_add(&gi, &gs, 0)
            .unwrap()
            .to_vec1::<u8>()
            .unwrap();
        let c = cd
            .scatter_add(&ci, &cs, 0)
            .unwrap()
            .to_vec1::<u8>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_scatter_add_i64() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let dst: Vec<i64> = vec![-100, 200, -300, 400];
        let ids: Vec<u32> = vec![2, 2, 0, 0];
        let src: Vec<i64> = vec![1, 2, 3, 4];
        let gd = Tensor::from_slice(&dst, (4,), &device).unwrap();
        let gi = Tensor::from_slice(&ids, (4,), &device).unwrap();
        let gs = Tensor::from_slice(&src, (4,), &device).unwrap();
        let cd = Tensor::from_slice(&dst, (4,), &cpu).unwrap();
        let ci = Tensor::from_slice(&ids, (4,), &cpu).unwrap();
        let cs = Tensor::from_slice(&src, (4,), &cpu).unwrap();
        let g = gd
            .scatter_add(&gi, &gs, 0)
            .unwrap()
            .to_vec1::<i64>()
            .unwrap();
        let c = cd
            .scatter_add(&ci, &cs, 0)
            .unwrap()
            .to_vec1::<i64>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_scatter_add_f64() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let dst: Vec<f64> = vec![1.5, -2.25, 3.125, 4.0];
        let ids: Vec<u32> = vec![1, 1, 3];
        let src: Vec<f64> = vec![0.5, 1.75, -4.0];
        let gd = Tensor::from_slice(&dst, (4,), &device).unwrap();
        let gi = Tensor::from_slice(&ids, (3,), &device).unwrap();
        let gs = Tensor::from_slice(&src, (3,), &device).unwrap();
        let cd = Tensor::from_slice(&dst, (4,), &cpu).unwrap();
        let ci = Tensor::from_slice(&ids, (3,), &cpu).unwrap();
        let cs = Tensor::from_slice(&src, (3,), &cpu).unwrap();
        let g = gd
            .scatter_add(&gi, &gs, 0)
            .unwrap()
            .to_vec1::<f64>()
            .unwrap();
        let c = cd
            .scatter_add(&ci, &cs, 0)
            .unwrap()
            .to_vec1::<f64>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_int16_unary_abs_neg() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        // i16::MIN.abs() overflows in debug; test values that stay in range.
        let a = [0i16, -1, 1, 32767, -32767, 42, -42];
        let g = Tensor::from_slice(&a, (7,), &device).unwrap();
        let c = Tensor::from_slice(&a, (7,), &cpu).unwrap();
        assert_eq!(
            g.abs().unwrap().to_vec1::<i16>().unwrap(),
            c.abs().unwrap().to_vec1::<i16>().unwrap()
        );
        // Neg is not defined for i16/i32 on CPU (unary_op! macro has todo!()).
        // Skip neg test; the wgpu backend will reject it via the same path.
    }

    #[test]
    fn wgpu_int16_binary() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        // Values chosen so no i16 op overflows in debug mode.
        let a = [0i16, 100, -100, 1000, -1000, 1, 42, 7];
        let b = [1i16, 7, -7, 3, -3, -1, -42, 3];
        let ga = Tensor::from_slice(&a, (8,), &device).unwrap();
        let gb = Tensor::from_slice(&b, (8,), &device).unwrap();
        let ca = Tensor::from_slice(&a, (8,), &cpu).unwrap();
        let cb = Tensor::from_slice(&b, (8,), &cpu).unwrap();
        for (gop, cop) in [
            ((&ga + &gb).unwrap(), (&ca + &cb).unwrap()),
            ((&ga - &gb).unwrap(), (&ca - &cb).unwrap()),
            ((&ga * &gb).unwrap(), (&ca * &cb).unwrap()),
            ((&ga / &gb).unwrap(), (&ca / &cb).unwrap()),
            (ga.maximum(&gb).unwrap(), ca.maximum(&cb).unwrap()),
            (ga.minimum(&gb).unwrap(), ca.minimum(&cb).unwrap()),
        ] {
            assert_eq!(gop.to_vec1::<i16>().unwrap(), cop.to_vec1::<i16>().unwrap());
        }
    }

    #[test]
    fn wgpu_int16_div_truncation() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        // Division by zero panics on CPU; only test safe divisors.
        let a = [7i16, -7, 7, -7, 0, 100, -100, 42];
        let b = [3i16, 3, -3, -3, 1, 7, 7, -42];
        let ga = Tensor::from_slice(&a, (8,), &device).unwrap();
        let gb = Tensor::from_slice(&b, (8,), &device).unwrap();
        let ca = Tensor::from_slice(&a, (8,), &cpu).unwrap();
        let cb = Tensor::from_slice(&b, (8,), &cpu).unwrap();
        assert_eq!(
            (&ga / &gb).unwrap().to_vec1::<i16>().unwrap(),
            (&ca / &cb).unwrap().to_vec1::<i16>().unwrap()
        );
    }

    #[test]
    fn wgpu_int16_cmp() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let a = [0i16, -1, 1, 32767, -32767, -32768];
        let b = [0i16, 1, -1, 32766, -32768, 0];
        let ga = Tensor::from_slice(&a, (6,), &device).unwrap();
        let gb = Tensor::from_slice(&b, (6,), &device).unwrap();
        let ca = Tensor::from_slice(&a, (6,), &cpu).unwrap();
        let cb = Tensor::from_slice(&b, (6,), &cpu).unwrap();
        assert_eq!(
            ga.eq(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.eq(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.ne(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.ne(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.lt(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.lt(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.le(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.le(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.gt(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.gt(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.ge(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.ge(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
    }

    #[test]
    fn wgpu_int32_unary_abs_neg() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let a = [0i32, -1, 1, 2147483647, -2147483647, 42, -42];
        let g = Tensor::from_slice(&a, (7,), &device).unwrap();
        let c = Tensor::from_slice(&a, (7,), &cpu).unwrap();
        assert_eq!(
            g.abs().unwrap().to_vec1::<i32>().unwrap(),
            c.abs().unwrap().to_vec1::<i32>().unwrap()
        );
        // Neg is not defined for i32 on CPU (unary_op! macro has todo!()).
    }

    #[test]
    fn wgpu_int32_cmp() {
        let cpu = Device::Cpu;
        let device = wgpu_device();
        let a = [0i32, -1, 1, 2147483647, -2147483647, 42];
        let b = [0i32, 1, -1, 2147483646, -2147483646, 0];
        let ga = Tensor::from_slice(&a, (6,), &device).unwrap();
        let gb = Tensor::from_slice(&b, (6,), &device).unwrap();
        let ca = Tensor::from_slice(&a, (6,), &cpu).unwrap();
        let cb = Tensor::from_slice(&b, (6,), &cpu).unwrap();
        assert_eq!(
            ga.eq(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.eq(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.ne(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.ne(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.lt(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.lt(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.le(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.le(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.gt(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.gt(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
        assert_eq!(
            ga.ge(&gb).unwrap().to_vec1::<u8>().unwrap(),
            ca.ge(&cb).unwrap().to_vec1::<u8>().unwrap()
        );
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_reduce_tests {
    use super::*;

    fn wgpu_device() -> crate::Device {
        crate::Device::Wgpu(WgpuDevice::new(0).expect("wgpu device ordinal 0"))
    }

    fn cpu_argmax_i32(vals: &[i32], shape: &[usize], dim: usize) -> (Vec<u32>, Vec<usize>) {
        let dev = &crate::Device::Cpu;
        let t = crate::Tensor::from_vec(vals.to_vec(), shape, dev).unwrap();
        let r = t.argmax(dim).unwrap();
        let out_dims = r.dims().to_vec();
        let data = r.to_vec1::<u32>().unwrap();
        (data, out_dims)
    }

    fn cpu_argmin_i32(vals: &[i32], shape: &[usize], dim: usize) -> (Vec<u32>, Vec<usize>) {
        let dev = &crate::Device::Cpu;
        let t = crate::Tensor::from_vec(vals.to_vec(), shape, dev).unwrap();
        let r = t.argmin(dim).unwrap();
        let out_dims = r.dims().to_vec();
        let data = r.to_vec1::<u32>().unwrap();
        (data, out_dims)
    }

    #[test]
    fn wgpu_argsort_u8_with_duplicates() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        // duplicates: tie must resolve to first index (CUDA semantics)
        let a: Vec<u8> = vec![5, 3, 5, 1, 3, 9, 1, 0];
        let ga = crate::Tensor::from_slice(&a, (8,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (8,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn probe_i16_to_i32_words() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let a: Vec<i16> = vec![-5, 3, -5, 1, 0, -1, 7, -9, 2, -2];
        let ga = crate::Tensor::from_slice(&a, (10,), &device).unwrap();
        let g32 = ga
            .to_dtype(crate::DType::I32)
            .unwrap()
            .to_vec1::<i32>()
            .unwrap();
        let c32 = {
            let ca = crate::Tensor::from_slice(&a, (10,), &cpu).unwrap();
            ca.to_dtype(crate::DType::I32)
                .unwrap()
                .to_vec1::<i32>()
                .unwrap()
        };
        assert_eq!(g32, c32);
    }

    #[test]
    fn wgpu_argsort_i16_negative() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let a: Vec<i16> = vec![-5, 3, -5, 1, 0, -1, 7, -9, 2, -2];
        let ga = crate::Tensor::from_slice(&a, (10,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (10,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_argsort_i32_desc() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let a: Vec<i32> = vec![4, -2, 4, 0, -2, 8, 1, 3];
        let ga = crate::Tensor::from_slice(&a, (8,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (8,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_argsort_f8e4m3_keys() {
        use float8::F8E4M3 as f8;
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x48, 0x00, 0x38, 0x7D, 0x01];
        let a: Vec<f8> = bits.iter().map(|&b| f8::from_bits(b)).collect();
        let ga = crate::Tensor::from_slice(&a, (7,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (7,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_argsort_merge_path_asc() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let a: Vec<f32> = (0..600usize)
            .map(|i| {
                if i % 3 == 0 {
                    (i as f32) * 0.5
                } else {
                    100.0 - (i as f32)
                }
            })
            .collect();
        let ga = crate::Tensor::from_slice(&a, (600,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (600,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_argsort_merge_path() {
        // DESC with many duplicate keys: exercises the multi-tile merge path
        // tie comparator (must keep CPU sort_by stability — first-index-wins
        // in both directions).
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let mut s: u64 = 7;
        let a: Vec<f32> = (0..600usize)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if i % 3 == 0 {
                    (i as f32) * 0.5
                } else {
                    (((s >> 33) as i32 % 7) as f32) - 3.0
                }
            })
            .collect();
        let ga = crate::Tensor::from_slice(&a, (600,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (600,), &cpu).unwrap();
        let g = ga
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
    }

    #[test]
    fn wgpu_argsort_merge_path_large_dupes() {
        // last_dim (8192) >> WG_SIZE (256): long merge chain with heavy
        // duplicates, both directions.
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let mut s: u64 = 13;
        let a: Vec<f32> = (0..8192usize)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if i % 2 == 0 {
                    ((s >> 33) as i32 % 11) as f32 - 5.0
                } else {
                    (i as f32) * 0.25
                }
            })
            .collect();
        let ga = crate::Tensor::from_slice(&a, (8192,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (8192,), &cpu).unwrap();
        let g_asc = ga
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c_asc = ca
            .arg_sort_last_dim(true)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g_asc, c_asc, "asc large merge");
        let g_desc = ga
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c_desc = ca
            .arg_sort_last_dim(false)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g_desc, c_desc, "desc large merge");
    }

    #[test]
    fn wgpu_reduce_i32_sum() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(1).unwrap();
        let got: Vec<i32> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Row 0: 1-2+3-4 = -2, Row 1: 5-6+7-8 = -2, Row 2: 9-10+11-12 = -2
        assert_eq!(got, vec![-2, -2, -2], "i32 sum over dim 1 mismatch");
        assert_eq!(result.dims().to_vec(), vec![3, 1], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_i32_sum_all() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![10, -20, 30, -40, 50, -60];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_all().unwrap();
        let got: i32 = result.to_scalar().unwrap();
        let want: i32 = vals.iter().sum();
        assert_eq!(got, want, "i32 sum_all mismatch");
    }

    #[test]
    fn wgpu_reduce_i32_max() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();

        // max over dim 1
        let result = t.max(1).unwrap();
        let got: Vec<i32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![3, 7, 11], "i32 max over dim 1");

        // max over dim 0
        let result = t.max(0).unwrap();
        let got: Vec<i32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![9, -2, 11, -4], "i32 max over dim 0");
    }

    #[test]
    fn wgpu_reduce_i32_min() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();

        // min over dim 1
        let result = t.min(1).unwrap();
        let got: Vec<i32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![-4, -8, -12], "i32 min over dim 1");

        // min over dim 0
        let result = t.min(0).unwrap();
        let got: Vec<i32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1, -10, 3, -12], "i32 min over dim 0");
    }

    #[test]
    fn wgpu_reduce_i32_argmax_tie() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![5, 3, 5, 1, 5, 2];
        let shape = vec![1, 6];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmax(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![0], "i32 argmax tie: first-index-wins, expected 0");

        let (cpu_got, _) = cpu_argmax_i32(&vals, &shape, 1);
        assert_eq!(got, cpu_got, "i32 argmax must match CPU exactly");
    }

    #[test]
    fn wgpu_reduce_i32_argmax_negative() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![-10, -5, -20, -3, -15, -1];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmax(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1, 2], "i32 argmax with negatives");

        let (cpu_got, _) = cpu_argmax_i32(&vals, &shape, 1);
        assert_eq!(got, cpu_got, "i32 argmax with negatives must match CPU");
    }

    #[test]
    fn wgpu_reduce_i32_argmin() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![3, 1, 4, 1, 5, 9];
        let shape = vec![1, 6];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmin(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1], "i32 argmin tie: first-index-wins");

        let (cpu_got, _) = cpu_argmin_i32(&vals, &shape, 1);
        assert_eq!(got, cpu_got, "i32 argmin must match CPU exactly");
    }

    #[test]
    fn wgpu_reduce_i32_2d_dim0() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![1, 2, 3, 4, 5, 6];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(0).unwrap();
        let got: Vec<i32> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Row 0: [1,2,3], Row 1: [4,5,6]; sum over dim 0: [1+4, 2+5, 3+6] = [5, 7, 9]
        assert_eq!(got, vec![5, 7, 9], "i32 sum over dim 0");
        assert_eq!(result.dims().to_vec(), vec![1, 3], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_i32_2d_dim1() {
        let dev = wgpu_device();
        let vals: Vec<i32> = vec![1, 2, 3, 4, 5, 6];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(1).unwrap();
        let got: Vec<i32> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, vec![6, 15], "i32 sum over dim 1");
        assert_eq!(result.dims().to_vec(), vec![2, 1], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_i16_sum() {
        let dev = wgpu_device();
        let vals: Vec<i16> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(1).unwrap();
        let got: Vec<i16> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Row 0: 1-2+3-4 = -2, Row 1: 5-6+7-8 = -2, Row 2: 9-10+11-12 = -2
        assert_eq!(got, vec![-2, -2, -2], "i16 sum over dim 1 mismatch");
        assert_eq!(
            result.dtype(),
            crate::DType::I16,
            "sum keepdim must stay i16"
        );
        assert_eq!(result.dims().to_vec(), vec![3, 1], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_i16_sum_all() {
        let dev = wgpu_device();
        let vals: Vec<i16> = vec![10, -20, 30, -40, 50, -60];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_all().unwrap();
        let got: i16 = result.to_scalar().unwrap();
        let want: i16 = vals.iter().sum();
        assert_eq!(got, want, "i16 sum_all mismatch");
    }

    #[test]
    fn wgpu_reduce_i16_max() {
        let dev = wgpu_device();
        let vals: Vec<i16> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();

        // max over dim 1
        let result = t.max(1).unwrap();
        let got: Vec<i16> = result.to_vec1().unwrap();
        assert_eq!(got, vec![3, 7, 11], "i16 max over dim 1");
        assert_eq!(result.dtype(), crate::DType::I16, "max must stay i16");

        // max over dim 0
        let result = t.max(0).unwrap();
        let got: Vec<i16> = result.to_vec1().unwrap();
        assert_eq!(got, vec![9, -2, 11, -4], "i16 max over dim 0");
    }

    #[test]
    fn wgpu_reduce_i16_min() {
        let dev = wgpu_device();
        let vals: Vec<i16> = vec![1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
        let shape = vec![3, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();

        // min over dim 1
        let result = t.min(1).unwrap();
        let got: Vec<i16> = result.to_vec1().unwrap();
        assert_eq!(got, vec![-4, -8, -12], "i16 min over dim 1");
        assert_eq!(result.dtype(), crate::DType::I16, "min must stay i16");

        // min over dim 0
        let result = t.min(0).unwrap();
        let got: Vec<i16> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1, -10, 3, -12], "i16 min over dim 0");
    }

    #[test]
    fn wgpu_reduce_i16_argmax_tie() {
        let dev = wgpu_device();
        let vals: Vec<i16> = vec![5, 3, 5, 1, 5, 2];
        let shape = vec![1, 6];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmax(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![0], "i16 argmax tie: first-index-wins, expected 0");
        assert_eq!(
            result.dtype(),
            crate::DType::U32,
            "argmax must return u32 indices"
        );

        let vals_i32: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
        let (cpu_got, _) = cpu_argmax_i32(&vals_i32, &shape, 1);
        assert_eq!(got, cpu_got, "i16 argmax must match CPU exactly");
    }

    #[test]
    fn wgpu_reduce_i16_2d_dim0() {
        let dev = wgpu_device();
        // mixed negative/positive values, reduce over dim 0
        let vals: Vec<i16> = vec![1, -2, 3, -4, 5, -6];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(0).unwrap();
        let got: Vec<i16> = result.flatten_all().unwrap().to_vec1().unwrap();
        // Row 0: [1,-2,3], Row 1: [-4,5,-6]; sum over dim 0 = [-3, 3, -3]
        assert_eq!(got, vec![-3, 3, -3], "i16 sum over dim 0");
        assert_eq!(
            result.dtype(),
            crate::DType::I16,
            "sum over dim 0 must stay i16"
        );
        assert_eq!(result.dims().to_vec(), vec![1, 3], "keepdim shape");
    }

    #[test]
    fn wgpu_to_dtype_u8_to_i32_lanes() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        // 4x4 covers every byte lane (values 0..=15, lane = idx % 4)
        let vals: Vec<u8> = (0..16).collect();
        let g = crate::Tensor::from_slice(&vals, (4, 4), &device)
            .unwrap()
            .to_dtype(crate::DType::I32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<i32>()
            .unwrap();
        let c = crate::Tensor::from_slice(&vals, (4, 4), &cpu)
            .unwrap()
            .to_dtype(crate::DType::I32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<i32>()
            .unwrap();
        assert_eq!(g, c, "u8 -> i32 must preserve every byte lane");
        let want: Vec<i32> = (0..16).collect();
        assert_eq!(g, want, "u8 -> i32 must equal the byte values");
    }

    #[test]
    fn wgpu_reduce_f64_sum() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(1).unwrap();
        let got: Vec<f64> = result.flatten_all().unwrap().to_vec1().unwrap();

        // Row 0: 1+2+3=6, Row 1: 4+5+6=15
        let want: Vec<f64> = vec![6.0, 15.0];
        for (g, w) in got.iter().zip(want.iter()) {
            let rel = (g - w).abs() / w.abs().max(1e-15);
            assert!(rel < 1e-12, "f64 sum rel err {rel:.3e} exceeds 1e-12");
        }
        assert_eq!(result.dims().to_vec(), vec![2, 1], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_f64_sum_all() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![0.1, 0.2, 1e-10, -0.3, 1e10, -1e10];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_all().unwrap();
        let got: f64 = result.to_scalar().unwrap();
        let want: f64 = vals.iter().sum();
        let rel = (got - want).abs() / want.abs().max(1e-15);
        assert!(rel < 1e-12, "f64 sum_all rel err {rel:.3e} exceeds 1e-12");
    }

    #[test]
    fn wgpu_reduce_f64_max() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.5, -2.5, 3.0, -4.0, 0.0, 100.0, -50.0, 7.0];
        let shape = vec![2, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.max(1).unwrap();
        let got: Vec<f64> = result.to_vec1().unwrap();
        assert_eq!(got, vec![3.0, 100.0], "f64 max over dim 1");
    }

    #[test]
    fn wgpu_reduce_f64_min() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.5, -2.5, 3.0, -4.0, 0.0, 100.0, -50.0, 7.0];
        let shape = vec![2, 4];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.min(1).unwrap();
        let got: Vec<f64> = result.to_vec1().unwrap();
        assert_eq!(got, vec![-4.0, -50.0], "f64 min over dim 1");
    }

    #[test]
    fn wgpu_reduce_f64_argmax() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.0, 5.0, 3.0, 5.0, 2.0];
        let shape = vec![1, 5];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmax(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1], "f64 argmax tie: first-index-wins");

        let cpu_dev = &crate::Device::Cpu;
        let cpu_t = crate::Tensor::from_vec(vals, shape, cpu_dev).unwrap();
        let cpu_r = cpu_t.argmax(1).unwrap();
        let cpu_got: Vec<u32> = cpu_r.to_vec1().unwrap();
        assert_eq!(got, cpu_got, "f64 argmax must match CPU exactly");
    }

    #[test]
    fn wgpu_reduce_f64_argmin() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![3.0, 1.0, 4.0, 1.0, 5.0];
        let shape = vec![1, 5];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.argmin(1).unwrap();
        let got: Vec<u32> = result.to_vec1().unwrap();
        assert_eq!(got, vec![1], "f64 argmin tie: first-index-wins");

        let cpu_dev = &crate::Device::Cpu;
        let cpu_t = crate::Tensor::from_vec(vals, shape, cpu_dev).unwrap();
        let cpu_r = cpu_t.argmin(1).unwrap();
        let cpu_got: Vec<u32> = cpu_r.to_vec1().unwrap();
        assert_eq!(got, cpu_got, "f64 argmin must match CPU exactly");
    }

    #[test]
    fn wgpu_argmax_f32_tie_first_index() {
        let cpu = crate::Device::Cpu;
        let device = wgpu_device();
        let a: Vec<f32> = vec![1.0, 5.0, 3.0, 5.0, 5.0, 2.0, 5.0, 0.0];
        let ga = crate::Tensor::from_slice(&a, (8,), &device).unwrap();
        let ca = crate::Tensor::from_slice(&a, (8,), &cpu).unwrap();
        let g = ga
            .argmax(0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let c = ca
            .argmax(0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(g, c);
        assert_eq!(g[0], 1);
    }

    #[test]
    fn wgpu_reduce_f64_2d_dim0() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(0).unwrap();
        let got: Vec<f64> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert!((got[0] - 5.0).abs() < 1e-12);
        assert!((got[1] - 7.0).abs() < 1e-12);
        assert!((got[2] - 9.0).abs() < 1e-12);
        assert_eq!(result.dims().to_vec(), vec![1, 3], "keepdim shape");
    }

    #[test]
    fn wgpu_reduce_f64_2d_dim1() {
        let dev = wgpu_device();
        let vals: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = vec![2, 3];
        let t = crate::Tensor::from_vec(vals.clone(), shape.clone(), &dev).unwrap();
        let result = t.sum_keepdim(1).unwrap();
        let got: Vec<f64> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert!((got[0] - 6.0).abs() < 1e-12);
        assert!((got[1] - 15.0).abs() < 1e-12);
        assert_eq!(result.dims().to_vec(), vec![2, 1], "keepdim shape");
    }
}

#[cfg(test)]
mod wgpu_upsample_tests {
    use crate::test_utils::compare_f32_slices;
    use crate::{DType, Device, Tensor};

    fn wgpu_device() -> Option<Device> {
        match Device::new_wgpu(0) {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("skipping wgpu upsample tests: {e}");
                None
            }
        }
    }

    fn as_f32(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn gen(shape: &[usize], scale: f32) -> Vec<f32> {
        let n: usize = shape.iter().product();
        (0..n).map(|i| (i as f32) * scale - 2.0).collect()
    }

    /// Differential nearest1d on the same dtype: nearest selects a source value
    /// and copies it, so the f32-rounded results must match exactly.
    #[test]
    fn wgpu_upsample_nearest1d_f16_bf16() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            for (shape, out_l, label) in [
                ((1, 2, 4), 8, "upx2"),
                ((2, 1, 3), 9, "upx3"),
                ((2, 2, 6), 3, "down"),
                ((1, 1, 5), 11, "odd"),
                ((3, 2, 7), 14, "reg"),
            ] {
                let src = gen(&[shape.0, shape.1, shape.2], 0.7);
                let cpu = Tensor::from_vec(src.clone(), shape, &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_nearest1d(out_l)
                    .unwrap();
                let g = Tensor::from_vec(src, shape, &gpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_nearest1d(out_l)
                    .unwrap();
                assert_eq!(
                    g.dims(),
                    &[shape.0, shape.1, out_l],
                    "{dtype:?} {label} shape"
                );
                let got = as_f32(&g);
                let expected = as_f32(&cpu);
                let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
                assert!(
                    max_abs <= 1e-9 && max_rel <= 1e-9,
                    "{dtype:?} {label}: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
                );
            }
        }
    }

    /// Differential nearest2d on F16/BF16: nearest copies source values, so the
    /// f32-rounded results must match the CPU reference exactly.
    #[test]
    fn wgpu_upsample_nearest2d_f16_bf16() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            for ((in_h, in_w, out_h, out_w), label) in [
                ((2, 3, 4, 6), "upx2"),
                ((2, 2, 6, 6), "upx3"),
                ((4, 4, 2, 2), "down"),
                ((3, 5, 7, 9), "odd"),
                ((1, 1, 3, 5), "channel"),
            ] {
                let src = gen(&[1, 2, in_h, in_w], 0.7);
                let cpu = Tensor::from_vec(src.clone(), (1, 2, in_h, in_w), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_nearest2d(out_h, out_w)
                    .unwrap();
                let g = Tensor::from_vec(src, (1, 2, in_h, in_w), &gpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_nearest2d(out_h, out_w)
                    .unwrap();
                assert_eq!(g.dims(), &[1, 2, out_h, out_w], "{dtype:?} {label} shape");
                let got = as_f32(&g);
                let expected = as_f32(&cpu);
                let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
                assert!(
                    max_abs <= 1e-9 && max_rel <= 1e-9,
                    "{dtype:?} {label}: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
                );
            }
        }
    }

    /// Differential bilinear2d on F16/BF16. Interpolation runs in f32 on the
    /// shader vs f64 on the CPU, but the result is rounded to the source dtype
    /// exactly once, so the f32-rounded outputs must agree tightly.
    #[test]
    fn wgpu_upsample_bilinear2d_f16_bf16() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            let (atol, rtol) = match dtype {
                DType::F16 => (1e-2f64, 5e-3f64),
                _ => (2e-2f64, 5e-3f64),
            };
            for args in [
                ((2, 2, 4, 4, false), "upx2"),
                ((2, 3, 6, 9, false), "upx3"),
                ((4, 4, 2, 2, false), "down"),
                ((2, 2, 4, 4, true), "align"),
                ((3, 3, 7, 7, false), "odd"),
                ((3, 3, 5, 7, true), "odd_align"),
            ] {
                let ((in_h, in_w, out_h, out_w, align), label) = args;
                let src = gen(&[1, 2, in_h, in_w], 0.7);
                let cpu = Tensor::from_vec(src.clone(), (1, 2, in_h, in_w), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_bilinear2d(out_h, out_w, align)
                    .unwrap();
                let g = Tensor::from_vec(src, (1, 2, in_h, in_w), &gpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .upsample_bilinear2d(out_h, out_w, align)
                    .unwrap();
                assert_eq!(g.dims(), &[1, 2, out_h, out_w], "{dtype:?} {label} shape");
                let got = as_f32(&g);
                let expected = as_f32(&cpu);
                let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
                assert!(
                    max_abs <= atol && max_rel <= rtol,
                    "{dtype:?} {label}: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
                );
            }

            // scale-factor mode (2x), mirrors upsample_bilinear2d_with_scale.
            let src = gen(&[1, 2, 2, 2], 0.7);
            let cpu = Tensor::from_vec(src.clone(), (1, 2, 2, 2), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_bilinear2d_with_scale(2.0, 2.0, false)
                .unwrap();
            let g = Tensor::from_vec(src, (1, 2, 2, 2), &gpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_bilinear2d_with_scale(2.0, 2.0, false)
                .unwrap();
            assert_eq!(g.dims(), &[1, 2, 4, 4], "{dtype:?} scale shape");
            let got = as_f32(&g);
            let expected = as_f32(&cpu);
            let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
            assert!(
                max_abs <= atol && max_rel <= rtol,
                "{dtype:?} scale: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
            );
        }
    }

    /// Non-contiguous narrowed input for bilinear.
    #[test]
    fn wgpu_upsample_bilinear2d_f16_bf16_noncontig() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            let full = gen(&[1, 2, 6, 6], 0.9);
            let cpu_full = Tensor::from_vec(full.clone(), (1, 2, 6, 6), &Device::Cpu).unwrap();
            let gpu_full = Tensor::from_vec(full, (1, 2, 6, 6), &gpu).unwrap();
            let cpu = cpu_full
                .narrow(2, 1, 3)
                .unwrap()
                .narrow(3, 2, 4)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_bilinear2d(6, 8, false)
                .unwrap();
            let g = gpu_full
                .narrow(2, 1, 3)
                .unwrap()
                .narrow(3, 2, 4)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_bilinear2d(6, 8, false)
                .unwrap();
            assert_eq!(g.dims(), &[1, 2, 6, 8], "{dtype:?} noncontig shape");
            let got = as_f32(&g);
            let expected = as_f32(&cpu);
            let (atol, rtol) = match dtype {
                DType::F16 => (1e-2f64, 5e-3f64),
                _ => (2e-2f64, 5e-3f64),
            };
            let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
            assert!(
                max_abs <= atol && max_rel <= rtol,
                "{dtype:?} noncontig: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
            );
        }
    }

    /// Non-contiguous narrowed input (both h and w shifted).
    #[test]
    fn wgpu_upsample_nearest2d_f16_bf16_noncontig() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            let full = gen(&[1, 2, 6, 6], 0.9);
            let cpu_full = Tensor::from_vec(full.clone(), (1, 2, 6, 6), &Device::Cpu).unwrap();
            let gpu_full = Tensor::from_vec(full, (1, 2, 6, 6), &gpu).unwrap();
            let cpu = cpu_full
                .narrow(2, 1, 3)
                .unwrap()
                .narrow(3, 2, 4)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_nearest2d(6, 8)
                .unwrap();
            let g = gpu_full
                .narrow(2, 1, 3)
                .unwrap()
                .narrow(3, 2, 4)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_nearest2d(6, 8)
                .unwrap();
            assert_eq!(g.dims(), &[1, 2, 6, 8], "{dtype:?} noncontig shape");
            let got = as_f32(&g);
            let expected = as_f32(&cpu);
            let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
            assert!(
                max_abs <= 1e-9 && max_rel <= 1e-9,
                "{dtype:?} noncontig: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
            );
        }
    }

    /// Non-contiguous (narrowed) input: the gather path materializes the strided
    /// layout before dispatch; values must match the CPU reference for the same
    /// strided view.
    #[test]
    fn wgpu_upsample_nearest1d_f16_bf16_noncontig() {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        for dtype in [DType::F16, DType::BF16] {
            let full = gen(&[2, 3, 8], 0.9);
            let cpu_full = Tensor::from_vec(full.clone(), (2, 3, 8), &Device::Cpu).unwrap();
            let gpu_full = Tensor::from_vec(full, (2, 3, 8), &gpu).unwrap();
            // Narrowed view starts at a non-zero flat offset (start=2, len=5).
            let cpu = cpu_full
                .narrow(2, 2, 5)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_nearest1d(10)
                .unwrap();
            let g = gpu_full
                .narrow(2, 2, 5)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .upsample_nearest1d(10)
                .unwrap();
            assert_eq!(g.dims(), &[2, 3, 10], "{dtype:?} noncontig shape");
            let got = as_f32(&g);
            let expected = as_f32(&cpu);
            let (max_abs, max_rel, _ulp, bad) = compare_f32_slices(&got, &expected);
            assert!(
                max_abs <= 1e-9 && max_rel <= 1e-9,
                "{dtype:?} noncontig: max_abs={max_abs:e} max_rel={max_rel:e} first_bad={bad:?}"
            );
        }
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_flash_attn_varlen_tests {
    use super::*;

    fn wgpu_device() -> Option<WgpuDevice> {
        match crate::Device::new_wgpu(0) {
            Ok(crate::Device::Wgpu(dev)) => Some(dev),
            Ok(_) => {
                eprintln!("skipping wgpu flash_attn_varlen: unexpected device variant");
                None
            }
            Err(e) => {
                eprintln!("skipping wgpu flash_attn_varlen: {e}");
                None
            }
        }
    }

    /// Deterministic pseudo-random fill in [-1, 1).
    fn fill(vals: &mut [f32], seed: u64) {
        let mut s = seed;
        for x in vals.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *x = (((s >> 33) as f32) / (1u64 << 31) as f32) - 1.0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Independent CPU reference: per-sequence two-pass softmax attention.
    /// Each q row attends the KV span of its owning sequence (by cu_seqlens);
    /// causal keeps KV positions with in-sequence index <= the query's.
    fn reference_varlen(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        cu_q: &[i32],
        cu_k: &[i32],
        h_q: usize,
        h_kv: usize,
        d: usize,
        dv: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let batch = cu_q.len() - 1;
        let total_q = cu_q[batch] as usize;
        let mut out = vec![0.0f32; total_q * h_q * dv];
        for row in 0..total_q {
            let mut b = 0usize;
            for bb in 0..batch {
                if (cu_q[bb + 1] as usize) <= row {
                    b = bb + 1;
                }
            }
            let q_local = row - cu_q[b] as usize;
            let kv_lo = cu_k[b] as usize;
            let kv_hi = cu_k[b + 1] as usize;
            for h in 0..h_q {
                let h_kv_idx = h * h_kv / h_q;
                let mut scores = Vec::new();
                let mut kv_pos = Vec::new();
                for kv in kv_lo..kv_hi {
                    let k_local = kv - kv_lo;
                    if causal && q_local < k_local {
                        continue;
                    }
                    let mut s = 0.0f32;
                    for dd in 0..d {
                        s += q[row * h_q * d + h * d + dd] * k[kv * h_kv * d + h_kv_idx * d + dd];
                    }
                    scores.push(s * scale);
                    kv_pos.push(kv);
                }
                if scores.is_empty() {
                    continue;
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &scores {
                    sum += (s - m).exp();
                }
                let inv = 1.0 / sum;
                for (i, kv) in kv_pos.iter().enumerate() {
                    let w = (scores[i] - m).exp() * inv;
                    for dd in 0..dv {
                        out[row * h_q * dv + h * dv + dd] +=
                            w * v[kv * h_kv * dv + h_kv_idx * dv + dd];
                    }
                }
            }
        }
        out
    }

    fn close(a: f32, b: f32, rtol: f32, atol: f32) -> bool {
        let diff = (a - b).abs();
        diff <= atol + rtol * a.abs().max(b.abs())
    }

    fn download_f32(storage: &WgpuStorage) -> Result<Vec<f32>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F32(v) => Ok(v),
            CpuStorage::F16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            CpuStorage::BF16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            other => Err(Error::Msg(format!("expected float dtype, got {:?}", other)).bt()),
        }
    }

    fn make_storage(
        dev: &WgpuDevice,
        dtype: DType,
        data: &[f32],
        shape: &[usize],
    ) -> Result<(WgpuStorage, Layout)> {
        let shape = Shape::from_dims(shape);
        let f32_storage = dev.storage_from_slice(data)?;
        let storage = if dtype == DType::F32 {
            f32_storage
        } else {
            f32_storage.to_dtype(&Layout::contiguous(shape.clone()), dtype)?
        };
        Ok((storage, Layout::contiguous(shape)))
    }

    #[allow(clippy::too_many_arguments)]
    fn check_case(
        dev: &WgpuDevice,
        dtype: DType,
        seqlens_q: &[usize],
        seqlens_k: &[usize],
        h_q: usize,
        h_kv: usize,
        d: usize,
        dv: usize,
        scale: f32,
        causal: bool,
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        rtol: f32,
        atol: f32,
    ) -> Result<()> {
        let batch = seqlens_q.len();
        let mut cu_q = vec![0i32; batch + 1];
        let mut cu_k = vec![0i32; batch + 1];
        for i in 0..batch {
            cu_q[i + 1] = cu_q[i] + seqlens_q[i] as i32;
            cu_k[i + 1] = cu_k[i] + seqlens_k[i] as i32;
        }
        let total_q = cu_q[batch] as usize;
        let total_kv = cu_k[batch] as usize;
        let mut q = vec![0.0f32; total_q * h_q * d];
        let mut k = vec![0.0f32; total_kv * h_kv * d];
        let mut v = vec![0.0f32; total_kv * h_kv * dv];
        fill(&mut q, 12345);
        fill(&mut k, 777);
        fill(&mut v, 999);

        let reference = reference_varlen(&q, &k, &v, &cu_q, &cu_k, h_q, h_kv, d, dv, scale, causal);

        let (q_s, q_l) = make_storage(dev, dtype, &q, &[total_q, h_q, d])?;
        let (k_s, k_l) = make_storage(dev, dtype, &k, &[total_kv, h_kv, d])?;
        let (v_s, v_l) = make_storage(dev, dtype, &v, &[total_kv, h_kv, dv])?;
        let cu_q_s = dev.storage_from_slice(&cu_q)?;
        let cu_k_s = dev.storage_from_slice(&cu_k)?;

        let out = q_s.flash_attn_varlen(
            &q_l,
            &k_s,
            &k_l,
            &v_s,
            &v_l,
            &cu_q_s,
            &cu_k_s,
            max_seqlen_q,
            max_seqlen_k,
            scale,
            causal,
        )?;
        assert!(out.dtype == dtype, "output dtype mismatch");
        let got = download_f32(&out)?;
        assert!(
            got.len() == reference.len(),
            "output length mismatch: {} vs {}",
            got.len(),
            reference.len()
        );
        for i in 0..got.len() {
            let rel = if reference[i].abs() > 0.0 {
                (got[i] - reference[i]).abs() / reference[i].abs()
            } else {
                (got[i] - reference[i]).abs()
            };
            assert!(
                close(got[i], reference[i], rtol, atol),
                "flash_attn_varlen mismatch at {i}: got {} ref {} rel {} (rtol {rtol})",
                got[i],
                reference[i],
                rel
            );
        }
        Ok(())
    }

    #[test]
    fn flash_attn_varlen_f32_ragged_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_equal_seqs_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[5, 5],
            &[5, 5],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            5,
            5,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_head_dim_32_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            32,
            32,
            1.0 / (32.0f32).sqrt(),
            false,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_head_dim_64_v32_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            32,
            1.0 / 8.0,
            false,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_max_seqlen_larger_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            1000,
            4000,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_max_seqlen_smaller_than_actual() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            2,
            3,
            1e-5,
            1e-6,
        )
        .unwrap();
    }
    #[test]
    fn flash_attn_varlen_f32_ragged_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_equal_seqs_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[5, 5],
            &[5, 5],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            5,
            5,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_kv_longer_than_q_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // q lengths [3,1,7] attend k lengths [7,5,5]; causal must mask out the
        // extra trailing KV positions within each sequence.
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[7, 5, 5],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            7,
            7,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_gqa_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            4,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_gqa_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[5, 5],
            &[5, 5],
            4,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            5,
            5,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_head_dim_32_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            32,
            32,
            1.0 / (32.0f32).sqrt(),
            true,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_head_dim_64_v32_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // head_dim_v differs from head_dim (QK dim 64, V dim 32).
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            32,
            1.0 / 8.0,
            true,
            8,
            8,
            1e-5,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f32_max_seqlen_larger_than_actual() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // max_seqlen far above actual lengths must not change the result.
        check_case(
            &dev,
            DType::F32,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            1000,
            4000,
            1e-5,
            1e-6,
        )
        .unwrap();
    }
    #[test]
    fn flash_attn_varlen_f16_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F16,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            8,
            8,
            2e-2,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f16_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F16,
            &[5, 5],
            &[5, 5],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            5,
            5,
            2e-2,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_bf16_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::BF16,
            &[3, 1, 7],
            &[3, 1, 7],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            8,
            8,
            2e-2,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_bf16_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::BF16,
            &[5, 5],
            &[5, 5],
            2,
            2,
            64,
            64,
            1.0 / 8.0,
            false,
            5,
            5,
            2e-2,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn flash_attn_varlen_f16_gqa() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        check_case(
            &dev,
            DType::F16,
            &[3, 1, 7],
            &[3, 1, 7],
            4,
            2,
            64,
            64,
            1.0 / 8.0,
            true,
            8,
            8,
            2e-2,
            1e-3,
        )
        .unwrap();
    }

    /// CPU reference for the simple [B,H,S,D] flash_attn path with GQA + causal.
    /// q is (b,h_q,s,d), k/v are (b,h_kv,s,d); output is (b,h_q,s,dv).
    #[allow(clippy::too_many_arguments)]
    fn reference_flash_simple(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        h: usize,
        h_kv: usize,
        s: usize,
        d: usize,
        dv: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; b * h * s * dv];
        for bb in 0..b {
            for hh in 0..h {
                let kv_h = hh * h_kv / h;
                for sq in 0..s {
                    let mut scores = Vec::new();
                    let mut kv_pos = Vec::new();
                    for sk in 0..s {
                        if causal && sq < sk {
                            continue;
                        }
                        let mut acc = 0.0f32;
                        for dd in 0..d {
                            let qi = ((bb * h + hh) * s + sq) * d + dd;
                            let ki = ((bb * h_kv + kv_h) * s + sk) * d + dd;
                            acc += q[qi] * k[ki];
                        }
                        scores.push(acc * scale);
                        kv_pos.push(sk);
                    }
                    if scores.is_empty() {
                        continue;
                    }
                    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for sc in &scores {
                        sum += (sc - m).exp();
                    }
                    let inv = 1.0 / sum;
                    for (i, sk) in kv_pos.iter().enumerate() {
                        let w = (scores[i] - m).exp() * inv;
                        for dd in 0..dv {
                            let vi = ((bb * h_kv + kv_h) * s + sk) * d + dd;
                            out[((bb * h + hh) * s + sq) * dv + dd] += w * v[vi];
                        }
                    }
                }
            }
        }
        out
    }

    /// F16 q/k/v flash_attn with GQA (4 q heads -> 2 kv heads) and causal
    /// masking. The kernel reads F16 inputs and writes the F16 output directly
    /// (packed-u16 emulation without SHADER_F16, native f16 with it); the CPU
    /// reference is compared within F16 tolerance.
    #[test]
    fn flash_attn_f16_gqa_causal() -> Result<()> {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return Ok(()),
        };
        let (b, h, h_kv, s, d) = (1, 4, 2, 8, 32);
        let scale = 1.0 / 32.0_f32.sqrt();
        let mut q = vec![0.0f32; b * h * s * d];
        let mut k = vec![0.0f32; b * h_kv * s * d];
        let mut v = vec![0.0f32; b * h_kv * s * d];
        fill(&mut q, 98765);
        fill(&mut k, 54321);
        fill(&mut v, 13579);

        let reference = reference_flash_simple(&q, &k, &v, b, h, h_kv, s, d, d, scale, true);

        let (q_s, q_l) = make_storage(&dev, DType::F16, &q, &[b, h, s, d])?;
        let (k_s, k_l) = make_storage(&dev, DType::F16, &k, &[b, h_kv, s, d])?;
        let (v_s, v_l) = make_storage(&dev, DType::F16, &v, &[b, h_kv, s, d])?;

        let out = WgpuStorage::flash_attn(&q_s, &q_l, &k_s, &k_l, &v_s, &v_l, scale, true)?;
        assert_eq!(
            out.dtype,
            DType::F16,
            "flash_attn output dtype must match the input dtype"
        );
        let got = download_f32(&out)?;
        assert_eq!(got.len(), reference.len());
        for i in 0..got.len() {
            assert!(
                close(got[i], reference[i], 1e-2, 1e-2),
                "flash_attn_f16_gqa_causal mismatch at {i}: got {} ref {}",
                got[i],
                reference[i]
            );
        }
        Ok(())
    }

    /// BF16 sigmoid via the native packed-u32 kernel: bf16 input -> f32
    /// sigmoid -> RNE bf16, compared against a CPU sigmoid of the
    /// bf16-quantized input in f32.
    #[test]
    fn sigmoid_bf16_matches_cpu() -> Result<()> {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return Ok(()),
        };
        let shape = [32, 8];
        let n: usize = shape.iter().product();
        let mut vals = vec![0.0f32; n];
        fill(&mut vals, 24680);
        for x in vals.iter_mut() {
            *x *= 3.0; // widen the range so sigmoid isn't trivially linear
        }

        // CPU reference computed on the same bf16-quantized input.
        let cpu_dev = crate::Device::Cpu;
        let bf16_vals: Vec<f32> = crate::Tensor::from_vec(vals.clone(), &shape, &cpu_dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let reference: Vec<f32> = bf16_vals.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();

        let (src, layout) = make_storage(&dev, DType::BF16, &vals, &shape)?;
        let out = src.sigmoid(&layout)?;
        assert_eq!(out.dtype, DType::BF16, "sigmoid output dtype");
        let got = download_f32(&out)?;
        assert_eq!(got.len(), reference.len());
        for i in 0..got.len() {
            let rel = if reference[i].abs() > 0.0 {
                (got[i] - reference[i]).abs() / reference[i].abs()
            } else {
                (got[i] - reference[i]).abs()
            };
            assert!(
                close(got[i], reference[i], 2e-2, 2e-2),
                "sigmoid_bf16 mismatch at {i}: got {} ref {} rel {rel}",
                got[i],
                reference[i]
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_pool_tests {
    use super::*;
    use crate::test_utils::compare_f32_slices;

    /// Pool-specific tolerances: the CPU avg_pool2d reference accumulates in
    /// the storage dtype (f16/bf16), so over k-element windows the reference
    /// itself carries ~k*eps rounding noise. The F16/BF16 values come from the
    /// task spec (`~1e-2 / ~2e-2` relative); F32 stays tight.
    fn pool_tolerance(dtype: DType) -> (f64, f64) {
        match dtype {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (1e-2, 1e-2),
            DType::BF16 => (2e-2, 2e-2),
            _ => (1e-3, 1e-3),
        }
    }

    fn wgpu_device() -> Option<crate::Device> {
        match crate::Device::new_wgpu(0) {
            Ok(crate::Device::Wgpu(dev)) => Some(crate::Device::Wgpu(dev)),
            Ok(_) => {
                eprintln!("skipping wgpu pool test: unexpected device variant");
                None
            }
            Err(e) => {
                eprintln!("skipping wgpu pool test: {e}");
                None
            }
        }
    }

    fn wgpu_shader_f16(dev: &crate::Device) -> bool {
        match dev {
            crate::Device::Wgpu(dev) => dev.inner.features.contains(wgpu::Features::SHADER_F16),
            _ => false,
        }
    }

    fn gen_f32(n: usize, seed: u64) -> Vec<f32> {
        // Deterministic, well-scaled data that exercises negatives and ties for max.
        (0..n)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(2654435761).wrapping_add(seed * 97)) as f32
                    / 2_147_483_648.0;
                (x - 0.5) * 3.0
            })
            .collect()
    }

    /// Differential check of native pool2d (F16/BF16, no F32 hub) vs the CPU
    /// Tensor reference. `transpose_wh` makes the input non-contiguous by
    /// swapping the H/W strides (a metadata-only view).
    #[allow(clippy::too_many_arguments)]
    fn check_pool(
        label: &str,
        dtype: DType,
        max_pool: bool,
        data: Vec<f32>,
        shape: &[usize; 4],
        kernel: (usize, usize),
        stride: (usize, usize),
        transpose_wh: bool,
    ) {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        if dtype == DType::F16 && !wgpu_shader_f16(&gpu) {
            eprintln!("skipping {label}: wgpu shader-f16 unavailable");
            return;
        }
        let cpu_dev = crate::Device::Cpu;
        let gpu_t = crate::Tensor::from_vec(data.clone(), shape, &gpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let cpu_t = crate::Tensor::from_vec(data, shape, &cpu_dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let gpu_t = if transpose_wh {
            gpu_t.transpose(2, 3).unwrap()
        } else {
            gpu_t
        };
        let cpu_t = if transpose_wh {
            cpu_t.transpose(2, 3).unwrap()
        } else {
            cpu_t
        };
        let g_out = if max_pool {
            gpu_t.max_pool2d_with_stride(kernel, stride).unwrap()
        } else {
            gpu_t.avg_pool2d_with_stride(kernel, stride).unwrap()
        };
        let c_out = if max_pool {
            cpu_t.max_pool2d_with_stride(kernel, stride).unwrap()
        } else {
            cpu_t.avg_pool2d_with_stride(kernel, stride).unwrap()
        };
        assert_eq!(
            g_out.dims(),
            c_out.dims(),
            "{label}: shape mismatch gpu {:?} vs cpu {:?}",
            g_out.dims(),
            c_out.dims()
        );
        let g_vec = g_out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let c_vec = c_out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (atol, rtol) = pool_tolerance(dtype);
        let (max_abs, max_rel, _ulp, first_bad) = compare_f32_slices(&g_vec, &c_vec);
        if max_abs > atol && max_rel > rtol {
            let idx_info = match first_bad {
                Some(i) => format!(" first at {i}: gpu={:.6e} cpu={:.6e}", g_vec[i], c_vec[i]),
                None => String::new(),
            };
            panic!(
                "{label}: abs={max_abs:.2e} rel={max_rel:.2e} tol_abs={atol:.2e} tol_rel={rtol:.2e}{idx_info}"
            );
        }
    }

    /// BF16 max-pool through the native pool.wgsl (u32-word halves, CAS store).
    #[test]
    fn wgpu_pool_bf16_max_native() {
        for &shape in &[[1usize, 1, 4, 4], [2usize, 2, 4, 4], [1usize, 2, 5, 5]] {
            for kernel in [(2usize, 2usize), (3usize, 3usize)] {
                if shape[2] < kernel.0 || shape[3] < kernel.1 {
                    continue;
                }
                for stride in [(1usize, 1usize), (2usize, 2usize)] {
                    let label = format!("bf16 max_pool shape={shape:?} k={kernel:?} s={stride:?}");
                    check_pool(
                        &label,
                        DType::BF16,
                        true,
                        gen_f32(shape.iter().product::<usize>(), 11),
                        &shape,
                        kernel,
                        stride,
                        false,
                    );
                }
            }
        }
    }

    /// BF16 avg-pool: f32 accumulation + round-trip to BF16.
    #[test]
    fn wgpu_pool_bf16_avg_native() {
        for &shape in &[[1usize, 1, 4, 4], [2usize, 2, 6, 6], [1usize, 3, 5, 7]] {
            for kernel in [(2usize, 2usize), (3usize, 3usize)] {
                if shape[2] < kernel.0 || shape[3] < kernel.1 {
                    continue;
                }
                for stride in [(1usize, 1usize), (2usize, 2usize)] {
                    let label = format!("bf16 avg_pool shape={shape:?} k={kernel:?} s={stride:?}");
                    check_pool(
                        &label,
                        DType::BF16,
                        false,
                        gen_f32(shape.iter().product::<usize>(), 23),
                        &shape,
                        kernel,
                        stride,
                        false,
                    );
                }
            }
        }
    }

    /// Non-contiguous BF16 max-pool (H/W strides swapped).
    #[test]
    fn wgpu_pool_bf16_max_noncontig() {
        check_pool(
            "bf16 max_pool non-contig (2,1)/(2,1)",
            DType::BF16,
            true,
            gen_f32(2 * 2 * 4 * 5, 31),
            &[2usize, 2, 4, 5],
            (2usize, 2usize),
            (2usize, 1usize),
            true,
        );
    }

    /// F16 max-pool through native pool.wgsl (requires shader-f16).
    #[test]
    fn wgpu_pool_f16_max_native() {
        for &shape in &[[1usize, 1, 4, 4], [1usize, 2, 6, 6], [2usize, 1, 5, 5]] {
            for kernel in [(2usize, 2usize), (3usize, 3usize)] {
                if shape[2] < kernel.0 || shape[3] < kernel.1 {
                    continue;
                }
                for stride in [(1usize, 1usize), (2usize, 2usize)] {
                    let label = format!("f16 max_pool shape={shape:?} k={kernel:?} s={stride:?}");
                    check_pool(
                        &label,
                        DType::F16,
                        true,
                        gen_f32(shape.iter().product::<usize>(), 41),
                        &shape,
                        kernel,
                        stride,
                        false,
                    );
                }
            }
        }
    }

    /// F16 avg-pool with f32 accumulation, plus a non-contiguous case.
    #[test]
    fn wgpu_pool_f16_avg_native() {
        for &shape in &[[1usize, 1, 4, 4], [2usize, 2, 5, 5]] {
            for kernel in [(2usize, 2usize), (3usize, 3usize)] {
                if shape[2] < kernel.0 || shape[3] < kernel.1 {
                    continue;
                }
                for stride in [(1usize, 1usize), (2usize, 2usize)] {
                    let label = format!("f16 avg_pool shape={shape:?} k={kernel:?} s={stride:?}");
                    check_pool(
                        &label,
                        DType::F16,
                        false,
                        gen_f32(shape.iter().product::<usize>(), 53),
                        &shape,
                        kernel,
                        stride,
                        false,
                    );
                }
            }
        }
        check_pool(
            "f16 avg_pool non-contig (2,1)/(2,1)",
            DType::F16,
            false,
            gen_f32(2 * 2 * 4 * 5, 61),
            &[2usize, 2, 4, 5],
            (2usize, 2usize),
            (2usize, 1usize),
            true,
        );
    }

    /// Sanity: F32 still matches CPU through the legacy im2col path.
    #[test]
    fn wgpu_pool_f32_max_avg_sanity() {
        check_pool(
            "f32 max_pool sanity",
            DType::F32,
            true,
            gen_f32(2 * 2 * 4 * 4, 71),
            &[2usize, 2, 4, 4],
            (2usize, 2usize),
            (2usize, 2usize),
            false,
        );
        check_pool(
            "f32 avg_pool sanity",
            DType::F32,
            false,
            gen_f32(2 * 2 * 4 * 4, 73),
            &[2usize, 2, 4, 4],
            (2usize, 2usize),
            (2usize, 2usize),
            false,
        );
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_conv_tests {
    use crate::test_utils::{compare_f32_slices, diff_tolerance};
    use crate::{DType, Device, Result, Tensor};

    fn wgpu_device() -> Device {
        Device::new_wgpu(0).expect("wgpu device")
    }

    fn gen_f32(shape: &[usize], seed: u64) -> Vec<f32> {
        let n: usize = shape.iter().product();
        (0..n)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed);
                let v = ((x >> 33) as i32 as f32) / 1.0e9;
                v * 3.0 - 1.5
            })
            .collect()
    }

    /// Differential check vs a high-precision CPU reference.
    ///
    /// Semantic under test: native F16/BF16 conv keeps inputs in the native
    /// dtype, accumulates in f32, rounds the result back to the native dtype
    /// (CUDA parity). The CPU reference therefore:
    ///   * round-trips the inputs through the target dtype (so GPU and CPU
    ///     compute on the same quantized inputs), and
    ///   * rounds the output back through the target dtype before comparison,
    ///     leaving only f32 accumulation-order error.
    ///
    /// CPU conv itself runs in F32 (sidesteps the CPU BF16 matmul gap).
    /// `reference == true` selects the CPU reference path.
    ///
    /// `tol_override`: optional (atol, rtol) replacing diff_tolerance — used
    /// by the scatter-decomposed transposes whose multiple native-dtype
    /// roundings (matmul stage → mask-mul → index_add) widen the band beyond
    /// the fused direct conv.
    fn check_conv<F>(name: &str, dtype: DType, tol_override: Option<(f64, f64)>, f: F)
    where
        F: Fn(&Device, bool) -> Result<Tensor>,
    {
        let cpu_t = match f(&Device::Cpu, true) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("skipping {name} {dtype:?}: cpu ref failed: {e}");
                return;
            }
        };
        let gpu_t = match f(&wgpu_device(), false) {
            Ok(t) => t,
            Err(e) => panic!("{name} {dtype:?} gpu op failed: {e}"),
        };
        let cpu_dim = cpu_t.dims().to_vec();
        let gpu_dim = gpu_t.dims().to_vec();
        assert!(
            cpu_dim == gpu_dim,
            "{name} {dtype:?} dims {cpu_dim:?} vs {gpu_dim:?}"
        );
        let cpu_v: Vec<f32> = cpu_t
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .expect("cpu f32 vec");
        let gpu_v: Vec<f32> = gpu_t
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .expect("gpu f32 vec");
        let (max_abs, max_rel, _ulp, first_bad) = compare_f32_slices(&gpu_v, &cpu_v);
        let (atol, rtol) = match tol_override {
            Some(t) => t,
            None => diff_tolerance(dtype),
        };
        if max_abs > atol && max_rel > rtol {
            let idx_info = match first_bad {
                Some(i) => format!(" first at {i}: gpu={:.6e} cpu={:.6e}", gpu_v[i], cpu_v[i]),
                None => String::new(),
            };
            panic!(
                "{name} {dtype:?} out of tol: abs={max_abs:.2e} rel={max_rel:.2e} \
                 tol_abs={atol:.2e} tol_rel={rtol:.2e}{idx_info}"
            );
        }
    }

    /// Apply the native-dtype quantization that the GPU kernel sees. In
    /// reference mode the tensor stays f32 but is rounded through the target
    /// dtype so CPU and GPU compare on identical inputs.
    fn prepare(dtype: DType, reference: bool, t: Tensor) -> Result<Tensor> {
        if reference {
            if dtype == DType::F32 {
                Ok(t)
            } else {
                t.to_dtype(dtype).and_then(|t| t.to_dtype(DType::F32))
            }
        } else {
            t.to_dtype(dtype)
        }
    }

    /// Round an f32 result back to the native dtype then back to f32
    /// (reference-side single rounding mirroring the GPU store).
    fn round_out(dtype: DType, reference: bool, out: Tensor) -> Result<Tensor> {
        if reference && dtype != DType::F32 {
            out.to_dtype(dtype).and_then(|t| t.to_dtype(DType::F32))
        } else {
            Ok(out)
        }
    }

    #[test]
    fn wgpu_conv2d_f16_bf16_native() {
        // padding>0, stride>1, dilation>1, groups=1.
        let input_shape = [1, 2, 6, 6];
        let kernel_shape = [3, 2, 3, 3];
        for dtype in [DType::F16, DType::BF16] {
            check_conv("conv2d_native", dtype, None, |dev, reference| {
                let x = Tensor::from_vec(gen_f32(&input_shape, 42), input_shape.to_vec(), dev)?;
                let w = Tensor::from_vec(gen_f32(&kernel_shape, 137), kernel_shape.to_vec(), dev)?;
                let x = prepare(dtype, reference, x)?;
                let w = prepare(dtype, reference, w)?;
                let out = x.conv2d(&w, 1, 2, 2, 1)?;
                round_out(dtype, reference, out)
            });
        }
    }

    #[test]
    fn wgpu_conv2d_f16_bf16_non_contiguous() {
        // Input carved from a wider buffer (non-contiguous last-dim view) so
        // the shader must follow strided element access.
        let kernel_shape = [2, 2, 3, 3];
        for dtype in [DType::F16, DType::BF16] {
            check_conv("conv2d_noncontig", dtype, None, |dev, reference| {
                let wide_shape = [1, 2, 6, 10];
                let mut x = Tensor::from_vec(gen_f32(&wide_shape, 7), wide_shape.to_vec(), dev)?;
                x = x.narrow(3, 1, 6)?;
                let w = Tensor::from_vec(gen_f32(&kernel_shape, 99), kernel_shape.to_vec(), dev)?;
                let x = prepare(dtype, reference, x)?;
                let w = prepare(dtype, reference, w)?;
                let out = x.conv2d(&w, 0, 2, 1, 1)?;
                round_out(dtype, reference, out)
            });
        }
    }

    #[test]
    fn wgpu_conv1d_f16_bf16_native() {
        let input_shape = [2, 3, 16];
        let kernel_shape = [4, 3, 3];
        for dtype in [DType::F16, DType::BF16] {
            check_conv("conv1d_native", dtype, None, |dev, reference| {
                let x = Tensor::from_vec(gen_f32(&input_shape, 5), input_shape.to_vec(), dev)?;
                let w = Tensor::from_vec(gen_f32(&kernel_shape, 17), kernel_shape.to_vec(), dev)?;
                let x = prepare(dtype, reference, x)?;
                let w = prepare(dtype, reference, w)?;
                let out = x.conv1d(&w, 2, 2, 1, 1)?;
                round_out(dtype, reference, out)
            });
        }
    }

    #[test]
    fn wgpu_conv_transpose2d_f16_bf16_native() {
        let input_shape = [1, 2, 5, 5];
        let kernel_shape = [2, 3, 3, 3];
        // Scatter-decomposed transpose rounds to the native dtype in the
        // matmul stage, the mask-mul, and index_add (3 roundings vs the fused
        // direct conv's single store). Allow a band proportional to ~2 BF16
        // ulps at the output magnitude instead of the tight fused-conv tol.
        let tol = |dtype| match dtype {
            DType::F16 => (4e-2, 4e-2),
            DType::BF16 => (1.5e-1, 6e-2),
            _ => (1e-3, 1e-3),
        };
        for dtype in [DType::F16, DType::BF16] {
            check_conv(
                "conv_transpose2d_native",
                dtype,
                Some(tol(dtype)),
                |dev, reference| {
                    let x = Tensor::from_vec(gen_f32(&input_shape, 21), input_shape.to_vec(), dev)?;
                    let w =
                        Tensor::from_vec(gen_f32(&kernel_shape, 63), kernel_shape.to_vec(), dev)?;
                    let x = prepare(dtype, reference, x)?;
                    let w = prepare(dtype, reference, w)?;
                    let out = x.conv_transpose2d(&w, 1, 0, 2, 1)?;
                    round_out(dtype, reference, out)
                },
            );
        }
    }

    #[test]
    fn wgpu_conv_transpose1d_f16_bf16_native() {
        let input_shape = [1, 2, 7];
        let kernel_shape = [2, 3, 3];
        let tol = |dtype| match dtype {
            DType::F16 => (4e-2, 4e-2),
            DType::BF16 => (1.5e-1, 6e-2),
            _ => (1e-3, 1e-3),
        };
        for dtype in [DType::F16, DType::BF16] {
            check_conv(
                "conv_transpose1d_native",
                dtype,
                Some(tol(dtype)),
                |dev, reference| {
                    let x = Tensor::from_vec(gen_f32(&input_shape, 31), input_shape.to_vec(), dev)?;
                    let w =
                        Tensor::from_vec(gen_f32(&kernel_shape, 47), kernel_shape.to_vec(), dev)?;
                    let x = prepare(dtype, reference, x)?;
                    let w = prepare(dtype, reference, w)?;
                    let out = x.conv_transpose1d(&w, 1, 0, 2, 1, 1)?;
                    round_out(dtype, reference, out)
                },
            );
        }
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_paged_fa_tests {
    use super::*;

    fn wgpu_device() -> Option<WgpuDevice> {
        match crate::Device::new_wgpu(0) {
            Ok(crate::Device::Wgpu(dev)) => Some(dev),
            Ok(_) => {
                eprintln!("skipping wgpu paged flash_attn: unexpected device variant");
                None
            }
            Err(e) => {
                eprintln!("skipping wgpu paged flash_attn: {e}");
                None
            }
        }
    }

    /// Deterministic pseudo-random fill in [-1, 1).
    fn fill(vals: &mut [f32], seed: u64) {
        let mut s = seed;
        for x in vals.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *x = (((s >> 33) as f32) / (1u64 << 31) as f32) - 1.0;
        }
    }

    /// Deterministic LCG permutation of 0..n. Used to scatter block numbers so
    /// that a sequence's pages are not laid out at consecutive blocks.
    fn permute(n: usize, seed: u64) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        let mut s = seed;
        for i in (1..n).rev() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((s >> 33) as usize) % (i + 1);
            v.swap(i, j);
        }
        v
    }

    #[allow(clippy::too_many_arguments)]
    /// Independent CPU reference for the paged layout: k/v are laid out as
    /// (num_blocks, page_block_size, h_kv, head_dim) and each KV position of a
    /// sequence is reached through block_table (with "holes" allowed).
    fn reference_paged(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        cu_q: &[i32],
        cu_k: &[i32],
        block_table: &[i32],
        max_blocks: usize,
        h_q: usize,
        h_kv: usize,
        d: usize,
        dv: usize,
        page_block_size: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let batch = cu_q.len() - 1;
        let total_q = cu_q[batch] as usize;
        let mut out = vec![0.0f32; total_q * h_q * dv];
        for row in 0..total_q {
            let mut b = 0usize;
            for bb in 0..batch {
                if (cu_q[bb + 1] as usize) <= row {
                    b = bb + 1;
                }
            }
            let q_local = row - cu_q[b] as usize;
            let kv_lo = cu_k[b] as usize;
            let kv_hi = cu_k[b + 1] as usize;
            for h in 0..h_q {
                let h_kv_idx = h * h_kv / h_q;
                let mut scores = Vec::new();
                let mut kv_rows = Vec::new();
                for kv in kv_lo..kv_hi {
                    let k_local = kv - kv_lo;
                    if causal && q_local < k_local {
                        continue;
                    }
                    let page_idx = k_local / page_block_size;
                    let page_row = k_local % page_block_size;
                    let blk = block_table[b * max_blocks + page_idx];
                    let kv_row = blk as usize * page_block_size + page_row;
                    let mut s = 0.0f32;
                    for dd in 0..d {
                        s += q[row * h_q * d + h * d + dd] * k[(kv_row * h_kv + h_kv_idx) * d + dd];
                    }
                    scores.push(s * scale);
                    kv_rows.push(kv_row);
                }
                if scores.is_empty() {
                    continue;
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &scores {
                    sum += (s - m).exp();
                }
                let inv = 1.0 / sum;
                for (i, kv_row) in kv_rows.iter().enumerate() {
                    let w = (scores[i] - m).exp() * inv;
                    for dd in 0..dv {
                        out[row * h_q * dv + h * dv + dd] +=
                            w * v[(kv_row * h_kv + h_kv_idx) * dv + dd];
                    }
                }
            }
        }
        out
    }

    fn close(a: f32, b: f32, rtol: f32, atol: f32) -> bool {
        let diff = (a - b).abs();
        diff <= atol + rtol * a.abs().max(b.abs())
    }

    fn download_f32(storage: &WgpuStorage) -> Result<Vec<f32>> {
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F32(v) => Ok(v),
            CpuStorage::F16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            CpuStorage::BF16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            other => Err(Error::Msg(format!("expected float dtype, got {:?}", other)).bt()),
        }
    }

    fn make_storage(
        dev: &WgpuDevice,
        dtype: DType,
        data: &[f32],
        shape: &[usize],
    ) -> Result<(WgpuStorage, Layout)> {
        let shape = Shape::from_dims(shape);
        let f32_storage = dev.storage_from_slice(data)?;
        let storage = if dtype == DType::F32 {
            f32_storage
        } else {
            f32_storage.to_dtype(&Layout::contiguous(shape.clone()), dtype)?
        };
        Ok((storage, Layout::contiguous(shape)))
    }

    #[allow(clippy::too_many_arguments)]
    /// Core checker: builds a paged KV cache from an explicit block table and
    /// compares the wgpu result against the CPU reference.
    fn check_paged_case_with_table(
        dev: &WgpuDevice,
        dtype: DType,
        seqlens_q: &[usize],
        seqlens_k: &[usize],
        block_table: &[i32],
        num_blocks: usize,
        max_blocks: usize,
        h_q: usize,
        h_kv: usize,
        d: usize,
        dv: usize,
        page_block_size: usize,
        scale: f32,
        causal: bool,
        rtol: f32,
        atol: f32,
    ) -> Result<()> {
        let batch = seqlens_q.len();
        let mut cu_q = vec![0i32; batch + 1];
        let mut cu_k = vec![0i32; batch + 1];
        for i in 0..batch {
            cu_q[i + 1] = cu_q[i] + seqlens_q[i] as i32;
            cu_k[i + 1] = cu_k[i] + seqlens_k[i] as i32;
        }
        assert_eq!(
            block_table.len(),
            batch * max_blocks,
            "block_table length mismatch"
        );
        let total_q = cu_q[batch] as usize;
        let num_rows = num_blocks * page_block_size;
        let mut q = vec![0.0f32; total_q * h_q * d];
        let mut k = vec![0.0f32; num_rows * h_kv * d];
        let mut v = vec![0.0f32; num_rows * h_kv * dv];
        fill(&mut q, 12345);
        fill(&mut k, 777);
        fill(&mut v, 999);

        let reference = reference_paged(
            &q,
            &k,
            &v,
            &cu_q,
            &cu_k,
            block_table,
            max_blocks,
            h_q,
            h_kv,
            d,
            dv,
            page_block_size,
            scale,
            causal,
        );

        let (q_s, q_l) = make_storage(dev, dtype, &q, &[total_q, h_q, d])?;
        let (k_s, k_l) = make_storage(dev, dtype, &k, &[num_blocks, page_block_size, h_kv, d])?;
        let (v_s, v_l) = make_storage(dev, dtype, &v, &[num_blocks, page_block_size, h_kv, dv])?;
        let cu_q_s = dev.storage_from_slice(&cu_q)?;
        let cu_k_s = dev.storage_from_slice(&cu_k)?;
        let bt_s = dev.storage_from_slice(block_table)?;
        let bt_l = Layout::contiguous(Shape::from_dims(&[batch, max_blocks]));
        let max_q = seqlens_q.iter().copied().max().unwrap_or(1);
        let max_k = seqlens_k.iter().copied().max().unwrap_or(1);

        let out = q_s.flash_attn_paged(
            &q_l,
            &k_s,
            &k_l,
            &v_s,
            &v_l,
            &cu_q_s,
            &cu_k_s,
            &bt_s,
            &bt_l,
            page_block_size,
            max_q,
            max_k,
            scale,
            causal,
        )?;
        assert!(out.dtype == dtype, "output dtype mismatch");
        let got = download_f32(&out)?;
        assert!(
            got.len() == reference.len(),
            "output length mismatch: {} vs {}",
            got.len(),
            reference.len()
        );
        for i in 0..got.len() {
            let rel = if reference[i].abs() > 0.0 {
                (got[i] - reference[i]).abs() / reference[i].abs()
            } else {
                (got[i] - reference[i]).abs()
            };
            assert!(
                close(got[i], reference[i], rtol, atol),
                "flash_attn_paged mismatch at {i}: got {} ref {} rel {} (rtol {rtol})",
                got[i],
                reference[i],
                rel
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Builds a paged KV cache with a scattered (non-consecutive) block table
    /// and runs the CPU-reference comparison.
    fn check_paged_case(
        dev: &WgpuDevice,
        dtype: DType,
        seqlens_q: &[usize],
        seqlens_k: &[usize],
        h_q: usize,
        h_kv: usize,
        d: usize,
        dv: usize,
        page_block_size: usize,
        scale: f32,
        causal: bool,
        rtol: f32,
        atol: f32,
    ) -> Result<()> {
        let batch = seqlens_q.len();
        let total_pages: usize = seqlens_k.iter().map(|l| l.div_ceil(page_block_size)).sum();
        // A few spare blocks so part of the pool is unused ("holes").
        let num_blocks = total_pages + 4;
        let max_blocks = seqlens_k
            .iter()
            .map(|l| l.div_ceil(page_block_size))
            .max()
            .unwrap_or(1);
        let perm = permute(num_blocks, 42);
        let mut block_table = vec![0i32; batch * max_blocks];
        let mut next = 0usize;
        for b in 0..batch {
            let pages = seqlens_k[b].div_ceil(page_block_size);
            for i in 0..pages {
                block_table[b * max_blocks + i] = perm[next] as i32;
                next += 1;
            }
        }
        check_paged_case_with_table(
            dev,
            dtype,
            seqlens_q,
            seqlens_k,
            &block_table,
            num_blocks,
            max_blocks,
            h_q,
            h_kv,
            d,
            dv,
            page_block_size,
            scale,
            causal,
            rtol,
            atol,
        )
    }

    #[test]
    fn paged_f32_two_seqs_multi_page_non_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // kv lengths are neither multiples of page_block_size=32 (partial last
        // page) nor confined to a single page (3 and 2 pages per sequence).
        check_paged_case(
            &dev,
            DType::F32,
            &[64, 20],
            &[80, 40],
            2,
            2,
            64,
            64,
            32,
            1.0 / 8.0,
            false,
            1e-4,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn paged_f32_two_seqs_causal_multi_page() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // causal: q sequences [50, 33], kv [80, 40]; trailing KV positions
        // must be masked out within each sequence.
        check_paged_case(
            &dev,
            DType::F32,
            &[50, 33],
            &[80, 40],
            2,
            2,
            64,
            64,
            32,
            1.0 / 8.0,
            true,
            1e-4,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn paged_f32_gqa() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // GQA: h_q=2 with a single KV head, causal multi-page.
        check_paged_case(
            &dev,
            DType::F32,
            &[64, 20],
            &[80, 40],
            2,
            1,
            64,
            64,
            32,
            1.0 / 8.0,
            true,
            1e-4,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn paged_f32_explicit_holes() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // Explicitly scattered block numbers (seq0 pages at 7, 3, 1; seq1 at
        // 5, 2; blocks 0, 4, 6 unused) — the defining difference vs dense KV.
        // head_dim_v=32 differs from d to exercise V addressing separately.
        let seqlens_q = [50usize, 20];
        let seqlens_k = [80usize, 33];
        let block_table = [7i32, 3, 1, 5, 2, 0];
        check_paged_case_with_table(
            &dev,
            DType::F32,
            &seqlens_q,
            &seqlens_k,
            &block_table,
            8,
            3,
            2,
            2,
            64,
            32,
            32,
            1.0 / 8.0,
            false,
            1e-4,
            1e-6,
        )
        .unwrap();
    }

    #[test]
    fn paged_f16_causal() {
        let dev = match wgpu_device() {
            Some(d) => d,
            None => return,
        };
        // F16 goes through the host-side F32 compute hub (same as varlen).
        check_paged_case(
            &dev,
            DType::F16,
            &[50, 20],
            &[80, 40],
            2,
            2,
            64,
            64,
            32,
            1.0 / 8.0,
            true,
            2e-2,
            1e-3,
        )
        .unwrap();
    }
}

#[cfg(test)]
mod wgpu_quantize_tests {
    use crate::quantized::{GgmlDType, QTensor};
    use crate::{Device, Tensor};

    /// Fixed-seed LCG span in [-1.5, ~4.9) with sign flips and odd-ish lengths.
    fn lcg_f32(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed);
                let u = ((x >> 33) as i32 as f32) / 1.0e9;
                u * 3.0 - 1.5
            })
            .collect()
    }

    /// Q8_0 GPU quantize must emit the exact same bytes as the CPU path and
    /// dequantize within tolerance (documented: byte-identical for Q8_0).
    #[test]
    fn quantize_q8_0_matches_cpu_bytes() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only (Tensor::quantize contract)
        let xs = lcg_f32(n, 0x0123_4567);
        let t_gpu = Tensor::from_vec(xs, n, &wgpu)?;
        let t_cpu = Tensor::from_vec(lcg_f32(n, 0x0123_4567), n, &cpu)?;
        let q_gpu = QTensor::quantize(&t_gpu, GgmlDType::Q8_0)?;
        let q_cpu = QTensor::quantize(&t_cpu, GgmlDType::Q8_0)?;
        assert_eq!(q_gpu.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_gpu = q_gpu.dequantize(&wgpu)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_gpu.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }
    /// Q4_0 GPU quantize must emit the exact same bytes as the CPU path
    /// (documented: byte-identical for Q4_0) and dequantize within tolerance.
    #[test]
    fn quantize_q4_0_matches_cpu_bytes() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 5 * 32; // non-power-of-2, whole blocks only
        let xs = lcg_f32(n, 0x89ab_cdef);
        let t_gpu = Tensor::from_vec(xs, n, &wgpu)?;
        let t_cpu = Tensor::from_vec(lcg_f32(n, 0x89ab_cdef), n, &cpu)?;
        let q_gpu = QTensor::quantize(&t_gpu, GgmlDType::Q4_0)?;
        let q_cpu = QTensor::quantize(&t_cpu, GgmlDType::Q4_0)?;
        assert_eq!(q_gpu.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_gpu = q_gpu.dequantize(&wgpu)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_gpu.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    /// 128 elements = 4 blocks of 32. Sewn blocks carry byte-parity worst cases:
    /// exact duplicates, +-0.0 min/max ties (minNum keeps -0.0, maxNum keeps
    /// +0.0) and first-occurrence absmax ties (Q5_0 selects the *first* element
    /// of a tied |x|). Each block is padded to 32 with a band that never
    /// overrides the block's intended extrema.
    fn quant_tie_fixture(dtype: GgmlDType) -> Vec<f32> {
        fn fill(xs: &mut Vec<f32>, lo: f32, span: f32) {
            while !xs.len().is_multiple_of(32) {
                let i = xs.len();
                xs.push(lo + (i % 7) as f32 * span / 6.0);
            }
        }
        let mut xs = Vec::with_capacity(128);
        // Block 0: straight-line values, distinct.
        for i in 0..32 {
            xs.push((i as f32) * 0.19 - 2.0);
        }
        // Block 1: max tie between +0.0 and -0.0 (maxNum keeps +0.0),
        // min -2.5. Fill stays strictly negative, above the min.
        xs.extend_from_slice(&[0.0, -0.0, -2.5, -1.25]);
        fill(&mut xs, -2.25, 1.75);
        // Block 2: min tie between +0.0 and -0.0 so m must be f16(-0.0) =
        // 0x8000. Fill stays strictly positive.
        xs.extend_from_slice(&[1.0, -0.0, 0.0, 2.0]);
        fill(&mut xs, 0.25, 2.0);
        // Block 3: format-specific tie cases.
        match dtype {
            GgmlDType::Q5_0 => {
                xs.extend_from_slice(&[3.0, -3.0, 1.0, -1.0, 2.5, -0.0, 0.0, -0.25]);
            }
            _ => {
                xs.extend_from_slice(&[3.0, 3.0, -3.0, -3.0, 0.5, 0.5, -0.0, 0.0]);
            }
        }
        fill(&mut xs, 0.25, 2.0);
        assert_eq!(xs.len(), 128);
        xs
    }

    /// Q4_1 GPU quantize must emit the exact same bytes as the CPU path
    /// (documented: byte-identical for Q4_1) and dequantize within tolerance.
    #[test]
    fn quantize_q4_1_matches_cpu_bytes() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only
        let xs = lcg_f32(n, 0xfeed_4e11);
        let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
        let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
        let q_gpu = QTensor::quantize(&t_gpu, GgmlDType::Q4_1)?;
        let q_cpu = QTensor::quantize(&t_cpu, GgmlDType::Q4_1)?;
        assert_eq!(q_gpu.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_gpu = q_gpu.dequantize(&wgpu)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_gpu.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    /// Q5_0 GPU quantize must emit the exact same bytes as the CPU path
    /// (documented: byte-identical for Q5_0) and dequantize within tolerance.
    #[test]
    fn quantize_q5_0_matches_cpu_bytes() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 5 * 32; // non-power-of-2, whole blocks only
        let xs = lcg_f32(n, 0xfeed_5e0d);
        let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
        let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
        let q_gpu = QTensor::quantize(&t_gpu, GgmlDType::Q5_0)?;
        let q_cpu = QTensor::quantize(&t_cpu, GgmlDType::Q5_0)?;
        assert_eq!(q_gpu.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_gpu = q_gpu.dequantize(&wgpu)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_gpu.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    /// Q5_1 GPU quantize must emit the exact same bytes as the CPU path
    /// (documented: byte-identical for Q5_1) and dequantize within tolerance.
    #[test]
    fn quantize_q5_1_matches_cpu_bytes() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only
        let xs = lcg_f32(n, 0xfeed_5e11);
        let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
        let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
        let q_gpu = QTensor::quantize(&t_gpu, GgmlDType::Q5_1)?;
        let q_cpu = QTensor::quantize(&t_cpu, GgmlDType::Q5_1)?;
        assert_eq!(q_gpu.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_gpu = q_gpu.dequantize(&wgpu)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_gpu.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    /// Large input spanning many workgroups (4608 = 144 blocks = 18 wgs of 8
    /// blocks). Single-workgroup fixtures hide block-indexing bugs (see the
    /// c91c7daf wgpu fix), so this stays mandatory.
    #[test]
    fn quantize_dm_large_multi_workgroup_matches_cpu() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        for (dtype, seed) in [
            (GgmlDType::Q4_1, 0x0de0_4111),
            (GgmlDType::Q5_0, 0x0de0_5000),
            (GgmlDType::Q5_1, 0x0de0_5111),
        ] {
            let n = 4608;
            let xs = lcg_f32(n, seed);
            let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
            let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
            let q_gpu = QTensor::quantize(&t_gpu, dtype)?;
            let q_cpu = QTensor::quantize(&t_cpu, dtype)?;
            assert_eq!(
                q_gpu.data()?.as_ref(),
                q_cpu.data()?.as_ref(),
                "{dtype:?} GPU quantize bytes differ from CPU at n={n}",
            );
        }
        Ok(())
    }

    /// Byte-level min/max and absmax tie semantics (incl. +-0.0) must be
    /// identical on device for Q4_1/Q5_0/Q5_1.
    #[test]
    fn quantize_ties_and_zero_bytes_match_cpu() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        for dtype in [GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1] {
            let xs = quant_tie_fixture(dtype);
            let n = xs.len();
            let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
            let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
            let q_gpu = QTensor::quantize(&t_gpu, dtype)?;
            let q_cpu = QTensor::quantize(&t_cpu, dtype)?;
            assert_eq!(
                q_gpu.data()?.as_ref(),
                q_cpu.data()?.as_ref(),
                "{dtype:?} GPU quantize bytes differ from CPU for tie/zero fixture",
            );
        }
        Ok(())
    }

    /// Not a whole number of blocks: the GPU fast-path guard does not apply
    /// and the documented CPU path governs, so both devices must surface
    /// identical behavior (same error via QTensor::quantize).
    #[test]
    fn quantize_non_multiple_takes_cpu_behavior() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let n = 3 * 32 + 4; // not a multiple of any quantized block size
        for dtype in [GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1] {
            let xs = lcg_f32(n, 0xcafe_70dd);
            let t_gpu = Tensor::from_vec(xs.clone(), n, &wgpu)?;
            let t_cpu = Tensor::from_vec(xs, n, &cpu)?;
            let err_gpu = QTensor::quantize(&t_gpu, dtype).unwrap_err();
            let err_cpu = QTensor::quantize(&t_cpu, dtype).unwrap_err();
            assert_eq!(
                err_gpu.to_string(),
                err_cpu.to_string(),
                "{dtype:?} non-multiple input diverged from the documented CPU path",
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod wgpu_contiguous_view_tests {
    use super::*;
    use crate::backend::BackendDevice;
    use crate::{DType, Device, Layout, Shape, Tensor};

    /// A contiguous offset-0 prefix view must not share the full backing buffer:
    /// whole-buffer bindings would bind the whole table (potentially exceeding
    /// `max_storage_buffer_binding_size`). Whole-storage views stay zero-copy.
    #[test]
    fn prefix_view_materializes_exact_size_buffer() -> crate::Result<()> {
        let device = WgpuDevice::new(0)?;
        let table_shape = Shape::from((64usize, 32usize));
        let storage = device.zeros_impl(&table_shape, DType::F32)?;
        let full_layout = Layout::contiguous(table_shape.clone());
        let prefix_layout = full_layout.narrow(0, 0, 4)?;
        assert!(prefix_layout.is_contiguous() && prefix_layout.start_offset() == 0);
        assert!(storage.share_contiguous(&prefix_layout).is_none());
        let (prefix, prefix_l) = storage.materialize_contiguous(&prefix_layout)?;
        assert_eq!(prefix.count, 4 * 32);
        assert_eq!(prefix.dtype, DType::F32);
        assert_eq!(prefix.buffer.size() as usize, 4 * 32 * 4);
        assert!(!Arc::ptr_eq(&prefix.buffer, &storage.buffer));
        assert_eq!(prefix_l.shape(), &Shape::from((4usize, 32usize)));
        let shared = storage
            .share_contiguous(&full_layout)
            .expect("whole-storage view shares");
        assert_eq!(shared.count, 64 * 32);
        assert!(Arc::ptr_eq(&shared.buffer, &storage.buffer));
        Ok(())
    }

    #[test]
    fn prefix_view_index_select_matches_cpu() -> crate::Result<()> {
        let wgpu = Device::new_wgpu(0)?;
        let cpu = Device::Cpu;
        let (rows, cols) = (64usize, 32usize);
        let data: Vec<f32> = (0..rows * cols).map(|i| i as f32 * 0.25).collect();
        let cpu_t = Tensor::from_vec(data.clone(), (rows, cols), &cpu)?;
        let gpu_t = Tensor::from_vec(data, (rows, cols), &wgpu)?;
        let prefix = gpu_t.narrow(0, 0, 4)?;
        let ids_cpu = Tensor::new(vec![0u32, 2, 3], &cpu)?;
        let ids_gpu = Tensor::new(vec![0u32, 2, 3], &wgpu)?;
        let exp = cpu_t
            .narrow(0, 0, 4)?
            .index_select(&ids_cpu, 0)?
            .to_vec2::<f32>()?;
        let got = prefix
            .index_select(&ids_gpu, 0)?
            .to_device(&cpu)?
            .to_vec2::<f32>()?;
        assert_eq!(exp, got);
        Ok(())
    }

    #[test]
    fn ggml_rope_rejects_odd_element_count() -> crate::Result<()> {
        let device = WgpuDevice::new(0)?;
        let src = device.storage_from_slice(&[1f32, 2., 3.])?;
        let src_l = Layout::contiguous(Shape::from((3usize,)));
        let pos = device.storage_from_slice(&[0i32])?;
        let pos_l = Layout::contiguous(Shape::from((1usize,)));
        let err = src
            .ggml_rope(&src_l, &pos, &pos_l, 3, 10000.0, 0)
            .unwrap_err();
        assert!(
            err.to_string().contains("even element count"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_cast_shader_tests {
    use super::*;
    use crate::{Device, Tensor};
    use half::{bf16, f16};

    const CAST_SRC: [DType; 8] = [
        DType::I64,
        DType::I16,
        DType::I32,
        DType::U32,
        DType::U8,
        DType::F32,
        DType::F16,
        DType::BF16,
    ];
    const CAST_DST: [DType; 8] = [
        DType::I32,
        DType::I16,
        DType::I64,
        DType::U32,
        DType::U8,
        DType::F32,
        DType::F16,
        DType::BF16,
    ];

    #[test]
    fn emulated_cast_shaders_generate_for_all_pairs() {
        for src in CAST_SRC {
            for dst in CAST_DST {
                let s = emulated_cast_wgsl(src, dst)
                    .unwrap_or_else(|e| panic!("{src:?}->{dst:?}: {e}"));
                assert!(s.contains("fn main"), "{src:?}->{dst:?} missing main");
                assert!(!s.contains("{load}"), "{src:?}->{dst:?} placeholder leak");
                assert!(!s.contains("{conv_"), "{src:?}->{dst:?} placeholder leak");
                assert!(!s.contains("{{"), "{src:?}->{dst:?} unescaped brace");
                assert!(!s.contains("}}"), "{src:?}->{dst:?} unescaped brace");
            }
        }
    }

    #[test]
    fn i64_source_uses_exact_paths() {
        let f32s = emulated_cast_wgsl(DType::I64, DType::F32).unwrap();
        assert!(f32s.contains("i64_to_f32(lo, hi)"));
        assert!(f32s.contains("fn i64_to_f32"));
        for dst in [DType::I32, DType::I16, DType::U32, DType::U8, DType::I64] {
            let s = emulated_cast_wgsl(DType::I64, dst).unwrap();
            assert!(
                !s.contains("i64_to_f32"),
                "I64->{dst:?} must not round through f32"
            );
        }
        assert!(emulated_cast_wgsl(DType::I64, DType::I32)
            .unwrap()
            .contains("bitcast<i32>(lo)"));
        assert!(emulated_cast_wgsl(DType::I64, DType::I16)
            .unwrap()
            .contains("let lane = lo;"));
        assert!(emulated_cast_wgsl(DType::I64, DType::U32)
            .unwrap()
            .contains("dst[i] = lo;"));
        assert!(emulated_cast_wgsl(DType::I64, DType::U8)
            .unwrap()
            .contains("let out_b = lo & 0xffu;"));
        assert!(emulated_cast_wgsl(DType::I64, DType::I64)
            .unwrap()
            .contains("dst[2u * i] = lo;"));
    }

    #[test]
    fn i16_source_sign_extends_into_lo_and_hi() {
        let s = emulated_cast_wgsl(DType::I16, DType::I64).unwrap();
        assert!(s.contains("let lo = bitcast<u32>(sw);"));
        assert!(s.contains("let hi = select(0u, 0xffffffffu, sw < 0);"));
        assert!(s.contains("dst[2u * i] = lo;"));
        assert!(emulated_cast_wgsl(DType::I16, DType::U32)
            .unwrap()
            .contains("dst[i] = lo;"));
        assert!(emulated_cast_wgsl(DType::I16, DType::U8)
            .unwrap()
            .contains("lo & 0xffu"));
        assert!(emulated_cast_wgsl(DType::I16, DType::I32)
            .unwrap()
            .contains("bitcast<i32>(lo)"));
    }

    #[test]
    fn float_to_int_uses_saturating_helpers() {
        for src in [DType::F32, DType::F16, DType::BF16] {
            for (dst, call) in [
                (DType::I32, "f32_to_i32_sat(v)"),
                (DType::I16, "f32_to_i16_sat(v)"),
                (DType::U32, "f32_to_u32_sat(v)"),
                (DType::U8, "f32_to_u8_sat(v)"),
                (DType::I64, "f32_to_i64_words(v)"),
            ] {
                let s = emulated_cast_wgsl(src, dst).unwrap();
                assert!(s.contains(call), "{src:?}->{dst:?} missing {call}");
                assert!(
                    s.contains("f32_is_nan(v)"),
                    "{src:?}->{dst:?} missing NaN guard"
                );
            }
        }
        // Native cpy shader float -> int paths must also use saturating helpers.
        for (src, dst) in [
            (DType::F32, DType::I32),
            (DType::F32, DType::U32),
            (DType::F16, DType::I32),
            (DType::F16, DType::U32),
        ] {
            let s = copy_shader(src, dst).unwrap();
            assert!(
                s.contains("f32_to_i32_sat") || s.contains("f32_to_u32_sat"),
                "{src:?}->{dst:?} missing saturating helper"
            );
            assert!(!s.contains('#'), "{src:?}->{dst:?} directive leak");
        }
    }

    #[test]
    fn copy_shader_native_pairs_preprocess_cleanly() {
        let pairs = [
            (DType::F32, DType::F32),
            (DType::F32, DType::F16),
            (DType::F32, DType::I32),
            (DType::F32, DType::U32),
            (DType::F16, DType::F32),
            (DType::F16, DType::F16),
            (DType::F16, DType::I32),
            (DType::F16, DType::U32),
            (DType::U32, DType::F32),
            (DType::U32, DType::F16),
            (DType::U32, DType::I32),
            (DType::U32, DType::U32),
            (DType::I32, DType::F32),
            (DType::I32, DType::F16),
            (DType::I32, DType::I32),
            (DType::I32, DType::U32),
        ];
        for (src, dst) in pairs {
            let s = copy_shader(src, dst).unwrap();
            assert!(s.contains("fn main"), "{src:?}->{dst:?} missing main");
            assert!(!s.contains('#'), "{src:?}->{dst:?} directive leak");
            assert!(!s.contains("SRC_TYPE"), "{src:?}->{dst:?} type leak");
            assert!(!s.contains("DST_TYPE"), "{src:?}->{dst:?} type leak");
        }
    }

    #[test]
    fn minmax_shaders_preserve_first_operand_on_nan() {
        for dtype in [DType::F32, DType::F16] {
            for op in ["minimum", "maximum"] {
                let s = binary_shader_ex(op, dtype, false).unwrap();
                assert!(s.contains("nan_first_"), "{dtype:?} {op} missing NaN guard");
                assert!(
                    s.contains("order_key"),
                    "{dtype:?} {op} must compare bits via order key"
                );
                assert!(
                    !s.contains("select(a, b, a"),
                    "{dtype:?} {op} must not rely on bare select"
                );
            }
        }
        for (name, s, helper) in [
            (
                "BF16",
                bf16_binary_wgsl("minimum").unwrap(),
                "nan_first_bf16_bits_min",
            ),
            (
                "BF16",
                bf16_binary_wgsl("maximum").unwrap(),
                "nan_first_bf16_bits_max",
            ),
            (
                "F16",
                f16_binary_wgsl("minimum").unwrap(),
                "nan_first_f16_bits_min",
            ),
            (
                "F16",
                f16_binary_wgsl("maximum").unwrap(),
                "nan_first_f16_bits_max",
            ),
        ] {
            assert!(s.contains(helper), "{name} missing {helper}");
            assert!(
                s.contains("bits_order_key"),
                "{name} missing bitwise order key"
            );
        }
    }

    /// Rust mirror of the WGSL order key used by the F32 min/max helpers.
    fn order_key_f32(bits: u32) -> u32 {
        if bits & 0x7fff_ffff == 0 {
            return 0x8000_0000;
        }
        if bits & 0x8000_0000 != 0 {
            return !bits;
        }
        bits ^ 0x8000_0000
    }

    /// Rust mirror of the WGSL raw u16 order key (F16/BF16 share the sign map).
    fn order_key_u16(bits: u32) -> u32 {
        if bits & 0x7fff == 0 {
            return 0x8000;
        }
        if bits & 0x8000 != 0 {
            return (!bits) & 0xffff;
        }
        (bits ^ 0x8000) & 0xffff
    }

    fn minmax_mirror_f32(a: u32, b: u32, want_max: bool) -> u32 {
        let nan = |v: u32| (v & 0x7fff_ffff) > 0x7f80_0000;
        if nan(a) || nan(b) {
            return a;
        }
        let (ka, kb) = (order_key_f32(a), order_key_f32(b));
        let take_b = if want_max { ka < kb } else { ka > kb };
        if take_b {
            b
        } else {
            a
        }
    }

    fn minmax_mirror_u16(a: u32, b: u32, exp_max: u32, want_max: bool) -> u32 {
        let nan = |v: u32| (v & 0x7fff) > exp_max;
        if nan(a) || nan(b) {
            return a;
        }
        let (ka, kb) = (order_key_u16(a), order_key_u16(b));
        let take_b = if want_max { ka < kb } else { ka > kb };
        if take_b {
            b
        } else {
            a
        }
    }

    const EDGE_F32: [u32; 18] = [
        0x7fc0_0000,
        0x7f80_0001,
        0x7fc1_2345,
        0x7f91_2345,
        0xffc1_2345,
        0x7f80_0000,
        0xff80_0000,
        0x0000_0000,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x4000_0000,
        0xc000_0000,
    ];
    const EDGE_F16: [u32; 18] = [
        0x7e00, 0x7c01, 0x7e01, 0x7dff, 0xfe01, 0x7c00, 0xfc00, 0x0000, 0x8000, 0x3c00, 0xbc00,
        0x7bff, 0xfbff, 0x0001, 0x8001, 0x03ff, 0x4000, 0xc000,
    ];
    const EDGE_BF16: [u32; 18] = [
        0x7fc0, 0x7f81, 0x7fc1, 0x7fbf, 0xffc1, 0x7f80, 0xff80, 0x0000, 0x8000, 0x3f80, 0xbf80,
        0x7f7f, 0xff7f, 0x0001, 0x8001, 0x007f, 0x4000, 0xc000,
    ];

    /// Pure-CPU contract test for the bitwise min/max algorithm: exact CPU
    /// `Minimum`/`Maximum` semantics across subnormals, signed zeros, Inf and
    /// NaN payloads (including sNaN preservation).
    #[test]
    fn minmax_bitwise_mirror_matches_cpu_semantics() {
        for &a in &EDGE_F32 {
            for &b in &EDGE_F32 {
                let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                let cpu_min = if fa > fb { b } else { a };
                let cpu_max = if fa < fb { b } else { a };
                assert_eq!(
                    minmax_mirror_f32(a, b, false),
                    cpu_min,
                    "f32 min {a:#x} {b:#x}"
                );
                assert_eq!(
                    minmax_mirror_f32(a, b, true),
                    cpu_max,
                    "f32 max {a:#x} {b:#x}"
                );
            }
        }
        for &a in &EDGE_F16 {
            for &b in &EDGE_F16 {
                let (fa, fb) = (f16::from_bits(a as u16), f16::from_bits(b as u16));
                let cpu_min = if fa > fb { b } else { a };
                let cpu_max = if fa < fb { b } else { a };
                assert_eq!(minmax_mirror_u16(a, b, 0x7c00, false), cpu_min);
                assert_eq!(minmax_mirror_u16(a, b, 0x7c00, true), cpu_max);
            }
        }
        for &a in &EDGE_BF16 {
            for &b in &EDGE_BF16 {
                let (fa, fb) = (bf16::from_bits(a as u16), bf16::from_bits(b as u16));
                let cpu_min = if fa > fb { b } else { a };
                let cpu_max = if fa < fb { b } else { a };
                assert_eq!(minmax_mirror_u16(a, b, 0x7f80, false), cpu_min);
                assert_eq!(minmax_mirror_u16(a, b, 0x7f80, true), cpu_max);
            }
        }
    }

    fn wgpu_device() -> Option<Device> {
        match Device::new_wgpu(0) {
            Ok(device) => Some(device),
            Err(e) => {
                eprintln!("skipping wgpu numeric test: {e}");
                None
            }
        }
    }

    fn edge_tensor(bits: &[u32], dt: DType) -> Result<Tensor> {
        let n = bits.len();
        Ok(match dt {
            DType::F32 => {
                let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
                Tensor::from_vec(v, (n,), &Device::Cpu)?
            }
            DType::F16 => {
                let v: Vec<f16> = bits.iter().map(|&b| f16::from_bits(b as u16)).collect();
                Tensor::from_vec(v, (n,), &Device::Cpu)?
            }
            DType::BF16 => {
                let v: Vec<bf16> = bits.iter().map(|&b| bf16::from_bits(b as u16)).collect();
                Tensor::from_vec(v, (n,), &Device::Cpu)?
            }
            _ => unreachable!(),
        })
    }

    fn float_bits(t: &Tensor) -> Result<Vec<u32>> {
        let flat = t.flatten_all()?;
        Ok(match t.dtype() {
            DType::F32 => flat.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect(),
            DType::F16 => flat
                .to_vec1::<f16>()?
                .iter()
                .map(|v| v.to_bits() as u32)
                .collect(),
            DType::BF16 => flat
                .to_vec1::<bf16>()?
                .iter()
                .map(|v| v.to_bits() as u32)
                .collect(),
            other => return Err(Error::Msg(format!("float_bits: {other:?}")).bt()),
        })
    }

    /// Numeric GPU parity for F32/F16/BF16 min/max over subnormals, signed
    /// zeros, Inf and NaN payloads (including sNaN raw bits). Skips cleanly if
    /// no wgpu adapter is available.
    #[test]
    fn minmax_numeric_gpu_parity() -> Result<()> {
        let Some(gpu) = wgpu_device() else {
            return Ok(());
        };
        for (dt, edges) in [
            (DType::F32, &EDGE_F32[..]),
            (DType::F16, &EDGE_F16[..]),
            (DType::BF16, &EDGE_BF16[..]),
        ] {
            let na = edges.len();
            let mut av = Vec::with_capacity(na * na);
            let mut bv = Vec::with_capacity(na * na);
            for &a in edges {
                for &b in edges {
                    av.push(a);
                    bv.push(b);
                }
            }
            let a_cpu = edge_tensor(&av, dt)?;
            let b_cpu = edge_tensor(&bv, dt)?;
            let a_gpu = a_cpu.to_device(&gpu)?;
            let b_gpu = b_cpu.to_device(&gpu)?;
            for (op, c, g) in [
                ("min", a_cpu.minimum(&b_cpu)?, a_gpu.minimum(&b_gpu)?),
                ("max", a_cpu.maximum(&b_cpu)?, a_gpu.maximum(&b_gpu)?),
            ] {
                let cb = float_bits(&c)?;
                let gb = float_bits(&g)?;
                assert_eq!(cb.len(), gb.len());
                let mut bad = 0usize;
                let mut first = None;
                for (i, (&x, &y)) in cb.iter().zip(gb.iter()).enumerate() {
                    if x != y {
                        bad += 1;
                        if first.is_none() {
                            first = Some((i, x, y));
                        }
                    }
                }
                assert_eq!(
                    bad,
                    0,
                    "{dt:?} {op}: {bad}/{} hard mismatches, first {:?}",
                    cb.len(),
                    first
                );
            }
            // Broadcast form exercises src1_index modulo mapping.
            let a2 = edge_tensor(edges, dt)?.reshape((na, 1))?;
            let b2 = edge_tensor(edges, dt)?.reshape((1, na))?;
            let a2g = a2.to_device(&gpu)?;
            let b2g = b2.to_device(&gpu)?;
            for (op, c, g) in [
                (
                    "min-bc",
                    a2.broadcast_minimum(&b2)?,
                    a2g.broadcast_minimum(&b2g)?,
                ),
                (
                    "max-bc",
                    a2.broadcast_maximum(&b2)?,
                    a2g.broadcast_maximum(&b2g)?,
                ),
            ] {
                let cb = float_bits(&c)?;
                let gb = float_bits(&g)?;
                assert_eq!(cb, gb, "{dt:?} {op} broadcast bits differ");
            }
        }
        Ok(())
    }

    fn tensor_bits_u64(t: &Tensor) -> Result<Vec<u64>> {
        let flat = t.flatten_all()?;
        Ok(match t.dtype() {
            DType::F32 => flat
                .to_vec1::<f32>()?
                .iter()
                .map(|v| v.to_bits() as u64)
                .collect(),
            DType::F16 => flat
                .to_vec1::<f16>()?
                .iter()
                .map(|v| v.to_bits() as u64)
                .collect(),
            DType::BF16 => flat
                .to_vec1::<bf16>()?
                .iter()
                .map(|v| v.to_bits() as u64)
                .collect(),
            DType::I32 => flat
                .to_vec1::<i32>()?
                .iter()
                .map(|v| *v as u32 as u64)
                .collect(),
            DType::U32 => flat.to_vec1::<u32>()?.iter().map(|v| *v as u64).collect(),
            DType::I16 => flat
                .to_vec1::<i16>()?
                .iter()
                .map(|v| *v as u16 as u64)
                .collect(),
            DType::U8 => flat.to_vec1::<u8>()?.iter().map(|v| *v as u64).collect(),
            DType::I64 => flat.to_vec1::<i64>()?.iter().map(|v| *v as u64).collect(),
            other => return Err(Error::Msg(format!("tensor_bits_u64: {other:?}")).bt()),
        })
    }

    fn is_nan_bits(dt: DType, bits: u64) -> bool {
        let b = bits as u32;
        match dt {
            DType::F32 => (b & 0x7fff_ffff) > 0x7f80_0000,
            DType::F16 => (b & 0x7fff) > 0x7c00,
            DType::BF16 => (b & 0x7fff) > 0x7f80,
            _ => false,
        }
    }

    /// Numeric GPU parity for cast edge values (W14): integer saturating
    /// truncation, I64/I16 sources, exhaustive I16, and float destinations.
    /// NaN-payload differences between float formats are treated as soft
    /// (pre-existing, see review-w14 residual); all non-NaN bits must match.
    #[test]
    fn cast_numeric_gpu_edge_parity() -> Result<()> {
        let Some(gpu) = wgpu_device() else {
            return Ok(());
        };
        let f32_edges: Vec<f32> = [
            0x0000_0000u32,
            0x8000_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f80_0001,
            0x4b80_0001, // 16777217
            0x477f_e000, // 65504
            0x3880_0000, // 2^-14
            0x0000_0001, // min subnormal
            0x5015_02f9, // 1e10
            0xd015_02f9,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x3eaa_aaab,
            0x4020_0000,
            0xc020_0000,
        ]
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
        let i64_edges: Vec<i64> = vec![
            0,
            1,
            -1,
            i64::MAX,
            i64::MIN,
            i64::MAX - 1,
            i64::MIN + 1,
            16_777_217,
            -16_777_217,
            1 << 53,
            (1 << 53) + 1,
            -(1 << 53) - 1,
            9_223_371_487_098_961_920,
            -9_223_372_036_854_775_808,
            4_294_967_296,
            -4_294_967_297,
            0x1234_5678_9abc_def0,
            -0x1234_5678_9abc_def0,
        ];
        let f32_src = Tensor::from_vec(f32_edges, (19,), &Device::Cpu)?;
        let i64_src = Tensor::from_vec(i64_edges, (18,), &Device::Cpu)?;
        let i16_vals: Vec<i16> = (0..65_536u32).map(|v| v as u16 as i16).collect();
        let i16_src = Tensor::from_vec(i16_vals, (65_536,), &Device::Cpu)?;
        let pairs: &[(DType, &Tensor)] = &[
            (DType::I32, &f32_src),
            (DType::I16, &f32_src),
            (DType::U32, &f32_src),
            (DType::U8, &f32_src),
            (DType::F16, &f32_src),
            (DType::BF16, &f32_src),
            (DType::I32, &i64_src),
            (DType::I16, &i64_src),
            (DType::U32, &i64_src),
            (DType::U8, &i64_src),
            (DType::F32, &i64_src),
            (DType::F16, &i64_src),
            (DType::BF16, &i64_src),
            (DType::I64, &i16_src),
            (DType::F32, &i16_src),
            (DType::F16, &i16_src),
            (DType::BF16, &i16_src),
            (DType::I32, &i16_src),
            (DType::U32, &i16_src),
            (DType::U8, &i16_src),
        ];
        for &(dst, src_cpu) in pairs {
            let src_dt = src_cpu.dtype();
            let cpu = src_cpu.to_dtype(dst)?;
            let src_gpu = src_cpu.to_device(&gpu)?;
            let gpu_out = src_gpu.to_dtype(dst)?;
            let cb = tensor_bits_u64(&cpu)?;
            let gb = tensor_bits_u64(&gpu_out)?;
            assert_eq!(cb.len(), gb.len(), "{src_dt:?}->{dst:?} len");
            let mut bad = 0usize;
            let mut first = None;
            for (i, (&x, &y)) in cb.iter().zip(gb.iter()).enumerate() {
                if x == y || (is_nan_bits(dst, x) && is_nan_bits(dst, y)) {
                    continue;
                }
                bad += 1;
                if first.is_none() {
                    first = Some((i, x, y));
                }
            }
            assert_eq!(
                bad,
                0,
                "{src_dt:?}->{dst:?}: {bad}/{} hard mismatches, first {:?}",
                cb.len(),
                first
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_bf16_nan_tests {
    use super::*;
    use crate::{CpuStorage, Device, Tensor};

    /// Mirror of the WGSL `bf16_bits` helper, including the NaN special case.
    fn wgsl_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        (((bits + (0x7fff + ((bits >> 16) & 1))) >> 16) & 0xffff) as u16
    }

    #[test]
    fn bf16_encode_rne_and_nan_guard() {
        // Finite values: exact RNE parity with the CPU `half::bf16` cast.
        let finite = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.1,
            -0.1,
            3.75,
            65504.0,
            f32::from_bits(0x3f80_8000), // tie -> even (down)
            f32::from_bits(0x3f81_8000), // tie -> even (up)
            f32::from_bits(0x3f80_8001), // just above tie -> up
            f32::MIN_POSITIVE,
            f32::from_bits(0x0000_8000),
            f32::from_bits(0x0001_8000),
            f32::MAX,
        ];
        for v in finite {
            assert_eq!(
                wgsl_bf16_bits(v),
                half::bf16::from_f32(v).to_bits(),
                "finite RNE mismatch for {v:e}"
            );
        }
        assert_eq!(wgsl_bf16_bits(f32::INFINITY), 0x7f80);
        assert_eq!(wgsl_bf16_bits(f32::NEG_INFINITY), 0xff80);
        // NaN (incl. NVIDIA canonical +/-0x7fffffff/0xffffffff and sNaN) stays a
        // quiet NaN with sign preserved instead of rounding into +/-0.0.
        for bits in [
            0x7fc0_0000u32,
            0x7fff_ffff,
            0xffc0_0000,
            0xffff_ffff,
            0x7f80_0001,
            0xff80_0001,
        ] {
            let b = wgsl_bf16_bits(f32::from_bits(bits));
            assert_eq!(b & 0x7f80, 0x7f80, "NaN exponent {bits:#x} -> {b:#x}");
            assert_ne!(b & 0x007f, 0, "NaN mantissa {bits:#x} -> {b:#x}");
            assert_eq!(b & 0x0040, 0x0040, "NaN quiet bit {bits:#x} -> {b:#x}");
            assert_eq!(
                b & 0x8000,
                ((bits >> 16) & 0x8000) as u16,
                "NaN sign {bits:#x} -> {b:#x}"
            );
        }

        // Every WGSL BF16 encode helper must carry the NaN branch.
        for (name, src) in [
            ("BF16_WGSL_HELPERS", BF16_WGSL_HELPERS.to_string()),
            ("bf16_binary", bf16_binary_wgsl("add").unwrap()),
            ("bf16_scale", bf16_scale_shader()),
            ("bf16_unary", bf16_unary_wgsl("x")),
            ("bf16_clamp", bf16_clamp_wgsl()),
            ("bf16_softmax", bf16_softmax_shader()),
            ("bf16_rms_norm", bf16_rms_norm_shader()),
            ("bf16_rope", bf16_rope_shader()),
        ] {
            assert!(
                src.contains("0x7f800000u"),
                "{name} missing BF16 NaN encode guard"
            );
        }
        let kernel_shaders = [
            candle_wgpu_kernels::reduce_rows_strided_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::cumsum_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::conv2d_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::conv_transpose2d_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::pool_max_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::pool_avg_bf16_shader(WG_SIZE),
            candle_wgpu_kernels::upsample_nearest1d_shader(WG_SIZE, "u32"),
            candle_wgpu_kernels::upsample_nearest2d_shader(WG_SIZE, "u32"),
            candle_wgpu_kernels::upsample_bilinear2d_shader(WG_SIZE, "u32"),
            candle_wgpu_kernels::matmul_bf16_shader(),
        ];
        for shader in kernel_shaders {
            let src = shader.expect("embedded BF16 shader").source().to_string();
            assert!(
                src.contains("0x7f800000u"),
                "kernel BF16 shader missing NaN encode guard"
            );
        }
    }

    #[test]
    fn scale_chunk_binding_bytes_rounds_to_4() {
        assert_eq!(wgpu_binding_size_bytes(0), 0);
        assert_eq!(wgpu_binding_size_bytes(2), 4);
        assert_eq!(wgpu_binding_size_bytes(4), 4);
        assert_eq!(wgpu_binding_size_bytes(6), 8);
        assert_eq!(wgpu_binding_size_bytes(10), 12);
        for (dtype, elem_size) in [(DType::F16, 2usize), (DType::BF16, 2), (DType::F32, 4)] {
            for count in [1usize, 3, 5, 7, 1025] {
                let raw = count * elem_size;
                let bound = wgpu_binding_size_bytes(raw);
                assert_eq!(bound % 4, 0, "{dtype:?} count {count}");
                assert!(bound >= raw && bound - raw < 4);
                assert!(
                    bound <= wgpu_copy_size(raw),
                    "{dtype:?} count {count}: binding {bound} exceeds padded buffer {}",
                    wgpu_copy_size(raw)
                );
            }
        }
        // Simulated chunk split for an odd F16/BF16 count (9 elems = 18 bytes)
        // with an 8-byte chunk cap: chunks (8,8,2) -> bindings (8,8,4).
        let total = 9 * 2usize;
        let cap = 8usize;
        let mut base = 0usize;
        let mut plan = Vec::new();
        while base < total {
            let chunk = (total - base).min(cap);
            let elems = chunk / 2;
            let bound = wgpu_binding_size_bytes(chunk);
            assert_eq!(bound % 4, 0);
            assert!(base + bound <= wgpu_copy_size(total));
            plan.push((base, chunk, elems, bound));
            base += chunk;
        }
        assert_eq!(plan, vec![(0, 8, 4, 8), (8, 8, 4, 8), (16, 2, 1, 4)]);
    }

    fn wgpu_device() -> Option<Device> {
        match Device::new_wgpu(0) {
            Ok(device) => Some(device),
            Err(e) => {
                eprintln!("skipping wgpu BF16/F16 NaN test: {e}");
                None
            }
        }
    }

    fn flat_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }

    fn cpu_cast_flat(vals: &[f32], shape: &[usize], dtype: DType) -> Result<Vec<f32>> {
        let t = Tensor::from_vec(vals.to_vec(), Shape::from_dims(shape), &Device::Cpu)?
            .to_dtype(dtype)?;
        flat_f32(&t)
    }

    fn check_vals(gpu: &[f32], cpu: &[f32], label: &str, atol: f32, rtol: f32) {
        assert_eq!(gpu.len(), cpu.len(), "{label}: length");
        for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(
                g.is_nan(),
                c.is_nan(),
                "{label}[{i}]: NaN mask gpu={g} cpu={c}"
            );
            if g.is_nan() {
                continue;
            }
            if g.is_infinite() || c.is_infinite() {
                assert_eq!(g, c, "{label}[{i}]: inf gpu={g} cpu={c}");
                continue;
            }
            let diff = (*g - *c).abs();
            let bound = atol + rtol * g.abs().max(c.abs());
            assert!(
                diff <= bound,
                "{label}[{i}]: gpu={g} cpu={c} diff={diff} bound={bound}"
            );
        }
    }

    fn edge_vals() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            3.75,
            -3.75,
            1e-3,
            -1e-3,
            0.1,
            -0.1,
            7.0,
            -7.0,
            65504.0,
            -65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.333,
            -0.333,
            1.5,
            -1.5,
            100.0,
            -100.0,
            1e-7,
            -1e-7,
            12.5,
            -12.5,
            2.5,
            -2.5,
            0.0,
            1.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            4.0,
            -4.0,
            6.0,
            -6.0,
            8.0,
            -8.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            3.0,
            -3.0,
            9.0,
            -9.0,
            5.0,
            -5.0,
            2.0,
            2.0,
            2.0,
            2.0,
            -2.0,
            -2.0,
            -2.0,
            -2.0,
            1.25,
        ]
    }

    fn edge_reduce_vals() -> Vec<f32> {
        vec![
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            1.0,
            1.0,
            1.0,
            1.0,
            -0.0,
            0.0,
            -0.0,
            0.0,
            1.0,
            f32::NAN,
            2.0,
            1.0,
            2.0,
            1.0,
            1.0,
            2.0,
            f32::NAN,
            1.0,
            2.0,
            3.0,
            f32::NEG_INFINITY,
            0.0,
            f32::INFINITY,
            f32::NAN,
        ]
    }

    fn sigmoid_wgpu(
        dev: &WgpuDevice,
        dtype: DType,
        vals: &[f32],
        shape: &[usize],
    ) -> Result<Vec<f32>> {
        let shape = Shape::from_dims(shape);
        let f32s = dev.storage_from_slice(vals)?;
        let src = if dtype == DType::F32 {
            f32s
        } else {
            f32s.to_dtype(&Layout::contiguous(shape.clone()), dtype)?
        };
        let out = src.sigmoid(&Layout::contiguous(shape))?;
        match out.to_cpu_storage()? {
            CpuStorage::F32(v) => Ok(v),
            CpuStorage::F16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            CpuStorage::BF16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            other => Err(Error::Msg(format!("unexpected sigmoid storage {other:?}")).bt()),
        }
    }

    fn ref_scan_last_dim(vals: &[f32], last: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(vals.len());
        for row in vals.chunks(last) {
            let mut acc = 0.0f32;
            for &v in row {
                acc += v;
                out.push(acc);
            }
        }
        out
    }

    #[test]
    fn f16_bf16_nan_inf_elementwise_matches_cpu() -> Result<()> {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return Ok(()),
        };
        let wdev = match &gpu {
            Device::Wgpu(d) => d.clone(),
            _ => unreachable!(),
        };
        let cpu = Device::Cpu;
        let vals = edge_vals();
        let shape = Shape::from_dims(&[8, 8]);
        let vals2: Vec<f32> = vals
            .iter()
            .enumerate()
            .map(|(i, v)| {
                if v.is_nan() {
                    *v
                } else {
                    vals[(i * 7 + 3) % vals.len()]
                }
            })
            .collect();
        let cond_vals: Vec<u8> = vals.iter().map(|v| u8::from(*v > 0.0)).collect();

        for dtype in [DType::F16, DType::BF16] {
            let c = Tensor::from_vec(vals.clone(), shape.clone(), &cpu)?.to_dtype(dtype)?;
            let g = c.to_device(&gpu)?;
            let tag = format!("{dtype:?}");
            let exact = flat_f32(&c)?;

            // Emulated/raw F32 -> dtype cast must preserve NaN and Inf.
            let g32_in = Tensor::from_vec(vals.clone(), shape.clone(), &cpu)?.to_device(&gpu)?;
            let cast_gpu = flat_f32(&g32_in.to_dtype(dtype)?)?;
            let cast_cpu =
                flat_f32(&Tensor::from_vec(vals.clone(), shape.clone(), &cpu)?.to_dtype(dtype)?)?;
            check_vals(&cast_gpu, &cast_cpu, &format!("{tag} cast"), 0.0, 0.0);

            check_vals(
                &flat_f32(&g.powf(2.0)?)?,
                &flat_f32(&c.powf(2.0)?)?,
                &format!("{tag} powf(2)"),
                1e-2,
                2e-2,
            );
            check_vals(
                &flat_f32(&g.elu(1.0)?)?,
                &flat_f32(&c.elu(1.0)?)?,
                &format!("{tag} elu(1)"),
                1e-2,
                2e-2,
            );
            check_vals(
                &flat_f32(&g.affine(2.5, -1.25)?)?,
                &flat_f32(&c.affine(2.5, -1.25)?)?,
                &format!("{tag} affine"),
                1e-2,
                2e-2,
            );
            let sig_ref_f32: Vec<f32> = exact.iter().map(|x| 1.0 / (1.0 + (-*x).exp())).collect();
            let sig_ref = cpu_cast_flat(&sig_ref_f32, &[8, 8], dtype)?;
            let sig_gpu = sigmoid_wgpu(&wdev, dtype, &vals, &[8, 8])?;
            check_vals(&sig_gpu, &sig_ref, &format!("{tag} sigmoid"), 1e-2, 2e-2);

            let g2 = Tensor::from_vec(vals2.clone(), shape.clone(), &cpu)?
                .to_dtype(dtype)?
                .to_device(&gpu)?;
            let c2 = Tensor::from_vec(vals2.clone(), shape.clone(), &cpu)?.to_dtype(dtype)?;
            let gcond =
                Tensor::from_vec(cond_vals.clone(), shape.clone(), &cpu)?.to_device(&gpu)?;
            let ccond = Tensor::from_vec(cond_vals.clone(), shape.clone(), &cpu)?;
            check_vals(
                &flat_f32(&gcond.where_cond(&g, &g2)?)?,
                &flat_f32(&ccond.where_cond(&c, &c2)?)?,
                &format!("{tag} where_cond"),
                0.0,
                0.0,
            );

            // clamp/cmp keep pre-existing WGSL NaN semantics; compare to GPU F32 hub.
            let g32 = Tensor::from_vec(exact.clone(), shape.clone(), &cpu)?.to_device(&gpu)?;
            let hub_clamp =
                cpu_cast_flat(&flat_f32(&g32.clamp(-1.5f32, 2.5f32)?)?, &[8, 8], dtype)?;
            check_vals(
                &flat_f32(&g.clamp(-1.5f32, 2.5f32)?)?,
                &hub_clamp,
                &format!("{tag} clamp"),
                0.0,
                0.0,
            );
            let g32_2 = Tensor::from_vec(flat_f32(&c2)?, shape.clone(), &cpu)?.to_device(&gpu)?;
            for (name, op) in [
                ("eq", CmpOp::Eq),
                ("ne", CmpOp::Ne),
                ("lt", CmpOp::Lt),
                ("le", CmpOp::Le),
                ("gt", CmpOp::Gt),
                ("ge", CmpOp::Ge),
            ] {
                let got = g.cmp(&g2, op)?.flatten_all()?.to_vec1::<u8>()?;
                let hub = g32.cmp(&g32_2, op)?.flatten_all()?.to_vec1::<u8>()?;
                assert_eq!(got, hub, "{tag} cmp {name} vs F32 hub");
            }
        }
        Ok(())
    }

    #[test]
    fn f16_bf16_nan_inf_reduce_cumsum_matches_hub() -> Result<()> {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return Ok(()),
        };
        let cpu = Device::Cpu;
        let evals = edge_reduce_vals();
        let shape = Shape::from_dims(&[9, 4]);
        for dtype in [DType::F16, DType::BF16] {
            let tag = format!("{dtype:?}");
            let c = Tensor::from_vec(evals.clone(), shape.clone(), &cpu)?.to_dtype(dtype)?;
            let g = c.to_device(&gpu)?;
            let exact = flat_f32(&c)?;
            let g32 = Tensor::from_vec(exact.clone(), shape.clone(), &cpu)?.to_device(&gpu)?;

            let sum_ref = cpu_cast_flat(&flat_f32(&g32.sum(1)?)?, &[9], dtype)?;
            check_vals(
                &flat_f32(&g.sum(1)?)?,
                &sum_ref,
                &format!("{tag} sum_dim1"),
                0.0,
                0.0,
            );
            let max_ref = cpu_cast_flat(&flat_f32(&g32.max(1)?)?, &[9], dtype)?;
            check_vals(
                &flat_f32(&g.max(1)?)?,
                &max_ref,
                &format!("{tag} max_dim1"),
                0.0,
                0.0,
            );
            let min_ref = cpu_cast_flat(&flat_f32(&g32.min(1)?)?, &[9], dtype)?;
            check_vals(
                &flat_f32(&g.min(1)?)?,
                &min_ref,
                &format!("{tag} min_dim1"),
                0.0,
                0.0,
            );
            let got_argmax = g.argmax(1)?.flatten_all()?.to_vec1::<u32>()?;
            let ref_argmax = g32.argmax(1)?.flatten_all()?.to_vec1::<u32>()?;
            assert_eq!(got_argmax, ref_argmax, "{tag} argmax_dim1");
            let got_argmin = g.argmin(1)?.flatten_all()?.to_vec1::<u32>()?;
            let ref_argmin = g32.argmin(1)?.flatten_all()?.to_vec1::<u32>()?;
            assert_eq!(got_argmin, ref_argmin, "{tag} argmin_dim1");

            let scan = ref_scan_last_dim(&exact, 4);
            let scan_ref = cpu_cast_flat(&scan, &[9, 4], dtype)?;
            let got_cumsum = flat_f32(&g.cumsum(1)?)?;
            check_vals(
                &got_cumsum,
                &scan_ref,
                &format!("{tag} cumsum_last"),
                0.0,
                0.0,
            );
            assert_eq!(
                got_cumsum.iter().filter(|x| !x.is_finite()).count(),
                23,
                "{tag} cumsum nonfinite count"
            );
        }
        Ok(())
    }

    #[test]
    fn f16_bf16_odd_rows_and_views() -> Result<()> {
        let gpu = match wgpu_device() {
            Some(d) => d,
            None => return Ok(()),
        };
        let cpu = Device::Cpu;
        for dtype in [DType::F16, DType::BF16] {
            let tag = format!("{dtype:?}");
            // Odd-row CAS shapes (rows share packed u32 half-word words).
            for shape in [vec![3usize, 7], vec![5, 9], vec![2, 3, 7]] {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.125)
                    .collect();
                let c = Tensor::from_vec(vals, Shape::from_dims(&shape), &cpu)?.to_dtype(dtype)?;
                let g = c.to_device(&gpu)?;
                let last = shape.len() - 1;
                for (label, got, want) in [
                    ("sum", g.sum(last)?, c.sum(last)?),
                    ("max", g.max(last)?, c.max(last)?),
                    ("min", g.min(last)?, c.min(last)?),
                    ("cumsum", g.cumsum(last)?, c.cumsum(last)?),
                    ("affine", g.affine(1.5, -0.25)?, c.affine(1.5, -0.25)?),
                ] {
                    check_vals(
                        &flat_f32(&got)?,
                        &flat_f32(&want)?,
                        &format!("{tag} CAS {shape:?} {label}"),
                        1e-2,
                        2e-2,
                    );
                }
            }

            // Rank-5 contiguous native path.
            let r5 = [2usize, 2, 2, 3, 5];
            let n5: usize = r5.iter().product();
            let v5: Vec<f32> = (0..n5)
                .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.25)
                .collect();
            let c5 = Tensor::from_vec(v5, Shape::from_dims(&r5), &cpu)?.to_dtype(dtype)?;
            let g5 = c5.to_device(&gpu)?;
            let last5 = r5.len() - 1;
            for (label, got, want) in [
                ("powf", g5.powf(2.0)?, c5.powf(2.0)?),
                ("elu", g5.elu(0.75)?, c5.elu(0.75)?),
                ("affine", g5.affine(1.5, -0.25)?, c5.affine(1.5, -0.25)?),
                (
                    "clamp",
                    g5.clamp(-2.0f32, 2.0f32)?,
                    c5.clamp(-2.0f32, 2.0f32)?,
                ),
                ("cumsum", g5.cumsum(last5)?, c5.cumsum(last5)?),
                ("sum", g5.sum(last5)?, c5.sum(last5)?),
                ("max", g5.max(last5)?, c5.max(last5)?),
                ("min", g5.min(last5)?, c5.min(last5)?),
            ] {
                check_vals(
                    &flat_f32(&got)?,
                    &flat_f32(&want)?,
                    &format!("{tag} rank5 {label}"),
                    1e-2,
                    2e-2,
                );
            }

            // Non-contiguous / offset views (narrow + transpose).
            let nshape = [6usize, 15];
            let nv: Vec<f32> = (0..90).map(|i| (i as f32) * 0.37 - 12.0).collect();
            let cn = Tensor::from_vec(nv, Shape::from_dims(&nshape), &cpu)?.to_dtype(dtype)?;
            let gn = cn.to_device(&gpu)?;
            let gn_narrow = gn.narrow(1, 3, 9)?;
            let cn_narrow = cn.narrow(1, 3, 9)?;
            let gn_t = gn.narrow(0, 1, 3)?.t()?;
            let cn_t = cn.narrow(0, 1, 3)?.t()?;
            for (label, got, want) in [
                (
                    "narrow affine",
                    gn_narrow.affine(1.7, -0.4)?,
                    cn_narrow.affine(1.7, -0.4)?,
                ),
                ("narrow powf", gn_narrow.powf(1.5)?, cn_narrow.powf(1.5)?),
                ("narrow elu", gn_narrow.elu(0.7)?, cn_narrow.elu(0.7)?),
                ("narrow cumsum", gn_narrow.cumsum(1)?, cn_narrow.cumsum(1)?),
                ("narrow sum", gn_narrow.sum(1)?, cn_narrow.sum(1)?),
                (
                    "tnarrow affine",
                    gn_t.affine(2.25, 0.75)?,
                    cn_t.affine(2.25, 0.75)?,
                ),
                (
                    "tnarrow clamp",
                    gn_t.clamp(-3.0f32, 3.0f32)?,
                    cn_t.clamp(-3.0f32, 3.0f32)?,
                ),
            ] {
                check_vals(
                    &flat_f32(&got)?,
                    &flat_f32(&want)?,
                    &format!("{tag} view {label}"),
                    1e-2,
                    2e-2,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "wgpu")]
mod wgpu_w12_fix_tests {
    use super::*;

    #[test]
    fn index_select_segment_count_skips_empty_destination() {
        // Big-source branch: dst_el == 0 (ids_len == 0) must dispatch zero
        // segments instead of binding a zero-sized destination range.
        assert_eq!(index_select_segment_count(100, 10, 0), 0);
        assert_eq!(index_select_segment_count(100, 10, 1), 10);
        assert_eq!(index_select_segment_count(101, 10, 5), 11);
        assert_eq!(index_select_segment_count(1, 0, 1), 1);
    }

    #[test]
    fn powf_nonfinite_exponents_route_to_cpu() {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for e in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert!(powf_needs_cpu_fallback(dtype, e), "{dtype:?} e={e}");
            }
            for e in [0.0, 1.0, -1.0, 0.5, 3.0] {
                assert!(!powf_needs_cpu_fallback(dtype, e), "{dtype:?} e={e}");
            }
        }
        assert!(!powf_needs_cpu_fallback(DType::F32, 1e30));
        assert!(!powf_needs_cpu_fallback(DType::BF16, 1e10));
        assert!(!powf_needs_cpu_fallback(DType::F16, 65_504.0));
        // Finite f64 exponent that rounds to infinity in the low-precision dtype.
        assert!(powf_needs_cpu_fallback(DType::F16, 70_000.0));
        assert!(powf_needs_cpu_fallback(DType::BF16, 1e39));
    }

    #[test]
    fn powf_effective_exponent_matches_cpu_rounding() {
        // CPU rounds scalar exponent per dtype before powf (M1).
        assert_eq!(powf_effective_exponent_f32(DType::BF16, 3.001), 3.0);
        assert_eq!(powf_effective_exponent_f32(DType::F16, 1.0001), 1.0);
        assert_eq!(powf_effective_exponent_f32(DType::F32, 3.001), 3.001);
        assert_eq!(
            powf_effective_exponent_f32(DType::F16, 0.1),
            half::f16::from_f64(0.1).to_f32()
        );
        assert_eq!(
            powf_effective_exponent_f32(DType::BF16, -7.77),
            half::bf16::from_f64(-7.77).to_f32()
        );
    }

    #[test]
    fn packed_scale_dst_offset_guard() {
        assert!(check_packed_scale_dst_offset(true, 0).is_ok());
        assert!(check_packed_scale_dst_offset(true, 2).is_ok());
        assert!(check_packed_scale_dst_offset(true, 1).is_err());
        assert!(check_packed_scale_dst_offset(false, 1).is_ok());
    }

    #[test]
    fn matmul_per_batch_binding_includes_residual() {
        // 2 GiB binding limit, 256-byte alignment, F32 input/dst.
        let max_binding = 2 * 1024 * 1024 * 1024usize;
        let elems = max_binding / 4;
        // Exact-fit matrix (max_binding bytes) + 63-elem (252-byte) residual
        // exceeds the limit: the precheck must reject before dispatch.
        let (dst, lhs, rhs) = matmul_batch_binding_bytes((1, elems, 1), 4, 4, 256);
        assert_eq!(dst, max_binding + 252);
        assert_eq!(rhs, max_binding + 252);
        assert_eq!(lhs, 256);
        // F16 dst: residual bound is 127 elems -> +254 -> rounded to +256.
        let (dst16, _, _) = matmul_batch_binding_bytes((1, max_binding / 2, 1), 4, 2, 256);
        assert_eq!(dst16, max_binding + 256);
        // Shrinking by the residual bound lands exactly at the limit.
        let (dst_fit, _, _) = matmul_batch_binding_bytes((1, elems - 63, 1), 4, 4, 256);
        assert_eq!(dst_fit, max_binding);
        let (_, _, rhs_fit) = matmul_batch_binding_bytes((1, 1, elems - 63), 4, 4, 256);
        assert_eq!(rhs_fit, max_binding);
    }
}
