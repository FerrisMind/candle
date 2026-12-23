use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::quantized::GgmlDType;
use crate::{CpuStorage, DType, Error, Layout, Result, Shape, WithDType};
use ash::vk;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::AllocationSizes;
use gpu_allocator::MemoryLocation;
use rustc_hash::FxHashMap as HashMap;
use smallvec::SmallVec;
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use tracing::trace_span;

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlHeadParams {
    kx: u32,
    ky: u32,
    param1: f32,
    param2: f32,
    param3: f32,
    param4: f32,
    misalign_offsets: u32,
    aoffset_ext: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanArgsortParams {
    ncols: u32,
    ncols_padded: u32,
    ncols_padded_log2: u32,
    nrows: u32,
    order: u32,
    outer_start: u32,
    outer_end: u32,
    inner_start: u32,
    inner_end: u32,
    src_offset: u32,
}

const VULKAN_ARGSORT_NUM_PIPELINES: u32 = 11;
const VULKAN_ARGSORT_WG_UNROLL_FACTOR: u32 = 2;
const VULKAN_MUL_MAT_VEC_MAX_COLS: usize = 8;
const VULKAN_DENSE_MUL_MAT_VEC_MAX_ROWS: usize = 8;

#[derive(Clone, Copy)]
enum VulkanArgsortDType {
    F32,
    U32,
    I64,
    F64,
}

/// Mirror of llama.cpp's `ggml-vulkan.cpp` dense-GEMM dispatch rule: the
/// row-looped `mul_mat_vec` family is only profitable while the number of
/// output rows stays at or below `mul_mat_vec_max_cols` (8). Larger dense
/// GEMMs route to the tiled `matmul_f32_f32` shader so one dispatch covers the
/// whole tile grid instead of `m / 8` host-side dispatches.
///
/// K-edge shapes (K % 8 != 0) previously fell back to the matvec path because
/// the aligned tile kernel mishandled them (Whisper w@v, K=1500). That kernel
/// is now only selected when `K % 32 == 0`; every other shape routes to the
/// edge-tolerant unaligned tiles (`matmul_f32_f32_cm1` with M/N/K guards, or
/// the scalar `matmul_f32_f32_fp32`), so the restriction would only cost
/// `m / 8` dispatches per GEMM (hundreds of thousands on Pi3X projective
/// attention with K=4) without a correctness reason.
fn vulkan_dense_gemm_prefers_tiled(m: usize, n: usize, k: usize) -> bool {
    let _ = (n, k);
    m > VULKAN_DENSE_MUL_MAT_VEC_MAX_ROWS
}

/// Umbrella switch for the approximate tensor-core paths
/// (`CANDLE_VK_FAST=1`). Enables the f16 coopmat Q8_0 GEMM and the unaligned
/// F32 coopmat GEMM, which are the measured wins on the DiT/encoder shapes but
/// shift results at the ~1e-3 relative level (f16 MMA mantissa), so the exact
/// dp4a/fp32 paths stay the default. Read once; sits on the matmul path.
fn vulkan_fast_mode() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CANDLE_VK_FAST").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Env switch for the automatic F16 GEMM kernels (`CANDLE_VK_F16_COOPMAT`,
/// default enabled on capable devices). Gates BOTH the F16-input coopmat arms
/// (`matmul_f16_*_cm1`) and the native F16 arms (`matmul_f16_aligned` /
/// `matmul_f16`); `0`/`false`/`off` skips all of them and restores the
/// `matmul_f16_*_fp32` F16-input/F32-compute fallback on every GEMM arm and
/// capable device (including core-`shaderFloat16` NVIDIA/AMD hardware).
/// Exception: rank-2 `m == 1` F16 matmuls exit earlier to the dedicated GEMV
/// paths (`gemv_nmajor_f16` / `batched_gemv_f16`), which accumulate in F32
/// and are not native GEMM arms.
///
/// F16 inputs are already rounded to F16, so the `matmul_f16_*_cm1` kernels
/// are an FP32-accumulated tensor-core path rather than an extra F32->F16
/// truncation; `matmul_f16_*_fp32` remains the scalar-portable fallback on
/// devices without core `shaderFloat16` (including vendor-extension-only AMD
/// GCN 1.x GPUs such as RX 570, where the fallback measured faster) /
/// cooperative matrix. `1`/`true`/`on`/`auto` or unset enables.
/// Read once and cached: sits on the per-dispatch matmul path.
fn vulkan_f16_coopmat_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        match std::env::var("CANDLE_VK_F16_COOPMAT")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            Some("0") | Some("false") | Some("off") => false,
            Some("1") | Some("true") | Some("on") | Some("auto") | None => true,
            // Unknown values keep the default-on behavior.
            _ => true,
        }
    })
}

/// Env switch for the F16 coopmat GEMM arms (`matmul_f16_*_cm1`) only.
/// Default enabled. `0`/`false`/`off` skips the cooperative-matrix arms while
/// keeping the native F16 scalar-tile arms (`matmul_f16_aligned` /
/// `matmul_f16`) and the exact F16-input/F32-compute fallback available.
/// Useful for A/B runs that isolate the coopmat accumulation order from the
/// native F16 path. Read once; sits on the matmul path.
fn vulkan_f16_cm1_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        match std::env::var("CANDLE_VK_F16_CM1")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            Some("0") | Some("false") | Some("off") => false,
            Some("1") | Some("true") | Some("on") | Some("auto") | None => true,
            // Unknown values keep the default-on behavior.
            _ => true,
        }
    })
}

/// Opt-in for the unaligned F32 coopmat GEMM (TF32-class reduced precision).
/// Read once and cached: this sits on the per-dispatch matmul path.
fn vulkan_unaligned_f32_coopmat_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        match std::env::var("CANDLE_VULKAN_F32_UNALIGNED_COOPMAT")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            Some("1") | Some("true") => true,
            // An explicit off value overrides the CANDLE_VK_FAST umbrella.
            Some("0") | Some("false") | Some("off") => false,
            _ => vulkan_fast_mode(),
        }
    })
}

/// Opt-in coopmat Q8_0 GEMM (`CANDLE_VK_Q8_COOPMAT`). Off by default: the dp4a
/// `matmul_q8_0_q8_1` kernel stays the default until the tensor-core variant is
/// measured per shape. The f16 MMA (`matmul_q8_0_f32_aligned_cm1`) dequantizes
/// q8_0 in-shader and reads the raw f32 activations (f16 MMA operands, ~10-bit
/// mantissa); it measured 1.45-2.35x faster than dp4a on the DiT shapes.
/// "1"/"true"/"f16" enable it, "0"/"false"/"off" disable it, and unavailable
/// shapes always fall back to dp4a. `CANDLE_VK_FAST=1` selects "auto" as part
/// of the umbrella fast mode.
///
/// An int8 coopmat variant existed for one session: exact int32 per block and
/// bit-identical to dp4a, but 1.6x SLOWER (ff_in 21.2 vs 13.4 ms) because
/// VK_KHR_cooperative_matrix does not fix the register layout, so the per-block
/// f32 scale cannot be applied in place and every output element needs a
/// shared store + load. It also required an upstream-shader-generator edit
/// (registering the SPIR-V), which this fork does not carry.
fn vulkan_q8_coopmat_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("CANDLE_VK_Q8_COOPMAT")
            .ok()?
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "1" | "true" | "f16" => Some("auto"),
            // An explicit off value overrides the CANDLE_VK_FAST umbrella.
            // "int8" is gone (see above) and also counts as off.
            "0" | "false" | "off" | "int8" => None,
            _ if vulkan_fast_mode() => Some("auto"),
            _ => None,
        }
    })
}

/// Exact-F32 BK=16 shared-panel variants (`CANDLE_VK_F32_BK16`).
/// Default (`auto`) uses scalar BK16 only for eligible non-aligned no-bias
/// F32 shapes (`n >= 512 || m >= 192`); aligned shapes stay on BK32 because
/// aligned BK16 measured slower. Values `1`/`true`/`on`/`force` force BK16 on
/// both aligned and scalar paths (aligned tile when `f32_aligned`);
/// `scalar` forces the scalar BK16 kernel even on `f32_aligned` shapes for
/// geometry/tile A/B measurements; `0`/`false`/`off` restores BK32.
fn vulkan_f32_bk16_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("CANDLE_VK_F32_BK16")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            None | Some("auto") => 3,
            Some("0") | Some("false") | Some("off") => 0,
            Some("1") | Some("true") | Some("on") | Some("force") => 1,
            Some("scalar") => 2,
            _ => 3,
        }
    })
}

fn vulkan_f32_bk16_forced() -> bool {
    matches!(vulkan_f32_bk16_mode(), 1 | 2)
}

fn vulkan_f32_bk16_force_scalar() -> bool {
    vulkan_f32_bk16_mode() == 2
}

fn vulkan_f32_bk16_force_aligned() -> bool {
    vulkan_f32_bk16_mode() == 1
}

fn vulkan_f32_bk16_auto() -> bool {
    vulkan_f32_bk16_mode() == 3
}

/// Allow the virtual-B^T F32 GEMM for square/wide shapes too (not only
/// tall-skinny). The virtual kernel reads a contiguous (K,N) RHS with
/// stride_a = N and avoids materializing a full N×K transposed copy; for
/// attention scores (16k×16k, K=64) that copy is ~64 MiB per GEMM.
/// `CANDLE_VK_VIRTUAL_BT_ALL=1` opts in for measurement.
fn vulkan_virtual_bt_all() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CANDLE_VK_VIRTUAL_BT_ALL")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Selects the legacy-quant GEMM tile via `CANDLE_VK_Q8_TILE` (64x64 default,
/// 64x128 or 128x64). Read once and cached: this sits on the per-dispatch
/// matmul path.
fn vulkan_q8_tile() -> &'static str {
    static TILE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    *TILE.get_or_init(|| {
        match std::env::var("CANDLE_VK_Q8_TILE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "64x128" => "64x128",
            "128x64" => "128x64",
            _ => "",
        }
    })
}

/// Temporary diagnostic override for the exact dense GEMM tile:
/// `CANDLE_VK_GEMM_TILE=BM,BN,WM,WN,WMITER,TM,TN,BLOCK_SIZE`.
/// Read once and cached. Only applied to the four exact mul_mm variants when
/// set; unset preserves the normal dispatch table.
#[derive(Clone, Copy, Debug)]
struct VulkanGemmTile {
    bm: u32,
    bn: u32,
    wm: u32,
    wn: u32,
    wmiter: u32,
    tm: u32,
    tn: u32,
    block_size: u32,
}

fn vulkan_gemm_tile_override() -> Option<VulkanGemmTile> {
    static TILE: std::sync::OnceLock<Option<VulkanGemmTile>> = std::sync::OnceLock::new();
    *TILE.get_or_init(|| {
        let Ok(raw) = std::env::var("CANDLE_VK_GEMM_TILE") else {
            return None;
        };
        let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
        if parts.len() != 8 {
            panic!(
                "invalid CANDLE_VK_GEMM_TILE={raw:?}: expected BM,BN,WM,WN,WMITER,TM,TN,BLOCK_SIZE"
            );
        }
        let mut v = [0u32; 8];
        for (slot, part) in v.iter_mut().zip(parts.iter()) {
            *slot = part
                .parse::<u32>()
                .unwrap_or_else(|_| panic!("invalid integer {part:?} in CANDLE_VK_GEMM_TILE"));
        }
        Some(VulkanGemmTile {
            bm: v[0],
            bn: v[1],
            wm: v[2],
            wn: v[3],
            wmiter: v[4],
            tm: v[5],
            tn: v[6],
            block_size: v[7],
        })
    })
}

fn validate_vulkan_gemm_tile(
    tile: VulkanGemmTile,
    warp: u32,
    aligned: bool,
    f32_aligned_vec_store: bool,
    bk16: bool,
    n: usize,
    padded_m: usize,
    max_workgroup_invocations: u32,
) -> Result<()> {
    let VulkanGemmTile {
        bm,
        bn,
        wm,
        wn,
        wmiter,
        tm,
        tn,
        block_size,
    } = tile;
    if bm == 0
        || bn == 0
        || wm == 0
        || wn == 0
        || wmiter == 0
        || tm < 2
        || tm % 2 != 0
        || tn == 0
        || block_size == 0
        || warp == 0
    {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE fields: {tile:?}");
    }
    if f32_aligned_vec_store && tm != 4 {
        crate::bail!(
            "CANDLE_VK_GEMM_TILE TM must be 4 for matmul_f32_f32_aligned_fp32 (vectorized store requires TM=4): {tile:?}"
        );
    }
    if bm % wm != 0 || bn % wn != 0 || wm % wmiter != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE warp/tile divisibility: {tile:?}");
    }
    let wsubm = wm / wmiter;
    if wsubm == 0 || wsubm % tm != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE WSUBM/TM: {tile:?}");
    }
    let denom = warp
        .checked_mul(tm)
        .and_then(|x| x.checked_mul(tn))
        .and_then(|x| x.checked_mul(wmiter))
        .ok_or_else(|| Error::Msg("CANDLE_VK_GEMM_TILE overflow".into()))?;
    let num = wm
        .checked_mul(wn)
        .ok_or_else(|| Error::Msg("CANDLE_VK_GEMM_TILE overflow".into()))?;
    if num % denom != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE warp tile/WARP product: {tile:?}");
    }
    let wniter = num / denom;
    if wniter == 0 || wn % wniter != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE WNITER: {tile:?}");
    }
    let wsubn = wn / wniter;
    if wsubn == 0 || wsubn % tn != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE WSUBN/TN: {tile:?}");
    }
    if (wsubm / tm).checked_mul(wsubn / tn) != Some(warp) {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE thread/lane coverage: {tile:?}");
    }
    let warps = (bm / wm) * (bn / wn);
    if block_size != warp * warps {
        crate::bail!(
            "invalid CANDLE_VK_GEMM_TILE BLOCK_SIZE={block_size}, expected {} for {tile:?}",
            warp * warps
        );
    }
    if block_size > max_workgroup_invocations {
        crate::bail!(
            "CANDLE_VK_GEMM_TILE BLOCK_SIZE={block_size} exceeds device limit {max_workgroup_invocations}: {tile:?}"
        );
    }
    // Exact fp16/fp32 mul_mm variants use fp32 shared storage, two floats per
    // shared slot: BK=32 -> SHMEM_STRIDE=17, BK=16 -> SHMEM_STRIDE=9.
    let (bk, shmem_stride) = if bk16 { (16u32, 9u32) } else { (32u32, 17u32) };
    let shared_bytes = (bm + bn)
        .checked_mul(shmem_stride)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| Error::Msg("CANDLE_VK_GEMM_TILE shared-size overflow".into()))?;
    if shared_bytes > 32768 {
        crate::bail!(
            "CANDLE_VK_GEMM_TILE shared memory {shared_bytes} exceeds 32768 B (BK={bk}): {tile:?}"
        );
    }
    let (load_vec, batch) = if aligned { (4u32, 1u32) } else { (1u32, 2u32) };
    let stride_num = block_size
        .checked_mul(load_vec)
        .and_then(|x| x.checked_mul(batch))
        .ok_or_else(|| Error::Msg("CANDLE_VK_GEMM_TILE loadstride overflow".into()))?;
    if stride_num % bk != 0 {
        crate::bail!("invalid CANDLE_VK_GEMM_TILE loadstride (BK={bk}): {tile:?}");
    }
    let loadstride = stride_num / bk;
    if loadstride == 0 || bm % loadstride != 0 || bn % loadstride != 0 {
        crate::bail!(
            "invalid CANDLE_VK_GEMM_TILE loadstride={loadstride} must divide BM={bm} and BN={bn} (BK={bk}): {tile:?}"
        );
    }
    if aligned
        && (n % bm as usize != 0 || padded_m % bn as usize != 0)
    {
        crate::bail!(
            "CANDLE_VK_GEMM_TILE aligned variant requires N % BM == 0 and padded_M % BN == 0: n={n}, padded_m={padded_m}, tile={tile:?}"
        );
    }
    Ok(())
}

/// Selects the f32 softmax kernel variant. Both variants keep the exact
/// arithmetic and workgroup-reduction order of `soft_max.comp` (bit-identical
/// output); the shared variant only caches the row in shared memory so the max,
/// sum and normalize passes do one global read and one global write instead of
/// up to three reads and two writes. `CANDLE_VK_SOFTMAX_VARIANT=base|shared`
/// overrides the default.
fn vulkan_softmax_variant() -> &'static str {
    static VARIANT: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    *VARIANT.get_or_init(|| {
        match std::env::var("CANDLE_VK_SOFTMAX_VARIANT")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .as_deref()
        {
            Some("base") => "base",
            _ => "shared",
        }
    })
}

/// Cap on the number of power-of-two size classes the GPU buffer pool and the
/// deferred-free reuse path may skip upward when reusing a larger buffer
/// (`CANDLE_VK_POOL_MAX_SLACK_CLASSES`). Default 1 bounds a request to buffers
/// at most 2x its size class (up to 4x the requested bytes); 0 disables the
/// cap and restores the unbounded search. Bounding the per-request ratio stops
/// a small allocation from pinning a much larger pooled/deferred buffer (e.g.
/// the 519 MiB embedding-table clone revived for a 0.6 MB logits tensor on
/// qwen2.5-0.5b). The total padding pinned this way is also bounded by
/// `CANDLE_VK_POOL_MAX_PINNED_SLACK_BYTES` (see `VulkanPoolBudgets`).
/// Set 0 only for dense vision models (vggt/pi3/pi3x), where the 4x cap was
/// measured to raise deferred-free traffic from 166 GiB to 421 GiB and double
/// vggt's wall time.
fn vulkan_pool_max_slack_classes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_POOL_MAX_SLACK_CLASSES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlBinaryParams {
    ne: u32,
    ne00: u32,
    ne01: u32,
    ne02: u32,
    ne03: u32,
    nb00: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    ne10: u32,
    ne11: u32,
    ne12: u32,
    ne13: u32,
    nb10: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    ne20: u32,
    ne21: u32,
    ne22: u32,
    ne23: u32,
    nb20: u32,
    nb21: u32,
    nb22: u32,
    nb23: u32,
    misalign_offsets: u32,
    param1: f32,
    param2: f32,
    param3: i32,
    aoffset_ext: u32,
    boffset_ext: u32,
    doffset_ext: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlUnaryParams {
    ne: u32,
    ne00: u32,
    ne01: u32,
    ne02: u32,
    nb00: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    ne10: u32,
    ne11: u32,
    ne12: u32,
    nb10: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    misalign_offsets: u32,
    param1: f32,
    param2: f32,
    ne0_012mp: u32,
    ne0_012l: u32,
    ne0_01mp: u32,
    ne0_01l: u32,
    ne0_0mp: u32,
    ne0_0l: u32,
    ne1_012mp: u32,
    ne1_012l: u32,
    ne1_01mp: u32,
    ne1_01l: u32,
    ne1_0mp: u32,
    ne1_0l: u32,
    aoffset_ext: u32,
    doffset_ext: u32,
}

/// Push constants for `transpose_2d.comp` (B41 tiled rank-2 transpose).
#[repr(C)]
#[derive(Clone, Copy)]
struct Transpose2dParams {
    dim0: u32,
    dim1: u32,
    src_s1: u32,
    src_offset: u32,
    dst_offset: u32,
}

/// Push constants for `copy_rows.comp` (B41 coalesced strided-row copy).
#[repr(C)]
#[derive(Clone, Copy)]
struct CopyRowsParams {
    n_rows: u32,
    row_len: u32,
    src_row_stride: u32,
    src_offset: u32,
    dst_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanRawFillParams {
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    offset_dst: u32,
    dst_nb0: u32,
    dst_nb1: u32,
    dst_nb2: u32,
    dst_nb3: u32,
    value0: u32,
    value1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanRandParams {
    seed_lo: u32,
    seed_hi: u32,
    ne: u32,
    min_val: f32,
    max_val: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanRandNormalParams {
    seed_lo: u32,
    seed_hi: u32,
    ne: u32,
    mean: f32,
    std: f32,
}

/// Push-constant params for the fused LayerNorm->RoPE kernel
/// (rope_layernorm_f32). Mirrors the push_constant block in
/// rope_layernorm.comp field for field.
#[repr(C)]
#[derive(Clone, Copy)]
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

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanWhereU8Params {
    ne: u32,
    ne0: u32,
    ne1: u32,
    ne2: u32,
    ne3: u32,
    offset_cond: u32,
    offset_true: u32,
    offset_false: u32,
    cond_nb0: u32,
    cond_nb1: u32,
    cond_nb2: u32,
    cond_nb3: u32,
    true_nb0: u32,
    true_nb1: u32,
    true_nb2: u32,
    true_nb3: u32,
    false_nb0: u32,
    false_nb1: u32,
    false_nb2: u32,
    false_nb3: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlSumRowsParams {
    n_cols: u32,
    ne01: u32,
    ne02: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    weight: f32,
    misalign_offsets: u32,
    ne0_12mp: u32,
    ne0_12l: u32,
    ne0_1mp: u32,
    ne0_1l: u32,
    aoffset_ext: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IntSumRowsParams {
    n_cols: u32,
    ne01: u32,
    ne02: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    misalign_offsets: u32,
    ne0_12mp: u32,
    ne0_12l: u32,
    ne0_1mp: u32,
    ne0_1l: u32,
    aoffset_ext: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IntExtremaParams {
    kx: u32,
    ky: u32,
    mode: u32,
    pad: u32,
}

/// Push constants for the native `reduce_extrema.comp` / `argextrema.comp`
/// kernels. The non-reduced dimensions are stored in original dimension order
/// as up to three `(length, stride)` pairs (padded with `(1, 0)`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ReduceExtremaParams {
    n_reduce: u32,
    reduce_stride: u32,
    src_offset: u32,
    dst_offset: u32,
    n_rows: u32,
    mode: u32,
    n0: u32,
    s0: u32,
    n1: u32,
    s1: u32,
    n2: u32,
    s2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlSoftmaxParams {
    kx: u32,
    ky: u32,
    ne00: u32,
    ne01: u32,
    ne02: u32,
    ne12: u32,
    ne13: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    scale: f32,
    max_bias: f32,
    m0: f32,
    m1: f32,
    n_head_log2: u32,
    nrows_x: u32,
    has_sinks: u32,
    src_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanRopeParams {
    rope_mode: u32,
    nrows: u32,
    n_dims: u32,
    freq_scale: f32,
    freq_base: f32,
    ext_factor: f32,
    attn_factor: f32,
    corr_dims: [f32; 2],
    theta_scale: f32,
    has_ff: u32,
    sections: [i32; 4],
    is_imrope: u32,
    is_back: u32,
    set_rows_stride: u32,
    ne00: u32,
    ne01: u32,
    ne02: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanF64MatmulParams {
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
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanMatmulParams {
    m: u32,
    n: u32,
    k: u32,
    stride_a: u32,
    stride_b: u32,
    stride_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    base_work_group_z: u32,
    num_batches: u32,
    k_split: u32,
    ne02: u32,
    ne12: u32,
    broadcast2: u32,
    broadcast3: u32,
    padded_n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanMatVecParams {
    ncols: u32,
    stride_a: u32,
    stride_b: u32,
    stride_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    fusion_flags: u32,
    base_work_group_y: u32,
    ne02: u32,
    ne12: u32,
    broadcast2: u32,
    broadcast3: u32,
}

/// Push-constant layout for the m == 1 batched GEMV shader (`batched_gemv_f32`).
///
/// One dispatch covers all `batch` matrices: A is a shared (batch, k) vector set,
/// B is a contiguous (batch, n, k) matrix, D is the (batch, n) result. Mirrors
/// the GLSL `parameter` block in `batched_gemv_f32.comp` (9 u32s).
#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanBatchedGemvParams {
    k_dim: u32,
    n_dim: u32,
    batch: u32,
    offset_a: u32,
    offset_b: u32,
    offset_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
}

/// Push-constant layout for the m == 1 N-major GEMV (`gemv_nmajor_*`): B is
/// stored (k, n) with n contiguous, read in place without a transpose copy.
/// Mirrors the GLSL `parameter` block in `gemv_nmajor.comp` (9 u32s).
#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanGemvNmajorParams {
    k_dim: u32,
    n_dim: u32,
    offset_a: u32,
    offset_b: u32,
    offset_d: u32,
    stride_a: u32,
    stride_b: u32,
    bias_offset: u32,
    has_bias: u32,
}

/// Push-constant layout for `upsample_gather.comp` (9 u32s).
#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanUpsampleParams {
    ne: u32,
    bc: u32,
    src_h: u32,
    src_w: u32,
    out_h: u32,
    out_w: u32,
    offset_src: u32,
    offset_dst: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanMatVecIdParams {
    ncols: u32,
    stride_a: u32,
    stride_b: u32,
    stride_d: u32,
    batch_stride_a: u32,
    batch_stride_b: u32,
    batch_stride_d: u32,
    fusion_flags: u32,
    nei0: u32,
    ne11: u32,
    expert_i1: u32,
    nbi1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanQuantizeQ8_1Params {
    ne: u32,
    num_blocks: u32,
    scale_bits: u32,
}

/// Push constants for the Q4_1/Q5_0/Q5_1 quantize kernels. `scale_bits` is the
/// f32 bit pattern of the block scale divisor, passed as runtime data so the
/// SPIR-V optimizer cannot constant-fold the division chain (glslc rewrites
/// `x/15.0` and `1.0/(x/15.0)` into 1-ulp-different forms, breaking exact
/// byte parity with the CPU path).
#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanQuantizeScaleParams {
    ne: u32,
    num_blocks: u32,
    scale_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanDequantizeParams {
    m: u32,
    k: u32,
    stride_a: u32,
    stride_b: u32,
    nel: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanRepackQ8_1ToQ8_0Params {
    num_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanIm2ColParams {
    dst_addr: [u32; 2],
    batch_offset: u32,
    offset_delta: u32,
    ic: u32,
    iw: u32,
    ih: u32,
    ow: u32,
    oh: u32,
    kw: u32,
    kh: u32,
    oh_batch: u32,
    chw: u32,
    s0: i32,
    s1: i32,
    p0: i32,
    p1: i32,
    d0: i32,
    d1: i32,
    batch_ic: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanPool2dParams {
    iw: u32,
    ih: u32,
    ow: u32,
    oh: u32,
    oc: u32,
    pelements: u32,
    op: u32,
    k0: i32,
    k1: i32,
    s0: i32,
    s1: i32,
    p0: i32,
    p1: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VulkanConv2dParams {
    cout: u32,
    cin: u32,
    n: u32,
    w: u32,
    h: u32,
    ow: u32,
    oh: u32,
    nb01: u32,
    nb02: u32,
    nb03: u32,
    nb11: u32,
    nb12: u32,
    nb13: u32,
    nb1: u32,
    nb2: u32,
    nb3: u32,
    owmp: u32,
    owl: u32,
    owohmp: u32,
    owohl: u32,
}

#[derive(thiserror::Error, Debug)]
pub enum VulkanError {
    #[error("{0}")]
    Message(String),
}

impl From<String> for VulkanError {
    fn from(e: String) -> Self {
        Self::Message(e)
    }
}

#[derive(Debug, Clone)]
pub struct VulkanDevice {
    inner: Arc<VulkanInner>,
}

// Same wgpu/ash auto-trait recursion overflow (E0275) as WgpuDevice: fields are
// genuinely Send+Sync (ash::Entry/Instance and vk handles are Send+Sync), but
// rustc's solver recurses too deep. Short-circuit explicitly. Cross-thread
// access to the single-threaded recording/submission state is serialized by
// `VulkanInner::op_lock` (see `VulkanOpLock`).
unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

/// Device-level reentrant operation lock.
///
/// The backend records commands into one active command buffer per queue and
/// keeps batching/pool invariants that assume a single recording thread (for
/// example `flush_active_batch` removes a batch from the active slot before it
/// is pushed to `pending_submissions`, so a concurrent readback could observe
/// "no active batch and no pending submission" and read stale staging memory).
/// Candle allows a `Device` to be shared across threads (`Arc<Device>`,
/// `thread::scope`), so every public storage/device operation and every buffer
/// drop path that mutates the pools takes this lock. It is reentrant on the
/// same thread so nested calls (a storage op calling another storage op, or
/// temporaries dropping inside an op) never deadlock; the single-threaded cost
/// is one uncontended mutex lock/unlock pair per top-level operation.
struct VulkanOpLock {
    state: Mutex<VulkanOpLockState>,
    cvar: Condvar,
}

#[derive(Default)]
struct VulkanOpLockState {
    owner: Option<std::thread::ThreadId>,
    depth: usize,
    waiters: usize,
}

impl VulkanOpLock {
    fn new() -> Self {
        Self {
            state: Mutex::new(VulkanOpLockState::default()),
            cvar: Condvar::new(),
        }
    }

    /// Acquires the lock and returns an owned guard (holds an `Arc` to the
    /// lock, not a borrow of the device) so callers keep full access to `self`.
    #[must_use = "holding the guard keeps the device operation lock held"]
    fn lock_arc(self: &Arc<Self>) -> VulkanOpGuard {
        let current = std::thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match state.owner {
                Some(owner) if owner == current => {
                    state.depth += 1;
                    return VulkanOpGuard {
                        lock: Arc::clone(self),
                        _not_send: PhantomData,
                    };
                }
                Some(_) => {
                    state.waiters += 1;
                    state = self.cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                    state.waiters -= 1;
                }
                None => {
                    state.owner = Some(current);
                    state.depth = 1;
                    return VulkanOpGuard {
                        lock: Arc::clone(self),
                        _not_send: PhantomData,
                    };
                }
            }
        }
    }

    /// Number of threads currently parked waiting to acquire the lock.
    #[cfg(test)]
    fn waiter_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).waiters
    }
}

/// RAII guard for the reentrant device operation lock.
///
/// The guard is `!Send`: `Drop` decrements the owning thread's recursion
/// depth, so moving it to another thread would release the lock while the
/// acquiring thread is still inside its critical section.
#[must_use = "dropping the guard immediately releases the device operation lock"]
struct VulkanOpGuard {
    lock: Arc<VulkanOpLock>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for VulkanOpGuard {
    fn drop(&mut self) {
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.depth -= 1;
        if state.depth == 0 {
            state.owner = None;
            drop(state);
            self.lock.cvar.notify_one();
        }
    }
}

struct VulkanInner {
    /// Serializes operations on the single-threaded batching/submission state.
    /// Always acquired before any internal mutex (never while holding one).
    op_lock: Arc<VulkanOpLock>,
    ordinal: usize,
    physical_device_name: String,
    physical_device_type: vk::PhysicalDeviceType,
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    vendor_id: u32,
    integer_dot_product: bool,
    /// shaderFloat64 feature enabled; required for native F64 compute.
    shader_float64: bool,
    /// Effective F16 compute capability: core `shaderFloat16` (enabled via
    /// `PhysicalDeviceVulkan12Features`) OR `VK_AMD_gpu_shader_half_float`
    /// (extension advertised and 16-bit storage available). Required by
    /// shaders that perform arithmetic on float16 values (storage-only F16
    /// kernels do not need it). Kept true on vendor-extension-only AMD GCN
    /// 1.x devices (`VK_AMD_gpu_shader_half_float` without core
    /// `shaderFloat16`, e.g. RX 570) so Lux3D F16 block math / VAE torso can
    /// keep the lower-VRAM F16 path. Does NOT gate native/coopmat F16 GEMM
    /// selection; that uses `native_f16_matmul` so GCN 1.x takes the
    /// measured-faster F16-input/F32-compute fallback.
    shader_float16: bool,
    /// Native F16 GEMM eligibility: core `shaderFloat16` advertised and
    /// enabled via `PhysicalDeviceVulkan12Features`. Gates all native/coopmat
    /// F16 matmul arms (`matmul_f16_{aligned,}cm1`, `matmul_f16_aligned`,
    /// `matmul_f16`). False on vendor-extension-only AMD GCN 1.x devices
    /// (emulated/1:1 F16), whose native F16 GEMM measured slower than the
    /// `matmul_f16_*_fp32` fallback; true on core-`shaderFloat16` devices
    /// (newer AMD Vega/RDNA, NVIDIA RTX).
    native_f16_matmul: bool,
    /// `VK_AMD_gpu_shader_half_float` enabled (extension advertised and
    /// 16-bit storage available). Diagnostic/authorization flag; contributes
    /// to effective `shader_float16` (F16 capability) but does not by itself
    /// enable native F16 GEMM selection (see `native_f16_matmul`).
    amd_gpu_shader_half_float: bool,
    /// VK_KHR_cooperative_matrix enabled (tensor-core style GEMM shaders).
    cooperative_matrix: bool,
    /// Device exposes subgroup cooperative matrices with signed 8-bit A/B and
    /// signed 32-bit accumulate/result (int8 tensor-core MMA usable by the
    /// mmq coopmat kernel). `coopmat_int8_k` is the MMA K size (16 or 32).
    coopmat_int8: bool,
    coopmat_int8_k: u32,
    /// Device exposes the exact F16 coopmat config used by
    /// `matmul_f16_{aligned_,}cm1`: subgroup scope, 16x16x16, F16 A/B,
    /// F32 C/result.
    coopmat_f16: bool,
    subgroup_arithmetic: bool,
    subgroup_size: u32,
    subgroup_size_control: bool,
    compute_full_subgroups: bool,
    subgroup_min_size: u32,
    subgroup_max_size: u32,
    max_workgroup_size_log2: u32,
    max_workgroup_count_x: u32,
    max_workgroup_count_y: u32,
    max_workgroup_count_z: u32,
    max_push_constants_size: u32,
    robust_buffer_access: bool,
    vulkan_memory_model: bool,
    non_coherent_atom_size: u64,
    device: ash::Device,
    driver_pipeline_cache: vk::PipelineCache,
    queue_family_index: u32,
    queue: vk::Queue,
    transfer_queue_family_index: Option<u32>,
    transfer_queue: Option<vk::Queue>,
    allocator: Mutex<Option<Allocator>>,
    seed_value: RwLock<u64>,
    pipeline_cache: Mutex<VulkanPipelineCacheState>,
    pending_submissions: Mutex<Vec<VulkanPendingSubmission>>,
    active_compute_batch: Mutex<Option<VulkanActiveBatch>>,
    active_transfer_batch: Mutex<Option<VulkanActiveBatch>>,
    reusable_compute_submissions: Mutex<Vec<VulkanSubmissionResources>>,
    reusable_transfer_submissions: Mutex<Vec<VulkanSubmissionResources>>,
    /// Unified submission ordering across both queues. Each flushed submission
    /// waits on the previous submission's signal semaphore regardless of which
    /// queue it runs on, so submission N+1 cannot start executing on the GPU
    /// before N has fully completed, including cross-queue dependencies. This
    /// is what makes `gpu_buffer_pool` reuse (including reuse of a buffer whose
    /// tensor was freed by the CPU while its last submission is still in
    /// flight) safe without host fence waits: memory handed to the next command
    /// is guaranteed to be done with its previous use. Pipeline barriers alone
    /// were measured insufficient here (sporadic VK_ERROR_DEVICE_LOST on
    /// WDDM/NVIDIA when the CPU recorded far ahead).
    submit_sync: VulkanQueueSubmitSync,
    deferred_buffer_frees: Mutex<VulkanDeferredFreeList>,
    /// Hot-path counter tracking ops since the last amortized submission cleanup.
    /// See `cleanup_pending_submissions_amortized` / `CLEANUP_DEBT_THRESHOLD`.
    alloc_cleanup_debt: AtomicU32,
    /// Pool of reusable upload staging buffers, keyed by size class (power-of-two).
    upload_staging_pool: Mutex<HashMap<usize, Vec<Arc<VulkanBuffer>>>>,
    /// Pool of reusable readback staging buffers, keyed by size class (power-of-two).
    readback_staging_pool: Mutex<HashMap<usize, Vec<Arc<VulkanBuffer>>>>,
    /// Staging buffers whose GPU references have been released and are pending
    /// return to the pool (drained during cleanup).
    staging_pending_return: Mutex<Vec<Arc<VulkanBuffer>>>,
    /// Pool of reusable non-staging GPU compute buffers, keyed by power-of-two
    /// byte class. A dropped buffer is reusable immediately because every
    /// same-queue submission is chained to its predecessor by a binary
    /// semaphore (`VulkanQueueSubmitSync`), so the GPU cannot start commands
    /// that reuse the memory before the submission that last used it has
    /// completed. No fence wait is needed to hand memory back out.
    gpu_buffer_pool: Mutex<HashMap<usize, Vec<Arc<VulkanBuffer>>>>,
    /// Resident bytes in `gpu_buffer_pool`, maintained incrementally so the
    /// hot drop path does not walk the pool.
    gpu_pool_bytes: AtomicUsize,
    /// VRAM-scaled pool budgets computed from the device-local heap at init.
    pool_budgets: VulkanPoolBudgets,
    /// Timestamp (ms on `vulkan_pool_clock_ms`) of the last recycle-pool park
    /// or reuse. Used to trim the pool after a long idle period.
    gpu_pool_last_activity_ms: AtomicU64,
    /// Env-gated (CANDLE_VULKAN_GPU_PROFILE=1) GPU timestamp profiler.
    gpu_profile: Option<VulkanGpuProfiler>,
    /// Next `VulkanBuffer::alloc_seq` value. See `VulkanBuffer::alloc_seq`.
    next_buffer_seq: AtomicU64,
    /// Per-queue submission sequence counters. Every batch gets the next value
    /// when it starts recording; the value travels with the submission into
    /// `VulkanPendingSubmission`. Deferred frees wait until the last submission
    /// that used the buffer retires (see `VulkanBuffer::last_use`).
    next_compute_batch_seq: AtomicU64,
    next_transfer_batch_seq: AtomicU64,
    retired_compute_batch_seq: AtomicU64,
    retired_transfer_batch_seq: AtomicU64,
    /// Number of transfer submissions handed to the GPU so far (incremented
    /// after a successful `queue_submit`). `wait_for_transfer_dependencies`
    /// uses it to skip the flush + pending scan when nothing was recorded on
    /// the transfer queue since the previous full drain.
    transfer_submission_seq: AtomicU64,
    /// Value of `transfer_submission_seq` observed after the last full
    /// transfer-dependency drain.
    transfer_deps_seen: AtomicU64,
}

impl VulkanDevice {
    /// Acquire the device-level operation lock for the duration of one public
    /// storage/device operation. Reentrant on the same thread.
    #[must_use = "holding the guard keeps the device operation lock held"]
    fn lock_ops(&self) -> VulkanOpGuard {
        self.inner.op_lock.lock_arc()
    }

    pub fn physical_device_name(&self) -> &str {
        &self.inner.physical_device_name
    }

    pub fn physical_device_type(&self) -> vk::PhysicalDeviceType {
        self.inner.physical_device_type
    }

    pub fn integer_dot_product_supported(&self) -> bool {
        self.inner.integer_dot_product
    }

    /// Returns true when the physical device exposes `shaderFloat64`.
    pub fn shader_float64_supported(&self) -> bool {
        self.inner.shader_float64
    }

    /// Returns true when effective F16 compute capability is active: core
    /// `shaderFloat16` enabled OR `VK_AMD_gpu_shader_half_float` available.
    /// True on vendor-extension-only AMD GCN 1.x / RX 570 so F16 capability
    /// consumers (e.g. Lux3D F16 block math / VAE torso for lower VRAM) stay
    /// on the F16 path. Native/coopmat F16 GEMM selection uses
    /// `native_f16_matmul_supported()` instead.
    pub fn shader_float16_supported(&self) -> bool {
        self.inner.shader_float16
    }

    /// Returns true when native/coopmat F16 GEMM kernels are eligible: core
    /// `shaderFloat16` advertised and enabled. False on vendor-extension-only
    /// AMD GCN 1.x devices (`VK_AMD_gpu_shader_half_float` without core
    /// `shaderFloat16`), so F16 matmul falls through to the faster
    /// `matmul_f16_*_fp32` F16-input/F32-compute fallback even though
    /// `shader_float16_supported()` remains true for F16 capability.
    pub fn native_f16_matmul_supported(&self) -> bool {
        self.inner.native_f16_matmul
    }

    pub fn subgroup_arithmetic_supported(&self) -> bool {
        self.inner.subgroup_arithmetic
    }

    pub fn subgroup_size(&self) -> u32 {
        self.inner.subgroup_size
    }

    pub fn subgroup_size_control_supported(&self) -> bool {
        self.inner.subgroup_size_control
    }

    pub fn subgroup_min_size(&self) -> u32 {
        self.inner.subgroup_min_size
    }

    pub fn subgroup_max_size(&self) -> u32 {
        self.inner.subgroup_max_size
    }

    fn advance_rand_seed(&self, count: usize) -> Result<u64> {
        let mut guard = self
            .inner
            .seed_value
            .write()
            .map_err(|_| Error::msg("vulkan seed lock poisoned"))?;
        let seed_at_call = *guard;
        *guard = seed_at_call.wrapping_add(count as u64);
        Ok(seed_at_call)
    }

    fn run_rand_kernel(
        &self,
        shape: &Shape,
        kernel_dtype: DType,
        spirv_name: &str,
        params_bytes: &[u8],
    ) -> Result<VulkanStorage> {
        let count = shape.elem_count();
        let storage = unsafe { self.alloc_uninit(shape, kernel_dtype)? };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let bindings = [VulkanBinding::Storage(&storage.buffer)];
        // Clamp the x dimension to the device limit; the shader grid-strides
        // over the remainder (rand_* loops `idx += gl_NumWorkGroups.x * ...`).
        let workgroups =
            u32::try_from(count.div_ceil(256))?.min(self.inner.max_workgroup_count_x.max(1));
        self.run_compute(spirv, &bindings, Some(params_bytes), workgroups)?;
        Ok(storage)
    }

    fn rand_uniform_gpu(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<VulkanStorage> {
        let count = shape.elem_count();
        if count == 0 {
            return self.zeros_impl(shape, dtype);
        }
        let seed = self.advance_rand_seed(count)?;
        let kernel_dtype = match dtype {
            DType::F32 => DType::F32,
            DType::F64 => DType::F64,
            DType::F16 | DType::BF16 => DType::F32,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "rand_uniform").bt()),
        };
        let params = VulkanRandParams {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            ne: count.try_into()?,
            min_val: min as f32,
            max_val: max as f32,
        };
        let spirv_name = match kernel_dtype {
            DType::F32 => "rand_uniform_f32",
            DType::F64 => "rand_uniform_f64",
            _ => unreachable!(),
        };
        let storage =
            self.run_rand_kernel(shape, kernel_dtype, spirv_name, any_as_bytes(&params))?;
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
    ) -> Result<VulkanStorage> {
        let count = shape.elem_count();
        if count == 0 {
            return self.zeros_impl(shape, dtype);
        }
        let seed = self.advance_rand_seed(count)?;
        let kernel_dtype = match dtype {
            DType::F32 => DType::F32,
            DType::F64 => DType::F64,
            DType::F16 | DType::BF16 => DType::F32,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "rand_normal").bt()),
        };
        let params = VulkanRandNormalParams {
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            ne: count.try_into()?,
            mean: mean as f32,
            std: std as f32,
        };
        let spirv_name = match kernel_dtype {
            DType::F32 => "rand_normal_f32",
            DType::F64 => "rand_normal_f64",
            _ => unreachable!(),
        };
        let storage =
            self.run_rand_kernel(shape, kernel_dtype, spirv_name, any_as_bytes(&params))?;
        if kernel_dtype == dtype {
            Ok(storage)
        } else {
            storage.to_dtype(&Layout::contiguous(shape), dtype)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmissionQueueKind {
    Compute,
    Transfer,
}

/// Unified binary-semaphore submission chain shared by the compute and
/// transfer queues. A submission waits on the previous submission's signal
/// (regardless of which queue that previous submission ran on) and signals its
/// own; the wait semaphore is returned to `free` when the waiting submission
/// retires (its wait has then consumed the signal), so the ring stays bounded
/// by the CPU-ahead window.
struct VulkanQueueSubmitSync {
    submit_lock: Mutex<()>,
    last_signal: Mutex<Option<vk::Semaphore>>,
    free: Mutex<Vec<vk::Semaphore>>,
}

impl VulkanQueueSubmitSync {
    fn new() -> Self {
        Self {
            submit_lock: Mutex::new(()),
            last_signal: Mutex::new(None),
            free: Mutex::new(Vec::new()),
        }
    }
}

struct VulkanPendingSubmission {
    resources: VulkanSubmissionResources,
    queue_kind: SubmissionQueueKind,
    /// Batch sequence number (per queue). Retirement advances the queue's
    /// `retired_*_batch_seq`, which unblocks deferred frees.
    seq: u64,
    retained_buffers: Vec<Arc<VulkanBuffer>>,
    /// Pipelines referenced by this submission's command buffer, kept alive
    /// until retirement so cache eviction cannot destroy an in-flight pipeline.
    /// Held purely for its drop side effect; never read directly.
    #[allow(dead_code)]
    retained_pipelines: Vec<Arc<VulkanCachedPipeline>>,
    /// Semaphore this submission waited on (the previous submission's signal).
    /// Returned to the queue's free list once this submission retires.
    wait_semaphore: Option<vk::Semaphore>,
    /// Profiler metadata; consumed (and aggregated) when the submission retires.
    profile: Option<VulkanBatchProfile>,
}

struct VulkanActiveBatch {
    resources: VulkanSubmissionResources,
    queue_kind: SubmissionQueueKind,
    /// Per-queue sequence number assigned when the batch starts recording.
    seq: u64,
    dispatch_count: u32,
    copy_count: u32,
    descriptor_set_count: u32,
    allocated_descriptor_set_count: u32,
    storage_descriptor_count: u32,
    transfer_bytes: usize,
    compute_bytes: usize,
    /// Distinct buffers bound by this batch. `compute_bytes` is a resident-set
    /// estimate, so a buffer bound by several dispatches in the batch must only
    /// be counted once; counting it per dispatch closed a batch every ~6
    /// dispatches on a 2 GB Q8_0 model and turned each close into a WDDM
    /// submission.
    bound_buffers: HashMap<vk::Buffer, ()>,
    /// `VulkanBuffer::alloc_seq` observed when this batch started. Only buffers
    /// allocated at or after this point count toward `compute_bytes`: the cap
    /// exists to bound bytes a batch makes resident, and pre-loaded weights are
    /// resident regardless of how many dispatches share the batch.
    start_alloc_seq: u64,
    /// Staging buffers used by recorded copies/fills. Retained strongly (not
    /// Weak): a staging buffer returned to the staging pool before the copy
    /// executes could be overwritten by a later upload in the same batch.
    /// Non-staging buffers do not need this: `gpu_buffer_pool` keeps their
    /// memory resident and stream-ordered reuse is safe.
    copy_retained: Vec<Arc<VulkanBuffer>>,
    /// Pipelines recorded into this batch. Holding an `Arc` here (and later in
    /// the pending submission) makes eviction from the pipeline cache safe:
    /// an evicted pipeline is destroyed only once its retired-list `Arc` is the
    /// last one, i.e. no active or in-flight command buffer can reference it.
    retained_pipelines: Vec<Arc<VulkanCachedPipeline>>,
    cached_descriptor_sets: HashMap<vk::DescriptorSetLayout, SmallVec<[vk::DescriptorSet; 8]>>,
    /// One entry per dispatch (profiler only): the SPIR-V module name.
    profile_names: Vec<Option<&'static str>>,
    /// Profiler query slot (base query index = slot * GPU_PROFILE_QUERIES_PER_BATCH).
    profile_slot: u32,
}

struct VulkanSubmissionResources {
    fence: vk::Fence,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    descriptor_pool: vk::DescriptorPool,
}

impl VulkanActiveBatch {
    fn has_commands(&self) -> bool {
        self.dispatch_count > 0 || self.copy_count > 0
    }
}

/// Two timestamps per dispatch (start/end); `MAX_BATCH_DISPATCHES` caps the
/// number of dispatches a single batch can hold.
const GPU_PROFILE_QUERIES_PER_BATCH: u32 = 2 * 64;
/// Batches on the same queue may execute concurrently (Vulkan gives no
/// implicit cross-submission ordering), so each batch timestamps into its own
/// query-pool slot; a slot is only reused after GPU_PROFILE_BATCH_SLOTS later
/// batches began, which is far more in-flight batches than the amortized
/// cleanup keeps pending.
const GPU_PROFILE_BATCH_SLOTS: u32 = 256;
const GPU_PROFILE_TOTAL_QUERIES: u32 = GPU_PROFILE_QUERIES_PER_BATCH * GPU_PROFILE_BATCH_SLOTS;

/// Env-gated (CANDLE_VULKAN_GPU_PROFILE=1) GPU timestamp profiler. One query
/// pool + one host-visible results buffer per device; each compute batch resets
/// the pool, writes a timestamp pair around every dispatch, copies the results
/// at flush time, and the per-kernel GPU time is aggregated when the batch's
/// submission is retired.
struct VulkanGpuProfiler {
    query_pool: vk::QueryPool,
    results_buffer: vk::Buffer,
    allocation: Option<Allocation>,
    timestamp_period_ns: f32,
    next_batch_slot: std::sync::atomic::AtomicU32,
}

struct VulkanBatchProfile {
    query_count: u32,
    first_query: u64,
    names: Arc<Vec<Option<&'static str>>>,
}

struct GpuProfileAggregate {
    wall_start: std::time::Instant,
    entries: HashMap<&'static str, (f64, u64)>,
}

static GPU_PROFILE_STATE: Mutex<Option<GpuProfileAggregate>> = Mutex::new(None);

/// Env-gated (CANDLE_VULKAN_CPU_PROFILE=1) CPU-side phase timers for the
/// dispatch hot path. Accumulated nanoseconds + call counts per phase; printed
/// by `vulkan_cpu_profile_report()` (wired into the lux3d CLI). Zero overhead
/// when disabled (one AtomicBool load per dispatch).
pub struct VulkanCpuProfilePhase {
    pub name: &'static str,
    pub nanos: AtomicU64,
    pub count: AtomicU64,
}

pub static VULKAN_CPU_PROFILE_ENABLED: AtomicBool = AtomicBool::new(false);
pub static VULKAN_CPU_PROFILE_PHASES: [VulkanCpuProfilePhase; 50] = [
    VulkanCpuProfilePhase {
        name: "transfer_deps",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "cleanup_amortized",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "pipeline_lookup",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "batch_capacity",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "descriptor_set",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "cmd_record",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_uninit",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_pool_hit",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_deferred_hit",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_scratch_hit",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "scratch_donate",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "drain_scan",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "drain_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_allocator",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_vkcreate",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_vkreqs",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_gpu_alloc",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_bind",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_sync_retry",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_size_lt1m",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_size_lt16m",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_size_lt64m",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_size_lt256m",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "alloc_size_ge256m",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "upload_staging",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "upload_map",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "upload_copy",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "dispatch_total",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_submit",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_drain",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_rest",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_scan",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "sync_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "readback_pre_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "readback_post_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "deferred_drain",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "transfer_flush",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "transfer_scan",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "transfer_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "readback_flush",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "readback_fence",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "pending_cap",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "destroy_deferred",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "cleanup_poll",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "retire_oldest_wait",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "create_pool_scan",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "create_deferred_scan",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "create_cleanup",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_end",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
    VulkanCpuProfilePhase {
        name: "flush_recycle",
        nanos: AtomicU64::new(0),
        count: AtomicU64::new(0),
    },
];

fn cpu_phase_index(name: &str) -> usize {
    VULKAN_CPU_PROFILE_PHASES
        .iter()
        .position(|phase| phase.name == name)
        .unwrap_or(0)
}

macro_rules! cpu_phase {
    ($name:expr, $body:expr) => {{
        let __enabled = VULKAN_CPU_PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed);
        let __t0 = if __enabled {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let __out = $body;
        if let Some(__t0) = __t0 {
            let __idx = cpu_phase_index($name);
            VULKAN_CPU_PROFILE_PHASES[__idx].nanos.fetch_add(
                __t0.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            VULKAN_CPU_PROFILE_PHASES[__idx]
                .count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        __out
    }};
}

/// Aggregated CPU-phase report; None when profiling was never enabled.
/// Counts of `flush_active_batch` invocations per reason string. Reveals
/// which code path closes batches (and thus pays the WDDM fence-signal tax).
static FLUSH_REASONS: std::sync::Mutex<Vec<(&'static str, std::sync::atomic::AtomicU64)>> =
    std::sync::Mutex::new(Vec::new());

fn count_flush_reason(reason: &'static str) {
    if !VULKAN_CPU_PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if let Ok(mut map) = FLUSH_REASONS.lock() {
        if let Some(entry) = map.iter().find(|(name, _)| *name == reason) {
            entry.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            map.push((reason, std::sync::atomic::AtomicU64::new(1)));
        }
    }
}

/// Process-wide memory diagnostics for the submission model: deepest pending
/// queue, deferred-free backlog, and recycle-pool residency. Reported by
/// `vulkan_memory_report` under the CPU-profile env gate.
static PENDING_PEAK: AtomicUsize = AtomicUsize::new(0);
static DEFERRED_BYTES: AtomicUsize = AtomicUsize::new(0);
static DEFERRED_TOTAL: AtomicUsize = AtomicUsize::new(0);
static DEFERRED_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static DEFERRED_PEAK_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static POOL_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Minimum hot-path ops between deferred-backlog checks. Without it a backlog
/// parked just over the cap makes every op run a cleanup cascade.
static DEFERRED_DRAIN_COOLDOWN: AtomicU32 = AtomicU32::new(0);
/// Sum of `VulkanBuffer::pinned_slack` over all live buffers: idle padding
/// pinned by cross-class pool reuse. Bounded by
/// `VulkanPoolBudgets` so the unbounded reuse search cannot
/// inflate the resident set arbitrarily.
static PINNED_SLACK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Device-local VRAM budgets for the recycle pool, deferred-free list and
/// pinned-slack allowance. Defaults scale with the device's device-local heap
/// so small GPUs / iGPUs do not pin multi-GiB idle pools, while large discrete
/// GPUs keep the previous caps. Each budget keeps its env override
/// (`CANDLE_VK_POOL_MAX_PINNED_SLACK_BYTES`, `CANDLE_VK_DEFERRED_MAX_BYTES`,
/// `CANDLE_VK_POOL_MAX_BYTES`); an override wins over the scaled default.
///
/// Scaled defaults for a heap of H bytes (0 = unknown -> old fixed caps):
/// - pinned slack: `min(2 GiB, H / 8)`
/// - deferred soft cap: `min(1 GiB, H / 8)` (hard cap = 2x soft)
/// - recycle pool total: `min(512 MiB, H / 16)`
#[derive(Clone, Copy, Debug)]
struct VulkanPoolBudgets {
    pinned_slack_bytes: usize,
    deferred_soft_bytes: usize,
    gpu_pool_total_bytes: usize,
}

fn vulkan_pool_pinned_slack_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_POOL_MAX_PINNED_SLACK_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

fn vulkan_deferred_max_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_DEFERRED_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

fn vulkan_pool_max_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_POOL_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

impl VulkanPoolBudgets {
    fn from_heap_bytes(heap_bytes: u64) -> Self {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        let heap = usize::try_from(heap_bytes).unwrap_or(usize::MAX);
        let scale = |divisor: usize, cap: usize| {
            if heap == 0 {
                cap
            } else {
                (heap / divisor).min(cap)
            }
        };
        let pinned_slack_bytes =
            vulkan_pool_pinned_slack_override().unwrap_or_else(|| scale(8, 2 * GIB));
        let deferred_soft_bytes = vulkan_deferred_max_override().unwrap_or_else(|| scale(8, GIB));
        let gpu_pool_total_bytes =
            vulkan_pool_max_override().unwrap_or_else(|| scale(16, 512 * MIB));
        Self {
            pinned_slack_bytes,
            deferred_soft_bytes,
            gpu_pool_total_bytes,
        }
    }
}

fn vulkan_device_heap_bytes(properties: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let mut device_local = 0u64;
    let mut max_heap = 0u64;
    for heap in properties
        .memory_heaps
        .iter()
        .take(properties.memory_heap_count as usize)
    {
        max_heap = max_heap.max(heap.size);
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            device_local = device_local.saturating_add(heap.size);
        }
    }
    if device_local > 0 {
        device_local
    } else {
        max_heap
    }
}

/// Minimum allocation size that triggers a full pool flush before the
/// allocator is asked for memory (`CANDLE_VK_POOL_FLUSH_MIN_ALLOC_BYTES`,
/// default 128 MiB, 0 disables). A parked 900 MiB block can sit inside a
/// `gpu_allocator` block that a 400 MiB request cannot fit into, so the
/// Trellis.2 512 texture decode needed the flush to avoid near-OOM thrash. It
/// also tears down reuse state that the dense point-cloud models keep warm, so
/// the threshold is a knob rather than a constant.
fn vulkan_pool_flush_min_alloc_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_POOL_FLUSH_MIN_ALLOC_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128 * 1024 * 1024)
    })
}

/// Diagnostic: log every readback (size, request, backtrace). Cached once
/// because it sits on the per-readback path.
fn readback_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("CANDLE_VK_READBACK_TRACE").is_some())
}

/// Monotonic millisecond clock used for the recycle-pool idle timer. The
/// origin is process-global so timestamps stored by different devices compare.
fn vulkan_pool_clock_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// `(pending_peak, deferred_peak_entries, deferred_peak_bytes, pool_peak_bytes)`.
pub fn vulkan_memory_report() -> Option<(usize, usize, usize, usize)> {
    if !VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    Some((
        PENDING_PEAK.load(Ordering::Relaxed),
        DEFERRED_PEAK_ENTRIES.load(Ordering::Relaxed),
        DEFERRED_PEAK_BYTES.load(Ordering::Relaxed),
        POOL_PEAK_BYTES.load(Ordering::Relaxed),
    ))
}

/// Total bytes ever queued for deferred release (diagnostic: tells how much
/// allocator traffic the deferred path carries over a run).
pub fn vulkan_deferred_total_bytes() -> u64 {
    DEFERRED_TOTAL.load(Ordering::Relaxed) as u64
}

pub fn vulkan_flush_reason_report() -> Option<Vec<(&'static str, u64)>> {
    if !VULKAN_CPU_PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let map = FLUSH_REASONS.lock().ok()?;
    let mut rows: Vec<(&'static str, u64)> = map
        .iter()
        .map(|(name, count)| (*name, count.load(std::sync::atomic::Ordering::Relaxed)))
        .collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.1));
    Some(rows)
}

pub fn vulkan_cpu_profile_report() -> Option<Vec<(&'static str, u64, f64)>> {
    if !VULKAN_CPU_PROFILE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut rows = Vec::new();
    for phase in VULKAN_CPU_PROFILE_PHASES.iter() {
        let nanos = phase.nanos.load(std::sync::atomic::Ordering::Relaxed);
        let count = phase.count.load(std::sync::atomic::Ordering::Relaxed);
        if count > 0 {
            rows.push((phase.name, count, nanos as f64 / 1e6));
        }
    }
    rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    Some(rows)
}

/// Size class for the reusable GPU buffer pool: power of two, so buffers of
/// similar transient shapes share an entry and a larger freed buffer can serve
/// a smaller later request.
fn gpu_pool_class(size: usize) -> usize {
    size.max(1).next_power_of_two()
}

/// Largest buffer the recycle pool or the deferred-free list may hand to a
/// request of `size` bytes. Bounded by `CANDLE_VK_POOL_MAX_SLACK_CLASSES`
/// (default 1 = up to 4x the request; 0 disables the cap);
/// `CANDLE_VK_POOL_EXACT=1` pins it to the exact request size.
fn pool_max_reuse_size(size: usize) -> usize {
    if VulkanDevice::pool_exact_size_only() {
        return size;
    }
    let class = gpu_pool_class(size);
    let slack = vulkan_pool_max_slack_classes();
    if slack == 0 {
        usize::MAX
    } else {
        class.saturating_mul(1 << slack.min(20))
    }
}

/// Budget (bytes) of retained in-flight submission buffers before
/// `flush_active_batch` drains the queue. Without a byte bound, chunky
/// attention-score buffers (100+ MB each) pile up across in-flight batches and
/// exhaust VRAM before the submission-count-based cleanup ever trips, which
/// surfaces as allocator sync-retries and progressively slower layers.
/// Override via `CANDLE_VULKAN_INFLIGHT_MAX_BYTES`.
fn vulkan_inflight_byte_budget() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VULKAN_INFLIGHT_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            // 256 MiB measured best across pi3/pi3x/triposr on a WDDM system once
            // the drain is grace-gated (see `vulkan_inflight_grace_multiplier`);
            // with an always-blocking drain 512 MiB was optimal, 2 GiB+ cost 15-40%.
            .unwrap_or(256 * 1024 * 1024)
    })
}

/// How far the retained in-flight byte total may exceed
/// `vulkan_inflight_byte_budget` before `flush_active_batch` blocks on the
/// oldest fence.
///
/// On Windows WDDM the driver defers execution until a wait forces a queue
/// flush, so every inline fence wait costs ~5-10ms of pipeline stall even
/// when the GPU is otherwise idle (measured: 718 drains x 8.9ms = 6.4s of
/// 13.7s wall for pi3x while total GPU kernel time was 0.6s). Tolerating a
/// grace band lets submissions retire through the non-blocking poll; the
/// blocking wait only fires under real memory pressure. Override via
/// `CANDLE_VK_INFLIGHT_GRACE`.
fn vulkan_inflight_grace_multiplier() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_VK_INFLIGHT_GRACE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            // 2: a grace of 8 let up to 2 GiB of in-flight buffers accumulate,
            // which pushed VGGT/TripoSG ~0.7-1 GiB over the CUDA peak on 12 GiB
            // cards. Grace 2 keeps most of the drain-avoidance benefit (pi3x
            // 13.5s at grace 1 vs 12.0s here) without the memory blow-up.
            .unwrap_or(2.0)
    })
}

fn gpu_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CANDLE_VULKAN_GPU_PROFILE")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

impl VulkanGpuProfiler {
    /// Returns None when profiling is unsupported (queue family without
    /// timestamps) or any setup step fails — profiling must never break
    /// inference, so every failure degrades to "profiler disabled".
    fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        allocator: &mut gpu_allocator::vulkan::Allocator,
    ) -> Option<Self> {
        let family_properties =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let family = family_properties.get(queue_family_index as usize)?;
        if family.timestamp_valid_bits == 0 {
            return None;
        }
        let timestamp_period_ns =
            unsafe { instance.get_physical_device_properties(physical_device) }
                .limits
                .timestamp_period;
        let query_pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(GPU_PROFILE_TOTAL_QUERIES),
                None,
            )
        }
        .ok()?;
        let info = vk::BufferCreateInfo::default()
            .size(GPU_PROFILE_TOTAL_QUERIES as u64 * std::mem::size_of::<u64>() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let results_buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
        let requirements = unsafe { device.get_buffer_memory_requirements(results_buffer) };
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name: "candle-vulkan-gpu-profile-results",
                requirements,
                location: MemoryLocation::GpuToCpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .ok()?;
        unsafe {
            device.bind_buffer_memory(results_buffer, allocation.memory(), allocation.offset())
        }
        .ok()?;
        Some(Self {
            query_pool,
            results_buffer,
            allocation: Some(allocation),
            timestamp_period_ns,
            next_batch_slot: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// Read the copied timestamp pairs for a retired submission and fold the
    /// per-dispatch GPU time into the global aggregate.
    fn collect(&self, profile: &VulkanBatchProfile) {
        let Some(allocation) = self.allocation.as_ref() else {
            return;
        };
        let mapped = allocation.mapped_ptr();
        let Some(mapped) = mapped else { return };
        let count = profile.query_count as usize;
        if profile.names.len() < count / 2 {
            return;
        }
        let ticks = unsafe {
            std::slice::from_raw_parts(
                mapped.as_ptr().add(profile.first_query as usize) as *const u64,
                count,
            )
        };
        if let Ok(mut state) = GPU_PROFILE_STATE.lock() {
            let aggregate = state.get_or_insert_with(|| GpuProfileAggregate {
                wall_start: std::time::Instant::now(),
                entries: HashMap::default(),
            });
            for (index, name) in profile.names.iter().enumerate() {
                let start = ticks[2 * index];
                let end = ticks[2 * index + 1];
                let elapsed_ns = end.saturating_sub(start) as f64 * self.timestamp_period_ns as f64;
                let entry = aggregate
                    .entries
                    .entry(name.unwrap_or("<unnamed>"))
                    .or_insert((0.0, 0));
                entry.0 += elapsed_ns;
                entry.1 += 1;
            }
        }
    }
}

/// Aggregated per-kernel GPU time from the env-gated timestamp profiler.
/// Returns `(wall_seconds, rows)` sorted by total GPU time, descending, or
/// None when profiling was never enabled / no results were collected.
type VulkanGpuProfileRows = Vec<(&'static str, u64, f64)>;
pub fn vulkan_gpu_profile_report() -> Option<(f64, VulkanGpuProfileRows)> {
    if !gpu_profile_enabled() {
        return None;
    }
    let mut state = GPU_PROFILE_STATE.lock().ok()?;
    let aggregate = state.as_mut()?;
    let wall_seconds = aggregate.wall_start.elapsed().as_secs_f64();
    let mut rows: Vec<(&'static str, u64, f64)> = aggregate
        .entries
        .iter()
        .map(|(name, (total_ns, count))| (*name, *count, total_ns / 1e6))
        .collect();
    rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    Some((wall_seconds, rows))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VulkanPipelineCacheKey {
    shader_hash: u64,
    shader_len_words: usize,
    binding_signature: SmallVec<[u32; 8]>,
    push_constant_len: u32,
    specialization_u32: SmallVec<[(u32, u32); 16]>,
    require_full_subgroups: bool,
    required_subgroup_size: Option<u32>,
}

struct VulkanCachedPipeline {
    shader: vk::ShaderModule,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    /// Resolved SPIR-V module name (profiler only).
    spirv_name: Option<&'static str>,
}

struct VulkanPipelineCacheState {
    entries: HashMap<VulkanPipelineCacheKey, (Arc<VulkanCachedPipeline>, u64)>,
    /// Least-recently-used insertion counter.
    tick: u64,
    /// Evicted pipelines waiting until no recorded command buffer (active
    /// batch or pending submission) holds an `Arc` to them.
    retired: Vec<Arc<VulkanCachedPipeline>>,
}

impl VulkanPipelineCacheState {
    fn new() -> Self {
        Self {
            entries: HashMap::default(),
            tick: 0,
            retired: Vec::new(),
        }
    }

    fn get(&mut self, key: &VulkanPipelineCacheKey) -> Option<Arc<VulkanCachedPipeline>> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.entries.get_mut(key).map(|(cached, last_used)| {
            *last_used = tick;
            cached.clone()
        })
    }

    fn insert(
        &mut self,
        key: VulkanPipelineCacheKey,
        cached: Arc<VulkanCachedPipeline>,
        max_entries: usize,
    ) {
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(key, (cached, self.tick));
        if max_entries == 0 {
            return;
        }
        while self.entries.len() > max_entries {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (_, last_used))| *last_used)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some((evicted, _)) = self.entries.remove(&oldest_key) {
                self.retired.push(evicted);
            }
        }
    }
}

/// Cap on cached pipelines (`CANDLE_VK_PIPELINE_CACHE_MAX`, default 256; 0
/// disables eviction). Runtime-dimension specialization keys (m/batch/conv
/// params/row_chunk) would otherwise grow the cache without bound in
/// long-running servers.
fn max_cached_pipelines() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("CANDLE_VK_PIPELINE_CACHE_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
    })
}

/// RAII cleanup for a pipeline creation attempt: destroys whichever handles
/// were created if an intermediate step fails. Disarmed by taking the fields on
/// success.
struct VulkanPipelineCreateGuard<'a> {
    device: &'a ash::Device,
    shader: Option<vk::ShaderModule>,
    descriptor_set_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: Option<vk::PipelineLayout>,
    pipeline: Option<vk::Pipeline>,
}

impl<'a> VulkanPipelineCreateGuard<'a> {
    fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            shader: None,
            descriptor_set_layout: None,
            pipeline_layout: None,
            pipeline: None,
        }
    }
}

impl Drop for VulkanPipelineCreateGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            if let Some(pipeline) = self.pipeline.take() {
                self.device.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline_layout) = self.pipeline_layout.take() {
                self.device.destroy_pipeline_layout(pipeline_layout, None);
            }
            if let Some(descriptor_set_layout) = self.descriptor_set_layout.take() {
                self.device
                    .destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
            if let Some(shader) = self.shader.take() {
                self.device.destroy_shader_module(shader, None);
            }
        }
    }
}

struct VulkanDeferredBuffer {
    buffer: vk::Buffer,
    allocation: Allocation,
    size: usize,
    /// Staging buffers are host-visible and created without storage usage, so
    /// they can never be handed out as a compute buffer; the reuse lookup
    /// skips them and they are only ever destroyed by the retirement gate.
    is_staging: bool,
    /// High-water sequence numbers of the last compute/transfer batches that
    /// referenced this buffer (0 = no command on that queue ever used it). The
    /// entry is freed only once both queues have retired past them.
    compute_seq: u64,
    transfer_seq: u64,
    /// Monotonic insertion order assigned by `VulkanDeferredFreeList::push`,
    /// used to evict the oldest ready entries first under memory pressure.
    order: u64,
}

/// Deferred-free backlog indexed by power-of-two size class. Reuse lookups
/// only scan the classes a request can actually use instead of walking the
/// whole list under the mutex on every pool miss.
#[derive(Default)]
struct VulkanDeferredFreeList {
    buckets: HashMap<usize, Vec<VulkanDeferredBuffer>>,
    len: usize,
    next_order: u64,
}

impl VulkanDeferredFreeList {
    fn new() -> Self {
        Self::default()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, mut entry: VulkanDeferredBuffer) {
        entry.order = self.next_order;
        self.next_order = self.next_order.wrapping_add(1);
        self.insert_entry(entry);
    }

    fn insert_entry(&mut self, entry: VulkanDeferredBuffer) {
        let class = gpu_pool_class(entry.size);
        self.buckets.entry(class).or_default().push(entry);
        self.len += 1;
    }

    fn take_all(&mut self) -> Vec<VulkanDeferredBuffer> {
        let mut entries = Vec::with_capacity(self.len);
        for (_, bucket) in self.buckets.drain() {
            entries.extend(bucket);
        }
        self.len = 0;
        entries
    }

    fn extend_entries(&mut self, entries: impl IntoIterator<Item = VulkanDeferredBuffer>) {
        for entry in entries {
            // Preserve the original insertion order of entries that were
            // temporarily removed (take_all) and kept.
            self.insert_entry(entry);
        }
    }

    /// Remove and return the smallest eligible non-staging entry whose size is
    /// in `[size, max_reuse_size]`, scanning only the size classes in range.
    fn take_best(
        &mut self,
        size: usize,
        max_reuse_size: usize,
        eligible: impl Fn(&VulkanDeferredBuffer) -> bool,
    ) -> Option<VulkanDeferredBuffer> {
        let max_class = if max_reuse_size == usize::MAX {
            usize::MAX
        } else {
            gpu_pool_class(max_reuse_size)
        };
        let mut class = gpu_pool_class(size);
        loop {
            if let Some(bucket) = self.buckets.get_mut(&class) {
                let mut best: Option<usize> = None;
                for (index, entry) in bucket.iter().enumerate() {
                    if entry.is_staging || entry.size < size || entry.size > max_reuse_size {
                        continue;
                    }
                    if !eligible(entry) {
                        continue;
                    }
                    match best {
                        Some(best_index) if bucket[best_index].size <= entry.size => {}
                        _ => best = Some(index),
                    }
                }
                if let Some(index) = best {
                    let entry = bucket.swap_remove(index);
                    if bucket.is_empty() {
                        self.buckets.remove(&class);
                    }
                    self.len -= 1;
                    return Some(entry);
                }
            }
            if class >= max_class {
                return None;
            }
            class = class.checked_mul(2)?;
        }
    }
}

struct VulkanInitGuard {
    instance: Option<ash::Instance>,
    device: Option<ash::Device>,
    driver_pipeline_cache: vk::PipelineCache,
}

impl VulkanInitGuard {
    fn new(instance: ash::Instance) -> Self {
        Self {
            instance: Some(instance),
            device: None,
            driver_pipeline_cache: vk::PipelineCache::null(),
        }
    }

    fn attach_device(&mut self, device: ash::Device) {
        self.device = Some(device);
    }

    fn attach_pipeline_cache(&mut self, pipeline_cache: vk::PipelineCache) {
        self.driver_pipeline_cache = pipeline_cache;
    }

    fn disarm(mut self) {
        self.instance = None;
        self.device = None;
        self.driver_pipeline_cache = vk::PipelineCache::null();
    }
}

impl Drop for VulkanInitGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(device) = self.device.as_ref() {
                let _ = device.device_wait_idle();
                if self.driver_pipeline_cache != vk::PipelineCache::null() {
                    device.destroy_pipeline_cache(self.driver_pipeline_cache, None);
                }
                device.destroy_device(None);
            }
            if let Some(instance) = self.instance.as_ref() {
                instance.destroy_instance(None);
            }
        }
    }
}

impl std::fmt::Debug for VulkanInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanInner")
            .field("ordinal", &self.ordinal)
            .field("physical_device", &self.physical_device)
            .field("vendor_id", &self.vendor_id)
            .field("integer_dot_product", &self.integer_dot_product)
            .field("cooperative_matrix", &self.cooperative_matrix)
            .field("coopmat_int8", &self.coopmat_int8)
            .field("coopmat_int8_k", &self.coopmat_int8_k)
            .field("coopmat_f16", &self.coopmat_f16)
            .field("shader_float16", &self.shader_float16)
            .field("native_f16_matmul", &self.native_f16_matmul)
            .field("amd_gpu_shader_half_float", &self.amd_gpu_shader_half_float)
            .field("subgroup_arithmetic", &self.subgroup_arithmetic)
            .field("subgroup_size", &self.subgroup_size)
            .field("subgroup_size_control", &self.subgroup_size_control)
            .field("compute_full_subgroups", &self.compute_full_subgroups)
            .field("subgroup_min_size", &self.subgroup_min_size)
            .field("subgroup_max_size", &self.subgroup_max_size)
            .field("max_workgroup_size_log2", &self.max_workgroup_size_log2)
            .field("max_workgroup_count_x", &self.max_workgroup_count_x)
            .field("max_workgroup_count_y", &self.max_workgroup_count_y)
            .field("max_push_constants_size", &self.max_push_constants_size)
            .field("robust_buffer_access", &self.robust_buffer_access)
            .field("vulkan_memory_model", &self.vulkan_memory_model)
            .field("queue_family_index", &self.queue_family_index)
            .field(
                "transfer_queue_family_index",
                &self.transfer_queue_family_index,
            )
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StagingKind {
    None,
    Upload,
    Readback,
}

#[derive(Debug)]
struct VulkanBuffer {
    device: VulkanDevice,
    buffer: vk::Buffer,
    allocation: Mutex<Option<Allocation>>,
    size: usize,
    is_staging: bool,
    staging_kind: StagingKind,
    /// Monotonic allocation sequence. A compute batch uses it to count only
    /// buffers that became resident while the batch was open: model weights
    /// allocated at load time must not make the batch look full (see
    /// `VulkanActiveBatch::start_alloc_seq`).
    alloc_seq: u64,
    /// Highest compute-batch sequence that referenced this buffer (0 = never).
    /// Compute and transfer sequence spaces are independent, so each queue gets
    /// its own counter: a deferred free must wait for BOTH to retire, whereas a
    /// single paired (queue, max-seq) value could never be retired when the
    /// other queue's sequence was larger (measured: 3.2 GiB of permanently
    /// stuck deferred entries and a blocking drain on every deferred-cap check).
    last_compute_seq: AtomicU64,
    /// Highest transfer-batch sequence that referenced this buffer (0 = never).
    last_transfer_seq: AtomicU64,
    /// Idle padding in bytes when the recycle pool handed this buffer to a
    /// smaller request (cross-class reuse). Charged to `PINNED_SLACK_BYTES`
    /// for as long as the buffer is live and refunded on drop, so the total
    /// residency inflation from recycling is bounded even though the reuse
    /// search itself stays unbounded.
    pinned_slack: AtomicUsize,
}

impl VulkanBuffer {
    /// Retirement still required before this buffer's memory may be freed,
    /// as (compute_seq, transfer_seq) high-water marks.
    fn last_use(&self) -> (u64, u64) {
        (
            self.last_compute_seq.load(Ordering::Relaxed),
            self.last_transfer_seq.load(Ordering::Relaxed),
        )
    }

    /// Record that a command in `queue`'s batch `seq` references this buffer.
    fn mark_used(&self, queue: SubmissionQueueKind, seq: u64) {
        match queue {
            SubmissionQueueKind::Compute => {
                self.last_compute_seq.fetch_max(seq, Ordering::Relaxed);
            }
            SubmissionQueueKind::Transfer => {
                self.last_transfer_seq.fetch_max(seq, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct VulkanStorage {
    buffer: Arc<VulkanBuffer>,
    device: VulkanDevice,
    count: usize,
    dtype: DType,
}

// Fields are genuinely Send+Sync (Arc<VulkanBuffer> + VulkanDevice). See the
// note on `unsafe impl Send/Sync for VulkanDevice` for the recursion reason.
unsafe impl Send for VulkanStorage {}
unsafe impl Sync for VulkanStorage {}

impl Drop for VulkanStorage {
    fn drop(&mut self) {
        let _ops = self.device.lock_ops();
        // When this storage owns the last Arc, hand the existing Arc back to
        // the device pool/deferred path instead of letting
        // `VulkanBuffer::drop` allocate a replacement Arc just to park the
        // buffer. Non-last owners simply decrement the refcount below.
        if Arc::strong_count(&self.buffer) == 1 {
            self.device.recycle_unique_buffer(&self.buffer);
        }
    }
}

fn unsupported(op: &'static str) -> Error {
    Error::Msg(format!("vulkan backend op {op} not implemented")).bt()
}

pub fn shader_source(name: &str) -> Option<&'static str> {
    candle_vulkan_kernels::get(name).map(|module| module.source())
}

fn vulkan_spirv_exists(name: &str) -> bool {
    candle_vulkan_kernels::spirv(name).is_some()
}

/// Intern a shader name assembled from static parts. The set of distinct
/// names is bounded by the dtype/op/variant combinations, so each is formatted
/// once instead of allocating on every dispatch.
fn cached_shader_name(
    prefix: &'static str,
    stem: &'static str,
    suffix: &'static str,
) -> &'static str {
    static CACHE: std::sync::OnceLock<
        Mutex<HashMap<(&'static str, &'static str, &'static str), &'static str>>,
    > = std::sync::OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&name) = cache.get(&(prefix, stem, suffix)) {
        return name;
    }
    let name: &'static str = Box::leak(format!("{prefix}{stem}{suffix}").into_boxed_str());
    cache.insert((prefix, stem, suffix), name);
    name
}

/// Maps a matmul shader base name to its generated `_bias` epilogue variant,
/// built once from the registry so the hot matmul path does not format a
/// `{name}_bias` string per dispatch.
fn vulkan_bias_shader_names() -> &'static HashMap<&'static str, &'static str> {
    static NAMES: std::sync::OnceLock<HashMap<&'static str, &'static str>> =
        std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        candle_vulkan_kernels::spirv_modules()
            .iter()
            .filter_map(|module| {
                let name = module.name();
                name.strip_suffix("_bias").map(|base| (base, name))
            })
            .collect()
    })
}

fn vulkan_quantized_stem(dtype: GgmlDType) -> Result<&'static str> {
    match dtype {
        GgmlDType::Q4_0 => Ok("q4_0"),
        GgmlDType::Q4_1 => Ok("q4_1"),
        GgmlDType::Q5_0 => Ok("q5_0"),
        GgmlDType::Q5_1 => Ok("q5_1"),
        GgmlDType::Q8_0 => Ok("q8_0"),
        GgmlDType::Q8_1 => Ok("q8_1"),
        GgmlDType::Q2K => Ok("q2_k"),
        GgmlDType::Q3K => Ok("q3_k"),
        GgmlDType::Q4K => Ok("q4_k"),
        GgmlDType::Q5K => Ok("q5_k"),
        GgmlDType::Q6K => Ok("q6_k"),
        other => crate::bail!("vulkan backend quantized dtype {other:?} is not supported"),
    }
}

fn vulkan_quantized_vec_rows(dtype: GgmlDType) -> Result<u32> {
    match dtype {
        GgmlDType::Q8_0 => Ok(1),
        GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::Q8_1
        | GgmlDType::Q2K
        | GgmlDType::Q3K
        | GgmlDType::Q4K
        | GgmlDType::Q5K
        | GgmlDType::Q6K => Ok(2),
        other => crate::bail!("vulkan backend quantized dtype {other:?} is not supported"),
    }
}

fn vulkan_supports_q8_1_rhs(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

fn vulkan_is_k_quant(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
    )
}

const VULKAN_VENDOR_ID_NVIDIA: u32 = 0x10DE;
const VULKAN_VENDOR_ID_AMD: u32 = 0x1002;
const VULKAN_VENDOR_ID_INTEL: u32 = 0x8086;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VulkanDmmvWorkgroup {
    Subgroup,
    Large,
}

fn vulkan_should_use_mmvq(device: &VulkanDevice, qdtype: GgmlDType, n: usize, k: usize) -> bool {
    if matches!(qdtype, GgmlDType::Q3K | GgmlDType::Q6K) {
        return false;
    }
    if n > 1 {
        return true;
    }
    match device.inner.vendor_id {
        VULKAN_VENDOR_ID_NVIDIA => {
            if matches!(qdtype, GgmlDType::Q2K) {
                return true;
            }
            if k <= 4096 {
                return false;
            }
            !matches!(qdtype, GgmlDType::Q8_0)
        }
        VULKAN_VENDOR_ID_AMD => {
            if k < 2048 {
                return false;
            }
            !matches!(qdtype, GgmlDType::Q8_0)
        }
        VULKAN_VENDOR_ID_INTEL => {
            if k < 2048 {
                return false;
            }
            !matches!(qdtype, GgmlDType::Q4_0 | GgmlDType::Q5_1)
        }
        _ => true,
    }
}

fn vulkan_use_subgroups(device: &VulkanDevice) -> bool {
    device.inner.subgroup_arithmetic
}

fn vulkan_has_subgroup_min_16(device: &VulkanDevice) -> bool {
    device.inner.subgroup_size_control
        && device.inner.subgroup_min_size <= 16
        && device.inner.subgroup_max_size >= 16
}

fn vulkan_dmmv_subgroup_size(device: &VulkanDevice) -> u32 {
    if device.inner.vendor_id == VULKAN_VENDOR_ID_INTEL && vulkan_has_subgroup_min_16(device) {
        16
    } else {
        device.inner.subgroup_size.max(1)
    }
}

fn vulkan_dmmv_subgroup_size16(device: &VulkanDevice) -> u32 {
    vulkan_dmmv_subgroup_size(device).max(16)
}

fn vulkan_dmmv_use_subgroups(device: &VulkanDevice, qdtype: GgmlDType) -> bool {
    let use_subgroups = vulkan_use_subgroups(device);
    if vulkan_is_k_quant(qdtype) {
        use_subgroups && vulkan_has_subgroup_min_16(device)
    } else {
        use_subgroups
    }
}

fn vulkan_supports_quantized_matvec_weight(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

fn vulkan_dmmv_workgroup(
    device: &VulkanDevice,
    qdtype: GgmlDType,
    m: usize,
    k: usize,
    q8_1_rhs: bool,
) -> VulkanDmmvWorkgroup {
    if qdtype == GgmlDType::F32 {
        return VulkanDmmvWorkgroup::Subgroup;
    }
    let mut workgroup = VulkanDmmvWorkgroup::Subgroup;
    // The USE_SUBGROUP_ADD_NO_SHMEM path (Large workgroup) only reduces within a
    // single subgroup via subgroupAdd, so it is only correct when the workgroup
    // contains exactly one subgroup (block_size == subgroup_size).  When the
    // device's minimum subgroup size is > 16 the Large variant would launch
    // block_size = subgroup_size * 4 > 1 subgroup, losing cross-subgroup partial
    // sums.  Fall back to Subgroup in that case.
    let large_ok = device.inner.subgroup_min_size <= 16;
    if large_ok
        && matches!(
            device.inner.vendor_id,
            VULKAN_VENDOR_ID_NVIDIA | VULKAN_VENDOR_ID_INTEL
        )
    {
        if qdtype == GgmlDType::Q6K {
            if m < 4096 && k >= 1024 {
                workgroup = VulkanDmmvWorkgroup::Large;
            }
        } else if m <= 8192 && k >= 1024 {
            workgroup = VulkanDmmvWorkgroup::Large;
        }
    }
    if q8_1_rhs && device.inner.vendor_id == VULKAN_VENDOR_ID_INTEL {
        workgroup = VulkanDmmvWorkgroup::Subgroup;
    }
    workgroup
}

fn vulkan_dmmv_shader_name(
    device: &VulkanDevice,
    qdtype: GgmlDType,
    base_name: &'static str,
    workgroup: VulkanDmmvWorkgroup,
) -> &'static str {
    if !vulkan_dmmv_use_subgroups(device, qdtype) {
        return base_name;
    }
    match workgroup {
        VulkanDmmvWorkgroup::Subgroup => cached_shader_name(base_name, "", "_subgroup"),
        VulkanDmmvWorkgroup::Large => cached_shader_name(base_name, "", "_subgroup_no_shmem"),
    }
}

fn vulkan_dmmv_block_size(
    device: &VulkanDevice,
    qdtype: GgmlDType,
    workgroup: VulkanDmmvWorkgroup,
) -> u32 {
    let subgroup = if vulkan_is_k_quant(qdtype) {
        vulkan_dmmv_subgroup_size16(device)
    } else {
        vulkan_dmmv_subgroup_size(device)
    };
    match workgroup {
        VulkanDmmvWorkgroup::Subgroup => subgroup,
        VulkanDmmvWorkgroup::Large => subgroup.saturating_mul(4),
    }
}

fn vulkan_dmmv_rows_per_group(
    device: &VulkanDevice,
    qdtype: GgmlDType,
    q8_1_rhs: bool,
) -> Result<u32> {
    let rm_stdq_int = if device.inner.vendor_id == VULKAN_VENDOR_ID_INTEL {
        2
    } else {
        1
    };
    let rm_kq_int = 1;
    let rows = if q8_1_rhs {
        match qdtype {
            GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0 => rm_stdq_int,
            GgmlDType::Q2K => 2 * rm_kq_int,
            GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => rm_kq_int,
            other => {
                crate::bail!("vulkan backend q8_1 rhs rows/group unsupported for {other:?}")
            }
        }
    } else {
        vulkan_quantized_vec_rows(qdtype)?
    };
    Ok(rows)
}

fn vulkan_q8_1_rhs_matmul_shader_name(
    qdtype: GgmlDType,
) -> Result<Option<(&'static str, &'static [u32])>> {
    if !vulkan_supports_q8_1_rhs(qdtype) {
        return Ok(None);
    }
    let name = cached_shader_name("matmul_", vulkan_quantized_stem(qdtype)?, "_q8_1");
    Ok(candle_vulkan_kernels::spirv(name).map(|words| (name, words)))
}

fn vulkan_q8_1_rhs_matvec_shader_name(
    device: &VulkanDevice,
    qdtype: GgmlDType,
    n: usize,
    k: usize,
    indexed: bool,
    // q8_1 weights (repacked to q8_0 on device) must quantize the activation
    // (A-side) to q8_1 to reproduce the CPU QMatMul contract. The mmvq
    // heuristic can otherwise steer small single-row matvecs onto the raw-f32
    // activation path, which silently drops the companion A-side quantization.
    force_q8_1_rhs: bool,
) -> Result<Option<(&'static str, &'static [u32], VulkanDmmvWorkgroup)>> {
    if !vulkan_supports_q8_1_rhs(qdtype)
        || (!force_q8_1_rhs && !vulkan_should_use_mmvq(device, qdtype, n, k))
    {
        return Ok(None);
    }
    // Q5_0/Q5_1 dp4a (q8_1 upper-right) matvec kernels are numerically
    // incorrect on current ggml-lineage SPIR-V variants (validated against
    // CPU QMatMul and the raw-f32 matvec path), including single-column and
    // k > 4096 cases (NVIDIA's mmvq heuristic selects the q8_1 kernel for
    // n == 1 when k > 4096). Forcing the raw-f32 activation path is correct.
    if matches!(qdtype, GgmlDType::Q5_0 | GgmlDType::Q5_1) {
        return Ok(None);
    }
    let workgroup = vulkan_dmmv_workgroup(device, qdtype, n, k, true);
    let stem = vulkan_quantized_stem(qdtype)?;
    let base_name = if indexed {
        cached_shader_name("mul_mat_vec_id_", stem, "_q8_1_f32")
    } else {
        cached_shader_name("mul_mat_vec_", stem, "_q8_1_f32")
    };
    let name = vulkan_dmmv_shader_name(device, qdtype, base_name, workgroup);
    Ok(candle_vulkan_kernels::spirv(name).map(|words| (name, words, workgroup)))
}

fn vulkan_q8_1_x4_bytes(elem_count: usize) -> Result<usize> {
    elem_count
        .div_ceil(128)
        .checked_mul(GgmlDType::Q8_1.type_size() * 4)
        .ok_or_else(|| Error::msg("vulkan q8_1 temp size overflow"))
}

fn quantize_f32_storage_to_q8_1_x4(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<Arc<VulkanBuffer>> {
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q8_1").bt());
    }
    if !elem_count.is_multiple_of(4) {
        crate::bail!("vulkan quantize_q8_1 expects element count divisible by 4, got {elem_count}")
    }
    let num_blocks: u32 = elem_count.div_ceil(128).try_into()?;
    let out_size = vulkan_q8_1_x4_bytes(elem_count)?;
    let out = device.create_buffer(out_size, "candle-vulkan-quantize-q8_1-x4")?;
    let spirv = candle_vulkan_kernels::spirv("quantize_q8_1_x4")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q8_1_x4 not generated".into()).bt())?;
    let params = VulkanQuantizeQ8_1Params {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 127f32.to_bits(),
    };
    let workgroups_x = num_blocks.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

/// Round a f32 activation to the CPU k-quant A-side grid (Q8K: per-256-element
/// block, signed extreme, f32 scale) and return the dequantized f32 values.
/// Used with the raw-f32 kernels when the fused q8_1 dp4a path is not taken.
fn quantize_f32_storage_to_q8_k(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<Arc<VulkanBuffer>> {
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q8_k").bt());
    }
    if !elem_count.is_multiple_of(256) {
        crate::bail!(
            "vulkan quantize_q8_k expects element count divisible by 256, got {elem_count}"
        )
    }
    let num_blocks: u32 = (elem_count / 256).try_into()?;
    let out = device.create_buffer(elem_count * 4, "candle-vulkan-quantize-q8_k")?;
    let spirv = candle_vulkan_kernels::spirv("quantize_q8_k")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q8_k not generated".into()).bt())?;
    let params = VulkanQuantizeQ8_1Params {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 127f32.to_bits(),
    };
    let workgroups_x = num_blocks.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 64)]),
    )?;
    Ok(out)
}

/// Pack a f32 or f16 activation onto the CPU k-quant A-side grid (Q8K) into
/// the packed `block_q8_k` layout (f32 `d` + int8 `qs`) consumed by the fused
/// integer-dot-product kernels (`matmul_{stem}_q8k`,
/// `mul_mat_vec_{stem}_q8k_f32`), which need the raw int8 values instead of
/// the dequantized f32 stream emitted by `quantize_f32_storage_to_q8_k`. The
/// f16 variant converts f16 -> f32 in-shader (exact) before the identical Q8K
/// rounding, so the grid is bit-compatible with the CPU (f16 -> f32 -> Q8K).
fn quantize_f32_storage_to_q8_k_packed(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<Arc<VulkanBuffer>> {
    let spirv_name = match src.dtype {
        DType::F32 => "quantize_q8_k_packed",
        DType::F16 => "quantize_q8_k_packed_f16",
        other => {
            return Err(Error::UnsupportedDTypeForOp(other, "vulkan quantize_q8_k_packed").bt())
        }
    };
    if !elem_count.is_multiple_of(256) {
        crate::bail!(
            "vulkan quantize_q8_k_packed expects element count divisible by 256, got {elem_count}"
        )
    }
    let num_blocks: u32 = (elem_count / 256).try_into()?;
    // std430 stride of `struct block_q8_k { float d; ivec4 qs[16]; }`
    // (Q8_K_BYTES = 272 in q8k_layout.glsl, 12 B tail padding included).
    let out_size = num_blocks as usize * 272;
    let out = device.create_buffer(out_size, "candle-vulkan-quantize-q8_k-packed")?;
    let spirv = candle_vulkan_kernels::spirv(spirv_name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
    let params = VulkanQuantizeQ8_1Params {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 127f32.to_bits(),
    };
    let workgroups_x = num_blocks.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 64)]),
    )?;
    Ok(out)
}

fn repack_q8_1_storage_to_q8_0(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    if src.dtype != DType::U8 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan repack_q8_1_to_q8_0").bt());
    }
    if !elem_count.is_multiple_of(GgmlDType::Q8_1.block_size()) {
        crate::bail!(
            "vulkan repack_q8_1_to_q8_0 expects element count divisible by {}, got {elem_count}",
            GgmlDType::Q8_1.block_size()
        )
    }
    let num_blocks = elem_count / GgmlDType::Q8_1.block_size();
    let out_count = num_blocks * GgmlDType::Q8_0.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("repack_q8_1_to_q8_0")
        .ok_or_else(|| Error::Msg("vulkan shader repack_q8_1_to_q8_0 not generated".into()).bt())?;
    let params = VulkanRepackQ8_1ToQ8_0Params {
        num_blocks: num_blocks.try_into()?,
    };
    let workgroups_x =
        u32::try_from(num_blocks.div_ceil(128))?.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        workgroups_x,
    )?;
    Ok(out)
}

/// GPU-native block quantize for Q8_0/Q4_0: packs CPU-layout blocks
/// (34/18 bytes) directly on device, avoiding the CPU F32 round-trip.
pub(crate) fn quantize_f32_storage_to_q8_0(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    let _ops = device.lock_ops();
    if !device.same_device(src.device()) {
        return Err(Error::DeviceMismatchBinaryOp {
            lhs: device.location(),
            rhs: src.device().location(),
            op: "vulkan quantize_q8_0",
        }
        .bt());
    }
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q8_0").bt());
    }
    let num_blocks: u32 = (elem_count / 32).try_into()?;
    let out_count = (num_blocks as usize) * GgmlDType::Q8_0.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("quantize_q8_0")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q8_0 not generated".into()).bt())?;
    let params = VulkanQuantizeScaleParams {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 127f32.to_bits(),
    };
    let block_groups = num_blocks.div_ceil(4);
    let workgroups_x = block_groups.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

pub(crate) fn quantize_f32_storage_to_q4_0(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    let _ops = device.lock_ops();
    if !device.same_device(src.device()) {
        return Err(Error::DeviceMismatchBinaryOp {
            lhs: device.location(),
            rhs: src.device().location(),
            op: "vulkan quantize_q4_0",
        }
        .bt());
    }
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q4_0").bt());
    }
    let num_blocks: u32 = (elem_count / 32).try_into()?;
    let out_count = (num_blocks as usize) * GgmlDType::Q4_0.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("quantize_q4_0")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q4_0 not generated".into()).bt())?;
    let params = VulkanQuantizeScaleParams {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: (-8f32).to_bits(),
    };
    let block_groups = num_blocks.div_ceil(4);
    let workgroups_x = block_groups.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

pub(crate) fn quantize_f32_storage_to_q4_1(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    let _ops = device.lock_ops();
    if !device.same_device(src.device()) {
        return Err(Error::DeviceMismatchBinaryOp {
            lhs: device.location(),
            rhs: src.device().location(),
            op: "vulkan quantize_q4_1",
        }
        .bt());
    }
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q4_1").bt());
    }
    let num_blocks: u32 = (elem_count / 32).try_into()?;
    let out_count = (num_blocks as usize) * GgmlDType::Q4_1.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("quantize_q4_1")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q4_1 not generated".into()).bt())?;
    let params = VulkanQuantizeScaleParams {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 15f32.to_bits(),
    };
    let block_groups = num_blocks.div_ceil(4);
    let workgroups_x = block_groups.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

pub(crate) fn quantize_f32_storage_to_q5_0(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    let _ops = device.lock_ops();
    if !device.same_device(src.device()) {
        return Err(Error::DeviceMismatchBinaryOp {
            lhs: device.location(),
            rhs: src.device().location(),
            op: "vulkan quantize_q5_0",
        }
        .bt());
    }
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q5_0").bt());
    }
    let num_blocks: u32 = (elem_count / 32).try_into()?;
    let out_count = (num_blocks as usize) * GgmlDType::Q5_0.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("quantize_q5_0")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q5_0 not generated".into()).bt())?;
    let params = VulkanQuantizeScaleParams {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: (-16f32).to_bits(),
    };
    let block_groups = num_blocks.div_ceil(4);
    let workgroups_x = block_groups.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

pub(crate) fn quantize_f32_storage_to_q5_1(
    device: &VulkanDevice,
    src: &VulkanStorage,
    elem_count: usize,
) -> Result<VulkanStorage> {
    let _ops = device.lock_ops();
    if !device.same_device(src.device()) {
        return Err(Error::DeviceMismatchBinaryOp {
            lhs: device.location(),
            rhs: src.device().location(),
            op: "vulkan quantize_q5_1",
        }
        .bt());
    }
    if src.dtype != DType::F32 {
        return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan quantize_q5_1").bt());
    }
    let num_blocks: u32 = (elem_count / 32).try_into()?;
    let out_count = (num_blocks as usize) * GgmlDType::Q5_1.type_size();
    let out = unsafe { device.alloc_uninit(&Shape::from(out_count), DType::U8)? };
    let spirv = candle_vulkan_kernels::spirv("quantize_q5_1")
        .ok_or_else(|| Error::Msg("vulkan shader quantize_q5_1 not generated".into()).bt())?;
    let params = VulkanQuantizeScaleParams {
        ne: elem_count.try_into()?,
        num_blocks,
        scale_bits: 31f32.to_bits(),
    };
    let block_groups = num_blocks.div_ceil(4);
    let workgroups_x = block_groups.min(device.inner.max_workgroup_count_x.max(1));
    device.run_compute_specialized(
        spirv,
        &[
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&out.buffer),
        ],
        Some(any_as_bytes(&params)),
        (workgroups_x, 1, 1),
        Some(&[(0, 32)]),
    )?;
    Ok(out)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TriplaneSampleParams {
    n_points: u32,
    channels: u32,
    height: u32,
    width: u32,
    xy_offset: u32,
    xz_offset: u32,
    yz_offset: u32,
    pos_offset: u32,
    scale: f32,
    mul_x: f32,
    add_x: f32,
    mul_y: f32,
    add_y: f32,
}

/// Fused triplane bilinear sample mirroring lux3d-core's
/// `sample_triplane_concat_prepared` tensor path bit-for-bit.
///
/// `xy`/`xz`/`yz` are contiguous `(height * width, channels)` F32 planes,
/// `positions` is a contiguous `(n_points, 3)` F32 tensor. Output is
/// `(n_points, 3 * channels)` row-major `[xy | xz | yz]` on the positions
/// Vulkan device. The shader reproduces the exact per-op rounding of the
/// separate affine/floor/clamp/gather/blend dispatches.
pub fn triplane_sample(
    xy: &crate::Tensor,
    xz: &crate::Tensor,
    yz: &crate::Tensor,
    positions: &crate::Tensor,
    channels: usize,
    height: usize,
    width: usize,
    scale: f64,
) -> Result<crate::Tensor> {
    let dev = positions.device().as_vulkan_device()?;
    let _ops = dev.lock_ops();
    if !xy.device().same_device(positions.device())
        || !xz.device().same_device(positions.device())
        || !yz.device().same_device(positions.device())
    {
        crate::bail!("triplane_sample: all tensors must be on the same Vulkan device");
    }
    for (name, tensor) in [("xy", xy), ("xz", xz), ("yz", yz), ("positions", positions)] {
        if tensor.dtype() != DType::F32 {
            crate::bail!(
                "triplane_sample: {name} must be F32, got {:?}",
                tensor.dtype()
            );
        }
        if !tensor.layout().is_contiguous() {
            crate::bail!("triplane_sample: {name} must be contiguous");
        }
    }
    let plane_elems = height
        .checked_mul(width)
        .ok_or_else(|| Error::Msg("triplane_sample: height * width overflow".into()).bt())?;
    for (name, tensor) in [("xy", xy), ("xz", xz), ("yz", yz)] {
        let dims = tensor.dims2()?;
        if dims != (plane_elems, channels) {
            crate::bail!(
                "triplane_sample: {name} must have shape ({plane_elems}, {channels}), got {dims:?}"
            );
        }
    }
    let (n, three) = positions.dims2()?;
    if three != 3 {
        crate::bail!("triplane_sample: positions must have shape (n, 3), got ({n}, {three})");
    }
    let out_cols = channels
        .checked_mul(3)
        .ok_or_else(|| Error::Msg("triplane_sample: channels * 3 overflow".into()).bt())?;
    if n == 0 || channels == 0 {
        return Ok(crate::Tensor::zeros(
            (n, out_cols),
            DType::F32,
            positions.device(),
        )?);
    }
    // The shader computes `p.width - 1u` / `p.height - 1u`; zero would
    // underflow to 0xffffffff and produce out-of-bounds storage indices.
    if height == 0 || width == 0 {
        crate::bail!("triplane_sample: height and width must be non-zero, got {height}x{width}");
    }
    let plane_extent: u32 = plane_elems
        .checked_mul(channels)
        .and_then(|extent| u32::try_from(extent).ok())
        .ok_or_else(|| {
            Error::Msg("triplane_sample: plane element count exceeds u32".into()).bt()
        })?;
    let total = n
        .checked_mul(out_cols)
        .ok_or_else(|| Error::Msg("triplane_sample: n * 3 * channels overflow".into()).bt())?;
    let total_u32: u32 = total
        .try_into()
        .map_err(|_| Error::Msg("triplane_sample: element count exceeds u32".into()).bt())?;
    let pos_extent: u32 = n
        .checked_mul(3)
        .and_then(|extent| u32::try_from(extent).ok())
        .ok_or_else(|| {
            Error::Msg("triplane_sample: positions element count exceeds u32".into()).bt()
        })?;

    let xy_offset: u32 = xy.layout().start_offset().try_into()?;
    let xz_offset: u32 = xz.layout().start_offset().try_into()?;
    let yz_offset: u32 = yz.layout().start_offset().try_into()?;
    let pos_offset: u32 = positions.layout().start_offset().try_into()?;
    for (name, offset) in [("xy", xy_offset), ("xz", xz_offset), ("yz", yz_offset)] {
        if offset as u64 + plane_extent as u64 > u32::MAX as u64 {
            crate::bail!(
                "triplane_sample: {name} offset {offset} + extent {plane_extent} exceeds u32"
            );
        }
    }
    if pos_offset as u64 + pos_extent as u64 > u32::MAX as u64 {
        crate::bail!(
            "triplane_sample: positions offset {pos_offset} + extent {pos_extent} exceeds u32"
        );
    }

    let xy_storage = xy.storage();
    let xz_storage = xz.storage();
    let yz_storage = yz.storage();
    let pos_storage = positions.storage();
    let buffer_of = |name: &str, storage: &crate::Storage| -> Result<Arc<VulkanBuffer>> {
        match storage {
            crate::Storage::Vulkan(st) => Ok(st.buffer.clone()),
            _ => crate::bail!("triplane_sample: {name} must have Vulkan storage"),
        }
    };
    let xy_buf = buffer_of("xy", &xy_storage)?;
    let xz_buf = buffer_of("xz", &xz_storage)?;
    let yz_buf = buffer_of("yz", &yz_storage)?;
    let pos_buf = buffer_of("positions", &pos_storage)?;

    let out = unsafe { dev.alloc_uninit(&Shape::from((n, out_cols)), DType::F32)? };

    let params = TriplaneSampleParams {
        n_points: n.try_into()?,
        channels: channels.try_into()?,
        height: height.try_into()?,
        width: width.try_into()?,
        xy_offset,
        xz_offset,
        yz_offset,
        pos_offset,
        scale: scale as f32,
        mul_x: (width as f64 / 2.0) as f32,
        add_x: ((width as f64 - 1.0) / 2.0) as f32,
        mul_y: (height as f64 / 2.0) as f32,
        add_y: ((height as f64 - 1.0) / 2.0) as f32,
    };

    let spirv = candle_vulkan_kernels::spirv("triplane_sample_f32")
        .ok_or_else(|| Error::Msg("vulkan shader triplane_sample_f32 not generated".into()).bt())?;
    let bindings = [
        VulkanBinding::Storage(&xy_buf),
        VulkanBinding::Storage(&xz_buf),
        VulkanBinding::Storage(&yz_buf),
        VulkanBinding::Storage(&pos_buf),
        VulkanBinding::Storage(&out.buffer),
    ];
    let groups = total_u32.div_ceil(256);
    let gx = groups.min(65535);
    let gy = groups.div_ceil(gx);
    dev.run_compute_specialized_with_options(
        spirv,
        &bindings,
        Some(any_as_bytes(&params)),
        (gx, gy, 1),
        None,
        false,
        None,
    )?;
    drop(bindings);
    drop(xy_storage);
    drop(xz_storage);
    drop(yz_storage);
    drop(pos_storage);

    let storage = crate::Storage::Vulkan(out);
    Ok(crate::tensor::from_storage(
        storage,
        Shape::from((n, out_cols)),
        crate::op::BackpropOp::none(),
        false,
    ))
}

fn byte_len(dtype: DType, count: usize, op: &'static str) -> Result<usize> {
    let size = dtype.size_in_bytes();
    if size == 0 {
        Err(Error::UnsupportedDTypeForOp(dtype, op).bt())
    } else {
        Ok(size * count)
    }
}

fn typed_as_bytes<T>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

fn any_as_bytes<T>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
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
            // Borrowed reinterpret: the staging memcpy in write_buffer reads
            // the bytes directly, so an owned copy here (an extra allocation
            // plus full-size memcpy per upload) is unnecessary.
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
            Err(Error::UnsupportedDTypeForOp(DType::F6E2M3, "vulkan upload").bt())
        }
        CpuStorage::F6E3M2(_) => {
            Err(Error::UnsupportedDTypeForOp(DType::F6E3M2, "vulkan upload").bt())
        }
        CpuStorage::F4(_) => Err(Error::UnsupportedDTypeForOp(DType::F4, "vulkan upload").bt()),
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
            Err(Error::UnsupportedDTypeForOp(dtype, "vulkan download").bt())
        }
        DType::F8E8M0 => Ok(CpuStorage::F8E8M0(bytes_to_vec(bytes, count)?)),
    }
}

fn scalar_raw_words(
    scalar: crate::scalar::Scalar,
    dtype: DType,
    op: &'static str,
) -> Result<[u32; 2]> {
    if scalar.dtype() != dtype {
        crate::bail!(
            "scalar dtype {:?} does not match storage dtype {:?}",
            scalar.dtype(),
            dtype
        )
    }
    // Pack the scalar's raw bytes directly into two u32 words without a heap
    // Vec allocation per scalar (const_set / upload hot path).
    let mut words = [0u32; 2];
    macro_rules! pack {
        ($v:expr) => {{
            let bytes = any_as_bytes(&$v);
            if bytes.is_empty() || bytes.len() > 8 {
                return Err(Error::UnsupportedDTypeForOp(dtype, op).bt());
            }
            for (idx, byte) in bytes.iter().enumerate() {
                words[idx / 4] |= (*byte as u32) << (8 * (idx % 4));
            }
        }};
    }
    match scalar {
        crate::scalar::Scalar::U8(v) => pack!(v),
        crate::scalar::Scalar::U32(v) => pack!(v),
        crate::scalar::Scalar::I16(v) => pack!(v),
        crate::scalar::Scalar::I32(v) => pack!(v),
        crate::scalar::Scalar::I64(v) => pack!(v),
        crate::scalar::Scalar::BF16(v) => pack!(v),
        crate::scalar::Scalar::F16(v) => pack!(v),
        crate::scalar::Scalar::F32(v) => pack!(v),
        crate::scalar::Scalar::F64(v) => pack!(v),
        crate::scalar::Scalar::F8E4M3(v) => pack!(v),
    }
    Ok(words)
}

fn hash_spirv_words(words: &[u32]) -> u64 {
    // Pipeline cache keys only need process-local identity. Embedded SPIR-V from
    // candle-vulkan-kernels is `'static`, so (ptr, len) is unique and stable for
    // the process. Full FNV over multi-KB modules on every dispatch was a large
    // host-side cost on the single-matmul (sync) microbench path.
    let ptr = words.as_ptr() as u64;
    let len = words.len() as u64;
    // Mix ptr/len; avoid depending on content scan. Collision across different
    // static modules is impossible (distinct addresses); same module reused OK.
    ptr.rotate_left(17) ^ len.wrapping_mul(0x9E3779B97F4A7C15)
}

impl VulkanDevice {
    const SUBMISSION_DESCRIPTOR_CAPACITY: u32 = 64;
    const MAX_REUSABLE_SUBMISSIONS_PER_QUEUE: usize = 64;
    const MAX_BATCH_DISPATCHES: u32 = 64;
    const MAX_BATCH_COPIES: u32 = 128;

    fn max_batch_dispatches() -> u32 {
        static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_VK_MAX_BATCH_DISPATCHES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(Self::MAX_BATCH_DISPATCHES)
        })
    }

    fn max_batch_copies() -> u32 {
        static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_VK_MAX_BATCH_COPIES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(Self::MAX_BATCH_COPIES)
        })
    }

    /// Small host transfers stay on the compute queue even when the caller
    /// asks for the dedicated transfer queue. Moving a few KB between queues
    /// costs two WDDM submissions plus blocking host fence waits around the
    /// next dispatch; recording the copy in the active compute batch reuses
    /// the in-batch barrier and avoids that extra submission/fence pair.
    /// Override via `CANDLE_VK_TRANSFER_COPY_MIN_BYTES`.
    const DEFAULT_TRANSFER_COPY_MIN_BYTES: usize = 1024 * 1024;

    fn transfer_copy_min_bytes() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_VK_TRANSFER_COPY_MIN_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(Self::DEFAULT_TRANSFER_COPY_MIN_BYTES)
        })
    }

    fn max_batch_descriptor_sets() -> u32 {
        // A dense-model dispatch consumes ~2-8 descriptor sets (inputs, dst,
        // params/uniform); capping sets at 1x dispatches closed batches after
        // ~9 dispatches (pi3x: 1095 batch_limit flushes for 9477 dispatches),
        // each paying the ~4-9 ms WDDM fence-signal tax. Descriptor pool
        // allocation derives from the same dispatch cap x
        // DESCRIPTOR_SET_ALLOC_CHUNK, which already covers 8 sets/dispatch.
        Self::max_batch_dispatches() * 8
    }

    fn max_batch_storage_descriptors() -> u32 {
        Self::max_batch_descriptor_sets() * Self::SUBMISSION_DESCRIPTOR_CAPACITY
    }

    fn max_allocated_descriptor_sets_per_batch() -> u32 {
        Self::max_batch_dispatches() * Self::DESCRIPTOR_SET_ALLOC_CHUNK
    }

    fn max_allocated_storage_descriptors_per_batch() -> u32 {
        Self::max_allocated_descriptor_sets_per_batch() * Self::SUBMISSION_DESCRIPTOR_CAPACITY
    }
    const DESCRIPTOR_SET_ALLOC_CHUNK: u32 = 8;
    /// Transfer bytes accumulate on the compute batch when no dedicated
    /// transfer queue exists; at the old fixed 64 MiB, dense vision models
    /// (pi3x: 100-700 MB activation copies) closed the batch on nearly every
    /// op — 9477 dispatches split into 1318 submissions, and each WDDM
    /// submission costs ~4-9 ms of fence-signal latency, ~5 s per infer.
    /// Override via `CANDLE_VK_MAX_BATCH_TRANSFER_BYTES`.
    fn max_batch_transfer_bytes() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_VK_MAX_BATCH_TRANSFER_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                // 512 MiB: pi3x activation copies closed the compute batch on
                // nearly every op at 64 MiB; 512 MiB measured 11.7 s vs 12.97 s
                // (in-flight VRAM peak stays ~10.5 GiB on a 12 GiB card).
                .unwrap_or(512 * 1024 * 1024)
        })
    }
    const MAX_BATCH_COMPUTE_BYTES: usize = 512 * 1024 * 1024;

    fn max_batch_compute_bytes() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CANDLE_VK_MAX_BATCH_COMPUTE_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(Self::MAX_BATCH_COMPUTE_BYTES)
        })
    }
    /// Maximum number of deferred buffer frees before forcing a drain.
    const MAX_DEFERRED_BUFFER_FREES: usize = 512;
    /// Amortize the per-op `cleanup_pending_submissions(false)` fence-poll + multi-lock
    /// cascade over this many hot-path ops (alloc/copy/dispatch). Kept small so fences
    /// still get polled and deferred buffers/caps still get drained promptly, but large
    /// enough to remove ~all of the per-op host overhead from the decode loop.
    ///
    /// D5: raised 32 -> 128. The qwen3-0.6B prefill/decode loop is host/dispatch-bound
    /// (~hundreds of tiny dependent ops per token), and every hot-path op previously ran
    /// a real `cleanup_pending_submissions(false)` fence-poll + multi-lock cascade every
    /// 32 ops (~17x/token). Batching fewer, larger amortized cleanups (~4x/token) removes
    /// most of that host overhead from the common path. Correctness is preserved: the
    /// deferred-buffer force-drain boundary is still guarded by the independent
    /// `deferred_buffer_frees` cap check (the `deferred_near_cap` guard in
    /// `cleanup_pending_submissions_amortized` and the `> MAX_DEFERRED_BUFFER_FREES`
    /// force-drain in `cleanup_pending_submissions_impl`), and explicit sync points
    /// (`synchronize`/`read_buffer`/`wait_for_transfer_dependencies`) still poll fences.
    const CLEANUP_DEBT_THRESHOLD: u32 = 128;
    /// Hot-path ops to skip between deferred-backlog cleanup cascades.
    const DEFERRED_DRAIN_COOLDOWN_OPS: u32 = 32;

    /// Wait for the oldest pending submission once per amortized cleanup.
    /// Off by default; enable with `CANDLE_VK_AMORTIZED_WAIT=1` when a driver
    /// (notably WDDM) reports fences late from non-blocking polls and the
    /// deferred-free backlog grows.
    fn amortized_wait_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_AMORTIZED_WAIT")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        })
    }

    /// Diagnostic: retain every bound buffer strongly until its submission
    /// retires (the pre-pool lifetime rule). Used to tell apart a pool-ordering
    /// bug from a genuine allocator/driver issue.
    fn retain_all_buffers() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_RETAIN_ALL")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        })
    }

    /// Diagnostic: log every batch flush and blocking fence wait.
    fn trace_batches() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("CANDLE_VK_TRACE_BATCH").is_some())
    }

    /// Diagnostic: print each new high-water mark of in-flight submissions.
    fn trace_pending() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("CANDLE_VK_TRACE_PENDING").is_some())
    }

    /// Diagnostic: pool reuse only buffers whose capacity equals the request
    /// exactly. Used to isolate cross-size-class aliasing from reuse ordering.
    fn pool_exact_size_only() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_POOL_EXACT")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        })
    }

    /// Hard ceiling on submitted-but-not-retired GPU submissions. WDDM/NVIDIA
    /// resets the GPU (TDR, `VK_ERROR_DEVICE_LOST`) when the CPU records far
    /// ahead of the GPU: with the default 64-dispatch batches, TripoSG's SDF
    /// decode lost the device within ~6 s at an unbounded queue, and the same
    /// run completes in ~20 s with a cap of 64 (verified 2026-11-23; a bigger
    /// 8192-dispatch batch also survives, but the cap keeps small-batch
    /// workloads safe without per-workload tuning). The cap only waits for the
    /// oldest fence when the window is full, so it costs nothing at steady
    /// state. `CANDLE_VK_MAX_PENDING_SUBMISSIONS=0` restores the unbounded
    /// window for measurement.
    fn max_pending_submissions(&self) -> usize {
        static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let env_cap = *CAP.get_or_init(|| {
            std::env::var("CANDLE_VK_MAX_PENDING_SUBMISSIONS")
                .ok()
                .and_then(|v| v.parse().ok())
        });
        if let Some(cap) = env_cap {
            return cap;
        }
        // Windows WDDM/NVIDIA resets the GPU (TDR, VK_ERROR_DEVICE_LOST) when
        // the CPU queues too far ahead: TRELLIS.2 shape SLAT sampling on
        // RTX 3060 lost the device with the old default of 64 outstanding
        // submissions, while caps of 32/16/4 were TDR-free. Keep 64 on the
        // tested RX 570 path (measured faster there) and use a conservative
        // 16 on WDDM NVIDIA unless the caller overrides the env knob.
        if cfg!(windows) && self.inner.vendor_id == 0x10DE {
            16
        } else {
            64
        }
    }

    /// Whether a dedicated transfer-only queue family is used for large
    /// copies. Enabled when the driver exposes one; `CANDLE_VK_TRANSFER_QUEUE=0`
    /// keeps every copy on the compute queue, which removes the cross-queue
    /// flush + fence wait that a dedicated queue needs around each copy.
    fn transfer_queue_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_TRANSFER_QUEUE")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// Whether each queue submission waits on the previous submission's
    /// binary semaphore. Enabled by default so the recycle pool's ordering is
    /// explicit on the GPU timeline; `CANDLE_VK_SUBMIT_SEMAPHORES=0` disables
    /// it (same-queue submissions are already ordered by Vulkan).
    fn submit_semaphores_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_SUBMIT_SEMAPHORES")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// Whether buffers parked on the deferred-free list may be handed back
    /// out as new allocations instead of waiting for `allocator.free`. This is
    /// the deferred list's second chance: buffers that overflowed the recycle
    /// pool keep cycling through new work instead of raising the live-VRAM
    /// high-water mark to pool + deferred + live. Safe because the deferred
    /// entry is only created once its `VulkanBuffer` storage Arc was dropped
    /// (no live owner) and new commands are ordered after every queued
    /// submission by the per-queue semaphore chain. `CANDLE_VK_DEFERRED_REUSE=0`
    /// keeps the old free-only behaviour for A/B measurements.
    fn deferred_reuse_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("CANDLE_VK_DEFERRED_REUSE")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// Soft cap for the deferred-free backlog (see `VulkanPoolBudgets`). The
    /// deferred list holds dropped buffers until the submission that last used
    /// them retires; without a cap it grows to the CPU-ahead window's transient
    /// footprint (measured 8.5 GiB on pi3x, which pushed the device into WDDM
    /// paging). Above this cap a non-blocking poll runs (cooldown-gated); above
    /// 2x this cap (`deferred_hard_cap`) the poll may be followed by a blocking
    /// drain back to this soft cap. Override with `CANDLE_VK_DEFERRED_MAX_BYTES`.
    fn deferred_max_bytes(&self) -> usize {
        self.inner.pool_budgets.deferred_soft_bytes
    }

    /// Ceiling for `PINNED_SLACK_BYTES` (see `VulkanPoolBudgets`). Cross-class
    /// reuse is what keeps the dense vision models (vggt, pi3, pi3x) off the
    /// allocator: a small request takes a parked large buffer instead of
    /// allocating and later deferring a fresh one (measured on vggt: bounding
    /// the reuse to 4x raised deferred-free traffic from 166 GiB to 421 GiB and
    /// doubled the wall). But a pinned buffer is live memory the pool byte cap
    /// does not see, and on the Trellis.2 512 VAE decode that padding reached
    /// ~2.8 GiB and the decode ran out of memory. Bounding the *total* padding
    /// keeps the reuse pattern intact for large tensors while capping the
    /// small-request case. Scaled to heap/8 (capped at 2 GiB); on >= 16 GiB
    /// GPUs this stays 2 GiB, which is the smallest budget that left vggt at
    /// its unbounded wall time (1 GiB re-introduced the allocator churn:
    /// 12.2 s vs 6.7 s). Override with
    /// `CANDLE_VK_POOL_MAX_PINNED_SLACK_BYTES`.
    fn pinned_slack_budget(&self) -> usize {
        self.inner.pool_budgets.pinned_slack_bytes
    }
    /// Maximum number of staging buffers per size class in the pool.
    const MAX_STAGING_PER_SIZE_CLASS: usize = 32;
    // Large upload staging buffers (weight uploads during model load) are
    // one-shot: holding them in the power-of-two pool hoards host-visible
    // memory (observed ~0.7GB shared spill on the 16B MoE load). Pool only
    // small staging; defer-free larger ones so the host memory is returned
    // instead of retained across the whole process.
    const MAX_POOLED_STAGING_BYTES: usize = 4 * 1024 * 1024;
    /// Maximum number of reusable non-staging GPU buffers retained per size
    /// class in `gpu_buffer_pool` before overflowing to the deferred-free
    /// list. Kept small: MoE reuses a handful of distinct sizes, and larger
    /// values only hoard memory that could otherwise return to the allocator.
    /// Override via `CANDLE_VK_POOL_PER_CLASS`.
    fn max_gpu_pool_per_size_class() -> usize {
        static PER_CLASS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *PER_CLASS.get_or_init(|| {
            std::env::var("CANDLE_VK_POOL_PER_CLASS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16)
        })
    }

    /// Total byte ceiling for `gpu_buffer_pool` residency. Decode of GQA models
    /// reallocates the KV-cache into a new distinct size every step (cat +
    /// contiguous), so over a long generation the pool otherwise accumulates a
    /// buffer per distinct seq-dependent size and the parent device blocks never
    /// empty — the llama decode VRAM floor (observed ~8-10 GB vs ~3 GB of live
    /// activations). Once the ceiling is exceeded, a recycled buffer falls through
    /// to the deferred-free path so its device block can actually be released.
    ///
    /// Dense vision models (pi3/pi3x) allocate thousands of distinct
    /// intermediate sizes per step; with a 512 MiB ceiling ~70% of allocations
    /// miss the pool, every miss is a fresh buffer retained by its in-flight
    /// submission, and the inflight byte budget then forces blocking fence
    /// drains (WDDM pump stalls). A larger pool keeps the working set resident
    /// and reused, but an idle pool also pins VRAM: the default stays at
    /// 512 MiB and idle pools are trimmed after `pool_idle_timeout_ms`.
    /// Override via `CANDLE_VK_POOL_MAX_BYTES`; scaled to `min(512 MiB,
    /// heap/16)` by `VulkanPoolBudgets`.
    fn max_gpu_pool_total_bytes(&self) -> usize {
        self.inner.pool_budgets.gpu_pool_total_bytes
    }

    /// Idle time after which the recycle pool is flushed on the next pool
    /// entry (`CANDLE_VK_POOL_IDLE_MS`, default 5000 ms, 0 disables). The
    /// pool keeps transients warm across ops of an active job; trimming only
    /// happens when no submission is pending and no batch has recorded
    /// commands, so in-job reuse is unaffected.
    fn pool_idle_timeout_ms() -> u64 {
        static TIMEOUT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *TIMEOUT.get_or_init(|| {
            std::env::var("CANDLE_VK_POOL_IDLE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(5000)
        })
    }

    /// Weight buffers at or above this size are allocated as dedicated exact-sized
    /// blocks instead of sub-allocation into shared blocks. Large enough that the
    /// per-buffer dedicated overhead is negligible, small enough that the dominant
    /// weight tensors (the 16B MoE gate/down/up projections, ~16-255MB) are all
    /// dedicated and stop leaving intra-block slack in 256MB gpu-allocator blocks.
    const WEIGHT_DEDICATED_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

    fn copy_queue_and_family(
        &self,
        prefer_transfer: bool,
    ) -> (vk::Queue, u32, SubmissionQueueKind) {
        if prefer_transfer {
            if let (Some(queue), Some(family)) = (
                self.inner.transfer_queue,
                self.inner.transfer_queue_family_index,
            ) {
                return (queue, family, SubmissionQueueKind::Transfer);
            }
        }
        (
            self.inner.queue,
            self.inner.queue_family_index,
            SubmissionQueueKind::Compute,
        )
    }

    fn create_submission_resources(
        &self,
        queue_kind: SubmissionQueueKind,
        queue_family_index: u32,
    ) -> Result<VulkanSubmissionResources> {
        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        let command_pool = unsafe {
            self.inner
                .device
                .create_command_pool(&command_pool_info, None)
        }
        .map_err(Error::wrap)?;
        let command_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { self.inner.device.allocate_command_buffers(&command_alloc) }
            .map_err(|err| {
                unsafe {
                    self.inner.device.destroy_command_pool(command_pool, None);
                }
                Error::wrap(err)
            })?[0];

        let (max_sets, descriptor_count) = match queue_kind {
            SubmissionQueueKind::Compute => (
                Self::max_allocated_descriptor_sets_per_batch().max(1),
                Self::max_allocated_storage_descriptors_per_batch().max(1),
            ),
            SubmissionQueueKind::Transfer => (1, 1),
        };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(descriptor_count)];
        let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            self.inner
                .device
                .create_descriptor_pool(&descriptor_pool_info, None)
        }
        .map_err(|err| {
            unsafe {
                self.inner.device.destroy_command_pool(command_pool, None);
            }
            Error::wrap(err)
        })?;

        let fence = unsafe {
            self.inner
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|err| {
            unsafe {
                self.inner
                    .device
                    .destroy_descriptor_pool(descriptor_pool, None);
                self.inner.device.destroy_command_pool(command_pool, None);
            }
            Error::wrap(err)
        })?;

        Ok(VulkanSubmissionResources {
            fence,
            command_pool,
            command_buffer,
            descriptor_pool,
        })
    }

    fn acquire_submission_resources(
        &self,
        queue_kind: SubmissionQueueKind,
        queue_family_index: u32,
    ) -> Result<VulkanSubmissionResources> {
        let pool = match queue_kind {
            SubmissionQueueKind::Compute => &self.inner.reusable_compute_submissions,
            SubmissionQueueKind::Transfer => &self.inner.reusable_transfer_submissions,
        };
        let resources = if let Some(resources) = pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop()
        {
            resources
        } else {
            self.create_submission_resources(queue_kind, queue_family_index)?
        };
        let reset_result = unsafe {
            self.inner
                .device
                .reset_fences(std::slice::from_ref(&resources.fence))
                .map_err(Error::wrap)
                .and_then(|()| {
                    self.inner
                        .device
                        .reset_command_pool(
                            resources.command_pool,
                            vk::CommandPoolResetFlags::empty(),
                        )
                        .map_err(Error::wrap)
                })
                .and_then(|()| {
                    self.inner
                        .device
                        .reset_descriptor_pool(
                            resources.descriptor_pool,
                            vk::DescriptorPoolResetFlags::empty(),
                        )
                        .map_err(Error::wrap)
                })
        };
        if let Err(err) = reset_result {
            // These resources are not in flight (they came from the retired
            // pool or were just created), so destroying them instead of
            // dropping the raw handles keeps the reset-error path leak-free.
            self.destroy_submission_resources(resources);
            return Err(err);
        }
        Ok(resources)
    }

    /// Return a retired submission's resources to the reusable pool, or destroy
    /// them when the pool is full. Never fails: a poisoned pool mutex is
    /// recovered so the handles are still recycled/destroyed instead of leaked.
    fn recycle_submission_resources(
        &self,
        queue_kind: SubmissionQueueKind,
        resources: VulkanSubmissionResources,
    ) {
        let pool = match queue_kind {
            SubmissionQueueKind::Compute => &self.inner.reusable_compute_submissions,
            SubmissionQueueKind::Transfer => &self.inner.reusable_transfer_submissions,
        };
        let mut pool = pool.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() >= Self::MAX_REUSABLE_SUBMISSIONS_PER_QUEUE {
            drop(pool);
            self.destroy_submission_resources(resources);
            return;
        }
        pool.push(resources);
    }

    /// Destroy a submission's Vulkan handles without returning them to the
    /// reusable pool. Caller must ensure the GPU is no longer using them.
    fn destroy_submission_resources(&self, resources: VulkanSubmissionResources) {
        unsafe {
            if resources.fence != vk::Fence::null() {
                self.inner.device.destroy_fence(resources.fence, None);
            }
            if resources.command_pool != vk::CommandPool::null() {
                self.inner
                    .device
                    .destroy_command_pool(resources.command_pool, None);
            }
            if resources.descriptor_pool != vk::DescriptorPool::null() {
                self.inner
                    .device
                    .destroy_descriptor_pool(resources.descriptor_pool, None);
            }
        }
    }

    fn submit_sync(&self) -> &VulkanQueueSubmitSync {
        &self.inner.submit_sync
    }

    /// Grab a binary semaphore for the next submission's signal, reusing one
    /// whose previous wait has already been consumed.
    fn acquire_submit_semaphore(&self) -> Result<vk::Semaphore> {
        let sync = self.submit_sync();
        if let Some(semaphore) = sync
            .free
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?
            .pop()
        {
            return Ok(semaphore);
        }
        unsafe {
            self.inner
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(Error::wrap)
        }
    }

    /// Return the semaphore a retired submission waited on; its wait has been
    /// consumed, so a later submission may signal it again.
    fn recycle_wait_semaphore(&self, semaphore: Option<vk::Semaphore>) {
        let Some(semaphore) = semaphore else {
            return;
        };
        let mut free = self
            .submit_sync()
            .free
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        free.push(semaphore);
    }

    /// Vulkan results that a driver (notably WDDM when the CPU records far
    /// ahead) can return spuriously while the device is still usable. The
    /// submit path drains pending work and retries once for these.
    fn retryable_submit_result(result: vk::Result) -> bool {
        matches!(
            result,
            vk::Result::ERROR_UNKNOWN | vk::Result::ERROR_OUT_OF_HOST_MEMORY
        )
    }

    /// Wait for fences with a retry fallback for drivers that reject a large
    /// `vkWaitForFences` array with `VK_ERROR_UNKNOWN` (observed on the RX 570
    /// WDDM driver with ~200 pending submissions). Falls back to waiting one
    /// fence at a time and reports the operation + fence count/index on
    /// failure instead of an opaque Vulkan result.
    fn wait_for_fences_checked(
        &self,
        fences: &[vk::Fence],
        wait_all: bool,
        timeout: u64,
        operation: &'static str,
    ) -> Result<()> {
        if fences.is_empty() {
            return Ok(());
        }
        let result = unsafe { self.inner.device.wait_for_fences(fences, wait_all, timeout) };
        match result {
            Ok(()) => return Ok(()),
            Err(err) if Self::retryable_submit_result(err) && fences.len() > 1 => {
                eprintln!(
                    "[vk-retry] wait_for_fences in {operation} returned {err:?} for {} fences; retrying one fence at a time",
                    fences.len()
                );
            }
            Err(err) => {
                return Err(Error::msg(format!(
                    "vulkan wait_for_fences failed in {operation} ({} fences): {err:?}",
                    fences.len()
                )));
            }
        }
        for (index, fence) in fences.iter().enumerate() {
            unsafe {
                self.inner
                    .device
                    .wait_for_fences(std::slice::from_ref(fence), true, timeout)
            }
            .map_err(|err| {
                Error::msg(format!(
                    "vulkan wait_for_fences failed in {operation} at fence {index}/{}: {err:?}",
                    fences.len()
                ))
            })?;
        }
        Ok(())
    }

    /// Wait for every pending submission and retire it. Used only on the
    /// submit-error recovery path: the caller is about to retry a failed
    /// submit, and retiring frees the queue slots / command buffers that may
    /// have caused the driver to reject it. If the fence wait fails, the
    /// pending entries are restored in their original order and nothing is
    /// retired, recycled, or freed.
    fn drain_pending_submissions_for_submit_retry(&self) -> Result<()> {
        let pending = {
            let mut pending = self
                .inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            std::mem::take(&mut *pending)
        };
        if pending.is_empty() {
            return Ok(());
        }
        let fences = pending
            .iter()
            .map(|submission| submission.resources.fence)
            .collect::<SmallVec<[vk::Fence; 16]>>();
        if let Err(err) = self.wait_for_fences_checked(
            &fences,
            true,
            u64::MAX,
            "drain_pending_submissions_for_submit_retry",
        ) {
            // The wait did not prove the pending submissions are complete, so
            // none of their resources may be retired or freed. Restore them in
            // front of any submissions queued concurrently while we unlocked.
            let mut restored = match self.inner.pending_submissions.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let newer = std::mem::replace(&mut *restored, pending);
            restored.extend(newer);
            return Err(err);
        }
        let mut first_err = None;
        for submission in pending {
            self.note_submission_retired(submission.queue_kind, submission.seq);
            self.recycle_wait_semaphore(submission.wait_semaphore);
            self.release_retained_buffers(submission.retained_buffers);
            if let (Some(profile), Some(profiler)) =
                (submission.profile.as_ref(), self.inner.gpu_profile.as_ref())
            {
                profiler.collect(profile);
            }
            self.recycle_submission_resources(submission.queue_kind, submission.resources);
        }
        if let Err(err) = self.drain_staging_pending() {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
        if let Err(err) = self.destroy_deferred_buffers() {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
        self.reap_retired_pipelines();
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Submit `command_buffer` to `queue`, retrying once after draining pending
    /// submissions when the driver reports a retryable error (WDDM returns
    /// `VK_ERROR_UNKNOWN` instead of blocking when the submit queue is
    /// saturated). The recorded command buffer stays intact across the retry;
    /// only after the retry also fails is a contextual error returned.
    ///
    /// After a failed submit the fence and signal semaphores' state is
    /// unspecified, so the retry uses freshly created ones (VUID
    /// `vkQueueSubmit-fence-00048` requires the fence to be unsignaled) and the
    /// old ones are destroyed after the device is idle. `wait_semaphores` are
    /// dropped on retry: the drain already waited for every prior submission,
    /// so re-waiting a binary semaphore whose wait may already have been
    /// consumed could deadlock.
    ///
    /// On error `resources.fence` and `signal_semaphores` are left in a state
    /// the caller can destroy/recycle: a null fence or an empty semaphore list
    /// when replacing the old handles itself failed.
    fn queue_submit_with_retry(
        &self,
        queue: vk::Queue,
        command_buffer: vk::CommandBuffer,
        wait_semaphore: &mut Option<vk::Semaphore>,
        signal_semaphores: &mut SmallVec<[vk::Semaphore; 1]>,
        resources: &mut VulkanSubmissionResources,
        operation: &'static str,
    ) -> Result<()> {
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let first_err = {
            let mut submit_info =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
            let wait_semaphores = wait_semaphore
                .iter()
                .copied()
                .collect::<SmallVec<[vk::Semaphore; 1]>>();
            if !wait_semaphores.is_empty() {
                submit_info = submit_info
                    .wait_semaphores(&wait_semaphores)
                    .wait_dst_stage_mask(&wait_stages);
            }
            if !signal_semaphores.is_empty() {
                submit_info = submit_info.signal_semaphores(signal_semaphores);
            }
            match unsafe {
                self.inner.device.queue_submit(
                    queue,
                    std::slice::from_ref(&submit_info),
                    resources.fence,
                )
            } {
                Ok(()) => return Ok(()),
                Err(err) => err,
            }
        };
        if !Self::retryable_submit_result(first_err) {
            return Err(Error::msg(format!(
                "vulkan queue_submit failed in {operation}: {first_err:?}"
            )));
        }
        let pending_before = self
            .inner
            .pending_submissions
            .lock()
            .map(|pending| pending.len())
            .unwrap_or(usize::MAX);
        eprintln!(
            "[vk-retry] queue_submit in {operation} returned {first_err:?} with {pending_before} pending submissions; draining and retrying once"
        );
        let drain_result = self.drain_pending_submissions_for_submit_retry();
        // The failed submit may have partially executed or signaled its fence/
        // semaphores; wait for the device to go idle before destroying them.
        unsafe {
            let _ = self.inner.device.device_wait_idle();
        }
        // Fresh unsignaled fence for the retry.
        match unsafe {
            self.inner
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        } {
            Ok(new_fence) => {
                unsafe {
                    self.inner.device.destroy_fence(resources.fence, None);
                }
                resources.fence = new_fence;
            }
            Err(fence_err) => {
                unsafe {
                    self.inner.device.destroy_fence(resources.fence, None);
                }
                resources.fence = vk::Fence::null();
                for semaphore in signal_semaphores.drain(..) {
                    unsafe {
                        self.inner.device.destroy_semaphore(semaphore, None);
                    }
                }
                if drain_result.is_ok() {
                    if let Some(semaphore) = wait_semaphore.take() {
                        unsafe {
                            self.inner.device.destroy_semaphore(semaphore, None);
                        }
                    }
                }
                return Err(Error::msg(format!(
                    "vulkan queue_submit failed in {operation}: initial error {first_err:?} with {pending_before} pending submissions; creating retry fence failed: {fence_err:?}"
                )));
            }
        }
        // Fresh signal semaphores for the retry (destroy the old ones only
        // after every replacement has been created).
        let old_signals = std::mem::take(signal_semaphores);
        let mut new_signals = SmallVec::<[vk::Semaphore; 1]>::new();
        let mut semaphore_err = None;
        for _ in old_signals.iter() {
            match unsafe {
                self.inner
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            } {
                Ok(semaphore) => new_signals.push(semaphore),
                Err(err) => {
                    semaphore_err = Some(err);
                    break;
                }
            }
        }
        for semaphore in old_signals {
            unsafe {
                self.inner.device.destroy_semaphore(semaphore, None);
            }
        }
        if let Some(semaphore_err) = semaphore_err {
            for semaphore in new_signals {
                unsafe {
                    self.inner.device.destroy_semaphore(semaphore, None);
                }
            }
            if drain_result.is_ok() {
                if let Some(semaphore) = wait_semaphore.take() {
                    unsafe {
                        self.inner.device.destroy_semaphore(semaphore, None);
                    }
                }
            }
            return Err(Error::msg(format!(
                "vulkan queue_submit failed in {operation}: initial error {first_err:?} with {pending_before} pending submissions; creating retry signal semaphore failed: {semaphore_err:?}"
            )));
        }
        *signal_semaphores = new_signals;
        if let Err(drain_err) = drain_result {
            // The drain could not prove the previous submissions completed, so
            // retrying the submit would race with still-in-flight work. Leave
            // the pending queue intact (and the previous wait semaphore in
            // `last_signal`) and report both errors.
            return Err(Error::msg(format!(
                "vulkan queue_submit failed in {operation}: initial error {first_err:?} with {pending_before} pending submissions; drain after error failed: {drain_err}; not retrying submit"
            )));
        }
        // The drain waited for every prior submission (and retired it), so the
        // retry must not wait on the old wait semaphore: its wait may already
        // have been consumed, and re-waiting a binary semaphore whose signal is
        // gone would deadlock. Destroy it instead of recycling it: its signaled
        // state is unspecified after the failed submit.
        if let Some(semaphore) = wait_semaphore.take() {
            unsafe {
                self.inner.device.destroy_semaphore(semaphore, None);
            }
        }
        let retry_err = {
            let mut submit_info =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
            if !signal_semaphores.is_empty() {
                submit_info = submit_info.signal_semaphores(signal_semaphores);
            }
            unsafe {
                self.inner.device.queue_submit(
                    queue,
                    std::slice::from_ref(&submit_info),
                    resources.fence,
                )
            }
        };
        match retry_err {
            Ok(()) => Ok(()),
            Err(retry_err) => Err(Error::msg(format!(
                "vulkan queue_submit failed in {operation}: initial error {first_err:?} with {pending_before} pending submissions; drain after error: ok; retry error {retry_err:?}"
            ))),
        }
    }

    fn active_batch_slot(
        &self,
        queue_kind: SubmissionQueueKind,
    ) -> &Mutex<Option<VulkanActiveBatch>> {
        match queue_kind {
            SubmissionQueueKind::Compute => &self.inner.active_compute_batch,
            SubmissionQueueKind::Transfer => &self.inner.active_transfer_batch,
        }
    }

    fn begin_active_batch(
        &self,
        queue_kind: SubmissionQueueKind,
        queue_family_index: u32,
    ) -> Result<VulkanActiveBatch> {
        let resources = self.acquire_submission_resources(queue_kind, queue_family_index)?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if let Err(err) = unsafe {
            self.inner
                .device
                .begin_command_buffer(resources.command_buffer, &begin_info)
        } {
            // Nothing was recorded; recycle the resources instead of dropping
            // the raw handles when the command buffer cannot be begun.
            self.recycle_submission_resources(queue_kind, resources);
            return Err(Error::wrap(err));
        }
        // The query pool is shared by all compute batches in flight; resetting
        // only this batch's slot range at batch start keeps each batch's
        // timestamps confined to its own query indices
        // [slot * GPU_PROFILE_QUERIES_PER_BATCH, +2*dispatch_count).
        let mut profile_slot = 0;
        if queue_kind == SubmissionQueueKind::Compute {
            if let Some(profiler) = &self.inner.gpu_profile {
                profile_slot = profiler
                    .next_batch_slot
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    % GPU_PROFILE_BATCH_SLOTS;
                unsafe {
                    self.inner.device.cmd_reset_query_pool(
                        resources.command_buffer,
                        profiler.query_pool,
                        profile_slot * GPU_PROFILE_QUERIES_PER_BATCH,
                        GPU_PROFILE_QUERIES_PER_BATCH,
                    );
                }
            }
        }
        Ok(VulkanActiveBatch {
            resources,
            queue_kind,
            seq: match queue_kind {
                SubmissionQueueKind::Compute => {
                    self.inner
                        .next_compute_batch_seq
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        + 1
                }
                SubmissionQueueKind::Transfer => {
                    self.inner
                        .next_transfer_batch_seq
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        + 1
                }
            },
            dispatch_count: 0,
            copy_count: 0,
            descriptor_set_count: 0,
            allocated_descriptor_set_count: 0,
            storage_descriptor_count: 0,
            transfer_bytes: 0,
            compute_bytes: 0,
            bound_buffers: HashMap::default(),
            start_alloc_seq: self
                .inner
                .next_buffer_seq
                .load(std::sync::atomic::Ordering::Relaxed),
            copy_retained: Vec::new(),
            retained_pipelines: Vec::new(),
            cached_descriptor_sets: HashMap::default(),
            profile_names: Vec::new(),
            profile_slot,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_active_batch_capacity(
        &self,
        queue_kind: SubmissionQueueKind,
        queue_family_index: u32,
        dispatches_to_add: u32,
        copies_to_add: u32,
        descriptor_sets_to_add: u32,
        storage_descriptors_to_add: u32,
        transfer_bytes_to_add: usize,
        compute_bytes_to_add: usize,
    ) -> Result<()> {
        loop {
            let mut should_create = false;
            let mut should_flush = false;
            {
                let slot = self
                    .active_batch_slot(queue_kind)
                    .lock()
                    .map_err(|e| Error::wrap(e.to_string()))?;
                if let Some(batch) = slot.as_ref() {
                    let d = batch.dispatch_count + dispatches_to_add > Self::max_batch_dispatches();
                    let c = batch.copy_count + copies_to_add > Self::max_batch_copies();
                    let ds = batch.descriptor_set_count + descriptor_sets_to_add
                        > Self::max_batch_descriptor_sets();
                    let sd = batch.storage_descriptor_count + storage_descriptors_to_add
                        > Self::max_batch_storage_descriptors();
                    let tb = batch.transfer_bytes + transfer_bytes_to_add
                        > Self::max_batch_transfer_bytes();
                    let cb = batch.compute_bytes + compute_bytes_to_add
                        > Self::max_batch_compute_bytes();
                    should_flush = d || c || ds || sd || tb || cb;
                    if should_flush {
                        let reason = if d {
                            "cap_dispatches"
                        } else if c {
                            "cap_copies"
                        } else if ds {
                            "cap_descriptor_sets"
                        } else if sd {
                            "cap_storage_descriptors"
                        } else if tb {
                            "cap_transfer_bytes"
                        } else {
                            "cap_compute_bytes"
                        };
                        count_flush_reason(reason);
                    }
                } else {
                    should_create = true;
                }
            }
            if should_flush {
                self.flush_active_batch(queue_kind, "batch_limit")?;
                continue;
            }
            if should_create {
                let batch = self.begin_active_batch(queue_kind, queue_family_index)?;
                let mut slot = match self.active_batch_slot(queue_kind).lock() {
                    Ok(slot) => slot,
                    Err(poisoned) => {
                        self.recycle_submission_resources(queue_kind, batch.resources);
                        return Err(Error::wrap(poisoned.to_string()));
                    }
                };
                if slot.is_none() {
                    *slot = Some(batch);
                } else {
                    // Another thread opened the batch first. Recycle the fresh
                    // resources instead of silently dropping the raw handles.
                    self.recycle_submission_resources(queue_kind, batch.resources);
                }
            }
            return Ok(());
        }
    }

    /// Bytes a dispatch adds to the active batch's resident set. Only buffers
    /// allocated while the batch has been open count; pre-loaded weights are
    /// already resident and must not close the batch. Bindings the batch
    /// already holds are skipped, so a buffer bound by several dispatches is
    /// counted once. `compute_bytes` only feeds the per-batch heuristic cap, so
    /// this cannot change GPU-visible behaviour.
    fn new_batch_compute_bytes(
        active: Option<&VulkanActiveBatch>,
        bindings: &[VulkanBinding<'_>],
    ) -> Result<usize> {
        let Some(batch) = active else {
            return Ok(0);
        };
        // Bindings per dispatch are few (typically <= 8); a linear scan in a
        // stack-backed SmallVec avoids the per-dispatch HashMap allocation
        // that the old `HashMap<vk::Buffer, ()>` paid even for the common case
        // of distinct bindings.
        let mut seen: SmallVec<[vk::Buffer; 16]> = SmallVec::new();
        bindings.iter().try_fold(0usize, |acc, binding| {
            let buffer = binding.buffer();
            let newly_resident = buffer.alloc_seq >= batch.start_alloc_seq;
            let known = !newly_resident
                || seen.contains(&buffer.buffer)
                || batch.bound_buffers.contains_key(&buffer.buffer);
            if known {
                return Ok(acc);
            }
            seen.push(buffer.buffer);
            acc.checked_add(buffer.size)
                .ok_or_else(|| Error::msg("vulkan compute batch byte count overflow"))
        })
    }

    /// Bytes this submission holds that no other owner (live tensor, weight,
    /// or another pending submission) still references. Retiring this fence
    /// can free them; duplicates and shared buffers cannot be credited twice.
    fn reclaimable_retained_bytes(retained: &[Arc<VulkanBuffer>]) -> u64 {
        if retained.is_empty() {
            return 0;
        }
        // Retained sets are small (one submission's buffers); a stack-backed
        // SmallVec with a linear dedup avoids two HashMaps per retired
        // submission.
        let mut unique: SmallVec<[(&Arc<VulkanBuffer>, usize); 16]> = SmallVec::new();
        for buffer in retained {
            if let Some((_, count)) = unique
                .iter_mut()
                .find(|(seen, _)| seen.buffer == buffer.buffer)
            {
                *count += 1;
            } else {
                unique.push((buffer, 1));
            }
        }
        unique
            .iter()
            .filter(|(buffer, count)| Arc::strong_count(*buffer) == *count)
            .map(|(buffer, _)| buffer.size as u64)
            .sum()
    }

    fn flush_active_batch(
        &self,
        queue_kind: SubmissionQueueKind,
        reason: &'static str,
    ) -> Result<bool> {
        let batch = {
            let mut slot = self
                .active_batch_slot(queue_kind)
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            slot.take()
        };
        let Some(mut batch) = batch else {
            return Ok(false);
        };
        if !batch.has_commands() {
            self.recycle_submission_resources(queue_kind, batch.resources);
            return Ok(false);
        }
        // Freeze the keep-alive set before any cleanup can drop tensors. Only
        // staging buffers used by recorded copies need strong retention: their
        // memory returns to a host-visible staging pool that would otherwise
        // hand the same buffer to a later upload while the GPU still reads it.
        // Non-staging buffers live in `gpu_buffer_pool`, which keeps the memory
        // resident and relies on stream order for safe reuse.
        let retained_strong: Vec<Arc<VulkanBuffer>> = std::mem::take(&mut batch.copy_retained);
        count_flush_reason(reason);
        // Snapshot the profiler results into host-visible memory while the
        // command buffer is still recordable; they are read out (aggregated)
        // once this batch's submission is retired.
        let batch_profile =
            if queue_kind == SubmissionQueueKind::Compute && batch.dispatch_count > 0 {
                if let Some(profiler) = &self.inner.gpu_profile {
                    unsafe {
                        self.inner.device.cmd_copy_query_pool_results(
                            batch.resources.command_buffer,
                            profiler.query_pool,
                            batch.profile_slot * GPU_PROFILE_QUERIES_PER_BATCH,
                            2 * batch.dispatch_count,
                            profiler.results_buffer,
                            u64::from(batch.profile_slot)
                                * u64::from(GPU_PROFILE_QUERIES_PER_BATCH)
                                * std::mem::size_of::<u64>() as vk::DeviceSize,
                            std::mem::size_of::<u64>() as vk::DeviceSize,
                            vk::QueryResultFlags::TYPE_64,
                        );
                    }
                    Some(VulkanBatchProfile {
                        query_count: 2 * batch.dispatch_count,
                        first_query: u64::from(batch.profile_slot * GPU_PROFILE_QUERIES_PER_BATCH),
                        names: Arc::new(std::mem::take(&mut batch.profile_names)),
                    })
                } else {
                    None
                }
            } else {
                None
            };
        let end_result = cpu_phase!("flush_end", unsafe {
            self.inner
                .device
                .end_command_buffer(batch.resources.command_buffer)
        });
        if let Err(err) = end_result {
            self.recycle_submission_resources(queue_kind, batch.resources);
            return Err(Error::wrap(err));
        }
        let queue = match queue_kind {
            SubmissionQueueKind::Compute => self.inner.queue,
            SubmissionQueueKind::Transfer => match self.inner.transfer_queue {
                Some(queue) => queue,
                None => {
                    self.recycle_submission_resources(queue_kind, batch.resources);
                    return Err(Error::msg("missing transfer queue for active batch flush"));
                }
            },
        };
        let queue_name = match queue_kind {
            SubmissionQueueKind::Compute => "compute",
            SubmissionQueueKind::Transfer => "transfer",
        };
        let _flush_span = trace_span!(
            "vulkan.batch.flush",
            queue = queue_name,
            reason = reason,
            dispatches_in_batch = batch.dispatch_count,
            copies_in_batch = batch.copy_count,
            transfer_bytes_in_batch = batch.transfer_bytes,
            compute_bytes_in_batch = batch.compute_bytes
        )
        .entered();
        let command_buffer = batch.resources.command_buffer;
        let _submit_span = if batch.dispatch_count > 0 {
            Some(
                trace_span!(
                    "vulkan.dispatch.submit",
                    dispatches_in_batch = batch.dispatch_count,
                    copies_in_batch = batch.copy_count
                )
                .entered(),
            )
        } else {
            Some(
                trace_span!(
                    "vulkan.copy.submit",
                    copies_in_batch = batch.copy_count,
                    queue = queue_name
                )
                .entered(),
            )
        };
        // Chain this submission after the previous submission on EITHER queue
        // with a binary semaphore. The GPU then cannot start any command here
        // before the previous submission completed, which is the ordering the
        // recycle pool and cross-queue dependencies rely on (the CPU may hand
        // out a buffer whose last user is still in flight, and a compute batch
        // may read a buffer a transfer batch just filled). No host fence wait
        // is involved.
        //
        // It also serializes batches on the GPU, so it can be disabled for
        // measurement (`CANDLE_VK_SUBMIT_SEMAPHORES=0`), in which case the
        // cross-queue dependency paths fall back to blocking fence waits.
        let (wait_semaphore, failed_signal_semaphores, submit_result) =
            if Self::submit_semaphores_enabled() {
                let sync = self.submit_sync();
                let _submit_guard = match sync.submit_lock.lock() {
                    Ok(guard) => guard,
                    Err(err) => {
                        // The batch was already taken from its slot, so its raw
                        // command buffer/fence/pools must still be recycled even
                        // though the submission never starts.
                        self.recycle_submission_resources(queue_kind, batch.resources);
                        return Err(Error::wrap(err.to_string()));
                    }
                };
                let mut wait_semaphore = match sync.last_signal.lock() {
                    Ok(last_signal) => *last_signal,
                    Err(err) => {
                        self.recycle_submission_resources(queue_kind, batch.resources);
                        return Err(Error::wrap(err.to_string()));
                    }
                };
                let signal_semaphore = match self.acquire_submit_semaphore() {
                    Ok(semaphore) => semaphore,
                    Err(err) => {
                        self.recycle_submission_resources(queue_kind, batch.resources);
                        return Err(err);
                    }
                };
                let mut signal_semaphores =
                    SmallVec::<[vk::Semaphore; 1]>::from_elem(signal_semaphore, 1);
                let submit_result = cpu_phase!(
                    "flush_submit",
                    self.queue_submit_with_retry(
                        queue,
                        command_buffer,
                        &mut wait_semaphore,
                        &mut signal_semaphores,
                        &mut batch.resources,
                        "flush_active_batch",
                    )
                );
                match submit_result {
                    Ok(()) => {
                        // Recover a poisoned mutex: the submission is already in
                        // flight, so it must still be tracked as the next wait.
                        if let Some(signal_semaphore) = signal_semaphores.pop() {
                            *sync.last_signal.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(signal_semaphore);
                        }
                        (wait_semaphore, SmallVec::new(), Ok(()))
                    }
                    Err(err) => {
                        // The submission did not enter the queue, so any signal
                        // semaphore still held here was either passed to a
                        // failed vkQueueSubmit (unspecified state per spec) or
                        // was a fresh replacement that was never submitted; it
                        // must not go back to the free list, so destroy it
                        // after the device is idle. If the retry path destroyed
                        // the previous submission's wait semaphore, clear
                        // `last_signal` so no later submission waits on a
                        // destroyed handle.
                        if wait_semaphore.is_none() {
                            *sync.last_signal.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        }
                        (wait_semaphore, signal_semaphores, Err(err))
                    }
                }
            } else {
                let mut no_signals = SmallVec::<[vk::Semaphore; 1]>::new();
                let mut no_wait = None;
                let submit_result = cpu_phase!(
                    "flush_submit",
                    self.queue_submit_with_retry(
                        queue,
                        command_buffer,
                        &mut no_wait,
                        &mut no_signals,
                        &mut batch.resources,
                        "flush_active_batch",
                    )
                );
                (no_wait, SmallVec::new(), submit_result)
            };
        if let Err(err) = submit_result {
            // The submission never entered the queue, so its command buffer,
            // fence, command pool and descriptor pool are no longer needed.
            // Wait for the device idle (best-effort) so no prior work can
            // still reference the handles, then destroy them instead of
            // leaking.
            unsafe {
                let _ = self.inner.device.device_wait_idle();
            }
            for semaphore in failed_signal_semaphores {
                unsafe {
                    self.inner.device.destroy_semaphore(semaphore, None);
                }
            }
            self.destroy_submission_resources(batch.resources);
            return Err(err);
        }
        cpu_phase!("flush_recycle", {
            // A poisoned mutex still contains the tracking Vec; recover it so
            // an in-flight submission is never dropped untracked.
            let mut pending = match self.inner.pending_submissions.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            pending.push(VulkanPendingSubmission {
                resources: batch.resources,
                queue_kind: batch.queue_kind,
                seq: batch.seq,
                retained_buffers: retained_strong,
                retained_pipelines: std::mem::take(&mut batch.retained_pipelines),
                wait_semaphore,
                profile: batch_profile,
            });
            if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
                PENDING_PEAK.fetch_max(pending.len(), Ordering::Relaxed);
            }
            if batch.queue_kind == SubmissionQueueKind::Transfer {
                // Published only after the submission is enqueued, so
                // `wait_for_transfer_dependencies` either sees the new seq
                // and drains, or ran before this point and has nothing to
                // wait for (single recording thread).
                self.inner
                    .transfer_submission_seq
                    .fetch_add(1, Ordering::Release);
            }
            if Self::trace_pending() {
                static TRACED_MAX: AtomicUsize = AtomicUsize::new(0);
                let len = pending.len();
                if TRACED_MAX.fetch_max(len, Ordering::Relaxed) < len {
                    eprintln!("[vk-pending] max={len}");
                }
            }
            if Self::trace_batches() {
                let deferred_bytes = DEFERRED_BYTES.load(Ordering::Relaxed);
                let deferred_entries = self
                    .inner
                    .deferred_buffer_frees
                    .try_lock()
                    .map(|deferred| deferred.len())
                    .unwrap_or(usize::MAX);
                eprintln!(
                    "[vk-trace] flush q={queue_name} seq={} reason={reason} disp={} copies={} last={:?} pending={} deferred_entries={deferred_entries} deferred={:.1}MiB pool={:.1}MiB",
                    batch.seq,
                    batch.dispatch_count,
                    batch.copy_count,
                    batch.profile_names.last(),
                    pending.len(),
                    deferred_bytes as f64 / (1024.0 * 1024.0),
                    self.inner.gpu_pool_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
                );
            }
        });
        // Bounded CPU-ahead window (off by default). See
        // `max_pending_submissions`: deep submission queues were measured to
        // reset the GPU on WDDM, so the optional cap backs the window off by
        // waiting only for the oldest fence.
        let pending_cap = self.max_pending_submissions();
        if pending_cap > 0 {
            cpu_phase!("pending_cap", {
                loop {
                    let len = self
                        .inner
                        .pending_submissions
                        .lock()
                        .map_err(|e| Error::wrap(e.to_string()))?
                        .len();
                    if len <= pending_cap {
                        break;
                    }
                    if !self.retire_oldest_pending_submission()? {
                        break;
                    }
                }
            });
        }
        // Byte-budget drain (see `vulkan_inflight_byte_budget`): bound the
        // retained-buffer VRAM so big transients recycle instead of piling up.
        // The blocking fence wait only fires once the total exceeds budget x
        // grace (see `vulkan_inflight_grace_multiplier`); inside the grace
        // band `cleanup_pending_submissions_impl`'s non-blocking poll still
        // retires whatever the GPU already finished.
        let in_flight_bytes: u64 = cpu_phase!("flush_scan", {
            self.inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?
                .iter()
                .map(|submission| Self::reclaimable_retained_bytes(&submission.retained_buffers))
                .sum()
        });
        let budget = vulkan_inflight_byte_budget();
        let blocking_threshold = (budget as f64 * vulkan_inflight_grace_multiplier()) as u64;
        if in_flight_bytes > blocking_threshold {
            cpu_phase!(
                "flush_drain",
                self.cleanup_pending_submissions_byte_budget(budget)?
            );
        } else if in_flight_bytes > budget {
            // Grace band: retire completed submissions without blocking.
            cpu_phase!(
                "flush_poll",
                self.cleanup_pending_submissions_impl(false, None)?
            );
        }
        Ok(true)
    }

    fn flush_all_active_batches(&self, reason: &'static str) -> Result<()> {
        self.flush_active_batch(SubmissionQueueKind::Compute, reason)?;
        if self.inner.transfer_queue.is_some() {
            self.flush_active_batch(SubmissionQueueKind::Transfer, reason)?;
        }
        Ok(())
    }

    fn cmd_batch_memory_barrier(&self, command_buffer: vk::CommandBuffer) {
        // Diagnostic / tuning knob: 0 disables the barrier (timing experiments
        // only; correctness breaks), 2 uses a producer->consumer access mask.
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("CANDLE_VK_BARRIER").as_deref() {
            Ok("off") => 0,
            Ok("light") => 2,
            _ => 1,
        });
        if mode == 0 {
            return;
        }
        let (src_access, dst_access) = if mode == 2 {
            (
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
        } else {
            (
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        let memory_barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&memory_barrier),
                &[],
                &[],
            );
        }
    }

    fn wait_for_transfer_dependencies(&self) -> Result<()> {
        if self.inner.transfer_queue.is_none() {
            return Ok(());
        }
        if Self::submit_semaphores_enabled() {
            // Unified semaphore chain: flushing the active transfer batch
            // submits its recorded commands now; the next submission on
            // either queue (including the compute batch about to be recorded)
            // waits on this one's signal semaphore, so the GPU enforces the
            // cross-queue dependency without any host fence wait.
            self.flush_active_batch(SubmissionQueueKind::Transfer, "transfer_dependency")?;
            // Keep bookkeeping current in case a later fallback path or
            // measurement inspects it.
            let seq = self.inner.transfer_submission_seq.load(Ordering::Acquire);
            self.inner.transfer_deps_seen.store(seq, Ordering::Relaxed);
            return Ok(());
        }
        // Fast path (host-wait fallback): nothing was recorded on the transfer
        // queue since the last full drain, so there is no new cross-queue
        // dependency. This runs before every compute dispatch and every
        // transfer copy, and on decode loops almost none of them follow a new
        // upload — the redundant flush + scan measured 5.4 s of a 20 s TripoSG
        // run.
        let seq = self.inner.transfer_submission_seq.load(Ordering::Acquire);
        let batch_open = self
            .active_batch_slot(SubmissionQueueKind::Transfer)
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?
            .is_some();
        if !batch_open && seq == self.inner.transfer_deps_seen.load(Ordering::Relaxed) {
            return Ok(());
        }
        cpu_phase!(
            "transfer_flush",
            self.flush_active_batch(SubmissionQueueKind::Transfer, "transfer_dependency")?
        );
        let has_pending_transfer = cpu_phase!("transfer_scan", {
            self.inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?
                .iter()
                .any(|submission| submission.queue_kind == SubmissionQueueKind::Transfer)
        });
        if has_pending_transfer {
            let _wait_span = trace_span!("vulkan.transfer.wait_before_compute").entered();
            cpu_phase!(
                "transfer_wait",
                self.cleanup_pending_submissions_for_queue(SubmissionQueueKind::Transfer, true)?
            );
        }
        // Store the seq that was current when this call *started*, not a
        // reload: a submission pushed by another recording thread after our
        // scan must leave `transfer_deps_seen` behind so the next call drains
        // it instead of being skipped.
        self.inner.transfer_deps_seen.store(seq, Ordering::Relaxed);
        Ok(())
    }

    pub fn transfer_to_device(&self, storage: &VulkanStorage) -> Result<VulkanStorage> {
        // Stage through host memory: `to_cpu_storage` takes and releases the
        // source device's op lock before this device's lock is acquired, so
        // cross-device transfer never nests two device locks (and still works
        // when `storage` belongs to a different Vulkan device).
        let cpu = storage.to_cpu_storage()?;
        self.storage_from_cpu_storage(&cpu)
    }

    pub fn vendor_id(&self) -> u32 {
        self.inner.vendor_id
    }

    #[allow(clippy::too_many_arguments)]
    fn create_buffer_with_location(
        &self,
        size: usize,
        name: &'static str,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
        is_staging: bool,
        staging_kind: StagingKind,
        dedicated_allocation: bool,
    ) -> Result<Arc<VulkanBuffer>> {
        if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
            let name = if size < 1024 * 1024 {
                "alloc_size_lt1m"
            } else if size < 16 * 1024 * 1024 {
                "alloc_size_lt16m"
            } else if size < 64 * 1024 * 1024 {
                "alloc_size_lt64m"
            } else if size < 256 * 1024 * 1024 {
                "alloc_size_lt256m"
            } else {
                "alloc_size_ge256m"
            };
            let idx = cpu_phase_index(name);
            VULKAN_CPU_PROFILE_PHASES[idx]
                .count
                .fetch_add(1, Ordering::Relaxed);
        }
        self.cleanup_pending_submissions_amortized()?;
        // Large allocation: return every parked recycle buffer to the
        // allocator first. Parked buffers are unused by definition, but a
        // parked 900 MiB block can sit inside a gpu_allocator block that a
        // 400 MiB request then cannot fit into, forcing fragmentation
        // fallbacks. The Trellis.2 512 texture decode allocates ~400 MiB
        // buffers while holding a 1 GiB parked pool and ran 100 s slower
        // (near-OOM thrash) without this. Small allocations keep the pool.
        let flush_min = vulkan_pool_flush_min_alloc_bytes();
        if flush_min > 0
            && size >= flush_min
            && (self.inner.gpu_pool_bytes.load(Ordering::Relaxed) > 0
                || DEFERRED_BYTES.load(Ordering::Relaxed) > 0)
        {
            // Large transient: trim only parked buffers large enough to
            // fragment the allocator for this request (>= size/4) and keep the
            // small reuse working set. Deferred entries are kept as well unless
            // they are large enough to matter or the backlog exceeds its hard
            // cap (then the oldest ready entries are evicted first). If this is
            // still not enough, the allocation-failure reclaim path below
            // falls back to a full flush.
            let large_threshold = (size / 4).max(1);
            self.flush_large_gpu_pool_buffers(large_threshold);
            self.destroy_deferred_buffers_for_large_alloc(large_threshold)?;
        }
        let mut info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(usage);
        let queue_family_indices: Option<[u32; 2]> = self
            .inner
            .transfer_queue_family_index
            .filter(|family| *family != self.inner.queue_family_index)
            .map(|transfer_family| [self.inner.queue_family_index, transfer_family]);
        if let Some(queue_family_indices) = queue_family_indices.as_ref() {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(queue_family_indices);
        } else {
            info = info.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        let buffer = cpu_phase!(
            "alloc_vkcreate",
            unsafe { self.inner.device.create_buffer(&info, None) }.map_err(Error::wrap)
        )?;
        let requirements = cpu_phase!("alloc_vkreqs", unsafe {
            self.inner.device.get_buffer_memory_requirements(buffer)
        });
        // Two allocation schemes, and either can rescue the other. The
        // managed suballocator reuses existing blocks and is the right default
        // (a dedicated block per weight tensor leaves ~754 MiB of intra-block
        // slack on the 16B MoE), but a large request can fail on heap
        // fragmentation even when the heap has enough free bytes — measured as
        // a 512 MiB SDF-decode transient failing on a 12 GiB card while
        // `CANDLE_VK_POOL_MAX_BYTES=0` runs passed. A dedicated request asks
        // the device for an exact-size block and bypasses the suballocator, so
        // try it as the fallback (and the managed scheme when the caller asked
        // for dedicated).
        let allocate_once = |dedicated: bool| -> Result<Allocation> {
            let mut allocator = self
                .inner
                .allocator
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let allocator = allocator
                .as_mut()
                .ok_or_else(|| Error::msg("vulkan allocator already dropped"))?;
            let allocation_scheme = if dedicated {
                AllocationScheme::DedicatedBuffer(buffer)
            } else {
                AllocationScheme::GpuAllocatorManaged
            };
            allocator
                .allocate(&AllocationCreateDesc {
                    name,
                    requirements,
                    location,
                    linear: true,
                    allocation_scheme,
                })
                .map_err(Error::wrap)
        };

        // One attempt with a single scheme. The fallback to the other scheme
        // is reserved for the last stage: trying a dedicated block on the
        // first managed failure bypasses the reclaim path (whose pool flush is
        // what keeps the allocator heap compact) and measured the Trellis.2
        // 512 geometry decode at 97 s versus 62 s with the reclaim-first order.
        let try_one = |dedicated: bool, last_err: &mut Option<Error>| -> Option<Allocation> {
            match cpu_phase!("alloc_gpu_alloc", allocate_once(dedicated)) {
                Ok(allocation) => Some(allocation),
                Err(err) => {
                    *last_err = Some(err);
                    None
                }
            }
        };
        let mut last_err = None;
        let allocation = match try_one(dedicated_allocation, &mut last_err) {
            Some(allocation) => allocation,
            None => {
                // Allocation failure means the device/allocator is out of
                // memory: the in-flight submissions still retain buffers and
                // the deferred list may hold freed ones. Order of reclaim:
                //   1. recycle pool — resident device memory that no one owns,
                //      freed without a fence wait. Cross-class reuse pins
                //      large pooled buffers for small requests and that
                //      residency is not bounded by the pool byte cap; on the
                //      Trellis.2 VAE decode it was the ~2.8 GiB that turned a
                //      working decode into an OOM. The flush routes those
                //      buffers through the deferred list, so destroy there too
                //      or the memory stays resident when nothing is in flight.
                //   2. pending submissions, oldest first, retrying after each.
                //   3. a full synchronize, then the final attempt.
                // A full `synchronize_pending` waits for the newest queued
                // submission as well, which on a deep async queue costs
                // seconds (measured 1.3-1.4 s per failure) while the oldest
                // fence is usually about to retire.
                // One-shot diagnostic: a transient failure that the reclaim
                // path recovers from is invisible otherwise, and it is the
                // signal that the pinned-slack / pool knobs are near a limit.
                let first_err = last_err.as_ref().map(|err| err.to_string());
                {
                    static REPORTED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !REPORTED.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[vk-alloc] transient allocation failure size={size} MiB={:.1} name={name}: {}",
                            size as f64 / (1024.0 * 1024.0),
                            first_err.as_deref().unwrap_or("no error recorded")
                        );
                    }
                }
                self.flush_gpu_buffer_pool();
                self.destroy_deferred_buffers()?;
                let mut retry = None;
                loop {
                    if !self.retire_oldest_pending_submission()? {
                        break;
                    }
                    if let Some(allocation) = try_one(dedicated_allocation, &mut last_err) {
                        retry = Some(allocation);
                        break;
                    }
                }
                match retry {
                    Some(allocation) => allocation,
                    None => {
                        cpu_phase!("alloc_sync_retry", self.synchronize_pending())?;
                        // Retirement during the loop may have recycled buffers
                        // back into the pool; drop them again (and free the
                        // now-unblocked deferred entries) before the last
                        // attempt.
                        self.flush_gpu_buffer_pool();
                        self.destroy_deferred_buffers()?;
                        // Last resort: the exact-size dedicated block bypasses
                        // the managed heap, so it can still succeed when the
                        // free bytes are fragmented across blocks.
                        let retry = try_one(dedicated_allocation, &mut last_err).or_else(|| {
                            let dedicated = !dedicated_allocation;
                            let allocation = try_one(dedicated, &mut last_err);
                            if allocation.is_some() {
                                static REPORTED: std::sync::atomic::AtomicBool =
                                    std::sync::atomic::AtomicBool::new(false);
                                if !REPORTED.swap(true, Ordering::Relaxed) {
                                    eprintln!(
                                        "[vk-alloc] fallback to {} allocation size={size} MiB={:.1} name={name}",
                                        if dedicated { "dedicated" } else { "managed" },
                                        size as f64 / (1024.0 * 1024.0)
                                    );
                                }
                            }
                            allocation
                        });
                        match retry {
                            Some(allocation) => allocation,
                            None => {
                                unsafe {
                                    self.inner.device.destroy_buffer(buffer, None);
                                }
                                let pending = self
                                    .inner
                                    .pending_submissions
                                    .lock()
                                    .map(|pending| pending.len())
                                    .unwrap_or(0);
                                return Err(Error::Msg(format!(
                                    "vulkan allocation retry failed after reclaim: size={size} MiB={:.1} name={name} pending={pending} deferred={:.1}MiB pool={:.1}MiB last={}",
                                    size as f64 / (1024.0 * 1024.0),
                                    DEFERRED_BYTES.load(Ordering::Relaxed) as f64
                                        / (1024.0 * 1024.0),
                                    self.inner.gpu_pool_bytes.load(Ordering::Relaxed) as f64
                                        / (1024.0 * 1024.0),
                                    last_err
                                        .as_ref()
                                        .map(|err| err.to_string())
                                        .unwrap_or_else(|| "no error recorded".to_string()),
                                ))
                                .bt());
                            }
                        }
                    }
                }
            }
        };
        let bind_result = cpu_phase!("alloc_bind", unsafe {
            self.inner
                .device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        });
        if let Err(err) = bind_result {
            // Neither the VkBuffer nor the allocation is owned by anything yet,
            // so release both instead of dropping the raw handle/allocation.
            unsafe {
                self.inner.device.destroy_buffer(buffer, None);
            }
            let mut allocator = self
                .inner
                .allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(allocator) = allocator.as_mut() {
                let _ = allocator.free(allocation);
            }
            return Err(Error::wrap(err));
        }
        Ok(Arc::new(VulkanBuffer {
            device: self.clone(),
            buffer,
            allocation: Mutex::new(Some(allocation)),
            size,
            is_staging,
            staging_kind,
            alloc_seq: self
                .inner
                .next_buffer_seq
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            last_compute_seq: AtomicU64::new(0),
            last_transfer_seq: AtomicU64::new(0),
            pinned_slack: AtomicUsize::new(0),
        }))
    }

    fn create_buffer(&self, size: usize, name: &'static str) -> Result<Arc<VulkanBuffer>> {
        // Trim an idle pool before the pool lookup so a buffer parked after a
        // long gap does not get reused while the rest of the pool is stale.
        self.maybe_trim_idle_gpu_pool();
        // Reuse a pooled non-staging buffer of the exact requested size before
        // allocating a fresh one. Pooled buffers are handed out in queue order
        // and every submission is chained to its predecessor by a semaphore
        // (see `VulkanQueueSubmitSync`), so reuse skips the allocator's
        // deferred-free round-trip safely. That round-trip otherwise
        // accumulates per-layer dequant buffers on MoE prefill and grows VRAM
        // monotonically (the reported vulkan OOM). Mirror of the staging pool.
        if size > 0 {
            if let Some(buf) = cpu_phase!("create_pool_scan", self.take_pooled_gpu_buffer(size))? {
                // Pool hit: still advance the amortized cleanup counter so fence
                // polling and deferred-drain cadence are maintained even though
                // we skip the allocation path below.
                cpu_phase!(
                    "create_cleanup",
                    self.cleanup_pending_submissions_amortized()
                )?;
                if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
                    let idx = cpu_phase_index("alloc_pool_hit");
                    VULKAN_CPU_PROFILE_PHASES[idx]
                        .count
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Ok(buf);
            }
            // Pool miss: revive a parked deferred buffer of sufficient size
            // before asking the allocator for new memory. The deferred list
            // otherwise only shrinks on allocator frees, so on decode loops it
            // pins the high-water mark at pool + deferred + live bytes.
            if let Some(buf) =
                cpu_phase!("create_deferred_scan", self.take_deferred_gpu_buffer(size))?
            {
                cpu_phase!(
                    "create_cleanup",
                    self.cleanup_pending_submissions_amortized()
                )?;
                if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
                    let idx = cpu_phase_index("alloc_deferred_hit");
                    VULKAN_CPU_PROFILE_PHASES[idx]
                        .count
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Ok(buf);
            }
        }
        if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
            let idx = cpu_phase_index("alloc_allocator");
            VULKAN_CPU_PROFILE_PHASES[idx]
                .count
                .fetch_add(1, Ordering::Relaxed);
        }
        self.create_buffer_with_location(
            size,
            name,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            false,
            StagingKind::None,
            false,
        )
    }

    /// Create a dedicated, exact-sized device-local buffer. Used for weight-load
    /// buffers whose sizes are large enough that sub-allocating them into shared
    /// blocks leaves significant intra-block slack (see create_buffer_with_location).
    fn create_dedicated_buffer(
        &self,
        size: usize,
        name: &'static str,
    ) -> Result<Arc<VulkanBuffer>> {
        self.create_buffer_with_location(
            size,
            name,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            false,
            StagingKind::None,
            true,
        )
    }

    /// Pop a reusable non-staging compute buffer of at least the requested
    /// `size` from the recycle pool, if one is available. Buffers are pooled
    /// by power-of-two size class, so a slightly larger freed buffer can serve
    /// a later smaller request; exact-size matching produced almost no hits
    /// for transient activations (each new shape missed and paid a full
    /// `vkAllocateMemory`, ~1 ms on WDDM).
    ///
    /// Reuse is safe because every submission waits on the previous
    /// submission's semaphore (see `VulkanQueueSubmitSync`): commands that use
    /// the recycled memory cannot start before the submission that last used
    /// it has fully completed, even though the CPU freed the tensor and handed
    /// the buffer out long before that completion.
    fn take_pooled_gpu_buffer(&self, size: usize) -> Result<Option<Arc<VulkanBuffer>>> {
        // Pool reuse relies on the per-submission binary semaphore chain to
        // order a new use after the submission that last used the memory. With
        // semaphores disabled that ordering is not guaranteed, so fall through
        // to the deferred path, which gates on retired submission sequence
        // numbers.
        if size == 0 || !Self::submit_semaphores_enabled() {
            return Ok(None);
        }
        let mut pool = self
            .inner
            .gpu_buffer_pool
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        // Try the request's own size class first, then larger classes: any
        // buffer at least `size` bytes can serve the request, and a large
        // pooled buffer that would otherwise be freed can absorb a small
        // transient. Exact-class-only matching left big classes hoarding
        // memory while small requests missed and allocated fresh (measured
        // 98 GiB of deferred-free traffic on pi3x).
        let exact = Self::pool_exact_size_only();
        let mut class = gpu_pool_class(size);
        // Cross-class reuse: any larger pooled buffer can serve the request and
        // avoids a fresh allocation. It inflates the resident set when a small
        // request pins a much larger buffer, so the search is bounded by
        // `CANDLE_VK_POOL_MAX_SLACK_CLASSES` (default 1 = up to 4x, see the
        // helper; the earlier unbounded default OOM'd the Trellis.2 VAE
        // decode). A tightened slack was measured to regress TripoSG SDF from
        // 10s to 74s through allocator/deferred churn before deferred-buffer
        // reuse existed; 4x preserves that reuse path.
        let max_cross_class = pool_max_reuse_size(size);
        loop {
            if let Some(entry) = pool.get_mut(&class) {
                let mut best: Option<usize> = None;
                for (index, buffer) in entry.iter().enumerate() {
                    if buffer.size < size || (exact && buffer.size != size) {
                        continue;
                    }
                    match best {
                        Some(best_index) if entry[best_index].size <= buffer.size => {}
                        _ => best = Some(index),
                    }
                }
                if let Some(index) = best {
                    let buffer = entry.swap_remove(index);
                    let slack = buffer.size - size;
                    if slack > 0 {
                        // Charge the padding to the global budget before the
                        // buffer becomes live. `best` is the smallest buffer
                        // that fits, so if it would overflow the budget every
                        // other candidate in every larger class is worse:
                        // allocate fresh instead.
                        let prev = PINNED_SLACK_BYTES.fetch_add(slack, Ordering::Relaxed);
                        if prev + slack > self.pinned_slack_budget() {
                            PINNED_SLACK_BYTES.fetch_sub(slack, Ordering::Relaxed);
                            entry.push(buffer);
                            return Ok(None);
                        }
                        buffer.pinned_slack.store(slack, Ordering::Relaxed);
                    }
                    self.inner
                        .gpu_pool_bytes
                        .fetch_sub(buffer.size, Ordering::Relaxed);
                    self.note_pool_activity();
                    return Ok(Some(buffer));
                }
            }
            if class >= max_cross_class {
                return Ok(None);
            }
            let Some(next) = class.checked_mul(2) else {
                return Ok(None);
            };
            class = next;
        }
    }

    /// Second chance for allocations that missed the recycle pool: take the
    /// smallest deferred entry that can hold `size` and revive it as a fresh
    /// `VulkanBuffer`. Deferred entries are buffers whose storage Arc was
    /// already dropped, so there is no live owner; correctness rests on the
    /// same ordering argument as the pool — every submission is chained after
    /// the previous one by a binary semaphore, so a new command that writes
    /// this memory is ordered after the batch that last read it. Without the
    /// chain (semaphores disabled) fall back to the destroy gate: require both
    /// queues to have retired past the entry's high-water marks.
    fn take_deferred_gpu_buffer(&self, size: usize) -> Result<Option<Arc<VulkanBuffer>>> {
        if size == 0 || !Self::deferred_reuse_enabled() {
            return Ok(None);
        }
        let chained = Self::submit_semaphores_enabled();
        let retired_compute = self.inner.retired_compute_batch_seq.load(Ordering::Relaxed);
        let retired_transfer = self
            .inner
            .retired_transfer_batch_seq
            .load(Ordering::Relaxed);
        let max_reuse_size = pool_max_reuse_size(size);
        let (entry, slack) = {
            let mut deferred = self
                .inner
                .deferred_buffer_frees
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let Some(entry) = deferred.take_best(size, max_reuse_size, |entry| {
                // The compute semaphore chain orders new compute work after
                // every queued compute submission, so a compute-only entry is
                // safe to revive. It says nothing about the transfer queue:
                // an entry last referenced by a transfer batch (upload copy)
                // must wait for that submission to retire, otherwise the copy
                // can overwrite the memory after the new dispatch started.
                if entry.transfer_seq > 0 && retired_transfer < entry.transfer_seq {
                    return false;
                }
                if !chained && retired_compute < entry.compute_seq {
                    return false;
                }
                true
            }) else {
                return Ok(None);
            };
            let slack = entry.size - size;
            if slack > 0 {
                // Charge the padding to the same global budget as pooled
                // cross-class reuse. The best entry is the smallest that fits
                // under the slack cap, so if it would overflow the budget every
                // larger candidate is worse: allocate fresh instead.
                let prev = PINNED_SLACK_BYTES.fetch_add(slack, Ordering::Relaxed);
                if prev + slack > self.pinned_slack_budget() {
                    PINNED_SLACK_BYTES.fetch_sub(slack, Ordering::Relaxed);
                    deferred.push(entry);
                    return Ok(None);
                }
            }
            (entry, slack)
        };
        DEFERRED_BYTES.fetch_sub(entry.size, Ordering::Relaxed);
        // `alloc_seq = 0` marks the memory as already resident: it was charged
        // to the batch budget when it was first allocated, and pool hits are
        // accounted the same way. Fetching a fresh sequence here would make the
        // open batch treat recycled bytes as newly allocated and flush early.
        Ok(Some(Arc::new(VulkanBuffer {
            device: self.clone(),
            buffer: entry.buffer,
            allocation: Mutex::new(Some(entry.allocation)),
            size: entry.size,
            is_staging: false,
            staging_kind: StagingKind::None,
            alloc_seq: 0,
            last_compute_seq: AtomicU64::new(0),
            last_transfer_seq: AtomicU64::new(0),
            pinned_slack: AtomicUsize::new(slack),
        })))
    }

    /// Power-of-two size class for staging buffer pooling.
    fn staging_size_class(size: usize) -> usize {
        if size == 0 {
            return 0;
        }
        size.next_power_of_two()
    }

    /// Try to get a staging buffer from the pool, or create a new one.
    fn acquire_staging_buffer(
        &self,
        size: usize,
        name: &'static str,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
        staging_kind: StagingKind,
    ) -> Result<Arc<VulkanBuffer>> {
        let size_class = Self::staging_size_class(size);
        let pool = match staging_kind {
            StagingKind::Upload => &self.inner.upload_staging_pool,
            StagingKind::Readback => &self.inner.readback_staging_pool,
            StagingKind::None => {
                return self.create_buffer_with_location(
                    size,
                    name,
                    usage,
                    location,
                    false,
                    StagingKind::None,
                    false,
                );
            }
        };
        // Try to pop from pool. The pool is keyed by power-of-two size class,
        // so an entry may be SMALLER than the current request (e.g. a 1280B
        // buffer stored under the 2048 class). Reusing it would either bail
        // in map_write ("write larger than buffer") or silently truncate the
        // upload, so only accept buffers at least as large as requested.
        {
            let mut pool = pool.lock().map_err(|e| Error::wrap(e.to_string()))?;
            if let Some(entry) = pool.get_mut(&size_class) {
                let mut skipped = Vec::new();
                let mut accepted = None;
                while let Some(buf) = entry.pop() {
                    if buf.size >= size {
                        accepted = Some(buf);
                        break;
                    }
                    skipped.push(buf);
                }
                entry.extend(skipped);
                if let Some(buf) = accepted {
                    return Ok(buf);
                }
            }
        }
        // Pool miss: create a new buffer with the requested size (not size_class)
        // to avoid allocating more than needed.
        self.create_buffer_with_location(size, name, usage, location, true, staging_kind, false)
    }

    /// Drain the staging pending return list into the free pools.
    fn drain_staging_pending(&self) -> Result<()> {
        let pending = {
            let mut pending = self
                .inner
                .staging_pending_return
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            std::mem::take(&mut *pending)
        };
        if pending.is_empty() {
            return Ok(());
        }
        for buf in pending {
            let size_class = Self::staging_size_class(buf.size);
            let pool = match buf.staging_kind {
                StagingKind::Upload => &self.inner.upload_staging_pool,
                StagingKind::Readback => &self.inner.readback_staging_pool,
                StagingKind::None => {
                    // Not a staging buffer, defer free
                    if let Ok(mut alloc) = buf.allocation.lock() {
                        if let Some(allocation) = alloc.take() {
                            self.push_deferred_free(buf.buffer, allocation, buf.size, true, 0, 0);
                        }
                    }
                    continue;
                }
            };
            let mut pool = pool.lock().map_err(|e| Error::wrap(e.to_string()))?;
            let entry = pool.entry(size_class).or_default();
            if buf.size > Self::MAX_POOLED_STAGING_BYTES {
                // Large one-shot staging (weight uploads during model load):
                // defer-free instead of pooling to bound the host-visible
                // (shared) memory that otherwise stays reserved across the whole
                // process. Small staging is pooled for the many small transfer
                // cycles.
                drop(pool);
                if let Ok(mut alloc) = buf.allocation.lock() {
                    if let Some(allocation) = alloc.take() {
                        self.push_deferred_free(buf.buffer, allocation, buf.size, true, 0, 0);
                    }
                }
            } else if entry.len() < Self::MAX_STAGING_PER_SIZE_CLASS {
                entry.push(buf);
            } else {
                // Pool full: defer free instead
                drop(pool);
                if let Ok(mut alloc) = buf.allocation.lock() {
                    if let Some(allocation) = alloc.take() {
                        self.push_deferred_free(buf.buffer, allocation, buf.size, true, 0, 0);
                    }
                }
            }
        }
        Ok(())
    }

    fn create_upload_staging_buffer(&self, size: usize) -> Result<Arc<VulkanBuffer>> {
        // Upload staging must live in HOST_CACHED system RAM (GpuToCpu), not
        // CpuToGpu. On discrete GPUs CpuToGpu resolves to DEVICE_LOCAL BAR1
        // memory whose write-combined mapping memcpy's at only a few GB/s,
        // while cached host memory memcpy's an order of magnitude faster. The
        // staging -> device copy is a deferred PCIe DMA that does not stall
        // the host, so the total upload path is strictly faster.
        self.acquire_staging_buffer(
            size,
            "candle-vulkan-upload-staging",
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::GpuToCpu,
            StagingKind::Upload,
        )
    }

    fn create_readback_staging_buffer(&self, size: usize) -> Result<Arc<VulkanBuffer>> {
        self.acquire_staging_buffer(
            size,
            "candle-vulkan-readback-staging",
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
            StagingKind::Readback,
        )
    }

    fn note_pool_activity(&self) {
        self.inner
            .gpu_pool_last_activity_ms
            .store(vulkan_pool_clock_ms(), Ordering::Relaxed);
    }

    /// Flush the recycle pool when it has been idle longer than
    /// `pool_idle_timeout_ms`. Cheap enough for the per-op entry points: one
    /// atomic load unless the pool is non-empty and the timeout has elapsed.
    /// Never trims while a submission is pending or a batch still holds
    /// recorded commands, so in-job reuse across stages is preserved.
    fn maybe_trim_idle_gpu_pool(&self) {
        let timeout = Self::pool_idle_timeout_ms();
        if timeout == 0 || self.inner.gpu_pool_bytes.load(Ordering::Relaxed) == 0 {
            return;
        }
        let now = vulkan_pool_clock_ms();
        let last = self.inner.gpu_pool_last_activity_ms.load(Ordering::Relaxed);
        if now.saturating_sub(last) < timeout {
            return;
        }
        let pending = match self.inner.pending_submissions.lock() {
            Ok(pending) => pending.len(),
            Err(_) => return,
        };
        if pending > 0 {
            return;
        }
        let compute_busy = match self.inner.active_compute_batch.lock() {
            Ok(slot) => slot.as_ref().is_some_and(|batch| batch.has_commands()),
            Err(_) => true,
        };
        if compute_busy {
            return;
        }
        let transfer_busy = match self.inner.active_transfer_batch.lock() {
            Ok(slot) => slot.as_ref().is_some_and(|batch| batch.has_commands()),
            Err(_) => true,
        };
        if transfer_busy {
            return;
        }
        self.flush_gpu_buffer_pool();
        let _ = self.destroy_deferred_buffers();
        self.inner
            .gpu_pool_last_activity_ms
            .store(now, Ordering::Relaxed);
    }

    /// Release a vec of submission-retained buffer Arcs, recycling the unique
    /// ones through the existing pool path instead of letting
    /// `VulkanBuffer::drop` allocate a fresh Arc for each.
    fn release_retained_buffers(&self, buffers: Vec<Arc<VulkanBuffer>>) {
        for buffer in buffers {
            if Arc::strong_count(&buffer) == 1 {
                self.recycle_unique_buffer(&buffer);
            }
            drop(buffer);
        }
    }

    /// Hand a unique `Arc<VulkanBuffer>` back to the recycle pool or deferred
    /// free list without allocating a replacement Arc. The caller guarantees
    /// `buffer` is the only strong reference at entry; on the pool path a
    /// clone is parked and the caller's Arc drops to leave the pooled one
    /// alive, while on the deferred path the allocation is moved out so the
    /// caller's Arc drop is a no-op.
    fn recycle_unique_buffer(&self, buffer: &Arc<VulkanBuffer>) {
        let has_allocation = match buffer.allocation.lock() {
            Ok(guard) => guard.is_some(),
            Err(poisoned) => poisoned.into_inner().is_some(),
        };
        if !has_allocation {
            return;
        }
        let slack = buffer.pinned_slack.load(Ordering::Relaxed);
        if slack > 0 {
            buffer.pinned_slack.store(0, Ordering::Relaxed);
            PINNED_SLACK_BYTES.fetch_sub(slack, Ordering::Relaxed);
        }
        let (last_compute_seq, last_transfer_seq) = buffer.last_use();
        if buffer.is_staging {
            if let Ok(mut pending) = self.inner.staging_pending_return.lock() {
                pending.push(Arc::clone(buffer));
                return;
            }
        } else if buffer.size > 0 {
            if let Ok(mut pool) = self.inner.gpu_buffer_pool.lock() {
                let class = gpu_pool_class(buffer.size);
                let total = self.inner.gpu_pool_bytes.load(Ordering::Relaxed);
                let entry = pool.entry(class).or_default();
                if entry.len() < Self::max_gpu_pool_per_size_class()
                    && total + buffer.size <= self.max_gpu_pool_total_bytes()
                {
                    entry.push(Arc::clone(buffer));
                    let bytes = self
                        .inner
                        .gpu_pool_bytes
                        .fetch_add(buffer.size, Ordering::Relaxed)
                        + buffer.size;
                    if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
                        POOL_PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
                    }
                    self.note_pool_activity();
                    return;
                }
            }
        }
        let mut allocation = match buffer.allocation.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(allocation) = allocation.take() else {
            return;
        };
        self.push_deferred_free(
            buffer.buffer,
            allocation,
            buffer.size,
            buffer.is_staging,
            last_compute_seq,
            last_transfer_seq,
        );
    }

    /// Drop every buffer parked in the recycle pool.
    ///
    /// Used by the allocation-failure path: pooled buffers are resident device
    /// memory that nobody owns, so they can come back without waiting on a
    /// fence. The pool's byte cap bounds what is *parked*, but a parked buffer
    /// handed out through cross-class reuse stays live (and uncapped) for the
    /// lifetime of an unrelated small tensor, so the resident set can sit well
    /// above the cap — measured ~2.8 GiB during the Trellis.2 VAE decode.
    /// Drained buffers have their allocations moved straight to the
    /// deferred-free list (no re-park race: nothing is dropped through
    /// `VulkanBuffer::drop` while the pool is being flushed).
    fn flush_gpu_buffer_pool(&self) {
        let mut drained = Vec::new();
        {
            let mut pool = match self.inner.gpu_buffer_pool.lock() {
                Ok(pool) => pool,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (_, entry) in pool.drain() {
                drained.extend(entry);
            }
            // Reset the byte counter under the same lock as the drain so a
            // concurrent recycler cannot observe the drained pool with a stale
            // count.
            self.inner.gpu_pool_bytes.store(0, Ordering::Relaxed);
        }
        for buffer in drained {
            self.defer_parked_buffer(buffer);
        }
    }

    /// Move parked pool buffers of at least `min_size` bytes to the
    /// deferred-free list, keeping smaller pooled buffers warm. Used before a
    /// large allocation so fragmentation-relevant blocks can be released
    /// without evicting the whole small-buffer working set.
    fn flush_large_gpu_pool_buffers(&self, min_size: usize) {
        let mut drained = Vec::new();
        {
            let mut pool = match self.inner.gpu_buffer_pool.lock() {
                Ok(pool) => pool,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut removed_bytes = 0usize;
            let mut emptied_classes = Vec::new();
            for (class, entry) in pool.iter_mut() {
                if entry.iter().any(|buffer| buffer.size >= min_size) {
                    let mut keep = Vec::with_capacity(entry.len());
                    for buffer in entry.drain(..) {
                        if buffer.size >= min_size {
                            removed_bytes += buffer.size;
                            drained.push(buffer);
                        } else {
                            keep.push(buffer);
                        }
                    }
                    *entry = keep;
                }
                if entry.is_empty() {
                    emptied_classes.push(*class);
                }
            }
            for class in emptied_classes {
                pool.remove(&class);
            }
            if removed_bytes > 0 {
                self.inner
                    .gpu_pool_bytes
                    .fetch_sub(removed_bytes, Ordering::Relaxed);
            }
        }
        for buffer in drained {
            self.defer_parked_buffer(buffer);
        }
    }

    /// Move a pooled buffer's allocation directly to the deferred-free list.
    /// The caller holds the sole `Arc` (removed from the pool), and taking the
    /// allocation leaves `VulkanBuffer::drop` with nothing to re-park.
    fn defer_parked_buffer(&self, buffer: Arc<VulkanBuffer>) {
        let (last_compute_seq, last_transfer_seq) = buffer.last_use();
        let mut allocation = match buffer.allocation.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(allocation) = allocation.take() else {
            return;
        };
        self.push_deferred_free(
            buffer.buffer,
            allocation,
            buffer.size,
            buffer.is_staging,
            last_compute_seq,
            last_transfer_seq,
        );
    }

    /// Retire submissions oldest-first until the deferred-free backlog is
    /// under `cap`.
    ///
    /// The previous behaviour was `cleanup_pending_submissions(true)`, one
    /// `vkWaitForFences` over every in-flight submission. With 64-deep
    /// batches that blocks until the GPU has caught up with the whole window
    /// (75 ms per call, 48 calls = 3.6 s of a 20 s TripoSG run) and leaves
    /// the queue empty afterwards. Retiring one submission at a time reclaims
    /// the same memory without draining work that is still useful, and stops
    /// as soon as the cap is satisfied.
    fn drain_deferred_to_cap(&self, cap: usize) -> Result<()> {
        self.cleanup_pending_submissions(false)?;
        while DEFERRED_BYTES.load(Ordering::Relaxed) > cap {
            // Nothing pending means every fence is retired, so the remaining
            // entries are gated on atomics that are already satisfied and the
            // next real cleanup will free them; waiting cannot help.
            if !self.retire_oldest_pending_submission()? {
                break;
            }
        }
        Ok(())
    }

    /// Wait for and retire the oldest pending submission, freeing the buffers
    /// it retained and recycling its command buffer/fence. Used by the
    /// allocation-failure path to reclaim the minimum amount of GPU memory
    /// instead of synchronizing the whole queue.
    fn retire_oldest_pending_submission(&self) -> Result<bool> {
        let submission = {
            let mut pending = self
                .inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if pending.is_empty() {
                return Ok(false);
            }
            // FIFO among compute submissions; transfer submissions retire on
            // the regular poll and carry little retained memory.
            let index = pending
                .iter()
                .position(|submission| submission.queue_kind == SubmissionQueueKind::Compute)
                .unwrap_or(0);
            pending.remove(index)
        };
        let wait_result = cpu_phase!(
            "retire_oldest_wait",
            self.wait_for_fences_checked(
                std::slice::from_ref(&submission.resources.fence),
                true,
                u64::MAX,
                "retire_oldest_pending_submission",
            )
        );
        if let Err(err) = wait_result {
            // The wait did not prove completion, so the submission must stay
            // tracked. Restore it in front of any concurrently pushed entries.
            let mut restored = match self.inner.pending_submissions.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            restored.insert(0, submission);
            return Err(err);
        }
        self.note_submission_retired(submission.queue_kind, submission.seq);
        self.recycle_wait_semaphore(submission.wait_semaphore);
        self.release_retained_buffers(submission.retained_buffers);
        if let (Some(profile), Some(profiler)) =
            (submission.profile.as_ref(), self.inner.gpu_profile.as_ref())
        {
            profiler.collect(profile);
        }
        self.recycle_submission_resources(submission.queue_kind, submission.resources);
        self.reap_retired_pipelines();
        self.destroy_deferred_buffers()?;
        Ok(true)
    }

    fn destroy_deferred_buffers(&self) -> Result<()> {
        let deferred = {
            let mut deferred = self
                .inner
                .deferred_buffer_frees
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            deferred.take_all()
        };
        if deferred.is_empty() {
            return Ok(());
        }
        // Only free entries whose last referencing submission has retired.
        // Entries produced by the recycle-pool overflow path can still be
        // referenced by in-flight command buffers; destroying them early would
        // be a use-after-free on the GPU.
        let retired_compute = self.inner.retired_compute_batch_seq.load(Ordering::Relaxed);
        let retired_transfer = self
            .inner
            .retired_transfer_batch_seq
            .load(Ordering::Relaxed);
        let (ready, keep): (Vec<_>, Vec<_>) = deferred.into_iter().partition(|entry| {
            retired_compute >= entry.compute_seq && retired_transfer >= entry.transfer_seq
        });
        if !keep.is_empty() {
            if let Ok(mut deferred) = self.inner.deferred_buffer_frees.lock() {
                deferred.extend_entries(keep);
            }
        }
        self.free_deferred_entries(ready)
    }

    /// Free retired deferred entries back to the allocator. Caller must ensure
    /// every entry's last referencing submission has retired.
    fn free_deferred_entries(&self, ready: Vec<VulkanDeferredBuffer>) -> Result<()> {
        if ready.is_empty() {
            return Ok(());
        }
        let mut allocator = self
            .inner
            .allocator
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let allocator = allocator
            .as_mut()
            .ok_or_else(|| Error::msg("vulkan allocator already dropped"))?;
        let mut first_err = None;
        for deferred in ready {
            DEFERRED_BYTES.fetch_sub(deferred.size, Ordering::Relaxed);
            unsafe {
                self.inner.device.destroy_buffer(deferred.buffer, None);
            }
            if let Err(err) = allocator.free(deferred.allocation) {
                if first_err.is_none() {
                    first_err = Some(Error::wrap(err));
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Large-allocation reclaim: release ready deferred entries that are large
    /// enough to matter for fragmentation (`>= min_size`), and when the
    /// deferred backlog exceeds its hard cap evict the oldest ready entries
    /// (insertion order) until it is back under the soft cap. Small deferred
    /// entries are kept for reuse.
    fn destroy_deferred_buffers_for_large_alloc(&self, min_size: usize) -> Result<()> {
        let soft_cap = self.deferred_max_bytes();
        let hard_cap = soft_cap.saturating_mul(2);
        let retired_compute = self.inner.retired_compute_batch_seq.load(Ordering::Relaxed);
        let retired_transfer = self
            .inner
            .retired_transfer_batch_seq
            .load(Ordering::Relaxed);
        let to_free = {
            let mut deferred = self
                .inner
                .deferred_buffer_frees
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let entries = deferred.take_all();
            if entries.is_empty() {
                return Ok(());
            }
            let over_hard_cap = DEFERRED_BYTES.load(Ordering::Relaxed) > hard_cap;
            let mut remaining_bytes: usize = entries.iter().map(|entry| entry.size).sum();
            let mut ready = Vec::new();
            let mut keep = Vec::new();
            for entry in entries {
                if retired_compute >= entry.compute_seq && retired_transfer >= entry.transfer_seq {
                    ready.push(entry);
                } else {
                    keep.push(entry);
                }
            }
            ready.sort_by_key(|entry| entry.order);
            let mut to_free = Vec::new();
            for entry in ready {
                let large = entry.size >= min_size;
                let over_cap = over_hard_cap && remaining_bytes > soft_cap;
                if large || over_cap {
                    remaining_bytes -= entry.size;
                    to_free.push(entry);
                } else {
                    keep.push(entry);
                }
            }
            deferred.extend_entries(keep);
            to_free
        };
        self.free_deferred_entries(to_free)
    }

    /// Advance the retired sequence number for a queue. In-order execution
    /// means every submission up to `seq` has completed once this one retires;
    /// deferred frees gated on `seq` can proceed.
    fn note_submission_retired(&self, queue_kind: SubmissionQueueKind, seq: u64) {
        let counter = match queue_kind {
            SubmissionQueueKind::Compute => &self.inner.retired_compute_batch_seq,
            SubmissionQueueKind::Transfer => &self.inner.retired_transfer_batch_seq,
        };
        counter.fetch_max(seq, Ordering::Relaxed);
    }

    /// Queue a buffer for allocator release. `compute_seq`/`transfer_seq` are
    /// the last batch sequence numbers that referenced it on each queue (0 =
    /// never); the free happens only after both queues retire past them.
    /// Entries may be handed back out by `take_deferred_gpu_buffer` instead of
    /// being freed, so `is_staging` must accurately mark host-visible ones.
    fn push_deferred_free(
        &self,
        buffer: vk::Buffer,
        allocation: Allocation,
        size: usize,
        is_staging: bool,
        compute_seq: u64,
        transfer_seq: u64,
    ) {
        let mut deferred = self
            .inner
            .deferred_buffer_frees
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        deferred.push(VulkanDeferredBuffer {
            buffer,
            allocation,
            size,
            is_staging,
            compute_seq,
            transfer_seq,
            order: 0,
        });
        let bytes = DEFERRED_BYTES.fetch_add(size, Ordering::Relaxed) + size;
        if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
            DEFERRED_TOTAL.fetch_add(size, Ordering::Relaxed);
            DEFERRED_PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
            DEFERRED_PEAK_ENTRIES.fetch_max(deferred.len(), Ordering::Relaxed);
        }
    }

    fn cleanup_pending_submissions_for_queue(
        &self,
        queue_kind: SubmissionQueueKind,
        wait: bool,
    ) -> Result<()> {
        self.cleanup_pending_submissions_impl(wait, Some(queue_kind))
    }

    fn cleanup_pending_submissions(&self, wait: bool) -> Result<()> {
        self.cleanup_pending_submissions_impl(wait, None)
    }

    /// Retire completed submissions, then — while retained in-flight bytes
    /// exceed `budget` — wait only for the OLDEST outstanding submission and
    /// retire it. Waiting fence-by-fence keeps newer submissions running on the
    /// GPU, so the CPU/GPU overlap that a full drain destroys is preserved.
    fn cleanup_pending_submissions_byte_budget(&self, budget: u64) -> Result<()> {
        loop {
            self.cleanup_pending_submissions_impl(false, None)?;
            let in_flight = cpu_phase!("drain_scan", {
                self.inner
                    .pending_submissions
                    .lock()
                    .map_err(|e| Error::wrap(e.to_string()))?
                    .iter()
                    .map(|submission| {
                        Self::reclaimable_retained_bytes(&submission.retained_buffers)
                    })
                    .sum::<u64>()
            });
            if in_flight <= budget {
                return Ok(());
            }
            let oldest = {
                let pending = self
                    .inner
                    .pending_submissions
                    .lock()
                    .map_err(|e| Error::wrap(e.to_string()))?;
                // FIFO: the earliest submission still pending. Only compute
                // submissions carry the chunky retained GPU buffers; transfer
                // submissions are drained by the poll above when ready.
                pending
                    .iter()
                    .find(|submission| submission.queue_kind == SubmissionQueueKind::Compute)
                    .map(|submission| submission.resources.fence)
            };
            let Some(fence) = oldest else {
                return Ok(());
            };
            cpu_phase!(
                "drain_wait",
                self.wait_for_fences_checked(
                    std::slice::from_ref(&fence),
                    true,
                    u64::MAX,
                    "cleanup_pending_submissions_byte_budget",
                )?
            );
        }
    }

    /// Hot-path variant of `cleanup_pending_submissions(false)` that amortizes the
    /// expensive fence-poll + multi-lock cascade over `CLEANUP_DEBT_THRESHOLD` ops
    /// instead of running it on every alloc/copy/dispatch. Called from the per-op
    /// fast path (each buffer creation, copy submission and compute dispatch).
    ///
    /// Correctness is preserved because the force-drain safety boundary is still
    /// guarded: `deferred_buffer_frees` is capped before overflow (a single cheap
    /// lock check triggers a real cleanup when it nears `MAX_DEFERRED_BUFFER_FREES`),
    /// and the deferred cap overflow still forces a full pipe drain inside
    /// `cleanup_pending_submissions_impl`. Fences are still polled and staging
    /// pending still retired on every amortized cleanup.
    fn cleanup_pending_submissions_amortized(&self) -> Result<()> {
        self.maybe_trim_idle_gpu_pool();
        // Cheap guard: bound the deferred-free backlog before it turns into
        // driver-visible memory pressure. Retired submissions are already safe
        // to free, so poll first (no fence wait). A soft cap triggers a
        // non-blocking poll; only the hard cap (2x soft) pays a blocking drain
        // when the backlog is dominated by in-flight work. A short cooldown
        // keeps a backlog sitting just over a cap from running the cascade on
        // every op.
        let deferred_soft_cap = self.deferred_max_bytes();
        let deferred_hard_cap = deferred_soft_cap.saturating_mul(2);
        let deferred_bytes = DEFERRED_BYTES.load(Ordering::Relaxed);
        if deferred_bytes > deferred_hard_cap {
            let cooldown = DEFERRED_DRAIN_COOLDOWN.load(Ordering::Relaxed);
            if cooldown > 0 {
                DEFERRED_DRAIN_COOLDOWN.fetch_sub(1, Ordering::Relaxed);
                return Ok(());
            }
            DEFERRED_DRAIN_COOLDOWN.store(Self::DEFERRED_DRAIN_COOLDOWN_OPS, Ordering::Relaxed);
            self.cleanup_pending_submissions(false)?;
            if DEFERRED_BYTES.load(Ordering::Relaxed) > deferred_hard_cap {
                return cpu_phase!(
                    "deferred_drain",
                    self.drain_deferred_to_cap(deferred_soft_cap)
                );
            }
            return Ok(());
        }
        if deferred_bytes > deferred_soft_cap {
            let cooldown = DEFERRED_DRAIN_COOLDOWN.load(Ordering::Relaxed);
            if cooldown > 0 {
                DEFERRED_DRAIN_COOLDOWN.fetch_sub(1, Ordering::Relaxed);
                return Ok(());
            }
            DEFERRED_DRAIN_COOLDOWN.store(Self::DEFERRED_DRAIN_COOLDOWN_OPS, Ordering::Relaxed);
            // Soft cap: non-blocking poll only; no blocking drain waits.
            return self.cleanup_pending_submissions(false);
        }
        // Cheap guard: if the deferred free list is already near its cap, don't
        // skip — run the real cleanup so the force-drain boundary honors the cap.
        let deferred_near_cap = {
            let deferred = self
                .inner
                .deferred_buffer_frees
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            deferred.len() + (Self::CLEANUP_DEBT_THRESHOLD as usize)
                > Self::MAX_DEFERRED_BUFFER_FREES
        };
        if deferred_near_cap {
            return self.cleanup_pending_submissions(false);
        }
        let debt = self
            .inner
            .alloc_cleanup_debt
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        if debt >= Self::CLEANUP_DEBT_THRESHOLD {
            // Preserve the overflow (not the whole count) so we don't lose ops.
            self.inner
                .alloc_cleanup_debt
                .fetch_sub(Self::CLEANUP_DEBT_THRESHOLD, Ordering::Relaxed);
            // Diagnostic/tuning knob: WDDM may not report a fence as signaled
            // from a non-blocking poll until the GPU context is scheduled, so
            // a purely poll-based retirement can lag the recording thread by
            // gigabytes of deferred frees. Waiting for the oldest submission
            // once per threshold bounds that backlog at the cost of one quantum
            // per threshold ops.
            if Self::amortized_wait_enabled() {
                let _ = self.retire_oldest_pending_submission()?;
            }
            return self.cleanup_pending_submissions(false);
        }
        Ok(())
    }

    fn cleanup_pending_submissions_impl(
        &self,
        wait: bool,
        only_queue_kind: Option<SubmissionQueueKind>,
    ) -> Result<()> {
        let ready = cpu_phase!("cleanup_poll", {
            let mut pending = self
                .inner
                .pending_submissions
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let mut ready = Vec::new();
            let mut idx = 0;
            while idx < pending.len() {
                if let Some(queue_kind) = only_queue_kind {
                    if pending[idx].queue_kind != queue_kind {
                        idx += 1;
                        continue;
                    }
                }
                let is_ready = if wait {
                    true
                } else {
                    unsafe {
                        self.inner
                            .device
                            .get_fence_status(pending[idx].resources.fence)
                    }
                    .map_err(|err| {
                        Error::msg(format!(
                            "vulkan get_fence_status failed in cleanup_pending_submissions (queue={only_queue_kind:?}, seq={}): {err:?}",
                            pending[idx].seq
                        ))
                    })?
                };
                if is_ready {
                    ready.push(pending.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
            ready
        });
        if wait && !ready.is_empty() {
            // Wait for every fence of this batch of ready submissions in ONE
            // `vkWaitForFences` call. Sequential waits cost one WDDM quantum
            // each even when the work is long done (measured 18-25 ms per call
            // with 10+ pending submissions), while the array form pays that
            // cost once.
            let fences = ready
                .iter()
                .map(|submission| submission.resources.fence)
                .collect::<SmallVec<[vk::Fence; 16]>>();
            if Self::trace_batches() {
                eprintln!(
                    "[vk-trace] wait queue={only_queue_kind:?} fences={} seqs={:?}",
                    fences.len(),
                    ready.iter().map(|s| s.seq).collect::<SmallVec<[u64; 16]>>()
                );
            }
            let _wait_span =
                trace_span!("vulkan.submit.wait_fences", count = fences.len()).entered();
            if let Err(err) =
                self.wait_for_fences_checked(&fences, true, u64::MAX, "cleanup_pending_submissions")
            {
                // The wait did not prove completion, so none of the removed
                // submissions may be retired or freed. Restore them in front of
                // any submissions queued concurrently while we unlocked.
                let mut restored = match self.inner.pending_submissions.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let newer = std::mem::replace(&mut *restored, ready);
                restored.extend(newer);
                return Err(err);
            }
            if Self::trace_batches() {
                eprintln!("[vk-trace] wait done queue={only_queue_kind:?}");
            }
        }
        let mut first_err = None;
        for submission in ready {
            self.note_submission_retired(submission.queue_kind, submission.seq);
            self.recycle_wait_semaphore(submission.wait_semaphore);
            self.release_retained_buffers(submission.retained_buffers);
            if let (Some(profile), Some(profiler)) =
                (submission.profile.as_ref(), self.inner.gpu_profile.as_ref())
            {
                profiler.collect(profile);
            }
            self.recycle_submission_resources(submission.queue_kind, submission.resources);
        }
        // Buffers reach `deferred_buffer_frees` only after their storage Arc is
        // gone and every submission that referenced them has retired (the
        // batch's `retained_buffers` clone is dropped above), so freeing them
        // now cannot race in-flight GPU work. Do it unconditionally: holding
        // them until the whole pipeline drains made the allocator believe VRAM
        // was exhausted, so large transients (the 2M-row sparse-VAE stage)
        // failed allocation and paid a full `synchronize_pending` (~1.3 s) per
        // failure instead of reusing the freed blocks.
        if let Err(err) = self.drain_staging_pending() {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
        if let Err(err) = cpu_phase!("destroy_deferred", self.destroy_deferred_buffers()) {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
        self.reap_retired_pipelines();
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn synchronize_pending(&self) -> Result<()> {
        cpu_phase!("sync_wait", {
            let _wait_span = trace_span!(
                "vulkan.submit.wait_fences",
                wait_transfer = self.inner.transfer_queue.is_some()
            )
            .entered();
            self.flush_all_active_batches("synchronize")?;
            self.cleanup_pending_submissions(true)
        })
    }

    fn mapped_memory_range(&self, allocation: &Allocation, size: u64) -> vk::MappedMemoryRange<'_> {
        let atom = self.inner.non_coherent_atom_size.max(1);
        let start = allocation.offset() / atom * atom;
        let end = (allocation.offset() + size).div_ceil(atom) * atom;
        let memory = unsafe { allocation.memory() };
        vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(start)
            .size(end - start)
    }

    fn flush_mapped(&self, allocation: &Allocation, size: u64) -> Result<()> {
        let range = self.mapped_memory_range(allocation, size);
        unsafe {
            self.inner
                .device
                .flush_mapped_memory_ranges(std::slice::from_ref(&range))
                .map_err(Error::wrap)?;
        }
        Ok(())
    }

    fn invalidate_mapped(&self, allocation: &Allocation, size: u64) -> Result<()> {
        let range = self.mapped_memory_range(allocation, size);
        unsafe {
            self.inner
                .device
                .invalidate_mapped_memory_ranges(std::slice::from_ref(&range))
                .map_err(Error::wrap)?;
        }
        Ok(())
    }

    fn map_write_host_buffer(&self, buffer: &VulkanBuffer, bytes: &[u8]) -> Result<()> {
        if bytes.len() > buffer.size {
            crate::bail!("vulkan write larger than buffer")
        }
        let alloc_guard = buffer
            .allocation
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let allocation = alloc_guard
            .as_ref()
            .ok_or_else(|| Error::msg("freed vulkan allocation"))?;
        unsafe {
            let mapped_ptr = if let Some(ptr) = allocation.mapped_ptr() {
                ptr.cast::<u8>().as_ptr()
            } else {
                self.inner
                    .device
                    .map_memory(
                        allocation.memory(),
                        allocation.offset(),
                        buffer.size as u64,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(Error::wrap)?
                    .cast::<u8>()
            };
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped_ptr, bytes.len());
        }
        self.flush_mapped(allocation, bytes.len() as u64)?;
        if allocation.mapped_ptr().is_none() {
            unsafe {
                self.inner.device.unmap_memory(allocation.memory());
            }
        }
        Ok(())
    }

    fn map_read_host_buffer(&self, buffer: &VulkanBuffer, len: usize) -> Result<Vec<u8>> {
        if len > buffer.size {
            crate::bail!(
                "vulkan read larger than staging buffer: requested {len} bytes, buffer holds {}",
                buffer.size
            )
        }
        let alloc_guard = buffer
            .allocation
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let allocation = alloc_guard
            .as_ref()
            .ok_or_else(|| Error::msg("freed vulkan allocation"))?;
        if len == 0 {
            return Ok(Vec::new());
        }
        self.invalidate_mapped(allocation, len as u64)?;
        unsafe {
            let mapped_ptr = if let Some(ptr) = allocation.mapped_ptr() {
                ptr.cast::<u8>().as_ptr()
            } else {
                self.inner
                    .device
                    .map_memory(
                        allocation.memory(),
                        allocation.offset(),
                        len as u64,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(Error::wrap)?
                    .cast::<u8>()
            };
            let bytes = std::slice::from_raw_parts(mapped_ptr, len).to_vec();
            if allocation.mapped_ptr().is_none() {
                self.inner.device.unmap_memory(allocation.memory());
            }
            Ok(bytes)
        }
    }

    fn submit_copy_regions_and_track(
        &self,
        src: &Arc<VulkanBuffer>,
        dst: &Arc<VulkanBuffer>,
        regions: &[vk::BufferCopy],
        prefer_transfer: bool,
    ) -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        self.cleanup_pending_submissions_amortized()?;
        let total_bytes = regions.iter().try_fold(0usize, |acc, region| {
            acc.checked_add(region.size as usize)
                .ok_or_else(|| Error::msg("vulkan copy batch byte count overflow"))
        })?;
        let use_transfer = prefer_transfer && total_bytes >= Self::transfer_copy_min_bytes();
        let (queue, queue_family_index, queue_kind) = self.copy_queue_and_family(use_transfer);
        if queue_kind == SubmissionQueueKind::Compute {
            self.wait_for_transfer_dependencies()?;
        } else {
            self.flush_active_batch(SubmissionQueueKind::Compute, "transfer_copy_dependency")?;
            if !Self::submit_semaphores_enabled() {
                self.cleanup_pending_submissions_for_queue(SubmissionQueueKind::Compute, true)?;
            }
        }
        let (transfer_bytes_to_add, compute_bytes_to_add) = match queue_kind {
            SubmissionQueueKind::Transfer => (total_bytes, 0),
            SubmissionQueueKind::Compute => (0, total_bytes),
        };
        self.ensure_active_batch_capacity(
            queue_kind,
            queue_family_index,
            0,
            1,
            0,
            0,
            transfer_bytes_to_add,
            compute_bytes_to_add,
        )?;
        {
            let mut slot = self
                .active_batch_slot(queue_kind)
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let batch = slot
                .as_mut()
                .ok_or_else(|| Error::msg("vulkan active batch missing after ensure"))?;
            unsafe {
                self.inner.device.cmd_copy_buffer(
                    batch.resources.command_buffer,
                    src.buffer,
                    dst.buffer,
                    regions,
                );
            }
            if queue_kind == SubmissionQueueKind::Compute {
                self.cmd_batch_memory_barrier(batch.resources.command_buffer);
            }
            batch.copy_count += 1;
            batch.transfer_bytes += transfer_bytes_to_add;
            batch.compute_bytes += compute_bytes_to_add;
            // Copies record these buffers into the command buffer just like a
            // dispatch. Keep them strongly retained until the submission
            // retires (staging buffers must not return to the upload pool while
            // a recorded copy may still read them).
            if !src.is_staging {
                batch.bound_buffers.insert(src.buffer, ());
            }
            if !dst.is_staging {
                batch.bound_buffers.insert(dst.buffer, ());
            }
            src.mark_used(queue_kind, batch.seq);
            dst.mark_used(queue_kind, batch.seq);
            if src.is_staging {
                batch.copy_retained.push(src.clone());
            }
            if dst.is_staging {
                batch.copy_retained.push(dst.clone());
            }
            if Self::retain_all_buffers() {
                batch.copy_retained.push(src.clone());
                batch.copy_retained.push(dst.clone());
            }
        }
        let _ = queue;
        Ok(())
    }

    fn submit_copy_region_and_track(
        &self,
        src: &Arc<VulkanBuffer>,
        dst: &Arc<VulkanBuffer>,
        src_offset: usize,
        dst_offset: usize,
        size: usize,
        prefer_transfer: bool,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        let region = vk::BufferCopy::default()
            .src_offset(src_offset as u64)
            .dst_offset(dst_offset as u64)
            .size(size as u64);
        self.submit_copy_regions_and_track(src, dst, std::slice::from_ref(&region), prefer_transfer)
    }

    fn submit_copy_and_track(
        &self,
        src: &Arc<VulkanBuffer>,
        dst: &Arc<VulkanBuffer>,
        size: usize,
        prefer_transfer: bool,
    ) -> Result<()> {
        self.submit_copy_region_and_track(src, dst, 0, 0, size, prefer_transfer)
    }

    /// Record a whole-buffer `vkCmdFillBuffer(0)` into the active copy batch.
    /// Mirrors `submit_copy_regions_and_track` but moves no host bytes, so the
    /// byte-budget counters are left untouched. Used by `zeros_impl` instead of
    /// uploading a zero slab through staging, which cost a full host memcpy
    /// plus a PCIe copy per zeroed tensor.
    fn submit_fill_zero_and_track(&self, dst: &Arc<VulkanBuffer>) -> Result<()> {
        self.cleanup_pending_submissions_amortized()?;
        let use_transfer = dst.size >= Self::transfer_copy_min_bytes();
        let (queue, queue_family_index, queue_kind) = self.copy_queue_and_family(use_transfer);
        if queue_kind == SubmissionQueueKind::Compute {
            self.wait_for_transfer_dependencies()?;
        } else {
            self.flush_active_batch(SubmissionQueueKind::Compute, "transfer_fill_dependency")?;
            if !Self::submit_semaphores_enabled() {
                self.cleanup_pending_submissions_for_queue(SubmissionQueueKind::Compute, true)?;
            }
        }
        self.ensure_active_batch_capacity(queue_kind, queue_family_index, 0, 1, 0, 0, 0, 0)?;
        {
            let mut slot = self
                .active_batch_slot(queue_kind)
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            let batch = slot
                .as_mut()
                .ok_or_else(|| Error::msg("vulkan active batch missing after ensure"))?;
            unsafe {
                self.inner.device.cmd_fill_buffer(
                    batch.resources.command_buffer,
                    dst.buffer,
                    0,
                    vk::WHOLE_SIZE,
                    0,
                );
            }
            if queue_kind == SubmissionQueueKind::Compute {
                self.cmd_batch_memory_barrier(batch.resources.command_buffer);
            }
            batch.copy_count += 1;
            if !dst.is_staging {
                batch.bound_buffers.insert(dst.buffer, ());
            }
            dst.mark_used(queue_kind, batch.seq);
            if dst.is_staging {
                batch.copy_retained.push(dst.clone());
            }
            if Self::retain_all_buffers() {
                batch.copy_retained.push(dst.clone());
            }
        }
        let _ = queue;
        Ok(())
    }

    fn write_buffer(&self, buffer: &Arc<VulkanBuffer>, bytes: &[u8]) -> Result<()> {
        let _upload_span = trace_span!(
            "vulkan.upload",
            requested_bytes = bytes.len(),
            buffer_bytes = buffer.size
        )
        .entered();
        if bytes.len() > buffer.size {
            crate::bail!("vulkan write larger than buffer")
        }
        // Copy only the bytes the caller actually owns, not the buffer's full
        // capacity: a recycle-pool hit can return a larger buffer, and copying
        // the whole capacity made small uploads look large enough to be routed
        // to the transfer queue (each later dispatch then waited on their
        // fences) and doubled the host->device traffic.
        let len = bytes.len();
        if len == 0 {
            return Ok(());
        }
        let staging = cpu_phase!("upload_staging", self.create_upload_staging_buffer(len))?;
        cpu_phase!(
            "upload_map",
            self.map_write_host_buffer(staging.as_ref(), bytes)
        )?;
        cpu_phase!(
            "upload_copy",
            self.submit_copy_and_track(&staging, buffer, len, true)
        )?;
        Ok(())
    }

    fn read_buffer(&self, buffer: &Arc<VulkanBuffer>, byte_len: usize) -> Result<Vec<u8>> {
        if byte_len > buffer.size {
            crate::bail!(
                "vulkan read larger than buffer: requested {byte_len} bytes, buffer holds {}",
                buffer.size
            )
        }
        if readback_trace_enabled() {
            eprintln!(
                "[vk-readback] size={} requested={} bytes\n{}",
                buffer.size,
                byte_len,
                std::backtrace::Backtrace::force_capture()
            );
        }
        let _readback_span = trace_span!(
            "vulkan.readback",
            buffer_bytes = buffer.size,
            requested_bytes = byte_len
        )
        .entered();
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        // No pre-copy drain: the readback copy is recorded after every command
        // that may have written the source, and `submit_copy_and_track` already
        // orders the copy against the other queue when it crosses queues. The
        // previous unconditional `cleanup_pending_submissions(true)` here cost
        // a full WDDM quantum per readback (measured 55 readbacks x ~32 ms on
        // pi3x) without changing the data the copy sees.
        // Copy only the caller's logical byte length, not the buffer's full
        // capacity: a recycle-pool hit can return a larger buffer, and copying
        // the capacity made small readbacks look large enough to route to the
        // transfer queue and leaked stale tail bytes into the returned Vec.
        let staging = self.create_readback_staging_buffer(byte_len)?;
        self.submit_copy_and_track(buffer, &staging, byte_len, true)?;
        // The copy may have been routed to either queue by the transfer size
        // gate; flush both so the staging buffer is current for the readback.
        cpu_phase!("readback_post_wait", {
            cpu_phase!(
                "readback_flush",
                self.flush_all_active_batches("read_buffer_after_copy_record")?
            );
            let pending_before = self
                .inner
                .pending_submissions
                .lock()
                .map(|pending| pending.len())
                .unwrap_or(usize::MAX);
            let wait_started = std::time::Instant::now();
            cpu_phase!("readback_fence", self.cleanup_pending_submissions(true))?;
            if readback_trace_enabled() {
                eprintln!(
                    "[vk-readback] size={} requested={} pending_before={} wait_ms={:.1}",
                    buffer.size,
                    byte_len,
                    pending_before,
                    wait_started.elapsed().as_secs_f64() * 1e3
                );
            }
            Ok::<(), Error>(())
        })?;
        self.map_read_host_buffer(staging.as_ref(), byte_len)
    }

    fn run_compute(
        &self,
        spirv: &[u32],
        bindings: &[VulkanBinding<'_>],
        push_constants: Option<&[u8]>,
        workgroups: u32,
    ) -> Result<()> {
        self.run_compute_3d(spirv, bindings, push_constants, (workgroups, 1, 1))
    }

    fn run_compute_3d(
        &self,
        spirv: &[u32],
        bindings: &[VulkanBinding<'_>],
        push_constants: Option<&[u8]>,
        workgroups: (u32, u32, u32),
    ) -> Result<()> {
        self.run_compute_specialized_with_options(
            spirv,
            bindings,
            push_constants,
            workgroups,
            None,
            false,
            None,
        )
    }

    fn run_compute_specialized(
        &self,
        spirv: &[u32],
        bindings: &[VulkanBinding<'_>],
        push_constants: Option<&[u8]>,
        workgroups: (u32, u32, u32),
        specialization_u32: Option<&[(u32, u32)]>,
    ) -> Result<()> {
        self.run_compute_specialized_with_options(
            spirv,
            bindings,
            push_constants,
            workgroups,
            specialization_u32,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compute_specialized_with_options(
        &self,
        spirv: &[u32],
        bindings: &[VulkanBinding<'_>],
        push_constants: Option<&[u8]>,
        workgroups: (u32, u32, u32),
        specialization_u32: Option<&[(u32, u32)]>,
        require_full_subgroups: bool,
        required_subgroup_size: Option<u32>,
    ) -> Result<()> {
        cpu_phase!("dispatch_total", {
            unsafe {
                self.run_compute_with_shader(
                    spirv,
                    bindings,
                    push_constants,
                    workgroups,
                    specialization_u32,
                    require_full_subgroups,
                    required_subgroup_size,
                )?
            }
        });
        // Profiling mode serializes execution: same-queue submissions may run
        // concurrently (no implicit cross-submission ordering), which makes
        // in-stream timestamp windows meaningless. One batch per dispatch plus
        // a fence wait per dispatch gives exact per-kernel GPU times at the
        // cost of batching/pipelining benefits. (Must run outside
        // `run_compute_with_shader`: the active-batch slot lock is held there.)
        if self.inner.gpu_profile.is_some() {
            self.flush_active_batch(SubmissionQueueKind::Compute, "gpu_profile_serialize")?;
            self.cleanup_pending_submissions_for_queue(SubmissionQueueKind::Compute, true)?;
        }
        Ok(())
    }

    /// Destroy evicted pipelines once no active batch or pending submission
    /// holds an `Arc` to them (the retired list is then their last owner).
    fn reap_retired_pipelines(&self) {
        let destroy = {
            let mut cache = match self.inner.pipeline_cache.lock() {
                Ok(cache) => cache,
                Err(poisoned) => poisoned.into_inner(),
            };
            if cache.retired.is_empty() {
                return;
            }
            let mut keep = Vec::new();
            let mut destroy = Vec::new();
            for cached in cache.retired.drain(..) {
                if Arc::strong_count(&cached) == 1 {
                    destroy.push(cached);
                } else {
                    keep.push(cached);
                }
            }
            cache.retired = keep;
            destroy
        };
        for cached in destroy {
            unsafe {
                self.inner.device.destroy_pipeline(cached.pipeline, None);
                self.inner
                    .device
                    .destroy_pipeline_layout(cached.pipeline_layout, None);
                self.inner
                    .device
                    .destroy_descriptor_set_layout(cached.descriptor_set_layout, None);
                self.inner.device.destroy_shader_module(cached.shader, None);
            }
        }
    }

    /// Allocate one descriptor set for `layout` from the active batch's
    /// descriptor pool, caching any extra sets allocated in the chunk.
    fn allocate_batch_descriptor_set(
        &self,
        batch: &mut VulkanActiveBatch,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet> {
        if let Some(cached_sets) = batch.cached_descriptor_sets.get_mut(&layout) {
            if let Some(descriptor_set) = cached_sets.pop() {
                return Ok(descriptor_set);
            }
        }
        let remaining_capacity = Self::max_allocated_descriptor_sets_per_batch()
            .saturating_sub(batch.allocated_descriptor_set_count);
        if remaining_capacity == 0 {
            crate::bail!("vulkan descriptor set cache exhausted inside active batch")
        }
        let alloc_count = remaining_capacity.min(Self::DESCRIPTOR_SET_ALLOC_CHUNK) as usize;
        let set_layouts = SmallVec::<[vk::DescriptorSetLayout; 8]>::from_elem(layout, alloc_count);
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(batch.resources.descriptor_pool)
            .set_layouts(&set_layouts);
        let mut descriptor_sets =
            unsafe { self.inner.device.allocate_descriptor_sets(&set_alloc_info) }
                .map_err(Error::wrap)?;
        batch.allocated_descriptor_set_count += alloc_count as u32;
        let descriptor_set = descriptor_sets
            .pop()
            .ok_or_else(|| Error::msg("vulkan descriptor allocation returned no sets"))?;
        if !descriptor_sets.is_empty() {
            batch
                .cached_descriptor_sets
                .entry(layout)
                .or_default()
                .extend(descriptor_sets);
        }
        Ok(descriptor_set)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_compute_with_shader(
        &self,
        spirv: &[u32],
        bindings: &[VulkanBinding<'_>],
        push_constants: Option<&[u8]>,
        workgroups: (u32, u32, u32),
        specialization_u32: Option<&[(u32, u32)]>,
        require_full_subgroups: bool,
        required_subgroup_size: Option<u32>,
    ) -> Result<()> {
        let push_constants_len = push_constants.map(|bytes| bytes.len() as u32).unwrap_or(0);
        if push_constants_len > self.inner.max_push_constants_size {
            crate::bail!(
                "vulkan push constants too large: {} > {}",
                push_constants_len,
                self.inner.max_push_constants_size
            );
        }
        let _dispatch_span = trace_span!(
            "vulkan.dispatch",
            bindings = bindings.len(),
            push_constants = push_constants_len,
            wg_x = workgroups.0,
            wg_y = workgroups.1,
            wg_z = workgroups.2
        )
        .entered();
        cpu_phase!("transfer_deps", self.wait_for_transfer_dependencies()?);
        cpu_phase!(
            "cleanup_amortized",
            self.cleanup_pending_submissions_amortized()?
        );
        let binding_signature = bindings
            .iter()
            .map(|binding| binding.descriptor_type().as_raw() as u32)
            .collect::<SmallVec<[u32; 8]>>();
        let cache_key = VulkanPipelineCacheKey {
            shader_hash: hash_spirv_words(spirv),
            shader_len_words: spirv.len(),
            binding_signature,
            push_constant_len: push_constants_len,
            specialization_u32: specialization_u32
                .map(|specs| {
                    specs
                        .iter()
                        .copied()
                        .collect::<SmallVec<[(u32, u32); 16]>>()
                })
                .unwrap_or_default(),
            require_full_subgroups,
            required_subgroup_size,
        };
        let (cached, pipeline_cache_hit) = cpu_phase!("pipeline_lookup", {
            let _lookup_span = trace_span!(
                "vulkan.pipeline.lookup",
                shader_words = spirv.len(),
                bindings = bindings.len(),
                push_constants = push_constants_len
            )
            .entered();
            let mut cache = self
                .inner
                .pipeline_cache
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            if let Some(cached) = cache.get(&cache_key) {
                (cached.clone(), true)
            } else {
                let _create_span = trace_span!(
                    "vulkan.pipeline.create",
                    shader_words = spirv.len(),
                    bindings = bindings.len(),
                    push_constants = push_constants_len
                )
                .entered();
                let shader_info = vk::ShaderModuleCreateInfo::default().code(spirv);
                let shader = self
                    .inner
                    .device
                    .create_shader_module(&shader_info, None)
                    .map_err(Error::wrap)?;
                let mut create_guard = VulkanPipelineCreateGuard::new(&self.inner.device);
                create_guard.shader = Some(shader);
                let layout_bindings = bindings
                    .iter()
                    .enumerate()
                    .map(|(binding, entry)| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(binding as u32)
                            .descriptor_type(entry.descriptor_type())
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    })
                    .collect::<SmallVec<[vk::DescriptorSetLayoutBinding; 8]>>();
                let set_layout_info =
                    vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
                let descriptor_set_layout = self
                    .inner
                    .device
                    .create_descriptor_set_layout(&set_layout_info, None)
                    .map_err(Error::wrap)?;
                create_guard.descriptor_set_layout = Some(descriptor_set_layout);
                let push_constant_ranges = push_constants
                    .map(|bytes| {
                        SmallVec::<[vk::PushConstantRange; 1]>::from_buf([
                            vk::PushConstantRange::default()
                                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                                .offset(0)
                                .size(bytes.len() as u32),
                        ])
                    })
                    .unwrap_or_default();
                let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&descriptor_set_layout))
                    .push_constant_ranges(&push_constant_ranges);
                let pipeline_layout = self
                    .inner
                    .device
                    .create_pipeline_layout(&pipeline_layout_info, None)
                    .map_err(Error::wrap)?;
                create_guard.pipeline_layout = Some(pipeline_layout);
                let entry = CString::new("main").map_err(Error::wrap)?;
                let mut spec_entries = SmallVec::<[vk::SpecializationMapEntry; 8]>::new();
                let mut spec_data = SmallVec::<[u8; 32]>::new();
                let spec_info;
                let mut stage_flags = vk::PipelineShaderStageCreateFlags::empty();
                if require_full_subgroups && self.inner.compute_full_subgroups {
                    stage_flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS_EXT;
                }
                let mut stage = vk::PipelineShaderStageCreateInfo::default()
                    .flags(stage_flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(shader)
                    .name(&entry);
                if let Some(specialization_u32) = specialization_u32 {
                    for (idx, &(constant_id, value)) in specialization_u32.iter().enumerate() {
                        spec_entries.push(
                            vk::SpecializationMapEntry::default()
                                .constant_id(constant_id)
                                .offset((idx * std::mem::size_of::<u32>()) as u32)
                                .size(std::mem::size_of::<u32>()),
                        );
                        spec_data.extend_from_slice(&value.to_ne_bytes());
                    }
                    spec_info = vk::SpecializationInfo::default()
                        .map_entries(&spec_entries)
                        .data(&spec_data);
                    stage = stage.specialization_info(&spec_info);
                }
                let mut required_subgroup_info;
                if let Some(required_subgroup_size) = required_subgroup_size {
                    if self.inner.subgroup_size_control
                        && self.inner.subgroup_min_size <= required_subgroup_size
                        && required_subgroup_size <= self.inner.subgroup_max_size
                    {
                        required_subgroup_info =
                            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT::default()
                                .required_subgroup_size(required_subgroup_size);
                        stage = stage.push_next(&mut required_subgroup_info);
                    }
                }
                let pipeline_info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pipeline_layout);
                let pipelines = self
                    .inner
                    .device
                    .create_compute_pipelines(
                        self.inner.driver_pipeline_cache,
                        &[pipeline_info],
                        None,
                    )
                    .map_err(|(_, e)| Error::wrap(e))?;
                create_guard.pipeline = Some(pipelines[0]);
                let cached = Arc::new(VulkanCachedPipeline {
                    shader: create_guard
                        .shader
                        .take()
                        .expect("shader module created above"),
                    pipeline: create_guard
                        .pipeline
                        .take()
                        .expect("compute pipeline created above"),
                    pipeline_layout: create_guard
                        .pipeline_layout
                        .take()
                        .expect("pipeline layout created above"),
                    descriptor_set_layout: create_guard
                        .descriptor_set_layout
                        .take()
                        .expect("descriptor set layout created above"),
                    spirv_name: candle_vulkan_kernels::name_of(spirv),
                });
                drop(create_guard);
                cache.insert(cache_key, cached.clone(), max_cached_pipelines());
                (cached, false)
            }
        });

        let mut storage_count = 0;
        for binding in bindings {
            match binding {
                VulkanBinding::Storage(_) => storage_count += 1,
            }
        }
        if storage_count > Self::SUBMISSION_DESCRIPTOR_CAPACITY {
            crate::bail!(
                "vulkan descriptor requirement {} exceeds submission capacity {}",
                storage_count,
                Self::SUBMISSION_DESCRIPTOR_CAPACITY
            );
        }
        // Bytes this dispatch adds to the batch's resident set. Bindings the
        // batch already holds (weights reused by every dispatch, the previous
        // op's output) are not counted again; see `bound_buffers`.
        let compute_bytes = {
            let slot = self
                .active_batch_slot(SubmissionQueueKind::Compute)
                .lock()
                .map_err(|e| Error::wrap(e.to_string()))?;
            Self::new_batch_compute_bytes(slot.as_ref(), &bindings)?
        };
        cpu_phase!(
            "batch_capacity",
            self.ensure_active_batch_capacity(
                SubmissionQueueKind::Compute,
                self.inner.queue_family_index,
                1,
                0,
                1,
                storage_count,
                0,
                compute_bytes,
            )?
        );
        let mut slot = self
            .active_batch_slot(SubmissionQueueKind::Compute)
            .lock()
            .map_err(|e| Error::wrap(e.to_string()))?;
        let batch = slot
            .as_mut()
            .ok_or_else(|| Error::msg("vulkan compute batch missing after ensure"))?;
        let descriptor_set = cpu_phase!("descriptor_set", {
            let descriptor_set =
                self.allocate_batch_descriptor_set(batch, cached.descriptor_set_layout)?;
            let buffer_infos = bindings
                .iter()
                .map(|binding| {
                    let buffer = binding.buffer();
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer.buffer)
                        .offset(0)
                        .range(buffer.size as u64)
                })
                .collect::<SmallVec<[vk::DescriptorBufferInfo; 8]>>();
            let writes = bindings
                .iter()
                .enumerate()
                .map(|(binding, entry)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(binding as u32)
                        .descriptor_type(entry.descriptor_type())
                        .buffer_info(std::slice::from_ref(&buffer_infos[binding]))
                })
                .collect::<SmallVec<[vk::WriteDescriptorSet<'_>; 8]>>();
            self.inner.device.update_descriptor_sets(&writes, &[]);
            descriptor_set
        });
        let command_buffer = batch.resources.command_buffer;
        cpu_phase!("cmd_record", {
            self.inner.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                cached.pipeline,
            );
            self.inner.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                cached.pipeline_layout,
                0,
                std::slice::from_ref(&descriptor_set),
                &[],
            );
            if let Some(bytes) = push_constants {
                self.inner.device.cmd_push_constants(
                    command_buffer,
                    cached.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes,
                );
            }
            // Profiler window: BOTTOM_OF_PIPE (before dispatch) to BOTTOM_OF_PIPE
            // (after dispatch). BOTTOM is synchronized by the inter-dispatch memory
            // barrier, so windows are strictly sequential and the per-kernel sums
            // stay below wall time; the barrier wait between dispatches lands at
            // the start of the following dispatch's window.
            let profile_start_index = batch.profile_names.len() as u32;
            let profiler = self.inner.gpu_profile.as_ref().filter(|_| {
                // Query pool slots are bounded by MAX_BATCH_DISPATCHES; a defensive
                // guard keeps the timestamp writes in range even if that limit and
                // GPU_PROFILE_QUERIES_PER_BATCH ever diverge.
                2 * profile_start_index + 1 < GPU_PROFILE_QUERIES_PER_BATCH
            });
            if let Some(profiler) = profiler {
                unsafe {
                    self.inner.device.cmd_write_timestamp(
                        command_buffer,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        profiler.query_pool,
                        batch.profile_slot * GPU_PROFILE_QUERIES_PER_BATCH
                            + 2 * profile_start_index,
                    );
                }
            }
            self.inner.device.cmd_dispatch(
                command_buffer,
                workgroups.0,
                workgroups.1,
                workgroups.2,
            );
            if let Some(profiler) = profiler {
                unsafe {
                    self.inner.device.cmd_write_timestamp(
                        command_buffer,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        profiler.query_pool,
                        batch.profile_slot * GPU_PROFILE_QUERIES_PER_BATCH
                            + 2 * profile_start_index
                            + 1,
                    );
                }
            }
            self.cmd_batch_memory_barrier(command_buffer);
        });
        batch.dispatch_count += 1;
        batch.retained_pipelines.push(cached.clone());
        if self.inner.gpu_profile.is_some() {
            batch.profile_names.push(cached.spirv_name);
        }
        batch.descriptor_set_count += 1;
        batch.storage_descriptor_count += storage_count;
        for binding in bindings {
            let buffer = binding.buffer();
            if batch.bound_buffers.insert(buffer.buffer, ()).is_none()
                && buffer.alloc_seq >= batch.start_alloc_seq
            {
                batch.compute_bytes += buffer.size;
            }
            buffer.mark_used(SubmissionQueueKind::Compute, batch.seq);
        }
        if Self::retain_all_buffers() {
            for binding in bindings {
                batch.copy_retained.push(binding.strong().clone());
            }
        }
        let _ = pipeline_cache_hit;
        Ok(())
    }
}

enum VulkanBinding<'a> {
    Storage(&'a Arc<VulkanBuffer>),
}

impl VulkanBinding<'_> {
    fn buffer(&self) -> &VulkanBuffer {
        match self {
            Self::Storage(buffer) => buffer.as_ref(),
        }
    }

    fn strong(&self) -> &Arc<VulkanBuffer> {
        match self {
            Self::Storage(buffer) => buffer,
        }
    }

    fn descriptor_type(&self) -> vk::DescriptorType {
        match self {
            Self::Storage(_) => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

/// Split 32-bit element offsets into the legacy packed `misalign_offsets`
/// word (src low 16 bits, rhs low 8 bits, dst low 8 bits) and the extension
/// words that carry the remaining high bits.
fn split_binary_offsets(src: usize, rhs: usize, dst: usize) -> Result<(u32, u32, u32, u32)> {
    let src: u32 = src.try_into()?;
    let rhs: u32 = rhs.try_into()?;
    let dst: u32 = dst.try_into()?;
    Ok((
        ((src & 0xFFFF) << 16) | ((rhs & 0xFF) << 8) | (dst & 0xFF),
        src >> 16,
        rhs >> 8,
        dst >> 8,
    ))
}

/// Split 32-bit src/dst element offsets for the unary push-constant layout
/// (`misalign_offsets` carries low 16 bits of each; ext words carry the rest).
fn split_unary_offsets(src: usize, dst: usize) -> (u32, u32, u32) {
    let src = src as u32;
    let dst = dst as u32;
    (
        ((src & 0xFFFF) << 16) | (dst & 0xFFFF),
        src >> 16,
        dst >> 16,
    )
}

fn dims4_ggml(layout: &Layout) -> Result<([u32; 4], [u32; 4])> {
    if layout.dims().len() > 4 {
        crate::bail!("vulkan backend supports up to rank-4 tensors for this op")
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

/// Largest element index a rank<=4 layout can address through the shader's
/// explicit stride/offset arithmetic (`start_offset + sum(i_d * stride_d)`).
/// Returns `None` when any dimension, stride, offset or reachable index does
/// not fit the 32-bit element-offset fields of `GgmlBinaryParams`.
fn layout_fits_u32_element_index(layout: &Layout) -> bool {
    let Ok(start) = u32::try_from(layout.start_offset()) else {
        return false;
    };
    let mut max_offset = start as u128;
    for (&dim, &stride) in layout.dims().iter().zip(layout.stride()) {
        if dim > 1 {
            if u32::try_from(stride).is_err() {
                return false;
            }
            let Some(term) = (dim as u128 - 1).checked_mul(stride as u128) else {
                return false;
            };
            let Some(next) = max_offset.checked_add(term) else {
                return false;
            };
            max_offset = next;
        }
    }
    max_offset <= u32::MAX as u128
}

/// Push-constant parameters for a direct strided/broadcast rank<=4 binary
/// dispatch. The ggml binary shaders walk src0 with explicit `nb0x` strides
/// and src1 with `fastmod(coord, ne1x)` broadcast repeats, so they can read
/// arbitrary zero-stride/broadcast views as long as both operands have the
/// output shape and the 32-bit index/offset fields cannot overflow. Returns
/// `None` for any layout/shape/offset case that must use the materialization
/// fallback.
fn direct_binary_params(lhs_layout: &Layout, rhs_layout: &Layout) -> Option<GgmlBinaryParams> {
    if lhs_layout.shape() != rhs_layout.shape() {
        return None;
    }
    let count = lhs_layout.shape().elem_count();
    if count == 0 || lhs_layout.dims().len() > 4 {
        return None;
    }
    let ne = u32::try_from(count).ok()?;
    if !layout_fits_u32_element_index(lhs_layout)
        || !layout_fits_u32_element_index(rhs_layout)
    {
        return None;
    }
    let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout).ok()?;
    let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout).ok()?;
    let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
        split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0).ok()?;
    Some(GgmlBinaryParams {
        ne,
        ne00: lhs_dims[0],
        ne01: lhs_dims[1],
        ne02: lhs_dims[2],
        ne03: lhs_dims[3],
        nb00: lhs_strides[0],
        nb01: lhs_strides[1],
        nb02: lhs_strides[2],
        nb03: lhs_strides[3],
        ne10: rhs_dims[0],
        ne11: rhs_dims[1],
        ne12: rhs_dims[2],
        ne13: rhs_dims[3],
        nb10: rhs_strides[0],
        nb11: rhs_strides[1],
        nb12: rhs_strides[2],
        nb13: rhs_strides[3],
        ne20: lhs_dims[0],
        ne21: lhs_dims[1],
        ne22: lhs_dims[2],
        ne23: lhs_dims[3],
        nb20: 1,
        nb21: lhs_dims[0],
        nb22: lhs_dims[0] * lhs_dims[1],
        nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
        misalign_offsets,
        aoffset_ext,
        boffset_ext,
        doffset_ext,
        param1: 0.0,
        param2: 0.0,
        param3: 0,
    })
}

fn contiguous_strides_ggml(dims: [u32; 4]) -> [u32; 4] {
    [1, dims[0], dims[0] * dims[1], dims[0] * dims[1] * dims[2]]
}

fn vulkan_spirv_available(name: &str) -> bool {
    candle_vulkan_kernels::spirv(name).is_some()
}

fn vulkan_rope_spirv_name(dtype: DType, mode: u32) -> Option<&'static str> {
    let neox = (mode & 2) != 0;
    match (dtype, neox) {
        (DType::BF16, true) if vulkan_spirv_available("rope_neox_bf16") => Some("rope_neox_bf16"),
        (DType::BF16, false) if vulkan_spirv_available("rope_norm_bf16") => Some("rope_norm_bf16"),
        (DType::F32, true) => Some("rope_neox_f32"),
        (DType::F32, false) => Some("rope_norm_f32"),
        (DType::F16, true) => Some("rope_neox_f16"),
        (DType::F16, false) => Some("rope_norm_f16"),
        _ => None,
    }
}

fn ggml_linear_workgroups(count: usize) -> Result<(u32, u32, u32)> {
    let count: u32 = count.try_into()?;
    Ok(if count > 262_144 {
        (1, 512, count.div_ceil(262_144))
    } else if count > 512 {
        (1, count.div_ceil(512), 1)
    } else {
        (1, 1, 1)
    })
}

fn next_power_of_two_u32(value: usize, op: &'static str) -> Result<u32> {
    value
        .checked_next_power_of_two()
        .ok_or_else(|| Error::Msg(format!("vulkan backend op {op} dimension overflow")).bt())?
        .try_into()
        .map_err(Error::wrap)
}

fn floor_log2_u32(value: u32) -> u32 {
    u32::BITS - 1 - value.leading_zeros()
}

/// CPU-parity nearest source indices for one upsampled axis (f64 math, like
/// `cpu_backend::UpsampleNearest*`).
fn nearest_src_indices(in_size: usize, out_size: usize) -> Vec<f32> {
    let scale = in_size as f64 / out_size as f64;
    (0..out_size)
        .map(|i| usize::min(in_size - 1, (i as f64 * scale) as usize) as f32)
        .collect()
}

/// CPU-parity bilinear (idx0, idx1, weight) axis table. f64 math mirrors
/// `cpu_backend::UpsampleBilinear2D`; the weight is clamped in f64 then
/// rounded to f32 once.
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

fn fastdiv_values(d: u32) -> (u32, u32) {
    let d = d.max(1);
    let mut l = 0u32;
    while l < 32 && (1u32 << l) < d {
        l += 1;
    }
    let mp = (((1u64 << 32) * ((1u64 << l) - u64::from(d))) / u64::from(d) + 1) as u32;
    (mp, l)
}

#[derive(Clone, Copy)]
enum VulkanUnaryKind {
    Head,
    Generic,
}

fn unary_spirv(op: &str, dtype: DType) -> Result<(&'static [u32], VulkanUnaryKind)> {
    let suffix = match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => return Err(Error::UnsupportedDTypeForOp(dtype, "vulkan unary").bt()),
    };
    let stem: &'static str = match op {
        "abs" => "abs",
        "ceil" => "ceil",
        "cos" if dtype == DType::F32 => "cos",
        "exp" => "exp",
        "floor" => "floor",
        "gelu" => "gelu",
        "gelu_erf" => "gelu_erf",
        "erf" => "erf",
        "recip" => "recip",
        "gelu_quick" => "gelu_quick",
        "hardsigmoid" => "hardsigmoid",
        "hardswish" => "hardswish",
        "log" => "log",
        "neg" => "neg",
        "relu" => "relu",
        "round" => "round",
        "sign" => "sgn",
        "sigmoid" => "sigmoid",
        "silu" => "silu",
        "sin" if dtype == DType::F32 => "sin",
        "sqr" if dtype == DType::F32 => "sqr",
        // sqrt has native f16/bf16 variants; the rest stay f32-only for now.
        "sqrt" => "sqrt",
        "tanh" => "tanh",
        _ => return Err(unsupported("unary")),
    };
    let name = cached_shader_name(stem, "_", suffix);
    let kind = match op {
        "cos" | "erf" | "log" | "recip" | "sin" | "sqr" | "sqrt" => VulkanUnaryKind::Generic,
        _ => VulkanUnaryKind::Head,
    };
    let spirv = candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
    Ok((spirv, kind))
}

fn binary_spirv(op: &str, dtype: DType) -> Result<&'static [u32]> {
    let suffix = match dtype {
        DType::F32 => "f32_f32_f32",
        DType::F16 => "f16_f16_f16",
        DType::BF16 => "bf16_bf16_bf16",
        DType::U8 | DType::U32 | DType::I32 | DType::I64 => {
            // One opcode-switched Candle-owned shader per integer dtype.
            let name = match dtype {
                DType::U8 => "binary_int_u8",
                DType::U32 => "binary_int_u32",
                DType::I32 => "binary_int_i32",
                _ => "binary_int_i64",
            };
            binary_int_opcode(op)?;
            return candle_vulkan_kernels::spirv(name)
                .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt());
        }
        _ => return Err(Error::UnsupportedDTypeForOp(dtype, "vulkan binary").bt()),
    };
    let stem: &'static str = match op {
        "add" => "add",
        "div" => "div",
        "mul" => "mul",
        "sub" => "sub",
        _ => return Err(unsupported("binary")),
    };
    let name = cached_shader_name(stem, "_", suffix);
    candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())
}

/// Native elementwise maximum/minimum shaders (single-pass ternary select).
fn minmax_spirv(op: &'static str, dtype: DType) -> Result<&'static [u32]> {
    let suffix = match dtype {
        DType::F32 => "f32_f32_f32",
        DType::F16 => "f16_f16_f16",
        DType::BF16 => "bf16_bf16_bf16",
        _ => return Err(Error::UnsupportedDTypeForOp(dtype, "vulkan binary").bt()),
    };
    let stem: &'static str = match op {
        "maximum" => "maximum",
        "minimum" => "minimum",
        _ => return Err(unsupported("binary min/max")),
    };
    let name = cached_shader_name(stem, "_", suffix);
    candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())
}

fn binary_int_opcode(op: &str) -> Result<i32> {
    match op {
        "add" => Ok(0),
        "sub" => Ok(1),
        "mul" => Ok(2),
        "div" => Ok(3),
        "maximum" => Ok(4),
        "minimum" => Ok(5),
        _ => Err(unsupported("binary int")),
    }
}

/// Map a `UnaryOpT::NAME` to the opcode used by `unary_f64.comp`.
fn f64_unary_opcode(op: &str) -> Result<f32> {
    match op {
        "exp" => Ok(0.0),
        "log" => Ok(1.0),
        "sin" => Ok(2.0),
        "cos" => Ok(3.0),
        "abs" => Ok(4.0),
        "neg" => Ok(5.0),
        "recip" => Ok(6.0),
        "sqr" => Ok(7.0),
        "sqrt" => Ok(8.0),
        "gelu" => Ok(9.0),
        "gelu_erf" => Ok(10.0),
        "erf" => Ok(11.0),
        "relu" => Ok(12.0),
        "silu" => Ok(13.0),
        "tanh" => Ok(14.0),
        "floor" => Ok(15.0),
        "ceil" => Ok(16.0),
        "round" => Ok(17.0),
        "sign" => Ok(18.0),
        _ => Err(unsupported("f64 unary")),
    }
}

/// Selection rank for automatic Vulkan device choice (A28): discrete GPUs
/// first, then integrated, virtual, CPU, and unknown types last.
fn vulkan_device_type_rank(device_type: vk::PhysicalDeviceType) -> u8 {
    match device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 3,
        _ => 4,
    }
}

/// `CANDLE_VK_FAST_STRIDED_COPY=0` disables the B41 tiled transpose / row
/// copy fast paths (diagnostics and A/B timing); any other value keeps them on.
fn fast_strided_copy_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("CANDLE_VK_FAST_STRIDED_COPY")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0") | Some("false") | Some("off")
        )
    })
}

/// B41: SPIR-V module names for the fast non-contiguous copy kernels, keyed
/// by raw element width. Same-dtype copies are bit copies, so F32/U32/I32,
/// F16/BF16/I16, I64/F64 and U8 share one kernel per width.
fn fast_copy_spirv_names(dtype: DType) -> Option<(&'static str, &'static str)> {
    match dtype {
        DType::F32 | DType::U32 | DType::I32 => Some(("transpose_2d_u32", "copy_rows_u32")),
        DType::F16 | DType::BF16 | DType::I16 => Some(("transpose_2d_u16", "copy_rows_u16")),
        DType::I64 | DType::F64 => Some(("transpose_2d_u64", "copy_rows_u64")),
        DType::U8 => Some(("transpose_2d_u8", "copy_rows_u8")),
        _ => None,
    }
}

fn copy_spirv(src: DType, dst: DType) -> Result<&'static [u32]> {
    let name = match (src, dst) {
        (DType::F32, DType::F32) => "cpy_f32_f32",
        (DType::F8E4M3, DType::F32) => "convert_f8e4m3_f32",
        (DType::F32, DType::F8E4M3) => "convert_f32_f8e4m3",
        (DType::F8E4M3, DType::F16) => "convert_f8e4m3_f16",
        (DType::F16, DType::F8E4M3) => "convert_f16_f8e4m3",
        (DType::F32, DType::I32) => "convert_f32_i32",
        (DType::I32, DType::F32) => "cpy_i32_f32",
        (DType::U32, DType::F32) => "cpy_u32_f32",
        (DType::F32, DType::F16) => "cpy_f32_f16",
        (DType::F16, DType::F32) => "cpy_f16_f32",
        (DType::F16, DType::F16) => "cpy_f16_f16",
        (DType::F32, DType::F64) => "convert_f32_f64",
        (DType::F64, DType::F32) => "convert_f64_f32",
        (DType::F64, DType::F64) => "convert_f64_f64",
        // Candle-owned integer cast family; the copied ggml generator only
        // covers the float pairs above.
        (DType::U8, DType::U8) => "convert_u8_u8",
        (DType::U32, DType::U32) => "convert_u32_u32",
        (DType::I16, DType::I16) => "convert_i16_i16",
        (DType::F32, DType::I16) => "convert_f32_i16",
        (DType::I16, DType::F32) => "convert_i16_f32",
        (DType::I64, DType::I64) => "convert_i64_i64",
        (DType::F32, DType::U8) => "convert_f32_u8",
        (DType::F32, DType::U32) => "convert_f32_u32",
        (DType::F32, DType::I64) => "convert_f32_i64",
        (DType::F32, DType::BF16) => "convert_f32_bf16",
        (DType::F16, DType::U8) => "convert_f16_u8",
        (DType::F16, DType::U32) => "convert_f16_u32",
        (DType::F16, DType::I64) => "convert_f16_i64",
        (DType::F16, DType::BF16) => "convert_f16_bf16",
        (DType::BF16, DType::BF16) => "convert_bf16_bf16",
        (DType::BF16, DType::F32) => "convert_bf16_f32",
        (DType::BF16, DType::F16) => "convert_bf16_f16",
        (DType::U8, DType::F32) => "convert_u8_f32",
        (DType::U8, DType::F16) => "convert_u8_f16",
        (DType::U8, DType::U32) => "convert_u8_u32",
        (DType::U8, DType::I64) => "convert_u8_i64",
        (DType::U8, DType::BF16) => "convert_u8_bf16",
        (DType::U32, DType::F16) => "convert_u32_f16",
        (DType::U32, DType::U8) => "convert_u32_u8",
        (DType::U32, DType::I64) => "convert_u32_i64",
        (DType::U32, DType::BF16) => "convert_u32_bf16",
        (DType::I64, DType::F32) => "convert_i64_f32",
        (DType::I64, DType::F16) => "convert_i64_f16",
        (DType::I64, DType::U8) => "convert_i64_u8",
        (DType::I64, DType::U32) => "convert_i64_u32",
        (DType::I64, DType::BF16) => "convert_i64_bf16",
        (DType::I32, DType::I64) => "convert_i32_i64",
        (DType::I16, DType::I64) => "convert_i16_i64",
        (DType::I16, DType::U32) => "convert_i16_u32",
        (DType::I16, DType::U8) => "convert_i16_u8",
        (DType::I16, DType::I32) => "convert_i16_i32",
        (DType::I64, DType::I32) => "convert_i64_i32",
        (DType::I64, DType::I16) => "convert_i64_i16",
        _ => {
            return Err(Error::Msg(format!(
                "vulkan backend op to_dtype {src:?}->{dst:?} not implemented"
            ))
            .bt())
        }
    };
    candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())
}

fn raw_fill_spirv(dtype: DType) -> Result<&'static [u32]> {
    let name = match dtype {
        DType::U8 => "fill_raw_u8",
        DType::U32 => "fill_raw_u32",
        DType::I16 => "fill_raw_i16",
        DType::I32 => "fill_raw_i32",
        DType::I64 => "fill_raw_i64",
        DType::BF16 => "fill_raw_bf16",
        DType::F16 => "fill_raw_f16",
        DType::F32 => "fill_raw_f32",
        DType::F64 => "fill_raw_f64",
        DType::F8E4M3 => "fill_raw_f8e4m3",
        DType::F8E8M0 => "fill_raw_f8e8m0",
        dtype => return Err(Error::UnsupportedDTypeForOp(dtype, "vulkan const_set").bt()),
    };
    candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())
}

fn quantized_dequant_spirv(qdtype: GgmlDType) -> Result<&'static [u32]> {
    let name = match qdtype {
        GgmlDType::Q4_0 => "dequant_q4_0",
        GgmlDType::Q4_1 => "dequant_q4_1",
        GgmlDType::Q5_0 => "dequant_q5_0",
        GgmlDType::Q5_1 => "dequant_q5_1",
        GgmlDType::Q8_0 => "dequant_q8_0",
        GgmlDType::Q8K => "dequant_q8_k_f32",
        GgmlDType::Q2K => "dequant_q2_k",
        GgmlDType::Q3K => "dequant_q3_k",
        GgmlDType::Q4K => "dequant_q4_k",
        GgmlDType::Q5K => "dequant_q5_k",
        GgmlDType::Q6K => "dequant_q6_k",
        _ => return Err(unsupported("quantized dequantize")),
    };
    candle_vulkan_kernels::spirv(name)
        .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())
}

fn quantized_dequant_blocks_per_workgroup(qdtype: GgmlDType) -> Result<u32> {
    match qdtype {
        GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 => {
            Ok(4)
        }
        GgmlDType::Q8K => Ok(1),
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => {
            Ok(256)
        }
        _ => Err(unsupported("quantized dequantize")),
    }
}

fn cmp_opcode(op: CmpOp) -> i32 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

impl VulkanStorage {
    /// Number of elements stored in this buffer (elements, not bytes).
    pub fn count(&self) -> usize {
        self.count
    }

    /// Reject a storage owned by a different `VulkanDevice` before any foreign
    /// buffer handle is bound or a second device's `op_lock` is acquired.
    ///
    /// The tensor layer normally enforces `same_device`, but direct backend
    /// callers (for example `QMatMul::forward` for quantized Vulkan weights)
    /// can reach these methods with mismatched devices. Locking two devices in
    /// arbitrary order could deadlock, and foreign Vulkan handles are invalid
    /// anyway, so mismatch is always an error at this boundary.
    fn check_same_device(&self, other: &Self, op: &'static str) -> Result<()> {
        if self.device.same_device(&other.device) {
            Ok(())
        } else {
            Err(Error::DeviceMismatchBinaryOp {
                lhs: self.device.location(),
                rhs: other.device.location(),
                op,
            }
            .bt())
        }
    }

    pub(crate) fn quantized_dequantize_f32(
        &self,
        qdtype: GgmlDType,
        elem_count: usize,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if !elem_count.is_multiple_of(qdtype.block_size()) {
            crate::bail!(
                "vulkan quantized dequantize expects element count divisible by block size {}, got {elem_count}",
                qdtype.block_size()
            )
        }
        let flat_shape = Shape::from(elem_count);
        let flat_layout = Layout::contiguous(flat_shape.clone());
        match qdtype {
            // GGUF files store norm/bias tensors as raw float blobs under the
            // GGML dtype enum. These need no dequant math, only a device-side
            // reinterpret (and cast for f16/bf16), so keep them on the GPU
            // instead of routing through the CPU fallback.
            GgmlDType::F32 => {
                let dst = unsafe { self.device.alloc_uninit(&flat_shape, DType::F32)? };
                self.device.submit_copy_region_and_track(
                    &self.buffer,
                    &dst.buffer,
                    0,
                    0,
                    elem_count * DType::F32.size_in_bytes(),
                    false,
                )?;
                Ok(dst)
            }
            GgmlDType::F16 => {
                let dst_f16 = unsafe { self.device.alloc_uninit(&flat_shape, DType::F16)? };
                self.device.submit_copy_region_and_track(
                    &self.buffer,
                    &dst_f16.buffer,
                    0,
                    0,
                    elem_count * DType::F16.size_in_bytes(),
                    false,
                )?;
                dst_f16.to_dtype(&flat_layout, DType::F32)
            }
            GgmlDType::BF16 => {
                let dst_bf16 = unsafe { self.device.alloc_uninit(&flat_shape, DType::BF16)? };
                self.device.submit_copy_region_and_track(
                    &self.buffer,
                    &dst_bf16.buffer,
                    0,
                    0,
                    elem_count * DType::BF16.size_in_bytes(),
                    false,
                )?;
                dst_bf16.to_dtype(&flat_layout, DType::F32)
            }
            GgmlDType::Q8_1 => {
                let repacked = repack_q8_1_storage_to_q8_0(&self.device, self, elem_count)?;
                repacked.quantized_dequantize_f32(GgmlDType::Q8_0, elem_count)
            }
            GgmlDType::Q8K => {
                let dst = unsafe { self.device.alloc_uninit(&flat_shape, DType::F32)? };
                let spirv = quantized_dequant_spirv(qdtype)?;
                let params = VulkanDequantizeParams {
                    m: 0,
                    k: 0,
                    stride_a: 0,
                    stride_b: 0,
                    nel: elem_count.try_into()?,
                };
                let num_blocks = elem_count / qdtype.block_size();
                let blocks_per_workgroup = quantized_dequant_blocks_per_workgroup(qdtype)?;
                // Clamp to the device x limit; the dequant shaders grid-stride
                // over the remaining blocks.
                let workgroups = u32::try_from(num_blocks.div_ceil(blocks_per_workgroup as usize))?
                    .min(self.device.inner.max_workgroup_count_x.max(1));
                self.device.run_compute(
                    spirv,
                    &[
                        VulkanBinding::Storage(&self.buffer),
                        VulkanBinding::Storage(&dst.buffer),
                    ],
                    Some(any_as_bytes(&params)),
                    workgroups,
                )?;
                Ok(dst)
            }
            GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K => {
                let dst_f16 = unsafe { self.device.alloc_uninit(&flat_shape, DType::F16)? };
                let spirv = quantized_dequant_spirv(qdtype)?;
                let params = VulkanDequantizeParams {
                    m: 0,
                    k: 0,
                    stride_a: 0,
                    stride_b: 0,
                    nel: elem_count.try_into()?,
                };
                let num_blocks = elem_count / qdtype.block_size();
                let blocks_per_workgroup = quantized_dequant_blocks_per_workgroup(qdtype)?;
                // Clamp to the device x limit; the dequant shaders grid-stride
                // over the remaining blocks.
                let workgroups = u32::try_from(num_blocks.div_ceil(blocks_per_workgroup as usize))?
                    .min(self.device.inner.max_workgroup_count_x.max(1));
                self.device.run_compute(
                    spirv,
                    &[
                        VulkanBinding::Storage(&self.buffer),
                        VulkanBinding::Storage(&dst_f16.buffer),
                    ],
                    Some(any_as_bytes(&params)),
                    workgroups,
                )?;
                dst_f16.to_dtype(&flat_layout, DType::F32)
            }
        }
    }

    fn run_rank2_matmul_f32_via_batched_matvec(
        &self,
        rhs_t: &Self,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        let dst_shape = Shape::from(vec![1, m, n]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let bindings = [
            VulkanBinding::Storage(&rhs_t.buffer),
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let dmmv_workgroup = vulkan_dmmv_workgroup(&self.device, GgmlDType::F32, n, k, false);
        let spirv_name = vulkan_dmmv_shader_name(
            &self.device,
            GgmlDType::F32,
            "mul_mat_vec_f32_f32_f32",
            dmmv_workgroup,
        );
        let spirv = candle_vulkan_kernels::spirv(&spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let block_size = vulkan_dmmv_block_size(&self.device, GgmlDType::F32, dmmv_workgroup);
        let rows_per_group = 1u32;
        let use_dmmv_subgroups = vulkan_dmmv_use_subgroups(&self.device, GgmlDType::F32);
        let required_subgroup_size = if use_dmmv_subgroups {
            Some(vulkan_dmmv_subgroup_size(&self.device))
        } else {
            None
        };
        let workgroups = (n.div_ceil(rows_per_group as usize).try_into()?, 1, 1);
        let mut row_idx = 0usize;
        while row_idx < m {
            // Dense f32 Conv/MatMul traffic is dominated by host-side per-dispatch
            // overhead on the current Vulkan path. Processing more rows per dispatch
            // amortizes descriptor-set allocation and command recording without
            // changing shader semantics or quantized-path limits.
            let row_chunk = usize::min(VULKAN_DENSE_MUL_MAT_VEC_MAX_ROWS, m - row_idx);
            let spec = [
                (0, block_size),
                (1, rows_per_group),
                (2, row_chunk.try_into()?),
            ];
            let params = VulkanMatVecParams {
                ncols: k.try_into()?,
                stride_a: k.try_into()?,
                stride_b: k.try_into()?,
                stride_d: n.try_into()?,
                batch_stride_a: 0,
                batch_stride_b: k.try_into()?,
                batch_stride_d: n.try_into()?,
                fusion_flags: 0,
                base_work_group_y: row_idx.try_into()?,
                ne02: 1,
                ne12: 1,
                broadcast2: 1,
                broadcast3: 1,
            };
            self.device.run_compute_specialized_with_options(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                workgroups,
                Some(&spec),
                use_dmmv_subgroups,
                required_subgroup_size,
            )?;
            row_idx += row_chunk;
        }
        Ok(dst)
    }

    fn run_batched_matmul_f32_via_rank2_batches(
        &self,
        lhs_layout: &Layout,
        rhs_t: &Self,
        rhs_t_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        // Fast path: both operands are contiguous (possibly with a view offset)
        // per batch, so a SINGLE batched GEMV dispatch covers every batch with no
        // operand copies and no output copy. This is the common rank-4 contiguous
        // `(b1, b2, m, k)` case; the generic per-batch loop below is only a safety
        // net for genuinely intra-block-strided views.
        if m == 1
            && lhs_layout.is_contiguous()
            && rhs_t_layout.is_contiguous()
            && lhs_layout.start_offset() <= u32::MAX as usize
            && rhs_t_layout.start_offset() <= u32::MAX as usize
        {
            let lhs_flat = Layout::contiguous_with_offset((b, m, k), lhs_layout.start_offset());
            let rhs_flat = Layout::contiguous_with_offset((b, n, k), rhs_t_layout.start_offset());
            return self.run_batched_gemv_f32(rhs_t, &lhs_flat, &rhs_flat, b, m, n, k);
        }
        let dst_shape = Shape::from(vec![b, m, n]);
        let mut dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let lhs_batch_shape = Shape::from((m, k));
        let rhs_batch_shape = Shape::from((n, k));
        let batch_out_layout = Layout::contiguous((1, m, n));
        for batch_idx in 0..b {
            let lhs_batch_layout = Layout::contiguous_with_offset((m, k), batch_idx * m * k);
            let rhs_batch_layout = Layout::contiguous_with_offset((n, k), batch_idx * n * k);
            let mut lhs_batch = unsafe { self.device.alloc_uninit(&lhs_batch_shape, DType::F32)? };
            let mut rhs_batch = unsafe { self.device.alloc_uninit(&rhs_batch_shape, DType::F32)? };
            self.copy_strided_src(&mut lhs_batch, 0, &lhs_batch_layout)?;
            rhs_t.copy_strided_src(&mut rhs_batch, 0, &rhs_batch_layout)?;
            let batch_out =
                lhs_batch.run_rank2_matmul_f32_via_batched_matvec(&rhs_batch, m, n, k)?;
            batch_out.copy_strided_src(&mut dst, batch_idx * m * n, &batch_out_layout)?;
        }
        Ok(dst)
    }

    /// True when a rank >= 3 layout can be treated as a SINGLE flat batch dimension
    /// of arbitrary (possibly non-compact) `batch_stride` for the m == 1 batched GEMV
    /// kernels (`batched_gemv_f32` / `ctx_gemv_f32`).
    ///
    /// Two requirements:
    ///   * the trailing two dims `(rows, cols)` (the per-batch block the kernel
    ///     reduces/maps over) are contiguous (`stride[rank-2] == cols` and
    ///     `stride[rank-1] == 1`), so the kernel's `row*cols + col` addressing holds;
    ///   * every batch dim before the innermost one (`dims[..rank-3]`) is either
    ///     size 1 or compact (`stride[d] == dims[d+1] * stride[d+1]`), so
    ///     flattening `batch = product(dims[..rank-2])` maps linearly to one row of
    ///     matrices with a UNIFORM stride (`stride[rank-3]`) — e.g. a rank-4
    ///     contiguous `(b1, b2, n, k)` tensor flattens with stride `n * k`.
    ///
    /// This is exactly the shape produced by a `narrow`ed prefix of a grown KV-cache
    /// backing buffer (capacity > live length): the batch stride is the capacity
    /// stride instead of the compact `rows*cols`. A fully contiguous layout also
    /// passes; a genuinely strided-within-batch view fails and falls back to the
    /// generic per-batch path (correct, slower).
    fn batched_gemv_inner_contiguous(l: &Layout) -> bool {
        let rank = l.dims().len();
        if rank < 3 {
            return false;
        }
        if l.stride()[rank - 2] != l.dims()[rank - 1] || l.stride()[rank - 1] != 1 {
            return false;
        }
        for dim in 0..rank - 3 {
            if l.dims()[dim] > 1 && l.stride()[dim] != l.dims()[dim + 1] * l.stride()[dim + 1] {
                return false;
            }
        }
        true
    }

    /// True when the LHS of a batched GEMM is a single contiguous (rows, cols)
    /// matrix broadcast over the batch dimension (leading batch dims have stride
    /// 0, e.g. conv `im2col @ kernel` expressed as `kernel^T` over every batch).
    fn matmul_lhs_broadcast_batch(l: &Layout) -> bool {
        let rank = l.dims().len();
        if rank < 3 || l.start_offset() != 0 {
            return false;
        }
        l.stride()[rank - 2] == l.dims()[rank - 1]
            && l.stride()[rank - 1] == 1
            && l.stride()[..rank - 2].iter().all(|&s| s == 0)
    }

    /// m == 1 batched GEMV in a SINGLE dispatch over all `batch` matrices.
    ///
    /// This is the shape of the attention score/ctx matmuls during autoregressive
    /// prefill (and any generic batched A@B with m == 1): lhs is a (batch, k)
    /// vector set, rhs_t is a contiguous (batch, n, k) matrix. Previously this
    /// routed to `run_batched_matmul_f32_via_rank2_batches`, which allocated,
    /// copied and dispatched one small matvec PER batch (16 heads x 2 matmuls x
    /// num_layers) — dominating host overhead and re-reading B once per head.
    ///
    /// The kernel reads B exactly once per element, coalesced along K, and covers
    /// all batches in one dispatch. Requires contiguous lhs (batch, m, k) and
    /// contiguous rhs_t (batch, n, k); the dispatch guard enforces that and any
    /// non-contiguous case falls back to the generic path below.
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
        let params = VulkanBatchedGemvParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            batch: b.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_t_layout.start_offset().try_into()?,
            offset_d: 0,
            batch_stride_a: batch_stride_a.try_into()?,
            batch_stride_b: batch_stride_b.try_into()?,
            batch_stride_d: n.try_into()?,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs_t.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("batched_gemv_f32").ok_or_else(|| {
            Error::Msg("vulkan shader batched_gemv_f32 not generated".into()).bt()
        })?;
        // 128 threads/group, 4 output groups (32 lanes each) computed per group.
        let workgroups = (n.div_ceil(4).try_into()?, b.try_into()?, 1u32);
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    /// m == 1 GEMV on F16 weights (decode weight matmuls: qkv/o/gate/up/down/lm_head).
    /// Mirrors `run_batched_gemv_f32` but binds the F16 LHS activation and the F16 [n, k]
    /// weight directly (float16_t reads) and accumulates in F32. The generic F16 tile
    /// kernel wastes M-tiles on m == 1; this routes those to a dedicated coalesced GEMV.
    /// Accumulation order matches `batched_gemv_f32` (32-lane K split + shared reduction).
    #[allow(clippy::too_many_arguments)]
    fn run_batched_gemv_f16(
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
        // Output is F32 to match the current `matmul_f16_fp32` decode path (f32 accum).
        let dst_shape = Shape::from(vec![b, 1, n]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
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
        let params = VulkanBatchedGemvParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            batch: b.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_t_layout.start_offset().try_into()?,
            offset_d: 0,
            batch_stride_a: batch_stride_a.try_into()?,
            batch_stride_b: batch_stride_b.try_into()?,
            batch_stride_d: n.try_into()?,
        };
        // LHS activation (F16) on 0, F16 weight [n, k] on 1, F32 output on 2.
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs_t.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("batched_gemv_f16").ok_or_else(|| {
            Error::Msg("vulkan shader batched_gemv_f16 not generated".into()).bt()
        })?;
        let workgroups = (n.div_ceil(4).try_into()?, b.try_into()?, 1u32);
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        // Accumulate in F32 then round back to the F16 activation dtype, matching the
        // `matmul_f16_fp32` decode path (f32 accum, f16 result) so downstream ops see
        // the same dtype as before (fixes dtype mismatch in the MLP silu*up chain).
        if self.dtype != DType::F32 {
            let out_l = Layout::contiguous(dst_shape);
            let out = dst.to_dtype(&out_l, self.dtype)?;
            Ok(out)
        } else {
            Ok(dst)
        }
    }

    /// Context-attention GEMV for the m == 1 case, reading V in its NATURAL
    /// (batch, k, n) layout and reducing over the outer `k`, outputting over the
    /// inner `n` (head_dim). This is the `out = scores @ v` shape where v is the
    /// KV-cache column (kv, 128) — see `ctx_gemv_f32.comp`.
    ///
    /// `batched_gemv_f32` reduces over the CONTIGUOUS inner dim of B, so for this
    /// shape it needs B materialized as the transposed (batch, n, k) V^T copy.
    /// That copy is a full-V read+write every token (the dominant pp4096 residual).
    /// Reading V in its native layout entirely skips the transpose materialization.
    ///
    /// Push-constant layout is the same 9-u32 `VulkanBatchedGemvParams`, but here
    /// `k_dim` = reduction length (kv), `n_dim` = output length (head_dim), and
    /// `batch_stride_b` = k*n (V is (batch, k, n)). Mirrors cmp block.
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
        let params = VulkanBatchedGemvParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            batch: b.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_layout.start_offset().try_into()?,
            offset_d: 0,
            batch_stride_a: batch_stride_a.try_into()?,
            batch_stride_b: batch_stride_b.try_into()?,
            batch_stride_d: n.try_into()?,
        };
        // A (lhs/scores) on binding 0, V (rhs, natural layout) on binding 1.
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("ctx_gemv_f32")
            .ok_or_else(|| Error::Msg("vulkan shader ctx_gemv_f32 not generated".into()).bt())?;
        // 256 threads/group = 8 l-slice warps x 32 head_dim lanes; grid.x tiles head_dim.
        let workgroups = (n.div_ceil(32).try_into()?, b.try_into()?, 1u32);
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    /// m == 1 rank-2 GEMV for an N-major (k, n) RHS (B40).
    ///
    /// `rhs` is stored (k, n) with n contiguous (stride_b = row stride >= n),
    /// the layout of a contiguous user `x @ w` or a pre-transposed cache. The
    /// generic m == 1 path first materialises a (n, k) transposed copy (180 MB
    /// for [1,4096]@[4096,11008]); `gemv_nmajor_*` reads the weight in place:
    /// 32 lanes cover 32 consecutive output columns (coalesced along n) and 8
    /// warps split K, reducing through shared memory. Accumulates in F32 and
    /// casts back to the activation dtype for F16/BF16, matching the K-major
    /// GEMV output semantics. Optional F32 bias (matmul_bias) is added at the
    /// store.
    #[allow(clippy::too_many_arguments)]
    fn run_gemv_nmajor(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        b: usize,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&Self>,
    ) -> Result<Self> {
        debug_assert_eq!(m, 1);
        debug_assert_eq!(b, 1);
        let dst_shape = Shape::from(vec![b, m, n]);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = VulkanGemvNmajorParams {
            k_dim: k.try_into()?,
            n_dim: n.try_into()?,
            offset_a: lhs_layout.start_offset().try_into()?,
            offset_b: rhs_layout.start_offset().try_into()?,
            offset_d: 0,
            stride_a: lhs_layout.stride()[1].try_into()?,
            stride_b: rhs_layout.stride()[0].try_into()?,
            bias_offset: 0,
            has_bias: u32::from(bias.is_some()),
        };
        let spirv_name = match self.dtype {
            DType::F32 => "gemv_nmajor_f32",
            DType::F16 => "gemv_nmajor_f16",
            DType::BF16 => "gemv_nmajor_bf16",
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "vulkan gemv_nmajor").bt());
            }
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        // Binding 3 is the bias buffer; when no bias was passed, alias the
        // read-only activation buffer so the binding stays valid (the shader
        // guards the read with `has_bias`).
        let bias_buffer = bias.map_or(&self.buffer, |b| &b.buffer);
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(bias_buffer),
        ];
        let workgroups = (n.div_ceil(32).try_into()?, 1u32, 1u32);
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        if self.dtype != DType::F32 {
            let out_l = Layout::contiguous(dst_shape);
            let out = dst.to_dtype(&out_l, self.dtype)?;
            Ok(out)
        } else {
            Ok(dst)
        }
    }

    fn materialize_to_f32(&self, layout: &Layout) -> Result<Self> {
        if self.dtype == DType::F32 {
            if layout.is_contiguous() && layout.start_offset() == 0 {
                // Read-only operand: share the contiguous buffer Arc instead of
                // copying the whole tensor just to pass a layout through.
                Ok(self.share_buffer(layout.shape().elem_count()))
            } else if layout.dims().len() > 4 {
                let (materialized, _) = self.materialize_rank_gt4_compact(layout)?;
                Ok(materialized)
            } else {
                let mut materialized =
                    unsafe { self.device.alloc_uninit(layout.shape(), DType::F32)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                Ok(materialized)
            }
        } else if layout.dims().len() > 4 {
            let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            materialized.to_dtype(&compact_l, DType::F32)
        } else {
            // `to_dtype` handles both strides and view offsets, so no
            // same-dtype materialization copy is needed before the cast.
            self.to_dtype(layout, DType::F32)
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
        // copy is enough. The per-prefix loop below would otherwise submit one
        // tiny copy per leading index; casting a stored F16 3x3x3 conv weight
        // (e.g. [O, I, 3, 3, 3]) to F32 issued O*I copies of 54 bytes each.
        if layout.is_contiguous() && layout.start_offset() == 0 {
            return Ok((
                self.share_buffer(layout.shape().elem_count()),
                compact_layout,
            ));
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
        // A contiguous operand is already in the (batch, rows, cols) order the
        // matmul flattening expects; share the buffer Arc instead of copying.
        if layout.is_contiguous() && layout.start_offset() == 0 {
            return Ok(self.share_buffer(layout.shape().elem_count()));
        }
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
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan bf16 binary").bt());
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

    /// F8E4M3 unary compute via decode -> f32 op -> encode (all GPU-resident;
    /// mirrors the CUDA fp8 compute path which computes in float).
    fn f8e4m3_unary_via_f32(
        &self,
        layout: &Layout,
        f: impl FnOnce(&Self, &Layout) -> Result<Self>,
    ) -> Result<Self> {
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
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan f8e4m3 binary").bt());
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

    fn bf16_where_via_f32(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        if t.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(t.dtype, "vulkan bf16 where_cond").bt());
        }
        if f.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(f.dtype, "vulkan bf16 where_cond").bt());
        }
        let t_f32 = t.materialize_to_f32(t_l)?;
        let f_f32 = f.materialize_to_f32(f_l)?;
        let t_contiguous = if t_l.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(t_l))
        } else {
            Layout::contiguous(t_l.shape())
        };
        let f_contiguous = if f_l.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(f_l))
        } else {
            Layout::contiguous(f_l.shape())
        };
        let out_f32 =
            self.run_where_u8_cond(layout, &t_f32, &t_contiguous, &f_f32, &f_contiguous)?;
        let out_layout = if layout.dims().len() > 4 {
            Layout::contiguous(Self::compact_rank_gt4_shape(layout))
        } else {
            Layout::contiguous(layout.shape())
        };
        out_f32.to_dtype(&out_layout, DType::BF16)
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

    fn run_unary_head(&self, layout: &Layout, spirv: &[u32]) -> Result<Self> {
        if layout.dims().len() > 4 {
            let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            return materialized.run_unary_head(&compact_l, spirv);
        }
        if !layout.is_contiguous() || layout.start_offset() > u32::MAX as usize {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            let contiguous_layout = Layout::contiguous(layout.shape());
            return materialized.run_unary_head(&contiguous_layout, spirv);
        }
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let src_offset = layout.start_offset() as u32;
        let params = GgmlHeadParams {
            kx: count.try_into()?,
            ky: 1,
            param1: 0.0,
            param2: 0.0,
            param3: 0.0,
            param4: 0.0,
            misalign_offsets: (src_offset & 0xFFFF) << 16,
            aoffset_ext: src_offset >> 16,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    fn run_unary_generic_with_params(
        &self,
        layout: &Layout,
        spirv: &[u32],
        param1: f32,
        param2: f32,
    ) -> Result<Self> {
        self.run_unary_generic_with_params_dtype(layout, spirv, param1, param2, self.dtype)
    }

    fn run_unary_generic_with_params_dtype(
        &self,
        layout: &Layout,
        spirv: &[u32],
        param1: f32,
        param2: f32,
        dst_dtype: DType,
    ) -> Result<Self> {
        if layout.dims().len() > 4 {
            let (tmp, compact_l) = self.materialize_rank_gt4_compact(layout)?;
            return tmp
                .run_unary_generic_with_params_dtype(&compact_l, spirv, param1, param2, dst_dtype);
        }
        let fp8_conversion = matches!(self.dtype, DType::F8E4M3) || dst_dtype == DType::F8E4M3;
        if !layout.is_contiguous()
            || layout.start_offset() > u32::MAX as usize
            || (fp8_conversion && layout.start_offset() != 0)
        {
            // Strided views (and fp8 conversions, whose kernel has no offset
            // field) are materialized contiguously first. Contiguous views
            // with a start offset pass the offset through the push constants.
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            let contiguous = Layout::contiguous(layout.shape().clone());
            return tmp.run_unary_generic_with_params_dtype(
                &contiguous,
                spirv,
                param1,
                param2,
                dst_dtype,
            );
        }
        let count = layout.shape().elem_count();
        // F8E4M3 destination packs 4 bytes per u32 word in conversion kernels;
        // round the element count up so the last partial word fits.
        let dst_shape = if dst_dtype == DType::F8E4M3 {
            crate::Shape::from(count.div_ceil(4) * 4)
        } else {
            layout.shape().clone()
        };
        let mut dst = unsafe { self.device.alloc_uninit(&dst_shape, dst_dtype)? };
        if dst_dtype == DType::F8E4M3 {
            // Encode kernels pack bytes with atomicOr into u32 words; the
            // destination must start zeroed. fill_raw supports fp8.
            let zero = crate::scalar::Scalar::F8E4M3(float8::F8E4M3::from_bits(0));
            dst.const_set(zero, &Layout::contiguous(layout.shape().clone()))?;
        }
        let (src_dims, src_strides) = dims4_ggml(layout)?;
        let dst_dims = src_dims;
        let dst_strides = contiguous_strides_ggml(dst_dims);
        let (ne0_012mp, ne0_012l) = fastdiv_values(src_dims[2] * src_dims[1] * src_dims[0]);
        let (ne0_01mp, ne0_01l) = fastdiv_values(src_dims[1] * src_dims[0]);
        let (ne0_0mp, ne0_0l) = fastdiv_values(src_dims[0]);
        let (ne1_012mp, ne1_012l) = fastdiv_values(dst_dims[2] * dst_dims[1] * dst_dims[0]);
        let (ne1_01mp, ne1_01l) = fastdiv_values(dst_dims[1] * dst_dims[0]);
        let (ne1_0mp, ne1_0l) = fastdiv_values(dst_dims[0]);
        let (misalign_offsets, aoffset_ext, doffset_ext) =
            split_unary_offsets(layout.start_offset(), 0);
        let params = GgmlUnaryParams {
            ne: count.try_into()?,
            ne00: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb00: src_strides[0],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            ne10: dst_dims[0],
            ne11: dst_dims[1],
            ne12: dst_dims[2],
            nb10: dst_strides[0],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            misalign_offsets,
            aoffset_ext,
            doffset_ext,
            param1,
            param2,
            ne0_012mp,
            ne0_012l,
            ne0_01mp,
            ne0_01l,
            ne0_0mp,
            ne0_0l,
            ne1_012mp,
            ne1_012l,
            ne1_01mp,
            ne1_01l,
            ne1_0mp,
            ne1_0l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        if dst_dtype == DType::F8E4M3 && dst.count != count {
            dst.count = count;
        }
        Ok(dst)
    }

    fn run_unary_generic(&self, layout: &Layout, spirv: &[u32]) -> Result<Self> {
        self.run_unary_generic_with_params(layout, spirv, 0.0, 0.0)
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
            DType::F32 | DType::F16 | DType::U8 | DType::U32 | DType::I64 | DType::BF16
        ) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan cmp").bt());
        }
        if rhs.dtype != self.dtype {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan cmp").bt());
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
            let (lhs, lhs_layout) = if lhs_layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(lhs_layout)?
            } else if lhs_layout.start_offset() == 0 {
                (self.try_clone(lhs_layout)?, lhs_layout.clone())
            } else {
                let mut tmp = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut tmp, 0, lhs_layout)?;
                (tmp, Layout::contiguous(lhs_layout.shape().clone()))
            };
            let (rhs, rhs_layout) = if rhs_layout.dims().len() > 4 {
                rhs.materialize_rank_gt4_compact(rhs_layout)?
            } else if rhs_layout.start_offset() == 0 {
                (rhs.try_clone(rhs_layout)?, rhs_layout.clone())
            } else {
                let mut tmp = unsafe { rhs.device.alloc_uninit(rhs_layout.shape(), rhs.dtype)? };
                <Self as BackendStorage>::copy_strided_src(rhs, &mut tmp, 0, rhs_layout)?;
                (tmp, Layout::contiguous(rhs_layout.shape().clone()))
            };
            return lhs.run_cmp_u8(&rhs, &lhs_layout, &rhs_layout, op);
        }
        // The cmp kernels walk both operands by explicit strides and honor
        // 32-bit source offsets, so offset/strided rank<=4 views dispatch
        // directly without a materialization copy.
        let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::U8)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: lhs_dims[0],
            ne01: lhs_dims[1],
            ne02: lhs_dims[2],
            ne03: lhs_dims[3],
            nb00: lhs_strides[0],
            nb01: lhs_strides[1],
            nb02: lhs_strides[2],
            nb03: lhs_strides[3],
            ne10: rhs_dims[0],
            ne11: rhs_dims[1],
            ne12: rhs_dims[2],
            ne13: rhs_dims[3],
            nb10: rhs_strides[0],
            nb11: rhs_strides[1],
            nb12: rhs_strides[2],
            nb13: rhs_strides[3],
            ne20: lhs_dims[0],
            ne21: lhs_dims[1],
            ne22: lhs_dims[2],
            ne23: lhs_dims[3],
            nb20: 1,
            nb21: lhs_dims[0],
            nb22: lhs_dims[0] * lhs_dims[1],
            nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: cmp_opcode(op),
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match self.dtype {
            DType::F16 => "cmp_f16",
            DType::F32 => "cmp_f32",
            DType::U8 => "cmp_u8",
            DType::U32 => "cmp_u32",
            DType::I64 => "cmp_i64",
            DType::BF16 => "cmp_bf16",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan cmp").bt()),
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    /// F64 comparison dispatch using `cmp_f64.comp`.
    fn run_cmp_f64(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        if rhs.dtype != DType::F64 {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan f64 cmp").bt());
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
            let (lhs, lhs_layout) = if lhs_layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(lhs_layout)?
            } else if lhs_layout.start_offset() == 0 {
                (self.try_clone(lhs_layout)?, lhs_layout.clone())
            } else {
                let mut tmp = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::F64)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut tmp, 0, lhs_layout)?;
                (tmp, Layout::contiguous(lhs_layout.shape().clone()))
            };
            let (rhs, rhs_layout) = if rhs_layout.dims().len() > 4 {
                rhs.materialize_rank_gt4_compact(rhs_layout)?
            } else if rhs_layout.start_offset() == 0 {
                (rhs.try_clone(rhs_layout)?, rhs_layout.clone())
            } else {
                let mut tmp = unsafe { rhs.device.alloc_uninit(rhs_layout.shape(), DType::F64)? };
                <Self as BackendStorage>::copy_strided_src(rhs, &mut tmp, 0, rhs_layout)?;
                (tmp, Layout::contiguous(rhs_layout.shape().clone()))
            };
            return lhs.run_cmp_f64(&rhs, &lhs_layout, &rhs_layout, op);
        }
        let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::U8)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: lhs_dims[0],
            ne01: lhs_dims[1],
            ne02: lhs_dims[2],
            ne03: lhs_dims[3],
            nb00: lhs_strides[0],
            nb01: lhs_strides[1],
            nb02: lhs_strides[2],
            nb03: lhs_strides[3],
            ne10: rhs_dims[0],
            ne11: rhs_dims[1],
            ne12: rhs_dims[2],
            ne13: rhs_dims[3],
            nb10: rhs_strides[0],
            nb11: rhs_strides[1],
            nb12: rhs_strides[2],
            nb13: rhs_strides[3],
            ne20: lhs_dims[0],
            ne21: lhs_dims[1],
            ne22: lhs_dims[2],
            ne23: lhs_dims[3],
            nb20: 1,
            nb21: lhs_dims[0],
            nb22: lhs_dims[0] * lhs_dims[1],
            nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: cmp_opcode(op),
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("cmp_f64")
            .ok_or_else(|| Error::Msg("vulkan shader cmp_f64 not generated".into()).bt())?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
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
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan where_cond").bt());
        }
        if !matches!(
            t.dtype,
            DType::F32 | DType::F16 | DType::BF16 | DType::U8 | DType::U32 | DType::I64
        ) {
            return Err(Error::UnsupportedDTypeForOp(t.dtype, "vulkan where_cond").bt());
        }
        if f.dtype != t.dtype {
            return Err(Error::UnsupportedDTypeForOp(f.dtype, "vulkan where_cond").bt());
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
            // Rank>4 operands are flattened to rank 4; rank<=4 operands are
            // read-only here, so share their buffer Arc and keep their layout
            // (the where shader handles strides and start offsets).
            let (cond, cond_l) = if layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(layout)?
            } else {
                (
                    self.share_buffer(layout.shape().elem_count()),
                    layout.clone(),
                )
            };
            let (t, t_l) = if t_l.dims().len() > 4 {
                t.materialize_rank_gt4_compact(t_l)?
            } else {
                (t.share_buffer(t_l.shape().elem_count()), t_l.clone())
            };
            let (f, f_l) = if f_l.dims().len() > 4 {
                f.materialize_rank_gt4_compact(f_l)?
            } else {
                (f.share_buffer(f_l.shape().elem_count()), f_l.clone())
            };
            return cond.run_where_u8_cond(&cond_l, &t, &t_l, &f, &f_l);
        }
        let (dims, cond_strides) = dims4_ggml(layout)?;
        let (_, true_strides) = dims4_ggml(t_l)?;
        let (_, false_strides) = dims4_ggml(f_l)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), t.dtype)? };
        let params = VulkanWhereU8Params {
            ne: count.try_into()?,
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            ne3: dims[3],
            offset_cond: layout.start_offset().try_into()?,
            offset_true: t_l.start_offset().try_into()?,
            offset_false: f_l.start_offset().try_into()?,
            cond_nb0: cond_strides[0],
            cond_nb1: cond_strides[1],
            cond_nb2: cond_strides[2],
            cond_nb3: cond_strides[3],
            true_nb0: true_strides[0],
            true_nb1: true_strides[1],
            true_nb2: true_strides[2],
            true_nb3: true_strides[3],
            false_nb0: false_strides[0],
            false_nb1: false_strides[1],
            false_nb2: false_strides[2],
            false_nb3: false_strides[3],
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&t.buffer),
            VulkanBinding::Storage(&f.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match t.dtype {
            DType::F16 => "where_u8_f16",
            DType::F32 => "where_u8_f32",
            DType::BF16 => "where_u8_bf16",
            DType::U8 => "where_u8_u8",
            DType::U32 => "where_u8_u32",
            DType::I64 => "where_u8_i64",
            _ => return Err(Error::UnsupportedDTypeForOp(t.dtype, "vulkan where_cond").bt()),
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    fn run_binary_named(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: &'static str,
    ) -> Result<Self> {
        let int_dtype = matches!(self.dtype, DType::U8 | DType::U32 | DType::I32 | DType::I64);
        if self.dtype != DType::F32
            && self.dtype != DType::F16
            && self.dtype != DType::BF16
            && !int_dtype
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan binary").bt());
        }
        if rhs.dtype != self.dtype {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan binary").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op,
                }
                .bt()
            })?;
        // Rank<=4 operands with the output shape dispatch directly through the
        // ggml binary shaders' explicit src0/src1 strides and 32-bit extension
        // offsets, including zero-stride broadcast views. Unsupported layouts
        // (shape mismatch, rank>4, index/offset overflow, zero-size) keep the
        // dense materialization fallback. Fully contiguous operands continue
        // through the original direct path below unchanged.
        if !lhs_layout.is_contiguous() || !rhs_layout.is_contiguous() {
            if let Some(mut params) = direct_binary_params(lhs_layout, rhs_layout) {
                let count = lhs_layout.shape().elem_count();
                let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
                params.param3 = if int_dtype { binary_int_opcode(op)? } else { 0 };
                let bindings = [
                    VulkanBinding::Storage(&self.buffer),
                    VulkanBinding::Storage(&rhs.buffer),
                    VulkanBinding::Storage(&dst.buffer),
                ];
                let spirv = binary_spirv(op, self.dtype)?;
                let workgroups = ggml_linear_workgroups(count)?;
                self.device
                    .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
                return Ok(dst);
            }
            let mut lhs_mat = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut lhs_mat, 0, lhs_layout)?;
            let mut rhs_mat = unsafe { rhs.device.alloc_uninit(rhs_layout.shape(), rhs.dtype)? };
            <Self as BackendStorage>::copy_strided_src(rhs, &mut rhs_mat, 0, rhs_layout)?;
            let flat_l = Layout::contiguous(lhs_layout.shape());
            let flat_r = Layout::contiguous(rhs_layout.shape());
            return lhs_mat.run_binary_named(&rhs_mat, &flat_l, &flat_r, op);
        }
        let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: lhs_dims[0],
            ne01: lhs_dims[1],
            ne02: lhs_dims[2],
            ne03: lhs_dims[3],
            nb00: lhs_strides[0],
            nb01: lhs_strides[1],
            nb02: lhs_strides[2],
            nb03: lhs_strides[3],
            ne10: rhs_dims[0],
            ne11: rhs_dims[1],
            ne12: rhs_dims[2],
            ne13: rhs_dims[3],
            nb10: rhs_strides[0],
            nb11: rhs_strides[1],
            nb12: rhs_strides[2],
            nb13: rhs_strides[3],
            ne20: lhs_dims[0],
            ne21: lhs_dims[1],
            ne22: lhs_dims[2],
            ne23: lhs_dims[3],
            nb20: 1,
            nb21: lhs_dims[0],
            nb22: lhs_dims[0] * lhs_dims[1],
            nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: if int_dtype { binary_int_opcode(op)? } else { 0 },
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = binary_spirv(op, self.dtype)?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    /// F64 binary dispatch using `binary_f64.comp` (opcode-switched).
    fn run_binary_f64(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: &'static str,
    ) -> Result<Self> {
        if rhs.dtype != DType::F64 {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan f64 binary").bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op,
                }
                .bt()
            })?;
        // Same direct strided/broadcast dispatch as `run_binary_named`:
        // `binary_f64.comp` walks both operands by explicit strides with
        // modulo repeats and 32-bit offsets.
        if !lhs_layout.is_contiguous() || !rhs_layout.is_contiguous() {
            if let Some(mut params) = direct_binary_params(lhs_layout, rhs_layout) {
                let count = lhs_layout.shape().elem_count();
                let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::F64)? };
                params.param3 = binary_int_opcode(op)?;
                let bindings = [
                    VulkanBinding::Storage(&self.buffer),
                    VulkanBinding::Storage(&rhs.buffer),
                    VulkanBinding::Storage(&dst.buffer),
                ];
                let spirv = candle_vulkan_kernels::spirv("binary_f64").ok_or_else(|| {
                    Error::Msg("vulkan shader binary_f64 not generated".into()).bt()
                })?;
                let workgroups = ggml_linear_workgroups(count)?;
                self.device
                    .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
                return Ok(dst);
            }
            let mut lhs_mat = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::F64)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut lhs_mat, 0, lhs_layout)?;
            let mut rhs_mat = unsafe { rhs.device.alloc_uninit(rhs_layout.shape(), DType::F64)? };
            <Self as BackendStorage>::copy_strided_src(rhs, &mut rhs_mat, 0, rhs_layout)?;
            let flat_l = Layout::contiguous(lhs_layout.shape());
            let flat_r = Layout::contiguous(rhs_layout.shape());
            return lhs_mat.run_binary_f64(&rhs_mat, &flat_l, &flat_r, op);
        }
        let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), DType::F64)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: lhs_dims[0],
            ne01: lhs_dims[1],
            ne02: lhs_dims[2],
            ne03: lhs_dims[3],
            nb00: lhs_strides[0],
            nb01: lhs_strides[1],
            nb02: lhs_strides[2],
            nb03: lhs_strides[3],
            ne10: rhs_dims[0],
            ne11: rhs_dims[1],
            ne12: rhs_dims[2],
            ne13: rhs_dims[3],
            nb10: rhs_strides[0],
            nb11: rhs_strides[1],
            nb12: rhs_strides[2],
            nb13: rhs_strides[3],
            ne20: lhs_dims[0],
            ne21: lhs_dims[1],
            ne22: lhs_dims[2],
            ne23: lhs_dims[3],
            nb20: 1,
            nb21: lhs_dims[0],
            nb22: lhs_dims[0] * lhs_dims[1],
            nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: binary_int_opcode(op)?,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("binary_f64")
            .ok_or_else(|| Error::Msg("vulkan shader binary_f64 not generated".into()).bt())?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    fn run_binary_min_max(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: &'static str,
    ) -> Result<Self> {
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, op).bt());
        }
        if rhs.dtype != self.dtype {
            return Err(Error::UnsupportedDTypeForOp(rhs.dtype, op).bt());
        }
        self.device
            .same_device(&rhs.device)
            .then_some(())
            .ok_or_else(|| {
                Error::DeviceMismatchBinaryOp {
                    lhs: self.device.location(),
                    rhs: rhs.device.location(),
                    op,
                }
                .bt()
            })?;
        // The native F16 kernel compares float16_t values directly and needs
        // shaderFloat16; without it, compute in F32 through the F32 min/max
        // path (no arithmetic round-off).
        if self.dtype == DType::F16 && !self.device.shader_float16_supported() {
            let lhs_f32 = self.to_dtype(lhs_layout, DType::F32)?;
            let rhs_f32 = rhs.to_dtype(rhs_layout, DType::F32)?;
            let lhs_contiguous = Layout::contiguous(lhs_layout.shape());
            let rhs_contiguous = Layout::contiguous(rhs_layout.shape());
            let out_f32 =
                lhs_f32.run_binary_min_max(&rhs_f32, &lhs_contiguous, &rhs_contiguous, op)?;
            return out_f32.to_dtype(&lhs_contiguous, DType::F16);
        }
        // Non-contiguous layouts are materialized densely. Contiguous views
        // with a start offset dispatch directly with the offset packed into
        // misalign_offsets / extension words.
        if !lhs_layout.is_contiguous() || !rhs_layout.is_contiguous() {
            // Native F16/BF16 min/max uses the same ggml stride/broadcast head
            // as the binary shaders, so strided/zero-stride rank<=4 views
            // dispatch directly. F32 keeps its cmp+where parity path
            // (materialized first).
            if self.dtype != DType::F32 {
                if let Some(mut params) = direct_binary_params(lhs_layout, rhs_layout) {
                    let count = lhs_layout.shape().elem_count();
                    let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
                    params.param3 = 0;
                    let bindings = [
                        VulkanBinding::Storage(&self.buffer),
                        VulkanBinding::Storage(&rhs.buffer),
                        VulkanBinding::Storage(&dst.buffer),
                    ];
                    let spirv = minmax_spirv(op, self.dtype)?;
                    let workgroups = ggml_linear_workgroups(count)?;
                    self.device
                        .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
                    return Ok(dst);
                }
            }
            let mut lhs_mat = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut lhs_mat, 0, lhs_layout)?;
            let mut rhs_mat = unsafe { rhs.device.alloc_uninit(rhs_layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(rhs, &mut rhs_mat, 0, rhs_layout)?;
            let flat_l = Layout::contiguous(lhs_layout.shape());
            let flat_r = Layout::contiguous(rhs_layout.shape());
            return lhs_mat.run_binary_min_max(&rhs_mat, &flat_l, &flat_r, op);
        }
        if self.dtype == DType::F32 {
            // The native `maximum_f32_f32_f32` / `minimum_f32_f32_f32` shader
            // computes `(a < b) ? b : a` / `(a > b) ? b : a`, but NVIDIA's
            // SPIR-V compiler folds that compare+select idiom into `min`/`max`
            // instructions that return the non-NaN operand and pick a fixed
            // signed zero. CPU `op.rs` returns `a` on an unordered compare and
            // on equal zeros. An ordered compare plus select matches the CPU
            // exactly (2 dispatches, no arithmetic round-off).
            let cmp_op = if op == "maximum" {
                CmpOp::Lt
            } else {
                CmpOp::Gt
            };
            let cond = self.cmp(cmp_op, rhs, lhs_layout, rhs_layout)?;
            let cond_layout = Layout::contiguous(lhs_layout.shape());
            return cond.where_cond(&cond_layout, rhs, rhs_layout, self, lhs_layout);
        }
        let (lhs_dims, lhs_strides) = dims4_ggml(lhs_layout)?;
        let (rhs_dims, rhs_strides) = dims4_ggml(rhs_layout)?;
        let count = lhs_layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(lhs_layout.shape(), self.dtype)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(lhs_layout.start_offset(), rhs_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: lhs_dims[0],
            ne01: lhs_dims[1],
            ne02: lhs_dims[2],
            ne03: lhs_dims[3],
            nb00: lhs_strides[0],
            nb01: lhs_strides[1],
            nb02: lhs_strides[2],
            nb03: lhs_strides[3],
            ne10: rhs_dims[0],
            ne11: rhs_dims[1],
            ne12: rhs_dims[2],
            ne13: rhs_dims[3],
            nb10: rhs_strides[0],
            nb11: rhs_strides[1],
            nb12: rhs_strides[2],
            nb13: rhs_strides[3],
            ne20: lhs_dims[0],
            ne21: lhs_dims[1],
            ne22: lhs_dims[2],
            ne23: lhs_dims[3],
            nb20: 1,
            nb21: lhs_dims[0],
            nb22: lhs_dims[0] * lhs_dims[1],
            nb23: lhs_dims[0] * lhs_dims[1] * lhs_dims[2],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&rhs.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = minmax_spirv(op, self.dtype)?;
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(dst)
    }

    /// B41 fast paths for non-contiguous copies (returns `true` when handled):
    /// - rank-2 (plus singleton outer dims) with `stride[0] == 1` and
    ///   `stride[1] >= dims[0]` (transposed / column-major-row view): tiled
    ///   shared-memory transpose, coalesced on both load and store.
    /// - rank-2 narrow rows (`stride[1] == 1`, `stride[0] >= dims[1]`):
    ///   coalesced strided-row copy into the contiguous destination.
    /// Unsupported layouts/dtypes fall back to the generic ggml copy shader.
    fn try_run_fast_strided_copy(
        &self,
        src_l: &Layout,
        dst: &Self,
        dst_offset: usize,
    ) -> Result<bool> {
        if !fast_strided_copy_enabled() {
            return Ok(false);
        }
        let dims = src_l.dims();
        if dims.len() < 2 || dims.len() > 4 || dims[2..].iter().any(|&d| d != 1) {
            return Ok(false);
        }
        let Some((transpose_name, rows_name)) = fast_copy_spirv_names(self.dtype) else {
            return Ok(false);
        };
        if src_l.shape().elem_count() == 0 {
            return Ok(true);
        }
        let (d0, d1) = (dims[0], dims[1]);
        let (s0, s1) = (src_l.stride()[0], src_l.stride()[1]);
        let src_off = src_l.start_offset();
        let u32_max = u32::MAX as usize;
        if d0 > u32_max
            || d1 > u32_max
            || s0 > u32_max
            || s1 > u32_max
            || src_off > u32_max
            || dst_offset > u32_max
        {
            return Ok(false);
        }
        let max_dst = dst_offset as u128 + (d0 as u128 - 1) * d1 as u128 + (d1 as u128 - 1);
        if max_dst > u32::MAX as u128 {
            return Ok(false);
        }
        if s0 == 1 && s1 >= d0 {
            let max_src = src_off as u128 + (d0 as u128 - 1) + (d1 as u128 - 1) * s1 as u128;
            if max_src > u32::MAX as u128 {
                return Ok(false);
            }
            let Some(spirv) = candle_vulkan_kernels::spirv(transpose_name) else {
                return Ok(false);
            };
            let params = Transpose2dParams {
                dim0: d0 as u32,
                dim1: d1 as u32,
                src_s1: s1 as u32,
                src_offset: src_off as u32,
                dst_offset: dst_offset as u32,
            };
            let gx = (d0.div_ceil(32) as u64)
                .min(self.device.inner.max_workgroup_count_x.max(1) as u64)
                .max(1) as u32;
            let gy = (d1.div_ceil(32) as u64)
                .min(self.device.inner.max_workgroup_count_y.max(1) as u64)
                .max(1) as u32;
            let bindings = [
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            self.device.run_compute_3d(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (gx, gy, 1),
            )?;
            return Ok(true);
        }
        if s1 == 1 && s0 >= d1 {
            let max_src = src_off as u128 + (d0 as u128 - 1) * s0 as u128 + (d1 as u128 - 1);
            if max_src > u32::MAX as u128 {
                return Ok(false);
            }
            let Some(spirv) = candle_vulkan_kernels::spirv(rows_name) else {
                return Ok(false);
            };
            let params = CopyRowsParams {
                n_rows: d0 as u32,
                row_len: d1 as u32,
                src_row_stride: s0 as u32,
                src_offset: src_off as u32,
                dst_offset: dst_offset as u32,
            };
            let gx = (d1.div_ceil(256) as u64)
                .min(self.device.inner.max_workgroup_count_x.max(1) as u64)
                .max(1) as u32;
            let gy = (d0 as u64)
                .min(self.device.inner.max_workgroup_count_y.max(1) as u64)
                .max(1) as u32;
            let bindings = [
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            self.device.run_compute_3d(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (gx, gy, 1),
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    fn run_copy_into(
        &self,
        layout: &Layout,
        dst: &Self,
        dst_offset: usize,
        spirv: &[u32],
    ) -> Result<()> {
        // The copy shader is rank-4 (ggml packing). Rank > 4, or offsets that
        // do not fit the 32-bit element-offset fields, go through
        // vkCmdCopyBuffer regions instead of a broken shader dispatch.
        if layout.dims().len() > 4
            || layout.start_offset() > u32::MAX as usize
            || dst_offset > u32::MAX as usize
        {
            return self.run_copy_into_via_regions(layout, dst, dst_offset);
        }
        let dst_layout = Layout::contiguous_with_offset(layout.shape().clone(), dst_offset);
        self.run_copy_between(layout, dst, &dst_layout, spirv)
    }

    /// One-dispatch strided→strided copy through the ggml unary copy shader.
    /// The shader walks BOTH sides by explicit strides, so a `copy2d`-style
    /// transfer (row-major blocks with independent row strides) costs a single
    /// dispatch instead of one `vkCmdCopyBuffer` region per row — thousands of
    /// 4-byte regions bring WDDM submissions to a crawl (observed: a
    /// `replication_pad2d` cat costing 5.7s).
    ///
    /// The push-constant layout keeps the low 16 bits of both offsets in
    /// `misalign_offsets` and the high bits in `aoffset_ext`/`doffset_ext`, so
    /// every 32-bit element offset takes this single-dispatch path. Regions are
    /// only needed for rank > 4 sources (the shader is rank-4).
    fn run_copy_between(
        &self,
        src_l: &Layout,
        dst: &Self,
        dst_l: &Layout,
        spirv: &[u32],
    ) -> Result<()> {
        if src_l.shape().dims() != dst_l.shape().dims() {
            return Err(Error::msg("vulkan run_copy_between shape mismatch").bt());
        }
        let count = src_l.shape().elem_count();
        let (src_dims, src_strides) = dims4_ggml(src_l)?;
        let (dst_dims, dst_strides) = dims4_ggml(dst_l)?;
        let (ne0_012mp, ne0_012l) = fastdiv_values(src_dims[0] * src_dims[1] * src_dims[2]);
        let (ne0_01mp, ne0_01l) = fastdiv_values(src_dims[0] * src_dims[1]);
        let (ne0_0mp, ne0_0l) = fastdiv_values(src_dims[0]);
        let (ne1_012mp, ne1_012l) = fastdiv_values(dst_dims[0] * dst_dims[1] * dst_dims[2]);
        let (ne1_01mp, ne1_01l) = fastdiv_values(dst_dims[0] * dst_dims[1]);
        let (ne1_0mp, ne1_0l) = fastdiv_values(dst_dims[0]);
        let params = GgmlUnaryParams {
            ne: count.try_into()?,
            ne00: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb00: src_strides[0],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            ne10: dst_dims[0],
            ne11: dst_dims[1],
            ne12: dst_dims[2],
            nb10: dst_strides[0],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            misalign_offsets: (((src_l.start_offset() as u32) & 0xFFFF) << 16)
                | ((dst_l.start_offset() as u32) & 0xFFFF),
            aoffset_ext: (src_l.start_offset() >> 16) as u32,
            doffset_ext: (dst_l.start_offset() >> 16) as u32,
            param1: 0.0,
            param2: 0.0,
            ne0_012mp,
            ne0_012l,
            ne0_01mp,
            ne0_01l,
            ne0_0mp,
            ne0_0l,
            ne1_012mp,
            ne1_012l,
            ne1_01mp,
            ne1_01l,
            ne1_0mp,
            ne1_0l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let workgroups = ggml_linear_workgroups(count)?;
        self.device
            .run_compute_3d(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(())
    }

    fn run_copy_into_via_regions(
        &self,
        layout: &Layout,
        dst: &Self,
        dst_offset: usize,
    ) -> Result<()> {
        let elem_size = self.dtype.size_in_bytes();
        if elem_size == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan copy").bt());
        }
        match layout.strided_blocks() {
            crate::StridedBlocks::SingleBlock { start_offset, len } => {
                let src_offset = start_offset
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::msg("vulkan copy src offset overflow"))?;
                let dst_offset = dst_offset
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::msg("vulkan copy dst offset overflow"))?;
                let size = len
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::msg("vulkan copy size overflow"))?;
                self.device.submit_copy_region_and_track(
                    &self.buffer,
                    &dst.buffer,
                    src_offset,
                    dst_offset,
                    size,
                    false,
                )?;
            }
            crate::StridedBlocks::UniformBlocks {
                start_offset,
                block_len,
                count,
                src_stride,
            } => {
                if block_len == 0 || count == 0 {
                    return Ok(());
                }
                let block_size = block_len
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::msg("vulkan copy block size overflow"))?;
                let mut dst_elem_index = dst_offset;
                let mut regions = Vec::with_capacity(count);
                for i in 0..count {
                    let src_index = start_offset
                        .checked_add(i * src_stride)
                        .ok_or_else(|| Error::msg("vulkan copy uniform src overflow"))?;
                    let src_offset = src_index
                        .checked_mul(elem_size)
                        .ok_or_else(|| Error::msg("vulkan copy src offset overflow"))?;
                    let dst_off = dst_elem_index
                        .checked_mul(elem_size)
                        .ok_or_else(|| Error::msg("vulkan copy dst offset overflow"))?;
                    regions.push(
                        vk::BufferCopy::default()
                            .src_offset(src_offset as u64)
                            .dst_offset(dst_off as u64)
                            .size(block_size as u64),
                    );
                    dst_elem_index = dst_elem_index
                        .checked_add(block_len)
                        .ok_or_else(|| Error::msg("vulkan copy dst element overflow"))?;
                }
                self.device.submit_copy_regions_and_track(
                    &self.buffer,
                    &dst.buffer,
                    &regions,
                    false,
                )?;
            }
            crate::StridedBlocks::MultipleBlocks {
                block_start_index,
                block_len,
            } => {
                if block_len == 0 {
                    return Ok(());
                }
                let block_size = block_len
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::msg("vulkan copy block size overflow"))?;
                let mut dst_elem_index = dst_offset;
                let mut regions = Vec::with_capacity(block_start_index.len());
                for src_index in block_start_index {
                    let src_offset = src_index
                        .checked_mul(elem_size)
                        .ok_or_else(|| Error::msg("vulkan copy src offset overflow"))?;
                    let dst_offset = dst_elem_index
                        .checked_mul(elem_size)
                        .ok_or_else(|| Error::msg("vulkan copy dst offset overflow"))?;
                    regions.push(
                        vk::BufferCopy::default()
                            .src_offset(src_offset as u64)
                            .dst_offset(dst_offset as u64)
                            .size(block_size as u64),
                    );
                    dst_elem_index = dst_elem_index
                        .checked_add(block_len)
                        .ok_or_else(|| Error::msg("vulkan copy dst element overflow"))?;
                }
                self.device.submit_copy_regions_and_track(
                    &self.buffer,
                    &dst.buffer,
                    &regions,
                    false,
                )?;
            }
        }
        Ok(())
    }

    fn run_raw_fill_inplace(&self, layout: &Layout, value: [u32; 2]) -> Result<()> {
        if layout.dims().len() > 4 {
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
                            .ok_or_else(|| Error::msg("vulkan fill uniform offset overflow"))?;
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
        let count = layout.shape().elem_count();
        if count == 0 {
            return Ok(());
        }
        let (dims, strides) = dims4_ggml(layout)?;
        let params = VulkanRawFillParams {
            ne: count.try_into()?,
            ne0: dims[0],
            ne1: dims[1],
            ne2: dims[2],
            ne3: dims[3],
            offset_dst: layout.start_offset().try_into()?,
            dst_nb0: strides[0],
            dst_nb1: strides[1],
            dst_nb2: strides[2],
            dst_nb3: strides[3],
            value0: value[0],
            value1: value[1],
        };
        self.device.run_compute_3d(
            raw_fill_spirv(self.dtype)?,
            &[VulkanBinding::Storage(&self.buffer)],
            Some(any_as_bytes(&params)),
            ggml_linear_workgroups(count)?,
        )
    }

    // Integer reductions (u8/u32/i64). Mirrors the float reduce structure:
    // multi-dim folds one dim at a time, non-last-dim permutes the reduced
    // dim to the end, last-dim dispatches the Candle-owned integer kernels.
    fn run_int_reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if reduce_dims.len() > 1 {
            let mut current_layout = layout.clone();
            let mut current_shape = layout.dims().to_vec();
            let mut current: Option<Self> = None;
            for &dim in reduce_dims {
                let src = current.as_ref().unwrap_or(self);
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
            // Permute the reduced dim to the last position, materialize
            // contiguously on the GPU, then reduce the last dim.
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
            <Self as BackendStorage>::copy_strided_src(self, &mut permuted, 0, &perm_layout)?;
            let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
            return permuted.run_int_reduce(op, &permuted_layout, &[rank - 1]);
        }
        // Last-dim reduction. Materialize contiguously if needed. Only the
        // sum kernel carries a start-offset field; extrema/argextrema read
        // from element 0, so offset views are materialized for those ops.
        let mut materialized_storage;
        let src;
        let src_layout;
        let contiguous_layout;
        let supports_offset = matches!(op, ReduceOp::Sum);
        if layout.is_contiguous()
            && (layout.start_offset() == 0
                || (supports_offset && layout.start_offset() <= u32::MAX as usize))
        {
            src = self;
            src_layout = layout;
        } else {
            materialized_storage = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized_storage, 0, layout)?;
            contiguous_layout = Layout::contiguous(layout.shape());
            src = &materialized_storage;
            src_layout = &contiguous_layout;
        }
        match op {
            ReduceOp::Sum => src.run_int_sum_rows(src_layout),
            ReduceOp::Max => src.run_int_extrema_last_dim(src_layout, 0),
            ReduceOp::Min => src.run_int_extrema_last_dim(src_layout, 1),
            ReduceOp::ArgMax => src.run_int_argextrema_last_dim(src_layout, 0),
            ReduceOp::ArgMin => src.run_int_argextrema_last_dim(src_layout, 1),
        }
    }

    fn run_int_sum_rows(&self, layout: &Layout) -> Result<Self> {
        if layout.start_offset() > u32::MAX as usize {
            // Offsets beyond the shader's 32-bit offset field are materialized.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized.run_int_sum_rows(&Layout::contiguous(layout.shape()));
        }
        let rank = layout.dims().len();
        let (src_dims, src_strides) = dims4_ggml(layout)?;
        let mut dst_dims_candle = layout.dims().to_vec();
        dst_dims_candle[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims_candle);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, self.dtype)? };

        let mut dst_dims = src_dims;
        dst_dims[0] = 1;
        let dst_strides = contiguous_strides_ggml(dst_dims);
        let rows = src_dims[1] * src_dims[2] * src_dims[3];
        let (ne0_12mp, ne0_12l) = fastdiv_values(src_dims[1] * src_dims[2]);
        let (ne0_1mp, ne0_1l) = fastdiv_values(src_dims[1]);
        let src_offset = layout.start_offset() as u32;
        let params = IntSumRowsParams {
            n_cols: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            misalign_offsets: (src_offset & 0xFFFF) << 16,
            aoffset_ext: src_offset >> 16,
            ne0_12mp,
            ne0_12l,
            ne0_1mp,
            ne0_1l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let name = match self.dtype {
            DType::U8 => "sum_rows_int_u8",
            DType::U32 => "sum_rows_int_u32",
            DType::I64 => "sum_rows_int_i64",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "int sum_rows").bt()),
        };
        let spirv = candle_vulkan_kernels::spirv(name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    fn run_int_extrema_last_dim(&self, layout: &Layout, mode: u32) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            // This kernel has no start-offset field and indexes rows from
            // element 0; materialize any offset/strided view first.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized
                .run_int_extrema_last_dim(&Layout::contiguous(layout.shape()), mode);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, self.dtype)? };
        let params = IntExtremaParams {
            kx: kx.try_into()?,
            ky: rows.try_into()?,
            mode,
            pad: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let name = match self.dtype {
            DType::U8 => "reduce_extrema_int_u8",
            DType::U32 => "reduce_extrema_int_u32",
            DType::I32 => "reduce_extrema_int_i32",
            DType::I64 => "reduce_extrema_int_i64",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "int extrema").bt()),
        };
        let spirv = candle_vulkan_kernels::spirv(name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    fn run_int_argextrema_last_dim(&self, layout: &Layout, mode: u32) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return Ok(unsafe {
                self.device
                    .alloc_uninit(&Shape::from(&[] as &[usize]), DType::U32)?
            });
        }
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            // This kernel has no start-offset field and indexes rows from
            // element 0; materialize any offset/strided view first.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized
                .run_int_argextrema_last_dim(&Layout::contiguous(layout.shape()), mode);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::U32)? };
        let params = IntExtremaParams {
            kx: kx.try_into()?,
            ky: rows.try_into()?,
            mode,
            pad: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let name = match self.dtype {
            DType::U8 => "argextrema_int_u8",
            DType::U32 => "argextrema_int_u32",
            DType::I32 => "argextrema_int_i32",
            DType::I64 => "argextrema_int_i64",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "int argextrema").bt()),
        };
        let spirv = candle_vulkan_kernels::spirv(name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    /// F64 last-dim reduction dispatch.
    fn run_f64_reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if reduce_dims.len() > 1 {
            let mut current_layout = layout.clone();
            let mut current_shape = layout.dims().to_vec();
            let mut current: Option<Self> = None;
            for &dim in reduce_dims {
                let src = current.as_ref().unwrap_or(self);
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
            // Permute the reduced dim to the last position, materialize
            // contiguously on the GPU, then reduce the last dim.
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
                    .alloc_uninit(&Shape::from(perm_shape.clone()), DType::F64)?
            };
            <Self as BackendStorage>::copy_strided_src(self, &mut permuted, 0, &perm_layout)?;
            let permuted_layout = Layout::contiguous(Shape::from(perm_shape));
            return permuted.run_f64_reduce(op, &permuted_layout, &[rank - 1]);
        }
        // Last-dim reduction. Materialize contiguously if needed. Only the
        // sum kernel carries a start-offset field; extrema/argextrema read
        // from element 0, so offset views are materialized for those ops.
        let mut materialized_storage;
        let src;
        let src_layout;
        let contiguous_layout;
        let supports_offset = matches!(op, ReduceOp::Sum);
        if layout.is_contiguous()
            && (layout.start_offset() == 0
                || (supports_offset && layout.start_offset() <= u32::MAX as usize))
        {
            src = self;
            src_layout = layout;
        } else {
            materialized_storage = unsafe { self.device.alloc_uninit(layout.shape(), DType::F64)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized_storage, 0, layout)?;
            contiguous_layout = Layout::contiguous(layout.shape());
            src = &materialized_storage;
            src_layout = &contiguous_layout;
        }
        match op {
            ReduceOp::Sum => src.run_f64_sum_rows(src_layout),
            ReduceOp::Max => src.run_f64_extrema_last_dim(src_layout, 0),
            ReduceOp::Min => src.run_f64_extrema_last_dim(src_layout, 1),
            ReduceOp::ArgMax => src.run_f64_argextrema_last_dim(src_layout, 0),
            ReduceOp::ArgMin => src.run_f64_argextrema_last_dim(src_layout, 1),
        }
    }

    /// F64 last-dim sum reduction using `sum_rows_f64.comp`.
    fn run_f64_sum_rows(&self, layout: &Layout) -> Result<Self> {
        if layout.start_offset() > u32::MAX as usize {
            // Offsets beyond the shader's 32-bit offset field are materialized.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized.run_f64_sum_rows(&Layout::contiguous(layout.shape()));
        }
        let rank = layout.dims().len();
        let (src_dims, src_strides) = dims4_ggml(layout)?;
        let mut dst_dims_candle = layout.dims().to_vec();
        dst_dims_candle[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims_candle);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F64)? };

        let mut dst_dims = src_dims;
        dst_dims[0] = 1;
        let dst_strides = contiguous_strides_ggml(dst_dims);
        let rows = src_dims[1] * src_dims[2] * src_dims[3];
        let (ne0_12mp, ne0_12l) = fastdiv_values(src_dims[1] * src_dims[2]);
        let (ne0_1mp, ne0_1l) = fastdiv_values(src_dims[1]);
        let src_offset = layout.start_offset() as u32;
        let params = IntSumRowsParams {
            n_cols: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            misalign_offsets: (src_offset & 0xFFFF) << 16,
            aoffset_ext: src_offset >> 16,
            ne0_12mp,
            ne0_12l,
            ne0_1mp,
            ne0_1l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("sum_rows_f64")
            .ok_or_else(|| Error::Msg("vulkan shader sum_rows_f64 not generated".into()).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    /// F64 last-dim extrema reduction using `reduce_extrema_f64.comp`.
    fn run_f64_extrema_last_dim(&self, layout: &Layout, mode: u32) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            // This kernel has no start-offset field and indexes rows from
            // element 0; materialize any offset/strided view first.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), DType::F64)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized
                .run_f64_extrema_last_dim(&Layout::contiguous(layout.shape()), mode);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F64)? };
        let params = IntExtremaParams {
            kx: kx.try_into()?,
            ky: rows.try_into()?,
            mode,
            pad: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("reduce_extrema_f64").ok_or_else(|| {
            Error::Msg("vulkan shader reduce_extrema_f64 not generated".into()).bt()
        })?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    /// F64 last-dim arg-extrema reduction using `argextrema_f64.comp`.
    fn run_f64_argextrema_last_dim(&self, layout: &Layout, mode: u32) -> Result<Self> {
        let rank = layout.dims().len();
        if rank == 0 {
            return Ok(unsafe {
                self.device
                    .alloc_uninit(&Shape::from(&[] as &[usize]), DType::U32)?
            });
        }
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            // This kernel has no start-offset field and indexes rows from
            // element 0; materialize any offset/strided view first.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), DType::F64)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized
                .run_f64_argextrema_last_dim(&Layout::contiguous(layout.shape()), mode);
        }
        let kx = *layout.dims().last().unwrap_or(&1);
        let mut dst_dims = layout.dims().to_vec();
        dst_dims[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims);
        let rows = dst_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::U32)? };
        let params = IntExtremaParams {
            kx: kx.try_into()?,
            ky: rows.try_into()?,
            mode,
            pad: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("argextrema_f64")
            .ok_or_else(|| Error::Msg("vulkan shader argextrema_f64 not generated".into()).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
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
                crate::bail!("vulkan backend op reduce got out-of-range dim {dim} for rank {rank}")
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
    fn run_sum_rows(&self, layout: &Layout) -> Result<Self> {
        if layout.start_offset() > u32::MAX as usize {
            // Offsets beyond the shader's 32-bit offset field are materialized.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
            return materialized.run_sum_rows(&Layout::contiguous(layout.shape()));
        }
        let rank = layout.dims().len();
        let (src_dims, src_strides) = dims4_ggml(layout)?;
        let mut dst_dims_candle = layout.dims().to_vec();
        dst_dims_candle[rank - 1] = 1;
        let dst_shape = Shape::from(dst_dims_candle);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, self.dtype)? };

        let mut dst_dims = src_dims;
        dst_dims[0] = 1;
        let dst_strides = contiguous_strides_ggml(dst_dims);
        let rows = src_dims[1] * src_dims[2] * src_dims[3];
        let (ne0_12mp, ne0_12l) = fastdiv_values(src_dims[1] * src_dims[2]);
        let (ne0_1mp, ne0_1l) = fastdiv_values(src_dims[1]);
        let src_offset = layout.start_offset() as u32;
        let params = GgmlSumRowsParams {
            n_cols: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            weight: 1.0,
            misalign_offsets: (src_offset & 0xFFFF) << 16,
            aoffset_ext: src_offset >> 16,
            ne0_12mp,
            ne0_12l,
            ne0_1mp,
            ne0_1l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("sum_rows_f32")
            .ok_or_else(|| Error::Msg("vulkan shader sum_rows_f32 not generated".into()).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    /// Native extrema / arg-extrema reduction over an arbitrary dimension of a
    /// rank<=4 F32/F16/BF16 tensor. One dispatch handles the whole reduction:
    /// the kernel reads the reduced-dim and outer-dim strides directly, so
    /// strided/offset views and non-last dimensions need no materializing
    /// copy, and values are produced directly (no `neg`, no argmax + gather).
    /// Semantics match the CPU `ReduceIndex` fold: strict comparison from the
    /// first row element, lower index wins ties, and a NaN only propagates
    /// when it is the first element of the row.
    fn run_float_extrema_dim(&self, op: ReduceOp, layout: &Layout, dim: usize) -> Result<Self> {
        if layout.shape().elem_count() == 0 {
            return Err(Error::EmptyTensor { op: "reduce" }.bt());
        }
        let is_arg = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        let mode = match op {
            ReduceOp::Max | ReduceOp::ArgMax => 0u32,
            ReduceOp::Min | ReduceOp::ArgMin => 1u32,
            _ => return Err(Error::Msg("vulkan reduce: not an extrema op".into()).bt()),
        };
        let spirv_name = match (is_arg, self.dtype) {
            (false, DType::F32) => "reduce_extrema_f32",
            (false, DType::F16) => "reduce_extrema_f16",
            (false, DType::BF16) => "reduce_extrema_bf16",
            (true, DType::F32) => "reduce_argextrema_f32",
            (true, DType::F16) => "reduce_argextrema_f16",
            (true, DType::BF16) => "reduce_argextrema_bf16",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan reduce").bt()),
        };
        let rank = layout.dims().len();
        let dims = layout.dims();
        let strides = layout.stride();
        let encoded = (|| -> Option<(ReduceExtremaParams, u32)> {
            let n_reduce: u32 = dims[dim].try_into().ok()?;
            if n_reduce == 0 {
                return None;
            }
            let reduce_stride: u32 = strides[dim].try_into().ok()?;
            let src_offset: u32 = layout.start_offset().try_into().ok()?;
            let mut others: Vec<(u32, u32)> = Vec::with_capacity(3);
            let mut rows: u128 = 1;
            let mut max_idx: u128 =
                src_offset as u128 + (n_reduce as u128 - 1) * reduce_stride as u128;
            for i in 0..rank {
                if i == dim {
                    continue;
                }
                let d: u32 = dims[i].try_into().ok()?;
                let s: u32 = strides[i].try_into().ok()?;
                if d == 0 {
                    return None;
                }
                rows = rows.checked_mul(d as u128)?;
                max_idx += (d as u128 - 1) * s as u128;
                others.push((d, s));
            }
            if rows == 0 || rows > u32::MAX as u128 || max_idx > u32::MAX as u128 {
                return None;
            }
            while others.len() < 3 {
                others.push((1, 0));
            }
            let params = ReduceExtremaParams {
                n_reduce,
                reduce_stride,
                src_offset,
                dst_offset: 0,
                n_rows: rows as u32,
                mode,
                n0: others[0].0,
                s0: others[0].1,
                n1: others[1].0,
                s1: others[1].1,
                n2: others[2].0,
                s2: others[2].1,
            };
            Some((params, rows as u32))
        })();
        let (params, rows) = match encoded {
            Some(v) => v,
            None => {
                if !layout.is_contiguous() || layout.start_offset() != 0 {
                    let mut materialized =
                        unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                    <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                    return materialized.run_float_extrema_dim(
                        op,
                        &Layout::contiguous(layout.shape()),
                        dim,
                    );
                }
                return Err(Error::Msg(
                    "vulkan reduce shape exceeds 32-bit kernel indexing".into(),
                )
                .bt());
            }
        };
        let mut dst_dims = dims.to_vec();
        dst_dims[dim] = 1;
        let dst_shape = Shape::from(dst_dims);
        let out_dtype = if is_arg { DType::U32 } else { self.dtype };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, out_dtype)? };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    fn run_reduce_extrema_last_dim(&self, layout: &Layout, op: ReduceOp) -> Result<Self> {
        self.run_float_extrema_dim(op, layout, layout.dims().len() - 1)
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
        let _ops = self.device.lock_ops();
        if matches!(
            self.dtype,
            DType::F16 | DType::BF16 | DType::U8 | DType::I16 | DType::I32 | DType::F8E4M3
        ) {
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape());
            return src_f32.argsort_last_dim_f32(&src_f32_layout, asc, last_dim);
        }
        match self.dtype {
            DType::F32 => {
                self.argsort_last_dim_typed(layout, asc, last_dim, VulkanArgsortDType::F32)
            }
            DType::U32 => {
                self.argsort_last_dim_typed(layout, asc, last_dim, VulkanArgsortDType::U32)
            }
            DType::I64 => {
                self.argsort_last_dim_typed(layout, asc, last_dim, VulkanArgsortDType::I64)
            }
            DType::F64 => {
                self.argsort_last_dim_typed(layout, asc, last_dim, VulkanArgsortDType::F64)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan argsort").bt()),
        }
    }

    fn argsort_last_dim_f32(&self, layout: &Layout, asc: bool, last_dim: usize) -> Result<Self> {
        self.argsort_last_dim_typed(layout, asc, last_dim, VulkanArgsortDType::F32)
    }

    fn argsort_last_dim_typed(
        &self,
        layout: &Layout,
        asc: bool,
        last_dim: usize,
        sort_dtype: VulkanArgsortDType,
    ) -> Result<Self> {
        let expected = match sort_dtype {
            VulkanArgsortDType::F32 => DType::F32,
            VulkanArgsortDType::U32 => DType::U32,
            VulkanArgsortDType::I64 => DType::I64,
            VulkanArgsortDType::F64 => DType::F64,
        };
        if self.dtype != expected {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan argsort").bt());
        }
        let max_offset = if matches!(sort_dtype, VulkanArgsortDType::F64) {
            // f64 sources index u32 words at 2 * element_offset.
            (u32::MAX / 2) as usize
        } else {
            u32::MAX as usize
        };
        if !layout.is_contiguous() || layout.start_offset() > max_offset {
            // Strided views (and offsets beyond the shader field) run on a
            // materialized copy. Contiguous views pass their start offset.
            let mut materialized_argsort =
                unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized_argsort, 0, layout)?;
            return materialized_argsort.argsort_last_dim_typed(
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
        let ncols_padded = next_power_of_two_u32(last_dim, "argsort")?;
        if ncols_padded != last_dim as u32 && !self.device.inner.robust_buffer_access {
            return Err(unsupported(
                "argsort non-power-of-two without robust buffers",
            ));
        }
        let count = argsort_layout.shape().elem_count();
        let nrows = count / last_dim;
        let nrows_u32: u32 = nrows.try_into()?;
        if nrows_u32 == 0 {
            return Ok(unsafe { self.device.alloc_uninit(layout.shape(), DType::U32)? });
        }
        let workgroups_y = nrows_u32
            .min(self.device.inner.max_workgroup_count_y)
            .max(1);
        let dst = unsafe {
            self.device
                .alloc_uninit(argsort_layout.shape(), DType::U32)?
        };
        let ncols_padded_log2 = ncols_padded.trailing_zeros();
        let pipeline_idx = ncols_padded_log2.min(VULKAN_ARGSORT_NUM_PIPELINES - 1);
        let use_small = ncols_padded_log2 <= self.device.inner.max_workgroup_size_log2;
        if !use_small && !self.device.inner.vulkan_memory_model {
            return Err(unsupported("argsort large requires vulkan memory model"));
        }
        let base_params = VulkanArgsortParams {
            ncols: last_dim.try_into()?,
            ncols_padded,
            ncols_padded_log2,
            nrows: nrows_u32,
            order: if asc { 0 } else { 1 },
            outer_start: 0,
            outer_end: 0,
            inner_start: 0,
            inner_end: 0,
            src_offset: layout.start_offset() as u32,
        };

        if use_small {
            let bindings = [
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&dst.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            let spirv_name = match sort_dtype {
                VulkanArgsortDType::F32 => "argsort_f32",
                VulkanArgsortDType::U32 => "argsort_u32",
                VulkanArgsortDType::I64 => "argsort_i64",
                VulkanArgsortDType::F64 => "argsort_f64",
            };
            let spirv = candle_vulkan_kernels::spirv(spirv_name).ok_or_else(|| {
                Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt()
            })?;
            self.device.run_compute_specialized(
                spirv,
                &bindings,
                Some(any_as_bytes(&base_params)),
                (1, workgroups_y, 1),
                Some(&[(0, ncols_padded), (1, ncols_padded_log2)]),
            )?;
            return Ok(dst);
        }

        let tmp_count = (ncols_padded as usize)
            .checked_mul(nrows)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Msg("vulkan backend op argsort tmp overflow".into()).bt())?;
        let tmp_dtype = match sort_dtype {
            VulkanArgsortDType::F32 => DType::I32,
            VulkanArgsortDType::U32 => DType::U32,
            VulkanArgsortDType::I64 => DType::I64,
            VulkanArgsortDType::F64 => DType::F64,
        };
        let tmp_size = byte_len(tmp_dtype, tmp_count, "vulkan argsort tmp")?;
        let tmp = self
            .device
            .create_buffer(tmp_size, "candle-vulkan-argsort-large-tmp")?;
        self.run_argsort_large_pass(
            &self.buffer,
            &tmp,
            &dst.buffer,
            base_params,
            workgroups_y,
            pipeline_idx,
            sort_dtype,
            0,
            ncols_padded_log2.min(self.device.inner.max_workgroup_size_log2),
            0,
            100,
        )?;
        for outer in self.device.inner.max_workgroup_size_log2..ncols_padded_log2 {
            let mut inner = 0;
            while inner <= outer {
                let inner_start = inner;
                let (pass_idx, inner_end) = if outer - inner_start < pipeline_idx {
                    inner = outer + 1;
                    (pipeline_idx, 100)
                } else {
                    inner += 1;
                    (pipeline_idx.saturating_sub(2), inner_start + 1)
                };
                self.run_argsort_large_pass(
                    &self.buffer,
                    &tmp,
                    &dst.buffer,
                    base_params,
                    workgroups_y,
                    pass_idx,
                    sort_dtype,
                    outer,
                    outer + 1,
                    inner_start,
                    inner_end,
                )?;
            }
        }
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_argsort_large_pass(
        &self,
        src: &Arc<VulkanBuffer>,
        tmp: &Arc<VulkanBuffer>,
        dst: &Arc<VulkanBuffer>,
        base_params: VulkanArgsortParams,
        workgroups_y: u32,
        pass_idx: u32,
        sort_dtype: VulkanArgsortDType,
        outer_start: u32,
        outer_end: u32,
        inner_start: u32,
        inner_end: u32,
    ) -> Result<()> {
        let block_size = 1u32 << pass_idx.min(self.device.inner.max_workgroup_size_log2);
        let elems_per_wg = block_size
            .checked_mul(VULKAN_ARGSORT_WG_UNROLL_FACTOR)
            .ok_or_else(|| {
                Error::Msg("vulkan backend op argsort workgroup overflow".into()).bt()
            })?;
        let workgroups_x = base_params.ncols_padded.div_ceil(elems_per_wg).max(1);
        let params = VulkanArgsortParams {
            outer_start,
            outer_end,
            inner_start,
            inner_end,
            ..base_params
        };
        let bindings = [
            VulkanBinding::Storage(src),
            VulkanBinding::Storage(tmp),
            VulkanBinding::Storage(dst),
        ];
        let spirv_name = match sort_dtype {
            VulkanArgsortDType::F32 => "argsort_large_f32",
            VulkanArgsortDType::U32 => "argsort_large_u32",
            VulkanArgsortDType::I64 => "argsort_large_i64",
            VulkanArgsortDType::F64 => "argsort_large_f64",
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (workgroups_x, workgroups_y, 1),
            Some(&[(0, block_size), (1, VULKAN_ARGSORT_WG_UNROLL_FACTOR)]),
        )
    }

    fn run_cumsum_last_dim(&self, layout: &Layout) -> Result<Self> {
        let spirv_name = match self.dtype {
            DType::F32 => "cumsum_f32",
            DType::F16 => "cumsum_f16",
            DType::BF16 => "cumsum_bf16",
            _ => return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan cumsum").bt()),
        };
        if !(layout.is_contiguous() && layout.start_offset() <= u32::MAX as usize) {
            // cumsum kernels take unit strides; non-contiguous views run on a
            // materialized copy. Contiguous views pass their offset through
            // the 32-bit offset fields.
            let mut materialized_cumsum =
                unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            <Self as BackendStorage>::copy_strided_src(self, &mut materialized_cumsum, 0, layout)?;
            return materialized_cumsum.run_cumsum_last_dim(&Layout::contiguous(layout.shape()));
        }
        let cumsum_layout = layout;
        let (src_dims, src_strides) = dims4_ggml(cumsum_layout)?;
        let rows = src_dims[1] * src_dims[2] * src_dims[3];
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let dst_strides = contiguous_strides_ggml(src_dims);
        let (ne0_12mp, ne0_12l) = fastdiv_values(src_dims[1] * src_dims[2]);
        let (ne0_1mp, ne0_1l) = fastdiv_values(src_dims[1]);
        let src_offset = layout.start_offset() as u32;
        let params = GgmlSumRowsParams {
            n_cols: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
            weight: 1.0,
            misalign_offsets: (src_offset & 0xFFFF) << 16,
            aoffset_ext: src_offset >> 16,
            ne0_12mp,
            ne0_12l,
            ne0_1mp,
            ne0_1l,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows, 1, 1),
            Some(&[(0, 128), (1, self.device.inner.subgroup_size), (2, 4)]),
        )?;
        Ok(dst)
    }

    pub fn softmax_last_dim(&self, layout: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.softmax_last_dim_scaled(layout, 1.0)
    }

    /// Softmax over the last dim with the input multiplied by `scale` folded
    /// into the kernel's existing `p.scale` slot. The multiply is applied in
    /// the same place as `x.affine(scale, 0.0)` followed by softmax (one f32
    /// multiply before max/exp), so the result is bit-identical to the
    /// separate affine + softmax passes while saving a full read+write of the
    /// score tensor.
    pub fn softmax_last_dim_scaled(&self, layout: &Layout, scale: f32) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if !layout.is_contiguous() || layout.start_offset() > u32::MAX as usize {
            // Strided views (and offsets beyond the shader field) are
            // materialized first. Contiguous views pass their start offset.
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous_layout = Layout::contiguous(layout.shape().clone());
            return materialized.softmax_last_dim_scaled(&contiguous_layout, scale);
        }
        let rank = layout.dims().len();
        if rank == 0 {
            return self.try_clone(layout);
        }
        let (dims, _) = dims4_ggml(layout)?;
        let count = layout.shape().elem_count();
        let rows = count / layout.dims()[rank - 1];
        let src_offset = layout.start_offset() as u32;
        let native_softmax_name = match self.dtype {
            DType::BF16 if vulkan_spirv_available("soft_max_bf16") => Some("soft_max_bf16"),
            DType::F16
                if dims[0] <= 1088 && vulkan_spirv_available("soft_max_f16_shared_small") =>
            {
                Some("soft_max_f16_shared_small")
            }
            DType::F16 if dims[0] <= 3072 && vulkan_spirv_available("soft_max_f16_shared") => {
                Some("soft_max_f16_shared")
            }
            DType::F16 if vulkan_spirv_available("soft_max_f16") => Some("soft_max_f16"),
            _ => None,
        };
        if let Some(spirv_name) = native_softmax_name {
            let params = GgmlSoftmaxParams {
                kx: dims[0],
                ky: 0,
                ne00: dims[0],
                ne01: dims[1],
                ne02: dims[2],
                ne12: 1,
                ne13: 1,
                nb11: 0,
                nb12: 0,
                nb13: 0,
                scale,
                max_bias: 0.0,
                m0: 0.0,
                m1: 0.0,
                n_head_log2: 0,
                nrows_x: rows.try_into()?,
                has_sinks: 0,
                src_offset,
            };
            // Out-of-place: the softmax kernel is read-only on bindings 0..=2
            // and writes binding 3, so the destination must be a fresh buffer.
            // Binding the input here would overwrite the caller's tensor.
            let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            let bindings = [
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            let spirv = candle_vulkan_kernels::spirv(spirv_name).ok_or_else(|| {
                Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt()
            })?;
            self.device.run_compute_specialized(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (rows.try_into()?, 1, 1),
                Some(&[(0, self.device.inner.subgroup_size)]),
            )?;
            return Ok(dst);
        }
        if matches!(self.dtype, DType::F16 | DType::BF16) {
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape().clone());
            let out_f32 = src_f32.softmax_last_dim_scaled(&src_f32_layout, scale)?;
            let out = out_f32.to_dtype(&src_f32_layout, self.dtype)?;
            return Ok(out);
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan softmax").bt());
        }
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = GgmlSoftmaxParams {
            kx: dims[0],
            ky: 0,
            ne00: dims[0],
            ne01: dims[1],
            ne02: dims[2],
            ne12: 1,
            ne13: 1,
            nb11: 0,
            nb12: 0,
            nb13: 0,
            scale,
            max_bias: 0.0,
            m0: 0.0,
            m1: 0.0,
            n_head_log2: 0,
            nrows_x: rows.try_into()?,
            has_sinks: 0,
            src_offset,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match vulkan_softmax_variant() {
            "shared" if dims[0] <= 1088 && vulkan_spirv_exists("soft_max_f32_shared_small") => {
                "soft_max_f32_shared_small"
            }
            "shared" if dims[0] <= 3072 && vulkan_spirv_exists("soft_max_f32_shared") => {
                "soft_max_f32_shared"
            }
            _ => "soft_max_f32",
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(dst)
    }

    /// In-place F32 softmax over the last dim for full contiguous buffers
    /// whose row length uses the base `soft_max_f32` kernel (`last_dim > 3072`).
    /// The kernel reads each element before its owning thread overwrites it
    /// in a later pass, so binding the same storage for input and output is
    /// safe and bit-identical to [`Self::softmax_last_dim_scaled`]; it saves
    /// one full-size softmax allocation. Unsupported layouts/dtypes error and
    /// callers must fall back to the out-of-place op.
    pub fn softmax_last_dim_scaled_inplace(
        &self,
        layout: &Layout,
        scale: f32,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan softmax inplace").bt());
        }
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            return Err(Error::Msg(
                "vulkan softmax inplace requires a contiguous offset-0 layout".into(),
            )
            .bt());
        }
        let rank = layout.dims().len();
        if rank == 0 {
            return Err(Error::Msg("vulkan softmax inplace requires rank >= 1".into()).bt());
        }
        let count = layout.shape().elem_count();
        let last_dim = layout.dims()[rank - 1];
        if count == 0 || self.count != count {
            return Err(Error::Msg(format!(
                "vulkan softmax inplace requires full non-empty storage (layout elems {count}, storage elems {})",
                self.count
            ))
            .bt());
        }
        if last_dim <= 3072 {
            // Small rows use shared-memory softmax variants whose pass layout
            // is not alias-safe; keep the out-of-place op for those.
            return Err(Error::Msg(format!(
                "vulkan softmax inplace requires last_dim > 3072 (got {last_dim})"
            ))
            .bt());
        }
        let (dims, _) = dims4_ggml(layout)?;
        let rows = count / last_dim;
        let params = GgmlSoftmaxParams {
            kx: dims[0],
            ky: 0,
            ne00: dims[0],
            ne01: dims[1],
            ne02: dims[2],
            ne12: 1,
            ne13: 1,
            nb11: 0,
            nb12: 0,
            nb13: 0,
            scale,
            max_bias: 0.0,
            m0: 0.0,
            m1: 0.0,
            n_head_log2: 0,
            nrows_x: rows.try_into()?,
            has_sinks: 0,
            src_offset: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&self.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("soft_max_f32")
            .ok_or_else(|| Error::Msg("vulkan shader soft_max_f32 not generated".into()).bt())?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(0, self.device.inner.subgroup_size)]),
        )?;
        Ok(Self {
            buffer: self.buffer.clone(),
            device: self.device.clone(),
            count,
            dtype: self.dtype,
        })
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
        let _ops = self.device.lock_ops();
        self.check_same_device(pos, "ggml_rope")?;
        if self.dtype != DType::F32 && self.dtype != DType::F16 && self.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan rope").bt());
        }
        if pos.dtype != DType::I32 {
            return Err(Error::UnsupportedDTypeForOp(pos.dtype, "vulkan rope positions").bt());
        }
        if !pos_layout.is_contiguous() || pos_layout.start_offset() != 0 {
            let mut pos_buf = unsafe { pos.device.alloc_uninit(pos_layout.shape(), pos.dtype)? };
            <Self as BackendStorage>::copy_strided_src(pos, &mut pos_buf, 0, pos_layout)?;
            let pos_contig_l = Layout::contiguous(pos_layout.shape());
            return self.ggml_rope(layout, &pos_buf, &pos_contig_l, n_dims, freq_base, mode);
        }
        let spirv_name = match vulkan_rope_spirv_name(self.dtype, mode) {
            Some(name) => name,
            None => {
                let contiguous = Layout::contiguous(layout.shape().clone());
                let src_f32 = self.to_dtype(layout, DType::F32)?;
                let out_f32 =
                    src_f32.ggml_rope(&contiguous, pos, pos_layout, n_dims, freq_base, mode)?;
                return out_f32.to_dtype(&contiguous, self.dtype);
            }
        };
        // The rope kernels index the source from element 0 (no offset push
        // constant), so strided or offset views are materialized first.
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            let mut materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut materialized, 0, layout)?;
            let contiguous_layout = Layout::contiguous(layout.shape().clone());
            return materialized.ggml_rope(
                &contiguous_layout,
                pos,
                pos_layout,
                n_dims,
                freq_base,
                mode,
            );
        }
        let (dims, strides) = dims4_ggml(layout)?;
        let count = layout.shape().elem_count();
        let rows = count / layout.dims().last().copied().unwrap_or(1).max(1);
        let rows_u32: u32 = rows.try_into()?;
        // Always out-of-place: candle ops never mutate their inputs, and even a
        // contiguous offset-0 tensor may be a view whose buffer is shared with
        // other tensors (fused qkv, residual, caller reuse).
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let dst_strides = contiguous_strides_ggml(dims);
        let theta_scale = freq_base.powf(-2.0 / n_dims as f32);
        let params = VulkanRopeParams {
            rope_mode: mode,
            nrows: rows_u32,
            n_dims: n_dims.try_into()?,
            freq_scale: 1.0,
            freq_base,
            ext_factor: 0.0,
            attn_factor: 1.0,
            corr_dims: [0.0, 0.0],
            theta_scale,
            has_ff: 0,
            sections: [0, 0, 0, 0],
            is_imrope: 0,
            is_back: 0,
            set_rows_stride: 0,
            ne00: dims[0],
            ne01: dims[1],
            ne02: dims[2],
            nb01: strides[1],
            nb02: strides[2],
            nb03: strides[3],
            nb11: dst_strides[1],
            nb12: dst_strides[2],
            nb13: dst_strides[3],
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&pos.buffer),
            VulkanBinding::Storage(&pos.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&pos.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let wg_y = ((n_dims / 2) as u32).div_ceil(256).max(1);
        let groups_x = rows_u32.min(32768);
        let groups_z = rows_u32.div_ceil(32768).max(1);
        self.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (groups_x, wg_y, groups_z),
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
        let _ops = self.device.lock_ops();
        self.check_same_device(alpha, "rms_norm")?;
        // Rank>4 inputs (video latents [B,C,T,H,W] reach this fused kernel
        // through candle-nn RmsNorm on contiguous tensors): the ggml kernel is
        // rank-4, but the norm spans the last dim, so a contiguous flat view
        // [rows, hidden] computes the identical result. Re-enter with it.
        if layout.dims().len() > 4 {
            let mut materialized;
            let src: &Self = if layout.is_contiguous() && layout.start_offset() == 0 {
                self
            } else {
                materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                &materialized
            };
            let hidden = layout.dims()[layout.dims().len() - 1];
            let rows = layout.shape().elem_count() / hidden;
            let flat = Layout::contiguous(Shape::from(vec![rows, hidden]));
            return src.rms_norm(&flat, alpha, alpha_layout, eps);
        }
        // CUDA parity: mixed dtypes and emulated F16/BF16 use a GPU-resident F32 hub.
        let native_rms_eligible = alpha.dtype == self.dtype
            && layout.is_contiguous()
            && layout.start_offset() <= u32::MAX as usize
            && alpha_layout.is_contiguous()
            && alpha_layout.start_offset() <= u32::MAX as usize;
        let native_rms_name = if native_rms_eligible {
            match self.dtype {
                DType::BF16 if vulkan_spirv_available("rms_norm_bf16") => Some("rms_norm_bf16"),
                DType::F16 if vulkan_spirv_available("rms_norm_f16") => Some("rms_norm_f16"),
                _ => None,
            }
        } else {
            None
        };
        if let Some(spirv_name) = native_rms_name {
            let (src_dims, src_strides) = dims4_ggml(layout)?;
            let (alpha_dims, alpha_strides) = dims4_ggml(alpha_layout)?;
            let count = layout.shape().elem_count();
            let dst_strides = contiguous_strides_ggml(src_dims);
            let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
                split_binary_offsets(layout.start_offset(), alpha_layout.start_offset(), 0)?;
            let params = GgmlBinaryParams {
                ne: count.try_into()?,
                ne00: src_dims[0],
                ne01: src_dims[1],
                ne02: src_dims[2],
                ne03: src_dims[3],
                nb00: src_strides[0],
                nb01: src_strides[1],
                nb02: src_strides[2],
                nb03: src_strides[3],
                ne10: alpha_dims[0],
                ne11: alpha_dims[1],
                ne12: alpha_dims[2],
                ne13: alpha_dims[3],
                nb10: alpha_strides[0],
                nb11: alpha_strides[1],
                nb12: alpha_strides[2],
                nb13: alpha_strides[3],
                ne20: src_dims[0],
                ne21: src_dims[1],
                ne22: src_dims[2],
                ne23: src_dims[3],
                nb20: dst_strides[0],
                nb21: dst_strides[1],
                nb22: dst_strides[2],
                nb23: dst_strides[3],
                misalign_offsets,
                aoffset_ext,
                boffset_ext,
                doffset_ext,
                param1: eps,
                param2: 0.0,
                param3: 0,
            };
            // Out-of-place: binding 2 is the destination, so allocate a fresh
            // buffer instead of aliasing the input.
            let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            let bindings = [
                VulkanBinding::Storage(&self.buffer),
                VulkanBinding::Storage(&alpha.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            let spirv = candle_vulkan_kernels::spirv(spirv_name).ok_or_else(|| {
                Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt()
            })?;
            let rows = count / layout.dims()[layout.dims().len() - 1];
            self.device.run_compute_specialized(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (rows.try_into()?, 1, 1),
                Some(&[(1, 1)]),
            )?;
            return Ok(dst);
        }
        if self.dtype != alpha.dtype
            || matches!(self.dtype, DType::F16)
            || matches!(alpha.dtype, DType::F16)
            || self.dtype == DType::BF16
        {
            let out_dtype = self.dtype;
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let alpha_f32 = alpha.to_dtype(alpha_layout, DType::F32)?;
            let src_f32_layout = Layout::contiguous(layout.shape().clone());
            let alpha_f32_layout = Layout::contiguous(alpha_layout.shape().clone());
            let out_f32 = src_f32.rms_norm(&src_f32_layout, &alpha_f32, &alpha_f32_layout, eps)?;
            let out = out_f32.to_dtype(&src_f32_layout, out_dtype)?;
            return Ok(out);
        }
        if self.dtype != DType::F32 || alpha.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan rms_norm").bt());
        }
        if !layout.is_contiguous()
            || !alpha_layout.is_contiguous()
            || layout.start_offset() > u32::MAX as usize
            || alpha_layout.start_offset() > u32::MAX as usize
        {
            let src_shape = layout.shape().clone();
            let alpha_shape = alpha_layout.shape().clone();
            let mut src = unsafe { self.device.alloc_uninit(&src_shape, self.dtype)? };
            let mut alpha_tmp = unsafe { alpha.device.alloc_uninit(&alpha_shape, alpha.dtype)? };
            self.copy_strided_src(&mut src, 0, layout)?;
            alpha.copy_strided_src(&mut alpha_tmp, 0, alpha_layout)?;
            let src_layout = Layout::contiguous(src_shape);
            let alpha_layout = Layout::contiguous(alpha_shape);
            return src.rms_norm(&src_layout, &alpha_tmp, &alpha_layout, eps);
        }
        let (src_dims, src_strides) = dims4_ggml(layout)?;
        let (alpha_dims, alpha_strides) = dims4_ggml(alpha_layout)?;
        let count = layout.shape().elem_count();
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let dst_strides = contiguous_strides_ggml(src_dims);
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(layout.start_offset(), alpha_layout.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: count.try_into()?,
            ne00: src_dims[0],
            ne01: src_dims[1],
            ne02: src_dims[2],
            ne03: src_dims[3],
            nb00: src_strides[0],
            nb01: src_strides[1],
            nb02: src_strides[2],
            nb03: src_strides[3],
            ne10: alpha_dims[0],
            ne11: alpha_dims[1],
            ne12: alpha_dims[2],
            ne13: alpha_dims[3],
            nb10: alpha_strides[0],
            nb11: alpha_strides[1],
            nb12: alpha_strides[2],
            nb13: alpha_strides[3],
            ne20: src_dims[0],
            ne21: src_dims[1],
            ne22: src_dims[2],
            ne23: src_dims[3],
            nb20: dst_strides[0],
            nb21: dst_strides[1],
            nb22: dst_strides[2],
            nb23: dst_strides[3],
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: eps,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&alpha.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("rms_norm_f32")
            .ok_or_else(|| Error::Msg("vulkan shader rms_norm_f32 not generated".into()).bt())?;
        let rows = count / layout.dims()[layout.dims().len() - 1];
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (rows.try_into()?, 1, 1),
            Some(&[(1, 1)]),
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
        let _ops = self.device.lock_ops();
        self.check_same_device(alpha, "layer_norm")?;
        self.check_same_device(beta, "layer_norm")?;
        // Rank>4 inputs: same flat [rows, hidden] collapse as `rms_norm` —
        // the norm spans the last dim and element order is preserved.
        if layout.dims().len() > 4 {
            let mut materialized;
            let src: &Self = if layout.is_contiguous() && layout.start_offset() == 0 {
                self
            } else {
                materialized = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
                <Self as BackendStorage>::copy_strided_src(self, &mut materialized, 0, layout)?;
                &materialized
            };
            let hidden = layout.dims()[layout.dims().len() - 1];
            let rows = layout.shape().elem_count() / hidden;
            let flat = Layout::contiguous(Shape::from(vec![rows, hidden]));
            return src.layer_norm(&flat, alpha, alpha_layout, beta, beta_layout, eps);
        }
        if self.dtype != alpha.dtype
            || self.dtype != beta.dtype
            || !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16)
        {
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
        if !layout.is_contiguous()
            || layout.start_offset() != 0
            || !alpha_layout.is_contiguous()
            || alpha_layout.start_offset() != 0
            || !beta_layout.is_contiguous()
            || beta_layout.start_offset() != 0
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
        let count = layout.shape().elem_count();
        let (dims, _strides) = dims4_ggml(layout)?;
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LayerNormPushConstants {
            ne0: u32,
            eps_bits: u32,
        }

        let pc = LayerNormPushConstants {
            ne0: dims[0],
            eps_bits: eps.to_bits(),
        };

        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&alpha.buffer),
            VulkanBinding::Storage(&beta.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match self.dtype {
            DType::F32 => "layernorm",
            DType::F16 => "layernorm_f16",
            DType::BF16 => "layernorm_bf16",
            _ => unreachable!(),
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let rows = count / dims[0] as usize;
        self.device
            .run_compute(spirv, &bindings, Some(any_as_bytes(&pc)), rows.try_into()?)?;
        Ok(dst)
    }
    /// Fused flash attention: O = softmax(Q * K^T * scale + causal_mask) * V
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn(
        q: &VulkanStorage,
        q_layout: &Layout,
        k: &VulkanStorage,
        k_layout: &Layout,
        v: &VulkanStorage,
        v_layout: &Layout,
        scale: f32,
        causal: bool,
    ) -> Result<VulkanStorage> {
        let _ops = q.device.lock_ops();
        q.check_same_device(k, "flash_attn")?;
        q.check_same_device(v, "flash_attn")?;
        Self::flash_attn_ext(
            q, q_layout, k, k_layout, v, v_layout, None, None, None, None, scale, causal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_ext(
        q: &VulkanStorage,
        q_layout: &Layout,
        k: &VulkanStorage,
        k_layout: &Layout,
        v: &VulkanStorage,
        v_layout: &Layout,
        alibi_slopes: Option<&VulkanStorage>,
        window_size_left: Option<usize>,
        window_size_right: Option<usize>,
        softcap: Option<f32>,
        scale: f32,
        causal: bool,
    ) -> Result<VulkanStorage> {
        let _ops = q.device.lock_ops();
        q.check_same_device(k, "flash_attn_ext")?;
        q.check_same_device(v, "flash_attn_ext")?;
        if let Some(alibi) = alibi_slopes {
            q.check_same_device(alibi, "flash_attn_ext")?;
        }
        use crate::DType;

        // Native compute dtype: F16 / BF16 / F32 inputs dispatch a matching
        // kernel so no lossy conversion or extra copy is needed. BF16 used to
        // be converted to F16, which overflowed values > 65504 and flushed
        // values < 6e-5. Any other input dtype falls back to the F32 kernel.
        let compute_dtype = match q.dtype {
            DType::F16 => DType::F16,
            DType::BF16 => DType::BF16,
            _ => DType::F32,
        };

        let ensure_contiguous =
            |src: &VulkanStorage, l: &Layout| -> Result<(VulkanStorage, Layout)> {
                let storage = if src.dtype == compute_dtype {
                    // Read-only inputs: share the buffer for contiguous
                    // offset-0 views instead of cloning Q/K/V (and the whole
                    // KV cache) on every call.
                    src.materialize_contiguous_readonly(l)?.0
                } else {
                    src.to_dtype(l, compute_dtype)?
                };
                let layout = Layout::contiguous(l.shape().clone());
                Ok((storage, layout))
            };

        let (q_buf, q_l) = ensure_contiguous(q, q_layout)?;
        let (k_buf, k_l) = ensure_contiguous(k, k_layout)?;
        let (v_buf, v_l) = ensure_contiguous(v, v_layout)?;

        let dims_q = q_l.dims();
        let dims_v = v_l.dims();
        let (b, h, seq_q, head_dim) = if dims_q.len() == 4 {
            (dims_q[0], dims_q[1], dims_q[2], dims_q[3])
        } else {
            return Err(Error::Msg("flash_attn expects 4D Q tensor [B,H,S,D]".into()).bt());
        };
        let seq_kv = k_l.dims()[2];
        let head_dim_v = dims_v[3];

        let out_shape = Shape::from_dims(&[b, h, seq_q, head_dim_v]);
        let dst = unsafe { q_buf.device.alloc_uninit(&out_shape, DType::F32)? };

        let alibi_storage = if let Some(alibi) = alibi_slopes {
            if alibi.dtype != DType::F32 {
                Some(alibi.to_dtype(&Layout::contiguous(alibi.count), DType::F32)?)
            } else {
                None
            }
        } else {
            None
        };
        let alibi_ref = alibi_storage.as_ref().or(alibi_slopes).unwrap_or(&dst);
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

        let bindings = [
            VulkanBinding::Storage(&q_buf.buffer),
            VulkanBinding::Storage(&k_buf.buffer),
            VulkanBinding::Storage(&v_buf.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&alibi_ref.buffer),
        ];

        let shader_name = match compute_dtype {
            DType::F16 => "flash_attn_f16",
            DType::BF16 => "flash_attn_bf16",
            _ => "flash_attn",
        };
        let spirv = candle_vulkan_kernels::spirv(shader_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {shader_name} not generated")).bt())?;

        let total_q_rows = (b * h * seq_q) as u32;
        let workgroup_size = 256u32;
        let num_workgroups = total_q_rows.div_ceil(workgroup_size);

        q_buf.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (num_workgroups, 1, 1),
        )?;

        Ok(dst)
    }

    /// Fused flash attention with variable-length sequences (non-paged K/V).
    ///
    /// This is the Vulkan counterpart of `candle-flash-attn`'s CUDA
    /// `flash_attn_varlen` (dense k/v, no block table) and matches its
    /// semantics: `O = softmax(Q @ K^T * softmax_scale + causal_mask) @ V`,
    /// computed per sequence via online softmax over the owning KV range.
    ///
    /// Shapes:
    /// - `q`: `(total_q, h_q, d)` (the receiver, contiguous).
    /// - `k`/`v`: `(total_kv, h_kv, ...)`; the last dim must be contiguous.
    /// - `gqa`: `h_q % h_kv == 0`; q head `n` attends to kv head `n * h_kv / h_q`.
    /// - `cu_seqlens_q`/`cu_seqlens_k`: `I32`, `batch + 1` elements, contiguous,
    ///   cumulative sequence offsets `[0, l1, l1 + l2, ...]`.
    /// - `causal`: within a sequence only keys whose local index `<=` the
    ///   query's local index participate.
    ///
    /// `max_seqlen_q`/`max_seqlen_k` are accepted for signature parity with the
    /// CUDA kernel; correctness only depends on the actual `cu_seqlens` ranges.
    ///
    /// The output has shape `(total_q, h_q, d_v)` and the dtype of `q`
    /// (`F32`/`F16`/`BF16`), matching the CUDA reference.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_varlen(
        &self,
        layout: &Layout, // q: (total_q, h_q, d), contiguous
        k: &Self,
        k_l: &Layout, // (total_kv, h_kv, d)
        v: &Self,
        v_l: &Layout,        // (total_kv, h_kv, d_v)
        cu_seqlens_q: &Self, // I32, batch+1, contiguous
        cu_seqlens_k: &Self, // I32, batch+1, contiguous
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        softmax_scale: f32,
        causal: bool,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(k, "flash_attn_varlen")?;
        self.check_same_device(v, "flash_attn_varlen")?;
        self.check_same_device(cu_seqlens_q, "flash_attn_varlen")?;
        self.check_same_device(cu_seqlens_k, "flash_attn_varlen")?;
        use crate::DType;

        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan flash_attn_varlen").bt());
        }
        if k.dtype != self.dtype || v.dtype != self.dtype {
            return Err(Error::Msg(
                "flash_attn_varlen requires k and v to share the dtype of q".into(),
            )
            .bt());
        }

        let (q, q_l) = self.materialize_contiguous_readonly(layout)?;
        let (k, k_l) = k.materialize_contiguous_readonly(k_l)?;
        let (v, v_l) = v.materialize_contiguous_readonly(v_l)?;

        let dims_q = q_l.dims();
        let dims_k = k_l.dims();
        let dims_v = v_l.dims();
        if dims_q.len() != 3 || dims_k.len() != 3 || dims_v.len() != 3 {
            return Err(Error::Msg(
                "flash_attn_varlen expects 3D tensors q/k/v [rows, heads, head_dim]".into(),
            )
            .bt());
        }
        let (total_q, h_q, head_dim) = (dims_q[0], dims_q[1], dims_q[2]);
        let (total_kv, h_kv, head_dim_k) = (dims_k[0], dims_k[1], dims_k[2]);
        let (total_kv_v, h_kv_v, head_dim_v) = (dims_v[0], dims_v[1], dims_v[2]);
        if head_dim_k != head_dim {
            return Err(Error::Msg(format!(
                "flash_attn_varlen head dim mismatch q ({head_dim}) vs k ({head_dim_k})"
            ))
            .bt());
        }
        if total_kv_v != total_kv || h_kv_v != h_kv {
            return Err(Error::Msg(format!(
                "flash_attn_varlen shape mismatch k ({total_kv}, {h_kv}) vs v ({total_kv_v}, {h_kv_v})"
            ))
            .bt());
        }
        if h_q % h_kv != 0 {
            return Err(Error::Msg(format!(
                "flash_attn_varlen requires h_q ({h_q}) to be a multiple of h_kv ({h_kv})"
            ))
            .bt());
        }

        if cu_seqlens_q.dtype != DType::I32 || cu_seqlens_k.dtype != DType::I32 {
            return Err(
                Error::Msg("flash_attn_varlen requires cu_seqlens_q/k to be I32".into()).bt(),
            );
        }
        let num_seqs_q = cu_seqlens_q.count.checked_sub(1);
        let num_seqs_k = cu_seqlens_k.count.checked_sub(1);
        let (Some(batch_q), Some(batch_k)) = (num_seqs_q, num_seqs_k) else {
            return Err(Error::Msg(
                "flash_attn_varlen requires at least 2 cu_seqlens elements".into(),
            )
            .bt());
        };
        if batch_q != batch_k {
            return Err(Error::Msg(format!(
                "flash_attn_varlen cu_seqlens_q ({batch_q} seqs) and cu_seqlens_k ({batch_k} seqs) mismatch"
            ))
            .bt());
        }
        let batch = batch_q;

        let cu_q_shape = Shape::from_dims(&[cu_seqlens_q.count]);
        let cu_k_shape = Shape::from_dims(&[cu_seqlens_k.count]);
        let (cu_q, _) =
            cu_seqlens_q.materialize_contiguous_readonly(&Layout::contiguous(cu_q_shape))?;
        let (cu_k, _) =
            cu_seqlens_k.materialize_contiguous_readonly(&Layout::contiguous(cu_k_shape))?;

        let out_shape = Shape::from_dims(&[total_q, h_q, head_dim_v]);
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        if total_q == 0 || h_q == 0 {
            return Ok(dst);
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FlashAttnVarLenParams {
            total_q: u32,
            h_q: u32,
            h_kv: u32,
            head_dim: u32,
            head_dim_v: u32,
            num_seqs: u32,
            scale: f32,
            causal: u32,
            max_seqlen_q: u32,
            max_seqlen_k: u32,
        }

        let params = FlashAttnVarLenParams {
            total_q: total_q as u32,
            h_q: h_q as u32,
            h_kv: h_kv as u32,
            head_dim: head_dim as u32,
            head_dim_v: head_dim_v as u32,
            num_seqs: batch as u32,
            scale: softmax_scale,
            causal: if causal { 1 } else { 0 },
            max_seqlen_q: max_seqlen_q as u32,
            max_seqlen_k: max_seqlen_k as u32,
        };

        let bindings = [
            VulkanBinding::Storage(&q.buffer),
            VulkanBinding::Storage(&k.buffer),
            VulkanBinding::Storage(&v.buffer),
            VulkanBinding::Storage(&cu_q.buffer),
            VulkanBinding::Storage(&cu_k.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];

        let shader_name = match self.dtype {
            DType::F32 => "flash_attn_varlen",
            DType::F16 => "flash_attn_varlen_f16",
            DType::BF16 => "flash_attn_varlen_bf16",
            _ => unreachable!("dtype checked above"),
        };
        let spirv = candle_vulkan_kernels::spirv(shader_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {shader_name} not generated")).bt())?;

        // One thread per (q_row, q_head, head_dim_v tile): x -> q_row,
        // y -> q_head, z -> output-dim tile (must match TILE in the shader).
        const V_TILE: u32 = 64;
        let workgroup_size = 256u32;
        let num_workgroups_x = (total_q as u32).div_ceil(workgroup_size);
        let num_tiles = (head_dim_v as u32).div_ceil(V_TILE).max(1);
        q.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (num_workgroups_x, h_q as u32, num_tiles),
        )?;

        Ok(dst)
    }

    /// Paged flash attention with variable-length sequences, the Vulkan
    /// counterpart of candle-flash-attn::flash_attn_with_kvcache (CUDA,
    /// paged mode with a block_table).
    ///
    /// k/v are rank-4 page caches:
    ///   (num_blocks, page_block_size, h_kv, head_dim(_v))
    /// and rows are scattered through physical pages: for local kv row
    /// `k_idx` of sequence b,
    ///   page_idx = k_idx / page_block_size,
    ///   page_row = k_idx % page_block_size,
    ///   block = block_table[b * max_blocks_per_seq + page_idx],
    ///   j_flat = block * page_block_size + page_row.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_paged(
        &self,
        layout: &Layout, // q: (total_q, h_q, d), contiguous
        k: &Self,
        k_l: &Layout, // (num_blocks, page_block_size, h_kv, d)
        v: &Self,
        v_l: &Layout,        // (num_blocks, page_block_size, h_kv, d_v)
        cu_seqlens_q: &Self, // I32, batch+1, contiguous
        cu_seqlens_k: &Self, // I32, batch+1, contiguous
        block_table: &Self,
        block_table_l: &Layout, // I32, (batch, max_blocks_per_seq), last dim contiguous
        page_block_size: usize,
        max_seqlen_q: usize,
        max_seqlen_k: usize,
        softmax_scale: f32,
        causal: bool,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(k, "flash_attn_paged")?;
        self.check_same_device(v, "flash_attn_paged")?;
        self.check_same_device(cu_seqlens_q, "flash_attn_paged")?;
        self.check_same_device(cu_seqlens_k, "flash_attn_paged")?;
        self.check_same_device(block_table, "flash_attn_paged")?;
        use crate::DType;

        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan flash_attn_paged").bt());
        }
        if k.dtype != self.dtype || v.dtype != self.dtype {
            return Err(Error::Msg(
                "flash_attn_paged requires k and v to share the dtype of q".into(),
            )
            .bt());
        }

        let (q, q_l) = self.materialize_contiguous_readonly(layout)?;
        let (k, k_l) = k.materialize_contiguous_readonly(k_l)?;
        let (v, v_l) = v.materialize_contiguous_readonly(v_l)?;

        let dims_q = q_l.dims();
        let dims_k = k_l.dims();
        let dims_v = v_l.dims();
        if dims_q.len() != 3 || dims_k.len() != 4 || dims_v.len() != 4 {
            return Err(Error::Msg(
                "flash_attn_paged expects 3D q [rows, heads, head_dim] and 4D k/v [num_blocks, page_block_size, heads, head_dim]"
                    .into(),
            )
            .bt());
        }
        let (total_q, h_q, head_dim) = (dims_q[0], dims_q[1], dims_q[2]);
        let (num_blocks, k_pbs, h_kv, head_dim_k) = (dims_k[0], dims_k[1], dims_k[2], dims_k[3]);
        let (num_blocks_v, k_pbs_v, h_kv_v, head_dim_v) =
            (dims_v[0], dims_v[1], dims_v[2], dims_v[3]);
        if !page_block_size.is_multiple_of(32) {
            return Err(Error::Msg(format!(
                "flash_attn_paged requires page_block_size to be a multiple of 32 (got {page_block_size})"
            ))
            .bt());
        }
        if k_pbs != page_block_size || k_pbs_v != page_block_size {
            return Err(Error::Msg(format!(
                "flash_attn_paged page_block_size ({page_block_size}) does not match k/v shape ({k_pbs}, {k_pbs_v})"
            ))
            .bt());
        }
        if head_dim_k != head_dim {
            return Err(Error::Msg(format!(
                "flash_attn_paged head dim mismatch q ({head_dim}) vs k ({head_dim_k})"
            ))
            .bt());
        }
        if num_blocks_v != num_blocks || k_pbs_v != k_pbs || h_kv_v != h_kv {
            return Err(Error::Msg(format!(
                "flash_attn_paged shape mismatch k ({num_blocks}, {k_pbs}, {h_kv}) vs v ({num_blocks_v}, {k_pbs_v}, {h_kv_v})"
            ))
            .bt());
        }
        if h_q % h_kv != 0 {
            return Err(Error::Msg(format!(
                "flash_attn_paged requires h_q ({h_q}) to be a multiple of h_kv ({h_kv})"
            ))
            .bt());
        }
        if head_dim > 512 || head_dim_v > 512 {
            return Err(Error::Msg(format!(
                "flash_attn_paged supports head dims up to 512 (got q/k {head_dim}, v {head_dim_v})"
            ))
            .bt());
        }

        if cu_seqlens_q.dtype != DType::I32 || cu_seqlens_k.dtype != DType::I32 {
            return Err(
                Error::Msg("flash_attn_paged requires cu_seqlens_q/k to be I32".into()).bt(),
            );
        }
        let num_seqs_q = cu_seqlens_q.count.checked_sub(1);
        let num_seqs_k = cu_seqlens_k.count.checked_sub(1);
        let (Some(batch_q), Some(batch_k)) = (num_seqs_q, num_seqs_k) else {
            return Err(Error::Msg(
                "flash_attn_paged requires at least 2 cu_seqlens elements".into(),
            )
            .bt());
        };
        if batch_q != batch_k {
            return Err(Error::Msg(format!(
                "flash_attn_paged cu_seqlens_q ({batch_q} seqs) and cu_seqlens_k ({batch_k} seqs) mismatch"
            ))
            .bt());
        }
        let batch = batch_q;

        let bt_dims = block_table_l.dims();
        if block_table.dtype != DType::I32
            || bt_dims.len() != 2
            || bt_dims[0] != batch
            || block_table_l.stride().last().copied() != Some(1)
        {
            return Err(Error::Msg(format!(
                "flash_attn_paged requires block_table to be contiguous I32 (batch={batch}, max_blocks_per_seq), got shape {bt_dims:?}"
            ))
            .bt());
        }
        let max_blocks_per_seq = bt_dims[1];

        let cu_q_shape = Shape::from_dims(&[cu_seqlens_q.count]);
        let cu_k_shape = Shape::from_dims(&[cu_seqlens_k.count]);
        let (cu_q, _) =
            cu_seqlens_q.materialize_contiguous_readonly(&Layout::contiguous(cu_q_shape))?;
        let (cu_k, _) =
            cu_seqlens_k.materialize_contiguous_readonly(&Layout::contiguous(cu_k_shape))?;
        let (block_table, _) = block_table.materialize_contiguous_readonly(block_table_l)?;

        let out_shape = Shape::from_dims(&[total_q, h_q, head_dim_v]);
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        if total_q == 0 || h_q == 0 {
            return Ok(dst);
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FlashAttnPagedParams {
            total_q: u32,
            h_q: u32,
            h_kv: u32,
            head_dim: u32,
            head_dim_v: u32,
            num_seqs: u32,
            scale: f32,
            causal: u32,
            max_seqlen_q: u32,
            max_seqlen_k: u32,
            page_block_size: u32,
            max_blocks_per_seq: u32,
        }

        let params = FlashAttnPagedParams {
            total_q: total_q as u32,
            h_q: h_q as u32,
            h_kv: h_kv as u32,
            head_dim: head_dim as u32,
            head_dim_v: head_dim_v as u32,
            num_seqs: batch as u32,
            scale: softmax_scale,
            causal: if causal { 1 } else { 0 },
            max_seqlen_q: max_seqlen_q as u32,
            max_seqlen_k: max_seqlen_k as u32,
            page_block_size: page_block_size as u32,
            max_blocks_per_seq: max_blocks_per_seq as u32,
        };

        let bindings = [
            VulkanBinding::Storage(&q.buffer),
            VulkanBinding::Storage(&k.buffer),
            VulkanBinding::Storage(&v.buffer),
            VulkanBinding::Storage(&cu_q.buffer),
            VulkanBinding::Storage(&cu_k.buffer),
            VulkanBinding::Storage(&block_table.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];

        let shader_name = match self.dtype {
            DType::F32 => "flash_attn_paged",
            DType::F16 => "flash_attn_paged_f16",
            DType::BF16 => "flash_attn_paged_bf16",
            _ => unreachable!("dtype checked above"),
        };
        let spirv = candle_vulkan_kernels::spirv(shader_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {shader_name} not generated")).bt())?;

        // One thread per (q_row, q_head, head_dim_v tile): x -> q_row,
        // y -> q_head, z -> output-dim tile (must match TILE in the shader).
        const V_TILE: u32 = 64;
        let workgroup_size = 256u32;
        let num_workgroups_x = (total_q as u32).div_ceil(workgroup_size);
        let num_tiles = (head_dim_v as u32).div_ceil(V_TILE).max(1);
        q.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (num_workgroups_x, h_q as u32, num_tiles),
        )?;

        Ok(dst)
    }

    pub fn sigmoid(&self, layout: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype != DType::F32 && self.dtype != DType::F16 && self.dtype != DType::BF16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan sigmoid").bt());
        }
        if self.dtype == DType::BF16 {
            // CUDA parity: emulate via an F32 hub so the BF16 result is computed
            // in f32 precision rather than a dedicated BF16 shader.
            let src_f32 = self.to_dtype(layout, DType::F32)?;
            let src_f32_l = Layout::contiguous(layout.shape().clone());
            let out_f32 = src_f32.sigmoid(&src_f32_l)?;
            let out_l = Layout::contiguous(layout.shape().clone());
            return out_f32.to_dtype(&out_l, DType::BF16);
        }
        let (spirv, kind) = unary_spirv("sigmoid", self.dtype)?;
        match kind {
            VulkanUnaryKind::Head => self.run_unary_head(layout, spirv),
            VulkanUnaryKind::Generic => self.run_unary_generic(layout, spirv),
        }
    }

    fn materialize_contiguous(&self, layout: &Layout) -> Result<(Self, Layout)> {
        if layout.is_contiguous() && layout.start_offset() == 0 {
            return Ok((self.try_clone(layout)?, layout.clone()));
        }
        let mut compact = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        self.copy_strided_src(&mut compact, 0, layout)?;
        Ok((compact, Layout::contiguous(layout.shape())))
    }

    /// Share the underlying buffer `Arc` for a read-only operand (no device
    /// copy) with `count` elements.
    fn share_buffer(&self, count: usize) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            device: self.device.clone(),
            count,
            dtype: self.dtype,
        }
    }

    /// Read-only variant of `materialize_contiguous`: when the source is
    /// already contiguous at offset 0, share the existing buffer Arc instead of
    /// copying the whole tensor. Large read-only sources (embedding tables for
    /// `index_select` / `gather`) previously cloned their full buffer per call.
    fn materialize_contiguous_readonly(&self, layout: &Layout) -> Result<(Self, Layout)> {
        if layout.is_contiguous() && layout.start_offset() == 0 {
            return Ok((
                self.share_buffer(layout.shape().elem_count()),
                layout.clone(),
            ));
        }
        self.materialize_contiguous(layout)
    }

    /// Source materialization for in-place scatter ops: share a contiguous
    /// offset-0 source buffer instead of copying it, unless source and
    /// destination reference the same buffer (the scatter mutates its own
    /// input, so an independent copy is required).
    fn materialize_scatter_src(&self, dst: &Self, layout: &Layout) -> Result<(Self, Layout)> {
        if Arc::ptr_eq(&self.buffer, &dst.buffer) {
            self.materialize_contiguous(layout)
        } else {
            self.materialize_contiguous_readonly(layout)
        }
    }

    fn normalize_index_ids(&self, ids_l: &Layout) -> Result<(Self, Layout)> {
        let (ids, ids_l) = self.materialize_contiguous_readonly(ids_l)?;
        let normalized = match ids.dtype {
            DType::U32 => ids,
            DType::U8 | DType::I64 => ids.to_dtype(&ids_l, DType::U32)?,
            dt => return Err(Error::UnsupportedDTypeForOp(dt, "vulkan index ids").bt()),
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
        let (src, src_l) = self.materialize_contiguous_readonly(src_l)?;
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        if !matches!(
            src.dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I64
                | DType::F64
        ) {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan index_select").bt());
        }
        // Flatten multi-dim ids to 1D: copy to contiguous then use flat count
        let (ids_flat_buf, ids_flat_l) = if ids_l.dims().len() == 1 {
            (None, ids_l.clone())
        } else {
            let total: usize = ids_l.dims().iter().product();
            let flat_shape = Shape::from_dims(&[total]);
            let mut flat = unsafe { ids.device.alloc_uninit(&flat_shape, ids.dtype)? };
            <Self as BackendStorage>::copy_strided_src(&ids, &mut flat, 0, &ids_l)?;
            (Some(flat), Layout::contiguous(flat_shape))
        };
        let ids_len = ids_flat_l.dims()[0];
        let _ = ids_flat_buf; // keep alive
        let left_size: usize = src_l.dims()[..dim].iter().product();
        let right_size: usize = src_l.dims()[dim + 1..].iter().product();
        let src_dim = src_l.dims()[dim];
        let mut dst_dims = src_l.dims().to_vec();
        dst_dims[dim] = ids_len;
        let dst_shape = Shape::from(dst_dims);
        let dst = unsafe { src.device.alloc_uninit(&dst_shape, src.dtype)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(src_l.start_offset(), ids_l.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: (left_size * ids_len * right_size).try_into()?,
            ne00: right_size.try_into()?,
            ne01: src_dim.try_into()?,
            ne02: left_size.try_into()?,
            ne03: 1,
            nb00: 1,
            nb01: right_size.try_into()?,
            nb02: (src_dim * right_size).try_into()?,
            nb03: (src_dim * right_size * left_size).try_into()?,
            ne10: ids_len.try_into()?,
            ne11: left_size.try_into()?,
            ne12: 1,
            ne13: 1,
            nb10: ids_l.stride()[0].try_into()?,
            nb11: 0,
            nb12: 0,
            nb13: 0,
            ne20: right_size.try_into()?,
            ne21: ids_len.try_into()?,
            ne22: left_size.try_into()?,
            ne23: 1,
            nb20: 1,
            nb21: right_size.try_into()?,
            nb22: (ids_len * right_size).try_into()?,
            nb23: (left_size * ids_len * right_size).try_into()?,
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&ids.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match src.dtype {
            DType::F32 => "get_rows_f32_f32",
            // F16 reuses the raw 16-bit row-copy kernel (same uint16_t storage
            // layout as BF16): bit-exact gather with no F16 arithmetic and no
            // whole-source F32 conversion.
            DType::F16 | DType::BF16 => "get_rows_bf16_raw",
            DType::U8 => "get_rows_u8",
            DType::U32 => "get_rows_i32",
            DType::I64 => "get_rows_i64",
            DType::F64 => "get_rows_f64",
            _ => unreachable!(),
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        // get_rows.comp grid-strides over the Y/Z dispatch dimensions, so cap
        // them at the device limits and let the shader cover the remainder.
        let groups_y = u32::try_from(ids_len)?
            .min(src.device.inner.max_workgroup_count_y)
            .max(1);
        let groups_z = u32::try_from(left_size)?
            .min(src.device.inner.max_workgroup_count_z)
            .max(1);
        src.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (right_size.div_ceil(128).try_into()?, groups_y, groups_z),
        )?;
        Ok(dst)
    }

    fn run_gather_last_dim_f32(&self, ids: &Self, src_l: &Layout, ids_l: &Layout) -> Result<Self> {
        let (src, src_l) = self.materialize_contiguous_readonly(src_l)?;
        let (ids, ids_l) = ids.normalize_index_ids(ids_l)?;
        if !matches!(
            src.dtype,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I64
                | DType::F64
        ) {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan gather").bt());
        }
        let rank = src_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(src.dtype, "vulkan gather rank-0").bt());
        }
        // Flatten mismatched-rank ids to 1D
        let (ids_flat_buf, ids_flat_l) = if ids_l.dims().len() == rank {
            (None, ids_l.clone())
        } else {
            let total: usize = ids_l.dims().iter().product();
            let flat_shape = Shape::from_dims(&[total]);
            let mut flat = unsafe { ids.device.alloc_uninit(&flat_shape, ids.dtype)? };
            <Self as BackendStorage>::copy_strided_src(&ids, &mut flat, 0, &ids_l)?;
            (Some(flat), Layout::contiguous(flat_shape))
        };
        let ids_dim = ids_flat_l.dims()[ids_flat_l.dims().len() - 1];
        let left_size: usize = ids_flat_l.dims()[..ids_flat_l.dims().len() - 1]
            .iter()
            .product();
        let _ = ids_flat_buf;
        let src_dim = src_l.dims()[rank - 1];
        let dst_shape = ids_l.shape().clone();
        let dst = unsafe { src.device.alloc_uninit(&dst_shape, src.dtype)? };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) =
            split_binary_offsets(src_l.start_offset(), ids_l.start_offset(), 0)?;
        let params = GgmlBinaryParams {
            ne: (left_size * ids_dim).try_into()?,
            ne00: 1,
            ne01: src_dim.try_into()?,
            ne02: left_size.try_into()?,
            ne03: 1,
            nb00: 1,
            nb01: 1,
            nb02: src_dim.try_into()?,
            nb03: (src_dim * left_size).try_into()?,
            ne10: ids_dim.try_into()?,
            ne11: left_size.try_into()?,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            nb11: ids_dim.try_into()?,
            nb12: 0,
            nb13: 0,
            ne20: 1,
            ne21: ids_dim.try_into()?,
            ne22: left_size.try_into()?,
            ne23: 1,
            nb20: 1,
            nb21: 1,
            nb22: ids_dim.try_into()?,
            nb23: (left_size * ids_dim).try_into()?,
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&ids.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = match src.dtype {
            DType::F32 => "get_rows_f32_f32",
            // F16 uses the raw 16-bit row-copy kernel (same uint16_t storage
            // layout as BF16): bit-exact gather, no F16 arithmetic.
            DType::F16 | DType::BF16 => "get_rows_bf16_raw",
            DType::U8 => "get_rows_u8",
            DType::U32 => "get_rows_i32",
            DType::I64 => "get_rows_i64",
            DType::F64 => "get_rows_f64",
            _ => unreachable!(),
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        // The shader grid-strides over `gl_NumWorkGroups.y/z` (see
        // get_rows.comp), so cap each dispatch dimension at the device limit
        // instead of rejecting or under-dispatching large gathers. Some
        // Vulkan implementations expose only 65535 workgroups on Y/Z, while
        // gathers can legitimately exceed that (e.g. a 1024x1024 image).
        let groups_y = u32::try_from(ids_dim)?
            .min(src.device.inner.max_workgroup_count_y)
            .max(1);
        let groups_z = u32::try_from(left_size)?
            .min(src.device.inner.max_workgroup_count_z)
            .max(1);
        src.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (1, groups_y, groups_z),
        )?;
        Ok(dst)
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
        let (src, src_l) = src.materialize_scatter_src(self, src_l)?;
        // normalize_index_ids shares the ids buffer Arc for contiguous offset-0
        // U32 ids. If ids alias the in-place destination (e.g. scatter_set on a
        // U32 tensor using a view of itself as ids), copy ids so the kernel
        // does not read the memory it concurrently overwrites. `src` is shared
        // only when it does not alias the destination (see
        // materialize_scatter_src).
        let ids = if Arc::ptr_eq(&ids.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            ids.copy_strided_src(&mut copy, 0, &ids_l)?;
            copy
        } else {
            ids
        };
        if !dst_l.is_contiguous() || dst_l.start_offset() != 0 {
            let mut compact = unsafe { self.device.alloc_uninit(dst_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut compact, 0, dst_l)?;
            let dst_cl = Layout::contiguous(dst_l.shape());
            compact.run_scatter_set_last_dim_f32(&dst_cl, &ids, &ids_l, &src, &src_l)?;
            compact.copy_strided_src(self, dst_l.start_offset(), &dst_cl)?;
            return Ok(());
        }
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
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan scatter_set").bt());
        }
        let rank = dst_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan scatter_set rank-0").bt());
        }
        // U8/I64/F64 have no native set_rows kernel yet; keep the F32 hub.
        // F16/BF16 use the native set_rows_{f16,bf16}_i32 kernels below.
        if matches!(self.dtype, DType::U8 | DType::I64 | DType::F64) {
            let mut dst_f32 = self.to_dtype(dst_l, DType::F32)?;
            let src_f32 = src.to_dtype(&src_l, DType::F32)?;
            let dst_f32_layout = Layout::contiguous(dst_l.shape().clone());
            let src_f32_layout = Layout::contiguous(src_l.shape().clone());
            dst_f32.run_scatter_set_last_dim_f32(
                &dst_f32_layout,
                &ids,
                &ids_l,
                &src_f32,
                &src_f32_layout,
            )?;
            *self = dst_f32.to_dtype(&dst_f32_layout, self.dtype)?;
            return Ok(());
        }
        // For matching-rank ids/src, use normal path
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
        // Native set_rows variants: F16/BF16 destinations read an F32 source
        // and write the native 16-bit destination, so only the (typically
        // small) source is converted and the whole destination stays in its
        // native dtype. The F16/BF16 -> F32 conversion is exact.
        let converted_src = if matches!(self.dtype, DType::F16 | DType::BF16) {
            Some(src.to_dtype(&src_l, DType::F32)?)
        } else {
            None
        };
        let native_src = converted_src.as_ref().unwrap_or(&src);
        let native_src_offset = if converted_src.is_some() {
            0
        } else {
            src_l.start_offset()
        };
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) = split_binary_offsets(
            native_src_offset,
            ids_l.start_offset(),
            dst_l.start_offset(),
        )?;
        let params = GgmlBinaryParams {
            ne: (left_size * ids_dim).try_into()?,
            ne00: 1,
            ne01: ids_dim.try_into()?,
            ne02: left_size.try_into()?,
            ne03: 1,
            nb00: 1,
            nb01: 1,
            nb02: ids_dim.try_into()?,
            nb03: (ids_dim * left_size).try_into()?,
            ne10: ids_dim.try_into()?,
            ne11: left_size.try_into()?,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            nb11: ids_dim.try_into()?,
            nb12: 0,
            nb13: 0,
            ne20: 1,
            ne21: dst_dim.try_into()?,
            ne22: left_size.try_into()?,
            ne23: 1,
            nb20: 1,
            nb21: 1,
            nb22: dst_dim.try_into()?,
            nb23: (dst_dim * left_size).try_into()?,
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&native_src.buffer),
            VulkanBinding::Storage(&ids.buffer),
            VulkanBinding::Storage(&self.buffer),
        ];
        // U32/I32 payloads use a dedicated integer set_rows path (bit-identical
        // for both). F16/BF16 write the native 16-bit destination from an F32
        // source. F32 keeps the existing f32 shader.
        let spirv_name = match self.dtype {
            DType::F16 => "set_rows_f16_i32",
            DType::BF16 => "set_rows_bf16_i32",
            DType::U32 | DType::I32 => "set_rows_u32_i32",
            _ => "set_rows_f32_i32",
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let rows: u32 = (left_size * ids_dim).try_into()?;
        // Clamp x to the device limit; set_rows grid-strides.
        let workgroups = rows
            .div_ceil(512)
            .min(self.device.inner.max_workgroup_count_x.max(1));
        self.device
            .run_compute(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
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
        let (src, src_l) = src.materialize_scatter_src(self, src_l)?;
        // Same aliasing guard as scatter_set: shared zero-copy ids must not
        // overlap the destination buffer the kernel updates in place.
        let ids = if Arc::ptr_eq(&ids.buffer, &self.buffer) {
            let mut copy = unsafe { self.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            ids.copy_strided_src(&mut copy, 0, &ids_l)?;
            copy
        } else {
            ids
        };
        if !dst_l.is_contiguous() || dst_l.start_offset() != 0 {
            let mut compact = unsafe { self.device.alloc_uninit(dst_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut compact, 0, dst_l)?;
            let dst_cl = Layout::contiguous(dst_l.shape());
            compact.run_scatter_add_last_dim_f32(&dst_cl, &ids, &ids_l, &src, &src_l)?;
            compact.copy_strided_src(self, dst_l.start_offset(), &dst_cl)?;
            return Ok(());
        }
        // Native: F32 (atomicAdd), F16 (packed-half CAS), U32/U8/I64/F64 via
        // the set_rows_add_ext family (word CAS). BF16 and F8E4M3 have no
        // native scatter-add kernel (set_rows_add.comp only defines SRC_F16);
        // they keep the exact-decode F32 hub below.
        if self.dtype != src.dtype
            || !matches!(
                self.dtype,
                DType::F32 | DType::F16 | DType::U8 | DType::U32 | DType::I64 | DType::F64
            )
        {
            if self.dtype == DType::BF16 && src.dtype == DType::BF16 {
                // GPUEmulated: decode both sides to f32, scatter_add, encode back.
                // Missing native kernel: set_rows_add_bf16_i32 (packed bf16 CAS
                // on u32 words, ABI matching set_rows_add_f16_i32 with
                // A_TYPE=uint16_t, SRC_BF16).
                let mut dst_f32 = self.to_dtype(dst_l, DType::F32)?;
                let src_f32 = src.to_dtype(&src_l, DType::F32)?;
                let contig_dst = Layout::contiguous(dst_l.shape());
                let contig_src = Layout::contiguous(src_l.shape());
                dst_f32.run_scatter_add_last_dim_f32(
                    &contig_dst,
                    &ids,
                    &ids_l,
                    &src_f32,
                    &contig_src,
                )?;
                let encoded = dst_f32.to_dtype(&contig_dst, DType::BF16)?;
                return encoded.copy_strided_src(self, dst_l.start_offset(), &contig_dst);
            }
            if self.dtype == DType::F8E4M3 && src.dtype == DType::F8E4M3 {
                // GPUEmulated: decode both sides to f32, scatter_add, encode back.
                let mut dst_f32 = self.to_dtype(dst_l, DType::F32)?;
                let src_f32 = src.to_dtype(&src_l, DType::F32)?;
                let contig_dst = Layout::contiguous(dst_l.shape());
                let contig_src = Layout::contiguous(src_l.shape());
                dst_f32.run_scatter_add_last_dim_f32(
                    &contig_dst,
                    &ids,
                    &ids_l,
                    &src_f32,
                    &contig_src,
                )?;
                let encoded = dst_f32.to_dtype(&contig_dst, DType::F8E4M3)?;
                return encoded.copy_strided_src(self, dst_l.start_offset(), &contig_dst);
            }
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan scatter_add").bt());
        }
        let rank = dst_l.dims().len();
        if rank == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan scatter_add rank-0").bt());
        }
        // For matching-rank ids/src, use normal path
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
        // `scatter_add` passes ids with the same shape as `src`; `index_add`
        // passes one rank-1 id row shared by every leading row. The shader
        // reads ids through the `nb11` row stride, so the broadcast case is
        // simply a zero row stride.
        let ids_row_stride: usize = if ids_l.dims().len() == rank {
            ids_dim
        } else if ids_l.dims() == [ids_dim] || ids_l.dims().len() == 1 {
            0
        } else {
            return Err(Error::UnsupportedDTypeForOp(
                self.dtype,
                "vulkan scatter_add ids shape mismatch",
            )
            .bt());
        };
        let dst_dim = dst_l.dims()[rank - 1];
        let (misalign_offsets, aoffset_ext, boffset_ext, doffset_ext) = split_binary_offsets(
            src_l.start_offset(),
            ids_l.start_offset(),
            dst_l.start_offset(),
        )?;
        let params = GgmlBinaryParams {
            ne: (left_size * ids_dim).try_into()?,
            ne00: 1,
            ne01: ids_dim.try_into()?,
            ne02: left_size.try_into()?,
            ne03: 1,
            nb00: 1,
            nb01: 1,
            nb02: ids_dim.try_into()?,
            nb03: (ids_dim * left_size).try_into()?,
            ne10: ids_dim.try_into()?,
            ne11: left_size.try_into()?,
            ne12: 1,
            ne13: 1,
            nb10: 1,
            nb11: ids_row_stride.try_into()?,
            nb12: 0,
            nb13: 0,
            ne20: 1,
            ne21: dst_dim.try_into()?,
            ne22: left_size.try_into()?,
            ne23: 1,
            nb20: 1,
            nb21: 1,
            nb22: dst_dim.try_into()?,
            nb23: (dst_dim * left_size).try_into()?,
            misalign_offsets,
            aoffset_ext,
            boffset_ext,
            doffset_ext,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&ids.buffer),
            VulkanBinding::Storage(&self.buffer),
        ];
        let spirv_name = match self.dtype {
            DType::F16 => "set_rows_add_f16_i32",
            DType::U8 => "set_rows_add_u8_i32",
            DType::U32 => "set_rows_add_u32_i32",
            DType::I64 => "set_rows_add_i64_i32",
            DType::F64 => "set_rows_add_f64_i32",
            _ => "set_rows_add_f32_i32",
        };
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        let rows: u32 = (left_size * ids_dim).try_into()?;
        // Clamp x to the device limit; set_rows_add grid-strides.
        let workgroups = rows
            .div_ceil(512)
            .min(self.device.inner.max_workgroup_count_x.max(1));
        self.device
            .run_compute(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
        Ok(())
    }

    /// Dense f32 GEMM with fused bias epilogue (MUL_MAT_ADD). `bias` must be
    /// a contiguous F32 VulkanStorage with `n` elements (one per output
    /// column); the bias-epilogue shader variant adds it at the store site,
    /// removing the separate broadcast-add dispatch per Linear.
    pub fn matmul_bias(
        &self,
        rhs: &Self,
        bias: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(rhs, "matmul_bias")?;
        self.check_same_device(bias, "matmul_bias")?;
        self.run_matmul_f32_bias(rhs, bias, bmnk, lhs_l, rhs_l)
    }

    /// Fused LayerNorm(+affine) -> RoPE kernel (rope_layernorm_f32 SPIR-V):
    /// one 64-lane workgroup per row of the (b, heads, n, head_dim) view.
    /// `self` may be a strided qkv-projection view as long as the last dim is
    /// contiguous; `gamma_beta` is [gamma, beta] contiguous F32 (head_dim
    /// elements each); `cos`/`sin` are contiguous (b, 1, n, head_dim) tables
    /// with the rotate-half negation already folded into sin. Returns a
    /// contiguous F32 (b, heads, n, head_dim) storage, so the caller needs no
    /// follow-up .contiguous() copy. Params travel as push constants.
    pub fn rope_layernorm(
        &self,
        layout: &Layout,
        gamma_beta: &Self,
        cos: &Self,
        sin: &Self,
        apply_norm: bool,
        eps: f32,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(gamma_beta, "rope_layernorm")?;
        self.check_same_device(cos, "rope_layernorm")?;
        self.check_same_device(sin, "rope_layernorm")?;
        if self.dtype != DType::F32
            || gamma_beta.dtype != DType::F32
            || cos.dtype != DType::F32
            || sin.dtype != DType::F32
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan rope_layernorm").bt());
        }
        if layout.dims().len() != 4 {
            return Err(Error::Msg("vulkan rope_layernorm expects rank-4 input".into()).bt());
        }
        let dims = layout.dims();
        let strides = layout.stride();
        let (b, heads, n, ne0) = (dims[0], dims[1], dims[2], dims[3]);
        if ne0 != 64 || strides[3] != 1 {
            return Err(Error::Msg(format!(
                "vulkan rope_layernorm requires contiguous head_dim==64 rows, got ne0={ne0} stride={}",
                strides[3]
            ))
            .bt());
        }
        let dst = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
        let params = RopeLayerNormParams {
            offset_src: layout.start_offset() as u32,
            stride_s0: strides[0] as u32,
            stride_s1: strides[1] as u32,
            stride_s2: strides[2] as u32,
            ne0: ne0 as u32,
            ne1: heads as u32,
            ne2: n as u32,
            ne3: b as u32,
            quarter: (ne0 / 4) as u32,
            apply_norm: apply_norm as u32,
            eps,
            _pad: 0,
        };
        let spirv = candle_vulkan_kernels::spirv("rope_layernorm_f32")
            .ok_or_else(|| Error::Msg("vulkan shader rope_layernorm_f32 not generated".into()))?;
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&gamma_beta.buffer),
            VulkanBinding::Storage(&cos.buffer),
            VulkanBinding::Storage(&sin.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        // One workgroup (64 lanes) per row; split the linear row index across
        // x/y to stay under the 65535 per-dimension workgroup limit (the
        // shader reconstructs row = wid.x + wid.y * num_wg.x).
        let rows = (b * heads * n) as u32;
        if rows == 0 {
            return Ok(dst);
        }
        let wg_x = rows.min(65535);
        let wg_y = rows.div_ceil(wg_x);
        self.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (wg_x, wg_y, 1),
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
        self.run_matmul_f32_inner(rhs, (b, m, n, k), lhs_l, rhs_l, None)
    }

    /// Dense f32 GEMM with fused bias epilogue (MUL_MAT_ADD): bias[n] is added
    /// to every output column inside the matmul kernel, removing the separate
    /// broadcast-add dispatch and its activation-sized round trip after each
    /// Linear. Falls back to the unfused path whenever the bias kernel variant
    /// is unavailable or the promotion/early-exit paths would trigger.
    fn run_matmul_f32_bias(
        &self,
        rhs: &Self,
        bias: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        if self.dtype != DType::F32
            || rhs.dtype != DType::F32
            || bias.dtype != DType::F32
            || bias.count != n
        {
            crate::bail!(
                "matmul_bias requires F32 bias with n elements (got n={n}, count={}, dtype={:?})",
                bias.count,
                bias.dtype
            );
        }
        self.run_matmul_f32_inner(rhs, (b, m, n, k), lhs_l, rhs_l, Some(bias))
    }

    fn run_matmul_f32_inner(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
        bias: Option<&Self>,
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
                self.try_clone(lhs_l)?
            };
            let rhs = if rhs.dtype != promote_to {
                rhs.to_dtype(rhs_l, promote_to)?
            } else {
                rhs.try_clone(rhs_l)?
            };
            let flat_lhs = Layout::contiguous(lhs_l.shape().clone());
            let flat_rhs = Layout::contiguous(rhs_l.shape().clone());
            return lhs.run_matmul_f32(&rhs, (b, m, n, k), &flat_lhs, &flat_rhs);
        }
        // BF16/F16: dispatch directly to the native input-dtype kernels
        // (`matmul_bf16_fp32` / `matmul_f16_fp32`), which bind the ORIGINAL
        // low-precision operands and accumulate in f32. Previously BF16 (and
        // earlier F16) upconverted BOTH operands to F32 via `to_dtype` (an f32
        // copy of e.g. a [n, k] Linear weight on EVERY forward) and ran the
        // f32 GEMM before casting back. Keep f32 accumulation for numeric
        // parity with the cpu/wgpu reference; the f32 kernel output is cast
        // back to the input dtype at the end of this function.
        if self.dtype != DType::F32
            && self.dtype != DType::F16
            && self.dtype != DType::BF16
            && self.dtype != DType::F64
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan matmul").bt());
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
            let lhs = self.materialize_rank_gt4_matmul_operand(lhs_l, b, m, k)?;
            let rhs = rhs.materialize_rank_gt4_matmul_operand(rhs_l, b, k, n)?;
            let lhs_flat_l = Layout::contiguous(Shape::from(vec![b, m, k]));
            let rhs_flat_l = Layout::contiguous(Shape::from(vec![b, k, n]));
            return lhs.run_matmul_f32(&rhs, (b, m, n, k), &lhs_flat_l, &rhs_flat_l);
        }
        if rank != rhs_l.dims().len() || rank < 2 {
            return Err(unsupported("matmul rank"));
        }
        // For rank > 4: flatten batch dims to (batch, m, k) and dispatch as rank-3
        // The rank > 4 block above already handles this when b matches.
        // If we reach here with rank > 4, the batch dims don't match — reject.
        if b != lhs_l.dims()[..rank - 2].iter().product::<usize>() {
            return Err(unsupported("matmul batch"));
        }

        let mut lhs_contiguous = None;
        let lhs_broadcast_batch = Self::matmul_lhs_broadcast_batch(lhs_l);
        let (lhs, lhs_layout) = if lhs_broadcast_batch {
            (self, lhs_l.clone())
        } else if lhs_l.is_contiguous() && lhs_l.start_offset() == 0 {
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

        // B13: m==1 batched attention CONTEXT matmul with V in its NATURAL
        // (batch, k, n) layout — reduce over the outer k (kv), output over the
        // inner n (head_dim). Reading V natively skips the generic per-step
        // (batch, n, k) V-transpose materialization below (the pp4096 residual).
        // Only fires when the RHS is a batch of contiguous (k, n) blocks (native
        // layout, including a `narrow`ed grown cache whose batch stride is the
        // capacity stride): the SCORE matmul's key^T view has a strided inner dim
        // and never matches batched_gemv_inner_contiguous (so it keeps its own
        // dispatch below), as do every non-natural shape.
        if rank > 2
            && self.dtype == DType::F32
            && m == 1
            && !vulkan_dense_gemm_prefers_tiled(m, n, k)
            && lhs_l.dims()[..rank - 2] == rhs_l.dims()[..rank - 2]
            && lhs_layout.is_contiguous()
            && lhs_layout.start_offset() == 0
            && Self::batched_gemv_inner_contiguous(rhs_l)
        {
            let dst = lhs.run_ctx_gemv_f32(rhs, &lhs_layout, rhs_l, b, m, n, k)?;
            drop(lhs_contiguous);
            return Ok(dst);
        }

        // B40: m == 1 rank-2 GEMV with an N-major (k, n) RHS. Reading the
        // weight in place avoids the (n, k) transpose copy below; the fast
        // path requires n contiguous (stride[1] == 1), row stride >= n and
        // 32-bit kernel indexing. K-major RHS layouts (including a transposed
        // (n, k) weight view, stride[0] == 1) do not match and keep their
        // existing GEMV path unchanged.
        let rhs_nmajor_m1 = rank == 2
            && b == 1
            && m == 1
            && matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16)
            && lhs_layout.is_contiguous()
            && lhs_layout.start_offset() == 0
            && rhs_l.dims()[0] == k
            && rhs_l.dims()[1] == n
            && k > 0
            && n > 0
            && rhs_l.stride()[1] == 1
            && rhs_l.stride()[0] >= n
            && (bias.is_none() || self.dtype == DType::F32)
            && {
                let u32_max = u32::MAX as usize;
                let stride_a = lhs_layout.stride()[1];
                let stride_b = rhs_l.stride()[0];
                let offset_a = lhs_layout.start_offset();
                let offset_b = rhs_l.start_offset();
                let max_a = (k - 1)
                    .checked_mul(stride_a)
                    .and_then(|v| offset_a.checked_add(v));
                let max_b = (k - 1)
                    .checked_mul(stride_b)
                    .and_then(|v| offset_b.checked_add(v))
                    .and_then(|v| v.checked_add(n - 1));
                k <= u32_max
                    && n <= u32_max
                    && stride_a <= u32_max
                    && stride_b <= u32_max
                    && offset_a <= u32_max
                    && offset_b <= u32_max
                    && matches!(max_a, Some(v) if v <= u32_max)
                    && matches!(max_b, Some(v) if v <= u32_max)
                    && (n.div_ceil(32) as u64)
                        <= self.device.inner.max_workgroup_count_x.max(1) as u64
            };
        if rhs_nmajor_m1 {
            let dst = lhs.run_gemv_nmajor(rhs, &lhs_layout, rhs_l, b, m, n, k, bias)?;
            drop(lhs_contiguous);
            return Ok(dst);
        }

        // Virtual B^T: bind contiguous physical (K,N) as A without materializing
        // a full n×k transpose. Big win on tall/wide (avoids 4096² copies); on
        // large squares the aligned K-contiguous path still wins after a cheap
        // materialize, so only enable when one output dim is skinny.
        // Measured: materializing 4096² for tall is ~4× slower than virtual+cm1.
        //
        // K must be a multiple of the VIRTUAL_BT panel (BK=64): the virtual
        // coopmat kernel loads B (candle LHS) with unguarded vec4 loads (a
        // partial final panel reads the next row's values — silent corruption,
        // e.g. (1025,64,1025) max_abs ~2e2), and the scalar-B virtual variant
        // assumes pair indexing that its LOAD_VEC_BATCH_B=1 override breaks.
        // K-edge shapes are handled correctly by the regular unaligned tiles.
        let rhs_virtual_bt = self.dtype == DType::F32
            && vulkan_dense_gemm_prefers_tiled(m, n, k)
            && m >= 64
            && n >= 64
            && k >= 64
            && k.is_multiple_of(64)
            // The virtual fp32 kernel loads B with unguarded vec4 rows along
            // the BN tile, so candle M (params.N) must fill whole 64-row tiles.
            && m.is_multiple_of(64)
            && (vulkan_virtual_bt_all() || (m.min(n) < 256 && m.max(n) >= 512))
            && rhs_l.is_contiguous()
            && rhs_l.start_offset() == 0
            && rhs_l.dims().len() == rank
            && rhs_l.dims()[rank - 2] == k
            && rhs_l.dims()[rank - 1] == n
            && (vulkan_spirv_exists("matmul_f32_f32_virtual_cm1")
                || vulkan_spirv_exists("matmul_f32_f32_virtual_fp32"));

        let rhs_t_src_layout = rhs_l.transpose(rank - 2, rank - 1)?;
        // m == 1 batched-GEMV SCORE path (dispatched below for rank > 2): when the
        // RHS is a batch of contiguous (n, k) blocks but the batch stride is
        // non-compact (a `narrow`ed grown KV-cache backing buffer), keep the strided
        // transpose view instead of materializing a full B^T copy — the single-
        // dispatch GEMV reads it directly via the `batch_stride` push-constant. A
        // fully-contiguous view takes the `other` branch; any genuinely intra-block
        // strided view fails and falls back to the generic materialize (correct,
        // slower).
        let m1_batched_inner_contig = rank > 2
            && self.dtype == DType::F32
            && m == 1
            && !vulkan_dense_gemm_prefers_tiled(m, n, k)
            && Self::batched_gemv_inner_contiguous(&rhs_t_src_layout)
            && lhs_l.dims()[..rank - 2] == rhs_l.dims()[..rank - 2]
            && lhs_layout.is_contiguous()
            && lhs_layout.start_offset() == 0;
        let rhs_t_contiguous = if rhs_virtual_bt
            || m1_batched_inner_contig
            || (rhs_t_src_layout.is_contiguous() && rhs_t_src_layout.start_offset() == 0)
        {
            None
        } else {
            let rhs_t_shape = rhs_t_src_layout.shape().clone();
            let mut tmp = unsafe { rhs.device.alloc_uninit(&rhs_t_shape, rhs.dtype)? };
            rhs.copy_strided_src(&mut tmp, 0, &rhs_t_src_layout)?;
            Some(tmp)
        };
        let (rhs_t, rhs_t_layout) = if rhs_virtual_bt {
            // Physical (...,K,N) — virtual B^T via stride_a = N in the shader.
            (rhs, rhs_l.clone())
        } else if let Some(rhs_t_contiguous) = rhs_t_contiguous.as_ref() {
            (
                rhs_t_contiguous,
                Layout::contiguous(rhs_t_src_layout.shape().clone()),
            )
        } else {
            (rhs, rhs_t_src_layout.clone())
        };

        let lhs_stride = lhs_layout.stride();
        let dst_shape = Shape::from(vec![b, m, n]);
        if rank == 2 && self.dtype == DType::F32 && m == 1 && m <= VULKAN_MUL_MAT_VEC_MAX_COLS {
            let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
            let params = VulkanMatVecParams {
                ncols: k.try_into()?,
                stride_a: k.try_into()?,
                stride_b: lhs_stride[rank - 2].try_into()?,
                stride_d: n.try_into()?,
                batch_stride_a: 0,
                batch_stride_b: k.try_into()?,
                batch_stride_d: n.try_into()?,
                fusion_flags: 0,
                base_work_group_y: 0,
                ne02: 1,
                ne12: 1,
                broadcast2: 1,
                broadcast3: 1,
            };
            let bindings = [
                VulkanBinding::Storage(&rhs_t.buffer),
                VulkanBinding::Storage(&lhs.buffer),
                VulkanBinding::Storage(&dst.buffer),
                VulkanBinding::Storage(&dst.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            let dmmv_workgroup = vulkan_dmmv_workgroup(&self.device, GgmlDType::F32, n, k, false);
            let spirv_name = vulkan_dmmv_shader_name(
                &self.device,
                GgmlDType::F32,
                "mul_mat_vec_f32_f32_f32",
                dmmv_workgroup,
            );
            let spirv = candle_vulkan_kernels::spirv(&spirv_name).ok_or_else(|| {
                Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt()
            })?;
            let block_size = vulkan_dmmv_block_size(&self.device, GgmlDType::F32, dmmv_workgroup);
            let rows_per_group = 1u32;
            let spec = [(0, block_size), (1, rows_per_group), (2, m.try_into()?)];
            let use_dmmv_subgroups = vulkan_dmmv_use_subgroups(&self.device, GgmlDType::F32);
            let required_subgroup_size = if use_dmmv_subgroups {
                Some(vulkan_dmmv_subgroup_size(&self.device))
            } else {
                None
            };
            self.device.run_compute_specialized_with_options(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (n.div_ceil(rows_per_group as usize).try_into()?, 1, 1),
                Some(&spec),
                use_dmmv_subgroups,
                required_subgroup_size,
            )?;
            drop(lhs_contiguous);
            return Ok(dst);
        }
        if rank == 2
            && self.dtype == DType::BF16
            && m == 1
            && b == 1
            && lhs_layout.is_contiguous()
            && lhs_layout.start_offset() == 0
            && rhs_t_layout.is_contiguous()
            && rhs_t_layout.start_offset() == 0
        {
            // Decode weight matmuls on BF16: the native BF16 tile kernel
            // (`matmul_bf16_fp32`) reads the original weight without an F32
            // copy but wastes 63/64 of the M tile on m == 1. Convert only the
            // tiny [1, k] activation to F32 (k elements) and dispatch the
            // native BF16-weight / F32-activation matvec
            // (`mul_mat_vec_bf16_f32_f32`), which accumulates in F32 and
            // produces the same F32 result before the final cast to BF16.
            let dmmv_workgroup = VulkanDmmvWorkgroup::Subgroup;
            let spirv_name = vulkan_dmmv_shader_name(
                &self.device,
                GgmlDType::BF16,
                "mul_mat_vec_bf16_f32_f32",
                dmmv_workgroup,
            );
            if let Some(spirv) = candle_vulkan_kernels::spirv(&spirv_name) {
                let lhs_f32 = lhs.to_dtype(&lhs_layout, DType::F32)?;
                let lhs_f32_l = Layout::contiguous(lhs_layout.shape().clone());
                let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
                let params = VulkanMatVecParams {
                    ncols: k.try_into()?,
                    stride_a: k.try_into()?,
                    stride_b: lhs_f32_l.stride()[0].try_into()?,
                    stride_d: n.try_into()?,
                    batch_stride_a: 0,
                    batch_stride_b: k.try_into()?,
                    batch_stride_d: n.try_into()?,
                    fusion_flags: 0,
                    base_work_group_y: 0,
                    ne02: 1,
                    ne12: 1,
                    broadcast2: 1,
                    broadcast3: 1,
                };
                let bindings = [
                    VulkanBinding::Storage(&rhs_t.buffer),
                    VulkanBinding::Storage(&lhs_f32.buffer),
                    VulkanBinding::Storage(&dst.buffer),
                    VulkanBinding::Storage(&dst.buffer),
                    VulkanBinding::Storage(&dst.buffer),
                ];
                let block_size =
                    vulkan_dmmv_block_size(&self.device, GgmlDType::BF16, dmmv_workgroup);
                let rows_per_group = 1u32;
                let spec = [(0, block_size), (1, rows_per_group), (2, m.try_into()?)];
                let use_dmmv_subgroups = vulkan_dmmv_use_subgroups(&self.device, GgmlDType::BF16);
                let required_subgroup_size = if use_dmmv_subgroups {
                    Some(vulkan_dmmv_subgroup_size(&self.device))
                } else {
                    None
                };
                self.device.run_compute_specialized_with_options(
                    spirv,
                    &bindings,
                    Some(any_as_bytes(&params)),
                    (n.div_ceil(rows_per_group as usize).try_into()?, 1, 1),
                    Some(&spec),
                    use_dmmv_subgroups,
                    required_subgroup_size,
                )?;
                drop(lhs_f32);
                drop(lhs_contiguous);
                let out_l = Layout::contiguous(dst_shape);
                return dst.to_dtype(&out_l, DType::BF16);
            }
        }
        if rank == 2
            && self.dtype == DType::F16
            && m == 1
            && b == 1
            && lhs_layout.is_contiguous()
            && rhs_t_layout.is_contiguous()
        {
            // Decode weight matmuls (qkv/o/gate/up/down/lm_head) are m == 1 on F16
            // activations with F16 [n, k] weights. The generic F16 tile kernel wastes
            // M-tiles on m == 1, so route to the dedicated coalesced GEMV. Accumulates
            // in F32 (matches the `matmul_f16_fp32` output dtype).
            let dst = lhs.run_batched_gemv_f16(rhs_t, &lhs_layout, &rhs_t_layout, b, m, n, k)?;
            drop(lhs_contiguous);
            return Ok(dst);
        }
        if rank == 2
            && self.dtype == DType::F32
            && m > 1
            && !vulkan_dense_gemm_prefers_tiled(m, n, k)
        {
            let dst = lhs.run_rank2_matmul_f32_via_batched_matvec(rhs_t, m, n, k)?;
            drop(lhs_contiguous);
            return Ok(dst);
        }
        if rank > 2
            && self.dtype == DType::F32
            && m == 1
            && !lhs_broadcast_batch
            && lhs_l.dims()[..rank - 2] == rhs_l.dims()[..rank - 2]
            && !vulkan_dense_gemm_prefers_tiled(m, n, k)
        {
            // m == 1 batched (attention score/ctx shapes): run every batch in ONE
            // GEMV dispatch instead of one per-head alloc/copy/dispatch. The guard
            // requires a batch of contiguous (n, k) blocks (see
            // `batched_gemv_inner_contiguous`); the batch stride may be non-compact
            // (a `narrow`ed grown cache) since the shader reads it as a push-constant.
            // Any genuinely intra-block-strided view falls back to the per-batch
            // path below (still correct, just slower).
            if lhs_layout.is_contiguous() && Self::batched_gemv_inner_contiguous(&rhs_t_layout) {
                let dst =
                    lhs.run_batched_gemv_f32(rhs_t, &lhs_layout, &rhs_t_layout, b, m, n, k)?;
                drop(lhs_contiguous);
                return Ok(dst);
            }
            let dst = lhs.run_batched_matmul_f32_via_rank2_batches(
                &lhs_layout,
                rhs_t,
                &rhs_t_layout,
                b,
                m,
                n,
                k,
            )?;
            drop(lhs_contiguous);
            return Ok(dst);
        }
        let rhs_t_stride = rhs_t_layout.stride();
        let bs02 = if rank >= 3 {
            lhs_layout.dims()[rank - 3]
        } else {
            1
        };
        let lhs_stride_batch_inner = if rank >= 3 {
            lhs_stride[rank - 3]
        } else {
            m * k
        };
        let rhs_stride_batch_inner = if rank >= 3 {
            rhs_t_stride[rank - 3]
        } else {
            n * k
        };
        let bs03 = if rank >= 4 {
            lhs_layout.dims()[rank - 4]
        } else {
            1
        };
        let lhs_stride_batch_outer = if rank >= 4 {
            lhs_stride[rank - 4]
        } else {
            b * m * k
        };
        let rhs_stride_batch_outer = if rank >= 4 {
            rhs_t_stride[rank - 4]
        } else {
            b * n * k
        };

        if self.dtype == DType::F64 {
            let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F64)? };
            let params = VulkanF64MatmulParams {
                offset_src0: 0,
                offset_src1: lhs_layout.start_offset().try_into()?,
                offset_dst: 0,
                m: n.try_into()?,
                n: m.try_into()?,
                k: k.try_into()?,
                stride_01: k.try_into()?,
                stride_11: lhs_stride[rank - 2].try_into()?,
                stride_02: rhs_stride_batch_inner.try_into()?,
                stride_12: lhs_stride_batch_inner.try_into()?,
                stride_03: rhs_stride_batch_outer.try_into()?,
                stride_13: lhs_stride_batch_outer.try_into()?,
                bs02: bs02.try_into()?,
                bs03: bs03.try_into()?,
                broadcast2: 1,
                broadcast3: 1,
            };
            let bindings = [
                VulkanBinding::Storage(&rhs_t.buffer),
                VulkanBinding::Storage(&lhs.buffer),
                VulkanBinding::Storage(&dst.buffer),
            ];
            let spirv = candle_vulkan_kernels::spirv("matmul_f64")
                .ok_or_else(|| Error::Msg("vulkan shader matmul_f64 not generated".into()).bt())?;
            let total = b * m * n;
            // Clamp x to the device limit; matmul_f64 grid-strides.
            let workgroups = u32::try_from(total.div_ceil(256))?
                .min(self.device.inner.max_workgroup_count_x.max(1));
            self.device
                .run_compute(spirv, &bindings, Some(any_as_bytes(&params)), workgroups)?;
            drop(lhs_contiguous);
            return Ok(dst);
        }

        let dst_compute_dtype = if matches!(self.dtype, DType::BF16 | DType::F16) {
            DType::F32
        } else {
            self.dtype
        };
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, dst_compute_dtype)? };
        // Contiguous B^T: stride_a = K. Virtual BT from physical (K,N): stride_a = N.
        let stride_a_val = if rhs_virtual_bt { n } else { k };
        // Padded-B tall GEMM: candle M is not a 64-tile multiple but the A
        // side is fully tiled (candle N % 128 == 0) and K is BK-aligned. Pad
        // the candle-LHS (ggml B, indexed [n * stride_b + k] with
        // stride_b = K) row COUNT up to the next BN=64 multiple so the whole
        // GEMM can take an ALIGNED tile kernel — unguarded vec4 A and B
        // loads:
        //  - F32: exact scalar FFMA in the aligned F32 kernel
        //    (`matmul_f32_f32_aligned_fp32`; the guarded-B variant loses the
        //    win, and the TF32 coopmat MMA is precision-reduced).
        //  - F16: on core-`shaderFloat16` devices this may select
        //    `matmul_f16_aligned_cm1` (coopmat) or `matmul_f16_aligned`
        //    (native); on vendor-extension-only GCN (e.g. RX 570) it selects
        //    `matmul_f16_aligned_fp32` (the faster F32-compute fallback).
        // The pad is junk rows past M: each output column reads only its own
        // B row, and store guards (p.N = real M) never write their outputs —
        // the dense (n, m) dst needs no tail copy and no zero-fill. The pad
        // copy itself is one contiguous region. Measured 24.1ms -> ~14.5ms on
        // linear_large (17424x768x3072, RTX 3060).
        let f32_aligned = m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(32);
        let pad_lhs_to_64 = rank == 2
            && matches!(self.dtype, DType::F32 | DType::F16)
            && !f32_aligned
            && !rhs_virtual_bt
            && k.is_multiple_of(32)
            && n.is_multiple_of(128)
            && m >= 512
            && n >= 512
            && k >= 512
            && !m.is_multiple_of(64);
        let mut padded_lhs = None;
        let padded_m = if pad_lhs_to_64 {
            let m_pad = m.div_ceil(64) * 64;
            let mut tmp = unsafe {
                self.device
                    .alloc_uninit(&Shape::from((m_pad, k)), self.dtype)?
            };
            lhs.copy2d(
                &mut tmp,
                m,
                k,
                lhs_stride[rank - 2],
                k,
                lhs_layout.start_offset(),
                0,
            )?;
            padded_lhs = Some(tmp);
            m_pad
        } else {
            m
        };
        let params = VulkanMatmulParams {
            m: n.try_into()?,
            n: m.try_into()?,
            k: k.try_into()?,
            stride_a: stride_a_val.try_into()?,
            stride_b: lhs_stride[rank - 2].try_into()?,
            stride_d: n.try_into()?,
            batch_stride_a: rhs_stride_batch_inner.try_into()?,
            batch_stride_b: lhs_stride_batch_inner.try_into()?,
            batch_stride_d: (m * n).try_into()?,
            base_work_group_z: 0,
            num_batches: b.try_into()?,
            k_split: k.try_into()?,
            ne02: bs02.try_into()?,
            ne12: bs02.try_into()?,
            broadcast2: 1,
            broadcast3: 1,
            padded_n: padded_m.try_into()?,
        };
        let mut bindings = vec![
            VulkanBinding::Storage(&rhs_t.buffer),
            VulkanBinding::Storage(padded_lhs.as_ref().map_or(&lhs.buffer, |p| &p.buffer)),
            VulkanBinding::Storage(&dst.buffer),
        ];
        if let Some(bias) = bias {
            bindings.push(VulkanBinding::Storage(&bias.buffer));
        } // Prefer the aligned tiled variant when M/N are multiples of the 64x64
          // tile and K is a multiple of 32 — this matches ggml-vulkan's aligned
          // GEMM path and avoids residual edge handling overhead.
          // Virtual BT forces the unaligned virtual kernel (strided-K A loads).
        let spirv_name = match self.dtype {
            // Tall-skinny virtual B^T: prefer coopmat when available.
            //
            // The cm1 variants stage A/B through f16 and run the f16-input
            // coopmat MMA, so plain f32 inputs lose ~10-bit mantissa
            // precision. The exact fp32 virtual kernel is therefore the
            // default; the tensor-core variant requires the same opt-in as
            // the other f32 cm1 variants
            // (CANDLE_VULKAN_F32_UNALIGNED_COOPMAT=1).
            DType::F32
                if rhs_virtual_bt
                    && self.device.inner.cooperative_matrix
                    && vulkan_unaligned_f32_coopmat_enabled()
                    && vulkan_spirv_exists("matmul_f32_f32_virtual_cm1") =>
            {
                "matmul_f32_f32_virtual_cm1"
            }
            DType::F32 if rhs_virtual_bt => "matmul_f32_f32_virtual_fp32",
            // Cooperative-matrix path (Ampere+): f16 A/B → f32 C (same mixed
            // precision as WGPU coop). Skip tiny squares (64³) for tight abs tols.
            //
            // f16 A/B also reduces plain f32 inputs to ~10-bit mantissa
            // precision (measured ~7.5e-3 logit drift on resnet18 im2col
            // shapes), so keep the exact fp32 aligned tile kernel as the
            // default and gate this variant behind the same opt-in as the
            // other f32 cm1 kernels (CANDLE_VULKAN_F32_UNALIGNED_COOPMAT=1).
            DType::F32
                if f32_aligned
                    && self.device.inner.cooperative_matrix
                    && (m >= 128 || n >= 128)
                    && k >= 64
                    && vulkan_unaligned_f32_coopmat_enabled()
                    && vulkan_spirv_exists("matmul_f32_f32_aligned_cm1") =>
            {
                "matmul_f32_f32_aligned_cm1"
            }
            // Exact-F32 BK16 shared-panel variants (CANDLE_VK_F32_BK16).
            // Placed after the coopmat opt-in branches; never selected with a
            // bias epilogue (no BK16 BIAS_ADD variant exists). Aligned BK16
            // measured slower than BK32, so only an explicit force selects it.
            DType::F32
                if bias.is_none()
                    && f32_aligned
                    && vulkan_f32_bk16_force_scalar()
                    && vulkan_spirv_exists("matmul_f32_f32_fp32_bk16") =>
            {
                "matmul_f32_f32_fp32_bk16"
            }
            DType::F32
                if bias.is_none()
                    && f32_aligned
                    && vulkan_f32_bk16_force_aligned()
                    && vulkan_spirv_exists("matmul_f32_f32_aligned_fp32_bk16") =>
            {
                "matmul_f32_f32_aligned_fp32_bk16"
            }
            DType::F32 if f32_aligned && vulkan_spirv_exists("matmul_f32_f32_aligned_fp32") => {
                "matmul_f32_f32_aligned_fp32"
            }
            // Cooperative matrix also comes in an edge-tolerant unaligned
            // variant: scalar (LOAD_VEC=1) A/B loads with M/N/K edge guards
            // zero-filling out-of-range tiles, stores bounded by p.M/p.N. It
            // keeps the tensor-core MMA for shapes like the attention GEMMs
            // (M=1025) that defeat the 64-alignment gate, which otherwise fall
            // to the scalar fp32 tile kernel and run several times slower.
            //
            // OPT-IN: the f32 coopmat MMA executes at reduced (TF32-class,
            // ~10-bit mantissa) input precision — measured ~1e-3 relative error
            // on the backend_smoke sweep, far above the fp32-accumulation
            // tolerance. Plain DType::F32 matmul therefore defaults to the
            // exact fp32 scalar tile; CANDLE_VULKAN_F32_UNALIGNED_COOPMAT=1
            // restores the fast path for callers that accept the precision
            // tradeoff (measured 1.9× attention / 2.5× linear shapes on
            // RTX 5080). Mirrors the wgpu CANDLE_WGPU_COOP_MATMUL opt-in.
            DType::F32
                if self.device.inner.cooperative_matrix
                    && (m >= 128 || n >= 128)
                    && k >= 64
                    && vulkan_spirv_exists("matmul_f32_f32_cm1")
                    && vulkan_unaligned_f32_coopmat_enabled() =>
            {
                "matmul_f32_f32_cm1"
            }
            // Padded-B tall GEMM (see pad_lhs_to_64): every load is in
            // bounds by construction, so the fully ALIGNED exact-fp32 kernel
            // applies even when candle M is not tile-aligned.
            DType::F32 if pad_lhs_to_64 && vulkan_spirv_exists("matmul_f32_f32_aligned_fp32") => {
                "matmul_f32_f32_aligned_fp32"
            }
            DType::F32
                if bias.is_none()
                    && (vulkan_f32_bk16_forced()
                        || (vulkan_f32_bk16_auto() && (n >= 512 || m >= 192)))
                    && vulkan_spirv_exists("matmul_f32_f32_fp32_bk16") =>
            {
                "matmul_f32_f32_fp32_bk16"
            }
            DType::F32 => "matmul_f32_f32_fp32",
            DType::BF16 => "matmul_bf16_fp32",
            // F16 inputs with the coopmat tensor-core kernel: the operands are
            // ALREADY F16, so this is not an F32->F16 truncation tradeoff; the
            // kernel accumulates in FP32 (D_TYPE=float, Rust casts back to F16)
            // like the scalar F16 tile path, just through the 16x16 MMA
            // (`_cm1`, FP32 accumulation). Guarded aligned/unaligned variants
            // have edge guards (verified in mul_mm.comp / mul_mm_funcs.glsl),
            // so no VIRTUAL_BT or bias fusion is selected here. Gated on
            // core-`shaderFloat16` eligibility (`native_f16_matmul_supported`)
            // and `CANDLE_VK_F16_COOPMAT`; vendor-extension-only GCN 1.x
            // devices and env-off fall through to the `*_fp32` arms.
            DType::F16
                if bias.is_none()
                    && vulkan_f16_coopmat_enabled()
                    && vulkan_f16_cm1_enabled()
                    && self.device.inner.cooperative_matrix
                    && self.device.inner.coopmat_f16
                    && self.device.native_f16_matmul_supported()
                    && (m >= 128 || n >= 128)
                    && k >= 64
                    && (f32_aligned || pad_lhs_to_64)
                    && vulkan_spirv_exists("matmul_f16_aligned_cm1") =>
            {
                "matmul_f16_aligned_cm1"
            }
            DType::F16
                if bias.is_none()
                    && vulkan_f16_coopmat_enabled()
                    && vulkan_f16_cm1_enabled()
                    && self.device.inner.cooperative_matrix
                    && self.device.inner.coopmat_f16
                    && self.device.native_f16_matmul_supported()
                    && (m >= 128 || n >= 128)
                    && k >= 64
                    && vulkan_spirv_exists("matmul_f16_cm1") =>
            {
                "matmul_f16_cm1"
            }
            // Native-F16 compute variants, selected only when core
            // shaderFloat16 is enabled (`native_f16_matmul_supported()`) and
            // the env switch is on. Vendor-extension-only AMD GCN 1.x GPUs
            // keep effective F16 capability (`shader_float16_supported()`) for
            // block-math memory savings, but intentionally skip these native
            // GEMM arms and fall through to the `*_fp32` F16-input/F32-compute
            // fallback below (measured faster on RX 570). Accumulate in F32
            // (D_TYPE=float) like the *_fp32 fallback, but read the F16
            // operands natively instead of promoting to F32 in shader.
            DType::F16
                if bias.is_none()
                    && vulkan_f16_coopmat_enabled()
                    && self.device.native_f16_matmul_supported()
                    && (f32_aligned || pad_lhs_to_64)
                    && vulkan_spirv_exists("matmul_f16_aligned") =>
            {
                "matmul_f16_aligned"
            }
            DType::F16
                if bias.is_none()
                    && vulkan_f16_coopmat_enabled()
                    && self.device.native_f16_matmul_supported()
                    && vulkan_spirv_exists("matmul_f16") =>
            {
                "matmul_f16"
            }
            // F16 inputs with exact F32 accumulation: vectorized aligned tile
            // (and padded-M tall tile) when the shape qualifies. The unaligned
            // scalar-load kernel was the only F16 path before; the aligned
            // kernel is generated for the F32-compute (no native F16) variant.
            DType::F16
                if std::env::var_os("CANDLE_VK_F16_UNALIGNED").is_none()
                    && bias.is_none()
                    && f32_aligned
                    && vulkan_spirv_exists("matmul_f16_aligned_fp32") =>
            {
                "matmul_f16_aligned_fp32"
            }
            DType::F16
                if std::env::var_os("CANDLE_VK_F16_UNALIGNED").is_none()
                    && bias.is_none()
                    && pad_lhs_to_64
                    && vulkan_spirv_exists("matmul_f16_aligned_fp32") =>
            {
                "matmul_f16_aligned_fp32"
            }
            DType::F16 => "matmul_f16_fp32",
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "vulkan matmul").bt());
            }
        };
        // Bias epilogue: swap in the BIAS_ADD variant and bind the bias
        // vector (length = candle N) as binding 3 (4th slice entry).
        let bias_name = bias.and_then(|_| vulkan_bias_shader_names().get(spirv_name).copied());
        // A bias-epilogue kernel MUST be selected whenever a bias was passed.
        // Running the plain variant leaves binding 3 unused and the bias is
        // silently DROPPED (observed: MUL_MAT_ADD returned the plain matmul
        // result for the virtual B^T kernels, whose `_bias` variants were
        // never generated). Fail loudly instead of producing wrong numbers.
        if bias.is_some() && bias_name.is_none() {
            return Err(Error::Msg(format!(
                "vulkan matmul: bias epilogue variant {spirv_name}_bias is not generated; \
                 refusing to run the plain kernel because it would silently drop the bias"
            ))
            .bt());
        }
        let spirv_name = bias_name.as_deref().unwrap_or(spirv_name);
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        // ggml `m_warptile` layout: {BLOCK_SIZE, BM, BN, (BK), WM, WN, WMITER,
        // TM, TN, (TK), WARP}. The thread count must satisfy
        // `BLOCK_SIZE / WARP == (BM / WM) * (BN / WN)` so the warp grid covers
        // the whole BM x BN output tile.
        //
        // mul_mm.comp maps:
        //   gl_WorkGroupID.x → ir along params.M (= candle N) with tile BM
        //                      (also encodes K-split when k_split < K)
        //   gl_WorkGroupID.y → ic along params.N (= candle M) with tile BN
        // So dispatch must be (ceil(N/BM), ceil(M/BN), batch) — NOT swapped.
        // A previous BM=128 path used (ceil(N/BN), ceil(M/BM)) which only
        // coincides when BM==BN and produced max_abs ~1e2 on 1024³.
        let warp = self.device.inner.subgroup_size.max(1);
        let use_cm1 = spirv_name.contains("_cm1");
        // Virtual-BT coopmat also needs 16×16 tile constants.
        // BM covers params.M (= candle N). Prefer BM=128 when candle N is wide
        // enough (squares and tall-skinny like 64×4096). BN stays 64 so candle M
        // can be as small as 64. Dispatch axes are (ceil(N/BM), ceil(M/BN)).
        //
        // Coopmat (ggml m_warptile style): BLOCK=warp*4 (128 on NVIDIA 32-wide
        // subgroups, 256 on 64-wide), BM=BN=64, WM=WN=32, WMITER=2,
        // TM=TN=TK=16 — four subgroup tiles match the 16×16 f16 MMA.
        // Warptile (non-cm1): TM=4, TN=2 scalar register tiles.
        // Non-virtual aligned tiles load BM rows of A (p.M = candle N) and
        // BN rows of B unguarded with vec4 instructions, so BM=128 is safe
        // only when candle N is a full 128 multiple. Virtual-BT keeps its own
        // guarded A path and existing shape gate.
        let wide_n = (rhs_virtual_bt && n >= 512 && k >= 512 && m >= 64)
            || ((f32_aligned || pad_lhs_to_64)
                && n >= 512
                && n.is_multiple_of(128)
                && k >= 512
                && m >= 64);
        // Medium coopmat tile (ggml m_warptile / coopmat 16×16). Virtual-BT and
        // aligned cm1 share 64×64 BLOCK=128 after vectorized tall loads.
        let gemm_tile_override =
            if matches!(
                spirv_name,
                "matmul_f16_aligned_fp32"
                    | "matmul_f32_f32_aligned_fp32"
                    | "matmul_f16_fp32"
                    | "matmul_f32_f32_fp32"
                    | "matmul_f32_f32_aligned_fp32_bias"
                    | "matmul_f32_f32_aligned_fp32_bk16"
                    | "matmul_f32_f32_fp32_bk16"
            ) {
                vulkan_gemm_tile_override()
            } else {
                None
            };
        let (bm, bn, wm, wn, wmiter, tm, tn, tk, block_size) = if use_cm1 {
            (
                64u32,
                64u32,
                32u32,
                32u32,
                2u32,
                16u32,
                16u32,
                16u32,
                warp.saturating_mul(4),
            )
        } else if let Some(tile) = gemm_tile_override {
            let aligned = spirv_name.starts_with("matmul_f16_aligned_fp32")
                || spirv_name.starts_with("matmul_f32_f32_aligned_fp32");
            let f32_aligned_vec_store = matches!(
                spirv_name,
                "matmul_f32_f32_aligned_fp32" | "matmul_f32_f32_aligned_fp32_bk16"
            );
            let bk16 = spirv_name.contains("_bk16");
            let max_workgroup_invocations =
                1u32 << self.device.inner.max_workgroup_size_log2;
            validate_vulkan_gemm_tile(
                tile,
                warp,
                aligned,
                f32_aligned_vec_store,
                bk16,
                n,
                padded_m,
                max_workgroup_invocations,
            )?;
            (
                tile.bm,
                tile.bn,
                tile.wm,
                tile.wn,
                tile.wmiter,
                tile.tm,
                tile.tn,
                1u32,
                tile.block_size,
            )
        } else if spirv_name.starts_with("matmul_f16_aligned") {
            // RX570-tuned exact F16 tile: 64x64, 4 warps, 4x4 per-thread
            // register tile (WMITER=2/ TM=2/ TN=2/ WNITER=2). Keeps the exact
            // F32 FMA order of the scalar F16 kernel (verified bit-identical)
            // while cutting shared/cache traffic substantially versus the old
            // 128x64/block512 warptile (measured ~2.9 vs ~1.75 TF/s).
            (64u32, 64u32, 32u32, 32u32, 2u32, 2u32, 2u32, 1u32, warp * 4)
        } else if matches!(
            spirv_name,
            "matmul_f32_f32_aligned_fp32" | "matmul_f32_f32_aligned_fp32_bk16"
        ) && m >= 64
            && m <= 512
            && k >= 64
            && n.is_multiple_of(128)
        {
            // Small-query exact F32 aligned attention/GEMM tile (QK/AV rank-4
            // shapes): 128x64, 4 warps with 8x4/thread register tiling. Fits
            // RX570 shared memory (26112 B) and cuts repeated B/A tile loads;
            // measured ~0.9 TF/s AV / ~1.1 TF/s QK (vs ~0.83/0.88 default).
            (128u32, 64u32, 32u32, 64u32, 2u32, 4u32, 4u32, 1u32, warp * 4)
        } else if spirv_name == "matmul_f32_f32_fp32_bk16" {
            // RX570-tuned exact F32 BK16 scalar tiles (TM=2/TN=4, 4 warps).
            // Wide candle-N (attention QK) benefits from BN=128; narrow N
            // (attention AV / small outputs) keeps 64x64 to avoid extra shared
            // tile duplication. Both preserve the exact F32 FMA order.
            if n >= 512 && m >= 64 {
                (64u32, 128u32, 32u32, 64u32, 2u32, 2u32, 4u32, 1u32, warp * 4)
            } else {
                (64u32, 64u32, 32u32, 32u32, 2u32, 2u32, 4u32, 1u32, warp * 4)
            }
        } else if wide_n {
            // BM=128, BN=64, WM=32, WN=32, TM=4, TN=2 => 8 warps
            (
                128u32,
                64u32,
                32u32,
                32u32,
                2u32,
                4u32,
                2u32,
                1u32,
                warp * 8,
            )
        } else {
            // BM=BN=64 => 4 warps
            (64u32, 64u32, 32u32, 32u32, 2u32, 4u32, 2u32, 1u32, warp * 4)
        };
        // x covers params.M (candle N) with BM; y covers params.N (candle M) with BN.
        let dispatch_x = n.div_ceil(bm as usize);
        let dispatch_y = padded_m.div_ceil(bn as usize);
        let mut spec = vec![
            (0, block_size),
            (1, bm),
            (2, bn),
            (4, wm),
            (5, wn),
            (6, wmiter),
            (7, tm),
            (8, tn),
            (10, warp),
        ];
        // constant_id 9 = TK (only required for coopmat path).
        if use_cm1 {
            spec.push((9, tk));
        }
        // Coopmat needs a full subgroup of the hardware size (32 on NVIDIA).
        let (require_full_sg, req_sg) = if use_cm1 {
            (self.device.inner.compute_full_subgroups, Some(warp))
        } else {
            (false, None)
        };
        self.device.run_compute_specialized_with_options(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (
                dispatch_x.try_into()?,
                dispatch_y.try_into()?,
                b.try_into()?,
            ),
            Some(spec.as_slice()),
            require_full_sg,
            req_sg,
        )?;
        drop(lhs_contiguous);
        drop(padded_lhs);
        if dst_compute_dtype != self.dtype {
            let out_l = Layout::contiguous(dst_shape);
            let out = dst.to_dtype(&out_l, self.dtype)?;
            Ok(out)
        } else {
            Ok(dst)
        }
    }

    fn run_im2col_conv1d_f32(
        &self,
        layout: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan im2col conv1d").bt());
        }
        let src_stride = layout.stride();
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
        let mut input_contiguous = None;
        let input = if input_l.is_contiguous() && input_l.start_offset() == 0 {
            self
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(input_l.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, &input_l)?;
            input_contiguous = Some(tmp);
            input_contiguous.as_ref().unwrap()
        };
        let l_out = params.l_out();
        let chw = params.c_in * params.k_size;
        let out_shape = Shape::from((params.b_size * l_out, chw));
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let push = VulkanIm2ColParams {
            dst_addr: [0, 0],
            batch_offset: (params.c_in * params.l_in).try_into()?,
            offset_delta: params.l_in.try_into()?,
            ic: params.c_in.try_into()?,
            iw: params.l_in.try_into()?,
            ih: 1,
            ow: l_out.try_into()?,
            oh: 1,
            kw: params.k_size.try_into()?,
            kh: 1,
            oh_batch: params.b_size.try_into()?,
            chw: chw.try_into()?,
            s0: params.stride.try_into()?,
            s1: 1,
            p0: params.padding.try_into()?,
            p1: 0,
            d0: params.dilation.try_into()?,
            d1: 1,
            batch_ic: (params.b_size * params.c_in).try_into()?,
        };
        let bindings = [
            VulkanBinding::Storage(&input.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("im2col_f32")
            .ok_or_else(|| Error::Msg("vulkan shader im2col_f32 not generated".into()).bt())?;
        // Clamp each dispatch dimension to the device limit. The im2col kernel
        // grid-strides over any remainder (ow += gl_NumWorkGroups.y etc), so a
        // clamped count stays correct even when l_out/w_out exceeds the common
        // maxComputeWorkGroupCount of 65535.
        let gx: u32 = chw.div_ceil(512).try_into()?;
        let gy: u32 = l_out.try_into()?;
        let gz: u32 = params.b_size.try_into()?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&push)),
            (
                gx.min(self.device.inner.max_workgroup_count_x).max(1),
                gy.min(self.device.inner.max_workgroup_count_y).max(1),
                gz.min(self.device.inner.max_workgroup_count_z).max(1),
            ),
            Some(&[(0, 32)]),
        )?;
        drop(input_contiguous);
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
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan conv1d").bt());
        }
        let col = self.run_im2col_conv1d_f32(layout, params)?;
        let b = params.b_size;
        let n = params.c_out;
        let l_out = params.l_out();
        let k = params.k_size * params.c_in;
        let m = l_out;

        // GEMM transposed: kernel [n, k] (broadcast over batches) x col^T [k, m]
        // = [b, n, m] which is already the conv1d output layout (b, c_out, l_out)
        // row-major. The old orientation computed [b*m, n] and needed a full
        // output permute copy.
        let kernel_bcast_l = Layout::new(Shape::from(vec![b, n, k]), vec![0, k, 1], 0);
        let col_rhs_l = Layout::contiguous((b, m, k)).transpose(1, 2)?;

        let mut kernel_contiguous = None;
        let kernel_matmul = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            let mut tmp = unsafe { kernel.device.alloc_uninit(kernel_l.shape(), kernel.dtype)? };
            kernel.copy_strided_src(&mut tmp, 0, kernel_l)?;
            kernel_contiguous = Some(tmp);
            kernel_contiguous.as_ref().unwrap()
        };

        let res = kernel_matmul.matmul(&col, (b, n, m, k), &kernel_bcast_l, &col_rhs_l)?;
        drop(kernel_contiguous);
        Ok(res)
    }

    fn run_im2col_f32(&self, layout: &Layout, params: &crate::conv::ParamsConv2D) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan im2col").bt());
        }
        let mut input_contiguous = None;
        let input = if layout.is_contiguous() && layout.start_offset() == 0 {
            self
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            input_contiguous = Some(tmp);
            input_contiguous.as_ref().unwrap()
        };
        let h_out = params.out_h();
        let w_out = params.out_w();
        let chw = params.c_in * params.k_h * params.k_w;
        let out_shape = Shape::from((params.b_size * h_out * w_out, chw));
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let push = VulkanIm2ColParams {
            dst_addr: [0, 0],
            batch_offset: (params.c_in * params.i_h * params.i_w).try_into()?,
            offset_delta: (params.i_h * params.i_w).try_into()?,
            ic: params.c_in.try_into()?,
            iw: params.i_w.try_into()?,
            ih: params.i_h.try_into()?,
            ow: w_out.try_into()?,
            oh: h_out.try_into()?,
            kw: params.k_w.try_into()?,
            kh: params.k_h.try_into()?,
            oh_batch: (params.b_size * h_out).try_into()?,
            chw: chw.try_into()?,
            s0: params.stride.try_into()?,
            s1: params.stride.try_into()?,
            p0: params.padding.try_into()?,
            p1: params.padding.try_into()?,
            d0: params.dilation.try_into()?,
            d1: params.dilation.try_into()?,
            batch_ic: (params.b_size * params.c_in).try_into()?,
        };
        let bindings = [
            VulkanBinding::Storage(&input.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("im2col_f32")
            .ok_or_else(|| Error::Msg("vulkan shader im2col_f32 not generated".into()).bt())?;
        let gx: u32 = chw.div_ceil(512).try_into()?;
        let gy: u32 = w_out.try_into()?;
        let gz: u32 = (params.b_size * h_out).try_into()?;
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&push)),
            (
                gx.min(self.device.inner.max_workgroup_count_x).max(1),
                gy.min(self.device.inner.max_workgroup_count_y).max(1),
                gz.min(self.device.inner.max_workgroup_count_z).max(1),
            ),
            Some(&[(0, 32)]),
        )?;
        drop(input_contiguous);
        Ok(dst)
    }

    fn run_conv2d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || kernel.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan conv2d").bt());
        }
        let col = self.run_im2col_f32(layout, params)?;
        let h_out = params.out_h();
        let w_out = params.out_w();
        let b = params.b_size;
        let n = params.c_out;
        let k = params.k_h * params.k_w * params.c_in;
        let m = h_out * w_out;

        // GEMM transposed: kernel [n, k] (broadcast over batches) x col^T [k, m]
        // = [b, n, m] which is already the conv2d output layout (b, c_out, h_out,
        // w_out) row-major. Avoids the old output permute copy.
        let kernel_bcast_l = Layout::new(Shape::from(vec![b, n, k]), vec![0, k, 1], 0);
        let col_rhs_l = Layout::contiguous((b, m, k)).transpose(1, 2)?;

        let mut kernel_contiguous = None;
        let kernel_matmul = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            kernel
        } else {
            let mut tmp = unsafe { kernel.device.alloc_uninit(kernel_l.shape(), kernel.dtype)? };
            kernel.copy_strided_src(&mut tmp, 0, kernel_l)?;
            kernel_contiguous = Some(tmp);
            kernel_contiguous.as_ref().unwrap()
        };

        let res = kernel_matmul.matmul(&col, (b, n, m, k), &kernel_bcast_l, &col_rhs_l)?;
        drop(kernel_contiguous);
        Ok(res)
    }

    fn run_conv_transpose1d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || kernel.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan conv_transpose1d").bt());
        }

        let mut input_contiguous = None;
        let (input, input_l) = if layout.is_contiguous() && layout.start_offset() == 0 {
            (self, layout.clone())
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            input_contiguous = Some(tmp);
            (
                input_contiguous.as_ref().unwrap(),
                Layout::contiguous(layout.shape().clone()),
            )
        };

        let mut kernel_contiguous = None;
        let (kernel, kernel_l) = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            (kernel, kernel_l.clone())
        } else {
            let mut tmp = unsafe { kernel.device.alloc_uninit(kernel_l.shape(), kernel.dtype)? };
            kernel.copy_strided_src(&mut tmp, 0, kernel_l)?;
            kernel_contiguous = Some(tmp);
            (
                kernel_contiguous.as_ref().unwrap(),
                Layout::contiguous(kernel_l.shape().clone()),
            )
        };

        let l_out = params.l_out();
        let out_shape = Shape::from(params.out_dims());
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let input_stride = input_l.stride();
        let kernel_stride = kernel_l.stride();
        let (owmp, owl) = fastdiv_values(l_out.try_into()?);
        let (owohmp, owohl) = fastdiv_values(l_out.try_into()?);
        let push = VulkanConv2dParams {
            cout: params.c_out.try_into()?,
            cin: params.c_in.try_into()?,
            n: params.b_size.try_into()?,
            w: params.l_in.try_into()?,
            h: 1,
            ow: l_out.try_into()?,
            oh: 1,
            nb01: params.k_size.try_into()?,
            nb02: kernel_stride[1].try_into()?,
            nb03: kernel_stride[0].try_into()?,
            nb11: params.l_in.try_into()?,
            nb12: input_stride[1].try_into()?,
            nb13: input_stride[0].try_into()?,
            nb1: l_out.try_into()?,
            nb2: l_out.try_into()?,
            nb3: (params.c_out * l_out).try_into()?,
            owmp,
            owl,
            owohmp,
            owohl,
        };
        let bindings = [
            VulkanBinding::Storage(&kernel.buffer),
            VulkanBinding::Storage(&input.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("conv_transpose_2d_f32_unroll")
            .or_else(|| candle_vulkan_kernels::spirv("conv_transpose_2d_f32"))
            .ok_or_else(|| {
                Error::Msg("vulkan shader conv_transpose_2d_f32 not generated".into()).bt()
            })?;
        let bs_k = 128u32;
        let bs_crs = 16u32;
        let bs_npq = 128u32;
        let npq = params.b_size * l_out;
        let nb_npq = (npq as u32).div_ceil(bs_npq);
        let wg_y = nb_npq.min(512);
        let wg_z = nb_npq.div_ceil(512).max(1);
        let spec = [
            (0, 256),
            (1, bs_k),
            (2, bs_crs),
            (3, bs_npq),
            (4, 8),
            (5, 0),
            (6, 4),
            (7, params.stride.try_into()?),
            (8, 1),
            (9, params.padding.try_into()?),
            (10, 0),
            (11, params.dilation.try_into()?),
            (12, 1),
            (13, params.k_size.try_into()?),
            (14, 1),
        ];
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&push)),
            (params.c_out.div_ceil(bs_k as usize).try_into()?, wg_y, wg_z),
            Some(&spec),
        )?;
        drop(input_contiguous);
        drop(kernel_contiguous);
        Ok(dst)
    }

    fn run_conv_transpose2d_f32(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        if self.dtype != DType::F32 || kernel.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan conv_transpose2d").bt());
        }

        let mut input_contiguous = None;
        let (input, input_l) = if layout.is_contiguous() && layout.start_offset() == 0 {
            (self, layout.clone())
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            input_contiguous = Some(tmp);
            (
                input_contiguous.as_ref().unwrap(),
                Layout::contiguous(layout.shape().clone()),
            )
        };

        let mut kernel_contiguous = None;
        let (kernel, kernel_l) = if kernel_l.is_contiguous() && kernel_l.start_offset() == 0 {
            (kernel, kernel_l.clone())
        } else {
            let mut tmp = unsafe { kernel.device.alloc_uninit(kernel_l.shape(), kernel.dtype)? };
            kernel.copy_strided_src(&mut tmp, 0, kernel_l)?;
            kernel_contiguous = Some(tmp);
            (
                kernel_contiguous.as_ref().unwrap(),
                Layout::contiguous(kernel_l.shape().clone()),
            )
        };

        let out_h = params.out_h();
        let out_w = params.out_w();
        let out_shape = Shape::from(params.out_dims());
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let input_stride = input_l.stride();
        let kernel_stride = kernel_l.stride();
        let (owmp, owl) = fastdiv_values(out_w.try_into()?);
        let (owohmp, owohl) = fastdiv_values((out_w * out_h).try_into()?);
        let push = VulkanConv2dParams {
            cout: params.c_out.try_into()?,
            cin: params.c_in.try_into()?,
            n: params.b_size.try_into()?,
            w: params.i_w.try_into()?,
            h: params.i_h.try_into()?,
            ow: out_w.try_into()?,
            oh: out_h.try_into()?,
            nb01: kernel_stride[2].try_into()?,
            nb02: kernel_stride[1].try_into()?,
            nb03: kernel_stride[0].try_into()?,
            nb11: input_stride[2].try_into()?,
            nb12: input_stride[1].try_into()?,
            nb13: input_stride[0].try_into()?,
            nb1: out_w.try_into()?,
            nb2: (out_h * out_w).try_into()?,
            nb3: (params.c_out * out_h * out_w).try_into()?,
            owmp,
            owl,
            owohmp,
            owohl,
        };
        let bindings = [
            VulkanBinding::Storage(&kernel.buffer),
            VulkanBinding::Storage(&input.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("conv_transpose_2d_f32_unroll")
            .or_else(|| candle_vulkan_kernels::spirv("conv_transpose_2d_f32"))
            .ok_or_else(|| {
                Error::Msg("vulkan shader conv_transpose_2d_f32 not generated".into()).bt()
            })?;
        let bs_k = 128u32;
        let bs_crs = 16u32;
        let bs_npq = 128u32;
        let npq = params.b_size * out_h * out_w;
        let nb_npq = (npq as u32).div_ceil(bs_npq);
        let wg_y = nb_npq.min(512);
        let wg_z = nb_npq.div_ceil(512).max(1);
        let spec = [
            (0, 256),
            (1, bs_k),
            (2, bs_crs),
            (3, bs_npq),
            (4, 8),
            (5, 0),
            (6, 4),
            (7, params.stride.try_into()?),
            (8, params.stride.try_into()?),
            (9, params.padding.try_into()?),
            (10, params.padding.try_into()?),
            (11, params.dilation.try_into()?),
            (12, params.dilation.try_into()?),
            (13, params.k_w.try_into()?),
            (14, params.k_h.try_into()?),
        ];
        self.device.run_compute_specialized(
            spirv,
            &bindings,
            Some(any_as_bytes(&push)),
            (params.c_out.div_ceil(bs_k as usize).try_into()?, wg_y, wg_z),
            Some(&spec),
        )?;
        drop(input_contiguous);
        drop(kernel_contiguous);
        Ok(dst)
    }

    /// Native-dtype gather upsample (nearest1d / nearest2d / bilinear2d).
    ///
    /// The source is read in its stored dtype (F32/F16/BF16, no F32-hub round
    /// trip); bilinear accumulates in f32 and rounds to the storage dtype once.
    /// Host-built axis tables are O(out) (not the old O(out * in) dense
    /// interpolation matrices + 2 GEMMs), computed in f64 for CPU parity.
    /// `mode`: 0 = nearest1d, 1 = nearest2d, 2 = bilinear2d.
    #[allow(clippy::too_many_arguments)]
    fn run_upsample_gather_native(
        &self,
        layout: &Layout,
        mode: u32,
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
        let shader_name = match dtype {
            DType::F32 => "upsample_gather_f32",
            DType::F16 => "upsample_gather_f16",
            DType::BF16 => "upsample_gather_bf16",
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "vulkan upsample").bt());
            }
        };
        let spirv = candle_vulkan_kernels::spirv(shader_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {shader_name} not generated")).bt())?;
        let ne = out_shape.elem_count();
        let dst = unsafe { self.device.alloc_uninit(out_shape, dtype)? };
        if ne == 0 {
            return Ok(dst);
        }
        let mut src_contiguous = None;
        let offset_src = if layout.is_contiguous() {
            layout.start_offset()
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            src_contiguous = Some(tmp);
            0
        };
        let src_count = layout.shape().elem_count();
        if offset_src
            .checked_add(src_count)
            .map_or(true, |v| v > u32::MAX as usize)
        {
            crate::bail!("vulkan upsample source index range exceeds u32");
        }
        let tab_a_storage = self.device.storage_from_slice(tab_a)?;
        let tab_b_storage = if tab_b.is_empty() {
            None
        } else {
            Some(self.device.storage_from_slice(tab_b)?)
        };
        let src = src_contiguous.as_ref().unwrap_or(self);
        let tab_b_ref = tab_b_storage.as_ref().unwrap_or(&tab_a_storage);
        let params = VulkanUpsampleParams {
            ne: ne.try_into()?,
            bc: bc_rows.try_into()?,
            src_h: src_h.try_into()?,
            src_w: src_w.try_into()?,
            out_h: out_h.try_into()?,
            out_w: out_w.try_into()?,
            offset_src: offset_src.try_into()?,
            offset_dst: 0,
            mode,
        };
        let bindings = [
            VulkanBinding::Storage(&src.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&tab_a_storage.buffer),
            VulkanBinding::Storage(&tab_b_ref.buffer),
        ];
        let workgroups =
            u32::try_from(ne.div_ceil(512))?.min(self.device.inner.max_workgroup_count_x.max(1));
        self.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (workgroups, 1, 1),
        )?;
        Ok(dst)
    }

    fn run_pool2d_f32(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        max_pool: bool,
    ) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan pool2d").bt());
        }
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_h = (h - kernel_size.0) / stride.0 + 1;
        let out_w = (w - kernel_size.1) / stride.1 + 1;
        let mut input_contiguous = None;
        let input = if layout.is_contiguous() && layout.start_offset() == 0 {
            self
        } else {
            let mut tmp = unsafe { self.device.alloc_uninit(layout.shape(), self.dtype)? };
            self.copy_strided_src(&mut tmp, 0, layout)?;
            input_contiguous = Some(tmp);
            input_contiguous.as_ref().unwrap()
        };
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let dst = unsafe { self.device.alloc_uninit(&out_shape, self.dtype)? };
        let push = VulkanPool2dParams {
            iw: w.try_into()?,
            ih: h.try_into()?,
            ow: out_w.try_into()?,
            oh: out_h.try_into()?,
            oc: c.try_into()?,
            pelements: out_shape.elem_count().try_into()?,
            op: if max_pool { 0 } else { 1 },
            k0: kernel_size.0.try_into()?,
            k1: kernel_size.1.try_into()?,
            s0: stride.0.try_into()?,
            s1: stride.1.try_into()?,
            p0: 0,
            p1: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&input.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv = candle_vulkan_kernels::spirv("pool2d_f32")
            .ok_or_else(|| Error::Msg("vulkan shader pool2d_f32 not generated".into()).bt())?;
        // Clamp x to the device limit; pool2d grid-strides.
        let workgroups = u32::try_from(out_shape.elem_count().div_ceil(512))?
            .min(self.device.inner.max_workgroup_count_x.max(1));
        self.device
            .run_compute(spirv, &bindings, Some(any_as_bytes(&push)), workgroups)?;
        drop(input_contiguous);
        Ok(dst)
    }

    pub(crate) fn quantized_index_select_f32(
        &self,
        qdtype: GgmlDType,
        src_shape: &Shape,
        ids: &Self,
        ids_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "quantized_index_select")?;
        if ids.dtype != DType::U32 {
            return Err(Error::UnsupportedDTypeForOp(
                ids.dtype,
                "vulkan quantized index_select ids",
            )
            .bt());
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
            _ => ids_l.shape().elem_count(),
        };
        let dims = src_shape.dims();
        if dim >= dims.len() {
            crate::bail!("index_select dim {dim} out of range for {src_shape:?}")
        }
        if qdtype == GgmlDType::Q8_1 {
            let repacked = repack_q8_1_storage_to_q8_0(&self.device, self, src_shape.elem_count())?;
            return repacked.quantized_index_select_f32(
                GgmlDType::Q8_0,
                src_shape,
                &ids_data,
                &ids_l,
                dim,
            );
        }
        let block_size = qdtype.block_size();
        let right_size: usize = dims[dim + 1..].iter().product();
        if !right_size.is_multiple_of(block_size) {
            crate::bail!(
                "vulkan quantized index_select requires block-aligned rows, got right_size={right_size}, block_size={block_size}"
            )
        }
        let left_size: usize = dims[..dim].iter().product();
        let src_dim = dims[dim];
        let mut dst_dims = dims.to_vec();
        dst_dims[dim] = ids_len;
        let dst_shape = Shape::from(dst_dims);
        let dst = unsafe { self.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = GgmlBinaryParams {
            ne: (left_size * ids_len * right_size).try_into()?,
            ne00: right_size.try_into()?,
            ne01: src_dim.try_into()?,
            ne02: left_size.try_into()?,
            ne03: 1,
            nb00: 1,
            nb01: (right_size / block_size).try_into()?,
            nb02: (src_dim * right_size / block_size).try_into()?,
            nb03: (src_dim * right_size * left_size / block_size).try_into()?,
            ne10: ids_len.try_into()?,
            ne11: left_size.try_into()?,
            ne12: 1,
            ne13: 1,
            nb10: ids_l.stride()[0].try_into()?,
            nb11: 0,
            nb12: 0,
            nb13: 0,
            ne20: right_size.try_into()?,
            ne21: ids_len.try_into()?,
            ne22: left_size.try_into()?,
            ne23: 1,
            nb20: 1,
            nb21: right_size.try_into()?,
            nb22: (ids_len * right_size).try_into()?,
            nb23: (left_size * ids_len * right_size).try_into()?,
            misalign_offsets: 0,
            aoffset_ext: 0,
            boffset_ext: 0,
            doffset_ext: 0,
            param1: 0.0,
            param2: 0.0,
            param3: 0,
        };
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(&ids_data.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let spirv_name = cached_shader_name("get_rows_", vulkan_quantized_stem(qdtype)?, "_f32");
        let spirv = candle_vulkan_kernels::spirv(spirv_name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {spirv_name} not generated")).bt())?;
        // The quantized get_rows shader also grid-strides over Y/Z.
        let groups_y = u32::try_from(ids_len)?
            .min(self.device.inner.max_workgroup_count_y)
            .max(1);
        let groups_z = u32::try_from(left_size)?
            .min(self.device.inner.max_workgroup_count_z)
            .max(1);
        self.device.run_compute_3d(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (right_size.div_ceil(1024).try_into()?, groups_y, groups_z),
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
        let _ops = self.device.lock_ops();
        self.check_same_device(storage, "quantized_matmul")?;
        self.quantized_matmul_impl(qdtype, qshape, storage, layout, false)
    }

    fn quantized_matmul_impl(
        &self,
        qdtype: GgmlDType,
        qshape: &Shape,
        storage: &Self,
        layout: &Layout,
        force_q8_1_rhs: bool,
    ) -> Result<(Self, Shape)> {
        if storage.dtype != DType::F32 && storage.dtype != DType::F16 {
            return Err(
                Error::UnsupportedDTypeForOp(storage.dtype, "vulkan quantized matmul").bt(),
            );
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
        if qdtype == GgmlDType::Q8_1 {
            let repacked = repack_q8_1_storage_to_q8_0(&self.device, self, qshape.elem_count())?;
            // q8_1 weights must quantize the A-side (activations) to q8_1 as well
            // to reproduce the CPU QMatMul contract. The repacked q8_0 path forces
            // the fused q8_1-rhs kernels so the LHS quantization step is not lost.
            return repacked.quantized_matmul_impl(GgmlDType::Q8_0, qshape, storage, layout, true);
        }
        let mut dst_dims = layout.dims().to_vec();
        dst_dims.pop();
        dst_dims.push(n);
        let dst_shape = Shape::from(dst_dims);
        if rank > 2 {
            let mut src_contiguous = None;
            let (src, _src_layout) = if layout.is_contiguous() && layout.start_offset() == 0 {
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
            let flat_layout = Layout::contiguous(Shape::from((flat_m, k)));
            let (dst, _) =
                self.quantized_matmul_impl(qdtype, qshape, src, &flat_layout, force_q8_1_rhs)?;
            drop(src_contiguous);
            return Ok((dst, dst_shape));
        }
        // Legacy quants on devices without accelerated integer dot product
        // (e.g. RX 570): the raw-f32 `matmul_{type}_f32` mul_mm variants
        // return garbage for Q4_0/Q4_1/Q5_0/Q5_1 at 64-wide subgroups. The
        // `quantized_matvec` path is correct, so chunk m into
        // <= VULKAN_MUL_MAT_VEC_MAX_COLS-row blocks and dispatch each through
        // it. K-quants use their own Q8K path and Q8_0's raw-f32 mul_mm is
        // unaffected.
        if !self.device.inner.integer_dot_product
            && !vulkan_is_k_quant(qdtype)
            && qdtype != GgmlDType::Q8_0
            && input_m > VULKAN_MUL_MAT_VEC_MAX_COLS
            && rank == 2
            && vulkan_supports_quantized_matvec_weight(qdtype)
        {
            let mut dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
            let mut start = 0;
            while start < input_m {
                let len = (input_m - start).min(VULKAN_MUL_MAT_VEC_MAX_COLS);
                let chunk_layout = layout.narrow(0, start, len)?;
                let (chunk_dst, _) =
                    self.quantized_matvec(qdtype, qshape, storage, &chunk_layout, force_q8_1_rhs)?;
                let chunk_dst_layout = Layout::contiguous(Shape::from((len, n)));
                chunk_dst.copy_strided_src(&mut dst, start * n, &chunk_dst_layout)?;
                start += len;
            }
            return Ok((dst, dst_shape));
        }
        if input_m <= VULKAN_MUL_MAT_VEC_MAX_COLS
            && rank == 2
            && vulkan_supports_quantized_matvec_weight(qdtype)
        {
            return self.quantized_matvec(qdtype, qshape, storage, layout, force_q8_1_rhs);
        }

        let mut src_contiguous = None;
        let (src, src_layout) = if layout.is_contiguous() && layout.start_offset() == 0 {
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
        let src_elem_count = src_layout.shape().elem_count();
        let q8_1_rhs_spirv = if src.dtype == DType::F32
            && self.device.inner.integer_dot_product
            && src_elem_count % 4 == 0
        {
            vulkan_q8_1_rhs_matmul_shader_name(qdtype)?
        } else {
            None
        };
        let use_q8_1_rhs = q8_1_rhs_spirv.is_some();

        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = VulkanMatmulParams {
            m: n.try_into()?,
            n: input_m.try_into()?,
            k: k.try_into()?,
            stride_a: k.try_into()?,
            stride_b: src_stride[rank - 2].try_into()?,
            stride_d: n.try_into()?,
            batch_stride_a: 0,
            batch_stride_b: src_stride_batch_inner.try_into()?,
            batch_stride_d: (input_m * n).try_into()?,
            base_work_group_z: 0,
            num_batches: batch_count.try_into()?,
            k_split: k.try_into()?,
            ne02: 1,
            ne12: batch_inner.try_into()?,
            broadcast2: batch_inner.try_into()?,
            broadcast3: batch_outer.try_into()?,
            padded_n: input_m.try_into()?,
        };
        // k-quants: the CPU `VecDotType` is `BlockQ8K` (per-256 signed extreme,
        // f32 scale), which the fused q8_1 kernels cannot represent — their
        // `block_q8_1_x4` fields carry a per-32 f16 scale and a per-32 f16
        // integer sum, so the dp4a path would round the activation onto the
        // wrong grid (~1e-5 nmse per layer vs the CPU, ~1e-2 in whole-model
        // logits). Round the activation to the Q8K grid instead — the fused
        // Q8K dp4a kernels when available, the raw-f32 kernels otherwise —
        // exactly like the wgpu backend does.
        let is_k_quant = vulkan_is_k_quant(qdtype);
        let use_q8_1_rhs = use_q8_1_rhs && !is_k_quant;
        let q8_1_rhs_spirv = if use_q8_1_rhs { q8_1_rhs_spirv } else { None };
        // Opt-in coopmat Q8_0 GEMM (CANDLE_VK_Q8_COOPMAT, off by default).
        // The f16 MMA (`matmul_q8_0_f32_aligned_cm1`) dequantizes q8_0
        // in-shader and reads the raw f32 activations (mat2x4 vec8 loads);
        // it accumulates in f32 per 32-wide block and is the faster variant
        // in measurement, so "auto" selects it.
        // M/N tiles are loaded unguarded, so weight/activation row counts must
        // be tile-aligned; anything else falls back to dp4a.
        let q8_coopmat_f16 = match vulkan_q8_coopmat_mode() {
            Some(mode)
                if qdtype == GgmlDType::Q8_0
                    && src.dtype == DType::F32
                    && self.device.inner.cooperative_matrix =>
            {
                // The kernel pulls full BM=64 x BK and BK x BN=64 tiles from
                // the SSBOs with no bounds parameter (coopMatLoad on storage
                // buffers cannot mask), so a partial tile would read past the
                // end of the weight buffer — undefined behaviour on Vulkan
                // without robustness2. The 16-wide MMA tile is not the
                // constraint; the 64-row/column workgroup tile is.
                let aligned_mn = n % 64 == 0 && input_m % 64 == 0;
                matches!(mode, "auto" | "f16")
                    && aligned_mn
                    && k.is_multiple_of(32)
                    && vulkan_spirv_exists("matmul_q8_0_f32_aligned_cm1")
            }
            _ => false,
        };
        // Only the f16 coopmat kernel reads the raw f32 activations; the dp4a
        // kernel keeps the q8_1_x4 quantization pre-pass.
        let use_q8_1_rhs = use_q8_1_rhs && !q8_coopmat_f16;
        let q8_1_rhs_spirv = if use_q8_1_rhs { q8_1_rhs_spirv } else { None };
        // Fused Q8K dp4a path: the B side is the packed `block_q8_k` grid
        // (f32 d + int8 qs) consumed by the `matmul_{stem}_q8k` kernels.
        // F32 and F16 activations are both fused here: the F16 producer
        // converts f16 -> f32 in-shader (exact) before the identical Q8K
        // rounding, so the A-side grid is bit-compatible with the CPU
        // (f16 -> f32 -> Q8K). Residual: non-fused F16 (gate miss, e.g. no
        // integer dot product) stays on the dequantize + dense-f32 path — the
        // raw `matmul_{stem}_f16` kernel is deliberately not used, since it
        // does not round the activation onto the CPU Q8K grid.
        // `integer_dot_product` mirrors the q8_1 gate above — the dp4a shaders
        // hard-require GL_EXT_integer_dot_product — and subgroup_size <= 32
        // keeps WARP = one subgroup (the 4-warp 64x64 tile). Any false
        // condition falls back to the raw-f32 path below, unchanged.
        let fused_q8k_spirv = if !use_q8_1_rhs
            && is_k_quant
            && (src.dtype == DType::F32 || src.dtype == DType::F16)
            && src_elem_count.is_multiple_of(256)
            && self.device.inner.subgroup_size <= 32
            && self.device.inner.integer_dot_product
            && vulkan_spirv_exists(if src.dtype == DType::F32 {
                "quantize_q8_k_packed"
            } else {
                "quantize_q8_k_packed_f16"
            }) {
            let name = cached_shader_name("matmul_", vulkan_quantized_stem(qdtype)?, "_q8k");
            candle_vulkan_kernels::spirv(name).map(|words| (name, words))
        } else {
            None
        };
        let fused_q8k = fused_q8k_spirv.is_some();
        let q8_1_rhs = if use_q8_1_rhs {
            Some(quantize_f32_storage_to_q8_1_x4(
                &self.device,
                src,
                src_elem_count,
            )?)
        } else {
            None
        };
        let q8k_rhs = if !use_q8_1_rhs && is_k_quant && src_elem_count.is_multiple_of(256) {
            // Exactly one producer runs per launch: the fused dp4a kernels read
            // the packed int8 grid, the raw-f32 kernels the dequantized f32
            // stream.
            Some(if fused_q8k {
                quantize_f32_storage_to_q8_k_packed(&self.device, src, src_elem_count)?
            } else {
                quantize_f32_storage_to_q8_k(&self.device, src, src_elem_count)?
            })
        } else {
            None
        };
        let rhs_binding = q8_1_rhs
            .as_ref()
            .or(q8k_rhs.as_ref())
            .unwrap_or(&src.buffer);
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(rhs_binding),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let rhs_suffix = if use_q8_1_rhs {
            "_q8_1"
        } else {
            match src.dtype {
                DType::F32 => "_f32",
                DType::F16 => "_f16",
                other => {
                    return Err(Error::UnsupportedDTypeForOp(other, "vulkan quantized matmul").bt())
                }
            }
        };
        let spirv = if q8_coopmat_f16 {
            candle_vulkan_kernels::spirv("matmul_q8_0_f32_aligned_cm1").ok_or_else(|| {
                Error::Msg("vulkan shader matmul_q8_0_f32_aligned_cm1 not generated".into()).bt()
            })?
        } else if let Some((_, words)) = q8_1_rhs_spirv {
            words
        } else if let Some((_, words)) = fused_q8k_spirv {
            words
        } else {
            let name = cached_shader_name("matmul_", vulkan_quantized_stem(qdtype)?, rhs_suffix);
            candle_vulkan_kernels::spirv(name)
                .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?
        };
        // Tile dims must match the specialization constants selected below;
        // the dispatch grid is derived from these (BM covers params.M = candle
        // n, BN covers params.N = candle input_m).
        let mut tile_bm: usize = 64;
        let mut tile_bn: usize = 64;
        let spec = if q8_coopmat_f16 {
            // f16 coopmat (mul_mm cm1) tiles, mirroring the dense path; BK=32
            // (constant_id 3) is the quant A panel size.
            let warp = self.device.inner.subgroup_size.max(1);
            vec![
                (0, warp * 4),
                (1, 64),
                (2, 64),
                (3, 32),
                (4, 32),
                (5, 32),
                (6, 2),
                (7, 16),
                (8, 16),
                (9, 16),
                (10, warp),
            ]
        } else if use_q8_1_rhs {
            let subgroup = self.device.inner.subgroup_size.max(8);
            let subgroup32 = self.device.inner.subgroup_size.max(32);
            if vulkan_is_k_quant(qdtype) && (input_m <= 32 || n <= 32) {
                tile_bm = 32;
                tile_bn = 32;
                [
                    (0, subgroup32),
                    (1, 32),
                    (2, 32),
                    (4, 32),
                    (5, 32),
                    (6, 1),
                    (7, 2),
                    (8, 1),
                    (10, subgroup),
                ]
                .to_vec()
            } else if vulkan_is_k_quant(qdtype) {
                [
                    // Tile coverage: BLOCK/WARP == (BM/WM)*(BN/WN). Here
                    // BM=BN=64, WM=subgroup, WN=32, so the tile takes
                    // (64/subgroup)*2 warps and BLOCK stays 128 for both
                    // 32-wide (NVIDIA: 2x2 warps) and 64-wide (AMD: 1x2)
                    // subgroups. Do not scale this by the subgroup size: on
                    // AMD it would produce 4 warps and warp_c >= 1 would
                    // write past the 64-column shared panel.
                    (0, 128),
                    (1, 64),
                    (2, 64),
                    (4, subgroup),
                    (5, 32),
                    (6, 1),
                    (7, 2),
                    (8, 2),
                    (10, subgroup),
                ]
                .to_vec()
            } else {
                // Legacy quants use a 64x64 tile by default (CUDA's mmq for
                // Q8_0 runs 64 rows x 128 cols). `CANDLE_VK_Q8_TILE` selects
                // wider register blocking so both can be measured on the same
                // binary: 64x64 (32 accs/thread, default), 64x128 and 128x64
                // (64 accs/thread). All three keep the
                // BLOCK/WARP == (BM/WM)*(BN/WN) invariant, so BLOCK stays 128
                // and WNITER = (WM*WN)/(WARP*TM*TN*WMITER) is an integer.
                match vulkan_q8_tile() {
                    "64x128" => {
                        tile_bm = 64;
                        tile_bn = 128;
                        [
                            (0, 128),
                            (1, 64),
                            (2, 128),
                            (4, subgroup),
                            (5, 64),
                            (6, 2),
                            (7, 2),
                            (8, 2),
                            (10, subgroup),
                        ]
                        .to_vec()
                    }
                    "128x64" => {
                        tile_bm = 128;
                        tile_bn = 64;
                        [
                            (0, 128),
                            (1, 128),
                            (2, 64),
                            (4, 64),
                            (5, 32),
                            (6, 2),
                            (7, 2),
                            (8, 2),
                            (10, subgroup),
                        ]
                        .to_vec()
                    }
                    _ => [
                        (0, 128),
                        (1, 64),
                        (2, 64),
                        (4, subgroup),
                        (5, 32),
                        (6, 2),
                        (7, 2),
                        (8, 2),
                        (10, subgroup),
                    ]
                    .to_vec(),
                }
            }
        } else if fused_q8k {
            // k-quant fused configs: WMITER=(6,1), unlike the standard-quant
            // (6,2); WARP (=10) must be one subgroup so the dp4a tile math
            // holds.
            let subgroup = self.device.inner.subgroup_size.max(8);
            let subgroup32 = self.device.inner.subgroup_size.max(32);
            if input_m <= 32 || n <= 32 {
                tile_bm = 32;
                tile_bn = 32;
                [
                    (0, subgroup32),
                    (1, 32),
                    (2, 32),
                    (4, 32),
                    (5, 32),
                    (6, 1),
                    (7, 2),
                    (8, 1),
                    (10, subgroup),
                ]
                .to_vec()
            } else {
                [
                    // Same BLOCK/WARP == (BM/WM)*(BN/WN) invariant as the
                    // standard-quant branch: WM=subgroup, so 128 threads
                    // covers the 64x64 tile on 32- and 64-wide subgroups.
                    (0, 128),
                    (1, 64),
                    (2, 64),
                    (4, subgroup),
                    (5, 32),
                    (6, 1),
                    (7, 2),
                    (8, 2),
                    (10, subgroup),
                ]
                .to_vec()
            }
        } else {
            // L63 fix: 128 threads (4 warps) on 32-wide subgroups. mul_mm.comp
            // splits a workgroup into warp_r = warp_i % (BM / WM) and
            // warp_c = warp_i / (BM / WM) warps; with BM=64/BN=64/WM=32/WN=32
            // a full 64x64 tile needs 2x2=4 warps. 64 threads gave warp_c == 0
            // for every invocation, so only rows [0, WN) of each BN=64 tile
            // were computed and the remaining rows kept their zero-initialized
            // dst values. The same invariant bites 64-wide subgroups (AMD GCN/
            // RDNA): a fixed 128 threads yields only 2 warps of 64, so warp_c
            // is always 0 and columns [32, 64) of every tile keep the
            // uninitialized dst garbage (non-finite meshes on the RX 570).
            // Scale the workgroup with the subgroup size — four warps — which
            // keeps 128 (4x32) on NVIDIA and 256 (4x64) on AMD, matching the
            // dense-GEMM `warp * 4` convention above.
            let subgroup = self.device.inner.subgroup_size.max(1);
            [
                (0, subgroup * 4),
                (1, 64),
                (2, 64),
                (4, 32),
                (5, 32),
                (6, 2),
                (7, 4),
                (8, 2),
                (10, subgroup),
            ]
            .to_vec()
        };
        let dispatch = (
            n.div_ceil(tile_bm).try_into()?,
            input_m.div_ceil(tile_bn).try_into()?,
            batch_count.try_into()?,
        );
        if q8_coopmat_f16 {
            // Coopmat needs a full subgroup of the hardware size.
            let warp = self.device.inner.subgroup_size.max(1);
            self.device.run_compute_specialized_with_options(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                dispatch,
                Some(&spec),
                self.device.inner.compute_full_subgroups,
                Some(warp),
            )?;
        } else {
            self.device.run_compute_specialized(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                // Tile-based dispatch: mul_mm maps gl_WorkGroupID.x -> ir (M tiles
                // of BM) and .y -> ic (N tiles of BN); dispatching raw
                // n/input_m oversubscribed x by ~64x: ik >= 1 workgroups have an
                // empty K loop and write zeros at ik*batch_stride_d offsets,
                // out of bounds past dst.
                dispatch,
                Some(&spec),
            )?;
        }
        drop(src_contiguous);
        Ok((dst, dst_shape))
    }

    fn quantized_matvec(
        &self,
        qdtype: GgmlDType,
        qshape: &Shape,
        storage: &Self,
        layout: &Layout,
        force_q8_1_rhs: bool,
    ) -> Result<(Self, Shape)> {
        let rank = layout.dims().len();
        let (n, k) = qshape.dims2()?;
        let input_m = layout.dims()[rank - 2];
        if input_m == 0 || input_m > VULKAN_MUL_MAT_VEC_MAX_COLS {
            crate::bail!(
                "vulkan quantized matvec expects 1 <= input_m <= {VULKAN_MUL_MAT_VEC_MAX_COLS}, got {input_m}"
            );
        }
        let last_k = layout.dims()[rank - 1];
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with quantized weights {qshape:?}")
        }

        let mut src_contiguous = None;
        let (src, src_layout) = if layout.is_contiguous() && layout.start_offset() == 0 {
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
        if input_m > 1 && rank != 2 {
            crate::bail!(
                "vulkan quantized matvec multi-column expects rank-2 input, got rank {rank}"
            );
        }
        let batch_n = input_m > 1;
        let batch_count = if batch_n {
            input_m
        } else {
            batch_inner * batch_outer
        };
        let dispatch_y = if batch_n { 1 } else { batch_count };
        let src_elem_count = src_layout.shape().elem_count();
        let q8_1_rhs_shader = if src.dtype == DType::F32
            && self.device.inner.integer_dot_product
            && src_elem_count % 4 == 0
        {
            vulkan_q8_1_rhs_matvec_shader_name(
                &self.device,
                qdtype,
                input_m,
                k,
                false,
                force_q8_1_rhs,
            )?
        } else {
            None
        };
        let use_q8_1_rhs = q8_1_rhs_shader.is_some();
        let mut dst_dims = src_layout.dims().to_vec();
        dst_dims.pop();
        dst_dims.push(n);
        let dst_shape = Shape::from(dst_dims);
        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = VulkanMatVecParams {
            ncols: k.try_into()?,
            stride_a: k.try_into()?,
            stride_b: k.try_into()?,
            stride_d: n.try_into()?,
            batch_stride_a: if batch_n {
                0
            } else {
                qshape.elem_count().try_into()?
            },
            batch_stride_b: k.try_into()?,
            batch_stride_d: n.try_into()?,
            fusion_flags: 0,
            base_work_group_y: 0,
            ne02: 1,
            ne12: if batch_n { 1 } else { batch_inner.try_into()? },
            broadcast2: if batch_n { 1 } else { batch_inner.try_into()? },
            broadcast3: if batch_n { 1 } else { batch_outer.try_into()? },
        };
        // see quantized_matmul_impl: k-quants take the fused Q8K dp4a kernel
        // when available and the raw-f32 kernel with the Q8K-rounded activation
        // otherwise; either way the wrong-grid fused q8_1 packing is avoided.
        let is_k_quant = vulkan_is_k_quant(qdtype);
        let use_q8_1_rhs = use_q8_1_rhs && !is_k_quant;
        let q8_1_rhs_shader = if use_q8_1_rhs { q8_1_rhs_shader } else { None };
        // Fused Q8K dp4a matvec, gated exactly like the pre-fix q8_1 fused
        // path (`vulkan_should_use_mmvq` with input_m as the row count, or the
        // forced-rhs flag) plus the GEMM fused conditions. The variant name
        // must exist so a partial module registration falls back to the
        // raw-f32 kernel. Never routed for indexed/MoE matvecs.
        let fused_q8k_matvec = if !use_q8_1_rhs
            && is_k_quant
            && src.dtype == DType::F32
            && src_elem_count.is_multiple_of(256)
            && self.device.inner.subgroup_size <= 32
            && self.device.inner.integer_dot_product
            && (vulkan_should_use_mmvq(&self.device, qdtype, input_m, k) || force_q8_1_rhs)
            && vulkan_spirv_exists("quantize_q8_k_packed")
        {
            let workgroup = vulkan_dmmv_workgroup(&self.device, qdtype, input_m, k, true);
            let base_name =
                cached_shader_name("mul_mat_vec_", vulkan_quantized_stem(qdtype)?, "_q8k_f32");
            let name = vulkan_dmmv_shader_name(&self.device, qdtype, base_name, workgroup);
            candle_vulkan_kernels::spirv(name).map(|words| (name, words, workgroup))
        } else {
            None
        };
        let q8_1_rhs = if use_q8_1_rhs {
            Some(quantize_f32_storage_to_q8_1_x4(
                &self.device,
                src,
                src_elem_count,
            )?)
        } else {
            None
        };
        let q8k_rhs = if !use_q8_1_rhs && is_k_quant && src_elem_count.is_multiple_of(256) {
            // Exactly one producer runs per launch (packed int8 grid for the
            // fused dp4a kernel, dequantized f32 stream for the raw-f32 one).
            Some(if fused_q8k_matvec.is_some() {
                quantize_f32_storage_to_q8_k_packed(&self.device, src, src_elem_count)?
            } else {
                quantize_f32_storage_to_q8_k(&self.device, src, src_elem_count)?
            })
        } else {
            None
        };
        let rhs_binding = q8_1_rhs
            .as_ref()
            .or(q8k_rhs.as_ref())
            .unwrap_or(&src.buffer);
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(rhs_binding),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
        ];
        let dmmv_workgroup = q8_1_rhs_shader
            .as_ref()
            .map(|(_, _, workgroup)| *workgroup)
            .unwrap_or_else(|| vulkan_dmmv_workgroup(&self.device, qdtype, n, k, false));
        let (spirv, rows_per_group, block_size) = if use_q8_1_rhs {
            (
                q8_1_rhs_shader.unwrap().1,
                vulkan_dmmv_rows_per_group(&self.device, qdtype, true)?,
                vulkan_dmmv_block_size(&self.device, qdtype, dmmv_workgroup),
            )
        } else if let Some((_, words, fused_workgroup)) = fused_q8k_matvec {
            (
                words,
                vulkan_dmmv_rows_per_group(&self.device, qdtype, true)?,
                vulkan_dmmv_block_size(&self.device, qdtype, fused_workgroup),
            )
        } else {
            let suffix: &'static str = match src.dtype {
                DType::F32 => "_f32_f32",
                DType::F16 => "_f16_f32",
                other => {
                    return Err(
                        Error::UnsupportedDTypeForOp(other, "vulkan quantized matvec").bt(),
                    );
                }
            };
            let base_name =
                cached_shader_name("mul_mat_vec_", vulkan_quantized_stem(qdtype)?, suffix);
            let name = vulkan_dmmv_shader_name(&self.device, qdtype, base_name, dmmv_workgroup);
            let spirv = candle_vulkan_kernels::spirv(name)
                .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
            (
                spirv,
                vulkan_quantized_vec_rows(qdtype)?,
                vulkan_dmmv_block_size(&self.device, qdtype, dmmv_workgroup),
            )
        };
        let spec = [
            (0, block_size),
            (1, rows_per_group),
            (2, input_m.try_into()?),
        ];
        let use_dmmv_subgroups = vulkan_dmmv_use_subgroups(&self.device, qdtype);
        let required_subgroup_size = if use_dmmv_subgroups {
            Some(if vulkan_is_k_quant(qdtype) {
                vulkan_dmmv_subgroup_size16(&self.device)
            } else {
                vulkan_dmmv_subgroup_size(&self.device)
            })
        } else {
            None
        };
        self.device.run_compute_specialized_with_options(
            spirv,
            &bindings,
            Some(any_as_bytes(&params)),
            (
                n.div_ceil(rows_per_group as usize).try_into()?,
                dispatch_y.try_into()?,
                1,
            ),
            Some(&spec),
            use_dmmv_subgroups,
            required_subgroup_size,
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
        let _ops = self.device.lock_ops();
        self.check_same_device(storage, "quantized_indexed_moe")?;
        self.check_same_device(ids, "quantized_indexed_moe")?;
        if storage.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(
                storage.dtype,
                "vulkan quantized indexed_moe",
            )
            .bt());
        }
        if ids.dtype != DType::U32 && ids.dtype != DType::I32 {
            return Err(Error::UnsupportedDTypeForOp(
                ids.dtype,
                "vulkan quantized indexed_moe ids",
            )
            .bt());
        }
        let (num_experts, n, k) = qshape.dims3()?;
        let rank = layout.dims().len();
        if rank != 3 {
            return Err(unsupported("quantized indexed_moe rank"));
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
        if !vulkan_supports_quantized_matvec_weight(qdtype) {
            return Err(unsupported("quantized indexed_moe dtype"));
        }
        let mut src_contiguous = None;
        let (src, _src_layout) = if layout.is_contiguous() && layout.start_offset() == 0 {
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
        let mut ids_contiguous = None;
        let (ids_src, ids_layout) = if ids_l.is_contiguous() && ids_l.start_offset() == 0 {
            (ids, ids_l.clone())
        } else {
            let mut tmp = unsafe { ids.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
            ids.copy_strided_src(&mut tmp, 0, ids_l)?;
            ids_contiguous = Some(tmp);
            (
                ids_contiguous.as_ref().unwrap(),
                Layout::contiguous(ids_l.shape().clone()),
            )
        };
        let ids_stride = ids_layout.stride();
        if ids_stride[1] != 1 {
            return Err(unsupported("quantized indexed_moe ids inner stride"));
        }
        let src_elem_count = layout.shape().elem_count();
        // Q8_0 indexed MoE currently matches the native f32 rhs path more closely than
        // the q8_1 rhs MMVQ variant on Vulkan, so keep it on the direct GPU path.
        let q8_1_rhs_shader = if qdtype != GgmlDType::Q8_0
            && self.device.inner.integer_dot_product
            && src_elem_count.is_multiple_of(4)
        {
            vulkan_q8_1_rhs_matvec_shader_name(&self.device, qdtype, batch, k, true, false)?
        } else {
            None
        };
        let use_q8_1_rhs = q8_1_rhs_shader.is_some();
        let dst_shape = Shape::from((batch, topk, n));
        let dst = unsafe { storage.device.alloc_uninit(&dst_shape, DType::F32)? };
        let params = VulkanMatVecIdParams {
            ncols: k.try_into()?,
            stride_a: k.try_into()?,
            stride_b: k.try_into()?,
            stride_d: n.try_into()?,
            batch_stride_a: (n * k).try_into()?,
            batch_stride_b: (input_dim1 * k).try_into()?,
            batch_stride_d: (topk * n).try_into()?,
            fusion_flags: 0,
            nei0: topk.try_into()?,
            ne11: input_dim1.try_into()?,
            expert_i1: 0,
            nbi1: ids_stride[0].try_into()?,
        };
        let q8_1_rhs = if use_q8_1_rhs {
            Some(quantize_f32_storage_to_q8_1_x4(
                &self.device,
                src,
                src_elem_count,
            )?)
        } else {
            None
        };
        let rhs_binding = q8_1_rhs.as_ref().unwrap_or(&src.buffer);
        let bindings = [
            VulkanBinding::Storage(&self.buffer),
            VulkanBinding::Storage(rhs_binding),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&dst.buffer),
            VulkanBinding::Storage(&ids_src.buffer),
        ];
        let dmmv_workgroup = q8_1_rhs_shader
            .as_ref()
            .map(|(_, _, workgroup)| *workgroup)
            .unwrap_or_else(|| vulkan_dmmv_workgroup(&self.device, qdtype, n, k, false));
        let (spirv, rows_per_group, block_size) = if use_q8_1_rhs {
            (
                q8_1_rhs_shader.unwrap().1,
                vulkan_dmmv_rows_per_group(&self.device, qdtype, true)?,
                vulkan_dmmv_block_size(&self.device, qdtype, dmmv_workgroup),
            )
        } else {
            let base_name = cached_shader_name(
                "mul_mat_vec_id_",
                vulkan_quantized_stem(qdtype)?,
                "_f32_f32",
            );
            let name = vulkan_dmmv_shader_name(&self.device, qdtype, base_name, dmmv_workgroup);
            let spirv = candle_vulkan_kernels::spirv(name)
                .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
            (
                spirv,
                vulkan_quantized_vec_rows(qdtype)?,
                vulkan_dmmv_block_size(&self.device, qdtype, dmmv_workgroup),
            )
        };
        let spec = [(0, block_size), (1, rows_per_group), (2, 1)];
        let groups_x_max = self.device.inner.max_workgroup_count_x.max(1);
        let groups_x = (n as u32).div_ceil(rows_per_group).min(groups_x_max);
        let groups_z = (n as u32).div_ceil(groups_x);
        let use_dmmv_subgroups = vulkan_dmmv_use_subgroups(&self.device, qdtype);
        let required_subgroup_size = if use_dmmv_subgroups {
            Some(if vulkan_is_k_quant(qdtype) {
                vulkan_dmmv_subgroup_size16(&self.device)
            } else {
                vulkan_dmmv_subgroup_size(&self.device)
            })
        } else {
            None
        };
        for expert_i1 in 0..batch {
            let params = VulkanMatVecIdParams {
                expert_i1: expert_i1.try_into()?,
                ..params
            };
            self.device.run_compute_specialized_with_options(
                spirv,
                &bindings,
                Some(any_as_bytes(&params)),
                (groups_x, topk.try_into()?, groups_z),
                Some(&spec),
                use_dmmv_subgroups,
                required_subgroup_size,
            )?;
        }
        drop(ids_contiguous);
        drop(src_contiguous);
        let _ = num_experts;
        Ok((dst, dst_shape))
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        let _ops = self.device.lock_ops();
        // Recover the allocation if the mutex was poisoned so its memory and
        // the pinned-slack accounting are still released.
        let mut allocation = match self.allocation.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(allocation) = allocation.take() else {
            return;
        };
        // Refund the recycle-pool padding this buffer was charged for while it
        // was live for a smaller request (see `pinned_slack`).
        let slack = self.pinned_slack.load(Ordering::Relaxed);
        if slack > 0 {
            self.pinned_slack.store(0, Ordering::Relaxed);
            PINNED_SLACK_BYTES.fetch_sub(slack, Ordering::Relaxed);
        }
        let (last_compute_seq, last_transfer_seq) = self.last_use();
        // Rebuild the owning Arc for the pool/deferred list with the same
        // identity and last-use metadata.
        let make = |allocation: Allocation| {
            Arc::new(VulkanBuffer {
                device: self.device.clone(),
                buffer: self.buffer,
                allocation: Mutex::new(Some(allocation)),
                size: self.size,
                is_staging: self.is_staging,
                staging_kind: self.staging_kind,
                alloc_seq: self.alloc_seq,
                last_compute_seq: AtomicU64::new(last_compute_seq),
                last_transfer_seq: AtomicU64::new(last_transfer_seq),
                pinned_slack: AtomicUsize::new(0),
            })
        };
        if self.is_staging {
            // Staging buffers go back to the host-visible staging pool. Their
            // GPU references are held by `copy_retained` until the submission
            // retires, so reaching Drop means the copy has finished.
            if let Ok(mut pending) = self.device.inner.staging_pending_return.lock() {
                pending.push(make(allocation));
                return;
            }
        } else if self.size > 0 {
            // Stream-ordered recycle pool (Vulkan equivalent of CUDA's
            // `cuMemAllocAsync`): the buffer's last GPU use is already recorded
            // earlier in the queue, so a later command may reuse the memory
            // without waiting for a fence. This is what lets transients be
            // reused while their submission is still in flight instead of
            // forcing the byte-budget drain's WDDM stalls.
            if let Ok(mut pool) = self.device.inner.gpu_buffer_pool.lock() {
                let class = gpu_pool_class(self.size);
                let total = self.device.inner.gpu_pool_bytes.load(Ordering::Relaxed);
                let entry = pool.entry(class).or_default();
                if entry.len() < VulkanDevice::max_gpu_pool_per_size_class()
                    && total + self.size <= self.device.max_gpu_pool_total_bytes()
                {
                    entry.push(make(allocation));
                    let bytes = self
                        .device
                        .inner
                        .gpu_pool_bytes
                        .fetch_add(self.size, Ordering::Relaxed)
                        + self.size;
                    if VULKAN_CPU_PROFILE_ENABLED.load(Ordering::Relaxed) {
                        POOL_PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
                    }
                    self.device.note_pool_activity();
                    return;
                }
            }
        }
        // Pool full (or 0-byte buffer): route through the device-level
        // deferred-free list: the actual `allocator.free` runs in
        // `destroy_deferred_buffers` under the allocator lock (never here —
        // VulkanBuffer::drop can run while that lock is held). The entry is
        // gated by the last submission that referenced the buffer: freeing
        // earlier would race in-flight GPU work.
        self.device.push_deferred_free(
            self.buffer,
            allocation,
            self.size,
            self.is_staging,
            last_compute_seq,
            last_transfer_seq,
        );
    }
}

impl Drop for VulkanInner {
    fn drop(&mut self) {
        unsafe {
            let destroy_submission_resources = |resources: VulkanSubmissionResources| {
                self.device.destroy_fence(resources.fence, None);
                self.device
                    .destroy_command_pool(resources.command_pool, None);
                self.device
                    .destroy_descriptor_pool(resources.descriptor_pool, None);
            };

            let mut submitted_active_batches = Vec::new();
            let mut flush_active_batch_for_drop =
                |slot: &Mutex<Option<VulkanActiveBatch>>, queue: vk::Queue| {
                    if let Ok(mut slot) = slot.lock() {
                        if let Some(mut batch) = slot.take() {
                            if batch.has_commands()
                                && self
                                    .device
                                    .end_command_buffer(batch.resources.command_buffer)
                                    .is_ok()
                            {
                                let retained_strong: Vec<Arc<VulkanBuffer>> =
                                    std::mem::take(&mut batch.copy_retained);
                                let submit_info = vk::SubmitInfo::default().command_buffers(
                                    std::slice::from_ref(&batch.resources.command_buffer),
                                );
                                if self
                                    .device
                                    .queue_submit(
                                        queue,
                                        std::slice::from_ref(&submit_info),
                                        batch.resources.fence,
                                    )
                                    .is_ok()
                                {
                                    submitted_active_batches.push(VulkanPendingSubmission {
                                        resources: batch.resources,
                                        queue_kind: batch.queue_kind,
                                        seq: batch.seq,
                                        retained_buffers: retained_strong,
                                        retained_pipelines: std::mem::take(
                                            &mut batch.retained_pipelines,
                                        ),
                                        wait_semaphore: None,
                                        profile: None,
                                    });
                                    return;
                                }
                            }
                            destroy_submission_resources(batch.resources);
                        }
                    }
                };

            flush_active_batch_for_drop(&self.active_compute_batch, self.queue);
            if let Some(transfer_queue) = self.transfer_queue {
                flush_active_batch_for_drop(&self.active_transfer_batch, transfer_queue);
            }
            if let Ok(mut pending) = self.pending_submissions.lock() {
                pending.extend(submitted_active_batches);
            }

            let _ = self.device.device_wait_idle();

            if let Some(mut profiler) = self.gpu_profile.take() {
                self.device.destroy_query_pool(profiler.query_pool, None);
                self.device.destroy_buffer(profiler.results_buffer, None);
                if let Some(allocation) = profiler.allocation.take() {
                    if let Ok(mut allocator) = self.allocator.lock() {
                        if let Some(allocator) = allocator.as_mut() {
                            let _ = allocator.free(allocation);
                        }
                    }
                }
            }

            if let Ok(mut pending) = self.pending_submissions.lock() {
                for submission in pending.drain(..) {
                    if let Some(semaphore) = submission.wait_semaphore {
                        self.device.destroy_semaphore(semaphore, None);
                    }
                    destroy_submission_resources(submission.resources);
                }
            }
            {
                let mut last = self
                    .submit_sync
                    .last_signal
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(semaphore) = last.take() {
                    self.device.destroy_semaphore(semaphore, None);
                }
            }
            {
                let mut free = self
                    .submit_sync
                    .free
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for semaphore in free.drain(..) {
                    self.device.destroy_semaphore(semaphore, None);
                }
            }
            if let Ok(mut reusable) = self.reusable_compute_submissions.lock() {
                for resources in reusable.drain(..) {
                    destroy_submission_resources(resources);
                }
            }
            if let Ok(mut reusable) = self.reusable_transfer_submissions.lock() {
                for resources in reusable.drain(..) {
                    destroy_submission_resources(resources);
                }
            }
            if let Ok(mut cache) = self.pipeline_cache.lock() {
                let mut all: Vec<Arc<VulkanCachedPipeline>> = cache.retired.drain(..).collect();
                all.extend(cache.entries.drain().map(|(_, (cached, _))| cached));
                for cached in all {
                    self.device.destroy_pipeline(cached.pipeline, None);
                    self.device
                        .destroy_pipeline_layout(cached.pipeline_layout, None);
                    self.device
                        .destroy_descriptor_set_layout(cached.descriptor_set_layout, None);
                    self.device.destroy_shader_module(cached.shader, None);
                }
            }
            if let Ok(mut deferred) = self.deferred_buffer_frees.lock() {
                if let Ok(mut allocator) = self.allocator.lock() {
                    if let Some(allocator) = allocator.as_mut() {
                        for deferred in deferred.take_all() {
                            self.device.destroy_buffer(deferred.buffer, None);
                            let _ = allocator.free(deferred.allocation);
                        }
                    }
                }
            }
            // Drain staging pools: destroy all pooled staging buffers
            if let Ok(mut allocator) = self.allocator.lock() {
                if let Some(allocator) = allocator.as_mut() {
                    if let Ok(mut pending) = self.staging_pending_return.lock() {
                        for buf in pending.drain(..) {
                            if let Ok(mut alloc) = buf.allocation.lock() {
                                if let Some(allocation) = alloc.take() {
                                    self.device.destroy_buffer(buf.buffer, None);
                                    let _ = allocator.free(allocation);
                                }
                            }
                        }
                    }
                    for pool in [
                        &self.upload_staging_pool,
                        &self.readback_staging_pool,
                        &self.gpu_buffer_pool,
                    ] {
                        if let Ok(mut pool) = pool.lock() {
                            for (_, bufs) in pool.drain() {
                                for buf in bufs {
                                    if let Ok(mut alloc) = buf.allocation.lock() {
                                        if let Some(allocation) = alloc.take() {
                                            self.device.destroy_buffer(buf.buffer, None);
                                            let _ = allocator.free(allocation);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Ok(mut allocator) = self.allocator.lock() {
                let _ = allocator.take();
            }
            if self.driver_pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.driver_pipeline_cache, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, layout: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        // Always copy on the GPU. The previous contiguous fast-path memcpy'd the
        // buffer through the host (read_buffer + write_buffer), which cost a full
        // GPU drain plus a host round-trip of the entire buffer on every clone.
        // That was catastrophic for large read-only sources (e.g. the llama
        // embedding table, ~525MB F16 / 1GB F32, cloned per token during
        // index_select). A device-to-device copy is a pure GPU transfer with no
        // host round-trip and no pipeline drain, and keeps the independence
        // guarantee that the caller may write the returned storage separately.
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
        let _ops = self.device.lock_ops();
        let size = byte_len(self.dtype, self.count, "vulkan download")?;
        let bytes = self.device.read_buffer(&self.buffer, size)?;
        bytes_to_cpu_storage(self.dtype, self.count, &bytes)
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.affine(src_l, mul, add));
        }
        if self.dtype == DType::BF16 {
            // Native bf16 affine: one pass, no f32 round-trip copies.
            let spirv = candle_vulkan_kernels::spirv("scale_bf16")
                .ok_or_else(|| Error::Msg("vulkan shader scale_bf16 not generated".into()).bt())?;
            return self.run_unary_generic_with_params(layout, spirv, mul as f32, add as f32);
        }
        if self.dtype == DType::F16 {
            // Native f16 affine: one pass, no f32 round-trip copies.
            let spirv = candle_vulkan_kernels::spirv("scale_f16")
                .ok_or_else(|| Error::Msg("vulkan shader scale_f16 not generated".into()).bt())?;
            return self.run_unary_generic_with_params(layout, spirv, mul as f32, add as f32);
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan affine").bt());
        }
        let spirv = candle_vulkan_kernels::spirv("scale_f32")
            .ok_or_else(|| Error::Msg("vulkan shader scale_f32 not generated".into()).bt())?;
        // Strided/offset views are materialized on the GPU inside the
        // generic unary dispatch helper.
        self.run_unary_generic_with_params(layout, spirv, mul as f32, add as f32)
    }
    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.powf(src_l, e));
        }
        if self.dtype == DType::BF16 {
            return self.bf16_unary_via_f32(layout, |src, src_l| src.powf(src_l, e));
        }
        if self.dtype == DType::F16 {
            let src_f32 = self.materialize_to_f32(layout)?;
            let contiguous = if layout.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(layout))
            } else {
                Layout::contiguous(layout.shape())
            };
            let out_f32 = src_f32.powf(&contiguous, e)?;
            return out_f32.to_dtype(&contiguous, DType::F16);
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan powf").bt());
        }
        let spirv = candle_vulkan_kernels::spirv("powf_f32")
            .ok_or_else(|| Error::Msg("vulkan shader powf_f32 not generated".into()).bt())?;
        self.run_unary_generic_with_params(layout, spirv, e as f32, 0.0)
    }
    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.elu(src_l, alpha));
        }
        // Single fused pass with arbitrary alpha in the native storage dtype
        // (F32/F16/BF16): replaces the 6-dispatch exp + affine + zeros + cmp +
        // where_cond chain for alpha != 1 and the F32 hub round-trip for
        // F16/BF16.
        let suffix = match self.dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "vulkan elu").bt());
            }
        };
        let name = format!("elu_alpha_{suffix}");
        let spirv = candle_vulkan_kernels::spirv(&name)
            .ok_or_else(|| Error::Msg(format!("vulkan shader {name} not generated")).bt())?;
        self.run_unary_generic_with_params(layout, spirv, alpha as f32, 0.0)
    }
    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 {
            // Decode -> reduce in f32 -> (for Min/Max/Sum) re-encode to fp8.
            // ArgMin/ArgMax return u32 indices regardless of source dtype.
            let f32_storage = self.to_dtype(layout, DType::F32)?;
            let contiguous = Layout::contiguous(layout.shape().clone());
            let reduced = f32_storage.reduce_op(op, &contiguous, reduce_dims)?;
            if matches!(op, ReduceOp::ArgMin | ReduceOp::ArgMax) {
                return Ok(reduced);
            }
            // Reduced dims become 1; encode back to fp8.
            let mut out_dims = layout.dims().to_vec();
            for &dim in reduce_dims {
                out_dims[dim] = 1;
            }
            let out_layout = Layout::contiguous(crate::Shape::from(out_dims));
            return reduced.to_dtype(&out_layout, DType::F8E4M3);
        }
        let int_dtype = matches!(self.dtype, DType::U8 | DType::U32 | DType::I32 | DType::I64);
        if self.dtype != DType::F32
            && self.dtype != DType::F16
            && self.dtype != DType::BF16
            && !int_dtype
            && self.dtype != DType::F64
        {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan reduce").bt());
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
                crate::bail!("vulkan backend op reduce got out-of-range dim {dim} for rank {rank}")
            }
        }
        // Video latents are rank-5 [B,C,T,H,W] and the ggml reduce kernels are
        // rank-4. A single reduction over a row-major tensor is equivalent to a
        // reduction over the middle dim of a contiguous [outer, span, inner]
        // 3-D view, so reduce one dim at a time through that flat view
        // (element order is preserved and every kernel dispatch sees rank<=3).
        if rank > 4 {
            return self.run_reduce_rank_gt4(op, layout, reduce_dims);
        }
        if self.dtype == DType::F64 {
            if !self.device.shader_float64_supported() {
                return Err(Error::Msg(
                    "vulkan F64 reduce requires shaderFloat64 device feature".into(),
                )
                .bt());
            }
            return self.run_f64_reduce(op, layout, reduce_dims);
        }
        if int_dtype {
            return self.run_int_reduce(op, layout, reduce_dims);
        }
        let is_extrema = matches!(
            op,
            ReduceOp::ArgMax | ReduceOp::ArgMin | ReduceOp::Max | ReduceOp::Min
        );
        if matches!(self.dtype, DType::F16 | DType::BF16) && !is_extrema {
            // Sum keeps the existing F32 accumulation hub.
            let materialized_f32 = self.materialize_to_f32(layout)?;
            let contiguous_layout = Layout::contiguous(layout.shape());
            let reduced = materialized_f32.reduce_op(op, &contiguous_layout, reduce_dims)?;
            if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                return Ok(reduced);
            }
            let mut out_dims = layout.dims().to_vec();
            for &dim in reduce_dims {
                out_dims[dim] = 1;
            }
            let out_layout = Layout::contiguous(Shape::from(out_dims));
            return reduced.to_dtype(&out_layout, self.dtype);
        }

        if reduce_dims.len() > 1 {
            return self.run_reduce_multi_dim(op, layout, reduce_dims);
        }
        let dim = reduce_dims[0];
        if is_extrema {
            // Native single-pass extrema/arg-extrema: strided/offset views and
            // non-last dimensions reduce directly, with no neg/argmax/gather
            // temporaries or materializing copies.
            if dim == rank - 1 {
                return self.run_reduce_extrema_last_dim(layout, op);
            }
            return self.run_float_extrema_dim(op, layout, dim);
        }
        // Sum for F32: the last-dim kernel indexes src assuming UNIT stride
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
        self.run_sum_rows(layout)
    }
    fn cumsum_last_dim(&self, layout: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F32 && (!layout.is_contiguous() || layout.dims().len() > 4) {
            let src_f32 = self.materialize_to_f32(layout)?;
            let src_f32_layout = if layout.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(layout))
            } else {
                Layout::contiguous(layout.shape())
            };
            return src_f32.run_cumsum_last_dim(&src_f32_layout);
        }
        if self.dtype == DType::BF16 || self.dtype == DType::F16 {
            // Native F16/BF16 cumsum: rank>4 inputs are flattened to rank 4
            // (shared buffer Arc when contiguous offset-0); `run_cumsum_last_dim`
            // materializes strided/offset views in the same dtype.
            if layout.dims().len() > 4 {
                let (materialized, compact_l) = self.materialize_rank_gt4_compact(layout)?;
                return materialized.run_cumsum_last_dim(&compact_l);
            }
            return self.run_cumsum_last_dim(layout);
        }
        self.run_cumsum_last_dim(layout)
    }
    fn clamp(&self, layout: &Layout, min: f32, max: f32) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::BF16 {
            return self.bf16_unary_via_f32(layout, |src, src_l| src.clamp(src_l, min, max));
        }
        if self.dtype == DType::F16 {
            let src_f32 = self.materialize_to_f32(layout)?;
            let contiguous = if layout.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(layout))
            } else {
                Layout::contiguous(layout.shape())
            };
            let out_f32 = src_f32.clamp(&contiguous, min, max)?;
            return out_f32.to_dtype(&contiguous, DType::F16);
        }
        if self.dtype != DType::F32 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan clamp").bt());
        }
        let spirv = candle_vulkan_kernels::spirv("clamp_f32")
            .ok_or_else(|| Error::Msg("vulkan shader clamp_f32 not generated".into()).bt())?;
        self.run_unary_generic_with_params(layout, spirv, min, max)
    }
    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(rhs, "cmp")?;
        if self.dtype == DType::F8E4M3 {
            if rhs.dtype != DType::F8E4M3 {
                return Err(Error::UnsupportedDTypeForOp(rhs.dtype, "vulkan f8e4m3 cmp").bt());
            }
            let lhs_f32 = self.to_dtype(lhs_l, DType::F32)?;
            let rhs_f32 = rhs.to_dtype(rhs_l, DType::F32)?;
            let l = if lhs_l.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(lhs_l))
            } else {
                Layout::contiguous(lhs_l.shape())
            };
            let r = if rhs_l.dims().len() > 4 {
                Layout::contiguous(Self::compact_rank_gt4_shape(rhs_l))
            } else {
                Layout::contiguous(rhs_l.shape())
            };
            return lhs_f32.cmp(op, &rhs_f32, &l, &r);
        }
        // BF16 falls through to native cmp via run_cmp_u8 (packed-u16 shader).
        if self.dtype == DType::F64 {
            if !self.device.shader_float64_supported() {
                return Err(Error::Msg(
                    "vulkan F64 cmp requires shaderFloat64 device feature".into(),
                )
                .bt());
            }
            return self.run_cmp_f64(rhs, lhs_l, rhs_l, op);
        }
        self.run_cmp_u8(rhs, lhs_l, rhs_l, op)
    }
    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 && !matches!(dtype, DType::F32 | DType::F16 | DType::F8E4M3)
        {
            // Decode to f32 then convert onward (GPU-resident; matches the
            // CUDA cast matrix which routes fp8 through float internally).
            let f32_storage = self.to_dtype(layout, DType::F32)?;
            let contiguous = Layout::contiguous(layout.shape().clone());
            return f32_storage.to_dtype(&contiguous, dtype);
        }
        if self.dtype == DType::BF16 && !matches!(dtype, DType::F16 | DType::F32 | DType::BF16) {
            // No direct bf16 -> integer kernel exists; decompose into the
            // native bf16 -> f32 path followed by the native f32 -> dst cast,
            // keeping the whole chain on the GPU.
            let f32_storage = self.to_dtype(layout, DType::F32)?;
            let contiguous = Layout::contiguous(layout.shape().clone());
            return f32_storage.to_dtype(&contiguous, dtype);
        }
        let spirv = match copy_spirv(self.dtype, dtype) {
            Ok(spirv) => spirv,
            Err(err) => {
                if self.dtype == DType::F64 || dtype == DType::F64 {
                    let f32_storage = if self.dtype == DType::F32 {
                        self.try_clone(layout)?
                    } else {
                        self.to_dtype(layout, DType::F32)?
                    };
                    let contiguous = Layout::contiguous(layout.shape().clone());
                    return f32_storage.to_dtype(&contiguous, dtype);
                }
                return Err(err);
            }
        };
        self.run_unary_generic_with_params_dtype(layout, spirv, 0.0, 0.0, dtype)
    }
    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        let _ops = self.device.lock_ops();
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_unary_via_f32(layout, |src, src_l| src.unary_impl::<B>(src_l));
        }
        if self.dtype == DType::BF16 {
            // Native bf16 sqrt exists; other bf16 unaries still go through an
            // f32 materialize round-trip.
            if B::NAME == "sqrt" {
                let spirv = candle_vulkan_kernels::spirv("sqrt_bf16").ok_or_else(|| {
                    Error::Msg("vulkan shader sqrt_bf16 not generated".into()).bt()
                })?;
                return self.run_unary_generic(layout, spirv);
            }
            return self.bf16_unary_via_f32(layout, |src, src_l| src.unary_impl::<B>(src_l));
        }
        if self.dtype == DType::F64 {
            if !self.device.shader_float64_supported() {
                return Err(Error::Msg(
                    "vulkan F64 unary requires shaderFloat64 device feature".into(),
                )
                .bt());
            }
            let opcode = f64_unary_opcode(B::NAME)?;
            let spirv = candle_vulkan_kernels::spirv("unary_f64")
                .ok_or_else(|| Error::Msg("vulkan shader unary_f64 not generated".into()).bt())?;
            return self.run_unary_generic_with_params(layout, spirv, opcode, 0.0);
        }
        if self.dtype != DType::F32 && self.dtype != DType::F16 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan unary").bt());
        }
        if self.dtype == DType::F16 && matches!(B::NAME, "sin" | "cos" | "sqr" | "erf" | "recip") {
            // sqrt is excluded: native sqrt_f16 exists, the rest still go
            // through an f32 materialize round-trip.
            let contiguous_layout = Layout::contiguous(layout.shape());
            let materialized_f32 = self.to_dtype(layout, DType::F32)?;
            let (spirv, kind) = unary_spirv(B::NAME, DType::F32)?;
            let out_f32 = match kind {
                VulkanUnaryKind::Head => materialized_f32.run_unary_head(&contiguous_layout, spirv),
                VulkanUnaryKind::Generic => {
                    materialized_f32.run_unary_generic(&contiguous_layout, spirv)
                }
            }?;
            return out_f32.to_dtype(&contiguous_layout, DType::F16);
        }
        let (spirv, kind) = unary_spirv(B::NAME, self.dtype)?;
        match match kind {
            VulkanUnaryKind::Head => self.run_unary_head(layout, spirv),
            VulkanUnaryKind::Generic => self.run_unary_generic(layout, spirv),
        } {
            Ok(out) => Ok(out),
            Err(err) => Err(err),
        }
    }
    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(rhs, B::NAME)?;
        if self.dtype == DType::F8E4M3 {
            return self.f8e4m3_binary_via_f32(
                rhs,
                lhs_layout,
                rhs_layout,
                |lhs, rhs, lhs_l, rhs_l| lhs.binary_impl::<B>(rhs, lhs_l, rhs_l),
            );
        }
        if self.dtype == DType::BF16 && !matches!(B::NAME, "maximum" | "minimum") {
            let native = match B::NAME {
                "add" => vulkan_spirv_available("add_bf16_bf16_bf16"),
                "sub" => vulkan_spirv_available("sub_bf16_bf16_bf16"),
                "mul" => vulkan_spirv_available("mul_bf16_bf16_bf16"),
                "div" => vulkan_spirv_available("div_bf16_bf16_bf16"),
                _ => false,
            };
            if !native {
                return self.bf16_binary_via_f32(
                    rhs,
                    lhs_layout,
                    rhs_layout,
                    |lhs, rhs, lhs_l, rhs_l| lhs.binary_impl::<B>(rhs, lhs_l, rhs_l),
                );
            }
        }
        if self.dtype == DType::F64 {
            if !self.device.shader_float64_supported() {
                return Err(Error::Msg(
                    "vulkan F64 binary requires shaderFloat64 device feature".into(),
                )
                .bt());
            }
            return self.run_binary_f64(rhs, lhs_layout, rhs_layout, B::NAME);
        }
        if lhs_layout.dims().len() > 4 || rhs_layout.dims().len() > 4 {
            // Rank>4 operands are flattened to rank 4. Rank<=4 operands are
            // read-only here: share their buffer Arc and keep the original
            // layout; `run_binary_named` materializes non-contiguous views and
            // passes contiguous start offsets through the push constants.
            let (lhs, lhs_l) = if lhs_layout.dims().len() > 4 {
                self.materialize_rank_gt4_compact(lhs_layout)?
            } else {
                (
                    self.share_buffer(lhs_layout.shape().elem_count()),
                    lhs_layout.clone(),
                )
            };
            let (rhs, rhs_l) = if rhs_layout.dims().len() > 4 {
                rhs.materialize_rank_gt4_compact(rhs_layout)?
            } else {
                (
                    rhs.share_buffer(rhs_layout.shape().elem_count()),
                    rhs_layout.clone(),
                )
            };
            return lhs.binary_impl::<B>(&rhs, &lhs_l, &rhs_l);
        }
        match match B::NAME {
            "maximum" | "minimum"
                if matches!(self.dtype, DType::U8 | DType::U32 | DType::I32 | DType::I64) =>
            {
                self.run_binary_named(rhs, lhs_layout, rhs_layout, B::NAME)
            }
            "maximum" | "minimum" => self.run_binary_min_max(rhs, lhs_layout, rhs_layout, B::NAME),
            _ => self.run_binary_named(rhs, lhs_layout, rhs_layout, B::NAME),
        } {
            Ok(out) => Ok(out),
            Err(err) => Err(err),
        }
    }
    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(t, "where_cond")?;
        self.check_same_device(f, "where_cond")?;
        if t.dtype == DType::BF16 && !vulkan_spirv_available("where_u8_bf16") {
            return self.bf16_where_via_f32(layout, t, t_l, f, f_l);
        }
        self.run_where_u8_cond(layout, t, t_l, f, f_l)
    }
    fn conv1d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(kernel, "conv1d")?;
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "vulkan conv1d",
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
        let _ops = self.device.lock_ops();
        self.check_same_device(kernel, "conv_transpose1d")?;
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "vulkan conv_transpose1d",
            |input, input_l, kernel, kernel_l| {
                input.run_conv_transpose1d_f32(input_l, kernel, kernel_l, params)
            },
        )
    }
    fn conv2d(
        &self,
        layout: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(kernel, "conv2d")?;
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "vulkan conv2d",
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
        let _ops = self.device.lock_ops();
        self.check_same_device(kernel, "conv_transpose2d")?;
        let out_shape = Shape::from(params.out_dims());
        self.cuda_parity_conv_via_f32(
            layout,
            kernel,
            kernel_l,
            &out_shape,
            "vulkan conv_transpose2d",
            |input, input_l, kernel, kernel_l| {
                input.run_conv_transpose2d_f32(input_l, kernel, kernel_l, params)
            },
        )
    }
    fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![
            b,
            c,
            (h - kernel_size.0) / stride.0 + 1,
            (w - kernel_size.1) / stride.1 + 1,
        ]);
        self.gpu_resident_via_f32(layout, &out_shape, "vulkan avg_pool2d", |src, src_l| {
            src.run_pool2d_f32(src_l, kernel_size, stride, false)
        })
    }
    fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        let _ops = self.device.lock_ops();
        let (b, c, h, w) = layout.shape().dims4()?;
        let out_shape = Shape::from(vec![
            b,
            c,
            (h - kernel_size.0) / stride.0 + 1,
            (w - kernel_size.1) / stride.1 + 1,
        ]);
        self.gpu_resident_via_f32(layout, &out_shape, "vulkan max_pool2d", |src, src_l| {
            src.run_pool2d_f32(src_l, kernel_size, stride, true)
        })
    }
    fn upsample_nearest1d(&self, layout: &Layout, out_l: usize) -> Result<Self> {
        let _ops = self.device.lock_ops();
        let (b, c, l) = layout.shape().dims3()?;
        let rows = b * c;
        let out_shape = Shape::from(vec![b, c, out_l]);
        let tab_a = nearest_src_indices(l, out_l);
        self.run_upsample_gather_native(layout, 0, rows, 1, l, 1, out_l, &out_shape, &tab_a, &[])
    }
    fn upsample_nearest2d(&self, layout: &Layout, out_h: usize, out_w: usize) -> Result<Self> {
        let _ops = self.device.lock_ops();
        let (b, c, h, w) = layout.shape().dims4()?;
        let bc = b * c;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let tab_a = nearest_src_indices(h, out_h);
        let tab_b = nearest_src_indices(w, out_w);
        self.run_upsample_gather_native(
            layout, 1, bc, h, w, out_h, out_w, &out_shape, &tab_a, &tab_b,
        )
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
        let _ops = self.device.lock_ops();
        let (b, c, h, w) = layout.shape().dims4()?;
        let bc = b * c;
        let out_shape = Shape::from(vec![b, c, out_h, out_w]);
        let tab_a = bilinear_axis_table(h, out_h, align_corners, scale_h);
        let tab_b = bilinear_axis_table(w, out_w, align_corners, scale_w);
        self.run_upsample_gather_native(
            layout, 2, bc, h, w, out_h, out_w, &out_shape, &tab_a, &tab_b,
        )
    }
    fn gather(&self, src_l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "gather")?;
        let rank = src_l.dims().len();
        if dim + 1 == rank {
            return self.run_gather_last_dim_f32(ids, src_l, ids_l);
        }
        if rank == 0 {
            crate::bail!("vulkan gather requires rank >= 1");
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
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "scatter_set")?;
        self.check_same_device(src, "scatter_set")?;
        // CPU scatter requires a contiguous destination (offset views are
        // fine) and returns RequiresContiguous otherwise. Reject before any
        // compact/copy-back so non-contiguous views never corrupt the base.
        if !dst_l.is_contiguous() {
            return Err(Error::RequiresContiguous { op: "scatter" }.bt());
        }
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
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "scatter_add_set")?;
        self.check_same_device(src, "scatter_add_set")?;
        // Same CPU parity rule as scatter_set (CPU Scatter uses op "scatter"
        // for both in-place variants).
        if !dst_l.is_contiguous() {
            return Err(Error::RequiresContiguous { op: "scatter" }.bt());
        }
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
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "index_select")?;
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
        let _ops = self.device.lock_ops();
        self.check_same_device(ids, "index_add")?;
        self.check_same_device(src, "index_add")?;
        if dim + 1 == dst_l.dims().len() {
            let mut out = self.try_clone(dst_l)?;
            // `out` is a compact contiguous copy of the logical view, so run
            // the kernel against an offset-0 contiguous layout (CPU index_add
            // accepts arbitrary destination strides). Passing the original
            // view layout here made the kernel compact `out` again at the
            // view's start_offset and copy back out of bounds.
            let out_l = Layout::contiguous(dst_l.shape());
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
        // Index ids are 1-D (length = source size on `dim`); they index the
        // target dim after it is moved to last — do not apply tensor rank permute.
        let (ids_p, ids_pl) = if ids_l.dims().len() == 1 {
            if ids_l.is_contiguous() && ids_l.start_offset() == 0 {
                (ids.try_clone(ids_l)?, Layout::contiguous(ids_l.shape()))
            } else {
                let mut compact = unsafe { ids.device.alloc_uninit(ids_l.shape(), ids.dtype)? };
                ids.copy_strided_src(&mut compact, 0, ids_l)?;
                (compact, Layout::contiguous(ids_l.shape()))
            }
        } else {
            permute_contiguous(ids, ids_l)?
        };
        let (src_p, src_pl) = permute_contiguous(src, src_l)?;
        let dst_pl = Layout::contiguous(dst_perm_l.shape());
        dst_p.run_scatter_add_last_dim_f32(&dst_pl, &ids_p, &ids_pl, &src_p, &src_pl)?;
        let inv_l = dst_pl.permute(&inv_perm)?;
        let mut out = self.try_clone(dst_l)?;
        // `out` is compact (offset 0); writing at the view's start_offset
        // would be out of bounds / misaligned for offset views.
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
        let _ops = self.device.lock_ops();
        self.check_same_device(rhs, "matmul")?;
        self.run_matmul_f32(rhs, bmnk, lhs_l, rhs_l)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        let _ops = self.device.lock_ops();
        self.check_same_device(dst, "copy_strided_src")?;
        if self.dtype != dst.dtype {
            crate::bail!(
                "copy with inconsistent dtypes {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        if !src_l.is_contiguous() {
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
                        | DType::F64
                )
            {
                let (materialized, _) = self.materialize_rank_gt4_compact(src_l)?;
                *dst = materialized;
                return Ok(());
            }
            return match self.dtype {
                DType::F32
                | DType::F16
                | DType::BF16
                | DType::U8
                | DType::U32
                | DType::I16
                | DType::I64
                | DType::F64 => {
                    if self.try_run_fast_strided_copy(src_l, dst, dst_offset)? {
                        return Ok(());
                    }
                    self.run_copy_into(src_l, dst, dst_offset, copy_spirv(self.dtype, self.dtype)?)
                }
                _ => Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan copy_strided").bt()),
            };
        }
        let elem_size = self.dtype.size_in_bytes();
        if elem_size == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan copy").bt());
        }
        let src_offset = src_l.start_offset() * elem_size;
        let dst_offset = dst_offset * elem_size;
        let size = src_l.shape().elem_count() * elem_size;
        self.device.submit_copy_region_and_track(
            &self.buffer,
            &dst.buffer,
            src_offset,
            dst_offset,
            size,
            false,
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
        let _ops = self.device.lock_ops();
        self.check_same_device(dst, "copy2d")?;
        if self.dtype != dst.dtype {
            crate::bail!(
                "copy2d with inconsistent dtypes {:?} {:?}",
                self.dtype,
                dst.dtype
            )
        }
        if d1 == 0 || d2 == 0 {
            return Ok(());
        }
        let elem_size = self.dtype.size_in_bytes();
        if elem_size == 0 {
            return Err(Error::UnsupportedDTypeForOp(self.dtype, "vulkan copy2d").bt());
        }
        // Fully contiguous on both sides: one bulk region.
        if src_stride1 == d2 && dst_stride1 == d2 {
            let src_idx = src_offset * elem_size;
            let dst_idx = dst_offset * elem_size;
            let len = d1 * d2 * elem_size;
            self.device.submit_copy_region_and_track(
                &self.buffer,
                &dst.buffer,
                src_idx,
                dst_idx,
                len,
                false,
            )?;
            return Ok(());
        }
        // Strided: a single ggml-copy dispatch walks both sides by their row
        // strides. Region batches (one region per row) are pathological on
        // WDDM — a (2,64,518,1) pad cat cost 5.7s as 66k 4-byte regions. The
        // shader's push constants carry 32-bit offsets (`aoffset_ext` /
        // `doffset_ext` hold the high bits), so the direct dispatch is used
        // whenever both offsets fit in u32 and the row count does not
        // overflow; otherwise fall back to per-row regions.
        if src_offset <= u32::MAX as usize
            && dst_offset <= u32::MAX as usize
            && d1.checked_mul(d2).is_some()
        {
            let shape = Shape::from(vec![d1, d2]);
            let src_l = Layout::new(shape.clone(), vec![src_stride1, 1], src_offset);
            let dst_l = Layout::new(shape, vec![dst_stride1, 1], dst_offset);
            let spirv = copy_spirv(self.dtype, self.dtype)?;
            return self.run_copy_between(&src_l, dst, &dst_l, spirv);
        }
        let mut regions = Vec::with_capacity(d1);
        for i1 in 0..d1 {
            let src_idx = (i1 * src_stride1 + src_offset) * elem_size;
            let dst_idx = (i1 * dst_stride1 + dst_offset) * elem_size;
            let len = d2 * elem_size;
            regions.push(
                vk::BufferCopy::default()
                    .src_offset(src_idx as u64)
                    .dst_offset(dst_idx as u64)
                    .size(len as u64),
            );
        }
        self.device
            .submit_copy_regions_and_track(&self.buffer, &dst.buffer, &regions, false)?;
        Ok(())
    }

    fn const_set(&mut self, scalar: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        let _ops = self.device.lock_ops();
        let scalar = scalar_raw_words(scalar, self.dtype, "vulkan const_set")?;
        self.run_raw_fill_inplace(layout, scalar)
    }
}

/// Serialize GPU tests: all tests share the cached VulkanInner. Cross-thread
/// device use is now serialized by `VulkanOpLock`, but keeping tests parked on
/// a thread-local serial lock keeps them deterministic and avoids contention on
/// process-global state (seed, pools) between test threads. Every libtest test
/// runs on its own thread, so parking the serial lock in a thread-local held
/// for the thread's lifetime serializes whole tests without touching the 50+
/// device call sites.
#[cfg(test)]
fn vulkan_acquire_test_serial_slot() {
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

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(ordinal: usize) -> Result<Self> {
        #[cfg(test)]
        vulkan_acquire_test_serial_slot();
        let entry = unsafe { ash::Entry::load() }.map_err(Error::wrap)?;
        let app_name = CString::new("candle-vulkan").map_err(Error::wrap)?;
        let subgroup_size_control_ext = c"VK_EXT_subgroup_size_control";
        let cooperative_matrix_ext = vk::KHR_COOPERATIVE_MATRIX_NAME;
        let amd_gpu_shader_half_float_ext = vk::AMD_GPU_SHADER_HALF_FLOAT_NAME;
        // The bundled shaders are compiled for `--target-env=vulkan1.2`
        // (SPIR-V 1.5). Request a 1.2 instance when the loader supports it,
        // and fall back to 1.1 on older loaders / 1.0-style queries (B37).
        let api_version = match unsafe { entry.try_enumerate_instance_version() } {
            Ok(Some(version)) if version >= vk::API_VERSION_1_2 => vk::API_VERSION_1_2,
            _ => vk::API_VERSION_1_1,
        };
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(0)
            .engine_name(&app_name)
            .engine_version(0)
            .api_version(api_version);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance =
            unsafe { entry.create_instance(&instance_info, None) }.map_err(Error::wrap)?;
        let mut init_guard = VulkanInitGuard::new(instance.clone());
        let physical_devices =
            unsafe { instance.enumerate_physical_devices() }.map_err(Error::wrap)?;
        if physical_devices.is_empty() {
            crate::bail!("no vulkan physical device found")
        }
        let requested_name = std::env::var("CANDLE_VULKAN_DEVICE_NAME")
            .ok()
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty());
        let selected_device = if let Some(requested_name) = requested_name {
            let requested_name = requested_name.to_ascii_lowercase();
            physical_devices
                .iter()
                .find_map(|physical_device| {
                    let properties = unsafe { instance.get_physical_device_properties(*physical_device) };
                    let device_name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    device_name
                        .to_ascii_lowercase()
                        .contains(&requested_name)
                        .then_some((*physical_device, properties.device_type, device_name))
                })
                .ok_or_else(|| {
                    Error::msg(format!(
                        "no vulkan physical device matching CANDLE_VULKAN_DEVICE_NAME={requested_name:?}"
                    ))
                })?
        } else {
            let mut preferred: Vec<_> = physical_devices
                .iter()
                .filter_map(|physical_device| {
                    let properties =
                        unsafe { instance.get_physical_device_properties(*physical_device) };
                    (properties.device_type != vk::PhysicalDeviceType::CPU).then(|| {
                        let device_name =
                            unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
                                .to_string_lossy()
                                .into_owned();
                        (*physical_device, properties.device_type, device_name)
                    })
                })
                .collect();
            // Prefer discrete GPUs, then integrated, then virtual/other, and
            // keep the loader's enumeration order within each rank (stable
            // sort) so the ordinal mapping of equal-ranked GPUs is unchanged.
            preferred.sort_by_key(|(_, device_type, _)| vulkan_device_type_rank(*device_type));
            preferred
                .get(ordinal)
                .or_else(|| preferred.first())
                .cloned()
                .or_else(|| {
                    physical_devices.first().map(|physical_device| {
                        let properties =
                            unsafe { instance.get_physical_device_properties(*physical_device) };
                        let device_name =
                            unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
                                .to_string_lossy()
                                .into_owned();
                        (*physical_device, properties.device_type, device_name)
                    })
                })
                .ok_or_else(|| Error::msg("no vulkan physical device found"))?
        };
        let (physical_device, physical_device_type, physical_device_name) = selected_device;
        let device_extensions = unsafe {
            instance
                .enumerate_device_extension_properties(physical_device)
                .map_err(Error::wrap)?
        };
        let has_subgroup_size_control_ext = device_extensions.iter().any(|ext| unsafe {
            CStr::from_ptr(ext.extension_name.as_ptr()) == subgroup_size_control_ext
        });
        let has_cooperative_matrix_ext = device_extensions.iter().any(|ext| unsafe {
            CStr::from_ptr(ext.extension_name.as_ptr()) == cooperative_matrix_ext
        });
        let has_amd_gpu_shader_half_float_ext = device_extensions.iter().any(|ext| unsafe {
            CStr::from_ptr(ext.extension_name.as_ptr()) == amd_gpu_shader_half_float_ext
        });
        let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_size_control_properties =
            vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
        let mut integer_dot_properties =
            vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut physical_device_properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_properties)
            .push_next(&mut subgroup_size_control_properties)
            .push_next(&mut integer_dot_properties);
        unsafe {
            instance
                .get_physical_device_properties2(physical_device, &mut physical_device_properties);
        }
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let device_heap_bytes = vulkan_device_heap_bytes(&memory_properties);
        let max_workgroup_invocations = physical_device_properties
            .properties
            .limits
            .max_compute_work_group_invocations
            .max(1);
        let max_workgroup_size_log2 = floor_log2_u32(max_workgroup_invocations);
        let max_workgroup_count_x = physical_device_properties
            .properties
            .limits
            .max_compute_work_group_count[0]
            .max(1);
        let max_workgroup_count_y = physical_device_properties
            .properties
            .limits
            .max_compute_work_group_count[1]
            .max(1);
        let max_workgroup_count_z = physical_device_properties
            .properties
            .limits
            .max_compute_work_group_count[2]
            .max(1);
        let max_push_constants_size = physical_device_properties
            .properties
            .limits
            .max_push_constants_size
            .max(1);
        let vendor_id = physical_device_properties.properties.vendor_id;
        let non_coherent_atom_size = physical_device_properties
            .properties
            .limits
            .non_coherent_atom_size
            .max(1);
        let subgroup_arithmetic = subgroup_properties
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC)
            && subgroup_properties
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let subgroup_size = subgroup_properties.subgroup_size.max(1);
        let mut vulkan11_features = vk::PhysicalDeviceVulkan11Features::default();
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default();
        let mut integer_dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut subgroup_size_control_features =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        let mut cooperative_matrix_features =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut physical_features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vulkan11_features)
            .push_next(&mut vulkan12_features)
            .push_next(&mut subgroup_size_control_features)
            .push_next(&mut integer_dot_features);
        if has_cooperative_matrix_ext {
            physical_features2 = physical_features2.push_next(&mut cooperative_matrix_features);
        }
        unsafe {
            instance.get_physical_device_features2(physical_device, &mut physical_features2);
        }
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family_index = queue_families
            .iter()
            .enumerate()
            .find_map(|(index, props)| {
                let flags = props.queue_flags;
                (flags.contains(vk::QueueFlags::COMPUTE)
                    && !flags.contains(vk::QueueFlags::GRAPHICS))
                .then_some(index as u32)
            })
            .or_else(|| {
                queue_families
                    .iter()
                    .enumerate()
                    .find_map(|(index, props)| {
                        props
                            .queue_flags
                            .contains(vk::QueueFlags::COMPUTE)
                            .then_some(index as u32)
                    })
            })
            .ok_or_else(|| Error::msg("no vulkan compute queue family found"))?;
        let transfer_queue_family_index = if !VulkanDevice::transfer_queue_enabled() {
            // Measurement/debug knob: a dedicated transfer queue forces a full
            // cross-queue synchronisation around every large copy (compute
            // flushes and waits before the copy is recorded, and compute waits
            // for the copy to retire), which on WDDM costs a fence wait per
            // copy. With copies on the compute queue the same ordering is
            // implicit in submission order.
            None
        } else {
            queue_families
                .iter()
                .enumerate()
                .find_map(|(index, props)| {
                    let flags = props.queue_flags;
                    (flags.contains(vk::QueueFlags::TRANSFER)
                        && !flags.contains(vk::QueueFlags::COMPUTE)
                        && !flags.contains(vk::QueueFlags::GRAPHICS))
                    .then_some(index as u32)
                })
                .or_else(|| {
                    queue_families
                        .iter()
                        .enumerate()
                        .find_map(|(index, props)| {
                            (props.queue_flags.contains(vk::QueueFlags::TRANSFER)
                                && index as u32 != queue_family_index)
                                .then_some(index as u32)
                        })
                })
                .filter(|idx| *idx != queue_family_index)
        };
        let robust_buffer_access = physical_features2.features.robust_buffer_access == vk::TRUE;
        let shader_int64 = physical_features2.features.shader_int64 == vk::TRUE;
        let shader_float64 = physical_features2.features.shader_float64 == vk::TRUE;
        // Some AMD devices advertise VK_AMD_gpu_shader_half_float while
        // exposing core shaderFloat16=false: this is GCN 1.0-1.3 (e.g. RX 570 /
        // amdvlk), where F16 is either emulated (GCN 1.0/1.1) or 1:1 native
        // (GCN 1.2/1.3 Tonga/Fiji/Polaris). Hybrid policy on those devices:
        //  - Effective F16 capability (`shader_float16`) stays TRUE via the
        //    vendor extension so Lux3D F16 block math / VAE torso keeps the
        //    lower-VRAM F16 path.
        //  - Native/coopmat F16 GEMM eligibility (`native_f16_matmul`) is
        //    gated ONLY on core `shaderFloat16`. Measured on RX 570, the
        //    F16-input/F32-compute fallback (`matmul_f16_*_fp32`) is faster
        //    than the native F16 GEMM kernels, so GCN 1.x falls through to
        //    `matmul_f16_aligned_fp32` / `matmul_f16_fp32`.
        // Core-`shaderFloat16` devices (newer AMD GCN/RDNA/CDNA and NVIDIA)
        // keep native F16 GEMM and cooperative-matrix cm1 automatically.
        // The extension is still enabled below when advertised alongside
        // 16-bit storage so SPIR-V `Float16` capability stays authorized.
        let amd_gpu_shader_half_float = has_amd_gpu_shader_half_float_ext
            && vulkan11_features.storage_buffer16_bit_access == vk::TRUE;
        let core_shader_float16 = vulkan12_features.shader_float16 == vk::TRUE;
        let shader_float16 = core_shader_float16 || amd_gpu_shader_half_float;
        let native_f16_matmul = core_shader_float16;
        let vulkan_memory_model = vulkan12_features.vulkan_memory_model == vk::TRUE;
        let integer_dot_product = integer_dot_features.shader_integer_dot_product == vk::TRUE
            && integer_dot_properties.integer_dot_product4x8_bit_packed_signed_accelerated
                == vk::TRUE;
        // Int8 tensor-core MMA shape for the mmq coopmat kernel: signed 8-bit
        // A/B, signed 32-bit accumulate/result, subgroup scope, 16x16 tiles.
        // K size (16 or 32) is passed to the kernel as the TK spec constant.
        // F16 shape for matmul_f16_{aligned_,}cm1: F16 A/B, F32 C/result,
        // subgroup scope, 16x16x16 (matching the cm1 shader's 16x16 MMA).
        let (coopmat_int8, coopmat_int8_k, coopmat_f16) = if has_cooperative_matrix_ext {
            let mut int8_k = 0u32;
            let mut f16 = false;
            if let Ok(props) = unsafe {
                ash::khr::cooperative_matrix::Instance::new(&entry, &instance)
                    .get_physical_device_cooperative_matrix_properties(physical_device)
            } {
                for prop in props {
                    if prop.m_size == 16
                        && prop.n_size == 16
                        && (prop.k_size == 16 || prop.k_size == 32)
                        && prop.scope == vk::ScopeKHR::SUBGROUP
                        && prop.a_type == vk::ComponentTypeKHR::SINT8
                        && prop.b_type == vk::ComponentTypeKHR::SINT8
                        && prop.c_type == vk::ComponentTypeKHR::SINT32
                        && prop.result_type == vk::ComponentTypeKHR::SINT32
                    {
                        int8_k = int8_k.max(prop.k_size);
                    }
                    if prop.m_size == 16
                        && prop.n_size == 16
                        && prop.k_size == 16
                        && prop.scope == vk::ScopeKHR::SUBGROUP
                        && prop.a_type == vk::ComponentTypeKHR::FLOAT16
                        && prop.b_type == vk::ComponentTypeKHR::FLOAT16
                        && prop.c_type == vk::ComponentTypeKHR::FLOAT32
                        && prop.result_type == vk::ComponentTypeKHR::FLOAT32
                    {
                        f16 = true;
                    }
                }
            }
            (int8_k != 0, int8_k, f16)
        } else {
            (false, 0, false)
        };
        // cm1 shaders run four subgroup tiles per workgroup (2x2 warp grid
        // for the 64x64 BM/BN tile), so the workgroup is `subgroup_size * 4`.
        // Gate the coopmat capability on the device accepting that many
        // invocations; otherwise no cm1 kernel is selectable.
        let cooperative_matrix = has_cooperative_matrix_ext
            && cooperative_matrix_features.cooperative_matrix == vk::TRUE
            && vulkan_spirv_exists("matmul_f32_f32_aligned_cm1")
            && subgroup_size.saturating_mul(4) <= max_workgroup_invocations;
        let subgroup_size_control = has_subgroup_size_control_ext
            && subgroup_size_control_features.subgroup_size_control == vk::TRUE;
        let compute_full_subgroups = subgroup_size_control
            && subgroup_size_control_features.compute_full_subgroups == vk::TRUE;
        let subgroup_min_size = subgroup_size_control_properties.min_subgroup_size.max(1);
        let subgroup_max_size = subgroup_size_control_properties.max_subgroup_size.max(1);
        let mut enabled_features = vk::PhysicalDeviceFeatures::default();
        if robust_buffer_access {
            enabled_features.robust_buffer_access = vk::TRUE;
        }
        // 64-bit integers are needed by the Candle-owned I64 cast kernels.
        if shader_int64 {
            enabled_features.shader_int64 = vk::TRUE;
        }
        if shader_float64 {
            enabled_features.shader_float64 = vk::TRUE;
        }
        let mut enabled_vulkan11 = vk::PhysicalDeviceVulkan11Features::default();
        // The ggml shader corpus reads 16-bit storage buffers throughout.
        if vulkan11_features.storage_buffer16_bit_access == vk::TRUE {
            enabled_vulkan11.storage_buffer16_bit_access = vk::TRUE;
        }
        if vulkan11_features.uniform_and_storage_buffer16_bit_access == vk::TRUE {
            enabled_vulkan11.uniform_and_storage_buffer16_bit_access = vk::TRUE;
        }
        let mut enabled_vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
        if vulkan_memory_model {
            enabled_vulkan12.vulkan_memory_model = vk::TRUE;
        }
        // 8-bit storage backs both the quantized blocks and the U8 cast family.
        if vulkan12_features.storage_buffer8_bit_access == vk::TRUE {
            enabled_vulkan12.storage_buffer8_bit_access = vk::TRUE;
        }
        if vulkan12_features.uniform_and_storage_buffer8_bit_access == vk::TRUE {
            enabled_vulkan12.uniform_and_storage_buffer8_bit_access = vk::TRUE;
        }
        if vulkan12_features.shader_int8 == vk::TRUE {
            enabled_vulkan12.shader_int8 = vk::TRUE;
        }
        if vulkan12_features.shader_float16 == vk::TRUE {
            enabled_vulkan12.shader_float16 = vk::TRUE;
        }
        let mut enabled_integer_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        if integer_dot_product {
            enabled_integer_dot.shader_integer_dot_product = vk::TRUE;
        }
        let mut enabled_cooperative_matrix =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        if cooperative_matrix {
            enabled_cooperative_matrix.cooperative_matrix = vk::TRUE;
        }
        let mut enabled_subgroup_size_control =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        if subgroup_size_control {
            enabled_subgroup_size_control.subgroup_size_control = vk::TRUE;
            if compute_full_subgroups {
                enabled_subgroup_size_control.compute_full_subgroups = vk::TRUE;
            }
        }
        let priorities = [1.0f32];
        let mut queue_infos = Vec::with_capacity(2);
        queue_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities),
        );
        if let Some(transfer_family) = transfer_queue_family_index {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(transfer_family)
                    .queue_priorities(&priorities),
            );
        }
        let mut enabled_extension_names = Vec::new();
        if has_subgroup_size_control_ext {
            enabled_extension_names.push(subgroup_size_control_ext.as_ptr());
        }
        if cooperative_matrix {
            enabled_extension_names.push(cooperative_matrix_ext.as_ptr());
        }
        if amd_gpu_shader_half_float {
            enabled_extension_names.push(amd_gpu_shader_half_float_ext.as_ptr());
        }
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_features(&enabled_features)
            .enabled_extension_names(&enabled_extension_names);
        device_info = device_info.push_next(&mut enabled_vulkan11);
        device_info = device_info.push_next(&mut enabled_vulkan12);
        if subgroup_size_control {
            device_info = device_info.push_next(&mut enabled_subgroup_size_control);
        }
        if integer_dot_product {
            device_info = device_info.push_next(&mut enabled_integer_dot);
        }
        if cooperative_matrix {
            device_info = device_info.push_next(&mut enabled_cooperative_matrix);
        }
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(Error::wrap)?;
        init_guard.attach_device(device.clone());
        let driver_pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .map_err(Error::wrap)?;
        init_guard.attach_pipeline_cache(driver_pipeline_cache);
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let transfer_queue =
            transfer_queue_family_index.map(|family| unsafe { device.get_device_queue(family, 0) });
        let mut allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: false,
            // Default 256MB initial blocks (measured: a 16MB cap — even with
            // growth to 256MB — regressed batched large-matmul ~3x from
            // allocator block cycling). The smoke-test-suite OOM those caps
            // fixed is instead handled by the per-device block ceiling below.
            allocation_sizes: AllocationSizes::new(256 * 1024 * 1024, 64 * 1024 * 1024),
        })
        .map_err(Error::wrap)?;
        init_guard.disarm();
        // Profiler setup must stay fail-soft: any error simply disables it.
        if std::env::var("CANDLE_VULKAN_CPU_PROFILE")
            .map(|v| v != "0")
            .unwrap_or(false)
        {
            VULKAN_CPU_PROFILE_ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let mut gpu_profile = None;
        if gpu_profile_enabled() {
            gpu_profile = VulkanGpuProfiler::new(
                &device,
                &instance,
                physical_device,
                queue_family_index,
                &mut allocator,
            );
        }
        let inner = Arc::new(VulkanInner {
            op_lock: Arc::new(VulkanOpLock::new()),
            ordinal,
            physical_device_name,
            physical_device_type,
            _entry: entry,
            instance,
            physical_device,
            vendor_id,
            integer_dot_product,
            shader_float64,
            shader_float16,
            native_f16_matmul,
            amd_gpu_shader_half_float,
            cooperative_matrix,
            coopmat_int8,
            coopmat_int8_k,
            coopmat_f16,
            subgroup_arithmetic,
            subgroup_size,
            subgroup_size_control,
            compute_full_subgroups,
            subgroup_min_size,
            subgroup_max_size,
            max_workgroup_size_log2,
            max_workgroup_count_x,
            max_workgroup_count_y,
            max_workgroup_count_z,
            max_push_constants_size,
            robust_buffer_access,
            vulkan_memory_model,
            non_coherent_atom_size,
            device,
            driver_pipeline_cache,
            queue_family_index,
            queue,
            transfer_queue_family_index,
            transfer_queue,
            allocator: Mutex::new(Some(allocator)),
            seed_value: RwLock::new(299_792_458),
            pipeline_cache: Mutex::new(VulkanPipelineCacheState::new()),
            pending_submissions: Mutex::new(Vec::new()),
            active_compute_batch: Mutex::new(None),
            active_transfer_batch: Mutex::new(None),
            reusable_compute_submissions: Mutex::new(Vec::new()),
            reusable_transfer_submissions: Mutex::new(Vec::new()),
            submit_sync: VulkanQueueSubmitSync::new(),
            deferred_buffer_frees: Mutex::new(VulkanDeferredFreeList::new()),
            alloc_cleanup_debt: AtomicU32::new(0),
            upload_staging_pool: Mutex::new(HashMap::default()),
            readback_staging_pool: Mutex::new(HashMap::default()),
            staging_pending_return: Mutex::new(Vec::new()),
            gpu_buffer_pool: Mutex::new(HashMap::default()),
            gpu_pool_bytes: AtomicUsize::new(0),
            pool_budgets: VulkanPoolBudgets::from_heap_bytes(device_heap_bytes),
            gpu_pool_last_activity_ms: AtomicU64::new(vulkan_pool_clock_ms()),
            gpu_profile,
            next_buffer_seq: AtomicU64::new(1),
            next_compute_batch_seq: AtomicU64::new(0),
            next_transfer_batch_seq: AtomicU64::new(0),
            retired_compute_batch_seq: AtomicU64::new(0),
            retired_transfer_batch_seq: AtomicU64::new(0),
            transfer_submission_seq: AtomicU64::new(0),
            transfer_deps_seen: AtomicU64::new(0),
        });
        // Device cache: `Device::new_vulkan(ordinal)` is called per test /
        // per component in the wild, but VulkanInner holds GPU resources that
        // are never reclaimed while any VulkanBuffer exists (the buffer ->
        // Arc<VulkanInner> -> pool -> Arc<VulkanBuffer> cycle keeps the device
        // alive), so repeated construction leaks ~a device's full allocator
        // footprint each time (the smoke suite exhausted 12GB after ~24
        // devices). Dedup by ordinal: the first construction wins and later
        // calls share it. `same_device` is Arc::ptr_eq, so sharing is
        // semantically indistinguishable from re-construction.
        static DEVICE_CACHE: std::sync::OnceLock<Mutex<Vec<Arc<VulkanInner>>>> =
            std::sync::OnceLock::new();
        let cache = DEVICE_CACHE.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(mut devices) = cache.lock() {
            if let Some(existing) = devices.iter().find(|d| d.ordinal == ordinal) {
                drop(inner);
                return Ok(Self {
                    inner: existing.clone(),
                });
            }
            devices.push(inner.clone());
        }
        Ok(Self { inner })
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Vulkan {
            gpu_id: self.inner.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        let count = shape.elem_count();
        let size = byte_len(dtype, count, "vulkan zeros")?;
        // Vulkan can't allocate 0-byte buffers; use a 1-byte dummy for empty shapes.
        let alloc_size = size.max(1);
        let buffer = self.create_buffer(alloc_size, "candle-vulkan-zeros")?;
        // vkCmdFillBuffer needs a 4-byte-aligned whole fill; WHOLE_SIZE satisfies
        // that for any buffer, so only the odd-size dummy falls back to upload.
        if alloc_size % 4 == 0 {
            self.submit_fill_zero_and_track(&buffer)?;
        } else {
            self.write_buffer(&buffer, &vec![0u8; alloc_size])?;
        }
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        let count = shape.elem_count();
        let size = byte_len(dtype, count, "vulkan alloc_uninit")?;
        // Vulkan can't allocate 0-byte buffers; use a 1-byte dummy for empty shapes.
        let alloc_size = size.max(1);
        let buffer = cpu_phase!("alloc_uninit", {
            self.create_buffer(alloc_size, "candle-vulkan-alloc-uninit")?
        });
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
        })
    }

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        if data.is_empty() {
            return self.storage_from_cpu_storage(&T::to_cpu_storage(data));
        }
        // Upload straight from the caller's slice: building an owned CpuStorage
        // first would add a full-size host copy of the data per upload.
        let bytes = typed_as_bytes(data);
        let buffer = if bytes.len() >= Self::WEIGHT_DEDICATED_THRESHOLD_BYTES {
            self.create_dedicated_buffer(bytes.len(), "candle-vulkan-upload")?
        } else {
            self.create_buffer(bytes.len(), "candle-vulkan-upload")?
        };
        self.write_buffer(&buffer, bytes)?;
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count: data.len(),
            dtype: T::DTYPE,
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        let (dtype, count, bytes) = cpu_storage_to_bytes(storage)?;
        // Weights at/above this size are given a dedicated exact-sized block so
        // they do not leave intra-block slack when sub-allocated into shared
        // 256MB blocks (measured ~754MB slack on the 16B MoE). Small weights
        // stay sub-allocated (they pack tightly with negligible slack and avoid
        // per-dedicated tiny-allocation driver overhead).
        let buffer = if bytes.len() >= Self::WEIGHT_DEDICATED_THRESHOLD_BYTES {
            self.create_dedicated_buffer(bytes.len(), "candle-vulkan-upload")?
        } else {
            // Vulkan cannot create 0-byte buffers (empty tensors, e.g. a zero
            // sized input grid); allocate a 1-byte dummy like alloc_uninit.
            self.create_buffer(bytes.len().max(1), "candle-vulkan-upload")?
        };
        if !bytes.is_empty() {
            self.write_buffer(&buffer, bytes)?;
        }
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        self.storage_from_cpu_storage(&storage)
    }

    fn rand_uniform(
        &self,
        shape: &Shape,
        dtype: DType,
        min: f64,
        max: f64,
    ) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        self.rand_uniform_gpu(shape, dtype, min, max)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<Self::Storage> {
        let _ops = self.lock_ops();
        self.rand_normal_gpu(shape, dtype, mean, std)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        let _ops = self.lock_ops();
        let mut guard = self
            .inner
            .seed_value
            .write()
            .map_err(|_| Error::msg("vulkan seed lock poisoned"))?;
        *guard = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        let _ops = self.lock_ops();
        let guard = self
            .inner
            .seed_value
            .read()
            .map_err(|_| Error::msg("vulkan seed lock poisoned"))?;
        Ok(*guard)
    }

    fn synchronize(&self) -> Result<()> {
        let _ops = self.lock_ops();
        self.synchronize_pending()
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use crate::quantized::k_quants::{BlockQ8K, GgmlType};
    use crate::Module;
    use float8::F8E4M3 as f8e4m3;

    fn exact_q8_1_x4_bytes(xs: &[f32]) -> Vec<u8> {
        assert_eq!(xs.len() % 128, 0);
        let mut out = Vec::new();
        for x4 in xs.chunks_exact(128) {
            let mut ds = [0u16; 8];
            let mut qs = [0i32; 32];
            for block_idx in 0..4 {
                let block = &x4[block_idx * 32..(block_idx + 1) * 32];
                let mut amax = 0f32;
                for &x in block {
                    amax = amax.max(x.abs());
                }
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let mut qbytes = [0u8; 32];
                let mut sum = 0i32;
                for i in 0..16 {
                    let q0 = f32::round(block[i] * id) as i8;
                    let q1 = f32::round(block[i + 16] * id) as i8;
                    qbytes[i] = q0 as u8;
                    qbytes[i + 16] = q1 as u8;
                    sum += q0 as i32 + q1 as i32;
                }
                ds[block_idx * 2] = half::f16::from_f32(d).to_bits();
                ds[block_idx * 2 + 1] = half::f16::from_f32(sum as f32 * d).to_bits();
                for i in 0..8 {
                    let base = i * 4;
                    qs[block_idx * 8 + i] = i32::from_le_bytes([
                        qbytes[base],
                        qbytes[base + 1],
                        qbytes[base + 2],
                        qbytes[base + 3],
                    ]);
                }
            }
            for bits in ds {
                out.extend_from_slice(&bits.to_le_bytes());
            }
            for packed in qs {
                out.extend_from_slice(&packed.to_le_bytes());
            }
        }
        out
    }

    #[test]
    #[ignore]
    fn vulkan_conv1d_im2col_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let src_vals = vec![1.0f32, 2.0, 3.0, 4.0];
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals))?;
        let src_l = Layout::contiguous((1, 1, 4));
        let params = crate::conv::ParamsConv1D {
            b_size: 1,
            l_in: 4,
            c_out: 1,
            c_in: 1,
            k_size: 3,
            padding: 0,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let col = src.run_im2col_conv1d_f32(&src_l, &params)?;
        let col_cpu = col.to_cpu_storage()?;
        let got = match col_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from im2col: {other:?}"),
        };
        let expected = vec![1.0f32, 2.0, 3.0, 2.0, 3.0, 4.0];
        assert_eq!(got, expected);

        let params_pad = crate::conv::ParamsConv1D {
            padding: 1,
            ..params
        };
        let col_pad = src.run_im2col_conv1d_f32(&src_l, &params_pad)?;
        let col_pad_cpu = col_pad.to_cpu_storage()?;
        let got_pad = match col_pad_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from im2col (pad): {other:?}"),
        };
        let expected_pad = vec![
            0.0f32, 1.0, 2.0, //
            1.0, 2.0, 3.0, //
            2.0, 3.0, 4.0, //
            3.0, 4.0, 0.0,
        ];
        assert_eq!(got_pad, expected_pad);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv1d_matmul_stage_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let src_vals = vec![1.0f32, 2.0, 3.0, 4.0];
        let kernel_vals = vec![1.0f32, 0.0, 1.0];
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals))?;
        let kernel = device.storage_from_cpu_storage(&CpuStorage::F32(kernel_vals))?;
        let src_l = Layout::contiguous((1, 1, 4));
        let _kernel_l = Layout::contiguous((1, 1, 3));
        let params = crate::conv::ParamsConv1D {
            b_size: 1,
            l_in: 4,
            c_out: 1,
            c_in: 1,
            k_size: 3,
            padding: 0,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let col = src.run_im2col_conv1d_f32(&src_l, &params)?;
        let b = params.b_size;
        let n = params.c_out;
        let l_out = params.l_out();
        let k = params.k_size * params.c_in;
        let m = l_out;
        let col_l = Layout::contiguous((b * m, k));
        let kernel_l_mm = Layout::contiguous_with_offset((n, k), 0).transpose(0, 1)?;
        let res = col.matmul(&kernel, (1, b * m, n, k), &col_l, &kernel_l_mm)?;

        let res_cpu = res.to_cpu_storage()?;
        let got_res = match res_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv1d matmul stage: {other:?}"),
        };
        assert_eq!(got_res, vec![4.0f32, 6.0]);

        let res_l = Layout::contiguous((b, l_out, n)).transpose(1, 2)?;
        let mut out = unsafe { device.alloc_uninit(&Shape::from(params.out_dims()), DType::F32)? };
        res.copy_strided_src(&mut out, 0, &res_l)?;
        let out_cpu = out.to_cpu_storage()?;
        let got_out = match out_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv1d out stage: {other:?}"),
        };
        assert_eq!(got_out, vec![4.0f32, 6.0]);

        let params_pad = crate::conv::ParamsConv1D {
            padding: 1,
            ..params
        };
        let col_pad = src.run_im2col_conv1d_f32(&src_l, &params_pad)?;
        let b = params_pad.b_size;
        let n = params_pad.c_out;
        let l_out = params_pad.l_out();
        let k = params_pad.k_size * params_pad.c_in;
        let m = l_out;
        let col_pad_l = Layout::contiguous((b * m, k));
        let res_pad = col_pad.matmul(&kernel, (1, b * m, n, k), &col_pad_l, &kernel_l_mm)?;
        let res_pad_cpu = res_pad.to_cpu_storage()?;
        let got_res_pad = match res_pad_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv1d matmul stage (pad): {other:?}"),
        };
        assert_eq!(got_res_pad, vec![2.0f32, 4.0, 6.0, 3.0]);

        let res_pad_l = Layout::contiguous((b, l_out, n)).transpose(1, 2)?;
        let mut out_pad =
            unsafe { device.alloc_uninit(&Shape::from(params_pad.out_dims()), DType::F32)? };
        res_pad.copy_strided_src(&mut out_pad, 0, &res_pad_l)?;
        let out_pad_cpu = out_pad.to_cpu_storage()?;
        let got_out_pad = match out_pad_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv1d out stage (pad): {other:?}"),
        };
        assert_eq!(got_out_pad, vec![2.0f32, 4.0, 6.0, 3.0]);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv1d_large_multi_channel_stage_probe() -> Result<()> {
        fn deterministic_f32_data(len: usize, seed: u64) -> Vec<f32> {
            let mut state = seed | 1;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let bits = ((state >> 41) as u32) | 0x3f80_0000;
                    (f32::from_bits(bits) - 1.0) * 2.0 - 1.0
                })
                .collect()
        }

        fn max_abs_diff(actual: &[f32], expected: &[f32]) -> (usize, f32, f32, f32) {
            let mut best_idx = 0usize;
            let mut best_actual = 0f32;
            let mut best_expected = 0f32;
            let mut best_diff = 0f32;
            for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                let diff = (a - e).abs();
                if diff > best_diff {
                    best_idx = idx;
                    best_actual = *a;
                    best_expected = *e;
                    best_diff = diff;
                }
            }
            (best_idx, best_actual, best_expected, best_diff)
        }

        fn conv1d_im2col_reference(
            input: &[f32],
            c_in: usize,
            l_in: usize,
            k_size: usize,
            padding: usize,
        ) -> Vec<f32> {
            let l_out = l_in;
            let chw = c_in * k_size;
            let mut out = vec![0f32; l_out * chw];
            for ow in 0..l_out {
                for ic in 0..c_in {
                    for kx in 0..k_size {
                        let src_x = ow as isize + kx as isize - padding as isize;
                        let val = if (0..l_in as isize).contains(&src_x) {
                            input[ic * l_in + src_x as usize]
                        } else {
                            0.0
                        };
                        let chw_idx = ic * k_size + kx;
                        out[ow * chw + chw_idx] = val;
                    }
                }
            }
            out
        }

        let cpu = crate::Device::Cpu;
        let device = VulkanDevice::new(0)?;
        let c_in = 80usize;
        let c_out = 384usize;
        let l_in = 3000usize;
        let k_size = 3usize;
        let padding = 1usize;

        let src_vals = deterministic_f32_data(c_in * l_in, 0x5151);
        let kernel_vals = deterministic_f32_data(c_out * c_in * k_size, 0xA11CE);

        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals.clone()))?;
        let kernel = device.storage_from_cpu_storage(&CpuStorage::F32(kernel_vals.clone()))?;
        let src_l = Layout::contiguous((1, c_in, l_in));
        let params = crate::conv::ParamsConv1D {
            b_size: 1,
            l_in,
            c_out,
            c_in,
            k_size,
            padding,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let col = src.run_im2col_conv1d_f32(&src_l, &params)?;
        let col_cpu = match col.to_cpu_storage()? {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from large conv1d im2col: {other:?}"),
        };
        let expected_col = conv1d_im2col_reference(&src_vals, c_in, l_in, k_size, padding);
        let (idx, got, expected, diff) = max_abs_diff(&col_cpu, &expected_col);
        assert!(
            diff <= 1e-6,
            "large conv1d im2col mismatch at idx {idx}: got {got}, expected {expected}, diff {diff}"
        );

        let b = params.b_size;
        let n = params.c_out;
        let l_out = params.l_out();
        let k = params.k_size * params.c_in;
        let m = l_out;
        let col_l = Layout::contiguous((b * m, k));
        let kernel_l_mm = Layout::contiguous_with_offset((n, k), 0).transpose(0, 1)?;
        let res = col.matmul(&kernel, (1, b * m, n, k), &col_l, &kernel_l_mm)?;
        let res_cpu = match res.to_cpu_storage()? {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from large conv1d matmul: {other:?}"),
        };

        let col_ref = crate::Tensor::from_slice(&expected_col, (l_out, k), &cpu)?;
        let kernel_ref = crate::Tensor::from_slice(&kernel_vals, (c_out, c_in, k_size), &cpu)?;
        let kernel_ref = kernel_ref.reshape((c_out, k))?;
        let expected_res = col_ref.matmul(&kernel_ref.t()?)?;
        let expected_res = expected_res.flatten_all()?.to_vec1::<f32>()?;
        let (idx, got, expected, diff) = max_abs_diff(&res_cpu, &expected_res);
        assert!(
            diff <= 1e-3,
            "large conv1d matmul mismatch at idx {idx}: got {got}, expected {expected}, diff {diff}"
        );

        let res_l = Layout::contiguous((b, l_out, n)).transpose(1, 2)?;
        let mut out = unsafe { device.alloc_uninit(&Shape::from(params.out_dims()), DType::F32)? };
        res.copy_strided_src(&mut out, 0, &res_l)?;
        let out_cpu = match out.to_cpu_storage()? {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from large conv1d reorder: {other:?}"),
        };
        let expected_out = expected_res
            .chunks_exact(n)
            .enumerate()
            .flat_map(|(ow, row)| (0..n).map(move |oc| (oc, ow, row[oc])))
            .fold(vec![0f32; n * l_out], |mut acc, (oc, ow, value)| {
                acc[oc * l_out + ow] = value;
                acc
            });
        let (idx, got, expected, diff) = max_abs_diff(&out_cpu, &expected_out);
        assert!(
            diff <= 1e-3,
            "large conv1d reorder mismatch at idx {idx}: got {got}, expected {expected}, diff {diff}"
        );
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv2d_native_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let src_vals = vec![
            1.0f32, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 9.0,
        ];
        let kernel_vals = vec![
            1.0f32, 0.0, //
            0.0, 1.0,
        ];
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals))?;
        let kernel = device.storage_from_cpu_storage(&CpuStorage::F32(kernel_vals))?;
        let src_l = Layout::contiguous((1, 1, 3, 3));
        let kernel_l = Layout::contiguous((1, 1, 2, 2));
        let params = crate::conv::ParamsConv2D {
            b_size: 1,
            i_h: 3,
            i_w: 3,
            k_h: 2,
            k_w: 2,
            c_out: 1,
            c_in: 1,
            padding: 0,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let out = src.run_conv2d_f32(&src_l, &kernel, &kernel_l, &params)?;
        let out_cpu = out.to_cpu_storage()?;
        let got = match out_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv2d out stage: {other:?}"),
        };
        assert_eq!(got, vec![6.0f32, 8.0, 12.0, 14.0]);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv2d_im2col_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let src_vals = vec![
            1.0f32, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 9.0,
        ];
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals))?;
        let src_l = Layout::contiguous((1, 1, 3, 3));
        let params = crate::conv::ParamsConv2D {
            b_size: 1,
            i_h: 3,
            i_w: 3,
            k_h: 2,
            k_w: 2,
            c_out: 1,
            c_in: 1,
            padding: 0,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let col = src.run_im2col_f32(&src_l, &params)?;
        let col_cpu = col.to_cpu_storage()?;
        let got = match col_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv2d im2col: {other:?}"),
        };
        let expected = vec![
            1.0f32, 2.0, 4.0, 5.0, //
            2.0, 3.0, 5.0, 6.0, //
            4.0, 5.0, 7.0, 8.0, //
            5.0, 6.0, 8.0, 9.0,
        ];
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv2d_matmul_stage_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let src_vals = vec![
            1.0f32, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 9.0,
        ];
        let kernel_vals = vec![
            1.0f32, 0.0, //
            0.0, 1.0,
        ];
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(src_vals))?;
        let kernel = device.storage_from_cpu_storage(&CpuStorage::F32(kernel_vals))?;
        let src_l = Layout::contiguous((1, 1, 3, 3));
        let _kernel_l = Layout::contiguous((1, 1, 2, 2));
        let params = crate::conv::ParamsConv2D {
            b_size: 1,
            i_h: 3,
            i_w: 3,
            k_h: 2,
            k_w: 2,
            c_out: 1,
            c_in: 1,
            padding: 0,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let col = src.run_im2col_f32(&src_l, &params)?;
        let h_out = params.out_h();
        let w_out = params.out_w();
        let b = params.b_size;
        let n = params.c_out;
        let k = params.k_h * params.k_w * params.c_in;
        let m = h_out * w_out;
        let col_l = Layout::contiguous((b * m, k));
        let kernel_l_mm = Layout::contiguous_with_offset((n, k), 0).transpose(0, 1)?;
        let res = col.matmul(&kernel, (1, b * m, n, k), &col_l, &kernel_l_mm)?;

        let res_cpu = res.to_cpu_storage()?;
        let got_res = match res_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv2d matmul stage: {other:?}"),
        };
        assert_eq!(got_res, vec![6.0f32, 8.0, 12.0, 14.0]);

        let res_l = Layout::contiguous((b, h_out, w_out, n))
            .transpose(1, 2)?
            .transpose(1, 3)?;
        let mut out = unsafe { device.alloc_uninit(res_l.shape(), DType::F32)? };
        res.copy_strided_src(&mut out, 0, &res_l)?;
        let out_cpu = out.to_cpu_storage()?;
        let got_out = match out_cpu {
            CpuStorage::F32(v) => v,
            other => crate::bail!("unexpected dtype from conv2d reordered out: {other:?}"),
        };
        assert_eq!(got_out, vec![6.0f32, 8.0, 12.0, 14.0]);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv1d_after_matmul_regression_probe() -> Result<()> {
        let device = crate::Device::Vulkan(VulkanDevice::new(0)?);

        let lhs = crate::Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), &device)?;
        let rhs =
            crate::Tensor::from_slice(&[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0], (3, 2), &device)?;
        let _ = lhs.matmul(&rhs)?.to_vec2::<f32>()?;

        let lhs_b = crate::Tensor::from_slice(
            &[
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, //
                2.0, 0.0, 1.0, 3.0, 4.0, 5.0,
            ],
            (2, 2, 3),
            &device,
        )?;
        let rhs_b = crate::Tensor::from_slice(
            &[
                7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0, //
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            ],
            (2, 3, 2),
            &device,
        )?;
        let _ = lhs_b.matmul(&rhs_b)?.to_vec3::<f32>()?;

        let input = crate::Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], (1, 1, 4), &device)?;
        let kernel = crate::Tensor::from_slice(&[1.0f32, 0.0, 1.0], (1, 1, 3), &device)?;
        let got = input.conv1d(&kernel, 0, 1, 1, 1)?.to_vec3::<f32>()?;
        assert_eq!(got, [[[4.0f32, 6.0]]]);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_conv1d_after_gather_scatter_probe() -> Result<()> {
        let device = crate::Device::Vulkan(VulkanDevice::new(0)?);

        let xs = crate::Tensor::from_slice(&[1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0], (3, 2), &device)?;
        let ids = crate::Tensor::from_slice(&[0u32, 1, 2, 0], (2, 2), &device)?;
        let _ = xs.gather(&ids, 0)?.to_vec2::<f32>()?;
        let base = crate::Tensor::zeros((3, 2), DType::F32, &device)?;
        let src = crate::Tensor::from_slice(&[7.0f32, 70.0, 8.0, 80.0], (2, 2), &device)?;
        let _ = base.scatter(&ids, &src, 0)?.to_vec2::<f32>()?;

        let xs_f16 = crate::Tensor::from_slice(
            &[
                half::f16::from_f32(1.0),
                half::f16::from_f32(10.0),
                half::f16::from_f32(2.0),
                half::f16::from_f32(20.0),
                half::f16::from_f32(3.0),
                half::f16::from_f32(30.0),
            ],
            (3, 2),
            &device,
        )?;
        let src_f16 = crate::Tensor::from_slice(
            &[
                half::f16::from_f32(7.0),
                half::f16::from_f32(70.0),
                half::f16::from_f32(8.0),
                half::f16::from_f32(80.0),
            ],
            (2, 2),
            &device,
        )?;
        let _ = xs_f16.gather(&ids, 0)?.to_vec2::<half::f16>()?;
        let base_f16 = crate::Tensor::zeros((3, 2), DType::F16, &device)?;
        let _ = base_f16
            .scatter(&ids, &src_f16, 0)?
            .to_vec2::<half::f16>()?;

        let xs_t = xs.t()?;
        let _ = xs_t.contiguous()?.to_vec2::<f32>()?;
        let xs_u32 = crate::Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6], (3, 2), &device)?;
        let _ = xs_u32.t()?.contiguous()?.to_vec2::<u32>()?;
        let _ = xs_f16.t()?.contiguous()?.to_vec2::<half::f16>()?;
        device.synchronize()?;

        let input = crate::Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], (1, 1, 4), &device)?;
        let kernel = crate::Tensor::from_slice(&[1.0f32, 0.0, 1.0], (1, 1, 3), &device)?;
        let got0 = input.conv1d(&kernel, 0, 1, 1, 1)?.to_vec3::<f32>()?;
        let got1 = input.conv1d(&kernel, 1, 1, 1, 1)?.to_vec3::<f32>()?;
        assert_eq!(got0, [[[4.0f32, 6.0]]]);
        assert_eq!(got1, [[[2.0f32, 4.0, 6.0, 3.0]]]);
        Ok(())
    }

    fn quant_test_lcg(n: usize, seed: u64) -> Vec<f32> {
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

    #[test]
    #[ignore]
    fn vulkan_quantize_q8_0_matches_cpu_bytes() -> Result<()> {
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only
        let xs = quant_test_lcg(n, 0xfeed_beef);
        let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
        let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
        let q_vk = crate::quantized::QTensor::quantize(&t_vk, GgmlDType::Q8_0)?;
        let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, GgmlDType::Q8_0)?;
        // Documented: Q8_0 GPU quantize is byte-identical to the CPU path.
        assert_eq!(q_vk.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_vk = q_vk.dequantize(&vk)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_vk.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_q4_0_matches_cpu_bytes() -> Result<()> {
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 5 * 32; // non-power-of-2, whole blocks only
        let xs = quant_test_lcg(n, 0x0ddba11);
        let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
        let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
        let q_vk = crate::quantized::QTensor::quantize(&t_vk, GgmlDType::Q4_0)?;
        let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, GgmlDType::Q4_0)?;
        // Documented: Q4_0 GPU quantize is byte-identical to the CPU path.
        assert_eq!(q_vk.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_vk = q_vk.dequantize(&vk)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_vk.iter().zip(deq_cpu.iter()).enumerate() {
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

    #[test]
    #[ignore]
    fn vulkan_quantize_q4_1_matches_cpu_bytes() -> Result<()> {
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only
        let xs = quant_test_lcg(n, 0xfeed_4e11);
        let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
        let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
        let q_vk = crate::quantized::QTensor::quantize(&t_vk, GgmlDType::Q4_1)?;
        let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, GgmlDType::Q4_1)?;
        // Documented: Q4_1 GPU quantize is byte-identical to the CPU path.
        assert_eq!(q_vk.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_vk = q_vk.dequantize(&vk)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_vk.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_q5_0_matches_cpu_bytes() -> Result<()> {
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 5 * 32; // non-power-of-2, whole blocks only
        let xs = quant_test_lcg(n, 0xfeed_5e0d);
        let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
        let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
        let q_vk = crate::quantized::QTensor::quantize(&t_vk, GgmlDType::Q5_0)?;
        let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, GgmlDType::Q5_0)?;
        // Documented: Q5_0 GPU quantize is byte-identical to the CPU path.
        assert_eq!(q_vk.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_vk = q_vk.dequantize(&vk)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_vk.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_q5_1_matches_cpu_bytes() -> Result<()> {
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 3 * 32; // non-power-of-2, whole blocks only
        let xs = quant_test_lcg(n, 0xfeed_5e11);
        let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
        let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
        let q_vk = crate::quantized::QTensor::quantize(&t_vk, GgmlDType::Q5_1)?;
        let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, GgmlDType::Q5_1)?;
        // Documented: Q5_1 GPU quantize is byte-identical to the CPU path.
        assert_eq!(q_vk.data()?.as_ref(), q_cpu.data()?.as_ref());
        let deq_vk = q_vk.dequantize(&vk)?.to_vec1::<f32>()?;
        let deq_cpu = q_cpu.dequantize(&cpu)?.to_vec1::<f32>()?;
        for (i, (a, b)) in deq_vk.iter().zip(deq_cpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-2,
                "dequant mismatch at {i}: gpu {a} vs cpu {b}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_dm_large_multi_workgroup_matches_cpu() -> Result<()> {
        // 4608 = 144 blocks -> 36 workgroups of 4 blocks, each striding over
        // the workgroup loop several times. Single-workgroup fixtures hide
        // block-indexing bugs (see the c91c7daf wgpu fix) so this stays.
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        for (dtype, seed) in [
            (GgmlDType::Q4_1, 0x0de0_4111),
            (GgmlDType::Q5_0, 0x0de0_5000),
            (GgmlDType::Q5_1, 0x0de0_5111),
        ] {
            let n = 4608;
            let xs = quant_test_lcg(n, seed);
            let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
            let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
            let q_vk = crate::quantized::QTensor::quantize(&t_vk, dtype)?;
            let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, dtype)?;
            assert_eq!(
                q_vk.data()?.as_ref(),
                q_cpu.data()?.as_ref(),
                "{dtype:?} GPU quantize bytes differ from CPU at n={n}",
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_ties_and_zero_bytes_match_cpu() -> Result<()> {
        // Byte-level min/max and absmax tie semantics (incl. +-0.0) must be
        // identical on device for Q4_1/Q5_0/Q5_1.
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        for dtype in [GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1] {
            let xs = quant_tie_fixture(dtype);
            let n = xs.len();
            let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
            let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
            let q_vk = crate::quantized::QTensor::quantize(&t_vk, dtype)?;
            let q_cpu = crate::quantized::QTensor::quantize(&t_cpu, dtype)?;
            assert_eq!(
                q_vk.data()?.as_ref(),
                q_cpu.data()?.as_ref(),
                "{dtype:?} GPU quantize bytes differ from CPU for tie/zero fixture",
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_non_multiple_takes_cpu_behavior() -> Result<()> {
        // Not a whole number of blocks: the GPU fast-path guard does not apply
        // and the documented CPU path governs, so both devices must surface
        // identical behavior (same error via QTensor::quantize).
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let cpu = crate::Device::Cpu;
        let n = 3 * 32 + 4; // not a multiple of any quantized block size
        for dtype in [GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1] {
            let xs = quant_test_lcg(n, 0xcafe_70dd);
            let t_vk = crate::Tensor::from_vec(xs.clone(), n, &vk)?;
            let t_cpu = crate::Tensor::from_vec(xs, n, &cpu)?;
            let err_vk = crate::quantized::QTensor::quantize(&t_vk, dtype).unwrap_err();
            let err_cpu = crate::quantized::QTensor::quantize(&t_cpu, dtype).unwrap_err();
            assert_eq!(
                err_vk.to_string(),
                err_cpu.to_string(),
                "{dtype:?} non-multiple input diverged from the documented CPU path",
            );
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_q8_1_x4_matches_cpu_pack() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let xs = (0..128)
            .map(|i| (i as f32 - 64.0) / 7.0)
            .collect::<Vec<_>>();
        let src = device.storage_from_cpu_storage(&CpuStorage::F32(xs.clone()))?;
        let packed = quantize_f32_storage_to_q8_1_x4(&device, &src, xs.len())?;
        let gpu = device.read_buffer(&packed, vulkan_q8_1_x4_bytes(xs.len())?)?;
        let cpu = exact_q8_1_x4_bytes(&xs);
        assert_eq!(gpu, cpu);
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_quantize_q8_k_f32_matches_cpu_grid() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        for scale in [0.0f32, 1.0, 1000.0] {
            let xs = (0..256)
                .map(|i| scale + (i as f32 - 128.0) / 100.0)
                .collect::<Vec<_>>();
            let src = device.storage_from_cpu_storage(&CpuStorage::F32(xs.clone()))?;
            let out = quantize_f32_storage_to_q8_k(&device, &src, xs.len())?;
            let bytes = device.read_buffer(&out, xs.len() * 4)?;
            let gpu = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>();
            let mut quant = vec![BlockQ8K::zeros(); xs.len() / 256];
            BlockQ8K::from_float(&xs, &mut quant);
            let mut expect = vec![0f32; xs.len()];
            BlockQ8K::to_float(&quant, &mut expect);
            for (i, (g, e)) in gpu.iter().zip(expect.iter()).enumerate() {
                assert_eq!(g, e, "scale {scale} index {i}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_q8_1_qmatmul_matches_cpu_reference() -> Result<()> {
        let cpu = crate::Device::Cpu;
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let k = 256;
        let lhs_vals = (0..k).map(|v| v as f32 / 32.0).collect::<Vec<_>>();
        let rhs_vals = (0..(k * 4))
            .map(|v| (v as f32 - 384.0) / 64.0)
            .collect::<Vec<_>>();

        let lhs_cpu = crate::Tensor::from_slice(&lhs_vals, (1, k), &cpu)?;
        let rhs_cpu = crate::Tensor::from_slice(&rhs_vals, (k, 4), &cpu)?;
        let lhs_vk = crate::Tensor::from_slice(&lhs_vals, (1, k), &vk)?;
        let rhs_vk = crate::Tensor::from_slice(&rhs_vals, (k, 4), &vk)?;

        let q_cpu = crate::quantized::QTensor::quantize(&rhs_cpu.t()?, GgmlDType::Q8_1)?;
        let q_vk = crate::quantized::QTensor::quantize(&rhs_vk.t()?, GgmlDType::Q8_1)?;
        let q_vk_direct = crate::quantized::QTensor::quantize(&rhs_vk.t()?, GgmlDType::Q8_1)?;

        assert_eq!(q_cpu.data()?.as_ref(), q_vk.data()?.as_ref());
        assert_eq!(q_vk.dequantize(&vk)?.shape().dims(), &[4, k]);

        let expected_qmm = crate::quantized::QMatMul::from_qtensor(q_cpu)?;
        let actual_qmm = crate::quantized::QMatMul::from_qtensor(q_vk)?;
        assert!(matches!(
            expected_qmm,
            crate::quantized::QMatMul::QTensor(_)
        ));
        assert!(matches!(actual_qmm, crate::quantized::QMatMul::QTensor(_)));

        let expected = expected_qmm.forward(&lhs_cpu)?.to_vec2::<f32>()?;
        let lhs_vk_storage = lhs_vk.storage();
        let direct = match &*lhs_vk_storage {
            crate::Storage::Vulkan(storage) => {
                let (out, shape) = <crate::quantized::QTensor as crate::CustomOp1>::vulkan_fwd(
                    &q_vk_direct,
                    storage,
                    lhs_vk.layout(),
                )?;
                crate::tensor::from_storage(
                    crate::Storage::Vulkan(out),
                    shape,
                    crate::op::BackpropOp::none(),
                    false,
                )
            }
            other => panic!("expected Vulkan storage, got {other:?}"),
        };
        drop(lhs_vk_storage);
        let direct = direct.to_vec2::<f32>()?;
        assert_eq!(direct.len(), expected.len());
        for (row_idx, (direct_row, expected_row)) in direct.iter().zip(expected.iter()).enumerate()
        {
            for (col_idx, (actual, expected)) in
                direct_row.iter().zip(expected_row.iter()).enumerate()
            {
                // The fused q8_1 matvec computes the per-32-block i32 dot then
                // applies the f16 scales in a single f32 multiply, while the CPU
                // reference accumulates 32 f32 products sequentially. At magnitude
                // ~4742 these differ by exactly one f32 ulp (2^-11), which is the
                // physical f32 floor; use a relative tolerance with an absolute
                // floor instead of demanding bit-identical f32.
                let rel_err = (actual - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-5 + 1e-6,
                    "direct q8_1 vulkan_fwd mismatch at ({row_idx}, {col_idx}): got {actual}, expected {expected}, rel_err {rel_err:.2e}"
                );
            }
        }
        let actual = actual_qmm.forward(&lhs_vk)?.to_vec2::<f32>()?;

        assert_eq!(actual.len(), expected.len());
        for (row_idx, (actual_row, expected_row)) in actual.iter().zip(expected.iter()).enumerate()
        {
            for (col_idx, (actual, expected)) in
                actual_row.iter().zip(expected_row.iter()).enumerate()
            {
                // See the direct-path comment above: 1e-6 absolute at ~4742 is
                // below one f32 ulp; compare relative with an absolute floor.
                let rel_err = (actual - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-5 + 1e-6,
                    "q8_1 qmatmul mismatch at ({row_idx}, {col_idx}): got {actual}, expected {expected}, rel_err {rel_err:.2e}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_q8_1_qmatmul_matches_cpu_reference_no_warmup() -> Result<()> {
        let cpu = crate::Device::Cpu;
        let vk = crate::Device::Vulkan(VulkanDevice::new(0)?);
        let k = 256;
        let lhs_vals = (0..k).map(|v| v as f32 / 32.0).collect::<Vec<_>>();
        let rhs_vals = (0..(k * 4))
            .map(|v| (v as f32 - 384.0) / 64.0)
            .collect::<Vec<_>>();

        let lhs_cpu = crate::Tensor::from_slice(&lhs_vals, (1, k), &cpu)?;
        let rhs_cpu = crate::Tensor::from_slice(&rhs_vals, (k, 4), &cpu)?;
        let lhs_vk = crate::Tensor::from_slice(&lhs_vals, (1, k), &vk)?;
        let rhs_vk = crate::Tensor::from_slice(&rhs_vals, (k, 4), &vk)?;

        let q_cpu = crate::quantized::QTensor::quantize(&rhs_cpu.t()?, GgmlDType::Q8_1)?;
        let q_vk = crate::quantized::QTensor::quantize(&rhs_vk.t()?, GgmlDType::Q8_1)?;

        let expected_qmm = crate::quantized::QMatMul::from_qtensor(q_cpu)?;
        let actual_qmm = crate::quantized::QMatMul::from_qtensor(q_vk)?;
        assert!(matches!(
            expected_qmm,
            crate::quantized::QMatMul::QTensor(_)
        ));
        assert!(matches!(actual_qmm, crate::quantized::QMatMul::QTensor(_)));

        let expected = expected_qmm.forward(&lhs_cpu)?.to_vec2::<f32>()?;
        let actual = actual_qmm.forward(&lhs_vk)?.to_vec2::<f32>()?;

        assert_eq!(actual.len(), expected.len());
        for (row_idx, (actual_row, expected_row)) in actual.iter().zip(expected.iter()).enumerate()
        {
            for (col_idx, (actual, expected)) in
                actual_row.iter().zip(expected_row.iter()).enumerate()
            {
                // 1e-6 absolute at ~4742 is below one f32 ulp; compare relative.
                let rel_err = (actual - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-5 + 1e-6,
                    "q8_1 qmatmul no-warmup mismatch at ({row_idx}, {col_idx}): got {actual}, expected {expected}, rel_err {rel_err:.2e}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_q8_0_indexed_moe_runtime_profile() -> Result<()> {
        let cpu = crate::Device::Cpu;
        let vk_dev = VulkanDevice::new(0)?;
        let vk = crate::Device::Vulkan(vk_dev.clone());
        let k = 256;
        let batch = 2;
        let topk = 2;

        let moe_w_vals = (0..(2 * 3 * k))
            .map(|v| (v as f32 - 3.0 * k as f32) / 128.0)
            .collect::<Vec<_>>();
        let moe_x_vals = (0..(batch * k))
            .map(|v| (v as f32 - k as f32 / 2.0) / 16.0)
            .collect::<Vec<_>>();

        let moe_w_cpu = crate::Tensor::from_slice(&moe_w_vals, (2, 3, k), &cpu)?;
        let moe_x_cpu = crate::Tensor::from_slice(&moe_x_vals, (batch, k), &cpu)?;
        let moe_ids_cpu = crate::Tensor::from_slice(&[0u32, 1, 1, 0], (batch, topk), &cpu)?;
        let q_moe_cpu = crate::quantized::QTensor::quantize(&moe_w_cpu, GgmlDType::Q8_0)?;

        let plain_expected = q_moe_cpu.indexed_moe_forward(&moe_x_cpu, &moe_ids_cpu)?;
        let x_q8_1 =
            crate::quantized::QTensor::quantize(&moe_x_cpu, GgmlDType::Q8_1)?.dequantize(&cpu)?;
        let q8_1_expected = {
            let weights = q_moe_cpu.dequantize(&cpu)?;
            let weight_vals = weights.to_vec3::<f32>()?;
            let x_vals = x_q8_1.to_vec2::<f32>()?;
            let id_vals = moe_ids_cpu.to_vec2::<u32>()?;
            let mut out = vec![0f32; batch * topk * 3];
            for batch_idx in 0..batch {
                for (topk_idx, expert_id) in id_vals[batch_idx].iter().take(topk).enumerate() {
                    let expert = *expert_id as usize;
                    let out_base = (batch_idx * topk + topk_idx) * 3;
                    for row in 0..3 {
                        let mut acc = 0f32;
                        for col in 0..k {
                            acc += x_vals[batch_idx][col] * weight_vals[expert][row][col];
                        }
                        out[out_base + row] = acc;
                    }
                }
            }
            crate::Tensor::from_vec(out, (batch, topk, 3), &cpu)?
        };

        let moe_w_vk = crate::Tensor::from_slice(&moe_w_vals, (2, 3, k), &vk)?;
        let moe_x_vk = crate::Tensor::from_slice(&moe_x_vals, (batch, k), &vk)?;
        let moe_ids_vk = crate::Tensor::from_slice(&[0u32, 1, 1, 0], (batch, topk), &vk)?;
        let q_moe_vk = crate::quantized::QTensor::quantize(&moe_w_vk, GgmlDType::Q8_0)?;
        let actual = q_moe_vk.indexed_moe_forward(&moe_x_vk, &moe_ids_vk)?;

        let use_q8_1_rhs = false;

        eprintln!(
            "vendor_id={:#x} integer_dot={} use_q8_1_rhs={}",
            vk_dev.inner.vendor_id, vk_dev.inner.integer_dot_product, use_q8_1_rhs
        );

        let actual = actual.to_vec3::<f32>()?;
        let plain_expected = plain_expected.to_vec3::<f32>()?;
        let q8_1_expected = q8_1_expected.to_vec3::<f32>()?;
        eprintln!(
            "actual[0][0][0]={:.6} plain[0][0][0]={:.6} q8_1[0][0][0]={:.6}",
            actual[0][0][0], plain_expected[0][0][0], q8_1_expected[0][0][0]
        );
        Ok(())
    }

    #[test]
    #[ignore]
    fn q8_1_from_data_roundtrip_matches_cpu_quantized() -> Result<()> {
        let cpu = crate::Device::Cpu;
        let k = 256;
        let lhs_vals = (0..k).map(|v| v as f32 / 32.0).collect::<Vec<_>>();
        let rhs_vals = (0..(k * 4))
            .map(|v| (v as f32 - 384.0) / 64.0)
            .collect::<Vec<_>>();

        let lhs = crate::Tensor::from_slice(&lhs_vals, (1, k), &cpu)?;
        let rhs = crate::Tensor::from_slice(&rhs_vals, (k, 4), &cpu)?;
        let q = crate::quantized::QTensor::quantize(&rhs.t()?, GgmlDType::Q8_1)?;
        let bytes = q.data()?.into_owned();
        let reparsed = GgmlDType::Q8_1.from_data(std::borrow::Cow::Owned(bytes));

        let expected = crate::quantized::QMatMul::from_qtensor(q)?.forward(&lhs)?;
        let lhs = lhs.to_vec2::<f32>()?;
        let lhs_row = &lhs[0];
        let mut dst = vec![0f32; 4];
        reparsed.matmul_t((1, k, 4), lhs_row, &mut dst)?;
        let actual = crate::Tensor::from_vec(dst, (1, 4), &cpu)?;

        for (row_idx, (actual_row, expected_row)) in actual
            .to_vec2::<f32>()?
            .iter()
            .zip(expected.to_vec2::<f32>()?.iter())
            .enumerate()
        {
            for (col_idx, (actual, expected)) in
                actual_row.iter().zip(expected_row.iter()).enumerate()
            {
                assert!(
                    (actual - expected).abs() <= 1e-6,
                    "q8_1 from_data mismatch at ({row_idx}, {col_idx}): got {actual}, expected {expected}"
                );
            }
        }
        Ok(())
    }

    // ---- F64 native dispatch tests (requires shaderFloat64) ----

    /// Helper: compare two f64 slices with relative tolerance 1e-12.
    fn assert_f64_close(got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(
            got.len(),
            expected.len(),
            "length mismatch: got {}, expected {}",
            got.len(),
            expected.len()
        );
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            let abs_diff = (g - e).abs();
            let rel = if e.abs() > 1e-300 {
                abs_diff / e.abs().max(1e-300)
            } else {
                abs_diff
            };
            assert!(
                rel <= tol,
                "f64 mismatch at [{i}]: got {g:e}, expected {e:e}, rel_err {rel:e}"
            );
        }
    }

    fn scatter_test_cpu_tensor(
        vals: &[f32],
        dims: &[usize],
        dtype: DType,
    ) -> Result<crate::Tensor> {
        let t =
            crate::Tensor::from_vec(vals.to_vec(), Shape::from_dims(dims), &crate::Device::Cpu)?;
        if dtype == DType::F32 {
            Ok(t)
        } else {
            t.to_dtype(dtype)
        }
    }

    fn scatter_test_storage(
        device: &VulkanDevice,
        vals: &[f32],
        dtype: DType,
    ) -> Result<VulkanStorage> {
        let cpu = match dtype {
            DType::F32 => CpuStorage::F32(vals.to_vec()),
            DType::F16 => CpuStorage::F16(vals.iter().map(|&v| half::f16::from_f32(v)).collect()),
            DType::BF16 => {
                CpuStorage::BF16(vals.iter().map(|&v| half::bf16::from_f32(v)).collect())
            }
            _ => crate::bail!("unsupported test dtype {dtype:?}"),
        };
        device.storage_from_cpu_storage(&cpu)
    }

    fn scatter_test_to_f32(storage: &VulkanStorage) -> Result<Vec<f32>> {
        match storage.to_cpu_storage()? {
            CpuStorage::F32(v) => Ok(v),
            CpuStorage::F16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            CpuStorage::BF16(v) => Ok(v.iter().map(|x| x.to_f32()).collect()),
            other => crate::bail!("unexpected test dtype {other:?}"),
        }
    }

    fn scatter_test_ids(device: &VulkanDevice, vals: &[u32]) -> Result<VulkanStorage> {
        device.storage_from_cpu_storage(&CpuStorage::U32(vals.to_vec()))
    }

    fn scatter_test_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{ctx}: mismatch at {i}: got {g}, want {w}"
            );
        }
    }

    fn scatter_test_view_flat_indices(view_l: &Layout) -> Vec<bool> {
        let dims = view_l.dims();
        let strides = view_l.stride();
        let count = view_l.shape().elem_count();
        let mut inside = vec![false; view_l.start_offset() + count.max(1)];
        let mut coords = vec![0usize; dims.len()];
        for _ in 0..count {
            let off = view_l.start_offset()
                + coords
                    .iter()
                    .zip(strides.iter())
                    .map(|(c, s)| c * s)
                    .sum::<usize>();
            if off < inside.len() {
                inside[off] = true;
            }
            for d in (0..coords.len()).rev() {
                coords[d] += 1;
                if coords[d] < dims[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        inside
    }

    fn scatter_test_index_add_view(
        device: &VulkanDevice,
        dtype: DType,
        base_vals: &[f32],
        cpu_view: &crate::Tensor,
        ids_vals: &[u32],
        src_vals: &[f32],
        src_dims: &[usize],
        dim: usize,
    ) -> Result<()> {
        let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
        let base = scatter_test_storage(device, base_vals, dtype)?;
        let base_before = scatter_test_to_f32(&base)?;
        let view_l = cpu_view.layout().clone();
        let ids_l = Layout::contiguous((ids_vals.len(),));
        let src_l = Layout::contiguous(Shape::from_dims(src_dims));
        let ids = scatter_test_ids(device, ids_vals)?;
        let src = scatter_test_storage(device, src_vals, dtype)?;
        let out = base.index_add(&view_l, &ids, &ids_l, &src, &src_l, dim)?;
        let got = scatter_test_to_f32(&out)?;
        let cpu_ids = crate::Tensor::from_vec(
            ids_vals.to_vec(),
            Shape::from_dims(&[ids_vals.len()]),
            &crate::Device::Cpu,
        )?;
        let cpu_src = scatter_test_cpu_tensor(src_vals, src_dims, dtype)?;
        let want = cpu_view
            .index_add(&cpu_ids, &cpu_src, dim)?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        scatter_test_close(
            &got,
            &want,
            tol,
            &format!("index_add view {dtype:?} dim={dim}"),
        );
        let base_after = scatter_test_to_f32(&base)?;
        assert_eq!(base_after, base_before, "index_add mutated base storage");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_test_inplace_view(
        device: &VulkanDevice,
        dtype: DType,
        base_vals: &[f32],
        cpu_base: &crate::Tensor,
        cpu_view: &crate::Tensor,
        ids_vals: &[u32],
        ids_dims: &[usize],
        src_vals: &[f32],
        src_dims: &[usize],
        dim: usize,
        add: bool,
    ) -> Result<()> {
        let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
        let mut base = scatter_test_storage(device, base_vals, dtype)?;
        let base_before = scatter_test_to_f32(&base)?;
        let view_l = cpu_view.layout().clone();
        let ids_l = Layout::contiguous(Shape::from_dims(ids_dims));
        let src_l = Layout::contiguous(Shape::from_dims(src_dims));
        let ids = scatter_test_ids(device, ids_vals)?;
        let src = scatter_test_storage(device, src_vals, dtype)?;
        if add {
            base.scatter_add_set(&view_l, &ids, &ids_l, &src, &src_l, dim)?;
        } else {
            base.scatter_set(&view_l, &ids, &ids_l, &src, &src_l, dim)?;
        }
        let got = scatter_test_to_f32(&base)?;
        let cpu_ids = crate::Tensor::from_vec(
            ids_vals.to_vec(),
            Shape::from_dims(ids_dims),
            &crate::Device::Cpu,
        )?;
        let cpu_src = scatter_test_cpu_tensor(src_vals, src_dims, dtype)?;
        if add {
            cpu_view.scatter_add_set(&cpu_ids, &cpu_src, dim)?;
        } else {
            cpu_view.scatter_set(&cpu_ids, &cpu_src, dim)?;
        }
        let want = cpu_base
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        scatter_test_close(
            &got,
            &want,
            tol,
            &format!(
                "{} view {dtype:?} dim={dim}",
                if add {
                    "scatter_add_set"
                } else {
                    "scatter_set"
                }
            ),
        );
        let inside = scatter_test_view_flat_indices(&view_l);
        for (i, &g) in got.iter().enumerate() {
            if i >= inside.len() || !inside[i] {
                assert_eq!(
                    g,
                    base_before[i],
                    "{} view {dtype:?} dim={dim}: outside-view base element {i} changed",
                    if add {
                        "scatter_add_set"
                    } else {
                        "scatter_set"
                    }
                );
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_index_add_offset_views_match_cpu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let dtypes = [DType::F32, DType::F16, DType::BF16];
        // Regression: index_add_offset on an offset view.
        // t.reshape(20).narrow(0,3,6).reshape(2,3).index_add(ids, src, 1)
        for dtype in dtypes {
            let base_vals: Vec<f32> = (0..20).map(|i| i as f32).collect();
            let cpu_base = scatter_test_cpu_tensor(&base_vals, &[20], dtype)?;
            let cpu_view = cpu_base
                .reshape(20)?
                .narrow(0, 3, 6)?
                .reshape((2usize, 3usize))?;
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals,
                &cpu_view,
                &[0, 1, 2],
                &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                &[2, 3],
                1,
            )?;
        }
        // Rank-3 offset view: last-dim and non-last-dim paths, duplicate ids.
        let base_vals: Vec<f32> = (0..36).map(|i| (i % 13) as f32 * 0.5 - 3.0).collect();
        for dtype in dtypes {
            let cpu_base = scatter_test_cpu_tensor(&base_vals, &[3, 4, 3], dtype)?;
            let cpu_view = cpu_base.narrow(0, 1, 2)?; // shape (2,4,3), offset 12
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals,
                &cpu_view,
                &[0, 1],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0,
                    -1.0,
                ],
                &[2, 4, 2],
                2,
            )?;
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals,
                &cpu_view,
                &[1, 0],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5,
                ],
                &[2, 2, 3],
                1,
            )?;
        }
        // Rank-4 offset view, non-last dim.
        let base_vals4: Vec<f32> = (0..48).map(|i| (i % 11) as f32 * 0.5 - 2.5).collect();
        for dtype in dtypes {
            let cpu_base = scatter_test_cpu_tensor(&base_vals4, &[2, 2, 3, 4], dtype)?;
            let cpu_view = cpu_base.narrow(1, 1, 1)?; // shape (2,1,3,4), offset 12
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals4,
                &cpu_view,
                &[1, 0],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0,
                    -1.0,
                ],
                &[2, 1, 2, 4],
                2,
            )?;
        }
        Ok(())
    }

    #[test]
    fn vulkan_index_add_noncontiguous_views_match_cpu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let dtypes = [DType::F32, DType::F16, DType::BF16];
        let base_vals: Vec<f32> = (0..12).map(|i| (i % 7) as f32 * 0.5 - 1.5).collect();
        for dtype in dtypes {
            let cpu_base = scatter_test_cpu_tensor(&base_vals, &[4, 3], dtype)?;
            let cpu_view = cpu_base.narrow(0, 1, 2)?.transpose(0, 1)?; // (3,2)
            assert!(!cpu_view.is_contiguous());
            // last dim
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals,
                &cpu_view,
                &[1, 0],
                &[1.0, 0.5, 2.0, -1.0, 0.25, 1.5],
                &[3, 2],
                1,
            )?;
            // non-last dim
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals,
                &cpu_view,
                &[2, 0],
                &[1.0, 0.5, 2.0, -1.0],
                &[2, 2],
                0,
            )?;
        }
        // Rank-3 transposed view (non-contiguous), last and non-last dim.
        let base_vals3: Vec<f32> = (0..24).map(|i| (i % 9) as f32 * 0.5 - 2.0).collect();
        for dtype in dtypes {
            let cpu_base = scatter_test_cpu_tensor(&base_vals3, &[2, 3, 4], dtype)?;
            let cpu_view = cpu_base.transpose(1, 2)?; // (2,4,3), strides (12,1,4)
            assert!(!cpu_view.is_contiguous());
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals3,
                &cpu_view,
                &[2, 0, 1],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0,
                    -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5,
                ],
                &[2, 4, 3],
                2,
            )?;
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals3,
                &cpu_view,
                &[3, 1, 0, 2],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0,
                    -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5,
                ],
                &[2, 4, 3],
                1,
            )?;
        }
        // Rank-4 transposed view (non-contiguous), last dim.
        let base_vals4: Vec<f32> = (0..48).map(|i| (i % 11) as f32 * 0.5 - 2.5).collect();
        for dtype in dtypes {
            let cpu_base = scatter_test_cpu_tensor(&base_vals4, &[2, 2, 3, 4], dtype)?;
            let cpu_view = cpu_base.transpose(1, 2)?; // (2,3,2,4)
            assert!(!cpu_view.is_contiguous());
            scatter_test_index_add_view(
                &device,
                dtype,
                &base_vals4,
                &cpu_view,
                &[3, 1, 0, 2],
                &[
                    1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0,
                    -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25,
                    1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5,
                    2.0, -1.0, 0.25, 1.5,
                ],
                &[2, 3, 2, 4],
                3,
            )?;
        }
        Ok(())
    }

    #[test]
    fn vulkan_scatter_set_offset_views_match_cpu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let dtypes = [DType::F32, DType::F16, DType::BF16];
        // Rank-2 offset view, last dim.
        let base_vals: Vec<f32> = (0..20).map(|i| (i % 13) as f32 * 0.5 - 3.0).collect();
        for dtype in dtypes {
            for add in [false, true] {
                let cpu_base = scatter_test_cpu_tensor(&base_vals, &[4, 5], dtype)?;
                let cpu_view = cpu_base.narrow(0, 1, 2)?; // (2,5), offset 5
                scatter_test_inplace_view(
                    &device,
                    dtype,
                    &base_vals,
                    &cpu_base,
                    &cpu_view,
                    &[4, 1, 2, 0],
                    &[2, 2],
                    &[1.0, 0.5, 2.0, -1.0],
                    &[2, 2],
                    1,
                    add,
                )?;
            }
        }
        // Rank-3 offset view, non-last dim (permute branch).
        let base_vals3: Vec<f32> = (0..36).map(|i| (i % 17) as f32 * 0.5 - 4.0).collect();
        for dtype in dtypes {
            for add in [false, true] {
                let cpu_base = scatter_test_cpu_tensor(&base_vals3, &[3, 4, 3], dtype)?;
                let cpu_view = cpu_base.narrow(0, 1, 2)?; // (2,4,3), offset 12
                scatter_test_inplace_view(
                    &device,
                    dtype,
                    &base_vals3,
                    &cpu_base,
                    &cpu_view,
                    &[0, 1, 2, 1, 2, 3, 2, 3, 0, 3, 0, 1],
                    &[2, 2, 3],
                    &[
                        1.0, 0.5, 2.0, -1.0, 0.25, 1.5, 1.0, 0.5, 2.0, -1.0, 0.25, 1.5,
                    ],
                    &[2, 2, 3],
                    1,
                    add,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_scatter_set_rejects_noncontiguous_dst_like_cpu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let base_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let mut base = scatter_test_storage(&device, &base_vals, dtype)?;
            let base_before = scatter_test_to_f32(&base)?;
            let ids_vals = vec![0u32, 1, 1, 0, 1, 1];
            let ids_l = Layout::contiguous((3usize, 2usize));
            let ids = scatter_test_ids(&device, &ids_vals)?;
            let src_vals = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let src_l = Layout::contiguous((3usize, 2usize));
            let src = scatter_test_storage(&device, &src_vals, dtype)?;
            let cpu_base = scatter_test_cpu_tensor(&base_vals, &[4, 3], dtype)?;
            let cpu_view = cpu_base.narrow(0, 1, 2)?.transpose(0, 1)?; // (3,2), non-contig
            let view_l = cpu_view.layout().clone();
            assert!(!view_l.is_contiguous());
            let cpu_ids = crate::Tensor::from_vec(
                ids_vals.clone(),
                Shape::from_dims(&[3, 2]),
                &crate::Device::Cpu,
            )?;
            let cpu_src = scatter_test_cpu_tensor(&src_vals, &[3, 2], dtype)?;
            for add in [false, true] {
                let got_err = match if add {
                    base.scatter_add_set(&view_l, &ids, &ids_l, &src, &src_l, 1)
                } else {
                    base.scatter_set(&view_l, &ids, &ids_l, &src, &src_l, 1)
                } {
                    Ok(()) => crate::bail!(
                        "{} accepted non-contiguous dst ({dtype:?})",
                        if add {
                            "scatter_add_set"
                        } else {
                            "scatter_set"
                        }
                    ),
                    Err(e) => e,
                };
                let cpu_err = match if add {
                    cpu_view.scatter_add_set(&cpu_ids, &cpu_src, 1)
                } else {
                    cpu_view.scatter_set(&cpu_ids, &cpu_src, 1)
                } {
                    Ok(()) => crate::bail!(
                        "CPU {} accepted non-contiguous dst ({dtype:?})",
                        if add {
                            "scatter_add_set"
                        } else {
                            "scatter_set"
                        }
                    ),
                    Err(e) => e,
                };
                assert_eq!(format!("{got_err}"), format!("{cpu_err}"));
            }
            let base_after = scatter_test_to_f32(&base)?;
            assert_eq!(base_after, base_before, "rejected scatter mutated base");
        }
        Ok(())
    }

    #[test]
    fn vulkan_scatter_tensor_views_match_cpu() -> Result<()> {
        let device = crate::Device::new_vulkan(0)?;
        let cpu = crate::Device::Cpu;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            let dtn = format!("{dtype:?}");
            // Regression: scatter through the Tensor API.
            let base_vals: Vec<f32> = (0..20).map(|i| i as f32).collect();
            let base_cpu = crate::Tensor::from_vec(base_vals.clone(), 20, &cpu)?.to_dtype(dtype)?;
            let view_cpu = base_cpu
                .reshape(20)?
                .narrow(0, 3, 6)?
                .reshape((2usize, 3usize))?;
            let ids_cpu = crate::Tensor::new(vec![0u32, 1, 2], &cpu)?;
            let src_vals = vec![1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0];
            let src_cpu =
                crate::Tensor::from_vec(src_vals, (2usize, 3usize), &cpu)?.to_dtype(dtype)?;
            let want = view_cpu
                .index_add(&ids_cpu, &src_cpu, 1)?
                .to_dtype(DType::F32)?
                .to_device(&cpu)?;
            let base = base_cpu.to_device(&device)?;
            let view = base
                .reshape(20)?
                .narrow(0, 3, 6)?
                .reshape((2usize, 3usize))?;
            let ids = ids_cpu.to_device(&device)?;
            let src = src_cpu.to_device(&device)?;
            let got = view
                .index_add(&ids, &src, 1)?
                .to_device(&cpu)?
                .to_dtype(DType::F32)?;
            let got_v = got.flatten_all()?.to_vec1::<f32>()?;
            let want_v = want.flatten_all()?.to_vec1::<f32>()?;
            scatter_test_close(
                &got_v,
                &want_v,
                tol,
                &format!("tensor index_add repro {dtn}"),
            );
            // Transposed destination view: index_add must match CPU.
            let base2_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 1.5).collect();
            let base2_cpu =
                crate::Tensor::from_vec(base2_vals, (4usize, 3usize), &cpu)?.to_dtype(dtype)?;
            let view2_cpu = base2_cpu.narrow(0, 1, 2)?.transpose(0, 1)?;
            let ids2_cpu = crate::Tensor::new(vec![1u32, 0], &cpu)?;
            let src2_vals = vec![1.0f32, 0.5, 2.0, -1.0, 0.25, 1.5];
            let src2_cpu =
                crate::Tensor::from_vec(src2_vals, (3usize, 2usize), &cpu)?.to_dtype(dtype)?;
            let sids_vals = vec![0u32, 1, 1, 0, 1, 1];
            let sids_cpu = crate::Tensor::from_vec(sids_vals, (3usize, 2usize), &cpu)?;
            let want2 = view2_cpu
                .index_add(&ids2_cpu, &src2_cpu, 1)?
                .to_dtype(DType::F32)?
                .to_device(&cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let base2 = base2_cpu.to_device(&device)?;
            let view2 = base2.narrow(0, 1, 2)?.transpose(0, 1)?;
            let ids2 = ids2_cpu.to_device(&device)?;
            let src2 = src2_cpu.to_device(&device)?;
            let sids = sids_cpu.to_device(&device)?;
            let got2 = view2
                .index_add(&ids2, &src2, 1)?
                .to_device(&cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            scatter_test_close(
                &got2,
                &want2,
                tol,
                &format!("tensor index_add transposed dst {dtn}"),
            );
            // Out-of-place scatter_add on transposed dst view.
            let out_cpu = view2_cpu
                .scatter_add(&sids_cpu, &src2_cpu, 1)?
                .to_dtype(DType::F32)?
                .to_device(&cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let out_got = view2
                .scatter_add(&sids, &src2, 1)?
                .to_device(&cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            scatter_test_close(
                &out_got,
                &out_cpu,
                tol,
                &format!("tensor scatter_add transposed dst {dtn}"),
            );
            // In-place scatter_set on non-contiguous dst must error like CPU
            // (last-dim path so tensor-level use_gpu_comp is not taken).
            let base3 = base2_cpu.to_device(&device)?;
            let view3 = base3.narrow(0, 1, 2)?.transpose(0, 1)?;
            let err = match view3.scatter_set(&sids, &src2, 1) {
                Ok(()) => crate::bail!("vulkan scatter_set accepted non-contiguous dst {dtn}"),
                Err(e) => e,
            };
            let cpu_err = match view2_cpu.scatter_set(&sids_cpu, &src2_cpu, 1) {
                Ok(()) => crate::bail!("CPU scatter_set accepted non-contiguous dst {dtn}"),
                Err(e) => e,
            };
            assert_eq!(format!("{err}"), format!("{cpu_err}"));
        }
        Ok(())
    }

    #[test]
    fn vulkan_scatter_add_u32() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let dst: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
        let ids: Vec<u32> = vec![2, 2, 0];
        let src: Vec<u32> = vec![1, 7, 100];
        let d = device.storage_from_cpu_storage(&CpuStorage::U32(dst.clone()))?;
        let i = device.storage_from_cpu_storage(&CpuStorage::U32(ids.clone()))?;
        let sv = device.storage_from_cpu_storage(&CpuStorage::U32(src.clone()))?;
        let l = Layout::contiguous((6usize,));
        let il = Layout::contiguous((3usize,));
        let mut out = d.try_clone(&l)?;
        out.scatter_add_set(&l, &i, &il, &sv, &il, 0)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U32(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        // CPU reference with duplicate index 2.
        let mut want = dst.clone();
        want[2] += 1;
        want[2] += 7;
        want[0] += 100;
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn vulkan_scatter_add_f8e4m3() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // 3x8 dst / 3x4 ids & src with duplicate indices per row (accumulation)
        // and negative f8 values on both sides.
        let dst: Vec<f8e4m3> = (0..24u32)
            .map(|i| f8e4m3::from_f32(i as f32 * 0.5 - 3.0))
            .collect();
        let ids: Vec<u32> = vec![2, 2, 0, 7, 5, 5, 5, 1, 3, 3, 3, 3];
        let src: Vec<f8e4m3> = (0..12u32)
            .map(|i| f8e4m3::from_f32(i as f32 * 0.75 - 4.5))
            .collect();
        let d = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(dst.clone()))?;
        let i = device.storage_from_cpu_storage(&CpuStorage::U32(ids.clone()))?;
        let s = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(src.clone()))?;
        let dl = Layout::contiguous((3usize, 8));
        let sl = Layout::contiguous((3usize, 4));
        let mut out = d.try_clone(&dl)?;
        out.scatter_add_set(&dl, &i, &sl, &s, &sl, 1)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F8E4M3(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        // CPU reference in f32, single re-quantization (mirrors the f32-hub path).
        let dst_f32: Vec<f32> = dst.iter().map(|f| f.to_f32()).collect();
        let src_f32: Vec<f32> = src.iter().map(|f| f.to_f32()).collect();
        let mut want = dst_f32.clone();
        for (r, row_ids) in ids.chunks_exact(4).enumerate() {
            for (j, &idx) in row_ids.iter().enumerate() {
                want[r * 8 + idx as usize] += src_f32[r * 4 + j];
            }
        }
        // fp8 re-quantization tolerance, as in vulkan_f8e4m3_reduce_sum.
        for (idx, (g, e)) in got.iter().zip(want.iter()).enumerate() {
            let gv = g.to_f32();
            let eq = f8e4m3::from_f32(*e).to_f32();
            assert!(
                (gv - eq).abs() <= eq.abs() * 0.15 + 1e-3,
                "scatter_add f8e4m3 mismatch at {idx}: got {gv}, want {eq}"
            );
        }
        Ok(())
    }

    #[test]
    fn vulkan_argsort_f32_duplicates_stable() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // duplicates: 5 at 0/2, 3 at 1/4
        let vals: Vec<f32> = vec![5.0, 3.0, 5.0, 1.0, 3.0, 9.0];
        let s = device.storage_from_cpu_storage(&CpuStorage::F32(vals))?;
        let layout = Layout::contiguous((6usize,));
        let out = s.argsort_last_dim(&layout, true, 6)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U32(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        // CPU sort_by stability: equal keys keep ascending original index.
        let want: Vec<u32> = vec![3, 1, 4, 0, 2, 5];
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn vulkan_f8e4m3_convert_roundtrip() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x48, 0x00, 0x80, 0x7D, 0x01];
        let vals: Vec<f8e4m3> = bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(vals))?;
        let layout = Layout::contiguous((bits.len(),));
        let f32s = src.to_dtype(&layout, DType::F32)?;
        let back = f32s.to_dtype(&layout, DType::F8E4M3)?;
        let got = match back.to_cpu_storage()? {
            CpuStorage::F8E4M3(v) => v.into_iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_eq!(got, bits);
        Ok(())
    }

    #[test]
    fn vulkan_f8e4m3_unary_relu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let bits: Vec<u8> = vec![0x38, 0xC0, 0x00, 0x80, 0x7D, 0xB0];
        let vals: Vec<f8e4m3> = bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(vals))?;
        let layout = Layout::contiguous((bits.len(),));
        let out = src.unary_impl::<crate::op::Relu>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F8E4M3(v) => v.into_iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        // CPU reference: relu in f32 then re-quantize to e4m3.
        for (i, &b) in bits.iter().enumerate() {
            let v: f32 = f8e4m3::from_bits(b).to_f32();
            let r = if v > 0.0 { v } else { 0.0 };
            let expect = f8e4m3::from_f32(r).to_bits();
            assert_eq!(got[i], expect);
        }
        Ok(())
    }

    #[test]
    fn vulkan_f8e4m3_binary_add() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let a_bits: Vec<u8> = vec![0x38, 0x40, 0x30];
        let b_bits: Vec<u8> = vec![0x38, 0x38, 0x28];
        let a: Vec<f8e4m3> = a_bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let b: Vec<f8e4m3> = b_bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(b))?;
        let layout = Layout::contiguous((3usize,));
        let out = lhs.binary_impl::<crate::op::Add>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F8E4M3(v) => v.into_iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        for i in 0..3 {
            let av: f32 = f8e4m3::from_bits(a_bits[i]).to_f32();
            let bv: f32 = f8e4m3::from_bits(b_bits[i]).to_f32();
            let expect = f8e4m3::from_f32(av + bv).to_bits();
            assert_eq!(got[i], expect);
        }
        Ok(())
    }

    #[test]
    fn vulkan_f8e4m3_reduce_sum() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let bits: Vec<u8> = vec![0x38, 0x40, 0x30, 0x48];
        let vals: Vec<f8e4m3> = bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(vals))?;
        let layout = Layout::contiguous((4usize,));
        let out = src.reduce_op(ReduceOp::Sum, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F8E4M3(v) => v[0].to_f32(),
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        let expect: f32 = bits.iter().map(|&b| f8e4m3::from_bits(b).to_f32()).sum();
        // fp8 re-quantization tolerance
        let expect_q = f8e4m3::from_f32(expect).to_f32();
        assert!((got - expect_q).abs() <= expect_q.abs() * 0.15 + 1e-3);
        Ok(())
    }

    #[test]
    fn vulkan_f8e4m3_cmp_lt() -> Result<()> {
        use crate::op::CmpOp;
        let device = VulkanDevice::new(0)?;
        let a_bits: Vec<u8> = vec![0x30, 0x50, 0x10];
        let b_bits: Vec<u8> = vec![0x38, 0x48, 0x18];
        let a: Vec<f8e4m3> = a_bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let b: Vec<f8e4m3> = b_bits.iter().map(|&b| f8e4m3::from_bits(b)).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F8E4M3(b))?;
        let layout = Layout::contiguous((3usize,));
        let out = lhs.cmp(CmpOp::Lt, &rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U8(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        for i in 0..3 {
            let av: f32 = f8e4m3::from_bits(a_bits[i]).to_f32();
            let bv: f32 = f8e4m3::from_bits(b_bits[i]).to_f32();
            assert_eq!(got[i], u8::from(av < bv));
        }
        Ok(())
    }

    #[test]
    fn vulkan_bf16_cmp_native_matches_reference() -> Result<()> {
        use crate::op::CmpOp;
        let device = VulkanDevice::new(0)?;
        // Non-power-of-two length; covers negatives, +/- zero and NaNs.
        let a_f32 = [
            1.0f32,
            -1.0,
            0.0,
            3.5,
            -0.0,
            f32::NAN,
            100.0,
            -100.0,
            0.5,
            -2.25,
            1.0,
            4.0,
            8.0,
            2.0,
            6.0,
            7.0,
            0.125,
            -0.5,
            3.0,
            2.0,
            -7.0,
            5.0,
            11.0,
        ];
        let b_f32 = [
            1.0f32,
            -2.0,
            0.0,
            3.5,
            0.0,
            f32::NAN,
            -100.0,
            100.0,
            0.25,
            -2.0,
            1.5,
            4.0,
            2.0,
            8.0,
            6.0,
            7.0,
            -0.125,
            0.5,
            3.0,
            3.0,
            7.0,
            -5.0,
            11.0,
        ];
        assert_eq!(a_f32.len(), b_f32.len());
        let len = a_f32.len();
        let a: Vec<half::bf16> = a_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let b: Vec<half::bf16> = b_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::BF16(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::BF16(b))?;
        let layout = Layout::contiguous((len,));
        let ops = [
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::Lt,
            CmpOp::Le,
            CmpOp::Gt,
            CmpOp::Ge,
        ];
        for op in ops {
            let out = lhs.cmp(op, &rhs, &layout, &layout)?;
            let got = match out.to_cpu_storage()? {
                CpuStorage::U8(v) => v,
                other => crate::bail!("unexpected dtype: {other:?}"),
            };
            for i in 0..len {
                // bf16 -> f32 is exact, so decoded comparisons match candle's
                // CPU bf16 cmp (which compares through f32), incl. NaN != NaN.
                let x = half::bf16::from_f32(a_f32[i]).to_f32();
                let y = half::bf16::from_f32(b_f32[i]).to_f32();
                let expected = match op {
                    CmpOp::Eq => u8::from(x == y),
                    CmpOp::Ne => u8::from(x != y),
                    CmpOp::Lt => u8::from(x < y),
                    CmpOp::Le => u8::from(x <= y),
                    CmpOp::Gt => u8::from(x > y),
                    CmpOp::Ge => u8::from(x >= y),
                };
                let op_name = match op {
                    CmpOp::Eq => "Eq",
                    CmpOp::Ne => "Ne",
                    CmpOp::Lt => "Lt",
                    CmpOp::Le => "Le",
                    CmpOp::Gt => "Gt",
                    CmpOp::Ge => "Ge",
                };
                assert_eq!(got[i], expected, "op {op_name} idx {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_exp() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 10.0, -10.0];
        let expected: Vec<f64> = x.iter().map(|v| v.exp()).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((9,));
        let out = src.unary_impl::<crate::op::Exp>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_log() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.5, 1.0, 2.0, 10.0, 0.1, 3.0, 7.0];
        let expected: Vec<f64> = x.iter().map(|v| v.ln()).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((7,));
        let out = src.unary_impl::<crate::op::Log>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_sqrt() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.0, 1.0, 2.0, 4.0, 16.0, 0.25, 100.0];
        let expected: Vec<f64> = x.iter().map(|v| v.sqrt()).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((7,));
        let out = src.unary_impl::<crate::op::Sqrt>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_sqr() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.0, 1.0, -2.0, 3.0, -4.0, 0.5, 10.0];
        let expected: Vec<f64> = x.iter().map(|v| v * v).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((7,));
        let out = src.unary_impl::<crate::op::Sqr>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_neg() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.0, 1.0, -2.0, 3.5, -0.0_f64];
        let expected: Vec<f64> = x.iter().map(|v| -v).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((5,));
        let out = src.unary_impl::<crate::op::Neg>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_unary_abs() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![0.0, 1.0, -2.0, 3.5, -0.5, -100.0];
        let expected: Vec<f64> = x.iter().map(|v| v.abs()).collect();
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((6,));
        let out = src.unary_impl::<crate::op::Abs>(&layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_binary_add() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f64> = vec![5.0, 6.0, 7.0, 8.0];
        let expected: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.binary_impl::<crate::op::Add>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_binary_mul() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f64> = vec![5.0, 6.0, 7.0, 8.0];
        let expected: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.binary_impl::<crate::op::Mul>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_binary_div() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![10.0, 20.0, 30.0, 0.0];
        let b: Vec<f64> = vec![2.0, 4.0, 5.0, 1.0];
        let expected: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x / y).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.binary_impl::<crate::op::Div>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_binary_max() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 5.0, 3.0, 4.0];
        let b: Vec<f64> = vec![2.0, 3.0, 7.0, 1.0];
        let expected: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x.max(*y)).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.binary_impl::<crate::op::Maximum>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_binary_min() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 5.0, 3.0, 4.0];
        let b: Vec<f64> = vec![2.0, 3.0, 7.0, 1.0];
        let expected: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x.min(*y)).collect();
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.binary_impl::<crate::op::Minimum>(&rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_cmp_eq() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 3.0];
        let b: Vec<f64> = vec![1.0, 0.0, 3.0, 4.0];
        let expected: Vec<u8> = vec![1, 0, 1, 0];
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.cmp(CmpOp::Eq, &rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U8(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn vulkan_f64_cmp_lt() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 5.0];
        let b: Vec<f64> = vec![2.0, 2.0, 1.0, 10.0];
        let expected: Vec<u8> = vec![1, 0, 0, 1];
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.cmp(CmpOp::Lt, &rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U8(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn vulkan_f64_cmp_ge() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let a: Vec<f64> = vec![1.0, 2.0, 3.0, 5.0];
        let b: Vec<f64> = vec![2.0, 2.0, 1.0, 10.0];
        let expected: Vec<u8> = vec![0, 1, 1, 0];
        let lhs = device.storage_from_cpu_storage(&CpuStorage::F64(a))?;
        let rhs = device.storage_from_cpu_storage(&CpuStorage::F64(b))?;
        let layout = Layout::contiguous((4,));
        let out = lhs.cmp(CmpOp::Ge, &rhs, &layout, &layout)?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U8(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn vulkan_f64_reduce_sum() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let expected: Vec<f64> = vec![21.0];
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((6,));
        let out = src.reduce_op(ReduceOp::Sum, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_reduce_sum_2d() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let expected: Vec<f64> = vec![5.0, 7.0, 9.0]; // sum over rows: [1+4, 2+5, 3+6]
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((2, 3));
        let out = src.reduce_op(ReduceOp::Sum, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_reduce_max() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0];
        let expected: Vec<f64> = vec![6.0];
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((6,));
        let out = src.reduce_op(ReduceOp::Max, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_reduce_min() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![3.0, 1.0, 5.0, 2.0, 4.0, 0.5];
        let expected: Vec<f64> = vec![0.5];
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((6,));
        let out = src.reduce_op(ReduceOp::Min, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::F64(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_f64_close(&got, &expected, 1e-12);
        Ok(())
    }

    #[test]
    fn vulkan_f64_reduce_argmax() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        if !device.shader_float64_supported() {
            eprintln!("SKIP: shaderFloat64 not supported");
            return Ok(());
        }
        let x: Vec<f64> = vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0];
        let expected: Vec<u32> = vec![5];
        let src = device.storage_from_cpu_storage(&CpuStorage::F64(x))?;
        let layout = Layout::contiguous((6,));
        let out = src.reduce_op(ReduceOp::ArgMax, &layout, &[0])?;
        let got = match out.to_cpu_storage()? {
            CpuStorage::U32(v) => v,
            other => crate::bail!("unexpected dtype: {other:?}"),
        };
        assert_eq!(got, expected);
        Ok(())
    }

    /// Test that the deferred buffer cap prevents unbounded growth.
    /// Allocates many small tensors without synchronizing, then verifies
    /// the device is still healthy after the cleanup path drains.
    #[test]
    #[ignore]
    fn vulkan_perf_deferred_cap() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // Allocate and drop many small tensors without explicit synchronize.
        // This exercises the deferred buffer free path and the cap logic.
        let n = 1200usize;
        for i in 0..n {
            let vals = vec![i as f32; 64];
            let storage = device.storage_from_cpu_storage(&CpuStorage::F32(vals))?;
            // Drop storage immediately — buffer goes to deferred list
            drop(storage);
            // Periodically allow cleanup to drain some deferred buffers
            if i % 200 == 0 {
                device.synchronize_pending()?;
            }
        }
        // Final synchronize: all deferred buffers should be drained
        device.synchronize_pending()?;
        // Verify device is still healthy: allocate and read back
        let vals = vec![42.0f32; 64];
        let storage = device.storage_from_cpu_storage(&CpuStorage::F32(vals))?;
        let cpu = storage.to_cpu_storage()?;
        match cpu {
            CpuStorage::F32(v) => {
                assert_eq!(v.len(), 64);
                for &x in &v {
                    assert!((x - 42.0f32).abs() < 1e-6);
                }
            }
            other => crate::bail!("unexpected dtype: {other:?}"),
        }
        Ok(())
    }

    /// Test that the staging buffer pool correctly reuses buffers without
    /// data corruption across many write/read cycles.
    #[test]
    #[ignore]
    fn vulkan_perf_staging_pool() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // Perform many write_buffer/read_buffer cycles with the same buffer.
        let n_cycles = 200usize;
        let buf_size = 4096usize;
        let buffer = device.create_buffer(buf_size, "candle-vulkan-pool-test")?;
        for i in 0..n_cycles {
            let pattern = ((i as u8)..(i as u8).wrapping_add(buf_size as u8)).collect::<Vec<u8>>();
            device.write_buffer(&buffer, &pattern)?;
            let readback = device.read_buffer(&buffer, buf_size)?;
            assert_eq!(readback.len(), buf_size);
            for (j, &byte) in readback.iter().enumerate() {
                let expected = (i as u8).wrapping_add(j as u8);
                assert_eq!(
                    byte, expected,
                    "staging pool corruption at cycle {}, byte {}: got {}, expected {}",
                    i, j, byte, expected
                );
            }
        }
        Ok(())
    }

    // ---- flash_attn_varlen (non-paged dense K/V) tests ----

    /// CPU reference for variable-length attention, mirroring the CUDA
    /// semantics: for each (row, query head) compute
    /// `softmax(Q @ K^T * scale + causal_mask) @ V` over the owning
    /// sequence's KV range, with the causal mask applied using local indices
    /// and online softmax (computed in f64 for a high-precision baseline).
    #[allow(clippy::too_many_arguments)]
    fn varlen_attn_reference(
        q: &[f32],
        h_q: usize,
        d_qk: usize,
        d_v: usize,
        k: &[f32],
        h_kv: usize,
        v: &[f32],
        cu_q: &[i32],
        cu_k: &[i32],
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let batch = cu_q.len() - 1;
        let total_q = cu_q[batch] as usize;
        let mut out = vec![0f32; total_q * h_q * d_v];
        for i in 0..total_q {
            let b = (0..batch)
                .find(|&bb| {
                    let s = cu_q[bb] as usize;
                    let e = cu_q[bb + 1] as usize;
                    s <= i && i < e
                })
                .expect("row must belong to a sequence");
            let q_idx = i - cu_q[b] as usize;
            let kv_start = cu_k[b] as usize;
            let kv_end = cu_k[b + 1] as usize;
            for h in 0..h_q {
                let h_kv_use = h * h_kv / h_q;
                let mut m = f64::NEG_INFINITY;
                let mut l = 0f64;
                let mut acc = vec![0f64; d_v];
                for j in kv_start..kv_end {
                    let k_idx = j - kv_start;
                    if causal && k_idx > q_idx {
                        continue;
                    }
                    let mut score = 0f64;
                    for dd in 0..d_qk {
                        score += q[(i * h_q + h) * d_qk + dd] as f64
                            * k[(j * h_kv + h_kv_use) * d_qk + dd] as f64;
                    }
                    score *= scale as f64;
                    let m_new = m.max(score);
                    let w = (score - m_new).exp();
                    let exp_diff = if m_new - m < 80.0 {
                        (m - m_new).exp()
                    } else {
                        0.0
                    };
                    for dd in 0..d_v {
                        acc[dd] =
                            acc[dd] * exp_diff + w * v[(j * h_kv + h_kv_use) * d_v + dd] as f64;
                    }
                    l = l * exp_diff + w;
                    m = m_new;
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                for dd in 0..d_v {
                    out[(i * h_q + h) * d_v + dd] = (acc[dd] * inv_l) as f32;
                }
            }
        }
        out
    }

    fn max_relative_error(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        let mut err = 0f32;
        for (a, e) in actual.iter().zip(expected.iter()) {
            let denom = e.abs().max(1e-6f32);
            err = err.max((a - e).abs() / denom);
        }
        err
    }

    fn varlen_deterministic_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 33) as u32) % 1000;
                (u as f32 - 500.0) / 500.0
            })
            .collect()
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn vulkan_flash_attn_varlen_f32_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // (h_q, h_kv, cu_q, cu_k, causal, head_dim, rtol)
        //
        // rtol note: the reference is computed in f64 while the kernel is f32,
        // so the observed error is the f32 accumulation noise floor (~1.5e-5
        // for a 64-dim dot + online-softmax rescale, see the CUDA reference
        // suite which effectively tolerates ~1e-4 by rounding to 4 decimals).
        let cases: &[(usize, usize, Vec<i32>, Vec<i32>, bool, usize, f32)] = &[
            // single ragged batch [3, 1, 7], single head, non-causal
            (1, 1, vec![0, 3, 4, 11], vec![0, 3, 4, 11], false, 64, 2e-4),
            // two sequences [5, 5], single head, non-causal
            (1, 1, vec![0, 5, 10], vec![0, 5, 10], false, 64, 2e-4),
            // q/k sequences with different lengths (q shorter than k)
            (1, 1, vec![0, 2, 5], vec![0, 4, 7], false, 64, 2e-4),
            // single head, head_dim 32
            (1, 1, vec![0, 4, 9], vec![0, 4, 9], false, 32, 2e-4),
        ];

        for &(h_q, h_kv, ref cu_q, ref cu_k, _causal, d, rtol) in cases {
            let batch = cu_q.len() - 1;
            let total_q = cu_q[batch] as usize;
            let total_kv = cu_k[batch] as usize;
            let d_v = d;
            let q = varlen_deterministic_f32(total_q * h_q * d, batch as u64 * 71 + 11);
            let k = varlen_deterministic_f32(total_kv * h_kv * d, batch as u64 * 13 + 3);
            let v = varlen_deterministic_f32(total_kv * h_kv * d_v, batch as u64 * 17 + 5);
            let scale = 0.125f32;

            let q_s = device.storage_from_cpu_storage(&CpuStorage::F32(q.clone()))?;
            let k_s = device.storage_from_cpu_storage(&CpuStorage::F32(k.clone()))?;
            let v_s = device.storage_from_cpu_storage(&CpuStorage::F32(v.clone()))?;
            let q_l = Layout::contiguous((total_q, h_q, d));
            let k_l = Layout::contiguous((total_kv, h_kv, d));
            let v_l = Layout::contiguous((total_kv, h_kv, d_v));
            let cu_q_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_q.clone()))?;
            let cu_k_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_k.clone()))?;

            // max_seqlen larger than the actual lengths to exercise the
            // kernel's tolerance to over-estimated bounds.
            let max_q = total_q + 4;
            let max_k = total_kv + 7;

            let out = q_s.flash_attn_varlen(
                &q_l, &k_s, &k_l, &v_s, &v_l, &cu_q_s, &cu_k_s, max_q, max_k, scale, false,
            )?;
            let cpu = out.to_cpu_storage()?;
            let got = match &cpu {
                CpuStorage::F32(v) => v.clone(),
                other => crate::bail!("unexpected output dtype {other:?}"),
            };
            let expected =
                varlen_attn_reference(&q, h_q, d, d_v, &k, h_kv, &v, cu_q, cu_k, scale, false);
            let err = max_relative_error(&got, &expected);
            assert!(
                err < rtol,
                "f32 varlen mismatch: h_q={h_q} h_kv={h_kv} cu_q={cu_q:?} head_dim={d} err={err}"
            );
        }
        Ok(())
    }

    #[test]
    fn vulkan_upload_staging_pool_roundtrip_integrity() -> Result<()> {
        // Regression for the staging-pool size bug: buffers are pooled by
        // power-of-two size class, so a smaller buffer (e.g. 1280 bytes)
        // could be handed out for a larger request (1792 bytes), truncating
        // the upload. Alternate small/large uploads and verify every value
        // survives the round trip, including tail elements.
        let device = VulkanDevice::new(0)?;
        let sizes = [
            (320usize, 448usize), // q=1280B, k=1792B (the flash_attn varlen case)
            (100, 260),
            (5, 129),
        ];
        for &(small_len, big_len) in &sizes {
            for _round in 0..4 {
                let small_vals: Vec<f32> = (0..small_len).map(|i| i as f32 * 0.25).collect();
                let big_vals: Vec<f32> = (0..big_len).map(|i| -(i as f32) * 0.5 - 1.0).collect();
                let _small =
                    device.storage_from_cpu_storage(&CpuStorage::F32(small_vals.clone()))?;
                let big = device.storage_from_cpu_storage(&CpuStorage::F32(big_vals.clone()))?;
                for (name, storage, vals) in
                    [("small", &_small, &small_vals), ("big", &big, &big_vals)]
                {
                    let cpu = storage.to_cpu_storage()?;
                    let CpuStorage::F32(got) = cpu else {
                        crate::bail!("unexpected round-trip dtype");
                    };
                    assert_eq!(got.len(), vals.len(), "{name} length");
                    for (i, (a, e)) in got.iter().zip(vals.iter()).enumerate() {
                        assert_eq!(a, e, "{name} elem {i} (sizes {small_len}/{big_len})");
                    }
                }
            }
        }
        Ok(())
    }

    // ---- flash_attn_paged (paged K/V cache with block_table) tests ----

    /// CPU reference for paged flash attention. k/v are the physical page
    /// buffers laid out as (num_blocks * page_block_size, h_kv, d); the local
    /// kv row `k_idx` of sequence b is remapped to physical row
    /// block_table[b * max_blocks_per_seq + k_idx / page_block_size]
    ///   * page_block_size + k_idx % page_block_size.
    #[allow(clippy::too_many_arguments)]
    fn paged_attn_reference(
        q: &[f32],
        h_q: usize,
        d_qk: usize,
        d_v: usize,
        k: &[f32],
        h_kv: usize,
        v: &[f32],
        cu_q: &[i32],
        cu_k: &[i32],
        block_table: &[i32],
        max_blocks_per_seq: usize,
        page_block_size: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let batch = cu_q.len() - 1;
        let total_q = cu_q[batch] as usize;
        let mut out = vec![0f32; total_q * h_q * d_v];
        for i in 0..total_q {
            let b = (0..batch)
                .find(|&bb| {
                    let s = cu_q[bb] as usize;
                    let e = cu_q[bb + 1] as usize;
                    s <= i && i < e
                })
                .expect("row must belong to a sequence");
            let q_idx = i - cu_q[b] as usize;
            let kv_start = cu_k[b] as usize;
            let kv_end = cu_k[b + 1] as usize;
            for h in 0..h_q {
                let h_kv_use = h * h_kv / h_q;
                let mut m = f64::NEG_INFINITY;
                let mut l = 0f64;
                let mut acc = vec![0f64; d_v];
                for j in kv_start..kv_end {
                    let k_idx = j - kv_start;
                    if causal && k_idx > q_idx {
                        continue;
                    }
                    let page_idx = k_idx / page_block_size;
                    let page_row = k_idx % page_block_size;
                    let block = block_table[b * max_blocks_per_seq + page_idx] as usize;
                    let j_flat = block * page_block_size + page_row;
                    let mut score = 0f64;
                    for dd in 0..d_qk {
                        score += q[(i * h_q + h) * d_qk + dd] as f64
                            * k[(j_flat * h_kv + h_kv_use) * d_qk + dd] as f64;
                    }
                    score *= scale as f64;
                    let m_new = m.max(score);
                    let w = (score - m_new).exp();
                    let exp_diff = if m_new - m < 80.0 {
                        (m - m_new).exp()
                    } else {
                        0.0
                    };
                    for dd in 0..d_v {
                        acc[dd] = acc[dd] * exp_diff
                            + w * v[(j_flat * h_kv + h_kv_use) * d_v + dd] as f64;
                    }
                    l = l * exp_diff + w;
                    m = m_new;
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                for dd in 0..d_v {
                    out[(i * h_q + h) * d_v + dd] = (acc[dd] * inv_l) as f32;
                }
            }
        }
        out
    }

    /// Scatter dense per-sequence kv rows (total_kv, h_kv, d) into the
    /// physical page buffer (num_blocks * page_block_size, h_kv, d) using the
    /// same block_table mapping the kernel applies.
    #[allow(clippy::too_many_arguments)]
    fn scatter_paged_kv(
        dense: &[f32], // (total_kv, h_kv, d)
        h_kv: usize,
        d: usize,
        cu_k: &[i32],
        block_table: &[i32],
        max_blocks_per_seq: usize,
        page_block_size: usize,
        num_blocks: usize,
    ) -> Vec<f32> {
        let mut out = vec![0f32; num_blocks * page_block_size * h_kv * d];
        let batch = cu_k.len() - 1;
        for b in 0..batch {
            let start = cu_k[b] as usize;
            let end = cu_k[b + 1] as usize;
            for k_idx in start..end {
                let local = k_idx - start;
                let page = local / page_block_size;
                let row = local % page_block_size;
                let block = block_table[b * max_blocks_per_seq + page] as usize;
                let flat = block * page_block_size + row;
                let src = k_idx * h_kv * d;
                let dst = flat * h_kv * d;
                out[dst..dst + h_kv * d].copy_from_slice(&dense[src..src + h_kv * d]);
            }
        }
        out
    }

    /// Relative error with a configurable denominator floor: outputs with
    /// magnitude below `floor` are treated as effectively zero (f32 round-off
    /// dominates them), so near-zero elements are compared against the floor
    /// instead of their own magnitude. Real indexing bugs produce O(1) errors
    /// and are still caught.
    fn max_relative_error_floor(actual: &[f32], expected: &[f32], floor: f32) -> f32 {
        assert_eq!(actual.len(), expected.len());
        let mut err = 0f32;
        for (a, e) in actual.iter().zip(expected.iter()) {
            let denom = e.abs().max(floor);
            err = err.max((a - e).abs() / denom);
        }
        err
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn vulkan_flash_attn_paged_f32_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // (h_q, h_kv, cu_q, cu_k, block_table, max_blocks_per_seq, page_block_size, causal, head_dim)
        //
        // Block tables intentionally use non-identity page ids and leave
        // unused "hole" blocks so a kernel that ignores the indirection
        // (or assumes pages are contiguous) fails loudly.
        let cases: &[(
            usize,
            usize,
            Vec<i32>,
            Vec<i32>,
            Vec<i32>,
            usize,
            usize,
            bool,
            usize,
        )] = &[
            // 2 seqs, non-causal, kv_len 34 > page 32 (2 pages, partial last
            // page of 2 rows) and kv_len 16 (partial page); block 3 is a hole.
            (
                1,
                1,
                vec![0, 3, 5],
                vec![0, 34, 50],
                vec![0, 1, 2, 3],
                2,
                32,
                false,
                64,
            ),
            // causal, multi-page first sequence (33 rows), partial second.
            (
                1,
                1,
                vec![0, 4, 6],
                vec![0, 33, 38],
                vec![0, 1, 2, 3],
                2,
                32,
                true,
                64,
            ),
            // GQA h_q=2 h_kv=1, multi-page sequences with partial last pages
            // (40 and 30 rows); third table column is unused padding.
            (
                2,
                1,
                vec![0, 5, 9],
                vec![0, 40, 70],
                vec![0, 1, 2, 2, 3, 1],
                3,
                32,
                false,
                64,
            ),
            // shuffled page ids [3, 1, 4, 0] with a hole (block 2 unused),
            // head_dim 32.
            (
                1,
                1,
                vec![0, 2, 4],
                vec![0, 40, 50],
                vec![3, 1, 4, 0],
                2,
                32,
                false,
                32,
            ),
        ];

        for &(h_q, h_kv, ref cu_q, ref cu_k, ref block_table, max_blocks, pbs, causal, d) in cases {
            let batch = cu_q.len() - 1;
            let total_q = cu_q[batch] as usize;
            let total_kv = cu_k[batch] as usize;
            let num_blocks = block_table.iter().copied().max().unwrap() as usize + 1;
            let d_v = d;
            let q = varlen_deterministic_f32(total_q * h_q * d, batch as u64 * 71 + 11);
            let k_dense = varlen_deterministic_f32(total_kv * h_kv * d, batch as u64 * 13 + 3);
            let v_dense = varlen_deterministic_f32(total_kv * h_kv * d_v, batch as u64 * 17 + 5);
            let k = scatter_paged_kv(
                &k_dense,
                h_kv,
                d,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                num_blocks,
            );
            let v = scatter_paged_kv(
                &v_dense,
                h_kv,
                d_v,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                num_blocks,
            );
            let scale = 0.125f32;

            let q_s = device.storage_from_cpu_storage(&CpuStorage::F32(q.clone()))?;
            let k_s = device.storage_from_cpu_storage(&CpuStorage::F32(k.clone()))?;
            let v_s = device.storage_from_cpu_storage(&CpuStorage::F32(v.clone()))?;
            let q_l = Layout::contiguous((total_q, h_q, d));
            let k_l = Layout::contiguous((num_blocks, pbs, h_kv, d));
            let v_l = Layout::contiguous((num_blocks, pbs, h_kv, d_v));
            let cu_q_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_q.clone()))?;
            let cu_k_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_k.clone()))?;
            let bt_s = device.storage_from_cpu_storage(&CpuStorage::I32(block_table.clone()))?;
            let bt_l = Layout::contiguous((batch, max_blocks));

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
                pbs,
                total_q + 4,
                total_kv + 7,
                scale,
                causal,
            )?;
            let cpu = out.to_cpu_storage()?;
            let got = match &cpu {
                CpuStorage::F32(v) => v.clone(),
                other => crate::bail!("unexpected output dtype {other:?}"),
            };
            let expected = paged_attn_reference(
                &q,
                h_q,
                d,
                d_v,
                &k,
                h_kv,
                &v,
                cu_q,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                scale,
                causal,
            );
            let err = max_relative_error_floor(&got, &expected, 1e-4);
            assert!(
                err < 2e-4,
                "paged mismatch: h_q={h_q} h_kv={h_kv} cu_q={cu_q:?} cu_k={cu_k:?} block_table={block_table:?} pbs={pbs} causal={causal} head_dim={d} err={err}"
            );
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn vulkan_flash_attn_paged_f16_matches_reference() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        // F16 routes through the F32 hub (to_dtype -> f32 kernel -> to_dtype
        // back), so this exercises the rank-4 dtype-conversion plumbing of
        // flash_attn_paged; tolerance reflects f16 quantization (~5e-4).
        let cases: &[(Vec<i32>, Vec<i32>, Vec<i32>, usize, bool)] = &[
            // scattered page ids with a hole (block 2 unused), causal
            (vec![0, 3, 5], vec![0, 34, 50], vec![3, 1, 0, 2], 2, true),
            // multi-page sequences with partial last pages
            (
                vec![0, 5, 9],
                vec![0, 40, 70],
                vec![0, 1, 2, 2, 3, 1],
                3,
                false,
            ),
        ];
        for &(ref cu_q, ref cu_k, ref block_table, max_blocks, causal) in cases {
            let batch = cu_q.len() - 1;
            let total_q = cu_q[batch] as usize;
            let total_kv = cu_k[batch] as usize;
            let (h_q, h_kv, d, pbs) = (1usize, 1usize, 64usize, 32usize);
            let num_blocks = block_table.iter().copied().max().unwrap() as usize + 1;
            let q = varlen_deterministic_f32(total_q * h_q * d, batch as u64 * 71 + 11);
            let k_dense = varlen_deterministic_f32(total_kv * h_kv * d, batch as u64 * 13 + 3);
            let v_dense = varlen_deterministic_f32(total_kv * h_kv * d, batch as u64 * 17 + 5);
            let k = scatter_paged_kv(
                &k_dense,
                h_kv,
                d,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                num_blocks,
            );
            let v = scatter_paged_kv(
                &v_dense,
                h_kv,
                d,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                num_blocks,
            );
            let scale = 0.125f32;

            let q_f16: Vec<half::f16> = q.iter().map(|&x| half::f16::from_f32(x)).collect();
            let k_f16: Vec<half::f16> = k.iter().map(|&x| half::f16::from_f32(x)).collect();
            let v_f16: Vec<half::f16> = v.iter().map(|&x| half::f16::from_f32(x)).collect();
            // Reference over the exact f16-rounded inputs the kernel consumes,
            // so the comparison isolates output f16 rounding + f32 accumulation
            // instead of the (much larger) input quantization of f16.
            let q_ref: Vec<f32> = q_f16.iter().map(|&x| x.to_f32()).collect();
            let k_ref: Vec<f32> = k_f16.iter().map(|&x| x.to_f32()).collect();
            let v_ref: Vec<f32> = v_f16.iter().map(|&x| x.to_f32()).collect();
            let q_s = device.storage_from_cpu_storage(&CpuStorage::F16(q_f16))?;
            let k_s = device.storage_from_cpu_storage(&CpuStorage::F16(k_f16))?;
            let v_s = device.storage_from_cpu_storage(&CpuStorage::F16(v_f16))?;
            let q_l = Layout::contiguous((total_q, h_q, d));
            let k_l = Layout::contiguous((num_blocks, pbs, h_kv, d));
            let v_l = Layout::contiguous((num_blocks, pbs, h_kv, d));
            let cu_q_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_q.clone()))?;
            let cu_k_s = device.storage_from_cpu_storage(&CpuStorage::I32(cu_k.clone()))?;
            let bt_s = device.storage_from_cpu_storage(&CpuStorage::I32(block_table.clone()))?;
            let bt_l = Layout::contiguous((batch, max_blocks));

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
                pbs,
                total_q + 4,
                total_kv + 7,
                scale,
                causal,
            )?;
            let cpu = out.to_cpu_storage()?;
            let got = match &cpu {
                CpuStorage::F16(v) => v.iter().map(|&x| x.to_f32()).collect::<Vec<f32>>(),
                other => crate::bail!("unexpected output dtype {other:?}"),
            };
            let expected = paged_attn_reference(
                &q_ref,
                h_q,
                d,
                d,
                &k_ref,
                h_kv,
                &v_ref,
                cu_q,
                cu_k,
                block_table,
                max_blocks,
                pbs,
                scale,
                causal,
            );
            let err = max_relative_error_floor(&got, &expected, 1e-3);
            assert!(
                err < 2e-3,
                "paged f16 mismatch: cu_q={cu_q:?} cu_k={cu_k:?} block_table={block_table:?} causal={causal} err={err}"
            );
        }
        Ok(())
    }

    #[test]
    fn vulkan_op_lock_is_reentrant_and_serializes_threads() {
        let lock = Arc::new(VulkanOpLock::new());
        let outer = lock.lock_arc();
        let inner = lock.lock_arc();
        let worker_lock = Arc::clone(&lock);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            started_tx.send(()).expect("main dropped started channel");
            let _guard = worker_lock.lock_arc();
            tx.send(()).expect("main dropped completion channel");
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker did not start");
        // Wait until the worker is parked inside the contended lock path: this
        // is deterministic proof it is blocked while this thread holds the lock
        // (no sleep/timing guesswork).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while lock.waiter_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "worker never parked on the contended op lock"
            );
            std::thread::yield_now();
        }
        assert!(rx.try_recv().is_err(), "worker acquired a held lock");
        drop(inner);
        assert!(
            rx.try_recv().is_err(),
            "worker acquired with one depth held"
        );
        // A spurious condvar wake can transiently observe zero waiters before
        // the worker re-parks; wait briefly for it to be parked again.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while lock.waiter_count() != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "worker should still be parked"
            );
            std::thread::yield_now();
        }
        drop(outer);
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker did not acquire the lock after the last guard dropped");
        worker.join().expect("worker panicked");
    }

    #[test]
    fn vulkan_cross_device_ops_are_rejected() -> Result<()> {
        let dev0 = VulkanDevice::new(0)?;
        // Ordinal 1 falls back to the first physical device on single-GPU
        // hosts, but the cache is keyed by ordinal, so this is still a
        // distinct VulkanInner/op_lock (the cross-device mismatch case).
        let dev1 = VulkanDevice::new(1)?;
        assert!(
            !dev0.same_device(&dev1),
            "ordinal-keyed device cache must yield distinct Vulkan devices"
        );
        let a = dev0.storage_from_slice(&[5.0f32, 6.0, 7.0, 8.0])?;
        let b = dev1.storage_from_slice(&[1.0f32, 2.0, 3.0, 4.0])?;
        let l = Layout::contiguous((2usize, 2usize));
        let assert_mismatch = |err: Error, op: &str| {
            let msg = format!("{err}");
            assert!(
                msg.contains("device mismatch") && msg.contains(op),
                "expected device mismatch for {op}, got: {msg}"
            );
        };
        assert_mismatch(
            a.matmul_bias(&b, &b, (1, 2, 2, 2), &l, &l).unwrap_err(),
            "matmul_bias",
        );
        assert_mismatch(
            a.ggml_rope(&l, &b, &l, 2, 10000.0, 0).unwrap_err(),
            "ggml_rope",
        );
        assert_mismatch(
            a.quantized_matmul(GgmlDType::Q8_0, &Shape::from((2, 2)), &b, &l)
                .unwrap_err(),
            "quantized_matmul",
        );
        assert_mismatch(
            VulkanStorage::flash_attn(&a, &l, &b, &l, &b, &l, 1.0, false).unwrap_err(),
            "flash_attn",
        );
        // Cross-device transfer CPU-stages and succeeds in both directions
        // (matches CUDA/WGPU `Tensor::to_device` semantics).
        let b_on_dev0 = dev0.transfer_to_device(&b)?;
        assert!(b_on_dev0.device().same_device(&dev0));
        assert_eq!(b_on_dev0.dtype(), DType::F32);
        assert_eq!(b_on_dev0.count, 4);
        assert_eq!(
            b_on_dev0.to_cpu_storage()?.as_slice::<f32>()?,
            [1.0f32, 2.0, 3.0, 4.0].as_slice()
        );
        let a_on_dev1 = dev1.transfer_to_device(&a)?;
        assert!(a_on_dev1.device().same_device(&dev1));
        assert_eq!(a_on_dev1.dtype(), DType::F32);
        assert_eq!(a_on_dev1.count, 4);
        assert_eq!(
            a_on_dev1.to_cpu_storage()?.as_slice::<f32>()?,
            [5.0f32, 6.0, 7.0, 8.0].as_slice()
        );
        assert_mismatch(
            quantize_f32_storage_to_q8_0(&dev0, &b, 32).unwrap_err(),
            "vulkan quantize_q8_0",
        );
        let mut b_mut = b.clone();
        assert_mismatch(
            <VulkanStorage as BackendStorage>::copy_strided_src(&a, &mut b_mut, 0, &l).unwrap_err(),
            "copy_strided_src",
        );
        assert_mismatch(
            <VulkanStorage as BackendStorage>::cmp(&a, CmpOp::Eq, &b, &l, &l).unwrap_err(),
            "cmp",
        );
        Ok(())
    }

    #[test]
    fn vulkan_extrema_offset_views_match_cpu() -> Result<()> {
        let device = VulkanDevice::new(0)?;
        let dtypes = [DType::U8, DType::U32, DType::I64, DType::F64];
        let ops = [
            ReduceOp::Max,
            ReduceOp::Min,
            ReduceOp::ArgMax,
            ReduceOp::ArgMin,
        ];
        let shapes: [&[usize]; 2] = [&[3, 4], &[2, 3, 4]];
        let offsets = [1usize, 3, 7];
        for &dtype in &dtypes {
            if dtype == DType::F64 && !device.shader_float64_supported() {
                eprintln!("SKIP: shaderFloat64 not supported");
                continue;
            }
            for shape in shapes {
                let elem_count: usize = shape.iter().product();
                for &offset in &offsets {
                    let base_len = offset + elem_count;
                    // 13 is coprime with 31, so values are distinct across the
                    // whole base tensor (base_len <= 7 + 24 = 31) and argmax/
                    // argmin have a unique answer.
                    let raw: Vec<u32> = (0..base_len).map(|i| ((i * 13 + 5) % 31) as u32).collect();
                    let cpu = match dtype {
                        DType::U8 => CpuStorage::U8(raw.iter().map(|&v| v as u8).collect()),
                        DType::U32 => CpuStorage::U32(raw.clone()),
                        DType::I64 => CpuStorage::I64(raw.iter().map(|&v| v as i64).collect()),
                        DType::F64 => {
                            CpuStorage::F64(raw.iter().map(|&v| v as f64 * 0.5 - 4.0).collect())
                        }
                        _ => unreachable!(),
                    };
                    let vk = device.storage_from_cpu_storage(&cpu)?;
                    let layout = Layout::contiguous_with_offset(Shape::from_dims(shape), offset);
                    for dim in 0..shape.len() {
                        for &op in &ops {
                            let got = vk.reduce_op(op, &layout, &[dim])?;
                            let want = <CpuStorage as BackendStorage>::reduce_op(
                                &cpu,
                                op,
                                &layout,
                                &[dim],
                            )?;
                            let got_cpu = got.to_cpu_storage()?;
                            let ctx = format!(
                                "{dtype:?} shape={shape:?} offset={offset} dim={dim} op={op:?}"
                            );
                            match (&got_cpu, &want) {
                                (CpuStorage::U8(a), CpuStorage::U8(b)) => {
                                    assert_eq!(a, b, "{ctx}")
                                }
                                (CpuStorage::U32(a), CpuStorage::U32(b)) => {
                                    assert_eq!(a, b, "{ctx}")
                                }
                                (CpuStorage::I64(a), CpuStorage::I64(b)) => {
                                    assert_eq!(a, b, "{ctx}")
                                }
                                (CpuStorage::F64(a), CpuStorage::F64(b)) => {
                                    assert_eq!(a.len(), b.len(), "{ctx}");
                                    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                                        assert!(
                                            (x - y).abs() <= 1e-12,
                                            "{ctx}: index {i}: got {x}, want {y}"
                                        );
                                    }
                                }
                                (g, w) => {
                                    panic!("{ctx}: dtype mismatch got {g:?} want {w:?}")
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_split_binary_offsets_rejects_u32_overflow() -> Result<()> {
        let (misalign, aext, bext, dext) = split_binary_offsets(0x1234_5678, 0x9a_bcde, 0x12_3456)?;
        assert_eq!(misalign, 0x5678_de56);
        assert_eq!(aext, 0x1234);
        assert_eq!(bext, 0x9abc);
        assert_eq!(dext, 0x1234);
        let overflow = u32::MAX as usize + 1;
        assert!(split_binary_offsets(overflow, 0, 0).is_err());
        assert!(split_binary_offsets(0, overflow, 0).is_err());
        assert!(split_binary_offsets(0, 0, overflow).is_err());
        Ok(())
    }
}
