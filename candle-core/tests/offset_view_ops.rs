//! Regression matrix for tensor views with non-zero storage offsets (P0-3).
//!
//! Each backend is compared against the CPU reference for the last-dimension
//! reductions/transforms that previously ignored or truncated the view offset:
//!   * sum (f32), mean (f32), cumsum (f32)
//!   * sort_last_dim (values + indices), arg_sort_last_dim
//!   * sum (f64) when the backend supports it
//!
//! Two view layouts are exercised at every offset:
//!   * contiguous: `base.narrow(0, offset, ROWS * COLS).reshape((ROWS, COLS))`
//!   * non-contiguous: the same narrowed range reshaped to `(COLS, ROWS)` and
//!     transposed to `(ROWS, COLS)` (strides `[1, ROWS]`, offset preserved).
//!
//! The public `sort_last_dim` / `arg_sort_last_dim` APIs reject non-contiguous
//! tensors (`RequiresContiguous`); for the non-contiguous view we assert that
//! error parity and also sort the `.contiguous()` materialization (which is a
//! real copy out of a non-contiguous, offset view).
//!
//! Tolerances:
//!   * f32 sum / mean / cumsum: absolute <= 1e-4 OR relative <= 1e-5.
//!   * f64 sum: absolute <= 1e-9.
//!   * sort / argsort indices and sorted values: exact.
//!   * `force_contiguous()` copy from the non-contiguous offset view: exact.
//!
//! Values are a deterministic permutation of `0..1` (injective modular map), so
//! they are unique and have no sort ties. No large tensors are allocated:
//! storage length is `MAX_OFFSET + ROWS * COLS` (~2.8 MB f32).
//!
//! The GPU backends require serialized op submission; the Vulkan/WGPU tests
//! acquire their device through `support::backend_device_or_skip`, which takes
//! the shared serial slot and skips gracefully when no device is available.

mod support;

#[cfg(any(feature = "vulkan", feature = "wgpu"))]
use support::{backend_device_or_skip, TestBackend};

use candle_core::{DType, Device, Result, Tensor};

const ROWS: usize = 4;
const COLS: usize = 256;
const OFFSETS: [usize; 8] = [
    0, 64, 60_000, 65_535, 65_536, 65_537, 100_000, 700_000,
];
const MAX_OFFSET: usize = 700_000;
const STORAGE_LEN: usize = MAX_OFFSET + ROWS * COLS;

const F32_ABS_TOL: f32 = 1e-4;
const F32_REL_TOL: f32 = 1e-5;
const F64_ABS_TOL: f64 = 1e-9;

/// Deterministic unique values in `[0, 1)`.
/// `STORAGE_LEN < 1_000_003` and `gcd(48271, 1_000_003) == 1`, so
/// `i -> (i * 48271) mod 1_000_003` is injective over the storage range.
fn value_at(i: usize) -> f64 {
    const MODULUS: u64 = 1_000_003;
    const MULTIPLIER: u64 = 48_271;
    (((i as u64) * MULTIPLIER) % MODULUS) as f64 / MODULUS as f64
}

#[derive(Clone, Copy, Debug)]
enum ViewKind {
    Contiguous,
    Transposed,
}

impl ViewKind {
    fn name(self) -> &'static str {
        match self {
            ViewKind::Contiguous => "contiguous",
            ViewKind::Transposed => "transposed_noncontiguous",
        }
    }

    fn make(self, base: &Tensor, offset: usize) -> Result<Tensor> {
        let narrowed = base.narrow(0, offset, ROWS * COLS)?;
        match self {
            ViewKind::Contiguous => narrowed.reshape((ROWS, COLS)),
            ViewKind::Transposed => narrowed.reshape((COLS, ROWS))?.transpose(0, 1),
        }
    }
}

fn fetch_f32(result: Result<Tensor>) -> Result<Vec<f32>> {
    result?.flatten_all()?.to_vec1::<f32>()
}

fn fetch_u32(result: Result<Tensor>) -> Result<Vec<u32>> {
    result?.flatten_all()?.to_vec1::<u32>()
}

fn fetch_f64(result: Result<Tensor>) -> Result<Vec<f64>> {
    result?.flatten_all()?.to_vec1::<f64>()
}

/// Backend errors that mean "this adapter/backend cannot run f64 ops at all".
/// Matches the explicit `UnsupportedDTypeForOp` and the documented
/// unsupported-device-feature errors (Vulkan's `shaderFloat64` check and
/// naga/wgpu's missing `FLOAT64`/`SHADER_F64` capability). Ordinary numeric
/// mismatches and unrelated errors are not skipped.
fn is_f64_unsupported_error(err: &candle_core::Error) -> bool {
    match err {
        candle_core::Error::UnsupportedDTypeForOp(..) => true,
        other => {
            let msg = other.to_string();
            msg.contains("shaderFloat64")
                || msg.contains("SHADER_F64")
                || msg.contains("FLOAT64")
                || msg.contains("shader-f64")
                || msg.contains("shader f64")
                || msg.contains("f64 values requires")
                || msg.contains("f64 requires")
        }
    }
}

fn f32_close(got: f32, reference: f32) -> bool {
    let diff = (got - reference).abs();
    diff <= F32_ABS_TOL || diff <= F32_REL_TOL * reference.abs().max(got.abs())
}

fn compare_f32(label: &str, got: &[f32], reference: &[f32], failures: &mut Vec<String>) {
    if got.len() != reference.len() {
        failures.push(format!(
            "{label}: length mismatch got {} reference {}",
            got.len(),
            reference.len()
        ));
        return;
    }
    let mut mismatches = 0usize;
    let mut examples = Vec::new();
    for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        if !f32_close(g, r) {
            mismatches += 1;
            if examples.len() < 3 {
                examples.push(format!(
                    "idx {i}: got {g} ref {r} abs_diff {}",
                    (g - r).abs()
                ));
            }
        }
    }
    if mismatches > 0 {
        failures.push(format!(
            "{label}: {mismatches}/{} mismatches ({})",
            got.len(),
            examples.join("; ")
        ));
    }
}

fn compare_f64(label: &str, got: &[f64], reference: &[f64], failures: &mut Vec<String>) {
    if got.len() != reference.len() {
        failures.push(format!(
            "{label}: length mismatch got {} reference {}",
            got.len(),
            reference.len()
        ));
        return;
    }
    let mut mismatches = 0usize;
    let mut examples = Vec::new();
    for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        if (g - r).abs() > F64_ABS_TOL {
            mismatches += 1;
            if examples.len() < 3 {
                examples.push(format!(
                    "idx {i}: got {g} ref {r} abs_diff {}",
                    (g - r).abs()
                ));
            }
        }
    }
    if mismatches > 0 {
        failures.push(format!(
            "{label}: {mismatches}/{} mismatches ({})",
            got.len(),
            examples.join("; ")
        ));
    }
}

fn compare_f32_exact(label: &str, got: &[f32], reference: &[f32], failures: &mut Vec<String>) {
    if got.len() != reference.len() {
        failures.push(format!(
            "{label}: length mismatch got {} reference {}",
            got.len(),
            reference.len()
        ));
        return;
    }
    let mut mismatches = 0usize;
    let mut examples = Vec::new();
    for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        if g.to_bits() != r.to_bits() {
            mismatches += 1;
            if examples.len() < 3 {
                examples.push(format!("idx {i}: got {g} ref {r}"));
            }
        }
    }
    if mismatches > 0 {
        failures.push(format!(
            "{label}: {mismatches}/{} mismatches ({})",
            got.len(),
            examples.join("; ")
        ));
    }
}

fn compare_u32_exact(label: &str, got: &[u32], reference: &[u32], failures: &mut Vec<String>) {
    if got.len() != reference.len() {
        failures.push(format!(
            "{label}: length mismatch got {} reference {}",
            got.len(),
            reference.len()
        ));
        return;
    }
    let mut mismatches = 0usize;
    let mut examples = Vec::new();
    for (i, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        if g != r {
            mismatches += 1;
            if examples.len() < 3 {
                examples.push(format!("idx {i}: got {g} ref {r}"));
            }
        }
    }
    if mismatches > 0 {
        failures.push(format!(
            "{label}: {mismatches}/{} mismatches ({})",
            got.len(),
            examples.join("; ")
        ));
    }
}

fn check_sort_ops(
    tensor: &Tensor,
    expected_sorted: &[f32],
    expected_indices: &[u32],
    label: &str,
    failures: &mut Vec<String>,
) {
    match fetch_u32(tensor.arg_sort_last_dim(true)) {
        Ok(got) => compare_u32_exact(
            &format!("{label} op=arg_sort_last_dim"),
            &got,
            expected_indices,
            failures,
        ),
        Err(e) => failures.push(format!("{label} op=arg_sort_last_dim: error {e}")),
    }
    match tensor.sort_last_dim(true) {
        Ok((sorted, indices)) => {
            match fetch_f32(Ok(sorted)) {
                Ok(got) => compare_f32_exact(
                    &format!("{label} op=sort_last_dim_values"),
                    &got,
                    expected_sorted,
                    failures,
                ),
                Err(e) => failures.push(format!("{label} op=sort_last_dim_values: error {e}")),
            }
            match fetch_u32(Ok(indices)) {
                Ok(got) => compare_u32_exact(
                    &format!("{label} op=sort_last_dim_indices"),
                    &got,
                    expected_indices,
                    failures,
                ),
                Err(e) => failures.push(format!("{label} op=sort_last_dim_indices: error {e}")),
            }
        }
        Err(e) => failures.push(format!("{label} op=sort_last_dim: error {e}")),
    }
}

/// Empty-shape argsort coverage.
/// * `(0, 4)` has zero rows; CPU and every backend return an empty U32 tensor.
/// * `(4, 0)` has `last_dim == 0`, exercising the backends' early return. The
///   CPU path panics on this shape (`rayon` rejects a zero chunk size), so the
///   device result is checked for shape/dtype/emptiness rather than compared.
fn check_empty_argsort(device: &Device, backend: &str, failures: &mut Vec<String>) {
    let case = format!("backend={backend} argsort_empty shape=(0,4)");
    let cpu_result =
        Tensor::zeros((0, 4), DType::F32, &Device::Cpu).and_then(|t| t.arg_sort_last_dim(true));
    let dev_result =
        Tensor::zeros((0, 4), DType::F32, device).and_then(|t| t.arg_sort_last_dim(true));
    match (cpu_result, dev_result) {
        (Ok(cpu_idx), Ok(dev_idx)) => {
            if cpu_idx.dims() != dev_idx.dims()
                || cpu_idx.dtype() != dev_idx.dtype()
                || dev_idx.elem_count() != 0
            {
                failures.push(format!(
                    "{case}: cpu dims {:?} dtype {:?} vs device dims {:?} dtype {:?} elem_count {}",
                    cpu_idx.dims(),
                    cpu_idx.dtype(),
                    dev_idx.dims(),
                    dev_idx.dtype(),
                    dev_idx.elem_count()
                ));
            }
        }
        (Err(cpu_err), Err(dev_err)) => {
            if cpu_err.to_string() != dev_err.to_string() {
                failures.push(format!(
                    "{case}: error mismatch cpu={cpu_err} device={dev_err}"
                ));
            }
        }
        (cpu_result, dev_result) => failures.push(format!(
            "{case}: result mismatch cpu_ok={} device_ok={}",
            cpu_result.is_ok(),
            dev_result.is_ok()
        )),
    }

    if !matches!(device, Device::Cpu) {
        let case = format!("backend={backend} argsort_zero_last_dim shape=(4,0)");
        match Tensor::zeros((4, 0), DType::F32, device).and_then(|t| t.arg_sort_last_dim(true)) {
            Ok(idx) => {
                if idx.dims() != [4, 0] || idx.dtype() != DType::U32 || idx.elem_count() != 0 {
                    failures.push(format!(
                        "{case}: expected empty U32 [4, 0], got dims {:?} dtype {:?} elem_count {}",
                        idx.dims(),
                        idx.dtype(),
                        idx.elem_count()
                    ));
                }
            }
            Err(err) => failures.push(format!("{case}: error {err}")),
        }
    }
}

fn check_offset_view_matrix(device: &Device, backend: &str) -> Result<()> {
    let base_f32_vec: Vec<f32> = (0..STORAGE_LEN).map(|i| value_at(i) as f32).collect();
    let base_f64_vec: Vec<f64> = (0..STORAGE_LEN).map(value_at).collect();

    let cpu_base_f32 = Tensor::from_slice(&base_f32_vec, STORAGE_LEN, &Device::Cpu)?;
    let cpu_base_f64 = Tensor::from_slice(&base_f64_vec, STORAGE_LEN, &Device::Cpu)?;
    let dev_base_f32 = Tensor::from_slice(&base_f32_vec, STORAGE_LEN, device)?;
    let dev_base_f64 = Tensor::from_slice(&base_f64_vec, STORAGE_LEN, device)?;

    let mut failures: Vec<String> = Vec::new();

    check_empty_argsort(device, backend, &mut failures);

    for &offset in OFFSETS.iter() {
        for kind in [ViewKind::Contiguous, ViewKind::Transposed] {
            let case = format!("backend={backend} offset={offset} view={}", kind.name());

            let cpu_view_f32 = kind.make(&cpu_base_f32, offset)?;
            let dev_view_f32 = kind.make(&dev_base_f32, offset)?;
            let cpu_view_f64 = kind.make(&cpu_base_f64, offset)?;
            let dev_view_f64 = kind.make(&dev_base_f64, offset)?;

            if dev_view_f32.layout().start_offset() != offset {
                failures.push(format!(
                    "{case} setup: start_offset {} != {offset}",
                    dev_view_f32.layout().start_offset()
                ));
            }
            match kind {
                ViewKind::Contiguous => {
                    if !dev_view_f32.is_contiguous() {
                        failures.push(format!("{case} setup: expected contiguous view"));
                    }
                }
                ViewKind::Transposed => {
                    if dev_view_f32.is_contiguous() {
                        failures.push(format!("{case} setup: expected non-contiguous view"));
                    }
                    if dev_view_f32.stride() != [1, ROWS] {
                        failures.push(format!(
                            "{case} setup: expected stride [1, {ROWS}], got {:?}",
                            dev_view_f32.stride()
                        ));
                    }
                }
            }

            // CPU reference results.
            let cpu_sum = fetch_f32(cpu_view_f32.sum(1))?;
            let cpu_mean = fetch_f32(cpu_view_f32.mean(1))?;
            let cpu_cumsum = fetch_f32(cpu_view_f32.cumsum(1))?;
            let cpu_sort_view = if cpu_view_f32.is_contiguous() {
                cpu_view_f32.clone()
            } else {
                cpu_view_f32.contiguous()?
            };
            let cpu_argsort = fetch_u32(cpu_sort_view.arg_sort_last_dim(true))?;
            let (cpu_sorted_tensor, _) = cpu_sort_view.sort_last_dim(true)?;
            let cpu_sorted = fetch_f32(Ok(cpu_sorted_tensor))?;
            let cpu_f64_sum = fetch_f64(cpu_view_f64.sum(1))?;

            // sum f32
            match fetch_f32(dev_view_f32.sum(1)) {
                Ok(got) => compare_f32(&format!("{case} op=sum_f32"), &got, &cpu_sum, &mut failures),
                Err(e) => failures.push(format!("{case} op=sum_f32: error {e}")),
            }

            // mean f32
            match fetch_f32(dev_view_f32.mean(1)) {
                Ok(got) => {
                    compare_f32(&format!("{case} op=mean_f32"), &got, &cpu_mean, &mut failures)
                }
                Err(e) => failures.push(format!("{case} op=mean_f32: error {e}")),
            }

            // cumsum f32
            match fetch_f32(dev_view_f32.cumsum(1)) {
                Ok(got) => compare_f32(
                    &format!("{case} op=cumsum_f32"),
                    &got,
                    &cpu_cumsum,
                    &mut failures,
                ),
                Err(e) => failures.push(format!("{case} op=cumsum_f32: error {e}")),
            }

            // sort / argsort
            match kind {
                ViewKind::Contiguous => {
                    check_sort_ops(
                        &dev_view_f32,
                        &cpu_sorted,
                        &cpu_argsort,
                        &case,
                        &mut failures,
                    );
                }
                ViewKind::Transposed => {
                    // The public API requires contiguous input: error parity with CPU.
                    match dev_view_f32.arg_sort_last_dim(true) {
                        Err(candle_core::Error::RequiresContiguous { .. }) => {}
                        Ok(_) => failures.push(format!(
                            "{case} op=arg_sort_last_dim_noncontig: expected RequiresContiguous, got Ok"
                        )),
                        Err(e) => failures.push(format!(
                            "{case} op=arg_sort_last_dim_noncontig: expected RequiresContiguous, got {e}"
                        )),
                    }
                    match dev_view_f32.sort_last_dim(true) {
                        Err(candle_core::Error::RequiresContiguous { .. }) => {}
                        Ok(_) => failures.push(format!(
                            "{case} op=sort_last_dim_noncontig: expected RequiresContiguous, got Ok"
                        )),
                        Err(e) => failures.push(format!(
                            "{case} op=sort_last_dim_noncontig: expected RequiresContiguous, got {e}"
                        )),
                    }

                    // Sort the contiguous materialization of the non-contiguous view.
                    match dev_view_f32.contiguous() {
                        Ok(materialized) => check_sort_ops(
                            &materialized,
                            &cpu_sorted,
                            &cpu_argsort,
                            &format!("{case} materialized"),
                            &mut failures,
                        ),
                        Err(e) => failures.push(format!(
                            "{case} op=contiguous_materialization: error {e}"
                        )),
                    }

                    // Correctness-only non-contiguous copy at every offset
                    // (includes > 65535). `force_contiguous` always copies,
                    // unlike `contiguous` on an already-contiguous transpose,
                    // so this dispatches `copy_strided_src` from the offset view.
                    let cpu_copy = cpu_view_f32.force_contiguous()?;
                    let expected_copy = fetch_f32(Ok(cpu_copy))?;
                    match dev_view_f32
                        .force_contiguous()
                        .and_then(|t| fetch_f32(Ok(t)))
                    {
                        Ok(got) => compare_f32_exact(
                            &format!("{case} op=force_contiguous_copy"),
                            &got,
                            &expected_copy,
                            &mut failures,
                        ),
                        Err(e) => failures.push(format!(
                            "{case} op=force_contiguous_copy: error {e}"
                        )),
                    }
                }
            }

            // f64 sum (skip only when the backend reports the dtype or f64
            // device feature as unsupported).
            match dev_view_f64.sum(1) {
                Ok(t) => match fetch_f64(Ok(t)) {
                    Ok(got) => compare_f64(
                        &format!("{case} op=sum_f64"),
                        &got,
                        &cpu_f64_sum,
                        &mut failures,
                    ),
                    Err(e) => failures.push(format!("{case} op=sum_f64: error {e}")),
                },
                Err(e) if is_f64_unsupported_error(&e) => {
                    eprintln!(
                        "{case} op=sum_f64: backend {backend} does not support f64 sum ({e}); skipping"
                    );
                }
                Err(e) => failures.push(format!("{case} op=sum_f64: error {e}")),
            }
        }
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(candle_core::Error::Msg(format!(
            "offset view matrix failed for backend={backend} ({} failures):\n{}",
            failures.len(),
            failures.join("\n")
        )))
    }
}

#[test]
fn cpu_offset_view_ops_matrix() -> Result<()> {
    check_offset_view_matrix(&Device::Cpu, "cpu")
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_offset_view_ops_matrix() -> Result<()> {
    let Some(device) = backend_device_or_skip(
        "vulkan_offset_view_ops_matrix",
        TestBackend::Vulkan,
    )?
    else {
        return Ok(());
    };
    check_offset_view_matrix(&device, "vulkan")
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_offset_view_ops_matrix() -> Result<()> {
    let Some(device) =
        backend_device_or_skip("wgpu_offset_view_ops_matrix", TestBackend::Wgpu)?
    else {
        return Ok(());
    };
    check_offset_view_matrix(&device, "wgpu")
}
