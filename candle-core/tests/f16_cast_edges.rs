//! Regression test for F32 -> F16 `to_dtype` exactness on edge values.
//!
//! For a matrix of f32 edge values (signed zeros, normals, overflow boundary,
//! f16 subnormals, ties-to-even, NaN payloads, infinities) plus deterministic
//! pseudo-random finite values, every GPU backend must produce the exact same
//! f16 bit pattern as the CPU reference. NaN inputs only require both sides to
//! be NaN (payload quieting is driver dependent).
//!
//! Both a contiguous tensor and a non-zero-offset contiguous view
//! (`base.narrow(0, OFFSET, n)`) are exercised so the offset code path is hit.
//!
//! GPU backends are acquired through `support::backend_device_or_skip`, which
//! takes the shared serial slot and skips gracefully when no device exists
//! (unless `CANDLE_REQUIRE_{VULKAN,WGPU}_TEST_DEVICE` is set).

mod support;

#[cfg(any(feature = "vulkan", feature = "wgpu"))]
use support::{backend_device_or_skip, TestBackend};

use candle_core::{DType, Device, Result, Tensor};

const RANDOM_COUNT: usize = 4096;
const VIEW_OFFSET: usize = 77;

/// Deterministic xorshift64* stream of finite f32 values covering wide
/// magnitudes (near the f16 overflow boundary) and small magnitudes (f16
/// subnormal range).
fn pseudo_random_values(count: usize) -> Vec<f32> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let x = next_u64();
        // Uniform in [-1, 1).
        let unit = ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        let val = match i % 4 {
            0 => (unit * 70_000.0) as f32,
            1 => (unit * 1e-4) as f32,
            2 => (unit * 10.0) as f32,
            _ => (unit * 1e-5) as f32,
        };
        debug_assert!(val.is_finite());
        out.push(val);
    }
    out
}

fn edge_values() -> Vec<f32> {
    let mut vals: Vec<f32> = Vec::new();
    // Signed zeros.
    vals.push(0.0);
    vals.push(-0.0);

    // Normals.
    for v in [1.0f32, -1.0, 0.5, -0.5, 2.0, -2.0, 65504.0, -65504.0] {
        vals.push(v);
    }

    // Overflow boundary: f16 max is 65504; ties at 65520 round to inf.
    for v in [
        65505.0f32,
        -65505.0,
        65519.0,
        -65519.0,
        65520.0,
        -65520.0,
        65536.0,
        -65536.0,
        1e10,
        -1e10,
    ] {
        vals.push(v);
    }

    // f16 subnormals: min subnormal is 2^-24, min normal is 2^-14.
    let p = |e: i32| 2.0f32.powi(e);
    let subnormals = [
        p(-24),                  // min subnormal
        p(-25),                  // tie between 0 and min subnormal (even -> 0)
        3.0 * p(-25),            // 1.5 * min subnormal (tie -> 2 * min subnormal)
        p(-24) + p(-25),         // same tie
        1.5 * p(-24),            // halfway between subnormals
        2.5 * p(-24),            // halfway between subnormals
        3.5 * p(-24),            // halfway between subnormals
        p(-14),                  // min normal
        p(-14) - p(-25),         // tie between max subnormal and min normal
        p(-14) - p(-24),         // max subnormal
        p(-14) + p(-25),         // just above min normal (tie -> min normal)
        p(-14) + p(-24),         // next normal above min normal
    ];
    for v in subnormals {
        vals.push(v);
        vals.push(-v);
    }

    // Ties-to-even at normal magnitudes.
    for v in [
        1.0 + p(-11),        // tie -> 1.0 (even)
        1.0 + 3.0 * p(-11),  // tie -> 1.0 + 2^-10
        1.0 + 5.0 * p(-11),  // tie -> 1.0 + 2^-9? (mantissa even)
        2.0 + p(-10),        // tie -> 2.0 (even)
        2.0 + 3.0 * p(-10),  // tie -> 2.0 + 2^-9
        0.5 + p(-12),        // tie -> 0.5 (even)
        -(1.0 + p(-11)),
        -(1.0 + 3.0 * p(-11)),
        -(1.0 + 5.0 * p(-11)),
        -(2.0 + p(-10)),
        -(2.0 + 3.0 * p(-10)),
        -(0.5 + p(-12)),
    ] {
        vals.push(v);
    }

    // NaN payloads.
    vals.push(f32::NAN);
    vals.push(f32::from_bits(0x7fc0_0001)); // quiet NaN with payload
    vals.push(f32::from_bits(0x7f80_0001)); // signaling NaN
    vals.push(f32::from_bits(0xffc0_0001)); // negative NaN
    vals.push(-f32::NAN);

    // Infinities.
    vals.push(f32::INFINITY);
    vals.push(f32::NEG_INFINITY);

    vals
}

fn all_values() -> Vec<f32> {
    let mut vals = edge_values();
    vals.extend(pseudo_random_values(RANDOM_COUNT));
    vals
}

fn f16_bits(t: &Tensor) -> Result<Vec<u16>> {
    Ok(t.flatten_all()?
        .to_vec1::<half::f16>()?
        .into_iter()
        .map(|v| v.to_bits())
        .collect())
}

fn compare_f16(
    label: &str,
    inputs: &[f32],
    expected: &[u16],
    got: &[u16],
    failures: &mut Vec<String>,
) {
    if inputs.len() != expected.len() || expected.len() != got.len() {
        failures.push(format!(
            "{label}: length mismatch inputs={} expected={} got={}",
            inputs.len(),
            expected.len(),
            got.len()
        ));
        return;
    }
    let mut mismatches = 0usize;
    let mut examples = Vec::new();
    for (i, ((&input, &exp), &g)) in inputs
        .iter()
        .zip(expected.iter())
        .zip(got.iter())
        .enumerate()
    {
        let exp_f16 = half::f16::from_bits(exp);
        let got_f16 = half::f16::from_bits(g);
        let ok = if input.is_nan() {
            exp_f16.is_nan() && got_f16.is_nan()
        } else {
            exp == g
        };
        if !ok {
            mismatches += 1;
            if examples.len() < 8 {
                examples.push(format!(
                    "idx {i}: input={input} (bits {:#010x}) expected_bits={exp:#06x} ({exp_f16}) got_bits={g:#06x} ({got_f16})",
                    input.to_bits()
                ));
            }
        }
    }
    if mismatches > 0 {
        failures.push(format!(
            "{label}: {mismatches}/{} mismatches: {}",
            inputs.len(),
            examples.join("; ")
        ));
    }
}

fn check_f16_cast_matrix(device: &Device, backend: &str) -> Result<()> {
    let vals = all_values();
    let n = vals.len();

    // CPU reference bits.
    let cpu_f16 = Tensor::from_slice(&vals, n, &Device::Cpu)?.to_dtype(DType::F16)?;
    let cpu_bits = f16_bits(&cpu_f16)?;

    // GPU contiguous cast.
    let dev_f16 = Tensor::from_slice(&vals, n, device)?.to_dtype(DType::F16)?;
    let dev_bits = f16_bits(&dev_f16)?;

    let mut failures: Vec<String> = Vec::new();
    compare_f16(
        &format!("backend={backend} contiguous"),
        &vals,
        &cpu_bits,
        &dev_bits,
        &mut failures,
    );

    // Non-zero-offset contiguous view: narrow(0, VIEW_OFFSET, n) -> to_dtype(F16).
    let mut base_vals: Vec<f32> = (0..VIEW_OFFSET)
        .map(|i| (i as f32) * -0.375 + 0.125)
        .collect();
    base_vals.extend_from_slice(&vals);
    let base_len = base_vals.len();

    let cpu_base = Tensor::from_slice(&base_vals, base_len, &Device::Cpu)?;
    let dev_base = Tensor::from_slice(&base_vals, base_len, device)?;
    let cpu_narrow = cpu_base.narrow(0, VIEW_OFFSET, n)?;
    let dev_narrow = dev_base.narrow(0, VIEW_OFFSET, n)?;
    if dev_narrow.layout().start_offset() != VIEW_OFFSET {
        failures.push(format!(
            "backend={backend} offset={VIEW_OFFSET} setup: start_offset {} != {VIEW_OFFSET}",
            dev_narrow.layout().start_offset()
        ));
    }
    let cpu_narrow_bits = f16_bits(&cpu_narrow.to_dtype(DType::F16)?)?;
    compare_f16(
        &format!("backend={backend} offset_cpu_reference"),
        &vals,
        &cpu_bits,
        &cpu_narrow_bits,
        &mut failures,
    );
    let dev_narrow_bits = f16_bits(&dev_narrow.to_dtype(DType::F16)?)?;
    compare_f16(
        &format!("backend={backend} offset={VIEW_OFFSET}"),
        &vals,
        &cpu_bits,
        &dev_narrow_bits,
        &mut failures,
    );

    if failures.is_empty() {
        Ok(())
    } else {
        Err(candle_core::Error::Msg(format!(
            "f16 cast edges failed for backend={backend} ({} failures):\n{}",
            failures.len(),
            failures.join("\n")
        )))
    }
}

#[test]
fn cpu_f16_cast_edges() -> Result<()> {
    check_f16_cast_matrix(&Device::Cpu, "cpu")
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_f16_cast_edges() -> Result<()> {
    let Some(device) = backend_device_or_skip("vulkan_f16_cast_edges", TestBackend::Vulkan)? else {
        return Ok(());
    };
    check_f16_cast_matrix(&device, "vulkan")
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_f16_cast_edges() -> Result<()> {
    let Some(device) = backend_device_or_skip("wgpu_f16_cast_edges", TestBackend::Wgpu)? else {
        return Ok(());
    };
    check_f16_cast_matrix(&device, "wgpu")
}
