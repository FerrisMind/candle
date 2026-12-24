//! Temporary Vulkan binary probe: verifies the direct strided/broadcast
//! dispatch in `run_binary_named` / `run_binary_f64` / F16-BF16 min/max
//! against the contiguous materialized path, then times representative
//! broadcast workloads.
//!
//! Run with:
//!   CANDLE_VULKAN_DEVICE_NAME=570 cargo run -p candle-core --release \
//!     --features vulkan --example vk_binary_probe

use candle_core::{CpuStorage, DType, Device, Shape, Storage, Tensor};
use half::{bf16, f16};
use std::time::Instant;

fn f32_value(i: usize, salt: usize) -> f32 {
    let k = ((i * 37 + salt * 101 + 13) % 173) as f32;
    (k - 86.0) * 0.0625 + 0.0078125
}

fn cpu_tensor(dtype: DType, shape: &[usize], salt: usize) -> candle_core::Result<Tensor> {
    let shape = Shape::from(shape);
    let n = shape.elem_count();
    let cpu = match dtype {
        DType::F32 => Tensor::from_vec(
            (0..n).map(|i| f32_value(i, salt)).collect::<Vec<f32>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::F64 => Tensor::from_vec(
            (0..n)
                .map(|i| f32_value(i, salt) as f64)
                .collect::<Vec<f64>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::F16 => Tensor::from_vec(
            (0..n)
                .map(|i| f16::from_f32(f32_value(i, salt)))
                .collect::<Vec<f16>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::BF16 => Tensor::from_vec(
            (0..n)
                .map(|i| bf16::from_f32(f32_value(i, salt)))
                .collect::<Vec<bf16>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::U8 => Tensor::from_vec(
            (0..n)
                .map(|i| ((i * 37 + salt * 101 + 13) % 172 + 1) as u8)
                .collect::<Vec<u8>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::U32 => Tensor::from_vec(
            (0..n)
                .map(|i| ((i * 37 + salt * 101 + 13) % 172 + 1) as u32)
                .collect::<Vec<u32>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::I32 => Tensor::from_vec(
            (0..n)
                .map(|i| {
                    let v = ((i * 37 + salt * 101 + 13) % 172) as i32 - 86;
                    if v == 0 { 1 } else { v }
                })
                .collect::<Vec<i32>>(),
            shape,
            &Device::Cpu,
        )?,
        DType::I64 => Tensor::from_vec(
            (0..n)
                .map(|i| {
                    let v = ((i * 37 + salt * 101 + 13) % 172) as i64 - 86;
                    if v == 0 { 1 } else { v }
                })
                .collect::<Vec<i64>>(),
            shape,
            &Device::Cpu,
        )?,
        other => {
            return Err(candle_core::Error::Msg(format!(
                "probe does not support dtype {other:?}"
            )))
        }
    };
    cpu.to_device(&Device::Cpu)
}

fn base(
    dtype: DType,
    shape: &[usize],
    salt: usize,
    dev: &Device,
) -> candle_core::Result<Tensor> {
    Ok(cpu_tensor(dtype, shape, salt)?.to_device(dev)?)
}

fn raw_bytes(t: &Tensor) -> candle_core::Result<Vec<u8>> {
    let cpu = t.to_device(&Device::Cpu)?.contiguous()?;
    let count = cpu.elem_count();
    let (storage, _layout) = cpu.storage_and_layout();
    let bytes = match &*storage {
        Storage::Cpu(CpuStorage::U8(v)) => {
            assert_eq!(v.len(), count);
            v.clone()
        }
        Storage::Cpu(CpuStorage::U32(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::I32(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::I64(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::F32(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::F64(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::F16(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        }
        Storage::Cpu(CpuStorage::BF16(v)) => {
            assert_eq!(v.len(), count);
            v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        }
        _ => {
            return Err(candle_core::Error::Msg(format!(
                "probe cannot raw-copy dtype {:?}",
                cpu.dtype()
            )))
        }
    };
    Ok(bytes)
}

fn layout_cases(
    dtype: DType,
    dev: &Device,
) -> candle_core::Result<Vec<(String, Tensor, Tensor)>> {
    let mut cases: Vec<(String, Tensor, Tensor)> = Vec::new();
    let mut push = |name: &str, lhs: Tensor, rhs: Tensor| {
        cases.push((name.to_string(), lhs, rhs));
    };

    // Control: both contiguous (unchanged path).
    push(
        "contiguous_both",
        base(dtype, &[17, 13], 1, dev)?,
        base(dtype, &[17, 13], 2, dev)?,
    );

    // Both operands contiguous but with element offsets > 0xFFFF so the
    // 32-bit offsets exercise the extension words.
    push(
        "contiguous_offset_ext_both",
        base(dtype, &[301, 300], 3, dev)?.narrow(0, 240, 7)?,
        base(dtype, &[301, 300], 4, dev)?.narrow(0, 241, 7)?,
    );

    // Non-contiguous row-strided views with >0xFFFF offsets on both operands.
    let lhs_big = base(dtype, &[301, 300], 5, dev)?;
    let rhs_big = base(dtype, &[301, 300], 6, dev)?;
    push(
        "offset_ext_strided_both",
        lhs_big
            .narrow(0, 240, 7)?
            .narrow(1, 10, 23)?,
        rhs_big
            .narrow(0, 240, 7)?
            .narrow(1, 11, 23)?,
    );

    // 2D transpose.
    push(
        "transpose_both_2d",
        base(dtype, &[13, 17], 7, dev)?.transpose(0, 1)?,
        base(dtype, &[13, 17], 8, dev)?.transpose(0, 1)?,
    );
    push(
        "transpose_lhs_only_2d",
        base(dtype, &[13, 17], 9, dev)?.transpose(0, 1)?,
        base(dtype, &[17, 13], 10, dev)?,
    );
    push(
        "transpose_rhs_only_2d",
        base(dtype, &[17, 13], 11, dev)?,
        base(dtype, &[13, 17], 12, dev)?.transpose(0, 1)?,
    );
    push(
        "transpose_offset_strided",
        base(dtype, &[100, 80], 13, dev)?
            .narrow(0, 7, 19)?
            .transpose(0, 1)?,
        base(dtype, &[80, 19], 14, dev)?,
    );

    // Rank-3 distinct permutations yielding the same output shape.
    push(
        "rank3_permute_both",
        base(dtype, &[5, 7, 11], 15, dev)?.permute((2, 0, 1))?,
        base(dtype, &[7, 11, 5], 16, dev)?.permute((1, 2, 0))?,
    );

    // Rank-4 distinct permutations yielding the same output shape (5,3,6,4).
    push(
        "rank4_permute_both",
        base(dtype, &[3, 4, 5, 6], 17, dev)?.permute((2, 0, 3, 1))?,
        base(dtype, &[4, 3, 6, 5], 18, dev)?.permute((3, 1, 2, 0))?,
    );

    // Zero-stride broadcasts.
    let shape2 = Shape::from(vec![19usize, 37usize]);
    push(
        "broadcast_col_2d",
        base(dtype, &[19, 37], 19, dev)?,
        base(dtype, &[1, 37], 20, dev)?.broadcast_as(shape2.clone())?,
    );
    push(
        "broadcast_row_2d",
        base(dtype, &[19, 37], 21, dev)?,
        base(dtype, &[19, 1], 22, dev)?.broadcast_as(shape2.clone())?,
    );
    push(
        "broadcast_both_2d",
        base(dtype, &[19, 1], 23, dev)?.broadcast_as(shape2.clone())?,
        base(dtype, &[1, 37], 24, dev)?.broadcast_as(shape2.clone())?,
    );
    push(
        "broadcast_1d_lhs",
        base(dtype, &[1], 25, dev)?.broadcast_as(137usize)?,
        base(dtype, &[137], 26, dev)?,
    );
    let shape4 = Shape::from(vec![2usize, 3, 5, 7]);
    push(
        "broadcast_scalar_4d",
        base(dtype, &[2, 3, 5, 7], 27, dev)?,
        base(dtype, &[], 28, dev)?.broadcast_as(shape4.clone())?,
    );
    push(
        "broadcast_bias_4d",
        base(dtype, &[2, 3, 5, 7], 29, dev)?,
        base(dtype, &[1, 1, 5, 7], 30, dev)?.broadcast_as(shape4.clone())?,
    );

    // Zero-stride + >0xFFFF offset on RHS / LHS.
    let shape2b = Shape::from(vec![19usize, 37usize]);
    push(
        "broadcast_offset_ext_rhs",
        base(dtype, &[19, 37], 31, dev)?,
        base(dtype, &[2000, 37], 32, dev)?
            .narrow(0, 1800, 1)?
            .broadcast_as(shape2b.clone())?,
    );
    push(
        "broadcast_offset_ext_lhs",
        base(dtype, &[2000, 37], 33, dev)?
            .narrow(0, 1800, 1)?
            .broadcast_as(shape2b)?,
        base(dtype, &[19, 37], 34, dev)?,
    );

    // Rank>4 fallback (unchanged materialization path). F64 has no rank>4
    // path at all (binary_impl rejects it before compaction), and I32 has no
    // non-contiguous copy kernel, so both error on rank>4 as before.
    if dtype != DType::F64 && dtype != DType::I32 {
        push(
            "rank5_permuted",
            base(dtype, &[2, 3, 4, 5, 6], 35, dev)?.permute((0, 1, 2, 4, 3))?,
            base(dtype, &[2, 3, 4, 6, 5], 36, dev)?,
        );
    }

    Ok(cases)
}

fn apply_op(op: &str, lhs: &Tensor, rhs: &Tensor) -> candle_core::Result<Tensor> {
    match op {
        "add" => lhs.add(rhs),
        "sub" => lhs.sub(rhs),
        "mul" => lhs.mul(rhs),
        "div" => lhs.div(rhs),
        "maximum" => lhs.maximum(rhs),
        "minimum" => lhs.minimum(rhs),
        other => Err(candle_core::Error::Msg(format!("unknown op {other}"))),
    }
}

const OPS: [&str; 6] = ["add", "sub", "mul", "div", "maximum", "minimum"];
const DTYPES: [DType; 8] = [
    DType::F32,
    DType::F16,
    DType::BF16,
    DType::F64,
    DType::U8,
    DType::U32,
    DType::I32,
    DType::I64,
];

fn materialize_baseline(t: &Tensor) -> candle_core::Result<Tensor> {
    match t.force_contiguous() {
        Ok(v) => Ok(v),
        // I32 has no non-contiguous GPU copy kernel; populate a contiguous
        // Vulkan buffer through the CPU so the contiguous binary path can be
        // used as the exactness reference.
        Err(_) => {
            let cpu = t.to_device(&Device::Cpu)?.contiguous()?;
            cpu.to_device(t.device())
        }
    }
}

fn run_exactness(dev: &Device) -> candle_core::Result<()> {
    let mut total = 0usize;
    let mut failed = 0usize;
    for dtype in DTYPES {
        let cases = layout_cases(dtype, dev)?;
        // I32 has no GPU non-contiguous copy kernel, so use the CPU backend
        // (which honors layouts/offsets) as the exact reference.
        let cpu_cases = if dtype == DType::I32 {
            Some(layout_cases(dtype, &Device::Cpu)?)
        } else {
            None
        };
        if let Some(cpu_cases) = &cpu_cases {
            assert_eq!(cpu_cases.len(), cases.len());
        }
        for (case_idx, (case_name, lhs, rhs)) in cases.iter().enumerate() {
            // Old behavior: materialize both operands densely, then run the
            // contiguous binary path.
            let (lhs_c, rhs_c) = if cpu_cases.is_some() {
                (Tensor::new(0i32, &Device::Cpu)?, Tensor::new(0i32, &Device::Cpu)?)
            } else {
                (materialize_baseline(lhs)?, materialize_baseline(rhs)?)
            };
            for op in OPS {
                let direct = apply_op(op, lhs, rhs)?;
                let baseline = if let Some(cpu_cases) = &cpu_cases {
                    let (_, cpu_lhs, cpu_rhs) = &cpu_cases[case_idx];
                    apply_op(op, cpu_lhs, cpu_rhs)?
                } else {
                    apply_op(op, &lhs_c, &rhs_c)?
                };
                let got = raw_bytes(&direct)?;
                let want = raw_bytes(&baseline)?;
                if direct.shape() != baseline.shape() || got != want {
                    failed += 1;
                    let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
                    println!(
                        "FAIL dtype={dtype:?} case={case_name} op={op} shape_got={:?} shape_want={:?} first_byte_diff={first:?}",
                        direct.shape(),
                        baseline.shape()
                    );
                }
                total += 1;
            }
        }
        println!("dtype={dtype:?} cases={} ops={} done", cases.len(), OPS.len());
    }
    println!("EXACTNESS total={total} failed={failed}");
    if failed != 0 {
        return Err(candle_core::Error::Msg(format!(
            "{failed} binary probe comparisons failed"
        )));
    }
    Ok(())
}

fn time_loop<F>(iters: usize, dev: &Device, mut f: F) -> candle_core::Result<f64>
where
    F: FnMut() -> candle_core::Result<()>,
{
    f()?;
    dev.synchronize()?;
    let start = Instant::now();
    for _ in 0..iters {
        f()?;
    }
    dev.synchronize()?;
    Ok(start.elapsed().as_secs_f64() * 1e3 / iters as f64)
}

fn bench(
    label: &str,
    op: &str,
    lhs: &Tensor,
    rhs: &Tensor,
    iters: usize,
    dev: &Device,
) -> candle_core::Result<()> {
    let count = lhs.elem_count();
    let elem_bytes = lhs.dtype().size_in_bytes();
    let old_copy_bytes = count
        .saturating_mul(elem_bytes)
        .saturating_mul(2); // old path materializes both operands at output shape
    let direct_ms = time_loop(iters, dev, || {
        let out = apply_op(op, lhs, rhs)?;
        drop(out);
        Ok(())
    })?;
    let old_ms = time_loop(iters, dev, || {
        let lhs_c = lhs.force_contiguous()?;
        let rhs_c = rhs.force_contiguous()?;
        let out = apply_op(op, &lhs_c, &rhs_c)?;
        drop(out);
        Ok(())
    })?;
    let speedup = old_ms / direct_ms;
    println!(
        "BENCH {label} op={op} shape={:?} dtype={:?} iters={iters} direct_ms={direct_ms:.3} old_ms={old_ms:.3} speedup={speedup:.3} old_copy_mb={:.2}",
        lhs.shape(),
        lhs.dtype(),
        old_copy_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn run_timing(dev: &Device, iters: usize) -> candle_core::Result<()> {
    // Residual add: contiguous activation + broadcast column bias.
    {
        let lhs = base(DType::F32, &[1, 1024, 1024], 101, dev)?;
        let rhs = base(DType::F32, &[1, 1, 1024], 102, dev)?
            .broadcast_as(Shape::from(vec![1usize, 1024, 1024]))?;
        bench("residual_bias_add_1x1024x1024", "add", &lhs, &rhs, iters, dev)?;
    }
    {
        let lhs = base(DType::F32, &[1, 16, 1024, 128], 103, dev)?;
        let rhs = base(DType::F32, &[1, 1, 1, 128], 104, dev)?
            .broadcast_as(Shape::from(vec![1usize, 16, 1024, 128]))?;
        bench("residual_bias_add_1x16x1024x128", "add", &lhs, &rhs, iters, dev)?;
    }
    // Strided (transposed) LHS plus broadcast bias: both operands non-contiguous.
    {
        let lhs = base(DType::F32, &[1, 16, 128, 1024], 105, dev)?
            .transpose(2, 3)?;
        let rhs = base(DType::F32, &[1, 1, 1, 128], 106, dev)?
            .broadcast_as(Shape::from(vec![1usize, 16, 1024, 128]))?;
        bench("residual_transposed_bias_add", "add", &lhs, &rhs, iters, dev)?;
    }
    // Scores scale: scalar zero-stride broadcast.
    {
        let lhs = base(DType::F32, &[1, 8, 512, 1024], 107, dev)?;
        let rhs = base(DType::F32, &[], 108, dev)?
            .broadcast_as(Shape::from(vec![1usize, 8, 512, 1024]))?;
        bench("scores_scale_mul_1x8x512x1024", "mul", &lhs, &rhs, iters, dev)?;
    }
    // Scores bias: broadcast over query rows and heads.
    {
        let lhs = base(DType::F32, &[1, 8, 512, 1024], 109, dev)?;
        let rhs = base(DType::F32, &[1, 1, 1, 1024], 110, dev)?
            .broadcast_as(Shape::from(vec![1usize, 8, 512, 1024]))?;
        bench("scores_bias_add_1x8x512x1024", "add", &lhs, &rhs, iters, dev)?;
    }
    // F16 residual broadcast.
    {
        let lhs = base(DType::F16, &[1, 16, 1024, 128], 111, dev)?;
        let rhs = base(DType::F16, &[1, 1, 1, 128], 112, dev)?
            .broadcast_as(Shape::from(vec![1usize, 16, 1024, 128]))?;
        bench("f16_residual_bias_add_1x16x1024x128", "add", &lhs, &rhs, iters, dev)?;
    }
    // F32 residual scale (tiny scalar broadcast over activation).
    {
        let lhs = base(DType::F32, &[1, 1024, 1024], 113, dev)?;
        let rhs = base(DType::F32, &[], 114, dev)?
            .broadcast_as(Shape::from(vec![1usize, 1024, 1024]))?;
        bench("residual_scale_mul_1x1024x1024", "mul", &lhs, &rhs, iters, dev)?;
    }
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut iters = 20usize;
    let mut exact_only = false;
    let mut timing_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                iters = args[i].parse().unwrap();
            }
            "--exact-only" => exact_only = true,
            "--timing-only" => timing_only = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let dev = Device::new_vulkan(0)?;
    println!("device={dev:?}");
    if !timing_only {
        run_exactness(&dev)?;
    }
    if !exact_only {
        run_timing(&dev, iters)?;
    }
    Ok(())
}
