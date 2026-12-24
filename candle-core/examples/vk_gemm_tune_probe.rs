use candle_core::{DType, Device, Tensor};
use std::time::Instant;

fn parse_usize(args: &[String], i: &mut usize, what: &str) -> usize {
    *i += 1;
    if *i >= args.len() {
        panic!("missing value for {what}");
    }
    args[*i].parse().unwrap_or_else(|_| panic!("invalid value for {what}"))
}

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dtype = "f16".to_string();
    let mut batched = false;
    let mut outer = 1usize;
    let mut heads = 12usize;
    let mut m = 4096usize;
    let mut k = 1536usize;
    let mut n = 6144usize;
    let mut iters = 3usize;
    let mut save_ref: Option<String> = None;
    let mut check_ref: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dtype" => {
                i += 1;
                dtype = args[i].clone();
            }
            "--batched" => batched = true,
            "--outer" => outer = parse_usize(&args, &mut i, "--outer"),
            "--heads" => heads = parse_usize(&args, &mut i, "--heads"),
            "--m" => m = parse_usize(&args, &mut i, "--m"),
            "--k" => k = parse_usize(&args, &mut i, "--k"),
            "--n" => n = parse_usize(&args, &mut i, "--n"),
            "--iters" => iters = parse_usize(&args, &mut i, "--iters"),
            "--save-ref" => {
                i += 1;
                save_ref = Some(args[i].clone());
            }
            "--check-ref" => {
                i += 1;
                check_ref = Some(args[i].clone());
            }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let dt = match dtype.as_str() {
        "f16" => DType::F16,
        "f32" => DType::F32,
        other => panic!("unsupported dtype {other}"),
    };
    let dev = Device::new_vulkan(0)?;
    let fill = |len: usize, phase: usize| -> Vec<f32> {
        (0..len)
            .map(|x| (((x.wrapping_add(phase) % 997) as f32) / 997.0 - 0.5) * 0.02)
            .collect()
    };
    let (a, b) = if batched {
        let a_len = outer * heads * m * k;
        let b_len = outer * heads * n * k;
        let a_shape = (outer, heads, m, k);
        // Match the backend zero-copy RHS contract: physical contiguous
        // (outer, heads, N, K), exposed as logical (outer, heads, K, N) by a
        // transpose view. Materializing physical (K, N) instead forces the
        // backend to transpose-copy B on every call whenever the virtual-BT
        // gate does not apply.
        let b_phys_shape = (outer, heads, n, k);
        let a = Tensor::from_vec(fill(a_len, 1), a_shape, &dev)?.to_dtype(dt)?;
        let b = Tensor::from_vec(fill(b_len, 17), b_phys_shape, &dev)?
            .to_dtype(dt)?
            .transpose(2, 3)?;
        (a, b)
    } else {
        let a = Tensor::from_vec(fill(m * k, 1), (m, k), &dev)?.to_dtype(dt)?;
        let b = Tensor::from_vec(fill(n * k, 17), (n, k), &dev)?.to_dtype(dt)?;
        (a, b.t()?)
    };
    let first = a.matmul(&b)?;
    dev.synchronize()?;
    // Warm clocks/queues before timing; the first call above already compiled
    // the pipeline.
    for _ in 0..3 {
        let _ = a.matmul(&b)?;
    }
    dev.synchronize()?;

    let start = Instant::now();
    let mut last = first.clone();
    for _ in 0..iters {
        last = a.matmul(&b)?;
    }
    dev.synchronize()?;
    let per = start.elapsed().as_secs_f64() / iters as f64;
    let flop = if batched {
        2.0 * outer as f64 * heads as f64 * m as f64 * k as f64 * n as f64
    } else {
        2.0 * m as f64 * k as f64 * n as f64
    };
    let _ = &last;
    println!(
        "dtype={dtype} mode={} shape=({},{},{},{}) k={} per_iter={per:.4}s gflop={:.2} tflops={:.3} tile={:?}",
        if batched { "batched" } else { "linear" },
        outer,
        heads,
        m,
        if batched { n } else { k },
        k,
        flop / 1e9,
        flop / per / 1e12,
        std::env::var("CANDLE_VK_GEMM_TILE").ok(),
    );
    let _ = &last;
    if let Some(path) = save_ref.as_ref() {
        let cpu = first.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let vals = cpu.flatten_all()?.to_vec1::<f32>()?;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, &bytes).expect("write reference");
        println!("saved-ref={path} elems={} bytes={}", vals.len(), bytes.len());
    }
    if let Some(path) = check_ref.as_ref() {
        let bytes = std::fs::read(path).expect("read reference");
        let cpu = first.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let vals = cpu.flatten_all()?.to_vec1::<f32>()?;
        if bytes.len() != vals.len() * 4 {
            panic!(
                "reference size mismatch: file bytes={} expected={}",
                bytes.len(),
                vals.len() * 4
            );
        }
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        let mut diff_count = 0usize;
        let mut bit_diff = 0usize;
        for (idx, cur) in vals.iter().enumerate() {
            let off = idx * 4;
            let old = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            let d = (*cur - old).abs();
            if d > 0.0 {
                diff_count += 1;
            }
            if cur.to_bits() != old.to_bits() {
                bit_diff += 1;
            }
            max_abs = max_abs.max(d);
            if old.abs() > 1e-4 {
                max_rel = max_rel.max(d / old.abs());
            }
        }
        if dtype == "f16" {
            println!(
                "check-ref={path} elems={} f16_bitwise_equal={} bit_diff={} diff={} max_abs={max_abs:e} max_rel={max_rel:e}",
                vals.len(),
                bit_diff == 0,
                bit_diff,
                diff_count
            );
        } else {
            println!(
                "check-ref={path} elems={} bit_diff={} diff={} max_abs={max_abs:e} max_rel={max_rel:e}",
                vals.len(),
                bit_diff,
                diff_count
            );
        }
    }

    Ok(())
}
