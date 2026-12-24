use candle_core::{DType, Device, Tensor};
use std::time::Instant;

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut m = 4096usize;
    let mut k = 1536usize;
    let mut n = 6144usize;
    let mut iters = 5usize;
    let mut check = true;
    let mut padded = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--m" => { i += 1; m = args[i].parse().unwrap(); }
            "--k" => { i += 1; k = args[i].parse().unwrap(); }
            "--n" => { i += 1; n = args[i].parse().unwrap(); }
            "--iters" => { i += 1; iters = args[i].parse().unwrap(); }
            "--no-check" => check = false,
            "--pad-m" => padded = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let dev = Device::new_vulkan(0)?;
    let a32: Vec<f32> = (0..m * k).map(|v| ((v % 977) as f32 / 977.0 - 0.5) * 0.02).collect();
    let b32: Vec<f32> = (0..n * k).map(|v| ((v % 991) as f32 / 991.0 - 0.5) * 0.02).collect();
    let a = Tensor::from_vec(a32, (m, k), &dev)?.to_dtype(DType::F16)?;
    let b = Tensor::from_vec(b32, (n, k), &dev)?.to_dtype(DType::F16)?;
    let bt = b.t()?;
    let first = a.matmul(&bt)?;
    dev.synchronize()?;
    if check {
        // Compare selected rows against CPU f32 matmul of the f16-rounded inputs.
        let ac = a.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let bc = b.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let rc = ac.matmul(&bc.t()?)?;
        let g = first.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let rows = [0usize, 1, m / 3, m / 2, m - 2, m - 1];
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        for r in rows {
            let gr = g.get(r)?;
            let cr = rc.get(r)?;
            let gv = gr.to_vec1::<f32>()?;
            let cv = cr.to_vec1::<f32>()?;
            for (g, c) in gv.iter().zip(cv.iter()) {
                let d = (g - c).abs();
                max_abs = max_abs.max(d);
                if c.abs() > 1e-4 { max_rel = max_rel.max(d / c.abs()); }
            }
        }
        println!("check shape=({m},{k},{n}) pad={padded} max_abs={max_abs:e} max_rel={max_rel:e}");
    }
    let start = Instant::now();
    let mut last = first;
    for _ in 0..iters {
        last = a.matmul(&bt)?;
    }
    dev.synchronize()?;
    let per = start.elapsed().as_secs_f64() / iters as f64;
    let gflop = 2.0 * m as f64 * k as f64 * n as f64 / 1e9;
    println!("shape=({m},{k},{n}) pad={padded} per_iter={:.4}s gflop={gflop:.2} tflops={:.3} sum={:.3}",
        per, gflop / per / 1000.0, last.flatten_all()?.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()?);
    #[cfg(feature = "vulkan")]
    if let Some((wall, rows)) = candle_core::vulkan_gpu_profile_report() {
        println!("gpu-profile wall={wall:.2}s");
        for (name, count, total_ms) in rows.iter().take(10) {
            println!("gpu-profile {name:44} {count:>7}x {total_ms:>10.2}ms");
        }
    }
    Ok(())
}
