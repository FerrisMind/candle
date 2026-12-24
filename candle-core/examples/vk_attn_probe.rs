use candle_core::{DType, Device, Tensor};
use std::time::Instant;

fn bench(name: &str, iters: usize, q: &Tensor, kt: &Tensor) -> candle_core::Result<()> {
    let dev = q.device();
    let out = q.matmul(kt)?;
    dev.synchronize()?;
    let start = Instant::now();
    let mut last = out;
    for _ in 0..iters {
        last = q.matmul(kt)?;
    }
    dev.synchronize()?;
    let per = start.elapsed().as_secs_f64() / iters as f64;
    let qd = q.dims().to_vec();
    let kd = kt.dims().to_vec();
    let flop = 2.0 * qd[0] as f64 * qd[1] as f64 * qd[2] as f64 * kd[3] as f64;
    println!("{name} q={qd:?} kt={kd:?} per_iter={per:.4}s tflops={:.3} sum={:.3}",
        flop / per / 1e12, last.flatten_all()?.sum_all()?.to_scalar::<f32>()?);
    if let Some((wall, rows)) = candle_core::vulkan_gpu_profile_report() {
        println!("gpu-profile wall={wall:.2}s");
        for (name, count, total_ms) in rows.iter() {
            println!("gpu-profile {name:44} {count:>7}x {total_ms:>10.2}ms");
        }
    }
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut iters = 3usize;
    let mut b = 12usize;
    let mut qs = 256usize;
    let mut k = 12751usize;
    let mut kpad = 12800usize;
    let mut d = 128usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => { i += 1; iters = args[i].parse().unwrap(); }
            "--b" => { i += 1; b = args[i].parse().unwrap(); }
            "--q" => { i += 1; qs = args[i].parse().unwrap(); }
            "--k" => { i += 1; k = args[i].parse().unwrap(); }
            "--kpad" => { i += 1; kpad = args[i].parse().unwrap(); }
            "--d" => { i += 1; d = args[i].parse().unwrap(); }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let dev = Device::new_vulkan(0)?;
    let make = |shape: (usize, usize, usize, usize), scale: f32| -> candle_core::Result<Tensor> {
        let n: usize = shape.0 * shape.1 * shape.2 * shape.3;
        let v: Vec<f32> = (0..n).map(|x| ((x % 101) as f32 - 50.0) * scale).collect();
        Tensor::from_vec(v, shape, &dev)
    };
    println!("device subgroup={:?}", dev);
    let q = make((1, b, qs, d), 0.01)?;
    let kt_unaligned = make((1, b, d, k), 0.01)?;
    let kt_aligned = make((1, b, d, kpad), 0.01)?;
    bench("qk_unaligned", iters, &q, &kt_unaligned)?;
    bench("qk_aligned", iters, &q, &kt_aligned)?;
    let attn_u = make((1, b, qs, k), 0.001)?;
    let attn_a = make((1, b, qs, kpad), 0.001)?;
    let v_u = make((1, b, k, d), 0.01)?;
    let v_a = make((1, b, kpad, d), 0.01)?;
    bench("av_unaligned", iters, &attn_u, &v_u)?;
    bench("av_aligned", iters, &attn_a, &v_a)?;
    if let Some((wall, rows)) = candle_core::vulkan_gpu_profile_report() {
        println!("gpu-profile wall={wall:.2}s");
        for (name, count, total_ms) in rows.iter() {
            println!("gpu-profile {name:44} {count:>7}x {total_ms:>10.2}ms");
        }
    }
    Ok(())
}
