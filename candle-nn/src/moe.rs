// Adapted from https://github.com/guoqingbao/attention.rs/blob/main/src/moe.rs
#[cfg(feature = "cutile")]
pub mod cutile;

#[cfg(feature = "cuda")]
use candle::cuda_backend::kernels::ffi;
#[allow(unused_imports)]
use candle::quantized::{self, QTensor};
use candle::{DType, Result, Tensor};

fn moe_gemm_fallback(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    let (input_rows, size_k_input) = input.dims2()?;
    let (num_experts, size_n, size_k_weights) = weights.dims3()?;
    if size_k_input != size_k_weights {
        candle::bail!(
            "moe_gemm input/weight last dim mismatch: input={size_k_input}, weights={size_k_weights}"
        );
    }
    if topk == 0 {
        candle::bail!("moe_gemm topk must be > 0")
    }
    if sorted_token_ids.rank() != 1 || experts_ids.rank() != 1 {
        candle::bail!(
            "moe_gemm expects 1D sorted_token_ids/experts_ids, got {:?} and {:?}",
            sorted_token_ids.shape(),
            experts_ids.shape()
        );
    }
    let assignments = sorted_token_ids.dim(0)?;
    if assignments != experts_ids.dim(0)? {
        candle::bail!(
            "moe_gemm sorted_token_ids/experts_ids length mismatch: {} vs {}",
            assignments,
            experts_ids.dim(0)?
        );
    }
    if assignments % topk != 0 {
        candle::bail!("moe_gemm assignments ({assignments}) must be divisible by topk ({topk})")
    }
    let tokens = assignments / topk;

    match topk_weights {
        None if input_rows != tokens => {
            candle::bail!(
                "moe_gemm expected input rows == tokens ({tokens}) when topk_weights is None, got {input_rows}"
            )
        }
        Some(_) if input_rows != assignments => {
            candle::bail!(
                "moe_gemm expected input rows == assignments ({assignments}) when topk_weights is set, got {input_rows}"
            )
        }
        _ => {}
    }

    if let Some(topk_weights) = topk_weights {
        let topk_shape = topk_weights.dims2()?;
        if topk_shape != (tokens, topk) {
            candle::bail!(
                "moe_gemm topk_weights shape mismatch, expected ({tokens}, {topk}) got {:?}",
                topk_weights.shape()
            );
        }
    }

    let sorted_token_ids = if sorted_token_ids.dtype() == DType::U32 {
        sorted_token_ids.clone()
    } else {
        sorted_token_ids.to_dtype(DType::U32)?
    };
    let experts_ids = if experts_ids.dtype() == DType::U32 {
        experts_ids.clone()
    } else {
        experts_ids.to_dtype(DType::U32)?
    };

    if assignments == 0 {
        return Tensor::zeros((0, size_n), input.dtype(), input.device());
    }

    // Group assignments by expert and validate the expert ids on the host. This
    // replaces the previous device-side scatter + `max_all().to_scalar()`
    // reduction and the full `[assignments, n, k]` `index_select`
    // materialization: only the small `[assignments, k]` input rows are
    // gathered, and each expert's `[n, k]` weight slice is used as a view in a
    // per-expert matmul.
    //
    // Residual tradeoff (A23): `to_vec1` below is still one small device->host
    // readback (and queue sync) per call on GPU devices, required for host-side
    // expert grouping on this fallback path. Candle has no shape-preserving
    // device-side filter/group op usable here, so eliminating this readback
    // would require a new backend grouping kernel (out of scope for this file).
    // The `[assignments, n, k]` weight materialization and the `max_all` scalar
    // sync are gone; this readback is the accepted residual cost.
    let experts_host = experts_ids.to_vec1::<u32>()?;
    let max_expert_id = experts_host.iter().copied().max().unwrap_or(0) as usize;
    if max_expert_id >= num_experts {
        candle::bail!("moe_gemm expert id {max_expert_id} out of range for {num_experts} experts");
    }

    let rows = match topk_weights {
        None => input
            .unsqueeze(1)?
            .repeat((1, topk, 1))?
            .reshape((assignments, size_k_input))?,
        Some(_) => input.clone(),
    };
    // Rows in sorted assignment order: sorted_token_ids[j] is the original
    // assignment position of sorted entry j.
    let rows_sorted = rows.index_select(&sorted_token_ids, 0)?;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < assignments {
        let expert = experts_host[start] as usize;
        let mut end = start + 1;
        while end < assignments && experts_host[end] as usize == expert {
            end += 1;
        }
        let len = end - start;
        let weight = weights.narrow(0, expert, 1)?.squeeze(0)?;
        let x = rows_sorted.narrow(0, start, len)?;
        let out_e = x.matmul(&weight.transpose(0, 1)?)?;
        chunks.push(out_e);
        start = end;
    }
    let out_sorted = Tensor::cat(&chunks, 0)?;
    // Undo the sort: inv[sorted_token_ids[j]] = j, so out[i] =
    // out_sorted[inv[i]] restores the original assignment order.
    let inv = Tensor::zeros((assignments,), DType::U32, input.device())?;
    let sorted_positions = Tensor::from_vec(
        (0..assignments as u32).collect::<Vec<_>>(),
        (assignments,),
        input.device(),
    )?;
    inv.scatter_set(&sorted_token_ids, &sorted_positions, 0)?;
    let mut out = out_sorted.index_select(&inv, 0)?;
    if let Some(topk_weights) = topk_weights {
        let gating = topk_weights
            .reshape((assignments, 1))?
            .to_dtype(out.dtype())?;
        out = out.broadcast_mul(&gating)?;
    }
    if out.dims2()? != (assignments, size_n) {
        candle::bail!(
            "moe_gemm fallback produced unexpected output shape {:?}, expected ({assignments}, {size_n})",
            out.shape()
        );
    }
    Ok(out)
}

// GPU (Vulkan/Wgpu): dequantize ONLY the routed experts, keeping the per-layer
// QTensor weights quantized on-device. This is the memory-efficient equivalent
// of the CUDA `moe_gemm_gguf[_prefill]` kernel. The dense fallback (used by
// cpu/metal and any non-gpu device) fully dequantizes [num_experts, n, k] every
// forward, which on a 9.75GB 12GB-card MoE pushes prefill past the VRAM budget
// even with an otherwise-recycling allocator (verified: peak, not accumulation,
// because the pool recycles with deferred/pending empty yet OOMs). The body is
// device-generic: `QTensor::indexed_moe_forward` dispatches internally to the
// backend-specific fused kernel (VegaQuant / wgpu `quantized_indexed_moe_f32`),
// so this single function serves both the vulkan and wgpu devices. Gating on
// `feature = "wgpu"`/`"vulkan"` keeps the branch out of cpu/cuda/metal builds.
#[cfg(any(feature = "vulkan", feature = "wgpu"))]
#[allow(clippy::too_many_arguments)]
fn moe_gemm_gguf_fused(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    if topk == 0 {
        candle::bail!("moe_gemm_gguf_fused topk must be > 0")
    }
    let (_num_experts, size_n, _size_k) = weights.shape().dims3()?;
    let assignments = sorted_token_ids.dim(0)?;
    if assignments != experts_ids.dim(0)? {
        candle::bail!(
            "moe_gemm_gguf_fused id length mismatch: {} vs {}",
            assignments,
            experts_ids.dim(0)?
        );
    }
    if assignments % topk != 0 {
        candle::bail!(
            "moe_gemm_gguf_fused assignments ({assignments}) must be divisible by topk ({topk})"
        )
    }
    let batch = assignments / topk;

    // Reconstruct the token-aligned [batch, topk] expert-id matrix in ORIGINAL
    // token-major order. `sorted_token_ids`/`experts_ids` are the sorted form
    // (permutation pairs); `indexed_moe_forward` consumes ids aligned with the
    // input rows, so scatter the sort's inverse (matching moe_gemm_fallback).
    let sorted_token_ids = if sorted_token_ids.dtype() == DType::U32 {
        sorted_token_ids.clone()
    } else {
        sorted_token_ids.to_dtype(DType::U32)?
    };
    let experts_ids = if experts_ids.dtype() == DType::U32 {
        experts_ids.clone()
    } else {
        experts_ids.to_dtype(DType::U32)?
    };
    let pos_to_expert = Tensor::zeros((assignments,), DType::U32, input.device())?;
    pos_to_expert.scatter_set(&sorted_token_ids, &experts_ids, 0)?;
    // Match the CUDA path: do not reduce/read back the ids on the host here.
    // A device->host scalar read forces a queue sync per layer (which kills
    // batching). Id bounds are NOT checked here: the Vulkan/WGPU fused kernels
    // do not bounds-check expert ids, so bounds must be validated downstream by
    // `quantized/mod.rs` (`indexed_moe_forward_quantized_gpu`) before the ids
    // reach the fused kernel. Do not drop that downstream validation.
    let ids = pos_to_expert.reshape((batch, topk))?;

    // Fused quantized indexed-MoE: keeps weights quantized and dequantizes only
    // the routed experts on-device, so no [num_experts, n, k] buffer is
    // materialized (the transient that OOM'd the dense fallback).
    let x = input.to_dtype(DType::F32)?;
    let mut out = weights.indexed_moe_forward(&x, &ids)?;

    if let Some(topk_weights) = topk_weights {
        let gating = topk_weights.to_dtype(DType::F32)?.unsqueeze(2)?;
        out = out.broadcast_mul(&gating)?;
    }
    if out.rank() != 3 || out.shape() != &candle::Shape::from((batch, topk, size_n)) {
        candle::bail!(
            "moe_gemm_gguf_fused produced unexpected output shape {:?}, expected ({batch}, {topk}, {size_n})",
            out.shape()
        );
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn moe_gemm_gguf_fallback(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: DType,
) -> Result<Tensor> {
    #[cfg(any(feature = "vulkan", feature = "wgpu"))]
    {
        // Route GPU devices (Vulkan/Wgpu) through the fused, memory-efficient
        // selected-expert path. cpu/metal (and any other device) keep the dense
        // fallback below.
        if input.device().is_vulkan() || input.device().is_wgpu() {
            return moe_gemm_gguf_fused(
                input,
                weights,
                topk_weights,
                sorted_token_ids,
                experts_ids,
                topk,
            );
        }
    }
    let deq_weights = if is_prefill && matches!(dtype, DType::F16 | DType::BF16) {
        weights.dequantize_f16(input.device())?
    } else {
        weights.dequantize(input.device())?
    };
    let input = if input.dtype() == deq_weights.dtype() {
        input.clone()
    } else {
        input.to_dtype(deq_weights.dtype())?
    };
    moe_gemm_fallback(
        &input,
        &deq_weights,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        topk,
    )
}

#[cfg(feature = "cuda")]
pub fn moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use half::{bf16, f16};

    if !input.device().is_cuda() {
        return moe_gemm_fallback(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
        );
    }

    fn cuda_fwd<
        T: candle::cuda_backend::CudaDType + candle::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        input: &Tensor,
        weights: &Tensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        is_prefill: bool,
    ) -> Result<Tensor> {
        let (mut size_m, size_k1) = input.dims2()?;
        if topk_weights.is_none() {
            size_m *= topk;
        }
        let (num_experts, size_n, size_k) = weights.dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k1,
            size_k
        );
        let dev = input.device().as_cuda_device()?;
        let data_type = match input.dtype() {
            DType::F16 => 0,
            DType::BF16 => 1,
            _ => {
                candle::bail!("moe_gemm_wmma only accepts f16/bf16 inputs")
            }
        };

        let (input, _) = input.storage_and_layout();
        let input = match &*input {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("input must be a cuda tensor"),
        };

        let (weights, _) = weights.storage_and_layout();
        let weights = match &*weights {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("weight must be a cuda tensor"),
        };

        let (sorted_token_ids, _) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };

        let (experts_ids, _) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, _) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            let weights_ptr = topk_weights.device_ptr(topk_weights.stream()).0 as *const f32;
            weights_ptr
        } else {
            std::ptr::null()
        };

        let output = unsafe { dev.alloc::<T>(size_m * size_n) }?;
        let expert_counts = unsafe { dev.alloc::<u32>(num_experts) }?;
        let expert_offsets = unsafe { dev.alloc::<u32>(num_experts + 1) }?;

        let stream = dev.cuda_stream().cu_stream() as i64;
        use core::ffi::c_void;

        unsafe {
            ffi::moe_gemm_wmma(
                input.device_ptr(input.stream()).0 as *const c_void, // [size_m, size_k]
                weights.device_ptr(weights.stream()).0 as *const c_void, // [num_experts, size_n, size_k]
                sorted_token_ids.device_ptr(sorted_token_ids.stream()).0 as *const i32,
                experts_ids.device_ptr(experts_ids.stream()).0 as *const i32,
                topk_weights_ptr,
                output.device_ptr(output.stream()).0 as *mut c_void, // [size_m, size_n]
                expert_counts.device_ptr(expert_counts.stream()).0 as *mut i32, // pre-allocated buffer [num_experts]
                expert_offsets.device_ptr(expert_offsets.stream()).0 as *mut i32, // pre-allocated buffer [num_experts + 1]
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                data_type as i32, // 0=float16, 1=bf16 (for input/output)
                is_prefill,
                stream,
            );
        }

        use candle::op::BackpropOp;
        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from_storage(
            candle::Storage::Cuda(output),
            (size_m, size_n),
            BackpropOp::none(),
            false,
        );

        Ok(output)
    }

    match input.dtype() {
        DType::F16 => cuda_fwd::<f16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        DType::BF16 => cuda_fwd::<bf16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        _ => {
            candle::bail!("moe_gemm only accepts f16/bf16 inputs")
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub fn moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    _is_prefill: bool,
) -> Result<Tensor> {
    moe_gemm_fallback(
        input,
        weights,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        topk,
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_gguf(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: candle::DType,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle::quantized::GgmlDType;
    use half::{bf16, f16};

    if !input.device().is_cuda() {
        return moe_gemm_gguf_fallback(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
            dtype,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn cuda_fwd(
        input: &Tensor,
        weights: &QTensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        is_prefill: bool,
        dtype: DType,
    ) -> Result<Tensor> {
        let (mut size_m, size_k) = input.dims2()?;
        if topk_weights.is_none() {
            size_m *= topk;
        }
        let (num_experts, size_n, size_k1) = weights.shape().dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k,
            size_k1,
        );
        let dev = input.device().as_cuda_device()?;

        // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5
        let gguf_dtype = match weights.dtype() {
            GgmlDType::Q8_0 => 0,
            GgmlDType::Q4K => 1,
            GgmlDType::Q2K => 2,
            GgmlDType::Q3K => 3,
            GgmlDType::Q5K => 4,
            GgmlDType::Q6K => 5,
            _ => {
                candle::bail!(
                    "moe_gemm_gguf `ISQ` only accept q2k, q3k, q4k, q5k, q6k or q8_0 weights!"
                )
            }
        };

        let weight_ptr = weights.device_ptr()?;

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, _) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            let w_ptr = topk_weights.device_ptr(topk_weights.stream()).0 as *const f32;
            w_ptr
        } else {
            std::ptr::null()
        };

        let (sorted_token_ids, _) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };
        let (experts_ids, _) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };

        let output = unsafe { dev.alloc::<f32>(size_m * size_n) }?;
        let stream = dev.cuda_stream().cu_stream() as i64;
        use candle::op::BackpropOp;
        use core::ffi::c_void;

        assert!(size_k % 8 == 0, "size_k must divisible by 8");
        unsafe {
            if is_prefill {
                let input = input.to_dtype(dtype)?;
                let (input, _) = input.storage_and_layout();
                let (input_ptr, input_dtype) = match &*input {
                    candle::Storage::Cuda(c) => {
                        if dtype == DType::F16 {
                            let c = c.as_cuda_slice::<f16>()?;
                            (c.device_ptr(c.stream()).0 as *const c_void, 0)
                        } else {
                            let c = c.as_cuda_slice::<bf16>()?;
                            (c.device_ptr(c.stream()).0 as *const c_void, 1)
                        }
                    }
                    _ => candle::bail!("input must be a cuda tensor"),
                };
                ffi::moe_gemm_gguf_prefill(
                    input_ptr,  // [size_m or size_m/topk, size_k]
                    weight_ptr, // [num_experts, size_n, size_k]
                    sorted_token_ids.device_ptr(sorted_token_ids.stream()).0 as *const i32,
                    experts_ids.device_ptr(experts_ids.stream()).0 as *const i32,
                    topk_weights_ptr,
                    output.device_ptr(output.stream()).0 as *mut c_void, // [size_m, size_n]
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    input_dtype,
                    gguf_dtype as i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5 (for weight)
                    stream,
                );
            } else {
                let (input, _) = input.storage_and_layout();
                let input = match &*input {
                    candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                    _ => candle::bail!("input must be a cuda tensor"),
                };

                ffi::moe_gemm_gguf(
                    input.device_ptr(input.stream()).0 as *const f32, // [size_m or size_m/topk, size_k]
                    weight_ptr as *const c_void, // [num_experts, size_n, size_k]
                    sorted_token_ids.device_ptr(sorted_token_ids.stream()).0 as *const i32,
                    experts_ids.device_ptr(experts_ids.stream()).0 as *const i32,
                    topk_weights_ptr,
                    output.device_ptr(output.stream()).0 as *mut c_void, // [size_m, size_n]
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    gguf_dtype as i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5 (for weight)
                    stream,
                );
            }
        }

        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from_storage(
            candle::Storage::Cuda(output),
            (size_m, size_n),
            BackpropOp::none(),
            false,
        );

        Ok(output)
    }

    match input.dtype() {
        DType::F32 => cuda_fwd(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
            dtype,
        ),
        _ => {
            candle::bail!("moe_gemm_gguf only accepts f32 inputs")
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_gguf(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: candle::DType,
) -> Result<Tensor> {
    moe_gemm_gguf_fallback(
        input,
        weights,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        topk,
        is_prefill,
        dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    #[test]
    fn moe_gemm_fallback_empty_assignments() -> Result<()> {
        let dev = &Device::Cpu;
        let input = Tensor::zeros((0, 4), DType::F32, dev)?;
        let weights = Tensor::zeros((2, 3, 4), DType::F32, dev)?;
        let sorted_token_ids = Tensor::from_vec(Vec::<u32>::new(), (0,), dev)?;
        let experts_ids = Tensor::from_vec(Vec::<u32>::new(), (0,), dev)?;
        let out = moe_gemm(
            &input,
            &weights,
            &None,
            &sorted_token_ids,
            &experts_ids,
            1,
            false,
        )?;
        assert_eq!(out.dims2()?, (0, 3));
        Ok(())
    }

    #[test]
    fn moe_gemm_fallback_topk1() -> Result<()> {
        let dev = &Device::Cpu;
        let input = Tensor::new(&[[1f32, 2., 3., 4.], [5., 6., 7., 8.]], dev)?;
        let weights = Tensor::new(
            &[
                [[1f32, 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
                [[0f32, 0., 0., 1.], [1., 1., 0., 0.], [0., 1., 1., 0.]],
            ],
            dev,
        )?;
        let topk_ids = Tensor::new(&[[1u32], [0u32]], dev)?;
        let (expert_ids, sorted_token_ids) = topk_ids.flatten_all()?.sort_last_dim(true)?;
        let out = moe_gemm(
            &input,
            &weights,
            &None,
            &sorted_token_ids,
            &expert_ids,
            1,
            false,
        )?;
        assert_eq!(out.dims2()?, (2, 3));
        assert_eq!(
            out.to_vec2::<f32>()?,
            vec![vec![4.0, 3.0, 5.0], vec![5.0, 6.0, 7.0]]
        );
        Ok(())
    }

    #[test]
    fn moe_gemm_fallback_out_of_range_expert_id() -> Result<()> {
        let dev = &Device::Cpu;
        let input = Tensor::new(&[[1f32, 2., 3., 4.], [5., 6., 7., 8.]], dev)?;
        let weights = Tensor::zeros((2, 3, 4), DType::F32, dev)?;
        let sorted_token_ids = Tensor::new(&[0u32, 1u32], dev)?;
        let experts_ids = Tensor::new(&[0u32, 5u32], dev)?;
        let res = moe_gemm(
            &input,
            &weights,
            &None,
            &sorted_token_ids,
            &experts_ids,
            1,
            false,
        );
        match res {
            Ok(_) => panic!("expected out-of-range expert id error"),
            Err(err) => {
                let msg = err.to_string();
                assert!(msg.contains("out of range"), "unexpected error: {msg}");
            }
        }
        Ok(())
    }
}
