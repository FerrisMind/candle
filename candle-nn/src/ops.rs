//! Tensor ops.
//!

#[cfg(any(feature = "wgpu", feature = "vulkan"))]
use candle::backend::BackendStorage;
use candle::{CpuStorage, DType, Layout, Module, Result, Shape, Tensor, D};
use rayon::prelude::*;

/// Applies the softmax function to the input tensor, rescaling the element so that elements on
/// a slice of fixed index on dimension `dim` are between 0 and 1 and sum to 1.
///
/// ```rust
/// use candle::{Tensor, Device, test_utils::to_vec2_round};
/// let a = Tensor::new(&[[0f32, 1., 0., 1.], [-2., 2., 3., -3.]], &Device::Cpu)?;
/// let a = candle_nn::ops::softmax(&a, 1)?;
/// assert_eq!(
///     to_vec2_round(&a, 4)?,
///     &[
///         [0.1345, 0.3655, 0.1345, 0.3655],
///         [0.0049, 0.2671, 0.7262, 0.0018]
///     ]);
/// # Ok::<(), candle::Error>(())
/// ```
pub fn softmax<D: candle::shape::Dim>(xs: &Tensor, dim: D) -> Result<Tensor> {
    let dim = dim.to_index(xs.shape(), "softmax")?;
    let max = xs.max_keepdim(dim)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(dim)?;
    num.broadcast_div(&den)
}

pub fn log_softmax<D: candle::shape::Dim>(xs: &Tensor, d: D) -> Result<Tensor> {
    let d = d.to_index(xs.shape(), "log-softmax")?;
    let max = xs.max_keepdim(d)?;
    let diff = xs.broadcast_sub(&max)?;
    let sum_exp = diff.exp()?.sum_keepdim(d)?;
    let log_sm = diff.broadcast_sub(&sum_exp.log()?)?;
    Ok(log_sm)
}

pub fn silu(xs: &Tensor) -> Result<Tensor> {
    xs.silu()
}

pub fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.chunk(2, D::Minus1)?;
    &xs[0].silu()? * &xs[1]
}

struct Sigmoid;

impl candle::CustomOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "sigmoid"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        fn fwd<T: num_traits::Float>(v: T) -> T {
            (v.neg().exp() + T::one()).recip()
        }

        // FIXME: using `candle::map_dtype` causes compilation errors.
        let storage = match storage {
            CpuStorage::BF16(slice) => {
                CpuStorage::BF16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F16(slice) => {
                CpuStorage::F16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F32(slice) => {
                CpuStorage::F32(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F64(slice) => {
                CpuStorage::F64(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            _ => Err(candle::Error::UnsupportedDTypeForOp(
                storage.dtype(),
                self.name(),
            ))?,
        };
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
        };
        use candle::cuda_backend::SlicePtrOrNull;
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let shape = layout.shape();
                let dims = shape.dims();
                let el_count = shape.elem_count();
                let cfg = LaunchConfig::for_num_elems(el_count as u32);
                let ds = SlicePtrOrNull::params_from_layout(dev, layout)?;
                let src = &src.slice(layout.start_offset()..);
                let func = dev.get_or_load_func(&kernel_name::<T>("usigmoid"), &kernels::UNARY)?;
                // SAFETY: Set later by running the kernel.
                let out = unsafe { dev.alloc::<T>(el_count)? };

                let mut builder = func.builder();
                candle::builder_arg!(builder, el_count, dims.len());
                ds.builder_arg(&mut builder);
                builder.arg(src);
                builder.arg(&out);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(out)
            }
        }

        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::MetalError;
        let device = storage.device();
        let dtype = storage.dtype();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("sigmoid")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("sigmoid");
        let src = candle_metal_kernels::BufferOffset {
            buffer: storage.buffer(),
            offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
        };

        if layout.is_contiguous() {
            use candle_metal_kernels::unary::contiguous;
            let kernel_name = match dtype {
                DType::F16 => contiguous::sigmoid::HALF,
                DType::F32 => contiguous::sigmoid::FLOAT,
                DType::BF16 => contiguous::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal contiguous unary sigmoid {dtype:?} not implemented")
                }
            };
            candle_metal_kernels::call_unary_contiguous(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use candle_metal_kernels::unary::strided;
            let kernel_name = match dtype {
                DType::F16 => strided::sigmoid::HALF,
                DType::F32 => strided::sigmoid::FLOAT,
                DType::BF16 => strided::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal strided unary sigmoid {dtype:?} not implemented")
                }
            };
            let dst = candle_metal_kernels::BufferOffset::zero_offset(&buffer);
            candle_metal_kernels::call_unary_strided(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        let new_storage = candle::MetalStorage::new(buffer, device.clone(), el_count, dtype);
        Ok((new_storage, layout.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        storage: &candle::WgpuStorage,
        layout: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let storage = storage.sigmoid(layout)?;
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        storage: &candle::VulkanStorage,
        layout: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = storage.sigmoid(layout)?;
        Ok((storage, layout.shape().clone()))
    }

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        // d/dx sigmoid(x) = (1 - sigmoid(x)) * sigmoid(x)
        let d_dx_sigmoid = res.ones_like()?.sub(res)?.mul(res)?;
        Ok(Some(grad_res.mul(&d_dx_sigmoid)?))
    }
}

pub fn sigmoid(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1(Sigmoid)
}

pub fn hard_sigmoid(xs: &Tensor) -> Result<Tensor> {
    // TODO: Should we have a specialized op for this?
    ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    xs * (1.0 + xs.exp()?)?.log()?.tanh()
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = xs.zeros_like()?;
    xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
}

pub fn selu(xs: &Tensor, alpha: f32, gamma: f32) -> Result<Tensor> {
    let is_pos = xs.gt(0f32)?;
    let alpha_t = Tensor::full(alpha, xs.dims(), xs.device())?;
    let neg = xs.exp()?.mul(&alpha_t)?.sub(&alpha_t)?;
    let selu = is_pos.where_cond(xs, &neg)?;
    let gamma_t = Tensor::full(gamma, xs.dims(), xs.device())?;
    selu.broadcast_mul(&gamma_t)
}

pub fn dropout(xs: &Tensor, drop_p: f32) -> Result<Tensor> {
    // This implementation is inefficient as it stores the full mask for the backward pass.
    // Instead we could just store the seed and have a specialized kernel that would both
    // generate the random mask and apply it.
    // Another easier optimization would be to be able to generate boolean mask using just a bit of
    // entropy per element rather than generating a full float per element.
    if !(0. ..1.).contains(&drop_p) {
        candle::bail!("dropout probability has to be in [0, 1), got {drop_p}")
    }
    let rand = Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?;
    let scale = 1.0 / (1.0 - drop_p as f64);
    let drop_p = Tensor::new(drop_p, xs.device())?.broadcast_as(xs.shape())?;
    let mask = (rand.ge(&drop_p)?.to_dtype(xs.dtype())? * scale)?;
    xs * mask
}

#[derive(Clone, Debug)]
pub struct Dropout {
    drop_p: f32,
}

impl Dropout {
    pub fn new(drop_p: f32) -> Dropout {
        Self { drop_p }
    }

    pub fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        if train {
            dropout(xs, self.drop_p)
        } else {
            Ok(xs.clone())
        }
    }
}

impl candle::ModuleT for Dropout {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        self.forward(xs, train)
    }
}

struct SoftmaxLastDim;

impl candle::CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "softmax-last-dim"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        fn softmax<T: candle::WithDType + num_traits::Float>(
            src: &[T],
            layout: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut max = T::neg_infinity();
                    unsafe { T::vec_reduce_max(src.as_ptr(), &mut max, dim_m1) };
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        *d = (*s - max).exp();
                    }
                    let mut sum_exp = T::zero();
                    unsafe { T::vec_reduce_sum(dst.as_ptr(), &mut sum_exp, dim_m1) };
                    for d in dst.iter_mut() {
                        *d /= sum_exp
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        match storage {
            CpuStorage::BF16(slice) => softmax::<half::bf16>(slice, layout),
            CpuStorage::F16(slice) => softmax::<half::f16>(slice, layout),
            CpuStorage::F32(slice) => softmax::<f32>(slice, layout),
            CpuStorage::F64(slice) => softmax::<f64>(slice, layout),
            _ => candle::bail!("unsupported dtype for softmax {:?}", storage),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (1, 32, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("softmax"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                candle::builder_arg!(builder, n_cols as i32);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax");
        let kernels = device.kernels();
        let name = match storage.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => candle::bail!("softmax-last-dim is not implemented for {dtype:?}"),
        };

        let n = layout.stride().len();
        if !(layout.is_contiguous() && layout.stride()[n - 1] == 1) {
            candle::bail!("Non contiguous softmax-last-dim is not implemented");
        }

        let last_dim = layout.dims()[layout.shape().rank() - 1];
        let elem_count = layout.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, storage.dtype())
            .with_label("softmax")
            .build()?;
        candle_metal_kernels::call_last_softmax(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage =
            candle::MetalStorage::new(output, device.clone(), elem_count, storage.dtype());
        Ok((newstorage, layout.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        storage: &candle::WgpuStorage,
        layout: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let storage = storage.softmax_last_dim(layout)?;
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        storage: &candle::VulkanStorage,
        layout: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = storage.softmax_last_dim(layout)?;
        Ok((storage, layout.shape().clone()))
    }
}

pub fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1_no_bwd(&SoftmaxLastDim)
}

#[derive(Debug, Clone)]
struct SoftmaxLastDimScaled {
    scale: f32,
}

impl candle::CustomOp1 for SoftmaxLastDimScaled {
    fn name(&self) -> &'static str {
        "softmax-last-dim-scaled"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        candle::bail!("softmax-last-dim-scaled is only implemented for Vulkan and WGPU")
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        storage: &candle::WgpuStorage,
        layout: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let storage = storage.softmax_last_dim_scaled(layout, self.scale)?;
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        storage: &candle::VulkanStorage,
        layout: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = storage.softmax_last_dim_scaled(layout, self.scale)?;
        Ok((storage, layout.shape().clone()))
    }
}

/// Softmax over the last dimension with `xs * scale` folded into the kernel.
///
/// On Vulkan and WGPU with an F32 input this runs one scaled-softmax pass
/// instead of an explicit `affine(scale, 0.0)` pass plus softmax; the multiply
/// is applied in the same place as the separate affine (one f32 multiply before
/// max/exp) so accuracy is unchanged. Other dtypes and backends keep the
/// explicit affine + softmax sequence, preserving intermediate-dtype rounding
/// and not mutating the input tensor.
pub fn softmax_last_dim_scaled(xs: &Tensor, scale: f64) -> Result<Tensor> {
    if (xs.device().is_vulkan() || xs.device().is_wgpu()) && xs.dtype() == DType::F32 {
        xs.apply_op1_no_bwd(&SoftmaxLastDimScaled {
            scale: scale as f32,
        })
    } else {
        softmax_last_dim(&xs.affine(scale, 0.0)?)
    }
}

#[cfg(feature = "vulkan")]
#[derive(Debug, Clone)]
struct SoftmaxLastDimInplace;

#[cfg(feature = "vulkan")]
impl candle::CustomOp1 for SoftmaxLastDimInplace {
    fn name(&self) -> &'static str {
        "softmax-last-dim-inplace"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        candle::bail!("softmax-last-dim-inplace is only implemented for Vulkan")
    }

    fn vulkan_fwd(
        &self,
        storage: &candle::VulkanStorage,
        layout: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = storage.softmax_last_dim_scaled_inplace(layout, 1.0)?;
        let shape = layout.shape().clone();
        Ok((storage, shape))
    }
}

/// In-place softmax over the last dimension on Vulkan F32 tensors.
///
/// Consumes `xs` so callers cannot observe the overwritten input. Uses the
/// alias-safe base `soft_max_f32` path only for full contiguous buffers with
/// `last_dim > 3072`; every other case falls back to the out-of-place op with
/// identical arithmetic.
pub fn softmax_last_dim_inplace(xs: Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    {
        if xs.device().is_vulkan()
            && xs.dtype() == DType::F32
            && xs.is_contiguous()
            && xs.layout().start_offset() == 0
            && xs.dims().last().copied().unwrap_or(0) > 3072
            && xs.elem_count() > 0
        {
            return xs.apply_op1_no_bwd(&SoftmaxLastDimInplace);
        }
    }
    softmax_last_dim(&xs)
}

#[derive(Debug, Clone)]
struct RmsNorm {
    eps: f32,
}

impl candle::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: candle::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => candle::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let n_rows = el_count / dim_m1;
            let mut dst = vec![T::zero(); el_count];

            fn rms_row<
                T: candle::WithDType
                    + num_traits::Float
                    + num_traits::AsPrimitive<f32>
                    + num_traits::FromPrimitive,
            >(
                src: &[T],
                alpha: &[T],
                n: usize,
                eps: f32,
                dst: &mut [T],
            ) {
                let sum2 = src
                    .iter()
                    .map(|&v| {
                        let v = v.as_();
                        v * v
                    })
                    .sum::<f32>();
                let m = (sum2 / n as f32 + eps).sqrt();
                let m = T::from_f32(m).unwrap_or_else(T::nan);
                for ((d, s), alpha) in dst.iter_mut().zip(src.iter()).zip(alpha) {
                    *d = *s / m * *alpha
                }
            }

            if n_rows <= 32 {
                let n = dim_m1;
                for row in 0..n_rows {
                    let src = &src[row * n..(row + 1) * n];
                    let dst = &mut dst[row * n..(row + 1) * n];
                    rms_row(src, alpha, n, eps, dst);
                }
            } else {
                src.par_chunks(dim_m1)
                    .zip(dst.par_chunks_mut(dim_m1))
                    .for_each(|(src, dst)| {
                        let n = src.len();
                        rms_row(src, alpha, n, eps, dst);
                    });
            }
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2) {
            (C::BF16(s1), C::BF16(s2)) => inner::<half::bf16>(s1, l1, s2, l2, eps),
            (C::F16(s1), C::F16(s2)) => inner::<half::f16>(s1, l1, s2, l2, eps),
            (C::F32(s1), C::F32(s2)) => inner::<f32>(s1, l1, s2, l2, eps),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map2, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("rmsnorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rmsnorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => candle::bail!("rmsnorm is not implemented for {dt1:?} {dt2:?}"),
        };

        if !(l1.is_contiguous() && l2.is_contiguous()) {
            candle::bail!("Non contiguous rmsnorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("rmsnorm")
            .build()?;
        candle_metal_kernels::call_rms_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        s1: &candle::WgpuStorage,
        l1: &Layout,
        s2: &candle::WgpuStorage,
        l2: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let storage = s1.rms_norm(l1, s2, l2, self.eps)?;
        Ok((storage, l1.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &candle::VulkanStorage,
        l1: &Layout,
        s2: &candle::VulkanStorage,
        l2: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = s1.rms_norm(l1, s2, l2, self.eps)?;
        Ok((storage, l1.shape().clone()))
    }
}

pub fn rms_norm_slow(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed.to_dtype(x_dtype)?.broadcast_mul(alpha)
}

pub fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    if hidden_size_xs != hidden_size_alpha {
        candle::bail!(
            "shape mismatch in rms-norm {:?} {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    xs.apply_op2_no_bwd(alpha, &RmsNorm { eps })
}

#[derive(Debug, Clone)]
struct LayerNorm {
    eps: f32,
}

impl candle::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: candle::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            beta: &[T],
            beta_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => candle::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let beta = match beta_layout.contiguous_offsets() {
                None => candle::bail!("beta has to be contiguous"),
                Some((o1, o2)) => &beta[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut sum = 0f32;
                    let mut sum2 = 0f32;
                    for v in src {
                        let v = v.as_();
                        sum += v;
                        sum2 += v * v;
                    }
                    let mean = sum / dim_m1 as f32;
                    let var = sum2 / dim_m1 as f32 - mean * mean;
                    let inv_std = (var + eps).sqrt().recip();
                    for ((d, s), (alpha, beta)) in
                        dst.iter_mut().zip(src.iter()).zip(alpha.iter().zip(beta))
                    {
                        let alpha = alpha.as_();
                        let beta = beta.as_();
                        let d_ = (s.as_() - mean) * inv_std * alpha + beta;
                        *d = T::from_f32(d_).unwrap_or_else(T::nan);
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2, s3) {
            (C::BF16(s1), C::BF16(s2), C::BF16(s3)) => {
                inner::<half::bf16>(s1, l1, s2, l2, s3, l3, eps)
            }
            (C::F16(s1), C::F16(s2), C::F16(s3)) => inner::<half::f16>(s1, l1, s2, l2, s3, l3, eps),
            (C::F32(s1), C::F32(s2), C::F32(s3)) => inner::<f32>(s1, l1, s2, l2, s3, l3, eps),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map3, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map3 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                beta: &CudaSlice<T>,
                beta_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let beta = match beta_layout.contiguous_offsets() {
                    None => candle::bail!("beta has to be contiguous"),
                    Some((o1, o2)) => beta.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                builder.arg(&beta);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, &s3.slice, l3, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("layernorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype(), s3.dtype()) {
            (DType::F32, DType::F32, DType::F32) => "layernorm_f32",
            (DType::F16, DType::F16, DType::F16) => "layernorm_f16",
            (DType::BF16, DType::BF16, DType::BF16) => "layernorm_bf16",
            (dt1, dt2, dt3) => {
                candle::bail!("layernorm is not implemented for {dt1:?} {dt2:?} {dt3:?}")
            }
        };

        if !(l1.is_contiguous() && l2.is_contiguous() && l3.is_contiguous()) {
            candle::bail!("Non contiguous layernorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("layernorm")
            .build()?;
        candle_metal_kernels::call_layer_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            s3.buffer(),
            l3.start_offset() * s3.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        s1: &candle::WgpuStorage,
        l1: &Layout,
        s2: &candle::WgpuStorage,
        l2: &Layout,
        s3: &candle::WgpuStorage,
        l3: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let storage = s1.layer_norm(l1, s2, l2, s3, l3, self.eps)?;
        Ok((storage, l1.shape().clone()))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        s1: &candle::VulkanStorage,
        l1: &Layout,
        s2: &candle::VulkanStorage,
        l2: &Layout,
        s3: &candle::VulkanStorage,
        l3: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let storage = s1.layer_norm(l1, s2, l2, s3, l3, self.eps)?;
        Ok((storage, l1.shape().clone()))
    }
}

pub fn layer_norm_slow(x: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let x = {
        let mean_x = (x.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        x.broadcast_sub(&mean_x)?
    };
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed
        .to_dtype(x_dtype)?
        .broadcast_mul(alpha)?
        .broadcast_add(beta)
}

pub fn layer_norm(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    let hidden_size_beta = beta.dims1()?;
    if hidden_size_xs != hidden_size_alpha || hidden_size_xs != hidden_size_beta {
        candle::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?} beta: {:?}",
            xs.shape(),
            alpha.shape(),
            beta.shape()
        )
    }
    xs.apply_op3_no_bwd(alpha, beta, &LayerNorm { eps })
}

// https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html
pub fn pixel_shuffle(xs: &Tensor, upscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c / upscale_factor / upscale_factor;
    xs.reshape((b_size, out_c, upscale_factor, upscale_factor, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .reshape((b_size, out_c, h * upscale_factor, w * upscale_factor))
}

pub fn pixel_unshuffle(xs: &Tensor, downscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c * downscale_factor * downscale_factor;
    xs.reshape((
        b_size,
        c,
        h / downscale_factor,
        downscale_factor,
        w / downscale_factor,
        downscale_factor,
    ))?
    .permute((0, 1, 3, 5, 2, 4))?
    .reshape((b_size, out_c, h / downscale_factor, w / downscale_factor))
}

// https://pytorch.org/docs/stable/generated/torch.nn.ReplicationPad2d.html
pub fn replication_pad2d(xs: &Tensor, pad: usize) -> Result<Tensor> {
    match pad {
        0 => Ok(xs.clone()),
        1 => {
            let (_b_size, _c, h, w) = xs.dims4()?;
            let (first, last) = (xs.narrow(3, 0, 1)?, xs.narrow(3, w - 1, 1)?);
            let xs = Tensor::cat(&[&first, xs, &last], 3)?;
            let (first, last) = (xs.narrow(2, 0, 1)?, xs.narrow(2, h - 1, 1)?);
            Tensor::cat(&[&first, &xs, &last], 2)
        }
        n => candle::bail!("replication-pad with a size of {n} is not supported"),
    }
}

#[derive(Clone, Debug)]
pub struct Identity;

impl Identity {
    pub fn new() -> Identity {
        Self
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self
    }
}

impl Module for Identity {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(xs.clone())
    }
}

/// Fused Linear forward (MUL_MAT_ADD): `x @ w_t + bias` in one dispatch.
/// Only the vulkan backend fuses it (bias-epilogue matmul kernel); every
/// other backend uses the plain unfused form.
pub fn mul_mat_add(x: &Tensor, w_t: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let x_rank = x.rank();
    // The weight must reach the kernel as a stride-0 broadcast view over the
    // batch (see below): presenting it with a single real batch made the
    // kernel's batch_idx_a walk past the 1-batch weight buffer for batch > 1
    // (zero matmul contribution, bias-only output). With the broadcast view
    // the bias epilogue is exact for aligned AND unaligned cm1 shapes —
    // covered by the shape-matrix unit test. m <= 8 routes to the matvec
    // path, which has no bias.
    let m = x.dim(1)?;
    let n = w_t.dim(1)?;
    let fused_ok = x_rank == 3
        && w_t.rank() == 2
        && m > 8
        && x.dtype() == DType::F32
        && w_t.dtype() == DType::F32
        && bias.dtype() == DType::F32
        && bias.rank() == 1
        && n == bias.dim(0)?
        && x.device().is_vulkan();
    if !fused_ok {
        return x.broadcast_matmul(w_t).and_then(|t| t.broadcast_add(bias));
    }
    let batch = x.dim(0)?;
    let (k, n) = (w_t.dim(0)?, w_t.dim(1)?);
    let w_t = w_t.unsqueeze(0)?.broadcast_as(Shape::from((batch, k, n)))?;
    x.apply_op3_no_bwd(&w_t, bias, &MulMatAdd)
}

/// Diagnostic: bypasses the verified-shape gate so the fused kernel itself
/// can be probed on any shape (used by mul_mat_add_tests).
#[doc(hidden)]
pub fn mul_mat_add_forced(x: &Tensor, w_t: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let batch = x.dim(0)?;
    let (k, n) = (w_t.dim(0)?, w_t.dim(1)?);
    let w_t = w_t.unsqueeze(0)?.broadcast_as(Shape::from((batch, k, n)))?;
    x.apply_op3_no_bwd(&w_t, bias, &MulMatAdd)
}

struct MulMatAdd;

impl candle::CustomOp3 for MulMatAdd {
    fn name(&self) -> &'static str {
        "mul_mat_add"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        // Never routed on cpu (see mul_mat_add gate); kept as an error.
        candle::bail!("mul_mat_add cpu fallback is not used")
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        x: &candle::VulkanStorage,
        x_l: &Layout,
        w: &candle::VulkanStorage,
        w_l: &Layout,
        b: &candle::VulkanStorage,
        _b_l: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let x_dims = x_l.dims();
        let (batch, m, k) = (x_dims[0], x_dims[1], x_dims[2]);
        let n = w_l.dim(2)?;
        // Layouts are passed straight through: run_matmul_f32 reads strided
        // A/B in-kernel (the transposed-weight (0,2,1) view pays no copy, same
        // as the unfused path). Only the tiny bias vector must be contiguous.
        let out = x.matmul_bias(w, b, (batch, m, n, k), x_l, w_l)?;
        Ok((out, Shape::from(vec![batch, m, n])))
    }
}

/// Fused LayerNorm(+affine) -> RoPE in one dispatch (`rope_layernorm`
/// kernels): the qkv views feeding per-head norms are non-contiguous, which
/// forces candle's slow tensor-op LayerNorm path (~8 dispatches), and the
/// surrounding `.contiguous()` copies plus the 8-op rope chain push that to
/// ~12 dispatches per q/k. The kernel reads the strided view directly.
/// Tables follow the lux3d RopeEmbeddings convention: cos/sin are contiguous
/// (b, 1, n, head_dim) with the rotate-half negation baked into sin, so
/// out[j] = y[j] * cos[j] + y[j ^ head_dim/4] * sin[j].
pub fn layernorm_rope_fused(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Tensor> {
    let head_dim = if x.rank() == 4 { x.dim(3)? } else { 0 };
    let shape_ok = x.rank() == 4
        && head_dim == 64
        && x.stride()[3] == 1
        && x.dtype() == DType::F32
        && weight.rank() == 1
        && bias.rank() == 1
        && weight.dim(0)? == head_dim
        && bias.dim(0)? == head_dim
        && weight.dtype() == DType::F32
        && bias.dtype() == DType::F32
        && weight.is_contiguous()
        && bias.is_contiguous()
        && tables_match(x, cos, sin, head_dim)?;
    if !shape_ok || !(x.device().is_vulkan() || x.device().is_wgpu()) {
        candle::bail!("layernorm_rope_fused: unsupported layout/device for the fused kernel");
    }
    let gamma_beta = Tensor::cat(&[weight, bias], 0)?;
    x.apply_op3_no_bwd(
        cos,
        sin,
        &LayerNormRope {
            gamma_beta,
            eps,
            apply_norm: true,
        },
    )
}

/// RoPE-only variant of the fused kernel (no norm), for sites that rope an
/// already-normalized tensor. Same single dispatch, `apply_norm = 0`.
pub fn rope_fused(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let head_dim = if x.rank() == 4 { x.dim(3)? } else { 0 };
    let shape_ok = x.rank() == 4
        && head_dim == 64
        && x.stride()[3] == 1
        && x.dtype() == DType::F32
        && tables_match(x, cos, sin, head_dim)?;
    if !shape_ok || !(x.device().is_vulkan() || x.device().is_wgpu()) {
        candle::bail!("rope_fused: unsupported layout/device for the fused kernel");
    }
    // The kernel never reads the gamma/beta binding when apply_norm == 0;
    // bind the (always-present, correctly typed) cos table in its place.
    x.apply_op3_no_bwd(
        cos,
        sin,
        &LayerNormRope {
            gamma_beta: cos.clone(),
            eps: 0.0,
            apply_norm: false,
        },
    )
}

fn tables_match(x: &Tensor, cos: &Tensor, sin: &Tensor, head_dim: usize) -> Result<bool> {
    Ok(cos.dtype() == DType::F32
        && sin.dtype() == DType::F32
        && cos.is_contiguous()
        && sin.is_contiguous()
        && cos.rank() == 4
        && cos.dims() == [x.dim(0)?, 1, x.dim(2)?, head_dim]
        && sin.dims() == cos.dims())
}

struct LayerNormRope {
    gamma_beta: Tensor,
    eps: f32,
    apply_norm: bool,
}

impl candle::CustomOp3 for LayerNormRope {
    fn name(&self) -> &'static str {
        "layernorm_rope"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        // Never routed on cpu (the callers gate on device); kept as an error.
        candle::bail!("layernorm_rope cpu fallback is not used")
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        x: &candle::VulkanStorage,
        x_l: &Layout,
        cos: &candle::VulkanStorage,
        _cos_l: &Layout,
        sin: &candle::VulkanStorage,
        _sin_l: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let (gb_storage, _gb_layout) = self.gamma_beta.storage_and_layout();
        let gb = match &*gb_storage {
            candle::Storage::Vulkan(v) => v,
            _ => candle::bail!("layernorm_rope: gamma/beta storage is not on the vulkan device"),
        };
        let out = x.rope_layernorm(x_l, gb, cos, sin, self.apply_norm, self.eps)?;
        Ok((out, Shape::from(x_l.dims().to_vec())))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        x: &candle::WgpuStorage,
        x_l: &Layout,
        cos: &candle::WgpuStorage,
        _cos_l: &Layout,
        sin: &candle::WgpuStorage,
        _sin_l: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let (gb_storage, _gb_layout) = self.gamma_beta.storage_and_layout();
        let gb = match &*gb_storage {
            candle::Storage::Wgpu(v) => v,
            _ => candle::bail!("layernorm_rope: gamma/beta storage is not on the wgpu device"),
        };
        let out = x.rope_layernorm(x_l, gb, cos, sin, self.apply_norm, self.eps)?;
        Ok((out, Shape::from(x_l.dims().to_vec())))
    }
}

struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

impl candle::CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!(
            "SDPA has no cpu impl (scale={}, softcapping={}, mask={}, causal={})",
            self.scale,
            self.softcapping,
            self.mask.is_some(),
            self.do_causal
        )
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q: &candle::MetalStorage,
        q_l: &Layout,
        k: &candle::MetalStorage,
        k_l: &Layout,
        v: &candle::MetalStorage,
        v_l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle_metal_kernels::SdpaDType;

        let device = q.device();

        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_o")
            .build()?;

        // q,k must have matching emb dim
        if q_l.dim(D::Minus1)? != k_l.dim(D::Minus1)? {
            candle::bail!("`q` and `k` last dims must match");
        }

        // k,v must have matching n kv heads
        if v_l.dim(D::Minus(3))? != k_l.dim(D::Minus(3))? {
            candle::bail!("`k` and `v` head dims must match");
        }

        // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
        if q_l.dim(D::Minus(3))? % k_l.dim(D::Minus(3))? != 0 {
            candle::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        let k_head = k_l.dim(D::Minus1)?;
        let q_head = q_l.dim(D::Minus1)?;
        let q_seq = q_l.dim(2)?;
        let k_seq = k_l.dim(2)?;

        let mut implementation_supports_use_case = q_head == k_head;
        let supported_head_dim = q_head == 32
            || q_head == 64
            || q_head == 72
            || q_head == 80
            || q_head == 96
            || q_head == 128
            || q_head == 256
            || q_head == 512;

        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        // F32 full attention at head_dim=512 exceeds 32KB Metal threadgroup memory
        let supports_sdpa_full_dtype = !(q_head == 512 && q.dtype() == DType::F32);
        let supports_sdpa_full =
            q_seq > 1 && supported_head_dim && supports_sdpa_full_mask && supports_sdpa_full_dtype;
        let supports_sdpa_vector = q_seq == 1 && supported_head_dim && q_seq <= k_seq;

        implementation_supports_use_case &= supports_sdpa_full || supports_sdpa_vector;

        if !supported_head_dim {
            candle::bail!(
                "Meta SDPA does not support q head dim {q_head}: q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }
        if !implementation_supports_use_case {
            candle::bail!(
                "Meta SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                candle::bail!("all q, k, v dtypes must match.");
            }
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => candle::bail!("unsupported sdpa type {other:?}"),
        };

        let encoder = q.device().command_encoder()?;
        if supports_sdpa_vector {
            // Route to the 2 pass fused attention if the k seqlen is large.
            // https://github.com/ml-explore/mlx/pull/1597
            const TWO_PASS_K_THRESHOLD: usize = 1024;
            if k_seq >= TWO_PASS_K_THRESHOLD {
                let mut intermediate_shape = [
                    &out_dims[0..out_dims.len() - 2],
                    &[candle_metal_kernels::SDPA_2PASS_BLOCKS],
                    &[out_dims[out_dims.len() - 1]],
                ]
                .concat();
                let intermediate = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_intermediate")
                    .build()?;
                let _ = intermediate_shape.pop().unwrap();
                let sums = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_sums")
                    .build()?;
                let maxs = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_maxs")
                    .build()?;

                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector_2pass(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            } else {
                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            }
        } else if supports_sdpa_full {
            encoder.set_label("full_attention");
            if self.softcapping != 1. {
                candle::bail!("SDPA full requires softcapping to be disabled (1.0)");
            }

            let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());

            let (mask_type, mask_buffer, mask_strides) = if let Some(mask) = &self.mask {
                let (mask_s, mask_l) = mask_s_l.as_ref().unwrap();

                let mask_buffer = match &**mask_s {
                    candle::Storage::Metal(m) => m.buffer(),
                    _ => candle::bail!("Expected metal device for mask"),
                };

                let mask_type = match mask.dtype() {
                    DType::BF16 => SdpaDType::BF16,
                    DType::F16 => SdpaDType::F16,
                    DType::F32 => SdpaDType::F32,
                    other => candle::bail!("unsupported sdpa type {other:?}"),
                };
                if mask_type != itype {
                    candle::bail!("Mask type {mask_type:?} must match q type {itype:?}");
                }

                if mask_l.dims() != [q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, k_seq] {
                    candle::bail!(
                        "Mask shape must be {:?} (bs, qheads, qseq, kseq), got {:?}",
                        [q_l.dim(0)?, q_head, q_l.dim(2)?, k_seq],
                        mask_l.dims()
                    );
                }

                (
                    Some(mask_type),
                    Some(mask_buffer),
                    Some(mask_l.stride().to_vec()),
                )
            } else {
                (None, None, None)
            };

            candle_metal_kernels::call_sdpa_full(
                q.device().device(),
                &encoder,
                q.device().kernels(),
                q_l.start_offset() * q.dtype().size_in_bytes(),
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_l.start_offset() * k.dtype().size_in_bytes(),
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * v.dtype().size_in_bytes(),
                v.buffer(),
                v_l.stride(),
                mask_type,
                mask_buffer,
                mask_strides.as_deref(),
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(candle::Error::wrap)?;
        } else {
            candle::bail!("must be vector or full sdpa kernel");
        }

        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((newstorage, out_shape))
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(
        &self,
        q: &candle::VulkanStorage,
        q_l: &Layout,
        k: &candle::VulkanStorage,
        k_l: &Layout,
        v: &candle::VulkanStorage,
        v_l: &Layout,
    ) -> Result<(candle::VulkanStorage, Shape)> {
        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let q_dtype = q.dtype();
        if let Some(mask) = &self.mask {
            candle::bail!(
                "fused vulkan sdpa has no additive-mask kernel; `sdpa()` applies masks via the unfused GPU path (mask shape {:?})",
                mask.shape()
            );
        }
        let softcap = (self.softcapping != 1.0).then_some(self.softcapping);
        let out = candle::VulkanStorage::flash_attn_ext(
            q,
            q_l,
            k,
            k_l,
            v,
            v_l,
            None,
            None,
            None,
            softcap,
            self.scale,
            self.do_causal,
        )?;
        // Cast back to input dtype if needed (flash_attn always outputs F32)
        let out = if out.dtype() != q_dtype {
            let out_l = candle::Layout::contiguous(candle::Shape::from_dims(&out_dims));
            out.to_dtype(&out_l, q_dtype)?
        } else {
            out
        };
        Ok((out, Shape::from_dims(&out_dims)))
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_fwd(
        &self,
        q: &candle::WgpuStorage,
        q_l: &Layout,
        k: &candle::WgpuStorage,
        k_l: &Layout,
        v: &candle::WgpuStorage,
        v_l: &Layout,
    ) -> Result<(candle::WgpuStorage, Shape)> {
        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let q_dtype = q.dtype();
        if let Some(mask) = &self.mask {
            candle::bail!(
                "fused wgpu sdpa has no additive-mask kernel; `sdpa()` applies masks via the unfused GPU path (mask shape {:?})",
                mask.shape()
            );
        }
        let softcap = (self.softcapping != 1.0).then_some(self.softcapping);
        let out = candle::WgpuStorage::flash_attn_ext(
            q,
            q_l,
            k,
            k_l,
            v,
            v_l,
            None,
            None,
            None,
            softcap,
            self.scale,
            self.do_causal,
        )?;
        // Cast back to input dtype if needed (flash_attn always outputs F32)
        let out = if out.dtype() != q_dtype {
            let out_l = candle::Layout::contiguous(candle::Shape::from_dims(&out_dims));
            out.to_dtype(&out_l, q_dtype)?
        } else {
            out
        };
        Ok((out, Shape::from_dims(&out_dims)))
    }
}

fn sdpa_causal_mask(q_seq: usize, k_seq: usize, device: &candle::Device) -> Result<Tensor> {
    if q_seq == 0 || k_seq == 0 {
        return Tensor::zeros((1, 1, q_seq, k_seq), DType::F32, device);
    }
    // Keep positions where `j <= i + (k_seq - q_seq)`. Build the mask with
    // device ops (index arange + broadcast compare + select) instead of
    // materializing a `q_seq * k_seq` host Vec and uploading it per call.
    let q_len = match u32::try_from(q_seq) {
        Ok(v) => v,
        Err(_) => candle::bail!("sdpa causal q_seq {q_seq} exceeds u32::MAX"),
    };
    let k_len = match u32::try_from(k_seq) {
        Ok(v) => v,
        Err(_) => candle::bail!("sdpa causal k_seq {k_seq} exceeds u32::MAX"),
    };
    let (q_start, k_start) = if k_seq >= q_seq {
        ((k_seq - q_seq) as u32, 0u32)
    } else {
        (0u32, (q_seq - k_seq) as u32)
    };
    let q_end = match q_start.checked_add(q_len) {
        Some(v) => v,
        None => candle::bail!(
            "sdpa causal q index range overflows u32 (q_start={q_start}, q_seq={q_seq})"
        ),
    };
    let k_end = match k_start.checked_add(k_len) {
        Some(v) => v,
        None => candle::bail!(
            "sdpa causal k index range overflows u32 (k_start={k_start}, k_seq={k_seq})"
        ),
    };
    let q_idx = Tensor::arange(q_start, q_end, device)?.reshape((q_seq, 1))?;
    let k_idx = Tensor::arange(k_start, k_end, device)?.reshape((1, k_seq))?;
    let allowed = k_idx.broadcast_le(&q_idx)?;
    let zero = Tensor::full(0.0f32, (1, 1), device)?.broadcast_as((q_seq, k_seq))?;
    let neg_inf = Tensor::full(f32::NEG_INFINITY, (1, 1), device)?.broadcast_as((q_seq, k_seq))?;
    let mask = allowed.where_cond(&zero, &neg_inf)?;
    mask.reshape((1, 1, q_seq, k_seq))
}

fn sdpa_expand_kv_for_gqa(q_heads: usize, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
    let (b_k, kv_heads_k, kv_seq_k, _k_dim) = k.dims4()?;
    let (b_v, kv_heads_v, kv_seq_v, _v_dim) = v.dims4()?;
    if b_k != b_v || kv_heads_k != kv_heads_v || kv_seq_k != kv_seq_v {
        candle::bail!(
            "`k` and `v` shapes are incompatible for sdpa: {:?} {:?}",
            k.shape(),
            v.shape()
        );
    }
    if q_heads == kv_heads_k {
        return Ok((k.clone(), v.clone()));
    }
    if !q_heads.is_multiple_of(kv_heads_k) {
        candle::bail!(
            "query `n_heads` must be a multiple of `n_kv_heads` in sdpa: q_heads={q_heads} kv_heads={kv_heads_k}"
        );
    }
    let repeat = q_heads / kv_heads_k;
    let ids = (0..q_heads)
        .map(|h| (h / repeat) as u32)
        .collect::<Vec<_>>();
    let ids = Tensor::from_vec(ids, q_heads, k.device())?;
    let k = k.index_select(&ids, 1)?;
    let v = v.index_select(&ids, 1)?;
    Ok((k, v))
}

fn sdpa_unfused(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    let (b_q, q_heads, q_seq, q_dim) = q.dims4()?;
    let (b_k, _kv_heads, k_seq, k_dim) = k.dims4()?;
    let (b_v, _kv_heads_v, v_seq, _v_dim) = v.dims4()?;
    if b_q != b_k || b_q != b_v {
        candle::bail!(
            "`q`, `k`, and `v` batch dims must match: q={:?} k={:?} v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        );
    }
    if q_dim != k_dim {
        candle::bail!("`q` and `k` last dims must match");
    }
    if k_seq != v_seq {
        candle::bail!("`k` and `v` sequence dims must match");
    }
    if do_causal && k_seq < q_seq {
        candle::bail!("causal sdpa requires `k_seq >= q_seq` (k_seq={k_seq}, q_seq={q_seq})");
    }

    if let Some(mask) = mask {
        if mask.dims() != [b_q, q_heads, q_seq, k_seq] {
            candle::bail!(
                "mask shape must be {:?}, got {:?}",
                [b_q, q_heads, q_seq, k_seq],
                mask.dims()
            );
        }
    }

    let out_dtype = q.dtype();
    let compute_dtype = match out_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        dt => dt,
    };
    let q = q.to_dtype(compute_dtype)?;
    let k = k.to_dtype(compute_dtype)?;
    let v = v.to_dtype(compute_dtype)?;
    let (k, v) = sdpa_expand_kv_for_gqa(q_heads, &k, &v)?;

    let k_t = k.transpose(2, 3)?.contiguous()?;
    let mut att = q.matmul(&k_t)?;
    att = (att * scale as f64)?;
    if softcapping != 1.0 {
        att = ((att / softcapping as f64)?.tanh()? * softcapping as f64)?;
    }
    if do_causal {
        let causal_mask = sdpa_causal_mask(q_seq, k_seq, q.device())?.to_dtype(compute_dtype)?;
        att = att.broadcast_add(&causal_mask)?;
    }
    if let Some(mask) = mask {
        let mask = mask.to_dtype(compute_dtype)?;
        att = att.broadcast_add(&mask)?;
    }

    let probs = softmax_last_dim(&att.to_dtype(DType::F32)?)?.to_dtype(compute_dtype)?;
    probs.matmul(&v)?.to_dtype(out_dtype)
}

/// Scaled dot product attention with a fused kernel.
///
/// Computes softmax(qk^T*scale)v.
///
/// **Inputs shapes:**
/// - `q`: (bs, qhead, seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, v_hidden)
/// - `mask`: (bs, qhead, seq, kv_seq)
/// - `do_causal`: Apply causal masking. If this is true, the mask does not need to be provided.
/// - `scale` is applied before softmax.
/// - If `softcapping` != 1.0:
///      - Computation is: softmax(tanh(qk^T*scale/cap)*cap)v
///
/// **Output shape:** (bs, qhead, seq, v_hidden)
///
/// Note: For Grouped Query Attention and Multi-Query Attention, the k and v inputs should not be pre-tiled to match q.
///
/// ## On Metal:
/// - If `seq` == 1:
///     - Use a vectorized kernel
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
/// - Otherwise:
///     - Masking is supported
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Softcapping is not supported.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    if q.device().is_metal() {
        return q.apply_op3_no_bwd(
            k,
            v,
            &Sdpa {
                scale,
                softcapping,
                mask: mask.cloned(),
                do_causal,
            },
        );
    }
    // Additive mask is not a fused flash-attn buffer on vulkan/wgpu. The
    // unfused path is ordinary GPU tensor ops (matmul / add / softmax).
    if (q.device().is_vulkan() || q.device().is_wgpu()) && mask.is_none() {
        return q.apply_op3_no_bwd(
            k,
            v,
            &Sdpa {
                scale,
                softcapping,
                mask: None,
                do_causal,
            },
        );
    }
    sdpa_unfused(q, k, v, mask, do_causal, scale, softcapping)
}

/// Flash Attention with unified cross-backend dispatch.
///
/// **Inputs shapes:**
/// - `q`: `(bs, seq_len, num_heads, head_dim)`
/// - `k`: `(bs, kv_seq_len, num_kv_heads, head_dim)`
/// - `v`: `(bs, kv_seq_len, num_kv_heads, head_dim_v)`
/// - `softmax_scale`: scale factor applied before softmax (typically `1.0 / sqrt(head_dim)`)
/// - `causal`: whether to apply causal masking
///
/// **Output shape:** `(bs, seq_len, num_heads, head_dim_v)`
pub fn flash_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "flash-attn")]
    if q.device().is_cuda() {
        return candle_flash_attn::flash_attn(q, k, v, softmax_scale, causal);
    }

    if q.device().is_metal() || q.device().is_vulkan() || q.device().is_wgpu() {
        let q_t = q.transpose(1, 2)?;
        let k_t = k.transpose(1, 2)?;
        let v_t = v.transpose(1, 2)?;
        let out = q_t.apply_op3_no_bwd(
            &k_t,
            &v_t,
            &Sdpa {
                scale: softmax_scale,
                softcapping: 1.0,
                mask: None,
                do_causal: causal,
            },
        )?;
        return out.transpose(1, 2);
    }

    if q.device().is_cpu() {
        let mask = if causal {
            crate::attention::AttnMask::causal()
        } else {
            crate::attention::AttnMask::None
        };
        let res = match q.dtype() {
            DType::F32 => crate::attention::cpu_flash::flash_attn::<f32>(
                q,
                k,
                v,
                softmax_scale,
                mask,
                None,
                None,
            ),
            DType::F16 => crate::attention::cpu_flash::flash_attn::<half::f16>(
                q,
                k,
                v,
                softmax_scale,
                mask,
                None,
                None,
            ),
            DType::BF16 => crate::attention::cpu_flash::flash_attn::<half::bf16>(
                q,
                k,
                v,
                softmax_scale,
                mask,
                None,
                None,
            ),
            _ => Err(candle::Error::Msg(
                "unsupported dtype for cpu flash attention".to_string(),
            )),
        };
        if let Ok(out) = res {
            return out.transpose(1, 2);
        }
    }

    let q_t = q.transpose(1, 2)?;
    let k_t = k.transpose(1, 2)?;
    let v_t = v.transpose(1, 2)?;
    let out = sdpa_unfused(&q_t, &k_t, &v_t, None, causal, softmax_scale, 1.0)?;
    out.transpose(1, 2)
}

#[cfg(all(test, feature = "vulkan"))]
mod mul_mat_add_tests {
    use super::mul_mat_add_forced;
    use candle::{DType, Device, Tensor};

    #[test]
    fn mul_mat_add_matches_unfused_vulkan() -> anyhow::Result<()> {
        let dev = Device::new_vulkan(0)?;
        let dev_cpu = Device::Cpu;
        let mut worst = 0.0f64;
        // Shape matrix: isolate which edge (batch, candle-M, k, candle-N)
        // breaks the unaligned cm1 bias epilogue.
        for (batch, m, k, n) in [
            (1usize, 64usize, 128usize, 256usize), // all aligned (was green)
            (1, 40, 96, 130),                      // all unaligned
            (1, 64, 128, 130),                     // n-edge only (candle M unaligned)
            (1, 40, 128, 256),                     // m-edge only (candle N unaligned)
            (1, 64, 96, 256),                      // k-edge only
            (3, 64, 128, 256),                     // batch only
        ] {
            let xs = (0..batch * m * k)
                .map(|v| (v % 17) as f32 * 0.13 - 1.0)
                .collect::<Vec<_>>();
            let w = (0..k * n)
                .map(|v| (v % 23) as f32 * 0.07 - 0.8)
                .collect::<Vec<_>>();
            let bias = (0..n)
                .map(|v| (v % 11) as f32 * 0.21 - 0.9)
                .collect::<Vec<_>>();
            let xs_t = Tensor::from_vec(xs.clone(), (batch, m, k), &dev_cpu)?;
            let w_t = Tensor::from_vec(w.clone(), (k, n), &dev_cpu)?;
            let b_t = Tensor::from_vec(bias.clone(), (n,), &dev_cpu)?;
            let xs_v = xs_t.to_device(&dev)?;
            let w_v = w_t.to_device(&dev)?;
            let b_v = b_t.to_device(&dev)?;
            // Reference: the unfused path on the SAME vulkan device, so the
            // comparison isolates the bias epilogue from GPU-vs-CPU noise.
            let reference = xs_v
                .broadcast_matmul(&w_v)?
                .broadcast_add(&b_v)?
                .to_device(&dev_cpu)?
                .to_dtype(DType::F32)?;
            let fused = mul_mat_add_forced(&xs_v, &w_v, &b_v)?;
            let fused_cpu = fused.to_device(&dev_cpu)?.to_dtype(DType::F32)?;

            let a = fused_cpu.flatten_all()?.to_vec1::<f32>()?;
            let b = reference.flatten_all()?.to_vec1::<f32>()?;
            let diff = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (*x as f64 - *y as f64).abs())
                .fold(0.0f64, f64::max);
            let mut shown = 0;
            for (bi, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                if (x - y).abs() > 1e-3 && shown < 8 {
                    let flat = bi;
                    let bt = flat / (m * n);
                    let rem = flat % (m * n);
                    let row = rem / n;
                    let col = rem % n;
                    println!(
                        "mismatch batch={bt} row={row} col={col}: got {x} want {y} delta={:.6} bias[col]={} bias[row]={}",
                        x - y,
                        (col % 11) as f32 * 0.21 - 0.9,
                        (row % 11) as f32 * 0.21 - 0.9
                    );
                    shown += 1;
                }
            }
            println!(
                "SHAPE batch={batch} m={m} k={k} n={n}: max diff {diff:.6} {}",
                if diff < 2e-3 { "OK" } else { "FAIL" }
            );
            // Full map of bias-only positions (got == bias[col] exactly):
            // reveals which tile/batch/row/col region lost its matmul part.
            let mut bias_only = 0usize;
            let mut first: Option<(usize, usize, usize)> = None;
            let mut last: Option<(usize, usize, usize)> = None;
            for (bt_i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                let flat_b = bt_i / (m * n);
                let rem_b = bt_i % (m * n);
                let col_b = rem_b % n;
                if (*x - *y).abs() > 1e-3 && (*x - (col_b % 11) as f32 * 0.21 + 0.9).abs() < 1e-4 {
                    bias_only += 1;
                    if first.is_none() {
                        first = Some((flat_b, rem_b / n, col_b));
                    }
                    last = Some((flat_b, rem_b / n, col_b));
                }
            }
            if bias_only > 0 {
                println!("bias-only count={bias_only} first={first:?} last={last:?}");
            }
            worst = worst.max(diff);
        }
        assert!(worst < 2e-3, "worst shape diff {worst}");
        Ok(())
    }
}

#[cfg(all(test, any(feature = "vulkan", feature = "wgpu")))]
mod layernorm_rope_tests {
    use super::{layernorm_rope_fused, rope_fused};
    use candle::IndexOp;
    use candle::{DType, Device, Tensor, D};

    fn rope_reference(y: &Tensor, cos: &Tensor, sin: &Tensor) -> candle::Result<Tensor> {
        let d = y.dim(D::Minus1)?;
        let half = d / 2;
        let quarter = half / 2;
        let y2 = y.i((.., .., .., quarter..half))?;
        let y1 = y.i((.., .., .., ..quarter))?;
        let x2 = y.i((.., .., .., (half + quarter)..))?;
        let x1 = y.i((.., .., .., half..(half + quarter)))?;
        let partner = Tensor::cat(&[&y2, &y1, &x2, &x1], D::Minus1)?;
        y.broadcast_mul(cos)?
            .broadcast_add(&partner.broadcast_mul(sin)?)
    }

    fn ln_reference(
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f64,
    ) -> candle::Result<Tensor> {
        let d = x.dim(D::Minus1)?;
        let mean = (x.sum_keepdim(D::Minus1)? / d as f64)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = (xc.sqr()?.sum_keepdim(D::Minus1)? / d as f64)?;
        let normed = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
        normed.broadcast_mul(weight)?.broadcast_add(bias)
    }

    fn check(device: &Device) -> anyhow::Result<()> {
        let (b, h, n, d) = (2usize, 4usize, 37usize, 64usize);
        // Strided qkv-style view: (b, n, 3, h, d) -> transpose(1, 3) -> [.., 0]
        let qkv = (0..b * n * 3 * h * d)
            .map(|v| (v % 19) as f32 * 0.11 - 0.9)
            .collect::<Vec<_>>();
        let qkv = Tensor::from_vec(qkv, (b, n, 3, h, d), &Device::Cpu)?.to_device(device)?;
        let q_view = qkv.transpose(1, 3)?.i((.., .., 0))?;
        assert!(!q_view.is_contiguous());

        let w = (0..d)
            .map(|v| (v % 7) as f32 * 0.2 - 0.5)
            .collect::<Vec<_>>();
        let btab = (0..d)
            .map(|v| (v % 5) as f32 * 0.15 - 0.3)
            .collect::<Vec<_>>();
        let ctab = (0..b * n * d)
            .map(|v| (v % 13) as f32 * 0.05 - 0.3)
            .collect::<Vec<_>>();
        let stab = (0..b * n * d)
            .map(|v| (v % 17) as f32 * 0.06 - 0.45)
            .collect::<Vec<_>>();
        let weight = Tensor::from_vec(w, (d,), &Device::Cpu)?.to_device(device)?;
        let bias = Tensor::from_vec(btab, (d,), &Device::Cpu)?.to_device(device)?;
        let cos = Tensor::from_vec(ctab, (b, 1, n, d), &Device::Cpu)?.to_device(device)?;
        let sin = Tensor::from_vec(stab, (b, 1, n, d), &Device::Cpu)?.to_device(device)?;

        // LN+rope on the strided view.
        let fused = layernorm_rope_fused(&q_view, &weight, &bias, 1e-5, &cos, &sin)?;
        assert_eq!(fused.dims(), &[b, h, n, d]);
        assert!(fused.is_contiguous());
        let y = ln_reference(&q_view, &weight, &bias, 1e-5)?;
        let reference = rope_reference(&y, &cos, &sin)?;
        let diff = fused
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .sub(&reference.to_device(&Device::Cpu)?.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()? as f64;
        println!(
            "LN+rope strided max diff {diff:.6} {}",
            if diff < 2e-3 { "OK" } else { "FAIL" }
        );
        assert!(diff < 2e-3);

        // RoPE-only on a contiguous input.
        let y_contig = ln_reference(&q_view, &weight, &bias, 1e-5)?.contiguous()?;
        let fused_rope = rope_fused(&y_contig, &cos, &sin)?;
        let reference_rope = rope_reference(&y_contig, &cos, &sin)?;
        let diff_rope = fused_rope
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .sub(
                &reference_rope
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?,
            )?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()? as f64;
        println!(
            "rope-only contiguous max diff {diff_rope:.6} {}",
            if diff_rope < 2e-3 { "OK" } else { "FAIL" }
        );
        assert!(diff_rope < 2e-3);
        Ok(())
    }

    // One sequential test: creating vulkan and wgpu devices concurrently in
    // separate test threads races the loader/driver init ("Unable to find a
    // Vulkan driver" under load).
    #[test]
    fn layernorm_rope_fused_matches_unfused() -> anyhow::Result<()> {
        if let Ok(dev) = Device::new_vulkan(0) {
            check(&dev)?;
        } else {
            println!("vulkan device unavailable, skipped");
        }
        if let Ok(dev) = Device::new_wgpu(0) {
            check(&dev)?;
        } else {
            println!("wgpu device unavailable, skipped");
        }
        Ok(())
    }
}
