mod wgsl {
    use super::Module;

    include!(concat!(env!("OUT_DIR"), "/wgsl.rs"));
}

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug, Clone, Copy)]
pub struct Module {
    name: &'static str,
    source: &'static str,
}

impl Module {
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn source(&self) -> &'static str {
        self.source
    }
}

pub use wgsl::*;

pub fn get(name: &str) -> Option<Module> {
    static BY_NAME: OnceLock<HashMap<&'static str, Module>> = OnceLock::new();
    let map = BY_NAME.get_or_init(|| ALL_MODULES.iter().map(|m| (m.name, *m)).collect());
    map.get(name).copied()
}

/// Full-content shader cache key. Same algorithm as the wgpu backend's
/// pipeline-cache key: length + SipHash over the complete WGSL text.
pub fn shader_cache_key(source: &str) -> (u64, usize) {
    use std::hash::{Hash, Hasher};
    let len = source.len();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    len.hash(&mut hasher);
    source.hash(&mut hasher);
    (hasher.finish(), len)
}

/// Interned WGSL source with its cache key precomputed once. Cloning is an
/// `Arc` bump, so hot-path dispatches never clone or re-hash the shader text.
#[derive(Debug, Clone)]
pub struct ShaderSource {
    source: Arc<str>,
    hash: u64,
    len: usize,
    id: u64,
}

impl ShaderSource {
    pub fn new(source: impl Into<Arc<str>>) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let source = source.into();
        let (hash, len) = shader_cache_key(&source);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            source,
            hash,
            len,
            id,
        }
    }

    /// Cache the hash of an embedded `&'static str` (safe: static addresses are
    /// never reused, and the key includes the length).
    pub fn from_static(source: &'static str) -> Self {
        static CACHE: OnceLock<Mutex<HashMap<(usize, usize), ShaderSource>>> = OnceLock::new();
        let key = (source.as_ptr() as usize, source.len());
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(shader) = guard.get(&key) {
                return shader.clone();
            }
        }
        let shader = Self::new(source);
        if let Ok(mut guard) = cache.lock() {
            guard.entry(key).or_insert_with(|| shader.clone());
        }
        shader
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn as_str(&self) -> &str {
        &self.source
    }

    pub fn cache_key(&self) -> (u64, usize) {
        (self.hash, self.len)
    }

    /// Unique per created `ShaderSource`; stable for cached/interned sources.
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Deref for ShaderSource {
    type Target = str;

    fn deref(&self) -> &str {
        &self.source
    }
}

impl AsRef<str> for ShaderSource {
    fn as_ref(&self) -> &str {
        &self.source
    }
}

impl From<String> for ShaderSource {
    fn from(source: String) -> Self {
        Self::new(source)
    }
}

/// Look up an embedded module and return its cached `ShaderSource`.
pub fn get_shader(name: &str) -> Option<ShaderSource> {
    get(name).map(|module| ShaderSource::from_static(module.source()))
}

/// Memoize a preprocessed shader by its public inputs. Runtime `preprocess`
/// (multi-round string expansion) costs ~800µs for the quantized matvec shaders
/// and runs on EVERY dispatch (`quantized_matvec` regenerates the WGSL source
/// per call). The shaders are pure functions of their params, so caching the
/// finished String is exact. Key is a deterministic per-parameter tuple; the
/// `tag` usize distinguishes different shader families with the same params.
fn cached_shader<Tag: Copy + std::hash::Hash>(
    tag: Tag,
    build: impl FnOnce() -> Option<String>,
) -> Option<ShaderSource> {
    static CACHE: OnceLock<Mutex<HashMap<u64, ShaderSource>>> = OnceLock::new();
    let key = {
        use std::hash::Hasher;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        tag.hash(&mut h);
        h.finish()
    };
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = cache.lock().unwrap();
    if let Some(shader) = g.get(&key) {
        return Some(shader.clone());
    }
    let built = ShaderSource::new(build()?);
    g.insert(key, built.clone());
    Some(built)
}

#[derive(Debug, Clone, Copy)]
pub enum DType {
    F32,
    F16,
}

/// Dtype variant for the flash-attention shader family (see
/// `flash_attn_io.tmpl`): F32, native F16 (requires `SHADER_F16`), packed-u16
/// F16 emulation (no `enable f16`, for adapters without `SHADER_F16`), or
/// packed-u16 BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttnDType {
    F32,
    F16,
    F16Emulated,
    BF16,
}

impl FlashAttnDType {
    fn define(self) -> &'static str {
        match self {
            Self::F32 => "INPUT_F32",
            Self::F16 => "INPUT_F16_NATIVE",
            Self::F16Emulated => "INPUT_F16_PACKED",
            Self::BF16 => "INPUT_BF16_PACKED",
        }
    }

    /// Native F16 keeps `enable f16;`; F32 and the packed variants strip it
    /// (they use no f16 types and must compile on adapters without SHADER_F16).
    fn preprocess_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            _ => DType::F32,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::F16Emulated => 2,
            Self::BF16 => 3,
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(non_camel_case_types)]
pub enum QuantizedDType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
}

// 4×4 register tile × 8×8 threads = 32×32 output tile per workgroup.
// TILE_K=8 is the measured sweet spot on RTX 3060 (TILE_K=16/32 and 8×8
// per-thread tiles both regressed). Keep stride_0k/1k hooks for future paths.
const MUL_MAT_TILE_M: u32 = 4;
const MUL_MAT_TILE_N: u32 = 4;
const MUL_MAT_WG_SIZE_M: u32 = 8;
const MUL_MAT_WG_SIZE_N: u32 = 8;
const MUL_MAT_REG_TILE_K_FLOAT: u32 = 8;
// mul_mat_reg_tile.wgsl unrolls the register tile into sixteen named
// accumulators (register promotion instead of a local-memory array), so its
// tile shape is fixed at 4x4.
const _: () = assert!(MUL_MAT_TILE_M == 4 && MUL_MAT_TILE_N == 4);
const QUANT_MUL_MAT_TILE_M: u32 = MUL_MAT_TILE_M;
const QUANT_MUL_MAT_TILE_N: u32 = MUL_MAT_TILE_N;
const QUANT_MUL_MAT_WG_SIZE_M: u32 = MUL_MAT_WG_SIZE_M;
const QUANT_MUL_MAT_WG_SIZE_N: u32 = MUL_MAT_WG_SIZE_N;
const QUANT_MUL_MAT_REG_TILE_K_QUANT: u32 = 32;
const QUANT_MUL_MAT_VEC_WG_SIZE: u32 = 256;
const QUANT_MUL_MAT_VEC_FLOAT_OUTPUTS_PER_WG: u32 = 4;
const QUANT_MUL_MAT_VEC_LEGACY_Q_OUTPUTS_PER_WG: u32 = 4;
const QUANT_MUL_MAT_VEC_K_Q_OUTPUTS_PER_WG: u32 = 4;

#[derive(Debug, Clone, Copy)]
pub enum UnaryOp {
    Abs,
    Ceil,
    Clamp,
    Cos,
    Elu,
    Exp,
    Floor,
    Gelu,
    GeluErf,
    GeluQuick,
    Hardsigmoid,
    Hardswish,
    Fill,
    Log,
    Neg,
    Relu,
    Round,
    Sgn,
    Sigmoid,
    Silu,
    Sin,
    Sqrt,
    Square,
    Step,
    Tanh,
}

#[derive(Debug, Clone, Copy)]
pub enum BinaryOp {
    Add,
    Div,
    Mul,
    Sub,
}

#[derive(Debug, Clone, Copy)]
pub enum ShaderOp {
    Unary(UnaryOp),
    Binary(BinaryOp),
}

impl UnaryOp {
    fn define(self) -> &'static str {
        match self {
            Self::Abs => "ABS",
            Self::Ceil => "CEIL",
            Self::Clamp => "CLAMP",
            Self::Cos => "COS",
            Self::Elu => "ELU",
            Self::Exp => "EXP",
            Self::Floor => "FLOOR",
            Self::Gelu => "GELU",
            Self::GeluErf => "GELU_ERF",
            Self::GeluQuick => "GELU_QUICK",
            Self::Hardsigmoid => "HARDSIGMOID",
            Self::Hardswish => "HARDSWISH",
            Self::Fill => "FILL",
            Self::Log => "LOG",
            Self::Neg => "NEG",
            Self::Relu => "RELU",
            Self::Round => "ROUND",
            Self::Sgn => "SGN",
            Self::Sigmoid => "SIGMOID",
            Self::Silu => "SILU",
            Self::Sin => "SIN",
            Self::Sqrt => "SQRT",
            Self::Square => "SQR",
            Self::Step => "STEP",
            Self::Tanh => "TANH",
        }
    }
}

impl BinaryOp {
    fn define(self) -> &'static str {
        match self {
            Self::Add => "OP_ADD",
            Self::Div => "OP_DIV",
            Self::Mul => "OP_MUL",
            Self::Sub => "OP_SUB",
        }
    }
}

pub fn shader(op: ShaderOp, dtype: DType, workgroup_size: u32) -> String {
    shader_ex(op, dtype, workgroup_size, false)
}

/// `contig`: for binary ops, skip broadcast index arithmetic (unit-stride hot path).
pub fn shader_ex(op: ShaderOp, dtype: DType, workgroup_size: u32, contig: bool) -> String {
    let source = match op {
        ShaderOp::Unary(_) => UNARY_WGSL.source(),
        ShaderOp::Binary(_) => BINARY_WGSL.source(),
    };
    let mut defines = vec!["WG_SIZE".to_string()];
    let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
    match dtype {
        DType::F32 => {
            defines.push("TYPE_F32".to_string());
            replacements.push(("TYPE".to_string(), "f32".to_string()));
            replacements.push(("DataType".to_string(), "f32".to_string()));
        }
        DType::F16 => {
            defines.push("TYPE_F16".to_string());
            replacements.push(("TYPE".to_string(), "f16".to_string()));
            replacements.push(("DataType".to_string(), "f16".to_string()));
        }
    }
    match op {
        ShaderOp::Unary(op) => defines.push(op.define().to_string()),
        ShaderOp::Binary(op) => {
            defines.push(op.define().to_string());
            if contig {
                defines.push("CONTIG".to_string());
            }
        }
    }
    preprocess(source, &defines, &replacements, dtype)
}

pub fn scale_shader(workgroup_size: u32) -> Option<ShaderSource> {
    scale_shader_dtype(DType::F32, workgroup_size)
}

/// Native-dtype affine scale (F32 or F16; F16 needs `enable f16` and does the
/// multiply-add in f16, matching the CPU `Affine` op).
pub fn scale_shader_dtype(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((30u8, dtype as u8, workgroup_size), || {
        let source = get("scale.wgsl")?.source();
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                replacements.push(("TYPE".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("TYPE".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

pub fn rand_uniform_shader(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((58u8, dtype as u8, workgroup_size), || {
        let source = get("rand_uniform.wgsl")?.source().replace(
            "#include \"rand_common.wgsl\"",
            get("rand_common.wgsl")?.source(),
        );
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("TYPE_F32".to_string());
                replacements.push(("DataType".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("DataType".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(&source, &defines, &replacements, dtype))
    })
}

pub fn rand_normal_shader(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((59u8, dtype as u8, workgroup_size), || {
        let source = get("rand_normal.wgsl")?.source().replace(
            "#include \"rand_common.wgsl\"",
            get("rand_common.wgsl")?.source(),
        );
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("TYPE_F32".to_string());
                replacements.push(("DataType".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("DataType".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(&source, &defines, &replacements, dtype))
    })
}

pub fn argmax_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((14u8, workgroup_size), || {
        let source = get("argmax.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn reduce_rows_strided_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((22u8, workgroup_size), || {
        let source = get("reduce_rows_strided.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn arg_reduce_rows_strided_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((23u8, workgroup_size), || {
        let source = get("arg_reduce_rows_strided.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Strided last-dim value reduce (sum/max/min) for F32 (existing kernel) or
/// native F16 (f32 accumulation, f16 output).
pub fn reduce_rows_strided_shader_dtype(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    match dtype {
        DType::F32 => reduce_rows_strided_shader(workgroup_size),
        DType::F16 => cached_shader((70u8, workgroup_size), || {
            let source = get("reduce_rows_strided_f16.wgsl")?.source();
            let defines = vec!["WG_SIZE".to_string()];
            let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
            Some(preprocess(source, &defines, &replacements, DType::F16))
        }),
    }
}

/// Strided last-dim value reduce over packed BF16 (f32 accumulation, atomic
/// half-word bf16 output store).
pub fn reduce_rows_strided_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((71u8, workgroup_size), || {
        let source = get("reduce_rows_strided_bf16.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Strided last-dim value reduce over packed F16 emulation (no `enable f16`;
/// `unpack2x16float` decode, f32 accumulation, exact RNE encode + atomic
/// half-word store).
pub fn reduce_rows_strided_f16_emulated_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((76u8, workgroup_size), || {
        let source = get("reduce_rows_strided_f16_emulated.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Strided last-dim arg reduce (argmax/argmin) for F32 (existing kernel) or
/// native F16.
pub fn arg_reduce_rows_strided_shader_dtype(
    dtype: DType,
    workgroup_size: u32,
) -> Option<ShaderSource> {
    match dtype {
        DType::F32 => arg_reduce_rows_strided_shader(workgroup_size),
        DType::F16 => cached_shader((72u8, workgroup_size), || {
            let source = get("arg_reduce_rows_strided_f16.wgsl")?.source();
            let defines = vec!["WG_SIZE".to_string()];
            let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
            Some(preprocess(source, &defines, &replacements, DType::F16))
        }),
    }
}

/// Strided last-dim arg reduce over packed BF16.
pub fn arg_reduce_rows_strided_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((73u8, workgroup_size), || {
        let source = get("arg_reduce_rows_strided_bf16.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Strided last-dim arg reduce over packed F16 emulation (no `enable f16`).
pub fn arg_reduce_rows_strided_f16_emulated_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((77u8, workgroup_size), || {
        let source = get("arg_reduce_rows_strided_f16_emulated.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn rope_shader(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((15u8, dtype as u8, workgroup_size), || {
        let source = get("rope.wgsl")?.source();
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("TYPE_F32".to_string());
                replacements.push(("DataType".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("DataType".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

/// Fused RoPE with precomputed cos/sin tables (used by the wgpu device-gated rope
/// path for F32/F16; mirrors `rope_shader` but reads two separate cos/sin buffers).
pub fn rope_cs_shader(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((16u8, dtype as u8, workgroup_size), || {
        let source = get("rope_cs.wgsl")?.source();
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("TYPE_F32".to_string());
                replacements.push(("DataType".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("DataType".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

fn argsort_shader_for_type(workgroup_size: u32, asc: bool, src_type: &str) -> Option<ShaderSource> {
    cached_shader((52u8, workgroup_size, asc as u8, src_type), || {
        let source = get("argsort.wgsl")?.source();
        let mut defines = vec!["WG_SIZE".to_string()];
        if asc {
            defines.push("ORDER == 0".to_string());
        }
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            (
                "ORDER".to_string(),
                if asc {
                    "0".to_string()
                } else {
                    "1".to_string()
                },
            ),
            ("SRC_TYPE".to_string(), src_type.to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// F32 argsort (intra-tile). Uses the orderable-key transform (sign flip):
/// the raw bitcast orders negative floats above all positives under
/// unsigned comparison, which produced wrong order for any data with
/// negatives.
pub fn argsort_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(
        workgroup_size,
        asc,
        "f32",
        "(bitcast<u32>(src[i]) ^ select(0x80000000u, 0xFFFFFFFFu, (bitcast<u32>(src[i]) & 0x80000000u) != 0u))",
    )
}

pub fn argsort_u32_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_shader_for_type(workgroup_size, asc, "u32")
}

/// Extended-dtype argsort: values are read as their storage type and mapped to
/// orderable u32 keys inside the shader (CUDA sort.cu key trick).
pub fn argsort_keyed_shader(
    workgroup_size: u32,
    asc: bool,
    src_type: &str,
    sort_key: &str,
) -> Option<ShaderSource> {
    cached_shader(
        (53u8, workgroup_size, asc as u8, src_type, sort_key),
        || {
            let source = get("argsort.wgsl")?.source();
            let mut defines = vec![
                "WG_SIZE".to_string(),
                "KEY_ORDERABLE".to_string(),
                "KEY_FN".to_string(),
            ];
            if asc {
                defines.push("ORDER == 0".to_string());
            }
            let replacements = vec![
                ("WG_SIZE".to_string(), workgroup_size.to_string()),
                (
                    "ORDER".to_string(),
                    if asc {
                        "0".to_string()
                    } else {
                        "1".to_string()
                    },
                ),
                ("SRC_TYPE".to_string(), src_type.to_string()),
                ("KEY_BODY".to_string(), sort_key.to_string()),
            ];
            Some(preprocess(source, &defines, &replacements, DType::F32))
        },
    )
}

pub fn argsort_i32_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(workgroup_size, asc, "i32", "orderable_from_i32(src[i])")
}

pub fn argsort_i16_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    // i16 stored as u32 words (2 per word) is not the layout here: the host
    // uploads a materialized i16 buffer reinterpreted as i32 lanes.
    argsort_keyed_shader(workgroup_size, asc, "i32", "orderable_from_i16(src[i])")
}

pub fn argsort_u8_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(workgroup_size, asc, "u32", "orderable_from_u8(src[i])")
}

pub fn argsort_f16_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(workgroup_size, asc, "f32", "orderable_from_f32(src[i])")
}

pub fn argsort_bf16_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(workgroup_size, asc, "f32", "orderable_from_f32(src[i])")
}

pub fn argsort_f8e4m3_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_keyed_shader(
        workgroup_size,
        asc,
        "u32",
        "orderable_from_f8e4m3_bits(src[i])",
    )
}

fn argsort_merge_shader_for_type(
    workgroup_size: u32,
    asc: bool,
    src_type: &str,
    key_body: Option<&str>,
) -> Option<ShaderSource> {
    cached_shader(
        (54u8, workgroup_size, asc as u8, src_type, key_body),
        || {
            let source = get("argsort_merge.wgsl")?.source();
            let mut defines = vec!["WG_SIZE".to_string()];
            if asc {
                defines.push("ORDER == 0".to_string());
            }
            if key_body.is_some() {
                defines.push("KEY_FN".to_string());
            }
            let replacements = vec![
                ("WG_SIZE".to_string(), workgroup_size.to_string()),
                (
                    "ORDER".to_string(),
                    if asc {
                        "0".to_string()
                    } else {
                        "1".to_string()
                    },
                ),
                ("SRC_TYPE".to_string(), src_type.to_string()),
            ];
            let mut replacements = replacements;
            if let Some(body) = key_body {
                replacements.push(("KEY_BODY".to_string(), body.to_string()));
            }
            Some(preprocess(source, &defines, &replacements, DType::F32))
        },
    )
}

/// F32 merge pass. The key MUST be the orderable transform (sign flip), not
/// the raw bitcast: raw unsigned comparison orders negative floats above all
/// positives, which produced unsorted multi-tile output.
pub fn argsort_merge_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_merge_shader_for_type(
        workgroup_size,
        asc,
        "f32",
        Some("(bitcast<u32>(src[i]) ^ select(0x80000000u, 0xFFFFFFFFu, (bitcast<u32>(src[i]) & 0x80000000u) != 0u))"),
    )
}

/// U32 merge pass (also serves U8 keys widened to u32 words: identity order).
pub fn argsort_u32_merge_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    argsort_merge_shader_for_type(workgroup_size, asc, "u32", None)
}

/// F8E4M3 merge pass: storage is one f8 byte per u32 word; the key decodes
/// the byte and applies the orderable transform (see KEY_F8E4M3 helpers in
/// argsort_merge.wgsl).
pub fn argsort_f8e4m3_merge_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    cached_shader((55u8, workgroup_size, asc as u8), || {
        let source = get("argsort_merge.wgsl")?.source();
        let mut defines = vec![
            "WG_SIZE".to_string(),
            "KEY_FN".to_string(),
            "KEY_F8E4M3".to_string(),
        ];
        if asc {
            defines.push("ORDER == 0".to_string());
        }
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            (
                "ORDER".to_string(),
                if asc {
                    "0".to_string()
                } else {
                    "1".to_string()
                },
            ),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            (
                "KEY_BODY".to_string(),
                "orderable_from_f32(decode_f8e4m3(src[i]))".to_string(),
            ),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Orderable-key merge pass for widened integer keys (i32 words with sign
/// flip) — mirrors argsort_keyed_shader's key construction.
pub fn argsort_i32_merge_shader(workgroup_size: u32, asc: bool) -> Option<ShaderSource> {
    cached_shader((56u8, workgroup_size, asc as u8), || {
        let source = get("argsort_merge.wgsl")?.source();
        let mut defines = vec![
            "WG_SIZE".to_string(),
            "KEY_ORDERABLE".to_string(),
            "KEY_FN".to_string(),
        ];
        if asc {
            defines.push("ORDER == 0".to_string());
        }
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            (
                "ORDER".to_string(),
                if asc {
                    "0".to_string()
                } else {
                    "1".to_string()
                },
            ),
            ("SRC_TYPE".to_string(), "i32".to_string()),
            (
                "KEY_BODY".to_string(),
                "(bitcast<u32>(src[i]) ^ 0x80000000u)".to_string(),
            ),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn cumsum_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cumsum_shader_dtype(DType::F32, workgroup_size)
}

/// Last-dim cumsum for F32 (existing kernel) or native F16 (f32 accumulation,
/// f16 output).
pub fn cumsum_shader_dtype(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((10u8, dtype as u8, workgroup_size), || {
        let source = get("cumsum.wgsl")?.source();
        let mut defines = vec!["WG_SIZE".to_string()];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                replacements.push(("TYPE".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("TYPE".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

/// Last-dim cumsum over packed BF16 (f32 accumulation, atomic half-word store).
pub fn cumsum_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((74u8, workgroup_size), || {
        let source = get("cumsum_bf16.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Last-dim cumsum over packed F16 emulation (no `enable f16`; f32
/// accumulation, exact RNE encode + atomic half-word store).
pub fn cumsum_f16_emulated_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((78u8, workgroup_size), || {
        let source = get("cumsum_f16_emulated.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn softmax_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((11u8, workgroup_size), || {
        let source = get("soft_max.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Expand `#include "flash_attn_io.tmpl"`, apply the dtype define and
/// preprocess the flash-attention kernel family. `o_binding` is the output
/// buffer binding index (3 ext, 5 varlen, 6 paged); `dim_max` is the tiled
/// kernel's compile-time head-dim cap (64 or 128), absent for the other
/// kernels.
fn flash_attn_shader(
    tag: u8,
    name: &str,
    dtype: FlashAttnDType,
    o_binding: u32,
    dim_max: Option<u32>,
) -> Option<ShaderSource> {
    cached_shader((tag, dtype.tag(), o_binding, dim_max.unwrap_or(0)), || {
        let source = get(name)?.source().replace(
            "#include \"flash_attn_io.tmpl\"",
            get("flash_attn_io.tmpl")?.source(),
        );
        let defines = vec![dtype.define().to_string()];
        let mut replacements = vec![("O_BINDING".to_string(), o_binding.to_string())];
        if let Some(dim_max) = dim_max {
            replacements.push(("DIM_MAX_VAL".to_string(), format!("{dim_max}u")));
        }
        Some(preprocess(
            &source,
            &defines,
            &replacements,
            dtype.preprocess_dtype(),
        ))
    })
}

/// Tiled Flash Attention 2 (`flash_attn_tiled.wgsl`) for head_dim and
/// head_dim_v <= `dim_max` (64 or 128). Output binding is 3.
pub fn flash_attn_tiled_shader(dtype: FlashAttnDType, dim_max: u32) -> Option<ShaderSource> {
    if dim_max != 64 && dim_max != 128 {
        return None;
    }
    flash_attn_shader(90, "flash_attn_tiled.wgsl", dtype, 3, Some(dim_max))
}

/// Generic fallback Flash Attention (`flash_attn_simple.wgsl`) for head dims
/// over 128 or adapters without enough workgroup storage. One 64-lane
/// workgroup per Q row; each lane holds 8 f32 V accumulators. Host must
/// dispatch one workgroup per (batch, head, q_row). Output binding 3.
pub fn flash_attn_simple_shader(dtype: FlashAttnDType) -> Option<ShaderSource> {
    flash_attn_shader(91, "flash_attn_simple.wgsl", dtype, 3, None)
}

/// Variable-length Flash Attention (`flash_attn_varlen.wgsl`). Output
/// binding is 5 (after Q/K/V/cu_seq_q/cu_seq_k).
pub fn flash_attn_varlen_shader(dtype: FlashAttnDType) -> Option<ShaderSource> {
    flash_attn_shader(92, "flash_attn_varlen.wgsl", dtype, 5, None)
}

/// Paged-KV Flash Attention (`flash_attn_paged.wgsl`). Output binding is 6
/// (after Q/K/V/cu_seq_q/cu_seq_k/block_table).
pub fn flash_attn_paged_shader(dtype: FlashAttnDType) -> Option<ShaderSource> {
    flash_attn_shader(93, "flash_attn_paged.wgsl", dtype, 6, None)
}

pub fn rms_norm_mul_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((12u8, workgroup_size), || {
        let source = get("rms_norm_mul.wgsl")?.source();
        let defines = vec!["WG_SIZE".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn get_rows_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((13u8, workgroup_size), || {
        let source = get("get_rows.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec!["F32".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("BLOCK_SIZE".to_string(), "1".to_string()),
            ("SRC_TYPE".to_string(), "f32".to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

pub fn get_rows_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((17u8, workgroup_size), || {
        let source = get("get_rows.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec!["F16".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("BLOCK_SIZE".to_string(), "1".to_string()),
            ("SRC_TYPE".to_string(), "f16".to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F16))
    })
}

pub fn get_rows_u32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((44u8, workgroup_size), || {
        let source = get("get_rows.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec!["U32".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("BLOCK_SIZE".to_string(), "1".to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

pub fn set_rows_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((31u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec!["DST_F32".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "f32".to_string()),
            ("DST_INNER_TYPE".to_string(), "f32".to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn set_rows_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((32u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = Vec::new();
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "f16".to_string()),
            ("DST_INNER_TYPE".to_string(), "f16".to_string()),
            ("DST_TYPE".to_string(), "f16".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F16))
    })
}

pub fn set_rows_u32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((33u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = Vec::new();
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_INNER_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn set_rows_add_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((34u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec!["DST_F32".to_string(), "ADD".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "f32".to_string()),
            ("DST_INNER_TYPE".to_string(), "f32".to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Native f16 scatter-add (packed-half CAS). No F32 hub conversion.
pub fn set_rows_add_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((35u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec!["ADD".to_string(), "ADD_F16".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "f16".to_string()),
            ("DST_INNER_TYPE".to_string(), "f16".to_string()),
            ("DST_TYPE".to_string(), "f16".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F16))
    })
}

/// u32 scatter-add via native atomicAdd.
pub fn set_rows_add_u32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((36u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec!["ADD".to_string(), "ADD_U32".to_string()];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_INNER_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// u8 scatter-add: src is u8 elements (read as u32 words, lane extracted),
/// dst updated with byte-lane CAS on the containing u32 word.
pub fn set_rows_add_u8_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((37u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec![
            "ADD".to_string(),
            "ADD_U32".to_string(),
            "ADD_U8_MODE".to_string(),
        ];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_INNER_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// i64 scatter-add: two u32 words per element, wrapping atomicAdd pair (carry
/// derived from the old low word).
pub fn set_rows_add_i64_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((38u8, workgroup_size), || {
        let source = get("set_rows.wgsl")?.source();
        let defines = vec![
            "ADD".to_string(),
            "ADD_U32".to_string(),
            "ADD_I64_MODE".to_string(),
        ];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "vec2<u32>".to_string()),
            ("DST_INNER_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
            ("VEC_SIZE".to_string(), "1".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Packed-word scatter kernels (set_rows_packed.wgsl): bf16 / emulated f16 /
/// u8 / i64 destination words updated with word-level atomic RMW, no
/// `enable f16` (works on adapters without SHADER_F16).
fn set_rows_packed_shader(
    tag: u8,
    workgroup_size: u32,
    mode: &'static str,
    add: bool,
) -> Option<ShaderSource> {
    cached_shader((tag, workgroup_size), move || {
        let source = get("set_rows_packed.wgsl")?.source();
        let mut defines = vec![mode.to_string()];
        if add {
            defines.push("ADD".to_string());
        }
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// bf16 scatter_set: packed-u16 CAS half-word store (no F32 hub round-trip).
pub fn set_rows_set_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(80u8, workgroup_size, "MODE_BF16", false)
}

/// bf16 scatter_add: packed-u16 CAS add (f32 add + NaN-safe RNE bf16 encode).
pub fn set_rows_add_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(81u8, workgroup_size, "MODE_BF16", true)
}

/// f16 scatter_set for adapters without SHADER_F16: packed-u16 CAS store.
pub fn set_rows_set_f16_emulated_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(82u8, workgroup_size, "MODE_F16_EMU", false)
}

/// f16 scatter_add for adapters without SHADER_F16: packed-u16 CAS add with
/// bit-exact RNE f32->f16 encode.
pub fn set_rows_add_f16_emulated_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(83u8, workgroup_size, "MODE_F16_EMU", true)
}

/// u8 scatter_set: byte-lane CAS store on the containing u32 word.
pub fn set_rows_set_u8_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(84u8, workgroup_size, "MODE_U8", false)
}

/// i64 scatter_set: lo/hi word pair store with CAS + validation.
pub fn set_rows_set_i64_shader(workgroup_size: u32) -> Option<ShaderSource> {
    set_rows_packed_shader(85u8, workgroup_size, "MODE_I64", false)
}

/// Native f64 scatter_set (array<f64>; requires SHADER_F64).
pub fn set_rows_set_f64_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((86u8, workgroup_size), || {
        let source = get("set_rows_f64.wgsl")?.source();
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &[], &replacements, DType::F32))
    })
}

/// f64 scatter_add: bit-exact software binary64 add on the lo/hi atomic word
/// pair (no `enable f16`, no F32 hub round-trip).
pub fn set_rows_add_f64_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((87u8, workgroup_size), || {
        let source = get("set_rows_f64.wgsl")?.source();
        let defines = vec!["ADD".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn matmul_f32_shader() -> Option<ShaderSource> {
    cached_shader((39u8,), || {
        let source = get("mul_mat.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec!["FLOAT".to_string()];
        let replacements = vec![
            ("SRC0_TYPE".to_string(), "f32".to_string()),
            ("SRC1_TYPE".to_string(), "f32".to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

pub fn matmul_bf16_shader() -> Option<ShaderSource> {
    get_shader("mul_mat_bf16.wgsl")
}

pub fn matmul_f16_shader() -> Option<ShaderSource> {
    matmul_f16_shader_out(DType::F32)
}

/// Native F16 dense GEMM (`mul_mat.wgsl`) with the requested dst element type.
/// `dst_dtype == DType::F16` stores the f32 accumulator directly as an exact
/// round-to-nearest-even f16 (same bits as the former f32-dst + copy-cast path),
/// avoiding a full-size f32 dst allocation and conversion dispatch.
pub fn matmul_f16_shader_out(dst_dtype: DType) -> Option<ShaderSource> {
    cached_shader((40u8, dst_dtype as u8), || {
        let source = get("mul_mat.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let dst_type = match dst_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let mut defines = vec!["FLOAT".to_string()];
        if matches!(dst_dtype, DType::F16) {
            defines.push("DST_F16".to_string());
        }
        let replacements = vec![
            ("SRC0_TYPE".to_string(), "f16".to_string()),
            ("SRC1_TYPE".to_string(), "f16".to_string()),
            ("DST_TYPE".to_string(), dst_type.to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F16))
    })
}

pub fn matmul_f64_shader() -> Option<ShaderSource> {
    get_shader("mul_mat_f64.wgsl")
}

/// Dense m == 1 GEMV (decode-weight matmul fast path). Reads a contiguous [k, n]
/// RHS with unit column stride and a contiguous [1, k] LHS; one thread per output
/// column, f32 accumulation. `dtype` controls SRC_TYPE and whether `enable f16;`
/// is injected (preprocess strips it for F32).
pub fn gemv_shader(dtype: DType) -> Option<ShaderSource> {
    gemv_shader_out(dtype, DType::F32)
}

/// Native dense m == 1 GEMV (`gemv.wgsl`) with explicit dst element type.
/// `dst_dtype == DType::F16` writes the exact f16 rounding of the f32
/// accumulator directly, skipping the former f32 dst + conversion dispatch.
pub fn gemv_shader_out(src_dtype: DType, dst_dtype: DType) -> Option<ShaderSource> {
    cached_shader((41u8, src_dtype as u8, dst_dtype as u8), || {
        let src_type = match src_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let dst_type = match dst_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let source = get("gemv.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let mut defines = Vec::new();
        if matches!(dst_dtype, DType::F16) {
            defines.push("DST_F16".to_string());
        }
        let replacements = vec![
            ("SRC_TYPE".to_string(), src_type.to_string()),
            ("DST_TYPE".to_string(), dst_type.to_string()),
        ];
        let pre_dtype = if matches!(src_dtype, DType::F16) || matches!(dst_dtype, DType::F16) {
            DType::F16
        } else {
            DType::F32
        };
        Some(preprocess(&source, &defines, &replacements, pre_dtype))
    })
}

/// Dtype variant for the K-major m == 1 GEMV (`gemv_kmajor.wgsl`): F32,
/// native F16 (requires `SHADER_F16`), packed-u16 F16 emulation (no
/// `enable f16`), or packed-u16 BF16. Packed variants store the result in the
/// same packed dtype as the inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvKMajorDType {
    F32,
    F16,
    F16Emulated,
    BF16,
}

/// Output rows processed per workgroup by `gemv_kmajor.wgsl` (4 groups of 64
/// lanes, one 64-lane group per output row).
pub const GEMV_KMAJOR_ROWS_PER_WG: u32 = 4;

/// Fast K-major m == 1 GEMV: W is (k, n) with unit K stride (contiguous rows of
/// length k, the layout of a transposed `Linear` weight). One warp per output
/// row reduces over K with coalesced loads along K.
pub fn gemv_kmajor_shader(dtype: GemvKMajorDType) -> Option<ShaderSource> {
    cached_shader((43u8, dtype as u8), || {
        let source = get("gemv_kmajor.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let mut defines = Vec::new();
        let mut replacements = Vec::new();
        let pre_dtype = match dtype {
            GemvKMajorDType::F32 => {
                replacements.push(("SRC_TYPE".to_string(), "f32".to_string()));
                replacements.push(("DST_TYPE".to_string(), "f32".to_string()));
                DType::F32
            }
            GemvKMajorDType::F16 => {
                defines.push("DST_F16".to_string());
                replacements.push(("SRC_TYPE".to_string(), "f16".to_string()));
                replacements.push(("DST_TYPE".to_string(), "f16".to_string()));
                DType::F16
            }
            GemvKMajorDType::F16Emulated => {
                defines.push("GEMV_PACKED_F16".to_string());
                replacements.push(("SRC_TYPE".to_string(), "u32".to_string()));
                replacements.push(("DST_TYPE".to_string(), "u32".to_string()));
                DType::F32
            }
            GemvKMajorDType::BF16 => {
                defines.push("GEMV_PACKED_BF16".to_string());
                replacements.push(("SRC_TYPE".to_string(), "u32".to_string()));
                replacements.push(("DST_TYPE".to_string(), "u32".to_string()));
                DType::F32
            }
        };
        Some(preprocess(&source, &defines, &replacements, pre_dtype))
    })
}

/// Compacted index-select (gather) for dense F32/F16 sources that exceed a single
/// storage binding (index_select_map.wgsl). Dispatched once per source-row
/// segment: bindings are the segment's source rows, the full original ids
/// buffer, the full destination, and params with `row_start`/`row_end` so
/// threads skip ids outside the segment and write `dst[id * right_size + c]`.
/// `dtype` controls SRC_TYPE and f16 gating.
pub fn index_select_map_shader(dtype: DType) -> Option<ShaderSource> {
    cached_shader((42u8, dtype as u8), || {
        let src_type = match dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let source = get("index_select_map.wgsl")?.source();
        let replacements = vec![("SRC_TYPE".to_string(), src_type.to_string())];
        Some(preprocess(source, &[], &replacements, dtype))
    })
}

pub fn matmul_fast_tile_shape() -> (u32, u32, u32, u32, u32) {
    (
        MUL_MAT_TILE_M,
        MUL_MAT_TILE_N,
        MUL_MAT_WG_SIZE_M,
        MUL_MAT_WG_SIZE_N,
        MUL_MAT_REG_TILE_K_FLOAT,
    )
}

/// Warptile F32 GEMM: 64×64 output tile, BK=32, 128 threads (TM=4×TN=8).
/// Prefer for large dense F32 problems (m,n ≥ 64, k ≥ 64).
pub fn matmul_warptile_tile_shape() -> (u32, u32, u32) {
    // (BM along params.m / candle N, BN along params.n / candle M, BK)
    (64, 64, 32)
}

pub fn matmul_warptile_shader() -> Option<ShaderSource> {
    get_shader("mul_mat_warptile.wgsl")
}

/// Cooperative-matrix GEMM workgroup tile (f16 A/B → f32 C): 128×64 (m×n), K=16.
/// Sixteen warps each own two 16×16 C tiles along M. Prefer for large and
/// tall/wide shapes; mid squares use `*_64`.
pub fn matmul_coop_tile_shape() -> (u32, u32, u32) {
    (128, 64, 16)
}

/// Single-MMA-per-warp coop tile (64×64). Better for mid squares / residual.
pub fn matmul_coop_64_tile_shape() -> (u32, u32, u32) {
    (64, 64, 16)
}

pub fn matmul_coop_shader() -> Option<ShaderSource> {
    get_shader("mul_mat_coop.wgsl")
}

pub fn matmul_coop_64_shader() -> Option<ShaderSource> {
    get_shader("mul_mat_coop_64.wgsl")
}

/// Batched m == 1 GEMV (attention score/ctx shapes): C[b,i] = sum_k A[b,k]*B[b,i,k].
/// Single dispatch over all batches; port of the Vulkan `batched_gemv_f32.comp`.
pub fn batched_gemv_f32_shader() -> Option<ShaderSource> {
    get_shader("batched_gemv_f32.wgsl")
}

/// Natural-layout m == 1 CONTEXT GEMV: out[b,i] = sum_l A[b,l]*V[b,l,i], reading V
/// in its native (batch, l, head_dim) layout (no V^T materialization). Port of the
/// Vulkan `ctx_gemv_f32.comp`.
pub fn ctx_gemv_f32_shader() -> Option<ShaderSource> {
    get_shader("ctx_gemv_f32.wgsl")
}

/// Workgroup size of the context GEMV shader (256 = 8 l-slice warps x 32 lanes).
pub const CTX_GEMV_F32_WG_SIZE: u32 = 256;
/// Output columns (head_dim positions) handled per warp (coalesced read width).
pub const CTX_GEMV_F32_I_GROUP: u32 = 32;

/// Fused DECODE attention (single query token per head), GQA in-kernel, online
/// (flash) softmax over 64-position tiles. Replaces repeat_kv x2 + score GEMV +
/// softmax + ctx matmul with ONE dispatch. Reads K/V via strides taken from the
/// layouts so a `narrow`ed prefix of a grown KV-cache backing routes here.
pub fn fused_decode_attn_f32_shader() -> Option<ShaderSource> {
    get_shader("fused_decode_attn_f32.wgsl")
}

/// Workgroup size of the fused decode attention shader (one 128-thread group per
/// query head) and the positions-per-tile (online-softmax tile width).
pub const FUSED_DECODE_ATTN_WG_SIZE: u32 = 128;
pub const FUSED_DECODE_ATTN_BC: u32 = 64;

/// Workgroup size of the batched m == 1 GEMV shader (128 = 4 warps × 32 lanes).
pub const BATCHED_GEMV_F32_WG_SIZE: u32 = 128;
/// Number of output columns computed per workgroup (4 warps, one column each).
pub const BATCHED_GEMV_F32_OUTPUTS_PER_WG: u32 = 4;

pub fn matmul_fast_shader(dtype: DType, vectorized: bool) -> Option<ShaderSource> {
    matmul_fast_shader_out(dtype, vectorized, DType::F32)
}

/// Register-tiled dense GEMM (`mul_mat_reg_tile.wgsl`) with explicit dst
/// element type. For native F16 (`dtype == F16`) and `dst_dtype == F16`, the
/// f32 accumulator is rounded to exact f16 at the store, so no f32 dst temp or
/// conversion dispatch is needed.
pub fn matmul_fast_shader_out(
    dtype: DType,
    vectorized: bool,
    dst_dtype: DType,
) -> Option<ShaderSource> {
    cached_shader(
        (18u8, dtype as u8, vectorized as u8, dst_dtype as u8),
        || {
            let source = get("mul_mat_reg_tile.wgsl")?
                .source()
                .replace(
                    "#include \"common_decls.tmpl\"",
                    get("common_decls.tmpl")?.source(),
                )
                .replace(
                    "#include \"mul_mat_decls.tmpl\"",
                    get("mul_mat_decls.tmpl")?.source(),
                );
            let (inner_type, need_f16_enable) = match dtype {
                // Dense F32 uses f32 workgroup memory for full precision (FLOAT_ACC_SHMEM).
                DType::F32 => ("f32", false),
                // F16 path keeps the historical f16 shmem staging.
                DType::F16 => ("f16", true),
            };
            let mut defines = vec![
                if vectorized {
                    "VEC".to_string()
                } else {
                    "SCALAR".to_string()
                },
                "INIT_SRC0_SHMEM_FLOAT".to_string(),
                "INIT_SRC1_SHMEM_FLOAT".to_string(),
                "TILE_M".to_string(),
                "TILE_N".to_string(),
                "WORKGROUP_SIZE_M".to_string(),
                "WORKGROUP_SIZE_N".to_string(),
                "TILE_K".to_string(),
            ];
            if matches!(dtype, DType::F32) {
                defines.push("FLOAT_ACC_SHMEM".to_string());
            }
            if matches!(dtype, DType::F16) && matches!(dst_dtype, DType::F16) {
                defines.push("DST_F16".to_string());
            }
            let replacements = vec![
                ("SRC0_INNER_TYPE".to_string(), inner_type.to_string()),
                ("SRC1_INNER_TYPE".to_string(), inner_type.to_string()),
                ("TILE_M".to_string(), format!("{MUL_MAT_TILE_M}u")),
                ("TILE_N".to_string(), format!("{MUL_MAT_TILE_N}u")),
                (
                    "WORKGROUP_SIZE_M".to_string(),
                    format!("{MUL_MAT_WG_SIZE_M}u"),
                ),
                (
                    "WORKGROUP_SIZE_N".to_string(),
                    format!("{MUL_MAT_WG_SIZE_N}u"),
                ),
                ("TILE_K".to_string(), format!("{MUL_MAT_REG_TILE_K_FLOAT}u")),
            ];
            defines.push("TILE_M".to_string());
            defines.push("TILE_N".to_string());
            defines.push("WORKGROUP_SIZE_M".to_string());
            defines.push("WORKGROUP_SIZE_N".to_string());
            defines.push("TILE_K".to_string());
            // preprocess's dtype controls whether `enable f16;` is injected.
            let pre_dtype = if need_f16_enable {
                DType::F16
            } else {
                DType::F32
            };
            Some(preprocess(&source, &defines, &replacements, pre_dtype))
        },
    )
}

pub fn matvec_outputs_per_wg() -> u32 {
    QUANT_MUL_MAT_VEC_FLOAT_OUTPUTS_PER_WG
}

pub fn matvec_workgroup_size() -> u32 {
    QUANT_MUL_MAT_VEC_WG_SIZE
}

pub fn matvec_shader(dtype: DType, vectorized: bool, use_subgroups: bool) -> Option<ShaderSource> {
    cached_shader(
        (19u8, dtype as u8, vectorized as u8, use_subgroups as u8),
        || {
            let source = get("mul_mat_vec.wgsl")?.source().replace(
                "#include \"common_decls.tmpl\"",
                get("common_decls.tmpl")?.source(),
            );
            let inner_type = match dtype {
                DType::F32 => "f32",
                DType::F16 => "f16",
            };
            let mut defines = vec![
                if vectorized {
                    "VEC".to_string()
                } else {
                    "SCALAR".to_string()
                },
                if use_subgroups {
                    "USE_SUBGROUP_REDUCTION".to_string()
                } else {
                    "USE_WORKGROUP_REDUCTION".to_string()
                },
                "MUL_ACC_FLOAT".to_string(),
                "WG_SIZE".to_string(),
                "OUTPUTS_PER_WG".to_string(),
            ];
            let replacements = vec![
                ("WG_SIZE".to_string(), QUANT_MUL_MAT_VEC_WG_SIZE.to_string()),
                (
                    "OUTPUTS_PER_WG".to_string(),
                    QUANT_MUL_MAT_VEC_FLOAT_OUTPUTS_PER_WG.to_string(),
                ),
                ("SRC0_INNER_TYPE".to_string(), inner_type.to_string()),
                ("SRC1_INNER_TYPE".to_string(), inner_type.to_string()),
            ];
            if !matches!(dtype, DType::F16) {
                defines.retain(|define| define != "USE_SUBGROUP_REDUCTION");
            }
            Some(preprocess(&source, &defines, &replacements, dtype))
        },
    )
}

fn quantized_shader_config(dtype: QuantizedDType) -> (Vec<String>, &'static str, &'static str) {
    match dtype {
        QuantizedDType::Q4_0 => (
            vec![
                "Q4_0".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "32",
        ),
        QuantizedDType::Q4_1 => (
            vec![
                "Q4_1".to_string(),
                "Q4_1_T".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q4_1",
            "32",
        ),
        QuantizedDType::Q5_0 => (
            vec![
                "Q5_0".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "32",
        ),
        QuantizedDType::Q5_1 => (
            vec![
                "Q5_1".to_string(),
                "Q5_1_T".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q5_1",
            "32",
        ),
        QuantizedDType::Q8_0 => (
            vec![
                "Q8_0".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "32",
        ),
        QuantizedDType::Q8_1 => (
            vec![
                "Q8_1".to_string(),
                "Q8_1_T".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q8_1",
            "32",
        ),
        QuantizedDType::Q2_K => (
            vec![
                "Q2_K".to_string(),
                "Q2_K_T".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q2_K",
            "256",
        ),
        QuantizedDType::Q3_K => (
            vec![
                "Q3_K".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "256",
        ),
        QuantizedDType::Q4_K => (
            vec![
                "Q4_K".to_string(),
                "Q4_K_T".to_string(),
                "Q4_K_SCALE_MIN".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q4_K",
            "256",
        ),
        QuantizedDType::Q5_K => (
            vec![
                "Q5_K".to_string(),
                "Q5_K_T".to_string(),
                "Q5_K_SCALE_MIN".to_string(),
                "BYTE_HELPERS".to_string(),
            ],
            "q5_K",
            "256",
        ),
        QuantizedDType::Q6_K => (
            vec![
                "Q6_K".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "256",
        ),
        QuantizedDType::Q8_K => (
            vec![
                "Q8_K".to_string(),
                "BYTE_HELPERS".to_string(),
                "U32_DEQUANT_HELPERS".to_string(),
            ],
            "u32",
            "256",
        ),
    }
}

fn quantized_mul_acc_define(dtype: QuantizedDType) -> &'static str {
    match dtype {
        QuantizedDType::Q4_0 => "MUL_ACC_Q4_0",
        QuantizedDType::Q4_1 => "MUL_ACC_Q4_1",
        QuantizedDType::Q5_0 => "MUL_ACC_Q5_0",
        QuantizedDType::Q5_1 => "MUL_ACC_Q5_1",
        QuantizedDType::Q8_0 => "MUL_ACC_Q8_0",
        QuantizedDType::Q8_1 => "MUL_ACC_Q8_1",
        QuantizedDType::Q2_K => "MUL_ACC_Q2_K",
        QuantizedDType::Q3_K => "MUL_ACC_Q3_K",
        QuantizedDType::Q4_K => "MUL_ACC_Q4_K",
        QuantizedDType::Q5_K => "MUL_ACC_Q5_K",
        QuantizedDType::Q6_K => "MUL_ACC_Q6_K",
        QuantizedDType::Q8_K => "MUL_ACC_Q8_K",
    }
}

pub fn quantized_matvec_outputs_per_wg(dtype: QuantizedDType) -> u32 {
    match dtype {
        QuantizedDType::Q2_K
        | QuantizedDType::Q3_K
        | QuantizedDType::Q4_K
        | QuantizedDType::Q5_K
        | QuantizedDType::Q6_K
        | QuantizedDType::Q8_K => QUANT_MUL_MAT_VEC_K_Q_OUTPUTS_PER_WG,
        _ => QUANT_MUL_MAT_VEC_LEGACY_Q_OUTPUTS_PER_WG,
    }
}

pub fn quantized_matvec_workgroup_size() -> u32 {
    QUANT_MUL_MAT_VEC_WG_SIZE
}

pub fn quantized_matmul_fast_tile_shape() -> (u32, u32, u32, u32, u32) {
    (
        QUANT_MUL_MAT_TILE_M,
        QUANT_MUL_MAT_TILE_N,
        QUANT_MUL_MAT_WG_SIZE_M,
        QUANT_MUL_MAT_WG_SIZE_N,
        QUANT_MUL_MAT_REG_TILE_K_QUANT,
    )
}

pub fn quantized_matmul_shader(dtype: QuantizedDType, rhs_dtype: DType) -> Option<ShaderSource> {
    cached_shader((57u8, dtype as u8, rhs_dtype as u8), || {
        let source = get("mul_mat.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let (mut defines, src0_type, _) = quantized_shader_config(dtype);
        defines.push("DECLARE_BYTE_LOADERS_SRC0".to_string());
        let src1_type = match rhs_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let replacements = vec![
            ("SRC0_TYPE".to_string(), src0_type.to_string()),
            ("SRC1_TYPE".to_string(), src1_type.to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, rhs_dtype))
    })
}

pub fn quantized_matvec_shader(dtype: QuantizedDType, rhs_dtype: DType) -> Option<ShaderSource> {
    quantized_matvec_shader_ex(dtype, rhs_dtype, 0)
}

/// Folded-A-side variant of [`quantized_matvec_shader`]: `fold_act_q8_k`
/// selects the BlockQ8K grid (per-256, signed extreme) for the k-quants; the
/// other grid is Q8_1 (per-32, f16 scale).
pub fn quantized_matvec_shader_folded(
    dtype: QuantizedDType,
    rhs_dtype: DType,
    fold_act_q8_k: bool,
) -> Option<ShaderSource> {
    quantized_matvec_shader_ex(dtype, rhs_dtype, if fold_act_q8_k { 2 } else { 1 })
}

fn quantized_matvec_shader_ex(
    dtype: QuantizedDType,
    rhs_dtype: DType,
    fold_act: u8,
) -> Option<ShaderSource> {
    cached_shader((2u8, dtype as u8, rhs_dtype as u8, fold_act), || {
        let source = get("mul_mat_vec.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let outputs_per_wg = quantized_matvec_outputs_per_wg(dtype);
        let mut defines = vec![
            "SCALAR".to_string(),
            // Naga (wgpu 29) does not implement `enable subgroups;`, and the
            // `enable -extension` validation rejects any shader declaring it, so the
            // subgroup-reduction branch (USE_SUBGROUP_REDUCTION) below cannot be used
            // on this backend. Use the portable 8-barrier workgroup tree instead (the
            // llama.cpp / wgpu-llm subgroup option is unavailable here).
            "USE_WORKGROUP_REDUCTION".to_string(),
            "BYTE_HELPERS".to_string(),
            "U32_DEQUANT_HELPERS".to_string(),
            "DECLARE_BYTE_LOADERS_SRC0".to_string(),
            quantized_mul_acc_define(dtype).to_string(),
        ];
        match fold_act {
            1 => defines.push("FOLDED_ACT_Q8_1".to_string()),
            2 => defines.push("FOLDED_ACT_Q8_K".to_string()),
            _ => {}
        }
        let src1_type = match rhs_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let replacements = vec![
            ("WG_SIZE".to_string(), QUANT_MUL_MAT_VEC_WG_SIZE.to_string()),
            ("OUTPUTS_PER_WG".to_string(), outputs_per_wg.to_string()),
            ("SRC0_TYPE".to_string(), "u32".to_string()),
            ("SRC1_TYPE".to_string(), src1_type.to_string()),
            ("SRC0_INNER_TYPE".to_string(), "u32".to_string()),
            ("SRC1_INNER_TYPE".to_string(), src1_type.to_string()),
        ];
        defines.push("WG_SIZE".to_string());
        defines.push("OUTPUTS_PER_WG".to_string());
        Some(preprocess(&source, &defines, &replacements, rhs_dtype))
    })
}

pub fn quantized_matmul_fast_shader(
    dtype: QuantizedDType,
    rhs_dtype: DType,
) -> Option<ShaderSource> {
    quantized_matmul_fast_shader_ex(dtype, rhs_dtype, 0)
}

/// Folded-A-side variant of [`quantized_matmul_fast_shader`]: `fold_act_q8_k`
/// selects the BlockQ8K grid (per-256, signed extreme) for the k-quants; the
/// other grid is Q8_1 (per-32, f16 scale).
pub fn quantized_matmul_fast_shader_folded(
    dtype: QuantizedDType,
    rhs_dtype: DType,
    fold_act_q8_k: bool,
) -> Option<ShaderSource> {
    quantized_matmul_fast_shader_ex(dtype, rhs_dtype, if fold_act_q8_k { 2 } else { 1 })
}

fn quantized_matmul_fast_shader_ex(
    dtype: QuantizedDType,
    rhs_dtype: DType,
    fold_act: u8,
) -> Option<ShaderSource> {
    cached_shader((3u8, dtype as u8, rhs_dtype as u8, fold_act), || {
        let source = get("mul_mat_reg_tile.wgsl")?
            .source()
            .replace(
                "#include \"common_decls.tmpl\"",
                get("common_decls.tmpl")?.source(),
            )
            .replace(
                "#include \"mul_mat_decls.tmpl\"",
                get("mul_mat_decls.tmpl")?.source(),
            );
        let mut defines = vec![
            "SCALAR".to_string(),
            "BYTE_HELPERS".to_string(),
            "U32_DEQUANT_HELPERS".to_string(),
            "DECLARE_BYTE_LOADERS_SRC0".to_string(),
            quantized_mul_acc_define(dtype).to_string(),
            quantized_mul_mat_id_init_define(dtype).to_string(),
            "INIT_SRC1_SHMEM_FLOAT".to_string(),
            // Full-precision f32 workgroup cache for the dequantized weights. The
            // CPU/CUDA/llama.cpp reference dequantizes K-quants at f32 precision
            // (int nibble * f32 d, endpoint-scaled per 64-wide group); demoting the
            // dequantized weights to f16 shmem rounds `d * sc` per element, which is
            // a FIXED (weight-only) perturbation that compounds through the residual
            // stream across layers. Q8_1 already used FLOAT_ACC_SHMEM (67e07ec5
            // mirror); extend the same path to every quantized dtype.
            "FLOAT_ACC_SHMEM".to_string(),
        ];
        match fold_act {
            1 => defines.push("FOLDED_ACT_Q8_1".to_string()),
            2 => defines.push("FOLDED_ACT_Q8_K".to_string()),
            _ => {}
        }
        let src1_type = match rhs_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let replacements = vec![
            ("SRC0_TYPE".to_string(), "u32".to_string()),
            ("SRC1_TYPE".to_string(), src1_type.to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
            ("SRC0_INNER_TYPE".to_string(), "u32".to_string()),
            ("SRC1_INNER_TYPE".to_string(), src1_type.to_string()),
            ("TILE_M".to_string(), format!("{QUANT_MUL_MAT_TILE_M}u")),
            ("TILE_N".to_string(), format!("{QUANT_MUL_MAT_TILE_N}u")),
            (
                "WORKGROUP_SIZE_M".to_string(),
                format!("{QUANT_MUL_MAT_WG_SIZE_M}u"),
            ),
            (
                "WORKGROUP_SIZE_N".to_string(),
                format!("{QUANT_MUL_MAT_WG_SIZE_N}u"),
            ),
            (
                "TILE_K".to_string(),
                format!("{QUANT_MUL_MAT_REG_TILE_K_QUANT}u"),
            ),
        ];
        defines.push("TILE_M".to_string());
        defines.push("TILE_N".to_string());
        defines.push("WORKGROUP_SIZE_M".to_string());
        defines.push("WORKGROUP_SIZE_N".to_string());
        defines.push("TILE_K".to_string());
        Some(preprocess(&source, &defines, &replacements, rhs_dtype))
    })
}

pub fn quantized_get_rows_f32_shader(
    dtype: QuantizedDType,
    workgroup_size: u32,
) -> Option<ShaderSource> {
    cached_shader((20u8, dtype as u8, workgroup_size), || {
        let source = get("get_rows.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let (mut defines, src_type, block_size) = quantized_shader_config(dtype);
        defines.push("DECLARE_BYTE_LOADERS_SRC".to_string());
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("BLOCK_SIZE".to_string(), block_size.to_string()),
            ("SRC_TYPE".to_string(), src_type.to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

/// No-ids block dequantize for quantized weights: one invocation per quantized
/// block, flat f32 destination. Reuses the `get_rows.wgsl` block decoders with
/// the `DEQUANTIZE_ONLY` entry point; f16-free (unpack2x16float scales), so it
/// runs on adapters without `SHADER_F16`.
pub fn quantized_dequantize_f32_shader(
    dtype: QuantizedDType,
    workgroup_size: u32,
) -> Option<ShaderSource> {
    cached_shader((75u8, dtype as u8, workgroup_size), || {
        let source = get("get_rows.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let (mut defines, src_type, block_size) = quantized_shader_config(dtype);
        defines.push("DECLARE_BYTE_LOADERS_SRC".to_string());
        defines.push("DEQUANTIZE_ONLY".to_string());
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("BLOCK_SIZE".to_string(), block_size.to_string()),
            ("SRC_TYPE".to_string(), src_type.to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

fn quantized_mul_mat_id_init_define(dtype: QuantizedDType) -> &'static str {
    match dtype {
        QuantizedDType::Q4_0 => "INIT_SRC0_SHMEM_Q4_0",
        QuantizedDType::Q4_1 => "INIT_SRC0_SHMEM_Q4_1",
        QuantizedDType::Q5_0 => "INIT_SRC0_SHMEM_Q5_0",
        QuantizedDType::Q5_1 => "INIT_SRC0_SHMEM_Q5_1",
        QuantizedDType::Q8_0 => "INIT_SRC0_SHMEM_Q8_0",
        QuantizedDType::Q8_1 => "INIT_SRC0_SHMEM_Q8_1",
        QuantizedDType::Q2_K => "INIT_SRC0_SHMEM_Q2_K",
        QuantizedDType::Q3_K => "INIT_SRC0_SHMEM_Q3_K",
        QuantizedDType::Q4_K => "INIT_SRC0_SHMEM_Q4_K",
        QuantizedDType::Q5_K => "INIT_SRC0_SHMEM_Q5_K",
        QuantizedDType::Q6_K => "INIT_SRC0_SHMEM_Q6_K",
        QuantizedDType::Q8_K => "INIT_SRC0_SHMEM_Q8_K",
    }
}

pub fn quantized_mul_mat_id_gather_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((21u8, workgroup_size), || {
        let source = get("mul_mat_id_gather.wgsl")?.source();
        let defines = Vec::new();
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn quantized_mul_mat_id_shader(
    dtype: QuantizedDType,
    rhs_dtype: DType,
) -> Option<ShaderSource> {
    cached_shader((22u8, dtype as u8, rhs_dtype as u8), || {
        let source = get("mul_mat_id.wgsl")?
            .source()
            .replace(
                "#include \"common_decls.tmpl\"",
                get("common_decls.tmpl")?.source(),
            )
            .replace(
                "#include \"mul_mat_decls.tmpl\"",
                get("mul_mat_decls.tmpl")?.source(),
            );
        let (mut defines, _, _) = quantized_shader_config(dtype);
        defines.push("MUL_MAT_ID".to_string());
        defines.push("SCALAR".to_string());
        defines.push("BYTE_HELPERS".to_string());
        defines.push("DECLARE_BYTE_LOADERS_SRC0".to_string());
        defines.push("INIT_SRC1_SHMEM_FLOAT".to_string());
        defines.push("U32_DEQUANT_HELPERS".to_string());
        defines.push(quantized_mul_mat_id_init_define(dtype).to_string());
        // Full f32 shmem + accumulator for the routed-expert GEMM. The legacy
        // f16 accumulator drops ~7% relative at k=1024 (f16 mantissa over a
        // long reduction), which compounds over 48 MoE layers and drives greedy
        // decode into degenerate repetition. f32 matches the dense/CUDA
        // reference accumulation precision and restores coherent output.
        defines.push("FLOAT_ACC_SHMEM".to_string());
        defines.push("TILE_M".to_string());
        defines.push("TILE_N".to_string());
        defines.push("WORKGROUP_SIZE_M".to_string());
        defines.push("WORKGROUP_SIZE_N".to_string());
        defines.push("TILE_K".to_string());

        let src1_type = match rhs_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
        };
        let replacements = vec![
            ("SRC0_TYPE".to_string(), "u32".to_string()),
            ("SRC1_TYPE".to_string(), src1_type.to_string()),
            ("SRC0_INNER_TYPE".to_string(), "u32".to_string()),
            ("SRC1_INNER_TYPE".to_string(), src1_type.to_string()),
            ("DST_TYPE".to_string(), "f32".to_string()),
            ("TILE_M".to_string(), "4u".to_string()),
            ("TILE_N".to_string(), "4u".to_string()),
            ("TILE_K".to_string(), "32u".to_string()),
            ("WORKGROUP_SIZE_M".to_string(), "8u".to_string()),
            ("WORKGROUP_SIZE_N".to_string(), "8u".to_string()),
        ];
        Some(preprocess(&source, &defines, &replacements, rhs_dtype))
    })
}

pub fn conv2d_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((45u8, workgroup_size), || {
        let source = get("conv2d.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec![
            "WEIGHT_F32".to_string(),
            "INPUT_F32".to_string(),
            "OUTPUT_F32".to_string(),
        ];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

/// Native F16 conv2d/conv1d (CUDA parity: f16 in, f32 accumulate, f16 out).
pub fn conv2d_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((46u8, workgroup_size), || {
        let source = get("conv2d.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec![
            "WEIGHT_F16".to_string(),
            "INPUT_F16".to_string(),
            "OUTPUT_F16".to_string(),
        ];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(&source, &defines, &replacements, DType::F16))
    })
}

/// Native BF16 conv2d/conv1d (CUDA parity: bf16 in, f32 accumulate, bf16 out;
/// packed two-per-u32-word storage with atomic output word merge).
pub fn conv2d_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((47u8, workgroup_size), || {
        let source = get("conv2d.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec![
            "WEIGHT_BF16".to_string(),
            "INPUT_BF16".to_string(),
            "OUTPUT_BF16".to_string(),
        ];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        // BF16 uses only u32 bit-twiddling, no f16 scalar types: strip the f16
        // enable so the shader also compiles on adapters without SHADER_F16.
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

pub fn im2col_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((48u8, workgroup_size), || {
        let source = get("im2col.wgsl")?.source().replace(
            "#include \"common_decls.tmpl\"",
            get("common_decls.tmpl")?.source(),
        );
        let defines = vec!["INPUT_F32".to_string(), "OUTPUT_F32".to_string()];
        let replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        Some(preprocess(&source, &defines, &replacements, DType::F32))
    })
}

fn pool_shader(workgroup_size: u32, avg: bool, dtype: DType) -> Option<ShaderSource> {
    cached_shader((49u8, workgroup_size, avg as u8, dtype as u8), || {
        let source = get("pool.wgsl")?.source();
        let mut defines = vec![
            "WG_SIZE".to_string(),
            if avg { "POOL_AVG" } else { "POOL_MAX" }.to_string(),
        ];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("SRC_F32".to_string());
                defines.push("DST_F32".to_string());
                replacements.push(("SRC_TYPE".to_string(), "f32".to_string()));
                replacements.push(("DST_TYPE".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("SRC_F16".to_string());
                defines.push("DST_F16".to_string());
                replacements.push(("SRC_TYPE".to_string(), "f16".to_string()));
                replacements.push(("DST_TYPE".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

/// BF16 2D pool: tensors are u32 words with two BF16 halves per word; the
/// shader decodes to f32, reduces there, and CAS-writes the halves back.
fn pool_bf16_shader(workgroup_size: u32, avg: bool) -> Option<ShaderSource> {
    cached_shader((50u8, workgroup_size, avg as u8), || {
        let source = get("pool.wgsl")?.source();
        let defines = vec![
            "WG_SIZE".to_string(),
            if avg { "POOL_AVG" } else { "POOL_MAX" }.to_string(),
            "SRC_BF16".to_string(),
            "DST_BF16".to_string(),
        ];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

pub fn pool_max_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_shader(workgroup_size, false, DType::F32)
}

pub fn pool_max_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_shader(workgroup_size, false, DType::F16)
}

pub fn pool_max_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_bf16_shader(workgroup_size, false)
}

pub fn pool_avg_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_shader(workgroup_size, true, DType::F32)
}

pub fn pool_avg_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_shader(workgroup_size, true, DType::F16)
}

pub fn pool_avg_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    pool_bf16_shader(workgroup_size, true)
}

/// Native gather conv_transpose2d: one thread per output element, f32
/// accumulation, native dtype in/out. `dtype` selects SRC/DST types (BF16 is
/// packed u32 with CAS stores) and whether `enable f16;` survives preprocess.
fn conv_transpose2d_shader(workgroup_size: u32, dtype: DType) -> Option<ShaderSource> {
    let source = get("conv_transpose2d.wgsl")?.source();
    let (src_type, src_define) = match dtype {
        DType::F32 => ("f32", "SRC_F32"),
        DType::F16 => ("f16", "SRC_F16"),
    };
    let tag = (
        match src_define {
            "SRC_F32" => 24u8,
            _ => 25u8,
        },
        workgroup_size,
    );
    cached_shader(tag, || {
        let defines = vec![
            "WG_SIZE".to_string(),
            src_define.to_string(),
            src_define.replace("SRC_", "DST_"),
        ];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), src_type.to_string()),
            ("DST_TYPE".to_string(), src_type.to_string()),
        ];
        Some(preprocess(source, &defines, &replacements, dtype))
    })
}

pub fn conv_transpose2d_f32_shader(workgroup_size: u32) -> Option<ShaderSource> {
    conv_transpose2d_shader(workgroup_size, DType::F32)
}

pub fn conv_transpose2d_f16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    conv_transpose2d_shader(workgroup_size, DType::F16)
}

pub fn conv_transpose2d_bf16_shader(workgroup_size: u32) -> Option<ShaderSource> {
    let tag = (26u8, workgroup_size);
    cached_shader(tag, || {
        let source = get("conv_transpose2d.wgsl")?.source();
        let defines = vec![
            "WG_SIZE".to_string(),
            "SRC_BF16".to_string(),
            "DST_BF16".to_string(),
        ];
        let replacements = vec![
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
            ("SRC_TYPE".to_string(), "u32".to_string()),
            ("DST_TYPE".to_string(), "u32".to_string()),
        ];
        // Only u32 bit-twiddling, no f16 scalar types: strip the f16 enable so
        // the shader compiles on adapters without SHADER_F16.
        Some(preprocess(source, &defines, &replacements, DType::F32))
    })
}

/// Shared native-dtype upsample variant: `mode` is one of NEAREST1D/NEAREST2D/
/// BILINEAR2D, `src_type` is the WGSL storage element type ("f32"/"f16"/"u32"
/// for bf16). `SRC_TYPE` is replaced token-wise and the matching SRC_F32/
/// SRC_F16/SRC_BF16 `#ifdef` is enabled so the shader's load/store helpers
/// (and `enable f16` for the F16 variant) are selected consistently.
fn upsample_shader(mode: &str, src_type: &str, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((51u8, mode, src_type, workgroup_size), || {
        let source = get("upsample.wgsl")?.source();
        let dtype_def = match src_type {
            "f32" => "SRC_F32",
            "f16" => "SRC_F16",
            _ => "SRC_BF16",
        };
        let defines = vec![
            mode.to_string(),
            dtype_def.to_string(),
            "WG_SIZE".to_string(),
        ];
        let replacements = vec![
            ("SRC_TYPE".to_string(), src_type.to_string()),
            ("WG_SIZE".to_string(), workgroup_size.to_string()),
        ];
        let pre_dtype = if src_type == "f16" {
            DType::F16
        } else {
            DType::F32
        };
        Some(preprocess(source, &defines, &replacements, pre_dtype))
    })
}

/// Native nearest1d upsample. `src_type` = "f32" | "f16" | "u32" (bf16 halves).
pub fn upsample_nearest1d_shader(workgroup_size: u32, src_type: &str) -> Option<ShaderSource> {
    upsample_shader("NEAREST1D", src_type, workgroup_size)
}

/// Native nearest2d upsample. `src_type` = "f32" | "f16" | "u32" (bf16 halves).
pub fn upsample_nearest2d_shader(workgroup_size: u32, src_type: &str) -> Option<ShaderSource> {
    upsample_shader("NEAREST2D", src_type, workgroup_size)
}

/// Native bilinear2d upsample (per-axis host weights, interpolation in f32).
/// `src_type` = "f32" | "f16" | "u32" (bf16 halves).
pub fn upsample_bilinear2d_shader(workgroup_size: u32, src_type: &str) -> Option<ShaderSource> {
    upsample_shader("BILINEAR2D", src_type, workgroup_size)
}

pub fn fill_inplace_shader(dtype: DType, workgroup_size: u32) -> Option<ShaderSource> {
    cached_shader((43u8, dtype as u8, workgroup_size), || {
        let mut defines = vec![
            "WG_SIZE".to_string(),
            "INPLACE".to_string(),
            UnaryOp::Fill.define().to_string(),
        ];
        let mut replacements = vec![("WG_SIZE".to_string(), workgroup_size.to_string())];
        match dtype {
            DType::F32 => {
                defines.push("TYPE_F32".to_string());
                replacements.push(("TYPE".to_string(), "f32".to_string()));
            }
            DType::F16 => {
                defines.push("TYPE_F16".to_string());
                replacements.push(("TYPE".to_string(), "f16".to_string()));
            }
        }
        Some(preprocess(
            UNARY_WGSL.source(),
            &defines,
            &replacements,
            dtype,
        ))
    })
}

pub fn quantize_q8_1_shader() -> Option<ShaderSource> {
    get_shader("quantize_q8_1.wgsl")
}

pub fn quantize_q8_1_roundtrip_shader() -> Option<ShaderSource> {
    get_shader("quantize_q8_1_roundtrip.wgsl")
}

pub fn quantize_q8_k_roundtrip_shader() -> Option<ShaderSource> {
    get_shader("quantize_q8_k_roundtrip.wgsl")
}

pub fn quantize_q8_0_shader() -> Option<ShaderSource> {
    get_shader("quantize_q8_0.wgsl")
}

pub fn quantize_q4_0_shader() -> Option<ShaderSource> {
    get_shader("quantize_q4_0.wgsl")
}

pub fn quantize_q4_1_shader() -> Option<ShaderSource> {
    get_shader("quantize_q4_1.wgsl")
}

pub fn quantize_q5_0_shader() -> Option<ShaderSource> {
    get_shader("quantize_q5_0.wgsl")
}

pub fn quantize_q5_1_shader() -> Option<ShaderSource> {
    get_shader("quantize_q5_1.wgsl")
}

pub fn dequant_nvfp4_shader() -> Option<ShaderSource> {
    get_shader("dequant_nvfp4.wgsl")
}

pub fn dequant_mxfp4_shader() -> Option<ShaderSource> {
    get_shader("dequant_mxfp4.wgsl")
}

#[derive(Clone, Copy)]
struct Cond {
    parent_active: bool,
    this_active: bool,
    branch_taken: bool,
}

fn preprocess(
    source: &str,
    defines: &[String],
    replacements: &[(String, String)],
    dtype: DType,
) -> String {
    let mut out = String::new();
    let mut stack: Vec<Cond> = Vec::new();
    let mut local_replacements = replacements.to_vec();

    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed.strip_prefix("#ifdef ") {
            let active = is_active(&stack);
            let cond = defines.iter().any(|d| d == name.trim());
            stack.push(Cond {
                parent_active: active,
                this_active: active && cond,
                branch_taken: active && cond,
            });
            continue;
        }
        if let Some(name) = trimmed.strip_prefix("#ifndef ") {
            let active = is_active(&stack);
            let cond = !defines.iter().any(|d| d == name.trim());
            stack.push(Cond {
                parent_active: active,
                this_active: active && cond,
                branch_taken: active && cond,
            });
            continue;
        }
        if let Some(expr) = trimmed.strip_prefix("#if ") {
            let active = is_active(&stack);
            let cond = eval_expr(expr, defines);
            stack.push(Cond {
                parent_active: active,
                this_active: active && cond,
                branch_taken: active && cond,
            });
            continue;
        }
        if let Some(expr) = trimmed.strip_prefix("#elif ") {
            if let Some(top) = stack.last_mut() {
                let cond = top.parent_active && !top.branch_taken && eval_expr(expr, defines);
                top.this_active = cond;
                top.branch_taken |= cond;
            }
            continue;
        }
        if trimmed == "#else" || trimmed.starts_with("#else ") {
            if let Some(top) = stack.last_mut() {
                let cond = top.parent_active && !top.branch_taken;
                top.this_active = cond;
                top.branch_taken |= cond;
            }
            continue;
        }
        if trimmed == "#endif" || trimmed.starts_with("#endif ") {
            stack.pop();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#define ") {
            if is_active(&stack) {
                let mut parts = rest.splitn(2, char::is_whitespace);
                if let (Some(name), Some(value)) = (parts.next(), parts.next()) {
                    local_replacements.push((name.to_string(), value.trim().to_string()));
                }
            }
            continue;
        }
        if trimmed.starts_with("#") {
            continue;
        }
        if !is_active(&stack) {
            continue;
        }
        // Strip f16 enable for pure-F32 variants (portable + adapters without
        // shader-f16). Match loosely so BOM/whitespace cannot leave the line in.
        if matches!(dtype, DType::F32)
            && trimmed
                .trim_start_matches('\u{feff}')
                .starts_with("enable f16")
        {
            continue;
        }
        let mut expanded = line.to_string();
        for _ in 0..8 {
            let mut next = expanded.clone();
            for (name, value) in &local_replacements {
                next = replace_token(&next, name, value);
            }
            if next == expanded {
                break;
            }
            expanded = next;
        }
        out.push_str(&expanded);
        out.push('\n');
    }
    out
}

fn is_active(stack: &[Cond]) -> bool {
    stack.last().map(|cond| cond.this_active).unwrap_or(true)
}

fn eval_expr(expr: &str, defines: &[String]) -> bool {
    expr.split("||").any(|part| {
        let part = part.trim();
        if let Some(name) = part
            .strip_prefix("defined(")
            .and_then(|s| s.strip_suffix(')'))
        {
            defines.iter().any(|d| d == name)
        } else {
            defines.iter().any(|d| d == part)
        }
    })
}

fn replace_token(line: &str, name: &str, value: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut token = String::new();
    for ch in line.chars() {
        if ch == '_' || ch.is_ascii_alphanumeric() {
            token.push(ch);
        } else {
            if token == name {
                out.push_str(value);
            } else {
                out.push_str(&token);
            }
            token.clear();
            out.push(ch);
        }
    }
    if token == name {
        out.push_str(value);
    } else {
        out.push_str(&token);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{shader, BinaryOp, DType, ShaderOp, ShaderSource, UnaryOp};
    type PoolShaderFn = fn(u32) -> Option<ShaderSource>;

    #[test]
    fn cpy_template_has_float_to_int_sat_helpers() {
        let module = super::get("cpy.wgsl").expect("cpy.wgsl embedded");
        let src = module.source();
        assert!(src.contains("fn f32_to_i32_sat"), "missing i32 sat helper");
        assert!(src.contains("fn f32_to_u32_sat"), "missing u32 sat helper");
        assert!(
            src.contains("FLOAT_TO_INT_SAT_I32"),
            "missing i32 sat conversion branch"
        );
        assert!(
            src.contains("FLOAT_TO_INT_SAT_U32"),
            "missing u32 sat conversion branch"
        );
        assert!(src.contains("fn f32_is_nan"), "missing bitwise NaN guard");
    }

    #[test]
    fn preprocesses_rand_uniform_wgsl() {
        let source = super::rand_uniform_shader(DType::F32, 256).expect("rand_uniform f32");
        assert!(source.contains("splitmix64"));
        assert!(source.contains("@compute @workgroup_size(256)"));
    }

    #[test]
    fn preprocesses_rand_normal_wgsl() {
        let source = super::rand_normal_shader(DType::F32, 256).expect("rand_normal f32");
        assert!(source.contains("TWO_PI"));
        assert!(source.contains("log("));
    }

    #[test]
    fn preprocesses_unary_wgsl() {
        let source = shader(ShaderOp::Unary(UnaryOp::Relu), DType::F32, 256);
        assert!(source.contains("@compute @workgroup_size(256)"));
        assert!(source.contains("let res = select"));
        assert!(!source.contains("#ifdef"));
        assert!(!source.contains("#define"));
        assert!(!source.contains("TYPE("));
    }

    #[test]
    fn preprocesses_binary_wgsl() {
        let source = shader(ShaderOp::Binary(BinaryOp::Add), DType::F32, 256);
        assert!(source.contains("@compute @workgroup_size(256)"));
        assert!(source.contains("return a + b;"));
        assert!(!source.contains("#ifdef"));
        assert!(!source.contains("#define"));
        assert!(!source.contains("DataType"));
    }

    #[test]
    fn set_rows_add_f32_strips_f16_tokens() {
        let source = super::set_rows_add_f32_shader(256).expect("set_rows add f32");
        // Critical: no f16 *types/functions* without enable (naga panic).
        // enable line is stripped for F32; if a future path keeps it, still require no f16 tokens.
        assert!(
            !source.contains("atomic_add_f16"),
            "F32 scatter-add must not keep atomic_add_f16; head:\n{}",
            source.lines().take(30).collect::<Vec<_>>().join("\n")
        );
        // Avoid matching substring f16 inside identifiers like "atomic_add_f16" already checked.
        let has_f16_type = source.lines().any(|l| {
            let t = l.trim();
            t == "enable f16;"
                || t.contains(": f16")
                || t.contains("<f16>")
                || t.contains(" f16(")
                || t.contains("f16)")
        });
        assert!(
            !has_f16_type,
            "F32 scatter-add must not leave f16 types; head:\n{}",
            source.lines().take(40).collect::<Vec<_>>().join("\n")
        );
        assert!(source.contains("atomic_add_f32"));
    }

    #[test]
    fn set_rows_add_f16_keeps_f16_extension() {
        let source = super::set_rows_add_f16_shader(256).expect("set_rows add f16");
        assert!(source.contains("enable f16;"));
        assert!(source.contains("atomic_add_f16"));
        assert!(!source.contains("atomic_add_f32"));
    }

    #[test]
    fn set_rows_packed_shaders_have_no_f16_tokens() {
        let variants: [(&str, Option<ShaderSource>, &[&str]); 8] = [
            (
                "bf16 set",
                super::set_rows_set_bf16_shader(256),
                &["MODE_BF16", "atomic_set_half", "bf16_bits"],
            ),
            (
                "bf16 add",
                super::set_rows_add_bf16_shader(256),
                &["atomic_add_half", "bf16_bits", "bf16_to_f32"],
            ),
            (
                "f16 emu set",
                super::set_rows_set_f16_emulated_shader(256),
                &["atomic_set_half", "f32_to_f16_bits"],
            ),
            (
                "f16 emu add",
                super::set_rows_add_f16_emulated_shader(256),
                &["atomic_add_half", "f32_to_f16_bits"],
            ),
            (
                "u8 set",
                super::set_rows_set_u8_shader(256),
                &["atomic_set_u8"],
            ),
            (
                "u8 add",
                super::set_rows_add_u8_shader(256),
                &["atomic_add_u8", "& 0xFFu"],
            ),
            (
                "i64 set",
                super::set_rows_set_i64_shader(256),
                &["atomic_set_i64"],
            ),
            (
                "i64 add",
                super::set_rows_add_i64_shader(256),
                &["atomic_add_i64", "atomicAdd(&dst[w0]", "atomicAdd(&dst[w1]"],
            ),
        ];
        for (label, shader, needles) in variants {
            let source = shader.unwrap_or_else(|| panic!("{label} shader missing"));
            assert!(
                !source.lines().any(|l| l.trim() == "enable f16;"),
                "{label} must not enable f16"
            );
            assert_no_f16_type_tokens(&source, label);
            for needle in needles {
                assert!(
                    source.contains(needle),
                    "{label} missing expected helper `{needle}`"
                );
            }
        }
    }

    #[test]
    fn set_rows_f64_shaders_are_native_and_f16_free() {
        let set = super::set_rows_set_f64_shader(256).expect("f64 set shader");
        assert!(set.contains("array<f64>"));
        assert!(set.contains("dst[dst_pos] = src[src_pos]"));
        assert!(!set.contains("enable f64"), "naga rejects enable f64");
        assert!(!set.contains("f64_add_bits"));
        assert_no_f16_type_tokens(&set, "f64 set");

        let add = super::set_rows_add_f64_shader(256).expect("f64 add shader");
        assert!(add.contains("fn f64_add_bits"));
        assert!(add.contains("fn atomic_add_f64"));
        assert!(add.contains("atomic<u32>"));
        assert!(!add.contains("enable f64"), "naga rejects enable f64");
        assert_no_f16_type_tokens(&add, "f64 add");
    }

    #[test]
    fn test_quantized_mul_mat_id_shader() {
        use super::QuantizedDType::*;
        for dt in [
            Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
        ] {
            let s = super::quantized_mul_mat_id_shader(dt, DType::F32).expect("moe shader");
            assert!(
                s.contains("fn init_shmem_src0"),
                "Shader for {dt:?} missing init_shmem_src0"
            );
        }
    }

    fn assert_no_f16_type_tokens(source: &str, label: &str) {
        for (idx, line) in source.lines().enumerate() {
            let code = match line.find("//") {
                Some(pos) => &line[..pos],
                None => line,
            };
            let mut token = String::new();
            for ch in code.chars().chain(std::iter::once(' ')) {
                if ch == '_' || ch.is_ascii_alphanumeric() {
                    token.push(ch);
                } else {
                    assert!(
                        token != "f16",
                        "{label}: f16 type token at line {}: {line}",
                        idx + 1
                    );
                    token.clear();
                }
            }
        }
    }

    #[test]
    fn quantized_f32_activation_shaders_have_no_f16() {
        use super::QuantizedDType::*;
        for dt in [
            Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
        ] {
            let variants: [(&str, Option<ShaderSource>); 6] = [
                ("matmul", super::quantized_matmul_shader(dt, DType::F32)),
                ("matvec", super::quantized_matvec_shader(dt, DType::F32)),
                (
                    "matmul_fast",
                    super::quantized_matmul_fast_shader(dt, DType::F32),
                ),
                ("get_rows", super::quantized_get_rows_f32_shader(dt, 256)),
                (
                    "dequantize",
                    super::quantized_dequantize_f32_shader(dt, 256),
                ),
                (
                    "mul_mat_id",
                    super::quantized_mul_mat_id_shader(dt, DType::F32),
                ),
            ];
            for (name, shader) in variants {
                let source = shader.unwrap_or_else(|| panic!("{name} shader {dt:?} missing"));
                assert!(
                    !source.contains("enable f16"),
                    "{name} {dt:?} must not enable f16 for F32 activations"
                );
                assert_no_f16_type_tokens(&source, &format!("{name} {dt:?}"));
            }
            let f16_variant =
                super::quantized_matvec_shader(dt, DType::F16).expect("matvec f16 shader");
            assert!(
                f16_variant.contains("enable f16;"),
                "matvec f16 {dt:?} must keep enable f16"
            );
        }
    }

    #[test]
    fn folded_quantized_activation_shaders_preprocess_cleanly() {
        use super::QuantizedDType::*;
        for dt in [
            Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
        ] {
            for (name, shader) in [
                (
                    "matmul_fast_q8_1",
                    super::quantized_matmul_fast_shader_folded(dt, DType::F32, false),
                ),
                (
                    "matmul_fast_q8_k",
                    super::quantized_matmul_fast_shader_folded(dt, DType::F32, true),
                ),
                (
                    "matvec_q8_1",
                    super::quantized_matvec_shader_folded(dt, DType::F32, false),
                ),
                (
                    "matvec_q8_k",
                    super::quantized_matvec_shader_folded(dt, DType::F32, true),
                ),
            ] {
                let source = shader.unwrap_or_else(|| panic!("{name} {dt:?} missing"));
                assert!(!source.contains("#ifdef"), "{name} {dt:?}: leftover #ifdef");
                assert!(!source.contains("#endif"), "{name} {dt:?}: leftover #endif");
                assert!(
                    !source.contains("enable f16"),
                    "{name} {dt:?} must not enable f16 for F32 activations"
                );
                assert_no_f16_type_tokens(&source, &format!("{name} {dt:?}"));
            }
            let f16_mm = super::quantized_matmul_fast_shader_folded(dt, DType::F16, false)
                .expect("folded matmul f16");
            assert!(f16_mm.contains("enable f16;"));
            let f16_mv = super::quantized_matvec_shader_folded(dt, DType::F16, true)
                .expect("folded matvec f16");
            assert!(f16_mv.contains("enable f16;"));
        }
    }

    #[test]
    fn pool_f32_shader_resolves_types() {
        let shaders: &[(PoolShaderFn, &str)] = &[
            (super::pool_max_f32_shader, "POOL_MAX"),
            (super::pool_avg_f32_shader, "POOL_AVG"),
        ];
        for &(getter, op) in shaders {
            let s = getter(256).expect("pool f32");
            assert!(s.contains("@compute @workgroup_size(256)"));
            assert!(s.contains("array<f32>"), "f32 {op} must use f32 arrays");
            assert!(
                !s.contains("#ifdef"),
                "preprocessor must be resolved for {op}"
            );
            assert!(
                !s.contains("#endif"),
                "preprocessor must be resolved for {op}"
            );
            assert!(
                !s.contains("enable f16"),
                "f32 {op} must not keep enable f16"
            );
        }
    }

    #[test]
    fn pool_f16_shader_keeps_f16_extension() {
        let shaders: &[(PoolShaderFn, &str)] = &[
            (super::pool_max_f16_shader, "POOL_MAX"),
            (super::pool_avg_f16_shader, "POOL_AVG"),
        ];
        for &(getter, op) in shaders {
            let s = getter(256).expect("pool f16");
            assert!(s.contains("enable f16;"), "f16 {op} must keep enable f16");
            assert!(s.contains("array<f16>"), "f16 {op} must use f16 arrays");
            assert!(
                !s.contains("#ifdef"),
                "preprocessor must be resolved for {op}"
            );
        }
    }

    #[test]
    fn pool_bf16_shader_uses_word_helpers() {
        let shaders: &[(PoolShaderFn, &str)] = &[
            (super::pool_max_bf16_shader, "POOL_MAX"),
            (super::pool_avg_bf16_shader, "POOL_AVG"),
        ];
        for &(getter, op) in shaders {
            let s = getter(256).expect("pool bf16");
            assert!(s.contains("bf16_to_f32"), "{op} bf16 must decode halves");
            assert!(
                s.contains("atomicCompareExchangeWeak"),
                "{op} bf16 store must be a CAS"
            );
            assert!(s.contains("array<u32>"), "{op} bf16 must use u32 words");
            assert!(
                !s.contains("enable f16"),
                "bf16 {op} must not carry enable f16"
            );
            assert!(
                !s.contains("#ifdef"),
                "preprocessor must be resolved for {op}"
            );
        }
    }
    #[test]
    fn conv_shaders_enable_f16_before_global_decls() {
        // `enable f16;` is a module-level directive and must precede every
        // global declaration (common_decls.tmpl emits `fn dst_value`). F32 and
        // packed BF16 variants must strip it for non-SHADER_F16 adapters.
        let bare_enable_f16 = |s: &str| s.lines().any(|l| l.trim() == "enable f16;");
        let enable_before_globals = |s: &str| {
            let enable = s.lines().position(|l| l.trim() == "enable f16;");
            let global = s.lines().position(|l| {
                let t = l.trim();
                t.starts_with("fn ")
                    || t.starts_with("struct ")
                    || t.starts_with("var")
                    || t.starts_with('@')
            });
            matches!((enable, global), (Some(e), Some(g)) if e < g)
        };
        let conv2d_f16 = super::conv2d_f16_shader(256).expect("conv2d f16");
        assert!(
            enable_before_globals(&conv2d_f16),
            "conv2d f16 enable order"
        );
        assert!(conv2d_f16.contains("array<f16>"));
        for (label, s) in [
            (
                "conv2d f32",
                super::conv2d_f32_shader(256).expect("conv2d f32"),
            ),
            (
                "conv2d bf16",
                super::conv2d_bf16_shader(256).expect("conv2d bf16"),
            ),
        ] {
            assert!(!bare_enable_f16(&s), "{label} must not keep enable f16");
            assert!(
                !s.lines().any(|l| l.trim_start().starts_with('#')),
                "{label} must resolve directives"
            );
        }
        let ct2d_f16 = super::conv_transpose2d_f16_shader(256).expect("ct2d f16");
        assert!(
            enable_before_globals(&ct2d_f16),
            "conv_transpose2d f16 enable order"
        );
        for (label, s) in [
            (
                "conv_transpose2d f32",
                super::conv_transpose2d_f32_shader(256).expect("ct2d f32"),
            ),
            (
                "conv_transpose2d bf16",
                super::conv_transpose2d_bf16_shader(256).expect("ct2d bf16"),
            ),
        ] {
            assert!(!bare_enable_f16(&s), "{label} must not keep enable f16");
            assert!(
                !s.lines().any(|l| l.trim_start().starts_with('#')),
                "{label} must resolve directives"
            );
        }
        let bilinear_bf16 = super::upsample_bilinear2d_shader(256, "u32").expect("bilinear bf16");
        assert!(!bare_enable_f16(&bilinear_bf16));
        assert!(
            bilinear_bf16.contains("fn lerp_axis")
                && bilinear_bf16.contains("let d = v1 - v0;")
                && bilinear_bf16.contains("v0 + d * w")
                && bilinear_bf16.contains("fma(v1, w, v0 * (1.0 - w))")
                && bilinear_bf16.contains("lerp_axis(v00, v10, ww)"),
            "bilinear bf16 must use overflow-safe nested f32 lerp"
        );
    }
    #[test]
    fn im2col_enable_f16_precedes_include() {
        // `enable f16;` must precede the expanded common_decls.tmpl globals;
        // the current F32-only getter strips it, but keep the latent ordering
        // safe for future F16 variants.
        let raw = super::get("im2col.wgsl").expect("im2col.wgsl").source();
        let enable = raw.find("enable f16;").expect("im2col enable f16");
        let include = raw
            .find("#include \"common_decls.tmpl\"")
            .expect("im2col include");
        assert!(
            enable < include,
            "im2col.wgsl must declare enable f16 before include"
        );
        let f32s = super::im2col_f32_shader(256).expect("im2col f32");
        assert!(!f32s.lines().any(|l| l.trim() == "enable f16;"));
        assert!(!f32s.lines().any(|l| l.trim_start().starts_with('#')));
        assert!(f32s.contains("array<f32>"));
    }
    #[test]
    fn upsample_shaders_preprocess_modes_and_types() {
        // Distinguish the actual `enable f16;` directive from the header comment
        // mentioning it (comments are not stripped by preprocess).
        let bare_enable_f16 = |s: &str| s.lines().any(|l| l.trim() == "enable f16;");
        let any_directive = |s: &str| s.lines().any(|l| l.trim_start().starts_with('#'));
        for (mode, accessor) in [
            (
                "NEAREST1D",
                super::upsample_nearest1d_shader as fn(u32, &str) -> Option<ShaderSource>,
            ),
            ("NEAREST2D", super::upsample_nearest2d_shader),
            ("BILINEAR2D", super::upsample_bilinear2d_shader),
        ] {
            let f32s = accessor(256, "f32").expect("upsample f32");
            assert!(f32s.contains("array<f32>"), "{mode} f32 array");
            assert!(
                !bare_enable_f16(&f32s),
                "{mode} f32 must not keep enable f16"
            );
            assert!(
                !any_directive(&f32s),
                "{mode} f32 must strip all directives"
            );
            assert!(
                !f32s.contains("SRC_TYPE"),
                "{mode} f32 must replace SRC_TYPE"
            );
            assert!(f32s.contains("fn main"), "{mode} f32 entry point");
            assert!(f32s.contains("store_dst("), "{mode} f32 body");

            let f16s = accessor(256, "f16").expect("upsample f16");
            assert!(bare_enable_f16(&f16s), "{mode} f16 must keep enable f16");
            assert!(f16s.contains("array<f16>"), "{mode} f16 array");
            assert!(
                !f16s.contains("SRC_TYPE"),
                "{mode} f16 must replace SRC_TYPE"
            );

            let bf16s = accessor(256, "u32").expect("upsample bf16");
            assert!(bf16s.contains("array<u32>"), "{mode} bf16 array");
            assert!(
                !bare_enable_f16(&bf16s),
                "{mode} bf16 must not keep enable f16"
            );
            assert!(
                bf16s.contains("atomicCompareExchangeWeak"),
                "{mode} bf16 CAS store"
            );
            assert!(
                !bf16s.contains("SRC_TYPE"),
                "{mode} bf16 must replace SRC_TYPE"
            );
        }
    }

    #[test]
    fn gemv_kmajor_shader_variants_preprocess_cleanly() {
        use super::{gemv_kmajor_shader, GemvKMajorDType};
        let bare_enable_f16 = |s: &str| s.lines().any(|l| l.trim() == "enable f16;");
        let any_directive = |s: &str| s.lines().any(|l| l.trim_start().starts_with('#'));
        for (dtype, kind) in [
            (GemvKMajorDType::F32, 0u8),
            (GemvKMajorDType::F16, 1),
            (GemvKMajorDType::F16Emulated, 2),
            (GemvKMajorDType::BF16, 3),
        ] {
            let s = gemv_kmajor_shader(dtype).unwrap_or_else(|| panic!("gemv {dtype:?} shader"));
            assert!(s.contains("fn main"), "gemv {dtype:?}: entry point");
            assert!(!s.contains("#include"), "gemv {dtype:?}: include expanded");
            assert!(!any_directive(&s), "gemv {dtype:?}: directives resolved");
            assert!(!s.contains("SRC_TYPE"), "gemv {dtype:?}: SRC_TYPE replaced");
            assert!(!s.contains("DST_TYPE"), "gemv {dtype:?}: DST_TYPE replaced");
            assert!(
                s.contains("@builtin(num_workgroups)")
                    && s.contains("wg_id.y * num_wg.x + wg_id.x"),
                "gemv {dtype:?}: 2D workgroup grid must be linearized"
            );
            match kind {
                0 => {
                    assert!(s.contains("array<f32>"), "gemv f32 array");
                    assert!(!bare_enable_f16(&s), "gemv f32 must not keep enable f16");
                }
                1 => {
                    assert!(bare_enable_f16(&s), "gemv native f16 keeps enable f16");
                    assert!(s.contains("array<f16>"), "gemv native f16 array");
                }
                2 => {
                    assert!(s.contains("array<u32>"), "gemv f16 emulated packed");
                    assert!(
                        s.contains("array<atomic<u32>>"),
                        "gemv f16 emulated atomic dst"
                    );
                    assert!(
                        s.contains("atomicCompareExchangeWeak"),
                        "gemv f16 emulated CAS"
                    );
                    assert!(!bare_enable_f16(&s), "gemv f16 emulated no enable f16");
                    assert_no_f16_type_tokens(&s, "gemv f16 emulated");
                }
                3 => {
                    assert!(s.contains("array<u32>"), "gemv bf16 packed");
                    assert!(s.contains("array<atomic<u32>>"), "gemv bf16 atomic dst");
                    assert!(s.contains("atomicCompareExchangeWeak"), "gemv bf16 CAS");
                    assert!(!bare_enable_f16(&s), "gemv bf16 no enable f16");
                    assert_no_f16_type_tokens(&s, "gemv bf16");
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn flash_attn_shader_variants_preprocess_cleanly() {
        use super::{
            flash_attn_paged_shader, flash_attn_simple_shader, flash_attn_tiled_shader,
            flash_attn_varlen_shader, FlashAttnDType,
        };
        let bare_enable_f16 = |s: &str| s.lines().any(|l| l.trim() == "enable f16;");
        let kernels: [(&str, fn(FlashAttnDType) -> Option<ShaderSource>); 3] = [
            ("simple", flash_attn_simple_shader),
            ("varlen", flash_attn_varlen_shader),
            ("paged", flash_attn_paged_shader),
        ];
        for (label, get) in kernels {
            for (dtype, kind) in [
                (FlashAttnDType::F32, 0u8),
                (FlashAttnDType::F16, 1),
                (FlashAttnDType::F16Emulated, 2),
                (FlashAttnDType::BF16, 3),
            ] {
                let s = get(dtype).unwrap_or_else(|| panic!("{label} {dtype:?} shader"));
                assert!(s.contains("fn main"), "{label} {dtype:?}: entry point");
                assert!(
                    !s.contains("#include"),
                    "{label} {dtype:?}: include must be expanded"
                );
                assert!(
                    !s.contains("O_BINDING"),
                    "{label} {dtype:?}: O_BINDING must be replaced"
                );
                assert!(
                    !s.contains("#ifdef"),
                    "{label} {dtype:?}: directives must be resolved"
                );
                match kind {
                    0 => {
                        assert!(s.contains("array<f32>"), "{label} f32 array");
                        assert!(!bare_enable_f16(&s), "{label} f32 must not keep enable f16");
                    }
                    1 => {
                        assert!(
                            bare_enable_f16(&s),
                            "{label} native f16 must keep enable f16"
                        );
                        assert!(s.contains("array<f16>"), "{label} native f16 array");
                    }
                    2 | 3 => {
                        assert!(s.contains("array<u32>"), "{label} packed array");
                        assert!(
                            s.contains("array<atomic<u32>>"),
                            "{label} packed output must be atomic"
                        );
                        assert!(
                            !bare_enable_f16(&s),
                            "{label} packed must not keep enable f16"
                        );
                        assert!(
                            s.contains("atomicCompareExchangeWeak"),
                            "{label} packed CAS store"
                        );
                        assert_no_f16_type_tokens(&s, label);
                    }
                    _ => unreachable!(),
                }
            }
        }
        for (dim, expected) in [
            (64u32, "const DIM_MAX: u32 = 64u;"),
            (128u32, "const DIM_MAX: u32 = 128u;"),
        ] {
            for dtype in [
                FlashAttnDType::F32,
                FlashAttnDType::F16,
                FlashAttnDType::F16Emulated,
                FlashAttnDType::BF16,
            ] {
                let s = flash_attn_tiled_shader(dtype, dim).expect("tiled shader");
                assert!(
                    s.contains(expected),
                    "tiled {dtype:?} dim {dim} missing `{expected}`"
                );
                assert!(!s.contains("DIM_MAX_VAL"), "DIM_MAX_VAL must be replaced");
                assert!(!s.contains("#ifdef") && !s.contains("O_BINDING"));
            }
        }
    }
}
