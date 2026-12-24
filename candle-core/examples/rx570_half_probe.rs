#[cfg(not(feature = "vulkan"))]
fn main() {
    eprintln!("rx570_half_probe requires --features vulkan");
    std::process::exit(2);
}

#[cfg(feature = "vulkan")]
fn main() {
    if let Err(e) = probe::run() {
        eprintln!("PROBE_ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "vulkan")]
mod probe {
    use ash::{vk, Entry, Instance};
    use half::f16;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    type Res<T> = Result<T, String>;

    static VAL_ERRORS: AtomicUsize = AtomicUsize::new(0);
    static VAL_WARNINGS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn debug_cb(
        severity: vk::DebugUtilsMessageSeverityFlagsEXT,
        _types: vk::DebugUtilsMessageTypeFlagsEXT,
        data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
        _user: *mut c_void,
    ) -> vk::Bool32 {
        let data = unsafe { &*data };
        let name = unsafe {
            if data.p_message_id_name.is_null() {
                CStr::from_ptr(b"unknown\0".as_ptr() as *const c_char)
            } else {
                CStr::from_ptr(data.p_message_id_name)
            }
        };
        let msg = unsafe {
            if data.p_message.is_null() {
                CStr::from_ptr(b"(null)\0".as_ptr() as *const c_char)
            } else {
                CStr::from_ptr(data.p_message)
            }
        };
        let sev = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            VAL_ERRORS.fetch_add(1, Ordering::SeqCst);
            "ERROR"
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            VAL_WARNINGS.fetch_add(1, Ordering::SeqCst);
            "WARN"
        } else {
            "INFO"
        };
        println!(
            "[validation {sev}] {}: {}",
            name.to_string_lossy(),
            msg.to_string_lossy()
        );
        vk::FALSE
    }

    #[derive(Clone)]
    struct Config {
        device_substr: String,
        validation: bool,
        enable_amd: bool,
        enable_khr_ext: bool,
        f16_mode: String, // none | vk12 | khr
        shader_paths: Vec<PathBuf>,
        simple_path: Option<PathBuf>,
        matmul_path: Option<PathBuf>,
        bench_path: Option<PathBuf>,
        dtype: String,
        elements: usize,
        iters: usize,
        mm: usize,
        mn: usize,
        mk: usize,
        spec: Vec<(u32, u32)>,
    }

    fn parse_args() -> Res<Config> {
        let mut cfg = Config {
            device_substr: "570".to_string(),
            validation: false,
            enable_amd: false,
            enable_khr_ext: false,
            f16_mode: "none".to_string(),
            shader_paths: Vec::new(),
            simple_path: None,
            matmul_path: None,
            bench_path: None,
            dtype: "f16".to_string(),
            elements: 1024,
            iters: 5,
            mm: 64,
            mn: 64,
            mk: 32,
            spec: vec![
                (0, 256), // BLOCK_SIZE
                (1, 64),  // BM
                (2, 64),  // BN
                (4, 32),  // WM
                (5, 32),  // WN
                (6, 2),   // WMITER
                (7, 2),   // TM
                (8, 2),   // TN
                (10, 64), // WARP
            ],
        };
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        let next = |args: &Vec<String>, i: &mut usize, what: &str| -> Res<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {what}"))
        };
        while i < args.len() {
            match args[i].as_str() {
                "--device" => cfg.device_substr = next(&args, &mut i, "--device")?,
                "--validation" => cfg.validation = true,
                "--amd" => cfg.enable_amd = true,
                "--khr-ext" => cfg.enable_khr_ext = true,
                "--f16" => cfg.f16_mode = next(&args, &mut i, "--f16")?,
                "--shader" => cfg.shader_paths.push(PathBuf::from(next(&args, &mut i, "--shader")?)),
                "--simple" => {
                    cfg.simple_path = Some(PathBuf::from(next(&args, &mut i, "--simple")?))
                }
                "--matmul" => {
                    cfg.matmul_path = Some(PathBuf::from(next(&args, &mut i, "--matmul")?))
                }
                "--bench" => cfg.bench_path = Some(PathBuf::from(next(&args, &mut i, "--bench")?)),
                "--dtype" => cfg.dtype = next(&args, &mut i, "--dtype")?,
                "--elements" => {
                    cfg.elements = next(&args, &mut i, "--elements")?
                        .parse()
                        .map_err(|e| format!("bad --elements: {e}"))?
                }
                "--iters" => {
                    cfg.iters = next(&args, &mut i, "--iters")?
                        .parse()
                        .map_err(|e| format!("bad --iters: {e}"))?
                }
                "--m" => {
                    cfg.mm = next(&args, &mut i, "--m")?
                        .parse()
                        .map_err(|e| format!("bad --m: {e}"))?
                }
                "--n" => {
                    cfg.mn = next(&args, &mut i, "--n")?
                        .parse()
                        .map_err(|e| format!("bad --n: {e}"))?
                }
                "--k" => {
                    cfg.mk = next(&args, &mut i, "--k")?
                        .parse()
                        .map_err(|e| format!("bad --k: {e}"))?
                }
                "--spec" => {
                    let s = next(&args, &mut i, "--spec")?;
                    let mut v = Vec::new();
                    for item in s.split(',') {
                        let (id, val) = item
                            .split_once('=')
                            .ok_or_else(|| format!("bad spec item {item}"))?;
                        v.push((
                            id.parse().map_err(|e| format!("bad spec id: {e}"))?,
                            val.parse().map_err(|e| format!("bad spec val: {e}"))?,
                        ));
                    }
                    cfg.spec = v;
                }
                other => return Err(format!("unknown arg {other}")),
            }
            i += 1;
        }
        Ok(cfg)
    }

    fn read_spv(path: &PathBuf) -> Res<Vec<u32>> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() % 4 != 0 {
            return Err(format!("{}: size {} not multiple of 4", path.display(), bytes.len()));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(words)
    }

    fn spirv_caps_exts(words: &[u32]) -> (Vec<u32>, Vec<String>) {
        let mut caps = Vec::new();
        let mut exts = Vec::new();
        if words.len() < 5 {
            return (caps, exts);
        }
        let mut i = 5usize;
        while i < words.len() {
            let w = words[i];
            let wc = (w >> 16) as usize;
            let op = w & 0xffff;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if op == 17 && wc >= 2 {
                caps.push(words[i + 1]);
            } else if op == 10 && wc >= 2 {
                let mut b = Vec::new();
                for &x in &words[i + 1..i + wc] {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                while b.last() == Some(&0) {
                    b.pop();
                }
                exts.push(String::from_utf8_lossy(&b).into_owned());
            }
            i += wc;
        }
        (caps, exts)
    }

    fn cap_name(c: u32) -> String {
        let n = match c {
            1 => "Shader",
            9 => "Float16",
            10 => "Float64",
            11 => "Int64",
            4433 => "StorageBuffer16BitAccess",
            4434 => "UniformAndStorageBuffer16BitAccess",
            4435 => "StoragePushConstant16",
            4436 => "StorageInputOutput16",
            4437 => "StorageBuffer8BitAccess",
            4438 => "UniformAndStorageBuffer8BitAccess",
            5343 => "Int8",
            _ => "Other",
        };
        format!("{c}({n})")
    }

    struct HostBuffer {
        buf: vk::Buffer,
        mem: vk::DeviceMemory,
        size: u64,
        ptr: *mut u8,
    }

    struct Gpu {
        device: ash::Device,
        pd: vk::PhysicalDevice,
        queue: vk::Queue,
        queue_family: u32,
        mem_props: vk::PhysicalDeviceMemoryProperties,
    }

    impl Gpu {
        unsafe fn create_host_buffer(&self, size: u64, label: &str) -> Res<HostBuffer> {
            let size = ((size.max(4) + 15) / 16) * 16;
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { self.device.create_buffer(&info, None) }
                .map_err(|e| format!("create_buffer {label}: {e:?}"))?;
            let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
            let mem_type = (0..self.mem_props.memory_type_count).find(|&i| {
                let flags = self.mem_props.memory_types[i as usize].property_flags;
                (req.memory_type_bits & (1 << i)) != 0
                    && flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });
            let mem_type = match mem_type {
                Some(t) => t,
                None => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(format!(
                        "no HOST_VISIBLE|HOST_COHERENT memory type for {label} (bits={:#x})",
                        req.memory_type_bits
                    ));
                }
            };
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = match unsafe { self.device.allocate_memory(&alloc, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(format!("allocate_memory {label}: {e:?}"));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    self.device.free_memory(mem, None);
                    self.device.destroy_buffer(buf, None);
                }
                return Err(format!("bind_buffer_memory {label}: {e:?}"));
            }
            let ptr = unsafe {
                self.device.map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format!("map_memory {label}: {e:?}"))?
            as *mut u8;
            println!(
                "BUFFER {label} size={} mem_type={mem_type} host_visible_coherent=true",
                req.size
            );
            Ok(HostBuffer {
                buf,
                mem,
                size: req.size,
                ptr,
            })
        }

        unsafe fn destroy_host_buffer(&self, b: &HostBuffer) {
            unsafe {
                self.device.unmap_memory(b.mem);
                self.device.destroy_buffer(b.buf, None);
                self.device.free_memory(b.mem, None);
            }
        }
    }

    struct Dispatch {
        cmd_pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
    }

    fn write_bytes(b: &HostBuffer, offset: usize, data: &[u8]) -> Res<()> {
        if offset + data.len() > b.size as usize {
            return Err(format!(
                "write OOB offset={offset} len={} size={}",
                data.len(),
                b.size
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                b.ptr.add(offset),
                data.len(),
            );
        }
        Ok(())
    }

    fn read_bytes(b: &HostBuffer, offset: usize, len: usize) -> Res<Vec<u8>> {
        if offset + len > b.size as usize {
            return Err(format!("read OOB offset={offset} len={len} size={}", b.size));
        }
        let mut out = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(b.ptr.add(offset), out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    fn create_descriptor_layout(device: &ash::Device) -> Res<vk::DescriptorSetLayout> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0u32..3)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        unsafe { device.create_descriptor_set_layout(&info, None) }
            .map_err(|e| format!("create_descriptor_set_layout: {e:?}"))
    }

    fn create_pipeline_layout(
        device: &ash::Device,
        dsl: vk::DescriptorSetLayout,
        push_size: Option<u32>,
    ) -> Res<vk::PipelineLayout> {
        let ranges: Vec<vk::PushConstantRange> = push_size
            .map(|s| {
                vec![vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .offset(0)
                    .size(s)]
            })
            .unwrap_or_default();
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&dsl))
            .push_constant_ranges(&ranges);
        unsafe { device.create_pipeline_layout(&info, None) }
            .map_err(|e| format!("create_pipeline_layout: {e:?}"))
    }

    fn create_pipeline(
        device: &ash::Device,
        pl: vk::PipelineLayout,
        words: &[u32],
        spec: Option<&[(u32, u32)]>,
    ) -> Res<vk::Pipeline> {
        let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }
            .map_err(|e| format!("create_shader_module: {e:?}"))?;
        let entry = CString::new("main").unwrap();
        let mut spec_entries = Vec::new();
        let mut spec_data: Vec<u8> = Vec::new();
        let spec_info;
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        if let Some(sp) = spec {
            for (idx, &(id, val)) in sp.iter().enumerate() {
                spec_entries.push(
                    vk::SpecializationMapEntry::default()
                        .constant_id(id)
                        .offset((idx * 4) as u32)
                        .size(4),
                );
                spec_data.extend_from_slice(&val.to_le_bytes());
            }
            spec_info = vk::SpecializationInfo::default()
                .map_entries(&spec_entries)
                .data(&spec_data);
            stage = stage.specialization_info(&spec_info);
        }
        let cp = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pl);
        let res = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[cp], None)
        };
        unsafe { device.destroy_shader_module(module, None) };
        match res {
            Ok(v) => Ok(v[0]),
            Err((_, e)) => Err(format!("create_compute_pipelines: {e:?}")),
        }
    }

    fn allocate_set(
        device: &ash::Device,
        pool: vk::DescriptorPool,
        dsl: vk::DescriptorSetLayout,
    ) -> Res<vk::DescriptorSet> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&dsl));
        let sets = unsafe { device.allocate_descriptor_sets(&info) }
            .map_err(|e| format!("allocate_descriptor_sets: {e:?}"))?;
        Ok(sets[0])
    }

    fn update_set(
        device: &ash::Device,
        set: vk::DescriptorSet,
        buffers: [vk::Buffer; 3],
    ) {
        let infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|&b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0u32..3)
            .map(|b| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&infos[b as usize]))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    impl Dispatch {
        unsafe fn new(gpu: &Gpu) -> Res<Self> {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(gpu.queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = unsafe { gpu.device.create_command_pool(&pool_info, None) }
                .map_err(|e| format!("create_command_pool: {e:?}"))?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { gpu.device.allocate_command_buffers(&alloc) }
                .map_err(|e| format!("allocate_command_buffers: {e:?}"))?[0];
            let fence = unsafe { gpu.device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| format!("create_fence: {e:?}"))?;
            Ok(Self {
                cmd_pool,
                cmd,
                fence,
            })
        }

        unsafe fn destroy(&self, device: &ash::Device) {
            unsafe {
                device.destroy_fence(self.fence, None);
                device.destroy_command_pool(self.cmd_pool, None);
            }
        }

        unsafe fn record(
            &self,
            gpu: &Gpu,
            pipeline: vk::Pipeline,
            pl: vk::PipelineLayout,
            set: vk::DescriptorSet,
            groups: (u32, u32, u32),
            push: Option<&[u8]>,
        ) -> Res<()> {
            let device = &gpu.device;
            unsafe { device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()) }
                .map_err(|e| format!("reset_command_buffer: {e:?}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::empty());
            unsafe { device.begin_command_buffer(self.cmd, &begin) }
                .map_err(|e| format!("begin_command_buffer: {e:?}"))?;
            unsafe {
                device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(
                    self.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pl,
                    0,
                    std::slice::from_ref(&set),
                    &[],
                );
                if let Some(p) = push {
                    device.cmd_push_constants(self.cmd, pl, vk::ShaderStageFlags::COMPUTE, 0, p);
                }
                device.cmd_dispatch(self.cmd, groups.0, groups.1, groups.2);
            }
            unsafe { device.end_command_buffer(self.cmd) }
                .map_err(|e| format!("end_command_buffer: {e:?}"))?;
            Ok(())
        }

        unsafe fn submit_wait(&self, gpu: &Gpu) -> Res<f64> {
            let device = &gpu.device;
            unsafe { device.reset_fences(&[self.fence]) }
                .map_err(|e| format!("reset_fences: {e:?}"))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            let t0 = Instant::now();
            unsafe { device.queue_submit(gpu.queue, &[submit], self.fence) }
                .map_err(|e| format!("queue_submit: {e:?}"))?;
            let wait = unsafe {
                device.wait_for_fences(&[self.fence], true, 30_000_000_000)
            };
            let elapsed = t0.elapsed().as_secs_f64();
            wait.map_err(|e| format!("wait_for_fences: {e:?}"))?;
            Ok(elapsed)
        }
    }

    fn device_type_name(t: vk::PhysicalDeviceType) -> String {
        format!("{t:?}")
    }

    pub fn run() -> Res<()> {
        let cfg = parse_args()?;
        println!(
            "CONFIG device_substr={:?} validation={} amd={} khr_ext={} f16_mode={} shaders={} simple={:?} matmul={:?} bench={:?} dtype={} elements={} iters={} mm={} mn={} mk={} spec={:?}",
            cfg.device_substr,
            cfg.validation,
            cfg.enable_amd,
            cfg.enable_khr_ext,
            cfg.f16_mode,
            cfg.shader_paths.len(),
            cfg.simple_path,
            cfg.matmul_path,
            cfg.bench_path,
            cfg.dtype,
            cfg.elements,
            cfg.iters,
            cfg.mm,
            cfg.mn,
            cfg.mk,
            cfg.spec
        );

        let entry = unsafe { Entry::load() }.map_err(|e| format!("Entry::load: {e}"))?;
        let app_name = CString::new("rx570-half-probe").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(0)
            .engine_name(&app_name)
            .engine_version(0)
            .api_version(vk::API_VERSION_1_2);

        let validation_layer = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
        let mut layer_ptrs: Vec<*const c_char> = Vec::new();
        let mut inst_ext_ptrs: Vec<*const c_char> = Vec::new();
        if cfg.validation {
            layer_ptrs.push(validation_layer.as_ptr());
            inst_ext_ptrs.push(vk::EXT_DEBUG_UTILS_NAME.as_ptr());
        }
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_ext_ptrs);
        if !layer_ptrs.is_empty() {
            instance_info = instance_info.enabled_layer_names(&layer_ptrs);
        }
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| format!("create_instance: {e:?}"))?;

        let debug_utils = if cfg.validation {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_cb));
            let m = unsafe { du.create_debug_utils_messenger(&ci, None) }
                .map_err(|e| format!("create_debug_utils_messenger: {e:?}"))?;
            Some((du, m))
        } else {
            None
        };

        let result = (|| -> Res<()> {
            let pds = unsafe { instance.enumerate_physical_devices() }
                .map_err(|e| format!("enumerate_physical_devices: {e:?}"))?;
            let substr = cfg.device_substr.to_ascii_lowercase();
            let mut selected: Option<(vk::PhysicalDevice, String, vk::PhysicalDeviceProperties)> = None;
            for &pd in &pds {
                let props = unsafe { instance.get_physical_device_properties(pd) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                println!(
                    "PHYSICAL_DEVICE name={:?} type={} api={}.{}.{} driver_version={} vendor_id={:#x}",
                    name,
                    device_type_name(props.device_type),
                    vk::api_version_major(props.api_version),
                    vk::api_version_minor(props.api_version),
                    vk::api_version_patch(props.api_version),
                    props.driver_version,
                    props.vendor_id
                );
                if selected.is_none() && name.to_ascii_lowercase().contains(&substr) {
                    selected = Some((pd, name, props));
                }
            }
            let (pd, name, _props) = selected
                .ok_or_else(|| format!("no physical device matching {:?}", cfg.device_substr))?;
            println!("SELECTED device={:?}", name);

            // Subgroup properties
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
            let max_wg_inv = props2.properties.limits.max_compute_work_group_invocations;
            let max_wg_cnt = props2.properties.limits.max_compute_work_group_count;
            let max_shmem = props2.properties.limits.max_compute_shared_memory_size;
            let max_push = props2.properties.limits.max_push_constants_size;
            drop(props2);
            let subgroup_size = subgroup.subgroup_size;
            let subgroup_stages = subgroup.supported_stages;
            println!(
                "DEVICE_PROPS subgroup_size={} subgroup_stages={:?} max_wg_invocations={} max_wg_count={:?} max_shared_mem={} max_push_constants={}",
                subgroup_size, subgroup_stages, max_wg_inv, max_wg_cnt, max_shmem, max_push
            );

            let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
                .map_err(|e| format!("enumerate_device_extension_properties: {e:?}"))?;
            let has_ext = |name: &CStr| -> bool {
                exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name)
            };
            let has_amd = has_ext(vk::AMD_GPU_SHADER_HALF_FLOAT_NAME);
            let has_khr_f16 = has_ext(vk::KHR_SHADER_FLOAT16_INT8_NAME);
            println!("EXT_PRESENT amd_gpu_shader_half_float={has_amd} khr_shader_float16_int8={has_khr_f16}");
            for e in &exts {
                let ename = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                    .to_string_lossy();
                if ename.contains("half_float")
                    || ename.contains("float16")
                    || ename.contains("16bit")
                    || ename.contains("8bit")
                    || ename.contains("cooperative_matrix")
                {
                    println!("DEVICE_EXT {ename} rev={}", e.spec_version);
                }
            }

            // Feature query (v11 + v12 in one chain, KHR struct separately to avoid duplicate features)
            let mut q_v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut q_v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut q2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q_v11)
                .push_next(&mut q_v12);
            unsafe { instance.get_physical_device_features2(pd, &mut q2) };
            let mut q_khr = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut q2b = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_khr);
            unsafe { instance.get_physical_device_features2(pd, &mut q2b) };
            println!(
                "FEATURES v11.storageBuffer16BitAccess={} v11.uniformAndStorageBuffer16BitAccess={} v12.shaderFloat16={} v12.shaderInt8={} khrFeat.shaderFloat16={} khrFeat.shaderInt8={}",
                q_v11.storage_buffer16_bit_access == vk::TRUE,
                q_v11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
                q_v12.shader_float16 == vk::TRUE,
                q_v12.shader_int8 == vk::TRUE,
                q_khr.shader_float16 == vk::TRUE,
                q_khr.shader_int8 == vk::TRUE,
            );

            let families =
                unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (idx, f) in families.iter().enumerate() {
                println!(
                    "QUEUE_FAMILY {idx} flags={:?} count={}",
                    f.queue_flags, f.queue_count
                );
            }
            let queue_family = families
                .iter()
                .enumerate()
                .find_map(|(i, f)| {
                    f.queue_flags
                        .contains(vk::QueueFlags::COMPUTE)
                        .then_some(i as u32)
                })
                .ok_or_else(|| "no compute queue family".to_string())?;
            println!("SELECTED queue_family={queue_family}");
            let priorities = [1.0f32];
            let qci = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);

            let mut requested_exts: Vec<&'static CStr> = Vec::new();
            if cfg.enable_amd {
                requested_exts.push(vk::AMD_GPU_SHADER_HALF_FLOAT_NAME);
            }
            if cfg.enable_khr_ext || cfg.f16_mode == "khr" {
                requested_exts.push(vk::KHR_SHADER_FLOAT16_INT8_NAME);
            }
            let req_ext_ptrs: Vec<*const c_char> =
                requested_exts.iter().map(|c| c.as_ptr()).collect();
            println!("REQUESTED_EXTENSIONS {:?}", requested_exts);

            let mut e_v11 = vk::PhysicalDeviceVulkan11Features::default();
            if q_v11.storage_buffer16_bit_access == vk::TRUE {
                e_v11.storage_buffer16_bit_access = vk::TRUE;
            }
            if q_v11.uniform_and_storage_buffer16_bit_access == vk::TRUE {
                e_v11.uniform_and_storage_buffer16_bit_access = vk::TRUE;
            }
            let mut e_v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut e_khr = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            match cfg.f16_mode.as_str() {
                "none" => {}
                "vk12" => e_v12.shader_float16 = vk::TRUE,
                "khr" => e_khr.shader_float16 = vk::TRUE,
                other => return Err(format!("bad --f16 {other}")),
            }
            println!(
                "ENABLING v11.storageBuffer16BitAccess={} v11.uniformAndStorageBuffer16BitAccess={} v12.shaderFloat16={} khrFeat.shaderFloat16={}",
                e_v11.storage_buffer16_bit_access == vk::TRUE,
                e_v11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
                e_v12.shader_float16 == vk::TRUE,
                e_khr.shader_float16 == vk::TRUE
            );

            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&qci))
                .enabled_extension_names(&req_ext_ptrs)
                .push_next(&mut e_v11);
            if cfg.f16_mode == "vk12" {
                device_info = device_info.push_next(&mut e_v12);
            }
            if cfg.f16_mode == "khr" {
                device_info = device_info.push_next(&mut e_khr);
            }
            let device_res = unsafe { instance.create_device(pd, &device_info, None) };
            let device = match device_res {
                Ok(d) => {
                    println!("DEVICE_CREATE: OK");
                    d
                }
                Err(e) => {
                    println!("DEVICE_CREATE: FAILED {e:?}");
                    return Ok(());
                }
            };
            let queue = unsafe { device.get_device_queue(queue_family, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
            let gpu = Gpu {
                device,
                pd,
                queue,
                queue_family,
                mem_props,
            };

            let outcome = (|| -> Res<()> {
                let dsl = create_descriptor_layout(&gpu.device)?;
                let pool_sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(16)];
                let pool_info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(8)
                    .pool_sizes(&pool_sizes);
                let pool = unsafe { gpu.device.create_descriptor_pool(&pool_info, None) }
                    .map_err(|e| format!("create_descriptor_pool: {e:?}"))?;
                let dispatch = unsafe { Dispatch::new(&gpu)? };

                // 1. Pipeline-only creations for the requested shader files.
                for path in &cfg.shader_paths {
                    let words = read_spv(path)?;
                    let (caps, exts_s) = spirv_caps_exts(&words);
                    let cap_names: Vec<String> =
                        caps.iter().map(|&c| cap_name(c)).collect();
                    println!(
                        "SHADER {} words={} capabilities=[{}] extensions={:?}",
                        path.display(),
                        words.len(),
                        cap_names.join(","),
                        exts_s
                    );
                    let pl = match create_pipeline_layout(&gpu.device, dsl, None) {
                        Ok(p) => p,
                        Err(e) => {
                            println!("PIPELINE_LAYOUT {} FAILED {e}", path.display());
                            continue;
                        }
                    };
                    match create_pipeline(&gpu.device, pl, &words, None) {
                        Ok(pipeline) => {
                            println!("PIPELINE_CREATE {} (no spec) OK", path.display());
                            unsafe { gpu.device.destroy_pipeline(pipeline, None) };
                        }
                        Err(e) => {
                            println!("PIPELINE_CREATE {} (no spec) FAILED {e}", path.display());
                        }
                    }
                    unsafe { gpu.device.destroy_pipeline_layout(pl, None) };
                }

                // 2. Simple elementwise execution: c = a*b + a.
                if let Some(path) = &cfg.simple_path {
                    let words = read_spv(path)?;
                    let (caps, exts_s) = spirv_caps_exts(&words);
                    println!(
                        "SIMPLE shader={} capabilities=[{}] extensions={:?} dtype={} elements={}",
                        path.display(),
                        caps.iter().map(|&c| cap_name(c)).collect::<Vec<_>>().join(","),
                        exts_s,
                        cfg.dtype,
                        cfg.elements
                    );
                    let pl = create_pipeline_layout(&gpu.device, dsl, None)?;
                    match create_pipeline(&gpu.device, pl, &words, None) {
                        Ok(pipeline) => {
                            println!("SIMPLE_PIPELINE_CREATE: OK");
                            let set = allocate_set(&gpu.device, pool, dsl)?;
                            let is_f32 = cfg.dtype == "f32";
                            let elem_size = if is_f32 { 4usize } else { 2usize };
                            let n = cfg.elements;
                            let mut a = vec![0u8; n * elem_size];
                            let mut b = vec![0u8; n * elem_size];
                            if is_f32 {
                                for i in 0..n {
                                    let av = ((i % 17) as f32) * 0.25 - 2.0;
                                    let bv = ((i % 13) as f32) * 0.5 + 1.0;
                                    a[i * 4..i * 4 + 4].copy_from_slice(&av.to_le_bytes());
                                    b[i * 4..i * 4 + 4].copy_from_slice(&bv.to_le_bytes());
                                }
                            } else {
                                for i in 0..n {
                                    let av = f16::from_f32(((i % 17) as f32) * 0.25 - 2.0);
                                    let bv = f16::from_f32(((i % 13) as f32) * 0.5 + 1.0);
                                    a[i * 2..i * 2 + 2].copy_from_slice(&av.to_bits().to_le_bytes());
                                    b[i * 2..i * 2 + 2].copy_from_slice(&bv.to_bits().to_le_bytes());
                                }
                            }
                            let ba = unsafe { gpu.create_host_buffer(a.len() as u64, "simple_a")? };
                            let bb = unsafe { gpu.create_host_buffer(b.len() as u64, "simple_b")? };
                            let bc = unsafe { gpu.create_host_buffer(a.len() as u64, "simple_c")? };
                            write_bytes(&ba, 0, &a)?;
                            write_bytes(&bb, 0, &b)?;
                            let zeros = vec![0u8; a.len()];
                            write_bytes(&bc, 0, &zeros)?;
                            update_set(&gpu.device, set, [ba.buf, bb.buf, bc.buf]);
                            let groups = ((n as u32 + 63) / 64, 1, 1);
                            unsafe {
                                dispatch.record(&gpu, pipeline, pl, set, groups, None)?;
                                let elapsed = dispatch.submit_wait(&gpu)?;
                                println!("SIMPLE_DISPATCH groups={groups:?} elapsed_ms={:.3}", elapsed * 1e3);
                            }
                            let out = read_bytes(&bc, 0, n * elem_size)?;
                            let mut max_abs = 0f32;
                            let mut bad = 0usize;
                            let mut first_bad = None;
                            for i in 0..n {
                                let (av, bv, cv) = if is_f32 {
                                    let av = f32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap());
                                    let bv = f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                                    let cv = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
                                    (av, bv, cv)
                                } else {
                                    let av = f16::from_bits(u16::from_le_bytes(a[i * 2..i * 2 + 2].try_into().unwrap())).to_f32();
                                    let bv = f16::from_bits(u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap())).to_f32();
                                    let cv = f16::from_bits(u16::from_le_bytes(out[i * 2..i * 2 + 2].try_into().unwrap())).to_f32();
                                    (av, bv, cv)
                                };
                                let exp = av * bv + av;
                                let d = (cv - exp).abs();
                                if d > max_abs {
                                    max_abs = d;
                                }
                                let tol = if is_f32 { 1e-4 } else { 1e-2 };
                                if d > tol {
                                    bad += 1;
                                    if first_bad.is_none() {
                                        first_bad = Some((i, av, bv, cv, exp));
                                    }
                                }
                            }
                            println!(
                                "SIMPLE_RESULT n={n} dtype={} max_abs={max_abs:e} bad_count={bad} sample_c0={:?} first_bad={:?}",
                                cfg.dtype,
                                if is_f32 {
                                    f32::from_le_bytes(out[0..4].try_into().unwrap())
                                } else {
                                    f16::from_bits(u16::from_le_bytes(out[0..2].try_into().unwrap())).to_f32()
                                },
                                first_bad
                            );
                            unsafe {
                                gpu.destroy_host_buffer(&ba);
                                gpu.destroy_host_buffer(&bb);
                                gpu.destroy_host_buffer(&bc);
                                gpu.device.destroy_pipeline(pipeline, None);
                            }
                        }
                        Err(e) => println!("SIMPLE_PIPELINE_CREATE: FAILED {e}"),
                    }
                    unsafe { gpu.device.destroy_pipeline_layout(pl, None) };
                }

                // 3. Bench loop execution (A/B/C three-buffer layout, 64-iteration FMA loop).
                if let Some(path) = &cfg.bench_path {
                    let words = read_spv(path)?;
                    let (caps, exts_s) = spirv_caps_exts(&words);
                    println!(
                        "BENCH shader={} capabilities=[{}] extensions={:?} dtype={} elements={} iters={}",
                        path.display(),
                        caps.iter().map(|&c| cap_name(c)).collect::<Vec<_>>().join(","),
                        exts_s,
                        cfg.dtype,
                        cfg.elements,
                        cfg.iters
                    );
                    let pl = create_pipeline_layout(&gpu.device, dsl, None)?;
                    match create_pipeline(&gpu.device, pl, &words, None) {
                        Ok(pipeline) => {
                            println!("BENCH_PIPELINE_CREATE: OK");
                            let set = allocate_set(&gpu.device, pool, dsl)?;
                            let is_f32 = cfg.dtype == "f32";
                            let elem_size = if is_f32 { 4usize } else { 2usize };
                            let n = cfg.elements.max(256);
                            let mut a = vec![0u8; n * elem_size];
                            let mut b = vec![0u8; n * elem_size];
                            if is_f32 {
                                for i in 0..n {
                                    let av = 0.001f32 + ((i % 7) as f32) * 0.0001;
                                    let bv = 0.5f32 + ((i % 5) as f32) * 0.01;
                                    a[i * 4..i * 4 + 4].copy_from_slice(&av.to_le_bytes());
                                    b[i * 4..i * 4 + 4].copy_from_slice(&bv.to_le_bytes());
                                }
                            } else {
                                for i in 0..n {
                                    let av = f16::from_f32(0.001 + ((i % 7) as f32) * 0.0001);
                                    let bv = f16::from_f32(0.5 + ((i % 5) as f32) * 0.01);
                                    a[i * 2..i * 2 + 2].copy_from_slice(&av.to_bits().to_le_bytes());
                                    b[i * 2..i * 2 + 2].copy_from_slice(&bv.to_bits().to_le_bytes());
                                }
                            }
                            let ba = unsafe { gpu.create_host_buffer(a.len() as u64, "bench_a")? };
                            let bb = unsafe { gpu.create_host_buffer(b.len() as u64, "bench_b")? };
                            let bc = unsafe { gpu.create_host_buffer(a.len() as u64, "bench_c")? };
                            write_bytes(&ba, 0, &a)?;
                            write_bytes(&bb, 0, &b)?;
                            let zeros = vec![0u8; a.len()];
                            write_bytes(&bc, 0, &zeros)?;
                            update_set(&gpu.device, set, [ba.buf, bb.buf, bc.buf]);
                            let groups = ((n as u32 + 255) / 256, 1, 1);
                            unsafe {
                                dispatch.record(&gpu, pipeline, pl, set, groups, None)?;
                                let warm = dispatch.submit_wait(&gpu)?;
                                let mut total = 0f64;
                                let mut min = f64::MAX;
                                let mut max = 0f64;
                                for _ in 0..cfg.iters {
                                    let t = dispatch.submit_wait(&gpu)?;
                                    total += t;
                                    min = min.min(t);
                                    max = max.max(t);
                                }
                                let mean = total / cfg.iters as f64;
                                // loop body: 2 arithmetic ops per iteration * 64 iterations
                                let ops = (n as f64) * 64.0 * 2.0;
                                println!(
                                    "BENCH_RESULT dtype={} n={n} groups={groups:?} warmup_ms={:.3} mean_ms={:.3} min_ms={:.3} max_ms={:.3} ops_per_ms={:.1}",
                                    cfg.dtype,
                                    warm * 1e3,
                                    mean * 1e3,
                                    min * 1e3,
                                    max * 1e3,
                                    ops / (mean * 1e3)
                                );
                            }
                            unsafe {
                                gpu.destroy_host_buffer(&ba);
                                gpu.destroy_host_buffer(&bb);
                                gpu.destroy_host_buffer(&bc);
                                gpu.device.destroy_pipeline(pipeline, None);
                            }
                        }
                        Err(e) => println!("BENCH_PIPELINE_CREATE: FAILED {e}"),
                    }
                    unsafe { gpu.device.destroy_pipeline_layout(pl, None) };
                }

                // 4. Matmul_f16 tiny execution.
                if let Some(path) = &cfg.matmul_path {
                    let words = read_spv(path)?;
                    let (caps, exts_s) = spirv_caps_exts(&words);
                    println!(
                        "MATMUL shader={} capabilities=[{}] extensions={:?} candle_m={} candle_n={} k={} spec={:?}",
                        path.display(),
                        caps.iter().map(|&c| cap_name(c)).collect::<Vec<_>>().join(","),
                        exts_s,
                        cfg.mm,
                        cfg.mn,
                        cfg.mk,
                        cfg.spec
                    );
                    let pl = create_pipeline_layout(&gpu.device, dsl, Some(68))?;
                    match create_pipeline(&gpu.device, pl, &words, Some(&cfg.spec)) {
                        Ok(pipeline) => {
                            println!("MATMUL_PIPELINE_CREATE: OK");
                            let set = allocate_set(&gpu.device, pool, dsl)?;
                            let candle_m = cfg.mm.max(1);
                            let candle_n = cfg.mn.max(1);
                            let k = cfg.mk.max(1);
                            // shader p.M = candle_n, p.N = candle_m, p.K = k
                            let pm = candle_n;
                            let pn = candle_m;
                            let mut a_h = vec![0u16; pm * k]; // physical A[p.M][K]
                            let mut b_h = vec![0u16; pn * k]; // physical B[p.N][K]
                            for m in 0..pm {
                                for kk in 0..k {
                                    let v = (((m * 7 + kk * 5) % 9) as f32 - 4.0) * 0.125;
                                    a_h[m * k + kk] = f16::from_f32(v).to_bits();
                                }
                            }
                            for n in 0..pn {
                                for kk in 0..k {
                                    let v = (((n * 3 + kk * 11) % 9) as f32 - 4.0) * 0.125;
                                    b_h[n * k + kk] = f16::from_f32(v).to_bits();
                                }
                            }
                            let a_bytes: Vec<u8> = a_h.iter().flat_map(|v| v.to_le_bytes()).collect();
                            let b_bytes: Vec<u8> = b_h.iter().flat_map(|v| v.to_le_bytes()).collect();
                            let d_len = pn * pm * 4; // D_TYPE float
                            let ba = unsafe { gpu.create_host_buffer(a_bytes.len() as u64, "mm_a_rhsT")? };
                            let bb = unsafe { gpu.create_host_buffer(b_bytes.len() as u64, "mm_b_lhs")? };
                            let bd = unsafe { gpu.create_host_buffer(d_len as u64, "mm_d_f32")? };
                            write_bytes(&ba, 0, &a_bytes)?;
                            write_bytes(&bb, 0, &b_bytes)?;
                            let zeros = vec![0u8; d_len];
                            write_bytes(&bd, 0, &zeros)?;
                            update_set(&gpu.device, set, [ba.buf, bb.buf, bd.buf]);
                            let mut push = Vec::with_capacity(17 * 4);
                            let params: [u32; 17] = [
                                pm as u32,  // M
                                pn as u32,  // N
                                k as u32,   // K
                                k as u32,   // stride_a
                                k as u32,   // stride_b
                                pm as u32,  // stride_d
                                0,          // batch_stride_a
                                0,          // batch_stride_b
                                0,          // batch_stride_d
                                0,          // base_work_group_z
                                1,          // num_batches
                                k as u32,   // k_split
                                1,          // ne02
                                1,          // ne12
                                1,          // broadcast2
                                1,          // broadcast3
                                pn as u32,  // padded_n (unused by shader)
                            ];
                            for v in params {
                                push.extend_from_slice(&v.to_le_bytes());
                            }
                            let bm = cfg.spec.iter().find(|(id, _)| *id == 1).map(|(_, v)| *v).unwrap_or(64);
                            let bn = cfg.spec.iter().find(|(id, _)| *id == 2).map(|(_, v)| *v).unwrap_or(64);
                            let groups = (
                                (pm as u32).div_ceil(bm),
                                (pn as u32).div_ceil(bn),
                                1,
                            );
                            println!(
                                "MATMUL_PARAMS p.M={pm} p.N={pn} p.K={k} stride_a={k} stride_b={k} stride_d={pm} groups={groups:?} push_bytes={}",
                                push.len()
                            );
                            unsafe {
                                dispatch.record(&gpu, pipeline, pl, set, groups, Some(&push))?;
                                let elapsed = dispatch.submit_wait(&gpu)?;
                                println!("MATMUL_DISPATCH elapsed_ms={:.3}", elapsed * 1e3);
                                let mut total = 0f64;
                                let mut min = f64::MAX;
                                let mut max = 0f64;
                                for _ in 0..cfg.iters {
                                    let t = dispatch.submit_wait(&gpu)?;
                                    total += t;
                                    min = min.min(t);
                                    max = max.max(t);
                                }
                                let flops = 2.0 * (pm as f64) * (pn as f64) * (k as f64);
                                println!(
                                    "MATMUL_TIMING iters={} mean_ms={:.3} min_ms={:.3} max_ms={:.3} gflop={:.4} tflops={:.4}",
                                    cfg.iters,
                                    (total / cfg.iters as f64) * 1e3,
                                    min * 1e3,
                                    max * 1e3,
                                    flops / 1e9,
                                    flops / (total / cfg.iters as f64) / 1e12
                                );
                            }
                            let out = read_bytes(&bd, 0, d_len)?;
                            // expected D[n][m] = dot(B[n], A[m])
                            let mut max_abs = 0f32;
                            let mut max_rel = 0f32;
                            let mut bad = 0usize;
                            let mut first_bad = None;
                            for n in 0..pn {
                                for m in 0..pm {
                                    let mut exp = 0f32;
                                    for kk in 0..k {
                                        let av = f16::from_bits(a_h[m * k + kk]).to_f32();
                                        let bv = f16::from_bits(b_h[n * k + kk]).to_f32();
                                        exp += av * bv;
                                    }
                                    let idx = (n * pm + m) * 4;
                                    let got = f32::from_le_bytes(out[idx..idx + 4].try_into().unwrap());
                                    let d = (got - exp).abs();
                                    if d > max_abs {
                                        max_abs = d;
                                    }
                                    if exp.abs() > 1e-3 {
                                        max_rel = max_rel.max(d / exp.abs());
                                    }
                                    if d > 1e-3 {
                                        bad += 1;
                                        if first_bad.is_none() {
                                            first_bad = Some((n, m, got, exp));
                                        }
                                    }
                                }
                            }
                            println!(
                                "MATMUL_RESULT elements={} max_abs={max_abs:e} max_rel={max_rel:e} bad_count={bad} first_bad={first_bad:?} sample_d00={:?}",
                                pn * pm,
                                out.get(0..4)
                                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            );
                            unsafe {
                                gpu.destroy_host_buffer(&ba);
                                gpu.destroy_host_buffer(&bb);
                                gpu.destroy_host_buffer(&bd);
                                gpu.device.destroy_pipeline(pipeline, None);
                            }
                        }
                        Err(e) => println!("MATMUL_PIPELINE_CREATE: FAILED {e}"),
                    }
                    unsafe { gpu.device.destroy_pipeline_layout(pl, None) };
                }

                // cleanup shared execution objects
                unsafe {
                    dispatch.destroy(&gpu.device);
                    gpu.device.destroy_descriptor_pool(pool, None);
                    gpu.device.destroy_descriptor_set_layout(dsl, None);
                }
                Ok(())
            })();

            let wait_idle = unsafe { gpu.device.device_wait_idle() };
            println!("DEVICE_WAIT_IDLE: {wait_idle:?}");
            unsafe { gpu.device.destroy_device(None) };
            outcome
        })();

        if let Some((du, m)) = debug_utils {
            unsafe {
                du.destroy_debug_utils_messenger(m, None);
            }
        }
        unsafe { instance.destroy_instance(None) };
        println!(
            "VALIDATION_SUMMARY errors={} warnings={}",
            VAL_ERRORS.load(Ordering::SeqCst),
            VAL_WARNINGS.load(Ordering::SeqCst)
        );
        result
    }
}
