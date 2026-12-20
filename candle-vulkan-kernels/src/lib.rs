mod comp {
    use super::Module;

    include!(concat!(env!("OUT_DIR"), "/comp.rs"));
}

mod spv {
    use super::SpirvModule;

    include!(concat!(env!("OUT_DIR"), "/spv.rs"));
}

use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct Module {
    name: &'static str,
    source: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct SpirvModule {
    name: &'static str,
    words: &'static [u32],
}

impl Module {
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn source(&self) -> &'static str {
        self.source
    }
}

impl SpirvModule {
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn words(&self) -> &'static [u32] {
        self.words
    }
}

pub use comp::*;

pub fn get(name: &str) -> Option<Module> {
    static MODULES: OnceLock<HashMap<&'static str, Module>> = OnceLock::new();
    MODULES
        .get_or_init(|| {
            let mut map = HashMap::with_capacity(ALL_MODULES.len());
            for module in ALL_MODULES.iter().copied() {
                // First match wins, matching the previous linear scan.
                map.entry(module.name).or_insert(module);
            }
            map
        })
        .get(name)
        .copied()
}

pub fn spirv(name: &str) -> Option<&'static [u32]> {
    static SPIRV: OnceLock<HashMap<&'static str, &'static [u32]>> = OnceLock::new();
    SPIRV
        .get_or_init(|| {
            let mut map = HashMap::with_capacity(spv::ALL_SPIRV_MODULES.len());
            for module in spv::ALL_SPIRV_MODULES.iter() {
                // First match wins, matching the previous linear scan.
                map.entry(module.name).or_insert(module.words);
            }
            map
        })
        .get(name)
        .copied()
}

pub fn spirv_modules() -> &'static [SpirvModule] {
    spv::ALL_SPIRV_MODULES
}

struct NameIndex {
    /// Pointer -> canonical module names in registry order. A key can map to
    /// several entries when the linker merges identical static slices or
    /// prefixes; `Vec` preserves the registry order of the old linear scan.
    by_ptr: HashMap<usize, Vec<&'static str>>,
    /// Content -> name of the first module with those words. Used for copied
    /// slices; also makes the pointer path return the same canonical name as
    /// the content path for modules with identical SPIR-V words.
    by_content: HashMap<&'static [u32], &'static str>,
}

/// Reverse lookup: resolve a SPIR-V word slice back to its module name.
/// Fast path is pointer identity — callers normally pass the static slice
/// straight through; the content compare is the fallback for copied slices.
pub fn name_of(spirv_words: &[u32]) -> Option<&'static str> {
    static INDEX: OnceLock<NameIndex> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        let mut by_ptr: HashMap<usize, Vec<&'static str>> =
            HashMap::with_capacity(spv::ALL_SPIRV_MODULES.len());
        let mut by_content: HashMap<&'static [u32], &'static str> =
            HashMap::with_capacity(spv::ALL_SPIRV_MODULES.len());
        for module in spv::ALL_SPIRV_MODULES.iter() {
            let canonical = *by_content.entry(module.words).or_insert(module.name);
            by_ptr
                .entry(module.words.as_ptr() as usize)
                .or_default()
                .push(canonical);
        }
        NameIndex { by_ptr, by_content }
    });
    if let Some(names) = index.by_ptr.get(&(spirv_words.as_ptr() as usize)) {
        if let Some(&name) = names.first() {
            return Some(name);
        }
    }
    index.by_content.get(spirv_words).copied()
}

#[cfg(test)]
mod tests {
    use super::{get, name_of, spirv, spirv_modules};

    #[test]
    fn exposes_unary_comp_spirv() {
        let words = spirv("relu_f32").unwrap();
        assert!(words.len() > 16);
        assert_eq!(words[0], 0x0723_0203);
    }

    #[test]
    fn exposes_binary_comp_spirv() {
        let words = spirv("add_f32_f32_f32").unwrap();
        assert!(words.len() > 16);
        assert_eq!(words[0], 0x0723_0203);
    }

    #[test]
    fn hash_lookups_match_registry() {
        assert!(get("abs.comp").is_some());
        assert!(get("does_not_exist").is_none());
        assert!(spirv("does_not_exist").is_none());
        assert_eq!(spirv("relu_f32").map(name_of), Some(Some("relu_f32")));
        for module in spirv_modules() {
            assert_eq!(spirv(module.name()), Some(module.words()));
        }
    }

    #[test]
    fn name_of_pointer_and_content_paths_agree() {
        for module in spirv_modules() {
            let by_pointer = name_of(module.words()).expect("pointer lookup");
            let copied = module.words().to_vec();
            let by_content = name_of(&copied).expect("content lookup");
            assert_eq!(by_pointer, by_content, "module {}", module.name());
            assert_eq!(spirv(by_pointer), Some(module.words()));
        }
    }
}
