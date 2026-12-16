//! Shared runtime primitives for Wasm-backed extensions.
//!
//! Middleware modules and tool modules keep separate manifests because their
//! domain-specific sections differ, but they share the same runtime mechanics:
//! common metadata defaults, per-invocation limits, manifest source resolution,
//! and Wasmtime engine/deadline setup.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::thread;
use std::time::Duration;

use semver::Version;
use serde::{Deserialize, Serialize};
use ts_rs::TS;
use wasmtime::component::{Component, Linker};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder};
use wasmtime_wasi::{
    DirPerms, FilePerms, ResourceTable, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView,
};
use wasmtime_wasi_http::p2::{WasiHttpCtxView, WasiHttpView};
use wasmtime_wasi_http::WasiHttpCtx;

pub mod http_hooks;
use http_hooks::NativeCertHooks;

mod error;
pub use error::{ManifestError, ManifestLoadError, RuntimeError};

pub const EPOCH_TICK: Duration = Duration::from_millis(10);

#[macro_export]
macro_rules! default_wasi_view_impls {
    ($state:ty) => {
        impl WasiView for $state {
            fn ctx(&mut self) -> WasiCtxView<'_> {
                self.wasi_resources.ctx()
            }
        }

        impl WasiHttpView for $state {
            fn http(&mut self) -> WasiHttpCtxView<'_> {
                self.wasi_resources.http()
            }
        }
    };
}
pub use default_wasi_view_impls;

#[macro_export]
macro_rules! build_default_linker {
    ($mod:ty, $cfg:expr) => {{
        let mut linker: Linker<_> = Linker::new(&shared_engine());
        ($cfg).add_wasi_to_linker_sync(&mut linker).and_then(|_| {
            <$mod>::add_to_linker::<_, HasSelf<_>>(&mut linker, |s| s).and_then(|_| Ok(linker))
        })
    }};
    (async, $mod:ty, $cfg:expr) => {{
        let mut linker: Linker<_> = Linker::new(&shared_engine());
        ($cfg).add_wasi_to_linker_async(&mut linker).and_then(|_| {
            <$mod>::add_to_linker::<_, HasSelf<_>>(&mut linker, |s| s).and_then(|_| Ok(linker))
        })
    }};
}
pub use build_default_linker;

/// Manifest file for a kind of plugin.
pub trait WasmManifest {
    // required fns

    /// Get a borrow of the header.
    fn header(&self) -> &WasmManifestHeader;
    /// Get a mutable borrow of the header.
    fn header_mut(&mut self) -> &mut WasmManifestHeader;

    // Validate the manifest.
    fn validate(&self) -> Result<(), ManifestError>;

    // header short-cut accessors

    fn name(&self) -> &str {
        &self.header().name
    }

    fn source(&self) -> &str {
        &self.header().source
    }

    fn set_source(&mut self, newval: &str) {
        self.header_mut().source = newval.to_owned();
    }

    fn description(&self) -> &str {
        &self.header().description
    }

    fn kind(&self) -> &str {
        &self.header().kind
    }

    /// Get parameter defaults declared by the manifest.
    fn parameters(&self) -> &BTreeMap<String, toml::Value> {
        self.header().parameters()
    }

    /// Overlay configured parameter values on the manifest defaults.
    fn get_overlayed_parameters(
        &self,
        overlay: &BTreeMap<String, toml::Value>,
    ) -> BTreeMap<String, toml::Value> {
        let mut ret = self.parameters().clone();
        for (k, v) in overlay {
            ret.insert(k.clone(), v.clone());
        }
        ret
    }

    /// The manifest's declared trust level, e.g. `"sandboxed-runtime"`.
    fn trust(&self) -> Option<&str> {
        self.header().trust.as_deref()
    }

    fn api_version(&self) -> &Version {
        &self.header().api_version
    }

    fn links(&self) -> &WasmLinkConfig {
        &self.header().links
    }

    fn limits(&self) -> &ManifestLimits {
        &self.header().limits
    }

    // source normalization

    fn normalize_source(&mut self, self_path: &Path) {
        let newval = self.normalized_source(self_path);
        self.set_source(&newval);
    }

    fn normalized_source(&self, self_path: &Path) -> String {
        let Some(source_path) = self.source_path() else {
            return self.source().to_owned();
        };
        if source_path.is_relative() {
            if let Some(dir) = self_path.parent() {
                dir.join(source_path).to_string_lossy().into_owned()
            } else {
                log::warn!(
                    "failed to resolve relative path to wasm file (base={:?}, wasm={:?})",
                    self_path,
                    source_path
                );
                source_path.to_string_lossy().into_owned()
            }
        } else {
            source_path.to_string_lossy().into_owned()
        }
    }

    fn source_path(&self) -> Option<PathBuf> {
        if self.source().starts_with("embedded:") {
            return None;
        }
        Some(Path::new(self.source()).to_path_buf())
    }

    // loader

    /// from preloaded toml
    fn from_toml_str(text: &str) -> Result<Self, ManifestLoadError>
    where
        Self: for<'a> Deserialize<'a>,
    {
        let manifest: Self = toml::from_str(text).map_err(ManifestLoadError::TomlParse)?;
        manifest.validate().map_err(ManifestLoadError::Validation)?;
        Ok(manifest)
    }

    /// load and normalize source path.
    fn load_toml(path: &Path) -> Result<Self, ManifestLoadError>
    where
        Self: for<'a> Deserialize<'a>,
    {
        let text = std::fs::read_to_string(path).map_err(ManifestLoadError::Read)?;
        // Keep deserialization separate from `from_toml_str`: validation may
        // inspect the source file, so relative sources must be resolved against
        // the manifest path before validation runs.
        let mut manifest: Self = toml::from_str(&text).map_err(ManifestLoadError::TomlParse)?;
        manifest.normalize_source(path);
        manifest.validate().map_err(ManifestLoadError::Validation)?;
        Ok(manifest)
    }
}

/// Data structure for maintaining common metadata for wasm plugin manifests.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct WasmManifestHeader {
    /// Name of the plugin, typically follows "@org/name" structure.
    #[serde(default)]
    pub name: String,
    /// Version of the plugin following the SemVer rule.
    #[serde(default = "default_version")]
    pub version: String,
    /// One-line description of the plugin.
    #[serde(default)]
    pub description: String,
    /// Type of plugin.
    #[serde(default)]
    pub kind: String,
    /// Plugin API version supported by this manifest.
    pub api_version: Version,
    /// A path (or other special locator) for the byte stream of the WASM module.
    #[serde(default)]
    pub source: String,
    /// Level of sandboxing described in a string.
    #[serde(default)]
    pub trust: Option<String>,
    #[serde(default)]
    pub links: WasmLinkConfig,
    #[serde(default)]
    pub limits: ManifestLimits,
    /// Parameter defaults declared by the manifest.
    #[serde(default)]
    pub(crate) parameters: BTreeMap<String, toml::Value>,
}

impl WasmManifestHeader {
    /// Checks if there's common errors in the header.
    ///
    /// This function checks the following conditions:
    ///  - `name` is non-empty.
    ///  - `kind` is as expected.
    ///  - `source` is non-empty.
    ///  - `wasi` is enabled when a WASI link is enabled.
    ///  - `wasi_network` is enabled when `wasi_http` is enabled.
    ///  - if `limit` is specified, each limit is nonzero.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.name.is_empty() {
            return Err(ManifestError::MissingName);
        }
        if self.source().is_empty() {
            return Err(ManifestError::MissingSource);
        }
        if self.links.wasi_network && !self.links.wasi {
            return Err(ManifestError::WasiRequired {
                feature: "wasi_network".to_owned(),
            });
        }
        if self.links.wasi_http && !self.links.wasi {
            return Err(ManifestError::WasiRequired {
                feature: "wasi_http".to_owned(),
            });
        }
        if self.limits.timeout_ms.unwrap_or(u64::MAX) == 0 {
            return Err(ManifestError::LimitMustNotBeZero {
                field: "timeout_ms".to_owned(),
            });
        }
        if self.limits.memory_mb.unwrap_or(u64::MAX) == 0 {
            return Err(ManifestError::LimitMustNotBeZero {
                field: "memory_mb".to_owned(),
            });
        }
        Ok(())
    }
}

/// this implementation is mainly for testing
impl WasmManifest for WasmManifestHeader {
    fn header(&self) -> &WasmManifestHeader {
        self
    }
    fn header_mut(&mut self) -> &mut WasmManifestHeader {
        self
    }

    fn validate(&self) -> Result<(), ManifestError> {
        self.validate()
    }

    fn parameters(&self) -> &BTreeMap<String, toml::Value> {
        &self.parameters
    }
}

fn default_version() -> String {
    "0.0.0".to_owned()
}

fn mountable(roots: &[PathBuf]) -> Vec<&Path> {
    let mut present = roots
        .iter()
        .map(PathBuf::as_path)
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    present.dedup();
    present
        .iter()
        .copied()
        .filter(|path| {
            !present
                .iter()
                .any(|outer| *outer != *path && path.starts_with(outer))
        })
        .collect()
}

/// Construct component from the manifest using the default engine.
pub fn load_wasm_component<M>(manifest: &M) -> Result<Component, RuntimeError>
where
    M: WasmManifest,
{
    let bytes = std::fs::read(manifest.source()).map_err(RuntimeError::ReadByteCode)?;
    Component::new(&shared_engine(), &bytes).map_err(RuntimeError::LoadByteCode)
}

/// Construct component from the manifest using the default engine.
pub fn load_embedded_wasm_component(bytes: &[u8]) -> Result<Component, RuntimeError> {
    Component::new(&shared_engine(), bytes).map_err(RuntimeError::LoadByteCode)
}

pub struct WasiResources {
    wasi_ctx: WasiCtx,
    http_ctx: WasiHttpCtx,
    wasi_table: ResourceTable,
    http_hooks: NativeCertHooks,
}

/// One host directory mounted into a module's sandbox.
///
/// Normally a directory is mounted at its own host path (`guest_path: None`).
/// When `guest_path` is `Some`, the resolved host directory `path` is mounted
/// inside the sandbox at `guest_path` instead, allowing symlinked skill
/// directories to remain reachable at their lexical paths under WASI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preopen {
    pub path: PathBuf,
    pub guest_path: Option<PathBuf>,
    /// Whether the module may create, modify, rename and delete under it.
    /// Read access is always granted.
    pub writable: bool,
}

impl Preopen {
    pub fn new(path: PathBuf, writable: bool) -> Self {
        Self {
            path,
            guest_path: None,
            writable,
        }
    }

    pub fn read_only_alias(host_path: PathBuf, guest_path: PathBuf) -> Self {
        Self {
            path: host_path,
            guest_path: Some(guest_path),
            writable: false,
        }
    }
}

fn preopen_dir(builder: &mut WasiCtxBuilder, host_dir: &Path, guest_dir: &Path, writable: bool) {
    let (dir_perms, file_perms) = if writable {
        (DirPerms::all(), FilePerms::all())
    } else {
        (DirPerms::READ, FilePerms::READ)
    };
    let guest = guest_dir.to_string_lossy();

    // if windows, preopen `/`-separated path as well for supporting WASM modules
    // that opens files with `/`-separated file paths.
    let aliases = cfg!(windows)
        .then(|| guest.replace('\\', "/"))
        .map(|path| path.trim_end_matches('/').to_owned())
        .filter(|path| !path.is_empty() && *path != guest);

    for guest in std::iter::once(guest.as_ref()).chain(aliases.as_deref()) {
        if let Err(error) = builder.preopened_dir(host_dir, guest, dir_perms, file_perms) {
            log::warn!(
                "module preopen {} -> {guest} failed: {error}",
                host_dir.display()
            );
        }
    }
}

impl WasiResources {
    pub fn with_preopen_roots(links: &WasmLinkConfig, preopen_roots: &[PathBuf]) -> Self {
        let preopens = preopen_roots
            .iter()
            .map(|path| Preopen::new(path.clone(), false))
            .collect::<Vec<_>>();
        Self::with_preopens(links, &preopens)
    }

    /// Like [`with_preopen_roots`], but each root carries its own write
    /// permission. Writable mounts are how a first-party tool module edits
    /// workspace files: the capability *is* the policy, enforced by cap-std
    /// path resolution rather than by a check the module could skip.
    ///
    /// [`with_preopen_roots`]: Self::with_preopen_roots
    pub fn with_preopens(links: &WasmLinkConfig, preopens: &[Preopen]) -> Self {
        let mut builder = WasiCtxBuilder::new();
        if links.wasi_network {
            builder
                .inherit_network()
                .allow_ip_name_lookup(true)
                .allow_tcp(true)
                .allow_udp(true);
        }
        if links.wasi {
            let mut mounted_guests = BTreeSet::new();
            let direct_roots: Vec<PathBuf> = preopens
                .iter()
                .filter(|p| p.guest_path.is_none())
                .map(|p| p.path.clone())
                .collect();
            for dir in mountable(&direct_roots) {
                if !mounted_guests.insert(dir.to_path_buf()) {
                    continue;
                }
                let writable = preopens
                    .iter()
                    .any(|p| p.guest_path.is_none() && p.path == dir && p.writable);
                preopen_dir(&mut builder, dir, dir, writable);
            }
            for preopen in preopens {
                let Some(guest_dir) = &preopen.guest_path else {
                    continue;
                };
                if !preopen.path.is_dir() || !mounted_guests.insert(guest_dir.clone()) {
                    continue;
                }
                preopen_dir(&mut builder, &preopen.path, guest_dir, preopen.writable);
            }
        }
        Self {
            wasi_ctx: builder.build(),
            http_ctx: WasiHttpCtx::new(),
            wasi_table: ResourceTable::new(),
            http_hooks: NativeCertHooks,
        }
    }
}

impl WasiView for WasiResources {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi_ctx,
            table: &mut self.wasi_table,
        }
    }
}

impl WasiHttpView for WasiResources {
    fn http(&mut self) -> WasiHttpCtxView<'_> {
        WasiHttpCtxView {
            ctx: &mut self.http_ctx,
            table: &mut self.wasi_table,
            hooks: &mut self.http_hooks,
        }
    }
}

/// Manifest field for declaring what kind of host functionality linked.
#[derive(Debug, Clone, Default, Eq, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct WasmLinkConfig {
    /// `true` declares that the module expects WASI. The current runner rejects
    /// it explicitly unless the runner links Wasmtime's WASI p2 implementation.
    #[serde(default)]
    pub wasi: bool,
    /// If true, WASI sockets and name lookup are allowed through the
    /// Wasmtime-provided WASI context. Ignored unless `wasi = true`.
    #[serde(default)]
    pub wasi_network: bool,
    /// If true, link WASI HTTP outgoing request support through
    /// wasmtime-wasi-http. Ignored unless `wasi = true`.
    #[serde(default)]
    pub wasi_http: bool,
}

impl WasmLinkConfig {
    pub(crate) fn add_wasi_to_linker_sync<T>(
        &self,
        linker: &mut Linker<T>,
    ) -> Result<(), wasmtime::Error>
    where
        T: wasmtime_wasi_http::p2::WasiHttpView + wasmtime_wasi::WasiView,
    {
        if self.wasi {
            wasmtime_wasi::p2::add_to_linker_sync(linker)?;
        }
        if self.wasi_http {
            wasmtime_wasi_http::p2::add_only_http_to_linker_sync(linker)?;
        }
        Ok(())
    }

    pub(crate) fn add_wasi_to_linker_async<T>(
        &self,
        linker: &mut Linker<T>,
    ) -> Result<(), wasmtime::Error>
    where
        T: wasmtime_wasi_http::p2::WasiHttpView + wasmtime_wasi::WasiView,
    {
        if self.wasi {
            wasmtime_wasi::p2::add_to_linker_async(linker)?;
        }
        if self.wasi_http {
            wasmtime_wasi_http::p2::add_only_http_to_linker_async(linker)?;
        }
        Ok(())
    }
}

/// Per-invocation limits the host enforces.
///
/// Default of the limit values are context-dependent. So, if a field is None,
/// it's caller's responsibility to give a proper default value.
#[derive(Debug, Default, Deserialize, Clone, Eq, PartialEq, Serialize, TS)]
#[ts(export)]
pub struct ManifestLimits {
    pub timeout_ms: Option<u64>,
    pub memory_mb: Option<u64>,
    pub max_output_bytes: Option<u64>,
}

static DEFAULT_WASM_ENGINE: LazyLock<Engine> = LazyLock::new(|| {
    let mut config = Config::new();
    config.wasm_component_model(true);
    config.epoch_interruption(true);
    config.cache(Some(
        wasmtime::Cache::new(wasmtime::CacheConfig::default())
            .expect("initial engine creation (cache initialization) should not fail"),
    ));
    let engine = Engine::new(&config).expect("initial engine creation should not fail.");
    {
        let engine = engine.clone();
        thread::spawn(move || loop {
            thread::sleep(EPOCH_TICK);
            engine.increment_epoch();
        });
    }
    engine
});

/// Sets up [`wasmtime::Engine`].
pub fn shared_engine() -> Engine {
    DEFAULT_WASM_ENGINE.clone()
}

/// Constructs [`wasmtime::StoreLimits`].
pub fn store_limits(memory_mb: u64) -> StoreLimits {
    let max_bytes = memory_mb.saturating_mul(1024 * 1024) as usize;
    StoreLimitsBuilder::new().memory_size(max_bytes).build()
}

pub fn run_wasm_with_deadline<T, R, F>(store: &mut Store<T>, timeout_ms: u64, f: F) -> R
where
    F: FnOnce(&mut Store<T>) -> R,
{
    let tick_ms = EPOCH_TICK.as_millis().max(1) as u64;
    let ticks = timeout_ms.div_ceil(tick_ms).max(1);
    store.set_epoch_deadline(ticks);

    f(store)
}

pub async fn run_wasm_with_deadline_async<T, R, F, Fut>(
    mut store: Store<T>,
    timeout_ms: u64,
    f: F,
) -> R
where
    T: Send + 'static,
    F: FnOnce(Store<T>) -> Fut,
    Fut: Future<Output = R>,
{
    let tick_ms = EPOCH_TICK.as_millis().max(1) as u64;
    let ticks = timeout_ms.div_ceil(tick_ms).max(1);
    store.set_epoch_deadline(ticks);

    f(store).await
}

/// Logging function exposed to the plugin module.
pub fn wasm_module_log(module_id: &str, level: &str, message: &str) {
    // Bounded, side-op-free-to-the-world logging. Never panics.
    match level {
        "warn" => log::warn!("[wasm_module {} {}] {}", module_id, level, message),
        "error" => log::error!("[wasm_module {} {}] {}", module_id, level, message),
        "info" => log::info!("[wasm_module {} {}] {}", module_id, level, message),
        "debug" => log::debug!("[wasm_module {} {}] {}", module_id, level, message),
        "trace" => log::trace!("[wasm_module {} {}] {}", module_id, level, message),
        _ => log::info!(
            "[wasm_module {} {}] {} (unknown loglevel={level})",
            module_id,
            level,
            message
        ),
    }
}

/// Get wasm module name from a possibly unparsable toml file.
pub fn best_effort_name(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let header: WasmManifestHeader = toml::from_str(&text).ok()?;
    (!header.name().trim().is_empty()).then(|| header.name().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct VersionManifest {
        api_version: Version,
    }

    #[test]
    fn api_version_deserializes_as_semver() {
        let manifest: VersionManifest = toml::from_str(r#"api_version = "1.2.3""#).unwrap();
        assert_eq!(manifest.api_version, Version::new(1, 2, 3));
    }

    #[test]
    fn api_version_rejects_invalid_semver_and_non_string_values() {
        for invalid in [
            r#"api_version = "1.2""#,
            r#"api_version = "01.2.3""#,
            "api_version = 1.2",
        ] {
            assert!(
                toml::from_str::<VersionManifest>(invalid).is_err(),
                "{invalid}"
            );
        }
    }

    const VALID_HEADER_ONLY: &str = r#"
name = "@example/context-injector"
version = "0.1.0"
kind = "middleware.wasm_module"
api_version = "1.0.0"
source = "SOURCE.wasm"
trust = "sandboxed-runtime"

[limits]
timeout_ms = 3000
memory_mb = 32
max_output_bytes = 65536
"#;

    #[test]
    fn description_is_optional_and_parsed_when_present() {
        let m: WasmManifestHeader = toml::from_str(VALID_HEADER_ONLY).unwrap();
        assert_eq!(m.description(), "");
        // Present (top-level key) → parsed through.
        let with_desc = VALID_HEADER_ONLY.replace(
            "version = \"0.1.0\"",
            "version = \"0.1.0\"\ndescription = \"Guards the build.\"",
        );
        let m: WasmManifestHeader = toml::from_str(&with_desc).unwrap();
        assert_eq!(m.description(), "Guards the build.");
    }

    #[test]
    fn manifest_with_empty_name_fails() {
        let bad = VALID_HEADER_ONLY.replace("name = \"@example/context-injector\"", "name = \"\"");
        let m: WasmManifestHeader = toml::from_str(&bad).unwrap();
        let err = m.validate().expect_err("must be error");
        assert_eq!(err.code(), "manifest.missing_name");
    }

    #[test]
    fn manifest_with_empty_source_fails() {
        let bad = VALID_HEADER_ONLY.replace("SOURCE.wasm", "");
        let m: WasmManifestHeader = toml::from_str(&bad).unwrap();
        let err = m.validate().expect_err("must be error");
        assert_eq!(err.code(), "manifest.missing_source");
    }

    #[test]
    fn wasi_network_requires_wasi() {
        let bad = format!(
            "{}\n{}",
            VALID_HEADER_ONLY, "[links]\nwasi_network = true\n"
        );
        let m: WasmManifestHeader = toml::from_str(&bad).unwrap();
        let err = m.validate().expect_err("should emit a validation error");
        assert!(matches!(
            err,
            ManifestError::WasiRequired { feature } if feature == "wasi_network"
        ));
    }

    #[test]
    fn wasi_http_requires_wasi() {
        let bad = format!("{}\n{}", VALID_HEADER_ONLY, "[links]\nwasi_http = true\n");
        let m: WasmManifestHeader = toml::from_str(&bad).unwrap();
        let err = m.validate().expect_err("should emit a validation error");
        assert!(matches!(
            err,
            ManifestError::WasiRequired { feature } if feature == "wasi_http"
        ));
    }
}
