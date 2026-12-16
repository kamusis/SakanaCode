//! The active provider's models: read from the `models.json` cache at first
//! use, then replaced by each successful `/models` fetch.
//!
//! Lookup is exact-id only: an id missing from the list falls back to
//! conservative defaults rather than inheriting a family's values.
//!
//! The auto-compaction limit leaves headroom below the window because the
//! compaction trigger only runs at turn boundaries — a tool-heavy turn grows
//! the context well past the point where the check last looked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, Once, RwLock};

use serde::{Deserialize, Serialize};

use crate::client::LlmError;
use crate::constants::agent::{AUTO_COMPACT_WINDOW_PERCENT, FALLBACK_AUTO_COMPACT_TOKEN_LIMIT};
use crate::constants::path::MODELS_CACHE_FILE;
use crate::providers::{self, Provider};

static MODELS: LazyLock<RwLock<BTreeMap<String, Vec<ModelMetadata>>>> = LazyLock::new(|| {
    let mut map = BTreeMap::new();
    if let Some(path) = cache_path() {
        let mut file = CacheFile::read(&path);
        for provider in providers::all() {
            let cached = file.take(&provider.id);
            if !cached.is_empty() {
                map.insert(provider.id.clone(), cached);
            }
        }
    }
    RwLock::new(map)
});

/// Serializes `models.json` read-modify-write cycles without blocking in-memory
/// `MODELS` readers during disk I/O.
static CACHE_LOCK: Mutex<()> = Mutex::new(());

/// One model from `/models`, including local overrides, stored in `models.json`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelMetadata {
    pub id: String,
    /// Context window the endpoint reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_representative: Option<bool>,
    /// Whether the model should appear first in the picker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_preferred: Option<bool>,
    /// If True, this model will not be registered in Sakana Code.
    #[serde(default)]
    pub disabled: bool,
}

impl ModelMetadata {
    /// One `/models` item. Metadata stays untyped so a malformed value only
    /// drops that field: failing the listing would also fail the GUI's API key
    /// check.
    pub(crate) fn from_json_value(value: serde_json::Value) -> serde_json::Result<Self> {
        #[derive(Deserialize)]
        struct Item {
            id: String,
            #[serde(default)]
            context_window: serde_json::Value,
            #[serde(default)]
            is_representative: serde_json::Value,
            #[serde(default)]
            is_preferred: serde_json::Value,
            #[serde(default)]
            disabled: serde_json::Value,
        }

        let item: Item = serde_json::from_value(value)?;
        Ok(Self {
            id: item.id.trim().to_owned(),
            context_window: item.context_window.as_u64().filter(|&w| w > 0),
            is_representative: item.is_representative.as_bool(),
            is_preferred: item.is_preferred.as_bool(),
            disabled: item.disabled.as_bool().unwrap_or_default(),
        })
    }
}

/// Compute the auto-compaction limit as a share of the context window.
///
/// Use `u128` so even `u64::MAX` cannot overflow during multiplication.
const fn limit_for_window(context_window: u64) -> u64 {
    (context_window as u128 * AUTO_COMPACT_WINDOW_PERCENT as u128 / 100) as u64
}

/// Fetch the active provider's models, then store and cache them. Returns the
/// ids in listing order.
pub async fn refresh(api_key: &str) -> Result<Vec<String>, LlmError> {
    let fetched = providers::active().list_models(api_key).await?;
    let ids = fetched.iter().map(|m| m.id.clone()).collect();
    update(fetched);
    Ok(ids)
}

/// Fetch models concurrently for every enabled provider with credentials.
///
/// Updates the in-memory catalog and `models.json` cache for each provider
/// that succeeds; providers whose fetch fails retain their cached models.
/// Returns canonical `provider/model` ids in provider listing order.
pub async fn refresh_all() -> Vec<String> {
    let results = fetch_providers(providers::all(), Provider::resolve_api_key).await;
    let (canonical, updates) = {
        let mut models = MODELS.write().unwrap();
        apply_refresh_results(&mut models, results)
    };
    if !updates.is_empty() {
        if let Some(path) = cache_path() {
            let _guard = CACHE_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            save_many(&path, &updates);
        }
    }
    canonical
}

async fn fetch_providers(
    providers: &[Provider],
    resolve_key: impl Fn(&Provider) -> Option<String>,
) -> Vec<(&str, Result<Vec<ModelMetadata>, LlmError>)> {
    let tasks: Vec<_> = providers
        .iter()
        .filter_map(|provider| {
            let api_key = resolve_key(provider)?;
            Some(async move {
                let result = provider.list_models(&api_key).await;
                (provider.id.as_str(), result)
            })
        })
        .collect();
    futures::future::join_all(tasks).await
}

fn apply_refresh_results<'a>(
    store: &mut BTreeMap<String, Vec<ModelMetadata>>,
    results: Vec<(&'a str, Result<Vec<ModelMetadata>, LlmError>)>,
) -> (Vec<String>, Vec<(&'a str, Vec<ModelMetadata>)>) {
    let mut canonical = Vec::new();
    let mut updates = Vec::new();
    for (provider_id, result) in results {
        match result {
            Ok(fetched) => {
                for m in &fetched {
                    canonical.push(providers::canonical_model_id(provider_id, &m.id));
                }
                updates.push((provider_id, fetched.clone()));
                store.insert(provider_id.to_owned(), fetched);
            }
            Err(err) => {
                log::warn!("sakanacode: can't list models for provider {provider_id}: {err}");
                if let Some(cached) = store.get(provider_id) {
                    for m in cached {
                        canonical.push(providers::canonical_model_id(provider_id, &m.id));
                    }
                }
            }
        }
    }
    (canonical, updates)
}

/// Replace the active provider's models with a fetched list.
pub(crate) fn update(fetched: Vec<ModelMetadata>) {
    let provider_id = providers::active().id.as_str();
    let to_save = fetched.clone();
    {
        let mut models = MODELS.write().unwrap();
        models.insert(provider_id.to_owned(), fetched);
    }
    if let Some(path) = cache_path() {
        let _guard = CACHE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        save(&path, provider_id, &to_save);
    }
}

/// The active provider's model ids, cached or fetched, in listing order.
pub fn model_ids() -> Vec<String> {
    MODELS
        .read()
        .unwrap()
        .get(&providers::active().id)
        .map_or_default(|list| list.iter().map(|m| m.id.clone()).collect())
}

/// Canonical `provider/model` ids across all enabled providers that have
/// credentials, in provider listing order.
pub fn canonical_model_ids() -> Vec<String> {
    let models = MODELS.read().unwrap();
    let mut out = Vec::new();
    for provider in providers::all() {
        if provider.resolve_api_key().is_none() {
            continue;
        }
        if let Some(list) = models.get(&provider.id) {
            for m in list {
                out.push(providers::canonical_model_id(&provider.id, &m.id));
            }
        }
    }
    out
}

/// The efforts `model_id` accepts, from `providers.json`.
///
/// Accepts either bare `model` (including wire ids containing `/` when listed
/// on the default provider) or canonical `provider/model`.
pub fn reasoning_efforts(model_id: &str) -> Vec<String> {
    let models = MODELS.read().unwrap();
    reasoning_efforts_in(providers::all(), &models, model_id)
}

fn reasoning_efforts_in(
    all_providers: &[Provider],
    store: &BTreeMap<String, Vec<ModelMetadata>>,
    model_id: &str,
) -> Vec<String> {
    if let Some(default) = all_providers.first() {
        if store
            .get(&default.id)
            .is_some_and(|list| list.iter().any(|m| m.id == model_id))
        {
            return default.efforts_for(model_id).into_owned();
        }
    }
    providers::resolve_provider_and_model(all_providers, model_id)
        .map_or_default(|(provider, wire_id)| provider.efforts_for(wire_id).into_owned())
}

/// Whether a picker should list `model_id`: anything its provider doesn't mark
/// `false`, since only Sakana AI reports the flag.
pub fn is_representative(model_id: &str) -> bool {
    read_model(model_id, |model| model.is_representative).unwrap_or(true)
}

/// Exact-id lookup. `None` for models not in the catalog; callers use the
/// `FALLBACK_*` constants.
pub fn lookup(model_id: &str) -> Option<ModelMetadata> {
    read_model(model_id, |model| Some(model.clone()))
}

/// Get the model's reported context window, or zero when it is unknown.
pub fn context_window(model_id: Option<&str>) -> u64 {
    model_id
        .and_then(|id| read_model(id, |model| model.context_window.filter(|&w| w > 0)))
        .unwrap_or(0)
}

/// Whether `model_id` should appear first in the picker; absent means false.
pub fn is_preferred(model_id: &str) -> bool {
    read_model(model_id, |model| model.is_preferred).unwrap_or(false)
}

/// `model_id`'s entry, read under the lock; only what `f` returns escapes.
/// Accepts either bare `model` (looked up under the default provider) or
/// canonical `provider/model`.
fn read_model<T>(model_id: &str, f: impl FnOnce(&ModelMetadata) -> Option<T>) -> Option<T> {
    let models = MODELS.read().unwrap();
    lookup_in(&models, providers::default_provider_id(), model_id).and_then(f)
}

fn lookup_in<'a>(
    store: &'a BTreeMap<String, Vec<ModelMetadata>>,
    default_provider: &str,
    model_id: &str,
) -> Option<&'a ModelMetadata> {
    // Exact match on the default provider first so bare wire ids that contain
    // `/` (e.g. `Qwen/Qwen3-Coder`) stay backward-compatible.
    if let Some(found) = store
        .get(default_provider)
        .and_then(|list| list.iter().find(|m| m.id == model_id))
    {
        return Some(found);
    }
    let (Some(provider_id), wire_id) = providers::split_model_spec(model_id) else {
        return None;
    };
    store.get(provider_id)?.iter().find(|m| m.id == wire_id)
}

/// The default auto-compaction limit for a model: a share of its window, or the
/// conservative fallback when that's unknown.
fn default_auto_compact_limit(model_id: &str) -> u64 {
    read_model(model_id, |model| model.context_window.filter(|&w| w > 0))
        .map_or(FALLBACK_AUTO_COMPACT_TOKEN_LIMIT, limit_for_window)
}

/// The auto-compaction limit for a model, honoring an optional user override.
///
/// The override can lower the trigger but not raise it past the model's
/// default limit (warned when clamped): the compaction check runs at the turn
/// boundary against the *previous* request's size, so the headroom above the
/// default is what absorbs a turn's growth — a trigger at the window itself
/// would overflow instead of compacting. A `None` model id (a client with no
/// model notion) resolves to the conservative fallback.
pub fn auto_compact_limit(model_id: Option<&str>, user_override: Option<u64>) -> u64 {
    static CLAMP_WARNING: Once = Once::new();

    let ceiling = model_id.map_or(
        FALLBACK_AUTO_COMPACT_TOKEN_LIMIT,
        default_auto_compact_limit,
    );
    match user_override {
        Some(n) if n > ceiling => {
            CLAMP_WARNING.call_once(|| {
                log::warn!(
                    "sakanacode: auto-compact limit {n} exceeds the {} limit; clamped to {ceiling}",
                    model_id.map_or_else(|| "default".to_owned(), |m| format!("model {m}")),
                );
            });
            ceiling
        }
        Some(n) => n,
        None => ceiling,
    }
}

fn cache_path() -> Option<PathBuf> {
    Some(crate::project_config::global_config_dir()?.join(MODELS_CACHE_FILE))
}

/// Store `fetched` as `provider`'s list in the cache at `path`, keeping the
/// other providers' lists.
fn save(path: &Path, provider: &str, fetched: &[ModelMetadata]) {
    save_many(path, &[(provider, fetched.to_vec())]);
}

/// Atomically replace multiple providers' cached lists in a single read-modify-write.
fn save_many(path: &Path, updates: &[(&str, Vec<ModelMetadata>)]) {
    let mut file = CacheFile::read(path);
    for (provider, fetched) in updates {
        file.take(provider);
        file.providers.push(CachedProvider {
            id: (*provider).to_owned(),
            models: fetched.clone(),
        });
    }
    if let Err(e) = file.write(path) {
        log::warn!("sakanacode: can't write {}: {e}", path.display());
    }
}

/// The `models.json` layout, mirroring `providers.json`.
#[derive(Default, Deserialize, Serialize)]
struct CacheFile {
    providers: Vec<CachedProvider>,
}

#[derive(Deserialize, Serialize)]
struct CachedProvider {
    id: String,
    models: Vec<ModelMetadata>,
}

impl CacheFile {
    /// The file at `path`; empty when missing, and logged when malformed.
    fn read(path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str(&text).unwrap_or_else(|e| {
            log::warn!("sakanacode: ignoring {}: {e}", path.display());
            Self::default()
        })
    }

    /// Remove and return `provider`'s models.
    fn take(&mut self, provider: &str) -> Vec<ModelMetadata> {
        match self.providers.iter().position(|p| p.id == provider) {
            Some(index) => self.providers.remove(index).models,
            None => Vec::new(),
        }
    }

    /// Atomic replace, so a crash or a second app never leaves a torn file.
    fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::constants::agent::FALLBACK_CONTEXT_WINDOW;

    fn model(id: &str) -> ModelMetadata {
        ModelMetadata {
            id: id.to_owned(),
            context_window: Some(1_000_000),
            is_representative: None,
            is_preferred: None,
            disabled: false,
        }
    }

    #[test]
    fn limit_is_the_exact_share_of_the_window() {
        assert_eq!(limit_for_window(100), 85);
        assert_eq!(limit_for_window(1_000_000), 850_000);
        assert_eq!(limit_for_window(u64::MAX), 15_679_732_462_653_118_872);
    }

    #[test]
    fn save_replaces_the_providers_list_and_keeps_the_others() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MODELS_CACHE_FILE);
        save(&path, "openai", &[model("gpt")]);
        save(&path, "sakana", &[model("fugu"), model("retired")]);
        save(&path, "sakana", &[model("fugu"), model("new")]);

        let mut file = CacheFile::read(&path);
        assert_eq!(file.take("sakana"), [model("fugu"), model("new")]);
        assert_eq!(file.take("openai"), [model("gpt")]);
    }

    /// Deleting the file, or the whole config dir, while the app runs only
    /// means the next fetch recreates them.
    #[test]
    fn save_recreates_a_deleted_cache_and_dir() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sakana").join(MODELS_CACHE_FILE);
        save(&path, "sakana", &[model("fugu")]);

        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        save(&path, "sakana", &[model("fugu")]);
        assert_eq!(CacheFile::read(&path).take("sakana"), [model("fugu")]);
    }

    #[test]
    fn missing_or_malformed_cache_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MODELS_CACHE_FILE);
        assert!(CacheFile::read(&path).providers.is_empty());
        std::fs::write(&path, "{ not json").unwrap();
        assert!(CacheFile::read(&path).providers.is_empty());
    }

    #[test]
    fn unknown_ids_fall_back_conservatively() {
        assert!(lookup("no-such-model").is_none(), "no prefix inheritance");
        assert_eq!(
            default_auto_compact_limit("no-such-model"),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
    }

    /// Override precedence and clamping of the auto-compaction limit.
    #[test]
    fn auto_compact_limit_resolution() {
        // No override: the catalog default (or the fallback).
        assert_eq!(
            auto_compact_limit(None, None),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );

        // An override can lower the trigger, but not raise it past the
        // catalog default.
        assert_eq!(auto_compact_limit(Some("fugu"), Some(100_000)), 100_000);
        assert_eq!(
            auto_compact_limit(Some("fugu-ultra"), Some(1_000_000)),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
        assert_eq!(
            auto_compact_limit(Some("no-such-model"), Some(500_000)),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
        // However large the override, the resolved limit keeps headroom below
        // every cataloged window.
        for m in [
            Some("fugu"),
            Some("fugu-ultra"),
            Some("fugu-ultra-v1.1"),
            Some("fugu-max"),
            Some("fugu-ultra-v2.0"),
            None,
        ] {
            let window = m
                .and_then(lookup)
                .and_then(|meta| meta.context_window)
                .unwrap_or(FALLBACK_CONTEXT_WINDOW);
            assert!(
                auto_compact_limit(m, Some(u64::MAX)) < window,
                "{m:?}: resolved limit must stay below the window"
            );
        }
    }

    #[test]
    fn lookup_in_routes_bare_and_canonical_specs_without_collision() {
        let mut store = BTreeMap::new();
        let mut sakana_shared = model("shared");
        sakana_shared.context_window = Some(128_000);
        let mut slashed = model("Qwen/Qwen3-Coder");
        slashed.context_window = Some(256_000);
        let mut minimax_shared = model("shared");
        minimax_shared.context_window = Some(512_000);
        store.insert(
            "sakana".to_owned(),
            vec![model("fugu-max"), sakana_shared, slashed.clone()],
        );
        store.insert(
            "minimax-cn".to_owned(),
            vec![model("MiniMax-M4"), minimax_shared, slashed],
        );

        assert_eq!(
            lookup_in(&store, "sakana", "fugu-max").map(|m| m.id.as_str()),
            Some("fugu-max")
        );
        assert_eq!(
            lookup_in(&store, "sakana", "sakana/fugu-max").map(|m| m.id.as_str()),
            Some("fugu-max")
        );
        assert_eq!(
            lookup_in(&store, "sakana", "minimax-cn/MiniMax-M4").map(|m| m.id.as_str()),
            Some("MiniMax-M4")
        );
        assert!(lookup_in(&store, "sakana", "MiniMax-M4").is_none());
        assert_eq!(
            lookup_in(&store, "sakana", "shared").and_then(|m| m.context_window),
            Some(128_000)
        );
        assert_eq!(
            lookup_in(&store, "sakana", "minimax-cn/shared").and_then(|m| m.context_window),
            Some(512_000)
        );

        // Regression test: bare wire ids containing `/` still match the default
        // provider, and canonical `provider/org/model` matches the named provider.
        assert_eq!(
            lookup_in(&store, "sakana", "Qwen/Qwen3-Coder").and_then(|m| m.context_window),
            Some(256_000)
        );
        assert_eq!(
            lookup_in(&store, "sakana", "minimax-cn/Qwen/Qwen3-Coder")
                .and_then(|m| m.context_window),
            Some(256_000)
        );

        let providers: Vec<Provider> = serde_json::from_value(serde_json::json!([
            {
                "id": "sakana",
                "base_url": "https://api.sakana.ai/v1",
                "reasoning_efforts": ["high", "xhigh"]
            },
            {
                "id": "minimax-cn",
                "base_url": "https://api.minimaxi.com/v1",
                "reasoning_efforts": []
            }
        ]))
        .unwrap();
        assert_eq!(
            reasoning_efforts_in(&providers, &store, "Qwen/Qwen3-Coder"),
            vec!["high", "xhigh"]
        );
        assert_eq!(
            reasoning_efforts_in(&providers, &store, "minimax-cn/Qwen/Qwen3-Coder"),
            Vec::<String>::new()
        );
        assert_eq!(
            reasoning_efforts_in(&providers, &store, "unknown-provider/foo"),
            Vec::<String>::new()
        );
    }

    #[tokio::test]
    async fn multi_provider_refresh_fetches_authenticated_providers_and_keeps_cache_on_error() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let ok_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{"id": "MiniMax-M4", "context_window": 256000}]
            })))
            .mount(&ok_server)
            .await;

        let failing_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("down"))
            .mount(&failing_server)
            .await;

        let providers: Vec<Provider> = serde_json::from_value(serde_json::json!([
            {
                "id": "sakana",
                "base_url": failing_server.uri(),
                "reasoning_efforts": ["high"]
            },
            {
                "id": "minimax-cn",
                "base_url": ok_server.uri(),
                "reasoning_efforts": []
            },
            {
                "id": "unauth",
                "base_url": "https://never-called.invalid/v1",
                "reasoning_efforts": []
            }
        ]))
        .unwrap();

        let results = fetch_providers(&providers, |p| match p.id.as_str() {
            "sakana" => Some("k-sakana".to_owned()),
            "minimax-cn" => Some("k-minimax".to_owned()),
            _ => None,
        })
        .await;

        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join(MODELS_CACHE_FILE);
        let mut store = BTreeMap::new();
        store.insert("sakana".to_owned(), vec![model("fugu-max")]);

        let (canonical, updates) = apply_refresh_results(&mut store, results);
        save_many(&cache, &updates);
        assert_eq!(
            canonical,
            vec!["sakana/fugu-max", "minimax-cn/MiniMax-M4"],
            "failed provider retains cached models; unauthenticated provider is skipped"
        );
        assert_eq!(
            CacheFile::read(&cache).take("minimax-cn")[0].context_window,
            Some(256_000)
        );
    }
}
