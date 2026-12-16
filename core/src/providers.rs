//! Model providers: bundled defaults merged with `~/.sakana/providers.json`.
//!
//! The app never writes that file, so updates to bundled providers still
//! reach everyone who did not override them. User entries with the same `id`
//! override the bundled entry in place; new entries are appended.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::client::LlmError;
use crate::constants::llm_api::{LIST_MODELS_TIMEOUT, QUERY_QUOTA_TIMEOUT};
use crate::constants::path::PROVIDERS_FILE;
use crate::model_catalog::ModelMetadata;

const BUNDLED_FILE: &str = include_str!("../providers.json");

#[derive(Deserialize)]
struct ProvidersFile {
    providers: Vec<Provider>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum Login {
    #[default]
    NotSupported,
    Sakana {
        console_url: String,
    },
}

/// Struct contains environment variable keys for overriding variables.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
struct EnvKeys {
    base_url: Option<String>,
    api_key: Option<String>,
    sakana_console_url: Option<String>,
}

/// Method for model listing
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum ModelListOp {
    ModelsApi {
        #[serde(default)]
        extra_headers: Vec<(String, String)>,
    },
    Static {
        #[serde(default)]
        models: Vec<ModelMetadata>,
    },
}

/// Where a provider's API key was resolved from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiKeySource {
    /// Configured environment variable (e.g. `SAKANA_API_KEY`, `MINIMAX_API_KEY`).
    Env,
    /// Per-provider entry in the credential vault (`provider/<id>`).
    Vault,
    /// System key saved by `sakana login` (`system/api_key`).
    Login,
}

impl Default for ModelListOp {
    fn default() -> Self {
        Self::ModelsApi {
            extra_headers: Vec::default(),
        }
    }
}

/// Method for querying the user's quota.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum QuotaMethod {
    #[default]
    Unknown,
    Sakana,
}

/// Pay-as-you-go balance, in micro-USD.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PaygUsage {
    pub available_amount_micro_usd: u64,
}

/// A usage share of a limit that resets at `reset_at`. The Sakana AI API sends
/// no reset for a period without usage yet.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct TimedLimit {
    pub usage_percent: f64,
    #[serde(default)]
    pub reset_at: Option<jiff::Timestamp>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BillingMode {
    Subscription,
    #[serde(rename = "subscription_then_payasyougo")]
    SubscriptionThenPayg,
    #[serde(rename = "payasyougo")]
    Payg,
    PostpaidInvoice,
    #[default]
    #[serde(other)]
    Unknown,
}

/// The user's quota as the provider reports it.
///
/// Every section is optional: a provider may report only some of them, and the
/// default (all `None`) means "no quota information".
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Quota {
    #[serde(default)]
    pub billing_mode: BillingMode,
    #[serde(default)]
    pub window_usage: Option<TimedLimit>,
    #[serde(default)]
    pub weekly_usage: Option<TimedLimit>,
    #[serde(default)]
    pub pay_as_you_go: Option<PaygUsage>,
}

impl Quota {
    /// Return a quota with no known usage or balance information.
    pub fn unknown() -> Self {
        Self {
            window_usage: None,
            weekly_usage: None,
            pay_as_you_go: None,
            billing_mode: BillingMode::Unknown,
        }
    }
}

impl Default for Quota {
    fn default() -> Self {
        Self::unknown()
    }
}

/// One `providers.json` entry.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct Provider {
    pub id: String,
    pub base_url: String,
    /// The efforts this provider's models accept.
    pub reasoning_efforts: Vec<String>,
    /// Local overrides for `/models` metadata, keyed by model id.
    #[serde(default)]
    model_override: BTreeMap<String, serde_json::Value>,
    /// Definition of overridable variables.
    #[serde(default)]
    env_keys: EnvKeys,
    /// Method for model listing
    #[serde(default)]
    model_list: ModelListOp,
    /// Provider specific method for obtaining a key.
    ///
    /// Currently only supported for sakana providers.
    #[serde(default)]
    login: Login,
    /// Method for querying the user's quota.
    #[serde(default)]
    quota: QuotaMethod,
    /// If true, exclude this provider from the active provider list.
    #[serde(default)]
    pub disabled: bool,
    /// Optional per-provider default for the `web_search` tool.
    #[serde(default)]
    pub web_search: Option<bool>,
}

impl Provider {
    /// The efforts `model_id` accepts: its own list, else the provider's.
    pub fn efforts_for(&self, model_id: &str) -> Cow<'_, [String]> {
        self.model_override
            .get(model_id)
            .and_then(|d| d.get("reasoning_efforts"))
            .and_then(|value| value.as_array())
            .map(|arr| {
                Cow::Owned(
                    arr.iter()
                        .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                        .collect(),
                )
            })
            .unwrap_or(Cow::Borrowed(&self.reasoning_efforts))
    }

    /// Resolve this provider's URL, honoring the environment variable when set.
    pub fn resolved_base_url(&self) -> String {
        self.env_keys.base_url.as_ref().map_or_else(
            || self.base_url.clone(),
            |key| {
                std::env::var(key)
                    .ok()
                    .map(|url| url.trim().to_owned())
                    .filter(|url| !url.is_empty())
                    .unwrap_or_else(|| self.base_url.clone())
            },
        )
    }

    /// Fetch this provider's models, applying local metadata overrides.
    ///
    /// An empty key sends no Authorization header. An empty model list is allowed;
    /// the caller decides whether to fall back to its default choices.
    pub async fn list_models(&self, api_key: &str) -> Result<Vec<ModelMetadata>, LlmError> {
        match &self.model_list {
            ModelListOp::ModelsApi { extra_headers } => {
                self.list_models_by_models_api(api_key, extra_headers).await
            }
            ModelListOp::Static { models } => Ok(self.apply_overrides_to_static(models)),
        }
    }

    fn apply_overrides_to_static(&self, raw: &[ModelMetadata]) -> Vec<ModelMetadata> {
        let mut models = Vec::with_capacity(raw.len());
        for entry in raw {
            let Ok(mut value) = serde_json::to_value(entry) else {
                continue;
            };
            self.apply_model_override(&mut value);
            if let Ok(model) = ModelMetadata::from_json_value(value) {
                if !model.id.is_empty()
                    && !model.disabled
                    && !models.iter().any(|m: &ModelMetadata| m.id == model.id)
                {
                    models.push(model);
                }
            }
        }
        models
    }

    fn apply_model_override(&self, value: &mut serde_json::Value) {
        let updates = value
            .get("id")
            .and_then(serde_json::Value::as_str)
            .and_then(|id| self.model_override.get(id.trim()))
            .and_then(serde_json::Value::as_object);
        if let (Some(base), Some(updates)) = (value.as_object_mut(), updates) {
            for (key, replacement) in updates {
                base.insert(key.clone(), replacement.clone());
            }
        }
    }

    fn new_request(&self, api_key: &str, rel_path: &str) -> reqwest::RequestBuilder {
        let url = format!(
            "{}/{}",
            self.resolved_base_url().trim_end_matches('/'),
            rel_path
        );
        let mut request = reqwest::Client::new().get(&url);
        if !api_key.trim().is_empty() {
            request = request.bearer_auth(api_key);
        }
        request
    }

    async fn list_models_by_models_api(
        &self,
        api_key: &str,
        extra_headers: &[(String, String)],
    ) -> Result<Vec<ModelMetadata>, LlmError> {
        #[derive(Deserialize, Debug)]
        struct ModelsResponse {
            data: Vec<serde_json::Value>,
        }

        let mut request = self
            .new_request(api_key, "models")
            .timeout(LIST_MODELS_TIMEOUT);
        for (name, value) in extra_headers {
            request = request.header(name, value);
        }

        let response = request
            .send()
            .await
            .map_err(|e| LlmError::Transport(format!("list models: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(LlmError::from_http_status(status.as_u16(), body, None));
        }
        let parsed: ModelsResponse = response
            .json()
            .await
            .map_err(|e| LlmError::Transport(format!("list models: bad response: {e}")))?;

        let mut models: Vec<ModelMetadata> = Vec::with_capacity(parsed.data.len());
        for mut value in parsed.data {
            self.apply_model_override(&mut value);
            let model = ModelMetadata::from_json_value(value)
                .map_err(|e| LlmError::Transport(format!("list models: bad response: {e}")))?;
            if !model.id.is_empty() && !model.disabled && !models.iter().any(|m| m.id == model.id) {
                models.push(model);
            }
        }
        Ok(models)
    }

    async fn quota_by_sakana_api(&self, api_key: &str) -> Result<Quota, LlmError> {
        let request = self
            .new_request(api_key, "usage")
            .timeout(QUERY_QUOTA_TIMEOUT);
        let response = request
            .send()
            .await
            .map_err(|e| LlmError::Transport(format!("query quota: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(LlmError::from_http_status(status.as_u16(), body, None));
        }
        let quota: Quota = response
            .json()
            .await
            .map_err(|e| LlmError::Transport(format!("query quota: bad response: {e}")))?;
        Ok(quota)
    }

    /// Return the Sakana AI console URL when this provider uses Sakana AI login.
    ///
    /// This URL can be overridden by the environmental variable `SAKANA_CONSOLE_URL`.
    pub fn sakana_console_url(&self) -> Option<Cow<'_, str>> {
        if let Login::Sakana { console_url } = &self.login {
            self.env_keys.sakana_console_url.as_ref().map_or(
                Some(Cow::Borrowed(console_url.as_str())),
                |key| {
                    Some(
                        std::env::var(key)
                            .ok()
                            .map(|url| url.trim().to_owned())
                            .filter(|url| !url.is_empty())
                            .map_or_else(|| Cow::Borrowed(console_url.as_str()), Cow::Owned),
                    )
                },
            )
        } else {
            None
        }
    }

    /// Return the configured environment variable name for this provider's API key.
    pub fn api_key_env_name(&self) -> Option<&str> {
        self.env_keys.api_key.as_deref()
    }

    /// Return API key from the environment variable, if configured.
    pub fn api_key_from_env(&self) -> Option<String> {
        self.env_keys
            .api_key
            .as_ref()
            .and_then(|k| std::env::var(k).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    }

    /// Resolve this provider's API key and where it came from:
    /// 1. Configured environment variable (`env_keys.api_key`),
    /// 2. Per-provider entry in the credential vault (`provider/<id>`),
    /// 3. For the Sakana / bundled default provider only, the system key saved
    ///    by `sakana login`.
    pub fn resolve_api_key_with_source(&self) -> Option<(String, ApiKeySource)> {
        self.resolve_api_key_with_source_in(
            || self.api_key_from_env(),
            || crate::credentials::get("provider", &self.id),
            crate::credentials::load_api_key,
        )
    }

    fn resolve_api_key_with_source_in(
        &self,
        from_env: impl FnOnce() -> Option<String>,
        from_vault: impl FnOnce() -> Option<String>,
        from_system_login: impl FnOnce() -> Option<String>,
    ) -> Option<(String, ApiKeySource)> {
        if let Some(key) = from_env()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
        {
            return Some((key, ApiKeySource::Env));
        }
        if let Some(key) = from_vault()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
        {
            return Some((key, ApiKeySource::Vault));
        }
        if self.uses_system_login_key() {
            if let Some(key) = from_system_login()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
            {
                return Some((key, ApiKeySource::Login));
            }
        }
        None
    }

    /// Resolve this provider's API key from env or credential storage.
    pub fn resolve_api_key(&self) -> Option<String> {
        self.resolve_api_key_with_source().map(|(key, _)| key)
    }

    /// Only Sakana login providers (or the bundled default provider id) may
    /// fall back to the legacy `system/api_key` saved by `sakana login`.
    /// Disabling the bundled provider must never leak `system/api_key` to a
    /// third-party provider that becomes `all()[0]`.
    fn uses_system_login_key(&self) -> bool {
        matches!(self.login, Login::Sakana { .. }) || self.id == bundled_default_id()
    }

    /// Return the user's quota, as reported by this provider.
    ///
    /// Quota is informational: a provider without a quota API, and a query
    /// that fails, both report the default (unknown) quota instead of an error.
    pub async fn quota(&self, api_key: &str) -> Quota {
        match self.quota {
            QuotaMethod::Unknown => Quota::unknown(),
            QuotaMethod::Sakana => self.quota_by_sakana_api(api_key).await.unwrap_or_else(|e| {
                log::warn!("sakanacode: can't query quota: {e}");
                Quota::unknown()
            }),
        }
    }
}

/// All enabled providers (bundled merged with `~/.sakana/providers.json`),
/// read once per process.
pub fn all() -> &'static [Provider] {
    static ALL: LazyLock<Vec<Provider>> = LazyLock::new(|| {
        load_all_from(BUNDLED_FILE, file_path().as_deref()).unwrap_or_else(|_| {
            parse_providers_file(BUNDLED_FILE).expect("bundled providers.json parses")
        })
    });
    &ALL
}

/// The bundled default provider's id (`sakana`), independent of user overrides
/// or `disabled: true`.
fn bundled_default_id() -> &'static str {
    static ID: LazyLock<String> = LazyLock::new(|| {
        parse_providers_file(BUNDLED_FILE)
            .expect("bundled providers.json parses")
            .into_iter()
            .next()
            .expect("bundled providers.json lists at least one provider")
            .id
    });
    &ID
}

/// The active (default) provider, read once per process.
pub fn active() -> &'static Provider {
    &all()[0]
}

/// The default provider id (used when a model spec has no `provider/` prefix).
pub fn default_provider_id() -> &'static str {
    &active().id
}

/// Split a model spec into `(Option<provider_id>, wire_model_id)`.
///
/// `"minimax-cn/MiniMax-M4"` -> `(Some("minimax-cn"), "MiniMax-M4")`.
/// `"vllm/Qwen/Qwen3"` -> `(Some("vllm"), "Qwen/Qwen3")`.
/// `"fugu-max"` -> `(None, "fugu-max")`.
pub fn split_model_spec(spec: &str) -> (Option<&str>, &str) {
    let trimmed = spec.trim();
    match trimmed.split_once('/') {
        Some((provider, model)) => (Some(provider), model),
        None => (None, trimmed),
    }
}

/// Format the canonical `provider/model` identifier.
pub fn canonical_model_id(provider_id: &str, wire_model_id: &str) -> String {
    format!("{provider_id}/{wire_model_id}")
}

/// Normalize a model spec into canonical `provider/model` form using the given
/// default provider id for bare specs.
fn canonicalize_with_default(spec: &str, default_provider: &str) -> String {
    let trimmed = spec.trim();
    match split_model_spec(trimmed) {
        (Some(_), _) => trimmed.to_owned(),
        (None, "") => String::new(),
        (None, model) => canonical_model_id(default_provider, model),
    }
}

/// Normalize a bare model spec (e.g. `"fugu-max"`) to canonical
/// `"<default_provider>/fugu-max"`. Already-qualified specs stay as-is.
pub fn canonicalize_model_id(spec: &str) -> String {
    canonicalize_with_default(spec, default_provider_id())
}

/// Whether two model specs refer to the same `(provider, wire_model)` pair.
pub fn same_model_spec(a: &str, b: &str) -> bool {
    canonicalize_model_id(a) == canonicalize_model_id(b)
}

/// Resolve a model spec against `providers`:
/// - `"provider/model"` looks up `provider` explicitly (returns `None` if unknown or `model` is empty).
/// - Bare `"model"` resolves to `providers.first()` (returns `None` if `model` is empty).
pub fn resolve_provider_and_model<'p, 's>(
    providers: &'p [Provider],
    spec: &'s str,
) -> Option<(&'p Provider, &'s str)> {
    let (provider_id, model_id) = split_model_spec(spec);
    if model_id.is_empty() {
        return None;
    }
    let provider = match provider_id {
        Some(id) => providers.iter().find(|p| p.id == id)?,
        None => providers.first()?,
    };
    Some((provider, model_id))
}

/// Resolve a model spec against all enabled providers.
pub fn resolve_model(spec: &str) -> Option<(&'static Provider, &str)> {
    resolve_provider_and_model(all(), spec)
}

/// The API-key variables of every provider in the user's file and the bundled
/// one, so what the shell tools hide does not depend on the active provider.
pub(crate) fn api_key_envs() -> &'static [String] {
    static NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
        let user = file_path().and_then(|path| std::fs::read_to_string(path).ok());
        [Some(BUNDLED_FILE), user.as_deref()]
            .into_iter()
            .flatten()
            .flat_map(api_key_envs_in)
            .collect()
    });
    &NAMES
}

/// The API-key variables named in `text`; none when it does not parse.
fn api_key_envs_in(text: &str) -> Vec<String> {
    serde_json::from_str::<ProvidersFile>(text)
        .map_or_else(|_| Vec::new(), |file| file.providers)
        .into_iter()
        .filter_map(|provider| provider.env_keys.api_key)
        .collect()
}

/// Errors if `~/.sakana/providers.json` exists but can't be used. Clients stop
/// on this at startup: falling back to the bundled provider would send the
/// user's key to the wrong endpoint.
pub fn check() -> anyhow::Result<()> {
    file_path().map_or(Ok(()), |path| check_at(&path))
}

fn file_path() -> Option<PathBuf> {
    Some(crate::project_config::global_config_dir()?.join(PROVIDERS_FILE))
}

fn check_at(path: &Path) -> anyhow::Result<()> {
    if path.exists() {
        load_all_from(BUNDLED_FILE, Some(path)).with_context(|| {
            format!(
                "can't use {} (fix or delete it, then restart)",
                path.display()
            )
        })?;
    }
    Ok(())
}

/// Load bundled providers and, when `user_path` exists, merge its entries on top.
fn load_all_from(bundled_text: &str, user_path: Option<&Path>) -> anyhow::Result<Vec<Provider>> {
    let bundled = parse_providers_file(bundled_text)?;
    let Some(path) = user_path.filter(|p| p.exists()) else {
        let enabled: Vec<Provider> = bundled.into_iter().filter(|p| !p.disabled).collect();
        anyhow::ensure!(!enabled.is_empty(), "it lists no enabled providers");
        return Ok(enabled);
    };
    let user_text = std::fs::read_to_string(path)?;
    let user = parse_providers_file(&user_text)?;
    merge_providers(bundled, user)
}

/// Merge `user` providers onto `bundled`: same `id` overrides in place, new
/// ids append in order, and entries marked `disabled: true` are dropped.
fn merge_providers(
    mut bundled: Vec<Provider>,
    user: Vec<Provider>,
) -> anyhow::Result<Vec<Provider>> {
    for provider in user {
        if let Some(existing) = bundled.iter_mut().find(|p| p.id == provider.id) {
            *existing = provider;
        } else {
            bundled.push(provider);
        }
    }
    bundled.retain(|p| !p.disabled);
    anyhow::ensure!(!bundled.is_empty(), "it lists no enabled providers");
    Ok(bundled)
}

fn parse_providers_file(text: &str) -> anyhow::Result<Vec<Provider>> {
    let file: ProvidersFile = serde_json::from_str(text)?;
    anyhow::ensure!(!file.providers.is_empty(), "it lists no providers");
    let mut seen = HashSet::with_capacity(file.providers.len());
    for provider in &file.providers {
        anyhow::ensure!(!provider.id.is_empty(), "provider id is empty");
        anyhow::ensure!(
            provider
                .id
                .bytes()
                .all(|b| b.is_ascii_graphic() && b != b'/'),
            "provider id {:?} may only contain printable ASCII without '/'",
            provider.id
        );
        anyhow::ensure!(
            seen.insert(provider.id.as_str()),
            "duplicate provider id {:?}",
            provider.id
        );
    }
    Ok(file.providers)
}

#[cfg(test)]
fn parse_first_provider(text: &str) -> anyhow::Result<Provider> {
    Ok(parse_providers_file(text)?.into_iter().next().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn provider_for(server: &MockServer) -> Provider {
        let mut provider = parse_first_provider(BUNDLED_FILE).unwrap();
        provider.base_url = server.uri();
        provider
    }

    fn write(dir: &tempfile::TempDir, body: &str) -> PathBuf {
        let path = dir.path().join(PROVIDERS_FILE);
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn api_key_envs_cover_every_listed_provider() {
        let listed = r#"{"providers": [
            {"id": "a", "base_url": "https://a.invalid", "reasoning_efforts": [],
             "env_keys": {"api_key": "A_API_KEY"}},
            {"id": "b", "base_url": "https://b.invalid", "reasoning_efforts": [],
             "env_keys": {"api_key": "B_API_KEY"}},
            {"id": "c", "base_url": "https://c.invalid", "reasoning_efforts": []}
        ]}"#;
        assert_eq!(api_key_envs_in(listed), ["A_API_KEY", "B_API_KEY"]);
        assert_eq!(api_key_envs_in(BUNDLED_FILE), ["SAKANA_API_KEY"]);
        assert!(api_key_envs_in("{ not json").is_empty());
    }

    #[test]
    fn user_providers_merge_with_bundled_and_bad_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_all_from(BUNDLED_FILE, Some(&write(&dir, "{ not json"))).is_err());
        assert!(load_all_from(BUNDLED_FILE, Some(&write(&dir, r#"{"providers": []}"#))).is_err());
        let no_efforts =
            r#"{"providers": [{"id": "openai", "base_url": "https://api.openai.com/v1"}]}"#;
        assert!(load_all_from(BUNDLED_FILE, Some(&write(&dir, no_efforts))).is_err());
        let slashed_id = r#"{"providers": [{"id": "bad/id", "base_url": "https://x.invalid", "reasoning_efforts": []}]}"#;
        assert!(load_all_from(BUNDLED_FILE, Some(&write(&dir, slashed_id))).is_err());
        let dup_id = r#"{"providers": [
            {"id": "dup", "base_url": "https://a.invalid", "reasoning_efforts": []},
            {"id": "dup", "base_url": "https://b.invalid", "reasoning_efforts": []}
        ]}"#;
        assert!(load_all_from(BUNDLED_FILE, Some(&write(&dir, dup_id))).is_err());

        // Appending a new provider keeps bundled `sakana` first.
        let path = write(
            &dir,
            r#"{"providers": [
                {"id": "minimax-cn", "base_url": "https://api.minimaxi.com/v1", "reasoning_efforts": [], "web_search": false}
            ]}"#,
        );
        let providers = load_all_from(BUNDLED_FILE, Some(&path)).unwrap();
        assert_eq!(providers.len(), 2);
        assert_eq!(providers[0].id, "sakana");
        assert_eq!(providers[1].id, "minimax-cn");
        assert_eq!(providers[1].base_url, "https://api.minimaxi.com/v1");
        assert_eq!(providers[1].web_search, Some(false));

        // Same id overrides bundled entry in place; `disabled: true` hides it.
        let override_path = write(
            &dir,
            r#"{"providers": [
                {"id": "sakana", "base_url": "https://custom.sakana.test/v1", "reasoning_efforts": ["high"]},
                {"id": "minimax-cn", "base_url": "https://api.minimaxi.com/v1", "reasoning_efforts": []}
            ]}"#,
        );
        let providers = load_all_from(BUNDLED_FILE, Some(&override_path)).unwrap();
        assert_eq!(providers[0].id, "sakana");
        assert_eq!(providers[0].base_url, "https://custom.sakana.test/v1");
        assert_eq!(providers[1].id, "minimax-cn");

        let disable_sakana = write(
            &dir,
            r#"{"providers": [
                {"id": "sakana", "base_url": "https://api.sakana.ai/v1", "reasoning_efforts": [], "disabled": true},
                {"id": "minimax-cn", "base_url": "https://api.minimaxi.com/v1", "reasoning_efforts": []}
            ]}"#,
        );
        let providers = load_all_from(BUNDLED_FILE, Some(&disable_sakana)).unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].id, "minimax-cn");

        // Disabling every provider is an error.
        let all_disabled = write(
            &dir,
            r#"{"providers": [
                {"id": "sakana", "base_url": "https://api.sakana.ai/v1", "reasoning_efforts": [], "disabled": true}
            ]}"#,
        );
        assert!(load_all_from(BUNDLED_FILE, Some(&all_disabled)).is_err());
    }

    /// Regression test: disabling bundled `sakana` makes a third-party provider
    /// the first entry, which must NEVER inherit the legacy `system/api_key`.
    #[test]
    fn disabling_sakana_never_leaks_system_login_key_to_third_party_provider() {
        let dir = tempfile::tempdir().unwrap();
        let disable_sakana = write(
            &dir,
            r#"{"providers": [
                {"id": "sakana", "base_url": "https://api.sakana.ai/v1", "reasoning_efforts": [], "disabled": true},
                {"id": "minimax-cn", "base_url": "https://api.minimaxi.com/v1", "reasoning_efforts": []}
            ]}"#,
        );
        let providers = load_all_from(BUNDLED_FILE, Some(&disable_sakana)).unwrap();
        assert_eq!(providers[0].id, "minimax-cn");
        assert!(
            !providers[0].uses_system_login_key(),
            "third-party provider must not inherit system/api_key"
        );
        assert_eq!(
            providers[0].resolve_api_key_with_source_in(
                || None,
                || None,
                || Some("sk-SAKANA-LOGIN-SECRET".to_owned()),
            ),
            None
        );
        // Its own vault key or env key still resolves normally.
        assert_eq!(
            providers[0].resolve_api_key_with_source_in(
                || None,
                || Some("sk-minimax-vault".to_owned()),
                || Some("sk-SAKANA-LOGIN-SECRET".to_owned()),
            ),
            Some(("sk-minimax-vault".to_owned(), ApiKeySource::Vault))
        );

        // Bundled `sakana` itself still falls back to `system/api_key`.
        let sakana = parse_first_provider(BUNDLED_FILE).unwrap();
        assert_eq!(
            sakana.resolve_api_key_with_source_in(
                || None,
                || None,
                || Some("sk-SAKANA-LOGIN-SECRET".to_owned()),
            ),
            Some(("sk-SAKANA-LOGIN-SECRET".to_owned(), ApiKeySource::Login))
        );
    }

    #[test]
    fn model_spec_splitting_canonicalization_and_resolution() {
        let providers = parse_providers_file(
            r#"{"providers": [
                {"id": "sakana", "base_url": "https://api.sakana.ai/v1", "reasoning_efforts": ["high"]},
                {"id": "minimax-cn", "base_url": "https://api.minimaxi.com/v1", "reasoning_efforts": []},
                {"id": "vllm", "base_url": "http://localhost:8000/v1", "reasoning_efforts": []}
            ]}"#,
        )
        .unwrap();

        assert_eq!(split_model_spec("fugu-max"), (None, "fugu-max"));
        assert_eq!(
            split_model_spec("minimax-cn/MiniMax-M4"),
            (Some("minimax-cn"), "MiniMax-M4")
        );
        assert_eq!(
            split_model_spec("vllm/Qwen/Qwen3-Coder"),
            (Some("vllm"), "Qwen/Qwen3-Coder")
        );

        assert_eq!(
            canonicalize_with_default("fugu-max", "sakana"),
            "sakana/fugu-max"
        );
        assert_eq!(
            canonicalize_with_default("minimax-cn/MiniMax-M4", "sakana"),
            "minimax-cn/MiniMax-M4"
        );

        let (p, m) = resolve_provider_and_model(&providers, "fugu-max").unwrap();
        assert_eq!((p.id.as_str(), m), ("sakana", "fugu-max"));

        let (p, m) = resolve_provider_and_model(&providers, "sakana/fugu-max").unwrap();
        assert_eq!((p.id.as_str(), m), ("sakana", "fugu-max"));

        let (p, m) = resolve_provider_and_model(&providers, "minimax-cn/MiniMax-M4").unwrap();
        assert_eq!((p.id.as_str(), m), ("minimax-cn", "MiniMax-M4"));

        let (p, m) = resolve_provider_and_model(&providers, "vllm/Qwen/Qwen3-Coder").unwrap();
        assert_eq!((p.id.as_str(), m), ("vllm", "Qwen/Qwen3-Coder"));

        assert!(resolve_provider_and_model(&providers, "unknown/model").is_none());
        assert!(resolve_provider_and_model(&providers, "minimax-cn/").is_none());
        assert!(resolve_provider_and_model(&providers, "").is_none());
    }

    #[tokio::test]
    async fn static_model_list_applies_overrides_without_network() {
        let provider = parse_first_provider(
            r#"{"providers": [{
                "id": "custom",
                "base_url": "https://never-called.invalid/v1",
                "reasoning_efforts": [],
                "model_override": {
                    "m1": {"is_preferred": true},
                    "m2": {"disabled": true}
                },
                "model_list": {
                    "method": "static",
                    "models": [
                        {"id": "m1", "context_window": 200000},
                        {"id": "m2"},
                        {"id": "m3"}
                    ]
                }
            }]}"#,
        )
        .unwrap();

        let models = provider.list_models("").await.expect("static list");
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["m1", "m3"]);
        assert_eq!(models[0].is_preferred, Some(true));
        assert_eq!(models[0].context_window, Some(200_000));
    }

    #[test]
    fn check_allows_a_missing_file_and_names_a_bad_one() {
        let dir = tempfile::tempdir().unwrap();
        assert!(check_at(&dir.path().join("missing.json")).is_ok());

        let path = write(&dir, "{ not json");
        let message = format!("{:#}", check_at(&path).unwrap_err());
        assert!(message.contains(&path.display().to_string()), "{message}");
    }

    #[test]
    fn a_models_own_efforts_win_over_the_providers() {
        let provider = parse_first_provider(
            r#"{"providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "reasoning_efforts": ["low", "high"],
                "model_override": {"gpt-5": {"reasoning_efforts": ["minimal"]}}
            }]}"#,
        )
        .unwrap();
        assert_eq!(provider.efforts_for("gpt-5").into_owned(), vec!["minimal"]);
        assert_eq!(
            provider.efforts_for("gpt-4o").into_owned(),
            vec!["low", "high"]
        );
    }

    #[test]
    fn login_method_controls_sakana_console_url() {
        let without_login = parse_first_provider(
            r#"{"providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "reasoning_efforts": []
            }]}"#,
        )
        .unwrap();
        assert_eq!(without_login.sakana_console_url(), None);

        let with_sakana_login = parse_first_provider(
            r#"{"providers": [{
                "id": "sakana",
                "base_url": "https://api.sakana.ai/v1",
                "reasoning_efforts": ["high"],
                "login": {
                    "method": "sakana",
                    "console_url": "https://console.example.test"
                }
            }]}"#,
        )
        .unwrap();
        assert_eq!(
            with_sakana_login.sakana_console_url().as_deref(),
            Some("https://console.example.test")
        );
    }

    #[tokio::test]
    async fn lists_deduped_ids_in_order_with_bearer_auth() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("authorization", "Bearer key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": "testfugu"},
                    {"id": " testfugu-ultra "},
                    {"id": "testfugu"},
                    {"id": ""},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider_for(&server)
            .list_models("key")
            .await
            .expect("list");
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["testfugu", "testfugu-ultra"],
            "trimmed, deduped, ordered"
        );
    }

    #[tokio::test]
    async fn reads_metadata_and_drops_malformed_values() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("X-Sakana-Include-Model-Metadata", "true"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": "listed", "context_window": 400_000, "is_representative": true},
                    {"id": "missing"},
                    {"id": "zero", "context_window": 0},
                    {"id": "text", "context_window": "1000000", "is_representative": "yes"},
                    {"id": "float", "context_window": 1.5},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider_for(&server)
            .list_models("key")
            .await
            .expect("list");
        assert_eq!(models[0].context_window, Some(400_000));
        assert_eq!(models[0].is_representative, Some(true));
        assert_eq!(models.len(), 5, "every model stays listed");
        for model in &models[1..] {
            assert_eq!(model.context_window, None, "{}", model.id);
            assert_eq!(model.is_representative, None, "{}", model.id);
        }
    }

    #[tokio::test]
    async fn applies_provider_override_without_dropping_other_models() {
        let mut provider = parse_first_provider(
            r#"{"providers": [{
            "id": "sakana", "base_url": "https://example.invalid/v1", "reasoning_efforts": [],
            "model_override": {"preferred": {"is_preferred": true}}
        }]}"#,
        )
        .unwrap();
        let server = MockServer::start().await;
        provider.base_url = server.uri();
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": " preferred ", "is_representative": false},
                    {"id": "other-model", "is_preferred": false},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider.list_models("").await.expect("list");
        assert_eq!(models[0].id, "preferred");
        assert_eq!(models[0].is_representative, Some(false));
        assert_eq!(models[0].is_preferred, Some(true));
        assert_eq!(models[1].is_preferred, Some(false));
    }

    #[tokio::test]
    async fn error_status_surfaces_as_http_error_and_empty_data_is_ok() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let err = provider_for(&server).list_models("").await.unwrap_err();
        assert!(matches!(err, LlmError::Http { status: 500, .. }));

        // The caller, rather than the provider, decides what an empty offering means.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"data": []})))
            .mount(&server)
            .await;
        assert_eq!(
            provider_for(&server).list_models("").await.expect("ok"),
            Vec::<ModelMetadata>::new()
        );
    }

    #[tokio::test]
    async fn an_item_with_a_bad_id_fails_the_listing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"data": [{"id": 1}]})),
            )
            .mount(&server)
            .await;

        let err = provider_for(&server).list_models("").await.unwrap_err();
        assert!(matches!(&err, LlmError::Transport(m) if m.contains("bad response")));
    }

    #[test]
    fn a_usage_response_parses_with_the_ignored_fields_dropped() {
        let quota: Quota = serde_json::from_str(
            r#"{
                "billing_mode": "subscription",
                "plan": null,
                "window_seconds": 18000,
                "window_usage": {
                    "usage_percent": 10.164691041666666,
                    "reset_at": "2026-11-20T10:43:32Z"
                },
                "weekly_usage": {
                    "usage_percent": 13.250057826086955,
                    "reset_at": "2026-11-23T00:00:00Z"
                },
                "pay_as_you_go": {"available_amount_micro_usd": 0}
            }"#,
        )
        .unwrap();

        let window = quota.window_usage.expect("window usage");
        assert_eq!(window.usage_percent, 10.164691041666666);
        assert_eq!(window.reset_at, "2026-11-20T10:43:32Z".parse().ok());
        let weekly = quota.weekly_usage.expect("weekly usage");
        assert_eq!(weekly.reset_at, "2026-11-23T00:00:00Z".parse().ok());
        assert_eq!(
            quota
                .pay_as_you_go
                .map(|payg| payg.available_amount_micro_usd),
            Some(0)
        );
    }

    #[test]
    fn a_limit_without_a_reset_parses() {
        let quota: Quota = serde_json::from_str(
            r#"{
                "billing_mode": "subscription",
                "window_usage": {"usage_percent": 0.0, "reset_at": null},
                "weekly_usage": {"usage_percent": 100.0, "reset_at": "2026-11-30T00:00:00Z"}
            }"#,
        )
        .unwrap();

        let window = quota.window_usage.expect("window usage");
        assert_eq!((window.usage_percent, window.reset_at), (0.0, None));
        let weekly = quota.weekly_usage.expect("weekly usage");
        assert_eq!(weekly.reset_at, "2026-11-30T00:00:00Z".parse().ok());
    }

    #[test]
    fn absent_sections_read_as_unknown() {
        let quota: Quota =
            serde_json::from_str(r#"{"window_usage": null, "weekly_usage": null}"#).unwrap();
        assert_eq!(quota, Quota::default());
    }

    #[tokio::test]
    async fn quota_comes_from_the_usage_endpoint_of_the_bundled_provider() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/usage"))
            .and(header("authorization", "Bearer key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "billing_mode": "subscription",
                "window_usage": {
                    "usage_percent": 10.5,
                    "reset_at": "2026-11-20T10:43:32Z"
                }
            })))
            .mount(&server)
            .await;

        let quota = provider_for(&server).quota("key").await;
        assert_eq!(
            quota.window_usage.expect("window usage").usage_percent,
            10.5
        );
        assert_eq!(quota.weekly_usage, None);
    }

    #[tokio::test]
    async fn a_provider_without_a_quota_api_answers_without_a_request() {
        let provider = parse_first_provider(
            r#"{"providers": [{
                "id": "openai", "base_url": "https://example.invalid/v1", "reasoning_efforts": []
            }]}"#,
        )
        .unwrap();
        assert_eq!(provider.quota("key").await, Quota::default());

        // A failed query is likewise reported as unknown, not as an error.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/usage"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        assert_eq!(provider_for(&server).quota("key").await, Quota::default());
    }
}
