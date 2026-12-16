//! `sakana doctor` — the effective configuration and auth state, as a
//! preflight check.

use std::path::Path;

use anyhow::Result;
use sakanacode_core::providers::{self, ApiKeySource};

use crate::cli::PermissionMode;
use crate::spawn::{self, ClientSettings};

fn key_source_label(source: ApiKeySource) -> &'static str {
    match source {
        ApiKeySource::Env => "found (env)",
        ApiKeySource::Vault => "found (vault)",
        ApiKeySource::Login => "found (login)",
    }
}

/// Report the EFFECTIVE configuration (after env resolution and the
/// permission flags) and whether a usable API key exists. Prints to stdout and
/// exits non-zero when no key is found — or when a selected `--engine` fails
/// its load probe — so scripts can use it as a preflight check.
pub async fn run(
    cwd: &Path,
    mode: PermissionMode,
    allow_network: bool,
    client: &ClientSettings,
    engine: Option<&str>,
) -> Result<()> {
    let ClientSettings {
        model,
        effort,
        web_search,
        ..
    } = client;
    let resolved = providers::resolve_model(model);
    let provider = resolved.map(|(p, _)| p);
    let base = provider
        .map(providers::Provider::resolved_base_url)
        .unwrap_or_else(|| "<unknown provider>".to_owned());
    let key_source = provider.and_then(|p| p.resolve_api_key_with_source().map(|(_, s)| s));
    let effective_web_search = *web_search && provider.and_then(|p| p.web_search).unwrap_or(true);
    let in_git = cwd.ancestors().any(|p| p.join(".git").exists());

    println!("sakana doctor");
    println!("  version    {}", crate::update::VERSION);
    println!("  install    {}", crate::update::describe());
    println!("  cwd        {}", cwd.display());
    println!(
        "  provider   {}",
        provider.map_or("UNKNOWN", |p| p.id.as_str())
    );
    println!("  base url   {base}");
    println!("  model      {model}");
    println!("  effort     {}", effort.as_deref().unwrap_or("none"));
    println!(
        "  web search {}",
        if effective_web_search { "on" } else { "off" }
    );
    let key_status = match (provider, key_source) {
        (Some(_), Some(source)) => key_source_label(source).to_owned(),
        (Some(p), None) => match (p.sakana_console_url(), p.api_key_env_name()) {
            (Some(_), _) => "MISSING — run `sakana login`".to_owned(),
            (None, Some(env)) => format!(
                "MISSING — set {env} or store `provider/{}` in credentials.json",
                p.id
            ),
            (None, None) => format!("MISSING — store `provider/{}` in credentials.json", p.id),
        },
        (None, _) => {
            let configured: Vec<&str> = providers::all().iter().map(|p| p.id.as_str()).collect();
            format!("UNKNOWN PROVIDER (configured: {})", configured.join(", "))
        }
    };
    println!("  api key    {key_status}");
    if providers::all().len() > 1 {
        let summary: Vec<String> = providers::all()
            .iter()
            .map(|p| match p.resolve_api_key_with_source() {
                Some((_, ApiKeySource::Env)) => format!("{} (env)", p.id),
                Some((_, ApiKeySource::Vault)) => format!("{} (vault)", p.id),
                Some((_, ApiKeySource::Login)) => format!("{} (login)", p.id),
                None => format!("{} (no key)", p.id),
            })
            .collect();
        println!("  providers  {}", summary.join(", "));
    }
    // The same resolution a run performs, so doctor gates on it too.
    let engine_check = spawn::resolve_engine(engine, cwd);
    match &engine_check {
        Ok(choice) => println!("  engine     {}", choice.label),
        Err(e) => println!("  engine     BROKEN — {e:#}"),
    }
    println!("  git repo   {}", if in_git { "yes" } else { "no" });

    // What the sandbox will and won't allow, in plain words — the same
    // policy `policy_for` builds for a session with these flags.
    match mode {
        PermissionMode::ReadOnly => {
            println!("  sandbox    read-only — no writes at all;");
            println!("             reads cover the project and home, minus keys and credentials");
        }
        PermissionMode::WorkspaceWrite => {
            println!("  sandbox    workspace-write — writes stay inside the project;");
            println!("             reads cover the project and home, minus keys and credentials");
        }
        PermissionMode::FullAccess => {
            println!("  sandbox    full-access — NO confinement; everything is readable");
            println!("             and writable, including keys and credentials");
        }
    }
    // Confined modes refuse every `bash` call on a host that cannot confine it.
    if mode != PermissionMode::FullAccess {
        let policy = spawn::policy_for(mode, cwd, allow_network);
        match sakanacode_core::sandbox::backend(&policy, cwd).await {
            Ok(backend) => println!("             enforced by {backend}"),
            Err(e) => println!(
                "             UNAVAILABLE — {e:#}; `bash` is refused (--yolo runs it unconfined)"
            ),
        }
    }
    let network = match (mode, allow_network) {
        (PermissionMode::FullAccess, _) => "allowed (full-access is unconfined)",
        (_, true) => "allowed for commands",
        (_, false) => "denied for commands (--deny-network)",
    };
    println!("  network    {network}");
    match crate::logger::path() {
        Some(path) => println!("  log        {}", path.display()),
        None => println!("  log        none — no home folder"),
    }

    let Some(provider) = provider else {
        anyhow::bail!("unknown provider in model `{model}`");
    };
    anyhow::ensure!(
        key_source.is_some(),
        "no API key configured for provider `{}`",
        provider.id
    );
    engine_check.map(drop)
}
