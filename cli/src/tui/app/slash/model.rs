//! `/model` and `/effort` — pick the session's model and reasoning effort.

use sakanacode_core::{model_catalog, providers};

use super::super::modal::{Modal, Panel};
use super::super::picker::{self, ModelPicker};
use super::super::Request;
use super::{App, Block};

/// Bare `/model` opens the two-step picker (model, then effort).
/// `/model <spec>` switches directly (accepting `<provider>/<model>` or bare `<model>`).
///
/// Needs an idle session: applying a pick respawns it (the client binds at
/// spawn, like the policy), which would kill the running turn.
pub(super) fn run(app: &mut App, args: &str) {
    let spec = args.trim();
    if spec.is_empty() {
        app.modal = Some(Modal::new(Panel::Model(ModelPicker::new(
            &app.model,
            app.effort.as_deref(),
            app.known_models.as_deref(),
        ))));
        return;
    }

    let canonical = providers::canonicalize_model_id(spec);
    let Some((provider, _)) = providers::resolve_model(&canonical) else {
        let configured: Vec<&str> = providers::all().iter().map(|p| p.id.as_str()).collect();
        app.note(format!(
            "· Invalid model `{spec}` — configured providers: {}",
            configured.join(", ")
        ));
        return;
    };
    if provider.resolve_api_key().is_none() {
        app.note(format!(
            "· No API key configured for provider `{}`",
            provider.id
        ));
        return;
    }

    if let Some(known) = &app.known_models {
        if !known
            .iter()
            .any(|m| providers::same_model_spec(m, &canonical))
        {
            app.note(format!(
                "· `{canonical}` is not in the discovered model list — switching anyway"
            ));
        }
    }

    let offered = model_catalog::reasoning_efforts(&canonical);
    let effort = app
        .effort
        .clone()
        .filter(|e| offered.contains(e))
        .or_else(|| offered.first().cloned());
    if canonical == app.model && effort == app.effort {
        app.note(format!(
            "· Already using {} · effort {}",
            app.model,
            picker::effort_label(app.effort.as_deref()),
        ));
        return;
    }
    app.apply_model_pick(canonical, effort);
}

/// `/effort`: bare opens the picker on the effort step for the live model;
/// `/effort <level>` applies the level without a picker.
pub(super) fn effort(app: &mut App, args: &str) {
    if args.is_empty() {
        app.modal = Some(Modal::new(Panel::Model(ModelPicker::for_effort(
            &app.model,
            app.effort.as_deref(),
        ))));
        return;
    }
    let level = args.to_ascii_lowercase();
    let offered = model_catalog::reasoning_efforts(&app.model);
    if offered.is_empty() {
        app.note(format!("· {} doesn't take a reasoning effort", app.model));
        return;
    }
    if !offered.contains(&level) {
        app.note(format!(
            "· {} doesn't take reasoning effort {level} — try {}",
            app.model,
            offered.join(", "),
        ));
        return;
    }
    let effort = Some(level);
    // An unchanged pick applies silently, which would read as a dropped command.
    if effort == app.effort {
        app.note(format!(
            "· Reasoning effort is already {}",
            picker::effort_label(effort.as_deref()),
        ));
        return;
    }
    app.apply_model_pick(app.model.clone(), effort);
}

impl App {
    /// Run the session on `model` and `effort`. The client binds at session
    /// spawn, so this asks for a respawn — the same dance as a mode change.
    pub(in crate::tui::app) fn switch_model(&mut self, model: String, effort: Option<String>) {
        self.model = model;
        self.effort = effort;
        self.model_due = None;
        self.request = Some(Request::Restart);
        self.commit(Block::Raw(format!(
            "· Model → {} · effort {}",
            self.model,
            picker::effort_label(self.effort.as_deref()),
        )));
    }

    /// Apply a `/model` or `/effort` pick and save it.
    pub(in crate::tui::app) fn apply_model_pick(&mut self, model: String, effort: Option<String>) {
        if model == self.model && effort == self.effort {
            return;
        }
        self.switch_model(model, effort);
        // Also the default for future runs; a save failure degrades to
        // this-run-only.
        if let Err(e) = crate::prefs::save(&self.model, self.effort.as_deref()) {
            self.commit(Block::Raw(format!(
                "· The pick applies to this run only — saving the default failed: {e:#}"
            )));
        }
    }
}
