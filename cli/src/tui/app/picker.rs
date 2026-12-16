//! The `/model` picker: a two-step selector (model, then reasoning effort)
//! shown in the bottom modal. The modal owns the frame and the keys; this
//! type owns the steps, the selections, and the list rows.

use ratatui::text::{Line, Span};
use sakanacode_core::{model_catalog, providers};

use super::super::ui;

/// Fallback models when discovery hasn't answered. Mirrors the GUI's fallback
/// list (`src/lib/state.ts`).
const FALLBACK_MODELS: &[&str] = &["fugu", "fugu-ultra"];

/// Which list the arrows currently drive.
enum Step {
    Model,
    Effort,
}

/// One-line explanation shown beside each effort row.
fn effort_desc(effort: Option<&str>) -> &'static str {
    match effort {
        None => "",
        Some("high") => "thorough reasoning",
        Some("xhigh") => "deeper reasoning",
        Some(_) => "",
    }
}

/// The label an effort renders as (`None` is a model that offers no efforts).
pub(super) fn effort_label(effort: Option<&str>) -> &str {
    effort.unwrap_or("none")
}

/// The effort rows for `model`: its own efforts, or one `None` row when it
/// offers none.
fn effort_rows(model: &str) -> Vec<Option<String>> {
    let efforts = model_catalog::reasoning_efforts(model);
    if efforts.is_empty() {
        return vec![None];
    }
    efforts.into_iter().map(Some).collect()
}

/// The models `/model` lists: preferred ones first, then representative ones
/// and the session's own, each in endpoint order.
fn listed_models(
    known: &[String],
    current: &str,
    preferred: impl Fn(&str) -> bool,
    representative: impl Fn(&str) -> bool,
) -> Vec<String> {
    let (mut models, rest): (Vec<String>, Vec<String>) = known
        .iter()
        .filter(|m| preferred(m) || representative(m) || providers::same_model_spec(m, current))
        .cloned()
        .partition(|m| preferred(m));
    models.extend(rest);
    models
}

/// The `/model` picker state: both lists with their selections.
pub(super) struct ModelPicker {
    step: Step,
    models: Vec<String>,
    model_idx: usize,
    /// `None` only when the model offers no efforts (no `reasoning` field sent).
    efforts: Vec<Option<String>>,
    effort_idx: usize,
}

impl ModelPicker {
    /// A picker preselecting the live model and effort. An empty or absent
    /// `known_models` falls back to the static pair plus the live model; a
    /// discovered list that lacks the live model leaves it out.
    pub(super) fn new(
        current_model: &str,
        current_effort: Option<&str>,
        known_models: Option<&[String]>,
    ) -> Self {
        let models = match known_models {
            Some(known) if !known.is_empty() => {
                let listed = listed_models(
                    known,
                    current_model,
                    model_catalog::is_preferred,
                    model_catalog::is_representative,
                );
                // Never an empty list: the selection indexes into it.
                if listed.is_empty() {
                    known.to_vec()
                } else {
                    listed
                }
            }
            _ => {
                let mut models: Vec<String> = FALLBACK_MODELS
                    .iter()
                    .map(|m| providers::canonicalize_model_id(m))
                    .collect();
                if !models
                    .iter()
                    .any(|m| providers::same_model_spec(m, current_model))
                {
                    models.insert(0, providers::canonicalize_model_id(current_model));
                }
                models
            }
        };
        let model_idx = models
            .iter()
            .position(|m| providers::same_model_spec(m, current_model))
            .unwrap_or(0);

        let efforts = effort_rows(&models[model_idx]);
        let effort_idx = efforts
            .iter()
            .position(|e| e.as_deref() == current_effort)
            .unwrap_or(0);

        Self {
            step: Step::Model,
            models,
            model_idx,
            efforts,
            effort_idx,
        }
    }

    /// A picker opened on the effort step for the live model, for `/effort`.
    pub(super) fn for_effort(current_model: &str, current_effort: Option<&str>) -> Self {
        Self {
            step: Step::Effort,
            ..Self::new(current_model, current_effort, None)
        }
    }

    /// Move the current list's selection by `delta`, wrapping.
    pub(super) fn move_sel(&mut self, delta: isize) {
        let (idx, len) = match self.step {
            Step::Model => (&mut self.model_idx, self.models.len()),
            Step::Effort => (&mut self.effort_idx, self.efforts.len()),
        };
        *idx = (*idx as isize + delta).rem_euclid(len as isize) as usize;
    }

    /// Enter: step from the model list to the effort list, then finish.
    /// Returns the pick `(model, effort)` when the second step confirms.
    pub(super) fn advance(&mut self) -> Option<(String, Option<String>)> {
        match self.step {
            Step::Model => {
                // The picked model's efforts, keeping the selection if offered.
                let selected = self.efforts[self.effort_idx].take();
                self.efforts = effort_rows(&self.models[self.model_idx]);
                self.effort_idx = self
                    .efforts
                    .iter()
                    .position(|e| *e == selected)
                    .unwrap_or(0);
                self.step = Step::Effort;
                None
            }
            Step::Effort => Some((
                self.models[self.model_idx].clone(),
                self.efforts[self.effort_idx].clone(),
            )),
        }
    }

    /// The step's name, which titles the modal.
    pub(super) fn title(&self) -> String {
        match self.step {
            Step::Model => "Model".to_string(),
            Step::Effort => format!("Reasoning effort for {}", self.models[self.model_idx]),
        }
    }

    /// What Enter does on this step, for the key hints.
    pub(super) fn enter_verb(&self) -> &'static str {
        match self.step {
            Step::Model => "next",
            Step::Effort => "apply",
        }
    }

    /// The selected row's index in [`ModelPicker::rows`].
    pub(super) fn selected(&self) -> usize {
        match self.step {
            Step::Model => self.model_idx,
            Step::Effort => self.effort_idx,
        }
    }

    /// The current step's list, one marked row per choice.
    pub(super) fn rows(&self) -> Vec<Line<'static>> {
        let rows: Vec<(String, String)> = match self.step {
            Step::Model => self
                .models
                .iter()
                .map(|m| (m.clone(), String::new()))
                .collect(),
            Step::Effort => self
                .efforts
                .iter()
                .map(|e| {
                    (
                        effort_label(e.as_deref()).to_string(),
                        effort_desc(e.as_deref()).to_string(),
                    )
                })
                .collect(),
        };
        let selected = self.selected();
        let name_w = rows.iter().map(|(name, _)| name.len()).max().unwrap_or(6);

        rows.into_iter()
            .enumerate()
            .map(|(i, (name, desc))| {
                // The marked, bold, bright row is the selection even without
                // color; the rest sink a step.
                let on = i == selected;
                Line::from(vec![
                    ui::marker(on),
                    Span::styled(
                        format!("{name:<width$}", width = name_w + 1),
                        ui::name_style(on),
                    ),
                    Span::styled(format!("  {desc}"), ui::desc_style(on)),
                ])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(lines: &[Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn preselects_the_live_model_and_effort() {
        let canon = providers::canonicalize_model_id;
        let offered = model_catalog::reasoning_efforts("fugu-ultra");
        let last = offered.last().unwrap();
        let mut picker = ModelPicker::new("fugu-ultra", Some(last), None);
        assert!(picker.advance().is_none(), "first Enter steps to effort");
        let (model, effort) = picker.advance().expect("second Enter finishes");
        assert_eq!(model, canon("fugu-ultra"));
        assert_eq!(effort.as_ref(), Some(last));
    }

    #[test]
    fn unknown_live_model_is_added_and_selected() {
        let canon = providers::canonicalize_model_id;
        let mut picker = ModelPicker::new("fugu-pro", None, None);
        picker.advance();
        let (model, effort) = picker.advance().unwrap();
        assert_eq!(model, canon("fugu-pro"), "the live model leads the list");
        let offered = model_catalog::reasoning_efforts("fugu-pro");
        assert_eq!(effort.as_ref(), offered.first(), "first effort preselected");
    }

    /// A discovered list replaces the fallback pair; an empty one does not.
    #[test]
    fn discovered_models_replace_the_fallback() {
        // Ids no model list has, so the machine's cached metadata can't hide them.
        let discovered = vec![
            "sakana/test-model-a".to_string(),
            "minimax-cn/MiniMax-M4".to_string(),
        ];
        let picker = ModelPicker::new("minimax-cn/MiniMax-M4", None, Some(&discovered));
        let rows = flat(&picker.rows());
        assert!(rows.iter().any(|r| r.contains("sakana/test-model-a")));
        assert!(rows
            .iter()
            .any(|r| r.contains(ui::MARKER) && r.contains("minimax-cn/MiniMax-M4")));
        assert!(!rows.iter().any(|r| r.contains("fugu-ultra")));

        let picker = ModelPicker::new("fugu", None, Some(&[]));
        let rows = flat(&picker.rows());
        assert!(rows.iter().any(|r| r.contains("fugu-ultra")), "fallback");
    }

    /// A discovered list without the live model drops it and selects the first
    /// listed one.
    #[test]
    fn a_model_the_discovered_list_lacks_is_not_offered() {
        let discovered = vec![
            "sakana/test-model-a".to_string(),
            "sakana/test-model-b".to_string(),
        ];
        let mut picker = ModelPicker::new("retired", None, Some(&discovered));
        assert!(!flat(&picker.rows()).iter().any(|r| r.contains("retired")));
        picker.advance();
        assert!(discovered.contains(&picker.advance().unwrap().0));
    }

    #[test]
    fn lists_preferred_models_first_and_hides_the_other_pinned_versions() {
        let known = ["fugu", "fugu-v1", "fugu-v2", "fugu-ultra", "fugu-ultra-v1"].map(String::from);
        let listed =
            |current| listed_models(&known, current, |m| m == "fugu-v2", |m| !m.contains("-v"));
        assert_eq!(listed("fugu"), ["fugu-v2", "fugu", "fugu-ultra"]);
        // The session's own pinned version stays listed, in endpoint order.
        assert_eq!(
            listed("fugu-ultra-v1"),
            ["fugu-v2", "fugu", "fugu-ultra", "fugu-ultra-v1"]
        );
    }

    /// `/effort` skips the model list: the first Enter already finishes.
    #[test]
    fn for_effort_opens_on_the_live_models_efforts() {
        let canon = providers::canonicalize_model_id;
        let offered = model_catalog::reasoning_efforts("fugu");
        let mut picker = ModelPicker::for_effort("fugu", offered.last().map(String::as_str));
        assert_eq!(
            picker.title(),
            format!("Reasoning effort for {}", canon("fugu"))
        );
        assert_eq!(
            picker.selected(),
            offered.len() - 1,
            "live effort preselected"
        );
        // Down from the last row wraps to the first effort.
        picker.move_sel(1);
        assert_eq!(
            picker.advance(),
            Some((canon("fugu"), offered.first().cloned()))
        );
    }

    #[test]
    fn selection_moves_and_wraps_per_step() {
        let canon = providers::canonicalize_model_id;
        let mut picker = ModelPicker::new("fugu", None, None);
        // Model list: sakana/fugu, sakana/fugu-ultra. Up from the top wraps to the bottom.
        picker.move_sel(-1);
        picker.advance();
        // Effort list: only the model's efforts; Down selects the second.
        picker.move_sel(1);
        let (model, effort) = picker.advance().unwrap();
        assert_eq!(model, canon("fugu-ultra"));
        let offered = model_catalog::reasoning_efforts("fugu-ultra");
        assert_eq!(effort.as_ref(), offered.get(1));
    }

    #[test]
    fn render_shows_the_step_and_marks_the_selection() {
        let canon = providers::canonicalize_model_id;
        let mut picker = ModelPicker::new("fugu", None, None);
        let rows = flat(&picker.rows());
        assert_eq!(picker.title(), "Model");
        assert!(rows
            .iter()
            .any(|r| r.contains(ui::MARKER) && r.contains(&canon("fugu"))));

        picker.advance();
        let rows = flat(&picker.rows());
        assert_eq!(
            picker.title(),
            format!("Reasoning effort for {}", canon("fugu"))
        );
        assert_eq!(picker.enter_verb(), "apply");
        let offered = model_catalog::reasoning_efforts("fugu");
        assert!(rows
            .iter()
            .any(|r| r.contains(ui::MARKER) && r.contains(&offered[0])));
        // Only the efforts the model accepts are offered, with no "default".
        assert_eq!(rows.len(), offered.len());
        assert!(!rows.iter().any(|r| r.contains("default")));
        for effort in offered {
            assert!(rows.iter().any(|r| r.contains(&effort)), "missing {effort}");
        }
    }
}
