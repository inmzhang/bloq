//! The viewport half of action authoring: the pulse on the elements a pick would
//! accept, and cancelling the active tab’s pick with `Esc`.
//! Picks are armed from the Actions window, so no key chord lives here.
use super::*;

/// Seconds per full pulse of the candidate overlay.
const CANDIDATE_PULSE_PERIOD_SECS: f32 = 1.1;
const CANDIDATE_PULSE_MIN_ALPHA: f32 = 0.35;
const CANDIDATE_PULSE_MAX_ALPHA: f32 = 1.0;

/// Cancels a pick that can no longer be answered, and republishes the candidate
/// set the highlight sync pulses.
pub(crate) fn action_pick_system(
    mut tabs: ResMut<EditorTabs>,
    ui_input: Res<UiInputState>,
    keys: Res<ButtonInput<KeyCode>>,
) {
    let tab = tabs.active_mut();
    if !ui_input.blocks_viewport_keyboard_input() && keys.just_pressed(KeyCode::Escape) {
        tab.action_edit.cancel();
    }

    let candidates = tab.action_edit.pick_candidates(&tab.graph_state.graph);
    if tab.editor_state.action_candidate_elements != candidates {
        tab.editor_state.action_candidate_elements = candidates;
    }
}

/// Breathes the candidate overlay's alpha while a pick is armed, so the elements
/// waiting to be clicked read as a prompt rather than a static selection.
pub(crate) fn pulse_action_candidate_material_system(
    overlays: Res<crate::resources::OverlayMaterials>,
    time: Res<Time>,
    tabs: Res<EditorTabs>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let tab = tabs.active();
    if tab.editor_state.action_candidate_elements.is_empty() {
        return;
    }
    let Some(mut material) = materials.get_mut(&overlays.action_candidate) else {
        return;
    };
    material
        .base_color
        .set_alpha(candidate_pulse_alpha(time.elapsed_secs()));
}

fn candidate_pulse_alpha(elapsed_secs: f32) -> f32 {
    let phase = (elapsed_secs / CANDIDATE_PULSE_PERIOD_SECS) * std::f32::consts::TAU;
    let unit = 0.5 * (1.0 - phase.cos());
    CANDIDATE_PULSE_MIN_ALPHA + unit * (CANDIDATE_PULSE_MAX_ALPHA - CANDIDATE_PULSE_MIN_ALPHA)
}

#[cfg(test)]
mod tests {
    use super::{CANDIDATE_PULSE_MAX_ALPHA, CANDIDATE_PULSE_MIN_ALPHA, candidate_pulse_alpha};

    /// The pulse has to stay inside its band and actually move; a constant alpha
    /// would read as a selection rather than a prompt.
    #[test]
    fn candidate_pulse_stays_in_band_and_moves() {
        let band = CANDIDATE_PULSE_MIN_ALPHA..=CANDIDATE_PULSE_MAX_ALPHA;
        let samples: Vec<f32> = (0..64)
            .map(|step| candidate_pulse_alpha(step as f32 * 0.05))
            .collect();

        assert!(samples.iter().all(|alpha| band.contains(alpha)));
        let min = samples.iter().copied().fold(f32::INFINITY, f32::min);
        let max = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max - min > 0.5,
            "the pulse must be visible, got {min}..{max}"
        );
    }
}
