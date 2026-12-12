//! Live MIDI telemetry readout, breath/velocity meters, lock-free GUI -> DSP audition queue,
//! computer QWERTY two-octave piano keyboard mapping, and interactive 29-key audition mini-keyboard.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Key, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Ui, Vec2,
};

use super::theme::{
    lerp_color, paint_neon_circle_glow, paint_neon_frame_9slice, studio_card, with_alpha,
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE, BG_CARD_INNER, BG_ELEVATED,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

const QUEUE_CAP: usize = 64;
const QWERTY_SLOT_LATCH_SENTINEL: u8 = u8::MAX;

/// Two-octave computer QWERTY piano mapping:
/// - Lower octave (`+0..=+12`, C..C): `Z S X D C V G B H N J M ,`
/// - Upper octave (`+12..=+24`, C..C): `Q 2 W 3 E R 5 T 6 Y 7 U I`
pub const QWERTY_PIANO_BINDINGS: [(Key, u8, &str); 26] = [
    // Lower octave: C .. C
    (Key::Z, 0, "Z"),
    (Key::S, 1, "S"),
    (Key::X, 2, "X"),
    (Key::D, 3, "D"),
    (Key::C, 4, "C"),
    (Key::V, 5, "V"),
    (Key::G, 6, "G"),
    (Key::B, 7, "B"),
    (Key::H, 8, "H"),
    (Key::N, 9, "N"),
    (Key::J, 10, "J"),
    (Key::M, 11, "M"),
    (Key::Comma, 12, ","),
    // Upper octave: C .. C
    (Key::Q, 12, "Q"),
    (Key::Num2, 13, "2"),
    (Key::W, 14, "W"),
    (Key::Num3, 15, "3"),
    (Key::E, 16, "E"),
    (Key::R, 17, "R"),
    (Key::Num5, 18, "5"),
    (Key::T, 19, "T"),
    (Key::Num6, 20, "6"),
    (Key::Y, 21, "Y"),
    (Key::Num7, 22, "7"),
    (Key::U, 23, "U"),
    (Key::I, 24, "I"),
];

/// Maps a computer QWERTY `egui::Key` to its semitone offset `[0..=24]` above `base_c_note`.
pub fn qwerty_key_semitone_offset(key: Key) -> Option<u8> {
    QWERTY_PIANO_BINDINGS
        .iter()
        .find_map(|&(k, offset, _)| (k == key).then_some(offset))
}

/// Maps a computer QWERTY `egui::Key` to a clamped MIDI note `[0..=127]` given `base_c_note`.
pub fn qwerty_key_to_midi_note(key: Key, base_c_note: u8) -> Option<u8> {
    qwerty_key_semitone_offset(key).map(|off| base_c_note.saturating_add(off).min(127))
}

/// Returns the short keycap legend for a key at `semitone_offset` from `base_c_note`.
pub fn qwerty_key_legend_for_offset(semitone_offset: u8) -> Option<&'static str> {
    if semitone_offset == 12 {
        return Some("Q");
    }
    QWERTY_PIANO_BINDINGS
        .iter()
        .find_map(|&(_, off, lbl)| (off == semitone_offset).then_some(lbl))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionEvent {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    AllNotesOff,
}

/// Lock-free single-producer / single-consumer atomic ring buffer for sending on-screen
/// keyboard audition MIDI events from the GUI thread to the real-time audio `process()` thread
/// with ZERO heap allocations and ZERO mutexes.
pub struct AuditionQueue {
    slots: [AtomicU32; QUEUE_CAP],
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
}

impl Default for AuditionQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditionQueue {
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicU32::new(0) }; QUEUE_CAP],
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
        }
    }

    pub fn push(&self, event: AuditionEvent) -> bool {
        let packed = match event {
            AuditionEvent::NoteOn { note, velocity } => {
                let vel_u7 = (velocity.clamp(0.01, 1.0) * 127.0).round() as u32;
                (1u32 << 16) | (((note & 0x7F) as u32) << 8) | (vel_u7 & 0x7F)
            }
            AuditionEvent::NoteOff { note } => (2u32 << 16) | (((note & 0x7F) as u32) << 8),
            AuditionEvent::AllNotesOff => 3u32 << 16,
        };

        let w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        let next_w = (w + 1) % QUEUE_CAP;
        if next_w == r {
            return false; // Queue full
        }
        self.slots[w].store(packed, Ordering::Relaxed);
        self.write_idx.store(next_w, Ordering::Release);
        true
    }

    pub fn pop(&self) -> Option<AuditionEvent> {
        let r = self.read_idx.load(Ordering::Relaxed);
        let w = self.write_idx.load(Ordering::Acquire);
        if r == w {
            return None;
        }
        let packed = self.slots[r].load(Ordering::Relaxed);
        self.read_idx.store((r + 1) % QUEUE_CAP, Ordering::Release);

        let kind = (packed >> 16) & 0xFF;
        let note = ((packed >> 8) & 0x7F) as u8;
        let vel_u7 = (packed & 0x7F) as u8;
        match kind {
            1 => Some(AuditionEvent::NoteOn {
                note,
                velocity: (vel_u7.max(1) as f32) / 127.0,
            }),
            2 => Some(AuditionEvent::NoteOff { note }),
            3 => Some(AuditionEvent::AllNotesOff),
            _ => None,
        }
    }
}

/// Snapshot of real-time MIDI & audio telemetry read atomically from the plugin.
#[derive(Debug, Clone, Copy, Default)]
pub struct MidiTelemetrySnapshot {
    pub active_notes_lo: u64,
    pub active_notes_hi: u64,
    pub active_voices: u32,
    pub max_voices: u32,
    pub last_velocity: f32,
    pub breath_kpa: f32,
    pub peak_l: f32,
    pub peak_r: f32,
}

impl MidiTelemetrySnapshot {
    pub fn is_note_active(&self, note: u8) -> bool {
        if note < 64 {
            (self.active_notes_lo & (1u64 << note)) != 0
        } else if note < 128 {
            (self.active_notes_hi & (1u64 << (note - 64))) != 0
        } else {
            false
        }
    }
}

/// Persistent UI state for the on-screen and computer-QWERTY audition keyboard.
#[derive(Debug)]
pub struct MiniKeyboardState {
    /// Base C note for the leftmost key (`60` = C4, `48` = C3).
    pub base_c_note: u8,
    /// Note currently held down by mouse pointer drag.
    pub mouse_held_note: Option<u8>,
    /// Enables two-octave computer QWERTY piano input (`Z..M ,` and `Q..I`).
    pub qwerty_enabled: bool,
    /// Bitmask of currently held `QWERTY_PIANO_BINDINGS` indices (`0..26`).
    qwerty_held_slots: u32,
    /// Exact MIDI note triggered when each QWERTY slot was pressed (prevents stuck notes across `Oct +/-`).
    qwerty_slot_notes: [u8; 26],
    /// Latched notes when Latch/Drone mode is active (`128`-bit mask).
    pub latch_mode: bool,
    pub latched_mask_lo: u64,
    pub latched_mask_hi: u64,
}

impl Default for MiniKeyboardState {
    fn default() -> Self {
        Self {
            base_c_note: 48, // C3 .. E5 (29 keys, ~2.5 octaves centered on C4/A4)
            mouse_held_note: None,
            qwerty_enabled: true,
            qwerty_held_slots: 0,
            qwerty_slot_notes: [QWERTY_SLOT_LATCH_SENTINEL; 26],
            latch_mode: false,
            latched_mask_lo: 0,
            latched_mask_hi: 0,
        }
    }
}

impl MiniKeyboardState {
    fn is_latched(&self, note: u8) -> bool {
        if note < 64 {
            (self.latched_mask_lo & (1u64 << note)) != 0
        } else if note < 128 {
            (self.latched_mask_hi & (1u64 << (note - 64))) != 0
        } else {
            false
        }
    }

    fn set_latched(&mut self, note: u8, on: bool) {
        if note < 64 {
            if on {
                self.latched_mask_lo |= 1u64 << note;
            } else {
                self.latched_mask_lo &= !(1u64 << note);
            }
        } else if note < 128 {
            let bit = 1u64 << (note - 64);
            if on {
                self.latched_mask_hi |= bit;
            } else {
                self.latched_mask_hi &= !bit;
            }
        }
    }

    pub fn clear_latched(&mut self) {
        self.latched_mask_lo = 0;
        self.latched_mask_hi = 0;
    }

    /// Returns `true` if any active computer QWERTY key slot is currently holding `note`.
    pub fn is_qwerty_holding_note(&self, note: u8) -> bool {
        if self.qwerty_held_slots == 0 || note >= 128 {
            return false;
        }
        self.qwerty_slot_notes
            .iter()
            .enumerate()
            .any(|(slot, &slot_note)| {
                (self.qwerty_held_slots & (1u32 << slot)) != 0 && slot_note == note
            })
    }

    /// Returns `(lo, hi)` 128-bit MIDI note mask for all currently held QWERTY notes.
    pub fn qwerty_active_masks(&self) -> (u64, u64) {
        let mut lo = 0u64;
        let mut hi = 0u64;
        if self.qwerty_held_slots == 0 {
            return (0, 0);
        }
        for (slot, &note) in self.qwerty_slot_notes.iter().enumerate() {
            if (self.qwerty_held_slots & (1u32 << slot)) != 0 {
                if note < 64 {
                    lo |= 1u64 << note;
                } else if note < 128 {
                    hi |= 1u64 << (note - 64);
                }
            }
        }
        (lo, hi)
    }

    /// Releases all currently held QWERTY piano keys cleanly (zero heap allocations).
    pub fn release_all_qwerty(&mut self, mut emit: impl FnMut(AuditionEvent)) {
        if self.qwerty_held_slots == 0 {
            return;
        }
        let (lo, hi) = self.qwerty_active_masks();
        self.qwerty_held_slots = 0;
        self.qwerty_slot_notes = [QWERTY_SLOT_LATCH_SENTINEL; 26];

        for note in 0u8..128u8 {
            let was_held = if note < 64 {
                (lo & (1u64 << note)) != 0
            } else {
                (hi & (1u64 << (note - 64))) != 0
            };
            if was_held
                && self.mouse_held_note != Some(note)
                && !(self.latch_mode && self.is_latched(note))
            {
                emit(AuditionEvent::NoteOff { note });
            }
        }
    }

    /// Updates polyphonic QWERTY key state from a 26-bit slot bitmask, emitting `NoteOn`/`NoteOff`
    /// events without OS key-repeat re-triggers and automatically releasing if `capture_blocked` is true
    /// (e.g., when typing in the file browser's text filter box).
    pub fn sync_qwerty_slots(
        &mut self,
        down_slots_mask: u32,
        capture_blocked: bool,
        velocity: f32,
        mut emit: impl FnMut(AuditionEvent),
    ) {
        if !self.qwerty_enabled || capture_blocked {
            self.release_all_qwerty(emit);
            return;
        }

        let prev_held = self.qwerty_held_slots;
        let released = prev_held & !down_slots_mask;
        if released != 0 {
            for slot in 0..QWERTY_PIANO_BINDINGS.len() {
                let bit = 1u32 << slot;
                if (released & bit) != 0 {
                    self.qwerty_held_slots &= !bit;
                    let note = self.qwerty_slot_notes[slot];
                    self.qwerty_slot_notes[slot] = QWERTY_SLOT_LATCH_SENTINEL;
                    if note < 128
                        && !self.is_qwerty_holding_note(note)
                        && self.mouse_held_note != Some(note)
                        && !(self.latch_mode && self.is_latched(note))
                    {
                        emit(AuditionEvent::NoteOff { note });
                    }
                }
            }
        }

        let pressed = down_slots_mask & !prev_held;
        if pressed != 0 {
            let vel = velocity.clamp(0.05, 1.0);
            for (slot, &(_, offset, _)) in QWERTY_PIANO_BINDINGS.iter().enumerate() {
                let bit = 1u32 << slot;
                if (pressed & bit) != 0 {
                    let note = self.base_c_note.saturating_add(offset).min(127);
                    if self.latch_mode {
                        self.qwerty_held_slots |= bit;
                        self.qwerty_slot_notes[slot] = QWERTY_SLOT_LATCH_SENTINEL;
                        let turn_on = !self.is_latched(note);
                        self.set_latched(note, turn_on);
                        if turn_on {
                            emit(AuditionEvent::NoteOn {
                                note,
                                velocity: vel,
                            });
                        } else {
                            emit(AuditionEvent::NoteOff { note });
                        }
                    } else {
                        let already_sounding =
                            self.is_qwerty_holding_note(note) || self.mouse_held_note == Some(note);
                        self.qwerty_held_slots |= bit;
                        self.qwerty_slot_notes[slot] = note;
                        if !already_sounding {
                            emit(AuditionEvent::NoteOn {
                                note,
                                velocity: vel,
                            });
                        }
                    }
                }
            }
        }
    }
}

pub fn midi_note_name(note: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let octave = (note as i32 / 12) - 1;
    let name = NAMES[(note % 12) as usize];
    format!("{name}{octave}")
}

pub fn format_active_notes(lo: u64, hi: u64, max_shown: usize) -> String {
    let mut names = Vec::new();
    let mut total = 0usize;
    for note in 0u8..128u8 {
        let active = if note < 64 {
            (lo & (1u64 << note)) != 0
        } else {
            (hi & (1u64 << (note - 64))) != 0
        };
        if active {
            total += 1;
            if names.len() < max_shown {
                names.push(midi_note_name(note));
            }
        }
    }
    if total == 0 {
        "MIDI / QWERTY Ready (Z..M / Q..I)".to_string()
    } else if total > max_shown {
        format!("{} +{}", names.join(" · "), total - max_shown)
    } else {
        names.join(" · ")
    }
}

fn is_black_semitone(semi: u8) -> bool {
    matches!(semi % 12, 1 | 3 | 6 | 8 | 10)
}

/// Right-aligned keyboard controls (Panic / Latch / QWERTY / Test A4 / Octave).
fn draw_keyboard_controls(
    ui: &mut Ui,
    kb_state: &mut MiniKeyboardState,
    emit_audition: &mut impl FnMut(AuditionEvent),
) {
                ui.spacing_mut().item_spacing.x = 5.0;

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Panic")
                                .font(FontId::new(10.0, FontFamily::Proportional))
                                .color(ACCENT_ROSE),
                        )
                        .min_size(Vec2::new(42.0, 20.0)),
                    )
                    .on_hover_text("Stop all active, QWERTY, & latched audition notes")
                    .clicked()
                {
                    if let Some(prev) = kb_state.mouse_held_note.take() {
                        emit_audition(AuditionEvent::NoteOff { note: prev });
                    }
                    kb_state.release_all_qwerty(&mut *emit_audition);
                    kb_state.clear_latched();
                    emit_audition(AuditionEvent::AllNotesOff);
                }

                let latch_btn = egui::Button::new(
                    RichText::new(if kb_state.latch_mode {
                        "Latch: ON"
                    } else {
                        "Latch"
                    })
                    .font(FontId::new(10.0, FontFamily::Proportional))
                    .color(if kb_state.latch_mode {
                        ACCENT_EMERALD
                    } else {
                        TEXT_SECONDARY
                    }),
                )
                .min_size(Vec2::new(54.0, 20.0));
                if ui
                    .add(latch_btn)
                    .on_hover_text("Hold auditioned notes hands-free while adjusting macro knobs")
                    .clicked()
                {
                    kb_state.latch_mode = !kb_state.latch_mode;
                    if !kb_state.latch_mode {
                        for n in 0u8..128u8 {
                            if kb_state.is_latched(n) {
                                emit_audition(AuditionEvent::NoteOff { note: n });
                            }
                        }
                        kb_state.clear_latched();
                    }
                }

                // Computer QWERTY piano toggle
                let qwerty_btn = egui::Button::new(
                    RichText::new(if kb_state.qwerty_enabled {
                        "QWERTY: ON"
                    } else {
                        "QWERTY"
                    })
                    .font(FontId::new(10.0, FontFamily::Proportional))
                    .color(if kb_state.qwerty_enabled {
                        ACCENT_CYAN
                    } else {
                        TEXT_SECONDARY
                    }),
                )
                .min_size(Vec2::new(66.0, 20.0));
                if ui
                    .add(qwerty_btn)
                    .on_hover_text(
                        "Play chords & melodies from computer keyboard:\n\
                         Lower octave (C..C): Z S X D C V G B H N J M ,\n\
                         Upper octave (C..C): Q 2 W 3 E R 5 T 6 Y 7 U I\n\
                         (Automatically paused while typing in file browser)",
                    )
                    .clicked()
                {
                    kb_state.qwerty_enabled = !kb_state.qwerty_enabled;
                    if !kb_state.qwerty_enabled {
                        kb_state.release_all_qwerty(&mut *emit_audition);
                    }
                }

                // Quick A4=440Hz test button
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Test A4")
                                .font(FontId::new(10.0, FontFamily::Monospace))
                                .color(ACCENT_CYAN),
                        )
                        .min_size(Vec2::new(52.0, 20.0)),
                    )
                    .on_hover_text("Hold or click to audition concert A4 (440 Hz, MIDI 69)")
                    .clicked()
                {
                    let note = 69u8;
                    if kb_state.latch_mode {
                        let next = !kb_state.is_latched(note);
                        kb_state.set_latched(note, next);
                        if next {
                            emit_audition(AuditionEvent::NoteOn {
                                note,
                                velocity: 0.85,
                            });
                        } else {
                            emit_audition(AuditionEvent::NoteOff { note });
                        }
                    } else {
                        emit_audition(AuditionEvent::NoteOn {
                            note,
                            velocity: 0.85,
                        });
                        kb_state.set_latched(note, true);
                        kb_state.latch_mode = true;
                    }
                }

                // Octave + / -
                if ui
                    .add(egui::Button::new("Oct +").min_size(Vec2::new(38.0, 20.0)))
                    .clicked()
                {
                    kb_state.base_c_note = (kb_state.base_c_note + 12).min(72);
                }
                ui.label(
                    RichText::new(format!(
                        "{}..{}",
                        midi_note_name(kb_state.base_c_note),
                        midi_note_name((kb_state.base_c_note + 28).min(127))
                    ))
                    .font(FontId::new(9.5, FontFamily::Monospace))
                    .color(TEXT_MUTED),
                );
                if ui
                    .add(egui::Button::new("Oct -").min_size(Vec2::new(38.0, 20.0)))
                    .clicked()
                {
                    kb_state.base_c_note = kb_state.base_c_note.saturating_sub(12).max(24);
                }
}

/// Renders the bottom Live MIDI Telemetry readout + QWERTY/mouse interactive 29-key audition keyboard.
#[allow(clippy::too_many_arguments)]
pub fn show_midi_and_keyboard_strip(
    ui: &mut Ui,
    kb_state: &mut MiniKeyboardState,
    telemetry: &MidiTelemetrySnapshot,
    text_input_blocked: bool,
    accent: Color32,
    secondary: Color32,
    neon_frame_tex: Option<egui::TextureId>,
    mut emit_audition: impl FnMut(AuditionEvent),
) {
    // Poll computer QWERTY piano keys (disabled when file browser / text filter has keyboard focus)
    let capture_blocked = text_input_blocked || ui.ctx().wants_keyboard_input();
    let down_slots_mask = if kb_state.qwerty_enabled && !capture_blocked {
        ui.input(|i| {
            let allow_new = !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt;
            let mut mask = 0u32;
            for (slot, &(key, _, _)) in QWERTY_PIANO_BINDINGS.iter().enumerate() {
                let bit = 1u32 << slot;
                let was_down = (kb_state.qwerty_held_slots & bit) != 0;
                if i.key_down(key) && (allow_new || was_down) {
                    mask |= bit;
                }
            }
            mask
        })
    } else {
        0
    };
    kb_state.sync_qwerty_slots(down_slots_mask, capture_blocked, 0.84, &mut emit_audition);

    let peak_e = telemetry.peak_l.max(telemetry.peak_r).clamp(0.0, 1.0).sqrt();
    let card_resp = studio_card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let mut controls_inline = true;
        // Top row: Live MIDI telemetry badges + Breath/Velocity meter + QWERTY / Octave / Latch / Panic controls
        ui.horizontal(|ui| {
            let (qwerty_lo, qwerty_hi) = kb_state.qwerty_active_masks();
            let any_active = telemetry.active_voices > 0
                || telemetry.active_notes_lo != 0
                || telemetry.active_notes_hi != 0
                || qwerty_lo != 0
                || qwerty_hi != 0
                || kb_state.mouse_held_note.is_some();

            // Activity LED
            let (led_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
            let led_col = if any_active {
                accent
            } else {
                with_alpha(accent, 90)
            };
            paint_neon_circle_glow(
                ui.painter(),
                led_rect.center(),
                3.6,
                accent,
                if any_active { 1.0 } else { 0.25 },
            );
            ui.painter()
                .circle_filled(led_rect.center(), 3.6, led_col);

            ui.label(
                RichText::new("LIVE MIDI")
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(TEXT_SECONDARY),
            );

            // Active notes readout box
            let combined_lo = telemetry.active_notes_lo | kb_state.latched_mask_lo | qwerty_lo;
            let combined_hi = telemetry.active_notes_hi | kb_state.latched_mask_hi | qwerty_hi;
            let notes_text = format_active_notes(combined_lo, combined_hi, 6);

            // Fixed-width active notes readout box (never jumps or wraps neighboring controls!)
            const NOTES_BOX_W: f32 = 240.0;
            egui::Frame::NONE
                .fill(BG_CARD_INNER)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.set_min_width(NOTES_BOX_W);
                    ui.set_max_width(NOTES_BOX_W);
                    ui.set_min_height(15.0);
                    ui.set_max_height(15.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(notes_text)
                                .font(FontId::new(10.5, FontFamily::Monospace))
                                .color(if any_active { ACCENT_CYAN } else { TEXT_MUTED }),
                        )
                        .truncate(),
                    );
                });

            // Polyphony badge (fixed width)
            let max_v = telemetry.max_voices.max(16);
            ui.add_sized(
                Vec2::new(78.0, 15.0),
                egui::Label::new(
                    RichText::new(format!("Voices {:>2}/{max_v}", telemetry.active_voices))
                        .font(FontId::new(10.5, FontFamily::Monospace))
                        .color(TEXT_SECONDARY),
                ),
            );

            // Breath / Velocity mini meter
            draw_inline_meter(
                ui,
                "VEL/BREATH",
                (telemetry.last_velocity.max(telemetry.breath_kpa / 3.5)).clamp(0.0, 1.0),
                if telemetry.breath_kpa > 0.05 {
                    format!("{:.2} kPa", telemetry.breath_kpa)
                } else {
                    format!("{:.0}%", telemetry.last_velocity * 100.0)
                },
                ACCENT_AMBER,
            );

            // Right-aligned keyboard controls
            // Right-aligned keyboard controls (wrapped onto their own row when the window is narrow)
            controls_inline = ui.available_width() >= 440.0;
            if controls_inline {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_keyboard_controls(ui, kb_state, &mut emit_audition);
                });
            }
        });
        if !controls_inline {
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_keyboard_controls(ui, kb_state, &mut emit_audition);
                });
            });
        }


        ui.add_space(5.0);

        // Interactive 29-key piano strip (C .. E two-and-a-half octaves = 17 white keys)
        let num_semitones: u8 = 29;
        let kb_height = ui.available_height().clamp(52.0, 68.0);
        let kb_width = ui.available_width().max(320.0);
        let (kb_rect, kb_resp) =
            ui.allocate_exact_size(Vec2::new(kb_width, kb_height), Sense::click_and_drag());

        // Build white and black key geometry
        let mut white_notes = Vec::with_capacity(18);
        for offset in 0..num_semitones {
            let note = (kb_state.base_c_note + offset).min(127);
            if !is_black_semitone(note) {
                white_notes.push(note);
            }
        }
        let white_w = kb_rect.width() / (white_notes.len().max(1) as f32);
        let black_w = white_w * 0.60;
        let black_h = kb_rect.height() * 0.60;

        let mut white_rects: Vec<(u8, Rect)> = Vec::with_capacity(white_notes.len());
        let mut black_rects: Vec<(u8, Rect)> = Vec::with_capacity(13);

        for (wi, &wnote) in white_notes.iter().enumerate() {
            let x0 = kb_rect.left() + (wi as f32) * white_w;
            let wrect = Rect::from_min_max(
                Pos2::new(x0, kb_rect.top()),
                Pos2::new(x0 + white_w - 1.0, kb_rect.bottom()),
            );
            white_rects.push((wnote, wrect));

            let next_semi = wnote + 1;
            if next_semi < kb_state.base_c_note + num_semitones
                && next_semi <= 127
                && is_black_semitone(next_semi)
                && wi + 1 < white_notes.len()
            {
                let bx_center = x0 + white_w;
                let brect = Rect::from_min_max(
                    Pos2::new(bx_center - black_w * 0.5, kb_rect.top()),
                    Pos2::new(bx_center + black_w * 0.5, kb_rect.top() + black_h),
                );
                black_rects.push((next_semi, brect));
            }
        }

        // Mouse hit-testing (black keys take priority over white keys)
        let pointer_down = kb_resp.is_pointer_button_down_on();
        let pointer_pos = kb_resp.interact_pointer_pos();

        let hit_key: Option<(u8, f32)> = if pointer_down {
            pointer_pos.and_then(|pos| {
                for &(bnote, brect) in &black_rects {
                    if brect.contains(pos) {
                        let v = ((pos.y - brect.top()) / brect.height().max(1.0)).clamp(0.0, 1.0)
                            * 0.55
                            + 0.42;
                        return Some((bnote, v.clamp(0.35, 0.98)));
                    }
                }
                for &(wnote, wrect) in &white_rects {
                    if wrect.contains(pos) {
                        let v = ((pos.y - wrect.top()) / wrect.height().max(1.0)).clamp(0.0, 1.0)
                            * 0.55
                            + 0.42;
                        return Some((wnote, v.clamp(0.35, 0.98)));
                    }
                }
                None
            })
        } else {
            None
        };

        if kb_state.latch_mode {
            if kb_resp.clicked() {
                if let Some(pos) = kb_resp.interact_pointer_pos() {
                    let clicked_note = black_rects
                        .iter()
                        .find(|(_, r)| r.contains(pos))
                        .map(|(n, _)| *n)
                        .or_else(|| {
                            white_rects
                                .iter()
                                .find(|(_, r)| r.contains(pos))
                                .map(|(n, _)| *n)
                        });
                    if let Some(note) = clicked_note {
                        let turn_on = !kb_state.is_latched(note);
                        kb_state.set_latched(note, turn_on);
                        if turn_on {
                            emit_audition(AuditionEvent::NoteOn {
                                note,
                                velocity: 0.82,
                            });
                        } else {
                            emit_audition(AuditionEvent::NoteOff { note });
                        }
                    }
                }
            }
        } else {
            match (kb_state.mouse_held_note, hit_key) {
                (None, Some((note, velocity))) => {
                    kb_state.mouse_held_note = Some(note);
                    emit_audition(AuditionEvent::NoteOn { note, velocity });
                }
                (Some(prev), Some((note, velocity))) if prev != note => {
                    if !kb_state.is_qwerty_holding_note(prev) {
                        emit_audition(AuditionEvent::NoteOff { note: prev });
                    }
                    kb_state.mouse_held_note = Some(note);
                    emit_audition(AuditionEvent::NoteOn { note, velocity });
                }
                (Some(prev), None) => {
                    kb_state.mouse_held_note = None;
                    if !kb_state.is_qwerty_holding_note(prev) {
                        emit_audition(AuditionEvent::NoteOff { note: prev });
                    }
                }
                _ => {}
            }
        }

        // Paint white keys then black keys
        if ui.is_rect_visible(kb_rect) {
            let painter = ui.painter_at(kb_rect);
            let hover_pos = ui.input(|i| i.pointer.hover_pos());
            let hovered_black = hover_pos.and_then(|p| {
                black_rects
                    .iter()
                    .find(|(_, r)| r.contains(p))
                    .map(|(n, _)| *n)
            });

            for &(wnote, wrect) in &white_rects {
                let active_midi = telemetry.is_note_active(wnote);
                let active_ui = kb_state.mouse_held_note == Some(wnote)
                    || kb_state.is_latched(wnote)
                    || kb_state.is_qwerty_holding_note(wnote);
                let hovered = hovered_black.is_none()
                    && hover_pos.map(|p| wrect.contains(p)).unwrap_or(false);

                let fill = if active_ui {
                    accent
                } else if active_midi {
                    ACCENT_EMERALD
                } else if hovered {
                    lerp_color(Color32::from_rgb(218, 222, 230), accent, 0.14)
                } else {
                    Color32::from_rgb(216, 220, 227)
                };

                painter.rect_filled(
                    wrect,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 3,
                        se: 3,
                    },
                    fill,
                );
                // Subtle top contact shadow under the keybed felt rail
                let shadow_rect = Rect::from_min_max(
                    wrect.min,
                    Pos2::new(wrect.right(), (wrect.top() + 5.0).min(wrect.bottom())),
                );
                painter.rect_filled(shadow_rect, CornerRadius::ZERO, Color32::from_black_alpha(38));

                painter.rect_stroke(
                    wrect,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 3,
                        se: 3,
                    },
                    Stroke::new(1.0_f32, Color32::from_rgb(22, 25, 32)),
                    StrokeKind::Inside,
                );

                // Subtle QWERTY keycap hint above note label
                if kb_state.qwerty_enabled && wnote >= kb_state.base_c_note {
                    let off = wnote - kb_state.base_c_note;
                    if let Some(key_lbl) = qwerty_key_legend_for_offset(off) {
                        painter.text(
                            Pos2::new(wrect.center().x, wrect.bottom() - 15.0),
                            Align2::CENTER_BOTTOM,
                            key_lbl,
                            FontId::new(8.0, FontFamily::Monospace),
                            if active_ui || active_midi {
                                Color32::from_rgba_unmultiplied(8, 14, 24, 195)
                            } else {
                                Color32::from_rgba_unmultiplied(92, 108, 134, 175)
                            },
                        );
                    }
                }

                // Label C notes and A4
                if wnote % 12 == 0 || wnote == 69 {
                    painter.text(
                        Pos2::new(wrect.center().x, wrect.bottom() - 3.0),
                        Align2::CENTER_BOTTOM,
                        midi_note_name(wnote),
                        FontId::new(9.0, FontFamily::Monospace),
                        if active_ui || active_midi {
                            Color32::from_rgb(8, 14, 24)
                        } else {
                            Color32::from_rgb(70, 82, 102)
                        },
                    );
                }
            }

            for &(bnote, brect) in &black_rects {
                let active_midi = telemetry.is_note_active(bnote);
                let active_ui = kb_state.mouse_held_note == Some(bnote)
                    || kb_state.is_latched(bnote)
                    || kb_state.is_qwerty_holding_note(bnote);
                let hovered = hovered_black == Some(bnote);

                let fill = if active_ui {
                    secondary
                } else if active_midi {
                    ACCENT_EMERALD
                } else if hovered {
                    lerp_color(BG_ELEVATED, secondary, 0.22)
                } else {
                    Color32::from_rgb(20, 20, 23)
                };

                painter.rect_filled(
                    brect,
                    CornerRadius {
                        nw: 1,
                        ne: 1,
                        sw: 3,
                        se: 3,
                    },
                    fill,
                );
                painter.rect_stroke(
                    brect,
                    CornerRadius {
                        nw: 1,
                        ne: 1,
                        sw: 3,
                        se: 3,
                    },
                    Stroke::new(1.0_f32, Color32::from_rgb(8, 11, 18)),
                    StrokeKind::Outside,
                );

                if kb_state.qwerty_enabled && bnote >= kb_state.base_c_note {
                    let off = bnote - kb_state.base_c_note;
                    if let Some(key_lbl) = qwerty_key_legend_for_offset(off) {
                        painter.text(
                            Pos2::new(brect.center().x, brect.bottom() - 3.0),
                            Align2::CENTER_BOTTOM,
                            key_lbl,
                            FontId::new(7.5, FontFamily::Monospace),
                            if active_ui || active_midi {
                                Color32::from_rgb(10, 14, 22)
                            } else {
                                Color32::from_rgba_unmultiplied(156, 172, 196, 165)
                            },
                        );
                    }
                }
            }
            // 2px muted crimson keybed felt rail across the top edge of the piano
            let rail_rect = Rect::from_min_max(
                kb_rect.min,
                Pos2::new(kb_rect.right(), (kb_rect.top() + 2.5).min(kb_rect.bottom())),
            );
            painter.rect_filled(rail_rect, CornerRadius::ZERO, Color32::from_rgb(76, 28, 38));
        }
    });
    paint_neon_frame_9slice(
        ui.painter(),
        neon_frame_tex,
        card_resp.response.rect,
        11,
        accent,
        0.22 + peak_e * 0.55,
    );
}

fn draw_inline_meter(ui: &mut Ui, label: &str, norm: f32, text: String, color: Color32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            RichText::new(label)
                .font(FontId::new(9.5, FontFamily::Proportional))
                .color(TEXT_MUTED),
        );
        let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(58.0, 10.0), Sense::hover());
        if ui.is_rect_visible(bar_rect) {
            let p = ui.painter();
            p.rect_filled(bar_rect, CornerRadius::same(3), BG_CARD_INNER);
            let fill_w = (bar_rect.width() * norm.clamp(0.0, 1.0)).max(0.0);
            if fill_w > 0.5 {
                let fill_rect =
                    Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
                p.rect_filled(fill_rect, CornerRadius::same(3), color);
            }
            p.rect_stroke(
                bar_rect,
                CornerRadius::same(3),
                Stroke::new(1.0_f32, BORDER_SUBTLE),
                StrokeKind::Inside,
            );
        }
        ui.add_sized(
            Vec2::new(48.0, 14.0),
            egui::Label::new(
                RichText::new(text)
                    .font(FontId::new(9.5, FontFamily::Monospace))
                    .color(TEXT_PRIMARY),
            )
            .truncate(),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_midi_note_names_and_active_bitmasks() {
        assert_eq!(midi_note_name(60), "C4");
        assert_eq!(midi_note_name(69), "A4");
        assert_eq!(midi_note_name(58), "A#3");

        let lo = (1u64 << 60) | (1u64 << 63);
        let hi = 1u64 << (67 - 64);
        assert_eq!(format_active_notes(lo, hi, 6), "C4 · D#4 · G4");
    }

    #[test]
    fn audition_queue_roundtrips_without_allocating() {
        let q = AuditionQueue::new();
        assert!(q.pop().is_none());

        assert!(q.push(AuditionEvent::NoteOn {
            note: 60,
            velocity: 1.0
        }));
        assert!(q.push(AuditionEvent::NoteOff { note: 60 }));
        assert!(q.push(AuditionEvent::AllNotesOff));

        match q.pop() {
            Some(AuditionEvent::NoteOn { note, velocity }) => {
                assert_eq!(note, 60);
                assert!((velocity - 1.0).abs() < 0.02);
            }
            other => panic!("expected NoteOn, got {other:?}"),
        }
        assert_eq!(q.pop(), Some(AuditionEvent::NoteOff { note: 60 }));
        assert_eq!(q.pop(), Some(AuditionEvent::AllNotesOff));
        assert!(q.pop().is_none());
    }

    #[test]
    fn qwerty_two_octave_key_mapping_matches_piano_semitones() {
        let base_c = 48u8; // C3
        let lower_keys = [
            Key::Z,
            Key::S,
            Key::X,
            Key::D,
            Key::C,
            Key::V,
            Key::G,
            Key::B,
            Key::H,
            Key::N,
            Key::J,
            Key::M,
            Key::Comma,
        ];
        for (semi, &k) in lower_keys.iter().enumerate() {
            assert_eq!(
                qwerty_key_to_midi_note(k, base_c),
                Some(base_c + semi as u8),
                "lower octave mismatch for {k:?}"
            );
        }

        let upper_keys = [
            Key::Q,
            Key::Num2,
            Key::W,
            Key::Num3,
            Key::E,
            Key::R,
            Key::Num5,
            Key::T,
            Key::Num6,
            Key::Y,
            Key::Num7,
            Key::U,
            Key::I,
        ];
        for (semi, &k) in upper_keys.iter().enumerate() {
            assert_eq!(
                qwerty_key_to_midi_note(k, base_c),
                Some(base_c + 12 + semi as u8),
                "upper octave mismatch for {k:?}"
            );
        }

        assert_eq!(qwerty_key_to_midi_note(Key::Space, base_c), None);
        assert_eq!(qwerty_key_to_midi_note(Key::F, base_c), None);
    }

    #[test]
    fn qwerty_polyphonic_state_handles_chords_text_filter_blocking_and_octave_shift() {
        let mut kb = MiniKeyboardState::default(); // base_c_note = 48 (C3)
        let mut events = Vec::new();

        // Slot 0 = Z (C3=48), Slot 4 = C (E3=52), Slot 7 = B (G3=55)
        let c_major_mask = 1u32 | (1u32 << 4) | (1u32 << 7);
        kb.sync_qwerty_slots(c_major_mask, false, 0.85, |ev| events.push(ev));
        assert_eq!(
            events,
            vec![
                AuditionEvent::NoteOn {
                    note: 48,
                    velocity: 0.85
                },
                AuditionEvent::NoteOn {
                    note: 52,
                    velocity: 0.85
                },
                AuditionEvent::NoteOn {
                    note: 55,
                    velocity: 0.85
                },
            ]
        );
        assert!(kb.is_qwerty_holding_note(48));
        assert!(kb.is_qwerty_holding_note(52));
        assert!(kb.is_qwerty_holding_note(55));

        // Holding the same keys on subsequent frames must NOT re-trigger NoteOn
        events.clear();
        kb.sync_qwerty_slots(c_major_mask, false, 0.85, |ev| events.push(ev));
        assert!(events.is_empty());

        // Shifting octave mid-hold and then releasing Z must release original note 48 (zero stuck notes!)
        kb.base_c_note = 60;
        let e_g_only = (1u32 << 4) | (1u32 << 7);
        kb.sync_qwerty_slots(e_g_only, false, 0.85, |ev| events.push(ev));
        assert_eq!(events, vec![AuditionEvent::NoteOff { note: 48 }]);
        assert!(!kb.is_qwerty_holding_note(48));
        assert!(kb.is_qwerty_holding_note(52));

        // Opening the file browser / focusing its text filter (`capture_blocked = true`)
        // immediately releases remaining held notes and ignores new key presses!
        events.clear();
        kb.sync_qwerty_slots(c_major_mask | (1u32 << 13), true, 0.85, |ev| {
            events.push(ev)
        });
        assert_eq!(
            events,
            vec![
                AuditionEvent::NoteOff { note: 52 },
                AuditionEvent::NoteOff { note: 55 },
            ]
        );
        assert_eq!(kb.qwerty_active_masks(), (0, 0));
    }
}
