// ---------------------------------------------------------------------------
// Zero-Allocation Performance Gesture & 16-Step 303/ReBirth Groove Sequencer
// (`src/dsp/gesture.rs`)
// ---------------------------------------------------------------------------
//
// Sits in front of `SynthEngine`'s voice allocator with zero heap allocations
// on the audio thread:
//   1. One-shot physics-captured gesture timelines (e.g. Mark Tree ascending &
//      descending starfall runs with neighbor gimbal tinkles, transposed to
//      any pressed MIDI key `N`).
//   2. 16-step TB-303 / ReBirth-style groove sequencer with host BPM sync,
//      shuffle/swing, 303-style accents, and per-step volume, duration (auto
//      note-off), and pitch offset (-12..+12 semitones relative to held key).
// ---------------------------------------------------------------------------

use crate::preset::ArticulationMode;
use serde::{Deserialize, Serialize};

pub const MAX_GESTURES: usize = 4;
pub const MAX_GESTURE_EVENTS: usize = 48;
pub const MAX_ACTIVE_GESTURES: usize = 8;
pub const SEQ_STEPS: usize = 16;
pub const MAX_SEQ_AUTO_OFFS: usize = 16;

/// One physics-captured micro-strike event inside a one-shot gesture (e.g. Mark Tree).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GestureEvent {
    pub time_sec: f32,
    pub semitone_offset: f32,
    pub velocity: f32,
    pub pan: f32,
    pub is_secondary: bool,
}

impl Default for GestureEvent {
    fn default() -> Self {
        Self {
            time_sec: 0.0,
            semitone_offset: 0.0,
            velocity: 0.75,
            pan: 0.0,
            is_secondary: false,
        }
    }
}

/// Fixed-capacity one-shot gesture timeline bound to an `ArticulationMode`.
#[derive(Clone, Debug)]
pub struct GestureTrack {
    pub articulation: ArticulationMode,
    pub duration_sec: f32,
    pub event_count: usize,
    pub events: [GestureEvent; MAX_GESTURE_EVENTS],
}

impl Default for GestureTrack {
    fn default() -> Self {
        Self {
            articulation: ArticulationMode::Custom,
            duration_sec: 0.0,
            event_count: 0,
            events: [GestureEvent::default(); MAX_GESTURE_EVENTS],
        }
    }
}

/// Step-sequencer rhythmic subdivision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeqSubdivision {
    #[serde(rename = "1/8")]
    Eighth,
    #[serde(rename = "1/16")]
    Sixteenth,
    #[serde(rename = "1/16T")]
    SixteenthTriplet,
    #[serde(rename = "1/32")]
    ThirtySecond,
}

impl SeqSubdivision {
    pub const ALL: [Self; 4] = [
        Self::Eighth,
        Self::Sixteenth,
        Self::SixteenthTriplet,
        Self::ThirtySecond,
    ];

    #[inline]
    pub fn steps_per_beat(self) -> f64 {
        match self {
            Self::Eighth => 2.0,
            Self::Sixteenth => 4.0,
            Self::SixteenthTriplet => 6.0,
            Self::ThirtySecond => 8.0,
        }
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Eighth => "1/8",
            Self::Sixteenth => "1/16",
            Self::SixteenthTriplet => "1/16T",
            Self::ThirtySecond => "1/32",
        }
    }
}

/// One step of the 16-step 303/ReBirth-style groove sequencer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeqStep {
    pub active: bool,
    pub accent: bool,
    /// Per-step velocity / volume scalar (`0.05..=1.0`).
    pub volume: f32,
    /// Per-step gate duration as a fraction of the step length (`0.08..=1.0`).
    pub duration: f32,
    /// Semitone pitch offset relative to the held MIDI note (`-12..=+12`).
    pub pitch_semitones: i8,
}

impl Default for SeqStep {
    fn default() -> Self {
        Self {
            active: false,
            accent: false,
            volume: 0.78,
            duration: 0.55,
            pitch_semitones: 0,
        }
    }
}

/// Complete 16-step sequencer configuration (shared between `.meshvst`, UI, and audio thread).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SequencerConfig {
    pub enabled: bool,
    pub tempo_sync: bool,
    pub bpm: f32,
    pub subdivision: SeqSubdivision,
    /// Shuffle / swing amount (`0.0..=0.75`): delays even (odd-indexed) steps for groove.
    pub shuffle: f32,
    /// Accent velocity & brightness lift (`0.0..=1.0`).
    pub accent_boost: f32,
    /// Active loop length (`1..=16`).
    pub length: usize,
    pub steps: [SeqStep; SEQ_STEPS],
}

impl Default for SequencerConfig {
    fn default() -> Self {
        // Default 16th-note shaker/groove pattern (off until user or preset enables it)
        let mut steps = [SeqStep::default(); SEQ_STEPS];
        for (i, s) in steps.iter_mut().enumerate() {
            let on_beat = i % 4 == 0;
            let on_eighth = i % 2 == 0;
            s.active = true;
            s.accent = on_beat;
            s.volume = if on_beat {
                0.92
            } else if on_eighth {
                0.68
            } else {
                0.44
            };
            s.duration = if on_beat { 0.65 } else { 0.35 };
            s.pitch_semitones = 0;
        }
        Self {
            enabled: false,
            tempo_sync: true,
            bpm: 120.0,
            subdivision: SeqSubdivision::Sixteenth,
            shuffle: 0.18,
            accent_boost: 0.40,
            length: SEQ_STEPS,
            steps,
        }
    }
}

impl SequencerConfig {
    /// Sanitize all fields into safe audio-thread bounds.
    pub fn clamp_in_place(&mut self) {
        self.bpm = if self.bpm.is_finite() {
            self.bpm.clamp(30.0, 300.0)
        } else {
            120.0
        };
        self.shuffle = if self.shuffle.is_finite() {
            self.shuffle.clamp(0.0, 0.75)
        } else {
            0.0
        };
        self.accent_boost = if self.accent_boost.is_finite() {
            self.accent_boost.clamp(0.0, 1.0)
        } else {
            0.4
        };
        self.length = self.length.clamp(1, SEQ_STEPS);
        for s in self.steps.iter_mut() {
            s.volume = if s.volume.is_finite() {
                s.volume.clamp(0.05, 1.0)
            } else {
                0.75
            };
            s.duration = if s.duration.is_finite() {
                s.duration.clamp(0.08, 1.0)
            } else {
                0.5
            };
            s.pitch_semitones = s.pitch_semitones.clamp(-12, 12);
        }
    }
}

/// Real-time-safe performance patch embedded inside `SynthPatch` (zero `Vec`s).
#[derive(Clone, Debug)]
pub struct PerformancePatch {
    pub gesture_count: usize,
    pub gestures: [GestureTrack; MAX_GESTURES],
    pub default_sequencer: SequencerConfig,
}

impl Default for PerformancePatch {
    fn default() -> Self {
        Self {
            gesture_count: 0,
            gestures: std::array::from_fn(|_| GestureTrack::default()),
            default_sequencer: SequencerConfig::default(),
        }
    }
}

impl PerformancePatch {
    #[inline]
    pub fn find_gesture(&self, art: ArticulationMode) -> Option<&GestureTrack> {
        self.gestures[..self.gesture_count.min(MAX_GESTURES)]
            .iter()
            .find(|g| g.articulation == art && g.event_count > 0)
    }
}

/// Event emitted by `GestureScheduler` for `SynthEngine` to fire immediately on the current sample.
#[derive(Clone, Copy, Debug)]
pub struct ScheduledTrigger {
    /// MIDI note tag (used for voice stealing / note-off tracking).
    pub note: u8,
    /// Exact fractional pitch in semitones relative to MIDI 0 (supports microtonal chime ratios).
    pub midi_pitch: f32,
    /// Trigger velocity (`0.02..=1.0`).
    pub velocity: f32,
    /// Optional stereo pan override (`-1.0..=1.0`), e.g. Mark Tree L→R sweep.
    pub pan_override: Option<f32>,
    /// True for 303-accented sequencer steps (adds brightness/harder attack).
    pub accented: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActiveGestureRun {
    active: bool,
    root_note: u8,
    root_velocity: f32,
    elapsed_sec: f64,
    speed_scale: f64,
    next_event_idx: usize,
    event_count: usize,
    events: [GestureEvent; MAX_GESTURE_EVENTS],
}

impl Default for ActiveGestureRun {
    fn default() -> Self {
        Self {
            active: false,
            root_note: 60,
            root_velocity: 0.8,
            elapsed_sec: 0.0,
            speed_scale: 1.0,
            next_event_idx: 0,
            event_count: 0,
            events: [GestureEvent::default(); MAX_GESTURE_EVENTS],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SeqPendingOff {
    active: bool,
    note: u8,
    samples_left: f64,
}

/// Zero-allocation runtime scheduler for one-shot physics gestures and the 16-step sequencer.
pub struct GestureScheduler {
    runs: [ActiveGestureRun; MAX_ACTIVE_GESTURES],

    seq_held_note: Option<u8>,
    seq_held_velocity: f32,
    seq_step_index: usize,
    seq_total_steps: u64,
    seq_samples_until_next: f64,
    seq_playhead: i8,
    seq_pending_offs: [SeqPendingOff; MAX_SEQ_AUTO_OFFS],
}

impl Default for GestureScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl GestureScheduler {
    pub fn new() -> Self {
        Self {
            runs: [ActiveGestureRun::default(); MAX_ACTIVE_GESTURES],
            seq_held_note: None,
            seq_held_velocity: 0.8,
            seq_step_index: 0,
            seq_total_steps: 0,
            seq_samples_until_next: 0.0,
            seq_playhead: -1,
            seq_pending_offs: [SeqPendingOff::default(); MAX_SEQ_AUTO_OFFS],
        }
    }

    pub fn reset(&mut self) {
        for r in self.runs.iter_mut() {
            r.active = false;
        }
        self.seq_held_note = None;
        self.seq_step_index = 0;
        self.seq_total_steps = 0;
        self.seq_samples_until_next = 0.0;
        self.seq_playhead = -1;
        for o in self.seq_pending_offs.iter_mut() {
            o.active = false;
        }
    }

    /// Clears only in-flight one-shot gesture runs (e.g. on preset change).
    pub fn clear_runs(&mut self) {
        for r in self.runs.iter_mut() {
            r.active = false;
        }
    }

    #[inline]
    pub fn current_playhead(&self) -> i8 {
        self.seq_playhead
    }

    #[inline]
    pub fn has_active_work(&self) -> bool {
        if self.seq_held_note.is_some() {
            return true;
        }
        if self.runs.iter().any(|r| r.active) {
            return true;
        }
        self.seq_pending_offs.iter().any(|o| o.active)
    }

    /// Launches a one-shot physics gesture (e.g. Mark Tree Run Up / Run Down) starting at `root_note`.
    /// Immediately returns any `t == 0` event(s) so the first chime strikes with zero latency.
    pub fn launch_gesture(
        &mut self,
        track: &GestureTrack,
        root_note: u8,
        velocity: f32,
        speed_scale: f32,
        out_triggers: &mut [ScheduledTrigger; 8],
    ) -> usize {
        let count = track.event_count.min(MAX_GESTURE_EVENTS);
        if count == 0 {
            return 0;
        }
        // Pick an inactive slot or steal the oldest active run (largest elapsed_sec)
        let slot = self
            .runs
            .iter()
            .position(|r| !r.active)
            .unwrap_or_else(|| {
                self.runs
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.elapsed_sec.total_cmp(&b.elapsed_sec))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });

        let run = &mut self.runs[slot];
        run.active = true;
        run.root_note = root_note;
        run.root_velocity = velocity.clamp(0.05, 1.0);
        run.elapsed_sec = 0.0;
        run.speed_scale = (speed_scale as f64).clamp(0.25, 3.0);
        run.next_event_idx = 0;
        run.event_count = count;
        run.events[..count].copy_from_slice(&track.events[..count]);

        // Emit any immediate (t <= 0) events right away
        let mut emitted = 0usize;
        while run.next_event_idx < run.event_count && emitted < out_triggers.len() {
            let ev = run.events[run.next_event_idx];
            if (ev.time_sec as f64) <= 1e-6 {
                out_triggers[emitted] = make_gesture_trigger(run.root_note, run.root_velocity, ev);
                emitted += 1;
                run.next_event_idx += 1;
            } else {
                break;
            }
        }
        if run.next_event_idx >= run.event_count {
            run.active = false;
        }
        emitted
    }

    /// Starts the 16-step groove sequencer on key-down, firing step 0 immediately if active.
    pub fn seq_note_on(
        &mut self,
        note: u8,
        velocity: f32,
        cfg: &SequencerConfig,
        effective_bpm: f64,
        sr: f64,
    ) -> Option<ScheduledTrigger> {
        let already_running = self.seq_held_note.is_some();
        self.seq_held_note = Some(note);
        self.seq_held_velocity = velocity.clamp(0.05, 1.0);
        if already_running {
            // Legato transposition while groove is already running: keep phase locked!
            return None;
        }
        self.seq_step_index = 0;
        self.seq_total_steps = 0;
        self.seq_playhead = 0;

        let step_dur = step_duration_samples(0, cfg, effective_bpm, sr);
        self.seq_samples_until_next = step_dur;

        self.fire_seq_step(0, cfg, step_dur)
    }

    /// Handles key release for the 16-step groove sequencer, falling back to `fallback_held`
    /// if another key is still held (legato) before stopping.
    pub fn seq_note_off(
        &mut self,
        note: u8,
        fallback_held: Option<u8>,
        out_offs: &mut [u8; 8],
    ) -> usize {
        if self.seq_held_note == Some(note) {
            if let Some(next_root) = fallback_held {
                self.seq_held_note = Some(next_root);
                return 0;
            }
            self.seq_held_note = None;
            self.seq_playhead = -1;
            // Release any pending sequencer auto-offs cleanly
            let mut count = 0usize;
            for o in self.seq_pending_offs.iter_mut() {
                if o.active && count < out_offs.len() {
                    out_offs[count] = o.note;
                    count += 1;
                    o.active = false;
                }
            }
            return count;
        }
        0
    }

    /// Advances all active one-shot gestures and the 16-step sequencer by 1 sample.
    #[inline]
    pub fn tick_sample(
        &mut self,
        sr: f64,
        effective_bpm: f64,
        cfg: &SequencerConfig,
        out_triggers: &mut [ScheduledTrigger; 8],
        out_offs: &mut [u8; 8],
    ) -> (usize, usize) {
        let mut n_trig = 0usize;
        let mut n_off = 0usize;
        let dt = 1.0 / sr.max(8_000.0);

        // 1. Advance one-shot physics gestures (e.g. Mark Tree runs)
        for run in self.runs.iter_mut() {
            if !run.active {
                continue;
            }
            run.elapsed_sec += dt * run.speed_scale;
            while run.next_event_idx < run.event_count && n_trig < out_triggers.len() {
                let ev = run.events[run.next_event_idx];
                if run.elapsed_sec >= ev.time_sec as f64 {
                    out_triggers[n_trig] =
                        make_gesture_trigger(run.root_note, run.root_velocity, ev);
                    n_trig += 1;
                    run.next_event_idx += 1;
                } else {
                    break;
                }
            }
            if run.next_event_idx >= run.event_count {
                run.active = false;
            }
        }

        // 2. Tick sequencer pending auto note-offs (per-step Duration!)
        for o in self.seq_pending_offs.iter_mut() {
            if !o.active {
                continue;
            }
            o.samples_left -= 1.0;
            if o.samples_left <= 0.0 {
                if n_off < out_offs.len() {
                    out_offs[n_off] = o.note;
                    n_off += 1;
                }
                o.active = false;
            }
        }

        // 3. Advance 16-step groove sequencer while a key is held and sequencer is enabled
        if cfg.enabled {
            if self.seq_held_note.is_some() {
                self.seq_samples_until_next -= 1.0;
                if self.seq_samples_until_next <= 0.0 {
                    let len = cfg.length.clamp(1, SEQ_STEPS);
                    self.seq_step_index = (self.seq_step_index + 1) % len;
                    self.seq_total_steps = self.seq_total_steps.wrapping_add(1);
                    self.seq_playhead = self.seq_step_index as i8;
                    // Use monotonic `seq_total_steps` parity so odd loop lengths stay locked to the beat grid!
                    let step_dur =
                        step_duration_samples(self.seq_total_steps as usize, cfg, effective_bpm, sr);
                    self.seq_samples_until_next += step_dur.max(64.0);
                    if let Some(trig) = self.fire_seq_step(self.seq_step_index, cfg, step_dur) {
                        if n_trig < out_triggers.len() {
                            out_triggers[n_trig] = trig;
                            n_trig += 1;
                        }
                    }
                }
            }
        } else if self.seq_held_note.is_some() {
            // User toggled SEQ OFF while holding a key -> stop cleanly
            self.seq_held_note = None;
            self.seq_playhead = -1;
        }

        (n_trig, n_off)
    }

    fn fire_seq_step(
        &mut self,
        step_idx: usize,
        cfg: &SequencerConfig,
        step_dur_samples: f64,
    ) -> Option<ScheduledTrigger> {
        let root_note = self.seq_held_note?;
        let step = cfg.steps[step_idx.min(SEQ_STEPS - 1)];
        if !step.active {
            return None;
        }
        let target_note = (root_note as i16 + step.pitch_semitones as i16).clamp(12, 118) as u8;
        let accent_mult = if step.accent {
            1.0 + cfg.accent_boost.clamp(0.0, 1.0) * 0.55
        } else {
            1.0
        };
        let vel = (self.seq_held_velocity * step.volume * accent_mult).clamp(0.03, 1.0);

        // Schedule per-step gate note-off (2-pass: update existing active note first to avoid duplicates!)
        let gate_samples = (step_dur_samples * step.duration.clamp(0.08, 0.98) as f64).max(32.0);
        let slot_idx = self
            .seq_pending_offs
            .iter()
            .position(|o| o.active && o.note == target_note)
            .or_else(|| self.seq_pending_offs.iter().position(|o| !o.active))
            .unwrap_or_else(|| {
                self.seq_pending_offs
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.samples_left.total_cmp(&b.samples_left))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });
        self.seq_pending_offs[slot_idx] = SeqPendingOff {
            active: true,
            note: target_note,
            samples_left: gate_samples,
        };

        Some(ScheduledTrigger {
            note: target_note,
            midi_pitch: target_note as f32,
            velocity: vel,
            pan_override: None,
            accented: step.accent,
        })
    }
}

#[inline]
fn make_gesture_trigger(root_note: u8, root_vel: f32, ev: GestureEvent) -> ScheduledTrigger {
    let midi_pitch = (root_note as f32 + ev.semitone_offset).clamp(12.0, 118.0);
    let note = midi_pitch.round() as u8;
    let vel = (root_vel * ev.velocity).clamp(0.02, 1.0);
    ScheduledTrigger {
        note,
        midi_pitch,
        velocity: vel,
        pan_override: Some(ev.pan.clamp(-0.9, 0.9)),
        accented: false,
    }
}

/// Computes the exact sample length of step `step_idx` with 303/ReBirth-style shuffle.
/// Even steps (0, 2, 4, ...) are lengthened by `shuffle * 0.5`, and odd steps (1, 3, 5, ...)
/// are shortened by the exact same amount so total 2-step pair duration stays locked to the grid!
#[inline]
pub fn step_duration_samples(
    step_idx: usize,
    cfg: &SequencerConfig,
    effective_bpm: f64,
    sr: f64,
) -> f64 {
    let bpm = effective_bpm.clamp(30.0, 300.0);
    let base_step_sec = 60.0 / (bpm * cfg.subdivision.steps_per_beat());
    let swing = (cfg.shuffle as f64).clamp(0.0, 0.75) * 0.5;
    let factor = if step_idx.is_multiple_of(2) {
        1.0 + swing
    } else {
        (1.0 - swing).max(0.25)
    };
    (base_step_sec * factor * sr).max(64.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_tree_gesture_transposes_from_root_note_and_fires_in_order() {
        let mut sched = GestureScheduler::new();
        let mut track = GestureTrack {
            articulation: ArticulationMode::ChimeRunUp,
            duration_sec: 0.20,
            event_count: 3,
            events: [GestureEvent::default(); MAX_GESTURE_EVENTS],
        };
        track.events[0] = GestureEvent {
            time_sec: 0.0,
            semitone_offset: 0.0,
            velocity: 0.8,
            pan: -0.6,
            is_secondary: false,
        };
        track.events[1] = GestureEvent {
            time_sec: 0.05,
            semitone_offset: 4.5,
            velocity: 0.9,
            pan: 0.0,
            is_secondary: false,
        };
        track.events[2] = GestureEvent {
            time_sec: 0.10,
            semitone_offset: 12.0,
            velocity: 0.7,
            pan: 0.6,
            is_secondary: true,
        };

        let mut trigs = [ScheduledTrigger {
            note: 0,
            midi_pitch: 0.0,
            velocity: 0.0,
            pan_override: None,
            accented: false,
        }; 8];
        let mut offs = [0u8; 8];
        let cfg = SequencerConfig::default();

        let n0 = sched.launch_gesture(&track, 60, 0.9, 1.0, &mut trigs);
        assert_eq!(n0, 1);
        assert!((trigs[0].midi_pitch - 60.0).abs() < 1e-4);

        let mut collected = vec![trigs[0]];
        for _ in 0..6000 {
            let (nt, _) = sched.tick_sample(48_000.0, 120.0, &cfg, &mut trigs, &mut offs);
            for t in &trigs[..nt] {
                collected.push(*t);
            }
        }
        assert_eq!(collected.len(), 3);
        assert!((collected[1].midi_pitch - 64.5).abs() < 1e-3);
        assert!((collected[2].midi_pitch - 72.0).abs() < 1e-3);
    }

    #[test]
    fn sequencer_16_step_honors_shuffle_accent_pitch_and_duration() {
        let mut sched = GestureScheduler::new();
        let mut cfg = SequencerConfig {
            enabled: true,
            bpm: 120.0,
            subdivision: SeqSubdivision::Sixteenth,
            shuffle: 0.50, // Even steps 1.25x, odd steps 0.75x -> pair still 2.0x!
            ..Default::default()
        };
        cfg.steps[0].accent = true;
        cfg.steps[0].pitch_semitones = 0;
        cfg.steps[0].duration = 0.5;
        cfg.steps[1].accent = false;
        cfg.steps[1].pitch_semitones = 7;
        cfg.steps[1].duration = 0.4;

        let sr = 48_000.0;
        let d0 = step_duration_samples(0, &cfg, 120.0, sr);
        let d1 = step_duration_samples(1, &cfg, 120.0, sr);
        // At 120 BPM 16th = 0.125 s = 6000 samples; pair = 12000 samples
        assert!((d0 + d1 - 12_000.0).abs() < 1.0);
        assert!(d0 > d1 * 1.5);

        let first = sched.seq_note_on(60, 0.8, &cfg, 120.0, sr).unwrap();
        assert_eq!(first.note, 60);
        assert!(first.accented);

        let mut trigs = [first; 8];
        let mut offs = [0u8; 8];
        let mut saw_step0_off = false;
        let mut saw_step1_trig = None;
        for _ in 0..8000 {
            let (nt, no) = sched.tick_sample(sr, 120.0, &cfg, &mut trigs, &mut offs);
            for &o in &offs[..no] {
                if o == 60 {
                    saw_step0_off = true;
                }
            }
            for &t in &trigs[..nt] {
                if saw_step1_trig.is_none() {
                    saw_step1_trig = Some(t);
                }
            }
        }
        assert!(saw_step0_off, "Step 0 auto note-off should fire after duration");
        let s1 = saw_step1_trig.expect("Step 1 should trigger after shuffled step 0");
        assert_eq!(s1.note, 67);
        assert!(!s1.accented);
        assert!(first.velocity > s1.velocity);
    }
}
