//! Hardware trace unit emulation.
//!
//! Each AIE tile has trace units (Core module trace, Memory module trace)
//! that monitor hardware events and emit compressed binary trace packets.
//! These packets flow through the stream switch to shim DMA and into host
//! DDR, where tools like mlir-aie's `parse.py` decode them.
//!
//! # Register Interface (from AM025)
//!
//! | Register       | Offset   | Fields                                           |
//! |----------------|----------|--------------------------------------------------|
//! | Trace_Control0 | +0x00    | [31:24] stop_event, [23:16] start_event, [1:0] mode |
//! | Trace_Control1 | +0x04    | [14:12] packet_type, [4:0] packet_id             |
//! | Trace_Event0   | +0x10    | [31:24] evt3, [23:16] evt2, [15:8] evt1, [7:0] evt0 |
//! | Trace_Event1   | +0x14    | [31:24] evt7, [23:16] evt6, [15:8] evt5, [7:0] evt4 |
//!
//! # Byte Encoding (from mlir-aie utils/trace/utils.py)
//!
//! Events are compressed into variable-length byte sequences. Per AM020
//! event-time mode tracks up to eight events "on a per-cycle basis" and
//! creates ONE frame per cycle to record the state of the tracked events;
//! when multiple slots fire in the same cycle they share one Multiple frame.
//!
//! | Type      | Pattern                                     | Content                                        |
//! |-----------|---------------------------------------------|------------------------------------------------|
//! | Single0   | `0b0EEETTTT`                                | slot(3), delta(4): 0-15 cycles                 |
//! | Single1   | `0b100EEETT TTTTTTTT`                       | slot(3), delta(10): 0-1023                     |
//! | Single2   | `0b101EEETT TTTTTTTT TTTTTTTT`              | slot(3), delta(18): 0-262143                   |
//! | Multiple0 | `0b1100EEEE EEEETTTT`                       | mask(8), delta(4)                              |
//! | Multiple1 | `0b110100EE EEEEEETT TTTTTTTT`              | mask(8), delta(10)                             |
//! | Multiple2 | `0b110101EE EEEEEETT TTTTTTTT TTTTTTTT`     | mask(8), delta(18)                             |
//! | Start     | `0b11110000 + 7 bytes timer`                | 56-bit timer sync                              |
//! | Pad       | `0xFE`                                      | Fills remainder of packet                      |
//! | End       | `0xDC` + 3 bytes (4-byte aligned)           | End of stream: idle cycles since the last frame |
//!
//! Discriminators and field placements match mlir-aie's
//! `python/utils/trace/utils.py::convert_to_commands` decoder.
//!
//! # Per-cycle coalescing
//!
//! `notify_event` accumulates fired slots for the current cycle into a
//! bitmask without emitting bytes. Emission happens in `commit_cycle()`
//! (called per cycle by the coordinator) or lazily when a new cycle's
//! event arrives. This matches the HW invariant of "at most one frame per
//! cycle" and avoids the inflation that led to trace undercount when many
//! slots were active (issue #138).
//!
//! # Packet Format
//!
//! Each packet is 8 x 32-bit words (32 bytes):
//! - Word 0: packet header (col, row, packet_type, packet_id)
//! - Words 1-7: compressed byte stream (28 bytes of encoded events)

#[cfg(test)]
mod tests;

use std::collections::VecDeque;

/// Trace operating mode (Trace_Control0 bits [1:0]).
///
/// Per AM025: 00=event-time, 01=event-PC, 10=execution.
/// There is no explicit "off" mode -- the trace unit is idle until the
/// configured start event fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceMode {
    /// Event-time mode (00): records event slot + cycle delta.
    /// This is the default mode and what trace-inject.py uses.
    #[default]
    EventTime = 0,
    /// Event-PC mode (01): records event slot + program counter.
    EventPc = 1,
    /// Execution mode (10, INST_EXEC): not modeled; emits no frames.
    Execution = 2,
    /// Reserved (11).
    Reserved = 3,
}

impl TraceMode {
    pub(super) fn from_u32(val: u32) -> Self {
        match val & 0x3 {
            0 => TraceMode::EventTime,
            1 => TraceMode::EventPc,
            2 => TraceMode::Execution,
            3 => TraceMode::Reserved,
            _ => unreachable!(),
        }
    }
}

/// Log, once per process, that mode 2 (INST_EXEC) is configured but not modeled.
///
/// The frame format is being re-derived black-box from silicon captures; until
/// then a mode-2 trace unit runs its start/stop state machine but emits no
/// frames, rather than fabricating data.
fn warn_mode2_not_modeled() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        log::warn!("[NOT MODELED] trace mode 2 (INST_EXEC): awaiting clean-room derivation");
    });
}

/// Trace unit running state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum TraceState {
    /// Waiting for start event.
    #[default]
    Idle,
    /// Actively recording events.
    Running,
    /// Stop event received, no longer recording.
    Stopped,
}

/// Hardware trace unit for one tile module (Core or Memory).
///
/// Configured by register writes from CDO/control packets. When active,
/// it maps hardware events through 8 configurable slots, compresses
/// them into byte-encoded packets, and emits 8-word trace packets that
/// flow through the stream switch.
#[derive(Debug)]
pub struct TraceUnit {
    // -- Configuration (from register writes) --
    /// Operating mode.
    pub(super) mode: TraceMode,
    /// Hardware event ID that starts tracing.
    pub(super) start_event: u8,
    /// Hardware event ID that stops tracing.
    pub(super) stop_event: u8,
    /// Slot-to-hardware-event-ID mapping (8 slots).
    pub(super) event_slots: [u8; 8],
    /// Packet type field for the header (Trace_Control1 bits [14:12]).
    /// 0=core, 1=memmod, 2=shim/PL, 3=memtile.
    pub(super) packet_type: u8,
    /// Packet ID field for the header (Trace_Control1 bits [4:0]).
    pub(super) packet_id: u8,

    // -- Runtime state --
    /// Current state (Idle/Running/Stopped).
    pub(super) state: TraceState,
    /// Cycle counter (starts when tracing begins).
    timer: u64,
    /// Broadcast-propagation origin offset (SP-2). Added to the Start frame's
    /// absolute timestamp by `encode_start` so cross-domain trace timestamps
    /// carry the modeled BROADCAST_15 timer skew. Equals the tile timer's
    /// reset baseline (`max_delay - module_delay`) set by the flood. Default 0
    /// = behavior-neutral. Applied ONLY in `encode_start`; every delta
    /// bookkeeping value stays in the raw cycle frame.
    origin_offset: u64,
    /// Cycle of the last frame silicon would have written (the start cycle before the
    /// first one): the cycles field of the next frame is the idle cycles after it. A level
    /// that is held writes a frame every cycle, so across a hold this is the cycle before
    /// the next commit. Updated by `commit_pending_frame`.
    last_event_cycle: u64,
    /// Cycle that `pending_slot_mask` is being accumulated for. All slot
    /// bits set before this cycle advances are coalesced into one frame.
    pending_cycle: u64,
    /// Bitmask of slots whose events have fired during `pending_cycle`.
    /// Flushed by `commit_cycle()` or lazily on next-cycle event arrival.
    /// These are PULSE (one-cycle) events; the bit lives only for the frame
    /// of `pending_cycle`.
    pub(super) pending_slot_mask: u8,
    /// True when one or more LEVEL edges changed `held_mask` at `pending_cycle`
    /// and that change has not yet been committed. Like `pending_slot_mask` for
    /// pulses, level edges are deferred and coalesced into a single frame per
    /// cycle (AM020's one-frame-per-cycle rule): `set_event_level` accumulates
    /// same-cycle changes and `commit_cycle` (Phase 3f) emits the one snapshot.
    /// Committing the frame clears this. Without deferral each same-cycle edge
    /// emitted its own `cycles=0` frame, inflating every level held across that
    /// cycle (#140 PORT_RUNNING +2/+3 on re-asserted concurrent spans).
    level_dirty: bool,
    /// Bitmask of LEVEL-event slots currently asserted. Unlike
    /// `pending_slot_mask`, these persist across cycles until explicitly
    /// deasserted via `set_event_level`. The emitted frame mask is
    /// `held_mask | pending_slot_mask` (the full asserted snapshot), so a
    /// held level appears in every frame between its assert and deassert.
    /// No per-cycle re-emission occurs during a hold: `commit_cycle`
    /// early-returns when no pulse fired, and `set_event_level` only commits
    /// on an actual assert/deassert edge.
    pub(super) held_mask: u8,
    /// Hardware event ids whose level signal is asserted right now, whether or not the unit
    /// is configured or running. A level that rose before the trace started is still part of
    /// the state the first frame reports (silicon: a core held on an acquire since before the
    /// start shows LOCK_STALL in the first frame), so the unit tracks every edge it sees.
    level_signals: u128,
    /// Held-level mask as of the *last commit*, i.e. what was asserted in every cycle since
    /// the last frame. Distinct from `held_mask` (the live state): a commit writes the
    /// cycles between it and the previous one as frames of this mask (silicon writes a frame
    /// in every cycle a level is asserted), then the frame of its own cycle.
    frame_held: u8,
    /// The last mode-0 event frame handed to the encoder, `(mask, cycles field)`. Silicon
    /// writes a frame for every cycle in which anything is asserted and run-length
    /// compresses identical consecutive frames into the frame plus Repeat tokens; this is
    /// the frame those tokens repeat.
    last_frame: Option<(u8, u64)>,
    /// Repeats of `last_frame` counted but not yet written as Repeat tokens. Written when a
    /// different frame (or the end of the trace) follows.
    repeat_pending: u64,
    /// PC value associated with the most recent event in `pending_cycle`
    /// (mode 1 only). Mode 0 ignores this field entirely.
    pending_pc: u32,
    /// Rate-limit counter for PC truncation warnings (mode 1).
    pc_truncate_warnings: u32,
    /// Rate-limit counter for missing-PC sentinel warnings (mode 1).
    no_pc_warnings: u32,
    /// Accumulated encoded bytes waiting to be packed into packets.
    pub(super) byte_buffer: Vec<u8>,
    /// Cycle of the token being written: the cycle in which silicon writes it, which a packet
    /// completed by that token is timed from. Set by every writer before it pushes bytes.
    token_cycle: u64,
    /// Latest cycle the unit has been told about (`commit_cycle`), for writes made outside a
    /// commit (`flush`).
    now: u64,
    /// Completed packets held in the output stage: `(cycle the first word may be handed to the
    /// stream, the 8 words)`. Packets leave in order, so the ready cycles never decrease.
    staged: VecDeque<(u64, Vec<(u32, bool)>)>,
    /// Syncs already written for the idle stretch after the frame of `sync_base` (a stretch
    /// writes its Syncs as its wraps pass, see `write_due_syncs`).
    syncs_written: u64,
    sync_base: u64,
    /// Individual words ready for emission to the stream switch.
    /// Each entry is (word, tlast). Words are pushed in order: header first,
    /// then 7 data words, with TLAST=true on the last word. This allows the
    /// routing layer to push one word at a time, respecting FIFO backpressure.
    pending_words: VecDeque<(u32, bool)>,

    // -- Tile identity (for packet headers) --
    /// Column of the owning tile.
    col: u8,
    /// Row of the owning tile.
    row: u8,

    /// Whether Control0 has been written (trace unit is configured).
    /// The trace unit only processes events after configuration.
    configured: bool,

    /// Cycle at which `start_event` was observed, if a state transition
    /// to `Running` is pending.
    ///
    /// Real HW's trace controller has a 1-cycle pipeline delay on the
    /// `Idle → Running` transition: when start_event arrives in cycle S,
    /// recording does NOT begin until cycle S+1. Our model originally
    /// transitioned state immediately, which recorded one extra frame at the
    /// kernel's loop entry compared to HW.
    /// See `xdna-emu-priv: research/coverage/trace-start-stop-latency-gap.md` (2026-05-04).
    armed_start_cycle: Option<u64>,
}

/// First byte of the end-of-stream token: the last token of every tile's stream on silicon
/// (0xDC in 788 of 788, 785 of 785 and 784 of 784 tokens over three captures). The vendor
/// name of the opcode is not known to us; it is called the end token here.
pub const END_TOKEN_OPCODE: u8 = 0xDC;

/// Length of the end token in bytes: the opcode and a 3-byte big-endian count field.
pub const END_TOKEN_LEN: usize = 4;

/// Width of the end token's count field in bits: the low 2 bits of byte 1 and bytes 2 and 3
/// (byte 1 is 0..=3 in every silicon token), the same width as a frame's cycles field.
pub const END_TOKEN_COUNT_BITS: u32 = 18;

/// Bytes of trace data in one packet: seven 32-bit payload words.
const PACKET_PAYLOAD_BYTES: usize = 28;

/// Largest count one Repeat1 token holds (10-bit field); a run longer than this is chunks of it.
const REPEAT1_MAX: u64 = (1 << 10) - 1;

/// Cycles between the cycle an event frame is sampled and the cycle its token is written: the
/// trace unit's frame register. Structural, not tunable. Silicon: a shim trace packet completed
/// by a single or multiple frame reaches the shim S2MM 11 cycles after the frame's cycle (48 of
/// 48), the same as a packet completed by a saturated Repeat1 after the 1023rd repeat (149 of
/// 149), which is written in the cycle of the next identical frame (R1 below); with the packet
/// emit latency and the 2-cycle stream path that is only consistent if the frame token is
/// written one cycle after its frame.
const FRAME_TOKEN_LAG: u64 = 1;

/// Cycles the Skip fill in front of a multi-byte token that would straddle a payload word is
/// written before the token itself. Silicon (shim trace packets, three captures of every traced
/// bridge test): a packet finished by such a fill reaches the shim S2MM one cycle sooner than
/// one finished by the token's own last byte would, 10 cycles after the cycle the token covers up
/// to against 11 (Multiple0 frames, saturated Repeat1(1023), run-ending Repeat1 alike; about 400
/// packets per capture). Structural, not tunable; why the fill leads (the token's size known a
/// cycle before its bytes are written) is INFERRED.
const PAD_LEAD: u64 = 1;

/// Cycles a completed packet waits in the output stage (`xdna-archspec`, measured on the shim).
const PACKET_EMIT_CYCLES: u64 = xdna_archspec::aie2::timing::STREAM_TRACE_PACKET_EMIT_CYCLES as u64;

/// Idle cycles in a mode-0 frame's cycles field: 18 bits.
const CYCLES_FIELD_RANGE: u64 = 1 << 18;

/// Split `idle` cycles between two frames into the Sync tokens that precede the second and
/// its cycles field. Each Sync is one wrap of the field (2^18 cycles); silicon (quiet traces,
/// `tools/gen_lock_pulse_probe.py` quiet_p*, idle 262142..1000000) writes `idle mod 2^18` in
/// the field and one Sync per wrap, except that the wrap landing in the very cycle of the
/// frame is lost: idle = 2^18 is no Sync and a field of 0, idle = 2 * 2^18 one Sync and 0.
fn split_idle(idle: u64) -> (u64, u64) {
    (idle.saturating_sub(1) / CYCLES_FIELD_RANGE, idle % CYCLES_FIELD_RANGE)
}

impl TraceUnit {
    /// Create a new trace unit for the given tile location.
    pub fn new(col: u8, row: u8) -> Self {
        Self {
            mode: TraceMode::EventTime,
            start_event: 0,
            stop_event: 0,
            event_slots: [0; 8],
            packet_type: 0,
            packet_id: 0,
            state: TraceState::Idle,
            timer: 0,
            origin_offset: 0,
            last_event_cycle: 0,
            pending_cycle: 0,
            pending_slot_mask: 0,
            held_mask: 0,
            level_signals: 0,
            frame_held: 0,
            last_frame: None,
            repeat_pending: 0,
            level_dirty: false,
            pending_pc: 0,
            pc_truncate_warnings: 0,
            no_pc_warnings: 0,
            byte_buffer: Vec::with_capacity(64),
            token_cycle: 0,
            now: 0,
            staged: VecDeque::new(),
            syncs_written: 0,
            sync_base: u64::MAX,
            pending_words: VecDeque::new(),
            col,
            row,
            configured: false,
            armed_start_cycle: None,
        }
    }

    /// Reset all state to constructor defaults, preserving only col/row.
    ///
    /// Called from `array.reset()` on submit_cmd / hw_context teardown so a
    /// new run sees a trace unit indistinguishable from a freshly created
    /// one. Without this, when the post-flush drain hits its iteration cap
    /// with packets still in flight, orphaned payload words remain in
    /// `pending_words` and leak into the next batch's fresh stream switch,
    /// where they get misinterpreted as packet headers (with garbage
    /// pkt_id) and trigger a fatal "no packet route" error.
    pub fn reset(&mut self) {
        *self = Self::new(self.col, self.row);
    }

    /// Set the broadcast-propagation origin offset (SP-2), added to the Start
    /// frame's absolute timestamp by `encode_start`. Called by the broadcast
    /// flood with the tile timer's reset value (`max_delay - module_delay`).
    /// Persists across Trace_Control0 rewrites (it is broadcast-network config,
    /// not trace config); cleared by `reset`.
    pub(crate) fn set_origin_offset(&mut self, offset: u64) {
        self.origin_offset = offset;
    }

    /// Read the current origin offset. Test-only accessor.
    #[cfg(test)]
    pub(crate) fn origin_offset(&self) -> u64 {
        self.origin_offset
    }

    // -- Test helpers (pub(crate) for trace_unit::tests and tile::tests) --

    /// True only when this trace unit is configured as a core-module
    /// packet type and may legitimately enter EventPc mode.
    ///
    /// Per regdb (aie_registers_aie2.json), only core's Trace_Control0
    /// has a Mode bitfield; memmod, memtile, and shim trace units don't
    /// have the field, so setting EventPc on them would be a HW-impossible
    /// state. Private: only `apply_mode` consumes this; exposing it would
    /// leak a public API surface with no production caller.
    fn mode_supports_pc(&self) -> bool {
        self.packet_type == 0
    }

    /// Apply a new mode with a config-time guard: EventPc is only valid on
    /// core trace units (packet_type == 0). Non-core units that attempt to
    /// enter EventPc mode are clamped to EventTime with a logged error.
    fn apply_mode(&mut self, new_mode: TraceMode) {
        if matches!(new_mode, TraceMode::Execution) {
            warn_mode2_not_modeled();
        }
        if matches!(new_mode, TraceMode::EventPc) && !self.mode_supports_pc() {
            log::error!(
                "TraceUnit ({},{}): EventPc mode requested on non-core \
                 packet_type={} (regdb: no Mode bitfield on this trace unit); \
                 clamping to EventTime",
                self.col,
                self.row,
                self.packet_type
            );
            self.mode = TraceMode::EventTime;
        } else {
            self.mode = new_mode;
        }
    }

    /// Return the current operating mode.
    #[cfg(test)]
    pub(crate) fn mode(&self) -> TraceMode {
        self.mode
    }

    /// Set the operating mode (test helper; routes through `apply_mode` guard).
    #[cfg(test)]
    pub(crate) fn set_mode(&mut self, mode: TraceMode) {
        self.apply_mode(mode);
    }

    /// Set the packet type (0=core, 1=memmod, 2=shim/PL, 3=memtile).
    /// Test helper -- the real path comes through `write_register(0x04, ...)`.
    #[cfg(test)]
    pub(crate) fn set_packet_type(&mut self, pkt_type: u8) {
        self.packet_type = pkt_type;
    }

    /// Map hw_event_id into slot `slot_idx` (0-7).
    /// Test helper -- the real path is `write_register(0x10/0x14, ...)`.
    #[cfg(test)]
    pub(crate) fn set_event_slot(&mut self, slot_idx: usize, hw_event_id: u8) {
        assert!(slot_idx < 8, "slot index out of range");
        self.event_slots[slot_idx] = hw_event_id;
    }

    /// Set the start event ID.
    /// Test helper -- the real path is `write_register(0x00, ...)`.
    #[cfg(test)]
    pub(crate) fn set_start_event(&mut self, hw_event_id: u8) {
        self.start_event = hw_event_id;
        self.configured = true;
    }

    /// Read a trace register (offset relative to the trace register block).
    ///
    /// Offsets:
    /// - 0x00: Trace_Control0
    /// - 0x04: Trace_Control1
    /// - 0x08: Trace_Status (state[9:8], mode[2:0])
    /// - 0x10: Trace_Event0
    /// - 0x14: Trace_Event1
    pub fn read_register(&self, offset: u32) -> u32 {
        match offset {
            0x00 => {
                // Trace_Control0: mode[1:0], start_event[23:16], stop_event[31:24]
                (self.mode as u32) | ((self.start_event as u32) << 16) | ((self.stop_event as u32) << 24)
            }
            0x04 => {
                // Trace_Control1: packet_type[14:12], packet_id[4:0]
                ((self.packet_type as u32) << 12) | (self.packet_id as u32)
            }
            0x08 => {
                // Trace_Status: state[9:8], mode[2:0]
                // Per aie-rt xaie_trace.c: XAie_TraceGetState reads STATE,
                // XAie_TraceGetMode reads MODE from this register.
                let state_bits: u32 = match self.state {
                    TraceState::Idle => 0,
                    TraceState::Running => 1,
                    TraceState::Stopped => 2,
                };
                (state_bits << 8) | (self.mode as u32)
            }
            0x10 => {
                // Trace_Event0: evt3[31:24], evt2[23:16], evt1[15:8], evt0[7:0]
                (self.event_slots[0] as u32)
                    | ((self.event_slots[1] as u32) << 8)
                    | ((self.event_slots[2] as u32) << 16)
                    | ((self.event_slots[3] as u32) << 24)
            }
            0x14 => {
                // Trace_Event1: evt7[31:24], evt6[23:16], evt5[15:8], evt4[7:0]
                (self.event_slots[4] as u32)
                    | ((self.event_slots[5] as u32) << 8)
                    | ((self.event_slots[6] as u32) << 16)
                    | ((self.event_slots[7] as u32) << 24)
            }
            _ => 0,
        }
    }

    /// Write a trace register (offset relative to the trace register block).
    ///
    /// Offsets:
    /// - 0x00: Trace_Control0
    /// - 0x04: Trace_Control1
    /// - 0x10: Trace_Event0
    /// - 0x14: Trace_Event1
    pub fn write_register(&mut self, offset: u32, value: u32) {
        match offset {
            0x00 => {
                // Trace_Control0: mode[1:0], start_event[23:16], stop_event[31:24]
                // AM025 claims 7-bit fields [22:16] and [30:24], but mlir-aie
                // uses the full byte (MemTile events go up to 160). Use 8 bits
                // to match real hardware behavior.
                let new_mode = TraceMode::from_u32(value);
                self.apply_mode(new_mode);
                self.start_event = ((value >> 16) & 0xFF) as u8;
                self.stop_event = ((value >> 24) & 0xFF) as u8;
                self.configured = true;

                // Programming Trace_Control0 starts a fresh trace session. On
                // real HW, writing the configuration register naturally moves
                // the trace unit to a clean Idle state -- no sticky Stopped
                // status carries forward across reconfigurations. Without this
                // reset, batch-stdin mode (where Trace_Control0 is rewritten
                // at the start of each batch's insts.bin) would only record
                // the first batch: state would latch in Stopped after the
                // first stop_event and no subsequent start_event could
                // re-arm it. Clear the per-session bookkeeping (state,
                // buffers) so the next start_event begins recording cleanly.
                self.state = TraceState::Idle;
                self.byte_buffer.clear();
                self.last_frame = None;
                self.repeat_pending = 0;
                self.pending_words.clear();
                self.pending_slot_mask = 0;
                self.pending_pc = 0;
                self.pending_cycle = 0;
                self.armed_start_cycle = None;

                // Trace unit waits in Idle state until its start_event fires.
                // The CDO sequence configures broadcast channels, then writes
                // Event_Generate to fire USER_EVENT -> BROADCAST_N -> trace
                // start. The tile's write_register() handles Event_Generate
                // and propagates broadcast events to all tiles in the column,
                // which triggers notify_event() on each trace unit.

                log::debug!(
                    "TraceUnit ({},{}) Control0: mode={:?} start={} stop={} -> {:?}",
                    self.col,
                    self.row,
                    self.mode,
                    self.start_event,
                    self.stop_event,
                    self.state
                );
            }
            0x04 => {
                // Trace_Control1: packet_type[14:12], packet_id[4:0]
                self.packet_type = ((value >> 12) & 0x7) as u8;
                self.packet_id = (value & 0x1F) as u8;
                log::debug!(
                    "TraceUnit ({},{}) Control1: pkt_type={} pkt_id={}",
                    self.col,
                    self.row,
                    self.packet_type,
                    self.packet_id
                );
            }
            0x10 => {
                // Trace_Event0: evt3[31:24], evt2[23:16], evt1[15:8], evt0[7:0]
                self.event_slots[0] = (value & 0xFF) as u8;
                self.event_slots[1] = ((value >> 8) & 0xFF) as u8;
                self.event_slots[2] = ((value >> 16) & 0xFF) as u8;
                self.event_slots[3] = ((value >> 24) & 0xFF) as u8;
                log::debug!(
                    "TraceUnit ({},{}) Event0: slots[0-3]={:?}",
                    self.col,
                    self.row,
                    &self.event_slots[0..4]
                );
            }
            0x14 => {
                // Trace_Event1: evt7[31:24], evt6[23:16], evt5[15:8], evt4[7:0]
                self.event_slots[4] = (value & 0xFF) as u8;
                self.event_slots[5] = ((value >> 8) & 0xFF) as u8;
                self.event_slots[6] = ((value >> 16) & 0xFF) as u8;
                self.event_slots[7] = ((value >> 24) & 0xFF) as u8;
                log::debug!(
                    "TraceUnit ({},{}) Event1: slots[4-7]={:?}",
                    self.col,
                    self.row,
                    &self.event_slots[4..8]
                );
            }
            _ => {
                log::debug!("TraceUnit ({},{}) unknown register offset 0x{:X}", self.col, self.row, offset);
            }
        }
    }

    /// Notify the trace unit of a hardware event at the given cycle.
    ///
    /// `pc` is the program counter at the time of the event, used only
    /// when the trace unit is in EventPc mode (mode 1). Mode 0 ignores it.
    /// Pass `None` when the PC is not known; mode 1 will encode a sentinel
    /// pc=0 and rate-limit-warn.
    ///
    /// If the event matches a configured slot, its bit is set in the
    /// pending cycle mask but not encoded immediately. Bytes are emitted
    /// at cycle boundaries by `commit_cycle()` (or lazily when a new cycle
    /// arrives), which matches HW's "one frame per cycle" behavior.
    ///
    /// Start/stop events control the tracing state machine.
    pub fn notify_event(&mut self, hw_event_id: u8, cycle: u64, pc: Option<u32>) {
        if !self.configured {
            return;
        }

        // If we have a pending cycle frame (a pulse or a deferred level change)
        // and the event is for a newer cycle, commit the old frame before
        // accumulating into the new one.
        if cycle != self.pending_cycle && (self.pending_slot_mask != 0 || self.level_dirty) {
            self.commit_pending_frame();
        }

        // Promote a previously-armed start to active Running once the cycle
        // counter has advanced past the cycle in which start_event arrived.
        // This models HW's 1-cycle pipelined Idle→Running transition: events
        // that arrive in the same cycle as start_event are NOT recorded, but
        // events from the next cycle onward are. Without this latency, EMU
        // captured an extra New_PC at the kernel's loop-entry address that
        // HW never sees — see xdna-emu-priv: research/coverage/trace-start-stop-latency-gap.md.
        if let Some(arm_cycle) = self.armed_start_cycle {
            if self.state == TraceState::Idle && cycle > arm_cycle {
                self.activate_armed_start(cycle);
            }
        }

        // Detect start/stop events. Start emits the Start marker
        // immediately (so the byte stream's Start frame is at the
        // beginning, matching HW), but the recording window itself is
        // *armed* — only events from the next cycle onward are captured.
        if self.state == TraceState::Idle && hw_event_id == self.start_event {
            if self.armed_start_cycle.is_none() {
                self.armed_start_cycle = Some(cycle);
                // Emit the Start marker now. State stays Idle until
                // cycle advances past `cycle` (HW's pipelined start).
                // last_event_cycle bookkeeping is also updated so that
                // mode-0 delta encoding sees a consistent baseline; no
                // events between now and the activation cycle will
                // accumulate (state is Idle), so this is safe.
                self.timer = cycle;
                self.last_event_cycle = cycle;
                self.pending_cycle = cycle;
                self.pending_slot_mask = 0;
                // Mode 2 is not modeled: it emits no frames, Start included.
                if self.mode != TraceMode::Execution {
                    self.encode_start(cycle);
                }
                log::debug!(
                    "TraceUnit ({},{}) start armed: cycle={} hw_event={} mode={:?} pc={:?}",
                    self.col,
                    self.row,
                    cycle,
                    hw_event_id,
                    self.mode,
                    pc
                );
            }
            return;
        }

        if self.state == TraceState::Running && hw_event_id == self.stop_event {
            self.state = TraceState::Stopped;
            log::debug!("TraceUnit ({},{}) stopped at cycle {}", self.col, self.row, cycle);
            // Close the stream with the end token and emit the final packet
            self.end_stream(cycle);
            return;
        }

        // Only record events while running
        if self.state != TraceState::Running {
            return;
        }

        // Find matching slot (0-7) for this hardware event ID
        let slot = match self.event_slots.iter().position(|&s| s == hw_event_id) {
            Some(idx) => idx as u8,
            None => return, // Event not in any slot
        };

        // Accumulate into the pending-cycle mask.
        self.pending_cycle = cycle;
        self.pending_slot_mask |= 1 << slot;

        // PC tracking for mode 1: record the PC for this pending frame.
        // When multiple slots fire in the same cycle, we use the last PC
        // seen (hardware records one PC per EventPC frame regardless of mask).
        if matches!(self.mode, TraceMode::EventPc) {
            match pc {
                Some(p) => self.pending_pc = p,
                None => {
                    // Last-seen-wins: if a Some(pc) call earlier in this same
                    // cycle had recorded a real PC, this None call overwrites
                    // it with the sentinel. HW records one PC per frame
                    // regardless of how many slots coalesce; we mirror that
                    // by letting the most recent notify win, including the
                    // sentinel.
                    if self.no_pc_warnings < 4 {
                        log::warn!(
                            "TraceUnit ({},{}): EventPc mode received event \
                             hw_id={} with no PC; encoding sentinel pc=0",
                            self.col,
                            self.row,
                            hw_event_id
                        );
                        self.no_pc_warnings += 1;
                    }
                    self.pending_pc = 0;
                }
            }
        }
    }

    /// Assert (`active=true`) or deassert (`active=false`) a LEVEL trace event.
    ///
    /// Unlike `notify_event` (a one-cycle pulse), a level's slot bit persists
    /// in `held_mask` across cycles until deasserted, so the asserted snapshot
    /// (`held_mask | pending_slot_mask`) includes it in every frame between
    /// assert and deassert -- the mode-0 decoder then renders one B..E span of
    /// the real duration instead of one span per cycle.
    ///
    /// A frame is committed at the rising edge (assert). The falling edge is
    /// carried by the next frame whose mask drops the bit -- typically the
    /// event that ends the condition (e.g. the lock acquire that ends a stall),
    /// which fires in the same cycle as the deassert. This matches how real HW
    /// closes a level span (it emits no synthetic empty frame). If a level
    /// deasserts with nothing else asserted and no coincident event, the span
    /// closes at the next frame / end-of-segment -- acceptable, and the same
    /// behavior HW exhibits.
    ///
    /// Whether the level event `hw_event_id` is asserted now (`set_event_level`), whether or
    /// not this unit is configured to trace it.
    pub fn level_asserted(&self, hw_event_id: u8) -> bool {
        hw_event_id < 128 && self.level_signals & (1u128 << hw_event_id) != 0
    }

    /// Callers classify level vs pulse via the archspec `is_level_event`
    /// authority and route accordingly (levels here, pulses to `notify_event`).
    pub fn set_event_level(&mut self, hw_event_id: u8, cycle: u64, active: bool) {
        if hw_event_id < 128 {
            let bit = 1u128 << hw_event_id;
            self.level_signals = if active {
                self.level_signals | bit
            } else {
                self.level_signals & !bit
            };
        }
        if !self.configured {
            return;
        }
        // Mirror notify_event's deferred-start promotion so a level asserted
        // as the first post-start event isn't dropped.
        if let Some(arm_cycle) = self.armed_start_cycle {
            if self.state == TraceState::Idle && cycle > arm_cycle {
                self.activate_armed_start(cycle);
            }
        }
        if self.state != TraceState::Running {
            return;
        }
        let slot = match self.event_slots.iter().position(|&s| s == hw_event_id) {
            Some(idx) => idx as u8,
            None => return, // Event not in any slot
        };
        let bit = 1u8 << slot;
        let new_held = if active {
            self.held_mask | bit
        } else {
            self.held_mask & !bit
        };
        if new_held == self.held_mask {
            return; // No edge -- already in the requested state.
        }
        // Flush the *previous* cycle's pending frame (pulses and/or coalesced
        // level changes) before accumulating into this cycle. A pulse or level
        // edge in the *same* cycle (e.g. the acquire that ends a stall, or two
        // ports toggling together) folds into one frame -- AM020's
        // one-frame-per-cycle rule.
        if cycle != self.pending_cycle && (self.pending_slot_mask != 0 || self.level_dirty) {
            self.commit_pending_frame();
        }
        self.held_mask = new_held;
        self.pending_cycle = cycle;
        // Defer: mark the cycle dirty rather than committing now, so further
        // same-cycle level edges coalesce into this frame. commit_cycle (Phase
        // 3f) emits the single snapshot at cycle end; the next-cycle edge above
        // is the fallback when commit_cycle is not driven (e.g. unit tests).
        self.level_dirty = true;
    }

    /// True iff the trace unit is currently running.
    pub fn is_running(&self) -> bool {
        self.state == TraceState::Running
    }

    /// Commit any accumulated slot activity for cycles <= `cycle`.
    ///
    /// Called by the coordinator at the end of every cycle in which one or
    /// more trace events may have fired. Writes exactly one frame (Single
    /// or Multiple encoding) to the byte buffer for each cycle that had
    /// any pending events, matching the HW "one frame per cycle" rule.
    pub fn commit_cycle(&mut self, cycle: u64) {
        self.now = self.now.max(cycle);
        self.release_staged(cycle);
        if self.state != TraceState::Running {
            return;
        }
        // Commit when a pulse fired OR a level edge changed `held_mask` this
        // cycle (deferred for one-frame-per-cycle coalescing).
        if self.pending_slot_mask == 0 && !self.level_dirty {
            // Nothing new this cycle, but a held level is still asserted in it: account the
            // cycle now so a Repeat1 that saturates is written in its own cycle, not when the
            // hold ends.
            self.extend_held_run(cycle);
            self.write_due_syncs(cycle);
            return;
        }
        if self.pending_cycle > cycle {
            return;
        }
        self.commit_pending_frame();
    }

    /// Account the cycles after the last commit, up to and including `cycle`, to the held
    /// snapshot of that commit (silicon writes a frame in every cycle a level is asserted).
    /// The level is unchanged in them: a change would have marked the cycle dirty and been
    /// committed instead. Writing them as they pass is the same run `commit_pending_frame`
    /// writes for the cycles between two commits, so the byte stream is unchanged.
    fn extend_held_run(&mut self, cycle: u64) {
        if self.frame_held == 0 || cycle <= self.last_event_cycle {
            return;
        }
        let held_cycles = cycle - self.last_event_cycle;
        self.push_frame_run(self.frame_held, 0, held_cycles, self.last_event_cycle + 1);
        self.last_event_cycle = cycle;
    }

    /// Advance the timer. Called each cycle to keep the internal clock in sync.
    pub fn tick(&mut self, cycle: u64) {
        if self.state == TraceState::Running {
            self.timer = cycle;
        }
    }

    /// Pop one complete trace packet (8 x u32 words).
    ///
    /// Returns `None` if no packets are ready. Consumes 8 words from the
    /// pending queue. Callers that need backpressure support should use
    /// `pop_word()` instead.
    pub fn pop_packet(&mut self) -> Option<[u32; 8]> {
        if self.pending_words.len() < 8 {
            return None;
        }
        let mut packet = [0u32; 8];
        for p in &mut packet {
            *p = self.pending_words.pop_front().unwrap().0;
        }
        Some(packet)
    }

    /// Pop a single word with its TLAST flag.
    ///
    /// Returns `None` if no words are pending. The caller should push the
    /// word to the stream switch slave port, checking `can_accept()` first
    /// to respect FIFO backpressure.
    pub fn pop_word(&mut self) -> Option<(u32, bool)> {
        self.pending_words.pop_front()
    }

    /// Queue words for emission as if a packet had been built (test set-up).
    #[cfg(test)]
    pub(crate) fn queue_words(&mut self, words: &[(u32, bool)]) {
        self.pending_words.extend(words.iter().copied());
    }

    /// Check if there are pending words to emit.
    pub fn has_pending_words(&self) -> bool {
        !self.pending_words.is_empty()
    }

    /// Check if there are pending packets to emit (8+ words queued).
    pub fn has_pending_packets(&self) -> bool {
        self.pending_words.len() >= 8
    }

    /// Check if the trace unit is configured (mode != Off).
    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// Return the number of encoded bytes currently buffered.
    ///
    /// Bytes accumulate as events are committed and are consumed when packed
    /// into 8-word packets. A non-zero value means at least one trace frame
    /// has been encoded since the last flush. Crate-internal accessor used
    /// by integration tests that verify event routing without inspecting
    /// packet content; not part of the external API.
    #[cfg(test)]
    pub(crate) fn encoded_bytes_len(&self) -> usize {
        self.byte_buffer.len()
    }

    /// Crate-internal read access to the encoded byte buffer for tests that
    /// need to decode the exact frame layout (e.g., verifying same-cycle
    /// events coalesce into one Multiple frame). Not part of the external API.
    #[cfg(test)]
    pub(crate) fn encoded_bytes(&self) -> &[u8] {
        &self.byte_buffer
    }

    /// Close the stream at the stop event of `stop_cycle`: bring the open frame, the held
    /// level and the pending Repeat up to the last traced cycle, write the end token, and
    /// emit the final packet.
    ///
    /// The token's count is the idle cycles between the last frame (a held level counts as a
    /// frame in every cycle it is asserted, Repeats included) and the stop, with the same
    /// convention as a frame's cycles field: the stop is the cycle after the last traced
    /// cycle, `stop_cycle - 1`, so a level held through that cycle gives 0, and a frame in
    /// cycle `L` gives `stop_cycle - L - 1`. INFERRED: silicon fixes the count only up to a
    /// common offset (the stop is the same instant on every tile, so tiles agree whatever
    /// the offset is) and no capture pins the offset; this is the convention under which a
    /// held level gives 0, which silicon shows (shim 166 of 216, core 80 of 264 end in 0).
    /// Only mode 0 is measured, so only mode 0 writes the token.
    fn end_stream(&mut self, stop_cycle: u64) {
        if self.pending_slot_mask != 0 || self.level_dirty {
            self.commit_pending_frame();
        }
        if self.mode == TraceMode::EventTime {
            self.extend_held_run(stop_cycle.saturating_sub(1));
            self.flush_repeats();
            self.write_end_token(stop_cycle);
        }
        self.flush();
    }

    /// Append the end token for a stop in `stop_cycle`; see [`Self::end_stream`] for the count.
    ///
    /// Idle of 2^18 cycles or more is Sync tokens first (one per wrap, a Repeat for more,
    /// silicon: a quiet tile's `Start Sync Rep0 DC` with the Syncs and the count adding up to
    /// the one start-to-stop time every tile of the test shows), the count is the remainder.
    /// The token starts on a 4-byte boundary, Skip before it.
    ///
    /// When no whole word of the packet being filled is free (or the data filled the previous
    /// packet exactly), that packet goes out with Skip fill and the token opens a packet of its
    /// own. Silicon, three captures of the bridge suite (2308 streams): the token shares a
    /// packet only after at most 24 data bytes, and has a packet of its own after 25 to 28 (153
    /// streams). The 75 streams without a token all needed such a packet, and each is the only
    /// one in its channel: the channel's last, odd packet, which the shim's 64-byte bursts never
    /// write while the trace BD runs. The token itself is always emitted.
    fn write_end_token(&mut self, stop_cycle: u64) {
        let idle = stop_cycle.saturating_sub(1).saturating_sub(self.last_event_cycle);
        let count_range = 1u64 << END_TOKEN_COUNT_BITS;
        // Syncs whose wrap came before the stop are already written (`write_due_syncs`); the
        // rest go in with the token.
        self.push_syncs(idle / count_range, stop_cycle);
        self.try_emit_packet();
        let count = idle % count_range;
        // An empty buffer after the Start marker is a packet the data filled exactly; the token
        // then starts the next packet, as it does when the partial one has no whole word left.
        if self.byte_buffer.len().next_multiple_of(4) + END_TOKEN_LEN > PACKET_PAYLOAD_BYTES {
            self.emit_packet_from_buffer();
        }
        let start = self.byte_buffer.len().next_multiple_of(4);
        self.byte_buffer.resize(start, 0xFE);
        self.byte_buffer.push(END_TOKEN_OPCODE);
        self.byte_buffer.push((count >> 16) as u8);
        self.byte_buffer.push(((count >> 8) & 0xFF) as u8);
        self.byte_buffer.push((count & 0xFF) as u8);
    }

    /// Flush any remaining bytes as a padded final packet.
    ///
    /// Commits any pending same-cycle accumulation first so its frame lands
    /// in the byte buffer before padding is applied.
    pub fn flush(&mut self) {
        // Commit a trailing pulse and/or deferred level change before padding.
        if self.pending_slot_mask != 0 || self.level_dirty {
            self.commit_pending_frame();
        }
        // Repeats still owed to the last frame belong before the padding.
        self.token_cycle = self.now.max(self.last_event_cycle);
        self.flush_repeats();

        if self.byte_buffer.is_empty() {
            self.release_all_staged();
            return;
        }

        log::trace!(
            "TraceUnit ({},{}) flush: {} bytes -> padded packet (packets so far: {})",
            self.col,
            self.row,
            self.byte_buffer.len(),
            self.pending_words.len() / 8
        );

        // Pad to 28 bytes with 0xFE
        while self.byte_buffer.len() < 28 {
            self.byte_buffer.push(0xFE);
        }

        self.emit_packet_from_buffer();

        self.release_all_staged();
    }

    /// The trace is over: nothing is left to wait for.
    fn release_all_staged(&mut self) {
        for (_, words) in self.staged.drain(..) {
            self.pending_words.extend(words);
        }
    }

    /// Hand the staged packets whose ready cycle has come to the stream, in order.
    fn release_staged(&mut self, cycle: u64) {
        while self.staged.front().is_some_and(|(ready, _)| *ready <= cycle) {
            let (_, words) = self.staged.pop_front().expect("front checked");
            self.pending_words.extend(words);
        }
    }

    // -- Internal encoding methods --

    /// Commit the pending slot mask for `pending_cycle` as one HW-accurate
    /// trace frame.
    ///
    /// Mode 0 (EventTime):
    ///   - popcount == 1: Single0/1/2 (1/2/3 bytes)
    ///   - popcount >= 2: Multiple0/1/2 (2/3/4 bytes)
    ///
    /// Mode 1 (EventPc):
    ///   - always 4-byte EventPC frame: 8-bit mask + 14-bit PC
    ///   - cycle deltas are NOT emitted in mode 1
    ///
    /// This matches AM020/AM025 behavior and the mode1.py decoder.
    fn commit_pending_frame(&mut self) {
        // The frame carries the full asserted snapshot: held levels OR'd with
        // this cycle's pulses. Pulses are consumed (cleared) after; held bits
        // persist in `held_mask` until deasserted.
        let active = self.held_mask | self.pending_slot_mask;
        self.pending_slot_mask = 0;
        // This commit flushes any deferred level change for `pending_cycle`.
        self.level_dirty = false;

        match self.mode {
            TraceMode::EventTime => {
                // Silicon writes one frame for every cycle in which an event is asserted
                // (held levels included) and run-length compresses identical consecutive
                // frames into the frame plus Repeat tokens. A frame's cycles field is the
                // number of idle cycles since the previous frame (its own cycle is the
                // decoder's implicit +1), so a frame in the very next cycle has 0. Levels
                // only change at commits, so the cycles between two commits repeat the
                // held snapshot of the earlier one; they are written here as one run.
                let t = self.pending_cycle;
                if self.frame_held != 0 {
                    let between = t.saturating_sub(self.last_event_cycle + 1);
                    self.push_frame_run(self.frame_held, 0, between, self.last_event_cycle + 1);
                    self.last_event_cycle = self.last_event_cycle.max(t.saturating_sub(1));
                }
                if active != 0 {
                    let idle = t.saturating_sub(self.last_event_cycle + 1);
                    let (syncs, field) = split_idle(idle);
                    self.push_syncs(syncs, t);
                    self.push_frame_run(active, field, 1, t);
                    self.last_event_cycle = t;
                }
                // A level that dropped with nothing else asserted writes no frame: the
                // decoder closes it at the next frame, as silicon does.
                self.frame_held = self.held_mask;
            }
            TraceMode::EventPc => {
                // EventPc carries a PC per frame; include held levels in the
                // mask so they are not dropped mid-span.
                if active == 0 {
                    return;
                }
                let pc_full = self.pending_pc;
                let pc14 = (pc_full & 0x3FFF) as u16;
                if pc_full > 0x3FFF && self.pc_truncate_warnings < 4 {
                    log::warn!(
                        "TraceUnit ({},{}): PC 0x{:X} truncated to 14 bits (0x{:X})",
                        self.col,
                        self.row,
                        pc_full,
                        pc14
                    );
                    self.pc_truncate_warnings += 1;
                }
                self.token_cycle = self.pending_cycle + FRAME_TOKEN_LAG;
                self.encode_event_pc(active, pc14);
            }
            TraceMode::Execution => {
                // Mode 2 (INST_EXEC) is not modeled: nothing is emitted.
            }
            TraceMode::Reserved => {
                // mode 3 not defined per xaie_trace.h; ignore.
            }
        }
        self.try_emit_packet();
    }

    /// Encode a 4-byte EventPC frame: 8-bit event mask + 14-bit PC.
    ///
    /// Layout (MSB-first), per tools/trace_decoder/modes/mode1.py:
    ///   byte0 = 0b1100_0100 | (mask >> 6)   (top 6 bits opcode = 0x31; low 2 = mask[7:6])
    ///   byte1 = (mask & 0x3F) << 2           (mask[5:0] + 2 reserved bits = 0)
    ///   byte2 = (pc >> 8) & 0x3F             (2 reserved bits = 0 + PC[13:8])
    ///   byte3 = pc & 0xFF                    (PC[7:0])
    ///
    /// The decoder checks `(b & 0b11111100) == 0b11000100`, then:
    ///   mask = ((b & 0b11) << 6) | (b1 >> 2)
    ///   pc   = ((b2 & 0b00111111) << 8) | b3
    fn encode_event_pc(&mut self, mask: u8, pc: u16) {
        debug_assert!(pc < (1 << 14), "PC {} exceeds 14-bit range", pc);
        let byte0 = 0b1100_0100u8 | ((mask >> 6) & 0b11);
        let byte1 = (mask & 0b0011_1111) << 2;
        let byte2 = ((pc >> 8) as u8) & 0b0011_1111;
        let byte3 = (pc & 0xFF) as u8;
        self.byte_buffer.push(byte0);
        self.byte_buffer.push(byte1);
        self.byte_buffer.push(byte2);
        self.byte_buffer.push(byte3);
    }

    /// Emit one mode-0 event frame for the asserted snapshot `active` with the
    /// given `cycles` delta: a Single0/1/2 when exactly one slot is set, a
    /// Multiple0/1/2 otherwise. Shared by the commit paths.
    fn emit_event_frame(&mut self, active: u8, cycles: u64) {
        debug_assert!(active != 0, "emit_event_frame called with empty mask");
        if active.count_ones() == 1 {
            self.encode_single(active.trailing_zeros() as u8, cycles);
        } else {
            self.encode_multiple(active, cycles);
        }
    }

    /// Append one mode-0 opcode. Silicon never lets a multi-byte opcode straddle a 32-bit
    /// word of the packet payload: it fills the rest of the word with Skip (0xFE) and starts
    /// the opcode in the next one (all 12.8k fills in the silicon corpus are of this kind).
    ///
    /// The fill goes in one cycle before the opcode (`PAD_LEAD`): a packet the fill completes
    /// is timed from `token_cycle - 1`.
    fn push_op(&mut self, op: &[u8]) {
        let used = self.byte_buffer.len() % 4;
        if op.len() > 1 && used + op.len() > 4 {
            self.byte_buffer.extend(std::iter::repeat(0xFE).take(4 - used));
            let token_cycle = self.token_cycle;
            self.token_cycle = token_cycle.saturating_sub(PAD_LEAD);
            self.try_emit_packet();
            self.token_cycle = token_cycle;
        }
        self.byte_buffer.extend_from_slice(op);
        self.try_emit_packet();
    }

    /// Write `count` consecutive identical frames sampled in the cycles `first_cycle..`: the
    /// frame itself, then Repeat tokens for the rest, and fold the run into a previous
    /// identical frame so a periodic pulse is one frame plus a Repeat however often it fires.
    ///
    /// When each token is written (silicon, shim trace packets, `objectfifo_repeat_init_values_repeat`
    /// and five other tests): a pending Repeat is written in the cycle a frame is sampled that
    /// cannot extend the run, a different frame or an identical one when the count already
    /// stands at 1023 (so a saturated Repeat1 is written one cycle after its 1023rd repeat), and
    /// the frame's own token one cycle after that (`FRAME_TOKEN_LAG`).
    fn push_frame_run(&mut self, mask: u8, cycles: u64, count: u64, first_cycle: u64) {
        if count == 0 {
            return;
        }
        let (mut at, mut left) = (first_cycle, count);
        if self.last_frame != Some((mask, cycles)) {
            self.token_cycle = first_cycle;
            self.flush_repeats();
            self.token_cycle = first_cycle + FRAME_TOKEN_LAG;
            self.emit_event_frame(mask, cycles);
            self.last_frame = Some((mask, cycles));
            self.repeat_pending = 0;
            at += 1;
            left -= 1;
        }
        while left > 0 {
            if self.repeat_pending == REPEAT1_MAX {
                self.token_cycle = at;
                self.encode_mode0_repeat1(REPEAT1_MAX as u16);
                self.repeat_pending = 0;
            }
            let take = left.min(REPEAT1_MAX - self.repeat_pending);
            self.repeat_pending += take;
            left -= take;
            at += take;
        }
    }

    /// Syncs already written for the idle stretch since `last_event_cycle`.
    fn syncs_written_in_stretch(&self) -> u64 {
        if self.sync_base == self.last_event_cycle {
            self.syncs_written
        } else {
            0
        }
    }

    /// Write the Syncs whose wrap has come by `cycle` in a mode-0 idle stretch. The k-th Sync
    /// after a frame (or the Start) of cycle `L` is due in `L + k * 2^18 + 2`, the first cycle a
    /// frame would need it (`split_idle`), and is written then whether or not a frame comes.
    /// Silicon (no-data trace probe): a packet whose 28th byte is the Sync of a 2^18 + 3000
    /// cycle stretch reaches the shim S2MM at `L + 2^18 + 14`, about 3000 cycles before the
    /// frame that ends the stretch, and the same when no frame comes before the trace stops:
    /// written in `L + 2^18 + 2`, then the 10-cycle hand-off and the route's 2-cycle wake.
    fn write_due_syncs(&mut self, cycle: u64) {
        if self.state != TraceState::Running || self.mode != TraceMode::EventTime || self.frame_held != 0 {
            return;
        }
        loop {
            let k = self.syncs_written_in_stretch() + 1;
            let due = self.last_event_cycle + k * CYCLES_FIELD_RANGE + 2;
            if due > cycle {
                return;
            }
            self.write_sync(due);
        }
    }

    /// One Sync of the current idle stretch, written in `cycle`: the first is a 0xFF, the rest
    /// a run of it (the Repeat goes in with the next token, a full Repeat1 as it fills, as for
    /// frames). They break a run of identical frames: the frames on either side are never merged.
    fn write_sync(&mut self, cycle: u64) {
        let written = self.syncs_written_in_stretch();
        self.token_cycle = cycle;
        if written == 0 {
            self.flush_repeats();
            self.last_frame = None;
            self.push_op(&[0xFF]);
        } else {
            if self.repeat_pending == REPEAT1_MAX {
                self.encode_mode0_repeat1(REPEAT1_MAX as u16);
                self.repeat_pending = 0;
            }
            self.repeat_pending += 1;
        }
        self.sync_base = self.last_event_cycle;
        self.syncs_written = written + 1;
    }

    /// Bring the Syncs of the current idle stretch up to `n` in `cycle` (the token that ends the
    /// stretch is written then): the ones not yet written as their wraps passed.
    fn push_syncs(&mut self, n: u64, cycle: u64) {
        for _ in self.syncs_written_in_stretch()..n {
            self.write_sync(cycle);
        }
        self.token_cycle = cycle;
        if self.syncs_written_in_stretch() > 0 {
            self.flush_repeats();
        }
    }

    /// Write the Repeat tokens owed to `last_frame` (silicon: 1023 per Repeat1, Repeat0 up to 15)
    /// in `token_cycle`. A run of exactly 1023 repeats that stops with idle cycles after it is
    /// written only here, when the next frame arrives (INFERRED: the one rule for a Repeat that
    /// the run did not outgrow; silicon has no sample of this corner).
    fn flush_repeats(&mut self) {
        let mut n = std::mem::take(&mut self.repeat_pending);
        while n > REPEAT1_MAX {
            self.encode_mode0_repeat1(REPEAT1_MAX as u16);
            n -= REPEAT1_MAX;
        }
        match n {
            0 => {}
            1..=15 => self.encode_mode0_repeat0(n as u8),
            _ => self.encode_mode0_repeat1(n as u16),
        }
    }

    /// Encode a single event with a cycle delta.
    ///
    /// Chooses Single0 (1 byte), Single1 (2 bytes), or Single2 (3 bytes)
    /// based on the magnitude of the delta.
    ///
    /// Bit layouts (from mlir-aie utils/trace/utils.py decode logic):
    ///
    /// Single0: `0b0EEETTTT` (1 byte)
    ///   - bits [6:4] = slot (event), bits [3:0] = delta (0-15)
    ///
    /// Single1: `0b100EEETT TTTTTTTT` (2 bytes)
    ///   - byte0 bits [7:5] = 100, [4:2] = slot, [1:0] = delta_hi
    ///   - byte1 = delta_lo. Total delta = 10 bits (0-1023).
    ///
    /// Single2: `0b101EEETT TTTTTTTT TTTTTTTT` (3 bytes)
    ///   - byte0 bits [7:5] = 101, [4:2] = slot, [1:0] = delta_hi
    ///   - byte1-2 = delta_mid_lo. Total delta = 18 bits (0-262143).
    fn encode_single(&mut self, slot: u8, delta: u64) {
        debug_assert!(slot < 8);

        if delta <= 15 {
            // Single0: 0b0EEETTTT (1 byte)
            let byte = (slot << 4) | (delta as u8 & 0x0F);
            self.push_op(&[byte]);
        } else if delta <= 1023 {
            // Single1: 0b100EEETT TTTTTTTT (2 bytes)
            let d = delta as u16;
            let byte0 = 0x80 | (slot << 2) | ((d >> 8) as u8 & 0x03);
            let byte1 = (d & 0xFF) as u8;
            self.push_op(&[byte0, byte1]);
        } else {
            // Single2: 0b101EEETT TTTTTTTT TTTTTTTT (3 bytes)
            // Clamp to 18 bits (262143)
            let d = delta.min(0x3FFFF) as u32;
            let byte0 = 0xA0 | (slot << 2) | ((d >> 16) as u8 & 0x03);
            let byte1 = ((d >> 8) & 0xFF) as u8;
            let byte2 = (d & 0xFF) as u8;
            self.push_op(&[byte0, byte1, byte2]);
        }
    }

    /// Encode multiple simultaneous events as one Multiple0/1/2 frame.
    ///
    /// Bit layouts match mlir-aie's `convert_to_commands` decoder:
    ///
    /// Multiple0: `0b1100EEEE EEEETTTT` (2 bytes)
    ///   - byte0 bits [7:4] = 0b1100 (discriminator)
    ///   - byte0 bits [3:0] = mask[7:4] (high nibble of slot bitmask)
    ///   - byte1 bits [7:4] = mask[3:0] (low nibble of slot bitmask)
    ///   - byte1 bits [3:0] = delta (4 bits, 0-15)
    ///
    /// Multiple1: `0b110100EE EEEEEETT TTTTTTTT` (3 bytes)
    ///   - byte0 bits [7:2] = 0b110100 (discriminator)
    ///   - byte0 bits [1:0] = mask[7:6]
    ///   - byte1 bits [7:2] = mask[5:0]
    ///   - byte1 bits [1:0] = delta[9:8]
    ///   - byte2        = delta[7:0] (total 10 bits, 0-1023)
    ///
    /// Multiple2: `0b110101EE EEEEEETT TTTTTTTT TTTTTTTT` (4 bytes)
    ///   - byte0 bits [7:2] = 0b110101 (discriminator)
    ///   - byte0 bits [1:0] = mask[7:6]
    ///   - byte1 bits [7:2] = mask[5:0]
    ///   - byte1 bits [1:0] = delta[17:16]
    ///   - byte2        = delta[15:8]
    ///   - byte3        = delta[7:0] (total 18 bits, 0-262143)
    fn encode_multiple(&mut self, mask: u8, delta: u64) {
        debug_assert!(mask.count_ones() >= 2);

        if delta <= 15 {
            // Multiple0 (2 bytes)
            let byte0 = 0xC0 | (mask >> 4);
            let byte1 = ((mask & 0x0F) << 4) | (delta as u8 & 0x0F);
            self.push_op(&[byte0, byte1]);
        } else if delta <= 1023 {
            // Multiple1 (3 bytes)
            let d = delta as u16;
            let byte0 = 0xD0 | (mask >> 6);
            let byte1 = ((mask & 0x3F) << 2) | ((d >> 8) as u8 & 0x03);
            let byte2 = (d & 0xFF) as u8;
            self.push_op(&[byte0, byte1, byte2]);
        } else {
            // Multiple2 (4 bytes), clamp delta to 18 bits
            let d = delta.min(0x3FFFF) as u32;
            let byte0 = 0xD4 | (mask >> 6);
            let byte1 = ((mask & 0x3F) << 2) | ((d >> 16) as u8 & 0x03);
            let byte2 = ((d >> 8) & 0xFF) as u8;
            let byte3 = (d & 0xFF) as u8;
            self.push_op(&[byte0, byte1, byte2, byte3]);
        }
    }

    /// Mode-0 Repeat0 frame: `0b1110_RRRR` (1 byte), 4-bit repeat count (0..15).
    ///
    /// A Repeat after a `cycles==0` frame extends the
    /// decoder timer linearly without deactivating held events (upstream
    /// `parse.py` `convert_commands_to_json`), which is how a held level's
    /// duration is encoded.
    fn encode_mode0_repeat0(&mut self, n: u8) {
        debug_assert!(n < 16, "Repeat0 count {} exceeds 4 bits", n);
        self.push_op(&[0xE0 | (n & 0x0F)]);
    }

    /// Mode-0 Repeat1 frame: `0b110110_RR RRRRRRRR` (2 bytes), 10-bit count
    /// (0..1023).
    fn encode_mode0_repeat1(&mut self, n: u16) {
        debug_assert!(u64::from(n) <= REPEAT1_MAX, "Repeat1 count {} exceeds 10 bits", n);
        self.push_op(&[0xD8 | ((n >> 8) as u8 & 0x03), (n & 0xFF) as u8]);
    }

    /// Encode a Start marker with 56-bit timer value.
    ///
    /// Mode 0: prefix byte 0xF0 (bit 0 = 0, trace-mode discriminator)
    /// Mode 1: prefix byte 0xF1 (bit 0 = 1, signals EventPc stream)
    ///
    /// The mode1.py decoder matches `(b & 0b11110011) == 0b11110001`,
    /// which catches 0xF1 (segment start) and 0xF5 (mid-stream re-anchor).
    /// Activate a previously-armed start: transition to Running, prime
    /// per-cycle bookkeeping, and emit the Start marker.
    ///
    /// `cycle` is the *current* cycle (i.e. the cycle in which we noticed
    /// the arm cycle had passed) — the trace timer starts here, since that
    /// matches HW's behavior of beginning to record on the cycle following
    /// start_event.
    fn activate_armed_start(&mut self, current_cycle: u64) {
        // Use the arm cycle (when start_event arrived) for the trace
        // timer, matching the encoded "trace start time" in the byte
        // stream. The current cycle is where the *first event* will
        // accumulate. This split keeps mode-0 delta encoding stable:
        // delta = pending_cycle (= current_cycle) - last_event_cycle
        // (= arm_cycle), which equals the old immediate-start behavior
        // for tests where start fires at cycle 0 and the first slot
        // event fires at cycle N.
        let arm_cycle = self.armed_start_cycle.take().unwrap_or(current_cycle);

        self.state = TraceState::Running;
        // timer / last_event_cycle / pending_cycle were already primed at
        // arm time. The Start marker bytes were also emitted at arm time so
        // the byte stream's Start frame sits at the beginning, matching HW.
        // We just flip state here. The first event captured will be from
        // current_cycle onward, since events from the arm cycle were
        // dropped while state == Idle.
        let _ = arm_cycle; // arm_cycle now lives only in the timer field

        // Levels already asserted open the first frame (silicon: LOCK_STALL of a core held
        // since before the start is in the first frame, one cycle after the start event).
        let already_asserted = self.event_slots.iter().enumerate().fold(0u8, |mask, (slot, &id)| {
            if id < 128 && self.level_signals & (1u128 << id) != 0 {
                mask | (1 << slot)
            } else {
                mask
            }
        });
        if already_asserted != 0 && self.held_mask & already_asserted != already_asserted {
            self.held_mask |= already_asserted;
            self.pending_cycle = current_cycle;
            self.level_dirty = true;
        }
        log::debug!(
            "TraceUnit ({},{}) START activated: arm_cycle={} current_cycle={} mode={:?}",
            self.col,
            self.row,
            arm_cycle,
            current_cycle,
            self.mode,
        );
    }

    fn encode_start(&mut self, timer: u64) {
        let prefix = match self.mode {
            TraceMode::EventPc => 0xF1u8,
            _ => 0xF0u8,
        };
        self.byte_buffer.push(prefix);
        // The Start frame is the trace's single absolute timestamp. Add the
        // broadcast-propagation origin offset (SP-2) so cross-domain timestamps
        // carry the modeled timer skew; every other frame is a delta and stays
        // in the raw cycle frame. The offset is the tile timer's own reset
        // baseline (max_delay - module_delay), so trace and timer agree.
        let timer = timer.wrapping_add(self.origin_offset);
        // 7 bytes of timer, big-endian (56 bits)
        for i in (0..7).rev() {
            self.byte_buffer.push(((timer >> (i * 8)) & 0xFF) as u8);
        }
    }

    /// If the byte buffer has >= 28 bytes, pack them into an 8-word packet.
    fn try_emit_packet(&mut self) {
        while self.byte_buffer.len() >= 28 {
            self.emit_packet_from_buffer();
        }
    }

    /// Consume 28 bytes from the buffer and emit one packet as individual words.
    fn emit_packet_from_buffer(&mut self) {
        // Word 0: packet header
        // Format from mlir-aie utils/trace/utils.py extract_tile():
        //   [4:0]   = packet_id
        //   [11:5]  = reserved (must be 0)
        //   [13:12] = packet_type
        //   [15:14] = reserved
        //   [20:16] = row
        //   [27:21] = col
        //   [30:28] = reserved (must be 0)
        //   [31]    = parity (odd parity)
        let mut header: u32 = 0;
        header |= (self.packet_id as u32) & 0x1F;
        header |= ((self.packet_type as u32) & 0x3) << 12;
        header |= ((self.row as u32) & 0x1F) << 16;
        header |= ((self.col as u32) & 0x7F) << 21;
        // Compute odd parity over bits 30:0
        let ones = header.count_ones();
        if ones % 2 == 0 {
            header |= 1 << 31; // Set parity bit to make total odd
        }
        let mut words = Vec::with_capacity(8);
        words.push((header, false));

        // Words 1-7: 28 bytes of trace data, packed big-endian into u32s
        for word_idx in 0..7 {
            let base = word_idx * 4;
            let mut word: u32 = 0;
            for byte_idx in 0..4 {
                let byte = if base + byte_idx < self.byte_buffer.len() {
                    self.byte_buffer[base + byte_idx]
                } else {
                    0xFE // Pad byte
                };
                word = (word << 8) | (byte as u32);
            }
            let tlast = word_idx == 6; // Last data word (word 7 of 8)
            words.push((word, tlast));
        }
        let ready = self
            .staged
            .back()
            .map_or(0, |(r, _)| *r)
            .max(self.token_cycle + PACKET_EMIT_CYCLES);
        self.staged.push_back((ready, words));

        // Remove consumed bytes (up to 28)
        let consumed = self.byte_buffer.len().min(28);
        self.byte_buffer.drain(..consumed);
    }
}
