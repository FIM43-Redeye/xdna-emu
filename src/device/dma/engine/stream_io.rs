//! Stream interface methods for TileArray integration.

use super::*;
use crate::device::dma::channel::ReturningRead;

/// Bytes per AIE2 stream beat (32-bit AXI4-Stream word). Used to convert a BD's
/// byte length into the accepted-word count the recv accept cursor tracks.
pub(super) const BYTES_PER_STREAM_WORD: u32 = 4;

/// Words an MM2S channel holds between its egress staging FIFO and its stream-switch slave port:
/// 1, the hand-off word. It belongs to the MM2S: the channel is Running while it holds the word
/// and reads Stalled_Stream_Backpressure (and asserts the DMA_MM2S_n_STREAM_BACKPRESSURE level)
/// while the slave port refuses it, even with the staging behind it empty. Measured on NPU1
/// (2026-11-11): the MM2S first sustains that backpressure at N = 23 words into its own held S2MM
/// (`gen_path_onset_probe.py prod_own_nN`, data `path-capacity/onset-len`), 22 words past the stall
/// point, which is the number of words that enter the source's slave port (`onset-ports`), so the
/// boundary sits at the slave port and this word is on the MM2S's side of it. The R4-D3 race
/// (`r4d3_egress_race.py`) pins staging + this word + downstream together (switch crossings at
/// their AM020 depths, slave 4 + local master 2, ch.2:86); the staging depth takes the
/// remainder (`mm2s_egress_fifo_depth` 27). It keeps its 1-cycle hand-off timing role.
pub const MM2S_OUTPUT_REGISTER_DEPTH: usize = 1;

impl DmaEngine {
    /// Maximum per-channel `stream_in` depth before that S2MM channel
    /// backpressures its upstream stream-switch master port.
    ///
    /// Mirrors `output_fifo_capacity()` on the MM2S side. The S2MM consumer
    /// reads from the tile's local master stream-switch port, whose FIFO AM020
    /// ch2 specifies as 2-deep for AIE2 ("Local master ports have one register
    /// slice with 1-cycle latency and a 2-deep FIFO").
    ///
    /// On **compute and mem tiles** the DMA has a deeper per-channel S2MM
    /// ingress downstream of that master port, letting a recv port stage a
    /// full objectfifo BD ahead of a lock-stalled buffer write. HW co-captures
    /// (#140, 2026-06-27) confirm it on both: memtile recv decodes to a clean
    /// `[16,16,16,16]` and compute recv to `[8,8,8,8,8,8,8,8]`, where the
    /// pre-fix 2-deep model split every reused BD (`[16,16,2,14,16]` /
    /// `[8,8,2,6,...]`). EMU counts the master-port beat at the DMA-accept
    /// point, so this capacity stands in for the combined ingress: the skid
    /// stage plus the ingress FIFO (`DMA_S2MM_INGRESS_SKID_DEPTH` 1 +
    /// `DMA_S2MM_INGRESS_FIFO_DEPTH` 15 = 16: the DMA:0 master port passes 16 words into a held
    /// S2MM, silicon port probe 2026-11-11, `path-capacity/onset-ports`). The
    /// **shim** s2mm recv is governed by the separately calibrated DDR
    /// cold-start model, so it keeps the shallow master-port depth.
    ///
    /// History: this was a hardcoded 256-word buffer "to absorb scheduler
    /// jitter without blocking." That depth silently absorbed ~256/buffer_words
    /// extra fast iterations during double-buffer warmup, defeating the
    /// otherwise HW-faithful master-port backpressure and producing a warmup
    /// transient much longer than silicon (root-caused 2026-06-13 via the
    /// dma_passthrough buffer-size sweep). The depth-16 ingress is far shallower
    /// (~1 BD of warmup slack). Phase 4's `can_accept_stream_in_for_routing`
    /// enforces the registered-FIFO ordering invariant: it checks
    /// `current + drained_this_cycle < capacity` rather than `current < capacity`,
    /// so a slot freed by Phase 3 drain is not double-counted as available in
    /// Phase 4 of the same cycle (#140 phase-ordering fix, 2026-06-27).
    pub fn input_fifo_capacity(&self) -> usize {
        use xdna_archspec::aie2::timing;
        if self.tile_kind.is_mem() || self.tile_kind.is_compute() {
            (timing::DMA_S2MM_INGRESS_FIFO_DEPTH + timing::DMA_S2MM_INGRESS_SKID_DEPTH) as usize
        } else {
            timing::STREAM_LOCAL_MASTER_FIFO_DEPTH as usize
        }
    }

    /// The ingress capacity of one S2MM channel: `input_fifo_capacity()`, plus on a shim the
    /// channel's own ingress once it holds a task and its stream side is open (silicon, shim-queue absorb probes: a shim MM2S
    /// into its own S2MM backpressures after 8 words while the S2MM has no task, after 76 while
    /// the task is parked on a lock acquire; see `DmaTiming::shim_s2mm_ingress_depth`).
    pub fn channel_input_capacity(&self, channel: u8) -> usize {
        let base = self.input_fifo_capacity();
        // A shim S2MM's stream side opens at START_TASK + 6 (the S2MM arming delay): before then
        // it takes no word, and only the switch's own FIFOs hold the stream's (silicon: a parked
        // path into a shim S2MM drains its shim switch's 8 words at + 6 .. + 13). The ingress
        // opens the cycle before, as its ready is registered: a word it takes in a cycle is read
        // by the transfer in the next, so a waiting word is read at + 6.
        let Some(c) = self.channels.get(channel as usize) else {
            return base;
        };
        if !self.tile_kind.is_shim() || matches!(c.fsm, ChannelFsm::Idle) {
            return base;
        }
        if self.current_cycle + 1 < c.lock_wait_starve_from {
            0
        } else {
            base + xdna_archspec::aie2::timing::DMA_SHIM_S2MM_INGRESS_DEPTH as usize
        }
    }

    /// Map a combined channel index (S2MM_count + MM2S_offset) to the
    /// per-channel `stream_out` slot.  Returns `usize::MAX` if the channel
    /// isn't an MM2S channel on this tile -- callers that hit that case have
    /// a programming error and the bounds-checked index access below will
    /// panic, which is what we want (impossible-on-HW invariant).
    #[inline]
    fn stream_out_idx(&self, channel: u8) -> usize {
        // Not `saturating_sub`: that mapped every S2MM onto MM2S 0's slot, so a per-channel
        // query from the step loop read an S2MM as holding MM2S 0's hand-off word.
        (channel as usize).checked_sub(self.s2mm_count).unwrap_or(usize::MAX)
    }

    /// Push a word to the MM2S channel's stream output buffer.  The caller is
    /// expected to gate on `can_push_stream_out_for_channel` (or the
    /// `output_fifo_capacity` check); this assumes capacity has been verified.
    pub(super) fn push_stream_out(&mut self, data: StreamData) {
        let idx = self.stream_out_idx(data.channel);
        self.stream_out[idx].push_back(data);
    }

    /// Words a shim MM2S channel's read-ahead window holds: read from host
    /// memory but not yet accepted by its stream-switch slave port (the
    /// returning reads plus the output register). 0 on a non-shim tile, whose
    /// MM2S reads banked tile memory through its egress staging instead.
    pub fn read_ahead_words(&self, channel: u8) -> usize {
        if !self.tile_kind.is_shim() {
            return 0;
        }
        let returning = self.channels.get(channel as usize).map_or(0, |c| c.read_ahead.len());
        returning + self.stream_out_len_for_channel(channel)
    }

    /// The read-ahead window in 32-bit words.
    pub(super) fn read_window_words(&self) -> usize {
        self.timing_config.shim_mm2s_read_window_bytes as usize / BYTES_PER_STREAM_WORD as usize
    }

    /// Whether a shim MM2S channel may issue another host-memory read: its
    /// window still has room.
    pub(super) fn read_window_has_room(&self, channel: u8) -> bool {
        self.read_ahead_words(channel) < self.read_window_words()
    }

    /// Issue a host-memory read: `data` returns, and may enter the stream,
    /// `latency` engine steps from now, behind every word issued before it.
    pub(super) fn issue_host_read(&mut self, data: StreamData, latency: u64) {
        let ready_at = self.read_clock + latency;
        let ch = data.channel as usize;
        self.channels[ch].read_ahead.push_back(ReturningRead { ready_at, data });
    }

    /// Move returned reads into the stream output register, one per cycle (the
    /// register holds one word), and drive the stream-side STREAM_BACKPRESSURE
    /// level: the register is still occupied (the slave port refused its word).
    /// Runs every step regardless of the FSM, so a window keeps draining after
    /// its BDs have finished.
    pub(super) fn drain_read_ahead(&mut self, ch_idx: usize) {
        let now = self.read_clock;
        let channel = ch_idx as u8;
        let returned = self.channels[ch_idx].read_ahead.front().is_some_and(|r| r.ready_at <= now);
        // The register still holds a word exactly when the routing pass refused
        // it last cycle: that is backpressure. A word moved this step is handed
        // downstream later in the same cycle, and an empty-handed port is not
        // backpressured.
        let blocked = !self.can_push_stream_out_for_channel(channel);
        if returned && !blocked {
            let read = self.channels[ch_idx].read_ahead.pop_front().expect("front checked");
            self.push_stream_out(read.data);
        }
        // The hand-off word belongs to the MM2S: the level is asserted while the switch's slave
        // port refuses it, whether or not another read has returned behind it.
        let held = blocked;
        if held != self.channels[ch_idx].read_backpressure {
            self.channels[ch_idx].read_backpressure = held;
            self.trace(EventType::DmaStreamStarvation { channel, active: held });
        }
    }

    /// Move one staged word of a compute / memtile MM2S into its stream output
    /// register, and drive the stream-side STREAM_BACKPRESSURE level: the
    /// register is still occupied (the slave port refused its word), whether
    /// or not anything waits behind it. Runs every step whatever the FSM is doing,
    /// so the words of a finished BD keep draining (`staged_mm2s_cycle`).
    pub(super) fn drain_egress_staging(&mut self, ch_idx: usize) {
        let channel = ch_idx as u8;
        let blocked = !self.can_push_stream_out_for_channel(channel);
        // A word that closes its granule frees its egress slot from the cycle it left the port,
        // the last routing pass, which is later than its hand-off when the port held it.
        if !blocked {
            if let Some(ends_bd) = self.channels[ch_idx].egress_port_note.take() {
                let left = self.read_clock.saturating_sub(1);
                self.channels[ch_idx].egress_queue.note_port_word(left, true, ends_bd);
            }
        }
        // The BD boundary's idle cycle is a port cycle after the BD's last word has left the port:
        // it does not elapse while that word is still refused (crossing-wake v3 h17n2w3 / h25n3w3,
        // silicon: a hold on a head's last word reaches the next BD).
        if !blocked {
            if self.channels[ch_idx].egress_gap > 0 {
                self.channels[ch_idx].egress_gap -= 1;
            } else {
                let now = self.read_clock;
                let ready = self.channels[ch_idx].egress_staging.front().is_some_and(|w| w.ready_at <= now);
                if let Some(word) = ready.then(|| self.channels[ch_idx].egress_staging.pop_front()).flatten()
                {
                    self.push_stream_out(word.data);
                    if word.ends_granule {
                        self.channels[ch_idx].egress_port_note = Some(word.ends_bd);
                    }
                    if word.ends_bd {
                        self.channels[ch_idx].egress_gap = self.timing_config.bd_switch_bubble_cycles;
                    }
                }
            }
        }
        // STREAM_BACKPRESSURE is not decided here: whether the slave port takes the hand-off word
        // this cycle is known only after the routing pass (`settle_egress_backpressure`).
    }

    /// STREAM_BACKPRESSURE of every compute / memtile MM2S, once this cycle's routing pass has
    /// run: high in a cycle in which the hand-off register holds a word the slave port did not
    /// take in that same cycle (valid and not ready at the MM2S-to-switch interface), including
    /// when the staging behind it is already empty (the last word of a transfer stuck in the
    /// hand-off reads as a sustained backpressure). A word the port takes this cycle leaves the
    /// level low in this cycle.
    ///
    /// Silicon (all single-timer rows): an MM2S's backpressure falls in the cycle its slave port
    /// takes the held word, not the cycle after. The own-tile lock probes (sw, sl) drop the level
    /// at grant + 5 (awake) / + 6 (quiet), the cycle the stage model hands the word over; the
    /// onset probes (onset-ports, prod_own / mem_own, n20 / n40, h1 = h2) put the first-word
    /// pulse at START_TASK + 15 (compute) / + 16 (memtile) and the held onset at + 38 / + 39,
    /// each one cycle before the level read at the start of the next DMA step.
    ///
    /// Without a routing pass (engine-only tests) nothing takes the word, so a held word reads
    /// as refused.
    pub fn settle_egress_backpressure(&mut self) {
        if self.tile_kind.is_shim() {
            return;
        }
        for ch_idx in self.s2mm_count..self.s2mm_count + self.mm2s_count {
            let channel = ch_idx as u8;
            let held = self.stream_out_len_for_channel(channel) > 0;
            if held != self.channels[ch_idx].egress_backpressure {
                self.channels[ch_idx].egress_backpressure = held;
                self.trace(EventType::DmaStreamStarvation { channel, active: held });
            }
        }
    }

    /// Pop a word from any non-empty MM2S channel's stream output buffer.
    ///
    /// Used by callers that want to drain the engine without caring about
    /// which channel produced the data (tests, `execute_1d_transfer`).
    /// `route_dma_to_tile_switches` uses `pop_stream_out_for_channel` instead
    /// so each channel's words land in the correct slave port and per-channel
    /// backpressure is preserved.
    pub fn pop_stream_out(&mut self) -> Option<StreamData> {
        for q in &mut self.stream_out {
            if let Some(d) = q.pop_front() {
                return Some(d);
            }
        }
        None
    }

    /// Pop the next word for a specific MM2S channel.
    pub fn pop_stream_out_for_channel(&mut self, channel: u8) -> Option<StreamData> {
        let idx = self.stream_out_idx(channel);
        self.stream_out.get_mut(idx)?.pop_front()
    }

    /// Peek at the next word in any non-empty channel without removing it.
    /// Returns the first channel's front (round-robin would skew throughput
    /// metrics; this is for inspection only).
    pub fn peek_stream_out(&self) -> Option<&StreamData> {
        self.stream_out.iter().find_map(|q| q.front())
    }

    /// Peek at the next word for a specific MM2S channel.
    pub fn peek_stream_out_for_channel(&self, channel: u8) -> Option<&StreamData> {
        let idx = self.stream_out_idx(channel);
        self.stream_out.get(idx)?.front()
    }

    /// Maximum per-channel `stream_out` depth before that channel
    /// backpressures: one word, the hand-off register between the MM2S and
    /// its slave port ([`MM2S_OUTPUT_REGISTER_DEPTH`]).
    ///
    /// The slave port's 4-deep FIFO (AM020 ch.2:80) is the switch's
    /// `StreamPort`, not this buffer; this one used to be sized as a second
    /// copy of it, and silicon counts it once (R4-D3 data race, below).
    pub fn output_fifo_capacity(&self) -> usize {
        MM2S_OUTPUT_REGISTER_DEPTH
    }

    /// Whether the MM2S channel's `stream_out` has room for at least one
    /// more word (i.e. `len < output_fifo_capacity`).
    pub fn can_push_stream_out_for_channel(&self, channel: u8) -> bool {
        let idx = self.stream_out_idx(channel);
        let cap = self.output_fifo_capacity();
        self.stream_out.get(idx).map_or(false, |q| q.len() < cap)
    }

    /// Prepend retained words back to the MM2S channel's stream_out buffer.
    ///
    /// Used by `route_dma_to_tile_switches` to put back words that couldn't
    /// be delivered this cycle (target slave full).  Retained words go to
    /// the front of THAT channel's queue so they're retried first next
    /// cycle, preserving per-channel ordering without affecting any other
    /// channel.
    pub fn prepend_stream_out_for_channel(
        &mut self,
        channel: u8,
        mut retained: std::collections::VecDeque<StreamData>,
    ) {
        let idx = self.stream_out_idx(channel);
        if let Some(q) = self.stream_out.get_mut(idx) {
            retained.append(q);
            *q = retained;
        }
    }

    /// Push a word to the per-channel stream input buffer (for S2MM to consume).
    ///
    /// Each S2MM channel has its own FIFO with independent capacity, matching
    /// real hardware where each channel connects to a dedicated stream switch
    /// master port. Returns true if successful, false if channel buffer is full.
    pub fn push_stream_in(&mut self, data: StreamData) -> bool {
        let ch = data.channel as usize;
        if ch >= self.stream_in.len() {
            let msg = format!(
                "DMA({},{}) push_stream_in: channel {} out of range (have {} S2MM channels)",
                self.col,
                self.row,
                ch,
                self.stream_in.len()
            );
            log::error!("{}", msg);
            self.fatal_errors.push(msg);
            return false;
        }
        if self.stream_in[ch].len() < self.channel_input_capacity(ch as u8) {
            // This word is accepted only because the gate allowed it -- which, if
            // a next-BD drain block was armed, means the prior BD has drained and
            // this is the first word of the next BD. Clear the block so the rest
            // of this BD accepts normally (the one-BD-lookahead bound, #140).
            if let Some(c) = self.channels.get_mut(ch) {
                c.accept_awaiting_drain = false;
            }
            self.stream_in[ch].push_back(IngressWord { data, entered: self.read_clock });
            if let Some(f) = self.s2mm_word_entered.get_mut(ch) {
                *f = true;
            }
            if self.channels.get(ch).is_some_and(|c| c.accept_ooo_header) {
                self.accept_ooo_header(ch, data.data);
            } else {
                self.advance_accept_cursor(ch);
            }
            true
        } else {
            let msg = format!(
                "DMA({},{}) stream_in buffer full ({}), dropping ch{} data: 0x{:08X} -- \
                 backpressure violation",
                self.col,
                self.row,
                self.channel_input_capacity(ch as u8),
                data.channel,
                data.data,
            );
            log::error!("{}", msg);
            self.fatal_errors.push(msg);
            false
        }
    }

    /// Advance the recv-side accept cursor after one word is accepted into the
    /// S2MM input FIFO (#140). HW gates the stream port (TREADY) per-BD: it
    /// accepts exactly the current BD's length, then deasserts for the
    /// reconfiguration before the next BD. We mirror that on the accept side --
    /// independent of the lagging memory-write completion -- so the recv port
    /// traces `on16 off1` instead of front-loading the double-buffer through the
    /// boundary. When the current BD's words are exhausted, arm the deassert
    /// (`bd_switch_accept_block`) and walk to the next BD in the chain.
    /// No-op until an S2MM task initializes the cursor (`accept_bd == None`).
    fn advance_accept_cursor(&mut self, ch: usize) {
        let (abd, rem) = match self.channels.get(ch) {
            Some(c) if c.accept_bd.is_some() => (c.accept_bd, c.accept_words_remaining),
            _ => return,
        };
        let rem = rem.saturating_sub(1);
        if rem > 0 {
            self.channels[ch].accept_words_remaining = rem;
            return;
        }
        // Out-of-order: the next word is the next packet's header, not a chained
        // BD's data. Keep the per-BD deassert and the drain gate (the next
        // packet stages behind this one, as a chained BD would).
        if self.is_out_of_order_enabled(ch as u8) {
            let bubble = self.timing_config.bd_switch_bubble_cycles;
            let c = &mut self.channels[ch];
            c.bd_switch_accept_block = bubble;
            c.accept_awaiting_drain = true;
            c.accept_bd = None;
            c.accept_words_remaining = 0;
            c.accept_ooo_header = true;
            return;
        }
        // BD fully accepted: arm the per-BD deassert and walk to the next BD.
        let next = abd.and_then(|b| self.bd_configs.get(b as usize)).and_then(|c| c.next_bd);
        let next_words = next
            .and_then(|n| self.bd_configs.get(n as usize))
            .map(|c| c.length.div_ceil(BYTES_PER_STREAM_WORD))
            .unwrap_or(0);
        let bubble = self.timing_config.bd_switch_bubble_cycles;
        let c = &mut self.channels[ch];
        c.bd_switch_accept_block = bubble;
        // One-BD-lookahead bound (#140 send-cadence): the next BD's words are not
        // accepted until this just-completed BD has DRAINED from the ingress. The
        // fixed bubble above is the intra-BD reconfiguration gap; this is the
        // cross-BD drain gate that keeps the producer at most one BD ahead of a
        // lock-stalled consumer (HW: ~8-word send bursts, never two BDs). Only
        // when there IS a successor -- a single/final BD stages fully (cold
        // absorb), nothing downstream to gate.
        c.accept_awaiting_drain = next.is_some();
        c.accept_bd = next;
        c.accept_words_remaining = next_words;
    }

    /// Initialize the recv-side accept cursor for an S2MM channel starting a task
    /// at `start_bd` (#140). Sets the cursor to the first BD so the accept side
    /// can gate TREADY per-BD from the outset; the first BD itself takes no
    /// leading deassert (the gap is between BDs).
    pub(crate) fn init_accept_cursor(&mut self, ch: usize, start_bd: u8) {
        let words = self
            .bd_configs
            .get(start_bd as usize)
            .map(|c| c.length.div_ceil(BYTES_PER_STREAM_WORD))
            .unwrap_or(0);
        if let Some(c) = self.channels.get_mut(ch) {
            c.accept_bd = Some(start_bd);
            c.accept_words_remaining = words;
            c.bd_switch_accept_block = 0;
            c.accept_awaiting_drain = false;
            c.accept_ooo_header = false;
        }
    }

    /// Consume one cycle of the recv-side BD-switch deassert, if armed. Called
    /// from the stream-routing pass when a channel refuses the stream so the
    /// 1-cycle reconfiguration gap elapses. No-op when not armed. #140.
    pub(crate) fn consume_bd_switch_accept_block(&mut self, ch: usize) {
        if let Some(c) = self.channels.get_mut(ch) {
            c.bd_switch_accept_block = c.bd_switch_accept_block.saturating_sub(1);
        }
    }

    /// Check if any MM2S channel's stream output buffer has data.
    pub fn has_stream_out(&self) -> bool {
        self.stream_out.iter().any(|q| !q.is_empty())
    }

    /// Check if a specific MM2S channel has stream output data.
    pub fn has_stream_out_for_channel(&self, channel: u8) -> bool {
        let idx = self.stream_out_idx(channel);
        self.stream_out.get(idx).map_or(false, |q| !q.is_empty())
    }

    /// Check if any S2MM channel's stream input buffer has space.
    ///
    /// Returns true if at least one channel can accept data. Callers that
    /// know the target channel should use `can_accept_stream_in_for_channel`
    /// for precise per-channel backpressure.
    pub fn can_accept_stream_in(&self) -> bool {
        self.stream_in.iter().any(|q| q.len() < self.input_fifo_capacity())
    }

    /// Check if a specific S2MM channel's stream input buffer has space.
    ///
    /// Also deasserts during a BD-switch reconfiguration: while
    /// `bd_switch_accept_block` is set (armed at each chained-BD boundary, see
    /// `enter_chained_bd`), the channel refuses the stream even with FIFO room,
    /// modeling HW's per-BD TREADY deassert so the recv port traces `on16 off1`
    /// instead of front-loading the double-buffer through the boundary. #140.
    pub fn can_accept_stream_in_for_channel(&self, channel: u8) -> bool {
        if self
            .channels
            .get(channel as usize)
            .map_or(false, |c| c.bd_switch_accept_block > 0)
        {
            return false;
        }
        let current = self.stream_in.get(channel as usize).map_or(0, |q| q.len());
        // One-BD-lookahead bound (#140): hold the next BD off until the prior BD
        // has drained from the ingress. The block is armed at BD completion and
        // cleared when the first word of the next BD is accepted; while it stands,
        // any residual prior-BD occupancy refuses the stream.
        if self.channels.get(channel as usize).map_or(false, |c| c.accept_awaiting_drain)
            && current > 0
            && !self.drain_gate_open(channel as usize)
        {
            return false;
        }
        current < self.channel_input_capacity(channel)
    }

    /// Get the total number of words across all MM2S channel stream output
    /// buffers.  For per-channel inspection use `stream_out_len_for_channel`.
    pub fn stream_out_len(&self) -> usize {
        self.stream_out.iter().map(|q| q.len()).sum()
    }

    /// Get the number of words queued for a specific MM2S channel.
    pub fn stream_out_len_for_channel(&self, channel: u8) -> usize {
        let idx = self.stream_out_idx(channel);
        self.stream_out.get(idx).map_or(0, |q| q.len())
    }

    /// Get the total number of words across all stream input channel buffers.
    pub fn stream_in_len(&self) -> usize {
        self.stream_in.iter().map(|q| q.len()).sum()
    }

    /// Check if stream input buffer has data for a specific channel.
    pub fn has_stream_in_for_channel(&self, channel: u8) -> bool {
        self.stream_in.get(channel as usize).map_or(false, |q| !q.is_empty())
    }

    /// Count available stream input words for a specific channel.
    pub fn stream_in_count_for_channel(&self, channel: u8) -> usize {
        self.stream_in.get(channel as usize).map_or(0, |q| q.len())
    }

    /// Pop data from a specific channel's stream input buffer.
    ///
    /// Each channel has its own FIFO, so this is O(1) (front pop).
    /// Also increments `stream_in_drained_this_cycle` for the channel so that
    /// Phase 4's `can_accept_stream_in_for_routing` can enforce the registered-
    /// FIFO ordering invariant (#140 phase-ordering fix).
    pub(super) fn pop_stream_in_for_channel(&mut self, channel: u8) -> Option<StreamData> {
        let word = self.stream_in.get_mut(channel as usize)?.pop_front()?.data;
        if let Some(c) = self.stream_in_drained_this_cycle.get_mut(channel as usize) {
            *c += 1;
        }
        Some(word)
    }

    /// Reset per-channel drain counters at the start of each routing cycle.
    ///
    /// Must be called before Phase 3 (`step_all_dma`) in `step_data_movement`.
    /// Phase 4 (`route_streams`) then reads these counters via
    /// `can_accept_stream_in_for_routing` to enforce the registered-FIFO
    /// ordering invariant: a slot freed in Phase 3 is not available to the
    /// producer in Phase 4 of the same cycle.
    ///
    /// Also clears the per-cycle memory-pressure signals, which are asserted by
    /// Phase 3 / Phase 4 and consumed by the coordinator's event pass (Phase E)
    /// before the next cycle begins.
    pub fn reset_cycle_drain_counters(&mut self) {
        for c in &mut self.stream_in_drained_this_cycle {
            *c = 0;
        }
        for f in &mut self.s2mm_ingress_full_offered {
            *f = false;
        }
        for f in &mut self.s2mm_beat_offered {
            *f = false;
        }
        for f in &mut self.s2mm_word_entered {
            *f = false;
        }
        for f in &mut self.mm2s_egress_empty_wanted {
            *f = false;
        }
    }

    /// Depth of the part of the S2MM ingress that `DMA_S2MM_n_MEMORY_BACKPRESSURE`
    /// watches: the ingress FIFO proper, downstream of the skid stage
    /// (`DMA_S2MM_INGRESS_SKID_DEPTH`) that takes the master port's beats.
    pub fn ingress_watched_depth(&self) -> usize {
        self.input_fifo_capacity()
            .saturating_sub(xdna_archspec::aie2::timing::DMA_S2MM_INGRESS_SKID_DEPTH as usize)
    }

    /// The routing pass's view of S2MM channel `ch` this cycle: `offered` says whether its
    /// master port holds a beat (TVALID). Raise `DMA_S2MM_n_MEMORY_BACKPRESSURE` if -- and only
    /// if -- a beat is on offer and the ingress FIFO is FULL: its 15 slots are taken, whether or
    /// not the skid stage still has room for the beat. That is the whole semantics of the event
    /// on silicon (xdna-emu-priv: research/findings/2026-07-14-dma-memory-pressure-event-semantics.md):
    /// it opens 15 cycles into a lock stall while the ingress goes on to swallow 16 beats (port probe 2026-11-11; 18 before). With
    /// nothing on offer it deasserts however full the ingress is. The *cause* of the channel not
    /// draining (a held lock, in practice) is not tested for here and must not be; control-path
    /// refusals (the BD-switch TREADY gap, the one-BD-lookahead gate) are not occupancy and do
    /// not raise it.
    ///
    /// Occupancy is the FIFO's level after this cycle's drain to memory, not the registered
    /// start-of-cycle value that gates TREADY (`can_accept_stream_in_for_routing`): silicon
    /// deasserts the event 1 cycle after the lock stall ends, the cycle the channel's first
    /// drain takes the FIFO below full (the registered value held it one cycle longer).
    pub fn note_ingress_offer(&mut self, ch: u8, offered: bool) {
        let watched = self.ingress_watched_depth();
        let occupancy = self.stream_in.get(ch as usize).map_or(0, |q| q.len());
        if offered && occupancy >= watched {
            if let Some(f) = self.s2mm_ingress_full_offered.get_mut(ch as usize) {
                *f = true;
            }
        }
    }

    /// The routing pass's view of S2MM channel `ch` this cycle: its master port holds a beat
    /// (TVALID), whether or not the channel takes it. Feeds `settle_stream_starvation`.
    pub fn note_stream_offer(&mut self, ch: u8, offered: bool) {
        if let Some(f) = self.s2mm_beat_offered.get_mut(ch as usize) {
            *f |= offered;
        }
    }

    /// End of the routing pass: drive the STREAM_STARVATION held level of every S2MM channel
    /// that is waiting on the lock of its task's first BD.
    ///
    /// Silicon (NPU1 onset probes): the level rises `DMA_S2MM_STARVATION_ARM_CYCLES` after the
    /// task starts and is high in every cycle in which no beat is on offer at the master port,
    /// as long as the BD still wants words. A beat on offer that a full ingress refuses keeps it
    /// low, and so does a BD whose words have all arrived. It ends with the lock grant, after
    /// which the transfer's own starvation (`prev_starving`) takes over unchanged.
    ///
    /// A shim S2MM takes the same arming delay from its start hold instead
    /// (`settle_shim_start_starvation`).
    ///
    /// Not measured, so not asserted: a tile S2MM's BD reached after the first of a task, a
    /// tile BD with no lock, an idle channel.
    pub fn settle_stream_starvation(&mut self) {
        if self.tile_kind.is_shim() {
            for ch in 0..self.s2mm_count {
                self.settle_shim_start_starvation(ch);
            }
            return;
        }
        for ch in 0..self.s2mm_count {
            // One level: the lock wait's and the granule writer's (the grant hands it over).
            let was = self.channels[ch].lock_wait_starving || self.channels[ch].writer_starving;
            self.channels[ch].lock_wait_starving =
                self.lock_wait_wants_beat(ch) && !self.s2mm_beat_offered[ch];
            self.channels[ch].writer_starving = self.granule_writer_starves(ch);
            let high = self.channels[ch].lock_wait_starving || self.channels[ch].writer_starving;
            if high != was {
                self.trace(EventType::DmaStreamStarvation { channel: ch as u8, active: high });
            }
        }
    }

    /// STREAM_STARVATION of a shim S2MM before its transfer runs: in practice a first BD parked on
    /// its lock (`AcquiringLock`, and the memory latency after the grant). A lock-free BD's transfer
    /// starts at START_TASK + 6 (`uses_host_write_path`), so its own starvation takes over from the
    /// first cycle the level may rise.
    ///
    /// Silicon (bridge corpus, every sample of add_maskwrite, core_dmas_dma_configure_task_lock,
    /// runtime_cumsum, objectfifo_repeat_compute_repeat and _init_values_repeat): with no word
    /// waiting the level rises at START_TASK + 6, the arming delay of a lock-stalled tile S2MM
    /// (`DMA_S2MM_STARVATION_ARM_CYCLES`). A shim BD parked on its lock is not measured; it takes
    /// the tile rule: low in every cycle a beat is on offer, and once the BD's words have all been
    /// accepted. On its first cycle the transfer takes the level over as its own (`prev_starving`,
    /// `step_transferring_cycle`), so a stretch that spans the hand-over is one level.
    fn settle_shim_start_starvation(&mut self, ch: usize) {
        let was = self.channels[ch].lock_wait_starving;
        match self.start_hold_wants_beat(ch) {
            Some(wants) => {
                let high = wants && !self.s2mm_beat_offered[ch];
                self.channels[ch].lock_wait_starving = high;
                if high != was {
                    self.trace(EventType::DmaStreamStarvation { channel: ch as u8, active: high });
                }
            }
            // The transfer takes a held level over in its first cycle; any other state ends it.
            None if was && !matches!(self.channels[ch].fsm, ChannelFsm::Transferring { .. }) => {
                self.channels[ch].lock_wait_starving = false;
                self.trace(EventType::DmaStreamStarvation { channel: ch as u8, active: false });
            }
            None => {}
        }
    }

    /// `Some(wants)` while shim S2MM channel `ch` is in a start-hold state: `wants` when the arming
    /// delay has passed and the BD in the hold still wants words. `None` in any other state.
    fn start_hold_wants_beat(&self, ch: usize) -> Option<bool> {
        let c = &self.channels[ch];
        let transfer = match &c.fsm {
            ChannelFsm::BdSetup { transfer, .. }
            | ChannelFsm::AcquiringLock { transfer, .. }
            | ChannelFsm::MemoryLatency { transfer, .. }
            | ChannelFsm::HostPipelineLatency { transfer, .. } => transfer,
            _ => return None,
        };
        Some(
            self.current_cycle >= c.lock_wait_starve_from
                && c.accept_bd == Some(transfer.bd_index)
                && c.accept_words_remaining > 0,
        )
    }

    /// A compute S2MM's granule writer runs (`compute_s2mm_cycle`) and its stream side starves
    /// this cycle: the BD still wants words its ingress does not hold, the ingress has room
    /// after this cycle's write, and no word entered. Silicon (NPU1, 2026-11, sl family): a
    /// one-cycle pulse at the grant + 2 of a parked BD that wants more than its 16 held words
    /// (N >= 20), none for N <= 16. Here that is the first write freeing room that the
    /// registered ready signal shows only the next cycle (`can_accept_stream_in_for_routing`).
    /// The cause on silicon is not known (INFERRED). A control-path refusal (the BD-switch
    /// ready gap) is not starvation.
    fn granule_writer_starves(&self, ch: usize) -> bool {
        let c = &self.channels[ch];
        let ChannelFsm::Transferring { transfer } = &c.fsm else {
            return false;
        };
        self.uses_granule_writer(transfer)
            && c.accept_bd == Some(transfer.bd_index)
            && c.accept_words_remaining > 0
            && c.bd_switch_accept_block == 0
            && !self.s2mm_word_entered[ch]
            && self.stream_in[ch].len() < self.channel_input_capacity(ch as u8)
    }

    /// S2MM channel `ch` is armed, waiting on the lock of its task's first BD, and that BD has
    /// not yet received all its words.
    fn lock_wait_wants_beat(&self, ch: usize) -> bool {
        let c = &self.channels[ch];
        let ChannelFsm::AcquiringLock { acquired: false, transfer, .. } = &c.fsm else {
            return false;
        };
        c.is_first_bd
            && self.current_cycle >= c.lock_wait_starve_from
            && c.accept_bd == Some(transfer.bd_index)
            && c.accept_words_remaining > 0
    }

    /// Is `DMA_S2MM_n_MEMORY_BACKPRESSURE` asserted for S2MM channel `ch` this
    /// cycle? (Ingress FIFO full with a beat on offer.)
    pub fn s2mm_memory_backpressure(&self, ch: u8) -> bool {
        self.s2mm_ingress_full_offered.get(ch as usize).copied().unwrap_or(false)
    }

    /// Is `DMA_MM2S_n_MEMORY_STARVATION` asserted for MM2S channel `ch` this
    /// cycle? (Egress staging FIFO empty with the stream port able to take a
    /// beat.) `ch` is the per-direction MM2S channel number, not the flat index.
    pub fn mm2s_memory_starvation(&self, ch: u8) -> bool {
        self.mm2s_egress_empty_wanted.get(ch as usize).copied().unwrap_or(false)
    }

    /// Words currently held in flat channel `ch`'s egress staging FIFO (MM2S;
    /// always 0 for an S2MM channel). Inspection only.
    pub fn staged_words(&self, ch: u8) -> usize {
        self.channels.get(ch as usize).map_or(0, |c| c.egress_staging.len())
    }

    /// Is S2MM channel `ch` currently stalled waiting for its acquire lock?
    /// Not an event -- the DMA_S2MM_n_STALLED_LOCK trace event has its own edge
    /// bookkeeping. Exposed for the validation census, which needs the lock-stall
    /// WINDOWS to check that backpressure has silicon's shape (a sustained window
    /// starting well inside a lock stall) and not merely silicon's total.
    pub fn channel_lock_stalled(&self, ch: u8) -> bool {
        self.channels.get(ch as usize).is_some_and(|c| c.prev_lock_stalled)
    }

    /// Depth (32-bit words) of an MM2S channel's egress staging FIFO -- the
    /// buffer between the 128-bit memory read and the 32-bit stream port. The
    /// memory side fills it a whole 16-byte granule at a time in one bank slot;
    /// the stream side drains one word per cycle. That asymmetry is what gives
    /// the DMA three spare memory cycles in four, so a lost bank arbitration
    /// delays a refill the FIFO has slack to cover instead of bubbling the
    /// stream (`DMA_MM2S_EGRESS_FIFO_DEPTH`, see its archspec field doc).
    ///
    /// Shim MM2S reads host DDR, not banked tile memory, and is governed by the
    /// separately calibrated DDR cold-start model -- it does not stage.
    ///
    /// A memtile MM2S holds 4 words more (`DMA_MEMTILE_MM2S_EGRESS_FIFO_DEPTH`),
    /// counting the words of a fetch still in flight (`staged_word_latency`).
    pub fn egress_staging_capacity(&self) -> usize {
        use xdna_archspec::aie2::timing::{DMA_MEMTILE_MM2S_EGRESS_FIFO_DEPTH, DMA_MM2S_EGRESS_FIFO_DEPTH};
        if self.tile_kind.is_mem() {
            DMA_MEMTILE_MM2S_EGRESS_FIFO_DEPTH as usize
        } else {
            DMA_MM2S_EGRESS_FIFO_DEPTH as usize
        }
    }

    /// Cycles from the read of a granule's last word until its words can leave the
    /// staging: `DMA_MM2S_READ_TO_OFFER_CYCLES` (3, silicon: first offer at 11 + min(N, 4)
    /// against a last read at N + 8), plus on a memtile
    /// `DMA_MEMTILE_MM2S_FETCH_LATENCY_CYCLES` (1).
    pub(super) fn staged_word_latency(&self) -> u64 {
        use xdna_archspec::aie2::timing::{DMA_MEMTILE_MM2S_FETCH_LATENCY_CYCLES, DMA_MM2S_READ_TO_OFFER_CYCLES};
        let memtile = if self.tile_kind.is_mem() {
            DMA_MEMTILE_MM2S_FETCH_LATENCY_CYCLES
        } else {
            0
        };
        (DMA_MM2S_READ_TO_OFFER_CYCLES + memtile) as u64
    }

    /// Whether a compute S2MM's one-BD-lookahead gate is open with the previous BD's words still
    /// in its ingress: the BD they belong to holds its lock and is writing them (its granule
    /// writer, `compute_s2mm_cycle`). The gate holds a chain off a lock-stalled BD (#140 send
    /// cadence), but a writing BD's words wait `DMA_S2MM_INGRESS_TO_WRITE_CYCLES` in the
    /// ingress, and silicon streams chained BDs one BD-switch cycle apart
    /// (objectfifo_turns_walkers re-trace: 64-word BDs finish 65 cycles apart).
    fn drain_gate_open(&self, ch: usize) -> bool {
        matches!(&self.channels[ch].fsm, ChannelFsm::Transferring { transfer } if self.uses_granule_writer(transfer))
    }

    /// Whether a compute or memtile S2MM channel takes a word from its switch's DMA master this
    /// cycle: a slot this cycle's write freed takes a beat in the same cycle. The registered
    /// ready of `can_accept_stream_in_for_routing` (the shim's form) is not applied here: on a
    /// compute or memtile switch the one cycle a restart costs is the switch's own hold while
    /// its adaptive gate is engaged (`TileArray::route_tile_switches_to_dma`), not a register in
    /// the S2MM. Silicon (sw probe, NPU1, 2026-11-13): a lock-parked own-tile S2MM restart
    /// finishes at grant + 54, its feeding MM2S's backpressure falling at + 5 and no
    /// STREAM_STARVATION, while a compute-local transfer keeps the switch awake (9 / 9 runs);
    /// + 55 / + 6 / starvation at + 2 when the switch is quiet (9 / 9).
    pub fn can_accept_stream_in_same_cycle(&self, channel: u8) -> bool {
        if self
            .channels
            .get(channel as usize)
            .map_or(false, |c| c.bd_switch_accept_block > 0)
        {
            return false;
        }
        let cap = self.channel_input_capacity(channel);
        let current = self.stream_in.get(channel as usize).map_or(0, |q| q.len());
        let drained = self.stream_in_drained_this_cycle.get(channel as usize).copied().unwrap_or(0);
        if self.channels.get(channel as usize).map_or(false, |c| c.accept_awaiting_drain)
            && current + drained > 0
            && !self.drain_gate_open(channel as usize)
        {
            return false;
        }
        current < cap
    }

    /// Check if a specific S2MM channel can accept a word from the routing phase.
    ///
    /// Like `can_accept_stream_in_for_channel` but enforces the registered-FIFO
    /// ordering invariant: when Phase 3 (step_all_dma) drained D words from a
    /// channel's ingress, Phase 4 (route_streams) treats those D slots as still
    /// consumed for the purpose of the capacity check. On real HW, TREADY is a
    /// registered signal: the producer sees the FULL state from the end of the
    /// prior cycle and cannot push even though the consumer drained in the same
    /// cycle. The effective start-of-cycle occupancy is `len + drained_this_cycle`
    /// and must be below capacity for the channel to accept.
    ///
    /// Also deasserts during a BD-switch reconfiguration (same as
    /// `can_accept_stream_in_for_channel`). Must be called AFTER
    /// `reset_cycle_drain_counters()` and Phase 3 have both run.
    pub fn can_accept_stream_in_for_routing(&self, channel: u8) -> bool {
        if self
            .channels
            .get(channel as usize)
            .map_or(false, |c| c.bd_switch_accept_block > 0)
        {
            return false;
        }
        let cap = self.channel_input_capacity(channel);
        let current = self.stream_in.get(channel as usize).map_or(0, |q| q.len());
        let drained = self.stream_in_drained_this_cycle.get(channel as usize).copied().unwrap_or(0);
        // One-BD-lookahead bound (#140): hold the next BD off until the prior BD
        // has drained. Use the registered start-of-cycle occupancy (current +
        // drained) so a slot freed by this cycle's Phase 3 drain isn't seen as
        // drained until next cycle -- the same registered-FIFO semantics as the
        // capacity check, so the next BD reopens one cycle after the prior BD's
        // last word leaves, matching HW's registered TREADY.
        if self.channels.get(channel as usize).map_or(false, |c| c.accept_awaiting_drain)
            && current + drained > 0
            && !self.drain_gate_open(channel as usize)
        {
            return false;
        }
        current + drained < cap
    }

    // === Stream Port Mapping Integration ===
    //
    // These methods integrate with the stream_io module's port mappings,
    // providing a unified interface for determining which stream switch
    // ports DMA channels connect to.

    /// Get the slave port that MM2S channel `ch` sends data TO.
    ///
    /// For compute tiles: ch0 -> slave port 1, ch1 -> slave port 2
    /// For memtiles: ch0-5 -> slave ports 0-5
    /// For shim tiles: ch0 -> slave port 2, ch1 -> slave port 3 (South ports)
    pub fn mm2s_slave_port(&self, ch: u8) -> u8 {
        match self.tile_kind {
            TileKind::Compute => super::super::stream_io::compute::mm2s_slave_port(ch),
            TileKind::Mem => super::super::stream_io::memtile::mm2s_slave_port(ch),
            TileKind::ShimNoc | TileKind::ShimPl => super::super::stream_io::shim::mm2s_slave_port(ch),
        }
    }

    /// Get the master port that S2MM channel `ch` receives data FROM.
    ///
    /// For compute tiles: ch0 <- master port 1, ch1 <- master port 2
    /// For memtiles: ch0-5 <- master ports 0-5
    /// For shim tiles: ch0 <- master port 2, ch1 <- master port 3 (South ports)
    pub fn s2mm_master_port(&self, ch: u8) -> u8 {
        match self.tile_kind {
            TileKind::Compute => super::super::stream_io::compute::s2mm_master_port(ch),
            TileKind::Mem => super::super::stream_io::memtile::s2mm_master_port(ch),
            TileKind::ShimNoc | TileKind::ShimPl => super::super::stream_io::shim::s2mm_master_port(ch),
        }
    }

    /// Get the number of S2MM channels for this tile.
    pub fn s2mm_channel_count(&self) -> usize {
        self.s2mm_count
    }

    /// Get the number of MM2S channels for this tile.
    pub fn mm2s_channel_count(&self) -> usize {
        self.mm2s_count
    }

    /// Convert a StreamWord to StreamData for a given channel.
    ///
    /// This bridges the stream_io module's `StreamWord` (used by stream switches)
    /// with the engine's `StreamData` (which tracks channel ownership).
    pub fn stream_word_to_data(word: super::super::stream_io::StreamWord, channel: u8) -> StreamData {
        StreamData { data: word.data, tlast: word.tlast, channel }
    }

    /// Convert a StreamData to StreamWord.
    ///
    /// Drops the channel information (stream switches don't track channel).
    /// Parity is computed from the data.
    pub fn stream_data_to_word(data: &StreamData) -> super::super::stream_io::StreamWord {
        super::super::stream_io::StreamWord {
            data: data.data,
            tlast: data.tlast,
            parity: super::super::stream_io::StreamWord::compute_parity(data.data),
        }
    }

    /// Pop stream output as StreamWord (for stream switch integration).
    ///
    /// Returns the word and the channel it came from.  Iterates per-channel
    /// queues -- if multiple channels have data, picks the first non-empty.
    pub fn pop_stream_out_as_word(&mut self) -> Option<(super::super::stream_io::StreamWord, u8)> {
        self.pop_stream_out()
            .map(|data| (Self::stream_data_to_word(&data), data.channel))
    }

    /// Push stream input from StreamWord (for stream switch integration).
    ///
    /// Requires specifying which S2MM channel should receive this data.
    pub fn push_stream_in_from_word(
        &mut self,
        word: super::super::stream_io::StreamWord,
        channel: u8,
    ) -> bool {
        self.push_stream_in(Self::stream_word_to_data(word, channel))
    }
}

// ============================================================================
// StreamData <-> StreamWord Conversions
// ============================================================================

impl From<StreamData> for super::super::stream_io::StreamWord {
    fn from(data: StreamData) -> Self {
        Self { data: data.data, tlast: data.tlast, parity: Self::compute_parity(data.data) }
    }
}

impl StreamData {
    /// Create StreamData from a StreamWord with specified channel.
    pub fn from_stream_word(word: super::super::stream_io::StreamWord, channel: u8) -> Self {
        Self { data: word.data, tlast: word.tlast, channel }
    }
}
