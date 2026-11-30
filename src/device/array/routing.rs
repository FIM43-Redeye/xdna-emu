//! Stream switch routing, cascade routing, and inter-tile data movement.

use super::*;
use super::quiet_hold::Crossing;
use xdna_archspec::aie2::stream_switch::{compute, mem_tile, shim};
use xdna_archspec::aie2::SHIM_ROW;
use crate::device::stream_switch::PortType;
use std::fmt;

/// Lazily-formatted description of a DMA MM2S -> stream switch slave route.
///
/// The description is only used in a `log::info!` call, which short-circuits
/// when the log level is disabled. Using an enum with a `Display` impl avoids
/// allocating a formatted `String` on every routed word when logging is off.
enum Mm2sRouteDesc {
    ShimMux { channel: u8 },
    DmaPort { channel: u8, port_type: PortType },
}

impl fmt::Display for Mm2sRouteDesc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShimMux { channel } => write!(f, "Shim Mux MM2S ch{}", channel),
            Self::DmaPort { channel, port_type } => {
                write!(f, "ch {}, type={:?}", channel, port_type)
            }
        }
    }
}

impl TileArray {
    /// Step all per-tile stream switches, applying module-gate checks.
    ///
    /// This moves the words inside each tile's switch one cycle on (`StreamSwitch::step`): its
    /// ports' register slices, its FIFOs and its crossbar. A switch whose column or module clock
    /// is gated (column gate, MCC bit 0) moves nothing. The adaptive gate holds nothing inside a
    /// switch: its one-cycle hold is at the switch's port boundaries (`quiet_hold`).
    ///
    /// Returns the total number of words moved across all tiles.
    pub fn step_tile_switches(&mut self) -> usize {
        use crate::device::clock_control::ModuleKind;
        let mut total_forwarded = 0;
        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            let col = self.tiles[i].col;
            let row = self.tiles[i].row;
            if !self.clock.is_column_active(col)
                || !self.clock.is_module_active(col, row, ModuleKind::StreamSwitch)
            {
                continue;
            }
            total_forwarded += self.tiles[i].stream_switch.step();
            self.fatal_errors.append(&mut self.tiles[i].stream_switch.fatal_errors);
        }
        total_forwarded
    }

    /// Step the complete data movement system.
    ///
    /// This follows the NPU hardware architecture with 4 clean phases:
    ///
    /// 1. **Lock Snapshot**: Freeze lock values for consistent visibility
    /// 2. **DMA Step**: All DMA engines produce/consume stream data
    /// 3. **Stream Routing**: Route data through stream switches and inter-tile wires
    /// 4. **Lock Commit**: Apply accumulated lock changes for next cycle
    ///
    /// The stream routing phase handles:
    /// - DMA MM2S -> StreamSwitch slave ports
    /// - Core stream output -> StreamSwitch slave ports
    /// - StreamSwitch local routing (slave -> master via configured routes)
    /// - Inter-tile propagation (physical wires: North master -> South slave, etc.)
    /// - StreamSwitch master ports -> DMA S2MM
    ///
    /// This matches real NPU behavior where each tile has a StreamSwitch and
    /// tiles connect via physical inter-tile wires. There is no global router.
    ///
    /// Returns (dma_active, streams_moved, words_routed)
    pub fn step_data_movement(&mut self, host_memory: &mut HostMemory) -> (bool, bool, usize) {
        self.step_data_movement_with_denied(host_memory, &[])
    }

    /// `step_data_movement`, honouring this cycle's memory-bank arbitration.
    ///
    /// `denied` is indexed by tile index (`tile_index(col, row)`); each entry
    /// names the DMA channels on that tile that LOST this cycle's
    /// per-physical-bank round-robin arbitration and must be held (see
    /// `DmaEngine::step_with_denied`). A short or empty slice denies nothing.
    /// Takes borrowed slices (not `Vec`) so the caller can hand in a view over
    /// its own per-tile arbitration results without cloning them every cycle
    /// (task 6 review, Minor-4).
    ///
    /// ORDERING (load-bearing): the coordinator peeks each engine's bank
    /// demand BEFORE calling this, and the only phases between that peek and
    /// the DMA step below are lock submission/resolution and the drain-counter
    /// reset -- none of which touch a stream FIFO. Stream routing (Phase 4)
    /// runs strictly AFTER the DMA step. If routing ever moved between the
    /// peek and the step, a channel that peeked "no data, no bank" could be
    /// handed data and then transfer un-arbitrated.
    pub fn step_data_movement_with_denied(
        &mut self,
        host_memory: &mut HostMemory,
        denied: &[&[crate::device::bank_arbiter::Requester]],
    ) -> (bool, bool, usize) {
        self.maybe_sp4a_probe();
        // Phase 0: the cycle starts for every stream port: each register slice latches its
        // registered ready (every crossing this cycle is decided against it), and the per-cycle
        // trace flags clear. The coordinator reads the flags after routing to generate
        // PORT_RUNNING / PORT_STALLED / PORT_TLAST trace events.
        for (tile, &present) in self.tiles.iter_mut().zip(&self.tile_present) {
            if !present {
                continue;
            }
            tile.stream_switch.begin_routing_cycle();
        }

        // Phase 1: DMA Lock Request Submission
        // Each DMA engine submits lock acquire/release requests to tile arbiters.
        // Core lock releases from the coordinator's Phase 2 are already pending.
        self.submit_all_dma_lock_requests(host_memory);

        // Phase 2: Lock Arbiter Resolution
        // Resolve all tile arbiters using round-robin. Applies granted requests
        // directly to lock values. DMA channels check results in Phase 3.
        // Skip gated columns -- no DMA submitted requests for them (Phase 1
        // already skipped them), so resolving is also a no-op.
        let cycle = self.current_cycle;
        for (tile, &present) in self.tiles.iter_mut().zip(&self.tile_present) {
            if !present {
                continue;
            }
            if !self.clock.is_column_active(tile.col) {
                continue;
            }
            tile.resolve_lock_requests(cycle);
        }

        // Phase 2.5: Reset S2MM ingress drain counters.
        // Phase 4's can_accept_stream_in_for_routing uses these to enforce the
        // registered-FIFO ordering invariant: a slot freed by Phase 3 drain is
        // NOT available to the producer in the same cycle's Phase 4. On HW the
        // TREADY signal is registered; the producer sees the full state from the
        // end of the prior cycle (#140 phase-ordering fix).
        for (dma, &present) in self.dma_engines.iter_mut().zip(&self.tile_present) {
            if !present {
                continue;
            }
            dma.reset_cycle_drain_counters();
        }

        // Phase 3: DMA Step
        // All DMA engines advance channel FSMs, checking arbiter results.
        // MM2S channels produce stream words, S2MM channels consume them.
        // Channels that lost this cycle's bank arbitration are held.
        let dma_active = self.step_all_dma_with_denied(host_memory, denied);

        // Phase 4: Stream Routing
        // Route all stream data through the stream switch network.
        let words_routed = self.route_streams();
        // The beats offered this cycle are known: settle the S2MM starvation levels.
        for (dma, &present) in self.dma_engines.iter_mut().zip(&self.tile_present) {
            if present {
                dma.settle_stream_starvation();
                dma.settle_egress_backpressure();
            }
        }

        // Phase 4.5: Cascade Propagation
        // Dedicated point-to-point 512-bit links between compute tiles.
        // Entirely separate from the stream switch fabric.
        self.route_cascade();

        // Phase 5: Adaptive counter tick (silicon-accurate, per tile/module).
        //
        // Each module's idle counter advances only when that module's clock is
        // on (column ungated AND module MCC bit set AND adaptive gate not already
        // engaged).  A gated module's counter stays frozen -- silicon does not
        // run the idle detector without a clock.
        //
        // "DMA active" here means any channel on the tile is in a non-terminal
        // state (Active / WaitingForLock / WaitingForStream / Paused), not the
        // narrower "made progress this cycle" definition used by the global
        // dma_active return.  Silicon's idle detector observes engine clock
        // activity, which includes channels stalled on backpressure or locks --
        // they are still consuming a clock and should not engage the gate.
        // Without this, a sink S2MM waiting on its upstream producer would
        // engage the adaptive gate before the producer ever sent a word,
        // permanently blocking the transfer.
        //
        // SS activity is determined by whether any port on the tile had
        // cycle_active set after routing (set by begin_routing_cycle +
        // route_streams on ports that moved data this cycle).
        {
            use crate::device::clock_control::ModuleKind;
            for col in self.tile_col_start..self.cols {
                // Column gate: skip gated columns entirely (counters frozen).
                if !self.clock.is_column_active(col) {
                    continue;
                }
                for row in 0..self.rows {
                    if !self.arch.is_valid_tile(col, row) {
                        continue;
                    }
                    // DMA module counter: advance only if the DMA module is ungated.
                    // Use has_pending_work, not is_active: a channel sitting in
                    // FSM=Idle with a queued task counts as "not yet idle" --
                    // otherwise the gate engages before the channel can promote
                    // Idle->BdSetup and step_all_dma deadlocks the task queue.
                    if self.clock.is_module_active(col, row, ModuleKind::Dma) {
                        let idx = self.tile_index(col, row);
                        let tile_dma_active = self.dma_engines[idx].any_channel_has_pending_work();
                        self.clock.tick_adaptive_dma(col, row, tile_dma_active);
                    }

                    // SS module counter: advance only if the SS module is ungated.
                    //
                    // This also implements Wake 2 (stream beat into slave SS
                    // port) from xdna-emu-priv: research/coverage/cycle-accuracy-mission.md item #8.  A slave
                    // push sets the port's cycle_active flag; any cycle_active
                    // port here produces ss_active=true, which resets the
                    // counter via tick_adaptive_ss(active=true).  The wake is
                    // therefore an end-of-cycle reset rather than an emit-site
                    // reset -- closer to silicon's small wake-up latency than
                    // an instantaneous wake would be.
                    //
                    // On a compute or memtile switch only a word crossing one of its ports is activity
                    // (`cycle_beat`, or a word arriving at a slave outside a routing cycle), and so is a
                    // hold that woke it without a crossing (`quiet_hold`): a word parked in it, waiting
                    // for downstream room, is not. Silicon (mq / mr / sw probes, 2026-11-13): a feed parked
                    // in a switch for 128+ cycles pays that switch's wake at its restart. The shim keeps
                    // the earlier criterion (a held word counts): its gate is measured only for words
                    // entering it.
                    if self.clock.is_module_active(col, row, ModuleKind::StreamSwitch) {
                        let idx = self.tile_index(col, row);
                        let woken = std::mem::take(&mut self.ss_woken_by_hold[idx]);
                        let ss = &self.tiles[idx].stream_switch;
                        let ss_active = woken
                            || if self.holds_first_words(idx) {
                                ss.masters.iter().any(|p| p.cycle_beat)
                                    || ss.slaves.iter().any(|p| p.cycle_beat || p.arrived_since_tick)
                            } else {
                                ss.masters.iter().any(|p| p.cycle_active)
                                    || ss.slaves.iter().any(|p| p.cycle_active)
                            };
                        self.clock.tick_adaptive_ss(col, row, ss_active);
                        for p in &mut self.tiles[idx].stream_switch.slaves {
                            p.arrived_since_tick = false;
                        }
                    }
                }
            }
        }

        let switch_pipelines_active = self.iter().any(|tile| tile.stream_switch.has_pipeline_data());
        let streams_active = words_routed > 0 || switch_pipelines_active;
        (dma_active, streams_active, words_routed)
    }

    /// Route cascade data between adjacent compute tiles.
    ///
    /// Cascade is a dedicated 512-bit point-to-point link entirely separate
    /// from the stream switch fabric. Each compute tile can send cascade data
    /// to one neighbor (South or East) and receive from one neighbor (North or
    /// West), as configured by the accumulator control register at 0x36060.
    /// Runs once at the end of every cycle: MCD -> transit -> SCD, one stage per cycle.
    pub(crate) fn route_cascade(&mut self) {
        // Transit -> SCD first, so a word moves one stage per cycle: written in cycle t, in
        // transit after t, readable from t + 2 (`CASCADE_TRANSIT_CYCLES`). No capacity check:
        // the producer's credit check (`Tile::cascade_output_full`) already bounds the link.
        for tile in self.tiles.iter_mut() {
            while let Some(word) = tile.cascade_wire.pop_front() {
                tile.cascade_input.push_back(word);
            }
        }

        let mut transfers: Vec<(usize, usize)> = Vec::new();
        for col in self.tile_col_start..self.cols {
            for row in 0..self.rows {
                if !self.arch.is_valid_tile(col, row) {
                    continue;
                }
                let idx = self.tile_index(col, row);
                if !self.tiles[idx].has_cascade_output() {
                    continue;
                }
                if let Some((dc, dr)) = self.cascade_consumer_of(col, row) {
                    transfers.push((idx, self.tile_index(dc, dr)));
                }
            }
        }
        for (src_idx, dst_idx) in transfers {
            while let Some(data) = self.tiles[src_idx].pop_cascade_output() {
                log::info!(
                    "[CASCADE] Route ({},{}) -> ({},{}) data[0]={:#X}",
                    self.tiles[src_idx].col,
                    self.tiles[src_idx].row,
                    self.tiles[dst_idx].col,
                    self.tiles[dst_idx].row,
                    data[0]
                );
                self.tiles[dst_idx].cascade_wire.push_back(data);
            }
        }
    }

    /// The consumer end of the cascade link leaving compute tile (col, row), if the link is
    /// complete: the output direction names a compute neighbour (South: row - 1, East: col + 1)
    /// whose input direction faces back (North = 0, West = 1), and the column is clocked.
    pub(crate) fn cascade_consumer_of(&self, col: u8, row: u8) -> Option<(u8, u8)> {
        if !self.clock.is_column_active(col) || !self.arch.is_valid_tile(col, row) {
            return None;
        }
        let tile = &self.tiles[self.tile_index(col, row)];
        if !tile.is_compute() {
            return None;
        }
        let (dst, expected_input_dir) = match tile.cascade_output_dir {
            0 if row > SHIM_ROW => ((col, row - 1), 0),
            1 if col + 1 < self.cols => ((col + 1, row), 1),
            _ => return None,
        };
        if !self.arch.is_valid_tile(dst.0, dst.1) {
            return None;
        }
        let consumer = &self.tiles[self.tile_index(dst.0, dst.1)];
        (consumer.is_compute() && consumer.cascade_input_dir == expected_input_dir).then_some(dst)
    }

    /// Refresh the downstream occupancy the producer at (col, row) checks before a `vmov MCD`:
    /// the words its consumer holds in transit and in its SCD. The coordinator calls this just
    /// before stepping the producer, after the consumer has stepped in the same cycle.
    pub(crate) fn refresh_cascade_occupancy(&mut self, col: u8, row: u8) {
        let occupancy = self
            .cascade_consumer_of(col, row)
            .map_or(0, |(dc, dr)| self.tiles[self.tile_index(dc, dr)].cascade_inbound_occupancy());
        let idx = self.tile_index(col, row);
        self.tiles[idx].cascade_downstream_occupancy = occupancy;
    }

    /// Route all stream data through the NPU stream network.
    ///
    /// This implements the per-tile StreamSwitch model from AM020/AM025:
    /// - Each tile has a StreamSwitch with slave (input) and master (output) ports
    /// - DMA MM2S outputs to slave ports, DMA S2MM receives from master ports
    /// - Configured routes forward data from slaves to masters within each tile
    /// - Inter-tile wires connect adjacent tiles (North master -> South slave, etc.)
    ///
    /// Data flows: DMA MM2S -> slave -> [route] -> master -> [wire] -> slave -> [route] -> master -> DMA S2MM
    ///
    /// For multi-hop paths (e.g., Shim -> MemTile -> Compute), data takes multiple
    /// cycles to traverse. Inter-tile links add ROUTE_LATENCY_PER_HOP cycles per
    /// hop, matching the AM020 stream switch pipeline specification.
    fn route_streams(&mut self) -> usize {
        let mut words_routed = 0;

        // Resolve the fabric terminal map and the combinational cold-terminal
        // backpressure reachability once per context (#140 SP-4a). Both are
        // static for the configured routes; invalidated on reset(). Building the
        // fabric map first lets `build_backpressure_reach` reuse it.
        if self.mm2s_terminal_s2mm.is_none() {
            let m = self.build_mm2s_terminal_map();
            self.mm2s_terminal_s2mm = Some(m);
        }
        if self.backpressure_reach.is_none() {
            let r = self.build_backpressure_reach();
            self.backpressure_reach = Some(r);
        }

        // One synchronous cycle: every stage boundary below moves at most one word, into a stage
        // that was ready at the start of the cycle (Phase 0), so the order of these steps does not
        // change what moves. Sources push into their slave ports' first stages, the switches move
        // their words on, the wires carry master to neighbouring slave, and the sinks take from
        // their masters.

        // Step 1: DMA MM2S -> StreamSwitch slave ports
        words_routed += self.route_dma_to_tile_switches();

        // Step 2: Core stream -> StreamSwitch slave ports
        words_routed += self.route_core_to_tile_switches();

        // Step 2b: Trace unit -> StreamSwitch trace slave ports
        // (indices from AM025 gen_stream_ranges.rs)
        words_routed += self.route_trace_to_tile_switches();

        // Step 2c: Control packet read responses -> TileCtrl slave ports
        words_routed += self.drain_ctrl_responses();

        // Step 3: inside each switch: port stages, switch FIFOs, crossbar.
        words_routed += self.step_tile_switches();

        // Step 4: Inter-tile wires: a master's last stage -> the neighbour's slave.
        words_routed += self.propagate_inter_tile();

        // Step 6: StreamSwitch master ports -> DMA S2MM
        // Data reaching DMA master ports enters DMA input buffers
        words_routed += self.route_tile_switches_to_dma();

        // Step 7: StreamSwitch Core master -> tile stream_input
        // Data reaching the Core master port goes to tile.stream_input for core reads
        words_routed += self.route_tile_switches_to_core();

        // Step 8: StreamSwitch TileCtrl master -> tile control packet handler
        // Data reaching the TileCtrl master port gets processed as register writes
        words_routed += self.route_tile_switches_to_ctrl();

        // Step 9: Mark stalled ports. After all routing for this cycle, a port
        // still holding a word that could have left it was backpressured --
        // that is the HW PORT_STALLED condition. Evaluated here (not mid-route)
        // so it reflects the final cycle_beat state and stays exclusive with
        // PORT_RUNNING (confirmed on NPU1).
        for (tile, &present) in self.tiles.iter_mut().zip(&self.tile_present) {
            if !present {
                continue;
            }
            tile.stream_switch.mark_stalled_ports();
        }

        words_routed
    }

    /// Route data from StreamSwitch Core master port to tile stream input.
    ///
    /// When data arrives at the Core master port (port 0) on a compute tile,
    /// it should be delivered to the tile's stream_input buffer for core reads.
    fn route_tile_switches_to_core(&mut self) -> usize {
        use crate::device::stream_switch::PortType;
        let mut words_routed = 0;

        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            // Only compute tiles have core stream I/O
            if !self.tiles[i].is_compute() {
                continue;
            }

            // Verify it's a Core port
            if !matches!(self.tiles[i].stream_switch.masters[0].port_type, PortType::Core) {
                continue;
            }
            // The word that may leave the Core master this cycle.
            if self.tiles[i].stream_switch.masters[0].peek().is_none() {
                continue;
            }

            // The core's input buffer is finite: a core that is not reading holds the word in
            // the master port, which backpressures the switch (and so the producer).
            if !self.tiles[i].stream_input_has_room(0) {
                continue;
            }
            if self.holds_crossing(i, Crossing::OutOf) {
                self.note_hold(i);
                continue;
            }

            // Pop from Core master port and push to tile stream_input
            if let Some((data, tlast)) = self.tiles[i].stream_switch.masters[0].pop_with_tlast() {
                // Push to tile's stream input buffer (port 0 for core)
                self.tiles[i].push_stream_input_beat(0, data, tlast);
                words_routed += 1;
                log::debug!(
                    "TileSwitch->Core: tile ({},{}) master[0] -> stream_input = 0x{:08X}",
                    self.tiles[i].col,
                    self.tiles[i].row,
                    data
                );
            }
        }

        words_routed
    }

    /// Route data from StreamSwitch TileCtrl master port to tile control packet handler.
    ///
    /// When data arrives at the TileCtrl master port (port 3 on compute, port 6 on
    /// memtile, port 0 on shim), it is fed to the tile's control packet state machine
    /// which interprets it as register writes.
    fn route_tile_switches_to_ctrl(&mut self) -> usize {
        use crate::device::stream_switch::PortType;
        use crate::device::control_packets::ReassembleResult;
        use crate::device::tile::CtrlPacketAction;
        let mut words_routed = 0;

        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            // Find TileCtrl master port index
            let ctrl_master = self.tiles[i]
                .stream_switch
                .masters
                .iter()
                .position(|p| matches!(p.port_type, PortType::TileCtrl));

            let master_idx = match ctrl_master {
                Some(idx) => idx,
                None => continue,
            };

            // Configure the reassembler's drop_header from the master port config
            // (once only). If the master port is in packet mode with
            // Drop_Header=false, the stream header is forwarded and must be
            // consumed by the reassembler before the actual control packet header.
            if self.ctrl_reassemblers[i].drop_header() {
                let pkt_cfg = self.tiles[i].stream_switch.master_packet_cfg(master_idx);
                if pkt_cfg.map_or(false, |c| c.packet_enable && !c.drop_header) {
                    self.ctrl_reassemblers[i].set_drop_header(false);
                }
            }

            // The control unit takes the word that may leave the TileCtrl master this cycle.
            if self.tiles[i].stream_switch.masters[master_idx].peek().is_none() {
                continue;
            }
            if self.holds_crossing(i, Crossing::OutOf) {
                self.note_hold(i);
                continue;
            }
            {
                if let Some((data, tlast)) = self.tiles[i].stream_switch.masters[master_idx].pop_with_tlast()
                {
                    let col = self.tiles[i].col;
                    let row = self.tiles[i].row;

                    match self.ctrl_reassemblers[i].feed_word(data, tlast) {
                        ReassembleResult::Complete(packet) => {
                            // Convert the complete packet to CtrlPacketActions
                            // for backward compatibility with the coordinator.
                            let actions = Self::packet_to_actions(col, row, &packet);
                            if !actions.is_empty() {
                                self.pending_ctrl_actions.extend(actions);
                            }
                        }
                        ReassembleResult::Pending => {}
                        ReassembleResult::HandlerError(e) => {
                            // Poll-only sticky-continue (aie-rt/AM025): latch
                            // the Control_Packet_Handler_Status bit and keep
                            // processing. NOT engine-fatal -- pushing
                            // CtrlPacketAction::Error here would route to
                            // fatal_errors -> EngineStatus::Error (the bug the
                            // SLVERR plan corrects). Firmware polls the bit.
                            log::error!(
                                "Tile ({},{}) ctrl_pkt handler error: {:?} (sets Control_Packet_Handler_Status bit 0x{:X})",
                                col, row, e, e.bit()
                            );
                            Self::latch_pkt_error(&mut self.tiles[i], e);
                        }
                        ReassembleResult::Error(msg) => {
                            // Structural rejection: a packet so malformed it
                            // cannot be reassembled into a coherent
                            // ControlPacket at all (distinct from a
                            // HandlerError on a well-formed packet above).
                            // Logged AND pushed as a fatal
                            // CtrlPacketAction::Error -- an unparseable
                            // control packet is an emulator-modeling failure,
                            // not a poll-able HW error class, so it stays
                            // engine-fatal (deliberately out of scope of the
                            // SLVERR poll-only correction). Per spec 3.2 it
                            // does NOT set Second_Header_Parity -- that bit is
                            // exclusively a true-parity signal (Task 5). No
                            // pkt_handler_status write.
                            log::error!("{}", msg);
                            self.pending_ctrl_actions.push(CtrlPacketAction::Error(msg));
                        }
                    }

                    words_routed += 1;
                    log::debug!(
                        "TileSwitch->Ctrl: tile ({},{}) master[{}] -> ctrl_pkt = 0x{:08X}{}",
                        col,
                        row,
                        master_idx,
                        data,
                        if tlast { " TLAST" } else { "" }
                    );
                }
            }
        }

        words_routed
    }

    /// The single Control_Packet_Handler_Status latch point. All faithful
    /// handler errors converge here so the bit map lives in exactly one
    /// place (`PktHandlerError::bit()`).
    fn latch_pkt_error(
        tile: &mut crate::device::tile::Tile,
        e: crate::device::control_packets::status::PktHandlerError,
    ) {
        tile.pkt_handler_status |= e.bit();
    }

    /// Convert a reassembled ControlPacket into legacy CtrlPacketAction(s).
    ///
    /// This bridges the new control_packets module with the existing coordinator
    /// dispatch path. Once the coordinator is updated to consume ControlPackets
    /// directly, this adapter can be removed.
    fn packet_to_actions(
        col: u8,
        row: u8,
        packet: &crate::device::control_packets::ControlPacket,
    ) -> Vec<crate::device::tile::CtrlPacketAction> {
        use crate::device::control_packets::CtrlOpCode;
        use crate::device::tile::CtrlPacketAction;

        let mut actions = Vec::new();
        match packet.opcode {
            CtrlOpCode::Write | CtrlOpCode::BlockWrite | CtrlOpCode::WriteIncr => {
                for (i, &value) in packet.data.iter().enumerate() {
                    let addr = packet.address + (i as u32) * 4;
                    log::info!(
                        "Tile ({},{}) ctrl_pkt {:?}: [0x{:05X}] = 0x{:08X}",
                        col,
                        row,
                        packet.opcode,
                        addr,
                        value
                    );
                    actions.push(CtrlPacketAction::WriteRegister { col, row, offset: addr, value });
                }
            }
            CtrlOpCode::Read => {
                log::info!(
                    "Tile ({},{}) ctrl_pkt READ: addr=0x{:05X} beats={} resp_id={}",
                    col,
                    row,
                    packet.address,
                    packet.beats,
                    packet.response_id
                );
                actions.push(CtrlPacketAction::ReadRegisters {
                    col,
                    row,
                    offset: packet.address,
                    count: packet.beats,
                    response_id: packet.response_id,
                });
            }
        }
        actions
    }

    /// Route core stream output to per-tile StreamSwitch slave ports.
    ///
    /// When a core executes StreamWriteScalar or StreamWritePacketHeader,
    /// data is pushed to tile.stream_output. This routes that data to
    /// the Core slave port (port 0) on the tile's StreamSwitch.
    ///
    /// A beat leaves the core's output buffer only when its slave port can take it, one a cycle.
    /// The buffer then fills and the core stalls on `STREAM_FIFO_DEPTH`; popping first and
    /// pushing second silently dropped every beat that met a full slave port.
    fn route_core_to_tile_switches(&mut self) -> usize {
        let mut words_routed = 0;

        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            // Core stream output goes to slave port 0 (Core port); other ports map to the
            // slave of the same index.  The stream switch then routes it by its local routes.
            for port in 0..8u8 {
                let slave_port = port as usize;
                if slave_port >= self.tiles[i].stream_switch.slaves.len()
                    || self.tiles[i].stream_output_len(port) == 0
                    || !self.tiles[i].stream_switch.slaves[slave_port].can_accept()
                {
                    continue;
                }
                if self.holds_crossing(i, Crossing::Into(slave_port)) {
                    self.note_hold(i);
                    continue;
                }
                let (data, tlast) = self.tiles[i].pop_stream_output_beat(port).expect("non-empty");
                self.tiles[i].stream_switch.slaves[slave_port].push_with_tlast(data, tlast);
                words_routed += 1;
                log::debug!(
                    "Core->TileSwitch: tile({},{}) slave[{}] <- 0x{:08X}",
                    self.tiles[i].col,
                    self.tiles[i].row,
                    slave_port,
                    data
                );
            }
        }

        words_routed
    }

    /// Route trace unit packets to per-tile stream switch trace slave ports.
    ///
    /// Each tile has trace units that produce 8-word (32-byte) binary trace
    /// packets. These packets enter the stream switch via dedicated trace
    /// slave ports (indices from AM025 via gen_stream_ranges.rs):
    ///   - Compute tile: TRACE_SLAVE_START (core trace), TRACE_SLAVE_END (memory trace)
    ///   - MemTile: TRACE_SLAVE_START (memory trace)
    ///   - Shim: TRACE_SLAVE_START (PL trace, sourced from `core_trace` --
    ///     shim has only one trace unit and it's configured via the
    ///     0x340D0+ "core module" register block)
    ///
    /// Once on the slave port, the existing packet routing infrastructure
    /// handles forwarding to shim DMA and ultimately to host DDR.
    fn route_trace_to_tile_switches(&mut self) -> usize {
        let mut words_routed = 0;

        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            let tile_kind = self.tiles[i].tile_kind;

            // (slave port, from the core-module unit?) per trace unit of this tile. The shim has a
            // single PL-module trace unit; its config registers (0x340D0+) write to `core_trace`,
            // and shim DMA / lock / port events are routed there too.
            let units: &[(usize, bool)] = match tile_kind {
                TileKind::Compute => {
                    &[(compute::TRACE_SLAVE_START as usize, true), (compute::TRACE_SLAVE_END as usize, false)]
                }
                TileKind::Mem => &[(mem_tile::TRACE_SLAVE_START as usize, false)],
                TileKind::ShimNoc | TileKind::ShimPl => &[(shim::TRACE_SLAVE_START as usize, true)],
            };
            for &(port, core_unit) in units {
                let tile = &self.tiles[i];
                let unit = if core_unit {
                    &tile.core_trace
                } else {
                    &tile.mem_trace
                };
                if !unit.has_pending_words() || !tile.stream_switch.slaves[port].can_accept() {
                    continue;
                }
                if self.holds_crossing(i, Crossing::Into(port)) {
                    self.note_hold(i);
                    continue;
                }
                let tile = &mut self.tiles[i];
                let unit = if core_unit {
                    &mut tile.core_trace
                } else {
                    &mut tile.mem_trace
                };
                let (word, tlast) = unit.pop_word().unwrap();
                tile.stream_switch.slaves[port].push_with_tlast(word, tlast);
                words_routed += 1;
            }
        }

        words_routed
    }

    /// Route DMA MM2S output to per-tile stream switch slave ports (as arbiter sources).
    ///
    /// In AIE stream switches, DMA MM2S output is presented as a "slave source" that
    /// the arbiter can route to external master ports.  Local routes like
    /// `slave[1] -> master[5]` configure master[5] to receive from DMA0 MM2S output.
    ///
    /// On real hardware, each MM2S channel has independent credit-based flow
    /// control to its own slave port FIFO.  We mirror this by iterating
    /// channels independently: one stalled channel cannot block another
    /// because each channel's `stream_out` is its own queue.
    ///
    /// SP-4a data-collection probe (temporary, #140): when
    /// `XDNA_EMU_SP4A_PROBE=<max_cycle>` is set, emit one CSV line per cycle up to
    /// max_cycle capturing the of_out-chain lock/flow state, so the deadlock-full
    /// (EMU) vs flowing-equilibrium (HW) question can be examined directly. Watches
    /// col-1 rows 0-3 (shim/memtile/prod/consA). Zero cost when unset (cached).
    fn maybe_sp4a_probe(&self) {
        use std::sync::OnceLock;
        static CAP: OnceLock<Option<u64>> = OnceLock::new();
        let cap = *CAP
            .get_or_init(|| std::env::var("XDNA_EMU_SP4A_PROBE").ok().and_then(|s| s.parse::<u64>().ok()));
        let Some(cap) = cap else { return };
        let cyc = self.current_cycle;
        if cyc > cap {
            return;
        }
        let lockv = |col: u8, row: u8, l: usize| -> i64 {
            let idx = self.tile_index(col, row);
            self.tiles
                .get(idx)
                .and_then(|t| t.locks.get(l))
                .map(|lk| lk.value as i64)
                .unwrap_or(-99)
        };
        // Shim of_out S2MM (ch0) armed? + memtile of_out MM2S FSM state.
        let shim_idx = self.tile_index(1, 0);
        let shim_armed = self.dma_engines.get(shim_idx).map(|d| d.channel_is_started(0)).unwrap_or(false);
        let mt_idx = self.tile_index(1, 1);
        let of_out_fsm = self
            .dma_engines
            .get(mt_idx)
            .map(|d| {
                let s2mm = d.s2mm_channel_count() as u8;
                d.channel_state_name(s2mm + 1) // memtile of_out = MM2S ch1
            })
            .unwrap_or_default();
        // memtile: src_cons[prod=0,cons=1] (of_d source), j_cons[prod=2,cons=3]
        // (of_out shared buffer). prod=free slots, cons=full slots.
        eprintln!(
            "[SP4A] cyc={} shim_armed={} mt_srcP={} mt_srcC={} mt_jP={} mt_jC={} of_out_fsm={} \
prod_srcP={} prod_srcC={} consA_dP={} consA_dC={} consA_jP={} consA_jC={}",
            cyc,
            shim_armed as u8,
            lockv(1, 1, 0),
            lockv(1, 1, 1),
            lockv(1, 1, 2),
            lockv(1, 1, 3),
            of_out_fsm,
            lockv(1, 2, 0),
            lockv(1, 2, 1),
            lockv(1, 3, 0),
            lockv(1, 3, 1),
            lockv(1, 3, 2),
            lockv(1, 3, 3),
        );
    }

    /// Resolve, for every MM2S channel in the array, the terminal S2MM channel
    /// its circuit flow ultimately feeds -- by statically walking the same fabric
    /// the runtime routes through. Returns `(col,row,mm2s_ch) -> (col,row,s2mm_ch)`.
    ///
    /// Only 1:1 circuit flows terminating at a DMA/shim S2MM are recorded.
    /// Multicast (a slave routed to >1 master) and non-DMA terminals
    /// (Core/TileCtrl/Trace/off-array) yield NO entry, leaving that MM2S ungated
    /// (current behavior). Backs the terminal-send backpressure gate (#140 SP-4a).
    fn build_mm2s_terminal_map(&self) -> std::collections::HashMap<(u8, u8, u8), (u8, u8, u8)> {
        let mut map = std::collections::HashMap::new();
        let kind_at = |c: u8, r: u8| -> Option<TileKind> {
            if self.arch.is_valid_tile(c, r) {
                Some(self.tiles[self.tile_index(c, r)].tile_kind)
            } else {
                None
            }
        };
        for src_i in 0..self.tiles.len() {
            if !self.tile_present[src_i] {
                continue;
            }
            let src_tile = &self.tiles[src_i];
            let src_col = src_tile.col;
            let src_row = src_tile.row;
            let mm2s_count = self.dma_engines[src_i].mm2s_channel_count() as u8;
            for mm2s_ch in 0..mm2s_count {
                // The DMA slave port this MM2S feeds (arch port index == vec index;
                // mirrors the drain loop's `DMA_SLAVE_START + ch`). Shim MM2S are
                // inputs (shim_mux, not a DMA slave) and are never terminal drains.
                let start_slave = match src_tile.tile_kind {
                    TileKind::Mem => mem_tile::DMA_SLAVE_START + mm2s_ch,
                    TileKind::Compute => compute::DMA_SLAVE_START + mm2s_ch,
                    TileKind::ShimNoc | TileKind::ShimPl => continue,
                };
                if let Some(term) = self.walk_to_terminal_s2mm(src_col, src_row, start_slave, &kind_at) {
                    map.insert((src_col, src_row, mm2s_ch), term);
                }
            }
        }
        map
    }

    /// Walk a single circuit flow from a DMA slave port to its terminal S2MM,
    /// mirroring `propagate_inter_tile` + `route_tile_switches_to_dma`: follow the
    /// enabled `local_route` out of each slave to its master; a DMA master (or a
    /// shim South master muxed to an S2MM) is the terminal; an external master
    /// hops to the neighbor slave via `inter_tile_dest`. Returns `None` on
    /// multicast, a non-DMA terminal, a dead-end, or a cycle.
    fn walk_to_terminal_s2mm(
        &self,
        start_col: u8,
        start_row: u8,
        start_slave: u8,
        kind_at: &impl Fn(u8, u8) -> Option<TileKind>,
    ) -> Option<(u8, u8, u8)> {
        use crate::device::stream_switch::inter_tile_dest;
        let mut cur_col = start_col;
        let mut cur_row = start_row;
        let mut cur_slave = start_slave;
        let mut visited = std::collections::HashSet::new();
        loop {
            if !visited.insert((cur_col, cur_row, cur_slave)) {
                return None; // cycle guard
            }
            let tile = &self.tiles[self.tile_index(cur_col, cur_row)];
            let ss = &tile.stream_switch;
            // The single enabled local route out of this slave (multicast -> bail).
            let mut routes = ss.local_routes.iter().filter(|r| r.enabled && r.slave_idx == cur_slave);
            let route = routes.next()?;
            if routes.next().is_some() {
                return None; // multicast: leave ungated
            }
            let master_idx = route.master_idx as usize;
            if master_idx >= ss.masters.len() {
                return None;
            }
            let is_shim = cur_row == SHIM_ROW;
            match ss.masters[master_idx].port_type {
                PortType::Dma(s2mm_ch) => return Some((cur_col, cur_row, s2mm_ch)),
                PortType::South if is_shim => {
                    // Shim DDR interface: the South master maps to an S2MM channel
                    // via the demux (mirrors `route_tile_switches_to_dma`).
                    for (ch, mapped) in tile.shim_mux_s2mm_masters.iter().enumerate() {
                        if *mapped == Some(master_idx) {
                            return Some((cur_col, cur_row, ch as u8));
                        }
                    }
                    return None;
                }
                pt if pt.is_external() => {
                    let dest = inter_tile_dest(tile.tile_kind, cur_col, cur_row, master_idx as u8, kind_at)?;
                    cur_col = dest.col;
                    cur_row = dest.row;
                    cur_slave = dest.port;
                }
                _ => return None, // Core / TileCtrl / Trace -> not a DMA terminal
            }
        }
    }

    /// DMA slave port ranges come from gen_stream_ranges.rs (AM025-derived).
    fn route_dma_to_tile_switches(&mut self) -> usize {
        use crate::device::stream_switch::PortType;
        let mut words_routed = 0;

        // No source-side gate for an MM2S whose circuit ends at an un-armed S2MM
        // (the runtime-dispatched shim DDR drain): silicon does NOT hold TREADY
        // low end-to-end from the un-armed sink. A memtile MM2S chain into a shim
        // S2MM that holds no task finishes 48 words of BDs before it stalls --
        // its staging plus ~24 words past its port, in the memtile and shim
        // switches (build/experiments/pipeline-fill/sink, NPU1, r1 == r2). The
        // un-armed S2MM itself takes nothing (`route_tile_switches_to_dma`); the
        // switch FIFOs in front of it fill like any other route. (The #140
        // SP-4a gate that held such a source completely is gone.)
        if self.mm2s_terminal_s2mm.is_none() {
            let m = self.build_mm2s_terminal_map();
            self.mm2s_terminal_s2mm = Some(m);
        }

        // Combinational cold-terminal backpressure (#140 SP-4a campaign): the
        // drain gate holds every MM2S that transitively feeds a cold terminal
        // (mode >= 2). Empty at mode 0 (default) and whenever no terminal is cold.
        let (campaign_drain, _campaign_accept) = self.sp4a_campaign_gates();

        // The source switch's hold (`quiet_hold`): a quiet switch refuses its own MM2S's first offer.
        // Decided before the borrows below, from what each port offers.
        let mut held_ports: Vec<(usize, usize)> = Vec::new();
        for i in 0..self.tiles.len() {
            if !self.tile_present[i] {
                continue;
            }
            let s2mm = self.dma_engines[i].s2mm_channel_count() as u8;
            for ch in 0..self.dma_engines[i].mm2s_channel_count() as u8 {
                let slave = match self.tiles[i].tile_kind {
                    TileKind::Mem => (mem_tile::DMA_SLAVE_START + ch) as usize,
                    TileKind::Compute => (compute::DMA_SLAVE_START + ch) as usize,
                    TileKind::ShimNoc | TileKind::ShimPl => {
                        match self.tiles[i].shim_mux_mm2s_slaves.get(ch as usize).copied().flatten() {
                            Some(s) => s,
                            None => continue,
                        }
                    }
                };
                let would_send = self.dma_engines[i].has_stream_out_for_channel(s2mm + ch)
                    && self.tiles[i].stream_switch.slaves.get(slave).is_some_and(|p| p.can_accept());
                if would_send && self.holds_crossing(i, Crossing::Into(slave)) {
                    held_ports.push((i, slave));
                }
            }
        }
        for &(i, _) in &held_ports {
            self.note_hold(i);
        }

        // Split-borrow fields once so the hot loop doesn't re-index self.* per
        // word (which produced a large bounds-check / IndexMut pile in profiles).
        let tiles = &mut self.tiles;
        let dma_engines = &mut self.dma_engines;
        let fatal_errors = &mut self.fatal_errors;
        let present = &self.tile_present;

        for i in 0..tiles.len() {
            if !present[i] {
                continue;
            }
            let tile = &mut tiles[i];
            let dma = &mut dma_engines[i];
            let tile_kind = tile.tile_kind;
            let col = tile.col;
            let row = tile.row;
            let s2mm_count = dma.s2mm_channel_count() as u8;
            let mm2s_count = dma.mm2s_channel_count() as u8;

            // Iterate MM2S channels independently.  Each has its own
            // stream_out queue; backpressure on one does not gate any other.
            for mm2s_ch in 0..mm2s_count {
                // Campaign drain gate (opt-in, `XDNA_EMU_SP4A_BP_MODE` >= 2).
                if campaign_drain.contains(&(i, mm2s_ch)) {
                    continue;
                }
                let combined_ch = s2mm_count + mm2s_ch;

                // Resolve the destination slave port once per channel -- it's
                // a function of the channel index and tile topology, not the
                // specific data word.
                let target_slave =
                    if tile_kind.is_shim() {
                        let from_mux = tile.shim_mux_mm2s_slaves.get(mm2s_ch as usize).copied().flatten();
                        if let Some(slave_idx) = from_mux {
                            Some((slave_idx, Mm2sRouteDesc::ShimMux { channel: mm2s_ch }))
                        } else {
                            // Silicon has no other path from a shim MM2S channel
                            // into the switchbox: only a Mux South port that
                            // selects DMA carries it. Log + drop once per channel
                            // that has data pending; without data the channel
                            // never reaches this branch.
                            if dma.has_stream_out_for_channel(combined_ch) {
                                let msg = format!(
                                    "DMA_MM2S->TileSwitch: Shim ({},{}) no route for MM2S ch{} -- \
                                 no Mux South port selects DMA for it",
                                    col, row, mm2s_ch,
                                );
                                log::error!("{}", msg);
                                fatal_errors.push(msg);
                                // Drain the unroutable queue
                                while dma.pop_stream_out_for_channel(combined_ch).is_some() {}
                            }
                            continue;
                        }
                    } else {
                        let slave_port = match tile_kind {
                            TileKind::Mem => (mem_tile::DMA_SLAVE_START + mm2s_ch) as usize,
                            TileKind::Compute => (compute::DMA_SLAVE_START + mm2s_ch) as usize,
                            TileKind::ShimNoc | TileKind::ShimPl => unreachable!(),
                        };

                        let slaves = tile.stream_switch.slaves.as_slice();
                        if slave_port < slaves.len() {
                            let port_type = slaves[slave_port].port_type;
                            if matches!(port_type, PortType::Dma(_)) {
                                Some((slave_port, Mm2sRouteDesc::DmaPort { channel: combined_ch, port_type }))
                            } else {
                                // Drain misrouted queue -- caller misconfigured.
                                if dma.has_stream_out_for_channel(combined_ch) {
                                    log::debug!(
                                    "DMA_MM2S->TileSwitch: tile ({},{}) slave[{}] rejected - wrong type {:?}",
                                    col, row, slave_port, port_type
                                );
                                    while dma.pop_stream_out_for_channel(combined_ch).is_some() {}
                                }
                                continue;
                            }
                        } else {
                            while dma.pop_stream_out_for_channel(combined_ch).is_some() {}
                            continue;
                        }
                    };

                let Some((slave_idx, desc)) = target_slave else {
                    continue;
                };

                if held_ports.contains(&(i, slave_idx)) {
                    continue;
                }

                // The MM2S hands its next word to the slave port's first stage when that stage is
                // ready: one word a cycle.
                if !dma.has_stream_out_for_channel(combined_ch)
                    || !tile.stream_switch.slaves[slave_idx].can_accept()
                {
                    continue;
                }
                let data = dma.pop_stream_out_for_channel(combined_ch).expect("offered");
                tile.stream_switch.slaves[slave_idx].push_with_tlast(data.data, data.tlast);
                words_routed += 1;
                let prefix = if tile_kind.is_shim() { "Shim" } else { "tile" };
                log::info!(
                    "DMA_MM2S->TileSwitch: {} ({},{}) slave[{}] <- 0x{:08X}{} ({})",
                    prefix,
                    col,
                    row,
                    slave_idx,
                    data.data,
                    if data.tlast { " TLAST" } else { "" },
                    desc
                );
            }
        }
        words_routed
    }

    /// Route per-tile stream switch DMA master output to DMA S2MM input.
    ///
    /// For tiles with local routes, DMA master port output goes to DMA S2MM stream_in.
    /// For Shim tiles, South master ports (2-7) represent the DDR interface and
    /// route to S2MM channels (South0->ch0, South1->ch1, etc.).
    fn route_tile_switches_to_dma(&mut self) -> usize {
        use crate::device::stream_switch::PortType;
        use crate::device::dma::StreamData;
        let mut words_routed = 0;

        // Combinational cold-terminal backpressure (#140 SP-4a campaign): the
        // accept gate holds every interior S2MM that transitively feeds a cold
        // terminal (mode >= 1), so the fabric backs up to the source in-cycle
        // instead of the buffers filling stage-by-stage. Empty at mode 0 and
        // whenever no terminal is cold.
        let (_campaign_drain, campaign_accept) = self.sp4a_campaign_gates();

        // The sink end of a quiet switch's master holds its first word (`quiet_hold`).
        let quiet: Vec<bool> = (0..self.tiles.len())
            .map(|i| self.tile_present[i] && self.holds_crossing(i, Crossing::OutOf))
            .collect();
        let mut woken: Vec<usize> = Vec::new();
        let tiles = &mut self.tiles;
        let dma_engines = &mut self.dma_engines;
        let fatal_errors = &mut self.fatal_errors;
        let present = &self.tile_present;

        for i in 0..tiles.len() {
            if !present[i] {
                continue;
            }
            // Process ALL tiles - DMA master ports can receive data from any slave source
            // via local routes or direct connections. Removing the local_route_count guard
            // ensures compute tiles can receive stream data from MemTile.
            let tile = &mut tiles[i];
            let dma = &mut dma_engines[i];
            let col = tile.col;
            let row = tile.row;
            let is_shim = row == xdna_archspec::aie2::SHIM_ROW;

            // Check DMA master ports for outgoing data
            let num_masters = tile.stream_switch.masters.len();
            for master_port in 0..num_masters {
                // Determine the DMA channel for this master port
                // - For Compute/MemTile: only PortType::Dma ports route to DMA
                // - For Shim: South ports (2-7) represent DDR interface -> S2MM
                let dma_channel = match &tile.stream_switch.masters[master_port].port_type {
                    PortType::Dma(ch) => Some(*ch),
                    PortType::South if is_shim => {
                        // Shim South masters represent DDR interface.
                        // The Demux config (0x1F004) determines which South master feeds
                        // each DMA S2MM channel. Match the master port index against
                        // the configured S2MM mappings.
                        let mut matched_ch = None;
                        for (ch, mapped_master) in tile.shim_mux_s2mm_masters.iter().enumerate() {
                            if *mapped_master == Some(master_port) {
                                matched_ch = Some(ch as u8);
                                break;
                            }
                        }
                        matched_ch // None = port not muxed to DMA, no S2MM routing
                    }
                    _ => None,
                };

                if let Some(ch) = dma_channel {
                    let master = &mut tile.stream_switch.masters[master_port];
                    // The word on offer: the one that may leave the master's last stage this cycle.
                    let offered = master.peek().is_some();

                    // Per-channel backpressure: the master hands its word on only if the
                    // target channel's ingress has room. Each S2MM channel has its own buffer,
                    // so one channel can't block another.
                    //
                    // The ingress ready also deasserts for one cycle at a BD boundary (#140
                    // bd_switch_accept_block: the recv port traces `on16 off1`, not front-loaded);
                    // when the refusal is that gap, elapse one cycle of it here.
                    // An unstarted/unconfigured S2MM channel asserts no TREADY:
                    // it neither accepts nor buffers stream data. The terminal
                    // memtile->shim (of_out) send must not pre-fill the fabric
                    // before the runtime sequence dispatches the shim S2MM drain
                    // -- on HW that drain gets no static CDO config and is Idle
                    // until then. No BD is in flight, so there is nothing to
                    // elapse (unlike the bd_switch_accept_block gap below).
                    // (#140 SP-4a terminal-send.)
                    if !dma.channel_is_started(ch) {
                        continue;
                    }
                    // A beat held at the master port is on offer whether or not the channel takes it
                    // (STREAM_STARVATION is low while one is).
                    dma.note_stream_offer(ch, offered);
                    // Combinational cold-terminal hold (#140 SP-4a campaign): an
                    // interior armed S2MM that transitively feeds a cold terminal
                    // presents TREADY-low this cycle, so its master retains
                    // the word and the fabric backs up toward the source rather
                    // than the buffer absorbing ahead of the still-cold sink.
                    if campaign_accept.contains(&(i, ch)) {
                        continue;
                    }
                    // DMA_S2MM_n_MEMORY_BACKPRESSURE: the ingress FIFO is full with a beat
                    // on offer to it (from the skid stage or this master port). Decided on
                    // occupancy alone, before the accept, whatever else refuses the beat.
                    dma.note_ingress_offer(ch, offered);
                    // An awake compute or memtile switch hands the S2MM a word in the cycle its write
                    // freed a slot; the shim keeps the registered ready.
                    let accepts = if is_shim {
                        dma.can_accept_stream_in_for_routing(ch)
                    } else {
                        dma.can_accept_stream_in_same_cycle(ch)
                    };
                    if !accepts {
                        // The TREADY gap still elapses on an idle cycle: it is a timed
                        // deassert, not a response to the offer.
                        dma.consume_bd_switch_accept_block(ch as usize);
                        continue;
                    }
                    if offered && quiet[i] {
                        woken.push(i);
                        continue;
                    }

                    if let Some((data, tlast)) = master.pop_with_tlast() {
                        // Push to DMA S2MM stream_in
                        let stream_data = StreamData { data, tlast, channel: ch };
                        let push_result = dma.push_stream_in(stream_data);
                        let new_len = dma.stream_in_len();
                        if push_result {
                            words_routed += 1;
                            log::info!("TileSwitch->DMA: tile ({},{}) master[{}] -> DMA ch {} = 0x{:08X} (stream_in_len={})",
                                col, row, master_port, ch, data, new_len);
                        } else {
                            let msg = format!(
                                "TileSwitch->DMA: push_stream_in FAILED for tile ({},{}) ch {} data=0x{:08X} -- \
                                 DMA input buffer overflow (impossible with hardware backpressure)",
                                col, row, ch, data,
                            );
                            log::error!("{}", msg);
                            fatal_errors.push(msg);
                        }
                    }
                }
            }
        }

        for i in woken {
            self.note_hold(i);
        }
        words_routed
    }

    /// Propagate data between adjacent tiles via directional ports.
    ///
    /// This is the critical inter-tile data movement phase. When a tile's North
    /// master port has data, it flows to the South slave port of the tile above.
    /// Similarly for South->North (downward) and East/West (horizontal) connections.
    ///
    /// Per AM025, the North/South port mappings are:
    /// - **Shim->MemTile**: Shim North masters 12-17 -> MemTile South slaves 7-12
    /// - **MemTile->Compute**: MemTile North masters 11-16 -> Compute South slaves 5-10
    /// - **Compute->MemTile**: Compute South masters 5-8 -> MemTile North slaves 13-16
    /// - **MemTile->Shim**: MemTile South masters 7-10 -> Shim North slaves 14-17
    /// - **Compute->Compute**: Compute South masters 5-8 -> Compute North slaves 15-18 (below)
    ///
    /// Note the Compute South-master destination depends on the tile below it:
    /// above a MemTile it targets mem_tile::NORTH_SLAVE_START (13); above another
    /// Compute it targets compute::NORTH_SLAVE_START (15). The `(tile_kind,
    /// below_type)` match below keys on this; the static mirror in
    /// `route_graph::inter_tile_dest` does the same.
    ///
    /// East/West port mappings (same-type adjacency only, MemTiles have no E/W):
    /// - **Compute East->West**: East masters 19-22 -> West slaves 11-14
    /// - **Compute West->East**: West masters 9-12 -> East slaves 19-22
    /// - **Shim East->West**: East masters 18-21 -> West slaves 10-13
    /// - **Shim West->East**: West masters 8-11 -> East slaves 18-21
    ///
    /// Returns the number of words transferred between tiles.
    pub(super) fn propagate_inter_tile(&mut self) -> usize {
        use crate::device::stream_switch::{PortDir, PortRef};
        if self.wires.is_none() {
            self.wires = Some(self.build_wires());
        }
        let wires = self.wires.take().expect("built");
        let mut words_transferred = 0;
        for w in &wires {
            // The word that may leave the master's last stage this cycle, into a slave first stage
            // that was ready at the start of it.
            if self.tiles[w.src].stream_switch.masters[w.master].peek().is_none()
                || !self.tiles[w.dst].stream_switch.slaves[w.slave].can_accept()
            {
                continue;
            }
            // Tile_Control isolation: the destination absorbs the word at the boundary; the
            // transfer does not happen.
            if self.tiles[w.dst].isolation & w.isolation != 0 {
                continue;
            }
            // A quiet switch on either side holds the word one cycle (`quiet_hold`).
            let held_out = self.holds_crossing(w.src, Crossing::OutOf);
            let held_in = self.holds_crossing(w.dst, Crossing::Into(w.slave));
            if held_out || held_in {
                if held_out {
                    self.note_hold(w.src);
                }
                if held_in {
                    self.note_hold(w.dst);
                }
                continue;
            }
            let (data, tlast) = self.tiles[w.src].stream_switch.masters[w.master]
                .pop_with_tlast()
                .expect("peeked");
            let pushed = self.tiles[w.dst].stream_switch.slaves[w.slave].push_with_tlast(data, tlast);
            debug_assert!(pushed, "a ready slave refused an inter-tile word");
            words_transferred += 1;
            // Record the enacted hop when the recorder is enabled (zero cost when it is `None`).
            if let Some(rec) = &mut self.hop_recorder {
                let (src, dst) = (&self.tiles[w.src], &self.tiles[w.dst]);
                rec.push((
                    PortRef {
                        col: src.col,
                        row: src.row,
                        port: w.master as u8,
                        dir: PortDir::Master,
                        kind: src.stream_switch.masters[w.master].port_type.as_kind_str().to_owned(),
                    },
                    PortRef {
                        col: dst.col,
                        row: dst.row,
                        port: w.slave as u8,
                        dir: PortDir::Slave,
                        kind: dst.stream_switch.slaves[w.slave].port_type.as_kind_str().to_owned(),
                    },
                ));
            }
        }
        self.wires = Some(wires);
        words_transferred
    }

    /// Every inter-tile wire of the array (see `propagate_inter_tile` for the port mappings). The
    /// wire has no latency (`INTER_TILE_HOP_LATENCY` 0, measured): it is a stage boundary.
    fn build_wires(&self) -> Vec<Wire> {
        use crate::device::tile::isolation as iso;
        const _: () = assert!(
            xdna_archspec::aie2::timing::INTER_TILE_HOP_LATENCY == 0,
            "an inter-tile wire with latency would be a stage of its own"
        );
        let mut wires = Vec::new();
        let mut join = |src: usize, m0: usize, dst: usize, s0: usize, count: usize, isolation: u8| {
            for i in 0..count {
                let (master, slave) = (m0 + i, s0 + i);
                if master < self.tiles[src].stream_switch.masters.len()
                    && slave < self.tiles[dst].stream_switch.slaves.len()
                {
                    wires.push(Wire { src, master, dst, slave, isolation });
                }
            }
        };
        let span = |start: u8, end: u8| (start as usize, (end - start + 1) as usize);
        for col in self.tile_col_start..self.cols {
            for row in 0..self.rows {
                if !self.arch.is_valid_tile(col, row) {
                    continue;
                }
                let idx = self.tile_index(col, row);
                let kind = self.tiles[idx].tile_kind;
                // North masters -> South slaves of the tile above: incoming-from-south there.
                if row + 1 < self.rows && self.arch.is_valid_tile(col, row + 1) {
                    let above = self.tile_index(col, row + 1);
                    let ports = match (kind, self.tiles[above].tile_kind) {
                        (TileKind::ShimNoc | TileKind::ShimPl, TileKind::Mem) => Some((
                            span(shim::NORTH_MASTER_START, shim::NORTH_MASTER_END),
                            mem_tile::SOUTH_SLAVE_START,
                        )),
                        (TileKind::Mem, TileKind::Compute) => Some((
                            span(mem_tile::NORTH_MASTER_START, mem_tile::NORTH_MASTER_END),
                            compute::SOUTH_SLAVE_START,
                        )),
                        (TileKind::Compute, TileKind::Compute) => Some((
                            span(compute::NORTH_MASTER_START, compute::NORTH_MASTER_END),
                            compute::SOUTH_SLAVE_START,
                        )),
                        _ => None,
                    };
                    if let Some(((m0, n), s0)) = ports {
                        join(idx, m0, above, s0 as usize, n, iso::SOUTH);
                    }
                }
                // South masters -> North slaves of the tile below: incoming-from-north there. The
                // Compute South master's destination depends on the tile below (memtile North slave
                // 13, compute North slave 15); `route_graph::inter_tile_dest` mirrors this.
                if row > 0 && self.arch.is_valid_tile(col, row - 1) {
                    let below = self.tile_index(col, row - 1);
                    let ports = match (kind, self.tiles[below].tile_kind) {
                        (TileKind::Mem, TileKind::ShimNoc | TileKind::ShimPl) => Some((
                            span(mem_tile::SOUTH_MASTER_START, mem_tile::SOUTH_MASTER_END),
                            shim::NORTH_SLAVE_START,
                        )),
                        (TileKind::Compute, TileKind::Mem) => Some((
                            span(compute::SOUTH_MASTER_START, compute::SOUTH_MASTER_END),
                            mem_tile::NORTH_SLAVE_START,
                        )),
                        (TileKind::Compute, TileKind::Compute) => Some((
                            span(compute::SOUTH_MASTER_START, compute::SOUTH_MASTER_END),
                            compute::NORTH_SLAVE_START,
                        )),
                        _ => None,
                    };
                    if let Some(((m0, n), s0)) = ports {
                        join(idx, m0, below, s0 as usize, n, iso::NORTH);
                    }
                }
                // East masters -> West slaves of the tile to the right (same-type adjacency only;
                // memtiles have no East/West): incoming-from-west there.
                if col + 1 < self.cols && self.arch.is_valid_tile(col + 1, row) {
                    let right = self.tile_index(col + 1, row);
                    let ports = match (kind, self.tiles[right].tile_kind) {
                        (TileKind::Compute, TileKind::Compute) => Some((
                            span(compute::EAST_MASTER_START, compute::EAST_MASTER_END),
                            compute::WEST_SLAVE_START,
                        )),
                        (TileKind::ShimNoc | TileKind::ShimPl, TileKind::ShimNoc | TileKind::ShimPl) => Some(
                            (span(shim::EAST_MASTER_START, shim::EAST_MASTER_END), shim::WEST_SLAVE_START),
                        ),
                        _ => None,
                    };
                    if let Some(((m0, n), s0)) = ports {
                        join(idx, m0, right, s0 as usize, n, iso::WEST);
                    }
                }
                // West masters -> East slaves of the tile to the left: incoming-from-east there.
                if col > self.tile_col_start && self.arch.is_valid_tile(col - 1, row) {
                    let left = self.tile_index(col - 1, row);
                    let ports = match (kind, self.tiles[left].tile_kind) {
                        (TileKind::Compute, TileKind::Compute) => Some((
                            span(compute::WEST_MASTER_START, compute::WEST_MASTER_END),
                            compute::EAST_SLAVE_START,
                        )),
                        (TileKind::ShimNoc | TileKind::ShimPl, TileKind::ShimNoc | TileKind::ShimPl) => Some(
                            (span(shim::WEST_MASTER_START, shim::WEST_MASTER_END), shim::EAST_SLAVE_START),
                        ),
                        _ => None,
                    };
                    if let Some(((m0, n), s0)) = ports {
                        join(idx, m0, left, s0 as usize, n, iso::EAST);
                    }
                }
            }
        }
        wires
    }
}

#[cfg(test)]
mod isolation_tests {
    use super::*;
    use crate::device::tile::isolation as iso;
    use xdna_archspec::aie2::stream_switch::compute as compute_ranges;

    /// One cycle of the inter-tile wires alone: every port latches its stages' readies, then the wires move.
    fn cross_wires(array: &mut TileArray) {
        for tile in &mut array.tiles {
            tile.stream_switch.begin_routing_cycle();
        }
        array.propagate_inter_tile();
    }

    /// Helper: push one word with TLAST to the source tile's east-master
    /// port at index `compute::EAST_MASTER_START` and return the master/
    /// slave indices the test expects to use.
    fn seed_east_to_west_word(array: &mut TileArray, src_col: u8, src_row: u8) -> (usize, usize) {
        let master_idx = compute_ranges::EAST_MASTER_START as usize;
        let slave_idx = compute_ranges::WEST_SLAVE_START as usize;
        let src_idx = array.tile_index(src_col, src_row);
        let pushed =
            array.tiles[src_idx].stream_switch.masters[master_idx].preload_with_tlast(0xDEADBEEF, true);
        assert!(pushed, "test setup: src east-master must accept the seed word");
        (master_idx, slave_idx)
    }

    /// Without isolation, propagate_inter_tile drains the source's east
    /// master into the inter-tile pipeline. The destination's west slave
    /// remains empty (delivery is delayed by ROUTE_PER_HOP cycles), but
    /// the source FIFO is now empty -- proving the transfer was accepted.
    #[test]
    fn east_to_west_transfer_passes_when_not_isolated() {
        let mut array = TileArray::npu1();
        let (src_col, src_row) = (1u8, 2u8); // compute tile
        let (master_idx, _slave_idx) = seed_east_to_west_word(&mut array, src_col, src_row);

        cross_wires(&mut array);

        let src_idx = array.tile_index(src_col, src_row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "source east master must drain into pipeline when no isolation"
        );
    }

    /// With dst.isolation = WEST, the same transfer must be dropped at
    /// the boundary -- the source's master FIFO retains the word.
    #[test]
    fn east_to_west_transfer_blocked_when_dst_isolates_west() {
        let mut array = TileArray::npu1();
        let (src_col, src_row) = (1u8, 2u8);
        let dst_idx = array.tile_index(src_col + 1, src_row);
        array.tiles[dst_idx].isolation = iso::WEST;

        let (master_idx, _slave_idx) = seed_east_to_west_word(&mut array, src_col, src_row);
        cross_wires(&mut array);

        let src_idx = array.tile_index(src_col, src_row);
        assert_eq!(
            array.tiles[src_idx].stream_switch.masters[master_idx].occupancy(),
            1,
            "source east master must retain word when dst is isolated from west"
        );
    }

    /// Isolation bits are independent. ISOLATE_FROM_NORTH on dst doesn't
    /// affect an east-to-west transfer (which is gated by WEST). The
    /// source FIFO drains as in the unisolated case.
    #[test]
    fn unrelated_isolation_bit_does_not_block_transfer() {
        let mut array = TileArray::npu1();
        let (src_col, src_row) = (1u8, 2u8);
        let dst_idx = array.tile_index(src_col + 1, src_row);
        array.tiles[dst_idx].isolation = iso::NORTH | iso::SOUTH | iso::EAST;

        let (master_idx, _slave_idx) = seed_east_to_west_word(&mut array, src_col, src_row);
        cross_wires(&mut array);

        let src_idx = array.tile_index(src_col, src_row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "WEST is the only bit that gates east-to-west; others must not block"
        );
    }

    /// Helper for cardinal directions other than east. Pushes one word with
    /// TLAST onto the chosen master at the source tile and returns the master
    /// index used. The destination's slave index isn't returned here -- the
    /// caller only inspects the source FIFO drain state.
    fn seed_master_word(array: &mut TileArray, col: u8, row: u8, master_idx: usize) -> usize {
        let src_idx = array.tile_index(col, row);
        let pushed =
            array.tiles[src_idx].stream_switch.masters[master_idx].preload_with_tlast(0xCAFEBABE, true);
        assert!(pushed, "test setup: master[{master_idx}] must accept the seed word");
        master_idx
    }

    /// North-bound (data flows row -> row+1) is incoming-from-south at the
    /// destination, so dst.isolation = SOUTH must drop it. Without isolation
    /// the source drains; with SOUTH set the source retains the word.
    #[test]
    fn north_bound_transfer_blocked_when_dst_isolates_south() {
        let mut array = TileArray::npu1();
        // Compute->Compute boundary: source at (col, row=2), dst at row=3.
        let (col, src_row) = (1u8, 2u8);
        let dst_idx = array.tile_index(col, src_row + 1);
        let master_idx = compute_ranges::NORTH_MASTER_START as usize;

        // Without isolation: drains.
        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        let src_idx = array.tile_index(col, src_row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "baseline: north-bound must drain when dst is unisolated"
        );

        // With dst.SOUTH set: blocked.
        array.tiles[dst_idx].isolation = iso::SOUTH;
        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        assert_eq!(
            array.tiles[src_idx].stream_switch.masters[master_idx].occupancy(),
            1,
            "north-bound must be blocked by dst.SOUTH"
        );
    }

    /// South-bound (data flows row -> row-1) is incoming-from-north at the
    /// destination, so dst.isolation = NORTH must drop it.
    #[test]
    fn south_bound_transfer_blocked_when_dst_isolates_north() {
        let mut array = TileArray::npu1();
        // Compute->Compute boundary: source at (col, row=3), dst at row=2.
        let (col, src_row) = (1u8, 3u8);
        let dst_idx = array.tile_index(col, src_row - 1);
        let master_idx = compute_ranges::SOUTH_MASTER_START as usize;

        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        let src_idx = array.tile_index(col, src_row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "baseline: south-bound must drain when dst is unisolated"
        );

        array.tiles[dst_idx].isolation = iso::NORTH;
        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        assert_eq!(
            array.tiles[src_idx].stream_switch.masters[master_idx].occupancy(),
            1,
            "south-bound must be blocked by dst.NORTH"
        );
    }

    /// Memtile -> shim south-bound transit: source at row=1 (memtile),
    /// dst at row=0 (shim). Inbound direction is north at the dst, so
    /// shim.NORTH gates it. This is the only routing path where the
    /// shim's own isolation byte actually matters.
    #[test]
    fn memtile_to_shim_south_bound_blocked_when_shim_isolates_north() {
        use xdna_archspec::aie2::stream_switch::mem_tile as mem_tile_ranges;
        let mut array = TileArray::npu1();
        let col = 1u8;
        let src_row = 1u8; // memtile
        let dst_idx = array.tile_index(col, src_row - 1); // shim
        let master_idx = mem_tile_ranges::SOUTH_MASTER_START as usize;

        // Baseline: drains when shim is unisolated.
        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        let src_idx = array.tile_index(col, src_row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "baseline: memtile->shim south-bound must drain when shim is unisolated"
        );

        // With shim.NORTH set: blocked.
        array.tiles[dst_idx].isolation = iso::NORTH;
        seed_master_word(&mut array, col, src_row, master_idx);
        cross_wires(&mut array);
        assert_eq!(
            array.tiles[src_idx].stream_switch.masters[master_idx].occupancy(),
            1,
            "memtile->shim south-bound must be blocked by shim.NORTH"
        );
    }

    /// West-bound (data flows col -> col-1) is incoming-from-east at the
    /// destination, so dst.isolation = EAST must drop it.
    #[test]
    fn west_bound_transfer_blocked_when_dst_isolates_east() {
        let mut array = TileArray::npu1();
        // Compute->Compute boundary: source at (col=2, row), dst at col=1.
        let (src_col, row) = (2u8, 2u8);
        let dst_idx = array.tile_index(src_col - 1, row);
        let master_idx = compute_ranges::WEST_MASTER_START as usize;

        seed_master_word(&mut array, src_col, row, master_idx);
        cross_wires(&mut array);
        let src_idx = array.tile_index(src_col, row);
        assert!(
            array.tiles[src_idx].stream_switch.masters[master_idx].is_empty(),
            "baseline: west-bound must drain when dst is unisolated"
        );

        array.tiles[dst_idx].isolation = iso::EAST;
        seed_master_word(&mut array, src_col, row, master_idx);
        cross_wires(&mut array);
        assert_eq!(
            array.tiles[src_idx].stream_switch.masters[master_idx].occupancy(),
            1,
            "west-bound must be blocked by dst.EAST"
        );
    }
}

#[cfg(test)]
mod shim_mm2s_route_tests {
    use super::*;
    use crate::device::dma::engine::StreamData;
    use xdna_archspec::aie2::stream_switch::shim;

    /// Silicon wires shim MM2S output into the switchbox only through a Mux
    /// South port that selects DMA. With no DMA select, the data has no path
    /// into the switch, even if some South slave has a circuit to North (that
    /// slave is fed by PL or NoC, not the DMA). The channel must report no
    /// route rather than borrow another port's circuit.
    #[test]
    fn shim_mm2s_without_mux_dma_select_does_not_borrow_a_south_circuit() {
        let mut array = TileArray::npu1();
        let idx = array.tile_index(1, 0);
        let south3 = shim::SOUTH_SLAVE_START as usize + 3;
        let north0 = shim::NORTH_MASTER_START as usize;
        array.tiles[idx].stream_switch.configure_local_route(south3, north0);
        assert!(array.tiles[idx].shim_mux_mm2s_slaves.iter().all(Option::is_none));

        let combined_ch = array.dma_engines[idx].s2mm_channel_count() as u8;
        let word = StreamData { data: 0x1234_5678, tlast: true, channel: combined_ch };
        array.dma_engines[idx].prepend_stream_out_for_channel(combined_ch, [word].into_iter().collect());

        array.route_dma_to_tile_switches();

        assert!(
            array.tiles[idx].stream_switch.slaves[south3].is_empty(),
            "MM2S data must not enter South3 without a Mux DMA select"
        );
        assert!(
            array.fatal_errors.iter().any(|e| e.contains("no route for MM2S ch0")),
            "expected a no-route error, got {:?}",
            array.fatal_errors
        );
    }
}
