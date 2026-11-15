//! Stream switch model for DMA and inter-tile data movement.
//!
//! This module models the AIE2 stream switch, supporting both circuit-switched
//! and packet-switched routing modes with FIFO-based backpressure.
//!
//! # Architecture
//!
//! Each tile has a stream switch with:
//! - Master ports (output): send data to other tiles
//! - Slave ports (input): receive data from other tiles
//! - DMA integration: DMA channels connect to specific ports
//! - FIFOs for buffering
//! - Arbiter/msel packet routing with slot-based header matching
//!
//! ```text
//!                    North
//!                      ^
//!                +-----+-----+
//!                |           |
//!       West <---+  Stream   +---> East
//!                |  Switch   |
//!                |           |
//!                +-----+-----+
//!                      |
//!                      v
//!              South / Core / DMA
//! ```
//!
//! # What is modeled
//!
//! - Circuit-switched routing (slave -> master via slave index)
//! - Packet-switched routing (header match, arbiter locking, msel selection)
//! - Per-port register slices with registered ready (`Stage`): storage, latency and
//!   back-pressure of a crossing all come from them (8 words / 4 cycles an external crossing)
//! - Drop-header mode for packet masters
//! - Port activity tracking for trace events (PORT_RUNNING, PORT_STALLED, PORT_TLAST)
//!
//! # Not yet modeled
//!
//! - Deterministic merge (registers absorbed, no behavioral effect)
//! - Per-tile-type port validity enforcement (CDO always programs valid routes)
//! - Micro-timing: NoC latency, memory bank conflicts

mod ports;
mod packet_types;
mod packet_switch;
mod route_graph;
pub mod core_relay;

pub use ports::*;
pub use packet_types::*;
pub use packet_switch::*;
pub use route_graph::*;

#[cfg(test)]
mod tests;

/// Stream switch for a single tile.
#[derive(Debug, Clone)]
pub struct StreamSwitch {
    /// Tile column
    pub col: u8,
    /// Tile row
    pub row: u8,
    /// Master ports
    pub masters: Vec<StreamPort>,
    /// Slave ports
    pub slaves: Vec<StreamPort>,
    /// Local routes (slave -> master within this tile, circuit mode)
    pub local_routes: Vec<LocalRoute>,

    // === Packet routing state ===
    /// Per-slave packet slot config (4 slots per port), indexed by slave port.
    slave_slots: Vec<[PacketSlot; 4]>,
    /// Per-master packet config, indexed by master port.
    master_packet_config: Vec<MasterPacketConfig>,
    /// Per-slave active packet tracking for mid-packet forwarding.
    /// `Some(ActivePacket)` while forwarding data words between header and TLAST.
    active_packets: Vec<Option<ActivePacket>>,
    /// Per-arbiter lock: which slave port currently holds each arbiter.
    /// `None` = arbiter is free, `Some(slave_idx)` = locked by that slave
    /// until TLAST. Prevents packet interleaving when multiple slaves route
    /// through the same arbiter simultaneously. 8 arbiters max (3-bit field).
    pub(crate) arbiter_locks: [Option<usize>; 8],
    /// Per-arbiter round-robin priority pointer. After a packet completes
    /// (TLAST), the pointer advances past the releasing slave so the next
    /// contending slave gets priority. This matches the hardware's round-robin
    /// arbitration: after TLAST, the releasing slave goes to the back of the
    /// queue. Values are slave indices; the arbiter grants to the first
    /// eligible slave starting from this index (wrapping).
    arbiter_priority: [usize; 8],
    /// Per slave: its waiting header won its arbiter in an earlier cycle and crosses now. The packet
    /// rules take a header one cycle after it won (every packet, whatever the switch's quiet state):
    /// the packet stage's hold, at the crossbar. Its back-pressure reaches the source port at the
    /// packet's slot 4 + 8k for the switch k hops out (silicon, packet-gap and memtile packet
    /// streams). How a waiting header and a held one combine is milestone-2 work (packet timing).
    packet_stage_held: Vec<bool>,

    /// The register between each switch FIFO and its paired slave port (k-th FIFO master to
    /// k-th FIFO slave): it holds a word when the slave port is full, so a FIFO route stores
    /// the FIFO's 16, this 1 and the FIFO slave port's 4 -- the 21 words silicon adds for a
    /// flow through the FIFO (R4-D3 data race). A word passes it on the cycle it leaves the
    /// FIFO when the slave has room, so it adds no latency of its own.
    pub(crate) fifo_out_regs: Vec<Option<(u32, bool)>>,

    /// Fatal errors accumulated during routing.
    ///
    /// Conditions that are impossible on real hardware (e.g., packet with no
    /// configured route) are collected here. The owning TileArray drains
    /// these after each step and propagates them to the coordinator.
    pub fatal_errors: Vec<String>,
}

impl StreamSwitch {
    /// Build ports from a spec layout.
    ///
    /// This takes a slice of encoded port types from the arch module and converts
    /// them into StreamPort instances with the correct indices and types.
    fn build_ports_from_spec(layout: &[u8], direction: PortDirection) -> Vec<StreamPort> {
        layout
            .iter()
            .enumerate()
            .map(|(idx, &encoded)| StreamPort::new(idx as u8, direction, PortType::from_spec(encoded)))
            .collect()
    }

    /// Create a new stream switch for a compute tile.
    ///
    /// Port layout is defined in arch::{COMPUTE_MASTER_PORTS, COMPUTE_SLAVE_PORTS}.
    /// Tile_Ctrl port type is data-driven from AM025 register database.
    pub fn new_compute_tile(col: u8, row: u8) -> Self {
        let ports = crate::device::arch_handle::stream_switch_topology()
            .for_tile(xdna_archspec::types::TileKind::Compute);
        let masters = Self::build_ports_from_spec(ports.master_ports, PortDirection::Master);
        let slaves = Self::build_ports_from_spec(ports.slave_ports, PortDirection::Slave);

        let num_slaves = slaves.len();
        let num_masters = masters.len();
        Self {
            col,
            row,
            masters,
            slaves,
            local_routes: Vec::new(),
            slave_slots: vec![[PacketSlot::default(); 4]; num_slaves],
            master_packet_config: vec![MasterPacketConfig::default(); num_masters],
            active_packets: vec![None; num_slaves],
            arbiter_locks: [None; 8],
            arbiter_priority: [0; 8],
            packet_stage_held: vec![false; num_slaves],
            fifo_out_regs: Vec::new(),
            fatal_errors: Vec::new(),
        }
    }

    /// Create a new stream switch for a memory tile.
    ///
    /// Port layout is defined in arch::{MEMTILE_MASTER_PORTS, MEMTILE_SLAVE_PORTS}.
    /// Tile_Ctrl port type is data-driven from AM025 register database.
    ///
    /// Note the asymmetry: 6 North masters but only 4 North slaves, and
    /// 4 South masters but 6 South slaves. This matches MemTile's role as
    /// a buffer between Shim (which has 6 North outputs) and Compute tiles.
    pub fn new_mem_tile(col: u8, row: u8) -> Self {
        let ports = crate::device::arch_handle::stream_switch_topology()
            .for_tile(xdna_archspec::types::TileKind::Mem);
        let masters = Self::build_ports_from_spec(ports.master_ports, PortDirection::Master);
        let slaves = Self::build_ports_from_spec(ports.slave_ports, PortDirection::Slave);

        let num_slaves = slaves.len();
        let num_masters = masters.len();
        Self {
            col,
            row,
            masters,
            slaves,
            local_routes: Vec::new(),
            slave_slots: vec![[PacketSlot::default(); 4]; num_slaves],
            master_packet_config: vec![MasterPacketConfig::default(); num_masters],
            active_packets: vec![None; num_slaves],
            arbiter_locks: [None; 8],
            arbiter_priority: [0; 8],
            packet_stage_held: vec![false; num_slaves],
            fifo_out_regs: Vec::new(),
            fatal_errors: Vec::new(),
        }
    }

    /// Create a new stream switch for a shim tile.
    ///
    /// Port layout is defined in arch::{SHIM_MASTER_PORTS, SHIM_SLAVE_PORTS}.
    /// Tile_Ctrl port type is data-driven from AM025 register database.
    ///
    /// The 6 North masters (12-17) connect 1:1 to MemTile South slaves (7-12).
    pub fn new_shim_tile(col: u8) -> Self {
        let ports = crate::device::arch_handle::stream_switch_topology()
            .for_tile(xdna_archspec::types::TileKind::ShimNoc);
        let masters = Self::build_ports_from_spec(ports.master_ports, PortDirection::Master);
        let slaves = Self::build_ports_from_spec(ports.slave_ports, PortDirection::Slave);

        let num_slaves = slaves.len();
        let num_masters = masters.len();
        Self {
            col,
            row: 0,
            masters,
            slaves,
            local_routes: Vec::new(),
            slave_slots: vec![[PacketSlot::default(); 4]; num_slaves],
            master_packet_config: vec![MasterPacketConfig::default(); num_masters],
            active_packets: vec![None; num_slaves],
            arbiter_locks: [None; 8],
            arbiter_priority: [0; 8],
            packet_stage_held: vec![false; num_slaves],
            fifo_out_regs: Vec::new(),
            fatal_errors: Vec::new(),
        }
    }

    /// Get a master port by index.
    pub fn master(&self, index: usize) -> Option<&StreamPort> {
        self.masters.get(index)
    }

    /// Get a mutable master port by index.
    pub fn master_mut(&mut self, index: usize) -> Option<&mut StreamPort> {
        self.masters.get_mut(index)
    }

    /// Get a slave port by index.
    pub fn slave(&self, index: usize) -> Option<&StreamPort> {
        self.slaves.get(index)
    }

    /// Get a mutable slave port by index.
    pub fn slave_mut(&mut self, index: usize) -> Option<&mut StreamPort> {
        self.slaves.get_mut(index)
    }

    /// Get the packet config for a master port.
    pub fn master_packet_cfg(&self, index: usize) -> Option<&MasterPacketConfig> {
        self.master_packet_config.get(index)
    }

    /// Find the TileCtrl slave port index.
    ///
    /// Returns the index into `self.slaves` for the port tagged as
    /// `PortType::TileCtrl`. This is port 3 on compute tiles, port 6 on
    /// mem tiles, and port 0 on shim tiles (per AM025).
    ///
    /// Used by OP_READ response injection: the response packet is pushed
    /// into this slave port so the packet routing infrastructure can
    /// deliver it to the configured destination.
    pub fn tile_ctrl_slave_port(&self) -> Option<usize> {
        self.slaves.iter().position(|p| matches!(p.port_type, PortType::TileCtrl))
    }

    /// Find a mutable reference to the TileCtrl slave port.
    pub fn tile_ctrl_slave_mut(&mut self) -> Option<&mut StreamPort> {
        self.slaves.iter_mut().find(|p| matches!(p.port_type, PortType::TileCtrl))
    }

    /// Find a DMA master port (for S2MM).
    ///
    /// Convention (authoritative per `device/array/routing.rs`): a stream-switch
    /// MASTER port drives data INTO the DMA, i.e. it feeds an **S2MM** channel
    /// (buffer writer). MM2S lives on the *slave* DMA ports below -- do not
    /// re-invert this.
    pub fn dma_master(&self, channel: u8) -> Option<&StreamPort> {
        self.masters
            .iter()
            .find(|p| matches!(p.port_type, PortType::Dma(ch) if ch == channel))
    }

    /// Find a mutable DMA master port (for S2MM). See `dma_master`.
    pub fn dma_master_mut(&mut self, channel: u8) -> Option<&mut StreamPort> {
        self.masters
            .iter_mut()
            .find(|p| matches!(p.port_type, PortType::Dma(ch) if ch == channel))
    }

    /// Find a DMA slave port (for MM2S).
    ///
    /// Convention (authoritative per `device/array/routing.rs`): a stream-switch
    /// SLAVE port receives data FROM the DMA, i.e. it is driven by an **MM2S**
    /// channel (buffer reader, presented as a "slave source"). S2MM lives on the
    /// *master* DMA ports above -- do not re-invert this.
    pub fn dma_slave(&self, channel: u8) -> Option<&StreamPort> {
        self.slaves
            .iter()
            .find(|p| matches!(p.port_type, PortType::Dma(ch) if ch == channel))
    }

    /// Find a mutable DMA slave port (for MM2S). See `dma_slave`.
    pub fn dma_slave_mut(&mut self, channel: u8) -> Option<&mut StreamPort> {
        self.slaves
            .iter_mut()
            .find(|p| matches!(p.port_type, PortType::Dma(ch) if ch == channel))
    }

    /// Check if any port, the FIFO output registers or a packet's multicast skid holds a word.
    pub fn has_pending_data(&self) -> bool {
        self.has_pipeline_data()
            || self.masters.iter().any(|p| p.has_data())
            || self.slaves.iter().any(|p| p.has_data())
    }

    /// Words held outside the ports: the switch FIFOs' output registers and the packet rules'
    /// multicast skids.
    pub fn has_pipeline_data(&self) -> bool {
        self.fifo_out_regs.iter().any(Option::is_some)
            || self
                .active_packets
                .iter()
                .flatten()
                .any(|a| a.targets.iter().any(|t| !t.pending.is_empty()))
    }

    /// Begin a new routing cycle: every port latches its stages' registered ready and clears its
    /// per-cycle trace flags (`StreamPort::begin_cycle`). Called once per cycle, before any word
    /// moves; every crossing in the cycle is decided against this state.
    pub fn begin_routing_cycle(&mut self) {
        for port in self.masters.iter_mut().chain(self.slaves.iter_mut()) {
            port.begin_cycle();
        }
    }

    /// Mark ports stalled after all routing for this cycle has completed.
    ///
    /// A port is stalled when a word that could have left it this cycle is still in its last
    /// stage: a master whose downstream did not take it, a slave whose master was not ready (or
    /// whose header waits for its arbiter). PORT_RUNNING and PORT_STALLED are exclusive, as on
    /// HW where they tile a transfer complementarily (NPU1 add_one_using_dma: the memtile MM2S
    /// send port's RUNNING and STALLED fill each other's gaps exactly).
    ///
    /// Packet routes already set `cycle_stalled` mid-route (step_packet_routes);
    /// this is additive (`||`) so those are preserved.
    pub fn mark_stalled_ports(&mut self) {
        for port in self.masters.iter_mut().chain(self.slaves.iter_mut()) {
            port.cycle_stalled = port.cycle_stalled || (port.holds_settled_word() && !port.cycle_beat);
        }
    }

    /// Get total data in all ports.
    pub fn total_fifo_level(&self) -> usize {
        self.masters.iter().map(|p| p.fifo_level()).sum::<usize>()
            + self.slaves.iter().map(|p| p.fifo_level()).sum::<usize>()
    }

    /// Clear all ports and the words between them.
    pub fn clear_all(&mut self) {
        self.packet_stage_held.fill(false);
        self.fifo_out_regs.clear();
        for port in &mut self.masters {
            port.clear();
        }
        for port in &mut self.slaves {
            port.clear();
        }
    }

    /// Configure a route from slave to master within this switch.
    ///
    /// This sets up a local route that will forward data from the specified
    /// slave port to the specified master port when `step()` is called.
    pub fn configure_local_route(&mut self, slave_idx: usize, master_idx: usize) {
        // Enable the ports
        if let Some(master) = self.masters.get_mut(master_idx) {
            master.enabled = true;
        }
        if let Some(slave) = self.slaves.get_mut(slave_idx) {
            slave.enabled = true;
        }
        let route = LocalRoute::new(slave_idx as u8, master_idx as u8);
        if !self
            .local_routes
            .iter()
            .any(|r| r.slave_idx == route.slave_idx && r.master_idx == route.master_idx)
        {
            self.local_routes.push(route);
        }
    }

    /// Remove a local route.
    pub fn remove_local_route(&mut self, slave_idx: usize, master_idx: usize) {
        self.local_routes
            .retain(|r| !(r.slave_idx == slave_idx as u8 && r.master_idx == master_idx as u8));
    }

    /// Clear all local routes.
    pub fn clear_local_routes(&mut self) {
        self.local_routes.clear();
    }

    /// Move the switch's words one cycle on: every port's own stages, the switch FIFOs, and the
    /// crossbar (packet routes, then circuit routes). Each stage boundary passes at most one word,
    /// into a stage that was ready at the start of the cycle (`begin_routing_cycle`), so the order
    /// of these steps, and of the switches in an array, does not matter. The port boundaries a
    /// word crosses to or from another tile or a DMA, core or control unit are `TileArray`'s.
    ///
    /// Returns the number of words moved.
    pub fn step(&mut self) -> usize {
        let mut moved = 0;
        for port in self.masters.iter_mut().chain(self.slaves.iter_mut()) {
            moved += port.advance();
        }
        moved += self.advance_switch_fifos();
        moved += self.step_packet_routes();
        moved += self.step_circuit_routes();
        moved
    }

    /// Carry words through the switch's FIFO: master port FIFO:n to slave port FIFO:n (the
    /// k-th FIFO master pairs with the k-th FIFO slave), one word per cycle, through the
    /// output register `fifo_out_regs[k]`. The FIFO itself is the master port's 16-deep store
    /// (`STREAM_SWITCH_FIFO_DEPTH`).
    fn advance_switch_fifos(&mut self) -> usize {
        let masters = self.masters.iter().enumerate().filter(|(_, p)| p.port_type == PortType::Fifo);
        let slaves = self.slaves.iter().enumerate().filter(|(_, p)| p.port_type == PortType::Fifo);
        let pairs: Vec<(usize, usize)> = masters.zip(slaves).map(|((m, _), (s, _))| (m, s)).collect();
        if self.fifo_out_regs.len() < pairs.len() {
            self.fifo_out_regs.resize(pairs.len(), None);
        }
        let mut moved = 0;
        for (k, (m, s)) in pairs.into_iter().enumerate() {
            if let Some((data, tlast)) = self.fifo_out_regs[k] {
                if self.slaves[s].push_with_tlast(data, tlast) {
                    self.fifo_out_regs[k] = None;
                    moved += 1;
                }
            }
            if self.fifo_out_regs[k].is_none() {
                if let Some((data, tlast)) = self.masters[m].pop_with_tlast() {
                    if !self.slaves[s].push_with_tlast(data, tlast) {
                        self.fifo_out_regs[k] = Some((data, tlast));
                    }
                    moved += 1;
                }
            }
        }
        moved
    }

    /// The circuit crossbar: a slave's last stage hands its word to the first stage of every
    /// master its enabled routes name (multicast: a copy each), when all of them are ready.
    fn step_circuit_routes(&mut self) -> usize {
        let mut moved = 0;
        let mut seen: u64 = 0; // bitset, up to 64 slave ports
        for i in 0..self.local_routes.len() {
            let route = self.local_routes[i];
            let slave_idx = route.slave_idx as usize;
            if !route.enabled || slave_idx >= self.slaves.len() || slave_idx >= 64 {
                continue;
            }
            if seen & (1u64 << slave_idx) != 0 {
                continue;
            }
            seen |= 1u64 << slave_idx;
            if self.slaves[slave_idx].peek_with_tlast().is_none() {
                continue;
            }
            let targets: Vec<usize> = self
                .local_routes
                .iter()
                .filter(|r| r.enabled && r.slave_idx as usize == slave_idx)
                .map(|r| r.master_idx as usize)
                .filter(|&m| m < self.masters.len())
                .collect();
            if targets.is_empty() || !targets.iter().all(|&m| self.masters[m].can_accept()) {
                continue;
            }
            let (data, tlast) = self.slaves[slave_idx].pop_with_tlast().expect("peeked");
            for &m in &targets {
                self.masters[m].push_with_tlast(data, tlast);
            }
            moved += 1;
            log::debug!(
                "TileSwitch({},{}): slave[{}] -> masters {:?} data=0x{:08X}{}",
                self.col,
                self.row,
                slave_idx,
                targets,
                data,
                if tlast { " TLAST" } else { "" }
            );
        }
        moved
    }

    /// Check if any local route has data pending.
    pub fn has_pending_local(&self) -> bool {
        if self.fifo_out_regs.iter().any(Option::is_some) {
            return true;
        }
        self.local_routes.iter().any(|route| {
            route.enabled && self.slaves.get(route.slave_idx as usize).is_some_and(|p| p.has_data())
        })
    }

    /// Get the number of configured local routes.
    pub fn local_route_count(&self) -> usize {
        self.local_routes.len()
    }

    // ========================================================================
    // Packet routing configuration and forwarding
    // ========================================================================

    /// Configure a slave port's packet slot from a register write.
    ///
    /// Each slave port has 4 slots (0-3). The register value encodes
    /// ID, mask, enable, msel, and arbiter fields per aie-rt format.
    pub fn configure_slave_slot(&mut self, slave_port: usize, slot: usize, value: u32) {
        if slave_port < self.slave_slots.len() && slot < 4 {
            let parsed = PacketSlot::from_register(value);
            log::debug!(
                "TileSwitch({},{}): slave[{}] slot[{}] = id={} mask=0x{:02X} en={} msel={} arb={}",
                self.col,
                self.row,
                slave_port,
                slot,
                parsed.pkt_id,
                parsed.mask,
                parsed.enable,
                parsed.msel,
                parsed.arbiter
            );
            self.slave_slots[slave_port][slot] = parsed;
        }
    }

    /// Configure a master port's packet mode from its config register.
    ///
    /// Extracts packet_enable, drop_header, arbiter, and msel_enable.
    pub fn configure_master_packet(&mut self, master_port: usize, value: u32) {
        if master_port < self.master_packet_config.len() {
            let parsed = MasterPacketConfig::from_register(value);
            log::debug!(
                "TileSwitch({},{}): master[{}] pkt_en={} drop_hdr={} arb={} msel_en=0b{:04b}",
                self.col,
                self.row,
                master_port,
                parsed.packet_enable,
                parsed.drop_header,
                parsed.arbiter,
                parsed.msel_enable
            );
            self.master_packet_config[master_port] = parsed;
        }
    }

    /// Get a read-only view of all per-slave packet slot arrays.
    ///
    /// Exposed so the static route-graph builder (`intra_tile_edges`) can
    /// iterate configured slots without duplicating the matching logic. The
    /// actual master-acceptance test is in the shared `packet_targets` helper.
    pub fn slave_slots(&self) -> &Vec<[PacketSlot; 4]> {
        &self.slave_slots
    }

    /// Get a read-only view of all per-master packet configs.
    ///
    /// Companion to `slave_slots()` for the static route-graph builder.
    pub fn master_packet_configs(&self) -> &Vec<MasterPacketConfig> {
        &self.master_packet_config
    }

    /// Resolve which master ports a packet should route to.
    ///
    /// Scans the slave's 4 slots for a match on `pkt_id`, then finds all
    /// masters on the matching arbiter whose msel_enable includes the slot's msel.
    /// The master-acceptance test delegates to the shared `packet_targets` helper
    /// so the matching logic has exactly one implementation.
    ///
    /// Returns `(target_masters, all_drop_header, arbiter)`.
    fn resolve_packet_route(&self, slave_port: usize, pkt_id: u8) -> Option<(Vec<u8>, bool, u8)> {
        if slave_port >= self.slave_slots.len() {
            return None;
        }

        // Find first matching slot
        for slot in &self.slave_slots[slave_port] {
            if !slot.matches(pkt_id) {
                continue;
            }

            // Delegate to the shared pure helper — same logic as `intra_tile_edges`.
            let masters = packet_targets(&self.master_packet_config, slot.arbiter, slot.msel);

            if !masters.is_empty() {
                let all_drop_header = masters
                    .iter()
                    .all(|&m| self.master_packet_config.get(m as usize).map_or(false, |cfg| cfg.drop_header));
                log::debug!(
                    "TileSwitch({},{}): pkt_id={} matched slave[{}] slot(arb={},msel={}) -> masters {:?} drop_hdr={}",
                    self.col,
                    self.row,
                    pkt_id,
                    slave_port,
                    slot.arbiter,
                    slot.msel,
                    masters,
                    all_drop_header
                );
                return Some((masters, all_drop_header, slot.arbiter));
            }
        }

        None
    }

    /// Step packet-switched routing for all slave ports.
    ///
    /// The packet crossbar is a stage boundary like the circuit one: a word leaves the slave's last
    /// stage into the first stage of each target master that is ready, one word a cycle. Per slave
    /// with enabled packet slots:
    /// 1. Header arrival (idle -> active): decode the settled header, resolve the route, check the
    ///    arbiter lock / round-robin priority, hold it one cycle (`packet_stage_held`), then pop it
    ///    and build the `ActivePacket` with one `TargetState` per destination master.
    /// 2. Mid-packet: pop the next word when every target takes it (see `crossbar_takes`).
    /// 3. Completion: when the slave has popped TLAST and every target's skid is empty, release the
    ///    arbiter and the active slot.
    ///
    /// The per-target `pending` queue is a multicast skid only: a branch that is not ready keeps a
    /// copy of a word its siblings took (up to `MAX_PENDING_PER_TARGET`), which breaks the
    /// circular wait of a multicast that diverges and re-converges at a contended arbiter. A
    /// unicast packet has no skid, so a packet hop stores what a circuit hop does and passes its
    /// back-pressure straight on. Silicon has not been asked about multicast timing; this is the
    /// milestone-1 bridge for the packet path (its timing is milestone-2 work).
    ///
    /// Returns the number of words popped from slaves.
    pub fn step_packet_routes(&mut self) -> usize {
        let mut words_forwarded = 0;
        let num_slaves = self.slaves.len();

        for slave_idx in 0..num_slaves {
            // Skip slaves not in packet mode. The slave config register's
            // packet_enable bit (bit 30) determines whether this port uses
            // packet routing. Without this check, raw data on circuit-mode
            // ports would be misinterpreted as packet headers.
            if !self.slaves[slave_idx].packet_enable {
                continue;
            }
            let has_any_slot = self
                .slave_slots
                .get(slave_idx)
                .map_or(false, |slots| slots.iter().any(|s| s.enable));
            if !has_any_slot {
                continue;
            }

            // A skid word goes on first: the branch's word order.
            if let Some(active) = self.active_packets[slave_idx].as_mut() {
                for target in &mut active.targets {
                    let m = target.master_idx as usize;
                    if m < self.masters.len() && self.masters[m].can_accept() {
                        if let Some((data, tlast)) = target.pending.pop_front() {
                            self.masters[m].push_with_tlast(data, tlast);
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Phase A: Header arrival (only when idle).
            // ----------------------------------------------------------------
            if self.active_packets[slave_idx].is_none() {
                let Some(header_word) = self.slaves[slave_idx].peek() else {
                    continue;
                };
                let (header, _parity_ok) = PacketHeader::decode(header_word);
                let pkt_id = header.stream_id;

                match self.resolve_packet_route(slave_idx, pkt_id) {
                    Some((masters, all_drop_header, arbiter)) => {
                        // Arbiter lock: another slave may hold this arbiter.
                        if let Some(locked_by) = self.arbiter_locks[arbiter as usize] {
                            if locked_by != slave_idx {
                                self.slaves[slave_idx].cycle_stalled = true;
                                log::trace!(
                                    "TileSwitch({},{}): slave[{}] waiting for arbiter {} (held by slave[{}])",
                                    self.col,
                                    self.row,
                                    slave_idx,
                                    arbiter,
                                    locked_by
                                );
                                continue;
                            }
                        }

                        // Round-robin priority check. Prevents a lower-indexed
                        // slave from starving higher-indexed ones by always
                        // winning a contested arbiter.
                        if self.arbiter_locks[arbiter as usize].is_none() {
                            let priority = self.arbiter_priority[arbiter as usize];
                            let mut dominated = false;
                            for other in 0..num_slaves {
                                if other == slave_idx
                                    || !self.slaves[other].packet_enable
                                    || self.active_packets[other].is_some()
                                {
                                    continue;
                                }
                                let Some(other_header) = self.slaves[other].peek() else {
                                    continue;
                                };
                                let (other_hdr, _) = PacketHeader::decode(other_header);
                                if let Some((_, _, other_arb)) =
                                    self.resolve_packet_route(other, other_hdr.stream_id)
                                {
                                    if other_arb == arbiter {
                                        let my_dist = (slave_idx + num_slaves - priority) % num_slaves;
                                        let other_dist = (other + num_slaves - priority) % num_slaves;
                                        if other_dist < my_dist {
                                            dominated = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if dominated {
                                self.slaves[slave_idx].cycle_stalled = true;
                                log::trace!(
                                    "TileSwitch({},{}): slave[{}] deferred by RR priority for arbiter {}",
                                    self.col,
                                    self.row,
                                    slave_idx,
                                    arbiter
                                );
                                continue;
                            }
                        }

                        // The packet stage holds the header one cycle after it won its arbiter, which
                        // it keeps through the held cycle.
                        if !std::mem::take(&mut self.packet_stage_held[slave_idx]) {
                            self.arbiter_locks[arbiter as usize] = Some(slave_idx);
                            self.packet_stage_held[slave_idx] = true;
                            continue;
                        }

                        let mut targets: Vec<TargetState> =
                            masters.iter().map(|&m| TargetState::new(m)).collect();
                        let carries: Vec<bool> = masters
                            .iter()
                            .map(|&m| {
                                !self.master_packet_config.get(m as usize).map_or(false, |c| c.drop_header)
                            })
                            .collect();
                        if !self.crossbar_takes(&targets, &carries) {
                            // Granted, not yet crossed: the header crosses as soon as its masters are
                            // ready, without a second held cycle.
                            self.packet_stage_held[slave_idx] = true;
                            self.slaves[slave_idx].cycle_stalled = true;
                            continue;
                        }
                        let (data, tlast) = self.slaves[slave_idx].pop_with_tlast().expect("peeked");
                        self.hand_on(&mut targets, &carries, data, tlast);
                        words_forwarded += 1;

                        log::info!(
                            "TileSwitch({},{}): pkt header 0x{:08X} (id={}) slave[{}] -> masters {:?} arb={} all_drop={}{}",
                            self.col, self.row, data, pkt_id, slave_idx, masters, arbiter,
                            all_drop_header,
                            if tlast { " TLAST" } else { "" }
                        );

                        // Lock the arbiter from header arrival through full
                        // drain (released later by completion check). Even a
                        // header-with-TLAST packet may need to drain its
                        // skids over several cycles if any master is full.
                        self.arbiter_locks[arbiter as usize] = Some(slave_idx);
                        self.active_packets[slave_idx] =
                            Some(ActivePacket { targets, words_forwarded: 1, arbiter, tlast_seen: tlast });
                    }
                    None => {
                        // No route configured. On real hardware packets always
                        // have a valid route (CDO sets them up). This indicates
                        // a CDO parsing or configuration bug. Dump full slot
                        // config for this slave to aid diagnosis.
                        let port_type = &self.slaves[slave_idx].port_type;
                        let slots: Vec<String> = self.slave_slots[slave_idx]
                            .iter()
                            .enumerate()
                            .map(|(i, s)| {
                                format!(
                                    "slot[{}]: en={} id={} mask=0x{:02X} msel={} arb={}",
                                    i, s.enable, s.pkt_id, s.mask, s.msel, s.arbiter
                                )
                            })
                            .collect();
                        let msg = format!(
                            "TileSwitch({},{}): no packet route for pkt_id={} on slave[{}] ({:?}) \
                             header=0x{:08X} -- configured slots: [{}]",
                            self.col,
                            self.row,
                            pkt_id,
                            slave_idx,
                            port_type,
                            header_word,
                            slots.join(", "),
                        );
                        log::error!("{}", msg);
                        self.fatal_errors.push(msg);
                        self.slaves[slave_idx].pop();
                        continue;
                    }
                }
            }
            // ----------------------------------------------------------------
            // Phase B: Mid-packet word (only when active).
            // ----------------------------------------------------------------
            else {
                let active = self.active_packets[slave_idx].as_ref().unwrap();
                if !active.tlast_seen && self.slaves[slave_idx].peek().is_some() {
                    let carries = vec![true; active.targets.len()];
                    if self.crossbar_takes(&active.targets, &carries) {
                        let (data, tlast) = self.slaves[slave_idx].pop_with_tlast().unwrap();
                        let mut active = self.active_packets[slave_idx].take().unwrap();
                        self.hand_on(&mut active.targets, &carries, data, tlast);
                        active.words_forwarded += 1;
                        active.tlast_seen |= tlast;
                        words_forwarded += 1;
                        self.active_packets[slave_idx] = Some(active);
                    }
                }
            }

            // ----------------------------------------------------------------
            // Completion: release arbiter + active slot once the slave has popped
            // TLAST and every target has drained its skid into its master.
            // ----------------------------------------------------------------
            let done = self.active_packets[slave_idx]
                .as_ref()
                .is_some_and(|a| a.tlast_seen && a.targets.iter().all(|t| t.pending.is_empty()));
            if done {
                let arb = self.active_packets[slave_idx].as_ref().unwrap().arbiter as usize;
                self.arbiter_locks[arb] = None;
                self.arbiter_priority[arb] = (slave_idx + 1) % num_slaves;
                log::debug!(
                    "TileSwitch({},{}): slave[{}] packet complete, arbiter {} released",
                    self.col,
                    self.row,
                    slave_idx,
                    arb
                );
                self.active_packets[slave_idx] = None;
            }
        }

        words_forwarded
    }

    /// Whether a word may cross the packet crossbar this cycle toward `targets` (those with
    /// `carries` set get a copy): every carrying target's master is ready with nothing in its skid,
    /// or, for a multicast, may skid the copy while a sibling takes the word.
    fn crossbar_takes(&self, targets: &[TargetState], carries: &[bool]) -> bool {
        let direct = |t: &TargetState| {
            t.pending.is_empty() && self.masters.get(t.master_idx as usize).is_some_and(|m| m.can_accept())
        };
        let carrying: Vec<&TargetState> =
            targets.iter().zip(carries).filter(|(_, &c)| c).map(|(t, _)| t).collect();
        if carrying.len() <= 1 {
            return carrying.iter().all(|t| direct(t));
        }
        carrying.iter().any(|t| direct(t))
            && carrying.iter().all(|t| direct(t) || t.pending.len() < MAX_PENDING_PER_TARGET)
    }

    /// Hand a word that crossed the packet crossbar to its targets: into a ready master, or into
    /// the branch's skid.
    fn hand_on(&mut self, targets: &mut [TargetState], carries: &[bool], data: u32, tlast: bool) {
        for (t, &carry) in targets.iter_mut().zip(carries) {
            if !carry {
                continue;
            }
            let m = t.master_idx as usize;
            if t.pending.is_empty() && self.masters.get(m).is_some_and(|p| p.can_accept()) {
                self.masters[m].push_with_tlast(data, tlast);
            } else {
                t.pending.push_back((data, tlast));
            }
        }
    }

    /// Check if any packet route has data pending.
    pub fn has_pending_packet(&self) -> bool {
        for slave_idx in 0..self.slaves.len() {
            if self.active_packets[slave_idx].is_some() {
                return true;
            }
            if !self.slaves[slave_idx].packet_enable {
                continue;
            }
            let has_any_slot = self
                .slave_slots
                .get(slave_idx)
                .map_or(false, |slots| slots.iter().any(|s| s.enable));
            if has_any_slot && self.slaves[slave_idx].has_data() {
                return true;
            }
        }
        false
    }
}
