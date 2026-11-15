//! Port types and stream port implementation.

use xdna_archspec::aie2::timing as arch_timing;
use std::collections::VecDeque;

/// Stream port direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortDirection {
    /// Master port (sends data)
    Master,
    /// Slave port (receives data)
    Slave,
}

/// Stream port type (what the port connects to).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortType {
    /// Connects to tile to the north
    North,
    /// Connects to tile to the south
    South,
    /// Connects to tile to the east
    East,
    /// Connects to tile to the west
    West,
    /// Connects to local DMA engine
    Dma(u8), // Channel index
    /// Connects to local core
    Core,
    /// Connects to tile control packet handler
    TileCtrl,
    /// Connects to cascade interface
    Cascade,
    /// Connects to FIFO
    Fifo,
    /// Connects to trace/debug interface
    Trace,
}

impl PortType {
    /// Convert from the u8 encoding used in arch port layouts.
    ///
    /// The encoding is:
    /// - 0: Core/Tile_Ctrl
    /// - 1: FIFO
    /// - 2: Trace
    /// - 10+n: North(n)
    /// - 20+n: South(n)
    /// - 30+n: East(n)
    /// - 40+n: West(n)
    /// - 50+n: DMA(n)
    pub fn from_spec(encoded: u8) -> Self {
        use xdna_archspec::aie2::port_type;
        match encoded {
            port_type::CORE => PortType::Core,
            port_type::FIFO => PortType::Fifo,
            port_type::TRACE => PortType::Trace,
            port_type::CTRL => PortType::TileCtrl,
            n if n >= port_type::DMA_BASE => PortType::Dma(n - port_type::DMA_BASE),
            n if n >= port_type::WEST_BASE => PortType::West,
            n if n >= port_type::EAST_BASE => PortType::East,
            n if n >= port_type::SOUTH_BASE => PortType::South,
            n if n >= port_type::NORTH_BASE => PortType::North,
            _ => PortType::Core, // Fallback
        }
    }

    /// Whether this port connects to another tile (external/inter-tile).
    pub fn is_external(&self) -> bool {
        matches!(self, PortType::North | PortType::South | PortType::East | PortType::West)
    }

    /// Snake-case kind string for use in the route-graph JSON.
    ///
    /// These strings are part of the cross-language contract with `dump_model.py`;
    /// they are derived from the enum variants above — adding a new variant here
    /// requires a matching branch below (the exhaustive match enforces this).
    pub fn as_kind_str(&self) -> &'static str {
        match self {
            PortType::North => "north",
            PortType::South => "south",
            PortType::East => "east",
            PortType::West => "west",
            PortType::Dma(_) => "dma",
            PortType::Core => "core",
            PortType::TileCtrl => "tile_ctrl",
            PortType::Cascade => "cascade",
            PortType::Fifo => "fifo",
            PortType::Trace => "trace",
        }
    }
}

/// One register slice of a stream port: a word spends at least one cycle in it, and it holds
/// up to `capacity` words.
///
/// Its ready is registered: it takes a word in a cycle only if it held fewer than `capacity`
/// words at the start of that cycle, so a word leaving it in the same cycle frees no room until
/// the next. Back-pressure therefore travels one stage a cycle, and a full path drains with each
/// stage starting one cycle after the one in front of it. Silicon (NPU1): a parked path drains
/// with a one-cycle gap at the sink's slot 8k for the quiet switch k hops up (8 words a hop, 2 a
/// stage), and a hold at stage L stalls the source at its slot 2L; both need exactly this.
#[derive(Debug, Clone)]
pub struct Stage {
    words: VecDeque<(u32, bool)>,
    capacity: usize,
    /// Whether the stage had room at the start of the current cycle.
    ready: bool,
    /// Words that entered this cycle (at the back): they may leave from the next cycle on.
    fresh: usize,
    /// A word left this cycle: a stage boundary passes one word a cycle.
    emptied: bool,
}

impl Stage {
    fn new(capacity: usize) -> Self {
        Self {
            words: VecDeque::with_capacity(capacity),
            capacity,
            ready: true,
            fresh: 0,
            emptied: false,
        }
    }

    /// Latch the start-of-cycle state: the registered ready, and every word now settled.
    fn begin_cycle(&mut self) {
        self.ready = self.words.len() < self.capacity;
        self.fresh = 0;
        self.emptied = false;
    }

    /// Whether a word may enter this cycle: room at the start of the cycle, and none entered yet.
    fn can_take(&self) -> bool {
        self.ready && self.fresh == 0
    }

    fn take(&mut self, word: (u32, bool)) {
        debug_assert!(self.words.len() < self.capacity, "a ready stage overflowed");
        self.words.push_back(word);
        self.fresh += 1;
    }

    /// The word that may leave this cycle: the oldest, if it entered before this cycle and no
    /// word has left yet.
    fn head(&self) -> Option<(u32, bool)> {
        (!self.emptied && self.words.len() > self.fresh).then(|| self.words[0])
    }

    fn pop(&mut self) -> Option<(u32, bool)> {
        self.head()?;
        self.emptied = true;
        self.words.pop_front()
    }

    fn len(&self) -> usize {
        self.words.len()
    }
}

/// The stages of a port and the words each holds: (stages, words per stage).
///
/// AM020 ch.2 gives every port a latency and a depth (local slave 2 cycles / 4 words, local
/// master 1 / 2, external master 2 / 4; external slaves as local ones). Each cycle of latency is
/// one register slice, and the depth is spread evenly over them: 2 words a slice for every port
/// type, which is what the measured sums need (8 words and 4 cycles an external crossing, 6 / 3
/// local to local). The masters' latencies are what their routes add to the slave's.
///
/// The switch's own FIFO (the FIFO master port, 16 words) is one store, not register slices: its
/// output register (`StreamSwitch::fifo_out_regs`) moves a word on as it leaves.
pub fn port_stages(direction: PortDirection, port_type: PortType) -> (usize, usize) {
    let slave_latency = arch_timing::STREAM_SLAVE_PORT_LATENCY as usize;
    let (latency, depth) = match direction {
        PortDirection::Master if port_type == PortType::Fifo => {
            return (1, arch_timing::STREAM_SWITCH_FIFO_DEPTH as usize);
        }
        PortDirection::Master if port_type.is_external() => (
            arch_timing::STREAM_LOCAL_TO_EXTERNAL_LATENCY as usize - slave_latency,
            arch_timing::STREAM_EXTERNAL_MASTER_FIFO_DEPTH as usize,
        ),
        PortDirection::Master => (
            arch_timing::STREAM_LOCAL_TO_LOCAL_LATENCY as usize - slave_latency,
            arch_timing::STREAM_LOCAL_MASTER_FIFO_DEPTH as usize,
        ),
        PortDirection::Slave => (slave_latency, arch_timing::STREAM_LOCAL_SLAVE_FIFO_DEPTH as usize),
    };
    (latency, depth / latency)
}

/// A single stream port: a chain of register slices ([`Stage`]).
///
/// A slave's external interface is its first stage's input, a master's its last stage's output;
/// the crossbar joins a slave's last stage to a master's first. PORT_RUNNING (`cycle_beat`) is a
/// word crossing that external interface.
#[derive(Debug, Clone)]
pub struct StreamPort {
    /// Port index
    pub index: u8,
    /// Port direction
    pub direction: PortDirection,
    /// Port type
    pub port_type: PortType,
    /// The port's register slices, from its input to its output.
    stages: Vec<Stage>,
    /// Raw configuration register value (from CDO)
    pub config: u32,
    /// Was this port active during the current routing cycle?
    /// Set true when data is pushed or when the port held words at the
    /// start of routing. Drives the shim switch's adaptive clock gate (a port
    /// holding buffered data keeps that switch awake), NOT the PORT_RUNNING
    /// trace -- see `cycle_beat`.
    pub cycle_active: bool,
    /// Did a data beat cross this port's external interface during the current
    /// routing cycle? The HW-faithful "port running" signal: a stream-switch
    /// port asserts PORT_RUNNING only on cycles where a beat crosses it, not
    /// merely while it holds residual buffered data.
    pub cycle_beat: bool,
    /// A word has entered this (slave) port since the adaptive gate's idle detector last looked: an arrival is
    /// activity even when it lands outside a routing cycle. Cleared by the detector.
    pub arrived_since_tick: bool,
    /// Was this port stalled during the current routing cycle?
    /// Set when the port holds a word that could have left it this cycle and did not
    /// (`StreamSwitch::mark_stalled_ports`), or by the packet rules while a header waits for its
    /// arbiter. Used by PORT_STALLED trace events.
    pub cycle_stalled: bool,
    /// Was a TLAST seen on this port during the current routing cycle?
    /// Set true when a word with TLAST=true is pushed or popped.
    /// Used by PORT_TLAST trace events.
    pub cycle_tlast: bool,
    /// Connected destination (for routing)
    pub route_to: Option<(u8, u8, u8)>, // (col, row, port_index)
    /// Port is enabled
    pub enabled: bool,
    /// Port is in packet-switched mode (bit 30 of slave config register).
    /// When true, step_packet_routes() processes this port's data as packets.
    /// When false, data flows through circuit routes only.
    pub packet_enable: bool,
}

impl StreamPort {
    /// Create a new stream port with the stages of its type (`port_stages`).
    pub fn new(index: u8, direction: PortDirection, port_type: PortType) -> Self {
        let (stages, words) = port_stages(direction, port_type);
        Self {
            index,
            direction,
            port_type,
            stages: (0..stages).map(|_| Stage::new(words)).collect(),
            config: 0,
            route_to: None,
            enabled: false,
            packet_enable: false,
            cycle_active: false,
            arrived_since_tick: false,
            cycle_beat: false,
            cycle_stalled: false,
            cycle_tlast: false,
        }
    }

    /// Start a cycle: latch every stage's ready, clear the per-cycle flags. The words the port
    /// held at the start count as activity for the shim's clock gate (`cycle_active`).
    pub fn begin_cycle(&mut self) {
        for stage in &mut self.stages {
            stage.begin_cycle();
        }
        self.cycle_active = self.has_data();
        self.cycle_beat = false;
        self.cycle_stalled = false;
        self.cycle_tlast = false;
    }

    /// Number of register slices.
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// Words each stage holds, from input to output.
    pub fn stage_levels(&self) -> Vec<usize> {
        self.stages.iter().map(Stage::len).collect()
    }

    /// Words the port holds in all.
    pub fn capacity(&self) -> usize {
        self.stages.iter().map(|s| s.capacity).sum()
    }

    /// Whether the port holds any word.
    #[inline]
    pub fn has_data(&self) -> bool {
        self.stages.iter().any(|s| s.len() > 0)
    }

    /// Whether the port holds no word.
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.has_data()
    }

    /// Whether a word may enter the port's first stage this cycle (its registered ready, one word
    /// a cycle).
    #[inline]
    pub fn can_accept(&self) -> bool {
        self.stages[0].can_take()
    }

    /// Words held in all stages.
    #[inline]
    pub fn occupancy(&self) -> usize {
        self.stages.iter().map(Stage::len).sum()
    }

    /// Whether every stage is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.occupancy() >= self.capacity()
    }

    /// Push a word into the first stage (returns false if it cannot take one this cycle). TLAST
    /// defaults to false.
    pub fn push(&mut self, data: u32) -> bool {
        self.push_with_tlast(data, false)
    }

    /// Push a word with explicit TLAST into the first stage (returns false if it cannot take one
    /// this cycle).
    pub fn push_with_tlast(&mut self, data: u32, tlast: bool) -> bool {
        if !self.can_accept() {
            return false;
        }
        self.stages[0].take((data, tlast));
        self.cycle_active = true;
        if self.beats_on_push() {
            self.cycle_beat = true;
            self.arrived_since_tick = true;
        }
        if tlast {
            self.cycle_tlast = true;
        }
        true
    }

    /// Pop the word that may leave the last stage this cycle.
    pub fn pop(&mut self) -> Option<u32> {
        self.pop_with_tlast().map(|(d, _)| d)
    }

    /// Pop the word that may leave the last stage this cycle, with its TLAST flag.
    ///
    /// The pop sets `cycle_beat` (PORT_RUNNING) only for a MASTER port, whose last stage drives its
    /// external downstream interface; a slave's pop is the crossbar draining it (see `beats_on_pop`).
    pub fn pop_with_tlast(&mut self) -> Option<(u32, bool)> {
        let word = self.stages.last_mut().and_then(Stage::pop)?;
        if self.beats_on_pop() {
            self.cycle_beat = true;
        }
        if word.1 {
            self.cycle_tlast = true;
        }
        Some(word)
    }

    /// Move words one stage on inside the port, where the next stage was ready: the port's own
    /// register slices. Returns the words moved.
    pub fn advance(&mut self) -> usize {
        let mut moved = 0;
        for i in 0..self.stages.len().saturating_sub(1) {
            if self.stages[i + 1].can_take() {
                if let Some(word) = self.stages[i].pop() {
                    self.stages[i + 1].take(word);
                    moved += 1;
                }
            }
        }
        moved
    }

    /// Does a push cross this port's external AXI interface (so it should
    /// assert PORT_RUNNING)? True for a SLAVE port: its external interface is
    /// the input, filled by an upstream push. A master's push comes from the
    /// internal crossbar and is not externally visible.
    #[inline]
    fn beats_on_push(&self) -> bool {
        matches!(self.direction, PortDirection::Slave)
    }

    /// Does a pop cross this port's external AXI interface? True for a MASTER
    /// port: its external interface is the output, drained by a downstream pop.
    /// A slave's pop is the internal crossbar draining it and is not externally
    /// visible. PORT_RUNNING watches exactly one external interface per port
    /// (the master/slave bit of `Stream_Switch_Event_Port_Selection`), so a
    /// relayed word beats exactly once per port regardless of buffering.
    #[inline]
    fn beats_on_pop(&self) -> bool {
        matches!(self.direction, PortDirection::Master)
    }

    /// The word that may leave the last stage this cycle, without removing it.
    #[inline]
    pub fn peek(&self) -> Option<u32> {
        self.peek_with_tlast().map(|(d, _)| d)
    }

    /// TLAST of the word that may leave this cycle.
    #[inline]
    pub fn peek_tlast(&self) -> Option<bool> {
        self.peek_with_tlast().map(|(_, t)| t)
    }

    /// The word that may leave the last stage this cycle, with its TLAST flag.
    #[inline]
    pub fn peek_with_tlast(&self) -> Option<(u32, bool)> {
        self.stages.last().and_then(Stage::head)
    }

    /// Whether a word that could have left the port this cycle is still in its last stage.
    pub fn holds_settled_word(&self) -> bool {
        self.peek_with_tlast().is_some()
    }

    /// Every word the port holds, oldest first.
    pub fn words(&self) -> impl Iterator<Item = (u32, bool)> + '_ {
        self.stages.iter().rev().flat_map(|s| s.words.iter().copied())
    }

    /// Get number of words in the port.
    #[inline]
    pub fn fifo_level(&self) -> usize {
        self.occupancy()
    }

    /// Empty every stage.
    pub fn clear(&mut self) {
        for stage in &mut self.stages {
            stage.words.clear();
            stage.fresh = 0;
            stage.ready = true;
            stage.emptied = false;
        }
    }

    /// Place a word as if it had arrived in an earlier cycle and moved as far toward the port's
    /// output as the words in front of it allow (test set-up: a parked queue). Fills from the last
    /// stage back; returns false when the port is full.
    #[cfg(test)]
    pub fn preload_with_tlast(&mut self, data: u32, tlast: bool) -> bool {
        // Behind every word already held: in the first non-empty stage if it has room, else the one
        // before it; in the last stage of an empty port.
        let n = self.stages.len();
        let lowest = (0..n).find(|&i| self.stages[i].len() > 0).unwrap_or(n - 1);
        let at = if self.stages[lowest].len() < self.stages[lowest].capacity {
            lowest
        } else if lowest > 0 {
            lowest - 1
        } else {
            return false;
        };
        self.stages[at].words.push_back((data, tlast));
        self.stages[at].ready = self.stages[at].len() < self.stages[at].capacity;
        true
    }

    /// Set the route destination.
    pub fn set_route(&mut self, dest_col: u8, dest_row: u8, dest_port: u8) {
        self.route_to = Some((dest_col, dest_row, dest_port));
        self.enabled = true;
    }

    /// Clear the route.
    pub fn clear_route(&mut self) {
        self.route_to = None;
        self.enabled = false;
    }
}
