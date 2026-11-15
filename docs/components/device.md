# Device Model

Hardware state representation for AMD XDNA NPU tiles, arrays, and peripherals.

Use this component reference when working on anything in `src/device/`.

## Layout

The post-refactor device layout is mostly directories of small modules.
The flat-file layout an earlier version of this doc described no longer
matches reality.

### Top-Level (`src/device/`)

| Path | Purpose |
|------|---------|
| `mod.rs` | Module root, re-exports, and `AieArch` indirection through `arch_handle.rs` |
| `arch_handle.rs` | `ArchHandle` -- runtime device handle that fans out to the right `xdna_archspec` model |
| `model.rs` | Device-level model glue (size, tile-kind classification, lookups) |
| `registers.rs` | `RegisterInfo`, `RegisterModule`, `TileAddress` -- CDO address decoding |
| `host_memory.rs` | `HostMemory` -- simulated DDR with named regions and direction tracking; optional IOMMU model (`set_iommu_guard`, on in the FFI): a device access to a page no region or mapping touches is blocked (write dropped, read zeros) and recorded, as the IOMMU blocks and logs it |
| `banking.rs` | Memory bank conflict modeling |
| `bank_arbiter.rs` | Compute-tile data-memory bank arbiter: per-bank served-access count (`BankAccessCounts`, on the tile) decides core versus DMA |
| `ops.rs` | `DeviceOp` -- the 8-variant operation vocabulary that CDO and NPU paths share |
| `timer.rs` | Tile timer model |
| `aiert_validation.rs` | aie-rt validation hooks |

### Subsystem Directories

| Path | Purpose |
|------|---------|
| `state/` | `DeviceState` -- applies `DeviceOp` to the array; per-tile compute/memtile dispatch and effects |
| `array/` | `TileArray` -- the device tile grid, with control + DMA + routing helpers; `routing`: one synchronous stream cycle (below); `quiet_hold`: a quiet compute or memtile switch holds one cycle every word that would cross one of its ports, and wakes (the source port's stall at slot 8k, the drain's gap at slot 8k and the packet stage's slot 8k + 4 are the register slices' back-pressure, not separate rules) |
| `tile/` | `Tile` state: memory, locks, registers, edge config, per-tile streams, core state |
| `dma/` | DMA engine: BDs, transfer state machine, addressing, timing, stream I/O, FIFO, token, compression; the compute MM2S word clock (`word_clock.rs`) and lock port (`lock_port.rs`), channel-level state that sequences the BD chain and requests its locks ahead of the FSM |
| `stream_switch/` | Per-tile stream switch: ports as register slices (`Stage`, `port_stages`), the circuit and packet crossbars, the switch FIFOs, the static route graph |
| `regdb/` | Register database glue (consumes the AM025 JSON via xdna-archspec) |
| `events/` | Event tracking (broadcasts, timer-triggered events, port events) |
| `perf_counters/` | Performance counter banks (per-tile) |
| `trace_unit/` | Trace unit hardware model: packet stream emission for HW-compatible traces |
| `core_debug/` | Per-core debug state (stalls, halts, instrumentation) |
| `control_packets/` | Control packet handling (kernel-driven register writes) |
| `interrupts/` | Interrupt model |
| `async_errors/` | `AsyncErrorSink` -- asynchronous error collection and delivery |
| `clock_control/` | `ClockController` -- column, module and adaptive clock gating (a compute or memtile switch's idle detector counts words crossing its ports, not words parked in it) |
| `context/` | `ContextId`, `Context`, `ContextState` -- per-partition execution context |
| `tdr/` | `TdrDetector`, `QuiescenceDetector`, `StallDetector` -- stall/wedge detection; exports `WedgeReason`, `TdrVerdict`, `TdrDiagnosis`, `StallStatus` used by the engine loop |

## Key Types

- `TileArray` -- the full NPU device; created via `TileArray::npu1()`
- `Tile` -- individual tile state (compute, mem, or shim). Carries a
  `data_memory_gen` counter that bumps on every data-memory write so
  per-core neighbor caches can detect when their snapshots are stale
  without comparing buffer contents.
- `TileAddress` -- CDO address decoder (`TileAddress::decode(0x02232000)`)
- `DeviceState` -- wraps `TileArray` and applies `DeviceOp`s. Provides
  `split_tile_mut(col, row)` returning `(&mut Tile, NeighborView<'_>)`
  for borrow-safe split between the executing tile and the rest of
  the array.
- `NeighborView<'a>` -- read-only split-slice view of all tiles except
  the executing one (its slot is a hole). Implements `TileLookup` so the
  same neighbor-cache code path serves both eager and lazy access.
- `TileLookup` -- trait abstracting tile-by-(col,row) lookup; implemented
  for both `DeviceState` and `NeighborView<'a>`.
- `DeviceOp` -- 8-variant op vocabulary the CDO parser and NPU instruction
  executor both feed (RegWrite, RegMask, RegBurst, CoreEnable, DmaStart,
  MaskPoll, Delay, Marker)
- `DmaEngine` -- per-tile DMA with 16 BDs and 4 channels
- `HostMemory` -- DDR simulation with `MemoryRegion` tracking
- `ArchHandle` -- runtime arch indirection (Aie2 vs Aie2P)

## Stream movement: one cycle

Every stream port is a chain of register slices of 2 words, one per cycle of its AM020 latency
(`stream_switch::port_stages`); a slice's ready is registered (room at the start of the cycle), it takes
one word a cycle, and a word leaves no earlier than the cycle after it entered. Storage and latency of a
path (8 words / 4 cycles an external crossing, 6 / 3 local to local) follow from that.
`TileArray::step_data_movement` runs one cycle in this order:

1. every port latches its slices' readies and clears its trace flags (`begin_routing_cycle`);
2. lock requests and arbitration, then the DMA engines step (MM2S hand-offs fill, S2MMs write);
3. `route_streams`: sources push into their slave ports' first slices (MM2S, core output, trace units,
   control responses), each switch moves its words (`StreamSwitch::step`: port slices, switch FIFOs,
   packet and circuit crossbars), the inter-tile wires carry a master's last slice into the neighbour's
   slave, and the sinks take from their masters (S2MM, core input, control unit); then PORT_STALLED;
4. cascade, then the adaptive clock-gate counters (a compute or memtile switch counts words crossing
   its ports and the holds of `quiet_hold`; a shim counts held words too).

Every boundary in step 3 is decided against the readies of step 1, so the order of its sub-steps and
of the tiles does not change what moves.

## Tile Types

Phoenix uses a five-column physical envelope with 29 tiles. Physical column 0
is DPU-reserved: `(0,0)` is absent, `(0,1)` is a mem tile, and `(0,2..5)` are
compute tiles. Ordinary application columns 1-4 have a shim at row 0, a mem
tile at row 1, and compute tiles at rows 2-5. Runtime classification comes from
`xdna-archspec`; do not infer a tile kind from its row alone.

## Conventions and Gotchas

- **Address decoding**: CDO addresses encode column/row/offset in a single u32.
  `TileAddress::decode()` extracts these. See `registers.rs` for the bit layout.
- **Lock spacing**: Lock registers are 16 bytes apart (not 4). Core lock IDs
  48-63 map to memory module locks 0-15.
- **DMA addressing**: Uses 32-bit word units, not byte addresses. Multiply by 4
  when comparing to byte offsets.
- **BD fields**: Span multiple 32-bit words with bit layouts defined in the
  AM025 register database JSON. `bd.rs` field extraction is fully data-driven
  (zero hardcoded bit positions).
- **DeviceOp**: When adding a new write path, prefer adding a `DeviceOp`
  variant over reaching directly into `Tile::registers`. The same op flows
  through CDO parsing and NPU instruction execution -- keeping the vocabulary
  unified is what made the refactor worthwhile.

## Architecture References

- aie-rt: `../aie-rt/driver/src/` (official Xilinx, branch xlnx_rel_v2026.2)
- xdna-archspec: `crates/xdna-archspec/` (the runtime arch source-of-truth)
- AM020: AIE-ML Architecture Manual (DMA, locks, memory layout)
- AM025: Register Reference (offsets, field definitions; consumed as JSON)
- Extracted docs: `docs/xdna/` (text format; navigate with targeted searches)

## Trace Unit (`src/device/trace_unit/`)

The trace unit emits HW-compatible packet streams from EMU-side events
(DMA transfers, lock operations, core events, stream switch activity,
broadcasts). Output is decoded by the same mlir-aie `parse_trace`
machinery that handles real-NPU traces, then converted to flat events
JSON or Perfetto JSON via `tools/parse-trace.py`.

The comparison side lives in `src/trace/` (`compare.rs`, VCD `vcd.rs`).
Trace mode 2 (INST_EXEC) is not modeled: a trace unit configured for it
logs `[NOT MODELED] trace mode 2 (INST_EXEC): awaiting clean-room
derivation` once and emits no frames.
